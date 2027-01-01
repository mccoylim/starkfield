# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Command line: ``starkfield new|levels|predict|fit|report|data|recipe|formats|symmetry|convert|
spectrum|charges|template|cite|gui``.

    starkfield template --out yb.txt            # an example problem file, to be edited
    starkfield new --cif yb2ti2o7.cif --site Yb1 -o yb.json
    starkfield new --ion Yb3+ --levels "2F7/2: 0 231 396 491" --unit cm^-1 --group D2d -o yb.json
    starkfield levels yb.txt --unit meV
    starkfield predict yb.txt --quantity chiT --T 2:300:2 -o predicted
    starkfield predict fit.json --quantity magnetization --T 2 --B 0:7:0.1 --direction z
    starkfield fit yb.txt --out fit.json --json --max-seconds 60 --workers 4
    starkfield data mh.dat                      # columns, units, header of a data file
    starkfield data mh.dat --recipe qd_mh --set mass=12.3 --set molar_mass=380 --set ions=1
    starkfield recipe new mh.dat --kind magnetization --out our_vsm.json
    starkfield report project.json              # fit, and write project_report/
    starkfield symmetry D2d --J 7/2 5/2
    starkfield convert A20=50 A44=-900 --from ar
    starkfield spectrum yb.txt --range 0 60 --fwhm 1 --temperature 10 --Ei 80
    starkfield charges yb2ti2o7.cif --n 8
    starkfield cite                             # how to cite the program
    starkfield gui project.json                 # the desktop program

``python -m starkfield`` does the same as ``starkfield``. Results go to the standard output, or to
``--out FILE``; an existing file is kept unless ``--overwrite`` is given. ``--json`` gives JSON
instead of text; ``fit --json`` writes a result file for :func:`starkfield.io.load_result`, with
the problem beside the result. Problem and project files are described in :mod:`starkfield.io`,
recipes in :mod:`starkfield.recipe`. Exit codes:
0 success, 1 a problem with the input or the calculation (one line on the standard error), 2 wrong
use of the command line.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import sys
import threading
import time
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path

import numpy as np

from . import __version__
from . import io as files
from ._citation import MARK, MARKED, SOURCES, citation
from .constants import FIELD_MOST, FIELD_USUAL

__all__ = ["main"]

METHODS = ("multistart", "lm", "de", "basinhopping", "annealing", "stages")
_QUIET, _AGAIN = 10.0, 60.0         # s: the first word of a fit that is still running, the next


def _json(content) -> str:
    return json.dumps(files._plain(content), indent=2, ensure_ascii=False)


def _mark_of_file(args) -> list[str]:
    """The comment line of a text that goes into a file; nothing on the screen."""
    return [f"# {MARK}"] if args.out else []


# ---------------------------------------------------------------- commands: arguments -> text

def _solvable(problem, field) -> None:
    """Refuse what would give levels that nobody can mean: of a field that no magnet reaches, or
    without spin-orbit coupling."""
    largest = 0.0 if field is None else max(map(abs, field))
    if not largest <= FIELD_MOST:
        raise ValueError(f"--field: {largest:g} T is beyond any laboratory magnet that keeps "
                         f"its sample (more than {FIELD_MOST:g} T is refused); the field is in "
                         "tesla. Is this number in gauss or oersted?")
    if largest > FIELD_USUAL:
        sys.stderr.write(f"starkfield: check the input: a field of {largest:g} T is above "
                         f"{FIELD_USUAL:g} T, which only pulsed magnets pass. Is it in gauss or "
                         "oersted?\n")
    if text := problem.no_spin_orbit():
        raise ValueError(text)
    from .check import advice
    try:
        params = problem.params()
    except ValueError:                  # said by the solver itself
        return
    for text in advice(problem, [], params):
        sys.stderr.write(f"starkfield: check the input: {text}\n")


def _levels(args) -> str:
    if args.json and (args.eigenvectors or args.latex):
        args.usage_error("--json has its own form: leave out --eigenvectors and --latex")
    problem = files.load_problem(args.problem)
    _solvable(problem, args.field)
    scheme = problem.solve(**({} if args.field is None else {"B": args.field}))
    options = {"unit": args.unit, "zero": "absolute" if args.absolute else "ground"}
    if args.json:
        rows = scheme._rows(options["unit"], options["zero"], args.components)
        names = ("level", "energy", "degeneracy", "irrep", "multiplet", "composition")
        return _json({**MARKED, "ion": problem.ion, "group": problem.group, "field": scheme.B,
                      **options, "params": scheme.params, "params_unit": "cm^-1",
                      "levels": [dict(zip(names, row)) for row in rows]})
    if args.eigenvectors:
        return scheme.eigenvector_table(components=args.components, latex=args.latex, **options)
    table = scheme.to_latex if args.latex else scheme.to_table
    return table(components=args.components, **options)


def _settings(items, option: str) -> dict:
    """{NAME: value} of repeated NAME=value arguments."""
    out = {}
    for item in items or ():
        name, equals, value = item.partition("=")
        if not equals or not name or not value or name in out:
            raise ValueError(f"cannot read {item!r}; write {option} NAME=value, each name once")
        out[name] = files.read_value(value)
    return out


def _fit_options(args, problem, data: bool) -> dict:
    """The arguments of ``fit``: those of the command line before those of the project."""
    given = {"method": args.method, "seed": args.seed, "n_starts": args.starts,
             "max_seconds": args.max_seconds, "workers": args.workers}
    options = ({"method": "multistart", "seed": 0} | problem.search
               | {n: v for n, v in given.items() if v is not None})
    if data and options["method"] == "stages":
        raise ValueError("--method stages is for fits of levels only")
    return options


@contextmanager
def _still_fitting(options: dict):
    """Yields the callback of a fit. As long as the block runs, stderr says now and then that it
    does and how far it is: a powder fit can take many minutes and prints nothing before its end."""
    begin, where = time.monotonic(), ["looking for start values"]
    unlimited = "max_seconds" not in options and options["method"] in ("multistart", "stages")
    hint = " --max-seconds S limits the search." if unlimited else ""
    over = threading.Event()

    def callback(method, done, total, chi2):
        where[0] = (f"start {done} of {total} is done, lowest chi2 {chi2:.4g}" if done < total else
                    "the starts are done; other solutions and the errors are being worked out")

    def say():
        wait = _QUIET
        while not over.wait(wait):
            sys.stderr.write(f"starkfield: still fitting after {time.monotonic() - begin:.0f} s: "
                             f"{where[0]}.{hint}\n")
            sys.stderr.flush()
            wait = _AGAIN

    thread = threading.Thread(target=say, daemon=True)
    thread.start()
    try:
        yield callback
    finally:
        over.set()
        thread.join()


#: said with the result of the level fit, which makes a smaller claim than the data fit
_LEVEL_ONLY = ("Fitted by the level fit (LevelFit), the only one with --certify and --method "
               "stages. Unlike 'starkfield fit' without them, the desktop window and the report, "
               "it does not ask whether the model describes the levels: its errors are not "
               "enlarged for a misfit, and it can say 'determined' for a model that does not fit.")


def _causes(result, limit: float, missed: bool) -> list[str]:
    """The sentences of ``check.explain``; a fault or Ctrl-C ends it and costs nothing else."""
    from .check import explain
    sys.stdout.flush()
    if missed:                  # without a misfit no search is made
        sys.stderr.write(f"starkfield: trying the known mistakes, for at most {limit:g} s; "
                         "Ctrl-C stops it.\n")
    sys.stderr.flush()
    try:
        causes = explain(result, max_seconds=limit)
    except KeyboardInterrupt:
        sys.stderr.write("starkfield: the search for causes was stopped; the result stands.\n")
        return []
    except Exception as error:
        sys.stderr.write(f"starkfield: the search for causes failed ({error}); the result "
                         "stands.\n")
        return []
    if not (missed and causes):
        return causes
    # what was noticed in the input about the missed sets, said here again
    names = {*result.misfit, *(n for n, part in result.explained.items() if part < 0.5)}
    asked_nm = any("wavelengths in nm" in c for c in causes)      # asked once is enough
    return causes + [f"Noticed in the input before the fit: {t}" for t in result.advice or ()
                     if t.startswith("'") and t.split("'")[1] in names
                     and not (asked_nm and "wavelengths in nm" in t)]


def _causes_text(causes: list[str]) -> str:
    return "".join(["\npossible causes:\n", *(f"  - {t}\n" for t in causes)]) if causes else ""


def _fit(args) -> str:
    problem = files.load_problem(args.problem)
    options = _fit_options(args, problem, bool(problem.data))
    if problem.data and args.certify:
        raise ValueError("--certify proves global minima of level fits only; remove it, or the "
                         "data sets")
    level_only = args.certify or options["method"] == "stages"
    if (args.explain and not level_only and args.max_seconds is not None
            and options["method"] != "multistart"):
        # a method that takes no time limit: --max-seconds is then that of the search for causes
        if not args.max_seconds > 0:
            raise ValueError("max_seconds must be positive")
        del options["max_seconds"]
    try:                                        # only the import of the fit, not the fit itself
        fit = problem.level_fit() if level_only else problem.data_fit()
    except ModuleNotFoundError as error:
        raise ValueError(f"fits are not available in this installation ({error})") from None
    for text in getattr(getattr(fit, "problem", None), "checked", ()):    # before the fit runs
        sys.stderr.write(f"starkfield: check the input: {text}\n")
    with _still_fitting(options) as callback:
        fit, result = files.run_fit(problem, options, callback, fit=fit)
    limit = args.max_seconds or 120.0
    # said, not done: the search for causes can take as long again as the fit
    # a fit that only the clock stopped says nothing about the model
    missed = not (level_only or getattr(result, "stopped", False)) and bool(
        getattr(result, "misfit", None) or getattr(result, "state", None) == "failed"
        or any(part < 0.5 for part in (getattr(result, "explained", None) or {}).values()))
    explain = args.explain and not level_only
    missed_text = ("The model misses the data. With --explain the known mistakes (units, "
                   f"amounts, another ion) are tried; that can take up to {limit:g} s more.")
    if args.certify:
        result = fit.certify(result, **{n: v for n, v in options.items() if n == "max_seconds"})
    assumed, levels = {}, {}
    if problem.data:
        from .report import _sets
        assumed = {name: s.assumed for name, s in _sets(result).items()
                   if getattr(s, "assumed", None)}
    if not level_only:
        from .gui.state import level_numbers, level_summary     # no Qt
        levels = level_numbers(result)
    if args.json:
        beside = {"problem": problem.to_dict()} | ({"assumed": assumed} if problem.data else {})
        beside |= {"fitted_by": _LEVEL_ONLY} if level_only else {}
        beside |= {"levels": levels} if levels else {}
        causes = []
        if explain:                         # one JSON document: it holds the causes too
            causes = _causes(result, limit, missed)
        elif missed:
            sys.stderr.write(f"starkfield: {missed_text}\n")
        beside |= {"possible_causes": causes} if causes else {}
        return files._result_text(result.to_dict(), **beside).rstrip("\n")
    lines = [f"  {name}: {what}" for name, said in assumed.items() for what in said]
    text = "\n".join([*([_LEVEL_ONLY, ""] if level_only else []), result.summary(),
                      *(["", level_summary(result)] if levels else []),
                      *(["", "assumed:", *lines] if lines else []),
                      *(["", missed_text] if missed and not args.explain else [])])
    if explain:                             # printed after the result, which is safe by then
        args.after = lambda: _causes_text(_causes(result, limit, missed))
    return text


def _report(args) -> str:
    from .report import write_report
    problem = files.load_problem(args.problem)
    path = Path(args.problem)
    target = Path(args.out) if args.out else path.with_name(f"{path.stem}_report")
    args.out = None                                      # main() must not write there
    single = target.suffix.lower() in (".html", ".htm")
    if not args.overwrite and (target if single else target / "report.html").exists():
        raise FileExistsError(17, "File exists", str(target))     # before the fit, not after
    options = _fit_options(args, problem, True)
    with _still_fitting(options) as callback:
        result = problem.data_fit().fit(**options, callback=callback)
    written = write_report(result, problem, target, fit_options=options,
                           overwrite=args.overwrite, include_outside=args.include_outside)
    if args.json:
        return _json({"files": [str(p) for p in written], "warnings": result.warnings})
    return "\n".join([result.summary(), "", "written:", *(f"  {p}" for p in written)])


def _describe(table, index: int | None, shared: list) -> list[str]:
    """One table of a file in lines of text."""
    name = "part" + ("" if index is None else f" {index}")
    name += f" {table.label!r}" if table.label else ""
    lines = [f"{name}: {len(table)} rows",
             f"  {'column':<28s} {'unit':<12s} {'smallest':>12s} {'largest':>12s} {'missing':>8s}"]
    for column, values in table.columns.items():
        good = values[np.isfinite(values)]
        low, high = (f"{good.min():.6g}", f"{good.max():.6g}") if len(good) else ("-", "-")
        lines.append(f"  {column:<28s} {table.units[column] or '-':<12s} {low:>12s} {high:>12s} "
                     f"{len(values) - len(good):8d}")
    for column, words in table.text.items():
        lines.append(f"  {column:<28s} words, e.g. {next((w for w in words if w), '')!r}")
    header = [(k, str(v)) for k, v in table.meta.items() if not k.startswith("_")]
    if header:
        lines.append("  header (\"meta:KEY\" in a recipe):")
        lines += [f"    {k} = {v[:100]}" for k, v in header[:60]]
    return lines + [f"  note: {note}" for note in table.notes if note not in shared]


def _data(args) -> str:
    from .readers import _holds, _uncertain, read_all
    from .recipe import Recipe, find
    reader = _settings(args.option, "--option")
    path = Path(args.file)
    if args.recipe:
        if args.format or args.part is not None or args.option:
            raise ValueError("--recipe says how to read the file: leave out --format, --part and "
                             "--option")
        recipe = Recipe.load(args.recipe, project=path.parent).filled(
            **_settings(args.set, "--set"))
        steps = recipe.preview(path)
        data = recipe.apply(path)
        from .check import advice
        said = advice(None, [data])
        content = {"file": path.name, "kind": recipe.kind, "points": len(data),
                   "sigma_given": data.known, "history": data.history, "assumed": data.assumed,
                   "advice": said, "notes": data.notes,
                   "rows": {label: len(table) for label, table in steps}}
        if args.json:
            return _json(content)
        return "\n".join(
            [f"{path.name} with the recipe {args.recipe}: {data.kind}, {len(data)} data",
             "rows after each step: " + ", ".join(f"{k} {v}" for k, v in content["rows"].items()),
             *(f"  {line}" for line in data.history),
             *(f"  assumed: {a}" for a in data.assumed), *(f"  note: {n}" for n in data.notes),
             *(f"  check: {t}" for t in said)])
    if args.set:
        raise ValueError("--set goes with --recipe")
    tables = read_all(path, args.format, **reader)
    numbers = [i if _holds(tables, i) else None for i in range(len(tables))]
    if args.part is not None:
        part = files.read_value(args.part)
        unread = tables[0].unread
        if isinstance(part, int) and 0 <= part and not _holds(tables, part):
            raise ValueError(_uncertain(tables, part))
        chosen = [i for i, t in enumerate(tables) if part in (i, t.label)]
        # a file that is read in full counts what is listed from 0, as before
        numbers = (list(range(len(chosen))) if tables[0].sure is None
                   else [numbers[i] for i in chosen])
        tables = [tables[i] for i in chosen]
        if not tables:
            raise ValueError(unread.get(part, f"there is no part {args.part}"))
    marked = find(path, project=path.parent)
    if args.json:
        return _json({"file": path.name, "format": tables[0].format, "recipes": marked,
                      "tables": [{"label": t.label, "rows": len(t), "units": t.units,
                                  "columns": list(t.columns), "text": list(t.text),
                                  "meta": {k: str(v) for k, v in t.meta.items()
                                           if not k.startswith("_")},
                                  "notes": t.notes} for t in tables]})
    lines = [f"{path.name}: format {tables[0].format}, {len(tables)} table(s)"]
    shared = [n for n in tables[0].notes                  # said once, after the tables
              if len(tables) > 1 and all(n in t.notes for t in tables[1:])]
    for number, table in zip(numbers[:20], tables):
        lines += _describe(table, number, shared)
    lines += [f"note: {note}" for note in shared]
    lines.append("recipes marked for such a file: " + (", ".join(marked) or
                 "none ('starkfield recipe new FILE --kind KIND' starts one)"))
    return "\n".join(lines)


def _formats(args) -> str:
    from .readers import formats
    known = formats().values()
    if args.json:
        return _json([{"name": f.name, "title": f.title, "extensions": f.extensions,
                       "needs": f.needs} for f in known])
    return "\n".join(f"{f.name:<16s} {' '.join(f.extensions):<24s} {f.title}"
                     + (f" (needs {f.needs})" if f.needs else "") for f in known)


def _recipe(args) -> str:
    from .fit.datasets import kinds
    from .recipe import NAME, Recipe, library, propose, user_folder
    if args.action == "list":
        known, broken = {}, []
        for name, path in library(Path.cwd()).items():
            try:
                known[name] = Recipe.load(path)
            except ValueError as error:                  # one bad file does not hide the others
                broken.append(f"{name}: cannot be read: {error}")
        if args.json:
            return _json({n: {"kind": r.kind, "title": r.title, "asks": r.asks(),
                              "optional": r.optional()}
                          for n, r in known.items()})
        lines = [f"{n:<20s} {r.kind:<20s} {r.title}"
                 + (f" [give: {', '.join(r.asks())}]" if r.asks() else "")
                 + (f" [if needed: {', '.join(r.optional())}]" if r.optional() else "")
                 for n, r in known.items()]
        return "\n".join([*lines, *broken, f"user folder: {user_folder()}",
                          f"kinds of data: {', '.join(kinds())}"])
    if not args.target:
        args.usage_error(f"recipe {args.action} needs a " +
                         ("name" if args.action == "show" else "data file"))
    if args.action == "show":
        return json.dumps(Recipe.load(args.target, project=Path.cwd()).to_dict(), indent=2,
                          ensure_ascii=False)
    if not args.kind:
        args.usage_error(f"recipe new needs --kind: {', '.join(kinds())}")
    recipe, notes = propose(args.target, args.kind, args.format,
                            reader=_settings(args.option, "--option"))
    for note in notes:
        sys.stderr.write(f"starkfield: {note}\n")
    if recipe.asks():
        sys.stderr.write("starkfield: give for each file: "
                         + " ".join(f"{n}=..." for n in recipe.asks()) + "\n")
        if said := recipe.header_says(args.target):
            sys.stderr.write(f"starkfield: {said}\n")
    if args.user:
        if args.out or not NAME.fullmatch(args.user):
            raise ValueError("--user takes a plain name, and goes without --out")
        user_folder().mkdir(parents=True, exist_ok=True)
        args.out = str(user_folder() / f"{args.user}.json")
    return json.dumps(recipe.to_dict(), indent=2, ensure_ascii=False)


def _symmetry(args) -> str:
    from .symmetry import PointGroup
    group = PointGroup(args.group, args.setting)
    ties = group.constraints(args.kmax)
    content = {
        "group": group.name, "hermann_mauguin": group.hm, "order": group.order,
        "free": group.free_parameters(args.kmax), "ties": ties,
        "levels": {str(j): group.level_irreps(float(j), args.parity) for j in args.J}}
    if args.json:
        return _json(content)
    lines = [f"{group.name} ({group.hm}), {group.order} operations",
             f"free parameters up to k = {args.kmax}: {' '.join(content['free']) or 'none'}"]
    lines += [f"  {name} = {' + '.join(f'{c:.10g} {n}' for n, c in tie.items())}"
              for name, tie in ties.items()]
    for j, irreps in content["levels"].items():
        parts = ", ".join(f"{n} {label} (g = {d})" for label, n, d in irreps)
        lines.append(f"J = {j}: {sum(n for _, n, _ in irreps)} levels: {parts}")
    return "\n".join(lines)


def _convert(args) -> str:
    from .field import CrystalField, convert, unit_factor
    from .ion import Ion
    params = {}
    for item in args.parameters:
        name, _, value = item.partition("=")
        if name in params:
            raise ValueError(f"{name} is given twice")
        try:
            params[name] = _finite(value)
        except ValueError:
            raise ValueError(f"cannot read {item!r}; write B20=400") from None
    ion = Ion(args.ion) if args.ion else None
    if args.level and not ion:
        raise ValueError("--level needs --ion")
    if args.group:                                        # checks, and fills in tied parameters
        params = CrystalField(params, group=args.group, convention=args.source).params
    factor = unit_factor(args.unit_from, args.unit_to)
    out = {n: v * factor for n, v in convert(params, args.source, args.to, ion, rk=args.rk,
                                             level=args.level).items() if v}
    if args.json:
        return _json({**MARKED, "convention": args.to, "unit": args.unit_to, "params": out})
    return "\n".join([*_mark_of_file(args), f"# convention {args.to}, unit {args.unit_to}"]
                     + [f"{n:<6s} {v:.8g}" for n, v in out.items()])


def _spectrum(args) -> str:
    problem = files.load_problem(args.problem)
    temperature = args.temperature if args.temperature is not None else problem.temperature
    if temperature is None:
        raise ValueError("give --temperature, or 'temperature' in the problem file")
    low, high = args.range
    if not low < high or args.points < 2:
        raise ValueError("--range needs low < high, and --points at least 2")
    _solvable(problem, None)
    if not temperature > 0:
        raise ValueError(f"the temperature must be above 0, in kelvin, not {temperature:g}")
    x = np.linspace(low, high, args.points)
    scheme = problem.solve()
    if args.kind == "neutron":
        from .neutron import Neutron
        y = Neutron(scheme).spectrum(x, temperature, args.Ei, args.fwhm, args.lorentz,
                                     normalised=args.Ei is None)
        head = ["energy transfer (meV)", "cross-section (mb/sr/meV/ion)"]
        note = "powder average, form factor 1" + (", k'/k left out" if args.Ei is None else "")
    else:
        from .optical import Transitions, absorption_spectrum, emission_spectrum
        if args.lorentz:
            raise ValueError("--lorentz is for neutron spectra")
        run = absorption_spectrum if args.kind == "absorption" else emission_spectrum
        y = run(Transitions(scheme), x, temperature, args.fwhm)
        head = ["wavenumber (cm^-1)", "cross-section (cm^2)" if args.kind == "absorption"
                else "photon rate (s^-1 cm)"]
        note = "magnetic-dipole transitions only, orientation average, refractive index 1"
    if args.json:
        return _json({**MARKED, "kind": args.kind, "temperature": temperature, "note": note,
                      "x": x, "y": y, "x_label": head[0], "y_label": head[1]})
    return "\n".join([*_mark_of_file(args), f"# {problem.ion}, T = {temperature:g} K; {note}",
                      f"# {head[0]}  {head[1]}"]
                     + [f"{a:.6f} {b:.6e}" for a, b in zip(x, y)])


def _values(text: str | None, option: str) -> list[float] | None:
    """The numbers of "2", "2,10,20" or "0:7:0.1" (start:stop:step)."""
    if text is None:
        return None
    out: list[float] = []
    for item in text.split(","):
        try:
            numbers = [_finite(word) for word in item.split(":")]
        except ValueError:
            numbers = []
        if len(numbers) == 1:
            out += numbers
        elif len(numbers) == 3:
            start, stop, step = numbers
            if not step or (stop - start) * step < 0:
                raise ValueError(f"{option} {item}: from {start:g} to {stop:g} in steps of "
                                 f"{step:g} goes nowhere; write start:stop:step with a step "
                                 "towards the stop")
            count = (stop - start) / step
            if count > 100_000:
                raise ValueError(f"{option} {item}: more than 100000 values; take a larger step")
            out += [round(start + step * i, 12) for i in range(int(count + 1e-9) + 1)]
        else:
            raise ValueError(f"{option} {text}: cannot read {item!r}; write numbers as 2, "
                             "2,10,20 or 0:7:0.1 (start:stop:step)")
    return out


def _predict(args) -> str:
    from .predict import predict
    target, args.out = args.out, None                    # main() must not write there
    if target and not args.overwrite and (Path(target).is_file()
                                          or (Path(target) / "notes.txt").exists()):
        raise FileExistsError(17, "File exists", target)         # before the work, not after
    errors, intensity = _settings(args.error, "--error"), _settings(args.intensity, "--intensity")
    found = predict(
        args.file, args.quantity or ["levels"], T=_values(args.T, "--T"),
        B=_values(args.B, "--B"), field=args.field, direction=args.direction, unit=args.unit,
        window=args.window, resolution=args.resolution, gamma=args.lorentz, Ei=args.Ei,
        Q=args.Q if args.Q is not None else 0.0, upper=args.upper, intensity=intensity or None,
        pol=args.pol, n=args.n, local=args.local, frequency=args.frequency, plane=args.plane,
        angles=_values(args.angles, "--angles"), b_max=args.b_max, errors=errors or None,
        level=args.level, draws=args.draws, seed=args.seed)
    written = [str(p) for p in found.to_csv(target, args.overwrite)] if target else []
    if args.json:
        return _json(MARKED | found.to_dict() | ({"files": written} if target else {}))
    return "\n".join([found.summary(),
                      *(["", "written:", *(f"  {p}" for p in written)] if target else [])])


#: options of 'new' that belong to one source only: option -> the source
_NEW_ONLY = {"site": "cif", "charge": "cif", "rmax": "cif", "block": "cif",
             "convention": "parameters", "basis": "parameters"}


def _level_lines(items: list[str]):
    """The levels of --levels: lines as in a problem file, or one file that holds them."""
    if len(items) == 1 and re.search(r"\.[A-Za-z]\w*$", items[0]) and not os.path.isfile(items[0]):
        raise ValueError(f"there is no file {items[0]!r}: give the path of a file with level lines, "
                         "or the levels themselves, as in '4I15/2: 0 38 41'")
    if len(items) == 1 and os.path.isfile(items[0]):
        try:
            text = Path(items[0]).read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            raise ValueError(f"{items[0]} is not a text file: give a file with level lines, such "
                             "as '4I15/2: 0 38 41', saved as plain text (UTF-8)") from None
        items = [line for raw in text.splitlines()
                 if (line := raw.split("#")[0].strip()) and line.lower() != "[levels]"]
    data = {"levels": {}}
    for line in items:
        files._level_line(line if ":" in line else f": {line}", data)
    levels = data["levels"]
    if "" in levels and len(levels) > 1:
        raise ValueError("either all level lines name their multiplet, or none does")
    return levels.get("", levels)


def _new(args) -> str:
    from . import prepare
    source = "cif" if args.cif else "parameters" if args.parameters else None
    if args.cif and args.parameters or not (source or args.levels):
        args.usage_error("start from --cif, from --parameters or from --levels alone "
                         "(--levels may be added to the first two)")
    if wrong := [f"--{n}" for n, of in _NEW_ONLY.items() if getattr(args, n) and of != source]:
        args.usage_error(f"{', '.join(wrong)} cannot be used here")
    if args.group and args.cif:
        args.usage_error("--group cannot be used with --cif: the group is that of the site")
    if not args.cif and not args.ion:
        args.usage_error("say which ion with --ion")
    if (args.parameters or args.levels) and not args.unit:
        args.usage_error("say the unit of the energies with --unit")
    if args.parameters and not args.convention:
        args.usage_error("say the convention of the parameters with --convention")
    if args.unit and not (args.parameters or args.levels):
        args.usage_error("--unit is that of --parameters or --levels")
    if not (args.out or args.json):
        args.usage_error("name the project file to write with -o")

    levels = _level_lines(args.levels) if args.levels else None
    if args.cif:
        start = prepare.from_cif(args.cif, args.site, args.ion, rmax=args.rmax, block=args.block,
                                 charges=_settings(args.charge, "--charge"))
    elif args.parameters:
        start = prepare.from_parameters(
            args.ion, _settings(args.parameters, "--parameters"), convention=args.convention,
            unit=args.unit, group=args.group, basis=args.basis or "full")
    else:
        start = prepare.from_levels(args.ion, levels, group=args.group, unit=args.unit)
    problem, notes = start.problem, start.notes
    if source and args.levels:
        _, said = prepare._add_levels(problem, levels, args.unit)
        notes = [*notes, *said]
    target, args.out = args.out, None                    # main() must not write there
    if target:
        files.save_problem(problem, target, args.overwrite)
    if args.json:
        return _json({"file": target, "problem": problem.to_dict(), "notes": notes})
    return "\n".join([*(f"- {note}" for note in notes), "", f"written: {target}"])


def _charges(args) -> str:
    from .cif import read_cif
    from .ligand_field import point_charge_field
    from .prepare import candidate_sites
    crystal = read_cif(args.cif)
    site = args.site
    if site is None:
        found = candidate_sites(crystal)
        if len(found) != 1:
            choices = ", ".join(found or [s.label for s in crystal.sites])
            raise ValueError(f"choose the ion with --site ({choices})")
        site = found[0]
    if args.n is None and args.rmax is None:
        raise ValueError("say which ligands to use: --n NUMBER or --rmax ANGSTROM")
    env = crystal.environment(site, n=args.n, rmax=args.rmax, ion=args.ion)
    direction = {k: crystal.cartesian(v) for k, v in (("z", args.z), ("y", args.y)) if v}
    env = env.choose_axes(args.axes, **direction)
    params = {n: v for n, v in point_charge_field(env, shielding=not args.bare).items() if v}
    content = {"ion": env.ion, "site": site, "site_symmetry": crystal.site_symmetry(site),
               "ligand_symmetry": env.find_symmetry()[1], "axes": env.axes, "unit": "cm^-1",
               "convention": "starkfield", "params": params,
               "ligands": [{"label": label, "charge": q, "distance": d, "vector": v}
                           for label, q, d, v in zip(
                               env.labels, env.charges, env.distances, env.vectors)]}
    if args.json:
        return _json(MARKED | content)
    lines = [*_mark_of_file(args),
             f"# {env.ion} at {site}: site symmetry {content['site_symmetry']}, ligands "
             f"{content['ligand_symmetry']}",
             "# point-charge estimate, cm^-1, starkfield convention",
             "# reliable for signs and orders of magnitude only"]
    lines += [f"# {axis} axis (x || a, b in the xy plane): " + " ".join(f"{c:.4f}" for c in row)
              for axis, row in zip("xyz", env.axes)]
    lines += [f"# ligand {label} charge {q:g} at {d:.4f} angstrom"
              for label, q, d in zip(env.labels, env.charges, env.distances)]
    return "\n".join(lines + [f"{n:<6s} {v:.4f}" for n, v in params.items()])


def _template(args) -> str:
    return files.template("json" if args.json else "text").rstrip("\n")


def _cite(args) -> str:
    if args.json:
        return _json(MARKED | {"bibtex": citation(bibtex=True)})
    return "\n\n".join([MARK, citation(bibtex=True), SOURCES])


# ---------------------------------------------------------------- parser

def _finite(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError
    return value


_finite.__name__ = "finite number"


def _j(text: str) -> Fraction:
    try:
        value = Fraction(text)
    except ZeroDivisionError:
        raise ValueError from None
    if value < 0 or value.denominator not in (1, 2):
        raise ValueError
    return value


_j.__name__ = "J"                                           # argparse prints "invalid J value"


def _gui(args) -> None:
    from .gui import run
    if code := run(args.project, args.theme):
        raise RuntimeError(f"the desktop program ended with exit code {code}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="starkfield", description="Crystal-field levels, spectra and fits.",
        epilog="'starkfield template' prints an example problem file; "
               "'starkfield COMMAND -h' helps.")
    parser.add_argument("--version", action="version", version=f"starkfield {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def command(name, run, text):
        sub = commands.add_parser(name, help=text, description=text)
        sub.set_defaults(run=run, usage_error=sub.error)
        sub.add_argument("--json", action="store_true", help="JSON instead of text")
        sub.add_argument("--out", metavar="FILE", help="write there, not to the standard output")
        sub.add_argument("--overwrite", action="store_true", help="replace an existing FILE")
        return sub

    sub = command("new", _new, "Start a project: from a CIF file (--cif), a published parameter "
                  "set (--parameters) or observed levels (--levels). Prints what was assumed.")
    sub.add_argument("-o", dest="out", metavar="FILE", help="the project file to write")
    sub.add_argument("--ion", help="e.g. Er3+; with --cif default: the ion of the site")
    sub.add_argument("--cif", metavar="FILE", help="crystal structure")
    sub.add_argument("--site", help="label of the site of the ion in the CIF")
    sub.add_argument("--charge", action="append", metavar="NAME=VALUE",
                     help="charge (e) of a site or element of the CIF, e.g. O=-2")
    sub.add_argument("--rmax", type=_finite, help="largest ligand distance (angstrom); "
                     "default: the first shell")
    sub.add_argument("--block", help="data block of the CIF")
    sub.add_argument("--parameters", nargs="+", metavar="NAME=VALUE")
    sub.add_argument("--convention", help="of --parameters: starkfield, carnall, stevens, ar")
    sub.add_argument("--basis", choices=("full", "term", "multiplet"), help="default: full")
    sub.add_argument("--group", help="point group of the site (with --parameters or --levels)")
    sub.add_argument("--levels", nargs="+", metavar="LINE",
                     help="'4I15/2: 0 38 41 -' per multiplet, or a file with such lines")
    sub.add_argument("--unit", help="of --parameters and --levels: cm^-1, meV, K, GHz, THz")

    sub = command("levels", _levels, "Energy levels of a problem file.")
    sub.add_argument("problem")
    sub.add_argument("--unit", default="cm^-1", help="cm^-1 (default), meV, K, GHz, THz")
    sub.add_argument("--absolute", action="store_true", help="do not subtract the lowest level")
    sub.add_argument("--field", type=_finite, nargs=3, metavar=("BX", "BY", "BZ"), help="tesla")
    sub.add_argument("--components", type=int, default=2, help="of each state (default 2)")
    sub.add_argument("--eigenvectors", action="store_true", help="amplitudes of every state")
    sub.add_argument("--latex", action="store_true", help="LaTeX tabular")

    sub = command("predict", _predict, "What a measurement would show: levels, g values, "
                  "magnetisation, spectra ... of a problem file or of a result of 'fit --json', "
                  "with the uncertainty of the parameters. Fields in tesla, T in kelvin.")
    sub.add_argument("file", help="problem file, or result of 'starkfield fit --json'")
    sub.add_argument("--quantity", action="append", metavar="NAME",
                     help="levels (default), magnetization, chi, chiT, inverse_chi, "
                          "heat_capacity, neutron, absorption, emission, lines, epr; repeat it")
    sub.add_argument("-o", dest="out", metavar="FOLDER",
                     help="write one CSV file per table and notes.txt there")
    sub.add_argument("--T", help="temperatures: 2, 2,10,20 or 2:300:2 (start:stop:step)")
    sub.add_argument("--B", help="field values (tesla) of magnetization and lines: 0:7:0.1; "
                     "write --B=-7:7:0.1 if it starts with a minus")
    sub.add_argument("--field", type=_finite, default=0.0,
                     help="one field (tesla) for chi (then M/H) and heat_capacity")
    sub.add_argument("--direction", action="append", metavar="DIR",
                     help="x, y, z or a vector like 1,1,0; repeat it; default: powder")
    sub.add_argument("--unit", help="of all energies: cm^-1, meV, GHz, THz, K; default: meV for "
                     "neutron, else cm^-1")
    sub.add_argument("--window", type=_finite, nargs=2, metavar=("LOW", "HIGH"),
                     help="energies of spectra and lines")
    sub.add_argument("--resolution", type=_finite, help="Gaussian full width at half maximum")
    sub.add_argument("--lorentz", type=_finite, default=0.0, help="Lorentzian width of spectra")
    sub.add_argument("--Ei", type=_finite, help="incident neutron energy")
    sub.add_argument("--Q", type=_finite, nargs="+", help="|Q| (1/angstrom), or Qmin Qmax")
    sub.add_argument("--upper", metavar="MULTIPLET", help="the emitting multiplet, e.g. 4I13/2")
    sub.add_argument("--intensity", action="append", metavar="NAME=VALUE",
                     help="intensity parameter A^lambda_tp (cm) of optical spectra")
    sub.add_argument("--pol", default="isotropic", help="isotropic, pi, sigma, alpha")
    sub.add_argument("--n", type=_finite, default=1.0, help="refractive index of the host, of "
                     "optical spectra (default 1); of a biaxial crystal that of --pol")
    sub.add_argument("--local", default="virtual",
                     help="local field of electric dipole lines: virtual (default), empty, none")
    sub.add_argument("--frequency", type=_finite, help="of epr, GHz")
    sub.add_argument("--plane", nargs=2, metavar=("FROM", "TO"),
                     help="epr: turn the field from one axis to another, e.g. z x")
    sub.add_argument("--angles", help="epr: degrees in that plane, default 0:180:10")
    sub.add_argument("--b-max", type=_finite, default=2.0, help="largest field of epr (tesla)")
    sub.add_argument("--error", action="append", metavar="NAME=VALUE",
                     help="standard deviation of a parameter of a problem file (cm^-1, as the "
                          "project file holds it), e.g. of a published set")
    sub.add_argument("--level", type=_finite, default=0.6826894921370859,
                     help="of the band: 0.683 (default, one standard deviation), 0.95 ...")
    sub.add_argument("--draws", type=int, default=200)
    sub.add_argument("--seed", type=int, default=0)

    def fit_arguments(sub):
        sub.add_argument("problem")
        sub.add_argument("--method", choices=METHODS,
                         help="default: that of the project, else multistart")
        sub.add_argument("--seed", type=int, help="default: that of the project, else 0")
        sub.add_argument("--starts", type=int, help="number of starting points")
        sub.add_argument("--max-seconds", type=float, metavar="S",
                         help="no new start after this time (multistart and stages); also the "
                              "limit of --certify, which has 60 s by default")
        sub.add_argument("--workers", type=int, metavar="N",
                         help="processes that share the starts (multistart and stages)")

    sub = command("fit", _fit, "Fit the free parameters of a problem or project file to its "
                  "levels and data sets.")
    fit_arguments(sub)
    sub.add_argument("--certify", action="store_true",
                     help="look for a proof of the global minimum (levels only)")
    sub.add_argument("--explain", action="store_true",
                     help="after a misfit, try the known mistakes (units, amounts, another ion), "
                          "which can take --max-seconds more (default 120 s); without one, ask "
                          "what costs no search")

    sub = command("report", _report, "Fit a project and write the report: a folder (default "
                  "NAME_report, or --out) with copies of the data files, or one .html file.")
    fit_arguments(sub)
    sub.add_argument("--include-outside", action="store_true",
                     help="copy into the folder also data files that lie outside the folder of "
                          "the project file")

    sub = command("data", _data, "What the reader sees in a data file, or what a recipe makes of it.")
    sub.add_argument("file")
    sub.add_argument("--format", help="see 'starkfield formats'; default: detected")
    sub.add_argument("--part", help="number or label of one table")
    sub.add_argument("--option", action="append", metavar="NAME=VALUE",
                     help="option of the reader, e.g. skip=2")
    sub.add_argument("--recipe", help="name or .json file of a recipe")
    sub.add_argument("--set", action="append", metavar="NAME=VALUE",
                     help="a value that the recipe asks for")

    sub = command("recipe", _recipe, "List, show or start recipes (how a file becomes data).")
    sub.add_argument("action", choices=("list", "show", "new"))
    sub.add_argument("target", nargs="?", help="show: name of a recipe; new: a data file")
    sub.add_argument("--kind", help="new: kind of data, e.g. magnetization")
    sub.add_argument("--format", help="new: reader of the file; default: detected")
    sub.add_argument("--option", action="append", metavar="NAME=VALUE",
                     help="new: option of the reader")
    sub.add_argument("--user", metavar="NAME",
                     help="new: keep it in the user folder under this name")

    command("formats", _formats, "File formats that are read.")
    sub = command("symmetry", _symmetry, "Allowed parameters and level counts of a point group.")
    sub.add_argument("group", help="Schoenflies or Hermann-Mauguin, e.g. D2d; a name that starts "
                     "with a minus goes last, after '--': symmetry --J 7/2 -- -42m")
    sub.add_argument("--setting", help="axis setting, see starkfield.symmetry")
    sub.add_argument("--J", type=_j, nargs="+", default=[], help="e.g. 7/2 4")
    sub.add_argument("--kmax", type=int, default=6, help="6 for f (default), 4 for d electrons")
    sub.add_argument("--parity", type=int, choices=(1, -1), default=1,
                     help="of the states; -1 for odd numbers of f electrons (irrep labels only)")

    sub = command("convert", _convert, "Convert crystal-field parameters.")
    sub.add_argument("parameters", nargs="+", metavar="NAME=VALUE")
    sub.add_argument("--from", dest="source", default="starkfield", help="starkfield (default), "
                     "carnall, stevens, ar, a")
    sub.add_argument("--to", default="starkfield")
    sub.add_argument("--unit-from", default="cm^-1")
    sub.add_argument("--unit-to", default="cm^-1")
    sub.add_argument("--ion", help="for stevens: the ion, e.g. Er3+")
    sub.add_argument("--level", help="for stevens: the multiplet (default: ground), e.g. 4I13/2")
    sub.add_argument("--rk", type=_finite, nargs=3, metavar=("R2", "R4", "R6"),
                     help="for the bare A_n^m: <r^2> <r^4> <r^6>")
    sub.add_argument("--group", help="check the parameters and fill in those it ties")

    sub = command("spectrum", _spectrum, "Neutron or magnetic-dipole optical spectrum.")
    sub.add_argument("problem")
    sub.add_argument("--kind", choices=("neutron", "absorption", "emission"), default="neutron")
    sub.add_argument("--range", type=_finite, nargs=2, required=True, metavar=("LOW", "HIGH"),
                     help="meV for neutrons, cm^-1 for light")
    sub.add_argument("--points", type=int, default=501)
    sub.add_argument("--temperature", type=_finite, help="kelvin")
    sub.add_argument("--fwhm", type=_finite, required=True,
                     help="Gaussian width, unit of --range")
    sub.add_argument("--lorentz", type=_finite, default=0.0,
                     help="Lorentzian width (neutrons), meV")
    sub.add_argument("--Ei", type=_finite,
                     help="incident neutron energy, meV; default: no k'/k factor")

    sub = command("charges", _charges, "Point-charge parameters of a site in a CIF file.")
    sub.add_argument("cif")
    sub.add_argument("--site", help="label of the ion; not needed if there is only one candidate")
    sub.add_argument("--ion", help="replace it by another ion, e.g. Er3+")
    near = sub.add_mutually_exclusive_group()
    near.add_argument("--n", type=int, help="number of nearest ligands")
    near.add_argument("--rmax", type=_finite, help="all ligands within this distance (angstrom)")
    sub.add_argument("--axes", choices=("symmetry", "inertia", "shape"), default="symmetry")
    sub.add_argument("--z", type=_finite, nargs=3, metavar=("U", "V", "W"),
                     help="lattice direction")
    sub.add_argument("--y", type=_finite, nargs=3, metavar=("U", "V", "W"),
                     help="lattice direction")
    sub.add_argument("--bare", action="store_true", help="no shielding of <r^k>")

    command("template", _template, "Print an example problem file.")
    command("cite", _cite, "How to cite the program in published work.")

    text = "Open the desktop program (needs pip install 'starkfield[gui]')."
    sub = commands.add_parser("gui", help=text, description=text)
    sub.add_argument("project", nargs="?", help="project or problem file to open")
    sub.add_argument("--theme", choices=("system", "light", "dark"), default="system")
    sub.set_defaults(run=_gui, usage_error=sub.error)
    return parser


def main(argv=None) -> int:
    """Run a command and return its exit code (0, 1; argparse exits with 2)."""
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="starkfield: %(message)s")
    try:
        text = args.run(args)
        if text is None:                        # the desktop program prints nothing
            return 0
        text += "\n"
        if args.out:
            files.write_text(text, args.out, args.overwrite)
        else:
            sys.stdout.write(text)
        after = getattr(args, "after", None)        # what may be stopped without losing the text
        if after and (more := after()):
            if args.out:
                files.write_text(text + more, args.out, True)
            else:
                sys.stdout.write(more)
    except FileExistsError as error:
        return _fail(f"{error.filename} exists; use --overwrite to replace it")
    except OSError as error:
        return _fail(f"{error.filename}: {error.strerror}" if error.filename else str(error))
    except (ValueError, KeyError, RuntimeError, ImportError) as error:
        return _fail(error.args[0] if isinstance(error, KeyError) and error.args else str(error))
    return 0


def _fail(message) -> int:
    sys.stderr.write(f"starkfield: error: {message}\n")
    return 1


if __name__ == "__main__":
    sys.exit(main())
