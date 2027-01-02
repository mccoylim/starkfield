# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Command line: ``starkfield new|levels|predict|fit|report|data|recipe|formats|symmetry|convert|
spectrum|charges|template|cite|schema|guide|gui|mcp``.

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
    starkfield guide                            # how to work with it, for a language model
    starkfield schema project                   # JSON Schema of the project file
    starkfield gui project.json                 # the desktop program
    starkfield mcp FOLDER                       # connector for chat apps, see docs/llm.md

``python -m starkfield`` does the same as ``starkfield``. Results go to the standard output, or to
``--out FILE``; an existing file is kept unless ``--overwrite`` is given. ``--json`` gives JSON
instead of text; ``fit --json`` writes a result file for :func:`starkfield.io.load_result`, with
the problem beside the result. Problem and project files are described in :mod:`starkfield.io`,
recipes in :mod:`starkfield.recipe`. A problem or project file named ``-`` is read from the
standard input. Exit codes without ``--json``:
0 success, 1 a problem with the input or the calculation (one line on the standard error), 2 wrong
use of the command line. With ``--json``, errors are documents too and the codes say more: see
:mod:`starkfield.headless`.
"""
from __future__ import annotations

import argparse
import errno
import json
import logging
import math
import os
import re
import sys
import threading
import time
import traceback
from contextlib import contextmanager, nullcontext, redirect_stdout
from fractions import Fraction
from pathlib import Path

import numpy as np

from . import __version__, headless
from . import io as files
from ._citation import MARK, SOURCES, citation
from ._question import Question, WrongArguments, question_in
from ._question import offer
from .constants import FIELD_MOST, FIELD_USUAL

__all__ = ["main"]

METHODS = ("multistart", "lm", "de", "basinhopping", "annealing", "stages")
_QUIET, _AGAIN = 10.0, 60.0         # s: the first word of a fit that is still running, the next
default_time = None     # set by the connector: (args, method) -> max_seconds where none is given


def _json(content) -> str:
    return files._spelled(json.dumps(files._plain(content), indent=2, ensure_ascii=False))


def _mark_of_file(args) -> list[str]:
    """The comment line of a text that goes into a file; nothing on the screen."""
    return [f"# {MARK}"] if args.out else []


def _document(args, name: str, content: dict, claim: dict | None = None) -> str:
    """The JSON document of a command (:mod:`starkfield.headless`); its claim sets the exit
    code."""
    args.claim = claim
    return _json(headless.document(name, content, args.said, claim))


def _say(args, text: str) -> None:
    """A warning: on the standard error, and into the JSON document."""
    sys.stderr.write(f"starkfield: {text}\n")
    args.said.append(text)


def _stdin() -> str:
    try:
        return sys.stdin.buffer.read().decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("the standard input is not UTF-8 text") from None


def _problem(name: str, text: str | None = None) -> files.Problem:
    """The problem file ``name``, or that on the standard input for "-" (``text``: as read)."""
    if name != "-":
        return files.load_problem(name)
    try:
        return files.parse_problem(_stdin() if text is None else text)
    except ValueError as error:
        raise ValueError(f"standard input: {error}") from None


def _ask(args, message: str, answers: list[dict]):
    """A missing input of the command line: a question under --json, else wrong use."""
    if args.json:
        raise Question(message, answers)
    args.usage_error(message)


# ---------------------------------------------------------------- commands: arguments -> text

def _solvable(args, problem, field) -> None:
    """Refuse what would give levels that nobody can mean: of a field that no magnet reaches, or
    without spin-orbit coupling."""
    largest = 0.0 if field is None else max(map(abs, field))
    if not largest <= FIELD_MOST:
        raise headless.Usage(f"--field: {largest:g} T is beyond any laboratory magnet that keeps "
                             f"its sample (more than {FIELD_MOST:g} T is refused); the field is in "
                             "tesla. Is this number in gauss or oersted?")
    if largest > FIELD_USUAL:
        _say(args, f"check the input: a field of {largest:g} T is above {FIELD_USUAL:g} T, which "
                   "only pulsed magnets pass. Is it in gauss or oersted?")
    if text := problem.no_spin_orbit():
        raise ValueError(text)
    from .check import advice
    try:
        params = problem.params()
    except ValueError:                  # said by the solver itself
        return
    for text in advice(problem, [], params):
        _say(args, f"check the input: {text}")


def _g_values(tensor) -> dict:
    """The principal |g| of a doublet, each with its axis in the frame of the crystal field; for an
    axial or isotropic doublet also g parallel and perpendicular."""
    values = [float(v) for v in tensor.values]
    axes = [a if a[np.argmax(np.abs(a))] > 0 else -a for a in tensor.axes.T]
    out = {"principal": [{"value": v, "axis": np.round(a, 12) + 0.0}
                         for v, a in zip(values, axes)]}
    same = 1e-6 * max(values[-1], 1.0)
    for one, pair in ((0, (1, 2)), (2, (0, 1))):
        if abs(values[pair[0]] - values[pair[1]]) < same:
            isotropic = abs(values[one] - values[pair[0]]) < same
            out |= {"parallel": values[one], "perpendicular": sum(values[i] for i in pair) / 2,
                    "parallel_axis": None if isotropic else out["principal"][one]["axis"]}
            break
    return files._plain(out)


def _say_estimate(args, problem) -> None:
    if problem.point_charges:
        _say(args, "the parameters are point-charge estimates of a structure (the key "
                   "point_charges of the project): good for signs and orders of magnitude only")


def _calculated(problem, errors: bool = False, spectra: bool = False) -> dict:
    """The claim of numbers calculated from ``problem``."""
    return headless.calculated_claim(problem.free, errors, problem.basis, spectra,
                                     problem.point_charges)


#: how a file of "fit --json" is known from a project file
_RESULT_FILE = r'"format"\s*:\s*"starkfield-result"'
_BASIS = {"full": "all states of the shell", "term": "one LS term, no mixing with other terms",
          "multiplet": "one multiplet, no J mixing"}


def _of_fit(path: str, text: str) -> tuple[files.Problem, dict]:
    """The project of a result of "fit --json" with the fitted values in it, and what
    :func:`_fitted` says of the fit (claim, warnings, notes, solutions)."""
    fit = _fitted(path, text)
    kept = fit["record"].get("problem")
    if not kept:
        raise ValueError(f"{path}: the result file has no project in it; write it with "
                         "'starkfield fit --json --out FILE'")
    problem = files.parse_problem(json.dumps(kept),
                                  None if path == "-" else Path(path).parent)
    known = problem.hamiltonian._known                  # not the widths or shifts of a data set
    problem.parameters |= {n: v for n, v in fit["record"]["result"]["params"].items()
                           if n in known and n not in problem.ties}
    problem.point_charges = []                          # the claim of the fit says what was held
    return problem, fit


def _doubts_of(fit) -> list[str]:
    """The misfit and the warnings of a fit, under the line that holds its state_text."""
    claim = fit["claim"]
    said = claim["state_text"].lower()
    return [f"misfit: the model misses {name} "
            + (f"by a factor {factor:.3g}" if factor >= 1.05 else "slightly")
            for name, factor in claim["misfit"].items()] + [
        f"warning: {text}" for text in fit["warnings"] if text.lower() != said]


def _without_errors(fit: dict) -> str:
    """Said with the levels of a fit: they are numbers without the errors that the claim of the fit
    speaks of."""
    record = fit["record"]
    level = "fitted_by" in record or "state" not in record["result"]    # predict refuses those
    return ("The energies and g values here have no error bars; "
            + ("fit again without --certify and --method stages, then " if level else "")
            + "`starkfield predict FILE` gives them, where the fit has errors.")


def _said_of(args, problem, fit) -> list[str]:
    """What the numbers of "levels" as text do not show by themselves."""
    group = problem.hamiltonian.group
    axes = f"{group.name}, {group._axes()}" if group else "no point group: nothing fixes them"
    lines = [f"basis: {problem.basis} ({_BASIS[problem.basis]})",
             "parameters: H = sum B^k_q C^k_q (Racah) in cm^-1, whatever the file was written in",
             f"axes: {axes}"]
    if fit:
        claim = fit["claim"]
        lines.append(f"of the fit in {Path(args.problem).name}: {claim['state']}. "
                     f"{claim['state_text']}")
        lines += _doubts_of(fit)
        if len(fit["solutions"]) > 1:
            lines.append(f"the first of {len(fit['solutions'])} solutions of the fit")
        lines.append(_without_errors(fit))
    return lines


def _levels(args) -> str:
    if args.json and (args.eigenvectors or args.latex):
        args.usage_error("--json has its own form: leave out --eigenvectors and --latex")
    raw = _stdin() if args.problem == "-" else Path(args.problem).read_text(
        encoding="utf-8-sig", errors="replace")
    if re.search(_RESULT_FILE, raw):
        problem, fit = _of_fit(args.problem, raw)
    else:
        problem, fit = _problem(args.problem, raw), None
    _solvable(args, problem, args.field)
    _say_estimate(args, problem)
    scheme = problem.solve(**({} if args.field is None else {"B": args.field}))
    options = {"unit": args.unit, "zero": "absolute" if args.absolute else "ground"}
    if args.json:
        rows = scheme._rows(options["unit"], options["zero"], args.components)
        names = ("level", "energy", "degeneracy", "irrep", "multiplet", "composition")
        group = problem.hamiltonian.group
        content = {"ion": problem.ion, "basis": problem.basis, "group": problem.group,
                   "setting": problem.setting, "axes": group._axes() if group else None,
                   "field": scheme.B, **options, "params": scheme.params, "params_unit": "cm^-1",
                   "convention": "starkfield",
                   "levels": [dict(zip(names, row)) for row in rows]}
        for entry in content["levels"] if args.field is None else ():
            if entry["degeneracy"] == 2:
                try:
                    entry["g"] = _g_values(scheme.g_tensor(entry["level"]))
                except ValueError:          # it has the energy of another level
                    pass
        if fit:
            notes = list(fit["notes"])
            if len(fit["solutions"]) > 1:
                notes.append(f"The fit has {len(fit['solutions'])} solutions: these are the "
                             "levels of the first.")
            notes.append(_without_errors(fit))
            content |= {"warnings": fit["warnings"], "notes": notes}
        return _document(args, "levels", content, fit["claim"] if fit else _calculated(problem))
    if args.eigenvectors:
        text = scheme.eigenvector_table(components=args.components, latex=args.latex, **options)
    else:
        table = scheme.to_latex if args.latex else scheme.to_table
        text = table(components=args.components, **options)
    mark = "%" if args.latex else "#"
    return "\n".join([text, *(f"{mark} {line}" for line in _said_of(args, problem, fit))])


def _settings(items, option: str) -> dict:
    """{NAME: value} of repeated NAME=value arguments."""
    out = {}
    for item in items or ():
        name, equals, value = item.partition("=")
        if not equals or not name or not value or name in out:
            raise headless.Usage(f"cannot read {item!r}; write {option} NAME=value, each name once")
        out[name] = files.read_value(value)
    return out


def _set_values(problem: files.Problem, items) -> None:
    """--set [SET.]NAME=VALUE: a value of a data set of the project, before what its file says."""
    from ._steps import steps
    given: dict[str, dict] = {}
    names = [e["name"] for e in problem.data]
    for key, value in _settings(items, "--set").items():
        dataset, dot, name = key.partition(".")
        if len(names) == 1 and (not dot or dataset not in names and (dataset == "units"
                                                                     or dataset in steps())):
            dataset, name = names[0], key
        elif not dot or dataset not in names:
            raise headless.Usage(f"--set {key}=...: write SET.NAME=VALUE with SET one of the data "
                                 f"sets of the project ({', '.join(names) or 'it has none'})")
        given.setdefault(dataset, {})[name] = value
    if given:
        from .recipe import Recipe
        problem.data = [e | {"recipe": Recipe.from_dict(e["recipe"]).filled(
            **given[e["name"]]).to_dict()} if e["name"] in given else e for e in problem.data]


def _fit_options(args, problem, data: bool) -> dict:
    """The arguments of ``fit``: those of the command line before those of the project."""
    given = {"method": args.method, "seed": args.seed, "n_starts": args.starts,
             "max_seconds": args.max_seconds, "workers": args.workers}
    options = ({"method": "multistart", "seed": 0} | problem.search
               | {n: v for n, v in given.items() if v is not None})
    if default_time and args.max_seconds is None:
        if seconds := default_time(args, options["method"]):
            options["max_seconds"] = seconds
    if data and options["method"] == "stages":
        raise headless.Usage("--method stages is for fits of levels only")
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


def _causes(result, limit: float, missed: bool, said: list | None = None) -> list[str]:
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
        failed = f"the search for causes failed ({error}); the result stands."
        sys.stderr.write(f"starkfield: {failed}\n")
        if said is not None:
            said.append(failed)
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


_SPREAD = {"rms": "root mean square of calculated - observed level energies",
           "sigma": "root of the sum of their squares over the degrees of freedom"}


def _fit_units(result) -> dict:
    """The units and the meaning of the numbers of a fit, for its JSON document."""
    return {"units": {"params": "cm^-1", "convention": "starkfield", "covariance": "(cm^-1)^2",
                      "level_energies": "cm^-1", "rms": "cm^-1", "sigma": "cm^-1",
                      "table": "level energies in cm^-1, other data in the units of their files"},
            "definitions": _SPREAD}


def _units_line(result) -> str:
    """The same, as the line under a fit printed as text."""
    said = ("Units: parameters, bounds and level energies in cm^-1, starkfield convention (H = sum "
            "B^k_q C^k_q, Racah normalised); other data in those of their files.")
    if np.isfinite(getattr(result, "sigma", math.nan)):
        said += f" Of the first line, in cm^-1: rms = {_SPREAD['rms']}, sigma = {_SPREAD['sigma']}."
    return said + " In another convention or unit: starkfield convert --result (fit --json)."


def _fit(args) -> str:
    problem = _problem(args.problem)
    _set_values(problem, args.set)
    options = _fit_options(args, problem, bool(problem.data))
    held = [n for n in problem.point_charges if n not in problem.free]
    if held:
        _say(args, f"{', '.join(held)} are not fitted and stay point-charge estimates")
    if problem.data and args.certify:
        raise headless.Usage("--certify proves global minima of level fits only; remove it, or the "
                             "data sets")
    level_only = args.certify or options["method"] == "stages"
    if (args.explain and not level_only and args.max_seconds is not None
            and options["method"] != "multistart"):
        # a method that takes no time limit: --max-seconds is then that of the search for causes
        if not args.max_seconds > 0:
            raise headless.Usage("max_seconds must be positive")
        del options["max_seconds"]
    try:                                        # only the import of the fit, not the fit itself
        fit = problem.level_fit() if level_only else problem.data_fit()
    except ModuleNotFoundError as error:
        raise ValueError(f"fits are not available in this installation ({error})") from None
    for text in getattr(getattr(fit, "problem", None), "checked", ()):    # before the fit runs
        _say(args, f"check the input: {text}")
    with _still_fitting(options) as callback:
        args.stage = "fit"
        fit, result = files.run_fit(problem, options, callback, fit=fit)
    limit = args.max_seconds or (default_time and options.get("max_seconds")) or 120.0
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
        args.claim = headless.fit_claim(result, _LEVEL_ONLY if level_only else "",
                                        held if level_only else ())
        beside = {"problem": problem.to_dict()} | ({"assumed": assumed} if problem.data else {})
        beside |= {"fitted_by": _LEVEL_ONLY} if level_only else {}
        beside |= {"levels": levels} if levels else {}
        beside |= _fit_units(result)
        causes, notes = [], list(getattr(result, "notes", None) or ())
        if explain:                         # one JSON document: it holds the causes too
            causes = _causes(result, limit, missed, args.said)
        elif missed:
            sys.stderr.write(f"starkfield: {missed_text}\n")
            notes.append(missed_text)
        beside |= {"possible_causes": causes} if causes else {}
        said = list(dict.fromkeys([*getattr(result, "warnings", ()), *args.said]))
        return files._spelled(files._result_text(result.to_dict(), claim=args.claim, warnings=said,
                                                 notes=notes, **beside)).rstrip("\n")
    lines = [f"  {name}: {what}" for name, said in assumed.items() for what in said]
    text = "\n".join([*([_LEVEL_ONLY, ""] if level_only else []), result.summary(),
                      *([_units_line(result)] if getattr(result, "params", None) else []),
                      *(["", level_summary(result)] if levels else []),
                      *(["", "assumed:", *lines] if lines else []),
                      *(["", missed_text] if missed and not args.explain else [])])
    if explain:                             # printed after the result, which is safe by then
        args.after = lambda: _causes_text(_causes(result, limit, missed))
    return text


def _report(args) -> str:
    from .report import write_report
    if args.problem == "-" and not args.out:
        args.usage_error("with the project on the standard input, name the report with --out")
    problem = _problem(args.problem)
    _set_values(problem, args.set)
    path = Path(args.problem)
    target = Path(args.out) if args.out else path.with_name(f"{path.stem}_report")
    args.out = None                                      # main() must not write there
    single = target.suffix.lower() in (".html", ".htm")
    if not args.overwrite and (target if single else target / "report.html").exists():
        raise FileExistsError(17, "File exists", str(target))     # before the fit, not after
    options = _fit_options(args, problem, True)
    fit = problem.data_fit()
    args.stage = "fit"
    with _still_fitting(options) as callback:
        result = fit.fit(**options, callback=callback)
    written = write_report(result, problem, target, fit_options=options,
                           overwrite=args.overwrite, include_outside=args.include_outside)
    if args.json:
        return _document(args, "report", {"files": [str(p) for p in written],
                                          "warnings": result.warnings},
                         headless.fit_claim(result))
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


def _read_claim() -> dict:
    return headless.claim("read", "What the reader sees in the file, or what the recipe makes of "
                          "it. Nothing was fitted or judged.", "the numbers of the file")


def _data(args) -> str:
    from .readers import _holds, _uncertain, read_all
    from .recipe import Recipe, find
    reader = _settings(args.option, "--option")
    path = Path(args.file)
    if args.recipe:
        if args.format or args.part is not None or args.option:
            raise headless.Usage("--recipe says how to read the file: leave out --format, "
                                 "--part and --option")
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
            content["warnings"] = [f"check the input: {t}" for t in said]
            return _document(args, "data", content, _read_claim())
        return "\n".join(
            [f"{path.name} with the recipe {args.recipe}: {data.kind}, {len(data)} data",
             "rows after each step: " + ", ".join(f"{k} {v}" for k, v in content["rows"].items()),
             *(f"  {line}" for line in data.history),
             *(f"  assumed: {a}" for a in data.assumed), *(f"  note: {n}" for n in data.notes),
             *(f"  check: {t}" for t in said)])
    if args.set:
        raise headless.Usage("--set goes with --recipe")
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
        content = {"file": path.name, "format": tables[0].format, "recipes": marked,
                   "tables": [{"label": t.label, "rows": len(t), "units": t.units,
                               "columns": list(t.columns), "text": list(t.text),
                               "meta": {k: str(v) for k, v in t.meta.items()
                                        if not k.startswith("_")},
                               "notes": t.notes} for t in tables]}
        return _document(args, "data", content, _read_claim())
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
        known, broken, unread = {}, [], {}
        for name, path in library(Path.cwd(), unread).items():
            try:
                known[name] = Recipe.load(path)
            except ValueError as error:                  # one bad file does not hide the others
                broken.append(f"{name}: cannot be read: {error}")
                unread[name] = str(error)
        if args.json:
            for line in broken:
                _say(args, line)
            found = {n: {"kind": r.kind, "title": r.title, "asks": r.asks(),
                         "optional": r.optional()}
                     for n, r in known.items()}
            # under a name that no recipe can have
            return _json(found | ({".broken": unread} if unread else {}))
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
    given = _settings(args.set, "--set")
    if set(given) - {"part"}:
        args.usage_error("--set of recipe new takes only part=; give the other values to "
                         "'starkfield data --recipe'")
    recipe, notes = propose(args.target, args.kind, args.format,
                            part=given.get("part"), reader=_settings(args.option, "--option"))
    if recipe.asks():
        notes.append("give for each file: " + " ".join(f"{n}=..." for n in recipe.asks()))
        if said := recipe.header_says(args.target):
            notes.append(said)
    for note in notes:
        sys.stderr.write(f"starkfield: {note}\n")
    if choose := [arg for arg, name in recipe.columns.items()
                  if "?" in ([name] if isinstance(name, str) else name)]:
        args.code = 3                       # under --json: not a recipe that can be used as is
    args.written = {"notes": notes, "to_choose": choose}
    if args.user:
        if args.out or not NAME.fullmatch(args.user):
            raise headless.Usage("--user takes a plain name, and goes without --out")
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
        return _document(args, "symmetry", content, headless.claim(
            "exact", "What the point group allows: group theory, not a calculation of a crystal.",
            "exact"))
    lines = [f"{group.name} ({group.hm}), {group.order} operations",
             f"free parameters up to k = {args.kmax}: {' '.join(content['free']) or 'none'}"]
    lines += [f"  {name} = {' + '.join(f'{c:.10g} {n}' for n, c in tie.items())}"
              for name, tie in ties.items()]
    for j, irreps in content["levels"].items():
        parts = ", ".join(f"{n} {label} (g = {d})" for label, n, d in irreps)
        lines.append(f"J = {j}: {sum(n for _, n, _ in irreps)} levels: {parts}")
    return "\n".join(lines)


#: the Hamiltonian of each convention, for "convert -h"
_HAMILTONIANS = """\
The Hamiltonian of each convention, with C^k_q = sqrt(4 pi/(2k+1)) Y_kq (Racah normalisation,
Condon-Shortley phases), k = 2, 4, 6, and B, S the numbers named B_kq and B_kq i (S_kq):
  starkfield  H = sum over q = -k..k of B^k_q C^k_q, with B^k_-q = (-1)^q conj(B^k_q); for q > 0
              B (C_q + (-1)^q C_-q) + i S (C_q - (-1)^q C_-q)
  carnall     for q > 0: B (C_-q + (-1)^q C_q) + i S (C_-q - (-1)^q C_q)
              (so the starkfield B^k_q is (-1)^q (B - i S))
  stevens     H = sum B_n^m O_n^m on one J multiplet; B_n^m = theta_n A_n^m<r^n>
  ar          the numbers are A_n^m<r^n>
  a           the bare A_n^m; needs --rk
"wybourne" is refused: papers use the name for both the starkfield and the carnall form.
More: starkfield guide conventions"""


def _convert(args) -> str:
    from .field import CrystalField, convert, unit_factor
    from .ion import Ion
    params, fit = {}, None
    if args.result:
        changed = (args.source, args.unit_from) != ("starkfield", "cm^-1")
        if args.parameters or args.group or changed:
            args.usage_error("--result holds the parameters, in cm^-1 and the starkfield "
                             "convention: leave out NAME=VALUE, --from, --unit-from and --group")
        fit = _fitted(args.result)
        params, args.ion = fit["params"], args.ion or fit["ion"]
        if fit["left"]:
            _say(args, f"not converted (no crystal-field parameters): {', '.join(fit['left'])}")
    elif not args.parameters:
        args.usage_error("give the parameters as NAME=VALUE, or --result FILE")
    for item in args.parameters:
        name, _, value = item.partition("=")
        if name in params:
            raise headless.Usage(f"{name} is given twice")
        try:
            params[name] = _finite(value)
        except ValueError:
            raise headless.Usage(f"cannot read {item!r}; write B20=400") from None
    ion = Ion(args.ion) if args.ion else None
    if args.level and not ion:
        raise headless.Usage("--level needs --ion")
    if args.group:                                        # checks, and fills in tied parameters
        params = CrystalField(params, group=args.group, convention=args.source).params
    factor = unit_factor(args.unit_from, args.unit_to)

    def converted(values):
        found = convert(values, args.source, args.to, ion, rk=args.rk, level=args.level)
        out = {n: v * factor for n, v in found.items()}
        if not all(map(math.isfinite, out.values())):
            raise ValueError("the converted numbers are not finite: check --rk, --level and the "
                             "size of the values")
        return out
    out = converted(params)
    wide = {}                  # errors, scaled errors: the change is linear, name by name
    for key, said in (fit["errors"] if fit else {}).items():
        wide[key] = {}
        for name, error in said.items():
            new, times = next((n, f) for n, f in converted({name: 1.0}).items() if f)
            wide[key][new] = abs(times) * error
    shown, scaled = wide.get("errors", {}), wide.get("scaled_errors", {})
    out = {n: v for n, v in out.items() if v or n in shown}
    # every solution of the fit, the one of "params" first; the file has errors for that one only
    others = [{"params": converted(s["params"]), "chi2": s.get("chi2")}
              for s in (fit["solutions"] if fit else [])[1:]]
    claim = fit["claim"] if fit else None
    basis = fit["record"].get("problem", {}).get("basis") if fit else None
    # Stevens parameters are operators of one multiplet; "ar" and "a" are only a change of factors
    left_out = ("These Stevens parameters are of one J multiplet and leave out the J mixing of the "
                f"fit (basis {basis}): levels of the multiplet calculated from them differ from "
                "those of the fit."
                if args.to.lower() == "stevens" and basis in ("full", "term") else "")
    if args.json:
        content = {"convention": args.to, "unit": args.unit_to, "params": out, **wide}
        if fit:
            notes = list(fit["notes"])
            if others:
                content["other_solutions"] = others
                notes.append(f"The fit has {len(others) + 1} solutions: params is the first, "
                             "other_solutions are the rest. The result file has errors for the "
                             "first only.")
            notes += [left_out] if left_out else []
            content |= {"warnings": fit["warnings"], "notes": notes}
        return _document(args, "conversion", content, claim or headless.claim(
            "exact", "The same parameters in another convention or unit; says nothing about how "
            "good they are.", "exact for the parameters given"))
    head = [*_mark_of_file(args), f"# convention {args.to}, unit {args.unit_to}"]
    if claim:
        head.append(f"# of the fit in {Path(args.result).name}: {claim['state']}. "
                    f"{claim['state_text']}")
        head += [f"# {line}" for line in _doubts_of(fit)]
        head += [f"# note: {left_out}"] if left_out else []
        if shown:
            head.append("# +- error from the sigmas (enlarged for a misfit); scaled: times "
                        "sqrt(chi2/dof)")
        if others:
            head.append(f"# solution 1 of {len(others) + 1}; the others follow")

    def line(name, value):
        text = f"{name:<6s} {value:.8g}"
        if name in shown:
            text += f" +- {shown[name]:.4g}"
        if name in scaled:
            text += f" (scaled +- {scaled[name]:.4g})"
        return text
    body = [line(n, v) for n, v in out.items()]
    for i, other in enumerate(others, 2):
        chi2 = "" if other["chi2"] is None else f", chi2 = {other['chi2']:.6g}"
        body.append(f"# solution {i}{chi2}; the file has no errors for it")
        body += [f"{n:<6s} {v:.8g}" for n, v in other["params"].items() if v or n in shown]
    return "\n".join(head + body)


def _fitted(path: str, text: str | None = None) -> dict:
    """What "convert --result" and "levels" take of a result file of "fit --json" ("-": standard
    input; text: as read): "params" (the crystal-field ones) with "errors" {"errors",
    "scaled_errors"}, "claim", "ion", "left" (other parameters), "warnings", "notes", "solutions"
    and "record", the whole document."""
    from .symmetry import parse_param
    if path == "-":
        record = files._result_record("standard input", _stdin() if text is None else text)
    else:
        record = files._result_record(path, text)
    result = record.get("result")
    if not (isinstance(result, dict) and isinstance(result.get("params"), dict)
            and all(isinstance(v, int | float) for v in result["params"].values())):
        raise ValueError(f"{path}: the result file is damaged: it has no 'result' with 'params' "
                         "of numbers; write it anew with 'starkfield fit --json --out FILE'")

    def field(values):
        out = {}
        for name, value in values.items():
            try:
                parse_param(name)
            except ValueError:
                continue
            out[name] = value
        return out
    params = field(result["params"])
    errors = {key: {n: e for n, e in field(result.get(key) or {}).items() if e is not None}
              for key in ("errors", "scaled_errors")}
    claim = record.get("claim")
    if claim is None and "state" in result:
        claim = headless.record_claim(result)
    if claim is None:
        claim = headless.claim("level_fit", "Of a fit that does not say whether its parameters "
                               "are determined.", "not stated")
    said = {key: list(dict.fromkeys([*(record.get(key) or ()), *(result.get(key) or ())]))
            for key in ("warnings", "notes")}
    return {"params": params, "errors": errors, "claim": claim, **said, "record": record,
            "ion": record.get("problem", {}).get("ion"),
            "left": [n for n in result["params"] if n not in params],
            "solutions": [{"params": field(s["params"]), "chi2": s.get("chi2")}
                          for s in result.get("solutions") or () if s.get("params")]}


def _spectrum(args) -> str:
    problem = _problem(args.problem)
    temperature = args.temperature if args.temperature is not None else problem.temperature
    if temperature is None:
        raise Question("give --temperature, or 'temperature' in the problem file", offer(
            "temperature", {None: "temperature of the sample in kelvin, or 'temperature' in the "
                                  "problem file"}, "--temperature VALUE"))
    low, high = args.range
    if not low < high or args.points < 2:
        raise headless.Usage("--range needs low < high, and --points at least 2")
    _solvable(args, problem, None)
    _say_estimate(args, problem)
    if not temperature > 0:
        raise headless.Usage(f"the temperature must be above 0, in kelvin, not {temperature:g}")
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
            raise headless.Usage("--lorentz is for neutron spectra")
        run = absorption_spectrum if args.kind == "absorption" else emission_spectrum
        y = run(Transitions(scheme), x, temperature, args.fwhm)
        head = ["wavenumber (cm^-1)", "cross-section (cm^2)" if args.kind == "absorption"
                else "photon rate (s^-1 cm)"]
        note = "magnetic-dipole transitions only, orientation average, refractive index 1"
    if args.json:
        content = {"kind": args.kind, "temperature": temperature, "note": note,
                   "x": x, "y": y, "x_label": head[0], "y_label": head[1]}
        return _document(args, "spectrum", content | {"notes": [note]},
                         _calculated(problem, spectra=True))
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
                raise headless.Usage(f"{option} {item}: from {start:g} to {stop:g} in steps of "
                                     f"{step:g} goes nowhere; write start:stop:step with a step "
                                     "towards the stop")
            count = (stop - start) / step
            if count > 100_000:
                raise headless.Usage(f"{option} {item}: more than 100000 values; take a larger "
                                     "step")
            out += [round(start + step * i, 12) for i in range(int(count + 1e-9) + 1)]
        else:
            raise headless.Usage(f"{option} {text}: cannot read {item!r}; write numbers as 2, "
                                 "2,10,20 or 0:7:0.1 (start:stop:step)")
    return out


def _predict(args) -> str:
    from .predict import predict
    target, args.out = args.out, None                    # main() must not write there
    if target and not args.overwrite and (Path(target).is_file()
                                          or (Path(target) / "notes.txt").exists()):
        raise FileExistsError(17, "File exists", target)         # before the work, not after
    errors, intensity = _settings(args.error, "--error"), _settings(args.intensity, "--intensity")
    raw = _stdin() if args.file == "-" else Path(args.file).read_text(encoding="utf-8-sig",
                                                                  errors="replace")
    if not re.search(_RESULT_FILE, raw):
        source = _problem(args.file, raw)
        _say_estimate(args, source)
    elif args.file == "-":
        source = files._result_record("standard input", raw)
    else:
        source = args.file
    found = predict(
        source, args.quantity or ["levels"], T=_values(args.T, "--T"),
        B=_values(args.B, "--B"), field=args.field, direction=args.direction, unit=args.unit,
        window=args.window, resolution=args.resolution, gamma=args.lorentz, Ei=args.Ei,
        Q=args.Q if args.Q is not None else 0.0, upper=args.upper, intensity=intensity or None,
        pol=args.pol, n=args.n, local=args.local, frequency=args.frequency, plane=args.plane,
        angles=_values(args.angles, "--angles"), b_max=args.b_max, errors=errors or None,
        level=args.level, draws=args.draws, seed=args.seed)
    written = [str(p) for p in found.to_csv(target, args.overwrite)] if target else []
    if args.json:
        claim = (headless.record_claim(json.loads(raw)["result"]) if found.state
                 else _calculated(source, bool(errors), bool(
                     {"neutron", "absorption", "emission", "lines"} & set(args.quantity or ()))))
        return _document(args, "prediction",
                         found.to_dict() | ({"files": written} if target else {}), claim)
    return "\n".join([found.summary(),
                      *(["", "written:", *(f"  {p}" for p in written)] if target else [])])


#: options of 'new' that belong to one source only: option -> the source
_NEW_ONLY = {"site": "cif", "charge": "cif", "rmax": "cif", "block": "cif",
             "convention": "parameters", "basis": "parameters"}     # basis: or --levels alone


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
    if wrong := [f"--{n}" for n, of in _NEW_ONLY.items()
                 if getattr(args, n) and of != source and (n, source) != ("basis", None)]:
        args.usage_error(f"{', '.join(wrong)} cannot be used here")
    if args.group and args.cif:
        args.usage_error("--group cannot be used with --cif: the group is that of the site")
    if not args.cif and not args.ion:
        args.usage_error("say which ion with --ion")
    wanted, answers = [], []
    if (args.parameters or args.levels) and not args.unit:
        wanted.append("the unit of the energies with --unit")
        answers += offer("unit", dict.fromkeys(("cm^-1", "meV", "K", "GHz", "THz"),
                                               "the unit of the energies"), "--unit VALUE")
    if args.parameters and not args.convention:
        wanted.append("the convention of the parameters with --convention")
        answers += offer("convention", {"starkfield": "B^k_q of Racah normalised tensors, as here",
                                        "carnall": "Carnall's B^k_q: C_-q + (-1)^q C_q",
                                        "stevens": "Stevens B_n^m of one multiplet",
                                        "ar": "A_n^m <r^n>"}, "--convention VALUE")
    if wanted:
        _ask(args, "say " + " and ".join(wanted), answers)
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
        start = prepare.from_levels(args.ion, levels, group=args.group, unit=args.unit,
                                    basis=args.basis or "full")
    problem, notes = start.problem, start.notes
    if source and args.levels:
        _, said = prepare._add_levels(problem, levels, args.unit)
        notes = [*notes, *said]
    target, args.out = args.out, None                    # main() must not write there
    if target:
        files.save_problem(problem, target, args.overwrite)
    if args.json:
        what = {"cif": "Its parameters are point-charge estimates from the structure, good for "
                       "signs and orders of magnitude.",
                "parameters": "Its parameters are the values given.",
                None: "It has observed levels and no parameter values yet."}[source]
        return _document(args, "new",
                         {"file": target, "problem": problem.to_dict(), "notes": notes},
                         headless.claim("start", "A project to start from; nothing was fitted. "
                                        + what, "not a result"))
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
            labels = ", ".join(found or [s.label for s in crystal.sites])
            raise Question(f"choose the ion with --site ({labels})", offer(
                "site", {label: "a site of the CIF" for label in found or labels.split(", ")},
                "--site VALUE"))
        site = found[0]
    centre = next((s for s in crystal.sites if s.label == site), None)
    if args.ion is None and centre and not (centre.oxidation and centre.oxidation > 0):
        raise Question(f"say which ion sits on {site} with --ion: the file gives it no positive "
                       "charge", offer("ion", {None: "the ion, e.g. Er3+"}, "--ion VALUE"))
    if args.n is None and args.rmax is None:
        raise Question("say which ligands to use: --n NUMBER or --rmax ANGSTROM", [
            *offer("n", {None: "number of nearest ligands"}, "--n VALUE"),
            *offer("rmax", {None: "largest ligand distance in angstrom"}, "--rmax VALUE")])
    charges = _settings(args.charge, "--charge")
    known = {s.label for s in crystal.sites} | {s.element for s in crystal.sites}
    if wrong := [n for n, q in charges.items() if n not in known or not isinstance(q, int | float)]:
        raise headless.Usage(f"--charge {wrong[0]}: write NAME=VALUE with NAME a site or element "
                             f"of the CIF ({', '.join(sorted(known))}) and VALUE its charge in e, "
                             "such as -2")
    rk = None if args.rk is None else dict(zip((2, 4, 6), args.rk))
    if rk and not all(v > 0 for v in args.rk):
        raise headless.Usage("--rk: <r^2> <r^4> <r^6> in angstrom^2, ^4 and ^6 are positive")
    env = crystal.environment(site, n=args.n, rmax=args.rmax, ion=args.ion,
                              charges=charges or None)
    direction = {k: crystal.cartesian(v) for k, v in (("z", args.z), ("y", args.y)) if v}
    env = env.choose_axes(args.axes, **direction)
    found = point_charge_field(env, shielding=not args.bare, rk=rk)
    params = {n: v for n, v in found.items() if v}
    radial = ("<r^k> as given, no shielding" if rk else
              f"tabulated <r^k>, {'not ' if args.bare else ''}shielded")
    content = {"ion": env.ion, "site": site, "site_symmetry": crystal.site_symmetry(site),
               "ligand_symmetry": env.find_symmetry()[1], "axes": env.axes, "unit": "cm^-1",
               "convention": "starkfield", "radial_integrals": radial, "params": params,
               "ligands": [{"label": label, "charge": q, "distance": d, "vector": v}
                           for label, q, d, v in zip(
                               env.labels, env.charges, env.distances, env.vectors)]}
    if args.json:
        content["notes"] = ["point-charge estimate, reliable for signs and orders of magnitude "
                            "only"]
        return _document(args, "charges", content, headless.claim(
            "estimate", "Parameters of a point-charge model, not measured or fitted: do not "
            "quote levels or g values calculated from them as results.",
            "signs and orders of magnitude only"))
    lines = [*_mark_of_file(args),
             "# point-charge estimate, cm^-1, starkfield convention",
             "# reliable for signs and orders of magnitude only",
             f"# {env.ion} at {site}: site symmetry {content['site_symmetry']}, ligands "
             f"{content['ligand_symmetry']}",
             f"# radial integrals: {radial}"]
    lines += [f"# {axis} axis (x || a, b in the xy plane): " + " ".join(f"{c:.4f}" for c in row)
              for axis, row in zip("xyz", env.axes)]
    lines += [f"# ligand {label} charge {q:g} at {d:.4f} angstrom"
              for label, q, d in zip(env.labels, env.charges, env.distances)]
    return "\n".join(lines + [f"{n:<6s} {v:.4f}" for n, v in params.items()])


def _template(args) -> str:
    return files.template("json" if args.json else "text").rstrip("\n")


def _cite(args) -> str:
    if args.json:
        return _document(args, "cite", {"bibtex": citation(bibtex=True)})
    return "\n\n".join([MARK, citation(bibtex=True), SOURCES])


def _schema(args) -> str:
    from .schema import schema
    return _json(schema(args.what))


def _guide(args) -> str:
    text = headless.guide(args.topic)
    if args.json:
        return _document(args, "guide", {"topic": args.topic, "topics": headless.TOPICS,
                                         "text": text})
    return text.rstrip("\n")


# ---------------------------------------------------------------- parser

def _finite(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError
    return value


_finite.__name__ = "finite number"


def _j(text: str) -> Fraction:
    # the text first: Fraction("1e300000000") computes that number
    if re.fullmatch(r"\s*\+?(\d{1,3}(\.\d{1,3})?|\d{1,3}/[12])\s*", text):
        value = Fraction(text)
        if value <= 50 and value.denominator <= 2:
            return value
    raise argparse.ArgumentTypeError(f"{text[:20]!r} is not a J: give n or n/2 from 0 to 50")


def _gui(args) -> None:
    from .gui import run
    if code := run(args.project, args.theme):
        raise RuntimeError(f"the desktop program ended with exit code {code}")


def _mcp(args) -> None:
    try:
        from mcp.server import MCPServer  # noqa: F401
    except ImportError:
        older = " and Python 3.11 or newer" if sys.version_info < (3, 11) else ""
        raise ImportError(f"starkfield mcp needs the MCP SDK{older}: "
                          "pip install 'starkfield[mcp]'") from None
    from ._connector import serve
    serve(args.folder, args.write)


def _parser(as_json: bool) -> argparse.ArgumentParser:
    class Parser(argparse.ArgumentParser):          # subparsers are of the same class
        def error(self, message):
            if as_json:                             # wrong use is a document too
                raise headless.Usage(message, self.prog)
            super().error(message)

    parser = Parser(
        prog="starkfield", description="Crystal-field levels, spectra and fits.",
        epilog="'starkfield guide' says how to work with the program, for a person or a "
               "language model; 'starkfield template' prints an example problem file; "
               "'starkfield COMMAND -h' helps.")
    parser.add_argument("--version", action="version", version=f"starkfield {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def command(name, run, text, out=("--out",), metavar="FILE",
                written="write there, not to the standard output"):
        sub = commands.add_parser(name, help=text, description=text)
        sub.set_defaults(run=run, usage_error=sub.error)
        sub.add_argument("--json", action="store_true", help="JSON instead of text")
        sub.add_argument(*out, dest="out", metavar=metavar, help=written)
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

    sub = command("levels", _levels, "Energy levels of a problem file, or of a result of "
                  "'fit --json' with its fitted values.")
    sub.add_argument("problem", help="problem file, or result of 'starkfield fit --json'")
    sub.add_argument("--unit", default="cm^-1", help="cm^-1 (default), meV, K, GHz, THz")
    sub.add_argument("--absolute", action="store_true", help="do not subtract the lowest level")
    sub.add_argument("--field", type=_finite, nargs=3, metavar=("BX", "BY", "BZ"), help="tesla")
    sub.add_argument("--components", type=int, default=2, help="of each state (default 2)")
    sub.add_argument("--eigenvectors", action="store_true", help="amplitudes of every state")
    sub.add_argument("--latex", action="store_true", help="LaTeX tabular")

    sub = command("predict", _predict, "What a measurement would show: levels, g values, "
                  "magnetisation, spectra ... of a problem file or of a result of 'fit --json', "
                  "with the uncertainty of the parameters. Fields in tesla, T in kelvin.",
                  out=("-o", "--out"), metavar="FOLDER",
                  written="make this folder, with one CSV file per table and notes.txt; with "
                          "--json the document still goes to the standard output")
    sub.add_argument("file", help="problem file, or result of 'starkfield fit --json'")
    sub.add_argument("--quantity", action="append", metavar="NAME",
                     help="levels (default), magnetization, chi, chiT, inverse_chi, "
                          "heat_capacity, neutron, absorption, emission, lines, epr; repeat it")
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
    sub.add_argument("--seed", type=_seed, default=0)

    def fit_arguments(sub):
        sub.add_argument("problem")
        sub.add_argument("--method", choices=METHODS,
                         help="default: that of the project, else multistart")
        sub.add_argument("--seed", type=_seed, help="default: that of the project, else 0")
        sub.add_argument("--starts", type=int, help="number of starting points")
        sub.add_argument("--max-seconds", type=float, metavar="S",
                         help="no new start after this time (multistart and stages); also the "
                              "limit of --certify, which has 60 s by default")
        sub.add_argument("--set", action="append", metavar="[SET.]NAME=VALUE",
                         help="a value of a data set of the project that its file lacks or "
                              "says otherwise, e.g. mh.zeros=counted")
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
                  "NAME_report, or --out) with copies of the data files, or one .html file.",
                  metavar="FOLDER", written="the folder of the report, or a file that ends in "
                  ".html; default: NAME_report")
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
    sub.add_argument("--set", action="append", metavar="part=VALUE",
                     help="new: which table of a file that holds several")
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
    sub.formatter_class, sub.epilog = argparse.RawDescriptionHelpFormatter, _HAMILTONIANS
    sub.add_argument("parameters", nargs="*", metavar="NAME=VALUE")
    sub.add_argument("--result", metavar="FILE", help="take the parameters and their errors "
                     "from a result of 'fit --json'; the errors are converted with them")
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
    sub.add_argument("--charge", action="append", metavar="NAME=VALUE",
                     help="charge (e) of a site or element of the CIF, e.g. O=-2; default: its "
                     "oxidation state. Ligands stay the atoms that the file calls negative (all "
                     "atoms if it calls none so)")
    sub.add_argument("--rk", type=_finite, nargs=3, metavar=("R2", "R4", "R6"),
                     help="your own <r^2> <r^4> <r^6> in angstrom^k, used as given (no shielding)")

    command("template", _template, "Print an example problem file.")
    command("cite", _cite, "How to cite the program in published work.")
    sub = command("schema", _schema, "JSON Schema of a project file, a recipe file or the result "
                  "of 'fit --json'.")
    sub.add_argument("what", nargs="?", choices=("project", "recipe", "result"),
                     default="project")
    sub = command("guide", _guide, "How to work with the program, written for a language model.")
    sub.add_argument("topic", nargs="?", choices=headless.TOPICS, default="start")

    text = "Open the desktop program (needs pip install 'starkfield[gui]')."
    sub = commands.add_parser("gui", help=text, description=text)
    sub.add_argument("project", nargs="?", help="project or problem file to open")
    sub.add_argument("--theme", choices=("system", "light", "dark"), default="system")
    sub.set_defaults(run=_gui, usage_error=sub.error)

    text = ("Connector for chat apps that cannot run commands: an MCP server on standard input and "
            "output (needs pip install 'starkfield[mcp]', Python 3.11).")
    sub = commands.add_parser("mcp", help=text, description=text)
    sub.add_argument("folder", help="the only folder whose files are read (with --write: written)")
    sub.add_argument("--write", action="store_true", help="allow writing files in FOLDER")
    sub.set_defaults(run=_mcp, usage_error=sub.error)
    return parser


def main(argv=None) -> int:
    """Run a command and return its exit code. Without ``--json``: 0, 1 (argparse exits with 2).
    With it: 0, 1, 2 or 3, see :mod:`starkfield.headless`."""
    argv = sys.argv[1:] if argv is None else [str(a) for a in argv]
    # before the parser runs, whose errors have to be documents too
    as_json = any(a.startswith("--j") and "--json".startswith(a) for a in argv)
    logging.basicConfig(level=logging.WARNING, format="starkfield: %(message)s")
    try:
        args = _parser(as_json).parse_args(argv)
    except headless.Usage as error:
        return _emit(headless.error_document("usage", str(error), error.where), 2)
    as_json = getattr(args, "json", False)
    args.claim, args.stage, args.said = None, "input", []
    args.code, args.written = 0, {}          # exit code, and what --out says beside the claim
    try:
        with headless.listening() if as_json else nullcontext(args.said) as args.said:
            # under --json the standard output holds the document and nothing else
            with redirect_stdout(sys.stderr) if as_json else nullcontext():
                text = args.run(args)
        if text is None:                        # the desktop program prints nothing
            return 0
        text += "\n"
        if args.out:
            files.write_text(text, args.out, args.overwrite)
            if as_json:                         # the claim is not only in the file
                _print(_written(text, args.out, args.written))
        else:
            if as_json and not text.isascii():  # readable whatever the encoding of the pipe
                text = json.dumps(json.loads(text), indent=2) + "\n"
            _print(text)
        after = getattr(args, "after", None)        # what may be stopped without losing the text
        if after and (more := after()):
            if args.out:
                files.write_text(text + more, args.out, True)
            else:
                _print(more)
    except BrokenPipeError:              # the reader has gone: nothing can be told
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 2 if as_json else 1
    except Exception as error:
        if as_json:
            return _failure(args, error)
        if isinstance(error, FileExistsError | OSError | ValueError | KeyError | RuntimeError
                      | ImportError):
            return _fail(_message(error))
        raise
    return (args.code or headless.exit_code(args.claim)) if as_json else 0


def _print(text: str) -> None:
    """Write to the standard output at once, so that a closed pipe shows here and not as the
    interpreter ends. Windows calls a reader that has gone an invalid argument."""
    try:
        sys.stdout.write(text)
        sys.stdout.flush()
    except OSError as error:
        if error.errno in (errno.EPIPE, errno.EINVAL):
            raise BrokenPipeError(errno.EPIPE, "the reader of the output has gone") from None
        raise


def _written(text: str, path: str, beside: dict = {}) -> str:
    """The short document of --json with --out: what the file says first, and its name."""
    try:
        whole = json.loads(text)
    except ValueError:
        whole = None
    whole = whole if isinstance(whole, dict) else {}
    said = {key: whole[key] for key in ("claim", "warnings", "notes") if key in whole}
    of = whole.get("document") or ("starkfield-recipe" if "recipe" in whole else whole.get("format"))
    return json.dumps(headless.document("written", {"of": of, **said, **beside,
                                                    "files": [str(path)]}, [], whole.get("claim")),
                      indent=2) + "\n"


def _message(error: Exception) -> str:
    if isinstance(error, FileExistsError):
        return f"{error.filename} exists; use --overwrite to replace it"
    if isinstance(error, OSError):
        return f"{error.filename}: {error.strerror}" if error.filename else str(error)
    if isinstance(error, KeyError) and error.args:
        return str(error.args[0])
    return str(error)


def _fail(message) -> int:
    sys.stderr.write(f"starkfield: error: {message}\n")
    return 1


def _seed(text: str) -> int:
    if not text.strip().isdigit():
        raise argparse.ArgumentTypeError(f"{text} is not a seed: give a whole number from 0 up")
    return int(text)


def _emit(document: dict, code: int) -> int:
    sys.stderr.write(f"starkfield: error: {document['error']['message']}\n")
    try:
        spelled = files._spelled(json.dumps(document, ensure_ascii=False))
        _print(json.dumps(json.loads(spelled), indent=2) + "\n")
    except BrokenPipeError:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    return code


def _failure(args, error: Exception) -> int:
    """The error document of a command under --json, and its exit code."""
    where = next((str(value) for name in ("problem", "file", "cif", "target")
                  if (value := getattr(args, name, None))), "")
    answers, message = [], _message(error)
    if question_in(error):
        kind = "question"
        answers = headless.asked(error, args.command, bool(getattr(args, "recipe", None)))
    elif isinstance(error, WrongArguments):
        kind, where = "usage", getattr(error, "where", "") or f"starkfield {args.command}"
    elif isinstance(error, OSError):
        kind, where = "file", str(error.filename or where)
    elif isinstance(error, ValueError | KeyError | ImportError) or (
            isinstance(error, RuntimeError) and args.stage == "fit"):
        kind = "fit" if args.stage == "fit" else "data"
    elif isinstance(error, MemoryError):
        kind, message = "usage", ("not enough memory for this" + (f" ({message})" if message else "")
                                  + ": ask for less (fewer --points, --draws or --workers, or "
                                  "'basis multiplet' instead of the full basis)")
    else:
        kind, message = "internal", f"{type(error).__name__}: {message}"
        traceback.print_exc()
    return _emit(headless.error_document(kind, message, where, answers),
                 3 if kind == "question" else 2)


if __name__ == "__main__":
    sys.exit(main())
