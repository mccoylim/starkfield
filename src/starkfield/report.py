# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""A fit with its data as one HTML file, CSV tables and the script that repeats it.

    problem = load_problem("project.json")
    options = {"method": "multistart", "seed": 0}
    result = problem.data_fit().fit(**options)
    write_report(result, problem, "report", fit_options=options)

The HTML file is self-contained: it runs no script and loads nothing. Figures are inline SVG and
need matplotlib; without it the report has the numbers only. Values are rounded to two digits of
their error; parameters.csv holds the full precision. The folder has copies of the
data files, so that repeat.py runs from it on another computer. Everything that comes from a file
(names, header text, notes) is escaped.
"""
from __future__ import annotations

import base64
import copy
import csv
import io
import json
import os
import logging
import math
import platform
import re
import shutil
from collections.abc import Callable, Mapping
from html import escape
from pathlib import Path

import numpy as np
import scipy

from ._citation import MARK, SOURCES, citation
from .export import replacing
from .fit.result import _ZERO, chi2_text
from .freeion import literature_set
from .gui import state, theme      # this package, names and theme import no Qt
from .gui.names import (AXIS_WORDS, BASES, KINDS, STEPS, curve_styles, from_one, minus,
                        parameter, plain, sentence, symbols, unnamed_note)
from ._steps import file_hash
from .io import Problem, _content, _relative, _renamed, save_problem
from .recipe import Recipe, _strings

log = logging.getLogger(__name__)

__all__ = ["write_report", "outside_files"]

_AXIS = {"optical-spectrum": "energy (cm^-1)", "neutron-spectrum": "energy transfer (meV)",
         "magnetization": "B (T)", "susceptibility": "T (K)", "heat-capacity": "T (K)",
         "epr-spectrum": "field (T)"}


# ---------------------------------------------------------------- small pieces

def _text(value) -> str:
    return escape(str(value), quote=True)


def _number(value, digits: int = 6) -> str:
    if value is None or not math.isfinite(value):
        return "-"
    return f"{value:.{digits}g}"


def _say(text) -> str:
    """A sentence of the package as a reader gets it: symbols and words for names of the code."""
    return minus(symbols(plain(str(text))))


def _step(line: str) -> str:
    """A line of the history of a data set, "crop: ...", with the step in words."""
    found = re.match(r"(\w+): ", line)
    if found and found[1] in STEPS:
        line = f"{STEPS[found[1]]} ({found[1]}): {line[found.end():]}"
    return line


def _files(problem: Problem) -> list[str]:
    """Every file name that the data entries of the project hold."""
    out: list[str] = []
    for entry in problem.data:
        _renamed(entry, lambda name: out.append(name) or name)
    return out


def _private(problem: Problem, folder: Path) -> Callable[[str], str]:
    """A function that takes the user's folders and name out of a text: a folder of data files is
    then named relative to ``folder`` (that of the report) or to the project, or not at all."""
    base, folder = problem._base().resolve(), folder.resolve()
    home = Path.home()

    def telling(path: str) -> bool:
        return Path(path).is_absolute() or home.name in Path(path).parts
    swaps: dict[str, str] = {}

    def swap(form: str, shown: str) -> None:            # a folder, with what follows it
        if len(Path(form).parts) > 1 or home.name in Path(form).parts:   # never "/" alone
            swaps[form + "/"] = swaps[form + os.sep] = shown
    for written in _files(problem):
        parent = (base / written).resolve().parent      # a Bruker pair and "others" lie there too
        shown = next((parent.relative_to(root).as_posix() + "/"
                      for root in (folder, base) if parent.is_relative_to(root)), "")
        for form in (Path(written).parent.as_posix(), parent.as_posix(), str(parent),
                     _relative(parent, folder), _relative(parent, base)):
            if telling(form):
                swap(form, shown.removeprefix("./"))
    for root, shown in ((folder, ""), (base, ""), (home, "~/")):
        if len(root.parts) > 1:
            swap(root.as_posix(), shown)
            swap(str(root), shown)
            swaps[root.as_posix()] = swaps[str(root)] = shown.rstrip("/") or "."
    swaps |= {json.dumps(old)[1:-1]: new for old, new in swaps.items()}     # inside project.json

    def scrub(text: str) -> str:
        for old in sorted(swaps, key=len, reverse=True):
            text = text.replace(old, swaps[old])
        return text
    return scrub


def _is_number(cell) -> bool:
    try:
        return math.isfinite(float(cell))
    except (TypeError, ValueError):
        return False


def _rows(header, rows, keep=()) -> str:
    """An HTML table in a box that scrolls if it is wide; every cell is escaped here. Numbers,
    and the names of columns that hold them, stand at the right. header None: no row of names.
    keep: columns whose cells are names that stay as written."""
    rows = [list(row) for row in rows]
    empty = ("-", "not determined")

    def mark(number: bool) -> str:
        return ' class="n"' if number else ""
    head = ""
    if header is not None:
        columns = [[row[j] for row in rows] for j in range(len(header))]
        numeric = [any(map(_is_number, column)) and all(_is_number(c) or c in empty for c in column)
                   for column in columns]
        names = "".join(f"<th{mark(n)}>{_text(_say(name))}</th>" for n, name in zip(numeric, header))
        head = f"<thead><tr>{names}</tr></thead>"
    body = "".join("<tr>" + "".join(
        f"<td{mark(_is_number(c))}>{_text(c if j in keep else _say(c))}</td>"
        for j, c in enumerate(row)) + "</tr>" for row in rows)
    return f'<div class="scroll"><table>{head}<tbody>{body}</tbody></table></div>'


def _faces() -> dict:
    """weight -> the font file of the report, base64."""
    return {weight: base64.b64encode((theme.FONTS / web).read_bytes()).decode("ascii")
            for weight, (_, web) in theme.FACES.items()}


def _rounded(value: float, error: float) -> tuple[str, str]:
    """Value and error to the same place, two digits of the error; no error: ("value", "")."""
    if not (math.isfinite(error) and error > 0):
        return _number(value, 6), ""
    for _ in range(2):                                  # 0.0996 is 0.10, one place further left
        place = math.floor(math.log10(error)) - 1
        error = round(error, -place)
    place = math.floor(math.log10(error)) - 1
    digits = max(-place, 0)
    return f"{round(value, -place) + 0.0:.{digits}f}", f"{error:.{digits}f}"


def _sets(result) -> dict:
    return {s.name: s for s in result.problem.data}


def _unit(result, name: str) -> str:
    """The unit of a parameter: of the Hamiltonian cm^-1, of a data set that of its energies."""
    if "." not in name:
        return "cm^-1"
    prefix, term = name.rsplit(".", 1)
    s = _sets(result).get(prefix)
    kind = getattr(s, "kind", "")
    if kind == "epr-spectrum":
        return {"width": s.width_unit, "eta": "1"}.get(term, "as the kind has it")
    return {"optical-spectrum": "cm^-1", "neutron-spectrum": "meV",
            "lines": "cm^-1"}.get(kind, "as the kind has it")


def _term_unit(s, term: str) -> str:
    """The unit of a linear term of a data set."""
    y = getattr(s, "units", {}).get("y") or "signal unit"
    x = {"optical-spectrum": "cm^-1", "neutron-spectrum": "meV",
         "epr-spectrum": "T"}.get(s.kind, "unit of x")
    if term.startswith("line ") or term == "elastic":
        return f"{y} x {x} (area)"
    return {"constant": y, "slope": f"{y} per {x}", "scale": "factor on the calculated values",
            "chi0": "mu_B/T per ion" if s.kind == "magnetization" else "emu/mol",
            "T": "J/(mol K^2)", "T3": "J/(mol K^4)"}.get(term, "")


def _list(items) -> str:
    return "<ul>" + "".join(f"<li>{_text(_say(i))}</li>" for i in items) + "</ul>" if items else ""


def _file_name(name: str, taken: set) -> str:
    """A file name from a data set name, which may hold anything."""
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", name)[:60] or "set"
    out, i = f"data_{stem}", 2
    while out.lower() in taken:
        out, i = f"data_{stem}_{i}", i + 1
    taken.add(out.lower())
    return f"{out}.csv"


def _safe_cell(value):
    """Spreadsheets run a cell that starts like a formula."""
    return f"'{value}" if isinstance(value, str) and value and value[0] in "=+-@\t\r" else value


def _csv(header, rows) -> str:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(header)
    writer.writerows([[_safe_cell(c) for c in row] for row in rows])
    return out.getvalue()


# ---------------------------------------------------------------- the data sets of a result

def _level_sets(result) -> dict:
    """{name: (header, rows)} of the sets of level energies."""
    everything = result.table()
    out = {}
    for name, lp in result.problem.level_problems.items():
        rows = [r | {"label": r["label"][len(name) + 2:]} for r in everything
                if r["label"].startswith(f"{name}: ")]
        sigma = list(np.asarray(lp.units, float))
        if len(rows) > len(sigma):                       # the level at zero has no error
            sigma = [None, *sigma]
        out[name] = (["level", "observed", "sigma", "calculated"],
                     [[r["label"], r["observed"], None if s is None else float(s),
                       r["calculated"]] for r, s in zip(rows, sigma)])
    return out


def _curves(result) -> dict:
    """{name: (data set, curve)} of the sets that are not levels."""
    curves = result.curves()
    return {s.name: (s, curves[s.name]) for s in result.problem.data if s.name in curves}


def _abscissa(s, curve) -> tuple[np.ndarray, str, np.ndarray, str]:
    """(x, its label, series value of each point, name of the series) for tables and figures."""
    n = len(curve["observed"])
    none = np.zeros(n)
    if s.kind == "lines":          # the series of a list of lines: zero field, each direction
        group = state.line_groups(s)[0]
        if np.any(s.B):
            return s.B, "B (T)", group, "group"
        return np.arange(1.0, n + 1), "line", group, "group"
    if s.axis is None:
        return np.arange(n, dtype=float), "point", none, ""
    if s.kind == "magnetization":
        if np.ptp(s.B) == 0 and np.ptp(s.T) > 0:
            return s.T, "T (K)", none, ""
        return s.B, "B (T)", s.T, "T_K"
    return s.axis, _AXIS.get(s.kind, "x"), none, ""


def _set_table(s, curve) -> tuple[list, list]:
    """CSV of one set: x, observed, sigma, calculated, and what else tells the points apart."""
    x, label, series, series_name = _abscissa(s, curve)
    header = ["x", "observed", "sigma", "calculated"]
    columns = [x, curve["observed"], curve["sigma"], curve["calculated"]]
    if s.kind == "lines":
        # the field of every line, and the calculated line that it is compared with
        directions = getattr(s, "directions", None)
        directions = np.zeros((len(x), 3)) if directions is None else np.asarray(directions)
        pairs = np.array([line[1:] for line in curve["lines"]], float)
        header += ["B_T", "nx", "ny", "nz", "initial", "final", "assigned_in_file"]
        directions = np.where(np.asarray(s.B)[:, None] > 0, directions, 0.0)    # no field, none
        columns += [s.B, *directions.T, *pairs.T, s.assigned[:, 0] >= 0]
        return header, [[float(v) for v in row] for row in zip(*columns)]
    if series_name:
        header.append(series_name)
        columns.append(series)
    if hasattr(s, "directions") and s.axis is None:
        header += ["nx", "ny", "nz"]
        columns += list(np.asarray(s.directions).T)
    return header, [[float(v) for v in row] for row in zip(*columns)]


def _figure(s, curve, key: str, lines: list) -> str:
    """Data, fit (``lines``: of state.model_lines) and residuals as inline SVG; "" without
    matplotlib. No text from files enters."""
    try:
        import matplotlib
        from matplotlib import font_manager
        from matplotlib.figure import Figure
    except ImportError:
        return ""
    x, label, series, series_name = _abscissa(s, curve)
    observed, calculated = np.asarray(curve["observed"]), np.asarray(curve["calculated"])
    residual = (observed - calculated) / np.asarray(curve["sigma"])
    for program, _ in theme.FACES.values():         # text becomes paths in the SVG
        font_manager.fontManager.addfont(str(theme.FONTS / program))
    colours, series_colours = theme.LIGHT, theme.SERIES["light"]
    markers = ("o", "s", "^", "D", "v", "P", "*", "<")
    # only inside the report: starkfield.plot goes on following the user's own rcParams
    with matplotlib.rc_context({"svg.hashsalt": key, "text.usetex": False, "svg.fonttype": "path",
                                "font.family": [theme.FAMILY], "font.size": 11.25,
                                "font.weight": 400, "axes.labelweight": 400,
                                "axes.unicode_minus": True}):
        figure = Figure(figsize=(7.0, 4.8), layout="constrained")
        top, bottom = figure.subplots(2, 1, sharex=True, height_ratios=[3, 1])
        values = np.unique(series)
        for i, value in enumerate(values[:12] if len(values) <= 12 else [None]):
            rows = np.arange(len(x)) if value is None else np.flatnonzero(series == value)
            rows = rows[np.argsort(x[rows], kind="stable")]
            color = series_colours[i % len(series_colours)]
            name = f"T = {value:.4g} K" if series_name and value is not None else "data"
            if s.kind == "lines":
                groups = state.line_groups(s)[1]
                name = groups[int(value)] if value is not None and len(groups) > 1 else "observed"
            many = len(rows) > 2000
            top.plot(x[rows], observed[rows], markers[i % len(markers)], ms=3, color=color, label=name,
                     rasterized=many)
            if s.kind != "lines" and not lines:     # no abscissa: the values at the data
                top.plot(x[rows], calculated[rows], "x", ms=5, color=colours["text"],
                         label="fit" if i == 0 else None, rasterized=many)
            bottom.plot(x[rows], residual[rows], markers[i % len(markers)], ms=2.5, color=color,
                        rasterized=many)
        if s.kind == "lines":                       # a ring at the calculated line of each one
            top.plot(x, calculated, "o", ms=7, mfc="none", color=colours["text"],
                     label="calculated")
        groups = state.line_groups(s)[1] if s.kind == "lines" else []
        told = 1 < len(groups) and len(values) <= 12           # the points have colours
        named = set()
        for at, model, group in lines:
            colour, name = colours["text"], "fit"
            if told and group is not None:         # in the colour of its points
                place = list(values).index(group)
                colour, name = series_colours[place % len(series_colours)], f"fit, {groups[group]}"
            top.plot(at, model, "-" if len(at) > 1 else "_", lw=1, ms=9, color=colour,
                     label=None if name in named else name, zorder=3)
            named.add(name)
        bottom.axhline(0.0, color=colours["muted"], lw=0.6)
        handles = top.get_legend_handles_labels()[0]       # above the axes: never on a curve
        top.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=min(4, len(handles)),
                   fontsize=9.75, frameon=False, borderaxespad=0.2, handletextpad=0.4)
        unit = str(getattr(s, "units", {}).get("y", ""))
        what = "data"
        if s.kind == "lines":
            unit, what = s.unit, "line position"
        unit = unit if re.fullmatch(r"[\w .*/^()-]{1,30}", unit) else ""     # nothing for mathtext
        top.set_ylabel(symbols(f"{what} ({unit})") if unit else what)
        bottom.set_ylabel("(data \u2212 fit) / \u03c3")
        bottom.set_xlabel(symbols(label))
        out = io.StringIO()
        figure.savefig(out, format="svg", metadata={"Date": None, "Creator": None,
                                                    "Format": None, "Type": None})
    svg = out.getvalue()
    svg = svg[svg.index("<svg"):]
    return re.sub(r"<metadata>.*?</metadata>", "", svg, flags=re.S)


# ---------------------------------------------------------------- sections

def _assumptions(result, problem: Problem) -> list[str]:
    """What was taken as given, in sentences."""
    h = problem.hamiltonian
    out = [f"Ion {problem.ion}, basis: {BASES[problem.basis]}"
           + (f" ({problem.multiplet})" if problem.multiplet else "")
           + (f", point group {problem.group}" if problem.group else ", no symmetry assumed")
           + (f", states above {problem.truncate:g} cm^-1 left out" if problem.truncate else "")
           + f", {h.ion.dim} states."]
    if problem.free_ion:
        record = literature_set(problem.free_ion)
        out.append(f"Free-ion parameters not listed in the project are those of the set "
                   f"'{problem.free_ion}': {record['citation']}, doi:{record['doi']}.")
    known = problem._known()
    free = set(result.free)
    fixed = [f"{n} = {v:.6g}" for n, v in known.items() if n not in free]
    if fixed:
        out.append("Held fixed (cm^-1): " + ", ".join(fixed) + ".")
    if problem.ties:
        out.append("Tied: " + "; ".join(
            f"{n} = " + " + ".join(f"{c:g} {m}" for m, c in t.items())
            for n, t in problem.ties.items()) + ".")
    given = list(problem.bounds)
    out.append(("Bounds given in the project: " + ", ".join(given) + "; the others are defaults.")
               if given else "All bounds are the defaults.")
    start = problem.start()
    if start:
        out.append("Start values from the project: "
                   + ", ".join(f"{n} = {v:.6g}" for n, v in start.items()) + ".")
    if problem.levels:
        out.append(f"Levels without their own sigma have {problem.sigma:g} cm^-1; zero of "
                   f"energy: {_ZERO[state.level_numbers(result)['offset']]}.")
    if problem.k != 1.0:
        out.append(f"Orbital reduction factor k = {problem.k:g}.")
    for name, s in _sets(result).items():
        out += [f"{name}: {what}" for what in getattr(s, "assumed", [])]
    out += state.messages(result)[1]
    for name, (_, estimated) in result.sigmas.items():
        if estimated:
            out.append(f"{name}: no sigma given: estimated from the residuals of this set, so its "
                       "chi2 tests nothing")
    out.append("Errors of data points are taken as independent and Gaussian; the relative "
               "weights of the data sets are their sigmas. Error bars are one standard "
               "deviation of the linearised fit and contain neither the model error nor "
               "uncertainties of the quantities held fixed.")
    return out


_ROLES = {"error": " state-bad", "warn": " state-warn", "info": ""}


def _claim(result, scrub) -> str:
    """What the result claims, before everything else: the sentence with the icon of its state."""
    kind, said = state.claim(result)
    role, icon = state.tone(result)
    word = (state.no_fit(result) if kind in ("failed", "unfinished")
            else state.STATES.get(kind, ("",))[0])
    mark = "" if not icon else (
        '<svg viewBox="0 0 24 24" role="img" '
        f'aria-label="{word}" fill="none" stroke="currentColor" '
        f'stroke-width="{theme.STROKE}" stroke-linecap="round" stroke-linejoin="round">'
        f"{theme.SHAPES[icon]}</svg>")
    return (f'<div class="state{_ROLES[role]}">{mark}'
            f"<p>{_text(_say(scrub(said[:1].upper() + said[1:])))}</p></div>")


def _parameters(result) -> str:
    errors, rows = result.errors, []
    kind = state.claim(result)[0]
    failed = kind in ("failed", "unfinished")
    for name, value in result.values.items():
        low, high = result.bounds[name]
        shown, error = _rounded(value, errors[name])
        if failed:
            error = "none"
        elif not error:
            error = "none (at a bound)" if name in result.optimality.active else "not determined"
        rows.append([parameter(name), shown, error, _unit(result, name), f"{low:.5g} to {high:.5g}"])
    out = ("<p>Crystal-field parameters are B^k_q of the starkfield convention (Racah tensors "
           "C^k_q), in cm\u207b\u00b9, whatever convention and unit the project was written or "
           "looked at in; the column \"unit\" gives the unit of every row.</p>"
           + _rows(["parameter", "value", "error", "unit", "bounds"], rows))
    if failed:
        why = ("the time limit left no time to work them out" if kind == "unfinished" else
               "the time limit ended the fit before a minimum was reached"
               if getattr(result, "stopped", False) else "no acceptable fit was found")
        return f"<p>No error bars: {why}.</p>" + out
    if not (note := state.misfit_note(result)):
        return out
    alone = [[parameter(n), *_rounded(result.values[n], e), _unit(result, n)]
             for n, e in result.unscaled_errors.items() if math.isfinite(e)]
    return (f"<p>{_text(_say(note))}</p>" + out
            + "<details><summary>Errors without this enlargement</summary>"
            + _rows(["parameter", "value", "error", "unit"], alone) + "</details>")


def _solutions(result) -> str:
    """The solutions that the data do not choose between, as the fit names them. The first few;
    the rest folded."""
    if result.state != "several":
        return ""
    extra = state.MISFIT_COLUMNS if result.misfit else ()
    with_g = any(s["g"] is not None for s in result.solutions)
    rows = []
    for number, solution in enumerate(result.solutions, 1):
        params = solution["params"]
        lowest = sorted({round(float(e), 1) + 0.0 for e in solution["levels"]})[:8]
        row = [number, chi2_text(float(solution["chi2"])),
               *("-" if number == 1 else "\u221e" if solution[key] == math.inf
                 else chi2_text(float(solution[key]), 3) for key, _ in extra),
               *(_number(float(params[n]), 6) if n in params else "-" for n in result.free),
               ", ".join(f"{e:g}" for e in lowest)]
        if with_g:
            g = solution["g"]
            row.append("-" if g is None else ", ".join(f"{v:.3f}" for v in g))
        rows.append(row)
    named = [f"{parameter(n)} [{_unit(result, n)}]" if "." in n else parameter(n)
             for n in result.free]
    header = ["solution", "chi2", *(key for key, _ in extra), *named,
              "lowest levels (cm^-1)", *(["ground |g| along x, y, z"] if with_g else [])]
    told = "".join(f" {key}: {tip[0].lower()}{tip[1:]}." for key, tip in extra)
    out = (f"<h2>Solutions</h2><p>These solutions {state.alike(result)}. Solution 1 is the best, "
           "the one of the tables and figures. Parameters in cm\u207b\u00b9 (those of a data set "
           f"in the unit beside their name).{_text(_say(told))}</p>"
           + _rows(header, rows[:state.FEW]))
    if len(rows) > state.FEW:
        out += (f"<details><summary>{state.FEW} of {len(rows)} shown; the other "
                f"{len(rows) - state.FEW}</summary>" + _rows(header, rows[state.FEW:])
                + "</details>")
    return out


def _information(result) -> str:
    information = result.information
    if not information or state.claim(result)[0] in ("failed", "unfinished"):
        return ""
    cases = list(next(iter(information.values())))
    header = ["parameter", "unit", "all data", *(f"without {c}" for c in cases if c != "all")]
    rows = [[parameter(name), _unit(result, name),
             *(_number(errors[c], 2) if math.isfinite(errors[c]) else "not determined"
               for c in cases)] for name, errors in information.items()]
    return ("<h2>Which data determine what</h2><p>Standard error of each parameter with all data "
            "and without one data set, to first order, without a new fit.</p>"
            + _rows(header, rows))


def _correlations(result) -> str:
    errors = result.errors
    good = [i for i, n in enumerate(result.free) if math.isfinite(errors[n])]
    if not 2 <= len(good) <= 40:
        return ""
    matrix = result.correlations
    names = [result.free[i] for i in good]
    rows = [[parameter(names[a]), *(f"{round(float(matrix[i, j]), 2) + 0.0:.2f}" for j in good)]
            for a, i in enumerate(good)]
    return "<h2>Correlations</h2>" + _rows(["", *map(parameter, names)], rows)


def _measured(result, curves, scrub) -> str:
    rows = []
    sigmas = result.sigmas
    per_set = {row["name"]: row for row in state.set_chi2(result)}
    noted = any(name in (result.misfit or {}) for name in result.sets)
    for name, (chi2, n) in result.sets.items():
        entry = sigmas.get(name)
        if entry and entry[1]:
            noise = f"estimated from the residuals: {_number(entry[0], 3)}; chi2 tests nothing"
        else:
            noise = "given"
        if name in curves:
            s, curve = curves[name]
            source = getattr(s, "source", None) or {}
            what = s.kind
            unit = getattr(s, "units", {}).get("y", "")
        else:
            source, what, unit = {}, "levels", "cm^-1"
            for s in result.problem.data:
                if s.name == name:
                    source = getattr(s, "source", None) or {}
        per_point = per_set[name]["per_point"]
        rows.append([name, KINDS.get(what, what), scrub(source.get("file", "in the project file")),
                     source.get("sha256", "")[:16], n, unit, noise, chi2_text(chi2, 4),
                     "-" if per_point is None else chi2_text(per_point, 3),
                     *([per_set[name]["note"]] if noted else [])])
    said = "".join(f"<p>{_text(minus(text))}</p>" for text in state.chi2_notes(result))
    return said + _rows(["data\u00a0set", "kind", "file", "sha256 (start)", "points", "unit",
                         "sigma", "chi2", "chi2 per point", *(["note"] if noted else [])],
                        rows, keep=(0, 2))


def _line_rows(result, s) -> str:
    """The table of a set of lines: the field of each one, and what it is compared with."""
    rows = [[row["line"], _number(row["B"], 5), row["direction"] or "-",
             _number(row["observed"], 7), _number(row["sigma"], 3),
             _number(row["calculated"], 7), _number(row["calculated"] - row["observed"], 3),
             "{} \u2192 {}".format(*row["states"]), "the file" if row["given"] else "nearest"]
            for row in state.line_table(result, s.name)]
    return _rows(["line", "B (T)", "direction", f"observed ({s.unit})", f"sigma ({s.unit})",
                  f"calculated ({s.unit})", "calculated \u2212 observed", "levels",
                  "matched by"], rows)


def _sections(result, curves, levels, links, scrub) -> str:
    out = []
    by_name = {s.name: s for s in result.problem.data}
    for name in [*levels, *curves]:
        out.append(f"<h2>Data set {_text(name)}</h2>")
        history = getattr(by_name.get(name), "history", [])
        if history:
            out.append("<p>What was done to the file:</p>"
                       + _list([_step(scrub(line)) for line in history]))
        if name in links:
            out.append(f'<p>Table: <a href="{_text(links[name])}">{_text(links[name])}</a></p>')
        if name in levels:
            header, rows = levels[name]
            out.append(_rows(header, [[r[0], *(_number(v, 7) for v in r[1:])] for r in rows]))
            if name == "levels" and (said := state.level_summary(result)):
                out.append(f"<p>{_text(_say(said))}</p>")
            continue
        s, curve = curves[name]
        difference = np.asarray(curve["calculated"]) - np.asarray(curve["observed"])
        out.append(f"<p>{len(difference)} points; rms of the difference "
                   f"{_number(float(np.sqrt(np.mean(difference**2))), 4)}.</p>")
        try:
            lines = state.model_lines(result, name)
            figure = _figure(s, curve, f"set-{len(out)}", lines)
        except Exception as error:                   # a curve must never cost the report
            log.warning("no curve of %s in the report: %s", name, error, exc_info=True)
            why = state.curve_failure(error).partition(": ")[2]
            out.append("<p>The calculated curve could not be drawn and is left out; the "
                       "calculated values are marked at the data."
                       + (f" Why: {_text(_say(scrub(why)))}." if why else "") + "</p>")
            figure = _figure(s, curve, f"set-{len(out)}", [])
        out.append(figure)
        terms = result.linear
        if name in terms:
            listed = [[t, *_rounded(v, e), _term_unit(s, t)] for t, (v, e) in terms[name].items()]
            out.append("<details><summary>Linear terms (scale, background, line strengths, "
                       "lattice)</summary>"
                       + _rows(["term", "value", "error", "unit"], listed[:200]) + "</details>")
        if s.kind == "lines":
            out.append("<p>Levels are numbered in the order of their energies, 0 the ground "
                       "level (a Kramers doublet counts once). In a field a, b, ... are the "
                       "states of a level, the lowest first.</p>" + _line_rows(result, s))
        elif s.axis is None:
            header, rows = _set_table(s, curve)
            out.append(_rows(header, [[_number(v, 6) for v in r] for r in rows]))
    return "".join(out)


def _versions() -> list[str]:
    from . import __version__
    out = [f"starkfield {__version__}", f"numpy {np.__version__}", f"scipy {scipy.__version__}",
           f"Python {platform.python_version()}"]
    try:
        import matplotlib
        out.append(f"matplotlib {matplotlib.__version__}")
    except ImportError:
        out.append("matplotlib not installed: no figures")
    return out


def _script(options: Mapping) -> str:
    """The script that repeats the fit. Nothing from a data file is in it."""
    arguments = ", ".join(f"{k}={v!r}" for k, v in options.items())
    return (f"# {MARK}\n"
            '"""Repeats the fit of the report: python repeat.py\n\n'
            "It reads project.json beside it, which names the data files and writes the recipes "
            'out.\n"""\n'
            "from pathlib import Path\n\n"
            "from starkfield.io import load_problem\n\n"
            'if __name__ == "__main__":\n'
            '    problem = load_problem(Path(__file__).with_name("project.json"))\n'
            f"    result = problem.data_fit().fit({arguments})\n"
            "    print(result.summary())\n")


def _page(result, problem, curves, levels, links, script: str, project: str | None,
          where: list, scrub, prediction=None) -> str:
    title = f"starkfield fit report: {problem.ion}" + (f", {problem.group}" if problem.group
                                                       else "")
    said = result.statements()
    warnings = [sentence(scrub(text)) for text in state.messages(result)[0]]
    body = [f"<h1>{_text(title)}</h1>", _claim(result, scrub)]
    body.append('<div class="warn"><h2>Warnings</h2>' + _list(warnings) + "</div>" if warnings
                else f"<p>The fit raised no {'other ' if result.warnings else ''}warnings.</p>")
    body.append("<h2>Outcome</h2>" + _rows(None, [
        ["Best fit found", sentence(_say(said["best_fit"]))],
        ["Global minimum", sentence(_say(said["global_minimum"]))]]))
    body.append("<h2>Parameters</h2>" + _parameters(result))
    if note := state.equivalent_note(result):
        body.append(f"<p>{_text(note)}</p>")
    body.append(_solutions(result))
    body.append("<h2>What was measured</h2>" + _measured(result, curves, scrub))
    body.append("<h2>Assumptions</h2>"
                + _list([scrub(text) for text in _assumptions(result, problem)]))
    body.append(_information(result))
    body.append(_correlations(result))
    body.append(_sections(result, curves, levels, links, scrub))
    body.append(_prediction(prediction, scrub))
    if where:
        body.append("<h2>Data files</h2>" + _list([scrub(text) for text in where]))
    body.append("<h2>Repeat this fit</h2><pre>" + _text(script) + "</pre>")
    if project is not None:
        body.append("<details><summary>project.json</summary><pre>" + _text(project)
                    + "</pre></details>")
    body.append("<h2>Versions and citation</h2>" + _list(_versions()))
    body.append(f"<p>{_text(MARK)} {_text(SOURCES)}</p>"
                f"<pre>{_text(citation(bibtex=True))}</pre>")
    if problem.citation:
        body.append(f"<p>Source stated in the project: {_text(problem.citation)}</p>")
    return ('<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
            '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
            "style-src 'unsafe-inline'; img-src data:; font-src data:\">"
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            f"<title>{_text(title)}</title><style>{theme.report_css(_faces())}</style></head><body>"
            + "\n".join(b for b in body if b) + "</body></html>\n")


# ---------------------------------------------------------------- a prediction from the fit

def _predicted_figure(q, key: str) -> str:
    """One predicted table as inline SVG, a line per solution with its band; "" without
    matplotlib."""
    try:
        import matplotlib
        from matplotlib import font_manager
        from matplotlib.figure import Figure
    except ImportError:
        return ""
    for program, _ in theme.FACES.values():
        font_manager.fontManager.addfont(str(theme.FONTS / program))
    series_colours = theme.SERIES["light"]
    dashes = ("-", "--", "-.", ":")
    with matplotlib.rc_context({"svg.hashsalt": key, "text.usetex": False, "svg.fonttype": "path",
                                "font.family": [theme.FAMILY], "font.size": 11.25,
                                "font.weight": 400, "axes.labelweight": 400,
                                "axes.unicode_minus": True}):
        figure = Figure(figsize=(7.0, 3.6), layout="constrained")
        ax = figure.subplots()
        few = len(q.axis) < 3
        entries = len(q.columns) * len(q.curves)
        styles = curve_styles(len(q.columns), len(q.curves), len(series_colours), len(dashes))
        for s, (solution, curve) in enumerate(q.curves.items()):
            for j, column in enumerate(q.columns):
                colour, dash = series_colours[styles[s, j][0]], styles[s, j][1]
                label = column if len(q.curves) == 1 else f"{column}, {solution}"
                if len(q.columns) == 1 and len(q.curves) > 1:
                    label = solution
                y = curve["values"][:, j]
                ax.plot(q.axis, y, "os^D"[dash] if few else dashes[dash], color=colour, lw=1.2,
                        ms=4, label=symbols(from_one(label)))
                if curve["lower"] is None:
                    continue
                if few:
                    ax.vlines(q.axis, curve["lower"][:, j], curve["upper"][:, j], color=colour)
                else:
                    ax.fill_between(q.axis, curve["lower"][:, j], curve["upper"][:, j],
                                    color=colour, alpha=0.2, lw=0)
        if 1 < entries <= theme.LEGEND_MOST:                                 # above the axes: never on a curve
            handles = ax.get_legend_handles_labels()[0]
            ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=min(3, len(handles)),
                      fontsize=9.75, frameon=False, borderaxespad=0.2, handletextpad=0.4)
        unit = f" ({q.axis_unit})" if q.axis_unit else ""
        ax.set_xlabel(symbols(q.axis_name + unit))
        words = AXIS_WORDS.get(q.quantity, q.quantity)
        ax.set_ylabel(symbols(f"{words} ({q.unit})" if q.unit else words))
        out = io.StringIO()
        figure.savefig(out, format="svg", metadata={"Date": None, "Creator": None,
                                                    "Format": None, "Type": None})
    svg = out.getvalue()
    svg = svg[svg.index("<svg"):]
    svg = re.sub(r"<metadata>.*?</metadata>", "", svg, flags=re.S)
    if entries > theme.LEGEND_MOST:
        svg += f"<p>{_text(unnamed_note(styles))}</p>"
    return svg


def _prediction(prediction, scrub) -> str:
    """The section on a prediction from the fit: its warnings, numbers, figures and notes, in the
    words of predict."""
    if prediction is None:
        return ""
    body = ["<h2>Prediction from this fit</h2>"]
    if prediction.warnings:
        body.append('<div class="warn">' + _list([scrub(from_one(_say(t)))
                                                  for t in prediction.warnings]) + "</div>")
    numbers = [line for line in prediction.summary().splitlines()
               if not line.startswith(("Warning: ", "Note: "))]
    said = scrub(from_one(_say("\n".join(numbers).strip())))
    if any(line.startswith(" ") for line in said.splitlines()):         # tables keep their columns
        body.append(f"<pre>{_text(said)}</pre>")
    else:                                                     # sentences wrap, as running text
        body += [f"<p>{_text(line)}</p>" for line in said.splitlines() if line]
    for number, (name, q) in enumerate(prediction.quantities.items()):
        if q.quantity not in ("levels", "g"):
            svg = _predicted_figure(q, f"prediction-{number}")
            body.append(f"<h3>{_text(scrub(symbols(name)))}</h3>{svg}")
    if prediction.notes:
        body.append(_list([scrub(from_one(_say(t))) for t in prediction.notes]))
    return "".join(body)


# ---------------------------------------------------------------- the data files of a report

def _shown(name: str) -> str:
    """A relative file name, or the name of the file alone where it goes through the user's folder
    (an absolute one is left to :func:`_private`)."""
    path = Path(name)
    home = Path.home().name
    return path.name if home and home in path.parts and not path.is_absolute() else name


def _seen(path: Path, target: Path) -> str:
    """A file as the report folder sees it, without the user's folder or name."""
    return _shown(_relative(path, target.resolve()))


def outside_files(problem: Problem) -> list[str]:
    """The data files of a project that lie outside the folder of its project file: a report
    folder gets a copy of them only with ``include_outside``."""
    base = problem._base()
    root, out = base.resolve(), []
    for entry in problem.data:
        for group in Recipe.from_dict(entry["recipe"])._read_files(base / entry["file"], base):
            if any(not p.resolve().is_relative_to(root) for p in group):  # a pair goes together
                out += [_shown(_relative(p, base)) for p in group]
    return list(dict.fromkeys(out))


def _bundle(problem: Problem, target: Path, include_outside: bool) -> tuple[list, list, list]:
    """(data entries of the project file of the report folder, [(file, its copy)], sentences).

    Each data set has in data/<set>/ its data file and the files that its recipe really reads
    (the second file of a Bruker pair, files of steps "subtract"), under their own names. A file is
    never copied because the project file names it (under "others", or as another "file:" value).
    One outside the project folder is copied only with ``include_outside``. What is not copied is
    named in the report and logged as a warning.
    """
    base = problem._base()
    root = base.resolve()
    entries, copies, said, folders = [], [], [], set()
    for entry in problem.data:
        recipe = Recipe.from_dict(entry["recipe"])
        groups = recipe._read_files(base / entry["file"], base)
        folder = _file_name(entry["name"], folders)[len("data_"):-len(".csv")]
        new, taken, copied, left, others = {}, set(), [], [], {}
        for group in groups:                    # a Bruker pair goes together or not at all
            outside = any(not p.resolve().is_relative_to(root) for p in group)
            for path in group:
                source, name = path.resolve(), _relative(path, base)
                if path != base / entry["file"]:
                    others[name] = entry.get("others", {}).get(name) or file_hash(path)
                if source in new:
                    continue
                if outside and not include_outside:
                    new[source] = _seen(source, target)
                    left.append((_shown(name), "outside the project folder", new[source]))
                    continue
                unique, i = path.name, 2
                while unique.lower() in taken:
                    unique, i = f"{i}_{path.name}", i + 1
                taken.add(unique.lower())
                new[source] = f"data/{folder}/{unique}"
                copies.append((source, target / new[source]))
                copied.append(new[source])
        for text in _strings([recipe.reader, recipe.steps, recipe.options]):
            path = base / text[5:]
            if text.startswith("file:") and path.resolve() not in new and path.is_file():
                left.append((_shown(text[5:]), "named by the recipe, not read as data",
                             _seen(path.resolve(), target)))

        entry = dict(entry) | {"sha256": entry.get("sha256") or file_hash(base / entry["file"])}
        entry.pop("others", None)
        if others:
            entry["others"] = others
        line = f"{entry['name']}: {entry['file']} (sha256 {entry['sha256'][:16]})"
        said.append(line + (f" copied to {', '.join(copied)}" if copied else ""))
        for name, why, seen in left:
            text = (f"{entry['name']}: {name} NOT copied ({why}); seen from this folder it is "
                    f"{seen}")
            said.append(text)
            log.warning(text)
        if any(why.startswith("outside") for _, why, _ in left):
            said.append(f"{entry['name']}: data_<set>.csv and the figures still hold numbers read "
                        "from the files outside")

        def rename(file: str, new=new) -> str:
            path = (base / file).resolve()
            return new.get(path) or _seen(path, target)
        entries.append(_renamed(entry, rename))
    return entries, copies, said


def _parameter_table(result) -> str:
    """parameters.csv: every digit. The convention is named where a parameter depends on one."""
    errors = result.errors
    rows = [[n, float(v), float(errors[n]) if math.isfinite(errors[n]) else "", _unit(result, n),
             "starkfield" if re.fullmatch(r"B\d\di?", n) else "",
             float(result.bounds[n][0]), float(result.bounds[n][1])]
            for n, v in result.values.items()]
    return _csv(["parameter", "value", "error", "unit", "convention", "low", "high"], rows)


# ---------------------------------------------------------------- the public function

def write_report(result, problem: Problem, folder_or_file: str | Path, *,
                 fit_options: Mapping | None = None, overwrite: bool = False,
                 include_outside: bool = False, prediction=None) -> list[Path]:
    """Write the report of a fit and return the files.

    result : of ``problem.data_fit().fit(...)``, also for level energies alone (a ``LevelFit``
    result states no claim and is refused). folder_or_file : a name that
    ends in ".html" gives that one file, with the script and the project inside (the data files
    stay where they are); any other name is a folder, which gets report.html, parameters.csv,
    one data_<set>.csv per data set (x, observed, sigma, calculated), project.json, repeat.py and
    under data/ each data file and the files that its recipe reads with it. It runs from there on
    another computer (with the same readers and kinds installed). include_outside : copy also those
    of these files that lie outside the project folder; else they are named, in the report and in a
    warning, as not copied. fit_options : the arguments of ``fit`` that were used, so that the
    script repeats it (default: the method of the result, seed 0); method, seed and n_starts are
    also the "search" of the project that is written. Nothing is replaced unless ``overwrite``.
    prediction : a :class:`~starkfield.predict.Prediction` from this result, for a section of the
    report with its curves, numbers, notes and warnings.
    """
    if not hasattr(result, "state"):
        raise TypeError("write_report takes the result of problem.data_fit().fit(...), which also "
                        "fits level energies alone; this result states no claim of its own")
    target = Path(folder_or_file)
    single = target.suffix.lower() in (".html", ".htm")
    options = dict(fit_options) if fit_options is not None else {"method": result.method,
                                                                 "seed": 0}
    script = _script(options)
    used = options if fit_options is not None else problem.search | options
    problem = copy.copy(problem)            # the project that is written repeats this fit
    problem.search = state.plain_search({k: v if k == "method" else int(v) for k, v in used.items()
                                         if k in ("method", "seed", "n_starts") and v is not None})
    curves, levels = _curves(result), _level_sets(result)
    copies: list = []
    scrub = _private(problem, target.parent if single else target)
    if single:
        project = scrub(_content(problem, target.parent))   # as if saved beside the report
        where = ["The data files are not in this file: the project.json below names them, seen "
                 "from the folder of this file."] if problem.data else []
        files = {target: _page(result, problem, curves, levels, {}, script, project, where, scrub,
                               prediction)}
    else:
        entries, copies, where = _bundle(problem, target, include_outside)
        alone = copy.copy(problem)                      # the project of the report folder
        alone.data, alone.folder = entries, target
        taken: set = set()
        links, tables = {}, {}
        for name in [*levels, *curves]:
            links[name] = _file_name(name, taken)
            header, rows = levels[name] if name in levels else _set_table(*curves[name])
            tables[target / links[name]] = _csv(header, rows)
        files = {target / "report.html": _page(result, problem, curves, levels, links, script,
                                               None, where, scrub, prediction),
                 target / "repeat.py": script,
                 target / "parameters.csv": _parameter_table(result),
                 **tables}
    everything = [*files, *([] if single else [target / "project.json",
                                               *(new for _, new in copies)])]
    if not overwrite and (there := [p for p in everything if p.exists()]):
        raise FileExistsError(17, "File exists", str(there[0]))
    (target.parent if single else target).mkdir(parents=True, exist_ok=True)
    for source, new in copies:
        if new.resolve() != source:
            new.parent.mkdir(parents=True, exist_ok=True)
            with replacing(new, overwrite) as part:
                shutil.copyfile(source, part)
    for path, content in files.items():
        with replacing(path, overwrite) as part:
            part.write_text(content, encoding="utf-8", newline="\n")
    if not single:
        save_problem(alone, target / "project.json", overwrite)
    return everything
