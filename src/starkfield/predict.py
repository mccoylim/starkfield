# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
r"""What a measurement would show, before it is made: levels, g values, magnetisation,
susceptibility, heat capacity, neutron and optical spectra, lines in a field and EPR fields, from a
problem file or from a fit result.

    >>> from starkfield.io import parse_problem
    >>> p = parse_problem("ion Yb3+\nbasis multiplet\ngroup D2d\n[parameters]\nB20 400\nB40 -800")
    >>> found = predict(p)
    >>> [round(float(e)) for e in found["levels"].curves["solution 0"]["values"][:, 0]]
    [0, 28, 114, 322]

Nothing here is new physics: the Hamiltonian, :mod:`~starkfield.neutron`, :mod:`~starkfield.optical`,
:mod:`~starkfield.epr` and the data kinds of :mod:`~starkfield.fit.datasets` do the calculation, so
that a prediction is what a fit would calculate. (As there, magnetisation, susceptibility and heat
capacity in a field treat the states above 3000 cm^-1 in second order.)

**Bands** are about the parameters alone, from the covariance that a result calls its errors, times
chi2/dof where the fit warns that the sigmas are too small. Each solution of a result has its own
curve; nothing is averaged. The band is value +- z sigma from the derivative of the prediction, and
it is compared with draws from the same covariance (200, or 1000 where they differ): where the two
disagree by more than 20 %, the band there is the quantiles of the draws, widened where needed to
contain the curve. Without a covariance there is no band, and the reason is given.

**Directions.** At a site without a two-fold axis across z or a vertical mirror (C1 to C6, S4, C4h and the
like) nothing in the symmetry says where x lies. A fit fixes it only if it determined the angle:
data that depend on it, a free parameter that carries it (the imaginary partner, e.g. B44i) and an
error of the angle below 10 degrees. Otherwise a quantity in a direction off z is the smallest and
the largest value over that angle: from a search that starts on a grid of directions, one degree
apart about a fixed axis and five degrees apart over the sphere.

**Spectra** are calculated on points where the lines are, with a coarse grid between them.
"""
from __future__ import annotations

import json
import logging
import math
import re
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import constants as sc
from scipy.optimize import minimize_scalar
from scipy.stats import norm

from . import io as files
from ._citation import MARK
from ._question import Question, offer
from .constants import GHZ, K_B, MU_B
from .epr import rotation_pattern
from .field import CrystalField, equivalent_solutions, rotate, unit_factor
from .fit import datasets as kinds
from .fit._claims import NO_ERRORS
from .fit._model import Model
from .fit.data import DataResult, _flip, _open_turns
from .hyperfine import SpinSystem
from .levels import equal_groups
from .magnetism import g_tensor, zeeman_operators
from .optical import Transitions, absorption_spectrum, emission_spectrum, local_field
from .symmetry import rotation_matrix

log = logging.getLogger(__name__)

__all__ = ["predict", "Prediction", "Quantity", "QUANTITIES"]

#: name -> what it is
QUANTITIES = {
    "levels": "energies, irreps and doublet g values",
    "magnetization": "M against B at temperatures T (mu_B per ion)",
    "chi": "molar susceptibility against T (emu/mol)",
    "chiT": "chi T against T (emu K/mol)",
    "inverse_chi": "1/chi against T (mol/emu)",
    "heat_capacity": "crystal-field heat capacity against T (J/(mol K))",
    "neutron": "inelastic neutron spectrum at temperatures T (mb/sr/meV/ion)",
    "absorption": "optical absorption cross section at temperatures T (cm^2)",
    "emission": "optical emission rate at temperatures T (s^-1 cm; polarised: s^-1 sr^-1 cm)",
    "lines": "transition energies from the ground level against B",
    "epr": "EPR resonance fields against the direction of B (T)",
}
_BULK = ("magnetization", "chi", "chiT", "inverse_chi", "heat_capacity")
_OPTICAL = ("absorption", "emission")
_ONE = 0.6826894921370859              # the band of one standard deviation of a normal variable
_AXES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
_DRAWS, _MORE = 200, 1000              # draws, and draws where they disagree with the derivative
_APART = 0.2                           # disagreement of the two widths that counts
_MOST_POINTS, _MOST_LINES = 100_000, 100
_MOST_VALUES = 10_000_000              # numbers of all tables of all curves
_MOST_HELD = 200_000_000               # numbers times draws, which are held in memory
_MOST_WORK = 100_000_000               # points times lines times temperatures of one spectrum
_NEUTRON = sc.hbar**2 / (2 * sc.m_n) / (1e-3 * sc.e) * 1e20     # meV angstrom^2: E = this k^2


# ------------------------------------------------------------------------------ what comes out

@dataclass(eq=False)
class Quantity:
    """One predicted table: ``values[i, j]`` at ``axis[i]`` for ``columns[j]``, for every solution.

    curves : {solution: {"values", "lower", "upper" (n, m), "from_draws" (n, m) bool, "why",
    "info"}}. ``lower`` and ``upper`` are None without a band, and ``why`` says why; nan where there
    is nothing to say (no such line in this direction). ``info`` holds words along the axis, e.g.
    irreps.
    """

    name: str
    quantity: str
    axis_name: str
    axis_unit: str
    axis: np.ndarray
    columns: list[str]
    unit: str
    curves: dict


@dataclass(eq=False)
class Prediction:
    """The result of :func:`predict`.

    quantities : {name: :class:`Quantity`}; ``prediction["levels"]`` takes one by its name, or by
    its quantity if there is only one of it. solutions : their names, as in the fit result.
    level : of the bands. state : of the fit result, "" for a problem file. notes : what was
    assumed and what the numbers leave out. warnings : those of the fit, word for word.
    """

    quantities: dict[str, Quantity]
    solutions: list[str]
    level: float
    state: str
    notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def __getitem__(self, name: str) -> Quantity:
        if name in self.quantities:
            return self.quantities[name]
        found = [q for q in self.quantities.values() if q.quantity == name]
        if len(found) != 1:
            raise KeyError(f"no single table {name!r}; there are {', '.join(self.quantities)}")
        return found[0]

    def to_dict(self) -> dict:
        """JSON-safe; numbers that do not exist are None."""
        out = {"level": self.level, "state": self.state, "solutions": self.solutions,
               "warnings": self.warnings, "notes": self.notes, "quantities": {}}
        for name, q in self.quantities.items():
            out["quantities"][name] = {
                "quantity": q.quantity, "axis_name": q.axis_name, "axis_unit": q.axis_unit,
                "axis": q.axis, "columns": q.columns, "unit": q.unit, "curves": q.curves}
        return files._plain(out)

    def _said(self) -> list[str]:
        return [*(f"Warning: {t}" for t in self.warnings), *self.notes]

    def to_csv(self, folder: str | Path, overwrite: bool = False) -> list[Path]:
        """One CSV file per table and ``notes.txt`` in ``folder``; the paths written.

        Columns: the axis, then value, lower and upper for each solution and column; empty where
        there is no number, and then a column says why there is no band. An existing file raises
        ``FileExistsError`` unless ``overwrite``.
        """
        folder = Path(folder)
        texts = {folder / "notes.txt": "\n".join([*self._said(), MARK]) + "\n"}
        for name, q in self.quantities.items():
            path = folder / (re.sub(r"[^A-Za-z0-9.+-]+", "_", name).strip("_") + ".csv")
            while path in texts:
                path = path.with_name(path.stem + "_2.csv")
            texts[path] = _table(q)
        if not overwrite:
            for path in texts:
                if path.exists():
                    raise FileExistsError(17, "File exists", str(path))
        folder.mkdir(parents=True, exist_ok=True)
        for path, text in texts.items():
            files.write_text(text, path, overwrite)
        return list(texts)

    def summary(self) -> str:
        """The warnings, levels and g values with their bands, what else was calculated, and the
        notes."""
        lines = [f"Warning: {t}" for t in self.warnings]
        lines += [""] if lines else []
        if any(c["lower"] is not None for q in self.quantities.values()
               for c in q.curves.values()):
            lines += [f"Bands: {100 * self.level:.3g} % of the uncertainty of the parameters.", ""]
        for name, q in self.quantities.items():
            if q.quantity not in ("levels", "g"):
                missing = dict.fromkeys(c["why"] for c in q.curves.values() if c["lower"] is None)
                lines.append(f"{name}: {len(q.axis)} values of {q.axis_name}"
                             + (f" ({q.axis_unit})" if q.axis_unit else "")
                             + f" for {', '.join(q.columns)}; unit {q.unit}. Numbers: to_csv."
                             + "".join(f" (no error: {w})" for w in missing))
                continue
            title = f"{name} ({q.unit})" if q.unit else name
            done: list = []
            for solution, curve in q.curves.items():
                head = f"{title}, {solution}:" if len(self.solutions) > 1 else f"{title}:"
                same = next((s for s, other in done if _same_table(curve, other)), None)
                done.append((solution, curve))
                if same:
                    lines += [f"{head} the same as {same}", ""]
                    continue
                lines.append(head)
                words = list(curve["info"])
                heads = ["level", *words, *q.columns]
                rows = []
                for i, x in enumerate(q.axis):
                    if np.isnan(curve["values"][i]).all():
                        continue
                    cells = [f"{x:g}", *(str(curve["info"][w][i] or "-") for w in words)]
                    cells += [_shown(curve, i, j) for j in range(len(q.columns))]
                    rows.append(cells)
                width = [max(len(r[k]) for r in [heads, *rows]) for k in range(len(heads))]
                lines += ["  " + "  ".join(c.rjust(w) for c, w in zip(r, width))
                          for r in [heads, *rows[:16]]]
                if len(rows) > 16:
                    lines.append(f"  ... {len(rows) - 16} more (to_csv has all)")
                lines.append("")
        lines += [f"Note: {t}" for t in self.notes]
        return "\n".join(lines).rstrip()

    def plot(self):
        """A matplotlib figure with one panel per table: a line per solution, its band shaded."""
        try:
            from matplotlib import pyplot as plt, ticker
        except ImportError:
            raise ImportError("plots need matplotlib: pip install matplotlib") from None
        from .plot import FONT, _STYLES, _axes, _label, _unit_text
        figure, axes = plt.subplots(len(self.quantities), 1, squeeze=False,
                                    figsize=(6.5, 2.8 * len(self.quantities)),
                                    layout="constrained")
        for ax, (name, q) in zip(axes[:, 0], self.quantities.items()):
            _axes(ax, None)
            points = q.quantity in ("levels", "g") or len(q.axis) < 3
            for s, (solution, curve) in enumerate(q.curves.items()):
                for j, column in enumerate(q.columns):
                    colour, style = _STYLES[(j + s) % len(_STYLES)]
                    label = column if len(q.curves) == 1 else f"{column}, {solution}"
                    y = curve["values"][:, j]
                    low, high = ((None, None) if curve["lower"] is None
                                 else (curve["lower"][:, j], curve["upper"][:, j]))
                    if points:
                        x = q.axis + 0.1 * (s + j / len(q.columns))
                        ax.plot(x, y, "os^D"[s % 4], color=colour, ms=4, label=label)
                        if low is not None:
                            ax.vlines(x, low, high, color=colour, lw=1)
                    else:
                        ax.plot(q.axis, y, ls=style, color=colour, lw=1.2, label=label)
                        if low is not None:
                            ax.fill_between(q.axis, low, high, color=colour, alpha=0.2, lw=0)
            if points:
                ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
            unit = f" ({_unit_text(q.axis_unit)})" if q.axis_unit else ""
            _label(ax, q.axis_name + unit, f"{name} ({q.unit})" if q.unit else name)
            if 1 < len(ax.get_legend_handles_labels()[0]) <= 12:
                ax.legend(fontsize=FONT - 1)
        return figure


def _same_table(a: dict, b: dict) -> bool:
    """Do two solutions print alike (values and bands)?"""
    if a["info"] != b["info"] or a["why"] != b["why"]:
        return False
    keys = ("values",) if a["lower"] is None else ("values", "lower", "upper")
    return all(np.allclose(a[k], b[k], rtol=1e-6, atol=1e-7, equal_nan=True) for k in keys)


def _shown(curve: dict, i: int, j: int) -> str:
    """One number of the summary with its band, or with the reason why it has none."""
    value = curve["values"][i, j]
    if not np.isfinite(value):
        return "-"
    if curve["lower"] is None:
        return f"{value:.4f} (no error: {curve['why']})"
    if not np.isfinite(curve["lower"][i, j]):
        return f"{value:.4f} (no error: undefined in some draws)"
    down, up = value - curve["lower"][i, j], curve["upper"][i, j] - value
    size = max(abs(down), abs(up))
    if not size:
        return f"{value:.4f} +- 0"
    digits = 4 if size < 1e-9 else min(max(1 - math.floor(math.log10(size)), 0), 8)
    if abs(up - down) <= 0.2 * size:
        return f"{value:.{digits}f} +- {(up + down) / 2:.{digits}f}"
    return f"{value:.{digits}f} -{down:.{digits}f} +{up:.{digits}f}"


def _table(q: Quantity) -> str:
    """The CSV text of one table."""
    from .report import _csv                 # the report module is large and not needed before
    head = [f"{q.axis_name} ({q.axis_unit})" if q.axis_unit else q.axis_name]
    reasons = {}                             # solution -> one reason ("" if banded) per row
    for solution, curve in q.curves.items():
        if curve["lower"] is None:
            reasons[solution] = [curve["why"]] * len(q.axis)
        else:
            gap = np.any(np.isfinite(curve["values"]) & ~np.isfinite(curve["lower"]), axis=1)
            if gap.any():
                reasons[solution] = ["undefined in some draws" if g else "" for g in gap]
        head += [f"{solution}: {w}" for w in curve["info"]]
        unit = f" ({q.unit})" if q.unit else ""
        head += [f"{solution}: {c}{end}{unit}" for c in q.columns
                 for end in ("", " lower", " upper")]
        head += [f"{solution}: no error"] * (solution in reasons)

    def cell(array, i, j):
        return "" if array is None or not np.isfinite(array[i, j]) else float(array[i, j])

    rows = []
    for i, x in enumerate(q.axis):
        row = [float(x)]
        for solution, curve in q.curves.items():
            row += [curve["info"][w][i] or "" for w in curve["info"]]
            row += [cell(curve[k], i, j) for j in range(len(q.columns))
                    for k in ("values", "lower", "upper")]
            row += [reasons[solution][i]] if solution in reasons else []
        rows.append(row)
    return _csv(head, rows)


# ------------------------------------------------------------------------------ what goes in

@dataclass
class _Conditions:
    """The conditions of the quantities, checked; energies in ``unit`` or their usual unit."""

    T: np.ndarray | None
    B: np.ndarray | None
    field: float
    directions: list | None            # of unit vectors, with their names
    unit: str | None
    window: tuple | None
    resolution: float | None
    gamma: float
    Ei: float | None
    Q: object
    upper: str | None
    intensity: dict | None
    pol: str
    frequency: float | None
    plane: tuple | None
    angles: np.ndarray | None
    b_max: float
    n: float                           # refractive index of the host, for optical spectra
    local: str                         # local-field factor of electric dipole lines


def _numbers(value, what: str, positive: bool = False) -> np.ndarray | None:
    if value is None:
        return None
    try:
        out = np.atleast_1d(np.asarray(value, float))
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be numbers, not {value!r}") from None
    if out.ndim != 1 or not len(out):
        raise ValueError(f"{what} must be a number or a list of numbers")
    if not np.isfinite(out).all():
        raise ValueError(f"{what} must be finite numbers")
    if positive and not np.all(out > 0):
        raise ValueError(f"{what} must be above 0; got {out.min():g}")
    if len(out) > _MOST_POINTS:
        raise ValueError(f"{what}: {len(out)} values are too many; give at most {_MOST_POINTS}")
    return out


def _number(value, what: str, least: float | None = None, above: float | None = None):
    if value is None:
        return None
    out = _numbers(value, what)
    if len(out) != 1:
        raise ValueError(f"{what} must be one number, not {len(out)}")
    x = float(out[0])
    if above is not None and not x > above:
        raise ValueError(f"{what} must be above {above:g}; got {x:g}")
    if least is not None and not x >= least:
        raise ValueError(f"{what} must be at least {least:g}; got {x:g}")
    return x


def _direction(value) -> tuple[str, np.ndarray]:
    """(name, unit vector) of "x", "y", "z", "1,1,0" or three numbers."""
    if isinstance(value, str) and value in _AXES:
        return value, np.array(_AXES[value])
    try:
        parts = value.split(",") if isinstance(value, str) else value
        v = np.array([float(x) for x in parts])
    except (TypeError, ValueError):
        v = np.zeros(0)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError(f"the direction {value!r} is not x, y, z or three numbers like 1,1,0")
    if not np.any(v):
        raise ValueError("a direction of (0, 0, 0) has no length; give x, y, z or a vector")
    return ",".join(f"{x:g}" for x in v), v / np.linalg.norm(v)


def _directions(value) -> list | None:
    """One direction, or a list of them: [(name, unit vector)]."""
    if value is None:
        return None
    if isinstance(value, str) or not np.iterable(value):
        value = [value]
    value = list(value)
    if len(value) == 3 and all(isinstance(x, (int, float, np.number)) for x in value):
        value = [value]                                   # one vector
    out = dict(_direction(v) for v in value)
    if not out:
        raise ValueError("give at least one direction, or none")
    return list(out.items())


def _limit(numbers: int, what: str) -> None:
    if numbers > _MOST_VALUES:
        raise ValueError(f"{what}: {numbers:.3g} numbers, more than {_MOST_VALUES:.0e}; ask for "
                         "fewer temperatures, field values or points, or one quantity at a time")


def _check(quantities: list[str], c: _Conditions) -> None:
    """Every condition that is needed is there, and none is given that nothing uses."""
    asked = set(quantities)
    used = {
        "the temperatures T": (c.T, {*_BULK, "neutron", *_OPTICAL, "epr"}),
        "the field values B": (c.B, {"magnetization", "lines"}),
        "the fixed field": (c.field or None, {"chi", "chiT", "inverse_chi", "heat_capacity"}),
        "a direction": (c.directions, {*_BULK, "neutron", "lines", "epr"}),
        "a window": (c.window, {"neutron", *_OPTICAL, "lines"}),
        "a resolution": (c.resolution, {"neutron", *_OPTICAL}),
        "a Lorentzian width": (c.gamma or None, {"neutron", *_OPTICAL}),
        "an incident energy Ei": (c.Ei, {"neutron"}),
        "a momentum transfer Q": (None if np.ndim(c.Q) == 0 and c.Q == 0 else c.Q, {"neutron"}),
        "an emitting multiplet": (c.upper, {"emission"}),
        "intensity parameters": (c.intensity, set(_OPTICAL)),
        "a polarisation": (None if c.pol == "isotropic" else c.pol, set(_OPTICAL)),
        "a refractive index": (None if c.n == 1 else c.n, set(_OPTICAL)),
        "a local field": (None if c.local == "virtual" else c.local, set(_OPTICAL)),
        "a frequency": (c.frequency, {"epr"}),
        "a plane of rotation": (c.plane, {"epr"}),
        "rotation angles": (c.angles, {"epr"}),
    }
    for what, (value, users) in used.items():
        if value is not None and not asked & users:
            raise ValueError(f"{what}: only used for {', '.join(sorted(users))}, and none of "
                             "them was asked for")
    need = {"magnetization": ("T", "B"), "chi": ("T",), "chiT": ("T",), "inverse_chi": ("T",),
            "heat_capacity": ("T",), "neutron": ("T", "resolution"),
            "absorption": ("T", "window", "resolution"),
            "emission": ("T", "window", "resolution", "upper"), "lines": ("B", "directions"),
            "epr": ("T", "frequency")}
    words = {"T": "temperatures T (K)", "B": "field values B (tesla)",
             "resolution": "the resolution (Gaussian full width at half maximum)",
             "window": "the energy window (low, high)", "upper": "the emitting multiplet",
             "directions": "the direction of the field", "frequency": "the frequency (GHz)"}
    for quantity in quantities:
        missing = [words[n] for n in need.get(quantity, ()) if getattr(c, n) is None]
        if missing:
            flags = {"directions": "--direction"}
            raise Question(f"{quantity} needs {' and '.join(missing)}", [
                o for n in need[quantity] if getattr(c, n) is None
                for o in offer(n, {None: words[n]}, flags.get(n, '--' + n)
                               + (" VALUE VALUE" if n == "window" else " VALUE"))])
    if "epr" in asked and (c.plane is None) == (c.directions is None):
        raise ValueError("epr needs either a plane of rotation (two axes) or directions of B")
    widths = c.resolution is not None and asked & set(_OPTICAL)
    if c.unit is None and "neutron" in asked and (
            widths or c.window and asked & {"lines", *_OPTICAL}):
        raise ValueError("neutron energies are usually in meV and optical ones in cm^-1: give "
                         "the unit of the window and the widths")
    if "magnetization" in asked:
        _limit(len(c.T) * len(c.B), "magnetization")


# ------------------------------------------------------------------------------ the sources

@dataclass
class _Solution:
    """One parameter set, or one solution of a result.

    params(x) -> the parameters of the Hamiltonian; x0 the best x. covariance of x, or None
    with the reason in ``why``. equivalents : parameter sets that the data cannot tell from
    params(x0) (axes re-labelled).
    """

    name: str
    x0: np.ndarray
    params: Callable
    covariance: np.ndarray | None
    lo: np.ndarray
    hi: np.ndarray
    why: str = ""
    equivalents: list = field(default_factory=list)


@dataclass
class _Source:
    """turns : the rotations of the axes that nothing fixes (see ``fit.data._open_turns``), None if
    x is that of the parameters. why : the sentence that says why x is not fixed."""

    hamiltonian: object
    k: float
    solutions: list
    state: str
    notes: list
    warnings: list = field(default_factory=list)
    temperature: float | None = None
    turns: tuple | None = None
    why: str = ""


_WHY = {
    "none given": "No band: the parameters come without errors. Fit data and predict from the "
                  "result, or give the errors of the parameters.",
    "not fixed by the data": "No band: the data do not fix all parameters. The curve is that of "
                             "the best point of the fit; other parameters fit as well.",
    "no time was left for the errors": "No band: the time limit left no time for the errors of "
                                       "the fit. The curve is that of the minimum it reached.",
    "fit stopped by its time limit": "No band: the time limit ended the fit before a minimum was "
                                     "reached. The curve is that of the lowest point so far and "
                                     "may be far off: finish the fit first (larger max_seconds).",
    "no acceptable fit": "No band: the fit found no acceptable solution. The curve is that of the "
                         "best point; do not rely on it.",
    "at a bound": "No band: {} is at a bound and its error cannot be had. Widen the bounds and fit "
                  "again.",
    "no error from the fit": "No band: the fit gives no error for some parameters.",
    "not kept in this file": "No band: this result file does not keep the errors of this "
                             "solution; fit again to write it anew, or predict from the result "
                             "in Python.",
}


def _tied(values: dict, ties: Mapping, h) -> dict:
    """``values`` with the ties of the user applied and those of the group left to the
    Hamiltonian."""
    values = {n: v for n, v in values.items() if n not in h._ties}
    group = {n: sum(c * values.get(f, 0.0) for f, c in t.items()) for n, t in h._ties.items()}

    def value(name):
        if name in ties:
            return sum(c * value(n) for n, c in ties[name].items())
        return values.get(name, group.get(name, 0.0))

    return values | {name: value(name) for name in ties}


def _from_problem(problem: files.Problem, errors: Mapping | None) -> _Source:
    h = problem.hamiltonian
    params = problem.params()                       # ValueError: "no value for B44"
    scalars = set(h.ion.configuration.scalar_names) - {"E0"}
    if problem.basis != "multiplet" and not scalars & set(params):
        raise ValueError("there are no free-ion parameters: add 'free_ion LaF3' to the problem, "
                         "or give F2, F4, F6, zeta")
    notes = []
    if problem.free:
        notes.append(f"The values of {', '.join(problem.free)} are taken as written "
                     "(they are marked free in the problem): no fit was made here.")
    if problem.data or (problem.free and problem.levels):
        notes.append("The file holds data, which are not used here: fit it first and predict from "
                     "the result.")
    if problem.field is not None and np.any(problem.field):
        notes.append("The field of the problem file is not used; give B or the fixed field.")
    if errors is not None and not isinstance(errors, Mapping):
        raise ValueError(f"the errors are {{parameter: standard deviation}}, not {errors!r}")
    names = list(errors or {})
    covariance, why, x0 = None, "none given", np.zeros(0)
    if names:
        if wrong := [n for n in names if n not in params or n in problem.ties or n in h._ties]:
            raise ValueError(f"an error was given for {', '.join(wrong)}: errors go with "
                             "parameters that have a value of their own in the problem")
        sigma = np.array([_number(errors[n], f"the error of {n}", least=0.0) for n in names])
        x0 = np.array([params[n] for n in names], float)
        covariance, why = np.diag(sigma**2), ""
        notes.append(f"The errors of {', '.join(names)} (cm^-1) are taken as independent; "
                     "published errors are correlated, so the band can be too wide or too "
                     "narrow. Parameters without an error are held fixed.")
    known = problem._known()

    def make(x):
        return _tied(known | dict(zip(names, map(float, x))), problem.ties, h)

    bounds = [problem.bounds.get(n, (-math.inf, math.inf)) for n in names]
    solution = _Solution("solution 0", x0, make, covariance,
                         np.array([b[0] for b in bounds]), np.array([b[1] for b in bounds]), why)
    return _Source(h, problem.k, [solution], "", notes, temperature=problem.temperature)


def _state_notes(state: str, count: int, misfit) -> list[str]:
    out = []
    if state == "several":
        out.append(f"{count} solutions fit the data; each has its own curve and band. The data "
                   "do not say which is right: a prediction on which they differ is a "
                   "measurement that would tell.")
    elif state in ("open", *NO_ERRORS) and count > 1:
        out.append(f"The fit lists {count} solutions; only the best point is shown.")
    elif state == "local":
        out.append("The fit did not look for other solutions to the end; others may predict "
                   "something else.")
    if misfit:
        out.append(f"The model misses {', '.join(misfit)} by more than their errors. The errors "
                   "are enlarged for that, but the band does not contain the error of the model.")
    return out


def _array(values, missing: float = math.nan) -> np.ndarray:
    """An array of the numbers of a record, in which those that do not exist are None."""
    return np.array([_array(v, missing) if isinstance(v, list) else missing if v is None else v
                     for v in values], float)


def _from_record(record: Mapping, problem) -> _Source:
    """The source of a fit result: its ``to_dict()``, or the same read from a result file."""
    h = problem.hamiltonian
    band, state, misfit = record.get("band"), record["state"], record.get("misfit")
    warnings = list(record.get("warnings") or [])
    if held := record.get("estimates"):                  # the claim of the fit goes with it
        from .fit._claims import estimates_text
        said = estimates_text(held)
        if not any(said in w for w in warnings):         # a state_text among them may say it
            warnings.insert(0, said)
    count = len(record["solutions"]) if state == "several" else 1
    notes = _state_notes(state, len(record["solutions"]), misfit)
    solutions = []
    for i in range(count):
        if band:
            one = band["solutions"][i]
            x0, lo = _array(one["x"]), _array(band["lo"], -math.inf)
            hi, held = _array(band["hi"], math.inf), one["held"]
            covariance, scale = _array(one["covariance"]), one["scale"]
            equivalents = one["equivalents"]

            def make(x):
                new = band["base"] + _array(band["matrix"]) @ x
                values = band["constant"] | dict(zip(band["vary"], new.tolist()))
                return {n: v for n, v in values.items() if n not in h._ties}
        else:                                       # a file of an earlier version
            params = record["params"] if not i else record["solutions"][i]["params"]
            own = {n: v for n, v in params.items() if "." not in n}     # not a width or a shift
            free = [n for n in record["free"] if "." not in n]
            x0 = np.array([own[n] for n in free], float)
            bounds = [record["bounds"][n] for n in free]
            lo, hi = _array([b[0] for b in bounds], -math.inf), _array([b[1] for b in bounds],
                                                                       math.inf)
            held = [n for n, v, a, b in zip(free, x0, lo, hi)
                    if v <= a + 1e-9 * abs(a) or v >= b - 1e-9 * abs(b)]
            scale = (math.sqrt(record["chi2"] / record["dof"])
                     if any(w.startswith("chi2/dof = ") for w in warnings) else 1.0)
            covariance, equivalents = None, []
            if not i:
                place = [record["free"].index(n) for n in free]
                covariance = _array(record["covariance"])[np.ix_(place, place)] * scale**2
                equivalents = record.get("equivalents") or []

            def make(x, own=own, free=free):
                return _tied(own | dict(zip(free, map(float, x))), problem.ties, h)
        name = f"solution {i}"
        why = ("not fixed by the data" if state == "open"
               else "fit stopped by its time limit" if record.get("stopped")
               else "no acceptable fit" if state == "failed"
               else "no time was left for the errors" if state == "unfinished"
               else "not kept in this file" if covariance is None
               else "" if np.isfinite(covariance).all()
               else "at a bound" if held else "no error from the fit")
        if why:
            text = _WHY[why].format(", ".join(held))
            notes.append(f"{name}: {text}" if count > 1 else text)
        elif scale != 1.0:
            notes.append(f"{name}: chi2/dof = {scale**2:.3g}, so the sigmas are too small or the "
                         "model is incomplete; the band uses the scaled errors (the errors times "
                         f"sqrt(chi2/dof) = {scale:.3g}).")
        if band and held and not why:
            text = (f"{held[0]} is at its bound: the band takes its error as if it were free there"
                    if len(held) == 1 else
                    f"{', '.join(held)} are at their bounds: the band takes their errors as if "
                    "they were free there") + ", so it can be too wide."
            notes.append(f"{name}: {text}" if count > 1 else text)
        solutions.append(_Solution(name, x0, make, None if why else covariance, lo, hi, why,
                                   equivalents))
    turns = None if band and band["x_fixed"] else _open_turns(h.group)
    why = (band["x_why"] if band else "the angle between x and your a axis is unknown: the file "
           "does not say whether the fit determined it")
    if not band:
        notes.append("This result file was written by an earlier version of starkfield: it does "
                     "not keep the errors of the other solutions, whether multiplet centres were "
                     "free, or whether the data fix the direction of x (at a site where the "
                     "symmetry does not, x is taken as not fixed). Fit again to write it anew.")
    elif band["free_centres"]:
        notes.append("The fit gave every multiplet of the levels a free centre: energies between "
                     "multiplets rest on the free-ion parameters, and the band says nothing "
                     "about them.")
    estimated = [n for n, s in (record.get("sigmas") or {}).items() if s["estimated"]]
    dof = record.get("dof", 0)
    if estimated and dof < 10:
        notes.append(f"The errors of the data {', '.join(estimated)} were estimated from only "
                     f"{dof} degrees of freedom: the band may well be too narrow.")
    return _Source(h, problem.k, solutions, state, notes, warnings, turns=turns, why=why)


def _from_file(path: str | Path) -> _Source | None:
    """A result file of ``starkfield fit --json``; None if the file is something else."""
    text = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    if not re.search(r'"format"\s*:\s*"starkfield-result"', text):
        return None
    return _from_document(files._result_record(path), path, Path(path).parent)


def _from_document(record: Mapping, path, folder: Path | None) -> _Source:
    """The parsed document of ``starkfield fit --json``; path: what an error calls it."""
    result, kept = record["result"], record.get("problem", {})
    if not (isinstance(result, Mapping) and isinstance(kept, Mapping)):
        raise TypeError("result and problem are objects")
    if "fitted_by" in record or "state" not in result:
        raise ValueError(f"{path} holds a level fit (--certify or --method stages), which does "
                         "not say what its errors are worth: fit again without those options")
    if "problem" not in record:
        raise ValueError(f"{path} has no problem in it: write the result with 'starkfield fit "
                         "--json', or predict from the result in Python")
    problem = files.parse_problem(json.dumps(kept), folder)
    # what was said at the top of the file too, as "levels" and "convert" keep it
    said = [*(record.get("warnings") or ()), *(result.get("warnings") or ())]
    return _from_record({**result, "warnings": list(dict.fromkeys(said))}, problem)


def _source(source, errors) -> _Source:
    own = "a fit result has its own errors; errors go with a problem file"
    try:
        if isinstance(source, Mapping):             # a result that has been read already
            found = _from_document(source, "the result", None)
        else:
            found = _from_file(source) if isinstance(source, (str, Path)) else None
    except (KeyError, IndexError, TypeError, AttributeError) as error:
        name = "the result" if isinstance(source, Mapping) else source
        raise ValueError(f"{name} is not a complete result file (at {error}): write it again "
                         "with 'starkfield fit --json'") from None
    if found:
        if errors:
            raise ValueError(own)
        return found
    if isinstance(source, (str, Path)):
        source = files.load_problem(source)
    if isinstance(source, DataResult):
        if errors:
            raise ValueError(own)
        return _from_record(source.to_dict(), source.problem)
    if isinstance(source, files.Problem):
        return _from_problem(source, errors)
    raise ValueError("predict needs a problem (parameters) or the result of a fit of data; a "
                     "result of the level fit alone does not say what its errors are worth")


def _flip_to(h, field: dict, wanted: dict) -> tuple[dict, np.ndarray] | None:
    """(turned field, rotation) that makes ``wanted`` from ``field``, turned upside down and then
    by any angle about the axis that the point group leaves open; None if there is none."""
    free = _open_turns(h.group)
    if free is None or free[0] is None:
        return None
    axis, order = free
    names = sorted({*field, *wanted})

    def turned(degrees):
        rotation = rotation_matrix(axis, math.radians(degrees)) @ _flip(axis)
        return rotate(field, rotation), rotation

    def away(degrees):
        new = turned(degrees)[0]
        return sum((new.get(n, 0.0) - wanted.get(n, 0.0)) ** 2 for n in names)

    start = min(np.arange(0.0, 360 / order, 2.0), key=away)
    return turned(minimize_scalar(away, bounds=(start - 2, start + 2), method="bounded",
                                  options={"xatol": 1e-9}).x)


def _turns(h, values: dict, equivalents: list) -> list:
    """For each of the ``equivalents`` (parameter sets) the turn of the axes that makes it from
    ``values``, as a function of a parameter dict."""
    scalars = {*h.ion.configuration.scalar_names, *h._extra}

    def crystal(p):
        return {n: v for n, v in p.items() if n not in scalars and "." not in n and v}

    def filled(p):
        cf = crystal(p)
        return CrystalField(cf, group=h.group).params if h.group and cf else cf

    if not equivalents or not crystal(values):
        return []
    found = equivalent_solutions(filled(values), h.group)[1:]
    size = max(abs(v) for v in crystal(values).values())
    found += [f for other in equivalents if (f := _flip_to(h, filled(values), filled(other)))]
    out = []
    for other in equivalents:
        wanted = crystal(other)
        for turned, rotation in found:
            if all(abs(turned.get(n, 0.0) - wanted.get(n, 0.0)) <= 1e-6 * size
                   for n in {*turned, *wanted}):
                def turn(p, rotation=rotation, images={}):      # noqa: B006, kept per turn
                    old = crystal(p)
                    old |= {n: sum(c * old.get(f, 0.0) for f, c in t.items())
                            for n, t in h._ties.items() if any(f in old for f in t)}
                    new: dict = {}
                    for n, v in old.items():        # a turn is linear: each parameter once
                        if n not in images:
                            images[n] = rotate({n: 1.0}, rotation)
                        for m, w in images[n].items():
                            new[m] = new.get(m, 0.0) + v * w
                    biggest = max((abs(v) for v in new.values()), default=0.0)
                    return ({n: v for n, v in p.items() if n in scalars}
                            | {n: v for n, v in new.items()
                               if n not in h._ties and abs(v) > 1e-9 * biggest})
                out.append(turn)
                break
    return out


# ------------------------------------------------------------------------------ directions
# Where nothing fixes x, a field along n may lie anywhere that the open turns take n: on a cone
# about the axis of the turns, or anywhere at all. Its sign does not matter.

_SIX = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1],
                 [1, 1, 0], [0, 1, 1], [1, 0, 1]], float) / np.array([1, 1, 1, *[2**0.5] * 3])[:, None]


def _hemisphere(count: int) -> np.ndarray:
    """``count`` directions spread evenly over half a sphere (a Fibonacci lattice)."""
    z = (np.arange(count) + 0.5) / count
    phi = np.arange(count) * math.pi * (3 - math.sqrt(5))
    r = np.sqrt(1 - z**2)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


def _orbit(turns, n: np.ndarray):
    """(grid, near, spacing, stop, coarse, radius) of the directions that the open turns make of n:
    near(points, h) are the neighbours at the angle h, stop the finest step of a search, radius how
    close a point of the coarse set need not be kept beside another."""
    axis, order = turns
    if axis is None:
        steps = np.array([(math.cos(k * math.pi / 3), math.sin(k * math.pi / 3)) for k in range(6)])

        def near(points, h):
            first = np.cross(points, np.eye(3)[np.argmin(np.abs(points), axis=1)])
            first /= np.linalg.norm(first, axis=1)[:, None]
            tangent = np.stack([first, np.cross(points, first)], axis=1)
            out = points[:, None, :] + h * (steps @ tangent)
            return out / np.linalg.norm(out, axis=2)[:, :, None]

        return (_hemisphere(800), near, math.sqrt(2 * math.pi / 800), math.radians(0.5), _hemisphere(50),
                math.radians(4))
    period = 2 * math.pi / order
    count = math.ceil(math.degrees(period) - 1e-9)              # one degree apart
    grid = np.array([rotation_matrix(axis, period * i / count) @ n for i in range(count)])

    def near(points, h):
        return np.stack([points @ rotation_matrix(axis, a).T for a in (h, -h)], axis=1)

    width = math.sqrt(max(1 - float(n @ axis)**2, 0.0))         # the radius of the cone
    return grid, near, period / count, math.radians(0.2), grid[::10], math.radians(1.5) * width


def _search(function: Callable, grid, table, near, spacing: float, stop: float,
            apart: float) -> np.ndarray:
    """The directions of the smallest and of the largest value of every column of function(d):
    from the best two points of the grid that lie ``apart``, steps that halve down to ``stop``."""
    flat = table.reshape(len(grid), -1)
    close = math.cos(apart)
    start, column, sign = [], [], []
    for s in (1, -1):
        ranked = np.where(np.isnan(flat), math.inf, s * flat)
        for k, order in enumerate(np.argsort(ranked, axis=0, kind="stable")[:60].T):
            found = []
            for i in order:
                if len(found) == 2 or ranked[i, k] == math.inf:
                    break
                if not found or np.abs(grid[found] @ grid[i]).max() < close:
                    found.append(i)
            start += found
            column += [k] * len(found)
            sign += [s] * len(found)
    if not start:
        return grid[:1]
    points, column, sign = grid[start].copy(), np.array(column), np.array(sign)
    value = sign * flat[start, column]
    h, moves, active = spacing / 2, 0, np.ones(len(points), bool)
    while h > stop:
        tried = near(points[active], h)
        unique, back = np.unique(np.round(tried.reshape(-1, 3), 12), axis=0, return_inverse=True)
        found = function(unique).reshape(len(unique), -1)
        new = sign[active, None] * found[back.reshape(tried.shape[:2]), column[active, None]]
        new = np.where(np.isnan(new), math.inf, new)
        rows, j = np.arange(len(new)), np.argmin(new, axis=1)
        better = new[rows, j] < value[active]
        moved = np.flatnonzero(active)[better]
        points[moved], value[moved] = tried[rows[better], j[better]], new[rows[better], j[better]]
        moves += 1
        if len(moved) and moves < 3:                    # go on at this step where it helped
            active = np.zeros(len(points), bool)
            active[moved] = True
        else:
            h, moves, active = h / 2, 0, np.ones(len(points), bool)
    order = np.lexsort((value, column, sign))
    first = np.r_[True, (np.diff(column[order]) != 0) | (np.diff(sign[order]) != 0)]
    return points[order[first]]


def _cover(kept: np.ndarray, points: np.ndarray, radius: float) -> np.ndarray:
    """``kept`` and those of the points that are not within ``radius`` of one kept already."""
    close = math.cos(radius)
    for one in points:
        if np.abs(kept @ one).max() < close:
            kept = np.vstack([kept, one])
    return kept


def _sides(low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """(rows, 2 columns): smallest and largest, side by side for each column."""
    return np.stack([low, high], axis=2).reshape(len(low), -1)


def _differ(low: np.ndarray, high: np.ndarray, missing=False) -> bool:
    size = np.nanmax(np.abs(np.r_[low.ravel(), high.ravel(), 0.0]))
    with np.errstate(invalid="ignore"):
        return bool(np.any(missing) or np.any(high - low > 1e-7 * size + 1e-12))


def _range(turns, n: np.ndarray, values: Callable, models: list) -> Callable | None:
    """model -> smallest and largest of values(model, directions) (d, rows, columns) over the
    directions of n; None if they do not differ at the best parameters."""
    grid, near, spacing, stop, coarse, radius = _orbit(turns, n)
    tables = [values(m, grid) for m in models]
    if not any(_differ(np.fmin.reduce(v), np.fmax.reduce(v),
                       np.isnan(v).any(0) != np.isnan(v).all(0)) for v in tables):
        return None
    ends = [_search(lambda d, m=m: values(m, d), grid, v, near, spacing, stop, 2 * radius)
            for m, v in zip(models, tables)]
    # what the draws are evaluated on: the ends themselves and a coarse set between them
    kept = _cover(_cover(ends[0][:1], np.vstack(ends), radius / 4), coarse, radius)

    def evaluate(m):
        v = values(m, kept)
        return _sides(np.fmin.reduce(v), np.fmax.reduce(v))

    return evaluate


def _range_quadratic(turns, n: np.ndarray, values: Callable, models: list) -> Callable | None:
    """:func:`_range` of a quantity n.S.n, from its values in six directions."""
    axis = turns[0]
    if axis is not None:
        grid = np.array([rotation_matrix(axis, math.pi * i / 360) @ n for i in range(720)])
        x, y, z = grid.T
        monomials = np.stack([x * x, y * y, z * z, 2 * x * y, 2 * y * z, 2 * x * z], axis=1)

    def ends(m):
        v = values(m, _SIX)
        t = v.reshape(6, -1).copy()                     # S: xx, yy, zz, xy, yz, xz
        t[3:] -= (t[[0, 1, 0]] + t[[1, 2, 2]]) / 2
        if axis is None:
            found = np.linalg.eigvalsh(t[[0, 3, 5, 3, 1, 4, 5, 4, 2]].T.reshape(-1, 3, 3))
            low, high = found[:, 0], found[:, -1]
        else:
            found = monomials @ t
            low, high = found.min(axis=0), found.max(axis=0)
        return low.reshape(v.shape[1:]), high.reshape(v.shape[1:])

    if not any(_differ(*ends(m)) for m in models):
        return None
    return lambda m: _sides(*ends(m))


def _on_cone(turns, n: np.ndarray) -> str:
    """What the name of a ranged table says about the directions of n."""
    axis = turns[0]
    if axis is None:
        return ", any direction"
    if abs(n @ axis) < 1e-9:
        return ", any direction in the plane"
    return f", any direction on the cone about {'xyz'[int(np.argmax(axis))]}"


def _off_axis(turns, n: np.ndarray) -> bool:
    return turns[0] is None or abs(n @ turns[0]) < 1 - 1e-9


@dataclass
class _Part:
    """One table: evaluate(model) -> (len(axis), len(columns)); info(model) -> {word: list}.
    lines: of a spectrum, (initial(model) -> mask of states, signed unit factor, width).
    fresh: called before the curve and the band of a solution, forgets what was kept for the
    last one. powder: an average over all directions on a grid; no turn of the axes changes it."""

    name: str
    quantity: str
    axis_name: str
    axis_unit: str
    axis: np.ndarray
    columns: list
    unit: str
    evaluate: Callable
    info: Callable = lambda model: {}
    lines: tuple | None = None
    fresh: Callable = lambda: None
    powder: bool = False


def _both(columns: list) -> list:
    return [f"{c} {end}" for c in columns for end in ("smallest", "largest")]


def _part(turns, n, make: Callable, models: list, name, quantity, axis_name, axis_unit,
          axis, columns, unit, quadratic: bool = False) -> _Part:
    """A table of a quantity make(directions)(model) for the direction n (None: a powder); where
    the open turns move n and the values differ, their smallest and largest."""
    made: dict = {}

    def values(m, directions):
        out = []
        for d in directions:
            key = d.tobytes()
            if key not in made:
                made[key] = make(d[None])
            out.append(made[key](m))
        return np.array(out)

    ranged = None
    if turns is not None and n is not None and _off_axis(turns, n):
        ranged = (_range_quadratic if quadratic else _range)(turns, n, values, models)
    if ranged is None:
        evaluate = make(None if n is None else n[None])
    else:
        evaluate, columns, name = ranged, _both(columns), name + _on_cone(turns, n)
    return _Part(name, quantity, axis_name, axis_unit, axis, columns, unit, evaluate)


# ------------------------------------------------------------------------------ the quantities

def _starts(degeneracy) -> np.ndarray:
    return np.r_[0, np.cumsum(degeneracy)[:-1]].astype(int)


def _levels(c: _Conditions, models: list, turns, notes: list) -> list:
    unit = c.unit or "cm^-1"
    factor = unit_factor("cm^-1", unit)
    rows = max(len(m.scheme) for m in models)

    def energies(m):
        out = np.full((rows, 1), np.nan)
        e = m.energies[_starts(m.scheme.degeneracy)]
        out[:len(e), 0] = (e - m.energies[0]) * factor
        return out

    def info(m):
        scheme = m.scheme
        multiplet = [""] * len(scheme)
        for part in scheme.multiplets():
            for i in part.indices:
                multiplet[i] = part.label
        out = {"irrep": [s or "" for s in (scheme.irreps if scheme.irreps is not None
                                           else [""] * len(scheme))],
               "degeneracy": [int(d) for d in scheme.degeneracy], "multiplet": multiplet}
        return {w: v + [""] * (rows - len(v)) for w, v in out.items()}

    out = [_Part("levels", "levels", "level", "", np.arange(rows), ["energy"], unit, energies,
                 info)]
    operators = zeeman_operators(models[0].ion, models[0].k)
    kramers = models[0].ion.n % 2 == 1

    def tensors(m, levels) -> dict:
        """{level: G} of those of ``levels`` that are doublets of their own."""
        group, first = equal_groups(m.energies), _starts(m.scheme.degeneracy)
        out = {}
        for i in levels:
            if i >= len(first) or m.scheme.degeneracy[i] != 2:
                continue
            a = first[i]
            if (group[a] == group[a + 1] and (a == 0 or group[a - 1] != group[a])
                    and (a + 2 == len(group) or group[a + 2] != group[a])):
                v = m.vectors[:, a:a + 2]
                out[i] = g_tensor([v.conj().T @ (op @ v) for op in operators], kramers).G
        return out

    best = [tensors(m, range(rows)) for m in models]
    doublets = sorted({i for found in best for i in found})
    if not doublets:
        notes.append("No level is a doublet of its own, so there are no g values.")
        return out
    order, axis = (None, None) if turns is None else (turns[1], turns[0])
    tilted = turns is None and any(np.abs(G - np.diag(np.diag(G))).max() > 1e-8 * np.abs(G).max()
                                   for found in best for G in found.values())
    columns = ["g_x", "g_y", "g_z"] + (["g1", "g2", "g3"] if tilted else [])
    plane = None
    if tilted:
        notes.append("g_x, g_y, g_z are |g| for a field along x, y, z; g1 <= g2 <= g3 are the "
                     "principal values, whose axes are not x, y, z here.")
    elif turns is not None and axis is None:
        columns = ["g1", "g2", "g3"]
        notes.append("g: nothing fixes the axes, so only the principal values g1 <= g2 <= g3 are "
                     "given.")
    elif order == 2:
        columns = [f"g_{'xyz'[int(np.argmax(axis))]}", "g_perp1", "g_perp2"]
        plane = np.eye(3)[axis == 0]
        notes.append("g: x is not fixed, so for a field in the plane perpendicular to the "
                     "two-fold axis the principal values g_perp1 <= g_perp2 are given.")

    def roots(values):
        return np.sqrt(np.clip(values, 0, None))

    def g(m):
        found = tensors(m, doublets)
        table = np.full((len(doublets), len(columns)), np.nan)
        for row, i in zip(table, doublets):
            if (G := found.get(i)) is None:
                continue
            if columns[0] == "g1":
                row[:] = roots(np.linalg.eigvalsh(G))
            elif plane is not None:
                row[:] = np.r_[roots([axis @ G @ axis]),
                               roots(np.linalg.eigvalsh(plane @ G @ plane.T))]
            else:
                row[:3] = roots(np.diag(G))
                if tilted:
                    row[3:] = roots(np.linalg.eigvalsh(G))
        return table

    out.append(_Part("g", "g", "level", "", np.array(doublets), columns, "", g))
    return out


def _fixed_grid(data) -> Callable:
    """Keep the powder grid of the first parameters: one that changed from draw to draw would be
    noise in the derivative. The function returned forgets it: another solution needs its own,
    with another axis and size."""
    original, kept = data._powder, []

    def powder(low, average, strongest):
        if kept:
            return (*kept[0], None)
        directions, weights, value = original(low, average, strongest)
        kept.append((directions, weights))
        return directions, weights, value

    def forget():
        kept.clear()
        data._grid = None

    data._powder = powder
    return forget


def _inverse(table: np.ndarray) -> np.ndarray:
    """1/chi; the smallest of it comes from the largest chi."""
    with np.errstate(divide="ignore"):
        return 1 / table[:, ::-1]


def _bulk(quantity: str, c: _Conditions, models: list, turns, notes: list) -> list:
    out = []
    directed = quantity != "heat_capacity" or c.field        # none in zero field
    late = quantity == "inverse_chi" and not c.field
    for name, n in (c.directions or [("powder", None)]) if directed else [("", None)]:
        if quantity == "magnetization":
            columns, axis = [f"{t:g} K" for t in c.T], ("B", "T", c.B)
            shape, unit = (len(c.T), len(c.B)), "mu_B per ion"
        else:
            columns, axis = [quantity], ("T", "K", c.T)
            shape = (1, len(c.T))
            unit = {"chi": "emu/mol", "chiT": "emu K/mol", "inverse_chi": "mol/emu",
                    "heat_capacity": "J/(mol K)"}[quantity]

        forgets: list = []

        def make(v, shape=shape, forgets=forgets):
            v = None if v is None else v[0]
            if quantity == "magnetization":
                data = kinds.Magnetization(
                    np.tile(c.B, len(c.T)), np.zeros(len(c.T) * len(c.B)),
                    np.repeat(c.T, len(c.B)), direction=v, name="predicted")
            else:
                kind = (kinds.HeatCapacity if quantity == "heat_capacity"
                        else kinds.Susceptibility)
                data = kind(c.T, np.zeros(len(c.T)), field=c.field, direction=v, name="predicted")
            forgets.append(_fixed_grid(data))

            def evaluate(m):
                value = data.physics(m, {})[0]
                notes.extend(t.replace("predicted: ", f"{quantity}: ") for t in data.notes
                             if "not converged" in t)
                if quantity == "chiT":
                    value = value * c.T
                elif quantity == "inverse_chi" and not late:
                    with np.errstate(divide="ignore"):
                        value = 1 / value
                return value.reshape(shape).T

            return evaluate

        part = _part(turns, n, make, models, f"{quantity} {name}".strip(), quantity, *axis,
                     columns, unit, quadratic=quantity in ("chi", "chiT", "inverse_chi") and not c.field)
        if late:                            # the ends of chi are turned over afterwards
            part.evaluate = lambda m, found=part.evaluate: _inverse(found(m))
        part.fresh = lambda forgets=forgets: [forget() for forget in forgets]
        part.powder = n is None
        out.append(part)
    return out


def _no_line(model: Model, window, factor, unit: str, where: str):
    levels = ", ".join(f"{e:.4g}" for e in model.scheme.relative[:8] * factor)
    raise ValueError(f"no line {where}lies in the window {window[0]:g} to {window[1]:g} {unit}; "
                     f"the levels are at {levels}{', ...' if len(model.scheme) > 8 else ''} {unit}")


def _grid(c: _Conditions, models: list, window, unit: str, transitions: Callable,
          what: str) -> np.ndarray:
    """The energies of a spectrum: points where the lines of any solution are, twelve per width
    and each line itself, and a coarse grid between; the size follows the number of lines.
    transitions(model) -> line energies in ``unit``."""
    low, high = window
    width = max(c.resolution, c.gamma)
    step = width / 12
    lines = np.concatenate([transitions(m) for m in models])
    lines = lines[(lines > low - 32 * width) & (lines < high + 32 * width)]
    if not np.any((lines >= low - 2 * width) & (lines <= high + 2 * width)):
        _no_line(models[0], window, unit_factor("cm^-1", unit), unit, f"of the {what} ")
    lines = np.unique(np.round(lines / (1e-6 * width))) * (1e-6 * width)       # equal ones once
    x = lines
    if len(lines) <= _MOST_POINTS:
        outer = (12 * np.array([2.5, 3, 4, 5, 7, 10, 16, 32])).astype(int)
        offsets = np.r_[np.arange(-24, 25), outer, -outer]
        places = np.unique(np.rint((lines - low) / step).astype(np.int64)[:, None] + offsets)
        x = np.concatenate([low + places * step, lines, np.linspace(low, high, 401)])
        x = np.unique(x[(x >= low) & (x <= high)])
        x = x[np.r_[True, np.diff(x) > 1e-3 * step]]
    if len(x) > _MOST_POINTS or len(x) * len(lines) * len(c.T) > _MOST_WORK:
        raise ValueError(f"{what}: the {len(lines)} lines of width {width:g} {unit} in the window "
                         f"need {len(x)} points at {len(c.T)} temperatures, too many: make the "
                         "window narrower or the resolution wider")
    return x


def _check_q(c: _Conditions, window, unit: str, notes: list) -> None:
    """With Ei the momentum transfers are bounded: |k_i - k_f| <= Q <= k_i + k_f."""
    low_q, high_q = (c.Q, c.Q) if np.ndim(c.Q) == 0 else c.Q
    if c.Ei is None or not high_q:
        return
    mev = unit_factor(unit, "meV")
    ends = np.array(window) * mev
    k_i, k_f = math.sqrt(c.Ei * mev / _NEUTRON), np.sqrt((c.Ei * mev - ends) / _NEUTRON)
    most = k_i + k_f[0]
    least = 0.0 if ends[0] <= 0 <= ends[1] else float(np.abs(k_i - k_f).min())
    if low_q > most or high_q < least:
        raise ValueError(f"Q = {low_q:g}{'' if low_q == high_q else f' to {high_q:g}'} 1/angstrom "
                         f"cannot be reached with Ei = {c.Ei:g} {unit} in this window: neutrons "
                         f"there have Q from {least:.3g} to {most:.3g} 1/angstrom")
    if low_q < np.abs(k_i - k_f).max() or high_q > (k_i + k_f).min():
        notes.append(f"neutron: with Ei = {c.Ei:g} {unit} not every energy transfer of the window "
                     "can be reached at this Q; the curve is calculated there all the same.")


def _neutron(c: _Conditions, models: list, turns, notes: list) -> list:
    unit = c.unit or "meV"
    factor = unit_factor("cm^-1", unit)                 # also refuses an unknown unit
    window = c.window
    if window is None:
        top = max(float(m.scheme.multiplets()[0].energies.max() - m.scheme.energies[0])
                  for m in models)
        high = 1.1 * top * factor + 3 * (c.resolution + c.gamma)
        if c.Ei is not None:
            high = min(high, 0.95 * c.Ei)
        window = (0.0, high)
        notes.append(f"neutron: no window given, so 0 to {high:.4g} {unit} (the ground "
                     "multiplet).")
    if c.Ei is not None and not window[1] < c.Ei:
        raise ValueError(f"the window reaches {window[1]:g} {unit}: neutrons cannot lose more "
                         f"than the incident energy {c.Ei:g}")
    _check_q(c, window, unit, notes)

    def transitions(m):
        E = m.energies - m.energies[0]
        warm = E <= 14 * K_B * c.T.max()                # populations above 1e-6
        out = (E[None, :] - E[warm][:, None]).ravel()
        return out[np.abs(out) > 1e-6] * factor

    x = _grid(c, models, window, unit, transitions, "neutron spectrum")
    _limit(len(x) * len(c.T), "neutron")
    out = []
    for name, n in c.directions or [("powder", None)]:
        def make(v):
            data = [kinds.NeutronSpectrum(
                x, np.zeros(len(x)), float(t), unit=unit, Ei=c.Ei, Q=c.Q, resolution=c.resolution,
                gamma=c.gamma, direction=None if v is None else v[0], absolute=True,
                elastic="fit", name="predicted") for t in c.T]
            return lambda m: np.array([d.curve(m, {}).offset for d in data]).T

        out.append(_part(turns, n, make, models, f"neutron {name}", "neutron", "energy transfer",
                         unit, x, [f"{t:g} K" for t in c.T], "mb/sr/meV/ion", quadratic=True))
        out[-1].lines = (lambda m: (m.energies - m.energies[0]) <= 4.6 * K_B * c.T.max(), factor,
                         max(c.resolution, c.gamma))
    notes.append("neutron: magnetic scattering of the levels in the dipole approximation; the "
                 "elastic line (and any line at zero transfer) is left out"
                 + (", no factor k_f/k_i without Ei" if c.Ei is None else "")
                 + (", form factor 1 (Q = 0)" if np.ndim(c.Q) == 0 and c.Q == 0 else "") + ".")
    return out


def _optical(quantity: str, c: _Conditions, models: list, turns, notes: list) -> list:
    unit = c.unit or "cm^-1"
    factor = unit_factor("cm^-1", unit)
    h = models[0].hamiltonian
    inversion = h.group is not None and any(np.allclose(r, -np.eye(3))
                                            for r in h.group.operations)
    refused: tuple = ()
    free: tuple = ()                                    # polarisations the open angle leaves alone
    if turns is not None and turns[1] == 2:
        # x unknown about a two-fold axis. A turn about it leaves light as it is whose fields that
        # count lie along the axis or circle it: the magnetic one and, where the lines have
        # electric-dipole strengths (no inversion, or intensity parameters given), also the electric
        # one. ("sigma" has its magnetic field along z, "pi" and "alpha" along y.)
        electric = bool(c.intensity) or not inversion
        if turns[0][2]:
            free = ("+", "-") if electric else ("sigma", "+", "-")
        else:
            free = () if electric else ("pi", "alpha")
        refused = tuple(p for p in ("pi", "sigma", "alpha", "+", "-") if p not in free)
    if turns is not None and (turns[0] is None and c.pol != "isotropic" or c.pol in refused):
        names = ("isotropic", *free)
        other = " or ".join((", ".join(names[:-1]), names[-1])) if free else "isotropic"
        raise ValueError(f"polarisation {c.pol}: the angle between x and your a axis is not "
                         "known, so light of this polarisation is not defined; ask for " + other)
    if not c.intensity and not inversion:
        raise ValueError(f"the strengths of the {quantity} lines are not known from the levels: "
                         "the electric-dipole ones need intensity parameters (A^lambda_tp). "
                         "Give them, or ask for 'lines', which gives the positions only")
    emission = quantity == "emission"
    window = c.window

    def initial(m):
        E = m.energies - m.energies[0]
        if not emission:
            return E <= max(27.7 * K_B * c.T.max(), 1e-6)      # populations above 1e-12
        try:
            upper = m.scheme.multiplet(c.upper)
        except (KeyError, ValueError):
            labels = ", ".join(part.label for part in m.scheme.multiplets()[:12])
            raise ValueError(f"there is no multiplet {c.upper!r}; there are {labels}") from None
        return np.isin(np.repeat(np.arange(len(m.scheme)), m.scheme.degeneracy), upper.indices)

    def transitions(m):
        E = m.energies - m.energies[0]
        out = (E[None, :] - E[initial(m)][:, None]).ravel() * (-factor if emission else factor)
        return out[np.abs(out) > 1e-6]

    x = _grid(c, models, window, unit, transitions, quantity)
    _limit(len(x) * len(c.T), quantity)
    centre = x / factor                                     # cm^-1
    reach = (5 * c.resolution + 200 * c.gamma) / factor
    low, high = centre[0] - reach, centre[-1] + reach
    fwhm, gamma = c.resolution / factor, c.gamma / factor
    shape = ("voigt" if gamma else "gaussian")
    run = emission_spectrum if emission else absorption_spectrum

    def evaluate(m):
        E, start = m.energies - m.energies[0], initial(m)
        if emission:
            final = (E >= E[start].min() - high) & (E <= E[start].max() - low)
        else:
            final = (E >= E[start].min() + low) & (E <= E[start].max() + high)
        t = Transitions(m.scheme, A=c.intensity, group=h.group if c.intensity else None)
        return np.array([run(t, centre, float(T), (fwhm, gamma) if gamma else fwhm, shape,
                             pol=c.pol, n=c.n, local=c.local, initial=start, final=final)
                         for T in c.T]).T

    if c.intensity:
        notes.append(f"{quantity}: line strengths from the intensity parameters given; their "
                     "errors are not in the band."
                     + ("" if turns is None else " They refer to axes, and x of these "
                        "parameters is a choice: the strengths hold only if both use the same."))
    else:
        notes.append(f"{quantity}: the site has an inversion centre, so only magnetic-dipole "
                     "lines are zero-phonon lines; these are shown.")
    elsewhere = emission and unit != "cm^-1"            # a cross section is no density
    electric = (f", local field {c.local} (factor {float(local_field(c.n, c.local)):.4g} on the "
                "electric dipole)" if c.intensity else "")
    notes.append(f"{quantity}: refractive index {c.n:g}{electric}, no vibronic sidebands"
                 + (f"; the values are per cm^-1, also on an axis in {unit}" if elsewhere else "")
                 + ".")
    unit_of = "cm^2" if not emission else "s^-1 cm" if c.pol == "isotropic" else "s^-1 sr^-1 cm"
    def strong(m):
        """The states that light starts from: those of the lines a measurement would show."""
        E, start = m.energies - m.energies[0], initial(m)
        return start & (E <= E[start].min() + 4.6 * K_B * c.T.max())

    return [_Part(quantity, quantity, "energy", unit, x, [f"{t:g} K" for t in c.T], unit_of,
                  evaluate, lines=(strong, -factor if emission else factor,
                                   max(c.resolution, c.gamma)))]


def _lines(c: _Conditions, models: list, turns, notes: list) -> list:
    unit = c.unit or "cm^-1"
    factor = unit_factor("cm^-1", unit)
    window = c.window
    if window is None:
        top = max(float(m.scheme.multiplets()[0].energies.max() - m.scheme.energies[0])
                  for m in models)
        window = (0.0, max(top * factor * (1 + 1e-9), 0.0))
    slack = 1e-9 * max(abs(window[0]), abs(window[1]), 1.0)
    keys, highest = set(), 0.0
    for m in models:
        E = m.energies - m.energies[0]
        for i in range(int(m.scheme.degeneracy[0])):
            for f in range(i + 1, len(E)):
                if window[0] - slack <= (E[f] - E[i]) * factor <= window[1] + slack:
                    keys.add((i, f))
                    highest = max(highest, float(E[f]))
    if not keys:
        _no_line(models[0], window, factor, unit, "from the ground level ")
    if len(keys) > _MOST_LINES:
        raise ValueError(f"{len(keys)} lines lie in the window {window[0]:g} to {window[1]:g}; "
                         f"make it narrower (at most {_MOST_LINES})")
    keys = sorted(keys)
    i, f = np.array(keys).T
    cut = highest + 2000.0                   # states further up act in second order
    out = []
    for name, n in c.directions:
        def make(v):
            fields = c.B[:, None] * v[0][None, :]

            def evaluate(m):
                low = m.low(cut)
                e = np.linalg.eigvalsh(low.hamiltonian(fields))
                return (e[:, f] - e[:, i]) * factor

            return evaluate

        out.append(_part(turns, n, make, models, f"lines {name}", "lines", "B", "T", c.B,
                         [f"{a}-{b}" for a, b in keys], unit))
    notes.append("lines: positions only, from the states of the ground level; 'i-f' numbers the "
                 "states by energy at each field, counted from 0. Which of them are seen "
                 "(selection rules, strengths) is not predicted.")
    return out


def _epr(c: _Conditions, models: list, turns, notes: list) -> list:
    T = float(c.T[0])
    if len(c.T) > 1:
        raise ValueError("epr is for one temperature at a time")
    if c.plane:
        (_, a), (_, b) = (_direction(v) for v in c.plane)
        b = b - (a @ b) * a
        if np.linalg.norm(b) < 1e-8:
            raise ValueError("the two axes of the plane of rotation are parallel")
        b /= np.linalg.norm(b)
        axis = np.arange(0.0, 181.0, 10.0) if c.angles is None else c.angles
        radians = np.radians(axis)
        directions = np.cos(radians)[:, None] * a + np.sin(radians)[:, None] * b
        head = ("angle", "degrees from the first axis of the plane")
    else:
        if c.angles is not None:
            raise ValueError("angles go with a plane of rotation")
        directions = np.array([n for _, n in c.directions])
        axis, head = np.arange(len(directions)), ("direction", "number in the order given")

    def resonances(m, directions):
        low = m.low(3000.0)
        symmetric = (low.T + low.T.swapaxes(0, 1)) / 2
        system = SpinSystem(np.diag(low.E) / GHZ, [MU_B * z / GHZ for z in low.Z],
                            None if low.complete else -MU_B**2 * symmetric / GHZ)
        return rotation_pattern(system, c.frequency, directions, c.b_max, T=T).resonances

    def named(lines) -> dict:
        """{(lower, upper, number among these): field}, in the order of the field."""
        out, seen = {}, {}
        for line in lines:
            pair = (line.lower, line.upper)
            seen[pair] = seen.get(pair, -1) + 1
            out[(*pair, seen[pair])] = line
        return out

    stored: dict = {}                               # of the models of the best parameters

    def lines_at(m, directions) -> list:
        if not any(m is one for one in models):
            return list(map(named, resonances(m, directions)))
        keys = [(id(m), d.tobytes()) for d in directions]
        missing = {k: d for k, d in zip(keys, directions) if k not in stored}
        if missing:
            found = resonances(m, np.array(list(missing.values())))
            stored.update(zip(missing, map(named, found)))
        return [stored[k] for k in keys]

    # rows that the open turns move, by the cone that their direction lies on
    cones: dict = {}
    if turns is not None:
        for row, n in enumerate(directions):
            if _off_axis(turns, n):
                key = 0 if turns[0] is None else round(float(abs(n @ turns[0])), 6)
                cones.setdefault(key, []).append(row)
    looked = np.vstack([directions, *(_orbit(turns, directions[rows[0]])[0]
                                      for rows in cones.values())])
    keys, started = set(), time.perf_counter()
    for m in models:
        for found in lines_at(m, looked):
            strongest = max((x.intensity for x in found.values()), default=0.0)
            keys |= {k for k, line in found.items() if line.intensity > 1e-3 * strongest}
    keys = sorted(keys)
    if not keys:
        raise ValueError(f"no resonance up to {c.b_max:g} T at {c.frequency:g} GHz; raise the "
                         "largest field, or the frequency")
    def called(key) -> str:
        a, b, n = key
        return f"{a}-{b}" + (f" #{n + 1}" if n else "")

    columns = [called(k) for k in keys]
    if cones:                       # a search per line and end: some tens of them each
        each = (time.perf_counter() - started) / (len(looked) * len(models))
        _say_slow(each * len(keys) * len(cones) * (150 if turns[0] is None else 30),
                  "finding the ranges of the epr lines",
                  "a smaller largest field (b_max), a direction along z or a fit that fixes x")

    def make(v):
        def evaluate(m):
            found = lines_at(m, v)
            return np.array([[one[k].B if k in one else math.nan for k in keys] for one in found])

        return evaluate

    ranged, partial, weak = [], False, set()        # (rows, model -> their range, name)
    for rows in cones.values():
        n = directions[rows[0]]
        found = _range(turns, n, lambda m, d: make(d)(m)[:, None, :], models)
        if found:
            ranged.append((rows, found, _on_cone(turns, n)))
            grid = _orbit(turns, n)[0]
            for m in models:                        # which lines are not at every angle
                there = Counter(k for one in lines_at(m, grid) for k in one)
                partial |= any(0 < there[k] < len(grid) for k in keys)
                weak |= {k for k, v in there.items() if k not in keys and v >= len(grid) / 20}
    name, evaluate = "epr", make(directions)
    if ranged:
        at_x = evaluate

        def evaluate(m):
            out = np.repeat(at_x(m), 2, axis=1)
            for rows, found, _ in ranged:
                out[rows] = found(m)[0]
            return out

        said = {one for _, _, one in ranged}
        name += (said.pop() if len(said) == 1
                 else f", any direction about {'xyz'[int(np.argmax(turns[0]))]}")
        columns = _both(columns)
    notes.append(f"epr: {c.frequency:g} GHz at {T:g} K, fields up to {c.b_max:g} T, "
                 "perpendicular mode; 'i-f' numbers the two states by energy at the resonance. "
                 "Lines weaker than 1e-3 of the strongest in every direction are left out."
                 + (" A range covers the directions in which the line has a resonance up to "
                    "the largest field; lines that exist only in a narrow range of angles may "
                    "be missing." if ranged else "")
                 + (" For a line that is there in only some directions an end may be short by "
                    "about 10 % of the range." if partial else "")
                 + (f" Not shown although there at many angles, since weaker than that: "
                    f"{', '.join(map(called, sorted(weak)))}." if weak else ""))
    return [_Part(name, "epr", *head, np.asarray(axis, float), columns, "T", evaluate)]


def _say_slow(seconds: float, what: str, shorter: str) -> None:
    if seconds > 30:
        log.warning("predict: %s will take about %.0f s; %s make it shorter", what, seconds,
                    shorter)


def _parts(quantities, c, models, turns, notes) -> list:
    out = []
    for quantity in quantities:
        if quantity == "levels":
            out += _levels(c, models, turns, notes)
        elif quantity in _BULK:
            out += _bulk(quantity, c, models, turns, notes)
        elif quantity in _OPTICAL:
            out += _optical(quantity, c, models, turns, notes)
        else:
            build = {"neutron": _neutron, "lines": _lines, "epr": _epr}[quantity]
            out += build(c, models, turns, notes)
    return out


# ------------------------------------------------------------------------------ the bands

class _Sampler:
    """Draws x from the normal distribution of a solution, kept inside its bounds."""

    def __init__(self, x0, root, lo, hi, seed):
        self.x0, self.root, self.lo, self.hi = x0, root, lo, hi
        self.rng = np.random.default_rng(seed)

    def _inside(self, z):
        x = self.x0 + z @ self.root.T
        return x[np.all((x >= self.lo) & (x <= self.hi), axis=1)]

    def __call__(self, n: int) -> np.ndarray:
        r = self.root.shape[1]
        z = self.rng.standard_normal(((n + 1) // 2, r))
        if len(z) > r:                          # pairs +-z with exactly unit covariance
            value, vector = np.linalg.eigh(z.T @ z / len(z))
            z = z @ (vector / np.sqrt(value)) @ vector.T
        x = self._inside(np.vstack([z, -z])[:n])
        for _ in range(1000):
            if len(x) >= n:
                return x[:n]
            x = np.vstack([x, self._inside(self.rng.standard_normal((n, r)))])
        raise _Outside


class _Outside(Exception):
    """Next to nothing of the distribution lies inside the bounds."""


def _band(evaluate: Callable, y0: np.ndarray, s: _Solution, level: float, draws: int, seed,
          floor: np.ndarray):
    """(lower, upper, from_draws) of the flat predictions y = evaluate(x) around y0 = y(x0)."""
    value, vector = np.linalg.eigh((s.covariance + s.covariance.T) / 2)
    keep = value > 1e-14 * max(value.max(initial=0.0), 0.0)
    # the symmetric square root: it, and so every draw, does not depend on the signs or the order
    # of the eigenvectors, which differ from one computer to the next
    root = (vector[:, keep] * np.sqrt(value[keep])) @ vector[:, keep].T
    if not np.any(root):
        return y0.copy(), y0.copy(), np.zeros(len(y0), bool)
    needed = max(draws, math.ceil(20 / (1 - level)))
    if needed * len(y0) > _MOST_HELD:
        raise ValueError(f"a band of {len(y0)} numbers from {needed} draws needs too much memory: "
                         "ask for fewer temperatures, field values or points, or one quantity at "
                         "a time")
    step = 0.02
    variance = np.zeros(len(y0))
    for column in root.T:
        difference = evaluate(s.x0 + step * column) - evaluate(s.x0 - step * column)
        variance += (difference / (2 * step)) ** 2
    sigma = np.sqrt(variance)
    sampler = _Sampler(s.x0, root, s.lo, s.hi, seed)
    sample = np.array([evaluate(x) for x in sampler(needed)])

    def quantile(p):
        with np.errstate(invalid="ignore"):
            out = np.full(len(y0), np.nan)
            columns = np.mean(np.isfinite(sample), axis=0) >= 0.95
            finite = np.where(np.isfinite(sample[:, columns]), sample[:, columns], np.nan)
            out[columns] = np.nanquantile(finite, p, axis=0)
        return out

    def disagree():
        bad = ~np.isfinite(sigma)
        for p in {_ONE, level}:
            z = norm.ppf((1 + p) / 2)
            for width in (y0 - quantile((1 - p) / 2), quantile((1 + p) / 2) - y0):
                with np.errstate(invalid="ignore"):
                    bad |= ~(np.abs(width / z - sigma) <= _APART * sigma + floor)
        return bad

    bad = disagree()
    if ((bad & np.isfinite(y0)).any() and needed < _MORE      # not by the noise of the draws
            and _MORE * len(y0) <= _MOST_HELD):
        sample = np.vstack([sample, [evaluate(x) for x in sampler(_MORE - needed)]])
        bad = disagree()
    z = norm.ppf((1 + level) / 2)
    # sorted levels that nearly cross have quantiles to one side of the best value: keep it inside
    lower = np.where(bad, np.minimum(quantile((1 - level) / 2), y0), y0 - z * sigma)
    upper = np.where(bad, np.maximum(quantile((1 + level) / 2), y0), y0 + z * sigma)
    missing = ~np.isfinite(y0)
    lower[missing] = upper[missing] = np.nan
    return lower, upper, bad & ~missing


def _positions(part: _Part, s: _Solution, at: Callable, model: Model, table: np.ndarray,
               notes: list) -> None:
    """Say so where the errors move a line of a spectrum by more than its width: a band taken
    energy by energy does not show that."""
    initial, factor, width = part.lines
    states = np.flatnonzero(initial(model))

    def lines(m):
        E = m.energies - m.energies[0]
        return (E[None, :] - E[states][:, None]).ravel() * factor

    value, vector = np.linalg.eigh((s.covariance + s.covariance.T) / 2)
    root = vector * np.sqrt(np.clip(value, 0, None))
    if not np.any(root):
        return
    try:
        variance = sum((lines(at(s.x0 + 0.02 * column)) - lines(at(s.x0 - 0.02 * column)))**2
                       for column in root.T if np.any(column)) / 0.04**2
    except ValueError:                              # no parameters can be had beside x0
        return
    here, sigma = lines(model), np.sqrt(variance)
    height = np.fmax.reduce(table / np.maximum(np.nanmax(table, axis=0), 1e-300), axis=1)
    bad = ((sigma > width) & (np.abs(here) > 1e-6) & (here >= part.axis[0]) & (here <= part.axis[-1])
           & (np.interp(here, part.axis, height) > 0.02))
    if bad.any():
        k = np.flatnonzero(bad)[np.argmax(sigma[bad])]
        unit = part.axis_unit
        notes.append(f"{part.name}: the errors of the parameters move the line at {here[k]:.4g} "
                     f"{unit} by +-{sigma[k]:.2g} {unit} (68 %), more than its width of "
                     f"{width:g} {unit}: there the band, taken energy by energy, says little; "
                     "what is known is the position and its error.")


def _curves(given: _Source, s: _Solution, turn, model: Model, parts: list, level, draws, seed,
            notes) -> list:
    """[{values, lower, upper, from_draws, why, info}] of each part for one solution."""
    sizes = [(len(p.axis), len(p.columns)) for p in parts]
    cuts = np.cumsum([n * m for n, m in sizes])[:-1]

    def values(m):
        return np.concatenate([np.ravel(p.evaluate(m)) for p in parts])

    def at(x):
        params = s.params(x)
        return Model(given.hamiltonian, params if turn is None else turn(params), [], given.k)

    def evaluate(x):
        return values(at(x))

    for part in parts:
        part.fresh()
    y0 = values(model)
    bands, why = None, s.why
    if s.covariance is not None:
        floor = np.concatenate([np.full(len(v), 1e-7 * np.abs(v[np.isfinite(v)]).max(initial=0.0)
                                        + 1e-12) for v in np.split(y0, cuts)])
        try:
            bands = _band(evaluate, y0, s, level, draws, seed, floor)
        except _Outside:
            why = "draws leave the bounds"
            notes.append(f"{s.name}: no band, the errors reach far outside the bounds.")
    out = []
    for number, (part, shape) in enumerate(zip(parts, sizes)):
        def table(flat, number=number, shape=shape):
            return np.split(flat, cuts)[number].reshape(shape)

        if part.lines and s.covariance is not None:
            _positions(part, s, at, model, table(y0), notes)
        curve = {"values": table(y0), "lower": None, "upper": None,
                 "from_draws": np.zeros(shape, bool), "why": why, "info": part.info(model)}
        if bands:
            curve["lower"], curve["upper"] = table(bands[0]), table(bands[1])
            curve["from_draws"] = table(bands[2])
        out.append(curve)
    return out


# ------------------------------------------------------------------------------ the function

def predict(source, quantities=("levels",), *, T=None, B=None, field: float = 0.0,
            direction=None, unit: str | None = None, window=None, resolution: float | None = None,
            gamma: float = 0.0, Ei: float | None = None, Q=0.0, upper: str | None = None,
            intensity: Mapping | None = None, pol: str = "isotropic", n: float = 1.0,
            local: str = "virtual",
            frequency: float | None = None, plane=None, angles=None, b_max: float = 2.0,
            errors: Mapping | None = None, level: float = _ONE, draws: int = _DRAWS,
            seed: int = 0) -> Prediction:
    """Predict measurements from a parameter set or a fit.

    Parameters
    ----------
    source : a :class:`~starkfield.io.Problem`, the :class:`~starkfield.fit.data.DataResult` of a
        fit of data, the path of a problem file or of a result of ``starkfield fit --json``, or
        that result as a dict (the whole document).
    quantities : names of :data:`QUANTITIES`.
    T : temperatures (K): the curves of magnetization, neutron, absorption and emission, the
        abscissa of chi, chiT, inverse_chi and heat_capacity; one value for epr.
    B : field values (T) of magnetization and lines. field : one field (T) for chi (then M/H, as
        measured; without it the zero-field derivative) and
        heat_capacity.
    direction : "x", "y", "z", three numbers, or a list of these; None is a powder.
    unit : of all energies given and returned: "cm^-1", "meV", "GHz", "THz", "K". Without it
        neutron energies are meV, all others cm^-1.
    window : (low, high) in ``unit``. resolution, gamma : Gaussian and Lorentzian full width at
        half maximum. Ei, Q (1/angstrom, or (Qmin, Qmax)) : of neutrons.
    upper : the emitting multiplet. intensity : A^lambda_tp (cm), required for optical spectra
        unless the site has inversion. pol : as in :meth:`~starkfield.optical.Transitions.intensity`.
    n : refractive index of the host, one positive number, of absorption and emission; local : the
        local-field factor of their electric-dipole lines, "virtual" ((n^2 + 2)/3), "empty" or
        "none", see :func:`~starkfield.optical.local_field`. A biaxial crystal such as Y2SiO5 has an
        index for each polarisation of the light: give the one of ``pol``, one call per polarisation.
    frequency (GHz), plane (two axes) with angles (degrees) or direction, b_max (T) : of epr.
    errors : {parameter: one standard deviation in cm^-1, package convention} of a problem file,
        e.g. of a published set; taken as independent.
    level : of the band, e.g. 0.6827 (one standard deviation) or 0.95. draws : at least 200; seed
        of the draws.

    >>> from starkfield.io import parse_problem
    >>> p = parse_problem("ion Yb3+\\nbasis multiplet\\ngroup D2d\\n[parameters]\\nB20 400")
    >>> found = predict(p, ["chiT"], T=[10.0, 300.0], errors={"B20": 20.0})
    >>> q = found["chiT"].curves["solution 0"]
    >>> bool(np.all(q["upper"] > q["lower"]))
    True
    """
    known = f"known are {', '.join(QUANTITIES)}"
    if isinstance(quantities, str):
        quantities = [quantities]
    if not isinstance(quantities, Iterable):
        raise ValueError(f"the quantities are names, not {quantities!r}; {known}")
    quantities = list(quantities)
    if unknown := [q for q in quantities if not isinstance(q, str) or q not in QUANTITIES]:
        raise ValueError(f"unknown quantity {', '.join(map(repr, unknown))}; {known}")
    quantities = list(dict.fromkeys(quantities))
    if not quantities:
        raise ValueError(f"ask for at least one quantity of {', '.join(QUANTITIES)}")
    if window is not None:
        window = _numbers(window, "the window")
        if len(window) != 2 or not window[0] < window[1]:
            raise ValueError("the window must be two energies, low then high; got "
                             f"{', '.join(f'{v:g}' for v in window)}")
        window = (float(window[0]), float(window[1]))
    Q_values = _numbers(Q, "Q")
    if Q_values is None or len(Q_values) > 2 or np.any(Q_values < 0):
        raise ValueError("Q is one momentum transfer or a range (Qmin, Qmax), not negative")
    level = _number(level, "the level of the band", above=0.0)
    if level is None or not level < 1:
        raise ValueError(f"the level of the band is a fraction below 1, e.g. 0.95; got {level}")
    if not (isinstance(draws, int) and draws >= 20):
        raise ValueError(f"draws must be a whole number of at least 20, not {draws!r}")
    if not (isinstance(seed, int) and seed >= 0):
        raise ValueError(f"the seed must be 0, 1, 2 ..., not {seed!r}")
    if intensity is not None and not isinstance(intensity, Mapping):
        raise ValueError("the intensity parameters are names with values, e.g. {'A2_2': 1e-9}, "
                         f"not {intensity!r}")
    if plane is not None:
        if (isinstance(plane, str) or not isinstance(plane, Iterable)
                or len(plane := tuple(plane)) != 2):
            raise ValueError(f"a plane of rotation is given by two axes, e.g. z and x, not "
                             f"{plane!r}")
    index = _number(n, "the refractive index n", above=0.0)
    if index is None:
        raise ValueError("the refractive index n is one positive number, not None")
    if not (isinstance(local, str) and local in ("virtual", "empty", "none")):
        raise ValueError(f"the local field must be 'virtual', 'empty' or 'none', not {local!r}")
    given = _source(source, errors)
    temperatures = _numbers(T, "the temperatures T (K)", positive=True)
    notes = list(given.notes)
    needs_T = {*_BULK, "neutron", *_OPTICAL, "epr"}
    if temperatures is None and given.temperature is not None and needs_T & set(quantities):
        temperatures = _numbers(given.temperature, "the temperature of the problem file", True)
        notes.append(f"T = {given.temperature:g} K, the temperature of the problem file.")
    c = _Conditions(
        temperatures, _numbers(B, "the field values B (tesla)"),
        _number(field, "the fixed field (tesla)") or 0.0, _directions(direction), unit, window,
        _number(resolution, "the resolution", above=0.0),
        _number(gamma, "the Lorentzian width", least=0.0) or 0.0,
        _number(Ei, "the incident energy Ei", above=0.0),
        float(Q_values[0]) if len(Q_values) == 1 else tuple(sorted(map(float, Q_values))), upper,
        dict(intensity) if intensity else None, pol,
        _number(frequency, "the frequency (GHz)", above=0.0), plane,
        _numbers(angles, "the angles (degrees)"),
        _number(b_max, "the largest field of epr (tesla)", above=0.0), index, local)
    if unit is not None:
        unit_factor("cm^-1", unit)                      # refuses an unknown one
    _check(quantities, c)
    if c.B is not None and np.abs(c.B).max() > 100:
        notes.append(f"Fields are in tesla, and B reaches {np.abs(c.B).max():g} T: did you give "
                     "oersted or gauss (10000 = 1 T)?")

    h = given.hamiltonian
    models = [Model(h, s.params(s.x0), [], given.k) for s in given.solutions]
    parts = _parts(quantities, c, models, given.turns, notes)
    variants = []                                    # (name, number, solution, turn, model)
    for number, (s, model) in enumerate(zip(given.solutions, models)):
        variants.append((s.name, number, s, None, model))
        if given.turns is not None:
            continue
        turning = [p for p in parts if not p.powder]
        if not turning:
            continue
        seen = [np.concatenate([np.ravel(p.evaluate(model)) for p in turning])]
        for turn in _turns(h, s.params(s.x0), s.equivalents):
            other = Model(h, turn(s.params(s.x0)), [], given.k)
            y = np.concatenate([np.ravel(p.evaluate(other)) for p in turning])
            if not any(np.allclose(y, old, rtol=1e-6, atol=1e-7, equal_nan=True) for old in seen):
                variants.append((f"{s.name}, axes turned {len(seen)}", number, s, turn, other))
                seen.append(y)
        if len(seen) > 1:
            notes.append(f"{s.name}: the data cannot tell the axes apart: other parameters, the "
                         "same ones with the axes turned, give the same data but not the "
                         "same prediction along x, y, z. Each has its own curve ('axes turned').")
    _limit(len(variants) * sum(len(p.axis) * len(p.columns) for p in parts), "the tables")
    banded = [(s, turn) for _, _, s, turn, _ in variants if s.covariance is not None]
    if banded:                                  # one evaluation as the draws make them
        s, turn = banded[0]
        started = time.perf_counter()
        params = s.params(s.x0)
        other = Model(h, params if turn is None else turn(params), [], given.k)
        for part in parts:
            part.evaluate(other)
        draws_made = max(draws, math.ceil(20 / (1 - level))) + 2 * len(s.x0)
        _say_slow((time.perf_counter() - started) * draws_made * len(banded), "the bands",
                  "fewer angles, fields, temperatures or quantities, or fewer draws (--draws),")
    curves = {name: _curves(given, s, turn, model, parts, level, draws, [seed, number], notes)
              for name, number, s, turn, model in variants}
    tables = {p.name: Quantity(p.name, p.quantity, p.axis_name, p.axis_unit,
                               np.asarray(p.axis, float), p.columns, p.unit,
                               {name: found[i] for name, found in curves.items()})
              for i, p in enumerate(parts)}

    axes_open = h.group is not None and _open_turns(h.group) is not None
    site = (f"the point group {h.group.name} has no two-fold axis or mirror that fixes x"
            if axes_open else "no point group fixes the axes")
    ranged = [q for name, q in tables.items() if ", any direction" in name]
    if ranged:
        names = [name for name, *_ in variants]
        bare = [name for name in names if any(q.curves[name]["lower"] is None for q in ranged)]
        alone = ("by that angle alone: the errors of the parameters are not in them, so the true "
                 "value can lie outside.")
        if not bare:
            banded = ", each with its band."
        elif len(bare) == len(names):
            banded = f". They differ {alone}"
        else:
            banded = (f", each with its band, except for {', '.join(bare)}, which has none: there "
                      f"the smallest and the largest value differ {alone}")
        notes.append(f"Directions: {given.why}. A quantity marked 'any direction' is given as its "
                     f"smallest and its largest value over the unknown angle{banded}"
                     + (" For a direction off the plane the field turns on a cone."
                        if any(" on the cone " in name for name in tables) else ""))
    elif not given.state and axes_open and ({"levels", "lines", "epr"} & set(quantities)
                                            or c.directions):
        notes.append(f"x is that of the parameter set; {site}, and these parameters do not say "
                     "how their x lies to the crystal axes.")
    if h.group is None and (given.turns is not None or not given.state):
        notes.append("No point group is given, so nothing is known from the symmetry about how "
                     "the axes lie: give the point group.")
    drawn = [n for n, q in tables.items()
             if any(one["from_draws"].any() for one in q.curves.values())]
    if drawn:
        notes.append(f"{', '.join(drawn)}: in places the derivative and the draws disagree by "
                     "more than 20 % (levels that cross, a curved dependence, a parameter at its "
                     "bound); there the band is the quantiles of the draws, widened where needed to "
                     "contain the curve.")
    if any(one["lower"] is not None for q in tables.values() for one in q.curves.values()):
        notes.append("The band is the uncertainty of the parameters alone: not the noise of the "
                     "coming measurement, not the error of the model, not that of parameters "
                     "held fixed. It rests on the errors "
                     + ("stated or estimated for the data" if given.state else "given")
                     + ": if those are too small, so is the band.")
    if not given.state:                              # a problem file: why there is no band
        notes += [_WHY[s.why] for s in given.solutions if s.why]
    notes.append("Not in the model: exchange and dipolar fields between the ions, hyperfine "
                 "structure, phonons (vibronic shifts and sidebands), demagnetisation and "
                 "diamagnetic signals.")
    return Prediction(tables, [v[0] for v in variants], level, given.state,
                      list(dict.fromkeys(notes)), given.warnings)
