# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Units of columns and the steps of a recipe (public through :mod:`starkfield.recipe`).

A step is ``function(table, **options) -> table``. It changes a copy of the
:class:`~starkfield.readers.Table` it is given and appends a sentence to ``table.notes``. Two entries
of ``table.meta`` come from the recipe: ``"_errors"`` {column: column of its standard deviation}, so
that a step which changes a column changes its errors with it, and ``"_used"``, the columns that
the data set will take. Relative file names arrive as full paths.
"""
from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Callable, Mapping
from importlib import metadata
from pathlib import Path

import numpy as np

from ._question import Question, offer
from .constants import MU_0, MU_B_SI, N_A
from .field import unit_factor
from .io import background
from .optical import to_wavenumber
from .readers import Table, read
from .readers.neutron import HBAR2_2M

log = logging.getLogger(__name__)

#: emu/mol of one Bohr magneton per ion, = emu/mol per (mu_B per ion); 1 A m^2 = 1000 emu.
EMU_PER_MU_B = N_A * MU_B_SI * 1e3

_ALIASES = {
    "K": "K Kelvin kelvin", "T": "T Tesla tesla", "mT": "mT", "G": "G Gauss gauss",
    "Oe": "Oe Oersted oersted", "cm^-1": "cm^-1 cm-1 1/cm cm⁻¹ cm**-1", "meV": "meV",
    "THz": "THz", "GHz": "GHz", "nm": "nm", "nm_air": "nm_air",
    "emu": "emu", "emu/g": "emu/g", "A m^2/kg": "Am^2/kg Am2/kg", "A m^2": "Am^2 Am2",
    "emu/mol": "emu/mol cm^3/mol cm3/mol emu/(molOe) emu/mol/Oe emu/Oe/mol",
    "m^3/mol": "m^3/mol m3/mol", "mol/emu": "mol/emu Oemol/emu mol/cm^3",
    "mol/m^3": "mol/m^3 mol/m3", "emuK/mol": "emuK/mol cm^3K/mol cm3K/mol",
    "m^3K/mol": "m^3K/mol m3K/mol",
    "mu_B": "mu_B muB uB µB μB µ_B mu_B/ion muB/ion µB/ion μB/ion uB/ion",
    "J/(mol K)": "J/(molK) J/(Kmol) J/mol/K J/mole-K J/mol-K J/(mol*K) J/(mol·K) J/molK Jmol^-1K^-1 "
                 "J/(moleK)",
    "mJ/(mol K)": "mJ/(molK) mJ/(Kmol) mJ/mol/K mJ/mole-K mJ/mol-K mJ/(mol*K) mJ/(mol·K) mJ/molK",
    "J/K": "J/K", "mJ/K": "mJ/K", "uJ/K": "uJ/K µJ/K μJ/K",
    "1/angstrom": "1/angstrom 1/A A^-1 Å^-1 1/Å angstrom^-1 Angstrom^-1",
    "deg": "deg degree degrees °", "rad": "rad",
}
_CANONICAL = {alias: name for name, words in _ALIASES.items() for alias in words.split()}


def canonical(unit: str) -> str:
    """The one spelling of a unit: "Oersted" -> "Oe", "J/mole-K" -> "J/(mol K)". Case matters
    (mT is not MT). An unknown unit is returned as it is."""
    unit = str(unit).strip()
    return _CANONICAL.get(unit.replace(" ", ""), unit)


#: factors to tesla
TESLA = {"T": 1.0, "mT": 1e-3, "G": 1e-4, "Oe": 1e-4, "kOe": 0.1, "kG": 0.1}


# ---------------------------------------------------------------- registry

_STEPS: dict[str, Callable] = {}
_loaded = False


def step(name: str, *, replace: bool = False) -> Callable:
    """Decorator that registers ``function(table, **options) -> Table`` as the step ``name``."""
    def register(function):
        if name in _STEPS and not replace:
            raise ValueError(f"the step {name!r} exists; use replace=True to replace it")
        _STEPS[name] = function
        return function
    return register


def steps() -> Mapping[str, Callable]:
    """All known steps by name, those of installed packages included (entry-point group
    ``starkfield.steps``; each entry point names a module that registers steps when imported)."""
    global _loaded
    if not _loaded:
        _loaded = True
        for entry in metadata.entry_points(group="starkfield.steps"):
            try:
                entry.load()
            except Exception as error:      # a broken add-on must not take the others with it
                log.warning("the steps of %s could not be loaded: %s", entry.value, error)
    return dict(_STEPS)


# ---------------------------------------------------------------- helpers

def copy_table(table: Table) -> Table:
    return Table({n: c.copy() for n, c in table.columns.items()}, dict(table.units),
                 dict(table.meta), table.label, table.source, table.format,
                 {n: list(c) for n, c in table.text.items()}, list(table.notes),
                 dict(table.unread), table.sure, table.masks, dict(table.pixels))


def _values(table: Table, name: str) -> np.ndarray:
    if name not in table.columns:
        raise ValueError(f"no column {name!r}; there are: {', '.join(table.columns)}")
    return table.columns[name]


def unit_of(table: Table, name: str, *allowed: str) -> str:
    """The canonical unit of a column; with ``allowed``, it must be one of them."""
    _values(table, name)
    unit = canonical(table.units[name])
    if allowed and unit not in allowed:
        said = f"is in {unit!r}" if unit else "has no unit"
        text = (f"column {name!r} {said}; this step needs {' or '.join(allowed)}. State "
                "the unit of the column under 'units' in the recipe if the file does not "
                f"(units.{name}=UNIT with --set or in a [data] line)")
        if unit:
            raise ValueError(text)
        raise Question(text, offer(f"units.{name}",
                                   {u: f"column {name!r} is in {u}" for u in allowed}))
    return unit


def _same_unit(table: Table, name: str, unit: str | None) -> None:
    if unit is not None and unit_of(table, name) != canonical(unit):
        raise ValueError(f"column {name!r} is in {table.units[name]!r}, not {unit!r}: give the "
                         "numbers of this step in the unit of the column")


def _error_of(table: Table, name: str, given: str | None = None) -> str | None:
    """The column of the errors of ``name``; refused if it states another unit."""
    error = given or table.meta.get("_errors", {}).get(name)
    if error is not None:
        _values(table, error)
        mine, theirs = canonical(table.units[name]), canonical(table.units[error])
        if theirs and theirs != mine:
            raise ValueError(f"the errors in column {error!r} are in {theirs!r} and the data in "
                             f"column {name!r} in {mine or 'no unit'!r}: errors must be in the "
                             "unit of the data")
    return error


def _tell(table: Table, text: str) -> None:
    """A note that belongs in the summary of a fit too, not only in the history."""
    table.notes.append(text)
    table.meta["_tell"] = [*table.meta.get("_tell", []), text]


def _usable(table: Table, errors, what: str) -> None:
    """Leave out the points with an error below 0, which marks a point as no measurement. An error
    of exactly 0 does not: a detector pixel without counts is written as 0 +- 0, and a plain mean
    needs no weight."""
    keep = np.ones(len(table), bool)
    for name in errors:
        keep &= ~(table.columns[name] < 0)
    if not keep.all():
        if not keep.any():
            raise ValueError(f"{what}: every point has an error below 0")
        keep_rows(table, keep)
        _tell(table, f"{what}: {int((~keep).sum())} points with an error below 0 left out")


def _average(table: Table, keys: list[np.ndarray], what: str) -> None:
    """:func:`_combine`, telling what an error of 0 means for the result."""
    pairs = [(v, e) for v, e in table.meta.get("_errors", {}).items()
             if v in table.columns and e in table.columns]
    for name, error in pairs:
        if n := int(((table.columns[error] == 0) & (table.columns[name] != 0)).sum()):
            _tell(table, f"{what}: {n} points have an error of 0 but a value of {name!r} other "
                         "than 0; they count in the means, so the errors of those means may be "
                         "too small")
    _combine(table, keys)
    for name, error in pairs:
        if n := int(((table.columns[error] == 0) & (table.columns[name] == 0)).sum()):
            _tell(table, f"{what}: {n} of {len(table)} means of {name!r} are 0 +- 0 (nothing was "
                         "counted there). A weighted fit cannot use them, and leaving them out "
                         "puts the data too high where counts are few: use wider bins (a wider "
                         "range of Q for a cut)")


# ---------------------------------------------------------------- what a point 0 +- 0 is

_ENERGIES = ("meV", "cm^-1", "GHz", "THz")
#: how a word ends that says errors
_ERRORS = "(err|errs|error|errors|errorbars?|std|stderr|stdd?ev|deviation|esd|sigma|uncertainty)$"
#: units and names of what is set, not measured with an error
_AXIS_UNITS = {*_ENERGIES, "K", "1/angstrom", "T", "mT", "G", "Oe", "kOe", "deg", "nm", "s"}
_AXIS_NAMES = {"e", "en", "energy", "deltae", "hw", "q", "x", "t", "temp", "temperature", "angle",
               "theta", "twotheta", "wavelength", "wavenumber", "frequency", "time", "spectrum"}
#: the answers of ``zeros``
ZEROS = ("counted", "missing", "detectors")


def _q_and_e(table: Table, x: str) -> tuple[str | None, str | None]:
    """The columns of |Q| and of the energy: those that the recipe names so, else those that are
    called so. A component as Qx is not taken: it can be smaller than |Q|."""
    named = table.meta.get("_axes", {})

    def axis(role, units, *names):
        found = [n for n in table.columns if canonical(table.units[n]) in units]
        if role in named:
            return named[role] if named[role] in found else None
        found = [n for n in found if n in names]
        return found[0] if len(found) == 1 else None
    return (axis("Q", ("1/angstrom",), "Q", "|Q|", "modQ"),
            axis("E", _ENERGIES, "E", "Energy", "energy", "DeltaE", x))


def _no_q(table: Table) -> str:
    """Why :func:`_q_and_e` finds no column of |Q|."""
    named = table.meta.get("_axes", {}).get("Q")
    for name in [named] if named else ["Q", "|Q|", "modQ"]:
        if name in table.columns and (unit := canonical(table.units[name])) != "1/angstrom":
            said = f"is in {unit!r}, not 1/angstrom" if unit else "states no unit"
            return (f"The column {name!r} of |Q| {said} (1/angstrom is needed: write it in the "
                    f'header of the file, or "units": {{"{name}": "1/angstrom"}} in the recipe)')
    return "No column is known as |Q| (call it Q, or name it as _Q in the recipe)"


def _outside(table: Table, x: str) -> np.ndarray:
    """The rows whose (|Q|, E) no scattering reaches, where Ei or Ef (meV) is known."""
    q, e = _q_and_e(table, x)
    for key, sign in (("Ei", -1), ("Ef", 1)):
        fixed = table.meta.get(key, table.meta.get(f"_{key}"))
        if q and e and isinstance(fixed, (int, float)) and fixed > 0:
            energy = table.columns[e] * unit_factor(canonical(table.units[e]), "meV")
            other = fixed + sign * energy
            a, b = np.sqrt(fixed / HBAR2_2M), np.sqrt(np.clip(other, 0, None) / HBAR2_2M)
            momentum = table.columns[q]
            return (other <= 0) | (momentum < np.abs(a - b) - 1e-6) | (momentum > a + b + 1e-6)
    return np.zeros(len(table), bool)


def _zeros(table: Table, pairs, x: str, answer: str | None, what: str, option: str = "zeros",
           tell: Table | None = None) -> Question | None:
    """Apply ``answer`` to the points 0 +- 0 in the columns ``pairs`` [(values, errors)], or
    return the question where there are some and no answer: what the writer of a file meant by
    them cannot be read from the numbers. The answer is kept for the columns it was about.
    tell : the table that gets the note."""
    tell = table if tell is None else tell
    if answer is not None and answer not in ZEROS:
        raise ValueError(f"{what}: {option} is one of {', '.join(ZEROS)}, not {answer!r}")
    done = table.meta.get("_zeros", {})
    pairs = [(v, e) for v, e in pairs if v not in done]

    def empty(chosen=None):
        out = np.zeros(len(table), bool)
        for value, error in chosen or pairs:
            out |= (table.columns[value] == 0) & (table.columns[error] == 0)
        return out
    if (outside := empty() & _outside(table, x)).any():
        keep_rows(table, ~outside)
        _tell(tell, f"{what}: {int(outside.sum())} points 0 +- 0 lie where no scattering with "
                    "this incident (or final) energy reaches: not measured, left out")
    zero = empty()
    if not zero.any():
        return None
    named = list(dict.fromkeys(v for v, e in pairs if empty([(v, e)]).any()))
    count, names = int(zero.sum()), " and ".join(map(repr, named))
    detector, dead = table.pixels.get("detector"), table.pixels.get("dead")
    if answer is None:
        where = ""
        if detector is not None:
            where = (f", in {len(np.unique(detector[zero]))} of {len(np.unique(detector))} "
                     f"detectors, {len(np.unique(detector[zero & dead]))} of which are 0 +- 0 at "
                     "every energy")
        third = "" if dead is None else (
            f"\n  {option}=detectors: detectors that are 0 +- 0 at every energy not measured, the "
            "other zeros counted; if wrong, either")
        if any(k in table.meta for k in ("Ei", "Ef", "_Ei", "_Ef")) and _q_and_e(table, x)[0] is None:
            where += f". {_no_q(table)}, so points that no scattering reaches are not left out "\
                     "by themselves"
        low, high = "weak regions come out too low", "too high"
        if option != "zeros":                        # what is subtracted acts the other way
            low, high = "the result comes out too high", "too low"
        answers = {"counted": f"measured, nothing counted; if wrong, {low}",
                   "missing": f"not measured; if wrong, {high}"}
        if dead is not None:
            answers["detectors"] = ("detectors that are 0 +- 0 at every energy not measured, the "
                                    "other zeros counted")
        return Question(f"{what}: {count} of {len(table)} points of {names} are 0 +- 0{where}."
                        f"{' ' + table.masks if table.masks else ''}\n"
                        "Say what they are:\n"
                        f"  {option}=counted: measured, nothing counted; if wrong, {low}\n"
                        f"  {option}=missing: not measured; if wrong, {high}{third}\n"
                        "If both kinds are in the file, write nan for the points not measured and "
                        "say "
                        f"{option}=counted.\n"
                        "Where to give it:\n"
                        f"  in Python: {option}= to the step\n"
                        f"  on the command line: --set {option}=... to 'starkfield data --recipe'\n"
                        f"    (--set SET.{option}=... to 'starkfield fit', SET the data set)\n"
                        f"  on the data line of a text project: {option}=...\n"
                        f"  in a recipe: \"{option}\": \"...\" under \"options\" (in a .json "
                        "project, of the "
                        "recipe inside \"data\")", offer(option, answers))
    if answer == "counted":
        _tell(tell, f"{what}: {count} points of {names} that are 0 +- 0 count as measured "
                    "zeros, as stated")
    elif answer == "missing":
        keep_rows(table, ~zero)
        _tell(tell, f"{what}: {count} points of {names} that are 0 +- 0 are left out as not "
                    "measured, as stated")
    else:
        if dead is None:
            raise ValueError(f"{what}: {option}=detectors, but the reader of this table does not "
                             "say which rows belong to one detector: say "
                             f"{option}=counted or {option}=missing")
        gone = zero & dead
        _tell(tell, f"{what}: {int(gone.sum())} points of {len(np.unique(detector[gone]))} "
                    f"detectors that are 0 +- 0 at every energy are left out; "
                    f"{count - int(gone.sum())} other points 0 +- 0 count as measured zeros")
        keep_rows(table, ~gone)
    if not len(table):
        raise ValueError(f"{what}: no point is left after those that were not measured")
    table.meta["_zeros"] = done | dict.fromkeys(named, answer)
    return None


def _errors_beside(table: Table, y: str) -> list[tuple[str, str]]:
    """[(y, errors)] for errors that nobody named: every column whose name says that it holds
    errors, if it is 0 at a point where ``y`` is 0. Several are taken together: which one belongs
    to ``y`` is not always told. Nothing for an axis (energy, field, temperature), and a column
    of zeros alone holds no errors (the "Error" of a magnetometer is a code). One whose name says
    whose they are ("dI" of "I") and that held other numbers before rows were cut still does: a
    window may hold nothing but points 0 +- 0."""
    from .recipe import _FIELD_NAMES
    if y not in table.columns or canonical(table.units[y]) in _AXIS_UNITS or "".join(
            re.findall("[a-z]+", y.lower())) in _AXIS_NAMES | _FIELD_NAMES or _holds_errors(table, y):
        return []
    zero = table.columns[y] == 0
    return [(y, n) for n in table.columns if _holds_errors(table, n)
            and (table.columns[n][zero] == 0).any()
            and (np.nan_to_num(table.columns[n]).any()
                 or n in table.meta.get("_nonzero", ()) and _named_after(n, y))]


def _words(name: str) -> set:
    return set(re.findall("[a-z]+", name.lower()))


def _rest(error: str) -> set:
    """The words of a name of errors that do not say "errors"."""
    return {w for w in _words(error) if not re.search(_ERRORS, w)} - {"dev", "bar", "standard"}


def _named_after(error: str, y: str) -> bool:
    """Whether the name of the errors is made from that of ``y``: "dI", "I_err", "E" beside Y."""
    return (error in (f"d{y}", f"d{y[:1]}") or (error, y) == ("E", "Y")
            or bool(_rest(error)) and _rest(error) <= _words(y))


def _holds_errors(table: Table, name: str) -> bool:
    """Whether the name says errors; "X, Y, E" is the header of Mantid's text files."""
    return (any(re.search(_ERRORS, w) for w in re.findall("[a-z]+", name.lower()))
            or name[:1] == "d" and any(name[1:] in (n, n[0]) for n in table.columns if n)
            or name == "E" and {"X", "Y"} <= set(table.columns))


def _belongs(error: str, y: str) -> bool:
    """Whether the name of the errors fits that of ``y``: "err", "err_a" to "I_a", "dI" to "I"."""
    return (_rest(error) <= _words(y) | {y[0].lower()} or error == f"d{y}"
            or error in (f"d{y[0]}", "E"))


def _pairs(table: Table, x: str) -> list[tuple[str, str]]:
    """[(values, errors)]: the columns that a recipe names, else those that their names tell."""
    named = [(v, e) for v, e in table.meta.get("_errors", {}).items()
             if v in table.columns and e in table.columns]
    if named:
        return named
    if fitted := table.meta.get("_fitted"):
        return _errors_beside(table, fitted)
    return [(v, e) for y in table.columns if y != x
            for v, e in _errors_beside(table, y) if _belongs(e, v)]


def _before_adding(table: Table, column: str, added, zeros: str | None, what: str) -> None:
    """Ask about 0 +- 0 before numbers are added to the column: afterwards nobody can see them.
    Where 0 is added (chi0 H at H = 0) nothing is hidden."""
    pairs = [(v, e) for v, e in _pairs(table, "") if v == column]
    hidden = (table.columns[column] == 0) & (np.asarray(added) != 0)
    if any((hidden & (table.columns[e] == 0)).any() for _, e in pairs) and (
            question := _zeros(table, pairs, "", zeros, what)):
        raise question


def _times(table: Table, name: str, factor, error: str | None = None) -> None:
    """Multiply a column, and its errors by the size of the factor."""
    error = _error_of(table, name, error)
    table.columns[name] = _values(table, name) * factor
    if error:
        table.columns[error] = table.columns[error] * np.abs(factor)
        table.units[error] = table.units[name]


def _relabel(table: Table, name: str, unit: str, error: str | None = None) -> None:
    error = _error_of(table, name, error)                   # before the units change
    table.units[name] = unit
    if error:
        table.units[error] = unit


def keep_rows(table: Table, keep: np.ndarray) -> None:
    """Keep the rows of a mask (or in the order of an index array)."""
    index = np.arange(len(table))[keep]
    table.meta["_nonzero"] = set(table.meta.get("_nonzero", ())) | {      # before rows go
        n for n, c in table.columns.items() if np.nan_to_num(c).any()}
    table.columns = {n: c[index] for n, c in table.columns.items()}
    table.text = {n: [c[i] for i in index] for n, c in table.text.items()}
    table.pixels = {n: c[index] for n, c in table.pixels.items()}


def _inside(values: np.ndarray, ranges) -> np.ndarray:
    out = np.zeros(len(values), bool)
    for pair in ranges:
        if len(pair) != 2 or not pair[0] <= pair[1]:
            raise ValueError(f"a range is [low, high] with low <= high, not {pair}")
        out |= (values >= pair[0]) & (values <= pair[1])
    return out


def _clusters(values: np.ndarray, tolerance: float) -> np.ndarray:
    """Group number of each value: a new group where a value exceeds the first one of its group
    by more than ``tolerance``."""
    if not np.isfinite(values).all():
        raise ValueError("missing values cannot be grouped: use the step drop_missing first")
    order = np.argsort(values, kind="stable")
    out = np.empty(len(values), int)
    group, first = -1, -np.inf
    for i in order:
        if not values[i] - first <= tolerance:
            group, first = group + 1, values[i]
        out[i] = group
    return out


def _combine(table: Table, keys: list[np.ndarray]) -> None:
    """One row for each distinct combination of ``keys``: the mean of every column; errors are
    taken as independent, sqrt(sum sigma^2)/n."""
    _, which = np.unique(np.array(keys), axis=1, return_inverse=True)
    which = np.ravel(which)
    count = np.bincount(which)
    errors = set(table.meta.get("_errors", {}).values())
    for name, values in table.columns.items():
        if name in errors:
            table.columns[name] = np.sqrt(np.bincount(which, values**2)) / count
        else:
            table.columns[name] = np.bincount(which, values) / count
    table.pixels = {}
    if table.text:
        table.notes.append(f"columns of words are dropped: {', '.join(table.text)}")
        table.text = {}


def _by(table: Table, by) -> list[np.ndarray]:
    """Group numbers of the columns {name: tolerance} that must not be mixed."""
    return [_clusters(_values(table, name), tolerance) for name, tolerance in (by or {}).items()]


# ---------------------------------------------------------------- selection and simple changes

@step("crop")
def crop(table: Table, column: str, low: float | None = None, high: float | None = None,
         unit: str | None = None) -> Table:
    """Keep the rows with low <= column <= high (in the unit of the column)."""
    out = copy_table(table)
    _same_unit(out, column, unit)
    values = _values(out, column)
    keep = np.ones(len(out), bool)
    if low is not None:
        keep &= values >= low
    if high is not None:
        keep &= values <= high
    if not keep.any():
        raise ValueError(f"crop: no row with {column!r} between {low} and {high}; it runs from "
                         f"{np.nanmin(values):g} to {np.nanmax(values):g}")
    keep_rows(out, keep)
    out.notes.append(f"crop: {int((~keep).sum())} rows outside [{low}, {high}] of {column!r} "
                     "left out")
    return out



@step("mask")
def mask(table: Table, column: str | None = None, ranges=(), rows=(),
         unit: str | None = None) -> Table:
    """Leave out the ranges [[low, high], ...] of a column, and single rows (numbers from 0, as
    they are at this step)."""
    out = copy_table(table)
    gone = np.zeros(len(out), bool)
    if ranges:
        if column is None:
            raise ValueError("mask: ranges need column=")
        _same_unit(out, column, unit)
        gone |= _inside(_values(out, column), ranges)
    for row in rows:
        if not (isinstance(row, int) and 0 <= row < len(out)):
            raise ValueError(f"mask: there is no row {row!r}; rows are 0 to {len(out) - 1}")
        gone[row] = True
    if gone.all():
        raise ValueError("mask: every row is masked")
    keep_rows(out, ~gone)
    out.notes.append(f"mask: {int(gone.sum())} rows left out ({column or 'rows'} "
                     f"{list(map(list, ranges)) or list(rows)})")
    return out


#: the columns of a moment of MultiVu without the AC option
_DC_MOMENTS = ("Moment", "DC Moment Fixed Ctr", "DC Moment Free Ctr", "Long Moment")


def _nothing_left(table: Table, names) -> str:
    """Why no row has all the values: the columns that are empty throughout, if there are any."""
    def filled(name):
        return name in table.columns and np.isfinite(table.columns[name]).any()

    empty = [n for n in names if n in table.columns and not filled(n)]
    if not empty:
        return f"every row misses a value of {', '.join(names)}"
    said = (f"the column{'s' if empty[1:] else ''} {', '.join(map(repr, empty))} "
            f"{'are' if empty[1:] else 'is'} empty in every row")
    ac = any(filled(n) and (n.startswith("AC ") or n.lower() in ("m'", 'm"', "m''"))
             for n in table.columns)
    if (table.format == "quantum-design" and ac and set(empty) & set(_DC_MOMENTS)
            and not any(map(filled, _DC_MOMENTS))):
        said += ("; the file has a moment only in its AC columns: it holds AC susceptibility, "
                 "which is not read")
    return said


@step("drop_missing")
def drop_missing(table: Table, columns=None) -> Table:
    """Leave out the rows with a missing value in ``columns`` (default: those that the data set
    takes, else all)."""
    out = copy_table(table)
    names = columns or out.meta.get("_used") or list(out.columns)
    keep = np.ones(len(out), bool)
    for name in names:
        if name in out.columns:
            keep &= np.isfinite(out.columns[name])
        elif name not in out.text:
            _values(out, name)
    if not keep.any():
        raise ValueError(f"drop_missing: {_nothing_left(out, names)}")
    keep_rows(out, keep)
    out.notes.append(f"drop_missing: {int((~keep).sum())} rows with missing values left out")
    return out


@step("scale")
def scale(table: Table, column: str, factor: float, unit: str | None = None,
          error: str | None = None) -> Table:
    """column (and its error) times ``factor``; ``unit``: the unit of the result, if it changes."""
    out = copy_table(table)
    if not (np.isfinite(factor) and factor != 0):
        raise ValueError("scale: factor must be a finite number other than 0")
    _times(out, column, factor, error)
    if unit is not None:
        _relabel(out, column, unit, error)
    out.notes.append(f"scale: {column!r} multiplied by {factor:g}"
                     + (f", now in {unit}" if unit is not None else ", unit label unchanged"))
    return out


@step("shift")
def shift(table: Table, column: str, offset: float, unit: str | None = None,
          zeros: str | None = None) -> Table:
    """Add ``offset`` to a column (in its unit), e.g. a calibration of the energy axis.
    zeros : as for ``rebin``, if the column has errors."""
    out = copy_table(table)
    _same_unit(out, column, unit)
    if not np.isfinite(offset):
        raise ValueError("shift: offset must be finite")
    _values(out, column)
    _before_adding(out, column, offset, zeros, "shift")
    out.columns[column] = _values(out, column) + offset
    out.notes.append(f"shift: {offset:g} {out.units[column]} added to {column!r}; its "
                     "uncertainty is not propagated")
    return out


@step("rebin")
def rebin(table: Table, x: str, width: float, start: float | None = None, by=None,
          zeros: str | None = None) -> Table:
    """Means over bins of ``width`` along ``x`` (first edge ``start``, default the smallest x).

    zeros : what points 0 +- 0 are: "counted" (measured, nothing counted), "missing" (not
    measured) or "detectors" (whole detectors missing, other zeros counted); None: refused with the
    question if there are such points.
    by : {column: tolerance} of columns whose values must not be mixed, e.g. temperature. Errors
    are propagated as independent; the model is later evaluated at the mean x of a bin, so keep
    bins small against the widths of the features.
    """
    out = copy_table(table)
    _usable(out, out.meta.get("_errors", {}).values(), "rebin")
    _values(out, x)
    if question := _zeros(out, _pairs(out, x), x, zeros, "rebin"):
        raise question
    values = _values(out, x)
    if not (np.isfinite(width) and width > 0):
        raise ValueError("rebin: width must be positive")
    if not np.isfinite(values).all():
        raise ValueError("rebin: missing values; use the step drop_missing first")
    start = values.min() if start is None else start
    keys = _by(out, by)
    n = len(out)
    _average(out, [*keys, np.floor((values - start) / width + 1e-6)], "rebin")
    out.notes.append(f"rebin: {n} rows averaged into {len(out)} bins of {width:g} "
                     f"{out.units[x]} along {x!r}; the model is taken at the mean of each bin")
    if not out.meta.get("_errors"):
        out.notes.append("rebin: no column of errors; the scatter inside a bin is not used")
    return out


@step("average_repeats")
def average_repeats(table: Table, x: str, tolerance: float, by=None,
                    zeros: str | None = None) -> Table:
    """Average rows whose ``x`` agree within ``tolerance`` (and whose ``by`` columns
    {name: tolerance} agree): repeated measurements. Errors are taken as independent.
    zeros : as for ``rebin``."""
    out = copy_table(table)
    _usable(out, out.meta.get("_errors", {}).values(), "average_repeats")
    _values(out, x)
    if question := _zeros(out, _pairs(out, x), x, zeros, "average_repeats"):
        raise question
    if not tolerance >= 0:
        raise ValueError("average_repeats: tolerance must not be negative")
    n = len(out)
    _average(out, [*_by(out, by), _clusters(_values(out, x), tolerance)],
             "average_repeats")
    out.notes.append(f"average_repeats: {n} rows averaged into {len(out)} (same {x!r} within "
                     f"{tolerance:g}); errors taken as independent, common errors of repeats are "
                     "not reduced by averaging")
    return out


# ---------------------------------------------------------------- backgrounds

def file_hash(path: str | Path) -> str:
    """sha256 of a file, as hexadecimal."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@step("subtract")
def subtract(table: Table, file: str, x: str, y: str, columns: Mapping[str, str],
             units: Mapping[str, str] | None = None, format: str | None = None,
             reader: Mapping | None = None, part=None, factor: float | None = None,
             time: float | None = None, background_time: float | None = None,
             mass: float | None = None, background_mass: float | None = None,
             error: str | None = None, zeros: str | None = None,
             background_zeros: str | None = None) -> Table:
    """Subtract a measured background, interpolated linearly onto the x of the data.

    x, y : columns of the data. columns : {"x": ..., "y": ..., "sigma": optional} of the
    background file. The background is multiplied by ``factor``, or by time/background_time, or by
    mass/background_mass (default 1). Points of either with an error below 0 are left out.
    zeros, background_zeros : what points 0 +- 0 of the data and of the background are, as for
    ``rebin``. A missing point of the data is left out, a missing point of
    the background is not used. Errors add in quadrature; that the same background points
    enter neighbouring data points (correlated errors) is ignored.
    """
    out = copy_table(table)
    path = Path(file)
    if not path.is_file():
        raise ValueError(f"subtract: there is no background file {path.name!r} at {path.parent}")
    other = copy_table(read(path, format, part, **(reader or {})))
    for name, unit in (units or {}).items():
        _values(other, name)
        other.units[name] = unit
    if missing := {"x", "y"} - set(columns):
        raise ValueError(f"subtract: columns needs {', '.join(sorted(missing))} of the background")
    bx, by = _values(other, columns["x"]), _values(other, columns["y"])
    for mine, theirs in ((x, columns["x"]), (y, columns["y"])):
        a, b = unit_of(out, mine), canonical(other.units[theirs])
        if a != b:
            raise ValueError(f"subtract: {mine!r} is in {a or 'no unit'!r} and the background "
                             f"{theirs!r} in {b or 'no unit'!r}; state or convert the units")
    mine = _error_of(out, y, error)
    theirs = None
    if "sigma" in columns:
        theirs = _values(other, columns["sigma"])
        _error_of(other, columns["y"], columns["sigma"])     # in the unit of the background
    if mine:
        _usable(out, [mine], "subtract")
    given = [factor is not None, time is not None or background_time is not None,
             mass is not None or background_mass is not None]
    if sum(given) > 1:
        raise ValueError("subtract: give one of factor, time and background_time, or mass and "
                         "background_mass")
    f = 1.0 if factor is None else factor
    for ours, background_ in ((time, background_time), (mass, background_mass)):
        if ours is not None or background_ is not None:
            if not (ours and background_ and ours > 0 and background_ > 0):
                raise ValueError("subtract: both values (of the data and of the background) are "
                                 "needed, and positive")
            f = ours / background_
    if theirs is not None:
        if (gone := theirs < 0).any():
            keep_rows(other, ~gone)
            _tell(out, f"subtract: {int(gone.sum())} background points with an error below 0 "
                       "left out")
    questions = [_zeros(out, [(y, mine)] if mine else _errors_beside(out, y), x, zeros, "subtract"),
                 _zeros(other, [(columns["y"], columns["sigma"])] if "sigma" in columns
                        else _errors_beside(other, columns["y"]), columns["x"], background_zeros,
                        f"subtract, background {path.name}", "background_zeros", tell=out)]
    if any(questions):
        asked = [q for q in questions if q]
        raise Question("\n".join(map(str, asked)), [o for q in asked for o in q.options])
    bx, by = other.columns[columns["x"]], other.columns[columns["y"]]
    if theirs is not None:
        theirs = other.columns[columns["sigma"]]
    order = np.argsort(bx, kind="stable")
    bx, by = bx[order], by[order]
    if not (np.isfinite(bx).all() and np.isfinite(by).all() and len(bx) > 1
            and np.all(np.diff(bx) > 0)):
        raise ValueError("subtract: the background needs at least two points, each x once, and "
                         "no missing values")
    values = _values(out, x)
    if values.min() < bx[0] or values.max() > bx[-1]:
        raise ValueError(f"subtract: the data run from {values.min():g} to {values.max():g} but "
                         f"the background only from {bx[0]:g} to {bx[-1]:g}; crop the data")
    out.columns[y] = _values(out, y) - f * np.interp(values, bx, by)
    note = f"subtract: {path.name} times {f:g} taken from {y!r}"
    if theirs is not None:
        if mine:
            sigma = theirs[order]
            i = np.clip(np.searchsorted(bx, values, side="right") - 1, 0, len(bx) - 2)
            t = (values - bx[i]) / (bx[i + 1] - bx[i])
            spread = (1 - t) ** 2 * sigma[i] ** 2 + t**2 * sigma[i + 1] ** 2
            out.columns[mine] = np.sqrt(out.columns[mine] ** 2 + f**2 * spread)
            note += "; errors added, correlations between points through the background ignored"
        else:
            note += "; the data have no errors, so those of the background are not used"
    else:
        note += "; the uncertainty of the background is ignored"
    out.notes.append(note)
    return out


@step("baseline")
def baseline(table: Table, x: str, y: str, degree: int | None = None, ranges=None, points=None,
             kind: str = "linear", zeros: str | None = None) -> Table:
    """Subtract a baseline: a polynomial of ``degree`` fitted to the ``ranges`` [[low, high], ...]
    of x that hold no signal, or a curve through hand-picked ``points`` [[x, y], ...] (``kind``
    "linear" or "spline", :func:`starkfield.io.background`). zeros : as for ``rebin``; a point
    that was not measured does not enter the polynomial and is left out.

    The uncertainty of the baseline is not propagated. For a constant or linear background of a
    spectrum, the option ``background`` of the data set is better: it is fitted with the model and
    enters the error bars.
    """
    out = copy_table(table)
    if weighted := _error_of(out, y):
        _usable(out, [weighted], "baseline")
    if question := _zeros(out, [(y, weighted)] if weighted else _errors_beside(out, y), x, zeros,
                          "baseline"):
        raise question
    values, signal = _values(out, x), _values(out, y)
    if (points is None) == (degree is None):
        raise ValueError("baseline: give either degree and ranges, or points")
    if points is not None:
        line = background(values, points, kind)
        how = f"through {len(points)} picked points ({kind})"
    else:
        if not ranges:
            raise ValueError("baseline: give ranges=[[low, high], ...] without signal; a "
                             "polynomial through all points would remove the signal")
        used = _inside(values, ranges) & np.isfinite(signal)
        if not (isinstance(degree, int) and 0 <= degree <= 6) or used.sum() <= degree:
            raise ValueError(f"baseline: degree must be 0 to 6, with more points than that in the "
                             f"ranges ({int(used.sum())} there)")
        error = _error_of(out, y)
        weight = None
        if error:
            if n := int((out.columns[error][used] == 0).sum()):
                _tell(out, f"baseline: {n} points in the ranges have an error of 0, which gives "
                           "no weight: the polynomial is fitted to all points without weights")
            else:
                weight = 1 / out.columns[error][used]
        line = np.polynomial.Polynomial.fit(values[used], signal[used], degree, w=weight)(values)
        how = f"polynomial of degree {degree} fitted in {list(map(list, ranges))}"
    out.columns[y] = signal - line
    out.notes.append(f"baseline: {how} subtracted from {y!r}; its uncertainty is ignored "
                     "(it shifts neighbouring points together)")
    return out


# ---------------------------------------------------------------- physics of units

@step("air_to_vacuum")
def air_to_vacuum(table: Table, column: str, medium: str) -> Table:
    """Wavelengths in nm to vacuum wavelengths. ``medium``: "air" (standard air, converted with
    :func:`starkfield.optical.to_wavenumber`) or "vacuum" (unchanged); files rarely say which."""
    if medium not in ("air", "vacuum"):
        raise ValueError("air_to_vacuum: medium must be 'air' or 'vacuum', as the instrument "
                         "reports its wavelengths")
    out = copy_table(table)
    if unit_of(out, column, "nm", "nm_air") == "nm_air" and medium == "vacuum":
        raise ValueError(f"air_to_vacuum: column {column!r} is stated to be in nm_air, wavelengths "
                         "in air, and medium says 'vacuum': one of the two is wrong")
    if medium == "air":
        out.columns[column] = 1e7 / to_wavenumber(out.columns[column], "nm_air")
        out.notes.append(f"air_to_vacuum: {column!r} from standard air to vacuum wavelengths")
    else:
        out.notes.append(f"air_to_vacuum: {column!r} is stated to be in vacuum already")
    out.units[column] = "nm"
    return out


def _positive(value, what: str) -> float:
    if value is None or not (np.isfinite(value) and value > 0):
        raise ValueError(f"{what} is needed and must be positive")
    return float(value)


_GRAMS = {"g": 1.0, "mg": 1e-3}
_HEAT = {"J/K": 1.0, "mJ/K": 1e-3, "uJ/K": 1e-6}


@step("molar")
def molar(table: Table, column: str, ions: float, mass: float | None = None,
          mass_unit: str | None = None, molar_mass: float | None = None, to: str | None = None,
          error: str | None = None) -> Table:
    """A measured moment or heat capacity of a sample to a value per mole of the magnetic ion.

    ions : magnetic ions per formula unit. molar_mass : g per mole of formula units. mass : of
    the sample, in ``mass_unit`` "mg" or "g" (never assumed). From emu (needs mass and molar_mass),
    emu/g or A m^2/kg (molar_mass), or A m^2 (mass and molar_mass), to "emu/mol" or, with
    ``to="mu_B"``, to Bohr magnetons per ion; from
    J/K, mJ/K, uJ/K (mass, molar_mass) or J/(mol K), mJ/(mol K) per formula unit to J/(mol K).
    """
    out = copy_table(table)
    ions = _positive(ions, "molar: ions (magnetic ions per formula unit)")
    unit = unit_of(out, column, "emu", "emu/g", "A m^2", "A m^2/kg", "emu/mol", "J/K", "mJ/K",
                   "uJ/K", "J/(mol K)", "mJ/(mol K)")

    def per_gram():
        if missing := [n for n, v in (("mass", mass), ("molar_mass", molar_mass)) if v is None]:
            raise ValueError(f"molar: column {column!r} is in {unit}, the value of the whole "
                             f"sample, so {' and '.join(missing)} is needed: give "
                             f"{' '.join(f'{n}=...' for n in missing)} (mass in "
                             f"{mass_unit or 'mg or g'}, molar_mass in g/mol)")
        if mass_unit not in _GRAMS:
            raise ValueError("molar: give mass_unit, 'mg' or 'g'")
        return (_positive(molar_mass, "molar: molar_mass (g/mol)")
                / (_positive(mass, "molar: the sample mass") * _GRAMS[mass_unit]))

    if unit in ("emu", "A m^2"):                                 # 1 A m^2 = 1000 emu
        factor, result = (1000.0 if unit == "A m^2" else 1.0) * per_gram() / ions, "emu/mol"
    elif unit in ("emu/g", "A m^2/kg"):                          # the same number
        factor, result = _positive(molar_mass, "molar: molar_mass (g/mol)") / ions, "emu/mol"
    elif unit in _HEAT:
        factor, result = _HEAT[unit] * per_gram() / ions, "J/(mol K)"
    else:
        factor = 1 / ions
        result = unit
        if unit == "mJ/(mol K)":
            factor, result = factor * 1e-3, "J/(mol K)"
    if to is not None and canonical(to) != result:
        if not (result == "emu/mol" and canonical(to) == "mu_B"):
            raise ValueError(f"molar: cannot make {to!r} from {unit!r}")
        factor, result = factor / EMU_PER_MU_B, "mu_B"
    _times(out, column, factor, error)
    _relabel(out, column, result, error)
    sample = f"sample of {mass:g} {mass_unit}, " if unit in ("emu", "A m^2", *_HEAT) else ""
    weight = f"molar mass {molar_mass:g} g/mol, " if molar_mass else ""
    out.notes.append(f"molar: {column!r} from {unit} to {result} per mole of ion ({sample}{weight}"
                     f"{ions:g} ion(s) per formula unit)")
    return out


def _field_gauss(table: Table, field, field_unit: str | None, of: str) -> np.ndarray:
    """The field in gauss (oersted in vacuum) from a column or a number. of: the step."""
    if isinstance(field, str):
        unit = unit_of(table, field, *TESLA)
        values = table.columns[field]
    else:
        unit = canonical(field_unit or "")
        if unit not in TESLA:
            text = (f"give the unit of the field: T, mT, G, Oe, kOe or kG (field_unit; "
                    f"{of}.field_unit=UNIT with --set or in a [data] line)")
            if field_unit:
                raise ValueError(text)
            raise Question(text, offer(f"{of}.field_unit",
                                       {u: f"the field is in {u}" for u in TESLA}))
        values = np.full(len(table), float(field))
    return values * TESLA[unit] * 1e4


@step("susceptibility")
def susceptibility(table: Table, column: str, field, field_unit: str | None = None,
                   error: str | None = None) -> Table:
    """M per mole of ion (emu/mol or mu_B) divided by the applied field: chi in emu/mol
    (cm^3/mol). ``field``: a column, or a number with ``field_unit``. Give the same field to the
    data set (option ``field``), so that M/H is calculated at that field."""
    out = copy_table(table)
    unit = unit_of(out, column, "emu/mol", "mu_B")
    gauss = _field_gauss(out, field, field_unit, "susceptibility")
    if np.any(gauss == 0):
        raise ValueError("susceptibility: the field is 0 in some rows; mask them")
    _times(out, column, (EMU_PER_MU_B if unit == "mu_B" else 1.0) / gauss, error)
    _relabel(out, column, "emu/mol", error)
    out.notes.append(f"susceptibility: chi = M/H (cgs) from {column!r}; the uncertainty of the "
                     "field is ignored")
    return out


_CHI = {"emu/mol": 1.0, "m^3/mol": 1e6 / (4 * np.pi)}           # to emu/mol


@step("diamagnetic")
def diamagnetic(table: Table, column: str, chi0: float, chi0_unit: str, field=None,
                field_unit: str | None = None, zeros: str | None = None) -> Table:
    """Subtract a constant susceptibility ``chi0`` per mole of ion (negative for diamagnetism), in
    "emu/mol" or "m^3/mol", from a susceptibility, or chi0 H from a moment (then give ``field``, a
    column or a number with ``field_unit``). State the source of chi0 in the recipe.
    zeros : as for ``rebin``, if the column has errors."""
    out = copy_table(table)
    if canonical(chi0_unit) not in _CHI:
        raise ValueError("diamagnetic: chi0_unit must be 'emu/mol' or 'm^3/mol'")
    chi = chi0 * _CHI[canonical(chi0_unit)]                     # emu/mol
    unit = unit_of(out, column, "emu/mol", "m^3/mol", "mu_B")
    if field is None:
        if unit == "mu_B":
            raise Question("diamagnetic: a moment needs field= (diamagnetic.field=VALUE with "
                           "--set or in a [data] line)", offer("diamagnetic.field", {
                None: "the applied field: a column, or a number with field_unit"}))
        _before_adding(out, column, chi, zeros, "diamagnetic")
        out.columns[column] = out.columns[column] - chi / _CHI[unit]
    else:
        if unit == "m^3/mol":
            raise ValueError("diamagnetic: field= is for a moment, not a susceptibility")
        moment = chi * _field_gauss(out, field, field_unit, "diamagnetic")     # emu/mol
        _before_adding(out, column, moment, zeros, "diamagnetic")
        out.columns[column] = out.columns[column] - moment / (EMU_PER_MU_B if unit == "mu_B"
                                                             else 1.0)
    out.notes.append(f"diamagnetic: chi0 = {chi0:g} {chi0_unit} per mole of ion subtracted; its "
                     "uncertainty is ignored")
    return out


@step("demagnetise")
def demagnetise(table: Table, N: float, system: str, correct: str, molar_volume: float,
                column: str, field: str | None = None, error: str | None = None) -> Table:
    """Correct for the demagnetising field of the sample.

    N : demagnetising factor, with ``system`` "si" (0 to 1, a sphere 1/3) or "cgs" (0 to 4 pi,
    a sphere 4 pi/3). molar_volume : cm^3 of the sample per mole of the magnetic ion
    (molar mass / density / ions per formula unit), which gives the magnetisation per volume.
    correct "chi": ``column`` is a susceptibility, chi_int = chi/(1 - N chi_V) (SI, chi_V the
    volume susceptibility). correct "field": ``column`` is the moment (emu/mol or mu_B) and
    ``field`` the applied field, which becomes B - mu0 N M.
    """
    out = copy_table(table)
    if system not in ("si", "cgs"):
        raise ValueError("demagnetise: system must be 'si' or 'cgs', the system of N")
    n = N if system == "si" else N / (4 * np.pi)
    if not 0 <= n <= 1:
        raise ValueError("demagnetise: N must lie in [0, 1] (si) or [0, 4 pi] (cgs)")
    volume = _positive(molar_volume, "demagnetise: molar_volume (cm^3 per mole of ion)")
    if correct == "chi":
        unit = unit_of(out, column, "emu/mol", "m^3/mol")
        ratio = 4 * np.pi * n * _values(out, column) * _CHI[unit] / volume    # N chi_V (SI)
        if np.any(ratio >= 1):
            raise ValueError("demagnetise: N chi_V reaches 1: N, the molar volume or the unit of "
                             "chi is wrong")
        sigma = _error_of(out, column, error)
        out.columns[column] = out.columns[column] / (1 - ratio)
        if sigma:
            out.columns[sigma] = out.columns[sigma] / (1 - ratio) ** 2
    elif correct == "field":
        if field is None:
            raise ValueError("demagnetise: correct='field' needs field=, the column of the field")
        moment = unit_of(out, column, "emu/mol", "mu_B")
        unit = unit_of(out, field, *TESLA)
        emu_mol = _values(out, column) * (EMU_PER_MU_B if moment == "mu_B" else 1.0)
        a_per_m = 1000 * emu_mol / volume                       # 1 emu/cm^3 = 1000 A/m
        out.columns[field] = out.columns[field] - MU_0 * n * a_per_m / TESLA[unit]
    else:
        raise ValueError("demagnetise: correct must be 'chi' or 'field'")
    out.notes.append(f"demagnetise: {correct} corrected with N = {N:g} ({system}), molar volume "
                     f"{volume:g} cm^3/mol; the uncertainty of N and of the volume is ignored")
    return out


def _neutron_constant() -> float:
    from scipy import constants as c
    return c.hbar**2 / (2 * c.m_n) / (1e-3 * c.e) * 1e20


#: meV angstrom^2: the energy of a neutron is this times k^2 (hbar^2 / 2 m_n).
NEUTRON_E_PER_K2 = _neutron_constant()


@step("two_theta_to_q")
def two_theta_to_q(table: Table, angle: str, energy: str, Ei: float | None = None,
                   Ef: float | None = None, column_name: str = "Q") -> Table:
    """|Q| (1/angstrom) of each point from the scattering angle 2 theta and the energy transfer,
    Q^2 = ki^2 + kf^2 - 2 ki kf cos(2 theta), for a fixed incident (``Ei``, direct geometry) or
    final energy (``Ef``), both in meV. Adds the column ``column_name``."""
    out = copy_table(table)
    if (Ei is None) == (Ef is None):
        raise ValueError("two_theta_to_q: give Ei or Ef (meV), one of them")
    turns = unit_of(out, angle, "deg", "rad")
    theta = np.radians(out.columns[angle]) if turns == "deg" else out.columns[angle]
    unit = unit_of(out, energy, "meV", "cm^-1", "K", "THz", "GHz")
    transfer = _values(out, energy) * unit_factor(unit, "meV")
    incident = np.full(len(out), float(Ei)) if Ei is not None else transfer + Ef
    final = incident - transfer
    if not (np.all(incident > 0) and np.all(final > 0)):
        raise ValueError("two_theta_to_q: an energy transfer is not possible with this Ei or Ef")
    ki, kf = np.sqrt(incident / NEUTRON_E_PER_K2), np.sqrt(final / NEUTRON_E_PER_K2)
    out.columns[column_name] = np.sqrt(ki**2 + kf**2 - 2 * ki * kf * np.cos(theta))
    out.units[column_name] = "1/angstrom"
    out.notes.append(f"two_theta_to_q: column {column_name!r} from {angle!r} with "
                     f"{'Ei' if Ei is not None else 'Ef'} = {Ei or Ef:g} meV")
    return out
