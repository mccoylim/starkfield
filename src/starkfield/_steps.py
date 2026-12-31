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
from collections.abc import Callable, Mapping
from importlib import metadata
from pathlib import Path

import numpy as np

from .constants import MU_0, MU_B_SI, N_A
from .field import unit_factor
from .io import background
from .optical import to_wavenumber
from .readers import Table, read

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
                 {n: list(c) for n, c in table.text.items()}, list(table.notes))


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
        raise ValueError(f"column {name!r} {said}; this step needs {' or '.join(allowed)}. State "
                         "the unit of the column under 'units' in the recipe if the file does not")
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


def _usable(table: Table, errors, what: str) -> None:
    """Leave out the points with an error of 0 or less: they have no usable weight."""
    keep = np.ones(len(table), bool)
    for name in errors:
        keep &= ~(table.columns[name] <= 0)
    if not keep.all():
        if not keep.any():
            raise ValueError(f"{what}: every point has an error of 0 or less, so none has a weight")
        keep_rows(table, keep)
        table.notes.append(f"{what}: {int((~keep).sum())} points with an error of 0 or less left "
                           "out (no usable weight)")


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
    table.columns = {n: c[index] for n, c in table.columns.items()}
    table.text = {n: [c[i] for i in index] for n, c in table.text.items()}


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
        raise ValueError(f"drop_missing: every row misses a value of {', '.join(names)}")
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
def shift(table: Table, column: str, offset: float, unit: str | None = None) -> Table:
    """Add ``offset`` to a column (in its unit), e.g. a calibration of the energy axis."""
    out = copy_table(table)
    _same_unit(out, column, unit)
    if not np.isfinite(offset):
        raise ValueError("shift: offset must be finite")
    out.columns[column] = _values(out, column) + offset
    out.notes.append(f"shift: {offset:g} {out.units[column]} added to {column!r}; its "
                     "uncertainty is not propagated")
    return out


@step("rebin")
def rebin(table: Table, x: str, width: float, start: float | None = None, by=None) -> Table:
    """Means over bins of ``width`` along ``x`` (first edge ``start``, default the smallest x).

    by : {column: tolerance} of columns whose values must not be mixed, e.g. temperature. Errors
    are propagated as independent; the model is later evaluated at the mean x of a bin, so keep
    bins small against the widths of the features.
    """
    out = copy_table(table)
    _usable(out, out.meta.get("_errors", {}).values(), "rebin")
    values = _values(out, x)
    if not (np.isfinite(width) and width > 0):
        raise ValueError("rebin: width must be positive")
    if not np.isfinite(values).all():
        raise ValueError("rebin: missing values; use the step drop_missing first")
    start = values.min() if start is None else start
    keys = _by(out, by)
    n = len(out)
    _combine(out, [*keys, np.floor((values - start) / width + 1e-6)])
    out.notes.append(f"rebin: {n} rows averaged into {len(out)} bins of {width:g} "
                     f"{out.units[x]} along {x!r}; the model is taken at the mean of each bin")
    if not out.meta.get("_errors"):
        out.notes.append("rebin: no column of errors; the scatter inside a bin is not used")
    return out


@step("average_repeats")
def average_repeats(table: Table, x: str, tolerance: float, by=None) -> Table:
    """Average rows whose ``x`` agree within ``tolerance`` (and whose ``by`` columns
    {name: tolerance} agree): repeated measurements. Errors are taken as independent."""
    out = copy_table(table)
    _usable(out, out.meta.get("_errors", {}).values(), "average_repeats")
    if not tolerance >= 0:
        raise ValueError("average_repeats: tolerance must not be negative")
    n = len(out)
    _combine(out, [*_by(out, by), _clusters(_values(out, x), tolerance)])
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
             error: str | None = None) -> Table:
    """Subtract a measured background, interpolated linearly onto the x of the data.

    x, y : columns of the data. columns : {"x": ..., "y": ..., "sigma": optional} of the
    background file. The background is multiplied by ``factor``, or by time/background_time, or by
    mass/background_mass (default 1). Points of either with an error of 0 or less are left out.
    Errors add in quadrature; that the same background points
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
    if theirs is not None and (gone := theirs <= 0).any():
        bx, by, theirs = bx[~gone], by[~gone], theirs[~gone]
        out.notes.append(f"subtract: {int(gone.sum())} background points with an error of 0 or "
                         "less left out (no usable weight)")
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
             kind: str = "linear") -> Table:
    """Subtract a baseline: a polynomial of ``degree`` fitted to the ``ranges`` [[low, high], ...]
    of x that hold no signal, or a curve through hand-picked ``points`` [[x, y], ...] (``kind``
    "linear" or "spline", :func:`starkfield.io.background`).

    The uncertainty of the baseline is not propagated. For a constant or linear background of a
    spectrum, the option ``background`` of the data set is better: it is fitted with the model and
    enters the error bars.
    """
    out = copy_table(table)
    if degree is not None and (weighted := _error_of(out, y)):
        _usable(out, [weighted], "baseline")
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
        weight = 1 / out.columns[error][used] if error else None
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


def _field_gauss(table: Table, field, field_unit: str | None) -> np.ndarray:
    """The field in gauss (oersted in vacuum) from a column or a number."""
    if isinstance(field, str):
        unit = unit_of(table, field, *TESLA)
        values = table.columns[field]
    else:
        unit = canonical(field_unit or "")
        if unit not in TESLA:
            raise ValueError("give the unit of the field: T, mT, G, Oe, kOe or kG (field_unit)")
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
    gauss = _field_gauss(out, field, field_unit)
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
                field_unit: str | None = None) -> Table:
    """Subtract a constant susceptibility ``chi0`` per mole of ion (negative for diamagnetism), in
    "emu/mol" or "m^3/mol", from a susceptibility, or chi0 H from a moment (then give ``field``, a
    column or a number with ``field_unit``). State the source of chi0 in the recipe."""
    out = copy_table(table)
    if canonical(chi0_unit) not in _CHI:
        raise ValueError("diamagnetic: chi0_unit must be 'emu/mol' or 'm^3/mol'")
    chi = chi0 * _CHI[canonical(chi0_unit)]                     # emu/mol
    unit = unit_of(out, column, "emu/mol", "m^3/mol", "mu_B")
    if field is None:
        if unit == "mu_B":
            raise ValueError("diamagnetic: a moment needs field=")
        out.columns[column] = out.columns[column] - chi / _CHI[unit]
    else:
        if unit == "m^3/mol":
            raise ValueError("diamagnetic: field= is for a moment, not a susceptibility")
        moment = chi * _field_gauss(out, field, field_unit)     # emu/mol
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
