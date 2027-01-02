# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
r"""From a file on disk to a data set of a fit: recipes.

A recipe says how to read a file, which column is what, which units the file does not state, the
steps applied to the table and the conditions of the measurement. It is plain JSON, so a
laboratory keeps one per instrument::

    {"recipe": 1,
     "title": "our VSM, M(H) of a powder",
     "format": "quantum-design",                      reader (default: detected), "reader": {...}
     "kind": "magnetization",                         see starkfield.fit.datasets.kinds()
     "columns": {"B": ["Magnetic Field", "Field"],    constructor argument: column name, or a list
                 "M": "Moment", "T": "Temperature"},  of names of which the first present is taken
     "units": {},                                     column: unit, where the file states none
     "steps": [{"step": "molar", "column": "Moment", "mass": "ask:mass", "mass_unit": "mg",
                "molar_mass": "ask:molar_mass", "ions": "ask:ions", "to": "mu_B"}],
     "options": {},                                   further arguments: T, Ei, direction ...
     "match": {"extension": ".dat", "header": {"BYAPP": "MPMS3"}}}  also "format": a reader

Values of steps and options may be written as

``"meta:KEY"``     the entry KEY of the file's header (``starkfield data FILE`` shows them),
``"ask:NAME"``     to be given per file: :meth:`Recipe.filled`, or ``NAME=value`` in a project,
``"ask?:NAME"``    may be given: left out otherwise (a step says when it needs it); "units" may
                   hold "ask:NAME" too,
``"column:NAME"``  the value of a column that is constant, ``"range:NAME"`` its [smallest, largest],
``"file:PATH"``    a file, relative to the project file (without a project: to the data file).

A list of names that holds "" may be absent from the file. Under "units", "@arg" stands for the
column taken for arg (with "ask?:NAME": given per file if the file states no unit). A chi made by
the step susceptibility is turned into 1/chi by the option quantity = "inverse".

A kind that takes one curve (a spectrum, M(H), a temperature scan) refuses a table that clearly holds
several, and reads one that may hold several with a warning ("several curves?" in the notes of the
data set). The option ``curve`` takes one by its value of the second axis (``curve=45``; two axes:
``curve=2,1000``), and ``curve=together`` reads all rows without a word, for repeats of one
measurement.

``columns`` takes ``sigma`` for a column of standard deviations; steps that change the data change
it too. Its unit must be that of the data. A point with a sigma of 0 or less has no usable weight
and is left out, with a note. Without ``sigma`` it is estimated from the residuals of the fit.
The option ``sigma`` takes one number in the unit of the data or, for a susceptibility, a
magnetisation, a heat capacity and g values, a percentage of each value (``sigma="0.5%"``): of the
final value, after all steps, and a value below 1 % of the largest gets the error of one at 1 %.
The data set carries ``assumed``, what was taken that neither file nor recipe states.

Smoothing is not offered as a step: it correlates the errors of neighbouring points, so the error
bars of a fit to smoothed data would be too small. Rebin instead (step ``rebin``).

>>> r = Recipe("susceptibility", columns={"T": "T", "chi": "chi"}, units={"chi": "emu/mol"})
>>> Recipe.from_dict(r.to_dict()) == r
True
"""
from __future__ import annotations

import inspect
import json
import logging
import math
import os
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

import numpy as np

from . import _curves, _steps
from ._question import Question, offer
from ._steps import TESLA, canonical, copy_table, step, steps
from .export import replacing
from .field import unit_factor
from .fit.datasets import _LEAST_VALUE, DataSet, kinds
from .readers import Table, detect, read, read_all

log = logging.getLogger(__name__)

__all__ = ["Recipe", "step", "steps", "canonical", "library", "library_folders", "user_folder",
           "find", "propose", "arguments"]

VERSION = 1
#: options of a recipe that go to its steps
_ZEROS_OPTIONS = ("zeros", "background_zeros")
_SHIPPED = Path(__file__).parent / "data" / "recipes"
_REFERENCE = ("meta:", "ask:", "ask?:", "column:", "range:", "file:")
#: a name under which a recipe can be kept: no folder separators
NAME = re.compile(r"[\w][\w .+-]*")


# ---------------------------------------------------------------- what the kinds take

@dataclass(frozen=True)
class _Kind:
    columns: dict          # argument -> quantity of its column
    y: str                 # the argument that sigma belongs to
    unit: dict             # argument -> the constructor keyword that states its unit


_DIRECTIONS = {"directions": "text", "angle": "angle", "nx": "any", "ny": "any", "nz": "any"}
_KINDS = {
    "levels": _Kind({"levels": "level", "irrep": "text", "multiplet": "text"}, "levels",
                    {"levels": "unit"}),
    "optical-spectrum": _Kind({"energy": "energy", "signal": "any"}, "signal", {"energy": "unit"}),
    "neutron-spectrum": _Kind({"energy": "transfer", "intensity": "any"}, "intensity",
                              {"energy": "unit"}),
    "magnetization": _Kind({"B": "field", "M": "moment", "T": "temperature"}, "M",
                           {"B": "field_unit", "M": "unit"}),
    "susceptibility": _Kind({"T": "temperature", "chi": "chi"}, "chi", {"chi": "unit"}),
    "heat-capacity": _Kind({"T": "temperature", "C": "heat"}, "C", {"C": "unit"}),
    "g-values": _Kind({"values": "any", **_DIRECTIONS}, "values", {}),
    "resonance-fields": _Kind({"fields": "field", **_DIRECTIONS}, "fields", {"fields": "unit"}),
    "lines": _Kind({"energy": "energy", "B": "field", **_DIRECTIONS, "intensity": "any",
                    "assignment": "text"}, "energy", {"energy": "unit", "B": "field_unit"}),
    "epr-spectrum": _Kind({"fields": "field", "signal": "any"}, "signal", {"fields": "unit"}),
}


def _same(*units: str) -> dict:
    return {u: u for u in units}


# quantity -> {unit of a column: what the constructor is told}
_UNITS = {
    "field": _same(*TESLA),
    "temperature": {"K": None},
    "energy": _same("cm^-1", "nm", "nm_air", "THz", "meV", "K", "GHz"),
    "transfer": _same("meV", "cm^-1", "K", "THz", "GHz"),
    "level": _same("cm^-1", "meV", "K", "THz", "GHz"),
    "moment": _same("mu_B", "emu/mol", "emu/g", "A m^2/kg"),
    "heat": _same("J/(mol K)", "mJ/(mol K)"),
    "angle": _same("deg", "rad"),
}
_CHI = {"chi": _same("emu/mol", "m^3/mol"),                      # by the option "quantity"
        "chiT": {"emuK/mol": "emu/mol", "m^3K/mol": "m^3/mol"},
        "inverse": {"mol/emu": "emu/mol", "mol/m^3": "m^3/mol"}}


def _choices(quantity, options: Mapping) -> dict:
    """The units that a column of ``quantity`` can be in, as answers of a question."""
    found = (_CHI.get(options.get("quantity", "chi"), _CHI["chi"]) if quantity == "chi"
             else _UNITS.get(quantity))
    return found or {None: "its unit"}


_PER_MOLE = "Convert it with the step to molar units (step molar: sample mass, molar mass, ions)"
_HINTS = dict.fromkeys(("emu", "A m^2", "J/K", "mJ/K", "uJ/K"), _PER_MOLE)


def arguments(kind: str) -> dict[str, str]:
    """{constructor argument: quantity} of the columns that a kind of data set takes.

    A kind of a laboratory states them in a class attribute ``recipe_columns``: {argument: the unit
    that the constructor expects, e.g. "K" or "emu/mol"; "any" for no check, "text" for words},
    and names the argument of the data in ``recipe_y``. Columns are not converted for it, so a
    column in another unit is refused. Without the attribute every name under ``columns`` is
    passed to the constructor as it is.
    """
    cls = _class(kind)
    if kind in _KINDS:
        return dict(_KINDS[kind].columns)
    return dict(getattr(cls, "recipe_columns", {}))


def _class(kind: str) -> type:
    known = kinds()
    if kind not in known:
        from .io import _refuse_intensities
        _refuse_intensities(kind)
        raise ValueError(f"unknown kind of data {kind!r}; known are {', '.join(known)}")
    return known[kind]


def _parameters(cls: type) -> Mapping:
    return inspect.signature(cls.__init__).parameters


# ---------------------------------------------------------------- references in values

def _walk(value, function):
    """``function`` applied to every string in a nest of lists and dicts."""
    if isinstance(value, str):
        return function(value)
    if isinstance(value, Mapping):
        return {k: _walk(v, function) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_walk(v, function) for v in value]
    return value


def _strings(value) -> list[str]:
    out: list[str] = []
    _walk(value, lambda s: out.append(s) or s)
    return out


def _number(value):
    """A header entry as a number where it is one."""
    if isinstance(value, str):
        try:
            number = float(value)
        except ValueError:
            return value
        return number if math.isfinite(number) else value
    return value


def _constant(table: Table, name: str) -> float:
    values = _steps._values(table, name)
    values = values[np.isfinite(values)]
    unit = canonical(table.units[name])
    floor = 1e-3 / TESLA[unit] if unit in TESLA else 1e-9          # 1 mT of jitter of a magnet
    if not len(values) or np.ptp(values) > 0.01 * abs(values.mean()) + floor:
        span = f"{values.min():g} to {values.max():g}" if len(values) else "missing"
        raise ValueError(f"column:{name} needs a column with one value (within 1 %); it is {span}. "
                         "Crop or mask the table to one value, or give the number")
    return float(values.mean())


def _named(value, columns: Mapping):
    """"@arg" (also behind "column:" or "range:") becomes the column that was taken for arg."""
    def one(text: str):
        head, at, arg = text.rpartition("@")
        if not at or head not in ("", "column:", "range:") or not arg.isidentifier():
            return text
        if arg not in columns:
            raise ValueError(f"\"@{arg}\": the file has no column for {arg!r}")
        return head + columns[arg]
    return _walk(value, one)


def _resolve(value, table: Table, folder: Path):
    def one(text: str):
        kind, _, name = text.partition(":")
        if kind == "meta":
            if name not in table.meta or table.meta[name] in ("", None):
                known = ", ".join(k for k in table.meta if not k.startswith("_"))
                raise ValueError(f"the file's header has no value {name!r}; it has: "
                                 f"{known or 'nothing'}. Give the value in the recipe instead")
            return _number(table.meta[name])
        if kind == "column":
            return _constant(table, name)
        if kind == "range":
            values = _steps._values(table, name)
            return [float(np.nanmin(values)), float(np.nanmax(values))]
        if kind == "file":
            return str(folder / name)
        return text
    return _walk(value, one)


# ---------------------------------------------------------------- values given per file

#: what an "ask:NAME" of the usual names stands for
_MEANING = {
    "mass": "mass of the measured sample in mg", "molar_mass": "g/mol of one formula unit",
    "ions": "magnetic ions per formula unit", "T": "temperature of the measurement in K",
    "Ei": "incident neutron energy in meV", "medium": "air or vacuum: in which the instrument "
    "states its wavelengths", "Q_min": "smallest |Q| of the cut in 1/angstrom",
    "Q_max": "largest |Q| of the cut in 1/angstrom", "E_step": "width of the energy bins in meV",
    "frequency": "microwave frequency in GHz", "kind": "absorption or emission",
    "direction": "direction of the field: x, y or z",
    "upper": "for emission, the emitting multiplet, e.g. 2F5/2",
    "Q": "|Q| of the measurement in 1/angstrom",
    "curve": "of a file with several curves, the value of the second axis to take, or together",
    "x_min": "smallest x of the range to keep", "x_max": "largest x of the range to keep",
    "angle_min": "smallest angle to keep", "angle_max": "largest angle to keep",
    "chi0": "diamagnetic susceptibility to subtract, emu/mol of magnetic ion (negative; 0 for none)",
    "quantity": "chi, or inverse for 1/chi",
    "zeros": "what points 0 +- 0 are: counted, missing or detectors",
    "background_zeros": "what points 0 +- 0 of the background are: counted, missing or detectors",
    "at_0": "direction of the field at angle 0: x, y or z",
    "at_90": "direction of the field at 90 degrees: x, y or z",
}


#: header of a MultiVu file -> the value that a recipe asks for, and the unit it is asked in (the
#: magnetometers write the first two keys, the PPMS heat capacity option the last two)
_IN_HEADER = (("SAMPLE_MASS", "mass", "mg"), ("MASS", "mass", "mg"),
              ("SAMPLE_MOLECULAR_WEIGHT", "molar_mass", "g/mol"),
              ("MOLWGHT", "molar_mass", "g/mol"))


def _meaning(name: str) -> str:
    if name.endswith("_unit"):
        return f"unit of the column {name[:-5]!r}"
    return _MEANING.get(name, "")


#: names whose answers are few: {name: {answer: what it means}}
_ANSWERS = {
    "medium": {"air": "wavelengths stated in air", "vacuum": "wavelengths stated in vacuum"},
    "kind": {"absorption": "an absorption spectrum", "emission": "an emission spectrum"},
    "quantity": {"chi": "the column holds chi", "inverse": "the column holds 1/chi"},
    **dict.fromkeys(_ZEROS_OPTIONS, {
        "counted": "measured, nothing counted", "missing": "not measured",
        "detectors": "whole detectors not measured, other zeros counted"}),
}


def _with_option(entries: list, step_name: str, option: str, value) -> list:
    """The steps of a recipe with ``option`` of the steps ``step_name`` set where it is absent."""
    if not any(e["step"] == step_name for e in entries):
        raise ValueError(f"{step_name}.{option}: the recipe has no step {step_name!r}")
    accepted = list(inspect.signature(steps()[step_name]).parameters)[1:]
    if option not in accepted:
        raise ValueError(f"{step_name}.{option}: the step has no option {option!r}; it has "
                         f"{', '.join(accepted)}")
    out = []
    for entry in entries:
        if entry["step"] == step_name:
            own = entry.get(option)
            if own is not None and own != value and not str(own).startswith("ask"):
                raise ValueError(f"{step_name}.{option}={value} is given, but the recipe has "
                                 f"{option}={own}: change it there")
            entry = dict(entry) | {option: value}
        out.append(entry)
    return out


def _placeholders(value, marker: str) -> list[str]:
    return list(dict.fromkeys(s[len(marker):] for s in _strings(value) if s.startswith(marker)))


def _leaves(value):
    for item in (value.values() if isinstance(value, Mapping) else
                 value if isinstance(value, (list, tuple)) else [value]):
        if isinstance(item, (Mapping, list, tuple)):
            yield from _leaves(item)
        else:
            yield item


def _check_numbers(function, values: Mapping, where: str) -> None:
    """A "12,3" or a "true" where a number belongs: say so in words."""
    takes = inspect.signature(function).parameters
    for key, value in values.items():
        if key in ("sigma", "T", "ranges", "points", "rows", "by") or (
                key in takes and "float" in str(takes[key].annotation)):
            for item in _leaves(value):
                if item is not None and (isinstance(item, (str, bool)) or not math.isfinite(item)):
                    hint = (" (write a decimal point, not a comma)"
                            if isinstance(item, str) and "," in item else "")
                    raise ValueError(f"{where}: {key} must be a number, got {item!r}{hint}")


#: kinds whose sigma may be a percentage of each value
_PERCENT_KINDS = ("susceptibility", "magnetization", "heat-capacity", "g-values")


def _percent(options: dict, kind: str) -> float | None:
    """p of the option sigma "p%", which is taken out of ``options``; None if there is none."""
    text = options.get("sigma")
    if not (isinstance(text, str) and text.strip().endswith("%")):
        return None
    if kind not in _PERCENT_KINDS:
        raise ValueError(f"sigma={text}: errors in percent of each value are taken for "
                         f"{', '.join(_PERCENT_KINDS)}; give {kind} its sigma in the unit of the "
                         "data")
    try:
        part = float(text.strip()[:-1]) / 100
    except ValueError:
        part = math.nan
    if not 0 < part < math.inf:
        raise ValueError(f"sigma={text}: write a positive number before the %, as 0.5%")
    del options["sigma"]
    return part


def _of_each_value(part: float, values, what: str) -> np.ndarray:
    """sigma_i = part max(|value_i|, 1 % of the largest |value|)."""
    size = np.abs(np.asarray(values, float))
    if not size.max(initial=0) > 0:
        raise ValueError(f"sigma in percent of each value: all values of {what} are exactly 0, "
                         "and an error of 0 is no error. Give sigma in the unit of the data")
    return part * np.maximum(size, _LEAST_VALUE * size.max())


#: steps after which a sigma in percent is not that of the measured values, and what follows
_SUBTRACTED = "after a subtraction the real errors are larger than that"
_AVERAGED = "after an average of n rows they are smaller"
_CHANGES_ERRORS = {"subtract": _SUBTRACTED, "baseline": _SUBTRACTED,
                   "average_repeats": _AVERAGED, "rebin": _AVERAGED}


def _of_which_value(table: Table, steps_: list) -> None:
    """The warning of a sigma in percent after steps that change what an error of a value is."""
    names = list(dict.fromkeys(s["step"] for s in steps_ if s["step"] in _CHANGES_ERRORS))
    if names:
        what = "; ".join(dict.fromkeys(_CHANGES_ERRORS[n] for n in names))
        _steps._tell(table, (
            f"sigma in percent of each value is taken after the step{'s' if len(names) > 1 else ''} "
            f"{' and '.join(names)}, of the final values: {what}. A column of errors goes through "
            "the steps."))


def _assumed(kind: str, args: Mapping, done: set) -> list[str]:
    """What the data set takes that neither the file nor the recipe states."""
    out = []
    field = args.get("field")
    if (kind in ("magnetization", "susceptibility", "neutron-spectrum", "epr-spectrum")
            or (kind == "heat-capacity" and field)) and args.get("direction") is None:
        out.append("powder average (no direction given)")
    if kind == "susceptibility" and not field:
        out.append("no field given: chi is the derivative dM/dH at zero field")
    if kind == "heat-capacity" and not args.get("lattice"):
        out.append("no lattice term: the heat capacity is taken as that of the ion alone")
    if kind == "heat-capacity" and not field:
        out.append("no field given: calculated in zero field")
    if kind in ("magnetization", "susceptibility"):
        if missing := [what for name, what in (("demagnetise", "the demagnetising field"),
                                               ("diamagnetic", "diamagnetism"))
                       if name not in done]:
            out.append(f"no correction for {' or '.join(missing)}")
    if kind == "epr-spectrum":
        for key, text in (("derivative", "taken as the first derivative of the absorption"),
                          ("width", "no line width given: one width for all lines is fitted"),
                          ("background", "no background term")):
            if args.get(key) is None:
                out.append(text)
    if kind == "lines":
        for key, text in (("kind", "taken as absorption lines (no kind given)"),
                          ("B", "no field given: the lines are those in zero field"),
                          ("T", "no temperature given: lines start from the lowest level only, "
                                "both states of a doublet"),
                          ("assignment", "no assignment given: each line is compared with the "
                                         "nearest calculated one")):
            if args.get(key) is None:
                out.append(text)
        if args.get("unit") == "nm" and "air_to_vacuum" not in done:
            out.append("wavelengths in nm are taken as vacuum wavelengths: neither file nor "
                       "recipe states air or vacuum")
    if kind == "optical-spectrum":
        for key, text in (("kind", "taken as an absorption spectrum (no kind given)"),
                          ("pol", "no polarisation given: average over the directions"),
                          ("A", "no intensity parameters given: the strength of each line is "
                                "fitted"),
                          ("background", "no background term")):
            if not args.get(key):
                out.append(text)
        if args.get("unit") == "nm" and "air_to_vacuum" not in done:
            out.append("wavelengths in nm are taken as vacuum wavelengths: neither file nor "
                       "recipe states air or vacuum")
    if kind == "neutron-spectrum":
        for key, text in (("Q", "no |Q| given: Q = 0, so the form factor is 1"),
                          ("Ei", "no Ei given: the factor kf/ki is left out"),
                          ("elastic", "points around zero energy transfer are left out (the "
                                      "elastic line)"),
                          ("msd", "no Debye-Waller factor")):
            if args.get(key) is None:
                out.append(text)
    if kind == "g-values" and "level" not in args:
        out.append("the g values are those of the lowest level")
    return out


# ---------------------------------------------------------------- what a file holds besides

#: units of a magnetic field: a column in one of them is not left out without a word
_FIELD_UNITS = {*TESLA, "A/m", "kA/m", "uT", "µT", "kG", "kOe"}
#: words that mark a column of errors
#: what a field column without a unit is called
_FIELD_NAMES = {"field", "h", "b", "b0", "hext", "bext", "appliedfield", "magneticfield"}
_ERROR_WORDS = {"err", "error", "errors", "errorbar", "bar", "std", "stderr", "uncertainty",
                "sigma"}


def _is_error(name: str, unit: str, fitted: str, fitted_unit: str, argument: str) -> bool:
    """Does the column hold the errors of the fitted quantity (column ``fitted``, argument
    ``argument``)? Its own name or unit tells; "error", "std" and the like say no quantity and
    count as such."""
    def stem(text: str) -> str:
        return "".join(w for w in re.findall(r"[a-z]+", text.lower()) if w not in _ERROR_WORDS)
    own = {"energy": ("energy", "position", "wavenumber", "wavelength", "frequency"),
           "signal": ("signal", "intensity", "counts"),
           "intensity": ("intensity", "signal", "counts"),
           "fields": ("field", "bres")}.get(argument, (argument.lower(),))
    quantities = {stem(fitted), argument.lower(), *own}
    short = {"energy": "e", "intensity": "i", "signal": "i", "fields": "b"}.get(argument)
    words = set(re.findall(r"[a-z]+", name.lower()))
    if not words & (_ERROR_WORDS - {"bar"}):
        return "".join(re.findall(r"[a-z]+", name.lower())) in {
            f"d{q}" for q in [*quantities, short] if q}
    rest = stem(name)
    if unit and fitted_unit and unit != fitted_unit:
        return False
    return rest in {"", "standard", "fit", "value", *quantities} or bool(unit and unit == fitted_unit
                                                                        and rest != "field")


def _ignored(value) -> list[str]:
    """The names of ``ignore``: one, several separated by commas, or a list."""
    if value in (None, ""):
        return []
    return [str(n).strip() for n in (value if isinstance(value, list) else str(value).split(","))]


def _axis(value):
    """A direction as it is written: x, y or z in either case, or "[0 0 1]"."""
    if not isinstance(value, str) or not value.strip() or value.startswith("ask"):
        return value
    text = value.strip()
    if text.lower() in ("x", "y", "z"):
        return text.lower()
    if text[0] in "[(" and text[-1] in "])":
        try:
            numbers = [float(w) for w in re.split(r"[,;\s]+", text[1:-1].strip())]
        except ValueError:
            numbers = []
        if len(numbers) == 3 and all(map(math.isfinite, numbers)) and any(numbers):
            return numbers
    why = (" a, b and c are not axes of the frame of the crystal field (that frame depends on "
           "the site)." if text.lower().strip("[]() ") in ("a", "b", "c") else "")
    raise ValueError(f"cannot read the direction {value!r}:{why} Write x, y, z or a vector of "
                     "three numbers in that frame, such as [0 0 1]")


def _yes(value, name: str) -> bool:
    word = str(value).strip().lower()
    if word in ("yes", "true", "1", "1.0"):
        return True
    if word in ("no", "false", "0", "0.0"):
        return False
    raise ValueError(f"{name} is yes or no, not {value!r}")


def _fixed_energy(table: Table) -> str | None:
    """"Ei" or "Ef": what a triple-axis file says was held fixed; None if it does not say."""
    if table.format not in ("ill-tas", "spice", "nist-ice"):
        return None
    if words := str(table.meta.get("FixedE", "")).split():                       # NIST ICE
        return words[0] if words[0] in ("Ei", "Ef") else None
    if found := re.search(r"\bFX=\s*([12])", str(table.meta.get("PARAM", ""))):  # ILL
        return "Ei" if found[1] == "1" else "Ef"
    columns = {n.lower(): v for n, v in table.columns.items()}
    if "ei" in columns and "ef" in columns:
        moves = {n: np.ptp(columns[n]) > 0.01 * abs(columns[n].mean()) for n in ("ei", "ef")}
        if moves["ei"] != moves["ef"]:
            return "Ef" if moves["ei"] else "Ei"
    return None


#: columns of a scan that say what moved instead of the energy
_Q_NAMES = {"h", "k", "l", "qh", "qk", "ql", "q", "qx", "qy", "qz"}
_T_NAMES = {"temp", "tt", "trt", "tvti", "tsample", "temperature"}


def _neutron(args: dict, said, table: Table, columns: Mapping, history: list) -> None:
    """A neutron scan: monitor, a scan that is not in energy, fixed energy, ki/kf, unit of Ei."""
    energy, unit = args["energy"], args.get("unit", "meV")
    name = columns.get("energy")
    if len(energy) and np.ptp(energy) * unit_factor(unit, "meV") <= 0.011:     # rounding
        moving = [n for n, v in table.columns.items()
                  if (n.lower() in _Q_NAMES and np.ptp(v) > 0.01)
                  or (n.lower() in _T_NAMES and np.ptp(v) > max(0.5, 0.02 * abs(v.mean())))]
        if moving:
            raise ValueError(f"column {name!r} stays at {energy.mean():g} {unit} while "
                             f"{', '.join(moving)} changes: this is not a scan in energy "
                             "transfer, which a spectrum needs")
    if "_monitor" in columns:
        monitor = table.columns[columns["_monitor"]]
        if not np.all(monitor > 0):
            raise ValueError(f"column {columns['_monitor']!r} (the monitor) is 0 or missing in "
                             "some rows: leave them out")
        if np.ptp(monitor) > 0:
            factor = monitor.mean() / monitor
            args["intensity"] = args["intensity"] * factor
            if "sigma" in args:
                args["sigma"] = args["sigma"] * factor
            history.append(f"counts divided by the monitor {columns['_monitor']!r} (it runs from "
                           f"{monitor.min():g} to {monitor.max():g}), times its mean")
    fixed = _fixed_energy(table)
    if fixed == "Ef" and "Ei" in args:
        raise ValueError("the file says that the final energy was held fixed: leave Ei out (a "
                         "scan against the monitor then needs no factor kf/ki)")
    if fixed == "Ei":
        if "Ei" not in args:
            raise Question("the file says that the incident energy was held fixed: give Ei= in "
                           "meV, so that the factor kf/ki is applied (the change of the "
                           "analyser's acceptance with kf is not: correct the counts for it)",
                           offer("Ei", {None: "incident energy in meV"}))
        history.append("fixed incident energy: the change of the analyser's acceptance with kf "
                       "is not corrected")
    if "Ei" not in args:
        return
    flag = table.meta.get("NXSPE_info/ki_over_kf_scaling")
    corrected = None if flag is None else _yes(flag, "ki_over_kf_scaling of the file")
    if said not in (None, "from-file"):
        stated = _yes(said, "ki_over_kf")
        if corrected is not None and stated != corrected:
            raise ValueError(f"the statement {said!r} about ki/kf contradicts the file, which says "
                             f"that its intensities are{'' if corrected else ' not'} multiplied by "
                             "ki/kf: leave the statement out (ki_over_kf=...)")
        corrected = stated
    if corrected is None and said == "from-file":
        raise Question("the file does not say whether its intensities have been multiplied by "
                       "ki/kf already (Mantid's reductions do that unless told not to): give "
                       "ki_over_kf=yes or ki_over_kf=no", offer("ki_over_kf", {
                           "yes": "multiplied by ki/kf already", "no": "not yet"}))
    if corrected:
        del args["Ei"]
        history.append("the intensities are already multiplied by ki/kf: the model leaves that "
                       "factor out")
        return
    history.append("the intensities are taken as not multiplied by ki/kf: the model has the "
                   "factor kf/ki")
    if unit != "meV":
        args["Ei"] = args["Ei"] / unit_factor(unit, "meV")
        history.append(f"Ei turned from meV into {unit}, the unit of the energies: "
                       f"{args['Ei']:.6g}")


# ---------------------------------------------------------------- the recipe

#: columns of a "lines" file whose empty cells are not missing data: the field (and what gives
#: its direction) is empty for a zero-field line, an assignment or intensity need not be known
_MAY_BE_EMPTY = ("B", "angle", "nx", "ny", "nz", "directions", "assignment", "intensity")


def _empty_cells(table: Table, columns: Mapping,
                 options: Mapping) -> tuple[Table, list[str], list[str]]:
    """For "lines": (table with 0 in the empty cells of the field, and of its direction where
    the field is 0; columns that are not taken; sentences that say what was read so).

    Only a cell that holds nothing is empty; a cell that holds something else than a number is
    refused. Empty cells of the field mean zero field where the whole column is empty, or where
    they do not stand between rows that give a field and no row writes 0."""
    skipped, said = [], []
    table = copy_table(table)
    energy = table.columns.get(columns.get("energy"))

    def where(rows) -> str:
        more = ", ..." if len(rows) > 8 else ""
        text = f"data row {', '.join(str(i + 1) for i in rows[:8])}{more}"
        if energy is not None:
            text += f"; line{'s' * (len(rows) > 1)} at " + \
                ", ".join(f"{v:g}" for v in energy[rows][:8]) + more
        return text

    def no_number(name, what) -> None:          # what the reader found in place of numbers
        for note in table.notes:
            if note.startswith(f"column {name!r}: ") and "cells are not numbers" in note:
                raise ValueError(f"{note}. {what}")

    field = columns.get("B")
    write = ("Write the field as a number alone (its unit is stated in the recipe), 0 if there "
             "was no field")
    if field in table.text:
        for i, word in enumerate(table.text[field]):
            try:
                float(word.strip() or 0)
            except ValueError:
                raise ValueError(f"column {field!r} holds {word!r} in data row {i + 1}. "
                                 f"{write}") from None
    fielded = np.full(len(table), "B" in columns or bool(options.get("B")))
    if field in table.columns:
        values = table.columns[field]
        empty = ~np.isfinite(values)
        if empty.any():
            no_number(field, write)
            if np.isinf(values).any():
                raise ValueError(f"column {field!r} holds an infinite value "
                                 f"({where(np.flatnonzero(np.isinf(values)))}). {write}")
            rows = np.flatnonzero(empty)
            written = np.flatnonzero(~empty)
            if len(written):
                between = rows[(rows > written[0]) & (rows < written[-1])]
                reason = ("while other rows write 0" if np.any(values[written] == 0) else
                          "between rows that give a field" if len(between) else None)
                if reason:
                    at = rows if np.any(values[written] == 0) else between
                    raise ValueError(
                        f"column {field!r} is empty in {len(at)} row{'s' * (len(at) > 1)} "
                        f"{reason} ({where(at)}): a field that was left out would be taken as "
                        "no field. Write 0 if there was no field, else the field")
            said.append(f"{len(rows)} line{'s' if len(rows) > 1 else ''} with an empty cell for "
                        f"the field, taken as in zero field ({where(rows)})")
            table.columns[field] = np.where(empty, 0.0, values)
        fielded = table.columns[field] != 0
    for arg in ("angle", "nx", "ny", "nz"):
        if (name := columns.get(arg)) in table.columns:
            missing = ~np.isfinite(table.columns[name])
            if (missing & fielded).any():
                give = "Write the direction of the field in that row, or take the line out"
                no_number(name, give)
                raise ValueError(f"column {name!r} has no number in a row with a field "
                                 f"({where(np.flatnonzero(missing & fielded))}). {give}")
            table.columns[name] = np.where(missing, 0.0, table.columns[name])
    if (name := columns.get("intensity")) in table.columns \
            and not np.isfinite(table.columns[name]).all():
        skipped.append("intensity")
        said.append("the column of intensities has empty cells and is not kept (intensities are "
                    "not fitted)")
    return table, skipped, said


@dataclass
class Recipe:
    """How a file becomes a data set; the keys of the module docstring.

    format : name of the reader, None to detect it; reader : its options. part : which table of a
    file with several (number or label). kind : of the data set.
    """

    kind: str
    columns: dict = field(default_factory=dict)
    format: str | None = None
    reader: dict = field(default_factory=dict)
    part: int | str | None = None
    units: dict = field(default_factory=dict)
    steps: list = field(default_factory=list)
    options: dict = field(default_factory=dict)
    match: dict = field(default_factory=dict)
    title: str = ""
    description: str = ""

    def __post_init__(self):
        _class(self.kind)
        for name, kind in (("columns", dict), ("reader", dict), ("units", dict), ("steps", list),
                           ("options", dict), ("match", dict)):
            if not isinstance(getattr(self, name), kind):
                raise ValueError(f"recipe: {name!r} must be {'a list' if kind is list else 'an object'}")
        for arg, names in self.columns.items():
            names = names if isinstance(names, list) else [names]
            if not names or not all(isinstance(n, str) for n in names):
                raise ValueError(f"recipe: columns[{arg!r}] must be a column name or a list of names")
        known = steps()
        for i, entry in enumerate(self.steps, 1):
            if not (isinstance(entry, Mapping) and isinstance(entry.get("step"), str)
                    and entry["step"] in known):
                raise ValueError(f"recipe: step {i} needs \"step\": one of {', '.join(known)}")
            accepted = list(inspect.signature(known[entry["step"]]).parameters)[1:]
            if unknown := set(entry) - {"step", *accepted}:
                raise ValueError(f"recipe: the step {entry['step']!r} has no option "
                                 f"{', '.join(sorted(unknown))}; it has {', '.join(accepted)}")

    # ------------------------------------------------------------ files
    def to_dict(self) -> dict:
        """The JSON object; empty entries are left out."""
        out = {"recipe": VERSION}
        for f in fields(self):
            value = getattr(self, f.name)
            if value not in (None, "", {}, []):
                out[f.name] = json.loads(json.dumps(value))           # a copy, and JSON-safe
        return out

    @classmethod
    def from_dict(cls, data: Mapping) -> Recipe:
        if not isinstance(data, Mapping):
            raise ValueError("a recipe is a JSON object")
        data = dict(data)
        if (version := data.pop("recipe", VERSION)) != VERSION:
            raise ValueError(f"recipe version {version!r} is not supported; this starkfield reads "
                             f"version {VERSION}")
        if unknown := set(data) - {f.name for f in fields(cls)}:
            raise ValueError(f"unknown keys of a recipe: {', '.join(sorted(unknown))}")
        if "kind" not in data:
            raise ValueError("a recipe needs \"kind\", e.g. \"magnetization\"")
        return cls(**data)

    def save(self, path: str | Path, overwrite: bool = False) -> None:
        """Write the recipe as JSON; an existing file is kept unless ``overwrite``."""
        with replacing(path, overwrite) as part:
            part.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False,
                                       allow_nan=False) + "\n", encoding="utf-8", newline="\n")

    @classmethod
    def load(cls, name: str | Path, project: str | Path | None = None) -> Recipe:
        """A recipe by file name (``*.json``) or by the name under which it is kept: beside the
        project (folder ``project``, or its subfolder ``recipes``), in :func:`user_folder`, or
        among the examples of the package."""
        path = Path(name)
        if not (str(name).endswith(".json") or len(path.parts) > 1):
            known = library(project)
            if str(name) not in known:
                raise ValueError(f"there is no recipe {str(name)!r}; there are: "
                                 f"{', '.join(known) or 'none'}. A recipe file is named with its "
                                 ".json ending")
            path = known[str(name)]
        try:
            return cls.from_dict(json.loads(path.read_text(encoding="utf-8-sig"),
                                            object_pairs_hook=_unique, parse_constant=_no_constant))
        except RecursionError:
            raise ValueError(f"{path.name}: lists or objects are nested too deeply") from None
        except ValueError as error:
            raise ValueError(f"{path.name}: {error}") from None

    # ------------------------------------------------------------ values given per file
    def asks(self) -> list[str]:
        """Names of the values that must be given per file ("ask:NAME")."""
        return _placeholders([self.steps, self.options, self.reader, self.units], "ask:")

    def optional(self) -> list[str]:
        """Names of the values that may be given per file ("ask?:NAME")."""
        return _placeholders([self.steps, self.options, self.reader, self.units], "ask?:")

    def filled(self, **values) -> Recipe:
        """A copy with "ask:NAME" and "ask?:NAME" replaced; a name that is not asked for becomes
        an option of the data set (``direction="z"``, ``sigma=0.01``). Three kinds of name say
        where else a value goes: ``units.COLUMN`` (the unit of a column), ``STEP.OPTION`` (of the
        steps of that name that lack it, e.g. ``diamagnetic.field``) and ``part`` (which table of
        the file)."""
        asked = {*self.asks(), *self.optional()}

        def one(text):
            head, colon, name = text.partition(":")
            return values[name] if colon and head in ("ask", "ask?") and name in values else text
        steps_, units = _walk(self.steps, one), _walk(self.units, one)
        options, part = _walk(self.options, one), self.part
        for key, value in values.items():
            head, dot, name = key.partition(".")
            if key in asked and key not in _ZEROS_OPTIONS:
                continue
            if dot and head == "units":
                units[name] = value
            elif dot and head in steps():
                steps_ = _with_option(steps_, head, name, value)
            elif key == "part":
                part = value
            else:                                           # zeros: for every step, see _run
                options[key] = value
        return replace(self, steps=steps_, reader=_walk(self.reader, one), units=units,
                       options=options, part=part)

    def header_says(self, path: str | Path, meta: Mapping | None = None) -> str:
        """What the header of a MultiVu file states for values that are asked and not given, as a
        sentence with the units of the header, or "". It is never used by itself."""
        asked = {*self.asks(), *self.optional()}
        wanted = [(key, name, unit) for key, name, unit in _IN_HEADER if name in asked]
        if not wanted:
            return ""
        if meta is None:
            try:
                meta = read_all(path, self.format, **self.reader)[0].meta
            except (OSError, ValueError, TypeError, ImportError):
                return ""                   # the refusal that asks says enough
        found = [(key, meta[key], name, unit) for key, name, unit in wanted
                 if isinstance(meta.get(key), float) and 0 < meta[key] < math.inf]
        if not found:
            return ""
        lines = meta.get("INFO", [])

        def stated(key):             # "13.7,MASS:Sample Mass (mg)"; the magnetometers state none
            units = (re.search(rf",{key}:.*\(([^()]*)\)$", line) for line in lines)
            return next((m[1] for m in units if m), "no unit stated")
        molar = [s for s in self.steps if s["step"] == "molar"]
        mass_unit = molar[0].get("mass_unit", "mg") if molar else "mg"
        said = " and ".join(f"{key} = {value:.10g} ({stated(key)})" for key, value, _, _ in found)
        return ("The header of the file has "
                + said
                + ". Nothing is used unless you give it; this recipe takes "
                + " and ".join(f"{name} in {mass_unit if name == 'mass' else unit}"
                               for _, _, name, unit in found) + ".")

    def _complete(self) -> Recipe:
        """Without the optional values that were not given; refused if a needed one is missing."""
        if missing := self.asks():
            listed = "; ".join(f"{n} ({_meaning(n)})" if _meaning(n) else n for n in missing)
            asked = [o for n in missing
                     for o in offer(n, _ANSWERS.get(n, {None: _meaning(n) or n}))]
            raise Question(f"this recipe needs for each file: {listed}. Give "
                           f"{' '.join(f'{n}=...' for n in missing)} (after the recipe in a "
                           "[data] line, with --set on the command line, or recipe.filled(...) "
                           "in Python)", asked)

        def drop(value):
            if isinstance(value, Mapping):
                return {k: drop(v) for k, v in value.items()
                        if not (isinstance(v, str) and v.startswith("ask?:"))}
            return value
        return replace(self, steps=[drop(s) for s in self.steps], options=drop(self.options),
                       reader=drop(self.reader), units=drop(self.units))

    def _read_files(self, path: str | Path, folder: str | Path | None = None
                    ) -> list[list[Path]]:
        """The files that are read for data: ``path`` and the file of every step ``subtract``,
        each followed by the other files of a Bruker pair."""
        path = Path(path)
        folder = Path(folder) if folder else path.parent
        names = [str(s["file"]) for s in self.steps if s.get("step") == "subtract" and "file" in s]
        out = []
        for file in [path, *(folder / n.removeprefix("file:") for n in names
                             if not n.startswith(("ask:", "ask?:")))]:
            group = [file]
            for suffixes in ((".dsc", ".dta", ".xgf", ".ygf"), (".par", ".spc")):
                if file.suffix.lower() in suffixes:
                    group += [p for p in sorted(file.parent.glob("*")) if p != file
                              and p.stem == file.stem and p.suffix.lower() in suffixes]
            out.append(group)
        return out

    def _also_open(self, asked: Question, path: Path, folder: Path) -> Question:
        """``asked`` with what the file itself leaves open besides: a unit that nothing states,
        points 0 +- 0. One call then names all that is needed."""
        try:
            table = self.read(path, folder)
            first = self._columns(table, False)
        except (OSError, ValueError, TypeError, KeyError, ImportError):
            return asked
        have = {o["name"] for o in asked.options}
        more = {}                                          # name -> (options, what it is)
        for key, unit in self.units.items():
            name = first.get(key[1:]) if key.startswith("@") else None
            ask = str(unit).removeprefix("ask?:")
            if ask != str(unit) and name in table.columns and not canonical(table.units[name]):
                choices = _choices(arguments(self.kind).get(key[1:]), self.options)
                more[ask] = (offer(ask, {u: f"column {name!r} is in {u}" for u in choices}),
                             f"the unit of column {name!r}")
        y = first.get(_KINDS[self.kind].y) if self.kind in _KINDS else None
        sigma = first.get("sigma")
        if "ask?:zeros" in _strings(self.steps) and y in table.columns and sigma in table.columns:
            if count := int(((table.columns[y] == 0) & (table.columns[sigma] == 0)).sum()):
                answers = {a: m for a, m in _ANSWERS["zeros"].items()
                           if a != "detectors" or "detector" in table.pixels}
                more["zeros"] = (offer("zeros", answers),
                                 f"what the {count} points 0 +- 0 of the file are")
        if not (more := {n: v for n, v in more.items() if n not in have}):
            return asked
        listed = ", ".join(f"{n} ({what})" for n, (_, what) in more.items())
        return Question(f"{str(asked).rstrip('.')}. The file also leaves open: {listed}; give "
                        "them in the same call.",
                        [*asked.options, *(o for found, _ in more.values() for o in found)])

    def data_files(self, path: str | Path, folder: str | Path | None = None) -> list[Path]:
        """Files beside ``path`` that the data set is made from: the second file of a Bruker
        pair, background files and other "file:" values."""
        path = Path(path)
        folder = Path(folder) if folder else path.parent
        out = [p for group in self._read_files(path, folder) for p in group]
        out += [folder / s[5:] for s in _strings([self.reader, self.steps, self.options])
                if s.startswith("file:")]
        return [p for p in dict.fromkeys(out) if p != path]

    def matches(self, path: str | Path, meta: Mapping | None = None) -> bool:
        """Do extension, format and header of the file agree with ``match``?"""
        if not self.match:
            return False
        if (wanted := self.match.get("format")) and wanted not in detect(path):
            return False
        extension = self.match.get("extension")
        if extension:
            extensions = [extension] if isinstance(extension, str) else extension
            if Path(path).suffix.lower() not in [str(e).lower() for e in extensions]:
                return False
        header = self.match.get("header", {})
        if header and meta is None:
            meta = read_all(path, self.format, **self.reader)[0].meta
        return all(str(v).lower() in str(meta.get(k, "")).lower() if k in meta else False
                   for k, v in header.items())

    # ------------------------------------------------------------ applying
    def read(self, path: str | Path, folder: str | Path | None = None) -> Table:
        """The table of the file, before any step, with the declared units."""
        path = Path(path)
        folder = Path(folder) if folder else path.parent
        try:
            table = read(path, self.format, self.part, **_walk(self.reader, lambda s: (
                str(folder / s[5:]) if s.startswith("file:") else s)))
        except OSError as error:                        # e.g. the .phx file is not there
            raise ValueError(f"{path.name}: {error.strerror or error}: "
                             f"{error.filename or ''}") from None
        except TypeError as error:
            if {"ei", "detectors"} & set(self.reader) and "nxspe" in detect(path):
                raise ValueError(f"{path.name}: an NXspe file holds its detector angles and its "
                                 "incident energy: leave out detectors and Ei") from None
            raise ValueError(f"{path.name}: the reader does not take these options ({error})"
                             ) from None
        table = copy_table(table)
        table.meta["_stated"] = [name for name, unit in table.units.items() if unit]
        for name, unit in self.units.items():
            if name.startswith("@"):                    # needs the columns: see _run
                continue
            said = canonical(table.units.get(name, ""))
            _steps._values(table, name)
            refines = said == "nm" and canonical(unit) == "nm_air"
            if said and said != canonical(unit) and not refines:
                raise ValueError(f"{path.name}: the file says column {name!r} is in {said!r}, the "
                                 f"recipe says {unit!r}. Correct the recipe; a wrong unit in the "
                                 "file is set right by the step scale with factor 1 and unit=")
            table.units[name] = unit
        return table

    def _columns(self, table: Table, must: bool) -> dict[str, str]:
        """{argument: column that is there}; with ``must``, every argument needs one."""
        out = {}
        ignored = _ignored(self.options.get("ignore"))
        for arg, names in self.columns.items():
            names = names if isinstance(names, list) else [names]
            there = [n for n in names if n in table.columns or n in table.text]
            present = [n for n in there if n not in ignored]
            if arg == "_monitor":                      # a monitor of zeros is not in use
                present = [n for n in present if n in table.columns
                           and np.any(np.nan_to_num(table.columns[n]))]
            if there and not present:
                if arg != "_monitor" and "" not in names and arg != "sigma":
                    raise ValueError(f"the recipe needs the column {there[0]!r} (for "
                                     f"{arg.lstrip('_')}), so it cannot be left out "
                                     f"(ignore={there[0]})")
                if arg == "_monitor" or ignored:
                    continue
            # of several names, one that holds values: MultiVu keeps empty columns
            found = [n for n in present if n in table.text
                     or np.isfinite(table.columns[n]).any()] or present
            has = ", ".join([*table.columns, *table.text][:40])
            if found:
                out[arg] = found[0]
            elif must and "?" in names:
                raise ValueError(f"the recipe has no column for {arg!r} yet (\"?\"): write the "
                                 f"name of one under columns. The file has: {has}. The recipe's "
                                 "description says why none was proposed")
            elif must and "" not in names:
                hint = (" For Q give, for an SPE file, detectors=file:NAME.phx (its detector "
                        "angles) and Ei=; for an NXspe file, geometry=direct."
                        if arg == "_Q" and table.format in ("nxspe", "isis-spe") else "")
                raise ValueError(f"no column {' or '.join(map(repr, names))} for {arg!r}; the "
                                 f"file has: {has}. 'starkfield recipe new FILE --kind "
                                 f"{self.kind}' starts a recipe for this file.{hint}")
        return out

    def _run(self, path: Path, folder: Path):
        """(label, table) after reading and after each step."""
        try:
            recipe = self._complete()
        except ValueError as error:
            if isinstance(error, Question):
                error = self._also_open(error, path, folder)
            said = self.header_says(path)
            if said:
                joiner = " " if str(error).endswith(".") else ". "
                raise ValueError(f"{error}{joiner}{said}") from error
            raise error from None
        table = recipe.read(path, folder)
        first = recipe._columns(table, False)
        if table.format == "ill-tas" and "EN" in table.units:            # "UN=THZ", "UN=MEV"
            table.units["EN"] = {"mev": "meV", "thz": "THz"}.get(table.units["EN"].lower(),
                                                                 table.units["EN"])
        for key, unit in self.units.items():                # "@arg": the column taken for arg
            if not (key.startswith("@") and (name := first.get(key[1:])) in table.columns):
                continue
            said, ask = canonical(table.units[name]), str(unit).removeprefix("ask?:")
            given = not str(unit).startswith("ask?:")
            if given and said and said != canonical(unit) and (said, canonical(unit)) != ("nm", "nm_air"):
                stated = "field_unit" if key in ("@B", "@fields") else f"{key[1:]}_unit"
                raise ValueError(f"{path.name}: the file says column {name!r} is in {said!r}, not "
                                 f"{unit!r}. The unit of the file holds: do not state another one "
                                 f"({stated}=...)")
            if given:
                table.units[name] = unit
            elif not said:
                quantity = arguments(self.kind).get(key[1:])
                usual = ("T or mT" if ask == "field_unit" else
                         "meV" if quantity == "transfer" else "meV, cm^-1 or nm")
                choices = _choices(quantity, self.options)
                raise self._also_open(Question(
                    f"{path.name}: the file states no unit for column {name!r}: give the unit it "
                    f"is in, e.g. {usual} ({ask}=...)", offer(
                        ask, {u: f"column {name!r} is in {u}" for u in choices})), path, folder)
        sigma, y = first.get("sigma"), first.get(_KINDS[self.kind].y if self.kind in _KINDS
                                                  else getattr(_class(self.kind), "recipe_y", ""))
        table.meta["_errors"] = {y: sigma} if sigma and y else {}
        table.meta["_fitted"] = y
        table.meta["_used"] = [n for a, n in first.items()
                               if not (self.kind == "lines" and a in _MAY_BE_EMPTY)]
        if sigma and y and y in table.columns:
            _steps._error_of(table, y)                  # its unit, before a step changes it
        yield "read", table
        ions = None
        known = steps()
        for key in ("Ei", "Ef"):                      # the kinematic range of a Q, E map
            try:
                table.meta[f"_{key}"] = float(recipe.options[key])
            except (KeyError, TypeError, ValueError):
                pass
        table.meta["_axes"] = {r: first[a] for r, a in (("Q", "_Q"), ("E", "energy")) if a in first}
        shared = {k: recipe.options[k] for k in _ZEROS_OPTIONS if k in recipe.options}
        takes = [inspect.signature(known[s["step"]]).parameters for s in recipe.steps]
        if unused := [k for k in shared if not any(k in t for t in takes)]:
            raise ValueError(f"{unused[0]} is for the steps that average, add or subtract (rebin, "
                             "average_repeats, subtract, baseline, shift, diamagnetic), and this "
                             "recipe has none that takes it: leave it out")
        for i, entry in enumerate(recipe.steps, 1):
            for key in shared.keys() & entry.keys():
                own = str(entry[key])
                if own != str(shared[key]) and not own.startswith(("ask:", "ask?:")):
                    raise ValueError(f"{key}={shared[key]} is given, but step {i} "
                                     f"({entry['step']}) of the recipe has {key}={own}: change it "
                                     "there")
        given = recipe.options.get("curve", "")
        given = given if isinstance(given, list | tuple) else str(given).split(",")
        answers = [w for v in given if (w := str(v).strip())]

        def one_curve(table):
            return _curves.one_curve(table, self.kind, recipe._columns(table, False),
                                     recipe.options, answers,
                                     _ignored(recipe.options.get("ignore")))

        # a mean or a fit over the rows of a map hides it, so it is looked for before the first
        # step that does one, and at the end
        averaged = next((i for i, s in enumerate(recipe.steps, 1)
                         if s["step"] in ("rebin", "average_repeats", "baseline")), 0)
        for i, entry in enumerate(recipe.steps, 1):
            where = f"step {i} ({entry['step']})"
            if i == averaged and (cut := one_curve(table)) is not table:
                yield "curve", (table := cut)
            try:
                options = _named({k: v for k, v in entry.items() if k != "step"}, first)
            except ValueError:
                recipe._columns(table, True)            # names the column that is missing
                raise
            if entry["step"] == "subtract" and not str(options.get("file", "")).startswith("file:"):
                options["file"] = f"file:{options.get('file', '')}"
            options = _resolve(options, table, folder)
            takes = inspect.signature(known[entry["step"]]).parameters
            options |= {k: v for k, v in shared.items() if k in takes and k not in options}
            _check_numbers(known[entry["step"]], options, where)
            if entry["step"] == "molar":
                ions = options.get("ions")
            if entry["step"] == "diamagnetic":
                per = 1e6 / (4 * math.pi) if canonical(options.get("chi0_unit", "")) == "m^3/mol" else 1
                chi0 = options.get("chi0")
                if chi0 is not None and chi0 > 0:
                    raise ValueError(f"{where}: chi0 = {chi0:g} {options.get('chi0_unit')}: a "
                                     "diamagnetic susceptibility is negative; 0 for none")
                if chi0 is not None and ions and abs(chi0 * per * ions) > 0.01:
                    raise ValueError(f"{where}: chi0 = {chi0:g} {options.get('chi0_unit')} per mole "
                                     f"of magnetic ion is {chi0 * per * ions:g} emu/mol of formula "
                                     "units, more than diamagnetism gives (0.01 at most): was "
                                     "a value listed in 1e-6 emu/mol typed as it stands?")
            try:
                table = known[entry["step"]](table, **options)
            except TypeError as error:
                raise ValueError(f"{where}: a value is missing or of the wrong type ({error})"
                                 ) from None
            except ValueError as error:              # "give mass": name what the header has
                said = self.header_says(path) if entry["step"] == "molar" else ""
                if not said:
                    raise
                raise ValueError(f"{error}. {said}") from None
            yield f"step {i}: {entry['step']}", table
        if (cut := one_curve(table)) is not table:
            yield "curve", (table := cut)
        if answers and answers != ["together"]:
            raise ValueError(f"curve={','.join(answers)} picks one curve of a file that holds "
                             "several, and no further second axis is found here: leave it out")

    def preview(self, path: str | Path, folder: str | Path | None = None
                ) -> list[tuple[str, Table]]:
        """[(label, table)] after reading and after every step, without making the data set."""
        path = Path(path)
        return [(label, copy_table(table)) for label, table in
                self._run(path, Path(folder) if folder else path.parent)]

    def apply(self, path: str | Path, folder: str | Path | None = None,
              name: str | None = None) -> DataSet:
        """The data set of the file.

        name : of the data set (default: that of the kind). The result carries ``history``, what
        was done to the data, in plain sentences, and ``units`` of its columns.
        """
        path = Path(path)
        folder = Path(folder) if folder else path.parent
        for label, table in self._run(path, folder):
            if label == "read":
                said = list(table.notes)
                raw = copy_table(table)
        history = [f"read {path.name} (format {table.format}"
                   + (f", part {table.label!r}" if table.label else "") + ")"]
        history += table.notes[len(said):]
        recipe = self._complete()
        table, left_out = recipe._weighted(table, first=recipe._columns(table, True))
        history += left_out
        history += recipe._unused(raw, recipe._columns(raw, False))
        read_so: list[str] = []
        if self.kind == "lines":
            mapped = recipe._columns(table, True)
            table, skipped, read_so = _empty_cells(table, mapped, self.options)
            recipe = replace(recipe, columns={a: n for a, n in recipe.columns.items()
                                              if a not in skipped})
            history += read_so
        arguments_, units = recipe._arguments(table, folder, history)
        if name is not None:
            arguments_["name"] = name
        cls = _class(self.kind)
        takes = _parameters(cls)
        if unknown := [a for a in arguments_ if a not in takes]:
            raise ValueError(f"{self.kind} has no argument {', '.join(unknown)}; it takes "
                             f"{', '.join(list(takes)[1:])}")
        if missing := [a for a, p in takes.items() if a != "self" and p.default is p.empty
                       and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD) and a not in arguments_]:
            raise ValueError(f"{self.kind} needs {', '.join(missing)}: name the column that holds "
                             "it, or give the value (columns or options of the recipe; a value may "
                             "be a number, \"meta:KEY\", \"column:NAME\" or \"ask:NAME\")")
        try:
            data = cls(**arguments_)
        except TypeError as error:
            raise ValueError(f"{self.kind}: {error}") from None
        data.history = history
        data.units = units
        if self.kind == "optical-spectrum":
            data.unit_stated = recipe._columns(raw, False).get("energy") in raw.meta["_stated"]
        data.assumed = _assumed(self.kind, arguments_, {e["step"] for e in self.steps})
        if any("already multiplied by ki/kf" in line for line in history):
            data.assumed = [a for a in data.assumed if "no Ei given" not in a]
            data.notes = [n.replace("no Ei, so no factor k_f/k_i.", "the intensities are already "
                                    "multiplied by k_i/k_f, so the model has no factor k_f/k_i.")
                          for n in data.notes]
        if "sigma" in units and not units["sigma"] and units.get("y"):
            data.assumed.append("the column of errors states no unit: taken in that of the data")
        data.assumed += read_so
        data.notes += [f"{data.name}: {note}"
                       for note in [*table.meta.get("_tell", []), *read_so, *left_out]]
        data.notes += [f"{data.name}: {path.name}: {note}" for note in said]
        return data

    def _unused(self, table: Table, first: dict) -> list[str]:
        """What ``ignore`` does and which columns of the file are not used. Refused if one is a
        magnetic field and none is taken, or holds the errors of the fitted quantity (not for a
        MultiVu file, whose many columns of the instrument's errors are only named)."""
        ignored = _ignored(self.options.get("ignore"))
        everything = [*table.columns, *table.text]
        if unknown := [n for n in ignored if n not in everything]:
            raise ValueError(f"ignore={unknown[0]}: the file has no column of that name; it has: "
                             f"{', '.join(everything[:40])}")
        named = {s.removeprefix("column:").removeprefix("range:")
                 for s in _strings([self.steps,
                                    {k: v for k, v in self.options.items() if k != "ignore"}])}
        if held := [n for n in ignored if n in named]:
            raise ValueError(f"ignore={held[0]}: the recipe works with that column, so it cannot "
                             "be left out")
        out = []
        for name in ignored:
            for arg, names in self.columns.items():
                if name not in (names if isinstance(names, list) else [names]):
                    continue
                if arg in first:
                    then = f"{arg.lstrip('_')} is taken from {first[arg]!r}"
                elif arg == "sigma":
                    then = "its errors are not taken; sigma is estimated from the residuals"
                elif arg == "_monitor":
                    then = "the counts are not divided by the monitor"
                elif arg == "B":
                    then = "the data are taken as measured without a field"
                else:
                    then = f"{arg} is not taken"
                out.append(f"ignore={name}: {then}")
        monitors = self.columns.get("_monitor", [])
        if "_monitor" not in first and set(monitors) & set(table.columns) - set(ignored):
            out.append("the monitor is 0 throughout: the counts are not normalised")

        used = [n for n in everything if n in {*first.values(), *named}]
        left = [n for n in everything if n not in used
                and (n in table.text or np.isfinite(table.columns[n]).any())]
        has_field = ({"B", "field"} & set(self.options) or any(
            a in ("B", "fields", "_H") for a in first)
            or any(canonical(table.units.get(n, "")) in _FIELD_UNITS for n in used))
        argument = (_KINDS[self.kind].y if self.kind in _KINDS
                    else getattr(_class(self.kind), "recipe_y", ""))
        fitted = first.get(argument, "")
        for name in left:
            if name in ignored:
                continue
            unit = canonical(table.units.get(name, ""))
            field_like = unit in _FIELD_UNITS or (
                self.kind == "lines" and not unit
                and "".join(re.findall(r"[a-z0-9]+", name.lower())) in _FIELD_NAMES)
            is_field = field_like and not set(re.findall(r"[a-z]+", name.lower())) & _ERROR_WORDS
            if not has_field and is_field and np.any(
                    np.nan_to_num(table.columns.get(name, np.ones(1)))):
                if "B" in self.columns:
                    how = "rename its header to field"
                else:
                    how = ("take a recipe that has a field: for line positions, zeeman_lines"
                           if self.kind == "lines" else "take a recipe that has a field")
                raise ValueError(f"column {name!r} is a magnetic field that this recipe does not "
                                 "use, so the data would be taken as measured without it. If it "
                                 f"is the field of the measurement, {how}; if it does not "
                                 f"matter, leave the column out (ignore={name})")
            if (table.format != "quantum-design" and "sigma" not in self.options and argument
                    and _is_error(name, unit, fitted, canonical(table.units.get(fitted, "")),
                                  argument)):
                if "sigma" in first:
                    how = f"the errors are taken from {first['sigma']!r} already"
                elif "sigma" in self.columns:
                    how = "if it holds them, rename its header to error"
                else:
                    how = "if it holds them, map it as sigma in the recipe"
                raise ValueError(f"column {name!r} looks like the errors of the data that are "
                                 f"fitted and is not used: {how}; or leave the column out "
                                 f"(ignore={name})")
        return out + ([f"not used: {', '.join(left)}"] if left else [])

    def _weighted(self, table: Table, first: dict) -> tuple[Table, list[str]]:
        """Without the rows whose sigma is 0 or less, which have no usable weight; and the
        sentence that says so. The level at zero energy stays: it is the zero of the energies."""
        name = first.get("sigma")
        if name not in table.columns:
            return table, []
        gone = table.columns[name] <= 0
        if self.kind == "levels" and first.get("levels") in table.columns:
            gone &= table.columns[first["levels"]] != 0
        if not gone.any():
            return table, []
        if gone.all():
            raise ValueError("every point has a sigma of 0 or less, so none has a weight; leave "
                             "sigma out of the columns and it is estimated from the residuals")
        said = f"{int(gone.sum())} points with a sigma of 0 or less left out (no usable weight)"
        counts = first.get("intensity")
        if counts in table.columns and (empty := int((gone & (table.columns[counts] == 0)).sum())):
            said += (f"; the intensity of {empty} of them is 0: if these are counts, leaving them "
                     "out puts the data too high where counts are few")
        table = copy_table(table)
        _steps.keep_rows(table, ~gone)
        return table, [said]

    def _arguments(self, table: Table, folder: Path, history: list) -> tuple[dict, dict]:
        """(constructor arguments, {argument: unit of its column})."""
        spec = _KINDS.get(self.kind)
        quantities = arguments(self.kind)
        columns = self._columns(table, True)
        options = {}
        for key, value in _named(self.options, columns).items():
            try:
                options[key] = _resolve(value, table, folder)
            except ValueError as error:
                if not str(value).startswith("meta:"):
                    raise
                raise ValueError(f"{error}: type it in for this file ({key}=...)") from None
            if isinstance(value, str) and value.startswith("column:"):
                unit = canonical(table.units[value[7:]])
                if key == "field" and "field_unit" not in self.options and unit in TESLA:
                    options["field_unit"] = unit
                if key == "T" and unit != "K":
                    raise ValueError(f"T from column {value[7:]!r} needs that column in K, not "
                                     f"{unit or 'no unit'!r}")
            if isinstance(value, str) and value.startswith(_REFERENCE):
                history.append(f"{key} = {options[key]} (from {value})")
            elif key != "name" and "ask?:" not in str(value):      # not given: not said
                history.append(f"{key} = {value} (stated in the recipe)")
        options.pop("ignore", None)                          # see _unused
        options.pop("curve", None)                           # see _run
        for key in _ZEROS_OPTIONS:                           # for the steps, see _run
            options.pop(key, None)
        ki_over_kf = options.pop("ki_over_kf", None) if self.kind == "neutron-spectrum" else None
        if plane := options.get("plane"):
            absent = sum(str(p).startswith("ask?:") for p in plane)
            if absent == 2:
                del options["plane"]
            elif absent:
                raise ValueError("the field turns in a plane: give both its direction at angle 0 "
                                 "and at 90 degrees (at_0=..., at_90=...)")
            elif "angle" not in columns:
                raise ValueError("the directions of the field at 0 and 90 degrees go with a column "
                                 "of angles (angle, in deg), and this file has none: leave them "
                                 "out (at_0=..., at_90=...)")
        for key in ("direction", "directions", "plane"):
            if key in options:
                value = options[key]
                options[key] = ([_axis(v) for v in value] if isinstance(value, list)
                                and any(isinstance(v, str) for v in value) else _axis(value))
        percent = _percent(options, self.kind)
        _check_numbers(_class(self.kind).__init__, options, self.kind)
        args: dict = dict(options)
        units: dict = {}
        y = spec.y if spec else getattr(_class(self.kind), "recipe_y", None)
        for arg, name in columns.items():
            if arg.startswith("_"):                          # a column for the steps only
                continue
            if arg in options:
                raise ValueError(f"{arg!r} is given twice, as a column and as a value: keep one "
                                 "of them (columns or options of the recipe)")
            if name in table.text:
                if quantities.get(arg) != "text" and spec:
                    raise ValueError(f"column {name!r} for {arg!r} holds words, not numbers")
                args[arg] = list(table.text[name])
                continue
            if quantities.get(arg) == "text" and self.kind == "lines" \
                    and not np.isfinite(table.columns[name]).any():
                args[arg] = [""] * len(table)          # a column left empty
                continue
            values = table.columns[name]
            if (bad := int((~np.isfinite(values)).sum())):
                raise ValueError(f"column {name!r} has {bad} missing values among {len(values)}: "
                                 "add the step {\"step\": \"drop_missing\"}")
            args[arg] = values.copy()
            unit = canonical(table.units[name])
            history.append(f"{arg} = column {name!r}" + (f" in {unit}" if unit else ""))
            if (arg == "chi" and options.get("quantity") == "inverse" and unit == "emu/mol"
                    and any(s["step"] == "susceptibility" for s in self.steps)):
                if np.any(values == 0):
                    raise ValueError(f"1/chi: chi is 0 in some rows of column {name!r}: leave "
                                     "them out, or fit chi itself (quantity=chi)")
                args[arg], unit = 1 / values, "mol/emu"
                history.append("chi turned into 1/chi (mol/emu)")
            units[arg] = unit
            if arg == "sigma":
                continue
            quantity = quantities.get(arg)
            if spec is None:                                 # a kind of a laboratory
                if quantity not in (None, "", "any", "text") and unit != canonical(quantity):
                    raise ValueError(f"column {name!r} is in {unit or 'no unit'!r}; {self.kind} "
                                     f"takes {arg!r} in {quantity}. Convert it with a step, or, "
                                     "where the file states no unit, give it (units=...)")
                continue
            if self.kind == "neutron-spectrum" and arg == "intensity":
                continue
            table_ = (_CHI.get(options.get("quantity", "chi")) if quantity == "chi"
                      else _UNITS.get(quantity))
            if table_ is None:                              # "any", "text" or unknown
                continue
            if unit not in table_:
                if quantity == "chi" and unit in _CHI["inverse"] \
                        and options.get("quantity", "chi") == "chi":
                    raise ValueError(f"column {name!r} holds 1/chi ({unit}), but chi is what is "
                                     "expected: say that the column holds 1/chi (quantity=inverse)")
                said = f"is in {unit!r}" if unit else "has no unit"
                text = (
                    f"column {name!r} for {arg!r} {said}; {self.kind} takes "
                    f"{', '.join(table_)}. " + _HINTS.get(unit, "If the file states no unit, "
                                                          "give it; otherwise convert the numbers "
                                                          "with a step (units=...)"))
                if unit:
                    raise ValueError(text)
                raise Question(f"{text} (units.{name}=UNIT with --set or in a [data] line)",
                               offer(f"units.{name}", {u: f"column {name!r} is in {u}"
                                                       for u in table_}))
            keyword = spec.unit.get(arg)
            if keyword:
                told = table_[unit]
                if options.get(keyword, told) != told:
                    raise ValueError(f"the unit {options[keyword]!r} was stated, but the file "
                                     f"says column {name!r} is in {unit!r}; the unit of the file "
                                     f"holds, so leave the option out ({keyword}=...)")
                args[keyword] = told
        if y == "chi" and units.get(y) == "mol/emu" and units.get("sigma") == "emu/mol":
            args["sigma"], units["sigma"] = args["sigma"] * args[y] ** 2, "mol/emu"
        if "sigma" in columns and y in units and units["sigma"] not in ("", units[y]):
            raise ValueError(f"the sigma column is in {units['sigma']!r} and the data in "
                             f"{units[y] or 'no unit'!r}")
        if percent is not None:
            if "sigma" in args:
                raise ValueError("'sigma' is given twice, as a column and as a value: keep one "
                                 "of them (columns or options of the recipe)")
            what = f"column {columns[y]!r}" if y in columns else repr(y)
            args["sigma"] = _of_each_value(percent, args[y], what)
            history.append(f"errors: {100 * percent:g}% of each value after the steps, a value "
                           "below 1 % of the largest taken as 1 % of it")
            _of_which_value(table, self.steps)
        if "sigma" not in args:
            history.append("no sigma given: it is estimated from the residuals of this data set")
        if self.kind == "neutron-spectrum":
            _neutron(args, ki_over_kf, table, columns, history)
        if args.get("frequency") is not None and self.kind in ("epr-spectrum", "resonance-fields") \
                and not 0 < float(args["frequency"]) < 1000:
            raise ValueError(f"the microwave frequency is in GHz, got {args['frequency']:g}: "
                             "type it in GHz, e.g. 9.5 (frequency=...)")
        if spec and "directions" in spec.columns:
            if "directions" in columns and isinstance(args.get("directions"), np.ndarray):
                raise ValueError(f"column {columns['directions']!r} holds numbers, not directions: "
                                 "write x, y, z or [0 0 1], or use columns nx, ny, nz")
            if isinstance(args.get("directions"), list):
                args["directions"] = [_axis(d) for d in args["directions"]]
            _directions(args, units)
        if self.kind == "levels":
            _levels(args)
        return args, {("y" if a == y else a): u for a, u in units.items() if a != "sigma"}


def _directions(args: dict, units: dict) -> None:
    """Directions of B from an angle in a plane, or from three columns of components."""
    parts = [n for n in ("nx", "ny", "nz") if n in args]
    if parts and len(parts) < 3:
        raise ValueError(f"a direction needs all of nx, ny, nz; there is only {', '.join(parts)}")
    given = [text for text, there in (("direction (column or value)", "directions" in args),
                                      ("nx, ny, nz", parts), ("an angle", "angle" in args))
             if there]
    if len(given) > 1:
        raise ValueError(f"the direction of the field is given more than once, by "
                         f"{' and by '.join(given)}: keep one of them")
    if "angle" in args:
        plane = args.pop("plane", None)
        if plane is None or len(plane) != 2:
            raise ValueError("an angle needs the directions of the field at 0 and at 90 degrees: "
                             "give both; in a recipe this is the option plane, e.g. "
                             "[\"z\", \"x\"] (at_0=..., at_90=...)")
        axes = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}
        a, b = (np.array(axes.get(p, p) if isinstance(p, str) else p, float) for p in plane)
        a = a / np.linalg.norm(a)
        b = b - (a @ b) * a
        if not np.linalg.norm(b) > 1e-6:
            raise ValueError("the two directions of the plane must not be parallel")
        b = b / np.linalg.norm(b)
        t = args.pop("angle")
        t = np.radians(t) if units.pop("angle") == "deg" else t
        args["directions"] = [list(np.cos(s) * a + np.sin(s) * b) for s in t]
    elif {"nx", "ny", "nz"} <= set(args):
        args["directions"] = [list(v) for v in zip(args.pop("nx"), args.pop("ny"), args.pop("nz"))]


def _levels(args: dict) -> None:
    """Levels(levels, sigma) takes one object per level for sigmas, irreps and multiplets."""
    extra = {k: args.pop(k) for k in ("irrep", "multiplet") if k in args}
    if np.ndim(args.get("sigma")):
        extra["sigma"] = args.pop("sigma")
    if extra:
        args["levels"] = [{"energy": float(e), **{k: ((float(v[i]) if v[i] > 0 else None)
                                                      if k == "sigma" else v[i] or None)
                                                  for k, v in extra.items()}}
                          for i, e in enumerate(args["levels"])]
        if "sigma" in extra:
            args["sigma"] = float(np.median(extra["sigma"][extra["sigma"] > 0]))


def _unique(pairs: list) -> dict:
    out: dict = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"{key!r} is given twice")
        out[key] = value
    return out


def _no_constant(word: str):
    raise ValueError(f"{word} is not allowed")


# ---------------------------------------------------------------- the library of a laboratory

def user_folder() -> Path:
    """Where the recipes of a user are kept: the environment variable STARKFIELD_RECIPES, else
    %APPDATA%/starkfield/recipes (Windows), ~/Library/Application Support/starkfield/recipes
    (macOS) or $XDG_CONFIG_HOME/starkfield/recipes (else ~/.config)."""
    if own := os.environ.get("STARKFIELD_RECIPES"):
        return Path(own)
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "starkfield" / "recipes"


def library_folders(project: str | Path | None = None) -> list[Path]:
    """The folders that are searched, in this order. ``project`` : folder of the project file."""
    beside = [] if project is None else [Path(project), Path(project) / "recipes"]
    return [*beside, user_folder(), _SHIPPED]


def library(project: str | Path | None = None, broken: dict | None = None) -> dict[str, Path]:
    """{name: file} of all recipes; the first folder that has a name wins. JSON files without the
    key "recipe" are not recipes (a project file, for example). broken: gets {name: why} of the
    files that cannot be read."""
    out: dict[str, Path] = {}
    for folder in library_folders(project):
        for path in sorted(folder.glob("*.json")) if folder.is_dir() else ():
            try:
                if not path.stat().st_size:     # "... --json > FILE.json" makes it before the run
                    continue
                if path.stat().st_size < 1_000_000 and "recipe" in json.loads(
                        path.read_text(encoding="utf-8-sig")):
                    out.setdefault(path.stem, path)
            except (OSError, ValueError, TypeError, RecursionError) as error:
                log.warning("%s is not a readable recipe", path)
                if broken is not None:
                    broken.setdefault(path.stem, str(error))
    return out


def find(path: str | Path, project: str | Path | None = None) -> list[str]:
    """Names of the recipes of the library that are marked (``match``) for this file."""
    out = []
    for name, file in library(project).items():
        try:
            if Recipe.load(file).matches(path):
                out.append(name)
        except (ValueError, KeyError, ImportError) as error:
            log.info("recipe %s: %s", name, error)
    return out


# ---------------------------------------------------------------- a first recipe for a file

#: column names that files use for an argument, the likeliest first
_PREFERRED = {
    "B": ("magnetic field", "field"),
    "M": ("moment", "dc moment fixed ctr", "dc moment free ctr", "long moment", "magnetization"),
    "chi": ("susceptibility", "chi", "moment", "dc moment fixed ctr", "dc moment free ctr",
            "long moment"),
    "T": ("temperature", "sample temp", "t"),
    "C": ("samp hc", "heat capacity", "c"),
    "energy": ("wavenumber", "wavelength", "energy", "en", "e", "x"),
    "signal": ("absorbance", "absorption", "signal", "intensity", "counts"),
    "intensity": ("intensity", "cnts", "counts", "detector", "i"),
    "levels": ("level", "levels", "energy"),
    "values": ("g", "g value"),
}
#: moments and heat capacities of a whole sample, which the step molar converts
_SAMPLE = {"M": ("emu", "emu/g", "A m^2", "A m^2/kg"),
           "chi": ("emu", "emu/g", "A m^2", "A m^2/kg", "mu_B"),
           "C": ("J/K", "mJ/K", "uJ/K")}


def _pick(arg: str, candidates: list[str]) -> str | None:
    """The candidate with the likeliest name, or the only one."""
    for word in _PREFERRED.get(arg, ()):
        for name in candidates:
            if name.lower() == word:
                return name
    return candidates[0] if len(candidates) == 1 else None


def _proposed_part(path, format, reader, kind) -> int | str | None:
    """Of a file with several tables, the absorbance for an optical spectrum."""
    if kind != "optical-spectrum":
        return None
    tables = read_all(path, format, **reader)
    return next((t.label for t in tables[1:] if "absorb" in t.label.lower()), None)


def _wanted(arg: str, quantity: str, spec) -> tuple[str, ...] | None:
    """Units of a column that can serve as ``arg``; None where the unit does not matter."""
    if not spec:
        return None if quantity in ("any", "text") else (canonical(quantity),)
    units = _CHI["chi"] if quantity == "chi" else _UNITS.get(quantity)
    return None if units is None else (*units, *_SAMPLE.get(arg, ()))


def _propose_optical(table: Table, signal: str, options: dict, notes: list) -> None:
    """Absorption or emission: taken from the file where it says so, else asked."""
    said = f"{signal} {table.label} {table.units.get(signal, '')}".lower()
    if any(word in said for word in ("absorb", "absorpt", "transmi")):
        notes.append("taken as an absorption spectrum, by what the file calls it; the model has "
                     "peaks, so a transmittance must first be made an absorbance")
    else:
        options |= {"kind": "ask:kind", "upper": "ask?:upper"}
        notes.append(f"{signal!r} is not stated to be an absorbance: give kind=absorption or "
                     "kind=emission (for emission also upper=, the emitting multiplet)")


def _propose_momentum(table: Table, full: list, columns: dict, steps_: list, options: dict,
                      notes: list) -> None:
    """|Q| from the file or asked; a map is cropped and binned first, not pooled."""
    if columns.get("energy") == "?":                      # not a scan in energy: nothing to cut
        options["Q"] = "ask:Q"
        return
    position = next((n for n in full if n != columns.get("energy")
                     and (n.lower() in ("q", "|q|", "x", "angle")
                          or canonical(table.units[n]) == "1/angstrom")), None)
    is_q = position is not None and canonical(table.units[position]) == "1/angstrom"
    is_map = False
    if position:
        values = table.columns[position][np.isfinite(table.columns[position])]
        is_map = np.ptp(values) > 0.01 * abs(values.mean()) + 1e-6
    if is_map:
        name = "Q" if is_q else "angle" if position.lower() == "angle" else "x"
        columns["_Q"] = position
        steps_ += [{"step": "crop", "column": "@_Q", "low": f"ask:{name}_min",
                    "high": f"ask:{name}_max"},
                   {"step": "rebin", "x": "@energy", "width": "ask:E_step"}]
        options["Q"] = ["ask:Q_min", "ask:Q_max"] if is_q else "ask:Q"
        notes.append(f"the file is a map: column {position!r} takes {len(np.unique(values))} "
                     f"values, which are not pooled into one spectrum: give the range {name}_min, "
                     f"{name}_max to keep and the width E_step of the energy bins (meV)")
    elif is_q:
        columns["_Q"] = position
        options["Q"] = "column:@_Q"
        notes.append(f"proposed: |Q| from column {position!r}")
    else:
        options["Q"] = "ask:Q"
    if not is_q:
        notes.append("the file gives no |Q| in 1/angstrom: give Q=... (Q=0 only if you mean the "
                     "forward limit)")
        if {"h", "k", "l"} <= {n.lower().removeprefix("q") for n in full}:
            notes.append("it has h, k, l: |Q| = |h a* + k b* + l c*| needs the lattice, which is "
                         "not read from the file")


def propose(path: str | Path, kind: str, format: str | None = None, part=None,
            reader: Mapping | None = None) -> tuple[Recipe, list[str]]:
    """A first recipe for a file, to be checked and edited: (recipe, sentences on what was proposed
    and what is left to do). The sentences are also its ``description``. A column that cannot be
    told is "?"; values that differ from sample to sample are "ask:NAME"."""
    reader = dict(reader or {})
    part = _proposed_part(path, format, reader, kind) if part is None else part
    table = read(path, format, part, **reader)
    quantities = arguments(kind)
    spec = _KINDS.get(kind)
    full = [n for n, values in table.columns.items() if np.isfinite(values).any()]
    named = ", ".join(f"{n!r} [{table.units[n] or 'no unit'}]" for n in full[:20])
    columns: dict[str, str] = {}
    units: dict[str, str] = {}
    notes: list[str] = []
    steps_: list[dict] = []
    options: dict = {}
    spectrum = [n for n in full if n.lower() in ("intensity", "signal", "counts")]

    def take(arg: str, name: str, why: str) -> None:
        columns[arg] = name
        notes.append(f"proposed: {arg} = column {name!r} ({why})")

    def leave(arg: str, why: str) -> None:
        columns[arg] = "?"
        notes.append(f"{arg}: CHOOSE a column (replace \"?\"): {why}")

    for arg, quantity in quantities.items():
        accepted = _wanted(arg, quantity, spec)
        if kind == "resonance-fields" and spectrum and arg == "fields":
            leave(arg, f"this file is a spectrum ({spectrum[0]!r} against field), not a table of "
                       "resonance positions: read the positions off it first")
            continue
        if accepted is None:
            found = [n for n in full if n.lower() in _PREFERRED.get(arg, ())
                     and n not in columns.values()]
            if found:
                take(arg, _pick(arg, found) or found[0], "by its name")
            continue
        found = [n for n in full if canonical(table.units[n]) in accepted
                 and n not in columns.values()]
        chosen = _pick(arg, found)
        if chosen is None and arg == "energy":                       # a column without a unit
            bare = [n for n in full if not table.units[n] and n.lower() in _PREFERRED[arg]]
            if chosen := _pick(arg, bare):
                ask = re.sub(r"\W+", "_", chosen) + "_unit"
                units[chosen] = f"ask:{ask}"
                notes.append(f"the file states no unit for {chosen!r}: give {ask}=... (one of "
                             f"{', '.join(accepted)})")
        if chosen and arg == "energy" and kind != "lines":          # a list may hold one line
            values = table.columns[chosen][np.isfinite(table.columns[chosen])]
            if np.ptp(values) <= 1e-3 * abs(values.mean()) + 1e-9:
                units.pop(chosen, None)
                leave(arg, f"column {chosen!r} has one value only ({values[0]:g}): a spectrum needs "
                           "a scan in energy, this file is not one")
                continue
        if chosen:
            take(arg, chosen, "the only column in such a unit" if found == [chosen]
                 else "by its name" if not found
                 else "by its name among " + ", ".join(map(repr, found[:6])))
        elif kind == "lines" and arg != "energy":      # zero field needs no other column
            continue
        elif found:
            leave(arg, ", ".join(map(repr, found)))
        else:
            leave(arg, f"no column has a unit {', '.join(accepted)}; there are {named}. If the file "
                       "states no unit for a column, state it (units=...)")
    if spec and spec.y not in columns:
        rest = [n for n in full if n not in columns.values()]
        if chosen := _pick(spec.y, rest):
            take(spec.y, chosen, "by its name" if len(rest) > 1 else "the only other column")
        else:
            leave(spec.y, named)

    y = spec.y if spec else getattr(_class(kind), "recipe_y", None)
    measured = columns.get(y, "?")
    if measured != "?":
        for name in full:                       # a column of its errors, with values in it
            usable = (table.columns[name] > 0).mean() > 0.5
            usable &= canonical(table.units[name]) in ("", canonical(table.units[measured]))
            if name.lower() in (f"{measured.lower()} err", f"d{measured.lower()}", "error",
                                "sigma") and usable:
                take("sigma", name, "errors of the data")
                break
    unit = canonical(table.units.get(measured, ""))
    if unit in _SAMPLE.get(y or "", ()) and unit != "mu_B":
        weighed = unit not in ("emu/g", "A m^2/kg")
        step_ = {"step": "molar", "column": f"@{y}", "ions": "ask:ions",
                 "molar_mass": "ask:molar_mass"}
        if weighed:
            step_ |= {"mass": "ask:mass", "mass_unit": "mg"}
        steps_.append(step_ | ({"to": "mu_B"} if y == "M" else {}))
        notes.append(f"proposed: step molar, because {measured!r} in {unit} belongs to the whole "
                     "sample" + (" (mass in mg)" if weighed else ""))
    elif y == "C" and measured != "?":
        steps_.append({"step": "molar", "column": "@C", "ions": "ask:ions"})
    needs_field = y == "chi" and unit in _SAMPLE["chi"]
    if needs_field or (kind == "heat-capacity" and measured != "?"):
        fields_ = [n for n in full if canonical(table.units[n]) in TESLA]
        if chosen := _pick("B", fields_):
            columns["_H"] = chosen
            options["field"] = "column:@_H"
            notes.append(f"proposed: field of the measurement from column {chosen!r}")
            if needs_field:
                steps_.append({"step": "susceptibility", "column": "@chi", "field": "@_H"})
        elif needs_field:
            leave("_H", "chi = M/H needs the column of the field")
    if "energy" in columns and canonical(table.units.get(columns["energy"], "")) == "nm":
        steps_.append({"step": "air_to_vacuum", "column": "@energy", "medium": "ask:medium"})
        notes.append("proposed: step air_to_vacuum; give medium=air or medium=vacuum")
    if kind == "lines" and "B" in columns and "angle" not in columns:
        options["directions"] = "ask:direction"
        notes.append("give direction=x, y or z, the direction of the field (for a direction of "
                     "its own on every line, map a column to directions)")
    if kind == "optical-spectrum":
        _propose_optical(table, columns.get("signal", ""), options, notes)
    if kind == "neutron-spectrum":
        _propose_momentum(table, full, columns, steps_, options, notes)
    if kind == "heat-capacity":
        notes.append("no lattice term is proposed (qd_hc fits one, a low-temperature form): for "
                     "a solid add the option lattice = true")
    if any(np.isnan(table.columns[n]).any() for a, n in columns.items()
           if n in table.columns and not (kind == "lines" and a in _MAY_BE_EMPTY)):
        steps_.insert(0, {"step": "drop_missing"})
    takes = _parameters(_class(kind))
    options |= {a: f"ask:{a}" for a, p in takes.items()
                if a != "self" and p.default is p.empty and a not in columns and a not in options
                and a not in ("levels", "directions")
                and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)}
    match = {"extension": Path(path).suffix.lower()}
    if table.format in detect(path):
        match["format"] = table.format
    if "BYAPP" in table.meta:
        match["header"] = {"BYAPP": str(table.meta["BYAPP"]).split(",")[0]}
    recipe = Recipe(kind, columns, table.format, reader, part, units, steps_, options, match,
                    f"proposed: {kind} from a {table.format} file",
                    "PROPOSED by starkfield recipe new: check every line before use. "
                    + "; ".join(notes))
    return recipe, notes
