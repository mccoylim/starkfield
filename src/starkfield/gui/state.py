"""The open project of the desktop program, without any drawing: no Qt here.

The project is held as the JSON object of a problem file (:mod:`starkfield.io`), in cm^-1 and the
package convention. Every change makes a new object, which is read back by
:func:`~starkfield.io.parse_problem` before it is accepted: what the window shows can always be
saved, and ``starkfield fit`` on the saved file repeats the fit of the window.

>>> session = Session()
>>> session.new("neutron")
>>> session.problem().ion, session.problem().free[:2]
('Yb3+', ['B20', 'B40'])
>>> session.set_value("B20", 250.0)
>>> session.dirty, session.undo(), session.problem().parameters["B20"]
(True, True, None)
"""
from __future__ import annotations

import copy
import inspect
import json
import logging
import math
import re
import shlex
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .. import io
from .._steps import file_hash
from ..field import convert, unit_factor
from ..fit.data import _WARNED
from ..fit.result import _ZERO, chi2_text
from ..fit.datasets import kinds
from ..freeion import free_ion
from ..io import Problem, parse_problem, save_problem
from ..ion import Ion
from ..readers import read_all
from ..recipe import Recipe, canonical, find, propose, steps, user_folder
from ..symmetry import PointGroup
from .job import FitJob
from .names import KINDS, sentence

log = logging.getLogger(__name__)


def plain_search(search: Mapping) -> dict:
    """The settings of a search without those that are the default anyway."""
    return {k: v for k, v in search.items()
            if (k, v) not in (("method", "multistart"), ("seed", 0))}


def alike(result) -> str:
    """What is true of the solutions of a result with several, to be put after "... solutions"."""
    return ("cannot be told apart safely, because the model misses data" if result.misfit
            else "fit the data about equally well")


def no_rounding(energy: float) -> float:
    """An energy in cm^-1 (a difference, an rms) as 0 where it is only rounding."""
    return 0.0 if abs(energy) < 1e-8 else energy

__all__ = ["Session", "TEMPLATES", "KIND_TITLES", "UNITS", "CONVENTIONS", "FREE_ION_SETS", "Loaded",
           "FileInfo", "ParameterRow", "load_entry", "inspect_file", "plot_series", "fit_series",
           "calculated_levels", "observed_levels", "parameter_results", "information", "shown_as",
           "suggest_kind", "suggest_columns", "proposal_asks", "make_entry", "new_document", "script_text",
           "command_text", "Option", "OPTION_HELP", "option", "option_specs", "in_unit", "column_units", "step_specs", "step_text",
           "steps", "user_folder", "Shown", "tie_text", "stevens_exists", "claim", "tone", "level_numbers", "level_summary",
           "messages", "set_messages", "misfit_note", "model_lines", "STATES",
           "FEW", "MISFIT_COLUMNS"]

UNITS = ("cm^-1", "meV", "K", "GHz", "THz")
CONVENTIONS = ("starkfield", "carnall", "stevens", "ar")
FREE_ION_SETS = ("LaF3", "LiYF4")
SITE_KEYS = ("ion", "basis", "multiplet", "group", "setting", "free_ion", "truncate", "citation",
             "sigma", "offset", "temperature", "k")

#: key -> (title, what it is for, the keys of the problem that it sets)
TEMPLATES = {
    "optical": ("Optical levels", "Level energies, or absorption and emission spectra",
                {"ion": "Er3+", "basis": "full", "group": "D2d", "free_ion": "LaF3"}),
    "neutron": ("Neutron scattering", "Inelastic neutron spectra of the ground multiplet",
                {"ion": "Yb3+", "basis": "multiplet", "group": "D2d"}),
    "magnetometry": ("Magnetometry", "Magnetisation, susceptibility and heat capacity",
                     {"ion": "Yb3+", "basis": "multiplet", "group": "D2d"}),
    "several": ("Several kinds of data", "All of the above together, with J mixing",
                {"ion": "Er3+", "basis": "full", "group": "D2d", "free_ion": "LaF3"}),
}

#: argument -> column names (lower case, letters only) that are taken for it, if the units do not say
_COLUMN_NAMES = {
    "energy": ("e", "energy", "energytransfer", "wavelength", "wavenumber", "en"),
    "intensity": ("i", "intensity", "int", "counts", "signal"),
    "signal": ("signal", "intensity", "i", "counts", "absorbance", "od", "pl"),
    "B": ("b", "h", "field", "magneticfield"), "T": ("t", "temperature", "temp"),
    "M": ("m", "moment", "magnetization", "magnetisation"), "chi": ("chi", "susceptibility"),
    "C": ("c", "cp", "heatcapacity"), "sigma": ("sigma", "err", "error", "std", "uncertainty"),
}

#: argument of a kind -> units of a whole sample, which the step "molar" converts
SAMPLE_UNITS = {"M": ("emu", "emu/g", "A m^2", "A m^2/kg"), "chi": ("emu", "emu/g", "A m^2", "A m^2/kg"),
                "C": ("J/K", "mJ/K", "uJ/K")}

#: kind of data -> name in words, and the short name that a new data set gets
KIND_TITLES = {kind: (KINDS[kind], short) for kind, short in (
    ("levels", "levels_file"), ("optical-spectrum", "optical"), ("neutron-spectrum", "neutron"),
    ("magnetization", "magnetization"), ("susceptibility", "susceptibility"),
    ("heat-capacity", "heat_capacity"), ("g-values", "g"), ("resonance-fields", "epr"))}


# ---------------------------------------------------------------- small helpers

def _cf_names(problem: Problem) -> list[str]:
    """The crystal-field parameters that are independent at this site."""
    h = problem.hamiltonian
    group = h.group or PointGroup("C1")
    return group.free_parameters(2 * h.ion.l)


def _scalar_names(problem: Problem) -> tuple[str, ...]:
    return () if problem.basis == "multiplet" else problem.hamiltonian.ion.configuration.scalar_names


def _from_set(problem: Problem) -> dict[str, float]:
    return free_ion(problem.ion, problem.free_ion) if problem.free_ion else {}


def is_auto(problem: Problem) -> bool:
    """No parameter is marked free and no crystal-field value is given: a fit of data sets then
    frees all that the group allows (:meth:`starkfield.io.Problem.data_fit`)."""
    scalars = problem.hamiltonian.ion.configuration.scalar_names
    return not problem.free and not any(n not in scalars for n in problem.parameters)


@dataclass(frozen=True)
class Shown:
    """How a parameter is shown: shown = factor * stored (cm^-1, package convention). factor is
    None where the convention has no such parameter; ``why`` then says so, and no number is to be
    shown under its heading."""

    name: str
    factor: float | None
    why: str = ""


def shown_as(problem: Problem, name: str, convention: str = "starkfield", unit: str = "cm^-1"
             ) -> Shown:
    """A parameter of ``problem`` in another convention and unit. A width of a data set
    ("set.fwhm") keeps its own unit."""
    if "." in name:
        return Shown(name, 1.0)
    factor = unit_factor("cm^-1", unit)
    if convention == "starkfield" or name in problem.hamiltonian.ion.configuration.scalar_names:
        return Shown(name, factor)
    if convention == "stevens" and problem.basis != "multiplet":
        return Shown(name, None, "Stevens parameters exist for one J multiplet only")
    try:
        converted = convert({name: 1.0}, "starkfield", convention, problem.hamiltonian.ion,
                            level=problem.multiplet if convention == "stevens" else None)
    except (ValueError, KeyError, ZeroDivisionError):
        converted = {}
    for new, value in converted.items():
        if value and np.isfinite(value):
            return Shown(new, value * factor)
    reason = (f"the Stevens factor of this rank is zero for {problem.ion}" if convention ==
              "stevens" else f"there is no such parameter in the {convention} convention")
    return Shown(name, None, f"{name}: {reason}")


def stevens_exists(problem: Problem) -> bool:
    """Can any crystal-field parameter of this problem be written as a Stevens parameter?"""
    return problem.basis == "multiplet" and any(
        shown_as(problem, n, "stevens").factor is not None for n in _cf_names(problem))


def tie_text(problem: Problem, name: str, terms: Mapping[str, float], convention: str) -> str:
    """A tie "name = sum of coefficient times parameter" with the coefficients of a convention;
    "-" if one of the parameters cannot be written in it."""
    target = shown_as(problem, name, convention)
    if target.factor is None:
        return "-"
    out = {}
    for other, c in terms.items():
        source = shown_as(problem, other, convention)
        if source.factor is None:
            return "-"
        out[source.name] = c * target.factor / source.factor
    return _tie_text(out)


def new_document(template: str) -> dict:
    """The problem of a template, with every crystal-field parameter of the group free."""
    if template not in TEMPLATES:
        raise ValueError(f"unknown template {template!r}; use one of {', '.join(TEMPLATES)}")
    problem = Problem(**TEMPLATES[template][2])
    names = _cf_names(problem)
    problem.parameters, problem.free = dict.fromkeys(names), list(names)
    return problem.to_dict()


def _parse(doc: dict, folder: Path | None) -> Problem:
    doc = {key: value for key, value in doc.items() if key != "version"}
    return parse_problem(json.dumps(doc), folder)


def _key(name: str, entry: Mapping, folder: Path | None) -> str:
    """Changes when the entry or one of its files changes."""
    stamps = []
    for file in (entry["file"], *entry.get("others", {})):
        try:
            stat = (Path(folder or ".") / file).stat()
            stamps.append((stat.st_mtime_ns, stat.st_size))
        except OSError:
            stamps.append(None)
    return json.dumps([name, entry, str(folder), stamps], sort_keys=True)


# ---------------------------------------------------------------- reading data (in a thread)

@dataclass
class Loaded:
    """A data set as read: ``data`` (None if it cannot be made, then ``error`` says why), the
    ``table`` after all steps and [(label of the step, rows)]."""

    key: str
    data: object = None
    table: object = None
    rows: list = field(default_factory=list)
    error: str = ""


def load_entry(doc: dict, folder: Path | None, name: str) -> Loaded:
    """Read one data set of the project. No state is touched: this may run in a thread."""
    entry = next(e for e in doc.get("data", []) if e["name"] == name)
    out = Loaded(_key(name, entry, folder))
    try:
        problem = _parse(doc, folder)
        recipe = Recipe.from_dict(entry["recipe"])
        path = problem._base() / entry["file"]
        if not path.is_file():
            raise ValueError(f"there is no file {entry['file']!r}; put it back, or remove this "
                             "data set and import the file again")
        try:
            preview = recipe.preview(path, folder=problem._base())
            out.rows = [(label, len(table)) for label, table in preview]
            out.table = preview[-1][1]
        except (ValueError, KeyError, ImportError):
            out.table = recipe.read(path, folder=problem._base())     # columns for the inspector
            raise
        out.data = problem._data_set(entry)
    except (ValueError, KeyError, ImportError, OSError) as error:
        out.error = str(error.args[0] if isinstance(error, KeyError) else error)
    return out


# ---------------------------------------------------------------- options of a kind of data

#: option of a data set -> (label, tool tip)
OPTION_HELP = {
    "T": ("Temperature (K)", "Sample temperature of the measurement"),
    "sigma": ("Sigma of the data", "One standard deviation; empty: "
              "estimated from the residuals, and chi2 then tests nothing"),
    "Ei": ("Incident energy Ei", "Empty: the data are taken as "
           "already multiplied by ki/kf"),
    "Q": ("|Q| (1/angstrom)", "A number, or [Qmin, Qmax] for an average over the range"),
    "resolution": ("Resolution FWHM", "Gaussian width; empty: fitted"),
    "fwhm": ("Gaussian FWHM", "Width of the lines; empty: fitted"),
    "gamma": ("Lorentzian FWHM", "0: none; type null to fit it"),
    "shift": ("Shift of the lines", "Added to all calculated energies; type null to fit it"),
    "elastic_shift": ("Shift of the elastic line", "From the shift of the lines, with elastic fit; "
                      "type null to fit it"),
    "direction": ("Direction of B", "x, y, z or [a, b, c] in the crystal frame; empty: a powder "
                  "average"),
    "field": ("Applied field", "The model is calculated at this field; 0: zero-field derivative"),
    "field_unit": ("Unit of the field", "T, mT, G or Oe"),
    "unit": ("Unit of the data", ""),
    "quantity": ("What the column holds", "chi, chi T or 1/chi"),
    "kind": ("Absorption or emission", ""),
    "upper": ("Emitting multiplet", "e.g. 2F5/2, needed for emission"),
    "initial": ("Initial multiplet", "Absorption only from this multiplet; empty: all populated"),
    "background": ("Background", "Fitted with the model"),
    "elastic": ("Elastic line", "exclude: drop the points near zero; fit: a peak of free area"),
    "elastic_window": ("Elastic window", "Half width that is left out"),
    "direction_Q": ("Direction of Q", ""),
    "pol": ("Polarisation", "isotropic, sigma, pi or alpha (needs intensity parameters)"),
    "k": ("Direction of light", "e.g. x, needed with a polarisation"),
    "n": ("Refractive index", ""),
    "scale": ("Fit a scale factor", "For an unknown amount of sample"),
    "chi0": ("Fit a constant term", "e.g. a diamagnetic holder"),
    "lattice": ("Fit lattice T and T^3 terms", "a T + b T^3, a low-temperature form only"),
    "absolute": ("Intensity is absolute", "mb/sr/meV/ion; otherwise a scale is fitted"),
    "molar_mass": ("Molar mass (g/mol)", "Per mole of the magnetic ion, for emu/g"),
    "frequency": ("Frequency (GHz)", "Microwave frequency of the spectrometer"),
    "b_max": ("Largest field searched", ""),
    "level": ("Doublet", "Number of the doublet by energy; 0 is the ground state"),
    "offset": ("Zero of energy", "auto, ground, common or multiplet"),
    "msd": ("<u^2> (angstrom^2)", "Mean square displacement, for the Debye-Waller factor"),
    "mass": ("Sample mass (mg)", "Mass of the sample that was measured"),
    "ions": ("Magnetic ions per formula unit", "e.g. 1"),
    "medium": ("Wavelengths are stated in", "air or vacuum, as the instrument reports them"),
    "Q_min": ("Lowest |Q| (1/angstrom)", ""), "Q_max": ("Highest |Q| (1/angstrom)", ""),
    "x_min": ("Lowest x kept", "The file is a map: the range that is made into one spectrum"),
    "x_max": ("Highest x kept", ""), "angle_min": ("Lowest angle kept (degrees)", ""),
    "angle_max": ("Highest angle kept (degrees)", ""), "x_unit": ("Unit of the x axis", ""),
    "E_step": ("Energy step (meV)", "Width of the bins"),
}
OPTION_CHOICES = {"background": ("constant", "linear"), "kind": ("absorption", "emission"),
                  "quantity": ("chi", "chiT", "inverse"), "elastic": ("exclude", "fit"),
                  "field_unit": ("T", "mT", "G", "Oe"), "medium": ("air", "vacuum"),
                  "offset": ("auto", "ground", "common", "multiplet"),
                  "direction": ("x", "y", "z")}
#: option that states a unit -> the column argument that sets it when the column has its own
_UNIT_OPTIONS = {"levels": {"unit": "levels"}, "optical-spectrum": {"unit": "energy"},
                 "neutron-spectrum": {"unit": "energy"},
                 "magnetization": {"unit": "M", "field_unit": "B"},
                 "susceptibility": {"unit": "chi"}, "heat-capacity": {"unit": "C"},
                 "resonance-fields": {"unit": "fields"}}
#: options that are not for a form
_HIDDEN = {"name", "priors", "A", "form_factor", "quadrature", "populated", "local"}


@dataclass(frozen=True)
class Option:
    key: str
    label: str
    tip: str
    default: object = None
    required: bool = False

    @property
    def choices(self) -> tuple:
        return OPTION_CHOICES.get(self.key, ())


def option(key: str, default=None, required: bool = False) -> Option:
    text, tip = OPTION_HELP.get(key, (key, ""))
    return Option(key, text, tip, default, required)


#: option whose number is in a unit of the data -> which unit
_IN_UNIT = {"Ei": "energy", "resolution": "energy", "fwhm": "energy", "gamma": "energy",
            "shift": "energy", "elastic_shift": "energy", "elastic_window": "energy",
            "sigma": "y", "field": "field", "b_max": "fields"}
#: kind -> the units that its options take where neither the file nor the user states one
_USUAL_UNITS = {"levels": {"y": "cm^-1"}, "optical-spectrum": {"energy": "cm^-1"},
                "neutron-spectrum": {"energy": "meV"}, "magnetization": {"y": "mu_B"},
                "susceptibility": {"y": "emu/mol", "field": "T"},
                "heat-capacity": {"y": "J/(mol K)", "field": "T"},
                "resonance-fields": {"y": "T", "fields": "T"}}


def in_unit(spec: Option, kind: str, units: Mapping) -> Option:
    """``spec`` with the unit of its number in the label. units: {"energy": of the energies,
    "y": of the data, "field": of an applied field, "fields": of resonance fields}, as far as
    the file or the user states them; else the usual unit of the kind. A sigma of data in
    arbitrary units is "in the unit of the data". Widths of optical spectra are in cm^-1
    whatever the unit of the energies."""
    which = _IN_UNIT.get(spec.key)
    if which is None:
        return spec
    known = _USUAL_UNITS.get(kind, {}) | {k: v for k, v in units.items() if v}
    if kind == "optical-spectrum" and which == "energy":
        known["energy"] = "cm^-1"
    unit = known.get(which)
    if unit is None:
        unit = "unit of the data" if which == "y" else ""
    return replace(spec, label=f"{spec.label} ({unit})") if unit else spec


#: kind -> the argument that holds its data
_DATA_ARGUMENT = {"levels": "levels", "optical-spectrum": "signal", "neutron-spectrum": "intensity",
                  "magnetization": "M", "susceptibility": "chi", "heat-capacity": "C",
                  "resonance-fields": "fields"}


def column_units(kind: str, columns: Mapping, stated: Mapping, table, options: Mapping) -> dict:
    """The units for :func:`in_unit`, from the columns {argument: name or names}, the units that
    a recipe states for columns without one, the table of the file (None: not read) and the
    options."""
    def of(argument: str) -> str:
        chosen = columns.get(argument)
        for name in chosen if isinstance(chosen, list) else [chosen]:
            if table is not None and name in table.columns:
                return canonical(stated.get(name) or table.units.get(name, ""))
        return ""
    argument = _DATA_ARGUMENT.get(kind, "")
    y = of(argument)
    if y in SAMPLE_UNITS.get(argument, ()) and y != "mu_B":    # "molar" makes it per ion
        y = ""
    return {"energy": options.get("unit") if kind == "neutron-spectrum" and options.get("unit")
            else of("energy"), "y": y, "field": options.get("field_unit"), "fields": of("fields")}


def option_specs(kind: str, columns: Mapping) -> list[Option]:
    """The options of a kind of data that a form shows, given which arguments come from columns.
    Required ones (no default, no column) first."""
    cls = kinds()[kind]
    taken = set(columns) | {k for k, a in _UNIT_OPTIONS.get(kind, {}).items() if a in columns}
    if "angle" in columns or "nx" in columns:
        taken.add("directions")
    out = [option(key, None if p.default is p.empty else p.default, p.default is p.empty)
           for key, p in inspect.signature(cls.__init__).parameters.items()
           if key != "self" and key not in taken and key not in _HIDDEN
           and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
    return sorted(out, key=lambda o: not o.required)


def step_specs(name: str) -> list[Option]:
    """The options of a recipe step."""
    parameters = list(inspect.signature(steps()[name]).parameters.values())[1:]
    return [Option(p.name, p.name, "", None if p.default is p.empty else p.default,
                   p.default is p.empty) for p in parameters]


def step_text(name: str) -> str:
    """The first paragraph of the description of a step."""
    first = (inspect.getdoc(steps()[name]) or "").split("\n\n")[0]
    return " ".join(first.replace("``", "").split())


# ---------------------------------------------------------------- import (in a thread)

@dataclass
class FileInfo:
    """What the readers see in a file, and the recipes of the library that are marked for it."""

    path: Path
    format: str
    tables: list
    marked: list


def inspect_file(path: str | Path, project: Path | None = None, format: str | None = None,
                 reader: Mapping | None = None) -> FileInfo:
    """Read a file for the import dialog; ValueError says what is wrong with it."""
    path = Path(path)
    try:
        tables = read_all(path, format, **(reader or {}))
    except OSError as error:
        raise ValueError(f"{path.name}: {error.strerror or error}") from None
    return FileInfo(path, tables[0].format, tables, find(path, project=project or path.parent))


def _units_of(table) -> dict[str, str]:
    """{column: canonical unit} of the columns that hold numbers."""
    return {name: canonical(table.units[name]) for name, values in table.columns.items()
            if np.isfinite(values).any()}


def suggest_kind(table) -> tuple[str | None, str]:
    """(kind of data, why) from the units of the columns, or (None, ""). A suggestion only."""
    units = _units_of(table)

    def having(*wanted):
        return [n for n, u in units.items() if u in wanted]

    heat = having("J/(mol K)", "mJ/(mol K)", "J/K", "mJ/K", "uJ/K")
    moment = having("emu", "emu/g", "mu_B", "A m^2/kg")
    molar = having("emu/mol", "m^3/mol", "mol/emu", "emuK/mol")
    temperature = having("K")
    if heat and temperature:
        return "heat-capacity", f"column {heat[0]!r} is a heat capacity"
    if (moment or molar) and temperature:
        fields = having("Oe", "T", "mT", "G")
        spread = [np.ptp(v[np.isfinite(v)]) / max(np.abs(v[np.isfinite(v)]).max(), 1e-30)
                  for v in (table.columns[n] for n in (fields[:1] + temperature[:1]))]
        if moment and fields and spread[0] > spread[-1]:
            return "magnetization", f"the field varies and column {moment[0]!r} is a moment"
        return "susceptibility", f"column {(molar or moment)[0]!r} against temperature"
    if having("meV"):
        return "neutron-spectrum", f"column {having('meV')[0]!r} is in meV"
    if having("nm", "nm_air", "cm^-1"):
        return "optical-spectrum", f"column {having('nm', 'nm_air', 'cm^-1')[0]!r} is in light units"
    return None, ""


def suggest_columns(info: FileInfo, kind: str, part: int = 0) -> tuple[dict, list[str]]:
    """({argument: column or None}, sentences) for a kind, where the units leave one choice."""
    index = part if len(info.tables) > 1 else None
    recipe, notes = propose(info.path, kind, info.format, part=index)
    columns = {a: (None if c == "?" else c) for a, c in recipe.columns.items()}
    units = _units_of(info.tables[part])
    for argument, wanted in SAMPLE_UNITS.items():      # per sample: the recipe converts them
        if argument in columns and columns[argument] is None:
            found = [n for n, u in units.items() if u in wanted]
            if len(found) == 1:
                columns[argument] = found[0]
                notes.append(f"{argument}: {found[0]!r}, per sample; give the mass and molar mass")
    _by_name(columns, info.tables[part], notes)
    return columns, notes


def proposal_asks(info: FileInfo, kind: str, part: int = 0) -> tuple[str, ...]:
    """What :func:`~starkfield.recipe.propose` cannot take from this file and asks: the range of a
    map ("x_min", ...), absorption or emission ("kind"), and the conditions."""
    try:
        recipe = propose(info.path, kind, info.format, part=part if len(info.tables) > 1 else None)[0]
    except ValueError:
        return ()
    return tuple(recipe.asks())


def _by_name(columns: dict, table, notes: list) -> None:
    """Fill what is still open from the names of the columns, where one name fits."""
    plain = {n: "".join(c for c in n.lower() if c.isalpha()) for n in _units_of(table)}
    wanted = [a for a, c in columns.items() if c is None and a != "sigma"]
    for argument in [*wanted, "sigma"]:
        if columns.get(argument) is not None:
            continue
        data = next((columns[a] for a in ("intensity", "signal", "M", "chi", "C")
                     if columns.get(a)), None)
        names = _COLUMN_NAMES.get(argument, ())
        if argument == "sigma" and data:                 # dI beside I, dM beside M
            names = (*names, "d" + plain[data], plain[data] + "err", plain[data] + "error")
        used = set(columns.values())
        found = [n for n, short in plain.items() if short in names and n not in used]
        if len(found) == 1:
            columns[argument] = found[0]
            notes.append(f"{argument}: {found[0]!r}, suggested by the name of the column")


def make_entry(doc: dict, folder: Path | None, path: str | Path, name: str, recipe,
               values: Mapping | None = None) -> tuple[dict, object]:
    """(entry of ``data``, data set) of a file with a recipe; ValueError says what is wrong.

    No state is touched: this may run in a thread.
    """
    problem = _parse(doc, folder)
    path = Path(path).resolve()
    if folder and path.is_relative_to(Path(folder).resolve()):
        path = path.relative_to(Path(folder).resolve())
    try:
        data = problem.add_data(name, path, recipe, **dict(values or {}))
    except KeyError as error:
        raise ValueError(str(error.args[0])) from None
    except OSError as error:
        raise ValueError(f"{Path(path).name}: {error.strerror or error}") from None
    return problem.data[-1], data


# ---------------------------------------------------------------- repeating a fit

def command_text(project: str, options: Mapping) -> str:
    """The command line that repeats a fit of the window."""
    words = ["starkfield", "fit", project]
    for key, value in options.items():
        words += [f"--{'starts' if key == 'n_starts' else key}", str(value)]
    return " ".join(w if w.startswith("-") else shlex.quote(w) for w in words)


def script_text(project: str, options: Mapping) -> str:
    """A Python script that repeats the fit; ``project``: its path from the folder of the
    script."""
    arguments_ = ", ".join(f"{k}={v!r}" for k, v in options.items())
    return ('"""Repeats the fit of the desktop program."""\n'
            "from pathlib import Path\n\n"
            "from starkfield.io import load_problem\n\n"
            'if __name__ == "__main__":\n'
            f"    problem = load_problem(Path(__file__).parent / {project!r})\n"
            "    fit = problem.data_fit()\n"
            f"    result = fit.fit(start=problem.start() or None, {arguments_})\n"
            "    print(result.summary())\n")


# ---------------------------------------------------------------- the parameter table

@dataclass
class ParameterRow:
    """One line of the parameter table; everything in cm^-1 and the package convention.

    status : "free", "fixed", "tied" (by the user) or "symmetry" (tied by the point group).
    value : of a free one its start value; None if there is none. origin : "project", the name of
    the free-ion set, or "".
    """

    name: str
    status: str
    value: float | None
    bounds: tuple[float, float] | None = None
    tie: str = ""
    origin: str = ""
    crystal_field: bool = True
    terms: Mapping = field(default_factory=dict)     # of a tie: parameter -> coefficient


def _tie_text(terms: Mapping[str, float]) -> str:
    out = " + ".join(f"{c:.6g} {n}" for n, c in terms.items())
    return out.replace("+ -", "- ")


# ---------------------------------------------------------------- the session

class Session:
    """The open project: its contents, undo and redo, the data read from its files and the fit.

    ``changed`` is called after every change of the project.
    """

    def __init__(self):
        self.changed: Callable[[], None] = lambda: None
        self.cache: dict[str, Loaded] = {}
        self._hashes: dict[tuple, str] = {}
        self.job: FitJob | None = None
        self.options: dict = {"method": "multistart", "seed": 0}
        self._reset(new_document("optical"), None)

    def _reset(self, doc: dict, path: Path | None, off: dict | None = None) -> None:
        self.stop_fit()
        # the settings of the search are saved with the project, but are not part of its undo
        # steps and do not make a result old
        self.search: dict = plain_search(doc.pop("search", {}))
        self._saved_search = dict(self.search)
        self._disk: str | None = None if path is None else file_hash(path)    # as read or saved
        self._reported = None                           # the result that is in a report
        self.doc, self.off, self.path = doc, off or {}, path
        self._saved = copy.deepcopy(doc) if path else None
        self._fresh = copy.deepcopy(doc) if path is None else None
        self._undo: list = []
        self._redo: list = []
        self.cache = {}
        self.job = None
        self.result = None
        self.result_of: str | None = None
        self.result_problem: Problem | None = None       # of the fitted project, not the present
        self.result_data: dict = {}                     # file -> stamp, as the fit read it
        self.result_options: dict = {}
        self.progress: tuple | None = None
        self.fit_error = ""

    # ------------------------------------------------------------ files
    @property
    def folder(self) -> Path | None:
        return None if self.path is None else self.path.parent

    @property
    def title(self) -> str:
        return self.path.name if self.path else "Untitled"

    @property
    def dirty(self) -> bool:
        return (self.doc != (self._saved if self.path else self._fresh)
                or self.search != self._saved_search)

    @property
    def unreported(self) -> bool:
        """Is there a result of a fit that no report holds? It is in no project file either."""
        return self.result is not None and self.result is not self._reported

    def set_search(self, key: str, value, default) -> None:
        """Keep a setting of the search ("method", "seed", "n_starts") with the project; the
        default is not written down."""
        if value == default:
            self.search.pop(key, None)
        else:
            self.search[key] = value

    def new(self, template: str = "optical") -> None:
        self._reset(new_document(template), None)
        self.changed()

    def open(self, path: str | Path) -> None:
        """Read a project or problem file (JSON or text); ValueError says what is wrong."""
        path = Path(path).resolve()
        try:
            problem = io.load_problem(path)
        except OSError as error:
            raise ValueError(f"{path.name} cannot be opened: {error.strerror or error}") from None
        self._reset(problem.to_dict(), path)
        self.changed()

    def _target(self, path: str | Path | None) -> Path:
        """The file that :meth:`save` writes for ``path`` (default: the project file)."""
        if path is None and self.path is None:
            raise ValueError("give the file name of the project")
        path = Path(path or self.path).resolve()
        if path.suffix.lower() != ".json" and path != self.path:
            path = path.with_name(path.name + ".json")
        return path

    def changed_on_disk(self, path: str | Path | None = None) -> bool:
        """Would saving to ``path`` replace a project file that something else has changed since
        it was read or saved here?"""
        target = self._target(path)
        return (self._disk is not None and target == self.path and target.is_file()
                and file_hash(target) != self._disk)

    def save(self, path: str | Path | None = None) -> Path:
        """Write the project as JSON; relative file names are rewritten for the new folder, and
        files inside it are named relative to it."""
        path = self._target(path)
        if path == self.path and path.suffix.lower() != ".json":
            raise ValueError(f"{path.name} is a text file written by hand, which the program does "
                             "not overwrite: use Save as, with a .json name")
        old = (self.folder or Path.cwd()).resolve()
        new = path.parent
        doc = _relocated(self.doc, old, new)
        search = {"search": dict(self.search)} if self.search else {}
        save_problem(_parse(doc | search, new), path, overwrite=True)
        self._disk, self._saved_search = file_hash(path), dict(self.search)
        saved = _parse(doc, new).to_dict()
        if old != new:                  # undo, redo and the fitted project name the same files
            self._undo, self._redo = (
                [(_relocated(d, old, new), _relocated_off(off, old, new)) for d, off in stack]
                for stack in (self._undo, self._redo))
            self.off = _relocated_off(self.off, old, new)
            if self.result_of is not None:
                fitted = _relocated(json.loads(self.result_of), old, new)
                self.result_of = _fingerprint(_parse(fitted, new).to_dict())
        self.doc, self.path = saved, path
        self._saved, self._fresh = copy.deepcopy(self.doc), None
        self.cache = {}
        self.changed()
        return path

    def use_as_start(self, values: Mapping[str, float]) -> None:
        """Make these the start values of the free parameters (one step of undo)."""
        free = [r.name for r in self.parameter_rows() if r.status == "free"]

        def change(doc, off):
            self._materialise(doc)
            for name in free:
                if name in values:
                    doc["parameters"][name] = float(values[name])
        self.edit(change)

    # ------------------------------------------------------------ changes
    def problem(self) -> Problem:
        """The :class:`~starkfield.io.Problem` of the project as it is now."""
        key = json.dumps(self.doc, sort_keys=True), str(self.folder)
        if getattr(self, "_built", (None,))[0] != key:
            self._built = key, _parse(self.doc, self.folder)
        return self._built[1]

    def edit(self, change: Callable[[dict, dict], None]) -> bool:
        """Apply ``change(document, switched-off steps)``. The new document must be a valid
        problem, else ValueError and nothing changes. True if something changed."""
        doc, off = copy.deepcopy(self.doc), copy.deepcopy(self.off)
        change(doc, off)
        try:
            doc = _parse(doc, self.folder).to_dict()
        except KeyError as error:
            raise ValueError(str(error.args[0])) from None
        if (doc, off) == (self.doc, self.off):
            return False
        self._undo.append((self.doc, self.off))
        del self._undo[:-200]
        self._redo.clear()
        self.doc, self.off = doc, off
        self.fit_error = ""
        self.changed()
        return True

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    def undo(self) -> bool:
        return self._step(self._undo, self._redo)

    def redo(self) -> bool:
        return self._step(self._redo, self._undo)

    def _step(self, take: list, give: list) -> bool:
        if not take:
            return False
        give.append((self.doc, self.off))
        self.doc, self.off = take.pop()
        self.fit_error = ""
        self.changed()
        return True

    # ------------------------------------------------------------ ion and site
    def set_site(self, **values) -> str:
        """Change ion, basis, group ... Parameters that the new site does not allow are removed,
        new ones are free. Returns sentences on what was changed besides ("" if nothing)."""
        if unknown := set(values) - set(SITE_KEYS):
            raise ValueError(f"unknown settings: {', '.join(sorted(unknown))}")
        before = self.problem()
        old_cf = set(_cf_names(before))
        said: list[str] = []

        def change(doc, off):
            doc.update(values)
            if doc["basis"] != "multiplet":
                doc["multiplet"] = None
            if "group" in values:
                doc["setting"] = values.get("setting")
            ion = Ion(doc["ion"], doc["basis"], doc["multiplet"])
            if doc["free_ion"]:
                try:
                    free_ion(doc["ion"], doc["free_ion"])
                except (ValueError, KeyError):
                    if "free_ion" in values:
                        raise ValueError(f"the set {doc['free_ion']} has no parameters for "
                                         f"{doc['ion']}") from None
                    said.append(f"The set {doc['free_ion']} has no {doc['ion']}; it was removed.")
                    doc["free_ion"] = None
            scalars = set(ion.configuration.scalar_names)
            if (doc["basis"] != "multiplet" and not doc["free_ion"] and "free_ion" not in values
                    and not scalars & set(doc["parameters"]) and {"basis", "ion"} & set(values)):
                try:
                    free_ion(doc["ion"], "LaF3")
                    doc["free_ion"] = "LaF3"
                    said.append("Free-ion parameters are taken from the LaF3 set.")
                except (ValueError, KeyError):
                    said.append("There is no free-ion set for this ion: give F2, F4, zeta.")
            group = PointGroup(doc["group"], doc["setting"]) if doc["group"] else PointGroup("C1")
            allowed = group.free_parameters(2 * ion.l)
            usable = set(allowed) | (set() if doc["basis"] == "multiplet" else scalars)
            dropped = sorted({*doc["parameters"], *doc["free"], *doc["ties"]} - usable)
            doc["parameters"] = {n: v for n, v in doc["parameters"].items() if n in usable}
            doc["free"] = [n for n in doc["free"] if n in usable]
            doc["ties"] = {n: t for n, t in doc["ties"].items()
                           if n in usable and set(t) <= usable}
            for name in allowed:
                if name not in old_cf and name not in doc["parameters"] and name not in doc["ties"]:
                    doc["parameters"][name] = None
                    if name not in doc["free"]:
                        doc["free"].append(name)
            doc["bounds"] = {n: b for n, b in doc["bounds"].items()
                             if n in doc["free"] or "." in n}
            if dropped:
                said.append(f"Removed, because this site does not have them: {', '.join(dropped)}.")
        self.edit(change)
        return " ".join(said)

    # ------------------------------------------------------------ parameters
    def parameter_rows(self) -> list[ParameterRow]:
        problem = self.problem()
        h = problem.hamiltonian
        cf, scalars = _cf_names(problem), _scalar_names(problem)
        from_set, auto = _from_set(problem), is_auto(problem)
        given = {n: v for n, v in problem.parameters.items() if v is not None}
        base = ("F2", "F4", "F6", "zeta") if h.ion.l == 3 else ("F2", "F4", "zeta")
        free_ion_names = [n for n in scalars if n in base or n in given or n in from_set
                          or n in problem.free or n in problem.ties]
        rows = []
        for name in [*free_ion_names, *cf]:
            is_cf = name in cf
            origin = "project" if name in given else (problem.free_ion if name in from_set else "")
            value = given.get(name, from_set.get(name))
            row = ParameterRow(name, "fixed", value, origin=origin or "", crystal_field=is_cf)
            if name in problem.ties:
                row.status, row.tie = "tied", _tie_text(problem.ties[name])
                row.terms = problem.ties[name]
            elif name in problem.free or (auto and is_cf):
                row.status = "free"
                row.bounds = tuple(problem.bounds[name]) if name in problem.bounds else None
            elif is_cf and value is None:
                row.value = 0.0
            rows.append(row)
        group = h.group or PointGroup("C1")
        values = {r.name: r.value for r in rows}
        for name, tie in group.constraints(2 * h.ion.l).items():
            known = all(values.get(n) is not None for n in tie)
            rows.append(ParameterRow(
                name, "symmetry", sum(c * values[n] for n, c in tie.items()) if known else None,
                tie=_tie_text(tie), terms=tie))
        for row in rows:                                       # values of the user's ties
            if row.status == "tied":
                terms = problem.ties[row.name]
                if all(values.get(n) is not None for n in terms):
                    row.value = sum(c * values[n] for n, c in terms.items())
        return rows

    def _materialise(self, doc: dict) -> None:
        """Write down the automatic choice before the first change of a parameter."""
        problem = self.problem()
        if is_auto(problem):
            for name in _cf_names(problem):
                if name not in doc["ties"]:
                    doc["free"].append(name)
                    doc["parameters"][name] = None

    def set_status(self, name: str, status: str) -> None:
        """"free" or "fixed"; a tie is made with :meth:`set_tie`."""
        if status not in ("free", "fixed"):
            raise ValueError("status must be 'free' or 'fixed'; for a tie give its terms")
        problem = self.problem()
        cf, from_set = _cf_names(problem), _from_set(problem)

        def change(doc, off):
            self._materialise(doc)
            tied = doc["ties"].pop(name, None)
            if status == "free":
                if name not in doc["free"]:
                    doc["free"].append(name)
                if name in cf:
                    doc["parameters"].setdefault(name, None)
                return
            if name in doc["free"]:
                doc["free"].remove(name)
            elif not tied:
                return
            doc["bounds"].pop(name, None)
            if doc["parameters"].get(name) is None:
                doc["parameters"].pop(name, None)
                if name in cf:
                    doc["parameters"][name] = 0.0
                elif name not in from_set:
                    raise ValueError(f"{name} has no value: type one first, then fix it")
        self.edit(change)

    def set_value(self, name: str, value: float | None) -> None:
        """The value of a fixed parameter, or the start value of a free one; None removes it."""
        problem = self.problem()
        cf = _cf_names(problem)

        def change(doc, off):
            self._materialise(doc)
            if name in doc["ties"]:
                raise ValueError(f"{name} is tied: its value follows from the others")
            if value is not None:
                doc["parameters"][name] = float(value)
            elif name in cf:
                doc["parameters"][name] = None if name in doc["free"] else 0.0
            else:
                doc["parameters"].pop(name, None)
        self.edit(change)

    def set_bounds(self, name: str, low: float | None, high: float | None) -> None:
        """Bounds of a free parameter; None, None for the default ones."""
        def change(doc, off):
            self._materialise(doc)
            if low is None and high is None:
                doc["bounds"].pop(name, None)
                return
            if low is None or high is None or not low < high:
                raise ValueError("give both bounds, the lower one first (low < high)")
            doc["bounds"][name] = [float(low), float(high)]
        self.edit(change)

    def set_tie(self, name: str, text: str) -> None:
        """Tie a parameter to others: "0.56 M0", "0.5 B44 + 0.1 B40"."""
        parsed: dict = {"ties": {}}
        try:
            io._parameter_line(f"{name} = {text}", parsed)
        except ValueError:
            raise ValueError(f"cannot read the tie {text!r}; write for example '0.56 M0' or "
                             "'0.5 B44 - 0.1 B40'") from None
        if not parsed["ties"].get(name):
            raise ValueError("write the tie as a number times a parameter, e.g. '0.56 M0'")

        def change(doc, off):
            self._materialise(doc)
            doc["ties"][name] = parsed["ties"][name]
            doc["parameters"].pop(name, None)
            doc["bounds"].pop(name, None)
            if name in doc["free"]:
                doc["free"].remove(name)
        self.edit(change)

    # ------------------------------------------------------------ observed levels
    @property
    def levels_locked(self) -> bool:
        """Do the levels hold entries (g values) that the line form cannot express?"""
        levels = self.doc.get("levels") or {}
        groups = levels.values() if isinstance(levels, Mapping) else [levels]
        return any(isinstance(v, Mapping) and set(v) - {"energy", "sigma", "irrep"}
                   for group in groups for v in group)

    def levels_text(self, unit: str = "cm^-1") -> str:
        """The observed levels as lines "multiplet: energies", as in the text form of a problem."""
        levels = self.doc.get("levels") or {}
        factor = unit_factor("cm^-1", unit)

        def word(v):
            if v is None:
                return "-"
            if not isinstance(v, Mapping):
                return f"{v * factor:.10g}"
            if v.get("energy") is None:
                return "-"
            out = f"{v['energy'] * factor:.10g}"
            if v.get("sigma") is not None:
                out += f"+-{v['sigma'] * factor:.10g}"
            if v.get("irrep"):
                out += f"@{v['irrep']}"
            if v.get("g") is not None:
                out += f" (g = {v['g']})"
            return out

        if not isinstance(levels, Mapping):
            return " ".join(map(word, levels))
        return "\n".join(f"{label}: {' '.join(map(word, group))}"
                         for label, group in levels.items())

    def set_levels(self, text: str, unit: str = "cm^-1") -> None:
        """Observed levels from lines "multiplet: energies"; "-" for a level not observed,
        "17.2+-0.5", "17.2@E1/2". Lines without "multiplet:" form one list."""
        if self.levels_locked:
            raise ValueError("these levels hold g values, which the line form cannot express: "
                             "edit the project file, or remove the g values there")
        factor = unit_factor(unit, "cm^-1")
        parsed: dict = {"levels": {}}
        for number, raw in enumerate(text.splitlines(), 1):
            line = raw.split("#")[0].strip()
            if not line:
                continue
            try:
                io._level_line(line if ":" in line else f": {line}", parsed)
            except ValueError as error:
                raise ValueError(f"line {number}: {error}") from None
        levels = parsed["levels"]
        if "" in levels and len(levels) > 1:
            raise ValueError("either every line names its multiplet (\"2F7/2: 0 231\"), or none "
                             "does")
        scaled = {label: [io._scaled_level(v, factor) for v in group]
                  for label, group in levels.items()}

        def change(doc, off):
            new = scaled.get("", []) if "" in scaled else scaled
            if unit == "cm^-1" or not _same_levels(doc.get("levels") or {}, new):
                doc["levels"] = new
        self.edit(change)

    def set_setting(self, key: str, value) -> None:
        """sigma, offset, temperature, citation or k of the problem."""
        if key not in ("sigma", "offset", "temperature", "citation", "k", "truncate"):
            raise ValueError(f"unknown setting {key!r}")
        self.edit(lambda doc, off: doc.update({key: value}))

    # ------------------------------------------------------------ data sets
    @property
    def names(self) -> list[str]:
        return [e["name"] for e in self.doc.get("data", [])]

    def entry(self, name: str) -> dict:
        for entry in self.doc.get("data", []):
            if entry["name"] == name:
                return entry
        raise ValueError(f"there is no data set {name!r}")

    def free_name(self, stem: str) -> str:
        """``stem``, or ``stem_2`` ... if taken."""
        stem = stem.replace(".", "_").strip() or "data"
        taken = {*self.names, "levels", "all"}
        name, i = stem, 2
        while name in taken:
            name, i = f"{stem}_{i}", i + 1
        return name

    def add_entry(self, entry: dict) -> None:
        self.add_entries([entry])

    def add_entries(self, entries: list[dict]) -> None:
        """Add data sets of :func:`make_entry`; one step of undo."""
        def change(doc, off):
            for entry in entries:
                doc.setdefault("data", []).append(copy.deepcopy(entry))
                off.pop(entry["name"], None)
        self.edit(change)

    def remove_data(self, name: str) -> None:
        def change(doc, off):
            doc["data"] = [e for e in doc.get("data", []) if e["name"] != name]
            off.pop(name, None)
            doc["bounds"] = {n: b for n, b in doc["bounds"].items()
                             if not n.startswith(f"{name}.")}
        self.edit(change)

    def rename_data(self, name: str, new: str) -> None:
        new = new.strip()
        if new == name:
            return
        if new in self.names:
            raise ValueError(f"the name {new!r} is taken")

        def change(doc, off):
            for entry in doc["data"]:
                if entry["name"] == name:
                    entry["name"] = new
            if name in off:
                off[new] = off.pop(name)
            doc["bounds"] = {(f"{new}." + n.split(".", 1)[1] if n.startswith(f"{name}.") else n): b
                             for n, b in doc["bounds"].items()}
        self.edit(change)

    def _recipe_edit(self, name: str, change_recipe: Callable[[dict], None]) -> None:
        def change(doc, off):
            entry = next(e for e in doc["data"] if e["name"] == name)
            change_recipe(entry["recipe"])
            entry.pop("others", None)                  # found again when saved
        self.edit(change)

    def set_option(self, name: str, key: str, value) -> None:
        """An option of a data set (T, fwhm, direction ...); None takes the default."""
        def change(recipe):
            options = recipe.setdefault("options", {})
            if value is None or value == "":
                options.pop(key, None)
            else:
                options[key] = value
        self._recipe_edit(name, change)

    def set_column(self, name: str, argument: str, column: str | None) -> None:
        def change(recipe):
            columns = recipe.setdefault("columns", {})
            if column:
                columns[argument] = column
            else:
                columns.pop(argument, None)
        self._recipe_edit(name, change)

    def set_unit(self, name: str, column: str, unit: str | None) -> None:
        def change(recipe):
            units = recipe.setdefault("units", {})
            if unit:
                units[column] = unit
            else:
                units.pop(column, None)
        self._recipe_edit(name, change)

    def steps_of(self, name: str) -> list[tuple[dict, bool]]:
        """[(step, is it switched on)] in order. Switched-off steps are not in the project file."""
        out = [(step, True) for step in self.entry(name)["recipe"].get("steps", [])]
        for position, step in self.off.get(name, []):
            out.insert(position, (step, False))
        return out

    def set_steps(self, name: str, items: list[tuple[dict, bool]]) -> None:
        def change(doc, off):
            entry = next(e for e in doc["data"] if e["name"] == name)
            entry["recipe"]["steps"] = [copy.deepcopy(s) for s, on in items if on]
            off[name] = [(i, copy.deepcopy(s)) for i, (s, on) in enumerate(items) if not on]
            if not off[name]:
                del off[name]
            entry.pop("others", None)
        self.edit(change)

    def range_step(self, name: str, low: float, high: float, keep: bool) -> dict:
        """Add the step that keeps (or leaves out) the points of a data set whose position on the
        plot lies in [low, high], in the units of their column."""
        loaded = self.load(name)
        if loaded.data is None:
            raise ValueError(f"the data set cannot be read: {loaded.error}")
        data = loaded.data
        x = plot_series(data)["x"]
        columns = self.entry(name)["recipe"]["columns"]
        argument = {"magnetization": "B" if np.array_equal(x, getattr(data, "B", None)) else "T",
                    "susceptibility": "T", "heat-capacity": "T"}.get(data.kind, "energy")
        names = columns.get(argument)
        names = names if isinstance(names, list) else [names]
        column = next((n for n in names if n in loaded.table.columns), None)
        if column is None:
            raise ValueError("the points of this data set have no column of their own to select "
                             "by: add the step mask with a range instead")
        values = loaded.table.columns[column]
        if len(values) != len(x):                  # neutron: the elastic points are not fitted
            scale = unit_factor(canonical(loaded.table.units[column]) or "meV", "meV")
            values = x / scale
        inside = (x >= low) & (x <= high)
        if not inside.any() or (not keep and inside.all()):
            raise ValueError("there is no point in the selection" if not inside.any()
                             else "the selection holds every point")
        a, b = float(values[inside].min()), float(values[inside].max())
        a, b = a - 1e-9 * abs(a), b + 1e-9 * abs(b)
        step = ({"step": "crop", "column": column, "low": a, "high": b} if keep else
                {"step": "mask", "column": column, "ranges": [[a, b]]})
        self.set_steps(name, [*self.steps_of(name), (step, True)])
        return step

    # ------------------------------------------------------------ the data as read
    def data_key(self, name: str) -> str:
        """Changes when the data set or one of its files changes."""
        return _key(name, self.entry(name), self.folder)

    def loaded(self, name: str) -> Loaded | None:
        """The data set as read, if it is up to date."""
        found = self.cache.get(name)
        if found is None or found.key != self.data_key(name):
            return None
        return found

    def load(self, name: str) -> Loaded:
        """Read a data set now (the window does this in a thread)."""
        found = self.loaded(name)
        if found is None:
            found = self.cache[name] = load_entry(self.doc, self.folder, name)
        return found

    # ------------------------------------------------------------ fit
    def blockers(self) -> list[str]:
        """Why a fit cannot start, in sentences; empty if it can."""
        problem = self.problem()
        out = []
        if not problem.levels and not problem.data:
            out.append("There are no data yet: type observed levels under Data, or import a file.")
        if not problem.free and not (problem.data and is_auto(problem)):
            out.append("No parameter is free: set those to fit to 'free' under Parameters.")
        scalars = _scalar_names(problem)
        if scalars and not set(scalars) - {"E0"} & {*_from_set(problem), *problem.parameters,
                                                      *problem.free}:
            out.append("There are no free-ion parameters: choose a free-ion set under Ion and "
                       "site.")
        if problem.field is not None and np.any(problem.field):
            out.append("The project states a field: level fits are done at zero field. Remove "
                       "'field' from the project file.")
        for name in self.names:
            found = self.loaded(name)
            if found is not None and found.error:
                out.append(f"Data set {name}: {found.error}")
        return out

    def _fingerprint(self) -> str:
        return _fingerprint(self.doc)

    def data_stamps(self) -> dict:
        """{file that a data set reads: (size, mtime, sha256), or None if it is not there}."""
        problem = self.problem()
        base = problem._base()
        out: dict = {}
        for entry in problem.data:
            path = base / entry["file"]
            try:
                recipe = Recipe.from_dict(entry["recipe"])
                files = [p for group in recipe._read_files(path, base) for p in group]
            except (ValueError, KeyError, ImportError, OSError):
                files = [path]
            for file in [*files, *(base / other for other in entry.get("others", {}))]:
                out[str(file.resolve())] = self._stamp(file)
        return out

    def _stamp(self, path: Path) -> tuple | None:
        try:
            s = path.stat()
            key = str(path.resolve()), s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_ino
            if key not in self._hashes:
                self._hashes[key] = file_hash(path)
            return s.st_size, s.st_mtime_ns, self._hashes[key]
        except OSError:
            return None

    def data_changed(self) -> list[str]:
        """The data files whose bytes are not those of when the result was computed."""
        def content(stamp):                     # size and sha256: a new time alone is no change
            return stamp and stamp[::2]
        return [Path(file).name for file, stamp in self.result_data.items()
                if content(self._stamp(Path(file))) != content(stamp)]

    @property
    def stale_why(self) -> str:
        """Why the result is out of date, in a sentence; "" if it is not (or there is none)."""
        if self.result is None:
            return ""
        if changed := self.data_changed():
            return f"A data file has changed since this fit ({', '.join(changed)}): run it again."
        if self.result_of != self._fingerprint():
            return "The project has changed since this fit: run it again."
        return ""

    @property
    def stale(self) -> bool:
        """Has the project or a data file changed since the result was computed?"""
        return bool(self.stale_why)

    @property
    def running(self) -> bool:
        return self.job is not None and not self.job.over

    def start_fit(self, **options) -> None:
        """Start the fit in its own process; follow it with :meth:`poll`."""
        if self.running:
            raise ValueError("a fit is running; stop it first")
        if found := self.blockers():
            raise ValueError(" ".join(found))
        self.options = {"method": "multistart", "seed": 0} | {
            k: v for k, v in options.items() if v is not None}
        text = json.dumps({k: v for k, v in self.doc.items() if k != "version"})
        self.job = FitJob(text, None if self.folder is None else str(self.folder), self.options)
        self._job = self._fingerprint(), self.problem(), self.data_stamps()
        self.progress, self.fit_error = None, ""
        self.job.start()

    def poll(self) -> str:
        """"running", "progress", "done", "error" or "idle"; updates progress and result."""
        if self.job is None or self.job.over:
            return "idle"
        out = "running"
        for kind, content in self.job.poll():
            if kind == "progress":
                self.progress, out = content, "progress"
            elif kind == "done":
                self.result = content
                self.result_of, self.result_problem, self.result_data = self._job
                self.result_options = dict(self.options)
                out = "done"
            else:
                self.fit_error, out = content, "error"
        return out

    def stop_fit(self) -> None:
        if getattr(self, "job", None) is not None:
            self.job.stop()

    # ------------------------------------------------------------ exports
    def report_target(self, target: str | Path) -> list[Path]:
        """What an export of the report to ``target`` would replace (empty: nothing). ValueError
        where it must not write: a project file is never replaced, and a folder must be new,
        empty or one that an earlier report made."""
        target = Path(target).resolve()
        if target.suffix.lower() in (".html", ".htm"):
            if target.is_dir():
                raise ValueError(f"{target.name} is a folder")
            return [target] if target.exists() else []
        if not target.exists():
            return []
        if not target.is_dir():
            raise ValueError(f"{target.name} is a file: give the name of a new folder")
        inside = [p for p in [self.path, *map(Path, self.data_stamps())]
                  if p is not None and p.resolve().is_relative_to(target)]
        if inside:
            raise ValueError(f"the folder {target.name} holds {inside[0].name} of this project: "
                             "give the name of a new folder")
        found = sorted(target.iterdir())
        if found and not _is_report_folder(found):
            raise ValueError(f"the folder {target.name} is not empty and was not made by a "
                             "report: give the name of a new folder")
        return found

    def _fitted(self) -> Problem:
        """The project as the result was fitted."""
        return _parse(json.loads(self.result_of), self.folder)

    def outside_files(self) -> list[str]:
        """The data files of the fitted project that a report folder does not copy unless
        asked to, because they lie outside the folder of the project."""
        from ..report import outside_files
        return [] if self.result is None else outside_files(self._fitted())

    def write_report(self, target: str | Path, overwrite: bool = False,
                     include_outside: bool = False) -> list[Path]:
        """The HTML report of the last fit (a .html file, or a folder with CSV and script).
        ``overwrite``: the user has agreed to replace what :meth:`report_target` lists.
        ``include_outside``: copy also the data files outside the project folder."""
        from ..report import write_report
        if self.result is None:
            raise ValueError("there is no result yet: run a fit first")
        if why := self.stale_why:
            raise ValueError(f"No report is written. {why}")
        if self.report_target(target) and not overwrite:
            raise ValueError(f"{Path(target).name} exists and was not to be replaced")
        written = write_report(self.result, self._fitted(), target, fit_options=self.result_options,
                               overwrite=overwrite, include_outside=include_outside)
        self._reported = self.result
        return written

    def write_script(self, target: str | Path) -> Path:
        """A script that loads the saved project and repeats the fit."""
        if self.path is None or self.dirty:
            raise ValueError("save the project first: the script reads it")
        target = Path(target).resolve()
        text = script_text(io._relative(self.path, target.parent),
                           self.result_options or self.options)
        io.write_text(text, target, overwrite=True)
        return target

    # ------------------------------------------------------------ state of the sections
    def status(self) -> dict[str, tuple[str, str]]:
        """{section: (state, sentence)}; state is "ok", "todo" (needs input), "warn" or "run"."""
        problem = self.problem()
        out = {"site": ("ok", f"{problem.ion}, {problem.group or 'no symmetry'}")}
        if problem.group is None:
            out["site"] = ("warn", "no point group: all 27 parameters are allowed")
        free = len(problem.free) or (len(_cf_names(problem)) if is_auto(problem) else 0)
        out["parameters"] = (("ok", f"{free} free") if free else ("todo", "no parameter is free"))
        errors = [n for n in self.names
                  if (f := self.loaded(n)) is not None and f.error]
        count = len(self.names) + bool(problem.levels)
        if errors:
            out["data"] = ("warn", f"cannot be read: {', '.join(errors)}")
        elif not count:
            out["data"] = ("todo", "no data yet")
        else:
            out["data"] = ("ok", f"{count} data set{'s' if count > 1 else ''}")
        if self.running:
            out["fit"] = ("run", "running")
        elif self.fit_error:
            out["fit"] = ("warn", "the last fit failed")
        elif found := self.blockers():
            out["fit"] = ("todo", found[0])
        else:
            out["fit"] = ("ok", "ready" if self.result is None else "done")
        if self.result is None:
            out["result"] = ("todo", "no fit yet")
        elif self.stale:
            out["result"] = ("warn", "out of date: run again")
        elif (kind := claim(self.result)[0]) in ("failed", "open", "several"):
            out["result"] = ("warn", {"failed": "no acceptable fit", "open": "not all parameters "
                             "are determined", "several": "several solutions fit the data"}[kind])
        elif self.result.misfit:
            out["result"] = ("warn", "the model misses data: errors enlarged")
        elif kind == "local":
            out["result"] = ("warn", "one start only: other solutions were not looked for")
        elif kind != "single":
            out["result"] = ("warn", "see the result page")
        elif found := messages(self.result)[0]:
            out["result"] = ("warn", f"{len(found)} warning{'s' if len(found) > 1 else ''}")
        else:
            chi2 = chi2_text(self.result.chi2, 4)
            out["result"] = ("ok", f"chi2 = {chi2}, dof = {self.result.dof}")
        return out


# ---------------------------------------------------------------- paths of a saved project

def _fingerprint(doc: dict) -> str:
    return json.dumps(doc, sort_keys=True)


def _relocated(doc: dict, old: Path, new: Path) -> dict:
    """A copy of the document whose relative file names start at ``new`` instead of ``old``;
    files inside the new folder are named relative to it."""
    def placed(file: str) -> str:
        whole = (Path(file) if Path(file).is_absolute() else old / file).resolve()
        if whole.is_relative_to(new):
            return whole.relative_to(new).as_posix()
        return io._relative(whole, new)

    doc = copy.deepcopy(doc)
    entries = []
    for entry in doc.get("data", []):
        moved = io._moved(entry, old, new)
        moved["file"] = placed(entry["file"])
        if "others" in entry:
            moved["others"] = {placed(k): v for k, v in entry["others"].items()}
        entries.append(moved)
    if entries:
        doc["data"] = entries
    return doc


def _relocated_off(off: dict, old: Path, new: Path) -> dict:
    """The switched-off steps, with the files that they name moved in the same way."""
    out = {}
    for name, steps_ in off.items():
        entry = {"file": "x", "recipe": {"steps": [copy.deepcopy(s) for _, s in steps_]}}
        moved = io._moved(entry, old, new)["recipe"]["steps"]
        out[name] = [(i, s) for (i, _), s in zip(steps_, moved)]
    return out


def _is_report_folder(found: list[Path]) -> bool:
    """Is this the contents of a folder that write_report made, and nothing else?"""
    names = {p.name for p in found}
    if not {"report.html", "repeat.py", "parameters.csv", "project.json"} <= names:
        return False
    if any(n not in ("report.html", "repeat.py", "parameters.csv", "project.json", "data")
           and not (n.startswith("data_") and n.endswith(".csv")) for n in names):
        return False
    try:
        with open(next(p for p in found if p.name == "report.html"), encoding="utf-8",
                  errors="replace") as file:
            return "<title>starkfield fit report" in file.read(2000)
    except OSError:
        return False


# ---------------------------------------------------------------- what a result claims

#: state of a result: (word, name of its icon)
STATES = {"failed": ("no acceptable fit", "error"), "open": ("not determined", "todo"),
          "several": ("several solutions", "fork"), "local": ("one start only", "point"),
          "single": ("one solution", "ok")}


#: solutions listed until the rest is asked for
FEW = 5
#: the columns that a misfit adds to a table of solutions: (key of a solution, what it says)
MISFIT_COLUMNS = (
    ("distance", "How much worse than the best (below 0: better): the difference in chi2, with the "
                 "part of each data set divided by its misfit factor"),
    ("z", "That difference divided by how much it scatters from point to point: a small value means "
          "that the data do not tell the two apart"))


#: a difference of chi2 up to this is none: the two solutions fit equally well
SAME = 1e-6
#: what a solution says of itself that is not the one shown first (fit._claims.not_best_text)
_NOT_BEST = re.compile(r"This is not the best solution of the fit, whose chi2 is .*? times the "
                       r"scatter of that difference\.")


def claim(result) -> tuple[str, str]:
    """(state, sentence) of a result: "failed", "open", "several", "local" or "single" (or one that
    a later fit adds). The fit states both itself; for a solution that is not the one shown first,
    "worse by nothing" is put in words and the next sentence gets its capital."""
    text = result.state_text or ""
    if found := _NOT_BEST.match(text):
        first = found[0]
        if abs(result.solutions[0]["distance"]) <= SAME:              # the chosen one comes first
            first = "This solution fits as well as solution 1."
        text = f"{first} {sentence(text[found.end():].strip())}".strip()
    return result.state or "", text


def tone(result) -> tuple[str, str]:
    """(colour role, icon) of the claim: "error", "warn" or "info"; a misfit is a warning. No icon
    for a state that is not in STATES: its sentence says what it is."""
    kind = claim(result)[0]
    if kind == "failed":
        return "error", STATES[kind][1]
    if kind not in STATES:
        return "info", ""
    if kind == "single" and result.misfit:
        return "warn", "warn"
    return ("info" if kind == "single" else "warn"), STATES[kind][1]


def messages(result) -> tuple[list[str], list[str]]:
    """(warnings, notes) of a result for a page that shows its claim first: a warning that only
    repeats the claim is left out."""
    said = (result.state_text or "").lower()
    return ([t for t in result.warnings if t.lower() != said], list(result.notes or []))


def set_messages(data) -> tuple[list[str], list[str]]:
    """(warnings, notes) of a data set, sorted as a fit sorts them."""
    warnings, notes = [], []
    for text in data.notes:
        (warnings if text.removeprefix(f"{data.name}: ").startswith(_WARNED) else notes).append(text)
    return warnings, notes


def misfit_note(result) -> str:
    """Which sets made the error bars larger, and by what; "" where none did."""
    if not result.misfit or result.state == "failed":
        return ""
    sets = []
    for name, factor in result.misfit.items():
        estimated = (result.sigmas or {}).get(name, (0, False))[1]
        sets.append(f"'{name}' (its share of the squared errors times {factor:.3g}"
                    + ("; its sigma, estimated from the residuals, is enlarged already)"
                       if estimated else ")"))
    return f"Error bars enlarged because the model misses data: {', '.join(sets)}."


def level_numbers(result) -> dict:
    """What crystal-field papers quote of the level energies of a result: {"offset": their zero of
    energy, "auto" resolved, "rms": of calculated - observed (cm^-1), "sigma": the root of the sum
    of squares over the degrees of freedom, or None}; {} for a fit without level energies.
    sigma is for a fit of level energies alone."""
    problem = result.problem
    if "levels" not in problem.level_problems:
        return {}
    lp, h = problem._level_problem("levels", result.x)
    match = result.match[list(problem.level_problems).index("levels")]
    rms, sigma = lp.spread(lp.residual(h, match), result.dof if len(result.sets) == 1 else 0)
    return {"offset": lp.offset, "rms": no_rounding(rms) if math.isfinite(rms) else None,
            "sigma": no_rounding(sigma) if math.isfinite(sigma) else None}


def level_summary(result, unit: str = "cm^-1") -> str:
    """:func:`level_numbers` in words, in ``unit``; "" for a fit without level energies."""
    found = level_numbers(result)
    if not found or found["rms"] is None:
        return ""
    f = unit_factor("cm^-1", unit)
    text = f"Level energies: rms of calculated - observed = {found['rms'] * f:.4g} {unit}"
    if found["sigma"] is not None:
        text += (f", sigma = {found['sigma'] * f:.4g} {unit} (root of the sum of their squares over "
                 f"{result.dof} degrees of freedom)")
    return f"{text}. Zero of energy: {_ZERO[found['offset']]}."


def _same_levels(old, new) -> bool:
    """Equal up to the rounding of a change of unit."""
    if isinstance(old, Mapping) != isinstance(new, Mapping):
        return False
    if isinstance(old, Mapping):
        return old.keys() == new.keys() and all(_same_levels(old[k], new[k]) for k in old)
    if isinstance(old, list):
        return len(old) == len(new) and all(map(_same_levels, old, new))
    if isinstance(old, (int, float)) and isinstance(new, (int, float)):
        return abs(old - new) <= 1e-8 * max(abs(old), 1.0)
    return old == new


# ---------------------------------------------------------------- what is plotted

_KIND_AXIS = {"optical-spectrum": "energy (cm^-1)", "neutron-spectrum": "energy transfer (meV)",
              "magnetization": "B (T)", "susceptibility": "T (K)", "heat-capacity": "T (K)",
              "g-values": "datum", "resonance-fields": "datum"}


def plot_series(data) -> dict:
    """What a data set looks like on a plot: x, y, sigma (None if it is to be estimated), group
    (curve number by temperature, or zeros), xlabel, ylabel. In the units of the data; the axis
    in cm^-1, meV, T or K."""
    y = np.asarray(data.to_data(data.y), float)
    n = len(y)
    x = np.arange(n, dtype=float) if data.axis is None else np.asarray(data.axis, float)
    group, group_name = np.zeros(n), ""
    xlabel = _KIND_AXIS.get(data.kind, "x" if data.axis is not None else "datum")
    if data.kind == "magnetization":
        if np.ptp(data.B) == 0 and np.ptp(data.T) > 0:
            x, xlabel = data.T, "T (K)"
        else:
            group, group_name = data.T, "T"
    unit = getattr(data, "units", {}).get("y", "")
    name = {"magnetization": "M", "susceptibility": "susceptibility", "heat-capacity": "C",
            "optical-spectrum": "signal", "neutron-spectrum": "intensity", "g-values": "|g|",
            "resonance-fields": "resonance field"}.get(data.kind, "value")
    return {"x": x, "y": y, "group": group, "group_name": group_name, "xlabel": xlabel,
            "ylabel": f"{name} ({unit})" if unit else name,
            "sigma": np.asarray(data.shape / data.factor) if data.known else None}


def fit_series(result, name: str) -> dict | None:
    """calculated, sigma and residual (data - fit)/sigma of a data set of a result."""
    curves = result.curves()
    if name not in curves:
        return None
    curve = curves[name]
    observed = np.asarray(curve["observed"], float)
    calculated = np.asarray(curve["calculated"], float)
    sigma = np.broadcast_to(np.asarray(curve["sigma"], float), observed.shape)
    return {"observed": observed, "calculated": calculated, "sigma": sigma,
            "residual": (observed - calculated) / sigma}


def model_lines(result, name: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """The calculated curve of a data set on a fine grid, [(x, y)]: one line for each curve of the
    set and each stretch of its data, where a new stretch begins at a step of the axis of more than
    three times the median step. A stretch of one point is that point alone. Empty for a set
    without an abscissa. x and y are those of :func:`plot_series`."""
    data = next((s for s in result.problem.data if s.name == name), None)
    if data is None or data.axis is None or name not in result.curves():
        return []
    shown = plot_series(data)["x"]
    against_t = data.kind == "magnetization" and np.ptp(data.B) == 0 and np.ptp(data.T) > 0
    if against_t:
        curves = [(0, np.arange(len(data)))]        # one curve against T
        at_data = result.curve(name, data.T, 0)     # a line that misses its own points is
        if not np.allclose(at_data, result.curves()[name]["calculated"], rtol=1e-4):
            return []                               # not drawn: the points are marked
    else:
        curves = [(int(n), np.flatnonzero(data.series == n)) for n in np.unique(data.series)]
    out = []
    for number, rows in curves:
        x = np.unique(shown[rows])
        steps = np.diff(x)
        median = float(np.median(steps)) if len(steps) else 0.0
        stretches = np.split(x, np.flatnonzero(steps > 3 * median) + 1)
        fine = max(median / 5, float(np.ptp(x)) / 2000) or 1.0     # at most some thousand points
        grids = [np.linspace(s[0], s[-1], int(np.ceil((s[-1] - s[0]) / fine)) + 1)
                 for s in stretches]
        values = result.curve(name, np.concatenate(grids), number)
        out += zip(grids, np.split(values, np.cumsum([len(g) for g in grids])[:-1]))
    return out


def calculated_levels(problem: Problem, params: Mapping) -> list[dict]:
    """{multiplet, energy above the lowest (cm^-1), degeneracy, irrep} of every level."""
    scheme = problem.hamiltonian.solve(dict(params), k=problem.k)
    low = scheme.energies.min()
    return [{"multiplet": m.label, "energy": float(scheme.energies[i] - low),
             "degeneracy": int(scheme.degeneracy[i]), "irrep": scheme.irreps[i] or ""}
            for m in scheme.multiplets() for i in m.indices]


def observed_levels(problem: Problem) -> list[dict]:
    """{multiplet or None, energy (cm^-1)} of the observed levels of the project."""
    levels = problem.levels or {}
    groups = levels.items() if isinstance(levels, Mapping) else [(None, levels)]
    out = []
    for label, group in groups:
        for v in group:
            energy = v.get("energy") if isinstance(v, Mapping) else v
            if energy is not None:
                multiplet = v.get("multiplet", label) if isinstance(v, Mapping) else label
                out.append({"multiplet": multiplet, "energy": float(energy)})
    return out


def parameter_results(result) -> list[dict]:
    """{name, value, error (None if there is none), note, unscaled (the error from the sigmas
    alone where a misfit enlarged it, else None)} of the free parameters of a result."""
    errors = result.errors
    weak = set(result.weak or ())
    failed = result.state == "failed"
    unscaled = result.unscaled_errors if result.misfit else {}
    out = []
    for name, value in result.values.items():
        error = errors[name]
        note = ""
        if failed:
            error, note = None, "no acceptable fit"
        elif not np.isfinite(error):
            error = None
            if name in result.optimality.active:
                note = "at a bound: no error bar"
            else:
                note = "not determined"
        elif name in weak:
            note = "not determined"
        alone = unscaled.get(name, np.nan)
        out.append({"name": name, "value": value, "error": error, "note": note,
                    "unscaled": alone if error is not None and np.isfinite(alone) else None})
    return out


def information(result) -> tuple[list[str], list[tuple[str, list[float]]]]:
    """(cases, [(parameter, error in each case)]): "all data", then without each data set."""
    cases = list(next(iter(result.information.values())))
    headers = ["all data" if c == "all" else f"without {c}" for c in cases]
    return headers, [(n, [row[c] for c in cases]) for n, row in result.information.items()]
