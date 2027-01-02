# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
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
import difflib
import inspect
import json
import linecache
import logging
import math
import re
import shlex
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .. import check, io, prepare
from .._citation import MARK, MARKED
from ..cif import CIFError, read_cif
from .._steps import file_hash
from ..field import convert, unit_factor
from .._curves import SEVERAL
from ..fit.data import _WARNED
from ..fit.result import _ZERO, chi2_text
from ..fit.datasets import kinds
from ..freeion import free_ion
from ..io import Problem, parse_problem, save_problem
from ..ion import Ion
from ..prepare import Prepared, candidate_sites
from ..readers import _part_name, read_all
from ..recipe import Recipe, canonical, find, propose, steps, user_folder
from ..symmetry import HERMANN_MAUGUIN, PointGroup, canonical_name
from . import forecast
from .job import FitJob, Job, warnings_of_package
from .names import KINDS, minus, parameter, plain, sentence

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
           "command_text", "Option", "OPTION_HELP", "option", "option_specs", "in_window", "chi2_notes",
           "in_unit", "column_units", "step_specs", "step_text",
           "steps", "user_folder", "Shown", "tie_text", "stevens_exists", "claim", "tone", "level_numbers", "level_summary",
           "messages", "set_messages", "misfit_note", "model_lines", "STATES",
           "FEW", "MISFIT_COLUMNS", "asked_in", "asked_option", "ignore_named", "direction_text", "line_groups",
           "line_table", "set_chi2", "STARTS", "cif_sites", "start_project", "advise",
           "questions_for", "general_questions", "data_questions", "advice_targets", "columns_without_unit",
           "explain_choices",
           "equivalent_note", "group_shown", "group_symbol", "setting_choices", "setting_of", "EXPLAIN_SECONDS",
           "package_warning", "extra_warnings", "line_ranges"]

UNITS = ("cm^-1", "meV", "K", "GHz", "THz")
CONVENTIONS = ("starkfield", "carnall", "stevens", "ar")
FREE_ION_SETS = ("LaF3", "LiYF4")
NEAREST = 4                              # multiplets named when one is not found

#: the file beside a project that keeps the conditions of its predictions, and what a project
#: without one has
_SIDECAR = "starkfield-window-prediction"
_NO_PREDICTION = {"quantity": "levels", "entries": {}, "in_report": False}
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

#: unit of a frequency -> the value below which an EPR spectrometer has it (2 THz)
_EPR_BELOW = {"GHz": 2000.0, "THz": 2.0, "cm^-1": 2000.0 / 29.9792458}

#: argument of a kind -> units of a whole sample, which the step "molar" converts
SAMPLE_UNITS = {"M": ("emu", "emu/g", "A m^2", "A m^2/kg"), "chi": ("emu", "emu/g", "A m^2", "A m^2/kg"),
                "C": ("J/K", "mJ/K", "uJ/K")}

#: kind of data -> name in words, and the short name that a new data set gets
KIND_TITLES = {kind: (KINDS[kind], short) for kind, short in (
    ("levels", "levels_file"), ("optical-spectrum", "optical"), ("neutron-spectrum", "neutron"),
    ("magnetization", "magnetization"), ("susceptibility", "susceptibility"),
    ("heat-capacity", "heat_capacity"), ("g-values", "g"), ("resonance-fields", "epr"),
    ("lines", "lines"), ("epr-spectrum", "epr_spectrum"))}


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
    warnings: list = field(default_factory=list)     # of the package while it read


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
        with warnings_of_package(out.warnings.append):
            out.data = problem._data_set(entry)
    except (ValueError, KeyError, ImportError, OSError) as error:
        out.error = str(error.args[0] if isinstance(error, KeyError) else error)
    return out


# ---------------------------------------------------------------- options of a kind of data

#: option of a data set -> (label, tool tip)
OPTION_HELP = {
    "T": ("Temperature (K)", "Sample temperature of the measurement"),
    "sigma": ("Sigma of the data", "One standard deviation, or a part of each value as 0.5% "
              "(bulk quantities and g values; of the values after the steps, and a value below 1 % "
              "of the largest counts as 1 % of it); empty: estimated from the residuals, and chi2 "
              "then tests nothing"),
    "Ei": ("Incident energy Ei (meV)", "Always in meV, whatever the unit of the energy axis. "
           "Empty: the data are taken as already multiplied by ki/kf"),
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
    "field_unit": ("Unit of the field", "T, mT, G, Oe, kOe or kG"),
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
    # observed lines and field-swept EPR
    "B": ("Field B", "One field for all lines, if no column gives it; empty: zero field"),
    "directions": ("Direction of B", "x, y, z or [a, b, c] in the crystal frame, for all lines"),
    "width": ("Line width (FWHM)", "Full width at half height of the absorption line, in the unit "
              "below; empty: fitted"),
    "width_unit": ("Unit of the width", "mT (in field) or GHz (in frequency)"),
    "shape": ("Line shape", ""),
    "eta": ("Lorentzian part", "Of a pseudo-Voigt line, 0 to 1"),
    "derivative": ("First derivative", "What a continuous-wave spectrometer records"),
    "b1": ("Microwave field", "perpendicular or parallel to the static field"),
    "points": ("Points of the powder average", "Directions in cos(theta); twice as many in phi"),
    # asked by shipped recipes
    "at_0": ("Field direction at angle 0", "x, y or z in the crystal frame"),
    "at_90": ("Field direction at 90 degrees", "x, y or z in the crystal frame"),
    "detectors": ("Detector file (SPE)", "file:NAME.phx or file:NAME.par, beside the data"),
    "geometry": ("Geometry of the spectrometer", "direct or indirect; empty: from the file"),
    "ki_over_kf": ("Intensities already times ki/kf", "yes or no; needed if the file does not "
                   "say"),
    "curve": ("Curve of a series", "The value of the second axis to take; together: the rows "
              "are repeats of one measurement"),
    "ignore": ("Leave out column", "A column of the file that the recipe does not use"),
    "zeros": ("Points 0 +- 0 are", "counted: measured, nothing counted; missing: not measured; "
              "detectors: whole detectors of zeros are missing, the rest counted"),
    "background_zeros": ("Points 0 +- 0 of the background are", "as for the data; empty: the "
                         "same answer as for the data"),
}
OPTION_CHOICES = {"background": ("constant", "linear"), "kind": ("absorption", "emission"),
                  "quantity": ("chi", "chiT", "inverse"), "elastic": ("exclude", "fit"),
                  "field_unit": ("T", "mT", "G", "Oe", "kOe", "kG"), "medium": ("air", "vacuum"),
                  "offset": ("auto", "ground", "common", "multiplet"),
                  "direction": ("x", "y", "z"), "at_0": ("x", "y", "z"),
                  "at_90": ("x", "y", "z"), "width_unit": ("mT", "GHz"),
                  "shape": ("gaussian", "lorentzian", "pseudo-voigt"),
                  "b1": ("perpendicular", "parallel"), "geometry": ("direct", "indirect"),
                  "ki_over_kf": ("yes", "no"),
                  "zeros": ("counted", "missing", "detectors"),
                  "background_zeros": ("counted", "missing", "detectors"),
                  "energy_unit": ("cm^-1", "meV", "K", "THz", "GHz", "nm", "nm_air")}
#: what a recipe asks for in another sense than the option of a data set of the same name
_ASKED_HELP = {"chi0": ("Diamagnetic term (emu/mol)",
                       "Subtracted from the data; per mole of magnetic ion, negative; 0: none")}
_KIND_TIPS = {("lines", "direction"): "x, y or z, or [a, b, c] in the crystal frame, for all lines; "
              "not needed if the file gives the direction or there is no field"}
#: an argument of the same name that means something else in one kind of data
_KIND_LABELS = {("neutron-spectrum", "direction"): (
    "Direction of Q", "x, y, z or [a, b, c] in the crystal frame; empty: a powder average")}
#: option that states a unit -> the column argument that sets it when the column has its own
_UNIT_OPTIONS = {"levels": {"unit": "levels"}, "optical-spectrum": {"unit": "energy"},
                 "neutron-spectrum": {"unit": "energy"},
                 "magnetization": {"unit": "M", "field_unit": "B"},
                 "susceptibility": {"unit": "chi"}, "heat-capacity": {"unit": "C"},
                 "resonance-fields": {"unit": "fields"},
                 "lines": {"unit": "energy", "field_unit": "B"}, "epr-spectrum": {"unit": "fields"}}
#: options that are not for a form
_HIDDEN = {"name", "priors", "A", "form_factor", "quadrature", "populated", "local"}
#: and those of one kind: columns of data, or what the kind refuses
_KIND_HIDDEN = {"lines": {"assignment", "intensity", "intensity_sigma"}}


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
    if key not in OPTION_HELP and key.endswith("_unit"):       # "ask:NAME_unit" of a column
        text, tip = f"Unit of the column {key[:-5]!r}", "The unit that the column is in"
    return Option(key, text, tip, default, required)


def asked_option(key: str, required: bool = False, kind: str = "") -> Option:
    """:func:`option` of a value that a recipe asks for with "ask:NAME"."""
    spec = option(key, required=required)
    if (kind, key) in _KIND_LABELS:
        return replace(spec, label=_KIND_LABELS[kind, key][0], tip=_KIND_LABELS[kind, key][1])
    if tip := _KIND_TIPS.get((kind, key)):
        return replace(spec, tip=tip)
    if key not in _ASKED_HELP:
        return spec
    label, tip = _ASKED_HELP[key]
    return replace(spec, label=label, tip=tip)


def asked_in(message: str) -> list[str]:
    """The entries that a refusal of a recipe asks for, by its "NAME=": "(ignore=Field)" is
    ["ignore"]. Only names that the program has a field for."""
    return [n for n in dict.fromkeys(re.findall(r"\b([A-Za-z_]\w*)=", message))
            if n in OPTION_HELP or n.endswith("_unit")]


def ignore_named(message: str) -> str:
    """The column that a refusal offers to leave out, or ""."""
    found = re.search(r"\(ignore=((?:[^()]|\([^()]*\))+)\)", message)
    return found[1] if found else ""


def in_window(message: str, kind: str = "") -> str:
    """A refusal with the option names in its brackets replaced by the labels of the window's
    entries, "(T=...)" by "(see the entry 'Temperature (K)')"."""
    message = message.replace("(units=...)", "(see the unit of the column, under Columns)")

    def labels(found) -> str:
        if not (names := asked_in(found[0])):
            return found[0]
        said = ", ".join(f"'{asked_option(n, kind=kind).label}'" for n in names)
        return f"(see the {'entry' if len(names) == 1 else 'entries'} {said})"
    return re.sub(r"\((?:[A-Za-z_]\w*=(?:[^()]|\([^()]*\))*)\)", labels, message)


#: option whose number is in a unit of the data -> which unit
_IN_UNIT = {"resolution": "energy", "fwhm": "energy", "gamma": "energy", "shift": "energy",
            "elastic_shift": "energy", "elastic_window": "energy", "sigma": "y", "field": "field",
            "B": "field", "b_max": "fields"}
#: kind -> the units that its options take where neither the file nor the user states one
_USUAL_UNITS = {"levels": {"y": "cm^-1"}, "optical-spectrum": {"energy": "cm^-1"},
                "neutron-spectrum": {"energy": "meV"}, "magnetization": {"y": "mu_B"},
                "susceptibility": {"y": "emu/mol", "field": "T"},
                "heat-capacity": {"y": "J/(mol K)", "field": "T"},
                "resonance-fields": {"y": "T", "fields": "T"},
                "lines": {"energy": "cm^-1", "y": "cm^-1", "field": "T"}}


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
    if (kind == "optical-spectrum" and which == "energy") or (kind == "lines" and spec.key ==
                                                              "shift"):
        known["energy"] = "cm^-1"
    unit = known.get(which)
    if unit is None:
        unit = "unit of the data" if which == "y" else ""
    return replace(spec, label=f"{spec.label} ({unit})") if unit else spec


#: kind -> the argument that holds its data
_DATA_ARGUMENT = {"levels": "levels", "optical-spectrum": "signal", "neutron-spectrum": "intensity",
                  "magnetization": "M", "susceptibility": "chi", "heat-capacity": "C",
                  "resonance-fields": "fields", "lines": "energy", "epr-spectrum": "signal"}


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
    hidden = _HIDDEN | _KIND_HIDDEN.get(kind, set())
    out = [option(key, None if p.default is p.empty else p.default, p.default is p.empty)
           for key, p in inspect.signature(cls.__init__).parameters.items()
           if key != "self" and key not in taken and key not in hidden
           and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
    out = [replace(o, label=_KIND_LABELS[kind, o.key][0], tip=_KIND_LABELS[kind, o.key][1])
           if (kind, o.key) in _KIND_LABELS else o for o in out]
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
    fields = having("Oe", "kOe", "T", "mT", "G", "kG")
    words = {n.lower(): n for n in (*table.columns, *table.text)}
    if fields and not (temperature or moment or molar):
        def values(name):
            return table.columns[name][np.isfinite(table.columns[name])]

        def steady(name):                      # one value throughout the file
            v = values(name)
            return not len(v) or np.ptp(v) <= 1e-3 * np.abs(v).max()

        def frequency(name):                   # that of a sweep: one value of a spectrometer
            return (units[name] in _EPR_BELOW and steady(name)
                    and np.abs(values(name)).max() < _EPR_BELOW[units[name]])
        position = having("cm^-1", "GHz", "THz", "nm", "nm_air")
        names = _COLUMN_NAMES["signal"] + _COLUMN_NAMES["intensity"]
        signal = next((n for n in table.columns
                       if "".join(filter(str.isalpha, n.lower())) in names), None)
        # a signal in a field that is swept, at one frequency, is a sweep; a signal in one
        # field is a spectrum, which the light units below find
        if signal and "assignment" not in words and not steady(fields[0]) \
                and all(map(frequency, position)):
            return "epr-spectrum", f"column {fields[0]!r} is a field and {signal!r} a signal"
        if "assignment" in words or position and not (signal and steady(fields[0])):
            return "lines", f"column {fields[0]!r} is a field beside line positions"
    if "assignment" in words and having("cm^-1", "meV", "GHz", "THz", "nm", "nm_air"):
        return "lines", "the file has a column of assignments"
    if heat and temperature:
        return "heat-capacity", f"column {heat[0]!r} is a heat capacity"
    if (moment or molar) and temperature:
        fields = having("Oe", "kOe", "T", "mT", "G", "kG")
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
    index = _part_name(info.tables, part) if len(info.tables) > 1 else None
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
        index = _part_name(info.tables, part) if len(info.tables) > 1 else None
        recipe = propose(info.path, kind, info.format, part=index)[0]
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
        found = [n for n, short in plain.items() if short in names and n not in used
                 and not (argument == "energy" and n == "e")]    # "e" is mostly the error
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
    # a multiplet that the ion does not have would stop only the fit
    named = [(key, value) for key in ("initial", "upper")
             if isinstance(value := getattr(data, key, None), str)]
    if isinstance(window := getattr(data, "window", None), str):    # of an optical spectrum
        named.append(("upper" if data.emission else "initial", window))
    if named:
        scheme = problem.hamiltonian.solve(problem._known(), k=problem.k)
        for key, value in named:
            try:
                scheme.multiplet(value)
            except ValueError as error:
                raise ValueError(f"{name}: {_multiplet_refusal(scheme, value, str(error))} "
                                 f"({key}=...)") from None
    return problem.data[-1], data


def _multiplet_refusal(scheme, wanted: str, said: str) -> str:
    """The refusal of a multiplet that the ion does not have, with the few nearest names."""
    if not said.startswith("no multiplet"):
        return said                                       # it exists, above the truncation
    names = [m.label for m in scheme.multiplets()]
    close = difflib.get_close_matches(wanted.replace(" ", ""), names, n=NEAREST, cutoff=0.4)
    close += [n for n in names if n not in close][: NEAREST - len(close)]
    listed = [n for n in names if n in close]             # by energy
    others = len(names) - len(listed)
    rest = f" ({others} others)" if others else ""
    return f"the ion has no multiplet {wanted!r}. The nearest names: {', '.join(listed)}{rest}"


# ---------------------------------------------------------------- the start of a project

#: how a project starts -> its title
STARTS = {"cif": "From a crystal structure (CIF)",
          "parameters": "From published parameters",
          "levels": "From observed levels"}


def cif_sites(path: str | Path) -> tuple[list[tuple[str, str]], list[str]]:
    """([(label, element) of every site of a CIF file], [labels that can hold a magnetic ion])."""
    name = Path(path).name
    try:
        crystal = read_cif(path)
    except (CIFError, OSError, KeyError) as error:
        why = getattr(error, "strerror", None) or error
        raise ValueError(f"cannot read {name} as a CIF file: {why}") from None
    return [(s.label, s.element) for s in crystal.sites], candidate_sites(crystal)


def _number(text: str, what: str) -> float:
    try:
        value = float(text.strip().replace("\u2212", "-"))
    except ValueError:
        raise ValueError(f"{what}: {text.strip()!r} is not a number; write decimals with a "
                         "point") from None
    if not math.isfinite(value):
        raise ValueError(f"{what}: the number must be finite")
    return value


def _named_values(text: str, what: str, example: str) -> dict[str, float]:
    """{name: number} from lines "B20 = -216", "B20: -216" or "B20 -216", also several on one
    line with commas or semicolons between them."""
    out = {}
    for part in re.split(r"[,;\n]", text):
        part = part.split("#")[0].strip()
        if not part:
            continue
        found = re.fullmatch(r"([^\s=:]+)\s*(?:[=:]|\s)\s*(\S+)", part)
        if not found:
            raise ValueError(f"cannot read {part!r}: write one {what} as in {example!r}")
        if found[1] in out:
            raise ValueError(f"{found[1]} is given twice")
        out[found[1]] = _number(found[2], found[1])
    return out


def _level_lines(text: str) -> dict | list:
    """Levels from lines "multiplet: energies", as a problem file holds them; lines without
    "multiplet:" form one list."""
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
        raise ValueError("either every line names its multiplet (\"2F7/2: 0 231\"), or none does")
    return levels[""] if "" in levels else levels


def start_project(how: str, values: Mapping[str, str]) -> Prepared:
    """:mod:`starkfield.prepare` from what was typed: how is "cif" (file, site, ion, charges,
    rmax), "parameters" (ion, convention, unit, basis, group, text) or "levels" (ion, unit,
    group, text). Nothing that the publication states is guessed: ion, convention and unit must
    be chosen."""
    got = {k: str(v or "").strip() for k, v in values.items()}

    def need(key: str, sentence_: str) -> str:
        if not got.get(key):
            raise ValueError(sentence_)
        return got[key]

    if how == "cif":
        path = need("file", "choose the CIF file")
        charges = _named_values(got.get("charges", ""), "charge", "O = -2")
        rmax = _number(got["rmax"], "Largest ligand distance") if got.get("rmax") else None
        try:
            return prepare.from_cif(path, got.get("site") or None, got.get("ion") or None,
                                    charges=charges or None, rmax=rmax)
        except OSError as error:
            raise ValueError(f"{Path(path).name}: {error.strerror or error}") from None
    ion = need("ion", "choose the ion")
    unit = need("unit", "choose the unit of the published values" if how == "parameters"
                else "choose the unit of the levels")
    group = got.get("group") or None
    if how == "parameters":
        convention = need("convention", "choose the convention of the published values: the "
                          "paper states it")
        params = _named_values(need("text", "type the parameters, one per line"), "parameter",
                               "B20 = -216")
        return prepare.from_parameters(ion, params, convention=convention, unit=unit, group=group,
                                       basis=got.get("basis") or "full")
    if how == "levels":
        levels = _level_lines(need("text", "type the observed levels, one multiplet per line"))
        return prepare.from_levels(ion, levels, group=group, unit=unit)
    raise ValueError(f"unknown way to start a project {how!r}")


# ---------------------------------------------------------------- repeating a fit

#: option of a fit -> the flag of "starkfield fit", where the two differ
_FLAGS = {"n_starts": "starts", "max_seconds": "max-seconds"}


def command_text(project: str, options: Mapping) -> str:
    """The command line that repeats a fit of the window."""
    words = ["starkfield", "fit", project]
    for key, value in options.items():
        words += [f"--{_FLAGS.get(key, key)}", str(value)]
    return " ".join(w if w.startswith("-") else shlex.quote(w) for w in words)


def script_text(project: str, options: Mapping) -> str:
    """A Python script that repeats the fit; ``project``: its path from the folder of the
    script."""
    arguments_ = ", ".join(f"{k}={v!r}" for k, v in options.items())
    return (f"# {MARK}\n"
            '"""Repeats the fit of the desktop program."""\n'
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
        self.predicting: Job | None = None
        self.explaining: Job | None = None
        self.options: dict = {"method": "multistart", "seed": 0}
        self._reset(new_document("optical"), None)

    def _reset(self, doc: dict, path: Path | None, off: dict | None = None) -> None:
        self.stop_fit()
        self.stop_prediction()
        self.stop_explain()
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
        self._start_notes: list[str] = []
        self._start_site: tuple = (None, None)
        self.fit_log: list[str] = []                # warnings of the package during the fit
        self.prediction_settings = self._read_prediction(path)
        self._saved_prediction = copy.deepcopy(self.prediction_settings)
        self.predicting = self.explaining = None
        self.prediction, self.prediction_of = None, None
        self._predicted = self._explained = None
        self.explanation_of = None
        self.prediction_error = self.explain_error = self.prediction_note = ""
        self.prediction_log: list[str] = []
        self.explain_log: list[str] = []
        self._levels_of: tuple = (None, [])

    # ------------------------------------------------------------ the start
    def start(self, prepared: Prepared) -> None:
        """A new project from :func:`start_project`: a blank one, and what was prepared as one
        step of undo."""
        doc = prepared.problem.to_dict()
        self._reset(new_document("optical"), None)

        def change(current, off):
            current.clear()
            current.update(copy.deepcopy(doc))
        if not self.edit(change):                   # the same as the blank one
            self.changed()
        self._start_notes = list(prepared.notes)
        self._start_site = self.doc.get("ion"), self.doc.get("group")

    @property
    def start_notes(self) -> list[str]:
        """What was assumed when the project started from a structure, a published set or
        levels. The sentences are kept while the program runs; gone when that step is undone. Of
        a start from a structure the project file names the model (its citation), so what that
        model is stays said after the project is opened again."""
        if self.start_notes_kept:
            notes = list(self._start_notes)
            if (self.doc.get("ion"), self.doc.get("group")) != self._start_site:
                was = ", ".join(v for v in self._start_site if v)
                notes.insert(0, f"These notes were written at the start, for {was}; the ion or "
                                "the point group has changed since.")
            return notes
        source = str(self.doc.get("citation") or "")
        if not source.startswith("start: point charges of "):
            return []
        return [f"This project was started from {source.split(';')[0][7:]}. Values taken from "
                "that point-charge model are an estimate, not a result."]

    @property
    def start_notes_kept(self) -> bool:
        """Are there notes of a start that only this run of the program holds?"""
        return bool(self._start_notes and self._undo)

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
                or self.search != self._saved_search
                or self.prediction_settings != self._saved_prediction)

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
        self.prediction_note = self._write_prediction(path)
        self._saved_prediction = copy.deepcopy(self.prediction_settings)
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
            if "point_charges" in doc:                  # fitted values now, if equal too
                doc["point_charges"] = [n for n in doc["point_charges"]
                                        if not (n in free and n in values)]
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
        if "point_charges" in doc:               # a value that is replaced is no estimate any more
            doc["point_charges"] = [n for n in doc["point_charges"] if doc["parameters"].get(n)
                                    == self.doc["parameters"].get(n)]
        try:
            doc = _parse(doc, self.folder).to_dict()
        except KeyError as error:
            raise ValueError(str(error.args[0])) from None
        if (doc, off) == (self.doc, self.off):
            return False
        if not self._undo:                  # the start was undone and something else is done
            self._start_notes = []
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
        levels = _level_lines(text)
        if isinstance(levels, list):
            new = [io._scaled_level(v, factor) for v in levels]
        else:
            new = {label: [io._scaled_level(v, factor) for v in group]
                   for label, group in levels.items()}

        def change(doc, off):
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
            raise ValueError(f"the data set cannot be read: {in_window(loaded.error)}")
        data = loaded.data
        x = plot_series(data)["x"]
        columns = self.entry(name)["recipe"]["columns"]
        argument = {"magnetization": "B" if np.array_equal(x, getattr(data, "B", None)) else "T",
                    "susceptibility": "T", "heat-capacity": "T",
                    "epr-spectrum": "fields"}.get(data.kind, "energy")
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
                out.append(f"Data set {name}: {in_window(found.error)}")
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
        self.progress, self.fit_error, self.fit_log = None, "", []
        self.job.start()

    def poll(self) -> str:
        """"running", "progress", "done", "error" or "idle"; updates progress and result."""
        if self.job is None or self.job.over:
            return "idle"
        out = "running"
        for kind, content in self.job.poll():
            if kind == "progress":
                self.progress, out = content, "progress"
            elif kind == "log":
                if content not in self.fit_log:
                    self.fit_log.append(content)
            elif kind == "done":
                self.result = content
                self.result_of, self.result_problem, self.result_data = self._job
                self.result_options = dict(self.options)
                self.stop_explain()     # what a search or a prediction said was of the result
                self.explain_error, self.explain_log = "", []                   # before this one
                if not self.predicting_now:
                    self.prediction_error = ""
                    if self.prediction is None:
                        self.prediction_log = []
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
                               overwrite=overwrite, include_outside=include_outside,
                               prediction=self.report_prediction()[0])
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

    # ------------------------------------------------------------ prediction
    @property
    def prediction_quantity(self) -> str:
        return self.prediction_settings["quantity"]

    def set_prediction(self, quantity: str | None = None, key: str | None = None,
                       text: str | None = None, in_report: bool | None = None) -> None:
        """Choose the quantity, type into an entry of the present one (``key``, ``text``), or ask
        for the prediction in the report. Kept with the project."""
        settings = copy.deepcopy(self.prediction_settings)
        if quantity is not None:
            if quantity not in forecast.USES:
                raise ValueError(f"unknown quantity {quantity!r}")
            settings["quantity"] = quantity
        if key is not None:
            here = settings["quantity"]
            typed = settings["entries"].setdefault(here, {})
            text = str(text or "").strip()
            old = forecast.unit_of(here, typed)
            typed.pop(key, None)
            if text != self._start_values(here, typed).get(key, ""):
                typed[key] = text
            if key == "unit":                   # what was typed keeps its meaning
                typed.update(forecast.converted(typed, old, forecast.unit_of(here, typed)))
            if not typed:
                del settings["entries"][here]
        if in_report is not None:
            settings["in_report"] = bool(in_report)
        if settings != self.prediction_settings:
            self.prediction_settings = settings
            self.changed()

    def _parameters_now(self) -> dict:
        """The parameters that the next prediction is made with, for start values only."""
        known = self.problem()._known()
        if self.prediction_source()[0] == "result":
            known |= self.result.values
        return known

    def _multiplets(self) -> list[tuple[str, float, float]]:
        key = self._fingerprint(), id(self.result)
        if self._levels_of[0] != key:
            found: dict[str, list[float]] = {}
            try:
                for level in calculated_levels(self.problem(), self._parameters_now()):
                    found.setdefault(level["multiplet"], []).append(level["energy"])
            except (ValueError, KeyError):               # values are still missing
                found = {}
            self._levels_of = key, sorted(((m, min(e), max(e)) for m, e in found.items()),
                                          key=lambda row: row[1])
        return self._levels_of[1]

    @property
    def multiplets(self) -> list[str]:
        """The multiplets of the calculated levels, lowest first."""
        return [m for m, _, _ in self._multiplets()]

    def _start_values(self, quantity: str, typed: Mapping) -> dict[str, str]:
        needs = self._multiplets() if quantity in ("absorption", "emission") else []
        return forecast.start_values(quantity, typed, self.problem().temperature, needs)

    def prediction_values(self, quantity: str | None = None) -> dict[str, str]:
        """{condition: text} as the entries show them: what was typed, else the start value."""
        quantity = quantity or self.prediction_quantity
        typed = self.prediction_settings["entries"].get(quantity, {})
        return self._start_values(quantity, typed) | typed

    def prediction_source(self) -> tuple[str, str]:
        """("result" or "project", sentence): where the next prediction takes its parameters."""
        if self.result is not None and not self.stale:
            return "result", "From the parameters of the fit result."
        if self.result is None:
            return "project", ("From the values of the project (start values and fixed ones): "
                               "there is no fit yet, so there is no band.")
        return "project", ("The fit result is out of date, so the values of the project are used, "
                           "without a band. Run the fit again to predict from it.")

    def _prediction_stamp(self) -> tuple:
        quantity = self.prediction_quantity
        source = self.prediction_source()[0]
        return (quantity, json.dumps(self.prediction_values(quantity), sort_keys=True), source,
                self._fingerprint(), id(self.result) if source == "result" else 0)

    @property
    def predicting_now(self) -> bool:
        return self.predicting is not None and not self.predicting.over

    def start_prediction(self) -> None:
        """Start predict in its own process; follow it with :meth:`poll_prediction`."""
        if self.predicting_now:
            raise ValueError("a prediction is being calculated; stop it first")
        quantity = self.prediction_quantity
        given = forecast.arguments(quantity, self.prediction_values(quantity), _named_values)
        source = self.prediction_source()[0]
        text = json.dumps({k: v for k, v in self.doc.items() if k != "version"})
        what = (self.result if source == "result"
                else (text, None if self.folder is None else str(self.folder)))
        self.predicting = Job("predict", what, quantity, given)
        self._predicted = self._prediction_stamp(), self.result if source == "result" else None
        self.prediction_error, self.prediction_log = "", []
        self.predicting.start()

    def poll_prediction(self) -> str:
        """"running", "log", "done", "error" or "idle"."""
        if self.predicting is None or self.predicting.over:
            return "idle"
        out = "running"
        for kind, content in self.predicting.poll():
            if kind == "log":
                self.prediction_log.append(content)
                out = "log"
            elif kind == "done":
                self.prediction, self.prediction_of = content, self._predicted
                out = "done"
            else:
                of = self._predicted[1]             # a refusal for an earlier result is over
                self.prediction_error = content if of is None or of is self.result else ""
                self.prediction, out = None, "error"
        return out

    def stop_prediction(self) -> None:
        if self.predicting_now:
            self.predicting.stop()
            self.prediction_error = "The prediction was stopped."

    @property
    def prediction_stale(self) -> str:
        """Why the numbers shown are not those of the present entries, in a sentence; "" if they
        are (or there are none)."""
        if self.prediction is None:
            return ""
        stamp, result = self.prediction_of
        if result is not None and result is not self.result:
            return "These numbers are of an earlier fit result: press Predict again."
        if stamp != self._prediction_stamp():
            return ("The entries or the project have changed since these numbers were calculated: "
                    "press Predict again.")
        return ""

    def prediction_warnings(self) -> list[str]:
        """Warnings of the package while predicting that the prediction itself does not hold."""
        said = [] if self.prediction is None else [*self.prediction.warnings,
                                                   *self.prediction.notes]
        return [t for t in dict.fromkeys(self.prediction_log) if t not in said]

    def save_prediction_csv(self, folder: str | Path, overwrite: bool = False) -> list[Path]:
        if self.prediction is None:
            raise ValueError("there is no prediction yet: press Predict")
        if why := self.prediction_stale:
            raise ValueError(f"No file is written. {why}")
        return self.prediction.to_csv(folder, overwrite)

    def report_prediction(self) -> tuple[object | None, str]:
        """(the prediction that a report of the present result holds, or None; why not)."""
        if not self.prediction_settings["in_report"]:
            return None, ""
        if self.prediction is None:
            return None, "There is no prediction yet: press Predict."
        if self.prediction_of[1] is None or self.prediction_of[1] is not self.result:
            return None, ("These numbers are not from the present fit result, so the report "
                          "does not hold them: press Predict again.")
        if why := self.prediction_stale:
            return None, why
        return self.prediction, ""

    def _read_prediction(self, path: Path | None) -> dict:
        settings = copy.deepcopy(_NO_PREDICTION)
        if path is None:
            return settings
        try:
            found = json.loads(_sidecar(path).read_text(encoding="utf-8"))
            if found.get("format") != _SIDECAR:
                return settings
            if found.get("quantity") in forecast.USES:
                settings["quantity"] = found["quantity"]
            settings["entries"] = {
                q: {k: str(v) for k, v in typed.items() if k in forecast.USES[q]}
                for q, typed in dict(found.get("entries", {})).items() if q in forecast.USES}
            settings["in_report"] = bool(found.get("in_report"))
        except (OSError, ValueError, TypeError, AttributeError):
            pass
        return settings

    def _write_prediction(self, path: Path) -> str:
        """Keep the conditions beside the project file ``path``; "" or why they were not."""
        target = _sidecar(path)
        if target.exists():
            try:
                ours = json.loads(target.read_text(encoding="utf-8")).get("format") == _SIDECAR
            except (OSError, ValueError, AttributeError):
                ours = False
            if not ours:
                return (f"The conditions of the prediction are not saved: {target.name} exists "
                        "and is not a file of this program.")
        elif self.prediction_settings == _NO_PREDICTION:
            return ""
        kept = {"format": _SIDECAR, **MARKED, **self.prediction_settings}
        io.write_text(json.dumps(kept, indent=1), target, overwrite=True)
        return ""

    # ------------------------------------------------------------ explain
    @property
    def explaining_now(self) -> bool:
        return self.explaining is not None and not self.explaining.over

    def start_explain(self) -> None:
        """Start explain on the result; follow it with :meth:`poll_explain`."""
        if self.result is None:
            raise ValueError("there is no result yet: run a fit first")
        if why := self.stale_why:
            raise ValueError(why)
        if self.explaining_now:
            raise ValueError("the search is running; stop it first")
        self.explaining = Job("explain", self.result, EXPLAIN_SECONDS)
        self._explained = self.result
        self.explain_error, self.explain_log = "", []
        self.explaining.start()

    def poll_explain(self) -> str:
        """"running", "log", "done", "error" or "idle"."""
        if self.explaining is None or self.explaining.over:
            return "idle"
        out = "running"
        for kind, content in self.explaining.poll():
            if kind == "log":
                self.explain_log.append(content)
                out = "log"
            elif kind == "done":
                self.explanation_of = self._explained, content
                out = "done"
            else:
                self.explain_error, out = content, "error"
        return out

    def stop_explain(self) -> None:
        if self.explaining_now:
            self.explaining.stop()
            self.explain_error = "The search was stopped; nothing was found out. It can be run again."

    @property
    def explanation(self) -> list[str] | None:
        """The sentences of explain on the present result; None if it was not asked."""
        found = self.explanation_of
        return found[1] if found and found[0] is self.result else None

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
        elif (kind := claim(self.result)[0]) in ("failed", "unfinished", "open", "several"):
            out["result"] = ("warn", {"failed": no_fit(self.result),
                                     "unfinished": no_fit(self.result), "open": "not all parameters "
                             "are determined", "several": "several solutions fit the data"}[kind])
        elif self.result.misfit:
            out["result"] = ("warn", "the model misses data: errors enlarged")
        elif getattr(self.result, "estimates", None):
            out["result"] = ("warn", "point-charge values were held: see the result page")
        elif getattr(self.result, "sigma_doubted", None):
            out["result"] = ("warn", "an assumed sigma is in doubt: give errors")
        elif kind == "local":
            out["result"] = ("warn", "one start only: other solutions were not looked for")
        elif kind != "single":
            out["result"] = ("warn", "see the result page")
        elif found := messages(self.result)[0]:
            out["result"] = ("warn", f"{len(found)} warning{'s' if len(found) > 1 else ''}")
        else:
            chi2 = chi2_text(self.result.chi2, 4)
            out["result"] = ("ok", f"chi2 = {chi2}, dof = {self.result.dof}")
        if self.predicting_now:
            out["predict"] = ("run", "running")
        elif self.prediction_error and self.prediction is None:
            out["predict"] = ("warn", "refused")
        elif self.prediction is None:
            out["predict"] = ("todo", "not calculated")
        elif self.prediction_stale:
            out["predict"] = ("warn", "out of date")
        else:
            out["predict"] = ("ok", "calculated")
        return out


# ---------------------------------------------------------------- the point group as written

#: group with two settings of its axes (or a second one of x) -> the two choices of the window:
#: (words, group as written in the project, setting)
_AXIS_CHOICES = {
    "D2d": (("x along a two-fold axis (-42m)", "-42m", None),
            ("x in a mirror plane (-4m2)", "D2d", "mirror")),
    "D3h": (("two-fold axis along x (-62m)", "-62m", None),
            ("two-fold axis along y (-6m2)", "D3h", "y")),
    "D3": (("two-fold axis along y (312)", "312", None), ("two-fold axis along x (321)", "D3", "x")),
    "C3v": (("mirror normal along y (31m)", "31m", None),
            ("mirror normal along x (3m1)", "C3v", "x")),
    "D3d": (("mirror normal along y (-31m)", "-31m", None),
            ("mirror normal along x (-3m1)", "D3d", "x")),
    "C2": (("two-fold axis along z", "C2", None), ("two-fold axis along y", "C2", "y")),
    "Cs": (("mirror normal along z", "Cs", None), ("mirror normal along y", "Cs", "y")),
    "C2h": (("two-fold axis along z", "C2h", None), ("two-fold axis along y", "C2h", "y")),
    **{cubic: (("z along a cube edge", cubic, None),
               ("z along a body diagonal [111]", cubic, "111"))
       for cubic in ("T", "Th", "O", "Td", "Oh")},
}
#: the groups whose two settings the package tells apart as "stated" or not
_STATED = ("D2d", "D3h", "D3", "C3v", "D3d")


#: the symbol of each setting: (as taken where none is stated, the other)
_SETTING_SYMBOLS = {"D2d": ("-42m", "-4m2"), "D3h": ("-62m", "-6m2"), "D3": ("312", "321"),
                    "C3v": ("31m", "3m1"), "D3d": ("-31m", "-3m1")}


def group_symbol(group: str, setting: str | None) -> str:
    """The Hermann-Mauguin symbol of a group with the axes as they are set."""
    name = canonical_name(group)
    if name not in _SETTING_SYMBOLS:
        return HERMANN_MAUGUIN[name]
    return _SETTING_SYMBOLS[name][PointGroup(group, setting).setting is not None]


def group_shown(group: str | None) -> str | None:
    """The entry of the list of point groups that a written group means: "D2d" for "-42m"."""
    return None if group is None else canonical_name(group)


def setting_choices(group: str | None, setting: str | None) -> tuple[list[tuple[str, str]], str]:
    """([(words, key)], key of the present one) of the choices of the axes of a point group;
    ([], "") where there is none. :func:`setting_of` reads a key."""
    if group is None or (name := canonical_name(group)) not in _AXIS_CHOICES:
        return [], ""
    point = PointGroup(group, setting)
    default, other = _AXIS_CHOICES[name]
    items = [(words, f"{written}|{chosen or ''}") for words, written, chosen in (default, other)]
    if point.setting is not None:
        return items, items[1][1]
    if name not in _STATED or point.setting_stated:
        return items, items[0][1]
    unstated = f"{name}|"
    return [(f"not stated: taken as {default[0].split(' (')[0]}", unstated), *items], unstated


def setting_of(key: str) -> dict:
    """{"group": ..., "setting": ...} of a key of :func:`setting_choices`."""
    group, setting = key.split("|")
    return {"group": group, "setting": setting or None}


# ---------------------------------------------------------------- other parameter sets

def equivalent_note(result) -> str:
    """What a result says in ``.equivalents``, for beside the table of parameters; "" if there is
    no other set. A parameter differs if it is off by more than its error."""
    if result is None or not (others := getattr(result, "equivalents", None)):
        return ""
    errors = result.errors
    differ: list[tuple[str, list[float]]] = []
    for name, value in result.values.items():
        error = errors.get(name)
        if error is None or not np.isfinite(error):
            error = 1e-6 * max(abs(value), 1.0)
        if found := [o[name] for o in others if name in o and abs(o[name] - value) > error]:
            differ.append((name, found))
    one = len(others) == 1
    head = ("Another parameter set gives" if one else f"{len(others)} other parameter sets give"
            ) + " the same calculated values for these data as the one in the table"
    if not differ:
        return f"{head}; {'it agrees' if one else 'they agree'} with it within the errors."

    def number(x: float) -> str:
        return minus(f"{no_rounding(x):.4g}")

    said = [f"{parameter(n)} ({number(found[0])} instead of {number(result.values[n])})" if one
            else parameter(n) for n, found in differ[:8]]
    more = f" and {len(differ) - 8} more" if len(differ) > 8 else ""
    return (f"{head}. {'It differs' if one else 'They differ'} from it by more than the errors in "
            f"{', '.join(said)}{more}.")


# ---------------------------------------------------------------- advice and explain

#: the longest that explain searches for the cause of a misfit, s
EXPLAIN_SECONDS = 120.0


def advise(doc: dict, folder: Path | None, datasets: list) -> list[str]:
    """What :func:`starkfield.check.advice` says of the data sets as read and of the parameters of
    the project. No state is touched: this may run in a thread."""
    return check.advice(_parse(doc, folder), copy.deepcopy(datasets))


def _about(text: str, names: list[str]) -> tuple[list[str], str]:
    """(the data sets that a sentence of advice is about, what it says of them). The names are
    matched as a whole against those known, so a name with a quote or " and " in it is one."""
    for name in names:
        if text.startswith(head := f"'{name}': "):
            return [name], text[len(head):]
    for first in names:
        for second in names:
            if first != second and text.startswith(f"'{first}' and '{second}' hold "):
                return [first, second], text
    return [], text


def questions_for(messages: list[str], name: str, names: list[str] | None = None) -> list[str]:
    """The sentences of advice on one data set, without its name in front; one on two sets
    stands on both. ``names``: of all data sets."""
    found = [_about(text, [name] if names is None else names) for text in messages]
    return [sentence(said) for about, said in found if name in about]


def general_questions(messages: list[str], names: list[str]) -> list[str]:
    """The sentences of advice on no data set."""
    return [sentence(t) for t in messages if not _about(t, names)[0]]


def data_questions(messages: list[str], names: list[str]) -> list[str]:
    """Every sentence of advice once, for the page of all data: with the name in front where it
    is on one set."""
    found = [_about(text, names) for text in messages]
    return [f"{about[0]}: {sentence(said)}" if len(about) == 1 else sentence(said)
            for about, said in found]


def columns_without_unit(recipe: Mapping, table) -> list[str]:
    """The columns that a data set uses and whose unit is not in the file: those of the fields
    "Unit of ..." on the right."""
    declared = recipe.get("units", {})
    used = [c for chosen in recipe.get("columns", {}).values()
            for c in (chosen if isinstance(chosen, list) else [chosen])
            if table is not None and c in table.columns]
    return [c for c in dict.fromkeys(used) if c in declared or not table.units[c]]


#: the argument that holds the field of a kind of data, and the entry that says its unit
_FIELD_ENTRY = {"magnetization": ("B", "field_unit"), "lines": ("B", "field_unit"),
                "epr-spectrum": ("fields", "unit"), "resonance-fields": ("fields", "unit"),
                "susceptibility": ("field", "field"), "heat-capacity": ("field", "field")}
#: words of a sentence of check.advice -> what it asks to be checked. A sentence that is not here
#: names no entry of the data set, so it gets no button: none is better than a wrong one
_ASKS = (
    ("the moment reaches", ("moment", "mass", "molar_mass", "ions")),
    ("times smaller than that of", ("moment", "field", "mass", "molar_mass")),
    ("chi t is ", ("chi", "mass", "molar_mass", "ions")),
    ("chi t stays below", ("chi", "mass", "molar_mass")),
    ("declared as chi", ("quantity",)),
    ("is it in mj/(mol k)", ("capacity",)),
    ("is it in uev", ("Ei",)),
    ("is the number in mhz", ("frequency",)),
    ("in another unit than ghz", ("frequency",)),
    ("is it in oersted, gauss or mt", ("field",)),
    ("are they in percent", ("errors",)),
    ("check the unit (cm^-1, mev, k)", ("energy",)),
    ("are the numbers in ", ("energy",)),
    ("is the unit of the energies right", ("energy",)),
    ("is the axis in nm", ("energy",)),
)


def advice_targets(entry: Mapping, table, question: str) -> list[tuple[str, str, str, str | None]]:
    """[(words of a button, page, name of the entry, step)] for a question of advice that asks
    for a check of a unit, a mass or a number: only entries that the data set has. page: "set";
    step: the kind of the recipe step whose field it is."""
    out: list[tuple[str, str, str, str | None]] = []
    text = question.lower()
    recipe = entry["recipe"]
    kind, columns = recipe["kind"], recipe.get("columns", {})
    keys = {s.key: s.label for s in option_specs(kind, columns)}
    keys |= {key: asked_option(key, kind=kind).label
             for key in recipe.get("options", {}) if key in OPTION_HELP and key not in keys}
    molar = "molar" in [s["step"] for s in recipe.get("steps", [])]
    unitless = columns_without_unit(recipe, table)

    def option_(key: str) -> bool:
        if key in keys:
            out.append((f"Go to '{keys[key]}'", "set", keys[key], None))
        return key in keys

    def unit_of(argument: str, *entries: str) -> None:
        """The unit of the column that holds ``argument``; without a column, the first of
        ``entries`` that the data set has. A unit that the file states has no entry."""
        chosen = columns.get(argument)
        if not chosen:
            value = recipe.get("options", {}).get(argument)
            if isinstance(value, str) and value.startswith("column:"):
                chosen = value.removeprefix("column:")
        if not chosen:
            any(option_(key) for key in entries)
            return
        for column in chosen if isinstance(chosen, list) else [chosen]:
            if column in unitless:
                out.append((f"Go to the unit of {column}", "set", f"unit of {column}", None))

    for words, asked in _ASKS:
        if words not in text:
            continue
        for what in asked:
            if what in ("mass", "molar_mass", "ions"):
                if molar:               # else the molar mass is an entry of its own, if at all
                    label = {"mass": "sample mass", "molar_mass": "molar mass",
                             "ions": "ions per formula unit"}[what]
                    out.append((f"Go to the {label}", "set", f"{what} of step molar", "molar"))
                elif what == "molar_mass":
                    option_(what)
            elif what == "moment":
                unit_of("M", "unit")
            elif what == "chi":
                unit_of("chi", "unit")
            elif what == "capacity":
                unit_of("C", "unit")
            elif what == "energy":
                unit_of("levels" if kind == "levels" else "energy", "unit", "energy_unit")
            elif what == "field" and kind in _FIELD_ENTRY:
                argument, key = _FIELD_ENTRY[kind]
                unit_of(argument, key, argument)
            elif what == "errors":                  # a column has no unit "percent"
                if "sigma" not in columns:
                    option_("sigma")
            else:
                option_(what)
    return list(dict.fromkeys(out))


def explain_choices(said: str) -> tuple[str, list[str], str]:
    """(before, [choices], after) of a sentence of explain with "either (1) ... or (2) ...", so
    that the choices can be shown as equals; (said, [], "") for any other. The words are those of
    explain."""
    head, found, rest = said.partition("either (1) ")
    if not found:
        return said, [], ""
    tail = ""
    for mark in (". The data were not changed.", ". A set is still missed"):
        if (place := rest.find(mark)) >= 0:
            rest, tail = rest[:place + 1], rest[place + 2:]
            break
    else:
        return said, [], ""
    parts = re.split(r",? or \((\d+)\) ", rest.rstrip("."))
    choices = [f"({i}) {t}" for i, t in zip(["1", *parts[1::2]], parts[::2])]
    if len(choices) < 2:
        return said, [], ""
    return head + "either:", choices, tail


# ---------------------------------------------------------------- paths of a saved project

def _sidecar(project: Path) -> Path:
    return project.with_name(project.stem + ".prediction.json")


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
          "single": ("one solution", "ok"), "unfinished": ("not finished", "warn")}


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
    """(state, sentence) of a result: "failed", "unfinished", "open", "several", "local" or
    "single" (or one that a later fit adds). The fit states both itself; for a solution that is not the one shown first,
    "worse by nothing" is put in words and the next sentence gets its capital."""
    text = result.state_text or ""
    if found := _NOT_BEST.match(text):
        first = found[0]
        if abs(result.solutions[0]["distance"]) <= SAME:              # the chosen one comes first
            first = "This solution fits as well as solution 1."
        text = f"{first} {sentence(text[found.end():].strip())}".strip()
    return result.state or "", text


def no_fit(result) -> str:
    """Why a "failed" or "unfinished" result has no error bars: the clock alone can have
    stopped it, and then nothing is known about the model."""
    if getattr(result, "state", "") == "unfinished":
        return "not finished: no time was left for the error bars"
    return ("not finished: stopped by the time limit" if getattr(result, "stopped", False)
            else STATES["failed"][0])


def tone(result) -> tuple[str, str]:
    """(colour role, icon) of the claim: "error", "warn" or "info"; a misfit is a warning. No icon
    for a state that is not in STATES: its sentence says what it is."""
    kind = claim(result)[0]
    if kind == "failed":
        return "error", STATES[kind][1]
    if kind not in STATES:
        return "info", ""
    if kind == "single" and (result.misfit or getattr(result, "estimates", None)
                             or getattr(result, "sigma_doubted", None)):
        return "warn", "warn"
    return ("info" if kind == "single" else "warn"), STATES[kind][1]


def messages(result) -> tuple[list[str], list[str]]:
    """(warnings, notes) of a result for a page that shows its claim first: a warning that only
    repeats the claim is left out."""
    said = (result.state_text or "").lower()
    return ([t for t in result.warnings if t.lower() != said], list(result.notes or []))


def set_messages(data) -> tuple[list[str], list[str]]:
    """(warnings, notes) of a data set, sorted as a fit sorts them; "several curves?" names the
    entry that answers it."""
    warnings, notes = [], []
    for text in data.notes:
        about = text.removeprefix(f"{data.name}: ")
        (warnings if about.startswith(_WARNED) else notes).append(
            in_window(text) if about.startswith(SEVERAL) else text)
    return warnings, notes


def misfit_note(result) -> str:
    """Which sets made the error bars larger, and by what; "" where none did."""
    if not result.misfit or result.state in ("failed", "unfinished"):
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
              "g-values": "datum", "resonance-fields": "datum", "epr-spectrum": "field (T)"}


def direction_text(direction) -> str:
    """"B along z" or "B along (1, 1, 0)/|...|": the direction of the field of a line."""
    named = {(1, 0, 0): "x", (0, 1, 0): "y", (0, 0, 1): "z"}
    key = tuple(round(float(v), 6) + 0.0 for v in direction)
    return f"B along {named.get(key) or '(' + ', '.join(f'{v:.3g}' for v in key) + ')'}"


def line_groups(data) -> tuple[np.ndarray, list[str]]:
    """(number of the group of each observed line, name of each group) of a set of lines: the
    lines in zero field, and one group for each direction of the field."""
    group = np.zeros(len(data), int)
    names_ = ["zero field"] if np.any(data.B == 0) else []
    if np.any(data.B):
        seen = {}
        for row in np.flatnonzero(data.B):
            key = tuple(data.directions[row].round(9) + 0.0)
            if key not in seen:
                seen[key] = len(names_)
                names_.append(direction_text(key))
            group[row] = seen[key]
    return group, names_


def plot_series(data) -> dict:
    """What a data set looks like on a plot: x, y, sigma (None if it is to be estimated), group
    (curve number by temperature, or zeros), xlabel, ylabel. In the units of the data; the axis
    in cm^-1, meV, T or K.

    A set of lines has one datum per line: against the field if a line was observed in one, else
    against its number. "labels" then names the groups, and "marks" asks for a mark at each
    calculated position."""
    y = np.asarray(data.to_data(data.y), float)
    n = len(y)
    x = np.arange(n, dtype=float) if data.axis is None else np.asarray(data.axis, float)
    group, group_name = np.zeros(n), ""
    xlabel = _KIND_AXIS.get(data.kind, "x" if data.axis is not None else "datum")
    more = {}
    if data.kind == "magnetization":
        if np.ptp(data.B) == 0 and np.ptp(data.T) > 0:
            x, xlabel = data.T, "T (K)"
        else:
            group, group_name = data.T, "T"
    unit = getattr(data, "units", {}).get("y", "")
    name = {"magnetization": "M", "susceptibility": "susceptibility", "heat-capacity": "C",
            "optical-spectrum": "signal", "neutron-spectrum": "intensity", "g-values": "|g|",
            "resonance-fields": "resonance field", "epr-spectrum": "signal",
            "lines": "position"}.get(data.kind, "value")     # short: it stands beside a low plot
    if data.kind == "lines":
        unit = data.unit
        group, labels = line_groups(data)
        x, xlabel = (data.B, "B (T)") if np.any(data.B) else (np.arange(1.0, n + 1), "line")
        more = {"labels": dict(enumerate(labels)), "marks": True, "ranges": line_ranges(data)}
    return {"x": x, "y": y, "group": group, "group_name": group_name, "xlabel": xlabel,
            "ylabel": f"{name} ({unit})" if unit else name,
            "sigma": np.asarray(data.shape / data.factor) if data.known else None} | more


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


def model_lines(result, name: str) -> list[tuple[np.ndarray, np.ndarray, int | None]]:
    """The calculated curve of a data set on a fine grid, [(x, y, group)]: one line for each curve
    of the set and each stretch of its data, where a new stretch begins at a step of the axis of
    more than three times the median step. A stretch of one point is that point alone. Empty for a
    set without an abscissa. x and y are those of :func:`plot_series`; group is that of
    :func:`line_groups` for the curve of a set of lines, else None."""
    data = next((s for s in result.problem.data if s.name == name), None)
    if data is None or name not in result.curves():
        return []
    if data.kind == "lines":
        return _line_curves(result, data)
    if data.axis is None:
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
        out += [(g, v, None) for g, v in
                zip(grids, np.split(values, np.cumsum([len(g) for g in grids])[:-1]))]
    return out


def curve_failure(error: BaseException) -> str:
    """One sentence for a calculated curve that raised ``error``: with its words if the package
    raised it as a ValueError of its own, else only that it failed."""
    trace = error.__traceback__
    while trace is not None and trace.tb_next is not None:
        trace = trace.tb_next
    said = "The calculated curve could not be drawn"
    if isinstance(error, ValueError) and trace is not None:
        code = trace.tb_frame.f_code.co_filename
        ours = Path(code).is_relative_to(Path(__file__).parents[1])
        if ours and linecache.getline(code, trace.tb_lineno).lstrip().startswith("raise "):
            said += f": {str(error).rstrip('. ')}"
    return said


#: points of a calculated line against the field
_LINE_POINTS = 121


def _line_states(result, data) -> tuple[np.ndarray, np.ndarray]:
    """(the two states that each line is compared with, the level of each state). In a field a
    state is its place in the order of the energies; in zero field it is a level."""
    model = result.problem.model(result.x)
    fitted = copy.copy(data)
    fitted.held = None
    fitted.curve(model, result.problem.own_values(result.x))
    degeneracy = model.scheme.degeneracy
    return fitted.last, np.repeat(np.arange(len(degeneracy)), degeneracy)


def _line_curves(result, data) -> list[tuple[np.ndarray, np.ndarray, int]]:
    """[(B in T, position in the unit of the data, group)]: against the field, one curve for each
    pair of states that an observed line is compared with and each direction. A state is named by
    its place in the order of the energies, as the fit names it, so a curve bends where states
    cross. Empty for lines in zero field. The package calculates: the pairs of the fit are held
    and the set is evaluated on a grid of fields."""
    if not np.any(data.B):
        return []
    values = result.problem.own_values(result.x)
    pairs, _ = _line_states(result, data)
    group, _ = line_groups(data)
    grids, held, rows, groups = [], [], [], []
    for number in np.unique(group[data.B > 0]):
        mine = np.flatnonzero((group == number) & (data.B > 0))
        top = data.B[mine].max()
        grid = np.linspace(top / _LINE_POINTS, top, _LINE_POINTS)    # not 0: other numbering
        for pair in dict.fromkeys(map(tuple, pairs[mine])):
            grids.append(grid)
            held.append(np.tile(pair, (len(grid), 1)))
            rows.append(np.full(len(grid), mine[0]))
            groups.append(int(number))
    at = np.concatenate(rows)
    on = copy.copy(data)
    for attribute in data._per_datum:
        if (value := getattr(data, attribute, None)) is not None:
            setattr(on, attribute, value[at])
    on.B = np.concatenate(grids)
    on.held = np.concatenate(held)
    # the states of the fit, so the same basis: Lines takes its size from the largest line
    # position and the highest assigned level, which the first line of a direction need not have
    # (a line assigned within an upper multiplet would be missing from a smaller basis)
    on.y = np.full(len(at), data.y.max())
    on.assigned = np.full((len(at), 2), data.assigned.max())
    positions = on.to_data(on.curve(result.problem.model(result.x), values).offset)
    return list(zip(grids, np.split(positions, np.cumsum([len(g) for g in grids])[:-1]), groups))


def line_ranges(data, result=None) -> list[tuple[str, float, float]]:
    """[(words, low, high)] of the parts of the axis of a set of lines that lie apart, for the
    choice of the part to show, so that a splitting in a field can be seen; [] if there is one
    part. With a result of a fit a part is a multiplet (that of the upper level of the calculated
    line each observed one is compared with); without, a stretch of the observed positions."""
    if data.kind != "lines" or len(data) < 2:
        return []
    observed = np.asarray(data.to_data(data.y), float)
    unit = data.unit
    parts: dict[str, list[float]] = {}
    if result is None:
        order = np.sort(observed)
        cuts = np.flatnonzero(np.diff(order) > 0.1 * (order[-1] - order[0])) + 1
        for part in np.split(order, cuts):
            parts[f"{part[0]:.6g} to {part[-1]:.6g} {unit}"] = [float(part[0]), float(part[-1])]
    else:
        scheme = result.problem.model(result.x).scheme
        multiplet = {int(i): m.label for m in scheme.multiplets() for i in m.indices}
        for row in line_table(result, data.name):
            parts.setdefault(multiplet[int(row["levels"][1])], []).extend(
                (row["observed"], row["calculated"]))
    if len(parts) < 2:
        return []
    found = [(words, float(min(v)), float(max(v))) for words, v in parts.items()]
    if result is not None:
        found = [(f"{words}: {low:.6g} to {high:.6g} {unit}", low, high)
                 for words, low, high in found]
    return sorted(found, key=lambda part: part[1])


def line_table(result, name: str) -> list[dict]:
    """One entry per observed line of a set of lines: {"line": its number from 1, "B": T,
    "direction": of the field or "", "observed", "sigma", "calculated" (unit of the data),
    "levels": (initial, final) numbers of the calculated line it is compared with, "states": the
    same as text, in a field with a, b, ... for the states of a level in the order of their
    energies, "given": True if the file assigns them}."""
    data = next(s for s in result.problem.data if s.name == name)
    curve = result.curves()[name]
    pairs, level = _line_states(result, data)

    def state_name(place: int) -> str:
        same = np.flatnonzero(level == level[place])
        letter = "abcdefghijklmnopqrstuvwxyz"[place - same[0]] if len(same) > 1 else ""
        return f"{level[place]}{letter}"
    out = []
    for i, (_, a, b) in enumerate(curve["lines"]):
        states = tuple(map(state_name, pairs[i])) if data.B[i] else (str(a), str(b))
        out.append({"line": i + 1, "B": float(data.B[i]),
                    "direction": direction_text(data.directions[i])[len("B along "):]
                    if data.B[i] else "",
                    "observed": float(curve["observed"][i]), "sigma": float(curve["sigma"][i]),
                    "calculated": float(curve["calculated"][i]), "levels": (a, b),
                    "states": states, "given": bool(data.assigned[i, 0] >= 0)})
    return out


def chi2_notes(result) -> list[str]:
    """What the chi2 of one data set cannot say: chi2/dof of the whole fit, and the sets with
    fewer than three points per free parameter. A set whose sigma is estimated is not named:
    its chi2 tests nothing, as its note says."""
    if getattr(result, "stopped", False):
        return ["The time limit ended the fit before a minimum was reached: \u03c7\u00b2 says "
                "nothing about the model yet."]
    if getattr(result, "state", "") == "unfinished":
        return ["The time limit left no time to judge \u03c7\u00b2: nothing is said about the "
                "model yet."]
    if result.dof <= 0:
        return ["The fit has as many parameters as data, or more: nothing tests it."]
    out = []
    estimated = {name for name in result.sets if (result.sigmas or {}).get(name, (0, False))[1]}
    if len(estimated) < len(result.sets):
        out.append(f"Whole fit: \u03c7\u00b2/dof = {chi2_text(result.chi2 / result.dof, 3)} "
                   f"with {result.dof} degrees of freedom.")
    free = len(result.free)
    if few := [f"{name} ({n})" for name, (_, n) in result.sets.items()
               if n < 3 * free and name not in estimated]:
        out.append(f"Fewer than three points per free parameter ({free} free): {', '.join(few)}. "
                   "For such a set \u03c7\u00b2 per point is a weak test of the parameters, but a "
                   "large value still means that the model misses that set.")
    return out


def set_chi2(result) -> list[dict]:
    """chi2 of each data set, so that many easy points cannot hide one bad set: {"name",
    "points", "chi2", "per_point" (None where sigma is estimated: chi2 then tests nothing),
    "note"}."""
    sigmas, misfit = result.sigmas or {}, result.misfit or {}
    out = []
    for name, (chi2, points) in result.sets.items():
        estimated = sigmas.get(name, (0, False))[1]
        note = [text for text, on in (("the model misses it", name in misfit),
                                      ("sigma estimated: chi2 tests nothing", estimated)) if on]
        out.append({"name": name, "points": int(points), "chi2": float(chi2),
                    "per_point": None if estimated or not points else float(chi2) / points,
                    "note": "; ".join(note)})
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
    failed = result.state in ("failed", "unfinished")
    unscaled = result.unscaled_errors if result.misfit else {}
    out = []
    for name, value in result.values.items():
        error = errors[name]
        note = ""
        if failed:
            error, note = None, no_fit(result)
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
    cases = list(next(iter(result.information.values()), {}))
    headers = ["all data" if c == "all" else f"without {c}" for c in cases]
    return headers, [(n, [row[c] for c in cases]) for n, row in result.information.items()]


def package_warning(text: str) -> str:
    """A warning of the package as a page shows it: its own words, and where the window has the
    setting that it names."""
    said = sentence(plain(text))
    if "without its axis setting" in text:
        said += " The setting can be chosen under Ion and site."
    return said


def extra_warnings(logged: list[str], said: list[str]) -> list[str]:
    """The warnings of the package that were logged and that no sentence of ``said`` holds
    already, each once, as a page shows them."""
    known = [plain(t).lower() for t in said]
    out = []
    for text in dict.fromkeys(logged):
        words = plain(text).lower().rstrip(".")
        if not any(words in other or other.rstrip(".") in words for other in known if other):
            out.append(package_warning(text))
    return out
