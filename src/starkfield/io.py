# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Problem files, result files and measured spectra.

A problem (ion, site, parameters, observed levels) is one JSON object:

==============  ==================================================================================
key             value
==============  ==================================================================================
format          "starkfield-problem"
version         1; 2 if there is ``data``; 3 if there are ``point_charges``
ion             "Er3+" (required)
basis           "full" (default), "term" or "multiplet"; ``multiplet``: its label, or null
group           point group of the site, e.g. "D2d", or null; ``setting``: axis setting, or null
unit            of every energy in the file: "cm^-1" (default), "meV", "K", "GHz", "THz"
convention      of the crystal-field parameters: "starkfield" (default), "carnall", "ar", "stevens"
                (needs basis "multiplet"); see :mod:`starkfield.field`
free_ion        name of a literature set ("LaF3", "LiYF4") for the free-ion parameters that are not
                listed under ``parameters``, or null
parameters      {name: value}; the value of a free parameter is its start value, or null
free            [names] of the parameters to fit; all others are fixed
ties            {name: {other: coefficient}}, e.g. {"M2": {"M0": 0.56}}
bounds          {name: [low, high]} of free parameters
levels          {multiplet: [levels]} or [levels], observed. A level is an energy, null (not
                observed) or {"energy": 17.1, "sigma": 0.5, "irrep": "E1/2", "g": ..., "g_sigma":
                ...} as in ``starkfield.fit.levels.Level``
data            [data sets] measured, see below; version 2
sigma           standard deviation of levels without their own (default 1 cm^-1)
offset          zero of the observed energies: "auto" (default), "ground", "common",
                "multiplet", null; see ``starkfield.fit.levels.LevelFit``
truncate        null, or the energy above which free-ion states are dropped
field           [Bx, By, Bz] in tesla; ``k``: orbital reduction factor (1); ``temperature`` in K
search          {"method": ..., "seed": ..., "n_starts": ...} of the fit, each of them optional
citation        where the numbers come from
==============  ==================================================================================

The same in plain text, for writing by hand (``#`` starts a comment)::

    ion       Yb3+
    group     D2d
    unit      cm^-1
    citation  free text to the end of the line

    [parameters]
    zeta  2900                   # fixed
    B20   400   free             # start value, default bounds
    B40   -700  free -2000 0     # start value and bounds
    B44   free                   # no start value
    B64   = 0.5 B44              # tied; several terms: = 0.5 B44 + 0.1 B40

    [levels]                     # multiplet: energies, "-" for a level that was not observed;
                                 # ": 0 17 28" if the multiplet is not known
    2F7/2: 0 231.3+-0.5 - 491.4@E1/2
    2F5/2: 10321.2 10439.5

    [data]                       # one data set per line: name, file, recipe, NAME=value ...
    mh   data/powder.dat   qd_mh   mass=12.3  molar_mass=380.2  ions=1

Each entry of ``data`` is {"name": ..., "file": ..., "recipe": ..., "sha256": ..., "others": ...}:
``file`` relative to the folder of the project file, ``recipe`` written out (see
:mod:`starkfield.recipe`), so that the project repeats without a recipe library; ``sha256`` of the
file and ``others`` {file: sha256} of the further files it needs (backgrounds, second file of a
pair). A changed file gives a warning. Written by hand, ``recipe`` may be the name of a recipe of
the library (or a .json file) with ``"set": {NAME: value}``; :func:`save_problem` writes it out.
In the text form the recipe is always given by name, and NAME=value fills its "ask:NAME" or sets
an option of the data set (``direction=z``, ``sigma=0.01``); quote a name with blanks, and no "#"
in file names there. :meth:`Problem.data_fit` fits the levels and all data sets together; without
free parameters and without crystal-field values in the file, all that the group allows are free.

Reading converts everything to cm^-1 and the package convention; :func:`save_problem` writes these.
Numbers are written with a decimal point. A comma directly before a digit (``12,5``) in a level
line is refused, and so are true, false, infinite numbers and a key or name that is given twice.
No function here replaces a file unless ``overwrite=True``.
"""
from __future__ import annotations

import csv
import json
import logging
import os
import re
import sys
from collections.abc import Callable, Mapping
import dataclasses
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np

from ._citation import MARK, MARKED
from ._question import question_in
from .constants import FIELD_MOST
from .export import replacing
from .field import _convention, convert, unit_factor
from .freeion import free_ion
from .hamiltonian import Hamiltonian
from .ion import Ion
from .readers.text import (
    decimal_comma,
    fortran,
    guess_delimiter,
    holds_numbers,
    is_number,
    read_text,
    three_digits,
    unread_row,
)
from .symmetry import PointGroup

log = logging.getLogger(__name__)

__all__ = ["Problem", "load_problem", "parse_problem", "save_problem", "template", "save_result",
           "load_result", "write_text", "read_columns", "read_map", "background"]

PROBLEM, RESULT, VERSION = "starkfield-problem", "starkfield-result", 1
DATA_VERSION = 2                    # of a problem file with data sets
POINT_VERSION = 3                   # of one with point_charges, a key that 1.6 does not know
SEARCH_METHODS = ("multistart", "lm", "de", "basinhopping", "annealing")   # of DataFit.fit


# ---------------------------------------------------------------- problems

@dataclass
class Problem:
    """A problem file in cm^-1 and the package convention; the fields are the keys of the schema.

    ``parameters`` holds the listed values; :meth:`params` adds the literature set and the ties.
    """

    ion: str
    basis: str = "full"
    multiplet: str | None = None
    group: str | None = None
    setting: str | None = None
    free_ion: str | None = None
    parameters: dict[str, float | None] = field(default_factory=dict)
    free: list[str] = field(default_factory=list)
    ties: dict[str, dict[str, float]] = field(default_factory=dict)
    bounds: dict[str, list[float]] = field(default_factory=dict)
    levels: dict | list = field(default_factory=dict)
    data: list = field(default_factory=list)
    search: dict = field(default_factory=dict)
    sigma: float = 1.0
    offset: str | None = "auto"
    truncate: float | None = None
    field: list[float] | None = None
    k: float = 1.0
    temperature: float | None = None
    citation: str = ""

    #: parameters whose values are still the estimates of point charges (set by "new --cif"): what
    #: is calculated from them is labelled an estimate; a name leaves the list when its value is
    #: replaced
    point_charges: list[str] = dataclasses.field(default_factory=list)   # ``field`` is taken

    folder = None       # of the project file, where relative file names of ``data`` start

    def __post_init__(self):
        _check_physical(self.field, self.temperature, self.k)
        self.data = _entries(self.data, self.folder)
        _check_search(self.search)
        h = self.hamiltonian
        h._check_names([*self.free, *self.ties])
        h._starts = frozenset(self.free)        # so that a warning of their size names them
        given = h.resolve({n: v for n, v in self.parameters.items() if v is not None})
        h._starts = frozenset()
        # values that the group ties to others (B44 in Oh) have been checked and are redundant
        self.parameters = {n: v for n, v in self.parameters.items() if n in given or not v
                           and n not in h._ties}
        self.point_charges = [n for n in self.point_charges if self.parameters.get(n) is not None]
        if twice := set(self.parameters) & set(self.ties):
            raise ValueError(f"both a value and a tie: {', '.join(sorted(twice))}")
        if twice := set(self.free) & set(self.ties):
            raise ValueError(f"both free and tied: {', '.join(sorted(twice))}")
        if missing := [n for n, v in self.parameters.items() if v is None and n not in self.free]:
            raise ValueError(f"no value for the fixed parameters {', '.join(missing)}")
        own = {n for n in self.bounds if "." in n and self.data}     # "neutron.fwhm" of a data set
        if wrong := set(self.bounds) - set(self.free) - own:
            raise ValueError(f"bounds for parameters that are not free: {', '.join(sorted(wrong))}")

    @property
    def hamiltonian(self) -> Hamiltonian:
        """The :class:`~starkfield.hamiltonian.Hamiltonian` of the ion on this site.

        Kept until ion, basis, multiplet, group, setting or truncate change.
        """
        key = (self.ion, self.basis, self.multiplet, self.group, self.setting, self.truncate)
        if getattr(self, "_built", (None,))[0] != key:
            group = PointGroup(self.group, self.setting) if self.group else None
            h = Hamiltonian(Ion(self.ion, self.basis, self.multiplet), group,
                            truncate=self.truncate)
            self._built = key, h
        return self._built[1]

    def _known(self) -> dict[str, float]:
        """Values from the literature set and the file; those without a value are absent."""
        source = free_ion(self.ion, self.free_ion) if self.free_ion else {}
        given = {n: v for n, v in self.parameters.items() if v is not None}
        return {n: v for n, v in (source | given).items() if n not in self.ties}

    def params(self) -> dict[str, float]:
        """Values of all parameters; for free ones the start values."""
        values = self._known()

        def value(name, path=()):
            if name in path:
                raise ValueError(f"circular ties: {' -> '.join((*path, name))}")
            if name in self.ties:
                return sum(c * value(n, (*path, name)) for n, c in self.ties[name].items())
            if name not in values:
                why = (": it is free and has no start value. Fit first ('starkfield fit'; "
                       "'starkfield levels' also takes the file that 'fit --json' writes), or give "
                       "a start value under [parameters]") if name in self.free else ""
                raise ValueError(f"no value for {name}{why}")
            return values[name]

        return {name: value(name) for name in dict.fromkeys([*values, *self.free, *self.ties])}

    def no_spin_orbit(self) -> str | None:
        """A sentence if the problem is in the full basis without the free-ion parameters that
        the levels need (f shells: zeta; d shells: any of them); None else."""
        if self.basis != "full":
            return None
        ion = self.hamiltonian.ion
        if not 0 < ion.n < 4 * ion.l + 2:
            return None
        named = {*self._known(), *self.free, *self.ties}
        scalars = set(ion.configuration.scalar_names) - {"E0"}
        if ("zeta" in named) if ion.l == 3 else (scalars & named):
            return None
        return ("there is no spin-orbit parameter zeta, so the levels would be those of an ion "
                "without spin-orbit coupling. Add 'free_ion LaF3' to the problem file (in JSON "
                '"free_ion": "LaF3"), or give zeta (and F2, F4, F6) under [parameters]; '
                "'zeta 0' leaves it out on purpose.")

    def solve(self, **options):
        """Level scheme at :meth:`params` and the field of the problem."""
        if text := self.no_spin_orbit():
            log.warning("%s", text)
        return self.hamiltonian.solve(self.params(), **({"B": self.field, "k": self.k} | options))

    def level_fit(self):
        """The :class:`starkfield.fit.levels.LevelFit` of this problem."""
        from .fit.levels import LevelFit
        self._zero_field()
        if self.data:
            raise ValueError("this problem has data sets: fit it with data_fit()")
        if not self.levels:
            raise ValueError("a fit of levels needs observed levels ([levels])")
        h = self.hamiltonian
        free = self._free() or [n for n in (h.group or PointGroup("C1")).free_parameters(2 * h.ion.l)
                                if n not in self.ties]
        fixed = {n: v for n, v in self._known().items() if n not in free}
        fit = LevelFit(h.ion, self.levels, h.group, free=free, fixed=fixed,
                       ties=self.ties, bounds={n: tuple(b) for n, b in self.bounds.items()},
                       sigma=self.sigma, offset=self.offset, truncate=self.truncate)
        if self.k != 1.0 and fit.problem.g:
            raise ValueError(f"this problem has g values and k = {self.k:g}, but the level fit "
                             "takes k = 1: use the fit without --certify and --method stages, or "
                             "remove the g values")
        if self.k != 1.0:               # for the g values of the scheme, tables and reports
            fit.problem.k = self.k
        return fit

    def _free(self) -> list[str]:
        """The parameters marked free; none: all that the group allows, if the file has no value
        of any of them."""
        scalars = self.hamiltonian.ion.configuration.scalar_names
        if not self.free and (held := [n for n in self.parameters if n not in scalars]):
            raise ValueError(f"no parameter is free: mark those to fit 'free' (now fixed: "
                             f"{', '.join(held)}). Without any crystal-field value in the file, "
                             "all that the group allows are free")
        return list(self.free)

    def _zero_field(self) -> None:
        if self.field is not None and np.any(self.field):
            raise ValueError("level fits are done at zero field: remove 'field' from the problem "
                             "(data sets say their own fields), or fit spectra in a field with "
                             "starkfield.fit.infield")

    def data_fit(self):
        """The :class:`starkfield.fit.data.DataFit` of the levels and all data sets.

        Without ``free``, and without a crystal-field value among ``parameters``, every
        crystal-field parameter that the group allows is free.
        """
        from .fit.data import DataFit
        from .fit.datasets import Levels
        self._zero_field()
        if not self.data and not self.levels:
            raise ValueError("a fit needs observed levels ([levels]) or data sets ([data])")
        h = self.hamiltonian
        scalars = {*h.ion.configuration.scalar_names}
        known = self._known()
        if self.basis != "multiplet" and not (scalars - {"E0"}) & {*known, *self.free}:
            raise ValueError("there are no free-ion parameters: add 'free_ion LaF3' (in JSON "
                             '"free_ion": "LaF3") to the problem, or give F2, F4, F6, zeta')
        free = self._free() or "auto"
        sets = ([Levels(self.levels, self.sigma, offset=self.offset)] if self.levels else [])
        fit = DataFit(h, sets + self.data_sets(), known, free=free, ties=self.ties,
                      bounds={n: tuple(b) for n, b in self.bounds.items()}, k=self.k)
        if held := [n for n in self.point_charges if n not in self.ties]:
            fit.problem.estimates = held            # the fit says so if it holds them
        return fit

    # ------------------------------------------------------------ data sets
    def data_sets(self) -> list:
        """The :class:`~starkfield.fit.datasets.DataSet` of every entry of ``data``."""
        out = []
        for entry in self.data:
            try:
                out.append(self._data_set(entry))
            except (ValueError, KeyError, ImportError) as error:
                if asked := question_in(error):
                    asked.dataset = entry["name"]
                raise ValueError(f"data set {entry['name']!r}: {error}") from None
        return out

    def add_data(self, name: str, file: str | Path, recipe, **values):
        """Add a data set and return it; the file is read now, so that a wrong recipe shows.

        file : relative to the project file (without one: to the current folder) or absolute.
        recipe : a :class:`~starkfield.recipe.Recipe` or the name of one in the library.
        values : what the recipe asks for ("ask:NAME"), or options of the data set.
        """
        from .recipe import Recipe
        entry = {"name": name, "file": Path(file).as_posix(), "set": values,
                 "recipe": recipe.to_dict() if isinstance(recipe, Recipe) else recipe}
        entry = _entries([*self.data, entry], self.folder)[-1]
        data = self._data_set(entry)
        self.data = [*self.data, entry | _hashes(entry, self._base())]
        return data

    def _base(self) -> Path:
        return Path(self.folder or ".")

    def _data_set(self, entry: Mapping):
        from .recipe import Recipe
        base = self._base()
        path = base / entry["file"]
        if not path.is_file():
            raise ValueError(f"there is no file {entry['file']!r}; a relative file name starts at "
                             f"the folder of the project file ({base.resolve().name}/)")
        data = Recipe.from_dict(entry["recipe"]).apply(path, folder=base, name=entry["name"])
        now = _hashes(entry, base)
        then = {entry["file"]: entry.get("sha256"), **entry.get("others", {})}
        found = {entry["file"]: now["sha256"], **now.get("others", {})}
        for file, digest in then.items():
            if digest and found.get(file) != digest:
                text = (f"{data.name}: the file {file} has changed since the project was written "
                        "(sha256 differs); the result is for the file as it is now")
                data.notes.append(text)
                log.warning(text)
        for file in found:
            if not (base / file).resolve().is_relative_to(base.resolve()):
                data.notes.append(f"{data.name}: the file {file} lies outside the folder of the "
                                  "project")
        data.source = {"file": entry["file"], **now, "recipe": entry["recipe"]}
        return data

    def start(self) -> dict[str, float]:
        """Start values of the free parameters that have one."""
        known = self._known()
        return {n: known[n] for n in self.free if n in known}

    def to_dict(self) -> dict:
        """The JSON object of the module docstring."""
        version = POINT_VERSION if self.point_charges else DATA_VERSION if self.data else VERSION
        out = {"format": PROBLEM, "version": version,
               "unit": "cm^-1", "convention": "starkfield"}
        out |= {f.name: getattr(self, f.name) for f in fields(self)}
        if not self.data:
            del out["data"]
        if not self.search:
            del out["search"]
        if not self.point_charges:
            del out["point_charges"]
        return _plain(out)


def _check_physical(field, temperature, k) -> None:
    """Numbers of a problem that are of the right type and cannot be meant."""
    if field is not None and not np.max(np.abs(np.asarray(field, float))) <= FIELD_MOST:
        raise ValueError(f"'field': {np.max(np.abs(np.asarray(field, float))):g} T is beyond any "
                         f"laboratory magnet that keeps its sample (more than {FIELD_MOST:g} T is "
                         "refused); the field is in tesla. Is this number in gauss or oersted?")
    if temperature is not None and not 0 < temperature < np.inf:
        raise ValueError(f"'temperature' must be above 0, in kelvin, not {temperature:g}")
    if not 0 < k <= 1.5:
        raise ValueError("'k', the orbital reduction factor, is about 1 (less for covalent "
                         f"bonds): it must lie above 0 and at most 1.5, not {k:g}")


#: the key "search": {name: (test, JSON Schema)}
_SEARCH = {
    "method": (lambda x: x in SEARCH_METHODS, {"enum": list(SEARCH_METHODS)}),
    "seed": (lambda x: type(x) is int and x >= 0, {"type": "integer", "minimum": 0}),
    "n_starts": (lambda x: type(x) is int and x > 0, {"type": "integer", "minimum": 1})}
#: the keys of an entry of "data" and of a level that is an object
_ENTRY_KEYS = {"name": {"type": "string"}, "file": {"type": "string"},
               "recipe": {"type": ["object", "string"]}, "sha256": {"type": "string"},
               "others": {"type": "object"}, "set": {"type": "object"}}
_LEVEL_KEYS = {"energy": {"type": ["number", "null"]}, "sigma": {"type": ["number", "null"]},
               "irrep": {"type": ["string", "null"]},
               "g": {"type": ["array", "object", "null"]},
               "g_sigma": {"type": ["number", "array", "object", "null"]},
               "multiplet": {"type": ["string", "null"]}}


def _check_search(search) -> None:
    """The key "search": arguments of ``fit`` that the project keeps."""
    if not (isinstance(search, Mapping) and set(search) <= set(_SEARCH)
            and all(_SEARCH[k][0](v) for k, v in search.items())):
        raise ValueError(f"'search' takes method (one of {', '.join(SEARCH_METHODS)}), seed "
                         f"(0, 1, 2 ...) and n_starts (1, 2 ...), not {json.dumps(search)}")


def _entries(data, folder) -> list[dict]:
    """The data sets of a project, checked and with their recipes written out."""
    if not isinstance(data, list):
        raise ValueError("'data' must be a list of data sets")
    out, names = [], set()
    for number, entry in enumerate(data, 1):
        if not isinstance(entry, Mapping) or set(entry) - set(_ENTRY_KEYS):
            raise ValueError(f"data set {number}: give name, file and recipe (also sha256, "
                             "others, set)")
        name, file, recipe = entry.get("name"), entry.get("file"), entry.get("recipe")
        if not (isinstance(name, str) and name and name != "all" and "." not in name):
            raise ValueError(f"data set {number}: needs a name without a dot, other than 'all'")
        if name in names or name == "levels":
            raise ValueError(f"data set {name!r}: the name is taken; each data set needs its own "
                             "('levels' is that of the [levels] of the file)")
        names.add(name)
        if not (isinstance(file, str) and file) or recipe is None:
            raise ValueError(f"data set {name!r}: needs a file and a recipe")
        from .recipe import Recipe
        try:
            if not isinstance(recipe, str):
                recipe = Recipe.from_dict(recipe)
            elif recipe.endswith(".json") or len(Path(recipe).parts) > 1:
                recipe = Recipe.load(Path(folder or ".") / recipe)
            else:
                recipe = Recipe.load(recipe, project=folder)
            recipe = recipe.filled(**entry.get("set", {}))
        except (ValueError, TypeError) as error:
            raise ValueError(f"data set {name!r}: {error}") from None
        out.append({"name": name, "file": file, "recipe": recipe.to_dict()}
                   | {k: entry[k] for k in ("sha256", "others") if entry.get(k)})
    return out


def _relative(path: Path, base: Path) -> str:
    """``path`` as a file name relative to ``base``; absolute if there is none (another drive)."""
    try:
        return Path(os.path.relpath(path, base)).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _hashes(entry: Mapping, base: Path) -> dict:
    """{"sha256": of the file, "others": {file: sha256} of the further files of its recipe}."""
    from ._steps import file_hash
    from .recipe import Recipe
    path = base / entry["file"]
    others = Recipe.from_dict(entry["recipe"]).data_files(path, base)
    out = {"sha256": file_hash(path)}
    if others:
        out["others"] = {_relative(p, base): file_hash(p) for p in others}
    return out


def _renamed(entry: Mapping, name: Callable) -> dict:
    """An entry with every file name in it replaced by ``name(file)``."""
    def walk(value):
        if isinstance(value, str) and value.startswith("file:"):
            return "file:" + name(value[5:])
        if isinstance(value, Mapping):
            return {k: walk(v) for k, v in value.items()}
        return [walk(v) for v in value] if isinstance(value, list) else value

    recipe = walk(entry["recipe"])
    for step in recipe.get("steps", []):
        if step["step"] == "subtract" and not str(step.get("file", "file:")).startswith("file:"):
            step["file"] = name(step["file"])
    out = dict(entry) | {"file": name(entry["file"]), "recipe": recipe}
    if "others" in entry:
        out["others"] = {name(k): v for k, v in entry["others"].items()}
    return out


def _moved(entry: Mapping, old: Path, new: Path) -> dict:
    """An entry whose relative file names start at ``new`` instead of ``old``."""
    return _renamed(entry, lambda f: f if Path(f).is_absolute() else _relative(old / f, new))


def _translator(convention: str, ion: str, basis: str, multiplet: str | None):
    """name -> (package name, factor) for the parameters of a convention."""
    convention = _convention(convention)
    if convention == "a":
        raise ValueError("bare A_n^m need <r^n>: convert them to 'ar' first")
    if convention == "stevens" and basis != "multiplet":
        raise ValueError("convention 'stevens' needs basis 'multiplet'")
    ion = Ion(ion, basis, multiplet)
    free_ion_names = set(ion.configuration.scalar_names)

    def translate(name: str) -> tuple[str, float]:
        if name in free_ion_names or convention == "starkfield":
            return name, 1.0
        converted = convert({name: 1.0}, convention, "starkfield", ion)
        return next((new, factor) for new, factor in converted.items() if factor)

    return translate


def _refuse_odd(value, where: str = "", flags: bool = False) -> None:
    """No entry of a problem is true or false (``flags``: the data sets have such options), and
    every number is finite."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            _refuse_odd(item, f"{where}.{key}" if where else str(key), flags or key == "data")
    elif isinstance(value, list):
        for i, item in enumerate(value):
            _refuse_odd(item, f"{where}[{i}]", flags)
    elif (isinstance(value, bool) and not flags
          or isinstance(value, (int, float)) and not abs(value) <= sys.float_info.max):
        shown = str(value).lower() if isinstance(value, float | bool) else "a huge integer"
        raise ValueError(f"{where}: {shown} is not allowed; give a finite number, "
                         "or null where nothing is known")


def _number(x) -> bool:
    return isinstance(x, (int, float))


# What the reader of a problem checks, each entry with the JSON Schema that says the same: one
# table, from which :mod:`starkfield.schema` is made.
_NUM, _TEXT = {"type": "number"}, {"type": "string"}
_TYPES = (
    (("sigma", "k"), "a number", _number, _NUM),
    (("temperature", "truncate"), "a number or null", lambda x: x is None or _number(x),
     {"type": ["number", "null"]}),
    (("ion", "basis", "unit", "convention"), "a text", lambda x: isinstance(x, str), _TEXT),
    (("multiplet", "group", "setting", "free_ion", "offset", "citation"), "a text or null",
     lambda x: x is None or isinstance(x, str), {"type": ["string", "null"]}),
    (("free", "point_charges"), "a list of names", lambda x: isinstance(x, list),
     {"type": "array", "items": _TEXT}),
    (("field",), "three numbers [Bx, By, Bz] in tesla, or null",
     lambda x: x is None or isinstance(x, list) and len(x) == 3 and all(map(_number, x)),
     {"type": ["array", "null"], "items": _NUM, "minItems": 3, "maxItems": 3}))


def _check_types(data: Mapping) -> None:
    """Entries whose wrong type would show only later, or not at all."""
    for keys, what, right, _ in _TYPES:
        for key in keys:
            if key in data and not right(data[key]):
                raise ValueError(f"{key!r} must be {what}, not {json.dumps(data[key])}")


def _unique(pairs: list) -> dict:
    """A JSON object; a key that is given twice would otherwise keep its last value."""
    out: dict = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"{key!r} is given twice")
        out[key] = value
    return out


def _scaled_level(level, scale: float):
    if level is None or isinstance(level, (int, float)):
        return None if level is None else level * scale
    if not isinstance(level, Mapping):
        raise ValueError(f"a level must be a number, null or an object, not {level!r}")
    if unknown := set(level) - set(_LEVEL_KEYS):
        for key in unknown:
            _refuse_intensities("oscillator_strengths" if key == "f" else key)
        raise ValueError(f"unknown keys of a level: {', '.join(sorted(unknown))}")
    if isinstance(level.get("g"), (int, float)):
        raise ValueError(f"g of a level: {level['g']!r} is one number; give the three principal "
                         'values [g1, g2, g3] or {direction: |g|}, as {"z": 2.0}')
    return {k: v * scale if k in ("energy", "sigma") and v is not None else v
            for k, v in level.items()}


def _from_dict(data: Mapping, folder: Path | None = None) -> Problem:
    data = dict(data)
    if data.pop("format", PROBLEM) != PROBLEM:
        raise ValueError(f"not a problem file: 'format' must be {PROBLEM!r}")
    _refuse_odd(data)
    _check_types(data)
    version = data.pop("version", DATA_VERSION if data.get("data") else VERSION)
    if version not in (VERSION, DATA_VERSION, POINT_VERSION):
        raise ValueError(f"version {version} of the problem format is not supported; this "
                         f"starkfield reads versions {VERSION} and {DATA_VERSION}, and "
                         f"{POINT_VERSION} with point_charges: a newer "
                         "one may have written the file")
    if version == VERSION and data.get("data"):
        raise ValueError(f"data sets need version {DATA_VERSION} of the problem format")
    if version == DATA_VERSION and not data.get("data"):
        raise ValueError(f"version {DATA_VERSION} is that of files with data sets; this one has "
                         f"none: write \"version\": {VERSION}")
    scale = unit_factor(data.pop("unit", "cm^-1"), "cm^-1")
    convention = data.pop("convention", "starkfield")
    if unknown := set(data) - {f.name for f in fields(Problem)}:
        for key in unknown:
            _refuse_intensities(key)
        raise ValueError(f"unknown keys: {', '.join(sorted(unknown))}")
    if "ion" not in data:
        raise ValueError("the key 'ion' is missing")
    basis, multiplet = data.get("basis", "full"), data.get("multiplet")
    translate = _translator(convention, data["ion"], basis, multiplet)

    def scaled(name, value):
        new, factor = translate(name)
        return new, None if value is None else value * factor * scale

    def limits(name, pair):
        if len(pair) == 2 and all(isinstance(v, (int, float)) for v in pair) and pair[0] > pair[1]:
            log.warning("the bounds of %s are written as %g %g, the larger first: read as %g to %g",
                        name, pair[0], pair[1], pair[1], pair[0])
        if "." in name:                     # an own parameter of a data set, in its own units
            return name, sorted(pair)
        return scaled(name, 0)[0], sorted(scaled(name, b)[1] for b in pair)

    out = data | {
        "parameters": dict(scaled(n, v) for n, v in data.get("parameters", {}).items()),
        "free": [translate(n)[0] for n in data.get("free", [])],
        "point_charges": [translate(n)[0] for n in data.get("point_charges", [])],
        "bounds": dict(limits(n, pair) for n, pair in data.get("bounds", {}).items())}
    out["ties"] = {}
    for name, terms in data.get("ties", {}).items():
        new, factor = translate(name)
        out["ties"][new] = {translate(n)[0]: c * factor / translate(n)[1]
                            for n, c in terms.items()}
    levels = data.get("levels", {})
    out["levels"] = ({m: [_scaled_level(x, scale) for x in group] for m, group in levels.items()}
                     if isinstance(levels, Mapping) else [_scaled_level(x, scale) for x in levels])
    if "sigma" in data:
        out["sigma"] = data["sigma"] * scale
    if data.get("truncate") is not None:
        out["truncate"] = data["truncate"] * scale
    if "data" in data:
        out["data"] = _entries(data["data"], folder)
    problem = Problem(**out)
    problem.folder = folder
    return problem


# ---------------------------------------------------------------- plain text

_NUMBERS = ("sigma", "truncate", "k", "temperature")
_WORDS = ("ion", "basis", "multiplet", "group", "setting", "unit", "convention", "free_ion",
          "offset", "citation")
_NONE = ("-", "none", "null", "nan", "?")
_NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_LEVEL = re.compile(rf"(?P<energy>{_NUMBER})(?:(?:\+-|\+/-|±)(?P<sigma>{_NUMBER}))?"
                    r"(?:@(?P<irrep>\S+))?")
_TERM = re.compile(rf"\s*([-+]?)\s*(?:({_NUMBER})\s*\*?\s*)?([A-Za-z]\w*)")


_INTENSITIES = re.compile(r"\[?(life_?times?|tau_?rad|branching|oscillator|judd_?ofelt)", re.I)


def _refuse_intensities(word: str) -> None:
    if _INTENSITIES.match(word):
        raise ValueError(f"{word!r}: lifetimes, branching ratios and oscillator strengths are "
                         "not fitted together with the crystal field, for they fix intensity "
                         "parameters; fit them on their own with starkfield.fit.intensity")


def _setting_line(line: str, data: dict) -> None:
    key, _, value = line.partition(" ") if " " in line else (line, "", "")
    key, value = key.rstrip(":=").lower(), value.strip().lstrip(":=").strip()
    if not value:
        raise ValueError(f"no value after {key!r}")
    if key not in ("field", "point_charges", *_NUMBERS, *_WORDS):
        _refuse_intensities(key)
        raise ValueError(f"unknown key {key!r}")
    if key in data:
        raise ValueError(f"{key!r} is given twice")
    if key == "field":
        data[key] = [float(x) for x in re.split(r"[,\s]+", value.strip("[]()"))]
    elif key == "point_charges":
        data[key] = re.split(r"[,\s]+", value.strip("[]()"))
    elif key in _NUMBERS:
        data[key] = None if value.lower() in _NONE else float(value)
    else:
        data[key] = None if value.lower() in _NONE else value


def _parameter_line(line: str, data: dict) -> None:
    name, _, rest = line.partition("=")
    if rest:                                                        # a tie
        name, terms, position = name.strip(), {}, 0
        rest = rest.strip()
        while position < len(rest):
            match = _TERM.match(rest, position)
            if not match or (position and not match[1]):
                raise ValueError(f"cannot read the tie {rest!r}; write 'M2 = 0.56 M0'")
            sign = -1.0 if match[1] == "-" else 1.0
            terms[match[3]] = terms.get(match[3], 0.0) + sign * float(match[2] or 1)
            position = match.end()
        if name in data["ties"]:
            raise ValueError(f"{name} is given twice")
        data["ties"][name] = terms
        return
    name, *words = line.split()
    if name in data["parameters"]:
        raise ValueError(f"{name} is given twice")
    value = None if not words or words[0] == "free" else float(words.pop(0))
    data["parameters"][name] = value
    if words:
        if words[0] != "free" or len(words) not in (1, 3):
            raise ValueError("write 'name value', 'name value free' or 'name value free low high'")
        data["free"].append(name)
        if len(words) == 3:
            data["bounds"][name] = [float(words[1]), float(words[2])]


def _level_line(line: str, data: dict) -> None:
    label, colon, rest = line.partition(":")
    if not colon:
        raise ValueError("write 'multiplet: energies'")
    group = data["levels"].setdefault(label.strip(), [])
    if comma := re.search(r"\S*,\d\S*", rest):
        raise ValueError(f"cannot read {comma[0]!r}: write decimals with a point (12.5), and "
                         "separate levels by blanks or ', '")
    for word in rest.replace(",", " ").split():
        if word.lower() in _NONE:
            group.append(None)
            continue
        match = _LEVEL.fullmatch(word)
        if not match:
            raise ValueError(f"cannot read the level {word!r}")
        entry = {"energy": float(match["energy"])}
        if match["sigma"]:
            entry["sigma"] = float(match["sigma"])
        if match["irrep"]:
            entry["irrep"] = match["irrep"]
        group.append(entry if len(entry) > 1 else entry["energy"])


_WORD = re.compile(r'(?:[^\s"]|"[^"]*")+')


def read_value(word: str):
    """A value written on a line or a command line: 12.3, true, [1,2], else the text itself."""
    try:
        return json.loads(word)
    except json.JSONDecodeError:
        return word


def _data_line(line: str, data: dict) -> None:
    """``name file recipe NAME=value ...``"""
    words = [w.replace('"', "") for w in _WORD.findall(line)]
    if line.count('"') % 2 or len(words) < 3:
        raise ValueError('write \'name file recipe [NAME=value ...]\'; quote a name with blanks')
    entry: dict = {"name": words[0], "file": words[1], "recipe": words[2], "set": {}}
    for word in words[3:]:
        key, equals, value = word.partition("=")
        if not equals or not key or not value or key in entry["set"]:
            raise ValueError(f"cannot read {word!r}; write NAME=value, each name once")
        entry["set"][key] = read_value(value)
    data["data"].append(entry)


def _text_to_dict(text: str) -> dict:
    data: dict = {"parameters": {}, "free": [], "ties": {}, "bounds": {}, "levels": {}, "data": []}
    sections = {"[parameters]": _parameter_line, "[levels]": _level_line, "[data]": _data_line}
    read = _setting_line
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#")[0].replace("\t", " ").strip()
        if not line:
            continue
        if line.startswith("["):
            if line.lower() not in sections:
                _refuse_intensities(line)
                raise ValueError(f"line {number}: unknown section {line}")
            read = sections[line.lower()]
            continue
        try:
            read(line, data)
        except ValueError as error:
            raise ValueError(f"line {number}: {error}") from None
    if "" in data["levels"]:                                        # ": 0 17 28", no multiplet
        if len(data["levels"]) > 1:
            raise ValueError("either all level lines name their multiplet, or none does")
        data["levels"] = data["levels"][""]
    if not data["data"]:
        del data["data"]
    return data


def parse_problem(text: str, folder: str | Path | None = None) -> Problem:
    """Problem from JSON or plain text (see the module docstring).

    folder : of the project file, where relative file names of data sets start (default: the
    current folder).

    >>> p = parse_problem('''
    ... ion    Yb3+
    ... basis  multiplet
    ... group  D2d
    ... unit   meV
    ... [parameters]
    ... B20  50  free
    ... B40  -80
    ... [levels]
    ... 2F7/2: 0 28.7 - 60.9
    ... ''')
    >>> p.free, round(p.params()["B20"], 2)
    (['B20'], 403.28)
    """
    folder = None if folder is None else Path(folder)
    if text.lstrip("\ufeff \t\r\n").startswith("{"):
        try:
            return _from_dict(json.loads(text.lstrip("\ufeff"), object_pairs_hook=_unique), folder)
        except json.JSONDecodeError as error:
            raise ValueError(f"not valid JSON: {error}") from None
        except (TypeError, AttributeError) as error:
            raise ValueError(f"an entry has the wrong type: {error}") from None
    return _from_dict(_text_to_dict(text.lstrip("\ufeff")), folder)


def run_fit(problem: Problem, options: Mapping | None = None, callback: Callable | None = None,
            fit=None):
    """(fit, result) of a problem as ``starkfield fit`` computes them: one
    :class:`~starkfield.fit.data.DataFit` of the levels and all data sets, also where there are
    level energies alone, from the start values of the problem. The command line and the desktop
    program both use this, so that they give the same numbers, errors and claims. ``options``:
    arguments of ``fit``, before those of the problem's ``search``. ``fit``: the fit object, if the
    caller has built it already (a ``LevelFit`` for what only that one can do)."""
    if fit is None:
        fit = problem.data_fit()
    extra = {} if callback is None else {"callback": callback}
    result = fit.fit(start=problem.start() or None, **extra,
                     **(problem.search | dict(options or {})))
    return fit, result


def load_problem(path: str | Path) -> Problem:
    """Read a problem file, JSON or plain text."""
    try:
        return parse_problem(Path(path).read_text(encoding="utf-8"), Path(path).parent)
    except ValueError as error:                 # also UnicodeDecodeError
        raise ValueError(f"{path}: {error}") from None


def _content(problem: Problem, folder: Path) -> str:
    """The text of the project file of ``problem`` as it stands in ``folder``."""
    content = problem.to_dict()
    if problem.data:
        old = problem._base()
        entries = [e if e.get("sha256") or not (old / e["file"]).is_file() else e | _hashes(e, old)
                   for e in problem.data]
        if old.resolve() != folder.resolve():
            entries = [_moved(e, old.resolve(), folder.resolve()) for e in entries]
        content["data"] = _plain(entries)
    return json.dumps(content, indent=2, ensure_ascii=False) + "\n"


def save_problem(problem: Problem, path: str | Path, overwrite: bool = False) -> None:
    """Write a problem as JSON. An existing file raises ``FileExistsError`` unless ``overwrite``.

    Recipes are written out; relative file names of data sets are rewritten if the folder changes,
    and a missing sha256 of a data file that is there is filled in.
    """
    write_text(_content(problem, Path(path).parent), path, overwrite)


_TEMPLATE = """\
# starkfield problem file. "#" starts a comment; all energies are in the unit given here.
ion       Yb3+
group     D2d             # point group of the site; remove the line if there is none
unit      cm^-1           # or meV, K, GHz, THz
sigma     1.0             # standard deviation of the levels
offset    auto            # "common" if the level at 0 has its own +- error, else "ground"
citation  levels calculated from the LiYF4 parameters of Cheng et al., 10.1016/S1002-0721(16)60133-3

[parameters]            # name value | name value free | name value free low high | name = 0.5 other
zeta  2900   free
B20   400    free
B40   -800   free
B44   -900   free -3000 0
B60   -23
B64   -512

[levels]                  # multiplet: energies; "-" not observed; 17.2+-0.5; 17.2@E1/2
2F7/2: 0 231.3 395.7 491.4
2F5/2: 10321.2 10439.5 10710.5
"""


def template(form: str = "text") -> str:
    """An example problem to start from, as "text" or "json"."""
    if form == "text":
        return f"# {MARK}\n{_TEMPLATE}"
    if form != "json":
        raise ValueError("form must be 'text' or 'json'")
    return json.dumps(parse_problem(_TEMPLATE).to_dict(), indent=2) + "\n"


# ---------------------------------------------------------------- results

def _plain(value):
    """JSON-safe copy: arrays become lists, nan and infinities None."""
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, np.ndarray)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, complex):
        return {"re": value.real, "im": value.imag}
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _spelled(text: str) -> str:
    """JSON text with each lone surrogate (of a file name that is not UTF-8) spelled out as the six
    characters \\udcb5: no UTF-8 file takes it, and no strict reader the escape."""
    return re.sub(r"[\ud800-\udfff]", lambda m: f"\\\\u{ord(m[0]):04x}", text)


def write_text(text: str, path: str | Path, overwrite: bool = False) -> None:
    """Write a file; an existing one raises ``FileExistsError`` unless ``overwrite``.

    A failure leaves an existing file as it was.
    """
    with replacing(path, overwrite) as part:
        part.write_text(text, encoding="utf-8", newline="\n")


def _result_text(content, **beside) -> str:
    """The text of a result file: ``content`` under "result", ``beside`` as further keys."""
    from . import __version__
    record = {"format": RESULT, "version": VERSION, "starkfield": __version__, **MARKED,
              **_plain(beside), "result": _plain(content)}
    return json.dumps(record, indent=2, ensure_ascii=False) + "\n"


def save_result(result, path: str | Path, overwrite: bool = False) -> None:
    """Write a result as JSON: any object with ``to_dict()`` (a ``FitResult``) or a dict.

    Numbers that do not exist (nan) become null. Nothing is ever appended to a file.
    """
    content = result.to_dict() if hasattr(result, "to_dict") else result
    if not isinstance(content, Mapping):
        raise TypeError("result must be a dict or have a to_dict() method")
    write_text(_result_text(content), path, overwrite)


def _result_record(path, text: str | None = None) -> dict:
    """The whole document of a result file, checked; text: as read, else ``path`` is read."""
    try:
        if text is None:
            text = Path(path).read_text(encoding="utf-8")
        record = json.loads(text, object_pairs_hook=_unique)
    except ValueError as error:
        raise ValueError(f"{path}: not valid JSON: {error}") from None
    if not isinstance(record, dict) or record.get("format") != RESULT:
        raise ValueError(f"{path}: not a starkfield result file")
    if record.get("version") != VERSION:
        raise ValueError(f"{path}: version {record.get('version')} is not supported")
    return record


def load_result(path: str | Path) -> dict:
    """The dict written by :func:`save_result`."""
    return _result_record(path)["result"]


# ---------------------------------------------------------------- measured spectra

_COMMENTS = "#%!'\""
_NO_VALUE = ("", "-", "na", "n/a")            # first cell of a header that has numbers after it


def _floats(words: list[str], comma: bool) -> list[float]:
    """The numbers of a row; ValueError if a cell is none."""
    if not comma:
        try:
            return list(map(float, words))                   # the usual case, and fast
        except ValueError:
            pass                                             # D exponents
    return [float(fortran(w, comma)) for w in words]


def _table(path, delimiter: str | None, matrix: bool = False) -> np.ndarray:
    """Rows of numbers of a text file; words are allowed above the first row only. In a matrix, the
    x axis may stand above the first row behind any corner (see :func:`_x_axis`)."""
    text = read_text(path, limit=None)                    # any size; refuses binary files
    comments = _COMMENTS.replace('"', "") if matrix else _COMMENTS    # "T\B",1,2 is an x axis
    lines = [(i, s.strip(), s[:1].isspace()) for i, s in enumerate(text.splitlines(), 1)
             if s.strip() and s.strip()[0] not in comments]
    if delimiter is None:
        last = next((s for _, s, _ in reversed(lines) if s[0] != '"'),
                    lines[-1][1].replace('"', "") if lines else "")
        delimiter = guess_delimiter(last)
    split = []
    for number, line, indented in lines:
        if '"' in line and (delimiter or line[0] == '"'):    # "1,000.5" in quotes is one cell
            try:
                words = next(csv.reader([line], delimiter=delimiter or " ",
                                        skipinitialspace=True))
            except csv.Error as error:
                raise ValueError(f"{path}, line {number}: {error}") from None
            words = [w.strip() for w in words]
        else:
            words = [w.strip() for w in line.split(delimiter)] if delimiter else line.split()
        while words and not words[-1]:                              # a trailing delimiter
            words.pop()
        if words:                                      # a line of delimiters only says nothing
            split.append((number, line, words, indented))
    comma = decimal_comma([(line, words) for _, line, words, _ in split], delimiter)
    rows, header, indented_first, blank_corner = [], [], False, False
    for number, line, words, indented in split:
        try:
            row = _floats(words, comma)
        except ValueError:
            if not rows:
                header.append((number, line, words))
            elif line[0] != '"':
                raise ValueError(f"{path}, line {number}: not a row of numbers: {line!r}") from None
            continue
        if line[0] == '"' and not (matrix and len(words) > 1):     # a quoted number: a comment
            continue
        if matrix and len(rows) == 1 and indented_first and len(row) == len(rows[0]) + 1:
            rows[0], blank_corner = [np.nan, *rows[0]], True    # an x axis behind a blank corner
        if rows and len(row) != len(rows[0]):
            raise ValueError(f"{path}, line {number}: {len(row)} columns, expected {len(rows[0])}")
        if not rows:
            indented_first = indented
        rows.append(row)
    if not rows:
        header_width = None                            # every line must be looked at by itself
    else:
        header_width = len(rows[0])
    axis = None
    if matrix and header_width and header_width > 1 and not blank_corner:
        axis = _x_axis(path, header, header_width - 1, comma)
    for number, line, words in header:                  # a first row is not lost as "header"
        if axis and number == axis[0]:
            continue
        if not matrix and words[0].lower() in _NO_VALUE \
                and any(w and is_number(fortran(w, comma)) for w in words[1:]):
            log.warning("%s, line %d: %r is taken as a header, its first cell holds no value",
                        path, number, line)
        elif unread_row(words, header_width or len(words)):
            raise ValueError(f"{path}, line {number}: not a row of numbers: {line!r}")
    if comma and all(three_digits(w) for _, _, words, _ in split for w in words if "," in w) \
            and any("," in line for _, line, _, _ in split):
        log.warning("%s: commas are read as decimal signs (\"1,000\" is 1)", path)
    if not rows:
        raise ValueError(f"{path}: no numbers found")
    if axis:
        x = [float(fortran(w, comma)) for w in axis[2][-header_width + 1:]]
        steps = np.diff(x)              # a title such as "run 12 5" looks like an x axis
        doubtful = (len(x) < 3 or not (np.all(steps > 0) or np.all(steps < 0))
                    or x == rows[0][1:])
        log.log(logging.WARNING if doubtful else logging.INFO, "%s, line %d: %r is taken as the x "
                "axis (a title starts with #)", path, axis[0], axis[1])
        rows.insert(0, [np.nan, *x])
    return np.array(rows)


def _x_axis(path, header: list, n: int, comma: bool):
    """(line number, line, cells) of the line above the first row of a matrix that ends with its
    ``n`` x values, whatever stands before them; None if there is none. A damaged row must not take
    the place of the axis, so this is refused: a line with numbers (a second such line too) between
    the axis and the first row, and without an axis a line with numbers directly above the first row
    (skipped, the first row would be read as the axis)."""
    def ends_with_axis(words):
        return len(words) >= n and all(w and is_number(fortran(w, comma)) for w in words[-n:]) \
            and not (len(words) > n and words[-n - 1] and is_number(fortran(words[-n - 1], comma)))

    hint = "write the axis as bare numbers, without units (a title starts with #)"
    axis = next((k for k, (_, _, words) in enumerate(header) if ends_with_axis(words)), None)
    if axis is not None:
        for number, line, words in header[axis + 1:]:
            if holds_numbers(words, comma):
                raise ValueError(f"{path}, line {number}: {line!r} holds numbers and stands between "
                                 f"the x axis (line {header[axis][0]}) and the first row: is one of "
                                 "them damaged, or a title? (a title starts with #)")
        return header[axis]
    if header:
        number, line, words = header[-1]
        named = len(words) == n + 1 and all(any(c.isdigit() for c in w) for w in words[1:])
        if named or holds_numbers(words, comma):
            raise ValueError(f"{path}, line {number}: {line!r} stands above the first row and holds "
                             f"numbers, but does not end with the {n} values of the x axis: {hint}")
    return None


def read_columns(path: str | Path, delimiter: str | None = None, window=None,
                 columns=None) -> np.ndarray:
    """Columns of a measured spectrum: ``x, y, error = read_columns(path)``.

    Lines that start with # % ! or a quote are comments, and words are allowed above the first row
    of numbers. The delimiter is guessed (tab, semicolon, comma, else blanks); in a file without any
    decimal point that is not separated by commas, a comma inside a number is the decimal sign.
    window : (low, high), keeps the rows with low <= x <= high, x being the first column returned.
    columns : indices of the columns to return; without it the file must have 2 to 4 columns.
    """
    data = _table(path, delimiter)
    if columns is not None:
        try:
            data = data[:, list(columns)]
        except IndexError:
            raise ValueError(f"{path} has only {data.shape[1]} columns") from None
    elif not 2 <= data.shape[1] <= 4:
        raise ValueError(f"{path} has {data.shape[1]} columns; choose some with columns=(...)")
    if window is not None:
        low, high = window
        data = data[(data[:, 0] >= low) & (data[:, 0] <= high)]
        if not len(data):
            raise ValueError(f"{path}: no data between {low} and {high}")
    return data.T


def read_map(path: str | Path, delimiter: str | None = None, layout: str = "long"
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gridded data: (x, y, z) with z of shape (len(y), len(x)).

    layout "long": three columns x, y, z, one row per grid point in any order; missing points are
    nan, and a grid of more than ten places per row of the file is refused. "matrix": the first row
    holds the x axis (its first cell, a number, a word or blank, is ignored), and every other row one
    y value followed by its z values. A title above the axis starts with "#".
    """
    data = _table(path, delimiter, matrix=layout == "matrix")
    if layout == "matrix":
        if min(data.shape) < 2:
            raise ValueError(f"{path}: a matrix needs a row with the x axis, a column with the y "
                             "axis and at least one value")
        return data[0, 1:], data[1:, 0], data[1:, 1:]
    if layout != "long":
        raise ValueError("layout must be 'long' or 'matrix'")
    if data.shape[1] != 3:
        raise ValueError(f"{path} has {data.shape[1]} columns, a map in the long layout has 3")
    x, i = np.unique(data[:, 0], return_inverse=True)
    y, j = np.unique(data[:, 1], return_inverse=True)
    if len(set(zip(i, j))) < len(data):
        raise ValueError(f"{path}: a grid point is given twice")
    if len(x) * len(y) > 10 * len(data):                      # before the memory is taken
        raise ValueError(f"{path}: {len(data)} points would need a grid of {len(y)} x {len(x)}; "
                         "round x and y to a common grid")
    z = np.full((len(y), len(x)), np.nan)
    z[j, i] = data[:, 2]
    if np.isnan(z).mean() > 0.5:
        log.warning("%s: more than half of the grid is empty; are the axes on a grid?", path)
    return x, y, z


def background(x, points, kind: str = "linear") -> np.ndarray:
    """Background at x through hand-picked ``points`` [(x, y), ...], "linear" or "spline".

    The spline is a natural cubic spline. Beyond the outer points the end value is kept.
    """
    points = np.asarray(points, float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
        raise ValueError("points must be at least two pairs (x, y)")
    px, py = points[np.argsort(points[:, 0])].T
    if np.any(np.diff(px) == 0):
        raise ValueError("two background points have the same x")
    x = np.asarray(x, float)
    if kind == "linear":
        return np.interp(x, px, py)
    if kind != "spline":
        raise ValueError("kind must be 'linear' or 'spline'")
    from scipy.interpolate import CubicSpline
    return CubicSpline(px, py, bc_type="natural")(np.clip(x, px[0], px[-1]))
