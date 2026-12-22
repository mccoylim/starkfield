"""Problem files, result files and measured spectra.

A problem (ion, site, parameters, observed levels) is one JSON object:

==============  ==================================================================================
key             value
==============  ==================================================================================
format          "starkfield-problem"
version         1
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
sigma           standard deviation of levels without their own (default 1 cm^-1)
offset          zero of the observed energies: "auto" (default), "ground", "common",
                "multiplet", null; see ``starkfield.fit.levels.LevelFit``
truncate        null, or the energy above which free-ion states are dropped
field           [Bx, By, Bz] in tesla; ``k``: orbital reduction factor (1); ``temperature`` in K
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

Reading converts everything to cm^-1 and the package convention; :func:`save_problem` writes these.
Numbers are written with a decimal point. A comma directly before a digit (``12,5``) in a level
line is refused, and so are true, false, infinite numbers and a key or name that is given twice.
No function here replaces a file unless ``overwrite=True``.
"""
from __future__ import annotations

import json
import logging
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np

from .export import replacing
from .field import _convention, convert, unit_factor
from .freeion import free_ion
from .hamiltonian import Hamiltonian
from .ion import Ion
from .symmetry import PointGroup

log = logging.getLogger(__name__)

__all__ = ["Problem", "load_problem", "parse_problem", "save_problem", "template", "save_result",
           "load_result", "write_text", "read_columns", "read_map", "background"]

PROBLEM, RESULT, VERSION = "starkfield-problem", "starkfield-result", 1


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
    sigma: float = 1.0
    offset: str | None = "auto"
    truncate: float | None = None
    field: list[float] | None = None
    k: float = 1.0
    temperature: float | None = None
    citation: str = ""

    def __post_init__(self):
        h = self.hamiltonian
        h._check_names([*self.free, *self.ties])
        given = h.resolve({n: v for n, v in self.parameters.items() if v is not None})
        # values that the group ties to others (B44 in Oh) have been checked and are redundant
        self.parameters = {n: v for n, v in self.parameters.items() if n in given or not v
                           and n not in h._ties}
        if twice := set(self.parameters) & set(self.ties):
            raise ValueError(f"both a value and a tie: {', '.join(sorted(twice))}")
        if twice := set(self.free) & set(self.ties):
            raise ValueError(f"both free and tied: {', '.join(sorted(twice))}")
        if missing := [n for n, v in self.parameters.items() if v is None and n not in self.free]:
            raise ValueError(f"no value for the fixed parameters {', '.join(missing)}")
        if wrong := set(self.bounds) - set(self.free):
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
                raise ValueError(f"no value for {name}")
            return values[name]

        return {name: value(name) for name in dict.fromkeys([*values, *self.free, *self.ties])}

    def solve(self, **options):
        """Level scheme at :meth:`params` and the field of the problem."""
        return self.hamiltonian.solve(self.params(), **({"B": self.field, "k": self.k} | options))

    def level_fit(self):
        """The :class:`starkfield.fit.levels.LevelFit` of this problem."""
        from .fit.levels import LevelFit
        if self.field is not None and np.any(self.field):
            raise ValueError("level fits are done at zero field: remove 'field' from the problem, "
                             "or fit spectra in a field with starkfield.fit.infield")
        if not self.free or not self.levels:
            raise ValueError("a fit needs free parameters and observed levels")
        fixed = {n: v for n, v in self._known().items() if n not in self.free}
        h = self.hamiltonian
        return LevelFit(h.ion, self.levels, h.group, free=list(self.free), fixed=fixed,
                        ties=self.ties, bounds={n: tuple(b) for n, b in self.bounds.items()},
                        sigma=self.sigma, offset=self.offset, truncate=self.truncate)

    def start(self) -> dict[str, float]:
        """Start values of the free parameters that have one."""
        known = self._known()
        return {n: known[n] for n in self.free if n in known}

    def to_dict(self) -> dict:
        """The JSON object of the module docstring."""
        out = {"format": PROBLEM, "version": VERSION, "unit": "cm^-1", "convention": "starkfield"}
        return _plain(out | {f.name: getattr(self, f.name) for f in fields(self)})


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


def _refuse_odd(value, where: str = "") -> None:
    """No entry of a problem is true or false, and every number is finite."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            _refuse_odd(item, f"{where}.{key}" if where else str(key))
    elif isinstance(value, list):
        for i, item in enumerate(value):
            _refuse_odd(item, f"{where}[{i}]")
    elif (isinstance(value, bool)
          or isinstance(value, (int, float)) and not abs(value) <= sys.float_info.max):
        shown = str(value).lower() if isinstance(value, float | bool) else "a huge integer"
        raise ValueError(f"{where}: {shown} is not allowed; give a finite number, "
                         "or null where nothing is known")


def _check_types(data: Mapping) -> None:
    """Entries whose wrong type would show only later, or not at all."""
    def number(x):
        return isinstance(x, (int, float))

    wanted = (
        (("sigma", "k"), "a number", number),
        (("temperature", "truncate"), "a number or null", lambda x: x is None or number(x)),
        (("ion", "basis", "unit", "convention"), "a text", lambda x: isinstance(x, str)),
        (("multiplet", "group", "setting", "free_ion", "offset", "citation"), "a text or null",
         lambda x: x is None or isinstance(x, str)),
        (("free",), "a list of names", lambda x: isinstance(x, list)),
        (("field",), "three numbers [Bx, By, Bz] in tesla, or null",
         lambda x: x is None or isinstance(x, list) and len(x) == 3 and all(map(number, x))))
    for keys, what, right in wanted:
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
    known = ("energy", "sigma", "irrep", "g", "g_sigma", "multiplet")
    if unknown := set(level) - set(known):
        raise ValueError(f"unknown keys of a level: {', '.join(sorted(unknown))}")
    return {k: v * scale if k in ("energy", "sigma") and v is not None else v
            for k, v in level.items()}


def _from_dict(data: Mapping) -> Problem:
    data = dict(data)
    if data.pop("format", PROBLEM) != PROBLEM:
        raise ValueError(f"not a problem file: 'format' must be {PROBLEM!r}")
    _refuse_odd(data)
    _check_types(data)
    if (version := data.pop("version", VERSION)) != VERSION:
        raise ValueError(f"version {version} of the problem format is not supported")
    scale = unit_factor(data.pop("unit", "cm^-1"), "cm^-1")
    convention = data.pop("convention", "starkfield")
    if unknown := set(data) - {f.name for f in fields(Problem)}:
        raise ValueError(f"unknown keys: {', '.join(sorted(unknown))}")
    if "ion" not in data:
        raise ValueError("the key 'ion' is missing")
    basis, multiplet = data.get("basis", "full"), data.get("multiplet")
    translate = _translator(convention, data["ion"], basis, multiplet)

    def scaled(name, value):
        new, factor = translate(name)
        return new, None if value is None else value * factor * scale

    out = data | {
        "parameters": dict(scaled(n, v) for n, v in data.get("parameters", {}).items()),
        "free": [translate(n)[0] for n in data.get("free", [])],
        "bounds": {scaled(n, 0)[0]: sorted(scaled(n, b)[1] for b in pair)
                   for n, pair in data.get("bounds", {}).items()}}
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
    return Problem(**out)


# ---------------------------------------------------------------- plain text

_NUMBERS = ("sigma", "truncate", "k", "temperature")
_WORDS = ("ion", "basis", "multiplet", "group", "setting", "unit", "convention", "free_ion",
          "offset", "citation")
_NONE = ("-", "none", "null", "nan", "?")
_NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_LEVEL = re.compile(rf"(?P<energy>{_NUMBER})(?:(?:\+-|\+/-|±)(?P<sigma>{_NUMBER}))?"
                    r"(?:@(?P<irrep>\S+))?")
_TERM = re.compile(rf"\s*([-+]?)\s*(?:({_NUMBER})\s*\*?\s*)?([A-Za-z]\w*)")


def _setting_line(line: str, data: dict) -> None:
    key, _, value = line.partition(" ") if " " in line else (line, "", "")
    key, value = key.rstrip(":=").lower(), value.strip().lstrip(":=").strip()
    if not value:
        raise ValueError(f"no value after {key!r}")
    if key not in ("field", *_NUMBERS, *_WORDS):
        raise ValueError(f"unknown key {key!r}")
    if key in data:
        raise ValueError(f"{key!r} is given twice")
    if key == "field":
        data[key] = [float(x) for x in re.split(r"[,\s]+", value.strip("[]()"))]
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


def _text_to_dict(text: str) -> dict:
    data: dict = {"parameters": {}, "free": [], "ties": {}, "bounds": {}, "levels": {}}
    sections = {"[parameters]": _parameter_line, "[levels]": _level_line}
    read = _setting_line
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#")[0].replace("\t", " ").strip()
        if not line:
            continue
        if line.startswith("["):
            if line.lower() not in sections:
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
    return data


def parse_problem(text: str) -> Problem:
    """Problem from JSON or plain text (see the module docstring).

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
    if text.lstrip("\ufeff \t\r\n").startswith("{"):
        try:
            return _from_dict(json.loads(text.lstrip("\ufeff"), object_pairs_hook=_unique))
        except json.JSONDecodeError as error:
            raise ValueError(f"not valid JSON: {error}") from None
        except (TypeError, AttributeError) as error:
            raise ValueError(f"an entry has the wrong type: {error}") from None
    return _from_dict(_text_to_dict(text.lstrip("\ufeff")))


def load_problem(path: str | Path) -> Problem:
    """Read a problem file, JSON or plain text."""
    try:
        return parse_problem(Path(path).read_text(encoding="utf-8"))
    except ValueError as error:                 # also UnicodeDecodeError
        raise ValueError(f"{path}: {error}") from None


def save_problem(problem: Problem, path: str | Path, overwrite: bool = False) -> None:
    """Write a problem as JSON. An existing file raises ``FileExistsError`` unless ``overwrite``."""
    write_text(json.dumps(problem.to_dict(), indent=2, ensure_ascii=False) + "\n", path, overwrite)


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
        return _TEMPLATE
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


def write_text(text: str, path: str | Path, overwrite: bool = False) -> None:
    """Write a file; an existing one raises ``FileExistsError`` unless ``overwrite``.

    A failure leaves an existing file as it was.
    """
    with replacing(path, overwrite) as part:
        part.write_text(text, encoding="utf-8", newline="\n")


def _result_text(content, **beside) -> str:
    """The text of a result file: ``content`` under "result", ``beside`` as further keys."""
    from . import __version__
    record = {"format": RESULT, "version": VERSION, "starkfield": __version__, **_plain(beside),
              "result": _plain(content)}
    return json.dumps(record, indent=2, ensure_ascii=False) + "\n"


def save_result(result, path: str | Path, overwrite: bool = False) -> None:
    """Write a result as JSON: any object with ``to_dict()`` (a ``FitResult``) or a dict.

    Numbers that do not exist (nan) become null. Nothing is ever appended to a file.
    """
    content = result.to_dict() if hasattr(result, "to_dict") else result
    if not isinstance(content, Mapping):
        raise TypeError("result must be a dict or have a to_dict() method")
    write_text(_result_text(content), path, overwrite)


def load_result(path: str | Path) -> dict:
    """The dict written by :func:`save_result`."""
    try:
        record = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique)
    except ValueError as error:
        raise ValueError(f"{path}: not valid JSON: {error}") from None
    if not isinstance(record, dict) or record.get("format") != RESULT:
        raise ValueError(f"{path}: not a starkfield result file")
    if record.get("version") != VERSION:
        raise ValueError(f"{path}: version {record.get('version')} is not supported")
    return record["result"]


# ---------------------------------------------------------------- measured spectra

_COMMENTS = "#%!'\""


def _is_number(word: str) -> bool:
    try:
        float(word or 0)                                           # "" after a trailing comma
    except ValueError:
        return False
    return True


def _table(path, delimiter: str | None) -> np.ndarray:
    """Rows of numbers of a text file; words are allowed above the first row only."""
    lines = Path(path).read_text(encoding="utf-8-sig", errors="replace").splitlines()
    lines = [(i, s.strip()) for i, s in enumerate(lines, 1)
             if s.strip() and s.strip()[0] not in _COMMENTS]
    if delimiter is None:
        last = lines[-1][1] if lines else ""
        delimiter = next((d for d in "\t;" if d in last), None)
        if delimiter is None and "," in last and all(map(_is_number, last.split(","))):
            delimiter = ","
    split = []
    for number, line in lines:
        words = [w.strip() for w in line.split(delimiter)] if delimiter else line.split()
        while words and not words[-1]:                              # a trailing delimiter
            words.pop()
        split.append((number, line, words))
    # the decimal sign is that of the rows of numbers; a header may hold any dot or comma
    decimal_comma = delimiter in ("\t", ";", None) and not any(
        "." in line for _, line, words in split
        if all(w and _is_number(w.replace(",", ".")) for w in words))
    rows: list = []
    for number, line, words in split:
        try:
            row = [float(w.replace(",", ".") if decimal_comma else w) for w in words]
        except ValueError:
            if rows:
                raise ValueError(f"{path}, line {number}: not a row of numbers: {line!r}") from None
            continue                                                # a header line
        if rows and len(row) != len(rows[0]):
            raise ValueError(f"{path}, line {number}: {len(row)} columns, expected {len(rows[0])}")
        rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no numbers found")
    return np.array(rows)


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
    holds the x axis (its first number is ignored), and every other row one y value followed by its
    z values.
    """
    data = _table(path, delimiter)
    if layout == "matrix":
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
