# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Published parameter sets, each with its source and with what is known about it.

One record is one file ``data/library/<id>.json``. The numbers in ``values`` are as printed: units,
order and signs of the paper, nothing converted. ``recipe`` says, as data, how they make an object
of this package: :meth:`Record.spin_hamiltonian` for a spin Hamiltonian, :meth:`Record.parameters`
for a crystal field, :meth:`Record.axis` and :meth:`Record.crystal_axes` for the directions that the
paper gives. Read ``convention``, ``frame`` and ``notes`` too. ``status`` says how far a record was
checked: "transcribed" (copied from the page; a ``check``, if there is one, says what did and did
not follow), "recomputed" (a printed number that is independent of the record's own numbers follows
within a stated bound) or "disputed" (a printed number does not follow). ``second_reader`` says
whether the numbers were read again, independently, from the page. What a paper does not state is
None.

>>> from starkfield import library
>>> library.search(ion="Eu3+", host="Y2SiO5")[:2]
['eu151-y2sio5-1-5d0-ma2017', 'eu151-y2sio5-1-5d0-zambrini2017']
>>> record = library.load("eu151-y2sio5-1-7f0-ma2017")
>>> record.values["D"]
{'value': -12.3819, 'error': 0.0001, 'unit': 'MHz'}
>>> levels = 1e3 * record.spin_hamiltonian().system().levels()          # MHz
>>> (levels[2::2] - levels[:-2:2]).round(2).tolist()
[46.18, 34.54]
>>> other = record.spin_hamiltonian().image(record.axis("C2"))          # the other subsite
>>> print(record.cite())
arXiv:1711.01814, doi:10.1016/j.jlumin.2018.05.041, Table 1, p. 9
"""
from __future__ import annotations

import json
import logging
import re
import textwrap
from dataclasses import dataclass, field
from difflib import get_close_matches
from importlib.resources import files

import numpy as np

from . import hyperfine
from ._rotations import euler_matrix
from .freeion import apply_ratios, literature_set

__all__ = ["Record", "search", "load"]

log = logging.getLogger(__name__)

KINDS = ("crystal_field", "spin_hamiltonian")
_TO_GHZ = {"GHz": 1.0, "MHz": 1e-3, "MHz/T": 1e-3, "kHz/G": 1e-2, "1": 1.0}    # kHz/G = 0.01 GHz/T
_UNITS = {"g": ("1",), "A": ("MHz", "GHz"), "Q": ("MHz",), "M": ("MHz/T", "kHz/G")}   # of a tensor
#: names of the coefficients for the helpers of rank 3 and 4 (null: not given, taken as zero)
_HIGHER = {"octupole": (hyperfine.tetragonal_octupole, 3),
           "hexadecapole": (hyperfine.tetragonal_hexadecapole, 2)}
_AXES = ("axes", "no_axes", "axis_warnings", "warning")                # keys of every recipe
_KEYS = {"spin_hamiltonian": (*_UNITS, "P", *_HIGHER, "leave_out", "convention", "passive", "g_n",
                              "g_n_note", *_AXES),
         "crystal_field": ("rename", "ratios", "leave_out", *_AXES)}


def _number(x: float) -> str:
    """Every digit that is needed to read the float back, and no exponent."""
    return np.format_float_positional(float(x), trim="-")


def _wrap(text: str) -> str:
    return textwrap.fill(text, 100, initial_indent="  ", subsequent_indent="    ",
                         break_long_words=False, break_on_hyphens=False)


@dataclass(frozen=True)
class Record:
    """One published parameter set. ``values`` maps a name to value, error (or None) and unit;
    ``fixed`` maps the names the paper held fixed (or did not fit) to where they are from;
    ``source`` has doi, arxiv, table, page (of the PDF named in version) and version; ``recipe``
    names the values that make each object, so that the numbers need no hand-written rotation,
    sign or unit."""

    id: str
    ion: str
    isotope: str | None
    host: str
    site: str
    point_group: str | None
    level: str | None
    kind: str
    values: dict
    error_kind: str | None
    fixed: dict
    convention: str
    angles: str | None
    frame: str | None
    temperature_K: float | None
    source: dict
    status: str
    check: str | None
    notes: list
    second_reader: bool
    recipe: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        level = f", {self.level}" if self.level else ""
        temperature = ("" if self.temperature_K is None
                       else f", {_number(self.temperature_K)} K")
        once = "" if self.second_reader else ", numbers read once only"
        lines = [f"Record {self.id} ({self.status}{once})",
                 f"  {self.isotope or self.ion} in {self.host}, site {self.site}{level}, "
                 f"{self.kind.replace('_', ' ')}{temperature}"]
        for name, entry in self.values.items():
            error = "" if entry["error"] is None else f" +- {_number(entry['error'])}"
            unit = "" if entry["unit"] == "1" else f" {entry['unit']}"
            lines.append(f"  {name:8s} = {_number(entry['value'])}{error}{unit}")
        error_kind = self.error_kind
        if error_kind is None and any(e["error"] is not None for e in self.values.values()):
            error_kind = "not stated"
        prose = {"convention": self.convention, "angles": self.angles,
                 "frame": self.frame or "not stated", "error kind": error_kind,
                 "fixed or not fitted": ", ".join(self.fixed), "check": self.check}
        lines += [_wrap(f"{label}: {text}") for label, text in prose.items() if text]
        lines += [_wrap(f"note: {note}") for note in self.notes]
        lines.append(_wrap(f"from {self.cite()}"))
        return "\n".join(lines)

    def cite(self) -> str:
        """Where the numbers are printed."""
        s = self.source
        names = [f"arXiv:{s['arxiv']}" if s["arxiv"] else None,
                 f"doi:{s['doi']}" if s["doi"] else None, s["table"], f"p. {s['page']}"]
        return ", ".join(name for name in names if name)

    def spin_hamiltonian(self, g_n: float | None = None) -> hyperfine.SpinHamiltonian:
        """The tensors of the record in GHz and GHz/T, in the axes of ``frame``, by ``recipe``.

        In ``recipe``, ``P`` names the value of P (I_z^2 - I(I+1)/3), ``octupole`` and
        ``hexadecapole`` the coefficients of :func:`~starkfield.hyperfine.tetragonal_octupole` and
        :func:`~starkfield.hyperfine.tetragonal_hexadecapole`, and ``leave_out`` the values that
        are not part of the Hamiltonian (a strain term of one sample).

        ``null`` as the third name of a diagonal ``Q`` stands for -(Q_xx + Q_yy): a traceless Q
        that takes both numbers from the first two names.

        ``g_n`` is the nuclear g factor, for a record whose paper prints no M. By default it is the
        value that the paper prints (``recipe["g_n"]`` names it), else that of
        :func:`starkfield.hyperfine.isotope`, also where the paper neglects the term.
        A warning gives a number taken from there, and whatever else the record leaves to a choice.
        """
        self._need("spin_hamiltonian", "parameters()")
        self._check_recipe()
        nucleus = hyperfine.isotope(self.isotope) if self.isotope else None
        spin = nucleus.I if nucleus else 0
        tensors = {name: self._tensor(self.recipe[name]) for name in _UNITS if name in self.recipe}
        if "P" in self.recipe:
            tensors["Q"] = self._ghz(self.recipe["P"]) * np.diag([-1.0, -1.0, 2.0]) / 3
        for part, (build, _) in _HIGHER.items():
            if part in self.recipe:
                tensors[part] = build(*(0.0 if n is None else self._ghz(n)
                                        for n in self.recipe[part]))
        choices = []
        if g_n is not None and ("M" in tensors or not spin):
            raise ValueError(f"{self.id} takes no g_n: its printed H has no nuclear term that "
                             "would need it")
        if g_n is None and "g_n" in self.recipe:
            g_n = self._ghz(self.recipe["g_n"])                    # no unit: as it is
        if g_n is None and spin and "M" not in tensors:
            g_n = nucleus.g_n
            choices = [f"g_n = {g_n:.5g} is from starkfield.hyperfine.isotope({self.isotope!r}), "
                       "not from the paper"]
            if "g_n_note" in self.recipe:
                choices.append(self.recipe["g_n_note"])
        if "leave_out" in self.recipe:
            choices.append(f"left out: {', '.join(self.recipe['leave_out'])}")
        self._warn(choices)
        return hyperfine.SpinHamiltonian.from_tensors(spin, g_n=g_n, **tensors)

    def parameters(self) -> dict[str, float]:
        """The crystal-field record in cm^-1, in the names and the convention of this package,
        for ``Hamiltonian(Ion(record.ion), record.point_group).solve``.

        No record prints M2, M4, P4, P6: they come from the ratios of the set that ``recipe``
        names, and a warning gives them. The zero of energy is not that of the paper's tables.
        """
        self._need("crystal_field", "spin_hamiltonian()")
        self._check_recipe()
        rename, left_out = self.recipe["rename"], self.recipe["leave_out"]
        printed = {rename.get(name, name): entry["value"]
                   for name, entry in self.values.items() if name not in left_out}
        source = self.recipe["ratios"]
        out = apply_ratios(printed, literature_set(source)["ratios"])
        added = ", ".join(f"{name} = {out[name]:.6g}" for name in out if name not in printed)
        self._warn([f"{added} cm^-1 are not printed but follow from the ratios of the {source} set",
                    f"left out (hyperfine): {', '.join(left_out)}"])
        return out

    def axis(self, name: str) -> np.ndarray:
        """The direction ``name`` ("C2", "D1", "D2") as the paper gives it: a unit vector in the
        axes of what :meth:`spin_hamiltonian` or :meth:`parameters` builds.

        ``ValueError`` where the paper gives none. D1 and D2 are axes of polarisation: their sense is
        the choice of the paper, and both reversed is the other subsite. ``record.spin_hamiltonian().image(
        record.axis("C2"))`` is the other subsite.
        """
        self._check_recipe()
        axes = self.recipe.get("axes", {})
        if name not in axes:
            near = [a for a in axes if a.lower() == str(name).strip().lower()]
            if near:
                raise ValueError(f"{self.id} has no axis {name!r}: did you mean {near[0]!r}?")
            why = self.recipe.get("no_axes", "the paper gives no such direction")
            raise ValueError(f"{self.id} has no axis {name!r}, since {why}; it has "
                             f"{', '.join(axes) or 'none'}")
        if name in self.recipe.get("axis_warnings", {}):
            log.warning("%s, axis %s: %s", self.id, name, self.recipe["axis_warnings"][name])
        return self._direction(axes[name])

    def crystal_axes(self) -> np.ndarray:
        """The rotation from the axes of ``frame`` to (D1, D2, b): its rows are D1, D2 and b (the
        axis "C2") as the paper prints them, made exactly orthogonal (the nearest proper rotation).

        ``record.spin_hamiltonian().rotated(record.crystal_axes())`` is the ion in (D1, D2, b), in
        the subsite of the record. ``ValueError`` where the paper does not give all three.
        """
        self._check_recipe()
        axes, names = self.recipe.get("axes", {}), ("D1", "D2", "C2")
        if not set(names) <= set(axes):
            why = self.recipe.get("no_axes",
                                  "its paper does not give D1, D2 and b in the axes of the record")
            raise ValueError(f"{self.id} has no crystal axes, since {why}")
        printed = np.array([self._direction(axes[name]) for name in names])
        u, _, vt = np.linalg.svd(printed)
        rotation = u @ vt
        if np.linalg.det(rotation) < 0:
            raise ValueError(f"the printed D1, D2 and b of {self.id} are a left-handed set, so no "
                             "rotation has them as its rows")
        said = self.recipe.get("axis_warnings", {})
        notes = list(dict.fromkeys(said[name] for name in names if name in said))    # once each
        off = np.abs(printed @ printed.T - np.eye(3)).max()
        if off > 1e-6:
            notes.append(f"the printed D1, D2 and b are off from orthogonal by {off:.1e}; the "
                         "nearest rotation is taken")
        if notes:
            log.warning("%s, crystal axes: %s", self.id, "; ".join(notes))
        return rotation

    def _direction(self, how: dict) -> np.ndarray:
        """The unit vector that the part ``how`` of ``recipe["axes"]`` describes."""
        if "vector" in how:
            return np.array(how["vector"], float) / np.linalg.norm(how["vector"])
        angles = np.radians([self.values[n]["value"] for n in how.get("polar", how.get("angles"))])
        if "polar" in how:
            theta, phi = angles
            return np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi),
                             np.cos(theta)])
        R = euler_matrix(*angles)               # the same convention as the tensors of the record
        return (R.T if self.recipe["passive"] else R)[how["row"]].copy()

    def _check_recipe(self) -> None:
        """A sentence for a recipe that would fail obscurely or build a wrong object."""
        def fail(what):
            raise ValueError(f"the recipe of {self.id} {what}")

        def read(names, what, counts, units):
            if not isinstance(names, list) or len(names) not in counts:
                fail(f"needs {' or '.join(map(str, counts))} names for {what}, not {names!r}")
            for name in (str(n).removeprefix("-") for n in names):
                if name not in self.values:
                    fail(f"names {name!r} for {what}, which is not in values")
                unit = self.values[name]["unit"]
                if units and unit not in units:
                    fail(f"reads {name} for {what} in {unit!r}, which has to be "
                         f"{' or '.join(units)}")

        recipe = self.recipe
        if not recipe:
            fail("is missing, so nothing can be built from the record")
        unknown = [key for key in recipe if key not in _KEYS.get(self.kind, ())]
        if unknown:
            fail(f"has the unknown key {', '.join(map(repr, unknown))}")
        if "g_n" in recipe:
            if not isinstance(recipe["g_n"], str) or "M" in recipe:
                fail(f"needs the name of a value for g_n, and no M beside it, not {recipe['g_n']!r}")
            read([recipe["g_n"]], "g_n", (1,), ("1",))
        eulers = []                               # what is turned by angles
        if self.kind == "crystal_field":
            for key in ("rename", "ratios", "leave_out"):
                if key not in recipe:
                    fail(f"lacks {key!r}")
            for key in ("rename", "leave_out"):
                read(list(recipe[key]), key, range(len(self.values) + 1), ())
            used = [name for name in self.values if name not in recipe["leave_out"]]
            read(used, "the crystal field", [len(used)], ("cm^-1",))
        elif not any(name in recipe for name in _UNITS):
            fail("gives no tensor (g, A, Q or M)")
        elif "leave_out" in recipe:
            read(list(recipe["leave_out"]), "leave_out", range(len(self.values) + 1), ())
        if "P" in recipe:
            if not isinstance(recipe["P"], str) or "Q" in recipe:
                fail(f"needs the name of a value for P, and no Q beside it, not {recipe['P']!r}")
            read([recipe["P"]], "P", (1,), ("MHz",))
        for part, (_, count) in _HIGHER.items():
            if part in recipe:
                names = recipe[part]
                if not isinstance(names, list) or len(names) != count:
                    fail(f"needs {count} names (or null) for {part}, not {names!r}")
                given = [n for n in names if n is not None]
                read(given, part, range(1, count + 1), ("MHz",))
        for tensor in (name for name in _UNITS if name in recipe):
            part = recipe[tensor]
            if not isinstance(part, dict):
                traceless = (tensor == "Q" and isinstance(part, list) and len(part) == 3
                             and part[2] is None)
                read(part[:2] if traceless else part, tensor, (2,) if traceless else (3, 6),
                     _UNITS[tensor])
                continue
            if not {"principal"} <= set(part) <= {"principal", "angles"}:
                fail(f"needs 'principal', and may give 'angles', for {tensor}, not {list(part)}")
            read(part["principal"], tensor, (3,), _UNITS[tensor])
            if "angles" in part:
                read(part["angles"], f"the angles of {tensor}", (3,), ("deg",))
                eulers.append(tensor)
        for axis, how in recipe.get("axes", {}).items():
            if set(how) == {"vector"}:
                if np.shape(how["vector"]) != (3,) or not np.linalg.norm(how["vector"]):
                    fail(f"needs 3 numbers, not all zero, for the vector of axis {axis}")
            elif set(how) == {"polar"}:
                read(how["polar"], f"axis {axis}", (2,), ("deg",))
            elif set(how) == {"row", "angles"} and how["row"] in (0, 1, 2):
                read(how["angles"], f"axis {axis}", (3,), ("deg",))
                if recipe.get("convention") != "zyz":
                    fail(f"reads axis {axis} from Euler angles, which needs the convention 'zyz'")
                eulers.append(f"axis {axis}")
            else:
                fail(f"needs 'vector', 'polar', or 'row' (0, 1 or 2) with 'angles' for axis {axis}")
        if eulers:
            if recipe.get("convention") not in ("zyz", "zxz"):
                fail(f"has angles for {eulers[0]} and so needs the convention 'zyz' or 'zxz', not "
                     f"{recipe.get('convention')!r}")
            if not isinstance(recipe.get("passive"), bool):
                fail(f"has angles for {eulers[0]} and so needs passive, true or false")

    def _need(self, kind: str, other: str) -> None:
        if self.kind != kind:
            raise ValueError(f"{self.id} is a {self.kind.replace('_', ' ')} record: use {other}")

    def _warn(self, choices: list) -> None:
        choices = choices + [w for w in [self.recipe.get("warning")] if w]
        if choices:
            log.warning("%s: %s", self.id, "; ".join(choices))

    def _ghz(self, name: str) -> float:
        """The value ``name`` in GHz or GHz/T (a g value as it is); "-E" is minus E."""
        entry = self.values[name.lstrip("-")]
        sign = -1 if name.startswith("-") else 1
        return sign * entry["value"] * _TO_GHZ[entry["unit"]]

    def _tensor(self, part) -> np.ndarray:
        """Principal values (with Euler angles, if the recipe gives them), or the printed
        components xx, yy, zz and, for a symmetric tensor that is not diagonal, xy, xz, yz."""
        if isinstance(part, dict):
            angles = [self.values[n]["value"] for n in part.get("angles", ())] or (0, 0, 0)
            return hyperfine.principal([self._ghz(n) for n in part["principal"]], angles,
                                       self.recipe.get("convention", "zyz"),
                                       self.recipe.get("passive", False))
        diagonal = [None if n is None else self._ghz(n) for n in part[:3]]
        if diagonal[2] is None:                                            # a traceless Q
            diagonal[2] = -diagonal[0] - diagonal[1]
        out = np.diag(diagonal)
        if len(part) == 6:
            xy, xz, yz = (self._ghz(n) for n in part[3:])
            out += np.array([[0, xy, xz], [xy, 0, yz], [xz, yz, 0]])
        return out


def _folder():
    return files(__package__) / "data" / "library"


def _read(name: str) -> dict:
    return json.loads((_folder() / f"{name}.json").read_text(encoding="utf-8"))


def _ids() -> list[str]:
    return sorted(f.name[:-5] for f in _folder().iterdir() if f.name.endswith(".json"))


def _has_ion(record: dict, text: str) -> bool:
    """``text`` (lower case) names the record's ion, its element or an isotope it holds for."""
    element = re.match("[a-z]+", record["ion"].lower()).group()
    if text in (record["ion"].lower(), element):
        return True
    return (re.fullmatch(rf"\d+{element}", text) is not None
            and (record["isotope"] is None or record["isotope"].lower() == text))


def search(ion: str | None = None, host: str | None = None, kind: str | None = None) -> list[str]:
    """Ids of the records with this ion, host and kind, sorted; None takes all.

    ``ion`` is an ion ("Er3+"), an element ("Er") or an isotope ("167Er"); an isotope also finds
    the records of its element that are not tied to one. ``host`` is a formula ("Y2SiO5"). Both are
    read without regard to case or outer spaces. ``kind`` is "crystal_field" or "spin_hamiltonian".
    An empty list: the library has none. If it has no record at all with the ion or the host, the
    log says at INFO which ions and hosts it has.
    """
    if kind is not None and kind not in KINDS:
        raise ValueError(f"kind is one of {', '.join(KINDS)}, not {kind!r}")
    for label, value in (("ion", ion), ("host", host)):
        if value is not None and not isinstance(value, str):
            raise ValueError(f"{label} is a string such as {'Er3+' if label == 'ion' else 'Y2SiO5'!r}"
                             f", not {value!r}")
    records = [_read(name) for name in _ids()]
    wanted = []                                       # (what was asked, does a record fit)
    if ion is not None:
        wanted.append((f"ion {ion!r}", lambda r: _has_ion(r, ion.strip().lower())))
    if host is not None:
        wanted.append((f"host {host!r}", lambda r: r["host"].lower() == host.strip().lower()))
    missing = [asked for asked, fits in wanted if not any(map(fits, records))]
    if missing:
        ions, hosts, isotopes = (", ".join(sorted({r[key] for r in records if r[key]}))
                                 for key in ("ion", "host", "isotope"))
        log.info("the library has no %s; it has the ions %s (isotopes %s) and the hosts %s",
                 " and no ".join(missing), ions, isotopes, hosts)
    return [r["id"] for r in records
            if (kind is None or r["kind"] == kind) and all(fits(r) for _, fits in wanted)]


def load(id: str) -> Record:
    """The record with this id. A disputed one logs a warning that says why."""
    ids = _ids()
    if id not in ids:
        nearest = get_close_matches(str(id), ids, n=3, cutoff=0)
        raise ValueError(f"no record {id!r} in the library; the nearest ids are "
                         f"{', '.join(nearest)}")
    record = Record(**_read(id))
    if record.status == "disputed":
        log.warning("%s is disputed: %s", record.id, record.check)
    return record
