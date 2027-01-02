# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""CIF reader and periodic structures: cell, symmetry operations, sites and neighbours.

Lengths are in angstrom.

>>> crystal = read_cif("yb2ti2o7.cif")                              # doctest: +SKIP
>>> env = crystal.environment("Yb1", n=8)                           # doctest: +SKIP
"""
from __future__ import annotations

import itertools
import logging
import re
from collections import Counter
from dataclasses import dataclass, replace
from math import sqrt
from pathlib import Path

import numpy as np

from ._question import Question, offer, quoted
from .environment import Environment, _classify

log = logging.getLogger(__name__)

_ELEMENTS = set(
    "H D He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge "
    "As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm "
    "Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U "
    "Np Pu Am Cm Bk Cf Es Fm".split())


class CIFError(ValueError):
    """A CIF file that cannot be read unambiguously."""


# --------------------------------------------------------------------------------------- CIF

_TOKEN = re.compile(
    r"""(?P<comment>\#.*)|'(?P<sq>.*?)'(?=\s|$)|"(?P<dq>.*?)"(?=\s|$)|(?P<bare>\S+)""")


def _tokens(text: str):
    """(kind, text) with kind in data, loop, tag, value (CIF 1.1 syntax)."""
    lines = iter(text.splitlines())
    for line in lines:
        if line.startswith(";"):                      # multi-line text field
            body = [line[1:]]
            for line in lines:
                if line.startswith(";"):
                    break
                body.append(line)
            else:
                raise CIFError("unterminated ';' text field")
            yield "value", "\n".join(body).strip()
            line = line[1:]
        for m in _TOKEN.finditer(line):
            if m["comment"]:
                break
            if m["bare"] is None:
                yield "value", m["sq"] if m["sq"] is not None else m["dq"]
                continue
            word = m["bare"]
            if word[0] in "'\"":
                raise CIFError(f"unterminated quote in line: {line.strip()}")
            low = word.lower()
            if low.startswith("data_"):
                yield "data", word[5:]
            elif low == "loop_":
                yield "loop", ""
            elif word.startswith("_"):
                yield "tag", low.replace(".", "_")
            else:
                yield "value", word


def _blocks(text: str) -> dict[str, dict[str, list[str]]]:
    """{block name: {tag: column of values}}."""
    blocks: dict[str, dict[str, list[str]]] = {}
    block = blocks.setdefault("", {})                  # some files omit the data_ header
    tokens = list(_tokens(text))
    i = 0
    while i < len(tokens):
        kind, word = tokens[i]
        i += 1
        if kind == "data":
            block = blocks.setdefault(word, {})
        elif kind == "tag":
            if i >= len(tokens) or tokens[i][0] != "value":
                raise CIFError(f"tag {word} has no value")
            block[word] = [tokens[i][1]]
            i += 1
        elif kind == "loop":
            tags = []
            while i < len(tokens) and tokens[i][0] == "tag":
                tags.append(tokens[i][1])
                i += 1
            values = []
            while i < len(tokens) and tokens[i][0] == "value":
                values.append(tokens[i][1])
                i += 1
            if not tags or len(values) % len(tags):
                raise CIFError(f"loop starting with {tags[:1]}: {len(values)} values do not fill "
                               f"{len(tags)} columns")
            for j, tag in enumerate(tags):
                block[tag] = values[j::len(tags)]
        else:
            raise CIFError(f"value {word!r} without a tag")
    return blocks


def _number(text: str) -> tuple[float | None, float]:
    """(value, standard uncertainty) of a CIF number such as "0.33180(4)"."""
    if text in (".", "?"):
        return None, 0.0
    m = re.fullmatch(r"([+-]?(?:\d+\.?\d*|\.\d+))(?:\((\d+(?:\.\d+)?)\))?([eE][+-]?\d+)?", text)
    if not m:
        raise CIFError(f"not a number: {text!r}")
    mantissa, su, exponent = m.groups()
    scale = 10.0 ** int(exponent[1:]) if exponent else 1.0
    if su is None:
        uncertainty = 0.0
    elif "." in su:
        uncertainty = float(su)
    else:
        uncertainty = int(su) * 10.0 ** -len(mantissa.partition(".")[2])
    return float(mantissa) * scale, uncertainty * scale


def parse_symop(text: str) -> tuple[np.ndarray, np.ndarray]:
    """(W, t) of an operation written like "-y+1/2, x-y, z+0.25": f' = W f + t."""
    parts = "".join(text.split()).lower().split(",")
    if len(parts) != 3:
        raise CIFError(f"symmetry operation needs three components: {text!r}")
    W, t = np.zeros((3, 3), dtype=int), np.zeros(3)
    for i, part in enumerate(parts):
        terms = re.findall(r"[+-]?[^+-]+", part)
        if not terms or "".join(terms) != part:
            raise CIFError(f"cannot read symmetry operation {text!r}")
        for term in terms:
            sign = -1 if term[0] == "-" else 1
            body = term.lstrip("+-")
            if body in ("x", "y", "z"):
                W[i, "xyz".index(body)] += sign
            elif re.fullmatch(r"\d+/\d+|\d*\.?\d+", body):
                num, _, den = body.partition("/")
                t[i] += sign * float(num) / float(den or 1)
            else:
                raise CIFError(f"cannot read symmetry operation {text!r}")
    if round(abs(np.linalg.det(W))) != 1:
        raise CIFError(f"symmetry operation is not invertible: {text!r}")
    rounded = np.round(t * 24) / 24                   # 0.3333 -> 1/3
    return W, np.where(np.abs(rounded - t) < 1e-3, rounded, t)


class _Operations:
    """Set of symmetry operations modulo lattice translations; translations agree to 1e-3."""

    def __init__(self):
        self.translations: dict[bytes, list[np.ndarray]] = {}

    def add(self, W: np.ndarray, t: np.ndarray) -> bool:
        """Add an operation; False if it is already there."""
        if (W, t) in self:
            return False
        self.translations.setdefault(W.astype(int).tobytes(), []).append(t)
        return True

    def __contains__(self, operation) -> bool:
        W, t = operation
        return any(max(abs(x - round(x)) for x in (t - known).tolist()) < 1e-3
                   for known in self.translations.get(W.astype(int).tobytes(), ()))


def _check_group(ops: list[tuple[np.ndarray, np.ndarray]]) -> None:
    known = _Operations()
    for W, t in ops:
        known.add(W, t)
    for (W1, t1), (W2, t2) in itertools.product(ops, ops):
        if (W1 @ W2, W1 @ t2 + t1) not in known:
            raise CIFError("the symmetry operations do not form a group (incomplete loop?)")


@dataclass(frozen=True)
class Site:
    """One atom of the asymmetric unit."""
    label: str
    element: str
    frac: np.ndarray
    su: np.ndarray
    occupancy: float = 1.0
    oxidation: float | None = None
    disorder_group: str | None = None

    def __repr__(self) -> str:
        x, y, z = self.frac
        charge = "?" if self.oxidation is None else f"{self.oxidation:+g}"
        group = f", disorder group {self.disorder_group}" if self.disorder_group else ""
        return (f"Site({self.label}: {self.element} {charge}, frac ({x:.5g}, {y:.5g}, {z:.5g}), "
                f"occupancy {self.occupancy:g}{group})")

    @property
    def disordered(self) -> bool:
        """Partially occupied or member of a disorder group."""
        return self.occupancy < 1 - 1e-6 or self.disorder_group is not None


@dataclass(frozen=True)
class Neighbour:
    """An atom around a site; ``vector`` points from the site to the atom (angstrom)."""
    vector: np.ndarray
    distance: float
    label: str
    element: str
    oxidation: float | None
    occupancy: float
    disorder_group: str | None

    def __repr__(self) -> str:
        x, y, z = self.vector
        where = f"({x:.3f}, {y:.3f}, {z:.3f})"
        return f"Neighbour({self.label} at {self.distance:.3f} angstrom, {where})"


def _by_position(atoms: list[Neighbour], tol: float) -> list[list[Neighbour]]:
    """Group atoms (sorted by distance) that share a position: mixed or overlapping sites."""
    out: list[list[Neighbour]] = []
    for atom in atoms:
        for group in reversed(out):
            if atom.distance - group[0].distance > tol:
                out.append([atom])
                break
            if np.linalg.norm(atom.vector - group[0].vector) < tol:
                group.append(atom)
                break
        else:
            out.append([atom])
    return out


_AROUND = np.array(list(itertools.product((-1, 0, 1), repeat=3)))


def _charge_question(crystal: Crystal, missing: list[str], message: str) -> Question:
    """``message`` as a question for the charges of the sites ``missing`` (labels): one for all
    sites of an element that has no oxidation state anywhere, else one per site."""
    names = {}
    for label in missing:
        element = crystal.site(label).element
        whole = all(s.oxidation is None for s in crystal.sites if s.element == element)
        names[element if whole else label] = whole and element == "O"
    options = []
    for name, oxide in names.items():
        answer, means = (("-2", "the usual charge of an oxide ion, if it is one here") if oxide
                         else (None, f"charge of {name} in units of e"))
        options += offer("charge", {answer: means}, f"--charge {quoted(name + '=VALUE')}")
    return Question(message, options)


def _reduced(lattice: np.ndarray) -> np.ndarray:
    """Integer U such that the rows of U @ lattice are a Minkowski-reduced (shortest) basis.

    The longest vector is replaced by its shortest difference from the plane lattice of the other two
    until it no longer shrinks. The nearest lattice point is then found among the neighbours of the
    rounded one, which fails for a skewed cell.
    """
    U = np.eye(3, dtype=int)
    while True:
        U = U[np.argsort(np.linalg.norm(U @ lattice, axis=1), kind="stable")]
        while True:                                         # Gauss reduction of the two shorter ones
            a, b = U[:2] @ lattice
            b_new = U[1] - round(a @ b / (a @ a)) * U[0]
            if np.linalg.norm(b_new @ lattice) >= np.linalg.norm(b) * (1 - 1e-12):
                break
            U[1] = b_new
            if np.linalg.norm(U[1] @ lattice) < np.linalg.norm(a):
                U[[0, 1]] = U[[1, 0]]
        plane, c = U[:2] @ lattice, U[2] @ lattice
        near = np.round(np.linalg.lstsq(plane.T, c, rcond=None)[0]).astype(int)
        options = U[2] - (near + _AROUND[:, :2]) @ U[:2]
        length = np.linalg.norm(options @ lattice, axis=1)
        if length.min() >= np.linalg.norm(c) * (1 - 1e-12):
            return U
        U[2] = options[length.argmin()]


@dataclass
class Crystal:
    """A periodic structure. The Cartesian frame has x along a and b in the xy plane."""
    cell: tuple[float, float, float, float, float, float]
    sites: list[Site]
    operations: list[tuple[np.ndarray, np.ndarray]]
    cell_su: tuple[float, ...] = (0.0,) * 6
    tol: float = 0.05
    name: str = ""

    def __post_init__(self) -> None:
        known = _Operations()                               # a file may repeat operations
        self.operations = [(W, t) for W, t in self.operations if known.add(W, t)]
        self._short = _reduced(self.lattice)                # basis change to a compact cell
        for W in self.rotations():
            if not np.allclose(W @ W.T, np.eye(3), atol=1e-2):
                raise CIFError("a symmetry operation does not preserve the unit cell")
        self.sites = [self._snap(s) for s in self.sites]
        self._check_occupancies()

    def __repr__(self) -> str:
        a, b, c, alpha, beta, gamma = self.cell
        labels = ", ".join(s.label for s in self.sites[:8])
        more = f", and {len(self.sites) - 8} more" if len(self.sites) > 8 else ""
        return (f"Crystal {self.name or '(unnamed)'}: {len(self.operations)} symmetry operations\n"
                f"  a={a:g} b={b:g} c={c:g} angstrom, "
                f"alpha={alpha:g} beta={beta:g} gamma={gamma:g} deg\n"
                f"  {len(self.sites)} sites: {labels}{more}")

    @property
    def lattice(self) -> np.ndarray:
        """Rows are the lattice vectors a, b, c."""
        a, b, c, *angles = self.cell
        (ca, cb, cg), sg = np.cos(np.radians(angles)), np.sin(np.radians(angles[2]))
        cy = (ca - cb * cg) / sg
        rows = np.array([[a, 0, 0], [b * cg, b * sg, 0],
                         [c * cb, c * cy, c * sqrt(1 - cb**2 - cy**2)]])
        return np.where(np.abs(rows) < 1e-12, 0.0, rows)

    def cartesian(self, frac: np.ndarray) -> np.ndarray:
        """Fractional (or lattice-direction [u, v, w]) coordinates to Cartesian."""
        return np.asarray(frac, dtype=float) @ self.lattice

    def rotations(self, ops=None) -> list[np.ndarray]:
        """Cartesian 3x3 matrices of the rotational parts of the operations."""
        M = self.lattice.T
        return [M @ W @ np.linalg.inv(M) for W, _ in (self.operations if ops is None else ops)]

    def site(self, key: str | int) -> Site:
        """A site of the asymmetric unit by label or index."""
        if isinstance(key, int):
            return self.sites[key]
        for s in self.sites:
            if s.label == key:
                return s
        raise KeyError(f"no site {key!r}; labels are {[s.label for s in self.sites]}")

    def _nearest_image(self, d: np.ndarray) -> np.ndarray:
        """The shortest vector that differs from ``d`` by a lattice translation (fractional)."""
        rounded = np.round(d @ np.linalg.inv(self._short))
        images = d - (rounded + _AROUND) @ self._short
        return images[((images @ self.lattice) ** 2).sum(axis=1).argmin()]

    def _distance(self, f1: np.ndarray, f2: np.ndarray) -> float:
        return float(np.linalg.norm(self._nearest_image(f1 - f2) @ self.lattice))

    def _stabiliser(self, frac: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        return [(W, t) for W, t in self.operations if self._distance(W @ frac + t, frac) < self.tol]

    def _check_occupancies(self, tol: float = 0.01) -> None:
        """No position may hold less than nothing or more than one atom (``tol``: rounded numbers)."""
        for s in self.sites:
            if not -1e-9 <= s.occupancy <= 1 + tol:
                raise CIFError(f"site {s.label} has occupancy {s.occupancy:g}")
        if not self.sites:
            return
        W, t = (np.array(x) for x in zip(*self.operations))
        images = np.einsum("oij,sj->osi", W, [s.frac for s in self.sites]) + t[:, None]
        occupancy = np.array([s.occupancy for s in self.sites])
        for s in self.sites:
            d = (images - s.frac) @ np.linalg.inv(self._short)
            d = (d - np.round(d)) @ self._short @ self.lattice
            here = (np.linalg.norm(d, axis=2) < self.tol).any(axis=0)
            if occupancy[here].sum() > 1 + tol:
                names = ", ".join(a.label for a, h in zip(self.sites, here) if h)
                raise CIFError(f"sites {names} share a position with a total occupancy of "
                               f"{occupancy[here].sum():g}")

    def _snap(self, s: Site) -> Site:
        """Put a site that is within ``tol`` of a special position exactly on it."""
        images = [W @ s.frac + t for W, t in self._stabiliser(s.frac)]
        frac = s.frac + np.mean([self._nearest_image(p - s.frac) for p in images], axis=0)
        if self._distance(frac, s.frac) > 0.01:
            log.warning("site %s moved by %.3f angstrom onto a special position", s.label,
                        self._distance(frac, s.frac))
        return replace(s, frac=frac)

    def orbit(self, key: str | int) -> np.ndarray:
        """Distinct fractional positions of a site in the unit cell, duplicates removed."""
        s = self.site(key)
        out: list[np.ndarray] = []
        for W, t in self.operations:
            p = (W @ s.frac + t) % 1.0
            if all(self._distance(p, q) >= self.tol for q in out):
                out.append(p)
        if len(out) * len(self._stabiliser(s.frac)) != len(self.operations):
            raise CIFError(f"site {s.label}: positions closer than tol={self.tol} angstrom make "
                           "the multiplicity ambiguous; change tol")
        return np.array(out)

    def multiplicity(self, key: str | int) -> int:
        """Number of positions of a site in the unit cell."""
        return len(self.orbit(key))

    def site_rotations(self, key: str | int) -> list[np.ndarray]:
        """Cartesian matrices of the operations that leave the atom of a site, as listed in the
        file, in place: the site group. A property of an ion there, such as g g^T or a quadrupole
        tensor T, is unchanged by each: R T R^T = T."""
        return self.rotations(self._stabiliser(self.site(key).frac))

    def site_symmetry(self, key: str | int) -> str:
        """Schoenflies name of the site group, from the space-group operations."""
        return _classify(self.site_rotations(key))

    def neighbours(self, site: str | int, n: int | None = None, rmax: float | None = None,
                   elements: tuple[str, ...] | None = None,
                   anions: bool = False) -> list[Neighbour]:
        """The atoms on the ``n`` nearest positions, or all within ``rmax``, sorted by distance.

        Atoms of different sites sharing a position (mixed occupancy) are all returned and count
        once towards ``n``. ``elements`` restricts the species; ``anions=True`` keeps negative
        oxidation states.
        """
        if (n is None) == (rmax is None):
            raise ValueError("give exactly one of n and rmax")
        if (n is not None and n < 1) or (rmax is not None and not 0 < rmax < np.inf):
            raise ValueError("n must be at least 1 and rmax positive and finite")
        centre = self.site(site).frac
        atoms = [(s, p) for i, s in enumerate(self.sites)
                 if (elements is None or s.element in elements)
                 and (not anions or (s.oxidation or 0) < 0)
                 for p in self.orbit(i)]
        if not atoms:
            raise ValueError("no atoms of the requested kind")
        cell = self._short @ self.lattice
        inverse_norm = np.linalg.norm(np.linalg.inv(cell), axis=0)
        # differences to the site in the compact cell, moved to within half a cell
        offsets = (np.array([p for _, p in atoms]) - centre) @ np.linalg.inv(self._short)
        offsets -= np.round(offsets)
        radius = rmax if rmax is not None else 4.0
        while True:
            span = np.ceil(radius * inverse_norm).astype(int) + 1
            shifts = np.array(list(itertools.product(*[range(-m, m + 1) for m in span])))
            vectors = (offsets[:, None, :] + shifts[None]) @ cell
            dist = np.linalg.norm(vectors, axis=2)
            hits = np.argwhere((dist > self.tol) & (dist <= radius + 1e-9))
            out = [Neighbour(vectors[i, j], float(dist[i, j]), a.label, a.element, a.oxidation,
                             a.occupancy, a.disorder_group)
                   for i, j in hits for a in [atoms[i][0]]]
            out.sort(key=lambda a: (round(a.distance, 6), tuple(np.round(a.vector, 6))))
            if rmax is not None:
                return out
            positions_found = _by_position(out, self.tol)
            if len(positions_found) > n:
                break
            radius *= 1.6
        cut = positions_found[n][0].distance - positions_found[n - 1][0].distance
        if cut < 0.01:
            log.warning("n=%d cuts a shell of equidistant atoms at %.3f angstrom", n,
                        positions_found[n][0].distance)
        return [a for group in positions_found[:n] for a in group]

    def environment(self, site: str | int, n: int | None = None, rmax: float | None = None,
                    elements: tuple[str, ...] | None = None,
                    charges: dict[str, float] | None = None,
                    ion: str | None = None) -> Environment:
        """Ion and ligands around ``site``.

        Ligands are ``elements`` if given, otherwise the anions: the atoms to which the file gives
        a negative oxidation state. When it gives none, every atom is a ligand, cations too, and a
        warning says so; ``charges`` does not change which atoms are ligands.
        ``charges`` maps a site label or element to a charge in units of e; the
        default is the oxidation state. Charges are multiplied by the site occupancy, which is the
        virtual-crystal average; atoms sharing a position become one ligand with the summed
        charge. Split positions further apart than ``tol`` remain separate ligands.
        """
        anions = elements is None and any((s.oxidation or 0) < 0 for s in self.sites)
        near = self.neighbours(site, n, rmax, elements, anions)
        if elements is None and not anions:
            log.warning("the file gives no negative oxidation state, so every atom counts as a "
                        "ligand, cations too: check what n or rmax takes, or give elements= "
                        "in Python")
        return self._environment_of(site, near, charges, ion)

    def _environment_of(self, site: str | int, near: list[Neighbour],
                        charges: dict[str, float] | None, ion: str | None) -> Environment:
        """:meth:`environment` with exactly the atoms ``near`` (sorted by distance) as ligands."""
        ligands = _by_position(near, self.tol)
        charges = charges or {}
        if missing := list(dict.fromkeys(
                a.label for group in ligands for a in group
                if charges.get(a.label, charges.get(a.element, a.oxidation)) is None)):
            listed = ", ".join(missing)
            raise _charge_question(
                self, missing,
                f"no oxidation state for {listed}; give the charge in e (--charge NAME=VALUE "
                "on the command line, NAME a site or element; charges={...} in Python)")
        values = []
        for group in ligands:
            total = 0.0
            for a in group:
                q = charges.get(a.label, charges.get(a.element, a.oxidation))
                if a.occupancy < 1 - 1e-6:
                    log.warning("ligand %s has occupancy %.3f; its charge is scaled by it",
                                a.label, a.occupancy)
                total += q * a.occupancy
            values.append(total)
        centre = self.site(site)
        if ion is None and centre.oxidation and centre.oxidation > 0:
            ion = f"{centre.element}{int(round(centre.oxidation))}+"
        major = [max(group, key=lambda a: a.occupancy) for group in ligands]
        return Environment(np.array([a.vector for a in major]), np.array(values), ion=ion,
                           elements=[a.element for a in major],
                           labels=["/".join(a.label for a in group) for group in ligands])


def _oxidation_from_symbol(symbol: str) -> float | None:
    m = re.fullmatch(r"[A-Za-z]+?(?:(\d*)([+-])|([+-])(\d+))", symbol)
    if not m:
        return None
    n1, s1, s2, n2 = m.groups()
    return float(n1 or 1) * (1 if s1 == "+" else -1) if s1 else float(n2) * (1 if s2 == "+" else -1)


def _element(symbol: str) -> str:
    letters = re.match(r"[A-Za-z]*", symbol)[0]
    for name in (letters[:2].capitalize(), letters[:1].upper()):
        if name in _ELEMENTS:
            return name
    if letters == "X":                                      # unknown species, see Environment.to_cif
        return "X"
    raise CIFError(f"no element in atom symbol {symbol!r}")


def _unique(labels: list[str]) -> list[str]:
    """Labels that occur more than once (or symbols used as labels) get the suffix _1, _2, ..."""
    count, out = Counter(labels), []
    seen: Counter = Counter()
    for label in labels:
        seen[label] += 1
        out.append(f"{label}_{seen[label]}" if count[label] > 1 else label)
    if len(set(out)) < len(out):
        raise CIFError("the atom site labels are not unique")
    return out


def read_cif(path: str | Path, block: str | None = None, tol: float = 0.05) -> Crystal:
    """Read cell, symmetry operations and atom sites from a CIF file.

    ``block`` selects a data block (default: the first with atomic coordinates). ``tol`` in
    angstrom decides when two positions are the same atom. Repeated labels, or repeated symbols in a
    file without labels, are numbered: O2-_1, O2-_2.
    """
    blocks = _blocks(Path(path).read_text(encoding="utf-8", errors="replace"))
    with_atoms = [k for k, v in blocks.items() if "_atom_site_fract_x" in v]
    if block is None:
        if not with_atoms:
            raise CIFError("no data block with _atom_site_fract_x/y/z")
        block = with_atoms[0]
        if len(with_atoms) > 1:
            log.warning("several structures in the file; reading data_%s", block)
    data = blocks[block]

    cell, cell_su = [], []
    for tag in ("length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma"):
        value, su = _number(data.get("_cell_" + tag, ["?"])[0])
        if value is None:
            if tag.startswith("length"):
                raise CIFError(f"_cell_{tag} is missing")
            value = 90.0
        cell.append(value)
        cell_su.append(su)

    strings = next((data[t] for t in ("_space_group_symop_operation_xyz",
                                      "_symmetry_equiv_pos_as_xyz") if t in data), None)
    if strings is None:
        # number, Hermann-Mauguin names (short, full, ...) and Hall name, in the old and new spelling
        declared = [v[0] for tag, v in data.items() if v[0] not in ("?", ".") and tag.startswith((
            "_space_group_it_number", "_symmetry_int_tables_number", "_space_group_name_",
            "_symmetry_space_group_name_"))]
        for group in declared:
            if "".join(group.split()).upper() not in ("1", "P1"):
                raise CIFError(f"space group {group!r} is declared but there is no symmetry operation "
                               "loop (_space_group_symop_operation_xyz); add it to the file")
        if not declared:
            log.warning("no symmetry information: assuming P1")
        strings = ["x,y,z"]
    ops = [parse_symop(s) for s in strings]
    _check_group(ops)

    oxidation = {}
    for symbol, value in zip(data.get("_atom_type_symbol", []),
                             data.get("_atom_type_oxidation_number", [])):
        number = _number(value)[0]
        if number is not None:
            oxidation[symbol] = number

    for tag in ("_atom_site_fract_y", "_atom_site_fract_z"):
        if tag not in data:
            raise CIFError(f"{tag} is missing")
    count = len(data["_atom_site_fract_x"])

    def column(tag, default="."):
        return data.get(tag, [default] * count)

    symbols = column("_atom_site_type_symbol", None)
    labels = data.get("_atom_site_label", symbols)
    if labels[0] is None:
        raise CIFError("atom sites need _atom_site_label or _atom_site_type_symbol")
    labels = _unique(labels)
    sites = []
    for i in range(count):
        if column("_atom_site_calc_flag")[i].lower() == "dum":
            continue
        numbers = [_number(data[f"_atom_site_fract_{x}"][i]) for x in "xyz"]
        if any(v is None for v, _ in numbers):
            raise CIFError(f"site {labels[i]} has no coordinates")
        symbol = symbols[i] or data["_atom_site_label"][i]
        occupancy = _number(column("_atom_site_occupancy")[i])[0]
        group = column("_atom_site_disorder_group")[i]
        sites.append(Site(
            label=labels[i], element=_element(symbol),
            frac=np.array([v for v, _ in numbers]), su=np.array([u for _, u in numbers]),
            occupancy=1.0 if occupancy is None else occupancy,
            oxidation=oxidation.get(symbol, _oxidation_from_symbol(symbol)),
            disorder_group=None if group in (".", "?") else group))
    return Crystal(tuple(cell), sites, ops, tuple(cell_su), tol=tol, name=block)
