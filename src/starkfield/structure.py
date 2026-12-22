"""CIF structures, local environments and point-charge / superposition-model crystal fields.

Lengths are in angstrom, energies in cm^-1. Parameters follow

    H_CF = sum_kq B^k_q C^k_q,    B^k_{-q} = (-1)^q conj(B^k_q),

and are returned as ``{"B20": ..., "B44": Re B^4_4, "B44i": Im B^4_4}`` with q >= 0.

>>> env = read_cif("yb2ti2o7.cif").environment("Yb1", n=8)          # doctest: +SKIP
>>> params = point_charge_field(env.choose_axes("symmetry"))        # doctest: +SKIP
"""
from __future__ import annotations

import itertools
import logging
import re
from dataclasses import dataclass, field, replace
from math import factorial, pi, sqrt
from pathlib import Path

import numpy as np
from scipy import constants
from scipy.optimize import linear_sum_assignment, minimize
from scipy.spatial.transform import Rotation

from .radial import radial_integrals, shell_of, shielding_factors

log = logging.getLogger(__name__)

# e^2 / (4 pi eps0 h c) in cm^-1 angstrom
COULOMB = constants.e**2 / (4 * pi * constants.epsilon_0 * constants.h * constants.c) * 1e8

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
    parts = text.replace(" ", "").lower().split(",")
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


def _check_group(ops: list[tuple[np.ndarray, np.ndarray]]) -> None:
    def key(W, t):
        return W.astype(int).tobytes() + (np.round(t * 24).astype(int) % 24).tobytes()

    known = {key(W, t) for W, t in ops}
    for (W1, t1), (W2, t2) in itertools.product(ops, ops):
        if key(W1 @ W2, W1 @ t2 + t1) not in known:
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
        for W in self.rotations():
            if not np.allclose(W @ W.T, np.eye(3), atol=1e-2):
                raise CIFError("a symmetry operation does not preserve the unit cell")
        self.sites = [self._snap(s) for s in self.sites]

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

    def _distance(self, f1: np.ndarray, f2: np.ndarray) -> float:
        d = f1 - f2
        return float(np.linalg.norm((d - np.round(d)) @ self.lattice))

    def _stabiliser(self, frac: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        return [(W, t) for W, t in self.operations if self._distance(W @ frac + t, frac) < self.tol]

    def _snap(self, s: Site) -> Site:
        """Put a site that is within ``tol`` of a special position exactly on it."""
        images = [W @ s.frac + t for W, t in self._stabiliser(s.frac)]
        frac = np.mean([p - np.round(p - s.frac) for p in images], axis=0)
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

    def site_symmetry(self, key: str | int) -> str:
        """Schoenflies name of the site group, from the space-group operations."""
        ops = self._stabiliser(self.site(key).frac)
        return _classify(_unique_matrices(self.rotations(ops)))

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
        centre = self.site(site).frac
        atoms = [(s, p) for s in self.sites
                 if (elements is None or s.element in elements)
                 and (not anions or (s.oxidation or 0) < 0)
                 for p in self.orbit(s.label)]
        if not atoms:
            raise ValueError("no atoms of the requested kind")
        inverse_norm = np.linalg.norm(np.linalg.inv(self.lattice), axis=0)
        positions = np.array([p for _, p in atoms])
        radius = rmax if rmax is not None else 4.0
        while True:
            span = np.ceil(radius * inverse_norm).astype(int) + 1
            shifts = np.array(list(itertools.product(*[range(-m, m + 1) for m in span])))
            vectors = (positions[:, None, :] - centre + shifts[None]) @ self.lattice
            dist = np.linalg.norm(vectors, axis=2)
            hits = np.argwhere((dist > self.tol) & (dist <= radius + 1e-9))
            out = [Neighbour(vectors[i, j], float(dist[i, j]), a.label, a.element, a.oxidation,
                             a.occupancy, a.disorder_group)
                   for i, j in hits for a in [atoms[i][0]]]
            out.sort(key=lambda a: (round(a.distance, 6), tuple(np.round(a.vector, 6))))
            positions_found = _by_position(out, self.tol)
            if rmax is not None or len(positions_found) > n:
                break
            radius *= 1.6
        if n is None:
            return out
        cut = positions_found[n][0].distance - positions_found[n - 1][0].distance
        if cut < 0.01:
            log.warning("n=%d cuts a shell of equidistant atoms at %.3f angstrom", n,
                        positions_found[n][0].distance)
        return [a for group in positions_found[:n] for a in group]

    def environment(self, site: str | int, n: int | None = None, rmax: float | None = None,
                    elements: tuple[str, ...] | None = None,
                    charges: dict[str, float] | None = None,
                    ion: str | None = None) -> "Environment":
        """Ion and ligands around ``site``.

        Ligands are ``elements`` if given, otherwise the anions (all atoms when the file has no
        oxidation states). ``charges`` maps a site label or element to a charge in units of e; the
        default is the oxidation state. Charges are multiplied by the site occupancy, which is the
        virtual-crystal average; atoms sharing a position become one ligand with the summed
        charge. Split positions further apart than ``tol`` remain separate ligands.
        """
        anions = elements is None and any((s.oxidation or 0) < 0 for s in self.sites)
        near = self.neighbours(site, n, rmax, elements, anions)
        ligands = _by_position(near, self.tol)
        values = []
        for group in ligands:
            total = 0.0
            for a in group:
                q = (charges or {}).get(a.label, (charges or {}).get(a.element, a.oxidation))
                if q is None:
                    raise ValueError(f"no oxidation state for {a.label}; pass charges={{...}}")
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
    raise CIFError(f"no element in atom symbol {symbol!r}")


def read_cif(path: str | Path, block: str | None = None, tol: float = 0.05) -> Crystal:
    """Read cell, symmetry operations and atom sites from a CIF file.

    ``block`` selects a data block (default: the first with atomic coordinates). ``tol`` in
    angstrom decides when two positions are the same atom.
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
        group = next((data[t][0] for t in ("_space_group_it_number", "_symmetry_int_tables_number",
                                           "_space_group_name_h-m_alt",
                                           "_symmetry_space_group_name_h-m") if t in data), None)
        if group is not None and group.replace(" ", "").upper() not in ("1", "P1", "?", "."):
            raise CIFError(f"space group {group!r} is declared but there is no symmetry operation "
                           "loop (_space_group_symop_operation_xyz); add it to the file")
        if group is None:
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
    sites = []
    for i in range(count):
        if column("_atom_site_calc_flag")[i].lower() == "dum":
            continue
        numbers = [_number(data[f"_atom_site_fract_{x}"][i]) for x in "xyz"]
        if any(v is None for v, _ in numbers):
            raise CIFError(f"site {labels[i]} has no coordinates")
        symbol = symbols[i] or labels[i]
        occupancy = _number(column("_atom_site_occupancy")[i])[0]
        group = column("_atom_site_disorder_group")[i]
        sites.append(Site(
            label=labels[i], element=_element(symbol),
            frac=np.array([v for v, _ in numbers]), su=np.array([u for _, u in numbers]),
            occupancy=1.0 if occupancy is None else occupancy,
            oxidation=oxidation.get(symbol, _oxidation_from_symbol(symbol)),
            disorder_group=None if group in (".", "?") else group))
    return Crystal(tuple(cell), sites, ops, tuple(cell_su), tol=tol, name=block)


# ------------------------------------------------------------------------- point-group search

def _unique_matrices(matrices: list[np.ndarray]) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for R in matrices:
        if all(np.abs(R - S).max() > 0.05 for S in out):
            out.append(R)
    return out


def _nearest_orthogonal(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """R in O(3) minimising sum |R source_i - target_i|^2."""
    U, _, Vt = np.linalg.svd(target.T @ source)
    return U @ Vt


def _permutation(moved: np.ndarray, points: np.ndarray, types: np.ndarray,
                 tol: float) -> tuple[np.ndarray | None, float]:
    """Partner of every moved point among points of the same type, or None if not within tol."""
    dist = np.linalg.norm(moved[:, None] - points[None], axis=2)
    dist[types[:, None] != types[None, :]] = np.inf
    partner = dist.argmin(axis=1)
    worst = float(dist[np.arange(len(moved)), partner].max())
    if worst > tol or len(set(partner)) != len(points):
        return None, worst
    return partner, worst


def _symmetry_operations(v: np.ndarray, types: np.ndarray, tol: float) -> list[np.ndarray]:
    """Orthogonal matrices permuting non-collinear points; the largest closed set found."""
    lengths = np.linalg.norm(v, axis=1)
    alike = (types[:, None] == types[None, :]) & (np.abs(lengths[:, None] - lengths[None]) < tol)
    rarity = alike.sum(axis=1)
    i = min(range(len(v)), key=lambda a: (rarity[a], -lengths[a]))
    sines = np.linalg.norm(np.cross(v[i], v), axis=1) / (lengths[i] * lengths)
    j = min((a for a in range(len(v)) if sines[a] > min(0.3, 0.9 * sines.max())),
            key=lambda a: (rarity[a], -sines[a]))
    normal = np.cross(v[i], v[j])
    normal /= np.linalg.norm(normal)
    found: list[tuple[float, np.ndarray]] = [(0.0, np.eye(3))]
    for a, b in itertools.product(np.flatnonzero(alike[i]), np.flatnonzero(alike[j])):
        image = np.cross(v[a], v[b])
        if np.linalg.norm(image) < 1e-6 or abs(v[a] @ v[b] - v[i] @ v[j]) > 4 * tol * lengths.max():
            continue
        image /= np.linalg.norm(image)
        for sign in (1, -1):                           # proper and improper completions
            R = _nearest_orthogonal(np.array([v[i], v[j], normal]),
                                    np.array([v[a], v[b], sign * image]))
            partner, _ = _permutation(v @ R.T, v, types, 3 * tol)
            if partner is None:
                continue
            R = _nearest_orthogonal(np.vstack([v, normal]), np.vstack([v[partner], R @ normal]))
            partner, worst = _permutation(v @ R.T, v, types, tol)
            if partner is not None and all(np.abs(R - S).max() > 0.05 for _, S in found):
                found.append((worst, R))
    found.sort(key=lambda item: item[0])
    candidates = [R for _, R in found]

    def lookup(M):
        return next((k for k, R in enumerate(candidates) if np.abs(M - R).max() < 0.15), None)

    group = [0]
    for k in range(1, len(candidates)):
        if k in group:
            continue
        trial, frontier = list(group) + [k], [k]
        while frontier:                    # None: a product is missing, reject
            new = []
            for a, b in itertools.product(frontier, trial):
                for M in (candidates[a] @ candidates[b], candidates[b] @ candidates[a]):
                    c = lookup(M)
                    if c is None:
                        new = None
                        break
                    if c not in trial:
                        trial.append(c)
                        new.append(c)
                if new is None:
                    break
            frontier = new
        if frontier is not None:
            group = trial
    return [candidates[k] for k in group]


def _axis(R: np.ndarray) -> np.ndarray:
    """Unit axis of a rotation, rotoreflection or (normal of a) mirror."""
    proper = R * np.sign(np.linalg.det(R))
    _, vectors = np.linalg.eigh((proper + proper.T) / 2)
    return vectors[:, -1]


def _order(R: np.ndarray) -> int:
    power = R
    for n in range(1, 121):
        if np.abs(power - np.eye(3)).max() < 0.1:
            return n
        power = power @ R
    raise ValueError("operation of unbounded order")


def _elements_of(ops: list[np.ndarray]) -> tuple[list, list[np.ndarray]]:
    """([(axis, proper order, rotoreflection order)], mirror normals)."""
    axes: list[list] = []
    mirrors = []
    for R in ops:
        det, trace = np.linalg.det(R), np.trace(R)
        if abs(trace - 3 * det) < 0.1:                 # identity, inversion
            continue
        if det < 0 and abs(trace - 1) < 0.1:
            mirrors.append(_axis(R))
            continue
        axis = _axis(R)
        for entry in axes:
            if abs(entry[0] @ axis) > 0.99:
                break
        else:
            entry = [axis, 1, 1]
            axes.append(entry)
        slot = 1 if det > 0 else 2
        entry[slot] = max(entry[slot], _order(R))
    return axes, mirrors


def _classify(ops: list[np.ndarray]) -> str:
    """Schoenflies symbol of a finite group of orthogonal matrices."""
    size = len(ops)
    proper = sum(np.linalg.det(R) > 0 for R in ops)
    inversion = any(np.abs(R + np.eye(3)).max() < 0.1 for R in ops)
    axes, mirrors = _elements_of(ops)
    if sum(a[1] >= 3 for a in axes) > 1:
        if proper == 12:
            return "Th" if inversion else ("Td" if size == 24 else "T")
        if proper == 24:
            return "Oh" if inversion else "O"
        return "Ih" if inversion else "I"
    n = max([a[1] for a in axes], default=1)
    if n == 1:
        return "C1" if size == 1 else ("Ci" if inversion else "Cs")
    dihedral = proper == 2 * n
    principal = max(axes, key=lambda a: (a[1], a[2]))[0]
    horizontal = any(abs(m @ principal) > 0.99 for m in mirrors)
    if size == proper:
        return f"{'D' if dihedral else 'C'}{n}"
    if dihedral:
        return f"D{n}{'h' if horizontal else 'd'}"
    if horizontal:
        return f"C{n}h"
    return f"C{n}v" if mirrors else f"S{2 * n}"


# ------------------------------------------------------------------------------ environments

# continuous shape measure references (Pinsky & Avnir, Inorg. Chem. 37, 5575 (1998))
def _ring(n: int, radius: float, z: float, phase: float = 0.0) -> list[list[float]]:
    return [[radius * np.cos(2 * pi * k / n + phase), radius * np.sin(2 * pi * k / n + phase), z]
            for k in range(n)]


def reference_shape(name: str) -> np.ndarray:
    """Vertices of an ideal polyhedron (equal edges where the solid allows it)."""
    octahedron = np.vstack([np.eye(3), -np.eye(3)])
    cube = np.array(list(itertools.product([-1.0, 1.0], repeat=3)))
    shapes = {
        "tetrahedron": lambda: cube[[0, 3, 5, 6]],
        "square": lambda: np.array(_ring(4, 1, 0)),
        "octahedron": lambda: octahedron,
        "trigonal_prism": lambda: np.array(
            _ring(3, 1 / sqrt(3), 0.5) + _ring(3, 1 / sqrt(3), -0.5)),
        "pentagonal_bipyramid": lambda: np.array(_ring(5, 1, 0) + [[0, 0, 1], [0, 0, -1]]),
        "cube": lambda: cube,
        "square_antiprism": lambda: np.array(
            _ring(4, 1 / sqrt(2), 2**-1.25) + _ring(4, 1 / sqrt(2), -2**-1.25, pi / 4)),
    }
    if name not in shapes:
        raise KeyError(f"unknown shape {name!r}; known: {sorted(shapes)}")
    return shapes[name]()


def continuous_shape_measure(points: np.ndarray, reference: str | np.ndarray,
                             include_center: bool = True, starts: int = 60) -> float:
    """S = 100 min sum |q_i - p_i|^2 / sum |q_i - <q>|^2 over size, rotation, translation and
    labelling of the ideal shape p (0 = the ideal shape). Pinsky & Avnir (1998).

    ``include_center`` counts the central ion (at the origin of ``points``) as an extra vertex, as
    the SHAPE program does. The labelling is found by multistart assignment/rotation alternation,
    which is not a proof of the global minimum.
    """
    q = np.asarray(points, dtype=float)
    p = reference_shape(reference) if isinstance(reference, str) else np.asarray(reference, float)
    if len(p) != len(q):
        raise ValueError(f"the reference has {len(p)} vertices, the environment {len(q)}")
    n = len(q)
    if include_center:
        q, p = np.vstack([q, np.zeros(3)]), np.vstack([p, p.mean(axis=0)])
    q, p = q - q.mean(axis=0), p - p.mean(axis=0)
    best = 0.0
    for R in Rotation.random(starts, random_state=0).as_matrix():
        order = None
        for _ in range(50):
            overlap = q[:n] @ R @ p[:n].T
            new = linear_sum_assignment(overlap, maximize=True)[1]
            if order is not None and np.array_equal(new, order):
                break
            order = new
            matched = np.vstack([p[order], p[n:]])
            U, _, Vt = np.linalg.svd(q.T @ matched)
            U[:, -1] *= np.sign(np.linalg.det(U @ Vt))     # proper rotation only
            R = U @ Vt
        best = max(best, float(np.trace(R.T @ q.T @ matched)))
    return max(0.0, 100.0 * (1 - best**2 / ((q**2).sum() * (p**2).sum())))


def _unit(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v)
    if norm < 1e-8:
        raise ValueError("an axis has zero length (is y parallel to z?)")
    return v / norm


def _oriented(v: np.ndarray) -> np.ndarray:
    """Fix the sign of an axis: positive along the input z, else y, else x."""
    for c in (2, 1, 0):
        if abs(v[c]) > 1e-3:
            return v * np.sign(v[c])
    return v


@dataclass
class Environment:
    """An ion at the origin with point ligands.

    ``vectors`` (N, 3) in angstrom, ``charges`` (N,) in units of e. The rows of ``axes`` are the
    current x, y, z expressed in the frame in which the environment was built.
    """
    vectors: np.ndarray
    charges: np.ndarray
    ion: str | None = None
    elements: list[str] | None = None
    labels: list[str] | None = None
    axes: np.ndarray = field(default_factory=lambda: np.eye(3))

    def __post_init__(self) -> None:
        self.vectors = np.atleast_2d(np.asarray(self.vectors, dtype=float))
        self.charges = np.broadcast_to(np.asarray(self.charges, dtype=float),
                                       len(self.vectors)).copy()
        if np.any(np.linalg.norm(self.vectors, axis=1) < 1e-6):
            raise ValueError("a ligand sits on the ion")
        self.elements = self.elements or ["X"] * len(self.vectors)
        self.labels = self.labels or list(self.elements)

    @property
    def distances(self) -> np.ndarray:
        """Ion-ligand distances in angstrom."""
        return np.linalg.norm(self.vectors, axis=1)

    def rotated(self, R: np.ndarray) -> "Environment":
        """Active rotation (or reflection): every ligand vector v becomes R v."""
        R = np.asarray(R, dtype=float)
        if not np.allclose(R @ R.T, np.eye(3), atol=1e-6):
            raise ValueError("R must be orthogonal")
        return replace(self, vectors=self.vectors @ R.T, axes=R @ self.axes)

    def _types(self) -> np.ndarray:
        keys = [(e, round(float(q), 6)) for e, q in zip(self.elements, self.charges)]
        return np.array([keys.index(k) for k in keys])

    def find_symmetry(self, tol: float = 0.05) -> tuple[list[np.ndarray], str]:
        """(operations as O(3) matrices, Schoenflies name) of the ligand set.

        ``tol`` is the largest allowed ligand displacement in angstrom. Ligands are equivalent only
        when element and charge agree. For collinear ligands only the identity (and inversion) is
        returned, with the name Cinfv or Dinfh.
        """
        v, types = self.vectors, self._types()
        if np.linalg.matrix_rank(v, tol=tol) < 2:
            inversion = _permutation(-v, v, types, tol)[0] is not None
            return ([np.eye(3), -np.eye(3)], "Dinfh") if inversion else ([np.eye(3)], "Cinfv")
        ops = _symmetry_operations(v, types, tol)
        return ops, _classify(ops)

    def equivalent_groups(self, tol: float = 0.05) -> np.ndarray:
        """Group number of each ligand: ligands related by a symmetry operation share one."""
        ops, _ = self.find_symmetry(tol)
        types = self._types()
        perms = [_permutation(self.vectors @ R.T, self.vectors, types, 3 * tol)[0] for R in ops]
        first = [min(p[i] for p in perms if p is not None) for i in range(len(types))]
        order = list(dict.fromkeys(first))
        return np.array([order.index(f) for f in first])

    def continuous_shape_measure(self, reference: str | np.ndarray,
                                 include_center: bool = True) -> float:
        """See :func:`continuous_shape_measure`."""
        return continuous_shape_measure(self.vectors, reference, include_center)

    def choose_axes(self, method: str = "symmetry", z: np.ndarray | None = None,
                    y: np.ndarray | None = None, tol: float = 0.05,
                    threshold: float = 2.0) -> "Environment":
        """Rotate into local quantisation axes.

        ``z`` and ``y`` are directions in the current Cartesian frame (use ``Crystal.cartesian``
        for lattice directions) and override ``method``:

        - "symmetry": z is the principal (rotation or rotoreflection) axis, or the mirror normal
          for Cs; y is the normal of a mirror containing z, else a two-fold axis. Cubic groups use
          their cube axes. With no symmetry element the inertia method is used.
        - "inertia": z is the outlying principal axis of the ligand moment of inertia.
        - "shape": z is the best approximate 4-, 3-, 5- or 2-fold axis (in this order) whose
          symmetry measure 100 sum |R v - v'|^2 / (2 sum |v|^2) is below ``threshold``.
        """
        if method not in ("symmetry", "inertia", "shape"):
            raise ValueError("method must be 'symmetry', 'inertia' or 'shape'")
        if z is not None:
            zz = _unit(np.asarray(z, dtype=float))
            if y is None:
                yy = self._y_from_symmetry(zz, *self.find_symmetry(tol))
            else:
                yy = _unit(np.asarray(y, dtype=float) - (np.asarray(y, dtype=float) @ zz) * zz)
        else:
            if y is not None:
                raise ValueError("y can only be given together with z")
            zz = yy = None
            if method == "symmetry":
                ops, name = self.find_symmetry(tol)
                zz = self._z_from_symmetry(ops, name)
                if zz is not None:
                    yy = self._y_from_symmetry(zz, ops, name)
                else:
                    log.info("point group %s fixes no axis: using the moment of inertia", name)
            elif method == "shape":
                zz = self._z_from_shape(threshold)
                if zz is not None:
                    yy = self._y_from_mirror_scan(zz)
                else:
                    log.info("no approximate rotation axis: using the moment of inertia")
            if zz is None:
                zz, yy = self._inertia_axes()
        return self.rotated(np.array([np.cross(yy, zz), yy, zz]))

    def _inertia_axes(self) -> tuple[np.ndarray, np.ndarray]:
        v = self.vectors
        inertia = (v**2).sum() * np.eye(3) - v.T @ v
        values, vectors = np.linalg.eigh(inertia)
        spread = np.abs(values[:, None] - values[None]).sum(axis=1)
        if spread.max() < 1e-6 * values.max():
            log.warning("isotropic moment of inertia: the axes are arbitrary")
        iz = int(spread.argmax())
        iy = min((i for i in range(3) if i != iz), key=lambda i: spread[i])
        return _oriented(vectors[:, iz]), _oriented(vectors[:, iy])

    def _z_from_symmetry(self, ops: list[np.ndarray], name: str) -> np.ndarray | None:
        axes, mirrors = _elements_of(ops)
        axes = [(a, max(p, s)) for a, p, s in axes]
        if name[0] in "TO":                              # cube axes: 4-fold, S4 or 2-fold
            axes = [(a, n) for a, n in axes if n in (2, 4)]
        if not axes:
            return _oriented(mirrors[0]) if mirrors else None
        top = max(n for _, n in axes)
        best = [_oriented(a) for a, n in axes if n == top]
        if len(best) > 1:
            # cubic and icosahedral axes are equivalent; otherwise (D2) the outlying one
            outlier = np.zeros(3) if name[0] in "TOI" else self._inertia_axes()[0]
            best.sort(key=lambda a: (-round(abs(a @ outlier), 3), *(-np.round(a[::-1], 3))))
        return best[0]

    def _y_from_symmetry(self, z: np.ndarray, ops: list[np.ndarray], name: str) -> np.ndarray:
        axes, mirrors = _elements_of(ops)
        twofold = [a for a, p, _ in axes if p % 2 == 0 and abs(a @ z) < 0.05]
        normals = [m for m in mirrors if abs(m @ z) < 0.05]
        if name[0] in "TO":                               # the other cube axes
            cube = [(max(p, s), a) for a, p, s in axes if abs(a @ z) < 0.05 and max(p, s) in (2, 4)]
            candidates = [a for n, a in cube if n == max(m for m, _ in cube)]
        else:
            candidates = normals or twofold
        if candidates:
            y = max((_oriented(c) for c in candidates), key=lambda c: tuple(np.round(c[::-1], 3)))
        else:
            y = self._y_from_ligand(z)
        return self._fix_x_sign(z, _unit(y - (y @ z) * z))

    def _y_from_ligand(self, z: np.ndarray) -> np.ndarray:
        """y such that the nearest ligand off the z axis lies in the xz plane."""
        across = self.vectors - np.outer(self.vectors @ z, z)
        off = np.flatnonzero(np.linalg.norm(across, axis=1) > 0.1)
        if not len(off):
            return _unit(np.cross(z, np.eye(3)[np.argmin(np.abs(z))]))
        i = min(off, key=lambda a: (round(float(self.distances[a]), 3), -self.vectors[a] @ z))
        return _unit(np.cross(z, across[i]))

    def _fix_x_sign(self, z: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Choose y (hence x = y cross z) so that the highest off-axis ligand nearest the xz plane
        has x > 0. This fixes the sign of the odd-q parameters."""
        x = np.cross(y, z)
        height, along = self.vectors @ z, self.vectors @ x
        off = np.flatnonzero(np.hypot(along, self.vectors @ y) > 0.1)
        if not len(off):
            return y
        i = max(off, key=lambda a: (round(float(height[a]), 2), round(abs(float(along[a])), 2),
                                    round(float(along[a]), 2)))
        return -y if along[i] < -0.01 else y

    def _operation_measure(self, R: np.ndarray) -> float:
        v, types = self.vectors, self._types()
        cost = (((v @ R.T)[:, None] - v[None]) ** 2).sum(axis=2)
        cost[types[:, None] != types[None, :]] = 1e9
        return 50.0 * cost[linear_sum_assignment(cost)].sum() / (v**2).sum()

    def _z_from_shape(self, threshold: float) -> np.ndarray | None:
        def direction(angles):
            theta, phi = angles
            return np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi),
                             np.cos(theta)])

        k = np.arange(150) + 0.5                         # Fibonacci points on a hemisphere
        grid = np.stack([np.arccos(1 - k / 150), k * pi * (3 - sqrt(5))], axis=1)
        for n in (4, 3, 5, 2):
            def measure(angles):
                R = Rotation.from_rotvec(2 * pi / n * direction(angles)).as_matrix()
                return self._operation_measure(R)

            starts = sorted(grid, key=measure)[:6]
            fits = [minimize(measure, s, method="Nelder-Mead",
                             options={"xatol": 1e-7, "fatol": 1e-10}) for s in starts]
            best = min(fits, key=lambda f: f.fun)
            if best.fun < threshold:
                return _oriented(direction(best.x))
        return None

    def _y_from_mirror_scan(self, z: np.ndarray) -> np.ndarray:
        """Normal of the best approximate mirror containing z."""
        e1 = self._y_from_ligand(z)
        e2 = np.cross(z, e1)

        def normal(angle):
            return np.cos(angle[0]) * e1 + np.sin(angle[0]) * e2

        def measure(angle):
            m = normal(angle)
            return self._operation_measure(np.eye(3) - 2 * np.outer(m, m))

        start = min(np.linspace(0, pi, 90, endpoint=False), key=lambda a: round(measure([a]), 8))
        best = minimize(measure, [start], method="Nelder-Mead", options={"xatol": 1e-8})
        return self._fix_x_sign(z, _oriented(normal(best.x)))

    # -- export -------------------------------------------------------------------------------

    def to_xyz(self, path: str | Path | None = None) -> str:
        """XYZ text (ion first, ligand charge as a fifth column); written if ``path`` is given."""
        centre = re.match(r"[A-Za-z]+", self.ion or "X")[0]
        lines = [str(len(self.vectors) + 1), f"ion {self.ion or '?'} and ligands (angstrom, e)",
                 f"{centre} 0.00000000 0.00000000 0.00000000"]
        lines += [f"{e} {v[0]:.8f} {v[1]:.8f} {v[2]:.8f} {q:g}"
                  for e, v, q in zip(self.elements, self.vectors, self.charges)]
        text = "\n".join(lines) + "\n"
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    def to_cif(self, path: str | Path | None = None) -> str:
        """P1 CIF of the cluster in a cubic box much larger than it, ion at the centre."""
        box = 2 * float(self.distances.max()) + 10.0
        centre = re.match(r"[A-Za-z]+", self.ion or "X")[0]
        kinds: dict[tuple[str, float], str] = {}
        for e, q in zip(self.elements, self.charges):
            seen = sum(k[0] == e for k in kinds)
            kinds.setdefault((e, float(q)), e if not seen else f"{e}_{seen + 1}")
        lines = ["data_environment", *[f"_cell_length_{x} {box:.6f}" for x in "abc"],
                 *[f"_cell_angle_{x} 90" for x in ("alpha", "beta", "gamma")],
                 "loop_", "_space_group_symop_operation_xyz", "'x, y, z'",
                 "loop_", "_atom_type_symbol", "_atom_type_oxidation_number"]
        lines += [f"{symbol} {q:.8g}" for (_, q), symbol in kinds.items()]
        ion_charge = _oxidation_from_symbol(self.ion or "")
        lines += [f"{centre}_ion {ion_charge or 0:g}", "loop_", "_atom_site_label",
                  "_atom_site_type_symbol", "_atom_site_fract_x", "_atom_site_fract_y",
                  "_atom_site_fract_z", "M0 " + f"{centre}_ion 0.5 0.5 0.5"]
        for i, (e, q, v) in enumerate(zip(self.elements, self.charges, self.vectors), 1):
            f = 0.5 + v / box
            lines.append(f"L{i} {kinds[e, float(q)]} {f[0]:.10f} {f[1]:.10f} {f[2]:.10f}")
        text = "\n".join(lines) + "\n"
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    def plot(self, ax=None):
        """3D sketch of the ion, ligands and axes; returns the matplotlib axes."""
        import matplotlib.pyplot as plt

        if ax is None:
            ax = plt.figure().add_subplot(projection="3d")
        ax.scatter(0, 0, 0, s=120, label=self.ion or "ion")
        for element in dict.fromkeys(self.elements):
            pts = self.vectors[[e == element for e in self.elements]]
            ax.scatter(*pts.T, s=60, label=element)
        for v in self.vectors:
            ax.plot(*np.array([[0, 0, 0], v]).T, color="gray", lw=0.8)
        reach = 1.2 * self.distances.max()
        for i, name in enumerate("xyz"):
            end = reach * np.eye(3)[i]
            ax.plot(*np.array([[0, 0, 0], end]).T, color="black", lw=0.5, ls=":")
            ax.text(*end, name)
        ax.set(xlim=(-reach, reach), ylim=(-reach, reach), zlim=(-reach, reach))
        ax.set_box_aspect((1, 1, 1))
        ax.legend()
        return ax


# ------------------------------------------------------------------------------ crystal field

def _spherical_tensors(kmax: int, vectors: np.ndarray) -> dict[tuple[int, int], np.ndarray]:
    """C^k_q(theta, phi) = sqrt(4 pi/(2k+1)) Y_kq (Condon-Shortley) for 0 <= q <= k."""
    n = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    cos, sin = n[:, 2], np.hypot(n[:, 0], n[:, 1])
    phase = np.exp(1j * np.arctan2(n[:, 1], n[:, 0]))
    out = {}
    for q in range(kmax + 1):
        diagonal = (-1) ** q * sqrt(factorial(2 * q)) / (2**q * factorial(q)) * sin**q
        previous, current = np.zeros_like(cos), diagonal
        for k in range(q, kmax + 1):
            if k > q:                                    # upward recursion in k
                previous, current = current, ((2 * k - 1) * cos * current - sqrt(
                    (k - 1) ** 2 - q**2) * previous) / sqrt(k**2 - q**2)
            out[k, q] = current * phase**q
    return out


def _names(k_values) -> list[tuple[str, int, int, bool]]:
    """(name, k, q, imaginary) of all parameters of the given ranks."""
    out = []
    for k in k_values:
        for q in range(k + 1):
            out.append((f"B{k}{q}", k, q, False))
            if q:
                out.append((f"B{k}{q}i", k, q, True))
    return out


def point_charge_matrix(env: Environment, ion: str | None = None,
                        k: tuple[int, ...] | None = None,
                        shielding: bool | dict[int, float] = True,
                        rk: dict[int, float] | None = None,
                        groups: np.ndarray | None = None) -> tuple[list[str], np.ndarray]:
    """(names, M) with M[i, g] = dB_i / dq_g in cm^-1 per unit charge, so that B = M @ q.

    ``groups[j]`` (0, 1, ...) is the charge variable of ligand j; by default each ligand has its
    own. ``env.equivalent_groups()`` gives symmetry-equivalent groups. Fit effective charges with
    ``q = numpy.linalg.lstsq(M, B_observed)[0]``. Arguments as in :func:`point_charge_field`.
    """
    ion = ion or env.ion
    if k is None:
        if ion is None:
            raise ValueError("give ion or k")
        k = (2, 4, 6) if shell_of(ion)[0] == 3 else (2, 4)
    supplied = dict(rk or {})
    missing = [n for n in k if n not in supplied]
    if missing:
        if ion is None:
            raise ValueError("give ion or rk")
        table = radial_integrals(ion)
        unknown = [n for n in missing if n not in table]
        if unknown:
            raise ValueError(f"no tabulated <r^k> for k={unknown}; pass rk={{k: value}} in "
                             "angstrom^k (odd k couple opposite-parity states)")
    radial = {}
    for n in k:
        radial[n] = supplied[n] if n in supplied else table[n]
        if isinstance(shielding, dict):
            radial[n] *= 1 - shielding.get(n, 0.0)
        elif shielding and n not in supplied:
            radial[n] *= 1 - shielding_factors(ion).get(n, 0.0)

    groups = np.arange(len(env.vectors)) if groups is None else np.asarray(groups, dtype=int)
    if len(groups) != len(env.vectors):
        raise ValueError("groups needs one entry per ligand")
    collect = np.eye(groups.max() + 1)[groups]           # (ligand, group)
    tensors = _spherical_tensors(max(k), env.vectors)
    names = _names(k)
    M = np.zeros((len(names), collect.shape[1]))
    for i, (_, n, q, imaginary) in enumerate(names):
        # addition theorem: -e sum_j e q_j / |r - R_j| with r < R_j
        per_charge = -COULOMB * radial[n] * np.conj(tensors[n, q]) / env.distances ** (n + 1)
        M[i] = (per_charge.imag if imaginary else per_charge.real) @ collect
    return [name for name, *_ in names], M


def _as_dict(names: list[str], values: np.ndarray) -> dict[str, float]:
    floor = 1e-10 * max(np.abs(values).max(), 1.0)       # round-off of symmetry-forbidden terms
    return {n: float(v) if abs(v) > floor else 0.0 for n, v in zip(names, values)}


def point_charge_field(env: Environment, ion: str | None = None,
                       shielding: bool | dict[int, float] = True,
                       rk: dict[int, float] | None = None,
                       k: tuple[int, ...] | None = None) -> dict[str, float]:
    """Point-charge crystal-field parameters in cm^-1:

        B^k_q = -(e^2 / 4 pi eps0) <r^k> (1 - sigma_k) sum_j q_j conj(C^k_q(R_j)) / R_j^(k+1)

    for an electron (charge -e) in the field of charges q_j e. (M. T. Hutchings, Solid State
    Phys. 16, 227 (1964), rewritten in the Wybourne normalisation.)

    ``ion`` defaults to ``env.ion``; ``k`` to (2, 4, 6) for f and (2, 4) for d shells. ``rk``
    gives <r^k> in angstrom^k for any k, including odd ones. ``shielding`` True applies the
    tabulated Sternheimer factors (lanthanides) to tabulated <r^k>; a dict {k: sigma_k} applies
    those; False none. ``rk={t: 1.0}, k=(t,)`` gives bare lattice sums, e.g. the odd-rank A_tp.
    """
    names, M = point_charge_matrix(env, ion, k, shielding, rk)
    return _as_dict(names, M @ env.charges)


_STEVENS = {2: 2.0, 4: 8.0, 6: 16.0}      # Wybourne / Stevens intrinsic parameters, K_k0 = P_k


def superposition_matrix(env: Environment, k: int, power: float, R0: float,
                         normalisation: str = "stevens",
                         types: list[str] | None = None) -> tuple[list[str], list, np.ndarray]:
    """(names, type labels, M) with B = M @ Abar_k(type) for one rank k (superposition model)."""
    if normalisation not in ("stevens", "wybourne"):
        raise ValueError("normalisation must be 'stevens' or 'wybourne'")
    if normalisation == "stevens" and k not in _STEVENS:
        raise ValueError("Stevens-normalised intrinsic parameters exist for k = 2, 4, 6")
    factor = _STEVENS[k] if normalisation == "stevens" else 1.0
    types = ["all"] * len(env.vectors) if types is None else list(types)
    if len(types) != len(env.vectors):
        raise ValueError("types needs one label per ligand")
    kinds = list(dict.fromkeys(types))
    collect = np.array([[t == kind for kind in kinds] for t in types], dtype=float)
    tensors = _spherical_tensors(k, env.vectors)
    scale = factor * (R0 / env.distances) ** power
    names = _names((k,))
    M = np.zeros((len(names), len(kinds)))
    for i, (_, n, q, imaginary) in enumerate(names):
        term = scale * np.conj(tensors[n, q])
        M[i] = (term.imag if imaginary else term.real) @ collect
    return [name for name, *_ in names], kinds, M


def superposition_model(env: Environment, intrinsic: dict, power: dict[int, float], R0: float,
                        normalisation: str = "stevens",
                        types: list[str] | None = None) -> dict[str, float]:
    """Newman's superposition model, D. J. Newman and B. Ng, Rep. Prog. Phys. 52, 699 (1989):

        B^k_q = sum_j Bbar_k(R_j) conj(C^k_q(R_j)),   Bbar_k(R) = Bbar_k(R0) (R0 / R)^t_k

    ``intrinsic`` is {k: Abar_k(R0)} in cm^-1, or {type: {k: Abar_k}} with ``types`` naming the
    type of each ligand. ``power`` is {k: t_k}. With ``normalisation="stevens"`` the input is
    Newman's Abar_k and Bbar_2 = 2 Abar_2, Bbar_4 = 8 Abar_4, Bbar_6 = 16 Abar_6; with
    "wybourne" the input is Bbar_k itself. Ligand charges are not used.
    """
    by_type = intrinsic if types is not None else {"all": intrinsic}
    out: dict[str, float] = {}
    for k in sorted({k for values in by_type.values() for k in values}):
        names, kinds, M = superposition_matrix(env, k, power[k], R0, normalisation, types)
        values = M @ np.array([by_type[kind].get(k, 0.0) for kind in kinds])
        out.update(_as_dict(names, values))
    return out


def fit_superposition(env: Environment, params: dict[str, float], power: dict[int, float],
                      R0: float, normalisation: str = "stevens",
                      types: list[str] | None = None) -> dict:
    """Least-squares intrinsic parameters for given B^k_q at fixed exponents t_k.

    Returns the ``intrinsic`` argument of :func:`superposition_model`. Components q > 0 are
    weighted twice (q and -q), which makes the fit independent of the choice of axes. Ranks that
    the geometry cannot determine are left out with a warning.
    """
    kinds = list(dict.fromkeys(types)) if types is not None else ["all"]
    out: dict = {kind: {} for kind in kinds}
    for k in power:
        names, _, M = superposition_matrix(env, k, power[k], R0, normalisation, types)
        if not any(n in params for n in names):
            continue
        weight = np.array([1.0 if n == f"B{k}0" else sqrt(2) for n in names])
        target = weight * np.array([params.get(n, 0.0) for n in names])
        solution, _, rank, _ = np.linalg.lstsq(weight[:, None] * M, target, rcond=1e-8)
        if rank < len(kinds) or np.abs(M).max() < 1e-8:
            log.warning("the geometry does not determine the rank-%d intrinsic parameters", k)
            continue
        for kind, value in zip(kinds, solution):
            out[kind][k] = float(value)
    return out if types is not None else out["all"]
