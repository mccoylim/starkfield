# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""The 32 crystallographic point groups, computed from their generators.

A group is closed from O(3) generator matrices; its double group is built from SU(2) x {det};
characters come from the class algebra (Burnside's method) and irrep matrices from the regular
representation. No character table or parameter list is stored.

Axis choice (default setting): z is the main axis (the mirror normal for Cs); x lies on a
two-fold axis (D2, D4, D6, D2d, D3h, D2h, D4h, D6h, T, Th, O, Td, Oh) or in a mirror plane
(C2v, C4v, C6v, C3v, D3d). D3 is the one exception: its two-fold axis is along y, so that D3,
C3v and D3d share the same real parameters. Other settings (argument ``setting``):

=================  =======  ====================================================
groups             setting  meaning
=================  =======  ====================================================
C2, Cs, C2h        "y"      unique axis along y instead of z
D2d                "mirror" x in a mirror plane instead of along a two-fold axis
D3, C3v, D3d       "x"      two-fold axis (mirror normal) along x instead of y
D3h                "y"      two-fold axis along y instead of x
T, Th, O, Td, Oh   "111"    z along [111], x along [1 1 -2], y along [-1 1 0]
=================  =======  ====================================================

The Hermann-Mauguin symbols "-4m2" and "-6m2" select the "mirror" and "y" settings of D2d and
D3h, since their second position is the x direction; "-42m" and "-62m" are the default.

States of an l^n configuration all have the parity p = (-1)^(n l), so an improper operation acts
on them as its rotation part times p, and on a rank-k field as the rotation part times (-1)^k.
The blocks, their sizes and the level counts do not depend on p, but the irrep labels do: for
p = -1 (odd n of p or f electrons) O_h gives u labels, and labels are exchanged in groups with
improper operations but no inversion, e.g. E1/2 and E3/2 in D2d, E1/2 and E5/2 in Td (det(g) times
the irrep). ``adapted_basis`` takes p from the ion; elsewhere give ``parity=-1`` for odd shells
(default +1). Some papers label the levels by the rotation part alone, which is ``parity=+1``.
Time reversal: Theta|J M> = (-1)^(J-M) |J -M>.

Reference for the double-group labels: S. L. Altmann and P. Herzig, *Point-Group Theory
Tables* (Clarendon, Oxford, 1994).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy import sparse

from ._rotations import (
    block_diagonal,
    projections,
    rotation_matrix,
    su2_from_rotation,
    time_reversal_matrix,
    wigner_d_rotation,
    wigner_d_su2,
)

# Schoenflies name -> Hermann-Mauguin symbol (the order of the International Tables)
HERMANN_MAUGUIN = {
    "C1": "1", "Ci": "-1", "C2": "2", "Cs": "m", "C2h": "2/m", "D2": "222", "C2v": "mm2",
    "D2h": "mmm", "C4": "4", "S4": "-4", "C4h": "4/m", "D4": "422", "C4v": "4mm",
    "D2d": "-42m", "D4h": "4/mmm", "C3": "3", "C3i": "-3", "D3": "32", "C3v": "3m",
    "D3d": "-3m", "C6": "6", "C3h": "-6", "C6h": "6/m", "D6": "622", "C6v": "6mm",
    "D3h": "-62m", "D6h": "6/mmm", "T": "23", "Th": "m-3", "O": "432", "Td": "-43m",
    "Oh": "m-3m",
}
_ALIASES = {
    "s2": "Ci", "c1h": "Cs", "c1v": "Cs", "s6": "C3i", "v": "D2", "vh": "D2h", "vd": "D2d",
    "-4m2": "D2d", "-6m2": "D3h", "m3": "Th", "m3m": "Oh",
    "321": "D3", "312": "D3", "3m1": "C3v", "31m": "C3v", "-3m1": "D3d", "-31m": "D3d",
}
# Hermann-Mauguin symbols that fix the direction of x: symbol -> setting
_ORIENTED = {"-42m": None, "-4m2": "mirror", "-62m": None, "-6m2": "y",
             "321": "x", "312": None, "3m1": "x", "31m": None, "-3m1": "x", "-31m": None}
_CUBIC = ("T", "Th", "O", "Td", "Oh")
_MAX_DENSE = 2000                    # largest dimension for which dense matrices are built
_BETHE = {"A1": 1, "A2": 2, "E": 3, "T1": 4, "T2": 5, "E1/2": 6, "E5/2": 7, "F3/2": 8}


def canonical_name(name: str) -> str:
    """Schoenflies name from a Schoenflies (any case) or Hermann-Mauguin name."""
    key = _name_key(name)
    for schoenflies, hm in HERMANN_MAUGUIN.items():
        if key in (schoenflies.lower(), hm):
            return schoenflies
    if key in _ALIASES:
        return _ALIASES[key]
    if key in ("2mm", "m2m"):
        raise ValueError(f"{name!r} has its two-fold axis along x or y; C2v is available as 'mm2' "
                         "(axis along z), so rotate the axes")
    raise ValueError(f"unknown point group {name!r}")


def _name_key(name: str) -> str:
    return name.strip().replace(" ", "").lower()


def _setting(name: str, setting: str | None) -> str | None:
    """The axis setting, taking the orientation in symbols such as "-4m2" into account."""
    key = _name_key(name)
    if key not in _ORIENTED or setting == _ORIENTED[key]:
        return setting
    if setting is not None:
        raise ValueError(f"the orientation of {name!r} contradicts setting={setting!r}")
    return _ORIENTED[key]


def _generators(name: str, setting: str | None):
    """(generators, principal operation, secondary operation) as 3x3 matrices or None."""
    x, y, z = np.eye(3)
    inv = -np.eye(3)

    def rot(n, axis=z):
        return rotation_matrix(axis, 2 * np.pi / n)

    def mirror(normal):
        return -rot(2, normal)

    s4 = mirror(z) @ rot(4)
    allowed = {"C2": "y", "Cs": "y", "C2h": "y", "D2d": "mirror", "D3": "x", "C3v": "x",
               "D3d": "x", "D3h": "y", **{g: "111" for g in _CUBIC}}
    if setting is not None and allowed.get(name) != setting:
        raise ValueError(f"group {name} has no setting {setting!r}")

    u = y if setting == "y" else z              # unique axis of the monoclinic groups
    d3 = x if setting == "x" else y             # two-fold axis / mirror normal of 3m-type groups
    dh = y if setting == "y" else x             # two-fold axis of D3h
    table = {
        "C1": ([], None, None),
        "Ci": ([inv], None, None),
        "C2": ([rot(2, u)], 0, None),
        "Cs": ([mirror(u)], None, None),
        "C2h": ([rot(2, u), inv], 0, None),
        "D2": ([rot(2), rot(2, x)], 0, None),
        "C2v": ([rot(2), mirror(y)], 0, 1),
        "D2h": ([rot(2), rot(2, x), inv], 0, None),
        "C4": ([rot(4)], 0, None),
        "S4": ([s4], 0, None),
        "C4h": ([rot(4), inv], 0, None),
        "D4": ([rot(4), rot(2, x)], 0, 1),
        "C4v": ([rot(4), mirror(y)], 0, 1),
        "D2d": ([s4, rot(2, x + y if setting == "mirror" else x)], 0, 1),
        "D4h": ([rot(4), rot(2, x), inv], 0, 1),
        "C3": ([rot(3)], 0, None),
        "C3i": ([rot(3), inv], 0, None),
        "D3": ([rot(3), rot(2, d3)], 0, 1),
        "C3v": ([rot(3), mirror(d3)], 0, 1),
        "D3d": ([rot(3), rot(2, d3), inv], 0, 1),
        "C6": ([rot(6)], 0, None),
        "C3h": ([rot(3), mirror(z)], 0, None),
        "C6h": ([rot(6), inv], 0, None),
        "D6": ([rot(6), rot(2, x)], 0, 1),
        "C6v": ([rot(6), mirror(y)], 0, 1),
        "D3h": ([rot(3), mirror(z), rot(2, dh)], 0, 2),
        "D6h": ([rot(6), rot(2, x), inv], 0, 1),
        "T": ([rot(2), rot(2, x), rot(3, x + y + z)], None, None),
        "Th": ([rot(2), rot(2, x), rot(3, x + y + z), inv], None, None),
        "O": ([rot(4), rot(3, x + y + z)], 0, None),
        "Td": ([s4, rot(3, x + y + z)], 0, None),
        "Oh": ([rot(4), rot(3, x + y + z), inv], 0, None),
    }
    gens, principal, secondary = table[name]
    if setting == "111":
        frame = np.array([[1, 1, -2], [-1, 1, 0], [1, 1, 1]], float)
        frame /= np.linalg.norm(frame, axis=1)[:, None]
        gens = [frame @ g @ frame.T for g in gens]
    ops = [None if i is None else gens[i] for i in (principal, secondary)]
    return gens, *ops


# ---------------------------------------------------------------- parameter names

def param_name(k: int, q: int, imag: bool = False) -> str:
    """Name of the real part of B^k_q, "B{k}{q}", or of the imaginary part, "B{k}{q}i"."""
    return f"B{k}{q}{'i' if imag else ''}"


def parse_param(name: str, prefix: str = "B") -> tuple[int, int, bool]:
    """(k, q, imag) from a name such as "B44i"; q = 0..k."""
    imag = name.endswith("i")
    body = name[: len(name) - imag]
    if len(body) != 3 or body[0] != prefix or not body[1:].isdigit():
        raise ValueError(f"not a {prefix}kq parameter name: {name!r}")
    k, q = int(body[1]), int(body[2])
    if k == 0 or q > k or (imag and q == 0):
        raise ValueError(f"no such crystal-field parameter: {name!r}")
    return k, q, imag


def _rank_columns(k: int) -> list[tuple[int, bool]]:
    """The 2k+1 real coordinates of a rank-k field: (q, imag)."""
    return [(0, False)] + [(q, imag) for q in range(1, k + 1) for imag in (False, True)]


def _complex_from_real(k: int) -> np.ndarray:
    """T with B_{q=-k..k} = T p, using B_{-q} = (-1)^q conj(B_q)."""
    t = np.zeros((2 * k + 1, 2 * k + 1), complex)
    for col, (q, imag) in enumerate(_rank_columns(k)):
        value = 1j if imag else 1.0
        t[k + q, col] = value
        t[k - q, col] = (-1) ** q * np.conj(value)
    return t


def _rref(rows: np.ndarray, tol: float = 1e-8) -> tuple[np.ndarray, list[int]]:
    """Reduced row echelon form and pivot columns."""
    a = rows.copy()
    pivots: list[int] = []
    for col in range(a.shape[1]):
        r = len(pivots)
        if r == a.shape[0]:
            break
        best = r + int(np.argmax(np.abs(a[r:, col])))
        if abs(a[best, col]) < tol:
            continue
        a[[r, best]] = a[[best, r]]
        a[r] /= a[r, col]
        others = np.arange(a.shape[0]) != r
        a[others] -= np.outer(a[others, col], a[r])
        pivots.append(col)
    a = a[: len(pivots)]
    a[np.abs(a) < 1e-10] = 0
    return a, pivots


# ---------------------------------------------------------------- finite-group algebra

def _closure(generators: list, identity, multiply, key) -> list:
    elements = [identity]
    seen = {key(identity)}
    for a in elements:                      # the list grows while it is scanned
        for g in generators:
            b = multiply(a, g)
            if key(b) not in seen:
                seen.add(key(b))
                elements.append(b)
    return elements


def _key(*arrays) -> tuple:
    flat = np.concatenate([np.ravel(np.asarray(a, complex)) for a in arrays])
    return tuple(np.round(np.concatenate([flat.real, flat.imag]), 6) + 0.0)


@dataclass(frozen=True, eq=False)
class Irrep:
    """An irreducible representation of the double group.

    ``characters`` has one entry per element of the double group; ``indicator`` is the
    Frobenius-Schur indicator; ``kind`` is Wigner's case for time reversal: "a" no extra
    degeneracy, "b" the representation is doubled, "c" paired with its complex conjugate.
    """

    label: str
    dim: int
    spinor: bool
    characters: np.ndarray
    indicator: int
    bethe: str | None = None

    @property
    def kind(self) -> str:
        sign = -self.indicator if self.spinor else self.indicator
        return {1: "a", -1: "b", 0: "c"}[sign]


@dataclass(eq=False)
class Block:
    """One symmetry block: ``rows[j]`` is the isometry (dim x size) onto row j of the irrep.

    Any invariant H gives the same matrix rows[j]^+ H rows[j] for every j; ``isometry`` is the
    first. ``degeneracy`` is the degeneracy of a level of this block in the full spectrum
    (for kind "b" each level appears twice within the block; for kind "c" the block
    ``partner`` has the complex-conjugate matrix, so only one of the two needs solving).
    """

    irrep: str
    rows: list
    degeneracy: int
    kind: str
    partner: int

    @property
    def isometry(self):
        return self.rows[0]

    @property
    def size(self) -> int:
        return self.rows[0].shape[1]

    @property
    def dim(self) -> int:
        return len(self.rows)

    @property
    def real(self) -> bool:
        """True if rows^+ H rows is real symmetric for invariant, time-even H."""
        return self.kind == "a"


@dataclass(eq=False)
class AdaptedBasis:
    """Symmetry-adapted basis of a many-electron space built from multiplets |J M>."""

    blocks: list
    dim: int

    def unitary(self):
        """Sparse unitary whose columns are all rows of all blocks, in block order."""
        return sparse.hstack([v for b in self.blocks for v in b.rows], format="csr")

    def block_matrices(self, h) -> list[np.ndarray]:
        """rows[0]^+ h rows[0] for every block (h dense or sparse)."""
        out = []
        for b in self.blocks:
            v = b.isometry
            hv = h @ v
            hv = hv.toarray() if sparse.issparse(hv) else hv
            out.append(np.asarray(v.conj().T @ hv))
        return out


class PointGroup:
    """A crystallographic point group; see the module docstring for the axis settings.

    >>> PointGroup("D2d").allowed_parameters()
    ['B20', 'B40', 'B44', 'B60', 'B64']
    """

    def __init__(self, name: str, setting: str | None = None):
        self.name = canonical_name(name)
        self.setting = setting = _setting(name, setting)
        # whether the caller said which way x points (a setting, or a symbol such as "-42m")
        self.setting_stated = setting is not None or _name_key(name) in _ORIENTED
        self.hm = {("D2d", "mirror"): "-4m2", ("D3h", "y"): "-6m2"}.get(
            (self.name, setting), HERMANN_MAUGUIN[self.name])
        gens, self._principal, self._secondary = _generators(self.name, setting)
        self.generators = gens
        self.operations = np.array(
            _closure(gens, np.eye(3), np.matmul, lambda a: _key(a))
        )
        self.order = len(self.operations)
        self._build_double_group()
        self._row_cache: dict[tuple[float, int], dict] = {}
        self._d_cache: dict[tuple[float, int], np.ndarray] = {}

    def __repr__(self) -> str:
        setting = f", setting={self.setting!r}" if self.setting else ""
        return f"PointGroup({self.name!r}{setting})"

    def _axes(self) -> str:
        """Where x, y and z lie in this setting, in words (the table of the module docstring)."""
        if self.setting == "111":
            return "z along [111], x along [1 1 -2]"
        if self.name in _CUBIC:
            return "x, y and z along the cubic axes [100], [010] and [001]"
        if self.name in ("C1", "Ci"):
            return "the group fixes no axis"
        if self.name in ("C2", "Cs", "C2h"):
            unique = "mirror normal" if self.name == "Cs" else "two-fold axis"
            return f"{unique} along {self.setting or 'z'}; the group does not fix x"
        x, y = np.eye(3)[:2]
        for operation, said in (
                (rotation_matrix(x, np.pi), "x on a two-fold axis"),
                (-rotation_matrix(y, np.pi), "x in a mirror plane"),
                (rotation_matrix(y, np.pi), "y on a two-fold axis"),
                (-rotation_matrix(x, np.pi), "y in a mirror plane")):
            if np.abs(self.operations - operation).max(axis=(1, 2)).min() < 1e-8:
                return f"z the main axis, {said}"
        return "z the main axis; the group does not fix x"

    # ------------------------------------------------------------ group structure

    @staticmethod
    def _lift(g: np.ndarray) -> tuple[np.ndarray, int]:
        sign = int(round(np.linalg.det(g)))
        return su2_from_rotation(sign * g), sign

    def _build_double_group(self) -> None:
        def key(a):
            return _key(a[0], [a[1]])

        identity = (np.eye(2, dtype=complex), 1)
        gens = [self._lift(g) for g in self.generators] + [(-np.eye(2, dtype=complex), 1)]
        elements = _closure(gens, identity, lambda a, b: (a[0] @ b[0], a[1] * b[1]), key)
        self._su2 = np.array([e[0] for e in elements])
        self._det = np.array([e[1] for e in elements])
        self._index = {key(e): i for i, e in enumerate(elements)}
        n = len(elements)
        if n != 2 * self.order:
            raise RuntimeError(f"double group of {self.name} has {n} elements")
        self._table = np.array([
            [self._index[key((a[0] @ b[0], a[1] * b[1]))] for b in elements] for a in elements
        ])
        self._inverse = np.argmax(self._table == 0, axis=1)

    def _element(self, g: np.ndarray) -> int:
        """Index of one double-group element lying over the O(3) operation g."""
        u, sign = self._lift(g)
        return self._index[_key(u, [sign])]

    def _conjugacy_classes(self) -> list[list[int]]:
        n = len(self._su2)
        classes, done = [], set()
        for i in range(n):
            if i not in done:
                members = sorted(set(self._table[self._table[np.arange(n), i], self._inverse]))
                classes.append([int(m) for m in members])
                done.update(classes[-1])
        return classes

    @cached_property
    def classes(self) -> list[list[int]]:
        """Conjugacy classes as lists of indices into ``operations``."""
        lookup = {_key(g): i for i, g in enumerate(self.operations)}
        out, done = [], set()
        for i, g in enumerate(self.operations):
            if i not in done:
                members = sorted({lookup[_key(h @ g @ h.T)] for h in self.operations})
                out.append(members)
                done.update(members)
        return out

    # ------------------------------------------------------------ irreps

    def _character_rows(self) -> list[np.ndarray]:
        """Characters of all double-group irreps from the class algebra (Burnside)."""
        classes = self._conjugacy_classes()
        n, nc = len(self._su2), len(classes)
        class_of = np.empty(n, int)
        for c, members in enumerate(classes):
            class_of[members] = c
        # a[i, j, k]: number of ways to write a fixed element of class k as x y, x in i, y in j
        a = np.zeros((nc, nc, nc))
        for k, members in enumerate(classes):
            z = members[0]
            for x in range(n):
                y = self._table[self._inverse[x], z]
                a[class_of[x], class_of[y], k] += 1
        rng = np.random.default_rng(1)
        coefficients = rng.random(nc) + 1j * rng.random(nc)
        _, vectors = np.linalg.eig(np.einsum("i,ijk->jk", coefficients, a))
        sizes = np.array([len(c) for c in classes])
        unit = class_of[0]
        rows = []
        for omega in vectors.T:
            omega = omega / omega[unit]           # central character |C| chi(C) / d
            d = int(round(np.sqrt(n / np.sum(np.abs(omega) ** 2 / sizes))))
            rows.append((d * omega / sizes)[class_of])
        gram = np.array([[np.vdot(p, q) / n for q in rows] for p in rows])
        if not np.allclose(gram, np.eye(nc), atol=1e-8):
            raise RuntimeError(f"character table of {self.name} is not orthogonal")
        return rows

    @cached_property
    def irreps(self) -> list[Irrep]:
        """Irreps of the double group: single-valued first, then spinor."""
        n = len(self._su2)
        minus_e = self._index[_key(-np.eye(2), [1])]
        squares = self._table[np.arange(n), np.arange(n)]
        found = []
        for chi in self._character_rows():
            chi = np.where(np.abs(chi.real) < 1e-10, 0, chi.real) + 1j * np.where(
                np.abs(chi.imag) < 1e-10, 0, chi.imag)
            d = int(round(chi[0].real))
            spinor = chi[minus_e].real < 0
            indicator = int(round(chi[squares].sum().real / n))
            label, order = self._label(chi, d, spinor, indicator)
            bethe = None
            if self.name in ("O", "Oh", "Td"):
                stem = label.rstrip("gu")
                parity = {"g": "+", "u": "-"}.get(label[-1], "")
                bethe = f"Gamma{_BETHE[stem]}{parity}"
            found.append((order, Irrep(label, d, spinor, chi, indicator, bethe)))
        found.sort(key=lambda item: item[0])
        out = [irrep for _, irrep in found]
        if len({i.label for i in out}) != len(out):
            raise RuntimeError(f"irrep labels of {self.name} are not unique")
        return out

    def _label(self, chi, d: int, spinor: bool, indicator: int) -> tuple[str, tuple]:
        """Mulliken (single-valued) or Altmann-Herzig (spinor) label, and a sort key."""
        def value(g):
            return chi[self._element(g)]

        pair = indicator == 0
        inversion = -np.eye(3)
        has_inversion = any(np.allclose(g, inversion) for g in self.operations)
        parity = 0 if not has_inversion else int(value(inversion).real < 0)
        sigma_h = None
        if not has_inversion and self.name in ("Cs", "C3h", "D3h"):
            sigma_h = self.generators[0 if self.name == "Cs" else 1]

        if spinor:
            two_j = next(t for t in range(1, 16, 2) if self._contains(chi, t / 2, parity))
            stem = f"{'AEF'[(d * (1 + pair)).bit_length() - 1]}{two_j}/2"
            suffix = "gu"[parity] if has_inversion else ""
        else:
            two_j = 0
            stem = self._mulliken(value, d, pair)
            suffix = "gu"[parity] if has_inversion else ""
            if sigma_h is not None:
                suffix = "'" if value(sigma_h).real > 0 else "''"

        number = ""
        if pair:
            references = [g for g in (self._principal, sigma_h) if g is not None]
            references += list(self.operations)
            for g in references:
                imag = value(g).imag
                if abs(imag) > 1e-8:
                    number = "1" if imag < 0 else "2"
                    break
        label = number + stem + suffix
        return label, (spinor, parity, suffix, two_j, stem, number)

    def _contains(self, chi, j: float, parity: int) -> bool:
        weight = self._det.astype(float) ** parity
        return abs(np.vdot(chi, weight * self._multiplet_character(j))) > 0.5 * len(chi)

    def _mulliken(self, value, d: int, pair: bool) -> str:
        x, y, z = np.eye(3)
        total = d * (1 + pair)
        principal, secondary = self._principal, self._secondary
        if self.name in ("D2", "D2h") and total == 1:
            signs = [value(rotation_matrix(a, np.pi)).real > 0 for a in (z, y, x)]
            return "A" if all(signs) else f"B{signs.index(True) + 1}"
        if total == 1:
            letter = "A"
            if principal is not None and value(principal).real < 0 and self.name not in _CUBIC:
                letter = "B"
        else:
            letter = "E" if total == 2 else "T"
        if self.name in _CUBIC:
            if total != 2 and principal is not None:
                letter += "1" if value(principal).real > 0 else "2"
            return letter
        if total == 1 and secondary is not None:
            letter += "1" if value(secondary).real > 0 else "2"
        if total == 2 and self.name in ("C6", "C6h", "D6", "C6v", "D6h"):
            letter += "1" if value(principal).real > 0 else "2"
        return letter

    def _multiplet_character(self, j: float) -> np.ndarray:
        """Trace of D^j(u) for every double-group element."""
        half = np.arccos(np.clip(self._su2.trace(axis1=1, axis2=2).real / 2, -1, 1))
        return np.cos(np.outer(2 * half, projections(j))).sum(axis=1)

    # ------------------------------------------------------------ crystal-field parameters

    def _field_action(self, k: int, g: np.ndarray) -> np.ndarray:
        """Real matrix taking the rank-k parameters of V(r) to those of V(g^-1 r)."""
        sign = int(round(np.linalg.det(g)))
        full = sign**k * wigner_d_rotation(k, sign * g) @ _complex_from_real(k)
        return np.array([
            full[k + q].imag if imag else full[k + q].real for q, imag in _rank_columns(k)
        ])

    def invariants(self, k: int) -> tuple[np.ndarray, list[int]]:
        """Invariant rank-k fields in reduced row echelon form over (B_k0, Re B_k1, Im B_k1 ...).

        Returns (rows, pivot columns). Uses the Reynolds projector (1/|G|) sum_g M(g).
        """
        projector = sum(self._field_action(k, g) for g in self.operations) / self.order
        u, s, _ = np.linalg.svd(projector)
        return _rref(u[:, s > 0.5].T)

    def _reduced(self, kmax: int, odd: bool):
        for k in range(1, kmax + 1):
            if odd or k % 2 == 0:
                rows, pivots = self.invariants(k)
                names = [param_name(k, q, imag) for q, imag in _rank_columns(k)]
                yield rows, pivots, names

    def allowed_parameters(self, kmax: int = 6, odd: bool = False) -> list[str]:
        """Names of the B^k_q that may be non-zero (even k only unless ``odd``)."""
        return [
            names[j]
            for rows, _, names in self._reduced(kmax, odd)
            for j in range(len(names))
            if np.any(rows[:, j] != 0)
        ]

    def constraints(self, kmax: int = 6, odd: bool = False) -> dict[str, dict[str, float]]:
        """Linear ties {tied name: {free name: coefficient}}, e.g. B44 = sqrt(5/14) B40 in Oh."""
        ties = {}
        for rows, pivots, names in self._reduced(kmax, odd):
            for j, name in enumerate(names):
                if j not in pivots and np.any(rows[:, j] != 0):
                    ties[name] = {
                        names[p]: float(rows[r, j]) for r, p in enumerate(pivots) if rows[r, j] != 0
                    }
        return ties

    def free_parameters(self, kmax: int = 6, odd: bool = False,
                        fix_axes: bool = False) -> list[str]:
        """Independent parameters; the others follow from ``constraints``.

        With ``fix_axes`` the parameters that only fix the orientation of the axes that symmetry
        leaves free are removed (set to zero): B21, B21i, B22i for C1 and Ci; otherwise, for a
        rotation group C_n about z, the first imaginary part (B22i, B43i, B44i, B66i), and B21
        for C_2 about y.
        """
        free = [names[p] for _, pivots, names in self._reduced(kmax, odd) for p in pivots]
        if fix_axes:
            drop = self._axis_parameters(free)
            free = [name for name in free if name not in drop]
        return free

    def _axis_parameters(self, free: list[str]) -> set[str]:
        images = np.array([np.linalg.det(g) * g for g in self.operations])
        distinct = {_key(g): g for g in images}
        if len(distinct) == 1:
            return {"B21", "B21i", "B22i"}
        cyclic = any(
            len(_closure([g], np.eye(3), np.matmul, lambda a: _key(a))) == len(distinct)
            for g in distinct.values()
        )
        if not cyclic:
            return set()
        if self.setting == "y":
            return {"B21"}
        return set([name for name in free if name.endswith("i")][:1])

    # ------------------------------------------------------------ Stark levels

    def multiplicities(self, j: float, parity: int = 1) -> dict[str, int]:
        """How often each irrep occurs in the multiplet J of the given parity (+1 or -1)."""
        chi = self._multiplet_character(_half_integer(j)) * self._parity_factor(parity)
        counts = {i.label: int(round(np.vdot(i.characters, chi).real / len(chi)))
                  for i in self.irreps}
        return {label: n for label, n in counts.items() if n}

    def _parity_factor(self, parity: int) -> np.ndarray:
        """Factor of every double-group element on states of this parity: det(g) if it is odd."""
        if parity not in (1, -1):
            raise ValueError(f"parity must be +1 or -1, not {parity!r}")
        return self._det if parity == -1 else np.ones_like(self._det)

    def level_irreps(self, j: float, parity: int = 1) -> list[tuple[str, int, int]]:
        """(irrep, number of Stark levels, degeneracy of each) for the multiplet J.

        ``parity`` is (-1)^(n l) of the shell, -1 for odd n of f electrons (see the module
        docstring); it changes only the labels. Conjugate pairs joined by time reversal
        are written "1E+2E" and counted once.

        >>> PointGroup("Oh").level_irreps(3.5, parity=-1)        # Yb3+, 4f13
        [('E1/2u', 1, 2), ('F3/2u', 1, 4), ('E5/2u', 1, 2)]
        """
        counts = self.multiplicities(j, parity)
        out, done = [], set()
        for i, irrep in enumerate(self.irreps):
            n = counts.get(irrep.label, 0)
            if not n or i in done:
                continue
            if irrep.kind == "a":
                out.append((irrep.label, n, irrep.dim))
            elif irrep.kind == "b":
                out.append((irrep.label, n // 2, 2 * irrep.dim))
            else:
                p = self._partner(i)
                done.add(p)
                out.append((f"{irrep.label}+{self.irreps[p].label}", n, 2 * irrep.dim))
        return out

    def stark_count(self, j: float) -> int:
        """Number of distinct crystal-field levels of the multiplet J."""
        return sum(n for _, n, _ in self.level_irreps(j))

    def _partner(self, i: int) -> int:
        """Index of the complex-conjugate irrep."""
        target = self.irreps[i].characters.conj()
        return next(p for p, other in enumerate(self.irreps)
                    if np.allclose(other.characters, target, atol=1e-8))

    # ------------------------------------------------------------ vector operators

    @np.errstate(under="ignore")
    def vector_operators(self, j_list, bra: np.ndarray, ket: np.ndarray,
                         axial: bool = False) -> np.ndarray:
        """Basis (n, 3, n_bra, n_ket) of the matrix elements <t|T_a|s> that a vector operator T of the
        ion can have on this site, between the states ``bra`` |t> and ``ket`` |s>.

        The columns of ``bra`` and ``ket`` are orthonormal states in the |J M> basis of ``j_list``
        (as for :meth:`adapted_basis`); each set must be closed under the group, and both of one
        parity, which then cancels. Invariance means U(g) T_a U(g)^+ = sum_b R_ba T_b for every
        operation g, with R = g for a polar vector (electric dipole) and R = det(g) g for an axial
        one (``axial``: magnetic dipole, L, S). The result is an orthonormal basis, in
        C^(3 n_bra n_ket), of the range of the projector 1/|G| sum_g R x U_bra x conj(U_ket); n = 0
        if the group forbids every component.

        >>> from starkfield import Hamiltonian, Ion
        >>> h = Hamiltonian(Ion("Yb3+", basis="multiplet"), "D2d")
        >>> ground = h.solve({"B20": 100.0}).states_of(0)
        >>> len(h.group.vector_operators(h.ion, ground, ground))       # electric, one doublet
        1
        >>> len(PointGroup("Ci").vector_operators(h.ion, ground, ground))        # parity
        0
        """
        js = _j_values(j_list)
        offsets = np.cumsum([0, *(int(round(2 * j)) + 1 for j in js)])
        size = bra.shape[1] * ket.shape[1]
        total = np.zeros((3 * size, 3 * size), complex)
        for i, g in enumerate(self.operations):
            u, det = self._lift(g)                  # u: the proper rotation det(g) g
            on_states = []
            for states in (bra, ket):
                image = np.zeros(states.shape, complex)
                for j, a, b in zip(js, offsets, offsets[1:]):
                    if (j, i) not in self._d_cache:
                        self._d_cache[j, i] = wigner_d_su2(j, u)
                    image[a:b] = self._d_cache[j, i] @ states[a:b]
                matrix = states.conj().T @ image
                if not np.allclose(matrix.conj().T @ matrix, np.eye(len(matrix)), atol=1e-6):
                    raise ValueError(f"the states are not closed under {self.name}")
                on_states.append(matrix)
            total += np.kron(det * g if axial else g,
                             np.kron(on_states[0], on_states[1].conj()))
        values, vectors = np.linalg.eigh((total + total.conj().T) / (2 * self.order))
        return vectors[:, values > 0.5].T.reshape(-1, 3, bra.shape[1], ket.shape[1])

    # ------------------------------------------------------------ symmetry-adapted basis

    @cached_property
    def _irrep_matrices(self) -> list[np.ndarray]:
        """Unitary matrices D[g, i, j] for every irrep, from the regular representation.

        The second member of a conjugate pair is the complex conjugate of the first.
        """
        n = len(self._su2)
        rng = np.random.default_rng(2)
        left = np.zeros((n, n, n))
        right = np.zeros((n, n, n))
        for g in range(n):
            left[g, self._table[g], np.arange(n)] = 1
            right[g, self._table[:, self._inverse[g]], np.arange(n)] = 1
        noise = np.einsum("g,gab->ab", rng.random(n) + 1j * rng.random(n), right)
        noise = noise + noise.conj().T
        out: list = []
        for i, irrep in enumerate(self.irreps):
            d = irrep.dim
            if irrep.kind == "c" and self._partner(i) < i:
                out.append(out[self._partner(i)].conj())
                continue
            if d == 1:
                out.append(irrep.characters.reshape(n, 1, 1))
                continue
            projector = d / n * np.einsum("g,gab->ab", irrep.characters.conj(), left)
            vals, vecs = np.linalg.eigh((projector + projector.conj().T) / 2)
            space = vecs[:, vals > 0.5]                      # dimension d^2
            _, commuting = np.linalg.eigh(space.conj().T @ noise @ space)
            w = space @ commuting[:, :d]                     # one copy of the irrep
            matrices = w.conj().T @ (left @ w)
            out.append(self._diagonal_form(matrices))
        return out

    def _diagonal_form(self, matrices: np.ndarray) -> np.ndarray:
        """Rotate the irrep basis so that the principal operation is diagonal.

        Degeneracies are split by further operations, so that rows have definite M mod n where
        the group allows it (keeps the adapted basis sparse).
        """
        d = matrices.shape[1]
        first = [g for g in (self._principal, self._secondary) if g is not None]
        order = [self._element(g) for g in first + list(self.operations)]
        spaces = [np.eye(d, dtype=complex)]
        for g in order:
            if len(spaces) == d:
                break
            refined = []
            for space in spaces:
                m = space.conj().T @ matrices[g] @ space
                if not np.allclose(matrices[g] @ space, space @ m, atol=1e-8):
                    refined.append(space)                    # g would mix it with the others
                    continue
                h = np.exp(0.3j) * m
                vals, vecs = np.linalg.eigh(h + h.conj().T)
                start = 0
                for stop in range(1, len(vals) + 1):
                    if stop == len(vals) or vals[stop] - vals[stop - 1] > 1e-6:
                        refined.append(space @ vecs[:, start:stop])
                        start = stop
            spaces = refined
        basis = np.hstack(spaces)
        return basis.conj().T @ matrices @ basis

    def _real_form(self, matrices: np.ndarray) -> np.ndarray:
        """Unitary S with D(g) S = S conj(D(g)) (exists for self-conjugate irreps)."""
        d = matrices.shape[1]
        rng = np.random.default_rng(3)
        x = rng.random((d, d)) + 1j * rng.random((d, d))
        s = np.einsum("gij,jk,glk->il", matrices, x, matrices)
        return s / np.sqrt(np.trace(s.conj().T @ s).real / d)

    def _projected(self, j: float, parity: int) -> dict[int, list[np.ndarray]]:
        """{irrep index: isometries of the multiplet J onto each row of the irrep}, cached."""
        key = (j, parity)
        if key not in self._row_cache:
            rows: dict[int, list[np.ndarray]] = {}
            states = np.array([wigner_d_su2(j, u) for u in self._su2])
            states = states * self._parity_factor(parity)[:, None, None]
            for i, irrep in enumerate(self.irreps):
                if i in rows or int(round(2 * j)) % 2 != irrep.spinor:
                    continue
                projected = self._irrep_rows(i, states)
                if projected is None:
                    continue
                rows[i] = projected
                if irrep.kind == "c":           # time reversal gives the conjugate irrep
                    theta = time_reversal_matrix(j)
                    rows[self._partner(i)] = [theta @ v.conj() for v in projected]
            self._row_cache[key] = rows
        return self._row_cache[key]

    def _irrep_rows(self, i: int, states: np.ndarray) -> list[np.ndarray] | None:
        """Bases of the rows of irrep i in the representation ``states`` (None if it is absent)."""
        matrices, d = self._irrep_matrices[i], self.irreps[i].dim
        # Wigner projectors P_{r1} = (d/|G|) sum_g conj(D_{r1}(g)) U(g)
        p = d / len(states) * np.einsum("gr,gab->rab", matrices[:, :, 0].conj(), states)
        first = _range_basis(p[0])
        if not first.shape[1]:
            return None
        if self.irreps[i].kind == "a":
            first = self._time_even_basis(first, p, matrices)
        return [first] + [p[r] @ first for r in range(1, d)]

    def _time_even_basis(self, first, p, matrices) -> np.ndarray:
        """Basis of the first row in which time-even invariant operators are real (case "a")."""
        s = self._real_form(matrices)
        theta = time_reversal_matrix((p.shape[1] - 1) / 2)
        antilinear = sum(s[0, r].conj() * theta @ p[r].conj() for r in range(len(p)))
        return _fixed_basis(first, antilinear)

    @np.errstate(under="ignore")
    def adapted_basis(self, j_list, parity: int | None = None) -> AdaptedBasis:
        """Symmetry-adapted basis for states ordered as levels J (M = -J..J ascending).

        ``j_list`` is a sequence of J, or an object with ``.levels`` having ``.J`` (an ``Ion``).
        Any Hamiltonian invariant under the group is block diagonal in ``unitary()``, with
        identical blocks for the rows of one irrep. For Wigner case "a" the first-row basis
        is chosen such that time-even invariant operators give real blocks.

        ``parity`` of the states, +1 or -1, only affects the labels (see the module docstring).
        Default: (-1)^(n l) of the ion, +1 for a plain sequence of J.
        """
        js = _j_values(j_list)
        if parity is None:
            parity = -1 if getattr(j_list, "n", 0) * getattr(j_list, "l", 0) % 2 else 1
        local = {j: self._projected(j, parity) for j in set(js)}
        present = [i for i in range(len(self.irreps)) if any(i in rows for rows in local.values())]
        offsets = np.concatenate([[0], np.cumsum([int(round(2 * j)) + 1 for j in js])])
        blocks = []
        for i in present:
            irrep = self.irreps[i]
            partner = self._partner(i) if irrep.kind == "c" else i
            rows = {j: found[i] for j, found in local.items() if i in found}
            blocks.append(Block(irrep.label, _assemble(rows, js, offsets, irrep.dim),
                                irrep.dim * (1 if irrep.kind == "a" else 2), irrep.kind,
                                present.index(partner)))
        dim, total = int(offsets[-1]), sum(b.size * b.dim for b in blocks)
        if total != dim:
            raise RuntimeError(f"adapted basis spans {total} of {dim} states")
        return AdaptedBasis(blocks, dim)

    @np.errstate(under="ignore")
    def invariant_matrices(self, j_list, count: int = 5, seed: int = 0) -> list[np.ndarray]:
        """Generic Hermitian, time-even matrices invariant under the group (dense).

        Group averages of random matrices; they do not use the adapted basis.
        """
        js = _j_values(j_list)
        dim = sum(int(round(2 * j)) + 1 for j in js)
        _check_dense(dim)
        unitaries = [
            block_diagonal([wigner_d_su2(j, u) for j in js]) for u in self._su2
        ]
        theta = block_diagonal([time_reversal_matrix(j) for j in js])
        rng = np.random.default_rng(seed)
        out = []
        for _ in range(count):
            x = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
            x = x + x.conj().T
            h = sum(u @ (u @ x).conj().T for u in unitaries) / len(unitaries)
            h = h + theta @ (theta @ h.conj()).conj().T
            out.append((h + h.conj().T) / 4)
        return out

    def commutant_dimension(self, j_list, matrices=None) -> int:
        """Dimension of the commutant of the blocks of ``matrices`` (their direct sum).

        ``matrices`` are invariant, time-even Hermitian operators in the |J M> basis (default:
        five generic ones). Of two blocks that are time-reversal partners (complex conjugates,
        same levels) only one is taken. Raises RuntimeError if rounding makes the dimension
        ambiguous, ValueError if the matrices leave too many unknowns.
        """
        basis = self.adapted_basis(j_list)
        if matrices is None:
            matrices = self.invariant_matrices(j_list)
        keep = [i for i, b in enumerate(basis.blocks) if b.partner >= i]
        blocks = [basis.block_matrices(h) for h in matrices]
        return _commutant([block_diagonal([b[i] for i in keep]).toarray() for b in blocks])

    def is_minimal(self, j_list, matrices=None) -> bool:
        """True if no block can be split further or merged for ``matrices``.

        This holds when the commutant contains only one scalar per block, so that every block
        is irreducible and no two are equivalent. The one exception allowed: a Kramers block
        (case "b") of size 2 is a multiple of the identity (commutant dimension 4).

        Give at least four generic matrices. A Kramers block of size 4 is a 2 x 2 matrix of
        quaternions with one off-diagonal element. With the first matrix diagonal, the basis
        can be chosen so that this element is real in the second and complex in the third; only
        the fourth needs all quaternions. The commutant dimension is then 4, 2 and 1.

        The statement is about the family of matrices. A C6, C3h or C6h crystal field of
        rank <= 6 has one off-axial parameter, B^6_6; turning the axes to make it real gives
        D6 symmetry. For integer J the family with B66i = 0 therefore splits further: use
        ``PointGroup("D6")`` for it.
        """
        expected = sum(4 if b.kind == "b" and b.size == 2 else 1
                       for i, b in enumerate(self.adapted_basis(j_list).blocks) if b.partner >= i)
        return self.commutant_dimension(j_list, matrices) == expected


def _range_basis(projector: np.ndarray) -> np.ndarray:
    """Orthonormal basis of the image of a projector, from pivoted Gram-Schmidt (sparse)."""
    rank = int(round(np.trace(projector).real))
    return _gram_schmidt(projector, rank)


def _gram_schmidt(columns: np.ndarray, count: int) -> np.ndarray:
    """``count`` orthonormal vectors from the columns, largest residual first."""
    residual = columns.astype(complex).copy()
    basis = np.zeros((columns.shape[0], count), complex)
    for i in range(count):
        norms = np.linalg.norm(residual, axis=0)
        pick = int(np.flatnonzero(norms > norms.max() - 1e-8)[0])
        v = residual[:, pick] / norms[pick]
        v -= basis[:, :i] @ (basis[:, :i].conj().T @ v)       # reorthogonalise
        basis[:, i] = v / np.linalg.norm(v)
        residual -= np.outer(basis[:, i], basis[:, i].conj() @ residual)
    return basis


def _fixed_basis(w: np.ndarray, antilinear: np.ndarray) -> np.ndarray:
    """Orthonormal basis of span(w) fixed by the antiunitary v -> M conj(v), M M* = 1.

    w + Aw and i(w - Aw) are fixed and span the space; inner products of fixed vectors are
    real, so Gram-Schmidt keeps them fixed.
    """
    image = antilinear @ w.conj()
    candidates = np.hstack([w + image, 1j * (w - image)])
    return _gram_schmidt(candidates, w.shape[1])


def _assemble(local: dict, js: list, offsets: np.ndarray, d: int) -> list:
    """Block-diagonal (over levels) sparse isometries, one per irrep row."""
    out = []
    for r in range(d):
        rows, cols, data, column = [], [], [], 0
        for level, j in enumerate(js):
            if j not in local:
                continue
            v = local[j][r]
            a, b = np.nonzero(np.abs(v) > 1e-14)
            rows.append(a + offsets[level])
            cols.append(b + column)
            data.append(v[a, b])
            column += v.shape[1]
        out.append(sparse.csr_matrix(
            (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
            shape=(int(offsets[-1]), column)))
    return out


def _half_integer(j) -> float:
    if not (np.isfinite(j) and j >= 0 and abs(2 * j - round(2 * j)) < 1e-9):
        raise ValueError(f"J must be a non-negative integer or half-integer, not {j!r}")
    return round(2 * j) / 2


def _j_values(j_list) -> list[float]:
    """J of every level, from a sequence of J or an object with ``.levels``."""
    js = [_half_integer(getattr(x, "J", x)) for x in getattr(j_list, "levels", j_list)]
    if not js:
        raise ValueError("the list of J values is empty")
    return js


def _check_dense(dim: int) -> None:
    if dim > _MAX_DENSE:
        raise ValueError(f"{dim} states are too large for dense matrices (limit {_MAX_DENSE})")


def _commutant(matrices: list[np.ndarray]) -> int:
    """dim {T : [T, H] = 0 for all H}, for Hermitian H.

    T commutes with a generic combination G of the H, so it is block diagonal in the
    eigenspaces of G. The dimension is the number of zero singular values of T -> [T, H].
    """
    n = len(matrices[0])
    _check_dense(n)
    size = max(np.linalg.norm(h, 2) for h in matrices) or 1.0
    scaled = [h / size for h in matrices]     # one scale: the noise of a vanishing H stays small
    if any(np.abs(h - h.conj().T).max() > 1e-10 for h in scaled):
        raise ValueError("the matrices must be Hermitian")
    weights = np.random.default_rng(4).standard_normal(len(scaled))
    values, vectors = np.linalg.eigh(sum(w * h for w, h in zip(weights, scaled)))
    # a loose cluster only adds unknowns; a tight one could lose a solution to rounding
    clusters = np.split(np.arange(n), np.flatnonzero(np.diff(values) > 1e-4) + 1)
    unknowns = sum(len(c) ** 2 for c in clusters)
    if unknowns > 3000 or 2 * n * unknowns * len(scaled) > 1e7:
        raise ValueError(f"commutant problem too large: {unknowns} unknowns for {n} states; "
                         "the matrices have (nearly) degenerate eigenvalues in common")
    pairs = np.array([(p, q) for c in clusters for p in c for q in c])
    a = sparse.vstack([_commutator_equations(vectors.conj().T @ h @ vectors, pairs)
                       for h in scaled], format="csr")
    return _nullity(a)


def _commutator_equations(k: np.ndarray, pairs: np.ndarray) -> sparse.csr_matrix:
    """Matrix of T -> T k - k T for T = sum_u t_u |p_u><q_u|, (p_u, q_u) = pairs[u]."""
    n, (p, q) = len(k), pairs.T
    unknown = np.repeat(np.arange(len(pairs)), n)
    j = np.tile(np.arange(n), len(pairs))
    # the unit matrix at (p, q) gives +k[q, j] in row p and -k[i, p] in column q
    rows = np.concatenate([np.repeat(p, n) * n + j, j * n + np.repeat(q, n)])
    data = np.concatenate([k[q].ravel(), -k[:, p].T.ravel()])
    return sparse.csr_matrix((data, (rows, np.concatenate([unknown, unknown]))),
                             shape=(n * n, len(pairs)))


def _nullity(a: sparse.csr_matrix) -> int:
    """Number of zero singular values of a matrix with entries of order one.

    The eigenvalues of A^+ A are squares, so rounding hides singular values below about 1e-8.
    They only select candidates V; the singular values of A V then resolve about 1e-13.
    """
    values, vectors = np.linalg.eigh((a.conj().T @ a).toarray())
    candidates = vectors[:, values < 1e-8]
    if a.shape[0] * candidates.shape[1] > 2e7:
        raise ValueError(f"commutant problem too large: dimension up to {candidates.shape[1]}")
    singular = np.linalg.svd(a @ candidates, compute_uv=False)
    unclear = singular[(singular > 1e-11) & (singular < 1e-9)]
    if unclear.size:
        raise RuntimeError(f"the commutant dimension is ambiguous: relative singular value "
                           f"{unclear[0]:.1e} is neither zero nor clearly different from it")
    return int(np.sum(singular <= 1e-11))


__all__ = ["PointGroup", "Irrep", "Block", "AdaptedBasis", "HERMANN_MAUGUIN", "canonical_name",
           "param_name", "parse_param"]
