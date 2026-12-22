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

Improper operations act on the states of one l^n configuration through their rotation part
only (the states share one parity), and on a rank-k field with an extra factor (-1)^k.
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
    "D3h": "-6m2", "D6h": "6/mmm", "T": "23", "Th": "m-3", "O": "432", "Td": "-43m",
    "Oh": "m-3m",
}
_ALIASES = {
    "s2": "Ci", "c1h": "Cs", "c1v": "Cs", "s6": "C3i", "v": "D2", "vh": "D2h", "vd": "D2d",
    "2mm": "C2v", "-4m2": "D2d", "-62m": "D3h", "m3": "Th", "m3m": "Oh",
}
_CUBIC = ("T", "Th", "O", "Td", "Oh")
_BETHE = {"A1": 1, "A2": 2, "E": 3, "T1": 4, "T2": 5, "E1/2": 6, "E5/2": 7, "F3/2": 8}


def canonical_name(name: str) -> str:
    """Schoenflies name from a Schoenflies (any case) or Hermann-Mauguin name."""
    key = name.strip().replace(" ", "").lower()
    for schoenflies, hm in HERMANN_MAUGUIN.items():
        if key in (schoenflies.lower(), hm):
            return schoenflies
    if key in _ALIASES:
        return _ALIASES[key]
    raise ValueError(f"unknown point group {name!r}")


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
        "D2d": ([s4, mirror(y) if setting == "mirror" else rot(2, x)], 0, 1),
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
        self.hm = HERMANN_MAUGUIN[self.name]
        self.setting = setting
        gens, self._principal, self._secondary = _generators(self.name, setting)
        self.generators = gens
        self.operations = np.array(
            _closure(gens, np.eye(3), np.matmul, lambda a: _key(a))
        )
        self.order = len(self.operations)
        self._build_double_group()

    def __repr__(self) -> str:
        setting = f", setting={self.setting!r}" if self.setting else ""
        return f"PointGroup({self.name!r}{setting})"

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

    def multiplicities(self, j: float) -> dict[str, int]:
        """How often each irrep occurs in the multiplet J (rotation parts only)."""
        chi = self._multiplet_character(j)
        counts = {i.label: int(round(np.vdot(i.characters, chi).real / len(chi)))
                  for i in self.irreps}
        return {label: n for label, n in counts.items() if n}

    def level_irreps(self, j: float) -> list[tuple[str, int, int]]:
        """(irrep, number of Stark levels, degeneracy of each) for the multiplet J.

        Conjugate pairs joined by time reversal are written "1E+2E" and counted once.
        """
        counts = self.multiplicities(j)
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

    def adapted_basis(self, j_list) -> AdaptedBasis:
        """Symmetry-adapted basis for states ordered as levels J (M = -J..J ascending).

        ``j_list`` is a sequence of J, or an object with ``.levels`` having ``.J``. Any
        Hamiltonian invariant under the group is block diagonal in ``unitary()``, with
        identical blocks for the rows of one irrep. For Wigner case "a" the first-row basis
        is chosen such that time-even invariant operators give real blocks.
        """
        js = [float(level.J) for level in j_list.levels] if hasattr(j_list, "levels") else [
            float(j) for j in j_list]
        offsets = np.concatenate([[0], np.cumsum([int(round(2 * j)) + 1 for j in js])])
        dim = int(offsets[-1])
        distinct = sorted(set(js))
        states = {j: np.array([wigner_d_su2(j, u) for u in self._su2]) for j in distinct}
        order = len(self._su2)

        blocks: list[Block] = []
        done: set[int] = set()
        for i, irrep in enumerate(self.irreps):
            if i in done:
                continue
            d_mu = self._irrep_matrices[i]
            d, kind = irrep.dim, irrep.kind
            s = self._real_form(d_mu) if kind == "a" else None
            local = {}
            for j in distinct:
                if int(round(2 * j)) % 2 != irrep.spinor:
                    continue
                # Wigner projectors P_{r1} = (d/|G|) sum_g conj(D_{r1}(g)) U(g)
                p = d / order * np.einsum("gr,gab->rab", d_mu[:, :, 0].conj(), states[j])
                w = _range_basis(p[0])
                if not w.shape[1]:
                    continue
                if kind == "a":
                    theta = time_reversal_matrix(j)
                    antilinear = sum(s[0, r].conj() * theta @ p[r].conj() for r in range(d))
                    w = _fixed_basis(w, antilinear)
                local[j] = [w] + [p[r] @ w for r in range(1, d)]
            if not local:
                continue
            index = len(blocks)
            degeneracy = d * (1 if kind == "a" else 2)
            partner = index + 1 if kind == "c" else index
            blocks.append(Block(irrep.label, _assemble(local, js, offsets, d), degeneracy,
                                kind, partner))
            if kind == "c":
                p_index = self._partner(i)
                done.add(p_index)
                image = {j: [time_reversal_matrix(j) @ v.conj() for v in rows]
                         for j, rows in local.items()}
                blocks.append(Block(self.irreps[p_index].label,
                                    _assemble(image, js, offsets, d), degeneracy, kind, index))
        total = sum(b.size * b.dim for b in blocks)
        if total != dim:
            raise RuntimeError(f"adapted basis spans {total} of {dim} states")
        return AdaptedBasis(blocks, dim)

    def invariant_matrices(self, j_list, count: int = 5, seed: int = 0) -> list[np.ndarray]:
        """Generic Hermitian, time-even matrices invariant under the group (dense; dim <~ 1000).

        Group averages of random matrices; they do not use the adapted basis.
        """
        js = [float(level.J) for level in j_list.levels] if hasattr(j_list, "levels") else [
            float(j) for j in j_list]
        dim = sum(int(round(2 * j)) + 1 for j in js)
        unitaries = [
            sparse.block_diag([wigner_d_su2(j, u) for j in js], format="csr") for u in self._su2
        ]
        theta = sparse.block_diag([time_reversal_matrix(j) for j in js], format="csr")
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
        same levels) only one is taken.
        """
        basis = self.adapted_basis(j_list)
        if matrices is None:
            matrices = self.invariant_matrices(j_list)
        keep = [i for i, b in enumerate(basis.blocks) if b.partner >= i]
        blocks = [basis.block_matrices(h) for h in matrices]
        return _commutant([sparse.block_diag([b[i] for i in keep]).toarray() for b in blocks])

    def is_minimal(self, j_list, matrices=None) -> bool:
        """True if no block can be split further or merged for ``matrices``.

        This holds when the commutant contains only one scalar per block, so that every block
        is irreducible and no two are equivalent. The one exception allowed: a Kramers block
        (case "b") of size 2 is a multiple of the identity (commutant dimension 4). Give at
        least four independent matrices; two quaternion-Hermitian matrices can share an
        accidental real form.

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


def _commutant(matrices: list[np.ndarray]) -> int:
    """dim {T : [T, H] = 0 for all H}. T is block diagonal in the eigenspaces of the first H."""
    scaled = [h / max(np.abs(h).max(), 1e-300) for h in matrices]
    values, vectors = np.linalg.eigh(scaled[0])
    n = len(values)
    breaks = np.flatnonzero(np.diff(values) > 1e-9) + 1
    clusters = np.split(np.arange(n), breaks)
    pairs = [(p, q) for c in clusters for p in c for q in c]
    index = np.array(pairs)
    p, q = index[:, 0], index[:, 1]
    unknown = np.repeat(np.arange(len(pairs)), n)
    j = np.tile(np.arange(n), len(pairs))
    equations = []
    for h in scaled:
        k = vectors.conj().T @ h @ vectors
        # (T k - k T)[i, j] for T the unit matrix at (p, q): +k[q, j] in row p, -k[i, p] in col q
        rows = np.concatenate([np.repeat(p, n) * n + j, j * n + np.repeat(q, n)])
        data = np.concatenate([k[q].ravel(), -k[:, p].T.ravel()])
        cols = np.concatenate([unknown, unknown])
        equations.append(sparse.csr_matrix((data, (rows, cols)), shape=(n * n, len(pairs))))
    a = sparse.vstack(equations)
    gram = (a.conj().T @ a).toarray()
    eigenvalues = np.linalg.eigvalsh(gram)
    return int(np.sum(eigenvalues < 1e-12 * max(eigenvalues.max(), 1.0)))


__all__ = ["PointGroup", "Irrep", "Block", "AdaptedBasis", "HERMANN_MAUGUIN", "canonical_name",
           "param_name", "parse_param"]
