# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Open-shell ions: basis states and operator matrices.

An :class:`Ion` holds the states |alpha S L J M> of an l^n shell, or of one term or one multiplet of
it, and returns the matrices of free-ion operators, one-electron tensors and angular momenta as
sparse arrays. Everything is computed from :class:`starkfield.shell.Shell`.

The arrays of the returned matrices are read-only, because they are cached: call ``.copy()`` before
changing entries.
"""
from __future__ import annotations

import re
from copy import copy
from functools import lru_cache
from math import sqrt

import numpy as np
from scipy import sparse

from .angular import wigner3j
from .constants import G_S
from .shell import Level, Shell

__all__ = ["Ion", "ion_name", "electron_configuration", "SUPPORTED_IONS"]

# Electrons in the open shell = Z - (closed-shell core) - charge.
# {shell: (l, core, {element: (Z, charges)})}. Only ions whose ground configuration is l^n.
_IONS = {
    "4f": (3, 54, {
        "La": (57, (3,)), "Ce": (58, (3, 4)), "Pr": (59, (3, 4)), "Nd": (60, (2, 3, 4)),
        "Pm": (61, (2, 3)), "Sm": (62, (2, 3)), "Eu": (63, (2, 3)), "Gd": (64, (3,)),
        "Tb": (65, (3, 4)), "Dy": (66, (2, 3, 4)), "Ho": (67, (2, 3)), "Er": (68, (2, 3)),
        "Tm": (69, (2, 3)), "Yb": (70, (2, 3)), "Lu": (71, (3,))}),
    "5f": (3, 86, {
        "Ac": (89, (3,)), "Th": (90, (4,)), "Pa": (91, (4, 5)), "U": (92, (3, 4, 5, 6)),
        "Np": (93, (3, 4, 5, 6, 7)), "Pu": (94, (3, 4, 5, 6, 7)), "Am": (95, (2, 3, 4, 5, 6)),
        "Cm": (96, (3, 4)), "Bk": (97, (3, 4)), "Cf": (98, (2, 3, 4)), "Es": (99, (2, 3)),
        "Fm": (100, (2, 3)), "Md": (101, (2, 3)), "No": (102, (2, 3)), "Lr": (103, (3,))}),
    "3d": (2, 18, {
        "Sc": (21, (2, 3)), "Ti": (22, (2, 3, 4)), "V": (23, (2, 3, 4, 5)),
        "Cr": (24, (2, 3, 4, 5, 6)), "Mn": (25, (2, 3, 4, 5, 6, 7)), "Fe": (26, (2, 3, 4, 5, 6)),
        "Co": (27, (2, 3, 4)), "Ni": (28, (2, 3, 4)), "Cu": (29, (2, 3)), "Zn": (30, (2,))}),
    "4d": (2, 36, {
        "Y": (39, (3,)), "Zr": (40, (2, 3, 4)), "Nb": (41, (3, 4, 5)), "Mo": (42, (2, 3, 4, 5, 6)),
        "Tc": (43, (3, 4, 5, 6, 7)), "Ru": (44, (2, 3, 4, 5, 6)), "Rh": (45, (2, 3, 4)),
        "Pd": (46, (2, 3, 4)), "Ag": (47, (2, 3)), "Cd": (48, (2,))}),
    "5d": (2, 68, {
        "Hf": (72, (3, 4)), "Ta": (73, (3, 4, 5)), "W": (74, (2, 3, 4, 5, 6)),
        "Re": (75, (3, 4, 5, 6, 7)), "Os": (76, (2, 3, 4, 5, 6, 7)), "Ir": (77, (3, 4, 5, 6)),
        "Pt": (78, (2, 3, 4)), "Au": (79, (2, 3)), "Hg": (80, (2,))}),
}
_CONFIGURATIONS = {f"{element}{charge}+": (shell, l, z - core - charge)
                   for shell, (l, core, elements) in _IONS.items()
                   for element, (z, charges) in elements.items() for charge in charges}
#: Names accepted by :class:`Ion`.
SUPPORTED_IONS = tuple(_CONFIGURATIONS)


def ion_name(name: str) -> str:
    """Canonical spelling of an ion: element and charge, as in ``"Er3+"``.

    Text that is not an element with a charge is returned unchanged, for the caller to reject.

    >>> ion_name(" er+3 ")
    'Er3+'
    """
    match = re.fullmatch(r"([A-Za-z]{1,2})(?:(\d)\+|\+(\d))", name.strip())
    return f"{match[1].capitalize()}{match[2] or match[3]}+" if match else name


def _meant(name: str) -> str | None:
    """The known ion that an unknown spelling such as "Er(III)" or "er" probably means."""
    text = name.translate(str.maketrans("²³⁴⁺", "234+", " ^_()"))
    for written, plain in (("IV", "4+"), ("III", "3+"), ("II", "2+"), ("+++", "3+"), ("++", "2+")):
        text = text.replace(written, plain)
    match = re.fullmatch(r"([A-Za-z]{1,2})(\d)?\+?", text)
    guess = f"{match[1].capitalize()}{match[2] or 3}+" if match else None
    return guess if guess in _CONFIGURATIONS else None


def electron_configuration(name: str) -> tuple[str, int, int]:
    """(shell, l, n) of an ion.

    >>> electron_configuration("Er3+")
    ('4f', 3, 11)
    """
    key = ion_name(name)
    if key not in _CONFIGURATIONS:
        if meant := _meant(name):
            raise ValueError(f"unknown ion {name!r}. Did you mean {meant!r}? Write element and "
                             "charge, as in 'Er3+'")
        raise ValueError(f"unknown ion {name!r}. Write it as 'Er3+', or use Ion.shell(l, n); "
                         f"known ions: {', '.join(SUPPORTED_IONS)}")
    return _CONFIGURATIONS[key]


@lru_cache(maxsize=None)
def _shared_shell(l: int, n: int) -> Shell:
    """One Shell per configuration, so that several ions share the coupled matrices."""
    return Shell(l, n)


def _frozen(matrix: sparse.csr_matrix) -> sparse.csr_matrix:
    """Make the arrays of a matrix read-only; indices are sorted first, as scipy cannot later."""
    matrix.sum_duplicates()
    for array in (matrix.data, matrix.indices, matrix.indptr):
        array.flags.writeable = False
    return matrix


class Ion:
    """States and operators of an ion with an open l^n shell.

    Parameters
    ----------
    name : e.g. ``"Er3+"``, ``"U4+"``, ``"Cr3+"``. Use :meth:`Ion.shell` for any other l^n.
    basis : ``"full"`` for all states of l^n; ``"term"`` for one S L term, so J-mixing inside the
        term is kept; ``"multiplet"`` for one S L J level (the Stevens operator-equivalent method).
        A fit takes "full": one level has no mixing with the others, which changes parameters, g
        values and susceptibility, most of all for Ce3+, Sm3+ and Eu3+.
    multiplet : level for ``basis="multiplet"`` (``"4I13/2"``, ``"2H(2)11/2"``) or term for
        ``basis="term"`` (``"4I"``). Default: the Hund ground level or term.

    Attributes
    ----------
    l, n, dim : shell and number of states in the basis.
    levels : tuple of :class:`~starkfield.shell.Level` in the basis (``index`` refers to the shell).
    level_index : for each state, the position of its level in ``levels``.
    J, M : arrays with the quantum numbers of each state; M ascends within a level.
    labels : list with the level label of each state.
    configuration : the underlying :class:`~starkfield.shell.Shell`.

    In the truncated bases the operators are projected: products of operator matrices then differ
    from the matrix of the product.

    >>> er = Ion("Er3+")
    >>> er.dim, er.levels[0].label, len(er.levels)
    (364, '4S3/2', 41)
    >>> Ion("Er3+", basis="multiplet", multiplet="4I13/2").dim
    14
    """

    def __init__(self, name: str, basis: str = "full", multiplet: str | None = None):
        shell, l, n = electron_configuration(name)
        self._setup(ion_name(name), shell, l, n, basis, multiplet)

    @classmethod
    def shell(cls, l: int, n: int, basis: str = "full", multiplet: str | None = None) -> Ion:
        """Ion with n electrons in an l shell, e.g. ``Ion.shell(2, 3)`` for any d^3 ion."""
        ion = cls.__new__(cls)
        n = _shared_shell(l, n).n               # checks l and n; 3.0 becomes 3
        ion._setup(f"{'spdf'[l]}{n}", "spdf"[l], l, n, basis, multiplet)
        return ion

    def _setup(self, name, shell_name, l, n, basis, multiplet):
        self.name, self.shell_name, self.l, self.n, self.basis = name, shell_name, l, n, basis
        self.configuration = _shared_shell(l, n)
        table = self.configuration
        if basis == "full":
            if multiplet is not None:
                raise ValueError("multiplet is only used with basis='term' or 'multiplet'")
            self.levels = table.levels
        elif basis == "term":
            term = table.ground.term if multiplet is None else table.find_term(multiplet)
            self.levels = tuple(lev for lev in table.levels if lev.term is term)
        elif basis == "multiplet":
            self.levels = (table.ground if multiplet is None else table.find_level(multiplet),)
        else:
            raise ValueError(f"basis must be 'full', 'term' or 'multiplet', not {basis!r}")
        sizes = np.array([lev.degeneracy for lev in self.levels])
        self._start = np.concatenate([[0], np.cumsum(sizes)])
        self._pick = np.array([lev.index for lev in self.levels])
        self._level_j = np.array([lev.J for lev in self.levels])
        self.dim = int(self._start[-1])
        self.level_index = np.repeat(np.arange(len(sizes)), sizes)
        self.J = self._level_j[self.level_index]
        self.M = np.concatenate([np.arange(size) - lev.J for size, lev in zip(sizes, self.levels)])
        self.labels = [self.levels[i].label for i in self.level_index]
        self._cache: dict[tuple, sparse.csr_matrix] = {}

    def __repr__(self) -> str:
        return (f"Ion({self.name}, {self.shell_name}^{self.n}, basis={self.basis!r}, "
                f"{len(self.levels)} levels, {self.dim} states)")

    # ------------------------------------------------------------ levels
    @property
    def ground(self) -> Level:
        """Hund ground level of the shell."""
        return self.configuration.ground

    def _level(self, level: str | Level | None) -> Level:
        if level is None:
            return self.levels[0] if self.basis == "multiplet" else self.ground
        if not isinstance(level, Level):
            return self.configuration.find_level(level)
        if level not in self.configuration.levels:
            raise ValueError(f"{level.label} is not a level of {self.name} "
                             f"({self.shell_name}^{self.n})")
        return level

    def states_of(self, level: str | Level | None = None) -> slice:
        """Slice of the basis states that belong to a level (default: ground level)."""
        wanted = self._level(level)
        for i, lev in enumerate(self.levels):
            if lev == wanted:
                return slice(int(self._start[i]), int(self._start[i + 1]))
        raise ValueError(f"{wanted.label} is not in the {self.basis} basis of {self.name}")

    # ------------------------------------------------------------ operators
    def _expand(self, reduced: np.ndarray, rank: int, q: int, scalar: bool = False):
        """Matrix of component q from reduced elements (Wigner-Eckart), as real CSR."""
        block = reduced[np.ix_(self._pick, self._pick)]
        rows, cols, values = [], [], []
        by_j = {j: np.flatnonzero(self._level_j == j) for j in dict.fromkeys(self._level_j)}
        for j, bra in by_j.items():
            m = np.arange(round(2 * j) + 1) - j
            for j_p, ket in by_j.items():
                if scalar and j != j_p or abs(j - j_p) > rank or j + j_p < rank:
                    continue
                part = block[np.ix_(bra, ket)]
                a, b = np.nonzero(part)
                keep = np.flatnonzero(np.abs(m - q) <= j_p)
                if len(a) == 0 or len(keep) == 0:
                    continue
                if scalar:
                    factor = np.ones(len(keep))
                else:
                    factor = np.array([(-1) ** round(j - x) * wigner3j(j, rank, j_p, -x, q, x - q)
                                       for x in m[keep]])
                rows.append((self._start[bra[a]][:, None] + keep).ravel())
                cols.append((self._start[ket[b]][:, None]
                             + np.round(m[keep] - q + j_p).astype(int)).ravel())
                values.append((part[a, b][:, None] * factor).ravel())
        if not rows:
            return sparse.csr_matrix((self.dim, self.dim))
        out = sparse.csr_matrix((np.concatenate(values),
                                 (np.concatenate(rows), np.concatenate(cols))),
                                shape=(self.dim, self.dim))
        out.eliminate_zeros()
        return out

    def _cached(self, key: tuple, build) -> sparse.csr_matrix:
        """A new matrix object on the cached read-only arrays: cheap, and changes stay in it."""
        if key not in self._cache:
            self._cache.setdefault(key, _frozen(build()))
        return copy(self._cache[key])

    def _tensor(self, kind: str, *rank: int, q: int):
        order = 1 if kind in "LS" else rank[-1]
        if q != round(q) or abs(q) > order:
            raise ValueError(f"component {q} does not exist for rank {order}")
        return self._cached((kind, *rank, q), lambda: self._expand(
            self.configuration.reduced(kind, *rank), order, int(q)))

    def C(self, k: int, q: int) -> sparse.csr_matrix:
        """sum_i C^k_q(i), C^k_q = sqrt(4 pi/(2k+1)) Y_kq, k even. Real CSR."""
        return self._tensor("C", k, q=q)

    def U(self, k: int, q: int) -> sparse.csr_matrix:
        """Unit tensor sum_i u^k_q(i) with <l||u^k||l> = 1, k = 0 ... 2l. Real CSR."""
        return self._tensor("U", k, q=q)

    def W(self, kappa: int, k: int, K: int, Q: int) -> sparse.csr_matrix:
        """One-body double tensor sum_i w^(kappa k)K_Q(i), spin rank kappa and orbital rank k.

        w^(kappa k)K_Q = sum_{mu q} <kappa mu k q|K Q> w^(kappa k)_{mu q}, with Judd's normalisation
        <s l||w^(kappa k)||s l> = sqrt((2 kappa + 1)(2 k + 1)). In terms of the one-electron
        operators, sum_i s_mu u^k_q = sqrt(1 / (2 (2k + 1))) w^(1 k)_{mu q}. Real CSR.
        """
        return self._tensor("W", kappa, k, K, q=Q)

    def operator(self, name: str) -> sparse.csr_matrix:
        """Operator that multiplies the free-ion parameter ``name``, or an angular momentum component.

        ``name`` is one of ``Shell.scalar_names`` (``F2 F4 F6 zeta alpha beta gamma T2 ... M0 ...
        P2 ... E0``; see :meth:`starkfield.shell.Shell.scalar`) or ``Lx Ly Lz Sx Sy Sz Jx Jy Jz``.
        CSR, real except for the y components. The arrays are read-only (see the module docstring).

        >>> Ion("Yb3+").operator("zeta").diagonal()[[0, -1]]
        array([ 2. , -1.5])
        """
        if len(name) == 2 and name[0] in "LSJ" and name[1] in "xyz":
            return self._cached((name,), lambda: self._cartesian(*name))
        return self._cached((name,), lambda: self._expand(
            self.configuration.scalar(name), 0, 0, scalar=True))

    def _cartesian(self, vector: str, axis: str):
        if vector == "J":
            return self.operator("L" + axis) + self.operator("S" + axis)
        if axis == "z":
            return self._tensor(vector, q=0)
        plus, minus = self._tensor(vector, q=1), self._tensor(vector, q=-1)
        return (minus - plus) / sqrt(2) if axis == "x" else 1j / sqrt(2) * (minus + plus)

    # ------------------------------------------------------------ single-level quantities
    def lande_g(self, level: str | Level | None = None) -> float:
        """Lande factor g_J of a pure S L J level, with g_s = 2.0023; nan for J = 0.

        g_J = 1 + (g_s - 1) [J(J+1) + S(S+1) - L(L+1)] / (2 J(J+1)).
        """
        lev = self._level(level)
        jj = lev.J * (lev.J + 1)
        if jj == 0:
            return float("nan")
        return 1 + (G_S - 1) * (jj + lev.S * (lev.S + 1) - lev.L * (lev.L + 1)) / (2 * jj)

    def stevens_factors(self, level: str | Level | None = None) -> dict[int, float]:
        """Stevens multiplicative factors {2: alpha_J, 4: beta_J, 6: gamma_J} of a pure level.

        Defined by lambda_k theta_k O_k^0 = C^k_0 inside the level, with lambda = 1/2, 1/8, 1/16 and
        O_k^0 in the usual form (O_2^0 = 3 Jz^2 - J(J+1), ...). Stevens, Proc. Phys. Soc. A 65, 209
        (1952), 10.1088/0370-1298/65/3/308; Hutchings, Solid State Phys. 16, 227 (1964),
        10.1016/S0081-1947(08)60517-2. d shells have k = 2, 4 only. Zero when 2J < k.

        >>> round(Ion("Yb3+").stevens_factors()[2] * 63, 12)
        2.0
        """
        lev = self._level(level)
        j, out = lev.J, {}
        for k in range(2, 2 * self.l + 1, 2):
            out[k] = 0.0
            if 2 * j < k:
                continue
            # O_k^0 at M = J: J (2J-1), J (2J-1)(2J-2)(2J-3), J (2J-1)...(2J-5) / 2
            stretched = j * np.prod([2 * j - i for i in range(1, k)]) / (2 if k == 6 else 1)
            element = (self.configuration.reduced("C", k)[lev.index, lev.index]
                       * wigner3j(j, k, j, -j, 0, j))
            out[k] = float(element * {2: 2, 4: 8, 6: 16}[k] / stretched)
        return out
