# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Terms, levels and reduced matrix elements of any l^n shell with l = 1, 2, 3.

The term-level tables in ``data/shell_<l><n>.npz`` are computed from Slater determinants by
``tools/build_tables.py``, which documents the method, the labels of repeated terms, the term signs
and the literature input for the magnetic and three-body operators. This module couples them to
|alpha S L J>. Shells more than half full use the table of the conjugate shell l^(4l+2-n) with the
sign rules described in :class:`Shell`.

Reduced matrix elements follow Edmonds:
<J M|T^K_Q|J' M'> = (-1)^(J-M) (J K J'; -M Q M') <J||T^K||J'>, with S coupled before L in |S L J>.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from math import comb, sqrt
from numbers import Real

import numpy as np

from .angular import wigner3j, wigner6j, wigner9j

__all__ = ["Term", "Level", "Shell", "L_LETTERS", "SHELL_LETTERS", "reduced_c"]

L_LETTERS = "SPDFGHIKLMNOQRTUV"
SHELL_LETTERS = "spdf"

_THREE_BODY = ("T2", "T2p", "T3", "T4", "T6", "T7", "T8",
               "T11", "T12", "T14", "T15", "T16", "T17", "T18", "T19")
# Racah's e3 = sum_k _E3[k] f_k (F_k = F^k / D_k, D = 225, 1089, 184041/25; see tools/build_tables.py)
_E3 = {2: 11 / 42 * 225, 4: 4 / 77 * 1089, 6: -7 / 462 * 184041 / 25}
_MAGNETIC = ("M0", "M2", "M4", "P2", "P4", "P6",
             "M0_soo", "M2_soo", "M4_soo", "M0_ss", "M2_ss", "M4_ss",
             "M0_cw", "M2_cw", "M4_cw", "P2_cw", "P4_cw", "P6_cw")
_PUBLISH = threading.Lock()               # guards the array caches, which ions of all threads share


def _half(x: float) -> str:
    """'4' or '15/2'."""
    return str(round(x)) if float(x).is_integer() else f"{round(2 * x)}/2"


@dataclass(frozen=True)
class Term:
    """A Russell-Saunders term alpha S L of l^n."""

    S: float
    L: int
    label: str                 #: Nielson-Koster style, e.g. ``"4I"`` or ``"2H2"``
    index: int                 #: position in ``Shell.terms``
    seniority: int
    W: tuple[int, ...]         #: SO(2l+1) irrep
    U: tuple[int, ...]         #: G2 irrep (empty unless l = 3)


@dataclass(frozen=True)
class Level:
    """A level alpha S L J. ``label`` is e.g. ``"4I15/2"`` or, for repeated terms, ``"2H(2)11/2"``."""

    S: float
    L: int
    J: float
    label: str
    index: int                 #: position in ``Shell.levels``
    term: Term

    @property
    def degeneracy(self) -> int:
        """2J + 1."""
        return round(2 * self.J) + 1


def reduced_c(l: int, k: int) -> float:
    """One-electron <l||C^k||l> = (-1)^l (2l + 1) (l k l; 0 0 0)."""
    return (-1) ** l * (2 * l + 1) * wigner3j(l, k, l, 0, 0, 0)


@lru_cache(maxsize=None)
def _load(l: int, n: int) -> dict:
    """Term table of l^n, n <= 2l + 1, with the full (symmetrised) operator matrices."""
    name = f"shell_{SHELL_LETTERS[l]}{n}.npz"
    with (files(__package__) / "data" / name).open("rb") as handle:
        with np.load(handle) as data:
            raw = {key: data[key] for key in data.files}
    two_s, big_l = raw["two_s"].astype(int), raw["big_l"].astype(int)
    parity = 1 - 2 * (((two_s[:, None] - two_s) // 2 + big_l[:, None] - big_l) % 2)
    ops, start = {}, 0
    for key, count in zip(raw["names"], raw["counts"]):
        i, j, x = (raw[c][start:start + count] for c in ("rows", "cols", "values"))
        start += count
        matrix = np.zeros((len(two_s),) * 2)
        matrix[j, i] = x if key[0] in "FT" else parity[j, i] * x
        matrix[i, j] = x
        ops[str(key)] = matrix
    for array in (*raw.values(), *ops.values()):
        array.flags.writeable = False
    raw["ops"] = ops
    return raw


def _stored_cfp(l: int, n: int) -> np.ndarray:
    """Fractional parentage matrix of l^n, 1 <= n <= 2l + 1, from the table."""
    raw = _load(l, n)
    out = np.zeros((len(raw["two_s"]), len(_load(l, n - 1)["two_s"])))
    out[raw["cfp_rows"], raw["cfp_cols"]] = raw["cfp_values"]
    return out


def _published(cache: dict, key: tuple, array: np.ndarray) -> np.ndarray:
    """Freeze, then share: no thread can ever see a cached array that is still writeable."""
    array.flags.writeable = False
    with _PUBLISH:
        return cache.setdefault(key, array)


class Shell:
    """The configuration l^n: terms, levels and reduced matrix elements in |alpha S L J>.

    Parameters
    ----------
    l : 1 (p), 2 (d) or 3 (f).
    n : number of electrons, an integer from 0 to 4l + 2.

    Attributes
    ----------
    terms, levels : tuples of :class:`Term` and :class:`Level`. Terms are sorted by falling S, then
        rising L, seniority, (W), (U); levels by term, then rising J.
    dim : number of states, binomial(4l + 2, n).

    For n > 2l + 1 the table of the conjugate shell is used. Then zeta, C^k and the orthogonal
    three-body operators change sign and a tensor w^(kappa k) takes (-1)^(kappa + k + 1); F^k,
    alpha, beta, gamma, M^k and P^k stay. T2, which is not orthogonal, becomes
    -t2 + 10 e3 / (70 sqrt 2), as in the Crosswhite tables, so that printed T2 values can be used.
    The F^k operators then differ from sum_{i<j} C^k.C^k of the n electrons by a constant, which
    only moves the barycentre E0.

    >>> s = Shell(3, 11)
    >>> len(s.terms), len(s.levels), s.dim, s.ground.label
    (17, 41, 364, '4I15/2')
    """

    def __init__(self, l: int, n: int):
        if l not in (1, 2, 3):
            raise ValueError("l must be 1, 2 or 3")
        if not (isinstance(n, Real) and float(n).is_integer()):
            raise ValueError(f"the number of electrons must be an integer, not {n!r}")
        if not 0 <= n <= 4 * l + 2:
            raise ValueError(f"n must be between 0 and {4 * l + 2} for l = {l}")
        self.l, self.n = l, int(n)
        self.conjugate = self.n > 2 * l + 1
        self._table = _load(l, 4 * l + 2 - self.n if self.conjugate else self.n)
        self.terms = self._make_terms()
        self.levels = self._make_levels()
        self.dim = comb(4 * l + 2, self.n)
        self._cache: dict[tuple, np.ndarray] = {}
        self._groups = self._group_terms()

    def __repr__(self) -> str:
        return f"Shell({SHELL_LETTERS[self.l]}^{self.n}: {len(self.terms)} terms, {self.dim} states)"

    # ------------------------------------------------------------ basis
    def _make_terms(self) -> tuple[Term, ...]:
        t = self._table
        pairs = [(int(s), int(big_l)) for s, big_l in zip(t["two_s"], t["big_l"])]
        out = []
        for i, (two_s, big_l) in enumerate(pairs):
            repeated = pairs.count((two_s, big_l)) > 1
            number = str(pairs[:i + 1].count((two_s, big_l))) if repeated else ""
            out.append(Term(two_s / 2, big_l, f"{two_s + 1}{L_LETTERS[big_l]}{number}", i,
                            int(t["seniority"][i]), tuple(int(x) for x in t["w"][i]),
                            tuple(int(x) for x in t["u"][i])))
        return tuple(out)

    def _make_levels(self) -> tuple[Level, ...]:
        out = []
        for term in self.terms:
            number = term.label[2:]
            stem = term.label[:2] + (f"({number})" if number else "")
            for two_j in range(round(2 * abs(term.S - term.L)), round(2 * (term.S + term.L)) + 1, 2):
                out.append(Level(term.S, term.L, two_j / 2, stem + _half(two_j / 2), len(out), term))
        return tuple(out)

    def _group_terms(self) -> dict[tuple[float, int], tuple[np.ndarray, dict[float, np.ndarray]]]:
        """{(S, L): (term indices, {J: level indices})}: terms of equal S L share all 9j symbols."""
        out = {}
        for sl in dict.fromkeys((t.S, t.L) for t in self.terms):
            members = np.array([t.index for t in self.terms if (t.S, t.L) == sl])
            by_j: dict[float, list[int]] = {}
            for lev in self.levels:
                if (lev.S, lev.L) == sl:
                    by_j.setdefault(lev.J, []).append(lev.index)
            out[sl] = (members, {j: np.array(idx) for j, idx in by_j.items()})
        return out

    @property
    def ground(self) -> Level:
        """Hund's-rule ground level (maximum S, then L; J = |L - S| up to less than half filling)."""
        term = max(self.terms, key=lambda t: (t.S, t.L))
        members = [lev for lev in self.levels if lev.term is term]
        return members[-1] if self.n > 2 * self.l + 1 else members[0]

    def find_term(self, label: str) -> Term:
        """Term by label, e.g. ``"4I"`` or ``"2H2"`` (also ``"2H(2)"``)."""
        plain = label.replace("(", "").replace(")", "").strip()
        for term in self.terms:
            # a term that does not repeat (label like "4I") may also be written with the index 1
            if plain == term.label or (len(term.label) == 2 and plain == term.label + "1"):
                return term
        near = [t.label for t in self.terms if t.label[:2] == plain[:2]]
        raise ValueError(f"no term {label!r} in {self!r}; terms with this S and L: {near}")

    def find_level(self, label: str) -> Level:
        """Level by label, e.g. ``"4I13/2"``, ``"2H(2)11/2"`` or ``"2H2_11/2"``."""
        plain = label.replace(" ", "")
        for lev in self.levels:
            number = lev.term.label[2:]
            names = {lev.label, f"{lev.term.label}_{_half(lev.J)}"}
            if not number:
                names.add(f"{lev.term.label}(1){_half(lev.J)}")
            if plain in names:
                return lev
        near = [v.label for v in self.levels if v.label[:2] == plain[:2]]
        raise ValueError(f"no level {label!r} in {self!r}; levels with this S and L: {near}")

    # ------------------------------------------------------------ reduced matrix elements
    def term_reduced(self, kappa: int, k: int) -> np.ndarray:
        """Doubly reduced <alpha S L||W^(kappa k)||alpha' S' L'> between terms.

        W^(kappa k) = sum_i w^(kappa k)(i) with <s l||w^(kappa k)||s l> = sqrt((2 kappa+1)(2 k+1))
        (Judd 1963, Operator Techniques in Atomic Spectroscopy).
        """
        if kappa not in (0, 1) or not 0 <= k <= 2 * self.l:
            raise ValueError(f"no one-body tensor W^({kappa} {k}) for l = {self.l}")
        matrix = self._table["ops"][f"W{kappa}{k}"]
        if not self.conjugate:
            return matrix.copy()
        if kappa == k == 0:       # the number operator: n instead of -(4l + 2 - n) + (4l + 2)
            return np.diag([self.n * sqrt((2 * t.S + 1) * (2 * t.L + 1) / (4 * self.l + 2))
                            for t in self.terms])
        return (-1) ** (kappa + k + 1) * matrix

    def _couple(self, matrix: np.ndarray, factor) -> np.ndarray:
        """Expand a term matrix to levels, multiplying each block by factor(S, L, J, S', L', J')."""
        out = np.zeros((len(self.levels),) * 2)
        for (s, big_l), (rows, rows_j) in self._groups.items():
            for (s_p, big_l_p), (cols, cols_j) in self._groups.items():
                block = matrix[np.ix_(rows, cols)]
                if not block.any():
                    continue
                for j, level_rows in rows_j.items():
                    for j_p, level_cols in cols_j.items():
                        x = factor(s, big_l, j, s_p, big_l_p, j_p)
                        if x:
                            out[np.ix_(level_rows, level_cols)] = x * block
        return out

    def _w(self, kappa: int, k: int, big_k: int) -> np.ndarray:
        """<SLJ||W^(kappa k)K||S'L'J'> = [J K J']^(1/2) {S S' kappa; L L' k; J J' K} <SL||W||S'L'>."""
        if not abs(kappa - k) <= big_k <= kappa + k:
            raise ValueError(f"K = {big_k} is outside the triangle of ({kappa}, {k})")

        def factor(s, big_l, j, s_p, big_l_p, j_p):
            if not abs(j - j_p) <= big_k <= j + j_p:
                return 0.0
            return (sqrt((2 * j + 1) * (2 * big_k + 1) * (2 * j_p + 1))
                    * wigner9j(s, s_p, kappa, big_l, big_l_p, k, j, j_p, big_k))

        return self._couple(self.term_reduced(kappa, k), factor)

    def reduced(self, kind: str, *rank: int) -> np.ndarray:
        """Reduced matrix elements between levels, shape (nlevel, nlevel), read-only.

        ``reduced("U", k)``: U^k = sum_i u^k(i), <l||u^k||l> = 1, k = 0 ... 2l.
        ``reduced("C", k)``: sum_i C^k(i) = <l||C^k||l> U^k, k even.
        ``reduced("L")``, ``reduced("S")``: orbital and spin angular momentum (rank 1).
        ``reduced("W", kappa, k, K)``: one-body double tensor coupled to rank K, with
        <s l||w^(kappa k)||s l> = sqrt((2 kappa + 1)(2 k + 1)) (see :meth:`term_reduced`).
        """
        key = (kind, *rank)
        if key in self._cache:
            return self._cache[key]
        return _published(self._cache, key, self._reduced(kind, rank))

    def _reduced(self, kind: str, rank: tuple[int, ...]) -> np.ndarray:
        l = self.l
        expected = {"U": 1, "C": 1, "L": 0, "S": 0, "W": 3}
        if kind not in expected:
            raise ValueError(f"unknown tensor {kind!r}; use one of {sorted(expected)}")
        if kind in "LS" and rank == (1,):
            rank = ()
        if len(rank) != expected[kind]:
            raise TypeError(f"reduced({kind!r}, ...) takes {expected[kind]} rank(s), got {rank}")
        if kind == "W":
            return self._w(*rank)
        if kind == "U":
            return sqrt(2 / (2 * rank[0] + 1)) * self._w(0, rank[0], rank[0])
        if kind == "C":
            return reduced_c(l, rank[0]) * self.reduced("U", rank[0])
        if kind == "L":
            return sqrt(l * (l + 1) * (2 * l + 1)) * self.reduced("U", 1)
        return sqrt((2 * l + 1) / 2) * self._w(1, 0, 1)

    # ------------------------------------------------------------ fractional parentage
    def cfp(self) -> np.ndarray:
        """Coefficients of fractional parentage (l^n alpha S L {| l^(n-1) alpha' S' L'), read-only.

        Rows are ``self.terms``, columns ``Shell(l, n - 1).terms``. They expand a term in products
        of a parent and the last electron, coupled in the order S' s -> S, L' l -> L:

            |l^n alpha S L> = sum_{alpha' S' L'} (l^n alpha S L {| l^(n-1) alpha' S' L')
                              |(l^(n-1) alpha' S' L', l) S L>,

        so the squares in a row add up to 1. In terms of the creation operator (Edmonds reduction)
        <l^n S L||a^+||l^(n-1) S' L'> = (-1)^n sqrt(n (2S+1)(2L+1)) cfp. The signs follow the term
        states of this package, those of Nielson and Koster (1963) follow other choices.

        For n > 2l + 1 (G. Racah, Phys. Rev. 63, 367 (1943), 10.1103/PhysRev.63.367; A. F. Starace,
        Phys. Rev. A 27, 572 (1983), 10.1103/PhysRevA.27.572, on the phase of the half-filled shell,
        which is misprinted in Racah's paper)

            cfp = (-1)^(S+S'+L+L'-l-1/2) sqrt(m (2S'+1)(2L'+1) / (n (2S+1)(2L+1)))
                  (l^m alpha' S' L' {| l^(m-1) alpha S L),   m = 4l + 3 - n.

        A half-filled parent of seniority v is its own conjugate up to the phase
        (-1)^((2l+1-v)/2), which is included. The sign common to all coefficients of one n is a
        convention.

        >>> s = Shell(3, 3)
        >>> row = s.cfp()[s.find_term("4I").index]
        >>> {t.label: round(x * x * 9, 9) for t, x in zip(Shell(3, 2).terms, row.tolist()) if x}
        {'3F': 2.0, '3H': 7.0}
        """
        if self.n == 0:
            raise ValueError("l^0 has no parent configuration")
        key = ("cfp",)
        if key in self._cache:
            return self._cache[key]
        return _published(self._cache, key, self._cfp())

    def _cfp(self) -> np.ndarray:
        l, n = self.l, self.n
        if not self.conjugate:
            return _stored_cfp(l, n)
        m = 4 * l + 3 - n                                 # electrons in the conjugate of the parent
        parent = _load(l, m)
        s_p, l_p = parent["two_s"] / 2, parent["big_l"].astype(int)
        s, big_l = np.array([(t.S, t.L) for t in self.terms]).T[:, :, None]
        exponent = np.rint(s + s_p + big_l + l_p - l - 0.5).astype(int)
        if m == 2 * l + 1:
            exponent = exponent + (2 * l + 1 - parent["seniority"].astype(int)) // 2
        weight = m * (2 * s_p + 1) * (2 * l_p + 1) / (n * (2 * s + 1) * (2 * big_l + 1))
        return (1 - 2 * (exponent % 2)) * np.sqrt(weight) * _stored_cfp(l, m).T

    # ------------------------------------------------------------ scalar operators
    @property
    def scalar_names(self) -> tuple[str, ...]:
        """Names accepted by :meth:`scalar` for this l."""
        fk = tuple(f"F{k}" for k in range(2, 2 * self.l + 1, 2))
        casimir = {1: ("alpha",), 2: ("alpha", "beta"), 3: ("alpha", "beta", "gamma")}[self.l]
        return ("E0", *fk, "zeta", *casimir, *((_THREE_BODY + _MAGNETIC) if self.l == 3 else ()))

    def scalar(self, name: str) -> np.ndarray:
        """Matrix of the operator multiplying a free-ion parameter, shape (nlevel, nlevel), read-only.

        E0: identity. F^k: sum_{i<j} C^k(i).C^k(j). zeta: sum_i s_i.l_i.
        alpha: L(L+1). For f shells beta: G(G2), gamma: G(SO(7)); for d shells beta: G(SO(5)),
        the Casimir operators normalised as (u1^2 + u1 u2 + u2^2 + 5 u1 + 4 u2)/12 and
        sum_i w_i (w_i + 2l + 1 - 2i) / (2 (2l - 1)).
        T2 is Judd's original operator used by Carnall et al. (1989); T2p is the f^3 operator t2' of
        Judd and Suskin (1984); T3 ... T19 are the t_i of the latter.
        M0, M2, M4: spin-spin plus spin-other-orbit (Marvin integrals M^k). P2, P4, P6:
        electrostatically correlated spin-orbit. The part of M^k and P^k proportional to spin-orbit
        coupling is removed. ``M0_soo`` and ``M0_ss`` (likewise M2, M4) are the two parts of M0.

        ``M0_cw`` ... ``P6_cw`` are the operators of the Crosswhite tables used for most published
        fits, e.g. Carnall et al. (1989): no spin-spin part, and the few wrong elements listed by
        Chen, Liu, Margerie and Reid, J. Lumin. 128, 421 (2008), 10.1016/j.jlumin.2007.09.011. Use
        them to reproduce such fits, not for new ones. The errors matter: with the LaF3 parameters
        of Er3+, correcting them alone moves levels, relative to the ground level, by up to
        25 cm^-1 among the lowest 26 doublets and by up to 66 cm^-1 over all of f^11.
        """
        key = ("scalar", name)
        if key in self._cache:
            return self._cache[key]
        return _published(self._cache, key, self._scalar(name))

    def _scalar(self, name: str) -> np.ndarray:
        if name not in self.scalar_names:
            raise ValueError(f"unknown free-ion parameter {name!r} for l = {self.l}; "
                             f"use one of {', '.join(self.scalar_names)}")
        ops, size = self._table["ops"], len(self.terms)
        if name in ("E0", "alpha", "beta", "gamma"):
            return np.diag([_casimir(name, lev.term) for lev in self.levels])
        if name == "zeta":
            # s.l = -sqrt3 (s l)^0 and (s l)^0 = sqrt(3/2) sqrt(l(l+1)(2l+1)) / 3 w^(11)0
            scale = -sqrt(self.l * (self.l + 1) * (2 * self.l + 1) / 2)
            j = np.array([lev.J for lev in self.levels])
            return scale * self._w(1, 1, 0) / np.sqrt(2 * j + 1)[:, None]
        if name in _MAGNETIC:
            stem, _, part = name.partition("_")
            zero = np.zeros((size, size))
            rank1, rank2 = ops.get(f"{stem}:1", zero), ops.get(f"{stem}:2", zero)
            if part == "cw":
                return self._double_scalar(rank1 + ops.get(f"{stem}:cw", zero), 1)
            return ((part != "ss") * self._double_scalar(rank1, 1)
                    + (part != "soo") * self._double_scalar(rank2, 2))
        matrix = ops.get(name, np.zeros((size, size)))
        if name in _THREE_BODY and self.conjugate:
            matrix = -matrix
            if name == "T2":      # t2 = t2' + (n - 2) e3 / (70 sqrt2), and only t2' is odd
                matrix = matrix + 10 / (70 * sqrt(2)) * sum(
                    c * ops[f"F{k}"] for k, c in _E3.items())
        return self._couple(matrix, lambda s, a, j, s_p, b, j_p: float(j == j_p))

    def _double_scalar(self, matrix: np.ndarray, t: int) -> np.ndarray:
        """(-1)^(S'+L+J) {S' L' J; L S t} <SL||T^(tt)||S'L'>, Judd, Crosswhite, Crosswhite (1968)."""
        def factor(s, big_l, j, s_p, big_l_p, j_p):
            if j != j_p:
                return 0.0
            return (-1) ** round(s_p + big_l + j) * wigner6j(s_p, big_l_p, j, big_l, s, t)

        return self._couple(matrix, factor)


def _casimir(name: str, term: Term) -> float:
    if name == "E0":
        return 1.0
    if name == "alpha":
        return float(term.L * (term.L + 1))
    if name == "beta" and term.U:
        a, b = term.U
        return (a * a + a * b + b * b + 5 * a + 4 * b) / 12
    l = len(term.W)
    return sum(w * (w + 2 * l + 1 - 2 * i) for i, w in enumerate(term.W, 1)) / (2 * (2 * l - 1))
