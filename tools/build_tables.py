"""Build the shell tables ``src/starkfield/data/shell_<l><n>.npz`` from Slater determinants.

    python tools/build_tables.py [p d f]        (all three shells: well under a minute)

Method
------
1. For each S, L the highest-weight states (M_S = S, M_L = L) are the null space of S+ and L+ among
   the determinants with that M_S, M_L. No J coupling is needed: reduced matrix elements follow
   from one component between highest-weight states, because the 3j symbols (S kappa S'; -S mu S')
   and (L k L'; -L q L') never vanish there. All M and J states are generated from these vectors by
   Wigner-Eckart, so the phases are consistent by construction.
2. Terms with the same S L are separated by the Casimir operators of SO(2l+1) and, for l = 3, G2:
   labels (W)(U). A few f^5 to f^7 terms still repeat; they are split by diagonalising the reduced
   matrix of U^5 (the G2 generator that is not L) inside the block, in descending order of its
   eigenvalue. The rule is the same for every n and S. Nielson and Koster made another, arbitrary
   choice for these pairs, so for them only sums over the pair can be compared.
3. Sign of each term: the first non-zero determinant amplitude is positive.
4. m-body operators are lifted from l^m to l^n by second quantisation, O_n = A^T (O_m x 1) A, where
   A strips m electrons from an n-electron determinant.
5. Coefficients of fractional parentage: overlap of a term of l^n with (a term of l^(n-1)) x (the
   last electron), read off at one (M_S, M_L) and checked at a second one.

A rebuild repeats the values only to rounding (about 1e-12), which depends on the linear-algebra
library and its number of threads. Arrays of an existing file that agree with the new ones to 1e-11
are therefore kept as they are, so the published tables do not change from machine to machine.

Literature input (everything else is computed)
----------------------------------------------
* f^2 reduced elements of the spin-other-orbit, spin-spin and electrostatically correlated
  spin-orbit operators: B. R. Judd, H. M. Crosswhite, H. Crosswhite, Phys. Rev. 169, 130 (1968),
  10.1103/PhysRev.169.130, Tables I, II, VII, IX. The multiple a13 z13 / 6 of the spin-orbit
  operator is removed, with the factor 1/6 of X. Chen, G. Liu, J. Margerie, M. F. Reid,
  J. Lumin. 128, 421 (2008), 10.1016/j.jlumin.2007.09.011.
* f^3 matrix elements of the orthogonal three-body operators: B. R. Judd and M. A. Suskin,
  J. Opt. Soc. Am. B 1, 261 (1984), 10.1364/JOSAB.1.000261, Tables 1 and 2.
* The erroneous spin-other-orbit and P^k elements of the widely used Crosswhite tables, listed by
  Chen et al. (2008). Published parameters such as those of Carnall et al. (1989) were fitted with
  them, so they are kept as separate corrections ("M0:cw" ...), never mixed with the right values.
All were transcribed from qlanth (Kernel/qlanth.m, data/Judd1984-*.csv,
data/the-chen-deltas-A.csv), MIT License,
Copyright (c) 2026 Juan David Lizarazo Ferro; see THIRD_PARTY_NOTICES.md.
"""
from __future__ import annotations

import sys
from functools import lru_cache
from itertools import combinations
from math import comb, sqrt
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from starkfield.angular import clebsch_gordan, wigner3j  # noqa: E402

LETTERS = "SPDFGHIKLMNOQRTUV"
TOL = 1e-9


# ---------------------------------------------------------------- determinants
class Determinants:
    """Determinants of l^n. Spin-orbital 2 (m + l) + s, with s = 0 for spin up."""

    def __init__(self, l: int, n: int):
        self.l, self.n, self.norb = l, n, 4 * l + 2
        self.states = list(combinations(range(self.norb), n))
        self.index = {d: i for i, d in enumerate(self.states)}
        self.dim = len(self.states)
        self.ml = np.array([sum(p // 2 - l for p in d) for d in self.states], int)
        self.two_ms = np.array([sum(1 - 2 * (p % 2) for p in d) for d in self.states], int)
        self._strip: dict[int, sp.csr_matrix] = {}

    def strip(self, m: int) -> sp.csr_matrix:
        """A[(P, D'), D] = +-1 where |D> = +- a+_P |D'> and P is an m-electron determinant."""
        if m not in self._strip:
            parents, groups = determinants(self.l, self.n - m), determinants(self.l, m)
            rows, cols, signs = [], [], []
            for j, det in enumerate(self.states):
                for places in combinations(range(self.n), m):
                    group = tuple(det[i] for i in places)
                    rest = tuple(p for i, p in enumerate(det) if i not in places)
                    # moving electron number i of the group to the front passes i - (its rank) others
                    swaps = sum(places) - m * (m - 1) // 2
                    rows.append(groups.index[group] * parents.dim + parents.index[rest])
                    cols.append(j)
                    signs.append(-1.0 if swaps % 2 else 1.0)
            self._strip[m] = sp.csr_matrix((signs, (rows, cols)),
                                           shape=(groups.dim * parents.dim, self.dim))
        return self._strip[m]

    def lift(self, op, m: int) -> sp.csr_matrix:
        """n-electron matrix of the m-body operator whose matrix in l^m is ``op``."""
        if self.n < m:
            return sp.csr_matrix((self.dim, self.dim))
        a = self.strip(m)
        rest = sp.identity(comb(self.norb, self.n - m), format="csr")
        return (a.T @ sp.kron(sp.csr_matrix(op), rest, format="csr") @ a).tocsr()

    def w(self, kappa: int, k: int, mu: int, q: int) -> sp.csr_matrix:
        """Component (mu, q) of the one-body double tensor w^(kappa k)."""
        return self.lift(one_electron_w(self.l, kappa, k, mu, q), 1)


@lru_cache(maxsize=None)
def determinants(l: int, n: int) -> Determinants:
    return Determinants(l, n)


def one_electron_w(l: int, kappa: int, k: int, mu: int, q: int) -> np.ndarray:
    """<s l||w^(kappa k)||s l> = sqrt((2 kappa + 1)(2 k + 1)) (Judd 1963)."""
    norm = sqrt((2 * kappa + 1) * (2 * k + 1))
    out = np.zeros((4 * l + 2,) * 2)
    for i in range(4 * l + 2):
        for j in range(4 * l + 2):
            m, mp, s, s_p = i // 2 - l, j // 2 - l, 0.5 - i % 2, 0.5 - j % 2
            if m - mp == q and s - s_p == mu:
                out[i, j] = (norm * (-1) ** round(0.5 - s) * wigner3j(0.5, kappa, 0.5, -s, mu, s_p)
                             * (-1) ** (l - m) * wigner3j(l, k, l, -m, q, mp))
    return out


def reduced_c(l: int, k: int) -> float:
    """<l||C^k||l> = (-1)^l (2l + 1) (l k l; 0 0 0)."""
    return (-1) ** l * (2 * l + 1) * wigner3j(l, k, l, 0, 0, 0)


# ---------------------------------------------------------------- terms
def so_casimir(w: tuple[int, ...]) -> float:
    """Eigenvalue of the SO(2l+1) Casimir, sum_i w_i (w_i + 2l + 1 - 2i) / (2 (2l - 1))."""
    l = len(w)
    return sum(x * (x + 2 * l + 1 - 2 * i) for i, x in enumerate(w, 1)) / (2 * (2 * l - 1))


def g2_casimir(u: tuple[int, int]) -> float:
    """Eigenvalue of the G2 Casimir, (u1^2 + u1 u2 + u2^2 + 5 u1 + 4 u2) / 12."""
    a, b = u
    return (a * a + a * b + b * b + 5 * a + 4 * b) / 12


def _match(value: float, table: dict[tuple, float]) -> tuple:
    hits = [key for key, x in table.items() if abs(x - value) < 1e-6]
    if len(hits) != 1:
        raise RuntimeError(f"Casimir eigenvalue {value} matches {hits}")
    return hits[0]


def _null_space(matrix: np.ndarray) -> np.ndarray:
    if matrix.shape[0] == 0:
        return np.eye(matrix.shape[1])
    _, s, vt = np.linalg.svd(matrix, full_matrices=True)
    return vt[int(np.sum(s > 1e-8)):].T


def _eigenspaces(op: np.ndarray, basis: np.ndarray, descending: bool = False):
    """Split ``basis`` into eigenspaces of ``op``: list of (eigenvalue, sub-basis)."""
    values, vectors = np.linalg.eigh(op)
    out, start = [], 0
    for stop in range(1, len(values) + 1):
        if stop == len(values) or values[stop] - values[stop - 1] > 1e-6:
            out.append((values[start:stop].mean(), basis @ vectors[:, start:stop]))
            start = stop
    return out[::-1] if descending else out


class Terms:
    """All terms of l^n: quantum numbers and highest-weight vectors (columns of ``vectors``)."""

    def __init__(self, l: int, n: int):
        self.l, self.n, self.det = l, n, determinants(l, n)
        det = self.det
        s1, l1 = sqrt(2 * l + 1), sqrt(2)          # only the null space matters, not the scale
        self.raise_s, self.raise_l = s1 * det.w(1, 0, 1, 0), l1 * det.w(0, 1, 0, 1)
        odd = range(1, 2 * l, 2)
        self._u = {k: [sqrt(2 / (2 * k + 1)) * det.w(0, k, 0, q) for q in range(-k, k + 1)]
                   for k in odd}
        weights = {k: (2 * k + 1) / (2 * l - 1) for k in odd}
        so_labels = {w: so_casimir(w) for w in _so_weights(l)}
        g2_labels = {(a, b): g2_casimir((a, b)) for a in range(5) for b in range(a + 1)
                     if a + b <= 4}
        found = []
        for two_s in range(n % 2, min(n, det.norb - n) + 1, 2):
            for big_l in range(int(det.ml.max(initial=0)) + 1):
                hw = self._highest_weight(two_s, big_l)
                if hw.shape[1] == 0:
                    continue
                for so_value, so_space in _eigenspaces(self._casimir(hw, weights), hw):
                    w = _match(so_value, so_labels)
                    v = 2 * sum(x == 2 for x in w) + two_s      # Racah: w has v/2 - S twos
                    if l != 3:
                        found.append(((-two_s, big_l, v, w, (), 0), so_space))
                        continue
                    for g2_value, space in _eigenspaces(
                            self._casimir(so_space, {1: 3 / 4, 5: 11 / 4}), so_space):
                        u = _match(g2_value, g2_labels)
                        parts = [(0.0, space)]
                        if space.shape[1] > 1:
                            parts = _eigenspaces(space.T @ self._u[5][5] @ space, space)
                            # sign of the stretched 3j that turns this element into <||U^5||>
                            if wigner3j(big_l, 5, big_l, -big_l, 0, big_l) > 0:
                                parts = parts[::-1]
                        for tau, (_, vector) in enumerate(parts):
                            found.append(((-two_s, big_l, v, w, u, tau), vector))
        found.sort(key=lambda item: item[0])
        if any(vec.shape[1] != 1 for _, vec in found):
            raise RuntimeError(f"unresolved repeated term in l={l}, n={n}")
        self.keys = [key for key, _ in found]
        vectors = np.hstack([vec for _, vec in found])
        for column in vectors.T:
            column[np.abs(column) < 1e-13] = 0.0
            column *= np.sign(column[np.flatnonzero(np.abs(column) > 1e-7)[0]])
        self.vectors = vectors
        self.two_s = np.array([-key[0] for key in self.keys])
        self.big_l = np.array([key[1] for key in self.keys])
        if np.sum((self.two_s + 1) * (2 * self.big_l + 1)) != det.dim:
            raise RuntimeError("the terms do not fill the configuration")

    def _highest_weight(self, two_s: int, big_l: int) -> np.ndarray:
        rows = np.flatnonzero((self.det.two_ms == two_s) & (self.det.ml == big_l))
        if len(rows) == 0:
            return np.zeros((self.det.dim, 0))
        up = sp.vstack([self.raise_s[:, rows], self.raise_l[:, rows]]).tocsr()
        null = _null_space(up[np.diff(up.indptr) > 0].toarray())
        out = np.zeros((self.det.dim, null.shape[1]))
        out[rows] = null
        return out

    def _casimir(self, vec: np.ndarray, weights: dict[int, float]) -> np.ndarray:
        """<sum_k weight_k U^k.U^k> in the space ``vec``; U^k.U^k = sum_q (U^k_q)^+ U^k_q."""
        out = np.zeros((vec.shape[1],) * 2)
        for k, weight in weights.items():
            for u in self._u[k]:
                x = u @ vec
                out += weight * x.T @ x
        return out

    def full_vectors(self) -> dict[tuple[int, int, int], np.ndarray]:
        """{(term, 2 M_S, M_L): determinant vector}, Condon-Shortley phases."""
        lower_l = self.det.w(0, 1, 0, -1) * sqrt(2 / 3) * sqrt(
            self.l * (self.l + 1) * (2 * self.l + 1)) * sqrt(2)          # L_- = sqrt2 L^1_-1
        lower_s = self.det.w(1, 0, -1, 0) * sqrt((2 * self.l + 1) / 2) * sqrt(2)
        out = {}
        for t, (two_s, big_l) in enumerate(zip(self.two_s, self.big_l)):
            s, top = two_s / 2, self.vectors[:, t]
            for two_ms in range(two_s, -two_s - 1, -2):
                vec = top
                for m in range(big_l, -big_l - 1, -1):
                    out[t, two_ms, m] = vec
                    if m > -big_l:
                        vec = lower_l @ vec / sqrt(big_l * (big_l + 1) - m * (m - 1))
                ms = two_ms / 2
                if two_ms > -two_s:
                    top = lower_s @ top / sqrt(s * (s + 1) - ms * (ms - 1))
        return out

    def reduce(self, component, kappa: int, k: int) -> np.ndarray:
        """Doubly reduced matrix of a double tensor; ``component(mu, q)`` gives its n-electron matrix.

        <S S, L L|T_mu,q|S' S', L' L'> = (S kappa S'; -S mu S') (L k L'; -L q L') <SL||T||S'L'>.
        """
        out = np.zeros((len(self.keys),) * 2)
        two_mu = self.two_s[:, None] - self.two_s[None, :]
        dl = self.big_l[:, None] - self.big_l[None, :]
        for mu in range(-kappa, kappa + 1):
            for q in range(-k, k + 1):
                pairs = np.argwhere((two_mu == 2 * mu) & (dl == q))
                if len(pairs) == 0:
                    continue
                matrix = self.vectors.T @ (component(mu, q) @ self.vectors)
                for i, j in pairs:
                    s, s_p, a, b = self.two_s[i] / 2, self.two_s[j] / 2, self.big_l[i], self.big_l[j]
                    three_j = (wigner3j(s, kappa, s_p, -s, mu, s_p) * wigner3j(a, k, b, -a, q, b))
                    if three_j:
                        out[i, j] = matrix[i, j] / three_j
        return out


def _so_weights(l: int):
    """Highest weights (w1 >= w2 >= ...), each 0, 1 or 2: all that occur in l^n."""
    return [(2,) * a + (1,) * b + (0,) * (l - a - b) for a in range(l + 1) for b in range(l + 1 - a)]


# ---------------------------------------------------------------- literature f^2 and f^3 data
R = sqrt
# {pair: (M0, M2, M4)} spin-other-orbit T^(11), Table II of Judd, Crosswhite, Crosswhite (1968)
SOO = {("1S", "3P"): (6, 2, 10 / 11),
       ("3P", "3P"): (-36, -72, -900 / 11),
       ("3P", "1D"): tuple(-R(2 / 15) * x for x in (27, 14, 115 / 11)),
       ("1D", "3F"): tuple(R(2 / 5) * x for x in (23, 6, -195 / 11)),
       ("3F", "3F"): tuple(2 * R(14) * x for x in (-15, -1, 10 / 11)),
       ("3F", "1G"): tuple(R(11) * x for x in (-6, 64 / 33, -1240 / 363)),
       ("1G", "3H"): tuple(R(2 / 5) * x for x in (39, -728 / 33, -3175 / 363)),
       ("3H", "3H"): tuple(8 / R(55) * x for x in (-132, 23, 130 / 11)),
       ("3H", "1I"): tuple(R(26) * x for x in (-5, -30 / 11, -375 / 1573))}
# {pair: (P2, P4, P6)} t^(11) with subscripted P_k, Table VII (the P0 part cancels against a13 z13)
ECSO = {("1S", "3P"): (-105, -231, -429),
        ("3P", "3P"): (-45, -33, 1287),
        ("3P", "1D"): tuple(R(15 / 2) * x for x in (32, -33, -286)),
        ("1D", "3F"): tuple(R(10) * x for x in (-9 / 2, 66, -429 / 2)),
        ("3F", "3F"): tuple(R(14) * x for x in (10, 33, 286)),
        ("3F", "1G"): tuple(R(11) * x for x in (-20, 32, -104)),
        ("1G", "3H"): tuple(R(10) * x for x in (55 / 2, -23, -65 / 2)),
        ("3H", "3H"): tuple(R(55) * x for x in (25, 51, 13)),
        ("3H", "1I"): tuple(R(13 / 2) * x for x in (0, -21, -6))}
# z13, Table IX, proportional to the spin-orbit operator; a13 = -33 M0 + 3 M2 + 15/11 M4
#                                                         + 3/2 (35 P2 + 77 P4 + 143 P6), Table VIII
Z13 = {("1S", "3P"): 2, ("3P", "3P"): 1, ("3P", "1D"): -R(15 / 2), ("1D", "3F"): R(10),
       ("3F", "3F"): R(14), ("3F", "1G"): -R(11), ("1G", "3H"): R(10), ("3H", "3H"): R(55),
       ("3H", "1I"): -R(13 / 2)}
A13_M, A13_P = (-33, 3, 15 / 11), (105 / 2, 231 / 2, 429 / 2)
# {pair: (M0, M2, M4)} spin-spin T^(22), Table I
SPIN_SPIN = {("3P", "3P"): (-12, -24, -300 / 11),
             ("3P", "3F"): tuple(8 / R(3) * x for x in (3, 1, -100 / 11)),
             ("3F", "3F"): tuple(4 / 3 * R(14) * x for x in (-1, 8, -200 / 11)),
             ("3F", "3H"): tuple(8 / 3 * R(11 / 2) * x for x in (2, -23 / 11, -325 / 121)),
             ("3H", "3H"): tuple(4 / 3 * R(143) * x for x in (1, -34 / 11, -1325 / 1573))}
# F_k = F^k / D_k: turns subscripted into superscripted parameters (F_k and P_k alike)
SUBSCRIPT = {2: 225.0, 4: 1089.0, 6: 184041 / 25}

# Judd and Suskin (1984), Table 1. "a(r)" stands for a sqrt(r). Columns as in JUDD_COLUMNS.
JUDD_COLUMNS = "e2 e3 t2p t3 t4 t6 t7 t8 t11 t12 t14 t15 t16 t17 t18 t19 eb".split()
JUDD_F3 = """
4S 4S 0 0 0 288 0 0 0 0 18 0 -72 0 0 0 0 0 12
4D 4D 0 231 847 8 -8008 0 0 0 -3 -154 -2 2002 0 0 0 0 -2
4F 4F 0 0 0 -72 0 0 0 0 9 0 18 0 0 0 0 0 6
4G 4G 0 84 308 8 7280 0 0 0 -3 -56 -2 -1820 0 0 0 0 -2
4I 4I 0 -147 -539 8 -1960 0 0 0 -3 98 -2 490 0 0 0 0 -2
2P 2P 0 -77 -154 -48 0 -30030 0 0 -6 -77 -48 0 -462 0 165 0 6
2D1 2D1 -858 -33 -176 32 -1144 12870 10296 0 -4 -33 32 -1144 -66 -1144 165 -1716 4
2D1 2D2 -468(33) 24(33) -12(33) 0 468(33) -624(33) 156(33) 0 0 24(33) 0 468(33) 48(33) -78(33) 12(33) 429(33) 0
2D2 2D2 1131 12 -321 -3 3237 -1677 -1833 4641 3 12 -3 3237 171 -1131 -54 -2106 -3
2F1 2F1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
2F1 2F2 0 -42(22) 231(22) 0 0 0 0 0 0 63(22) 0 0 0 0 0 0 0
2F2 2F2 1365 231 -378 -3 1365 1365 -1365 -3315 3 231 -3 1365 -189 -1365 -45 0 -3
2G1 2G1 780 -12 -64 32 1040 4680 -9360 0 -4 -12 32 1040 -24 1040 60 1560 4
2G1 2G2 24(4290) 2(4290) -1(4290) 0 -24(4290) -52(4290) -8(4290) 0 0 2(4290) 0 -24(4290) 4(4290) 4(4290) 1(4290) -22(4290) 0
2G2 2G2 -1683 187 -286 -3 -2475 1221 1947 1309 3 187 -3 -2475 -165 1683 -33 792 -3
2H1 2H1 0 21 42 -48 0 8190 0 0 -6 21 -48 0 126 0 -45 0 6
2H1 2H2 84(455) 0 0 0 84(455) 0 252(455) 0 0 0 0 84(455) 0 42(455) 0 63(455) 0
2H2 2H2 147 -168 -21 -3 -1995 -2709 567 -1071 3 -168 -3 -1995 315 -147 -18 2142 -3
2I 2I -210 21 112 32 -280 -8190 2520 0 -4 21 32 -280 42 -280 -105 -420 4
2K 2K -945 -77 161 -3 1827 -252 21 -1071 3 -77 -3 1827 42 945 21 -2772 -3
2L 2L 735 -21 273 -3 -525 1260 -315 945 3 -21 -3 -525 -126 -735 45 1260 -3
"""
# Table 2: the entries above are F_i t_i, i.e. t_i = entry / F_i.
JUDD_FACTOR = dict(e2=7, e3=7, eb=2, t2p=770 * R(2), t3=R(6720), t4=56 * R(15015),
                   t6=924 * R(455), t7=168 * R(5005), t8=R(16336320), t11=R(660 / 7),
                   t12=49 * R(110 / 3), t14=R(1680), t15=14 * R(60060), t16=252 * R(77 / 15),
                   t17=84 * R(1001), t18=R(41580), t19=42 * R(15015))


# Chen, Liu, Margerie, Reid (2008): reduced elements <SL||T^(11)||S'L'> of M0 M2 M4 P2 P4 P6,
# "n bra ket : right : value in the Crosswhite tables". The (4I, 2L) entry is left out: it has no
# effect because {S' L' J; L S 1} vanishes.
CROSSWHITE_ERRORS = """
2 3H 1I : -39.517401 -12.631662 -0.636162 0.099148 -0.004097 0.010303 : -41.004614 0.708200 -8.031265 -0.214820 0.166612 -0.035657
3 4I 2H2 : -61.355069 13.961236 17.395106 -0.409034 -0.033292 0.167067 : 0.000000 0.000000 0.000000 0.000000 0.000000 0.000000
3 4I 2I : -49.290522 -16.687700 4.230274 -0.207738 -0.040580 0.105860 : -61.355065 13.961230 17.395113 -0.409034 -0.033292 0.167067
3 4I 2K : 70.230098 17.181962 15.206322 0.229510 -0.092468 0.004910 : -49.290519 -16.687699 4.230274 -0.207738 -0.040580 0.105860
5 2F6 2G2 : -6.40502 6.479353 7.176131 0.365929 0.146935 -0.018250 : -4.808464 13.639664 15.114922 0.454627 0.168926 -0.067589
5 2F6 2G4 : 8.012369 -9.563792 -23.973428 -0.128391 0.045833 -0.005394 : 10.340524 8.957677 -17.613967 -0.255707 0.156970 -0.061232
5 2F7 2G2 : 9.370408 7.433079 8.248760 -0.188615 -0.101994 -0.077156 : 7.773851 0.272767 0.309962 -0.277313 -0.123985 -0.027817
5 2F7 2G4 : -11.858635 12.517782 8.658505 -0.171636 0.101999 -0.025085 : -14.18679 -6.003685 2.299045 -0.044319 -0.009138 0.030753
5 2G4 2G4 : -72.768854 41.627915 45.583762 0.237366 0.139196 0.008077 : -76.949502 49.042691 55.316694 0.053724 0.170992 0.041596
5 2G4 2G5 : 0.069821 5.701595 9.303139 -0.158692 0.047000 0.049369 : 4.250473 -1.713192 -0.429796 0.024950 0.015204 0.015850
5 2H4 2I2 : 7.416198 -30.080210 -20.532165 0.390370 -0.225593 0.014923 : 7.407874 -30.117535 -20.573549 0.389908 -0.225708 0.015180
7 6G 4H5 : 0.000000 93.008448 88.980748 -0.691279 0.261848 0.000000 : 2.592296 69.756317 101.870808 -0.144016 -0.035707 0.080111
7 2H4 2H5 : -14.710067 -60.381796 -64.786805 -0.076409 0.054924 0.124609 : -24.327018 -103.512356 -112.606611 -0.610685 -0.077541 0.421807
7 2H4 2H6 : -9.604175 -4.306522 35.848655 0.587659 -0.188578 0.011468 : -9.301052 -2.947067 37.355911 0.604500 -0.184403 0.002101
7 2H4 2I2 : 7.401216 -22.862866 -8.111162 0.184781 -0.315328 0.001496 : 7.417862 -22.788204 -8.028388 0.185706 -0.315099 0.000981
"""


def _number(text: str) -> float:
    if "(" in text:
        factor, radicand = text[:-1].split("(")
        return float(factor) * sqrt(float(radicand))
    return float(text)


def judd_f3() -> dict[str, dict[tuple[str, str], float]]:
    """{operator: {(term, term'): <t_i>}} in f^3, for the columns of the 1984 table."""
    out = {name: {} for name in JUDD_COLUMNS}
    for line in JUDD_F3.strip().splitlines():
        bra, ket, *values = line.split()
        for name, text in zip(JUDD_COLUMNS, values, strict=True):
            out[name][bra, ket] = out[name][ket, bra] = _number(text) / JUDD_FACTOR[name]
    return out


def term_labels(terms: Terms) -> list[str]:
    """Nielson-Koster style labels, e.g. '2H2'; the number counts terms of equal S L."""
    pairs = list(zip(terms.two_s, terms.big_l))
    return [f"{s + 1}{LETTERS[a]}" + (str(pairs[:i + 1].count((s, a)))
                                      if pairs.count((s, a)) > 1 else "")
            for i, (s, a) in enumerate(pairs)]


def _f2_double_tensor(table: dict, column: int, rank: int, signs: np.ndarray):
    """component(mu, q) -> f^2 determinant matrix of a tabulated T^(rank rank) tensor."""
    terms = f_terms(2)
    labels, vectors = term_labels(terms), terms.full_vectors()
    order = {name: i for i, name in enumerate(labels)}
    reduced = np.zeros((7, 7))
    for (bra, ket), values in table.items():
        i, j = order[bra], order[ket]
        reduced[i, j] = reduced[j, i] = values[column] * signs[i] * signs[j]
        # <b||T||a> = (-1)^(S - S' + L - L') <a||T||b>, and the exponent is even in f^2
    states = list(vectors)
    basis = np.array([vectors[s] for s in states])

    @lru_cache(maxsize=None)
    def component(mu: int, q: int) -> np.ndarray:
        inner = np.zeros((len(states),) * 2)
        for a, (i, two_ms, m) in enumerate(states):
            for b, (j, two_ms_p, m_p) in enumerate(states):
                if reduced[i, j] and two_ms - two_ms_p == 2 * mu and m - m_p == q:
                    s, s_p = terms.two_s[i] / 2, terms.two_s[j] / 2
                    a_l, b_l = terms.big_l[i], terms.big_l[j]
                    phase = (-1) ** (round(s - two_ms / 2) + a_l - m)
                    inner[a, b] = (phase * wigner3j(s, rank, s_p, -two_ms / 2, mu, two_ms_p / 2)
                                   * wigner3j(a_l, rank, b_l, -m, q, m_p) * reduced[i, j])
        out = basis.T @ inner @ basis
        out[np.abs(out) < 1e-13] = 0.0
        return out

    return component


@lru_cache(maxsize=None)
def f_terms(n: int) -> Terms:
    return Terms(3, n)


@lru_cache(maxsize=None)
def magnetic_tensors() -> dict[str, tuple[int, object]]:
    """f^2 operators {'M0' ...: [(rank, component), ...]}, spin-other-orbit rank 1, spin-spin rank 2.

    Our f^2 term signs are matched to those of the paper through z13, which is proportional to the
    spin-orbit tensor W^(11).
    """
    terms = f_terms(2)
    labels = term_labels(terms)
    w11 = terms.reduce(lambda mu, q: terms.det.w(1, 1, mu, q), 1, 1)
    ratio = w11[labels.index("3P"), labels.index("3P")] / Z13["3P", "3P"]
    signs = np.zeros(7)
    signs[labels.index("3P")] = 1
    for _ in range(7):
        for (bra, ket), z in Z13.items():
            i, j = labels.index(bra), labels.index(ket)
            r = w11[i, j] / (ratio * z)
            if abs(abs(r) - 1) > 1e-10:
                raise RuntimeError(f"z13 is not proportional to W^(11) for {bra}, {ket}")
            if signs[i] and not signs[j]:
                signs[j] = signs[i] * round(r)
            elif signs[j] and not signs[i]:
                signs[i] = signs[j] * round(r)
            elif signs[i] and signs[j] and signs[i] * signs[j] != round(r):
                raise RuntimeError("inconsistent term signs in f^2")
    soo = {pair: tuple(x - a / 6 * Z13[pair] for x, a in zip(SOO[pair], A13_M)) for pair in SOO}
    ecso = {pair: tuple((x - a / 6 * Z13[pair]) / d
                        for x, a, d in zip(ECSO[pair], A13_P, SUBSCRIPT.values()))
            for pair in ECSO}
    out = {}
    for column, k in enumerate((0, 2, 4)):
        out[f"M{k}:1"] = (1, _f2_double_tensor(soo, column, 1, signs))
        out[f"M{k}:2"] = (2, _f2_double_tensor(SPIN_SPIN, column, 2, signs))
    for column, k in enumerate((2, 4, 6)):
        out[f"P{k}:1"] = (1, _f2_double_tensor(ecso, column, 1, signs))
    return out


def racah_e_from_f(k_matrices: dict[int, np.ndarray]) -> dict[str, np.ndarray]:
    """Racah's operators e1, e2, e3 as combinations of the F^2, F^4, F^6 operators.

    From F_2 = (E1 + 143 E2 + 11 E3)/42, F_4 = (E1 - 130 E2 + 4 E3)/77,
    F_6 = (E1 + 35 E2 - 7 E3)/462 with subscripted F_k (Racah, Phys. Rev. 76, 1352 (1949)).
    """
    rows = {"e1": (1 / 42, 1 / 77, 1 / 462), "e2": (143 / 42, -130 / 77, 35 / 462),
            "e3": (11 / 42, 4 / 77, -7 / 462)}
    return {name: sum(c * SUBSCRIPT[k] * k_matrices[k] for c, k in zip(row, (2, 4, 6)))
            for name, row in rows.items()}


@lru_cache(maxsize=None)
def three_body() -> dict[str, np.ndarray]:
    """{'T2': 364 x 364 f^3 determinant matrix, ...} of the three-body operators.

    T2 is the original operator of Judd (1966) used by Carnall et al.: t2 = t2' + e3 / (70 sqrt 2).
    """
    terms = f_terms(3)
    labels = term_labels(terms)
    data = judd_f3()
    ours = racah_e_from_f({k: slater(terms, k) for k in (2, 4, 6)})
    # Relative sign of repeated terms (2D, 2F, 2G, 2H) from Racah's e2 or e3.
    flip = {}
    for (bra, ket) in data["e2"]:
        i, j = labels.index(bra), labels.index(ket)
        ratios = [ours[e][i, j] / data[e][bra, ket] for e in ("e2", "e3")
                  if abs(data[e][bra, ket]) > 1e-9]
        if any(abs(abs(r) - 1) > 1e-10 for r in ratios) or len({round(r) for r in ratios}) > 1:
            raise RuntimeError(f"e2/e3 disagree with Judd and Suskin for {bra}, {ket}: {ratios}")
        flip[bra, ket] = round(ratios[0]) if ratios else 1
    data["t2"] = {p: data["t2p"][p] + data["e3"][p] / (70 * sqrt(2)) for p in data["e3"]}
    vectors = terms.full_vectors()
    out = {}
    for name in ["t2"] + [c for c in JUDD_COLUMNS if c.startswith("t")]:
        matrix = np.zeros((terms.det.dim,) * 2)
        for (bra, ket), value in data[name].items():
            if value:
                i, j = labels.index(bra), labels.index(ket)
                a = np.array([v for (t, *_), v in vectors.items() if t == i])
                b = np.array([v for (t, *_), v in vectors.items() if t == j])
                matrix += value * flip[bra, ket] * a.T @ b
        matrix[np.abs(matrix) < 1e-13] = 0.0
        out["T" + name[1:]] = matrix
    return out


# ---------------------------------------------------------------- operators of l^n
def slater(terms: Terms, k: int) -> np.ndarray:
    """Term matrix of f_k = sum_{i<j} C^k(i).C^k(j), the coefficient of F^k."""
    norm = reduced_c(terms.l, k) * sqrt(2 / (2 * k + 1))
    total = np.zeros((len(terms.keys),) * 2)
    for q in range(-k, k + 1):
        x = norm * (terms.det.w(0, k, 0, q) @ terms.vectors)
        total += x.T @ x
    same = (terms.two_s[:, None] == terms.two_s) & (terms.big_l[:, None] == terms.big_l)
    self_energy = terms.n * reduced_c(terms.l, k) ** 2 / (2 * terms.l + 1)
    return np.where(same, total - self_energy * np.eye(len(same)), 0.0) / 2


def fractional_parentage(terms: Terms, parents: Terms) -> np.ndarray:
    """(l^n alpha S L {| l^(n-1) alpha' S' L'), rows: terms of l^n, columns: terms of l^(n-1).

    |alpha S L> = sum (..{|..) |(alpha' S' L', electron n) S L>, with S' s -> S and L' l -> L.
    """
    l, n, det = terms.l, terms.n, terms.det
    two_ds = terms.two_s[:, None] - parents.two_s
    dl = terms.big_l[:, None] - parents.big_l
    lowered = -terms.raise_l.T @ terms.vectors       # M_L = L - 1, since L^1_1 = -L_+ / sqrt2
    norm = np.linalg.norm(lowered, axis=0)
    lowered = lowered / np.where(norm > 1e-9, norm, 1)
    out, check = np.zeros(two_ds.shape), []
    for p in range(det.norb):
        two_ms, m = 1 - 2 * (p % 2), p // 2 - l
        block = det.strip(1)[p * parents.det.dim:(p + 1) * parents.det.dim]
        # strip() moves the electron to the front; as electron n it passes the n - 1 others
        project = (-1) ** (n - 1) / sqrt(n) * (parents.vectors.T @ block)
        for shift, states in ((0, terms.vectors), (1, lowered)):
            overlap = (project @ states).T
            for i, j in np.argwhere((two_ds == two_ms) & (dl == m + shift)):
                s, a = terms.two_s[i] / 2, terms.big_l[i]
                s_p, b = parents.two_s[j] / 2, parents.big_l[j]
                if a < shift or abs(a - b) > l or a + b < l:
                    continue
                coupling = (clebsch_gordan(s_p, s_p, 0.5, two_ms / 2, s, s)
                            * clebsch_gordan(b, b, l, m, a, a - shift))
                if shift:
                    check.append((i, j, overlap[i, j], coupling))
                else:
                    out[i, j] = overlap[i, j] / coupling
    if any(abs(x - out[i, j] * coupling) > 1e-10 for i, j, x, coupling in check):
        raise RuntimeError(f"fractional parentage of l={l}, n={n} depends on M_L")
    if np.abs(np.sum(out ** 2, axis=1) - 1).max() > 1e-10:
        raise RuntimeError(f"fractional parentage of l={l}, n={n} is not normalised")
    out[np.abs(out) < 1e-12] = 0.0
    return out


def all_terms(l: int, n: int) -> Terms:
    return f_terms(n) if l == 3 else Terms(l, n)


def build(l: int, n: int) -> dict[str, np.ndarray]:
    """Term-level matrices of l^n: 'W<kappa><k>', 'F<k>', 'T<i>', 'M<k>:<rank>', 'P<k>:1'."""
    terms = all_terms(l, n)
    det = terms.det
    ops = {}
    for kappa in (0, 1):
        for k in range(2 * l + 1):
            ops[f"W{kappa}{k}"] = terms.reduce(
                lambda mu, q, kappa=kappa, k=k: det.w(kappa, k, mu, q), kappa, k)
    for k in range(2, 2 * l + 1, 2):
        ops[f"F{k}"] = slater(terms, k)
    if l == 3 and n >= 2:
        for name, (rank, component) in magnetic_tensors().items():
            ops[name] = terms.reduce(
                lambda mu, q, c=component: det.lift(c(mu, q), 2), rank, rank)
    if l == 3 and n >= 3:
        for name, matrix in three_body().items():
            ops[name] = terms.vectors.T @ (det.lift(matrix, 3) @ terms.vectors)
    if l == 3 and n >= 2:
        ops.update(crosswhite_corrections(terms, ops))
    parity = 1 - 2 * (((terms.two_s[:, None] - terms.two_s) // 2
                       + terms.big_l[:, None] - terms.big_l) % 2)
    for name, matrix in ops.items():
        scale = max(1.0, np.abs(matrix).max())
        sign = 1 if name[0] in "FT" else parity
        if np.abs(matrix - sign * matrix.T).max() > 1e-10 * scale:
            raise RuntimeError(f"{name} of l={l}, n={n} is not Hermitian")
        matrix[np.abs(matrix) < 1e-12 * scale] = 0.0
    return {"terms": terms, "ops": ops}


def crosswhite_corrections(terms: Terms, ops: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """{'M0:cw': matrix to add to 'M0:1' to get the Crosswhite tables, ...} for f^n.

    The table uses Nielson-Koster states, whose signs, and for repeated (W)(U) also whose mixing,
    differ from ours. The ket |NK> = sum_i c_i |ours_i> (up to the sign of the bra) follows from the
    six correct values; the fit is checked to be exact and normalised.
    """
    names = ["M0", "M2", "M4", "P2", "P4", "P6"]
    labels = term_labels(terms)
    out = {f"{name}:cw": np.zeros((len(labels),) * 2) for name in names}
    for line in CROSSWHITE_ERRORS.strip().splitlines():
        key, right, wrong = line.split(" : ")
        n, bra, ket = key.split()
        if int(n) != terms.n:
            continue
        right, wrong = (np.array(x.split(), float) for x in (right, wrong))
        members = []
        for label in (bra, ket):
            index = labels.index(label)
            members.append([i for i, k in enumerate(terms.keys) if k[:5] == terms.keys[index][:5]])
        if len(members[0]) > 1:
            members.reverse()
        (i,), group = members
        ours = np.array([ops[name + ":1"][i, group] for name in names])
        scale = np.array([1, 1, 1, 100, 100, 100])
        c = np.linalg.lstsq(ours * scale[:, None], right * scale, rcond=None)[0]
        if np.abs(ours @ c - right).max() > 2e-5 or abs(np.linalg.norm(c) - 1) > 2e-5:
            raise RuntimeError(f"cannot match f^{n} <{bra}|{ket}>: {ours @ c} {right}")
        for name, delta in zip(names, wrong - right):
            for j, x in zip(group, c):
                sign = 1 - 2 * (((terms.two_s[i] - terms.two_s[j]) // 2
                                 + terms.big_l[i] - terms.big_l[j]) % 2)
                out[name + ":cw"][i, j] += x * delta
                if i != j:
                    out[name + ":cw"][j, i] += sign * x * delta
    return out


def save(l: int, n: int, folder: Path) -> Path:
    """Write one npz: term quantum numbers, upper triangles of the operators, parentage."""
    result = build(l, n)
    terms, ops = result["terms"], result["ops"]
    rows, cols, values, counts = [], [], [], []
    for matrix in ops.values():
        i, j = np.nonzero(np.triu(matrix))
        rows.append(i), cols.append(j), values.append(matrix[i, j]), counts.append(len(i))
    arrays = dict(
        two_s=terms.two_s.astype(np.uint8), big_l=terms.big_l.astype(np.uint8),
        seniority=np.array([key[2] for key in terms.keys], np.uint8),
        w=np.array([key[3] for key in terms.keys], np.uint8),
        u=np.array([key[4] for key in terms.keys], np.uint8).reshape(len(terms.keys), -1),
        names=np.array(list(ops)), counts=np.array(counts, np.int32),
        rows=np.concatenate(rows).astype(np.uint8), cols=np.concatenate(cols).astype(np.uint8),
        values=np.concatenate(values))
    if n:
        cfp = fractional_parentage(terms, all_terms(l, n - 1))
        i, j = np.nonzero(cfp)
        arrays |= dict(cfp_rows=i.astype(np.uint8), cfp_cols=j.astype(np.uint8),
                       cfp_values=cfp[i, j])
    path = folder / f"shell_{LETTERS.lower()[l]}{n}.npz"
    if path.exists():
        keep_unchanged(arrays, path)
    np.savez_compressed(path, **arrays)
    return path


def keep_unchanged(arrays: dict[str, np.ndarray], path: Path) -> None:
    """Put back the stored arrays of ``path`` where the new ones differ only by rounding."""
    with np.load(path) as stored:
        for key in arrays.keys() & set(stored.files):
            old, new = stored[key], arrays[key]
            if old.shape != new.shape or old.dtype != new.dtype:
                continue
            if np.array_equal(old, new) or (old.dtype == float and np.allclose(old, new, 0, 1e-11)):
                arrays[key] = old


def main(shells: list[str]) -> None:
    from time import perf_counter
    folder = ROOT / "src" / "starkfield" / "data"
    folder.mkdir(parents=True, exist_ok=True)
    for letter in shells or ["p", "d", "f"]:
        l = LETTERS.lower().index(letter)
        for n in range(2 * l + 2):
            start = perf_counter()
            path = save(l, n, folder)
            print(f"{path.name}: {path.stat().st_size / 1024:.0f} kB, {perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main(sys.argv[1:])
