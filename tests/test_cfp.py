"""Coefficients of fractional parentage: sum rules, operators, anticommutators, published values.

The crosscheck test needs the qlanth data folder given in STARKFIELD_QLANTH.
"""
import re
from functools import lru_cache
from math import sqrt

import numpy as np
import pytest
from scipy import sparse
from test_shell import _evaluate, _qlanth_folder, align, unit_tensor

from starkfield.angular import clebsch_gordan, wigner6j
from starkfield.shell import Shell

ALL = [(l, n) for l in (1, 2, 3) for n in range(1, 4 * l + 3)]


@lru_cache(maxsize=None)
def shell(l, n):
    return Shell(l, n)


def quantum_numbers(s):
    return np.array([(t.S, t.L) for t in s.terms])


@pytest.mark.parametrize("l, n", ALL)
def test_rows_are_orthonormal(l, n):
    """sum over parents of cfp cfp' = delta for terms of equal S L, G. Racah, Phys. Rev. 63, 367."""
    s, c = shell(l, n), shell(l, n).cfp()
    assert c.shape == (len(s.terms), len(shell(l, n - 1).terms)) and not c.flags.writeable
    sl = quantum_numbers(s)
    same = (sl[:, None] == sl).all(axis=2)
    np.testing.assert_allclose((c @ c.T)[same], np.eye(len(sl))[same], atol=1e-11)
    assert s.cfp() is c


@pytest.mark.parametrize("l, n", ALL)
def test_columns_count_the_holes(l, n):
    """sum over children of n [S][L] cfp^2 = (4l + 3 - n) [S'][L']: the trace of a a^+."""
    s, p = shell(l, n), shell(l, n - 1)
    size, parent = (np.array([(2 * t.S + 1) * (2 * t.L + 1) for t in x.terms]) for x in (s, p))
    np.testing.assert_allclose(n * size @ s.cfp() ** 2, (4 * l + 3 - n) * parent, rtol=1e-11)


def test_no_parent_of_the_empty_shell():
    with pytest.raises(ValueError, match="no parent"):
        Shell(2, 0).cfp()


def rebuilt(l, n, kappa, k):
    """<SL||W^(kappa k)||S'L'> = n sum_parents cfp cfp' x (one-electron tensor on electron n).

    The last electron is the second part of both couplings, so each of spin and orbit gives
    (-1)^(j1 + j2' + J + k) sqrt([J][J']) {j2 J j1; J' j2' k} (Edmonds (7.1.8)). See R. D. Cowan,
    The Theory of Atomic Structure and Spectra (1981), chapter 11, for the resulting formulas.
    """
    s, p, c = shell(l, n), shell(l, n - 1), shell(l, n).cfp()
    sl, parents = quantum_numbers(s), quantum_numbers(p)
    pairs = sorted({tuple(x) for x in sl.tolist()})
    out = np.zeros((len(sl),) * 2)
    for a in pairs:
        rows = np.flatnonzero((sl == a).all(axis=1))
        for b in pairs:
            cols = np.flatnonzero((sl == b).all(axis=1))
            if abs(a[0] - b[0]) > kappa or abs(a[1] - b[1]) > k:
                continue
            norm = sqrt((2 * a[0] + 1) * (2 * b[0] + 1) * (2 * a[1] + 1) * (2 * b[1] + 1)
                        * (2 * kappa + 1) * (2 * k + 1))
            weight = np.array([
                (-1) ** round(s_p + 0.5 + a[0] + kappa + l_p + l + a[1] + k)
                * wigner6j(0.5, a[0], s_p, b[0], 0.5, kappa) * wigner6j(l, a[1], l_p, b[1], l, k)
                if abs(s_p - a[0]) == abs(s_p - b[0]) == 0.5 else 0.0 for s_p, l_p in parents])
            out[np.ix_(rows, cols)] = n * norm * (c[rows] * weight) @ c[cols].T
    return out


@pytest.mark.parametrize("l, n", ALL)
def test_one_electron_tensors_from_fractional_parentage(l, n):
    """U^k (from W^(0k)) and V^(1k) (from W^(1k)) equal the stored operators."""
    s = shell(l, n)
    for kappa, k in ([(0, k) for k in range(2 * l + 1)] + [(1, k) for k in range(2 * l + 1)]):
        np.testing.assert_allclose(rebuilt(l, n, kappa, k), s.term_reduced(kappa, k), atol=1e-10,
                                   err_msg=f"W^({kappa} {k})")


@pytest.mark.parametrize("l", [1, 2, 3])
def test_cubic_shell_from_the_recoupling_formula(l):
    """sum_children cfp cfp' = [delta - 2 P(23)] / 3, the recoupling route of Racah (1943) to l^3.

    P(23) exchanges electrons 2 and 3 in the coupled functions (l l) S1 L1, l; the antisymmetriser
    of three electrons is [1 - 2 P(23)] / 3 on functions antisymmetric in 1 and 2. This fixes l^3
    completely, signs included, without any table.
    """
    pairs, parent = shell(l, 2), shell(l, 3).cfp()
    two = pairs.cfp()[:, 0]                              # +-1: our sign of each term of l^2
    sl, children = quantum_numbers(pairs), quantum_numbers(shell(l, 3))
    for big_s, big_l in {tuple(x) for x in children.tolist()}:
        rows = parent[(children == (big_s, big_l)).all(axis=1)]
        allowed = [i for i, (s1, l1) in enumerate(sl)
                   if abs(s1 - 0.5) <= big_s <= s1 + 0.5 and abs(l1 - l) <= big_l <= l1 + l]
        expected = np.zeros((len(sl),) * 2)
        for i in allowed:
            for j in allowed:
                (s1, l1), (s2, l2) = sl[i], sl[j]
                exchange = ((-1) ** round(s1 + s2 + l1 + l2 + 1)       # P(23) in the coupled basis
                            * sqrt((2 * s1 + 1) * (2 * s2 + 1) * (2 * l1 + 1) * (2 * l2 + 1))
                            * wigner6j(0.5, 0.5, s1, 0.5, big_s, s2)
                            * wigner6j(l, l, l1, l, big_l, l2))
                expected[i, j] = two[i] * two[j] * ((i == j) - 2 * exchange) / 3
        np.testing.assert_allclose(rows.T @ rows, expected, atol=1e-12)


def creation(l, n, ms, m):
    """Matrix of a^+_(m ms) from l^(n-1) to l^n in the basis |alpha S L M_S M_L>, without (-1)^n."""
    s, p, c = shell(l, n), shell(l, n - 1), shell(l, n).cfp()

    def starts(x):
        return np.cumsum([0] + [round(2 * t.S + 1) * (2 * t.L + 1) for t in x.terms])

    @lru_cache(maxsize=None)
    def coupling(j1, j2, m2, j):
        return np.array([[clebsch_gordan(j1, b - j1, j2, m2, j, a - j)
                          for b in range(round(2 * j1) + 1)] for a in range(round(2 * j) + 1)])

    row0, col0, parts = starts(s), starts(p), []
    for i, j in np.argwhere(c):
        t, u = s.terms[i], p.terms[j]
        block = sparse.coo_matrix(np.kron(coupling(u.S, 0.5, ms, t.S), coupling(u.L, l, m, t.L)))
        parts.append((sqrt(n) * c[i, j] * block.data, block.row + row0[i], block.col + col0[j]))
    data, rows, cols = map(np.concatenate, zip(*parts))
    return sparse.csr_matrix((data, (rows, cols)), shape=(s.dim, p.dim))


def check_anticommutators(l, n, orbitals):
    """a_P a^+_Q + a^+_Q a_P = delta_PQ in l^n. It joins the coefficients of n and n + 1."""
    up = {p: creation(l, n + 1, *p) for p in orbitals}
    down = {p: creation(l, n, *p) for p in orbitals}
    for p in orbitals:
        for q in orbitals:
            x = up[p].T @ up[q] + down[q] @ down[p].T
            if p == q:
                x = x - sparse.identity(x.shape[0])
            assert abs(x).max() < 1e-11, (p, q)


@pytest.mark.parametrize("l, n", [(l, n) for l in (1, 2) for n in range(1, 4 * l + 2)])
def test_anticommutators(l, n):
    check_anticommutators(l, n, [(ms, m) for ms in (0.5, -0.5) for m in range(-l, l + 1)])


@pytest.mark.slow
@pytest.mark.parametrize("n", range(1, 14))
def test_anticommutators_f_shell(n):
    check_anticommutators(3, n, [(0.5, 3), (-0.5, 0), (-0.5, -2)])


def test_published_f3_values():
    """Squares of f^3 coefficients from the tables of D. Velkov, Multi-electron coefficients of
    fractional parentage for the p, d, and f shells, PhD thesis, Johns Hopkins University (2000),
    as distributed with qlanth. The 2D terms are told apart by seniority."""
    published = {
        "4S": {"3F": 1}, "4D": {"3P": 3 / 7, "3F": 2 / 9, "3H": 22 / 63},
        "4F": {"3P": 1 / 14, "3F": 2 / 3, "3H": 11 / 42},
        "4G": {"3P": 11 / 42, "3F": 2 / 9, "3H": 65 / 126}, "4I": {"3F": 2 / 9, "3H": 7 / 9},
        "2P": {"3F": 1 / 2, "1D": 5 / 21, "1G": 11 / 42},
        "2D1": {"3P": 3 / 49, "3F": 7 / 18, "3H": 22 / 441, "1D": 8 / 49, "1G": 33 / 98},
        "2D2": {"3P": 11 / 49, "3H": 27 / 98, "1D": 33 / 98, "1G": 8 / 49},
        "2F1": {"3P": 1 / 14, "3F": 1 / 6, "3H": 11 / 42, "1S": 2 / 7, "1D": 5 / 126, "1G": 1 / 14,
                "1I": 13 / 126}}
    s, p = shell(3, 3), shell(3, 2)
    for child, row in published.items():
        found = s.cfp()[s.find_term(child).index] ** 2
        expected = [row.get(t.label, 0) for t in p.terms]
        np.testing.assert_allclose(found, expected, atol=1e-12, err_msg=child)


def aligned(n, folder):
    """Our terms of f^n in terms of qlanth's: orthogonal, from the U^k tables."""
    s = shell(3, n)
    if n < 2:
        return np.eye(1)
    index = {t.label: t.index for t in s.terms}
    tables = {k: np.zeros((len(index),) * 2) for k in (2, 4, 6)}
    v11 = np.zeros((len(index),) * 2)
    for name, rank in (("ReducedUkTable.m", 4), ("ReducedV1kTable.m", 3)):
        text = (folder / name).read_text()
        for key, value in re.findall(r"\{([^{}]*)\}\s*->\s*([^{}|]*?)(?=,\s*\{|\|>)", text):
            key = [x.strip().strip('"') for x in key.split(",")]
            if int(key[0]) != n:
                continue
            k, first = int(key[rank]), 2 if rank == 4 else 1
            where = index[key[first]], index[key[first + 1]]
            if rank == 4 and k in tables:
                tables[k][where] = _evaluate(value, {})
            elif rank == 3 and k == 1:
                v11[where] = sqrt(6) * _evaluate(value, {})
    g = align(s, tables, [(s.term_reduced(1, 1), v11)])
    for k in tables:
        np.testing.assert_allclose(g @ tables[k] @ g.T, unit_tensor(s, k), atol=1e-10)
    return g


@pytest.mark.crosscheck
@pytest.mark.parametrize("n", range(2, 8))
def test_against_qlanth(n):
    """Every coefficient, with sign: the term states are aligned through U^k and V^(11) alone, so
    only one sign per n is left. The sums over equivalent parents are compared first."""
    folder = _qlanth_folder()
    s, p = shell(3, n), shell(3, n - 1)
    child, parent = ({t.label: t.index for t in x.terms} for x in (s, p))
    theirs = np.zeros((len(child), len(parent)))
    text = " ".join((folder / "CFPs.m").read_text().split())
    for m, label, body in re.findall(r'\{(\d), "(\w+)"\} -> \{"\w+", (.*?\})\}', text):
        if int(m) == n:
            for name, value in re.findall(r'\{"(\w+)", ([^{}]*)\}', body):
                theirs[child[label], parent[name]] = _evaluate(value, {})
    assert np.count_nonzero(theirs) > len(child) or n == 2

    def summed(x):
        """Sum of squares over repeated terms with equal S L (W) (U), on both sides."""
        keys = [[(t.S, t.L, t.W, t.U) for t in y.terms] for y in (s, p)]
        a, b = (np.array([[k == g for k in key] for g in dict.fromkeys(key)], float)
                for key in keys)
        return a @ x ** 2 @ b.T

    np.testing.assert_allclose(summed(s.cfp()), summed(theirs), atol=1e-11)
    moved = aligned(n, folder) @ theirs @ aligned(n - 1, folder).T
    sign = np.sign(np.sum(moved * s.cfp()))
    np.testing.assert_allclose(sign * moved, s.cfp(), atol=1e-10)
