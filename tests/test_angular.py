"""Coupling coefficients against orthogonality relations, closed forms and known values."""
from itertools import product
from math import exp, lgamma, sqrt

import numpy as np
import pytest

from starkfield.angular import clebsch_gordan, wigner3j, wigner6j, wigner9j, wigner_d


def ms(j):
    return np.arange(-j, j + 1)


def spin_matrices(j):
    m = ms(j)
    up = np.diag(np.sqrt(j * (j + 1) - m[:-1] * (m[:-1] + 1)), -1)
    return (up + up.T) / 2, (up - up.T) / 2j, np.diag(m)


def test_known_values():
    assert wigner3j(3, 2, 3, 0, 0, 0) == pytest.approx(2 / sqrt(105), abs=1e-15)
    assert wigner3j(0.5, 0.5, 1, 0.5, -0.5, 0) == pytest.approx(1 / sqrt(6), abs=1e-15)
    assert wigner6j(1, 1, 1, 1, 1, 1) == pytest.approx(1 / 6, abs=1e-15)
    assert wigner6j(0.5, 0.5, 1, 0.5, 0.5, 1) == pytest.approx(1 / 6, abs=1e-15)
    assert wigner3j(2, 2, 2, 1, 1, 1) == 0 and wigner3j(1, 1, 3, 0, 0, 0) == 0
    with pytest.raises(ValueError):
        wigner3j(0.3, 1, 1, 0, 0, 0)


def test_tiny_and_vanishing_symbols():
    """Values whose square underflows, and zeros that need cancellation."""
    # (j j 2j; j -j 0)^2 = (2j)!^4 / ((4j + 1)! (2j)!^2) = (2j)!^2 / (4j + 1)!
    expected = exp(lgamma(601) - lgamma(1202) / 2)
    assert expected == pytest.approx(4.58249e-182, rel=1e-5, abs=0)
    assert wigner3j(300, 300, 600, 300, -300, 0) == pytest.approx(expected, rel=1e-11, abs=0)
    # two equal rows and an odd sum of all nine j: the symbol equals minus itself
    assert wigner9j(1, 1, 1, 1, 1, 1, 1, 1, 1) == 0
    assert wigner9j(1.5, 2.5, 3, 1.5, 2.5, 3, 3, 2, 2) == 0


@pytest.mark.parametrize("j1, j2", [(7.5, 6), (3, 2.5), (12, 6), (8, 8)])
def test_3j_orthogonality(j1, j2):
    for j, jp in product(np.arange(abs(j1 - j2), j1 + j2 + 1), repeat=2):
        m = min(j, jp, 0.5 if (2 * j) % 2 else 1)
        total = sum(wigner3j(j1, j2, j, a, -m - a, m) * wigner3j(j1, j2, jp, a, -m - a, m)
                    for a in ms(j1))
        assert total * (2 * j + 1) == pytest.approx(float(j == jp), abs=1e-12)


def test_clebsch_gordan_couples_angular_momenta():
    """The CG matrix must diagonalise (J1 + J2)^2 with Condon-Shortley phases for J+."""
    j1, j2 = 1.5, 2
    a, b = spin_matrices(j1), spin_matrices(j2)
    total = [np.kron(x, np.eye(5)) + np.kron(np.eye(4), y) for x, y in zip(a, b)]
    for j in np.arange(abs(j1 - j2), j1 + j2 + 1):
        c = np.array([[clebsch_gordan(j1, x, j2, y, j, m) for m in ms(j)]
                      for x in ms(j1) for y in ms(j2)])
        for big, small in zip(total, spin_matrices(j)):
            assert np.abs(big @ c - c @ small).max() < 1e-13


def test_6j_orthogonality():
    a, b, c, d = 3, 2.5, 4.5, 4
    for f, g in product(np.arange(0.5, 7), repeat=2):
        total = sum((2 * x + 1) * wigner6j(a, b, x, c, d, f) * wigner6j(a, b, x, c, d, g)
                    for x in np.arange(0, 9) + 0.5)
        allowed = wigner6j(a, b, 3.5, c, d, f) != 0 or wigner6j(a, b, 2.5, c, d, f) != 0
        if f != g:
            assert abs(total) < 1e-13
        elif allowed:
            assert total * (2 * f + 1) == pytest.approx(1, abs=1e-12)


def test_9j_with_a_zero_is_a_6j():
    # Edmonds (6.4.14)
    a, b, c, d, e, g = 2, 1.5, 2.5, 3, 2.5, 1
    expected = ((-1) ** round(b + c + d + g) / sqrt((2 * c + 1) * (2 * g + 1))
                * wigner6j(a, b, c, e, d, g))
    assert expected != 0
    assert wigner9j(a, b, c, d, e, c, g, g, 0) == pytest.approx(expected, abs=1e-14)


@pytest.mark.parametrize("j", [0, 0.5, 3, 7.5, 12])
def test_wigner_d(j):
    from scipy.linalg import expm
    jx, jy, jz = spin_matrices(j)
    a, b, c = 0.7, 1.9, -2.2
    expected = expm(-1j * a * jz) @ expm(-1j * b * jy) @ expm(-1j * c * jz)
    assert np.abs(wigner_d(j, a, b, c) - expected).max() < 1e-12
