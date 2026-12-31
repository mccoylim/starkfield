# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Angular-momentum coupling coefficients and rotation matrices.

The 3j, 6j and 9j symbols are evaluated in exact rational arithmetic (Racah's formulas); only the
last step, one square root of a rational number, is floating point. A symbol therefore has a
relative error of about 1e-16 for any size within the range of doubles, and is exactly zero when it
vanishes. :func:`wigner_d` is ordinary floating point. All arguments may be integers or
half-integers. Phase conventions: Condon-Shortley, Edmonds (1957), "Angular Momentum in
Quantum Mechanics".
"""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from math import factorial, isqrt, ldexp, sqrt

import numpy as np

__all__ = ["wigner3j", "wigner6j", "wigner9j", "clebsch_gordan", "wigner_d"]


def _twice(x: float) -> int:
    """2x as an integer; raises if x is not a multiple of 1/2."""
    t = round(2 * x)
    if abs(2 * x - t) > 1e-9:
        raise ValueError(f"{x!r} is not an integer or half-integer")
    return t


def _triangle(a: int, b: int, c: int) -> bool:
    """Triangle and parity condition for doubled angular momenta."""
    return abs(a - b) <= c <= a + b and (a + b + c) % 2 == 0


def _delta(a: int, b: int, c: int) -> Fraction:
    """Square of the triangle coefficient, Edmonds (6.3.2), doubled arguments."""
    return Fraction(factorial((a + b - c) // 2) * factorial((a - b + c) // 2)
                    * factorial((-a + b + c) // 2), factorial((a + b + c) // 2 + 1))


def _signed_root(total: Fraction, square: Fraction) -> float:
    """total * sqrt(square), with the root taken of an exact rational number."""
    if total == 0:
        return 0.0
    value = total * total * square
    p, q = value.numerator, value.denominator
    rp, rq = isqrt(p), isqrt(q)
    if rp * rp == p and rq * rq == q:
        root = rp / rq
    else:
        # p/q itself may underflow or overflow where its root does not: bring it near 1 by 4^k
        k = (q.bit_length() - p.bit_length()) // 2
        root = ldexp(sqrt((p << 2 * k) / q if k >= 0 else p / (q << -2 * k)), -k)
    return root if total > 0 else -root


@lru_cache(maxsize=None)
def _threej(a: int, b: int, c: int, d: int, e: int, f: int) -> float:
    if d + e + f != 0 or not _triangle(a, b, c):
        return 0.0
    if abs(d) > a or abs(e) > b or abs(f) > c or (a + d) % 2 or (b + e) % 2 or (c + f) % 2:
        return 0.0
    square = _delta(a, b, c)
    for j, m in ((a, d), (b, e), (c, f)):
        square *= factorial((j + m) // 2) * factorial((j - m) // 2)
    total = Fraction(0)
    first = max(0, (b - c - d) // 2, (a - c + e) // 2)
    last = min((a + b - c) // 2, (a - d) // 2, (b + e) // 2)
    for t in range(first, last + 1):
        den = (factorial(t) * factorial((c - b + d) // 2 + t) * factorial((c - a - e) // 2 + t)
               * factorial((a + b - c) // 2 - t) * factorial((a - d) // 2 - t)
               * factorial((b + e) // 2 - t))
        total += Fraction((-1) ** t, den)
    return (-1) ** ((a - b - f) // 2) * _signed_root(total, square)


def _triads(a: int, b: int, c: int, d: int, e: int, f: int) -> tuple:
    """The four triangles of the 6j symbol {a b c; d e f}."""
    return (a, b, c), (a, e, f), (d, b, f), (d, e, c)


@lru_cache(maxsize=None)
def _racah_sum(a: int, b: int, c: int, d: int, e: int, f: int) -> Fraction:
    """The rational sum of Racah's 6j formula; the triads must be triangles."""
    low = [sum(t) // 2 for t in _triads(a, b, c, d, e, f)]
    high = [(a + b + d + e) // 2, (b + c + e + f) // 2, (c + a + f + d) // 2]
    total = Fraction(0)
    for t in range(max(low), min(high) + 1):
        den = 1
        for x in low:
            den *= factorial(t - x)
        for x in high:
            den *= factorial(x - t)
        total += Fraction((-1) ** t * factorial(t + 1), den)
    return total


@lru_cache(maxsize=None)
def _sixj(a: int, b: int, c: int, d: int, e: int, f: int) -> float:
    triads = _triads(a, b, c, d, e, f)
    if not all(_triangle(*t) for t in triads):
        return 0.0
    square = Fraction(1)
    for t in triads:
        square *= _delta(*t)
    return _signed_root(_racah_sum(a, b, c, d, e, f), square)


@lru_cache(maxsize=None)
def _ninej(a, b, c, d, e, f, g, h, i) -> float:
    """Sum over x of (-1)^2x (2x+1) {a b c; f i x} {d e f; b x h} {g h i; x a d}, in one root.

    Each triangle that contains x belongs to two of the three 6j symbols, so its square root appears
    twice and the sum is rational. The six triangles without x are the rows and columns.
    """
    lines = ((a, b, c), (d, e, f), (g, h, i), (a, d, g), (b, e, h), (c, f, i))
    if not all(_triangle(*t) for t in lines):
        return 0.0
    square = Fraction(1)
    for t in lines:
        square *= _delta(*t)
    total = Fraction(0)
    for x in range(max(abs(a - i), abs(d - h), abs(b - f)), min(a + i, d + h, b + f) + 1, 2):
        total += ((-1) ** x * (x + 1) * _delta(a, i, x) * _delta(b, f, x) * _delta(d, h, x)
                  * _racah_sum(a, b, c, f, i, x) * _racah_sum(d, e, f, b, x, h)
                  * _racah_sum(g, h, i, x, a, d))
    return _signed_root(total, square)


def wigner3j(j1: float, j2: float, j3: float, m1: float, m2: float, m3: float) -> float:
    """Wigner 3j symbol (j1 j2 j3; m1 m2 m3), Edmonds (3.7.3).

    Zero when a selection rule is violated; ``ValueError`` if an argument is not a half-integer.

    >>> round(wigner3j(3, 2, 3, 0, 0, 0), 6)
    0.19518
    """
    return _threej(*map(_twice, (j1, j2, j3, m1, m2, m3)))


def wigner6j(j1: float, j2: float, j3: float, j4: float, j5: float, j6: float) -> float:
    """Wigner 6j symbol {j1 j2 j3; j4 j5 j6}, Edmonds (6.3.7)."""
    return _sixj(*map(_twice, (j1, j2, j3, j4, j5, j6)))


def wigner9j(j1: float, j2: float, j3: float, j4: float, j5: float, j6: float,
             j7: float, j8: float, j9: float) -> float:
    """Wigner 9j symbol, rows (j1 j2 j3), (j4 j5 j6), (j7 j8 j9), Edmonds (6.4.3)."""
    return _ninej(*map(_twice, (j1, j2, j3, j4, j5, j6, j7, j8, j9)))


def clebsch_gordan(j1: float, m1: float, j2: float, m2: float, J: float, M: float) -> float:
    """Clebsch-Gordan coefficient <j1 m1 j2 m2 | J M>, Edmonds (3.7.3).

    >>> round(clebsch_gordan(0.5, 0.5, 0.5, -0.5, 1, 0), 6)
    0.707107
    """
    a, b, c, d, e, f = map(_twice, (j1, j2, J, m1, m2, M))
    if not _triangle(a, b, c) or (c + f) % 2:
        return 0.0
    return (-1) ** ((a - b + f) // 2) * sqrt(c + 1) * _threej(a, b, c, d, e, -f)


def wigner_d(j: float, alpha: float, beta: float, gamma: float) -> np.ndarray:
    """Rotation matrix D^j_{m'm} = <j m'| exp(-i alpha Jz) exp(-i beta Jy) exp(-i gamma Jz) |j m>.

    Active rotation by the z-y-z Euler angles (radians). Rows m' and columns m run from -j to j
    (ascending, as everywhere in starkfield). Returns a complex (2j+1, 2j+1) unitary matrix.
    A rotated tensor obeys R T^k_q R^-1 = sum_q' T^k_q' D^k_{q'q}.
    """
    two_j = _twice(j)
    if two_j < 0:
        raise ValueError("j must not be negative")
    m = np.arange(-two_j, two_j + 1, 2) / 2
    # exp(-i beta Jy) from the exact spectrum of Jy: stable for every j that occurs in a shell.
    ladder = np.sqrt(np.maximum(j * (j + 1) - m[:-1] * (m[:-1] + 1), 0.0))
    raising = np.diag(ladder, -1)
    values, vectors = np.linalg.eigh((raising - raising.T) / 2j)
    values = np.round(2 * values) / 2
    small_d = ((vectors * np.exp(-1j * beta * values)) @ vectors.conj().T).real
    return np.exp(-1j * alpha * m)[:, None] * small_d * np.exp(-1j * gamma * m)[None, :]
