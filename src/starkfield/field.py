# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Crystal-field parameters: conventions, units, rotations, strength and standardisation.

Parameters are ``dict[str, float]``, in cm^-1 unless a unit is given. The package convention is

    H = sum_k sum_{q=-k..k} B^k_q C^k_q,      B^k_{-q} = (-1)^q conj(B^k_q),

with Racah-normalised C^k_q (B. G. Wybourne, *Spectroscopic Properties of Rare Earths*, 1965)
and names "B44" (real part), "B44i" (imaginary part). Conventions accepted by ``convert``:

``"starkfield"`` (also "qlanth", "dieke", "reid")
    the package convention. For q > 0 it reads B (C_q + (-1)^q C_-q) + i S (C_q - (-1)^q C_-q)
    with B = Re B^k_q and S = Im B^k_q, as in the qlanth manual and code (S44 there is "B44i").
``"carnall"`` (also "wybourne-carnall")
    H = B (C_-q + (-1)^q C_q) + i S (C_-q - (-1)^q C_q) for q > 0 (C. Gorller-Walrand and
    K. Binnemans, Handbook Phys. Chem. Rare Earths 23, 121 (1996),
    10.1016/S0168-1273(96)23006-5); names "B44", "S44".
    Differs from the package convention by B^k_q = (-1)^q (B - i S).
    The name "wybourne" is refused: papers use it for both of these forms.
``"stevens"``
    B_n^m O_n^m on one J multiplet; names "B44", "B4-4". B_n^m = theta_n A_n^m<r^n>.
``"ar"`` (also "hutchings")
    A_n^m <r^n> (M. T. Hutchings, Solid State Phys. 16, 227 (1964),
    10.1016/S0081-1947(08)60517-2); names "A44", "A4-4".
``"a"``
    bare A_n^m (the point-charge lattice sums); needs ``rk`` = <r^2>, <r^4>, <r^6>. The unit is
    energy / length^n with the length of ``rk``: <r^n> in angstrom^n gives cm^-1/angstrom^n.

theta_n (n = 2, 4, 6) are the Stevens factors alpha, beta, gamma of the multiplet.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache
from math import factorial, gcd, lcm, pi, sqrt

import numpy as np
from scipy.linalg import block_diag
from scipy.ndimage import maximum_filter
from scipy.spatial.transform import Rotation

from . import constants
from ._rotations import (
    euler_matrix,
    projections,
    rotation_matrix,
    spin_matrices,
    wigner_d_rotation,
)
from .angular import wigner3j
from .symmetry import PointGroup, param_name, parse_param

_CONVENTIONS = {
    "starkfield": "starkfield", "qlanth": "starkfield", "dieke": "starkfield",
    "reid": "starkfield", "carnall": "carnall", "wybourne-carnall": "carnall",
    "stevens": "stevens", "ar": "ar", "hutchings": "ar", "a": "a",
}
# size of one unit in cm^-1
_UNITS = {"cm^-1": 1.0, "cm-1": 1.0, "meV": constants.MEV, "K": constants.K_B,
          "GHz": constants.GHZ, "THz": 1000 * constants.GHZ}

Params = dict[str, float]


def unit_factor(unit_from: str, unit_to: str) -> float:
    """Multiply a value in ``unit_from`` by this to get ``unit_to`` (cm^-1, meV, K, GHz, THz)."""
    try:
        return _UNITS[unit_from] / _UNITS[unit_to]
    except KeyError as err:
        bad = err.args[0]
        near = [u for u in _UNITS if u.lower() == str(bad).lower()]
        hint = f"did you mean {near[0]!r}?" if near else f"use one of {list(_UNITS)}"
        raise ValueError(f"unknown unit {bad!r}; {hint}") from None


def _convention(name: str) -> str:
    if name.lower() == "wybourne":
        raise ValueError(
            "convention 'wybourne' is ambiguous, papers use it for two forms that differ in signs:\n"
            "'starkfield': B^k_q C_q + (-1)^q conj(B^k_q) C_-q, with B^k_q = B + iS;\n"
            "'carnall': B (C_-q + (-1)^q C_q) + iS (C_-q - (-1)^q C_q), as printed by Carnall et al.\n"
            "They agree for real parameters with even q.")
    try:
        return _CONVENTIONS[name.lower()]
    except KeyError:
        known = sorted(_CONVENTIONS)
        raise ValueError(f"unknown convention {name!r}; use one of {known}") from None


# ---------------------------------------------------------------- Stevens operators

def tesseral_polynomial(n: int, m: int) -> dict[int, int]:
    """p_nm of the Cartesian harmonic r^(n-|m|) p_nm(z/r) Re or Im (x+iy)^|m|.

    Returns {power of z: coefficient}: d^|m| P_n / dz^|m| scaled to coprime integers, e.g.
    p_40 = 35 z^4 - 30 z^2 r^2 + 3 r^4.
    """
    m = abs(m)
    coefficients = _legendre_derivative(n, m)
    scale = lcm(*(c.denominator for c in coefficients.values()))
    integers = {p: int(c * scale) for p, c in coefficients.items()}
    common = gcd(*integers.values())
    return {p: c // common for p, c in integers.items()}


def _legendre_derivative(n: int, m: int) -> dict[int, Fraction]:
    out = {}
    for s in range((n - m) // 2 + 1):
        power = n - 2 * s
        value = Fraction((-1) ** s * factorial(2 * n - 2 * s),
                         2**n * factorial(s) * factorial(n - s) * factorial(power - m))
        out[power - m] = value
    return out


@lru_cache(maxsize=None)
def stevens_lambda(n: int, m: int) -> float:
    """lambda_nm with A_n^{+-m}<r^n> = lambda_nm |B^n_m part|, i.e. B_n^m = lambda_nm theta_n B.

    lambda_nm = (2 - delta_m0) sqrt((n-m)!/(n+m)!) c_nm, where d^m P_n/dz^m = c_nm p_nm. It
    follows from r^n (C_-m + (-1)^m C_m) = lambda_nm r^(n-m) p_nm Re (x+iy)^m.
    """
    m = abs(m)
    top = n - m
    c = _legendre_derivative(n, m)[top] / tesseral_polynomial(n, m)[top]
    return (2 if m else 1) * sqrt(Fraction(factorial(n - m), factorial(n + m))) * float(c)


@lru_cache(maxsize=None)
def _ladder_polynomial(n: int, m: int) -> dict[tuple[int, int], Fraction]:
    """h(z, X) with T^n_m ~ J+^m h(Jz), X = J(J+1), as {(power of z, power of X): coeff}.

    Start from T^n_n = J+^n and lower with [J-, J+^q h(Jz)] =
    J+^(q-1) {[X - (z+q-1)(z+q)] h(z) - [X - z(z-1)] h(z-1)}.
    """
    h = {(0, 0): Fraction(1)}
    for q in range(n, m, -1):
        shifted: dict = {}                               # h(z - 1)
        for (i, j), c in h.items():
            for a in range(i + 1):
                term = c * factorial(i) / (factorial(a) * factorial(i - a)) * (-1) ** (i - a)
                shifted[a, j] = shifted.get((a, j), 0) + term
        new: dict = {}
        for poly, factor in ((h, {(0, 1): 1, (2, 0): -1, (1, 0): -(2 * q - 1),
                                  (0, 0): -q * (q - 1)}),
                             (shifted, {(0, 1): -1, (2, 0): 1, (1, 0): -1})):
            for (i, j), c in poly.items():
                for (a, b), f in factor.items():
                    new[i + a, j + b] = new.get((i + a, j + b), 0) + c * f
        h = {key: c for key, c in new.items() if c}
    scale = tesseral_polynomial(n, m)[n - m] / h[n - m, 0]
    return {key: c * scale for key, c in h.items()}


def stevens_operator(j: float, n: int, m: int) -> np.ndarray:
    """Stevens operator O_n^m on the multiplet J (basis M = -J..J), Hutchings normalisation.

    O_n^{|m|} = (J+^|m| h + h J-^|m|)/2 and O_n^{-|m|} = (J+^|m| h - h J-^|m|)/2i with h an
    exact polynomial in Jz and J(J+1), e.g. O_2^0 = 3 Jz^2 - J(J+1).
    """
    a = abs(m)
    x = Fraction(int(round(2 * j)) * (int(round(2 * j)) + 2), 4)
    values = [
        float(sum(c * Fraction(int(round(2 * z)), 2) ** i * x**p
                  for (i, p), c in _ladder_polynomial(n, a).items()))
        for z in projections(j)
    ]
    h = np.diag(values).astype(complex)
    jx, jy, _ = spin_matrices(j)
    ladder = np.linalg.matrix_power(jx + 1j * jy, a) @ h
    if m == 0:
        return h
    if m > 0:
        return (ladder + ladder.conj().T) / 2
    return (ladder - ladder.conj().T) / 2j


# ---------------------------------------------------------------- conversions

def _by_rank(values, what: str) -> dict[int, float]:
    """{2: x, 4: y, 6: z} from a mapping or a sequence of three."""
    if values is None:
        raise ValueError(f"this convention needs {what} for n = 2, 4, 6")
    out = dict(values) if isinstance(values, dict) else dict(zip((2, 4, 6), values))
    _check_finite(out, what)
    return out


def _check_finite(values: dict, what: str = "parameters") -> None:
    bad = [str(name) for name, value in values.items() if not np.isfinite(value)]
    if bad:
        raise ValueError(f"{what} must be finite: {', '.join(bad)}")


def _stevens_factors(ion, theta, level) -> dict[int, float]:
    if theta is None and ion is not None:
        theta = ion.stevens_factors() if level is None else ion.stevens_factors(level)
    return _by_rank(theta, "theta (or ion)")


def _parse_nm(name: str, prefix: str) -> tuple[int, int]:
    match = re.fullmatch(f"{prefix}([1-9])(0|-?[1-9])", name)
    if not match or abs(int(match[2])) > int(match[1]):
        raise ValueError(f"not a {prefix}_n^m parameter name: {name!r}")
    return int(match[1]), int(match[2])


def _parse(name: str, convention: str) -> tuple[int, int, bool]:
    """(k, q >= 0, imaginary part?) of a parameter name of any convention."""
    if convention == "starkfield":
        return parse_param(name)
    if convention == "carnall":
        prefix = "S" if name.startswith("S") else "B"
        k, q, imag = parse_param(name, prefix)
        if imag or (prefix == "S" and q == 0):
            raise ValueError(f"no parameter {name!r} in the carnall convention")
        return k, q, prefix == "S"
    n, m = _parse_nm(name, "B" if convention == "stevens" else "A")
    return n, abs(m), m < 0


def _of_rank(table: dict, n: int, what: str) -> float:
    if n not in table:
        raise ValueError(f"no {what} for rank {n}")
    return table[n]


def _scale(convention: str, n: int, theta, rk) -> float:
    """Factor from A_n^m<r^n> to the parameter of an operator-equivalent convention."""
    if convention == "ar":
        return 1.0
    if convention == "stevens":
        return _of_rank(theta, n, "theta")
    moment = _of_rank(rk, n, "<r^n>")
    if moment == 0:
        raise ValueError(f"<r^{n}> = 0")
    return 1.0 / moment


def _to_complex(params: Params, convention: str, theta=None, rk=None) -> dict:
    """{(k, q >= 0): B^k_q} in the package convention."""
    _check_finite(params)
    out: dict[tuple[int, int], complex] = {}
    for name, value in params.items():
        k, q, imag = _parse(name, convention)
        if convention != "starkfield":                    # B^k_q = (-1)^q (B - i S) / factor
            factor = 1.0
            if convention != "carnall":
                factor = _scale(convention, k, theta, rk) * stevens_lambda(k, q)
            if factor == 0:
                if value != 0:
                    raise ValueError(f"theta_{k} = 0, so {name} cannot be non-zero")
                continue
            value = (-1) ** q * (-value if imag else value) / factor
        out[k, q] = out.get((k, q), 0) + (1j * value if imag else value)
    return out


def _from_complex(field: dict, convention: str, theta=None, rk=None) -> Params:
    out: Params = {}
    for (k, q), value in sorted(field.items()):
        re_, im = float(np.real(value)), float(np.imag(value))
        if convention == "starkfield":
            out[param_name(k, q)] = re_
            if im:
                out[param_name(k, q, True)] = im
        elif convention == "carnall":
            out[f"B{k}{q}"] = (-1) ** q * re_
            if im:
                out[f"S{k}{q}"] = -((-1) ** q) * im
        else:
            prefix = "B" if convention == "stevens" else "A"
            factor = _scale(convention, k, theta, rk) * stevens_lambda(k, q) * (-1) ** q
            if abs(factor) < 1e-11 and (re_ or im):     # it would be written as 0, or left out
                raise ValueError(f"the Stevens factor theta_{k} is 0 in this level (as for every "
                                 f"rank of an S state such as Gd3+), so {param_name(k, q)} = "
                                 f"{re_ if re_ else im:g} cannot be written as a Stevens "
                                 "parameter. Keep it in another convention.")
            out[f"{prefix}{k}{q}"] = factor * re_
            if im:
                out[f"{prefix}{k}-{q}"] = -factor * im
    return out


def convert(params: Params, from_: str, to: str, ion=None, *, theta=None, rk=None,
            level=None, unit_from: str = "cm^-1", unit_to: str = "cm^-1") -> Params:
    """Convert parameters between conventions (see the module docstring) and units.

    ``theta`` = (alpha, beta, gamma), or ``ion`` with ``ion.stevens_factors(level)``, is needed
    for "stevens"; ``rk`` = (<r^2>, <r^4>, <r^6>) for "a".

    >>> convert({"A20": 1.0}, "ar", "starkfield")
    {'B20': 2.0}
    """
    source, target = _convention(from_), _convention(to)
    needs_theta = "stevens" in (source, target)
    theta = _stevens_factors(ion, theta, level) if needs_theta else None
    rk = _by_rank(rk, "rk") if "a" in (source, target) else None
    out = _from_complex(_to_complex(params, source, theta, rk), target, theta, rk)
    factor = unit_factor(unit_from, unit_to)
    return {name: value * factor for name, value in out.items()}


# ---------------------------------------------------------------- rotations and strength

def _full_vector(field: dict, k: int) -> np.ndarray:
    v = np.zeros(2 * k + 1, complex)
    for q in range(k + 1):
        value = field.get((k, q), 0)
        v[k + q] = value
        v[k - q] = (-1) ** q * np.conj(value)
    return v


def _clean(field: dict) -> Params:
    """Package-convention dict without rounding noise."""
    scale = max((abs(v) for v in field.values()), default=0)
    out: Params = {}
    for (k, q), value in sorted(field.items()):
        for imag, part in ((False, value.real), (True, value.imag)):
            if abs(part) > 1e-14 * scale and not (imag and q == 0):
                out[param_name(k, q, imag)] = float(part)
    return out


@np.errstate(under="ignore")
def rotate(params: Params, rotation) -> Params:
    """Parameters of the field rotated actively, V'(r) = V(R^-1 r); levels are unchanged.

    ``rotation`` is a 3x3 orthogonal matrix or Euler angles (alpha, beta, gamma) in radians,
    R = Rz(alpha) Ry(beta) Rz(gamma). Then H' = D^J(R) H D^J(R)^+ on every multiplet. An
    improper R includes the factor (-1)^k.
    """
    r = np.asarray(rotation, float)
    if r.shape == (3,):
        r = euler_matrix(*r)
    if not np.allclose(r @ r.T, np.eye(3), atol=1e-8):
        raise ValueError("rotation must be an orthogonal 3x3 matrix or three Euler angles")
    det = round(np.linalg.det(r))
    field = _to_complex(params, "starkfield")
    out = {}
    for k in sorted({k for k, _ in field}):
        full = det**k * wigner_d_rotation(k, det * r) @ _full_vector(field, k)
        out.update({(k, q): full[k + q] for q in range(k + 1)})
    return _clean(out)


@np.errstate(under="ignore")
def strength(params: Params) -> dict[str, float]:
    """Rotation-invariant strengths (cm^-1) of the ranks present.

    S_k = [sum_q |B^k_q|^2 / (2k+1)]^(1/2) and S = [sum_k S_k^2 / 3]^(1/2) (N. C. Chang,
    J. B. Gruber, R. P. Leavitt, C. A. Morrison, J. Chem. Phys. 76, 3877 (1982),
    10.1063/1.443530). Nv = [4 pi sum_kq |B^k_q|^2 / (2k+1)]^(1/2) (F. Auzel, O. L. Malta,
    J. Physique 44, 201 (1983), 10.1051/jphys:01983004402020100). The sums run over q = -k..k.
    """
    field = _to_complex(params, "starkfield")
    squares = {k: float(np.sum(np.abs(_full_vector(field, k)) ** 2)) / (2 * k + 1)
               for k in sorted({k for k, _ in field})}
    total = sum(squares.values())
    out = {"Nv": sqrt(4 * pi * total), "S": sqrt(total / 3)}
    out.update({f"S{k}": sqrt(v) for k, v in squares.items()})
    return out


@lru_cache(maxsize=None)
def _threej_table(k1: int, k2: int, k3: int) -> np.ndarray:
    """3j symbols (k1 k2 k3; q1 q2 q3), each axis running over q = -k..k."""
    return np.array([[[wigner3j(k1, k2, k3, a, b, c) for c in range(-k3, k3 + 1)]
                      for b in range(-k2, k2 + 1)] for a in range(-k1, k1 + 1)])


@np.errstate(under="ignore")
def _third_order(params: Params, errors: dict[int, float]) -> dict[tuple, tuple[float, float]]:
    """Signed rotation invariants of third order: {(k1, k2, k3): (value, difference allowed)}.

    I(k1,k2,k3) = sum (k1 k2 k3; q1 q2 q3) B^k1_q1 B^k2_q2 B^k3_q3, for the ranks of ``errors``
    with k1 <= k2 <= k3, the triangle rule and k1+k2+k3 even. It is real, unchanged by rotations
    and reverses its sign with the field; with mixed ranks it also feels their relative orientation.
    ``errors`` : {k: error allowed in the strength S_k}. The difference allowed in I is what errors
    of length sqrt(2k+1) errors[k] in the three tensors can make (propagation through the product).
    """
    field = _to_complex(params, "starkfield")
    out = {}
    for ranks in itertools.combinations_with_replacement(sorted(errors), 3):
        if ranks[2] > ranks[0] + ranks[1] or sum(ranks) % 2:
            continue
        table = _threej_table(*ranks)
        a, b, c = (_full_vector(field, k) for k in ranks)
        da, db, dc = (sqrt(2 * k + 1) * errors[k] for k in ranks)
        first = (da * np.linalg.norm(np.einsum("abc,b,c->a", table, b, c))
                 + db * np.linalg.norm(np.einsum("abc,a,c->b", table, a, c))
                 + dc * np.linalg.norm(np.einsum("abc,a,b->c", table, a, b)))
        # |sum 3j a b c| <= |a| |b| |c| / sqrt(2 k_max + 1) bounds the terms of higher order
        na, nb, nc = (np.linalg.norm(v) for v in (a, b, c))
        higher = da * db * nc + da * nb * dc + na * db * dc + da * db * dc
        higher /= sqrt(2 * ranks[2] + 1)
        value = np.einsum("abc,a,b,c->", table, a, b, c).real
        out[ranks] = float(value), float(first + higher)
    return out


@lru_cache(maxsize=None)
def _turning(ranks: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For the B^k_q of ``ranks`` in one vector: q, the matrices Jx, Jy, Jz, and D(Ry(beta)) for 25
    angles beta from 0 to pi."""
    spins = np.array([block_diag(*[spin_matrices(k)[a] for k in ranks]) for a in range(3)])
    tilts = np.array([block_diag(*[wigner_d_rotation(k, euler_matrix(0, beta, 0)) for k in ranks])
                      for beta in np.linspace(0, pi, 25)])
    return np.diag(spins[2]).real.astype(int), spins, tilts


@np.errstate(under="ignore")
def _find_rotation(a: Params, b: Params, errors: dict[int, float]) -> np.ndarray | None:
    """A rotation matrix R that turns the field ``a`` into ``b``, or None if none was found.

    It turns one into the other if |D^k(R) a^k - b^k| <= sqrt(2k+1) errors[k] for every rank k of
    ``errors``, as if the strengths S_k had these errors. None does not prove that there is no R.

    The overlap sum_k <b^k, D^k(R) a^k>, each rank in units of its allowed difference, is computed
    on a grid of 7.5 degrees in the Euler angles (it is a Fourier series in two of them).
    Gauss-Newton steps then reduce the difference from each maximum of the grid, highest first.
    """
    ranks = tuple(sorted(errors))
    if not ranks:
        return np.eye(3)
    q, spins, tilts = _turning(ranks)
    allowed = np.concatenate([np.full(2 * k + 1, sqrt(2 * k + 1) * errors[k]) for k in ranks])
    x, y = (np.concatenate([_full_vector(field, k) for k in ranks]) / allowed
            for field in (_to_complex(a, "starkfield"), _to_complex(b, "starkfield")))
    first = np.flatnonzero(np.diff(q, prepend=q[0] + 1) < 1)            # where each rank begins

    def agree(v):
        return np.all(np.add.reduceat(np.abs(v - y) ** 2, first, axis=-1) <= 1, axis=-1)

    if agree(x):
        return np.eye(3)
    n = 48                                          # steps of alpha and gamma
    series = np.zeros((len(tilts), n, n), complex)
    np.add.at(series, (slice(None), q[:, None] % n, q % n), y.conj()[:, None] * tilts * x)
    overlap = np.fft.fft2(series).real
    # a point of the grid is within 8.4 degrees of R, so its overlap is at least 0.64 |b|^2
    peaks = np.argwhere((overlap == maximum_filter(overlap, 3, mode=("nearest", "wrap", "wrap")))
                        & (overlap > 0.6 * np.linalg.norm(y) ** 2))
    peaks = peaks[np.argsort(-overlap[tuple(peaks.T)], kind="stable")]
    if not len(peaks):                              # nowhere near: nothing to refine
        return None
    for part in np.split(peaks, range(32, len(peaks), 32)):
        beta, alpha, gamma = part.T * np.array([[pi / (len(tilts) - 1)], [2 * pi / n], [2 * pi / n]])
        turn = Rotation.from_euler("ZYZ", np.transpose([alpha, beta, gamma]))
        v = np.exp(-1j * np.outer(gamma, q)) * x
        v = np.exp(-1j * np.outer(alpha, q)) * np.einsum("nij,nj->ni", tilts[part[:, 0]], v)
        for _ in range(12):
            if (good := agree(v)).any():
                return turn[int(good.argmax())].as_matrix()
            slope = -1j * np.einsum("aij,nj->nai", spins, v)             # dv/d(angle about x, y, z)
            normal = np.einsum("nai,nbi->nab", slope.conj(), slope).real
            right = np.einsum("nai,ni->na", slope.conj(), y - v).real
            step = np.einsum("nab,nb->na", np.linalg.pinv(normal, 1e-9, hermitian=True), right)
            step /= np.maximum(1, np.linalg.norm(step, axis=1, keepdims=True) / 0.3)
            turn = Rotation.from_rotvec(step) * turn
            generator, term = -1j * np.einsum("na,aij->nij", step, spins), v
            for i in range(1, 19):                                      # v = exp(generator) v
                term = np.einsum("nij,nj->ni", generator, term) / i
                v = v + term
    return None


def rescale(params: Params, ion_from=None, ion_to=None, *, rk_from, rk_to,
            theta_from=None, theta_to=None, convention: str = "starkfield") -> Params:
    """Point-charge estimate of the parameters of a second ion on the same site.

    B^k_q scales as <r^k>, and Stevens parameters as theta_k <r^k>; bare A_n^m ("a") do not
    change. ``rk_from``, ``rk_to``: (<r^2>, <r^4>, <r^6>) in the same unit. The ions are only
    used for ``stevens_factors()`` when theta is not given. Lattice relaxation and shielding
    differences are not included. Only the ranks present in ``params`` are used; a Stevens
    parameter of an ion whose theta_k is zero (k > 2J) does not determine the field.
    """
    convention = _convention(convention)
    _check_finite(params)
    ranks = {name: _parse(name, convention)[0] for name in params}
    if convention == "a":
        return dict(params)
    tables = [(_by_rank(rk_from, "rk_from"), _by_rank(rk_to, "rk_to"), "<r^{}>")]
    if convention == "stevens":
        tables.append((_stevens_factors(ion_from, theta_from, None),
                       _stevens_factors(ion_to, theta_to, None), "theta_{}"))
    out = {}
    for name, value in params.items():
        k = ranks[name]
        for old, new, what in tables:
            symbol = what.format(k)
            before, after = _of_rank(old, k, symbol), _of_rank(new, k, symbol)
            if value and before == 0:
                raise ValueError(f"{symbol} = 0 for the first ion, so {name} cannot be rescaled")
            value = value * after / before if value else 0.0
        out[name] = value
    return out


# ---------------------------------------------------------------- choice of axes

def _cube_rotations() -> list[np.ndarray]:
    """The 24 proper axis relabellings."""
    out = [np.eye(3)]
    gens = [rotation_matrix((0, 0, 1), pi / 2), rotation_matrix((1, 1, 1), 2 * pi / 3)]
    for a in out:
        for g in gens:
            b = np.round(a @ g)
            if not any(np.allclose(b, c) for c in out):
                out.append(b)
    return out


def _score(params: Params) -> float:
    """A fixed generic linear functional, used to pick one of several equivalent sets."""
    def weight(name):
        k, q, imag = parse_param(name)
        return np.random.default_rng(100 * k + 10 * q + imag).random()

    return sum(weight(name) * value for name, value in params.items())


def _rank2_tensor(field: dict) -> np.ndarray:
    """Q with sum_q B^2_q C^2_q = r.Q.r / r^2."""
    b0, b1, b2 = (field.get((2, q), 0) for q in range(3))
    b0, h = np.real(b0), sqrt(6) / 2
    xy, xz, yz = -h * np.imag(b2), -h * np.real(b1), h * np.imag(b1)
    return np.array([[-b0 / 2 + h * np.real(b2), xy, xz],
                     [xy, -b0 / 2 - h * np.real(b2), yz],
                     [xz, yz, b0]])


@np.errstate(under="ignore")
def standardise(params: Params) -> tuple[Params, np.ndarray]:
    """Standard choice of axes; returns (new parameters, rotation R) with the same levels.

    The rank-2 tensor is diagonalised (B21 = 0, B22 real) and the axes are ordered so that
    0 <= B22/B20 <= 1/sqrt(6) (C. Rudowicz and R. Bramley, J. Chem. Phys. 83, 5192 (1985),
    10.1063/1.449731).
    This removes up to three parameters for triclinic sites. Remaining sign choices, and the
    rotation about z when rank 2 is axial or zero, are fixed by a rule that depends only on the
    field, so two rotated copies give the same result. For a monoclinic site the unique axis
    may move away from z. A field with no rank-2 part keeps its z axis.
    """
    field = _to_complex(params, "starkfield")
    q_tensor = _rank2_tensor(field)
    size = max((abs(v) for v in field.values()), default=0)
    tol = 1e-9 * max(size, 1e-300)
    if np.abs(q_tensor).max() > tol:
        values, vectors = np.linalg.eigh(q_tensor)
        frames = []
        for rot in _cube_rotations():
            frame = rot @ vectors.T * np.linalg.det(vectors)   # rows: new x, y, z
            diagonal = np.abs(np.diag(frame @ q_tensor @ frame.T))
            if diagonal[0] <= diagonal[1] + tol and diagonal[1] <= diagonal[2] + tol:
                frames.append(frame)
        axial = np.ptp(values[:2]) < tol or np.ptp(values[1:]) < tol
    else:
        frames = [np.eye(3), rotation_matrix((1, 0, 0), pi)]
        axial = True

    candidates = []
    for frame in frames:
        turned = rotate(params, frame)
        if not axial:
            candidates.append((turned, frame))
            continue
        first = next(((k, q) for (k, q), v in sorted(_to_complex(turned, "starkfield").items())
                      if q and abs(v) > 1e-8 * size), None)
        if first is None:
            candidates.append((turned, frame))
            continue
        value, q = _to_complex(turned, "starkfield")[first], first[1]
        for m in range(q):                  # all rotations about z making that B^k_q positive
            z = rotation_matrix((0, 0, 1), (np.angle(value) + 2 * pi * m) / q)
            candidates.append((rotate(params, z @ frame), z @ frame))
    best, frame = max(candidates, key=lambda c: _score(c[0]))
    return {name: v for name, v in best.items() if abs(v) > 1e-12 * size}, frame


@np.errstate(under="ignore")
def equivalent_solutions(params: Params, group=None) -> list[tuple[Params, np.ndarray]]:
    """Other parameter sets with exactly the same levels, from re-labelling the axes.

    Without ``group``: the 24 proper permutations of x, y, z. With a ``PointGroup`` (or name):
    also turns by multiples of 30 and 45 degrees about z, keeping only the sets that have the
    form the group allows in its setting, ties included. Returns [(params, R)], the input first
    (with a group: checked, and with its tied parameters filled in, as in ``CrystalField``).
    """
    rotations = _cube_rotations()
    if group is not None:
        group = PointGroup(group) if isinstance(group, str) else group
        params = CrystalField(params, group).params
        flip = rotation_matrix((1, 0, 0), pi)
        for step in (pi / 6, pi / 4):
            for i in range(1, int(round(2 * pi / step))):
                z = rotation_matrix((0, 0, 1), i * step)
                rotations += [z, z @ flip]
        form = _GroupForm(group, kmax=max((parse_param(n)[0] for n in params), default=2))
    size = max((abs(v) for v in params.values()), default=0)
    out: list[tuple[Params, np.ndarray]] = []
    for r in rotations:
        turned = {n: v for n, v in rotate(params, r).items() if abs(v) > 1e-10 * size}
        if group is not None and form.problem(turned):
            continue
        if not any(all(abs(turned.get(n, 0) - other.get(n, 0)) <= 1e-8 * size
                       for n in set(turned) | set(other)) for other, _ in out):
            out.append((turned, r))
    return out


class _GroupForm:
    """The parameters a group allows and ties, up to rank ``kmax`` (package convention)."""

    def __init__(self, group: PointGroup, kmax: int):
        self.name = group.name
        self.allowed = set(group.allowed_parameters(kmax, odd=True))
        self.ties = group.constraints(kmax, odd=True)

    def tied_values(self, values: Params) -> Params:
        return {name: sum(c * values.get(free, 0.0) for free, c in tie.items())
                for name, tie in self.ties.items()}

    def problem(self, values: Params) -> str:
        """Why ``values`` is not invariant under the group ("" if it is, to 0.5 % in the ties)."""
        noise = 1e-9 * max((abs(v) for v in values.values()), default=0)
        forbidden = sorted(n for n, v in values.items() if n not in self.allowed and abs(v) > noise)
        if forbidden:
            return f"not allowed in {self.name}: {', '.join(forbidden)}"
        for name, expected in self.tied_values(values).items():
            given = values.get(name, 0.0)
            if abs(given - expected) > 5e-3 * max(abs(given), abs(expected)) + noise:
                return f"{self.name} requires {name} = {expected:.6g}"
        return ""


# ---------------------------------------------------------------- parameter set with context

@dataclass
class CrystalField:
    """A parameter set with its site group, convention and literature source (cm^-1).

    With a ``group``, parameters that the symmetry forbids raise ``ValueError``; tied ones
    (e.g. B44 in O_h) are filled in if missing, or checked to 0.5 % (published values are
    rounded). ``length`` is the length unit of bare A_n^m (convention "a"), "angstrom" or "a0";
    their unit is cm^-1/length^n. It has no meaning in the other conventions.

    >>> round(CrystalField({"B40": 100.0}, group="Oh").params["B44"], 4)
    59.7614
    """

    params: Params
    group: PointGroup | str | None = None
    convention: str = "starkfield"
    source: str = ""
    length: str = "angstrom"

    def __post_init__(self):
        self.convention = _convention(self.convention)
        if self.length not in ("angstrom", "a0"):
            raise ValueError(f"length must be 'angstrom' or 'a0', not {self.length!r}")
        self.params = {name: float(v) for name, v in self.params.items()}
        if isinstance(self.group, str):
            self.group = PointGroup(self.group)
        # ties act within one rank, where theta_n and <r^n> cancel: use 1 for both
        ones = {n: 1.0 for n in range(1, 10)}
        field = _to_complex(self.params, self.convention, ones, ones)
        if self.group is None:
            return
        form = _GroupForm(self.group, max((k for k, _ in field), default=2))
        ours = _from_complex(field, "starkfield")
        given = {param_name(*_parse(name, self.convention)) for name in self.params}
        filled = {n: v for n, v in form.tied_values(ours).items() if v and n not in given}
        problem = form.problem(ours | filled)
        if problem:
            raise ValueError(problem)
        extra = _from_complex(_to_complex(filled, "starkfield"), self.convention, ones, ones)
        for name, value in extra.items():          # real and imaginary parts are filled separately
            if value and name not in self.params:
                self.params[name] = value

    def to(self, convention: str, ion=None, *, theta=None, rk=None,
           length: str | None = None) -> CrystalField:
        """The same field in another convention; for "a", ``rk`` is in ``length``^n."""
        length = length or self.length
        if self.convention == "a" and length != self.length:
            raise ValueError(f"these A_n^m are per {self.length}^n and rk must be in the same "
                             "length unit; convert to 'ar' first")
        params = convert(self.params, self.convention, convention, ion, theta=theta, rk=rk)
        return replace(self, params=params, convention=convention, length=length)

    def rotate(self, rotation) -> CrystalField:
        """Rotated copy (package convention only; the group is dropped, its axes moved)."""
        return CrystalField(rotate(self._package_params(), rotation), source=self.source)

    def strength(self) -> dict[str, float]:
        """See ``strength``."""
        return strength(self._package_params())

    def _package_params(self) -> Params:
        if self.convention in ("stevens", "a"):
            raise ValueError("convert to 'starkfield' first (needs theta or <r^n>)")
        return convert(self.params, self.convention, "starkfield")

    def _rows(self, unit: str):
        factor = unit_factor("cm^-1", unit)
        return [(name, value * factor) for name, value in self.params.items()]

    def to_text(self, unit: str = "cm^-1") -> str:
        """Plain-text table. Bare A_n^m ("a") are given per length^n, n being the rank."""
        per_length = f"/{self.length}^n" if self.convention == "a" else ""
        head = [f"# point group: {self.group.name if self.group else 'not given'}",
                f"# convention: {self.convention}; unit: {unit}{per_length}"]
        if self.source:
            head.append(f"# source: {self.source}")
        return "\n".join(head + [f"{name:<6s}{value:>16.8g}" for name, value in self._rows(unit)])

    def to_latex(self, unit: str = "cm^-1") -> str:
        """LaTeX tabular, units as in ``to_text``."""
        unit_tex = {"cm^-1": r"cm$^{-1}$", "cm-1": r"cm$^{-1}$"}.get(unit, unit)
        if self.convention == "a":
            unit_tex += {"angstrom": r"/\AA$^n$", "a0": "/$a_0^n$"}[self.length]
        lines = [r"\begin{tabular}{lr}", r"\hline", rf"Parameter & Value ({unit_tex}) \\",
                 r"\hline"]
        for name, value in self._rows(unit):
            letter, k, rest = name[0], name[1], name[2:]
            if self.convention in ("stevens", "ar", "a"):
                symbol = f"{letter}_{{{k}}}^{{{rest}}}"
            else:
                symbol = f"{letter}^{{{k}}}_{{{rest.rstrip('i')}}}"
                if rest.endswith("i"):
                    symbol = rf"\mathrm{{Im}}\,{symbol}"
            angle = r"\langle r^{" + k + r"}\rangle" if self.convention == "ar" else ""
            lines.append(rf"${symbol}{angle}$ & {value:.6g} \\")
        return "\n".join(lines + [r"\hline", r"\end{tabular}"])
