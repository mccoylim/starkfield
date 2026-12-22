"""Crystal-field parameters: conventions, units, rotations, strength and standardisation.

Parameters are ``dict[str, float]``, in cm^-1 unless a unit is given. The package convention is

    H = sum_k sum_{q=-k..k} B^k_q C^k_q,      B^k_{-q} = (-1)^q conj(B^k_q),

with Racah-normalised C^k_q (B. G. Wybourne, *Spectroscopic Properties of Rare Earths*, 1965)
and names "B44" (real part), "B44i" (imaginary part). Other conventions accepted by ``convert``:

``"wybourne"`` (also "reid", "dieke")
    the package convention.
``"qlanth"``
    H = B_qk (C_q + (-1)^q C_-q) + i S_qk (C_q - (-1)^q C_-q), as in the qlanth manual and code;
    names "B44", "S44" (rank first). Numerically B = Re B^k_q and S = Im B^k_q.
``"carnall"``
    H = B (C_-q + (-1)^q C_q) + i S (C_-q - (-1)^q C_q) for q > 0 (C. Gorller-Walrand and
    K. Binnemans, Handbook Phys. Chem. Rare Earths 23, 121 (1996)); names "B44", "S44".
    Differs from the package convention by B^k_q = (-1)^q (B - i S).
``"stevens"``
    B_n^m O_n^m on one J multiplet; names "B44", "B4-4". B_n^m = theta_n A_n^m<r^n>.
``"ar"`` (also "hutchings")
    A_n^m <r^n> (M. T. Hutchings, Solid State Phys. 16, 227 (1964)); names "A44", "A4-4".
``"a"``
    bare A_n^m (the point-charge lattice sums); needs ``rk`` = <r^2>, <r^4>, <r^6>.

theta_n (n = 2, 4, 6) are the Stevens factors alpha, beta, gamma of the multiplet.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache
from math import factorial, gcd, lcm, pi, sqrt

import numpy as np

from . import constants
from ._rotations import (
    euler_matrix,
    projections,
    rotation_matrix,
    spin_matrices,
    wigner_d_rotation,
)
from .symmetry import PointGroup, param_name, parse_param

_CONVENTIONS = {
    "wybourne": "wybourne", "reid": "wybourne", "dieke": "wybourne", "starkfield": "wybourne",
    "qlanth": "qlanth", "carnall": "carnall", "wybourne-carnall": "carnall",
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
        raise ValueError(f"unknown unit {err.args[0]!r}; use one of {list(_UNITS)}") from None


def _convention(name: str) -> str:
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
    return dict(values) if isinstance(values, dict) else dict(zip((2, 4, 6), values))


def _stevens_factors(ion, theta, level) -> dict[int, float]:
    if theta is None and ion is not None:
        theta = ion.stevens_factors() if level is None else ion.stevens_factors(level)
    return _by_rank(theta, "theta (or ion)")


def _parse_nm(name: str, prefix: str) -> tuple[int, int]:
    match = re.fullmatch(f"{prefix}([1-9])(-?[0-9])", name)
    if not match or abs(int(match[2])) > int(match[1]):
        raise ValueError(f"not a {prefix}_n^m parameter name: {name!r}")
    return int(match[1]), int(match[2])


def _scale(convention: str, n: int, theta, rk) -> float:
    """Factor from A_n^m<r^n> to the parameter of an operator-equivalent convention."""
    if convention == "ar":
        return 1.0
    table = theta if convention == "stevens" else rk
    if n not in table:
        raise ValueError(f"no {'theta' if convention == 'stevens' else '<r^n>'} for rank {n}")
    if convention == "stevens":
        return table[n]
    return 1.0 / table[n]


def _to_complex(params: Params, convention: str, theta=None, rk=None) -> dict:
    """{(k, q >= 0): B^k_q} in the package convention."""
    out: dict[tuple[int, int], complex] = {}

    def add(k, q, value):
        out[k, q] = out.get((k, q), 0) + value

    for name, value in params.items():
        if convention == "wybourne":
            k, q, imag = parse_param(name)
            add(k, q, 1j * value if imag else value)
        elif convention in ("qlanth", "carnall"):
            prefix = "S" if name.startswith("S") else "B"
            k, q, imag = parse_param(name, prefix)
            if imag or (prefix == "S" and q == 0):
                raise ValueError(f"no parameter {name!r} in the {convention} convention")
            part = 1j * value if prefix == "S" else value
            if convention == "carnall" and q:
                part = (-1) ** q * np.conj(part)
            add(k, q, part)
        else:
            prefix = "B" if convention == "stevens" else "A"
            n, m = _parse_nm(name, prefix)
            factor = _scale(convention, n, theta, rk) * stevens_lambda(n, m)
            if factor == 0:
                if value != 0:
                    raise ValueError(f"theta_{n} = 0, so {name} cannot be non-zero")
                continue
            part = (-1) ** m * value / factor
            add(n, abs(m), part if m >= 0 else -1j * part)
    return out


def _from_complex(field: dict, convention: str, theta=None, rk=None) -> Params:
    out: Params = {}
    for (k, q), value in sorted(field.items()):
        re_, im = float(np.real(value)), float(np.imag(value))
        if convention == "wybourne":
            out[param_name(k, q)] = re_
            if im:
                out[param_name(k, q, True)] = im
        elif convention in ("qlanth", "carnall"):
            sign = (-1) ** q if convention == "carnall" else 1
            out[f"B{k}{q}"] = sign * re_
            if im:
                out[f"S{k}{q}"] = -sign * im if convention == "carnall" else im
        else:
            prefix = "B" if convention == "stevens" else "A"
            factor = _scale(convention, k, theta, rk) * stevens_lambda(k, q) * (-1) ** q
            out[f"{prefix}{k}{q}"] = factor * re_
            if im:
                out[f"{prefix}{k}-{q}"] = -factor * im
    return out


def convert(params: Params, from_: str, to: str, ion=None, *, theta=None, rk=None,
            level=None, unit_from: str = "cm^-1", unit_to: str = "cm^-1") -> Params:
    """Convert parameters between conventions (see the module docstring) and units.

    ``theta`` = (alpha, beta, gamma), or ``ion`` with ``ion.stevens_factors(level)``, is needed
    for "stevens"; ``rk`` = (<r^2>, <r^4>, <r^6>) for "a".

    >>> convert({"A20": 1.0}, "ar", "wybourne")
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
    field = _to_complex(params, "wybourne")
    out = {}
    for k in sorted({k for k, _ in field}):
        full = det**k * wigner_d_rotation(k, det * r) @ _full_vector(field, k)
        out.update({(k, q): full[k + q] for q in range(k + 1)})
    return _clean(out)


def strength(params: Params) -> dict[str, float]:
    """Rotation-invariant strengths (cm^-1) of the ranks present.

    S_k = [sum_q |B^k_q|^2 / (2k+1)]^(1/2) and S = [sum_k S_k^2 / 3]^(1/2) (N. C. Chang,
    J. B. Gruber, R. P. Leavitt, C. A. Morrison, J. Chem. Phys. 76, 3877 (1982)).
    Nv = [4 pi sum_kq |B^k_q|^2 / (2k+1)]^(1/2) (F. Auzel, O. L. Malta, J. Physique 44, 201
    (1983)). The sums run over q = -k..k.
    """
    field = _to_complex(params, "wybourne")
    squares = {k: float(np.sum(np.abs(_full_vector(field, k)) ** 2)) / (2 * k + 1)
               for k in sorted({k for k, _ in field})}
    total = sum(squares.values())
    out = {"Nv": sqrt(4 * pi * total), "S": sqrt(total / 3)}
    out.update({f"S{k}": sqrt(v) for k, v in squares.items()})
    return out


def rescale(params: Params, ion_from=None, ion_to=None, *, rk_from, rk_to,
            theta_from=None, theta_to=None, convention: str = "wybourne") -> Params:
    """Point-charge estimate of the parameters of a second ion on the same site.

    B^k_q scales as <r^k>, and Stevens parameters as theta_k <r^k>; bare A_n^m ("a") do not
    change. ``rk_from``, ``rk_to``: (<r^2>, <r^4>, <r^6>) in the same unit. The ions are only
    used for ``stevens_factors()`` when theta is not given. Lattice relaxation and shielding
    differences are not included.
    """
    convention = _convention(convention)
    if convention == "a":
        return dict(params)
    old, new = _by_rank(rk_from, "rk_from"), _by_rank(rk_to, "rk_to")
    ratio = {k: new[k] / old[k] for k in old}
    if convention == "stevens":
        t_old = _stevens_factors(ion_from, theta_from, None)
        t_new = _stevens_factors(ion_to, theta_to, None)
        ratio = {k: ratio[k] * t_new[k] / t_old[k] for k in ratio}
    out = {}
    for name, value in params.items():
        k = int(name[1])
        if k not in ratio:
            raise ValueError(f"no <r^{k}> ratio for {name!r}")
        out[name] = value * ratio[k]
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


def standardise(params: Params) -> tuple[Params, np.ndarray]:
    """Standard choice of axes; returns (new parameters, rotation R) with the same levels.

    The rank-2 tensor is diagonalised (B21 = 0, B22 real) and the axes are ordered so that
    0 <= B22/B20 <= 1/sqrt(6) (C. Rudowicz and R. Bramley, J. Chem. Phys. 83, 5192 (1985)).
    This removes up to three parameters for triclinic sites. Remaining sign choices, and the
    rotation about z when rank 2 is axial or zero, are fixed by a rule that depends only on the
    field, so two rotated copies give the same result. For a monoclinic site the unique axis
    may move away from z. A field with no rank-2 part keeps its z axis.
    """
    field = _to_complex(params, "wybourne")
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
        first = next(((k, q) for (k, q), v in sorted(_to_complex(turned, "wybourne").items())
                      if q and abs(v) > 1e-8 * size), None)
        if first is None:
            candidates.append((turned, frame))
            continue
        value, q = _to_complex(turned, "wybourne")[first], first[1]
        for m in range(q):                  # all rotations about z making that B^k_q positive
            z = rotation_matrix((0, 0, 1), (np.angle(value) + 2 * pi * m) / q)
            candidates.append((rotate(params, z @ frame), z @ frame))
    best, frame = max(candidates, key=lambda c: _score(c[0]))
    return {name: v for name, v in best.items() if abs(v) > 1e-12 * size}, frame


def equivalent_solutions(params: Params, group=None) -> list[tuple[Params, np.ndarray]]:
    """Other parameter sets with exactly the same levels, from re-labelling the axes.

    Without ``group``: the 24 proper permutations of x, y, z. With a ``PointGroup`` (or name):
    also turns by multiples of 30 and 45 degrees about z, keeping only the sets that have the
    form the group allows in its setting. Returns [(params, R)], the input first.
    """
    rotations = _cube_rotations()
    allowed = None
    if group is not None:
        group = PointGroup(group) if isinstance(group, str) else group
        flip = rotation_matrix((1, 0, 0), pi)
        for step in (pi / 6, pi / 4):
            for i in range(1, int(round(2 * pi / step))):
                z = rotation_matrix((0, 0, 1), i * step)
                rotations += [z, z @ flip]
        allowed = set(group.allowed_parameters(kmax=7, odd=True))
    size = max((abs(v) for v in params.values()), default=0)
    out: list[tuple[Params, np.ndarray]] = []
    for r in rotations:
        turned = {n: v for n, v in rotate(params, r).items() if abs(v) > 1e-10 * size}
        if allowed is not None and not set(turned) <= allowed:
            continue
        if not any(all(abs(turned.get(n, 0) - other.get(n, 0)) <= 1e-8 * size
                       for n in set(turned) | set(other)) for other, _ in out):
            out.append((turned, r))
    return out


# ---------------------------------------------------------------- parameter set with context

@dataclass
class CrystalField:
    """A parameter set with its site group, convention and literature source (cm^-1).

    With a ``group``, parameters that the symmetry forbids raise ``ValueError``; tied ones
    (e.g. B44 in O_h) are filled in, or checked to 0.5 % (published values are rounded).

    >>> round(CrystalField({"B40": 100.0}, group="Oh").params["B44"], 4)
    59.7614
    """

    params: Params
    group: PointGroup | str | None = None
    convention: str = "wybourne"
    source: str = ""

    def __post_init__(self):
        self.convention = _convention(self.convention)
        self.params = {name: float(v) for name, v in self.params.items()}
        if isinstance(self.group, str):
            self.group = PointGroup(self.group)
        # ties act within one rank, where theta_n and <r^n> cancel: use 1 for both
        ones = {n: 1.0 for n in range(1, 10)}
        field = _to_complex(self.params, self.convention, ones, ones)
        if self.group is None:
            return
        kmax = max((k for k, _ in field), default=2)
        odd = any(k % 2 for k, _ in field)
        ours = _from_complex(field, "wybourne")
        allowed = set(self.group.allowed_parameters(kmax, odd))
        size = max((abs(v) for v in ours.values()), default=0)
        forbidden = sorted(n for n, v in ours.items() if n not in allowed and abs(v) > 1e-9 * size)
        if forbidden:
            raise ValueError(f"not allowed in {self.group.name}: {', '.join(forbidden)}")
        filled = {}
        for name, tie in self.group.constraints(kmax, odd).items():
            expected = sum(c * ours.get(free, 0.0) for free, c in tie.items())
            given = ours.get(name)
            if given is None:
                if expected:
                    filled[name] = expected
            elif abs(given - expected) > 5e-3 * max(abs(given), abs(expected)):
                raise ValueError(f"{self.group.name} requires {name} = {expected:.6g}")
        if filled:
            extra = _to_complex(filled, "wybourne")
            self.params.update(_from_complex(extra, self.convention, ones, ones))

    def to(self, convention: str, ion=None, *, theta=None, rk=None) -> CrystalField:
        """The same field in another convention."""
        params = convert(self.params, self.convention, convention, ion, theta=theta, rk=rk)
        return replace(self, params=params, convention=convention)

    def rotate(self, rotation) -> CrystalField:
        """Rotated copy (package convention only; the group is dropped, its axes moved)."""
        return CrystalField(rotate(self._package_params(), rotation), source=self.source)

    def strength(self) -> dict[str, float]:
        """See ``strength``."""
        return strength(self._package_params())

    def _package_params(self) -> Params:
        if self.convention in ("stevens", "a"):
            raise ValueError("convert to 'wybourne' first (needs theta or <r^n>)")
        return convert(self.params, self.convention, "wybourne")

    def _rows(self, unit: str):
        factor = unit_factor("cm^-1", unit)
        return [(name, value * factor) for name, value in self.params.items()]

    def to_text(self, unit: str = "cm^-1") -> str:
        """Plain-text table."""
        head = [f"# point group: {self.group.name if self.group else 'not given'}",
                f"# convention: {self.convention}; unit: {unit}"]
        if self.source:
            head.append(f"# source: {self.source}")
        return "\n".join(head + [f"{name:<6s}{value:>16.8g}" for name, value in self._rows(unit)])

    def to_latex(self, unit: str = "cm^-1") -> str:
        """LaTeX tabular."""
        unit_tex = {"cm^-1": r"cm$^{-1}$", "cm-1": r"cm$^{-1}$"}.get(unit, unit)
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
