"""Resonance fields and spectra against closed forms, dense field scans and sum rules."""
import logging
import math
import pickle
import re
import time
import tracemalloc

import numpy as np
import pytest
from scipy import constants as sc
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar

from starkfield import Hamiltonian, Ion, epr, library
from starkfield.constants import GHZ, MU_B, MU_N
from starkfield.epr import (_equivalent, _powder_grid, _Sweep, field_swept_spectrum,
                            resonance_fields, rotation_pattern)
from starkfield.field import euler_matrix
from starkfield.fit import data as fit_data
from starkfield.fit import datasets as ds
from starkfield.fit._model import Model
from starkfield.fit.data import DataFit
from starkfield.fit.datasets import _changes, _spin_system, _symmetry
from starkfield.gui.names import plain
from starkfield.hyperfine import SpinSystem, _spin, hyperfine_levels, spin_hamiltonian
from starkfield.magnetism import _half_sphere
from starkfield.predict import predict

GAMMA, GAMMA_N = MU_B / GHZ, MU_N / GHZ                        # GHz/T
Z = (0.0, 0.0, 1.0)
rng = np.random.default_rng(1)


def scan(energies, nu, b_max, points=20001):
    """[(i, j, B)] of the sign changes of E_j - E_i - nu on a dense grid, refined with brentq.
    energies(B array) -> (len(B), dim), ascending."""
    grid = np.linspace(0, b_max, points)
    e = energies(grid)
    out = []
    for i, j in zip(*np.triu_indices(e.shape[1], 1)):
        f = e[:, j] - e[:, i] - nu
        for c in np.flatnonzero(f[:-1] * f[1:] < 0):
            def at(b, i=i, j=j):
                row = energies(np.array([b]))[0]
                return row[j] - row[i] - nu
            root = brentq(at, grid[c], grid[c + 1], xtol=1e-14)
            out.append((int(i), int(j), root))
    return sorted(out, key=lambda r: r[2])


def levels_of(system, n=Z):
    n = np.asarray(n, float) / np.linalg.norm(n)

    def energies(fields):
        return np.array([system.levels(b * n) for b in fields])
    return energies


def assert_matches(lines, expected, tol=1e-7):
    """The same (lower, upper, B) in both lists."""
    ours = sorted((r.lower, r.upper, r.B) for r in lines)
    theirs = sorted(expected)
    assert [r[:2] for r in ours] == [r[:2] for r in theirs], (ours, theirs)
    assert np.allclose([r[2] for r in ours], [r[2] for r in theirs], rtol=0, atol=tol)
    assert not any(r.tangent for r in lines)


# ---------------------------------------------------------------- closed forms

def test_spin_half_anisotropic_g():
    """B = h nu / (mu_B |g^T n|) and the probability mu_B^2 |v_perp|^2/4, v = g^T b1."""
    g = np.array([[2.0, 0.7, 0.0], [0.1, 3.5, -0.4], [0.3, 0.0, 6.0]])      # not symmetric
    system = SpinSystem.from_tensors(g=g)
    nu = 9.7
    for n in rng.standard_normal((6, 3)):
        n /= np.linalg.norm(n)
        g_eff = np.linalg.norm(g.T @ n)
        line, = resonance_fields(system, nu, n, 2.0)
        assert line.B == pytest.approx(nu / (GAMMA * g_eff), rel=1e-12)
        assert line.slope == pytest.approx(GAMMA * g_eff, rel=1e-10)
        u = g.T @ n / g_eff

        def probability(b1):
            v = g.T @ b1
            return GAMMA**2 * np.sum((v - (v @ u) * u) ** 2) / 4

        a = np.cross(n, [1, 0, 0]) / np.linalg.norm(np.cross(n, [1, 0, 0]))
        b = np.cross(n, a)
        assert line.probability == pytest.approx((probability(a) + probability(b)) / 2, rel=1e-10)
        parallel, = resonance_fields(system, nu, n, 2.0, b1="parallel")
        assert parallel.probability == pytest.approx(probability(n), rel=1e-9, abs=1e-12)
        vector, = resonance_fields(system, nu, n, 2.0, b1=3 * a)
        assert vector.probability == pytest.approx(probability(a), rel=1e-10)


def breit_rabi(g, g_n, A, I):
    """Levels of g mu_B B S_z - g_n mu_N B I_z + A S.I, S = 1/2, ascending."""
    top = I + 0.5
    hyper = A * top

    def energies(fields):
        B = np.asarray(fields, float)
        x = (g * GAMMA + g_n * GAMMA_N) * B / hyper
        out = []
        for m in np.arange(-top, top + 0.5):
            zero = -A / 4 - g_n * GAMMA_N * B * m
            if abs(m) == top:                                    # the stretched states: linear
                out.append(zero + hyper / 2 * (1 + np.sign(m) * x))
                continue
            root = hyper / 2 * np.sqrt(1 + 4 * m * x / (2 * I + 1) + x**2)
            out += [zero + root, zero - root]
        return np.sort(np.array(out), axis=0).T
    return energies


@pytest.mark.parametrize("I, A, nu", [(0.5, 3.0, 9.6), (0.5, 3.0, 1.7), (3.5, 1.0, 9.6),
                                      (3.5, 1.0, 0.62)])
def test_breit_rabi(I, A, nu):
    """Isotropic A, with allowed, forbidden and NMR-like lines, against the closed form."""
    g, g_n = 2.5, 0.8
    system = SpinSystem.from_tensors(g=g * np.eye(3), A=A * np.eye(3), I=I, g_n=g_n)
    expected = scan(breit_rabi(g, g_n, A, I), nu, 1.0)
    assert len(expected) > 1
    lines = resonance_fields(system, nu, Z, 1.0)
    assert_matches(lines, expected)
    # m_F = m_S + m_I is conserved: a field b1 normal to B changes it by 1, a parallel one by 0
    m = _total_m(I)
    for mode, step in [("perpendicular", 1), ("parallel", 0)]:
        allowed = 0
        for line in resonance_fields(system, nu, Z, 1.0, b1=mode):
            vectors = np.linalg.eigh(system.hamiltonian((0, 0, line.B)))[1]
            mf = [np.real(vectors[:, x].conj() @ m @ vectors[:, x])
                  for x in (line.lower, line.upper)]
            if abs(round(abs(mf[1] - mf[0])) - step) > 0:
                assert line.probability < 1e-12
            else:
                allowed += line.probability > 1e-3
        assert allowed or mode == "parallel"         # no NMR-like line has dm = 0


def _total_m(I):
    s, i = _spin(0.5)[2], _spin(I)[2]
    return np.kron(s, np.eye(len(i))) + np.kron(np.eye(2), i)


D, GAM = 5.0, 2.0 * GAMMA


def quartet():
    s = _spin(1.5)
    return SpinSystem(D * (s[2] @ s[2] - 1.25 * np.eye(4)), GAM * s)


def quartet_across(fields):
    """S = 3/2, axial D, B normal to the axis: the two 2x2 blocks in closed form."""
    b = GAM * np.asarray(fields, float)
    low, high = np.sqrt(D**2 - D * b + b**2), np.sqrt(D**2 + D * b + b**2)
    return np.sort([b / 2 + low, b / 2 - low, -b / 2 + high, -b / 2 - high], axis=0).T


def test_quartet_along_axis():
    """E_m = D (m^2 - 5/4) + g mu_B B m: every resonance field is linear algebra; perpendicular
    lines have |dm| = 1 with probabilities 3 : 4 : 3."""
    nu, b_max = 9.3, 1.5
    m = [-1.5, -0.5, 0.5, 1.5]
    expected = []
    for x, a in enumerate(m):
        for b in m[x + 1:]:
            for sign in (1, -1):
                B = (sign * nu - D * (b**2 - a**2)) / (GAM * (b - a))
                if 0 <= B <= b_max:
                    expected.append(B)
    lines = resonance_fields(quartet(), nu, Z, b_max)
    assert np.allclose(sorted(r.B for r in lines), sorted(expected), rtol=0, atol=1e-10)
    strong = [r for r in lines if r.probability > 1e-6]
    # which m each line joins, from the eigenvectors
    for line in lines:
        vectors = np.linalg.eigh(quartet().hamiltonian((0, 0, line.B)))[1]
        pair = [m[np.argmax(np.abs(vectors[:, x]))] for x in (line.lower, line.upper)]
        S_minus = 3.75 - min(pair) * (min(pair) + 1) if abs(pair[1] - pair[0]) == 1 else 0.0
        assert line.probability == pytest.approx(GAM**2 * S_minus / 4, abs=1e-8)
    assert len(strong) >= 3
    assert all(r.probability < 1e-12 for r in resonance_fields(quartet(), nu, Z, b_max,
                                                              b1="parallel"))


def test_looping_transition_and_tangency(caplog):
    """B normal to the axis: E_2 - E_1 starts at 2D, falls, and rises again."""
    x = (1, 0, 0)

    def gap(B):
        e = quartet_across(np.array([B]))[0]
        return e[2] - e[1]

    low = minimize_scalar(gap, bounds=(0, 1), method="bounded", options={"xatol": 1e-12})
    assert gap(0) == pytest.approx(2 * D) and low.fun < 2 * D - 0.1
    for nu in (low.fun + 0.05, low.fun + 1e-4, 9.3, 12.0):
        lines = resonance_fields(quartet(), nu, x, 1.5)
        assert_matches(lines, scan(quartet_across, nu, 1.5))
    twice = [r for r in resonance_fields(quartet(), low.fun + 0.05, x, 1.5)
             if (r.lower, r.upper) == (1, 2)]
    assert len(twice) == 2 and twice[0].slope < 0 < twice[1].slope
    touching = [r for r in resonance_fields(quartet(), low.fun, x, 1.5)
                if (r.lower, r.upper) == (1, 2)]
    assert len(touching) == 1 and touching[0].tangent
    assert touching[0].B == pytest.approx(low.x, abs=1e-6)
    # misses and crossings around the tolerance of 1e-6 GHz
    for offset, counts in [(-1e-4, [0]), (-5e-6, [0]), (-3e-7, [1]), (3e-7, [1, 2])]:
        found = [r for r in resonance_fields(quartet(), low.fun + offset, x, 1.5)
                 if (r.lower, r.upper) == (1, 2)]
        assert len(found) in counts, (offset, found)
        assert all(abs(r.B - low.x) < 1e-3 for r in found)
        if offset < 0:
            assert all(r.tangent for r in found)


@pytest.mark.parametrize("d, quadratic", [(2, False), (5, True), (7, False)])
def test_near_tangency_of_random_systems(d, quadratic):
    """nu at an extremum of one level difference, and just on either side of it."""
    system = random_system(d, quadratic)
    n = rng.standard_normal(3)
    energies = dense_levels(system, n)
    grid = np.linspace(0, 1.5, 3001)
    e = energies(grid)
    cases = 0
    for i, j in zip(*np.triu_indices(d, 1)):
        f = e[:, j] - e[:, i]
        turns = np.flatnonzero((f[1:-1] - f[:-2]) * (f[2:] - f[1:-1]) < 0) + 1
        for c in turns[:2]:
            sign = 1 if f[c] < f[c - 1] else -1                   # a minimum or a maximum
            best = minimize_scalar(lambda B: sign * np.subtract(*energies([B])[0][[j, i]]),
                                   bounds=(grid[c - 1], grid[c + 1]), method="bounded",
                                   options={"xatol": 1e-12})
            nu = sign * best.fun
            if nu < 0.1:
                continue
            cases += 1
            for offset, expected in [(0.0, [1, 2]), (1e-4, [2]), (-1e-4, [0])]:
                found = [r for r in resonance_fields(system, nu + sign * offset, n, 1.5)
                         if (r.lower, r.upper) == (i, j) and abs(r.B - best.x) < 0.01]
                assert len(found) in expected, (i, j, offset, found, best.x)
    assert cases


def test_resonance_at_zero_field():
    """nu = 2D: the Kramers doublets meet the condition at B = 0 itself."""
    lines = resonance_fields(quartet(), 2 * D, Z, 0.5)
    zero = [r for r in lines if r.B < 1e-9]
    # the field splits both doublets: four lines with their own slopes, two of them allowed
    assert [r.states for r in zero] == [(1, 1)] * 4 and not any(r.tangent for r in zero)
    assert sorted(r.slope / GAM for r in zero) == pytest.approx([-2, -1, 1, 2])
    total = sum(r.probability for r in zero)
    # <3/2|S_x|1/2>^2 = 3/4, twice (+-), in units of g mu_B
    assert total == pytest.approx(GAM**2 * 2 * 0.75, rel=1e-9)


def test_identically_resonant(caplog):
    system = SpinSystem(np.diag([0.0, 9.5]), np.zeros((3, 2, 2)))
    with caplog.at_level(logging.WARNING):
        line, = resonance_fields(system, 9.5, Z, 1.0)
    assert line.tangent and line.slope == 0 and "holds within the tolerance" in caplog.text


# ---------------------------------------------------------------- dense scans

def hermitian(d, size):
    a = rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))
    return size * (a + a.conj().T) / 2 / np.sqrt(d)


def random_system(d, quadratic):
    H2 = None
    if quadratic:
        H2 = np.array([[hermitian(d, 4.0) for _ in range(3)] for _ in range(3)])
        H2 = (H2 + H2.transpose(1, 0, 2, 3)) / 2
    return SpinSystem(hermitian(d, 10.0), [hermitian(d, 20.0) for _ in range(3)], H2)


def dense_levels(system, n):
    n = np.asarray(n) / np.linalg.norm(n)
    D1 = sum(a * h for a, h in zip(n, system.H1))
    K = 0 if system.H2 is None else np.einsum("a,b,abij->ij", n, n, system.H2)

    def energies(fields):
        B = np.asarray(fields)[:, None, None]
        return np.linalg.eigvalsh(system.H0 + B * D1 + B**2 * K)
    return energies


@pytest.mark.parametrize("d, quadratic", [(2, False), (2, True), (3, False), (4, True),
                                          (6, False), (9, True), (16, False), (16, True)])
def test_against_dense_scan(d, quadratic):
    """No root of a dense scan is missed, and no root is returned that the scan does not have."""
    system = random_system(d, quadratic)
    for n, nu in zip(rng.standard_normal((2, 3)), (3.1, 11.0)):
        expected = scan(dense_levels(system, n), nu, 1.2)
        assert_matches(resonance_fields(system, nu, n, 1.2), expected)


def test_true_crossings():
    """A direct sum: levels of the two blocks cross, and pair functions have kinks."""
    one, two = random_system(3, False), random_system(4, False)

    def join(a, b):
        return np.block([[a, np.zeros((3, 4))], [np.zeros((4, 3)), b]])

    system = SpinSystem(join(one.H0, two.H0), [join(a, b) for a, b in zip(one.H1, two.H1)])
    for nu in (2.0, 7.5):
        assert_matches(resonance_fields(system, nu, Z, 1.5),
                       scan(dense_levels(system, Z), nu, 1.5))


def test_degenerate_levels_and_basis():
    """A spectator spin doubles every level: the same lines, whatever the basis."""
    base = random_system(4, True)
    one = np.eye(2)
    doubled = [np.kron(base.H0, one), [np.kron(h, one) for h in base.H1],
               np.array([[np.kron(h, one) for h in row] for row in base.H2])]
    unitary = np.linalg.qr(rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8)))[0]

    def turn(m):
        return unitary.conj().T @ m @ unitary

    turned = [turn(doubled[0]), [turn(h) for h in doubled[1]],
              np.array([[turn(h) for h in row] for row in doubled[2]])]
    expected = resonance_fields(base, 6.0, Z, 1.2, T=1.0)
    assert len(expected) > 2
    for matrices in (doubled, turned):
        lines = resonance_fields(SpinSystem(*matrices), 6.0, Z, 1.2, T=1.0)
        assert [r.states for r in lines] == [(2, 2)] * len(expected)
        assert np.allclose([r.B for r in lines], [r.B for r in expected], atol=1e-6, rtol=0)
        assert np.allclose([r.slope for r in lines], [r.slope for r in expected], rtol=1e-5)
        # two states in each level with half the population each
        assert np.allclose([r.intensity for r in lines], [r.intensity for r in expected],
                           rtol=1e-4)


def test_field_reversal():
    """Time reversal: the same lines for n and -n."""
    a = rng.standard_normal((3, 3))
    system = SpinSystem.from_tensors(g=2 * np.eye(3) + a, A=rng.standard_normal((3, 3)), I=1.0,
                                     Q=(a + a.T) / 10, g_n=0.5, quadratic=a @ a.T)
    n = rng.standard_normal(3)
    up, down = (resonance_fields(system, 5.0, s * n, 0.6) for s in (1, -1))
    assert len(up) > 2
    for name in ("B", "slope", "probability", "population"):
        assert np.allclose([getattr(r, name) for r in up], [getattr(r, name) for r in down],
                           rtol=1e-6, atol=1e-10)


def test_boltzmann():
    system = SpinSystem.from_tensors(g=2 * np.eye(3))
    for T in (0.05, 0.5, 300.0):
        line, = resonance_fields(system, 9.5, Z, 1.0, T=T)
        assert line.population == pytest.approx(np.tanh(sc.h * 9.5e9 / (2 * sc.k * T)), rel=1e-7)
    assert resonance_fields(system, 9.5, Z, 1.0)[0].population == 0.5


# ---------------------------------------------------------------- spectra and patterns

def test_widths_derivative_and_species():
    system = SpinSystem.from_tensors(g=2 * np.eye(3))
    fields = np.linspace(0.32, 0.36, 4001)
    line, = resonance_fields(system, 9.5, Z, 1.0)
    for shape in ("gaussian", "lorentzian", "pseudo-voigt"):
        a = field_swept_spectrum(system, 9.5, fields, width_mT=2.0, shape=shape)
        b = field_swept_spectrum(system, 9.5, fields, width_GHz=2e-3 * line.slope, shape=shape)
        assert np.allclose(a, b, rtol=1e-9)
        slope = field_swept_spectrum(system, 9.5, fields, width_mT=2.0, shape=shape,
                                     derivative=True)
        assert np.allclose(slope, np.gradient(a, fields), atol=1e-3 * np.abs(slope).max())
    wide = np.linspace(0.3, 0.38, 8001)
    one = field_swept_spectrum(system, 9.5, wide, width_mT=2.0)
    assert one.sum() * (wide[1] - wide[0]) == pytest.approx(line.area, rel=1e-6)
    two = field_swept_spectrum([(system, 0.25), (system, 0.75)], 9.5, wide, width_mT=2.0)
    assert np.allclose(one, two)


G_PERP, G_PAR, NU = 2.0, 4.0, 9.5


def axial_line(x):
    """Field and area of the resonance of an axial S = 1/2 at cos(theta) = x, averaged b1."""
    g = np.sqrt((G_PAR * x) ** 2 + G_PERP**2 * (1 - x**2))
    probability = GAMMA**2 * G_PERP**2 * (1 + (G_PAR / g) ** 2) / 8        # Aasa and Vanngard
    return NU / (GAMMA * g), probability * 0.5 / (GAMMA * g)


def test_powder_axial():
    """The powder pattern against its one-dimensional integral over cos(theta)."""
    system = SpinSystem.from_tensors(g=np.diag([G_PERP, G_PERP, G_PAR]))
    fields = np.linspace(0.12, 0.40, 281)
    width = 8e-3
    sigma = width / np.sqrt(8 * np.log(2))

    def exact(B):
        def part(x):
            where, area = axial_line(x)
            return area * np.exp(-((B - where) / sigma) ** 2 / 2) / sigma / np.sqrt(2 * np.pi)
        return quad(part, 0, 1, limit=200, epsabs=1e-12, epsrel=1e-10)[0]

    expected = np.array([exact(B) for B in fields])
    out = field_swept_spectrum(system, NU, fields, width_mT=1e3 * width, powder=120)
    assert np.abs(out - expected).max() < 1e-3 * expected.max()
    area = quad(lambda x: axial_line(x)[1], 0, 1)[0]
    assert out.sum() * (fields[1] - fields[0]) == pytest.approx(area, rel=1e-4)
    # too few directions for this width: separate spikes
    rough = field_swept_spectrum(system, NU, fields, width_mT=1e3 * width, powder=20)
    assert np.abs(rough - expected).max() > 0.05 * expected.max()


def test_rotation_pattern():
    system = SpinSystem.from_tensors(g=np.diag([G_PERP, G_PERP, G_PAR]))
    angles = np.linspace(0, np.pi, 19)
    pattern = rotation_pattern(system, NU, (0, 1, 0), 1.0, angles=angles, start=Z)
    assert np.allclose(pattern.directions[0], Z)
    fields = [lines[0].B for lines in pattern.resonances]
    assert np.allclose(fields, [axial_line(np.cos(t))[0] for t in angles], rtol=1e-12)
    listed = rotation_pattern(system, NU, pattern.directions[:3], 1.0)
    assert [r[0].B for r in listed.resonances] == pytest.approx(fields[:3], rel=1e-12)


@pytest.mark.parametrize("kwargs", [dict(frequency=0), dict(b_max=-1), dict(direction=(0, 0, 0)),
                                    dict(b1="sideways"), dict(b1=(1, 1j, 0)), dict(T=0.0),
                                    dict(tolerance=0)])
def test_bad_input(kwargs):
    arguments = dict(system=quartet(), frequency=9.5, direction=Z, b_max=1.0) | kwargs
    with pytest.raises(ValueError):
        resonance_fields(**arguments)


def test_hyperfine_levels_system():
    """The levels of an ion as input, dense or sparse: Yb3+ with its nucleus against a scan."""
    ion = Ion("Yb3+")
    scheme = Hamiltonian(ion, "D2d").solve({"zeta": 2900.0, "B20": 200.0, "B40": -500.0,
                                            "B44": 900.0, "B60": 100.0, "B64": -300.0})
    for method in ("second-order", "truncated"):
        system = hyperfine_levels(scheme, "171Yb", method=method, extra=2).system
        n = (0.6, 0.0, 0.8)
        lines = resonance_fields(system, 9.5, n, 0.5)
        levels = levels_of(system, n)
        expected = scan(levels, 9.5, 0.5, points=2001)
        assert len(expected) > 1
        assert_matches(lines, expected)


# ---------------------------------------------------------------- near degeneracies and tangencies

def ligand(m, A):
    """S = 1 (D = 3, E = 0.6 GHz) with a nucleus of m states and isotropic coupling A (GHz)."""
    spin, nucleus, one = _spin(1.0), _spin((m - 1) / 2), np.eye(m)
    zfs = 3.0 * spin[2] @ spin[2] + 0.6 * (spin[0] @ spin[0] - spin[1] @ spin[1]).real
    coupling = sum(np.kron(a, b) for a, b in zip(spin, nucleus))
    return SpinSystem(np.kron(zfs, one) + A * coupling, [28 * np.kron(a, one) for a in spin])


@pytest.mark.parametrize("m, A", [(8, 4e-6), (2, 2e-6)])
def test_weak_splitting_counts_each_line_once(m, A):
    """Splittings near the tolerance: the total area is that of the unsplit system."""
    n = (0.5, 0.3, 0.8)
    whole = sum(r.area for r in resonance_fields(ligand(m, 0.0), 9.5, n, 0.7))
    lines = resonance_fields(ligand(m, A), 9.5, n, 0.7)
    assert len(lines) == 3 * m**2
    assert sum(r.area for r in lines) == pytest.approx(whole, rel=1e-5)


@pytest.mark.parametrize("turned", [False, True])
def test_crossing_at_the_resonance_field(turned):
    """Two levels cross exactly where they meet the resonance condition: each of the two lines
    once, with its own slope."""
    local = np.random.default_rng(3)
    cases = [(local.uniform(0.05, 0.9), *local.uniform(1, 60, 2) * local.choice([-1, 1], 2))
             for _ in range(60)]
    # one flat and one steep slope: the two pairs locate the crossing differently well
    cases += [(0.5322340420191608, 0.022141662504780914, 17.59849208126971),
              (0.5534717088559329, -57.733179102338944, -0.02562563590406091),
              (0.6975737089809135, 76.4759345421174, 0.02560942979530951)]
    for B0, a, b in cases:
        U = np.eye(3)
        if turned:
            U = np.linalg.qr(local.standard_normal((3, 3)) + 1j * local.standard_normal((3, 3)))[0]
        H0 = U.conj().T @ np.diag([0, 9.5 - a * B0, 9.5 - b * B0]) @ U
        D1 = U.conj().T @ np.diag([0, a, b]) @ U
        system = SpinSystem(H0, [0 * D1, 0 * D1, D1])
        lines = [r for r in resonance_fields(system, 9.5, Z, 1.0) if abs(r.B - B0) < 1e-6]
        assert sorted(r.slope for r in lines) == pytest.approx(sorted([a, b]), rel=1e-6)


@pytest.mark.parametrize("offset", [2e-6, 5e-6, 2e-5])
def test_no_phantom_beside_two_roots(offset):
    """Just above the minimum of the looping transition: two lines, not a third between."""
    low = minimize_scalar(lambda B: np.diff(quartet_across(np.array([B]))[0][1:3])[0],
                          bounds=(0, 1), method="bounded", options={"xatol": 1e-12})
    found = [r for r in resonance_fields(quartet(), low.fun + offset, (1, 0, 0), 1.5)
             if (r.lower, r.upper) == (1, 2)]
    assert len(found) == 2 and not any(r.tangent for r in found)


def test_root_on_the_end_of_a_part():
    """B = 0.25 is an end of two parts of the search: one line."""
    line, = resonance_fields(SpinSystem.from_tensors(g=2 * np.eye(3)), 0.5 * GAMMA, Z, 1.0)
    assert line.B == pytest.approx(0.25, rel=1e-12)


def test_bound_with_quadratic_terms():
    """f = 10 + c B^2 - nu, the root placed where only the bound with all the B^2 terms keeps the
    first part that holds it."""
    c, m, r = 4.0, 7 / 32, 1 / 32
    root = m + r * (1 - r / (4 * m))
    H2 = np.zeros((3, 3, 2, 2))
    H2[2, 2] = np.diag([0.0, c])
    system = SpinSystem(np.diag([0.0, 10.0]), np.zeros((3, 2, 2)), H2)
    line, = resonance_fields(system, 10 + c * root**2, Z, 1.0)
    assert line.B == pytest.approx(root, rel=1e-12)


def test_quadratic_terms_larger_than_linear():
    """Against dense scans, and the matrix elements against finite differences of H(B)."""
    H2 = np.array([[hermitian(4, 40.0) for _ in range(3)] for _ in range(3)])
    system = SpinSystem(hermitian(4, 10.0), [hermitian(4, 1.0) for _ in range(3)],
                        (H2 + H2.transpose(1, 0, 2, 3)) / 2)
    count = 0
    for n in rng.standard_normal((4, 3)):
        n /= np.linalg.norm(n)
        for nu in (3.0, 9.0, 20.0):
            lines = resonance_fields(system, nu, n, 1.0, b1="parallel")
            assert_matches(lines, scan(dense_levels(system, n), nu, 1.0))
            for line in lines:
                vectors = np.linalg.eigh(system.hamiltonian(line.B * n))[1]
                step = 1e-3 * n
                derivative = (system.hamiltonian(line.B * n + step)
                              - system.hamiltonian(line.B * n - step)) / 2e-3
                element = vectors[:, line.upper].conj() @ derivative @ vectors[:, line.lower]
                assert line.probability == pytest.approx(abs(element) ** 2, rel=1e-6, abs=1e-9)
                count += 1
    assert count > 10


def parabola_and_line(B0, a, dip, height, slope):
    """Levels 0, nu + a (B - B0)^2 - dip and nu - slope (B - root), nu = 9.5 GHz. The upper two
    cross where the first is ``height`` above nu, so f of the pair (0, 1) follows the parabola
    and then the line down to the returned root."""
    root = B0 + np.sqrt((dip + height) / a) + height / slope
    H2 = np.zeros((3, 3, 3, 3))
    H2[2, 2] = np.diag([0, a, 0])
    D = np.diag([0, -2 * a * B0, -slope])
    H0 = np.diag([0, 9.5 + a * B0**2 - dip, 9.5 + slope * root])
    return SpinSystem(H0, [0 * D, 0 * D, D], H2), root


def test_two_roots_within_the_tolerance_are_not_dropped():
    """Two roots that come as one tangent line, and a third root with |f| <= 3 tolerance all the
    way to them: the pair is kept, because its part cannot be proved to have no root."""
    system, root = parabola_and_line(B0=0.01, a=1.0, dip=5e-6, height=2e-4, slope=0.01)
    pair, third = [r for r in resonance_fields(system, 9.5, Z, 0.1, tolerance=1e-4)
                   if (r.lower, r.upper) == (0, 1)]
    assert pair.tangent and abs(pair.B - 0.01) <= np.sqrt(5e-6 / 1.0)
    assert not third.tangent and third.B == pytest.approx(root, abs=1e-9)


def test_a_near_miss_far_from_a_root_is_kept():
    """f misses zero by less than the tolerance, and rises to 100 tolerances before it falls to
    a root: the miss has no root, but nothing connects it to the other one."""
    system, root = parabola_and_line(B0=0.01, a=10.0, dip=-3e-5, height=1e-2, slope=1.0)
    miss, other = [r for r in resonance_fields(system, 9.5, Z, 0.1, tolerance=1e-4)
                   if (r.lower, r.upper) == (0, 1)]
    assert miss.tangent and miss.B == pytest.approx(0.01, abs=1e-6)
    assert not other.tangent and other.B == pytest.approx(root, abs=1e-9)


def test_roots_close_together_keep_their_own_fields():
    """Two pairs that are resonant 0.5 microtesla apart."""
    B0 = (0.3, 0.3 + 5e-7)
    D = np.diag([0.0, 30.0, 40.0])
    H0 = np.diag([0.0, 9.5 - 30 * B0[0], 9.5 - 40 * B0[1]])
    lines = resonance_fields(SpinSystem(H0, [0 * D, 0 * D, D]), 9.5, Z, 0.5)
    close = [r for r in lines if abs(r.B - 0.3) < 1e-4]
    assert [r.B for r in close] == pytest.approx(B0, abs=1e-10, rel=0)
    assert [r.slope for r in close] == pytest.approx([30.0, 40.0])


def test_root_just_outside_the_range():
    """Outside [0, b_max] by less than the tolerance in frequency: an ordinary line at the end."""
    system = SpinSystem.from_tensors(g=2 * np.eye(3))
    for beyond, count in [(5e-7, 1), (3e-6, 0)]:
        lines = resonance_fields(system, 0.5 * GAMMA + beyond, Z, 0.25)
        assert [(r.B, r.tangent) for r in lines] == [(0.25, False)] * count


def test_flat_line_of_degenerate_levels():
    """An uncoupled spin and a line of 1.1e-3 GHz/T: too many parts at the default tolerance.
    Without that spin, or with a larger tolerance, the same line."""
    def system(m):
        D = np.kron(np.diag([0.0, 1.1e-3, 100.0]), np.eye(m))
        H0 = np.kron(np.diag([0.0, 9.5 - 1.1e-3 * 0.3, 500.0]), np.eye(m))
        return SpinSystem(H0, [0 * D, 0 * D, D])

    copies = 2
    with pytest.raises(ValueError, match="degenerate"):
        resonance_fields(system(copies), 9.5, Z, 1.0)
    one, = resonance_fields(system(1), 9.5, Z, 1.0)
    loose, = resonance_fields(system(copies), 9.5, Z, 1.0, tolerance=1e-3)
    assert loose.B == pytest.approx(one.B, abs=1e-9) == pytest.approx(0.3, abs=1e-9)
    assert loose.intensity == pytest.approx(one.intensity) and loose.states == (copies, copies)


# ---------------------------------------------------------------- published line positions

# Ruby at 9.5 GHz. T. Chang, D. Foster and A. H. Kahn, NBS Special Publication 260-59 (1978),
# govinfo.gov, package GOVPUB-C13-019a52e39ecccf46ce13b99e05a5b74e (the PDF of the same name).
# Spin Hamiltonian: Eq. (7), p. 5 (measured). Table 2, pp. 8-9 (calculated by the authors from it):
# angle between field and c (deg), field (Oe), levels (a, b) numbered from the top, T_x', T_y',
# U_x', U_y'. x' is normal to the field in the plane of field and c; T and U (field-sweep
# intensity) are in units of those of the (1/2, -1/2) line along c.
RUBY_G_PAR, RUBY_G_PERP, RUBY_2D = 1.9817, 1.9819, -11.493                        # -, -, GHz
RUBY = """
 0  359.4 23 .000  .000  .000  .000
 0  718.7 13 .750  .750  .750  .750
 0 1141.8 34 .000  .000  .000  .000
 0 3425.0 13 1.000 1.000 1.000 1.000
 0 3784.4 23 .000  .000  .000  .000
 0 7568.8 12 .750  .750  .750  .750
10  360.2 23 .025  .026  .012  .013
10  760.2 13 .688  .716  .737  .768
10 1160.9 34 .000  .000  .000  .000
10 3146.1 13 .793  .738  .645  .600
10 4042.6 23 .541  .526  .368  .358
10 7154.3 12 .646  .759  .692  .813
20  363.7 23 .074  .087  .038  .044
20  920.3 13 .526  .622  .729  .861
20 1221.9 34 .001  .001  .000  .000
20 2730.5 13 .701  .397  .528  .299
20 4351.6 23 .705  .656  .532  .495
20 5948.2 12 .393  .796  .531  1.076
30  373.0 23 .111  .157  .059  .083
30 1338.7 34 .007  .007  .003  .003
30 4081.2 12 .151  .927  .330  2.032
30 4532.8 23 .772  .706  .622  .568
40  391.4 23 .116  .225  .065  .127
40 1544.9 34 .028  .031  .014  .015
40 2689.1 12 .201  1.233 .299  1.828
40 4519.5 23 .773  .735  .667  .634
50  422.7 23 .093  .287  .058  .180
50 1929.3 34 .097  .103  .068  .072
50 2331.2 12 .300  1.213 .287  1.160
50 4277.0 23 .709  .756  .673  .717
60  475.0 23 .053  .346  .039  .254
60 2147.7 12 .337  1.169 .275  .953
60 2716.4 34 .293  .251  .321  .276
60 3805.5 23 .595  .779  .647  .847
70  564.8 23 .014  .409  .014  .386
70 2035.9 12 .355  1.142 .267  .860
70 3143.7 23 .456  .812  .611  1.087
70 3965.6 34 .649  .382  .790  .465
80  750.0 23 .002  .504  .002  .784
80 1973.4 12 .363  1.129 .262  .815
80 2335.9 23 .318  .878  .640  1.769
80 5006.2 34 .984  .437  1.075 .478
90 1953.5 12 .366  1.124 .261  .802
90 5386.7 34 1.117 .452  1.162 .470
"""


def test_ruby_nbs_tables():
    """Inputs: g_par, g_perp, 2D. Predicted: the 44 lines of the table and no others below 1 T,
    with their levels, probabilities and field-sweep intensities (to the printed 0.001).

    The fields agree to 2 MHz in frequency (rms 0.32 Oe, largest 1.44 Oe), not to the printed
    0.1 Oe. The table is not that exact: along c, where Eq. (6) of the publication gives the fields
    in closed form, it is already 0.15 Oe away from its own formula."""
    s = _spin(1.5)
    g = np.array([RUBY_G_PERP, RUBY_G_PERP, RUBY_G_PAR])
    ruby = SpinSystem(RUBY_2D / 2 * (s[2] @ s[2] - 1.25 * np.eye(4)),
                      [GAMMA * gg * sa for gg, sa in zip(g, s)])
    table = np.array([row.split() for row in RUBY.strip().splitlines()])
    unit_T = (RUBY_G_PERP * GAMMA) ** 2                       # |<1/2|S_x|-1/2>|^2 = 1
    unit_U = unit_T / (RUBY_G_PAR * GAMMA)
    for angle in range(0, 100, 10):
        t = np.radians(angle)
        n, x1 = (np.sin(t), 0, np.cos(t)), (np.cos(t), 0, -np.sin(t))
        rows = table[table[:, 0].astype(int) == angle]
        for column, b1 in enumerate((x1, (0, 1, 0))):
            lines = resonance_fields(ruby, 9.5, n, 1.0, b1=b1)
            assert [f"{4 - r.upper}{4 - r.lower}" for r in lines] == list(rows[:, 2]), angle
            off = np.array([r.B - 1e-4 * float(h) for r, h in zip(lines, rows[:, 1])])
            assert np.abs(off * [r.slope for r in lines]).max() < 2e-3             # GHz
            T = np.array([r.probability / unit_T for r in lines])
            U = np.array([r.probability / abs(r.slope) / unit_U for r in lines])
            assert np.abs(T - rows[:, 3 + column].astype(float)).max() < 0.0015
            assert np.abs(U - rows[:, 5 + column].astype(float)).max() < 0.0015
    # along c: g_par mu_B B + (2 m + 1) D = +-nu for dm = 1, and the like for dm = 2, 3
    exact, m = [], [-1.5, -0.5, 0.5, 1.5]
    for x, a in enumerate(m):
        for b in m[x + 1:]:
            for sign in (1, -1):
                B = (sign * 9.5 - RUBY_2D / 2 * (b**2 - a**2)) / (RUBY_G_PAR * GAMMA * (b - a))
                exact += [B] if 0 <= B <= 1 else []
    ours = [r.B for r in resonance_fields(ruby, 9.5, Z, 1.0)]
    assert np.allclose(ours, sorted(exact), rtol=0, atol=1e-12)
    printed = table[table[:, 0].astype(int) == 0, 1].astype(float)
    assert 1.4e-5 < np.abs(np.array(ours) - 1e-4 * printed).max() < 1.6e-5


def ising_average(par, perp, fields, width):
    """Powder spectrum of an axial S = 1/2 as an integral over cos(theta)."""
    sigma = width / np.sqrt(8 * np.log(2))

    def part(x, B):
        g = np.sqrt((par * x) ** 2 + perp**2 * (1 - x**2))
        probability = GAMMA**2 * perp**2 * (1 + (par / g) ** 2) / 8
        where, area = NU / (GAMMA * g), probability * 0.5 / (GAMMA * g)
        return area * np.exp(-((B - where) / sigma) ** 2 / 2) / sigma / np.sqrt(2 * np.pi)

    def at(B):
        x = np.sqrt(np.clip(((NU / (GAMMA * B)) ** 2 - perp**2) / (par**2 - perp**2), 0, 1))
        return quad(part, 0, 1, args=(B,), points=[x], limit=400, epsabs=1e-13, epsrel=1e-10)[0]

    return np.array([at(B) for B in fields])


def test_powder_of_an_ising_like_ion():
    """g = 16 and 2: the grid about the crystal z axis was off by 54 % here with 120 points. With
    the pole on the easy axis the spectrum does not depend on how the ion is turned."""
    fields, width = np.linspace(0.02, 0.38, 181), 8e-3
    expected = ising_average(16.0, 2.0, fields, width)
    out = []
    for R in (np.eye(3), euler_matrix(0.7, 1.1, 0.3)):
        system = SpinSystem.from_tensors(g=R @ np.diag([2.0, 2.0, 16.0]) @ R.T)
        out.append(field_swept_spectrum(system, NU, fields, width_mT=1e3 * width, powder=120))
        assert np.abs(out[-1] - expected).max() < 0.015 * expected.max()
    assert np.allclose(out[1], out[0], rtol=0, atol=1e-6 * expected.max())


def test_powder_of_a_system_without_time_reversal():
    """With a fixed field inside (exchange), H(-B) differs from H(B): both half spheres."""
    spin = SpinSystem.from_tensors(g=np.diag([2.0, 2.0, 4.0]))
    system = SpinSystem(spin.H0 + 0.05 * spin.H1[2], spin.H1)
    fields, width = np.linspace(0.08, 0.45, 75), 30e-3
    out = field_swept_spectrum(system, NU, fields, width_mT=1e3 * width, powder=40)
    x, w = np.polynomial.legendre.leggauss(400)           # the system is axial: one meridian
    meridian = np.stack([np.sqrt(1 - x**2), np.zeros_like(x), x], axis=1)
    lines = rotation_pattern(system, NU, meridian, fields.max() + 0.2).resonances
    sigma = width / np.sqrt(8 * np.log(2))
    expected = sum(weight / 2 * line.area * np.exp(-((fields - line.B) / sigma) ** 2 / 2)
                   for weight, at in zip(w, lines) for line in at) / sigma / np.sqrt(2 * np.pi)
    assert np.abs(out - expected).max() < 0.02 * expected.max()


# ---------------------------------------------------------------- shortcuts of the spectrum

QUARTER = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])   # 90 degrees about z
QUARTER_SPIN = np.diag(np.exp([0.25j * np.pi, -0.25j * np.pi]))            # and on S = 1/2


def spin_half(g, **terms):
    return SpinSystem.from_tensors(g=np.diag(g), **terms)


@pytest.mark.parametrize("system, U, symmetric", [
    (spin_half([G_PERP, G_PERP, G_PAR]), QUARTER_SPIN, True),
    (spin_half([2.0, 3.0, G_PAR]), QUARTER_SPIN, False),                  # rhombic
    (spin_half([G_PERP, G_PERP, G_PAR]), np.eye(2), False),               # wrong states
    (spin_half([G_PERP, G_PERP, G_PAR], quadratic=np.diag([0.01, 0.02, 0.03])), QUARTER_SPIN,
     False)])                                                             # only the field^2 breaks it
def test_a_symmetry_is_used_only_where_the_matrices_have_it(system, U, symmetric):
    grid, weights = _half_sphere(np.array(Z), 8, 16)
    fields = np.linspace(0.12, 0.40, 71)
    keywords = dict(width_mT=15.0, powder=8, derivative=True, T=5.0)
    expected = field_swept_spectrum(system, NU, fields, **keywords)
    system.symmetry = [(QUARTER, U, False)]
    first, w, counts = _equivalent(system, grid, weights)
    assert len(first) == (32 if symmetric else 128)
    assert w.sum() == pytest.approx(1) and counts.sum() == 128
    out = field_swept_spectrum(system, NU, fields, **keywords)
    np.testing.assert_allclose(out, expected, rtol=0, atol=1e-10 * np.abs(expected).max())


def site_model(group, ion="Yb3+", names=(), seed=3, **options):
    """A model at random parameters that the site group allows."""
    draw = np.random.default_rng(seed)
    h = Hamiltonian(Ion(ion, **options), group)
    params = {n: float(draw.normal(0, 300)) for n in h.group.free_parameters()
              if n[0] == "B" and n[1] in "246"}
    if options.get("basis") != "multiplet":
        params["zeta"] = 2900.0
    return Model(h, params, list(names), 1.0)


@pytest.mark.parametrize("group, ion, options, fewer", [
    ("S4", "Yb3+", {}, 4), ("D2", "Yb3+", {}, 4), ("C2", "Yb3+", {}, 2),
    ("D2d", "Er3+", dict(basis="multiplet"), 8), ("D3d", "Yb3+", {}, 2),
    ("S4", "Pr3+", dict(basis="multiplet"), 4), ("C1", "Yb3+", {}, 1)])
def test_powder_of_a_site_with_and_without_its_symmetry(group, ion, options, fewer):
    low = site_model(group, ion, **options).low(3000.0)
    system = _spin_system(low)
    plain = _spin_system(low)
    system.symmetry = _symmetry(low)
    grid, weights = _powder_grid(system, 8, 1.2, 5.0)
    assert len(_equivalent(system, grid, weights)[0]) == len(grid) // fewer
    fields = np.linspace(0.05, 6.0, 120)
    largest = 0.0        # parallel to the field a Kramers doublet has no line: judge by the other
    for b1 in ("perpendicular", "parallel"):
        keywords = dict(width_mT=150.0, powder=8, T=100.0, b1=b1)
        expected = field_swept_spectrum(plain, NU, fields, **keywords)
        out = field_swept_spectrum(system, NU, fields, **keywords)
        largest = max(largest, np.abs(expected).max())
        assert largest > 1e-3
        np.testing.assert_allclose(out, expected, rtol=0, atol=1e-9 * largest)


def differences(system, changes, h, fields, **keywords):
    """d spectrum/dp by searching the spectrum anew at parameters moved by +- h."""
    out = []
    for d0, d1, d2 in changes:
        up, down = (field_swept_spectrum(
            SpinSystem(system.H0 + s * d0, [a + s * b for a, b in zip(system.H1, d1)],
                       system.H2 if d2 is None else system.H2 + s * d2), NU, fields, **keywords)
                    for s in (h, -h))
        out.append((up - down) / (2 * h))
    return np.array(out).T


def assert_slopes(system, changes, fields, h=1e-6, rel=1e-5, steps=None, **keywords):
    slopes = _Sweep(system, NU, fields, **keywords).slopes(
        changes, [h] * len(changes) if steps is None else steps)
    expected = differences(system, changes, h, fields, **keywords)
    assert np.abs(expected).max(axis=0).min() > 0
    assert np.abs(slopes - expected).max() <= rel * np.abs(expected).max()


@pytest.mark.parametrize("quadratic, keywords", [
    (False, dict(width_mT=20.0, T=2.0)),
    (True, dict(width_mT=20.0, T=5.0, derivative=True, shape="pseudo-voigt")),
    (True, dict(width_GHz=0.6, b1="parallel")),
    (False, dict(width_mT=60.0, powder=5, T=2.0))])
def test_slopes_of_a_spectrum_against_differences(quadratic, keywords):
    """First-order perturbation theory of the positions, slopes, probabilities and populations,
    for changes of g, A and the quadratic term (they keep time reversal)."""
    draw = np.random.default_rng(7)

    def tensors(size):
        return draw.normal(0, size, (3, 3))

    system = SpinSystem.from_tensors(g=2 * np.eye(3) + tensors(0.5), I=0.5, A=tensors(1.0),
                                     quadratic=np.diag([0.02, -0.01, 0.03]) if quadratic else None)
    changes = []
    for _ in range(2):
        x = tensors(0.01)
        one = SpinSystem.from_tensors(g=tensors(0.3), I=0.5, A=tensors(0.3),
                                      quadratic=x + x.T if quadratic else None)
        changes.append((one.H0, np.array(one.H1), one.H2))
    assert_slopes(system, changes, np.linspace(0.05, 0.7, 101), **keywords)


@pytest.mark.parametrize("offset", [4e-6, 1e-3, 0.05])
def test_slopes_at_a_turning_point(offset):
    """Two resonances of one pair about to meet: nu just above the minimum of E_2 - E_1."""
    def gap(B):
        e = quartet_across(np.array([B]))[0]
        return e[2] - e[1]

    low = minimize_scalar(gap, bounds=(0, 1), method="bounded", options={"xatol": 1e-12})
    nu = low.fun + offset
    system = quartet()
    fields = np.linspace(low.x - 0.05, low.x + 0.05, 101)
    width = 1e3 * max(np.sqrt(offset) * 0.05, 1e-3)
    twice = [r for r in resonance_fields(system, nu, (1, 0, 0), 1.5) if (r.lower, r.upper) == (1, 2)]
    assert len(twice) == 2
    change = (system.H0 / D, np.zeros((3, 4, 4)), None)                    # d/dD
    h = 1e-2 * offset
    keywords = dict(direction=(1, 0, 0), width_mT=width)
    slopes = _Sweep(system, nu, fields, **keywords).slopes([change], [h])[:, 0]
    up, down = (field_swept_spectrum(SpinSystem(system.H0 * (1 + s / D), system.H1), nu, fields,
                                     **keywords) for s in (h, -h))
    expected = (up - down) / (2 * h)
    np.testing.assert_allclose(slopes, expected, rtol=0, atol=1e-3 * np.abs(expected).max())


def test_slopes_with_degenerate_levels():
    """A second spin that does not couple doubles every level: no first order for one of the two
    states, so the direction is searched again."""
    spin = SpinSystem.from_tensors(g=np.diag([2.0, 2.0, 4.0]))
    system = SpinSystem(np.kron(spin.H0, np.eye(2)), [np.kron(h, np.eye(2)) for h in spin.H1])
    change = (np.zeros((4, 4)), np.array([0.1 * h for h in system.H1]), None)
    assert_slopes(system, [change], np.linspace(0.2, 0.5, 101), h=1e-6, rel=1e-6,
                  direction=(0.6, 0, 0.8), width_mT=10.0)


def powder_set(points=10, **keywords):
    B = np.linspace(0.05, 1.0, 60)
    return ds.EPRSpectrum(B, np.gradient(np.exp(-((B - 0.3) / 0.05) ** 2)), NU, 5.0, 0.05,
                          width=30.0, points=points, **keywords)


@pytest.mark.parametrize("group, fit_width", [("S4", False), ("S4", True), ("C1", False)])
def test_a_curve_keeps_the_lines_of_its_own_parameters(group, fit_width):
    """The derivative uses the resonances of its curve; a curve at other parameters in between
    must not change it, and it must agree with differences of the calculated values. At a C1
    site the powder grid turns with the parameters."""
    model = site_model(group, names=["B20", "B40"])
    points = 6
    data = powder_set(points)
    if fit_width:
        data = ds.EPRSpectrum(data.axis, data.y, NU, 5.0, 0.05, points=points)
    values = {"epr_spectrum.width": 30.0} if fit_width else {}

    def at(step, name="B20"):
        return Model(model.hamiltonian, model.params | {name: model.params[name] + step},
                     model.names, 1.0)

    first = data.curve(model, values)
    other = data.curve(at(20.0), values)
    assert np.abs(other.columns - first.columns).max() > 1e-2 * np.abs(first.columns).max()
    out, own = first.derivative(np.array([2.0]))
    for j, name in enumerate(model.names):
        h = 1e-5 * abs(model.params[name])
        expected = 2.0 * (data.curve(at(h, name), values).columns
                          - data.curve(at(-h, name), values).columns)[:, 0] / (2 * h)
        np.testing.assert_allclose(out[:, j], expected, rtol=0, atol=1e-5 * np.abs(expected).max())
    assert list(own) == (["epr_spectrum.width"] if fit_width else [])


def test_an_epr_powder_costs_few_eigenvalue_problems(monkeypatch):
    """A tetragonal site, 200 directions, 3 parameters. One direction of four is calculated, and
    the derivative needs one diagonalisation per line, not 6 more spectra: together below 5000
    matrices, where 7 spectra of all directions took about 80000."""
    model = site_model("S4", names=["B20", "B40", "B44"])
    data = powder_set()
    count = []
    for name in ("eigh", "eigvalsh"):
        real = getattr(np.linalg, name)

        def counted(a, *args, _real=real, **keywords):
            count.append(int(np.prod(np.shape(a)[:-2])))
            return _real(a, *args, **keywords)

        monkeypatch.setattr(np.linalg, name, counted)
    curve = data.curve(model, {})
    value = sum(count)
    curve.derivative(np.array([1.0]))
    assert 1000 < value < 4500
    assert sum(count) - value < 500


def assert_one_sided(slopes, at, middle, change, fields, **keywords):
    """The slopes at a parameter where the powder grid jumps are those of one side of it, and not
    the jump of the spectrum, an error of the grid, divided by the step."""
    sides = [differences(at(middle + s), [change], 1e-6, fields, **keywords)
             for s in (1e-5, -1e-5)]
    size = max(np.abs(side).max() for side in sides)
    assert min(np.abs(slopes - side).max() for side in sides) < 1e-3 * size
    across = differences(at(middle), [change], 1e-6, fields, **keywords)
    assert np.abs(across).max() > 100 * size                         # what it must not be


def test_slopes_of_a_powder_whose_grid_jumps_to_another_axis():
    """g_y^2 midway between g_x^2 and g_z^2: the axis of the grid goes from z to x."""
    def at(g_y):
        return SpinSystem.from_tensors(g=np.diag([1.0, g_y, 2.0]))

    change = (np.zeros((2, 2)), np.array(spin_half([0.0, 1.0, 0.0]).H1), None)
    fields, keywords = np.linspace(0.12, 0.75, 101), dict(width_mT=20.0, powder=6, T=2.0)
    slopes = _Sweep(at(math.sqrt(2.5)), NU, fields, **keywords).slopes([change], [1e-6])
    assert_one_sided(slopes, at, math.sqrt(2.5), change, fields, **keywords)


def test_slopes_of_a_powder_whose_grid_tilts():
    """The grid is about z and has directions with |n_x| = |n_y|, where a small tilt changes
    which unit vector is the least parallel to the direction: the pair of microwave vectors of
    the derivative must turn with the direction and not jump. The system has a threefold axis
    and no twofold one, which would cancel the error between two directions."""
    s = _spin(2.0)
    cube = np.linalg.matrix_power(s[0] + 1j * s[1], 3)
    term = cube @ s[2] + s[2] @ cube
    system = SpinSystem(3.0 * (s[2] @ s[2] - 2 * np.eye(5)) + 0.1 * (term + term.conj().T),
                        GAMMA * 2 * s)
    # g_xz tilts the grid; g_zz gives a derivative that the average does not take to 0
    change = (np.zeros((5, 5)), 0.1 * GAMMA * np.array([s[2], 0 * s[2], s[0] + s[2]]), None)
    assert_slopes(system, [change], np.linspace(0.05, 0.75, 101), width_mT=20.0, powder=6, T=2.0)


def test_slopes_where_the_axis_of_the_grid_passes_0_9_along_x():
    """There the grid starts from y instead of x. The parameter tilts g and makes it larger. The
    abundances of two species count, too."""
    def tensor(p):
        n = np.array([0.9 + p, 0.3, math.sqrt(1 - (0.9 + p)**2 - 0.09)])
        across = np.cross([0.0, 0.0, 1.0], n) / math.hypot(n[0], n[1])
        axes = np.array([n, across, np.cross(n, across)])
        return (1 + p) * axes.T @ np.diag([3.0, 2.0, 1.8]) @ axes

    def at(p):
        return SpinSystem.from_tensors(g=tensor(p))

    slope = (tensor(1e-5) - tensor(-1e-5)) / 2e-5
    change = np.zeros((2, 2)), np.array(SpinSystem.from_tensors(g=slope).H1), None
    fields, keywords = np.linspace(0.18, 0.44, 101), dict(width_mT=10.0, powder=5, T=2.0)
    species = [(at(0.0), 0.7), (at(0.0), 0.2)]
    slopes = _Sweep(species, NU, fields, **keywords).slopes([change], [1e-6])
    assert_one_sided(slopes / 0.9, at, 0.0, change, fields, **keywords)


def test_slopes_count_the_abundance_of_every_species():
    """One species by perturbation theory, one with degenerate levels searched anew."""
    spin = spin_half([2.0, 2.5, 4.0])
    twice = SpinSystem(np.kron(spin.H0, np.eye(2)), [np.kron(h, np.eye(2)) for h in spin.H1])
    fields, direction = np.linspace(0.16, 0.45, 101), (0.6, 0, 0.8)
    for system in (spin, twice):
        change = (np.zeros_like(system.H0), 0.1 * np.array(system.H1), None)
        slopes = _Sweep([(system, 0.3)], NU, fields, direction, width_mT=10.0).slopes(
            [change], [1e-6])[:, 0]
        expected = 0.3 * differences(system, [change], 1e-6, fields, direction=direction,
                                     width_mT=10.0)[:, 0]
        np.testing.assert_allclose(slopes, expected, rtol=0, atol=1e-5 * np.abs(expected).max())


@pytest.mark.parametrize("split", [0.0, 1e-11])         # GHz
def test_slopes_where_a_change_lifts_a_degeneracy(split):
    """Every level of one spin twice, or nearly so, in states that rounding mixes, and a change
    that splits them: first order with the gap in the denominator would be wrong by orders of
    magnitude."""
    spin = spin_half([2.0, 2.5, 4.0])
    draw = np.random.default_rng(2)
    U = np.linalg.qr(draw.normal(size=(4, 4)) + 1j * draw.normal(size=(4, 4)))[0]

    def rotated(a):
        return U.conj().T @ a @ U

    system = SpinSystem(rotated(np.kron(spin.H0, np.eye(2))
                                + split * np.kron(np.eye(2), np.diag([0.0, 1.0]))),
                        [rotated(np.kron(h, np.eye(2))) for h in spin.H1])
    # one partner state gains more g than the other, and their energies part
    change = (rotated(np.kron(np.eye(2), np.diag([0.0, 0.5]))),
              np.array([rotated(np.kron(0.1 * h, np.diag([1.0, 0.3]))) for h in spin.H1]), None)
    assert_slopes(system, [change], np.linspace(0.16, 0.45, 101), rel=1e-6,
                  direction=(0.6, 0, 0.8), width_mT=10.0)


def test_slopes_of_a_line_that_crosses_the_limit_of_flat_lines(monkeypatch):
    """Lines flatter than the limit are left out. The limit is put just below the slope of one
    line: a change that lowers the slope takes the line out, and the derivative says so."""
    system = spin_half([2.0, 2.5, 4.0])
    direction = (0.6, 0, 0.8)
    line, = resonance_fields(system, NU, direction, 1.0)
    monkeypatch.setattr(epr, "_FLAT", abs(line.slope) * (1 - 1e-9))
    change = (np.zeros((2, 2)), -0.1 * np.array(system.H1), None)
    assert_slopes(system, [change], np.linspace(line.B - 0.05, line.B + 0.05, 101),
                  direction=direction, width_mT=10.0)


def test_flat_lines_of_merged_directions_are_all_counted(monkeypatch, caplog):
    """With the limit among the slopes, the warning counts as many lines with the site symmetry
    as without it."""
    low = site_model("S4").low(3000.0)
    plain, system = _spin_system(low), _spin_system(low)
    system.symmetry = _symmetry(low)
    fields = np.linspace(0.05, 2.0, 40)
    keywords = dict(width_mT=50.0, powder=6, T=20.0)
    slopes = []
    for one in _powder_grid(plain, 6, 2.0, 20.0)[0]:
        slopes += [abs(r.slope) for r in resonance_fields(plain, NU, one, 2.25, T=20.0)]
    s = np.sort(slopes)[len(slopes) // 4: 3 * len(slopes) // 4]
    k = int(np.argmax(np.diff(s)))                    # a limit between two slopes, not on one
    monkeypatch.setattr(epr, "_FLAT", float(s[k] + s[k + 1]) / 2)
    messages = []
    for one in (plain, system):
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="starkfield"):
            field_swept_spectrum(one, NU, fields, **keywords)
        messages.append(caplog.messages)
    assert len(messages[0]) == 1 and messages[0] == messages[1]


def test_second_derivative_of_the_field_is_in_the_changes_of_a_spin_system():
    """A truncated basis: the levels have a term in B^2, and it moves with the crystal field."""
    model = site_model("S4", names=["B20", "B44"])
    low = model.low(3000.0)
    assert not low.complete
    n, B = np.array([0.6, 0.0, 0.8]), 50.0      # without the term the slopes are off by 5e-5 or more
    system = _spin_system(low)
    vectors = np.linalg.eigh(system.H0 + B * np.tensordot(n, system.H1, 1)
                             + B**2 * np.einsum("a,b,abij->ij", n, n, system.H2))[1]

    def levels(name, step):
        moved = Model(model.hamiltonian, model.params | {name: model.params[name] + step},
                      model.names, 1.0).low(3000.0)
        return _spin_system(moved).levels(B * n)

    for name, (d0, d1, d2) in zip(model.names, _changes(low)):
        change = d0 + B * np.tensordot(n, d1, 1) + B**2 * np.einsum("a,b,abij->ij", n, n, d2)
        slopes = np.einsum("in,ij,jn->n", vectors.conj(), change, vectors).real
        expected = (levels(name, 1e-4) - levels(name, -1e-4)) / 2e-4
        # the models count their energies from their own zero: compare the transitions
        np.testing.assert_allclose(np.diff(slopes), np.diff(expected), rtol=0,
                                   atol=5e-6)


def test_the_derivative_of_a_powder_at_a_c2_site_where_the_grid_jumps():
    """B22 near 0: the axis of the susceptibility is at 45 degrees between x and y, and its sign
    changes within one step of the derivative. The data are even in B22 (a mirror), so B22 is
    found up to its sign."""
    true = dict(B20=140.0, B22=-30.0, B22i=370.0, B40=-580.0, B44=370.0, B60=-30.0, B64=10.0)
    h = Hamiltonian(Ion("Yb3+", basis="multiplet"), "C2")
    names = ["B20", "B22", "B22i"]
    B = np.linspace(0.05, 1.0, 60)

    def spectrum(signal):
        return ds.EPRSpectrum(B, signal, NU, 5.0, 0.02, width=60.0, points=4)

    empty = spectrum(np.gradient(np.exp(-((B - 0.3) / 0.05) ** 2)))
    near = true | {"B22": 1e-6}

    def at(name=None, step=0.0):
        return Model(h, near | ({name: near[name] + step} if name else {}), names, 1.0)

    out, _ = empty.curve(at(), {}).derivative(np.array([1.0]))
    for k, name in enumerate(names):
        step = 1e-5 * max(abs(near[name]), 1.0)
        expected = (empty.physics(at(name, step), {})[0]
                    - empty.physics(at(name, -step), {})[0]) / (2 * step)
        np.testing.assert_allclose(out[:, k], expected, rtol=0, atol=1e-4)
        assert name == "B22" or np.abs(expected).max() > 0.1

    signal = empty.physics(Model(h, true, names, 1.0), {})[0]
    signal = signal / np.abs(signal).max() + np.random.default_rng(5).normal(0, 0.02, len(B))
    E = h.solve(true).relative
    fit = DataFit(h, [ds.Levels(E[[1, 2, 3]], 2.0), spectrum(signal)], true, free=names)
    at_truth = fit.problem.residual(np.array([true[n] for n in fit.problem.names]))
    # not from B22 = 0 itself, where the data have no slope. The second start is where the grid
    # changes to another axis: a fit that takes the jump of the spectrum for a slope stays there
    # (chi2 9049), and this one goes on to a minimum
    result = fit.fit("lm", start=dict(B20=141.0, B22=0.01, B22i=372.0))
    assert result.chi2 <= at_truth @ at_truth
    assert abs(abs(result.params["B22"]) - 30.0) < 4 * result.errors["B22"] < 8
    result = fit.fit("lm", start=dict(B20=135.62141, B22=14.05928, B22i=375.80035))
    assert result.optimality.is_minimum() and result.chi2 < 1000


# ---------------------------------------------------------------- method="fields"

SHAPES = ("gaussian", "lorentzian", "pseudo-voigt")


def record_system(name):
    return library.load(name).spin_hamiltonian().system()


def both(system, nu, fields, **keywords):
    """The spectrum by the two methods."""
    return (field_swept_spectrum(system, nu, fields, **keywords),
            field_swept_spectrum(system, nu, fields, method="fields", **keywords))


def direct_sum(system, nu, fields, n, width, T=None):
    """Written out: at every field every pair of levels, |<j|b.dH/dB|i>|^2 averaged over two b normal
    to n, times the population difference, times a Gaussian of full width ``width`` in GHz."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    u = np.cross(n, (0.3, -0.5, 0.8))
    u /= np.linalg.norm(u)
    w = np.cross(n, u)
    sigma = width / (2 * math.sqrt(2 * math.log(2)))
    out = np.zeros(len(fields))
    for f, B in enumerate(fields):
        E, V = np.linalg.eigh(system.hamiltonian(B * n))
        # dH/dB_a by a difference of H itself, exact for terms up to B^2
        dH = [system.hamiltonian(B * n + 0.5 * e) - system.hamiltonian(B * n - 0.5 * e)
              for e in np.eye(3)]
        if T is not None:
            p = np.exp(-(E - E[0]) * sc.h * 1e9 / (sc.k * T))
            p /= p.sum()
        for i in range(len(E)):
            for j in range(i + 1, len(E)):
                probability = sum(abs(np.vdot(V[:, j], (b[0] * dH[0] + b[1] * dH[1] + b[2] * dH[2])
                                              @ V[:, i])) ** 2 for b in (u, w)) / 2
                population = 1 / len(E) if T is None else p[i] - p[j]
                x = nu - (E[j] - E[i])
                out[f] += (probability * population * math.exp(-x**2 / (2 * sigma**2))
                           / (sigma * math.sqrt(2 * math.pi)))
    return out


@pytest.mark.parametrize("powder", [None, 8])
def test_fields_method_is_the_line_method_where_the_slope_is_constant(powder):
    """A spin 1/2: E_2 - E_1 is linear in B and the matrix element does not change, so the two
    methods are the same function, for every line shape and its derivative."""
    system = SpinSystem.from_tensors(g=np.diag([G_PERP, 2.6, G_PAR]))
    fields = np.linspace(0.12, 0.40, 141)
    keywords = dict(width_GHz=0.3, powder=powder, direction=(0.3, 0.2, 0.9))
    for shape in SHAPES:
        lines, direct = both(system, NU, fields, shape=shape, **keywords)
        assert lines.max() > 0
        np.testing.assert_allclose(direct, lines, rtol=0, atol=1e-10 * lines.max())
        lines, direct = both(system, NU, fields, shape=shape, derivative=True, **keywords)
        np.testing.assert_allclose(direct, lines, rtol=0, atol=1e-5 * np.abs(lines).max())


def test_fields_method_takes_the_population_at_every_field():
    """A spin 1/2 at 0.1 K: |<up|b.dH/dB|down>|^2 = (g mu_B)^2/4, the population difference is
    tanh(h gap / 2 k T) with the gap of the field, not of the resonance."""
    system = SpinSystem.from_tensors(g=2 * np.eye(3))
    fields, width, T = np.linspace(0.2, 0.5, 61), 2.0, 0.1
    gap = 2 * GAMMA * fields
    sigma = width / np.sqrt(8 * np.log(2))
    expected = (GAMMA**2 * np.tanh(sc.h * gap * 1e9 / (2 * sc.k * T))
                * np.exp(-((NU - gap) / sigma) ** 2 / 2) / (sigma * np.sqrt(2 * np.pi)))
    out = field_swept_spectrum(system, NU, fields, width_GHz=width, T=T, method="fields")
    np.testing.assert_allclose(out, expected, rtol=0, atol=1e-7 * expected.max())


def test_fields_method_with_two_species():
    """Each species counts with its abundance."""
    one = record_system("yb171-y2sio5-1-z1-tiranov2018")
    two = SpinSystem.from_tensors(g=np.diag([G_PERP, 2.6, G_PAR]))
    fields = np.linspace(0.02, 0.10, 41)
    keywords = dict(width_GHz=0.2, method="fields")
    n = (0.0, 1.0, 0.0)
    both_species = field_swept_spectrum([(one, 0.2), (two, 0.7)], 2.5, fields, n, **keywords)
    expected = 0.2 * direct_sum(one, 2.5, fields, n, 0.2, None) + 0.7 * direct_sum(
        two, 2.5, fields, n, 0.2, None)
    np.testing.assert_allclose(both_species, expected, rtol=0, atol=1e-9 * expected.max())


def test_fields_method_where_levels_meet():
    """At B = 0 the value is the limit B -> 0. A doublet that the field does not split at all has
    no transition, although b1 connects its two states."""
    system = SpinSystem.from_tensors(g=2 * np.eye(3))
    keywords = dict(width_GHz=0.3, shape="lorentzian")
    lines, direct = both(system, 1.0, np.array([0.0, 1e-9, 1e-3, 0.1]), **keywords)
    np.testing.assert_allclose(direct, lines, rtol=1e-5)
    assert direct[0] > 1
    flat = SpinSystem.from_tensors(g=np.diag([2.0, 2.0, 0.0]))
    assert not field_swept_spectrum(flat, 1.0, np.linspace(0, 0.1, 5), Z, method="fields",
                                    **keywords).any()


def test_lines_warn_where_a_transition_turns_back_within_the_width(caplog):
    """171Yb3+:Y2SiO5 0.1 MHz above a turning frequency: both lines of the transition are strong
    there, their sum is twice the true value."""
    system = record_system("yb171-y2sio5-1-z1-tiranov2018")
    n = (0.0, 1.0, 0.0)
    low = minimize_scalar(lambda B: np.diff(system.levels((0, B, 0))[1:3])[0], bounds=(0.03, 0.1),
                          method="bounded", options={"xatol": 1e-10})
    lines, direct = both(system, low.fun + 1e-4, np.array([low.x]), direction=n, width_GHz=0.01)
    assert lines[0] == pytest.approx(2 * direct[0], rel=0.05)
    assert "turn back within the width" in caplog.text
    caplog.clear()
    field_swept_spectrum(system, low.fun + 0.2, np.array([low.x]), n, width_GHz=0.01)
    assert "turn back" not in caplog.text


def test_fields_method_with_degenerate_levels():
    """An uncoupled nuclear spin doubles every level and halves its population: the same spectrum
    as without it. The two states of one level are no transition, also in a Lorentzian."""
    g = np.diag([G_PERP, 2.6, G_PAR])
    bare, doubled = SpinSystem.from_tensors(g=g), SpinSystem.from_tensors(g=g, I=0.5)
    fields = np.linspace(0.12, 0.40, 71)
    for T in (None, 0.3):
        keywords = dict(width_GHz=0.5, shape="lorentzian", T=T, method="fields", powder=4)
        expected = field_swept_spectrum(bare, NU, fields, **keywords)
        np.testing.assert_allclose(field_swept_spectrum(doubled, NU, fields, **keywords), expected,
                                   rtol=0, atol=1e-12 * expected.max())


@pytest.mark.parametrize("powder", [None, 4])
def test_fields_method_against_lines_for_167er(powder):
    """167Er:Y2SiO5, site 1: the slopes and matrix elements change across a line, so the two methods
    agree only in the limit of a narrow line; the difference falls with the width."""
    system = record_system("er167-y2sio5-1-z1-chen2018")
    fields = np.linspace(0.04, 0.12, 2001 if powder is None else 401)
    errors = []
    for width in (0.04, 0.01):
        lines, direct = both(system, NU, fields, direction=(0.0, 0.0, 1.0), width_GHz=width,
                             powder=powder)
        assert lines.max() > 0
        errors.append(np.abs(direct - lines).max() / lines.max())
    print("167Er, width 0.04 and 0.01 GHz: largest difference / largest value", errors)
    assert errors[1] < errors[0] / 2.5 and errors[1] < 0.01


@pytest.mark.parametrize("name, n, pair, inside", [
    ("yb171-y2sio5-1-z1-tiranov2018", (0.0, 1.0, 0.0), (1, 2), (0.03, 0.10)),
    ("er167-y2sio5-1-z1-chen2018", (0.0, 0.0, 1.0), (6, 7), (0.005, 0.025))])
def test_fields_method_at_a_turning_point(name, n, pair, inside):
    """A minimum of E_j - E_i against B: at, just above and below it in frequency, against the sum
    written out above. The line method has no line below it and no finite one at it."""
    system = record_system(name)
    i, j = pair

    def gap(B):
        E = system.levels(B * np.asarray(n))
        return E[j] - E[i]

    low = minimize_scalar(gap, bounds=inside, method="bounded", options={"xatol": 1e-10})
    assert inside[0] + 1e-3 < low.x < inside[1] - 1e-3
    width = 0.01
    fields = np.linspace(0.5 * low.x, 1.5 * low.x, 151)
    for offset in (-0.5, 0.0, 0.5):
        nu = low.fun + offset * width
        for T in (None, 0.05):
            expected = direct_sum(system, nu, fields, n, width, T)
            out = field_swept_spectrum(system, nu, fields, n, width_GHz=width, T=T,
                                       method="fields")
            assert expected.max() > 0
            np.testing.assert_allclose(out, expected, rtol=0, atol=1e-9 * expected.max())
    below = low.fun - 0.5 * width
    lines, direct = both(system, below, fields, direction=n, width_GHz=width)
    at = np.argmin(np.abs(fields - low.x))
    assert lines[at] < 0.2 * direct[at]


def test_fields_method_with_a_quadratic_zeeman_term():
    """A B^2 term in the spin changes both the gap and dH/dB along the sweep."""
    Y = np.zeros((3, 3, 3))
    Y[2, 2, 2], Y[0, 2, 0] = 3.0, 1.5                                          # GHz/T^2
    system = SpinSystem.from_tensors(g=np.diag([G_PERP, 2.6, G_PAR]), quadratic=np.eye(3),
                                     quadratic_spin=Y)
    n, width = (0.3, 0.2, 0.9), 0.3
    fields = np.linspace(0.12, 0.40, 57)
    for T in (None, 0.3):
        expected = direct_sum(system, NU, fields, n, width, T)
        out = field_swept_spectrum(system, NU, fields, n, width_GHz=width, T=T, method="fields")
        assert expected.max() > 0
        np.testing.assert_allclose(out, expected, rtol=0, atol=1e-9 * expected.max())
    linear = SpinSystem(system.H0, system.H1)
    other = field_swept_spectrum(linear, NU, fields, n, width_GHz=width, method="fields")
    assert np.abs(other - direct_sum(system, NU, fields, n, width)).max() > 0.05 * other.max()


def test_derivative_of_the_fields_method_at_a_turning_point():
    system = record_system("yb171-y2sio5-1-z1-tiranov2018")
    n, width, nu = (0.0, 1.0, 0.0), 0.02, 1.44
    fields = np.linspace(0.03, 0.10, 14001)
    keywords = dict(direction=n, width_GHz=width, method="fields")
    y = field_swept_spectrum(system, nu, fields, **keywords)
    slope = field_swept_spectrum(system, nu, fields, derivative=True, **keywords)
    np.testing.assert_allclose(slope[1:-1], np.gradient(y, fields)[1:-1], rtol=0,
                               atol=1e-4 * np.abs(slope).max())


def test_fields_method_does_not_depend_on_the_block(monkeypatch):
    system = record_system("yb171-y2sio5-1-z1-tiranov2018")
    keywords = dict(width_GHz=0.05, powder=3, method="fields", T=1.0)
    fields = np.linspace(0.0, 0.2, 23)
    whole = field_swept_spectrum(system, 2.5, fields, **keywords)
    monkeypatch.setattr(epr, "_ELEMENTS", 7 * system.dim**2)
    np.testing.assert_allclose(field_swept_spectrum(system, 2.5, fields, **keywords), whole,
                               rtol=1e-12, atol=0)


def test_fields_method_refuses_and_is_named_by_the_warning(caplog):
    system = SpinSystem.from_tensors(g=2 * np.eye(3))
    fields = np.linspace(0.3, 0.4, 11)
    with pytest.raises(ValueError, match="width_GHz, not width_mT"):
        field_swept_spectrum(system, NU, fields, width_mT=1.0, method="fields")
    with pytest.raises(ValueError, match="exactly one"):
        field_swept_spectrum(system, NU, fields, method="fields")
    with pytest.raises(ValueError, match="'lines' or 'fields'"):
        field_swept_spectrum(system, NU, fields, width_GHz=0.1, method="grid")
    with pytest.raises(ValueError, match="frequency"):
        field_swept_spectrum(system, -1.0, fields, width_GHz=0.1, method="fields")
    with pytest.raises(ValueError, match="b1"):
        field_swept_spectrum(system, NU, fields, width_GHz=0.1, method="fields", b1="sideways")
    for method in ("lines", "fields"):
        with pytest.raises(ValueError, match="one direction"):
            field_swept_spectrum(system, NU, fields, np.eye(3), width_GHz=0.1, method=method)
    flat = record_system("yb171-y2sio5-1-z1-tiranov2018")
    turning = minimize_scalar(lambda B: np.diff(flat.levels((0, B, 0))[1:3])[0], bounds=(0.03, 0.1),
                              method="bounded", options={"xatol": 1e-10})
    with caplog.at_level(logging.WARNING, logger="starkfield"):
        field_swept_spectrum(flat, turning.fun, fields, (0, 1, 0), width_GHz=0.01)
    assert 'method="fields"' in caplog.text


@pytest.mark.parametrize("keywords", [{}, {"powder": 4}, {"derivative": True}, {"T": 1.0}])
def test_method_fields_at_zero_field_alone(keywords):
    """No resonance is searched, so no field above zero is needed."""
    system = SpinSystem.from_tensors(g=2 * np.eye(3), A=9.5 * np.eye(3), I=0.5)
    both = dict(width_GHz=0.2, method="fields", **keywords)
    alone = field_swept_spectrum(system, 9.5, [0.0], **both)
    assert np.isfinite(alone).all()
    assert alone == pytest.approx(field_swept_spectrum(system, 9.5, [0.0, 0.05], **both)[:1])
    with pytest.raises(ValueError, match="field above zero"):
        field_swept_spectrum(system, 9.5, [0.0], width_GHz=0.2)


@pytest.mark.parametrize("call", [
    lambda s, n: epr.resonance_fields(s, 95.0, n, 3.0),
    lambda s, n: epr.rotation_pattern(s, 95.0, [n, (0, 0, 1)], 3.0),
    lambda s, n: epr.field_swept_spectrum(s, 95.0, np.linspace(0.1, 3.0, 50), n, width_mT=20)],
    ids=["fields", "rotation", "sweep"])
def test_lines_say_where_second_order_is_doubtful(call, caplog):
    """167Er: second order is 170 MHz off at the highest line."""
    field = {"B20": 300.0, "B22": 100.0, "B40": -200.0, "B44": 100.0, "B60": 200.0, "B64": 30.0}
    scheme = Hamiltonian(Ion("Er3+", basis="multiplet"), "D2").solve(field)
    system = spin_hamiltonian(scheme, 0, "167Er", gamma_inf=-60.0).system()
    n = np.array([0.6, 0.3, 0.74]) / np.linalg.norm([0.6, 0.3, 0.74])
    with caplog.at_level(logging.WARNING, "starkfield.hyperfine"):
        call(system, n)
    assert [r.getMessage().count("second order can be wrong") for r in caplog.records] == [1]


def test_second_order_is_judged_inside_the_sweep(monkeypatch):
    """With a width in GHz lines are searched a little beyond the sweep; the check stays inside."""
    seen = []
    monkeypatch.setattr(epr, "_tell_fields", lambda system, found: seen.extend(B for _, B in found))
    system = SpinSystem.from_tensors(g=2 * np.eye(3))
    line = epr.resonance_fields(system, 9.5, (0, 0, 1), 1.0)[0].B
    seen.clear()
    field_swept_spectrum(system, 9.5, np.linspace(0.01, 0.95 * line, 50), width_GHz=0.1)
    assert seen == [pytest.approx(0.95 * line)]


def test_the_memory_of_a_spectrum_does_not_grow_with_fields_times_lines(monkeypatch):
    spin = SpinSystem.from_tensors(g=np.diag([2.0, 2.5, 4.0]))
    sweep = _Sweep(spin, NU, np.linspace(0.05, 0.5, 40000), width_mT=3.0, powder=20)
    tracemalloc.start()
    out = sweep.spectrum()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 200e6, f"{peak / 1e6:.0f} MB"
    monkeypatch.setattr(epr, "_PROFILE", 2**30)                     # all lines at once
    assert out == pytest.approx(sweep.spectrum(), rel=1e-12, abs=1e-12 * np.abs(out).max())


@pytest.mark.parametrize("limit", [2.4, 0.5])
def test_a_time_limit_holds_where_one_evaluation_takes_long(limit, monkeypatch, caplog):
    """An evaluation of 1.5 s: the fit ends within one of them after its limit (with a limit
    below one evaluation it takes two, the screen and the start), says that it gives no error
    bars, and says before the search that one evaluation is longer than the limit."""
    spectrum = _Sweep.spectrum

    def slow(self, width=None):
        time.sleep(1.5)
        return spectrum(self, width)

    monkeypatch.setattr(_Sweep, "spectrum", slow)
    model = site_model("S4", names=["B20"])
    fit = DataFit(model.hamiltonian, [powder_set(4)], model.params, free=["B20"])
    begin = time.time()
    result = fit.fit(max_seconds=limit)
    assert time.time() - begin < max(limit, 1.5) + 2 * 1.5 + 2
    assert result.stopped and np.isnan(result.covariance).all()
    assert any("error bars were not worked out" in w for w in result.warnings)
    said = [r.getMessage() for r in caplog.records if "one evaluation" in r.getMessage()]
    assert len(said) == (limit < 1.5)


def slow_sweeps(monkeypatch, seconds, which=lambda call: True):
    """Make evaluations of an EPR curve take longer."""
    spectrum, calls = _Sweep.spectrum, []

    def slow(self, width=None):
        calls.append(None)
        if which(len(calls)):
            time.sleep(seconds)
        return spectrum(self, width)

    monkeypatch.setattr(_Sweep, "spectrum", slow)


def determined_fit():
    """A fit of B20 to a powder curve of the model itself, with a little noise."""
    model = site_model("S4", names=["B20"])
    blank = powder_set(4)
    curve = blank.physics(model, {})[0]
    sigma = 0.02 * np.abs(curve).max()
    y = curve + np.random.default_rng(1).normal(0.0, sigma, len(curve))
    data = ds.EPRSpectrum(blank.axis, y, NU, 5.0, sigma, width=30.0, points=4)
    return DataFit(model.hamiltonian, [data], model.params, free=["B20"])


def test_the_limit_advised_for_the_error_bars_is_enough(monkeypatch):
    """A minimum without the time for its errors is not called failed, and the limit that the
    result names gives them."""
    monkeypatch.setattr(fit_data._DataProblem, "_errors_take", lambda problem: 100.0)
    fit = determined_fit()
    result = fit.fit(max_seconds=60.0)
    assert result.state == "unfinished" and not result.stopped
    assert np.isnan(result.covariance).all() and "a minimum was reached" in result.state_text
    advised = float(re.search(r"max_seconds=(\d+) or more", result.state_text)[1])
    assert any(f"max_seconds={advised:g} or more" in w for w in result.warnings
               if "error bars were not worked out" in w)
    assert any("no time for the errors" in n for n in predict(result, ["levels"]).notes)
    assert plain(result.state_text).endswith(f"Give a time limit of {advised:g} s or more.")
    result = fit.fit(max_seconds=advised)
    assert result.state != "unfinished" and np.isfinite(result.errors["B20"])


def test_one_stalled_evaluation_does_not_spend_the_time_for_the_errors(monkeypatch):
    fit = determined_fit()
    slow_sweeps(monkeypatch, 1.5, which=lambda call: call == 3)
    result = fit.fit(max_seconds=7.0)
    assert result.state not in ("failed", "unfinished") and np.isfinite(result.errors["B20"])
    assert not any("error bars were not worked out" in w for w in result.warnings)


def test_the_sweeps_that_a_spectrum_keeps_are_not_pickled():
    model = site_model("S4", names=["B20"])
    data = powder_set(40)
    empty = len(pickle.dumps(data))
    data.physics(model, {})
    assert data._found and len(pickle.dumps(data)) < empty + 1000


def test_jacobians_that_were_looked_up_do_not_make_the_errors_look_cheap():
    problem = fit_data._DataProblem.__new__(fit_data._DataProblem)
    problem._start_clock()
    problem.names = ["B20"]
    problem.times["residual"] += [0.9] * 5
    problem.times["jacobian"] += [1e-4] * 19 + [0.9]
    assert problem._errors_take() == pytest.approx(5 * 1.8)


def ticking(monkeypatch, one, slope):
    """A clock of its own, so that nothing waits: a residual at new values takes ``one``
    seconds, slopes there ``slope``, and what was calculated before takes nothing."""
    now, seen, at = [1000.0], set(), [None]
    monkeypatch.setattr(time, "time", lambda: now[0])
    monkeypatch.setattr(time, "perf_counter", lambda: now[0])

    def keyed(name):
        method = getattr(fit_data._DataProblem, name)

        def run(problem, x, match=None):
            at[0] = name, np.asarray(x).tobytes()
            return method(problem, x, match)
        monkeypatch.setattr(fit_data._DataProblem, name, run)

    keyed("residual")
    keyed("jacobian")
    took = fit_data._DataProblem._took

    def timed(problem, kind, _):
        seconds = {"residual": one, "jacobian": slope}[kind] * (1e-4 if at[0] in seen else 1.0)
        seen.add(at[0])
        now[0] += seconds
        took(problem, kind, seconds)

    monkeypatch.setattr(fit_data._DataProblem, "_took", timed)

    def run(fit, **kwargs):
        """(result, seconds) of one fit, as if nothing had been calculated before."""
        seen.clear()
        begin = now[0]
        return fit.fit(**kwargs), now[0] - begin

    return run


FIELD = dict(zeta=2900.0, B20=200.0, B40=-500.0, B44=700.0, B60=-50.0, B64=300.0)


def test_a_search_shortened_for_the_errors_says_so(monkeypatch):
    run = ticking(monkeypatch, 1.0, 1.0)
    result, _ = run(determined_fit(), max_seconds=80.0)
    assert any("The search was shortened to keep" in w for w in [*result.notes, *result.warnings])
    assert np.isfinite(result.errors["B20"])


@pytest.mark.parametrize("free", [("B20", "B40"), ("B20", "B40", "B44", "B60", "B64")])
@pytest.mark.parametrize("one", [0.5, 5.0, 50.0])
def test_the_advised_limit_gives_the_errors_when_followed_once(free, one, monkeypatch):
    """Evaluations over two decades, with the time limit around what the errors need."""
    run = ticking(monkeypatch, one, one)
    model = Hamiltonian(Ion("Yb3+"), "S4")
    energies = model.energies(FIELD)
    levels = ds.Levels(np.unique(np.round(energies - energies[0], 3))[:7], sigma=1.0)
    fit = DataFit(model, [levels], {k: v for k, v in FIELD.items() if k not in free},
                  free=list(free))
    need = (2 * len(free) + 3) * 2 * one + 2 * one          # errors and the last step
    cases = [(f, 1.02) for f in (0.7, 1.5, 2.2, 3.5, 7.0)]
    cases.append((1.5, 1.0))        # from the exact values a minimum is there at once
    minima_followed = 0
    for factor, off in cases:
        how = dict(start={n: off * FIELD[n] for n in free}, n_starts=2, n_screen=8)
        limit = factor * need
        result, seconds = run(fit, max_seconds=limit, **how)
        said = [*result.notes, *result.warnings]
        errors = np.isfinite(result.covariance).all()
        # never both shortened and skipped
        assert errors or not any("search was shortened" in n for n in said), limit
        if limit >= 2.2 * need:
            assert seconds <= 1.1 * limit
        told = re.search(r"(?:Give max_seconds=|, at least )(\d+)", " ".join(said))
        if not told:
            continue
        advised = float(told[1])
        assert advised > limit
        minimum = result.state == "unfinished"          # else "at least": nothing is promised
        result, seconds = run(fit, max_seconds=advised, **how)
        assert seconds <= 1.1 * advised
        if minimum:
            minima_followed += 1
            assert result.state not in ("failed", "unfinished")
            assert np.isfinite(result.covariance).all()
    assert minima_followed


def test_the_model_at_new_values_is_not_timed_as_part_of_its_slopes(monkeypatch):
    """The errors take an evaluation and the slopes at every point: counted twice, the estimate
    after the first jacobian was far from the one before it, and time kept for the errors was
    then too little."""
    fit = determined_fit()
    problem = fit.problem._copy()
    problem._start_clock()
    slow_sweeps(monkeypatch, 0.5)
    problem.jacobian(np.array([400.0]))
    assert problem.times["jacobian"][-1] < 0.5


@pytest.mark.slow
def test_the_advised_limit_is_enough_for_a_powder_spectrum():
    """The case in which 60 s advised 96 s, and 96 s advised 148 s."""
    model = Hamiltonian(Ion("Yb3+"), "S4")
    free = ["B20", "B40", "B44", "B60", "B64"]
    axis = np.linspace(0.05, 1.5, 400)
    blank = ds.EPRSpectrum(axis, np.ones(400), 9.6, 8.0, 1.0, width=20.0, points=40)
    curve = blank.physics(Model(model, FIELD, ["B20"], 1.0), {})[0]
    sigma = 0.02 * np.abs(curve).max()
    y = curve + np.random.default_rng(0).normal(0.0, sigma, 400)
    data = ds.EPRSpectrum(axis, y, 9.6, 8.0, sigma, width=20.0, points=40)
    energies = model.energies(FIELD)
    levels = ds.Levels(np.unique(np.round(energies - energies[0], 3))[:4], sigma=3.0)
    fit = DataFit(model, [data, levels], {"zeta": FIELD["zeta"]}, free=free)
    limit, advised = 60.0, False
    for _ in range(5):
        begin = time.time()
        result = fit.fit(max_seconds=limit, start={n: 1.02 * FIELD[n] for n in free})
        seconds = time.time() - begin
        if result.state == "failed" and result.stopped and not advised:
            limit *= 2              # a slow computer: no minimum yet, and no limit named for it
        elif result.state == "unfinished" and not advised:
            limit = float(re.search(r"max_seconds=(\d+) or more", result.state_text)[1])
            advised = True
        else:
            break
    assert result.state not in ("failed", "unfinished") and np.isfinite(result.covariance).all()
    assert seconds <= 1.1 * limit


@pytest.mark.parametrize("keywords", [dict(width=3.0), dict(width=3.0, derivative=False),
                                      dict(width=0.1, width_unit="GHz"),
                                      dict(width=200.0)])
def test_narrow_gaussians_give_the_spectrum_of_all_field_points(keywords, monkeypatch):
    """A narrow gaussian is calculated near its line only. Value and derivative with respect to
    the parameters are those of every line at every field, also for fields in any order."""
    fields = np.random.default_rng(1).permutation(np.linspace(0.05, 1.5, 500))
    narrow = keywords["width"] < 100
    keywords = dict(points=8) | keywords
    model = site_model("S4", names=["B20", "B44"])

    def calculate():
        data = ds.EPRSpectrum(fields, fields, NU, 8.0, 1.0, **keywords)
        curve = data.curve(model, {})
        return curve.columns[:, 0], curve.derivative(np.array([1.0]))[0]

    dense = []
    real = _Sweep._profiles
    monkeypatch.setattr(_Sweep, "_profiles",
                        lambda self, *args: dense.append(1) or real(self, *args))
    value, slopes = calculate()
    assert bool(dense) != narrow                     # which of the two ways was taken
    monkeypatch.setattr(epr, "_NARROW", 0.0)
    everywhere, every_slope = calculate()
    assert np.abs(everywhere).max() > 0 and np.abs(every_slope).max() > 0
    np.testing.assert_allclose(value, everywhere, rtol=0, atol=1e-13 * np.abs(everywhere).max())
    # the slopes are central differences with steps of 1e-4 of a width
    np.testing.assert_allclose(slopes, every_slope, rtol=0,
                               atol=1e-10 * np.abs(every_slope).max())
