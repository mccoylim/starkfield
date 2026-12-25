"""Resonance fields and spectra against closed forms, dense field scans and sum rules."""
import logging

import numpy as np
import pytest
from scipy import constants as sc
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar

from starkfield import Hamiltonian, Ion
from starkfield.constants import GHZ, MU_B, MU_N
from starkfield.epr import field_swept_spectrum, resonance_fields, rotation_pattern
from starkfield.field import euler_matrix
from starkfield.hyperfine import SpinSystem, _spin, hyperfine_levels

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
