"""Clock points (starkfield.clock): published points of 167Er, 141Pr, 151Eu and 171Yb, finite
differences of plain diagonalisations, and the width against random fields."""
import logging
import re
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial import cKDTree

from starkfield import (Hamiltonian, HyperfineLines, Ion, clock_points, draw_tensors, free_ion,
                        library, spread)
from starkfield.clock import _circle, _completeness, _exact_width, _Model
from starkfield.constants import GHZ, MU_B, MU_N
from starkfield.hyperfine import (SpinHamiltonian, SpinSystem, find_zefoz, hyperfine_levels,
                                  isotope, spin_hamiltonian)
from starkfield.optical import expand_intensity, intensity_basis
from starkfield.response import electric_operator, perturbed


def dense(m):
    return np.asarray(m.toarray() if hasattr(m, "toarray") else m, complex)


def plain(system):
    """B -> energies of H0 + B.H1 (+ B.H2.B) by numpy.linalg.eigvalsh, apart from the package."""
    H0, H1 = dense(system.H0), np.array([dense(h) for h in system.H1])

    def levels(B):
        H = H0 + np.tensordot(B, H1, 1)
        if system.H2 is not None:
            H = H + np.einsum("a,b,abij->ij", B, B, system.H2)
        return np.linalg.eigvalsh(H)
    return levels


def differences(f, B, h=1e-5):
    """Gradient and second derivatives of f(B) by central differences."""
    e = h * np.eye(3)
    gradient = np.array([(f(B + a) - f(B - a)) / (2 * h) for a in e])
    curvature = np.array([[(f(B + a + b) - f(B + a - b) - f(B - a + b) + f(B - a - b)) / (4 * h * h)
                           for b in e] for a in e])
    return gradient, curvature


def nearest(points, lower, upper, B):
    """The point of the pair closest to B or -B, and the distance in tesla."""
    mine = [p for p in points if (p.lower, p.upper) == (lower, upper)]
    assert mine, (lower, upper)
    away = [min(np.linalg.norm(p.B - B), np.linalg.norm(p.B + B)) for p in mine]
    return mine[int(np.argmin(away))], min(away)


# ---------------------------------------------------------------- 167Er:Y2SiO5

# D. L. McAuslan, J. G. Bartholomew, M. J. Sellars and J. J. Longdell, arXiv:1201.4610. Ground-state
# tensors of the two sites, p. 7 (g; A and Q in MHz), in the frame D1, D2, b; H = muB B.g.S + I.A.S
# + I.Q.I - mu_n g_n B.I (Eq. 5, p. 2) with g_n = -0.1618 (p. 2)
ER = {1: (((2.92, -3.08, -3.68), (-3.08, 8.19, 5.96), (-3.68, 5.96, 5.52)),
          ((69.35, -580.73, -248.83), (-580.73, 696.30, 682.49), (-248.83, 682.49, 495.54)),
          ((21.40, -8.18, -15.27), (-8.18, 3.79, 0.60), (-15.27, 0.60, -25.20))),
      2: (((14.75, -2.02, 2.62), (-2.02, 1.89, -0.93), (2.62, -0.93, 0.05)),
          ((-1521.40, 178.11, -141.76), (178.11, 172.09, 212.54), (-141.76, 212.54, 199.01)),
          ((-3.50, -19.84, 24.22), (-19.84, 50.40, 6.73), (24.22, 6.73, -46.90)))}
# Table IV, p. 10: site, the two states (from 1), maximum curvature (Hz/G^2), field D1, D2, b (kG),
# drive strength (kHz/G), frequency (MHz)
TABLE_IV = [(1, 7, 8, 1193, (11.43, -6.136, 13.73), 279.1, 905.7),
            (2, 10, 11, 225.7, (-7.992, 3.529, 43.36), 361.9, 408.0),
            (2, 7, 8, 392.7, (-13.30, 9.169, 88.78), 243.0, 239.8),
            (2, 11, 12, 1153, (-1.029, -4.825, 0.2901), 887.0, 324.0),
            (2, 12, 13, 1458, (-2.264, -6.259, 6.567), 427.0, 105.9),
            (2, 5, 6, 1615, (0.5843, 4.024, 1.173), 1292, 322.2),
            (2, 6, 7, 1790, (-0.5366, 0.2861, 2.748), 2796, 183.8),
            (2, 6, 7, 1805, (-0.2467, -0.7551, 1.411), 4956, 465.2),
            (2, 12, 13, 1812, (-0.7285, 0.09411, 4.776), 4276, 417.9)]


def er(site, g_n):
    g, A, Q = (np.array(x, float) for x in ER[site])
    return SpinHamiltonian.from_tensors(3.5, g=g, A=A / 1e3, Q=Q / 1e3, g_n=g_n).system()


def row(line):
    site, a, b, curvature, kG, strength, MHz = line
    return site, a - 1, b - 1, curvature, 0.1 * np.array(kG), strength, MHz


def slopes(states, field, B, i, j):
    """Gradient and curvature of the pair (i, j) of the levels of ``states`` at B by perturbation
    theory, with dH/dB of the system ``field``."""
    e, v = np.linalg.eigh(dense(states.hamiltonian(B)))
    out = []
    for n in (i, j):
        x = np.array([v[:, n].conj() @ dense(h) @ v for h in field.H1])
        gap = e[n] - e
        gap[n] = np.inf
        out.append((x[:, n].real, 2 * ((x / gap) @ x.conj().T).real))
    return out[1][0] - out[0][0], out[1][1] - out[0][1]


def test_er_table_iv_mixes_two_signs_of_the_nuclear_term():
    """The nine rows follow with the states of H for g_n = +0.1618, the sign opposite to Eq. 5 with
    the printed g_n = -0.1618, and the derivative dH/dB of Eq. 15 for -0.1618. Frequencies: to the
    print precision with +0.1618; with -0.1618 three rows are off by 2 to 33 MHz. Zeros of the
    slope: a Newton step along the softest axis is 1.6 mT at most with the two signs mixed (10 mT
    for row 3, at 9 T), and 1.7 to 9.4 T in rows 1 to 3 with +0.1618 in both places. So rows 1 to 3
    are no clock points of any Hamiltonian."""
    miss, step = {}, {}
    for line in TABLE_IV:
        site, i, j, _, B, _, MHz = row(line)
        plus, minus = er(site, 0.1618), er(site, -0.1618)
        for name, system in (("+", plus), ("-", minus)):
            levels = plain(system)(B)
            miss.setdefault(name, []).append(1e3 * (levels[j] - levels[i]) - MHz)
        for name, field in (("same", plus), ("mixed", minus)):
            gradient, curvature = slopes(plus, field, B, i, j)
            U, s, _ = np.linalg.svd(curvature)
            step.setdefault(name, []).append(1e3 * abs(U[:, 2] @ gradient) / s[2])             # mT
    assert np.abs(miss["+"]).max() < 0.06
    assert np.abs(miss["-"][:3]) == pytest.approx([1.9, 32.5, 12.7], abs=0.3)
    assert np.array(step["mixed"]) == pytest.approx(
        [1.2, 1.5, 10.1, 0.06, 0.11, 0.04, 0.01, 0.04, 0.04], abs=0.06)
    assert np.array(step["same"][:3]) == pytest.approx([1752, 3464, 9442], rel=0.01)


def test_er_table_iv_strength_and_near_clock_rows():
    """Drive strength = length of the vector |<u|dH/dB_a|l>|, a = x, y, z: all nine rows within
    2 % at the printed fields. Rows 2 and 3 give the printed curvature (half the largest
    |eigenvalue|) at the printed field."""
    for number, line in enumerate(TABLE_IV, 1):
        site, i, j, curvature, B, strength, _ = row(line)
        system = er(site, 0.1618)
        x = system.transition(i, j, B)
        vectors = np.linalg.eigh(dense(system.hamiltonian(B)))[1]
        d = [vectors[:, j].conj() @ dense(h) @ vectors[:, i] for h in system.H1]
        assert 100 * np.linalg.norm(d) == pytest.approx(strength, rel=0.02), number
        assert 100 * np.linalg.norm(x.gradient) < 4, number                          # kHz/G
        if number in (2, 3):
            assert 5 * np.abs(np.linalg.eigvalsh(x.curvature)).max() == pytest.approx(curvature,
                                                                                      rel=0.01)


@pytest.mark.slow
def test_er_table_iv_in_the_real_ion():
    """The nuclear moment of 167Er is negative: g_n = -0.1618, the default of the package, with the
    printed A and Q (their relative sign as printed; both reversed leave all intervals the same).
    Then the frequencies at the printed fields are others, and the clock points of rows 4 to 9 lie
    0.3 to 61 mT from the printed fields."""
    assert isotope("167Er").g_n == pytest.approx(-0.1618, abs=0.002)
    at = [1e3 * np.diff(plain(er(row(x)[0], -0.1618))(row(x)[4])[[row(x)[1], row(x)[2]]])[0]
          for x in TABLE_IV]
    assert at == pytest.approx([903.78, 375.52, 252.53, 323.62, 107.72, 321.93, 184.56, 465.25,
                                417.89], abs=0.01)
    points = clock_points(er(2, -0.1618), 1.0, pairs=[(10, 11), (11, 12), (4, 5), (5, 6)])
    away = [nearest(points, *row(x)[1:3], row(x)[4])[1] for x in TABLE_IV[3:]]
    assert 1e3 * np.array(away) == pytest.approx([2.6, 60.8, 7.2, 0.45, 0.28, 0.86], abs=0.06)


@pytest.mark.slow
def test_er_table_iv_points():
    """Rows 4 to 9: stationary points with g_n = +0.1618 throughout, within 8 mT of the printed ones.
    The paper's curvature is half the largest |eigenvalue| of d2f/dB2 (its Eq. 14 has no factor
    2). Rows 4 and 6 follow to 1 %; rows 5, 7, 8 and 9 do not (3 %, 20 %, 27 %, 3 % off, more
    than the rounding of tensors and field allows): the numbers asserted for them are ours."""
    system = er(2, 0.1618)
    points = clock_points(system, 1.0, pairs=[(10, 11), (11, 12), (4, 5), (5, 6)])
    ours = {5: 1502.6, 7: 2198.6, 8: 1328.9, 9: 1757.0}
    for number, line in enumerate(TABLE_IV[3:], 4):
        _, i, j, curvature, B, strength, MHz = row(line)
        point, away = nearest(points, i, j, B)
        assert away < 8e-3, number
        assert 1e3 * point.frequency == pytest.approx(MHz, abs=0.06), number
        assert 100 * np.linalg.norm(point.strength) == pytest.approx(strength, rel=0.02), number
        half = 5 * point.bend                                                       # Hz/G^2
        if number in ours:
            assert half == pytest.approx(ours[number], rel=1e-3), number
        else:
            assert half == pytest.approx(curvature, rel=0.01), number
        gradient, _ = differences(lambda b: np.diff(plain(system)(b)[[i, j]])[0], point.B, h=2e-6)
        assert np.linalg.norm(gradient) < 1e-4                                      # GHz/T


# ---------------------------------------------------------------- Pr3+:Y3Al5O12, optical

PR = "pr141-y3al5o12-1d2-mcauslan2012"
# 3H4: Table I, p. 3 of arXiv:1201.4610, which quotes Wang (not opened): gamma in kHz/G, D and E in
# MHz; Q = diag(E, -E, D) (p. 2). Z of 3H4 and 1D2: Table III, p. 5, kHz/G^2
PR_GAMMA, PR_D, PR_E = (13.0, 1.6, 30.3), 11.36, 2.776
PR_Z = ((9.54e-4, 2.41e-5, 2.37e-3), (1.15e-5, 5.03e-5, 4.37e-5))


@pytest.mark.slow
def test_pr_yag_optical_points():
    """The paper reports 122 points, 50 to 10000 G, curvature 10 to 1e5 Hz/G^2, the lowest
    10.6 (p. 6, Fig. 3). The printed Z is smaller by 2 pi than the paper's own Eqs. 6 to 8 give, and
    neither value of Z reproduces the printed minimum. The count and the numbers asserted here are
    ours, for the printed Z: turning points down to 2 Hz/G^2 (checked by finite differences)."""
    ground = SpinHamiltonian.from_tensors(2.5, M=np.diag(PR_GAMMA) * 1e-2,
                                          Q=np.diag((PR_E, -PR_E, PR_D)) * 1e-3)
    excited = library.load(PR).spin_hamiltonian()
    ground, excited = (replace(h, quadratic=np.diag(z) * 100)          # 1 kHz/G^2 = 100 GHz/T^2
                       for h, z in zip((ground, excited), PR_Z))
    lines = HyperfineLines.from_tensors(ground, excited)
    points = clock_points(lines, 1.0, starts=100)
    inside = [p for p in points if 5e-3 <= np.linalg.norm(p.B) <= 1.0]
    half = np.array([5 * p.bend for p in inside])                                    # Hz/G^2
    assert len(inside) >= 100
    assert half.min() == pytest.approx(1.99, abs=0.02)
    assert half.max() < 1e5
    low = inside[int(np.argmin(half))]
    lower, upper = plain(ground.system()), plain(excited.system())
    gradient, curvature = differences(lambda b: upper(b)[low.upper] - lower(b)[low.lower], low.B,
                                      h=2e-4)
    assert np.linalg.norm(gradient) < 1e-6                                           # GHz/T
    assert 5 * np.abs(np.linalg.eigvalsh(curvature)).max() == pytest.approx(half.min(), rel=1e-2)


# ---------------------------------------------------------------- 151Eu:Y2SiO5

def eu(level):
    """The records of Ma et al. 2017, turned about C2 to the subsite of their clock field."""
    record = library.load(f"eu151-y2sio5-1-{level}-ma2017")
    return record.spin_hamiltonian().image(record.axis("C2"))


def test_eu_clock_point_is_that_of_find_zefoz():
    system = eu("7f0").system()
    old = find_zefoz(system, 2, 3, 1.5, starts=60)
    target = min(old, key=lambda p: abs(np.linalg.norm(p.B) - 1.261))
    points = clock_points(system, 1.5, pairs=[(2, 3)], starts=100)
    point, away = nearest(points, 2, 3, target.B)
    assert away < 1e-5
    assert np.linalg.norm(point.B) == pytest.approx(1.2618, abs=2e-4)
    assert 1e3 * point.frequency == pytest.approx(12.457, abs=0.001)
    assert point.mirrored and point.ring is None
    assert point.curvature == pytest.approx(target.curvature, rel=1e-4,
                                            abs=1e-6 * point.bend)
    # listed once: nothing else at -B
    assert sum(np.linalg.norm(p.B + point.B) < 1e-5 for p in points) == 0


@pytest.mark.slow
def test_eu_optical_points():
    """7F0 - 5D0 with both records. No published number: regression values; a search with ten
    times as many starts finds the same 28 points."""
    ground, excited = eu("7f0"), eu("5d0")
    points = clock_points(HyperfineLines.from_tensors(ground, excited), 1.5, starts=100)
    lower, upper = plain(ground.system()), plain(excited.system())
    best = points[0]                                                            # flattest
    gradient, curvature = differences(lambda b: upper(b)[best.upper] - lower(b)[best.lower],
                                      best.B)
    assert np.linalg.norm(gradient) < 1e-6
    assert curvature == pytest.approx(best.curvature, abs=1e-3 * best.bend)
    zero = [p for p in points if np.linalg.norm(p.B) < 1e-9]
    assert not zero and len(points.notes) == 7      # all levels are doubly degenerate at B = 0
    assert (len(points), best.lower, best.upper) == (28, 2, 2)
    assert best.bend == pytest.approx(6.251e-3, rel=1e-3)                        # GHz/T^2
    assert 1e3 * best.frequency == pytest.approx(101.027, abs=0.001)             # MHz
    assert 1e3 * np.abs(best.B) == pytest.approx([288.6, 756.1, 1019.0], abs=0.1)


# ---------------------------------------------------------------- 141Pr:La2(WO4)3, 167Er:CaWO4

def test_pr_lawo_printed_point():
    """(57.5, 4.0, -36.1) mT of p. 11 of Lovric et al. 2011, from the record."""
    system = library.load("pr141-la2wo43-3h4-lovric2011").spin_hamiltonian().system()
    points = clock_points(system, 0.1, pairs=[(3, 4)], starts=60)
    printed = np.array([57.5, 4.0, -36.1]) * 1e-3
    point, _ = nearest(points, 3, 4, printed)
    B = point.B if point.B @ printed > 0 else -point.B                            # listed once
    assert 1e3 * B == pytest.approx(1e3 * printed, abs=0.06)
    assert 1e3 * point.frequency == pytest.approx(12.602, abs=0.001)
    assert abs(point.curvature[2, 2]) == pytest.approx(8.2, abs=0.05)             # p. 12
    assert point.mirrored


def cawo4():
    return library.load("er167-cawo4-z1-marsh2026").spin_hamiltonian(-0.1618).system()


# arXiv:2601.16362, Table II, p. 5: states (from 0), axis of B, T, MHz, |S2| (MHz/T^2)
CAWO4 = [(5, 6, 0, 1.569, 449.6, 2.04), (13, 14, 0, 1.587, 441.8, 1.93),
         (14, 15, 0, 1.980, 445.6, 1.24), (6, 7, 0, 1.997, 455.4, 1.26),
         (12, 14, 2, 4.208, 77.40, 1240)]


def test_cawo4_table_ii():
    """Five of five. In the plane across c the crystal is axial: the four points there are rings."""
    points = clock_points(cawo4(), 5.0, pairs=[r[:2] for r in CAWO4], starts=100)
    for lower, upper, axis, tesla, mhz, S2 in CAWO4:
        found = []
        for p in points:
            if (p.lower, p.upper) != (lower, upper):
                continue
            size = np.hypot(*p.B[:2]) if axis == 0 else abs(p.B[2])
            rest = abs(p.B[2]) if axis == 0 else np.hypot(*p.B[:2])
            if abs(size - tesla) < 0.0013 and rest < 1e-6:
                found.append(p)
        assert len(found) == 1, (lower, upper, found)                   # once, not one per start
        point = found[0]
        assert 1e3 * point.frequency == pytest.approx(mhz, abs=0.06)
        assert 500 * point.bend == pytest.approx(S2, abs=0.005 if S2 < 100 else 5)
        if axis == 0:                                                   # the ring turns about c
            assert point.ring is not None
            assert abs(point.ring[2]) < 1e-4 and abs(point.ring[:2] @ point.B[:2]) < 1e-3
        else:
            assert point.ring is None
    z = clock_points(cawo4(), 5.0, pairs=[(12, 14)], directions=[[0, 0, 1]], starts=20)
    assert any(abs(abs(p.B[2]) - 4.208) < 0.0013 for p in z)
    assert all(np.abs(p.B[:2]).max() == 0 for p in z)


# ---------------------------------------------------------------- 171Yb at zero field

#: A magnetic dipole that keeps time reversal between two doublets: the Pauli matrices
PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])


def optical(ground, excited):
    return HyperfineLines.from_tensors(ground, excited, md=PAULI)


def test_yb_yvo4_zero_field():
    """Axial: ground A_par = -4.82, A_perp = 0.675 GHz. The |F_z = 0> pair (states 2, 3) has
    f = sqrt(A_perp^2 + (a_par + b)^2 Bz^2) with a = g muB, b = g_n muN, and across the axis the
    second-order shifts through the |F_z = +-1> doublet. The doublet splits at first order.
    g_n = 0.987 as printed by J. M. Kindem et al., arXiv:1805.01068, p. 5."""
    ground, excited = (library.load(f"yb171-yvo4-{name}").spin_hamiltonian(g_n=0.987)
                       for name in ("z1-ruskuc2021", "y1-kindem2018"))
    points = clock_points(ground, 0.05, starts=0)
    assert [(p.lower, p.upper) for p in points] == [(2, 3)]
    point = points[0]
    assert np.all(point.B == 0) and point.frequency == pytest.approx(0.675)
    par, perp, A_par, A_perp = -6.08 * MU_B / GHZ, 0.85 * MU_B / GHZ, -4.82, 0.675
    b = 0.987 * MU_N / GHZ
    across = (perp - b)**2 / (A_perp - A_par) - (perp + b)**2 / (-A_perp - A_par)
    assert np.diag(point.curvature) == pytest.approx([across, across, (par + b)**2 / A_perp],
                                                     rel=1e-9)
    assert any("states 0, 1" in n and "first order" in n for n in points.notes)
    lines = clock_points(optical(ground, excited), 0.05, starts=0)
    assert sorted((p.lower, p.upper) for p in lines) == [(2, 0), (2, 1), (3, 0), (3, 1)]
    assert any("lower states 0, 1" in n for n in lines.notes)
    assert any("upper states 2, 3" in n for n in lines.notes)


def test_yb_y2sio5_zero_field():
    """Low symmetry: all four levels are apart at zero field, so every transition is a clock
    transition there (time reversal)."""
    ground, excited = (library.load(f"yb171-y2sio5-1-{name}-tiranov2018").spin_hamiltonian()
                       for name in ("z1", "y1"))
    points = clock_points(ground, 0.05, starts=0)
    assert len(points) == 6 and len(points.notes) == 1        # no level splits; the last sentence
    levels = plain(ground.system())
    for p in points:
        assert np.abs(p.B).max() < 1e-12
        _, curvature = differences(lambda b: levels(b)[p.upper] - levels(b)[p.lower], p.B, h=1e-6)
        assert curvature == pytest.approx(p.curvature, abs=1e-4 * p.bend)
    lines = clock_points(optical(ground, excited), 0.05, starts=0)
    assert len(lines) == 16 and all(np.abs(p.B).max() < 1e-12 for p in lines)


# ---------------------------------------------------------------- the width, random fields

def test_width_against_random_fields():
    """1e5 fields from an anisotropic Gaussian, each diagonalised exactly, at a clock point (second
    order alone) and 0.2 mT from it (both terms)."""
    system = library.load("pr141-la2wo43-3h4-lovric2011").spin_hamiltonian().system()
    points = clock_points(system, 0.1, pairs=[(3, 4)], starts=30)
    point, _ = nearest(points, 3, 4, np.array([57.5, 4.0, -36.1]) * 1e-3)
    B = point.B + np.array([1.5e-4, -1e-4, 1e-4])
    line = system.transition(3, 4, B)
    away = replace(point, B=B, gradient=line.gradient, curvature=line.curvature)
    S = 1e-8 * np.array([[1.0, 0.3, 0.0], [0.3, 0.5, -0.2], [0.0, -0.2, 2.0]])     # T^2: 0.1 mT
    H0, H1 = dense(system.H0), np.array([dense(h) for h in system.H1])
    d = np.random.default_rng(1).multivariate_normal(np.zeros(3), S, size=100_000)
    for p in (point, away):
        e = np.linalg.eigvalsh(H0 + np.tensordot(p.B + d, H1, 1))
        f = e[:, 4] - e[:, 3]
        at = np.diff(np.linalg.eigvalsh(H0 + np.tensordot(p.B, H1, 1))[[3, 4]])[0]
        assert p.width(S) == pytest.approx(f.std(), rel=0.02)
        assert p.shift(S) == pytest.approx(f.mean() - at, abs=4 * f.std() / np.sqrt(len(f)))
    linear = np.sqrt(away.gradient @ S @ away.gradient)
    assert 0.3 * away.width(S) < linear < 0.95 * away.width(S)          # both terms count
    assert point.width(1e-4) == pytest.approx(point.width(1e-8 * np.eye(3)))


# ---------------------------------------------------------------- an independent route

def test_optical_line_of_a_crystal_field_against_differences():
    """Yb3+ in a field without symmetry: points between the two groups of hyperfine levels, and
    their derivatives from the frequencies of HyperfineLines itself."""
    rng = np.random.default_rng(1)
    params = {f"B{k}{q}{i}": 200.0 * rng.normal() for k in (2, 4, 6) for q in range(k + 1)
              for i in ("", "i") if q or not i}
    scheme = Hamiltonian(Ion("Yb3+"), "C1").solve({**free_ion("Yb3+"), **params})
    A = expand_intensity({n: 1e-11 * rng.normal() for n in intensity_basis("C1")}, "C1")
    lines = HyperfineLines(scheme, "171Yb", 0, 4, A=A)
    points = clock_points(lines, 0.05, starts=4)
    assert len(points) >= 16 and all(p.lower < 4 and p.upper < 4 for p in points)
    for p in [points[0], points[len(points) // 2]]:
        def frequency(b, p=p):
            return lines.at(b).frequency[p.upper, p.lower]
        assert frequency(p.B) == pytest.approx(p.frequency, abs=1e-9)
        gradient, curvature = differences(frequency, p.B)
        assert np.linalg.norm(gradient) < 1e-4
        assert curvature == pytest.approx(p.curvature, abs=1e-3 * p.bend)
        assert p.strength == pytest.approx(lines.at(p.B).strength()[p.upper, p.lower])


def test_perturbations_from_the_response_matrices():
    """A static electric field: the matrix of response.electric_operator, put into the basis of the
    hyperfine system, against the diagonalisation of the perturbed ion."""
    rng = np.random.default_rng(2)
    ham = Hamiltonian(Ion("Yb3+", basis="multiplet"), "C1")
    params = {f"B{k}{q}{i}": 150.0 * rng.normal() for k in (2, 4, 6) for q in range(k + 1)
              for i in ("", "i") if q or not i}
    scheme = ham.solve(params)
    A = expand_intensity({n: 1e-11 * rng.normal() for n in intensity_basis("C1")}, "C1")
    V = electric_operator(ham.ion, A, E=(0.0, 0.0, 1e7))                       # cm^-1
    system = hyperfine_levels(scheme, "171Yb", [0], method="full").system
    c = scheme.vectors
    change = np.kron(c.conj().T @ V @ c, np.eye(2)) / GHZ
    points = clock_points(system, 0.02, pairs=[(0, 3)], starts=0,
                          perturbations={"E_z per 1e7 V/m": change,
                                         "B_z": dense(system.H1[2])})
    point = points[0]
    assert np.abs(point.B).max() < 1e-12
    assert point.derivatives["B_z"] == pytest.approx(0.0, abs=1e-6)

    def exact(x):
        e = hyperfine_levels(perturbed(ham, params, x * V), "171Yb", [0], method="full").energies
        return e[3] - e[0]

    value = point.derivatives["E_z per 1e7 V/m"]
    assert abs(value) > 1e-7                                                # GHz per unit
    assert value == pytest.approx((exact(1.0) - exact(-1.0)) / 2, rel=1e-4)
    # optical: a pair of matrices, upper minus lower
    ground, excited = (library.load(f"yb171-y2sio5-1-{n}-tiranov2018").spin_hamiltonian()
                       for n in ("z1", "y1"))
    one = np.eye(4)
    lines = clock_points(optical(ground, excited), 0.01, starts=0,
                         perturbations={"shift": (one, 3 * one)})
    assert all(p.derivatives["shift"] == pytest.approx(2.0) for p in lines)


# ---------------------------------------------------------------- the spread

def test_spread_of_a_scaled_tensor():
    """H = B.M.I + I.Q.I with M s: the point moves to B/s at the same frequency."""
    ground = eu("7f0")
    points = clock_points(ground, 1.5, pairs=[(2, 3)], starts=60)
    point, _ = nearest(points, 2, 3, 1.261 * np.array([-0.5914, 0.5239, 0.6130]))
    s = np.array([1.0, 1.01, 0.98])
    out = spread(point, [replace(ground, g_n=x * ground.g_n) for x in s])
    assert out.lost == 0
    assert out.B == pytest.approx(point.B / s[:, None], abs=1e-6)
    assert out.frequency == pytest.approx(point.frequency, abs=1e-9)
    assert np.linalg.norm(out.gradients[0]) < 1e-6 < np.linalg.norm(out.gradients[1])
    assert out.residual == pytest.approx(
        np.sqrt(np.mean(np.sum(out.gradients**2, axis=1))))
    assert "lost in 0 %" in repr(out)
    with pytest.raises(ValueError, match="another basis"):
        spread(point, [replace(ground, g_n=-ground.g_n)])
    # out of reach: a radius smaller than the move
    assert spread(point, [replace(ground, g_n=0.9 * ground.g_n)], radius=0.01).lost == 1


def test_spread_from_the_errors_of_a_record(caplog):
    record = library.load("pr141-la2wo43-3h4-lovric2011")
    nominal = record.spin_hamiltonian()
    samples = draw_tensors(record, 20, seed=3)
    assert "independently" in caplog.text
    again = draw_tensors(record, 20, seed=3)
    assert all(np.array_equal(a.Q, b.Q) for a, b in zip(samples, again))
    # the samples scatter about the record by the printed error of gamma_x
    gammas = np.array([np.linalg.eigvalsh(h.g_n) for h in samples])
    assert np.all(gammas.std(axis=0) > 0)
    assert gammas.mean(axis=0) == pytest.approx(np.linalg.eigvalsh(nominal.g_n), rel=0.05)
    points = clock_points(nominal, 0.1, pairs=[(3, 4)], starts=30)
    point, _ = nearest(points, 3, 4, np.array([57.5, 4.0, -36.1]) * 1e-3)
    out = spread(point, samples)
    assert out.lost == 0
    assert 0 < 1e3 * np.nanstd(out.frequency) < 0.1                               # MHz
    with pytest.raises(ValueError, match="prints no errors"):
        draw_tensors(library.load("yb171-y2sio5-1-z1-tiranov2018"), 3)


def test_samples_of_the_chosen_subsite_and_signs():
    """The tensors in use are the other subsite with another sign choice: the samples follow."""
    record = library.load("eu151-y2sio5-1-7f0-ma2017")
    other = record.spin_hamiltonian().image(record.axis("C2"))
    for chosen in (other, *other.equivalents()[1:]):
        samples = draw_tensors(record, 5, seed=1, like=chosen)
        for h, plain in zip(samples, draw_tensors(record, 5, seed=1)):
            assert np.linalg.norm(h.g_n - chosen.g_n) < 0.2 * np.linalg.norm(chosen.g_n)
            assert np.linalg.norm(h.Q - chosen.Q) < 0.2 * np.linalg.norm(chosen.Q)
            assert h.signs_known == chosen.signs_known
            B = np.array([0.3, -0.2, 0.5])                   # the same draw, only named otherwise
            assert h.system().levels(B) == pytest.approx(
                plain.image(record.axis("C2")).system().levels(B), abs=1e-12)
    chosen = other.equivalents()[3]
    points = clock_points(chosen, 1.5, pairs=[(2, 3)], starts=30)
    point, _ = nearest(points, 2, 3, 1.261 * np.array([-0.5914, 0.5239, 0.6130]))
    assert spread(point, draw_tensors(record, 5, seed=1, like=chosen)).lost == 0
    with pytest.raises(ValueError, match="not one of the tensors"):
        draw_tensors(record, 5, like=eu("5d0"))


def test_samples_of_the_other_subsite_of_a_doublet():
    record = library.load("er167-y2sio5-1-z1-chen2018")
    h = record.spin_hamiltonian()
    other = h.image(record.axis("C2"))
    for chosen in (h, other):
        for a, b in zip(draw_tensors(record, 3, like=chosen), draw_tensors(record, 3)):
            assert np.linalg.norm(a.g - chosen.g) < 0.1 * np.linalg.norm(chosen.g)
            assert sorted(np.abs(a.A).ravel()) == pytest.approx(sorted(np.abs(b.A).ravel()))
    with pytest.raises(ValueError, match="not one of the tensors"):
        draw_tensors(record, 3, like=h.image([1.0, 2.0, 3.0]))


def test_width_at_any_field():
    """Transition.width: that of ClockPoint at a point, and random fields away from it."""
    system = library.load("pr141-la2wo43-3h4-lovric2011").spin_hamiltonian().system()
    noise = 1e-5
    point = clock_points(system, 0.1, pairs=[(3, 4)], starts=30)[0]
    assert system.transition(3, 4, point.B).width(noise) == pytest.approx(
        point.width(noise), rel=1e-6)
    B = point.B + np.array([0.0, 5e-4, 0.0])
    fields = B + noise * np.random.default_rng(1).standard_normal((4000, 3))
    f = [np.diff(system.levels(b)[[3, 4]])[0] for b in fields]
    t = system.transition(3, 4, B)
    assert t.width(noise) == pytest.approx(np.std(f), rel=0.05)
    assert t.width(noise**2 * np.eye(3)) == pytest.approx(t.width(noise))
    with pytest.raises(ValueError, match="noise"):
        t.width(-1.0)


def test_points_with_the_moment_of_the_bare_nucleus_are_doubted(caplog):
    """167Er3+:CaWO4 across c: (4, 5) at 113 mT is there with the bare nuclear moment and is gone
    with -6.5, which Bernal's crystal field gives in second order."""
    h = library.load("er167-cawo4-z1-marsh2026").spin_hamiltonian()
    search = dict(b_max=0.3, pairs=[(4, 5)], directions=[[1, 0, 0]], starts=20)
    points = clock_points(h, **search)
    assert any(abs(p.B[0]) == pytest.approx(0.1132, abs=5e-4) for p in points)
    assert "bare nucleus" in caplog.text and any("bare nucleus" in note for note in points.notes)
    caplog.clear()
    real = clock_points(replace(h, g_n=np.diag([-6.5, -6.5, -1.0])), **search)
    assert not [p for p in real if np.linalg.norm(p.B) > 0.012]          # one is left at 8.4 mT
    assert "bare nucleus" not in caplog.text
    clock_points(h, 0.3, starts=0)                                         # zero field alone
    assert "bare nucleus" not in caplog.text


# ---------------------------------------------------------------- degeneracy, order, refusals

def test_degenerate_level_that_does_not_split():
    """Every level twice (two identical copies): the same points as for one copy."""
    system = library.load("pr141-la2wo43-3h4-lovric2011").spin_hamiltonian().system()
    two = SpinSystem(np.kron(dense(system.H0), np.eye(2)),
                     [np.kron(dense(h), np.eye(2)) for h in system.H1])
    one = clock_points(system, 0.1, pairs=[(3, 4)], starts=30)
    both = clock_points(two, 0.1, pairs=[(6, 8), (7, 9), (6, 7)], starts=30)
    assert not [p for p in both if (p.lower, p.upper) == (6, 7)]      # one level: no transition
    for p in one:
        twin, away = nearest(both, 6, 8, p.B)
        assert away < 1e-6 and twin.frequency == pytest.approx(p.frequency, abs=1e-9)
        assert twin.curvature == pytest.approx(p.curvature, abs=1e-6 * p.bend)


def test_order_table_and_refusals():
    system = library.load("pr141-la2wo43-3h4-lovric2011").spin_hamiltonian().system()
    points = clock_points(system, 0.1, pairs=[(3, 4), (4, 5), (4, 3)], starts=20, noise=1e-5)
    widths = [p.width() for p in points]
    assert widths == sorted(widths) and len(points) > 1
    text = points.table(limit=2)
    assert "width kHz" in text and "more" in text
    assert "width" not in clock_points(system, 0.1, pairs=[(3, 4)], starts=0).table()
    for wrong, word in (({"b_max": 0}, "b_max"), ({"b_max": np.inf}, "b_max"),
                        ({"pairs": [(0, 6)]}, "below"), ({"pairs": [(2, 2)]}, "different"),
                        ({"starts": 1.5}, "starts"), ({"noise": -1.0}, "noise"),
                        ({"noise": np.eye(2)}, "noise"), ({"directions": [[0, 0, 0]]}, "direction"),
                        ({"perturbations": {"x": np.eye(3)}}, "6 x 6")):
        with pytest.raises(ValueError, match=word):
            clock_points(system, **{"b_max": 0.1, "starts": 0, **wrong})
    levels = hyperfine_levels(Hamiltonian(Ion("Yb3+", basis="multiplet"), "D2d").solve(
        {"B20": 300.0}), "171Yb")
    with pytest.raises(ValueError, match="SpinSystem"):
        clock_points(levels, 0.1)
    with pytest.raises(ValueError, match="pair of matrices"):
        clock_points(optical(*(library.load(f"yb171-y2sio5-1-{n}-tiranov2018").spin_hamiltonian()
                               for n in ("z1", "y1"))), 0.1, starts=0,
                     perturbations={"x": np.eye(4)})
    with pytest.raises(ValueError, match="give noise"):
        replace(points[0], noise=None).width()
    with pytest.raises(ValueError, match="samples"):
        spread(points[0], [])
    with pytest.raises(ValueError, match="number of samples"):
        draw_tensors(library.load("pr141-la2wo43-3h4-lovric2011"), 0)


@pytest.mark.slow
def test_er_shallow_valleys_are_no_rings():
    """167Er:Y2SiO5 of site 1 has one g value near zero: along that axis the curvature is some 1e9
    times smaller than across it. The system has no axis of symmetry, so no point is on a ring, and
    every listed point is stationary by finite differences."""
    system = er(1, 0.1618)
    points = clock_points(system, 2.0, pairs=[(6, 7), (2, 9), (8, 13)], starts=200)
    assert len(points) >= 7 and all(p.ring is None for p in points)
    assert min(np.abs(np.linalg.eigvalsh(p.curvature)).min() / p.bend for p in points) < 1e-6
    for p in points:
        def frequency(b, p=p):
            return np.diff(plain(system)(b)[[p.lower, p.upper]])[0]
        gradient = [(frequency(p.B + d) - frequency(p.B - d)) / 2e-8 for d in 1e-8 * np.eye(3)]
        assert np.linalg.norm(gradient) < 1e-4, (p.lower, p.upper, p.B)              # GHz/T


def test_constant_frequency_is_one_marked_point_per_pair():
    """A quadrupole without a Zeeman term: the field does not enter, so every field is a clock
    point. The list has one for each pair of levels, marked as part of a line of points."""
    system = SpinSystem.from_tensors(I=2.5, Q=np.diag([-0.001, -0.002, 0.003]), g_n=0.0)
    points = clock_points(system, 1.0, starts=20)
    assert len(points) == 12                        # 3 doublets, 4 state pairs between two
    assert all(p.ring is not None and p.bend == 0 and p.hits == 21 for p in points)
    assert all(p.shape == "line" for p in points)
    assert len(points.notes) == 1


# ---------------------------------------------------------------- what the review found

def random_c1():
    """S = 1/2, I = 7/2 with tensors drawn at random, no symmetry."""
    rng = np.random.default_rng(5)
    g, A, Q = (rng.normal(size=(3, 3)) * x for x in (4, 0.4, 0.02))
    return SpinSystem.from_tensors(g=g, A=A, I=3.5, Q=Q + Q.T, g_n=-0.16)


SHARP = {"random": (random_c1, (0, 1), (19.376, 38.573, -2.940), 1.885, 1.03e6),
         "chen": (lambda: library.load("er167-y2sio5-2-z1-chen2018").spin_hamiltonian().system(),
                  (10, 11), (14.475, -17.651, -30.740), 749.557, 1.72e6)}


@pytest.mark.parametrize("name", SHARP)
@pytest.mark.parametrize("seed", [0, *(pytest.param(i, marks=pytest.mark.slow)
                                       for i in range(1, 5))])
def test_sharp_points_at_anticrossings(name, seed):
    """Points (mT, MHz, GHz/T^2) that an independent search with 4000 starts per pair found and
    random starts alone miss, 2000 of them too: they lie in anticrossings some 0.1 mT wide."""
    build, pair, mT, MHz, bend = SHARP[name]
    point, away = nearest(clock_points(build(), 0.1, pairs=[pair], seed=seed), *pair,
                          1e-3 * np.array(mT))
    assert away < 2e-6
    assert 1e3 * point.frequency == pytest.approx(MHz, abs=1e-3)
    assert point.bend == pytest.approx(bend, rel=0.01)
    gradient, _ = differences(lambda b: np.diff(plain(build())(b)[list(pair)])[0], point.B, h=1e-9)
    assert np.linalg.norm(gradient) < 2e-3                          # GHz/T; rounding / h


@pytest.mark.parametrize("A", [2.0, -2.0])
def test_isotropic_doublet_at_zero_field(A):
    """H = a B.S - b B.I + A I.S, I = 1/2: the pair F = 0 and F = 1, m = 0 has the frequency
    sqrt(A^2 + (a + b)^2 B^2) in every direction, although F = 1 splits at first order."""
    system = SpinSystem.from_tensors(g=3.4 * np.eye(3), A=A * np.eye(3), I=0.5, g_n=0.98)
    curvature = ((3.4 * MU_B + 0.98 * MU_N) / GHZ)**2 / abs(A)
    for b_max in (1e-3, 0.1):
        points = clock_points(system, b_max, noise=1e-5)
        assert [(p.lower, p.upper) for p in points] == [(0, 2) if A > 0 else (1, 3)]
        point = points[0]
        assert np.all(point.B == 0) and point.frequency == pytest.approx(2.0)
        assert point.curvature == pytest.approx(curvature * np.eye(3), rel=1e-9, abs=1e-6)
        assert any(f"except {point.lower} -> {point.upper}" in n for n in points.notes)
        B = 1e-5 * np.random.default_rng(0).normal(size=(20_000, 3))
        e = np.linalg.eigvalsh(system.H0 + np.tensordot(B, np.array(system.H1), 1))
        f = e[:, point.upper] - e[:, point.lower]
        assert point.width() == pytest.approx(f.std(), rel=0.02)
        assert point.shift() == pytest.approx(f.mean() - 2.0, rel=0.02)


def test_isotropic_doublet_with_i_7_2():
    """Breit and Rabi: E = -A/4 - b M B +- sqrt((a + b)^2 B^2 + 2 (a + b) A M B + 16 A^2)/2. The
    turning points of these pairs below 1 mT are zero field for one and spheres for three, each
    listed once with its |B|."""
    A, pairs = -0.7, [(0, 9), (1, 9), (2, 10), (3, 11), (4, 11), (4, 12)]
    a, b = 3.4 * MU_B / GHZ, 0.98 * MU_N / GHZ
    system = SpinSystem.from_tensors(g=3.4 * np.eye(3), A=A * np.eye(3), I=3.5, g_n=0.98)
    points = clock_points(system, 1e-3, pairs=pairs)
    B = np.linspace(1e-6, 1e-3, 40_001)[:, None]
    M = np.arange(-3, 4)
    root = np.sqrt(((a + b) * B)**2 + 2 * (a + b) * A * M * B + 16 * A**2) / 2
    ends = np.array([-4, 4])
    stretched = -A / 4 - b * ends * B + (a + b) * B * np.sign(ends) / 2 + 2 * A
    levels = np.sort(np.concatenate([-A / 4 - b * M * B + root, -A / 4 - b * M * B - root,
                                     stretched], axis=1), axis=1)
    expected = []
    for i, j in pairs:
        slope = np.diff(levels[:, j] - levels[:, i])
        for n in np.flatnonzero(np.sign(slope[1:]) != np.sign(slope[:-1])):
            expected.append((i, j, B[n + 1, 0]))
    found = sorted((p.lower, p.upper, np.linalg.norm(p.B)) for p in points if np.any(p.B))
    assert len(found) == len(expected) == 3
    assert np.array(found) == pytest.approx(np.array(expected), abs=1e-7)
    for seed in range(6):                                  # whatever the rounding of the slope
        again = clock_points(system, 1e-3, pairs=pairs, seed=seed)
        assert [p.shape for p in again if np.any(p.B)] == 3 * ["sphere"]
    zero = [p for p in points if not np.any(p.B)]
    assert [(p.lower, p.upper) for p in zero] == [(4, 12)]
    assert zero[0].curvature == pytest.approx((a + b)**2 / (4 * abs(A)) * np.eye(3), rel=1e-9,
                                              abs=1e-6)
    assert "sphere, |B| = 0.1265" in points.table() or "sphere, |B| = 0.1266" in points.table()


def test_zero_field_point_without_one_curvature():
    """I = 1/2, A isotropic, a = g muB anisotropic and b = g_n muN of the same size: the middle state
    of F = 1 lies along u ~ (a - b) n, and f'' = (sum (a^2 - b^2) n^2)^2/(A sum (a - b)^2 n^2)
    depends on the direction n other than by n.C.n."""
    g, g_n, A = np.array([1.0, 2.0, 3.0]), 500.0, 1.5
    system = SpinSystem.from_tensors(g=np.diag(g), A=A * np.eye(3), I=0.5, g_n=g_n)
    points = clock_points(system, 0.01, starts=0, noise=1e-5)
    assert [(p.lower, p.upper) for p in points] == [(0, 2)]
    a, b = g * MU_B / GHZ, g_n * MU_N / GHZ
    note, = [n for n in points.notes if "depends on the direction" in n]
    low, high = (float(x) for x in re.findall(r"([\d.]+) to ([\d.]+) GHz/T", note)[0])
    n = np.random.default_rng(1).normal(size=(20_000, 3))
    size = np.sum((a**2 - b**2) * n**2, axis=1)**2 / np.sum((a - b)**2 * n**2, axis=1) / A
    size /= np.sum(n**2, axis=1)
    assert size.min() * 0.999 < low < 1.5 * size.min() and 0.9 * size.max() < high <= size.max()
    assert np.isnan(points[0].bend) and "nan" in points.table()
    f = np.diff(np.linalg.eigvalsh(system.H0 + np.tensordot(1e-5 * n, np.array(system.H1), 1))[
        :, [0, 2]])
    assert points[0].width() == pytest.approx(f.std(), rel=0.05)


def test_no_point_from_rounding():
    """States 0 and 1 of this record come within 611 Hz of each other. There rounding decides the
    derivatives: every listed point has to be one for another diagonalisation too."""
    system = library.load("er167-y2sio5-1-z1-chen2018").spin_hamiltonian().system()
    points = clock_points(system, 0.1, pairs=[(0, 1)])
    for p in points:
        assert np.linalg.norm(system.transition(0, 1, p.B).gradient) < 1e-6


def test_one_flat_stretch_is_one_point():
    """Two states of 151Eu alike but for 1 % in g_n: along whole lines the slope stays below the
    tolerance. The slope exceeds it between any two of the points listed."""
    ground = eu("7f0")
    lines = HyperfineLines.from_tensors(ground, replace(ground, g_n=1.01 * ground.g_n))
    points = clock_points(lines, 1.5, pairs=[(2, 2)], starts=100)
    assert 1 <= len(points) <= 4
    lower, upper = plain(lines.lower_system), plain(lines.upper_system)
    for i, p in enumerate(points):
        for q in points[:i]:
            end = min(q.B, -q.B, key=lambda B: np.linalg.norm(B - p.B))
            slope = [np.linalg.norm(differences(lambda b: upper(b)[2] - lower(b)[2],
                                                p.B + t * (end - p.B))[0])
                     for t in np.linspace(0.05, 0.95, 19)]
            assert max(slope) > 1e-6


@pytest.mark.parametrize("b_max", [0.1, 1.0, 10.0])
def test_no_ring_without_symmetry(b_max):
    """167Er:Y2SiO5, site 1: along the axis with g ~ 0 the frequencies at zero field change by some
    kHz in 1 T. That is no line of points."""
    assert all(p.ring is None for p in clock_points(er(1, 0.1618), b_max, starts=0))


@pytest.mark.slow
def test_width_beyond_second_order():
    """Er site 2: 0.1 mT of noise is more than the width of some anticrossings. For every point the
    width given agrees with 20000 diagonalised fields; where the second order alone does not, the
    point and the table say so. (Under 10 uT the second order holds for all.)"""
    system = er(2, -0.1618)
    H0, H1 = dense(system.H0), np.array([dense(h) for h in system.H1])
    d = 1e-4 * np.random.default_rng(1).normal(size=(20_000, 3))
    points = clock_points(system, 1.0, pairs=[(4, 5), (5, 6)], noise=1e-4)
    marked = 0
    for p in points:
        e = np.linalg.eigvalsh(H0 + np.tensordot(p.B + d, H1, 1))
        width = (e[:, p.upper] - e[:, p.lower]).std()
        assert p.width() == pytest.approx(width, rel=0.12), p
        off = abs(p.width(1e-4) / width - 1)                              # the formula
        assert p.exact is not None or off < 0.15
        marked += p.exact is not None
    assert 0 < marked < len(points) and points.table().count("exact width") == marked


@pytest.mark.slow
def test_spread_stays_on_the_point():
    """The samples end where the point goes when the tensors change little by little from the
    nominal to the drawn values, by a separate loop of plain Newton steps."""
    record = library.load("er167-y2sio5-2-z1-chen2018")
    nominal, samples = record.spin_hamiltonian(), draw_tensors(record, 25, seed=1)
    points = clock_points(nominal, 1.0, pairs=[(10, 11), (5, 6)], starts=60)
    compared = 0
    for point in points[:4]:
        out = spread(point, samples, radius=1.0)
        assert ("too few" in repr(out)) == (out.lost > 0.5) == ("field rms" not in repr(out))
        for sample, end in zip(samples, out.B):
            B = point.B
            for t in np.linspace(0, 1, 201)[1:]:
                system = replace(nominal, **{x: (1 - t) * getattr(nominal, x)
                                             + t * getattr(sample, x) for x in "gAQ"}).system()
                for _ in range(20):
                    x = system.transition(point.lower, point.upper, B)
                    step = np.linalg.solve(x.curvature, x.gradient)
                    if np.linalg.norm(step) < 1e-9:
                        break
                    B = B - step * min(1, 0.005 / np.linalg.norm(step))
                else:
                    break
            else:
                if not np.isnan(end[0]):
                    compared += 1
                    assert np.linalg.norm(B - end) < 1e-6
    assert compared >= 20


def test_oblique_directions_search_the_same_box():
    system = library.load("pr141-la2wo43-3h4-lovric2011").spin_hamiltonian().system()
    straight = clock_points(system, 0.1, pairs=[(3, 4)], starts=60)
    oblique = clock_points(system, 0.1, pairs=[(3, 4)], starts=60,
                           directions=[[1, 0, 0], [1, 0.005, 0], [0, 0.005, 1]])
    assert len(straight) == len(oblique) >= 3
    for p in straight:
        assert nearest(oblique, 3, 4, p.B)[1] < 1e-6


def test_forbidden_lines_are_marked():
    """Yb3+ in D2d: in one linear polarisation some hyperfine lines have no strength at all."""
    scheme = Hamiltonian(Ion("Yb3+"), "D2d").solve(
        {**free_ion("Yb3+"), "B20": -380, "B40": 1230, "B44": -1110, "B60": -310, "B64": 20})
    points = clock_points(HyperfineLines(scheme, "171Yb", 0, 4, A={"A232i": 1e-11}), 0.1,
                          starts=0, pol="pi")
    none = [p for p in points if p.strength == 0]
    assert 0 < len(none) < len(points)
    assert points.table().count("forbidden") == len(none)


def test_the_sentence_on_missing_points():
    """One half of the starts finds a point that the other does not: then points are missed."""
    text, warn = _completeness(60, 80, 48, 200)
    assert warn and "60 and 80 points" in text and "only 48" in text and "complete" in text
    text, warn = _completeness(5, 5, 5, 200)
    assert not warn and "the same 5 points" in text and "complete" in text
    system = library.load("pr141-la2wo43-3h4-lovric2011").spin_hamiltonian().system()
    for starts in (0, 3, 40):
        assert sum("starts" in n or "complete" in n
                   for n in clock_points(system, 0.1, pairs=[(3, 4)], starts=starts).notes) == 1


# ---------------------------------------------------------------- close crystal-field levels

def er_in_c1(seed=0):
    rng = np.random.default_rng(seed)
    field = {f"B{k}{q}{i}": 60 * rng.normal() for k in (2, 4, 6) for q in range(k + 1)
             for i in ("", "i") if q or not i}
    return Hamiltonian(Ion("Er3+", basis="multiplet"), "C1").solve(field)


def test_points_beyond_second_order_are_marked_or_left_out(caplog):
    """The levels of 167Er in a weak field without symmetry are close: hyperfine_levels refuses some
    of the fields with a clock point and warns at others."""
    scheme = er_in_c1()
    h = spin_hamiltonian(scheme, 0, "167Er", gamma_inf=-60.0)
    pairs = [(i, i + 1) for i in range(0, 15, 3)]
    caplog.clear()
    points = clock_points(h, 2.0, pairs=pairs, starts=30)
    assert "second order" in caplog.text
    bare = h.system()
    bare._near = None
    every = clock_points(bare, 2.0, pairs=pairs, starts=30)
    refused = 0
    for p in every:
        try:
            h.near.refuse(p.B)
        except ValueError:
            refused += 1
    left = [n for n in points.notes if "not listed" in n]
    assert refused > 0 and len(points) == len(every) - refused
    assert len(left) == 1 and left[0].startswith(f"{refused} more points") and "add level" in left[0]
    marked = [p for p in points if p.doubt[1]]
    for p in points:
        error, text = h.near.doubt(p.B, np.ptp(bare.levels(p.B)))
        assert (error, text) == p.doubt and error < np.inf
    assert marked and points.table().count("levels wrong by up to") == len(marked)
    note = [n for n in points.notes if n.startswith(f"{len(marked)} points are marked")]
    assert len(note) == 1 and "level 1 " in note[0] and "to the group" in note[0]
    # the mark is right: the full calculation has another frequency there
    p = max(marked, key=lambda p: p.doubt[0])
    full = hyperfine_levels(scheme, "167Er", 0, p.B, method="full", gamma_inf=-60.0).energies
    away = abs(full[p.upper] - full[p.lower] - p.frequency)
    assert 1e-3 < away < 2 * p.doubt[0]
    # samples of a spread carry the same marks
    out = spread(p, [replace(h, g_n=x * h.g_n) for x in (1.0, 1.001)])
    assert out.lost == 0 and out.notes[0].startswith("2 samples have uncertain levels")
    assert out.notes[0] in repr(out)
    low = clock_points(h, 0.5 * h.near.safe, pairs=[(3, 15), (3, 12)], starts=20)
    assert low and not any(p.doubt[1] for p in low) and len(low.notes) == 1


def test_optical_points_in_a_high_field_are_marked(caplog):
    """The levels outside the model spaces of optical lines count too, with the remedy for lines."""
    scheme = Hamiltonian(Ion("Tm3+"), "C2v").solve(
        {**free_ion("Tm3+"), "B20": -300, "B22": 120, "B40": 900, "B42": 200, "B44": -900,
         "B60": -300, "B62": 100, "B64": 150, "B66": 80})
    ground, upper = (int(scheme.multiplets()[i].indices[j]) for i, j in ((0, 0), (4, 2)))
    lines = HyperfineLines(scheme, "169Tm", ground, upper)
    points = clock_points(lines, 15.0, starts=40)
    high = [p for p in points if p.doubt[1]]
    assert 0 < len(high) < len(points)
    assert all(np.linalg.norm(p.B) > 5 for p in high)
    text = " ".join(points.notes)
    assert "method='full'" in text and "add level" not in text


def test_a_point_between_close_levels_of_a_wide_space_is_kept():
    """169Tm: two states 130 kHz apart in a model space of 26 states over hundreds of cm^-1, where
    rounding is far below the tolerance. The point on x was found but refused as rounding."""
    scheme = Hamiltonian(Ion("Tm3+"), "C2v").solve(
        {**free_ion("Tm3+"), "B20": -300, "B22": 120, "B40": 900, "B42": 200, "B44": -900,
         "B60": -300, "B62": 100, "B64": 150, "B66": 80})
    ground, upper = (int(scheme.multiplets()[i].indices[j]) for i, j in ((0, 0), (4, 2)))
    lines = HyperfineLines(scheme, "169Tm", ground, upper)
    point, away = nearest(clock_points(lines, 0.1, pairs=[(1, 1)]), 1, 1, np.array([14.22e-3, 0, 0]))
    assert away < 1e-5
    x, h = point.B[0], 1e-4
    f = [np.subtract(*(at[1] for at in (one.upper_energies, one.lower_energies)))
         for one in (lines.at((x + d, 0, 0)) for d in (-h, 0, h))]
    assert abs(f[2] - f[0]) / (2 * h) < 1e-5 and f[2] + f[0] < 2 * f[1]       # a maximum


def test_errors_of_every_term_are_drawn(caplog):
    """P and the terms of rank 3 and 4 of a record vary too, and values of no use do not."""
    record = library.load("er167-cawo4-z1-mair2026")
    with caplog.at_level(logging.WARNING, "starkfield"):
        samples = draw_tensors(record, 400)
    unit = {"P": 1e-3, "alpha_11": 1e-3 / np.sqrt(2), "d_par": 1e-3, "d_perp": 1e-3}     # MHz to GHz
    drawn = {"P": [1.5 * s.Q[2, 2] for s in samples], "alpha_11": [s.octupole[0, 1] for s in samples],
             "d_par": [s.hexadecapole[0] for s in samples], "d_perp": [s.hexadecapole[7] for s in samples]}
    for name, key in (("P", "P_par"), ("alpha_11", "alpha_11"), ("d_par", "d_par"), ("d_perp", "d_perp")):
        assert np.std(drawn[name]) == pytest.approx(record.values[key]["error"] * unit[name], rel=0.12)
    assert "g_perp, g_par, alpha_00" in caplog.text and len(caplog.records) == 2


# ---------------------------------------------------------------- the second review

def test_a_constant_in_h0_changes_nothing():
    """A constant added to H0 changes no transition: the same points, whatever the rounding of the
    larger numbers."""
    system = library.load("er167-y2sio5-2-z1-chen2018").spin_hamiltonian().system()
    high = SpinSystem(dense(system.H0) + 1e5 * np.eye(system.dim), system.H1)
    pairs = [(0, 1), (10, 11)]
    here = clock_points(system, 0.1, pairs=pairs, starts=60)
    there = clock_points(high, 0.1, pairs=pairs, starts=60)
    assert len(here) == len(there) > 2
    for p in here:
        twin, away = nearest(there, p.lower, p.upper, p.B)
        assert away < 1e-6 and twin.frequency == pytest.approx(p.frequency, abs=1e-8)


def yb_full():
    """173Yb3+ in C2v with every level of the ion: 84 states up to 3.2e5 GHz."""
    scheme = Hamiltonian(Ion("Yb3+"), "C2v").solve(
        {**free_ion("Yb3+"), "B20": -300, "B22": 120, "B40": 900, "B42": 200, "B44": -900,
         "B60": -300, "B62": 100, "B64": 150, "B66": 80})
    return hyperfine_levels(scheme, "173Yb", 0, method="full").system


def test_a_point_that_rounding_hides_is_told(caplog):
    """The zero-field line 8 -> 9 of 173Yb3+ in the full space is listed by default: the middle of
    the spectrum is out of H0. Below the rounding limit of its slope it is not, and the list says
    so."""
    system = yb_full()
    line, = clock_points(system, 0.1, pairs=[(8, 9)], starts=0)
    assert 1e3 * line.frequency == pytest.approx(296.590, abs=1e-3)
    assert np.linalg.norm(line.B) < 1e-10          # the iteration ends at a slope, not at 0
    points = clock_points(system, 0.1, pairs=[(8, 9)], starts=0, tolerance=5e-7)
    note, = [n for n in points.notes if "rounding" in n]
    assert not len(points) and note in caplog.text
    assert note.startswith("At 1 more place") and "8 -> 9" in note
    assert "tolerance = 5e-06" in note and "second order" in note


@pytest.mark.slow
def test_rounding_hides_no_point_in_silence():
    """Every point of the pair that second order lists (the full space has them all) is listed or
    counted."""
    points = clock_points(yb_full(), 0.1, pairs=[(4, 5)], starts=100)
    note, = [n for n in points.notes if "rounding" in n]
    hidden = int(re.match(r"At (\d+) more place", note).group(1))
    assert len(points) >= 6 and hidden >= 1 and len(points) + hidden >= 9


def test_images_that_are_separate_points_stay_apart():
    """167Er:CaWO4, states 7 and 8: the points at (3.244, +-3.244, 0) mT are images of each other
    with one frequency and soft directions, but no ring joins them."""
    system = library.load("er167-cawo4-z1-mair2026").spin_hamiltonian().system()
    points = clock_points(system, 0.05, pairs=[(7, 8)])
    for B in ((3.244, 3.244, 0), (3.244, -3.244, 0)):
        assert nearest(points, 7, 8, 1e-3 * np.array(B))[1] < 1e-5, B


def test_the_noise_of_the_search_gives_the_checked_width():
    system = library.load("er167-y2sio5-2-z1-chen2018").spin_hamiltonian().system()
    points = clock_points(system, 0.1, pairs=[(5, 6)], noise=1e-4, starts=40)
    assert any(p.exact for p in points)
    for p in points:
        for same in (1e-4, 1e-8 * np.eye(3)):
            assert (p.width(same), p.shift(same)) == (p.width(), p.shift())
    assert points.table(1e-4) == points.table()
    assert "exact width" not in points.table(2e-4)


def test_forbidden_spin_lines_are_marked():
    system = library.load("er167-cawo4-z1-mair2026").spin_hamiltonian().system()
    points = clock_points(system, 1e-3, pairs=[(3, 11), (3, 12), (4, 11), (4, 12)], starts=0)
    none = sorted((p.lower, p.upper) for p in points if not np.any(p.strength))
    assert none == [(3, 11), (4, 12)] and points.table().count("forbidden") == 2


def test_one_point_in_the_singular_and_optical_lines():
    """For optical lines agreeing halves are no proof."""
    text, warn = _completeness(1, 1, 1, 200)
    assert not warn and "the same 1 point away" in text and "optical" not in text
    text, _ = _completeness(5, 5, 5, 200, optical=True)
    assert "optical lines" in text and "no proof" in text and "1000" in text


# ---------------------------------------------------------------- degenerate levels, tied values

def test_drive_of_a_degenerate_level():
    """I = 2, H = Iz^2 (GHz) - mu_N g B.I with g = diag(1, 1, 0): at B = 0 the level m = 0 (state 0)
    lies below m = +-1 (states 1, 2). <+-1|Ix|0> = sqrt(I (I + 1)) / 2 = sqrt(6)/2 each, so a field
    along x drives state 0 into their sum with sqrt(2 * 6/4) = sqrt(3) times mu_N."""
    system = SpinSystem.from_tensors(I=2, Q=np.diag([0, 0, 1.0]), g_n=np.diag([1.0, 1.0, 0.0]))
    want = np.sqrt(3) * MU_N / GHZ
    points = clock_points(system, 0.001, pairs=[(0, 1), (0, 2), (1, 3)], starts=0)
    drive = {(p.lower, p.upper): p.strength for p in points}
    for pair in ((0, 1), (0, 2)):
        assert drive[pair] == pytest.approx([want, want, 0.0], rel=1e-10, abs=1e-12)
    # from the level m = +-1 into m = +-2: <+-2|Ix|+-1> = 1, one upper state for each lower one
    assert drive[1, 3] == pytest.approx([MU_N / GHZ, MU_N / GHZ, 0.0], rel=1e-10, abs=1e-12)


def test_spread_uses_the_tolerance_it_is_given():
    """A tolerance below any rounding leaves no sample followed; the default is that of the search
    that found the point."""
    record = library.load("pr141-la2wo43-3h4-lovric2011")
    point = clock_points(record.spin_hamiltonian(), 0.1, pairs=[(3, 4)], starts=30)[0]
    samples = draw_tensors(record, 5, seed=3)
    assert spread(point, samples).lost == 0
    assert spread(point, samples, tolerance=1e-30).lost == 1
    loose = clock_points(record.spin_hamiltonian(), 0.1, pairs=[(3, 4)], starts=30, tolerance=1e-4)
    assert loose[0].model.tolerance == 1e-4 and spread(loose[0], samples).lost == 0


def test_no_bare_nucleus_note_without_a_nucleus_term_or_from_a_crystal_field(caplog):
    """g_n = 0 is no nucleus, and a cubic crystal field gives one enhanced g_n for all directions."""
    zero = library.load("er167-cawo4-z1-marsh2026").spin_hamiltonian(g_n=0.0)
    points = clock_points(zero, 0.3, pairs=[(4, 5)], directions=[[1, 0, 0]], starts=10)
    assert any(np.linalg.norm(p.B) > 1e-3 for p in points)
    cube = Hamiltonian(Ion("Er3+", basis="multiplet"), "Oh").solve(
        {"B40": 100, "B44": 100 * np.sqrt(5 / 14), "B60": 10, "B64": -10 * np.sqrt(7 / 2)})
    field = spin_hamiltonian(cube, int(np.flatnonzero(cube.degeneracy == 2)[0]), "167Er",
                             gamma_inf=-60.0)
    gammas = np.linalg.eigvalsh(field.g_n)
    assert np.ptp(gammas) < 1e-9 * np.abs(gammas).max() and gammas[0] < -10
    other = clock_points(field, 1.0, pairs=[(3, 4), (4, 5), (5, 6)], starts=10)
    assert any(np.linalg.norm(p.B) > 1e-9 for p in other)               # the condition of the note
    assert "bare nucleus" not in caplog.text
    assert not [n for n in [*points.notes, *other.notes] if "bare nucleus" in n]


@pytest.mark.parametrize("g_n, pair, theta", [(3, (1, 3), 3.28), (10, (2, 4), 5.22),
                                              (100, (1, 2), 0.14)])
def test_ring_close_to_its_axis(g_n, pair, theta):
    """H = 3 MHz Iz^2 - mu_N B.g_n.I, I = 5/2, is axial about z: a point off the axis is on a ring,
    at these polar angles (degrees) too small for a step of 0.15 |B|."""
    system = SpinSystem.from_tensors(I=2.5, Q=np.diag([0, 0, 0.003]), g_n=np.diag([g_n, g_n, 1]))
    points = [p for p in clock_points(system, 1.0, pairs=[pair], starts=60)
              if np.hypot(*p.B[:2]) > 1e-6 and abs(p.B[2]) > 1e-3]
    point = min(points, key=lambda p: abs(
        np.degrees(np.arctan2(np.hypot(*p.B[:2]), abs(p.B[2]))) - theta))
    assert np.degrees(np.arctan2(np.hypot(*point.B[:2]), abs(point.B[2]))) == pytest.approx(
        theta, abs=0.01)
    assert point.shape == "ring"
    assert abs(point.ring[2]) < 1e-4 and abs(point.ring[:2] @ point.B[:2]) < 1e-6


def test_the_levels_of_optical_lines_under_strong_mixing():
    """141Pr in a crystal field without symmetry with levels closer than the hyperfine splitting:
    the rows with most weight are not those of the two crystal-field levels. The frequencies of the
    search have to be those of HyperfineLines."""
    rng = np.random.default_rng(1087)
    scale = 10 ** rng.uniform(-1, 1.5)
    field = {f"B{k}{q}{i}": scale * rng.normal() for k in (2, 4, 6) for q in range(k + 1)
             for i in ("", "i") if q or not i}
    scheme = Hamiltonian(Ion("Pr3+", basis="multiplet"), "C1").solve(field)
    lines = HyperfineLines(scheme, "141Pr", 0, 8)
    model = _Model(lines)
    for B in ((0, 0, 0), (0.004, -0.002, 0.003), (-0.01, 0.005, 0.0)):
        at = lines.at(B)
        for lower, upper in ((0, 0), (2, 3), (5, 5)):
            assert model.frequency(np.array([B], float), lower, upper)[0] == pytest.approx(
                at.frequency[upper, lower], abs=1e-7)
    field = np.array([[0.004, -0.002, 0.003]])               # at B = 0 the levels are pairs
    assert model.evaluate(field, np.array([0]), np.array([0]))[3][0]          # the pair is usable


def test_the_random_fields_of_a_width_are_independent():
    """At a clock point the shift is nearly even in the field offset: a field and its mirror image
    give one number, so none of the diagonalised fields has its mirror image among them."""
    system = library.load("er167-y2sio5-2-z1-chen2018").spin_hamiltonian().system()
    point = next(p for p in clock_points(system, 0.1, pairs=[(5, 6)], noise=1e-4, starts=40)
                 if p.exact)
    seen = []

    class Recording:
        sides, offset = point.model.sides, point.model.offset

        def frequency(self, B, lower, upper):
            seen.append(B - point.B)
            return point.model.frequency(B, lower, upper)

    assert _exact_width(Recording(), replace(point, exact=None)).exact == pytest.approx(
        point.exact)
    for d in seen:
        assert cKDTree(d).query(-d)[0].min() > 1e-3 * 1e-4


def test_samples_keep_what_the_site_makes_equal():
    """167Er:CaWO4, an S4 site: g_xx = g_yy, A_xx = A_yy and Q = diag(-P/3, -P/3, 2P/3) in every
    draw, and the nominal tensors are the printed numbers."""
    record = library.load("er167-cawo4-z1-marsh2026")
    nominal = record.spin_hamiltonian()
    printed = {name: entry["value"] for name, entry in record.values.items()}
    assert np.diag(nominal.g).tolist() == [printed["g_xx"], printed["g_yy"], printed["g_zz"]]
    for t, part in (("A", nominal.A), ("Q", nominal.Q)):
        want = [printed[f"{t}_{x}"] * 1e-3 for x in ("xx", "yy", "zz")]
        assert np.diag(part) == pytest.approx(want, rel=1e-14)
    samples = draw_tensors(record, 100)
    for h in samples:
        for tensor in (h.g, h.A, h.Q):
            assert tensor[0, 0] == tensor[1, 1]
        assert abs(np.trace(h.Q)) < 1e-15
    assert np.std([h.Q[2, 2] for h in samples]) == pytest.approx(2 * 0.02e-3, rel=0.2)
    assert np.std([h.g[0, 0] for h in samples]) == pytest.approx(0.1, rel=0.2)


def test_the_log_names_the_axis_that_is_not_drawn(caplog):
    record = library.load("eu151-y2sio5-1-7f0-ma2017")
    other = record.spin_hamiltonian().image(record.axis("C2"))
    for like, said in ((None, False), (record.spin_hamiltonian(), False), (other, True),
                       (other.equivalents()[2], True)):
        caplog.clear()
        draw_tensors(record, 1, like=like)
        assert ("axis C2 (theta_C2, phi_C2) are not drawn" in caplog.text) == said


def axial_nucleus():
    """H = I.Q.I - mu_N B.g_n.I with I = 5/2, axial about z."""
    return SpinSystem.from_tensors(I=2.5, Q=np.diag([-0.001514, -0.001514, 0.003028]),
                                   g_n=np.diag([0.704247, 0.704247, 1.485876]))


@pytest.mark.parametrize("case", ["nucleus", "electron", "crystal"])
def test_a_ring_is_listed_once_and_marked(case):
    """In a system with the axis z every point off it lies on a ring: the list holds each ring once,
    and says that it is one."""
    if case == "nucleus":
        points = clock_points(axial_nucleus(), 1.0, pairs=[(1, 3)], starts=20)
    elif case == "electron":
        system = SpinSystem.from_tensors(
            I=2.5, g=np.diag([6.84374, 6.84374, 1.040293]),
            A=np.diag([0.293752, 0.293752, 0.472114]), g_n=1.0)
        points = clock_points(system, 0.3, pairs=[(6, 10)], starts=20)
    else:
        system = library.load("er167-cawo4-z1-marsh2026").spin_hamiltonian()
        points = clock_points(system, 0.5, pairs=[(4, 5)], starts=60)
    rings = []
    for p in points:
        size = np.linalg.norm(p.B)
        if np.hypot(*p.B[:2]) > 1e-5 * size > 1e-11:
            assert p.shape == "ring", p
            ring = (size, abs(p.B[2]), p.frequency)
            assert not any(np.allclose(ring, other, rtol=1e-5, atol=1e-7) for other in rings), p
            rings.append(ring)
    assert len(rings) >= 2


def test_a_ring_of_a_slightly_broken_axis_is_marked():
    """A biaxiality of 1.5e-7 leaves the frequency constant around the former axis to within the
    tolerance: one point on that circle is listed, as one of a ring."""
    # all digits: which points the search meets depends on them
    Q = [[-2.621026877483558e-06, -3.33239444228711e-05, 0.0015392901291450952],
         [-3.332394442287104e-05, -0.0010883326064592103, -4.720154672673804e-05],
         [0.0015392901291450955, -4.720154672673806e-05, 0.0010909536333366943]]
    g_n = [[1.4182815775824187, -0.008539441283291748, 0.3944499531230223],
           [-0.008539441283291852, 1.1400631200308273, -0.01209558462930857],
           [0.3944499531230223, -0.012095584629308605, 1.6985149575914134]]
    system = SpinSystem.from_tensors(I=3.5, Q=np.array(Q), g_n=np.array(g_n))
    points = clock_points(system, 1.0, pairs=[(1, 5), (1, 6), (1, 3), (2, 6)], starts=40)
    point, = [p for p in points if (p.lower, p.upper) == (2, 6)
              and abs(np.linalg.norm(p.B) - 0.391515) < 1e-5]
    assert point.shape == "ring"


@pytest.mark.parametrize("case", ["no axis", "fourfold"])
def test_a_sharp_point_is_no_ring(case):
    """At a sharp point a trial step along the flat direction can end some 10 uT away, by
    rounding. That makes no ring."""
    if case == "no axis":
        Q = [[-0.000564369, 0.001489412, 0.001256016], [0.001489412, 0.000506428, 0.001851603],
             [0.001256016, 0.001851603, 0.000057941]]
        system = SpinSystem.from_tensors(I=3.5, Q=np.array(Q),
                                         g_n=np.diag([1.939401, 2.383255, 2.56776]))
        pair, size, starts = (6, 7), 0.2043, 40
    else:
        system = SpinSystem.from_tensors(
            I=2.5, Q=np.diag([-0.025632, -0.025632, 0.051264]),
            g_n=np.diag([2.70441, 2.70441, 1.403073]),
            hexadecapole=[0, 0, 0, 0, 0, 0, 0, 9.6641e-08, 0])
        pair, size, starts = (4, 5), 0.5849, 10
    points = [p for p in clock_points(system, 1.0, pairs=[pair], starts=starts)
              if abs(np.linalg.norm(p.B) - size) < 1e-3]
    assert points and all(p.shape == "" for p in points)


@pytest.mark.parametrize("directions, shape", [([[1, 0, 0], [0, 1, 0]], "ring"), ([[1, 0, 0]], "")])
def test_a_ring_in_one_or_two_directions(directions, shape):
    """The plane across the axis holds the whole ring; a single direction across it does not."""
    points = clock_points(axial_nucleus(), 1.0, pairs=[(1, 3)], directions=directions, starts=20)
    point, = [p for p in points if np.linalg.norm(p.B) > 1e-6]
    assert point.shape == shape


def test_the_circle_through_three_fields():
    for k in (2, 3):
        def turn(angle, k=k):
            return 0.5 * np.array([np.cos(angle), np.sin(angle), 0.0])[:k] + 0.1
        radius, on = _circle(turn(0), turn(0.01), turn(0.03))
        assert radius == pytest.approx(0.5) and on == pytest.approx(turn(1.0))
    assert _circle(*np.array([[0.1], [0.2], [0.4]])) == (np.inf, None)


def test_spread_refuses_a_sample_of_other_levels():
    """The same state numbers of the lines between two other crystal-field levels are other lines,
    hundreds of GHz away."""
    rng = np.random.default_rng(1)
    params = {f"B{k}{q}{i}": 200.0 * rng.normal() for k in (2, 4, 6) for q in range(k + 1)
              for i in ("", "i") if q or not i}
    scheme = Hamiltonian(Ion("Pr3+", basis="multiplet"), "C1").solve(params)
    point = clock_points(HyperfineLines(scheme, "141Pr", 0, 5), 0.5, pairs=[(1, 1)], starts=4)[0]
    assert spread(point, [HyperfineLines(scheme, "141Pr", 0, 5)]).lost == 0
    with pytest.raises(ValueError, match=r"levels \[0\] -> \[6\]"):
        spread(point, [HyperfineLines(scheme, "141Pr", 0, 6)])
