"""Published spin Hamiltonians: angles, subsites, the sign solutions and optical branching ratios.

Sources, each table read on the rendered page. All for site 1 of 151Eu3+:Y2SiO5, ground 7F0 and
excited 5D0:

- MA: Y. Ma et al., arXiv:1711.01814: Table 1 (tensors), Fig. 1 (zero-field splittings), Fig. 5
  (the clock field, 1.261 T, and the splittings there).
- LV: arXiv:2511.12537, Table I: branching ratios at the clock field. CALCULATED from MA, so a
  match with it recovers the sign choice of those authors and is no measurement.
- CHEN: arXiv:2507.05140: Table II, the experimental evidence (ratios fitted to 21 measured Rabi
  frequencies, the bold entries; four other elements set to zero, the rest follow from the sums)
  and Table III (calculated), both at (-30.8, 227.0, 0.0) mT in the D1, D2, b frame.
- CRUZEIRO: E. Zambrini Cruzeiro et al., arXiv:1710.07591: Table I (tensors, an independent fit),
  Table II (zero-field branching, calculated and measured), Table IV (the sign solutions) and
  App. A (the tensors in the D1, D2, b frame).
"""
import logging
from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from starkfield import Hamiltonian, Ion
from starkfield.constants import GHZ, MU_N
from starkfield.field import rotate
from starkfield.hyperfine import (SpinHamiltonian, SpinSystem, branching, find_zefoz,
                                  match_branching, principal, spin_hamiltonian)

MUN = MU_N / GHZ                                                  # GHz/T
NAN = np.nan


def zyz(a, b, c):
    """Rz(a) Ry(b) Rz(c), written out (MA, eq. 6); degrees."""
    a, b, c = np.radians([a, b, c])
    def z(t):
        return np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
    y = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    return z(a) @ y @ z(c)


def unit(theta, phi):
    t, p = np.radians([theta, phi])
    return np.array([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)])


def random_rotation(seed):
    return Rotation.random(random_state=seed).as_matrix()


def random_singlet(I, seed, values=(0.011, -0.005, 0.0071)):
    """A singlet with M and Q in different axes."""
    a, b = random_rotation(seed), random_rotation(seed + 100)
    M = a @ np.diag(values) @ a.T
    Q = b @ np.diag([-0.003, 0.002, 0.012]) @ b.T
    return SpinHamiltonian.from_tensors(I, M=M, Q=Q)


def fields(seed, scale, n=20):
    return np.random.default_rng(seed).normal(0, scale, (n, 3))


# ---------------------------------------------------------------- input

@pytest.mark.parametrize("angles", [(0, 0, 0), (-153.2297, -68.3, 10.113), (35.4, -30.44, 1.37)])
def test_principal_conventions(angles):
    values = [1.0, -2.0, 3.5]
    D = np.diag(values)
    R = zyz(*angles)
    assert principal(values, angles) == pytest.approx(R @ D @ R.T, abs=1e-12)
    assert principal(values, angles, passive=True) == pytest.approx(R.T @ D @ R, abs=1e-12)
    a, b, c = angles
    # Rx(b) = Rz(-90) Ry(b) Rz(90)
    R = zyz(a - 90, b, c + 90)
    assert principal(values, angles, "zxz") == pytest.approx(R @ D @ R.T, abs=1e-12)


def test_principal_refuses():
    with pytest.raises(ValueError, match="convention"):
        principal([1, 2, 3], [0, 0, 0], "xyz")
    with pytest.raises(ValueError, match="angles"):
        principal([1, 2, 3], [0, 0])
    with pytest.raises(ValueError, match="values"):
        principal([1, 2], [0, 0, 0])


def test_from_tensors_against_the_hand_construction():
    """H = B.M.I + I.Q.I with MA's ground state, built by hand (MHz) and by from_tensors."""
    am, g, aq = (-153.2297, -68.3, 10.113), (11.802, 4.7502, -5.827), (-171.681, -51.16, 49.4)
    E, D = -2.7359, -12.3819
    M = zyz(*am) @ np.diag(g) @ zyz(*am).T
    Q = zyz(*aq) @ np.diag([-E, E, D]) @ zyz(*aq).T
    hand = SpinSystem.from_tensors(I=2.5, Q=Q / 1e3, g_n=-M / (1e3 * MUN))
    given = SpinHamiltonian.from_tensors(2.5, Q=Q / 1e3, M=M / 1e3)
    for B in fields(1, 0.5, 5):
        assert given.system().hamiltonian(B) == pytest.approx(hand.hamiltonian(B), abs=1e-12)
    same = SpinHamiltonian.from_tensors(2.5, Q=Q / 1e3, g_n=-M / (1e3 * MUN))
    assert same.g_n == pytest.approx(given.g_n, rel=1e-14)
    assert not given.signs_known and given.residual is None and given.g is None
    assert "residual" not in repr(given) and repr(given).endswith("MHz/T^2)")
    assert SpinHamiltonian.from_tensors(2.5, M=M / 1e3, signs_known=True).signs_known


def test_from_tensors_with_an_electron_spin():
    g, A = np.diag([1.0, 2.0, 3.0]), np.array([[1.0, 0.2, 0], [0, 0.5, 0], [0, 0, -0.3]])
    h = SpinHamiltonian.from_tensors(0.5, g=g, A=A, g_n=0.98)
    hand = SpinSystem.from_tensors(g, A, 0.5, g_n=0.98)
    for B in fields(2, 0.1, 5):
        assert h.system().levels(B) == pytest.approx(hand.levels(B), abs=1e-12)
    only = SpinHamiltonian.from_tensors(0.5, g=g)
    assert not only.A.any() and only.splitting.shape == (3,) and "A = " in repr(only)


def test_from_tensors_refuses_and_asks(caplog):
    with pytest.raises(ValueError, match="not both"):
        SpinHamiltonian.from_tensors(2.5, g_n=1.0, M=np.eye(3))
    with pytest.raises(ValueError, match="symmetric"):
        SpinHamiltonian.from_tensors(2.5, Q=[[0, 1, 0], [0, 0, 0], [0, 0, 0]])
    with pytest.raises(ValueError, match="nuclear spin"):
        SpinHamiltonian.from_tensors(2.3)
    with caplog.at_level(logging.WARNING):
        SpinHamiltonian.from_tensors(2.5, M=np.diag([11.8, 4.75, -5.8]))        # MHz/T
    assert "divide by 1000" in caplog.text and "kHz/G" in caplog.text
    for how in ({"M": np.diag([4.5, 5.0, 5.6])}, {"Q": np.diag([-2.7, 2.7, -12.4])}):     # MHz
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            SpinHamiltonian.from_tensors(2.5, **how)
        assert "is that so" in caplog.text


# ---------------------------------------------------------------- 151Eu:Y2SiO5

def eu(am, g, aq, E, D, **how):
    """A state of MA or CRUZEIRO: angles in degrees, g in MHz/T, E and D in MHz."""
    return SpinHamiltonian.from_tensors(2.5, M=principal(np.array(g) / 1e3, am, **how),
                                        Q=principal(np.array([-E, E, D]) / 1e3, aq, **how))


#: MA Table 1: the laboratory axes D1, D2 and b (rows), and the two states.
AXES = np.array([unit(92.8220, 0.0218), unit(88.4860, 89.9471), unit(3.20, 331.76)])
MA_GROUND = ((-153.2297, -68.3, 10.113), (11.802, 4.7502, -5.827), (-171.681, -51.16, 49.4),
             -2.7359, -12.3819)
MA_EXCITED = ((-79.51, 89.65, -68.670), (9.59, 9.444, 10.189), (35.4201, -30.44, 1.3725),
              5.8713, 27.18611)
CLOCK = 1.261 * np.array([-0.5914, 0.5239, 0.6130])                # MA Fig. 5, laboratory axes


def mhz(state, B=(0, 0, 0)):
    return 1e3 * np.diff(state.system().levels(B))


@pytest.fixture(scope="module")
def site():
    """The two states of the subsite to which the printed clock field belongs, and the field as
    find_zefoz finds it."""
    ground, excited = (eu(*state).image(AXES[2]) for state in (MA_GROUND, MA_EXCITED))
    found = find_zefoz(ground.system(), 2, 3, 1.5, starts=60)
    point = min(found, key=lambda p: np.linalg.norm(p.B - CLOCK))
    return ground, excited, point


def test_eu_splittings_and_subsite(site):
    printed = [eu(*state) for state in (MA_GROUND, MA_EXCITED)]
    ground, excited, point = site
    for state, image, zero in zip(printed, (ground, excited), ([34.54, 46.18], [75.03, 101.65])):
        for one in (state, image):                                  # no field: no subsite
            gaps = mhz(one)
            assert gaps[::2].max() < 1e-6
            assert np.sort(gaps[1::2]) == pytest.approx(zero, abs=0.02)
    assert mhz(ground, CLOCK) == pytest.approx([0.89, 40.48, 12.46, 11.67, 39.42], abs=0.02)
    assert mhz(excited, CLOCK) == pytest.approx([23.94, 56.09, 23.86, 79.86, 20.87], abs=0.01)
    # the printed tensors belong to the other subsite
    assert mhz(printed[0], CLOCK)[2] == pytest.approx(17.0, abs=0.05)
    assert 1000 * np.linalg.norm(printed[0].system().transition(2, 3, CLOCK).gradient) > 1  # kHz/mT
    assert np.linalg.norm(point.B) == pytest.approx(1.261, abs=0.002)
    assert point.B == pytest.approx(CLOCK, abs=0.003)
    assert 1e3 * point.frequency == pytest.approx(12.46, abs=0.005)


def table(rows):
    return np.array(rows) / 100


LV_TABLE_I = table([[57, 18, 12, 10, 1, 2], [32, 54, 1, 6, 0, 7], [6, 18, 44, 10, 1, 21],
                    [0, 10, 14, 42, 4, 30], [4, 0, 23, 27, 8, 38], [1, 0, 6, 5, 86, 2]])
# CHEN prints the rows from level 6 down to level 1
CHEN_III = table([[0.8, 0.6, 4.4, 14.0, 75.4, 4.5], [0.7, 1.1, 14.2, 4.3, 4.7, 75.0],
                  [2.0, 8.6, 4.1, 68.6, 16.3, 0.4], [10.3, 2.2, 66.4, 4.0, 0.4, 16.7],
                  [3.4, 83.6, 7.6, 2.3, 2.8, 0.2], [82.9, 3.8, 3.2, 6.8, 0.2, 3.0]])[::-1]
CHEN_II = table([[NAN, NAN, 6.0, 15.5, 73.0, NAN], [NAN, NAN, 17.2, NAN, 4.8, 72.7],
                 [NAN, 7.2, NAN, 64.8, 16.8, NAN], [9.0, NAN, 62.9, 4.0, NAN, 18.5],
                 [3.8, 85.5, 7.5, NAN, NAN, NAN], [84.7, 3.6, 2.7, 7.8, NAN, 3.5]])[::-1]
CHEN_FIELD = np.array([-30.8, 227.0, 0.0]) / 1e3 @ AXES                    # tesla, laboratory
# CRUZEIRO Table II, measured; here by ascending energy (ground 5/2 first, as D < 0)
ZERO_MEASURED = table([[85, 10, 5], [12, 68, 20], [3, 22, 75]])


def doublets(six):
    """The 3 x 3 table between the zero-field doublets of a 6 x 6 one."""
    return six.reshape(3, 2, 3, 2).sum((1, 3)) / 2


def test_eu_branching_chooses_the_signs(site, caplog):
    ground, excited, point = site
    with caplog.at_level(logging.WARNING):
        given = branching(ground, excited, point.B)
    assert "signs of these tensors are not known" in caplog.text
    assert np.abs(given - LV_TABLE_I).max() > 0.8            # as printed: 85 points wrong
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        matches = match_branching(ground, excited, [(point.B, LV_TABLE_I)])
    assert not caplog.text and len(matches) == 32
    best = matches[0]
    assert best.largest < 0.011 and best.rms < 0.006         # all 36 within 1.1 points
    assert matches[1].rms > 0.11
    assert best.lower.signs_known and best.upper.signs_known
    # the excited state as printed; of the ground state the 1st and 3rd principal values reversed
    assert best.upper.g_n == pytest.approx(excited.g_n, rel=1e-12)
    axes = np.linalg.eigh(-ground.g_n * MUN)[1]                           # -5.8, 4.75, 11.8
    new = axes.T @ (-best.lower.g_n * MUN * 1e3) @ axes
    assert new == pytest.approx(np.diag([5.827, 4.7502, -11.802]), abs=1e-9)
    assert mhz(best.lower, point.B) == pytest.approx(mhz(ground, point.B), rel=1e-9)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert np.abs(branching(best.lower, best.upper, point.B) - LV_TABLE_I).max() < 0.011
    assert not caplog.text


def test_eu_pair_predicts_what_it_was_not_chosen_from(site, caplog):
    ground, excited, point = site
    best = match_branching(ground, excited, [(point.B, LV_TABLE_I)])[0]
    got = branching(best.lower, best.upper, CHEN_FIELD)
    calculated = got - CHEN_III                 # another fit of the excited state (CHEN, ref. 32)
    assert np.sqrt(np.mean(calculated**2)) < 0.015 and np.abs(calculated).max() < 0.053
    measured = got - CHEN_II
    assert np.isfinite(measured).sum() == 21
    assert np.sqrt(np.nanmean(measured**2)) < 0.015 and np.nanmax(np.abs(measured)) < 0.025
    assert np.abs(doublets(branching(best.lower, best.upper)) - ZERO_MEASURED).max() < 0.03
    # the measured table alone, NaN where nothing was measured, gives the same pair
    with caplog.at_level(logging.WARNING):
        own = match_branching(ground, excited, [(CHEN_FIELD, CHEN_II)])
    assert not caplog.text and own[1].rms > 0.1
    assert own[0].lower.g_n == pytest.approx(best.lower.g_n)
    assert own[0].upper.g_n == pytest.approx(best.upper.g_n)
    # zero field cannot show the sign of M: two solutions tie, and it says so
    with caplog.at_level(logging.WARNING):
        zero = match_branching(ground, excited,
                               [((0, 0, 0), np.kron(ZERO_MEASURED, np.ones((2, 2)) / 2))])
    assert zero[1].rms == pytest.approx(zero[0].rms, rel=1e-9)
    assert "does not decide" in caplog.text


def test_two_published_fits_agree_on_the_signs(site):
    """The solution that LV's table picks for MA's ground state is also the one closest to
    CRUZEIRO's M of that state, in the D1, D2, b frame (App. A), where they chose by another
    measurement (the zero-field table)."""
    ground, excited, point = site
    best = match_branching(ground, excited, [(point.B, LV_TABLE_I)])[0]
    printed = np.array([[3.8330, -0.896, -4.7029], [-0.896, 3.3680, -3.7497],
                        [-4.7029, -3.7497, -8.2410]])                               # MHz/T
    turn = np.diag([-1.0, -1.0, 1.0])                   # the two subsites, C2 about b

    def distance(state):
        M = AXES @ (-state.g_n * MUN * 1e3) @ AXES.T
        return min(np.abs(T @ M @ T - printed).max() for T in (np.eye(3), turn))

    others = [distance(h) for h in ground.equivalents()
              if np.abs(h.g_n - best.lower.g_n).max() > 1e-9]
    assert len(others) == 7
    assert distance(best.lower) < 1.0                   # the fits differ by this much
    assert min(others) > 6


def same_pair(found, lower, upper):
    """The pair of a match, up to -M of both states."""
    return any(np.abs(found.lower.g_n - s * lower.g_n).max() < 1e-9
               and np.abs(found.upper.g_n - s * upper.g_n).max() < 1e-9 for s in (1, -1))


def test_match_branching_without_quadrupole(caplog):
    """Q = 0, I = 1/2: along z two sign solutions give one table, off z they do not. Both stay,
    and the table is said not to decide."""
    def state(*values):
        return SpinHamiltonian.from_tensors(0.5, M=np.diag(values) / 1e3)

    lower, truth, given = state(10, 5, 3), state(-20, 4, 6), state(20, 4, 6)
    B = (0.0, 0.0, 0.3)
    table = branching(lower, truth, B)
    with caplog.at_level(logging.WARNING):
        matches = match_branching(lower, given, [(B, table)])
    assert "does not decide" in caplog.text
    tied = [m for m in matches if m.rms < 1e-9]
    assert len(tied) > 1
    off_axis = (0.3, 0.1, 0.2)
    want = branching(lower, truth, off_axis)
    assert np.abs(want - branching(lower, given, off_axis)).max() > 0.1
    assert any(np.abs(branching(m.lower, m.upper, off_axis) - want).max() < 1e-9 for m in tied)


@pytest.mark.parametrize("noise", [0.03, 0.1])
@pytest.mark.parametrize("given", [False, True])
def test_noise_does_not_give_a_silent_wrong_pair(site, caplog, noise, given):
    """Four entries with noise: a wrong pair without a warning stays rare."""
    ground, excited, point = site
    truth = match_branching(ground, excited, [(point.B, LV_TABLE_I)])[0]
    exact = branching(truth.lower, truth.upper, point.B).ravel()
    rng = np.random.default_rng(20261228)
    silent = 0
    for _ in range(200):
        table = np.full(36, NAN)
        some = rng.choice(36, 4, replace=False)
        table[some] = np.clip(exact[some] + rng.normal(0, noise, 4), 0, 1)
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            best = match_branching(ground, excited, [(point.B, table.reshape(6, 6))],
                                   error=noise if given else None)[0]
        silent += not caplog.text and not same_pair(best, truth.lower, truth.upper)
    assert silent <= 2


@pytest.mark.parametrize("noise, without", [(0.03, ""), (0.1, "noise of that size")])
def test_match_branching_with_and_without_error(site, caplog, noise, without):
    ground, excited, point = site
    truth = match_branching(ground, excited, [(point.B, LV_TABLE_I)])[0]
    exact = branching(truth.lower, truth.upper, point.B)
    noisy = np.clip(exact + np.random.default_rng(1).normal(0, noise, (6, 6)), 0, 1)

    def said(**how):
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            best = match_branching(ground, excited, [(point.B, noisy)], **how)[0]
        assert same_pair(best, truth.lower, truth.upper)
        return caplog.text

    assert without in said() and bool(said()) == bool(without)
    assert not said(error=noise)
    assert "within its error" in said(error=noise / 3)
    for bad in (3, 0, -0.1, np.nan, "3%"):
        with pytest.raises(ValueError, match="fraction"):
            match_branching(ground, excited, [(point.B, noisy)], error=bad)


@pytest.mark.parametrize("case", ["no Q", "no M in one state", "no Q in one state",
                                  "small Q in one state", "large Q in one state", "spin 1/2"])
def test_match_branching_merges_no_different_pairs(case, caplog):
    """Every pair of sign solutions has its tables, at any field, among the entries."""
    I = 0.5 if case == "spin 1/2" else 1
    lower, upper = random_singlet(I, 3), random_singlet(I, 4, values=(0.004, 0.009, -0.013))
    if case == "no Q":
        lower, upper = (replace(h, Q=0 * h.Q) for h in (lower, upper))
    if case == "no M in one state":
        lower = replace(lower, g_n=0 * lower.g_n)
    factor = {"no Q in one state": 0, "small Q in one state": 1e-3,
              "large Q in one state": 1e3}.get(case, 1)
    upper = replace(upper, Q=factor * upper.Q)
    lower, upper = (replace(h, signs_known=True) for h in (lower, upper))
    B = (0.3, -0.5, 0.6)
    matches = match_branching(lower, upper, [(B, branching(lower, upper, B))])
    assert matches[0].rms < 1e-10

    def all_pairs(h):
        return [h] if I < 1 else h.equivalents()

    for a in all_pairs(lower):
        for b in all_pairs(upper):
            a, b = (replace(h, signs_known=True) for h in (a, b))
            want = [branching(a, b, f) for f in fields(8, 1.0, 3)]
            assert any(all(np.abs(branching(m.lower, m.upper, f) - w).max() < 1e-8
                           for f, w in zip(fields(8, 1.0, 3), want)) for m in matches)


def test_match_branching_refuses_and_asks(site, caplog):
    ground, excited, point = site
    with pytest.raises(ValueError, match="percent"):
        match_branching(ground, excited, [(point.B, 100 * LV_TABLE_I)])
    with pytest.raises(ValueError, match="pairs"):
        match_branching(ground, excited, (point.B, LV_TABLE_I))
    with pytest.raises(ValueError, match="6 x 6"):
        match_branching(ground, excited, [(point.B, ZERO_MEASURED)])
    with pytest.raises(ValueError, match="no number"):
        match_branching(ground, excited, [(point.B, np.full((6, 6), NAN))])
    with caplog.at_level(logging.WARNING):
        match_branching(ground, excited, [(point.B, LV_TABLE_I[::-1])])        # rows upside down
    assert "no solution fits" in caplog.text


# ---------------------------------------------------------------- an independent fit (CRUZEIRO)

CRUZEIRO_GROUND = ((105.25, 163.74, 124.56), (4.30, 5.559, -10.891), (-29.9, 53.4, 124.05),
                   -2.735, -12.3797)
CRUZEIRO_EXCITED = ((70.53, 5.0, 62.17), (9.11, 9.158, 9.069), (165.30, 154.91, 107.81),
                    5.85, 27.26)


def test_cruzeiro_angles_are_passive():
    """App. A prints M and Q of both states in the D1, D2, b frame: one common rotation takes the
    tensors made from the angles of Table I to all four, with passive=True only."""
    frame = [[[-3.0685, -2.4714, 6.7354], [-2.4714, -4.2007, 2.4588], [6.7354, 2.4588, -5.1106]],
             [[3.8330, -0.896, -4.7029], [-0.8958, 3.3680, -3.7497], [-4.7029, -3.7497, -8.2410]],
             [[4.8095, -1.5956, 13.0154], [-1.5956, 4.3611, 7.0101], [13.0154, 7.0101, 18.0894]],
             [[9.1340, -0.0248, 0.0032], [-0.0248, 9.1347, -0.0092], [0.0032, -0.0092, 9.0713]]]

    def worst(passive):
        lab = []
        for am, g, aq, E, D in (CRUZEIRO_GROUND, CRUZEIRO_EXCITED):
            lab += [principal([-E, E, D], aq, passive=passive), principal(g, am, passive=passive)]

        def miss(x):
            R = Rotation.from_rotvec(x).as_matrix()
            return np.ravel([R @ t @ R.T - f for t, f in zip(lab, frame)])
        fits = [least_squares(miss, Rotation.random(random_state=seed).as_rotvec())
                for seed in range(30)]
        return np.abs(min(fits, key=lambda f: f.cost).fun).max()

    assert worst(True) < 0.02           # MHz and MHz/T
    assert worst(False) > 1


def test_cruzeiro_zero_field_table():
    ground, excited = (eu(*state, passive=True) for state in (CRUZEIRO_GROUND, CRUZEIRO_EXCITED))
    printed = table([[87, 10, 3], [12, 71, 17], [2, 18, 80]])
    # CRUZEIRO Table II, calculated (rows ground 1/2, 3/2, 5/2 there). Printed to whole percent:
    # eight entries agree to that, one is 18.6 against 18
    assert doublets(branching(ground, excited)) == pytest.approx(printed, abs=0.007)


#: CRUZEIRO Table IV: signs of (g1, g2, g3) and the angles of Q, ground and excited state.
TABLE_IV = {"+++": ((-149.96, 93.88, 124.10), (165.2982, 154.9117, 107.8092)),
            "-++": ((157.85, 95.76, 97.23), (191.8467, 151.8768, 335.2023)),
            "+-+": ((140.59, -124.22, 88.90), (212.0108, 149.7404, 172.8981)),
            "++-": ((-29.90, 53.48, 124.05), (28.1173, 32.8277, 96.0319)),
            "-+-": ((39.41, 55.78, 91.10), (327.9892, 30.2596, 352.8981)),
            "+--": ((22.14, 84.24, -82.77), (348.2384, 28.0900, 155.1711)),
            "--+": ((-150.10, 126.52, -55.95), (151.8827, 147.1723, 276.0319)),
            "---": ((-30.04, 86.12, -55.90), (11.5272, 25.0883, 287.8092))}


@pytest.mark.parametrize("column", [0, 1])
def test_cruzeiro_sign_solutions(column):
    """equivalents() of one state of Table I gives the eight rows of Table IV."""
    am, g, aq, E, D = (CRUZEIRO_GROUND, CRUZEIRO_EXCITED)[column]
    found = eu(am, g, aq, E, D, passive=True).equivalents()
    assert len(found) == 8

    def q_tensor(row):
        return principal([-E, E, D], TABLE_IV[row][column], passive=True)           # MHz

    miss = {}
    for row in TABLE_IV:
        signs = np.array([1 if c == "+" else -1 for c in row])
        M = principal(signs * np.abs(g) / 1e3, am, passive=True)
        same, = [h for h in found if np.abs(-h.g_n * MUN - M).max() < 1e-9]
        miss[row] = np.abs(1e3 * same.Q - q_tensor(row)).max()
    if column == 0:
        assert max(miss.values()) < 0.2                   # MHz; Q is 12 MHz
    else:
        # -M cannot change Q, yet the rows +++ and --- of the excited state differ (alpha by 3
        # degrees once the angles are brought to the same branch); the other 15 rows agree
        assert np.abs(q_tensor("+++") - q_tensor("---")).max() > 0.5
        assert max(v for row, v in miss.items() if row != "---") < 0.03
    others = [np.abs(q_tensor(a) - q_tensor(b)).max() for a, b in
              (("+++", "-++"), ("+++", "+-+"), ("+++", "++-"))]
    assert min(others) > 2                                 # the rows differ by much more


# ---------------------------------------------------------------- equivalent tensors

@pytest.mark.parametrize("I, seed", [(1, 0), (1.5, 1), (2.5, 2), (3.5, 3)])
def test_equivalents_have_the_same_levels(I, seed):
    h = random_singlet(I, seed)
    found = h.equivalents()
    assert len(found) == 8 and found[0] is h
    for other in found[1:]:
        assert not other.signs_known
        assert np.abs(other.g_n - other.g_n.T).max() < 1e-9 * np.abs(other.g_n).max()
        assert max(np.abs(other.g_n - h.g_n).max() / np.abs(h.g_n).max(),
                   np.abs(other.Q - h.Q).max() / np.abs(h.Q).max()) > 1e-3
    for B in fields(seed, 1.0):
        want = h.system().levels(B)
        for other in found[1:]:
            assert other.system().levels(B) == pytest.approx(want, abs=1e-9 * np.ptp(want))


def test_no_further_solution_fits_the_levels():
    """A fit of symmetric M and Q to the levels, from random starts, ends in these 8 only."""
    h = random_singlet(1, 7)
    B = fields(7, 1.0, 12)
    want = np.array([np.diff(h.system().levels(b)) for b in B])
    upper = np.triu_indices(3)

    def tensors(x):
        M, Q = np.zeros((3, 3)), np.zeros((3, 3))
        M[upper], Q[upper] = x[:6], [*x[6:], -x[6] - x[9]]
        return M + np.triu(M, 1).T, Q + np.triu(Q, 1).T

    def miss(x):
        M, Q = tensors(x)
        model = SpinHamiltonian.from_tensors(1, M=M * 1e-3, Q=Q * 1e-3).system()
        return 1e3 * (np.array([np.diff(model.levels(b)) for b in B]) - want).ravel()

    listed = h.equivalents()
    rng = np.random.default_rng(11)
    hits = set()
    for _ in range(40):
        fit = least_squares(miss, rng.normal(0, 8, 11), xtol=1e-12)
        if np.abs(fit.fun).max() < 1e-6:                                            # MHz
            M, Q = tensors(fit.x)
            Q -= np.trace(Q) / 3 * np.eye(3)
            distance = [max(np.abs(-o.g_n * MUN * 1e3 - M).max(),
                            np.abs(1e3 * (o.Q - np.trace(o.Q) / 3 * np.eye(3)) - Q).max())
                        for o in listed]
            assert min(distance) < 1e-4
            hits.add(int(np.argmin(distance)))
    assert len(hits) >= 4


def test_equivalents_leave_out_copies_and_warn_about_equal_values(caplog):
    Q = np.diag([-0.003, 0.002, 0.012])
    copies = SpinHamiltonian.from_tensors(2.5, M=np.diag([0.01, 0.005, 0.0]), Q=Q)
    assert len(copies.equivalents()) == 4        # nothing changes with the sign of the third axis
    with caplog.at_level(logging.WARNING):
        SpinHamiltonian.from_tensors(2.5, M=np.diag([0.01, 0.005, 0.003]), Q=Q).equivalents()
    assert not caplog.text
    axial = SpinHamiltonian.from_tensors(2.5, M=np.diag([0.01, 0.01, 0.003]),
                                         Q=random_singlet(2.5, 4).Q)
    with caplog.at_level(logging.WARNING):
        axial.equivalents()
    assert "same size" in caplog.text
    # any turn among the equal axes is as good: the levels do not see it
    turn = Rotation.from_euler("z", 0.7).as_matrix() @ np.diag([1, -1, 1])
    other = SpinHamiltonian.from_tensors(2.5, g_n=axial.g_n @ turn, Q=turn.T @ axial.Q @ turn)
    turned = SpinHamiltonian.from_tensors(2.5, g_n=axial.g_n @ np.diag([1, -1, 1]),
                                          Q=np.diag([1, -1, 1]) @ axial.Q @ np.diag([1, -1, 1]))
    for B in fields(5, 1.0, 5):
        for one in (other, turned):
            assert one.system().levels(B) == pytest.approx(axial.system().levels(B), abs=1e-12)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        SpinHamiltonian.from_tensors(2.5, g_n=[[1, 0.5, 0], [0, 2, 0], [0, 0, 3]],
                                     Q=Q).equivalents()
    assert "not symmetric" in caplog.text


def rf_strengths(h, B, b):
    """|<m|b.M I|n>|^2 between the levels at B, for a complex RF direction b. M I = dH/dB."""
    zero = h.system().hamiltonian()
    V = sum(c * (h.system().hamiltonian(e) - zero) for c, e in zip(b, np.eye(3)))
    _, v = np.linalg.eigh(h.system().hamiltonian(B))
    return np.abs(v.conj().T @ V @ v) ** 2


def test_linear_rf_is_the_same_and_circular_rf_reverses_with_det_M():
    h = eu(*MA_GROUND)
    B = (0.3, -0.2, 0.5)
    circular = np.array([1.0, 1j, 0.0]) / np.sqrt(2)
    linear = fields(3, 1.0, 1)[0]
    want = {key: rf_strengths(h, B, b)
            for key, b in (("linear", linear), ("plus", circular), ("minus", circular.conj()))}
    assert np.abs(want["plus"] - want["minus"]).max() > 0.1 * want["plus"].max()
    signs = []
    for other in h.equivalents():
        sign = np.sign(np.linalg.det(other.g_n) / np.linalg.det(h.g_n))
        signs.append(sign)
        tolerance = 1e-9 * want["plus"].max()
        assert rf_strengths(other, B, linear) == pytest.approx(want["linear"], abs=tolerance)
        assert rf_strengths(other, B, circular) == pytest.approx(
            want["plus" if sign > 0 else "minus"], abs=tolerance)
    assert sorted(signs) == [-1] * 4 + [1] * 4


def test_nearly_equal_values_of_M_leave_Q_open(caplog):
    """CRUZEIRO's 5D0, sizes 9.11, 9.158 and 9.069 MHz/T: a half-turn of the nuclear spin about
    any axis, with M' made symmetric again, moves the levels by almost nothing."""
    h = eu(*CRUZEIRO_EXCITED, passive=True)
    with caplog.at_level(logging.WARNING):
        h.equivalents()
    assert "differ by only" in caplog.text
    levels, quadrupole = [], []
    for seed in range(20):
        n = random_rotation(seed)[0]
        turn = 2 * np.outer(n, n) - np.eye(3)
        other = replace(h, g_n=(h.g_n @ turn + turn @ h.g_n) / 2, Q=turn @ h.Q @ turn)
        for B in fields(seed, 1.0, 5):
            B = 0.2 * B / np.linalg.norm(B)
            levels.append(np.abs(other.system().levels(B) - h.system().levels(B)).max())
        quadrupole.append(np.abs(other.Q - h.Q).max())
    assert max(levels) < 4e-5 and np.median(quadrupole) > 0.01              # GHz


def test_opposite_values_of_one_size_stay_symmetric():
    turn = random_rotation(5)
    h = SpinHamiltonian.from_tensors(2.5, M=turn @ np.diag([0.01, -0.01, 0.004]) @ turn.T,
                                     Q=random_singlet(2.5, 4).Q)
    for other in h.equivalents():
        assert np.abs(other.g_n - other.g_n.T).max() < 1e-9 * np.abs(other.g_n).max()


def test_equivalents_refuses():
    with pytest.raises(ValueError, match="at least 1"):
        SpinHamiltonian.from_tensors(0.5, M=np.eye(3) / 100).equivalents()
    with pytest.raises(ValueError, match="singlet"):
        SpinHamiltonian.from_tensors(2.5, g=np.eye(3)).equivalents()


# ---------------------------------------------------------------- branching in general

def projectors(H):
    """(P_i / d_i, d_i) of each distinct level, without eigenvectors (Lagrange's formula)."""
    energies = np.linalg.eigvalsh(H)
    distinct = [energies[0]]
    for e in energies[1:]:
        if e - distinct[-1] > 1e-8 * np.abs(energies).max():
            distinct.append(e)
    out = []
    for e in distinct:
        P = np.eye(len(H))
        for other in distinct:
            if other != e:
                P = P @ (H - other * np.eye(len(H))) / (e - other)
        d = round(np.trace(P).real)
        out += [P / d] * d
    return out


@pytest.mark.parametrize("I, seed", [(0.5, 0), (1, 1), (2.5, 2), (3.5, 3)])
def test_branching_sum_rules_and_symmetries(I, seed):
    a, b = random_singlet(I, seed), random_singlet(I, seed + 30, values=(0.004, 0.009, -0.013))
    n = round(2 * I) + 1
    R = random_rotation(seed + 60)
    for B in (np.zeros(3), *fields(seed, 1.0, 4)):
        got = branching(a, b, B)
        assert got.shape == (n, n) and got.min() > -1e-12
        assert got.sum(axis=0) == pytest.approx(np.ones(n), abs=1e-10)
        assert got.sum(axis=1) == pytest.approx(np.ones(n), abs=1e-10)
        P, Q = (projectors(h.system().hamiltonian(B)) for h in (a, b))
        assert got == pytest.approx(np.array([[np.trace(p @ q).real for q in Q] for p in P]),
                                    abs=1e-7)
        # the whole laboratory turned: other eigenvectors, the same table
        for turn in (R, -R):
            assert branching(a.rotated(turn), b.rotated(turn),
                             np.linalg.det(turn) * turn @ B) == pytest.approx(got, abs=1e-7)
        reversed_both = [SpinHamiltonian.from_tensors(I, g_n=-h.g_n, Q=h.Q) for h in (a, b)]
        assert branching(*reversed_both, B) == pytest.approx(got, abs=1e-10)
        one = SpinHamiltonian.from_tensors(I, g_n=-b.g_n, Q=b.Q)
        if I == 0.5 and B.any():
            assert np.abs(branching(a, one, B) - got).max() > 0.01


def test_branching_warns_for_spin_half_and_refuses(caplog):
    """No quadrupole term, yet the sign of M of one state still changes the lines."""
    a, b = random_singlet(0.5, 1), random_singlet(0.5, 9)
    with caplog.at_level(logging.WARNING):
        branching(a, b, (0.3, 0.1, -0.2))
    assert "signs of these tensors are not known" in caplog.text
    doublet = SpinHamiltonian.from_tensors(0.5, g=np.eye(3))
    with pytest.raises(ValueError, match="singlets"):
        branching(a, doublet)
    with pytest.raises(ValueError, match="spins"):
        branching(a, random_singlet(2.5, 1))
    with pytest.raises(ValueError, match="SpinHamiltonian"):
        branching(a, b.system())


@pytest.mark.parametrize("I, seed", [(0.5, 2), (1, 3), (2.5, 4)])
def test_match_branching_finds_a_planted_solution(I, seed):
    """Tables of one sign solution, some entries missing, lead back to it."""
    a, b = random_singlet(I, seed), random_singlet(I, seed + 30, values=(0.004, 0.009, -0.013))
    turn = np.linalg.eigh(a.g_n)[1]
    turn = turn @ np.diag([1, -1, 1]) @ turn.T                  # M O, O^T Q O: same levels
    truth = SpinHamiltonian.from_tensors(I, g_n=a.g_n @ turn, Q=turn.T @ a.Q @ turn,
                                         signs_known=True)
    b = SpinHamiltonian.from_tensors(I, g_n=b.g_n, Q=b.Q, signs_known=True)
    measured = []
    for B in fields(seed, 1.0, 2):
        entries = branching(truth, b, B)
        entries[0, -1] = NAN
        measured.append((B, entries))
    best, second = match_branching(a, b, measured)[:2]
    assert best.rms < 1e-10 < 1e-3 < second.rms
    for B in fields(seed + 1, 1.0, 3):                          # at fields it did not see
        assert branching(best.lower, best.upper, B) == pytest.approx(branching(truth, b, B),
                                                                     abs=1e-9)


# ---------------------------------------------------------------- turned ions, two routes

LOW = {"B20": 200.0, "B21": 80.0, "B22i": -60.0, "B40": -300.0, "B43": 120.0, "B44": -250.0,
       "B62": 90.0, "B65i": -40.0}


def turned_two_ways(ion, nucleus, level, R, **options):
    """(tensors of the turned crystal field, turned tensors of the crystal field)."""
    def solve(params):
        scheme = Hamiltonian(Ion(ion, basis="multiplet")).solve(params)
        return spin_hamiltonian(scheme, level, nucleus, **options)
    return solve(rotate(LOW, R)), solve(LOW).rotated(R)


@pytest.mark.parametrize("ion, nucleus, level", [("Er3+", "167Er", 0), ("Pr3+", "141Pr", 0),
                                                 ("Pr3+", "141Pr", (0, 1))])
@pytest.mark.parametrize("sign", [1, -1])
def test_rotated_tensors_are_those_of_the_rotated_field(ion, nucleus, level, sign):
    R = sign * random_rotation(5)
    solved, turned = turned_two_ways(ion, nucleus, level, R, gamma_inf=-80.0)

    def close(a, b):
        assert a == pytest.approx(b, abs=1e-7 * np.abs(a).max() + 1e-12)

    close(solved.Q, turned.Q)
    close(solved.g_n, turned.g_n)
    close(solved.quadratic, turned.quadratic)
    if solved.g is not None:
        for left, right in (("g", "g"), ("A", "g"), ("A", "A")):
            close(getattr(solved, left) @ getattr(solved, right).T,
                  getattr(turned, left) @ getattr(turned, right).T)
    for B in fields(3, 3.0, 8):
        want = solved.system().levels(B)
        assert turned.system().levels(B) == pytest.approx(want, abs=1e-8 * np.ptp(want))
    assert turned.signs_known and turned.residual is not None


@pytest.mark.parametrize("ion, nucleus", [("Er3+", "167Er"), ("Pr3+", "141Pr")])
def test_image_is_the_twofold_turn(ion, nucleus):
    axis = np.array([0.3, -0.5, 0.8])
    n = axis / np.linalg.norm(axis)
    R = 2 * np.outer(n, n) - np.eye(3)
    scheme = Hamiltonian(Ion(ion, basis="multiplet")).solve(LOW)
    turned = Hamiltonian(Ion(ion, basis="multiplet")).solve(rotate(LOW, R))
    a = spin_hamiltonian(scheme, 0, nucleus, gamma_inf=-80.0).image(3 * axis)
    b = spin_hamiltonian(turned, 0, nucleus, gamma_inf=-80.0)
    for B in fields(4, 0.5, 8):
        want = b.system().levels(B)
        assert a.system().levels(B) == pytest.approx(want, abs=1e-8 * np.ptp(want))
    assert a.image(axis).Q == pytest.approx(
        spin_hamiltonian(scheme, 0, nucleus, gamma_inf=-80.0).Q, abs=1e-12)


def test_rotated_refuses_and_keeps_the_flags():
    h = random_singlet(2.5, 1)
    with pytest.raises(ValueError, match="orthogonal"):
        h.rotated(2 * np.eye(3))
    with pytest.raises(ValueError, match="shape"):
        h.rotated([1, 0, 0])
    with pytest.raises(ValueError, match="axis"):
        h.image([0, 0, 0])
    assert not h.image([0, 0, 1]).signs_known and h.image([0, 0, 1]).residual is None
    known = SpinHamiltonian.from_tensors(2.5, Q=h.Q, signs_known=True)
    assert known.rotated(np.eye(3)).signs_known
