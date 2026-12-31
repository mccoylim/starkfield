"""Hole burning: printed hole patterns, closed forms of the rate equations, conservation, the area
sum rule and an independent integration."""
import tracemalloc

import numpy as np
import pytest
from scipy import constants as sc
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

from starkfield import HyperfineLines, library
from starkfield import _thick
from starkfield.holes import burn, hole_positions
from starkfield.optical import einstein_a, integrated_cross_section, oscillator_strength

MHz = 1e-3                                                                  # in GHz

# Pr3+:Y2SiO5, 3H4 - 1D2: M. Nilsson et al., arXiv:cond-mat/0408515. Splittings printed in Fig. 4;
# levels by ascending energy: ground +-5/2, +-3/2, +-1/2, excited +-1/2, +-3/2, +-5/2
PR_GROUND = np.array([0.0, 17.3, 27.5]) * MHz
PR_EXCITED = np.array([0.0, 4.6, 9.4]) * MHz
# Table 1 as printed: rows ground +-1/2, +-3/2, +-5/2, columns excited +-1/2, +-3/2, +-5/2
PR_PRINTED = np.array([[0.55, 0.38, 0.07], [0.40, 0.60, 0.01], [0.05, 0.02, 0.93]])
PR_TABLE = PR_PRINTED[::-1].T                                               # [upper, lower]
PR = (PR_GROUND, PR_EXCITED, PR_TABLE)

# 151Eu3+:Y2SiO5, 7F0 - 5D0: zero-field strengths measured by Lauritzen et al. as printed in
# Zambrini Cruzeiro et al., arXiv:1710.07591, Table II (exp), p. 8: rows ground +-1/2, +-3/2,
# +-5/2, columns excited +-1/2, +-3/2, +-5/2
EU_PRINTED = np.array([[0.03, 0.22, 0.75], [0.12, 0.68, 0.20], [0.85, 0.10, 0.05]])
EU_TABLE = EU_PRINTED[::-1].T


def eu_tensors():
    return [library.load(f"eu151-y2sio5-1-{level}-zambrini2017").spin_hamiltonian()
            for level in ("7f0", "5d0")]


def distinct(values, step=1e-9):
    return np.unique(np.round(np.array(values) / step))


# ---- positions -------------------------------------------------------------------------------

def test_nilsson_counts_of_sideholes_and_antiholes():
    # Sec. II.E: one burn frequency changes the absorption at 6 sidehole and 42 antihole places
    found = hole_positions(PR)
    holes = distinct([h.offset for h in found if h.kind == "hole"])
    anti = distinct([h.offset for h in found if h.kind == "antihole"])
    assert (len(holes) - 1, len(anti)) == (6, 42)
    assert len(distinct([h.offset for h in found])) == 1 + 48
    # the sideholes are the differences of the printed excited splittings
    np.testing.assert_allclose(holes * 1e-9, np.array([-9.4, -4.8, -4.6, 0, 4.6, 4.8, 9.4]) * MHz,
                               atol=1e-9)


def test_nilsson_figure_9():
    """Offsets READ FROM Fig. 9 (the measured spectrum, about 0.2 MHz), not printed. The pattern is
    symmetric, so the sign convention of its axis does not matter."""
    holes = [0, -4.65, 4.65, -9.45, 9.45]
    anti = [5.6, 10.3, 14.8, 17.3, 22.1, 26.8, 27.5, 32.2, 36.9,
            -5.5, -10.2, -12.7, -14.7, -17.3, -22.1, -22.9, -26.6, -27.5, -32.3, -36.9]
    found = hole_positions(PR)
    spectrum = burn(PR, [(0.0, 1e4)], width=0.05 * MHz)
    for kind, read, sign in (("hole", holes, -1), ("antihole", anti, 1)):
        places = np.array([h.offset for h in found if h.kind == kind]) / MHz
        for x in read:
            nearest = places[np.abs(places - x).argmin()]
            assert abs(nearest - x) < 0.4, (kind, x, nearest)
            # the figure shows features some 0.4 MHz wide: the largest one there has this sign
            window = spectrum.spectrum(np.linspace(x - 0.4, x + 0.4, 161) * MHz)
            largest = window[np.abs(window).argmax()]
            assert sign * largest > 0.005, (kind, x, largest)


def test_eu_holes_at_zero_field():
    """Levels from the library record, strengths from the printed table of the same paper."""
    ground, excited = (h.system().levels()[::2] for h in eu_tensors())
    # zero-field splittings: 75 and 102 MHz printed for 5D0 (Table III, p. 9); 34.54 for 7F0,
    # whose other one is 46.18 from the printed D and E (Table III prints 46.25)
    np.testing.assert_allclose(np.diff(ground) / MHz, [46.18, 34.54], atol=0.01)
    np.testing.assert_allclose(np.diff(excited) / MHz, [75, 102], atol=0.02)
    lines = (ground, excited, EU_TABLE)
    found = hole_positions(lines)
    assert len(distinct([h.offset for h in found if h.kind == "antihole"])) == 42
    result = burn(lines, [(0.0, 1e5)], width=0.01 * MHz)
    total = EU_TABLE.sum()
    assert total == pytest.approx(3.0)
    # every class empties the level it is burnt on; so each sidehole is as deep as its column, 1/3
    for h in found:
        if h.kind == "hole" and h.offset:
            assert result.spectrum(h.offset) == pytest.approx(-1 / 3, abs=1e-9)
    assert result.spectrum(0.0) == pytest.approx(-1, abs=1e-9)
    # and the class (i, j) puts beta_il / (1 - beta_ij) / 3 more ions into level l
    beta = EU_TABLE / EU_TABLE.sum(axis=1, keepdims=True)
    heights = {}                       # the classes that share an offset add up
    for h in found:
        if h.kind == "antihole":
            (i, j), (u, low) = h.burnt, h.read
            height = EU_TABLE[u, low] * beta[i, low] / (1 - beta[i, j]) / total
            key = round(h.offset / 1e-9)
            heights[key] = heights.get(key, 0) + height
    for key, height in heights.items():
        assert result.spectrum(key * 1e-9) == pytest.approx(height, abs=1e-9)


def test_eu_counts_in_a_field():
    # arXiv:1710.07591, p. 2: "31 holes and 930 anti-holes originating from the 36 classes"
    at = HyperfineLines.from_tensors(*eu_tensors()).at((0.3, 0.1, 0.2))
    found = hole_positions(at)
    assert len({h.burnt for h in found}) == 36
    assert len(distinct([h.offset for h in found if h.kind == "hole"])) == 31
    assert len(distinct([h.offset for h in found if h.kind == "antihole"])) == 930
    # two singlets without a dipole: the lines object and its table give the same result
    table = (at.lower_energies, at.upper_energies, at.strength())
    one, two = (burn(x, [(0.01, 3.0)], width=1e-4) for x in (at, table))
    x = np.linspace(-0.2, 0.2, 101)
    np.testing.assert_allclose(one.spectrum(x, 2e-3), two.spectrum(x, 2e-3), atol=1e-12)


# ---- the isolated peak of Nilsson et al. ------------------------------------------------------

def isolated_peak(dose):
    """Appendix A of cond-mat/0408515 (printed intervals and frequency, MHz): clean, empty the pit,
    burn back from 5/2. The doses of the first two steps are large."""
    steps = [([(-3 * MHz, 3 * MHz), (7.2 * MHz, 13.2 * MHz), (33.9 * MHz, 39.9 * MHz)], 1e4),
             ([(-3 * MHz, 12 * MHz)], 1e4),
             (36.9 * MHz, dose)]
    return burn(PR, steps, width=0.1 * MHz)


def test_nilsson_isolated_peak():
    result = isolated_peak(10.0)
    # the chosen ions (1/2g - 1/2e at 0) were all in 5/2g; the 5/2 - 5/2 line empties it with
    # exp(-rate x (1 - beta)), beta = 0.93 / 1.01 (Table 1); of 10 photons per ion this line gets
    # 0.93 / unit, the unit being what a lower state absorbs on average, all lines lit
    unit = PR_PRINTED.sum() / 3
    left = np.exp(-10 * 0.93 / unit * (1 - 0.93 / 1.01))
    back = (1 - left) * np.array([left * 0 + 0.01, 0.07]) / 0.08
    np.testing.assert_allclose(result.population(0, 2, 0.0), [left, *back], atol=1e-10)

    x = np.arange(-1.99, 11.99, 0.01) * MHz
    absorption = 1 + result.spectrum(x)
    peaks = np.array([0.0, 4.6, 9.4, 10.2]) * MHz          # 10.2: the ions that went to 3/2g
    away = np.all(np.abs(x[:, None] - peaks) > 0.06 * MHz, axis=1)
    assert np.abs(absorption[away]).max() < 1e-9           # nothing else in the pit
    heights = 1 + result.spectrum(peaks)
    # three transitions from 1/2g, on zero background, in the ratios of Table 1
    np.testing.assert_allclose(heights[:3] / heights[:3].sum(), PR_PRINTED[0], atol=1e-9)
    assert heights[0] == pytest.approx(0.55 * back[1] / (PR_PRINTED.sum() / 3), abs=1e-9)


# ---- rate equations ---------------------------------------------------------------------------

LAMBDA = ([0.0, 0.010], [0.0], [[0.6, 0.4]])               # two lower levels, one upper


def test_three_levels_weak_pumping():
    dose, rate_01, rate_10, time = 2.5, 30.0, 70.0, 0.02
    w = [0.3, 0.7]
    relaxation = [[0, rate_01], [rate_10, 0]]              # [to, from]
    result = burn(LAMBDA, [(0.0, dose, time)], width=1e-4, relaxation=relaxation, weights=w)
    # a lower state absorbs (0.6 + 0.4) / 2 = 0.5 on average, so the lines are 1.2 and 0.8
    # pumping of level 0 (beta = 0.6 back to it) against relaxation
    rate = dose / time * 1.2 * 0.4 + rate_10
    steady = rate_01 / (rate + rate_01)
    p0 = steady + (w[0] - steady) * np.exp(-(rate + rate_01) * time)
    np.testing.assert_allclose(result.population(0, 0, 0.0), [p0, 1 - p0], atol=1e-12)
    # the class of the other line: level 1 is pumped, beta = 0.4 back to it
    rate = dose / time * 0.8 * 0.6 + rate_01
    steady = rate_10 / (rate + rate_10)
    p1 = steady + (w[1] - steady) * np.exp(-(rate + rate_10) * time)
    np.testing.assert_allclose(result.population(0, 1, 0.0), [1 - p1, p1], atol=1e-12)


@pytest.mark.parametrize("photons", [0.3, 4.0, 200.0])
def test_three_levels_with_excited_state(photons):
    """Saturation and stimulated emission: p0 and the upper population pu of the pumped pair."""
    time, lifetime, beta = 3e-3, 1e-3, 0.6
    result = burn(LAMBDA, [(0.0, photons, time)], width=1e-4, lifetime=lifetime)
    r, gamma = photons * 1.2 / time, 1 / lifetime           # the line 0 <- 0 is 0.6 / 0.5
    m = np.array([[-r, r + beta * gamma], [r, -r - gamma]])
    root = np.sqrt((2 * r + gamma) ** 2 - 4 * r * gamma * (1 - beta))
    a, b = (-(2 * r + gamma) + root) / 2, (-(2 * r + gamma) - root) / 2
    state = (np.exp(a * time) * (m - b * np.eye(2)) - np.exp(b * time) * (m - a * np.eye(2))) @ [
        0.5, 0] / (a - b)
    p0 = state[0] + beta * state[1]                        # the excited ions then decay
    np.testing.assert_allclose(result.population(0, 0, 0.0), [p0, 1 - p0], atol=1e-10)


def test_against_solve_ivp():
    rng = np.random.default_rng(7)
    lower = np.array([0.0, 0.011, 0.029])
    upper = np.array([0.0, 0.006, 0.017])
    table = rng.random((3, 3))
    table /= table.sum(axis=1, keepdims=True)
    strength = table / table.sum(axis=0).mean()
    lifetime, weights = 2e-3, np.array([0.5, 0.2, 0.3])
    relaxation = 40 * rng.random((3, 3))
    np.fill_diagonal(relaxation, 0)
    # in one class: a line met by two burns at once, a scan, and a wait
    width = 4e-4
    centre = upper[1] - lower[0]                           # the line 1 <- 0 of the ions s = 0
    steps = [([centre, centre + 1e-4, upper[2] - lower[1]], 3.0, 1e-2),
             ([(upper[0] - lower[2] - 0.002, upper[0] - lower[2] + 0.001)], 40.0, 5e-3),
             (centre, 0.0, 2e-2)]
    result = burn((lower, upper, table), steps, width=width, lifetime=lifetime,
                  relaxation=relaxation, weights=weights)

    nu = upper[:, None] - lower[None, :]                   # the lines of the ions with s = 0
    kinetic = relaxation - np.diag(relaxation.sum(axis=0))

    def integrate(p, frequencies, photons, time):
        hits = np.zeros((3, 3))
        for f in frequencies:
            low, high = f if np.ndim(f) else (f - width / 2, f + width / 2)
            hits += (nu >= low) & (nu <= high)
        rates = photons / time * strength * hits

        def derivative(_, y):
            ground, excited = y[:3], y[3:]
            net = rates * (ground[None, :] - excited[:, None])          # upwards, [u, l]
            return np.r_[-net.sum(0) + table.T @ excited / lifetime + kinetic @ ground,
                         net.sum(1) - excited / lifetime]

        y = solve_ivp(derivative, (0, time), p, method="Radau", rtol=1e-11,
                      atol=1e-13).y[:, -1]
        return y

    p = np.r_[weights, 0, 0, 0]                            # excited ions stay between steps
    for frequencies, photons, time in steps:
        p = integrate(p, frequencies if isinstance(frequencies, list) else [frequencies],
                      photons, time)
    np.testing.assert_allclose(result.population(1, 0, centre), p[:3] + table.T @ p[3:], atol=1e-8)
    far = np.r_[weights, 0, 0, 0]
    for _, _, time in steps:                               # ions that no burn meets only relax
        far = integrate(far, [], 0.0, time)
    far = far[:3]
    np.testing.assert_allclose(result.background, far, atol=1e-8)
    assert result.spectrum(1.0) == pytest.approx(
        strength.sum(0) @ (far - weights) / (strength.sum(0) @ weights), abs=1e-8)


def test_pump_light_and_decay_are_separate():
    """Lines of a LinesAtField: pumped with the strength of one polarisation, decaying by all."""
    from starkfield.hyperfine import SpinHamiltonian
    ground = SpinHamiltonian.from_tensors(0, g=np.diag([-2.361, -2.361, -0.915]), signs_known=True)
    excited = SpinHamiltonian.from_tensors(0, g=np.diag([-0.28, -0.28, -1.13]), signs_known=True)
    ed = np.zeros((3, 2, 2), complex)
    ed[0] = 0.9j * np.array([[0, 1], [1, 0]])                  # other strengths along x
    ed[2] = np.eye(2)
    at = HyperfineLines.from_tensors(ground, excited, ed=1e-11 * ed).at((0.2, 0, 0.2))
    pi = at.strength("pi")
    strength, beta = pi / pi.sum(axis=0).mean(), at.branching()
    assert np.abs(at.branching(pol="pi") - beta).max() > 0.01
    dose = 1.7
    f = at.frequency
    result = burn(at, [(float(f[0, 1]), dose)], width=1e-5, pol="pi")
    p1 = 0.5 * np.exp(-dose * strength[0, 1] * (1 - beta[0, 1]))
    np.testing.assert_allclose(result.population(0, 1, f[0, 1]), [1 - p1, p1], atol=1e-10)


def test_conservation_and_bounds():
    rng = np.random.default_rng(3)
    table = rng.random((3, 4))
    table /= table.sum(axis=1, keepdims=True)
    lines = (np.sort(rng.random(4)) * 0.1, np.sort(rng.random(3)) * 0.1, table)
    steps = [([0.01, 0.02, (0.03, 0.05)], 7.0, 0.1), (0.02, 1e6, 0.1), (-0.04, 0.2, 0.1)]
    for lifetime in (None, 1e-4):
        result = burn(lines, steps, width=1e-3, lifetime=lifetime)
        assert len(result.shifts) > 20
        np.testing.assert_allclose(result.populations.sum(axis=1), 1, atol=1e-12)
        assert result.populations.min() >= 0 and result.populations.max() <= 1
        np.testing.assert_allclose(result.background, 0.25)


@pytest.mark.parametrize("lifetime", [None, 1e-4])
def test_long_pumping_empties_what_has_somewhere_else_to_go(lifetime):
    table = np.array([[0.5, 0.3, 0.2]])
    lines = ([0.0, 0.010, 0.025], [0.0], table)
    frequencies = [-0.0, -0.010]                           # the ions s = 0: levels 0 and 1
    result = burn(lines, [(frequencies, 1e6, 1.0)], width=1e-4, lifetime=lifetime)
    np.testing.assert_allclose(result.population(0, 0, 0.0), [0, 0, 1], atol=1e-9)
    # a closed line (the upper level decays to the pumped level only) burns nothing
    closed = ([0.0, 0.010], [0.0, 0.003], [[1.0, 0.0], [0.5, 0.5]])
    result = burn(closed, [(0.0, 1e6, 1.0)], width=1e-4, lifetime=lifetime)
    np.testing.assert_allclose(result.population(0, 0, 0.0), [0.5, 0.5], atol=1e-9)


@pytest.mark.parametrize("lifetime", [None, 1e-4])
def test_a_two_level_ion_cannot_be_pumped(lifetime):
    result = burn(([0.0], [0.0], [[1.0]]), [(0.0, 50.0, 1e-3)], width=1e-4, lifetime=lifetime)
    np.testing.assert_allclose(result.populations, 1)
    assert np.abs(result.spectrum(np.linspace(-1e-3, 1e-3, 21))).max() < 1e-12


def test_holes_fill_by_relaxation():
    relaxation = np.full((3, 3), 5.0) - 5 * np.eye(3)
    steps = [(0.0, 100.0, 1e-3), (0.0, 0.0, 0.1)]
    short = burn(PR, steps[:1], width=1e-4, relaxation=relaxation)
    late = burn(PR, steps, width=1e-4, relaxation=relaxation)
    # equal rates between all levels: every difference from 1/3 decays as exp(-3 rate t)
    np.testing.assert_allclose(late.spectrum(0.0), short.spectrum(0.0) * np.exp(-1.5), rtol=1e-10)


# ---- the spectrum -------------------------------------------------------------------------------

@pytest.mark.parametrize("table", [EU_TABLE, [[0.9, 0.05, 0.05], [0.6, 0.3, 0.1],
                                              [0.5, 0.1, 0.4]]])
def test_area_sum_rule(table):
    """The area of the change is sum_classes width sum_l S_l (p_l - 1/3) / sum_l S_l / 3, S_l the
    total strength of the lines from level l; here with the closed form of every class."""
    table = np.array(table)
    width, dose = 0.05 * MHz, 2.0
    result = burn((PR_GROUND, PR_EXCITED, table), [(0.0, dose)], width=width)
    strength = table / table.sum(axis=0).mean()
    beta = table / table.sum(axis=1, keepdims=True)
    total = strength.sum(axis=0)
    area = 0.0
    for i in range(3):
        for j in range(3):                                 # the class burnt on the line i <- j
            lost = (1 - np.exp(-dose * strength[i, j] * (1 - beta[i, j]))) / 3
            change = lost * beta[i] / (1 - beta[i, j])
            change[j] = -lost
            area += width * (total @ change) / (total.sum() / 3)
    x = np.arange(-45, 45, 0.002) * MHz
    for shape, probe, tolerance in (("gaussian", 0.03 * MHz, 1e-6), ("gaussian", 0.0, 1e-3)):
        numeric = result.spectrum(x, probe, shape).sum() * 0.002 * MHz
        assert numeric == pytest.approx(area, abs=tolerance * width)
    if np.ptp(total) < 1e-12:                   # all columns equal: absorption is only moved
        assert abs(area) < 1e-12 * width
    else:
        assert abs(area) > 0.01 * width


def test_line_shape_of_the_read_out():
    burnt, probe = 0.08 * MHz, 0.05 * MHz
    result = burn(PR, [(0.0, 1e4)], width=burnt)
    from math import atan, erf, log, pi, sqrt
    assert result.spectrum(0.0) == pytest.approx(-1, abs=1e-9)
    assert result.spectrum(0.0, probe) == pytest.approx(-erf(sqrt(log(2)) * burnt / probe),
                                                        abs=1e-9)
    # a Lorentzian has wings: the other features reach the hole, up to 1e-2 here
    assert result.spectrum(0.0, probe, "lorentzian") == pytest.approx(
        -2 / pi * atan(burnt / probe), abs=1e-2)
    assert result.spectrum([[0.0, 1.0]]).shape == (1, 2)
    assert "exact for the levels given" in repr(result)


@pytest.mark.parametrize("ratio", [1e12, 1e15, 1e18, 1e300])
def test_time_far_beyond_the_lifetime(ratio):
    """The excited level then holds nothing, so the result is that without it."""
    got = burn(LAMBDA, [(0.0, 2.0, ratio * 1e-3)], width=1e-4, lifetime=1e-3)
    expected = burn(LAMBDA, [(0.0, 2.0)], width=1e-4)
    np.testing.assert_allclose(got.populations, expected.populations, atol=2 / ratio + 1e-12)


@pytest.mark.parametrize("lifetime", [None, 1e-3])
@pytest.mark.parametrize("dose", [1e20, 1e100, 1e300])
def test_huge_doses_empty_the_level(dose, lifetime):
    result = burn(LAMBDA, [(0.0, dose, 1.0)], width=1e-4, lifetime=lifetime)
    np.testing.assert_allclose(result.population(0, 0, 0.0), [0, 1], atol=1e-12)


@pytest.mark.parametrize("fast", [1e9, 1e15, 1e300])
def test_fast_and_slow_rates_together(fast):
    """Two levels that exchange fast lose together, at half the slow rate of one of them."""
    three = ([0.0, 0.010, 0.030], [0.0], [[0.5, 0.3, 0.2]])
    rates = [[0, fast, 0], [fast, 0, 0], [1.0, 0, 0]]                     # [to, from]
    result = burn(three, [(0.0, 0.0, 1.0)], width=1e-4, relaxation=rates, weights=[1, 0, 0])
    stay = np.exp(-0.5)
    np.testing.assert_allclose(result.background, [stay / 2, stay / 2, 1 - stay],
                               atol=2 / fast + 1e-12)


@pytest.mark.parametrize("change, words", [
    (dict(lines=(PR_GROUND, PR_EXCITED, PR_TABLE * [[1], [0], [1]])), "all zero"),
    (dict(lines=(PR_GROUND, PR_EXCITED, -PR_TABLE)), "none negative"),
    (dict(lines=(PR_GROUND, PR_EXCITED[:2], PR_TABLE)), "shape"),
    (dict(lines=PR_TABLE[:2]), "lines is"),
    (dict(steps=(0.0, 1.0)), "steps is a list"),
    (dict(steps=[(0.0, -1.0)]), "photons"),
    (dict(steps=[([(0.1, 0.0)], 1.0)]), "low below high"),
    (dict(width=None), "width"),
    (dict(width=-1e-4), "width"),
    (dict(lifetime=0.0), "lifetime"),
    (dict(lifetime=1e-4), "needs its time"),
    (dict(relaxation=np.ones((3, 3))), "relaxation|needs its time"),
    (dict(steps=[(0.0, 1.0, 1.0)], relaxation=np.ones((3, 3))), "diagonal"),
    (dict(weights=[1, -1, 1]), "weights"),
    (dict(pol="pi"), "LinesAtField"),
])
def test_refusals(change, words):
    call = dict(lines=PR, steps=[(0.0, 1.0)], width=1e-4) | change
    with pytest.raises(ValueError, match=words):
        burn(**call)


def test_refusals_of_the_spectrum():
    result = burn(PR, [(0.0, 1.0)], width=1e-4)
    with pytest.raises(ValueError, match="width"):
        result.spectrum(0.0, -1e-3)
    with pytest.raises(ValueError, match="shape"):
        result.spectrum(0.0, 1e-3, "square")


# ---- degenerate pairs -------------------------------------------------------------------------

def eu_at(field):
    return HyperfineLines.from_tensors(*eu_tensors()).at(field)


def as_levels(at):
    """The pairs of zero field entered as three levels: a level-to-level line has the strength that
    one lower state has on both upper states together."""
    by_lower = at.strength().reshape(3, 2, 3, 2).sum(axis=1)           # [U, L, state of L]
    np.testing.assert_allclose(by_lower[..., 0], by_lower[..., 1], rtol=1e-9)
    return at.lower_energies[::2], at.upper_energies[::2], by_lower[..., 0]


@pytest.mark.parametrize("lifetime", [None, 2e-3])
def test_pairs_as_six_states_or_as_three_levels(lifetime):
    at = eu_at((0.0, 0.0, 0.0))
    step = (float(at.frequency[0, 0]), 0.5) + (() if lifetime is None else (5e-3,))
    six, three = (burn(x, [step], width=1e-4, lifetime=lifetime) for x in (at, as_levels(at)))
    x = step[0] + np.array([h.offset for h in hole_positions(as_levels(at))])
    np.testing.assert_allclose(six.spectrum(x), three.spectrum(x), atol=1e-9)
    assert np.abs(three.spectrum(x)).max() > 0.05


def test_the_dose_does_not_jump_on_leaving_zero_field():
    zero, small = (burn(eu_at(field), [(0.0, 0.5)], width=1e-4)
                   for field in ((0.0, 0.0, 0.0), (6e-7, 0.0, 8e-7)))
    x = np.linspace(-2e-5, 2e-5, 5)
    np.testing.assert_allclose(small.spectrum(x, 1e-5), zero.spectrum(x, 1e-5), atol=1e-6)


# ---- tables -----------------------------------------------------------------------------------

def test_a_table_of_any_scale_is_taken():
    first = burn(PR, [(0.0, 3.0)], width=1e-4)
    again = burn((PR_GROUND, PR_EXCITED, 7 * first.strength), [(0.0, 3.0)], width=1e-4)
    x = np.linspace(-0.05, 0.05, 201)
    np.testing.assert_allclose(again.spectrum(x), first.spectrum(x), atol=1e-12)


def test_absorption_follows_the_table_and_decay_its_rows():
    table = np.array([[0.6, 0.4], [0.6, 2.4]])          # the second upper level absorbs more
    result = burn(([0.0, 0.010], [0.0, 0.003], table), [(0.0, 2.0)], width=1e-4)
    # this class is met by the line 0 <- 0 alone, strength 0.6 / ((1.2 + 2.8) / 2), branching 0.6
    assert result.population(0, 0, 0.0)[0] == pytest.approx(0.5 * np.exp(-2 * 0.3 * 0.4))
    for x in (0.0, -0.007, 0.003, -0.010):
        p = np.array([[result.population(u, low, x)[low] for low in (0, 1)] for u in (0, 1)])
        assert result.spectrum(x) == pytest.approx((table * p).sum() / (table.sum() / 2) - 1,
                                                   abs=1e-12)


def test_repr_shows_the_axes_of_the_table():
    result = burn(([0.0, 0.010], [0.0], [[0.5, 0.5]]), [(0.0, 1.0)], width=1e-4)
    assert "[upper, lower] = (1, 2)" in repr(result)


# ---- what the words claim ---------------------------------------------------------------------

def test_a_scanned_burn_is_many_fast_sweeps_not_one_slow_one():
    lines = ([0.0, 0.030], [0.0], [[0.5, 0.5]])
    edges = np.linspace(-0.05, 0.05, 11)

    def swept(sweeps):
        one = [((low, high), 5.0 / sweeps) for low, high in zip(edges[:-1], edges[1:])]
        return burn(lines, one * sweeps).population(0, 0, 0.015)[0]

    scan = burn(lines, [((-0.05, 0.05), 5.0)]).population(0, 0, 0.015)[0]
    assert scan == pytest.approx(0.5, abs=1e-12)            # both lines lit all the time
    assert swept(100) == pytest.approx(scan, abs=0.02)
    # one sweep up meets the line from level 1 first, then the line from level 0
    first = 0.5 * np.exp(-2.5)
    assert swept(1) == pytest.approx((1 - first) * np.exp(-2.5), abs=1e-12)      # 0.079


def test_an_antihole_position_can_lose():
    # the lines 0 <- 0 and 1 <- 1 of one ion coincide: the burn empties both lower levels
    lines = ([0.0, 0.010, 0.100], [0.0, 0.010], [[0.5, 0.1, 0.4], [0.1, 0.5, 0.4]])
    assert any(h.kind == "antihole" and h.offset == 0 and h.burnt == (0, 0) and h.read == (1, 1)
               for h in hole_positions(lines))
    result = burn(lines, [(0.0, 10.0)], width=1e-4)
    assert result.population(1, 1, 0.0)[1] < 0.1


def test_photons_from_the_intensity_of_the_light():
    """The formula at ``steps`` of burn, f of the whole transition, against the rate B rho(nu) of
    the one line that the burn meets."""
    nu, intensity, width, time = 17000.0, 1e-3, 2e6, 1e-3        # cm^-1, W/cm^2, Hz, s
    s_ed = np.array([3e-20, 2e-20])                              # cm^2, the two lines
    f = oscillator_strength(nu, s_ed)[0]
    hertz = nu * 100 * sc.c
    photons = (time * intensity / (sc.h * hertz)
               * integrated_cross_section(f.sum() / 2) * 100 * sc.c / width)
    b = sc.c**3 * einstein_a(nu, s_ed[0])[0] / (8 * np.pi * sc.h * hertz**3)
    rate = b * intensity * 1e4 / (sc.c * width)                  # of the line from level 0
    result = burn(([0.0, 0.010], [0.0], [f]), [(0.0, photons)], width=1e-4)
    left = 0.5 * np.exp(-rate * time * (1 - 0.6))
    assert result.population(0, 0, 0.0)[0] == pytest.approx(left, rel=1e-6)
    assert 0.01 < left < 0.4


# ---- the unit of photons ----------------------------------------------------------------------

#: A direction in which the strongest line of Eu jumped by 2 when a pair split by more than 1 kHz.
EU_JUMP = np.array([0.727, -0.645, 0.234]) / np.linalg.norm([0.727, -0.645, 0.234])


def test_the_same_light_below_and_above_1_khz_of_splitting():
    below, above = eu_at(1.2e-4 * EU_JUMP), eu_at(1.3e-4 * EU_JUMP)
    assert np.diff(below.upper_energies)[0] < 1e-6 < np.diff(above.upper_energies)[0]
    one, two = (burn(at, [(0.0, 0.5)], width=1e-4).spectrum(0.0, 5e-5) for at in (below, above))
    assert one == pytest.approx(two, abs=1e-4)


def pr_at(field):
    return HyperfineLines.from_tensors(*[
        library.load(f"pr141-la2wo43-{level}-lovric2011").spin_hamiltonian()
        for level in ("3h4", "1d2")]).at(field)


def nd_lines():
    """Nd3+:YVO4 doublets with dipole matrices that differ along x and z."""
    from starkfield.hyperfine import SpinHamiltonian
    ground = SpinHamiltonian.from_tensors(0, g=np.diag([-2.361, -2.361, -0.915]), signs_known=True)
    excited = SpinHamiltonian.from_tensors(0, g=np.diag([-0.28, -0.28, -1.13]), signs_known=True)
    ed = np.zeros((3, 2, 2), complex)
    ed[0] = 0.9j * np.array([[0, 1], [1, 0]])
    ed[2] = np.eye(2)
    return HyperfineLines.from_tensors(ground, excited, ed=1e-11 * ed)


@pytest.mark.parametrize("at, pol, direction", [
    (eu_at, "isotropic", EU_JUMP),
    (pr_at, "isotropic", (-0.424, 0.389, 0.818)),
    (lambda field: nd_lines().at(field), "pi", (0.6, 0.0, 0.8)),
])
def test_the_unit_of_photons_does_not_depend_on_the_field(at, pol, direction):
    direction = np.asarray(direction) / np.linalg.norm(direction)
    units = []
    for field in (0.0, 9e-5, 1.1e-4, 1.3e-4, 0.1, 1.0):
        lines = at(field * direction)
        result = burn(lines, [(0.0, 1.0)], width=1e-4, pol=pol)
        units.append(lines.strength(pol).max() / result.strength.max())
        assert result.strength.sum(axis=0).mean() == pytest.approx(1)
    np.testing.assert_allclose(units, units[0], rtol=1e-9)


def test_the_unit_drops_out_of_the_spectrum():
    result = burn(PR, [(0.0, 3.0)], width=1e-4)
    x = np.linspace(-0.05, 0.05, 101)
    before = result.spectrum(x, 1e-4)
    result.strength *= 3
    np.testing.assert_allclose(result.spectrum(x, 1e-4), before, atol=1e-13)


# ---- what else the words claim ----------------------------------------------------------------

def test_a_pair_beside_a_singlet_is_entered_as_its_states():
    states = ([0.0, 0.010, 0.010], [0.0], [[0.5, 0.25, 0.25]])
    result = burn(states, [(0.0, 2.0)], width=1e-4)
    # per state the unit is 1/3, so the singlet's line has strength 1.5 and half comes back
    assert result.population(0, 0, 0.0)[0] == pytest.approx(np.exp(-2 * 1.5 * 0.5) / 3)
    levels = burn(([0.0, 0.010], [0.0], [[0.5, 0.25]]), [(0.0, 2.0)], width=1e-4, weights=[1, 2])
    assert abs(levels.spectrum(-0.010) - result.spectrum(-0.010)) > 0.02


def test_with_lifetime_the_upper_levels_count_too():
    # two lower pairs and an upper singlet: the excited ion emits to four states, not two
    states = ([0.0, 0.0, 0.010, 0.010], [0.0], [[0.3, 0.3, 0.2, 0.2]])
    levels = ([0.0, 0.010], [0.0], [[0.3, 0.2]])

    def singlet_like(lines, *step, **more):
        return burn(lines, [(0.0, *step)], width=1e-4, **more).spectrum(0.0)

    assert singlet_like(states, 3.0) == pytest.approx(singlet_like(levels, 3.0), abs=1e-12)
    difference = (singlet_like(states, 50.0, 0.01, lifetime=1e-3)
                  - singlet_like(levels, 50.0, 0.01, lifetime=1e-3))
    assert abs(difference) > 0.01


@pytest.mark.parametrize("steps, printed", [(1, 0.079), (61, 0.317)])
def test_a_slow_sweep_with_lifetime_in_steps(steps, printed):
    """A laser of 0.1 MHz swept over 6 MHz in 0.1 s: each ion is lit for the time of one step.
    The line from level 1 of this ion lies outside the range."""
    dose, total, tau = 5.0, 0.1, 1e-3                   # photons on the line 0 <- 0, s, s
    time = total / steps
    edges = np.linspace(-0.003, 0.003, steps + 1)
    sweep = [((low, high), dose * 0.5 / 0.6, time) for low, high in zip(edges[:-1], edges[1:])]
    result = burn(([0.0, 0.010], [0.0], [[0.6, 0.4]]), sweep, lifetime=tau)

    def rates(t, p):
        pumped = dose / time * (p[0] - p[2])
        return [-pumped + 0.6 * p[2] / tau, 0.4 * p[2] / tau, pumped - p[2] / tau]

    p = solve_ivp(rates, (0, time), [0.5, 0.5, 0.0], rtol=1e-10, atol=1e-13).y[:, -1]
    left = result.population(0, 0, 0.0)[0]
    assert left == pytest.approx(p[0] + 0.6 * p[2], abs=1e-8)        # the excited ions decay
    assert left == pytest.approx(printed, abs=1e-3)


def test_weights_on_levels_without_absorption_are_refused():
    lines = ([0.0, 0.01], [0.0, 0.003], [[1.0, 0.0], [1.0, 0.0]])    # nothing from lower level 1
    dark = burn(lines, [(0.0, 5.0)], width=1e-4, weights=[0, 1])
    with pytest.raises(ValueError, match="no absorption before burning"):
        dark.spectrum([0.0, 0.01])
    bright = burn(lines, [(0.0, 5.0)], width=1e-4, weights=[1, 1])
    assert np.all(np.isfinite(bright.spectrum([0.0, 0.01])))


# ---- a line of finite width, and a crystal that absorbs the burning light ----------------------

#: A sequence with scans, single frequencies, a wait, over lines that share burn frequencies.
MIXED = [([(-0.012, 0.004), 0.017], 3.0, 1e-3), (0.0046, 8.0, 2e-3), (0.0, 0.0, 5e-3)]


@pytest.mark.parametrize("how", [dict(), dict(lifetime=2e-4),
                                 dict(relaxation=np.full((3, 3), 40.0) - 40 * np.eye(3))])
def test_thin_crystal_and_broad_line_give_the_thin_result(how):
    x = np.linspace(-0.06, 0.06, 601) + 1.3e-7          # off the edges of the classes, where
                                                        # a probe of no width reads a jump
    plain = burn(PR, MIXED, width=1e-3, **how)
    for other in (dict(depth=1e-10, slices=3), dict(depth=0), dict(line=(0.3, 1e7)),
                  dict(line=(-2.0, 1e7, "lorentzian")), dict(line=(0.0, 1e7), depth=1e-10)):
        same = burn(PR, MIXED, width=1e-3, **how, **other)
        for probe in (0.0, 5e-4):
            np.testing.assert_allclose(same.spectrum(x, probe), plain.spectrum(x, probe),
                                       atol=1e-8)


#: Two lower levels 1 GHz apart, one upper: the line from level 0 is pumped, all ions start there,
#: the other level is dark for this light. Exactly a two-level absorber with no way back.
AWAY = ([0.0, 1.0], [0.0], [[0.6, 0.4]])


def frantz_nodvik(depth, dose):
    """A slab that the light pumps away (the equations of L. M. Frantz and J. S. Nodvik,
    J. Appl. Phys. 34, 2346 (1963), solved here directly). With x = dose x (1 - beta) on the line,
    the remaining population at optical depth u is 1 / (1 + (e^x - 1) e^-u); returns (optical
    depth left, transmitted fraction of the photons)."""
    left = np.log1p(np.exp(-dose) * np.expm1(depth))
    out = np.log1p(np.expm1(dose) * np.exp(-depth))
    return left, out / dose


@pytest.mark.parametrize("lifetime", [None, 1e-4])
@pytest.mark.parametrize("x", [1.0, 5.0, 9.0])
def test_pumping_away_through_a_thick_crystal(x, lifetime):
    """The burn in time and depth against the closed solution. The line strength is 1.2 in the
    unit of photons and 0.6 comes back, so x = photons x 1.2 x 0.4."""
    depth, photons = 6.0, x / 0.48
    # with a lifetime 1e7 times shorter than the burn nothing saturates
    step = (0.0, photons) + (() if lifetime is None else (1e3,))
    got = burn(AWAY, [step], width=1e-4, lifetime=lifetime, weights=[1, 0], depth=depth,
               slices=40, tolerance=1e-5)
    left, out = frantz_nodvik(depth, x)
    assert got.absorption(0.0)[0] == pytest.approx(depth)
    assert got.absorption(0.0)[1] == pytest.approx(left, abs=3e-3)
    np.testing.assert_allclose(got.transmission[0][:, 2], out, rtol=2e-3)
    rows = got.transmission[0]                            # the burn, cut into pieces
    np.testing.assert_allclose(np.r_[rows[:, 0], rows[-1, 1]],
                               np.linspace(-5e-5, 5e-5, len(rows) + 1), atol=1e-12)
    # every slice: the mean of the closed form over it
    edges = np.linspace(0, depth, 41)
    primitive = np.log(np.exp(edges) + np.expm1(x))
    mean = np.diff(primitive) / np.diff(edges)
    mine = np.flatnonzero(np.abs(got.shifts.mean(axis=1)) < 5e-5)     # the class at s = 0
    np.testing.assert_allclose(got.by_slice[:, mine, 0], mean[:, None] * np.ones(len(mine)),
                               atol=3e-3)


@pytest.mark.parametrize("slices", [1, 3])
def test_one_absorber_at_a_frequency_is_exact_with_any_number_of_slices(slices):
    """The column of a slice then obeys a closed equation: d(ions left) = -(photons in - out)."""
    got = burn(AWAY, [(0.0, 5.0 / 0.48)], width=1e-4, weights=[1, 0], depth=6, slices=slices,
               tolerance=1e-6)
    assert got.absorption(0.0)[1] == pytest.approx(frantz_nodvik(6.0, 5.0)[0], abs=1e-4)


#: Lower levels 2 MHz apart, upper 1 MHz, and a scan over 5 MHz: ions with two of their lines in
#: it are lit by light that the crystal weakens differently.
COUPLED = (np.array([0.0, 2.0]) * MHz, np.array([0.0, 1.0]) * MHz, [[0.7, 0.3], [0.2, 0.8]])
SCAN = (-2 * MHz, 3 * MHz)


def test_slices_converge_as_their_square_and_the_estimate_says_so():
    def run(slices):
        return burn(COUPLED, [([SCAN], 20.0)], depth=6.0, slices=slices, resolution=0.25 * MHz,
                    tolerance=1e-6)

    x = np.arange(-1.875, 3.0, 0.25) * MHz
    fine = run(160).absorption(x)[1]
    (coarse, _), (middle, estimate) = [(np.abs(r.absorption(x)[1] - fine).max(), r.error)
                                       for r in (run(5), run(10))]
    assert coarse / middle == pytest.approx(4, rel=0.2)
    # the estimate compares 10 slices with 5 (and other pieces): the size of the error, not less
    assert middle / 6 < estimate < 10 * middle / 6
    assert burn(AWAY, [(0.0, 1.0)], width=1e-4, depth=1, slices=1).error is None


@pytest.mark.parametrize("dose", [2.0, 20.0, 2000.0])
def test_photons_are_conserved_in_the_crystal(dose):
    """Photons that the light loses = photons that the ions took. Pumped away, each ion that has
    moved took 1 / (1 - beta) = 2.5 of them."""
    depth, slices = 8.0, 24
    got = burn(AWAY, [(0.0, dose)], width=1e-4, weights=[1, 0], depth=depth, slices=slices)
    band = got.transmission[0]
    lost = dose * np.sum((band[:, 1] - band[:, 0]) * (1 - band[:, 2]))
    ions = depth / slices / 1.2                  # per slice and GHz: depth / (strength x slices)
    moved = sum(ions * np.sum(np.diff(got.shifts)[:, 0] * (1 - p[:, 0])) for p in got.by_slice)
    assert lost == pytest.approx(2.5 * moved, rel=2e-3)


def brute_force(lower, upper, table, band, photons, depth, step, lifetimes=None, nodes=81):
    """The same physics on grids: ions at shifts s spaced by ``step`` (splittings multiples of
    it), light at frequencies s + nu, the crystal as ``nodes`` planes, the light by the trapezoid
    rule between them, time by solve_ivp. Returns (frequencies, optical depth after)."""
    lower, upper, table = (np.asarray(a, float) for a in (lower, upper, table))
    strength = table / table.sum(axis=0).mean()
    beta = table / table.sum(axis=1, keepdims=True)
    offset = np.rint((upper[:, None] - lower[None, :]) / step).astype(int)       # [u, l]
    lit = np.arange(int(round((band[1] - band[0]) / step)))                      # light cells
    cells = np.arange(lit[0] - offset.max(), lit[-1] - offset.min() + 1)         # ion cells
    nl, nu_ = len(lower), len(upper)
    first = int(cells[0])
    at = cells[:, None, None] + offset                                           # [s, u, l]
    in_band = (at >= 0) & (at < len(lit))
    norm = strength.sum(axis=0) @ np.full(nl, 1 / nl)

    def derivative(_, y):
        state = y.reshape(nodes, len(cells), -1)
        p = state[:, :, :nl]
        excited = state[:, :, nl:] if lifetimes is not None else np.zeros((nodes, len(cells), nu_))
        difference = p[:, :, None, :] - excited[:, :, :, None]                   # [z, s, u, l]
        alpha = np.zeros((nodes, len(lit)))
        for u, low in np.ndindex(nu_, nl):
            where = lit - offset[u, low] - first
            alpha += strength[u, low] * difference[:, where, u, low]
        alpha *= depth / norm
        inner = 0.5 * (alpha[1:] + alpha[:-1]) / (nodes - 1)
        light = np.exp(-np.vstack([np.zeros(len(lit)), np.cumsum(inner, axis=0)]))   # [z, nu]
        flux = np.where(in_band, light[:, np.clip(at, 0, len(lit) - 1)], 0.0)        # [z, s, u, l]
        net = photons * strength * flux * difference                             # [z, s, u, l]
        if lifetimes is None:
            d = np.einsum("zsul,um->zsm", net, beta) - net.sum(axis=2)
            return d.ravel()
        d_lower = -net.sum(axis=2) + np.einsum("zsu,um->zsm", excited, beta) * lifetimes
        d_upper = net.sum(axis=3) - excited * lifetimes
        return np.concatenate([d_lower, d_upper], axis=2).ravel()

    size = nl + (nu_ if lifetimes is not None else 0)
    y0 = np.zeros((nodes, len(cells), size))
    y0[:, :, :nl] = 1 / nl
    y = solve_ivp(derivative, (0, 1), y0.ravel(), method="RK45", rtol=1e-7,
                  atol=1e-9).y[:, -1].reshape(nodes, len(cells), size)
    p = y[:, :, :nl]
    if lifetimes is not None:
        p = p + y[:, :, nl:] @ beta
    mean = (0.5 * (p[1:] + p[:-1])).mean(axis=0)                                 # [s, l]
    nu = band[0] + (lit + 0.5) * step
    after = sum(strength[u, low] * mean[lit - offset[u, low] - first, low]
                for u, low in np.ndindex(nu_, nl))
    return nu, depth * after / norm


@pytest.mark.parametrize("lifetime", [None, 0.05])
def test_thick_crystal_with_coupled_frequencies_against_brute_force(lifetime):
    """Splittings 2 and 1 MHz, so grids of 0.25 MHz hold the exact structure."""
    photons, depth, step = 20.0, 4.0, 0.25 * MHz
    burn_step = ([SCAN], photons) if lifetime is None else ([SCAN], photons, 1.0)
    nu, expected = brute_force(*COUPLED, SCAN, photons, depth, step,
                               None if lifetime is None else 1.0 / lifetime)
    got = burn(COUPLED, [burn_step], lifetime=lifetime, depth=depth, slices=40, resolution=step)
    after = got.absorption(nu)[1]
    assert np.ptp(expected) > 1.0 and expected.min() < 0.7 * depth           # a real structure
    np.testing.assert_allclose(after, expected, atol=4e-3)
    # the pieces are cut where the ends of the burn reappear on the other lines: any width does
    for resolution in (None, 2 * MHz):
        other = burn(COUPLED, [burn_step], lifetime=lifetime, depth=depth, resolution=resolution)
        np.testing.assert_allclose(other.absorption(nu)[1], expected, atol=4e-3)


@pytest.mark.parametrize("depth, steps_of_half", [(0.5, 3), (3.0, 3), (8.0, 2), (14.0, 2)])
def test_a_hole_is_shallower_and_narrower_in_a_thicker_crystal(depth, steps_of_half):
    """Light of 1, 2 and 3 units in three nested ranges (a stepped profile), pumped away: each
    frequency by itself follows the closed solution."""
    steps = [([(-3 * MHz, 3 * MHz), (-2 * MHz, 2 * MHz), (-1 * MHz, 1 * MHz)], 2.0 / 0.48)]
    got = burn(AWAY, steps, weights=[1, 0], depth=depth, slices=40, tolerance=1e-4)
    at = np.array([0.0, 1.5, 2.5]) * MHz
    exact = frantz_nodvik(depth, np.array([6.0, 4.0, 2.0]))[0]
    np.testing.assert_allclose(got.absorption(at)[1], exact, atol=4e-3)
    hole = 1 - got.absorption(at)[1] / depth
    # saturated in a thin crystal, all three ranges show more than half of the depth at the
    # centre; in a thick one the hole is as deep as the photons, and the weakest range drops out
    assert np.sum(hole >= 0.5 * hole[0]) == steps_of_half
    assert hole[0] == pytest.approx(min(1, 6 / depth), rel=0.1 if depth != 3 else 0.6)


@pytest.mark.parametrize("saturation", [2.0, 20.0])
def test_steady_burning_against_relaxation_through_a_crystal(saturation):
    """The pumped ions come back at the rate k from the dark level. Once steady, with the light
    T(u) at the optical depth u and pumping at saturation x k x T, the level holds
    1 / (1 + saturation x T), so dT/du = -T / (1 + saturation x T):
    ln T + saturation (T - 1) = -depth."""
    depth, rate, time = 6.0, 100.0, 100.0
    photons = saturation * rate * time / 0.48
    got = burn(AWAY, [(0.0, photons, time)], width=1e-4, weights=[1, 0], depth=depth, slices=40,
               relaxation=[[0, rate], [0, 0]])
    out = brentq(lambda T: np.log(T) + saturation * (T - 1) + depth, 1e-12, 1)
    assert got.absorption(0.0)[1] == pytest.approx(-np.log(out), abs=3e-3)
    np.testing.assert_allclose(got.transmission[0][:, 2], out, rtol=5e-3)


def amari_pit(**how):
    """A. Amari et al., arXiv:0911.2145, Table I and the sequence below it: the pulses that make
    the pit of their Fig. 1b in Pr3+:Y2SiO5. Ground splittings from the library's record of the
    site (10.19 and 17.31 MHz), excited ones and relative strengths from Nilsson et al. Each pulse
    is taken as one absorbed photon for an ion with the strength of the line that the paper names
    as its target (its intensity was matched to that line)."""
    record = library.load("pr141-y2sio5-1-3h4-fraval2003").spin_hamiltonian()
    small, big = np.diff(record.system().levels()[::2])
    np.testing.assert_allclose([small, big], [10.19 * MHz, 17.31 * MHz], atol=0.01 * MHz)
    pr = (np.array([0.0, big, big + small]), PR_EXCITED, PR_TABLE)   # +-5/2 lowest, as printed
    ground = {"1/2": 2, "3/2": 1, "5/2": 0}
    excited = {"1/2": 0, "3/2": 1, "5/2": 2}
    pulses = {1: (24.15, 31.85, "3/2", "1/2"), 2: (16.15, 23.85, "3/2", "5/2"),
              3: (7.65, 15.95, "3/2", "5/2"), 4: (16.15, 23.85, "3/2", "5/2"),
              5: (-16.85, -9.15, "5/2", "5/2"), 6: (-8.85, -1.15, "5/2", "1/2"),
              7: (7.65, 15.95, "3/2", "5/2"), 8: (-1.10, 7.35, "3/2", "5/2"),
              9: (-1.10, 7.35, "5/2", "1/2"), 10: (7.65, 15.95, "5/2", "1/2")}
    order = ([5, 6] * 60 + [1, 2, 3, 4, 6, 7, 8, 9, 10] * 30 + [1, 2, 3, 4, 6] * 20
             + [7, 8, 9, 10] * 30)
    strength = PR_TABLE / PR_TABLE.sum(axis=0).mean()
    steps = [([(low * MHz, high * MHz)], 1 / strength[excited[e], ground[g]])
             for low, high, g, e in (pulses[i] for i in order)]
    return burn(pr, steps, **how)


def test_the_pit_of_amari_in_a_crystal():
    """The plateaus of Fig. 1b, READ FROM the figure (about 0.05 of the wall), as parts of the
    absorption of the wall between -16 and -12 MHz. They test the level scheme and the classes
    of ions, not the crystal: a thin one (no depth) has the same plateaus within these margins."""
    got = amari_pit(depth=1.75, line=(0.0, 5.0), slices=10)          # their line is 5 GHz wide
    x = np.arange(-20, 37, 0.05) * MHz
    after = got.absorption(x)[1]

    def plateau(a, b):
        return after[(x > a * MHz) & (x < b * MHz)].mean()

    wall = plateau(-16, -12)
    assert wall == pytest.approx(1.75, abs=0.1)
    thin = 1 + amari_pit(line=(0.0, 5.0)).spectrum(x)             # relative to the unburnt
    for (a, b), printed, within in [((-10.5, -7.5), 0.43, 0.08), ((-6, -2.5), 0.06, 0.04),
                                    ((16.5, 20), 0.06, 0.04), ((21, 24.5), 0.09, 0.05),
                                    ((27, 31), 0.94, 0.08)]:
        assert plateau(a, b) / wall == pytest.approx(printed, abs=within), (a, b)
        part = (thin[(x > a * MHz) & (x < b * MHz)].mean()
                / thin[(x > -16 * MHz) & (x < -12 * MHz)].mean())
        assert part == pytest.approx(printed, abs=within), (a, b)
    # "zero absorption from -1.2 MHz up to 16.2 MHz", caption of Table I
    inside = (x > -1.0 * MHz) & (x < 15.8 * MHz)
    assert after[inside].mean() < 1e-3 * wall
    assert plateau(-2.0, -1.4) > 0.005 * wall and plateau(16.3, 16.6) > 0.02 * wall


@pytest.mark.parametrize("line", [(0.002, 0.040, "gaussian"), (-0.010, 0.030, "lorentzian")])
@pytest.mark.parametrize("how", [dict(), dict(depth=3.0, slices=4)])
def test_area_law_with_a_finite_line(line, how):
    """Integral of the change = sum over classes (ions) sum_l S_l (p_l - w_l) / sum S w, the ions
    of a class the integral of the line over it."""
    table = np.array([[0.9, 0.05, 0.05], [0.6, 0.3, 0.1], [0.5, 0.1, 0.4]])
    result = burn((PR_GROUND, PR_EXCITED, table), [(0.0, 3.0)], width=2 * MHz, line=line, **how)
    centre, fwhm, shape = line

    def g(s):
        z = 2 * (s - centre) / fwhm
        return np.exp(-np.log(2) * z**2) if shape == "gaussian" else 1 / (1 + z**2)

    ions = np.array([quad(g, a, b, epsabs=1e-14)[0] for a, b in result.shifts])
    total = (table / table.sum(axis=0).mean()).sum(axis=0)
    area = ions @ (result.populations - 1 / 3) @ total / (total.sum() / 3)
    assert abs(area) > 0.01 * 2 * MHz
    x = np.arange(-60, 60, 0.002) * MHz
    for probe, within in ((0.0, 2e-3), (0.05 * MHz, 1e-5)):
        assert result.spectrum(x, probe).sum() * 0.002 * MHz == pytest.approx(area,
                                                                              rel=within)
    if how:
        before, after = result.absorption(x, 0.05 * MHz)
        assert (after - before).sum() * 0.002 * MHz == pytest.approx(3 * area, rel=1e-5)


@pytest.mark.parametrize("width", [0.0, 0.5 * MHz])
def test_spectrum_with_a_line_as_a_sum_over_single_ions(width):
    """The ions one by one on a fine grid of shifts, each with its line at the probe."""
    line = (0.004, 0.030)
    result = burn(PR, [(0.0, 5.0)], width=1.5 * MHz, line=line, depth=2.0, slices=3)
    strength = result.strength
    # not on the edge of a class, where the value is the mean of two
    x = np.array([-30.0, -9.4, -0.3, 0.7, 4.6, 17.0, 27.5, 60.0]) * MHz + 0.013 * MHz
    step = 0.01 * MHz
    s = np.arange(-0.15, 0.15, step) + step / 2
    g = np.exp(-4 * np.log(2) * ((s - line[0]) / line[1]) ** 2)
    of = np.searchsorted(result.shifts[:, 0], s, side="right") - 1
    held = (of >= 0) & (s < result.shifts[np.clip(of, 0, None), 1])
    p = np.where(held[:, None], result.populations[np.clip(of, 0, None)], 1 / 3)
    before, after = np.zeros(len(x)), np.zeros(len(x))
    for u, low in np.ndindex(3, 3):
        y = x[:, None] - (PR_EXCITED[u] - PR_GROUND[low]) - s
        if width:
            sigma = width / np.sqrt(8 * np.log(2))
            weight = step * np.exp(-y**2 / (2 * sigma**2)) / (np.sqrt(2 * np.pi) * sigma)
            seen = weight @ (g / 3), weight @ (g * p[:, low])
        else:               # no width of the ion: the line itself at the one shift that is read
            at = x - (PR_EXCITED[u] - PR_GROUND[low])
            here = np.exp(-4 * np.log(2) * ((at - line[0]) / line[1]) ** 2)
            now = np.array([result.population(u, low, f)[low] for f in x])
            seen = here / 3, here * now
        before += strength[u, low] * seen[0]
        after += strength[u, low] * seen[1]
    norm = strength.sum() / 3
    got = result.absorption(x, width)
    np.testing.assert_allclose(got[0], 2.0 * before / norm, rtol=1e-4)
    np.testing.assert_allclose(got[1], 2.0 * after / norm, rtol=1e-4)


@pytest.mark.parametrize("change, words", [
    (dict(depth=-1.0), "optical depth"),
    (dict(depth=1.0, slices=0), "whole number"),
    (dict(depth=1.0, slices=2.5), "whole number"),
    (dict(depth=1.0, resolution=0.0), "resolution is a positive"),
    (dict(depth=1.0, resolution=1e-12), "more than"),
    (dict(depth=1.0, tolerance=1.0), "tolerance"),
    (dict(slices=10), "give its depth"),
    (dict(line=5.0), "line is"),
    (dict(line=(0.0, -1.0)), "line is"),
    (dict(line=(0.0, 1.0, "box")), "line is"),
    (dict(depth=1.0, weights=[1, 0, 0], lines=(PR_GROUND, PR_EXCITED, [[0, 1, 1]] * 3)),
     "does not absorb"),
])
def test_refusals_of_the_crystal(change, words):
    call = dict(lines=PR, steps=[(0.0, 1.0)], width=1e-4) | change
    with pytest.raises(ValueError, match=words):
        burn(**call)


def test_optical_depths_need_the_depth():
    with pytest.raises(ValueError, match="give depth"):
        burn(PR, [(0.0, 1.0)], width=1e-4).absorption(0.0)


def one_absorber(x, depth):
    """What is left in the absorbing level, mean over the length, where the optical depth of the
    unburnt crystal is ``depth`` and the dose on the line ``x`` (Frantz and Nodvik)."""
    deep = depth > 1e-9
    d = np.where(deep, depth, 1.0)
    return np.where(deep, (np.logaddexp(d, np.log(np.expm1(x))) - x) / d, np.exp(-x))


@pytest.mark.parametrize("depth, x", [(4.0, 4.0), (10.0, 8.0), (30.0, 20.0)])
@pytest.mark.parametrize("fwhm, shape", [(MHz, "gaussian"), (0.05 * MHz, "gaussian"),
                                         (0.2 * MHz, "lorentzian"), (100 * MHz, "gaussian")])
def test_a_sweep_over_a_narrow_line_with_the_default_pieces(depth, x, fwhm, shape):
    """Each frequency by itself follows the closed solution, so every error is that of the
    frequency pieces: the result is close, and what it states as its error says how close."""
    got = burn(([0.0, 1.0], [0.0], [[0.5, 0.5]]), [([(-MHz, MHz)], 2 * x)], weights=[1, 0],
               depth=depth, line=(0.0, fwhm, shape))
    nu = np.linspace(-MHz, MHz, 1003)[1:-1]
    z = 2 * nu / fwhm
    g = np.exp(-np.log(2) * z**2) if shape == "gaussian" else 1 / (1 + z**2)
    found = np.array([got.population(0, 0, f)[0] for f in nu])
    miss = np.abs(found - one_absorber(x, depth * g)).max()
    assert miss < 0.04 and miss < 3 * got.error
    assert got.note is None


@pytest.mark.parametrize("depth", [3.0, 10.0])
def test_a_sweep_over_the_antiholes_of_a_comb_with_the_default_pieces(depth):
    """A comb burnt into two lines 10 MHz apart, then a sweep over the antiholes that it left
    on the other line: the pieces are cut at their edges."""
    lines = ([0.0, 10 * MHz], [0.0], [[0.5, 0.5]])
    gaps = [((0.5 * m + 0.1) * MHz, (0.5 * m + 0.4) * MHz) for m in range(10)]
    steps = [(gaps, 8.0), ([(10 * MHz, 15 * MHz)], 4.0)]
    how = dict(depth=depth, line=(0.0, 5.0))
    got = burn(lines, steps, **how)
    fine = burn(lines, steps, resolution=0.025 * MHz, slices=40, tolerance=1e-4, **how)
    nu = (np.arange(3000) + 0.37) / 3000 * 25 * MHz - 5 * MHz
    np.testing.assert_allclose(got.absorption(nu)[1], fine.absorption(nu)[1], atol=0.01)


def test_pieces_wider_than_the_structure_are_named_and_the_estimate_sees_them():
    """One stretch of light, centred on the line: two pieces and one piece would agree by
    symmetry, so the two cuttings that are compared share no cut."""
    how = dict(weights=[1, 0], depth=10.0, line=(0.0, MHz))
    call = (([0.0, 1.0], [0.0], [[0.5, 0.5]]), [([(-MHz, MHz)], 16.0)])
    wide = burn(*call, resolution=MHz, **how)
    assert "halve the resolution" in wide.note and wide.note in repr(wide)
    assert wide.error > 0.03
    assert "escape" in repr(burn(*call, **how))


def test_blocks_of_classes_change_nothing(monkeypatch):
    def run():
        return burn(COUPLED, [([SCAN], 20.0, 1.0)], lifetime=0.05, depth=4.0, slices=4)

    whole = run()
    monkeypatch.setattr(_thick, "_BLOCK", 1)                     # one class at a time
    single = run()
    np.testing.assert_allclose(single.by_slice, whole.by_slice, rtol=0, atol=1e-10)
    np.testing.assert_allclose(single.transmission[0], whole.transmission[0], rtol=1e-10)


def test_the_light_gains_where_a_line_is_inverted():
    """Two lower levels 10 MHz apart, one upper; every ion starts in the first. Light on both
    lines of the ions near shift 0 (a line of 2 MHz holds no others) inverts the line to the
    empty level, which then amplifies. Against solve_ivp on planes for that one kind of ion."""
    depth, photons, w, nodes = 4.0, 6.0, 0.005 * MHz, 201
    got = burn(([0.0, 10 * MHz], [0.0], [[0.5, 0.5]]),
               [([(-w, w), (-10 * MHz - w, -10 * MHz + w)], photons, 1.0)], weights=[1, 0],
               lifetime=1.0, depth=depth, line=(0.0, 2 * MHz), slices=40, tolerance=1e-4)

    def derivative(_, y):
        p0, p1, excited = y[:-2].reshape(3, nodes)
        difference = np.array([p0 - excited, p1 - excited])          # strength 1 each
        inner = 0.5 * (difference[:, 1:] + difference[:, :-1]) / (nodes - 1)
        light = np.exp(-depth * np.c_[np.zeros(2), np.cumsum(inner, axis=1)])
        pumped = photons * light * difference
        return np.concatenate([-pumped[0] + excited / 2, -pumped[1] + excited / 2,
                               pumped.sum(axis=0) - excited, light[:, -1]])

    y0 = np.r_[np.ones(nodes), np.zeros(2 * nodes + 2)]
    out = solve_ivp(derivative, (0, 1), y0, rtol=1e-8, atol=1e-10).y[-2:, -1]
    assert out[1] > 1.1                                              # more light than went in
    rows = got.transmission[0]
    for band, want in zip((rows[:, 0] > -MHz, rows[:, 0] < -5 * MHz), out):
        np.testing.assert_allclose(rows[band, 2], want, rtol=2e-3)


@pytest.mark.slow
def test_memory_of_many_levels_stays_below_a_gigabyte():
    """16 x 16 levels at the default slices: 13000 classes of ions, built block by block."""
    rng = np.random.default_rng(1)
    lower, upper = np.sort(rng.random(16)) * 0.08, np.sort(rng.random(16)) * 0.04
    table = rng.random((16, 16))
    table /= table.sum(axis=1, keepdims=True)
    tracemalloc.start()
    try:
        got = burn((lower, upper, table), [([(-0.01, 0.01)], 10.0)], depth=4.0, line=(0.0, 5.0))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert len(got.shifts) > 10000 and len(got.by_slice) == 20
    assert peak < 1e9


#: Two lines 30 MHz apart; a comb of 120 teeth 0.2 MHz apart, then a sweep over the antiholes that
#: it left on the other line.
FAR = ([0.0, 30 * MHz], [0.0], [[0.5, 0.5]])
TEETH = [((0.2 * m + 0.05) * MHz, (0.2 * m + 0.15) * MHz) for m in range(120)]
LONG_COMB = [(TEETH, 8.0), ([(-30 * MHz, -5 * MHz)], 4.0)]


@pytest.mark.parametrize("depth", [3.0, 10.0])
def test_a_sweep_over_the_antiholes_of_a_long_comb(depth):
    how = dict(depth=depth, line=(0.0, 5.0))
    got = burn(FAR, LONG_COMB, **how)
    fine = burn(FAR, LONG_COMB, resolution=0.0125 * MHz, slices=40, tolerance=1e-4, **how)
    nu = (np.arange(4000) + 0.37) / 4000 * 60 * MHz - 32 * MHz
    np.testing.assert_allclose(got.absorption(nu)[1], fine.absorption(nu)[1], atol=0.01)
    miss = max(abs(got.population(0, 0, f) - fine.population(0, 0, f)).max() for f in nu)
    assert miss < 3 * got.error and got.note is None


def test_edges_that_are_left_out_are_named(monkeypatch):
    """Where there are too many places to cut at, pieces wider than the teeth and their gaps say
    so."""
    monkeypatch.setattr(_thick, "_CUTS", 0, raising=False)
    got = burn(FAR, LONG_COMB, depth=3.0, line=(0.0, 5.0), slices=2)
    assert "halve" in got.note and got.note in repr(got)
    assert "in optical depth" in repr(got)


@pytest.mark.parametrize("depth", [None, 3.0])
def test_a_step_cut_in_two_changes_nothing(depth):
    """With a lifetime the excited ions stay excited from one step to the next. A sweep given as
    steps is then one history: two halves of a step are the step."""
    more = {} if depth is None else dict(depth=depth, slices=8, tolerance=1e-6)
    lifetime, dose, time = 1e-3, 10.0, 2e-4
    whole = burn(LAMBDA, [(0.0, dose, time)], width=1e-4, lifetime=lifetime, **more)
    halves = burn(LAMBDA, [(0.0, dose / 2, time / 2)] * 2, width=1e-4, lifetime=lifetime, **more)
    apart = 1e-12 if depth is None else 2e-5
    np.testing.assert_allclose(halves.populations, whole.populations, atol=apart)
    if depth is not None:                           # a wait in the dark is a step too
        waited = burn(LAMBDA, [(0.0, dose, time), (0.0, 0.0, time)], width=1e-4,
                      lifetime=lifetime, **more)
        np.testing.assert_allclose(waited.populations, whole.populations, atol=1e-10)
        assert waited.transmission[1].shape == (0, 3)


def test_the_wings_of_a_lorentzian_line():
    """2.2 to 2.6 GHz lies beyond two widths of this line, where a crystal of depth 50 still has
    a depth of 3: the pieces there are cut as near the centre."""
    lines = ([0.0, 0.1], [0.0], [[0.5, 0.5]])
    steps = [([(2.2, 2.25)], 30.0), ([(2.2, 2.6)], 5.0)]
    kw = dict(line=(0.0, 1.0, "lorentzian"), depth=50.0)
    x = 2.2 + (np.arange(400) + 0.5) / 400 * 0.4
    got, fine = (burn(lines, steps, resolution=r, **kw).absorption(x)[1] for r in (None, 0.0025))
    assert np.ptp(fine) > 1.5                                        # there is something to see
    np.testing.assert_allclose(got, fine, atol=0.03)
    assert burn(lines, steps, resolution=0.2, **kw).note                # pieces too wide, out there


@pytest.mark.parametrize("depth", [None, 10.0])
def test_a_burn_far_wider_than_the_line_does_not_coarsen_the_spectrum(depth):
    lines = ([0.0, 10.0], [0.0], [[0.5, 0.5]])
    more = {} if depth is None else dict(depth=depth, resolution=0.5)
    got = burn(lines, [([(-1000.0, 1000.0)], 100.0)], weights=[1, 0], line=(0.0, 1.0), **more)
    x = np.array([-0.5, 0.0, 0.5, 1.3])
    # a probe of 1 MHz on a line 1 GHz wide sees what no width sees
    np.testing.assert_allclose(got.spectrum(x, width=1e-3), got.spectrum(x), atol=2e-3)


def test_the_depth_of_a_line_with_resolved_splittings():
    """What the docstring says: depth is what the crystal would show with all splittings zero, and
    a measured depth at x is turned into it by the absorption of depth 1."""
    lines, line = ([0.0, 5.0], [0.0], [[0.5, 0.5]]), (0.0, 1.0)
    unit = burn(lines, [(0.0, 0.0)], width=1e-3, line=line, depth=1.0)
    assert unit.absorption(0.0)[0] == pytest.approx(0.5, rel=1e-6)
    measured = 2.3                                                   # at x = 0
    thick = burn(lines, [(0.0, 0.0)], width=1e-3, line=line,
                 depth=measured / unit.absorption(0.0)[0])
    assert thick.absorption(0.0)[0] == pytest.approx(measured, rel=1e-12)


def test_wide_light_on_a_deep_lorentzian_line_needs_no_resolution():
    """The wings that still absorb reach hundreds of widths here. The default pieces stay few."""
    got = burn(([0.0, 0.1], [0.0], [[0.5, 0.5]]), [([(-100.0, 100.0)], 1.0)], depth=2e4,
               line=(0.0, 1.0, "lorentzian"), slices=2)
    assert len(got.transmission[0]) < 2000 and got.note


def test_light_that_starts_in_a_wing_and_runs_far_out():
    """From 1.6 to 502 widths of a Lorentzian line, each frequency pumping its own ions away: the
    closed solution holds frequency by frequency. The pieces beyond the wings that absorb are
    short where they begin."""
    depth, dose = 3.0, 0.6                                          # dose removed: photons / 2
    got = burn(([0.0, 1000.0], [0.0], [[0.5, 0.5]]), [([(1.6, 502.0)], 2 * dose)], weights=[1, 0],
               line=(0.0, 1.0, "lorentzian"), depth=depth)
    for x in (2.0, 2.8, 3.5, 4.0, 6.0, 10.0, 30.0):
        u = depth / (1 + 4 * x**2)                                  # the depth at this frequency
        mean = np.log((np.exp(u) + np.expm1(dose)) / np.exp(dose)) / u
        assert got.population(0, 0, x)[0] == pytest.approx(mean, abs=2e-3), x
