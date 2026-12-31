"""Hole burning: printed hole patterns, closed forms of the rate equations, conservation, the area
sum rule and an independent integration."""
import numpy as np
import pytest
from scipy import constants as sc
from scipy.integrate import solve_ivp

from starkfield import HyperfineLines, library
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

        y = solve_ivp(derivative, (0, time), np.r_[p, 0, 0, 0], method="Radau", rtol=1e-11,
                      atol=1e-13).y[:, -1]
        return y[:3] + table.T @ y[3:]

    p = weights
    for frequencies, photons, time in steps:
        p = integrate(p, frequencies if isinstance(frequencies, list) else [frequencies],
                      photons, time)
    np.testing.assert_allclose(result.population(1, 0, centre), p, atol=1e-8)
    far = weights
    for _, _, time in steps:                               # ions that no burn meets only relax
        far = integrate(far, [], 0.0, time)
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
