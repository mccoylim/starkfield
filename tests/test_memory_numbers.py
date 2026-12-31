"""The formulas of starkfield.memory against numbers printed in their sources, and against
independent routes (Fourier coefficients of a comb, the backward field equation)."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar

from starkfield.holes import burn
from starkfield.memory import (afc_best_finesse, afc_efficiency, comb, cooperativity, optical_depth,
                               purcell_factor, purcell_lifetime)
from starkfield.optical import oscillator_strength

ZHONG_N = 2.1785                                        # YVO4 along c, arXiv:1803.07520


# ---- optical depth ------------------------------------------------------------------------------

@pytest.mark.parametrize("shape, area_of_unit_peak", [("gaussian", np.sqrt(np.pi / np.log(2)) / 2),
                                                      ("lorentzian", np.pi / 2)])
def test_optical_depth_against_zhong(shape, area_of_unit_peak):
    # printed: integral of alpha = 102 GHz/cm for N = 1.24e23 m^-3, real cavity, gives f = 3.7e-5
    width = 2.0
    alpha = optical_depth(3.7e-5, 1.24e17, 1.0, width, shape, n=ZHONG_N, local="empty")
    assert alpha * width * area_of_unit_peak == pytest.approx(102, rel=0.015)    # f has 2 digits
    in_f = optical_depth(3.7e-5, 1.24e17, 1.0, width, shape)     # their f has no host in it
    assert in_f * width * area_of_unit_peak == pytest.approx(121.8, rel=0.001)


def test_optical_depth_and_the_host_factors():
    s_ed = 3e-40
    measured = oscillator_strength(17000, s_ed, n=1.8, local="empty")[0]     # host inside
    bare = oscillator_strength(17000, s_ed)[0]
    one = optical_depth(measured, 1e18, 0.5, 5.0)
    two = optical_depth(bare, 1e18, 0.5, 5.0, n=1.8, local="empty")
    assert one == pytest.approx(two, rel=1e-12)
    np.testing.assert_allclose(optical_depth(1e-6, [1e18, 2e18], 1.0, [[5.0], [10.0]]),
                               optical_depth(1e-6, 1e18, 1.0, 5.0) * np.array([[1, 2], [0.5, 1]]))


# ---- atomic frequency comb ----------------------------------------------------------------------

def test_afc_numbers_of_afzelius():
    # A13: the mean depth of a Gaussian comb is 1.064 d / F; A19: forward at most 54 %, at 2
    d, F = 2 * 10 / 1.064, 10.0
    assert np.sqrt(np.pi / (4 * np.log(2))) == pytest.approx(1.064, abs=5e-4)
    assert afc_efficiency(d, F) == pytest.approx(4 * np.exp(-2) * np.exp(-7 / F**2), rel=3e-3)
    # text of Sec. III and Fig. 2, backward
    assert afc_efficiency(40, 10, direction="backward") == pytest.approx(0.90, abs=0.01)
    assert afc_efficiency(25, 6, direction="backward") == pytest.approx(0.80, abs=0.005)
    assert afc_efficiency(10, 4, direction="backward") > 0.5


def test_forward_recall_never_exceeds_54_percent():
    d, F = np.meshgrid(np.geomspace(0.1, 1e4, 600), np.geomspace(1, 1e3, 200))
    for teeth in ("gaussian", "square"):
        grid = afc_efficiency(d, F, teeth=teeth)
        assert 0.5 < grid.max() <= 4 * np.exp(-2)
        best = minimize_scalar(lambda t: -afc_efficiency(t * 1e4, 1e4, teeth=teeth),
                               bounds=(0.5, 5), method="bounded")
        assert -best.fun == pytest.approx(0.5413, abs=5e-5)


def test_afc_numbers_for_square_teeth():
    # Jobez et al. 1512.02936: "maximum theoretical value of 32 % ... squarish comb ... d = 4"
    best = afc_best_finesse(4, teeth="square")
    assert afc_efficiency(4, best, teeth="square") == pytest.approx(0.32, abs=0.005)
    # Bonarota et al. 0911.4359: at d = 10 "close to 50 %"; at small depth finesse 2
    value = afc_efficiency(10, afc_best_finesse(10, teeth="square"), teeth="square")
    assert value == pytest.approx(0.48, abs=0.005)
    assert afc_best_finesse(1e-6, teeth="square") == pytest.approx(2, abs=1e-5)


@pytest.mark.parametrize("teeth", ["gaussian", "square"])
def test_comb_from_its_fourier_coefficients(teeth):
    """Forward efficiency |alpha_1 L|^2 exp(-alpha_0 L) (Bonarota Eq. 3), the coefficients of a comb
    of peak depth d on a background d0 computed numerically."""
    d, d0, F = 3.0, 0.4, 2.5
    x = np.arange(200000) / 200000                       # one period
    if teeth == "gaussian":
        comb = sum(np.exp(-4 * np.log(2) * ((x - m) * F) ** 2) for m in range(-4, 6))
    else:
        comb = (np.abs(x - 0.5) < 0.5 / F).astype(float)
    alpha = d0 + d * comb
    a0, a1 = alpha.mean(), np.abs(np.mean(alpha * np.exp(2j * np.pi * x)))
    assert afc_efficiency(d, F, teeth=teeth, d0=d0) == pytest.approx(a1**2 * np.exp(-a0), rel=2e-5)


@pytest.mark.parametrize("teeth", ["gaussian", "square"])
def test_backward_recall_from_the_field_equation(teeth):
    """Afzelius Eq. A16 with a background: the echo field is fed by the teeth, t, and absorbed by
    all, t + d0 (z in sample lengths, integrated from the far end). Sabooni prints the forward
    exp(-d0)."""
    d, d0, F = 5.0, 0.7, 4.0
    t = d / F * (np.sqrt(np.pi / (4 * np.log(2))) if teeth == "gaussian" else 1)
    dephasing = (np.exp(-np.pi**2 / (4 * np.log(2) * F**2)) if teeth == "gaussian"
                 else np.sin(np.pi / F) / (np.pi / F))   # of the amplitude
    total = t + d0

    def derivative(z, e):                                # -d/dz for the backward field
        return [t * dephasing * np.exp(-total * z / 2) - total / 2 * e[0]]

    out = solve_ivp(lambda s, e: derivative(1 - s, e), (0, 1), [0.0], rtol=1e-11,
                    atol=1e-14).y[0, -1]
    assert afc_efficiency(d, F, direction="backward", teeth=teeth, d0=d0) == pytest.approx(
        out**2, rel=1e-8)
    assert afc_efficiency(d, F, teeth=teeth, d0=d0) == pytest.approx(
        t**2 * np.exp(-t) * dephasing**2 * np.exp(-d0), rel=1e-12)


@pytest.mark.parametrize("direction", ["forward", "backward"])
@pytest.mark.parametrize("teeth", ["gaussian", "square"])
def test_best_finesse_is_best(direction, teeth):
    depths = np.array([0.3, 4.0, 40.0, 300.0])
    how = dict(direction=direction, teeth=teeth, d0=0.5)
    best = afc_best_finesse(depths, **how)
    top = afc_efficiency(depths, best, **how)
    grid = afc_efficiency(depths, np.geomspace(1, 1e3, 20000)[:, None], **how)
    assert np.all(top >= grid.max(axis=0) - 1e-12)
    for factor in (0.999, 1.001):
        assert np.all(afc_efficiency(depths, best * factor, **how) < top)


def test_storage_time():
    # Jobez Eq. 15: a 90 % memory only up to 0.025 T2; Eu:Y2SiO5 (T1 = 2 ms) about 100 us,
    # Tm:Y3Ga5O12 (T1 = 1.3 ms) 65 us, both with T2 = 2 T1
    base = afc_efficiency(40, 10, direction="backward")
    for time, T2 in ((0.025, 1.0), (100e-6, 4e-3), (65e-6, 2.6e-3)):
        kept = afc_efficiency(40, 10, direction="backward", storage_time=time, T2=T2) / base
        assert kept == pytest.approx(0.90, abs=0.006)


# ---- cavity -------------------------------------------------------------------------------------

def test_purcell_factor_of_zhong():
    wavelength = 299792458 / 340732e9 * 1e6               # um, the line of their Fig. 2
    volume = 0.056 / (wavelength / ZHONG_N) ** 3
    chi = 3 * ZHONG_N**2 / (2 * ZHONG_N**2 + 1)
    assert purcell_factor(3900, volume) / chi**2 == pytest.approx(189, abs=0.6)


def test_lifetime_in_a_cavity():
    # Dibos et al. 1711.10368: 11.4 ms to 45 +- 1 us is an enhancement of 252 +- 4
    assert purcell_lifetime(11.4e-3, 252) == pytest.approx(45e-6, abs=1e-6)
    # Zhong et al.: bulk 90 us, branching 0.38: predicted 1.25 us for F = 189, and 2.1 +- 0.2 us
    # measured, which they call F = 111
    assert purcell_lifetime(90, 189, 0.38) == pytest.approx(1.25, abs=0.02)
    assert purcell_lifetime(90, 111, 0.38) == pytest.approx(2.1, abs=0.05)
    assert purcell_lifetime(1.0, 100, 0.5, 0.6) == pytest.approx(1 / (1 + 0.5 * 0.36 * 100))
    assert purcell_lifetime(1.0, 0) == 1


def test_cooperativity_of_dibos():
    # (g, kappa, Gamma0) = 2 pi x (2.08 MHz, 3.85 GHz, 14 Hz): the Purcell factor, 320 +- 12
    hertz = cooperativity(2.08e6, 3.85e9, 14)
    assert hertz == pytest.approx(320, abs=12)
    two_pi = 2 * np.pi
    assert cooperativity(two_pi * 2.08e6, two_pi * 3.85e9, two_pi * 14) == pytest.approx(hertz)
    # g of the one transition and the total rate: the lifetime needs no branching ratio again
    assert purcell_lifetime(11.4e-3, hertz) == pytest.approx(35.4e-6, abs=0.1e-6)
    assert purcell_lifetime(11.4e-3, 252) == pytest.approx(45e-6, abs=0.1e-6)
    np.testing.assert_allclose(cooperativity([1.0, 2.0], 4.0, [[1.0], [2.0]]),
                               [[1, 4], [0.5, 2]])


@pytest.mark.parametrize("call, words", [
    (lambda: optical_depth(1e-6, 1e18, 1.0, -5.0), "width is a positive"),
    (lambda: optical_depth(-1e-6, 1e18, 1.0, 5.0), "oscillator strength"),
    (lambda: optical_depth(1e-6, 1e18, 1.0, 5.0, "box"), "shape"),
    (lambda: optical_depth(1e-6, 1e18, 1.0, 5.0, n=0.5), "refractive index"),
    (lambda: afc_efficiency(4, 0.5), "finesse"),
    (lambda: afc_efficiency(-4, 3), "optical depth"),
    (lambda: afc_efficiency(4, 3, d0=-1), "background"),
    (lambda: afc_efficiency(4, 3, direction="up"), "direction"),
    (lambda: afc_efficiency(4, 3, teeth="round"), "teeth"),
    (lambda: afc_efficiency(4, 3, T2=1e-3), "go together"),
    (lambda: afc_efficiency(4, 3, storage_time=1e-6, T2=0), "T2"),
    (lambda: afc_best_finesse(0), "optical depth"),
    (lambda: purcell_factor(1000, [1.0, -1.0]), "mode volume"),
    (lambda: purcell_lifetime(1.0, 10, 1.2), "branching ratio"),
    (lambda: purcell_lifetime(1.0, 10, 0.5, 2), "projection"),
    (lambda: cooperativity(1.0, 0.0, 1.0), "kappa"),
    (lambda: cooperativity(1.0, 1.0, np.nan), "gamma"),
])
def test_refusals(call, words):
    with pytest.raises(ValueError, match=words):
        call()


def test_backward_recall_has_its_own_best_finesse():
    # the finesse that is best forward gives away much of the backward echo at large d
    forward, backward = (afc_best_finesse(40, direction=way) for way in ("forward", "backward"))
    assert afc_efficiency(40, forward, direction="backward") == pytest.approx(0.73, abs=0.005)
    assert afc_efficiency(40, backward, direction="backward") == pytest.approx(0.905, abs=0.002)


@pytest.mark.parametrize("direction", ["forward", "backward"])
@pytest.mark.parametrize("teeth", ["gaussian", "square"])
def test_best_finesse_has_the_shape_of_both_depths(direction, teeth):
    how = dict(direction=direction, teeth=teeth)
    both = afc_best_finesse([[4.0], [10.0]], d0=[0.0, 0.1, 0.2], **how)
    assert both.shape == (2, 3)
    assert both[1, 1] == pytest.approx(afc_best_finesse(10.0, d0=0.1, **how), rel=1e-6)
    assert np.ndim(afc_best_finesse(4.0, **how)) == 0


# ---- a comb read off its spectrum ---------------------------------------------------------------

def made_comb(d, finesse, d0, teeth, spacing=0.8e-3, periods=7, per_period=1000, centre=0.37):
    """Frequencies (GHz) and depths of periodic teeth, sampled off their edges."""
    x = (np.arange(int(periods * per_period)) + 0.5) / per_period * spacing
    u = (x / spacing - centre + 0.5) % 1 - 0.5
    if teeth == "square":
        return x, d0 + d * (np.abs(u) < 0.5 / finesse)
    tooth = sum(np.exp(-4 * np.log(2) * ((u - m) * finesse) ** 2) for m in range(-4, 5))
    return x, d0 + d * tooth


@pytest.mark.parametrize("teeth", ["gaussian", "square"])
@pytest.mark.parametrize("d, finesse, d0", [(1.0, 2.0, 0.0), (4.0, 3.2, 0.3), (10.0, 5.0, 1.0),
                                            (40.0, 10.0, 0.05)])
@pytest.mark.parametrize("given", [True, False])
def test_comb_read_from_ideal_teeth(teeth, d, finesse, d0, given):
    x, depths = made_comb(d, finesse, d0, teeth)
    got = comb(x, depths, 0.8e-3 if given else None)
    assert got.teeth == teeth
    assert got.spacing == pytest.approx(0.8e-3, rel=2e-4)
    assert (got.d, got.finesse) == pytest.approx((d, finesse), rel=4e-3)
    assert got.d0 == pytest.approx(d0, abs=4e-3 * d)
    ideal = float(afc_efficiency(d, finesse, teeth=teeth, d0=d0))
    assert got.efficiency == pytest.approx(ideal, rel=4e-3 if given else 1e-2)
    assert got.misfit < 0.03


@pytest.mark.parametrize("periods, finesse, centre", [(2, 30.0, 0.21), (2.3, 16.0, 0.5),
                                                     (7.5, 16.0, 0.21), (7.5, 30.0, 0.21)])
def test_spacing_of_sharp_teeth_on_a_stretch_that_cuts_a_period(periods, finesse, centre):
    """Sharp teeth have harmonics as strong as the fundamental: half the spacing must not
    come out."""
    x = (np.arange(int(periods * 800)) + 0.5) / 800 * 1e-3
    depths = 0.1 + 4.0 * (np.abs((x / 1e-3 + centre) % 1 - 0.5) < 0.5 / finesse)
    got = comb(x, depths)
    assert got.spacing == pytest.approx(1e-3, rel=2e-3)
    assert got.efficiency == pytest.approx(comb(x, depths, 1e-3).efficiency, rel=1e-2)


@pytest.mark.parametrize("periods", [1.0, 1.5, 1.7, 1.9])
def test_less_than_two_periods_do_not_give_a_spacing(periods):
    x, depths = made_comb(4.0, 8.0, 0.1, "square", periods=periods)
    with pytest.raises(ValueError, match="spacing"):
        comb(x, depths)


def test_comb_echo_against_a_pulse_sent_through():
    """Lorentzian teeth, not a shape of afc_efficiency. The pulse passes exp(-H/2) with the
    susceptibility of the periodic comb, absorption and the dispersion that goes with it:
    H(nu) = sum_m d / (1 - 2 i (nu - m spacing) / width) = d (pi w / spacing) coth(pi (w - i nu)
    / spacing), w = width / 2. The echo after 1/spacing is what the spectrum alone predicts."""
    d, spacing, width = 6.0, 1.0, 0.2                      # MHz, us
    half = width / 2
    n, step = 2**16, 1e-3
    nu = (np.arange(n) - n // 2) * step                    # MHz
    H = d * np.pi * half / spacing / np.tanh(np.pi * (half - 1j * nu) / spacing)
    pulse = np.exp(-nu**2 / (2 * 3.0**2))                  # far wider than the spacing
    out = pulse * np.exp(-H / 2)

    def in_time(spectrum):                                 # field e^(-2 pi i nu t)
        return np.fft.fft(np.fft.ifftshift(spectrum))

    time = np.arange(n) / (n * step)                       # us
    echo = (time > 0.5 / spacing) & (time < 1.5 / spacing)
    sent = np.sum(np.abs(in_time(pulse)) ** 2)
    efficiency = np.sum(np.abs(in_time(out)[echo]) ** 2) / sent
    periodic = np.abs(nu) < 8.0
    got = comb(nu[periodic] * 1e-3, H.real[periodic], spacing * 1e-3)
    assert got.efficiency == pytest.approx(efficiency, rel=2e-3)
    # the fitted Gaussian or square teeth are not Lorentzian: the spectrum is right, and says so
    other = afc_efficiency(got.d, got.finesse, teeth=got.teeth, d0=got.d0)
    assert abs(other - got.efficiency) > 0.02 * got.efficiency
    assert got.misfit > 0.02


def test_a_comb_burnt_in_a_crystal():
    """Gaps burnt into one line that is pumped away, d = 4: the teeth keep d, the gaps are empty
    or, with fewer photons, keep the closed remainder as a background. P. Jobez et al.,
    arXiv:1512.02936, print 32 % as the most that square teeth give at d = 4 (and measure about
    30 %)."""
    lines = ([0.0, 1.0], [0.0], [[0.5, 0.5]])              # the other line 1 GHz away: dark
    d, spacing, teeth = 4.0, 1e-3, 20
    finesse = float(afc_best_finesse(d, teeth="square"))
    gap = spacing * (1 - 1 / finesse)
    gaps = [(m * spacing - gap / 2, m * spacing + gap / 2) for m in range(teeth + 1)]
    x = (np.arange(teeth * 500) + 0.5) / 500 * spacing
    # a line of strength 1, half of the decay back: x = photons / 2
    for photons in (60.0, 6.0):
        burnt = burn(lines, [(gaps, photons)], weights=[1, 0], depth=d, slices=20,
                     tolerance=1e-4)
        rest = np.log1p(np.exp(-photons / 2) * np.expm1(d))
        got = comb(x, burnt.absorption(x)[1], spacing)
        assert got.teeth == "square"
        assert (got.d, got.d0) == pytest.approx((d - rest, rest), abs=5e-3)
        assert got.finesse == pytest.approx(finesse, rel=5e-3)
        assert got.efficiency == pytest.approx(
            float(afc_efficiency(d - rest, finesse, teeth="square", d0=rest)), rel=5e-3)
        if photons > 30:
            assert got.efficiency == pytest.approx(0.32, abs=0.005)
        else:
            assert rest > 0.1 and got.efficiency < 0.29


def test_a_comb_of_hyperfine_ions_in_seconds():
    """20 teeth, 6 x 6 levels, 20 slices: every class of ions, every line."""
    rng = np.random.default_rng(1)
    lower, upper = np.sort(rng.random(6)) * 0.08, np.sort(rng.random(6)) * 0.04
    table = rng.random((6, 6))
    table /= table.sum(axis=1, keepdims=True)
    spacing = 0.5e-3
    gaps = [((m + 0.2) * spacing, (m + 0.8) * spacing) for m in range(-1, 20)]
    burnt = burn((lower, upper, table), [(gaps, 100.0)], depth=4.0, line=(0.0, 5.0))
    assert len(burnt.by_slice) == 20 and len(burnt.shifts) > 3000
    np.testing.assert_allclose(burnt.by_slice.sum(axis=2), 1, atol=1e-9)
    assert burnt.by_slice.min() >= 0 and burnt.error < 0.01
    x = np.arange(0, 20 * spacing, spacing / 100) + spacing / 317
    got = comb(x, burnt.absorption(x)[1], spacing)
    assert 0.05 < got.efficiency < 4 * np.exp(-2)


@pytest.mark.parametrize("call, words", [
    (lambda: comb(np.arange(9.0), np.ones(9)), "no teeth"),
    (lambda: comb(np.arange(9.0), np.arange(8.0)), "two lists of one length"),
    (lambda: comb(np.arange(9.0)[::-1], np.arange(9.0)), "increasing"),
    (lambda: comb(np.arange(9.0), np.arange(9.0), -1.0), "spacing"),
    (lambda: comb(np.arange(9.0), np.arange(9.0), 20.0), "no whole periods"),
    (lambda: comb(np.arange(9.0), [np.nan] * 9), "optical depths"),
])
def test_refusals_of_the_comb(call, words):
    with pytest.raises(ValueError, match=words):
        call()


def test_a_spacing_that_is_a_multiple_of_the_teeth_is_refused():
    """Teeth moved alternately to one side and the other repeat after two: the harmonic 2 of that
    spacing is far stronger than its fundamental."""
    x = (np.arange(20 * 200) + 0.5) / 200 * 1e-3
    depths = 0.1 + 3.0 * sum(np.abs(x / 1e-3 - j - 0.08 * (-1) ** j) < 0.05 for j in range(-1, 22))
    with pytest.raises(ValueError, match="harmonic"):
        comb(x, depths)
    exact = (3 * np.sin(0.1 * np.pi) / np.pi * np.cos(0.16 * np.pi)) ** 2 * np.exp(-0.4)
    assert comb(x, depths, 1e-3).efficiency == pytest.approx(exact, rel=0.01)


@pytest.mark.parametrize("seed", range(5))
def test_noisy_sharp_teeth_give_their_spacing(seed):
    x, depths = made_comb(3.0, 30.0, 0.1, "square", spacing=1e-3, periods=20.4, per_period=60)
    noise = 0.3 * np.random.default_rng(seed).standard_normal(len(x))
    assert comb(x, depths + noise).spacing == pytest.approx(1e-3, rel=0.01)


@pytest.mark.parametrize("seed", range(20))
def test_noise_without_teeth_is_refused(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(100, 3000))
    with pytest.raises(ValueError, match="spacing"):
        comb(np.arange(n) * 1e-5, 1 + 0.2 * rng.standard_normal(n))


def test_noisy_finely_sampled_teeth_give_their_spacing():
    """Noise puts bumps on the slope of the dip at which the teeth repeat. Gaussian teeth, 200 to
    600 points per period, white noise of 0.2 of the depth."""
    rng = np.random.default_rng(7)
    for _ in range(40):
        finesse, periods = rng.uniform(1.6, 8), rng.uniform(3, 20)
        x, depths = made_comb(3.0, finesse, 0.1, "gaussian", spacing=1e-3, periods=periods,
                              per_period=int(rng.integers(200, 600)), centre=rng.uniform())
        noisy = depths + 0.6 * rng.standard_normal(len(x))
        assert comb(x, noisy).spacing == pytest.approx(1e-3, rel=0.03), (finesse, periods)


@pytest.mark.parametrize("lower", [0.1, 0.5, 0.8, 0.9])
def test_teeth_of_alternating_height_do_not_pass_for_half_their_period(lower):
    """Every second tooth lower: the period is double. It is found, or nothing is."""
    x = (np.arange(16 * 300) + 0.5) / 300 * 1e-3
    u = x / 1e-3 % 2
    depths = 0.1 + 3.0 * (np.abs(u - 0.5) < 0.1) + 3.0 * lower * (np.abs(u - 1.5) < 0.1)
    try:
        got = comb(x, depths)
    except ValueError as refusal:
        assert "spacing" in str(refusal)
    else:
        assert got.spacing == pytest.approx(2e-3, rel=0.01)


def test_sharp_teeth_on_a_coarse_grid_are_read():
    """55.5 samples per period: the teeth are 5 and 6 samples wide by turns, which is how they
    were sampled and not a period of two."""
    x = np.arange(334) / 55.5 * 1e-3
    depths = 4.0 * (np.abs((x / 1e-3 - 0.005) % 1.0 - 0.5) < 0.05)
    got = comb(x, depths)
    assert got.spacing == pytest.approx(1e-3, rel=0.01)
    assert got.efficiency == pytest.approx(afc_efficiency(4, 10, teeth="square"), rel=0.05)


def test_coarse_teeth_of_alternating_height_are_still_not_read_as_half():
    x = np.arange(16 * 111 // 2) / 55.5 * 1e-3
    u = x / 1e-3 % 2
    depths = 4.0 * (np.abs(u - 0.5) < 0.05) + 3.2 * (np.abs(u - 1.5) < 0.05)
    try:
        got = comb(x, depths)
    except ValueError as refusal:
        assert "spacing" in str(refusal)
    else:
        assert got.spacing == pytest.approx(2e-3, rel=0.01)


def test_a_stretch_is_not_continued_by_its_last_value():
    """Whole periods from the first sample on; what lies past the last sample is the start of the
    comb again, not the last value held."""
    # one period of 10 samples: the spectrum straight between them is a triangle of base 0.2
    got = comb(np.arange(10) * 0.1, np.r_[np.zeros(9), 4.0], 1.0)
    c0, c1 = 0.4, 0.4 * np.sinc(0.1) ** 2
    assert got.efficiency == pytest.approx(c1**2 * np.exp(-c0), rel=1e-9)
    # 1.994 periods of teeth that end on a tooth
    x = np.linspace(0, 1.992, 1000)
    depths = 4.0 * (((x >= 0.942) & (x <= 0.992)) | ((x >= 1.942) & (x <= 1.992)))
    ideal = afc_efficiency(4, 20, teeth="square")
    assert comb(x, depths).efficiency == pytest.approx(ideal, rel=0.04)


def test_a_slope_between_samples_is_not_taken_for_noise():
    """Two periods of a cosine, 8 samples each, without any noise."""
    x = np.arange(16) / 8
    got = comb(x, 2 + 2 * np.cos(2 * np.pi * x))
    assert got.spacing == pytest.approx(1.0, rel=0.02)
    assert got.efficiency == pytest.approx(np.sinc(1 / 8) ** 4 * np.exp(-2), rel=0.03)


def test_a_change_of_absorption_is_not_taken_for_an_optical_depth():
    x = (np.arange(4000) + 0.5) / 4000 * 5
    with pytest.raises(ValueError, match="negative"):
        comb(x, -1 + 1.0 * (np.abs(x % 1 - 0.5) < 0.15))
    comb(x, -0.02 + 4.0 * (np.abs(x % 1 - 0.5) < 0.15))          # a baseline a little low


def test_impedance_matched_cavity():
    """Afzelius and Simon, arXiv:1004.2469: mean depth 0.1 and finesse 10 give 92 % with a back
    mirror of 0.999, 84 % with 0.99; and their sum over round trips, Eq. (13), done numerically
    with the input mirror matched and with a background."""
    d = 0.1 * 10 / np.sqrt(np.pi / (4 * np.log(2)))              # peak depth for that mean
    for back, printed in ((0.999, 0.92), (0.99, 0.84)):
        got = afc_efficiency(d, 10, direction="cavity", R2=back)
        assert got == pytest.approx(printed, abs=0.005)
    d, finesse, d0, back = 6.0, 4.0, 0.2, 0.95
    mean = d / finesse
    total = mean + d0
    front = back * np.exp(-2 * total)                             # matched
    trips = sum((np.sqrt(front * back) * np.exp(-total)) ** n for n in range(400))
    z, weight = np.polynomial.legendre.leggauss(20)
    z, weight = (z + 1) / 2, weight / 2
    amplitude = 2 * np.sum(weight * np.sqrt(1 - front) * np.exp(-total * z / 2) * trips * mean
                           * np.exp(-total * (1 - z) / 2) * np.exp(-total / 2)
                           * np.sqrt((1 - front) * back) * trips)
    got = afc_efficiency(d, finesse, direction="cavity", teeth="square", d0=d0, R2=back)
    assert got == pytest.approx(amplitude**2 * np.sinc(1 / finesse) ** 2, rel=1e-10)
    assert afc_efficiency(0, 3, direction="cavity") == 0
    assert afc_efficiency(1e5, 1.5, direction="cavity") == 0
    with pytest.raises(ValueError, match="R2"):
        afc_efficiency(1, 3, R2=0.9)
    with pytest.raises(ValueError, match="R2"):
        afc_efficiency(1, 3, direction="cavity", R2=0.0)
    with pytest.raises(ValueError, match="direction"):
        afc_best_finesse(1.0, direction="cavity")


@pytest.mark.parametrize("per_period, finesse, teeth, noise", [
    (10.5, 6, "gaussian", 0.0), (12.5, 6, "gaussian", 0.0), (10.5, 6, "square", 0.0),
    (12.5, 6, "square", 0.01), (10.5, 4, "square", 0.01), (25.5, 4, "square", 0.01),
    (30.5, 2, "square", 0.01), (50.5, 6, "square", 0.01)])
def test_clean_teeth_with_a_broken_number_of_samples_per_period(per_period, finesse, teeth, noise):
    """The teeth fall on the samples in two ways by turns. That is not a period of two."""
    rng = np.random.default_rng(1)
    x = np.arange(int(10 * per_period)) / per_period
    for _ in range(8):
        u = (x - rng.random() + 0.5) % 1 - 0.5
        if teeth == "square":
            depths = 4.0 * (np.abs(u) < 0.5 / finesse)
        else:
            depths = sum(4.0 * np.exp(-4 * np.log(2) * ((u - m) * finesse) ** 2) for m in (-1, 0, 1))
        depths = depths + 4 * noise * rng.standard_normal(len(x))
        got = comb(x, depths)
        assert got.spacing == pytest.approx(1.0, rel=0.01)
        assert got.efficiency == pytest.approx(comb(x, depths, 1.0).efficiency, rel=0.03)


@pytest.mark.parametrize("per_period", [20.5, 101.0])
def test_teeth_of_alternating_width_do_not_pass_for_half_their_period(per_period):
    """Square teeth of one height, every second one a fifth of a period narrower."""
    x = np.arange(int(12 * per_period)) / per_period
    u = x % 2
    depths = 4.0 * (np.abs(u - 0.5) < 0.2) + 4.0 * (np.abs(u - 1.5) < 0.1)
    try:
        got = comb(x, depths)
    except ValueError as refusal:
        assert "spacing" in str(refusal)
    else:
        assert got.spacing == pytest.approx(2.0, rel=0.01)


@pytest.mark.parametrize("finesse, shift, noise", [(7, 0.05, 0.0), (7, 0.03, 0.0), (5, 0.1, 0.0),
                                                   (7, 0.15, 0.0), (5, 0.1, 0.03)])
def test_teeth_moved_alternately_are_refused_or_read_at_their_spacing(finesse, shift, noise):
    """Every second tooth moved to one side and the others to the other: the period is double.
    What comes out is a refusal or the echo of the spacing 1, never one of a spacing that is
    neither."""
    rng = np.random.default_rng(2)
    x = np.arange(int(17.5 * 100)) / 100
    ideal = afc_efficiency(4, finesse, teeth="square") * np.cos(2 * np.pi * shift) ** 2
    for _ in range(12):
        t = x + rng.random() * 2
        j = np.round(t)
        u = (t - shift * (-1) ** j + 0.5) % 1 - 0.5
        depths = 4.0 * (np.abs(u) < 0.5 / finesse) + 4 * noise * rng.standard_normal(len(x))
        try:
            got = comb(x, depths)
        except ValueError as refusal:
            assert "spacing" in str(refusal)
            continue
        assert got.spacing == pytest.approx(1.0, rel=0.02)
        assert got.efficiency == pytest.approx(ideal, rel=0.1)


@pytest.mark.parametrize("noise, over, baseline", [(0.05, 10, 0.0), (0.1, 10, 0.0),
                                                   (0.05, 30, 0.0), (0.0, 1, -0.15)])
def test_smoothed_noise_and_a_low_baseline_are_not_refused(noise, over, baseline):
    """Empty gaps: smoothed noise and a baseline set too low go below zero."""
    rng = np.random.default_rng(3)
    x, depths = made_comb(3.0, 4.0, 0.0, "square", spacing=1.0, periods=10, per_period=100)
    for _ in range(10):
        white = rng.standard_normal(len(x) + over - 1)
        smooth = np.convolve(white, np.ones(over) / np.sqrt(over), mode="valid")
        low = depths + 3.0 * (noise * smooth + baseline)
        got = comb(x, low, 1.0)
        assert got.efficiency == pytest.approx(
            afc_efficiency(3, 4, teeth="square") * np.exp(-3 * baseline), rel=0.15)


def test_a_burnt_change_of_absorption_is_refused():
    lines = ([0.0, 1000.0], [0.0], [[0.5, 0.5]])             # pumped out of reach
    gaps = [(m - 0.3, m + 0.3) for m in range(8)]
    burnt = burn(lines, [(gaps, 30.0)], weights=[1, 0], depth=3.0, line=(3.5, 500.0), slices=2)
    x = (np.arange(700) + 0.5) / 100
    with pytest.raises(ValueError, match="baseline"):
        comb(x, burnt.spectrum(x))
    comb(x, burnt.absorption(x)[1])
