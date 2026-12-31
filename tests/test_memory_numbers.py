"""The formulas of starkfield.memory against numbers printed in their sources, and against
independent routes (Fourier coefficients of a comb, the backward field equation)."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar

from starkfield.memory import (afc_best_finesse, afc_efficiency, cooperativity, optical_depth,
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
