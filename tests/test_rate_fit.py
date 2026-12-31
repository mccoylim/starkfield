"""Fits of rates against temperature: known amplitudes back from made-up data, limits, the band
and the rate of false alarms."""
import logging

import numpy as np
import pytest
from scipy import constants as sc
from scipy.optimize import minimize, nnls
from scipy.stats import chi2

from starkfield.constants import K_B, MEV
from starkfield.rate_fit import fit_rates

DELTA = 6.4 * MEV


def er_yso(T):
    """Er3+:Y2SiO5 at 9 GHz, eq. 1 of the supplement of A. M. Dibos, M. Raha, C. M. Phenicie,
    J. D. Thompson, "Isolating and enhancing the emission of single erbium ions using a silicon
    nanophotonic cavity" (which takes the values from its refs. 9 and 12)."""
    direct = 5.0e-5 * 9.0**5 / np.tanh(sc.h * 9e9 / (2 * sc.k * T))
    return direct + 1.3e-3 * T**9 + 2.5e10 * np.exp(-DELTA / (K_B * T))


def noisy(T, seed):
    error = 0.05 * er_yso(T)
    return er_yso(T) + error * np.random.default_rng(seed).standard_normal(len(T)), error


def test_fit_returns_the_published_amplitudes():
    T = np.linspace(1.5, 6.0, 20)
    rate, error = noisy(T, 1)
    truth = {"direct 9 GHz": 5.0e-5 * 9.0**5, "T^9": 1.3e-3, f"orbach {DELTA:g} cm^-1": 2.5e10}
    fit = fit_rates(T, rate, error, [("direct", 9.0), ("power", 9), ("orbach", DELTA)])
    assert not fit.limits and fit.dof == 17
    for name, value in truth.items():
        assert abs(fit.amplitudes[name] - value) < 3 * fit.errors[name]
        assert fit.errors[name] < 0.1 * value
    free = fit_rates(T, rate, error, [("direct", 9.0), ("power", 9), "orbach"])
    assert abs(free.gap - DELTA) < 3 * free.gap_error and free.gap_error < 0.05 * DELTA


def test_fit_below_2_5_k_gives_limits_and_a_wide_band(caplog):
    T = np.linspace(0.5, 2.0, 20)
    rate, error = noisy(T, 2)
    orbach = f"orbach {DELTA:g} cm^-1"
    fit = fit_rates(T, rate, error, [("direct", 9.0), ("power", 9), ("orbach", DELTA)])
    assert set(fit.limits) == {"T^9", orbach}
    assert fit.limits["T^9"] > 1.3e-3 and fit.limits[orbach] > 2.5e10
    with caplog.at_level(logging.WARNING):
        value, low, high = fit.predict(5.0)
    assert "T^5, T^7" in caplog.text
    assert low < er_yso(5.0) < high and high > 3 * value
    # the limit is where the best chi2 has risen by 2.706, found here another way
    columns = np.array([1 / np.tanh(sc.h * 9e9 / (2 * sc.k * T)), T**9]).T / error[:, None]
    for i, name in ((1, "T^9"),):
        rest = np.delete(columns, i, axis=1)
        third = 1 / np.expm1(DELTA / (K_B * T))[:, None] / error[:, None]
        M = np.hstack([rest, third])
        M = M / np.linalg.norm(M, axis=0)
        chi2 = nnls(M, rate / error - fit.limits[name] * columns[:, i])[1] ** 2
        assert chi2 == pytest.approx(fit.chi2 + 2.7055, abs=2e-3)


def test_band_is_the_extreme_of_the_joint_region():
    T = np.linspace(1.5, 4.0, 12)
    rate, error = noisy(T, 3)
    fit = fit_rates(T, rate, error, [("direct", 9.0), ("power", 9), ("power", 5)])
    at = 5.0
    shape = np.array([1 / np.tanh(sc.h * 9e9 / (2 * sc.k * at)), at**9, at**5])
    M = np.array([1 / np.tanh(sc.h * 9e9 / (2 * sc.k * T)), T**9, T**5]).T / error[:, None]
    norm = np.linalg.norm(M, axis=0)
    M, shape = M / norm, shape / norm
    limit = fit.chi2 + 7.8147                                 # 95 %, three parameters
    start = np.array(list(fit.amplitudes.values())) * norm
    _, low, high = fit.predict(at)
    for sign, bound in ((1, low), (-1, high)):
        found = minimize(lambda z, s=sign: s * shape @ z / shape.max(), start, bounds=[(0, None)] * 3,
                         constraints={"type": "ineq", "fun": lambda z:
                                      limit - np.sum((M @ z - rate / error) ** 2)},
                         method="SLSQP", options={"ftol": 1e-12, "maxiter": 500})
        assert shape @ found.x == pytest.approx(bound, rel=1e-4)


def test_fit_inputs():
    T = np.array([1.0, 2.0, 3.0])
    for args, match in (((T, T, 0 * T, ["linear"]), "error"), ((T, T, T, ["cubic"]), "unknown"),
                        ((T, T, T, ["linear", "linear"]), "once"),
                        ((T[:1], T[:1], T[:1], ["linear", "constant"]), "points")):
        with pytest.raises(ValueError, match=match):
            fit_rates(*args)


def test_false_orbach_processes_stay_at_5_percent():
    """No Orbach process in the data, its energy searched: the step of 2.71 for a fixed energy
    let one through in one draw of four."""
    T = np.linspace(1.5, 4.0, 12)
    truth = 3 / np.tanh(0.216 / T) + 1.3e-3 * T**9
    error = 0.05 * truth
    rng = np.random.default_rng(1)
    shown = 0
    for _ in range(300):
        rate = truth + error * rng.standard_normal(len(T))
        fit = fit_rates(T, rate, error, [("direct", 9.0), ("power", 9), "orbach"])
        shown += "orbach" not in fit.limits
    assert shown / 300 < 0.085                               # 5 % and two standard errors


def test_coverage_with_a_fitted_orbach_energy():
    T = np.linspace(1.5, 6.0, 20)
    error = 0.05 * er_yso(T)
    rng = np.random.default_rng(2)
    gap = amplitude = band = 0
    for _ in range(200):
        rate = er_yso(T) + error * rng.standard_normal(len(T))
        fit = fit_rates(T, rate, error, [("direct", 9.0), ("power", 9), "orbach"])
        assert not fit.limits
        gap += abs(fit.gap - DELTA) < 1.96 * fit.gap_error
        a = fit.amplitudes["orbach"]                         # tied to D: a lopsided spread
        amplitude += abs(np.log(a / 2.5e10)) < 1.96 * fit.errors["orbach"] / a
        _, low, high = fit.predict(5.0)
        band += low <= er_yso(5.0) <= high
    assert gap / 200 > 0.9 and amplitude / 200 > 0.9        # 95 % stated
    assert band / 200 >= 0.95                               # "at least 95 %"


def orbach_data(seed):
    """Orbach alone, D = 50 cm^-1, 1 % errors, 5 to 20 K: (T, rate, error, truth(T))."""
    def truth(T):
        return 1e6 / np.expm1(50 / (K_B * np.asarray(T, float)))

    T = np.linspace(5, 20, 16)
    error = 0.01 * truth(T)
    return T, truth(T) + error * np.random.default_rng(seed).standard_normal(16), error, truth


def test_band_follows_a_sharply_fixed_energy():
    """The energy is fixed to a part in 1000, much finer than any grid of trial energies; below
    the data the band is mostly that of the energy. Here found by brute force."""
    T, rate, error, truth = orbach_data(1)
    fit = fit_rates(T, rate, error, ["orbach"])
    limit = fit.chi2 + chi2.ppf(0.95, 2)
    ends = []
    for gap in np.linspace(fit.gap - 0.3, fit.gap + 0.3, 6001):
        column = 1 / np.expm1(gap / (K_B * T)) / error
        best = column @ (rate / error) / (column @ column)
        room = limit - np.sum((rate / error - best * column) ** 2)
        if room > 0:
            ends += [(best + s * np.sqrt(room / (column @ column))) / np.expm1(gap / (K_B * 2.0))
                     for s in (-1, 1)]
    value, low, high = fit.predict(2.0)
    assert (low, high) == pytest.approx((min(ends), max(ends)), rel=2e-3)
    assert (high - low) / 2 / value > 0.04                     # 0.6 % with the energy frozen


def test_band_of_a_sharp_energy_covers_below_the_data():
    inside = np.zeros(2)
    for seed in range(100):
        T, rate, error, truth = orbach_data(seed)
        low, high = fit_rates(T, rate, error, ["orbach"]).predict(np.array([2.0, 5.0]))[1:]
        inside += (low <= truth([2.0, 5.0])) & (truth([2.0, 5.0]) <= high)
    assert (inside >= 95).all()


def test_band_of_a_poorly_fixed_energy_reaches_down_to_small_ones(monkeypatch):
    """50 % errors: energies from 8 to 51 cm^-1 are allowed, and below the data the lower end goes
    as exp(-energy / kT). Against the same band with 4000 energies over that range."""
    T = np.linspace(3, 6, 8)
    truth = 1e6 / np.expm1(15 / (K_B * T))
    error = 0.5 * truth
    rate = truth + error * np.random.default_rng(14).standard_normal(8)
    fit = fit_rates(T, rate, error, ["orbach"])
    low = fit.predict(1.5)[1]
    real = fit._gap_range

    def dense(limit):
        gaps = real(limit)
        return np.r_[np.geomspace(gaps.min(), gaps.max(), 4000), fit.gap]

    monkeypatch.setattr(fit, "_gap_range", dense)
    assert low == pytest.approx(fit.predict(1.5)[1], rel=0.15)          # 41 even steps: 1.9 times it
