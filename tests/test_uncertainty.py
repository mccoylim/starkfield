"""Uncertainties: closed forms for linear problems, agreement of methods, coverage, honesty at
bounds."""
import numpy as np
import pytest
from scipy.stats import norm

from starkfield import LevelFit
from starkfield.fit import uncertainty as module
from starkfield.fit.general import fit
from starkfield.fit.uncertainty import bootstrap, coverage, leave_one_out, mcmc, profile
from starkfield.freeion import crystal_field, free_ion

T = np.linspace(0.0, 4.0, 9)
Z68 = norm.ppf(0.84)


@pytest.fixture(scope="module")
def line():
    y = 3.0 + 2.0 * T + 0.5 * np.random.default_rng(4).normal(size=9)
    return fit(lambda p: (p["a"] + p["b"] * T - y) / 0.5, ["a", "b"], {"a": 0.0, "b": 0.0})


@pytest.fixture(scope="module")
def yb():
    """Yb3+ level fit with 6 gaps, 3 parameters and noise of 1 cm^-1: nearly linear."""
    free, cf = free_ion("Yb3+", "LiYF4"), crystal_field("Yb3+", "LiYF4")
    names = ["B20", "B40", "B44"]
    fixed = {n: v for n, v in {**free, **cf}.items() if n not in names}
    exact = LevelFit("Yb3+", [0.0], "D2d", free=names, fixed=fixed).hamiltonian.solve(
        {**free, **cf}).relative
    data = exact + np.r_[0.0, np.random.default_rng(2).normal(size=6)]
    return LevelFit("Yb3+", {"2F7/2": data[:4], "2F5/2": data[4:]}, "D2d", free=names, fixed=fixed
                    ).fit("lm", start={n: cf[n] for n in names})


def test_linear_problem_all_methods_give_the_covariance(line):
    p = profile(line, "b")
    assert p.upper - p.value == pytest.approx(Z68 * line.errors["b"], rel=1e-3)
    assert p.value - p.lower == pytest.approx(Z68 * line.errors["b"], rel=1e-3)
    boot = bootstrap(line, 600, seed=1)
    chain = mcmc(line, steps=2500, seed=1)
    assert chain.converged and not chain.warnings
    for n in line.free:                                     # 600 refits: 3 % standard error
        assert boot.errors[n] == pytest.approx(line.errors[n], rel=0.12)
        assert chain.errors[n] == pytest.approx(line.errors[n], rel=0.08)
    assert np.corrcoef(chain.flat.T)[0, 1] == pytest.approx(line.correlations[0, 1], abs=0.05)
    lo, hi = chain.interval("b")
    assert hi - lo == pytest.approx(2 * Z68 * line.errors["b"], rel=0.1)


def test_level_fit_all_methods_agree(yb):
    chain, boot = mcmc(yb, steps=1200, seed=0), bootstrap(yb, 150, seed=0)
    for n in yb.free:
        p = profile(yb, n)
        assert (p.upper - p.lower) / (2 * Z68) == pytest.approx(yb.errors[n], rel=0.05)
        assert boot.errors[n] == pytest.approx(yb.errors[n], rel=0.25)      # 6 % standard error
        assert chain.errors[n] == pytest.approx(yb.errors[n], rel=0.15)
    points = yb.x + np.random.default_rng(0).normal(size=(5, 3)) * 20
    np.testing.assert_allclose(yb.problem.batch_chi2(points, yb.match),
                               [yb.problem.chi2(x, yb.match) for x in points], rtol=1e-8)


def test_profile_is_asymmetric_where_the_problem_is():
    """y = x^2 with one datum: the interval is known exactly."""
    result = fit(lambda p: np.array([(p["x"] ** 2 - 4.0) / 1.5]), ["x"], {"x": 1.0},
                 bounds={"x": (0.0, 50.0)})
    p = profile(result, "x")
    assert p.lower == pytest.approx(np.sqrt(4 - 1.5 * Z68), rel=1e-4)
    assert p.upper == pytest.approx(np.sqrt(4 + 1.5 * Z68), rel=1e-4)
    assert p.value - p.lower > 1.15 * (p.upper - p.value)


def test_profile_never_quotes_a_bound():
    # saturating response: large x cannot be excluded
    def residual(p):
        return np.array([np.tanh(p["x"]) - 0.95, np.tanh(p["x"]) - 0.95]) / 0.1
    p = profile(fit(residual, ["x"], {"x": 1.0}, bounds={"x": (0.0, 20.0)}), "x")
    assert p.upper is None and 0 < p.lower < p.value
    assert "not bounded above" in str(p) and "20" not in str(p)
    # an undetermined parameter is bounded on neither side
    open_ = fit(lambda p: (p["a"] + p["b"]) * T - T, ["a", "b"], {"a": 0.2, "b": 0.2},
                bounds={"a": (-5.0, 5.0), "b": (-9.0, 9.0)})
    p = profile(open_, "a")
    assert p.lower is None and p.upper is None


def test_profile_notices_a_better_minimum():
    """From x = -1 of a tilted double well the profile walks into the deeper one."""
    def residual(p):
        return np.array([(p["x"] ** 2 - 1.0) / 1.2, (p["x"] - 1.0) / 2.5])
    local = fit(residual, ["x"], {"x": -1.0}, bounds={"x": (-3.0, 3.0)})
    assert local.values["x"] < 0
    p = profile(local, "x", level=0.95)
    assert p.warnings and "better fit" in p.warnings[0]


def test_leave_one_out_closed_form(line):
    """Linear least squares: the error of an omitted point is r_i / (1 - h_ii)."""
    a = np.column_stack([np.ones(9), T])
    hat = a @ np.linalg.inv(a.T @ a) @ a.T
    r = line.problem.residual(line.x)
    np.testing.assert_allclose(leave_one_out(line).errors, r / (1 - np.diag(hat)), rtol=1e-6)


@pytest.mark.parametrize("offset", ["ground", "common"])
def test_leave_one_out_of_levels(yb, offset):
    """Same as fitting the shorter list by hand and reading off the omitted level."""
    p = yb.problem
    levels = {"2F7/2": [0.0, *p.energies[:3]], "2F5/2": list(p.energies[3:])}
    make = lambda data: LevelFit("Yb3+", data, "D2d", free=yb.free, fixed=p.constant,   # noqa: E731
                                 offset=offset)
    loo = leave_one_out(make(levels).fit("lm", start=yb.values))
    assert len(loo.errors) == (6 if offset == "ground" else 7)
    short = make({"2F7/2": levels["2F7/2"], "2F5/2": levels["2F5/2"][:2]}).fit(
        "lm", start=yb.values)
    e = short.scheme().energies
    seen = np.r_[levels["2F7/2"], levels["2F5/2"][:2]]
    zero = e[0] if offset == "ground" else np.mean(e[:6] - seen)
    assert loo.errors[-1] == pytest.approx(e[6] - zero - levels["2F5/2"][2], abs=1e-5)
    assert loo.rms > yb.rms


def test_refused_when_under_determined(line):
    exact = fit(lambda p: np.array([p["a"] - 1.0, p["b"] - 2.0]), ["a", "b"], {"a": 0.0, "b": 0.0})
    assert exact.dof == 0
    with pytest.raises(ValueError, match="under-determined"):
        leave_one_out(exact)
    with pytest.raises(ValueError, match="dof > 0"):
        bootstrap(exact, 10, kind="residual")
    open_ = fit(lambda p: (p["a"] + p["b"]) * T - T, ["a", "b"], {"a": 0.0, "b": 0.0})
    for function in (bootstrap, leave_one_out, coverage):
        with pytest.raises(ValueError, match="determined"):
            function(open_)
    # only one point fixes b, so its prediction does not exist
    single = fit(lambda p: np.array([p["a"] - 1.0, p["a"] - 1.2, p["b"] - 2.0]), ["a", "b"],
                 {"a": 0.0, "b": 0.0})
    loo = leave_one_out(single)
    assert np.isnan(loo.errors[2]) and np.all(np.isfinite(loo.errors[:2])) and loo.warnings


def test_residual_bootstrap_uses_the_scatter():
    """Sigmas that are ten times too small do not change the residual bootstrap."""
    t = np.linspace(0, 1, 60)
    y = 1 + t + 0.1 * np.random.default_rng(0).normal(size=60)
    result = fit(lambda p: (p["a"] + p["b"] * t - y) / 0.01, ["a", "b"], {"a": 0.0, "b": 0.0})
    boot = bootstrap(result, 400, kind="residual", seed=3)
    for n in result.free:
        assert boot.errors[n] == pytest.approx(result.scaled_errors[n], rel=0.12)
        assert boot.errors[n] > 5 * result.errors[n]


def test_coverage_and_cramer_rao_bound(line, yb):
    for result, n in ((line, 400), (yb, 150)):
        c = coverage(result, n, seed=5)
        assert c.n == n and np.all(np.abs(c.fraction - 0.68) < 3.5 * c.binomial)
        assert np.all(np.abs(c.scatter_ratio - 1) < 3.5 / np.sqrt(2 * n))


def test_same_seed_same_result(line):
    assert np.array_equal(bootstrap(line, 10, seed=7).values, bootstrap(line, 10, seed=7).values)
    assert np.array_equal(mcmc(line, 50, seed=7).samples, mcmc(line, 50, seed=7).samples)
    assert not np.array_equal(mcmc(line, 50, seed=8).samples, mcmc(line, 50, seed=7).samples)


def test_mcmc_reports_failure_to_converge(line):
    chain = mcmc(line, steps=40, seed=0)
    assert not chain.converged and "not converged" in chain.warnings[0]


def test_autocorrelation_and_rhat_of_known_chains():
    """AR(1) with coefficient f: tau = (1 + f)/(1 - f); shifted chains have a large R-hat."""
    rng = np.random.default_rng(0)
    f, x = 0.8, np.zeros((20000, 8, 1))
    noise = rng.normal(size=x.shape)
    for i in range(1, len(x)):
        x[i] = f * x[i - 1] + noise[i]
    assert module._autocorrelation(x)[0] == pytest.approx(9.0, rel=0.1)
    assert module._split_rhat(x)[0] == pytest.approx(1.0, abs=0.01)
    assert module._split_rhat(x + 5 * np.arange(8)[:, None])[0] > 1.5


def test_coverage_gives_no_error_bar_at_a_bound():
    """y = a with a >= 0 and truth 0.1 sigma: refits with y < 0 end at the bound without an error."""
    result = fit(lambda p: np.array([p["a"] - 0.1, p["b"] - 1.0, p["b"] - 1.0]), ["a", "b"],
                 {"a": 0.5, "b": 0.0}, bounds={"a": (0.0, 50.0), "b": (-50.0, 50.0)})
    assert np.isfinite(result.errors["a"])
    c = coverage(result, 400, seed=2)
    # hit: 0 < a < 1.0945, with z = -0.1 ... 0.9945
    expected = norm.cdf(Z68) - norm.cdf(-0.1)
    assert abs(c.fraction[0] - expected) < 3.5 * np.sqrt(expected * (1 - expected) / 400)


def test_residual_bootstrap_without_levels_that_are_alone_with_their_shift():
    """Their residual is 0 by construction: it must neither enter the pool nor the count."""
    free, cf = free_ion("Er3+"), crystal_field("Er3+", "LiYF4")
    names = ["B20", "B40", "B44"]
    fixed = {n: v for n, v in {**free, **cf}.items() if n not in names}
    s = LevelFit("Er3+", [0.0], "D2d", free=names, fixed=fixed).hamiltonian.solve({**free, **cf})
    noise = np.random.default_rng(1).normal(size=8)
    data = {"4I15/2": list(s.multiplet("4I15/2").energies + noise)}
    alone = {m: [float(s.multiplet(m).energies[0])] for m in ("4I13/2", "4I11/2")}

    def run(levels):
        result = LevelFit("Er3+", levels, "D2d", free=names, fixed=fixed, offset="multiplet"
                          ).fit("lm", start={n: cf[n] for n in names})
        return result, bootstrap(result, 20, kind="residual", seed=0)

    (without, a), (with_alone, b) = run(data), run(data | alone)
    assert (with_alone.n_data, with_alone.dof) == (without.n_data, without.dof)
    np.testing.assert_allclose(b.values, a.values, rtol=1e-6)
