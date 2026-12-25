"""Level fits: planted literature parameters, independent minimisers, counting of data,
certificates."""
import json

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from starkfield import Hamiltonian, Ion, LevelFit, free_ion
from starkfield.field import CrystalField, rotate, strength
from starkfield.fit import general
from starkfield.fit.levels import Level
from starkfield.fit.uncertainty import coverage, leave_one_out, profile
from starkfield.freeion import crystal_field, ions
from starkfield.spin_dependent import spin_dependent_operators
from starkfield.symmetry import PointGroup

GROUP = {"LiYF4": "D2d", "LaF3": "C2v"}


def truth(ion, source):
    return free_ion(ion, source), crystal_field(ion, source)


def simulate(hamiltonian, params, labels):
    """{multiplet: energies above the ground level}."""
    s = hamiltonian.solve(params)
    return {m: (s.multiplet(m).energies - s.energies[0]).tolist() for m in labels}


def noisy(data, scale, seed=0):
    rng = np.random.default_rng(seed)
    return {m: [e if e == 0 else e + scale * rng.normal() for e in v] for m, v in data.items()}


@pytest.fixture(scope="module")
def yb():
    """Yb3+ in LiYF4: (Hamiltonian, free ion, crystal field, noise-free levels)."""
    h = Hamiltonian(Ion("Yb3+"), "D2d")
    free, cf = truth("Yb3+", "LiYF4")
    return h, free, cf, simulate(h, {**free, **cf}, ["2F7/2", "2F5/2"])


@pytest.fixture(scope="module")
def yb_small(yb):
    """Three free parameters and levels with noise of 2 cm^-1."""
    _, free, cf, data = yb
    fixed = {**free, "B60": cf["B60"], "B64": cf["B64"]}
    fit = LevelFit("Yb3+", noisy(data, 2.0), "D2d", free=["B20", "B40", "B44"], fixed=fixed,
                   sigma=2.0)
    return fit, fit.fit()


# ------------------------------------------------------------------ planted parameters

@pytest.mark.parametrize("ion, source, labels", [
    ("Er3+", "LiYF4", ["4I15/2", "4I13/2", "4I11/2"]),
    ("Nd3+", "LaF3", ["4I9/2", "4I11/2", "4I13/2", "4F3/2"])])
def test_planted_parameters_from_a_displaced_start(ion, source, labels):
    free, cf = truth(ion, source)
    shell = Ion(ion)
    data = simulate(Hamiltonian(shell, GROUP[source]), {**free, **cf}, labels)
    fit = LevelFit(shell, data, GROUP[source], free=list(cf), fixed=free)
    result = fit.fit("lm", start={n: 1.05 * v + 5 for n, v in cf.items()})
    assert result.values == pytest.approx(cf, abs=1e-5)
    assert result.determined and result.optimality.is_minimum()
    assert result.dof == sum(map(len, data.values())) - 1 - len(cf)


def test_planted_parameters_without_a_start():
    free, cf = truth("Pr3+", "LiYF4")
    ion = Ion("Pr3+")
    data = simulate(Hamiltonian(ion, "D2d"), {**free, **cf}, ["3H4", "3H5", "3H6", "3F2"])
    result = LevelFit(ion, data, "D2d", free=list(cf), fixed=free).fit()
    copies = [result.values, *result.equivalents]
    assert min(max(abs(c.get(n, 0) - v) for n, v in cf.items()) for c in copies) < 1e-5


@pytest.mark.slow
def test_planted_erbium_without_a_start():
    free, cf = truth("Er3+", "LiYF4")
    ion = Ion("Er3+")
    data = simulate(Hamiltonian(ion, "D2d"), {**free, **cf}, ["4I15/2", "4I13/2", "4I11/2"])
    result = LevelFit(ion, data, "D2d", free=list(cf), fixed=free).fit()
    assert min(max(abs(c.get(n, 0) - v) for n, v in cf.items())
               for c in [result.values, *result.equivalents]) < 1e-5


@pytest.mark.parametrize("method", ["multistart", "stages"])
def test_workers_and_time_limit_of_level_fits(yb, method):
    _, free, cf, data = yb
    fit = LevelFit("Yb3+", data, "D2d", free=["zeta", "B20", "B40", "B44", "B64"],
                   fixed={"B60": cf["B60"]})
    options = dict(method=method, start={"zeta": 2850.0}, n_starts=12)
    one, two = fit.fit(**options), fit.fit(workers=2, **options)
    assert two.values == pytest.approx(one.values, abs=1e-6) and two.refined == one.refined
    assert [m.found for m in two.minima] == [m.found for m in one.minima]
    short = fit.fit(max_seconds=1e-9, **options)
    assert any("ended the search after 1 of 13 starts" in w for w in short.warnings)


def test_free_ion_and_crystal_field_in_stages(yb):
    _, free, cf, data = yb
    fit = LevelFit("Yb3+", data, "D2d", free=["zeta", "B20", "B40", "B44", "B64"],
                   fixed={"B60": cf["B60"]})
    result = fit.fit("stages", start={"zeta": 2850.0}, n_starts=40)
    assert result.chi2 < 1e-9 and result.values["zeta"] == pytest.approx(free["zeta"], abs=0.5)
    with pytest.raises(ValueError, match="both kinds"):
        LevelFit("Yb3+", data, "D2d", free=["B20"], fixed=free).fit("stages")


def test_default_bounds_contain_the_published_parameters():
    """The variance rule must not exclude real crystals: every ion of both sets."""
    for source, labels in (("LiYF4", None), ("LaF3", None)):
        for name in ("Pr3+", "Nd3+", "Er3+", "Tm3+", "Yb3+"):
            if name not in ions(source):
                continue
            free, cf = truth(name, source)
            ion = Ion(name)
            h = Hamiltonian(ion, GROUP[source])
            labels = [m.label for m in h.solve({**free, **cf}).multiplets()[:4]]
            fit = LevelFit(ion, simulate(h, {**free, **cf}, labels), GROUP[source],
                           free=list(cf), fixed=free)
            for n, lo, hi in zip(fit.problem.names, fit.problem.lo, fit.problem.hi):
                assert lo < cf[n] < hi, (source, name, n)


# ------------------------------------------------------------------ derivatives and minimiser

def g_data(h, params, shift=0.0):
    s = h.solve(params)
    out = []
    for i, e in enumerate(s.relative):
        t = s.g_tensor(i)
        g = {"z": t.along([0, 0, 1]) + shift, "x": t.along([1, 0, 0]),
             (1, 1, 1): t.along([1, 1, 1])}
        out.append(Level(e, multiplet="2F7/2" if i < 4 else "2F5/2",
                         g=t.values if i % 2 else g, g_sigma=0.01))
    return out


@pytest.mark.parametrize("offset", ["ground", "common", "multiplet", None])
def test_jacobian_is_the_derivative(yb, offset):
    """Energies, g along directions and principal g, with ties and every kind of shift."""
    _, free, cf, _ = yb
    h = Hamiltonian(Ion("Yb3+"), "C2v")
    field = crystal_field("Yb3+", "LaF3")
    data = g_data(h, {**free, **field})
    fit = LevelFit("Yb3+", data, "C2v", free=["zeta", "B20", "B22", "B44"], offset=offset,
                   fixed={n: field[n] for n in ("B40", "B42", "B60", "B64", "B66")},
                   ties={"B62": {"B22": 0.7, "B60": 0.2}})
    p = fit.problem
    x = np.array([2900.0, -200.0, -90.0, 400.0])
    match = p.match(x)
    numeric = np.array([(p.residual(x + d, match) - p.residual(x - d, match)) / 2e-2
                        for d in 1e-2 * np.eye(4)]).T
    assert np.abs(numeric).max() > 0.1
    np.testing.assert_allclose(p.jacobian(x, match), numeric, atol=1e-6)


def independent_chi2(h, fixed, names, data, sigma):
    """Ground-referenced chi2 from the full 14 x 14 matrix; every Kramers level is observed."""
    target = np.sort(np.concatenate(list(data.values())))

    def chi2(x):
        e = np.linalg.eigvalsh(h.matrix({**fixed, **dict(zip(names, x))}))[::2]
        return np.sum((e - e[0] - target) ** 2) / sigma**2
    return chi2


def test_minimum_and_covariance_agree_with_independent_calculation(yb, yb_small):
    h, free, cf, data = yb
    _, result = yb_small
    fixed = {**free, "B60": cf["B60"], "B64": cf["B64"]}
    chi2 = independent_chi2(h, fixed, result.free, noisy(data, 2.0), 2.0)
    start = np.array([cf[n] for n in result.free])
    best = minimize(chi2, start, method="Nelder-Mead",
                    options=dict(xatol=1e-7, fatol=1e-12, maxiter=4000, maxfev=4000))
    assert result.chi2 == pytest.approx(best.fun, abs=1e-7)
    np.testing.assert_allclose(np.abs(result.x), np.abs(best.x), atol=1e-3)
    # J from differences of the levels of the full matrix
    def levels(x):
        e = np.linalg.eigvalsh(h.matrix({**fixed, **dict(zip(result.free, x))}))[::2]
        return (e - e[0])[1:] / 2.0
    j = np.array([(levels(result.x + d) - levels(result.x - d)) / 0.02 for d in 0.01 * np.eye(3)]).T
    np.testing.assert_allclose(result.covariance, np.linalg.inv(j.T @ j), rtol=1e-4)


# ------------------------------------------------------------------ what the data determine

def test_ytterbium_without_g_values_has_no_error_bars(yb):
    h = Hamiltonian(Ion("Yb3+"), "C2v")
    free, cf = truth("Yb3+", "LaF3")
    params = {**free, **cf}
    data = simulate(h, params, ["2F7/2", "2F5/2"])
    start = {n: 1.02 * v for n, v in cf.items()}
    result = LevelFit("Yb3+", data, "C2v", free=list(cf), fixed=free).fit("lm", start=start)
    assert result.chi2 < 1e-12 and result.dof == -3
    assert np.all(np.isnan(list(result.errors.values()))) and np.isnan(result.sigma)
    assert len(result.identifiability.undetermined) == 3
    text = result.summary()
    assert "no error bars" in text and "g values" in text and "under-determined" in text
    # the named combinations really leave the levels unchanged: only a second-order effect
    levels = lambda p: h.solve(p).relative                                           # noqa: E731
    for combination in result.identifiability.undetermined:
        def move(step):
            moved = {n: v + step * combination.get(n, 0) for n, v in result.params.items()}
            return np.abs(levels(moved) - levels(result.params)).max()
        assert move(1.0) < 0.05
        assert move(1.0) == pytest.approx(4 * move(0.5), rel=0.1)

    with_g = LevelFit("Yb3+", g_data(h, params), "C2v", free=list(cf), fixed=free)
    result = with_g.fit("lm", start=start)
    assert result.determined and np.all(np.isfinite(list(result.errors.values())))
    # directions x and z were given, so the axes are fixed too
    assert result.values == pytest.approx(cf, abs=1e-3)


def test_singular_problem_with_enough_data():
    """2F7/2 alone: zeta moves no gap, whatever the number of data."""
    free, cf = truth("Yb3+", "LiYF4")
    ion = Ion("Yb3+", basis="multiplet")
    data = simulate(Hamiltonian(ion, "D2d"), cf, ["2F7/2"])
    fit = LevelFit(ion, data, "D2d", free=["zeta", "B20"],
                   fixed={n: v for n, v in cf.items() if n != "B20"})
    result = fit.fit("lm", start={"zeta": free["zeta"], "B20": 400.0})
    assert result.dof == 1 and not result.determined
    assert result.identifiability.undetermined == [{"zeta": 1.0}]
    assert "zeta has no effect on the data" in result.summary()
    assert np.all(np.isnan(result.covariance))


def test_zero_level_is_not_a_datum(yb):
    _, free, cf, data = yb
    data = noisy(data, 2.0)
    fixed = {**free, "B60": cf["B60"], "B64": cf["B64"]}
    start = {n: cf[n] for n in ("B20", "B40", "B44")}

    def run(levels, **options):
        return LevelFit("Yb3+", levels, "D2d", free=list(start), fixed=fixed, **options
                        ).fit("lm", start=start)
    listed = run(data)
    omitted = run({"2F7/2": data["2F7/2"][1:], "2F5/2": data["2F5/2"]})
    measured = {"2F7/2": [Level(0, sigma=1e-6), *data["2F7/2"][1:]], "2F5/2": data["2F5/2"]}
    precise = run(measured, offset="ground")
    # by default ("auto") such a zero is a datum; one this precise pins the shift
    pinned = run(measured)
    assert (pinned.offset, pinned.n_data, pinned.dof) == ("common", 7, 3)
    assert pinned.chi2 == pytest.approx(listed.chi2)
    for other in (omitted, precise):
        assert (other.n_data, other.dof) == (listed.n_data, listed.dof) == (6, 3)
        assert other.chi2 == pytest.approx(listed.chi2) and other.bic == pytest.approx(listed.bic)
    # a fitted shift uses up one datum, so 7 levels with a shift have the same dof
    common = run(data, offset="common")
    assert (common.n_data, common.n_offsets, common.dof) == (7, 1, 3)
    assert common.chi2 < listed.chi2
    assert run(data, offset="multiplet").dof == 2


def test_as_many_data_as_parameters(yb):
    _, free, cf, data = yb
    fixed = {n: v for n, v in {**free, **cf}.items() if n not in ("B20", "B40", "B44")}
    start = {n: cf[n] for n in ("B20", "B40", "B44")}

    def run(sigma):
        fit = LevelFit("Yb3+", {"2F7/2": data["2F7/2"]}, "D2d", free=list(start), fixed=fixed,
                       sigma=sigma)
        return fit.fit("lm", start={n: v + 3 for n, v in start.items()})
    one, three = run(1.0), run(3.0)
    assert one.dof == 0 and np.isnan(one.sigma)
    assert all(np.isnan(v) for v in one.scaled_errors.values())
    for n in start:
        assert three.errors[n] == pytest.approx(3 * one.errors[n], rel=1e-5) and one.errors[n] > 0


def test_rms_and_sigma(yb_small):
    _, result = yb_small
    d = np.array([row["difference"] for row in result.table()[1:]])
    assert result.rms == pytest.approx(np.sqrt(np.sum(d**2) / 6))
    assert result.sigma == pytest.approx(np.sqrt(np.sum(d**2) / 3))
    assert result.chi2 == pytest.approx(np.sum(d**2) / 4)
    assert result.aic == pytest.approx(result.chi2 + 6)


# ------------------------------------------------------------------ assignment

def test_irrep_labels_change_the_assignment(yb):
    """A label that contradicts the energy order must be obeyed."""
    h, free, cf, data = yb
    fixed = {n: v for n, v in {**free, **cf}.items() if n != "B20"}
    s = h.solve({**free, **cf})
    order = s.irreps[1:4]                                   # E3/2, E1/2, E3/2 of the upper levels
    assert len(set(order)) == 2

    def run(labels):
        levels = [Level(0.0), *(Level(e, irrep=i) for e, i in zip(data["2F7/2"][1:], labels))]
        fit = LevelFit("Yb3+", {"2F7/2": levels}, "D2d", free=["B20"], fixed=fixed)
        return fit.fit("lm", start={"B20": cf["B20"]})
    right, wrong = run(order), run([order[1], order[0], order[2]])
    assert right.chi2 < 1e-12 and wrong.chi2 > 100
    assert [r["irrep"] for r in wrong.table()[1:]] == [order[1], order[0], order[2]]


def test_missing_level_is_found(yb):
    """The position in the list says nothing; the fit finds which level is missing."""
    _, free, cf, data = yb
    levels = {"2F7/2": [0, None, *data["2F7/2"][2:]], "2F5/2": data["2F5/2"]}
    start = {n: cf[n] for n in ("B20", "B40", "B44")}
    fixed = {n: v for n, v in {**free, **cf}.items() if n not in start}
    result = LevelFit("Yb3+", levels, "D2d", free=list(start), fixed=fixed).fit(
        "lm", start={n: 1.01 * v for n, v in start.items()})
    assert result.dof == 2 and result.values == pytest.approx(start, abs=1e-5)


# ------------------------------------------------------------------ searches and certificate

def test_other_searches(yb_small):
    """Each ends in a true local minimum, never below the best one; evolution finds the best."""
    fit, best = yb_small
    for method, options in (("de", {}), ("basinhopping", dict(n_starts=10)),
                            ("annealing", dict(maxiter=200))):
        result = fit.fit(method, seed=1, **options)
        assert result.optimality.is_minimum() and result.chi2 > best.chi2 - 1e-9, method
        if method == "de":
            assert result.chi2 == pytest.approx(best.chi2, abs=1e-6)
    again = fit.fit()
    assert np.array_equal(again.x, best.x) and again.chi2 == best.chi2


def test_certificate(yb_small):
    fit, result = yb_small
    result = fit.certify(result, max_seconds=30)
    cert = result.certificate
    assert cert.finished and cert.covers_all
    assert cert.lower_bound <= result.chi2 <= min(m.chi2 for m in result.minima) + 1e-9
    assert result.chi2 - cert.lower_bound <= 2e-3 * result.chi2
    assert cert.chi2 == pytest.approx(result.chi2, abs=1e-6)
    said = result.statements()
    assert "certified for all parameter values" in said["global_minimum"]


def test_certificate_of_a_smaller_box_names_the_box(yb_small):
    """The claim must not be read as one about the wider bounds of the fit."""
    fit, best = yb_small
    around = {n: (v - 40.0, v + 40.0) for n, v in best.values.items()}
    result = fit.certify(fit.fit("lm", start=best.values), box=around, max_seconds=30)
    said = result.statements()["global_minimum"]
    assert result.certificate.finished and not result.certificate.covers_all
    assert "inside the bounds" not in said and f"<= B20 <= {around['B20'][1]:.6g}" in said


@pytest.mark.parametrize("options", [
    dict(offset="common"), dict(offset="multiplet"), dict(offset=None), dict(irreps=True),
    dict(group=None), dict(missing=True), dict(ties={"B40": {"B20": -1.2, "B60": 1.0}})])
def test_certificate_describes_the_same_problem(yb, options):
    """Its chi2 at the solution, from its own blocks, equals that of the fit in every setting."""
    h, free, cf, data = yb
    s = h.solve({**free, **cf})
    zero = s.energies[0] if options.get("offset", "ground") is None else 0.0
    levels = {m: [Level(e + zero, sigma=1 + 0.1 * i) for i, e in enumerate(v)]
              for m, v in noisy(data, 2.0, seed=1).items()}
    options = dict(options)
    if options.pop("irreps", False):
        flat = iter(s.irreps)
        levels = {m: [Level(v.energy, v.sigma, irrep=next(flat)) for v in lev]
                  for m, lev in levels.items()}
    if options.pop("missing", False):
        del levels["2F7/2"][2]
    ties = options.get("ties", {})
    names = [n for n in ("B20", "B40") if n not in ties]
    fixed = {n: v for n, v in {**free, **cf}.items() if n not in (*names, *ties)}
    fit = LevelFit("Yb3+", levels, options.pop("group", "D2d"), free=names, fixed=fixed, **options)
    result = fit.certify(fit.fit("lm", start={n: cf[n] for n in names}), max_seconds=20)
    cert = result.certificate
    assert cert.finished and cert.chi2 == pytest.approx(result.chi2, rel=1e-6)
    assert cert.lower_bound <= result.chi2
    assert result.values["B20"] == pytest.approx(cf["B20"], abs=30)


def test_local_fit_from_a_bad_start(yb_small):
    fit, best = yb_small
    worse = max(best.minima, key=lambda m: m.chi2)
    assert worse.chi2 > best.chi2 + 100
    start = {n: worse.params[n] for n in best.free}
    result = fit.fit("lm", start=start)
    assert result.chi2 > best.chi2 + 100 and result.optimality.is_minimum()
    assert "only a local minimum" in result.summary()
    rescued = fit.certify(result, max_seconds=30)           # the certificate exposes it
    assert rescued.chi2 == pytest.approx(best.chi2, abs=1e-6)
    assert any("better minimum" in w for w in rescued.warnings)


def test_bound_is_reported(yb_small, yb):
    fit, best = yb_small
    _, free, cf, data = yb
    limit = best.values["B20"] - 30
    tight = LevelFit("Yb3+", noisy(data, 2.0), "D2d", free=best.free, sigma=2.0,
                     fixed={**free, "B60": cf["B60"], "B64": cf["B64"]},
                     bounds={"B20": (0.0, limit)})
    result = tight.fit("lm", start={**best.values, "B20": limit - 5})
    assert result.optimality.active == ["B20"]
    assert result.values["B20"] == pytest.approx(limit, abs=0.01)
    assert np.isnan(result.errors["B20"]) and result.errors["B40"] > 0
    assert any("At a bound: B20" in w for w in result.warnings)


# ------------------------------------------------------------------ parameters, input and output

def test_ties_to_free_and_fixed_parameters():
    free, cf = truth("Pr3+", "LiYF4")
    ion = Ion("Pr3+")
    data = simulate(Hamiltonian(ion, "D2d"), {**free, **cf}, ["3H4", "3H5", "3F2"])
    fixed = {n: v for n, v in {**free, **cf}.items()
             if n not in ("M0", "M2", "M4", "P2", "P4", "P6", "B20", "B44")}
    fit = LevelFit(ion, data, "D2d", free=["B20", "M0"], fixed=fixed | {"P2": free["P2"]},
                   ties={"M2": {"M0": 0.56}, "M4": {"M0": 0.38},
                         "P4": {"P2": 0.75}, "P6": {"P4": 0.5 / 0.75},
                         "B44": {"B20": cf["B44"] / cf["B20"]}})
    result = fit.fit("lm", start={"B20": 480.0, "M0": 1.0})
    expected = {**free, **cf}
    assert result.chi2 < 1e-10
    assert result.params == pytest.approx(expected, abs=1e-5)


def test_extra_operator_is_fitted_and_certified(yb):
    """A spin-dependent operator is one more linear parameter."""
    _, free, cf, _ = yb
    ion = Ion("Yb3+")
    extra = {"W34_0": spin_dependent_operators(ion, "D2d")["W34_0"]}
    truth = {"B20": cf["B20"], "W34_0": 60.0}
    fixed = {**free, **cf}
    del fixed["B20"]
    data = simulate(Hamiltonian(ion, "D2d", extra=extra), {**fixed, **truth}, ["2F7/2", "2F5/2"])
    fit = LevelFit(ion, data, "D2d", free=list(truth), fixed=fixed, extra=extra)
    result = fit.certify(fit.fit("lm", start={"B20": 400.0, "W34_0": 0.0}), max_seconds=20)
    assert result.values == pytest.approx(truth, abs=1e-5) and result.equivalents == []
    assert result.certificate.finished and result.certificate.lower_bound <= result.chi2


def test_group_ties_are_built_in():
    ion = Ion("Yb3+")
    h = Hamiltonian(ion, "Oh")
    params = {"zeta": 2900.0, "B40": 900.0, "B60": 100.0}
    data = simulate(h, params, ["2F7/2", "2F5/2"])
    result = LevelFit(ion, data, "Oh", free=["B40", "B60"], fixed={"zeta": 2900.0}).fit()
    assert result.values == pytest.approx({"B40": 900.0, "B60": 100.0}, abs=1e-5)
    assert result.params["B44"] == pytest.approx(np.sqrt(5 / 14) * 900.0)


def test_truncated_basis_with_a_free_ion_parameter():
    free, cf = truth("Er3+", "LiYF4")
    ion = Ion("Er3+")
    h = Hamiltonian(ion, "D2d", truncate=20000)
    data = simulate(h, {**free, **cf}, ["4I15/2", "4I13/2"])
    fixed = {n: v for n, v in {**free, **cf}.items() if n not in ("zeta", "B20")}
    fit = LevelFit(ion, data, "D2d", free=["zeta", "B20"], fixed=fixed, truncate=20000)
    result = fit.fit("lm", start={"zeta": 2370.0, "B20": 300.0})
    assert result.values == pytest.approx({"zeta": free["zeta"], "B20": cf["B20"]}, abs=1e-3)
    assert any("truncated basis" in w for w in result.warnings)


def test_wrong_input(yb):
    _, free, cf, data = yb

    def make(levels=data, free_names=("B20",), **options):
        return LevelFit("Yb3+", levels, "D2d", free=list(free_names), **{"fixed": free} | options)
    for options, text in [
            (dict(free_names=["B22"]), "not allowed"), (dict(free_names=["E0"]), "offset='common'"),
            (dict(free_names=["zeta"]), "given twice"), (dict(fixed={}), "free-ion"),
            (dict(ties={"B44": {"B60": 1.0}}), "neither free nor fixed"),
            (dict(ties={"B44": {"B40": 1.0}, "B40": {"B44": 1.0}}), "circular"),
            (dict(offset="first"), "offset must be"), (dict(bounds={"B40": (0, 1)}), "not free"),
            (dict(levels={"2F7/2": [0, 1, 2, 3, 4]}), "has only 4"),
            (dict(levels={"2F7/2": [None]}), "no observed"),
            (dict(levels={"2F7/2": [0.0], "2F5/2": [0.0, 100.0]}), "offset='multiplet'"),
            (dict(levels=[Level(10.0, irrep="A1")]), "available"),
            (dict(levels=[Level(10.0, g=[1, 2, 3])]), "g_sigma")]:
        with pytest.raises(ValueError, match=text):
            make(**options)
    with pytest.raises(ValueError, match="start"):
        make().fit("lm")
    with pytest.raises(ValueError, match="not g values"):
        make([Level(0.0, g={"z": 1.0}, g_sigma=0.1), 200.0]).certify()


def test_reports(yb_small):
    fit, result = yb_small
    d = json.loads(json.dumps(result.to_dict()))
    assert d["dof"] == 3 and d["values"]["B20"] == result.values["B20"]
    assert result.to_latex().count(r"\\") == 6
    text = result.summary()
    for start in ("Best fit found:", "Global minimum:", "Parameters:"):
        assert start in text
    calculated = result.scheme().relative
    np.testing.assert_allclose([r["calculated"] for r in result.table()], calculated, atol=1e-8)
    seen = []
    fit.fit(n_starts=3, callback=lambda *a: seen.append(a))
    assert [a[1] for a in seen] == [1, 2, 3]


# ------------------------------------------------------------------ what a certificate may claim

YB = Ion("Yb3+", basis="multiplet")
YB_LEVELS = {"2F7/2": [0, 231, 396, 491]}
YB_FIXED = {"B44": -843.0, "B60": -23.0, "B64": -512.0}


def label_above_the_ground(b20, **fixed):
    """Yb3+ fit in which the level called zero is the first excited one at the true parameters."""
    s = Hamiltonian(YB, "D2d").solve({"B20": b20, **fixed})
    assert s.irreps[0] != s.irreps[1]
    levels = [Level(e - s.energies[1], irrep=i) for e, i in zip(s.energies, s.irreps)][1:]
    return LevelFit(YB, {"2F7/2": levels}, "D2d", free=["B20"], fixed=fixed,
                    bounds={"B20": (-900, 900)})


def scan(fit, result=None):
    """Lowest chi2 on a grid of B20 with the right ground level; at the assignment of ``result``."""
    p, lowest = fit.problem, np.inf
    for x in np.linspace(-900, 900, 1801)[:, None]:
        match = p.match(x) if result is None else result.match
        s = p.solve(x)
        if s.irreps[0] == p.zero.irrep:
            lowest = min(lowest, p.chi2(x, match))
    return lowest


@pytest.mark.parametrize("b20, fixed", [
    (538.3793365646927, {"B40": -301.06967678322326, "B44": 453.99586938354537}),
    (407.8578252376906, {"B40": 15.193410434415, "B44": 506.5333306799198}),
    (-285.0063446998782, {"B40": -126.09789723367157, "B44": 263.55274202439466})])
def test_certificate_and_ground_level_never_contradict(b20, fixed):
    """chi2 = 0 exists only where another level is the ground level."""
    fit = label_above_the_ground(b20, **fixed)
    assert fit.problem.chi2(np.array([b20])) < 1 < scan(fit)
    outcomes = set()
    for start in np.linspace(-880, 880, 12):
        result = fit.certify(fit.fit("lm", start={"B20": start}), max_seconds=10)
        cert, first = result.certificate, result.summary().splitlines()[0]
        reference = result.problem._indices(result.scheme().irreps, result.match)[0]
        outcomes.add(cert is None)
        if reference:
            assert cert is None and "certified" not in result.statements()["global_minimum"][:9]
            assert "ground level" in first
            assert any(w.startswith("No certificate") for w in result.warnings)
        elif cert is not None:
            assert cert.lower_bound <= min(result.chi2, scan(fit, result)) + 1e-6
            for text in (result.statements()["global_minimum"], cert.summary()):
                assert "the level observed at zero is the calculated ground level" in text
    assert True in outcomes


def test_result_below_its_own_bound_is_an_error(monkeypatch, yb_small):
    from starkfield.fit import levels as module
    fit, result = yb_small

    def wrong(*args, **options):
        cert = certify(*args, **options)
        cert.lower_bound = result.chi2 + 1
        return cert
    certify = module.certify
    monkeypatch.setattr(module, "certify", wrong)
    with pytest.raises(RuntimeError, match="below the lower bound"):
        fit.certify(result, max_seconds=20)


def test_box_wider_than_the_bounds():
    fit = LevelFit(YB, YB_LEVELS, "D2d", free=["B20", "B40"], fixed=YB_FIXED,
                   bounds={"B20": (-1500, -900), "B40": (-100, 100)})
    before = fit.fit()
    assert before.chi2 > 1e4
    box = {"B20": (-1500.0, 1500.0), "B40": (-1500.0, 1500.0)}
    result = fit.certify(before, box=box, max_seconds=20)
    free = LevelFit(YB, YB_LEVELS, "D2d", free=["B20", "B40"], fixed=YB_FIXED).fit()
    assert result.chi2 == pytest.approx(free.chi2, rel=1e-6) and result.bounds == box
    assert result.statements()["global_minimum"].startswith("certified")
    assert before.certificate is None and before.bounds["B20"] == (-1500, -900)


def test_box_without_the_best_fit(yb_small):
    """The fit returned with a certificate lies in the certified box."""
    fit, best = yb_small
    box = {"B20": (best.values["B20"] + 20, best.values["B20"] + 60)}
    result = fit.certify(best, box=box, max_seconds=20)
    assert box["B20"][0] <= result.values["B20"] <= box["B20"][1]
    assert result.certificate.lower_bound <= result.chi2 and result.chi2 > best.chi2
    assert result.optimality.active == ["B20"]


def test_certified_only_if_the_gap_is_within_the_tolerance(yb_small):
    fit, result = yb_small
    result = fit.certify(result, max_seconds=20)
    assert result.statements()["global_minimum"].startswith("certified")
    result.certificate.lower_bound = result.chi2 - 1.0
    said = result.statements()["global_minimum"]
    assert said.startswith("not certified") and "1 above" in said


def test_stated_symmetry_is_named_as_a_condition():
    fit = LevelFit(YB, YB_LEVELS, "D2d", free=["B20", "B40", "B44"], fixed={"B60": -23.0})
    stated = fit.certify(symmetries=[[1, 1, -1]], max_seconds=15)
    derived = fit.certify(max_seconds=15)
    assert "conditional" in stated.statements()["global_minimum"]
    assert "conditional" not in derived.statements()["global_minimum"]


def test_no_certificate_if_the_assignment_does_not_settle(monkeypatch, yb_small):
    from starkfield.fit import levels as module
    fit, best = yb_small
    worse = max(best.minima, key=lambda m: m.chi2)
    result = fit.fit("lm", start={n: worse.params[n] for n in best.free})
    count = iter(range(100))
    monkeypatch.setattr(module, "is_better", lambda *a: True)
    monkeypatch.setattr(module, "_same_levels", lambda *a: next(count) < 0)
    result = fit.certify(result, max_seconds=5)
    assert result.certificate is None and any("kept changing" in w for w in result.warnings)


def test_zero_with_a_sigma_is_pointed_out():
    def notes(zero, offset="ground"):
        fit = LevelFit(YB, [zero, 231.0, 396.0, 491.0], "D2d", free=["B20", "B40"],
                       fixed=YB_FIXED, offset=offset)
        return [w for w in fit.fit(n_starts=4).warnings if "offset='common'" in w]
    assert len(notes(Level(0.0, sigma=1.0))) == 1
    assert not notes(0.0) and not notes(Level(0.0, sigma=1.0), "common")


@pytest.mark.parametrize("zero, others, used", [
    (0.0, [], "ground"),
    (Level(0.0), [], "ground"),
    (Level(0.0, sigma=0.5), [], "common"),
    (0.0, [Level(231.0, sigma=0.5)], "ground"),          # only the sigma of the zero decides
    (None, [], "ground"),                                # nothing observed at 0
])
def test_auto_offset(zero, others, used):
    levels = [zero, *(others or [231.0]), 396.0, 491.0]
    options = dict(free=["B20", "B40"], fixed=YB_FIXED)
    for chosen in ({}, {"offset": "auto"}):
        result = LevelFit(YB, levels, "D2d", **options, **chosen).fit(n_starts=4)
        explicit = LevelFit(YB, levels, "D2d", offset=used, **options).fit(n_starts=4)
        assert result.offset == used == result.to_dict()["offset"]
        assert f"Zero of energy: offset='{used}'" in result.summary()
        assert (result.n_data, result.n_offsets, result.dof) == (
            explicit.n_data, explicit.n_offsets, explicit.dof)
        assert result.chi2 == pytest.approx(explicit.chi2, rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("offset", ["ground", "common", "multiplet", None])
def test_explicit_offset_is_kept(offset):
    for zero in (0.0, Level(0.0, sigma=1.0)):
        levels = {"2F7/2": [zero, 231.0, 396.0, 491.0]}
        result = LevelFit("Yb3+", levels, "D2d", free=["B20", "B40"],
                          fixed={**YB_FIXED, "zeta": 2900.0}, offset=offset).fit(n_starts=4)
        assert result.offset == offset
        assert f"Zero of energy: offset={offset!r}" in result.summary()


def test_auto_offset_with_a_zero_in_two_multiplets():
    """Energies within each multiplet: one common shift would be wrong, so they are refused."""
    levels = {"2F7/2": [Level(0.0, sigma=1.0), 231.0], "2F5/2": [Level(0.0, sigma=1.0), 100.0]}
    with pytest.raises(ValueError, match="offset='multiplet'"):
        LevelFit("Yb3+", levels, "D2d", free=["B20"], fixed={"zeta": 2900.0})


def test_shared_error_of_the_ground_level():
    """All four levels measured with sigma 1: only the common shift gives honest intervals."""
    options = dict(free=["B20", "B40"], fixed=YB_FIXED)
    best = LevelFit(YB, YB_LEVELS, "D2d", **options).fit(n_starts=10)
    levels, rng, hits = best.scheme().relative, np.random.default_rng(0), {}
    noise = rng.normal(size=(150, 4))
    for offset in ("ground", "common"):
        hits[offset] = []
        for row in noise:
            y = levels + row
            fit = LevelFit(YB, {"2F7/2": list(y - y[0])}, "D2d", offset=offset, **options)
            r = fit.fit("lm", start=best.values)
            hits[offset].append(abs(r.values["B40"] - best.values["B40"]) <= r.errors["B40"])
    assert np.mean(hits["ground"]) < 0.55
    assert abs(np.mean(hits["common"]) - 0.683) < 3.5 * np.sqrt(0.683 * 0.317 / 150)


def test_first_order_zero_is_not_called_no_effect():
    """The levels depend on B44^2, so B44 = 0 has no first-order effect but is well bounded."""
    data = simulate(Hamiltonian(YB, "D2d"), {"B20": 300.0, "B40": -200.0}, ["2F7/2"])
    fit = LevelFit(YB, data, "D2d", free=["B20", "B40", "B44"])
    result = fit.fit("lm", start={"B20": 310.0, "B40": -190.0, "B44": 0.0})
    said = result.statements()["parameters"]
    assert "B44 has no first-order effect" in said and "likelihood profile" in said
    assert "no effect on the data" not in said and "more independent" not in said
    limits = profile(result, "B44")
    assert -100 < limits.lower < 0 < limits.upper < 100


def test_parameters_at_a_bound_are_not_called_determined():
    fit = LevelFit(YB, YB_LEVELS, "D2d", free=["B20", "B40"], fixed=YB_FIXED,
                   bounds={"B20": (-1500, -900)})
    result = fit.fit(n_starts=10)
    said = result.statements()["parameters"]
    assert result.optimality.active == ["B20"]
    assert "all determined" not in said and "B20" in said and "no error bar" in said


def test_moving_basis_has_no_certificate():
    free, cf = truth("Er3+", "LiYF4")
    fixed = {n: v for n, v in {**free, **cf}.items() if n not in ("zeta", "B20")}
    fit = LevelFit("Er3+", {"4I15/2": [0.0, 20.0, 30.0, 60.0]}, "D2d", free=["zeta", "B20"],
                   fixed=fixed, truncate=20000)
    result = fit.fit("lm", start={"zeta": 2370.0, "B20": 300.0})
    with pytest.raises(ValueError, match="fixed free-ion parameters"):
        fit.certify(result)


def test_g_slopes_do_not_depend_on_the_energy_scale():
    """g depends on ratios of parameters: dG/dx at parameters s x is dG/dx at x, over s."""
    from types import SimpleNamespace

    from starkfield.fit.levels import _LevelProblem
    h = Hamiltonian(Ion("Yb3+", basis="multiplet"), "D2d")
    names = ["B20", "B40", "B44"]
    x = np.array([300.0, -400.0, 250.0])
    problem = SimpleNamespace(hamiltonian=h, vary=names, matrix=np.eye(3))

    def slopes(s, i):
        return _LevelProblem.g_slopes(problem, h.solve(dict(zip(names, s * x))), i) * s

    for i in range(4):
        step = 1e-3 * np.eye(3)
        numeric = [(h.solve(dict(zip(names, x + d))).g_tensor(i).G
                    - h.solve(dict(zip(names, x - d))).g_tensor(i).G) / 2e-3 for d in step]
        assert np.abs(slopes(1.0, i)).max() > 1e-4
        assert slopes(1.0, i) == pytest.approx(np.array(numeric), abs=1e-8)
        assert slopes(1e-9, i) == pytest.approx(slopes(1.0, i), rel=1e-8, abs=1e-11)


@pytest.mark.parametrize("start", [0.0, 1e-5, 1e-2])
def test_parameter_with_a_quadratic_effect_has_no_linear_error(start):
    """Yb3+ in an axial field: the levels change with B44^2, at 20 cm^-1 by only half a cm^-1."""
    p = {"zeta": 2900.0, "B20": 250.0, "B40": -400.0, "B44": 0.0, "B60": 300.0, "B64": 0.0}
    ion = Ion("Yb3+")
    data = simulate(Hamiltonian(ion, "D2d"), p, ("2F7/2", "2F5/2"))
    free = ["B20", "B40", "B44", "B60"]
    fit = LevelFit(ion, data, "D2d", free=free, fixed={"zeta": 2900.0, "B64": 0.0})
    result = fit.fit("lm", {n: p[n] for n in free} | {"B44": start})
    assert not result.determined and np.isnan(result.errors["B44"])
    assert "B44 has no first-order effect" in result.summary()
    limits = profile(result, "B44")
    assert limits.upper == pytest.approx(-limits.lower, rel=1e-3)
    # at the limit chi2 with the others held must exceed the threshold: they can only lower it
    x = result.x + (np.array(free) == "B44") * limits.upper
    assert fit.problem.chi2(x) > limits.delta
    x = result.x + (np.array(free) == "B44") * limits.upper / 5
    assert fit.problem.chi2(x) < limits.delta


def test_level_fit_without_data_is_refused():
    fit = LevelFit("Yb3+", [0.0], "D2d", free=["B20"], fixed={"zeta": 2900.0})
    with pytest.raises(ValueError, match="no data"):
        fit.fit("lm", {"B20": 100.0})


def test_fit_of_g_values_alone_has_no_rms():
    fit = LevelFit("Yb3+", [Level(0.0, g={"z": 1.0, "x": 3.0}, g_sigma=0.1)], "D2d", free=["B20"],
                   fixed={"zeta": 2900.0, "B40": -400.0, "B60": 300.0})
    text = fit.fit("lm", {"B20": 100.0})
    assert "nan" not in text.statements()["best_fit"] and "nan" not in text.to_latex()


def test_certified_fit_does_not_ask_for_more_starts():
    """A certificate replaces what the summary says about the number of starts."""
    p = {"B20": 200.0, "B40": -500.0, "B44": -800.0, "B60": -30.0, "B64": -300.0}
    ion = Ion("Yb3+", basis="multiplet")
    data = simulate(Hamiltonian(ion, "D2d"), p, ("2F7/2",))
    fit = LevelFit(ion, data, "D2d", free=["B20", "B40"],
                   fixed={n: p[n] for n in ("B44", "B60", "B64")})
    good = fit.fit(n_starts=20)
    good.warnings.append("Only one of 20 starts reached this minimum; more starts (n_starts) may "
                         "find a better one.")
    side = max(good.minima, key=lambda m: m.chi2)
    assert side.chi2 > good.chi2 + 1
    poor = fit.fit("lm", {n: side.params[n] for n in fit.problem.names})
    poor.refined = 20
    for result in (fit.certify(good), fit.certify(poor)):
        text = result.summary()
        assert result.certified and result.chi2 == pytest.approx(good.chi2, abs=1e-6)
        assert "more starts" not in text
    assert "of 20 starts" not in text and "method 'certify'" in text


# ------------------------------------------------------------------ input and messages

def test_one_hole_needs_no_other_free_ion_parameters():
    """4f13 has one hole: F^k only shift all levels, so zeta alone defines the free ion."""
    h = Hamiltonian(Ion("Tm2+"), "Oh")
    planted = {"zeta": 2513.0, "B40": -1510.0, "B60": 435.0}
    s = h.solve(planted)
    levels = {m: [{"energy": s.relative[i], "irrep": s.irreps[i]} for i in s.multiplet(m).indices]
              for m in ("2F7/2", "2F5/2")}
    options = dict(free=list(planted), bounds={"zeta": (2000, 3000)})
    result = LevelFit("Tm2+", levels, "Oh", **options).fit(n_starts=10)
    assert result.values == pytest.approx(planted, abs=1e-3)
    same = LevelFit("Tm2+", levels, "Oh", fixed={"F2": 1.0}, **options).fit(n_starts=10)
    assert same.values == pytest.approx(planted, abs=1e-3)
    with pytest.raises(ValueError, match="parameter zeta"):
        LevelFit("Tm2+", levels, "Oh", free=["B40", "B60"])
    with pytest.raises(ValueError, match="free-ion"):       # two electrons need F^k as well
        LevelFit("Pr3+", {"3H4": [0, 100]}, "Oh", free=["B40", "B60"])


def test_a_minimum_is_a_start(yb_small):
    fit, result = yb_small
    again = fit.fit("lm", start=result.minima[0].params)
    assert again.chi2 == pytest.approx(result.chi2) and again.values == pytest.approx(result.values)
    params = result.params
    with pytest.raises(ValueError, match="unknown parameters: B2O"):
        fit.fit(start={**params, "B2O": 1.0})
    with pytest.raises(ValueError, match="B60 = .*, here"):
        fit.fit(start={**params, "B60": params["B60"] + 1})


def test_a_minimum_with_ties_is_a_start(yb):
    """B44 and B64 of O_h are in ``params``, tied to B40 and B60."""
    _, free, _, data = yb
    fit = LevelFit("Yb3+", {"2F7/2": [0, 300, 600]}, "Oh", free=["B40", "B60"], fixed=free)
    result = fit.fit(n_starts=5)
    assert {"B44", "B64"} <= set(result.params)
    assert fit.fit("lm", start=result.params).chi2 == pytest.approx(result.chi2, abs=1e-6)
    with pytest.raises(ValueError, match="tied parameter: B44"):
        fit.fit("lm", start={**result.params, "B44": result.params["B44"] + 5})


def test_no_level_at_zero_is_explained():
    """Two levels of 2F5/2 in O_h are all there are: the lowest one is the zero with "ground"."""
    ion = Ion("Tm2+", basis="multiplet", multiplet="2F5/2")
    for levels in ({"2F5/2": [100, 300]}, [100, 300]):
        with pytest.raises(ValueError, match="2 observed levels.*none is at 0.*offset='common'"):
            LevelFit(ion, levels, "Oh", free=["B40"])
    assert LevelFit(ion, [100, 300], "Oh", free=["B40"], offset="common").fit().dof == 0
    level = [{"energy": 100, "irrep": "E5/2u"}]             # its only E5/2u level is the lowest one
    fit = LevelFit(ion, level, "Oh", free=["B40"])
    x = next(b for b in (-500.0, 500.0) if fit.problem.solve([b]).irreps[0] == "E5/2u")
    with pytest.raises(ValueError, match="none is at 0"):
        fit.fit("lm", start={"B40": x})


def test_single_level_with_its_own_shift_is_not_counted(yb):
    """One level of 2F5/2 with a free shift says nothing: all statistics as without it."""
    _, free, cf, data = yb
    options = dict(free=["B20", "B40"], fixed={**free, **{n: cf[n] for n in ("B44", "B60", "B64")}},
                   offset="multiplet")
    lower = {"2F7/2": noisy(data, 2.0)["2F7/2"]}
    alone = LevelFit("Yb3+", lower, "D2d", **options)
    more = LevelFit("Yb3+", {**lower, "2F5/2": data["2F5/2"][:1]}, "D2d", **options)
    a, b = alone.fit(n_starts=5), more.fit(n_starts=5)
    for name in ("n_data", "n_offsets", "dof", "rms", "sigma", "chi2", "aic", "bic"):
        assert getattr(b, name) == pytest.approx(getattr(a, name), rel=1e-6), name
    assert a.n_data == 4 and len(b.table()) == 5
    assert any("only observed level" in w for w in b.warnings)
    assert not any("only observed level" in w for w in a.warnings)
    joined = general.fit(general.joint(more), ["B20", "B40"], b.values)
    assert (joined.n_data, joined.dof) == (4, 1)
    assert coverage(b, n=5).fraction.shape == (2,)          # simulated data keep their length
    left = leave_one_out(b)
    assert np.isnan(left.errors[-1]) and left.rms == pytest.approx(leave_one_out(a).rms, rel=1e-3)
    with pytest.raises(ValueError, match="no data"):
        LevelFit("Yb3+", {"2F5/2": [10300]}, "D2d", **options).fit()


def test_open_combination_is_named_with_both_ways_out(yb):
    _, free, _, data = yb
    options = dict(free=["B20", "B40", "B44", "B60", "B64"])
    levels = {"2F7/2": data["2F7/2"][:3]}
    text = LevelFit("Yb3+", levels, "D2d", fixed=free, **options).fit(n_starts=5)
    said = text.statements()["parameters"]
    names = {n for d in text.identifiability.undetermined for n in d}
    advice = said[said.index("More data"):]
    assert "g values" in advice and "polarised" in advice and "another multiplet" not in advice
    assert "only chooses one" in advice and all(n in advice for n in names)
    ion = Ion("Yb3+", basis="multiplet")
    part = LevelFit(ion, levels, "D2d", **options).fit(n_starts=5)
    assert "another multiplet" in part.identifiability.advice


def test_different_fields_with_the_same_levels_are_listed(yb):
    """Six differences and six parameters: several fields give all seven levels of Yb3+ exactly.
    Copies with other axes (B44, B64 -> -B44, -B64) stay one entry."""
    h, _, cf, data = yb
    result = LevelFit("Yb3+", data, "D2d", free=["zeta", *cf]).fit(n_starts=40)
    exact = [m for m in result.minima if m.chi2 < 1e-6]
    assert len(exact) >= 4
    for m in exact:                                         # an independent look at each of them
        for name, levels in data.items():
            s = h.solve(m.params)
            assert s.relative[s.multiplet(name).indices] == pytest.approx(levels, abs=1e-3)
    sets = np.array([[abs(m.params[n]) for n in cf] for m in exact])
    apart = np.abs(sets[:, None] - sets).max(axis=2)[np.triu_indices(len(exact), 1)]
    assert apart.min() > 1                                  # no copies, which agree in all |B|
    said = [w for w in result.warnings if "do not decide between them" in w]
    assert len(said) == 1 and said[0].startswith(f"{len(exact)} different")
    assert said[0] in result.summary()


def test_copies_with_other_axes_are_one_minimum(yb_small):
    _, result = yb_small
    best = [m for m in result.minima if m.chi2 <= result.chi2 * (1 + 1e-6) + 1e-6]
    assert len(best) == 1 and best[0].found > 1
    assert not any("do not decide" in w for w in result.warnings)


# ------------------------------------------------------------------ which solutions are copies

@pytest.mark.parametrize("ion, group, multiplet, name, value", [
    ("Ce3+", "Oh", "2F5/2", "B40", 1000.0),        # doublet or quartet lowest
    ("Cr3+", "D2d", "4F3/2", "B20", 200.0)])      # two doublets with different g
def test_fields_that_differ_only_in_sign_are_listed_twice(ion, group, multiplet, name, value):
    shell = Ion(ion, basis="multiplet", multiplet=multiplet)
    energies = Hamiltonian(shell, group).solve({name: value}).relative
    result = LevelFit(shell, {multiplet: list(energies)}, group, free=[name]).fit()
    assert sorted(m.params[name] for m in result.minima) == pytest.approx([-value, value])
    assert any("2 different parameter sets fit equally well" in w for w in result.warnings)


def test_extra_parameters_are_compared_with_their_sign():
    shell = Ion("Ce3+", basis="multiplet", multiplet="2F5/2")
    split = np.diag([1.0, 0, -1, -1, 0, 1])     # even in time; -X has the same level distances
    fit = LevelFit(shell, [0.0, 10.0], free=["X"], extra={"X": split}, offset="common")
    x = np.array([100.0])
    assert fit.problem.same(x, x * (1 + 1e-6)) and not fit.problem.same(x, -x)


def test_re_labelled_axes_are_one_solution():
    """Every copy from equivalent_solutions is the same field, also with three ranks."""
    params = {"B20": 300.0, "B22": 50.0, "B40": -400.0, "B42": 120.0, "B44": 90.0,
              "B60": 60.0, "B62": -30.0, "B64": 45.0, "B66": 25.0}
    fit = LevelFit("Yb3+", [0.0, 10.0], free=list(params), fixed={"zeta": 2900.0},
                   offset="common")
    x = np.array(list(params.values()))
    copies = fit.problem.equivalents(x)
    assert len(copies) > 3
    for copy in copies:
        assert fit.problem.same(x, np.array([copy.get(n, 0.0) for n in params]))


@pytest.mark.parametrize("sigma, offset", [(None, "ground"), (1.0, "common")])
def test_a_wrong_ground_level_is_reported_for_both_zeros(sigma, offset):
    ion = Ion("Yb3+", basis="multiplet")
    fixed = {"B44": 500.0, "B60": 50.0, "B64": 100.0}
    start = {"B20": 300.0, "B40": -600.0}
    scheme = Hamiltonian(ion, "D2d").solve(fixed | start)

    def run(zero):
        data = [Level(scheme.relative[i] - scheme.relative[zero], irrep=scheme.irreps[i],
                      sigma=sigma if i == zero else None) for i in range(zero, 4)]
        result = LevelFit(ion, data, "D2d", free=list(start), fixed=fixed).fit("lm", start=start)
        assert result.offset == offset and result.chi2 < 1e-9
        return result

    text = "The calculated ground level is not the observed one: 1 level(s) lie below"
    assert text in run(1).summary() and any(w.startswith(text) for w in run(1).warnings)
    assert text not in run(0).summary() and not any(text in w for w in run(0).warnings)


def test_a_zero_inside_an_excited_multiplet_is_no_wrong_ground_level():
    data = {"2F5/2": [Level(0.0, sigma=1.0), 200.0, 400.0]}
    result = LevelFit("Yb3+", data, "D2d", free=["B20", "B40"], fixed={"zeta": 2900.0},
                      offset="common").fit(n_starts=4)
    assert not any("ground level is not" in w for w in result.warnings)


def test_energies_counted_from_a_higher_level_are_no_wrong_ground_level():
    """offset="common" is for data with an arbitrary zero: here Z2, with Z1 at a negative energy."""
    ion = Ion("Yb3+", basis="multiplet")
    fixed = {"B44": 500.0, "B60": 50.0, "B64": 100.0}
    start = {"B20": 300.0, "B40": -600.0}
    e = Hamiltonian(ion, "D2d").solve(fixed | start).relative
    data = [Level(v, sigma=1.0) for v in e - e[1]]
    result = LevelFit(ion, data, "D2d", free=list(start), fixed=fixed).fit("lm", start=start)
    assert result.offset == "common" and result.chi2 < 1e-9
    assert not any("ground level is not" in w for w in result.warnings)


@pytest.mark.parametrize("sigma, wrong", [(1.0, False), (0.01, True)])
def test_the_order_of_two_levels_within_their_error_is_no_wrong_ground_level(sigma, wrong):
    """Two levels less than 1 cm^-1 apart in the calculation, observed in the other order."""
    ion = Ion("Ce3+", basis="multiplet", multiplet="2F5/2")
    x = np.array([1.0])
    scheme = Hamiltonian(ion, "D2d").solve({"B20": x[0]})
    other = next(i for i, name in enumerate(scheme.irreps) if name != scheme.irreps[0])
    assert 0.1 < scheme.relative[other] < 1.0
    data = [Level(0.0, sigma=sigma, irrep=scheme.irreps[other]),
            Level(0.1, sigma=sigma, irrep=scheme.irreps[0])]
    problem = LevelFit(ion, data, "D2d", free=["B20"], offset="common").problem
    assert bool(problem.contradiction(x, problem.match(x))) is wrong


def test_a_start_at_a_bound_where_g_is_undefined_still_works():
    """The search moves such a start inside the bounds, where g is defined."""
    ion = Ion("Yb3+", basis="multiplet")
    true = {"B20": 60.0, "B40": 500.0, "B44": 330.0}
    scheme = Hamiltonian(ion, "D2d").solve(true)
    data = [Level(e, irrep=name) for e, name in zip(scheme.relative, scheme.irreps)]
    data[1] = Level(data[1].energy, irrep=data[1].irrep, g_sigma=0.05,
                    g={"z": float(scheme.g_tensor(1).along([0, 0, 1]))})
    fit = LevelFit(ion, data, "D2d", free=list(true), bounds={n: (0.0, 800.0) for n in true})
    assert fit.fit("lm", start=dict.fromkeys(true, 0.0)).chi2 < 1e-9


def test_a_start_where_g_is_undefined_says_so():
    ion = Ion("Yb3+", basis="multiplet")
    data = [Level(0.0, g={"z": 3.0}, g_sigma=0.1, irrep="E1/2"), 200.0, 300.0]
    fit = LevelFit(ion, data, "D2d", free=["B20", "B40"])
    with pytest.raises(ValueError, match="undefined at the start values"):
        fit.fit("lm", start={"B20": 0.0, "B40": 0.0})
    assert np.isfinite(fit.fit("lm", start={"B20": 1.0, "B40": 1.0}).chi2)


def test_equal_levels_strengths_and_third_order_do_not_make_a_copy():
    """Two D2d fields of rank 4 with the same splittings, S4 and I(4,4,4), but other g values."""
    ion = Ion("Ce3+", basis="multiplet")
    h = Hamiltonian(ion, "D2d")
    one, two = {"B40": 1000.0, "B44": 790.5694}, {"B40": 1285.3571, "B44": 546.7436}
    assert h.solve(one).relative == pytest.approx(h.solve(two).relative, abs=1e-3)
    assert h.solve(one).g_tensor(0).values == pytest.approx([1.063, 1.587, 1.587], abs=1e-3)
    assert h.solve(two).g_tensor(0).values == pytest.approx([1.193, 1.193, 1.825], abs=1e-3)
    result = LevelFit(ion, list(h.solve(one).relative), "D2d", free=["B40", "B44"]).fit(n_starts=20)
    found = sorted((m.params["B40"], abs(m.params["B44"])) for m in result.minima)
    assert np.array(found) == pytest.approx(np.array([list(one.values()), list(two.values())]),
                                            abs=1e-2)
    assert any("no turn of the axes was found" in w for w in result.warnings)


@pytest.mark.parametrize("group", ["C1", "C2", "C3", "S4", "D2", "D2d", "C3v", "Oh"])
def test_a_field_in_any_axes_is_one_solution(group):
    """Random fields of a group turned at random, so that the axes of a cubic field are tilted."""
    rng = np.random.default_rng(sum(map(ord, group)))
    names = PointGroup("C1").allowed_parameters(6)
    problem = LevelFit(Ion("Yb3+", basis="multiplet"), [0.0, 10.0], free=names,
                       offset="common").problem
    site = PointGroup(group)
    free = [n for n in site.allowed_parameters(6) if n not in site.constraints(6)]

    def point(params):
        return np.array([params.get(n, 0.0) for n in names])

    for _ in range(5):
        field = CrystalField({n: 300 * rng.normal() for n in free}, group).params
        x, y = (point(rotate(field, Rotation.random(random_state=rng).as_matrix()))
                for _ in range(2))
        assert problem.same(x, y) and problem.same(y, x)
        other = {n: rng.normal() for n in names}            # equal strengths, another field
        old, new = strength(field), strength(other)
        z = point({n: v * old.get(f"S{n[1]}", 0.0) / new[f"S{n[1]}"] for n, v in other.items()})
        assert not problem.same(x, z) and not problem.same(z, x)


def test_the_order_of_two_solutions_does_not_matter():
    """Strengths Nv of 0 and 1.0005 cm^-1: the errors allowed for them are 1 and 1.001."""
    problem = LevelFit(Ion("Ce3+", basis="multiplet"), [0.0, 10.0], "D2d", free=["B20"],
                       offset="common").problem
    x, y = np.array([0.0]), np.array([1.0005 * np.sqrt(5 / (4 * np.pi))])
    problem.members = {"2F5/2": np.array([0])}              # leave the levels out of it
    problem.levels = [Level(0.0, multiplet="2F5/2")]
    assert problem.same(x, y) == problem.same(y, x)


def test_an_extra_operator_makes_turned_fields_different():
    """The field turns, the extra operator does not: the observed levels of 2F7/2 agree, those of
    2F5/2 do not."""
    ion = Ion("Yb3+")
    upper = np.array([str(label).startswith("2F5/2") for label in ion.labels])
    jz = ion.operator("Jz").toarray()
    extra = {"X": np.where(np.outer(upper, upper), jz @ jz - 35 / 12 * np.eye(14), 0)}
    fixed = {"zeta": 2900.0, "B40": 500.0, "B44": 500 * np.sqrt(5 / 14), "X": 15.0}
    first = {"B20": 300.0, "B22": 60.0}
    turned = rotate(first, np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]]))
    h = Hamiltonian(ion, "D2", extra=extra)
    one, two = (h.solve(fixed | {n: p[n] for n in first}).relative for p in (first, turned))
    assert one[:4] == pytest.approx(two[:4], abs=0.01) and np.abs(one[4:] - two[4:]).max() > 30
    x, y = (np.array([p[n] for n in first]) for p in (first, turned))

    def problem(size):
        return LevelFit(ion, {"2F7/2": list(one[:4])}, "D2", free=list(first),
                        fixed=fixed | {"X": size}, extra=extra).problem
    assert not problem(15.0).same(x, y)
    assert problem(0.0).same(x, y)


def test_copies_that_change_the_sign_of_an_extra_operator():
    """They are listed separately, and the warning says that they can be copies."""
    ion = Ion("Yb3+")
    extra = {"W54_4": spin_dependent_operators(ion, "D2d", ranks=(4,))["W54_4"]}
    x = {"B44": 800.0, "W54_4": 50.0}
    fixed = {"zeta": 2900.0, "B20": 200.0, "B40": -500.0}
    data = simulate(Hamiltonian(ion, "D2d", extra=extra), fixed | x, ["2F7/2", "2F5/2"])
    fit = LevelFit(ion, data, "D2d", free=list(x), fixed=fixed, extra=extra)
    turned = np.array([-800.0, -50.0])                      # by 45 degrees about z
    assert fit.problem.chi2(turned) < 1e-12
    assert not fit.problem.same(np.array(list(x.values())), turned)
    result = fit.fit(n_starts=20)
    said = [w for w in result.warnings if "fit equally well" in w]
    assert len(said) == 1 and "some can be copies of each other" in said[0]


# ------------------------------------------------------------------ a level alone with its shift

@pytest.mark.parametrize("irrep", [None, "E7/2u"])
def test_g_values_choose_the_level_that_is_alone_with_its_shift(irrep):
    """Its energy residual is 0 for every calculated level, so only g can say which it is."""
    h = Hamiltonian(Ion("Yb3+"), "D2d")
    true = {"zeta": 2900.0, "B20": 400.0, "B40": -500.0}
    s = h.solve(true)
    ground, excited = s.multiplet("2F7/2"), s.multiplet("2F5/2")
    index = excited.indices[1]                              # not the lowest of its multiplet
    irrep = irrep and s.irreps[index]
    g = s.g_tensor(index).along([0, 0, 1])
    data = {"2F7/2": list(ground.energies - s.energies[0]),
            "2F5/2": [{"energy": float(s.energies[index] - s.energies[0]), "irrep": irrep,
                       "g": {"z": float(g)}, "g_sigma": 0.05}]}
    fit = LevelFit("Yb3+", data, "D2d", free=["B20", "B40"], fixed={"zeta": 2900.0},
                   offset="multiplet")
    result = fit.fit("lm", start={"B20": 400.0, "B40": -500.0})
    assert result.chi2 < 1e-12
    assert result.table()[-1]["calculated"] == pytest.approx(float(g))
    assert any("rests on its g values" in w for w in result.warnings)
    # the choice follows the g that is fitted, also in simulated data (bootstrap, coverage)
    other = excited.indices[0]
    moved = result.problem.shifted(np.array([0.0] * len(ground.energies) + [0.0] + [
        (g - s.g_tensor(other).along([0, 0, 1])) / 0.05]))
    if irrep is None:
        assert moved.match(result.x)[1][-1] != result.match[1][-1]


CUBIC = {"B20": 0.0, "B40": 500.0, "B44": np.sqrt(5 / 14) * 500}        # two doublets coincide


def level_with_g(scheme, name, index):
    return {"energy": float(scheme.energies[index] - scheme.energies[0]),
            "irrep": scheme.irreps[index], "multiplet": name, "g_sigma": 0.05,
            "g": {"z": float(scheme.g_tensor(index).along([0, 0, 1]))}}


def test_a_start_where_other_candidates_coincide():
    """The level alone with its shift is E1/2; at the start another E1/2 meets the E3/2 level."""
    s = Hamiltonian(Ion("Yb3+"), "D2d").solve({"zeta": 2900.0, **CUBIC, "B20": 60.0})
    ground, excited = s.multiplet("2F7/2"), s.multiplet("2F5/2")
    index = [i for i in excited.indices if s.irreps[i].startswith("E1/2")][-1]
    data = {"2F7/2": list(ground.energies - s.energies[0]),
            "2F5/2": [level_with_g(s, "2F5/2", index)]}
    fit = LevelFit("Yb3+", data, "D2d", free=list(CUBIC), fixed={"zeta": 2900.0},
                   offset="multiplet")
    assert fit.fit("lm", start=CUBIC).chi2 < 1e-12


def test_candidates_without_a_g_tensor_are_left_out():
    """Without a group the doublets that coincide cannot be told apart, so they have no g."""
    h = Hamiltonian(Ion("Yb3+"))
    s = h.solve({"zeta": 2900.0, **CUBIC})
    ground, excited = s.multiplet("2F7/2"), s.multiplet("2F5/2")
    alone = [i for i in excited.indices if np.sum(np.abs(s.energies - s.energies[i]) < 1e-6) == 1]
    assert len(excited.indices) == 3 and len(alone) == 1
    datum = {**level_with_g(s, "2F5/2", alone[0]), "irrep": None}
    datum["energy"] -= 100.0                                # nearer to the two that coincide
    data = {"2F7/2": list(ground.energies - s.energies[0]), "2F5/2": [datum]}
    fit = LevelFit("Yb3+", data, free=list(CUBIC), fixed={"zeta": 2900.0}, offset="multiplet")
    x = np.array(list(CUBIC.values()))
    keys = fit.problem.match(x)[1]
    assert keys[-1][1] == alone[0] and fit.problem.chi2(x) < 1e-12


@pytest.mark.parametrize("method", ["lm", "multistart"])
def test_a_fit_may_end_where_levels_with_g_values_coincide(method):
    """The bound B20 <= 0 stops the fit at the cubic field, where two doublets coincide."""
    ratio = CUBIC["B44"] / CUBIC["B40"]
    s = Hamiltonian(Ion("Yb3+"), "D2d").solve({"zeta": 2900.0, **CUBIC, "B20": 60.0})
    index = s.multiplet("2F5/2").indices[1]
    data = [level_with_g(s, "2F5/2", i) if i == index else {
        "energy": float(s.energies[i] - s.energies[0]), "multiplet": name}
            for name in ("2F7/2", "2F5/2") for i in s.multiplet(name).indices]
    fit = LevelFit("Yb3+", data, "D2d", free=["B20", "B40"], ties={"B44": {"B40": ratio}},
                   fixed={"zeta": 2900.0}, bounds={"B20": (-500.0, 0.0)})
    result = fit.fit(method, start={"B20": -30.0, "B40": 450.0}, n_starts=5)
    assert result.values["B20"] == pytest.approx(0, abs=1e-6)
    assert result.optimality.active == ["B20"]
