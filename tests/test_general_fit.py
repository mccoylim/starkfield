"""Fits of user residuals: point charges, orbital reduction, joint data sets, linear closed
forms."""
import math
import os
from itertools import count
from types import SimpleNamespace

import numpy as np
import pytest

from starkfield import Hamiltonian, Ion, LevelFit
from starkfield.environment import Environment
from starkfield.fit import _core
from starkfield.fit.general import _GeneralProblem, fit, joint
from starkfield.fit.result import _nonlinear, covariance_matrix, identify
from starkfield.freeion import crystal_field, free_ion, from_orthogonal, to_orthogonal
from starkfield.ligand_field import point_charge_matrix
from starkfield.magnetism import susceptibility

LINE_T = np.linspace(0.0, 4.0, 9)


def line(sigma=0.5, seed=0):
    y = 3.0 + 2.0 * LINE_T + sigma * np.random.default_rng(seed).normal(size=9)
    return y, lambda p: (p["a"] + p["b"] * LINE_T - y) / sigma


def test_straight_line_has_the_closed_form():
    y, residual = line()
    result = fit(residual, ["a", "b"], {"a": 0.0, "b": 0.0})
    slope, intercept = np.polyfit(LINE_T, y, 1)
    assert result.values == pytest.approx({"a": intercept, "b": slope})
    sxx = np.sum((LINE_T - LINE_T.mean()) ** 2)
    assert result.errors["b"] == pytest.approx(0.5 / np.sqrt(sxx))
    assert result.errors["a"] == pytest.approx(0.5 * np.sqrt(1 / 9 + LINE_T.mean() ** 2 / sxx))
    assert result.optimality.curvature == pytest.approx(2 * (1 - abs(result_cosine())), rel=1e-5)
    assert result.dof == 7 and result.rms == pytest.approx(np.sqrt(result.chi2 / 9))


def result_cosine():
    """Cosine between the columns (1, t): the scaled second derivatives are 2 [[1, c], [c, 1]]."""
    return LINE_T.sum() / np.sqrt(9 * np.sum(LINE_T**2))


def test_point_charges_from_levels():
    """Two charges of an axially distorted cube, from the levels of Yb3+."""
    c = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    axial = np.array([[0, 0, 2.6], [0, 0, -2.6]])
    env = Environment(np.vstack([1.32 * c, axial]), -1.0, ion="Yb3+")
    names, m = point_charge_matrix(env, groups=np.array([0] * 8 + [1] * 2))
    h = Hamiltonian(Ion("Yb3+"))
    planted = {"q1": -1.1, "q2": -0.6}

    def levels(q):
        field = dict(zip(names, (m @ [q["q1"], q["q2"]]).tolist()))
        size = max(map(abs, field.values()))
        field = {n: v for n, v in field.items() if abs(v) > 1e-10 * size}
        return h.energies({"zeta": 2928.0, **field})
    observed = levels(planted)
    result = fit(lambda q: ((levels(q) - levels(q)[0]) - (observed - observed[0]))[1:],
                 ["q1", "q2"], {"q1": -0.8, "q2": -0.8}, bounds={"q1": (-3, 0), "q2": (-3, 0)},
                 method="multistart", n_starts=10)
    assert result.values == pytest.approx(planted, abs=1e-6)
    assert result.determined


def test_orbital_reduction_from_susceptibility_and_joint_fit():
    free, cf = free_ion("Yb3+", "LiYF4"), crystal_field("Yb3+", "LiYF4")
    h = Hamiltonian(Ion("Yb3+"), "D2d")
    t = np.array([5.0, 20.0, 60.0, 150.0, 300.0])

    def chi(params, k):
        tensor = susceptibility(h, params, t, k=k)
        return np.concatenate([tensor[:, 0, 0], tensor[:, 2, 2]])
    observed = chi({**free, **cf}, 0.97)
    residual = lambda p: (chi({**free, **cf}, p["k"]) / observed - 1) / 0.01      # noqa: E731
    result = fit(residual, ["k"], {"k": 1.0}, bounds={"k": (0.5, 1.2)}, method="multistart",
                 n_starts=3)
    assert result.values["k"] == pytest.approx(0.97, abs=1e-8)

    # levels fix B20, the susceptibility k; together both are fitted
    s = h.solve({**free, **cf})
    fixed = {n: v for n, v in {**free, **cf}.items() if n != "B20"}
    level_fit = LevelFit("Yb3+", list(s.relative + 7.0), "D2d", free=["B20"], fixed=fixed,
                         offset="common")
    both = joint(levels=level_fit, chi=lambda p: (chi({**fixed, "B20": p["B20"]}, p["k"])
                                                  / observed - 1) / 0.01)
    result = fit(both, ["B20", "k"], {"B20": 420.0, "k": 1.0})
    assert result.values == pytest.approx({"B20": cf["B20"], "k": 0.97}, abs=1e-5)
    assert (result.n_data, result.n_offsets, result.dof) == (17, 1, 14)
    assert result.sets["levels"][1] == 7 and result.sets["chi"][1] == 10
    assert sum(c for c, _ in result.sets.values()) == pytest.approx(result.chi2, abs=1e-12)


def test_undetermined_combination_is_named():
    result = fit(lambda p: (p["a"] + 2 * p["b"]) * LINE_T - LINE_T, ["a", "b"],
                 {"a": 0.0, "b": 0.0})
    (combination,) = result.identifiability.undetermined
    assert combination["a"] == pytest.approx(-2 * combination["b"], rel=1e-6)
    assert np.isnan(result.errors["a"]) and result.dof == 7


def test_wrong_input():
    _, residual = line()
    start = {"a": 0.0, "b": 0.0}
    for options, text in [(dict(method="stages"), "level fits"),
                          (dict(method="de"), "finite bounds"),
                          (dict(bounds={"c": (0, 1)}), "unknown"),
                          (dict(bounds={"a": (1, 2)}), "inside"),
                          (dict(method="newton"), "method must be")]:
        with pytest.raises(ValueError, match=text):
            fit(residual, ["a", "b"], start, **options)
    with pytest.raises(ValueError, match="start must give"):
        fit(residual, ["a", "b"], {"a": 1.0})


# ---------------------------------------------------------------- limits of a search

def two_wells(p):
    """chi2 has the minima x = +-2, y = 1; at top level so that worker processes can import it."""
    return np.array([p["x"] ** 2 - 4, p["y"] - 1, 0.1 * (p["x"] - 2)])


WELLS = dict(names=["x", "y"], start={"x": 0.5, "y": 0.0}, method="multistart",
             bounds={"x": (-5, 5), "y": (-5, 5)}, n_starts=12)


def test_time_limit_of_a_search(monkeypatch):
    """A clock that advances by 1 s at each reading: read once at the begin and before each start
    but the first."""
    monkeypatch.setattr(_core, "time", SimpleNamespace(perf_counter=count().__next__))
    result = fit(two_wells, max_seconds=4.5, **WELLS)
    assert result.refined == 5
    assert "The time limit of 4.5 s ended the search after 5 of 13 starts." in result.warnings
    assert result.values == pytest.approx({"x": 2, "y": 1})
    free = fit(two_wells, max_seconds=1e6, **WELLS)
    assert free.refined == 13 and not any("time limit" in w for w in free.warnings)


def test_two_workers_give_the_result_of_one():
    calls = []
    one = fit(two_wells, **WELLS)
    before = dict(os.environ)
    two = fit(two_wells, workers=2, callback=lambda *a: calls.append(a[1:]), **WELLS)
    assert dict(os.environ) == before
    assert two.values == pytest.approx(one.values, abs=1e-12)
    assert [(m.params, m.found) for m in two.minima] == [
        (pytest.approx(m.params, abs=1e-6), m.found) for m in one.minima]
    assert len(one.minima) == 2 and two.refined == one.refined == 13
    assert [c[:2] for c in calls] == [(i, 13) for i in range(1, 14)]
    late = fit(two_wells, workers=2, max_seconds=1e-9, **WELLS)
    assert late.refined == 1


def test_wrong_search_limits():
    with pytest.raises(ValueError, match="top level"):
        fit(lambda p: two_wells(p), workers=2, **WELLS)
    for wrong in ({"workers": 0}, {"workers": 1.5}, {"max_seconds": 0}):
        with pytest.raises(ValueError, match=next(iter(wrong))):
            fit(two_wells, **wrong, **WELLS)
    for method in ("lm", "de", "basinhopping", "annealing"):
        with pytest.raises(ValueError, match="multistart"):
            fit(two_wells, max_seconds=5.0, **{**WELLS, "method": method})


# ---------------------------------------------------------------- change of parameters

def test_fit_in_orthogonal_parameters():
    """A linear change of all fitted parameters, without bounds, leaves the best fit as it is.

    Free-ion levels of Pr3+ with invented errors, fitted in F^k, alpha, beta, gamma and in the
    orthogonal set of Judd and Crosswhite. With a part of the parameters fixed the two differ.
    """
    h = Hamiltonian(Ion("Pr3+"), None)
    planted = {n: free_ion("Pr3+")[n] for n in ("zeta", "F2", "F4", "F6", "alpha", "beta", "gamma")}

    e = h.solve(planted).states
    first = np.flatnonzero(np.diff(e, prepend=-np.inf) > 1)     # one state of each of 13 J levels
    assert len(first) == 13
    observed = (e - e[0])[first] + 5.0 * np.random.default_rng(2).normal(size=13)

    def best(convert, start, **held):
        def residual(p):
            states = h.solve(convert({**held, **p})).states
            return ((states - states[0])[first] - observed)[1:] / 5
        return fit(residual, list(start), start)
    primed = lambda p: from_orthogonal(p, 2)                             # noqa: E731
    start = to_orthogonal(planted, 2)
    direct, other = best(dict, planted), best(primed, start)
    assert direct.chi2 > 0.5 and other.chi2 == pytest.approx(direct.chi2, rel=1e-6)
    assert from_orthogonal(other.values, 2) == pytest.approx(direct.values, rel=1e-4, abs=1e-2)

    gamma, gammap = planted.pop("gamma"), start.pop("gammap")
    held, held_primed = best(dict, planted, gamma=gamma), best(primed, start, gammap=gammap)
    assert abs(held.chi2 - held_primed.chi2) > 0.01


def test_bounds_far_away_do_not_take_the_error_bars():
    """The error bars of a minimum inside the box do not depend on the width of the box."""
    t = np.linspace(0, 6, 40)
    y = 5 * np.exp(-t / 2) + 0.02 * np.random.default_rng(1).normal(size=40)

    def residual(p):
        return (p["A"] * np.exp(-t / p["tau"]) - y) / 0.02
    free = fit(residual, ["A", "tau"], {"A": 4.0, "tau": 1.5})
    for top in (10.0, 1e6, np.inf):
        boxed = fit(residual, ["A", "tau"], {"A": 4.0, "tau": 1.5},
                    {"A": (0, top), "tau": (1e-3, top)})
        assert boxed.optimality.active == []
        assert boxed.errors == pytest.approx(free.errors, rel=1e-5)


@pytest.mark.parametrize("top", [1.0, 1e6, np.inf])
def test_active_bound_is_found_in_any_box(top):
    """y = 1 - 0.02 t with slope >= 0: the slope stops at 0 and the constant is the mean."""
    result = fit(lambda p: (p["c"] + p["a"] * LINE_T - 1 + 0.02 * LINE_T) / 0.02, ["c", "a"],
                 {"c": 0.9, "a": 0.5}, {"a": (0, top)})
    assert result.optimality.active == ["a"] and result.optimality.is_minimum()
    assert np.isnan(result.errors["a"])
    assert result.errors["c"] == pytest.approx(0.02 / 3)


@pytest.mark.parametrize("scale", [1.0, 1e-10, 1e4])
@pytest.mark.parametrize("start", [0.0, 1e-20, 1e-12, -1e-7])
def test_error_bars_of_a_parameter_that_starts_near_zero(start, scale):
    """Closed form of a straight line, in any unit of the slope."""
    def residual(p):
        return (p["c"] + p["a"] / scale * LINE_T - 1.0) / 0.1
    result = fit(residual, ["c", "a"], {"c": 1.0, "a": start * scale})
    sxx = np.sum((LINE_T - LINE_T.mean()) ** 2)
    assert result.errors["a"] / scale == pytest.approx(0.1 / np.sqrt(sxx), rel=1e-6)
    assert result.optimality.is_minimum() and result.determined


def test_parameter_that_acts_only_in_second_order():
    """r depends on b^2: near b = 0 the slope 2 b is no basis for an error bar, far away it is."""
    t = LINE_T - LINE_T.mean()
    for b, known in ((0.0, False), (1e-6, False), (1e-3, False), (2.0, True)):
        def residual(p, b=b):
            return (p["a"] + p["b"] ** 2 * t - 1.0 - b**2 * t) / 0.1
        result = fit(residual, ["a", "b"], {"a": 1.0, "b": b})
        assert result.determined is known
        assert np.isfinite(result.errors["b"]) == known
        if not known:
            assert "first-order effect" in result.summary()


def test_a_step_without_value_does_not_hide_an_effect():
    """The finite step for a parameter without first-order effect may reach a point where the model
    has no value: the step is shortened there, and the effect behind it is still found."""
    def residual(p):
        if p["b"] <= 0:
            raise ValueError("no value here")
        return np.array([p["a"] - 1.0, max(0.9 - p["b"], 0.0), p["a"] - 1.0])

    result = fit(residual, ["a", "b"], {"a": 1.0, "b": 1.0})
    assert result.identifiability.undetermined == [{"b": 1.0}]
    assert result.identifiability.acts == [True]


def test_summary_names_an_active_bound_also_without_spare_data():
    result = fit(lambda p: np.array([p["a"] - 1.0, p["b"] + 1.0]), ["a", "b"],
                 {"a": 0.0, "b": 1.0}, {"b": (0, 5)})
    text = result.statements()["parameters"]
    assert result.dof == 0 and "b: at a bound" in text and "cannot test" in text


def test_collinear_parameter_at_a_bound_is_held():
    """Only a + b acts; with b held at its bound, a is determined, for covariance and text alike."""
    result = fit(lambda p: (p["a"] + p["b"] - 1.0) * LINE_T, ["a", "b"], {"a": 1.0, "b": 0.5})
    assert not result.determined
    jacobian = np.column_stack([LINE_T, LINE_T])
    for held in ([False, False], [False, True]):
        active = np.array(held)
        ident = identify(result.problem, result.x, None, jacobian, active)
        error = covariance_matrix(jacobian, 7, active)[0, 0]
        assert np.isfinite(error) == (not ident.undetermined) == held[1]


def test_latex_shows_two_digits_of_the_error():
    result = fit(lambda p: (p["a"] - 0.0027 + 1e-4 * LINE_T) / 3e-4, ["a"], {"a": 0.0})
    assert r"a & 0.00250 & 0.00010 " in result.to_latex()


def partly_defined(p):
    """Minimum at w = 3, z = 1; no value for w > 4, which is most of the box used below."""
    if p["w"] > 4:
        raise ValueError("w is too large")
    return np.array([p["w"] - 3, 2 * (p["z"] - 1), 0.1 * p["w"] * p["z"] - 0.3])


@pytest.mark.parametrize("method, options", [
    ("multistart", dict(n_starts=8)), ("multistart", dict(n_starts=8, workers=2)),
    ("de", dict(maxiter=60)), ("annealing", dict(maxiter=100))])
def test_model_without_a_value_in_part_of_the_box(method, options):
    result = fit(partly_defined, ["w", "z"], {"w": 2.0, "z": 0.0}, method=method,
                 bounds={"w": (0, 20), "z": (-5, 5)}, **options)
    assert result.values == pytest.approx({"w": 3, "z": 1}, abs=1e-6)


@pytest.mark.parametrize("method", ["multistart", "de", "annealing"])
def test_model_without_any_value_in_the_box(method):
    """Only the start has a value, and no search point falls on it."""
    def model(p):
        if p["w"] != 5.0:
            raise ValueError("w is not 5")
        return np.zeros(2)
    from starkfield.fit._core import search
    from starkfield.fit.general import _GeneralProblem
    problem = _GeneralProblem(model, ["w"], np.array([0.0]), np.array([20.0]), None, 0, 2)
    with pytest.raises(ValueError, match="no value at any point tried.*w is not 5"):
        search(problem, method, None, 0, 4)


def test_a_parameter_without_effect_does_not_hide_the_curved_one():
    """_nonlinear divided 0 by 0 where any other column is zero, and then named nothing."""
    problem = _GeneralProblem(None, ["unused", "curved"], np.full(2, -10.0), np.full(2, 10.0),
                              None, 0, 3)
    raw = np.array([[0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    assert _nonlinear(problem, raw, np.zeros_like(raw)) == ["curved"]


def test_a_model_without_a_value_beside_the_solution_still_gets_its_errors():
    """a is held below 1 by the model itself; the curvature is then taken one-sided. b has two
    data of error 0.1 and no correlation with a."""
    def residual(p):
        if p["a"] > 1.0:
            raise ValueError("no value above 1")
        return np.array([(p["a"] - 2.0) / 0.1, (p["b"] - 1.0) / 0.1, (p["b"] - 1.2) / 0.1])

    def jac(p):
        return np.array([[10.0, 0.0], [0.0, 10.0], [0.0, 10.0]])

    result = fit(residual, ["a", "b"], {"a": 0.5, "b": 0.0}, jac=jac)
    assert result.values["a"] == pytest.approx(1.0, abs=1e-3)
    assert result.errors["b"] == pytest.approx(0.1 / math.sqrt(2))


def test_a_basin_hop_to_a_point_without_a_value_is_left_out():
    def residual(p):
        if p["a"] > 0.5:
            raise ValueError("no value above 0.5")
        return np.array([(p["a"] - 0.2) / 0.1, (p["a"] - 0.3) / 0.1])

    result = fit(residual, ["a"], {"a": 0.4}, {"a": (0.0, 1.0)}, method="basinhopping",
                 n_starts=15, stepsize=0.5)
    assert result.values["a"] == pytest.approx(0.25)


def test_more_unknowns_than_data_with_all_at_a_bound_asks_for_data():
    result = fit(lambda p: np.array([p["a"] + p["b"] - 5.0]), ["a", "b"], {"a": 0.5, "b": 0.5},
                 {"a": (0.0, 1.0), "b": (0.0, 1.0)})
    assert result.dof == -1 and result.optimality.active == ["a", "b"]
    said = result.statements()["parameters"]
    assert "At least 1 more independent datum is needed" in said and ".  " not in said


def test_the_summary_shows_small_values():
    t = np.arange(1.0, 6.0)
    result = fit(lambda p: (p["A"] * t - 3e-6 * t) / 1e-7, ["A"], {"A": 1e-6})
    line = next(s for s in result.summary().splitlines() if s.startswith("A "))
    assert line.split()[1:3] == ["3e-06", f"{1e-7 / math.sqrt(55):.3g}"]


def test_max_seconds_ends_the_screening_of_start_points(monkeypatch):
    """With a clock on which every evaluation takes a second, 1024 start points and a limit of
    100 s."""
    now = [0.0]
    monkeypatch.setattr(_core, "monotonic", lambda: now[0], raising=False)

    def residual(p):
        now[0] += 1.0
        return np.array([p["a"] - 1.0, p["a"] - 1.1])

    result = fit(residual, ["a"], {"a": 0.0}, {"a": (-3.0, 3.0)}, method="multistart",
                 max_seconds=100.0)
    assert any("ended the screening of the start points after 112 of 1024" in w
               for w in result.warnings)        # parts of 16; the first evaluation is the check
    assert result.values["a"] == pytest.approx(1.05)


def test_a_minimum_just_beside_a_bound_is_not_taken_for_one_at_the_bound():
    """chi2 falls from 25 at c = 0 to 0 at c = 3e-4. The slope at the start is zero, so "lm" stays
    there: no minimum, and no error bars."""
    result = fit(lambda p: np.r_[5.0 * (p["c"] / 3e-4) ** 2 - 5.0, np.full(4, p["b"])], ["b", "c"],
                 {"b": 0.0, "c": 0.0}, {"c": (0.0, np.inf)})
    assert result.chi2 == pytest.approx(25.0) and not result.optimality.is_minimum()
    assert all(math.isnan(e) for e in result.errors.values())


def test_a_curved_parameter_near_zero_leaves_the_errors_open():
    """b + 1e-3 (c^2 - 400) (1 + t) with data that want c^2 < 0: the fit ends at c = 0, where the
    slope says nothing. The error of b with c held there would be 0.316; over noisy data with
    c = 20 the true scatter is more than twice that, so none is quoted."""
    t = np.linspace(0.0, 1.0, 10)

    def jac(p):
        return np.c_[np.ones(10), 2e-3 * p["c"] * (1 + t)]

    result = fit(lambda p: p["b"] + 1e-3 * (p["c"] ** 2 - 400.0) * (1 + t) + 0.45 * (1 + t),
                 ["b", "c"], {"b": 0.0, "c": 0.5}, {"c": (-2.0, 500.0)}, jac=jac)
    assert abs(result.values["c"]) < 5.0
    assert all(math.isnan(e) for e in result.errors.values())


def test_basin_hopping_without_a_value_at_any_hop_says_the_error_of_the_model():
    def residual(p):
        if p["a"] != 0.4:
            raise ValueError("no value beside the start")
        return np.array([p["a"] - 0.2])

    with pytest.raises(ValueError, match="no value beside the start"):
        fit(residual, ["a"], {"a": 0.4}, {"a": (0.0, 1.0)}, method="basinhopping", n_starts=3)


def test_the_screening_goes_on_after_the_time_limit_until_a_point_has_a_value(monkeypatch):
    """The model has values in 0.5 % of the box, and the time is over after the first 16 points:
    the search needs a point to start from, so it looks on until it has one."""
    clock = iter([0.0])
    monkeypatch.setattr(_core, "monotonic", lambda: next(clock, 1e9))

    def residual(p):
        if p["a"] < 2.97:
            raise ValueError("no value below 2.97")
        return np.array([p["a"] - 2.98, p["a"] - 2.99])

    result = fit(residual, ["a"], {"a": 2.99}, {"a": (-3.0, 3.0)}, method="multistart",
                 max_seconds=1.0)
    (note,) = [w for w in result.warnings if "screening of the start points" in w]
    done = int(note.split(" after ")[1].split()[0])
    assert 16 < done < 1024 and done % 16 == 0
    assert result.values["a"] == pytest.approx(2.985)
