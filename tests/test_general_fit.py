"""Fits of user residuals: point charges, orbital reduction, joint data sets, linear closed
forms."""
import numpy as np
import pytest

from starkfield import Hamiltonian, Ion, LevelFit
from starkfield.environment import Environment
from starkfield.fit.general import fit, joint
from starkfield.freeion import crystal_field, free_ion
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
