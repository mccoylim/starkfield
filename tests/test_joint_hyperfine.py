"""Nuclear data in the joint fit: hyperfine frequencies and tensors against the independent routes of
``starkfield.hyperfine``, invariance under what no spectrum shows, derivatives against differences of
the small effective matrix, and recovery of planted parameters."""
import itertools
import math
import runpy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.stats import chi2 as chi2_law

from starkfield import Hamiltonian, Ion, free_ion
from starkfield._rotations import euler_matrix
from starkfield.constants import GHZ, MU_N
from starkfield.field import rotate
from starkfield.fit import datasets as ds
from starkfield.fit._model import Model
from starkfield.fit.data import DataFit
from starkfield.fit.hyperfine_sets import (HyperfineTransitions, Nucleus, SpinTensors, _effective,
                                           _nearest_turn, _tensors, opposite_signs)
from starkfield.fit.uncertainty import leave_one_out
from starkfield.hyperfine import SpinHamiltonian, hyperfine_levels, isotope, spin_hamiltonian
from starkfield.io import load_result, save_result
from starkfield.predict import predict

EXAMPLES = Path(__file__).parents[1] / "examples"
CONSTANTS = {"r3": 9.0, "kappa": 0.05, "R_Q": 0.1, "gamma_inf": -60.0}
YB = {"B20": 150.0, "B40": -300.0, "B44": 500.0, "B60": -600.0, "B64": 40.0}
# an arbitrary field without symmetry (cm^-1); no crystal in mind
ER = dict(zip(
    ["B20", "B21", "B21i", "B22", "B22i", "B40", "B41", "B41i", "B42", "B42i", "B43", "B43i", "B44",
     "B44i", "B60", "B61", "B61i", "B62", "B62i", "B63", "B63i", "B64", "B64i", "B65", "B65i",
     "B66", "B66i"],
    [-150.0, 420.0, 390.0, -230.0, 30.0, 1130.0, 980.0, 40.0, 300.0, 150.0, -400.0, -380.0, -280.0,
     1110.0, -260.0, 110.0, 220.0, 125.0, 195.0, -100.0, 140.0, -95.0, -145.0, 15.0, 110.0, 5.0,
     -110.0]))
FIELD = np.array([0.3, -0.2, 0.5])


def er(group=None):
    return Hamiltonian(Ion("Er3+", basis="multiplet"), group)


def yb():
    return Hamiltonian(Ion("Yb3+", basis="multiplet"), "D2d")


def nucleus(name, free=(), **kwargs):
    boxes = {"r3": (4, 20), "kappa": (-1, 1), "R_Q": (-1, 1), "gamma_inf": (-300, 0)}
    return Nucleus(name, **CONSTANTS, free={n: boxes[n] for n in free}, **kwargs)


def matrix(parts, B):
    return parts[0] + np.tensordot(B, parts[1], 1) + np.einsum("a,b,abij->ij", B, B, parts[2])


def random_turn(rng):
    return euler_matrix(*(rng.uniform(0, 2 * np.pi, 3)))


def chi2(h, truth, data, own=()):
    problem = DataFit(h, data, truth).problem
    x = np.r_[[truth.get(n, 0.0) for n in problem.ham_names], own]
    r = problem.residual(x)
    return float(r @ r)


# ------------------------------------------------------------------ the effective Hamiltonian

CASES = [("Yb3+", "173Yb", "D2d", YB, (0,)), ("Yb3+", "171Yb", "D2d", YB, (0, 1)),
         ("Er3+", "167Er", None, ER, (0,)), ("Er3+", "167Er", None, ER, (1, 2)),
         ("Pr3+", "141Pr", "D2", {"B20": 200.0, "B22": 80.0, "B40": -500.0, "B44": 700.0,
                                  "B60": 400.0, "B66": 300.0}, (0,))]


@pytest.mark.parametrize("ion, name, group, field, levels", CASES)
def test_levels_and_tensors_are_those_of_hyperfine(ion, name, group, field, levels):
    h = Hamiltonian(Ion(ion, basis="multiplet"), group)
    model = Model(h, field, list(field))
    ours = _effective(model, levels, isotope(name), CONSTANTS).matrices
    for B in (np.zeros(3), FIELD):
        theirs = hyperfine_levels(model.scheme, name, levels, B, **CONSTANTS).energies
        assert np.linalg.eigvalsh(matrix(ours, B)) == pytest.approx(theirs, abs=1e-9)
    if len(levels) == 1:
        t = spin_hamiltonian(model.scheme, levels[0], name, **CONSTANTS)
        size = int(model.scheme.degeneracy[levels[0]])
        got = {p: v[0] for p, v in _tensors(ours[0][None], ours[1][None], t.I, size).items()}
        assert got["Q"] == pytest.approx(t.Q, abs=1e-11)
        if size == 2:
            for one, two in itertools.product("gA", repeat=2):
                assert got[one] @ got[two].T == pytest.approx(
                    getattr(t, one) @ getattr(t, two).T, abs=1e-9)
            assert np.linalg.det(got["g"]) == pytest.approx(np.linalg.det(t.g), rel=1e-9)


@pytest.mark.parametrize("ion, name, group, field, levels", CASES)
def test_derivatives_against_differences_of_the_small_matrix(ion, name, group, field, levels):
    """Sixth-order differences of the energies of H_eff, which has no large energies in it."""
    h, names = Hamiltonian(Ion(ion, basis="multiplet"), group), list(field)

    def solved(params):
        parts = _effective(Model(h, params, names), levels, isotope(name), CONSTANTS).matrices
        return np.linalg.eigh(matrix(parts, FIELD))

    model = Model(h, field, names)
    slopes = _effective(model, levels, isotope(name), CONSTANTS).slopes()
    _, v = solved(field)
    d = slopes[0] + np.einsum("a,paij->pij", FIELD, slopes[1]) + np.einsum(
        "a,b,pabij->pij", FIELD, FIELD, slopes[2])
    analytic = np.einsum("ik,pij,jk->pk", v.conj(), d, v).real
    step = 0.3
    for n, row in zip(names, analytic):
        e = {k: solved(field | {n: field[n] + k * step})[0] for k in (-3, -2, -1, 1, 2, 3)}
        difference = (45 * (e[1] - e[-1]) - 9 * (e[2] - e[-2]) + (e[3] - e[-3])) / (60 * step)
        assert row == pytest.approx(difference, abs=2e-6 * np.abs(analytic).max())


def test_jacobian_of_both_kinds():
    h, free = er(), ("r3", "kappa", "R_Q", "gamma_inf")
    er167 = nucleus("167Er", free)
    truth = spin_hamiltonian(h.solve(ER), 0, "167Er", **CONSTANTS)
    rng = np.random.default_rng(4)
    printed = replace(truth, g=truth.g @ random_turn(rng) + rng.normal(0, 0.1, (3, 3)))
    data = [HyperfineTransitions([900.0, 1500.0, 700.0, 400.0], [0, 3, 6, 2], [4, 9, 8, 3], er167,
                                 B=[[0, 0, 0], FIELD, FIELD, [0, 0, 0.001]], sigma=1.0),
            SpinTensors(printed, er167, {"g": 0.05, "A": 5.0, "Q": 1.0}, name="ground"),
            SpinTensors(printed, er167, {"g": 0.05}, level=1, name="excited",
                        site=np.diag([-1.0, -1.0, 1.0]))]
    problem = DataFit(h, data, ER).problem
    x = np.r_[[ER[n] for n in problem.ham_names], [CONSTANTS[n] for n in free]]
    assert problem.names[-4:] == [f"167Er.{n}" for n in free]
    analytic = problem.jacobian(x)

    def total(y):               # a minimum over the turns, so its differences contain them
        r = problem.residual(y)
        return r @ r

    numeric = []
    for step in np.diag(1e-4 * np.maximum(np.abs(x), 1)):
        near, far = total(x + step) - total(x - step), total(x + 2 * step) - total(x - 2 * step)
        numeric.append((8 * near - far) / (12 * step.max()))
    gradient = 2 * analytic.T @ problem.residual(x)
    assert gradient == pytest.approx(np.array(numeric), rel=1e-5,
                                     abs=1e-6 * np.abs(numeric).max())


# ------------------------------------------------------------------ what no experiment sees

def test_the_axes_of_the_effective_spin_do_not_count():
    h, rng = er(), np.random.default_rng(0)
    er167 = nucleus("167Er")
    truth = spin_hamiltonian(h.solve(ER), 0, "167Er", **CONSTANTS)
    off = replace(truth, g=truth.g + rng.normal(0, 0.1, (3, 3)),
                  A=truth.A + rng.normal(0, 5e-3, (3, 3)))

    def value(t, sigma):
        return chi2(h, ER, SpinTensors(t, er167, sigma))

    both = {"g": 0.1, "A": 5.0}
    assert value(truth, both) < 1e-12
    reference = value(off, both)
    assert 1 < reference < 50
    for _ in range(5):
        O = random_turn(rng)
        turned = replace(off, g=off.g @ O, A=off.A @ O, octupole=O.T @ off.octupole)
        assert turned.system().levels(FIELD) == pytest.approx(off.system().levels(FIELD), abs=1e-9)
        assert value(turned, both) == pytest.approx(reference, rel=1e-9)
        assert value(replace(off, g=-off.g @ O), {"g": 0.1}) == pytest.approx(
            value(off, {"g": 0.1}), rel=1e-9)
    # a reflection of S changes the levels, and with A it counts
    mirrored = replace(truth, g=-truth.g, A=-truth.A)
    assert np.abs(mirrored.system().levels() - truth.system().levels()).max() > 0.005      # GHz
    assert value(mirrored, {"g": 0.01, "A": 0.5}) > 100          # the smallest g is about 0.1


def test_the_distance_is_that_of_G_K_C_to_first_order():
    """The turned difference, 18 numbers less 3 angles, against the quadratic form of the changes of
    G, K and C, whose Jacobian with respect to g and A has rank 15."""
    h, rng = er(), np.random.default_rng(2)
    truth = spin_hamiltonian(h.solve(ER), 0, "167Er", **CONSTANTS)
    scale = np.r_[np.full(9, 0.1), np.full(9, 5e-3)]                    # errors of g and A (GHz)

    def seen(w):
        t = w.reshape(6, 3)
        return (t @ t.T)[np.triu_indices(6)]

    w0 = np.concatenate([truth.g.ravel(), truth.A.ravel()])
    jacobian = np.array([(seen(w0 + e) - seen(w0 - e)) / 2 for e in np.diag(scale)]).T
    assert np.linalg.matrix_rank(jacobian, tol=1e-9 * np.linalg.norm(jacobian)) == 15
    noise = 1e-4 * rng.normal(size=18)
    w = w0 + scale * noise
    data = replace(truth, g=w[:9].reshape(3, 3), A=w[9:].reshape(3, 3))
    whole = np.linalg.pinv(jacobian @ jacobian.T, rcond=1e-10, hermitian=True)
    change = seen(w) - seen(w0)
    assert chi2(h, ER, SpinTensors(data, nucleus("167Er"), {"g": 0.1, "A": 5.0})) == pytest.approx(
        change @ whole @ change, rel=2e-3)


def test_equivalent_tensors_of_a_singlet():
    field = CASES[-1][3]
    h, rng = Hamiltonian(Ion("Pr3+", basis="multiplet"), "D2"), np.random.default_rng(1)
    pr = nucleus("141Pr")
    truth = spin_hamiltonian(h.solve(field), 0, "141Pr", **CONSTANTS)
    noise = rng.normal(0, 1, (2, 3, 3))
    off = replace(truth, Q=truth.Q + 1e-4 * (noise[0] + noise[0].T), signs_known=False,
                  g_n=truth.g_n + 0.05 * (noise[1] + noise[1].T))
    sigma = {"Q": 0.1, "M": 0.5}
    reference = chi2(h, field, SpinTensors(off, pr, sigma))
    assert 0.1 < reference
    images = off.equivalents()
    assert len(images) == 8
    for one in images:
        assert one.system().levels(FIELD) == pytest.approx(off.system().levels(FIELD), abs=1e-9)
        # M is symmetric in each, and its errors are those of the printed elements: nearly the same
        assert chi2(h, field, SpinTensors(one, pr, sigma)) == pytest.approx(reference, rel=0.01)
        plain = {"Q": 0.1, "M": 0.5 + 1e-9 * np.arange(9.0).reshape(3, 3)}       # nine numbers
        assert chi2(h, field, SpinTensors(one, pr, plain)) == pytest.approx(
            chi2(h, field, SpinTensors(off, pr, plain)), rel=1e-7)
    # with the axes known, one of the images is right only
    assert chi2(h, field, SpinTensors(replace(truth, signs_known=True), pr, sigma)) < 1e-12
    known = [chi2(h, field, SpinTensors(replace(t, signs_known=True), pr, sigma)) for t in images]
    assert known[0] >= reference and max(known) > 100 * reference


def test_the_trace_of_Q_does_not_count():
    h = er()
    truth = spin_hamiltonian(h.solve(ER), 0, "167Er", **CONSTANTS)
    data = SpinTensors(replace(truth, Q=truth.Q + 0.02 * np.eye(3)), nucleus("167Er"),
                       {"A": 1.0, "Q": 0.1})
    assert chi2(h, ER, data) < 1e-10


@pytest.mark.parametrize("symmetric, idle, taken", [(False, 0, 4), (True, 3, 7)])
def test_turns_and_trace_take_their_data_away(symmetric, idle, taken):
    """g of a Kramers doublet comes in symmetric form, with six numbers. The turns then still absorb
    three data here, since those of A are the more exact ones."""
    h = er()
    truth = spin_hamiltonian(h.solve(ER), 0, "167Er", **CONSTANTS)
    if not symmetric:
        O = random_turn(np.random.default_rng(0))
        truth = replace(truth, g=truth.g @ O, A=truth.A @ O)
    data = SpinTensors(truth, nucleus("167Er"), {"g": 0.1, "A": 1.0, "Q": 0.1})
    problem = DataFit(h, data, ER).problem
    x = np.array([ER[n] for n in problem.ham_names])
    assert len(problem.residual(x)) == 24 and problem.idle == idle
    assert problem.linear_count(x) == taken
    assert np.linalg.matrix_rank(problem.jacobian(x), tol=1e-6) == 20


def test_the_other_site_and_a_field_on_it():
    h, half = er(), np.diag([-1.0, -1.0, 1.0])
    er167 = nucleus("167Er")
    truth = spin_hamiltonian(h.solve(ER), 0, "167Er", **CONSTANTS)
    other = truth.image([0, 0, 1])
    sigma = {"g": 0.01, "A": 0.1, "Q": 0.1}
    assert chi2(h, ER, SpinTensors(other, er167, sigma, site=half)) < 1e-9
    assert chi2(h, ER, SpinTensors(other, er167, sigma)) > 100
    # the ion of the other site, from its own crystal field
    levels = 1e3 * hyperfine_levels(h.solve(rotate(ER, half)), "167Er", B=FIELD,
                                    **CONSTANTS).energies
    f = levels[[5, 9]] - levels[[0, 1]]
    here = HyperfineTransitions(f, [0, 1], [5, 9], er167, B=FIELD, sigma=1.0)
    there = HyperfineTransitions(f, [0, 1], [5, 9], er167, B=FIELD, sigma=1.0, site=half)
    assert chi2(h, ER, there) < 1e-9 and chi2(h, ER, here) > 100
    R = random_turn(np.random.default_rng(5))
    turned = SpinTensors(truth.rotated(R), er167, sigma, site=R)
    assert chi2(h, ER, turned) < 1e-9


def test_a_paper_with_the_other_sign_of_A():
    """A and Q reversed together keep every interval, and the fit says what to do."""
    h = er()
    truth = spin_hamiltonian(h.solve(ER), 0, "167Er", **CONSTANTS)
    paper = replace(truth, A=-truth.A, Q=-truth.Q, g_n=0 * truth.g_n, octupole=-truth.octupole,
                    hexadecapole=-truth.hexadecapole)
    ours = replace(truth, g_n=0 * truth.g_n)
    assert np.diff(paper.system().levels(FIELD)) == pytest.approx(
        np.diff(ours.system().levels(FIELD))[::-1], abs=1e-9)
    data = SpinTensors(paper, nucleus("167Er"), {"g": 0.05, "A": 5.0})
    fit = DataFit(h, data, ER)
    fit.problem.residual(np.array([ER[n] for n in fit.problem.ham_names]))
    assert any("reverse A and Q" in note for note in data.notes)


# ------------------------------------------------------------------ frequencies

def test_lines_against_all_levels_of_a_small_basis():
    """Predicted lines against ``method="full"``, all 14 states of 173Yb x 6: what second order
    leaves out is of third order in Zeeman and hyperfine terms together: B^3 and B^2 A."""
    h = Hamiltonian(Ion("Yb3+"), "D2d")
    params = YB | {"zeta": 2900.0}
    lower, upper = np.array(list(itertools.combinations(range(12), 2))).T
    missed = []
    for B in (0 * FIELD, FIELD, FIELD / 2):
        exact = hyperfine_levels(h.solve(params), "173Yb", (0,), B, method="full",
                                 **CONSTANTS).energies
        data = HyperfineTransitions(exact[upper] - exact[lower], lower, upper, nucleus("173Yb"),
                                    B=B, sigma=1.0, unit="GHz")
        problem = DataFit(h, data, params, free=["B20"]).problem
        missed.append(np.abs(problem.residual(np.array([params["B20"]]))).max())
    assert missed[0] < 1e-6 and missed[1] < 1e-3                    # GHz, of lines up to 40 GHz
    assert 4 < missed[1] / missed[2] < 8.1


def test_the_nuclear_zeeman_term_is_in_the_lines():
    """The nuclear-spin lines of 171Yb at 440 mT along c hold -g_n mu_N B.I: they are those of the
    calculated tensors with that term, and miss by g_n mu_N B (3.3 MHz) without it. (What the
    second order adds to g_n is another 4.3 MHz here.)"""
    h, B = yb(), np.array([0.0, 0.0, 0.44])
    t = spin_hamiltonian(h.solve(YB), 0, "171Yb", **CONSTANTS)
    data = HyperfineTransitions([1.0, 1.0], [0, 2], [1, 3], nucleus("171Yb"), B=B, sigma=1.0)
    problem = DataFit(h, data, YB).problem
    got = problem.calculated(np.array([YB[n] for n in problem.ham_names]), data)

    def lines(t):
        return 1e3 * np.diff(t.system().levels(B))[[0, 2]]

    assert got == pytest.approx(lines(t), abs=0.01)
    bare = replace(t, g_n=t.g_n - isotope("171Yb").g_n * np.eye(3))
    zeeman = 1e3 * isotope("171Yb").g_n * MU_N / GHZ * 0.44
    assert zeeman == pytest.approx(3.31, abs=0.01)
    assert np.abs(got - lines(bare)) == pytest.approx(zeeman, rel=0.05)


def test_two_levels_treated_together():
    """One doublet alone and the group of two give the line of the whole basis."""
    h = er()
    lines = {}
    for levels in ([0], [0, 1]):
        data = HyperfineTransitions([1.0], [0], [3], nucleus("167Er"), level=levels, sigma=1.0)
        problem = DataFit(h, data, ER).problem
        x = np.array([ER[n] for n in problem.ham_names])
        lines[len(levels)] = problem.calculated(x, data)[0]
    exact = 1e3 * hyperfine_levels(h.solve(ER), "167Er", (0,), method="full", **CONSTANTS).energies
    assert lines[1] == pytest.approx(exact[3] - exact[0], abs=0.05)
    assert lines[2] == pytest.approx(exact[3] - exact[0], abs=0.05)


def test_level_by_multiplet_and_unit():
    h = Hamiltonian(Ion("Yb3+"), "D2d")
    params = YB | {"zeta": 2900.0}
    values = []
    for level, unit, f in ((("2F5/2", 1), "GHz", 1.0), (5, "MHz", 1e3)):
        data = HyperfineTransitions([2.0 * f], [0], [3], nucleus("171Yb"), level=level,
                                    sigma=0.1 * f, unit=unit)
        values.append(DataFit(h, data, params, free=["B20"]).problem.residual(
            np.array([params["B20"]]))[0])
    assert values[0] == pytest.approx(values[1], rel=1e-9)


# ------------------------------------------------------------------ planted parameters

def planted_yb(rng, free=(), h=None, truth=YB):
    """171Yb and 173Yb in D2d: levels, and tensors and lines of a doublet of each irrep. (Both g of
    one level depend on one mixing angle: with one level the five parameters stay open.)"""
    h = h or yb()
    scheme = h.solve(truth)
    data = [ds.Levels(list(scheme.energies - scheme.energies[0] + np.r_[
        0, rng.normal(0, 1.0, len(scheme) - 1)]), sigma=1.0)]
    other = next(i for i, irrep in enumerate(scheme.irreps) if irrep != scheme.irreps[0])
    for name, states, level in (("171Yb", 4, 0), ("173Yb", 12, other)):
        nuc = nucleus(name, [n for n in free if name == "173Yb" or n == "r3"])
        t = spin_hamiltonian(scheme, level, name, **CONSTANTS)
        O = random_turn(rng)
        data.append(SpinTensors(
            replace(t, g=t.g @ O + rng.normal(0, 0.02, (3, 3)),
                    A=t.A @ O + rng.normal(0, 5e-3, (3, 3))),
            nuc, {"g": 0.02, "A": 5.0}, level=level, name=f"tensors {name}"))
        B = np.array([[0.0, 0.0, 0.0], [0.02, 0.0, 0.01]])[rng.integers(0, 2, 8)]
        e = np.array([hyperfine_levels(scheme, name, (level,), b, **CONSTANTS).energies for b in B])
        pairs = np.array([p for p in itertools.combinations(range(states), 2)
                          if p[1] - p[0] >= states // 3])
        lower, upper = pairs[rng.choice(len(pairs), 8, replace=len(pairs) < 8)].T
        f = 1e3 * (e[np.arange(8), upper] - e[np.arange(8), lower]) + rng.normal(0, 2.0, 8)
        data.append(HyperfineTransitions(np.abs(f), lower, upper, nuc, B=B, level=level, sigma=2.0,
                                         name=f"lines {name}"))
    return h, data


def test_planted_ytterbium():
    h, data = planted_yb(np.random.default_rng(3), free=("r3", "gamma_inf"))
    fit = DataFit(h, data, YB)
    assert fit.names == [*fit.problem.ham_names, "171Yb.r3", "173Yb.r3", "173Yb.gamma_inf"]
    result = fit.fit("lm", start={n: 1.05 * v for n, v in YB.items()})
    truth = YB | {"171Yb.r3": 9.0, "173Yb.r3": 9.0, "173Yb.gamma_inf": -60.0}
    pull = [(result.values[n] - truth[n]) / result.errors[n] for n in fit.names]
    assert np.abs(pull).max() < 3.5 and np.all(np.isfinite(pull))
    assert chi2_law.sf(result.chi2, result.dof) > 1e-3
    assert not result.misfit


def test_one_nucleus_is_one_parameter_with_one_prior():
    h, scheme = yb(), yb().solve(YB)
    shared = nucleus("173Yb", ("r3", "kappa"), priors={"kappa": (0.05, 0.02)})
    t = spin_hamiltonian(scheme, 0, "173Yb", **CONSTANTS)
    data = [SpinTensors(t, shared, {"g": 0.01, "A": 1.0}, name="a"),
            SpinTensors(spin_hamiltonian(scheme, 1, "173Yb", **CONSTANTS), shared,
                        {"g": 0.01, "A": 1.0}, level=1, name="b"),
            ds.Levels(list(scheme.energies - scheme.energies[0]), sigma=1.0)]
    fit = DataFit(h, data, YB)
    assert fit.names[-2:] == ["173Yb.r3", "173Yb.kappa"]
    result = fit.fit("lm")
    assert result.sets["173Yb priors"][1] == 1
    # inside one multiplet r3 and kappa are one factor: kappa keeps the error of its prior
    assert result.errors["173Yb.kappa"] == pytest.approx(0.02, rel=1e-3)
    assert np.isinf(result.information["173Yb.r3"]["173Yb priors"])
    assert np.isfinite(result.information["173Yb.r3"]["a"])             # b still knows r3
    # without the prior g and A leave both open; Q, which knows r3 but not kappa, settles them
    alone = nucleus("173Yb", ("r3", "kappa"))
    tensors = [spin_hamiltonian(scheme, i, "173Yb", **CONSTANTS) for i in range(4)]
    for sigma, is_open in (({"g": 0.01, "A": 1.0}, True), ({"g": 0.01, "A": 1.0, "Q": 1.0}, False)):
        found = DataFit(h, [data[2]] + [SpinTensors(t, alone, sigma, level=i, name=f"level {i}")
                                        for i, t in enumerate(tensors)], YB).fit("lm")
        assert (found.state == "open") == is_open, found.summary()
        errors = [found.errors[n] for n in ("173Yb.r3", "173Yb.kappa")]
        assert np.all(np.isnan(errors) if is_open else np.isfinite(errors)), errors
    with pytest.raises(ValueError, match="one nucleus"):
        DataFit(h, [data[0], SpinTensors(t, "173Yb", {"g": 0.01}, name="c")], YB)


def planted_er(rng, h, levels=(0, 1, 2)):
    """Levels, and tensors and lines of three doublets, of Er3+ without symmetry."""
    scheme, er167 = h.solve(ER), nucleus("167Er", ("r3", "gamma_inf"))
    count = 1e-3 * np.r_[0, rng.normal(0, 1, len(scheme) - 1)]
    nuclear = []
    for level in levels:
        t = spin_hamiltonian(scheme, level, "167Er", **CONSTANTS)
        O, noise = random_turn(rng), rng.normal(0, 1, (3, 3))
        nuclear.append(SpinTensors(
            replace(t, g=t.g @ O + rng.normal(0, 0.02, (3, 3)),
                    A=t.A @ O + rng.normal(0, 2e-3, (3, 3)),
                    Q=t.Q + 5e-4 * (np.triu(noise) + np.triu(noise, 1).T)),
            er167, {"g": 0.02, "A": 2.0, "Q": 0.5}, level=level, name=f"tensors {level}"))
        e = 1e3 * hyperfine_levels(scheme, "167Er", (level,), **CONSTANTS).energies
        lower = np.arange(0, 12)
        upper = lower + rng.integers(2, 5, 12)
        nuclear.append(HyperfineTransitions(np.abs(e[upper] - e[lower] + rng.normal(0, 0.5, 12)),
                                            lower, upper, er167, level=level, sigma=0.5,
                                            name=f"lines {level}"))
    return [ds.Levels(list(scheme.energies - scheme.energies[0] + 1e3 * count), sigma=1.0)], nuclear


def test_planted_erbium_without_symmetry():
    """27 crystal-field parameters: the seven splittings of one multiplet leave them open; with the
    tensors and lines of three doublets all are determined and found."""
    h = er()
    levels, nuclear = planted_er(np.random.default_rng(8), h)
    start = {n: v + 3.0 for n, v in ER.items()}
    alone = DataFit(h, levels, ER).fit("lm", start=start)
    assert alone.state == "open"
    assert not np.isfinite([alone.errors[n] for n in ER]).any()
    result = DataFit(h, levels + nuclear, ER).fit("lm", start=start)
    truth = ER | {"167Er.r3": 9.0, "167Er.gamma_inf": -60.0}
    pull = np.array([(result.values[n] - v) / result.errors[n] for n, v in truth.items()])
    assert result.state == "local" and np.isfinite(pull).all(), result.state_text
    assert np.abs(pull).max() < 4 and np.sqrt(np.mean(pull**2)) < 1.6
    assert chi2_law.sf(result.chi2, result.dof) > 1e-3


# ------------------------------------------------------------------ the lowest minimum of the turn

def lowest(calculated, y, sigma, rng, mirrors, n=48):
    """chi2 minimised over the turn by brute force, from ``n`` random turns."""
    best = np.inf
    for k in range(n):
        O = random_turn(rng) * (-1 if mirrors and k % 2 else 1)

        def off(v, O=O):
            turned = O @ Rotation.from_rotvec(v).as_matrix()
            return np.concatenate([((t @ turned - d) / e).ravel()
                                   for t, d, e in zip(calculated, y, sigma)])
        best = min(best, 2 * least_squares(off, np.zeros(3), xtol=1e-12, ftol=1e-12).cost)
    return best


@pytest.mark.parametrize("parts", ["g", "gA"])
@pytest.mark.parametrize("relative", [0.02, 0.05, 0.1])
def test_the_turn_is_the_lowest_minimum(parts, relative):
    """Errors in per cent of each element, so that several minima exist; a single start from the
    singular value decomposition misses the lowest in three of four cases."""
    h, rng = er(), np.random.default_rng(int(100 * relative))
    scheme = h.solve(ER)
    for level in range(8):
        t = spin_hamiltonian(scheme, level, "167Er", **CONSTANTS)
        u, _, vt = np.linalg.svd(t.g)
        O = vt.T @ u.T if level % 2 else np.eye(3)                # g printed in symmetric form
        true = {"g": t.g @ O, "A": 1e3 * t.A @ O}
        y, sigma = {}, {}
        for p, floor in (("g", 0.01), ("A", 1.0)):
            noise = rng.normal(size=(3, 3))
            y[p] = true[p] + (relative * np.abs(true[p]) + floor) * (
                noise if level % 2 == 0 else np.triu(noise) + np.triu(noise, 1).T)
            sigma[p] = relative * np.abs(y[p]) + floor
        data = SpinTensors(replace(t, g=y["g"], A=1e-3 * y["A"]), nucleus("167Er"),
                           {p: sigma[p] for p in parts}, level=level)
        used, seen = (v.reshape(-1, 3, 3) for v in (data.shape, data.y))                # GHz
        best = lowest([getattr(t, p) for p in parts], seen, used,
                      rng, parts == "g")
        assert chi2(h, ER, data) <= best * (1 + 1e-6) + 1e-8, level


@pytest.mark.parametrize("parts", ["g", "gA"])
@pytest.mark.parametrize("rank", [0, 1, 2])
def test_the_turn_of_tensors_without_full_rank(parts, rank):
    """g = (0, 0, g) of an Ising doublet, with A along the same axis: a turn about it changes
    nothing, and the curvature of chi2 is singular there."""
    rng = np.random.default_rng(rank)
    for trial in range(12):
        size = np.array([0.0, 0.0, 15.0]) if rank == 1 else np.array([0.0, 6.0, 15.0]) * (rank > 0)
        left = np.eye(3) if trial % 2 else random_turn(rng)
        calculated = [left @ np.diag(f * size) for f in (1.0, 70.0)][:len(parts)]
        O = np.eye(3) if trial % 3 == 0 else random_turn(rng)
        noise = [0.0, 1.0, 8.0][trial % 3]                       # 8: far from the data
        y, sigma = [], []
        for t in calculated:
            true = t @ O
            e = 0.05 * np.abs(true) + (0.01 if trial % 2 else 1e-3 * np.abs(true).max() + 1e-6)
            y.append(true + noise * e * rng.normal(size=(3, 3)))
            sigma.append(e)
        k, turn, found = _nearest_turn([(p, t, d.ravel(), 1 / e.ravel()) for p, t, d, e in zip(
            parts, calculated, y, sigma)], parts == "g", np.ones((1, len(parts))), np.zeros(1))
        assert turn @ turn.T == pytest.approx(np.eye(3), abs=1e-12)
        assert found <= lowest(calculated, y, sigma, rng, parts == "g") * (1 + 1e-6) + 1e-8
    # many points, with every choice of the signs: nothing is singular
    for trial in range(300):
        size = np.array([0.0, 0.0, 15.0]) if rank == 1 else np.array([0.0, 6.0, 15.0]) * (rank > 0)
        O, pieces = random_turn(rng), []
        for p, f in zip(parts, (1.0, 70.0)):
            true = np.diag(f * size) @ O
            e = 0.05 * np.abs(true) + 0.01
            pieces.append((p, np.diag(f * size * rng.uniform(0.9, 1.1)),
                           (true + e * rng.normal(size=(3, 3))).ravel(), 1 / e.ravel()))
        signs = np.array(list(itertools.product((1.0, -1.0), repeat=len(parts))))
        k, turn, found = _nearest_turn(pieces, parts == "g", signs, np.zeros(len(signs)))
        assert np.isfinite(found)


@pytest.mark.parametrize("ion, name", [("Ho3+", "165Ho"), ("Tb3+", "159Tb")])
def test_ising_doublets(ion, name):
    """S4 leaves the non-Kramers doublets only g and A along z."""
    h = Hamiltonian(Ion(ion, basis="multiplet"), "S4")
    names = ["B20", "B40", "B44", "B44i", "B60", "B64", "B64i"]
    given = nucleus(name)
    fields = [dict(zip(names, [69.0, 164.0, 66.0, -261.0, 181.0, 89.0, -107.0]))]
    fields += [dict(zip(names, np.random.default_rng(i).normal(size=7) * 200)) for i in range(12)]
    count = 0
    for seed, field in enumerate(fields):
        scheme, rng = h.solve(field), np.random.default_rng(seed)
        for level in np.flatnonzero(scheme.degeneracy == 2)[:3]:
            try:
                t = spin_hamiltonian(scheme, int(level), name, **CONSTANTS)
            except ValueError:                                              # a singlet too close
                continue
            assert np.linalg.svd(t.g)[1][1] < 1e-6
            O = random_turn(rng)
            sigma = {"g": 0.05 * np.abs(t.g @ O) + 0.01, "A": 50 * np.abs(t.A @ O) + 1.0}
            noise = rng.normal(size=(2, 3, 3))
            data = SpinTensors(replace(t, g=t.g @ O + sigma["g"] * noise[0], signs_known=False,
                                       A=t.A @ O + 1e-3 * sigma["A"] * noise[1]),
                               given, sigma, level=int(level))
            problem = DataFit(h, data, field).problem
            x = np.array([field[n] for n in problem.ham_names])
            at = [float(r @ r) for r in map(problem.residual, np.outer([1.0, 0.99, 1.01], x))]
            assert at[0] < 45 and problem.linear_count(x) in (2, 3)         # 16 or 15 data
            if count % 6 == 0:
                levels = ds.Levels(list(scheme.energies - scheme.energies[0]), sigma=1.0)
                result = DataFit(h, [levels, data], field).fit("lm")
                assert result.state != "failed" and result.chi2 <= at[0] + 1e-6
            count += 1
    assert count > 20


@pytest.mark.parametrize("parts", ["g", "gA"])
def test_errors_of_each_element_accept_the_truth(parts):
    h, rng = er(), np.random.default_rng(1)
    scheme, data = h.solve(ER), []
    for level in range(8):
        t = spin_hamiltonian(scheme, level, "167Er", **CONSTANTS)
        sigma = {"g": 0.05 * np.abs(t.g) + 0.01, "A": 50 * np.abs(t.A) + 1.0}
        noise = rng.normal(size=(2, 3, 3))
        data.append(SpinTensors(replace(t, g=t.g + sigma["g"] * noise[0],
                                        A=t.A + 1e-3 * sigma["A"] * noise[1]), nucleus("167Er"),
                                {p: sigma[p] for p in parts}, level=level, name=f"level {level}"))
    # 9 or 18 numbers less the three turns; the parameters are those of the truth
    assert 1e-3 < chi2_law.sf(chi2(h, ER, data), 8 * (9 * len(parts) - 3)) < 1 - 1e-3


def test_chi2_is_continuous():
    """Along a line on which the lowest minimum changes: steps shrink with the distance."""
    h, rng = er(), np.random.default_rng(0)
    t = spin_hamiltonian(h.solve(ER), 0, "167Er", **CONSTANTS)
    sigma = 0.05 * np.abs(t.g) + 0.01
    data = SpinTensors(replace(t, g=t.g + sigma * rng.normal(size=(3, 3)), signs_known=False),
                       nucleus("167Er"), {"g": sigma, "A": 50 * np.abs(t.A) + 1.0})
    problem = DataFit(h, data, ER).problem
    x = np.array([ER[n] for n in problem.ham_names])
    way = 400 * rng.normal(size=len(x))

    def value(s):
        r = problem.residual(x + s * way)
        return r @ r

    largest = [np.abs(np.diff([value(s) for s in np.linspace(0, 1, n + 1)])).max()
               for n in (100, 400, 1600)]
    assert largest[1] < 0.5 * largest[0] and largest[2] < 0.5 * largest[1]


def test_symmetric_tensors_have_six_numbers():
    """xy and yx of a tensor printed in symmetric form are one number: their two terms count once."""
    t = SpinHamiltonian.from_tensors(3.5, g=np.array([[2.0, 0.5, 0.3], [0.5, 3, 0.4], [0.3, 0.4, 4]]))
    assert SpinTensors(t, "167Er", {"g": 0.1}).shape.reshape(3, 3) == pytest.approx(
        0.1 * np.where(np.eye(3), 1, np.sqrt(2)))
    plain = SpinHamiltonian.from_tensors(3.5, g=np.diag([2.0, 3, 4]))
    assert SpinTensors(plain, "167Er", {"g": 0.1}).shape == pytest.approx(np.full(9, 0.1))


@pytest.mark.parametrize("tensor, count", [
    ([[2, 0, 0], [0, 3, 0], [0, 0, 4]], 3), ([[2, 0, 0], [0, 2, 0], [0, 0, 4]], 2),
    ([[2, 0, 0], [0, 2, 0], [0, 0, 2]], 1), ([[2, 1, 3], [1, 3, 5], [3, 5, 4]], 6),
    ([[2, 1, 0], [1, 3, 0], [0, 0, 4]], 4), ([[2, 1, 0], [6, 3, 0], [0, 0, 4]], 5),
    ([[2, 1, 3], [6, 3, 5], [8, 7, 4]], 9), ([[0, 0, 0], [0, 0, 0], [0, 0, 4]], 1),
    ([[2, 1, 0], [1, 3, 5], [0, 5, 4]], 6)])           # the last zero is a measured one
def test_a_tensor_holds_its_distinct_numbers(tensor, count):
    t = SpinHamiltonian.from_tensors(3.5, g=np.array(tensor, float))
    data = SpinTensors(t, "167Er", {"g": 0.1})
    printed = data.printed()
    assert printed.shape == (9, count) and printed.T @ printed == pytest.approx(np.eye(count))
    # one standard error of a number changes chi2 by one
    assert np.sum((0.1 * (printed > 0) / data.shape[:, None]) ** 2, axis=0) == pytest.approx(
        np.ones(count))
    every = np.arange(1.0, 10).reshape(3, 3) / 50
    assert SpinTensors(t, "167Er", {"g": every}).printed().shape[1] >= count     # other errors


@pytest.mark.parametrize("form", ["axial g", "axial g, A", "symmetric g", "symmetric g, A", "full"])
def test_mean_chi2_is_the_count_of_the_printed_numbers(form):
    """At the true parameters, with one error for each number that is printed."""
    h, R, rng = yb(), euler_matrix(0.7, 1.1, 0.4), np.random.default_rng(0)
    t = spin_hamiltonian(h.solve(YB), 0, "171Yb", r3=9.0)
    sigma = {"g": 0.02, "A": 5.0} if form.endswith("A") or form == "full" else {"g": 0.02}
    found = []
    for _ in range(300):
        if form.startswith("axial"):
            noise, site = [np.diag(rng.normal(size=2)[[0, 0, 1]]) for _ in range(2)], None
            g, A = t.g, t.A
        elif form.startswith("symmetric"):
            noise, site = [np.triu(n) + np.triu(n, 1).T for n in rng.normal(size=(2, 3, 3))], R
            g, A = R @ t.g @ R.T, R @ t.A @ R.T
        else:
            noise, site, O = rng.normal(size=(2, 3, 3)), None, random_turn(rng)
            g, A = t.g @ O, t.A @ O
        data = SpinTensors(replace(t, g=g + 0.02 * noise[0], A=A + 5e-3 * noise[1]),
                           Nucleus("171Yb", r3=9.0), sigma, site=site)
        problem = DataFit(h, data, YB).problem
        x = np.array([YB[n] for n in problem.ham_names])
        r = problem.residual(x)
        found.append((r @ r, len(r) - problem.linear_count(x)))
        if form.startswith("axial"):          # what the residual bootstrap draws from: whole errors
            assert np.delete(problem.of_numbers(r), problem.idle_rows) == pytest.approx(
                -np.concatenate([np.diag(n)[[0, 2]] for n in noise[:len(sigma)]]), abs=1e-9)
    value, count = np.array(found).T
    # rounding of the count: 0.5
    assert abs(value.mean() - count.mean()) < 0.5 + 4 * value.std() / np.sqrt(300), count.mean()
    assert count.mean() == pytest.approx({"axial g": 2, "axial g, A": 4, "full": 15}.get(
        form, count.mean()))
    assert problem.idle == len(r) - {"axial g": 2, "axial g, A": 4, "symmetric g": 6,
                                     "symmetric g, A": 12, "full": 18}[form]


# ------------------------------------------------------------------ signs of a paper

def test_signs_that_levels_do_not_show():
    """g and g_n reversed keep all levels; A and Q reversed turn them upside down, at every field but
    for the small quadratic Zeeman terms; A reversed alone changes the intervals."""
    t = spin_hamiltonian(er().solve(ER), 0, "167Er", **CONSTANTS)
    t = replace(t, quadratic=0 * t.quadratic, quadratic_spin=0 * t.quadratic_spin)
    for B in (np.zeros(3), FIELD):
        e = t.system().levels(B)
        same = replace(t, g=-t.g, g_n=-t.g_n)
        assert same.system().levels(B) == pytest.approx(e, abs=1e-9)
        flipped = replace(t, octupole=-t.octupole, hexadecapole=-t.hexadecapole)        # with A, Q
        assert replace(flipped, A=-t.A, Q=-t.Q).system().levels(B) == pytest.approx(-e[::-1], abs=1e-9)
        assert replace(flipped, g=-t.g, g_n=-t.g_n, A=-t.A, Q=-t.Q).system().levels(B) == pytest.approx(
            -e[::-1], abs=1e-9)
        alone = replace(t, A=-t.A).system().levels(B)
        assert np.abs(np.diff(alone) - np.diff(e)[::-1]).max() > 1e-3                      # GHz


def printed_positive(scheme, level, known):
    """171Yb with |g| and |A| of the principal axes, as EPR papers print them."""
    t = spin_hamiltonian(scheme, level, "171Yb", r3=9.0)
    return SpinTensors(replace(t, g=np.abs(t.g), A=np.abs(t.A), signs_known=known),
                       Nucleus("171Yb", r3=9.0), {"g": 0.02, "A": 5.0}, level=level,
                       name=f"level {level}")


def test_a_paper_that_prints_magnitudes():
    h, scheme = yb(), yb().solve(YB)
    levels = ds.Levels(list(scheme.energies - scheme.energies[0]), sigma=1.0)
    data = [levels, *(printed_positive(scheme, i, False) for i in (0, 1))]
    result = DataFit(h, data, YB).fit("lm", start={n: 1.05 * v for n, v in YB.items()})
    assert result.chi2 < 1e-6 and result.state == "local"
    assert [result.values[n] for n in YB] == pytest.approx(list(YB.values()), abs=1e-3)
    assert any("A and Q reversed in the data" in n for n in result.notes)
    strict = printed_positive(scheme, 0, True)
    assert chi2(h, YB, strict) > 1e4
    assert any("signs_known=False" in n and "reversed" in n for n in strict.notes)


def test_opposite_signs_in_two_sets_are_said():
    """At a wrong field one tensor fits as printed and the other with A and Q reversed: a warning. At
    the truth, or where the signs of one set do not matter, none."""
    h, scheme = yb(), yb().solve(YB)
    data = [printed_positive(scheme, i, False) for i in (0, 1)]
    fit = DataFit(h, data, YB)
    x = np.array([YB[n] for n in fit.problem.ham_names])
    fit.problem.residual(x)
    assert opposite_signs(fit.problem.data) == []
    one = data[0]
    t = one._seen
    other = SpinTensors(SpinHamiltonian.from_tensors(0.5, g=t["g"], A=t["A"]), one.nucleus,
                        {"g": 0.02, "A": 5.0}, name="other")
    problem = DataFit(h, [data[0], other], YB).problem
    problem.residual(x)
    (said,) = opposite_signs(problem.data)
    assert "other fit with A and Q as printed, level 0 with both reversed" in said
    result = DataFit(h, [ds.Levels(list(scheme.energies - scheme.energies[0]), sigma=1.0), data[0],
                         other], YB).fit("lm")
    assert said.split(";")[0] in " ".join(result.warnings)


def test_the_sign_of_g_against_that_of_g_n():
    """171Yb with |g|: with g_n of the nucleus the intervals at a field are others than those of the
    ion, with -g_n they are the same; without g_n the note is about zero field."""
    h, t = yb(), spin_hamiltonian(yb().solve(YB), 0, "171Yb", r3=9.0)
    B = np.array([0.1, 0.0, 0.3])
    e = np.diff(t.system().levels(B))
    for g_n, differ, words, warned in (
            (t.g_n, True, "with g and g_n reversed", True),
            (-t.g_n, False, "No spectrum shows the difference", False),
            (0 * t.g_n, True, "Without a field no spectrum shows", False)):
        data = SpinTensors(replace(t, g=-t.g, g_n=g_n, signs_known=False), Nucleus("171Yb", r3=9.0),
                           {"g": 0.02, "A": 5.0})
        assert chi2(h, YB, data) < 1e-12
        seen = np.abs(np.diff(replace(t, g=-t.g, g_n=g_n).system().levels(B)) - e).max() > 1e-3
        assert seen == differ
        assert any(words in n for n in data.notes)
        assert any("the sign of g is opposite" in n for n in data.notes) == warned
    # g and A reversed with g_n kept: the same intervals only without Q and without a field
    for field, differ in ((np.zeros(3), False), (B, True)):
        a, b = (np.diff(s.system().levels(field)) for s in (t, replace(t, g=-t.g, A=-t.A)))
        assert (np.abs(a - b[::-1]).max() > 1e-4) == differ


# ------------------------------------------------------------------ close levels, truncated basis

TB = {"B20": 300.0, "B22": 300.0, "B40": -200.0, "B44": 100.0, "B60": 200.0, "B64": 30.0}


def terbium(b22, level, both):
    """Lines of level 2 or 0 of 159Tb in D2, in the field of ``b22``, from all states."""
    h = Hamiltonian(Ion("Tb3+", basis="multiplet"), "D2")
    B = np.array([0, 0, 0.05])
    e = 1e3 * hyperfine_levels(h.solve(TB | {"B22": b22}), "159Tb", both, B, method="full",
                               **CONSTANTS).energies
    return h, HyperfineTransitions(e[1:4] - e[0], [0, 0, 0], [1, 2, 3], nucleus("159Tb"), B=B,
                                   level=level, sigma=1.0)


def test_close_levels_in_the_fit():
    # far apart (9 cm^-1): the truth, from a start on the other side of the crossings between
    h, lines = terbium(300.0, 2, (2, 3))
    found = DataFit(h, lines, TB, free=["B22"]).fit("lm", start={"B22": 400.0})
    assert found.chi2 < 0.1 and found.values["B22"] == pytest.approx(300.0, abs=0.5)
    # 0.05 cm^-1 apart: no fit of one of them alone can end near the truth, and it says why
    h, lines = terbium(300.0, 0, (0, 1))
    fit = DataFit(h, lines, TB, free=["B22"])
    with pytest.raises(ValueError, match="level 1 .* too close .* level = a list of both"):
        fit.problem.residual(np.array([300.0]))
    with pytest.raises(ValueError, match="too close"):
        fit.fit("lm", start={"B22": -350.0})
    ended = fit.fit("lm", start={"B22": 400.0})
    assert ended.state == "failed"
    assert any("close levels: crystal-field level 1" in w for w in ended.warnings)
    both = DataFit(h, terbium(300.0, (0, 1), (0, 1))[1], TB, free=["B22"])
    right = both.fit("lm", start={"B22": 400.0})
    assert right.chi2 < 0.1 and right.values["B22"] == pytest.approx(300.0, abs=0.1)


@pytest.mark.parametrize("truth", [300.0, 362.0])
@pytest.mark.parametrize("free", [["B22"], ["B20", "B22"]])
def test_a_fit_at_the_edge_says_so(truth, free):
    """The start is on the far side of the region where level 1 is too close to treat level 0 alone:
    the result says that, and what to do."""
    h, lines = terbium(truth, 0, (0, 1))
    result = DataFit(h, lines, TB, free=free).fit("lm", start={"B22": 420.0})
    assert result.state == "failed" or result.misfit
    assert "level 1" in result.edge and "level = a list of both" in result.edge
    assert result.edge in result.state_text and "Check the ion" not in result.state_text
    assert result.state != "failed" or "check the assignment of the lines" in result.state_text
    assert result.edge in result.summary()
    # not for a good fit, nor for a bad one elsewhere
    assert DataFit(h, terbium(420.0, 0, (0, 1))[1], TB, free=free).fit(
        "lm", start={"B22": 425.0}).edge == ""


def test_a_fit_that_ends_next_to_the_limit():
    """Its test for a minimum needs the points beside it, also those beyond the limit."""
    h, lines = terbium(400.0, 0, (0, 1))
    e = 1e3 * hyperfine_levels(h.solve(TB | {"B22": 370.41}), "159Tb", 0, lines.fields[0],
                               **CONSTANTS).energies
    data = HyperfineTransitions(e[1:4] - e[0], [0, 0, 0], [1, 2, 3], nucleus("159Tb"),
                                B=lines.fields[0], sigma=1.0)
    result = DataFit(h, data, TB, free=["B22"]).fit("lm", start={"B22": 380.0})
    assert result.state == "local" and result.values["B22"] == pytest.approx(370.41, abs=1e-4)
    assert any("can be wrong by about" in w for w in result.warnings)


def test_a_field_that_brings_levels_close():
    h, lines = terbium(400.0, 0, (0, 1))               # 2.9 cm^-1
    x = np.array([400.0])
    DataFit(h, lines, TB, free=["B22"]).problem.residual(x)
    strong = replace_field(lines, [0, 0, 1.0])
    with pytest.raises(ValueError, match=r"too close to it at B = \[0.0, 0.0, 1.0\] T"):
        DataFit(h, strong, TB, free=["B22"]).problem.residual(x)


def replace_field(lines, B):
    return HyperfineTransitions(lines.to_data(lines.y), lines.lower, lines.upper, lines.nucleus,
                                B=B, level=lines.level, sigma=1.0)


@pytest.mark.slow
def test_a_crossing_on_the_way():
    """The start has the two lowest doublets exchanged. The order of energies decides which one is
    compared, so a single start can stop at a wrong place, with a misfit; several find the truth."""
    h, data = planted_yb(np.random.default_rng(3))
    one = DataFit(h, data, YB).fit("lm", start=YB | {"B20": -600.0})
    assert one.misfit and one.chi2 > 1e4
    several = DataFit(h, data, YB).fit(n_starts=4, seed=1)
    pull = [(several.values[n] - v) / several.errors[n] for n, v in YB.items()]
    assert not several.misfit and np.abs(pull).max() < 4


def test_a_truncated_basis_is_said():
    params = free_ion("Er3+") | ER
    line = [HyperfineTransitions([948.1], [0], [2], "167Er", sigma=1.0) for _ in range(2)]
    y = [DataFit(Hamiltonian(Ion("Er3+"), truncate=t), s, params, free=["B20"]).problem.calculated(
        np.array([ER["B20"]]), s)[0] for t, s in zip((None, 20000.0), line)]
    assert y == pytest.approx([948.07, 962.52], abs=0.02)
    assert not any("truncated" in n for n in line[0].notes)
    assert any("286 of 364 states are missing" in n for n in line[1].notes)


# ------------------------------------------------------------------ what is done with a result

def test_after_the_fit(tmp_path):
    h, data = planted_yb(np.random.default_rng(3), free=("r3",))
    result = DataFit(h, data, YB).fit("lm")
    assert not any("overlap" in w for w in result.warnings)
    levels = predict(result, ("levels",)).quantities["levels"].curves["solution 0"]
    width = (levels["upper"] - levels["lower"])[1:]
    assert np.all((0 < width) & (width < 5))
    save_result(result, tmp_path / "result.json")
    kept = load_result(tmp_path / "result.json")
    assert kept["values"] == pytest.approx(result.values)
    out = leave_one_out(result)
    assert len(out.errors) == result.problem.n_data
    lines = [e for n, e in zip(out.labels, out.errors) if n.startswith("lines")]
    assert np.nanmax(np.abs(lines)) < 5 * 2.0                        # MHz, noise 2


def test_leave_one_out_does_not_count_the_zeros_of_a_form():
    h, scheme, rng = yb(), yb().solve(YB), np.random.default_rng(5)
    sets = [ds.Levels(list(scheme.energies - scheme.energies[0]), sigma=1.0)]
    for level in (0, 1):
        t = spin_hamiltonian(scheme, level, "171Yb", r3=9.0)
        noise = [np.diag(rng.normal(size=2)[[0, 0, 1]]) for _ in range(2)]
        sets.append(SpinTensors(replace(t, g=t.g + 0.02 * noise[0], A=t.A + 5e-3 * noise[1]),
                                Nucleus("171Yb", r3=9.0), {"g": 0.02, "A": 5.0}, level=level,
                                name=f"level {level}"))
    out = leave_one_out(result := DataFit(h, sets, YB).fit("lm"))
    used = np.delete(out.errors, result.problem.idle_rows)
    assert len(out.errors) - len(used) == 28 and np.count_nonzero(np.isfinite(used)) > 5
    assert out.rms == pytest.approx(np.sqrt(np.nanmean(used**2)))


def test_a_nearly_symmetric_tensor_is_told():
    t = spin_hamiltonian(er().solve(ER), 0, "167Er", **CONSTANTS)
    g = np.array([[3.0, 0.5, 0.2], [0.5, 4.0, 0.1], [0.2, 0.1, 5.0]])
    other = g.copy()
    other[0, 1] += 0.01
    skew = np.where(np.triu(np.ones((3, 3)), 1), 0.02, 0.01)
    for tensor, sigma, said in ((g, 0.01, False), (other, 0.01, True), (g, skew, True)):
        notes = SpinTensors(replace(t, g=tensor), "167Er", {"g": sigma}).notes
        assert any("xy and yx count as two" in n for n in notes) == said


# ------------------------------------------------------------------ input

@pytest.mark.parametrize("call, message", [
    (lambda: Nucleus("166Er"), "unknown isotope|no nuclear spin"),
    (lambda: Nucleus("167Er", free={"r3": (5, 15)}), "needs a start value"),
    (lambda: Nucleus("167Er", r3=3.0, free={"r3": (5, 15)}), "between them"),
    (lambda: Nucleus("167Er", free={"r2": (5, 15)}), "cannot be free"),
    (lambda: Nucleus("171Yb", R_Q=0.1, free={"R_Q": (0, 1)}), "no quadrupole moment"),
    (lambda: Nucleus("167Er", priors={"kappa": (0, 1)}), "not free"),
    (lambda: Nucleus("167Er", r3=9.0, free={"r3": (5, 15)}, priors={"r3": (100.0, 1.0)}), "outside"),
    (lambda: HyperfineTransitions([1.0], [2], [1], "167Er"), "comes before"),
    (lambda: HyperfineTransitions([1.0], [0.5], [1], "167Er"), "whole numbers"),
    (lambda: HyperfineTransitions([-1.0], [0], [1], "167Er"), "not negative"),
    (lambda: HyperfineTransitions([1.0], [0], [1], "167Er", B=0.5), "one field"),
    (lambda: HyperfineTransitions([1.0], [0], [1], "167Er", unit="cm^-1"), "unknown unit"),
    (lambda: HyperfineTransitions([1.0], [0], [1], "167Er", site=2 * np.eye(3)), "orthogonal"),
    (lambda: SpinTensors(np.eye(3), "167Er", {"g": 1}), "SpinHamiltonian"),
    (lambda: SpinTensors(SpinHamiltonian.from_tensors(3.5, g=np.eye(3)), "167Er", 0.1), "names"),
    (lambda: SpinTensors(SpinHamiltonian.from_tensors(3.5, g=np.eye(3)), "167Er", {"Q": 0.1}),
     "gamma_inf"),
    (lambda: SpinTensors(SpinHamiltonian.from_tensors(2.5, g=np.eye(3)), "167Er", {"A": 0.1}),
     "nuclear spin"),
    (lambda: SpinTensors(SpinHamiltonian.from_tensors(2.5, Q=0.001 * np.diag([1, 1, -2])), "141Pr",
                         {"g": 0.1}), "no g and no A")])
def test_wrong_input(call, message):
    with pytest.raises(ValueError, match=message):
        call()


def test_wrong_input_that_the_ion_shows():
    line = HyperfineTransitions([1.0], [0], [16], "167Er", sigma=1.0)
    with pytest.raises(ValueError, match="16 hyperfine states"):
        DataFit(er(), line, ER).problem.residual(np.array(list(ER.values())))
    with pytest.raises(ValueError, match="not an isotope"):
        DataFit(yb(), line, YB)


def test_kinds_are_known():
    assert {"hyperfine-lines", "spin-tensors"} <= set(ds.kinds())


@pytest.mark.slow
def test_planted_erbium_whole_basis():
    """As above with all 364 states of 4f11 and a truncated basis of the same Hamiltonian: the
    tensors of 4I13/2 too, and the constants of the nucleus."""
    h = Hamiltonian(Ion("Er3+"), truncate=20000.0)
    params = free_ion("Er3+") | ER
    scheme = h.solve(params)
    er167 = nucleus("167Er", ("r3", "kappa", "gamma_inf"))
    data = [ds.Levels(list(scheme.energies[:26] - scheme.energies[0]), sigma=1.0)]
    for i in (0, 8):
        data.append(SpinTensors(spin_hamiltonian(scheme, i, "167Er", **CONSTANTS), er167,
                                {"g": 0.02, "A": 2.0, "Q": 0.5}, level=i, name=f"level {i}"))
    fit = DataFit(h, data, params)
    result = fit.fit("lm", start={n: v + 2.0 for n, v in ER.items()})
    assert result.chi2 < 1e-4
    assert result.values["167Er.r3"] == pytest.approx(9.0, abs=1e-2)


# ------------------------------------------------------------------ published data

def test_horvath_at_the_printed_parameters():
    """167Er:Y2SiO5, arXiv:1809.01058 (examples/15). The tables give the deviations that the paper
    states. In its basis, 4I15/2 and 4I13/2 alone, its field gives its calculated lines, its
    zero-field levels and its g; in the whole basis the lines are 28 MHz off (regression)."""
    out = runpy.run_path(str(EXAMPLES / "15_er_y2sio5_hyperfine.py"))["main"]()
    paper, printed = out["paper"], out["printed, their nucleus"]
    assert paper["zero field, spin Hamiltonian"] == pytest.approx(51.2, abs=0.05)
    assert paper["lines"] == pytest.approx(5.3, abs=0.05)
    assert paper["levels"] == pytest.approx(13.8, abs=0.1)          # 13.9 from whole numbers
    theirs = out["printed, basis of the paper"]
    assert theirs["their lines"] < 0.6 and theirs["zero field, crystal field"] < 0.6      # MHz
    assert theirs["r3"] == pytest.approx(10.50, abs=0.01)           # and not the 10.69 printed
    assert theirs["lines"] == pytest.approx(5.3, abs=0.3)
    assert theirs["zero field, spin Hamiltonian"] == pytest.approx(51.2, abs=0.3)
    assert theirs["largest g"] == pytest.approx(14.11, abs=0.01)
    assert printed["levels"] == pytest.approx(20.4, abs=0.1)
    assert printed["Y1 g"] < 0.1                                    # the error of the measured g
    assert printed["lines"] == pytest.approx(28.3, abs=0.2)
    assert out["printed"]["lines"] == pytest.approx(62.9, abs=0.3)


def test_terms_of_rank_3_and_4_are_not_dropped_in_silence():
    t = spin_hamiltonian(er().solve(ER), 0, "167Er", **CONSTANTS)
    notes = " ".join(SpinTensors(t, "167Er", {"g": 0.05, "A": 5.0}).notes)
    assert "octupole and hexadecapole of the tensors are not compared" in notes
    plain = replace(t, octupole=None, hexadecapole=np.zeros(9))
    assert "not compared" not in " ".join(SpinTensors(plain, "167Er", {"g": 0.05, "A": 5.0}).notes)


def test_the_sign_of_Q_is_open_without_A():
    """Without A among the data, the intervals do not show the sign of Q; in a doublet they do not
    show that of g_n either."""
    h, field = Hamiltonian(Ion("Pr3+", basis="multiplet"), "D2"), CASES[-1][3]
    pr = nucleus("141Pr")
    truth = replace(spin_hamiltonian(h.solve(field), 0, "141Pr", **CONSTANTS), signs_known=False)
    for paper, sigma in ((replace(truth, Q=-truth.Q), {"Q": 0.1}),
                         (replace(truth, Q=-truth.Q), {"M": 0.5, "Q": 0.1}),
                         (replace(truth, Q=-truth.Q, g_n=-truth.g_n), {"M": 0.5, "Q": 0.1})):
        data = SpinTensors(paper, pr, sigma)
        assert chi2(h, field, data) < 1e-12
        assert any("compared with Q reversed" in n and "H and -H" in n for n in data.notes)
        known = SpinTensors(replace(paper, signs_known=True), pr, sigma)
        assert chi2(h, field, known) > 100 and not any("reversed" in n for n in known.notes)
    h, er167 = er(), nucleus("167Er")
    truth = replace(spin_hamiltonian(h.solve(ER), 0, "167Er", **CONSTANTS), signs_known=False)
    sigma = {"g": 0.05, "M": 0.05, "Q": 0.1}
    for paper, parts, words in (
            (replace(truth, Q=-truth.Q), "gQ", "with Q reversed"),
            (replace(truth, Q=-truth.Q), "Q", "with Q reversed"),
            (replace(truth, g_n=-truth.g_n), "gM", "with g and g_n reversed"),
            (replace(truth, g=-truth.g, g_n=-truth.g_n), "gM", "with g and g_n reversed"),
            (replace(truth, Q=-truth.Q, g_n=-truth.g_n), "gMQ", "with g, g_n and Q reversed")):
        data = SpinTensors(paper, er167, {p: sigma[p] for p in parts})
        assert chi2(h, ER, data) < 1e-12
        assert any(words in n for n in data.notes)
        known = SpinTensors(replace(paper, signs_known=True), er167, {p: sigma[p] for p in parts})
        assert not any("reversed" in n for n in known.notes)
        if "g_n" not in words or not np.array_equal(paper.g, -truth.g):
            assert chi2(h, ER, known) > 100


def test_one_printed_number_of_an_axial_Q_costs_one():
    """Qxx = Qyy = -Qzz/2 is one number: moved by its error it gives chi2 = 1 and counts as one
    datum; a Q with a trace holds two independent numbers, the difference of which is seen."""
    Q = np.diag([1.68e-3, 1.68e-3, -3.36e-3])                  # GHz
    sigma = np.diag([0.02, 0.02, 0.04]) + 0.02 * (1 - np.eye(3))

    def cost(tensor, errors, change):
        data = SpinTensors(SpinHamiltonian.from_tensors(3.5, Q=tensor), nucleus("167Er"),
                           {"Q": errors})
        w = 1 / data.shape                                      # rows xx yy zz xy xz yz, in MHz
        trace = w * np.r_[1, 1, 1, 0, 0, 0]
        trace /= np.linalg.norm(trace)
        r = w * np.r_[change, 0, 0, 0] * 1e-3
        return float(np.sum((r - (r @ trace) * trace) ** 2)), data

    chi, data = cost(Q, sigma, [-0.02, -0.02, 0.04])
    assert chi == pytest.approx(1.0)
    assert len(data.first()) - 1 == 1                           # one number besides the trace
    noise = data.printed().T @ data.printed()
    assert noise == pytest.approx(np.eye(data.printed().shape[1]))
    assert data.shape[:3] == pytest.approx(math.sqrt(2) * np.r_[2e-5, 2e-5, 4e-5])
    assert not any("twice" in n for n in data.notes)
    _, odd = cost(Q, np.full((3, 3), 0.02), [0, 0, 0])
    assert any("not twice that of Q_xx" in n for n in odd.notes)
    # with a trace, xx = yy and zz are independent: var(zz - xx) is the sum of both
    chi, _ = cost(np.diag([1e-3, 1e-3, 3e-3]), sigma, [0, 0, 0.04])
    assert chi == pytest.approx(0.04**2 / (0.02**2 + 0.04**2))
    # one number for Q stays the error of xy
    assert cost(Q, 0.02, [0, 0, 0])[1].shape == pytest.approx(
        2e-5 * np.r_[[math.sqrt(2)] * 3, [1] * 3])


def test_a_reversal_that_the_A_of_the_paper_excludes_is_warned_of():
    """Without A among the data g_n and Q are tried reversed alone; where the tensors hold an A, their
    levels are then not those of the solution, unless g is reversed with g_n."""
    for h, at, name in ((yb(), YB, "171Yb"), (yb(), YB, "173Yb"), (er(), ER, "167Er")):
        truth = replace(spin_hamiltonian(h.solve(at), 0, name, **CONSTANTS), signs_known=False)

        def notes(paper, sigma, h=h, at=at, name=name):
            data = SpinTensors(paper, nucleus(name), sigma)
            assert chi2(h, at, data) < 1e-12
            return " ".join(data.notes)

        said = notes(replace(truth, g_n=-truth.g_n), {"g": 0.02, "M": 0.05})
        assert "the sign of g_n of the data is opposite" in said and "No spectrum" not in said
        said = notes(replace(truth, g=-truth.g, g_n=-truth.g_n), {"g": 0.02, "M": 0.05})
        assert "opposite" not in said and "No spectrum shows the difference" in said
        # |g| and |A| of a paper that agree with the solution in what is compared
        said = notes(replace(truth, A=np.abs(truth.A)), {"g": 0.02, "M": 0.05})
        assert "reversed" not in said and "opposite" not in said
        if truth.I >= 1:
            said = notes(replace(truth, Q=-truth.Q), {"g": 0.02, "Q": 0.1})
            assert "the sign of Q of the data is opposite" in said
            # A and Q of a paper reversed together keep the intervals
            said = notes(replace(truth, A=-truth.A, Q=-truth.Q), {"g": 0.02, "Q": 0.1})
            assert "compared with Q reversed" in said and "opposite" not in said


def test_opposite_signs_of_Q_without_A():
    def said(h, at, sets):
        problem = DataFit(h, sets, at).problem
        problem.residual(np.array([at[n] for n in problem.ham_names]))
        return opposite_signs(problem.data)

    def tensors(h, at, name, level=0):
        t = spin_hamiltonian(h.solve(at), level, name, **CONSTANTS)
        return replace(t, signs_known=False)

    h, sigma = yb(), {"g": 0.02, "Q": 0.1}
    low, high = (tensors(h, YB, "173Yb", i) for i in (0, 1))
    turned = replace(high, Q=-high.Q)
    for second, expected in ((high, 0), (turned, 1)):
        found = said(h, YB, [SpinTensors(low, nucleus("173Yb"), sigma, name="a"),
                             SpinTensors(second, nucleus("173Yb"), sigma, level=1, name="b")])
        assert len(found) == expected
    assert "a fit with Q as printed, b with it reversed" in found[0]
    # one paper split in two: g and A in one set, Q in the other
    (one,) = said(h, YB, [SpinTensors(low, nucleus("173Yb"), {"g": 0.02, "A": 1.0}, name="a"),
                          SpinTensors(replace(low, Q=-low.Q), nucleus("173Yb"), {"Q": 0.1},
                                      name="b")])
    assert "a fit with A and Q as printed, b with both reversed" in one
    dy = Hamiltonian(Ion("Dy3+", basis="multiplet"), "D2d")
    first, other = (tensors(dy, YB, name) for name in ("161Dy", "163Dy"))
    for second, expected in ((other, 0), (replace(other, Q=-other.Q), 1)):
        found = said(dy, YB, [SpinTensors(first, nucleus("161Dy"), sigma, name="a"),
                              SpinTensors(second, nucleus("163Dy"), sigma, name="b")])
        assert len(found) == expected
    assert found[0].startswith("161Dy/163Dy: a fit with Q as printed")


@pytest.mark.parametrize("Q", [(1.7, 1.7, -3.3), (0.3, 0.3, -0.7)])
def test_a_rounded_Q_is_without_trace_within_its_errors(Q):
    t = SpinHamiltonian.from_tensors(3.5, Q=1e-3 * np.diag(Q))
    errors = np.diag([0.05, 0.05, 0.1]) + 0.02 * (1 - np.eye(3))
    data = SpinTensors(t, nucleus("167Er"), {"Q": errors})
    assert data.shape[:3] == pytest.approx(math.sqrt(2) * np.r_[5e-5, 5e-5, 1e-4])


def test_the_warning_names_the_signs_that_disagree():
    h, er167 = er(), nucleus("167Er")
    truth = replace(spin_hamiltonian(h.solve(ER), 2, "167Er", **CONSTANTS), signs_known=False)
    for paper, sigma, key in (
            (replace(truth, A=-truth.A, Q=-truth.Q, g_n=-truth.g_n), {"g": 0.02, "Q": 0.1},
             "g_n"),
            (replace(truth, g=-truth.g, Q=-truth.Q, g_n=-truth.g_n), {"g": 0.02, "M": 0.05},
             "Q")):
        data = SpinTensors(paper, er167, sigma, level=2)
        assert chi2(h, ER, data) < 1e-12
        (said,) = [n for n in data.notes if "the sign of" in n]
        assert f"the sign of {key} of the data is opposite" in said


@pytest.mark.parametrize("ion, names, levels", [("Dy3+", ("161Dy", "163Dy"), (0, 0)),
                                                ("Nd3+", ("143Nd", "143Nd"), (0, 1))])
def test_a_paper_that_prints_A_positive_gets_no_warning_of_opposite_signs(ion, names, levels):
    """A and Q of a level are reversed together where A would be negative; which levels and isotopes
    that is differs, and one paper has one convention all the same."""
    h = Hamiltonian(Ion(ion, basis="multiplet"), "D2d")
    papers = []
    for name, level in zip(names, levels):
        t = replace(spin_hamiltonian(h.solve(YB), level, name, **CONSTANTS), signs_known=False)
        sign = np.sign(np.linalg.det(t.A))
        papers.append((name, level, replace(t, A=sign * t.A, Q=sign * t.Q)))
    for split in (False, True):
        sets = []
        for i, (name, level, t) in enumerate(papers):
            parts = ({"g": 0.02, "A": 1.0}, {"Q": 0.1}) if split else ({"g": 0.02, "Q": 0.1},)
            sets += [SpinTensors(t, nucleus(name), p, level=level, name=f"set {i} {k}")
                     for k, p in enumerate(parts)]
        if split and names[0] == names[1]:      # sets with A of two levels warn by their A, as before
            continue
        problem = DataFit(h, sets, YB).problem
        r = problem.residual(np.array([YB[n] for n in problem.ham_names]))
        assert float(r @ r) < 1e-12 and opposite_signs(problem.data) == []


# ------------------------------------------------------------------ 1.5: signs and counts said

@pytest.mark.parametrize("level", range(4))
def test_g_of_the_other_handedness_without_A_is_said(level):
    """Without A no experiment's chi2 holds the sign of det g, but a note does."""
    h = yb()
    t = spin_hamiltonian(h.solve(YB), level, "171Yb", r3=9.0)

    def said(g, known, parts={"g": 0.02}):
        data = SpinTensors(replace(t, g=g, signs_known=known), nucleus("171Yb"), parts, level=level)
        chi2(h, YB, data)
        return any("opposite to that of the crystal field (that of det g)" in n for n in data.notes)

    assert not said(t.g, True) and not said(t.g, False)
    assert said(-t.g, True)
    assert not said(-t.g, True, {"g": 0.02, "A": 5.0})          # there chi2 and its warning speak
    # magnitudes, as EPR papers print them, unless their signs are declared to count
    assert not said(np.abs(t.g), False)
    assert said(np.abs(t.g), True) == (np.linalg.det(t.g) < 0)


@pytest.mark.parametrize("Q, count", [((0, 0, 3), 1), ((0, -3, 3), 2), ((-1, -1, 2), 1),
                                      ((1, 2, 3), 2)])
@pytest.mark.parametrize("error", [0.02, np.diag([0.02, 0.02, 0.04]) + 0.02 * (1 - np.eye(3))])
def test_a_zero_on_the_diagonal_of_Q_is_a_number(Q, count, error):
    """Levels do not show the trace of Q: diag(0, 0, q) is the datum 2 q / 3 along z, not nothing."""
    t = SpinHamiltonian.from_tensors(3.5, Q=1e-3 * np.diag(Q))
    assert len(SpinTensors(t, nucleus("167Er"), {"Q": error}).first()) - 1 == count


def test_a_reversed_set_with_A_printed_positive_is_named_as_such():
    h, scheme = yb(), yb().solve(YB)
    hinted = []
    for name in ("171Yb", "173Yb"):                 # g_n of opposite sign; at level 2 A is definite
        t = replace(spin_hamiltonian(scheme, 2, name, r3=9.0), signs_known=False)
        sets = [SpinTensors(replace(t, A=sign * t.A), nucleus(name), {"g": 0.02, "A": 5.0}, level=2,
                            name=label) for sign, label in ((1, "a"), (-1, "b"))]
        problem = DataFit(h, sets, YB).problem
        problem.residual(np.array([YB[n] for n in problem.ham_names]))
        (said,) = opposite_signs(problem.data)
        hinted.append("b: no principal value of A is negative as given" in said)
        assert hinted[-1] == bool(np.linalg.eigvalsh(-t.A).min() >= 0)
    assert sorted(hinted) == [False, True]


def test_the_handedness_of_a_g_that_is_flat_within_its_errors_is_not_said():
    """A principal value of g within its error of zero leaves the sign of det g to the noise."""
    h = yb()
    t = spin_hamiltonian(h.solve(YB), 0, "171Yb", r3=9.0)
    assert np.linalg.det(t.g) < 0
    flat = np.diag([0.05, -3.0, -3.0])                          # det > 0
    for error, said in ((0.001, True), (0.1, False)):
        data = SpinTensors(replace(t, g=flat), nucleus("171Yb"), {"g": error})
        chi2(h, YB, data)
        assert any("opposite to that of the crystal field (that of det g)" in n for n in data.notes) == said


@pytest.mark.parametrize("pairs", [[(0, 1)], [(0, 2)], [(1, 2)], [(0, 1), (0, 2), (1, 2)]])
def test_a_Q_printed_only_off_the_diagonal_holds_the_diagonal_too(pairs):
    """Zeros on the diagonal of Q are two numbers that could have come out otherwise: with one
    element off the diagonal Q holds three data, with all three of them five."""
    Q = np.zeros((3, 3))
    for i, j in pairs:
        Q[i, j] = Q[j, i] = 1e-3 * (1 + i + j)
    data = SpinTensors(SpinHamiltonian.from_tensors(3.5, Q=Q), nucleus("167Er"), {"Q": 0.02})
    assert len(data.first()) - 1 == 2 + len(pairs)
