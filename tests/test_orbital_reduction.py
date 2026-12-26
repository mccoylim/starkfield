"""The orbital reduction factor k of mu = -mu_B (k L + g_s S) is one and the same everywhere: g
values, magnetisation, neutron and magnetic-dipole intensities, alone and in a joint fit.

Closed form used here: in a Kramers doublet Z_a = k L_a + g_s S_a = sum_b g_ab sigma_b / 2, so the
sum of |<m|Z_a|n>|^2 over the four pairs of its states is (g g^T)_aa / 2.
"""
import json

import numpy as np
import pytest

from starkfield import Hamiltonian, Ion, free_ion
from starkfield.fit import datasets as ds
from starkfield.fit._model import Model
from starkfield.fit.data import DataFit
from starkfield.fit.levels import Level
from starkfield.io import parse_problem
from starkfield.magnetism import powder_magnetization
from starkfield.neutron import Neutron
from starkfield.optical import Transitions
from starkfield.phonon import VibronicModel
from starkfield.response import perturbed, transition_response

K = 0.8
CF = {"B20": 200.0, "B40": -300.0, "B44": 100.0, "B60": 80.0, "B64": 50.0}
N = (1.0, 2.0, 2.0)                             # a direction without symmetry


def site(basis="multiplet", name="Yb3+"):
    h = Hamiltonian(Ion(name, basis=basis), "D2d")
    return h, CF | (free_ion(name) if basis == "full" else {})


@pytest.mark.parametrize("basis", ["multiplet", "full"])
def test_neutron_and_md_strengths_of_a_doublet_follow_g(basis):
    h, p = site(basis)
    traces = []
    for k in (1.0, K):
        scheme = h.solve(p, k=k)
        G = scheme.g_tensor(0).G
        traces.append(np.trace(G))
        n = np.array(N) / 3
        neutron = Neutron(scheme)
        assert neutron.strengths(N)[:2, :2].sum() == pytest.approx((np.trace(G) - n @ G @ n) / 2)
        assert neutron.strengths()[:2, :2].sum() == pytest.approx(np.trace(G) / 3)
        md = Transitions(scheme).md[:, :2, :2]
        np.testing.assert_allclose(np.sum(np.abs(md) ** 2, axis=(1, 2)), np.diag(G) / 2)
    assert traces[1] < 0.95 * traces[0]                     # k does matter here


def test_multiplet_form_is_the_projected_moment():
    """g_J J of the multiplet form, with k, against k L + g_s S projected on the multiplet."""
    h, p = site()
    scheme = h.solve(p)
    full, lande = (Neutron(scheme, form=f, k=K) for f in ("L+S", "multiplet"))
    np.testing.assert_allclose(lande.moments, full.moments, atol=1e-12)
    np.testing.assert_allclose(lande.orbital, full.orbital, atol=1e-12)
    np.testing.assert_allclose(full.orbital, K * Neutron(scheme).orbital, atol=1e-12)


def test_the_scheme_gives_k_and_plain_arrays_take_it():
    h, p = site()
    scheme = h.solve(p, k=K)
    arrays = (scheme.ion, scheme.states, scheme.vectors)
    for kind, attribute in ((Neutron, "moments"), (Transitions, "md")):
        own = getattr(kind(scheme), attribute)
        np.testing.assert_allclose(getattr(kind(*arrays, k=K), attribute), own, atol=1e-12)
        assert not np.allclose(getattr(kind(*arrays), attribute), own)          # default 1
        np.testing.assert_allclose(getattr(kind(scheme, k=1), attribute),
                                   getattr(kind(*arrays), attribute), atol=1e-12)


@pytest.mark.parametrize("k", [(0.0, 0.0, 1.0), -1.0, np.nan, "0.8"])
def test_a_k_that_is_no_positive_number_is_refused(k):
    h, p = site()
    for kind in (Neutron, Transitions):
        with pytest.raises(ValueError, match="orbital reduction factor"):
            kind(h.solve(p), k=k)


def test_another_k_than_that_of_states_in_a_field_is_refused():
    h, p = site()
    with pytest.raises(ValueError, match="solved in a field with k = 0.8"):
        Neutron(h.solve(p, (0, 0, 5.0), k=K), k=1.0)


@pytest.mark.parametrize("basis", ["multiplet", "full"])
def test_zeeman_of_the_transitions_is_solve_in_a_field(basis):
    h, p = site(basis)
    B = (0.5, -1.0, 3.0)
    turned = Transitions(h.solve(p, k=K)).zeeman(B)
    exact = h.solve(p, B, k=K)
    np.testing.assert_allclose(turned.energies, exact.states, atol=1e-7)
    np.testing.assert_allclose(np.abs(turned.md[:, :4, :4]),
                               np.abs(Transitions(exact).md[:, :4, :4]), atol=1e-7)


@pytest.fixture(scope="module")
def measured():
    """Exact neutron spectrum and powder M(B) of the planted field at k = 0.8."""
    h, p = site()
    truth = h.resolve(p)
    scheme = h.solve(truth, k=K)
    top = (scheme.states[-1] - scheme.states[0]) / 8.0655                     # meV
    E, B = np.linspace(0.1 * top, 1.2 * top, 200), np.linspace(1.0, 9.0, 9)
    y = Neutron(scheme).spectrum(E, 20.0, 2 * top, top / 30)
    M = np.array([powder_magnetization(h, truth, 2.0, b, k=K) for b in B])
    sets = lambda: [ds.NeutronSpectrum(E, y, 20.0, 1e-3 * y.max(), Ei=2 * top,  # noqa: E731
                                       resolution=top / 30, absolute=True),
                    ds.Magnetization(B, M, 2.0, 1e-3 * M.max())]
    return h, truth, sets


def test_a_joint_fit_at_k_returns_the_planted_parameters(measured):
    h, truth, sets = measured
    free = ["B20", "B40", "B44"]
    fit = DataFit(h, sets(), truth, free=free, k=K)
    x = np.array([truth[n] for n in fit.problem.ham_names])
    assert np.abs(fit.problem.residual(x)).max() < 0.01        # both sets use the same moment
    result = fit.fit("lm", start={n: 1.05 * truth[n] for n in free})
    np.testing.assert_allclose([result.params[n] for n in free], [truth[n] for n in free],
                               rtol=1e-5)
    assert not result.misfit
    # the data tell k = 1 apart: each set alone is far off at the planted parameters
    wrong = DataFit(h, sets(), truth, free=free).problem
    for part in wrong.slices().values():
        assert np.abs(wrong.residual(x)[part]).max() > 20


def test_a_data_set_used_again_takes_the_new_k(measured):
    """The intensity operators are kept between evaluations; k is part of what they depend on."""
    h, truth, sets = measured
    used, fresh = sets()[0], sets()[0]
    one, reduced = (Model(h, truth, ["B20"], k=k) for k in (1.0, K))
    first = used.curve(one, {}).offset                  # absolute: no scale column
    again = used.curve(reduced, {}).offset
    np.testing.assert_allclose(again, fresh.curve(reduced, {}).offset)
    assert np.abs(again - first).max() > 0.1 * first.max()


def test_optical_data_set_with_intensity_parameters_uses_k():
    """Magnetic-dipole intensities of the fit against the line list of starkfield.optical."""
    h, p = site("full")
    A = {"A232i": 1e-14}                                        # weak: the MD part dominates
    nu = np.linspace(9800.0, 11500.0, 1200)
    curves = []
    for k in (1.0, K):
        model = Model(h, p, ["B20"], k=k)
        data = ds.OpticalSpectrum(nu, np.ones(len(nu)), 50.0, fwhm=10.0, A=A,
                                  initial=(-1.0, 2000.0))
        curves.append(data.curve(model, {}).columns[:, 0])
        lines = Transitions(model.scheme, A=A).lines("absorption", initial=(-1.0, 2000.0))
        exact = sum(w * np.exp(-4 * np.log(2) * (nu - e) ** 2 / 100.0)
                    for e, w in zip(lines.energy, lines.weighted(50.0)))
        np.testing.assert_allclose(curves[-1] / curves[-1].max(), exact / exact.max(), atol=1e-4)
    assert np.abs(curves[1] / curves[0].max() - curves[0] / curves[0].max()).max() > 0.02


def test_response_keeps_k():
    h, p = site()
    V = {"B20": 0.0}
    np.testing.assert_allclose(perturbed(h, p, V, k=K).g_tensor(0).G,
                               h.solve(p, k=K).g_tensor(0).G, atol=1e-9)
    strain = {"B20": 1.0}
    slopes = [transition_response(h, p, strain, "171Yb", [0], 0, 3, B=(0.0, 0.0, 0.5), k=k)
              for k in (1.0, K)]
    assert abs(slopes[1] - slopes[0]) > 1e-3 * abs(slopes[0])


def test_level_fit_with_g_values_refuses_another_k():
    problem = {"ion": "Yb3+", "basis": "multiplet", "group": "D2d", "k": K,
               "parameters": {"B20": 200.0, "B40": -300.0}, "free": ["B20", "B40"],
               "levels": [{"energy": 0.0, "g": {"z": 3.0}, "g_sigma": 0.1}, 100.0, 300.0]}
    with pytest.raises(ValueError, match="level fit takes k = 1"):
        parse_problem(json.dumps(problem)).level_fit()
    del problem["levels"][0]["g"], problem["levels"][0]["g_sigma"]
    parse_problem(json.dumps(problem)).level_fit()              # energies do not depend on k
    problem["levels"][0] = {"energy": 0.0, "g": {"z": 3.0}, "g_sigma": 0.1}
    parse_problem(json.dumps(problem)).data_fit()


FREE = ["B20", "B40", "zeta"]


@pytest.mark.parametrize("name", ["Er3+", "Nd3+"])
@pytest.mark.parametrize("truncate", [60.0, None])
@pytest.mark.parametrize("k", [1.0, K])
def test_jacobian_of_levels_with_g_values(name, truncate, k):
    """Against differences of the residual, also where a free free-ion parameter moves the
    truncated basis and the slopes of the level problem are differences themselves."""
    h = Hamiltonian(Ion(name), "D2d", truncate=truncate)
    p = CF | free_ion(name)
    scheme = h.solve(p, k=k)
    E = scheme.energies - scheme.energies[0]
    levels = [Level(0.0, g={"z": scheme.g_tensor(0).along((0, 0, 1))}, g_sigma=0.1),
              *(Level(float(e)) for e in E[1:4])]
    problem = DataFit(h, ds.Levels(levels, 1.0), p, free=FREE, k=k).problem
    x = 1.001 * np.array([p[n] for n in problem.ham_names])
    match = problem.match(x)
    numerical = np.column_stack([
        (problem.residual(x + step, match) - problem.residual(x - step, match)) / (2 * step[j])
        for j, step in enumerate(np.diag(2e-6 * np.abs(x)))])
    for got, want in zip(problem.jacobian(x, match).T, numerical.T):
        np.testing.assert_allclose(got, want, atol=1e-4 * np.abs(want).max())
    # every route to a scheme of the level problem has k: kept, computed afresh, and a copy
    level = problem.level_problems["levels"]
    for lp in (level, level._copy()):
        lp._cached = (None, None)
        assert lp.solve(x[:len(problem.ham_names)]).k == k


def test_a_level_fit_hands_k_on_to_its_scheme():
    h, p = site()
    E = h.solve(p).states
    problem = {"ion": "Yb3+", "basis": "multiplet", "group": "D2d", "k": K,
               "parameters": {n: CF[n] for n in ("B40", "B44", "B60", "B64")}, "free": ["B20"],
               "levels": [float(e) for e in E[::2] - E[0]]}
    result = parse_problem(json.dumps(problem)).level_fit().fit("lm", start={"B20": 210.0})
    expected = h.solve(result.params, k=K).g_tensor(0).values
    np.testing.assert_allclose(result.scheme().g_tensor(0).values, expected)
    assert not np.allclose(expected, h.solve(result.params).g_tensor(0).values)


def test_vibronic_model_takes_k():
    h, p = site()
    modes = [(100.0, {"B20": 20.0})]
    own = VibronicModel(h.solve(p, k=K), modes).neutron().moments
    for model in (VibronicModel(h, modes, params=p, k=K), VibronicModel(h.solve(p), modes, k=K)):
        np.testing.assert_allclose(model.neutron().moments, own, atol=1e-12)
        assert model.scheme.k == K
    plain = VibronicModel(h, modes, params=p)
    assert plain.scheme.k == 1.0 and not np.allclose(plain.neutron().moments, own)
    with pytest.raises(ValueError, match="orbital reduction factor"):
        VibronicModel(h, modes, params=p, k=-1.0)
    with pytest.raises(ValueError, match="solved in a field with k = 0.8"):
        VibronicModel(h.solve(p, (0, 0, 5.0), k=K), modes, k=1.0)
