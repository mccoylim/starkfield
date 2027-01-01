"""One fit of a Hamiltonian to data of every kind: closed forms (Curie law, Brillouin function, a
two-level Schottky peak and neutron line), independent routes through the rest of the package,
recovery of known parameters, the Fisher matrix, and the published Yb2Ti2O7 scheme (J. Gaudet et
al., Phys. Rev. B 92, 134420 (2015), values in examples/literature)."""
import copy
import json
import math
import pickle
import re
from dataclasses import replace
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest
from scipy import constants as sc
from scipy.optimize import brentq

from starkfield import Hamiltonian, Ion, check, free_ion, magnetism
from starkfield.cli import main
from starkfield.io import load_problem
from starkfield.constants import G_S, GHZ, K_B, MEV, MU_B
from starkfield.field import convert, rotate
from starkfield.fit import _claims, _core, _model, _rivals, data as fitdata
from starkfield.fit import datasets as ds
from starkfield.fit._core import Problem, Search, _distinct, central_difference, refine
from starkfield.fit.result import Optimality, _at_bound
from starkfield.fit._model import Model
from starkfield.fit.data import DataFit
from starkfield.fit.levels import Level, LevelFit
from starkfield.fit.uncertainty import bootstrap, leave_one_out, mcmc, profile
from starkfield.magnetism import (heat_capacity, magnetization, powder_magnetization,
                                  susceptibility, zeeman_operators)
from starkfield.neutron import SIGMA_0, Neutron
from starkfield.optical import (Transitions, absorption_spectrum, emission_spectrum,
                                expand_intensity, intensity_basis)
from starkfield.predict import _turns, predict
from starkfield.symmetry import rotation_matrix

GAUDET = Path(__file__).parents[1] / "examples" / "literature" / "yb_yb2ti2o7_gaudet2015.json"
MOLAR = sc.N_A * sc.physical_constants["Bohr magneton"][0]      # A m^2/mol of one mu_B per ion
CF = ["B20", "B40", "B43", "B60", "B63", "B66"]


def near(fit, truth, factor=1.02):
    """Start values a little away from the truth."""
    return {n: factor * truth[n] for n in fit.problem.ham_names}


# ------------------------------------------------------------------------------ closed forms

@pytest.fixture(scope="module")
def free_yb():
    """Yb3+ ground multiplet without a crystal field, and its Lande factor."""
    return Hamiltonian(Ion("Yb3+", basis="multiplet"), "D3d"), 1 + (G_S - 1) / 7, 3.5


@pytest.mark.parametrize("quantity, unit, factor", [
    ("chi", "emu/mol", 1.0), ("chiT", "emu/mol", 1.0), ("inverse", "emu/mol", 1.0),
    ("chi", "m^3/mol", 4e-6 * np.pi), ("inverse", "m^3/mol", 4e-6 * np.pi)])
def test_curie_law(free_yb, quantity, unit, factor):
    h, g, J = free_yb
    T = np.array([2.0, 10.0, 77.0, 300.0])
    mu_b = sc.physical_constants["Bohr magneton"][0]
    si = sc.N_A * sc.mu_0 * (g * mu_b) ** 2 * J * (J + 1) / (3 * sc.k * T)      # m^3/mol
    chi = si * 1e6 / (4 * np.pi) * factor
    data = {"chi": chi, "chiT": chi * T, "inverse": 1 / chi}[quantity]
    fit = DataFit(h, ds.Susceptibility(T, data, 1e-6 * data, quantity=quantity, unit=unit), free=["B20"])
    assert np.abs(fit.problem.residual(np.zeros(1))).max() < 1e-2      # 1e-8 of the value


@pytest.mark.parametrize("unit, field_unit, factor", [
    ("mu_B", "T", 1.0), ("emu/mol", "Oe", MOLAR * 1e3), ("emu/g", "mT", MOLAR * 1e3 / 400.0),
    ("A m^2/kg", "G", MOLAR * 1e3 / 400.0), ("mu_B", "kOe", 1.0), ("mu_B", "kG", 1.0)])
def test_brillouin_function(free_yb, unit, field_unit, factor):
    h, g, J = free_yb
    B, T = np.array([0.1, 1.0, 5.0, 14.0]), 2.0
    x = g * J * MU_B * B / (K_B * T)
    a, b = (2 * J + 1) / (2 * J), 1 / (2 * J)
    M = g * J * (a / np.tanh(a * x) - b / np.tanh(b * x))
    field = B * {"T": 1.0, "mT": 1e3, "Oe": 1e4, "G": 1e4, "kOe": 10.0, "kG": 10.0}[field_unit]
    data = ds.Magnetization(field, M * factor, T, 1e-6 * factor, unit=unit,
                            field_unit=field_unit, molar_mass=400.0, direction="x")
    fit = DataFit(h, data, free=["B20"])
    assert np.abs(fit.problem.residual(np.zeros(1))).max() < 1e-2


@pytest.fixture(scope="module")
def two_level():
    """Ce3+ in an axial field with the doublets mJ = 1/2, 3/2, 5/2 at 0, 10 and 1000 cm^-1."""
    ion = Ion("Ce3+", basis="multiplet")
    h = Hamiltonian(ion, "D3d")
    m = np.real(ion.operator("Jz").diagonal())
    gaps = []
    for name in ("B20", "B40"):
        e = np.real(h.operator(name).diagonal())
        gaps.append([e[np.isclose(m, v)][0] - e[np.isclose(m, 0.5)][0] for v in (1.5, 2.5)])
    B20, B40 = np.linalg.solve(np.transpose(gaps), [10.0, 1000.0])
    return h, {"B20": float(B20), "B40": float(B40)}


def schottky(T):
    x = 10.0 / (K_B * T)
    return sc.R * x**2 * np.exp(x) / (1 + np.exp(x)) ** 2


def test_two_level_schottky_peak(two_level):
    h, truth = two_level
    T = np.linspace(1.5, 25.0, 40)
    rng = np.random.default_rng(3)
    data = ds.HeatCapacity(T, schottky(T) + rng.normal(0, 0.02, len(T)))
    fit = DataFit(h, data, {"B40": truth["B40"]}, free=["B20"])
    exact = DataFit(h, ds.HeatCapacity(T, schottky(T), 1e-6), {"B40": truth["B40"]}, free=["B20"])
    assert np.abs(exact.problem.residual(np.array([truth["B20"]]))).max() < 1e-2
    result = fit.fit("lm", start={"B20": 1.001 * truth["B20"]})
    assert result.x[0] == pytest.approx(truth["B20"], abs=4 * result.errors["B20"])
    assert result.sigmas["heat_capacity"][0] == pytest.approx(0.02, rel=0.3)


def test_two_level_neutron_line(two_level):
    """Energy and absolute strength: |<3/2|J+|1/2>|^2 = 8, so the powder cross-section of the
    line is (gamma r0/2)^2 (2/3) g_J^2 4."""
    h, truth = two_level
    g = 1 - (G_S - 1) / 7
    gap, width = 10.0 / MEV, 0.1
    E = np.linspace(0.3, 2.5, 111)
    gauss = 2 * np.sqrt(np.log(2) / np.pi) / width * np.exp(-4 * np.log(2) * ((E - gap) / width) ** 2)
    data = ds.NeutronSpectrum(E, SIGMA_0 * (2 / 3) * g**2 * 4 * gauss, 0.5, 1e-3,
                              resolution=width, absolute=True)
    fit = DataFit(h, data, truth, free=["B20"])
    assert np.abs(fit.problem.residual(np.array([truth["B20"]]))).max() < 1e-2


# ------------------------------------------------------------------------------ other routes

@pytest.fixture(scope="module")
def erbium():
    """Er3+ in C3v, full basis, and data of every kind calculated by the rest of the package."""
    h = Hamiltonian(Ion("Er3+"), "C3v")
    fi = free_ion("Er3+")
    cf = dict(zip(CF, [200.0, -800.0, 300.0, 400.0, 100.0, 200.0]))
    params = fi | cf
    scheme = h.solve(params)
    energy = scheme.states - scheme.states[0]
    T = np.array([2.0, 20.0, 100.0, 300.0])
    chi = susceptibility(h, params, T)
    z, x = np.array([0.0, 0, 1]), np.array([1.0, 0, 0])
    B = np.array([0.5, 3.0, 9.0])
    M = lambda n: np.array([magnetization(h, params, 4.0, b * n) @ n for b in B])  # noqa: E731
    in_field = np.array([magnetization(h, params, t, 5.0 * z) @ z for t in T])
    e_b, _ = h.eigenstates(params, 3.0 * z)
    E = np.linspace(2.0, 30.0, 141)
    A = expand_intensity({n: 1e-10 * (i + 1) for i, n in enumerate(intensity_basis("C3v", 3))},
                         "C3v", 3)
    lines = Transitions(scheme, A=A, group=h.group)
    nu = np.arange(energy[16] - 40, energy[16] + 260, 2.0)          # 4I15/2 -> 4I13/2
    absorbed = absorption_spectrum(lines, nu, 20.0, fwhm=5.0)
    emitted = emission_spectrum(lines, nu, 20.0, fwhm=5.0, initial=(6000, 7500))
    sets = {
        "chi_z": ds.Susceptibility(T, chi[:, 2, 2], 1e-3 * chi[:, 2, 2], direction="z",
                                   name="chi_z"),
        "chi": ds.Susceptibility(T, np.trace(chi, axis1=1, axis2=2) / 3, 1e-4, name="chi"),
        "Mx": ds.Magnetization(B, M(x), 4.0, 1e-3, direction="x", name="Mx"),
        "Mz": ds.Magnetization(B, M(z), 4.0, 1e-3, direction="z", name="Mz"),
        "M/H": ds.Susceptibility(T, in_field * MOLAR * 1e3 / 5e4, 1e-5 / T, field=5.0,
                                 direction="z", name="M/H"),
        "Cp": ds.HeatCapacity(T, heat_capacity(energy, T, 1), 1e-3, name="Cp"),
        "Cp_B": ds.HeatCapacity(T, heat_capacity(e_b - e_b[0], T, 1), 1e-3, field=3.0,
                                direction="z", name="Cp_B"),
        "neutron": ds.NeutronSpectrum(E, Neutron(scheme).spectrum(E, 20.0, 50.0, 1.0, Q=2.0,
                                                                  form_factor="Er3+",
                                                                  elastic=False),
                                      20.0, 1e-3, Ei=50.0, Q=2.0, resolution=1.0, absolute=True),
        "absorption": ds.OpticalSpectrum(nu, absorbed, 20.0, 1e-4 * absorbed.max(), A=A, fwhm=5.0,
                                         name="absorption"),
        "emission": ds.OpticalSpectrum(nu, emitted, 20.0, 1e-4 * emitted.max(), A=A, fwhm=5.0,
                                       kind="emission", upper=(6000, 7500), name="emission"),
    }
    return h, fi, cf, sets


KINDS = ["chi_z", "chi", "Mx", "Mz", "M/H", "Cp", "Cp_B", "neutron", "absorption", "emission"]


@pytest.mark.parametrize("name", KINDS)
def test_values_and_derivatives_against_other_routes(erbium, name):
    h, fi, cf, sets = erbium
    fit = DataFit(h, sets[name], fi | cf)
    problem = fit.problem
    x = np.array([cf[n] for n in problem.ham_names])
    assert np.abs(problem.residual(x)).max() < 0.05
    jacobian = problem.jacobian(x)
    numerical = central_difference(problem.residual, x, problem.lo, problem.hi)
    assert np.abs(jacobian - numerical).max() < 2e-5 * np.abs(numerical).max()


# ------------------------------------------------------------------------------ Yb3+, all kinds

@pytest.fixture(scope="module")
def ytterbium():
    """Yb3+ in the published Yb2Ti2O7 field: exact values of every kind."""
    paper = json.loads(GAUDET.read_text(encoding="utf-8"))
    ion = Ion("Yb3+", basis="multiplet")
    h = Hamiltonian(ion, "D3d")
    truth = h.resolve(convert(paper["parameters"]["values"], "stevens", "starkfield", ion=ion,
                              unit_from="meV"))
    scheme = h.solve(truth)
    T = np.linspace(2.0, 300.0, 40)
    B = np.linspace(0.5, 9.0, 12)
    E = np.linspace(40.0, 140.0, 151)
    exact = {
        "E": E, "T": T, "B": B,
        "neutron": Neutron(scheme).spectrum(E, 5.0, 150.0, 3.0),
        "chi": np.trace(susceptibility(h, truth, T), axis1=1, axis2=2) / 3,
        "M": np.array([powder_magnetization(h, truth, 2.0, b) for b in B]),
        "Cp": heat_capacity(scheme, T) + 2e-6 * T**3,
        "levels": (scheme.states - scheme.states[0])[[2, 4, 6]],
        # |g| of the ground doublet along the three-fold axis and across it
        "g": np.array([np.diff(h.eigenstates(truth, 1e-3 * n)[0][:2])[0] / (MU_B * 1e-3)
                       for n in np.eye(3)[[2, 0]]]),
    }
    exact["B_res"] = 9.6e9 * sc.h / (sc.physical_constants["Bohr magneton"][0] * exact["g"])
    return h, truth, exact


NOISE = {"neutron": 0.8, "chi": 2e-4, "M": 0.005, "Cp": 0.02, "levels": 3.0, "g": 0.05,
         "B_res": 1e-4}


def yb_sets(exact, seed=None, given=True):
    """The data sets, with noise of the sizes NOISE; given=False leaves sigma of the curves to
    the fit."""
    rng = np.random.default_rng(seed)
    y = {k: exact[k] + (rng.normal(0, s, len(exact[k])) if seed is not None else 0)
         for k, s in NOISE.items()}
    sigma = {k: s if given or k in ("levels", "g", "B_res") else None for k, s in NOISE.items()}
    return [
        ds.NeutronSpectrum(exact["E"], y["neutron"], 5.0, sigma["neutron"], Ei=150.0,
                           resolution=3.0, absolute=True),
        ds.Susceptibility(exact["T"], y["chi"], sigma["chi"]),
        ds.Magnetization(exact["B"], y["M"], 2.0, sigma["M"]),
        ds.HeatCapacity(exact["T"], y["Cp"], sigma["Cp"], lattice=("T3",)),
        ds.GValues(y["g"], ["z", "x"], sigma["g"]),
        ds.ResonanceFields(y["B_res"], ["z", "x"], 9.6, 5.0, sigma["B_res"]),
        ds.Levels([0, *y["levels"]], sigma["levels"]),
    ]


@pytest.fixture(scope="module")
def joint(ytterbium):
    """A fit of all kinds together, started near the truth, with unknown sigmas of the curves."""
    h, truth, exact = ytterbium
    fit = DataFit(h, yb_sets(exact, seed=1, given=False))
    return fit, fit.fit("lm", start=near(fit, truth))


def test_exact_data_are_reproduced(ytterbium):
    h, truth, exact = ytterbium
    fit = DataFit(h, yb_sets(exact))
    x = np.r_[[truth[n] for n in fit.problem.ham_names]]
    r = fit.problem.residual(x)
    # g and the line fields come from the magnetisation at a small field: 1e-5 of the value
    assert np.abs(r).max() < 0.05


def test_joint_recovery_and_estimated_sigmas(ytterbium, joint):
    truth = ytterbium[1]
    fit, result = joint
    assert result.state == "local" and not result.determined
    pulls = [(result.params[n] - truth[n]) / result.errors[n] for n in CF]
    assert np.abs(pulls).max() < 4
    for name, key in (("neutron", "neutron"), ("susceptibility", "chi"),
                      ("magnetization", "M"), ("heat_capacity", "Cp")):
        sigma, estimated = result.sigmas[name]
        data = next(s for s in fit.data if s.name == name)
        realised = np.sqrt(np.mean((data.y - ytterbium[2][key]) ** 2))     # of the noise drawn
        assert estimated and sigma == pytest.approx(realised, rel=0.1)
    assert result.sigmas["g"] == (1.0, False)
    value, error = result.linear["heat_capacity"]["T3"]
    assert value == pytest.approx(2e-6, abs=4 * error)
    assert set(result.sets) == {s.name for s in fit.data}
    # 151 + 40 + 12 + 40 + 2 + 2 + 3 data, 6 parameters, one lattice term
    assert result.dof == 250 - 6 - 1
    text = result.summary()
    assert "estimated from" in text and "without neutron" in text
    json.dumps(result.to_dict())


def test_information_of_each_set(joint):
    fit, result = joint
    for name, errors in result.errors.items():
        table = result.information[name]
        assert table["all"] == pytest.approx(errors, rel=1e-3)
        assert all(v >= 0.999 * table["all"] for v in table.values())
        assert table["neutron"] > 3 * table["all"]


def test_errors_follow_the_fisher_matrix(ytterbium):
    """The information of independent sets adds: cov^-1 = sum over sets of J^T J."""
    h, truth, exact = ytterbium
    data = yb_sets(exact, seed=2)
    fit = DataFit(h, data)
    result = fit.fit("lm", start=near(fit, truth))
    fisher = {}
    for s in data:
        one = DataFit(h, s).problem
        j = one.jacobian(np.r_[result.x, [v[0] for v in s.parameters.values()]])
        fisher[s.name] = j.T @ j
    total = sum(fisher.values())
    assert np.sqrt(np.diag(np.linalg.inv(total))) == pytest.approx(
        [result.errors[n] for n in CF], rel=1e-3)
    without = np.sqrt(np.diag(np.linalg.inv(total - fisher["neutron"])))
    assert without == pytest.approx([result.information[n]["neutron"] for n in CF], rel=1e-2)


def test_uncertainty_tools_and_pickle(ytterbium, joint):
    truth = ytterbium[1]
    fit, result = joint
    interval = profile(result, "B40")
    assert interval.lower < result.x[1] < interval.upper
    assert (interval.upper - interval.lower) / 2 == pytest.approx(result.errors["B40"], rel=0.3)
    samples = bootstrap(result, 6, seed=4)
    assert samples.values.shape[1] == len(result.x)
    assert np.abs(samples.values.mean(axis=0) - result.x).max() < 4 * max(result.errors.values())
    chain = mcmc(result, steps=10, seed=1)
    assert np.isfinite(chain.samples).all()
    copy = pickle.loads(pickle.dumps(result.problem))
    assert copy.chi2(result.x) == pytest.approx(result.chi2)
    assert abs(truth["B40"] - result.x[1]) < 4 * result.errors["B40"]


def test_leave_one_out(ytterbium):
    h, truth, exact = ytterbium
    rng = np.random.default_rng(5)
    T = exact["T"][::5]
    chi = exact["chi"][::5] + rng.normal(0, 2e-4, len(T))
    neutron = yb_sets(exact, seed=5)[0]
    fit = DataFit(h, [ds.Susceptibility(T, chi, 2e-4), neutron.subset(np.arange(151) % 3 == 0),
                      ds.Levels([0, *exact["levels"]], 3.0),
                      ds.GValues(exact["g"], ["z", "x"], 0.05)])
    result = fit.fit("lm", start=near(fit, truth, 1.001))
    assert len(leave_one_out(result).errors) == result.n_data
    missed = replace(result, misfit={"neutron": 2.0})      # a model that misses data may be tried
    assert not missed.determined and len(leave_one_out(missed).errors) == result.n_data


# ------------------------------------------------------------------------------ published case

def test_published_case_equals_the_level_fit():
    """Gaudet et al.: levels 0, 76.706, 81.764, 116.23 meV and g = 1.85(10), 3.62(15). Five data,
    so B66 stays at its published value."""
    paper = json.loads(GAUDET.read_text(encoding="utf-8"))
    ion = Ion("Yb3+", basis="multiplet")
    h = Hamiltonian(ion, "D3d")
    values = h.resolve(convert(paper["parameters"]["values"], "stevens", "starkfield", ion=ion,
                               unit_from="meV"))
    g = paper["g_values"][0]
    energies = [row[0] for row in paper["levels"]["2F7/2"]]
    ground = Level(0.0, g={"z": g["g_par"], "x": g["g_perp"]},
                   g_sigma={"z": g["g_par_error"], "x": g["g_perp_error"]})
    fixed, start = {"B66": values["B66"]}, {n: values[n] for n in CF[:5]}
    wave = Level(0.0, g=ground.g, g_sigma=ground.g_sigma)
    reference = LevelFit(ion, [wave, *(e * MEV for e in energies[1:])], "D3d", free=CF[:5],
                         fixed=fixed, sigma=0.1 * MEV).fit("lm", start=start)
    for data in ([ds.Levels([ground, *energies[1:]], 0.1, unit="meV")],
                 [ds.Levels(energies, 0.1, unit="meV"),
                  ds.GValues([g["g_par"], g["g_perp"]], ["z", "x"],
                             [g["g_par_error"], g["g_perp_error"]])]):
        result = DataFit(h, data, fixed, free=CF[:5]).fit("lm", start=start)
        assert result.x == pytest.approx(reference.x, rel=1e-5)
        assert result.chi2 == pytest.approx(reference.chi2, rel=1e-5)


# ------------------------------------------------------------------------------ honesty

def test_magnetisation_alone_determines_little(ytterbium):
    h, truth, exact = ytterbium
    rng = np.random.default_rng(6)
    data = ds.Magnetization(exact["B"], exact["M"] + rng.normal(0, 0.005, 12), 2.0)
    fit = DataFit(h, data)
    result = fit.fit("lm", start=near(fit, truth))
    assert not result.determined
    assert np.isnan(list(result.errors.values())).all()
    assert all(np.isinf(result.information[n]["all"]) or n in result.optimality.active
               for n in CF)
    assert "no error bars" in result.summary() or "not determined" in result.summary()


def test_a_set_that_disagrees_is_named(ytterbium):
    h, truth, exact = ytterbium
    data = yb_sets(exact, seed=1)
    data[4] = ds.GValues(1.1 * exact["g"], ["z", "x"], 0.01)
    fit = DataFit(h, data)
    result = fit.fit("lm", start=near(fit, truth))
    assert any("'g' disagrees" in w for w in result.warnings)


def test_overlapping_lines_are_reported():
    h = Hamiltonian(Ion("Yb3+"), "C3v")
    params = free_ion("Yb3+") | dict(zip(CF, [200.0, -800, 300, 400, 100, 200]))
    nu = np.linspace(10200.0, 10700.0, 60)
    data = ds.OpticalSpectrum(nu, np.ones(60), 100.0, 0.1, fwhm=5e5)      # lines as wide as that
    fit = DataFit(h, data, params)
    result = fit.fit("lm", start={n: params[n] for n in CF})
    assert any("overlap" in w for w in result.warnings)


def test_sigma_is_not_invented(ytterbium):
    h, truth, exact = ytterbium
    data = yb_sets(exact, seed=1)
    data[1] = ds.Susceptibility(exact["T"][:2], exact["chi"][:2])
    fit = DataFit(h, data)
    with pytest.raises(ValueError, match="sigma of 'susceptibility' cannot be estimated"):
        fit.fit("lm", start=near(fit, truth))
    exact_curve = DataFit(h, [data[0], ds.Susceptibility(exact["T"], exact["chi"])])
    result = exact_curve.fit("lm", start=near(exact_curve, truth, 1.001))
    assert result.sigmas["susceptibility"][0] > 0


def test_priors_are_data(ytterbium):
    h, truth, exact = ytterbium
    rng = np.random.default_rng(8)
    data = [ds.Susceptibility(exact["T"], 1.03 * exact["chi"] + rng.normal(0, 2e-4, 40), 2e-4,
                              scale=True, priors={"scale": (1.0, 0.02)}),
            yb_sets(exact, seed=8)[0]]
    fit = DataFit(h, data)
    result = fit.fit("lm", start=near(fit, truth))
    assert result.n_data == 40 + 1 + len(data[1])
    assert result.dof == result.n_data - 6 - 1
    value, error = result.linear["susceptibility"]["scale"]
    assert value == pytest.approx(1.03, abs=4 * error) and error < 0.02


# ------------------------------------------------------------------------------ input

def test_units_of_energy_and_field(ytterbium):
    h, truth, exact = ytterbium
    x = np.array([truth[n] for n in CF])
    E, y = exact["E"], exact["neutron"]
    pairs = [
        (ds.Levels([0, *exact["levels"]], 3.0),
         ds.Levels([0, *(exact["levels"] / MEV + 0.1)], 3.0 / MEV, unit="meV")),
        (ds.NeutronSpectrum(E, y + 0.1, 5.0, 0.8, Ei=150.0, resolution=3.0, absolute=True),
         ds.NeutronSpectrum(E * MEV, y + 0.1, 5.0, 0.8, unit="cm^-1", Ei=150.0 * MEV,
                            resolution=[[0, 3 * MEV], [2000, 3 * MEV]], absolute=True)),
        (ds.ResonanceFields(exact["B_res"] + 1e-3, ["z", "x"], 9.6, 5.0, 1e-4),
         ds.ResonanceFields(1e3 * (exact["B_res"] + 1e-3), ["z", "x"], 9.6, 5.0, 0.1, unit="mT")),
    ]
    for a, b in pairs:
        first, second = (DataFit(h, s).problem.residual(x) for s in (a, b))
        if a.name == "levels":          # the same data, moved by 0.1 meV = 0.806 cm^-1
            second = second + 0.1 * MEV / 3.0
        assert second == pytest.approx(first, abs=1e-6)


def test_a_new_kind_of_data(ytterbium):
    h, truth, exact = ytterbium

    @ds.kind("gaps-for-the-test", replace=True)
    class Gaps(ds.DataSet):
        def __init__(self, y, sigma, name="gaps"):
            super().__init__(name, y, sigma)

        def physics(self, model, values):
            return (model.energies - model.energies[0])[[2, 4, 6]], None

    assert {"levels", "optical-spectrum", "neutron-spectrum", "magnetization", "susceptibility",
            "heat-capacity", "g-values", "resonance-fields", "gaps-for-the-test"} <= set(ds.kinds())
    with pytest.raises(ValueError, match="exists"):
        ds.kind("levels")(Gaps)
    fit = DataFit(h, Gaps(exact["levels"], 3.0), {n: truth[n] for n in CF[1:]}, free=["B20"])
    assert fit.fit("lm", start={"B20": 0.9 * truth["B20"]}).x[0] == pytest.approx(truth["B20"],
                                                                                rel=1e-6)


@pytest.mark.parametrize("call, message", [
    (lambda: ds.Susceptibility([1.0], [1.0], unit="SI"), "unknown unit"),
    (lambda: ds.Magnetization(1.0, [1.0], 2.0, unit="emu/g"), "molar_mass"),
    (lambda: ds.Susceptibility([1.0], [1.0], -1.0), "sigma must be positive"),
    (lambda: ds.HeatCapacity([-1.0], [1.0]), "T must be positive"),
    (lambda: ds.NeutronSpectrum([1.0, 30.0], [1.0, 1.0], 5.0, Ei=20.0), "below Ei"),
    (lambda: ds.Susceptibility([1.0], [np.nan]), "finite"),
    (lambda: ds.DataSet("a.b", [1.0]), "without a dot"),
    (lambda: ds.Susceptibility(np.ones(15), np.ones(16)), "'susceptibility': 15 temperatures but 16 values"),
    (lambda: ds.Susceptibility(np.ones(3), np.ones(3), np.ones(2)), r"2 errors \(sigma\) but 3 values"),
    (lambda: ds.HeatCapacity(np.ones(15), np.ones(16)), "15 temperatures but 16 values"),
    (lambda: ds.Magnetization(np.ones(11), np.ones(12), 2.0), "11 fields but 12 values"),
    (lambda: ds.Magnetization(1.0, np.ones(12), np.ones(3)), "3 temperatures but 12 values"),
    (lambda: ds.NeutronSpectrum(np.arange(15.0), np.ones(16), 5.0), "15 energies but 16 values"),
    (lambda: ds.OpticalSpectrum(np.arange(15.0), np.ones(16), 5.0), "15 energies but 16 values"),
    (lambda: ds.GValues([1, 2, 3], ["x", "y"]), "2 directions but 3 values"),
    (lambda: ds.ResonanceFields([1, 2], ["x"], 9.4, 5.0), "1 direction but 2 values"),
    (lambda: ds.HeatCapacity(np.ones((16, 1)), np.ones(16)), "not a table"),
    (lambda: ds.Levels([0]), "one level at 0 only defines the zero"),
    (lambda: ds.Levels([0], 1.0), "give at least one more level"),
    (lambda: ds.Levels([300], 1.0, offset="common"), "offset none"),
    (lambda: ds.Levels({"a": [0], "b": [9]}, 1.0, offset="multiplet"), "each fitted zero"),
])
def test_bad_input_is_refused(call, message):
    with pytest.raises(ValueError, match=message):
        call()


# ------------------------------------------------------------------------------ slow

@pytest.mark.slow
@pytest.mark.parametrize("resolution", [3.0, None])
def test_neutron_spectrum_from_no_start(ytterbium, resolution):
    h, truth, exact = ytterbium
    data = ds.NeutronSpectrum(exact["E"], yb_sets(exact, seed=1)[0].y, 5.0, 0.8, Ei=150.0,
                              resolution=resolution, absolute=True)
    fit = DataFit(h, data)
    best = fit.fit(seed=3)
    x = [truth[n] for n in CF] + [3.0 for _ in data.parameters]
    assert best.chi2 < best.problem.chi2(np.array(x)) + 1


@pytest.mark.slow
def test_coverage_of_a_joint_fit(ytterbium):
    """100 noise realisations of levels + neutron + susceptibility + g with estimated sigmas of the
    curves: pulls of unit spread, about 68 % inside one error."""
    h, truth, exact = ytterbium
    pulls = []
    for seed in range(100):
        sets = yb_sets(exact, seed=seed, given=False)
        fit = DataFit(h, [sets[0], sets[1], sets[4], sets[6]])
        result = fit.fit("lm", start=near(fit, truth, 1.005))
        pulls.append([(result.params[n] - truth[n]) / result.errors[n] for n in CF])
    pulls = np.array(pulls)
    assert np.abs(pulls.mean(axis=0)).max() < 0.35
    assert 0.8 < pulls.std() < 1.2
    assert 0.6 < np.mean(np.abs(pulls) < 1) < 0.76


@pytest.mark.slow
def test_workers_and_time_limit(ytterbium):
    h, truth, exact = ytterbium
    fit = DataFit(h, yb_sets(exact, seed=1)[1:])
    one = fit.fit(seed=2, n_starts=4)
    two = fit.fit(seed=2, n_starts=4, workers=2)
    assert two.chi2 == pytest.approx(one.chi2, rel=1e-6)
    short = fit.fit(seed=2, n_starts=4, max_seconds=1e-3)
    assert any("time limit" in w for w in short.warnings)
    with pytest.raises(ValueError, match="unknown options"):
        fit.fit(popsize=10)


def test_information_without_a_set_with_a_fitted_width(ytterbium):
    """The width of the spectrum belongs to the spectrum: without it, the column is what a fit of
    the other sets says (linearised here, so within a factor 1.6 of the refit)."""
    h, truth, exact = ytterbium
    sets = [ds.NeutronSpectrum(exact["E"], yb_sets(exact, seed=2)[0].y, 5.0, 0.8, Ei=150.0,
                               absolute=True), *(yb_sets(exact, seed=2)[i] for i in (1, 4, 6))]
    fit = DataFit(h, sets)
    result = fit.fit("lm", start=near(fit, truth, 1.005))
    table = result.information
    assert table["neutron.fwhm"]["neutron"] == np.inf
    rest = DataFit(h, sets[1:])
    refit = rest.fit("lm", start={n: result.params[n] for n in CF})
    for n in CF:
        assert table[n]["neutron"] == pytest.approx(refit.errors[n], rel=0.6)


@pytest.mark.parametrize("sigma", [-1.0, 0.0, np.nan, np.inf])
def test_a_sigma_of_levels_must_be_positive(sigma):
    with pytest.raises(ValueError, match="sigma must be positive"):
        ds.Levels([0, 100.0], sigma)

@pytest.mark.parametrize("basis", ["multiplet", pytest.param("full", marks=pytest.mark.slow)])
def test_no_error_in_the_table_that_the_result_withholds(basis):
    """Yb3+ in D2d, powder M(H) at 2 and 20 K and chi(T), five parameters: not determined. The
    table of the sets must not give a number either (B40 +- 31 was 7 such errors off)."""
    full = basis == "full"
    h = Hamiltonian(Ion("Yb3+") if full else Ion("Yb3+", basis="multiplet"), "D2d")
    fi = free_ion("Yb3+") | {"zeta": 2900.0} if full else {}
    truth = {"B20": 400.0, "B40": -800.0, "B44": -900.0, "B60": -23.0, "B64": -512.0}
    rng = np.random.default_rng(1)
    count = 14 if full else 6
    B = np.tile(np.linspace(0.5, 7.0, count), 2)
    T = np.repeat([2.0, 20.0], count)
    M = np.array([powder_magnetization(h, fi | truth, t, b) for t, b in zip(T, B)])
    temperatures = np.linspace(2.0, 300.0, 40)
    chi = np.trace(susceptibility(h, fi | truth, temperatures), axis1=1, axis2=2) / 3
    data = [ds.Magnetization(B, M + rng.normal(0, 0.003, len(M)), T),
            ds.Susceptibility(temperatures, chi + rng.normal(0, 3e-4, 40))]
    result = DataFit(h, data, fi).fit("lm", start=truth)
    assert not result.determined
    assert np.isnan(list(result.errors.values())).all()
    for cases in result.information.values():
        assert set(cases) == {"all", "magnetization", "susceptibility"}
        assert np.isinf(list(cases.values())).all()
    assert result.summary().count("not determined") >= 3 * len(truth)


# ------------------------------------------------------------------------------ physics review

def test_a_parameter_at_its_bound(ytterbium):
    """Bounds that leave the truth of B20 out: the result, and the sentence about the data set that
    disagrees, must still be made (the lengths of the columns were indexed twice)."""
    h, truth, exact = ytterbium
    data = [ds.Susceptibility(exact["T"], exact["chi"], 2e-4),
            ds.Levels([0, *exact["levels"]], 3.0)]
    free = ["B20", "B40"]
    bound = truth["B20"] + 0.2 * abs(truth["B20"])
    fit = DataFit(h, data, truth, free=free,
                  bounds={"B20": (bound, bound + abs(truth["B20"]))})
    result = fit.fit("lm", start={"B20": bound + 1.0, "B40": truth["B40"]})
    # the bounds keep the model away from the data: named as a misfit, and still a whole result
    assert result.optimality.active == ["B20"] and result.misfit and not result.determined
    assert np.isnan(result.errors["B20"]) and np.isfinite(result.errors["B40"])
    assert result.x[0] == pytest.approx(bound)
    # nothing left that varies: the linear terms keep their own error, scaled for the misfit
    data[0] = ds.Susceptibility(exact["T"], exact["chi"], 2e-4, chi0=True)
    fit = DataFit(h, data, truth, free=["B20"], bounds={"B20": (bound, bound + abs(truth["B20"]))})
    result = fit.fit("lm", start={"B20": bound + 1.0})
    assert "susceptibility" in result.misfit and result.linear["susceptibility"]
    factor = result.misfit["susceptibility"]
    T, sigma = exact["T"], 2e-4
    alone = sigma * math.sqrt(factor / len(T))            # the mean of len(T) points
    assert result.linear["susceptibility"]["chi0"][1] == pytest.approx(alone)


# powder averages: against a product grid about the crystal z axis, H built from the CF scheme

def brute_powder(h, params, B, T, n_theta=200, n_phi=192):
    """(M along the field in mu_B, C in J/(mol K)) of a powder at B (tesla) and temperatures T."""
    scheme = h.solve(params)
    H0 = (scheme.vectors * scheme.states) @ scheme.vectors.conj().T
    Z = np.array([op.toarray() for op in zeeman_operators(h.ion)])
    x, w = np.polynomial.legendre.leggauss(n_theta)
    x, w = (x + 1) / 2, w / 2
    T = np.atleast_1d(np.asarray(T, float))
    M, C = np.zeros(len(T)), np.zeros(len(T))
    for phi in 2 * np.pi * np.arange(n_phi) / n_phi:
        n = np.stack([np.sqrt(1 - x**2) * np.cos(phi), np.sqrt(1 - x**2) * np.sin(phi), x], axis=1)
        along = np.tensordot(n, Z, 1)
        e, v = np.linalg.eigh(H0 + MU_B * B * along)
        moment = -np.einsum("fik,fij,fjk->fk", v.conj(), along, v).real
        e = e - e[:, :1]
        for i, t in enumerate(T):
            p = np.exp(-e / (K_B * t))
            p /= p.sum(axis=1, keepdims=True)
            variance = np.sum(p * e**2, axis=1) - np.sum(p * e, axis=1) ** 2
            M[i] += w @ np.sum(p * moment, axis=1) / n_phi
            C[i] += sc.R * (w @ variance) / (K_B * t) ** 2 / n_phi
    return M, C


def powder_errors(h, params, B, T, **grid):
    """Errors of M, M/H and C of the three bulk kinds in units of their sigmas 0.002 mu_B,
    0.002 mu_B / B and 0.02 J/(mol K)."""
    M, C = brute_powder(h, params, B, T, **grid)
    model = Model(h, params, list(params))
    unit = MOLAR * 1e3 / (B * 1e4)                      # emu/mol of M/H per mu_B
    out = []
    for data, exact, sigma in (
            (ds.Magnetization(B, M, T, 0.002), M, 0.002),
            (ds.Susceptibility(T, M * unit, 0.002 * unit, field=B), M * unit, 0.002 * unit),
            (ds.HeatCapacity(T, C, 0.02, field=B), C, 0.02)):
        out.append(np.abs(data.curve(model, {}).offset - exact).max() / sigma)
        assert not any("not converged" in note for note in data.notes)
    return out


@pytest.mark.parametrize("B, T", [(7.0, 2.0), (14.0, 2.0), (1.0, 0.4), (5.0, 0.5), (14.0, 0.05)])
def test_powder_of_an_ising_doublet(B, T):
    """The old grid was off by 1 % in M and up to 99 % in C here."""
    h = Hamiltonian(Ion("Yb3+", basis="multiplet"), "D3d")
    assert max(powder_errors(h, {"B20": -1500.0}, B, [T], n_phi=1)) < 0.1


@pytest.mark.parametrize("ion, group, params", [
    ("Yb3+", "D3d", {"B20": 1500.0}),                                       # easy plane
    ("Yb3+", "D3d", {"B20": 1.0, "B40": -600.0, "B43": -717.0}),            # nearly cubic
    ("Yb3+", "C2v", {"B20": 300.0, "B22": -500.0, "B40": -600.0, "B44": 250.0, "B64": 80.0}),
    ("Tm3+", "D3d", {"B20": 300.0, "B40": -500.0, "B43": -200.0, "B60": -350.0}),  # Van Vleck
    ("Tb3+", "C2v", {"B20": -400.0, "B22": 30.0, "B40": -100.0, "B66": 20.0}),    # quasi-doublet
    ("Yb3+", "C1", {"B20": 200.0, "B21": 80.0, "B22i": -60.0, "B40": -30.0, "B43": 12.0})])
def test_powder_of_every_kind_of_anisotropy(ion, group, params):
    h = Hamiltonian(Ion(ion, basis="multiplet"), group)
    for B, T in ((7.0, [0.7, 4.0]), (2.0, [2.0, 20.0, 150.0])):
        assert max(powder_errors(h, params, B, T)) < 0.1


def test_powder_grid_is_checked_again_when_the_parameters_move():
    """The grid that suits an axial site at the start does not suit a rhombic one later."""
    h = Hamiltonian(Ion("Yb3+", basis="multiplet"), "C2v")
    later = {"B20": 300.0, "B22": -500.0, "B40": -600.0, "B44": 250.0, "B64": 80.0}
    start = {n: 1e-3 * v for n, v in later.items()} | {"B20": 300.0, "B22": 0.0}
    T = np.array([0.7, 4.0])
    M, C = brute_powder(h, later, 7.0, T)
    data = ds.HeatCapacity(T, C, 1e-3, field=7.0)
    data.curve(Model(h, start, list(later)), {})
    value = data.curve(Model(h, later, list(later)), {}).offset
    assert np.abs(value - C).max() < 1e-4


def test_powder_does_not_depend_on_where_the_pole_is(monkeypatch):
    """A fit moves the pole with the axis of the ion: chi2 may change by no more than the
    convergence error, so any pole must do."""
    h = Hamiltonian(Ion("Yb3+", basis="multiplet"), "D3d")
    B, T = 5.0, np.array([0.5, 2.0, 8.0])
    M, C = brute_powder(h, {"B20": -1500.0}, B, T, n_phi=1)
    model = Model(h, {"B20": -1500.0}, ["B20"])
    for pole in ([0.3, 0.1, 1.0], [1.0, 0.0, 0.2]):
        monkeypatch.setattr(ds, "_powder_axis", lambda chi, p=pole: np.array(p) / np.linalg.norm(p))
        for data, exact, sigma in ((ds.Magnetization(B, M, T, 0.002), M, 0.002),
                                   (ds.HeatCapacity(T, C, 0.02, field=B), C, 0.02)):
            assert np.abs(data.curve(model, {}).offset - exact).max() < 0.2 * sigma


def test_powder_fits_of_exact_data_are_not_biased():
    """M(H) of an Ising ion with a free scale went to B20 = -5000 (its bound), chi2 225 for 40
    points; C(T) in 3 T gave B40 = -813.4 +- 3.5 for a truth of -800."""
    h = Hamiltonian(Ion("Yb3+", basis="multiplet"), "D3d")
    B = np.linspace(0.5, 7.0, 40)
    M = np.array([brute_powder(h, {"B20": -1500.0}, b, 2.0, n_phi=1)[0][0] for b in B])
    fit = DataFit(h, ds.Magnetization(B, M, 2.0, 0.002, scale=True), {"B20": -1500.0},
                  free=["B20"])
    result = fit.fit("lm", start={"B20": -1500.0})
    assert result.x[0] == pytest.approx(-1500.0, rel=1e-3) and result.chi2 < 0.4

    truth = {"B20": 500.0, "B40": -800.0, "B43": 300.0, "B60": 200.0, "B63": -150.0,
             "B66": 120.0}
    T = np.linspace(0.5, 20.0, 30)
    C = brute_powder(h, truth, 3.0, T, n_phi=48)[1]
    fit = DataFit(h, ds.HeatCapacity(T, C, 0.01 * C.max(), field=3.0), truth, free=["B40"])
    result = fit.fit("lm", start={"B40": -790.0})
    assert abs(result.x[0] + 800.0) < 0.1 * result.errors["B40"]


@pytest.mark.parametrize("data", [
    ds.Magnetization(5.0, np.ones(6), np.linspace(0.6, 8.0, 6), 0.01),
    ds.Magnetization(np.linspace(1.0, 9.0, 6), np.ones(6), 1.5, 0.01),
    ds.Susceptibility(np.linspace(0.6, 30.0, 6), np.ones(6), 0.01, field=5.0),
    ds.HeatCapacity(np.linspace(0.6, 30.0, 6), np.ones(6), 0.01, field=5.0),
], ids=["M(T)", "M(B)", "M/H", "C"])
def test_derivatives_of_powder_sets(ytterbium, data):
    h, truth, exact = ytterbium
    problem = DataFit(h, data, truth).problem
    x = np.array([truth[n] for n in problem.ham_names])
    jacobian = problem.jacobian(x)
    numerical = central_difference(problem.residual, x, problem.lo, problem.hi)
    assert np.abs(jacobian - numerical).max() < 2e-5 * np.abs(numerical).max()


def test_powder_that_cannot_converge_says_so(monkeypatch):
    monkeypatch.setattr(magnetism, "_THETA", (8, 12, 16))
    monkeypatch.setattr(magnetism, "_PHI", (1, 5, 7))
    h = Hamiltonian(Ion("Yb3+", basis="multiplet"), "D3d")
    T = np.array([0.4, 1.0])
    data = ds.HeatCapacity(T, np.ones(2), 1e-4, field=14.0)
    data.curve(Model(h, {"B20": -1500.0}, ["B20"]), {})
    note, = [n for n in data.notes if "not converged" in n]
    assert "sigma" in note and "24 x" not in note


def test_fixed_powder_grid():
    """quadrature= is the grid of sphere_quadrature, as powder_magnetization(n=) is."""
    h = Hamiltonian(Ion("Yb3+", basis="multiplet"), "D3d")
    data = ds.Magnetization(7.0, [1.0], 2.0, 0.01, quadrature=8)
    value = data.curve(Model(h, {"B20": -1500.0}, ["B20"]), {}).offset[0]
    assert value == pytest.approx(powder_magnetization(h, {"B20": -1500.0}, 2.0, 7.0, n=8),
                                  rel=1e-10)
    with pytest.raises(ValueError, match="quadrature"):
        ds.Magnetization(7.0, [1.0], 2.0, quadrature=0)


# ------------------------------------------------------------------------------ EPR at high field

def exact_resonance(h, params, n, frequency, b_max, step=200):
    """The first field at which the two lowest states differ by the frequency."""
    def f(B):
        e = h.eigenstates(params, B * n)[0]
        return e[1] - e[0] - frequency * GHZ
    B = np.linspace(1e-3, b_max, step)
    values = [f(B[0])]
    for a, b in zip(B, B[1:]):
        values.append(f(b))
        if values[-1] * values[-2] < 0:
            return brentq(f, a, b, xtol=1e-9)
    return None


D3D_YB = {"B20": 500.0, "B40": -800.0, "B43": 300.0, "B60": 200.0, "B63": -150.0, "B66": 120.0}


@pytest.mark.parametrize("frequency, T, b_max, limit", [
    (9.6, 4.0, 3.0, 1e-5), (34.0, 4.0, 8.0, 1e-4), (95.0, 5.0, 20.0, 1e-4),
    (240.0, 5.0, 40.0, 1e-4)])
def test_resonance_fields_against_exact_diagonalisation(frequency, T, b_max, limit):
    """With the states up to 50 cm^-1 the 240 GHz field was wrong by 1.4 T (limit in tesla)."""
    h = Hamiltonian(Ion("Yb3+", basis="multiplet"), "D3d")
    tried = 0
    for factor in (1.0, 0.6):
        params = {k: factor * v for k, v in D3D_YB.items()}
        for direction in ([0, 0, 1], [1, 0, 0], [1, 1, 1]):
            n = np.array(direction) / np.linalg.norm(direction)
            exact = exact_resonance(h, params, n, frequency, b_max)
            if exact is None:
                continue
            data = ds.ResonanceFields([exact], [n], frequency, T)
            value = data.curve(Model(h, params, list(params)), {}).offset[0]
            assert abs(value - exact) < limit
            tried += 1
    assert tried >= 4


@pytest.mark.parametrize("frequency, b_max, limit", [(9.6, 1.0, 1e-5), (240.0, 25.0, 1e-4)])
def test_resonance_fields_in_a_full_basis(frequency, b_max, limit):
    """364 states: those within 3000 cm^-1 are diagonalised, the others act in second order."""
    h = Hamiltonian(Ion("Er3+"), "D3d")
    params = free_ion("Er3+") | D3D_YB
    n = np.array([1.0, 0.0, 1.0]) / np.sqrt(2)
    exact = exact_resonance(h, params, n, frequency, b_max, step=12)
    data = ds.ResonanceFields([exact], [n], frequency, 4.0)
    value = data.curve(Model(h, params, list(D3D_YB)), {}).offset[0]
    assert abs(value - exact) < limit


# ------------------------------------------------------------------------------ the other findings

def test_debye_waller_factor(ytterbium):
    h, truth, exact = ytterbium
    E = exact["E"]
    y = Neutron(h.solve(truth)).spectrum(E, 5.0, 150.0, 3.0, Q=4.0, form_factor="Yb3+",
                                         msd=0.02, elastic=False)
    data = ds.NeutronSpectrum(E, y, 5.0, 1e-4 * y.max(), Ei=150.0, Q=4.0, msd=0.02,
                              resolution=3.0, absolute=True)
    fit = DataFit(h, data, truth)
    assert np.abs(fit.problem.residual(np.array([truth[n] for n in CF]))).max() < 0.05


def test_the_elastic_line_moves_with_the_energy_zero(ytterbium):
    """It stands at shift + elastic_shift; a window of left-out points is about a given shift."""
    h, truth, exact = ytterbium
    E = np.linspace(-6.0, 100.0, 213)

    def spectrum(**options):
        return ds.NeutronSpectrum(E, np.ones(213), 5.0, 1.0, resolution=3.0, absolute=True,
                                  **options)

    for options, place in (({}, 0.0), ({"shift": 2.0}, 2.0),
                           ({"shift": 2.0, "elastic_shift": -0.5}, 1.5)):
        curve = spectrum(elastic="fit", **options).curve(Model(h, truth, CF), {})
        column = curve.columns[:, curve.terms.index("elastic")]
        assert E[np.argmax(column)] == pytest.approx(place)
    left = spectrum(shift=2.0, elastic_window=3.0).x
    assert not ((left > -1.0) & (left < 5.0)).any() and left.min() == -6.0 and 5.5 in left
    assert not (np.abs(spectrum(shift=None, elastic_window=3.0).x) <= 3.0).any()
    with pytest.raises(ValueError, match="elastic_shift"):
        spectrum(elastic_shift=1.0)
    per_thz = sc.h * 1e12 / sc.e * 1e3                      # meV
    curve = ds.NeutronSpectrum(E / per_thz, np.ones(213), 5.0, 1.0, unit="THz", elastic="fit",
                               resolution=3.0 / per_thz, elastic_shift=4.0 / per_thz
                               ).curve(Model(h, truth, CF), {})
    assert E[np.argmax(curve.columns[:, curve.terms.index("elastic")])] == pytest.approx(4.0)


def test_an_elastic_peak_off_zero(ytterbium):
    """A cut with its elastic peak 0.4 meV above the zero of the other lines: with elastic_shift
    free it is found, without it the spectrum is named as a misfit."""
    h, truth, exact = ytterbium
    E = np.linspace(-10.0, 140.0, 301)
    own = {"Ei": 150.0, "resolution": 3.0, "absolute": True, "elastic": "fit"}
    model = Model(h, truth, CF)
    curve = ds.NeutronSpectrum(E, np.ones(301), 5.0, 1.0, elastic_shift=0.4, **own).curve(model, {})
    y = curve.offset + curve.columns[:, 0] * 500.0
    y = y + np.random.default_rng(1).normal(0, 0.8, 301)
    levels = ds.Levels([0, *exact["levels"]], 3.0)
    results = []
    for value in (None, 0.0):
        fit = DataFit(h, [ds.NeutronSpectrum(E, y, 5.0, 0.8, elastic_shift=value, **own), levels],
                      truth)
        results.append(fit.fit("lm", start=near(fit, truth, 1.001)))
    right, wrong = results
    assert right.misfit == {} and "neutron" in wrong.misfit
    assert "elastic_shift" in wrong.state_text and "elastic_shift" not in right.state_text
    # however strong the peak: it says nothing about the crystal field
    strong = y + curve.columns[:, 0] * 5e4
    fit = DataFit(h, [ds.NeutronSpectrum(E, strong, 5.0, 0.8, **own), levels], truth)
    result = fit.fit("lm", start=near(fit, truth, 1.001))
    assert result.state != "failed" and "neutron" in result.misfit, result.state_text
    assert "neutron" not in result.explained or result.explained["neutron"] > 0.9
    found, error = right.values["neutron.elastic_shift"], right.errors["neutron.elastic_shift"]
    assert found == pytest.approx(0.4, abs=4 * error) and error < 0.05
    p, x = right.problem, right.x + 1e-3
    numerical = central_difference(lambda z: [p.chi2(z) / 2], x, p.lo, p.hi)[0]
    gradient = p.jacobian(x, p.match(x)).T @ p.residual(x)          # exact, unlike the Jacobian
    assert gradient == pytest.approx(numerical, rel=1e-3, abs=1e-3 * np.abs(numerical).max())


def test_a_changed_file_is_a_warning(ytterbium):
    h, truth, exact = ytterbium
    data = ds.Susceptibility(exact["T"], exact["chi"], 2e-4)
    data.notes.append("susceptibility: the file a.dat has changed since the project was written")
    fit = DataFit(h, data, truth, free=["B20"])
    result = fit.fit("lm", start=near(fit, truth, 1.0))
    assert any("has changed" in text for text in result.warnings)
    assert not any("has changed" in text for text in result.notes)


@pytest.mark.parametrize("unit", ["nm", "cm^-1"])
def test_emission_per_unit_of_the_axis(erbium, unit):
    h, fi, cf, sets = erbium
    data = sets["emission"]
    lines = Transitions(h.solve(fi | cf), A=data.A, group=h.group)
    nu = data.x
    axis = 1e7 / nu if unit == "nm" else nu
    y = emission_spectrum(lines, axis, 20.0, fwhm=5.0, initial=(6000, 7500), unit=unit,
                          per="axis")
    keywords = dict(kind="emission", upper=(6000, 7500), A=data.A, fwhm=5.0, unit=unit)
    good = ds.OpticalSpectrum(axis, y, 20.0, 1e-4 * y.max(), per="axis", **keywords)
    problem = DataFit(h, good, fi | cf).problem
    x = np.array([cf[n] for n in problem.ham_names])
    assert np.abs(problem.residual(x)).max() < 0.05
    if unit == "nm":                                  # the nu^2 between the lines is up to 4 %
        bad = ds.OpticalSpectrum(axis, y, 20.0, 1e-4 * y.max(), **keywords)
        assert np.abs(DataFit(h, bad, fi | cf).problem.residual(x)).max() > 1.0
        assert any("per='axis'" in note for note in bad.notes)
    with pytest.raises(ValueError, match="per"):
        ds.OpticalSpectrum(axis, y, 20.0, per="axis")


@pytest.mark.parametrize("keywords", [
    dict(kind="emission", upper=(1e7, 2e7)), dict(initial=(1e7, 2e7))])
@pytest.mark.parametrize("A", [False, True])
def test_a_window_without_states(erbium, keywords, A):
    h, fi, cf, sets = erbium
    nu = np.linspace(6400.0, 6700.0, 40)
    data = ds.OpticalSpectrum(nu, np.ones(40), 20.0, 0.1, fwhm=5.0,
                              A=sets["emission"].A if A else None, **keywords)
    curve = data.curve(Model(h, fi | cf, CF), {})
    assert not curve.lines and not np.any(curve.columns)
    curve.derivative(np.zeros(curve.columns.shape[1]))
    assert any("no state in the window" in note for note in data.notes)


@pytest.mark.parametrize("kind", ["emission", "absorption"])
def test_circular_polarisation_as_in_the_optical_module(kind):
    """On a chiral site the two circular polarisations differ also without a field; the reference is
    the exact line list of starkfield.optical."""
    h, fi = Hamiltonian(Ion("Er3+", basis="term"), "C4"), free_ion("Er3+")
    cf = {"B20": 200.0, "B40": -500.0, "B44": 300.0, "B60": 100.0, "B64": 250.0, "B64i": 200.0}
    A = {"A210": 1e-10, "A230": 2e-10, "A430": -1e-10, "A450": 2e-10, "A454": 3e-10, "A454i": 1e-10}
    model, nu = Model(h, fi | cf, ["B20"]), np.linspace(5000.0, 7500.0, 500)
    low, high = (-1.0, 3000.0), (5000.0, 8000.0)
    window = {"upper": high} if kind == "emission" else {"initial": low}
    curves, wanted = [], []
    for pol in "+-":
        data = ds.OpticalSpectrum(nu, np.ones(500), 60.0, kind=kind, fwhm=15.0, A=A, pol=pol,
                                  **window)
        curve = data.curve(model, {}).columns[:, 0]
        lines = Transitions(model.scheme, A=A, group=h.group).lines(
            kind, pol=pol, initial=high if kind == "emission" else low)
        spectrum = emission_spectrum if kind == "emission" else absorption_spectrum
        exact = spectrum(lines, nu, 60.0, fwhm=15.0)
        curves.append(curve / curve.max())
        wanted.append(exact / exact.max())
    np.testing.assert_allclose(curves, wanted, atol=1e-4)
    assert np.abs(wanted[0] - wanted[1]).max() > 0.02


@pytest.mark.parametrize("Q", [[2.0], [1.0, 2.0, 3.0]])
def test_q_is_a_number_or_a_range(Q):
    E = np.linspace(5.0, 60.0, 30)
    with pytest.raises(ValueError, match="range"):
        ds.NeutronSpectrum(E, np.ones(30), T=5.0, Q=Q)


def test_g_values_of_a_site_with_quartets_only():
    h = Hamiltonian(Ion("Cr3+", basis="multiplet"), "Oh")
    with pytest.raises(ValueError, match="four-fold"):
        ds.GValues([2.0], ["z"]).physics(Model(h, {"B40": 100.0}, ["B40"]), {})


def test_the_cut_of_the_low_states_avoids_close_levels():
    """Two levels 0.002 cm^-1 apart around 3000 cm^-1: with the cut between them their second-order
    term put a state at 3000 cm^-1 below the ground state."""
    h = Hamiltonian(Ion("Tm3+", basis="multiplet"), "C2v")
    cf = {"B20": 300.0, "B22": 80.0, "B40": -200.0, "B44": 500.0, "B60": 150.0, "B62": 90.0}
    e = h.solve(cf).states
    gaps = np.diff(e)
    j = int(np.argmin(np.where(gaps > 1e-6, gaps, np.inf)))       # the closest pair of levels
    model = Model(h, cf, ["B20"])
    cut = (e[j] + e[j + 1]) / 2 - e[0]
    low = model.low(cut)
    assert len(low.index) != j + 1
    above, last = np.append(e - e[0], np.inf), len(low.index) - 1
    assert above[last] >= cut - gaps[j] and above[last + 1] - above[last] >= 50.0


@pytest.mark.parametrize("levels, last", [
    ([0, 100, 140, 200, 260], 2),            # 40 is too narrow, 60 is the first of at least 50
    ([0, 100, 130, 170, 190, 220, 590, 700], 5),    # after 220
    ([0, *range(90, 700, 30)], 1),           # none of 50 within 500: the first of the widest
    ([0, 90, 120, 165, *range(190, 700, 25)], 2),           # none of 50: the widest is 45
    ([0, 100], 1),                           # nothing above the cut
    ([0, 100, 700], 1)])
def test_the_gap_that_the_cut_goes_to(monkeypatch, levels, last):
    """Cut at 100 cm^-1: the last state that is diagonalised."""
    model = SimpleNamespace(energies=np.array(levels, float) + 7.0, _low={})
    monkeypatch.setattr(_model, "Low", lambda model, index: index)
    assert Model.low(model, 100.0).tolist() == list(range(last + 1))


def test_no_information_criterion_with_an_estimated_sigma(ytterbium):
    h, truth, exact = ytterbium
    y = exact["chi"] * (1 + 0.01 * np.random.default_rng(2).standard_normal(len(exact["chi"])))
    for sigma, known in ((None, False), (0.01 * y, True)):
        fit = DataFit(h, [ds.Levels([0, *exact["levels"]], 1.0),
                          ds.Susceptibility(exact["T"], y, sigma)], truth)
        result = fit.fit("lm", start=near(fit, truth, 1.001))
        assert np.isfinite([result.aic, result.bic]).tolist() == [known, known]
        assert (result.to_dict()["aic"] is not None) == known


def test_g_values_where_the_level_is_not_a_doublet():
    """Tm3+ in D3d: at 1.6 times the field, level 1 is a singlet; the fit raised there."""
    h = Hamiltonian(Ion("Tm3+", basis="multiplet"), "D3d")
    truth = {"B20": 300.0, "B40": -500.0, "B43": -200.0, "B60": -350.0, "B63": 100.0,
             "B66": 200.0}
    scheme = h.solve(truth)
    level = int(np.flatnonzero(scheme.degeneracy == 2)[0])
    far = {n: 1.6 * v for n, v in truth.items()}
    other = next(i for i in range(len(h.solve(far))) if h.solve(far).degeneracy[i] == 1)
    data = ds.GValues([2.0], ["z"], 0.1, level=other)
    curve = data.curve(Model(h, far, list(truth)), {})
    assert np.isfinite(curve.offset).all() and curve.offset[0] >= 0
    note, = [n for n in data.notes if "level" in n]
    assert "nearest in energy" in note
    data.level = level
    data.curve(Model(h, truth, list(truth)), {})
    assert not any("level" in n for n in data.notes)
    fit = DataFit(h, [ds.GValues([2.0], ["z"], 0.1, level=level),
                      ds.Levels([0, *np.unique(scheme.states.round(6))[1:]], 2.0)], truth)
    fit.fit("lm", start=far)


def test_g_values_of_a_level_that_does_not_exist():
    h = Hamiltonian(Ion("Tm3+", basis="multiplet"), "D3d")
    with pytest.raises(ValueError, match="no level"):
        ds.GValues([2.0], ["z"], level=40).curve(Model(h, {"B20": 300.0}, []), {})


@pytest.mark.parametrize("method", ["lm", "multistart"])
def test_g_values_of_a_site_without_doublets_are_refused(method):
    """Tm3+ in C2v has singlets only: no |g| of one level exists at any parameters. The fit
    returned chi2 25604 with |g| = 0."""
    h = Hamiltonian(Ion("Tm3+", basis="multiplet"), "C2v")
    params = {"B20": 300.0, "B22": 100.0, "B40": -500.0, "B60": -200.0}
    levels = ds.Levels([0, *h.solve(params).energies[1:5]], 1.0)
    fit = DataFit(h, [levels, ds.GValues([8.0, 0.1], ["z", "x"], 0.05)], params,
                  free=["B20", "B22"])
    with pytest.raises(ValueError, match=r"even number of electrons and the site \(group C2v\)"):
        fit.fit(method, **({"start": params} if method == "lm" else {"n_starts": 2, "n_screen": 4}))


def test_g_values_without_a_group_ask_for_one():
    h = Hamiltonian(Ion("Tm3+", basis="multiplet"))
    data = ds.GValues([2.0], ["z"], 0.1)
    with pytest.raises(ValueError, match="give the Hamiltonian its point group"):
        data.curve(Model(h, {"B20": 300.0}, ["B20"]), {})


def test_a_start_at_an_exact_degeneracy(two_level):
    """At zero crystal field all derivatives were exactly 0 and a fit stayed there."""
    h, truth = two_level
    h = Hamiltonian(h.ion, "D3d")
    T = np.linspace(2.0, 100.0, 20)
    chi = susceptibility(h, {"B20": 300.0}, T)[:, 2, 2]
    for data in (ds.Susceptibility(T, chi, 1e-4 * chi, direction="z"),
                 ds.Magnetization(5.0, chi, T, 0.01, direction="z"),
                 ds.HeatCapacity(T, chi, 0.01, field=5.0, direction="z")):
        problem = DataFit(h, data, free=["B20"]).problem
        x = np.zeros(1)
        jacobian = problem.jacobian(x)
        numerical = central_difference(problem.residual, x, problem.lo, problem.hi)
        assert np.abs(numerical).max() > 0
        assert np.abs(jacobian - numerical).max() < 1e-4 * np.abs(numerical).max()
        assert any("exact degeneracy" in note for note in data.notes)
    fit = DataFit(h, ds.Susceptibility(T, chi, 1e-4 * chi, direction="z"), free=["B20"])
    assert fit.fit("lm", start={"B20": 0.0}).x[0] == pytest.approx(300.0, rel=1e-5)


def test_a_cubic_start_in_a_lower_group():
    """A quartet that D3d parameters split: the derivatives are those of one side."""
    h = Hamiltonian(Ion("Yb3+", basis="multiplet"), "D3d")
    params = {"B40": -600.0, "B43": -600.0 * np.sqrt(10 / 7)}
    names = ["B20", "B40", "B43"]
    if not (np.bincount(Model(h, params, []).group) == 4).any():
        params["B43"] *= -1
    model = Model(h, params, names)
    assert model.moved and not Model(h, params, []).moved
    assert np.bincount(model.group).max() == 2
    assert not Model(h, {"B20": 300.0, "B40": -600.0, "B43": 100.0}, names).moved


def test_every_kind_says_what_it_leaves_out():
    def said(data):
        note, = [n for n in data.notes if ": not in the model: " in n]
        return note

    T, y = [2.0], [1.0]
    pairs = [
        (ds.Levels([0, 10.0], 1.0), "phonons hyperfine exchange"),
        (ds.Magnetization(1.0, y, 2.0), "exchange demagnetisation diamagnetic"),
        (ds.Susceptibility(T, y), "exchange demagnetisation diamagnetic"),
        (ds.HeatCapacity(T, y), "exchange hyperfine lattice"),
        (ds.OpticalSpectrum([1.0, 2.0], [1.0, 1.0], 4.0), "exchange hyperfine phonon"),
        (ds.NeutronSpectrum([5.0, 9.0], [1.0, 1.0], 4.0), "exchange hyperfine phonon"),
        (ds.GValues([2.0], ["z"]), "exchange hyperfine"),
        (ds.ResonanceFields([0.3], ["z"], 9.6, 4.0), "exchange hyperfine dipolar demagnetisation")]
    for data, words in pairs:
        assert all(word in said(data) for word in words.split()), said(data)
    # what a background term takes care of is not listed
    assert "diamagnetic" not in said(ds.Magnetization(1.0, y, 2.0, chi0=True))
    assert "diamagnetic" not in said(ds.Susceptibility(T, y, chi0=True))
    assert "lattice" not in said(ds.HeatCapacity(T, y, lattice=True))


# the powder grid at an axial point: the in-plane parameters enter as cos(q phi)

AXIAL = {"B20": 300.0, "B40": -200.0, "B60": 50.0}
IN_PLANE = ["B22", "B42", "B44", "B62", "B64", "B66"]


def powder_sets(h, params):
    """M(B), M/H and C of a powder, holding the values at ``params``."""
    B, T = np.linspace(0.5, 7.0, 8), np.array([2.0, 5.0, 20.0])
    model = Model(h, params, [])
    out = []
    for make in (lambda y, s: ds.Magnetization(B, y, 2.0, s),
                 lambda y, s: ds.Susceptibility(T, y, s, field=3.0),
                 lambda y, s: ds.HeatCapacity(T, y, s, field=3.0)):
        n = len(B) if not out else len(T)
        values = make(np.ones(n), 1.0).curve(model, {}).offset
        out.append(make(values, 1e-3 * np.abs(values).max()))
    return out


def slopes(data, h, params, names):
    """d(calculated values)/d(names), shape (n, len(names))."""
    return data.curve(Model(h, params, names), {}).derivative(np.zeros(0))[0]


@pytest.mark.parametrize("group, params, names", [
    ("C2v", AXIAL, IN_PLANE),
    ("C2v", AXIAL | {"B44": 400.0}, IN_PLANE),               # products: 4 + 6 = 10
    ("C2v", AXIAL | {"B66": 250.0}, IN_PLANE),
    (None, AXIAL, ["B21", "B43", "B65"]),                    # q = 5
], ids=["axial", "B44", "B66", "C1"])
def test_derivatives_with_respect_to_in_plane_parameters(group, params, names):
    """At an axial point they are 0 by symmetry; one step in phi, or five where the harmonic is a
    multiple of five, gave a slope as large as that of B20 itself."""
    h = Hamiltonian(Ion("Er3+", basis="multiplet"), group)
    every = ["B20", *names]
    for data in powder_sets(h, params):
        exact = data.__class__.__name__
        got = slopes(data, h, params, every)
        fixed = copy.copy(data)
        fixed.quadrature = 36                        # 72 steps in phi, a multiple of 12, about z
        dense = slopes(fixed, h, params, every)
        largest = np.abs(dense).max(axis=0)
        zero = largest < 1e-9 * largest[0]           # by symmetry: as exact as the grid's symmetry
        error = np.abs(got - dense).max(axis=0)
        case = exact, data._grid[2], error / largest[0]
        assert np.all(error[zero] < 1e-9 * largest[0]), case
        assert np.all(error[~zero] < 1e-3 * largest[~zero]), case


@pytest.mark.parametrize("fields", [6, pytest.param(60, marks=pytest.mark.slow)])
@pytest.mark.parametrize("B22", [0.0, 3.0])
def test_powder_fit_from_an_axial_start(B22, fields):
    """With one step in phi a fit from B22 = 0 stayed there and gave B22 = 0.004 +- 0.07 for a
    truth of 3, whose error is 2.5."""
    h = Hamiltonian(Ion("Er3+", basis="multiplet"), "C2v")
    truth = AXIAL | {"B22": B22}
    B = np.linspace(0.5, 7.0, fields)
    values = ds.Magnetization(B, B, 2.0, 1.0, quadrature=32).curve(Model(h, truth, []), {}).offset
    sigma = 1e-3 * values.max() * math.sqrt(fields / 60)
    out = {}
    for quadrature in (None, 32):
        data = ds.Magnetization(B, values, 2.0, sigma, quadrature=quadrature)
        out[quadrature] = DataFit(h, data, truth, free=["B20", "B22"]).fit(
            "lm", start={"B20": 300.0, "B22": 0.0 if quadrature is None else B22})
    fit, fixed = out[None], out[32]
    assert fit.chi2 < 0.01
    if B22:
        assert abs(fit.params["B22"]) == pytest.approx(B22, rel=0.01)
        assert fit.errors["B22"] == pytest.approx(fixed.errors["B22"], rel=0.05)
        # the grid is good to 0.05 sigma, so the parameter to about that part of its error
        assert fit.params["B20"] == pytest.approx(300.0, abs=0.05 * fit.errors["B20"])
    else:                                  # B22 enters as B22^2 here: not determined, said so
        # chi2 rises with B22^4, by 1 near B22 = 4: six fields stop the search a little earlier
        assert abs(fit.params["B22"]) < (0.01 if fields == 60 else 0.1)
        assert not np.isfinite(fit.errors["B22"])
        assert any("do not determine" in warning for warning in fit.warnings)
        assert fit.params["B20"] == pytest.approx(300.0, abs=0.05)


def test_powder_grid_taken_at_an_axial_point_holds_nearby():
    """The grid chosen at B22 = 0 was 3.5 sigma off at B22 = 0.5, inside the 2 % window."""
    h = Hamiltonian(Ion("Er3+", basis="multiplet"), "C2v")
    B = np.linspace(0.5, 7.0, 8)
    for B22 in (0.5, 1.3):
        near_by = AXIAL | {"B22": B22}
        exact = ds.Magnetization(B, B, 2.0, 1.0, quadrature=32).curve(
            Model(h, near_by, []), {}).offset
        data = ds.Magnetization(B, exact, 2.0, 1e-3 * exact.max())
        data.curve(Model(h, AXIAL, []), {})
        got = data.curve(Model(h, near_by, []), {}).offset
        assert np.abs(got - exact).max() < 0.1 * 1e-3 * exact.max()


def test_powder_grid_follows_a_tilted_easy_axis():
    """The grid turns with the easy axis: an Ising ion tilted away from z needs no more points
    than one along z."""
    h = Hamiltonian(Ion("Yb3+", basis="multiplet"))
    turned = rotate({"B20": -1500.0}, (0.7, 1.1, 0.3))
    grids, values = [], []
    for params in ({"B20": -1500.0}, turned):
        data = ds.HeatCapacity([0.4, 1.0], [1.0, 1.0], 1e-3, field=7.0)
        values.append(data.curve(Model(h, params, []), {}).offset)
        grids.append(data._grid[2])
    assert grids[0] == grids[1]
    assert values[1] == pytest.approx(values[0], rel=1e-8)


def test_moments_with_states_in_second_order_and_scattered_points():
    """M of a powder at (T, B) pairs that share some fields and temperatures, with the upper
    multiplet in second order: against the exact M, and the slopes against differences."""
    h = Hamiltonian(Ion("Yb3+"), "C2v")
    params = {"zeta": 2900.0, "B20": 300.0, "B22": -400.0, "B40": -500.0, "B44": 200.0}
    B, T = np.array([1.0, 7.0, -3.0, 7.0, 3.0]), np.array([2.0, 2.0, 20.0, 20.0, 5.0])
    data = ds.Magnetization(B, B, T, 0.01, quadrature=6)
    model = Model(h, params, [])
    low = model.low(3000.0)
    assert not low.complete
    got = data.curve(model, {}).offset
    exact = [magnetism.powder_magnetization(h, params, t, b, n=6) for t, b in zip(T, B)]
    assert got == pytest.approx(np.array(exact), rel=1e-5)
    names = ["B20", "B22", "B44"]
    slope = slopes(data, h, params, names)
    for j, name in enumerate(names):
        up, down = (data.curve(Model(h, params | {name: params[name] + d}, []), {}).offset
                    for d in (0.05, -0.05))
        assert slope[:, j] == pytest.approx((up - down) / 0.1, rel=1e-4,
                                            abs=1e-6 * np.abs(slope).max())


@pytest.mark.parametrize("options", [
    {"resolution": None}, {"resolution": None, "gamma": None, "shift": None, "elastic": "fit"},
    {"resolution": 2.0, "gamma": None, "elastic": "fit", "elastic_shift": None},
    {"resolution": [(0.0, 3.0), (80.0, 1.5)], "gamma": None, "shift": None}])
def test_neutron_slopes_against_differences(ytterbium, options):
    """Lines, widths and shifts, with a resolution that follows the energy of the line too."""
    h, truth, _ = ytterbium
    x = np.arange(-6.0, 120.0, 0.9)
    data = ds.NeutronSpectrum(x, np.ones(len(x)), 100.0, 0.1, Ei=150.0, **options)
    problem = DataFit(h, data).problem
    y = np.array([truth[n] for n in problem.ham_names]
                 + [{"gamma": 0.8, "fwhm": 2.5}.get(n.split(".")[1], 0.3) for n in problem.own])
    c = problem.solved(y, data).coefficients

    def calculated(z):
        curve = data.curve(problem.model(z), problem.own_values(z))
        return (curve.offset + curve.columns @ c) / 0.1

    numerical = central_difference(calculated, y, problem.lo, problem.hi)
    assert problem.gradient(y, data) == pytest.approx(numerical,
                                                      abs=1e-5 * np.abs(numerical).max())


def test_a_coarse_refinement_returns_chi2_on_the_checked_grid(ytterbium):
    h, truth, exact = ytterbium
    fit = DataFit(h, ds.Magnetization(exact["B"], exact["M"], 2.0, 0.005), truth,
                  free=["B20", "B40"])
    problem, data = fit.problem, fit.problem.data[0]
    x = np.array([1.2 * truth[n] for n in problem.names])
    seen = []
    grid = data._powder
    data._powder = lambda *a: seen.append(data.rough) or grid(*a)
    found = refine(problem, x, coarse=True)
    assert seen[0] and not seen[-1] and not data.rough
    data._grid = None
    problem._clear()
    assert found.chi2 == pytest.approx(problem.chi2(found.x), rel=1e-12)

    def fails(*a):
        raise ValueError("no value")
    data._powder = fails
    with pytest.raises(ValueError, match="no value"):
        refine(problem, x + 1.0, coarse=True)
    assert not data.rough


def test_an_interrupted_screen_leaves_the_powder_grids_exact(ytterbium):
    """Results of earlier fits share the data sets."""
    h, truth, exact = ytterbium
    fit = DataFit(h, ds.Magnetization(exact["B"], exact["M"], 2.0, 0.005), truth,
                  free=["B20", "B40"])
    data, seen = fit.problem.data[0], []
    grid = data._powder

    def interrupted(*a):
        seen.append(data.rough)
        if len(seen) > 5:
            raise KeyboardInterrupt
        return grid(*a)
    data._powder = interrupted
    with pytest.raises(KeyboardInterrupt):
        fitdata._screen(fit.problem, 0, 2, 16)
    assert all(seen) and not data.rough and data._grid is None
    data._powder = grid
    fitdata._screen(fit.problem, 0, 2, 2)
    assert not data.rough and data._grid is None


def test_only_a_rough_powder_grid_may_wait_for_a_change_of_twenty_percent(ytterbium, monkeypatch):
    h, truth, exact = ytterbium
    data = ds.Magnetization(exact["B"], exact["M"], 2.0, 0.005)
    limits, moved = [], ds._moved
    monkeypatch.setattr(ds, "_moved", lambda *a: limits.append(a[4]) or moved(*a))
    for data.rough in (False, True):
        for factor in (1.0, 1.001):
            data.curve(Model(h, {n: factor * v for n, v in truth.items()}, []), {})
    assert set(limits[:len(limits) // 2]) == {0.02} and limits[-1] == 0.2


def test_a_doublet_is_safe_from_the_crystal_field_only_for_an_odd_number_of_electrons():
    """B22 splits the doublets of Pr3+ in an axial field, but no Kramers doublet of Nd3+."""
    axial = {"B20": 300.0, "B22": 0.0}
    for ion, moved in (("Pr3+", True), ("Nd3+", False)):
        h = Hamiltonian(Ion(ion, basis="multiplet"), "D2")
        assert Model(h, axial, ["B22"]).moved is moved


def test_the_field_states_kept_belong_to_their_directions(ytterbium):
    """Two grids of one size, one after the other."""
    h, truth, _ = ytterbium
    B, T, w = np.array([5.0]), np.array([2.0]), np.ones(1)
    along_z, along_x = np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]])
    low = Model(h, truth, []).low(np.inf)
    low.moment(B, along_z, w, T)
    got = low.moment(B, along_x, w, T)[0]
    fresh = Model(h, truth, []).low(np.inf).moment(B, along_x, w, T)[0]
    assert got == pytest.approx(fresh, rel=1e-10)


def test_powder_grid_is_checked_again_after_a_change_of_two_percent():
    """Each of the levels and the susceptibility alone; 1 % keeps the grid."""
    E, chi = np.array([0.0, 10.0, 200.0]), np.diag([1.0, 1.0, 5.0])
    for factor, moved in ((1.01, False), (1.03, True)):
        assert ds._moved((E, chi), E * factor, chi, 0.0) is moved
        assert ds._moved((E, chi), E, chi * factor, 0.0) is moved


def test_heat_capacity_derivative_of_more_than_one_chunk_of_directions():
    h = Hamiltonian(Ion("Yb3+", basis="multiplet"), "D3d")
    params = {"B20": 300.0, "B40": -500.0, "B43": -200.0}
    data = ds.HeatCapacity([1.0, 4.0], [1.0, 1.0], 0.01, field=5.0, quadrature=20)
    assert 20**2 > ds._CHUNK
    got = slopes(data, h, params, ["B20"])[:, 0]
    up, down = (data.curve(Model(h, params | {"B20": 300.0 + d}, []), {}).offset
                for d in (0.01, -0.01))
    assert got == pytest.approx((up - down) / 0.02, rel=1e-5)


def test_g_values_take_the_nearest_doublet():
    h = Hamiltonian(Ion("Tm3+", basis="multiplet"), "D3d")
    params = {"B20": 300.0, "B40": -500.0, "B43": -200.0, "B60": -350.0, "B63": 100.0,
              "B66": 200.0}
    scheme = h.solve(params)
    doublets = np.flatnonzero(scheme.degeneracy == 2)
    nearest = {int(i): int(doublets[np.argmin(np.abs(scheme.energies[doublets]
                                                     - scheme.energies[i]))])
               for i in np.flatnonzero(scheme.degeneracy == 1)}
    singlet, doublet = next((i, j) for i, j in nearest.items() if j != doublets[0])
    model = Model(h, params, [])
    one = [ds.GValues([2.0], ["z"], 0.1, level=n).curve(model, {}).offset[0]
           for n in (singlet, doublet, int(doublets[0]))]
    assert one[0] == one[1] != pytest.approx(one[2], abs=0.01)


def test_the_curve_of_a_set_on_any_grid(ytterbium):
    """The fitted curve on the data points is curves(), and between them it is the calculation:
    checked against the other routes for M(B) at two temperatures, chi T, and a neutron spectrum
    with a fitted width, scale and sloping background."""
    h, truth, exact = ytterbium
    B, T = exact["B"], exact["T"]
    E = exact["E"]
    signal = 2.5 * exact["neutron"] + 4.0 + 0.03 * (E - 90.0)
    M = [np.array([powder_magnetization(h, truth, t, b) for b in B]) for t in (2.0, 20.0)]
    data = [ds.Magnetization(np.r_[B, B], np.r_[M[0], M[1]], np.repeat([2.0, 20.0], len(B)), 0.005),
            ds.Susceptibility(T, exact["chi"] * T, 2e-4, quantity="chiT"),
            ds.NeutronSpectrum(E, signal, 5.0, 0.8, Ei=150.0, background="linear")]
    fit = DataFit(h, data, truth)
    result = fit.fit("lm", start=near(fit, truth, 1.001))
    for name, c in result.curves().items():
        rows = data[[s.name for s in data].index(name)].series == 0
        assert result.curve(name, c["axis"][rows]) == pytest.approx(c["calculated"][rows], rel=1e-6)
    fine = np.array([0.3, 4.4, 11.0])
    for number, temperature in enumerate((2.0, 20.0)):
        other = [powder_magnetization(h, truth, temperature, b) for b in fine]
        assert result.curve("magnetization", fine, series=number) == pytest.approx(other, rel=2e-3)
    fine = np.array([3.0, 33.0, 400.0])
    other = np.trace(susceptibility(h, truth, fine), axis1=1, axis2=2) / 3 * fine
    assert result.curve("susceptibility", fine) == pytest.approx(other, rel=1e-3)
    fine = np.linspace(30.0, 145.0, 47)
    other = 2.5 * Neutron(h.solve(truth)).spectrum(fine, 5.0, 150.0, 3.0) + 4.0 + 0.03 * (fine - 90)
    assert result.curve("neutron", fine) == pytest.approx(other, abs=0.02 * other.max())
    for call, message in (((("nothing", fine), {}), "no data set"),
                          ((("neutron", [200.0]), {}), "below Ei"),
                          ((("magnetization", fine), {"series": 2}), "no curve number")):
        with pytest.raises(ValueError, match=message):
            result.curve(*call[0], **call[1])


def test_the_curve_of_a_magnetisation_against_temperature(ytterbium):
    """One field: along T. Two fields and two temperatures: along B, per temperature."""
    h, truth, _ = ytterbium
    T = np.array([2.0, 5.0, 20.0, 80.0])
    M = [powder_magnetization(h, truth, t, 3.0) for t in T]
    result = DataFit(h, ds.Magnetization(3.0, M, T, 0.005), truth, free=["B20"]).fit(
        "lm", start={"B20": truth["B20"]})
    fine = np.array([3.0, 40.0])
    other = [powder_magnetization(h, truth, t, 3.0) for t in fine]
    assert result.curve("magnetization", fine) == pytest.approx(other, rel=2e-3)


# ------------------------------------------------------------------------------ what a result claims

@pytest.fixture(scope="module")
def axial_yb(free_yb):
    """One level in an axial field: its energy is 6, 18 or 36 |B20| (B20 > 0) or 18, 30 or
    36 |B20| (B20 < 0), so six values of B20 fit it exactly (five distinct ones)."""
    h = free_yb[0]
    return DataFit(h, ds.Levels([0.0, 90.0], 1.0), free=["B20"]).fit(seed=1)


@pytest.mark.parametrize("method, options, why", [
    ("de", {"popsize": 8, "maxiter": 40}, "keeps one minimum"),
    ("annealing", {"maxiter": 60}, "keeps one minimum"),
    ("basinhopping", {"n_starts": 1}, "does not follow the levels"),
    ("multistart", {"max_seconds": 1e-6}, "time limit"),
    ("lm", {"start": {"B20": 157.0}}, "one start only")])
def test_a_search_that_did_not_look_for_others_determines_nothing(free_yb, method, options, why):
    """Six values of B20 fit this level exactly; a search that keeps one of them says so. The
    second set only makes the data more than the unknowns."""
    levels = ds.Levels([0.0, 90.0], 1.0)
    flat = ds.Susceptibility([200.0, 250.0, 300.0], [0.0124, 0.00995, 0.0083], 0.1)
    result = DataFit(free_yb[0], [levels, flat], free=["B20"]).fit(method, seed=1, **options)
    assert not result.determined
    assert result.state == "local", result.state_text
    assert result.state_text.startswith("Fixed by the data near") and why in result.state_text


def test_one_start_is_no_search_for_others(free_yb, monkeypatch):
    """The levels of the one solution lead to others; if they do not, the fit is "local"."""
    fit = DataFit(free_yb[0], [ds.Levels([0.0, 90.0], 1.0), ds.Susceptibility(
        [200.0, 250.0, 300.0], [0.0124, 0.00995, 0.0083], 0.1)], free=["B20"])
    assert fit.fit(seed=1, n_starts=1, n_screen=1).state == "several"
    monkeypatch.setattr(_rivals, "candidates", lambda *args: [])
    result = fit.fit(seed=1, n_starts=1, n_screen=1)
    assert result.state == "local" and "one start only" in result.state_text


def test_the_words_of_a_result_name_no_code(axial_yb, ytterbium):
    """state_text is shown to people who do not see Python."""
    h, truth, exact = ytterbium
    y = exact["chi"] * (1 + 0.02 * np.sin(exact["T"] / 25.0))
    fit = DataFit(h, [ds.Levels([0, *exact["levels"]], 3.0),
                      ds.Susceptibility(exact["T"], y, 2e-4)], truth)
    near_ = fit.fit("lm", start=near(fit, truth, 1.001))
    some = fit.fit(seed=1, n_starts=3, n_screen=64)
    for result in (axial_yb, near_, some, some.solution(1)):
        for state in ("failed", "several", "local", "single"):
            words = _claims.state_text(replace(result, state=state), "one" if state == "local"
                                       else "none", "all determined to first order by the data.")
            assert not re.search(r"\w\(|\w=|result\.|n_starts|`", words), words
            if result.misfit and state != "failed":
                assert re.search(r"itself\. [A-Z]", words)
    assert near_.misfit
    for method in ("none", "one"):              # a parameter at a bound, and a misfit
        words = _claims.state_text(near_, method, "B20: at a bound, no error bar. The others are "
                                   "determined to first order by the data for these fixed values.")
        assert "determined" not in words and "the data fix the others for these" in words
    none = replace(near_, state="open", identifiability=replace(
        near_.identifiability, undetermined=[{"B20": 1.0}]))
    words = _claims.state_text(none, "none", "not determined, no error bars.")
    assert words.startswith("The model misses 'susceptibility' by more than its errors. Not det")
    assert "enlarged" not in words


def test_a_width_does_not_make_another_solution():
    """Two minima with one crystal field and other widths are one solution; two fields are two."""
    problem = SimpleNamespace(ham_names=["B20", "B40"], same=lambda x, y: False)
    x, errors = np.array([100.0, 5.0, 0.3]), np.array([2.0, 0.5, 0.01])
    assert _claims.alike(problem, x, x + [1.0, -0.2, 4.0], errors)
    assert not _claims.alike(problem, x, x + [3.0, 0.0, 0.0], errors)
    problem.ham_names = []                      # only widths are free: they are the solution
    assert not _claims.alike(problem, x, x + [0.0, 0.0, 4.0], errors)


def test_a_perfect_fit_has_no_chi2_of_rounding():
    assert _claims.chi2_text(2.01948e-28) == "0" and _claims.chi2_text(1.5e-3) == "0.0015"


def test_two_solutions_are_not_a_determination(axial_yb):
    result = axial_yb
    assert result.state == "several" and not result.determined
    found = sorted(round(s["params"]["B20"], 3) for s in result.solutions)
    # 90 cm^-1 = B20 / 157.5 times 6, 18 or 36 (B20 > 0), or -B20 / 157.5 times 18, 30 or 36
    assert found == [-315.0, -189.0, -157.5, 157.5, 315.0, 945.0]
    assert all(s["chi2"] < 1e-8 and np.isclose(s["levels"], 90.0, atol=1e-3).any()
               for s in result.solutions)
    assert np.isfinite(result.errors["B20"]) and np.isfinite(result.information["B20"]["all"])
    text = result.summary()
    assert text.startswith(f"Parameters: not determined: {len(result.solutions)} different")
    assert "solution 1: chi2" in text
    assert "Solution 1" in result.to_latex() and "hold only around" in result.to_latex()
    stored = result.to_dict()
    assert stored["state"] == "several" and len(stored["solutions"]) == len(result.solutions)
    other = result.solution(1)
    assert other.params["B20"] == pytest.approx(result.solutions[1]["params"]["B20"])
    assert other.solutions[0]["params"] == pytest.approx(result.solutions[1]["params"])
    assert np.isfinite(other.errors["B20"]) and other.state == "several"
    with pytest.raises(ValueError, match="different solutions"):
        bootstrap(result, 3)


def test_a_point_that_is_no_minimum_claims_nothing(joint):
    result = joint[1]
    assert result.state == "local"
    assert "looked from one start only" in result.state_text
    assert any("powder average" in note for note in result.notes)
    assert not any("no direction" in text for text in result.warnings)
    moved = replace(result, optimality=replace(result.optimality, gradient=1.0, decrease=1.0))
    assert _claims.state_of(moved) == "failed"


def test_a_local_fit_stays_with_its_start(ytterbium):
    """chi, M and C with unknown sigmas beside the levels: with first sigmas of 5 % of the spread
    the fit left the truth for another valley, 8 errors away, and called it determined."""
    h, truth, exact = ytterbium
    rng = np.random.default_rng([981, 3, 0, 0])
    y = {k: exact[k] + rng.normal(0, NOISE[k], len(exact[k])) for k in ("chi", "M", "Cp")}
    data = [ds.Susceptibility(exact["T"], y["chi"]), ds.Magnetization(exact["B"], y["M"], 2.0),
            ds.HeatCapacity(exact["T"], y["Cp"], lattice=("T3",)),
            ds.Levels([0, *(exact["levels"] + rng.normal(0, 3, 3))], 3.0)]
    fit = DataFit(h, data, truth)
    for factor in (1.001, 1.05):
        result = fit.fit("lm", start=near(fit, truth, factor))
        assert result.state == "local" and not result.determined
        assert "looks for them" in result.state_text
        assert max(abs(result.values[n] - truth[n]) / result.errors[n] for n in CF) < 4


def test_sigmas_that_are_too_small_give_scaled_errors(ytterbium):
    """Given sigmas 5 times too small: the model misses those sets, the error bars are scaled to
    about those of the right sigmas, and the fit does not count as determined."""
    h, truth, exact = ytterbium
    y = exact["neutron"] + np.random.default_rng(3).normal(0, 0.8, len(exact["E"]))
    chi = exact["chi"] + np.random.default_rng(4).normal(0, 2e-4, len(exact["T"]))

    def fit(shrink):
        sets = [ds.NeutronSpectrum(exact["E"], y, 5.0, 0.8 / shrink, Ei=150.0, resolution=3.0),
                ds.Susceptibility(exact["T"], chi, 2e-4 / shrink),
                ds.Levels([0, *exact["levels"]], 3.0)]
        model = DataFit(h, sets, truth)
        return model.fit("lm", start=near(model, truth, 1.001))

    right, wrong = fit(1.0), fit(5.0)
    assert right.state == "local" and right.misfit == {}
    assert right.unscaled_errors == right.errors
    assert wrong.state == "local" and wrong.explained["neutron"] > 0.95
    assert set(wrong.misfit) == {"neutron", "susceptibility"}
    assert wrong.misfit["neutron"] == pytest.approx(25, rel=0.3)
    errors = np.array(list(wrong.errors.values()))
    assert errors == pytest.approx(list(right.errors.values()), rel=0.3)
    assert np.all(np.array(list(wrong.unscaled_errors.values())) < 0.6 * errors)
    said = "The model misses 'neutron' and 'susceptibility' by more than their errors"
    assert wrong.state_text.startswith(said) and wrong.warnings[0].startswith(said)
    assert "Fixed by the data near this solution" in wrong.state_text
    assert "missed" not in right.state_text
    assert not any(text.startswith("chi2/dof") for text in wrong.warnings)
    assert "unscaled" in wrong.summary() and "Errors scaled" in wrong.to_latex()
    stored = wrong.to_dict()
    assert stored["misfit"] == wrong.misfit and stored["unscaled_errors"] == wrong.unscaled_errors
    assert wrong.scaled_errors["B20"] == pytest.approx(
        wrong.unscaled_errors["B20"] * math.sqrt(wrong.chi2 / wrong.dof))
    interval = profile(wrong, "B20")                    # as wide as the error bar
    assert (interval.upper - interval.lower) / 2 == pytest.approx(wrong.errors["B20"], rel=0.2)
    with pytest.raises(ValueError, match="misses"):
        bootstrap(wrong, 3)


def test_a_model_that_does_not_describe_the_data_gets_no_errors(ytterbium):
    """One parameter where five are needed: the crystal field removes too little of what a fit
    without it leaves, so there is no error bar anywhere."""
    h, truth, exact = ytterbium
    y = exact["neutron"] + np.random.default_rng(3).normal(0, 0.8, len(exact["E"]))
    spectrum = ds.NeutronSpectrum(exact["E"], y, 5.0, 0.8, Ei=150.0, resolution=3.0)
    fit = DataFit(h, spectrum, {"B20": truth["B20"]}, free=["B20"])
    result = fit.fit("lm", start={"B20": truth["B20"]})
    assert result.explained["neutron"] < _claims.REMOVED
    assert result.state == "failed" and not result.determined
    assert np.isnan(list(result.errors.values())).all() and np.isnan(result.covariance).all()
    assert np.isnan(list(result.scaled_errors.values())).all()
    assert np.isnan(list(result.unscaled_errors.values())).all()
    assert all(np.isnan(e) for terms in result.linear.values() for _, e in terms.values())
    assert "removes only" in result.state_text and "'neutron'" in result.state_text
    assert result.summary().startswith("Parameters: no acceptable fit was found")
    assert "No acceptable fit" in result.to_latex()
    assert result.to_dict()["errors"] == {"B20": None}
    with pytest.raises(ValueError, match="acceptable fit"):
        profile(result, "B20")


def test_levels_that_one_parameter_cannot_give_are_not_described():
    """Without a sigma the residuals make one; the comparison is with one energy for all."""
    er = Hamiltonian(Ion("Er3+", basis="multiplet"), "D3d")
    levels = [0, 100, 105, 110, 115, 120, 125, 130]
    fit = DataFit(er, ds.Levels(levels), {"B20": 1.0}, free=["B20"])
    result = fit.fit()
    assert result.explained["levels"] < _claims.REMOVED and result.state == "failed"


@pytest.mark.parametrize("rounding", [-1e-15, 1e-15])
def test_one_spare_point_is_judged_whatever_its_rounding_error(monkeypatch, rounding):
    """Three levels, two parameters: the sum of the leverages comes out a few 1e-16 above or below
    two, and the misfit of such a set was not judged on one of the two sides."""
    leverage = fitdata._DataProblem.leverage
    monkeypatch.setattr(fitdata._DataProblem, "leverage",
                        lambda self, x, match: leverage(self, x, match) + rounding)
    known = {"B44": -900.0, "B60": -23.0, "B64": -512.0}
    fit = DataFit(Hamiltonian(Ion("Yb3+", basis="multiplet"), "D2d"),
                  [ds.Levels([0.0, 10.0, 20.0, 5000.0], 1.0)], known, free=["B20", "B40"])
    result = fit.fit("lm", start={"B20": 400.0, "B40": -800.0})
    assert result.dof == 1 and result.chi2 > 1000
    assert list(result.misfit) == ["levels"] == list(result.explained)


def test_noise_is_not_taken_for_a_model_that_fails(ytterbium):
    """Peaks twice the noise: the crystal field removes little of the sum of squares, and all of
    what the noise does not explain. The intensities then lie outside those that any field gives,
    so the best fit is at their limit, where the levels and intensities have no slope along one
    combination (chi2 rises by less than 1 while B66 goes from -1400 to 70): open, not failed."""
    h, truth, exact = ytterbium
    sigma = exact["neutron"].max() / 2
    y = exact["neutron"] + np.random.default_rng(5).normal(0, sigma, len(exact["E"]))
    spectrum = ds.NeutronSpectrum(exact["E"], y, 5.0, sigma, Ei=150.0, resolution=3.0,
                                  absolute=True)
    fit = DataFit(h, [spectrum, ds.Levels([0, *exact["levels"]], 3.0)], truth)
    result = fit.fit("lm", start=near(fit, truth, 1.001))
    problem = result.problem
    bare = problem.bare_chi2(result.x, spectrum)
    assert 1 - result.sets["neutron"][0] / bare < _claims.REMOVED
    assert result.state == "open" and result.misfit == {} and result.explained == {}


def test_close_solutions_are_judged_with_the_misfit_factors():
    residuals = {0.0: np.array([10.0, 0.0]), 1.0: np.array([10.0, 3.0])}
    problem = SimpleNamespace(residual=lambda x, match: residuals[x[0]], same=lambda x, y: False,
                              ham_names=["B20"])
    best, other = (SimpleNamespace(x=np.array([v]), match=None) for v in (0.0, 1.0))
    found = SimpleNamespace(best=best, minima=[(best, 1), (other, 1)])
    assert len(_claims.solutions(problem, found, np.zeros(1), np.ones(2), {})) == 1
    assert len(_claims.solutions(problem, found, np.zeros(1), np.array([1.0, 4.0]), {})) == 2


def vuong_case(d, count=None):
    """A problem of one curve (``count`` points, all by default; the rest are priors) and two
    solutions whose squared residuals differ by d."""
    base = np.full(len(d), 100.0)
    residuals = {0.0: np.sqrt(base), 1.0: np.sqrt(base + d)}
    count = len(d) if count is None else count
    curve = SimpleNamespace(name="a", curves=lambda: [np.arange(count)])
    problem = SimpleNamespace(residual=lambda x, match: residuals[x[0]], same=lambda x, y: False,
                              ham_names=["B20"],
                              rows_of=lambda: [(curve, count, len(d) - count)],
                              slices=lambda: {"a": slice(0, len(d))}, level_problems={})
    best, other = (SimpleNamespace(x=np.array([v]), match=None) for v in (0.0, 1.0))
    return problem, SimpleNamespace(best=best, minima=[(best, 1), (other, 1)])


def test_the_scatter_of_a_chi2_difference():
    """z = sum d / sqrt(n var d) for independent points, a factor sqrt((1-rho)/(1+rho)) less for
    correlated ones; priors are points of their own."""
    rng = np.random.default_rng(3)
    white = rng.normal(0.05, 1.0, 4000)
    problem, found = vuong_case(white)
    other = found.minima[1][0]
    z = white.sum() / math.sqrt(len(white) * white.var())
    assert _claims.vuong(problem, other, found.best, np.ones(4000)) == pytest.approx(z, rel=0.08)
    walk = white - 0.05
    for i in range(1, len(walk)):
        walk[i] += 0.8 * walk[i - 1]
    walk += 0.3
    problem, found = vuong_case(walk)
    z = walk.sum() / math.sqrt(len(walk) * walk.var() * 9)
    other = found.minima[1][0]
    assert _claims.vuong(problem, other, found.best, np.ones(4000)) == pytest.approx(z, rel=0.12)
    short = np.array([1.0, 2.0, 3.0, 6.0])
    problem, found = vuong_case(short, count=0)
    other = found.minima[1][0]
    assert _claims.vuong(problem, other, found.best, np.ones(4)) == pytest.approx(
        12 / math.sqrt(50))                 # fewer than 8 points: about zero
    factors = np.array([1.0, 1.0, 1.0, 4.0])
    assert _claims.vuong(problem, other, found.best, factors) == pytest.approx(
        7.5 / math.sqrt(16.25))              # the difference that distance() speaks of
    many = np.array([1.0, 2.0] * 4)
    problem, found = vuong_case(many, count=0)
    assert _claims.vuong(problem, found.minima[1][0], found.best, np.ones(8)) == pytest.approx(
        12 / math.sqrt(2))
    problem, found = vuong_case(np.zeros(4), count=0)
    assert _claims.vuong(problem, found.minima[1][0], found.best, np.ones(4)) == 0.0


def test_with_a_misfit_a_difference_within_its_scatter_counts():
    """12 above the best, 8.5 or 0.6 times the scatter of the difference."""
    errors = np.zeros(1)
    for d, count in (([1.0, 2.0] * 4, 1), ([12.0, 12.0, -12.0, 0.0], 2)):
        problem, found = vuong_case(np.array(d), count=0)
        factors = np.ones(len(d))
        assert len(_claims.solutions(problem, found, errors, factors, {})) == 1
        problem.misfit = lambda x, match: {"a": 9.0}
        listed = _claims.solutions(problem, found, errors, factors, {"a": 9.0})
        assert len(listed) == count
        # one that misses a set which the best one describes does not count by its scatter
        assert len(_claims.solutions(problem, found, errors, factors, {"b": 9.0})) == 1
        beyond = _claims.nearest(problem, found.best, found.minima, listed, errors, factors)
        assert beyond is (found.minima[1][0] if count == 1 else None)


def test_a_set_without_structure_does_not_fail_a_good_fit(ytterbium):
    """chi at 200 to 300 K below its noise, with a sigma 1.4 times too small, and three g values
    that are equal by symmetry and a little off: a misfit, and not "no acceptable fit"."""
    h, truth, exact = ytterbium
    data = [s for s in yb_sets(exact, seed=1) if s.name in ("neutron", "levels")]
    T = np.linspace(200.0, 300.0, 100)
    chi = np.trace(susceptibility(h, truth, T), axis1=1, axis2=2) / 3
    sigma = 2 * np.std(chi)
    y = chi + np.random.default_rng(5).normal(0, sigma, 100)
    g = h.solve(truth).g_tensor(0)
    axes = ["x", "y", [1, 1, 0]]
    values = [g.along(np.array(v, float)) + 0.08 for v in ([1, 0, 0], [0, 1, 0], [1, 1, 0])]
    for extra in (ds.Susceptibility(T, y, sigma / 1.4), ds.GValues(values, axes, 0.03)):
        fit = DataFit(h, [*data, extra], truth)
        result = fit.fit("lm", start=near(fit, truth, 1.001))
        assert result.state == "local", result.state_text
        assert extra.name not in result.explained


def test_which_sets_are_judged(ytterbium):
    """Only a set whose own structure is more than STRUCTURE = 4 times its noise, and no g."""
    h, truth, exact = ytterbium
    x = np.array([truth[n] for n in CF])
    for times, judged in ((3.0, False), (6.0, True)):
        sigma = 2e-4
        for _ in range(2):                          # chi2 without a crystal field = times x points
            chi = ds.Susceptibility(exact["T"], exact["chi"][::-1], sigma, name="chi")     # rises with T
            problem = DataFit(h, chi, truth).problem
            bare = problem.bare_chi2(x, chi) / (len(chi) - problem.leverage(x, None).sum())
            sigma *= math.sqrt(bare / times)
        assert np.sum(problem.residual(x) ** 2) > 2.5 * len(chi)
        assert ("chi" in problem.explained(x, None)) == judged
    g = ds.GValues([1.0, 5.0, 9.0, 1.0, 5.0, 9.0, 1.0, 5.0], ["x", "z", [1, 1, 1]] * 2 + ["x", "z"],
                   0.01)
    problem = DataFit(h, [g, ds.Levels([0, *exact["levels"]], 3.0)], truth).problem
    assert problem.bare_chi2(x, g) > 1e4 and "g" not in problem.explained(x, problem.match(x))


def test_the_set_that_is_wrong_is_named(ytterbium):
    """A heat capacity three times too large pulls the good sets away from their data; without it
    the others fit, so it is the one named."""
    h, truth, exact = ytterbium
    data = yb_sets(exact, seed=2)
    y = 3 * exact["Cp"] + np.random.default_rng(6).normal(0, 0.02, len(exact["T"]))
    data = [*data[:3], ds.HeatCapacity(exact["T"], y, 0.02, lattice=("T3",)), data[6]]
    fit = DataFit(h, data, truth)
    result = fit.fit("lm", start=near(fit, truth, 1.001))
    said = [w for w in result.warnings if "disagrees" in w or "do not agree" in w]
    assert len(said) == 1 and said[0].startswith("'heat_capacity' disagrees")
    # two sets: nobody can say which one is wrong
    chi = ds.Susceptibility(exact["T"], 1.2 * exact["chi"], 2e-4)
    result = DataFit(h, [data[0], chi], truth).fit("lm", start=near(fit, truth, 1.001))
    assert not any("disagrees" in w for w in result.warnings)


def test_a_solution_that_is_not_the_best_says_so(ytterbium):
    """Its distance and z are those from the best one, and the words are right for both signs."""
    h, truth, exact = ytterbium
    y = exact["chi"] * (1 + 0.02 * np.sin(exact["T"] / 25.0))
    sets = [ds.Levels([0, *exact["levels"]], 3.0), ds.Susceptibility(exact["T"], y, 2e-4)]
    result = DataFit(h, sets).fit(seed=1, n_starts=3, n_screen=64)
    assert result.misfit and len(result.solutions) > 1
    assert result.solutions[0]["distance"] == result.solutions[0]["z"] == 0.0
    assert "not the best" not in result.state_text
    other = result.solution(1)
    assert other.state_text.startswith("This is not the best solution of the fit")
    for key in ("distance", "z", "chi2"):
        assert other.solutions[0][key] == pytest.approx(result.solutions[1][key], rel=1e-6)
    assert "not the best" not in other.solution(1).state_text           # back to the best
    for distance, way in ((3.76, "fits worse by 3.76"), (-3.76, "fits better by 3.76")):
        solution = result.solutions[1] | {"distance": distance, "z": distance / 2}
        text = _claims._next_text(replace(result, next_solution=solution))
        assert way in text and "1.9 times" in text and "misses" not in text
    text = _claims._next_text(replace(result, next_solution=solution | {"misses": ["a", "b"]}))
    assert "misses 'a' and 'b', which the best one describes" in text


def test_a_poor_best_with_a_misfit_does_not_end_the_search():
    """Beside a poor best, large misfit factors let many other poor minima count as solutions. The
    search has to follow their levels all the same; here these lead to the true parameters."""
    h = Hamiltonian(Ion("Nd3+", basis="multiplet"), "D4h")
    truth = {"B20": 470.0, "B40": 430.0, "B44": 380.0, "B60": 420.0, "B64": -520.0}
    T = np.linspace(2.0, 300.0, 30)
    y = np.trace(susceptibility(h, truth, T), axis1=1, axis2=2) / 3
    size, rng = np.ptp(y), np.random.default_rng(13)
    y = y + size * (0.1 * np.sin(T / 25.0) + rng.normal(0, 0.01, len(T)))
    problem = DataFit(h, [ds.Susceptibility(T, y, 0.01 * size)], free=list(truth)).problem
    x = np.array(list(truth.values()))
    good = refine(problem, x)
    poor = [refine(problem, rng.uniform(-900, 900, 5)) for _ in range(40)]
    minima = _distinct(problem, [(s, 1) for s in poor if s.chi2 > good.chi2 + 4])
    found = Search(minima[0][0], minima, len(poor), "multistart")
    misfit = problem.misfit(found.best.x, found.best.match)
    counted = _claims.solutions(problem, found, np.zeros(5), problem.row_factors(misfit), misfit)
    assert misfit and len(counted) > 6
    out = _rivals.rivals(problem, found, lambda *args: ([x], None), 0, 1, lambda: True)
    assert out.best.chi2 <= good.chi2 + 1e-3


@pytest.mark.parametrize("sets, seeds", [(("neutron", "chi", "M", "Cp"), range(12)),
                                         (("chi",), (2, 5, 6, 8, 11, 20, 21))])
def test_correlated_noise_is_not_one_set_disagreeing(ytterbium, sets, seeds):
    """Noise of the given size, correlated along the axis, in all sets or in one: the misfit factors
    and the correlation of the set itself explain its pull."""
    h, truth, exact = ytterbium
    named = 0
    for seed in seeds:
        rng, y = np.random.default_rng([7, seed]), {}
        for k in ("neutron", "chi", "M", "Cp"):
            e = rng.normal(size=len(exact[k]) + 200)
            for i in range(1, len(e) if k in sets else 0):
                e[i] = 0.9 * e[i - 1] + math.sqrt(0.19) * e[i]
            y[k] = exact[k] + NOISE[k] * e[200:]
        data = [ds.NeutronSpectrum(exact["E"], y["neutron"], 5.0, 0.8, Ei=150.0, resolution=3.0,
                                   absolute=True),
                ds.Susceptibility(exact["T"], y["chi"], 2e-4),
                ds.Magnetization(exact["B"], y["M"], 2.0, 0.005),
                ds.HeatCapacity(exact["T"], y["Cp"], 0.02, lattice=("T3",))]
        fit = DataFit(h, data, truth)
        result = fit.fit("lm", start=near(fit, truth, 1.001))
        named += any("disagrees" in text or "do not agree" in text for text in result.warnings)
    assert named == 0


def test_errors_without_a_set_are_scaled_for_the_misfit_of_the_others(ytterbium):
    h, truth, exact = ytterbium
    y = exact["neutron"] + np.random.default_rng(3).normal(0, 0.8, len(exact["E"]))
    chi = exact["chi"] + np.random.default_rng(4).normal(0, 2e-4, len(exact["T"]))
    sets = [ds.NeutronSpectrum(exact["E"], y, 5.0, 0.16, Ei=150.0, resolution=3.0, absolute=True),
            ds.Levels([0, *exact["levels"]], 3.0), ds.Susceptibility(exact["T"], chi, 2e-4)]
    fit, rest = DataFit(h, sets, truth), DataFit(h, sets[:2], truth)
    result = fit.fit("lm", start=near(fit, truth, 1.001))
    alone = rest.fit("lm", start=near(rest, truth, 1.001))
    assert result.misfit["neutron"] > 15 and "neutron" in alone.misfit
    column = [result.information[n]["susceptibility"] for n in CF]
    assert column == pytest.approx([alone.errors[n] for n in CF], rel=0.2)


def test_the_correlation_time_of_neighbouring_residuals():
    """1 for white noise, (1 + rho)/(1 - rho) for a first-order autoregression; per curve."""
    rng = np.random.default_rng(1)
    rows = [np.arange(4000), np.arange(4000, 8000)]
    white = rng.normal(size=8000)
    assert _claims.correlation_time(rows, white) == pytest.approx(1.0, abs=0.15)
    walk = white.copy()
    for i in range(1, len(walk)):
        walk[i] += 0.8 * walk[i - 1]
    assert _claims.correlation_time(rows, walk) == pytest.approx(9.0, rel=0.2)
    assert _claims.correlation_time([np.arange(5)], white) == 1.0


def test_the_sandwich_is_the_spread_of_a_weighted_problem():
    rng = np.random.default_rng(2)
    J, factors = rng.normal(size=(12, 3)), np.r_[np.ones(5), np.full(7, 9.0)]
    plain = np.linalg.inv(J.T @ J)
    expected = plain @ (J.T * factors) @ J @ plain
    assert _claims.sandwich(J, plain, factors) == pytest.approx(expected)
    assert _claims.sandwich(J, plain, np.ones(12)) is plain
    held = plain.copy()
    held[1] = held[:, 1] = np.nan
    two = J[:, [0, 2]]
    inverse = np.linalg.inv(two.T @ two)
    out = _claims.sandwich(J, held, factors)
    assert out[np.ix_([0, 2], [0, 2])] == pytest.approx(inverse @ (two.T * factors) @ two @ inverse)
    assert np.isnan(out[1]).all()


def test_an_estimated_sigma_counts_the_parameters(ytterbium):
    """Six points and two parameters: sigma^2 = sum d^2 / 4."""
    h, truth, exact = ytterbium
    T = exact["T"][::7]
    y = exact["chi"][::7] + np.random.default_rng(2).normal(0, 2e-4, len(T))
    fit = DataFit(h, ds.Susceptibility(T, y), truth, free=["B20", "B40"])
    result = fit.fit("lm", start=near(fit, truth, 1.001))
    c = result.curves()["susceptibility"]
    d = c["calculated"] - c["observed"]
    assert result.sigmas["susceptibility"][0] == pytest.approx(math.sqrt(d @ d / 4), rel=0.02)


def test_a_model_that_misses_something_is_named_and_widens_the_errors(ytterbium):
    h, truth, exact = ytterbium
    T = exact["T"]
    wave = 4e-4 * np.sin(T / 25.0)
    y = exact["chi"] + wave + np.random.default_rng(2).normal(0, 2e-5, len(T))
    fit = DataFit(h, ds.Susceptibility(T, y), truth, free=["B20"])
    result = fit.fit("lm", start=near(fit, truth, 1.001))
    c = result.curves()["susceptibility"]
    d = c["calculated"] - c["observed"]
    tau = _claims.correlation_time([np.arange(len(T))], d)
    assert tau > 1 + 3 * math.sqrt(3 / (len(T) - 1))
    assert result.sigmas["susceptibility"][0] == pytest.approx(
        math.sqrt(tau * (d @ d) / (len(T) - 1)), rel=0.02)
    # the correlation is in sigma, and the errors do not count it again
    assert result.misfit["susceptibility"] == pytest.approx(1.0, abs=0.04)
    assert result.state == "local"
    assert result.next_solution is None and "The next solution" not in result.state_text
    assert result.errors["B20"] == pytest.approx(result.unscaled_errors["B20"], rel=0.02)
    assert any("neighbouring residuals go together" in text for text in result.warnings)
    assert any("misses 'susceptibility'" in text for text in result.warnings)
    assert any("times its scatter from point to point" in text for text in result.warnings)


def test_residuals_far_below_sigma_draw_no_warning(ytterbium):
    """Exact data with a wave of 0.005 sigma: neighbouring residuals go together and do not
    matter."""
    h, truth, exact = ytterbium
    y = exact["chi"] + 1e-6 * np.sin(exact["T"] / 25.0)
    fit = DataFit(h, ds.Susceptibility(exact["T"], y, 2e-4), truth, free=["B20"])
    result = fit.fit("lm", start=near(fit, truth, 1.001))
    assert not any("correlated" in text or "scatter" in text for text in result.warnings)


def test_an_error_beyond_the_bounds_is_no_error(ytterbium):
    h, truth, exact = ytterbium
    sets = [yb_sets(exact)[0], yb_sets(exact)[6]]
    fit = DataFit(h, sets, truth,
                  bounds={"B20": (truth["B20"] - 0.01, truth["B20"] + 0.01)})
    result = fit.fit("lm", start=near(fit, truth, 1.0))
    assert result.weak == ["B20"] and result.state == "open"
    assert np.isnan(result.errors["B20"])
    assert all(np.isinf(e) for e in result.information["B20"].values())


def test_one_datum_less_and_new_priors(ytterbium):
    """without() removes the datum or the prior; simulated() draws the value of a prior anew."""
    h, truth, exact = ytterbium
    sets = [ds.NeutronSpectrum(exact["E"], exact["neutron"], 5.0, 0.8, Ei=150.0, resolution=3.0,
                               priors={"scale": (1.0, 0.01)}),
            ds.Levels([0, *exact["levels"]], 3.0)]
    fit = DataFit(h, sets, truth)
    result = fit.fit("lm", start=near(fit, truth, 1.001))
    problem, x = result.problem, result.x
    count = len(problem.residual(x))
    prior = problem.slices()["neutron"].stop - 1
    assert len(problem.without(5).residual(x)) == count - 1
    assert len(problem.without(prior).residual(x)) == count - 1
    assert problem.without(prior).data[0].priors == {}
    noise = np.zeros(count)
    noise[prior] = 1.0
    again = problem.simulated(x, problem.match(x), noise)
    scale = result.curves()["neutron"]["terms"]["scale"]
    assert again.data[0].priors["scale"][0] == pytest.approx(scale + 0.01, rel=1e-6)


def test_solutions_differ_if_the_data_tell_them_apart():
    """B44 and -B44 in D2d are one field turned by 45 degrees: the same powder data, other
    magnetisation along x."""
    h = Hamiltonian(Ion("Yb3+", basis="multiplet"), "D2d")
    truth = {"B20": 300.0, "B40": -400.0, "B44": 600.0, "B60": 100.0, "B64": 300.0}
    other = truth | {"B44": -600.0, "B64": -300.0}
    B = np.linspace(1.0, 14.0, 8)
    same = {}
    for direction in (None, "x"):
        M = magnetization(h, truth, 2.0, [B[-1], 0.0, 0.0])[0] * B / B[-1]
        problem = DataFit(h, ds.Magnetization(B, M, 2.0, 0.005, direction=direction)).problem
        x, y = (np.array([p[n] for n in problem.ham_names]) for p in (truth, other))
        assert problem.names == list(truth)
        same[direction] = problem.same(x, y)
    assert same == {None: True, "x": False}


def test_minima_are_those_of_the_final_sigmas(ytterbium):
    """The sigma of a curve with a misfit grows while the fit goes on: every minimum that the
    result lists is weighted with the final one."""
    h, truth, exact = ytterbium
    T = exact["T"]
    chi = np.array([susceptibility(h, truth, t)[2, 2] for t in T])
    y = chi * (1 + 0.02 * np.sin(T / 25.0))
    sets = [ds.Levels([0, *exact["levels"]], 3.0), ds.Susceptibility(T, y, direction="z")]
    result = DataFit(h, sets).fit(seed=1, n_starts=3, n_screen=64)
    problem = result.problem
    assert len(result.minima) > 1
    for minimum in result.minima:
        x = np.array([minimum.params[n] for n in problem.names])
        assert problem.chi2(x) == pytest.approx(minimum.chi2, rel=1e-4, abs=1e-6)
    named = [s["chi2"] for s in result.solutions]
    assert result.misfit and len(named) < len(result.minima)
    beyond = result.next_solution
    assert beyond["distance"] > _claims.WITHIN and beyond["z"] >= _claims.Z
    assert f"The next solution, B20 = {beyond['params']['B20']:.4g}" in result.state_text


def test_g_values_with_an_orbital_reduction(ytterbium):
    h, truth, exact = ytterbium
    levels = [Level(0.0, g={"z": 2.0, "x": 3.0}, g_sigma=0.1), *exact["levels"]]
    fit = DataFit(h, ds.Levels(levels, 3.0), k=0.8)
    p = fit.problem
    x = np.array([1.01 * truth[n] for n in p.ham_names])
    match = p.match(x)
    numerical = central_difference(lambda y: p.residual(y, match), x, p.lo, p.hi)
    assert p.jacobian(x, match) == pytest.approx(numerical, abs=1e-5 * np.abs(numerical).max())


def test_the_powder_grid_of_a_result_is_checked_where_it_ends(ytterbium):
    h, truth, exact = ytterbium
    fit = DataFit(h, [ds.Susceptibility(exact["T"], exact["chi"], 2e-4),
                      ds.Magnetization(exact["B"], exact["M"], 2.0, 0.005)], truth,
                  free=["B20", "B40"])
    result = fit.fit("lm", start=near(fit, truth, 1.3))
    held = result.problem.residual(result.x)
    curve = result.problem.data[1]             # M(B); a powder susceptibility needs no grid
    assert curve.floor != (0, 0)
    curve._grid, curve.floor = None, (0, 0)
    result.problem._clear()
    assert np.abs(result.problem.residual(result.x) - held).max() <= 0.05


def test_levels_of_an_absorption_spectrum_from_recurring_differences():
    """Hot bands: every upper level is seen from the excited ground levels too, so their energies
    recur among the differences of the peaks."""
    h = Hamiltonian(Ion("Yb3+"), "D2d")
    ion = free_ion("Yb3+")
    truth = {"B20": 250.0, "B40": -500.0, "B44": 600.0, "B60": 100.0, "B64": -300.0}
    S = h.solve(ion | truth)
    E = S.states - S.states[0]
    nu = np.arange(E[8] - 80, E.max() + 80, 2.0)
    T = 150.0
    p = np.exp(-E[:8] * sc.h * sc.c * 100 / (sc.k * T))
    y = sum(p[i] * np.exp(-4 * np.log(2) * ((nu - (E[f] - E[i])) / 6) ** 2)
            for i in range(0, 8, 2) for f in range(8, 14, 2))
    fit = DataFit(h, ds.OpticalSpectrum(nu, y, T, 1e-3 * y.max(), fwhm=6.0), ion)
    sets = fitdata._peak_levels(fit.problem, fit.problem.data[0])
    near_truth = [s for s in sets
                  if len(upper := [v.energy for v in s.levels if v.multiplet == "2F5/2"]) == 3
                  and np.allclose(upper, E[8:14:2], atol=3.0)
                  and len(lower := [v.energy for v in s.levels if v.multiplet == "2F7/2"]) > 2
                  and all(np.min(np.abs(E[:8] - e)) < 3.0 for e in lower)]
    assert near_truth


def test_a_fine_spectrum_in_bins_keeps_its_weight(ytterbium):
    h, truth, exact = ytterbium
    E = np.linspace(40.0, 140.0, 20001)
    y = np.random.default_rng(1).normal(1.0, 0.8, len(E))
    fine = ds.NeutronSpectrum(E, y, 5.0, 0.8, Ei=150.0, resolution=3.0)
    bins = fitdata._reduced(fine)
    assert len(bins) <= fitdata._MOST
    assert np.sum(bins.shape**-2.0) == pytest.approx(np.sum(fine.shape**-2.0))
    assert np.sum(bins.y * bins.shape**-2.0) == pytest.approx(np.sum(fine.y * fine.shape**-2.0))
    assert np.diff(bins.axis).max() < 3.0 / 5 * MEV / MEV


# ------------------------------------------------------------------------------ what real data showed

def test_a_smooth_model_error_does_not_take_over(ytterbium):
    """A finely sampled susceptibility without sigma that the model misses by a smooth 4 %: its
    scatter from point to point is a thousand times smaller than the miss. A fit that starts from
    that scatter follows the susceptibility and loses the spectra (chi2 840 instead of 120)."""
    h, truth, exact = ytterbium
    E, T = exact["E"], np.linspace(20.0, 300.0, 300)
    rng = np.random.default_rng(1)
    spectra = [ds.NeutronSpectrum(E, Neutron(h.solve(truth)).spectrum(E, t, 150.0, 3.0)
                                  + rng.normal(0, 0.8, len(E)), t, 0.8, Ei=150.0, resolution=3.0,
                                  absolute=True, name=f"at {t:g} K") for t in (5.0, 80.0)]
    chi = np.trace(susceptibility(h, truth, T), axis1=1, axis2=2) / 3 * (1 + 0.04 * np.sin(T / 40))
    fit = DataFit(h, [*spectra, ds.Susceptibility(T, chi)], truth)
    result = fit.fit("lm", start=near(fit, truth, 1.001))
    assert result.sets["at 5 K"][0] + result.sets["at 80 K"][0] < 3 * len(E)
    c = result.curves()["susceptibility"]
    assert result.sigmas["susceptibility"][0] > np.sqrt(np.mean((c["calculated"] - chi) ** 2))


def test_misfit_in_every_set_is_not_one_set_disagreeing(ytterbium):
    """Noise four times every given sigma: the sets still agree with each other."""
    h, truth, exact = ytterbium
    rng = np.random.default_rng(5)
    E, T = exact["E"], exact["T"]
    named = []
    for _ in range(4):
        sets = [ds.NeutronSpectrum(E, exact["neutron"] + rng.normal(0, 0.8, len(E)), 5.0, 0.2,
                                   Ei=150.0, resolution=3.0, absolute=True),
                ds.Susceptibility(T, exact["chi"] + rng.normal(0, 2e-4, len(T)), 5e-5),
                ds.Magnetization(exact["B"], exact["M"] + rng.normal(0, 0.004, 12), 2.0, 0.001)]
        fit = DataFit(h, sets, truth)
        result = fit.fit("lm", start=near(fit, truth, 1.001))
        named += [text for text in result.warnings if "disagrees" in text]
    assert not named


def test_a_minimum_is_judged_by_the_errors():
    assert Optimality(0.05, 1e-3, [], decrease=4e-4).is_minimum()
    assert not Optimality(0.05, 1e-3, [], decrease=0.1).is_minimum()
    assert not Optimality(1e-6, -1.0, [], decrease=0.0).is_minimum()


def test_just_short_of_a_bound_is_at_the_bound():
    """A value 0.002 errors from its bound, pushed against it, gets no error bar."""
    box = SimpleNamespace(lo=np.array([-1000.0]), hi=np.array([1000.0]))
    J = np.array([[1.0]])
    assert _at_bound(box, np.array([999.998]), J, np.array([-0.002])).tolist() == [True]
    assert _at_bound(box, np.array([999.0]), J, np.array([-1.0])).tolist() == [False]


@pytest.mark.parametrize("resolution, lowest", [(3.0, 0.0), ([[0.0, 3.0], [200.0, 2.0]], 0.0),
                                                (None, 0.0), (0.0, 0.5)])
def test_a_lorentzian_width_can_vanish_beside_a_gaussian(resolution, lowest):
    s = ds.NeutronSpectrum(np.linspace(-10.0, 90.0, 101), np.ones(101), 5.0, gamma=None, Ei=100.0,
                           resolution=resolution)
    low = s.parameters["neutron.gamma"][1]
    assert low == 0.0 if lowest == 0.0 else low > 0


def test_powder_peak_on_a_narrow_ridge_is_seen():
    """Dy3+ at 0.12 K and 6 T: the heat capacity comes from 0.3 % of the directions, along a level
    crossing. A grid of 32 x 24 gave 1e-6 of it and no warning."""
    h = Hamiltonian(Ion("Dy3+", basis="multiplet"), "C2v")
    params = {"B20": -3.0, "B22": 9.0, "B40": 60.1, "B42": 10.6, "B44": -44.3, "B60": 7.1,
              "B62": 28.6, "B64": 16.3, "B66": 19.1}
    B, T = 6.046282187268515, 0.12476141
    low = Model(h, params, []).low(3000.0)
    directions, weights = magnetism._half_sphere(np.array([0.0, 0.0, 1.0]), 400, 600)
    true = 0.0
    for start in range(0, len(directions), 4000):
        e = np.linalg.eigvalsh(low.hamiltonian(B * directions[start:start + 4000]))
        e -= e[:, :1]
        p = np.exp(-e / (K_B * T))
        p /= p.sum(axis=1, keepdims=True)
        variance = np.sum(p * e**2, axis=1) - np.sum(p * e, axis=1) ** 2
        true += weights[start:start + 4000] @ variance * sc.R / (K_B * T) ** 2
    data = ds.HeatCapacity([T], [true], 1e-3 * true, field=B)
    got = data.curve(Model(h, params, []), {}).offset[0]
    assert abs(got - true) < 0.05e-3 * true or any("not converged" in n for n in data.notes)


def test_what_the_uncertainty_tools_say_of_a_local_fit(ytterbium):
    """Nothing is open around a "local" solution; with a misfit the tools name that."""
    h, truth, exact = ytterbium
    y = exact["chi"] * (1 + 0.02 * np.sin(exact["T"] / 25.0))
    levels = ds.Levels([0, *exact["levels"]], 3.0)
    neutron = yb_sets(exact, seed=1)[0]
    good = DataFit(h, [levels, neutron, ds.Susceptibility(exact["T"], exact["chi"], 2e-4)], truth)
    bad = DataFit(h, [levels, neutron, ds.Susceptibility(exact["T"], y, 2e-4)], truth)
    good, bad = (fit.fit("lm", start=near(fit, truth, 1.001)) for fit in (good, bad))
    assert good.state == bad.state == "local" and bad.misfit and not good.misfit
    assert not any("open combinations" in w for w in mcmc(good, steps=8).warnings)
    said = " ".join(mcmc(bad, steps=8).warnings)
    assert "open combinations" not in said and "misses its data" in said
    with pytest.raises(ValueError, match="misses susceptibility"):
        bootstrap(bad, 4)
    assert "not looked for" in good.to_latex() and "not looked for" in bad.to_latex()


# ------------------------------------------------------------ the window of the elastic line

def cut(E, W, elastic, lines=((47.0, 1.0), (70.0, 0.4)), seed=1):
    """A powder cut with Gaussian lines of FWHM W and an elastic peak of height ``elastic``."""
    peaks = sum(h * np.exp(-4 * np.log(2) * ((E - at) / W)**2)
                for at, h in [(0.0, elastic), *lines])
    return 0.05 + peaks + 0.003 * np.random.default_rng(seed).normal(size=len(E))


def left_out(E, y, sigma=0.003, **options):
    """Half width of the window about zero, and the note on it."""
    data = ds.NeutronSpectrum(E, y, 10.0, sigma, **options)
    notes = [n for n in data.notes if "left out" in n]
    kept = np.abs(data.x - options.get("shift", 0.0))
    return (kept.min() if notes else 0.0), (notes[0] if notes else "")


@pytest.mark.parametrize("start", [-10.0, -1.0, 0.0])
@pytest.mark.parametrize("sigma", [0.003, None])
@pytest.mark.parametrize("height", [0.1, 1.0, 100.0])
def test_the_elastic_window_is_read_from_the_data(start, sigma, height):
    """Twice the width of the peak at zero, on the sides that the cut has: 2 x 2 meV, where two
    starting widths are 1.6 meV; a line at three widths stays."""
    E = np.arange(start, 80.1, 0.2)
    half, note = left_out(E, cut(E, 2.0, height, ((6.0, 1.0), (47.0, 1.0))), sigma)
    assert 3.6 < half < 4.6
    assert "times the width at half height" in note and "is lost with it" in note
    assert 6.0 in np.round(ds.NeutronSpectrum(E, cut(E, 2.0, height), 10.0, sigma).x, 6)


def test_the_elastic_window_stays_where_the_data_show_no_wider_peak():
    E = np.arange(-10.0, 80.1, 0.2)
    # no elastic line; a line at one width from zero; a peak narrower than two starting widths
    for y in (cut(E, 2.0, 0.0), cut(E, 2.0, 0.0, ((2.0, 1.0), (47.0, 1.0))), cut(E, 0.5, 10.0)):
        half, note = left_out(E, y)
        assert half == pytest.approx(1.7, abs=0.15) and "the default: no wider peak" in note
    y = cut(E, 2.0, 10.0)
    half, note = left_out(E, y, resolution=0.6)
    assert half == pytest.approx(1.3, abs=0.15) and "two widths of the resolution" in note
    half, note = left_out(E, y, elastic_window=5.0)
    assert half == pytest.approx(5.1, abs=0.15) and "as set" in note


@pytest.mark.parametrize("options", [{}, {"resolution": 2.0}])
@pytest.mark.parametrize("height", [1.0, 1e3, 1e5])
def test_the_window_leaves_no_tail_of_a_strong_elastic_line(options, height):
    """At the edge a Gaussian of this height is below a fifth of the noise (one step of the axis and
    the error of the measured width allowed); a weak peak keeps the window of two widths."""
    E = np.arange(-10.0, 80.1, 0.1)
    half, note = left_out(E, cut(E, 2.0, height), **options)
    assert height * np.exp(-4 * np.log(2) * (half / 2.0)**2) < 0.2 * 0.003
    assert half == pytest.approx({1.0: 4.0, 1e3: 4.7, 1e5: 5.3}[height], abs=0.2), note


@pytest.mark.parametrize("sigma, height", [("given", 3), ("estimated", 3), ("given", 1000)])
def test_a_correct_neutron_cut_is_no_misfit(ytterbium, sigma, height):
    """An elastic line of the width of the resolution, which is fitted: with the old window of two
    starting widths its tail was named as a misfit of the crystal field."""
    h, truth, _ = ytterbium
    E = np.arange(-10.0, 140.1, 0.25)
    y = Neutron(h.solve(truth)).spectrum(E, 5.0, 150.0, 3.0, elastic=False)
    top = y[E > 20].max()
    y = y + top * (height * np.exp(-4 * np.log(2) * (E / 3.0)**2)
                   + 0.003 * np.random.default_rng(3).normal(size=len(E)))
    results = {}
    for window in (None, 2.0):
        data = ds.NeutronSpectrum(E, y, 5.0, 0.003 * top if sigma == "given" else None, Ei=150.0,
                                  elastic_window=window)
        fit = DataFit(h, data, truth)
        results[window] = fit.fit("lm", start=near(fit, truth, 1.001))
    good, short = results[None], results[2.0]
    assert good.misfit == {} and good.values["neutron.fwhm"] == pytest.approx(3.0, rel=0.03)
    assert not any("elastic window" in w for w in good.warnings)
    warning, = [w for w in short.warnings if "elastic window" in w]
    assert "neutron" in short.misfit and "2 meV on each side" in warning
    assert float(re.search(r"asks for ([\d.]+) meV", warning)[1]) == pytest.approx(6.0, rel=0.03)


def hill(x, at, width, height=1.0):
    return height * np.exp(-4 * np.log(2) * ((x - at) / width)**2)


def test_the_width_of_a_peak_in_the_data():
    x = np.arange(-20.0, 20.05, 0.1)
    peak = lambda y, noise=0.01, x=x, reach=2.0, widest=10.0: ds._peak(  # noqa: E731
        x, y, noise, 0.0, reach, widest)
    assert peak(hill(x, 0, 6.0)) == pytest.approx((6.0, 1.0), rel=0.02)
    mixed = np.random.default_rng(1).permutation(len(x))
    assert peak(hill(x, 0, 6.0)[mixed], x=x[mixed]) == peak(hill(x, 0, 6.0))
    coarse = np.arange(-20.0, 21.0)
    assert peak(hill(coarse, 0, 3.0), x=coarse)[0] == pytest.approx(3.0, rel=0.05)
    # one low point is noise, not the half height
    y = hill(x, 0, 4.0)
    y[np.isclose(x, 1.6)] = 0.46
    assert peak(y, 0.05)[0] == pytest.approx(4.0, rel=0.02)
    # a line close by: its side is not used, or counts 1.5 times the other at most
    assert peak(hill(x, 0, 2.2) + hill(x, 3.0, 2.2, 0.9))[0] == pytest.approx(2.2, rel=0.05)
    assert 2.0 < peak(hill(x, 0, 2.0) + hill(x, 2.2, 2.0, 0.7))[0] < 2.8


def test_what_is_no_peak_at_zero():
    x = np.arange(-20.0, 20.05, 0.1)
    peak = lambda y, noise=0.01, reach=2.0, widest=10.0: ds._peak(  # noqa: E731
        x, y, noise, 0.0, reach, widest)
    for seed in range(20):
        assert peak(0.01 * np.random.default_rng(seed).normal(size=len(x))) is None
    assert peak(hill(x, 3.0, 2.0), reach=4.0) is None                   # it stands elsewhere
    assert peak(hill(x, 4.0, 6.0), reach=1.0) is None                   # the flank of a line
    assert peak(hill(x, 0, 8.0), widest=5.0) is None                    # too wide
    assert peak(hill(x, 0, 2.0), np.where(np.abs(x) < 1, 0.5, 0.01)) is None    # noise at the top


def test_the_elastic_window_with_counting_noise_with_a_shift_and_in_a_short_cut():
    x = np.arange(-10.0, 80.1, 0.1)
    y = 1.0 + hill(x, 0, 2.0, 1e6)
    half, _ = left_out(x, y, np.sqrt(y))        # the tail is compared with the noise beside it
    assert half == pytest.approx(2.0 * np.sqrt(np.log2(1e7)) / 2, abs=0.2)
    half, note = left_out(x, hill(x, 3.0, 2.0), shift=3.0)      # about the elastic line, not zero
    assert half == pytest.approx(4.0, abs=0.2) and "of the shift 3" in note
    x = np.arange(-5.0, 5.05, 0.1)              # the wider window would leave nothing
    assert len(ds.NeutronSpectrum(x, hill(x, 0, 2.0, 1e5), 10.0, 0.003))


def test_when_the_fitted_width_asks_for_a_wider_window():
    x = np.arange(-10.0, 80.0, 0.02)
    data = ds.NeutronSpectrum(x, np.ones(len(x)), 10.0, 0.1, elastic_window=4.0)
    asks = lambda s, width: s.after_fit({"neutron.fwhm": width})  # noqa: E731
    assert not asks(data, 2.1) and "asks for 4.6 meV" in asks(data, 2.3)[0]
    gap = np.r_[np.arange(-1, 1, 0.1), np.arange(10, 80, 0.1)]
    data = ds.NeutronSpectrum(gap, np.ones(len(gap)), 10.0, 0.1, elastic_window=2.0)
    assert not asks(data, 2.0) and asks(data, 6.0)      # no point, some points in between
    data = ds.NeutronSpectrum(x[x > 5], np.ones((x > 5).sum()), 10.0, 0.1, elastic_window=2.0)
    assert not asks(data, 6.0)                          # nothing was cut


def test_no_window_warning_on_a_correct_fit(ytterbium):
    """Without an elastic line a line of the crystal may stand where a wider window would cut."""
    h, truth, _ = ytterbium
    E = np.arange(-10.0, 140.1, 0.25)
    y = Neutron(h.solve(truth)).spectrum(E, 5.0, 150.0, 6.0, elastic=False)
    y = y + 0.01 * y.max() * np.random.default_rng(3).normal(size=len(E))
    data = ds.NeutronSpectrum(E, y, 5.0, 0.01 * y.max(), Ei=150.0)
    fit = DataFit(h, data, truth)
    good = fit.fit("lm", start=near(fit, truth, 1.001))
    assert good.misfit == {} and data.after_fit(good.values)
    assert not any("elastic window" in w for w in good.warnings)


def test_no_window_warning_when_no_width_was_fitted(ytterbium):
    h, truth, _ = ytterbium
    E = np.arange(-10.0, 140.1, 0.5)
    y = Neutron(h.solve(truth)).spectrum(E, 5.0, 150.0, 3.0, elastic=False)
    data = ds.NeutronSpectrum(E, y, 5.0, 0.01 * y.max(), Ei=150.0, resolution=3.0,
                              elastic_window=1.0)
    assert data.after_fit({}) == []


# ------------------------------------------------------------ data with nothing to fit

@pytest.mark.parametrize("make", [
    lambda T: ds.Magnetization(T / 50, np.full(len(T), 1.5), 2.0),
    lambda T: ds.Susceptibility(T, np.zeros(len(T))),
    lambda T: ds.Susceptibility(T, np.full(len(T), 2.0), quantity="chiT"),
    lambda T: ds.OpticalSpectrum(10000 + T, np.zeros(len(T)), 10.0),
])
def test_constant_data_without_sigma_are_refused(ytterbium, make):
    h, truth, exact = ytterbium
    with pytest.raises(ValueError, match="values to be fitted are equal.*Check which column"):
        DataFit(h, make(exact["T"]), truth)


def test_a_flat_curve_with_a_sigma_is_a_measurement(ytterbium):
    h, truth, exact = ytterbium
    DataFit(h, ds.Magnetization(exact["B"], np.full(len(exact["B"]), 1.5), 2.0, 0.1), truth)


def test_a_flipped_field_that_gives_the_same_data_is_an_equivalent():
    """S4, M along x and at 20 degrees: the field turned upside down and about z by the right
    angle gives the same values within 0.1 sigma, with B64 of the other sign: one solution, but
    its parameters must not stand alone."""
    true = {"B20": -200.0, "B40": 350.0, "B44": -900.0, "B60": -650.0, "B64": 40.0, "B64i": 200.0}
    h = Hamiltonian(Ion("Er3+", basis="multiplet"), "S4")
    rng = np.random.default_rng(7100)
    turned = rotate(true, rotation_matrix((0, 0, 1), math.radians(rng.uniform(0, 90))))
    rows = h.solve(true).relative
    data = [ds.Levels([float(e) for e in rows + rng.normal(0, 0.4, len(rows))], 0.4,
                      offset="common")]
    B, T = np.tile([1.0, 3.0, 5.0, 7.0], 2), np.repeat([2.0, 10.0], 4)
    for degrees, name in ((0.0, "m1"), (20.0, "m2")):
        d = np.array([math.cos(math.radians(degrees)), math.sin(math.radians(degrees)), 0.0])
        M = np.array([magnetization(h, turned, t, b * d) @ d for b, t in zip(B, T)])
        data.append(ds.Magnetization(B, M + rng.normal(0, 0.05, len(M)), T, 0.05, direction=d,
                                     name=name))
    free = ["B20", "B40", "B44", "B44i", "B60", "B64", "B64i"]
    fit = DataFit(h, data, free=free)
    start = {n: turned.get(n, 0.0) for n in free}
    result = fit.fit(method="lm", start=start)
    others = [e for e in result.equivalents if e["B64"] * result.values["B64"] < 0]
    assert len(others) == 1 and min(abs(others[0]["B64"]), abs(result.values["B64"])) > 150
    assert "other parameter set" in result.summary()
    problem = fit.problem
    x = np.array([result.values[n] for n in problem.names])
    y = np.array([others[0][n] for n in problem.names])
    away = np.abs(problem.residual(x) - problem.residual(y)).max()
    assert 1e-4 < away < 0.1                        # the same data, though not by symmetry
    np.testing.assert_allclose(h.solve(others[0]).relative, h.solve(result.values).relative,
                               atol=1e-6)
    # predict gives it a curve of its own, and that curve is the one of its parameters
    found = predict(result, "magnetization", T=2.0, B=5.0, direction=(1, 1, 0), draws=20)
    curves = found["magnetization 1,1,0"].curves
    assert len(curves) == 2 and any("axes turned" in name for name in curves), found.notes
    turns = _turns(h, result.values, others)
    assert len(turns) == 1
    for name, value in turns[0](dict(result.values)).items():
        assert value == pytest.approx(others[0][name], abs=1e-3)
    # nothing measured at an angle, or an axis fixed by the group: no such search
    for other, group in ((data[:1], "S4"), (data, "D2d")):
        assert fitdata._flipped(DataFit(Hamiltonian(h.ion, group), other).problem, x) == []


def test_the_scan_for_a_flipped_field_leaves_out_an_epr_powder(monkeypatch):
    """A powder spectrum does not change when the axes turn: nothing of it is calculated to look
    for a turned field."""
    h = Hamiltonian(Ion("Yb3+", basis="multiplet"), "S4")
    true = {"B20": 140.0, "B40": -580.0, "B44": 370.0, "B60": -30.0, "B64": 200.0, "B64i": 60.0}
    B = np.linspace(0.05, 1.0, 60)
    epr = ds.EPRSpectrum(B, np.gradient(np.exp(-((B - 0.3) / 0.05) ** 2)), 9.5, 5.0, 0.05,
                         width=60.0, points=4)
    levels = ds.Levels(h.solve(true).relative[[1, 2, 3]], 2.0)
    count, sweep = [], ds.EPRSpectrum._sweep

    def counted(self, *args):
        count.append(1)
        return sweep(self, *args)

    monkeypatch.setattr(ds.EPRSpectrum, "_sweep", counted)
    problem = DataFit(h, [levels, epr], true, free=list(true)).problem
    x = np.array([true[n] for n in problem.names])
    assert fitdata._turnable(problem, True) == {"levels"}
    assert fitdata._flipped(problem, x) == [] and not count

    # with M along x there is a scan, and it calculates M and the levels only
    M = ds.Magnetization(np.linspace(0.5, 7.0, 8), np.linspace(0.2, 1.4, 8), 2.0, 0.03,
                         direction="x")
    problem = DataFit(h, [levels, M, epr], true, free=list(true)).problem
    scan, during = fitdata._scan, []

    def watched(*args, **keywords):
        before = len(count)
        out = scan(*args, **keywords)
        during.append(len(count) - before)
        return out

    monkeypatch.setattr(fitdata, "_scan", watched)
    fitdata._flipped(problem, x)
    assert during == [0]


def test_the_time_limit_holds(ytterbium, monkeypatch):
    """With a clock that counts evaluations of the model, one a second, the search for starts and
    the last refinement stop at the limit; the whole call then ends close to it.
    """
    h, truth, exact = ytterbium
    fit = DataFit(h, yb_sets(exact, seed=1)[1:])
    clock, residual = [0.0], fitdata._DataProblem.residual

    def counted(self, *args):
        clock[0] += 1.0
        return residual(self, *args)

    monkeypatch.setattr(fitdata._DataProblem, "residual", counted)
    monkeypatch.setattr(fitdata.time, "time", lambda: clock[0])
    fit.fit(seed=2, n_starts=4)
    free, clock[0] = clock[0], 0.0
    result = fit.fit(seed=2, n_starts=4, max_seconds=free / 2)
    assert clock[0] <= 1.1 * free / 2, (clock[0], free)
    assert any("time limit" in w for w in result.warnings)


# ------------------------------------------------------------------- truncated bases, all kinds

#: a crystal field for Nd3+ in D2d, large enough to mix the levels of a multiplet
TRUNCATED_CF = {"B20": 200.0, "B40": -300.0, "B44": -500.0, "B60": -40.0, "B64": -300.0}

EVERY_KIND = {
    "g": lambda E: ds.GValues([1.0, 1.0], ["z", "x"], 0.01),
    "magnetization": lambda E: ds.Magnetization([1.0, 4.0, 7.0], np.ones(3), 2.0, 0.01),
    "magnetization x": lambda E: ds.Magnetization([1.0, 7.0], np.ones(2), 2.0, 0.01,
                                                  direction="x"),
    "susceptibility": lambda E: ds.Susceptibility([4.0, 50.0, 200.0], np.ones(3), 0.01),
    "heat capacity": lambda E: ds.HeatCapacity([4.0, 20.0, 80.0], np.ones(3), 0.01),
    "heat capacity in a field": lambda E: ds.HeatCapacity([4.0, 20.0], np.ones(2), 0.01,
                                                          field=2.0, direction="z"),
    "resonance fields": lambda E: ds.ResonanceFields([0.1, 0.1], ["z", "x"], 9.6, 5.0, 1e-3),
    "epr spectrum": lambda E: ds.EPRSpectrum(np.linspace(0.01, 0.4, 40), np.ones(40), 9.6, 5.0,
                                             0.01, direction="x", width=8.0),
    "lines": lambda E: ds.Lines(E[[2, 4, 6]], 0.5),
    "lines in a field": lambda E: ds.Lines(E[[2, 4, 6]], 0.5, B=3.0, directions="z"),
    "neutron": lambda E: ds.NeutronSpectrum(np.linspace(1.0, E[8] / 8.0655 + 5, 60), np.ones(60),
                                            5.0, 0.01, resolution=1.0),
    "optical": lambda E: ds.OpticalSpectrum(np.linspace(E[10] - 15, E[10] + 40, 40), np.ones(40),
                                            4.0, 0.01, fwhm=8.0),
    "optical with A": lambda E: ds.OpticalSpectrum(
        np.linspace(E[10] - 15, E[10] + 40, 40), np.ones(40), 4.0, 0.01, fwhm=8.0,
        A={"A232i": 1e-10}),
}


@pytest.mark.parametrize("kind", EVERY_KIND)
def test_slopes_of_every_set_where_the_truncated_basis_moves(kind):
    """4I9/2 and 4I11/2 of Nd3+: zeta changes the states that are kept and their mixing, which
    perturbation theory inside the kept states does not see."""
    h = Hamiltonian(Ion("Nd3+"), "D2d", truncate=2100.0)
    params = free_ion("Nd3+") | TRUNCATED_CF
    states = h.solve(params).states
    s = EVERY_KIND[kind](states - states[0])
    problem = DataFit(h, s, params, free=["B20", "zeta"], k=0.8).problem
    x = np.array([params[n] for n in problem.ham_names])
    for _ in range(2):                          # data = the calculated values, with sigma to fit
        curve = s.curve(problem.model(x), {})
        s.y = curve.offset + curve.columns @ np.ones(len(curve.terms))
        s.shape = np.full(len(s.y), 1e-3 * np.abs(s.y).max())
    problem._clear()
    assert np.abs(problem.residual(x)).max() < 1e-6        # so that the projected slopes are exact
    jacobian = problem.jacobian(x)
    with problem.holding(x):
        numerical = np.column_stack([
            (problem.residual(x + step) - problem.residual(x - step)) / (2 * step[j])
            for j, step in enumerate(np.diag(2e-6 * np.abs(x)))])
    for got, want in zip(jacobian.T, numerical.T):
        assert np.abs(want).max() > 0
        np.testing.assert_allclose(got, want, atol=1e-3 * np.abs(want).max())
    assert s.held is None


# ------------------------------------------------------------------- a limit that cuts

class _TwoMatches(Problem):
    """chi2 = (x - 3 + 10 [the match is "far"])^2; the right match is "far" above x = 1. At a
    fixed match "near" the lowest point is x = 3, where chi2 is 100, not 0."""

    names, lo, hi = ["x"], np.array([-10.0]), np.array([10.0])
    units, labels = np.ones(1), ["y"]

    def __init__(self, clock):
        self.clock = clock

    def match(self, x):
        return "far" if x[0] > 1 else "near"

    def residual(self, x, match=None):
        self.clock[0] += 1.0
        match = self.match(x) if match is None else match
        return np.array([x[0] - 3.0 + (10.0 if match == "far" else 0.0)])

    def jacobian(self, x, match=None):
        return np.ones((1, 1))


@pytest.mark.parametrize("deadline", range(1, 9))
def test_a_cut_refinement_gives_a_point_with_the_chi2_of_its_own_match(deadline, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(_core.time, "time", lambda: clock[0])
    problem = _TwoMatches(clock)
    problem.deadline = float(deadline)
    found = refine(problem, np.array([0.0]))
    assert clock[0] >= deadline and not found.stable        # cut, and it says so
    assert found.chi2 == problem.chi2(found.x, problem.match(found.x))
    assert deadline > 3 or found.chi2 == 9.0       # cut in the first run: the start is not lost


def _counted_clock(monkeypatch) -> list:
    """One second for every evaluation of the residual of the data."""
    clock, residual = [0.0], fitdata._DataProblem.residual

    def counted(self, *args):
        clock[0] += 1.0
        return residual(self, *args)

    monkeypatch.setattr(fitdata._DataProblem, "residual", counted)
    monkeypatch.setattr(fitdata.time, "time", lambda: clock[0])
    return clock


def test_equally_good_points_left_unrefined_are_not_lost_without_a_word(ytterbium, monkeypatch):
    """Three levels and one g value leave six parameters open: many points fit exactly."""
    h, truth, exact = ytterbium
    g = h.solve(truth).g_tensor(0).along((0, 0, 1))
    fit = DataFit(h, [ds.Levels([0, *exact["levels"]], 3.0), ds.GValues([g], "z", 0.05)])
    options = {"seed": 1, "n_starts": 6, "n_screen": 128}
    clock = _counted_clock(monkeypatch)
    full = fit.fit(**options)
    assert not any("were not refined" in w for w in full.warnings)
    total, clock[0] = clock[0], 0.0
    result = fit.fit(max_seconds=0.9 * total, **options)
    said = [w for w in result.warnings if "not refined to the end" in w]
    assert len(said) == 1, result.warnings
    number = int(re.search(r"left (\d+) other point", said[0])[1])
    assert number >= 3 and len(result.solutions) + number <= len(full.minima)
    for solution in result.solutions:
        assert solution["chi2"] <= result.chi2 + _claims.WITHIN


#: what would blame the model or the data for a fit that the clock stopped
_BLAMES = ("Check the ion", "model does not describe", "misses", "removes only", "disagree",
           "do not agree with one model", "model is incomplete", "assignment of the levels did not")


def test_a_fit_that_only_the_time_limit_stopped_blames_nothing_else(tmp_path, monkeypatch,
                                                                    capsys):
    h = Hamiltonian(Ion("Yb3+"), "D2d")
    params = free_ion("Yb3+", "LiYF4") | TRUNCATED_CF
    E = h.solve(params).energies
    path = tmp_path / "yb.json"
    path.write_text(json.dumps({"ion": "Yb3+", "group": "D2d", "free_ion": "LiYF4",
                                "free": list(TRUNCATED_CF),
                                "levels": [float(e) for e in E - E[0]]}), encoding="utf-8")
    clock = _counted_clock(monkeypatch)
    said = "time limit ended the fit before a minimum was reached"
    result = load_problem(path).data_fit().fit(max_seconds=3)
    assert result.state == "failed" and said in result.state_text
    assert "larger max_seconds" in result.state_text
    assert np.isnan(list(result.errors.values())).all()
    assert not result.misfit and not result.explained
    text = result.summary()
    assert said in text and not [t for t in _BLAMES if t in text]
    clock[0] = 0.0
    assert main(["fit", str(path), "--max-seconds", "3"]) == 0
    text = capsys.readouterr().out
    assert said in text and not [t for t in _BLAMES if t in text]
    clock[0] = 0.0
    assert main(["report", str(path), "--out", str(tmp_path / "r.html"), "--max-seconds", "3"]) == 0
    text = (tmp_path / "r.html").read_text(encoding="utf-8")
    assert said in text and not [t for t in _BLAMES if t in text]
    assert "no acceptable fit" not in text and "not finished: stopped by the time limit" in text
    found = predict(result, "levels")
    assert "no acceptable" not in found.summary() and "time limit" in found.summary()


def test_a_stopped_fit_judges_nothing_where_its_point_leaves_parameters_open(monkeypatch):
    """Far from a minimum some parameters are often without effect. That says nothing about the
    data."""
    h = Hamiltonian(Ion("Er3+", "multiplet"), "D2d")
    truth = free_ion("Er3+", "LiYF4") | {"B20": 200.0, "B40": -700.0, "B44": 900.0, "B60": -40.0,
                                         "B64": 450.0}
    B = np.linspace(0.5, 7.0, 14)
    M = magnetization(h, truth, 2.0, B[:, None] * np.array([[0, 0, 1.0]]))[:, 2]
    data = ds.Magnetization(B, M, 2.0, 0.02, direction="z")
    fit = DataFit(h, data, {k: v for k, v in truth.items() if not k.startswith("B")},
                  free=[k for k in truth if k.startswith("B")])
    clock, seen = _counted_clock(monkeypatch), 0
    for limit in (1, 2, 3, 5, 8, 12):
        clock[0] = 0.0
        result = fit.fit(max_seconds=limit)
        if not result.identifiability.undetermined or result.context[0].best.stable:
            continue
        seen += 1
        assert result.stopped and result.state == "failed"
        text = result.summary()
        assert "time limit ended the fit before a minimum" in text
        assert not [t for t in [*_BLAMES, "not determined", "do not determine", "determined only",
                                "fit equally well", "No error is given for them"] if t in text]
        assert np.isnan(list(result.errors.values())).all()
        assert "not fix all" not in predict(result, "levels").summary()
    assert seen


def test_a_fit_that_the_time_limit_stopped_is_not_asked_for_causes(tmp_path, monkeypatch,
                                                                   capsys):
    h = Hamiltonian(Ion("Yb3+"), "D2d")
    E = h.solve(free_ion("Yb3+", "LiYF4") | TRUNCATED_CF).energies
    path = tmp_path / "yb.json"
    path.write_text(json.dumps({"ion": "Yb3+", "group": "D2d", "free_ion": "LiYF4",
                                "free": list(TRUNCATED_CF),
                                "levels": [float(e) for e in E - E[0]]}), encoding="utf-8")
    clock = _counted_clock(monkeypatch)
    result = load_problem(path).data_fit().fit(max_seconds=3)
    assert result.stopped
    (said,) = check.explain(result)                         # nothing is tried
    assert "Finish the fit first" in said and "max_seconds" in said
    clock[0] = 0.0
    assert main(["fit", str(path), "--max-seconds", "3", "--explain"]) == 0
    out, err = capsys.readouterr()
    assert said in out and "trying" not in err and "with --explain" not in out.lower()
    assert not [t for t in [*_BLAMES, "misses", "No single mistake"] if t in out]
    clock[0] = 0.0
    assert main(["report", str(path), "--out", str(tmp_path / "r.html"), "--max-seconds", "3"]) == 0
    text = (tmp_path / "r.html").read_text(encoding="utf-8")
    assert "No error bars: the time limit ended the fit" in text
    assert "no acceptable fit was found" not in text
    clock[0] = 0.0
    assert not load_problem(path).data_fit().fit().stopped


def _levels_in_narrow_bounds(energies, free=("B20", "B40")):
    """A fit of level energies with the field held to 1e-6 cm^-1 by its bounds."""
    h = Hamiltonian(Ion("Yb3+", basis="multiplet"), "D3d")
    at = {"B20": 500.0, "B40": 200.0}
    data = [ds.Levels([0.0, float(e)], 1.0, offset="ground", name=name)
            for name, e in energies.items()]
    return DataFit(h, data, at, free=list(free),
                   bounds={n: (at[n] - 1e-6, at[n] + 1e-6) for n in free})


def _excited():
    h = Hamiltonian(Ion("Yb3+", basis="multiplet"), "D3d")
    levels = h.solve({"B20": 500.0, "B40": 200.0}).energies
    return sorted(set(np.round(levels - min(levels), 6)))[1:3]


def _about_chi2(result):
    return [w for w in result.warnings if ": chi2 = " in w or "by construction" in w]


@pytest.mark.parametrize("off, named", [((3.6, 3.5), True), ((3.4, 3.4), False),
                                        ((10.0, 0.0), True)])
def test_a_fit_without_spare_points_has_one_sentence_about_its_chi2(off, named):
    """Two level energies for two parameters, each a set of its own, off the field by ``off``
    sigma. A set above chi2 25 is named; so is the worst one where only the total is above 25;
    below that the fit reproduces them by construction, as far as the errors tell."""
    first, second = _excited()
    result = _levels_in_narrow_bounds({"a": first + off[0], "b": second + off[1]}).fit("lm")
    assert result.dof == 0 and not result.misfit and result.state != "failed"
    assert result.chi2 == pytest.approx(off[0] ** 2 + off[1] ** 2, rel=1e-3)
    (said,) = _about_chi2(result)
    if not named:
        assert "by construction" in said and result.chi2 < 25
    else:
        assert said.startswith("a: chi2 = ") and "for 1 datum" in said
        assert ("largest part of the total" in said) is (off[0] ** 2 < 25)
        assert ("below one such a set is not judged" in said) is (off[0] ** 2 > 25)


def test_a_set_with_a_spare_point_is_not_said_to_have_none():
    """One parameter for two level energies of one set: it has a spare point, and the rules for a
    misfit judge it."""
    first, second = _excited()
    h = Hamiltonian(Ion("Yb3+", basis="multiplet"), "D3d")
    data = ds.Levels([0.0, float(first) + 100.0, float(second) + 100.0], 1.0, offset="ground")
    result = DataFit(h, data, {"B20": 500.0, "B40": 200.0}, free=["B20"],
                     bounds={"B20": (500.0 - 1e-6, 500.0 + 1e-6)}).fit("lm")
    assert result.dof == 1 and result.chi2 > 100
    assert not [w for w in result.warnings if "not judged" in w or "largest part" in w]


def test_a_fit_that_was_stopped_says_nothing_about_its_chi2(monkeypatch):
    """The point of a fit that only the clock stopped says nothing about the model."""
    first, second = _excited()
    monkeypatch.setattr(_claims, "stopped", lambda *_: True)
    result = _levels_in_narrow_bounds({"a": first + 100.0, "b": second}).fit("lm")
    assert result.stopped and result.chi2 > 25
    assert not _about_chi2(result)


def test_the_table_of_the_summary_shows_small_values():
    """A level 0.000321 cm^-1 above the ground state: three decimals would show 0.000."""
    h = Hamiltonian(Ion("Yb3+", basis="multiplet"), "D3d")
    data = ds.Levels([0.0, 3.21e-4, 500.0], 1e-4, offset="ground")
    fit = DataFit(h, data, {"B20": 500.0, "B40": 200.0}, free=["B20", "B40"]).fit("lm")
    (row,) = [line for line in fit.summary().splitlines() if line.startswith("levels: 0.000321 ")]
    assert row.split()[2:4] == ["0.000321", "0.000321"]          # observed, calculated


def test_derivatives_reuse_the_field_states_of_every_set(monkeypatch):
    """Two sets in a field share one solution of the Hamiltonian: the derivatives after a residual
    diagonalise nothing again, although the other set came in between."""
    T = np.linspace(2.0, 300.0, 6)
    fit = DataFit(Hamiltonian(Ion("Ce3+"), "D3h"),
                  [ds.Susceptibility(T, 0.8 / T, sigma=0.01, field=0.1),
                   ds.Magnetization(np.linspace(0.5, 5.0, 6), np.linspace(0.1, 0.8, 6), 2.0,
                                    sigma=0.01)], free_ion("Ce3+", "LaF3"))
    x = np.array([300.0, -700.0, 200.0, 150.0])
    fit.problem.residual(x)
    stacks, eigh = [], np.linalg.eigh

    def counted(a, *args, **kwargs):
        stacks.extend([np.shape(a)] * (np.ndim(a) == 4))        # (fields, directions, P, P)
        return eigh(a, *args, **kwargs)

    monkeypatch.setattr(np.linalg, "eigh", counted)
    jacobian = fit.problem.jacobian(x)
    assert not stacks
    monkeypatch.setattr(_model, "_KEEP", 0)                 # the same numbers without the store
    fit.problem._clear()
    fit.problem.residual(x)
    assert np.array_equal(fit.problem.jacobian(x), jacobian) and stacks
