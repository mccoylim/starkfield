"""starkfield.predict: every quantity against a direct call of the module that calculates it, the
published Yb2Ti2O7 set (J. Gaudet et al., Phys. Rev. B 92, 134420 (2015), values in
examples/literature), a turn of the axes, bands against closed forms and against draws, every state
of a fit result, result files, wrong input and the command line. Coverage of the bands (slow)."""
import gc
import json
import math
import sys
import weakref
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import constants as sc
from scipy.stats import norm

from starkfield import Hamiltonian, Ion, cli, io
from starkfield.constants import G_S, GHZ, MU_B
from starkfield.epr import rotation_pattern
from starkfield.field import euler_matrix, rotate, unit_factor
from starkfield.fit import datasets as ds
from starkfield.fit._model import Model
from starkfield.fit.data import DataFit
from starkfield.hyperfine import SpinSystem
from starkfield.io import parse_problem
from starkfield.magnetism import (g_tensor, heat_capacity, magnetization, powder_magnetization,
                                  susceptibility, zeeman_operators)
from starkfield.neutron import Neutron
from starkfield.optical import (Transitions, absorption_spectrum, emission_spectrum,
                                intensity_basis)
from starkfield.predict import QUANTITIES, predict
from starkfield.prepare import from_parameters
from starkfield.relaxation import Lattice, SpinLattice
from starkfield.response import COMPONENTS, level_response
from starkfield.symmetry import rotation_matrix
from test_docs import assert_same, run_page, workplace

GAUDET = Path(__file__).parents[1] / "examples" / "literature" / "yb_yb2ti2o7_gaudet2015.json"
D2D = {"B20": 400.0, "B40": -800.0, "B44": -700.0, "B60": 100.0, "B64": -200.0}
ER = {"B20": -200.0, "B40": 350.0, "B44": -900.0, "B60": -650.0, "B64": 40.0}
FIELDS = np.array([0.5, 3.0, 7.0])
T = np.array([2.0, 20.0, 100.0])


def problem(params, ion="Yb3+", basis="multiplet", group="D2d", extra=""):
    lines = [f"ion {ion}", f"basis {basis}", *([f"group {group}"] if group else []), extra,
             "[parameters]", *(f"{n} {v}" for n, v in params.items())]
    return parse_problem("\n".join(lines))


@pytest.fixture(scope="module")
def yb():
    p = problem(D2D)
    return p, p.hamiltonian, p.params()


@pytest.fixture(scope="module")
def yb_full():
    p = problem({"B20": 200.0, "B40": -1200.0, "B43": 900.0, "B60": 400.0, "B63": -200.0,
                 "B66": 300.0}, basis="full", group="D3d", extra="free_ion LaF3")
    return p, p.hamiltonian, p.params()


def values(found, name, key="values", solution="solution 0"):
    return found[name].curves[solution][key]


def same(a, b, scale=None):
    a, b = np.asarray(a, float), np.asarray(b, float)
    size = np.abs(b).max() if scale is None else scale
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-9 * size)


# ------------------------------------------------------------------------------ against direct calls

def test_levels_and_g_against_the_matrix(yb):
    p, h, params = yb
    found = predict(p)
    e, v = np.linalg.eigh(h.matrix(params))
    same(values(found, "levels")[:, 0], (e - e[0])[::2])
    operators = zeeman_operators(h.ion)
    for row, first in zip(values(found, "g"), range(0, len(e), 2)):
        pair = v[:, first:first + 2]
        G = g_tensor([pair.conj().T @ (op @ pair) for op in operators], True).G
        same(row, np.sqrt(np.diag(G)), scale=10)
    assert found["levels"].curves["solution 0"]["lower"] is None
    assert any("No band" in n for n in found.notes)


def test_bulk_against_magnetism(yb):
    p, h, params = yb
    found = predict(p, ["magnetization", "chi", "chiT", "inverse_chi", "heat_capacity"],
                    T=T, B=FIELDS, direction=["z", (1, 1, 0)])
    for name, n in (("z", np.array([0, 0, 1.0])), ("1,1,0", np.array([1, 1, 0]) / 2**0.5)):
        M = magnetization(h, params, T, FIELDS[:, None] * n) @ n            # (T, B)
        same(values(found, f"magnetization {name}"), M.T)
        chi = np.einsum("i,tij,j->t", n, susceptibility(h, params, T), n)
        same(values(found, f"chi {name}")[:, 0], chi)
        same(values(found, f"chiT {name}")[:, 0], chi * T)
        same(values(found, f"inverse_chi {name}")[:, 0], 1 / chi)
    same(values(found, "heat_capacity")[:, 0], heat_capacity(h.solve(params), T))


def test_powder_and_a_field(yb):
    p, h, params = yb
    found = predict(p, ["magnetization", "chi"], T=T, B=FIELDS)
    for j, B in enumerate(FIELDS):
        direct = powder_magnetization(h, params, T, B)
        np.testing.assert_allclose(values(found, "magnetization powder")[j], direct, rtol=1e-6)
    same(values(found, "chi powder")[:, 0],
         np.trace(susceptibility(h, params, T), axis1=1, axis2=2) / 3)
    # in a field chi is M/H, as a magnetometer gives it: emu/mol per mu_B per ion at 3 T
    at = predict(p, "chi", T=T, field=3.0, direction="z")
    M = magnetization(h, params, T, np.array([0, 0, 3.0]))[:, 2]
    emu = sc.N_A * sc.physical_constants["Bohr magneton"][0] * 1e3
    np.testing.assert_allclose(values(at, "chi z")[:, 0], M * emu / 3e4, rtol=1e-8)


@pytest.mark.parametrize("direction", [None, "x"])
def test_neutron_against_neutron(yb, direction):
    p, h, params = yb
    conditions = dict(T=100.0, Ei=60.0, window=(3.0, 55.0), resolution=1.5, direction=direction)
    n = None if direction is None else (1, 0, 0)
    # Like the fit, predict leaves out the Lorentzian tails of lines far outside the window.
    for gamma, room in ((0.0, 1e-9), (0.3, 2e-5)):
        found = predict(p, "neutron", gamma=gamma, **conditions)
        q = found[f"neutron {direction or 'powder'}"]
        direct = Neutron(h.solve(params)).spectrum(q.axis, 100.0, 60.0, 1.5, gamma, elastic=False,
                                                   direction=n)
        assert direct.max() > 0 and q.unit == "mb/sr/meV/ion" and q.axis_unit == "meV"
        np.testing.assert_allclose(q.curves["solution 0"]["values"][:, 0], direct, rtol=0,
                                   atol=room * direct.max())


def test_optical_against_optical(yb_full):
    p, h, params = yb_full
    scheme = h.solve(params)
    found = predict(p, "absorption", T=[4.0, 100.0], window=(9800, 11500), resolution=5.0)
    q = found["absorption"]
    for j, t in enumerate((4.0, 100.0)):
        direct = absorption_spectrum(Transitions(scheme), q.axis, t, 5.0)
        assert direct.max() > 0
        same(q.curves["solution 0"]["values"][:, j], direct)
    found = predict(p, "emission", T=50.0, window=(9000, 11000), resolution=5.0, upper="2F5/2")
    q = found["emission"]
    upper = np.linalg.eigvalsh(h.matrix(params))
    direct = emission_spectrum(Transitions(scheme), q.axis, 50.0, 5.0,
                               initial=upper - upper[0] > 5000)
    assert direct.max() > 0
    same(q.curves["solution 0"]["values"][:, 0], direct)


def test_orbital_reduction_reaches_every_quantity(yb, yb_full):
    """In 2F7/2 L = 6/7 J and S = 1/7 J, so k only scales the moment: g, M in a weak field and the
    neutron intensities follow in closed form. Optical lines: against a direct call."""
    p, h, _ = yb
    reduced = replace(p, k=0.8)
    ratio = (0.8 * 6 + G_S) / (6 + G_S)
    asked = dict(T=20.0, B=1e-3, resolution=1.5, window=(3.0, 60.0))
    for direction in (None, "x"):
        one, less = (predict(source, ["levels", "magnetization", "chi", "neutron"],
                             direction=direction, **asked) for source in (p, reduced))
        for name, q in one.quantities.items():
            power = {"levels": 0, "g": 1}.get(q.quantity, 2)
            a, b = (np.asarray(f.quantities[name].curves["solution 0"]["values"])
                    for f in (one, less))
            assert np.abs(a).max() > 0
            np.testing.assert_allclose(b, a * ratio**power, rtol=1e-6, atol=1e-7 * np.abs(a).max())
    p, h, params = yb_full
    q = predict(replace(p, k=0.8), "absorption", T=4.0, window=(9800, 11500),
                resolution=5.0)["absorption"]
    lines = [absorption_spectrum(Transitions(h.solve(params), k=k), q.axis, 4.0, 5.0)
             for k in (0.8, 1.0)]
    same(q.curves["solution 0"]["values"][:, 0], lines[0])
    assert np.abs(lines[1] - lines[0]).max() > 0.05 * lines[0].max()


def test_optical_needs_intensities_without_inversion(yb):
    p = problem(D2D, basis="full", extra="free_ion LaF3")
    conditions = dict(T=10.0, window=(9800, 11500), resolution=5.0)
    with pytest.raises(ValueError, match="intensity parameters"):
        predict(p, "absorption", **conditions)
    A = {name: 1e-10 for name in intensity_basis("D2d")["A232i"]}
    found = predict(p, "absorption", intensity=A, **conditions)
    q = found["absorption"]
    scheme = p.hamiltonian.solve(p.params())
    direct = absorption_spectrum(Transitions(scheme, A=A, group=p.hamiltonian.group), q.axis,
                                 10.0, 5.0)
    same(q.curves["solution 0"]["values"][:, 0], direct)


def test_lines_against_eigenvalues(yb):
    p, h, params = yb
    found = predict(p, "lines", B=FIELDS, direction="1,0,1", unit="GHz", window=(0, 3000))
    q = found["lines 1,0,1"]
    n = np.array([1, 0, 1]) / 2**0.5
    for i, B in enumerate(FIELDS):
        e = np.linalg.eigvalsh(h.matrix(params, B=B * n))
        for j, column in enumerate(q.columns):
            low, high = map(int, column.split("-"))
            same(q.curves["solution 0"]["values"][i, j], (e[high] - e[low]) / GHZ,
                 scale=(e[-1] - e[0]) / GHZ)
    assert q.columns == ["0-1"] and q.unit == "GHz"


def test_epr_against_epr(yb):
    p, h, params = yb
    angles = [0.0, 30.0, 90.0]
    found = predict(p, "epr", T=5.0, frequency=9.7, plane=("z", "x"), angles=angles)
    e, v = np.linalg.eigh(h.matrix(params))
    system = SpinSystem(np.diag(e - e[0]) / GHZ,
                        [MU_B * (v.conj().T @ (op @ v)) / GHZ for op in zeeman_operators(h.ion)])
    directions = [(math.sin(a), 0, math.cos(a)) for a in np.radians(angles)]
    lines = rotation_pattern(system, 9.7, directions, 2.0, T=5.0).resonances
    q = found["epr"]
    assert q.columns == ["0-1"] and list(q.axis) == angles
    for row, resonances in zip(q.curves["solution 0"]["values"], lines):
        first = next(r for r in resonances if (r.lower, r.upper) == (0, 1))
        assert row[0] == pytest.approx(first.B, rel=1e-9)


# ------------------------------------------------------------------------------ published, turns

def test_published_yb2ti2o7():
    """Levels of the printed parameters within what half a unit of their last digit allows, and g
    as docs/literature.md says (the g printed in the paper do not follow from its own
    wavefunctions)."""
    paper = json.loads(GAUDET.read_text(encoding="utf-8"))
    printed = paper["parameters"]["values"]
    half = {"B20": 5e-4, "B40": 5e-5, "B43": 5e-4, "B60": 5e-5, "B63": 5e-4, "B66": 5e-4}

    def run(values_):
        made = from_parameters("Yb3+", values_, convention="stevens", unit="meV", group="D3d",
                               basis="multiplet")
        return predict(made.problem, unit="meV")

    found = run(printed)
    levels = values(found, "levels")[:, 0]
    room = sum(np.abs(values(run(printed | {n: printed[n] + d}), "levels")[:, 0] - levels)
               for n, d in half.items())
    wanted = np.array([row[0] for row in paper["levels"]["2F7/2"]])
    assert np.all(np.abs(levels - wanted) <= room + 5e-4), (levels, room)
    g = values(found, "g")[0]
    assert g[2] == pytest.approx(1.99, abs=0.01) and g[0] == pytest.approx(3.75, abs=0.01)


def test_turned_axes(yb):
    """Turning the field of the ion and the applied field together changes nothing."""
    R = euler_matrix(0.3, 1.1, -0.7)
    crystal = {"B20": 400.0, "B21": 50.0, "B22i": -70.0, "B40": -800.0, "B44": -700.0}
    n = np.array([0.2, -0.5, 0.8]) / np.linalg.norm([0.2, -0.5, 0.8])
    conditions = dict(T=[3.0, 30.0], B=FIELDS)
    asked = ["levels", "magnetization", "chi", "neutron", "lines"]
    out = []
    for params, direction in ((crystal, n), (rotate(crystal, R), R @ n)):
        p = problem(params, group=None)
        out.append(predict(p, asked, direction=direction, resolution=2.0, window=(1.0, 60.0),
                           unit="meV", **conditions))
    a, b = out
    for one, other in zip(a.quantities.values(), b.quantities.values()):
        if one.quantity == "g":                             # g_x, g_y, g_z do turn
            same(np.linalg.norm(one.curves["solution 0"]["values"][:, 3:], axis=1),
                 np.linalg.norm(other.curves["solution 0"]["values"][:, 3:], axis=1))
            continue
        same(other.curves["solution 0"]["values"], one.curves["solution 0"]["values"])


# ------------------------------------------------------------------------------ bands

def test_band_of_a_linear_quantity():
    """With B20 alone the levels are linear in it: the band is value +- z sigma."""
    p = problem({"B20": 300.0})
    plain = values(predict(p), "levels")[:, 0]
    for level in (0.6826894921370859, 0.95):
        found = predict(p, errors={"B20": 3.0}, level=level)
        z = norm.ppf((1 + level) / 2)
        lower, upper = values(found, "levels", "lower"), values(found, "levels", "upper")
        same(upper[:, 0] - plain, z * plain * 3.0 / 300.0, scale=plain.max())
        same(plain - lower[:, 0], z * plain * 3.0 / 300.0, scale=plain.max())
        assert not values(found, "levels", "from_draws").any()
    assert any("taken as independent" in n for n in found.notes)


def test_band_of_crossing_levels_is_that_of_draws():
    """An error that reaches across the sign of B20 folds the levels: the derivative does not hold
    there, and the band is the quantiles of the draws."""
    p = problem({"B20": 10.0}, ion="Ce3+", group="D6h")
    found = predict(p, errors={"B20": 30.0}, level=0.95)
    q = found["levels"].curves["solution 0"]
    assert q["from_draws"][1:].all() and np.all(q["lower"] >= -1e-9)
    x = 10.0 + 30.0 * np.random.default_rng(5).standard_normal(400_000)
    span = abs(values(predict(p), "levels")[2, 0] / 10.0)            # cm^-1 per unit of B20
    for key, quantile in (("lower", 0.025), ("upper", 0.975)):
        assert q[key][2, 0] == pytest.approx(span * np.quantile(np.abs(x), quantile),
                                             abs=span * 7.0)         # noise of 1000 draws
    assert any("quantiles of the draws" in n for n in found.notes)
    again = predict(p, errors={"B20": 30.0}, level=0.95)
    np.testing.assert_array_equal(values(again, "levels", "upper"), q["upper"])


def test_bounds_cut_the_draws():
    p = problem({"B20": "10 free 0 100"})
    found = predict(p, errors={"B20": 20.0}, level=0.95)
    q = found["levels"].curves["solution 0"]
    assert q["from_draws"][1:].all() and np.all(q["lower"] >= 0)


def test_draws_of_a_zero_error():
    found = predict(problem({"B20": 300.0}), errors={"B20": 0.0})
    np.testing.assert_array_equal(values(found, "levels", "upper"), values(found, "levels"))


# ------------------------------------------------------------------------------ from a fit

def er_fit(seed, irreps=True, offset="multiplet", multiplets=("4I15/2",), bounds=None,
           n_starts=12):
    h = Hamiltonian(Ion("Er3+", basis="multiplet"), "D2d")
    scheme = h.solve(ER)
    rng = np.random.default_rng(seed)
    m = scheme.multiplet(multiplets[0])
    e = m.energies - scheme.energies[0] + rng.normal(0, 1.0, len(m.energies))
    rows = [{"energy": float(x)} | ({"irrep": scheme.irreps[i]} if irreps else {})
            for x, i in zip(e, m.indices)]
    data = ds.Levels({multiplets[0]: rows}, 1.0, offset=offset)
    return DataFit(h, data, free=list(ER), bounds=bounds).fit(n_starts=n_starts)


@pytest.fixture(scope="module")
def single():
    result = er_fit(1)
    assert result.state == "single", result.state_text
    return result


def test_result_is_the_fit(single, tmp_path):
    h = single.problem.hamiltonian
    asked = dict(T=2.0, B=FIELDS, direction="z")
    found = predict(single, ["levels", "magnetization"], **asked)
    assert found.state == "single" and found.solutions[0] == "solution 0"
    params = {n: single.values.get(n, 0.0) for n in ER}
    same(values(found, "magnetization")[:, 0],
         magnetization(h, params, 2.0, FIELDS[:, None] * [0, 0, 1.0])[:, 2])
    low, high = values(found, "magnetization", "lower"), values(found, "magnetization", "upper")
    assert np.all(high > low)
    # one standard deviation of a level spacing, by the result's own covariance and Jacobian; the
    # second and third level nearly cross, there the band is that of draws of the sorted levels
    n = len(single.problem.ham_names)
    J = h.jacobian(params, single.problem.ham_names)
    J = J - J[0]
    sigma = np.sqrt(np.einsum("ij,jk,ik->i", J, single.covariance[:n, :n], J))
    half = (values(found, "levels", "upper") - values(found, "levels", "lower"))[:, 0] / 2
    drawn = values(found, "levels", "from_draws")[:, 0]
    assert list(np.flatnonzero(drawn)) == [1, 2]
    np.testing.assert_allclose(half[3:], sigma[3:], rtol=0.01)
    for key, side in (("lower", 1), ("upper", -1)):
        assert np.all(side * (values(found, "levels") - values(found, "levels", key)) >= 0)

    # the same from its result file
    path = tmp_path / "fit.json"
    given = parse_problem("ion Er3+\nbasis multiplet\ngroup D2d\n[parameters]\n"
                          + "\n".join(f"{n} 0 free" for n in ER))
    path.write_text(io._result_text(single.to_dict(), problem=given.to_dict()), encoding="utf-8")
    back = predict(path, ["levels", "magnetization"], **asked)
    assert back.solutions == found.solutions and back.state == found.state
    for name in found.quantities:
        for solution in found.solutions:
            for key in ("values", "lower", "upper"):
                np.testing.assert_allclose(back[name].curves[solution][key],
                                           found[name].curves[solution][key], rtol=1e-6,
                                           atol=1e-9)


def test_axes_that_the_data_cannot_tell(single):
    """Levels cannot tell B44, B64 from -B44, -B64 (a turn by 45 degrees): M along x differs."""
    found = predict(single, "magnetization", T=2.0, B=7.0, direction=["x", "z"])
    assert found.solutions == ["solution 0", "solution 0, axes turned 1"]
    x = found["magnetization x"].curves
    assert abs(x["solution 0"]["values"][0, 0] - x[found.solutions[1]]["values"][0, 0]) > 0.1
    z = found["magnetization z"].curves
    same(z["solution 0"]["values"], z[found.solutions[1]]["values"])
    result = single
    start = {n: -v if n in ("B44", "B64") else v for n, v in result.values.items()}
    scheme = Hamiltonian(Ion("Er3+", basis="multiplet"), "D2d").solve(ER)
    noise = np.random.default_rng(1).normal(0, 1.0, len(scheme))
    rows = [{"energy": float(e), "irrep": scheme.irreps[i]}
            for i, e in enumerate(scheme.relative + noise)]
    other = DataFit(result.problem.hamiltonian,
                    ds.Levels({"4I15/2": rows}, 1.0, offset="multiplet"),
                    free=list(ER)).fit(method="lm", start=start)
    assert other.values["B44"] == pytest.approx(-result.values["B44"], rel=1e-4)
    direct = predict(other, "magnetization", T=2.0, B=7.0, direction="x")
    a = direct["magnetization x"].curves["solution 0"]
    b = x[found.solutions[1]]
    for key in ("values", "lower", "upper"):
        np.testing.assert_allclose(b[key], a[key], rtol=2e-3)
    width = x["solution 0"]["upper"] - x["solution 0"]["lower"]
    assert not np.allclose(width, b["upper"] - b["lower"], rtol=0.05)
    assert any("cannot tell the axes apart" in n for n in found.notes)
    assert "axes turned" in found.summary() + " ".join(found.notes)


def test_several_solutions():
    result = er_fit(3, irreps=False, offset="common", n_starts=20)
    assert result.state == "several", result.state_text
    found = predict(result, ["levels", "chiT"], T=[2.0, 300.0])
    assert len([s for s in found.solutions if "turned" not in s]) == len(result.solutions) > 1
    for solution in found.solutions:
        assert np.all(np.isfinite(found["levels"].curves[solution]["values"]))
        assert found["levels"].curves[solution]["lower"] is not None
    assert any("solutions fit the data" in n for n in found.notes)


def test_open_fit_has_no_band():
    h = Hamiltonian(Ion("Yb3+", basis="multiplet"), "D3d")
    result = DataFit(h, ds.Levels([0.0, 300.0, 450.0, 800.0], 1.0),
                     free=["B20", "B40", "B43", "B60", "B63", "B66"]).fit(n_starts=4)
    assert result.state == "open", result.state_text
    found = predict(result, ["levels", "magnetization"], T=2.0, B=1.0, direction="z")
    assert all(c["lower"] is None for q in found.quantities.values() for c in q.curves.values())
    assert any("do not fix all parameters" in n for n in found.notes)


def test_a_parameter_at_its_bound():
    result = er_fit(1, bounds={"B60": (-600.0, -300.0)})
    assert "B60" in result.optimality.active
    found = predict(result, "levels")
    if result.state in ("open", "failed"):
        assert found["levels"].curves["solution 0"]["lower"] is None
        return
    q = found["levels"].curves["solution 0"]
    assert q["lower"] is not None and np.all(q["upper"][1:] > q["lower"][1:])


# ------------------------------------------------------------------ conditions reach the calculation

def test_neutron_momentum_transfer_and_default_window(yb):
    p, h, params = yb
    found = predict(p, "neutron", T=10.0, resolution=1.5, Q=4.0, Ei=80.0, window=(3.0, 55.0))
    q = found["neutron powder"]
    direct = Neutron(h.solve(params)).spectrum(q.axis, 10.0, 80.0, 1.5, elastic=False, Q=4.0,
                                               form_factor="Yb3+")
    np.testing.assert_allclose(q.curves["solution 0"]["values"][:, 0], direct, rtol=0,
                               atol=1e-9 * direct.max())
    top = h.solve(params).energies.max() - h.solve(params).energies.min()
    for unit in ("meV", "GHz"):                       # the default window is in the unit asked for
        factor = unit_factor("cm^-1", unit)
        wide = predict(p, "neutron", T=10.0, resolution=60.0 * factor, unit=unit)["neutron powder"]
        assert wide.axis[0] == 0
        assert wide.axis[-1] == pytest.approx((1.1 * top + 180.0) * factor, rel=1e-9)


def test_heat_capacity_in_a_field(yb):
    p, h, params = yb
    found = predict(p, "heat_capacity", T=T, field=5.0, direction="x")
    direct = heat_capacity(h.solve(params, B=[5.0, 0, 0]), T)
    np.testing.assert_allclose(values(found, "heat_capacity x")[:, 0], direct, rtol=1e-8)
    assert not np.allclose(direct, heat_capacity(h.solve(params), T), rtol=0.01)


def test_optical_energies_in_another_unit_and_polarised(yb_full):
    p, h, params = yb_full
    scheme = h.solve(params)
    mev = unit_factor("cm^-1", "meV")
    found = predict(p, "absorption", T=4.0, window=(9800 * mev, 11500 * mev), unit="meV",
                    resolution=5 * mev, pol="pi")
    q = found["absorption"]
    assert q.axis_unit == "meV"
    direct = absorption_spectrum(Transitions(scheme), q.axis / mev, 4.0, 5.0, pol="pi")
    isotropic = absorption_spectrum(Transitions(scheme), q.axis / mev, 4.0, 5.0)
    assert direct.max() > 0
    assert not np.allclose(direct, isotropic, rtol=0, atol=0.05 * direct.max())
    np.testing.assert_allclose(q.curves["solution 0"]["values"][:, 0], direct, rtol=0,
                               atol=1e-9 * direct.max())


def test_epr_with_the_upper_multiplet_and_tilted_axes():
    """Against all 14 states. A doublet is shifted as a whole by 2F5/2 in second order, so the
    sense of that shift shows only in lines between two doublets. With tilted axes the angle has a
    sense."""
    tilted = rotate(D2D, euler_matrix(0.4, 0.7, 0.2))
    q = parse_problem("ion Yb3+\nbasis full\nfree_ion LaF3\n[parameters]\n"
                      + "\n".join(f"{n} {v!r}" for n, v in tilted.items()))
    e, v = np.linalg.eigh(q.hamiltonian.matrix(q.params()))
    system = SpinSystem(np.diag(e - e[0]) / GHZ,
                        [MU_B * (v.conj().T @ (op @ v)) / GHZ
                         for op in zeeman_operators(q.hamiltonian.ion)])
    frequency = float(0.9 * (e[2] - e[0]) / GHZ)
    angles = [30.0, 60.0]
    found = predict(q, "epr", T=30.0, frequency=frequency, plane=("z", "x"), angles=angles,
                    b_max=15.0)
    directions = [(math.sin(a), 0, math.cos(a)) for a in np.radians(angles)]
    lines = rotation_pattern(system, frequency, directions, 15.0, T=30.0).resonances
    q = found["epr"]
    table = q.curves["solution 0"]["values"]
    assert any(column != "0-1" and not column.startswith("0-1 ") for column in q.columns)
    for row, resonances in zip(table, lines):
        seen: dict = {}
        for r in resonances:                          # sorted by field: "i-f", then "i-f #2"
            pair = f"{r.lower}-{r.upper}"
            seen[pair] = seen.get(pair, 0) + 1
            name = pair if seen[pair] == 1 else f"{pair} #{seen[pair]}"
            if name in q.columns:
                assert row[q.columns.index(name)] == pytest.approx(r.B, rel=1e-6)
    assert abs(table[0, 0] - table[1, 0]) > 1e-3


# ------------------------------------------------------------------------------ spectra on the grid

@pytest.mark.parametrize("resolution", [1.0, 0.03])
def test_narrow_lines_keep_their_height(yb_full, resolution):
    p, h, params = yb_full
    scheme = h.solve(params)
    states = np.linalg.eigvalsh(h.matrix(params))
    found = predict(p, "absorption", T=2.0, window=(9800, 11500), resolution=resolution)
    q = found["absorption"]
    curve = q.curves["solution 0"]["values"][:, 0]
    assert len(q.axis) < 2000
    seen = 0
    for line in scheme.relative[4:]:
        near = np.linspace(line - 3 * resolution, line + 3 * resolution, 2001)
        exact = absorption_spectrum(Transitions(scheme), near, 2.0, resolution,
                                    initial=states - states[0] < 100).max()
        got = curve[np.abs(q.axis - line) <= 3 * resolution].max()
        assert got == pytest.approx(exact, rel=0.01)
        seen += exact > 0
    assert seen == 3


def test_narrow_neutron_lines(yb):
    p, h, params = yb
    found = predict(p, "neutron", T=50.0, resolution=0.02, window=(1.0, 200.0), Ei=250.0)
    q = found["neutron powder"]
    scheme = h.solve(params)
    n = Neutron(scheme)
    for level in scheme.relative[1:]:
        line = level * unit_factor("cm^-1", "meV")
        exact = n.spectrum(np.linspace(line - 0.06, line + 0.06, 2001), 50.0, 250.0, 0.02,
                           elastic=False).max()
        got = q.curves["solution 0"]["values"][np.abs(q.axis - line) <= 0.06, 0].max()
        assert got == pytest.approx(exact, rel=0.01)


# ------------------------------------------------------------------------------ results: several,
# warnings, bounds, misfit, files

@pytest.fixture(scope="module")
def several():
    result = er_fit(3, irreps=False, offset="common", n_starts=20)
    assert result.state == "several", result.state_text
    return result


def written(result, path):
    """The result file of ``starkfield fit --json`` for a multiplet fit."""
    h = result.problem.hamiltonian
    given = parse_problem(f"ion {h.ion.name}\nbasis multiplet\ngroup {h.group.name}\n[parameters]\n"
                          + "\n".join(f"{n} 0 free" for n in result.problem.ham_names))
    path.write_text(io._result_text(result.to_dict(), problem=given.to_dict()), encoding="utf-8")
    return path


def half(found, solution="solution 0", name="levels"):
    q = found[name].curves[solution]
    return (q["upper"] - q["lower"]) / 2


def linear_sigma(result, covariance):
    """Of the level spacings from the lowest, by the Jacobian of the levels."""
    names = result.problem.ham_names
    J = result.problem.hamiltonian.jacobian({n: result.values[n] for n in names}, names)
    J = J - J[0]
    return np.sqrt(np.einsum("ij,jk,ik->i", J, covariance[:len(names), :len(names)], J))


def dy_fit(seed):
    """Dy3+ D3h levels with noise of three times the stated sigma."""
    params = {"B20": -250.0, "B40": -300.0, "B60": 350.0, "B66": -450.0}
    h = Hamiltonian(Ion("Dy3+", basis="multiplet"), "D3h")
    scheme = h.solve(params)
    noise = 3 * np.random.default_rng(1000 + seed).normal(0, 1.0, len(scheme))
    data = ds.Levels({scheme.multiplets()[0].label: [{"energy": float(x)}
                                                     for x in scheme.relative + noise]},
                     1.0, offset="multiplet")
    return h, data, list(params), DataFit(h, data, free=list(params)).fit(n_starts=10)


def test_every_solution_and_its_file(several, tmp_path):
    found = predict(several, ["levels", "magnetization"], T=2.0, B=7.0, direction="x")
    path = written(several, tmp_path / "several.json")
    back = predict(path, ["levels", "magnetization"], T=2.0, B=7.0, direction="x")
    assert back.to_dict() == found.to_dict()
    h = several.problem.hamiltonian
    assert {f"solution {i}" for i in range(len(several.solutions))} <= set(found.solutions)
    for i, one in enumerate(several.solutions):
        direct = h.energies(one["params"])
        np.testing.assert_allclose(found["levels"].curves[f"solution {i}"]["values"][:, 0],
                                   direct - direct[0], rtol=1e-9, atol=1e-9)
        assert found["levels"].curves[f"solution {i}"]["lower"] is not None
    # a file of an earlier version: it loads, and says what is missing
    record = json.loads(path.read_text(encoding="utf-8"))
    del record["result"]["band"]
    path.write_text(json.dumps(record), encoding="utf-8")
    old = predict(path, "levels")
    assert any("earlier version" in n and "errors of the other solutions" in n for n in old.notes)
    assert old["levels"].curves["solution 0"]["lower"] is not None
    for i in range(len(several.solutions)):
        name = f"solution {i}"
        np.testing.assert_allclose(old["levels"].curves[name]["values"],
                                   found["levels"].curves[name]["values"], rtol=1e-9, atol=1e-9)
    assert old["levels"].curves["solution 1"]["lower"] is None
    assert "(no error: not kept in this file)" in old.summary()


def test_warnings_of_the_fit_and_scaled_errors():
    """Level noise three times the stated sigma: the fit warns, predict passes it on and widens."""
    *_, result = dy_fit(3)
    assert result.state == "single" and result.chi2 / result.dof > 2 and not result.misfit
    found = predict(result, "levels")
    assert found.warnings == result.warnings and any("chi2/dof" in w for w in found.warnings)
    assert found.summary().startswith(f"Warning: {result.warnings[0]}")
    assert any("uses the scaled errors" in n for n in found.notes)
    linear = ~found["levels"].curves["solution 0"]["from_draws"][:, 0]
    linear[0] = False
    assert linear.sum() >= 3
    sigma = linear_sigma(result, result.covariance) * math.sqrt(result.chi2 / result.dof)
    np.testing.assert_allclose(half(found)[linear, 0], sigma[linear], rtol=0.01)
    assert found.to_dict()["warnings"] == result.warnings


def test_a_misfit_and_a_local_fit(tmp_path):
    h, data, free, result = dy_fit(1)
    assert result.misfit and result.state != "failed"
    found = predict(result, "levels")
    assert any("by more than their errors" in n for n in found.notes)
    assert found.warnings == result.warnings
    assert not any("uses the scaled errors" in n for n in found.notes)     # enlarged already
    linear = ~found["levels"].curves["solution 0"]["from_draws"][:, 0]
    linear[0] = False
    assert linear.any()
    np.testing.assert_allclose(half(found)[linear, 0],
                               linear_sigma(result, result.covariance)[linear], rtol=0.02)
    back = predict(written(result, tmp_path / "misfit.json"), "levels")
    assert back.to_dict() == found.to_dict()
    local = DataFit(h, data, free=free).fit(method="lm", start=dict(result.values))
    assert local.state == "local"
    assert any("did not look for other solutions" in n for n in predict(local).notes)


def test_few_degrees_of_freedom_of_an_estimated_sigma():
    scheme = Hamiltonian(Ion("Er3+", basis="multiplet"), "D2d").solve(ER)
    noise = np.random.default_rng(1).normal(0, 1.0, len(scheme))
    rows = [{"energy": float(e), "irrep": scheme.irreps[i]}
            for i, e in enumerate(scheme.relative + noise)]
    h = Hamiltonian(Ion("Er3+", basis="multiplet"), "D2d")
    result = DataFit(h, ds.Levels({"4I15/2": rows}, offset="multiplet"), free=["B20", "B40", "B44"],
                     params={n: ER[n] for n in ("B60", "B64")}).fit(n_starts=8)
    assert any("degrees of freedom" in n for n in predict(result).notes)


def test_band_at_a_bound_and_its_file(tmp_path):
    result = er_fit(1, bounds={"B64": (30.0, 39.0)})
    assert result.optimality.active == ["B64"] and result.state not in ("open", "failed")
    names = result.problem.ham_names
    J = result.problem.hamiltonian.jacobian({n: result.values[n] for n in ER}, names)
    J = np.column_stack([J, np.ones(len(J))])                 # sigma 1 and the free centre
    covariance = np.linalg.inv(J.T @ J)[:len(names), :len(names)]
    record = result.to_dict()["band"]["solutions"][0]
    assert record["held"] == ["B64"]
    np.testing.assert_allclose(record["covariance"], covariance, rtol=1e-4)
    found = predict(result, "levels")
    assert found["levels"].curves["solution 0"]["lower"] is not None
    assert predict(written(result, tmp_path / "bound.json"), "levels").to_dict() == found.to_dict()


def test_band_at_a_bound_of_a_misfit():
    """Noise three times sigma and a parameter at its bound: (J^T J)^-1 times the factor."""
    h, data, free, result = dy_fit(1)
    value = result.values["B60"]
    held = DataFit(h, data, free=free, bounds={"B60": (value - 100.0, value - 5.0)}).fit(
        n_starts=10)
    assert held.optimality.active == ["B60"] and held.misfit
    J = h.jacobian({n: held.values[n] for n in free}, free)
    J = np.column_stack([J, np.ones(len(J))])
    expected = held.misfit["levels"] * np.linalg.inv(J.T @ J)[:len(free), :len(free)]
    record = held.to_dict()["band"]["solutions"][0]
    np.testing.assert_allclose(record["covariance"], expected, rtol=1e-3)


def test_a_failed_fit_says_why():
    er = Hamiltonian(Ion("Er3+", basis="multiplet"), "D3d")
    result = DataFit(er, ds.Levels([0, 100, 105, 110, 115, 120, 125, 130]), {"B20": 1.0},
                     free=["B20"]).fit()
    assert result.state == "failed"
    found = predict(result, "levels")
    assert found["levels"].curves["solution 0"]["lower"] is None
    assert "(no error: no acceptable fit)" in found.summary()


def test_draws_stay_inside_the_bounds():
    p = problem(D2D)
    p.bounds["B20"] = [390.0, 410.0]
    found = predict(p, "levels", errors={"B20": 200.0}, level=0.95)
    q = found["levels"].curves["solution 0"]
    ends = [p.hamiltonian.energies(p.params() | {"B20": b}) for b in (390.0, 410.0)]
    ends = np.array([e - e[0] for e in ends])
    assert np.all(q["lower"][:, 0] >= ends.min(0) - 1e-6)
    assert np.all(q["upper"][:, 0] <= ends.max(0) + 1e-6)
    assert np.all((q["upper"] - q["lower"])[1:] > 0.8 * np.ptp(ends, axis=0)[1:, None])


def test_ties_of_the_problem(yb):
    tied = parse_problem("ion Yb3+\nbasis multiplet\ngroup D2d\n[parameters]\nB20 400\n"
                         "B40 -800\nB44 -700\nB60 100\nB64 = 2 B60")
    found = predict(tied, "levels", errors={"B60": 30.0})
    direct = tied.hamiltonian.energies(D2D | {"B64": 200.0})
    np.testing.assert_allclose(values(found, "levels")[:, 0], direct - direct[0], atol=1e-8)
    J = tied.hamiltonian.jacobian(D2D | {"B64": 200.0}, ["B60", "B64"]) @ [1.0, 2.0]
    q = found["levels"].curves["solution 0"]
    linear = ~q["from_draws"][:, 0]
    linear[0] = False
    np.testing.assert_allclose(half(found)[linear, 0], 30.0 * np.abs(J - J[0])[linear], rtol=0.01)


# ------------------------------------------------------------------ a site that does not fix x

S4 = {"B20": -200.0, "B40": 350.0, "B44": -900.0, "B60": -650.0, "B64": 40.0, "B64i": 200.0}
S4_FREE = list(S4)


def s4_levels(noise=0.4, seed=3, scatter=1.0):
    scheme = Hamiltonian(Ion("Er3+", basis="multiplet"), "S4").solve(S4)
    rows = scheme.relative + scatter * np.random.default_rng(seed).normal(0, noise, len(scheme))
    return ds.Levels({"4I15/2": [{"energy": float(e)} for e in rows]}, noise, offset="multiplet")


@pytest.fixture(scope="module")
def s4():
    h = Hamiltonian(Ion("Er3+", basis="multiplet"), "S4")
    return h, DataFit(h, s4_levels(), free=S4_FREE).fit(n_starts=12)


def test_a_quantity_off_z_is_a_range_at_s4(s4, tmp_path):
    h, result = s4
    asked = dict(quantities=["levels", "magnetization"], T=2.0, B=[1.0, 7.0],
                 direction=["x", "z"])
    found = predict(result, **asked)
    name = "magnetization x, any direction in the plane"
    assert list(found.quantities) == ["levels", "g", name, "magnetization z"]
    assert found[name].columns == ["2 K smallest", "2 K largest"]
    assert not any("turned" in s for s in found.solutions)
    assert any("unknown: nothing in the data depends on it" in n for n in found.notes)
    phi = np.linspace(0, np.pi / 2, 721)
    for i, B in enumerate((1.0, 7.0)):
        scan = [magnetization(h, result.values, 2.0, B * np.array([c, s, 0])) @ (c, s, 0)
                for c, s in zip(np.cos(phi), np.sin(phi))]
        got = found[name].curves["solution 0"]["values"][i]
        np.testing.assert_allclose(got, [min(scan), max(scan)], rtol=1e-4)
    assert got[1] - got[0] > 0.5
    assert predict(written(result, tmp_path / "s4.json"), **asked).to_dict() == found.to_dict()
    # g of the doublets does not depend on the angle
    table = found["g"].curves["solution 0"]["values"]
    assert found["g"].columns == ["g_x", "g_y", "g_z"]
    np.testing.assert_allclose(table[:, 0], table[:, 1], rtol=1e-8)


def test_a_turn_of_the_axes_changes_nothing_that_is_printed(s4):
    """The fit cannot tell B44, B64, B64i from their negatives (a turn by 45 degrees)."""
    h, result = s4
    start = {n: -v if n in ("B44", "B64", "B64i") else v for n, v in result.values.items()}
    other = DataFit(h, s4_levels(), free=S4_FREE).fit(method="lm", start=start)
    assert other.values["B44"] == pytest.approx(-result.values["B44"], rel=1e-4)
    asked = dict(quantities=["magnetization", "lines", "chi"], T=[2.0, 100.0], B=[1.0, 7.0],
                 direction=["x", (1, 0, 1)])
    one, two = predict(result, **asked), predict(other, **asked)
    assert list(one.quantities) == list(two.quantities)
    for name in one.quantities:
        a, b = one[name].curves["solution 0"], two[name].curves["solution 0"]
        for key in ("values", "lower", "upper"):
            np.testing.assert_allclose(b[key], a[key], rtol=2e-3,
                                       atol=2e-3 * np.nanmax(np.abs(a["values"])))


def m_along(h, params, axis, fields, sigma, name="m"):
    """M(B) along an axis ("x", "z" or three numbers), without noise."""
    n = np.array({"x": (1.0, 0, 0), "z": (0, 0, 1.0)}[axis] if isinstance(axis, str) else axis)
    M = [magnetization(h, params, 2.0, B * n) @ n for B in fields]
    return ds.Magnetization(fields, M, 2.0, direction=axis, sigma=sigma, name=name)


@pytest.mark.parametrize("axis, with_B44i, sigma, fixed, words", [
    (None, False, 0.02, False, "nothing in the data depends on it"),
    (None, True, 0.02, False, "nothing in the data depends on it"),
    ("z", True, 0.02, False, "nothing in the data depends on it"),
    ("x", False, 0.02, False, "assuming x to be the axis for which B44i is zero; free it"),
    ("x", True, 0.02, False, "turned by"),
    ("x", True, 4.0, False, "the data do not determine it"),
])
def test_what_fixes_x(s4, axis, with_B44i, sigma, fixed, words):
    """Only a fit that determined the angle fixes x."""
    h, _ = s4
    data = [s4_levels()]
    if axis:
        data.append(m_along(h, S4, axis, [1.0, 3.0, 5.0, 7.0], sigma))
    fit = DataFit(h, data, free=S4_FREE + ["B44i"] * with_B44i).fit(n_starts=12)
    band = fit.to_dict()["band"]
    assert band["x_fixed"] is fixed
    assert words in band["x_why"] and (not words) is (not band["x_why"])
    found = predict(fit, "magnetization", T=2.0, B=7.0, direction="x")
    assert any("any direction" in name for name in found.quantities) is not fixed
    if not fixed:
        assert any(words in note for note in found.notes)


def test_an_extremum_does_not_pass_for_a_fixed_axis(s4):
    """M along x of these parameters is at a maximum over the angle: there the covariance calls the
    angle known where a profile finds other angles as good."""
    h, _ = s4
    data = [s4_levels(), m_along(h, S4, "x", [1.0, 3.0, 5.0, 7.0], 0.02)]
    fit = DataFit(h, data, free=[*S4_FREE, "B44i"]).fit(n_starts=12)
    assert fit.state == "single"
    band = fit.to_dict()["band"]
    assert not band["x_fixed"]
    assert "the errors of the fit give it to +-" in band["x_why"]
    assert "with the crystal field turned by" in band["x_why"]
    found = predict(fit, "magnetization", T=2.0, B=[1.0, 3.0, 5.0, 7.0], direction="x",
                    level=0.95)
    (table,) = found.quantities.values()
    curve = table.curves["solution 0"]
    assert "any direction" in table.name
    assert np.all(curve["lower"][:, 0] <= data[1].y) and np.all(data[1].y <= curve["upper"][:, -1])


def two_directions(h):
    second = (math.cos(math.radians(22.5)), math.sin(math.radians(22.5)), 0.0)
    fields = [1.0, 3.0, 5.0, 7.0]
    return [s4_levels(scatter=0), m_along(h, S4, "x", fields, 0.05),
            m_along(h, S4, second, fields, 0.05, name="m2")]


def test_two_directions_fix_x(s4, monkeypatch):
    h, _ = s4
    fit = DataFit(h, two_directions(h), free=[*S4_FREE, "B44i"]).fit(n_starts=12)
    band = fit.to_dict()["band"]
    assert band["x_fixed"] and not band["x_why"]
    found = predict(fit, "magnetization", T=2.0, B=7.0, direction="x")
    assert list(found.quantities) == ["magnetization x"]
    # a check that cannot be finished does not pass
    monkeypatch.setattr(sys.modules["starkfield.fit.data"], "_PROFILE_SECONDS", -1.0)
    del fit._profile
    band = fit.to_dict()["band"]
    assert not band["x_fixed"] and "could not be finished (it took too long)" in band["x_why"]


def test_the_time_limit_holds_inside_a_fit_and_its_end_is_kept(s4, monkeypatch):
    h, _ = s4
    module = sys.modules["starkfield.fit.data"]
    fit = DataFit(h, two_directions(h), free=[*S4_FREE, "B44i"]).fit(n_starts=12)
    now, calls, solve = [0.0], [], module.least_squares
    monkeypatch.setattr(module.time, "monotonic", lambda: now[0])

    def slow(fun, *args, **kwargs):
        now[0] = 1e9                            # the time is up as the first fit begins
        return solve(lambda y: (calls.append(1), fun(y))[1], *args, **kwargs)

    monkeypatch.setattr(module, "least_squares", slow)
    why = fit.to_dict()["band"]["x_why"]
    assert len(calls) == 1                      # stopped there, not at the end of the fit
    assert "could not be finished (it took too long)" in why
    assert "does not say that the data leave it open" in why
    assert fit.to_dict()["band"]["x_why"] == why and len(calls) == 1         # not done again


def test_max_seconds_limits_the_check_of_x_after_the_fit(s4, monkeypatch):
    """The check of the angle about z gets what the fit left of max_seconds, not 120 s of its
    own: here its first refit takes 100 s of a clock that only it moves."""
    h, _ = s4
    module = sys.modules["starkfield.fit.data"]
    fit = DataFit(h, two_directions(h), free=[*S4_FREE, "B44i"]).fit(n_starts=12,
                                                                     max_seconds=3600.0)
    assert 3000 < fit.check_seconds <= 3600             # what the fit left of the hour
    now, jump, solve = [0.0], [100.0], module.least_squares
    monkeypatch.setattr(module.time, "monotonic", lambda: now[0])

    def slow(*args, **kwargs):
        now[0] = max(now[0], jump[0])
        return solve(*args, **kwargs)

    monkeypatch.setattr(module, "least_squares", slow)
    fit.check_seconds = 50.0                            # as if the fit had left 50 s
    band = fit.to_dict()["band"]
    assert not band["x_fixed"] and "could not be finished (it took too long)" in band["x_why"]
    del fit._profile
    now[0], fit.check_seconds = 0.0, None               # a fit without max_seconds: 120 s
    assert fit.to_dict()["band"]["x_fixed"]
    del fit._profile
    now[0], jump[0], fit.check_seconds = 0.0, 500.0, 1000.0             # never more than 120 s
    assert "it took too long" in fit.to_dict()["band"]["x_why"]


def test_the_check_of_x_gets_at_least_five_seconds(s4):
    h, _ = s4
    start = {n: 1.001 * v for n, v in S4.items()}
    fit = DataFit(h, two_directions(h), start, free=[*S4_FREE, "B44i"]).fit(n_starts=1,
                                                                            max_seconds=0.01)
    assert fit.check_seconds == 5.0
    assert fit.solution(0).check_seconds == 5.0


@pytest.mark.parametrize("held", [True, False])
def test_a_better_fit_at_a_turned_angle_is_said(s4, monkeypatch, held):
    """The point handed in is not a minimum (B20 5 % off), so fits at turned angles end below it:
    those with the angle held, and if these are made to stay where they start, the free ones."""
    h, _ = s4
    module = sys.modules["starkfield.fit.data"]
    fit = DataFit(h, two_directions(h), free=[*S4_FREE, "B44i"]).fit(n_starts=12)
    x = fit.x.copy()
    x[fit.problem.ham_names.index("B20")] *= 1.05
    if not held:
        monkeypatch.setattr(module, "least_squares",
                            lambda fun, y, *args, **kwargs: SimpleNamespace(x=y, status=1))
    solution = {"scale": 1.0, "covariance": np.eye(len(x)), "equivalents": []}
    found = module._x_profile(fit, [solution], [(x, fit.match, fit.misfit)], [np.eye(1)])
    assert found.startswith("a better fit than any listed was found at a turned angle (")
    assert "fit again with more starts" in found
    monkeypatch.setattr(module, "_x_profile", lambda *_: found)
    why = fit.to_dict()["band"]["x_why"]
    assert why.endswith(found) and "could not be finished" not in why


def test_powder_data_are_left_out_of_the_scan(s4, monkeypatch):
    """A turn of the field cannot change a powder average, so the scan does not calculate it."""
    h, _ = s4
    module = sys.modules["starkfield.fit.data"]
    fields = [1.0, 4.0, 7.0]
    powder = ds.Magnetization(fields, [powder_magnetization(h, S4, 2.0, B) for B in fields], 2.0,
                              sigma=0.05, name="p")
    problem = DataFit(h, [*two_directions(h), powder], free=[*S4_FREE, "B44i"]).problem
    x = np.array([S4.get(n, 0.0) for n in problem.ham_names])
    match, z = problem.match(x), np.array([0.0, 0, 1])
    part, before = problem.slices()["p"], problem.residual(x, match)
    for degrees in (7.0, 22.5):
        turned = module._turned(problem, x, rotation_matrix(z, math.radians(degrees)))
        after = problem.residual(turned, match)
        np.testing.assert_allclose(after[part], before[part], rtol=0, atol=0.01)
    named = dict(zip(problem.ham_names, turned))
    assert abs(named["B44"]) < 1e-6 and abs(named["B44i"]) == pytest.approx(900)    # 4 x 22.5
    names, solve = [], type(problem).solved
    monkeypatch.setattr(type(problem), "solved",
                        lambda self, x, s: (names.append(s.name), solve(self, x, s))[1])
    module._scan(problem, x, z, True, match, np.ones(len(before)), np.arange(0.0, 90.0, 5.0))
    assert set(names) == {"m", "m2"}


@pytest.mark.slow
def test_a_refit_is_not_cut_short():
    """C1, M along six directions: the fits at turned angles need more than 100 evaluations."""
    true = {"B20": -150.0, "B21": 60.0, "B21i": -40.0, "B22": 120.0, "B22i": 30.0, "B40": -400.0,
            "B41": 80.0, "B42": 300.0, "B42i": 200.0, "B43": -90.0, "B43i": 60.0, "B44": 500.0,
            "B44i": -150.0}
    free = [*true, "B41i"]
    h = Hamiltonian(Ion("Er3+", basis="multiplet"), "C1")
    rng = np.random.default_rng(7100)
    axis = rng.normal(size=3)
    angle = math.radians(rng.uniform(0, 360))
    turned = rotate(true, rotation_matrix(axis / np.linalg.norm(axis), angle))
    rows = h.solve(true).relative
    data = [ds.Levels([float(e) for e in rows + rng.normal(0, 0.4, len(rows))], 0.4,
                      offset="common")]
    B, T = np.tile([1.0, 3.0, 5.0, 7.0], 2), np.repeat([2.0, 10.0], 4)
    for i, d in enumerate([(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1)]):
        d = np.array(d, float) / np.linalg.norm(d)
        M = np.array([magnetization(h, turned, t, b * d) @ d for b, t in zip(B, T)])
        data.append(ds.Magnetization(B, M + rng.normal(0, 0.03, len(M)), T, 0.03, direction=d,
                                     name=f"m{i}"))
    start = {n: 1.01 * turned.get(n, 0.0) + 1 for n in free}
    band = DataFit(h, data, start, free=free).fit("lm").to_dict()["band"]
    assert band["x_fixed"] and not band["x_why"]


@pytest.mark.parametrize("with_B44i", [False, True])
@pytest.mark.parametrize("sigma", [0.05, 0.5, 4.0])
def test_weak_data_along_x_do_not_give_two_narrow_curves(s4, sigma, with_B44i):
    """The data were made with the a axis 22.5 degrees from where B44i = 0 puts x. Whatever the
    weight of M along x, the true curve lies in what is shown (no scatter, so that only the angle
    is in question)."""
    h, _ = s4
    turned = rotate(S4, rotation_matrix((0, 0, 1), math.radians(22.5)))
    data = m_along(h, turned, "x", [1.0, 4.0, 7.0], sigma)
    fit = DataFit(h, [s4_levels(scatter=0), data], free=S4_FREE + ["B44i"] * with_B44i).fit(
        n_starts=12)
    found = predict(fit, "magnetization", T=2.0, B=[1.0, 4.0, 7.0], direction="x", level=0.95)
    (table,) = found.quantities.values()
    curve = table.curves["solution 0"]
    banded = curve["lower"] is not None            # without a band the ends themselves
    said = "each with its band" if banded else "the errors of the parameters are not in them"
    if sigma == 0.05 and not with_B44i:          # the held angle and the data disagree
        assert fit.misfit
        assert any("may come from exactly that" in n for n in found.notes)
    assert sum(said in n for n in found.notes) == 1
    assert not (with_B44i and sigma == 0.5 and banded)      # an open fit: the range alone
    low, high = curve["lower" if banded else "values"], curve["upper" if banded else "values"]
    slack = 0.01 * (high[:, -1] - low[:, 0]) + 1e-6
    assert np.all(low[:, 0] <= data.y + slack)
    assert np.all(data.y <= high[:, -1] + slack)


def test_a_narrow_second_minimum_is_found():
    """M along x takes the same value at a second angle, in a minimum too narrow for steps of 10
    degrees (levels and M along x with noise, the a axis at a random angle; this case gave x
    "fixed" at one of the two angles)."""
    h = Hamiltonian(Ion("Er3+", basis="multiplet"), "S4")
    rng = np.random.default_rng(7008)
    true = rotate(S4, rotation_matrix((0, 0, 1), math.radians(rng.uniform(0, 90))))
    rows = h.solve(S4).relative
    levels = ds.Levels([float(e) for e in rows + rng.normal(0, 0.4, len(rows))], 0.4,
                       offset="common")
    B, T = np.tile([1.0, 3.0, 5.0, 7.0], 2), np.repeat([2.0, 10.0], 4)
    M = np.array([magnetization(h, true, t, b * np.array([1.0, 0, 0]))[0] for b, t in zip(B, T)])
    data = ds.Magnetization(B, M + rng.normal(0, 0.05, len(M)), T, 0.05, direction="x", name="m")
    band = DataFit(h, [levels, data], free=[*S4_FREE, "B44i"]).fit().to_dict()["band"]
    assert not band["x_fixed"]
    assert "matched as well with the crystal field turned by" in band["x_why"]


def test_one_solution_without_a_band_is_named(s4, monkeypatch):
    h, result = s4
    module = sys.modules["starkfield.predict"]
    source = module._from_record(result.to_dict(), result.problem)
    source.solutions.append(replace(source.solutions[0], name="solution 1", covariance=None,
                                    why="at a bound"))
    monkeypatch.setattr(module, "_source", lambda *_: source)
    found = predict(result, "magnetization", T=2.0, B=7.0, direction="x")
    (note,) = [n for n in found.notes if n.startswith("Directions:")]
    assert "each with its band, except for solution 1, which has none" in note
    assert "there the smallest and the largest value differ by that angle alone" in note


C2 = {"B20": 250, "B22": 120, "B40": 90, "B42": -60, "B44": 80, "B60": 20, "B62": 15,
      "B64": -25, "B66": 10, "B42i": 30, "B62i": -12}
C1 = C2 | {"B21": 70, "B21i": -40, "B22i": 33, "B41": 45, "B43": 25, "B63i": 12}


@pytest.mark.parametrize("group, params, turns", [("C2", C2, (np.array([0.0, 0, 1]), 2)),
                                                  ("C1", C1, (None, 1))])
def test_the_ends_of_a_range_against_a_fine_scan(monkeypatch, group, params, turns):
    """The smallest and largest values that are shown come within 1 % of the range of what 2000
    directions give."""
    module = sys.modules["starkfield.predict"]
    p = problem(params, ion="Er3+", group=group)
    source = module._from_problem(p, {})
    monkeypatch.setattr(module, "_source", lambda *_: source)
    if turns[0] is None:
        z = (np.arange(2000) + 0.5) / 2000
        phi = np.arange(2000) * np.pi * (3 - 5**0.5)
        scan = np.stack([np.sqrt(1 - z**2) * np.cos(phi), np.sqrt(1 - z**2) * np.sin(phi), z], 1)
    else:
        phi = np.linspace(0, np.pi, 2000, endpoint=False)
        scan = np.stack([np.cos(phi), np.sin(phi), 0 * phi], 1)
    for quantity, asked in (("magnetization", {"T": [2.0, 20.0], "B": [1.0, 7.0, 20.0]}),
                            ("lines", {"B": [0.5, 3.0, 10.0], "window": (0, 60)}),
                            ("chi", {"T": [2.0, 30.0], "field": 5.0}),
                            ("chi", {"T": [2.0, 30.0]}),
                            ("neutron", {"T": 10.0, "resolution": 1.0, "window": (0, 20)})):
        source.turns = turns
        (shown,) = predict(p, quantity, direction="x", **asked).quantities.values()
        assert "any direction" in shown.name
        source.turns = None
        full = predict(p, quantity, direction=[tuple(d) for d in scan], **asked)
        truth = np.array([q.curves["solution 0"]["values"] for q in full.quantities.values()])
        low, high = truth.min(axis=0), truth.max(axis=0)
        got = shown.curves["solution 0"]["values"]
        if quantity == "neutron":                   # its points follow the lines of each angle
            grid = next(iter(full.quantities.values())).axis
            assert np.array_equal(grid, shown.axis)
        slack = 0.01 * np.maximum(high - low, 0.01 * (high - low).max(axis=0))
        assert np.all(got[:, 0::2] <= low + slack), quantity
        assert np.all(got[:, 1::2] >= high - slack), quantity


def test_what_the_notes_say(s4):
    h, result = s4
    notes = predict(result, "chi", T=2.0).notes
    assert any("rests on the errors stated or estimated for the data" in n for n in notes)
    free = problem(D2D, group=None)
    asked = dict(T=2.0, resolution=0.2, window=(0, 90), errors={"B20": 20.0})
    notes = predict(free, "neutron", **asked).notes
    assert any("give the point group" in n for n in notes)
    assert any("rests on the errors given" in n for n in notes)
    assert any("move the line at" in n for n in notes)
    wide = predict(free, "neutron", **(asked | {"resolution": 60.0})).notes
    assert not any("move the line" in n for n in wide)


def test_the_plane_of_rotation_at_s4_is_a_range(s4):
    h, result = s4
    found = predict(result, "epr", T=2.0, frequency=95.0, b_max=8.0, plane=("x", "y"),
                    angles=[0.0, 30.0], level=0.95)
    (table,) = found.quantities.values()
    assert table.name == "epr, any direction in the plane"
    values = table.curves["solution 0"]["values"]
    np.testing.assert_allclose(values[0], values[1], rtol=1e-6, equal_nan=True)
    assert np.all(np.nan_to_num(values[:, 1::2] - values[:, 0::2]) >= 0)
    lower = table.curves["solution 0"]["lower"]
    assert np.isfinite(lower).any()
    (note,) = [n for n in found.notes if n.startswith("epr:")]
    assert "a narrow range of angles may be missing" in note
    assert "Not shown although there at many angles" in note
    assert "10 %" not in note                     # every line shown is there at every angle


def test_a_set_at_s4_and_a_monoclinic_site():
    p = problem(S4, ion="Er3+", group="S4")
    found = predict(p, "magnetization", T=2.0, B=7.0, direction="x")
    assert list(found.quantities) == ["magnetization x"]
    assert any("x is that of the parameter set" in n for n in found.notes)
    scheme = Hamiltonian(Ion("Yb3+", basis="multiplet"), "C2").solve(D2D)
    h = Hamiltonian(Ion("Yb3+", basis="multiplet"), "C2")
    result = DataFit(h, ds.Levels(list(scheme.relative), 1.0), free=["B20", "B40"],
                     params={n: v for n, v in D2D.items() if n not in ("B20", "B40")}).fit(
        n_starts=4)
    band = result.to_dict()["band"]     # held values give no axes: the levels say nothing of them
    assert not band["x_fixed"] and "nothing in the data" in band["x_why"]
    result = DataFit(h, ds.Levels(list(scheme.relative), 1.0),
                     free=["B20", "B22", "B40", "B44"]).fit(n_starts=4)
    found = predict(result, "levels", level=0.95)
    assert found["g"].columns == ["g_z", "g_perp1", "g_perp2"]
    with pytest.raises(ValueError, match="a axis is not known"):
        predict(result, "absorption", T=4.0, window=(100, 400), resolution=5.0, pol="sigma")


# ------------------------------------------------------------------------------ reasons and limits

def test_a_missing_band_says_why(yb, tmp_path):
    found = predict(yb[0], ["levels", "chi"], T=[2.0, 20.0])

    assert "(no error: none given)" in found.summary()
    found.to_csv(tmp_path)
    rows = (tmp_path / "chi_powder.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0].endswith("solution 0: no error") and rows[1].endswith(",none given")
    exact = predict(yb[0], "levels", errors={"B20": 0.0})
    assert "+- 0" in exact.summary() and "no error" not in exact.summary()


@pytest.mark.parametrize("quantities, conditions, words", [
    ("neutron", {"T": np.linspace(1, 300, 100000), "resolution": 1.0}, "too many"),
    ("magnetization", {"T": np.arange(1, 1001.0), "B": np.arange(20000.0)}, "more than 1e"),
    ("chi", {"T": np.linspace(1, 300, 100000), "draws": 5000, "errors": {"B20": 1.0}},
     "too much memory"),
    ("neutron", {"T": 2, "resolution": 1, "Ei": 40, "Q": 30, "window": (1, 38)},
     "cannot be reached"),
    ("neutron", {"T": 2, "resolution": 1, "Ei": 40, "Q": 0.1, "window": (20, 38)},
     "cannot be reached"),
    (None, {}, "the quantities are names"),
    ([3, "levels"], {}, "unknown quantity 3"),
    ("absorption", {"T": 2, "window": (1, 500), "resolution": 5, "intensity": 3},
     "intensity parameters are names with values"),
    ("epr", {"T": 5, "frequency": 9.7, "plane": 5}, "given by two axes"),
])
def test_limits_and_wrong_types(yb, quantities, conditions, words):
    with pytest.raises(ValueError, match=words):
        predict(yb[0], quantities, **conditions)


# ------------------------------------------------------------------------------ output and errors

def test_output(yb, tmp_path):
    p = yb[0]
    found = predict(p, ["levels", "chiT", "lines"], T=[2, 300], B=[0, 5], direction="z",
                    errors={"B40": 8.0})
    record = json.loads(json.dumps(found.to_dict()))
    assert set(record["quantities"]) == {"levels", "g", "chiT z", "lines z"}
    paths = found.to_csv(tmp_path / "out")
    assert sorted(x.name for x in paths) == ["chiT_z.csv", "g.csv", "levels.csv", "lines_z.csv",
                                             "notes.txt"]
    rows = (tmp_path / "out" / "chiT_z.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0].startswith("T (K),solution 0: chiT (emu K/mol),solution 0: chiT lower")
    assert float(rows[1].split(",")[1]) == values(found, "chiT z")[0, 0] and len(rows) == 3
    with pytest.raises(FileExistsError):
        found.to_csv(tmp_path / "out")
    found.to_csv(tmp_path / "out", overwrite=True)
    text = found.summary()
    assert "+-" in text and "g_z" in text and "Not in the model" in text and "68.3 %" in text


def test_plot(yb):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    found = predict(yb[0], ["levels", "magnetization"], T=[2, 20], B=[0, 1, 3], direction="z",
                    errors={"B40": 8.0})
    figure = found.plot()
    assert len(figure.axes) == 3
    figure.canvas.draw()


def test_temperature_of_the_problem_file():
    p = problem(D2D, extra="temperature 4")
    found = predict(p, "magnetization", B=1.0, direction="z")
    assert found["magnetization z"].columns == ["4 K"]
    assert any("temperature of the problem file" in n for n in found.notes)


@pytest.mark.parametrize("quantities, conditions, words", [
    ("moment", {}, "unknown quantity 'moment'; known are levels, magnetization"),
    ([], {}, "at least one quantity"),
    ("chi", {}, "chi needs temperatures"),
    ("chi", {"T": 0}, "must be above 0; got 0"),
    ("chi", {"T": [2, -1]}, "must be above 0"),
    ("chi", {"T": "two"}, "must be numbers"),
    ("magnetization", {"T": 2}, "needs field values"),
    ("levels", {"T": 2}, "only used for"),
    ("lines", {"B": [1]}, "direction of the field"),
    ("lines", {"B": [1], "direction": (0, 0, 0)}, "no length"),
    ("lines", {"B": [1], "direction": "w"}, "not x, y, z or three numbers"),
    ("lines", {"B": [1], "direction": "z", "window": (5, 2)}, "low then high"),
    ("lines", {"B": [1], "direction": "z", "window": (20000, 30000)}, "no line"),
    ("lines", {"B": [1], "direction": "z", "unit": "eVv"}, "unit"),
    ("neutron", {"T": 5, "resolution": 1, "window": (500, 600)}, "no line of the neutron"),
    ("neutron", {"T": 5, "resolution": 1, "Ei": 20, "window": (0, 30)}, "incident energy"),
    ("neutron", {"T": 5, "resolution": -1}, "resolution must be above 0"),
    ("absorption", {"T": 5, "resolution": 1}, "needs the energy window"),
    ("epr", {"T": 5, "frequency": 9.7}, "either a plane"),
    ("epr", {"T": 5, "frequency": 9.7, "plane": ("z", "z")}, "parallel"),
    ("epr", {"T": [5, 6], "frequency": 9.7, "plane": ("z", "x")}, "one temperature"),
    ("epr", {"T": 5, "frequency": 9000, "direction": "z"}, "no resonance"),
    ("levels", {"level": 68}, "fraction below 1"),
    ("levels", {"draws": 3}, "at least 20"),
    ("levels", {"seed": -1}, "seed"),
    ("levels", {"errors": {"B22": 1.0}}, "parameters that have a value"),
    ("levels", {"errors": {"B20": -1.0}}, "at least 0"),
])
def test_wrong_input(yb, quantities, conditions, words):
    with pytest.raises(ValueError, match=words):
        predict(yb[0], quantities, **conditions)


def test_wrong_source(yb, single, tmp_path):
    with pytest.raises(ValueError, match="needs a problem"):
        predict(object())
    with pytest.raises(ValueError, match="free-ion"):
        predict(problem(D2D, basis="full"))
    with pytest.raises(ValueError, match="no value"):
        predict(problem({"B20": "free", "B40": 1.0}))
    with pytest.raises(ValueError, match="its own errors"):
        predict(single, errors={"B20": 1.0})
    path = tmp_path / "bad.json"
    path.write_text('{"format": "starkfield-result", "version": 1, "result": {"state": "single"}}',
                    encoding="utf-8")
    with pytest.raises(ValueError):
        predict(path)
    with pytest.raises(OSError):
        predict(tmp_path / "missing.txt")


def test_names():
    assert list(QUANTITIES) == ["levels", "magnetization", "chi", "chiT", "inverse_chi",
                                "heat_capacity", "neutron", "absorption", "emission", "lines",
                                "epr"]


# ------------------------------------------------------------------------------ the command line

def test_command(tmp_path, capsys):
    path = tmp_path / "yb.txt"
    path.write_text("ion Yb3+\nbasis multiplet\ngroup D2d\n[parameters]\nB20 400\nB40 -800\n",
                    encoding="utf-8")
    out = tmp_path / "out"
    run = ["predict", str(path), "--quantity", "levels", "--quantity", "magnetization", "--T",
           "2,10", "--B", "0:7:3.5", "--direction", "z", "--error", "B20=4", "-o", str(out)]
    assert cli.main(run) == 0
    text = capsys.readouterr().out
    assert "g_z" in text and "written:" in text
    rows = (out / "magnetization_z.csv").read_text(encoding="utf-8").splitlines()
    assert [float(r.split(",")[0]) for r in rows[1:]] == [0.0, 3.5, 7.0]
    assert cli.main(run) == 1 and "exists" in capsys.readouterr().err.lower()
    assert cli.main([*run, "--overwrite"]) == 0
    capsys.readouterr()
    assert cli.main(["predict", str(path), "--json"]) == 0
    assert "levels" in json.loads(capsys.readouterr().out)["quantities"]
    for wrong, words in ((["--quantity", "moment"], "unknown quantity"),
                         (["--quantity", "chi", "--T", "10:2:1"], "goes nowhere"),
                         (["--quantity", "chi", "--T", "2;3"], "cannot read")):
        assert cli.main(["predict", str(path), *wrong]) == 1
        err = capsys.readouterr().err
        assert words in err and "Traceback" not in err


def test_command_on_a_fit_result(tmp_path, capsys):
    path = tmp_path / "yb.txt"
    path.write_text("ion Yb3+\nbasis multiplet\ngroup D2d\n[parameters]\nB20 400 free\n"
                    "B40 -800\n[levels]\n2F7/2: 0 107 219 276\n", encoding="utf-8")
    fit = tmp_path / "fit.json"
    # exit 1: the model misses these levels, so the claim says "not determined"
    assert cli.main(["fit", str(path), "--out", str(fit), "--json"]) == 1
    capsys.readouterr()
    assert cli.main(["predict", str(fit), "--quantity", "chiT", "--T", "2:6:2"]) == 0
    assert "chiT powder: 3 values" in capsys.readouterr().out


# ------------------------------------------------------------------------------ the page

@pytest.mark.slow
def test_tutorial():                       # about 35 s: two fits of the levels and 364-state draws
    with workplace():
        for shown, now in run_page("tutorial_predict"):
            if shown:
                assert_same(shown, now)


# ------------------------------------------------------------------------------ coverage

@pytest.mark.slow
def test_coverage_of_the_bands():
    """Levels of Er3+ with noise, fit, predict M along x and z: share of truths in the 95 % band.
    (The table of 60 seeds, with Yb3+ neutron data and estimated errors, is in the report.)"""
    truth_h = Hamiltonian(Ion("Er3+", basis="multiplet"), "D2d")
    fields = np.array([1.0, 7.0])
    inside, total = 0, 0
    for seed in range(30):
        result = er_fit(100 + seed)
        if result.state != "single" or result.misfit:
            continue
        found = predict(result, "magnetization", T=2.0, B=fields, direction=["x", "z"],
                        level=0.95)
        turned = np.sign(result.values["B44"]) != np.sign(ER["B44"])
        solution = found.solutions[1 if turned else 0]
        for axis, n in (("x", (1, 0, 0)), ("z", (0, 0, 1))):
            truth = magnetization(truth_h, ER, 2.0, fields[:, None] * n) @ n
            c = found[f"magnetization {axis}"].curves[solution]
            inside += int(np.sum((c["lower"][:, 0] <= truth) & (truth <= c["upper"][:, 0])))
            total += 2
    assert total >= 60 and inside >= 0.85 * total, (inside, total)


def test_a_long_prediction_is_announced(yb, monkeypatch, caplog):
    module = sys.modules["starkfield.predict"]
    clock = iter(range(0, 10**6, 100))                  # every look at the clock: 100 s on
    monkeypatch.setattr(module.time, "perf_counter", lambda: next(clock))
    predict(yb[0], "chi", T=2.0, errors={"B20": 1.0})
    assert "the bands will take about" in caplog.text and "fewer draws" in caplog.text


def test_the_profile_without_a_point_group():
    """Three angles. Levels say nothing of them, which the profile finds about one of its axes."""
    h = Hamiltonian(Ion("Er3+", basis="multiplet"))
    problem = DataFit(h, ds.Levels(list(h.solve(C1).relative), 0.5)).problem
    x = np.array([C1.get(n, 0.0) for n in problem.ham_names])
    result = type("Fitted", (), {"problem": problem})()
    solution = {"scale": 1.0, "covariance": np.eye(len(x)), "equivalents": []}
    found = sys.modules["starkfield.fit.data"]._x_profile(
        result, [solution], [(x, problem.match(x), {})], [np.eye(3)])
    assert "turned by +10 degrees about one axis" in found


# ------------------------------------------------------------------------------ several solutions

def test_a_powder_curve_of_every_solution_has_its_own_grid(monkeypatch):
    """Dy3+ with three different easy axes. Each curve must be the one that its
    parameters give alone; one grid for all made the heat capacity in a field wrong by 9 and 30 %."""
    module = sys.modules["starkfield.predict"]
    given = [problem({"B20": b20, "B22": b22, "B40": 30.0}, ion="Dy3+", group="D2h")
             for b20, b22 in ((-300.0, 350.0), (300.0, 350.0), (900.0, -300.0))]
    asked = dict(quantities=["heat_capacity", "magnetization", "chi"], T=2.0, B=[2.0, 7.0],
                 field=2.0)
    alone = [predict(p, **asked) for p in given]
    sources = [module._source(p, None) for p in given]
    for i, one in enumerate(sources):
        one.solutions[0].name = f"solution {i}"
    monkeypatch.setattr(module, "_source", lambda *_: replace(
        sources[0], solutions=[one.solutions[0] for one in sources]))
    together = predict(given[0], **asked)
    for name in together.quantities:
        assert name.endswith("powder")
        for i, one in enumerate(alone):
            np.testing.assert_allclose(values(together, name, solution=f"solution {i}"),
                                       values(one, name), rtol=1e-12)


@pytest.mark.parametrize("group", ["S4", "C2", "C3"])
@pytest.mark.parametrize("pol", ["isotropic", "sigma"])
def test_an_optical_spectrum_at_a_site_with_an_open_axis(group, pol):
    """The check of the angle of x runs after every such fit; it stopped with an AttributeError."""
    field = {"S4": {"B44": -900.0}, "C2": {"B22": 150.0, "B44": -900.0}, "C3": {"B43": 700.0}}
    p = problem({"B20": 200.0, "B40": -600.0} | field[group], basis="full", group=group,
                extra="free_ion LiYF4")
    h, params = p.hamiltonian, p.params()
    E = h.solve(params).relative
    x = np.linspace(E[4] - 300, E[6] + 200, 120)
    signal = sum(np.exp(-((x - e) / 40) ** 2) for e in E[4:])
    A = {name: 1e-10 for name in list(intensity_basis(group).values())[0]}
    data = [ds.OpticalSpectrum(x, signal, 20.0, 0.05, pol=pol, A=A, fwhm=60.0),
            ds.Levels(E[:4], 1.0)]
    result = DataFit(h, data, params, free=["B20", "B40"]).fit("lm")
    record = result.to_dict()
    assert record["state"] and "band" in record
    assert predict(result, "levels").solutions


# ------------------------------------------------------------------------------ the refractive index

def test_refractive_index_and_local_field(yb_full):
    """In a host of index n the magnetic-dipole lines of isotropic light go as n in absorption and
    n^3 in emission, the electric-dipole part as L^2/n and n L^2."""
    p = yb_full[0]                                    # D3d: magnetic dipole only
    n = 1.8
    for quantity, power, more in (("absorption", 1, {}), ("emission", 3, {"upper": "2F5/2"})):
        keywords = dict(T=50.0, window=(9000, 11500), resolution=5.0, **more)
        one = predict(p, quantity, **keywords)
        other = predict(p, quantity, n=n, **keywords)
        a = one[quantity].curves["solution 0"]["values"]
        b = other[quantity].curves["solution 0"]["values"]
        assert a.max() > 0
        same(b, a * n**power)
        assert any("refractive index 1.8, no vibronic" in t for t in other.notes)
        assert any("refractive index 1, " in t for t in one.notes)

    p = problem(D2D, basis="full", extra="free_ion LaF3")          # D2d: both dipoles
    A = {name: 1e-10 for name in intensity_basis("D2d")["A232i"]}
    scheme = p.hamiltonian.solve(p.params())
    for local, L in (("virtual", (n**2 + 2) / 3), ("empty", 3 * n**2 / (2 * n**2 + 1)),
                     ("none", 1.0)):
        for quantity, powers, more, run in (
                ("absorption", (-1, 1), {}, absorption_spectrum),
                ("emission", (1, 3), {"upper": "2F5/2"}, emission_spectrum)):
            keywords = dict(T=50.0, window=(9000, 11500), resolution=5.0, **more)
            whole = predict(p, quantity, intensity=A, n=n, local=local, **keywords)
            assert any(f"refractive index 1.8, local field {local} (factor" in t
                       for t in whole.notes)
            q = whole[quantity]
            lines = dict(initial=(np.linalg.eigvalsh(p.hamiltonian.matrix(p.params()))
                                  - scheme.energies[0] > 5000)) if more else {}
            both, md = (run(Transitions(scheme, A=a, group=p.hamiltonian.group if a else None),
                            q.axis, 50.0, 5.0, **lines) for a in (A, None))
            electric = both - md
            assert electric.max() > 0.01 * md.max() > 0
            np.testing.assert_allclose(
                q.curves["solution 0"]["values"][:, 0],
                electric * n**powers[0] * L**2 + md * n**powers[1], rtol=0,
                atol=1e-9 * q.curves["solution 0"]["values"].max())


def test_refractive_index_of_polarised_light(yb_full):
    p, h, params = yb_full
    q = predict(p, "absorption", T=4.0, window=(9800, 11500), resolution=5.0, pol="sigma",
                n=1.79)["absorption"]
    direct = absorption_spectrum(Transitions(h.solve(params)), q.axis, 4.0, 5.0, pol="sigma",
                                 k=None, n=1.79)
    same(q.curves["solution 0"]["values"][:, 0], direct)


@pytest.mark.parametrize("wrong, words", [
    (dict(n=0), "refractive index"), (dict(n=-1.5), "refractive index"),
    (dict(n=np.nan), "refractive index"), (dict(n=[1.5, 1.6]), "refractive index"),
    (dict(n="glass"), "refractive index"), (dict(n=None), "refractive index"),
    (dict(local="lorentz"), "local field must be")])
def test_wrong_refractive_index(yb_full, wrong, words):
    with pytest.raises(ValueError, match=words):
        predict(yb_full[0], "absorption", T=4.0, window=(9800, 11500), resolution=5.0, **wrong)


@pytest.mark.parametrize("given", [dict(n=1.5), dict(local="empty")])
def test_refractive_index_without_optical_quantity(yb, given):
    with pytest.raises(ValueError, match="only used for absorption, emission"):
        predict(yb[0], "levels", **given)


def test_command_with_refractive_index(tmp_path, capsys):
    path = tmp_path / "yb.txt"
    path.write_text("ion Yb3+\nbasis full\nfree_ion LaF3\ngroup D3d\n[parameters]\nB20 200\n"
                    "B40 -1200\nB43 900\n", encoding="utf-8")
    run = ["predict", str(path), "--quantity", "absorption", "--T", "4", "--window", "9800",
           "11500", "--resolution", "5", "--json"]
    values_ = []
    for more in ([], ["--n", "1.8", "--local", "empty"]):
        assert cli.main([*run, *more]) == 0
        out = json.loads(capsys.readouterr().out)
        values_.append(np.array(
            out["quantities"]["absorption"]["curves"]["solution 0"]["values"], float))
    same(values_[1], 1.8 * values_[0])
    assert any("refractive index 1.8, no vibronic" in t for t in out["notes"])


# ------------------------------------------------------------ misfit, bounds, light, units

def test_the_check_of_x_takes_a_misfit_factor_as_one_of_the_variance(s4):
    """A misfit factor c of every set says that the variances are c times larger: the check of the
    angle must find what it finds with all sigmas sqrt(c) times larger."""
    h, _ = s4
    module = sys.modules["starkfield.fit.data"]
    fit = DataFit(h, two_directions(h), free=[*S4_FREE, "B44i"]).fit(n_starts=12)

    def profile(scale, misfit):
        solution = {"scale": scale, "covariance": np.eye(len(S4_FREE) + 1), "equivalents": []}
        return module._x_profile(fit, [solution], [(fit.x, fit.match, misfit)], [np.eye(1)])

    larger = profile(100.0, {})
    assert "chi2 rises by" in larger
    assert profile(1.0, dict.fromkeys(("levels", "m", "m2"), 1e4)) == larger


def test_a_band_at_a_bound_says_that_it_can_be_too_wide(single, tmp_path):
    result = er_fit(1, bounds={"B64": (30.0, 39.0)})
    said = ("B64 is at its bound: the band takes its error as if it were free there, so it can "
            "be too wide.")
    assert said in predict(result, "levels").notes
    assert said in predict(written(result, tmp_path / "bound.json"), "levels").notes
    record = json.loads((tmp_path / "bound.json").read_text(encoding="utf-8"))
    del record["result"]["band"]                                    # as version 1.2 wrote it
    (tmp_path / "bound.json").write_text(json.dumps(record), encoding="utf-8")
    old = predict(tmp_path / "bound.json", "levels")
    assert old["levels"].curves["solution 0"]["lower"] is None
    assert any("No band: B64 is at a bound" in n for n in old.notes)
    result = er_fit(1, bounds={"B60": (-600.0, -300.0), "B64": (30.0, 39.0)})
    assert result.optimality.active == ["B60", "B64"]
    said = ("B60, B64 are at their bounds: the band takes their errors as if they were free "
            "there, so it can be too wide.")
    assert any(n.endswith(said) for n in predict(result, "levels").notes)    # several solutions
    assert not any("at its bound:" in n or "at their bounds:" in n
                   for n in predict(single, "levels").notes)


@pytest.mark.parametrize("setting, params, axis, kept", [
    ("", {"B20": 300.0, "B22": 200.0, "B22i": 90.0, "B40": -500.0, "B44": -300.0},
     (0, 0, 1.0), ("sigma", "+", "-")),
    ("setting y", {"B20": 300.0, "B21": 150.0, "B22": 200.0, "B40": -500.0, "B43": -300.0},
     (0, 1.0, 0), ("pi", "alpha")),
])
def test_light_whose_spectrum_turns_with_x_is_refused(monkeypatch, setting, params, axis, kept):
    """Magnetic-dipole lines at C2h: the spectrum of the crystal field turned about the two-fold
    axis, which the site leaves open, differs for some polarisations. Those are not predicted."""
    module = sys.modules["starkfield.predict"]
    p = problem(params, group="C2h", extra=setting)
    source = module._from_problem(p, {})
    source.turns = (np.array(axis), 2)
    monkeypatch.setattr(module, "_source", lambda *_: source)
    turned = rotate(params, rotation_matrix(axis, math.radians(40.0)))
    asked = dict(T=4.0, window=(5.0, 900.0), resolution=5.0)
    x = np.linspace(5.0, 900.0, 1800)
    for pol in ("pi", "sigma", "alpha", "+", "-"):
        a, b = (absorption_spectrum(Transitions(p.hamiltonian.solve(v)), x, 4.0, 5.0, pol=pol)
                for v in (params, turned))
        changes = not np.allclose(a, b, rtol=0, atol=1e-6 * a.max())
        if pol in kept:
            assert not changes
            assert predict(p, "absorption", pol=pol, **asked)["absorption"].unit == "cm^2"
        else:
            assert changes
            with pytest.raises(ValueError, match="a axis is not known"):
                predict(p, "absorption", pol=pol, **asked)


@pytest.mark.parametrize("setting, axis, refused, ask", [
    ("", (0, 0, 1.0), ("pi", "sigma", "alpha"), r"ask for isotropic, \+ or -$"),
    ("setting y", (0, 1.0, 0), ("pi", "sigma", "alpha", "+", "-"), "ask for isotropic$"),
])
def test_light_with_electric_dipoles_turns_by_both_fields(monkeypatch, setting, axis, refused, ask):
    """With intensity parameters the electric field counts too: "sigma" with z as the two-fold
    axis, and "pi" and "alpha" with y, are then not defined."""
    module = sys.modules["starkfield.predict"]
    p = problem({"B20": 200.0, "B40": -600.0}, basis="full", group="C2",
                extra=f"{setting}\nfree_ion LiYF4")
    source = module._from_problem(p, {})
    source.turns = (np.array(axis), 2)
    monkeypatch.setattr(module, "_source", lambda *_: source)
    A = {name: 1e-10 for name in next(iter(intensity_basis(p.hamiltonian.group).values()))}
    for pol in refused:
        with pytest.raises(ValueError, match=ask):
            predict(p, "absorption", T=4.0, window=(9800, 11500), resolution=5.0, intensity=A,
                    pol=pol)


def test_pi_light_can_fix_x_at_a_two_fold_axis():
    """pi light has its magnetic field along y: at C2h its strengths say where x is, and the
    search for that must look at them. At S4 a turn about z leaves them as they are."""
    true = {"B20": 300.0, "B22": 200.0, "B22i": 90.0, "B40": -500.0, "B44": -300.0,
            "B44i": 150.0, "B60": 50.0}
    h = Hamiltonian(Ion("Er3+", basis="multiplet"), "C2h")
    scheme = h.solve(true)
    x = np.linspace(2.0, scheme.relative.max() + 20, 900)
    y = absorption_spectrum(Transitions(scheme), x, 30.0, 4.0, pol="pi")
    rng = np.random.default_rng(1)
    sigma = 0.003 * y.max()
    data = [ds.Levels(list(scheme.relative + rng.normal(0, 0.3, len(scheme))), 0.3,
                      offset="common"),
            ds.OpticalSpectrum(x, y + rng.normal(0, sigma, len(x)), 30.0, sigma, pol="pi", A={},
                               fwhm=4.0)]
    fit = DataFit(h, data, true, free=list(true)).fit("lm")
    band = fit.to_dict()["band"]
    assert band["x_fixed"] and not band["x_why"]
    turnable = sys.modules["starkfield.fit.data"]._turnable
    s4 = DataFit(Hamiltonian(h.ion, "S4"), data, free=["B20", "B40"]).problem
    assert turnable(s4, True) == {"levels"}


@pytest.mark.parametrize("pol, unit", [("isotropic", "s^-1 cm"), ("pi", "s^-1 sr^-1 cm")])
def test_the_units_of_optical_spectra(yb_full, pol, unit):
    """A cross section is in cm^2 on any axis; an emission rate is a density per cm^-1, and per
    steradian for one polarisation."""
    p, _, _ = yb_full
    mev = unit_factor("cm^-1", "meV")
    asked = dict(T=50.0, window=(9000 * mev, 11000 * mev), unit="meV", resolution=5 * mev, pol=pol)
    for quantity, more, wanted in (("absorption", {}, "cm^2"),
                                   ("emission", {"upper": "2F5/2"}, unit)):
        found = predict(p, quantity, **asked, **more)
        assert found[quantity].unit == wanted
        assert any("per cm^-1" in n for n in found.notes) is (quantity == "emission")


def test_the_angle_of_x_is_read_off_the_rank_that_fixes_it(s4, monkeypatch):
    """A turn about z moves B44 and B64 alike. Errors that leave the angle of B64 open say nothing
    against the angle that B44 gives; errors that fix only a mixture of the two angles, with their
    difference free, leave the angle open. The data here are linear in the parameters and have
    exactly the covariance handed in, so that the check by refits sees the same errors."""
    h, _ = s4
    module = sys.modules["starkfield.fit.data"]
    fit = DataFit(h, two_directions(h), free=[*S4_FREE, "B44i"]).fit(n_starts=12)
    names, x0 = fit.problem.ham_names, fit.x.copy()
    slopes = np.zeros((len(fit.problem.units), len(names)))       # of the stand-in data
    check = module._x_profile

    def linear(*args):                      # the refits see these data, the rest the real ones
        with monkeypatch.context() as inside:
            inside.setattr(module._DataProblem, "residual",
                           lambda self, x, match=None: slopes @ (x - x0))
            inside.setattr(module._DataProblem, "jacobian", lambda self, x, match=None: slopes)
            inside.setattr(module, "_scan", lambda *_: np.array([]))
            return check(*args)

    monkeypatch.setattr(module, "_x_profile", linear)

    def fixed(covariance):
        slopes[:len(names)] = np.linalg.cholesky(np.linalg.inv(covariance)).T
        solution = {"x": x0, "covariance": covariance, "scale": 1.0, "equivalents": []}
        fit._profile = None
        return module._x_axis(fit, [solution], [(x0, fit.match, {})])

    errors = [1e4 if n in ("B64", "B64i") else 1.0 for n in names]
    assert fixed(np.diag(errors) ** 2) == (True, "")

    turn = np.zeros((len(names), 2))        # parameters per angle of rank 4 and of rank 6
    turn[names.index("B44i"), 0] = 4 * fit.values["B44"]
    turn[names.index("B64"), 1] = -4 * fit.values["B64i"]
    turn[names.index("B64i"), 1] = 4 * fit.values["B64"]
    # angle4 + 0.3 angle6 is known to 0.01 radian, each angle by itself to 1.5 radian
    angles = np.linalg.inv(np.outer((1, 0.3), (1, 0.3)) / 0.01**2 + np.eye(2) / 1.5**2)
    known, why = fixed(turn @ angles @ turn.T + np.eye(len(names)))
    assert not known and "the data give it only to +-" in why


def watched_fit(monkeypatch, levels, sigma, curves, start):
    """A real S4 Er3+ fit of levels and M(B) with noise, the band it keeps, and how the angle of x
    was read off: for each way below 10 degrees the ranks used, best first."""
    module = sys.modules["starkfield.fit.data"]
    h = Hamiltonian(Ion("Er3+", basis="multiplet"), "S4")
    data = [ds.Levels(levels, sigma, offset="common")]
    data += [ds.Magnetization([1.0, 3.0, 5.0, 7.0], M, 2.0, direction=v, sigma=s, name=f"m{i}")
             for i, (v, s, M) in enumerate(curves)]
    fit = DataFit(h, data, start, free=[*S4_FREE, "B44i"]).fit("lm")
    seen, check = [], module._x_profile
    monkeypatch.setattr(module, "_x_profile", lambda *a: seen.append(a) or check(*a))
    band = fit.to_dict()["band"]
    parts = seen[0][4][0]
    ranks = [{n[:2] for n, used in zip(fit.problem.ham_names, part) if used} for part, _ in parts]

    def held_by(i):                                  # the check with one of the ways alone
        solution, point = band["solutions"][0], (fit.x, fit.match, fit.misfit)
        return check(fit, [solution], [point], None, [[parts[i]]])

    return fit, band, ranks, held_by


def band_holds(fit, truth):
    h = fit.problem.hamiltonian
    for axis in ((1.0, 0, 0), (0, 1.0, 0), (0.6, 0.8, 0)):
        found = predict(fit, "magnetization", T=2.0, B=7.0, direction=axis, level=0.95)
        curve, = (q.curves["solution 0"] for q in found.quantities.values()
                  if q.name.startswith("magnetization"))
        value = magnetization(h, truth, 2.0, 7.0 * np.array(axis)) @ np.array(axis)
        assert curve["lower"][0, 0] <= value <= curve["upper"][0, 0], axis


def test_x_is_fixed_by_one_rank_where_the_whole_field_does_not_fix_it(monkeypatch):
    truth = {"B20": 738.2, "B40": -1.4, "B44": -11.7, "B44i": -6.8, "B60": -20.1, "B64": -22.0,
             "B64i": 1.0}
    fit, band, ranks, _ = watched_fit(
        monkeypatch,
        [0.0233, 3.137, 13.1999, 28.107, 51.7568, 83.5021, 119.9954, 152.6709], 0.0664,
        [((0.4286, 0.9035, 0.0), 0.0327, [7.1246, 8.3226, 8.4923, 8.6842]),
         ((-0.7266, 0.687, 0.0), 0.027, [7.2402, 8.4241, 8.6317, 8.6342]),
         ((-0.7693, -0.5863, 0.2537), 0.0655, [6.8299, 8.0955, 8.2204, 8.3567])], truth)
    assert ranks == [{"B6"}]                    # the whole field is not below 10 degrees
    assert band["x_fixed"], band["x_why"]
    band_holds(fit, truth)


def test_the_whole_field_is_tried_where_the_best_rank_fails_its_refit(monkeypatch):
    """Held by rank 4 alone, rank 6 takes up the turn and the refit says nothing for the angle;
    held by the whole field it does."""
    truth = {"B20": 102.7, "B40": -5.2, "B44": -7.2, "B44i": 5.8, "B60": 12.5, "B64": -12.6,
             "B64i": -25.6}
    fit, band, ranks, held_by = watched_fit(
        monkeypatch,
        [-0.0793, 1.4266, 8.2285, 10.7193, 13.5544, 17.1708, 20.9567, 28.3466], 0.318,
        [((-0.8794, 0.476, 0.0), 0.0314, [6.4769, 7.4491, 8.0064, 8.2998])], truth)
    assert ranks == [{"B4"}, {"B4", "B6"}]
    assert held_by(0).startswith("with the crystal field turned by")
    assert held_by(1) == ""
    assert band["x_fixed"], band["x_why"]
    band_holds(fit, truth)


def test_a_model_is_freed_without_the_collector():
    """The states of a field keep no cycle: the eigenvectors of the models of a band would pile
    up until the garbage collector ran (2 GB for the bands of Dy3+ in the whole basis)."""
    ion = Ion("Yb3+", "multiplet")
    model = Model(Hamiltonian(ion, "D2d"), {"B20": 400.0}, ["B20"])
    assert model.low(3000.0).dE.shape == (1, 8)
    gone = weakref.ref(model)
    gc.disable()
    try:
        del model
        assert gone() is None
    finally:
        gc.enable()


def test_a_derivative_is_not_judged_by_its_size(caplog):
    h = Hamiltonian(Ion("Yb3+", "multiplet"))
    strain = {c: {"B20": 3e4} for c in COMPONENTS}
    SpinLattice.from_field(h, {"B20": 400.0, "B40": -500.0}, [0, 0, 1.0], strain,
                           Lattice(4.2, 6000, 3500, 300), because="made up")
    level_response(h.solve({"B20": 400.0}), {"B22": 3e4})
    assert "power of ten" not in caplog.text
