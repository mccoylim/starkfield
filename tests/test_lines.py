"""Line positions and field-swept EPR spectra in the joint fit: closed forms with g tensors, full
diagonalisation in a field, central differences, planted parameters, and the level fit on the same
numbers."""
import json

import numpy as np
import pytest

from starkfield import Hamiltonian, Ion, PointGroup, free_ion
from starkfield.constants import G_S, GHZ, K_B, MU_B
from starkfield.epr import field_swept_spectrum, resonance_fields
from starkfield.fit import data as data_module
from starkfield.fit import datasets as ds
from starkfield.fit._core import Problem, Search, central_difference, refine
from starkfield.fit.data import DataFit, _result, _reversed
from starkfield.fit.uncertainty import leave_one_out
from starkfield.hyperfine import SpinSystem
from starkfield.io import load_problem
from starkfield.recipe import Recipe, propose
from starkfield.report import write_report

# parameters of the tests, cm^-1: plain numbers of the usual size, not from a paper
YB = {"B20": 260.0, "B40": -720.0, "B43": 410.0, "B60": 190.0, "B63": 40.0, "B66": 130.0}
ER = {"B20": 150.0, "B40": -600.0, "B44": 450.0, "B60": 60.0, "B64": 220.0}
PR = {"B20": 120.0, "B40": -450.0, "B43": 500.0, "B60": 300.0, "B63": -80.0, "B66": 250.0}
IONS = {"Yb3+": ("D3d", YB), "Er3+": ("D2d", ER), "Pr3+": ("D3d", PR)}


def hamiltonian(ion="Yb3+"):
    group, params = IONS[ion]
    return Hamiltonian(Ion(ion, basis="multiplet"), group), dict(params)


def vector(fit, params):
    return np.array([params[n] for n in fit.problem.ham_names])


def calculated(h, params, data):
    """The positions that ``data`` is given by the model, cm^-1."""
    fit = DataFit(h, data, params)
    x = vector(fit, params)
    return fit.problem.solved(x, data).curve.offset


def zeeman_rows(h, params, fields, directions, pairs=((0, 1),), T=None):
    """[(energy, B, direction)] of the transitions between the Zeeman components of level pairs,
    by full diagonalisation; the level of a state is that of its place in the order."""
    zero = h.solve(params)
    level = np.repeat(np.arange(len(zero)), zero.degeneracy)
    out = []
    for B in fields:
        for name, n in directions:
            E = h.solve(params, B=B * np.asarray(n, float)).states
            for a, b in pairs:
                for i in np.flatnonzero(level == a):
                    out += [(E[f] - E[i], B, name) for f in np.flatnonzero(level == b)
                            if E[f] - E[i] > 1.0]
    return out


XZ = (("x", (1, 0, 0)), ("z", (0, 0, 1)))


# ------------------------------------------------------------------------------ against other routes

def test_low_field_against_g_tensors():
    """Two Kramers doublets, four lines: E10 + mu_B B (+-g1 -+ g0)/2, to second order in B."""
    h, params = hamiltonian("Er3+")
    scheme = h.solve(params)
    gap, B = scheme.energies[1] - scheme.energies[0], 1e-3
    energy, directions = [], []
    for n in ("x", "z"):
        g = [scheme.g_tensor(i).along({"x": (1, 0, 0), "z": (0, 0, 1)}[n]) for i in (0, 1)]
        energy += [gap + MU_B * B * (s1 * g[1] - s0 * g[0]) / 2 for s0 in (1, -1) for s1 in (1, -1)]
        directions += [n] * 4
    energy = np.array(energy)
    data = ds.Lines(energy, 1e-3, B=B, directions=directions, upper=(gap - 0.1, gap + 0.1))
    assert calculated(h, params, data) == pytest.approx(energy, abs=2e-6)
    assert np.ptp(energy[:4]) > 1e-3                      # the field does split them


@pytest.mark.parametrize("kind", ["absorption", "emission"])
def test_against_full_diagonalisation_at_10_tesla(kind):
    """Full basis of Er3+, lines to 4I13/2: the states above the cut act in second order."""
    from starkfield import free_ion
    h = Hamiltonian(Ion("Er3+"), "D2d")
    params = h.resolve(free_ion("Er3+") | ER)
    zero = h.solve(params)
    upper = zero.multiplet("4I13/2")
    n_ground = 16
    directions = [("x", (1, 0, 0)), ("v", (0.48, 0.6, 0.64))]
    energy, which = [], []
    for name, n in directions:
        E = h.solve(params, B=10.0 * np.asarray(n)).states
        pairs = [(0, n_ground), (1, n_ground + 3), (0, n_ground + 13)]
        energy += [E[f] - E[i] for i, f in pairs]
        which += [n] * 3
    energy = np.array(energy)
    assert len(upper.indices) == 7
    keywords = {} if kind == "absorption" else {"kind": "emission", "upper": "4I13/2"}
    if kind == "emission":            # the same pairs seen downwards: from 4I13/2 at 300 K
        keywords["T"] = 300.0
    else:
        keywords["T"] = 30.0
    data = ds.Lines(energy, 1e-3, B=10.0, directions=which, **keywords)
    assert calculated(h, params, data) == pytest.approx(energy, abs=1e-3)


def test_lines_inside_the_ground_multiplet_in_GHz_and_nm():
    h, params = hamiltonian("Yb3+")
    E = h.solve(params, B=np.array([0, 0, 3.0])).states
    wanted = np.array([E[1] - E[0], E[2] - E[0]])
    from starkfield.field import unit_factor
    ghz = ds.Lines(wanted[:1] * unit_factor("cm^-1", "GHz"), 0.1, B=3000.0, field_unit="mT",
                   directions="z", unit="GHz")
    assert calculated(h, params, ghz) == pytest.approx(wanted[:1], abs=1e-6)
    nm = ds.Lines(1e7 / wanted[1:], 0.5, B=3.0, directions="z", unit="nm")
    assert nm.to_data(nm.y) == pytest.approx(1e7 / wanted[1:])
    assert nm.shape == pytest.approx(0.5 * wanted[1:] ** 2 / 1e7, rel=1e-6)     # |d nu/d lambda|
    fit = DataFit(h, nm, params)
    r = fit.problem.residual(vector(fit, params))
    assert np.abs(r).max() < 1e-6
    assert fit.problem.calculated(vector(fit, params), nm) == pytest.approx(1e7 / wanted[1:])


# ------------------------------------------------------------------------------ derivatives

def check_derivatives(fit, x, rel=1e-5):
    jacobian = fit.problem.jacobian(x)
    numerical = central_difference(fit.problem.residual, x, fit.problem.lo, fit.problem.hi)
    assert np.abs(jacobian - numerical).max() < rel * np.abs(numerical).max()


@pytest.mark.parametrize("ion", list(IONS))
def test_derivatives(ion):
    h, params = hamiltonian(ion)
    zero = h.solve(params).energies - h.solve(params).energies[0]
    data = [ds.Lines(zero[1:4] + [1.0, -2.0, 0.5], 2.0, name="zero"),
            ds.Lines(zero[1:4], 1.0, B=7.0, directions=(0.36, 0.48, 0.8), T=10.0,
                     shift=None, name="field"),
            ds.Lines(np.r_[zero[-1] - zero[1], zero[-1] - zero[0]], 1.0, T=20.0, kind="emission",
                     upper=(zero[-1] - 1, zero[-1] + 1), B=4.0, directions="x", name="emission")]
    fit = DataFit(h, data, params)
    x = np.r_[vector(fit, params), 0.3]
    check_derivatives(fit, x)


def crossing(h, params, B_max=600.0):
    """The lowest field along z at which another state becomes the ground state."""
    def ground(B):
        return h.solve(params, B=np.array([0.0, 0.0, B])).vectors[:, 0]

    def same(a, b):
        return abs(np.vdot(ground(a), ground(b))) > 0.7

    fields = np.linspace(1.0, B_max, 1200)
    low, high = next((a, b) for a, b in zip(fields, fields[1:]) if not same(a, b))
    for _ in range(30):
        middle = (low + high) / 2
        low, high = (middle, high) if same(low, middle) else (low, middle)
    return low


def test_derivatives_beside_a_crossing():
    h, params = hamiltonian("Pr3+")
    B = crossing(h, params) - 0.05
    E = h.solve(params, B=np.array([0, 0, B])).states
    assert E[1] - E[0] < 0.5                                    # two states cross just above
    data = ds.Lines(E[2:4] - E[0], 1.0, B=B, directions="z", T=1.0)
    fit = DataFit(h, data, params)
    check_derivatives(fit, vector(fit, params))


# ------------------------------------------------------------------------------ matching

def test_lines_of_one_field_take_different_calculated_lines():
    h, params = hamiltonian("Yb3+")
    gaps = h.solve(params).energies[1:] - h.solve(params).energies[0]
    twice = ds.Lines([gaps[0], gaps[0] + 0.1], 1.0)
    assert calculated(h, params, twice) == pytest.approx(gaps[:2])
    # ... but lines at different fields are on their own
    apart = ds.Lines([gaps[0], gaps[0]], 1.0, B=[0.0, 1e-3], directions="z")
    assert calculated(h, params, apart) == pytest.approx(gaps[[0, 0]], abs=0.01)


def test_chi2_is_continuous_where_the_matching_changes():
    """Two observed lines between two calculated ones that cross them as a parameter changes."""
    h, params = hamiltonian("Yb3+")
    E = h.solve(params).energies
    data = ds.Lines([E[1] - E[0], E[2] - E[0]], 1.0)
    fit = DataFit(h, data, params, free=["B20"])
    values = params["B20"] + np.linspace(-600, 600, 2001)
    chi2 = [fit.problem.chi2(np.array([v])) for v in values]
    step = np.abs(np.diff(np.sqrt(chi2)))
    assert step.max() < 1.0                  # cm^-1 of residual per 0.6 cm^-1 of B20


def test_too_many_lines_are_refused():
    h, params = hamiltonian("Yb3+")
    E = h.solve(params).energies
    data = ds.Lines([E[1], E[2], E[3], E[3] + 5] - E[0], 1.0)
    with pytest.raises(ValueError, match=r"4 lines are observed in zero field.*there are 3 in all"):
        calculated(h, params, data)
    with pytest.raises(ValueError, match="too few calculated lines"):
        DataFit(h, data).fit(n_screen=8, n_starts=2)
    # at a temperature the lines from the excited levels count too
    warm = ds.Lines([E[1], E[2], E[3], E[3] + 5] - E[0], 1.0, T=1000.0)
    assert len(set(calculated(h, params, warm))) == 4


def test_assignment():
    h, params = hamiltonian("Yb3+")
    E = h.solve(params).energies - h.solve(params).energies[0]
    observed = [E[2], E[3] - E[1]]
    data = ds.Lines(observed, 1.0, assignment=["0-2", (1, 3)])          # no temperature needed
    fit = DataFit(h, data, params)
    r = fit.problem.residual(vector(fit, params))
    assert np.abs(r).max() < 1e-6
    lines = fit.problem.solved(vector(fit, params), data).curve.lines
    assert [line[1:] for line in lines] == [(0, 2), (1, 3)]
    # a wrong one: the value stays with the level that it was given, and the result says so
    wrong = ds.Lines(E[1:4], 0.5, assignment=["0-2", None, None])
    fit = DataFit(h, wrong, params, free=["B20"])
    assert calculated(h, params, wrong)[0] == pytest.approx(E[2])
    result = fit.fit("lm", start={"B20": params["B20"]})
    assert any("level assignment" in text and "0-2" in text for text in result.warnings)
    # in a field the assignment names the level, the components are matched
    F = h.solve(params, B=np.array([0, 0, 5.0])).states
    field = ds.Lines([F[2] - F[0], F[3] - F[1]], 0.01, B=5.0, directions="z",
                     assignment=["0-1", "0-1"])
    assert calculated(h, params, field) == pytest.approx([F[2] - F[0], F[3] - F[1]], abs=1e-9)


@pytest.mark.parametrize("keywords, message", [
    (dict(energy=[-3.0]), "positive"),
    (dict(energy=[3.0], B=1.0), "no direction"),
    (dict(energy=[3.0], directions="z"), "no field"),
    (dict(energy=[3.0], B=-1.0, directions="z"), "must not be negative"),
    (dict(energy=[3.0, 4.0], B=[1.0], directions="z"), "length 2"),
    (dict(energy=[3.0, 4.0], sigma=[1.0, 1.0, 1.0]), "length 2"),
    (dict(energy=[3.0], intensity_sigma=[1.0]), "fit.intensity"),
    (dict(energy=[3.0], kind="emission"), "upper"),
    (dict(energy=[3.0], kind="raman"), "absorption"),
    (dict(energy=[3.0], T=-1.0), "temperature"),
    (dict(energy=[3.0], assignment=["1-1"]), "two different levels"),
    (dict(energy=[3.0], assignment="0-1"), "one entry per line"),
    (dict(energy=[3.0], unit="eV"), "unknown unit"),
    (dict(energy=[3.0], shift=np.nan), "shift"),
    (dict(energy=[3.0], initial=(5, 1)), "window"),
    (dict(energy=[3.0], initial=("a", "b")), "window"),
    (dict(energy=[3.0], T="4 K"), "temperature"),
    (dict(energy=[3.0], shift="a"), "shift"),
    (dict(energy=[3.0], assignment=[("Z1", "Y1")]), "two different levels"),
    (dict(energy=[3.0], assignment=3), "one entry per line")])
def test_wrong_input(keywords, message):
    with pytest.raises(ValueError, match=message):
        ds.Lines(**keywords)


@pytest.mark.parametrize("keywords, message", [
    (dict(assignment=["0-9"]), "there is no level 9"),
    (dict(assignment=["2-0"]), "Is it 0-2")])
def test_wrong_assignment_is_refused(keywords, message):
    h, params = hamiltonian("Yb3+")
    with pytest.raises(ValueError, match=message):
        calculated(h, params, ds.Lines([300.0], 1.0, **keywords))


# ------------------------------------------------------------------------------ fits

def test_zero_field_lines_give_the_level_fit():
    h, params = hamiltonian("Yb3+")
    free = ["B20", "B40", "B43"]
    E = h.solve(params).energies - h.solve(params).energies[0]
    observed = E[1:4] + [1.5, -2.0, 1.0]
    levels = DataFit(h, ds.Levels([0, *observed], 2.0), params, free=free[:2])
    lines = DataFit(h, ds.Lines(observed, 2.0), params, free=free[:2])
    x = vector(levels, params)
    assert lines.problem.chi2(x) == pytest.approx(levels.problem.chi2(x), rel=1e-9)
    start = {n: params[n] for n in free[:2]}
    a, b = levels.fit("lm", start=start), lines.fit("lm", start=start)
    assert b.x == pytest.approx(a.x, rel=1e-6)
    assert b.chi2 == pytest.approx(a.chi2, rel=1e-6)
    assert [b.errors[n] for n in free[:2]] == pytest.approx([a.errors[n] for n in free[:2]],
                                                           rel=1e-3)
    assert b.dof == a.dof == 1


def planted(ion, seed, noise=0.05, T=None):
    """(fit, result, truth) of simulated lines from the ground level: zero field and in a field."""
    h, params = hamiltonian(ion)
    zero = h.solve(params)
    E = zero.energies - zero.energies[0]
    rows = zeeman_rows(h, params, (3.0, 8.0), XZ, pairs=((0, 1), (0, 2), (0, 3)))
    energy, B, directions = (list(v) for v in zip(*rows))
    rng = np.random.default_rng(seed)
    observed = np.array(energy) + rng.normal(0, noise, len(energy))
    cold = E[1:4] + rng.normal(0, noise, 3)
    data = [ds.Lines(cold, noise, name="zero"),
            ds.Lines(observed, noise, B=B, directions=directions, T=T,
                     name="field")]
    fit = DataFit(h, data, params)
    start = {n: params[n] + rng.normal(0, 2.0) for n in fit.problem.ham_names}
    return fit, fit.fit("lm", start=start), params


def pulls(ion, seeds):
    out = []
    for seed in seeds:
        fit, result, truth = planted(ion, seed)
        out += [(result.params[n] - truth[n]) / result.errors[n] for n in fit.problem.ham_names]
    return np.array(out)


@pytest.mark.parametrize("ion", list(IONS))
def test_planted_parameters(ion):
    p = pulls(ion, range(3))
    assert np.abs(p).max() < 4


@pytest.mark.slow
@pytest.mark.parametrize("ion", list(IONS))
def test_planted_parameters_share_within_the_errors(ion):
    """Lines from the ground level, noise as given. A fit that states no error bars ("failed",
    see the module docstring of datasets.Lines) is counted apart."""
    p = np.abs(pulls(ion, range(20)))
    none = int(np.isnan(p).sum())
    p = p[~np.isnan(p)]
    print(f"{ion}: {len(p)} pulls, within 1 sigma {np.mean(p < 1):.3f}, within 2 "
          f"{np.mean(p < 2):.3f}, largest {p.max():.2f}, without error bar {none}")
    assert 0.55 < np.mean(p < 1) < 0.82 and np.mean(p < 2) > 0.88 and none <= len(p) // 10


@pytest.mark.slow
def test_multistart_finds_the_planted_parameters():
    fit, _, truth = planted("Er3+", 1)
    result = fit.fit(n_starts=10, seed=2)
    scheme = fit.hamiltonian.solve(truth)
    found = fit.hamiltonian.solve(result.params)
    assert found.energies == pytest.approx(scheme.energies, abs=1.0)


def test_subsets_leave_one_out_and_curves():
    fit, result, truth = planted("Yb3+", 0)
    data = fit.data[1]
    part = data.subset(np.arange(len(data)) % 2 == 0)
    assert len(part) == len(part.B) == len(part.directions) == len(part.assigned) == len(data) // 2
    out = result.curves()["field"]
    assert out["axis"] is None and len(out["lines"]) == len(data)
    assert np.abs(out["calculated"] - out["observed"]).max() < 0.3
    with pytest.raises(ValueError, match="not a curve"):
        result.curve("field", [1.0])
    d = result.to_dict()
    json.dumps(d)
    assert "field" in result.summary()
    loo = leave_one_out(result)
    assert len(loo.errors) == len(fit.problem.residual(result.x)) and loo.rms < 0.2


def test_unknown_sigma_is_estimated():
    h, params = hamiltonian("Yb3+")
    rows = zeeman_rows(h, params, (2.0, 6.0, 9.0), XZ, pairs=((0, 1), (0, 2)))
    energy, B, directions = (list(v) for v in zip(*rows))
    observed = np.array(energy) + np.random.default_rng(5).normal(0, 0.2, len(energy))
    data = ds.Lines(observed, B=B, directions=directions, T=80.0)
    result = DataFit(h, data, params).fit("lm", start=params)
    sigma, estimated = result.sigmas["lines"]
    assert estimated and sigma == pytest.approx(0.2, rel=0.3)


def test_a_recipe_reads_the_rows_and_a_project_repeats_the_fit(tmp_path):
    h, params = hamiltonian("Yb3+")
    rows = zeeman_rows(h, params, (2.0, 6.0), XZ)
    from starkfield.field import unit_factor
    text = ["energy (GHz),field (mT),direction,intensity,transition"]
    text += [f"{e * unit_factor('cm^-1', 'GHz'):.9f},{1000 * B},{n},1.0," for e, B, n in rows]
    file = tmp_path / "peaks.csv"
    file.write_text("\n".join(text) + "\n", encoding="utf-8")
    recipe = Recipe("lines", columns={"energy": "energy", "B": "field", "directions": "direction",
                                      "intensity": "intensity"},
                    units={"energy": "GHz", "field": "mT"}, options={"T": 100.0})
    data = recipe.apply(file)
    assert data.kind == "lines" and data.unit == "GHz" and len(data) == len(rows)
    assert data.B == pytest.approx([r[1] for r in rows])
    fit = DataFit(h, data, params)
    assert np.abs(fit.problem.residual(vector(fit, params))).max() < 1e-4
    # from a project file to the report, and the written project repeats the fit
    recipe.save(tmp_path / "peaks.json")
    lines = ["ion   Yb3+", "basis multiplet", "group D3d", "[parameters]"]
    lines += [f"{n} {v} free" if n in ("B20", "B40") else f"{n} {v}" for n, v in params.items()]
    lines += ["[data]", "peaks peaks.csv peaks.json sigma=0.1"]
    (tmp_path / "project.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    problem = load_problem(tmp_path / "project.txt")
    result = problem.data_fit().fit("lm", start=params)
    assert result.x == pytest.approx([params["B20"], params["B40"]], rel=1e-4)
    write_report(result, problem, tmp_path / "out")
    assert "Data set peaks" in (tmp_path / "out" / "report.html").read_text(encoding="utf-8")
    again = load_problem(tmp_path / "out" / "project.json").data_fit().fit("lm", start=params)
    assert again.chi2 == pytest.approx(result.chi2, rel=1e-8, abs=1e-8)



def test_recipe_for_a_plain_peak_list(tmp_path):
    """A zero-field list needs no field column; an assignment column and the directions of
    zero-field rows may be left empty."""
    h, params = hamiltonian("Yb3+")
    E = h.solve(params).energies - h.solve(params).energies[0]
    file = tmp_path / "peaks.csv"
    file.write_text(f"energy (cm^-1),intensity\n{E[1]},3\n{E[2]},1\n", encoding="utf-8")
    proposed, _ = propose(file, "lines")
    assert proposed.columns == {"energy": "energy", "intensity": "intensity"}
    data = proposed.apply(file)
    assert data.y == pytest.approx(E[1:3]) and data.intensity.tolist() == [3, 1]

    file.write_text("energy (cm^-1),field (T),direction,assignment\n"
                    f"{E[1]},0,,0-1\n{E[2]},0,z,\n", encoding="utf-8")
    recipe = Recipe("lines", columns={"energy": "energy", "B": "field", "directions": "direction",
                                      "assignment": "assignment"})
    data = recipe.apply(file)
    assert data.assigned.tolist() == [[0, 1], [-1, -1]] and not data.B.any()
    file.write_text(f"energy (cm^-1),field (T),assignment\n{E[1]},0,\n", encoding="utf-8")
    proposed, _ = propose(file, "lines")
    assert proposed.asks() == ["direction"]                   # there is a field column
    assert proposed.filled(direction="z").apply(file).B.tolist() == [0.0]


# ------------------------------------------------------------------------------ temperature

def test_thermal_rule():
    """With a temperature a line starts from every state with 1 % of the ground population."""
    h, params = hamiltonian("Yb3+")
    E = h.solve(params).energies - h.solve(params).energies[0]
    hot = [E[2] - E[1]]
    T = E[1] / (K_B * np.log(100.0))
    assert calculated(h, params, ds.Lines(hot, 1.0, T=1.01 * T)) == pytest.approx(hot)
    assert calculated(h, params, ds.Lines(hot, 1.0, T=0.99 * T)) != pytest.approx(hot, abs=1.0)


# ------------------------------------------------------------------------------ EPR spectra

def independent_system(h, params):
    """The spin system of the whole basis, built here from the operators of the ion."""
    ion = h.ion
    zeeman = [MU_B / GHZ * (ion.operator("L" + a) + G_S * ion.operator("S" + a)).toarray()
              for a in "xyz"]
    return SpinSystem(h.matrix(params) / GHZ, zeeman)


FIELDS = np.linspace(0.02, 0.6, 291)
AXES = {"x": (1, 0, 0), "z": (0, 0, 1)}


def one_line_fields(h, params, direction, frequency=9.6):
    """Fields around the strongest resonance along ``direction``."""
    lines = resonance_fields(independent_system(h, params), frequency, direction, 3.0, T=4.0)
    best = max(lines, key=lambda line: line.intensity)
    return np.linspace(best.B - 0.03, best.B + 0.03, 121)


@pytest.mark.parametrize("keywords", [
    dict(direction="z", width=4.0),
    dict(direction=(0.48, 0.6, 0.64), width=4.0, derivative=False, shape="lorentzian"),
    dict(direction="x", width=0.1, width_unit="GHz"),
    dict(direction=None, width=25.0, points=8),
    dict(direction="z", width=4.0, b1=(1.0, 0.0, 1.0)),
    dict(direction="x", width=4.0, shape="pseudo-voigt", eta=0.9)])
def test_epr_spectrum_reproduces_field_swept_spectrum(keywords):
    h, params = hamiltonian("Er3+")
    keywords = dict(keywords)
    system = independent_system(h, params)
    width = keywords["width"]
    expected = field_swept_spectrum(
        system, 9.6, FIELDS, AXES.get(keywords.get("direction"), keywords.get("direction") or (0, 0, 1)),
        T=4.0,
        shape=keywords.get("shape", "gaussian"), derivative=keywords.get("derivative", True),
        eta=keywords.get("eta", 0.5), b1=keywords.get("b1", "perpendicular"),
        powder=keywords.get("points"),
        **{"width_GHz" if "width_unit" in keywords else "width_mT": width})
    data = ds.EPRSpectrum(1000 * FIELDS, 3.0 * expected + 0.2, 9.6, 4.0, 0.01, unit="mT",
                          background="constant", **keywords)
    fit = DataFit(h, data, params)
    x = vector(fit, params)
    solved = fit.problem.solved(x, data)
    assert solved.curve.columns[:, 0] == pytest.approx(expected, abs=1e-6 * np.abs(expected).max())
    assert solved.coefficients == pytest.approx([3.0, 0.2], rel=1e-6)


def epr_sets(h, params, seed, sigma_part=0.02, **keywords):
    """Simulated derivative spectra along z and x with noise of 2 % of their height."""
    rng = np.random.default_rng(seed)
    out = []
    for name, n in (("z", (0, 0, 1)), ("x", (1, 0, 0))):
        fields = one_line_fields(h, params, n)
        y = field_swept_spectrum(independent_system(h, params), 9.6, fields, n, width_mT=4.0,
                                 derivative=True, T=4.0)
        y = y / np.abs(y).max()
        out.append(ds.EPRSpectrum(fields, y + rng.normal(0, sigma_part, len(y)), 9.6, 4.0,
                                  sigma_part, direction=name, name=f"along_{name}", **keywords))
    return out


def test_epr_derivatives():
    h, params = hamiltonian("Yb3+")
    data = epr_sets(h, params, 1, background="linear")
    fit = DataFit(h, data, params, free=["B20", "B43", "B66"])
    x = np.r_[[1.001 * params[n] for n in ("B20", "B43", "B66")], 4.0, 4.5]
    jacobian = fit.problem.jacobian(x)
    step = [1e-3, 1e-3, 1e-3, 1e-4, 1e-4]
    numerical = []
    for j, s in enumerate(step):
        a, b = x.copy(), x.copy()
        a[j] += s
        b[j] -= s
        # the Jacobian has the change that the linear terms can imitate projected out
        solved = [fit.problem.solved(x, d) for d in data]
        change = []
        for d, one in zip(data, solved):
            up = d.curve(fit.problem.model(a), fit.problem.own_values(a)).columns
            down = d.curve(fit.problem.model(b), fit.problem.own_values(b)).columns
            column = (up - down) @ one.coefficients / (2 * s) / one.sigma
            change.append(column - one.basis @ (one.basis.T @ column))
        numerical.append(np.concatenate(change))
    numerical = np.array(numerical).T
    assert np.abs(jacobian - numerical).max() < 1e-5 * np.abs(numerical).max()


def test_the_fitted_epr_curve_on_a_grid_has_the_sloping_background():
    h, params = hamiltonian("Yb3+")
    (data, _) = epr_sets(h, params, 1, background="linear")
    data.y = data.y + 0.3 + 5.0 * (data.axis - data.axis[0])
    result = DataFit(h, [data], params, free=["B20"]).fit("lm", start={"B20": params["B20"]})
    shown = result.curves()["along_z"]
    assert abs(shown["terms"]["slope"]) > 1
    part = slice(3, len(data) // 2)                 # its middle is not that of the data
    np.testing.assert_allclose(result.curve("along_z", shown["axis"][part]),
                               shown["calculated"][part], rtol=1e-9)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_epr_recovers_planted_parameters(seed):
    """g along z and x of the ground doublet fix two combinations of the parameters."""
    h, params = hamiltonian("Yb3+")
    data = epr_sets(h, params, seed)
    fit = DataFit(h, data, params, free=["B20", "B43"])
    result = fit.fit("lm", start={"B20": 1.002 * params["B20"], "B43": 0.998 * params["B43"]})
    assert result.state == "local" and not result.misfit
    for n in ("B20", "B43"):
        assert abs(result.params[n] - params[n]) < 4 * result.errors[n]
    for name in ("along_z", "along_x"):
        assert result.params[f"{name}.width"] == pytest.approx(4.0, rel=0.1)
    g = h.solve(
        {n: result.params[n] for n in params}).g_tensor(0)
    truth = h.solve(params).g_tensor(0)
    for n in np.eye(3)[[0, 2]]:
        assert g.along(n) == pytest.approx(truth.along(n), rel=2e-3)


@pytest.mark.slow
def test_epr_share_within_the_errors():
    h, params = hamiltonian("Yb3+")
    pulls = []
    for seed in range(20):
        fit = DataFit(h, epr_sets(h, params, seed), params, free=["B20", "B43"])
        result = fit.fit("lm", start={n: params[n] for n in ("B20", "B43")})
        pulls += [(result.params[n] - params[n]) / result.errors[n] for n in ("B20", "B43")]
    p = np.abs(pulls)
    print(f"EPR: {len(p)} pulls, within 1 sigma {np.mean(p < 1):.3f}, within 2 "
          f"{np.mean(p < 2):.3f}, largest {p.max():.2f}")
    assert 0.5 < np.mean(p < 1) < 0.85 and np.mean(p < 2) > 0.87


def test_epr_powder_grid_is_checked_and_a_recipe_reads_it(tmp_path):
    h, params = hamiltonian("Yb3+")
    B = np.linspace(0.05, 1.2, 231)
    coarse = ds.EPRSpectrum(B, np.zeros_like(B) + np.sin(20 * B), 9.6, 4.0, 0.1, width=3.0,
                            points=4)
    fit = DataFit(h, coarse, params)
    fit.problem.residual(vector(fit, params))
    assert any("powder average not converged" in note for note in coarse.notes)
    assert any("hyperfine" in note for note in coarse.notes)

    file = tmp_path / "epr.csv"
    file.write_text("field (mT),intensity\n" + "".join(
        f"{1000 * b},{np.sin(20 * b)}\n" for b in B), encoding="utf-8")
    recipe = Recipe("epr-spectrum", columns={"fields": "field", "signal": "intensity"},
                    units={"field": "mT"},
                    options={"frequency": "ask:frequency", "T": 4.0, "direction": "z"})
    data = recipe.filled(frequency=9.6).apply(file)
    assert data.kind == "epr-spectrum" and data.axis == pytest.approx(B)
    assert any("derivative" in text for text in data.assumed)
    proposed, _ = propose(file, "epr-spectrum")
    assert proposed.columns == {"fields": "field", "signal": "intensity"}
    assert {"frequency", "T"} <= set(proposed.asks())


@pytest.mark.parametrize("keywords, message", [
    (dict(fields=[-0.1, 0.2, 0.3]), "none negative"),
    (dict(fields=[0.1, 0.2]), "length 3"),
    (dict(frequency=0.0), "positive"),
    (dict(width=-1.0), "width"),
    (dict(width_unit="G"), "mT"),
    (dict(shape="voigt"), "line shape"),
    (dict(background="cubic"), "background"),
    (dict(points=2), "points"),
    (dict(points=None), "points"),
    (dict(T=None), "positive numbers"),
    (dict(frequency="X"), "positive numbers"),
    (dict(width="4"), "width")])
def test_epr_wrong_input(keywords, message):
    arguments = dict(fields=[0.1, 0.2, 0.3], signal=[0.0, 1.0, 0.0], frequency=9.6, T=4.0)
    with pytest.raises(ValueError, match=message):
        ds.EPRSpectrum(**(arguments | keywords))


# ------------------------------------------------------------------------------ what a fit cannot see

def any_lines(ion, seed, T, sigma):
    """Five lines in zero field and at 3 and 8 T along x and z, drawn at random from all those
    that start in a populated state."""
    h, params = hamiltonian(ion)
    rng = np.random.default_rng(seed)
    energy, B, directions = [], [], []
    for field, name in ((0.0, "z"), (3.0, "x"), (3.0, "z"), (8.0, "x"), (8.0, "z")):
        E = (h.solve(params, B=field * np.array(AXES[name], float)).states if field
             else h.solve(params).energies)
        E = E - E[0]
        lines = np.sort([E[f] - E[i] for i in np.flatnonzero(E <= np.log(100) * K_B * T)
                         for f in range(i + 1, len(E)) if E[f] - E[i] > 1.0])
        lines = lines[np.diff(lines, prepend=-1.0) > 1e-6]
        chosen = rng.choice(len(lines), min(5, len(lines)), replace=False)
        energy += list(lines[chosen])
        B += [field] * len(chosen)
        directions += [name] * len(chosen)
    observed = np.abs(np.array(energy) + rng.normal(0, sigma, len(energy)))
    return h, params, ds.Lines(observed, sigma, B=B, directions=directions, T=T, name="l")


def test_a_reversed_field_that_fits_as_well_is_listed():
    """One multiplet: all parameters reversed give the same differences of levels."""
    h, params, data = any_lines("Yb3+", 2, 80.0, 0.05)
    fit = DataFit(h, data, params)
    x = vector(fit, params)
    assert fit.problem.chi2(-x) == pytest.approx(fit.problem.chi2(x), rel=1e-6)
    problem = fit.problem._copy()
    best = refine(problem, x)
    found = _reversed(problem, Search(best, [(best, 1)], 1, "multistart"))
    assert [m[0].chi2 for m in found.minima] == pytest.approx([best.chi2] * 2, rel=1e-6)
    assert found.minima[0][0].x == pytest.approx(-found.minima[1][0].x, rel=1e-4)
    result = _result(problem, found, "none")
    assert result.state == "several" and "opposite sign" in result.state_text
    assert "lower temperature" in result.state_text


@pytest.mark.slow
@pytest.mark.parametrize("seed", [2, 5])
def test_multistart_does_not_call_a_field_of_the_wrong_sign_the_only_one(seed):
    h, params, data = any_lines("Yb3+", seed, 80.0, 0.05)
    result = DataFit(h, data).fit(seed=seed)
    assert result.state != "single"


def test_crowding_is_the_density_of_lines_around_the_observed_ones():
    """Zero field at 80 K: all differences from the populated levels, counted here."""
    h, params = hamiltonian("Er3+")
    E = h.solve(params).energies - h.solve(params).energies[0]
    every = np.unique(np.round([E[f] - E[i] for i in np.flatnonzero(E <= np.log(100) * K_B * 80.0)
                                for f in range(i + 1, len(E)) if E[f] - E[i] > 1e-6], 6))
    observed = every[::3]
    data = ds.Lines(observed, 2.0, T=80.0)
    fit = DataFit(h, data, params)
    fit.problem.residual(vector(fit, params))
    near = [np.sort(np.abs(every - e))[1:6] for e in observed]      # the five next to the matched
    expected = np.mean([len(d) * 2.0 / d[-1] for d in near])
    assert expected > 0 and data.crowding(data.shape) == pytest.approx(expected)
    named = ds.Lines(E[1:4], 2.0, assignment=["0-1", "0-2", "0-3"])
    assert named.crowding(named.shape) == 0.0              # nothing left to tell apart
    # an assigned line adds nothing: the sum of the others over the number of all lines
    some = ds.Lines(E[1:4], 2.0, T=80.0, assignment=["0-1", None, None])
    fit = DataFit(h, some, params)
    fit.problem.residual(vector(fit, params))
    near = [np.sort(np.abs(every - e))[1:6] for e in E[2:4]]
    assert some.crowding(some.shape) == pytest.approx(sum(5 * 2.0 / d[-1] for d in near) / 3)


def test_a_dense_list_warns():
    h, params, data = any_lines("Er3+", 1, 80.0, 1.0)
    start = {n: params[n] for n in DataFit(h, data).problem.ham_names}
    result = DataFit(h, data).fit("lm", start=start)
    assert data.crowding(data.shape) > 0.1
    assert result.state == "local"
    assert any("lie close together" in text and "Assign" in text for text in result.warnings)
    # a search that found no other solution does not call it the only one
    problem = DataFit(h, data).problem._copy()
    best = refine(problem, np.array([params[n] for n in problem.ham_names]))
    found = _result(problem, Search(best, [(best, 1)], 1, "multistart"), "none")
    assert found.state == "local" and "lie close together" in found.state_text
    # few lines that are far apart do not warn
    h, params, data = any_lines("Yb3+", 0, 5.0, 0.05)
    start = {n: params[n] for n in DataFit(h, data).problem.ham_names}
    result = DataFit(h, data).fit("lm", start=start)
    assert not any("lie close together" in text for text in result.warnings)


@pytest.mark.slow
def test_multistart_does_not_call_a_dense_list_the_only_solution():
    h, params, data = any_lines("Er3+", 1, 80.0, 1.0)
    result = DataFit(h, data).fit(seed=1)
    assert result.state != "single"


# ------------------------------------------------------------------------------ the search

def two_parameter_lines(seed):
    """Six lines at 2 T and six at 6 T along z, at 20 K, of Yb3+ on a D4h site; B20 and B40 are
    free. chi2 of the matched lines has many minima side by side in these two parameters."""
    h = Hamiltonian(Ion("Yb3+"), "D4h")
    full = dict(free_ion("Yb3+")) | {"B20": 300.0, "B40": -450.0, "B44": 300.0}
    rng = np.random.default_rng(seed)
    energy, B = [], []
    for b in (2.0, 6.0):
        E = h.solve(full, B=[0, 0, b]).states
        E = E - E[0]
        lines = sorted(E[f] - E[i] for i in np.flatnonzero(E <= np.log(100) * K_B * 20.0)
                       for f in range(i + 1, len(E)) if E[f] - E[i] > 1.0)
        energy += list(rng.choice(lines, 6, replace=False))
        B += [b] * 6
    observed = np.abs(np.array(energy) + rng.normal(0, 0.3, len(energy)))
    data = ds.Lines(observed, 0.3, B=B, directions="z", T=20.0, name="l")
    given = {n: v for n, v in full.items() if n not in ("B20", "B40")}
    return DataFit(h, data, given, free=["B20", "B40"])


# the lowest chi2 known for these data (found by restarts from many points); without restarts
# the search ended at 45, 27 and 50 and called the first of each the solution
@pytest.mark.parametrize("seed, lowest", [(101, 7.722), (102, 4.962), (126, 9.250)])
def test_restarts_find_minima_that_the_starts_miss(seed, lowest):
    result = two_parameter_lines(seed).fit(seed=seed)
    assert result.chi2 <= lowest + 0.01
    assert sum(m.found for m in result.minima) <= result.refined     # "from m of n starts"


def test_a_solution_reached_rarely_is_not_called_the_only_one(monkeypatch):
    fit = two_parameter_lines(103)
    often = fit.fit(seed=103)
    assert often.state == "single"
    monkeypatch.setattr(data_module, "_HITS", 10**6)
    rarely = fit.fit(seed=103)
    assert rarely.state == "local" and "rule out" in rarely.state_text
    assert rarely.x == pytest.approx(often.x)


def test_lines_that_are_all_assigned_need_no_restarts(monkeypatch):
    h, params = hamiltonian("Yb3+")
    E = h.solve(params).energies - h.solve(params).energies[0]
    data = ds.Lines(E[1:4], 0.5, assignment=["0-1", "0-2", "0-3"])
    monkeypatch.setattr(data_module, "_restarts", None)          # not to be called
    result = DataFit(h, data, params, free=["B20", "B40"]).fit()
    assert result.state != "failed"


def scaled(seed, factor):
    """``any_lines`` for Er3+ with parameters, temperature, field and sigma all times factor."""
    h, params, data = any_lines("Er3+", seed, 80.0, 1.0)
    params = {n: factor * v for n, v in params.items()}
    data = ds.Lines(factor * data.y, factor * 1.0, B=factor * data.B, directions=data.directions,
                    T=factor * 80.0, name="l")
    bounds = {n: (-2500.0 * factor, 2500.0 * factor) for n in params}
    return params, data, DataFit(h, data, bounds=bounds)


def test_crowding_does_not_depend_on_the_scale():
    values = []
    for factor in (1.0, 0.1, 0.02):
        params, data, fit = scaled(1, factor)
        fit.problem.residual(np.array([params[n] for n in fit.problem.ham_names]))
        values.append(fit.problem.data[0].crowding(fit.problem.sigma_of(fit.problem.data[0])))
    assert values[1:] == pytest.approx([values[0]] * 2, rel=1e-6) and values[0] > 0.1


@pytest.mark.slow
def test_the_state_of_a_dense_list_does_not_depend_on_the_scale():
    states = []
    for factor in (1.0, 0.1, 0.02):
        params, data, fit = scaled(1, factor)
        states.append(fit.fit(seed=1).state)
    assert len(set(states)) == 1 and states[0] != "single"


def test_solutions_with_other_degeneracies_are_no_upside_down_pair():
    class Problem:
        def _fields(self, x):
            return {"B20": x}

    solutions = [{"x": 1.0, "levels": [0.0, 1.0, 2.0]}, {"x": -1.0, "levels": [0.0, 2.0]}]
    assert not data_module._upside_down(Problem(), solutions)
    solutions.append({"x": -1.0, "levels": [0.0, 1.0, 2.0]})
    assert data_module._upside_down(Problem(), solutions)


# ------------------------------------------------------------------------------ field cells

def field_table(tmp_path, cells, header="energy (cm^-1),field (T)", delimiter=","):
    file = tmp_path / "peaks.csv"
    rows = [f"{100 + 10 * i}{delimiter}{cell}" for i, cell in enumerate(cells)]
    file.write_text("\n".join([header.replace(",", delimiter), *rows]) + "\n", encoding="utf-8")
    recipe = Recipe("lines", columns={"energy": "energy", "B": "field"},
                    options={"directions": "z"})
    return recipe.apply(file)


@pytest.mark.parametrize("cell", ["3 T", "3*", "~3", "n/a", "?", "-", '"5,0"', "inf"])
def test_a_field_cell_that_is_no_number_is_refused(tmp_path, cell):
    with pytest.raises(ValueError) as error:
        field_table(tmp_path, ["3", "3", cell, "8", "8"])
    text = str(error.value)
    assert cell.strip('"') in text and "0 if there was no field" in text
    assert "line 4" in text or "data row 3" in text
    assert "drop_missing" not in text


def test_a_field_column_of_words_is_refused_with_row_and_content(tmp_path):
    with pytest.raises(ValueError, match=r"'3 T' in data row 1.*0 if there was no field"):
        field_table(tmp_path, ["3 T", "3 T", "8 T"])


@pytest.mark.parametrize("cells, fields", [
    (["", "", ""], [0, 0, 0]), (["", "", "3", "8"], [0, 0, 3, 8]),
    (["3", "8", "", ""], [3, 8, 0, 0]), (["0", "0", "3"], [0, 0, 3])])
def test_empty_field_cells_that_mean_zero_field(tmp_path, cells, fields):
    assert field_table(tmp_path, cells).B.tolist() == fields


@pytest.mark.parametrize("cells, row, why", [
    (["1", "2", "", "4", "5"], 3, "between rows that give a field"),
    (["0", "3", "", "8"], 3, "while other rows write 0"),
    (["", "3", "0"], 1, "while other rows write 0")])
def test_empty_field_cells_that_may_be_a_field_left_out_are_refused(tmp_path, cells, row, why):
    with pytest.raises(ValueError) as error:
        field_table(tmp_path, cells)
    text = str(error.value)
    assert why in text and f"data row {row}" in text and "Write 0 if there was no field" in text


@pytest.mark.parametrize("angle", ["", "?"])
def test_a_missing_angle_in_a_row_with_a_field_does_not_advise_a_step_that_keeps_it(tmp_path,
                                                                                    angle):
    file = tmp_path / "peaks.csv"
    file.write_text(f"energy (cm^-1),field (T),angle (deg)\n100,3,0\n110,3,{angle}\n120,3,90\n",
                    encoding="utf-8")
    recipe = Recipe("lines", columns={"energy": "energy", "B": "field", "angle": "angle"},
                    options={"plane": ["z", "x"]})
    with pytest.raises(ValueError) as error:
        recipe.apply(file)
    text = str(error.value)
    assert "direction of the field" in text and "drop_missing" not in text


class Edge(Problem):
    """r = x - 3, without a value above x = 2."""

    names, lo, hi = ["a"], np.array([-10.0]), np.array([10.0])

    def jacobian(self, x, match=None):
        return np.ones((1, 1))

    def residual(self, x, match=None):
        if x[0] > 2.0:
            raise ValueError("no value above 2")
        return np.array([x[0] - 3.0])


def test_a_trial_point_without_a_value_is_a_failed_step():
    found = refine(Edge(), np.array([0.0]))
    assert found.x[0] == pytest.approx(2.0, abs=0.01) and found.x[0] <= 2.0
    with pytest.raises(ValueError, match="no value above 2"):
        refine(Edge(), np.array([5.0]))                     # the start: the error reaches the user


@pytest.mark.parametrize("seed", [2, 3])
def test_a_fit_does_not_stop_at_a_trial_point_with_too_few_lines(seed):
    h, params, data = any_lines("Yb3+", seed, 80.0, 5.0)
    assert DataFit(h, data).fit(seed=seed, n_starts=4, n_screen=64).chi2 >= 0


@pytest.mark.parametrize("seed, T", [(5, None), (1, 80.0)])
def test_crossing_lines_do_not_spoil_the_test_for_a_minimum(seed, T):
    """Two calculated lines cross beside an observed one: the second derivatives keep the pairs."""
    fit, result, truth = planted("Er3+", seed, T=T)
    assert result.state == "local" and np.isfinite(list(result.errors.values())).all()
    data = fit.problem.data[1]
    assert data.held is None


def test_held_pairs_are_kept_next_to_the_point_and_released():
    h, params = hamiltonian("Yb3+")
    E = h.solve(params).energies - h.solve(params).energies[0]
    data = ds.Lines(E[1] + 0.4 * (E[2] - E[1]), 1.0)
    fit = DataFit(h, data, params, free=["B20"])
    x = vector(fit, {"B20": params["B20"]})
    with fit.problem.holding(x):
        data.y = np.array([E[2]])                           # a free choice would take level 2
        near = fit.problem.solved(x * (1 + 1e-5), data).curve.offset
        assert near[0] == pytest.approx(E[1], abs=0.1)
        far = 1.05 * x                                      # there the choice is free again
        free = calculated(h, params | {"B20": far[0]}, ds.Lines(E[2], 1.0))
        assert fit.problem.solved(far, data).curve.offset == pytest.approx(free)
    assert data.held is None
    assert fit.problem.solved(x, data).curve.offset[0] == pytest.approx(E[2])


def test_the_matching_weighs_with_sigma():
    """By distance alone the two lines would be matched the other way round."""
    h, params = hamiltonian("Yb3+")
    E = h.solve(params).energies - h.solve(params).energies[0]
    step = E[2] - E[1]
    data = ds.Lines([E[1] + 0.4 * step, E[1] + 0.3 * step], [1e-3 * step, step])
    assert calculated(h, params, data) == pytest.approx(E[1:3])


def test_two_lines_assigned_to_one_transition():
    h, params = hamiltonian("Yb3+")
    E = h.solve(params).energies - h.solve(params).energies[0]
    data = ds.Lines([E[1], E[1] + 1.0], 1.0, assignment=["0-1", "0-1"])
    with pytest.raises(ValueError, match=r"2 lines in zero field .* are assigned to 0-1, but the "
                                         "model has 1 line between"):
        calculated(h, params, data)


def test_the_note_without_a_temperature_names_both_states_of_a_doublet():
    assert "both states of a doublet" in " ".join(ds.Lines([3.0], 1.0).notes)


def test_recipe_reads_an_empty_field_cell_as_zero_field(tmp_path):
    h, params = hamiltonian("Yb3+")
    E = h.solve(params).energies - h.solve(params).energies[0]
    file = tmp_path / "peaks.csv"
    file.write_text(f"energy (cm^-1),field (T),angle (deg)\n{E[1]},,\n{E[2]},3,0\n",
                    encoding="utf-8")
    recipe = Recipe("lines", columns={"energy": "energy", "B": "field", "angle": "angle"},
                    options={"plane": ["z", "x"]})
    data = recipe.apply(file)
    assert data.B.tolist() == [0.0, 3.0] and len(data) == 2
    assert any("1 line with an empty cell for the field" in text and f"{E[1]:g}" in text
               for text in data.assumed)
    assert any("zero field" in text for text in data.notes)
    proposed, _ = propose(file, "lines")
    assert not any(step["step"] == "drop_missing" for step in proposed.steps)
    # a step drop_missing that asks for no columns keeps such a row
    dropping = Recipe("lines", columns={"energy": "energy", "B": "field"},
                      steps=[{"step": "drop_missing"}], options={"directions": "z"})
    assert len(dropping.apply(file)) == 2


def test_an_inverted_epr_spectrum_asks_about_the_phase():
    h, params = hamiltonian("Yb3+")
    data = epr_sets(h, params, 1)[0]
    data.y = -data.y
    result = DataFit(h, data, params, free=["B20"]).fit("lm", start={"B20": params["B20"]})
    assert result.state == "failed" or result.misfit
    assert "phase" in result.state_text


def test_the_width_of_an_epr_line_is_said_to_be_the_one_at_half_height():
    data = ds.EPRSpectrum([0.1, 0.2, 0.3], [0.0, 1.0, 0.0], 9.6, 4.0, width=4.0)
    assert "half height" in " ".join(data.notes)


def test_a_misfit_with_the_right_phase_does_not_ask_about_it():
    h, params = hamiltonian("Yb3+")
    data = epr_sets(h, params, 1, width=3.0)        # the width held 25 % too small
    result = DataFit(h, data, params, free=["B20"]).fit("lm", start={"B20": params["B20"]})
    assert result.misfit and "phase" not in result.state_text


def test_a_width_in_ghz_of_a_large_g_is_not_held_at_its_limit():
    """A doublet with g = 18: its line of 4 mT is 1 GHz wide, a free electron's 0.11 GHz."""
    h = Hamiltonian(Ion("Er3+", basis="multiplet"), PointGroup("D2d"))
    params = {"B20": -400.0, "B40": -200.0, "B44": 150.0, "B60": 0.0, "B64": 0.0}
    B = np.linspace(0.0, 0.1, 201)
    y = field_swept_spectrum(independent_system(h, params), 9.5, B, (0, 0, 1), width_GHz=1.0,
                             derivative=True, T=5.0)
    y = y / np.abs(y).max() + 0.01 * np.random.default_rng(1).normal(size=len(B))
    data = ds.EPRSpectrum(B, y, 9.5, 5.0, 0.01, direction="z", width_unit="GHz", name="epr")
    result = DataFit(h, data, params, free=["B20"]).fit(n_starts=4)
    assert not result.misfit
    assert result.values["epr.width"] == pytest.approx(1.0, abs=0.02)
    assert result.values["B20"] == pytest.approx(-400.0, abs=2.0)
    assert result.errors["epr.width"] > 0
