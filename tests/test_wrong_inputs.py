"""Wrong inputs: a sentence or a correct result, never a silent wrong number; before a fit what
looks wrong, after a misfit a known factor that explains it. The numbers in the comments are the
rows of the inventory of wrong inputs of version 1.3."""
import json
import logging
import re
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from starkfield import Hamiltonian, Ion, PointGroup, check, cli, free_ion, headless
from starkfield.check import advice, explain
from starkfield.cli import main
from starkfield.constants import GHZ, K_B, MEV, MU_B
from starkfield.field import convert
from starkfield.fit import datasets as ds
from starkfield.fit.data import DataFit
from starkfield.io import parse_problem
from starkfield.magnetism import magnetization, powder_magnetization, susceptibility
from starkfield.neutron import Neutron
from starkfield.optical import from_wavenumber
from starkfield.recipe import Recipe

TRUTH = {"B20": 400.0, "B40": -800.0, "B44": -900.0, "B60": -23.0, "B64": -512.0}
YB = Hamiltonian(Ion("Yb3+"), PointGroup("D2d"))
P = free_ion("Yb3+") | TRUTH

PROBLEM = """
ion      Yb3+
group    D2d
free_ion LaF3
[parameters]
B20  400
B40  -800
"""


def refused(call, *words):
    with pytest.raises(ValueError) as error:
        call()
    for word in words:
        assert word in str(error.value)


def run(capsys, *args):
    code = main([str(a) for a in args])
    out = capsys.readouterr()
    return code, out.out, out.err


# ------------------------------------------------------------------ refusals without judgement

def test_a_field_above_any_magnet():                           # 2, 10
    B = np.linspace(5e3, 7e4, 8)
    refused(lambda: ds.Magnetization(B, np.ones(8), 2.0, 0.01), "70000 T", "oersted")
    refused(lambda: ds.Magnetization(B, np.ones(8), 2.0, 0.01, field_unit="T"), "gauss")
    assert len(ds.Magnetization(B, np.ones(8), 2.0, 0.01, field_unit="Oe")) == 8
    refused(lambda: ds.Susceptibility([2.0, 4.0], [1.0, 0.5], 0.01, field=2000.0), "2000 T")
    refused(lambda: ds.HeatCapacity([2.0, 4.0], [1.0, 0.5], 0.01, field=-5000.0), "5000 T")
    refused(lambda: ds.ResonanceFields([4390.0, 120.0], ["z", "x"], 9.4, 5.0, 0.01), "4390 T")
    refused(lambda: ds.Lines([1.0, 2.0], 0.1, B=5000.0, directions="z", T=2.0), "5000 T")
    refused(lambda: ds.EPRSpectrum([3000.0, 3400.0, 3800.0], [0.0, 1.0, 0.0], 9.4, 5.0, 0.1,
                                   direction="z"), "3800 T")


def test_a_field_that_only_pulsed_magnets_reach_is_asked_about():   # 2, 10
    y = np.linspace(1.0, 3.0, 8)
    says(mh(y, np.linspace(10.0, 120.0, 8)), "120 T", "pulsed", "oersted")
    silent(mh(y, np.linspace(10.0, 90.0, 8)))
    says(ds.Susceptibility(T, 2.5 / T, 0.01, field=120.0), "120 T")
    says(ds.HeatCapacity(T, T / 100, 0.01, field=120.0), "120 T")
    says(ds.ResonanceFields([439.0], ["z"], 9.4, 5.0, 0.01), "439 T", "mT")
    says(ds.Lines([1.0, 2.0], 0.1, B=150.0, directions="z", T=2.0), "150 T")
    says(ds.EPRSpectrum([300.0, 340.0, 380.0], [0.0, 1.0, 0.0], 9.4, 5.0, 0.1, direction="z"),
         "380 T")
    silent(ds.ResonanceFields([0.44], ["z"], 9.4, 5.0, 0.01))


def test_an_epr_frequency_that_is_asked_about_or_refused():      # 2
    def fields(f):
        return ds.ResonanceFields([0.1], ["z"], f, 5.0, 0.01)
    says(fields(9400.0), "9400 GHz", "MHz")
    says(fields(0.0094), "0.0094 GHz", "unit")
    for usual in (0.3, 9.4, 263.0, 600.0):
        silent(fields(usual))
    refused(lambda: fields(9.4e9), "MHz or Hz")
    refused(lambda: fields(25000.0), "refused")
    with pytest.raises(ValueError):
        fields(0.0)
    sweep = ds.EPRSpectrum([0.3, 0.34, 0.38], [0.0, 1.0, 0.0], 9400.0, 5.0, 0.1, direction="z")
    says(sweep, "MHz")
    refused(lambda: ds.EPRSpectrum([0.3, 0.34, 0.38], [0.0, 1.0, 0.0], 9.4e9, 5.0, 0.1,
                                   direction="z"), "refused")


def test_wave_vectors():                                        # 13
    E, y = np.linspace(-5.0, 60.0, 131), np.ones(131)
    make = lambda Q: ds.NeutronSpectrum(E, y, 10.0, 0.1, resolution=2.0, Ei=80.0, Q=Q)
    refused(lambda: make(-3.0), "cannot be negative", "-3")
    refused(lambda: make((-1.0, 2.0)), "cannot be negative")
    refused(lambda: make((5.0, 1.0)), "smaller first")
    assert len(make((1.0, 5.0))) and len(make((2.0, 2.0))) and len(make(0.0))


@pytest.mark.parametrize("line, words", [                        # 14
    ("temperature -5", ("temperature", "above 0")),
    ("temperature 0", ("temperature",)),
    ("k 90", ("orbital reduction", "90")),
    ("k 0", ("orbital reduction",)),
    ("field 0 0 10000", ("10000 T", "oersted")),
    ("field 0 0 1001", ("1001 T",)),
])
def test_numbers_that_cannot_be_meant_at_load(line, words):
    refused(lambda: parse_problem(PROBLEM.replace("[parameters]", line + "\n[parameters]")),
            *words)


def test_usual_values_are_read():
    lines = "temperature 4\nk 1.5\nfield 0 0 100\n[parameters]"
    problem = parse_problem(PROBLEM.replace("[parameters]", lines))
    assert (problem.temperature, problem.k, problem.field) == (4.0, 1.5, [0.0, 0.0, 100.0])


def test_bounds_written_the_wrong_way_round_are_said(caplog):    # 14
    text = PROBLEM.replace("B40  -800", "B40  -800 free 1000 -1000")
    with caplog.at_level(logging.WARNING):
        problem = parse_problem(text)
    assert problem.bounds["B40"] == [-1000.0, 1000.0]
    assert "bounds of B40" in caplog.text and "-1000 to 1000" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        parse_problem(PROBLEM.replace("B40  -800", "B40  -800 free -1000 1000"))
    assert "bounds" not in caplog.text


@pytest.mark.parametrize("command", [["levels"], ["spectrum", "--range", "0", "60", "--fwhm", "1",
                                                  "--temperature", "10"]])
def test_no_spin_orbit_is_refused_by_the_command_line(tmp_path, capsys, command):     # 7
    path = tmp_path / "p.txt"
    path.write_text(PROBLEM.replace("free_ion LaF3\n", ""))
    code, out, err = run(capsys, command[0], path, *command[1:])
    assert code == 1 and not out and "zeta" in err and "free_ion LaF3" in err
    path.write_text(PROBLEM.replace("[parameters]", "[parameters]\nzeta 0"))     # on purpose
    assert run(capsys, command[0], path, *command[1:])[0] == 0
    path.write_text(PROBLEM)
    assert run(capsys, command[0], path, *command[1:])[0] == 0


def test_no_spin_orbit_is_a_warning_in_python(caplog):
    problem = parse_problem(PROBLEM.replace("free_ion LaF3\n", ""))
    with caplog.at_level(logging.WARNING):
        problem.solve()
    assert "zeta" in caplog.text
    for text in ("ion Yb3+\nbasis multiplet\n[parameters]\nB20 400",   # nothing to leave out
                 "ion Yb2+\n[parameters]\nB20 400",                    # a full shell
                 "ion Cr3+\ngroup Oh\n[parameters]\nF2 60000\nF4 40000\nB40 30000"):
        assert parse_problem(text).no_spin_orbit() is None
    assert parse_problem("ion Cr3+\n[parameters]\nB20 400").no_spin_orbit()
    assert parse_problem("ion Er3+\n[parameters]\nF2 98000\nB20 400").no_spin_orbit()


def test_levels_and_spectrum_at_a_field_or_temperature_that_cannot_be(tmp_path, capsys):     # 10
    path = tmp_path / "p.txt"
    path.write_text(PROBLEM)
    code, _, err = run(capsys, "levels", path, "--field", "0", "0", "10000")
    assert code == 1 and "10000 T" in err
    code, _, err = run(capsys, "spectrum", path, "--range", "0", "60", "--fwhm", "1",
                       "--temperature", "-5")
    assert code == 1 and "above 0" in err


def test_convert_does_not_drop_a_value(capsys):                   # 9
    for ion in ("Gd3+", "Eu2+"):
        refused(lambda: convert({"B20": 200.0}, "starkfield", "stevens", Ion(ion, "multiplet")),
                "theta_2", "B20")
    refused(lambda: convert({"B60": 20.0}, "starkfield", "stevens", Ion("Sm3+")), "theta_6")
    assert convert({"B20": 0.0}, "starkfield", "stevens", Ion("Gd3+")) in ({}, {"B20": 0.0})
    assert convert({"B20": 200.0}, "starkfield", "stevens", Ion("Yb3+"))["B20"]
    code, out, err = run(capsys, "convert", "B20=200", "--to", "stevens", "--ion", "Gd3+")
    assert code == 1 and not out and "theta_2 is 0" in err


def test_a_direction_in_words():
    refused(lambda: ds.Magnetization([1.0], [2.0], 2.0, 0.1, direction="c"), "'c' is not known",
            "c axis is z")


# ------------------------------------------------------------------ advice before a fit

B = np.linspace(0.5, 7.0, 12)
T = np.array([2, 4, 6, 10, 15, 20, 30, 40, 50, 70, 90, 120, 150, 200, 250, 300.0])
EMU = 5584.94                               # emu/mol of one mu_B per ion


@pytest.fixture(scope="module")
def bulk():
    """(M(B) at 2 K in mu_B, chi(T) in emu/mol) of the Yb3+ field, with a little noise."""
    rng = np.random.default_rng(1)
    M = np.array([powder_magnetization(YB, P, 2.0, b) for b in B]) + 0.004 * rng.normal(size=12)
    chi = np.trace(susceptibility(YB, P, T), axis1=1, axis2=2) / 3
    return M, chi * (1 + 0.003 * rng.normal(size=16))


def mh(M, b=B, **kw):
    return ds.Magnetization(b, M, 2.0, kw.pop("sigma", 0.004), **kw)


def says(data, *words, problem=YB):
    out = advice(problem, data, P)
    assert any(all(w in text for w in words) for text in out), out


def silent(data, problem=YB):
    assert advice(problem, data, P) == []


def test_correct_data_give_no_advice(bulk):
    M, chi = bulk
    silent([mh(M), ds.Susceptibility(T, chi, 0.003 * chi)])
    silent([mh(M * EMU, unit="emu/mol", sigma=20.0, name="a"),
            ds.Susceptibility(T, chi * 4e-6 * np.pi, unit="m^3/mol"),
            ds.Susceptibility(T, chi * T, quantity="chiT", name="b"),
            ds.Susceptibility(T, 1 / chi, quantity="inverse", name="c"),
            mh(M, name="d", sigma=None)])


def test_a_moment_that_the_ion_cannot_have(bulk):                  # 12
    M, _ = bulk
    says(mh(M * EMU), "cannot exceed 4", "molar mass")
    says(mh(M / 1000, sigma=None), "times smaller")
    says(mh(-M, sigma=None), "against the field")
    silent(mh(M * EMU, scale=True, sigma=None))        # the amount of sample is not known


def test_chi_t_that_the_ion_cannot_have(bulk):                     # 12
    _, chi = bulk
    says(ds.Susceptibility(T, 1.5 * chi * 2, sigma=None), "emu K/mol", "at most 2.57")
    says(ds.Susceptibility(T, chi * 1000, sigma=None), "at most")
    says(ds.Susceptibility(T, chi / 1000, sigma=None), "stays below")
    silent(ds.Susceptibility(T, chi, sigma=None))


def test_columns_that_do_not_change():                            # 6
    says(ds.Magnetization(B, np.zeros(12), 2.0, 0.01), "all 12 values are 0")
    says(ds.Susceptibility(np.full(12, 10.0), np.linspace(0.1, 0.2, 12), 0.01),
         "same temperature")


def test_data_given_twice_and_copied_rows(bulk):                  # 11
    M, _ = bulk
    says([mh(M), mh(M, name="again")], "hold the same data")
    says(mh(np.repeat(M, 3), np.repeat(B, 3)), "exact copies")
    silent([mh(M, direction="x"), mh(M, direction="y", name="y")])   # equal by symmetry
    silent([mh(M), mh(M + 0.001, name="again")])


def test_errors_far_above_the_variation_and_a_flat_top(bulk):     # 14
    M, _ = bulk
    says(mh(M, sigma=30.0), "far larger than the whole variation", "percent")
    x = np.linspace(0.0, 100.0, 101)
    y = 2 * np.exp(-((x - 50) / 10) ** 2)
    says(ds.OpticalSpectrum(x + 10250, np.minimum(y, 1.0), 10.0, 0.01), "flat top")
    silent(ds.OpticalSpectrum(x + 10250, y, 10.0, 0.01))
    b = np.linspace(0.5, 14.0, 28)
    saturating = np.round(1.7 * np.tanh(b), 3)                 # rounded values end in equal ones
    silent(mh(saturating, b))
    says(mh(np.minimum(np.linspace(0.2, 2.4, 28), 1.5), b), "flat top")


def test_a_g_value_and_levels_that_cannot_be():                   # C246, C204, C224
    er = Hamiltonian(Ion("Er3+"), PointGroup("D2d"))
    says(ds.GValues([40.0, 3.0], ["z", "x"], 0.1), "g = 40", problem=er)
    silent(ds.GValues([17.5, 3.0], ["z", "x"], 0.1), er)
    says(ds.Levels({"2F7/2": [0.0, -5.0, 300.0]}, sigma=1.0, offset="ground"),
         "below the ground level")
    says(ds.Levels({"2F7/2": [0.0, 2000.0, 8000.0]}, sigma=1.0), "span 8000")
    says(ds.Levels({"2F7/2": [0.0, 0.0, 230.0, 230.0, 400.0, 400.0]}, sigma=1.0),
         "each doublet once")
    silent(ds.Levels({"2F7/2": [0.0, 231.0, 396.0, 491.0]}, sigma=1.0))


def test_energies_in_another_unit():                              # G605
    x = np.linspace(900.0, 1100.0, 201)
    y = np.exp(-((x - 980) / 3) ** 2)
    says(ds.OpticalSpectrum(x, y, 10.0, 0.01), "Is the axis in nm?")     # 980 as nm is a line
    says(ds.OpticalSpectrum(x + 2000, y, 10.0, 0.01), "no transition near")
    silent(ds.OpticalSpectrum(x + 400, y, 10.0, 0.01))        # could be lines inside a multiplet
    silent(ds.OpticalSpectrum(np.linspace(-20.0, 20.0, 201), y, 10.0, 0.01))     # detunings
    silent(ds.OpticalSpectrum(1e7 / x, y, 10.0, 0.01))
    E = np.linspace(-500.0, 8000.0, 100)
    says(ds.NeutronSpectrum(E, np.ones(100), 10.0, 0.1, Ei=1e5, resolution=200.0), "ueV")


def test_parameters_in_another_convention(tmp_path, capsys):      # 8
    path = tmp_path / "p.txt"
    path.write_text(PROBLEM.replace("B20  400\nB40  -800", "B20  0.9\nB40  -0.01"))
    code, _, err = run(capsys, "levels", path)
    assert code == 0 and "check the input" in err and "Stevens" in err
    path.write_text(PROBLEM)
    assert run(capsys, "levels", path)[2] == ""


def test_the_fit_shows_advice_apart_from_warnings(bulk):
    M, _ = bulk
    result = DataFit(YB, [mh(M), mh(M, name="again")],
                     {k: v for k, v in P.items() if k not in ("B20", "B40")},
                     free=["B20", "B40"]).fit(method="lm", start={"B20": 400.0, "B40": -800.0})
    assert "hold the same data" in result.advice[0]
    assert not any("same data" in w for w in result.warnings)
    assert "Check the input" in result.summary() and result.to_dict()["advice"]


# ------------------------------------------------------------------ claims of a result

def fit(sets, start=True, **kw):
    free = ["B20", "B40"]
    model = DataFit(YB, sets, {k: v for k, v in P.items() if k not in free}, free=free)
    if start:
        return model.fit(method="lm", start={"B20": 400.0, "B40": -800.0}, **kw)
    return model.fit(n_starts=4, **kw)


def test_as_many_unknowns_as_data():                              # 2, dof = 0
    g = YB.solve(P).g_tensor(0)
    b = [0.0714477 * 9.4 / float(g.along(n)) for n in ([0, 0, 1], [1, 0, 0])]
    result = fit([ds.ResonanceFields(b, ["z", "x"], 9.4, 5.0, 0.001)])
    assert result.dof == 0 and any("as many unknowns as data" in w for w in result.warnings)


def test_a_spectrum_of_noise_says_nothing():                      # 4
    x = np.linspace(10050.0, 11050.0, 501)
    y = 0.004 * np.random.default_rng(9).normal(size=501)
    result = fit([ds.OpticalSpectrum(x, y, 100.0, 0.004)], start=False)
    assert any("hardly shows the crystal field" in w for w in result.warnings)


def test_a_one_percent_error_of_the_size_is_stated(bulk):          # 1
    _, chi = bulk
    result = fit([ds.Susceptibility(T, chi, 0.003 * chi)])
    note = next(n for n in result.notes if "1% error in the size" in n)
    name = note.split(" would move ")[1].split()[0]
    stated = float(note.split(" by roughly ")[1].split(",")[0])
    moved = fit([ds.Susceptibility(T, 1.01 * chi, 0.003 * chi)]).values[name]
    assert abs(moved - result.values[name]) == pytest.approx(stated, rel=0.25)
    # no such note where the size is fitted, or where 1 % is far inside the errors
    assert not any("error in the size" in n for n in
                   fit([ds.Susceptibility(T, chi, 0.003 * chi, scale=True)]).notes)
    assert not any("error in the size" in n for n in
                   fit([ds.Susceptibility(T, chi, 0.3 * chi)]).notes)


def test_scatter_that_grows_with_the_signal():                    # 6
    t = np.linspace(2.0, 300.0, 120)
    clean = np.trace(susceptibility(YB, P, t), axis1=1, axis2=2) / 3
    rng = np.random.default_rng(3)
    for noise, grows in ((0.002 * clean, True), (0.0005 * np.ones(120), False)):
        result = fit([ds.Susceptibility(t, clean + noise * rng.normal(size=120))])
        assert any("grows with the signal" in w for w in result.warnings) == grows
    # exact data have nothing but rounding left: no noise, so nothing grows
    x = np.linspace(-20.0, 70.0, 300)
    y = Neutron(YB.solve(P)).spectrum(x, 10.0, 100.0, 3.0)
    result = fit([ds.NeutronSpectrum(x, y, 10.0, Ei=100.0, resolution=3.0)])
    assert not any("grows with the signal" in w for w in result.warnings)


# ------------------------------------------------------------------ explain after a misfit

def causes(sets):
    result = fit(sets, start=False)
    return result, explain(result, max_seconds=300)


def test_a_field_given_in_the_wrong_unit(bulk):
    M, chi = bulk
    result, out = causes([mh(M, field_unit="mT", sigma=None, name="mh"),
                          ds.Susceptibility(T, chi, 0.003 * chi)])
    assert any("'mh'" in t and "in tesla, not mT" in t for t in out), out


def test_a_factor_of_four_pi(bulk):
    M, chi = bulk
    result, out = causes([mh(M), ds.Susceptibility(T, chi / (4 * np.pi), None)])
    assert any("4 pi" in t for t in out), out


def test_energies_of_a_neutron_cut_in_wavenumbers():
    s = YB.solve(P)
    E = np.linspace(-10.0, 80.0, 301)
    y = Neutron(s).spectrum(E, 10.0, 100.0, 2.0)
    sigma = 0.003 * y[E > 5].max()
    y = y + sigma * np.random.default_rng(10).normal(size=301)
    cut = ds.NeutronSpectrum(E * 8.065544, y, 10.0, sigma, Ei=806.5544, resolution=16.13)
    result, out = causes([cut])
    assert any("cm^-1, not meV" in t for t in out), out


def test_an_elastic_line_of_another_shape():                      # v13_elastic, minor
    s = YB.solve(P)
    E = np.linspace(-20.0, 80.0, 401)
    y = Neutron(s).spectrum(E, 10.0, 100.0, 2.0)
    sigma = 0.003 * y[E > 5].max()
    y = y + y[E > 5].max() / (1 + (E / 1.5) ** 2)                   # Lorentzian wings
    y = y + sigma * np.random.default_rng(2).normal(size=401)
    result = fit([ds.NeutronSpectrum(E, y, 10.0, sigma, Ei=100.0, resolution=2.0)])
    assert "neutron" in result.misfit and result.state != "failed"
    out = explain(result, max_seconds=1)
    assert any("window around the elastic" in t and "Lorentzian" in t for t in out), out


def test_errors_given_far_too_large(bulk):                        # 52, 53
    M, chi = bulk
    result = fit([ds.Susceptibility(np.tile(T, 2), np.tile(chi, 2) + 1e-6 * np.arange(32), 0.3)])
    out = explain(result)
    assert any("closer to the data than their given errors" in t for t in out), out


def test_no_cause_is_named_for_a_right_fit(bulk):
    M, chi = bulk
    result = fit([mh(M), ds.Susceptibility(T, chi, 0.003 * chi)])
    (only,) = explain(result)
    assert "No set is missed" in only and "can still rest on one" in only


@pytest.mark.parametrize("line", ["lifetimes 1.2", "[branching]\n0.3", "oscillator_strengths 1e-6"])
def test_intensity_data_are_refused_with_their_tool(line):        # E468-470
    refused(lambda: parse_problem(PROBLEM.replace("[parameters]", line + "\n[parameters]")),
            "fit.intensity")


@pytest.mark.parametrize("name", ["er", "Er", "Er(III)", "ErIII", "Er^3+", "Er³⁺", "Er+++", "Er 3+",
                                  "Er3"])
def test_an_ion_spelled_another_way_is_suggested(name):          # D301-313
    refused(lambda: Ion(name), "unknown ion", "Did you mean 'Er3+'?")


@pytest.mark.parametrize("name", ["b20", "B_2^0", "B20:"])
def test_a_parameter_spelled_another_way_is_suggested(name):     # D344, D345, D360
    refused(lambda: YB.resolve(free_ion("Yb3+") | {name: 400.0}), "did you mean B20?")


def test_a_unit_in_the_wrong_case_is_suggested():               # C207
    refused(lambda: parse_problem(PROBLEM.replace("[parameters]", "unit mev\n[parameters]")),
            "did you mean 'meV'?")


def test_an_ion_with_a_full_shell_has_nothing_to_fit():         # C261
    refused(lambda: DataFit(Hamiltonian(Ion("Yb2+"), PointGroup("D2d")),
                            [ds.Susceptibility(T, np.ones(len(T)), 0.01)], {}),
            "Yb2+", "nothing to fit")


@pytest.mark.parametrize("kind", ["lifetimes", "branching-ratios", "oscillator-strengths"])
def test_a_recipe_for_intensity_data_names_the_tool(kind):       # E462-464
    refused(lambda: Recipe.from_dict({"kind": kind, "columns": {}}), "fit.intensity")


def test_a_spectrum_too_short_for_a_width_is_said():             # E416
    spectrum = ds.OpticalSpectrum([10200.0, 10250.0, 10300.0], [0.0, 1.0, 0.0], 10.0, 0.01)
    refused(lambda: fit([spectrum]), "too few points")


# ------------------------------------------------------------------ round two: sentences true for
# right data too

def test_a_wrong_ion_is_named_beside_wrong_amounts(bulk):
    _, chi = bulk
    er = Hamiltonian(Ion("Er3+", "multiplet"), PointGroup("D2d"))
    result = DataFit(er, [ds.Susceptibility(T, chi, 0.003 * chi)], free=list(TRUTH)).fit(n_starts=4)
    out = explain(result, max_seconds=300)
    assert result.misfit or result.state == "failed"
    assert any("another" in t and "ion" in t for t in out), out
    for t in out:                               # never an amount or a unit alone
        if "two magnetic ions" in t or "times what the model" in t:
            assert "another ion or an impurity" in t


def test_chi_t_of_another_ion_is_a_question():
    yb = Hamiltonian(Ion("Yb3+", "multiplet"), PointGroup("D2d"))
    free = check._Free(yb)
    t = np.linspace(2.0, 300.0, 40)
    said = check._other_ion(ds.Susceptibility(t, 11.48 / t), free)
    assert "Er3+" in said and "Is the ion right" in said and "impurity" in said
    assert check._other_ion(ds.Susceptibility(t, 2.55 / t), free) is None      # its own
    assert check._other_ion(ds.Susceptibility(t, 5.0 / t), free) is None       # nobody's
    assert check._other_ion(ds.Susceptibility(t[:15], 11.48 / t[:15]), free) is None   # cold


def test_a_mistake_that_all_bulk_sets_share(bulk):
    M, chi = bulk
    result, out = causes([mh(2 * M, sigma=0.008, name="mh"),
                          ds.Susceptibility(T, 2 * chi, 0.006 * chi, name="chi")])
    assert result.misfit or result.state == "failed"
    assert len(out) == 2 and "'mh' and 'chi' are all 2 times" in out[0], out
    assert "another ion or an impurity" in out[0] and "two magnetic ions" in out[0]
    assert out[0].index("wrong amount") < out[0].index("another ion") and "cannot" in out[-1]


def test_chi_t_declared_as_chi(bulk):
    _, chi = bulk
    wrong = ds.Susceptibility(T, chi * T, 0.003 * chi * T)
    says(wrong, "chi rises with temperature", "chi T or 1/chi")
    result, out = causes([wrong])
    assert any("the values given as chi are chi T" in t for t in out), out
    says(ds.Susceptibility(T, 1 / chi), "chi rises with temperature")
    silent(ds.Susceptibility(T, chi * T, quantity="chiT"))


def test_exchanged_columns_of_t_and_chi():
    t = np.linspace(2.0, 300.0, 30)
    says(ds.Susceptibility(2.57 / t, t), "columns of T and chi exchanged")
    cold = np.linspace(0.05, 1.0, 30)                              # right data at millikelvin
    silent(ds.Susceptibility(cold, 7.0 / cold, direction="z"))


def test_the_search_for_causes_keeps_its_time(bulk):
    M, chi = bulk
    result = fit([mh(M, field_unit="mT", sigma=None, name="mh"),
                  ds.Susceptibility(T, chi)], start=False)
    begin = time.perf_counter()
    out = explain(result, max_seconds=1.0)
    assert time.perf_counter() - begin < 2.0
    assert "Not every known mistake was tried within 1 s." in out
    with pytest.raises(ValueError):
        explain(result, max_seconds=0)


def test_the_command_line_searches_only_when_asked(tmp_path, capsys, monkeypatch):
    energies = YB.solve(P).energies
    meV = " ".join(f"{v / MEV:.3f}" for v in np.unique(np.round(energies - energies[0], 3))[:4])
    path = tmp_path / "p.txt"
    path.write_text("ion Yb3+\ngroup D2d\nfree_ion LaF3\nsigma 1\n[parameters]\nB20 400 free\n"
                    "B40 -800 free\nB44 -900\nB60 -23\nB64 -512\n[levels]\n"
                    f"2F7/2: {meV}\n")
    calls = []
    real = check.explain
    monkeypatch.setattr(check, "explain", lambda *a, **k: calls.append(1) or real(*a, **k))
    code, out, err = run(capsys, "fit", path)
    assert code == 0 and not calls and "With --explain" in out and "120 s" in out
    code, out, err = run(capsys, "fit", path, "--explain")
    assert code == 0 and calls and "trying the known mistakes" in err
    assert out.index("possible causes") > out.index("B20") and "meV" in out
    code, out, err = run(capsys, "fit", path, "--explain", "--json")
    assert code == 1 and "meV" in json.loads(out)["possible_causes"][0]     # 1: the model misses

    def stopped(*a, **k):
        raise KeyboardInterrupt
    monkeypatch.setattr(check, "explain", stopped)
    code, out, err = run(capsys, "fit", path, "--explain", "--out", tmp_path / "r.txt")
    assert code == 0 and "the result stands" in err and "B20" in (tmp_path / "r.txt").read_text()


def test_explain_without_a_misfit_runs_and_announces_no_search(tmp_path, capsys):
    energies = YB.solve(P).energies
    cm = " ".join(f"{v:.3f}" for v in np.unique(np.round(energies - energies[0], 3))[:4])
    path = tmp_path / "p.txt"
    path.write_text("ion Yb3+\ngroup D2d\nfree_ion LaF3\nsigma 1\n[parameters]\nB20 400 free\n"
                    "B40 -800 free\nB44 -900\nB60 -23\nB64 -512\n[levels]\n"
                    f"2F7/2: {cm}\n")
    code, out, err = run(capsys, "fit", path, "--explain")
    assert code == 0 and "can still rest on one" in out and "trying" not in err, (out, err)
    code, out, err = run(capsys, "fit", path, "--explain", "--json")
    assert code == 0 and "can still rest on one" in json.loads(out)["possible_causes"][-1]


def test_a_trial_counts_only_if_nothing_is_missed_and_the_miss_is_halved(bulk, monkeypatch):
    M, chi = bulk
    result = fit([mh(M, field_unit="mT", name="mh"), ds.Susceptibility(T, chi, 0.003 * chi)],
                 start=False)
    search = check._Search(result, ["mh"], 4)
    old = search.old["mh"]
    sets = {s.name: s for s in search.data}

    def answers(good, left):
        return lambda *a: (good, left, {}, 1.0, {}, {})

    for good, left, accepted in ((True, 0.49, True), (True, 0.51, False), (False, 0.01, False)):
        monkeypatch.setattr(check, "_trial", answers(good, {"mh": left * old,
                                                            "susceptibility": 1e9}))
        assert (search.repairs({"mh": sets["mh"]}, "x") is not None) == accepted
    for left, accepted in ((0.49, True), (0.51, False)):   # a set that was not missed may stay as
        monkeypatch.setattr(check, "_trial",               # it is, if the missed one comes closer
                            answers(True, {"mh": left * old, "susceptibility": 1e9}))
        found = search.repairs({"susceptibility": sets["susceptibility"]}, "x")
        assert (found is not None) == accepted


def test_every_trial_applies_its_factor():
    t, y = np.linspace(2.0, 90.0, 9), np.linspace(1.0, 2.0, 9)
    mag = ds.Magnetization(y, y, 2.0, 0.1)
    for (text, make), factor in zip(check._units(mag), (1e-4, 1e-3, 0.1, 1e4, 1e3), strict=False):
        np.testing.assert_allclose(make().B, mag.B * factor, err_msg=text)
    for quantity, factors in (("chi", (1 / t, 1 / y**2)), ("chiT", (t,)), ("inverse", (None,))):
        chi = ds.Susceptibility(t, y, 0.1, quantity=quantity)
        trials = check._units(chi)
        celsius = trials.pop()
        np.testing.assert_allclose(celsius[1]().T, t + 273.15)
        assert len(trials) == len(factors)
        for (text, make), factor in zip(trials, factors):
            new = make()
            wanted = y if factor is None else chi.y * factor      # y: 1/chi read as chi
            np.testing.assert_allclose(new.y, wanted, err_msg=text)
            assert np.all(new.shape > 0)
    fields = ds.ResonanceFields(y, ["z"] * 9, 9.4, 5.0, 0.01)
    for (_, make), factor in zip(check._units(fields), (1e-3, 1e-4), strict=True):
        np.testing.assert_allclose(make().y, y * factor)
    cut = ds.NeutronSpectrum(t, y, 10.0, 0.1, resolution=2.0, Ei=100.0)
    for (_, make), factor in zip(check._units(cut), (1 / MEV, K_B / MEV), strict=True):
        new = make()
        np.testing.assert_allclose(new.x, cut.x * factor)
        assert new.Ei == pytest.approx(100.0 * factor)
    levels = ds.Levels({"2F7/2": [0.0, 100.0]}, sigma=1.0)
    for (_, make), factor in zip(check._units(levels), (MEV, K_B), strict=True):
        np.testing.assert_allclose(make().y, levels.y * factor)
    spectrum = ds.OpticalSpectrum(t + 10000, y, 10.0, 0.01)
    *scaled, inverted, angstrom = check._units(spectrum)
    for (_, make), factor in zip(scaled, (1 / 1.000277, 1.000277, MEV), strict=True):
        np.testing.assert_allclose(make().x, spectrum.x * factor)
    np.testing.assert_allclose(np.sort(inverted[1]().x), np.sort(1e7 / spectrum.x))
    np.testing.assert_allclose(np.sort(angstrom[1]().x), np.sort(1e8 / spectrum.x))
    emu = 5584.94
    for kind, factors in ((ds.Magnetization, (emu, 1 / emu, 1e3, 1e-3, 2, 0.5)),
                          (ds.Susceptibility, (4e-6 * np.pi, 1 / (4e-6 * np.pi), 4 * np.pi,
                                               1 / (4 * np.pi), 1e3, 1e-3, 2, 0.5)),
                          (ds.HeatCapacity, (1e3, 1e-3))):
        np.testing.assert_allclose([f for f, _ in check._FACTORS[kind]], factors, rtol=1e-4)


def test_a_factor_is_named_only_within_three_per_cent():
    chi = ds.Susceptibility([2.0, 4.0], [1.0, 0.5], 0.1)
    assert "would fit a formula unit with two magnetic ions" in check._factor_text([chi], 2.05)
    assert check._factor_text([chi], 2.07) == ""


def test_the_limits_of_a_cut_of_a_heat_capacity_and_of_g():
    E = np.linspace(-5.0, 60.0, 131)
    y = np.exp(-((E - 30) / 3) ** 2)
    silent(ds.NeutronSpectrum(E, y, 10.0, 0.1, resolution=2.0, Ei=4900.0))
    says(ds.NeutronSpectrum(E, y, 10.0, 0.1, resolution=2.0, Ei=5100.0), "ueV")
    t = np.linspace(2.0, 15.0, 9)
    silent(ds.HeatCapacity(t, 90 + t, 1.0, lattice=True))   # more entropy than Yb3+ holds
    says(ds.HeatCapacity(t, 110 + t, 1.0), "J/(mol K) below 20 K", "host")
    nd = Hamiltonian(Ion("Nd3+"), PointGroup("D2d"))     # 4I9/2: g up to 6.5, 4I15/2: 18
    for g, level, fine in ((7.0, 0, True), (7.5, 0, False), (16.0, ("4I15/2", 0), True),
                           (21.0, ("4I15/2", 0), False), (16.0, 3, True)):
        said = advice(nd, ds.GValues([g], ["z"], 0.01, level=level), P)
        assert (not said) == fine, (g, level, said)


def test_a_flat_top_is_a_cut_and_nothing_else():
    x = np.linspace(10200.0, 10300.0, 501)
    y = np.exp(-((x - 10250) / 30) ** 2)
    silent(ds.OpticalSpectrum(x, np.round(y, 2), 10.0, 0.01))          # rounded, not cut
    says(ds.OpticalSpectrum(x, np.round(np.minimum(y, 0.7), 2), 10.0, 0.01), "flat top")
    counts = np.random.default_rng(1).poisson(0.15, 501).astype(float)
    silent(ds.OpticalSpectrum(x, counts, 10.0, 1.0))
    b = np.arange(0.0, 8.0)
    ising = np.r_[0.0, 8.7, np.full(6, 9.0)]
    silent(mh(ising, b, direction="z"), Hamiltonian(Ion("Dy3+", "multiplet"), "D3d"))


def test_noise_about_zero_is_not_against_the_field():
    b = np.linspace(0.5, 7.0, 40)
    eu = Hamiltonian(Ion("Eu3+", "multiplet"), PointGroup("D2d"))
    for seed in range(20):
        noise = 1e-4 * np.random.default_rng(seed).normal(size=40)
        assert not any("against" in t for t in advice(eu, ds.Magnetization(b, noise, 2.0), {}))
    says(mh(-0.1 * b, b, sigma=None), "against the field")


def test_absolute_energies_and_sweeps_up_and_down():
    silent(ds.Levels({"2F7/2": [-150.0, 80.0, 200.0, 300.0]}, sigma=1.0, offset=None))
    b = np.linspace(0.5, 7.0, 20)
    m = 1.5 * np.tanh(b / 3)
    silent(mh(np.r_[m, m[::-1]], np.r_[b, b[::-1]]))
    says(mh(np.r_[m, m], np.r_[b, b]), "exact copies")


def test_ferromagnets_and_hosts_are_named():
    t = np.linspace(100.0, 300.0, 30)
    dy = Hamiltonian(Ion("Dy3+", "multiplet"), PointGroup("D2d"))
    assert any("ferromagnetic" in s for s in advice(dy, ds.Susceptibility(t, 14.17 / (t - 60)), {}))
    says(ds.Susceptibility(t, 2.57 / t - 0.1), "diamagnetism", "host")


def test_the_size_note_holds_with_a_background(bulk):
    _, chi = bulk
    def one(values):
        return fit([ds.Susceptibility(T, values, 0.003 * chi, chi0=True)])
    result = one(chi)
    notes = [n for n in result.notes if "1% error in the size" in n]
    if notes:
        name = notes[0].split(" would move ")[1].split()[0]
        stated = float(notes[0].split(" by roughly ")[1].split(",")[0])
        moved = one(1.01 * chi).values[name]
        assert abs(moved - result.values[name]) == pytest.approx(stated, rel=0.5)


def test_weak_broad_lines_show_the_crystal_field():
    energies = YB.solve(P).energies
    upper = [v for v in np.unique(np.round(energies - energies[0], 3)) if 9500 < v < 12000]
    x = np.linspace(10000.0, 11500.0, 3000)
    for width, seed in ((150.0, 1), (150.0, 2), (60.0, 1)):
        lines = sum(0.6 * np.exp(-4 * np.log(2) * ((x - u) / width) ** 2) for u in upper)
        y = lines + np.random.default_rng(seed).normal(size=3000)
        result = fit([ds.OpticalSpectrum(x, y, 4.0, 1.0, fwhm=width)])
        assert not any("hardly shows" in w for w in result.warnings)


def test_close_ions_and_cerium_are_not_asked_about():
    t = np.linspace(2.0, 300.0, 40)
    nd = check._Free(Hamiltonian(Ion("Nd3+", "multiplet"), PointGroup("D2d")))
    assert check._other_ion(ds.Susceptibility(t, 1.52 / t), nd) is None     # Pr3+ has 1.60
    ce = check._Free(Hamiltonian(Ion("Ce3+"), PointGroup("D2d")))
    assert check._other_ion(ds.Susceptibility(t, 1.57 / t), ce) is None


def test_sets_that_are_off_by_their_own_factors(bulk, monkeypatch):
    M, chi = bulk
    result = fit([mh(M, field_unit="mT", name="mh"), ds.Susceptibility(T, chi, 0.003 * chi)],
                 start=False)
    search = check._Search(result, ["mh"], 4)
    search.data = [mh(M, name="mh"), ds.Susceptibility(T, chi, name="chi")]
    search.old = {"mh": 1.0, "susceptibility": 1.0}
    search.candidates = lambda sets: []

    def repairs(new, unit, n_starts=0):         # only with both sets left free
        free = len(new) == 2 and all(s.scale for s in new.values())
        return cause(1.0, mh=0.2, chi=0.3) if free else None

    monkeypatch.setattr(search, "repairs", repairs)
    out = []
    search.causes([], out)
    assert "0.2 times ('mh') and 0.3 times ('chi')" in out[0] and "another ion" in out[0]


def test_an_ising_axis_at_low_temperatures_is_not_taken_for_exchanged_columns():
    t = np.geomspace(0.01, 5.0, 25)
    silent(ds.Susceptibility(t, 5.0 / t, direction="z"))
    t = np.linspace(2.0, 300.0, 60)                  # exchanged, with exchange in the values
    says(ds.Susceptibility(2.57 / (t + 3.0), t), "columns of T and chi exchanged")


def _result(residual, n, **more):
    """A stand-in for a result with one set: what the rules on a result look at."""
    class Set(SimpleNamespace):
        def __len__(self):
            return n

    name = more.pop("name", "set")
    data = Set(name=name, known=more.pop("known", True), y=np.zeros(n),
               to_data=lambda y: np.linspace(0.0, 1.0, n), curves=lambda: [np.arange(n)])
    problem = SimpleNamespace(data=[data], level_problems={}, scales={name: 1.0},
                              slices=lambda: {name: slice(0, n)},
                              residual=lambda x, match=None: residual,
                              calculated=lambda x, s: np.arange(1.0, n + 1))
    context = [SimpleNamespace(best=SimpleNamespace(match=None))]
    return problem, SimpleNamespace(problem=problem, x=np.zeros(1), context=context,
                                    misfit={}, state="local", **more)


@pytest.mark.parametrize(("n", "ratio", "said"), [(90, 3.0, True), (90, 1.5, False),
                                                  (26, 3.0, False)])
def test_the_scatter_grows_only_clearly_and_surely(n, ratio, said):
    third = (n - 2) // 3
    size = np.r_[np.ones(n - third - 1), np.full(third + 1, ratio)]
    wobble = 1 + 0.02 * np.random.default_rng(1).normal(size=n)
    problem, result = _result(size * wobble * (-1.0) ** np.arange(n), n, known=False)
    assert bool(check._grows(problem, result)) == said


def test_given_errors_are_doubted_only_when_far_too_large():
    for chi2, said in ((9.0, False), (0.3, True)):
        _, result = _result(np.zeros(30), 30, sets={"set": (chi2, 30)})
        assert bool(check._scatter_text(result)) == said


def test_the_window_is_named_only_when_the_misfit_stands_there():
    x = np.linspace(-20.0, 60.0, 81)
    near = np.abs(x) < 2.0
    for share, said in ((0.3, False), (0.8, True)):
        r = np.where(near, np.sqrt(share / near.sum()), np.sqrt((1 - share) / (~near).sum()))
        _, result = _result(r, len(x), name="cut")
        result.misfit = {"cut": 10.0}

        class Cut(SimpleNamespace):
            def __len__(self):
                return len(x)

        cut = Cut(name="cut", x=x, elastic="exclude", _cut=(0.0, 1.0))
        assert bool(check._window_text(result, cut)) == said
        result.state = "failed"                     # a failed fit says nothing on the line shape
        assert check._window_text(result, cut) is None


@pytest.mark.parametrize(("part", "said"), [
    (lambda a: a - 20 * a**2, 0.013), (lambda a: a - 40 * a**2, None),
    (lambda a: a - 80 * a**2, None),
    # the second step confirms the first, but the first is 1.6 times the linear estimate
    (lambda a: np.interp(a, [0.0, 0.01, 0.016, 1.0], [0.0, 0.004, 0.01, 1.0]), None)])
def test_the_size_note_is_left_out_where_the_linear_estimate_fails(part, said):
    """The model y (1 + part(a)): a 1 % error of the size moves a by 0.01 to first order."""
    t = np.linspace(2.0, 300.0, 20)
    s = ds.Susceptibility(t, 2.0 / t, 0.02 / t)
    sigma = 0.02 / t
    problem = SimpleNamespace(
        data=[s], names=["a"], ham_names=["a"], lo=np.array([-1.0]), hi=np.array([1.0]),
        slices=lambda: {s.name: slice(0, 20)},
        solved=lambda x, s: SimpleNamespace(sigma=sigma, basis=np.zeros((20, 0))),
        residual=lambda x, match=None: s.y * part(x[0]) / sigma)
    result = SimpleNamespace(x=np.zeros(1), covariance=np.array([[1e-8]]),
                             optimality=SimpleNamespace(active=[]),
                             context=[SimpleNamespace(best=SimpleNamespace(match=None))])
    notes = check._scale_note(problem, result, (s.y / sigma)[:, None])
    assert notes == [] if said is None else f"by roughly {said:g}," in notes[0]


def test_trials_of_units_that_make_right_data_less_likely_are_left_out(bulk):
    M, chi = bulk
    search = check._Search.__new__(check._Search)
    search.free, search.params = check._Free(YB), P
    search.result = SimpleNamespace(problem=SimpleNamespace(hamiltonian=YB))
    assert search.candidates([mh(M)]) == []


def test_exchange_at_low_temperatures_is_not_against_the_free_ion():
    t = np.linspace(2.0, 300.0, 30)
    silent(ds.Susceptibility(t, np.where(t < 100, 5.0, 2.3) / t))
    cold = check._Free(YB)
    assert check._score(ds.Susceptibility(t, 0.8 / t), cold) == 0.0
    assert check._score(ds.Susceptibility(t, 0.02 / t), cold) > 0.0


def test_the_limits_of_the_rules():
    b = np.linspace(0.5, 7.0, 12)
    noisy_zero = -0.002 * np.linspace(0.5, 1.5, 12)        # all negative, within 3 sigma
    silent(ds.Magnetization(b, noisy_zero, 2.0, 0.004))
    silent(mh(-0.1 * b[:7], b[:7], sigma=None))            # too few points without a sigma
    nd = Hamiltonian(Ion("Nd3+"), PointGroup("D2d"))
    assert advice(nd, ds.GValues([7.5], ["z"], 0.01, level=("4I9/2", 0)), P)
    t = np.linspace(1.0, 300.0, 60)                        # exchanged columns need values > 1.5
    silent(ds.Susceptibility(2.57 / t, t))
    tm = Hamiltonian(Ion("Tm3+", "multiplet"), PointGroup("D2d"))
    t = np.linspace(2.0, 300.0, 40)                        # a non-Kramers ion may rise
    silent(ds.Susceptibility(t, 0.004 * (1 + t / 100)), tm)
    far = np.linspace(7000.0, 7100.0, 201)
    line = np.exp(-((far - 7050) / 5) ** 2)
    silent(ds.OpticalSpectrum(far, line, 10.0, 0.01, shift=None))
    says(ds.OpticalSpectrum(far, line, 10.0, 0.01), "no transition near")
    silent(mh(np.tanh(b / 3), b, sigma=2.0))
    says(mh(np.tanh(b / 3), b, sigma=5.0), "far larger than")
    for frequency, fine in ((1500.0, False), (500.0, True), (0.05, False), (0.5, True)):
        said = advice(YB, ds.ResonanceFields([0.3], ["z"], frequency, 5.0, 0.001), P)
        assert (not said) == fine, (frequency, said)


def test_two_lines_that_merge_into_a_flat_top_are_not_cut():
    x = np.linspace(10200.0, 10300.0, 501)
    y = sum(np.exp(-0.5 * ((x - c) / 8.0) ** 2) for c in (10242.0, 10258.0))
    silent(ds.OpticalSpectrum(x, np.round(y / y.max(), 2), 10.0, 0.01))


def test_the_splitting_that_real_crystals_give():
    base = np.ptp(YB.solve(P).multiplets()[0].energies)
    for want, fine in ((3.0, False), (8.0, True), (5500.0, True), (7000.0, False)):
        scaled = {k: (v * want / base if k in TRUTH else v) for k, v in P.items()}
        span = np.ptp(YB.solve(scaled).multiplets()[0].energies)
        if abs(span / want - 1) < 0.2:           # J mixing bends the scale at large fields
            assert (not check._splitting(YB, scaled)) == fine, (want, span)


# ------------------------------------------------------------------ round three: nm read as cm^-1,
# several causes, and what the trials cannot see

def line_at(centre, width=15.0, **kw):
    x = np.linspace(centre - width, centre + width, 201)
    return ds.OpticalSpectrum(x, np.exp(-((x - centre) / 3.0) ** 2), 10.0, 0.01, **kw)


def test_an_axis_in_nm_read_as_wavenumbers_is_asked_about():
    says(line_at(980.0), "Is the axis in nm?", "10050 to 10363", "2F7/2 -> 2F5/2")
    silent(line_at(980.0, unit="nm"))                         # said to be nm: right as it is
    silent(line_at(700.0))                                    # below 800: not asked before a fit
    silent(line_at(1500.0))                                   # no line at 6667 cm^-1 either
    silent(line_at(980.0, shift=None))                        # an axis with a fitted shift
    stated = line_at(980.0)
    stated.unit_stated = True                                 # the file says cm^-1
    silent(stated)
    emission = ds.OpticalSpectrum(line_at(980.0).x, line_at(980.0).y, 10.0, 0.01,
                                  kind="emission", upper="2F5/2")
    says(emission, "2F5/2 -> 2F7/2", "Is the axis in nm?")
    er = Hamiltonian(Ion("Er3+"), PointGroup("D2d"))
    assert not advice(er, line_at(6500.0), free_ion("Er3+"))  # a line lies there in cm^-1
    u = Hamiltonian(Ion("U3+", "multiplet"), PointGroup("D2d"))     # lines inside up to 6000
    assert not any("in nm" in t for t in advice(u, line_at(980.0), {}))
    assert check._nm(line_at(650.0), er, free_ion("Er3+"), check._NM_ASKED)    # explain asks
    assert check._nm(line_at(650.0), er, free_ion("Er3+"), check._NM_FLOOR) is None


def test_a_file_that_states_its_unit_is_not_asked(tmp_path):
    x, y = np.linspace(965.0, 995.0, 121), np.exp(-((np.linspace(965, 995, 121) - 980) / 3) ** 2)
    rows = "\n".join(f"{a:.3f},{b:.6f}" for a, b in zip(x, y))
    for header, asked in (("Wavenumber (cm-1),Absorbance", False), ("x,Absorbance", True)):
        path = tmp_path / "s.csv"
        path.write_text(header + "\n" + rows + "\n")
        units = {} if not asked else {header.split(",")[0]: "cm^-1"}
        recipe = Recipe("optical-spectrum", columns={"energy": header.split(",")[0].split(" (")[0],
                                                     "signal": "Absorbance"},
                        units=units, options={"T": 10.0})
        data = recipe.apply(path)
        assert any("in nm" in t for t in advice(YB, data, P)) == asked, (header, data.unit_stated)


def test_without_a_misfit_explain_asks_about_nm_and_says_what_it_did_not_look_for():
    y = line_at(980.0).y + 0.01 * np.random.default_rng(1).normal(size=201)
    model = DataFit(YB, [ds.OpticalSpectrum(line_at(980.0).x, y, 10.0, 0.01)],
                    {k: v for k, v in P.items() if k not in TRUTH}, free=list(TRUTH))
    result = model.fit(n_starts=8)            # the model puts a level of 2F7/2 at 980 cm^-1
    assert not result.misfit
    out = explain(result)
    assert len(out) == 2 and "Is the axis in nm?" in out[0]
    assert "No set is missed" in out[1] and "can still rest on one" in out[1]


def cause(cost, unit=None, names=("mh",), **sizes):
    return check._Cause(cost, list(sizes or names), unit, sizes,
                        {n: (v, v) for n, v in sizes.items()})


def test_causes_that_the_data_do_not_decide_are_named_together():
    kOe, mT = cause(100.0, "the field is in kOe, not tesla"), cause(110.0, "the field is in mT, "
                                                                    "not tesla")
    both = check._undecided([mT, kOe])
    assert both == [kOe, mT]
    assert check._undecided([kOe, cause(126.0, "x")]) == [kOe]             # decided: 26 apart
    data = [mh(np.ones(3), np.ones(3), name="mh")]
    (text,) = check._cause_texts(both, data, stopped=False)
    assert "either (1) the field is in kOe" in text and " or (2) the field is in mT" in text
    assert "do not decide" in text and "within 25" in text
    one, two = cause(100.0, mh=2.0), cause(95.0, mh=2.0, chi=1.3)
    assert check._undecided([one, two]) == [one]                # one set more buys too little
    assert check._undecided([cause(120.0, mh=2.0), two]) == [two, cause(120.0, mh=2.0)]
    wide = check._Cause(1.0, ["mh"], None, {"mh": 2.0}, {"mh": (1.7, 2.4)})
    assert "about 2 times (between 1.7 and 2.4)" in check._cause_texts([wide], data, False)[0]
    (text,) = check._cause_texts([check._Cause(1.0, ["mh"], None)], data, False)
    assert "fit again with more starts" in text
    assert check._cause_texts([kOe], data, True)[0].startswith("Of the mistakes tried")
    assert check._alike(cause(1.0, mh=1.0, chi=2.0)) is None
    assert check._alike(cause(1.0, mh=2.0, chi=2.1)) == pytest.approx(2.05, rel=0.01)


def test_a_unit_of_the_field_is_not_named_before_all_were_tried(bulk, monkeypatch):
    from starkfield.fit._core import OutOfTime
    M, chi = bulk
    result = fit([mh(M, field_unit="mT", name="mh"), ds.Susceptibility(T, chi, 0.003 * chi)],
                 start=False)
    search = check._Search(result, ["mh"], 4)
    fields = [(f"the field is in {u}, not tesla", {"mh": None}) for u in ("mT", "kOe")]
    monkeypatch.setattr(search, "trials", lambda first: fields)
    for stop_after, named in ((1, False), (2, True)):
        calls = []

        def repairs(new, unit, calls=calls):
            if len(calls) == stop_after:
                raise OutOfTime
            calls.append(unit)
            return cause(1.0, unit)

        monkeypatch.setattr(search, "repairs", repairs)
        out = []
        if stop_after < len(fields):
            with pytest.raises(OutOfTime):
                search.causes([], out)
        else:
            search.causes([], out)
        assert bool(out) == named


def test_exchanged_columns_of_m_and_b_are_tried():
    b = np.linspace(0.5, 7.0, 14)
    M = np.array([powder_magnetization(YB, P, 2.0, v) for v in b])
    swapped = ds.Magnetization(M, b, 2.0, 0.02, name="mh")     # B := the moments, M := the fields
    (made,) = [make for text, make in check._units(swapped) if "exchanged" in text]
    np.testing.assert_allclose(made().B, b)
    np.testing.assert_allclose(made().y, M)
    emu = check._exchanged(ds.Magnetization(M, b, 2.0, 0.02, unit="emu/mol"))
    np.testing.assert_allclose(emu.B, b)                     # b was read as emu/mol, M as tesla
    np.testing.assert_allclose(emu.y * 5584.94, M, rtol=1e-4)
    sweep = ds.Magnetization(1.0, np.linspace(0.3, 1.0, 14), np.linspace(2, 30, 14))
    assert not any("exchanged" in text for text, _ in check._units(sweep))


def test_each_limit_of_the_rules_from_both_sides():
    T = np.r_[np.linspace(40.0, 149.0, 30), 200.0, 250.0, 300.0]     # chi T counts from 150 K
    free = check._Free(YB)
    chiT = np.where(T < 150, 11.48, 2.55)
    assert check._other_ion(ds.Susceptibility(T, chiT / T), free) is None
    rng = np.random.default_rng(3)                  # exchanged columns need an evenly set one
    t = np.linspace(8.0, 300.0, 40) + rng.uniform(-3.0, 3.0, 40)
    silent(ds.Susceptibility(2.57 / t, t))
    silent(ds.HeatCapacity(np.linspace(30.0, 80.0, 9), np.linspace(120.0, 180.0, 9), 1.0,
                           lattice=True))       # as a lattice: more entropy than Yb3+ holds
    sm = Hamiltonian(Ion("Sm3+", "multiplet"), PointGroup("D2d"))
    top = check._Free(sm).curie
    t = np.linspace(100.0, 300.0, 30)               # Van Vleck room of a light ion
    silent(ds.Susceptibility(t, (1.25 * top + 1e-3 * t) / t), sm)
    silent(ds.GValues([5.0], ["z"], 0.01), sm)      # g of a small J: bounded by L + 2 S
    er = Hamiltonian(Ion("Er3+"), PointGroup("D2d"))
    seen = [0.0, 40.0, 40.0, 90.0, 90.0, 150.0, 210.0, 280.0, 350.0, 420.0]
    silent(ds.Levels({"4I15/2": seen}, sigma=1.0), er)
    assert check._score(ds.Susceptibility(t, 3 * 2.57 / t), check._Free(YB)) > 1.0
    y = 0.01 * (1 + np.linspace(2.0, 300.0, 40) / 300)          # rises by a factor of two
    says(ds.Susceptibility(np.linspace(2.0, 300.0, 40), y), "chi rises")


@pytest.mark.parametrize(("gain", "said"), [(12.0, True), (16.0, False)])
def test_the_gain_of_a_crystal_field_grows_with_the_parameters(gain, said):
    n = 100
    s = ds.OpticalSpectrum(np.linspace(1e4, 1.1e4, n), np.ones(n), 10.0, 1.0, fwhm=5.0)
    count = 2 + len(s.parameters)                   # threshold 10 + 2 x count
    gain += 2 * (count - 2)
    curve = SimpleNamespace(curve=SimpleNamespace(terms=[]))
    problem = SimpleNamespace(data=[s], ham_names=["a", "b"], slices=lambda: {s.name: slice(0, n)},
                              solved=lambda x, s: curve,
                              residual=lambda x, match=None: np.ones(n),
                              bare_chi2=lambda x, s: n + gain * n / (n - count))
    result = SimpleNamespace(x=np.zeros(1), misfit={},
                             context=[SimpleNamespace(best=SimpleNamespace(match=None))])
    assert bool(check._no_line(problem, result)) == said


def test_noise_that_no_field_explains_does_not_count_as_repaired():
    t = np.linspace(2.0, 300.0, 40)
    noise = ds.Susceptibility(t, np.random.default_rng(5).uniform(0.5, 1.5, 40))
    result = fit([ds.Susceptibility(t, np.trace(susceptibility(YB, P, t), axis1=1, axis2=2) / 3,
                                    0.01)])
    good = check._trial(result, [noise], 3)[0]
    assert not good


def test_the_command_line_says_a_pulsed_field(tmp_path, capsys):
    path = tmp_path / "p.txt"
    path.write_text(PROBLEM)
    code, out, err = run(capsys, "levels", path, "--field", 0, 0, 200)
    assert code == 0 and "only pulsed" in err


def test_the_set_that_advice_named_is_tried_first(bulk):
    M, chi = bulk
    result = fit([mh(M, field_unit="mT", name="mh"), ds.Susceptibility(T, chi, 0.003 * chi,
                                                                       name="chi")], start=False)
    search = check._Search(result, ["mh", "chi"], 4)
    result.misfit.update({"mh": 1.0, "chi": 1e9})
    search.candidates = lambda sets: [("x", {s.name: s for s in sets})] if len(sets) == 1 else []
    order = [list(new)[0] for unit, new in search.trials(["mh"]) if unit]
    assert order == ["mh", "chi"]
    assert [list(new)[0] for unit, new in search.trials([]) if unit] == ["chi", "mh"]


def measured(sizes, repairs):
    """A search whose ``held`` trials answer by ``repairs``, and what it makes of one cause."""
    search = check._Search.__new__(check._Search)
    search.data = [ds.Magnetization([0.1, 0.2], [1.0, 2.0], 2.0, name="mh"),
                   ds.Susceptibility([2.0, 3.0], [0.2, 0.1], name="chi")]
    search.held = repairs
    found = check._Cause(100.0, list(sizes), None, dict(sizes),
                         {n: (v, v) for n, v in sizes.items()})
    more = []
    search.measure(found, more)
    return found, more


def test_the_range_of_a_size_holds_the_factors_that_fit_as_well():
    def fits(name, factor, free):
        cost = 100.0 if 1.2 <= factor <= 3.0 else 200.0
        return check._Cause(cost, [name], "size", {}, {})

    found, more = measured({"mh": 1.6}, fits)
    low, high = found.spread["mh"]
    assert (low, high) == (pytest.approx(1.6 / 1.15), pytest.approx(1.6 * 1.35)) and not more
    assert check._times("mh", found) == "about 1.6 times (between 1.4 and 2.2)"


def test_a_size_that_fits_at_no_other_factor_has_no_range():
    found, more = measured({"mh": 1.6}, lambda name, factor, free: None)
    assert check._times("mh", found) == "1.6 times" and not more
    found.rough = True                                  # no time to look for the range
    assert check._times("mh", found) == "about 1.6 times"


def test_a_better_factor_replaces_the_size_and_a_known_one_is_tried():
    tried = []

    def fits(name, factor, free):
        tried.append(factor)
        cost = 50.0 if factor == 2.0 else 200.0         # the known factor of two ions
        return check._Cause(cost, [name], "size", {}, {})

    found, _ = measured({"mh": 1.7}, fits)
    assert found.sizes == {"mh": 2.0} and found.cost == 50.0 and 2.0 in tried
    assert 1e3 not in tried                             # not a factor near the size


def test_of_two_sizes_one_known_factor_alone_is_a_cause_of_its_own():
    known = 4e-6 * np.pi

    def fits(name, factor, free):
        good = name == "chi" and factor == known and not free
        return check._Cause(80.0, [name], "size", {}, {}) if good else None

    found, more = measured({"mh": 0.27, "chi": 1.52e-5}, fits)
    assert [(c.sizes, c.cost) for c in more] == [({"chi": known}, 80.0)]
    assert check._undecided([found, *more])[0] is more[0]


def test_causes_of_one_set_whose_ranges_meet_are_one():
    one, other = cause(1.0, mh=1.6), cause(2.0, mh=2.5)
    one.spread["mh"], other.spread["mh"] = (1.5, 2.2), (2.2, 2.6)
    assert check._undecided([one, other]) == [one] and one.spread["mh"] == (1.5, 2.6)
    far = cause(3.0, mh=1000.0)
    assert check._undecided([one, far]) == [one, far]


def test_a_crystal_along_a_hard_axis_is_not_filtered_for_its_small_moment():
    free = check._Free(YB)
    for along, filtered in ((["z"] * 3, False), (None, True)):
        s = ds.Magnetization([1.0, 3.0, 5.0], [0.01, 0.02, 0.03], 2.0, 0.001, name="mh",
                             direction=None if along is None else "z")
        assert (check._score(s, free) > 0) == filtered


@pytest.mark.parametrize(("points", "cut"), [(4, False), (5, True)])
def test_a_flat_top_needs_five_equal_points(points, cut):
    x = np.linspace(10200.0, 10300.0, 101)
    y = np.round(np.exp(-((x - 10250) / 30) ** 2), 4)
    y[48:48 + points] = 1.2
    said = advice(YB, ds.OpticalSpectrum(x, y, 10.0, 0.01), P)
    assert any("flat top" in t for t in said) == cut, said


def test_the_nm_question_reaches_400_cm1_about_a_multiplet_and_no_axis_below_600():
    says(line_at(945.0), "Is the axis in nm?")        # 2F5/2 lies 200 cm^-1 below 1e7 / 960 nm
    er = Hamiltonian(Ion("Er3+"), PointGroup("D2d"))
    s = line_at(545.0)
    assert check._nm(s, er, free_ion("Er3+"), check._NM_ASKED) is None
    assert check._nm(s, er, free_ion("Er3+"), 100.0)


@pytest.mark.parametrize(("low", "high", "text"), [
    (1.6, 2.5, "about 2 times (between 1.6 and 2.5)"), (1.95, 2.05, "are all 2 times")])
def test_one_factor_of_two_sets_is_given_with_its_range(low, high, text):
    both = cause(1.0, mh=2.0, chi=2.0)
    both.spread = {"mh": (low, high), "chi": (low, high)}
    assert text in check._phrase(both)


def test_the_field_units_are_tried_also_on_a_set_that_is_not_missed(bulk):
    M, chi = bulk
    wrong = ds.Magnetization(10 * B, M, 2.0, 0.004, name="mh")           # kOe
    result = fit([wrong, ds.Susceptibility(T, chi, 0.003 * chi)], start=False)
    trials = check._Search(result, ["susceptibility"], 4).trials([])
    assert any(unit and "in kOe" in unit and list(new) == ["mh"] for unit, new in trials)


def test_a_crystal_may_exceed_the_powder_value_along_an_easy_axis():
    free = check._Free(YB)
    J, moment, b = free.J, free.moment, np.array([0.1, 0.2, 0.3])
    x = moment * MU_B * b / (K_B * 2.0)
    u, v = (2 * J + 1) / (2 * J), 1 / (2 * J)
    M = 1.8 * moment * (u / np.tanh(u * x) - v / np.tanh(v * x))     # up to 3J/(J+1) = 2.3
    crystal = ds.Magnetization(b, M, 2.0, 0.001, direction="z")
    powder = ds.Magnetization(b, M, 2.0, 0.001)
    assert check._score(crystal, free) == 0 and check._score(powder, free) > 1


@pytest.mark.parametrize(("named", "asked"), [
    ("the energies are wavelengths in nm, not cm^-1", False), ("the energies are in meV", True)])
def test_the_nm_question_is_not_asked_beside_the_cause_that_says_it(named, asked, monkeypatch):
    y = line_at(980.0).y + 0.01 * np.random.default_rng(1).normal(size=201)
    model = DataFit(YB, [ds.OpticalSpectrum(line_at(980.0).x, y, 10.0, 0.01)],
                    {k: v for k, v in P.items() if k not in TRUTH}, free=list(TRUTH))
    result = replace(model.fit(n_starts=8), misfit={"optical": 5.0})
    monkeypatch.setattr(check._Search, "causes", lambda self, first, out: out.append(
        f"The misfit of 'optical' goes away if {named}."))
    out = explain(result)
    assert any("Is the axis in nm?" in t for t in out) == asked, out


@pytest.mark.parametrize(("part", "good"), [(0.7, True), (0.3, False)])
def test_a_trial_that_leaves_a_set_unexplained_does_not_count(bulk, part, good, monkeypatch):
    M, chi = bulk
    result = fit([mh(M, name="mh"), ds.Susceptibility(T, chi, 0.003 * chi)], start=False)
    problem = type(result.problem)
    monkeypatch.setattr(problem, "misfit", lambda self, x, match: {})
    monkeypatch.setattr(problem, "explained", lambda self, x, match: {"mh": part})
    assert check._trial(result, list(result.problem.data), 4)[0] == good


def test_nothing_is_claimed_of_a_failed_fit():
    """No sentence about what its numbers can bear; only a set that no rule judges is named."""
    one = SimpleNamespace(name="a")
    failed = SimpleNamespace(state="failed", dof=0, x=None, match=None, chi2=16.0)
    problem = SimpleNamespace(_spare_rows=lambda x, match: [(one, np.array([4.0]), 0.0)])
    assert check.claims(problem, failed, None) == ([], [])
    failed.chi2, problem._spare_rows = 36.0, lambda x, match: [(one, np.array([6.0]), 0.0)]
    (said,), notes = check.claims(problem, failed, None)
    assert said.startswith("a: chi2 = 36") and "such a set is not judged" in said and not notes


# ------------------------------------------------------------------ round four

def texts(data):
    return [text for text, _ in check._units(data)]


def test_the_trials_of_units_follow_the_declared_unit():
    x, y = np.linspace(780.0, 820.0, 81), np.linspace(1.0, 2.0, 81)
    for unit in ("nm", "nm_air"):
        s = ds.OpticalSpectrum(x, y, 10.0, 0.01, unit=unit)
        said = texts(s)
        assert not any("not cm^-1" in t or "meV" in t for t in said), said
        made = dict(check._units(s))[f"the wavelengths are in angstrom, not {unit}"]()
        np.testing.assert_allclose(made.x, 10 * s.x)
        read = dict(check._units(s))[f"the energies are in cm^-1, not {unit}"]()
        np.testing.assert_allclose(np.sort(read.x), x, rtol=1e-9)   # the numbers of the file
    assert any("say the unit nm_air" in t for t in texts(ds.OpticalSpectrum(x, y, 10.0, unit="nm")))
    vacuum = ds.OpticalSpectrum(x, y, 10.0, unit="nm_air")
    assert any("say the unit nm)" in t for t in texts(vacuum))
    thz = ds.OpticalSpectrum(x / 3, y, 10.0, unit="THz")
    assert texts(thz) == ["the energies are in cm^-1, not THz", "the energies are in meV, not THz"]
    for unit, others in (("meV", ("cm^-1", "kelvin")), ("cm^-1", ("meV", "kelvin")),
                         ("K", ("cm^-1", "meV"))):
        name = "kelvin" if unit == "K" else unit
        for data in (ds.NeutronSpectrum(x / 10, y, 10.0, 0.1, resolution=2.0, unit=unit),
                     ds.Levels({"2F7/2": [0.0, 100.0]}, sigma=1.0, unit=unit)):
            assert texts(data) == [f"the energies are in {o}, not {name}" for o in others]


def test_a_spectrum_in_angstrom_declared_as_nm_is_named():
    s = YB.solve(P)
    upper = np.unique(np.round(s.energies[s.energies > 5000] - s.energies[0], 3))
    x = np.linspace(upper.min() - 100, upper.max() + 100, 700)
    y = sum(np.exp(-((x - u) / 6) ** 2) for u in upper)
    y = y + 0.01 * np.random.default_rng(2).normal(size=700)
    data = ds.OpticalSpectrum(1e8 / x, y, 5.0, 0.01, unit="nm")           # angstrom
    result, out = causes([data])
    assert any("in angstrom, not nm" in t for t in out), out
    assert not any("not cm^-1" in t for t in out), out
    # a width left to the fit is stretched with the axis, its start and bounds too
    fitted = ds.OpticalSpectrum(x, y, 5.0, None, name="o")
    assert fitted.parameters
    ((key, start),) = fitted.parameters.items()
    assert check._stretched(fitted, 10.0).parameters[key] == pytest.approx(np.multiply(start, 10.0))


def test_the_mean_of_a_multiplet_against_the_free_ion():
    s = YB.solve(P)
    e = np.unique(np.round(s.energies - s.energies[0], 3))
    low, up = e[e < 5000], e[e > 5000]

    def levels(a, b, **kw):
        return ds.Levels({"2F7/2": list(a), "2F5/2": list(b)}, sigma=1.0, **kw)

    silent(levels(low, up))
    silent(levels(low / MEV, up / MEV, unit="meV"))                  # said to be meV
    silent(levels(low, up, offset=None))
    silent(levels(low / MEV, up / MEV, offset=None))     # no ground level to count the mean from
    says(levels(low / MEV, up / MEV), "2F5/2", "Are the numbers in meV, not cm^-1?")
    says(levels(low / K_B, up / K_B), "Are the numbers in kelvin, not cm^-1?")
    says(levels(low / (1000 * GHZ), up / (1000 * GHZ)), "in THz, not cm^-1")
    says(levels(low, up, unit="meV"), "in cm^-1, not meV")           # cm^-1 declared as meV
    says(levels([0.0, *(1e7 / low[1:])], 1e7 / up), "in nm, not cm^-1")
    says(ds.Levels({"2F7/2": [0.0, 300.0], "2F5/2": [3000.0, 3100.0]}, sigma=1.0),
         "the levels of 2F5/2 average 3050", "Is the label of the multiplet right?")
    # a whole crystal field away from the free ion is not asked about
    silent(levels(low, up + 1500))


def test_the_nm_question_says_to_another_multiplet():
    says(line_at(980.0), "has no line from 2F7/2 to another multiplet")


def test_the_trials_say_what_they_cannot_recognise():
    for word in ("wrong ion", "M and B", "two sites", "offset common"):
        assert word in check._CANNOT


def test_a_size_known_to_worse_than_five_percent_has_its_range():
    def fits(name, factor, free):
        cost = 100.0 if 1.4 <= factor <= 1.7 else 200.0             # 1.6 x 1.05 fits, x 1.15 not
        return check._Cause(cost, [name], "size", {}, {})

    found, _ = measured({"mh": 1.6}, fits)
    assert check._times("mh", found) == "about 1.6 times (between 1.52 and 1.68)"
    both = cause(1.0, mh=2.0, chi=2.0)
    both.spread = {"mh": (2.0, 2.1), "chi": (2.0, 2.0)}
    assert check._phrase(both).endswith("about 2 times (between 2 and 2.1) what the model gives")
    both.spread = {"mh": (2.0, 2.0), "chi": (1.8, 2.0)}       # the other end of a range
    assert check._phrase(both).endswith("about 2 times (between 1.8 and 2) what the model gives")


def test_the_trials_left_by_the_time_limit_are_listed(bulk, monkeypatch):
    from starkfield.fit._core import OutOfTime
    M, chi = bulk
    result = fit([mh(M, field_unit="mT", name="mh"), ds.Susceptibility(T, chi, 0.003 * chi)],
                 start=False)
    search = check._Search(result, ["mh"], 4)
    trials = [("the field is in mT, not tesla", {"mh": None}),
              ("the field is in kOe, not tesla", {"mh": None}),
              (None, {"mh": None, "susceptibility": None})]
    monkeypatch.setattr(search, "trials", lambda first: trials)
    calls = []

    def repairs(new, unit, n_starts=0):
        if calls:
            raise OutOfTime
        calls.append(unit)
        return cause(1.0, unit)

    monkeypatch.setattr(search, "repairs", repairs)
    out = []
    with pytest.raises(OutOfTime):
        search.causes([], out)
    said = search.time_up(7.0)
    assert not out and search.withheld
    assert said[0] == "Not every known mistake was tried within 7 s."
    assert "Left untried for 'mh': the field is in kOe, not tesla." in said
    assert "Left untried for 'mh' and 'susceptibility': the size of the values." in said
    assert "not named before every other one" in said[-1]
    search.untried, search.withheld = [], False
    (only,) = search.time_up(7.0)
    assert only.startswith("Every known mistake was tried") and "7 s" in only


def answer(good, **left):
    return lambda *a: (good, left, {}, 1.0, {}, {})


def test_most_of_the_misfit_is_not_all_of_it(bulk, monkeypatch):
    M, chi = bulk
    result = fit([mh(M, sigma=None, name="mh"), ds.Susceptibility(T, chi, 0.003 * chi, name="chi")],
                 start=False)
    search = check._Search(result, ["chi"], 4)
    search.old = {"mh": 0.2, "chi": 1016.0}                 # sigma/spread; chi2 of 16 data
    new = {"chi": result.problem.data[1]}
    for left, named in ((dict(mh=0.2, chi=115.0), True),    # 9.9 % of the excess is left
                        (dict(mh=0.2, chi=117.0), False),
                        (dict(mh=0.219, chi=16.0), True),
                        (dict(mh=0.221, chi=16.0), False)):  # another set got worse
        monkeypatch.setattr(check, "_trial", answer(False, **left))
        found = search.repairs(new, "x")
        assert (found is not None) == named, left
        assert not named or (found.most == ["chi"] and not search.starts)
    # an estimated sigma: 90 % of the squared residual
    search.missed, search.old = ["mh"], {"mh": 0.2, "chi": 16.0}
    for left, named in ((0.063, True), (0.064, False)):
        monkeypatch.setattr(check, "_trial", answer(False, mh=left, chi=16.0))
        assert (search.repairs({"mh": result.problem.data[0]}, "x") is not None) == named
    # nothing changed (sizes of 1): only a better search, which says nothing
    monkeypatch.setattr(check, "_trial", answer(False, mh=0.01, chi=16.0))
    assert search.repairs({"mh": result.problem.data[0]}, None) is None
    assert search.held("mh", 2.0, []) is None               # a range rests on repairs only
    # a set whose chi2 is at its noise has no misfit that a change could remove
    search.missed, search.old = ["chi"], {"mh": 0.2, "chi": 10.0}
    monkeypatch.setattr(check, "_trial", answer(False, mh=0.2, chi=8.0))
    assert search.repairs(new, "x") is None
    # nothing is missed but the missed set is not twice as close: neither way is said
    search.old = {"mh": 0.2, "chi": 18.0}
    monkeypatch.setattr(check, "_trial", answer(True, mh=0.2, chi=16.1))
    assert search.repairs(new, "x") is None
    # another set with a given sigma may gain 25 in chi2, not more
    search.missed, search.old = ["mh"], {"mh": 0.2, "chi": 10.0}
    for left, named in ((30.0, True), (37.0, False)):
        monkeypatch.setattr(check, "_trial", answer(False, mh=0.01, chi=left))
        assert (search.repairs({"mh": result.problem.data[0]}, "x") is not None) == named


def test_a_change_that_removes_most_of_the_misfit_is_not_said_to_remove_it(bulk):
    M, chi = bulk
    off = chi * (1 + 0.02 * np.sin(3 * np.log(T)))          # no crystal field follows this
    sets = [mh(M), ds.Susceptibility(T, off * 4 * np.pi, 4 * np.pi * 0.003 * chi, name="chi")]
    result, out = causes(sets)
    assert out[0] == check._NONE, out
    (text,) = [t for t in out if "removes most of the misfit" in t]
    assert "not all" in text and "'chi'" in text and "'magnetization'" not in text
    size = float(re.search(r"about ([0-9.]+) times", text)[1])
    assert size == pytest.approx(4 * np.pi, rel=0.03)         # the factor that was put in
    assert "a factor 4 pi too many" in text and not any("goes away" in t for t in out), out
    result, out = causes([mh(M), ds.Susceptibility(T, off, 0.003 * chi, name="chi")])
    assert result.misfit and out[0] == check._NONE
    assert not any("removes most" in t or "goes away" in t for t in out), out


def test_a_full_cause_leaves_no_word_of_most(bulk, monkeypatch):
    M, chi = bulk
    result = fit([mh(M, name="mh"), ds.Susceptibility(T, chi, 0.003 * chi)], start=False)
    search = check._Search(result, ["mh"], 4)
    monkeypatch.setattr(search, "trials", lambda first: [("a", {"mh": None}), ("b", {"mh": None})])
    monkeypatch.setattr(search, "repairs", lambda new, unit: replace(
        cause(1.0 if unit == "a" else 2.0, unit), most=["mh"] if unit == "a" else []))
    out = []
    search.causes([], out)
    assert len(out) == 1 and "goes away if b" in out[0], out


def test_explain_leaves_the_powder_grids_of_the_result_as_they_were(bulk):
    M, chi = bulk
    result = fit([mh(M, field_unit="mT", name="mh"), ds.Susceptibility(T, chi, 0.003 * chi)],
                 start=False)
    grids = [(s._grid, s.floor, s.rough) for s in result.problem.data]
    assert any(floor != (0, 0) for _, floor, _ in grids)
    explain(result, max_seconds=60)
    for s, (grid, floor, rough) in zip(result.problem.data, grids):
        assert s._grid is grid and s.floor == floor and s.rough == rough


def test_the_time_of_explain_can_be_set_for_a_method_without_a_time_limit(tmp_path, capsys,
                                                                          monkeypatch):
    energies = YB.solve(P).energies
    meV = " ".join(f"{v / MEV:.3f}" for v in np.unique(np.round(energies - energies[0], 3))[:4])
    path = tmp_path / "p.txt"
    path.write_text("ion Yb3+\ngroup D2d\nfree_ion LaF3\nsigma 1\n[parameters]\nB20 400 free\n"
                    "B40 -800 free\nB44 -900\nB60 -23\nB64 -512\n[levels]\n"
                    f"2F7/2: {meV}\n")
    limits = []
    monkeypatch.setattr(check, "explain", lambda result, max_seconds: limits.append(max_seconds)
                        or ["said"])
    code, out, err = run(capsys, "fit", path, "--method", "lm", "--max-seconds", 3)
    assert code != 0 and "multistart" in err and not limits
    code, out, err = run(capsys, "fit", path, "--method", "lm", "--explain", "--max-seconds", 3)
    assert code == 0 and limits == [3.0] and "for at most 3 s" in err, (out, err)
    code, out, err = run(capsys, "fit", path, "--method", "lm", "--explain", "--max-seconds", -1)
    assert code != 0 and "must be positive" in err


def test_the_field_that_is_refused(capsys, tmp_path):
    refused(lambda: ds.Magnetization([5e3], [1.0], 2.0, 0.01),
            "beyond any laboratory magnet that keeps its sample")
    path = tmp_path / "p.txt"
    path.write_text(PROBLEM)
    code, _, err = run(capsys, "levels", path, "--field", 0, 0, 2000)
    assert code != 0 and "laboratory magnet that keeps its sample" in err


def test_the_output_of_explain_repeats_what_was_noticed_about_the_missed_sets(capsys, monkeypatch):
    said = ["'chi': chi T is high", "'other': all is one value",
            "'optical': as wavelengths in nm it would be 1", "no set named"]
    result = SimpleNamespace(misfit={"chi": 2.0}, explained={"optical": 0.1}, advice=said)
    monkeypatch.setattr(check, "explain", lambda *a, **k: ["cause"])
    assert cli._causes(result, 5.0, True) == ["cause"] + [f"Noticed in the input before the fit: {t}"
                                                          for t in (said[0], said[2])]
    assert cli._causes(result, 5.0, False) == ["cause"]
    monkeypatch.setattr(check, "explain", lambda *a, **k: ["the energies are wavelengths in nm"])
    assert cli._causes(result, 5.0, True)[1:] == [f"Noticed in the input before the fit: {said[0]}"]
    capsys.readouterr()


def test_most_of_the_misfit_is_taken_by_one_change_only():
    def part(cost, most, unit=None, **sizes):
        return replace(cause(cost, unit, **sizes), most=most)

    own = part(1.0, ["mh", "chi"], mh=0.97, chi=12.1)        # two sizes: two changes
    one = part(2.0, ["chi"], chi=12.6)
    assert check._one_change([own, one]) == [one]
    both = part(3.0, ["mh", "chi"], mh=2.0, chi=2.02)        # one factor for both
    assert check._one_change([own, one, both]) == [both]     # and it covers more
    assert check._one_change([own]) == []


def test_the_counts_of_a_neutron_cut_are_no_wrong_size(bulk, monkeypatch):
    M, chi = bulk
    E = np.linspace(-5.0, 90.0, 96)
    cut = ds.NeutronSpectrum(E, Neutron(YB.solve(P)).spectrum(E, 10.0, 100.0, 2.0), 10.0, 0.01,
                             resolution=2.0, Ei=100.0, name="cut")     # fitted as a scale
    result = fit([cut, ds.Susceptibility(T, chi, 0.003 * chi, name="chi")])
    search = check._Search(result, ["chi"], 4)
    new = {"chi": check._free_scale(result.problem.data[1])}
    monkeypatch.setattr(check, "_trial", lambda *a: (True, {"cut": search.old["cut"], "chi": 0.0},
                                                     {"cut": 1e-5, "chi": 2.0}, 1.0,
                                                     {"cut": (1e-5, 1e-5), "chi": (2.0, 2.0)}, {}))
    search.old["chi"] = 100.0
    assert search.repairs(new, None).sizes == {"chi": 2.0}
    # nor in a trial that changes the unit of the cut: it was free before
    new["cut"] = result.problem.data[0]
    assert search.repairs(new, "x").sizes == {"chi": 2.0}


def test_a_cause_of_most_of_the_misfit_gets_no_further_search(bulk, monkeypatch):
    M, chi = bulk
    result = fit([mh(M, name="mh"), ds.Susceptibility(T, chi, 0.003 * chi)], start=False)
    search = check._Search(result, ["mh"], 4)
    assert search.time_up(7.0)[0] == "Not every known mistake was tried within 7 s."  # none yet
    for first in (cause(1.0, "the field is in kOe, not tesla"), cause(1.0, mh=2.0)):
        trials = [(first.unit, {"mh": None}), ("the field is in mT, not tesla", {"mh": None})]
        monkeypatch.setattr(search, "trials", lambda f, t=trials: t)
        calls = []

        def repairs(new, unit, n_starts=0, first=first, calls=calls):
            calls.append((unit, n_starts))
            return replace(first, most=["mh"], rough=False) if unit == first.unit else None

        monkeypatch.setattr(search, "repairs", repairs)
        monkeypatch.setattr(search, "measure", lambda *a: calls.append("measured"))
        out = []
        search.causes([], out)
        assert [c[1] for c in calls] == [0, 0], calls      # no wider search, no range
        assert "removes most of the misfit" in out[1]
    assert "about 2 times" in out[1]                        # a size without its range


# ------------------------------------------------------------ version 1.3: what still went unnamed

YB_B = np.linspace(0.5, 7.0, 14)
TM = Hamiltonian(Ion("Tm3+", "multiplet"), PointGroup("D2d"))
DY = Hamiltonian(Ion("Dy3+", "multiplet"), PointGroup("D2d"))
DY_P = {"B20": 120.0, "B40": -60.0, "B44": 40.0, "B60": 10.0, "B64": -20.0}


def yb_moments(b=YB_B):
    return np.array([powder_magnetization(YB, P, 2.0, v) for v in b])


def asked(data, problem=YB, words="columns of M and B exchanged"):
    return any(words in t for t in advice(problem, data, P))


def test_exchanged_columns_of_m_and_b_are_asked_about_before_the_fit():
    M = yb_moments()
    swapped = ds.Magnetization(M, YB_B, 2.0, 0.02, name="mh")      # B := moments, M := fields
    says(swapped, "rise in even steps", "grows from the lowest fields",
         "Are the columns of M and B exchanged?")
    assert asked(ds.Magnetization(M + 1e-3 * np.random.default_rng(4).normal(size=14),
                                  YB_B + 2e-3 * np.random.default_rng(5).normal(size=14), 2.0,
                                  0.02, name="mh"))           # a field read back, not exactly set
    assert not asked(ds.Magnetization(YB_B, M, 2.0, 0.02))      # the right way round


def test_one_sign_is_not_enough_to_ask_about_exchanged_columns():
    b = np.sort(np.random.default_rng(6).uniform(0.3, 9.0, 40))     # a pulsed field
    assert not asked(ds.Magnetization(b, yb_moments(b), 2.0, 0.01))
    # a metamagnet along a set field: it bends up and is nothing else
    meta = 0.05 * YB_B + 1.5 * (1 + np.tanh(3 * (YB_B - 4.0)))
    assert not asked(ds.Magnetization(YB_B, meta, 2.0, 0.01))
    # the same, along an uneven field: still one sign
    assert not asked(ds.Magnetization(b, 0.05 * b + 1.5 * (1 + np.tanh(3 * (b - 4.0))), 2.0, 0.01))
    # an evenly set column alone, on a straight line: not asked
    assert not asked(ds.Magnetization(0.2 * YB_B + 0.01 * np.random.default_rng(7).normal(size=14),
                                      0.3 * YB_B, 2.0, 0.01))
    # several temperatures: not a field sweep
    assert not asked(ds.Magnetization(yb_moments(), YB_B, np.linspace(2, 10, 14), 0.02))


def test_a_field_read_a_thousand_times_too_small_is_asked_about():
    M = yb_moments()
    says(ds.Magnetization(1e-3 * YB_B, M, 2.0, 0.004, name="mh"), "fields this small",
         "another unit was declared")
    silent(ds.Magnetization(YB_B, M, 2.0, 0.004, name="mh"))
    # a moment that the Curie law allows at low fields is silent
    silent(ds.Magnetization(1e-3 * YB_B, 1e-3 * M, 2.0, 1e-6, name="mh"))


def test_the_low_field_slope_is_compared_with_the_susceptibility():
    t = np.linspace(2.0, 300.0, 40)
    chi = np.trace(susceptibility(YB, P, t), axis1=1, axis2=2) / 3
    b = np.linspace(0.5, 7.0, 14)
    warm = np.array([powder_magnetization(YB, P, 20.0, v) for v in b])      # straight at 20 K
    both = [ds.Magnetization(b, warm, 20.0, 1e-4, name="mh"),
            ds.Susceptibility(t, chi, 1e-3 * chi, name="chi")]
    silent(both)
    both[0] = ds.Magnetization(10 * b, warm, 20.0, 1e-4, name="mh")            # kOe read as T
    says(both, "lowest fields", "1/10", "susceptibility of 'chi'")
    # along another direction the two cannot be compared
    silent([ds.Magnetization(10 * b, warm, 20.0, 1e-4, name="mh", direction="z"), both[1]])


def test_chi_t_far_from_the_free_ion_asks_about_the_ion():
    t = np.linspace(4.0, 300.0, 30)
    chi = np.trace(susceptibility(DY, DY_P, t), axis1=1, axis2=2) / 3
    said = advice(TM, ds.Susceptibility(t, chi, 0.005 * chi, name="chi"), {})
    assert any("Is the ion Dy3+ (14.2) or Ho3+" in s or "Is the ion Ho3+ (14.1) or Dy3+" in s
               for s in said), said
    assert not advice(DY, ds.Susceptibility(t, chi, 0.005 * chi), {})
    # one direction of a crystal can have any chi T: no question
    z = susceptibility(DY, DY_P, t)[:, 2, 2]
    assert not any("instead" in s for s in
                   advice(TM, ds.Susceptibility(t, z, 0.005 * z, direction="z"), {}))


@pytest.mark.parametrize("name", ["Ce3+", "Nd3+", "Tb3+", "Er3+", "Yb3+"])
def test_no_crystal_field_takes_chi_t_below_the_table(name):
    ion = Ion(name, "multiplet")
    rng = np.random.default_rng(12345)
    free = check._free_curie(name)
    for i in range(150):
        group = PointGroup(["C1", "C2v", "D3d", "D4h"][i % 4])
        h = Hamiltonian(ion, group)
        names = group.free_parameters(min(6, int(2 * float(ion.levels[0].J))))
        p = dict(zip(names, rng.normal(size=len(names)) * 100, strict=True))
        span = np.ptp(h.solve(p).energies)
        p = {k: v * check._CF_SPAN * rng.uniform(0.3, 1.0) / span for k, v in p.items()}
        chi = susceptibility(h, p, np.array(check._CHIT_T))
        ratio = np.trace(chi, axis1=1, axis2=2) / 3 * np.array(check._CHIT_T) / free
        assert np.all(ratio >= (1 - 0.02) * np.array(check._CHIT_LOW[name])), (name, i, ratio)
        assert np.all(ratio <= 1.01)


def test_an_axis_in_angstrom_or_mev_is_asked_about():
    says(line_at(9800.0), "wavelengths in angstrom", "Are the numbers in angstrom?",
         "divide by 10 and state nm")
    says(line_at(10300.0, unit="meV"), "Are the numbers in cm^-1?", "from")
    lines = ds.Lines([9700.0, 9800.0], 1.0, name="lines")         # nm typed as cm^-1
    out = advice(YB, lines, P)
    assert any("the lines run from" in t and "nm" in t for t in out), out
    silent(ds.Lines([10250.0, 10300.0], 1.0, name="lines"))


def test_exchanged_columns_with_given_errors_are_named_after_the_misfit():
    rng = np.random.default_rng(3)
    M = yb_moments() + 0.004 * rng.normal(size=14)
    chi = np.trace(susceptibility(YB, P, T), axis1=1, axis2=2) / 3
    result = fit([ds.Magnetization(M, YB_B, 2.0, 0.02, name="mh"),
                  ds.Susceptibility(T, chi * (1 + 0.003 * rng.normal(size=16)), 0.003 * chi,
                                    name="chi")], start=False)
    assert "mh" in result.misfit
    out = explain(result, max_seconds=300)
    assert any("columns of M and B are exchanged" in t and "estimated anew" in t
               for t in out), out


def test_another_ion_that_removes_the_misfit_is_named():
    t = np.linspace(2.0, 300.0, 30)
    b = np.linspace(0.5, 7.0, 14)
    rng = np.random.default_rng(8)
    chi = np.trace(susceptibility(DY, DY_P, t), axis1=1, axis2=2) / 3
    M = magnetization(DY, DY_P, 2.0, b[:, None] * np.array([0.0, 0.0, 1.0]))[:, 2]      # a crystal
    sets = [ds.Magnetization(b, M + 0.02 * rng.normal(size=14), 2.0, 0.02, name="mh", direction="z"),
            ds.Susceptibility(t, chi * (1 + 0.005 * rng.normal(size=30)), 0.005 * chi,
                              name="chi")]
    model = DataFit(TM, sets, free=list(PointGroup("D2d").free_parameters(6)))
    result = model.fit(method="lm", start={n: 100.0 for n in model.names})     # quick: misses
    assert result.misfit
    search = check._Search(result, list(result.misfit), 2)
    assert "ion:Dy3+" in [unit for unit, _ in search.trials([])]     # it is among the trials
    cause = search.ion_repairs("Dy3+")
    assert cause is not None and not cause.most
    out = check._cause_texts([cause], result.problem.data, False)
    assert any("the ion is Dy3+, not Tm3+" in c and "fitted freely" in c for c in out), out


def test_the_ions_that_are_tried_are_four_and_include_the_neighbours():
    t = np.linspace(2.0, 300.0, 30)
    chi = np.trace(susceptibility(DY, DY_P, t), axis1=1, axis2=2) / 3
    data = [ds.Susceptibility(t, chi, 0.005 * chi)]
    chosen = check._ion_candidates(data, check._Free(TM))
    assert "Dy3+" in chosen and len(chosen) <= 4 and "Tm3+" not in chosen
    # a neighbour of the given ion in the list is tried although others fit its saturation better
    five = ds.Magnetization(np.array([1.0, 7.0]), [4.0, 5.0], 2.0, 0.1)
    assert set(check._ion_candidates([five], check._Free(DY))) == {"Tb3+", "Ho3+", "Gd3+", "Tm3+"}
    # a moment above that of an ion rules it out
    M = ds.Magnetization(np.array([1.0, 7.0]), [8.0, 9.5], 2.0, 0.1)
    assert not {"Ce3+", "Pr3+", "Nd3+", "Yb3+"} & set(
        check._ion_candidates([M], check._Free(TM)))
    assert check._ion_candidates([ds.HeatCapacity(t, t, 1.0)], check._Free(TM)) == []


def test_a_size_and_an_ion_that_fit_as_well_are_both_named():
    size = check._Cause(40.0, ["mh", "chi"], None, {"chi": 1.2}, {"chi": (1.19, 1.21)})
    ion = check._Cause(45.0, ["mh", "chi"], None, ion=("Dy3+", "Tb3+"))
    assert check._undecided([ion, size]) == [size, ion]
    text = check._cause_texts([size, ion], [ds.Susceptibility([2.0, 4.0], [1, .5], name="chi")],
                              False)[0]
    assert "either (1)" in text and "(2) the ion is Dy3+, not Tb3+" in text
    far = check._Cause(100.0, ["mh"], None, ion=("Dy3+", "Tb3+"))
    assert check._undecided([size, far]) == [size]              # a size does it far better
    (only,) = check._cause_texts([ion], [], False)
    assert only.startswith("The misfit goes away if the ion is Dy3+, not Tb3+")


def test_an_ion_left_untried_by_the_time_limit_is_listed():
    search = object.__new__(check._Search)
    search.untried, search.withheld = [("ion:Dy3+", {"mh": None, "chi": None})], False
    assert "Left untried for 'mh' and 'chi': the ion is Dy3+." in search.time_up(5.0)


# ---------------------------------------------------- version 1.3: the order, and sizes of no use

def a_miss(bulk):
    M, chi = bulk
    return fit([mh(M, field_unit="mT", name="mh"),
                ds.Susceptibility(T, chi, 0.003 * chi, name="chi")], start=False)


def test_exchanged_columns_not_asked_about_are_tried_after_the_sizes(bulk):
    search = check._Search(a_miss(bulk), ["mh", "chi"], 4)
    swap = "the columns of M and B are exchanged"
    units = [swap, check._ANGSTROM_AS_CM, "x"]
    search.candidates = lambda sets: ([(u, {sets[0].name: sets[0]}) for u in units]
                                      if len(sets) == 1 and sets[0].name == "mh" else [])
    order = [unit for unit, _ in search.trials([])]
    sizes = [i for i, unit in enumerate(order) if unit is None]
    ion = next((i for i, unit in enumerate(order) if unit and unit.startswith("ion:")), len(order))
    assert order[0] == "x" and sizes
    assert sizes[-1] < order.index(check._ANGSTROM_AS_CM) < order.index(swap) < ion
    search.swapped = {"mh"}                                 # asked about: before all others
    assert [unit for unit, _ in search.trials([])][:2] == [swap, "x"]


def test_a_question_added_since_does_not_change_which_set_is_tried_first(bulk, monkeypatch):
    result = a_miss(bulk)
    result.problem.checked = ["'chi': chi T is 1 emu K/mol at 300 K. A crystal field that splits",
                              "'mh': the moment points against the field in most points."]
    seen = []
    monkeypatch.setattr(check._Search, "causes", lambda self, first, out: seen.append(first))
    explain(result)
    assert seen == [["mh"]]


def test_each_question_added_since_is_known_by_its_words():
    t = np.linspace(2.0, 300.0, 40)
    chi = np.trace(susceptibility(YB, P, t), axis1=1, axis2=2) / 3
    b = np.linspace(0.5, 7.0, 14)
    warm = np.array([powder_magnetization(YB, P, 20.0, v) for v in b])
    hot = np.trace(susceptibility(DY, DY_P, t), axis1=1, axis2=2) / 3
    for problem, data in (
            (YB, ds.Magnetization(yb_moments(), YB_B, 2.0, 0.02)),             # exchanged
            (YB, ds.Magnetization(1e-3 * YB_B, yb_moments(), 2.0, 0.004)),     # field unit
            (TM, ds.Susceptibility(t, hot, 0.005 * hot)),                      # ion
            (YB, [ds.Magnetization(10 * b, warm, 20.0, 1e-4, name="mh"),       # slope
                  ds.Susceptibility(t, chi, 1e-3 * chi, name="chi")]),
            (YB, ds.Lines([9700.0, 9800.0], 1.0))):
        said = advice(problem, data, P if problem is YB else {})
        assert any(q in text for q in check._ADDED_QUESTIONS for text in said), said


def test_an_absurd_size_is_not_named_for_most_of_a_misfit():
    data = [ds.Magnetization([0.1, 0.2], [1.0, 2.0], 2.0, name="mh"),
            ds.Susceptibility([2.0, 3.0], [0.2, 0.1], name="chi")]

    def cause(name, size, most=True):
        return check._Cause(1.0, [name], None, {name: size}, most=[name] if most else [])

    for name, size in (("mh", 34.3), ("mh", 0.0469), ("chi", 896.0), ("chi", 0.057)):
        assert check._absurd(cause(name, size), data), (name, size)
        assert not check._absurd(cause(name, size, most=False), data)     # it repairs: named
    # factors that a unit or an amount gives, within 10 %; and sizes up to 10 times
    for name, size in (("mh", 1050.0), ("mh", 5585.0), ("chi", 12.0), ("chi", 1.26e-5),
                       ("mh", 8.0), ("chi", 0.15)):
        assert not check._absurd(cause(name, size), data), (name, size)

    search = object.__new__(check._Search)
    search.data, search.withheld, search.n_starts = data, False, 4
    search.trials = lambda first: [(None, {"mh": data[0]})]
    for size, named in ((34.3, False), (2.0, True)):
        search.repairs, out = lambda new, unit, size=size: cause("mh", size), []
        search.causes([], out)
        assert bool(out) is named, out


# ------------------------------------------------------ version 1.3: after a review of the checks

def test_a_column_that_was_set_has_equal_steps_not_round_numbers():
    b = np.r_[np.arange(1, 11) / 10, np.arange(1.5, 7.01, 0.5)]        # two runs of equal steps
    assert check._stepped(b) and check._stepped(np.geomspace(0.01, 7.0, 14))
    measured = np.round(np.sort(np.random.default_rng(6).uniform(0.1, 1.5, 30)), 2)
    assert not check._stepped(measured) and check._set_like(measured)       # round, not in steps
    says(ds.Magnetization(yb_moments(b), b, 2.0, 0.02, name="mh"), "columns of M and B exchanged")
    # a spin flop, read off a figure to two decimals
    field = np.round(np.sort(np.random.default_rng(9).uniform(0.1, 9.0, 30)), 2)
    flop = np.round(0.02 * field + 0.7 * (1 + np.tanh((field - 4.0) / 0.3)), 2)
    assert not asked(ds.Magnetization(field, flop, 2.0, 0.01))


def test_a_field_column_that_was_set_is_never_asked_about():
    b = np.linspace(1.0, 8.0, 12)
    rising = np.geomspace(0.1, 4.0, 12)                 # in equal ratios, and M / B rises
    assert not asked(ds.Magnetization(b, rising, 2.0, 0.01))
    assert asked(ds.Magnetization(b + 0.3 * np.sin(7 * b), rising, 2.0, 0.01))      # B not set


def test_an_ising_doublet_has_the_largest_moment_of_small_fields():
    b = np.linspace(0.05, 0.5, 8)
    moment = 10.0 * np.tanh(10.0 * MU_B * b / (K_B * 20.0))             # g J = 10 of Dy3+
    for factor, named in ((1.0, False), (1.4, True)):
        out = advice(DY, ds.Magnetization(b, factor * moment, 20.0, 1e-4, direction="z"), {})
        assert any("fields this small" in t for t in out) is named, out


def test_chi_t_that_rises_on_cooling_asks_for_no_ion():
    gd = Hamiltonian(Ion("Gd3+", "multiplet"), PointGroup("D2d"))
    t = np.linspace(120.0, 300.0, 40)
    chi = check._free_curie("Gd3+") / (t - 100.0)               # ferromagnetic: far above the ion
    assert not any("instead" in s for s in advice(gd, ds.Susceptibility(t, chi, 0.005 * chi), {}))
    hot = t > 250.0                                             # without the cold points
    out = advice(gd, ds.Susceptibility(t[hot], chi[hot], 0.005 * chi[hot]), {})
    assert any("ferromagnetic exchange between the ions? Or is the ion" in s for s in out), out


def test_exchange_is_asked_first_where_chi_t_still_changes():
    gd = Hamiltonian(Ion("Gd3+", "multiplet"), PointGroup("D2d"))
    t = np.linspace(4.0, 300.0, 60)
    chi = check._free_curie("Gd3+") / (t + 60.0)                        # antiferromagnetic
    (text,) = advice(gd, ds.Susceptibility(t, chi, 0.005 * chi, name="chi"), {})
    assert "antiferromagnetic exchange between the ions? Or is the ion" in text, text
    assert text.count(" K.") == 1 and " K. A crystal" in text               # one temperature
    # chi T of another ion, flat at the top: the ion first
    flat = 14.17 / t
    text = next(s for s in advice(TM, ds.Susceptibility(t, flat, 0.005 * flat, name="chi"), {})
                if "A crystal field" in s)
    assert "there. Is the ion" in text and "mostly leaves" in text, text


def test_chi_t_far_above_300_k_asks_for_no_ion():
    nd = Hamiltonian(Ion("Nd3+"), PointGroup("D4h"))
    p = free_ion("Nd3+") | {"B20": 200.0, "B40": -600.0, "B44": 500.0}
    t = np.linspace(4.0, 1000.0, 60)                    # excited multiplets: 1.25 of the free ion
    chi = np.trace(susceptibility(nd, p, t), axis1=1, axis2=2) / 3
    assert not any("instead" in s for s in advice(nd, ds.Susceptibility(t, chi, 0.005 * chi), p))


def test_no_axis_is_read_as_an_energy_above_the_ultraviolet():
    er = Hamiltonian(Ion("Er3+"), PointGroup("D2d"))
    out = advice(er, ds.Lines([2100.0], 1.0, name="lines"), free_ion("Er3+"))   # 47619 cm^-1
    assert not any("angstrom" in t for t in out), out


def test_the_unit_question_allows_for_another_start_of_the_lines():
    out = advice(YB, ds.Lines([9700.0, 9800.0], 1.0, name="lines"), P)
    assert any("excited multiplet, or need two photons?" in t for t in out), out
    out = advice(YB, ds.Lines([9700.0, 9800.0], 1.0, initial="2F7/2", name="lines"), P)
    assert any("the lines run from" in t and "two photons" not in t for t in out), out


def test_a_susceptibility_taken_where_the_ion_saturates_is_not_compared():
    t = np.array([0.5, 1.0, 2.0, 4.0])
    b = np.array([0.002, 0.004, 0.006, 0.008, 0.01])

    def ising(field, T):
        return 10.0 * np.tanh(10.0 * MU_B * field / (K_B * T))

    at_1_t = ising(1.0, t) * 0.558494                       # emu/mol, from M / B at 1 T
    out = advice(DY, [ds.Magnetization(b, ising(b, 0.5), 0.5, 1e-4, direction="z", name="mh"),
                      ds.Susceptibility(t, at_1_t, 1e-3 * at_1_t, direction="z", field=1.0,
                                        name="chi")], {})
    assert not any("lowest fields" in s for s in out), out


def test_an_ion_is_named_only_with_a_field_that_a_crystal_can_have(bulk):
    result = a_miss(bulk)
    h, made = check._other_hamiltonian(result.problem, "Tm3+")
    usual = {n: 100.0 if n == "B20" else 0.0 for n in made["free"]}
    assert check._crystal_ok(h, made, usual, []) and check._crystal_ok(h, made, usual, ["mh.shift"])
    assert not check._crystal_ok(h, made, usual, ["B40"])                   # at a bound
    assert not check._crystal_ok(h, made, {**usual, "B20": 3000.0}, [])     # too large
    # a trial that finds no such field names no ion
    sets = list(result.problem.data)
    with pytest.raises(ValueError, match="no crystal has"):
        check._trial(result, sets, 2, other=(h, made), physical=lambda values, stuck: False)
    seen = []
    check._trial(result, sets, 2, other=(h, made),
                 physical=lambda values, stuck: not seen.append((set(values), stuck)))
    assert seen and seen[0][0] >= {"B20", "B40"} and isinstance(seen[0][1], list)
    cause = check._Cause(1.0, ["mh"], None, ion=("Tm3+", "Yb3+"), span=640.0)
    assert check._phrase(cause).endswith("fitted freely (the ground multiplet split by 640 cm^-1)")


@pytest.mark.parametrize("name, cause, seed, wrong", [("Tb3+", "temperature", 3, "Ho3+"),
                                                      ("Nd3+", "gadolinium", 4, "Yb3+")])
def test_another_ion_is_not_bent_to_the_data(name, cause, seed, wrong):
    """Right ion, another mistake: a wrong ion fitted these only with a field no crystal has."""
    rng = np.random.default_rng(seed)
    ion = Ion(name, "multiplet")
    h = Hamiltonian(ion, "D4h")
    names = PointGroup("D4h").free_parameters(min(6, int(2 * float(ion.levels[0].J))))
    p = {n: rng.normal() * 100 for n in names}
    span = np.ptp(h.solve(p).energies)
    p = {n: v * 400 / span for n, v in p.items()}
    t = np.linspace(2.0, 300.0, 30)
    chi = np.trace(susceptibility(h, p, t), axis1=1, axis2=2) / 3
    if cause == "gadolinium":                                       # 10 % of another ion
        gd = Hamiltonian(Ion("Gd3+", "multiplet"), "D2d")
        chi = 0.9 * chi + 0.1 * np.trace(susceptibility(gd, {}, t), axis1=1, axis2=2) / 3
    else:                                                           # a scale of T 15 % off
        t = t * np.linspace(0.85, 1.0, 30)
    chi = chi * (1 + 0.005 * rng.normal(size=30))
    result = DataFit(h, [ds.Susceptibility(t, chi, 0.005 * np.abs(chi), name="chi")],
                     free=list(p)).fit(n_starts=4, max_seconds=120)
    assert result.misfit
    assert check._Search(result, list(result.misfit), 4).ion_repairs(wrong) is None


def test_another_ion_keeps_the_point_group(bulk):
    result = a_miss(bulk)
    h, made = check._other_hamiltonian(result.problem, "Tm3+")
    assert h.group == result.problem.hamiltonian.group
    assert [n for n in made["free"] if n.startswith("B")] == list(
        PointGroup("D2d").free_parameters(6))


def test_an_exchange_trial_with_errors_estimated_anew_must_come_close(bulk, monkeypatch):
    result = a_miss(bulk)
    search = check._Search(result, ["mh"], 4)
    anew = ds.Magnetization(B, bulk[0], 2.0, name="mh")                 # no sigma given
    monkeypatch.setattr(check, "_scatter", lambda *a: 1.0)              # how far off it was
    for scatter, accepted in ((0.04, True), (0.2, False)):
        monkeypatch.setattr(check, "_trial", lambda *a, scatter=scatter, **kw: (
            True, {n: scatter for n in search.old}, {}, 1.0, {}, {}))
        assert (search.repairs({"mh": anew}, "x") is not None) is accepted, scatter


# ------------------------------------------------------------------ limits that right data met

@pytest.mark.parametrize(("name", "chiT"), [       # g_J^2 J(J+1) / 8 of the ground multiplet
    ("Fe2+", 5.63), ("Co2+", 5.50), ("Ni2+", 3.91), ("Cu2+", 1.576), ("Dy2+", 14.07),
    ("Ho2+", 11.48), ("Er2+", 7.15)])
def test_the_free_ion_of_a_shell_more_than_half_full_is_within_its_own_limit(name, chiT):
    h = Hamiltonian(Ion(name), PointGroup("D2d"))
    t = np.linspace(2.0, 300.0, 30)
    assert advice(h, ds.Susceptibility(t, chiT / t, 0.005 * chiT / t), {}) == []
    (text,) = advice(h, ds.Susceptibility(t, 1.35 * chiT / t, 0.005 * chiT / t), {})
    assert "has at most" in text


def level_tables():
    """The multiplets of the level tables of examples/literature: hamiltonian and free ion, the upper
    multiplet with its levels, and the levels of the ground multiplet."""
    folder = Path(__file__).parents[1] / "examples" / "literature"
    for path in sorted(folder.glob("*.json")):
        entry = json.loads(path.read_text(encoding="utf-8"))
        tables = {m: [r[0] for r in rows if r[0] is not None]
                  for m, rows in entry.get("levels", {}).items()}
        # U3+: the report names some multiplets otherwise than the free ion here has them
        if len(tables) < 2 or entry["ion"] not in ("Er3+", "Ho3+", "Nd3+", "Yb3+"):
            continue
        h, p = Hamiltonian(Ion(entry["ion"]), PointGroup("C1")), free_ion(entry["ion"])
        labels = entry.get("starkfield_labels", {})
        order = sorted((m for m in tables if tables[m]), key=lambda m: min(tables[m]))
        for upper in order[1:]:
            yield h, p, labels.get(upper, upper), tables[upper], tables[order[0]]


def test_lines_of_the_crystals_in_the_level_tables_are_not_asked_about():
    """A crystal field and a host take lines up to 800 cm^-1 off the free ion."""
    asked, count = [], 0

    def said(h, p, energy, **kw):
        nonlocal count
        count += 1
        out = advice(h, ds.Lines([energy], 1.0, name="lines", **kw), p)
        asked.extend((h.ion.name, round(energy), kw) for t in out if "the lines run" in t)

    for h, p, name, levels, ground in level_tables():
        said(h, p, max(levels) - min(ground))                                   # absorption
        said(h, p, min(levels) - max(ground), T=300.0)                          # from warm levels
        said(h, p, min(levels) - max(ground), kind="emission", upper=name)
        said(h, p, 1e7 / (min(levels) - max(ground)), unit="nm", kind="emission", upper=name)
    assert count > 100 and not asked, asked


def test_a_whole_list_of_lines_in_the_wrong_unit_is_still_named():
    """Lines that cover the split levels need no extra room about the free ion."""
    named = 0
    for h, p, _, levels, ground in level_tables():
        lines = np.unique(levels) - min(ground)                                 # cm^-1
        for unit, numbers in (("cm^-1", 1e8 / lines), ("cm^-1", lines / MEV),        # angstrom, meV
                              ("nm", lines / MEV), ("nm", from_wavenumber(lines, "THz"))):
            out = advice(h, ds.Lines(numbers, 1.0, unit=unit, name="lines"), p)
            named += any("the lines run" in t for t in out)
    assert named >= 91                  # of 156


def test_the_laser_line_of_yb_yag_is_not_asked_about():
    x = line_at(9700.0, 50.0).x
    y = line_at(9700.0, 50.0).y
    silent(ds.OpticalSpectrum(x, y, 300.0, 0.01, kind="emission", upper="2F5/2"))
    silent(ds.OpticalSpectrum(x, y, 300.0, 0.01))               # reabsorbed from warm levels
    silent(ds.Lines([9700.0], 1.0, T=300.0, name="lines"))
    silent(ds.Lines([9539.0], 1.0, assignment=[(3, 4)], name="lines"))     # from a warm level
    silent(ds.Lines([9700.0, 9700.3, 9700.6], 1.0, T=300.0, name="lines"))  # one line, split a little
    # no absorption from the ground level lies there, and nm typed as cm^-1 is still named
    says(ds.Lines([9700.0], 1.0, name="lines"), "the lines run from", "angstrom")
    says(ds.Lines([1030.0], 1.0, kind="emission", upper="2F5/2", name="lines"), "in nm")


@pytest.mark.parametrize(("declared", "actual"), [("chi", "chiT"), ("chi", "inverse"),
                                                  ("chiT", "chi"), ("inverse", "chi")])
def test_a_set_read_as_another_quantity_keeps_the_numbers_given(bulk, declared, actual):
    _, chi = bulk
    numbers = {"chi": chi, "chiT": chi * T, "inverse": 1 / chi}[actual]
    s = ds.Susceptibility(T, numbers, quantity=declared, name="chi")        # no sigma
    other = {"chiT": "chi T", "inverse": "1/chi", "chi": "chi"}
    make = dict(check._units(s))[f"the values given as {other[declared]} are {other[actual]}"]
    new = make()
    assert new.quantity == actual
    np.testing.assert_allclose(new.to_data(new.y), numbers, rtol=1e-12)
    np.testing.assert_allclose(new.factor, new.shape, rtol=1e-12)


def test_fields_and_sizes_that_are_put_right_keep_the_numbers_given():
    s = ds.ResonanceFields([300.0, 340.0], "z", 9.6, 5.0, name="epr")
    for _, make in check._units(s):
        new = make()
        np.testing.assert_allclose(new.to_data(new.y), [300.0, 340.0])
    t = np.array([10.0, 20.0, 30.0])
    for quantity in ("chi", "chiT", "inverse"):
        s = ds.Susceptibility(t, [3.0, 2.0, 1.0], quantity=quantity, name="chi")
        new = check._scaled(s, y=0.001)
        np.testing.assert_allclose(new.to_data(new.y), [3.0, 2.0, 1.0])


def test_chi_given_as_its_inverse_without_errors_is_named():
    clean = np.trace(susceptibility(YB, P, T), axis1=1, axis2=2) / 3
    chi = clean * (1 + 0.02 * np.random.default_rng(1).normal(size=len(T)))
    _, out = causes([ds.Susceptibility(T, 1 / chi, name="chi")])             # declared as chi
    assert any("the values given as chi are 1/chi" in t for t in out), out


@pytest.mark.parametrize("factor", [0.5, 1000.0])
def test_a_size_held_scores_as_the_same_size_fitted_where_sigma_is_estimated(factor):
    b = np.linspace(0.02, 0.6, 30)
    rng = np.random.default_rng(1)
    M = yb_moments(b) * (1 + 0.03 * rng.normal(size=30))
    result = fit([ds.Magnetization(b, factor * M, 2.0, name="mh")], start=False)
    search = check._Search(result, ["mh"], 4)
    free = search.repairs({"mh": check._free_scale(search.data[0])}, None)
    held = search.held("mh", free.sizes["mh"], [])
    assert held is not None and held.cost == pytest.approx(free.cost, abs=1.0)


CELSIUS = "the temperatures are in degrees Celsius"


def celsius_set(quantity, with_sigma):
    """chi of the Yb3+ field at 275 to 372 K, the temperatures written in degrees Celsius."""
    kelvin = np.linspace(275.0, 372.0, 25)
    chi = np.trace(susceptibility(YB, P, kelvin), axis1=1, axis2=2) / 3
    chi *= 1 + 0.002 * np.random.default_rng(1).normal(size=25)
    numbers = {"chi": chi, "chiT": chi * kelvin, "inverse": 1 / chi}[quantity]
    sigma = 0.002 * numbers if with_sigma else None
    s = ds.Susceptibility(kelvin - 273.15, numbers, sigma, quantity=quantity, name="chi")
    return s, kelvin, chi, numbers


@pytest.mark.parametrize("with_sigma", [False, True])
@pytest.mark.parametrize("quantity", ["chi", "chiT", "inverse"])
def test_temperatures_in_celsius_put_right_keep_the_numbers_given(quantity, with_sigma):
    s, kelvin, chi, numbers = celsius_set(quantity, with_sigma)
    new = dict(check._units(s))[CELSIUS]()
    np.testing.assert_allclose(new.T, kelvin)
    np.testing.assert_allclose(new.to_data(new.y), numbers, rtol=1e-12)
    np.testing.assert_allclose(new.y, chi * s.per, rtol=1e-12)
    np.testing.assert_allclose(new.shape, s.shape * new.y / s.y, rtol=1e-12)


@pytest.mark.parametrize("with_sigma", [False, True])
def test_chi_t_with_temperatures_in_celsius_is_named(with_sigma):
    _, out = causes([celsius_set("chiT", with_sigma)[0]])
    assert any(CELSIUS in t for t in out), out


# ------------------------------------------------------------------ 1.5: further laboratory mistakes

R = 8.314462618                                                    # J/(mol K)


def schottky(t):
    """Heat capacity of the eight states of the Yb3+ ground multiplet, J/(mol K)."""
    e = YB.solve(P).energies[:8]
    x = (e - e[0])[None, :] / (K_B * t[:, None])
    w = np.exp(-x) / np.exp(-x).sum(axis=1, keepdims=True)
    mean = (w * x).sum(axis=1, keepdims=True)
    return R * (w * (x - mean) ** 2).sum(axis=1)


def debye(t, theta, atoms):
    u = np.linspace(1e-6, 1.0, 4001)
    x = u[None, :] * theta / t[:, None]
    f = x**4 * np.exp(-x) / np.expm1(-x) ** 2
    return 9 * atoms * R * (t / theta) ** 3 * np.trapezoid(f, x, axis=1)


def capacity(C, t, sigma=0.02, **kw):
    return ds.HeatCapacity(t, C, sigma + 0.01 * np.abs(C), name="cp", **kw)


def test_the_lattice_left_in_the_heat_capacity_is_named():
    t = np.linspace(2.0, 150.0, 60)
    magnetic, lattice = schottky(t), debye(t, 300.0, 6)
    silent(capacity(magnetic, t))
    says(capacity(magnetic + lattice, t), "entropy under C/T", "8 states", "lattice")
    silent(capacity(magnetic + lattice, t, lattice=True))       # the fit takes the lattice
    silent(capacity(magnetic + lattice, t, scale=True))          # an unknown amount
    # two magnetic ions per formula unit, each with R ln 2 and no more than its states
    says(capacity(4 * magnetic + lattice, t), "entropy under C/T")
    # the whole entropy of the multiplet, R ln 8, and a nuclear spin below 1 K stay silent
    cold = np.geomspace(0.05, 1000.0, 80)
    silent(capacity(schottky(cold) + 1.4e-4 / cold**2, cold))
    # J = 0 ground level: its excited multiplets hold the entropy, so Eu3+ is not asked about
    eu = Hamiltonian(Ion("Eu3+"), PointGroup("D2d"))
    t = np.linspace(5.0, 300.0, 40)
    for params in (free_ion("Eu3+"), None):
        assert not any("entropy" in s for s in
                       advice(eu, capacity(1.5 * t / (t + 100), t), params))


def test_a_heat_capacity_below_zero_is_named():
    t = np.linspace(2.0, 100.0, 40)
    says(capacity(schottky(t) - 0.2 * debye(t, 300.0, 6), t), "below zero", "too large")
    noise = 0.02 * np.random.default_rng(4).normal(size=40)
    silent(capacity(np.where(t < 10, noise, schottky(t)), t))
    silent(capacity(np.where(t < 10, -0.05, schottky(t)), t, sigma=0.0))     # of no size


def resonances(g, frequency=9.4):
    return GHZ * frequency / MU_B / np.asarray(g)


@pytest.mark.parametrize("factor", [1e-3, 1e-4])
def test_epr_fields_in_tesla_declared_as_mT_or_gauss(factor):
    g = YB.solve(P).g_tensor(0)
    B = resonances([float(g.along(n)) for n in ([0, 0, 1], [1, 0, 0])])            # 0.44, 0.17 T
    silent(ds.ResonanceFields(B, ["z", "x"], 9.4, 5.0, 0.001))
    B = B * factor
    says(ds.ResonanceFields(B, ["z", "x"], 9.4, 5.0, 1e-6), "need g of", "in tesla although")
    x = np.linspace(0.5, 1.5, 101) * B[0]
    y = np.gradient(np.exp(-((x - B[0]) / (0.05 * B[0])) ** 2))
    says(ds.EPRSpectrum(x, y, 9.4, 5.0, direction="z"), "need g of", "in tesla although")


def test_epr_fields_in_mT_or_gauss_declared_as_tesla():
    """Small fields written in mT stay below 100 T and are caught by the g they need; larger
    numbers are above any steady magnet, and above 1000 T the set is refused."""
    B = resonances([8.0])                                                             # 84 mT
    says(ds.ResonanceFields(1e3 * B, ["z"], 9.4, 5.0, 0.001), "need g of only", "in mT or gauss")
    says(ds.ResonanceFields(1e3 * resonances([3.0]), ["z"], 9.4, 5.0, 0.001), "above 100 T")
    refused(lambda: ds.ResonanceFields(1e4 * resonances([3.0]), ["z"], 9.4, 5.0, 0.001), "1000 T")


def test_usual_epr_fields_are_not_asked_about():
    """From g of 0.1 to the largest of the ion, from 0.3 to 263 GHz; the half-field line too."""
    for frequency in (0.3, 9.4, 34.0, 263.0):
        for g in ([0.1], [1.0], [8.0], [16.0], [3.4, 3.4, 0.9]):
            if resonances(g, frequency).max() > 100:       # 188 T: rightly asked about as such
                continue
            silent(ds.ResonanceFields(resonances(g, frequency), ["z"] * len(g), frequency, 5.0,
                                      1e-5))
    ho = Hamiltonian(Ion("Ho3+", "multiplet"), PointGroup("D2d"))
    silent(ds.ResonanceFields([0.02], ["z"], 9.4, 5.0, 0.001), ho)   # near a tunnel splitting


def derivative_line(x, centre, width):
    u = (x - centre) / width
    return -u * np.exp(-u**2 / 2)


def cw(y, x, sigma=0.01):
    return ds.EPRSpectrum(x, y, 9.4, 5.0, sigma, direction="z", name="cw")


def test_a_first_derivative_of_the_opposite_sign_is_named():
    x = np.linspace(0.1, 0.6, 400)
    noise = 0.01 * np.random.default_rng(5).normal(size=400)
    line = derivative_line(x, 0.35, 0.01) + 0.6 * derivative_line(x, 0.22, 0.02)
    for baseline in (0.0, 0.3, 0.3 + 0.8 * x):
        silent(cw(line + baseline + noise, x))
        says(cw(-line + baseline + noise, x), "running integral", "phase")
    # cut by the end of the sweep, only one lobe, or a curved baseline: nothing is asked
    for centre in (0.09, 0.105, 0.11, 0.59, 0.605):
        silent(cw(derivative_line(x, centre, 0.01) + noise, x))
    for bend in (3.0, -3.0):
        silent(cw(derivative_line(x, 0.35, 0.02) + bend * (x - 0.35) ** 2 + noise, x))


@pytest.mark.parametrize("Ei", [60.0, None])
def test_the_sign_of_the_energy_transfer_is_asked_about(Ei):
    E = np.linspace(-40.0, 55.0, 301)
    y = Neutron(YB.solve(P)).spectrum(E, 5.0, 100.0, 2.0)
    sigma = 0.01 * y[E > 5].max()
    y = y + sigma * np.random.default_rng(3).normal(size=301)
    silent(ds.NeutronSpectrum(E, y, 5.0, sigma, Ei=Ei, resolution=2.0))
    says(ds.NeutronSpectrum(-E, y, 5.0, sigma, Ei=Ei, resolution=2.0), "energy gain", "reversed")
    silent(ds.NeutronSpectrum(-E, y, 300.0, sigma, Ei=Ei, resolution=2.0))  # warm enough to give it


def test_noise_and_the_elastic_line_are_no_energy_gain():
    E = np.linspace(-20.0, 20.0, 201)
    rng = np.random.default_rng(6)
    for seed in range(20):
        silent(ds.NeutronSpectrum(E, 1.0 + 0.1 * rng.normal(size=201), 2.0, 0.1, resolution=1.0))
    elastic = 100 * np.exp(-4 * np.log(2) * ((E + 0.3) / 1.0) ** 2) + 0.1 * rng.normal(size=201)
    silent(ds.NeutronSpectrum(E, elastic, 2.0, 0.1, resolution=1.0, elastic="fit"))


@pytest.mark.parametrize(("declared", "actual"), [
    ("chiT", "chi"), ("inverse", "chi"), ("inverse", "chiT"), ("chiT", "inverse"),
    ("chi", "chiT"), ("chi", "inverse")])
def test_chi_declared_as_another_quantity_is_asked_about(declared, actual):
    t = np.linspace(2.0, 300.0, 40)
    chi = np.trace(susceptibility(YB, P, t), axis1=1, axis2=2) / 3
    numbers = {"chi": chi, "chiT": chi * t, "inverse": 1 / chi}
    silent(ds.Susceptibility(t, numbers[actual], quantity=actual))
    words = {"chi": "chi", "chiT": "chi T", "inverse": "1/chi"}
    out = advice(YB, ds.Susceptibility(t, numbers[declared], quantity=declared), P)
    assert not any("numbers given as" in s for s in out), out               # right data
    out = advice(YB, ds.Susceptibility(t, numbers[actual], quantity=declared), P)
    if declared == "chi":                                    # the question of 1.3 is enough
        assert any("chi T or 1/chi, declared as chi?" in s for s in out), out
    else:
        assert any(f"numbers given as {words[declared]}" in s
                   and f"read as {words[actual]}" in s for s in out), out


def test_a_wrong_amount_or_a_host_left_in_is_no_other_quantity():
    t = np.linspace(2.0, 300.0, 40)
    chi = np.trace(susceptibility(YB, P, t), axis1=1, axis2=2) / 3
    for data in (chi * 30, chi * 1000, chi / 30, chi - 1e-3, chi + 2e-3):
        if np.all(data > 0):
            for numbers, quantity in ((data, "chi"), (data * t, "chiT"), (1 / data, "inverse")):
                out = advice(YB, ds.Susceptibility(t, numbers, quantity=quantity), P)
                assert not any("numbers given as" in s for s in out), out


@pytest.mark.parametrize("with_sigma", [False, True])
def test_chi_t_in_celsius_is_named_alone(with_sigma):
    _, out = causes([celsius_set("chiT", with_sigma)[0]])
    assert any("goes away if the temperatures are in degrees Celsius" in s for s in out), out
    assert not any("times what the model gives" in s for s in out), out


def test_a_size_beside_celsius_stays_where_it_fits_better_or_is_a_known_factor():
    s = ds.Susceptibility([10.0, 20.0], [1.0, 0.5], name="chi")
    shift = cause(5.0, check._CELSIUS, names=("chi",))
    for size, cost, kept in ((1.2, 6.0, False), (1.2, 4.0, True), (2.0, 6.0, True),
                             (1000.0, 6.0, True)):
        other = cause(cost, None, ("chi",), chi=size)
        assert (other in check._shifted([shift, other], [s])) is kept, (size, cost)


@pytest.mark.parametrize("bend", ["sine", "step"])
def test_a_right_line_on_a_bent_baseline_is_not_called_reversed(bend):
    x = np.linspace(0.1, 0.6, 500)
    u = (x - 0.35) / 0.25
    base = 0.05 * np.sin(np.pi * u) if bend == "sine" else 0.1 * (np.tanh(4 * u) - u)
    line = np.exp(0.5) * derivative_line(x, 0.3, 0.002)                        # height 1
    for sign in (1, -1):
        for seed in range(5):
            noise = 0.01 * np.random.default_rng(seed).normal(size=500)
            silent(cw(line + sign * base + noise, x))


@pytest.mark.parametrize("height", [0.08, 0.1, 0.3])
def test_a_spurion_beside_a_stronger_line_within_5kT_is_not_a_reversed_sign(height):
    """5 K: a line at 1.5 meV, within 5 k T = 2.15 meV and partly inside the elastic window, ten
    times the height of a spurion at -12 meV."""
    E = np.linspace(-20.0, 20.0, 201)
    peak = lambda at: np.exp(-4 * np.log(2) * (E - at) ** 2)                   # FWHM 1 meV
    y = height * peak(-12) + 10 * peak(0) + peak(1.5) + 0.02
    for seed in range(20):
        noise = 0.01 * np.random.default_rng(seed).normal(size=201)
        silent(ds.NeutronSpectrum(E, y + noise, 5.0, 0.01, resolution=1.0))


@pytest.mark.parametrize(("frequency", "top"), [(1.0, 3.0), (2.0, 6.0), (4.0, 14.0)])
def test_a_wide_sweep_at_low_frequency_is_judged_by_its_line(frequency, top):
    x = np.linspace(0.0, top, 1500)
    line = derivative_line(x, resonances(3.0, frequency), 0.01)
    silent(cw_at(line, x, frequency))


def test_a_spectrum_in_mT_declared_as_tesla():
    x = np.linspace(0.0, 90.0, 900)
    says(cw_at(derivative_line(x, 84.0, 1.0), x, 9.4), "need g of only", "in mT or gauss")


def cw_at(y, x, frequency):
    y = y + 0.01 * np.random.default_rng(7).normal(size=len(x))
    return ds.EPRSpectrum(x, y, frequency, 5.0, 0.01, direction="z", name="cw")


def _ce_powder(t, holder: float):
    """chi of a Ce3+ powder in a trigonal field, plus ``holder`` emu/mol (negative: diamagnetic)."""
    h = Hamiltonian(Ion("Ce3+", "multiplet"), PointGroup("D3h"))
    chi = susceptibility(h, {"B20": 300.0, "B40": -200.0}, t)
    return h, np.trace(chi, axis1=1, axis2=2) / 3 + holder


def test_chi_t_that_falls_on_warming_asks_about_a_diamagnetic_part():
    t = np.linspace(4.0, 300.0, 40)
    noise = 1 + 0.01 * np.random.default_rng(1).normal(size=40)
    h, clean = _ce_powder(t, 0.0)
    for chi in (clean, clean * noise):
        assert not advice(h, ds.Susceptibility(t, chi, 0.01 * clean), {})
    h, held = _ce_powder(t, -2e-3)
    for chi, sigma in ((held, 0.005 * clean), (held * noise, None)):
        (text,) = advice(h, ds.Susceptibility(t, chi, sigma, name="chi"), {})
        assert "chi T falls on warming" in text and "diamagnetism" in text, text
    # a fitted constant takes it: no question
    assert not advice(h, ds.Susceptibility(t, held, 0.005 * clean, chi0=True), {})


@pytest.mark.parametrize("name", ["Ce3+", "Pr3+", "Nd3+", "Tb3+", "Dy3+", "Ho3+", "Er3+", "Tm3+",
                                  "Yb3+"])
def test_no_crystal_field_makes_chi_t_fall_that_far(name):
    ion = Ion(name, "multiplet")
    rng = np.random.default_rng(2718)
    t = np.linspace(check._FALL_FROM, 350.0, 28)
    for i in range(120):
        group = PointGroup(["C1", "C2v", "D3d", "D4h", "D3h", "Oh"][i % 6])
        h = Hamiltonian(ion, group)
        names = group.free_parameters(min(6, int(2 * float(ion.levels[0].J))))
        p = dict(zip(names, rng.normal(size=len(names)) * 100, strict=True))
        span = np.ptp(h.solve(p).energies)
        if span < 1e-6:
            continue
        p = {k: v * rng.uniform(100.0, 2000.0) / span for k, v in p.items()}
        chi_t = np.trace(susceptibility(h, p, t), axis1=1, axis2=2) * t
        fall = 1 - chi_t / np.maximum.accumulate(chi_t)
        assert fall.max() < check._FALL - 0.03, (name, group.name, fall.max())


# ------------------------------------------------------------------ one size for all errors

# made data: Ce3+ in D2d with B40 = -900 cm^-1, chi with a noise of 0.4 % of each value
CE = Hamiltonian(Ion("Ce3+"), PointGroup("D2d"))
CE_P = free_ion("Ce3+", "LaF3") | {"B20": -480.0, "B40": -900.0, "B44": 500.0, "B60": 0.0,
                                   "B64": 0.0}
CE_T = np.array([2, 4, 6, 10, 15, 20, 30, 40, 50, 65, 80, 100, 120, 140, 160, 180, 200, 225, 250,
                 275, 300.0])
CE_CHI = np.array([2.146866e-01, 1.083665e-01, 7.257981e-02, 4.443504e-02, 3.042661e-02,
                   2.324307e-02, 1.611505e-02, 1.256403e-02, 1.036377e-02, 8.450740e-03,
                   7.112753e-03, 6.032550e-03, 5.255620e-03, 4.652913e-03, 4.227838e-03,
                   3.884009e-03, 3.543954e-03, 3.209765e-03, 2.954523e-03, 2.736320e-03,
                   2.532780e-03])


def ce_fit(*sets, levels=(206.0, 385.0)):
    levels = ds.Levels([0.0, *levels], sigma=2.0, name="levels")
    free = ["B20", "B40", "B44"]
    model = DataFit(CE, [levels, *sets], CE_P, free=free)
    return model.fit(method="lm", start={name: CE_P[name] for name in free})


def ce_clean():
    """(chi, the two excited levels) of CE_P."""
    energies = CE.solve(CE_P).energies
    return (np.trace(susceptibility(CE, CE_P, CE_T), axis1=1, axis2=2) / 3,
            energies[1:3] - energies[0])


def one_size(result):
    return [w for w in result.warnings if "one size for all of them was assumed" in w]


def other_weights(result):
    """(shift in errors, log-likelihood ratio) of each set, also of those that move little."""
    errors = np.sqrt(np.diag(result.covariance))
    return [(abs(shift) / errors[j], score)
            for _, j, shift, score in check._proportional_fits(result.problem, result)]


def test_one_size_assumed_for_errors_that_grow_with_the_value(monkeypatch):
    result = ce_fit(ds.Susceptibility(CE_T, CE_CHI, name="chi"))
    (said,) = one_size(result)
    assert result.values["B40"] == pytest.approx(-844.4, abs=0.5)
    assert "B40 would be -91" in said and "instead of -844 +- 11; " in said
    assert "the scatter of the data fits that better" in said and "0.5% is taken" in said
    assert "better, or the model misses something that grows with the signal. Give" in said
    given = ce_fit(ds.Susceptibility(CE_T, CE_CHI, 0.004 * CE_CHI, name="chi"))
    stated = float(said.split("would be ")[1].split()[0])
    assert stated == pytest.approx(given.values["B40"], abs=0.2 * given.errors["B40"])
    assert given.values["B40"] == pytest.approx(-900, abs=2 * given.errors["B40"])
    assert one_size(given) == []
    # the warning is all that the check adds
    monkeypatch.setattr(check, "_other_weights", lambda problem, result: {})
    without = ce_fit(ds.Susceptibility(CE_T, CE_CHI, name="chi"))
    assert without.warnings == [w for w in result.warnings if w != said]
    assert (without.state, without.determined) == (result.state, result.determined)
    assert np.array_equal(without.x, result.x)
    assert np.array_equal(without.covariance, result.covariance)


@pytest.mark.parametrize("term", ["chi0", "scale"])
def test_the_linear_terms_are_solved_with_the_other_errors(monkeypatch, term):
    """The estimate is the refit with 0.4 % given, also where a term is eliminated inside."""
    chi, levels = ce_clean()
    chi = chi + 3e-4 if term == "chi0" else 0.97 * chi
    chi = chi * (1 + 0.004 * np.random.default_rng(1).normal(size=len(CE_T)))
    result = ce_fit(ds.Susceptibility(CE_T, chi, name="chi", **{term: True}), levels=levels)
    given = ce_fit(ds.Susceptibility(CE_T, chi, 0.004 * chi, name="chi", **{term: True}),
                   levels=levels)
    monkeypatch.setattr(check, "_MOVED", 0.0)             # every set, however little it moves
    ((_, j, shift, _),) = check._proportional_fits(result.problem, result)
    assert result.x[j] + shift == pytest.approx(given.x[j], abs=0.2 * given.errors[result.free[j]])


def test_errors_of_one_size_are_left_alone(monkeypatch):
    """Noise of one size: errors proportional to the value move B40 far, because they give the
    noisiest points the largest weight. The residuals say so, and nothing is warned."""
    chi, levels = ce_clean()
    chi = chi + 1e-4 * np.random.default_rng(0).normal(size=len(CE_T))
    result = ce_fit(ds.Susceptibility(CE_T, chi, name="chi"), levels=levels)
    ((moved, score),) = other_weights(result)
    assert moved > 2 and score < -3
    assert one_size(result) == []
    monkeypatch.setattr(check, "_DECIDES", np.inf)
    (said,) = check._other_weights(result.problem, result).values()
    assert "does not decide" in said and "the model misses" not in said


def test_one_size_is_not_asked_about_a_set_that_cannot_tell():
    chi, levels = ce_clean()
    chi = chi * (1 + 0.004 * np.random.default_rng(1).normal(size=len(CE_T)))
    high = CE_T >= 140                                  # chi changes by less than a factor of 2
    result = ce_fit(ds.Susceptibility(CE_T[high], chi[high], name="chi"), levels=levels)
    assert other_weights(result) == [] and one_size(result) == []
    # chi T with its errors changes little over the range, too
    result = ce_fit(ds.Susceptibility(CE_T, chi * CE_T, quantity="chiT", name="chi"),
                    levels=levels)
    assert other_weights(result) == []


# where other errors give other values and the scatter does not speak for one size, the claim is
# not "determined"
def test_a_contradicted_sigma_is_not_called_determined(tmp_path, capsys):
    (tmp_path / "chi.csv").write_text("T (K),chi (emu/mol)\n" + "".join(
        f"{t:g},{c:.6e}\n" for t, c in zip(CE_T, CE_CHI)))
    project = ("ion Ce3+\ngroup D2d\nunit cm^-1\nfree_ion LaF3\n[parameters]\nB20 free\n"
               "B40 free\nB44 free\nB60 0\nB64 0\n[levels]\n2F5/2: 0 206+-2 385+-2\n"
               "[data]\nchi chi.csv chi.json")
    (tmp_path / "chi.json").write_text(json.dumps(
        {"recipe": 1, "kind": "susceptibility", "columns": {"T": "T", "chi": "chi"}}))
    (tmp_path / "ce.txt").write_text(project + "\n")

    def run(*options):
        code = main(["fit", str(tmp_path / "ce.txt"), "--json", *options])
        return code, json.loads(capsys.readouterr().out)

    code, document = run()
    claim, result = document["claim"], document["result"]
    assert claim["state"] == result["state"] == "single"
    assert (code, claim["determined"], claim["sigma_doubted"]) == (1, False, ["chi"])
    assert result["sigma_doubted"] == ["chi"]
    assert ("The errors of 'chi' were not given, and the one size that was assumed for it is in "
            "doubt (see the warnings). Do not quote these values: they may be wrong by several of their error "
            "bars. Give sigma and fit again") in claim["state_text"]
    assert "all determined" not in claim["state_text"]
    assert "sigma assumed for chi" in claim["grade"]
    assert headless.record_claim(result) == claim
    old = {k: v for k, v in result.items() if k != "sigma_doubted"}     # a file of 1.6
    assert headless.record_claim(old)["determined"] is True
    # a sigma that is given: determined again, and no new key in the result
    code, said = run("--set", "chi.sigma=0.4%")
    assert (code, said["claim"]["determined"], said["claim"]["sigma_doubted"]) == (0, True, [])
    assert "sigma_doubted" not in said["result"] and "Do not quote" not in str(said["claim"])
    # the text, and the levels of the result file, say it once
    (tmp_path / "fit.json").write_text(json.dumps(document))
    for command in (["fit", str(tmp_path / "ce.txt")], ["levels", str(tmp_path / "fit.json")]):
        main(command)
        text = " ".join(capsys.readouterr().out.split())
        assert text.count("Do not quote these values") == 1 and "all determined" not in text
    main(["levels", str(tmp_path / "fit.json"), "--json"])
    assert json.loads(capsys.readouterr().out)["claim"]["sigma_doubted"] == ["chi"]
    predict = ["predict", str(tmp_path / "fit.json"), "--quantity", "chi", "--T", "10"]
    code = main([*predict, "--json"])
    said = json.loads(capsys.readouterr().out)["claim"]
    assert (code, said["sigma_doubted"], said["determined"]) == (1, ["chi"], False)
    main(predict)
    assert "one size for all of them was assumed" in " ".join(capsys.readouterr())


def test_a_misfit_in_the_basis_of_one_multiplet_names_the_full_basis():
    sets = [ds.Levels([0.0, 206.0, 385.0], sigma=2.0), ds.Susceptibility(CE_T, CE_CHI, 0.004 * CE_CHI)]
    fixed = {"B60": 0.0, "B64": 0.0}
    start = {"B20": -487.0, "B40": -912.0, "B44": 493.0}
    h = Hamiltonian(Ion("Ce3+", "multiplet"), "D2d")
    result = DataFit(h, sets, free=list(start)).fit(method="lm", start=start)
    assert result.misfit and "try the full basis" in result.state_text
    h = Hamiltonian(Ion("Ce3+"), "D2d")
    result = DataFit(h, sets, free_ion("Ce3+", "LaF3") | fixed, free=list(start)).fit(
        method="lm", start=start)
    assert not result.misfit and "full basis" not in result.state_text


def test_a_contradicted_sigma_of_a_local_fit(monkeypatch):
    chi = ds.Susceptibility(CE_T, CE_CHI, name="chi")
    result = ce_fit(chi)
    assert result.sigma_doubted == ["chi"] and not result.determined
    claim = headless.fit_claim(result)
    assert claim["state"] == "local" and headless.exit_code(claim) == 1
    assert "Do not quote these values" in claim["state_text"]
    assert result.to_dict()["sigma_doubted"] == ["chi"]
    # the same where the scatter does not decide: the values rest on an assumption
    monkeypatch.setattr(check, "_DECIDES", np.inf)
    result = ce_fit(chi)
    assert "does not decide" in one_size(result)[0] and result.sigma_doubted == ["chi"]
    assert headless.exit_code(headless.fit_claim(result)) == 1


def test_the_other_errors_do_not_name_a_value_outside_the_bounds(monkeypatch):
    """With 0.4 % given B40 is -912: where the bound is -880 the doubt stays, without a value."""
    levels = ds.Levels([0.0, 206.0, 385.0], sigma=2.0, name="levels")
    free = ["B20", "B40", "B44"]
    start = CE_P | {"B40": -850.0}

    def warned(low):
        sets = [levels, ds.Susceptibility(CE_T, CE_CHI, name="chi")]
        result = DataFit(CE, sets, start, free=free, bounds={"B40": (low, 0.0)}).fit(
            method="lm", start={name: start[name] for name in free})
        assert result.values["B40"] == pytest.approx(-844.4, abs=0.5)
        return one_size(result), result.sigma_doubted

    monkeypatch.setattr(check, "_MOVED", 10.0)          # a bound makes no short step a long one
    assert warned(-880.0) == ([], [])
    monkeypatch.undo()
    (said,), doubted = warned(-880.0)
    assert "would leave its bounds or move towards them, from -" in said and doubted == ["chi"]
    (said,), doubted = warned(-2000.0)
    assert "B40 would be -912" in said and doubted == ["chi"]


def test_a_failed_fit_is_not_told_to_give_sigma():
    result = ce_fit(ds.Susceptibility(CE_T, np.linspace(0.01, 0.2, len(CE_T)), name="chi"))
    assert result.state == "failed" and result.sigma_doubted == []
    assert "Do not quote" not in result.state_text


def test_a_sigma_far_above_the_scatter_from_point_to_point_is_doubted():
    """A molecular field that the model lacks: the search finds another crystal field, which fits
    better and is wrong. Its one estimated sigma is many times the scatter of the points."""
    chi, levels = ce_clean()
    chi = 1 / (1 / chi - 0.1) + 2e-5 * np.random.default_rng([1, 4]).normal(size=len(CE_T))
    free = ["B20", "B40", "B44"]
    sets = [ds.Levels([0.0, *levels], sigma=2.0, name="levels")]
    wrong = {"B20": 344.0, "B40": -751.0, "B44": -801.0}
    result = DataFit(CE, [*sets, ds.Susceptibility(CE_T, chi, name="chi")], CE_P, free=free).fit(
        method="lm", start=wrong)
    assert result.values["B20"] == pytest.approx(344, abs=10)
    assert any("times its scatter from point to point" in w for w in result.warnings)
    assert result.sigma_doubted == ["chi"] and headless.exit_code(headless.fit_claim(result)) == 1
    # what the text advises shows that the model misses the data
    given = ds.Susceptibility(CE_T, chi, 0.005 * chi, name="chi")
    result = DataFit(CE, [*sets, given], CE_P, free=free).fit(method="lm", start=wrong)
    assert "chi" in result.misfit


def test_one_warning_of_errors_that_grow_with_the_signal(monkeypatch):
    """Enough points for the older warning too: one of the two speaks, and it names sigma=0.5%."""
    temperatures = np.sort(np.concatenate([CE_T, (CE_T[1:] + CE_T[:-1]) / 2]))
    chi = np.trace(susceptibility(CE, CE_P, temperatures), axis1=1, axis2=2) / 3
    chi = chi * (1 + 0.004 * np.random.default_rng(11).normal(size=len(temperatures)))
    data = ds.Susceptibility(temperatures, chi, name="chi")
    older = "grows with the signal ("
    result = ce_fit(data)
    assert len(one_size(result)) == 1 and not [w for w in result.warnings if older in w]
    monkeypatch.setattr(check, "_MOVED", np.inf)
    result = ce_fit(data)
    assert one_size(result) == []
    (said,) = [w for w in result.warnings if older in w]
    assert "sigma=0.5%" in said


def test_the_text_of_a_result_file_says_nothing_twice():
    problem = SimpleNamespace(hamiltonian=SimpleNamespace(group=None), basis="full")
    claim = {"state": "single", "state_text": "the model misses data.",
             "misfit": {"chi": 1.004, "M": 2.5}}
    fit = {"claim": claim, "warnings": ["The model misses data.", "another"], "solutions": [],
           "record": {"result": {"state": "single"}}}
    text = "\n".join(cli._said_of(SimpleNamespace(problem="fit.json"), problem, fit))
    assert text.lower().count("the model misses data.") == 1 and "warning: another" in text
    assert "misfit: the model misses chi slightly" in text
    assert "misfit: the model misses M by a factor 2.5" in text
