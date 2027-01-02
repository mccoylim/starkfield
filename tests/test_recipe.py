"""Recipes: the physics of the unit steps against hand-calculated numbers, and the library.

CODATA: N_A mu_B = 6.02214076e23 x 9.2740100657e-24 J/T = 5.5849397 J/(T mol), that is 5584.94
emu/mol per Bohr magneton and ion (1 A m^2 = 1000 emu).
"""
import json
from pathlib import Path

import numpy as np
import pytest

from starkfield.fit.data import _WARNED
from starkfield.optical import air_index
from starkfield.readers import Table
from starkfield.recipe import Recipe, canonical, find, library, propose, step, steps, user_folder

EMU_PER_MU_B = 5584.9397


def table(units=None, errors=None, **columns):
    out = Table({k: np.asarray(v, float) for k, v in columns.items()}, units or {})
    if errors:
        out.meta["_errors"] = errors
    return out


def run(name, data, **options):
    return steps()[name](data, **options)


def test_unit_names():
    assert canonical("Oersted") == "Oe" and canonical("Kelvin") == "K"
    assert canonical("J/mole-K") == canonical("J/(mol K)") == "J/(mol K)"
    assert canonical("µJ/K") == canonical("uJ/K") == "uJ/K"
    assert canonical("1/cm") == "cm^-1"
    assert canonical("mT") == "mT" and canonical("MT") == "MT"          # not the same
    assert canonical("furlong") == "furlong"


# ---------------------------------------------------------------- molar quantities

def test_moment_per_mole():
    """1.5e-3 emu of 10 mg with 200 g/mol is 30 emu/mol, or 30/5584.94 mu_B per ion."""
    t = table({"m": "emu", "dm": "emu"}, {"m": "dm"}, m=[1.5e-3], dm=[1.5e-5])
    molar = dict(column="m", mass=10.0, mass_unit="mg", molar_mass=200.0, ions=1)
    out = run("molar", t, **molar)
    assert out["m"][0] == pytest.approx(30.0, rel=1e-12) and out["dm"][0] == pytest.approx(0.3)
    assert out.units == {"m": "emu/mol", "dm": "emu/mol"}
    bohr = run("molar", t, **molar, to="mu_B")
    assert bohr["m"][0] == pytest.approx(30.0 / EMU_PER_MU_B, rel=1e-7)
    assert bohr["dm"][0] == pytest.approx(0.3 / EMU_PER_MU_B, rel=1e-7)
    assert run("molar", t, **(molar | {"mass": 0.01, "mass_unit": "g"}))["m"][0] == pytest.approx(30)
    assert run("molar", t, **(molar | {"ions": 2}))["m"][0] == pytest.approx(15)
    assert t["m"][0] == 1.5e-3                                          # the input is kept
    # emu/g needs only the molar mass
    per_gram = table({"m": "emu/g"}, m=[0.15])
    assert run("molar", per_gram, column="m", molar_mass=200.0, ions=1)["m"][0] == pytest.approx(30)


def test_heat_per_mole():
    """50 uJ/K of 2 mg with 400 g/mol is 10 J/(mol K)."""
    t = table({"C": "µJ/K"}, C=[50.0])
    out = run("molar", t, column="C", mass=2.0, mass_unit="mg", molar_mass=400.0, ions=1)
    assert out["C"][0] == pytest.approx(10.0) and out.units["C"] == "J/(mol K)"
    milli = table({"C": "mJ/mole-K"}, C=[8000.0])
    assert run("molar", milli, column="C", ions=2)["C"][0] == pytest.approx(4.0)


@pytest.mark.parametrize("change, message", [
    ({"mass_unit": None}, "mass_unit"),
    ({"mass_unit": "kg"}, "mass_unit"),
    ({"mass": None}, "mass"),
    ({"molar_mass": None}, "molar_mass"),
    ({"ions": 0}, "ions")])
def test_molar_assumes_nothing(change, message):
    t = table({"m": "emu"}, m=[1.0])
    options = dict(column="m", mass=1.0, mass_unit="mg", molar_mass=100.0, ions=1) | change
    with pytest.raises(ValueError, match=message):
        run("molar", t, **options)
    with pytest.raises(ValueError, match="no unit"):
        run("molar", table(m=[1.0]), column="m", ions=1)


def test_susceptibility_and_diamagnetism():
    """30 emu/mol at 1000 Oe is 0.03 emu/mol; 1 mu_B at 1 T is 0.558494 emu/mol."""
    t = table({"m": "emu/mol"}, m=[30.0])
    assert run("susceptibility", t, column="m", field=1000, field_unit="Oe")["m"][0] == \
        pytest.approx(0.03)
    assert run("susceptibility", t, column="m", field=0.1, field_unit="T")["m"][0] == \
        pytest.approx(0.03)
    bohr = table({"m": "mu_B", "H": "T"}, m=[1.0], H=[1.0])
    assert run("susceptibility", bohr, column="m", field="H")["m"][0] == \
        pytest.approx(0.55849397, rel=1e-7)
    chi = table({"x": "emu/mol"}, x=[0.03])
    out = run("diamagnetic", chi, column="x", chi0=-1e-4, chi0_unit="emu/mol")
    assert out["x"][0] == pytest.approx(0.0301)
    # the same chi0 in SI: m^3/mol = emu/mol x 4 pi 1e-6
    out = run("diamagnetic", chi, column="x", chi0=-4e-10 * np.pi, chi0_unit="m^3/mol")
    assert out["x"][0] == pytest.approx(0.0301)
    moment = table({"m": "emu/mol"}, m=[30.0])
    out = run("diamagnetic", moment, column="m", chi0=-1e-4, chi0_unit="emu/mol", field=10000,
              field_unit="Oe")
    assert out["m"][0] == pytest.approx(31.0)
    with pytest.raises(ValueError, match="field="):
        run("diamagnetic", bohr, column="m", chi0=-1e-4, chi0_unit="emu/mol")


def test_demagnetising_field_of_a_sphere():
    """N = 1/3, M = 1e5 A/m: mu0 N M = 4 pi 1e-7 x 1e5 / 3 = 0.0418879 T."""
    # 5000 emu/mol in 50 cm^3/mol are 100 emu/cm^3 = 1e5 A/m
    t = table({"m": "emu/mol", "B": "T"}, m=[5000.0], B=[1.0])
    out = run("demagnetise", t, N=1 / 3, system="si", correct="field", molar_volume=50.0,
              column="m", field="B")
    assert out["B"][0] == pytest.approx(1.0 - 0.0418879, abs=1e-7)
    in_oe = table({"m": "emu/mol", "B": "Oe"}, m=[5000.0], B=[10000.0])
    out = run("demagnetise", in_oe, N=4 * np.pi / 3, system="cgs", correct="field",
              molar_volume=50.0, column="m", field="B")
    assert out["B"][0] == pytest.approx(10000 - 418.879, abs=1e-3)      # 4 pi/3 x 100 Oe
    # susceptibility: chi_V(cgs) = 0.5/50 = 0.01, N(cgs) chi_V = 4 pi/3 x 0.01 = 0.0418879
    chi = table({"x": "emu/mol", "s": "emu/mol"}, {"x": "s"}, x=[0.5], s=[0.01])
    for n, system in ((1 / 3, "si"), (4 * np.pi / 3, "cgs")):
        out = run("demagnetise", chi, N=n, system=system, correct="chi", molar_volume=50.0,
                  column="x")
        assert out["x"][0] == pytest.approx(0.5 / (1 - 0.0418879), rel=1e-7)
        assert out["s"][0] == pytest.approx(0.01 / (1 - 0.0418879) ** 2, rel=1e-6)
    with pytest.raises(ValueError, match="'si' or 'cgs'"):
        run("demagnetise", chi, N=0.3, system="SI units", correct="chi", molar_volume=50,
            column="x")
    with pytest.raises(ValueError, match="lie in"):
        run("demagnetise", chi, N=4, system="si", correct="chi", molar_volume=50, column="x")


def test_air_to_vacuum():
    """Standard air has n - 1 = 2.77e-4 at 600 nm (Peck and Reeder 1972)."""
    t = table({"l": "nm"}, l=[600.0])
    out = run("air_to_vacuum", t, column="l", medium="air")
    assert out.units["l"] == "nm" and 2.75e-4 < out["l"][0] / 600 - 1 < 2.79e-4
    assert out["l"][0] / air_index(out["l"][0]) == pytest.approx(600.0, rel=1e-12)
    assert run("air_to_vacuum", t, column="l", medium="vacuum")["l"][0] == 600.0
    with pytest.raises(ValueError, match="medium"):
        run("air_to_vacuum", t, column="l", medium="unknown")


def test_scattering_angle():
    """A neutron of 81.804 meV has k = 2 pi (1 angstrom); elastic at 2 theta = 60 deg, |Q| = k."""
    t = table({"a": "deg", "E": "meV"}, a=[60.0, 180.0], E=[0.0, 0.0])
    out = run("two_theta_to_q", t, angle="a", energy="E", Ei=81.804)
    assert out["Q"] == pytest.approx([2 * np.pi, 4 * np.pi], rel=1e-4)
    assert out.units["Q"] == "1/angstrom"
    with pytest.raises(ValueError, match="not possible"):
        run("two_theta_to_q", table({"a": "deg", "E": "meV"}, a=[60.0], E=[90.0]), angle="a",
            energy="E", Ei=81.8)


# ---------------------------------------------------------------- selection and averaging

def test_selection():
    t = table({"x": "K"}, x=[1, 2, 3, 4, 5], y=[1, np.nan, 3, 4, 5])
    assert list(run("crop", t, column="x", low=2, high=4)["x"]) == [2, 3, 4]
    assert list(run("mask", t, column="x", ranges=[[2, 3]], rows=[4])["x"]) == [1, 4]
    assert list(run("drop_missing", t)["x"]) == [1, 3, 4, 5]
    assert list(run("shift", t, column="x", offset=0.5, unit="Kelvin")["x"])[0] == 1.5
    with pytest.raises(ValueError, match="not 'mK'"):
        run("crop", t, column="x", low=2, unit="mK")
    with pytest.raises(ValueError, match="from 1 to 5"):
        run("crop", t, column="x", low=7)
    with pytest.raises(ValueError, match="there are: x, y"):
        run("crop", t, column="z", low=1)


def test_scaled_errors_follow():
    t = table({"y": "T"}, {"y": "s"}, y=[1.0, -2.0], s=[0.1, 0.2])
    out = run("scale", t, column="y", factor=-1000, unit="mT")
    assert list(out["y"]) == [-1000, 2000] and list(out["s"]) == [100, 200]
    assert out.units == {"y": "mT", "s": "mT"}


def test_rebin_and_repeats_propagate_errors():
    t = table({}, {"y": "s"}, x=[0.0, 1.0, 2.0, 3.0], y=[1.0, 2.0, 3.0, 4.0], s=[1, 1, 2, 2])
    out = run("rebin", t, x="x", width=2.0)
    assert list(out["x"]) == [0.5, 2.5] and list(out["y"]) == [1.5, 3.5]
    assert out["s"] == pytest.approx([np.sqrt(2) / 2, np.sqrt(8) / 2])
    # repeats are not mixed across temperatures
    t = table({}, x=[1.0, 1.001, 1.0, 2.0], y=[1.0, 3.0, 10.0, 7.0], T=[2, 2, 5, 2])
    out = run("average_repeats", t, x="x", tolerance=0.01, by={"T": 0.1})
    assert sorted(zip(out["T"], out["y"])) == [(2, 2.0), (2, 7.0), (5, 10.0)]
    # bins of a grid whose steps are not exact in binary hold one point each
    grid = table({}, x=np.arange(20) * 0.1, y=np.arange(20.0))
    assert len(run("rebin", grid, x="x", width=0.1)) == 20


def test_subtract_a_background(tmp_path):
    (tmp_path / "bg.csv").write_text("x (K),y (emu),dy (emu)\n0,1,0.3\n10,3,0.3\n",
                                     encoding="utf-8")
    t = table({"x": "K", "y": "emu"}, {"y": "s"}, x=[5.0, 10.0], y=[10.0, 10.0], s=[0.4, 0.4])
    options = dict(file=str(tmp_path / "bg.csv"), x="x", y="y",
                   columns={"x": "x", "y": "y", "sigma": "dy"})
    out = run("subtract", t, **options, time=2.0, background_time=1.0)
    assert out["y"] == pytest.approx([10 - 2 * 2, 10 - 2 * 3])
    # half way between two background points the variance is (0.5^2 + 0.5^2) 0.3^2
    assert out["s"] == pytest.approx([np.sqrt(0.16 + 4 * 0.045), np.sqrt(0.16 + 4 * 0.09)])
    assert any("ignored" in n for n in out.notes)
    with pytest.raises(ValueError, match="crop the data"):
        run("subtract", table({"x": "K", "y": "emu"}, x=[11.0], y=[1.0]), **options)
    with pytest.raises(ValueError, match="state or convert"):
        run("subtract", table({"x": "K", "y": "J/K"}, x=[5.0], y=[1.0]), **options)
    with pytest.raises(ValueError, match="one of factor"):
        run("subtract", t, **options, factor=1.0, time=1.0, background_time=1.0)


def test_baselines():
    x = np.linspace(0, 10, 101)
    peak = np.exp(-((x - 5) ** 2))
    t = table({}, x=x, y=peak + 0.3 + 0.02 * x)
    out = run("baseline", t, x="x", y="y", degree=1, ranges=[[0, 2], [8, 10]])
    assert out["y"] == pytest.approx(peak, abs=1e-3)
    assert any("uncertainty is ignored" in n for n in out.notes)
    out = run("baseline", t, x="x", y="y", points=[[0, 0.3], [10, 0.5]])
    assert out["y"] == pytest.approx(peak, abs=1e-12)
    with pytest.raises(ValueError, match="remove the signal"):
        run("baseline", t, x="x", y="y", degree=1)


# ---------------------------------------------------------------- recipes

def recipe(**changes):
    base = dict(kind="susceptibility", columns={"T": "T", "chi": "m"},
                units={"m": "emu/mol"})
    return Recipe(**(base | changes))


def write(path, text):
    path.write_text(text, encoding="utf-8")
    return path


def test_apply_and_values_per_file(tmp_path):
    path = write(tmp_path / "a.csv", "# sample 12\nT (K),m\n2,3\n4,1.5\n")
    r = recipe(steps=[{"step": "scale", "column": "m", "factor": "ask:factor"}])
    assert r.asks() == ["factor"]
    with pytest.raises(ValueError, match="factor=..."):
        r.apply(path)
    data = r.filled(factor=2, direction="z").apply(path, name="chi")
    assert data.name == "chi" and list(data.y) == [6, 3] and not data.known
    assert any("chi = column 'm'" in line for line in data.history)
    assert any("estimated" in line for line in data.history)
    assert Recipe.from_dict(json.loads(json.dumps(r.to_dict()))) == r
    labels = [label for label, _ in r.filled(factor=2).preview(path)]
    assert labels == ["read", "step 1: scale"]


@pytest.mark.parametrize("changes, message", [
    ({"options": {"direction": "meta:axis"}}, "no value 'axis'"),
    ({"units": {}}, "has no unit"),
    ({"units": {"T": "mK", "m": "emu/mol"}}, "file says column 'T' is in 'K'"),
    ({"columns": {"T": "T", "chi": "nope"}}, "no column 'nope'"),
    ({"options": {"colour": 1}}, "no argument colour"),
    ({"columns": {"T": "T"}}, "needs chi"),
    ({"options": {"unit": "m^3/mol"}}, "leave the option out")])
def test_apply_says_what_to_do(tmp_path, changes, message):
    path = write(tmp_path / "a.csv", "T (K),m\n2,3\n4,1.5\n")
    with pytest.raises(ValueError, match=message):
        recipe(**changes).apply(path)


@pytest.mark.parametrize("bad, message", [
    ({"recipe": 2, "kind": "levels"}, "version 2"),
    ({"kind": "guesswork"}, "unknown kind"),
    ({"kind": "levels", "colums": {}}, "unknown keys"),
    ({"kind": "levels", "steps": [{"step": "eval"}]}, "step 1 needs"),
    ({"kind": "levels", "steps": [{"step": "crop", "code": "x"}]}, "no option code"),
    ({}, "needs \"kind\"")])
def test_bad_recipes(tmp_path, bad, message):
    path = write(tmp_path / "r.json", json.dumps(bad))
    with pytest.raises(ValueError, match=message):
        Recipe.load(path)


def test_hostile_json(tmp_path):
    for text in ('{"kind": "levels", "options": {"sigma": NaN}}',
                 '{"kind": "levels", "kind": "levels"}', "[1]", "{"):
        with pytest.raises(ValueError):
            Recipe.load(write(tmp_path / "r.json", text))


def test_library(tmp_path, monkeypatch):
    monkeypatch.setenv("STARKFIELD_RECIPES", str(tmp_path / "user"))
    assert user_folder() == tmp_path / "user"
    shipped = {"qd_mh", "qd_mt", "qd_hc", "neutron_cut", "absorption"}
    assert shipped <= set(library())
    assert not (tmp_path / "user").exists()                  # nothing is written unasked
    for name in shipped:
        Recipe.load(name)
    (tmp_path / "user").mkdir()
    (tmp_path / "project").mkdir()
    recipe(title="of the user").save(tmp_path / "user" / "vsm.json")
    assert Recipe.load("vsm").title == "of the user"
    recipe(title="beside the project").save(tmp_path / "project" / "vsm.json")
    assert Recipe.load("vsm", project=tmp_path / "project").title == "beside the project"
    write(tmp_path / "project" / "project.json", '{"ion": "Yb3+"}')     # not a recipe
    assert "project" not in library(tmp_path / "project")
    with pytest.raises(FileExistsError):
        recipe().save(tmp_path / "user" / "vsm.json")
    with pytest.raises(ValueError, match="there are:.*qd_mh"):
        Recipe.load("no_such_recipe")


def test_a_file_finds_its_recipe(tmp_path, monkeypatch):
    monkeypatch.setenv("STARKFIELD_RECIPES", str(tmp_path / "user"))
    assert find("tests/data/magnetic/heat_capacity.dat") == ["qd_hc"]
    assert find("tests/data/magnetic/mpms3.dat") == ["qd_mh", "qd_mt"]
    assert find(write(tmp_path / "a.csv", "1,2\n3,4\n")) == []


@pytest.mark.parametrize("name, file, fill", [
    ("qd_mh", "mpms3.dat", {"mass": 12.9, "molar_mass": 250.0, "ions": 1}),
    ("qd_mt", "mpms3.dat", {"mass": 12.9, "molar_mass": 250.0, "ions": 1}),
    ("qd_mt", "mpms_rso.dat", {"mass": 13.3, "molar_mass": 250.0, "ions": 1}),
    ("qd_hc", "heat_capacity.dat", {"ions": 1})])
def test_shipped_recipes_on_real_files(name, file, fill):
    """Public instrument files (tests/data/magnetic/README.md). The first row, by hand."""
    path = f"tests/data/magnetic/{file}"
    data = Recipe.load(name).filled(**fill).apply(path)
    if name == "qd_hc":                            # Samp HC and its error of the first data row
        assert data.y[0] == pytest.approx(0.015812574) and data.shape[0] == pytest.approx(4.947e-5)
        assert data.field == pytest.approx(9.0000258)                  # 90000.258 Oe
    elif file == "mpms_rso.dat":                   # 0.1224032 emu at 999.9999 Oe, 13.3 mg
        assert data.y[0] == pytest.approx(0.1224032 * 250 / 13.3e-3 / 999.9999, rel=1e-6)
        assert data.field == pytest.approx(0.09999999, rel=1e-4)
    else:
        assert len(data) == 6 and data.T[0] == pytest.approx(1.97356003522873)
        assert not data.known


def test_propose(tmp_path):
    path = write(tmp_path / "m.csv", "Field (T),Temp (K),M (mu_B)\n0,2,0\n1,2,1\n")
    proposed, notes = propose(path, "magnetization")
    assert proposed.columns == {"B": "Field", "M": "M", "T": "Temp"}
    assert len(proposed.apply(path)) == 2
    assert len(notes) == 3 and all(n.startswith("proposed:") for n in notes)
    assert proposed.description.startswith("PROPOSED")


#: what a user can be asked, with a value for each
ANSWERS = {"mass": 12.9, "molar_mass": 250.0, "ions": 1, "T": 5.0, "medium": "air",
           "x_unit": "nm", "kind": "absorption", "Q": 1.5, "x_min": -0.5, "x_max": -0.2,
           "E_step": 0.05}
SAMPLE = {"mass", "molar_mass", "ions"}


@pytest.mark.parametrize("file, kind, asks", [
    ("magnetic/mpms3.dat", "magnetization", SAMPLE),
    ("magnetic/mpms3.dat", "susceptibility", SAMPLE),
    ("magnetic/mpms_rso.dat", "magnetization", SAMPLE),
    ("magnetic/mpms_rso.dat", "susceptibility", SAMPLE),
    ("magnetic/heat_capacity.dat", "heat-capacity", {"ions"}),
    ("neutron/ill_tas_scan.dat", "neutron-spectrum", {"T", "Q"}),
    ("neutron/mslice.spe", "neutron-spectrum", {"T", "Q", "x_min", "x_max", "E_step"}),
    ("optical/andor_raman1.asc", "optical-spectrum", {"T", "x_unit", "kind"}),
    ("optical/andor_step_and_glue.spe", "optical-spectrum", {"T", "medium", "kind"}),
    ("optical/ocean_spectrasuite.txt", "optical-spectrum", {"T", "medium", "kind"}),
    ("optical/opus_two_spectra.0", "optical-spectrum", {"T"})])
def test_a_proposed_recipe_works_on_a_real_file(file, kind, asks, tmp_path):
    """It asks for what no file holds, in words; with that it gives the data set, also after
    saving and loading."""
    path = f"tests/data/{file}"
    proposed, notes = propose(path, kind)
    assert set(proposed.asks()) == asks and all("?" != c for c in proposed.columns.values())
    with pytest.raises(ValueError) as refused:
        proposed.apply(path)
    assert all(f"{name}=..." in str(refused.value) for name in asks)
    proposed.save(tmp_path / "r.json")
    answers = {n: ANSWERS[n] for n in asks}
    if file.endswith("mslice.spe"):                      # it has pixels without counts
        answers["zeros"] = "counted"
    data = Recipe.load(tmp_path / "r.json").filled(**answers).apply(path)
    assert len(data) > 0 and any(n.startswith("proposed:") for n in notes)
    assert not any("among )" in n for n in notes)


@pytest.mark.parametrize("file, kind, words", [
    ("magnetic/acms.dat", "magnetization", "no column has a unit mu_B"),
    ("magnetic/mpms3.dat", "heat-capacity", "no column has a unit J/(mol K)"),
    ("magnetic/bes3t_cw.DSC", "resonance-fields", "this file is a spectrum"),
    ("magnetic/bes3t_cw.DTA", "resonance-fields", "this file is a spectrum"),
    ("magnetic/winepr_cw.par", "resonance-fields", "this file is a spectrum"),
    ("magnetic/winepr_cw.spc", "resonance-fields", "this file is a spectrum"),
    ("magnetic/bes3t_cw_export.txt", "optical-spectrum", "'column 1' [no unit]"),
    ("magnetic/winepr_cw_export.txt", "optical-spectrum", "'column 1' [no unit]"),
    ("neutron/nist_ice_scan.bt7", "neutron-spectrum", "has one value only"),
    ("neutron/spice_scan.dat", "neutron-spectrum", "has one value only")])
def test_a_proposed_recipe_says_what_is_missing(file, kind, words):
    proposed, notes = propose(f"tests/data/{file}", kind)
    assert "?" in proposed.columns.values()
    assert any("CHOOSE" in n and words in n for n in notes), notes
    with pytest.raises(ValueError, match="no column for"):
        proposed.filled(**{n: 5.0 for n in proposed.asks()}).apply(f"tests/data/{file}")


def test_an_incomplete_file_says_which_is_missing():
    with pytest.raises(ValueError, match="bruker_epr_not_spc.PAR that belongs to it is missing"):
        propose("tests/data/optical/bruker_epr_not_spc.spc", "optical-spectrum")


@pytest.mark.parametrize("unit, factor", [("J/mole-K", None), ("uJ/K", 1e-6), ("mJ/K", 1e-3)])
def test_the_shipped_heat_recipe_in_both_units(tmp_path, unit, factor):
    """A heat capacity of the whole sample needs its mass and molar mass, one per mole does not."""
    text = Path("tests/data/magnetic/heat_capacity.dat").read_text(encoding="latin-1")
    path = tmp_path / "hc.dat"
    path.write_text(text.replace("(J/mole-K)", f"({unit})"), encoding="latin-1")
    recipe = Recipe.load("qd_hc")
    assert recipe.asks() == ["ions"] and recipe.optional() == ["mass", "molar_mass"]
    if factor is None:
        assert recipe.filled(ions=1).apply(path).y[0] == pytest.approx(0.015812574)
        return
    with pytest.raises(ValueError, match="give mass=... molar_mass=..."):
        recipe.filled(ions=1).apply(path)
    data = recipe.filled(ions=2, mass=15.8, molar_mass=625.559).apply(path)
    # C per mole of ion = C of the sample / (moles of formula units x ions)
    moles = 15.8e-3 / 625.559
    assert data.y[0] == pytest.approx(0.015812574 * factor / moles / 2, rel=1e-9)
    assert data.shape[0] == pytest.approx(4.947e-5 * factor / moles / 2, rel=1e-4)


@pytest.mark.parametrize("name, file, said", [
    ("neutron_cut", "neutron/mslice.spe", "no column 'Q'"),
    ("neutron_cut", "neutron/ill_tas_scan.dat", "no column 'E' or 'Energy'"),
    ("absorption", "optical/ocean_spectrasuite.txt", "no column 'Absorbance'"),
    ("absorption", "optical/opus_two_spectra.0", "choose part="),
    ("absorption", "optical/andor_step_and_glue.spe", "no column 'Absorbance'")])
def test_shipped_recipes_refuse_real_files_that_lack_their_columns(name, file, said):
    """None of the public neutron and optical files holds what these two recipes take (a map in
    |Q|; an absorbance against wavelength): they say so and point to "recipe new"."""
    recipe = Recipe.load(name)
    filled = recipe.filled(**dict.fromkeys(recipe.asks(), 5.0) | ({"medium": "air"}
                           if "medium" in recipe.asks() else {}))
    with pytest.raises(ValueError, match=said) as refused:
        filled.apply(f"tests/data/{file}")
    assert "starkfield recipe new" in str(refused.value) or said == "choose part="


def test_a_step_of_a_laboratory(tmp_path):
    from starkfield import _steps

    @step("halve")
    def halve(t, column):
        out = _steps.copy_table(t)
        out.columns[column] = out.columns[column] / 2
        out.notes.append("halved")
        return out

    try:
        path = write(tmp_path / "a.csv", "T (K),m\n2,3\n4,1.5\n")
        data = recipe(steps=[{"step": "halve", "column": "m"}]).apply(path)
        assert list(data.y) == [1.5, 0.75] and "halved" in data.history
        with pytest.raises(ValueError, match="exists"):
            step("halve")(halve)
    finally:
        del _steps._STEPS["halve"]


def test_both_files_of_a_bruker_pair_are_listed(tmp_path):
    for name in ("run.DSC", "run.DTA", "run.txt"):
        write(tmp_path / name, "")
    assert recipe().data_files(tmp_path / "run.DTA") == [tmp_path / "run.DSC"]


# ---------------------------------------------------------------- what is refused or left out

def test_indirect_geometry():
    """Fixed Ef = 81.804 meV (k_f = 2 pi); with 3 Ef transferred, Ei = 4 Ef and k_i = 4 pi:
    at 2 theta = 60 deg, Q^2 = (16 + 4 - 8) pi^2."""
    t = table({"a": "deg", "E": "meV"}, a=[60.0], E=[3 * 81.804])
    out = run("two_theta_to_q", t, angle="a", energy="E", Ef=81.804)
    assert out["Q"] == pytest.approx([np.sqrt(12) * np.pi], rel=1e-4)


@pytest.mark.parametrize("system, N", [("si", 1.0), ("cgs", 4 * np.pi)])
def test_demagnetising_field_of_a_thin_plate(system, N):
    """A plate across the field, N = 1 (SI): chi_int = chi / (1 - chi_V) and B_int = B - mu0 M.
    With 0.5 emu/mol in 4 pi cm^3/mol, chi_V = 4 pi 0.5 / (4 pi) = 0.5; with 1000 emu/mol in
    10 cm^3/mol, M = 1e5 A/m."""
    chi = table({"x": "emu/mol"}, x=[0.5])
    out = run("demagnetise", chi, N=N, system=system, correct="chi", molar_volume=4 * np.pi,
              column="x")
    assert out["x"][0] == pytest.approx(1.0, rel=1e-9)
    moment = table({"m": "emu/mol", "B": "T"}, m=[1000.0], B=[1.0])
    out = run("demagnetise", moment, N=N, system=system, correct="field", molar_volume=10.0,
              column="m", field="B")
    assert out["B"][0] == pytest.approx(1 - 4e-7 * np.pi * 1e5, rel=1e-8)


def test_a_negative_error_marks_a_point_that_is_no_measurement(tmp_path):
    t = table({}, {"y": "s"}, x=[1.0, 1.0, 2.0, 2.0], y=[9.0, 4.0, 5.0, 7.0],
              s=[-1.0, 2.0, 1.0, 1.0])
    for name, options in [("rebin", {"width": 1.0}), ("average_repeats", {"tolerance": 0.1})]:
        out = run(name, t, x="x", **options)
        assert out["y"] == pytest.approx([4.0, 6.0]) and out["s"] == pytest.approx(
            [2.0, np.sqrt(2) / 2])
        assert any("1 points with an error below 0 left out" in n for n in out.notes)
    base = table({}, {"y": "s"}, x=[0.0, 1.0, 2.0, 3.0], y=[1.0, 1.0, 9.0, 1.0],
                 s=[1.0, 1.0, -1.0, 1.0])
    out = run("baseline", base, x="x", y="y", degree=0, ranges=[[0, 3]])
    assert out["y"] == pytest.approx([0.0, 0.0, 0.0]) and list(out["x"]) == [0, 1, 3]
    (tmp_path / "bg.csv").write_text("x (K),y (emu),dy (emu)\n0,1,0.3\n5,9,-1\n10,3,0.3\n",
                                     encoding="utf-8")
    data = table({"x": "K", "y": "emu"}, {"y": "s"}, x=[5.0, 7.0], y=[10.0, 10.0], s=[-1.0, 0.4])
    out = run("subtract", data, file=str(tmp_path / "bg.csv"), x="x", y="y",
              columns={"x": "x", "y": "y", "sigma": "dy"})
    # the flagged background point at 5 is not used: the background at 7 is 1 + 0.7 * 2
    assert list(out["x"]) == [7.0] and out["y"] == pytest.approx([10 - 2.4])
    assert sum("below 0" in n for n in out.notes) == 2


def test_points_without_an_error_are_left_out_of_a_data_set(tmp_path):
    path = write(tmp_path / "a.csv", "T (K),m (emu/mol),dm (emu/mol)\n2,3,0.1\n3,0,0\n4,1,0.1\n")
    data = recipe(columns={"T": "T", "chi": "m", "sigma": "dm"}).apply(path)
    assert len(data) == 2 and any("1 points with a sigma of 0" in line for line in data.history)
    assert any("1 points with a sigma of 0" in line for line in data.notes)
    path = write(path, "T (K),m (emu/mol),dm (emu/mol)\n2,3,0\n3,1,0\n")
    with pytest.raises(ValueError, match="every point has a sigma of 0"):
        recipe(columns={"T": "T", "chi": "m", "sigma": "dm"}).apply(path)


def test_errors_in_another_unit_are_refused(tmp_path):
    path = write(tmp_path / "a.csv", "T (K),M (emu),S (percent)\n2,3,1\n3,2,1\n")
    r = recipe(columns={"T": "T", "chi": "M", "sigma": "S"}, units={},
               steps=[{"step": "molar", "column": "M", "mass": 1.0, "mass_unit": "g",
                       "molar_mass": 100.0, "ions": 1}])
    with pytest.raises(ValueError, match="errors must be in the unit of the data"):
        r.apply(path)
    write(tmp_path / "bg.csv", "x (K),y (emu),dy (percent)\n0,1,1\n10,1,1\n")
    with pytest.raises(ValueError, match="errors must be in the unit"):
        run("subtract", table({"x": "K", "y": "emu"}, x=[5.0], y=[1.0]),
            file=str(tmp_path / "bg.csv"), x="x", y="y",
            columns={"x": "x", "y": "y", "sigma": "dy"})


def test_wavelengths_in_air_are_not_called_vacuum_ones():
    with pytest.raises(ValueError, match="one of the two is wrong"):
        run("air_to_vacuum", table({"l": "nm_air"}, l=[980.0]), column="l", medium="vacuum")


def test_si_units_of_a_moment():
    """1 A m^2 = 1000 emu; 1 A m^2/kg = 1 emu/g. Hand numbers for 2 g of 500 g/mol."""
    out = run("molar", table({"m": "A m^2"}, m=[0.004]), column="m", ions=1, mass=2.0,
              mass_unit="g", molar_mass=500.0)
    assert out["m"][0] == pytest.approx(0.004 * 1000 / (2.0 / 500.0)) and out.units["m"] == "emu/mol"
    out = run("molar", table({"m": "Am2/kg"}, m=[3.0]), column="m", ions=2, molar_mass=500.0)
    assert out["m"][0] == pytest.approx(3.0 * 500.0 / 2)


@pytest.mark.parametrize("value, said", [("12,3", "decimal point, not a comma"), (True, "True"),
                                         ("many", "got 'many'")])
def test_a_wrong_number_is_named(tmp_path, value, said):
    path = write(tmp_path / "a.csv", "T (K),m (emu)\n2,3\n3,2\n")
    r = recipe(columns={"T": "T", "chi": "m"}, units={},
               steps=[{"step": "molar", "column": "m", "mass": "ask:mass", "mass_unit": "mg",
                       "molar_mass": 100.0, "ions": 1}])
    with pytest.raises(ValueError, match=f"mass must be a number.*{said}"):
        r.filled(mass=value).apply(path)
    path = write(tmp_path / "b.csv", "T (K),m (emu/mol)\n2,3\n3,2\n")
    with pytest.raises(ValueError, match="susceptibility: T must be a number"):
        Recipe("susceptibility", columns={"chi": "m"}, units={"m": "emu/mol"},
               options={"T": "1,5"}).apply(path)


def test_junk_beside_the_recipes(tmp_path, monkeypatch):
    monkeypatch.setenv("STARKFIELD_RECIPES", str(tmp_path / "none"))
    (tmp_path / "deep.json").write_text("[" * 100000, encoding="utf-8")
    assert "qd_mh" in library(tmp_path) and find(__file__, tmp_path) == []
    # Python 3.14 with a large stack reads on to the end of the text, which is no JSON
    with pytest.raises(ValueError, match="deep.json: (.* nested too deeply|Expecting value)"):
        Recipe.load(tmp_path / "deep.json")
    with pytest.raises(ValueError, match="step 1 needs"):
        recipe(steps=[{"step": [1]}])


@pytest.mark.parametrize("file, kind, other", [
    ("optical/andor_step_and_glue.spe", "optical-spectrum", "neutron/mslice.spe"),
    ("neutron/mslice.spe", "neutron-spectrum", "optical/andor_step_and_glue.spe"),
    ("optical/ocean_spectrasuite.txt", "optical-spectrum", "magnetic/bes3t_cw_export.txt"),
    ("neutron/ill_tas_scan.dat", "neutron-spectrum", "magnetic/mpms3.dat")])
def test_a_proposed_recipe_is_marked_for_its_format_only(file, kind, other):
    """The same extension is not the same format."""
    recipe, _ = propose(f"tests/data/{file}", kind)
    assert recipe.matches(f"tests/data/{file}") and not recipe.matches(f"tests/data/{other}")


def test_a_map_is_cut_and_not_pooled():
    path = "tests/data/neutron/mslice.spe"
    recipe, notes = propose(path, "neutron-spectrum")
    assert any("not pooled" in n for n in notes) and any("Q=0 only if" in n for n in notes)
    with pytest.raises(ValueError, match="x_min=.*x_max="):
        recipe.filled(T=5.0, Q=1.5, E_step=0.05).apply(path)
    data = recipe.filled(T=5.0, Q=1.5, E_step=0.05, x_min=-0.5, x_max=-0.2,
                         zeros="counted").apply(path)
    assert 0 < len(data) <= 40                        # one point per 0.05 meV up to 1.94 meV
    assert recipe.filled(T=5.0, Q=0.0, E_step=0.05, x_min=-0.5, x_max=-0.2,
                         zeros="counted").apply(path)


@pytest.mark.parametrize("momenta, asks, column", [
    ([1.5, 1.5, 1.5, 1.5], {"T"}, "column:@_Q"),
    ([1.0, 1.0, 2.0, 2.0], {"T", "Q_min", "Q_max", "E_step"}, ["ask:Q_min", "ask:Q_max"])])
def test_q_of_a_proposal(tmp_path, momenta, asks, column):
    path = tmp_path / "scan.csv"
    path.write_text("Q (1/A),E (meV),I\n" + "".join(
        f"{q},{e},1\n" for q, e in zip(momenta, (5, 6, 5, 6))), encoding="utf-8")
    recipe, _ = propose(path, "neutron-spectrum")
    assert set(recipe.asks()) == asks and recipe.options["Q"] == column


def test_h_k_l_need_the_lattice():
    _, notes = propose("tests/data/neutron/ill_tas_scan.dat", "neutron-spectrum")
    assert any("needs the lattice" in n for n in notes), notes


def test_an_absorbance_is_not_asked_about(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("Energy (cm^-1),Absorbance\n10300,0.1\n10301,0.2\n10302,0.1\n",
                    encoding="utf-8")
    recipe, _ = propose(path, "optical-spectrum")
    assert recipe.asks() == ["T"] and "kind" not in recipe.options


def test_counts_as_an_emission_spectrum():
    path = "tests/data/optical/ocean_spectrasuite.txt"
    recipe, notes = propose(path, "optical-spectrum")
    assert any("kind=emission" in n for n in notes)
    data = recipe.filled(T=5.0, medium="air", kind="emission", upper="2F5/2").apply(path)
    assert not any("absorption" in a for a in data.assumed)


# ---------------------------------------------------------------- sigma as a percentage

@pytest.mark.parametrize("quantity, unit", [("chi", "emu/mol"), ("chiT", "emu K/mol"),
                                            ("inverse", "mol/emu")])
def test_sigma_in_percent_is_a_part_of_each_value(tmp_path, quantity, unit):
    path = write(tmp_path / "a.csv", "T (K),m\n2,0.2\n100,-0.004\n300,0.002\n")
    stated = recipe(units={"m": unit}, options={"quantity": quantity, "sigma": "0.5%"})
    asked = recipe(units={"m": unit}, options={"quantity": quantity}).filled(sigma="0.5 %")
    for made in (stated, asked):
        data = made.apply(path)
        assert data.known and data.to_data(data.y) == pytest.approx([0.2, -0.004, 0.002])
        assert data.shape / data.factor == pytest.approx([0.001, 0.00002, 0.00001])
        assert any("sigma = 0.5" in line for line in data.history)
        assert not any("no sigma given" in line for line in data.history)


def test_sigma_in_percent_of_g_values(tmp_path):
    path = write(tmp_path / "g.csv", "angle (deg),g\n0,6.0\n90,-2.0\n")
    data = Recipe("g-values", columns={"values": "g", "angle": "angle"},
                  options={"plane": ["z", "x"], "sigma": "2%"}).apply(path)
    assert data.known and data.shape == pytest.approx([0.12, 0.04])


@pytest.mark.parametrize("change, said", [
    (dict(options={"sigma": "one%"}), "write a positive number before the %"),
    (dict(options={"sigma": "-1%"}), "write a positive number before the %"),
    (dict(options={"sigma": "0%"}), "write a positive number before the %"),
    (dict(options={"sigma": "1%"}, columns={"T": "T", "chi": "m", "sigma": "dm"}), "given twice"),
    (dict(options={"sigma": "0.5"}), "sigma must be a number")])
def test_sigma_in_percent_that_cannot_be_taken(tmp_path, change, said):
    path = write(tmp_path / "a.csv", "T (K),m (emu/mol),dm (emu/mol)\n2,3,0.1\n3,0,0.1\n4,1,0.1\n")
    with pytest.raises(ValueError, match=said):
        recipe(**change).apply(path)


def test_sigma_in_percent_of_a_small_value_is_that_of_1_percent_of_the_largest(tmp_path):
    path = write(tmp_path / "a.csv", "T (K),m (emu/mol)\n2,2\n100,0.001\n300,0\n")
    data = recipe(options={"sigma": "1%"}).apply(path)
    assert data.shape / data.factor == pytest.approx([0.02, 0.0002, 0.0002])
    assert any("1 % of the largest" in line and "after the steps" in line for line in data.history)
    assert not [n for n in data.notes if "sigma in percent" in n]
    write(path, "T (K),m (emu/mol)\n2,0\n3,0\n")
    with pytest.raises(ValueError, match="all values of column 'm' are exactly 0"):
        recipe(options={"sigma": "1%"}).apply(path)


@pytest.mark.parametrize("step, said", [
    ({"step": "average_repeats", "x": "T", "tolerance": 0.1}, "after an average of n rows"),
    ({"step": "rebin", "x": "T", "width": 0.5}, "after an average of n rows"),
    ({"step": "subtract", "file": "bg.csv", "x": "T", "y": "m", "columns": {"x": "T", "y": "m"}},
     "after a subtraction the real errors are larger"),
    ({"step": "baseline", "x": "T", "y": "m", "degree": 0, "ranges": [[90, 300]]},
     "after a subtraction the real errors are larger")])
def test_sigma_in_percent_after_a_step_says_of_which_value(tmp_path, step, said):
    rows = "T (K),m (emu/mol)\n2,0.2\n2,0.202\n10,0.05\n100,0.005\n200,0.004\n"
    path = write(tmp_path / "a.csv", rows)
    write(tmp_path / "bg.csv", "T (K),m (emu/mol)\n1,0.001\n300,0.001\n")
    data = recipe(steps=[step], options={"sigma": "1%"}).apply(path)
    (note,) = [n for n in data.notes if "sigma in percent" in n]
    assert f"taken after the step {step['step']}" in note and said in note
    assert "A column of errors goes through the steps" in note
    assert note.removeprefix(f"{data.name}: ").startswith(_WARNED)
    # errors that go through the steps, or none: nothing to say
    assert not [n for n in recipe(steps=[step]).apply(path).notes if "percent" in n]


def test_sigma_in_percent_is_not_taken_for_levels(tmp_path):
    path = write(tmp_path / "a.csv", "E (cm^-1)\n0\n200\n")
    r = Recipe("levels", columns={"levels": "E"}, options={"sigma": "1%"})
    with pytest.raises(ValueError, match="percent of each value are taken for susceptibility"):
        r.apply(path)


def test_an_empty_json_file_beside_a_project_is_no_broken_recipe(tmp_path, caplog):
    """The shell makes out.json before "starkfield ... --json > out.json" runs."""
    (tmp_path / "out.json").write_text("")
    (tmp_path / "bad.json").write_text("{")
    broken = {}
    assert "out" not in library(tmp_path, broken)
    assert "out" not in broken and "bad" in broken
    assert "bad.json" in caplog.text and "out.json" not in caplog.text
