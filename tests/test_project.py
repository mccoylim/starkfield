"""From a file on disk to a fitted Hamiltonian: every kind of data as file -> recipe -> project ->
fit -> report, on data simulated with the forward modules (not with the data sets) at known
parameters; and project files, paths, hostile input and the command line.

Yb3+ in D2d with all 14 states. B20 and B40 are fitted, the other parameters are held at the truth,
so each kind alone determines the two, and a truth outside a few standard errors is a real failure.
"""
import json
import os
import re
import runpy
import shlex
import shutil
from pathlib import Path

import numpy as np
import pytest
from scipy import constants, stats
from test_docs import page, run_page, workplace

from starkfield.cli import main
from starkfield.io import load_problem, parse_problem, save_problem
from starkfield.magnetism import heat_capacity, powder_magnetization
from starkfield.neutron import Neutron
from starkfield.optical import air_index
from starkfield.recipe import Recipe
from starkfield.report import write_report

TRUTH = {"B20": 400.0, "B40": -800.0}
PROBLEM = """
ion       Yb3+
group     D2d
free_ion  LaF3
[parameters]
zeta  2900
B20   free
B40   free
B44   -900
B60   -23
B64   -512
"""
EMU = constants.N_A * constants.physical_constants["Bohr magneton"][0] * 1e3  # emu/mol per mu_B
CM_PER_MEV = 1e-3 * constants.e / (constants.h * constants.c * 100)
MASS, MOLAR = 12.0e-3, 300.0                                     # g, g/mol


@pytest.fixture(scope="module")
def true():
    problem = parse_problem(PROBLEM.replace("B20   free", "B20 400 free")
                            .replace("B40   free", "B40 -800 free"))
    params = problem.params()
    return problem.hamiltonian, params, problem.hamiltonian.solve(params)


def noise(n, sigma, seed=1):
    return sigma * np.random.default_rng(seed).standard_normal(n)


def csv(path, header, *columns):
    rows = [",".join(f"{v:.10g}" for v in row) for row in zip(*columns)]
    path.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")


def multivu(path, application, header, *columns):
    """A .dat file in the layout of MultiVu."""
    rows = [",".join(f"{v:.10g}" for v in row) for row in zip(*columns)]
    path.write_text("\n".join(["[Header]", f"BYAPP,{application},1.0", "[Data]", header, *rows])
                    + "\n", encoding="utf-8")


# ---------------------------------------------------------------- one file of each kind

def levels_file(folder, true):
    h, params, scheme = true
    energies = np.r_[0.0, scheme.energies[1:] - scheme.energies[0]]
    csv(folder / "levels.csv", "level (cm^-1),error (cm^-1)",
        energies + noise(len(energies), 1.0) * (energies > 0), np.ones(len(energies)))
    Recipe("levels", columns={"levels": "level", "sigma": "error"}).save(folder / "lv.json")
    return "lv levels.csv lv.json", len(energies) - 1


def optical_file(folder, true):
    """Absorption from the ground doublet to 2F5/2: Gaussians at the calculated energies."""
    h, params, scheme = true
    upper = scheme.energies[4:] - scheme.energies[0]
    x = np.arange(upper.min() - 60, upper.max() + 60, 1.0)
    y = sum(a * np.exp(-4 * np.log(2) * ((x - e) / 8) ** 2)
            for a, e in zip((1.0, 0.6, 0.8), upper)) + 0.05
    csv(folder / "abs.csv", "Energy (cm^-1),Absorbance", x, y + noise(len(x), 0.01))
    Recipe("optical-spectrum", columns={"energy": "Energy", "signal": "Absorbance"},
           options={"T": 4.0, "background": "constant"}).save(folder / "abs.json")
    return "abs abs.csv abs.json sigma=0.01", len(x)


def absorption_file(folder, true, medium="air"):
    """The same spectrum as recorded against wavelength in air, for the shipped recipe."""
    h, params, scheme = true
    upper = scheme.energies[4:] - scheme.energies[0]
    nm = np.arange(1e7 / (upper.max() + 60), 1e7 / (upper.min() - 60), 0.1)     # in vacuum
    y = sum(a * np.exp(-4 * np.log(2) * ((1e7 / nm - e) / 8) ** 2)
            for a, e in zip((1.0, 0.6, 0.8), upper)) + 0.05
    csv(folder / "uvvis.csv", "Wavelength (nm),Absorbance", nm / air_index(nm),
        y + noise(len(nm), 0.01))
    return f"uv uvvis.csv absorption T=4 medium={medium} sigma=0.01", len(nm)


def neutron_file(folder, true):
    """A map I(Q, E) of the ground multiplet, cut and averaged by the recipe."""
    h, params, scheme = true
    E = np.arange(10.0, 70.0, 0.5)                                     # meV
    rows = []
    for Q in np.linspace(1.0, 3.0, 9):
        y = Neutron(scheme).spectrum(E, 5.0, 80.0, 2.5, Q=Q, form_factor="Yb3+", elastic=False)
        rows += [(Q, e, v) for e, v in zip(E, y)]
    Q, E_, y = np.array(rows).T
    sigma = 0.02 * y.max()
    csv(folder / "map.csv", "Q (1/A),E (meV),I,dI", Q, E_, y + noise(len(y), sigma),
        np.full(len(y), sigma))
    return ("cut map.csv neutron_cut Q_min=1.5 Q_max=2.5 E_step=0.5 T=5 Ei=80", len(E))


def magnetization_file(folder, true):
    h, params, scheme = true
    fields = np.tile(np.linspace(0.5, 7.0, 6), 2)
    temperatures = np.repeat([2.0, 20.0], 6)
    m = np.array([powder_magnetization(h, params, T, B) for T, B in zip(temperatures, fields)])
    moment = m * EMU * MASS / MOLAR
    multivu(folder / "mh.dat", "MPMS3", "Temperature (K),Magnetic Field (Oe),Moment (emu)",
            temperatures, fields * 1e4, moment * (1 + noise(12, 0.002)))
    return f"mh mh.dat qd_mh mass={MASS * 1e3} molar_mass={MOLAR} ions=1", 12


def susceptibility_file(folder, true):
    h, params, scheme = true
    T = np.linspace(2.0, 300.0, 15)
    m = np.array([powder_magnetization(h, params, t, 0.1) for t in T])
    moment = m * EMU * MASS / MOLAR
    multivu(folder / "mt.dat", "MPMS3", "Temperature (K),Magnetic Field (Oe),Moment (emu)",
            T, np.full(len(T), 1000.0), moment * (1 + noise(len(T), 0.002)))
    return f"mt mt.dat qd_mt mass={MASS * 1e3} molar_mass={MOLAR} ions=1", 15


def heat_file(folder, true):
    h, params, scheme = true
    T = np.linspace(20.0, 300.0, 30)
    C = heat_capacity(scheme, T)
    multivu(folder / "hc.dat", "HeatCapacity",
            "Sample Temp (Kelvin),Samp HC (J/mole-K),Samp HC Err (J/mole-K),Field (Oersted)",
            T, C + noise(len(T), 0.02), np.full(len(T), 0.02), np.zeros(len(T)))
    return "hc hc.dat qd_hc ions=1 lattice=false", 30


def g_of(scheme, angles):
    """|g| of the ground doublet for B at ``angles`` (degrees) from c towards a."""
    tensor = scheme.g_tensor(0)
    return np.array([tensor.along((np.sin(a), 0, np.cos(a))) for a in np.radians(angles)])


def g_file(folder, true):
    angles = np.arange(0.0, 91.0, 10.0)
    csv(folder / "g.csv", "angle (deg),g", angles, g_of(true[2], angles) + noise(10, 0.005))
    Recipe("g-values", columns={"values": "g", "angle": "angle"},
           options={"plane": ["z", "x"]}).save(folder / "g.json")
    return "g g.csv g.json sigma=0.005", 10


def epr_file(folder, true):
    """B = h nu / (g mu_B): the Zeeman splitting of the doublet, to first order."""
    angles = np.arange(0.0, 91.0, 10.0)
    mu_B = constants.physical_constants["Bohr magneton"][0]
    B = constants.h * 9.4e9 / (g_of(true[2], angles) * mu_B) * 1e3               # mT
    csv(folder / "epr.csv", "angle (deg),field (mT)", angles, B + noise(10, 0.2))
    Recipe("resonance-fields", columns={"fields": "field", "angle": "angle"},
           options={"plane": ["z", "x"], "frequency": 9.4, "T": 5.0}).save(folder / "epr.json")
    return "epr epr.csv epr.json sigma=0.2", 10


MAKERS = {"levels": levels_file, "optical": optical_file, "absorption": absorption_file,
          "neutron": neutron_file,
          "magnetization": magnetization_file, "susceptibility": susceptibility_file,
          "heat": heat_file, "g": g_file, "epr": epr_file}
#: the g values of one Kramers doublet fix only one combination of B20 and B40 (correlation
#: -0.99999), so for them B40 is held at the truth and B20 is fitted.
START = dict.fromkeys(("g", "epr"), "B20   450 free\nB40   -800")


def project(folder, line, start=None):
    text = PROBLEM
    if start:
        text = text.replace("B20   free\nB40   free", start)
    path = folder / "project.txt"
    path.write_text(f"{text}[data]\n{line}\n", encoding="utf-8")
    return path


def check_truth(result):
    for name in set(result.values) & set(TRUTH):                  # not the widths of the spectra
        value = TRUTH[name]
        error = result.errors[name]
        assert np.isfinite(error) and error < 100, (name, error)
        assert result.values[name] == pytest.approx(value, abs=4 * error + 0.5), (name, error)


@pytest.mark.parametrize("what", MAKERS)
def test_round_trip(what, tmp_path, true):
    line, points = MAKERS[what](tmp_path, true)
    problem = load_problem(project(tmp_path, line, START.get(what)))
    options = {"method": "multistart", "seed": 0, "n_starts": 4}
    result = problem.data_fit().fit(**options)
    check_truth(result)
    assert result.sets[line.split()[0]][1] >= points * (0.5 if what == "neutron" else 1)
    if what not in ("magnetization", "susceptibility"):                  # sigma was given
        chi2, n = result.sets[line.split()[0]]
        assert stats.chi2.ppf(1e-4, n - 3) < chi2 < stats.chi2.ppf(1 - 1e-4, n), (chi2, n)

    written = write_report(result, problem, tmp_path / "out", fit_options=options)
    names = {p.name for p in written}
    assert {"report.html", "repeat.py", "project.json"} < names
    page = (tmp_path / "out" / "report.html").read_text(encoding="utf-8")
    assert "Warnings" in page or "no warnings" in page
    assert "Assumptions" in page and "10.1063/1.455853" in page          # the free-ion set
    assert not re.search(r"<script|<link|<img[^>]+http|src=\"http|href=\"http", page)
    table = (tmp_path / "out" / f"data_{line.split()[0]}.csv").read_text(encoding="utf-8")
    header = table.splitlines()[0].split(",")
    assert {"observed", "sigma", "calculated"} <= set(header)
    if what != "levels":
        assert "<svg" in page
    # the written project repeats the fit by itself
    again = load_problem(tmp_path / "out" / "project.json")
    assert again.data[0]["recipe"]["kind"] == problem.data[0]["recipe"]["kind"]
    repeated = again.data_fit().fit(**options)
    assert repeated.chi2 == pytest.approx(result.chi2, rel=1e-8)
    compile((tmp_path / "out" / "repeat.py").read_text(encoding="utf-8"), "repeat.py", "exec")


@pytest.fixture
def small(tmp_path, true):
    """A project with a susceptibility and levels."""
    line, _ = susceptibility_file(tmp_path, true)
    path = project(tmp_path, line)
    path.write_text(path.read_text(encoding="utf-8").replace(
        "[data]", "[levels]\n2F7/2: 0 - - -\n[data]"), encoding="utf-8")
    scheme = true[2]
    energies = scheme.energies[:4] - scheme.energies[0]
    text = path.read_text(encoding="utf-8").replace(
        "2F7/2: 0 - - -", "2F7/2: " + " ".join(f"{e:.1f}" for e in energies))
    path.write_text(text, encoding="utf-8")
    return path


def test_project_file_round_trip(small, tmp_path):
    problem = load_problem(small)
    assert problem.to_dict()["version"] == 2
    entry = problem.data[0]
    assert entry["recipe"]["kind"] == "susceptibility" and "ask:" not in json.dumps(entry)
    other = tmp_path / "elsewhere"
    other.mkdir()
    save_problem(problem, other / "p.json")
    saved = json.loads((other / "p.json").read_text(encoding="utf-8"))
    assert saved["data"][0]["file"] == "../mt.dat" and len(saved["data"][0]["sha256"]) == 64
    again = load_problem(other / "p.json")
    data = again.data_sets()[0]
    assert data.name == "mt" and any("outside" in n for n in data.notes)
    assert not any("changed" in n for n in data.notes)
    result = again.data_fit().fit(n_starts=4)
    check_truth(result)
    assert set(result.sets) == {"levels", "mt"}
    assert set(result.information["B20"]) == {"all", "levels", "mt"}


def test_a_changed_file_warns(small, tmp_path, caplog):
    problem = load_problem(small)
    save_problem(problem, tmp_path / "p.json")
    with (tmp_path / "mt.dat").open("a", encoding="utf-8") as file:
        file.write("300,1000,1e-6\n")
    result = load_problem(tmp_path / "p.json").data_fit().fit(n_starts=2)
    assert any("has changed" in w for w in result.warnings)
    assert "has changed" in caplog.text


def test_without_a_library(tmp_path, true, monkeypatch):
    """The written project repeats the recipe: it loads after the recipe file is gone."""
    line, _ = g_file(tmp_path, true)
    save_problem(load_problem(project(tmp_path, line)), tmp_path / "p.json")
    (tmp_path / "g.json").unlink()
    assert len(load_problem(tmp_path / "p.json").data_sets()[0]) == 10


def test_add_data(tmp_path, true):
    line, _ = g_file(tmp_path, true)
    problem = parse_problem(PROBLEM, folder=tmp_path)
    data = problem.add_data("g", "g.csv", str(tmp_path / "g.json"), sigma=0.01)
    assert len(data) == 10 and problem.data[0]["sha256"] and problem.to_dict()["version"] == 2
    with pytest.raises(ValueError, match="taken"):
        problem.add_data("g", "g.csv", str(tmp_path / "g.json"))


def test_old_files_and_versions(tmp_path):
    old = {"format": "starkfield-problem", "version": 1, "ion": "Yb3+", "basis": "multiplet",
           "parameters": {"B20": 1.0}, "free": ["B20"], "levels": [0, 100]}
    problem = parse_problem(json.dumps(old))
    assert problem.to_dict()["version"] == 1 and "data" not in problem.to_dict()
    entry = {"name": "g", "file": "g.csv",
             "recipe": {"kind": "g-values", "columns": {"values": "g"}}}
    for change, message in [({"version": 7}, "reads versions 1 and 2"),
                            ({"version": 1, "data": [entry]}, "need version 2"),
                            ({"version": 2}, "version 2")]:
        with pytest.raises(ValueError, match=message):
            parse_problem(json.dumps(old | change))


@pytest.mark.parametrize("line, message", [
    ("a b", "name file recipe"),
    ("a b.csv qd_mh mass", "NAME=value"),
    ("a.b x.csv qd_mh", "without a dot"),
    ("levels x.csv qd_mh", "taken"),
    ("a x.csv nothing", "there is no recipe"),
    ('a "x y.csv qd_mh', "quote")])
def test_bad_data_lines(line, message):
    with pytest.raises(ValueError, match=message):
        parse_problem(f"{PROBLEM}[data]\n{line}\n")


def test_errors_for_beginners(tmp_path, true):
    problem = parse_problem(f"{PROBLEM}[data]\nmh gone.dat qd_mh mass=1 molar_mass=1 ions=1\n",
                            folder=tmp_path)
    with pytest.raises(ValueError, match="no file 'gone.dat'.*project file"):
        problem.data_fit()
    magnetization_file(tmp_path, true)
    problem = parse_problem(f"{PROBLEM}[data]\nmh mh.dat qd_mh\n", folder=tmp_path)
    with pytest.raises(ValueError, match="mass=..."):
        problem.data_fit()
    with pytest.raises(ValueError, match="data_fit"):
        problem.level_fit()
    with pytest.raises(ValueError, match="free-ion"):
        parse_problem("ion Yb3+\n[levels]\n: 0 1\n").data_fit()
    with pytest.raises(ValueError, match="mark those to fit"):
        parse_problem("ion Yb3+\nfree_ion LaF3\n[parameters]\nB20 1\n[levels]\n: 0 1\n").data_fit()
    with pytest.raises(ValueError, match="observed levels"):
        parse_problem("ion Yb3+\nfree_ion LaF3\n").data_fit()


def test_nothing_from_a_file_runs_in_the_report(tmp_path, true):
    """Names, header text and level labels with HTML, CSV formulas and comment breakers."""
    line, _ = g_file(tmp_path, true)
    evil = "<script>alert(1)</script>-->"
    text = (tmp_path / "g.csv").read_text(encoding="utf-8")
    (tmp_path / "g.csv").write_text(f"# {evil}\nsample: {evil}\n{text}", encoding="utf-8")
    problem = parse_problem(f"citation {evil}\n{PROBLEM}", folder=tmp_path)
    recipe = Recipe.load(tmp_path / "g.json")
    name = "=<b onload=x>"
    problem.add_data(name, "g.csv", recipe, sigma=0.005)
    result = problem.data_fit().fit(n_starts=2)
    write_report(result, problem, tmp_path / "r.html")
    page = (tmp_path / "r.html").read_text(encoding="utf-8")
    assert "<script" not in page and "<b onload" not in page and "&lt;script&gt;" in page
    written = write_report(result, problem, tmp_path / "out")
    for path in written:
        inside = path.relative_to(tmp_path / "out")          # no name leads out of the folder
        assert all(re.fullmatch(r"[\w.-]+", part) and part != ".." for part in inside.parts)
    with pytest.raises(FileExistsError):
        write_report(result, problem, tmp_path / "out")
    write_report(result, problem, tmp_path / "out", overwrite=True)


def test_an_undetermined_parameter_gets_no_error(tmp_path, true):
    """One g value cannot fix two parameters."""
    csv(tmp_path / "one.csv", "angle (deg),g", [0.0], [g_of(true[2], [0.0])[0]])
    Recipe("g-values", columns={"values": "g", "angle": "angle"},
           options={"plane": ["z", "x"], "sigma": 0.01}).save(tmp_path / "g.json")
    problem = load_problem(project(tmp_path, "g one.csv g.json"))
    result = problem.data_fit().fit(n_starts=2)
    assert not result.determined and not any(np.isfinite(list(result.errors.values())))
    write_report(result, problem, tmp_path / "r.html")
    page = (tmp_path / "r.html").read_text(encoding="utf-8")
    assert "not determined" in page and page.index("Warnings") < page.index("Parameters</h2>")


# ---------------------------------------------------------------- command line

def run(capsys, *argv):
    code = main([str(a) for a in argv])
    out, err = capsys.readouterr()
    return code, out, err


def test_cli_data_and_recipes(capsys, tmp_path, monkeypatch, true):
    monkeypatch.setenv("STARKFIELD_RECIPES", str(tmp_path / "user"))
    magnetization_file(tmp_path, true)
    code, out, _ = run(capsys, "data", tmp_path / "mh.dat")
    assert code == 0 and "quantum-design" in out and "Magnetic Field" in out and "qd_mh" in out
    assert json.loads(run(capsys, "data", tmp_path / "mh.dat", "--json")[1])["recipes"]
    code, out, _ = run(capsys, "data", tmp_path / "mh.dat", "--recipe", "qd_mh", "--set",
                       "mass=12", "--set", "molar_mass=300", "--set", "ions=1")
    assert code == 0 and "12 data" in out and "molar" in out
    assert "assumed: powder average (no direction given)" in out
    code, _, err = run(capsys, "data", tmp_path / "mh.dat", "--recipe", "qd_mh")
    assert code == 1 and "mass=..." in err
    assert "bruker-esp" in run(capsys, "formats")[1]
    assert "neutron_cut" in run(capsys, "recipe", "list")[1]
    assert json.loads(run(capsys, "recipe", "show", "qd_hc")[1])["kind"] == "heat-capacity"
    assert not (tmp_path / "user").exists()
    code, out, err = run(capsys, "recipe", "new", tmp_path / "mh.dat", "--kind", "magnetization",
                         "--user", "ours")
    assert code == 0 and "proposed: B = column 'Magnetic Field'" in err
    assert "give for each file: ions=... molar_mass=... mass=..." in err
    assert Recipe.load("ours").columns["T"] == "Temperature"
    assert run(capsys, "recipe", "new", tmp_path / "mh.dat", "--kind", "magnetization",
               "--user", "ours")[0] == 1                                 # not overwritten
    assert run(capsys, "recipe", "new", tmp_path / "mh.dat", "--kind", "magnetization",
               "--user", "../x")[0] == 1


def test_cli_fit_and_report(capsys, small, tmp_path):
    code, out, err = run(capsys, "fit", small, "--starts", 4)
    assert code == 0, err
    assert "without mt" in out and "B20" in out
    assert "\nassumed:\n" in out and "  mt: powder average (no direction given)" in out
    code, out, err = run(capsys, "fit", small, "--starts", 2, "--json")
    assert set(json.loads(out)["result"]["information"]["B20"]) == {"all", "levels", "mt"}
    assert "powder average (no direction given)" in json.loads(out)["assumed"]["mt"]
    assert run(capsys, "fit", small, "--certify")[0] == 1
    assert run(capsys, "fit", small, "--method", "stages")[0] == 1
    code, out, err = run(capsys, "report", small, "--starts", 4)
    assert code == 0, err
    folder = tmp_path / "project_report"
    assert (folder / "report.html").is_file() and str(folder) in out
    assert run(capsys, "report", small, "--starts", 4)[0] == 1          # would overwrite
    assert run(capsys, "report", small, "--starts", 2, "--out", tmp_path / "r.html")[0] == 0
    shutil.rmtree(folder)


def test_cli_report_and_a_data_file_outside_the_folder(capsys, tmp_path, true, caplog):
    work = tmp_path / "work"
    work.mkdir()
    line, _ = susceptibility_file(tmp_path, true)
    path = project(work, line.replace("mt.dat", "../mt.dat"))
    assert run(capsys, "report", path, "--starts", 2)[0] == 0
    assert "../mt.dat NOT copied" in caplog.text and not (work / "project_report" / "data").exists()
    assert run(capsys, "report", path, "--starts", 2, "--include-outside", "--out",
               work / "all")[0] == 0
    assert (work / "all" / "data" / "mt" / "mt.dat").is_file()


def test_error_bar_of_one_g_fit(tmp_path, true):
    """sigma(B20) = sigma_g / |dg/dB20|, with the slope taken by hand from the level scheme."""
    h, params, _ = true
    line, _ = g_file(tmp_path, true)
    result = load_problem(project(tmp_path, line, START["g"])).data_fit().fit(n_starts=2)
    angles = np.arange(0.0, 91.0, 10.0)
    slope = (g_of(h.solve(params | {"B20": 401.0}), angles)
             - g_of(h.solve(params | {"B20": 399.0}), angles)) / 2
    assert result.errors["B20"] == pytest.approx(0.005 / np.linalg.norm(slope), rel=0.05)


def test_report_of_levels_alone_and_single_file_elsewhere(tmp_path, true):
    """Level energies alone go through the data fit like all else; a LevelFit result, which
    states no claim of its own, is refused. The project inside one HTML file names the data files
    from where the report is."""
    scheme = true[2]
    energies = scheme.energies - scheme.energies[0]
    problem = parse_problem(PROBLEM + "[levels]\n: " + " ".join(f"{e:.2f}" for e in energies)
                            + "\n")
    with pytest.raises(TypeError, match="data_fit"):
        write_report(problem.level_fit().fit(n_starts=3), problem, tmp_path / "refused")
    assert not (tmp_path / "refused").exists()
    result = problem.data_fit().fit(n_starts=3)
    write_report(result, problem, tmp_path / "levels")
    rows = (tmp_path / "levels" / "data_levels.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0] == "level,observed,sigma,calculated" and len(rows) == 1 + len(energies)
    line, _ = g_file(tmp_path, true)
    problem = load_problem(project(tmp_path, line, START["g"]))
    result = problem.data_fit().fit(n_starts=2)
    write_report(result, problem, tmp_path / "deeper" / "r.html")
    page = (tmp_path / "deeper" / "r.html").read_text(encoding="utf-8")
    assert "&quot;file&quot;: &quot;../g.csv&quot;" in page


def test_the_medium_of_wavelengths_matters(tmp_path, true):
    """Wavelengths in air taken for vacuum ones put lines near 10^4 cm^-1 too high by
    (n - 1) 10^4 cm^-1 = 2.7 cm^-1, with n - 1 = 2.74e-4 near 1 um."""
    x = {}
    for medium in ("air", "vacuum"):
        line, _ = absorption_file(tmp_path, true, medium)
        x[medium] = load_problem(project(tmp_path, line)).data_sets()[0].x
    assert x["vacuum"] / x["air"] - 1 == pytest.approx(2.74e-4, rel=0.01)


def test_background_of_a_project_moves_with_it(tmp_path, true, caplog):
    """A background file named by the recipe: relative to the project, hashed, rebased on saving."""
    line, _ = susceptibility_file(tmp_path, true)
    (tmp_path / "data").mkdir()
    shutil.move(tmp_path / "mt.dat", tmp_path / "data" / "mt.dat")
    T = np.linspace(1.0, 310.0, 40)
    csv(tmp_path / "data" / "holder.csv", "T (K),moment (emu)", T, np.full(len(T), 1e-9))
    recipe = Recipe.load("qd_mt")
    recipe = Recipe.from_dict(recipe.to_dict() | {"steps": [
        {"step": "subtract", "file": "file:data/holder.csv", "x": "Temperature", "y": "Moment",
         "columns": {"x": "T", "y": "moment"}}, *recipe.steps]})
    recipe.save(tmp_path / "corrected.json")
    line = line.replace("mt.dat qd_mt", "data/mt.dat corrected.json")
    problem = load_problem(project(tmp_path, line))
    before = problem.data_sets()[0]
    (tmp_path / "out").mkdir()
    save_problem(problem, tmp_path / "out" / "p.json")
    entry = json.loads((tmp_path / "out" / "p.json").read_text(encoding="utf-8"))["data"][0]
    assert entry["file"] == "../data/mt.dat"
    assert entry["recipe"]["steps"][0]["file"] == "file:../data/holder.csv"
    assert list(entry["others"]) == ["../data/holder.csv"]
    after = load_problem(tmp_path / "out" / "p.json").data_sets()[0]
    assert after.y == pytest.approx(before.y) and "has changed" not in caplog.text
    csv(tmp_path / "data" / "holder.csv", "T (K),moment (emu)", T, np.full(len(T), 2e-9))
    changed = load_problem(tmp_path / "out" / "p.json").data_sets()[0]
    assert any("holder.csv has changed" in n for n in changed.notes)
    assert not np.allclose(changed.y, before.y, rtol=1e-6, atol=0)


# ---------------------------------------------------------------- what the report may claim

def test_rounding_to_the_error():
    from starkfield.report import _rounded
    assert _rounded(400.00372, 0.0806) == ("400.004", "0.081")
    assert _rounded(-583.802134, 31.2) == ("-584", "31")
    assert _rounded(1234.5, 123.0) == ("1230", "120")
    assert _rounded(2.0, 0.0996) == ("2.00", "0.10")
    assert _rounded(-0.001, 5.0) == ("0.0", "5.0")
    assert _rounded(1.25, float("nan")) == ("1.25", "")


def test_no_error_anywhere_where_the_fit_gives_none(tmp_path):
    """One parameter against levels that need several: no table has an error bar, that of the
    data sets included."""
    problem = parse_problem(json.dumps({"ion": "Er3+", "group": "D3d", "basis": "multiplet",
                                        "parameters": {"B20": 1.0}, "free": ["B20"],
                                        "levels": [0, 100, 105, 110, 115, 120, 125, 130]}))
    result = problem.data_fit().fit(start=problem.start(), seed=1)
    assert result.state == "failed"
    write_report(result, problem, tmp_path / "out")
    assert not any(np.isfinite(v) for cases in result.information.values()
                   for v in cases.values())
    page = (tmp_path / "out" / "report.html").read_text(encoding="utf-8")
    assert "Which data determine what" not in page and "Correlations" not in page
    assert "<td>B20</td>" in page and "No error bars: no acceptable fit" in page
    row = (tmp_path / "out" / "parameters.csv").read_text(encoding="utf-8").splitlines()[1]
    assert row.split(",")[2] == ""


def test_the_report_lists_what_was_assumed(small, tmp_path):
    problem = load_problem(small)
    result = problem.data_fit().fit(n_starts=2)
    write_report(result, problem, tmp_path / "r.html")
    page = (tmp_path / "r.html").read_text(encoding="utf-8")
    listed = page.split("<h2>Assumptions</h2>")[1].split("</ul>")[0]
    for words in ["mt: powder average", "mt: no correction for the demagnetising field",
                  "mt: no sigma given: estimated", "LaF3"]:
        assert words in listed, words
    assert "zero field" not in listed                      # the recipe gave the field


@pytest.mark.parametrize("kind, columns, options, words", [
    ("susceptibility", {"T": "T", "chi": "chi"}, {}, "derivative dM/dH at zero field"),
    ("heat-capacity", {"T": "T", "C": "C"}, {}, "calculated in zero field"),
    ("optical-spectrum", {"energy": "nm", "signal": "chi"}, {"T": 4},
     "taken as vacuum wavelengths"),
    ("optical-spectrum", {"energy": "nm", "signal": "chi"}, {"T": 4},
     "taken as an absorption spectrum"),
    ("neutron-spectrum", {"energy": "E", "intensity": "chi"}, {"T": 4}, "Q = 0")])
def test_assumptions_of_each_kind(tmp_path, kind, columns, options, words):
    path = tmp_path / "d.csv"
    path.write_text("T (K),chi (emu/mol),C (J/mol/K),nm (nm),E (meV)\n2,3,1,900,5\n3,2,2,901,6\n"
                    "4,1,3,902,7\n", encoding="utf-8")
    data = Recipe(kind, columns, options=options).apply(path)
    assert any(words in a for a in data.assumed), data.assumed


def test_the_report_folder_runs_on_its_own(tmp_path, true, capsys):
    """Moved elsewhere, with the originals gone, repeat.py gives the same chi2 and no warning
    about files; a background file comes along."""
    work = tmp_path / "work"
    work.mkdir()
    line, _ = susceptibility_file(work, true)
    csv(work / "holder.csv", "T (K),moment (emu)", [1.0, 310.0], [1e-9, 1e-9])
    recipe = Recipe.load("qd_mt")
    Recipe.from_dict(recipe.to_dict() | {"steps": [
        {"step": "subtract", "file": "file:holder.csv", "x": "Temperature", "y": "Moment",
         "columns": {"x": "T", "y": "moment"}}, *recipe.steps]}).save(work / "c.json")
    problem = load_problem(project(work, line.replace("qd_mt", "c.json")))
    result = problem.data_fit().fit(n_starts=2)
    written = write_report(result, problem, work / "out")
    assert work / "out" / "data" / "mt" / "mt.dat" in written
    moved = tmp_path / "another computer"
    shutil.move(work / "out", moved)
    shutil.rmtree(work)
    again = load_problem(moved / "project.json")
    assert again.data[0]["file"] == "data/mt/mt.dat"
    assert again.data[0]["recipe"]["steps"][0]["file"] == "file:data/mt/holder.csv"
    notes = again.data_sets()[0].notes
    assert not any("outside" in n or "changed" in n for n in notes)
    runpy.run_path(str(moved / "repeat.py"), run_name="__main__")
    assert f"chi2 = {result.chi2:.6g}" in capsys.readouterr().out


def with_background(folder, true, background: Path, named: str | None = None):
    """A susceptibility whose recipe subtracts the holder in ``background``; ``named``: how the
    recipe writes its name."""
    folder.mkdir(exist_ok=True)
    line, _ = susceptibility_file(folder, true)
    csv(background, "T (K),moment (emu)", [1.0, 310.0], [1e-9, 1e-9])
    recipe = Recipe.load("qd_mt").to_dict()
    named = named or Path(os.path.relpath(background, folder)).as_posix()
    recipe["steps"].insert(0, {"step": "subtract", "file": f"file:{named}", "x": "Temperature",
                               "y": "Moment", "columns": {"x": "T", "y": "moment"}})
    Recipe.from_dict(recipe).save(folder / "c.json")
    return load_problem(project(folder, line.replace("qd_mt", "c.json")))


def holds(folder, words):
    return any(words.encode() in p.read_bytes() for p in folder.rglob("*") if p.is_file())


@pytest.mark.parametrize("include_outside", [False, True])
def test_the_report_folder_takes_nothing_a_project_only_names(tmp_path, true, include_outside,
                                                              caplog):
    """A project from somebody else must not collect files into a folder that is sent on: neither
    by the list "others" nor by a "file:" value that is not read."""
    work = tmp_path / "work"
    work.mkdir()
    line, _ = susceptibility_file(work, true)
    problem = load_problem(project(work, line))
    for name in ("secret.txt", "option.txt"):
        (tmp_path / name).write_text("SECRET", encoding="utf-8")
    (work / "beside.txt").write_text("SECRET", encoding="utf-8")
    entry = problem.data[0]
    problem.data = [entry | {
        "others": {str(tmp_path / "secret.txt"): "0" * 64, "beside.txt": "0" * 64},
        "recipe": entry["recipe"] | {"options": {"name": "file:../option.txt"}}}]
    result = problem.data_fit().fit(n_starts=2)
    write_report(result, problem, work / "out", include_outside=include_outside)
    assert not holds(work / "out", "SECRET")
    assert [p.name for p in (work / "out" / "data" / "mt").iterdir()] == ["mt.dat"]
    assert "others" not in json.loads((work / "out" / "project.json").read_text("utf-8"))["data"][0]
    assert "option.txt NOT copied" in caplog.text
    assert "option.txt NOT copied" in (work / "out" / "report.html").read_text(encoding="utf-8")


@pytest.mark.parametrize("where, named", [
    ("holder.csv", None), ("holder.csv", "absolute"), ("holder.csv", "sub/../holder.csv"),
    ("../holder.csv", None), ("../holder.csv", "absolute"), ("../holder.csv", "link.csv")])
def test_a_background_file_inside_or_outside_the_folder(tmp_path, true, caplog, where, named):
    """Inside the project folder it comes along; outside (also behind a link) only on request."""
    work = tmp_path / "work"
    (work / "sub").mkdir(parents=True)
    background = Path(os.path.normpath(work / where))
    text = str(background) if named == "absolute" else named
    if named == "link.csv":
        try:
            os.symlink(background, work / named)
        except OSError:
            pytest.skip("this computer does not make symbolic links")
    problem = with_background(work, true, background, text)
    result = problem.data_fit().fit(n_starts=2)
    inside = where == "holder.csv"
    copy_name = "link.csv" if named == "link.csv" else "holder.csv"

    written = write_report(result, problem, work / "out")
    assert (work / "out" / "data" / "mt" / copy_name in written) is inside
    assert (work / "out" / "data" / "mt" / "mt.dat") in written
    page = (work / "out" / "report.html").read_text(encoding="utf-8")
    assert ("NOT copied (outside the project folder)" in page) is not inside
    assert ("NOT copied" in caplog.text) is not inside
    assert load_problem(work / "out" / "project.json").data_sets()     # on this computer

    write_report(result, problem, work / "all", include_outside=True)
    assert (work / "all" / "data" / "mt" / copy_name).is_file()
    moved = tmp_path / "moved"
    shutil.move(work / "all", moved)
    shutil.rmtree(work)
    background.unlink(missing_ok=True)
    assert load_problem(moved / "project.json").data_sets()


def test_a_data_file_outside_the_folder(tmp_path, true, caplog):
    work = tmp_path / "work"
    work.mkdir()
    line, _ = susceptibility_file(tmp_path, true)
    problem = load_problem(project(work, line.replace("mt.dat", "../mt.dat")))
    result = problem.data_fit().fit(n_starts=2)
    written = write_report(result, problem, work / "out")
    assert not (work / "out" / "data").exists() and not any(p.name == "mt.dat" for p in written)
    assert "../mt.dat NOT copied (outside the project folder)" in caplog.text
    assert load_problem(work / "out" / "project.json").data_sets()
    write_report(result, problem, work / "all", include_outside=True)
    again = load_problem(work / "all" / "project.json")
    assert again.data[0]["file"] == "data/mt/mt.dat" and again.data_sets()


def test_csv_cells_do_not_run_as_formulas(tmp_path, true):
    line, _ = optical_file(tmp_path, true)
    problem = parse_problem(PROBLEM, folder=tmp_path)
    problem.add_data("=1+1", "abs.csv", str(tmp_path / "abs.json"), sigma=0.01)
    result = problem.data_fit().fit(n_starts=2)
    write_report(result, problem, tmp_path / "out")
    rows = (tmp_path / "out" / "parameters.csv").read_text(encoding="utf-8").splitlines()
    assert any(row.startswith("'=1+1.fwhm,") for row in rows)
    assert not any(row.startswith("=") for row in rows)


def test_sigmas_of_levels_stay_with_their_levels(tmp_path, true):
    scheme = true[2]
    energies = np.r_[0.0, scheme.energies[1:] - scheme.energies[0]]
    sigma = np.r_[0.0, 0.5 + np.arange(len(energies) - 1)]       # 0 at the zero of energy
    csv(tmp_path / "l.csv", "level (cm^-1),error (cm^-1)", energies, sigma)
    Recipe("levels", columns={"levels": "level", "sigma": "error"}).save(tmp_path / "l.json")
    problem = load_problem(project(tmp_path, "lv l.csv l.json"))
    result = problem.data_fit().fit(n_starts=2)
    write_report(result, problem, tmp_path / "out")
    table = [r.split(",") for r in
             (tmp_path / "out" / "data_lv.csv").read_text(encoding="utf-8").splitlines()[1:]]
    shown = {float(observed): s for _, observed, s, _ in table}
    for energy, s in zip(energies[1:], sigma[1:]):
        assert float(shown[float(f"{energy:.10g}")]) == pytest.approx(s)


def test_the_figure_shows_residuals_in_sigma(small, tmp_path, monkeypatch):
    matplotlib = pytest.importorskip("matplotlib")
    from matplotlib.axes import Axes
    drawn = []
    original = Axes.plot

    def plot(self, *args, **options):
        drawn.append(np.asarray(args[1], float))
        return original(self, *args, **options)
    monkeypatch.setattr(Axes, "plot", plot)
    matplotlib.use("Agg")
    problem = load_problem(small)
    result = problem.data_fit().fit(n_starts=2)
    write_report(result, problem, tmp_path / "r.html")
    curve = result.curves()["mt"]
    residual = (curve["observed"] - curve["calculated"]) / curve["sigma"]
    assert any(len(y) == len(residual) and np.allclose(np.sort(y), np.sort(residual))
               for y in drawn)


def test_the_commands_of_the_tutorial(tmp_path, monkeypatch, capsys):
    """The pages of docs/tutorial_lab.md: its Python blocks make the files, and then every line of
    its command blocks runs as it is printed."""
    monkeypatch.setenv("STARKFIELD_RECIPES", str(tmp_path / "user"))
    lines = [line for block in re.findall(r"```sh\n(.*?)```", page("tutorial_lab"), re.S)
             for line in block.splitlines()]
    assert len(lines) == 5 and all(line.startswith("starkfield ") for line in lines)
    with workplace():
        run_page("tutorial_lab")
        for line in lines:
            code = main(shlex.split(line, comments=True)[1:])
            assert code == 0, (line, capsys.readouterr().err)
        out = capsys.readouterr().out
        assert "14 data" in out and Path("our_mh.json").is_file()
        assert Path("project_report", "data", "mh", "mh.dat").is_file()
        assert load_problem("project.txt").data_fit().fit().values["B20"] == pytest.approx(
            400, abs=3)


@pytest.mark.parametrize("where", ["beside", "elsewhere"])
def test_the_report_names_no_folder_of_the_user(tmp_path, true, monkeypatch, where):
    """A report is sent to others: no absolute path in any of its files, nor the user's name, also
    for a project that names its files absolutely (one that was never saved)."""
    home = tmp_path / "home" / "jane.doe"
    work = home / "crystals"
    work.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    line, _ = susceptibility_file(work, true)
    csv(work / "holder.csv", "T (K),moment (emu)", [1.0, 310.0], [1e-9, 1e-9])
    recipe = Recipe.load("qd_mt")
    Recipe.from_dict(recipe.to_dict() | {"steps": [
        {"step": "subtract", "file": f"file:{(work / 'holder.csv').as_posix()}",
         "x": "Temperature", "y": "Moment", "columns": {"x": "T", "y": "moment"}},
        *recipe.steps]}).save(work / "c.json")
    absolute = line.replace("mt.dat", (work / "mt.dat").as_posix()).replace("qd_mt", "c.json")
    problem = load_problem(project(work, absolute))
    result = problem.data_fit().fit(n_starts=2)
    out = work if where == "beside" else tmp_path / "sent"
    written = [*write_report(result, problem, out / "report"),
               *write_report(result, problem, out / "one.html")]
    if where == "elsewhere":
        written += write_report(result, problem, out / "without", include_outside=False)
    checked = 0
    for path in written:
        if path.suffix in (".dat",) or path.name == "holder.csv":
            continue
        text = path.read_text(encoding="utf-8")
        text = re.sub(r"@font-face\{[^}]*\}|data:image/png;base64,[^\"]*", "", text)
        assert "jane.doe" not in text and tmp_path.as_posix() not in text, path.name
        checked += 1
    assert checked >= 6
    html = (out / "one.html").read_text(encoding="utf-8")
    assert "mt.dat" in html and "holder.csv" in html


def test_the_report_writes_symbols_and_names_as_the_window_does(tmp_path, true):
    line, _ = susceptibility_file(tmp_path, true)
    problem = load_problem(project(tmp_path, line))
    result = problem.data_fit().fit(n_starts=2)
    write_report(result, problem, tmp_path / "out")
    page_ = (tmp_path / "out" / "report.html").read_text(encoding="utf-8")
    body = re.sub(r"<style>.*?</style>|<pre>.*?</pre>|<svg.*?</svg>", "", page_, flags=re.S)
    text = re.sub(r"<[^>]+>", " ", body)
    for ascii_ in ("cm^-1", "mu_B", "chi2", " dof", "'multistart'", "'full'"):
        assert ascii_ not in text, ascii_
    for shown in ("cm\u207b\u00b9", "\u03c7\u00b2", "degrees of freedom", "Multiple starts",
                  "Susceptibility", "basis: all states",
                  "\u2212", "(molar)"):
        assert shown in text, shown
    # the files that a program reads keep the names of the code, and every number stays
    assert "cm^-1" in (tmp_path / "out" / "parameters.csv").read_text(encoding="utf-8")
    for name, value in result.values.items():
        assert f">{value:.6g}<".replace("-", "\u2212") in page_ or result.errors[name] > 0


def test_sigma_in_percent_from_a_project_line_and_from_set(capsys, tmp_path, true):
    line, n = susceptibility_file(tmp_path, true)
    path = project(tmp_path, f"{line} sigma=2%")
    problem = load_problem(path)
    (data,) = problem.data_sets()
    assert data.known and len(data) == n
    assert data.shape / data.factor == pytest.approx(0.02 * np.abs(data.to_data(data.y)))
    save_problem(problem, tmp_path / "kept.json")
    (again,) = load_problem(tmp_path / "kept.json").data_sets()
    assert np.array_equal(again.shape, data.shape)
    path = project(tmp_path, line)
    code, out, err = run(capsys, "data", tmp_path / "mt.dat", "--recipe", "qd_mt", "--set",
                         f"mass={MASS * 1e3}", "--set", f"molar_mass={MOLAR}", "--set", "ions=1",
                         "--set", "sigma=2%", "--json")
    assert code == 0 and json.loads(out)["sigma_given"], err
    code, out, err = run(capsys, "fit", path, "--set", "mt.sigma=2%", "--starts", 2, "--json")
    assert code == 0, err
    assert not json.loads(out)["result"]["sigmas"]["mt"]["estimated"]


def test_both_fits_of_levels_free_the_same_parameters():
    """A project that marks nothing: all that the group allows, also for --certify and stages."""
    text = ("ion Dy3+\ngroup D3h\nunit cm^-1\nbasis multiplet\nsigma 0.2\n[levels]\n"
            "6H15/2: 0 7.1 10.1 12.5 35.9 38.0 41.6 71.4\n")
    problem = parse_problem(text)
    for fit in (problem.level_fit(), problem.data_fit()):
        assert list(fit.problem.names) == ["B20", "B40", "B60", "B66"]
    held = parse_problem(text.replace("[levels]", "[parameters]\nB20 -30\n[levels]"))
    for fit in (held.level_fit, held.data_fit):
        with pytest.raises(ValueError, match="no parameter is free"):
            fit()
