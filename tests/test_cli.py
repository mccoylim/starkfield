"""Command line: output, files, exit codes and error messages."""
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from starkfield import PointGroup, cli
from starkfield import io as files
from starkfield.cli import main
from starkfield.io import load_problem, load_result, template

CIF = Path(__file__).parent / "data" / "yb2ti2o7.cif"


@pytest.fixture
def problem(tmp_path):
    path = tmp_path / "yb.txt"
    path.write_text(template(), encoding="utf-8")
    return str(path)


def run(capsys, *argv):
    code = main([str(a) for a in argv])
    out, err = capsys.readouterr()
    assert (code == 0) == (err == ""), err
    return code, out, err


def test_levels(capsys, problem):
    expected = load_problem(problem).solve()
    data = json.loads(run(capsys, "levels", problem, "--json", "--unit", "meV")[1])
    assert [r["energy"] for r in data["levels"]] == pytest.approx(expected.energies_in("meV"))
    assert data["levels"][0]["multiplet"] == "2F7/2"
    _, out, _ = run(capsys, "levels", problem)
    table, _, said = out.rstrip("\n").partition("\n# ")
    assert table == expected.to_table()                     # then what the table does not say
    assert said.splitlines()[0].startswith("basis: full")
    assert "H = sum B^k_q C^k_q" in said and "axes: D2d, z the main axis, x on a two-fold" in said
    assert data["basis"] == "full" and data["axes"] == "z the main axis, x on a two-fold axis"
    assert data["unit"] == "meV" and data["params_unit"] == "cm^-1"
    assert data["params"]["B20"] == 400                     # not converted with the energies
    assert "tabular" in run(capsys, "levels", problem, "--latex", "--eigenvectors")[1]
    split = json.loads(run(capsys, "levels", problem, "--json", "--field", 0, 0, 5)[1])
    assert len(split["levels"]) == 14


def test_out_is_never_overwritten_silently(capsys, problem, tmp_path):
    out = tmp_path / "levels.txt"
    assert run(capsys, "levels", problem, "--out", out)[:2] == (0, "")
    first = out.read_text()
    code, _, err = run(capsys, "levels", problem, "--out", out, "--unit", "K")
    assert code == 1 and "--overwrite" in err and out.read_text() == first
    assert run(capsys, "levels", problem, "--out", out, "--unit", "K", "--overwrite")[0] == 0
    assert "E/K" in out.read_text()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["levels.txt", "yb.txt"]


def test_fit_with_a_stand_in(capsys, problem, tmp_path, monkeypatch):
    calls = {}

    class Result:
        problem = SimpleNamespace(level_problems={})

        def summary(self):
            return "the summary"

        def to_dict(self):
            return {"chi2": np.float64(1.5), "errors": {"B20": float("nan")}}

    class Fit:
        def fit(self, **options):
            calls["fit"] = options
            return Result()

    class DataFit(Fit):
        def __init__(self, hamiltonian, sets, params, **options):
            calls.update(options, params=params, sets=[s.name for s in sets])

    class LevelFit(Fit):
        def __init__(self, ion, levels, group, **options):
            calls.update(options, ion=ion.name, levels=levels)

        def certify(self, result, **options):
            calls["certify"] = options
            return result

    monkeypatch.setattr("starkfield.fit.data.DataFit", DataFit)
    stub = ModuleType("starkfield.fit.levels")
    stub.LevelFit = LevelFit
    monkeypatch.setitem(sys.modules, "starkfield.fit.levels", stub)
    assert run(capsys, "fit", problem, "--method", "lm", "--seed", 3)[1] == "the summary\n"
    assert calls["fit"]["method"] == "lm" and calls["fit"]["seed"] == 3
    assert calls["fit"]["start"] == {"zeta": 2900, "B20": 400, "B40": -800, "B44": -900}
    assert not {"max_seconds", "workers", "n_starts"} & set(calls["fit"])
    assert calls["sets"] == ["levels"] and calls["bounds"] == {"B44": (-3000, 0)}
    assert (calls["params"]["B60"], calls["params"]["B64"]) == (-23, -512)
    run(capsys, "fit", problem, "--max-seconds", 2.5, "--workers", 2, "--starts", 7)
    assert [calls["fit"][n] for n in ("max_seconds", "workers", "n_starts")] == [2.5, 2, 7]
    assert "certify" not in calls and "fixed" not in calls          # the level fit was not used
    out = run(capsys, "fit", problem, "--certify", "--starts", 7)[1]
    assert calls["certify"] == {} and out.startswith("Fitted by the level fit (LevelFit)")
    run(capsys, "fit", problem, "--certify", "--max-seconds", 600)
    assert calls["certify"] == {"max_seconds": 600}
    assert calls["fixed"] == {"B60": -23, "B64": -512} and calls["bounds"] == {"B44": (-3000, 0)}
    data = json.loads(run(capsys, "fit", problem, "--json")[1])
    assert data["result"] == {"chi2": 1.5, "errors": {"B20": None}}
    assert data["problem"]["ion"] == "Yb3+" and "fitted_by" not in data
    data = json.loads(run(capsys, "fit", problem, "--json", "--certify")[1])
    assert data["fitted_by"].startswith("Fitted by the level fit")
    run(capsys, "fit", problem, "--json", "--out", tmp_path / "fit.json")
    assert load_result(tmp_path / "fit.json") == data["result"]
    project = load_problem(problem)
    project.search = {"method": "lm", "seed": 5}
    (tmp_path / "s.json").write_text(json.dumps(project.to_dict()), encoding="utf-8")
    run(capsys, "fit", tmp_path / "s.json")
    assert (calls["fit"]["method"], calls["fit"]["seed"]) == ("lm", 5)
    run(capsys, "fit", tmp_path / "s.json", "--method", "multistart", "--seed", 0)
    assert (calls["fit"]["method"], calls["fit"]["seed"]) == ("multistart", 0)


def test_fit_options_reach_the_search(problem):
    """Two worker processes give the result of one; a limit is refused where it has no meaning."""
    def program(*argv):
        return subprocess.run([sys.executable, "-m", "starkfield", "fit", problem, *argv],
                              capture_output=True, text=True)
    one, two = (program("--starts", "4", "--json", "--workers", n) for n in "12")
    assert one.returncode == two.returncode == 0, two.stderr
    first, second = (json.loads(done.stdout) for done in (one, two))
    a, b = first["result"], second["result"]
    assert a["chi2"] == pytest.approx(b["chi2"]) and a["values"] == pytest.approx(b["values"])
    assert first["levels"]["offset"] == "ground"    # "auto" resolved: the zero has no sigma
    short = program("--starts", "50", "--max-seconds", "1e-9")
    assert "time limit" in short.stdout and "1 of" in short.stdout
    assert "Level energies: rms of calculated - observed = " in short.stdout
    refused = program("--method", "lm", "--workers", "2")
    assert refused.returncode == 1 and "for 'multistart'" in refused.stderr


def test_fit_missing(capsys, problem, monkeypatch):
    monkeypatch.setitem(sys.modules, "starkfield.fit.data", None)
    code, _, err = run(capsys, "fit", problem)
    assert code == 1 and "not available" in err


def test_symmetry(capsys):
    data = json.loads(run(capsys, "symmetry", "m-3m", "--J", "7/2", "4", "--json")[1])
    assert data["free"] == ["B40", "B60"] and data["order"] == 48
    assert data["ties"]["B44"]["B40"] == pytest.approx((5 / 14) ** 0.5)
    assert sum(n for _, n, _ in data["levels"]["7/2"]) == 3
    assert sum(n for _, n, _ in data["levels"]["4"]) == PointGroup("Oh").stark_count(4) == 4
    text = run(capsys, "symmetry", "D2d", "--J", "7/2")[1]
    assert "B20 B40 B44 B60 B64" in text and "J = 7/2: 4 levels" in text


def test_convert(capsys):
    """B20 = 2 A20<r2> (Wybourne against Stevens normalisation)."""
    _, out, _ = run(capsys, "convert", "A20=50", "--from", "ar")
    assert out.splitlines()[1].split() == ["B20", "100"]
    data = json.loads(run(capsys, "convert", "B40=100", "--group", "Oh", "--unit-to", "meV",
                          "--json")[1])
    assert data["params"]["B44"] / data["params"]["B40"] == pytest.approx((5 / 14) ** 0.5)
    assert data["params"]["B40"] == pytest.approx(12.39842, abs=1e-5)
    code, _, err = run(capsys, "convert", "B20")
    assert code == 1 and "B20=400" in err
    code, _, err = run(capsys, "convert", "B20=1", "--to", "stevens")
    assert code == 1


def test_spectrum(capsys, problem):
    """Without k'/k the neutron spectrum integrates to the sum rule of the ground multiplet."""
    args = ("spectrum", problem, "--range", -90, 90, "--points", 3601, "--fwhm", 1,
            "--temperature", 10)
    x, y = np.loadtxt(run(capsys, *args)[1].splitlines()).T
    from starkfield.neutron import SIGMA_0
    g = 8 / 7
    assert y.sum() * (x[1] - x[0]) / SIGMA_0 == pytest.approx(2 / 3 * g**2 * 63 / 4, rel=0.01)
    data = json.loads(run(capsys, "spectrum", problem, "--kind", "absorption", "--range", 10000,
                          11000, "--fwhm", 5, "--temperature", 4, "--json")[1])
    assert max(data["y"]) > 0 and "magnetic-dipole" in data["note"]
    code, _, err = run(capsys, "spectrum", problem, "--range", 0, 1, "--fwhm", 1)
    assert code == 1 and "--temperature" in err


def test_charges(capsys):
    from starkfield.cif import read_cif
    from starkfield.ligand_field import point_charge_field
    data = json.loads(run(capsys, "charges", CIF, "--n", 8, "--json")[1])
    assert data["site_symmetry"] == "D3d" and len(data["ligands"]) == 8
    site = data["site"]
    env = read_cif(CIF).environment(site, n=8).choose_axes("symmetry")
    assert data["params"] == pytest.approx({n: v for n, v in point_charge_field(env).items() if v})
    assert set(data["params"]) == {"B20", "B40", "B43", "B60", "B63", "B66"}
    text = run(capsys, "charges", CIF, "--n", 8, "--z", 1, 1, 1)[1]
    assert "estimate" in text and "B20" in text
    code, _, err = run(capsys, "charges", CIF)
    assert code == 1 and "--rmax" in err


def test_template(capsys, tmp_path):
    out = tmp_path / "new.json"
    run(capsys, "template", "--json", "--out", out)
    assert load_problem(out).ion == "Yb3+"
    assert run(capsys, "template")[1] == template()


def test_errors(capsys, tmp_path):
    code, out, err = run(capsys, "levels", tmp_path / "none.txt")
    assert code == 1 and out == "" and "none.txt" in err and len(err.splitlines()) == 1
    bad = tmp_path / "bad.txt"
    bad.write_text("ion Yb3+\ncolour red")
    assert "line 2" in run(capsys, "levels", bad)[2]
    assert "unknown" in run(capsys, "symmetry", "D7")[2].lower()
    with pytest.raises(SystemExit) as exit_:
        main(["levels"])
    assert exit_.value.code == 2


@pytest.mark.parametrize("argv", [
    ["levels", "PROBLEM", "--field", "0", "0", "nan"],
    ["symmetry", "D2d", "--J", "1/0"],
    ["spectrum", "PROBLEM", "--range", "0", "inf", "--fwhm", "1", "--temperature", "4"],
    ["spectrum", "PROBLEM", "--range", "0", "9", "--fwhm", "nan", "--temperature", "4"],
    ["spectrum", "PROBLEM", "--range", "0", "9", "--fwhm", "1", "--temperature", "inf"],
])
def test_wrong_use(capsys, problem, argv):
    with pytest.raises(SystemExit) as exit_:
        main([problem if a == "PROBLEM" else a for a in argv])
    out, err = capsys.readouterr()
    assert exit_.value.code == 2 and out == "" and "error:" in err


@pytest.mark.parametrize("option", ["--eigenvectors", "--latex"])
def test_wrong_use_under_json_is_a_document(capsys, problem, option):
    assert main(["levels", problem, "--json", option]) == 2
    out, err = capsys.readouterr()
    assert json.loads(out)["error"]["kind"] == "usage" and "error:" in err


@pytest.mark.parametrize("argv, message", [
    (["convert", "B20=1", "B20=300"], "B20 is given twice"),
    (["convert", "B20=inf"], "cannot read 'B20=inf'"),
])
def test_wrong_parameters(capsys, argv, message):
    code, out, err = run(capsys, *argv)
    assert code == 1 and out == "" and message in err


@pytest.mark.parametrize("extra, message", [
    ('"k": null', "'k' must be a number"),
    ('"field": [0, 0, 8], "free": ["B20"], "levels": [0, 1]', "starkfield.fit.infield"),
])
def test_problems_that_cannot_be_used(capsys, tmp_path, extra, message):
    path = tmp_path / "p.json"
    path.write_text('{"ion": "Yb3+", "basis": "multiplet", "parameters": {"B20": 1}, %s}' % extra)
    code, out, err = run(capsys, "fit", path)
    assert code == 1 and message in err and len(err.splitlines()) == 1


def test_symmetry_of_a_name_with_a_minus(capsys):
    out = run(capsys, "symmetry", "--J", "7/2", "--", "-42m")[1]
    assert out.startswith("D2d (-42m)") and "J = 7/2: 4 levels" in out
    with pytest.raises(SystemExit):
        main(["symmetry", "-h"])
    assert "symmetry --J 7/2 -- -42m" in " ".join(capsys.readouterr().out.split())


def test_width_of_an_optical_line(capsys, problem):
    """--fwhm is the full width at half maximum of the line that is drawn."""
    def spectrum(low, high):
        data = json.loads(run(capsys, "spectrum", problem, "--kind", "absorption", "--range", low,
                              high, "--points", 4001, "--fwhm", 5, "--temperature", 4, "--json")[1])
        return np.array(data["x"]), np.array(data["y"])
    x, y = spectrum(10000, 11000)
    centre = x[y.argmax()]
    x, y = spectrum(centre - 10, centre + 10)
    above = x[y >= y.max() / 2]
    assert above[-1] - above[0] == pytest.approx(5, abs=0.05)


@pytest.mark.parametrize("module", ["starkfield", "starkfield.cli"])
def test_as_a_program(module):
    good = subprocess.run([sys.executable, "-m", module, "--version"],
                          capture_output=True, text=True)
    assert good.returncode == 0 and good.stdout.startswith("starkfield ")
    done = subprocess.run([sys.executable, "-m", module, "symmetry", "xx"],
                          capture_output=True, text=True)
    assert done.returncode == 1 and done.stderr.startswith("starkfield: error:")
    assert "Traceback" not in done.stderr


def test_a_long_fit_says_that_it_runs(capsys, problem, monkeypatch):
    """Nothing is printed before the result of a fit; one that takes long says so, on stderr."""
    run_fit = files.run_fit

    def slow(data, options, callback, fit=None):
        done = run_fit(data, options, fit=fit)
        callback("multistart", 3, 20, 12.5)
        time.sleep(0.5)
        return done

    argv = ["fit", problem, "--method", "lm"]
    quick = run(capsys, *argv)[1]                           # no word from a quick fit
    monkeypatch.setattr(files, "run_fit", slow)
    monkeypatch.setattr(cli, "_QUIET", 0.2)
    assert main(argv) == 0
    out, err = capsys.readouterr()
    assert out == quick
    assert re.search(r"starkfield: still fitting after \d+ s: .*\.\n", err)
    assert "--max-seconds" not in err                       # "lm" takes no limit
    assert main(["fit", problem, "--starts", "2"]) == 0
    assert "--max-seconds S limits the search" in capsys.readouterr().err
