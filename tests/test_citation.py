"""The citation and the marks of origin: one source of the text, and every writer that carries it.

A mark is extra text only. Readers must get the same problem, result and numbers as without it.
"""
import json
import re
from pathlib import Path

import numpy as np
import pytest

import starkfield
from starkfield import library
from starkfield.cli import main
from starkfield.environment import Environment
from starkfield.export import write_easyspin
from starkfield.io import load_result, parse_problem, save_problem, save_result, template
from starkfield.predict import predict
from starkfield.recipe import Recipe
from starkfield.report import write_report

ROOT = Path(__file__).parents[1]
URL = "https://github.com/mccoylim/starkfield"
DOI = "10.5281/zenodo.25807400"
MARK = (f"Made with starkfield {starkfield.__version__} (M. Lim, https://doi.org/{DOI}). "
        "Please cite it in published work.")


def run(capsys, *args):
    assert main([str(a) for a in args]) == 0
    return capsys.readouterr().out


@pytest.fixture
def problem_file(tmp_path):
    path = tmp_path / "yb.txt"
    path.write_text(template(), encoding="utf-8")
    return path


# ---------------------------------------------------------------- the one source

def test_line_and_bibtex_agree_with_the_release_files():
    entry = starkfield.citation(bibtex=True)
    field = dict(re.findall(r"^  (\w+) *= \{(.*)\},$", entry, re.M))
    cff = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    readme = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())

    def value(key):
        return re.search(rf'^ *-? *{key}: "?([^"\n]*)"?$', cff, re.M).group(1)

    assert entry.startswith("@software{") and entry.endswith("\n}")
    assert field["title"] == value("title")
    assert field["author"] == f"{value('family-names')}, {value('given-names')}"
    assert field["version"] == value("version") == starkfield.__version__
    assert field["url"] == value("repository-code") == URL
    assert field["doi"] == value("doi") == DOI
    assert (f"M. Lim, *starkfield* {field['version']} ({field['year']}), https://doi.org/{DOI}"
            in readme)
    changes = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    heading = re.search(rf"^## {re.escape(starkfield.__version__)}\b(.*)$", changes, re.M).group(1)
    if date := re.search(r"(\d{4})-\d\d-\d\d", heading):       # not while "in preparation"
        assert field["year"] == date.group(1)
    assert starkfield.citation() == MARK
    listing = (ROOT / "docs" / "listings" / "export_programs.txt").read_text(encoding="utf-8")
    assert MARK in listing                      # the manual shows a written file; write it anew
    assert MARK.isascii()                       # the EasySpin script is written as ASCII


def test_cli_cite(capsys):
    out = run(capsys, "cite")
    assert MARK in out and starkfield.citation(bibtex=True) in out
    assert "sources of the data and of the parameter" in out
    said = json.loads(run(capsys, "cite", "--json"))
    assert (said["made_with"], said["bibtex"]) == (MARK, starkfield.citation(bibtex=True))


def test_source_files_name_owner_and_licence():
    owner = "# SPDX-FileCopyrightText: 2026 McCoy Lim"
    head = [owner, "# SPDX-License-Identifier: GPL-3.0-only"]
    ported = {"readers/magnetic.py": [                  # code ported from EasySpin (MIT)
        owner, "# SPDX-FileCopyrightText: 2006-2024 Stefan Stoll and other contributors",
        "# SPDX-License-Identifier: GPL-3.0-only AND MIT"]}
    package = ROOT / "src" / "starkfield"
    files = sorted(package.rglob("*.py"))
    assert len(files) > 80 and all((package / name).is_file() for name in ported)
    for path in files:
        lines = path.read_text(encoding="utf-8").splitlines()
        wanted = ported.get(path.relative_to(package).as_posix(), head)
        assert lines[:len(wanted)] == wanted, path
        assert [x for x in lines if x.startswith("# SPDX-")] == wanted, path
    for name, origin in (("radial.py", "PyCrystalField"), ("readers/magnetic.py", "EasySpin")):
        assert origin in (package / name).read_text(encoding="utf-8")


# ---------------------------------------------------------------- files that carry the mark

def test_result_and_matrices(tmp_path):
    save_result({"chi2": 1.5}, tmp_path / "r.json")
    assert json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))["made_with"] == MARK
    assert load_result(tmp_path / "r.json") == {"chi2": 1.5}
    model = parse_problem(template()).hamiltonian
    model.export(tmp_path / "m.json")
    model.export(tmp_path / "m.npz")
    assert json.loads((tmp_path / "m.json").read_text(encoding="utf-8"))["made_with"] == MARK
    with np.load(tmp_path / "m.npz", allow_pickle=False) as data:
        assert json.loads(str(data["info"]))["made_with"] == MARK


def test_text_files(tmp_path):
    text = template()
    assert text.splitlines()[0] == f"# {MARK}"
    assert parse_problem(text).to_dict() == parse_problem(text.split("\n", 1)[1]).to_dict()
    ion = library.load("yb171-y2sio5-1-z1-tiranov2018").spin_hamiltonian()
    write_easyspin(ion, tmp_path / "yb.m")
    assert f"% {MARK}" in (tmp_path / "yb.m").read_text(encoding="ascii").splitlines()
    env = Environment([[2.0, 0, 0], [0, 2.0, 0], [0, 0, 2.0]], [-2, -2, -2], "Er3+", ["O"] * 3)
    assert env.to_cif().splitlines()[0] == f"# {MARK}"
    xyz = env.to_xyz().splitlines()
    assert xyz[1].endswith(MARK) and len(xyz) == 2 + 4       # still one comment line


def test_notes_of_a_prediction_and_no_line_in_csv(tmp_path, problem_file):
    written = predict(problem_file, ["levels"]).to_csv(tmp_path / "out")
    notes = (tmp_path / "out" / "notes.txt").read_text(encoding="utf-8")
    assert notes.splitlines()[-1] == MARK
    assert all("starkfield" not in p.read_text(encoding="utf-8") for p in written
               if p.suffix == ".csv")


def test_command_line(tmp_path, capsys, problem_file):
    for command in (["levels", problem_file],
                    ["spectrum", problem_file, "--range", 0, 90, "--fwhm", 2, "--temperature", 5],
                    ["convert", "B20=400"], ["predict", problem_file]):
        assert json.loads(run(capsys, *command, "--json"))["made_with"] == MARK, command[0]
    for command in (["spectrum", problem_file, "--range", 0, 90, "--fwhm", 2, "--temperature", 5],
                    ["convert", "B20=400"]):
        screen = run(capsys, *command)
        run(capsys, *command, "--out", tmp_path / f"{command[0]}.txt")
        lines = (tmp_path / f"{command[0]}.txt").read_text(encoding="utf-8").splitlines()
        assert lines[0] == f"# {MARK}" and lines[1:] == screen.splitlines()
    assert "starkfield" not in run(capsys, "levels", problem_file)          # printed table


def test_report(tmp_path, problem_file):
    problem = parse_problem(problem_file.read_text(encoding="utf-8"))
    result = problem.data_fit().fit(n_starts=1)
    write_report(result, problem, tmp_path / "out",
                 prediction=predict(result, ["chiT"], T=[2, 10, 50]))
    page = (tmp_path / "out" / "report.html").read_text(encoding="utf-8")
    assert MARK in page and "@software{" in page
    figures = re.findall(r"<svg.*?</svg>", page, re.S)          # the page carries the mark, once
    assert "<desc>" not in page and not any("starkfield" in f for f in figures)
    assert (tmp_path / "out" / "repeat.py").read_text(encoding="utf-8").startswith(f"# {MARK}\n")
    for path in (tmp_path / "out").glob("*.csv"):
        assert "starkfield," not in path.read_text(encoding="utf-8").splitlines()[0]
        assert "Made with" not in path.read_text(encoding="utf-8")


def test_window_script():
    from starkfield.gui.state import script_text
    text = script_text("p.json", {"seed": 0})
    assert text.startswith(f"# {MARK}\n")
    compile(text, "repeat_fit.py", "exec")


# ---------------------------------------------------------------- files that must stay as they are

def test_no_new_key_where_an_older_reader_refuses_one(tmp_path):
    """Project files and recipes: every version so far refuses a key that it does not know."""
    save_problem(parse_problem(template()), tmp_path / "p.json")
    assert "made_with" not in (tmp_path / "p.json").read_text(encoding="utf-8")
    assert "made_with" not in template("json")
    Recipe.load("qd_mt").save(tmp_path / "r.json")
    assert "made_with" not in (tmp_path / "r.json").read_text(encoding="utf-8")
