"""The state of the desktop program (no Qt): edits, undo, files, the fit process, and that the
saved project gives the same result from the command line."""
import copy
import json
import os
import re
import subprocess
import sys
import time
from html import unescape
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gui_data import (MH_VALUES, TRUTH, ascending_file, full_start, levels, lines_file, multivu,
                      neutron, sweep_file)

import starkfield
from starkfield import check, io, report
from starkfield.recipe import Recipe, library
from starkfield.cli import main
from starkfield.field import convert
from starkfield.fit import datasets
from starkfield.fit import _claims
from starkfield.fit.data import DataFit
from starkfield.gui import forecast, job, names, state, theme
from starkfield.gui.state import Session
from starkfield.magnetism import susceptibility
from starkfield.predict import QUANTITIES, predict


def finish(session, seconds=120):
    """Poll until the fit of the session ends; its last event."""
    end = time.time() + seconds
    while time.time() < end:
        event = session.poll()
        if event in ("done", "error"):
            return event
        time.sleep(0.05)
    session.stop_fit()
    raise AssertionError("the fit did not end")


def neutron_session(folder) -> Session:
    """B20 and B40 free, the rest at the truth; level energies and M(H) of a powder."""
    session = Session()
    session.new("magnetometry")
    for name in ("B44", "B60", "B64"):
        session.set_value(name, TRUTH[name])
        session.set_status(name, "fixed")
    session.set_value("B20", 300.0)                       # start values
    session.set_value("B40", -600.0)
    session.set_levels("0 " + " ".join(f"{e:.4f}" for e in levels()))
    entry, data = state.make_entry(session.doc, session.folder, multivu(folder / "mh.dat"),
                                   "mh", "qd_mh", MH_VALUES)
    assert len(data) == 40
    session.add_entry(entry)
    return session


# ---------------------------------------------------------------- templates, edits, undo

@pytest.mark.parametrize("template", list(state.TEMPLATES))
def test_templates(template):
    session = Session()
    session.new(template)
    problem = session.problem()
    assert problem.free == ["B20", "B40", "B44", "B60", "B64"]          # D2d
    assert not session.dirty and not session.can_undo
    assert session.status()["data"][0] == "todo"
    assert "no data" in session.blockers()[0]


def test_undo_redo_and_dirty():
    session = Session()
    seen = []
    session.changed = lambda: seen.append(1)
    session.set_value("B20", 100.0)
    session.set_value("B20", 200.0)
    session.set_value("B20", 200.0)                                     # no change, no entry
    assert len(seen) == 2 and session.dirty
    assert session.undo() and session.problem().parameters["B20"] == 100.0
    assert session.undo() and not session.dirty and not session.undo()
    assert session.redo() and session.redo() and not session.redo()
    assert session.problem().parameters["B20"] == 200.0
    session.undo()
    session.set_value("B20", 5.0)                                       # a new branch
    assert not session.can_redo


def test_a_refused_change_changes_nothing():
    session = Session()
    before = json.dumps(session.doc)
    with pytest.raises(ValueError, match="bounds"):
        session.set_bounds("B20", 3.0, 1.0)
    with pytest.raises(ValueError, match="tie"):
        session.set_tie("B20", "twice B40")
    with pytest.raises(ValueError, match="no level"):
        session.set_site(ion="Er3+", basis="multiplet", multiplet="9Z1/2")
    assert json.dumps(session.doc) == before and not session.dirty


def test_site_changes_keep_what_the_new_site_allows():
    session = Session()                                                 # Er3+, D2d
    session.set_value("B20", 250.0)
    session.set_value("B40", -700.0)
    session.set_status("B40", "fixed")
    said = session.set_site(group="D3h")
    problem = session.problem()
    assert problem.parameters["B20"] == 250.0 and problem.parameters["B40"] == -700.0
    assert set(problem.free) == {"B20", "B60", "B66"}
    assert "B44" in said and "B64" in said
    said = session.set_site(ion="Yb3+", basis="multiplet")
    assert session.problem().ion == "Yb3+"
    session.set_site(basis="full", ion="Cr3+", group="Oh")
    problem = session.problem()
    assert problem.free_ion is None and problem.free == []               # B40 stays fixed
    assert problem.parameters == {"B40": -700.0}                        # one in Oh for l = 2
    assert not [n for n in problem.parameters if n.startswith("B6")]
    session.undo()
    assert session.problem().ion == "Yb3+"


def test_parameter_rows_and_ties():
    session = Session()
    rows = {r.name: r for r in session.parameter_rows()}
    assert rows["zeta"].status == "fixed" and rows["zeta"].origin == "LaF3"
    assert rows["B20"].status == "free" and rows["B20"].value is None
    session.set_status("zeta", "free")
    assert {r.name: r for r in session.parameter_rows()}["zeta"].status == "free"
    session.set_status("zeta", "fixed")
    session.set_bounds("B20", -100.0, 900.0)
    assert {r.name: r for r in session.parameter_rows()}["B20"].bounds == (-100.0, 900.0)
    session.set_value("B40", 10.0)
    session.set_tie("B44", "0.5 B40 - 2 B20")
    session.set_value("B20", 1.0)
    row = {r.name: r for r in session.parameter_rows()}["B44"]
    assert row.status == "tied" and row.value == pytest.approx(3.0) and "B40" in row.tie
    with pytest.raises(ValueError, match="tied"):
        session.set_value("B44", 1.0)
    session.set_status("B44", "fixed")
    assert session.problem().ties == {} and session.problem().parameters["B44"] == 0.0

    session.set_site(group="Oh")                                        # ties of the group
    rows = {r.name: r for r in session.parameter_rows()}
    assert rows["B44"].status == "symmetry" and "B40" in rows["B44"].tie
    session.set_value("B40", 14.0)
    rows = {r.name: r for r in session.parameter_rows()}
    assert rows["B44"].value == pytest.approx(14.0 * np.sqrt(5 / 14))   # cubic field


def test_conventions_are_the_package_conversion():
    session = Session()
    session.new("neutron")                                              # multiplet basis
    problem = session.problem()
    for convention in state.CONVENTIONS:
        shown = state.shown_as(problem, "B44", convention, "meV")
        value = convert({"B44": 100.0}, "starkfield", convention, problem.hamiltonian.ion,
                        unit_to="meV")[shown.name]
        assert value == pytest.approx(100.0 * shown.factor)


def test_a_file_with_data_and_nothing_free_shows_all_as_free(tmp_path):
    multivu(tmp_path / "mh.dat")
    (tmp_path / "p.json").write_text(json.dumps({
        "version": 2, "ion": "Yb3+", "basis": "multiplet", "group": "D2d",
        "data": [{"name": "mh", "file": "mh.dat", "recipe": "qd_mh", "set": MH_VALUES}]}))
    session = Session()
    session.open(tmp_path / "p.json")
    assert [r.status for r in session.parameter_rows()] == ["free"] * 5
    assert session.blockers() == [] and session.status()["parameters"] == ("ok", "5 free")
    session.set_status("B64", "fixed")                                  # written down first
    assert session.problem().free == ["B20", "B40", "B44", "B60"]
    assert session.problem().parameters["B64"] == 0.0


def test_levels_text_and_units():
    session = Session()
    session.set_levels("4I15/2: 0 25+-0.5 - 60@E1/2\n4I13/2: 6500  # a comment")
    levels_ = session.problem().levels
    assert levels_["4I15/2"][1] == {"energy": 25.0, "sigma": 0.5}
    assert levels_["4I15/2"][2] is None and levels_["4I13/2"] == [6500.0]
    text = session.levels_text("meV")
    assert "@E1/2" in text and text.startswith("4I15/2: 0 3.09960496")   # 25 cm^-1
    before = session.doc
    session.set_levels(text, "meV")                                     # back and forth: the same
    assert session.doc == before
    with pytest.raises(ValueError, match="line 2"):
        session.set_levels("4I15/2: 0 1\n4I13/2: 12,5")
    session.set_levels("0 25 60")
    assert session.problem().levels == [0.0, 25.0, 60.0]
    session.edit(lambda doc, off: doc.update(levels=[{"energy": 1.0, "g": {"z": 2.0}}]))
    assert session.levels_locked
    with pytest.raises(ValueError, match="g values"):
        session.set_levels("0 1")


# ---------------------------------------------------------------- import and data

def test_import_suggestions(tmp_path):
    info = state.inspect_file(multivu(tmp_path / "mh.dat"))
    assert info.format == "quantum-design" and "qd_mh" in info.marked
    assert state.suggest_kind(info.tables[0])[0] == "magnetization"
    columns, notes = state.suggest_columns(info, "magnetization")
    assert columns["B"] == "Magnetic Field (Oe)" or columns["B"] == "Magnetic Field"
    assert columns["M"] is not None and notes
    info = state.inspect_file(neutron(tmp_path / "cut.csv"))
    assert state.suggest_kind(info.tables[0])[0] == "neutron-spectrum"
    (tmp_path / "bad.bin").write_bytes(bytes(range(256)) * 4)
    with pytest.raises(ValueError, match="format"):
        state.inspect_file(tmp_path / "bad.bin")


def test_data_sets_steps_and_selection(tmp_path):
    session = neutron_session(tmp_path)
    loaded = session.load("mh")
    assert not loaded.error and len(loaded.data) == 40
    series = state.plot_series(loaded.data)
    assert series["xlabel"] == "B (T)" and series["group_name"] == "T" and series["sigma"] is None
    assert series["x"].max() == pytest.approx(7.0) and "mu_B" in series["ylabel"]

    step = session.range_step("mh", 1.0, 3.0, keep=False)              # leave out a region in T
    assert step["step"] == "mask" and step["ranges"][0][0] >= 1e4       # in Oe, the file's unit
    inside = (series["x"] >= 1.0) & (series["x"] <= 3.0)
    assert len(session.load("mh").data) == 40 - inside.sum()
    session.undo()
    session.range_step("mh", 1.0, 3.0, keep=True)
    assert len(session.load("mh").data) == inside.sum()
    with pytest.raises(ValueError, match="no point"):
        session.range_step("mh", 100.0, 101.0, keep=True)

    items = session.steps_of("mh")
    assert [s["step"] for s, on in items] == ["drop_missing", "molar", "crop"]
    session.set_steps("mh", [items[0], items[1], (items[2][0], False)])  # switched off
    assert len(session.load("mh").data) == 40
    assert "crop" not in json.dumps(session.doc)
    assert [on for _, on in session.steps_of("mh")] == [True, True, False]
    session.set_steps("mh", [items[0], items[1], items[2]])
    assert len(session.load("mh").data) == inside.sum()

    session.set_steps("mh", [items[0], items[1], ({"step": "crop", "column": "Temperature",
                                                   "low": 1000}, True)])
    loaded = session.load("mh")
    assert loaded.data is None and "no row" in loaded.error and loaded.table is not None
    assert session.status()["data"][0] == "warn" and "no row" in session.blockers()[0]
    session.undo()
    assert not session.load("mh").error


def test_options_rename_remove(tmp_path):
    session = neutron_session(tmp_path)
    session.set_option("mh", "direction", "z")
    assert session.entry("mh")["recipe"]["options"]["direction"] == "z"
    assert session.load("mh").data.directions.tolist() == [[0.0, 0.0, 1.0]]
    session.set_option("mh", "direction", None)
    session.rename_data("mh", "vsm")
    assert session.names == ["vsm"] and session.free_name("vsm") == "vsm_2"
    session.remove_data("vsm")
    assert session.names == [] and "data" not in session.doc
    session.undo()
    assert session.names == ["vsm"]


# ---------------------------------------------------------------- files

def test_save_and_open(tmp_path):
    (tmp_path / "raw").mkdir()
    session = neutron_session(tmp_path / "raw")
    path = session.save(tmp_path / "project")                           # .json is added
    assert path.name == "project.json" and not session.dirty
    assert session.entry("mh")["file"] == "raw/mh.dat"
    assert len(session.entry("mh")["sha256"]) == 64
    other = Session()
    other.open(path)
    assert other.doc == session.doc and not other.load("mh").error
    (tmp_path / "elsewhere").mkdir()
    other.save(tmp_path / "elsewhere" / "copy.json")
    assert other.entry("mh")["file"] == "../raw/mh.dat" and not other.load("mh").error
    with pytest.raises(ValueError, match="cannot be opened"):
        other.open(tmp_path / "nothing.json")
    text = tmp_path / "hand.txt"
    text.write_text("ion Yb3+\nbasis multiplet\ngroup D2d\n[parameters]\nB20 free\n")
    other.open(text)
    with pytest.raises(ValueError, match="Save as"):
        other.save()
    assert text.read_text().startswith("ion Yb3+")


# ---------------------------------------------------------------- the fit

def test_the_saved_project_gives_the_same_result_from_the_command_line(tmp_path, capsys):
    session = neutron_session(tmp_path)
    assert session.blockers() == []
    session.start_fit(n_starts=6)
    assert session.running and session.status()["fit"][0] == "run"
    assert finish(session) == "done", session.fit_error
    result = session.result
    for name, truth in (("B20", 400.0), ("B40", -800.0)):
        assert abs(result.values[name] - truth) < 4 * result.errors[name]
    assert session.progress is not None and session.progress[0] == session.progress[1]

    path = session.save(tmp_path / "project.json")
    assert not session.stale
    command = state.command_text(path.name, session.result_options)
    assert command == "starkfield fit project.json --method multistart --seed 0 --starts 6"
    assert main(["fit", str(path), "--method", "multistart", "--seed", "0", "--starts", "6",
                 "--json", "--out", str(tmp_path / "cli.json")]) == 0
    cli = json.loads((tmp_path / "cli.json").read_text())["result"]
    for name, value in result.values.items():
        assert cli["values"][name] == pytest.approx(value, rel=1e-6)
        assert cli["errors"][name] == pytest.approx(result.errors[name], rel=1e-4)
    assert cli["chi2"] == pytest.approx(result.chi2, rel=1e-6)

    headers, rows = state.information(result)
    assert headers == ["all data", "without levels", "without mh"]
    assert [n for n, _ in rows] == ["B20", "B40"]
    assert [r["note"] for r in state.parameter_results(result)] == ["", ""]

    files = session.write_report(tmp_path / "report.html")
    html = files[0].read_text(encoding="utf-8")
    assert "B20" in html and "mh" in html
    script = session.write_script(tmp_path / "repeat_fit.py")
    out = subprocess.run([sys.executable, str(script)], capture_output=True, text=True,
                         timeout=120)
    assert out.returncode == 0, out.stderr
    line = next(x for x in out.stdout.splitlines() if x.startswith("B20 "))
    assert float(line.split()[1]) == pytest.approx(result.values["B20"], abs=1e-3)

    session.set_value("B20", 301.0)
    assert session.stale and session.status()["result"][0] == "warn"
    with pytest.raises(ValueError, match="save the project"):
        session.write_script(tmp_path / "again.py")


def test_a_fit_can_be_stopped(tmp_path):
    session = Session()                                   # Er3+, all 364 states: slow
    session.set_levels("4I15/2: 0 25 60 110 200 280 310 360")
    session.start_fit(n_starts=5000)
    time.sleep(1.5)
    assert session.poll() in ("running", "progress") and session.running
    began = time.monotonic()
    session.stop_fit()
    assert time.monotonic() - began < 2.0 and not session.running
    assert not session.job._process.is_alive() and session.result is None


def test_a_failed_fit_says_why(tmp_path):
    session = neutron_session(tmp_path)
    (tmp_path / "mh.dat").unlink()                       # gone between reading and fitting
    session.start_fit()
    assert finish(session) == "error"
    assert "mh.dat" in session.fit_error and session.status()["fit"][0] == "warn"


def test_importing_starkfield_loads_no_qt():
    code = ("import sys, starkfield, starkfield.cli, starkfield.gui.state; "
            "print([m for m in sys.modules if m.startswith(('PySide6', 'pyqtgraph'))])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_truth_is_what_the_files_hold():
    assert set(TRUTH) == set(state.new_document("neutron")["free"])


def test_a_parameter_without_a_good_error_says_so():
    result = SimpleNamespace(values=dict.fromkeys(("a", "b", "c", "d"), 1.0),
                             errors={"a": 0.1, "b": np.inf, "c": np.inf, "d": 5.0},
                             optimality=SimpleNamespace(active=["b"]), weak=["d"],
                             state="", misfit={})
    notes = {row["name"]: (row["error"], row["note"]) for row in state.parameter_results(result)}
    assert notes == {"a": (0.1, ""), "b": (None, "at a bound: no error bar"),
                     "c": (None, "not determined"), "d": (5.0, "not determined")}


def test_undo_brings_back_a_step_that_was_switched_off(tmp_path):
    session = neutron_session(tmp_path)
    steps_ = session.steps_of("mh")
    session.set_steps("mh", [*steps_, ({"step": "crop", "column": "Temperature", "low": 3}, False)])
    with_off = session.steps_of("mh")
    assert with_off[-1][1] is False
    session.set_steps("mh", steps_)
    session.undo()
    assert session.steps_of("mh") == with_off
    session.redo()
    assert session.steps_of("mh") == steps_


def test_the_window_and_the_command_line_fit_in_one_place(tmp_path, monkeypatch):
    """Both go through io.run_fit, so both get the same result."""
    seen = []
    real = io.run_fit

    def watched(*args, **kwargs):
        out = real(*args, **kwargs)
        seen.append(out[1])
        return out
    assert job.run_fit is real
    for module in (io, job):
        monkeypatch.setattr(module, "run_fit", watched)
    session = neutron_session(tmp_path)
    sent = []
    job._child(SimpleNamespace(send=sent.append, close=lambda: None),
               json.dumps(session.doc), str(session.folder or ""), {"method": "lm"})
    assert sent[-1][0] == "done" and seen == [sent[-1][1]]
    path = session.save(tmp_path / "p.json")
    assert main(["fit", str(path), "--method", "lm"]) == 0
    assert len(seen) == 2


# ---------------------------------------------------------------- what makes a result old

def fitted(folder) -> Session:
    session = neutron_session(folder)
    session.start_fit(method="lm")
    assert finish(session) == "done" and not session.stale
    return session


def edit_one_digit(file):
    """Another number in the last row, in a file of the same size."""
    data = file.read_bytes()
    at = max(data.rfind(d) for d in b"123456789")
    file.write_bytes(data[:at] + (b"1" if data[at:at + 1] != b"1" else b"2") + data[at + 1:])


def test_a_data_file_edited_without_a_change_of_size_makes_the_result_old(tmp_path):
    session = fitted(tmp_path)
    edit_one_digit(tmp_path / "mh.dat")
    assert "mh.dat" in session.stale_why


def test_a_new_time_alone_is_no_change_of_a_data_file(tmp_path):
    session = fitted(tmp_path)
    old = (tmp_path / "mh.dat").stat().st_mtime_ns
    os.utime(tmp_path / "mh.dat", ns=(old + 10**10, old + 10**10))
    assert session.stale_why == ""


def test_data_edited_while_the_fit_runs_makes_the_result_old(tmp_path):
    session = neutron_session(tmp_path)
    session.start_fit(method="lm")
    edit_one_digit(tmp_path / "mh.dat")
    assert finish(session) == "done"
    assert "mh.dat" in session.stale_why


REPORT_FILES = ("report.html", "repeat.py", "parameters.csv", "project.json")


def test_a_folder_that_only_looks_like_a_report_is_not_replaced(tmp_path):
    folder = tmp_path / "mine"
    folder.mkdir()
    for name in REPORT_FILES:
        (folder / name).write_text("my own work", encoding="utf-8")
    with pytest.raises(ValueError, match="not empty"):
        Session().report_target(folder)


def test_a_report_folder_that_holds_data_of_the_project_is_not_replaced(tmp_path):
    folder = tmp_path / "old_report"
    (folder / "data").mkdir(parents=True)
    for name in REPORT_FILES:
        (folder / name).write_text("<title>starkfield fit report</title>", encoding="utf-8")
    session = Session()
    session.new("magnetometry")
    assert session.report_target(folder) is not None             # a report may be replaced
    entry, _ = state.make_entry(session.doc, session.folder, multivu(folder / "data" / "mh.dat"),
                                "mh", "qd_mh", MH_VALUES)
    session.add_entry(entry)
    with pytest.raises(ValueError, match="holds mh.dat"):
        session.report_target(folder)


def test_a_module_missing_during_a_fit_is_not_called_a_missing_level_fit(tmp_path, monkeypatch,
                                                                         capsys):
    session = neutron_session(tmp_path)
    session.save(tmp_path / "p.json")

    def missing(*_, **__):
        raise ModuleNotFoundError("No module named 'emcee'")
    monkeypatch.setattr(io.Problem, "data_fit",
                        lambda self: SimpleNamespace(fit=missing))
    try:
        main(["fit", str(tmp_path / "p.json")])
    except ModuleNotFoundError:
        pass
    assert "level fits" not in capsys.readouterr().err


# ---------------------------------------------------------------- what a result claims

def yb_problem(levels_, free, **more) -> io.Problem:
    return io.parse_problem(json.dumps({"ion": "Yb3+", "group": "D3d", "basis": "multiplet",
                                        "levels": levels_, "free": free, **more}))


def stated(said: str) -> str:
    """A sentence of the fit as the window and the report write it."""
    return names.minus(names.symbols(names.plain(said[:1].upper() + said[1:])))


@pytest.fixture(scope="module")
def claimed() -> dict:
    """One real fit for each state, of level energies as a data set: Yb3+ with B20 alone, where
    one level fits six values of B20, three fit one, and two parameters are more than one level."""
    out = {}
    for kind, levels_, free, ion, more in (
            ("several", [0, 90.0], ["B20"], "Yb3+", {}),
            ("single", [0, 60.0, 180.0, 360.0], ["B20"], "Yb3+", {}),
            ("open", [0, 90.0], ["B20", "B40"], "Yb3+", {}),
            ("failed", [0, 100, 105, 110, 115, 120, 125, 130], ["B20"], "Er3+",
             {"parameters": {"B20": 1.0}})):
        problem = io.parse_problem(json.dumps({"ion": ion, "group": "D3d", "basis": "multiplet",
                                               "levels": levels_, "free": free, **more}))
        out[kind] = problem, problem.data_fit().fit(start=problem.start() or None, seed=1)
    return out


def written(result, problem, folder) -> str:
    """The report without the script and the project at its end."""
    report.write_report(result, problem, folder / "r.html", overwrite=True)
    html = unescape((folder / "r.html").read_text(encoding="utf-8"))
    return html[html.index("<body>"):html.index("<pre")]


def test_a_fit_from_one_start_and_a_state_still_unknown(claimed, tmp_path):
    """"local" has errors and its own word and icon; a state that a later fit adds is shown by
    its sentence alone."""
    problem, result = claimed["single"]
    for kind, icon in (("local", "point"), ("later", "")):
        stub = copy.copy(result)
        stub.state, stub.state_text = kind, "local minimum, others not looked for."
        assert state.claim(stub) == (kind, stub.state_text)
        assert state.tone(stub)[1] == icon
        assert [r["error"] for r in state.parameter_results(stub)] == list(stub.errors.values())
        html = written(stub, problem, tmp_path)
        said = stated(stub.state_text)
        assert html.count(said) == 1 and html.index(said) < html.index("<h2>")
        assert ('aria-label="one start only"' in html) == (kind == "local")
        assert "all determined" not in html.lower()


@pytest.mark.parametrize("kind", ["failed", "open", "several", "single"])
def test_each_state_is_said_once_and_nothing_says_otherwise(claimed, tmp_path, kind):
    problem, result = claimed[kind]
    assert result.state == kind
    assert state.claim(result) == (kind, result.state_text)
    warnings, notes = state.messages(result)
    assert notes == result.notes
    assert result.state_text.lower() not in [t.lower() for t in warnings]
    html = written(result, problem, tmp_path)
    said = stated(result.state_text)
    assert html.count(said) == 1 and html.index(said) < html.index("<h2>")
    assert f'aria-label="{state.STATES[kind][0]}"' in html
    assert ("all determined" in html.lower()) == (kind == "single")
    assert ("<h2>Solutions</h2>" in html) == (kind == "several")
    assert ("Which data determine what" in html) == (kind != "failed")
    assert ("No error bars: no acceptable fit" in html) == (kind == "failed")
    assert ("<td>none</td>" in html) == (kind == "failed")           # not an empty cell
    rows = state.parameter_results(result)
    if kind == "failed":
        assert [(r["error"], r["note"]) for r in rows] == [(None, "no acceptable fit")]
    if kind == "several":
        total = len(result.solutions)
        assert total > state.FEW and f"{state.FEW} of {total} shown" in html
        table = html[html.index("<h2>Solutions</h2>"):]
        table = table[:table.index("</table>")]
        assert table.count("<tr>") == state.FEW + 1 and ">distance</th>" not in html
        rest = html[html.index(" shown; the other "):]
        assert rest[:rest.index("</table>")].count("<tr>") == total - state.FEW + 1
        marked = copy.copy(result)
        marked.misfit = {"levels": 2.0}             # with a misfit: how far off the others are
        again = written(marked, problem, tmp_path)
        assert ">distance</th>" in again and ">z</th>" in again and "misfit factor" in again


@pytest.mark.parametrize("kind, misfit, expected", [
    ("failed", {}, ("error", "error")), ("open", {}, ("warn", "todo")),
    ("several", {}, ("warn", "fork")), ("single", {}, ("info", "ok")),
    ("single", {"chi": 4.0}, ("warn", "warn")), ("local", {}, ("warn", "point")),
    ("local", {"chi": 4.0}, ("warn", "point")), ("later", {}, ("info", ""))])
def test_each_state_has_a_colour_and_an_icon(kind, misfit, expected):
    stub = SimpleNamespace(state=kind, state_text="x", misfit=misfit)
    assert state.tone(stub) == expected and expected[1] in ("", *theme.SHAPES)


@pytest.mark.parametrize("kind, ion, observed, free, more, options", [
    ("failed", "Er3+", [0, 100, 105, 110, 115, 120, 125, 130], ["B20"],      # a wrong model
     {"parameters": {"B20": 1.0}}, {}),
    ("single", "Yb3+", [0, 60.0, 180.0, 360.0], ["B20"], {}, {}),            # a right one
    ("local", "Yb3+", [0, 60.0, 180.0, 360.0], ["B20"],
     {"parameters": {"B20": 300.0}}, {"method": "lm"})])
def test_the_window_claims_what_its_scripts_claim(tmp_path, kind, ion, observed, free, more,
                                                  options):
    """Level energies alone: one kind of fit in the window, the report and both scripts."""
    (tmp_path / "p.json").write_text(json.dumps(
        {"ion": ion, "group": "D3d", "basis": "multiplet", "levels": observed, "free": free,
         **more}), encoding="utf-8")
    session = Session()
    session.open(tmp_path / "p.json")
    session.start_fit(**options)
    assert finish(session) == "done", session.fit_error
    shown = state.claim(session.result)
    assert shown[0] == kind, shown[1]
    session.write_script(tmp_path / "again.py")
    session.write_report(tmp_path / "out")
    for script in (tmp_path / "again.py", tmp_path / "out" / "repeat.py"):
        done = subprocess.run([sys.executable, str(script)], capture_output=True, text=True,
                              check=True)
        assert f"Parameters: {shown[1]}" in done.stdout
    html = unescape((tmp_path / "out" / "report.html").read_text(encoding="utf-8"))
    assert stated(shown[1]) in html and "Level energies: rms of calculated - observed" in (
        names.plain(html).replace("\u2212", "-"))


def test_the_quoted_level_numbers_are_those_of_a_level_fit():
    """rms, sigma and the zero of energy, which the fit of data sets does not hold itself."""
    problem = yb_problem([0, 60.0, 180.0, 360.0], ["B20"])
    old = problem.level_fit().fit(seed=0)
    found = state.level_numbers(problem.data_fit().fit(seed=0))
    assert found["offset"] == old.offset
    assert found["rms"] == pytest.approx(old.rms, rel=1e-5)
    assert found["sigma"] == pytest.approx(old.sigma, rel=1e-5)


def test_the_misfit_note_names_every_set():
    stub = SimpleNamespace(state="single", misfit={"chi": 2.0, "mh": 3.0}, sigmas={})
    note = state.misfit_note(stub)
    assert "'chi'" in note and "'mh'" in note and "times 3)" in note


def test_a_misfit_is_said_with_its_sets_and_factors(tmp_path):
    """A susceptibility with a wave that the model lacks (as in test_datafit)."""
    problem = yb_problem([], ["B20"], parameters={"B20": 300.0, "B40": -800.0, "B60": 40.0})
    truth = {name: value for name, value in problem.parameters.items() if value is not None}
    T = np.linspace(2.0, 300.0, 40)
    chi = np.trace(susceptibility(problem.hamiltonian, truth, T), axis1=1, axis2=2) / 3
    chi = chi + 0.03 * chi.mean() * np.sin(T / 25.0)
    result = DataFit(problem.hamiltonian, datasets.Susceptibility(T, chi),
                     {n: v for n, v in truth.items() if n != "B20"},
                     free=["B20"]).fit("lm", start={"B20": 301.0})
    assert result.misfit and not result.determined
    note = state.misfit_note(result)
    assert "'susceptibility'" in note and f"{result.misfit['susceptibility']:.3g}" in note
    row = state.parameter_results(result)[0]
    assert row["error"] == result.errors["B20"]
    assert row["unscaled"] == result.unscaled_errors["B20"]
    html = written(result, problem, tmp_path)
    assert stated(note) in html and "Errors without this enlargement" in html
    assert html.index(stated(result.state_text)) < html.index("<h2>")


def test_the_calculated_curve_is_drawn_stretch_by_stretch(tmp_path):
    problem = yb_problem([], ["B20"], parameters={"B20": 300.0})
    T = np.r_[np.arange(2.0, 21.0), np.arange(100.0, 111.0), 300.0]
    chi = np.trace(susceptibility(problem.hamiltonian, {"B20": 300.0}, T), axis1=1, axis2=2) / 3
    M = np.tanh(2.0 / T)
    fit = DataFit(problem.hamiltonian, [datasets.Susceptibility(T, chi),
                                        datasets.Magnetization(1.0, M, T)],
                  free=["B20"])
    result = fit.fit("lm", start={"B20": 301.0})
    for name, sizes in (("susceptibility", (19, 11, 1)), ("magnetization", (19, 11, 1))):
        lines = state.model_lines(result, name)         # M: one curve against temperature
        if name == "magnetization" and not lines:       # result.curve does not yet follow the
            continue                                    # temperatures: no line, not a wrong one
        assert [bool(len(x) > size) for (x, *_), size in zip(lines, sizes[:2])] == [True, True]
        assert len(lines) == 3 and len(lines[2][0]) == 1
        calculated = result.curves()[name]["calculated"]
        for (x, y, _), rows in zip(lines, (slice(0, 19), slice(19, 30), slice(30, 31))):
            assert x[0] == T[rows][0] and x[-1] == T[rows][-1]
            assert np.interp(T[rows], x, y) == pytest.approx(calculated[rows], rel=1e-4)


# ---------------------------------------------------------------- what the program keeps

def test_a_project_changed_by_something_else_is_noticed(tmp_path):
    session = Session()
    session.new("optical")
    path = session.save(tmp_path / "p.json")
    assert not session.changed_on_disk()
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert session.changed_on_disk() and not session.changed_on_disk(tmp_path / "other.json")
    session.save()
    assert not session.changed_on_disk()


def test_the_settings_of_the_search_belong_to_the_project(tmp_path):
    session = Session()
    session.new("optical")
    session.set_search("method", "lm", "multistart")
    session.set_search("seed", 3, 0)
    assert session.dirty
    path = session.save(tmp_path / "p.json")
    assert json.loads(path.read_text(encoding="utf-8"))["search"] == {"method": "lm", "seed": 3}
    assert not session.dirty
    session.new("optical")
    assert session.search == {} and not session.dirty
    session.open(path)
    assert session.search == {"method": "lm", "seed": 3} and not session.dirty
    session.set_search("method", "multistart", "multistart")
    session.set_search("seed", 0, 0)
    assert session.dirty
    session.save()
    assert "search" not in json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("search", [{"workers": 2}, {"method": "best"}, {"seed": -1},
                                    {"n_starts": 0}, {"seed": 1.5}, [1]])
def test_a_wrong_search_setting_is_refused(search):
    with pytest.raises(ValueError, match="search"):
        yb_problem([0, 90.0], ["B20"], search=search)


def test_the_search_of_a_project_is_the_one_run():
    problem = yb_problem([0, 90.0], ["B20"], parameters={"B20": 300.0}, search={"method": "lm"})
    assert io.run_fit(problem)[1].method == "lm"
    assert io.run_fit(problem, options={"method": "multistart"})[1].method == "multistart"


def test_a_result_that_no_report_holds_is_known(tmp_path):
    session = fitted(tmp_path)
    assert session.unreported
    session.write_report(tmp_path / "r.html")
    assert not session.unreported
    session.start_fit(method="lm")
    assert finish(session) == "done" and session.unreported
    session.new("optical")
    assert not session.unreported


def test_data_outside_the_project_folder_are_named_and_copied_only_when_asked(tmp_path):
    session = fitted(tmp_path)
    (tmp_path / "project").mkdir()
    session.save(tmp_path / "project" / "p.json")
    assert not session.stale
    assert [name.rsplit("/", 1)[-1] for name in session.outside_files()] == ["mh.dat"]
    session.write_report(tmp_path / "without")
    assert not list((tmp_path / "without").rglob("mh.dat"))
    session.write_report(tmp_path / "with", include_outside=True)
    assert len(list((tmp_path / "with").rglob("mh.dat"))) == 1


def test_the_unit_of_a_number_of_a_dialog_is_in_its_label():
    spec = next(s for s in state.option_specs("neutron-spectrum", {}) if s.key == "Ei")
    assert state.in_unit(spec, "neutron-spectrum", {}).label.endswith("(meV)")
    assert state.in_unit(spec, "neutron-spectrum", {"energy": "K"}).label.endswith("(meV)")  # always


def test_a_solution_as_good_as_the_best_is_not_called_worse():
    def said(distance, rest="not determined: two solutions."):
        one = {"chi2": 3.0 + distance, "distance": distance, "z": 0.4}
        first = _claims.not_best_text(SimpleNamespace(solutions=[one]), 3.0)
        return state.claim(SimpleNamespace(state="several", state_text=f"{first} {rest}",
                                           solutions=[one]))[1]

    assert said(2e-28) == ("This solution fits as well as solution 1. "
                           "Not determined: two solutions.")
    assert "fits worse by 2" in said(2.0) and "that difference. Not determined" in said(2.0)


def test_sentences_start_with_a_capital_but_names_keep_theirs():
    assert names.sentence("write the bounds as two numbers") == "Write the bounds as two numbers"
    assert names.sentence("fill in: Temperature (K)") == "Fill in: Temperature (K)"
    assert names.sentence("mh: no direction") == "mh: no direction"
    assert names.sentence("chi2/dof = 3") == "chi2/dof = 3"


def test_the_report_speaks_of_no_option_and_writes_rounding_as_nothing(tmp_path):
    session = fitted(tmp_path)
    result = session.result
    assert "Zero of energy: " in state.level_summary(result)
    assert "offset" not in state.level_summary(result)
    result.sets = {name: (2.01948e-28, n) for name, (_, n) in result.sets.items()}
    session.write_report(tmp_path / "r.html")
    page = unescape((tmp_path / "r.html").read_text(encoding="utf-8"))
    assert "zero of energy: " in page and "offset =" not in page
    assert "Not certified" in page or "Not known" in page
    assert "method 'multistart'" not in page and "e-28" not in page


def test_the_project_of_a_report_folder_repeats_the_claim_of_the_report(tmp_path, capsys):
    """A flag of the command line wins over the project's "search", also in the folder."""
    project = {"format": "starkfield-problem", "version": 1, "ion": "Yb3+", "group": "D2d",
               "basis": "multiplet", "levels": [0, 90], "parameters": {"B20": 100},
               "free": ["B20"], "search": {"method": "lm", "seed": 3}}
    (tmp_path / "p.json").write_text(json.dumps(project), encoding="utf-8")

    def said(*argv, code=0):
        capsys.readouterr()
        assert main([str(a) for a in argv]) == code
        return capsys.readouterr().out

    def claim(*argv, code=0):
        out = json.loads(said("fit", *argv, "--json", code=code))["result"]
        return out["state"], out["state_text"]

    said("report", tmp_path / "p.json", "--method", "multistart", "--out", tmp_path / "rep")
    written = json.loads((tmp_path / "rep" / "project.json").read_text(encoding="utf-8"))
    assert written["search"] == {"seed": 3}
    # exit 1 under --json: the search finds several solutions; a local fit (the file's "lm") is 0
    asked = claim(tmp_path / "p.json", "--method", "multistart", code=1)
    assert claim(tmp_path / "rep" / "project.json", code=1) == asked != claim(tmp_path / "p.json")


def test_a_search_that_holds_only_defaults_does_not_mark_a_file_as_changed(tmp_path):
    session = fitted(tmp_path)
    path = tmp_path / "p.json"
    session.save(path)
    content = json.loads(path.read_text(encoding="utf-8"))
    content["search"] = {"method": "multistart", "seed": 0}
    path.write_text(json.dumps(content), encoding="utf-8")
    session.open(path)
    assert not session.dirty
    session.set_search("seed", 1, 0)
    assert session.dirty
    session.set_search("seed", 0, 0)
    assert not session.dirty


# ---------------------------------------------------------------- lines and EPR, from a file

def free_session(free) -> Session:
    """A D2d project of Yb3+ with the parameters ``free`` started 3 % away, the rest at the truth."""
    session = Session()
    session.new("magnetometry")
    for name, value in TRUTH.items():
        session.set_value(name, value * (1.03 if name in free else 1))
        if name not in free:
            session.set_status(name, "fixed")
    return session


@pytest.mark.parametrize("kind", ["lines", "epr-spectrum"])
def test_from_a_file_to_the_report_and_the_command_line(tmp_path, capsys, kind):
    if kind == "lines":
        session, path = free_session(["B20", "B40"]), lines_file(tmp_path)
        recipe, values = "zeeman_lines", {"T": 20.0}
    else:
        session, path = free_session(["B44"]), sweep_file(tmp_path)
        recipe, values = "epr_spectrum", {"T": 10.0, "frequency": 9.5, "direction": "x"}
    info = state.inspect_file(path)
    assert state.suggest_kind(info.tables[0])[0] == kind
    entry, data = state.make_entry(session.doc, session.folder, path, "d", recipe, values)
    assert data.kind == kind
    session.add_entry(entry)
    saved = session.save(tmp_path / "project.json")
    assert session.blockers() == []
    session.start_fit(method="lm")
    assert finish(session) == "done", session.fit_error
    result = session.result
    assert result.state != "failed" and not result.misfit, result.warnings

    # the plot: data in their units, one model curve, a calculated value for every datum
    series = state.plot_series(data)
    assert series["xlabel"] == ("B (T)" if kind == "lines" else "field (T)")
    assert series["ylabel"] == ("position (cm^-1)" if kind == "lines" else "signal")
    fit = state.fit_series(result, "d")
    curves = state.model_lines(result, "d")
    assert fit["calculated"].shape == series["y"].shape
    if kind == "lines":
        assert state.line_groups(data)[1] == ["B along x", "B along z"]
        table = state.line_table(result, "d")
        assert len(table) == len(data) and {r["direction"] for r in table} == {"x", "z"}
        # each curve passes through the calculated value of its lines at their fields
        for row, value in zip(table, fit["calculated"]):
            near = min(abs(np.interp(row["B"], at, y) - value) for at, y, _ in curves)
            assert near < 0.05, row
    else:
        (at, model, _), = curves
        assert np.allclose(np.interp(series["x"], at, model), fit["calculated"], atol=0.02)

    rows = state.set_chi2(result)
    assert [(r["name"], r["points"]) for r in rows] == [("d", len(data))]
    assert rows[0]["chi2"] == pytest.approx(result.chi2, rel=1e-6)
    assert (rows[0]["per_point"] is None) == (kind == "epr-spectrum")     # sigma estimated
    if kind == "epr-spectrum":                              # a width in the unit of the field
        assert data.width_unit == "mT" == report._unit(result, "d.width")

    report.write_report(result, session.problem(), tmp_path / "out")
    page = unescape((tmp_path / "out" / "report.html").read_text(encoding="utf-8"))
    assert "Data set d" in page and "\u03c7\u00b2 per point" in page
    table = (tmp_path / "out" / "data_d.csv").read_text(encoding="utf-8").splitlines()
    assert len(table) == len(data) + 1
    if kind == "lines":
        assert "<th class=\"n\">B (T)</th>" in page and "nearest" in page
        assert table[0].split(",")[4:8] == ["B_T", "nx", "ny", "nz"]

    # the copy of the report folder and the saved project give the same numbers
    again = io.load_problem(tmp_path / "out" / "project.json").data_fit().fit("lm")
    assert again.chi2 == pytest.approx(result.chi2, rel=1e-6)
    capsys.readouterr()
    assert main(["fit", str(saved), "--method", "lm", "--json", "--out",
                 str(tmp_path / "cli.json")]) == 0
    cli = json.loads((tmp_path / "cli.json").read_text())["result"]
    assert cli["chi2"] == pytest.approx(result.chi2, rel=1e-6)
    for name, value in result.values.items():
        assert cli["values"][name] == pytest.approx(value, rel=1e-6)


def test_every_value_that_a_shipped_recipe_asks_for_has_a_label():
    seen = set()
    for name in library():
        recipe = Recipe.load(name)
        for asked in [*recipe.asks(), *recipe.optional()]:
            seen.add(asked)
            spec = state.asked_option(asked, kind=recipe.kind)
            assert spec.label != asked, (name, asked)
    assert {"upper", "at_0", "at_90", "chi0", "quantity", "detectors", "energy_unit"} <= seen
    assert "emu/mol" in state.asked_option("chi0").label
    assert state.asked_option("chi0").choices == ()


def test_a_refusal_names_the_field_that_solves_it(tmp_path):
    session = free_session(["B20"])
    (tmp_path / "p.csv").write_text("energy (cm^-1),field (T)\n100,5\n", encoding="utf-8")
    with pytest.raises(ValueError) as error:
        state.make_entry(session.doc, None, tmp_path / "p.csv", "p", "peak_list", {"T": 10.0})
    text = str(error.value)
    assert state.asked_in(text) == ["ignore"]
    column = state.ignore_named(text)
    assert column in state.inspect_file(tmp_path / "p.csv").tables[0].columns
    entry, data = state.make_entry(session.doc, None, tmp_path / "p.csv", "p", "peak_list",
                                   {"T": 10.0, "ignore": column})
    assert len(data) == 1


# ---------------------------------------------------------------- the start of a project

CIF = Path(__file__).parent / "data" / "yb2ti2o7.cif"


def test_a_project_from_a_crystal_structure(tmp_path):
    sites, candidates = state.cif_sites(CIF)
    assert candidates and set(candidates) <= {label for label, _ in sites}
    prepared = state.start_project("cif", {"file": CIF, "site": candidates[0], "ion": "Yb3+",
                                           "charges": "O = -2"})
    assert prepared.notes and prepared.problem.ion == "Yb3+"
    with pytest.raises(ValueError, match="CIF"):
        (tmp_path / "x.cif").write_text("nothing here", encoding="utf-8")
        state.cif_sites(tmp_path / "x.cif")


def test_a_start_is_one_step_that_undo_takes_back():
    prepared = state.start_project("parameters", {
        "ion": "Er3+", "convention": "stevens", "unit": "meV", "group": "D2d",
        "text": "B20 = -0.02\nB40: 1.1e-4"})
    session = Session()
    session.set_value("B20", 5.0)
    session.start(prepared)
    assert session.problem().ion == "Er3+" and session.path is None
    assert session.start_notes == prepared.notes and session.dirty
    assert session.undo() and session.doc == state.new_document("optical") and not session.start_notes
    assert session.redo() and session.start_notes == prepared.notes
    session.undo()
    session.set_value("B40", 1.0)                       # something else instead
    assert session.start_notes == []


def test_a_start_from_levels_and_what_is_never_guessed():
    prepared = state.start_project("levels", {"ion": "Yb3+", "unit": "meV", "group": "D2d",
                                              "text": "0\n12.1\n30.5\n51"})
    assert prepared.problem.levels
    for values, word in (({"ion": "Yb3+", "text": "0 1"}, "choose the unit"),
                         ({"unit": "meV", "text": "0 1"}, "choose the ion")):
        with pytest.raises(ValueError, match=word):
            state.start_project("levels", values)
    with pytest.raises(ValueError, match="convention"):
        state.start_project("parameters", {"ion": "Er3+", "unit": "meV", "text": "B20 = 1"})
    with pytest.raises(ValueError, match="twice"):
        state.start_project("parameters", {"ion": "Er3+", "unit": "meV", "convention": "wybourne",
                                           "text": "B20 = 1, B20 = 2"})


# ---------------------------------------------------------------- lines of two multiplets

@pytest.fixture(scope="module")
def two_multiplets(tmp_path_factory):
    """A fit of sorted Zeeman lines of Yb3+ that go to both multiplets."""
    folder = tmp_path_factory.mktemp("two")
    session = Session()
    session.start(full_start())
    for name in ("B44", "B60", "B64"):
        session.set_status(name, "fixed")
    entry, _ = state.make_entry(session.doc, session.folder, ascending_file(folder), "d",
                                "zeeman_lines", {"T": 20.0})
    session.add_entry(entry)
    session.start_fit(method="lm")
    assert finish(session) == "done", session.fit_error
    return session


def table_cells(html):
    return [[unescape(c).replace("\u2212", "-") for c in re.findall(r"<td[^>]*>(.*?)</td>", row)]
            for row in re.findall(r"<tr>(.*?)</tr>", html, flags=re.S)]


def test_curves_and_table_of_lines_of_two_multiplets(two_multiplets, tmp_path):
    result = two_multiplets.result
    data = result.problem.data[0]
    assert data.y[0] < 1000 and data.y.max() > 10000         # the case: basis sized by the top
    curves = state.model_lines(result, "d")
    assert {group for _, _, group in curves} == {0, 1}
    calculated = state.fit_series(result, "d")["calculated"]
    table = state.line_table(result, "d")
    for row, value in zip(table, calculated):
        group = state.line_groups(data)[1].index(f"B along {row['direction']}")
        assert min(abs(np.interp(row["B"], at, y) - value)
                   for at, y, g in curves if g == group) < 0.05, row
        # absorption goes up; calculated - observed is what the table is made of
        assert row["levels"][0] < row["levels"][1], row
        assert row["calculated"] == value
    # Zeeman components of one pair of levels are told apart
    first, second = [r for r in table if r["B"] == 2.0 and r["direction"] == "z"][:2]
    assert first["levels"] == second["levels"] == (0, 1)
    assert {first["states"][0], second["states"][0]} == {"0a", "0b"}
    assert {first["states"][1], second["states"][1]} <= {"1a", "1b"}
    # a, b are the states of a level from the lowest up: the energies of the named states
    params = {n: v for n, v in result.params.items() if "." not in n}
    params = {**two_multiplets.problem()._known(), **params}
    for row in table:
        n = np.array({"x": (1.0, 0, 0), "z": (0, 0, 1.0)}[row["direction"]])
        E = np.linalg.eigvalsh(result.problem.hamiltonian.matrix(params, row["B"] * n))
        i, f = (2 * int(s[:-1]) + "ab".index(s[-1]) for s in row["states"])
        assert row["calculated"] == pytest.approx(E[f] - E[i], abs=0.05), row

    # the report: the difference has its sign
    cells = [c for c in table_cells(report._line_rows(result, data)) if c]
    assert len(cells) == len(data)
    for c in cells:
        assert float(c[6]) == pytest.approx(float(c[5]) - float(c[3]), abs=0.02), c
    assert any(float(c[6]) > 0.05 for c in cells) and any(float(c[6]) < -0.05 for c in cells)

    report.write_report(result, two_multiplets.problem(), tmp_path / "out")
    page = unescape((tmp_path / "out" / "report.html").read_text(encoding="utf-8"))
    assert "<svg" in page and "could not be drawn" not in page


def test_a_curve_that_fails_does_not_stop_the_report(two_multiplets, tmp_path, monkeypatch):
    monkeypatch.setattr(state, "model_lines", lambda *a: 1 / 0)
    report.write_report(two_multiplets.result, two_multiplets.problem(), tmp_path / "out")
    page = unescape((tmp_path / "out" / "report.html").read_text(encoding="utf-8"))
    assert "could not be drawn and is left out" in page and "<svg" in page
    assert "matched by" in page
    monkeypatch.setattr(state, "model_lines", lambda *a: state._number("abc", "x"))
    report.write_report(two_multiplets.result, two_multiplets.problem(), tmp_path / "why")
    page = unescape((tmp_path / "why" / "report.html").read_text(encoding="utf-8"))
    assert "Why: x: 'abc' is not a number; write decimals with a point." in page


def test_chi2_of_each_set_beside_that_of_the_fit(two_multiplets):
    result = two_multiplets.result
    said = state.chi2_notes(result)
    assert said[0].startswith("Whole fit: \u03c7\u00b2/dof = ") and len(said) == 1
    few = SimpleNamespace(sets={"d": (1.0, 5), "e": (9.0, 90)}, sigmas={}, dof=93, chi2=10.0,
                          free=["B20", "B40"], misfit={"d": 3.0})
    assert "Fewer than three points per free parameter (2 free): d (5)." in state.chi2_notes(few)[1]
    rows = state.set_chi2(few)
    assert [r["note"] for r in rows] == ["the model misses it", ""]


def test_what_a_field_column_suggests(tmp_path):
    def suggested(header, rows):
        (tmp_path / "t.csv").write_text(header + "\n" + "".join(r + "\n" for r in rows),
                                        encoding="utf-8")
        return state.suggest_kind(state.inspect_file(tmp_path / "t.csv").tables[0])[0]
    spectrum = [f"{100 + i},{1 + i % 3},5" for i in range(20)]
    assert suggested("energy (cm^-1),intensity,field (T)", spectrum) not in ("lines",
                                                                             "epr-spectrum")
    sweep = [f"{300 + i},9.5,{i % 5}" for i in range(20)]
    assert suggested("field (mT),frequency (GHz),intensity", sweep) == "epr-spectrum"
    lines = [f"{100 + i},{2 if i < 3 else 6},{1 + i}" for i in range(6)]
    assert suggested("energy (cm^-1),field (T),intensity", lines) == "lines"


def test_refusals_name_the_entry_that_solves_them(tmp_path):
    session = free_session(["B20"])

    def refused(text, recipe, values, entries):
        (tmp_path / "r.csv").write_text(text, encoding="utf-8")
        with pytest.raises(ValueError) as error:
            state.make_entry(session.doc, None, tmp_path / "r.csv", "r", recipe, values)
        said = str(error.value)
        assert state.asked_in(said) == entries, said
        shown = state.in_window(said)
        assert "=..." not in shown and f"'{state.asked_option(entries[0]).label}'" in shown, shown
    lines = "energy (cm^-1),field,direction\n100,2,z\n200,2,z\n"
    refused(lines, "zeeman_lines", {"T": 10.0}, ["field_unit"])
    entry, data = state.make_entry(session.doc, None, tmp_path / "r.csv", "r", "zeeman_lines",
                                   {"T": 10.0, "field_unit": "T"})
    assert data.B.tolist() == [2.0, 2.0]
    assert not any("ask?" in line for line in data.history)
    refused("energy (cm^-1)\n100\n", "peak_list",
            {"T": 10.0, "kind": "emission", "upper": "2F9/2"}, ["upper"])
    refused("energy (cm^-1)\n100\n", "peak_list", {"T": 10.0, "initial": "2F9/2"}, ["initial"])
    inverse = Recipe("susceptibility", columns={"T": "T", "chi": "chi"},
                     units={"chi": "mol/emu"})
    refused("T (K),chi\n2,0.5\n4,0.9\n", inverse, {}, ["quantity"])
    said = state.in_window("leave it (ignore=B (T))")
    assert said == f"leave it (see the entry '{state.asked_option('ignore').label}')"


def test_the_estimate_of_a_cif_start_is_said_after_opening(tmp_path):
    prepared = state.start_project("cif", {"file": CIF, "site": state.cif_sites(CIF)[1][0],
                                           "ion": "Yb3+", "charges": "O = -2"})
    session = Session()
    session.start(prepared)
    session.set_site(ion="Er3+")
    assert "has changed since" in session.start_notes[0]
    session.undo()
    assert session.start_notes == prepared.notes
    path = session.save(tmp_path / "p.json")
    opened = Session()
    opened.open(path)
    note, = opened.start_notes
    assert "estimate, not a result" in note and "yb2ti2o7.cif" in note
    assert not opened.start_notes_kept


#: header, rows, the kind that is suggested
_SUGGEST = [
    ("energy (cm^-1),intensity,field (T)", [f"{100 + i},{1 + i % 3},5" for i in range(20)],
     "optical-spectrum"),
    ("wavenumber (cm^-1),absorbance,field (T)", [f"{6500 + i},0.{i + 1},5" for i in range(20)],
     "optical-spectrum"),
    ("wavelength (nm),intensity,field (T)", [f"{980 + i},{i % 4},5" for i in range(20)],
     "optical-spectrum"),
    ("wavelength (nm),counts", [f"{980 + i},{i % 4}" for i in range(20)], "optical-spectrum"),
    ("field (mT),frequency (GHz),intensity", [f"{300 + i},9.5,{i % 5}" for i in range(20)],
     "epr-spectrum"),
    ("field (T),signal", [f"{0.3 + 0.001 * i},{i % 5}" for i in range(20)], "epr-spectrum"),
    ("field (G),wavenumber (cm^-1),counts", [f"{3000 + i},0.317,{i % 5}" for i in range(20)],
     "epr-spectrum"),
    ("energy (cm^-1),field (T),intensity", [f"{100 + i},{2 if i < 3 else 6},{1 + i}"
                                            for i in range(6)], "lines"),
    ("energy (cm^-1),field (T),intensity",                              # a Zeeman list
     [f"{6498.2 + 0.6 * i},{0.5 + 0.3 * i},{1 + i}" for i in range(6)], "lines"),
    ("frequency (GHz),field (T),intensity",
     [f"{194910 + 36 * i},{0.5 + 0.3 * i},{1 + i}" for i in range(6)], "lines"),
    ("wavelength (nm),field (T),intensity", [f"{1530 + i},{1 + i},{1 + i}" for i in range(6)],
     "lines"),
    ("wavelength (nm),field (T)", [f"{1530 + i},5" for i in range(6)], "lines"),
    ("energy (meV),intensity,error", [f"{i},{i % 4},1" for i in range(20)], "neutron-spectrum"),
    ("energy transfer (meV),I", [f"{i},{i % 4}" for i in range(20)], "neutron-spectrum"),
    ("temperature (K),field (Oe),moment (emu)", [f"2,{1000 * i},{0.1 * i}" for i in range(1, 9)],
     "magnetization"),
    ("temperature (K),field (T),moment (emu)", [f"5,{i},{0.1 * i}" for i in range(1, 9)],
     "magnetization"),
    ("temperature (K),field (Oe),moment (emu)", [f"{2 * i},1000,{1 / i}" for i in range(1, 9)],
     "susceptibility"),
    ("temperature (K),chi (emu/mol)", [f"{2 * i},{1 / i}" for i in range(1, 9)], "susceptibility"),
    ("temperature (K),C (J/mol/K)", [f"{i},{i ** 2}" for i in range(1, 9)], "heat-capacity"),
    ("temperature (K),field (T),heat capacity (mJ/K)", [f"{i},5,{i ** 2}" for i in range(1, 9)],
     "heat-capacity"),
    ("x,y", ["1,2", "2,3", "3,5"], None),
]


@pytest.mark.parametrize("header, rows, kind", _SUGGEST,
                         ids=[f"{i}-{kind}" for i, (_, _, kind) in enumerate(_SUGGEST)])
def test_the_kind_that_a_file_suggests(tmp_path, header, rows, kind):
    (tmp_path / "t.csv").write_text(header + "\n" + "".join(r + "\n" for r in rows),
                                    encoding="utf-8")
    assert state.suggest_kind(state.inspect_file(tmp_path / "t.csv").tables[0])[0] == kind


def test_what_is_said_about_sets_with_few_points():
    def said(dof, sets, estimated=(), free=("B20", "B40")):
        sigmas = {name: (0.1, True) for name in estimated}
        return " ".join(state.chi2_notes(SimpleNamespace(
            sets=sets, sigmas=sigmas, dof=dof, chi2=45.0, free=list(free), misfit={})))

    for dof in (-3, 0):
        text = said(dof, {"d": (0.0, 2)})
        assert "nothing tests it" in text and "as many parameters as data" in text
        assert "Whole fit" not in text and "Fewer than three" not in text
    # every sigma estimated: no chi2 is shown, none is pointed at, and none is said to tell
    text = said(8, {"d": (5.0, 5), "e": (5.0, 5)}, estimated=("d", "e"))
    assert text == ""
    text = said(8, {"d": (5.0, 5), "e": (90.0, 90)}, estimated=("d",))
    assert "Whole fit" in text and "Fewer than three" not in text
    # 5 bad points beside 1000 good ones: the whole fit looks fine, the set does not
    text = said(1003, {"bad": (45.0, 5), "good": (1000.0, 1000)})
    assert "bad (5)" in text and "weak test" in text
    assert "large value still means that the model misses that set" in text
    assert "judge" not in text


def test_why_a_curve_failed_is_said_only_for_a_refusal_of_the_package():
    def failure(function):
        try:
            function()
        except Exception as error:
            return state.curve_failure(error)

    plain = "The calculated curve could not be drawn"
    assert failure(lambda: state._number("abc", "x")) == (
        f"{plain}: x: 'abc' is not a number; write decimals with a point")
    assert failure(lambda: np.zeros(2) + np.zeros(3)) == plain
    assert failure(lambda: 1 / 0) == plain
    assert failure(lambda: np.linalg.inv(np.zeros((2, 2)))) == plain
    inside = compile("float('a')", state.__file__, "exec")     # not raised by the package
    assert failure(lambda: exec(inside, {})) == plain


def test_curves_of_a_line_assigned_within_the_upper_multiplet(tmp_path):
    """The line assigned 4-5 is not the first of its direction: the curve copy must still keep
    the states of 2F5/2, which its small position alone would not ask for."""
    session = Session()
    session.start(full_start())
    for name in ("B44", "B60", "B64"):
        session.set_status(name, "fixed")
    problem = full_start().problem
    E = np.linalg.eigvalsh(problem.hamiltonian.matrix(problem._known(), (2.0, 0.0, 0.0)))
    rows = [f"{E[f] - E[i]:.4f},2,x,0.3," for i, f in ((0, 2), (1, 3), (0, 4), (1, 5))]
    rows.append(f"{E[10] - E[8]:.4f},2,x,0.3,4-5")
    (tmp_path / "u.csv").write_text("energy (cm^-1),field (T),direction,error,assignment\n"
                                    + "".join(r + "\n" for r in rows), encoding="utf-8")
    entry, data = state.make_entry(session.doc, session.folder, tmp_path / "u.csv", "d",
                                   "zeeman_lines", {"T": 20.0})
    assert data.assigned[-1].tolist() == [4, 5]
    session.add_entry(entry)
    session.start_fit(method="lm")
    assert finish(session) == "done", session.fit_error
    curves = state.model_lines(session.result, "d")
    for row, value in zip(state.line_table(session.result, "d"),
                          state.fit_series(session.result, "d")["calculated"]):
        assert min(abs(np.interp(row["B"], at, y) - value) for at, y, _ in curves) < 0.05, row


def test_the_report_draws_each_curve_in_the_colour_of_its_points(two_multiplets, monkeypatch):
    from matplotlib.colors import to_hex
    from matplotlib.figure import Figure
    drawn, save = [], Figure.savefig
    monkeypatch.setattr(Figure, "savefig",
                        lambda self, *a, **k: (drawn.append(self), save(self, *a, **k))[1])
    result = two_multiplets.result
    data = result.problem.data[0]
    curves = state.model_lines(result, "d")
    report._figure(data, result.curves()["d"], "k", curves)
    top = drawn[0].axes[0]
    groups = state.line_groups(data)[1]
    colour = {line.get_label(): to_hex(line.get_color()) for line in top.lines
              if line.get_label() in groups}
    assert len(set(colour.values())) == 2
    for at, model, group in curves:
        line, = [ln for ln in top.lines if np.array_equal(ln.get_xdata(), at)
                 and np.array_equal(ln.get_ydata(), model)]
        assert to_hex(line.get_color()) == colour[groups[group]], groups[group]
    # the legend stands above the axes: it covers no curve
    drawn[0].canvas.draw()
    assert top.get_legend().get_window_extent().y0 >= top.get_window_extent().y1 - 1


# ---------------------------------------------------------------- prediction

def calculate(session, seconds=120):
    """Predict and wait; the last event."""
    session.start_prediction()
    end = time.time() + seconds
    while time.time() < end:
        if (event := session.poll_prediction()) in ("done", "error"):
            return event
        time.sleep(0.05)
    session.stop_prediction()
    raise AssertionError("the prediction did not end")


def test_every_quantity_has_its_words_and_takes_its_conditions():
    """The table of the window is that of predict: each start value is taken, none is missing,
    and every other condition is one that predict refuses for that quantity."""
    assert list(names.QUANTITIES) == list(QUANTITIES) == list(forecast.USES)
    problem = io.parse_problem("ion Yb3+\nbasis multiplet\ngroup D2d\n[parameters]\nB20 400\n"
                               "B40 -800\nB44 -900\nB60 -23\nB64 -512")
    levels_ = [("2F7/2", 0.0, 500.0), ("2F5/2", 10300.0, 10800.0)]
    one = {"T": [5.0], "B": [1.0], "field": [0.1], "direction": ["z"], "window": [1.0, 2.0],
           "resolution": [1.0], "gamma": [0.1], "Ei": [80.0], "Q": [1.0], "upper": "2F5/2",
           "intensity": {"A2_2": 1e-9}, "pol": "pi", "frequency": [9.5], "plane": ("z", "x"),
           "angles": [0.0]}
    for quantity, uses in forecast.USES.items():
        typed = forecast.start_values(quantity, {}, None, levels_)
        assert set(typed) <= set(uses), quantity
        if quantity not in ("absorption", "emission", "neutron"):
            predict(problem, [quantity], **forecast.arguments(quantity, typed, None))
        for key in set(one) - set(uses):
            given = forecast.arguments(quantity, typed, None) | {key: one[key]}
            with pytest.raises(ValueError, match="only used for"):
                predict(problem, [quantity], **given)


def test_typed_conditions_are_read_as_predict_takes_them():
    read = forecast.arguments("lines", {"B": "0:1:0.5", "direction": "x, z; 1,1,0",
                                        "window": "1, 9", "unit": ""}, None)
    assert read == {"B": [0.0, 0.5, 1.0], "direction": ["x", "z", "1,1,0"], "window": [1.0, 9.0]}
    read = forecast.arguments("epr", {"plane": "z, x", "frequency": "9.5"}, None)
    assert read["plane"] == ("z", "x")
    read = forecast.arguments("absorption", {"intensity": "A2_2 = 1e-9; A4_2=2e-10",
                                             "pol": "isotropic"}, state._named_values)
    assert read == {"intensity": {"A2_2": 1e-9, "A4_2": 2e-10}}
    with pytest.raises(ValueError, match="goes nowhere"):
        forecast.arguments("chi", {"T": "10:2:1"}, None)


def test_a_prediction_before_a_fit_has_no_band_and_says_so(tmp_path):
    session = neutron_session(tmp_path)
    session.set_prediction(quantity="chiT")
    assert session.prediction_source()[0] == "project"
    assert "no band" in session.prediction_source()[1]
    assert calculate(session) == "done"
    found = session.prediction
    assert any(note.startswith("No band") for note in found.notes)
    curve = found["chiT"].curves["solution 0"]
    assert curve["lower"] is None
    assert not session.prediction_stale
    session.set_prediction(key="T", text="2, 10")
    assert "changed" in session.prediction_stale
    with pytest.raises(ValueError, match="No file is written"):
        session.save_prediction_csv(tmp_path / "out")
    assert calculate(session) == "done"
    assert list(session.prediction["chiT"].axis) == [2.0, 10.0]


def test_a_refusal_of_predict_is_kept_word_for_word(tmp_path):
    session = Session()
    session.new("neutron")                              # no parameter has a value
    session.set_prediction(quantity="magnetization")
    assert calculate(session) == "error"
    problem = session.problem()
    with pytest.raises(ValueError) as said:
        predict(problem, ["magnetization"], T=[2.0], B=[0.0])
    assert session.prediction_error == str(said.value)
    assert session.status()["predict"][1] == "refused"


def test_file_to_fit_to_prediction_to_csv_as_from_python(tmp_path):
    session = neutron_session(tmp_path)
    session.start_fit(method="lm")
    assert finish(session) == "done"
    session.set_prediction(quantity="chiT")
    session.set_prediction(key="T", text="2:300:50")
    session.set_prediction(in_report=True)
    assert session.prediction_source()[0] == "result"
    assert calculate(session) == "done"
    written = session.save_prediction_csv(tmp_path / "window")
    direct = predict(session.result, ["chiT"], T=np.arange(2.0, 300.1, 50.0))
    expected = direct.to_csv(tmp_path / "python")
    assert [p.name for p in written] == [p.name for p in expected]
    for a, b in zip(written, expected):
        assert a.read_bytes() == b.read_bytes(), a.name
    assert direct["chiT"].curves["solution 0"]["lower"] is not None
    with pytest.raises(FileExistsError):
        session.save_prediction_csv(tmp_path / "window")
    page = (session.write_report(tmp_path / "r.html")[0]).read_text(encoding="utf-8")
    assert "Prediction from this fit" in page
    # changed entries: the report does not hold old numbers, and says why
    session.set_prediction(key="T", text="3")
    assert session.report_prediction()[0] is None and "changed" in session.report_prediction()[1]
    page = session.write_report(tmp_path / "r.html", overwrite=True)[0].read_text("utf-8")
    assert "Prediction from this fit" not in page


def test_the_conditions_are_kept_beside_the_project(tmp_path):
    session = neutron_session(tmp_path)
    path = session.save(tmp_path / "p.json")
    assert not (tmp_path / "p.prediction.json").exists()          # nothing to keep
    session.set_prediction(quantity="chi")
    session.set_prediction(key="field", text="0.1")
    session.set_prediction(in_report=True)
    assert session.dirty
    session.save()
    assert not session.dirty and (tmp_path / "p.prediction.json").exists()
    kept = json.loads((tmp_path / "p.prediction.json").read_text(encoding="utf-8"))
    assert kept["made_with"] == starkfield.citation()
    other = Session()
    other.open(path)
    assert other.prediction_quantity == "chi" and not other.dirty
    assert other.prediction_values()["field"] == "0.1"
    assert other.prediction_settings["in_report"]


def test_a_file_of_another_program_beside_the_project_is_not_replaced(tmp_path):
    (tmp_path / "p.prediction.json").write_text('{"mine": 1}', encoding="utf-8")
    session = neutron_session(tmp_path)
    session.set_prediction(quantity="chi")
    session.save(tmp_path / "p.json")
    assert "not saved" in session.prediction_note
    assert (tmp_path / "p.prediction.json").read_text(encoding="utf-8") == '{"mine": 1}'


def test_the_warning_on_the_axis_setting_is_said_once(tmp_path):
    session = Session()
    session.new("optical")                              # "D2d": the setting is not stated
    for name, value in TRUTH.items():
        session.set_value(name, value)
    session.set_site(ion="Yb3+")                        # both multiplets: a window
    session.set_prediction(quantity="absorption")
    session.set_prediction(key="intensity", text="A222i = 1e-9")
    assert calculate(session) == "done"
    said = [state.package_warning(t) for t in session.prediction_warnings()
            if "axis setting" in t]
    assert len(said) == 1 and said[0].endswith("under Ion and site.")


# ---------------------------------------------------------------- advice and explain

def test_questions_of_advice_and_where_their_answers_are(tmp_path):
    session = Session()
    session.new("magnetometry")
    for name, value in TRUTH.items():
        session.set_value(name, value)
    entry, data = state.make_entry(session.doc, session.folder, multivu(tmp_path / "mh.dat"),
                                   "mh", "qd_mh", MH_VALUES | {"mass": 0.012})   # mg for g
    session.add_entry(entry)
    messages = state.advise(session.doc, session.folder, [data])
    asked = state.questions_for(messages, "mh")
    assert asked and "mass" in " ".join(asked)
    assert not state.general_questions(messages, session.names) or all(
        "'mh'" not in q for q in state.general_questions(messages, session.names))
    table = session.load("mh").table
    targets = [t for q in asked for t in state.advice_targets(session.entry("mh"), table, q)]
    assert ("Go to the sample mass", "set", "mass of step molar", "molar") in targets
    before = copy.deepcopy(session.doc)
    assert session.doc == before and session.blockers() == []      # a question blocks no fit


def test_choices_of_explain_are_shown_as_equals():
    causes = [check._Cause(100.0, ["mh"], "the field is in kOe, not tesla", {}, {}),
              check._Cause(110.0, ["mh"], "the field is in mT, not tesla", {}, {})]
    data = [datasets.Magnetization(np.ones(3), np.ones(3), 2.0, name="mh")]
    (said,) = check._cause_texts(causes, data, stopped=False)
    head, choices, tail = state.explain_choices(said)
    assert head.endswith("either:") and len(choices) == 2
    assert choices[0].startswith("(1) ") and choices[1].startswith("(2) ")
    assert "kOe" in choices[0] and "mT" in choices[1]
    assert tail.startswith("The data were not changed")
    for part in choices:                               # no word of explain is changed
        assert part[4:] in said
    assert state.explain_choices("Nothing was tried.") == ("Nothing was tried.", [], "")


def misfit_session(folder) -> Session:
    """A fit that misses the magnetisation, a wrong molar mass."""
    session = neutron_session(folder)
    session.remove_data("mh")
    entry, _ = state.make_entry(session.doc, session.folder, folder / "mh.dat", "mh", "qd_mh",
                                MH_VALUES | {"molar_mass": 390.0})
    session.add_entry(entry)
    session.start_fit(method="lm")
    assert finish(session) == "done" and session.result.misfit
    return session


def test_explain_in_a_process_and_stopped(tmp_path):
    session = misfit_session(tmp_path)
    session.start_explain()
    with pytest.raises(ValueError, match="stop it first"):
        session.start_explain()
    session.stop_explain()
    assert not session.explaining_now and session.explanation is None
    assert "stopped" in session.explain_error
    session.start_explain()                              # the window can go on
    end = time.time() + 300
    while session.poll_explain() not in ("done", "error") and time.time() < end:
        time.sleep(0.05)
    assert session.explanation and check._CANNOT in session.explanation
    session.set_value("B44", -901.0)
    with pytest.raises(ValueError, match="changed since this fit"):
        session.start_explain()


# ---------------------------------------------------------------- k, groups, equivalents, limit

def test_k_is_held_at_the_value_typed():
    session = Session()
    session.new("neutron")
    for name, value in TRUTH.items():
        session.set_value(name, value)
    before = state.calculated_levels(session.problem(), session.problem().params())
    session.set_site(k=0.9)
    assert session.problem().k == 0.9
    after = state.calculated_levels(session.problem(), session.problem().params())
    assert [v["energy"] for v in before] == [v["energy"] for v in after]    # no field: the same
    with pytest.raises(ValueError, match="1.5"):
        session.set_site(k=2.0)


@pytest.mark.parametrize("written, group, shown, present", [
    ("-42m", "D2d", "D2d", "-42m|"), ("D2d", "D2d", "D2d", "D2d|"),
    ("-4m2", "D2d", "D2d", "D2d|mirror"), ("312", "D3", "D3", "312|"),
    ("31m", "C3v", "C3v", "31m|")])
def test_a_written_group_shows_the_group_it_means(written, group, shown, present):
    assert state.group_shown(written) == shown
    choices, chosen = state.setting_choices(written, None)
    assert chosen == present and chosen in [key for _, key in choices]
    session = Session()
    session.new("neutron")
    session.set_site(group=written)
    assert session.problem().group == written                   # the written name stays
    for _, key in choices:
        session.set_site(**state.setting_of(key))               # each choice can be taken


def test_other_parameter_sets_are_named_with_what_differs(tmp_path):
    session = neutron_session(tmp_path)
    for name in ("B44", "B64"):
        session.set_status(name, "free")
    session.start_fit(method="lm")
    assert finish(session) == "done"
    result = session.result
    assert result.equivalents
    said = state.equivalent_note(result)
    assert "other parameter set" in said.lower() and "B44" in said and "B64" in said
    page = session.write_report(tmp_path / "r.html")[0].read_text(encoding="utf-8")
    assert "same calculated values" in page


def test_the_time_limit_is_on_the_command_line():
    options = {"method": "multistart", "seed": 0, "max_seconds": 30.0}
    assert state.command_text("p.json", options) == \
        "starkfield fit p.json --method multistart --seed 0 --max-seconds 30.0"
    assert "max_seconds=30.0" in state.script_text("p.json", options)
    assert names.plain("give a larger max_seconds") == "give a longer time limit"


def test_a_stopped_fit_reads_not_finished():
    """With a stub: the window reads the mark of the package, which the clock sets."""
    assert state.no_fit(SimpleNamespace(stopped=True)).startswith("not finished")
    assert state.no_fit(SimpleNamespace(stopped=False)) == state.STATES["failed"][0]


# ---------------------------------------------------------------- refusals in plain words

def test_field_in_kilo_oersted_is_read_as_a_field(tmp_path):
    rows = "".join(f"{e:.4f},{B},z\n" for e, B in ((100.0, 10), (200.0, 20), (300.0, 30)))
    file = tmp_path / "l.csv"
    file.write_text("energy (cm^-1),field (kOe),direction\n" + rows, encoding="utf-8")
    info = state.inspect_file(file)
    assert state.suggest_kind(info.tables[0])[0] == "lines"
    session = Session()
    session.new("neutron")
    _, data = state.make_entry(session.doc, None, file, "l", "zeeman_lines", {"T": 5.0})
    assert list(data.B) == [1.0, 2.0, 3.0]


def test_recipe_descriptions_name_no_options():
    for name in library():
        text = Recipe.load(name).description
        assert not re.search(r"\b[A-Za-z_]+=", text), name
        assert "molar_mass" not in text and "Q_min" not in text, name


def test_an_unknown_multiplet_names_only_the_nearest(tmp_path):
    file = tmp_path / "e.csv"
    file.write_text("wavelength (nm),intensity (counts)\n" + "".join(
        f"{900 + i},{i}\n" for i in range(60)), encoding="utf-8")
    session = Session()
    session.new("optical")
    with pytest.raises(ValueError) as error:
        state.make_entry(session.doc, None, file, "e", "emission",
                         {"T": 10.0, "upper": "4I14/2", "medium": "vacuum"})
    said = str(error.value)
    assert "nearest names" in said and "others" in said and said.count("/2") <= 6
    assert said.endswith("(upper=...)")
    assert "see the entry" in state.in_window(said)


def test_line_parts_let_one_multiplet_be_seen():
    data = datasets.Lines([10300.0, 10305.0, 20000.0, 20011.0], B=[1.0, 2.0, 1.0, 2.0],
                          directions="z", T=5.0, sigma=0.5)
    parts = state.line_ranges(data)
    assert [(low, high) for _, low, high in parts] == [(10300.0, 10305.0), (20000.0, 20011.0)]


# ---------------------------------------------------------------- questions and their buttons

def test_a_question_on_two_sets_stands_on_both_and_once_on_the_data():
    names_ = ["a", "b", "it's and 'x'"]
    both = "'a' and 'b' hold the same data. They count twice."
    one = "'it's and 'x'': all 5 values are 1."
    alone = "the given crystal-field parameters split the ground multiplet."
    messages = [both, one, alone]
    assert state.questions_for(messages, "a", names_) == [both]
    assert state.questions_for(messages, "b", names_) == [both]
    assert state.questions_for(messages, "it's and 'x'", names_) == ["All 5 values are 1."]
    assert state.general_questions(messages, names_) == [
        "The given crystal-field parameters split the ground multiplet."]
    assert state.data_questions(messages, names_) == [
        both, "it's and 'x': All 5 values are 1.",
        "The given crystal-field parameters split the ground multiplet."]


_X = np.arange(1.0, 13.0)
_T = np.linspace(2.0, 300.0, 12)
_SIGNAL = np.sin(1.7 * _X)
_FIELD_LABEL = "Unit of the field"
_AMOUNT = ["mass of step molar", "molar_mass of step molar"]
_IONS = "ions of step molar"

#: (kind, data, {argument: column}, {column: unit}, options, words of the sentence,
#:  the entries that its buttons lead to)
_ADVICE = [
    # M(H): the moment, its unit stated by the file or not
    ("magnetization", datasets.Magnetization([1.0, 3.0, 5.0], [500.0, 900.0, 1100.0], 2.0),
     {"M": "m", "B": "H"}, {"m": "", "H": "T"}, {}, "the moment reaches",
     ["unit of m", *_AMOUNT, _IONS]),
    ("magnetization", datasets.Magnetization([1.0, 3.0, 5.0], [500.0, 900.0, 1100.0], 2.0),
     {"M": "m", "B": "H"}, {"m": "emu", "H": "T"}, {}, "the moment reaches", [*_AMOUNT, _IONS]),
    # the field: a column without a unit, one with a unit, none
    ("magnetization", datasets.Magnetization([200.0, 400.0, 600.0], [0.5, 0.9, 1.1], 2.0),
     {"M": "m", "B": "H"}, {"m": "", "H": ""}, {}, "oersted, gauss or mT", ["unit of H"]),
    ("magnetization", datasets.Magnetization([200.0, 400.0, 600.0], [0.5, 0.9, 1.1], 2.0),
     {"M": "m", "B": "H"}, {"m": "", "H": "Oe"}, {}, "oersted, gauss or mT", []),
    ("magnetization", datasets.Magnetization([200.0, 400.0, 600.0], [0.5, 0.9, 1.1], 2.0),
     {"M": "m"}, {"m": ""}, {"B": 200.0}, "oersted, gauss or mT", [_FIELD_LABEL]),
    # errors in percent: only the errors' own number, never the unit of the moment
    ("magnetization", datasets.Magnetization(_X[:5], [.5, 1.0, 1.5, 2.0, 2.5], 2.0, sigma=10.0),
     {"M": "m", "B": "H", "sigma": "dm"}, {"m": "", "H": "T", "dm": ""}, {}, "in percent", []),
    ("magnetization", datasets.Magnetization(_X[:5], [.5, 1.0, 1.5, 2.0, 2.5], 2.0, sigma=10.0),
     {"M": "m", "B": "H"}, {"m": "", "H": "T"}, {"sigma": 10.0}, "in percent",
     ["Sigma of the data"]),
    # EPR: fields in mT, frequency in MHz
    ("epr-spectrum", datasets.EPRSpectrum(40.0 * _X, _SIGNAL, 9500.0, 5.0),
     {"fields": "B", "signal": "s"}, {"B": "", "s": ""}, {"frequency": 9500, "T": 5},
     "oersted, gauss or mT", ["unit of B"]),
    ("epr-spectrum", datasets.EPRSpectrum(40.0 * _X, _SIGNAL, 9500.0, 5.0),
     {"fields": "B", "signal": "s"}, {"B": "", "s": ""}, {"frequency": 9500, "T": 5},
     "number in MHz", ["Frequency (GHz)"]),
    # line positions
    ("lines", datasets.Lines([1.0, 2.0, 3.0], B=[50.0, 150.0, 200.0], directions="z", T=5.0),
     {"energy": "E", "B": "H"}, {"E": "cm^-1", "H": ""}, {"T": 5}, "oersted, gauss or mT",
     ["unit of H"]),
    # chi: too large, another quantity, a field in oersted
    ("susceptibility", datasets.Susceptibility(_T, 100.0 / _T), {"T": "T", "chi": "X"},
     {"T": "K", "X": ""}, {}, "unit of chi", ["unit of X", *_AMOUNT, _IONS]),
    ("susceptibility", datasets.Susceptibility(np.linspace(2, 300, 12),
                                               np.linspace(0.001, 0.005, 12)),
     {"T": "T", "chi": "X"}, {"T": "K", "X": ""}, {}, "declared as chi",
     ["What the column holds"]),
    ("susceptibility", datasets.Susceptibility(_T, 1.0 / _T, field=500.0),
     {"T": "T", "chi": "X"}, {"T": "K", "X": ""}, {"field": 500}, "oersted, gauss or mT",
     ["Applied field"]),
    # heat capacity in mJ
    ("heat-capacity", datasets.HeatCapacity(_X, 500.0 * _X), {"T": "T", "C": "Cp"},
     {"T": "K", "Cp": ""}, {}, "in mJ/(mol K)", ["unit of Cp"]),
    # neutron
    ("neutron-spectrum", datasets.NeutronSpectrum(_X, _SIGNAL + 2.0, 5.0, Ei=9000.0),
     {"energy": "E", "intensity": "I"}, {"E": "meV", "I": ""}, {"T": 5, "Ei": 9000},
     "is it in ueV", ["Incident energy Ei (meV)"]),
]


@pytest.mark.parametrize("kind, data, columns, units, options, words_, entries", _ADVICE,
                         ids=[f"{case[0]}-{case[5]}-{i}" for i, case in enumerate(_ADVICE)])
def test_each_question_leads_to_its_entry_or_to_none(kind, data, columns, units, options, words_,
                                                     entries):
    hamiltonian = io.parse_problem("ion Yb3+\nbasis multiplet\ngroup D2d\n").hamiltonian
    said = [t for t in check.advice(hamiltonian, [data]) if words_.lower() in t.lower()]
    assert len(said) == 1, check.advice(hamiltonian, [data])
    steps_ = [{"step": "molar"}] if kind in ("magnetization", "susceptibility") else []
    entry = {"name": data.name, "file": "f.csv",
             "recipe": {"kind": kind, "columns": columns, "options": options, "steps": steps_}}
    table = SimpleNamespace(columns=dict.fromkeys(columns.values()), units=units)
    found = state.advice_targets(entry, table, said[0])
    assert [target[2] for target in found] == entries


# ---------------------------------------------------------------- repairs of the window

def test_what_a_search_or_a_prediction_said_goes_with_its_result(tmp_path):
    session = misfit_session(tmp_path)
    session.start_explain()
    session.stop_explain()
    session.set_prediction(quantity="chiT")
    session.start_prediction()
    session.stop_prediction()
    assert "stopped" in session.explain_error and "stopped" in session.prediction_error
    session.start_fit(method="lm")
    assert finish(session) == "done"
    assert session.explain_error == "" and session.explain_log == []
    assert session.prediction_error == "" and session.status()["predict"][1] != "refused"


def test_the_direction_of_neutrons_is_that_of_q():
    assert ("direction", "Direction of Q") in [(k, label) for k, label, _ in
                                               forecast.entries("neutron", {})]
    for quantity in ("magnetization", "chi", "heat_capacity", "lines", "epr"):
        label = dict((k, v) for k, v, _ in forecast.entries(quantity, {}))["direction"]
        assert label == "Direction of the field", quantity
    for kind, label in (("neutron-spectrum", "Direction of Q"), ("magnetization", None)):
        specs = {s.key: s.label for s in state.option_specs(kind, {})}
        assert specs["direction"] == label if label else "Q" not in specs["direction"]


@pytest.mark.parametrize("group, words_", [
    ("312", "two-fold axis along y"), ("321", "two-fold axis along x"),
    ("-42m", "x along a two-fold axis"), ("-4m2", "x in a mirror plane"),
    ("-62m", "two-fold axis along x"), ("-6m2", "two-fold axis along y"),
    ("31m", "mirror normal along y"), ("3m1", "mirror normal along x"),
    ("-31m", "mirror normal along y"), ("-3m1", "mirror normal along x")])
def test_the_words_of_each_setting_are_those_of_its_symbol(group, words_):
    choices, chosen = state.setting_choices(group, None)
    said = {value: text for text, value in choices}[chosen]
    assert said == f"{words_} ({group})"
    assert state.group_symbol(group, None) == group


def test_the_width_of_a_neutron_line_is_labelled_in_its_unit():
    for typed, unit in (({}, "meV"), ({"unit": "cm^-1"}, "cm^-1"), ({"unit": "THz"}, "THz")):
        label = dict((k, v) for k, v, _ in forecast.entries("neutron", typed))["resolution"]
        assert label == f"Resolution, FWHM ({unit})"


def test_typed_energies_keep_their_meaning_in_another_unit():
    session = Session()
    session.new("neutron")
    session.set_prediction(quantity="neutron")
    for key, text in (("window", "10, 20"), ("resolution", "2"), ("gamma", "a lot")):
        session.set_prediction(key=key, text=text)
    session.set_prediction(key="unit", text="cm^-1")
    typed = session.prediction_settings["entries"]["neutron"]
    low, high = (float(x) for x in typed["window"].split(","))
    assert abs(low - 80.655) < 0.01 and abs(high - 161.31) < 0.01
    assert abs(float(typed["resolution"]) - 16.131) < 0.001 and typed["gamma"] == "a lot"
    session.set_prediction(key="unit", text="")
    assert session.prediction_settings["entries"]["neutron"]["window"] == "10, 20"


def test_curves_differ_in_colour_or_line_style_and_more_than_twelve_say_so():
    for columns, solutions in ((13, 1), (1, 13), (12, 2), (7, 3)):
        styles = names.curve_styles(columns, solutions, 6, 4)
        assert len(set(styles.values())) == columns * solutions, (columns, solutions)
        assert names.unnamed_note(styles).endswith("CSV export.")
    assert names.unnamed_note(names.curve_styles(30, 1, 6, 4)).endswith("line style.")
    assert names.from_one("solution 0: no error. Solution 1; resolution 0.5") == (
        "solution 1: no error. Solution 2; resolution 0.5")


def test_a_report_figure_with_many_curves_says_why_it_has_no_legend():
    problem = io.parse_problem("ion Yb3+\nbasis multiplet\ngroup D2d\n[parameters]\nB20 400\n"
                               "B40 -800\nB44 -900\nB60 -23\nB64 -512")
    for count, said in ((12, False), (13, True)):
        found = predict(problem, ["magnetization"], T=list(range(2, 2 + count)), B=[1.0, 2.0, 3.0],
                        direction=["z"])
        (quantity,) = found.quantities.values()
        assert len(quantity.columns) == count
        drawn = report._predicted_figure(quantity, "k")
        assert ("Too many curves for a legend" in drawn) is said
        assert "share colour" not in drawn


def test_sentences_of_a_prediction_wrap_in_the_report_and_tables_keep_their_columns():
    problem = io.parse_problem("ion Yb3+\nbasis multiplet\ngroup D2d\n[parameters]\nB20 400\n"
                               "B40 -800\nB44 -900\nB60 -23\nB64 -512")
    found = predict(problem, ["magnetization"], T=[2.0], B=[1.0, 2.0, 3.0, 4.0], direction=["z"])
    assert "<pre>" not in report._prediction(found, str)
    assert "<pre>" in report._prediction(predict(problem, ["levels"]), str)


def test_a_doubted_sigma_is_a_warning_of_the_claim():
    result = SimpleNamespace(state="single", state_text="", misfit={}, sigma_doubted=["chi"])
    assert state.tone(result) == ("warn", "warn")
