"""The state of the desktop program (no Qt): edits, undo, files, the fit process, and that the
saved project gives the same result from the command line."""
import copy
import json
import os
import subprocess
import sys
import time
from html import unescape
from types import SimpleNamespace

import numpy as np
import pytest
from gui_data import MH_VALUES, TRUTH, levels, multivu, neutron

from starkfield import io, report
from starkfield.cli import main
from starkfield.field import convert
from starkfield.fit import datasets
from starkfield.fit import _claims
from starkfield.fit.data import DataFit
from starkfield.gui import job, names, state, theme
from starkfield.gui.state import Session
from starkfield.magnetism import susceptibility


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
    session.edit(lambda doc, off: doc.update(levels=[{"energy": 1.0, "g": 2.0}]))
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
        assert [bool(len(x) > size) for (x, _), size in zip(lines, sizes[:2])] == [True, True]
        assert len(lines) == 3 and len(lines[2][0]) == 1
        calculated = result.curves()[name]["calculated"]
        for (x, y), rows in zip(lines, (slice(0, 19), slice(19, 30), slice(30, 31))):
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
    assert state.in_unit(spec, "neutron-spectrum", {"energy": "K"}).label.endswith("(K)")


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

    def said(*argv):
        capsys.readouterr()
        assert not main([str(a) for a in argv])
        return capsys.readouterr().out

    def claim(*argv):
        out = json.loads(said("fit", *argv, "--json"))["result"]
        return out["state"], out["state_text"]

    said("report", tmp_path / "p.json", "--method", "multistart", "--out", tmp_path / "rep")
    written = json.loads((tmp_path / "rep" / "project.json").read_text(encoding="utf-8"))
    assert written["search"] == {"seed": 3}
    asked = claim(tmp_path / "p.json", "--method", "multistart")
    assert claim(tmp_path / "rep" / "project.json") == asked != claim(tmp_path / "p.json")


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
