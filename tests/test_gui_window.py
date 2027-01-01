"""The window of the desktop program, driven as a user drives it, without a screen
(QT_QPA_PLATFORM=offscreen). Skipped without PySide6 and pyqtgraph."""
import ast
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import starkfield
from starkfield.gui import load_icu

load_icu()
pytest.importorskip("PySide6")
pg = pytest.importorskip("pyqtgraph")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
from gui_data import (MH_VALUES, TRUTH, ascending_file, full_start, levels,  # noqa: E402
                      lines_file, multivu, neutron,
                      sweep_file)
from PySide6.QtCore import QEvent, QPoint, QRect, QSettings, Qt  # noqa: E402
from PySide6.QtGui import QFontInfo, QFontMetricsF, QImage, QPainter  # noqa: E402
from PySide6.QtSvg import QSvgRenderer  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import (QAbstractButton, QAbstractSpinBox, QApplication,  # noqa: E402
                               QFileDialog,
                               QCheckBox, QComboBox, QLineEdit, QListWidget, QPlainTextEdit, QTableWidget,
                               QLabel, QMessageBox, QPushButton, QSpinBox, QStyle, QStyleOptionSlider,
                               QTreeWidget, QWidget)

from starkfield import report  # noqa: E402
from starkfield.gui import names, state, style, theme  # noqa: E402
from starkfield.gui.importer import build_recipe, needed  # noqa: E402
from starkfield.gui.inspector import _SETTINGS  # noqa: E402
from starkfield.gui.plots import DataPlot  # noqa: E402
from starkfield.gui.window import MainWindow  # noqa: E402
from starkfield.io import load_problem, parse_problem  # noqa: E402
from starkfield.symmetry import HERMANN_MAUGUIN, PointGroup  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def slot_errors(monkeypatch):
    """Qt only prints an exception of a slot: here it fails the test."""
    seen = []
    monkeypatch.setattr(sys, "excepthook", lambda kind, value, trace: seen.append(value))
    yield seen
    assert not seen, seen


@pytest.fixture
def window(app, tmp_path, monkeypatch):
    monkeypatch.setenv("STARKFIELD_RECIPES", str(tmp_path / "recipes"))
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    win = MainWindow("light", settings)
    win.asked = []                                  # what a dialog would have asked
    win.ask = lambda: "discard"
    win.ask_typed = lambda: "discard"
    win.confirm = lambda text: win.asked.append(text) or False
    win.ask_copy = lambda names: "leave"
    win.resize(1280, 800)
    win.show()
    win.activateWindow()
    settle(app, win)
    yield win
    win.ask = lambda: "discard"
    win.ask_typed = lambda: "discard"
    win.close()
    win.session.stop_fit()
    wait(app, lambda: not win.tasks.busy)
    win.deleteLater()                               # else every new window restyles the old ones
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


#: the fit of the whole way (two data sets, 6 starts) took 82 s and 96 s on 8 cores of a workstation
FIT_SECONDS = 300


def wait(app, condition, seconds=90):
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        if condition():
            return
        time.sleep(0.01)
    raise AssertionError("timed out")


def settle(app, win, *dialogs, seconds=90):
    """Until no refresh, thread or fit is pending."""
    quiet = []

    def calm():
        busy = (win._scheduled or win.tasks.busy or win.session.running
                or any(d.tasks.busy for d in dialogs))
        quiet[:] = [] if busy else [*quiet, 1]
        return len(quiet) > 3
    wait(app, calm, seconds)


def import_files(app, win, paths, fill):
    """The import dialog as a user fills it: ``fill(file state)`` gives the choices."""
    dialog = win.import_dialog(paths, run=False)
    wait(app, lambda: not dialog.tasks.busy)
    for i, fs in enumerate(dialog.files):
        dialog.list.setCurrentRow(i)
        app.processEvents()
        fill(fs)
    dialog.import_files()
    settle(app, win, dialog)
    return dialog


def fill_both(fs):
    if fs.path.suffix == ".dat":
        assert fs.recipe == "qd_mh"                       # suggested by the header of the file
        fs.options.update({k: str(v) for k, v in MH_VALUES.items()})
    else:
        assert (fs.kind, fs.suggested) == ("neutron-spectrum", "neutron-spectrum")
        assert fs.columns == {"energy": "E", "intensity": "I", "sigma": "dI"}
        fs.options.update({"T": "5", "Ei": "80", "Q": "2"})


def value_cell(win, name):
    page = win.pages["parameters"]
    return page.table.item(page.names.index(name), 1)


# ---------------------------------------------------------------- typing, as a user does it

CTRL = Qt.KeyboardModifier.ControlModifier


def go(app, win, section):
    """A click on a part of the project, in the list on the left."""
    items = [win.nav.topLevelItem(i) for i in range(win.nav.topLevelItemCount())]
    items += [item.child(i) for item in items for i in range(item.childCount())]
    item = next(i for i in items if i.data(0, Qt.ItemDataRole.UserRole) == section)
    QTest.mouseClick(win.nav.viewport(), Qt.MouseButton.LeftButton,
                     pos=win.nav.visualItemRect(item).center())
    settle(app, win)


def press(app, win, key, modifiers=Qt.KeyboardModifier.NoModifier):
    """A key where the keyboard is."""
    QTest.keyClick(QApplication.focusWidget() or win, key, modifiers)
    settle(app, win)


def field(win, name):
    """The line edit of the right side or the page with this accessible name."""
    for holder in (win.inspector, win.page):
        for edit in holder.findChildren(QLineEdit):
            if edit.accessibleName() == name and edit.isVisibleTo(win):
                return edit
    raise AssertionError(f"no field {name!r}")


def type_into(app, edit, text):
    edit.setFocus()
    app.processEvents()
    assert QApplication.focusWidget() in (edit, edit.parentWidget())       # of an editable list
    edit.selectAll()
    if text:
        QTest.keyClicks(edit, text)
    else:
        QTest.keyClick(edit, Qt.Key.Key_Delete)


def type_cell(app, win, name, text, column=1):
    """Open a cell of the parameter table and type in it, without Return."""
    if win.section != "parameters":
        go(app, win, "parameters")
    page = win.pages["parameters"]
    row = page.names.index(name)
    page.table.setFocus()
    page.table.setCurrentCell(row, column)
    page.table.editItem(page.table.item(row, column))
    app.processEvents()
    editor = QApplication.focusWidget()
    assert isinstance(editor, QLineEdit), editor
    editor.selectAll()
    QTest.keyClicks(editor, text)


def type_levels(app, win, text):
    if win.section != "levels":
        go(app, win, "levels")
    editor = win.pages["levels"].editor
    editor.setFocus()
    app.processEvents()
    editor.selectAll()
    QTest.keyClicks(editor, text)


def level_fit(app, win, folder):
    """A fit of level energies of Yb3+ (B20 and B40 free), saved as project.json."""
    win.new_project("neutron")
    win.session.set_levels("0 " + " ".join(f"{e:.4f}" for e in levels()))
    for name in ("B44", "B60", "B64"):
        win.session.set_value(name, TRUTH[name])
        win.session.set_status(name, "fixed")
    win.starts = "4"
    assert win.save_as(folder / "project.json")
    win.run_fit()
    settle(app, win)
    assert win.session.result is not None, win.session.fit_error
    assert win.section == "result"
    return win.session.result


def saved(folder, name="project.json"):
    return json.loads((folder / name).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- the whole way

def assert_marked(svg, png):
    """The mark is in the metadata of both pictures; nothing of it is drawn."""
    mark, text = starkfield.citation(), svg.read_text(encoding="utf-8")
    assert f"<title>starkfield {starkfield.__version__}</title>" in text and f"<desc>{mark}</desc>" in text
    assert text.count("starkfield") == 1 + mark.count("starkfield")                    # title and desc only
    assert QImage(str(png)).text("Software") == mark


def test_open_import_edit_fit_export_undo(app, window, tmp_path):
    win = window
    win.new_project("neutron")
    assert win.save_as(tmp_path / "start.json")
    win.new_project("optical")
    assert win.open_path(tmp_path / "start.json")                             # open
    settle(app, win)
    assert win.session.problem().ion == "Yb3+" and str(tmp_path / "start.json") in win.recent()

    files = [multivu(tmp_path / "mh.dat"), neutron(tmp_path / "cut.csv")]
    dialog = import_files(app, win, files, fill_both)                         # import
    assert dialog.imported == ["mh", "cut"], [f.error for f in dialog.files]
    assert win.section == "data" and win.session.dirty

    win.show_section("parameters")                                            # change a value
    settle(app, win)
    type_cell(app, win, "B20", "350")
    press(app, win, Qt.Key.Key_Return)
    settle(app, win)
    assert win.session.problem().parameters["B20"] == 350.0
    win.act_undo.trigger()                                                    # and undo it
    settle(app, win)
    assert win.session.problem().parameters["B20"] is None
    win.act_redo.trigger()
    settle(app, win)
    assert win.session.problem().parameters["B20"] == 350.0

    win.starts = "6"
    win.run_fit()                                                             # fit
    assert win.session.running and win.act_stop.isEnabled()
    settle(app, win, seconds=FIT_SECONDS)
    result = win.session.result
    assert result is not None, win.session.fit_error
    assert win.section == "result" and not win.session.stale
    # powder data: a turn of 45 degrees about z changes the signs of B44 and B64 together
    turn = np.sign(result.values["B44"] / TRUTH["B44"])
    for name, truth in TRUTH.items():
        truth *= turn if name in ("B44", "B64") else 1.0
        assert abs(result.values[name] - truth) < 5 * result.errors[name], name
    page = win.pages["result"]
    assert page.parameters.rowCount() == len(result.free) == 6      # five and the line width
    for i in range(page.tabs.count()):
        page.tabs.setCurrentIndex(i)
        settle(app, win)
    assert [e["energy"] for e in page.diagram.calculated][0] == 0.0
    assert len(page.diagram.calculated) == 4                          # Yb3+, 2F7/2: four doublets
    assert page.information.columnCount() == 4                        # all data, without each

    assert win.save_as(tmp_path / "project.json")                             # save
    saved = load_problem(tmp_path / "project.json")
    assert saved.search == {"n_starts": 6} and not win.isWindowModified()
    assert saved.to_dict() == win.session.doc | {"search": saved.search}
    assert not win.session.stale

    assert win.export_report(tmp_path / "report.html")                        # export
    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "B20" in html and "<svg" in html
    assert win.export_script(tmp_path / "repeat_fit.py")

    win.show_section("set:cut")
    settle(app, win)
    plot = win.pages["set"].plot
    assert plot.fit is not None
    for ext in ("csv", "svg", "png"):
        plot.export(tmp_path / f"cut_plot.{ext}")
    rows = (tmp_path / "cut_plot.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0] == "energy transfer (meV),observed,sigma,calculated"
    assert len(rows) == 1 + len(win.session.load("cut").data)
    assert QSvgRenderer(str(tmp_path / "cut_plot.svg")).isValid()
    assert "<image" not in (tmp_path / "cut_plot.svg").read_text(encoding="utf-8")   # vectors
    assert (tmp_path / "cut_plot.png").read_bytes()[:4] == b"\x89PNG"
    assert_marked(tmp_path / "cut_plot.svg", tmp_path / "cut_plot.png")
    assert "starkfield" not in (tmp_path / "cut_plot.csv").read_text(encoding="utf-8")

    plot.select.setChecked(True)                               # keep a range of the plot
    plot.low.setText("30")
    plot.high.setText("60")
    plot.keep.click()
    settle(app, win)
    step = win.session.steps_of("cut")[-1][0]
    assert step["step"] == "crop" and 30 <= step["low"] < 31 and 59 < step["high"] <= 60
    assert len(win.session.load("cut").data) == 75             # 30.2 ... 59.8 meV in steps of 0.4
    assert win.session.stale and win.fit_of("cut") is None     # the old curve is not shown
    win.undo()
    settle(app, win)
    assert not win.session.steps_of("cut") and not win.session.stale


def test_a_fit_can_be_stopped_from_the_window(app, window):
    win = window
    win.session.set_levels("4I15/2: 0 25 60 110 200 280 310 360")            # Er3+: slow
    win.starts = "5000"
    win.run_fit()
    wait(app, lambda: win.session.progress is not None or time.sleep(1.0) or True)
    assert win.session.running and win.section == "fit"
    began = time.monotonic()
    win.act_stop.trigger()
    assert time.monotonic() - began < 2.0 and not win.session.running
    settle(app, win)
    assert win.session.result is None
    assert "Stopped" in win.pages["fit"].state_.text()
    assert win.act_run.isEnabled() and not win.act_stop.isEnabled()


# ---------------------------------------------------------------- messages and choices

def test_a_refused_value_is_explained_in_place(app, window):
    win = window
    win.show_section("parameters")
    settle(app, win)
    type_cell(app, win, "B20", "twelve")
    press(app, win, Qt.Key.Key_Return)
    settle(app, win)
    page = win.pages["parameters"]
    assert page.message.isVisible() and "is not a number" in page.message.text()
    assert editor_of_the_table().text() == "twelve" and not win.session.can_undo            # kept
    assert win.isWindowModified() and page.discard.isVisible()
    page.discard.click()
    settle(app, win)
    assert value_cell(win, "B20").text() == "" and not page.message.isVisible()


def test_unsaved_changes_are_not_dropped_without_asking(app, window):
    win = window
    win.session.set_value("B20", 100.0)
    win.ask = lambda: "cancel"
    win.new_project("neutron")
    assert win.session.problem().ion == "Er3+" and win.session.dirty
    assert not win.close()
    win.ask = lambda: "discard"
    win.new_project("neutron")
    assert win.session.problem().ion == "Yb3+" and not win.session.dirty


def test_drop_opens_a_project_and_imports_data(app, window, tmp_path):
    win = window
    win.new_project("neutron")
    assert win.save_as(tmp_path / "p.json")
    win.new_project("optical")
    assert win.drop([str(tmp_path / "p.json")], run=False) is None
    assert win.session.problem().ion == "Yb3+"
    dialog = win.drop([str(neutron(tmp_path / "cut.csv"))], run=False)
    wait(app, lambda: not dialog.tasks.busy)
    assert [f.path.name for f in dialog.files] == ["cut.csv"]
    with pytest.raises(ValueError, match=r"fill in: Temperature \(K\), \|Q\|"):     # |Q| is asked
        build_recipe(dialog.files[0])
    fs = dialog.files[0]
    fs.options.update({"T": "5", "Q": "2"})
    fs.columns["intensity"] = None
    with pytest.raises(ValueError, match="choose the column of: Intensity"):
        build_recipe(fs)
    assert "intensity" not in [o.key for o in needed(fs)]           # a column, not a field
    dialog.reject()


def test_an_unreadable_file_says_why(app, window, tmp_path):
    (tmp_path / "bad.dat").write_bytes(b"\x00\x01\x02\x03" * 100)
    dialog = window.import_dialog([tmp_path / "bad.dat"], run=False)
    wait(app, lambda: not dialog.tasks.busy)
    fs = dialog.files[0]
    assert fs.error and fs.info is None and names.sentence(fs.error) in dialog.message.text()
    assert not dialog.ok.isEnabled()
    dialog.reject()


def test_choices_can_be_kept_as_a_recipe_for_the_instrument(app, window, tmp_path):
    win = window
    win.new_project("neutron")

    def fill(fs):
        fs.options.update({"T": "5", "Ei": "80", "Q": "2"})
        fs.save, fs.save_name = True, "our_spectrometer"
    import_files(app, win, [neutron(tmp_path / "first.csv")], fill)
    saved = tmp_path / "recipes" / "our_spectrometer.json"
    recipe = json.loads(saved.read_text(encoding="utf-8"))
    assert recipe["options"]["T"] == "ask:T" and recipe["options"]["Ei"] == "ask:Ei"
    dialog = win.import_dialog([neutron(tmp_path / "second.csv")], run=False)
    wait(app, lambda: not dialog.tasks.busy)
    assert dialog.files[0].info.marked[0] == "our_spectrometer"       # recognised
    assert {"T", "Ei", "Q"} <= {o.key for o in needed(dialog.files[0])}
    dialog.reject()


def test_a_missing_file_is_a_warning_of_its_data_set(app, window, tmp_path):
    win = window
    win.new_project("neutron")
    path = multivu(tmp_path / "mh.dat")
    import_files(app, win, [path], lambda fs: fs.options.update(
        {k: str(v) for k, v in MH_VALUES.items()}))
    assert win.save_as(tmp_path / "p.json")
    settle(app, win)                    # the file is read behind the window until then
    path.unlink()
    assert win.open_path(tmp_path / "p.json")
    win.show_section("set:mh")
    settle(app, win)
    assert "there is no file" in win.pages["set"].problem_.text()
    assert not win.act_run.isEnabled()


def test_observed_levels_are_drawn_without_calculated_ones(app, window):
    win = window
    win.session.set_levels("4I15/2: 0 25 60")
    win.show_section("levels")
    settle(app, win)
    diagram = win.pages["levels"].diagram
    assert len(diagram.observed) == 3 and not diagram.calculated
    assert len(diagram.canvas.getPlotItem().listDataItems()) >= 3


def test_typed_levels_are_taken_when_the_page_is_left(app, window):
    win = window
    win.show_section("levels")
    settle(app, win)
    type_levels(app, win, "4I15/2: 0 25")
    win.show_section("fit")
    settle(app, win)
    assert win.session.problem().levels == {"4I15/2": [0.0, 25.0]}


# ---------------------------------------------------------------- the look

@pytest.mark.parametrize("name", ["light", "dark"])
def test_contrast(name):
    c = theme.colours(name)
    for text, background in theme.TEXT_PAIRS:
        assert theme.contrast(c[text], c[background]) >= 4.8, (text, background)
    for edge, beside in theme.EDGE_PAIRS:                       # WCAG 1.4.11: controls, focus
        assert theme.contrast(c[edge], c[beside]) >= 3.0, (edge, beside)
    for colour in c["series"]:
        assert theme.contrast(colour, c["surface"]) >= 3.0, colour


def test_curve_colours_are_the_checked_ones():
    """The sets that were checked for colour-vision deficiency, in their order."""
    assert theme.SERIES == {
        "light": ("#0072B2", "#D55E00", "#009A86", "#A87400", "#C2417C", "#6A4CE2"),
        "dark": ("#338CED", "#E76624", "#00A888", "#D28E05", "#E24D8B", "#9887EF")}


#: calls that set a size in pixels -> the first argument that is one
_SIZE_CALLS = {"setFixedWidth": 0, "setFixedHeight": 0, "setFixedSize": 0, "setMinimumWidth": 0,
               "setMinimumHeight": 0, "setMaximumWidth": 0, "setMaximumHeight": 0,
               "setContentsMargins": 0, "setSpacing": 0, "setHorizontalSpacing": 0,
               "setVerticalSpacing": 0, "addSpacing": 0, "resize": 0, "setSizes": 0, "QSize": 0,
               "setColumnWidth": 1, "setDefaultSectionSize": 0, "setMinimumSectionSize": 0,
               "setRowMaximumHeight": 1, "setIndentation": 0, "setIconSize": 0, "setWidth": 0,
               "adjusted": 0, "drawRoundedRect": 1}


def _pixels(node):
    """The numbers written out in an argument; a factor or divisor of a size is none."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Div, ast.FloorDiv)):
        sides = [s for s in (node.left, node.right) if not isinstance(s, ast.Constant)]
        return [value for side in sides for value in _pixels(side)]
    if isinstance(node, ast.Constant):
        return [node.value] if type(node.value) in (int, float) and node.value > 1 else []
    return [v for child in ast.iter_child_nodes(node) for v in _pixels(child)]


def test_colours_and_sizes_are_in_the_theme_only():
    gui = Path(theme.__file__).parent
    for path in [*gui.glob("*.py"), gui.parent / "report.py"]:
        if path.name == "theme.py":
            continue
        source = path.read_text(encoding="utf-8")
        assert not re.findall(r"#[0-9A-Fa-f]{6}\b|(?<![\w{])\d+px\b", source), path.name
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, ast.Call):
                continue
            function = getattr(node.func, "attr", getattr(node.func, "id", ""))
            sized = node.args[_SIZE_CALLS[function]:] if function in _SIZE_CALLS else []
            sized += [k.value for k in node.keywords
                      if k.arg in ("symbolSize", "width", "spacing", "margin", "size")]
            literal = [value for argument in sized for value in _pixels(argument)]
            assert not literal, f"{path.name}:{node.lineno}: {function} {literal}"


def test_the_font_is_the_bundled_one_everywhere(app, window, tmp_path):
    win = window
    win.new_project("neutron")
    import_files(app, win, [neutron(tmp_path / "n.csv")],
                 lambda fs: fs.options.update({"T": "5", "Ei": "80", "Q": "2"}))
    go(app, win, "data")
    table = win.pages["data"].table
    go(app, win, "set:n")
    plot = win.pages["set"].plot
    fonts = {"window": win.font(), "menu": win.menuBar().actions()[0].menu().font(),
             "table": table.font(), "cell": table.item(0, 0).font(),
             "axis label": plot.top.getAxis("left").label.font(),
             "tick label": plot.top.getAxis("left").style["tickFont"],
             "nav": win.nav.font(), "tool button": win.run_button.font()}
    for where, font in fonts.items():
        found = QFontInfo(font)
        assert found.family() == theme.FAMILY, (where, found.family())
        assert found.pixelSize() >= theme.MIN_PX, (where, found.pixelSize())
    assert QFontInfo(style.font()).pixelSize() == 15                # 11.25 pt at 96 dpi
    semibold = QFontInfo(style.font("title", True))
    assert semibold.weight() == 600 and semibold.styleName().replace("-", "") == "Semibold"
    for role in ("body", "caption"):
        metrics = QFontMetricsF(style.font(role))
        assert len({metrics.horizontalAdvance(c) for c in "0123456789\u2212+"}) == 1, role


@pytest.mark.skipif(sys.platform != "win32", reason="the fonts and title bar of Windows")
def test_windows_does_not_bring_its_own_fonts_and_title_bar(tmp_path):
    """Seen on a real screen only: menus and tables in Segoe UI 9 until the theme was changed, a
    dark title bar over a light window. The offscreen platform of the other tests has neither."""
    code = """if 1:
        import sys
        from starkfield.gui import load_icu
        load_icu()
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import (QApplication, QHeaderView, QListView, QMenu, QMenuBar,
                                       QStatusBar)
        from starkfield.gui.window import MainWindow
        app = QApplication([])
        for name in ("dark", "light"):
            win = MainWindow(name, QSettings(sys.argv[1], QSettings.Format.IniFormat))
            for kind in (QMenuBar, QMenu, QHeaderView, QStatusBar, QListView):
                print(*{f"{w.font().family()} {w.font().pointSizeF()}"
                        for w in win.findChildren(kind)}, sep="\\n")
            hints = app.styleHints()
            if hasattr(hints, "setColorScheme"):
                assert hints.colorScheme().name.lower() == name
        """
    done = subprocess.run([sys.executable, "-c", code, str(tmp_path / "s.ini")], text=True,
                          capture_output=True, env=os.environ | {"QT_QPA_PLATFORM": "windows"})
    assert done.returncode == 0, done.stderr
    assert set(done.stdout.splitlines()) == {f"{theme.FAMILY} {theme.BODY_PT}"}


def test_a_long_path_does_not_widen_the_panel(app, window, monkeypatch):
    monkeypatch.setattr(state, "user_folder", lambda: "C:\\" + "a_long_folder_name" * 12)
    window.new_project("neutron")
    go(app, window, "data")
    shown = next(e for e in window.inspector.findChildren(QLineEdit)
                 if e.accessibleName() == "folder of the saved recipes")
    assert shown.text() == state.user_folder() == shown.toolTip()
    assert shown.isReadOnly() and shown.width() <= window.inspector.width()
    for label in window.inspector.findChildren(QLabel):
        assert label.mapTo(window.inspector, label.rect().topRight()).x() < window.inspector.width()


def test_names_of_the_code_are_shown_as_words(app, window, tmp_path):
    win = window
    win.new_project("neutron")
    import_files(app, win, [neutron(tmp_path / "n.csv")],
                 lambda fs: fs.options.update({"T": "5", "Ei": "80", "Q": "2"}))
    go(app, win, "set:n")
    add = next(c for c in win.inspector.findChildren(QComboBox)
               if c.accessibleName() == "add a recipe step")
    shown = {add.itemData(i): add.itemText(i) for i in range(add.count())}
    assert set(names.STEPS) == set(state.steps())                   # every step has its words
    assert shown["drop_missing"] == "Leave out rows without a value"
    add.activated.emit(add.findData("drop_missing"))
    settle(app, win)
    listing = win.inspector.findChild(QListWidget)
    last = listing.item(listing.count() - 1)
    assert last.text() == "Leave out rows without a value" and "drop_missing" in last.toolTip()
    assert win.session.steps_of("n")[-1][0] == {"step": "drop_missing"}     # the key is stored
    assert names.parameter("neutron.fwhm") == "line width (neutron)"
    assert all(len(win.items[key].data(0, Qt.ItemDataRole.UserRole + 1).split()) <= 3
               for key in win.items)


def test_themes_and_sizes(app, window):
    win = window
    for name in ("dark", "light"):
        win.set_theme(name)
        settle(app, win)
        assert win.colours["name"] == name
    assert win.minimumSizeHint().width() <= 1280 and win.minimumSizeHint().height() <= 800


def test_wide_running_text_keeps_the_measure_and_can_narrow_again(app, window):
    """A message across a wide window stays within the measure (design rule 25), and the empty
    room beside it does not keep the window wide."""
    from starkfield.gui import widgets as w

    holder = QWidget()
    box = w.column(holder, 0, 0)
    one, several = w.label(""), w.label("")
    long = "the data do not choose between the two solutions " * 8      # about 400 characters
    one.setText(long)
    several.set_messages([long, long])
    box.addWidget(one)
    box.addWidget(several)
    holder.resize(2000, 600)
    holder.show()
    settle(app, window)
    for text, messages in ((one, 1), (several, 2)):
        line = theme.LINE_HEIGHT * QFontMetricsF(text.font()).height() / 1.33
        assert text.width() == 2000
        assert text.heightForWidth(2000) / line >= messages * len(long) / (1.15 * theme.MEASURE)
        assert text.minimumSizeHint().width() < 700
    holder.resize(400, 1200)
    settle(app, window)
    assert holder.width() == 400 and one.width() == 400 and several.width() == 400
    assert one.text() == long and several.text() == f"{long}\n{long}"
    holder.close()


def _drawn(widget, area) -> float:
    """The strongest contrast of a pixel of ``area`` of the widget with the fill beside it."""
    image = widget.grab().toImage()
    fill = image.pixelColor(area.left(), area.top()).name()
    return max(theme.contrast(image.pixelColor(x, y).name(), fill)
               for x in range(area.left(), area.right() + 1)
               for y in range(area.top(), area.bottom() + 1))


@pytest.mark.parametrize("name", ["light", "dark"])
def test_every_combo_and_spin_box_shows_its_arrow(app, window, tmp_path, name):
    """Pixels where the arrow belongs: without it a choice looks like a text field."""
    win = window
    win.set_theme(name)
    win.new_project("neutron")
    import_files(app, win, [neutron(tmp_path / "n.csv")],
                 lambda fs: fs.options.update({"T": "5", "Ei": "80", "Q": "2"}))
    combos, spins, editable = 0, 0, 0
    for section in ("site", "parameters", "set:n", "fit"):
        go(app, win, section)
        for box in win.findChildren(QComboBox):
            if not box.isVisible():
                continue
            area = QRect(box.width() - theme.XL, theme.XS, theme.XL - theme.XS,
                         box.height() - 2 * theme.XS)
            assert _drawn(box, area) >= 3, (section, box.accessibleName())
            combos, editable = combos + 1, editable + box.isEditable()
        for box in win.findChildren(QSpinBox):
            if not box.isVisible():
                continue
            half = box.height() // 2
            for top in (theme.RING, half + 1):
                area = QRect(box.width() - theme.XL, top, theme.XL - theme.XS, half - theme.XS)
                assert _drawn(box, area) >= 3, (section, box.accessibleName(), top)
            spins += 1
    assert combos >= 6 and editable >= 1 and spins >= 1


@pytest.mark.parametrize("name", ["light", "dark"])
def test_placeholder_text_is_readable_as_drawn(app, window, name):
    """4.5 : 1 on the pixels: Qt may draw it paler than the colour it was given."""
    from starkfield.gui import widgets as w

    window.set_theme(name)
    holder = QWidget()
    box = w.column(holder, 0, 0)
    line = w.line("a", placeholder="HHHHHHHH")
    choice = w.combo("b", [""], editable=True)
    choice.lineEdit().setPlaceholderText("HHHHHHHH")
    spin = w.line("c", placeholder="HHHHHHHH", read_only=True)
    area_ = QPlainTextEdit()
    area_.setPlaceholderText("HHHHHHHH")
    for field in (line, choice, spin, area_):
        box.addWidget(field)
    holder.resize(300, 300)
    holder.show()
    settle(app, window)
    for field in (line, choice, spin, area_):
        inside = QRect(theme.S // 2, theme.XS, 100, min(field.height(), 30) - 2 * theme.XS)
        assert _drawn(field, inside) >= 4.5, (name, field.accessibleName())
    holder.close()


def test_scroll_bars_are_flat_and_without_arrows(app, window):
    listing = QListWidget()
    listing.addItems([str(i) for i in range(100)])
    listing.resize(200, 200)
    listing.show()
    settle(app, window)
    bar = listing.verticalScrollBar()
    option = QStyleOptionSlider()
    bar.initStyleOption(option)
    parts = {part: bar.style().subControlRect(QStyle.ComplexControl.CC_ScrollBar, option, part,
                                              bar)
             for part in (QStyle.SubControl.SC_ScrollBarAddLine,
                          QStyle.SubControl.SC_ScrollBarSubLine,
                          QStyle.SubControl.SC_ScrollBarSlider)}
    add, sub, handle = parts.values()
    assert bar.width() == theme.SCROLL and add.height() <= 0 and sub.height() <= 0
    drawn = bar.grab().toImage().pixelColor(handle.center()).name().upper()
    assert drawn == window.colours["control"]
    listing.close()


def test_value_and_error_keep_one_gap(app, window):
    from starkfield.gui import widgets as w

    table = w.table("t", ["x"], 3)
    table.setItemDelegateForColumn(0, w.Aligned(table))
    for i, text in enumerate(("391.8 \u00b1 5.9", "-495 \u00b1 18", "2.511 \u00b1 0.027 meV")):
        table.setItem(i, 0, w.cell(text))
    delegate = table.itemDelegateForColumn(0)
    metrics = QFontMetricsF(table.item(0, 0).font())
    widths = delegate._widths(table.model().index(0, 0), metrics)
    signs, errors, decimals = set(), set(), set()
    for i in range(3):
        pieces = w._pieces(table.item(i, 0).text())
        (whole, at), (_, rest), (sign, sign_at), (_, error_at) = delegate.places(pieces, widths,
                                                                                 metrics)
        decimals.add(round(at + metrics.horizontalAdvance(whole), 3))
        signs.add(round(sign_at, 3))
        errors.add(round(error_at - sign_at - metrics.horizontalAdvance(sign), 3))
    assert len(signs) == len(decimals) == 1 and errors == {0.0}


def test_data_sets_stand_close_together_in_the_list(app, window, tmp_path):
    win = window
    win.new_project("neutron")
    import_files(app, win, [neutron(tmp_path / "n.csv")],
                 lambda fs: fs.options.update({"T": "5", "Ei": "80", "Q": "2"}))
    data = win.items["data"]
    children = {win.nav.visualItemRect(data.child(i)).height() for i in range(data.childCount())}
    assert len(children) == 1
    assert max(children) <= win.nav.visualItemRect(data).height() - 2 * (theme.M - theme.XS)


def test_the_axis_keeps_its_zero(app, window, tmp_path):
    """The label of a tick at the very start of an axis."""
    win = window
    win.new_project("neutron")
    import_files(app, win, [neutron(tmp_path / "n.csv")],
                 lambda fs: fs.options.update({"T": "5", "Ei": "80", "Q": "2"}))
    go(app, win, "set:n")
    plot = win.pages["set"].plot.top
    plot.setXRange(0, 70, padding=0)
    settle(app, win)
    image = QImage(10, 10, QImage.Format.Format_ARGB32)
    painter = QPainter(image)
    texts = [text for _, _, text in plot.getAxis("bottom").generateDrawSpecs(painter)[2]]
    painter.end()
    assert "0" in texts, texts


@pytest.mark.parametrize("name", ["light", "dark"])
def test_control_edges_show_on_a_chosen_row_and_a_pressed_button(app, window, name):
    win = window
    win.set_theme(name)
    win.new_project("neutron")
    go(app, win, "parameters")
    page = win.pages["parameters"]
    row = next(i for i in range(page.table.rowCount()) if page.table.cellWidget(i, 2))
    page.table.selectRow(row)
    settle(app, win)
    box = page.table.cellWidget(row, 2)
    image = page.table.viewport().grab().toImage()
    at = box.geometry()
    y = at.center().y()
    outside = image.pixelColor(at.left() - 2, y).name()
    assert outside.upper() == win.colours["select"]
    assert theme.contrast(image.pixelColor(at.left(), y).name(), outside) >= 3
    button = page.discard
    button.show()
    button.setDown(True)
    image = button.grab().toImage()
    y = button.height() // 2
    assert theme.contrast(image.pixelColor(0, y).name(), image.pixelColor(3, y).name()) >= 3


def test_the_under_determined_statement_stands_once(app, window, tmp_path):
    win = window
    win.new_project("neutron")
    win.session.set_levels("0 25")
    assert win.save_as(tmp_path / "project.json")
    win.starts = "2"
    win.run_fit()
    settle(app, win)
    result = win.session.result
    assert not result.determined
    said = stated(state.claim(result)[1])
    shown = [label.text() for label in win.findChildren(QLabel) if label.isVisible()]
    assert sum(said in text for text in shown) == 1, shown
    assert "under-determined" in win.pages["result"].warnings.text()


def test_a_page_with_many_long_messages_scrolls_and_cuts_none(app, window, tmp_path):
    win = window
    level_fit(app, win, tmp_path)
    page = win.pages["result"]
    long = "a long warning of the fit that needs more than one line to be said " * 3
    page.warnings.set_messages([long] * 8)
    page.warnings.show()
    settle(app, win)
    assert page.warnings.height() >= page.warnings.heightForWidth(page.warnings.width())
    assert page.holder.verticalScrollBar().maximum() > 0
    assert page.tabs.height() >= page.tabs.minimumSizeHint().height()


def test_a_message_that_fits_the_measure_stays_on_one_line(app, window):
    """The padding of a banner is beside the measure, not taken from it: a sentence a little
    shorter than the measure is one line in a wide window and on a page of 1280 x 800."""
    from starkfield.gui import widgets as w

    holder = QWidget()
    box = w.column(holder, 0, 0)
    banner, short = w.label("", "banner-warn"), w.label("short", "banner-warn")
    box.addWidget(banner)
    box.addWidget(short)
    holder.resize(2000, 300)
    holder.show()
    settle(app, window)
    metrics, room = QFontMetricsF(banner.font()), style.measure(banner.font())
    text = "so"
    for word in "the data do not choose between these two solutions of the fit ".split() * 4:
        if metrics.horizontalAdvance(f"{text} {word}") > 0.97 * room:
            break
        text = f"{text} {word}"
    banner.setText(text)
    for width in (2000, 670):
        holder.resize(width, 300)
        settle(app, window)
        assert banner.heightForWidth(width) == short.heightForWidth(width), (width, text)
    holder.close()


def test_a_page_that_fits_does_not_scroll_and_the_window_stays_usable(app, window, tmp_path):
    win = window
    fitted_cut(app, win, tmp_path)                      # a result with its plot
    win.resize(1280, 800)
    settle(app, win)
    page = win.pages["result"]
    assert page.holder.verticalScrollBar().maximum() == 0
    least = win.minimumSizeHint()                       # a page never shrinks to a few lines
    assert least.height() >= theme.PAGE_MIN
    assert least.width() >= theme.NAV_MIN + theme.INSPECTOR_MIN + page.minimumSizeHint().width()
    win.resize(least)
    settle(app, win)
    for key in ("site", "parameters", "levels", "fit", "result"):
        win.show_section(key)
        settle(app, win)
        assert win.pages[key].holder.horizontalScrollBar().maximum() == 0, key


def test_the_legend_of_a_plot_takes_its_room_only_when_it_is_shown(app, window):
    x = np.linspace(0.0, 10.0, 20)
    one, two = np.zeros(20), np.repeat([2.0, 20.0], 10)

    def draw(plot, group) -> float:
        """The top of the data plot inside the canvas."""
        plot.set_data("a", {"x": x, "y": x, "group": group, "group_name": "T", "sigma": None,
                            "xlabel": "x", "ylabel": "y"}, caption="a")
        settle(app, window)
        return plot.top.sceneBoundingRect().top()

    plot, fresh = (DataPlot(window.colours, selectable=False) for _ in range(2))
    for p in (plot, fresh):
        p.resize(670, 500)
        p.show()
    named = draw(fresh, two)
    assert plot.canvas.minimumHeight() == theme.PLOT_MIN
    assert draw(plot, one) < theme.XL < named           # no band over one series
    assert draw(plot, two) == named                     # and the legend comes back whole
    high = plot.top.sceneBoundingRect().height()        # two rows of names: the canvas grows
    plot.resize(670, 500 + round(draw(plot, np.repeat(np.arange(5.0), 4)) - named))
    draw(plot, np.repeat(np.arange(5.0), 4))
    assert plot.canvas.minimumHeight() > theme.PLOT_MIN + theme.L
    assert plot.top.sceneBoundingRect().height() > 0.95 * high
    draw(plot, one)
    assert plot.canvas.minimumHeight() == theme.PLOT_MIN
    plot.close()
    fresh.close()


def test_the_import_dialog_keeps_the_fields_in_view(app, window, tmp_path):
    """The first sentence of a recipe's description; the rest on request. The file list is flat."""
    win = window
    win.new_project("neutron")
    dialog = win.import_dialog([multivu(tmp_path / "mh.dat")], run=False)
    dialog.show()
    settle(app, win, dialog)
    from starkfield.recipe import Recipe
    text = Recipe.load(dialog.files[0].recipe).description
    shown = lambda: [label.text() for label in dialog.scroll.findChildren(QLabel)]  # noqa: E731
    assert text not in shown() and text.split(". ")[0] + "." in shown()
    more = next(b for b in dialog.scroll.findChildren(QPushButton)
                if b.accessibleName() == "more about the recipe")
    more.click()
    settle(app, win, dialog)
    assert text in shown()
    dialog.list.setFocus()
    image = dialog.grab().toImage()
    edge = dialog.list.mapTo(dialog, QPoint(0, dialog.list.height() - 3))
    assert image.pixelColor(edge).name() == image.pixelColor(2, 2).name()      # no frame
    # at its smallest it fits a screen of 1280 x 720 and cuts nothing off
    dialog.resize(1, 1)
    settle(app, win, dialog)
    assert (dialog.width(), dialog.height()) == theme.DIALOG_MINIMUM
    assert theme.DIALOG_MINIMUM[0] <= 1280 and theme.DIALOG[1] <= 640
    body = dialog.scroll.widget()
    assert body.minimumSizeHint().width() <= dialog.scroll.viewport().width()
    assert dialog.rect().contains(QRect(dialog.ok.mapTo(dialog, QPoint(0, 0)), dialog.ok.size()))
    dialog.close()


def test_the_import_dialog_shows_the_mass_in_the_header(app, window, tmp_path):
    """It is named beside the fields that ask for it, and not filled in."""
    win = window
    win.new_project("magnetometry")
    path = multivu(tmp_path / "mh.dat")
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("[Data]", "INFO,30.2,SAMPLE_MASS\n[Data]"), encoding="utf-8")
    dialog, fs = read_dialog(app, win, path)
    dialog.show()
    settle(app, win, dialog)
    said = [label.text() for label in dialog.scroll.findChildren(QLabel) if "SAMPLE_MASS" in label.text()]
    assert len(said) == 1 and "SAMPLE_MASS = 30.2 (no unit stated)" in said[0]
    assert "30.2" not in fs.options.values()
    dialog.reject()


def test_every_control_has_a_name_and_takes_the_keyboard(app, window, tmp_path):
    win = window
    win.new_project("neutron")
    import_files(app, win, [multivu(tmp_path / "mh.dat")], lambda fs: fs.options.update(
        {k: str(v) for k, v in MH_VALUES.items()}))
    win.selected_parameter = "B20"
    kinds = (QAbstractButton, QComboBox, QLineEdit, QTableWidget, QTreeWidget, QListWidget,
             QPlainTextEdit, QAbstractSpinBox)
    for section in ("site", "parameters", "data", "levels", "set:mh", "fit", "result"):
        win.show_section(section)
        settle(app, win)
        for widget in win.findChildren(object):
            if not isinstance(widget, kinds) or not widget.isVisible():
                continue
            if widget.objectName().startswith("qt_") or widget.metaObject().className() in (
                    "QTableCornerButton",) or isinstance(widget.parent(),
                                                         (QComboBox, QAbstractSpinBox)):
                continue
            where = f"{section}: {widget.metaObject().className()} {widget.parent()}"
            assert widget.accessibleName(), where
            assert widget.focusPolicy() != Qt.FocusPolicy.NoFocus, where


def test_axis_settings_are_those_of_the_point_groups():
    for group in HERMANN_MAUGUIN:
        for setting in {*_SETTINGS.values(), "x", "y", "mirror", "111"}:
            if _SETTINGS.get(group) == setting:
                PointGroup(group, setting)
            else:
                with pytest.raises(ValueError):
                    PointGroup(group, setting)


def test_a_fit_of_level_energies_alone(app, window, tmp_path):
    win = window
    win.new_project("neutron")
    win.session.set_levels("0 " + " ".join(f"{e:.4f}" for e in levels()))
    for name in ("B44", "B60", "B64"):
        win.session.set_value(name, TRUTH[name])
        win.session.set_status(name, "fixed")
    win.starts = "6"
    win.run_fit()
    settle(app, win)
    result = win.session.result
    assert result is not None and win.section == "result", win.session.fit_error
    page = win.pages["result"]
    assert page.parameters.rowCount() == 2 and page.levels.rowCount() == 4       # the four levels
    assert page.information.columnCount() == 2 and page.correlations.rowCount() == 2
    for i in range(page.tabs.count()):
        page.tabs.setCurrentIndex(i)
        settle(app, win)
    assert page.diagram.calculated and page.diagram.observed
    assert win.export_report(tmp_path / "levels.html")


def test_messages_lose_their_pointers_to_python():
    from starkfield.gui.widgets import plain

    assert plain("choose between them; see .minima.") == "choose between them."
    assert plain("the same levels (re-labelled axes, see .equivalents).") == (
        "the same levels (re-labelled axes).")
    assert plain("above the column names: see meta['header']") == "above the column names"


# ---------------------------------------------------------------- nothing typed is thrown away

def test_typed_levels_are_saved_with_ctrl_s_and_on_closing(app, window, tmp_path):
    win = window
    assert win.save_as(tmp_path / "p.json")
    type_levels(app, win, "4I15/2: 0 25 60")
    assert win.isWindowModified()
    press(app, win, Qt.Key.Key_S, CTRL)
    assert saved(tmp_path, "p.json")["levels"] == {"4I15/2": [0.0, 25.0, 60.0]}
    assert win.pages["levels"].editor.toPlainText().startswith("4I15/2: 0")
    type_levels(app, win, "4I15/2: 0 26")
    win.ask = lambda: "save"
    assert win.close()
    assert saved(tmp_path, "p.json")["levels"] == {"4I15/2": [0.0, 26.0]}


def test_save_as_takes_the_typed_levels(app, window, tmp_path):
    win = window
    type_levels(app, win, "4I15/2: 0 25 60")
    assert win.save_as(tmp_path / "p.json")
    assert saved(tmp_path, "p.json")["levels"] == {"4I15/2": [0.0, 25.0, 60.0]}


def test_levels_that_cannot_be_read_stay(app, window, tmp_path):
    win, text = window, "4I15/2: 0 6O"
    assert win.save_as(tmp_path / "p.json")
    type_levels(app, win, text)
    page = win.pages["levels"]

    def kept():
        assert win.section == "levels" and page.editor.toPlainText() == text
        assert page.message.isVisible() and page.message.text() and page.discard.isVisible()
        assert not win.session.problem().levels

    go(app, win, "fit")                                             # another part
    kept()
    assert win.nav.currentItem().data(0, Qt.ItemDataRole.UserRole) == "levels"
    for action in (win.act_run.trigger, lambda: win.set_theme("dark"),
                   lambda: win.set_unit("meV")):
        action()
        settle(app, win)
        kept()
    assert not win.session.running
    press(app, win, Qt.Key.Key_S, CTRL)                             # nothing is saved
    kept()
    assert saved(tmp_path, "p.json")["levels"] == {}
    win.schedule_refresh()                                          # a refresh leaves it
    settle(app, win)
    assert page.editor.toPlainText() == text
    asked = []
    win.ask_typed = lambda: asked.append(1) or "cancel"
    assert not win.close() and asked and win.isVisible()
    page.discard.click()
    settle(app, win)
    assert page.editor.toPlainText() == "" and not page.message.isVisible()
    go(app, win, "fit")
    assert win.section == "fit"


def test_levels_typed_in_a_unit_are_stored_in_wavenumbers(app, window):
    win = window
    go(app, win, "levels")
    page = win.pages["levels"]
    page.unit.setCurrentIndex(page.unit.findData("meV"))
    page.unit.activated.emit(page.unit.currentIndex())
    settle(app, win)
    type_levels(app, win, "4I15/2: 0 10")
    page.unit.activated.emit(page.unit.findData("cm^-1"))          # taken in the old unit
    settle(app, win)
    assert win.session.problem().levels["4I15/2"] == pytest.approx([0.0, 80.6554], abs=1e-3)


@pytest.mark.parametrize("key", ["save", "run", "report"])
def test_a_value_being_typed_in_the_table_is_taken(app, window, tmp_path, key):
    win = window
    level_fit(app, win, tmp_path)
    type_cell(app, win, "B20", "123")
    if key == "save":
        press(app, win, Qt.Key.Key_S, CTRL)
        assert saved(tmp_path)["parameters"]["B20"] == 123.0
    elif key == "run":
        press(app, win, Qt.Key.Key_F5)
        assert win.session.problem().parameters["B20"] == 123.0 and win.section == "result"
        assert win.session.result is not None and not win.session.stale
    else:
        win._target_dialog = lambda *a: pytest.fail("no name is asked for an old result")
        press(app, win, Qt.Key.Key_E, CTRL)
        assert win.session.problem().parameters["B20"] == 123.0
        assert not (tmp_path / "report.html").exists()


def test_a_value_being_typed_on_the_right_is_taken(app, window, tmp_path):
    win = window
    win.new_project("neutron")
    assert win.save_as(tmp_path / "p.json")
    win.selected_parameter = "B20"
    go(app, win, "parameters")
    type_into(app, field(win, "value of B20"), "456")
    press(app, win, Qt.Key.Key_S, CTRL)
    assert saved(tmp_path, "p.json")["parameters"]["B20"] == 456.0
    type_into(app, field(win, "value of B20"), "4x")               # unreadable: all stops
    go(app, win, "fit")
    assert win.section == "parameters" and field(win, "value of B20").text() == "4x"
    press(app, win, Qt.Key.Key_S, CTRL)
    assert saved(tmp_path, "p.json")["parameters"]["B20"] == 456.0
    field(win, "value of B20").setFocus()
    press(app, win, Qt.Key.Key_Escape)                              # takes the text back
    assert float(field(win, "value of B20").text()) == 456.0
    assert not win.drafts and not win.session.dirty


def test_typed_text_of_other_fields_is_taken(app, window, tmp_path):
    win = window
    win.new_project("neutron")
    assert win.save_as(tmp_path / "p.json")
    go(app, win, "site")
    type_into(app, field(win, "citation"), "my lab book")
    press(app, win, Qt.Key.Key_S, CTRL)
    assert saved(tmp_path, "p.json")["citation"] == "my lab book"
    go(app, win, "fit")
    type_into(app, field(win, "number of starting points"), "7")
    press(app, win, Qt.Key.Key_F5)
    assert win.starts == "7"
    win.act_stop.trigger()
    settle(app, win)


# ---------------------------------------------------------------- a report never takes a file

def test_a_report_folder_never_replaces_the_project(app, window, tmp_path, monkeypatch):
    win = window
    level_fit(app, win, tmp_path)
    offered = []

    def dialog(parent, title, start, *rest, **more):
        offered.append(Path(start))
        return start, ""
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(dialog))
    before = (tmp_path / "project.json").read_bytes()
    win.export_folder_dialog()
    assert offered[-1] == tmp_path / "project_report"              # a new folder
    assert (tmp_path / "project_report" / "report.html").is_file()
    assert (tmp_path / "project.json").read_bytes() == before and not win.asked

    mark = tmp_path / "project_report" / "report.html"
    mark.write_text(mark.read_text(encoding="utf-8") + "<!-- mine -->", encoding="utf-8")
    assert not win.export_report(tmp_path / "project_report")      # asked first, and said no
    assert win.asked and mark.read_text(encoding="utf-8").endswith("<!-- mine -->")
    win.confirm = lambda text: True
    assert win.export_report(tmp_path / "project_report")
    assert not mark.read_text(encoding="utf-8").endswith("<!-- mine -->")

    win.session.set_value("B20", 111.0)
    assert win.save()
    before = (tmp_path / "project.json").read_bytes()
    assert not win.export_report(tmp_path / "project_report")      # the result is old now
    assert not win.act_report.isEnabled() and not win.act_folder.isEnabled()
    win.run_fit()
    settle(app, win)
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "notes.txt").write_text("keep")
    for target in (tmp_path, tmp_path / "other"):                  # holds the project; is in use
        assert not win.export_report(target)
        assert win.page.message.isVisible()
    assert (tmp_path / "project.json").read_bytes() == before
    assert sorted(p.name for p in (tmp_path / "other").iterdir()) == ["notes.txt"]


# ---------------------------------------------------------------- changed data

def lowest_column(table) -> int:
    """The column of the lowest levels; the ground g values may follow it."""
    return next(j for j in range(table.columnCount())
                if table.horizontalHeaderItem(j).text().startswith("Lowest levels"))


def data_tab(page) -> int:
    """The tab "Data and fit": "Solutions" stands before it, hidden where there are none."""
    return next(i for i in range(page.tabs.count()) if page.tabs.tabText(i) == "Data and fit")


def fitted_cut(app, win, folder):
    """A neutron cut, fitted with B20 free, saved as project.json."""
    win.new_project("neutron")
    path = neutron(folder / "cut.csv")
    import_files(app, win, [path], lambda fs: fs.options.update({"T": "5", "Ei": "80", "Q": "2"}))
    for name in ("B40", "B44", "B60", "B64"):
        win.session.set_value(name, TRUTH[name])
        win.session.set_status(name, "fixed")
    win.session.set_value("B20", 390.0)
    win.starts, win.method = "1", "lm"
    assert win.save_as(folder / "project.json")
    win.run_fit()
    settle(app, win)
    assert win.session.result is not None, win.session.fit_error
    return path


@pytest.mark.parametrize("change", ["shorter", "scaled", "longer"])
def test_a_changed_data_file_makes_the_result_old(app, window, tmp_path, change):
    win = window
    path = fitted_cut(app, win, tmp_path)
    go(app, win, "set:cut")
    assert win.pages["set"].plot.fit is not None and not win.session.stale
    lines = path.read_text(encoding="utf-8").splitlines()
    if change == "shorter":
        lines = lines[:80]
    elif change == "longer":
        lines += [f"{75 + 0.2 * i},0.1,0.01" for i in range(20)]        # still below Ei
    else:
        lines[1:] = [f"{e},{3 * float(y)},{s}" for e, y, s in
                     (line.split(",") for line in lines[1:])]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    go(app, win, "site")
    go(app, win, "set:cut")
    plot = win.pages["set"].plot
    assert plot.fit is None and "with the fit" not in plot.caption.text()
    assert len(plot.series["x"]) == len(lines) - 1
    assert win.session.stale and "out of date" in win.session.status()["result"][1]
    go(app, win, "result")
    page = win.pages["result"]
    assert "Out of date" in page.warnings.text() and "cut.csv" in page.warnings.text()
    page.tabs.setCurrentIndex(data_tab(page))
    settle(app, win)
    assert page.plot.fit is None and len(page.plot.series["x"]) == len(lines) - 1
    assert not win.act_report.isEnabled() and not win.export_report(tmp_path / "r.html")
    assert not (tmp_path / "r.html").exists()


def test_the_residuals_are_data_minus_fit(app, window, tmp_path):
    win = window
    fitted_cut(app, win, tmp_path)
    go(app, win, "set:cut")
    plot = win.pages["set"].plot
    y, sigma, model = plot.series["y"], plot.fit["sigma"], win.session.result.curves()["cut"]
    assert plot.fit["residual"] == pytest.approx((y - model["calculated"]) / sigma)
    points = [item for item in plot.bottom.listDataItems()][0].getData()[1]
    assert np.sort(points) == pytest.approx(np.sort(plot.fit["residual"]))


def test_a_result_belongs_to_the_project_that_was_fitted(app, window, tmp_path):
    win = window
    level_fit(app, win, tmp_path)
    win.run_fit()
    assert win.session.running
    win.session.set_value("B20", 5.0)                              # while the fit runs
    settle(app, win)
    assert win.session.result is not None and win.session.stale
    assert win.session.result_problem.to_dict()["parameters"]["B20"] != 5.0


# ---------------------------------------------------------------- other units and conventions

def choose(app, win, unit="cm^-1", convention="starkfield"):
    win.set_unit(unit)
    win.set_convention(convention)
    settle(app, win)


def cells(table, row):
    return [getattr(table.item(row, j), "text", lambda: "")() for j in range(table.columnCount())]


def rows_by_name(table):
    return {table.item(i, 0).text(): cells(table, i) for i in range(table.rowCount())}


def test_values_typed_in_another_unit_and_convention(app, window):
    win = window
    win.new_project("neutron")
    factor = state.shown_as(win.session.problem(), "B20", "stevens", "meV").factor
    assert factor != pytest.approx(1.0, rel=0.1)
    choose(app, win, "meV", "stevens")
    type_cell(app, win, "B20", "2")
    press(app, win, Qt.Key.Key_Return)
    assert win.session.problem().parameters["B20"] == pytest.approx(2 / factor)
    type_cell(app, win, "B20", "-3 3", column=3)
    press(app, win, Qt.Key.Key_Return)
    bounds = sorted(win.session.problem().bounds["B20"])
    assert bounds == pytest.approx(sorted([-3 / factor, 3 / factor]))
    win.selected_parameter = "B20"
    go(app, win, "site")
    go(app, win, "parameters")
    assert float(field(win, "value of B20").text()) == pytest.approx(2.0)
    type_into(app, field(win, "lower bound of B20"), "-1")
    type_into(app, field(win, "upper bound of B20"), "5")
    press(app, win, Qt.Key.Key_Return)
    bounds = sorted(win.session.problem().bounds["B20"])
    assert bounds == pytest.approx(sorted([-1 / factor, 5 / factor]))


def test_ties_of_a_point_group_follow_the_convention(app, window):
    win = window
    win.new_project("neutron")
    win.session.set_site(group="Oh")
    win.session.set_value("B40", 14.0)
    choose(app, win, "meV", "stevens")
    go(app, win, "parameters")
    page = win.pages["parameters"]
    rows = rows_by_name(page.table)
    assert "5 B40" in " ".join(rows["B44"]) and "-21 B60" in " ".join(rows["B64"])


def test_no_number_where_a_convention_has_none(app, window):
    win = window
    win.session.set_site(ion="Sm3+", basis="multiplet", free_ion=None)
    win.session.set_value("B60", 80.0)
    choose(app, win, "meV", "stevens")
    win.selected_parameter = "B60"
    go(app, win, "parameters")
    page = win.pages["parameters"]
    row = cells(page.table, page.names.index("B60"))
    assert row[1] == "-" and not any("80" in text for text in row)
    assert page.missing.isVisible()
    with pytest.raises(AssertionError):
        field(win, "value of B60")
    win.session.set_site(ion="Gd3+")                               # no Stevens operators at all
    settle(app, win)
    assert win.convention == "starkfield"
    assert not page.convention.model().item(page.convention.findData("stevens")).isEnabled()
    go(app, win, "site")
    go(app, win, "parameters")


@pytest.mark.parametrize("convention", ["starkfield", "stevens"])
def test_the_result_in_another_unit(app, window, tmp_path, convention):
    win = window
    result = level_fit(app, win, tmp_path)
    problem = win.session.result_problem
    choose(app, win, "meV", convention)
    page = win.pages["result"]
    assert "meV" in page.parameters.horizontalHeaderItem(1).text()
    assert convention in page.under.text()
    factors = [state.shown_as(problem, n, convention, "meV").factor for n in result.free]
    for i, (name, factor) in enumerate(zip(result.free, factors)):
        value, error = cells(page.parameters, i)[1].split(" \u00b1 ")
        assert float(value) == pytest.approx(result.values[name] * factor,
                                             abs=abs(result.errors[name] * factor))
        assert float(error) == pytest.approx(abs(result.errors[name] * factor), rel=0.06)
        alone = float(page.information.item(i, 1).text())
        assert alone == pytest.approx(abs(result.errors[name] * factor), rel=0.06)
    sign = np.sign(factors[0] * factors[1])
    assert float(page.correlations.item(0, 2).text()) == pytest.approx(
        sign * result.correlations[0, 1], abs=0.006)
    win.session.set_site(ion="Er3+")                               # the old result keeps its ion
    settle(app, win)
    assert float(cells(page.parameters, 0)[1].split(" \u00b1 ")[0]) == pytest.approx(
        result.values[result.free[0]] * factors[0], abs=abs(result.errors[result.free[0]]
                                                              * factors[0]))
    assert "Out of date" in page.warnings.text()


def test_other_solutions_are_listed_and_can_start_the_next_fit(app, window, tmp_path):
    win = window
    level_project(app, win, tmp_path, [0, 90])
    result = win.session.result
    page = win.pages["result"]
    other = result.solutions[1]["params"]["B20"]
    assert other != pytest.approx(result.solutions[0]["params"]["B20"])
    choose(app, win, "meV")
    assert page.others == 1 and page.tabs.isTabVisible(page.others)        # second when several
    assert page.minima.rowCount() == min(state.FEW, len(result.solutions)) > 1
    factor = state.unit_factor("cm^-1", "meV")
    assert float(page.minima.item(1, 2).text()) == pytest.approx(other * factor, rel=1e-4)
    assert page.minima.item(1, lowest_column(page.minima)).text().startswith("0, ")
    page.tabs.setCurrentIndex(page.others)
    page.minima.selectRow(1)
    page.minima.setCurrentCell(1, 0)
    page.use.click()
    settle(app, win)
    assert win.session.problem().parameters["B20"] == pytest.approx(other)
    assert not page.use.isEnabled()                                # the result is old now


# ---------------------------------------------------------------- import

def neutron_map(path):
    """A cut saved as a map: |Q| 1.8 ... 2.4 1/angstrom and energy transfer."""
    rows = [f"{Q},{E:.1f},{1 + np.exp(-(E - 30) ** 2 / 4):.5f},0.05"
            for Q in (1.8, 2.0, 2.2, 2.4) for E in np.arange(20.0, 40.0, 0.5)]
    path.write_text("\n".join(["Q (1/angstrom),E (meV),I,dI", *rows]) + "\n", encoding="utf-8")
    return path


def test_return_goes_on_and_ctrl_return_imports(app, window, tmp_path):
    win = window
    win.new_project("neutron")
    dialog = win.import_dialog([neutron(tmp_path / "cut.csv")], run=False)
    dialog.show()
    dialog.activateWindow()
    wait(app, lambda: not dialog.tasks.busy)
    settle(app, win, dialog)
    assert "needs: Temperature" in dialog.list.item(0).text()
    edit = next(e for e in dialog.findChildren(QLineEdit)
                if e.accessibleName() == "Temperature (K)")
    edit.setFocus()
    QTest.keyClicks(edit, "5")
    QTest.keyClick(edit, Qt.Key.Key_Return)
    settle(app, win, dialog)
    assert dialog.isVisible() and not win.session.names and not dialog.tasks.busy
    assert QApplication.focusWidget() is not edit
    assert "needs: Temperature" not in dialog.list.item(0).text()
    dialog.files[0].options.update({"Ei": "80", "Q": "2"})
    QTest.keyClick(QApplication.focusWidget(), Qt.Key.Key_Return, CTRL)
    settle(app, win, dialog)
    assert win.session.names == ["cut"]


def test_a_map_is_cut_and_not_pooled(app, window, tmp_path):
    win = window
    win.new_project("neutron")
    path = neutron_map(tmp_path / "map.csv")

    def fill(fs):
        assert {"Q_min", "Q_max", "E_step"} <= {o.key for o in needed(fs) if o.required}
        assert "Q" not in [o.key for o in needed(fs)]
        fs.options.update({"T": "5", "Ei": "80", "Q_min": "1.9", "Q_max": "2.3", "E_step": "1"})
    dialog = import_files(app, win, [path], fill)
    assert dialog.imported == ["map"], [f.error for f in dialog.files]
    data = win.session.load("map").data
    assert 19 <= len(data) <= 21                       # one spectrum of 20 meV in steps of 1
    assert [s["step"] for s, _ in win.session.steps_of("map")] == ["crop", "rebin"]


# ---------------------------------------------------------------- smaller promises

def test_undo_survives_saving_and_saving_elsewhere(app, window, tmp_path):
    win = window
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    win.new_project("neutron")
    assert win.save_as(tmp_path / "a" / "p.json")
    import_files(app, win, [multivu(tmp_path / "a" / "mh.dat")], lambda fs: fs.options.update(
        {k: str(v) for k, v in MH_VALUES.items()}))
    win.session.set_value("B20", 1.0)
    assert win.save_as(tmp_path / "b" / "q.json")
    assert win.act_undo.isEnabled() and not win.session.dirty
    assert saved(tmp_path / "b", "q.json")["data"][0]["file"] == "../a/mh.dat"
    win.undo()
    settle(app, win)
    assert win.session.problem().parameters.get("B20") is None
    assert win.session.entry("mh")["file"] == "../a/mh.dat" and not win.session.load("mh").error


def test_a_new_project_has_a_fresh_fit_page(app, window):
    win = window
    win.session.set_levels("4I15/2: 0 25 60 110 200 280 310 360")
    win.starts = "5000"
    win.run_fit()
    settle_for = time.time() + 1.0
    wait(app, lambda: time.time() > settle_for)
    win.act_stop.trigger()
    settle(app, win)
    win.new_project("neutron")
    go(app, win, "fit")
    assert "Stopped" not in win.pages["fit"].state_.text()


def test_a_plot_that_cannot_be_written_says_so(app, window, tmp_path, monkeypatch):
    win = window
    import_files(app, win, [multivu(tmp_path / "mh.dat")], lambda fs: fs.options.update(
        {k: str(v) for k, v in MH_VALUES.items()}))
    go(app, win, "set:mh")
    plot = win.pages["set"].plot
    for kind in ("csv", "svg", "png"):
        target = tmp_path / "no such folder" / f"x.{kind}"
        monkeypatch.setattr(QFileDialog, "getSaveFileName",
                            staticmethod(lambda *a, t=target: (str(t), "")))
        win.pages["set"].show_message("")
        plot.export_dialog(kind)
        app.processEvents()
        assert "was not written" in win.pages["set"].message.text(), kind


def test_the_keyboard_goes_round_in_order(app, window, tmp_path):
    win = window
    import_files(app, win, [multivu(tmp_path / "mh.dat")], lambda fs: fs.options.update(
        {k: str(v) for k, v in MH_VALUES.items()}))
    for section in ("site", "parameters", "set:mh", "fit"):
        go(app, win, section)
        win.nav.setFocus()
        seen, unnamed = [], []
        for _ in range(200):
            press(app, win, Qt.Key.Key_Tab)
            focus = QApplication.focusWidget()
            if focus is win.nav:
                break
            if focus.objectName().startswith("qt_"):
                continue
            seen.append(focus.parent() is win.tools)
            if not (focus.accessibleName() or getattr(focus, "text", lambda: "")()):
                unnamed.append(f"{focus.metaObject().className()} of {focus.parent()}")
        else:
            raise AssertionError(f"{section}: Tab does not come round")
        assert not unnamed, (section, unnamed)
        assert any(seen) and seen == sorted(seen), (section, seen)      # the tool bar comes last


def test_typed_text_of_a_step_a_tie_and_the_ion_is_taken(app, window, tmp_path):
    win = window
    win.new_project("neutron")
    import_files(app, win, [neutron(tmp_path / "cut.csv")],
                 lambda fs: fs.options.update({"T": "5", "Ei": "80", "Q": "2"}))
    assert win.save_as(tmp_path / "p.json")
    go(app, win, "set:cut")
    add = next(c for c in win.inspector.findChildren(QComboBox)
               if c.accessibleName() == "add a recipe step")
    add.activated.emit(add.findData("crop"))
    settle(app, win)
    type_into(app, field(win, "low of step crop"), "30")
    column = next(c for c in win.inspector.findChildren(QComboBox)
                  if c.accessibleName() == "column of step crop")
    type_into(app, column.lineEdit(), "@energy")
    type_into(app, field(win, "high of step crop"), "60")
    press(app, win, Qt.Key.Key_S, CTRL)
    step = saved(tmp_path, "p.json")["data"][0]["recipe"]["steps"][-1]
    assert step == {"step": "crop", "column": "@energy", "low": 30, "high": 60}
    win.session.set_site(group="Oh")
    win.session.set_value("B40", 3.0)
    win.selected_parameter = "B60"
    go(app, win, "site")
    go(app, win, "parameters")
    type_into(app, field(win, "tie of B60"), "0.5 B40")
    press(app, win, Qt.Key.Key_S, CTRL)
    assert saved(tmp_path, "p.json")["ties"] == {"B60": {"B40": 0.5}}
    go(app, win, "site")
    ion = next(c for c in win.inspector.findChildren(QComboBox) if c.accessibleName() == "ion")
    type_into(app, ion.lineEdit(), "Er3+")
    press(app, win, Qt.Key.Key_S, CTRL)
    assert saved(tmp_path, "p.json")["ion"] == "Er3+"


# ---------------------------------------------------------------- the cell editor

def editor_of_the_table():
    editor = QApplication.focusWidget()
    assert isinstance(editor, QLineEdit) and "in the table" in editor.accessibleName(), editor
    return editor


@pytest.mark.parametrize("action", ["save", "run", "page", "close"])
@pytest.mark.parametrize("column, typed", [(1, "-90"), (3, "-5 5")])
def test_escape_in_a_cell_drops_what_was_typed(app, window, tmp_path, column, typed, action):
    win = window
    win.new_project("neutron")                      # Yb3+ with two free values: a fast fit
    for name in ("B44", "B60", "B64"):
        win.session.set_value(name, TRUTH[name])
        win.session.set_status(name, "fixed")
    win.session.set_value("B20", 1.0)
    win.starts = "1"
    win.session.set_levels("0 " + " ".join(f"{e:.4f}" for e in levels()))
    assert win.save_as(tmp_path / "p.json")
    type_cell(app, win, "B20", typed, column)
    press(app, win, Qt.Key.Key_Escape)
    settle(app, win)
    assert not win.isWindowModified() and not win.session.dirty
    if action == "save":
        press(app, win, Qt.Key.Key_S, CTRL)
    elif action == "run":
        press(app, win, Qt.Key.Key_F5)
    elif action == "page":
        go(app, win, "site")
    else:
        win.ask = lambda: "save"
        win.close()
    problem = win.session.problem()
    assert problem.parameters["B20"] == 1.0 and "B20" not in problem.bounds
    assert not win.session.dirty
    win.session.stop_fit()


@pytest.mark.parametrize("column, first, rest, wanted", [(1, "-90", "0", -900.0),
                                                         (3, "-5 5", "0", (-5.0, 50.0))])
def test_a_refresh_does_not_disturb_the_cell_being_typed(app, window, column, first, rest,
                                                         wanted):
    win = window
    type_cell(app, win, "B20", first, column)
    win.schedule_refresh()
    settle(app, win)
    QTest.keyClicks(editor_of_the_table(), rest)
    press(app, win, Qt.Key.Key_Return)
    settle(app, win)
    problem = win.session.problem()
    got = problem.parameters["B20"] if column == 1 else tuple(problem.bounds["B20"])
    assert got == wanted


def test_a_fit_that_ends_while_a_cell_is_typed_leaves_it(app, window, tmp_path):
    win = window
    level_fit(app, win, tmp_path)
    go(app, win, "parameters")
    win.run_fit()
    win.show_section("parameters")                    # no settle: that would wait for the fit
    app.processEvents()
    type_cell(app, win, "B40", "-9")
    editor = editor_of_the_table()
    assert win.session.running
    wait(app, lambda: not win.session.running)
    settle(app, win)
    assert editor_of_the_table() is editor and editor.text() == "-9"
    QTest.keyClicks(editor, "0")
    press(app, win, Qt.Key.Key_Return)
    settle(app, win)
    assert win.session.problem().parameters["B40"] == -90.0
    assert "old" in " ".join(cells(win.pages["parameters"].table,
                                   win.pages["parameters"].names.index("B40")))


def test_unreadable_text_in_a_cell_stops_the_action(app, window, tmp_path):
    win = window
    win.session.set_levels("0 25 60 110")
    assert win.save_as(tmp_path / "p.json")
    before = (tmp_path / "p.json").read_bytes()
    type_cell(app, win, "B20", "twelve")
    for key, held in ((Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier),
                      (Qt.Key.Key_S, CTRL), (Qt.Key.Key_F5, Qt.KeyboardModifier.NoModifier)):
        press(app, win, key, held)
        settle(app, win)
        assert editor_of_the_table().text() == "twelve", key
        assert "is not a number" in win.pages["parameters"].message.text()
    assert (tmp_path / "p.json").read_bytes() == before and not win.session.running
    go(app, win, "site")
    assert win.section == "parameters"
    win.ask_typed = lambda: "cancel"
    assert not win.close()
    QTest.mouseClick(win.pages["parameters"].cells.editor, Qt.MouseButton.LeftButton)   # back in it
    press(app, win, Qt.Key.Key_Escape)
    settle(app, win)
    assert not win.isWindowModified()
    go(app, win, "site")
    assert win.section == "site"


def test_many_close_solutions_do_not_refresh_without_end(app, window, tmp_path, monkeypatch):
    win = window
    result = level_fit(app, win, tmp_path)
    go(app, win, "site")
    best = result.solutions[0]
    result.state, result.state_text = "several", "fifty solutions fit."
    result.solutions = [{**best, "params": {n: v * (1 - 0.01 * i) for n, v in best["params"].items()},
                         "x": best["x"] * (1 - 0.01 * i), "chi2": result.chi2 + 0.05 * i}
                        for i in range(50)]
    seen = []
    refresh = type(win).refresh
    monkeypatch.setattr(type(win), "refresh", lambda self: (seen.append(1), refresh(self))[1])
    go(app, win, "result")
    wait(app, lambda: not win.tasks.busy and not win._scheduled, seconds=30)
    page = win.pages["result"]
    page.tabs.setCurrentIndex(page.tabs.count() - 1)
    page.report.selectAll()
    bar = page.report.verticalScrollBar()
    bar.setValue(bar.maximum() // 2)
    place = bar.value()
    for _ in range(100):
        app.processEvents()
        time.sleep(0.01)
    assert len(seen) <= 4, len(seen)
    assert bar.value() == place and page.report.textCursor().hasSelection()
    win.schedule_refresh()
    settle(app, win)
    assert bar.value() == place and page.report.textCursor().hasSelection()
    table = page.minima
    assert table.rowCount() == state.FEW == 5 and "50 solutions" in page.alike.text()
    assert page.count.text() == "5 of 50 shown" and page.more.text() == "Show all 50"
    page.more.click()
    settle(app, win)
    assert table.rowCount() == 50 and page.count.text() == "50 of 50 shown"
    chi2 = [float(table.item(i, 1).text()) for i in range(50)]
    assert chi2 == sorted(chi2) and table.item(49, lowest_column(table)).text()[0] == "0"


def test_the_readers_are_loaded_before_any_thread_reads(tmp_path):
    """Their first load from two threads at once left one with no readers: a file was then read
    by the wrong one. It needs a new interpreter."""
    code = ("import sys\n"
            "from starkfield.gui import load_icu\n"
            "load_icu()\n"
            "from PySide6.QtCore import QSettings\n"
            "from PySide6.QtWidgets import QApplication\n"
            "from starkfield.gui.window import MainWindow\n"
            "app = QApplication([])\n"
            "MainWindow('light', QSettings(sys.argv[1], QSettings.Format.IniFormat))\n"
            "assert 'starkfield.readers.magnetic' in sys.modules\n")
    done = subprocess.run([sys.executable, "-c", code, str(tmp_path / "s.ini")],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]


def test_all_points_are_in_view_when_a_plot_gets_a_fit(app):
    """From a set without a fit to one with a fit, before the residuals are laid out."""
    colours = theme.colours("light")
    plot = DataPlot(colours)
    plot.resize(670, 450)
    plot.show()

    def series(low, high, n):
        x = np.linspace(low, high, n)
        return {"x": x, "y": np.exp(-((x - 36) / 2) ** 2), "sigma": np.full(n, 0.01),
                "group": np.zeros(n), "group_name": "", "xlabel": "energy transfer (meV)",
                "ylabel": "intensity"}

    plot.set_data("first", series(0.35, 7, 40))
    for _ in range(20):
        app.processEvents()
    data = series(5.0, 74.6, 175)
    plot.set_data("second", data, {"calculated": data["y"], "sigma": data["sigma"],
                                   "residual": np.linspace(-2, 2, 175)})
    for _ in range(20):
        app.processEvents()
    for view in (plot.top, plot.bottom):
        low, high = view.viewRange()[0]
        assert low <= 5.0 and high >= 74.6 and high - low < 1.2 * 69.6, (low, high)
    low, high = plot.bottom.viewRange()[1]
    assert low <= -2 and high >= 2
    plot.close()


def test_messages_of_the_fit_use_words_for_names_of_the_code():
    from starkfield.gui.widgets import symbols
    said = symbols("chi2 = 4 (dof 2); method 'multistart'; neutron.fwhm; file neutron.csv")
    assert said == ('\u03c7\u00b2 = 4 (degrees of freedom 2); method "Multiple starts"; '
                    "line width (neutron); file neutron.csv")
    assert names.parameter("zeta") == "\u03b6" and names.parameter("B20") == "B20"


# ---------------------------------------------------------------- what a result claims

def words(widget) -> str:
    """All text of the labels and tables that are on screen inside ``widget``."""
    out = [label.text() for label in widget.findChildren(QLabel) if label.isVisibleTo(widget)]
    out += [t.item(i, j).text() for t in widget.findChildren(QTableWidget) if t.isVisibleTo(widget)
            for i in range(t.rowCount()) for j in range(t.columnCount()) if t.item(i, j)]
    return "\n".join(out)


def stated(said: str) -> str:
    return names.minus(names.symbols(names.plain(said[:1].upper() + said[1:])))


def show_result(app, win, result):
    """Put a result of a fit of the same project in the place of the one of the window."""
    win.session.result = result
    win.refresh()
    settle(app, win)


def level_project(app, win, folder, observed):
    """B20 alone against level energies; the fit of the window is one of levels alone."""
    win.new_project("neutron")
    win.session.set_levels(" ".join(f"{e:g}" for e in observed))
    for name in ("B40", "B44", "B60", "B64"):
        win.session.set_value(name, 0.0)
        win.session.set_status(name, "fixed")
    win.starts = "4"
    assert win.save_as(folder / "project.json")
    win.run_fit()
    settle(app, win)
    assert win.session.result is not None, win.session.fit_error


CLAIMS = {"several": ("Yb3+", [0, 90], ["B20"]), "single": ("Yb3+", [0, 60, 180, 360], ["B20"]),
          "open": ("Yb3+", [0, 90], ["B20", "B40"]),
          "failed": ("Er3+", [0, 100, 105, 110, 115, 120, 125, 130], ["B20"])}


@pytest.mark.parametrize("kind", list(CLAIMS))
def test_the_page_says_first_what_the_result_claims(app, window, tmp_path, kind):
    """A real fit of levels as a data set, for each state: no text of the page or of the panel
    beside it says otherwise."""
    win = window
    level_project(app, win, tmp_path, [0, 90])          # a result of the window to stand on
    ion, observed, free = CLAIMS[kind]
    problem = parse_problem(json.dumps({"ion": ion, "group": "D3d", "basis": "multiplet",
                                        "parameters": {"B20": 1.0}, "levels": observed,
                                        "free": free}))
    result = problem.data_fit().fit(start=problem.start() or None, seed=1)
    assert result.state == kind, result.state_text
    win.session.result_problem = problem
    show_result(app, win, result)
    page = win.pages["result"]
    assert page.claim.isVisibleTo(page) and page.claim.text() == stated(result.state_text)
    assert page.claim.property("icon") == state.tone(result)[1]
    assert page.layout_.indexOf(page.claim) < page.layout_.indexOf(page.warnings)
    assert page.warnings.text().lower().count(result.state_text[:40].lower()) == 0
    said = (words(page) + words(win.inspector)).lower()
    assert ("all determined" in said) == (kind == "single")
    values = [cells(page.parameters, i)[1] for i in range(page.parameters.rowCount())]
    errors = [np.isfinite(result.errors[n]) for n in result.free]
    assert ["\u00b1" in v for v in values] == errors
    if kind == "failed":
        assert not any(errors) and "no acceptable fit" in said
        assert not page.tabs.isTabVisible(page.correlated)
        assert not page.tabs.isTabVisible(page.informations)
    assert page.tabs.isTabVisible(page.others) == (kind == "several")
    assert page.which.isVisibleTo(page) == (kind == "several")
    listed = [win.nav.topLevelItem(i).data(0, Qt.ItemDataRole.UserRole + 1)      # the short words
              for i in range(win.nav.topLevelItemCount())]
    short = {"several": "several solutions", "failed": "no acceptable fit",
             "open": "not all determined"}
    if kind in short:
        assert short[kind] in listed


@pytest.mark.parametrize("kind, icon, short", [("local", "point", "one start only"),
                                               ("later", "", "see the result")])
def test_a_state_of_one_start_and_an_unknown_one(app, window, tmp_path, kind, icon, short):
    """With a stub state on a real result: the sentence first, errors as they are."""
    win = window
    level_project(app, win, tmp_path, [0, 90])
    result = win.session.result_problem.data_fit().fit(seed=1)
    result.state, result.state_text = kind, "the errors hold around this solution only."
    result.solutions = result.solutions[:1]
    show_result(app, win, result)
    page = win.pages["result"]
    assert page.claim.text() == stated(result.state_text)
    assert page.claim.property("icon") == icon and not page.claim.grab().isNull()
    assert "\u00b1" in cells(page.parameters, 0)[1]
    assert "all determined" not in (words(page) + words(win.inspector)).lower()
    assert not page.tabs.isTabVisible(page.others) and not page.which.isVisibleTo(page)
    assert short in [win.nav.topLevelItem(i).data(0, Qt.ItemDataRole.UserRole + 1)
                     for i in range(win.nav.topLevelItemCount())]


def test_a_chosen_solution_is_shown_and_marked_as_not_the_best(app, window, tmp_path):
    win = window
    level_project(app, win, tmp_path, [0, 90])
    result = win.session.result_problem.data_fit().fit(seed=1)
    show_result(app, win, result)
    page = win.pages["result"]
    total = len(result.solutions)
    assert total > state.FEW == page.minima.rowCount() and page.count.text() == f"5 of {total} shown"
    headers = [page.minima.horizontalHeaderItem(j).text() for j in range(page.minima.columnCount())]
    assert "distance" not in headers and "z" not in headers                # no misfit here
    banner = page.claim.text()
    page.tabs.setCurrentIndex(page.others)
    page.minima.selectRow(1)
    wait(app, lambda: page.viewed == 1)
    settle(app, win)
    value = float(cells(page.parameters, 0)[1].split(" \u00b1 ")[0])
    assert value == pytest.approx(result.solutions[1]["params"]["B20"], rel=1e-3)
    equal = abs(result.solutions[1]["distance"]) <= state.SAME
    mark = "fits equally well" if equal else "not the best"
    assert ("fits as well as solution 1" if equal else mark) in page.choose_line.text()
    assert mark in page.under.text()
    assert "Reports and scripts always show solution 1." in page.choose_line.text()
    assert page.choose.currentData() == 1 and "solution 2" in page.diagram.note.text()
    of_it = state.claim(result.solution(1))[1]
    assert page.claim.text() == stated(of_it) != banner                  # of the shown one
    assert not equal or "worse by" not in page.claim.text()
    assert win.session.result is result                                  # reports: the best
    page.choose.activated.emit(0)
    settle(app, win)
    assert page.viewed == 0 and mark not in page.under.text()
    assert page.claim.text() == banner
    page.choose.activated.emit(total - 1)          # one that was not listed: all are then
    wait(app, lambda: page.viewed == total - 1)
    settle(app, win)
    assert page.minima.rowCount() == total and page.minima.currentRow() == total - 1
    page.more.click()                              # back to the first few, and to the best
    settle(app, win)
    assert page.minima.rowCount() == state.FEW and page.viewed == 0
    result.misfit = {"levels": 2.0}                # with a misfit: how far off the others are
    win.refresh()
    settle(app, win)
    headers = [page.minima.horizontalHeaderItem(j).text() for j in range(page.minima.columnCount())]
    assert headers[2:4] == ["distance", "z"]
    assert "misfit factor" in page.minima.horizontalHeaderItem(2).toolTip()
    assert cells(page.minima, 0)[2:4] == ["-", "-"] and cells(page.minima, 1)[2] != "-"


def test_a_misfit_is_said_under_the_parameters(app, window, tmp_path):
    win = window
    fitted_cut(app, win, tmp_path)
    page = win.pages["result"]
    plain = win.session.result
    assert not plain.misfit and not page.misfit.isVisibleTo(page) and page.parameters.isColumnHidden(3)
    win.session.set_value("B44", 1.02 * TRUTH["B44"])                 # the model misses the data
    win.run_fit()
    settle(app, win)
    result = win.session.result
    assert result.misfit and result.state != "failed", (result.state, result.state_text)
    (name, factor), = result.misfit.items()
    assert f"'{name}'" in page.misfit.text() and f"{factor:.3g}" in page.misfit.text()
    assert not page.parameters.isColumnHidden(3)             # read without a mouse
    assert page.parameters.horizontalHeaderItem(3).text() == "Error without enlargement"
    assert page.parameters.item(0, 3).text().startswith("\u00b1 ")
    assert page.claim.property("icon") == state.tone(result)[1]
    assert win.session.status()["result"][0] == "warn"


def test_the_curve_is_a_smooth_line_once_it_is_computed(app, window, tmp_path):
    win = window
    fitted_cut(app, win, tmp_path)
    page = win.pages["result"]
    items = {item.name(): item for item in page.plot.top.listDataItems() if item.name()}
    assert "fit" in items and "fit at the data points" not in items
    name = page.choice.currentData()
    assert len(items["fit"].getData()[0]) > 3 * len(win.session.result.curves()[name]["observed"])
    assert page.tabs.isTabVisible(page.assumed) and "form factor" in page.notes.text()
    assert "form factor" not in page.warnings.text()


def test_correlations_have_no_minus_zero(app, window, tmp_path):
    win = window
    result = level_fit(app, win, tmp_path)
    covariance = np.diag(np.diag(result.covariance))
    covariance[0, 1] = covariance[1, 0] = -1e-4 * np.sqrt(covariance[0, 0] * covariance[1, 1])
    result.covariance = covariance
    show_result(app, win, result)
    assert win.pages["result"].correlations.item(0, 2).text() == "0.00"


def test_a_project_of_the_first_version_opens_and_fits(app, window, tmp_path):
    """As 1.0 wrote it: levels and parameters, no data sets."""
    old = {"version": 1, "ion": "Yb3+", "group": "D2d", "basis": "multiplet",
           "parameters": {"B20": 300.0, "B40": TRUTH["B40"], "B44": TRUTH["B44"],
                          "B60": TRUTH["B60"], "B64": TRUTH["B64"]},
           "free": ["B20"], "levels": [0, *levels()]}
    (tmp_path / "old.json").write_text(json.dumps(old), encoding="utf-8")
    win = window
    assert win.open_path(tmp_path / "old.json")
    settle(app, win)
    win.starts = "4"
    win.run_fit()
    settle(app, win)
    assert win.session.result is not None, win.session.fit_error
    assert win.pages["result"].claim.text().startswith(("All determined", "Not determined",
                                                        "No acceptable"))


# ---------------------------------------------------------------- what is kept, and asked before

def test_leaving_asks_while_a_fit_runs_or_a_result_is_in_no_report(app, window, tmp_path):
    win = window
    level_project(app, win, tmp_path, [0, 90])
    assert not win.session.dirty and win.session.unreported
    asked = []
    win.ask = lambda: asked.append(1) or "cancel"
    win.new_project("neutron")
    assert not win.open_path(tmp_path / "project.json") and not win.close()
    assert len(asked) == 3 and win.session.result is not None
    assert win.export_report(tmp_path / "r.html") and not win.session.unreported
    win.new_project("neutron")
    assert len(asked) == 3 and win.session.result is None
    win.session.set_levels("0 90")
    win.starts = "5000"
    assert win.save_as(tmp_path / "long.json")
    win.run_fit()
    assert win.session.running and not win.session.dirty
    win.new_project("neutron")
    assert len(asked) == 4 and win.session.running
    assert not win.close() and len(asked) == 5 and win.session.running
    win.ask = lambda: "discard"
    win.new_project("neutron")
    settle(app, win)
    assert not win.session.running


@pytest.mark.parametrize("changed, buttons", [(False, ["Cancel", "Discard the result"]),
                                              (True, ["Cancel", "Discard", "Save"])])
def test_the_one_question_before_leaving(app, window, tmp_path, monkeypatch, changed, buttons):
    win = window
    level_project(app, win, tmp_path, [0, 90])
    if changed:
        win.session.set_value("B20", 3.0)
        settle(app, win)
    seen = []

    def shown(box):
        assert box.icon() == QMessageBox.Icon.NoIcon               # not the blue one of Qt
        seen.append((box.text(), sorted(b.text().replace("&", "") for b in box.buttons())))
        return 0
    monkeypatch.setattr(QMessageBox, "exec", shown)
    assert MainWindow._ask(win) == "cancel"                        # nothing was clicked
    (text, found), = seen
    assert found == buttons and "in no report" in text
    assert ("Save the changes" in text) == changed


def test_a_project_changed_on_disk_is_not_replaced_without_a_yes(app, window, tmp_path):
    win = window
    path = tmp_path / "p.json"
    assert win.save_as(path)
    other = path.read_text(encoding="utf-8") + "\n"
    path.write_text(other, encoding="utf-8", newline="")
    before = path.read_bytes()
    win.session.set_value("B20", 5.0)
    assert not win.save() and len(win.asked) == 1 and "changed outside" in win.asked[0]
    assert path.read_bytes() == before
    win.confirm = lambda text: True
    assert win.save() and saved(tmp_path, "p.json")["parameters"]["B20"] == 5.0


def test_the_window_asks_before_it_copies_data_from_outside(app, window, tmp_path):
    win = window
    fitted_cut(app, win, tmp_path)
    (tmp_path / "sub").mkdir()
    assert win.save_as(tmp_path / "sub" / "project.json")
    settle(app, win)
    asked = []
    win.ask_copy = lambda names: asked.append(names) or "cancel"
    assert not win.export_report(tmp_path / "out") and not (tmp_path / "out").exists()
    assert [Path(name).name for name in asked[0]] == ["cut.csv"]
    win.ask_copy = lambda names: "leave"
    assert win.export_report(tmp_path / "out")
    assert not list((tmp_path / "out").rglob("cut.csv"))
    assert "without" in win.statusBar().currentMessage() and "cut.csv" in win.page.message.text()
    assert win.page.message.property("role") == "banner-info"                  # not an error
    win.page.show_message("no")
    assert win.page.message.property("role") == "banner-error"
    win.ask_copy = lambda names: "copy"
    assert win.export_report(tmp_path / "all")
    assert list((tmp_path / "all").rglob("cut.csv"))


def test_the_settings_of_the_search_follow_the_project(app, window, tmp_path):
    win = window
    win.new_project("neutron")
    win.method, win.seed, win.starts = "lm", 4, "3"
    assert win.save_as(tmp_path / "p.json")
    win.new_project("neutron")
    assert win.fit_options() == {"method": "multistart", "seed": 0} and win.starts == ""
    assert win.open_path(tmp_path / "p.json")
    go(app, win, "fit")
    assert win.fit_options() == {"method": "lm", "seed": 4, "n_starts": 3}
    assert field(win, "number of starting points").text() == "3"


def test_the_plot_of_a_chosen_solution_says_that_it_is_not_the_best(app, window, tmp_path):
    win = window
    fitted_cut(app, win, tmp_path)
    result = win.session.result
    best = result.solutions[0]
    found, searched, rivals, first = result.context
    result.context = found, searched, [rivals[0], rivals[0]], first     # solution(1) exists
    result.state, result.state_text = "several", "two solutions fit."
    result.solutions = [best, {**best, "chi2": best["chi2"] + 1.0, "distance": 1.0,
                               "x": 1.01 * best["x"],
                               "params": {n: 1.01 * v for n, v in best["params"].items()}}]
    show_result(app, win, result)
    page = win.pages["result"]
    page.choose.activated.emit(1)
    wait(app, lambda: page.viewed == 1)
    settle(app, win)
    page.tabs.setCurrentIndex(data_tab(page))
    settle(app, win)
    assert "solution 2, not the best" in page.plot.caption.text()
    page.choose.activated.emit(0)
    settle(app, win)
    assert "not the best" not in page.plot.caption.text()
    # one that is as good as the best is not called worse, and a chi2 of rounding is 0
    rounding = {"chi2": 2.01948e-28, "distance": 0.0}
    result.solutions = [{**best, **rounding}, {**result.solutions[1], **rounding}]
    result.chi2 = 2.01948e-28
    show_result(app, win, result)
    assert page.minima.item(0, 1).text() == page.minima.item(1, 1).text() == "0"
    page.choose.activated.emit(1)
    wait(app, lambda: page.viewed == 1)
    settle(app, win)
    page.tabs.setCurrentIndex(data_tab(page))
    settle(app, win)
    assert "It fits as well as solution 1." in page.choose_line.text()
    assert "solution 2, which fits equally well" in page.plot.caption.text()


def test_a_thread_computes_on_a_result_of_its_own(app, window, tmp_path):
    win = window
    level_project(app, win, tmp_path, [0, 90])
    result = win.session.result
    given = []
    assert win._computed(("check", id(result)), result, lambda own: given.append(own) or 1) is None
    wait(app, lambda: not win.tasks.busy)
    assert given[0] is not result and given[0].x is not result.x
    settle(app, win)


@pytest.mark.parametrize("suggested, chosen", [("magnetization", "qd_mh"),
                                               ("neutron-spectrum", "neutron_cut"),
                                               ("heat-capacity", "absorption")])
def test_of_several_marked_recipes_the_one_of_the_kind_suggested(app, window, tmp_path,
                                                                 suggested, chosen):
    """The kind that the dialog itself suggests decides; without such a recipe, the first."""
    dialog = window.import_dialog([neutron(tmp_path / "cut.csv")], run=False)
    wait(app, lambda: not dialog.tasks.busy)
    fs = dialog.files[0]
    info = replace(fs.info, marked=["absorption", "qd_mh", "neutron_cut"])
    dialog._was_read(fs, (info, suggested, fs.why, fs.columns, fs.asks), None)
    assert fs.recipe == chosen
    wait(app, lambda: not dialog.tasks.busy)
    dialog.deleteLater()


def test_tab_goes_from_the_tabs_into_the_table_they_show(app, window, tmp_path):
    """Also after another tab was chosen, whose table was not on screen at the last refresh."""
    win = window
    level_fit(app, win, tmp_path)
    page = win.pages["result"]
    for index, table in ((0, page.parameters), (page.correlated, page.correlations),
                         (page.informations, page.information), (0, page.parameters)):
        page.tabs.setCurrentIndex(index)
        settle(app, win)
        page.tabs.tabBar().setFocus()
        press(app, win, Qt.Key.Key_Tab)
        assert QApplication.focusWidget() is table, (index, QApplication.focusWidget())
        press(app, win, Qt.Key.Key_Backtab, Qt.KeyboardModifier.ShiftModifier)
        assert QApplication.focusWidget() is page.tabs.tabBar()


def test_the_rms_of_the_levels_is_under_their_table(app, window, tmp_path):
    win = window
    level_fit(app, win, tmp_path)
    page = win.pages["result"]
    page.tabs.setCurrentIndex(data_tab(page))
    settle(app, win)
    assert page.level_numbers.isVisibleTo(page)
    assert page.level_numbers.text().startswith("Level energies: rms of calculated")


def test_no_question_box_wears_the_icon_of_qt(window, monkeypatch):
    seen = []
    monkeypatch.setattr(QMessageBox, "exec", lambda box: seen.append(box.icon()) or 0)
    assert MainWindow._confirm(window, "Replace it?") is False
    assert MainWindow._ask_copy(window, ["a.dat"]) == "cancel"
    assert MainWindow._ask_typed(window) == "cancel"
    MainWindow._about(window, "About", "text")
    assert seen == [QMessageBox.Icon.NoIcon] * 4
    for press, answer in (("Discard", "discard"), ("Cancel", "cancel")):      # the button counts
        monkeypatch.setattr(QMessageBox, "exec", lambda box, press=press: next(
            b for b in box.buttons() if press in b.text()).click())
        assert MainWindow._ask_typed(window) == answer


def test_with_a_misfit_the_solutions_are_not_called_equally_good(app, window, tmp_path):
    win = window
    level_project(app, win, tmp_path, [0, 90])
    result, page = win.session.result, win.pages["result"]
    assert "fit the data about equally well" in page.alike.text()
    assert "These solutions fit the data about equally well." in report._solutions(result)
    result.misfit = {"levels": 3.0}
    show_result(app, win, result)
    said = "cannot be told apart safely, because the model misses data"
    assert said in page.alike.text() and "equally well" not in page.alike.text()
    assert f"These solutions {said}." in report._solutions(result)


def test_an_own_parameter_of_a_set_is_shown_with_its_unit(app, window, tmp_path):
    win = window
    fitted_cut(app, win, tmp_path)
    page = win.pages["result"]
    named = [page.information.item(i, 0).text() for i in range(page.information.rowCount())]
    assert named == ["B20", "line width (cut) [meV]"]
    assert "in cm\u207b\u00b9, or in the unit beside the name, with" in page.determine.text()


def test_levels_that_are_hit_exactly_show_no_rounding(app, window, tmp_path):
    win = window
    level_project(app, win, tmp_path, [0, 60, 180, 360])
    page = win.pages["result"]
    assert "rms of calculated - observed = 0 " in page.level_numbers.text()
    assert {page.levels.item(i, 3).text() for i in range(page.levels.rowCount())} == {"0"}


def test_a_fit_that_ends_behind_the_question_is_asked_about_again(app, window, tmp_path):
    win = window
    level_project(app, win, tmp_path, [0, 90])
    win.export_report(tmp_path / "r.html")                     # nothing is unreported now
    win.run_fit()
    asked = []

    def ask():
        asked.append(win.session.running)
        if not win.session.running:
            return "cancel"
        wait(app, lambda: not win.session.running, FIT_SECONDS)
        return "discard"                                       # "Stop the fit", too late

    win.ask = ask
    assert not win.may_discard() and asked == [True, False] and win.session.unreported
    settle(app, win)
    win.ask = lambda: "discard"


def test_the_question_says_that_a_result_is_out_of_date(app, window, tmp_path, monkeypatch):
    win = window
    level_project(app, win, tmp_path, [0, 90])
    seen = []
    monkeypatch.setattr(QMessageBox, "exec", lambda box: seen.append(box.text()) or 0)
    MainWindow._ask(win)
    win.session.set_value("B40", 4.0)
    settle(app, win)
    assert win.session.stale
    MainWindow._ask(win)
    assert "out of date" not in seen[0] and "is out of date" in seen[1]
    assert all("in no report" in text for text in seen)


def test_qt_starts_in_a_fresh_process():
    """With Anaconda on Windows, Qt finds the wrong icuuc.dll unless that of the system is loaded."""
    code = "from starkfield.gui import load_icu; load_icu(); import PySide6.QtCore, pyqtgraph"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


# ---------------------------------------------------------------- lines, refusals, chi2 per set

def read_dialog(app, win, path):
    dialog = win.import_dialog([path], run=False)
    wait(app, lambda: not dialog.tasks.busy)
    return dialog, dialog.files[0]


def test_a_refused_recipe_offers_the_field_that_solves_it(app, window, tmp_path):
    win = window
    win.new_project("magnetometry")
    (tmp_path / "p.csv").write_text("energy (cm^-1),field (T)\n100,5\n", encoding="utf-8")
    dialog, fs = read_dialog(app, win, tmp_path / "p.csv")
    dialog._set("recipe", "peak_list")
    app.processEvents()
    fs.options["T"] = "10"
    dialog.import_files()
    settle(app, win, dialog)
    assert "magnetic field" in dialog.message.text() and "ignore" in fs.hints
    boxes = [box for box in dialog.scroll.widget().findChildren(QCheckBox)
             if box.accessibleName().startswith("leave out column")]
    assert len(boxes) == 1 and not boxes[0].isChecked()           # offered, not applied
    boxes[0].click()
    dialog.import_files()
    settle(app, win, dialog)
    name, = dialog.imported
    assert win.session.entry(name)["recipe"]["options"]["ignore"]


def test_lines_chosen_by_hand_ask_the_direction_of_the_field(app, window, tmp_path):
    win = window
    win.new_project("magnetometry")
    rows = "".join(f"{e},2\n" for e in (100, 200, 300))
    (tmp_path / "z.csv").write_text("energy (cm^-1),field (T)\n" + rows, encoding="utf-8")
    dialog, fs = read_dialog(app, win, tmp_path / "z.csv")
    assert fs.kind == "lines" and fs.suggested == "lines"
    specs = {s.key: s for s in needed(fs)}
    assert specs["directions"].required and "assignment" not in specs
    with pytest.raises(ValueError, match="Direction of B"):
        build_recipe(fs)
    fs.options.update({"T": "10", "directions": "z"})
    recipe, values = build_recipe(fs)
    assert recipe.kind == "lines"
    fs.columns["B"] = None                               # zero field: no column is asked for
    fs.options.pop("directions")
    assert not {s.key for s in needed(fs) if s.required} & {"B", "directions"}
    build_recipe(fs)
    dialog.reject()


def test_the_result_page_shows_the_lines_and_chi2_of_each_set(app, window, tmp_path):
    win = window
    win.new_project("magnetometry")
    for name in ("B44", "B60", "B64"):
        win.session.set_value(name, TRUTH[name])
        win.session.set_status(name, "fixed")
    for name in ("B20", "B40"):
        win.session.set_value(name, 1.03 * TRUTH[name])

    def fill(fs):
        fs.recipe = "zeeman_lines"
        fs.options.update({"T": "20"})
    import_files(app, win, [lines_file(tmp_path)], fill)
    name, = [entry["name"] for entry in win.session.doc["data"]]
    win.starts = "2"
    assert win.save_as(tmp_path / "project.json")
    win.run_fit()
    settle(app, win, seconds=FIT_SECONDS)
    assert win.session.result is not None, win.session.fit_error
    page = win.pages["result"]
    assert page.sets.rowCount() == 1 and page.sets.item(0, 1).text() == "24"
    assert not page.matched.isHidden()
    assert page.matched.rowCount() == 24
    heads = [page.matched.horizontalHeaderItem(j).text() for j in range(page.matched.columnCount())]
    assert "Field" in heads and "Levels" in heads
    assert page.matched.item(0, 1).text() in ("2 T, x", "2 T, z")


# ---------------------------------------------------------------- the start of a project

def choose_in(dialog, key, value):
    box = dialog.fields[key]
    index = box.findData(value)
    assert index >= 0, (key, value)
    box.setCurrentIndex(index)
    box.activated.emit(index)


def check_start(app, dialog):
    dialog.run_check()
    wait(app, lambda: not dialog.tasks.busy)


def test_a_project_from_published_parameters_shows_what_is_assumed(app, window):
    win = window
    dialog = win.start_dialog("parameters", run=False)
    assert not dialog.ok.isEnabled()
    check_start(app, dialog)
    assert "choose the ion" in dialog.message.text().lower()         # nothing is guessed
    choose_in(dialog, "ion", "Er3+")
    choose_in(dialog, "unit", "cm^-1")
    dialog.text.setPlainText("B20 = -216\nB40 = 80")
    check_start(app, dialog)
    assert "convention" in dialog.message.text().lower() and not dialog.ok.isEnabled()
    choose_in(dialog, "convention", "starkfield")
    choose_in(dialog, "group", "D2d")
    check_start(app, dialog)
    assert dialog.ok.isEnabled() and not dialog.notes.isHidden() and dialog.notes.text()
    dialog.text.setPlainText("B20 = -200\nB40 = 80")                  # a change asks again
    assert not dialog.ok.isEnabled() and dialog.notes.isHidden()
    check_start(app, dialog)
    dialog.make()
    settle(app, win)
    assert win.session.problem().ion == "Er3+" and win.section == "site"
    assert win.session.problem().parameters["B20"] == pytest.approx(-200)
    page = win.pages["site"]
    assert not page.started.isHidden() and page.started.text()
    win.undo()
    settle(app, win)
    assert page.started.isHidden()


def test_a_project_from_a_cif_file_and_from_levels(app, window, tmp_path):
    win = window
    dialog = win.start_dialog("cif", run=False)
    dialog.read(Path(__file__).parent / "data" / "yb2ti2o7.cif")
    assert dialog.fields["site"].currentData()                   # the only site that can
    choose_in(dialog, "ion", "Yb3+")
    dialog.fields["charges"].setText("O = -2")
    check_start(app, dialog)
    assert dialog.ok.isEnabled(), dialog.message.text()
    dialog.make()
    settle(app, win)
    assert win.session.problem().ion == "Yb3+"
    win.session.save(tmp_path / "from_cif.json")
    (tmp_path / "bad.cif").write_text("nothing", encoding="utf-8")
    dialog = win.start_dialog("cif", run=False)
    dialog.read(tmp_path / "bad.cif")
    assert "CIF" in dialog.message.text() and not dialog.fields["site"].isEnabled()
    dialog.reject()
    dialog = win.start_dialog("levels", run=False)
    choose_in(dialog, "ion", "Yb3+")
    choose_in(dialog, "unit", "meV")
    choose_in(dialog, "group", "D2d")
    dialog.text.setPlainText("0\n12.1\n30.5\n51")
    check_start(app, dialog)
    dialog.make()
    settle(app, win)
    assert win.session.problem().levels


def test_a_condition_that_the_file_lacks_is_asked_at_once(app, window, tmp_path):
    """The recipe of an EPR sweep takes the frequency from the header; a table has none."""
    win = window
    win.new_project("magnetometry")
    dialog, fs = read_dialog(app, win, sweep_file(tmp_path))
    dialog._set("recipe", "epr_spectrum")
    app.processEvents()
    specs = {s.key: s for s in needed(fs)}
    assert specs["frequency"].required and specs["T"].required
    fs.options.update({"T": "10", "frequency": "9.5", "direction": "x"})
    dialog.import_files()
    settle(app, win, dialog)
    assert dialog.imported, dialog.message.text()


def test_what_a_recipe_was_not_given_is_an_empty_field(app, window, tmp_path):
    """A shipped recipe keeps "ask?:NAME" for what was not given: no field shows it."""
    win = window
    win.new_project("magnetometry")
    (tmp_path / "p.csv").write_text("energy (cm^-1),error\n120,1\n290,1\n", encoding="utf-8")

    def fill(fs):
        fs.recipe = "peak_list"
        fs.options["T"] = "100"
    import_files(app, win, [tmp_path / "p.csv"], fill)
    win.show_section("set:p")
    settle(app, win)
    shown = [e.text() for e in win.inspector.findChildren(QLineEdit)]
    shown += [c.currentText() for c in win.inspector.findChildren(QComboBox)]
    assert "100" in shown and not [t for t in shown if "ask" in t], shown


def test_sorted_lines_of_two_multiplets_are_drawn_and_exported(app, window, tmp_path):
    win = window
    win.session.start(full_start())
    for name in ("B44", "B60", "B64"):
        win.session.set_status(name, "fixed")

    def fill(fs):
        fs.recipe = "zeeman_lines"
        fs.options.update({"T": "20"})
    import_files(app, win, [ascending_file(tmp_path)], fill)
    win.starts = "2"
    win.run_fit()
    settle(app, win, seconds=FIT_SECONDS)
    assert win.session.result is not None, win.session.fit_error
    page = win.pages["result"]
    page.tabs.setCurrentIndex(data_tab(page))
    settle(app, win)
    wait(app, lambda: {"fit, B along x", "fit, B along z"}
         <= {label.text for _, label in page.plot.legend.items})
    curves = {item.name(): item.opts["pen"].color().name() for item in page.plot.top.listDataItems()
              if str(item.name()).startswith("fit, ")}
    assert len(set(curves.values())) == 2
    points = {item.name(): pg.mkBrush(item.opts["symbolBrush"]).color().name()
              for item in page.plot.top.listDataItems() if str(item.name()).startswith("B along ")}
    for direction in ("B along x", "B along z"):             # each curve has its points' colour
        assert curves[f"fit, {direction}"] == points[direction]
    assert page.plot.why.isHidden()
    table = state.line_table(win.session.result, win.session.doc["data"][0]["name"])
    for i, row in enumerate(table):
        shown = float(page.matched.item(i, 4).text().replace("\u2212", "-"))
        assert shown == pytest.approx(row["calculated"] - row["observed"], abs=0.01)
    assert [page.matched.item(i, 5).text() for i in range(len(table))] == [
        "{} \u2192 {}".format(*row["states"]) for row in table]
    assert any(page.matched.item(i, 5).text().startswith("0a ") for i in range(len(table)))
    assert page.whole.text().startswith("Whole fit: \u03c7\u00b2/dof")
    tall = page.data_tab.minimumHeight()
    page.tabs.setCurrentIndex(0)
    settle(app, win)
    assert tall == theme.LINES_TAB and page.data_tab.minimumHeight() == 0
    win.export_report(tmp_path / "r.html")
    text = (tmp_path / "r.html").read_text(encoding="utf-8")
    assert "<svg" in text and "could not be drawn" not in text


def test_a_start_asks_before_it_replaces_work(app, window):
    win = window
    win.new_project("magnetometry")
    win.session.set_value("B20", 5.0)
    before = dict(win.session.doc["parameters"])
    win.ask = lambda: "cancel"
    assert win.start_from(full_start()) is False and win.session.doc["parameters"] == before
    win.statusBar().showMessage("The fit has finished: see Result.")
    win.ask = lambda: "discard"
    assert win.start_from(full_start()) is True and win.session.problem().basis == "full"
    assert win.statusBar().currentMessage() == "Ready"
    settle(app, win)


def test_a_check_that_returns_after_an_edit_is_dropped(app, window):
    dialog = window.start_dialog("parameters", run=False)
    choose_in(dialog, "ion", "Er3+")
    choose_in(dialog, "unit", "cm^-1")
    choose_in(dialog, "convention", "starkfield")
    dialog.text.setPlainText("B20 = -216")
    dialog.run_check()
    dialog.text.setPlainText("B20 = -200")                  # while the check is running
    wait(app, lambda: not dialog.tasks.busy)
    settle(app, window, dialog)
    assert dialog.prepared is None and not dialog.ok.isEnabled()
    dialog.reject()


def test_a_field_without_a_unit_gets_an_entry_for_it(app, window, tmp_path):
    win = window
    win.new_project("magnetometry")
    (tmp_path / "z.csv").write_text("energy (cm^-1),field,direction\n100,2,z\n200,2,z\n",
                                    encoding="utf-8")
    dialog, fs = read_dialog(app, win, tmp_path / "z.csv")
    dialog._set("recipe", "zeeman_lines")
    app.processEvents()
    fs.options["T"] = "10"
    dialog.import_files()
    settle(app, win, dialog)
    assert "field_unit" in fs.hints and "field_unit=" not in dialog.message.text()
    label = state.asked_option("field_unit").label
    assert f"'{label}'" in dialog.message.text()
    assert label in [e.accessibleName() for kind in (QLineEdit, QComboBox)
                     for e in dialog.scroll.widget().findChildren(kind)]
    fs.options["field_unit"] = "T"
    dialog.import_files()
    settle(app, win, dialog)
    assert dialog.imported, dialog.message.text()


def test_a_curve_that_fails_says_why_at_the_plot(app, window, tmp_path, monkeypatch):
    win = window
    win.new_project("magnetometry")
    for name in ("B44", "B60", "B64"):
        win.session.set_value(name, TRUTH[name])
        win.session.set_status(name, "fixed")
    monkeypatch.setattr(state, "model_lines", lambda *a: state._number("abc", "x"))

    def fill(fs):
        fs.recipe = "zeeman_lines"
        fs.options.update({"T": "20"})
    import_files(app, win, [lines_file(tmp_path)], fill)
    win.starts = "2"
    win.run_fit()
    settle(app, win, seconds=FIT_SECONDS)
    page = win.pages["result"]
    page.tabs.setCurrentIndex(data_tab(page))
    settle(app, win)
    wait(app, lambda: not page.plot.why.isHidden())
    assert page.plot.why.text().startswith("The calculated curve could not be drawn: x: ")
    assert "marked at the data" in page.plot.why.text()
    assert "calculated" in {label.text for _, label in page.plot.legend.items}


# ---------------------------------------------------------------- prediction, advice, explain

def labels(holder, name=None):
    """The texts of the labels (of this accessible name) that the holder shows."""
    return [item.text() for item in holder.findChildren(QLabel)
            if item.isVisibleTo(holder) and (name is None or item.accessibleName() == name)]


def combo(win, name):
    """The list of the right side with this accessible name."""
    return next(box for box in win.inspector.findChildren(QComboBox)
                if box.accessibleName() == name and box.isVisibleTo(win))


def pick(box, value):
    """As a user picks an entry of a list."""
    index = box.findData(value)
    assert index >= 0, (value, [box.itemData(i) for i in range(box.count())])
    box.setCurrentIndex(index)
    box.activated.emit(index)


def done(app, win, seconds=FIT_SECONDS):
    wait(app, lambda: not (win.session.predicting_now or win.session.explaining_now), seconds)
    settle(app, win)


def test_a_prediction_from_the_start_parameters_and_its_files(app, window, tmp_path):
    win = window
    win.new_project("neutron")
    for name, value in TRUTH.items():
        win.session.set_value(name, value)
    go(app, win, "predict")
    page = win.pages["predict"]
    assert "No prediction yet" in page.state_.text() and not page.saving.isVisibleTo(page)
    assert "no band" in page.source.text()
    pick(combo(win, "quantity to predict"), "chiT")
    settle(app, win)
    type_into(app, field(win, "prediction T"), "2:100:2")          # without Return
    assert page.predict.isEnabled() and not page.stop.isEnabled()
    QTest.mouseClick(page.predict, Qt.MouseButton.LeftButton)
    done(app, win)
    found = win.session.prediction
    assert found is not None, win.session.prediction_error
    assert len(found["chiT"].axis) == 50
    assert page.plot.isVisibleTo(page) and page.numbers.toPlainText()
    assert "No band" in page.notes.text() and page.notes.isVisibleTo(page)
    assert page.save.isEnabled() and "fit" in page.why_not.text() or not page.report.isChecked()
    assert win.export_prediction(tmp_path / "csv") and list((tmp_path / "csv").glob("*.csv"))
    assert win.save_picture(tmp_path / "p.svg") and (tmp_path / "p.svg").stat().st_size > 1000
    assert win.save_picture(tmp_path / "p.png")
    assert_marked(tmp_path / "p.svg", tmp_path / "p.png")
    type_into(app, field(win, "prediction T"), "2:100:4")          # the numbers are old now
    press(app, win, Qt.Key.Key_Return)
    assert page.old.isVisibleTo(page) and not page.save.isEnabled()


def test_a_refusal_of_a_prediction_stands_on_the_page(app, window):
    win = window
    win.new_project("neutron")                                     # no parameter has a value
    go(app, win, "predict")
    win.run_prediction()
    done(app, win)
    page = win.pages["predict"]
    assert win.session.prediction_error and page.error.isVisibleTo(page)
    assert not page.saving.isVisibleTo(page) and page.predict.isEnabled()


def test_a_prediction_can_be_stopped_with_escape(app, window):
    win = window
    win.new_project("neutron")
    for name, value in TRUTH.items():
        win.session.set_value(name, value)
    go(app, win, "predict")
    win.run_prediction()
    assert win.session.predicting_now
    win.stop_work()
    settle(app, win)
    page = win.pages["predict"]
    assert not win.session.predicting_now and page.predict.isEnabled()
    assert win.session.prediction is None


def test_questions_stand_beside_the_data_and_lead_to_their_entry(app, window, tmp_path):
    win = window
    win.new_project("magnetometry")
    for name, value in TRUTH.items():
        win.session.set_value(name, value)
    path = multivu(tmp_path / "mh.dat")
    import_files(app, win, [path], lambda fs: fs.options.update(
        {k: str(v) for k, v in (MH_VALUES | {"mass": 0.012}).items()}))
    name = win.session.names[0]
    wait(app, lambda: state.questions_for(win.questions(), name), 120)
    settle(app, win)
    go(app, win, "data")
    assert any("mass" in text for text in labels(win.page))        # said there too
    go(app, win, f"set:{name}")
    assert any("mass" in text for text in labels(win.page))
    buttons = [b for b in win.page.findChildren(QPushButton)
               if b.isVisibleTo(win.page) and b.text() == "Go to the sample mass"]
    assert buttons
    QTest.mouseClick(buttons[0], Qt.MouseButton.LeftButton)
    settle(app, win)
    assert win.section == f"set:{name}"
    assert QApplication.focusWidget().accessibleName() == "mass of step molar"
    assert win.session.blockers() == []                            # a question blocks no fit


def test_explain_stopped_halfway_leaves_the_window_usable(app, window, tmp_path):
    win = window
    fitted_cut(app, win, tmp_path)
    win.session.set_value("B44", 1.02 * TRUTH["B44"])
    win.run_fit()
    settle(app, win)
    assert win.session.result.misfit
    page = win.pages["result"]
    assert page.cause.isVisibleTo(page)
    QTest.mouseClick(page.cause.findChild(QPushButton), Qt.MouseButton.LeftButton)
    app.processEvents()
    assert win.session.explaining_now and page.halt.isEnabled() and not page.search.isEnabled()
    assert labels(page, "what the search cannot recognise")
    QTest.mouseClick(page.halt, Qt.MouseButton.LeftButton)
    settle(app, win)
    assert not win.session.explaining_now and win.session.explanation is None
    assert page.search.isEnabled() and not page.halt.isEnabled()
    assert "stopped" in page.elapsed.text()
    go(app, win, "parameters")                                     # and the window goes on
    type_cell(app, win, "B20", "391")
    press(app, win, Qt.Key.Key_Return)
    assert win.session.problem().params()["B20"] == 391.0
    go(app, win, "result")
    assert not page.search.isEnabled() and "out of date" in page.elapsed.text()


def test_other_parameter_sets_stand_beside_the_table(app, window, tmp_path):
    win = window
    level_fit(app, win, tmp_path)
    page = win.pages["result"]
    assert not page.equal.isVisibleTo(page)
    for name in ("B44", "B64"):
        win.session.set_status(name, "free")
    win.run_fit()
    settle(app, win)
    assert win.session.result.equivalents
    assert page.equal.isVisibleTo(page) and "B64" in page.equal.text()


def test_k_the_axis_setting_and_the_time_limit(app, window, tmp_path):
    win = window
    win.new_project("neutron")
    win.session.set_site(group="-42m")
    go(app, win, "site")
    assert combo(win, "point group").currentData() == "D2d"
    setting = combo(win, "axis setting")
    assert setting.currentData() == "-42m|"
    pick(setting, "D2d|mirror")
    settle(app, win)
    assert win.session.problem().setting == "mirror"
    type_into(app, field(win, "orbital reduction k"), "0.9")
    go(app, win, "fit")                                            # typed text is taken
    assert win.session.problem().k == 0.9
    limit = field(win, "time limit of the fit")
    assert limit.isEnabled()
    type_into(app, limit, "45")
    press(app, win, Qt.Key.Key_Return)
    assert win.fit_options()["max_seconds"] == 45.0
    pick(combo(win, "method of the fit"), "lm")
    settle(app, win)
    assert "max_seconds" not in win.fit_options()
    assert not field(win, "time limit of the fit").isEnabled()


def test_one_multiplet_of_two_can_be_shown(app, window, tmp_path):
    win = window
    win.session.start(full_start())
    import_files(app, win, [ascending_file(tmp_path)],
                 lambda fs: (setattr(fs, "recipe", "zeeman_lines"), fs.options.update({"T": "20"})))
    go(app, win, f"set:{win.session.names[0]}")
    wait(app, lambda: win.page.plot.parts.isVisibleTo(win.page))
    plot = win.page.plot
    assert plot.part.count() == 3 and plot.part.currentIndex() == 0
    low, high = plot.top.viewRange()[1]
    plot.part.setCurrentIndex(1)
    plot._show_part(1)
    app.processEvents()
    bottom, top = plot.top.viewRange()[1]
    assert top - bottom < 0.2 * (high - low)                      # the splitting can be seen
    assert bottom <= plot.ranges[0][1] and plot.ranges[0][2] <= top


def test_small_values_are_not_rescaled_after_a_change_of_theme(app, window):
    """pyqtgraph 0.14: an axis whose prefix is switched off twice wrote 0.45 as 450."""
    win = window
    plot = win.pages["predict"].plot
    for theme_ in ("light", "dark", "light"):
        win.set_theme(theme_)
        settle(app, win)
        for axis in (plot.plot.getAxis("left"), win.pages["set"].plot.top.getAxis("left")):
            axis.setRange(0.16, 0.5)
            assert axis.autoSIPrefixScale == 1.0 and not axis.autoSIPrefix


def test_the_tab_on_the_cause_of_a_misfit_is_there_only_for_a_misfit(app, window, tmp_path):
    win = window
    fitted_cut(app, win, tmp_path)
    page = win.pages["result"]
    assert not page.tabs.isTabVisible(page.tabs.indexOf(page.causes))
    win.session.set_value("B44", 1.02 * TRUTH["B44"])
    win.run_fit()
    settle(app, win)
    assert page.tabs.isTabVisible(page.tabs.indexOf(page.causes))


def test_a_stopped_fit_says_not_finished_on_the_result_page(app, window, tmp_path):
    """With the marks of a stopped fit on a real result."""
    win = window
    level_project(app, win, tmp_path, [0, 90])
    result = win.session.result_problem.data_fit().fit(seed=1)
    result.state, result.stopped = "failed", True
    result.state_text = "the time limit ended the fit before a minimum was reached."
    show_result(app, win, result)
    page = win.pages["result"]
    assert page.claim.text() == stated(result.state_text)
    said = [win.nav.topLevelItem(i).data(0, Qt.ItemDataRole.UserRole + 1)
            for i in range(win.nav.topLevelItemCount())]
    assert any(str(text).startswith("not finished") for text in said), said
    assert "no acceptable fit" not in (words(page) + words(win.inspector) + " ".join(
        str(text) for text in said)).lower()


# ---------------------------------------------------------------- repairs after the review

_SOME = {1: ("D2d", ["B20"]), 4: ("D2d", ["B20", "B40", "B44", "B60"]),
         9: ("C2v", ["B20", "B22", "B40", "B42", "B44", "B60", "B62", "B64", "B66"])}


@pytest.mark.parametrize("count", [1, 4, 9])
def test_nothing_of_the_parameter_tab_is_drawn_over_anything(app, window, count):
    win = window
    group, free = _SOME[count]
    win.new_project("neutron")
    win.session.set_site(group=group)
    win.session.set_levels("0 " + " ".join(f"{e:.4f}" for e in levels()))
    for row in win.session.parameter_rows():
        if row.name.startswith("B"):
            win.session.set_value(row.name, 20.0)
            win.session.set_status(row.name, "free" if row.name in free else "fixed")
    win.starts, win.method = "1", "lm"
    win.run_fit()
    settle(app, win)
    result = win.session.result
    assert result is not None, win.session.fit_error
    other = dict(result.values) | {free[-1]: -result.values[free[-1]] - 1.0}
    page = win.pages["result"]
    for equivalents in ([], [other]):
        show_result(app, win, replace(result, equivalents=equivalents))
        page.tabs.setCurrentIndex(0)
        for size in ((1280, 800), (win.minimumSizeHint().width(),
                                   win.minimumSizeHint().height())):
            win.resize(*size)
            settle(app, win)
            assert page.equal.isVisibleTo(page) == bool(equivalents)
            tab = page.tabs.widget(0)
            parts = [part for part in tab.children()
                     if isinstance(part, QWidget) and part.isVisibleTo(tab)]
            assert page.parameters in parts and page.sets in parts
            boxes = [part.geometry() for part in parts]
            for i, box in enumerate(boxes):
                assert not any(box.intersects(other_) for other_ in boxes[i + 1:]), (size, boxes)
                assert tab.rect().contains(box), (size, box, tab.rect())
                if parts[i] is page.equal:                    # the whole note has its room
                    assert box.height() >= parts[i].heightForWidth(box.width()), (size, box)
            assert page.parameters.height() >= page.parameters.sizeHint().height()


def test_no_picture_of_numbers_that_are_old(app, window, tmp_path):
    win = window
    win.new_project("neutron")
    for name, value in TRUTH.items():
        win.session.set_value(name, value)
    go(app, win, "predict")
    pick(combo(win, "quantity to predict"), "chiT")
    settle(app, win)
    win.run_prediction()
    done(app, win)
    assert win.session.prediction is not None, win.session.prediction_error
    type_into(app, field(win, "prediction T"), "2:100:4")          # typed, not yet taken
    assert not win.save_picture(tmp_path / "old.svg")
    assert not (tmp_path / "old.svg").exists()
    assert "No picture is written" in win.pages["predict"].message.text()


def test_a_report_without_the_ticked_prediction_says_so(app, window, tmp_path):
    win = window
    level_fit(app, win, tmp_path)
    go(app, win, "predict")
    pick(combo(win, "quantity to predict"), "chiT")
    settle(app, win)
    win.run_prediction()
    done(app, win)
    win.session.set_prediction(in_report=True)
    win.session.set_prediction(key="T", text="2, 10")          # the numbers are old now
    win.refresh()
    settle(app, win)
    why = win.session.report_prediction()[1]
    assert why
    assert win.export_report(tmp_path / "report.html")
    settle(app, win)
    said = win.page.message.text()
    assert "without the prediction" in said and win.page.message.isVisibleTo(win.page), said
    assert "Prediction from this fit" not in (tmp_path / "report.html").read_text("utf-8")


@pytest.mark.parametrize("written, symbol", [("-4m2", "-4m2"), ("-42m", "-42m"), ("-6m2", "-6m2"),
                                             ("321", "321")])
def test_the_point_group_shows_its_setting_and_choosing_it_again_changes_nothing(
        app, window, written, symbol):
    win = window
    win.new_project("neutron")
    win.session.set_site(group=written)
    go(app, win, "site")
    box = combo(win, "point group")
    assert box.currentText().endswith(f"({symbol})"), box.currentText()
    before = json.dumps(win.session.doc, sort_keys=True)
    pick(box, box.currentData())
    settle(app, win)
    assert json.dumps(win.session.doc, sort_keys=True) == before


def test_the_button_of_a_question_reaches_an_entry_that_shows_its_unit(app, window, tmp_path):
    win = window
    win.new_project("magnetometry")
    import_files(app, win, [multivu(tmp_path / "mh.dat")], lambda fs: fs.options.update(
        {k: str(v) for k, v in MH_VALUES.items()}))
    name = win.session.names[0]
    win.session.set_column(name, "sigma", None)
    win.go_to(f"set:{name}", "Sigma of the data")
    settle(app, win)
    focus = QApplication.focusWidget().accessibleName()
    assert focus.startswith("Sigma of the data ("), focus


def test_warnings_of_a_prediction_and_its_band_are_on_the_page(app, window):
    win = window
    win.new_project("neutron")
    for name, value in TRUTH.items():
        win.session.set_value(name, value)
    go(app, win, "predict")
    pick(combo(win, "quantity to predict"), "chiT")
    settle(app, win)
    win.run_prediction()
    done(app, win)
    page = win.pages["predict"]
    found = win.session.prediction
    assert found is not None, win.session.prediction_error
    assert not page.warnings.isVisibleTo(page)
    found.warnings.append("solution 0: the fit misses the data.")
    page.of = None
    win.refresh()
    settle(app, win)
    assert page.warnings.isVisibleTo(page) and "Solution 1: the fit" in page.warnings.text()

    x = np.linspace(2.0, 300.0, 20)
    values = np.linspace(1.0, 2.0, 20)[:, None]
    for axis, name, count in ((x, "T", 20), (x[:2], "T", 2)):
        table = SimpleNamespace(
            axis_name=name, axis_unit="K", axis=axis, columns=["chi T"], quantity="chiT",
            unit="", curves={"solution 0": {"values": values[:count], "lower": values[:count] - 0.3,
                                            "upper": values[:count] + 0.7}})
        page.plot.show_table(table)
        app.processEvents()
        items = page.plot.plot.items
        if count > 2:
            (band,) = [i for i in items if isinstance(i, pg.FillBetweenItem)]
            low, high = (curve.getData()[1] for curve in band.curves)
            assert np.allclose(np.minimum(low, high), values[:, 0] - 0.3)
            assert np.allclose(np.maximum(low, high), values[:, 0] + 0.7)
        else:
            (bars,) = [i for i in items if isinstance(i, pg.ErrorBarItem)]
            assert np.allclose(bars.opts["y"], values[:count, 0] - 0.3)
            assert np.allclose(bars.opts["top"], 1.0) and np.allclose(bars.opts["bottom"], 0.0)


def test_the_list_of_tables_is_there_only_where_it_changes_something(app, window):
    win = window
    win.new_project("neutron")
    for name, value in TRUTH.items():
        win.session.set_value(name, value)
    go(app, win, "predict")
    win.run_prediction()                                           # levels and g values
    done(app, win)
    page = win.pages["predict"]
    assert win.session.prediction is not None, win.session.prediction_error
    assert not page.chooser.isVisibleTo(page) and "cm\u207b\u00b9" in page.numbers.toPlainText()
