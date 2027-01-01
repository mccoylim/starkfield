# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""The centre of the window: one page for each line of the list on the left.

A page only shows the session and passes changes to it: ``window.change`` for a button or list,
which first takes what was typed, and :mod:`~starkfield.gui.drafts` for text.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QItemSelectionModel, QSize, Qt
from PySide6.QtGui import QColor, QPen
from PySide6.QtWidgets import (QAbstractItemDelegate, QHeaderView, QLineEdit, QPlainTextEdit,
                               QProgressBar, QScrollArea, QSplitter, QStyle,
                               QTableWidgetSelectionRange, QTabWidget, QWidget)

from ..check import _CANNOT
from ..field import unit_factor
from ..fit.result import chi2_text
from ..report import _unit
from ..symmetry import PointGroup
from . import drafts, names, state, style, theme
from . import widgets as w
from .plots import DataPlot, LevelDiagram, PredictionPlot

_HEADINGS = {"free_ion": "Free ion", "crystal_field": "Crystal field",
             "symmetry": "Fixed by the point group"}


def selectors(window) -> tuple:
    """(unit, convention) lists, for the pages that show parameters."""
    unit = w.combo("unit of the parameters", [(w.symbols(u), u) for u in state.UNITS],
                   window.unit, window.set_unit,
                   "Unit of values, bounds and errors; the project is written in cm\u207b\u00b9")
    convention = w.combo("convention of the crystal-field parameters", state.CONVENTIONS,
                         window.convention, window.set_convention,
                         "starkfield: B^k_q C^k_q. carnall: as printed by Carnall et al. "
                         "stevens: B_n^m (one multiplet only). ar: A_n^m <r^n>")
    return unit, convention


def show_selectors(window, unit, convention, problem) -> None:
    unit.setCurrentIndex(unit.findData(window.unit))
    convention.setCurrentIndex(convention.findData(window.convention))
    item = convention.model().item(convention.findData("stevens"))
    item.setEnabled(state.stevens_exists(problem))


class Page(QWidget):
    """A title, a place for the message of a refused change, and the body."""

    heading = ""

    def __init__(self, window):
        super().__init__()
        self.window_ = window
        self.layout_ = w.column(self, theme.XL, theme.S)
        self.head = w.title(self.heading)
        self.header = w.row(self.head, stretch=False)
        self.header.addStretch(1)
        self.layout_.addLayout(self.header)
        self.message = w.banner("", "warn")
        self.message.setProperty("role", "banner-error")
        self.message.hide()
        self.layout_.addWidget(self.message)
        self.discard = w.button("Discard the typed text", window.discard_typed,
                                "Go back to what the project holds (Escape in the field does "
                                "the same)")
        self.discard.hide()
        self.layout_.addLayout(w.row(self.discard))

    @property
    def session(self) -> state.Session:
        return self.window_.session

    def show_message(self, text: str, kind: str = "error") -> None:
        """kind: "error", or "info" for a thing done that the user should know more about."""
        if self.message.property("role") != f"banner-{kind}":
            self.message.setProperty("role", f"banner-{kind}")
            self.message.style().unpolish(self.message)
            self.message.style().polish(self.message)
        self.message.setText(w.sentence(text))
        self.message.setVisible(bool(text))
        self.discard.setVisible(bool(text) and self.window_.typed)

    def refresh(self) -> None:
        raise NotImplementedError

    def heightForWidth(self, width: int) -> int:
        """The height under which the page scrolls: what its parts need at least. Qt would take
        what they would like, and a page that fits would scroll."""
        return self.layout_.minimumHeightForWidth(width)

    def restyle(self) -> None:
        for plot in (self.findChildren(DataPlot) + self.findChildren(LevelDiagram)
                     + self.findChildren(PredictionPlot)):
            plot.restyle(self.window_.colours)


class Holder(QScrollArea):
    """A page in its scroll area: too tall, it scrolls and is never clipped. The area is no
    narrower than its page, so the window knows how small it can get."""

    def __init__(self, page: Page):
        super().__init__()
        self.setWidgetResizable(True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setWidget(page)

    def minimumSizeHint(self) -> QSize:
        bar = self.verticalScrollBar().sizeHint().width()
        return QSize(self.widget().minimumSizeHint().width() + bar, theme.PAGE_MIN)


class _Tabs(QTabWidget):
    """Tabs that take the height that is left: each scrolls its own table or text. A tab is never
    lower than what its parts need at the present width; the page scrolls instead."""

    def __init__(self):
        super().__init__()
        self.currentChanged.connect(lambda _: self.updateGeometry())

    def hasHeightForWidth(self) -> bool:
        return False

    def minimumSizeHint(self) -> QSize:
        hint = super().minimumSizeHint()
        page = self.currentWidget()
        layout = None if page is None else page.layout()
        if layout is None or not layout.hasHeightForWidth() or page.width() <= 0:
            return hint
        # Qt sizes wrapped text for another width, and draws it over what stands above
        need = (layout.minimumHeightForWidth(page.width()) + self.tabBar().sizeHint().height()
                + theme.S)
        return QSize(hint.width(), max(hint.height(), need))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.updateGeometry()


class _NextStep(QWidget):
    """The button of what to do next, and "Type levels" beside it while there are no data."""

    def __init__(self, window, run: bool = False):
        super().__init__()
        self.window_, self.run, self._action = window, run, None
        self.go = w.button("", lambda: self._action())
        self.levels = w.button("Type levels", lambda: window.show_section("levels"),
                               "Energies of crystal-field levels", name="type levels")
        layout = w.row(self.go, self.levels)
        self.setLayout(layout)

    def refresh(self) -> None:
        """While something is missing, its button is the filled one of the window. run: offer
        "Run fit" too, where nothing is missing."""
        text, self._action = self.window_.next_step()
        here = text == "Go to Fit" and self.window_.section == "fit"
        shown = (self.run or text != "Run fit") and not here
        self.go.setText(text)
        self.go.setAccessibleName(text)
        w.set_primary(self.go, True)
        self.levels.setVisible(text.startswith("Import"))
        self.setVisible(shown)


# ---------------------------------------------------------------- ion and site

class SitePage(Page):
    heading = "Ion and site"

    def __init__(self, window):
        super().__init__(window)
        self.summary = w.label("")
        self.layout_.addWidget(self.summary)
        self.layout_.addSpacing(theme.S)
        self.next = w.label("")
        self.next.setAccessibleName("next step")
        self.layout_.addWidget(self.next)
        self.step = _NextStep(window)
        self.layout_.addWidget(self.step)
        self.started_head = w.section("How this project started")
        self.layout_.addWidget(self.started_head)
        self.started = w.label("", "banner-info", selectable=True)
        self.started.setAccessibleName("what was assumed at the start")
        self.layout_.addWidget(self.started)
        self.unsaved = w.muted("Apart from the model that the values come from, these notes "
                               "stay while the program runs; they are not written to the "
                               "project file.")
        self.layout_.addWidget(self.unsaved)
        self.diagram = LevelDiagram(window.colours)
        self.layout_.addWidget(self.diagram, 1)

    def refresh(self) -> None:
        session = self.session
        problem = session.problem()
        h = problem.hamiltonian
        lines = [f"{problem.ion}: {h.ion.dim} states"
                 + {"full": " (the whole shell)", "term": " (one LS term)",
                    "multiplet": " (one J multiplet, no J mixing)"}[problem.basis]]
        ground = h.ion.levels[0] if problem.basis == "multiplet" else h.ion.ground
        if problem.group:
            group = PointGroup(problem.group, problem.setting)
            lines.append(f"Point group {group.name} ({group.hm}): the lowest multiplet "
                         f"{ground.label} splits into {group.stark_count(ground.J)} levels")
        else:
            lines.append("No point group: every crystal-field parameter is allowed")
        lines.append(f"Crystal-field parameters: {', '.join(state._cf_names(problem))}")
        if problem.k != 1.0:
            lines.append(f"Orbital reduction k = {problem.k:g}, held fixed")
        self.summary.setText("\n".join(lines))
        status = session.status()
        if status["data"][0] == "todo":
            text = "Next: check ion and point group on the right, then add data."
        elif status["fit"][0] == "todo":
            text = f"Next: {w.symbols(status['fit'][1])}"
        elif session.result is None:
            text = "Ready: run the fit (F5)."
        else:
            text = ""
        self.next.setText(text)
        self.next.setVisible(bool(text))
        self.step.refresh()
        if session.result is not None:
            self.step.hide()
        notes = session.start_notes
        self.started.set_messages([w.minus(w.symbols(n)) for n in notes])
        for widget in (self.started_head, self.started):
            widget.setVisible(bool(notes))
        self.unsaved.setVisible(bool(notes) and session.start_notes_kept)
        self.window_.show_levels(self.diagram)


# ---------------------------------------------------------------- parameters

class _Cells(w.Numbers):
    """The editor of a value or of bounds in the parameter table, Qt's own: Return or leaving the
    cell takes the text, Escape drops it. A text that cannot be read keeps the editor open."""

    def __init__(self, page):
        super().__init__(page)
        self.page = page
        self.editor: QLineEdit | None = None
        self.refused = False                            # its text cannot be read
        self.text = ""                                  # what it holds of the project

    @property
    def typed(self) -> bool:
        return self.editor is not None and self.editor.text() != self.text

    def paint(self, painter, option, index) -> None:
        super().paint(painter, option, index)
        if option.state & QStyle.StateFlag.State_HasFocus:        # which cell F2 would edit
            painter.save()
            painter.setPen(QPen(QColor(self.page.window_.colours["accent"]), theme.RING))
            half = theme.RING // 2
            painter.drawRect(option.rect.adjusted(half, half, -half, -half))
            painter.restore()

    def createEditor(self, parent, _option, index):
        name, column = self.page.names[index.row()], index.column()
        editor = QLineEdit(parent)
        editor.setAccessibleName(f"{'value' if column == 1 else 'bounds'} of {name}, in the table")
        editor.setProperty("cell", (name, column))
        editor.textChanged.connect(lambda _: self.page.window_.drafts_changed())
        self.editor, self.refused = editor, False
        return editor

    def setEditorData(self, editor, index) -> None:
        self.text = index.data() or ""
        editor.setText(self.text)

    def setModelData(self, editor, _model, _index) -> None:
        """Take the typed text into the project; the table is then built anew from it."""
        text, window = editor.text(), self.page.window_
        if text == self.text:
            if self.refused:
                self.page.show_message("")
            self.refused = False
            return
        name, column = editor.property("cell")
        self.refused = not window.attempt(lambda: self.page.apply_cell(name, column, text))
        if self.refused:
            window.drafts_refused()
        else:
            self.text = text


class _ParameterTable(w.Table):
    """Keeps the editor open while its text cannot be read."""

    def closeEditor(self, editor, hint) -> None:
        cells = self.page.cells
        dropped = hint == QAbstractItemDelegate.EndEditHint.RevertModelCache
        if editor is cells.editor and cells.refused and not dropped:
            return
        super().closeEditor(editor, hint)
        if editor is cells.editor:
            cells.editor = None
            self.page.editor_closed()


class ParametersPage(Page):
    heading = "Parameters"

    def __init__(self, window):
        super().__init__(window)
        self.unit, self.convention = selectors(window)
        for widget in (w.muted("Unit"), self.unit, w.muted("Convention"), self.convention):
            self.header.addWidget(widget)
        self.table = w.table("parameter table", ["Parameter", "Value or start", "Fit", "Bounds",
                                                 "Result \u00b1 error", "Note"], editable=True,
                             kind=_ParameterTable)
        self.table.page = self
        self.cells = _Cells(self)
        self.table.setItemDelegate(self.cells)
        self.table.setItemDelegateForColumn(4, w.Aligned(self.table))
        w.align_right(self.table, (1, 3))
        self.table.itemSelectionChanged.connect(self._selected)
        self.layout_.addWidget(self.table, 1000)
        self.missing = w.label("", "banner-info")
        self.layout_.addWidget(self.missing)
        self.note = w.muted("Free parameters are fitted; their value, if any, is where the search "
                            "also starts. Without bounds, the defaults of the fit are used. Only "
                            "the parameters that the point group allows are listed. A tie is "
                            "typed on the right.")
        self.layout_.addWidget(self.note)
        self.layout_.addStretch(1)
        self.names: list[str | None] = []

    def refresh(self) -> None:
        window, session = self.window_, self.session
        problem = session.problem()
        show_selectors(window, self.unit, self.convention, problem)
        result = session.result
        results = {} if result is None else {
            r["name"]: r for r in state.parameter_results(result)}
        rows = sorted(session.parameter_rows(),       # the crystal field first
                      key=lambda r: (r.status == "symmetry", not r.crystal_field))
        current = self.table.currentRow(), self.table.currentColumn()
        if self.cells.editor is not None:            # built anew when the editor closes
            return
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        named = w.symbols(window.unit)
        for column, text in ((1, "Value or start"), (3, "Bounds"), (4, "Result \u00b1 error")):
            self.table.horizontalHeaderItem(column).setText(f"{text} ({named})")
        self.names, last, missing, noted = [], None, [], False
        for row in rows:
            part = ("symmetry" if row.status == "symmetry" else
                    "crystal_field" if row.crystal_field else "free_ion")
            if part != last:
                self._heading(_HEADINGS[part])
                last = part
            shown = state.shown_as(problem, row.name, window.convention, window.unit)
            factor = shown.factor
            if factor is None:
                missing.append(shown.why)
            index = self.table.rowCount()
            self.table.insertRow(index)
            self.names.append(row.name)
            editable = row.status in ("free", "fixed") and factor is not None
            value = "" if row.value is None else (
                "-" if factor is None else w.number(row.value * factor, 7))
            if row.status in ("tied", "symmetry"):
                terms = state.tie_text(problem, row.name, row.terms, window.convention)
                value = f"= {terms}" if row.value is None else f"{value}  (= {terms})"
            bounds = ""
            if row.bounds and factor is not None:
                low, high = sorted((row.bounds[0] * factor, row.bounds[1] * factor))
                bounds = f"{low:.6g} to {high:.6g}"
            elif row.bounds:
                bounds = "-"
            elif row.status == "free":
                bounds = "default"
            unit = w.symbols(window.unit)
            tip = shown.why or (f"{row.name} in {unit}" + (
                f"; taken from the {row.origin} set" if row.origin not in ("", "project")
                else ""))
            self.table.setItem(index, 0, w.cell(names.parameter(shown.name), tip=tip, bold=True))
            self.table.setItem(index, 1, w.cell(value, editable, True, tip))
            self.table.setItem(index, 3, w.cell(
                bounds, row.status == "free" and factor is not None, tip=
                f"Lower and upper bound in {unit}, e.g. -500 500; empty for the default"))
            found = results.get(row.name)
            text = note = ""
            if found:
                problem_of_result = session.result_problem
                then = state.shown_as(problem_of_result, row.name, window.convention, window.unit)
                if then.factor is None:
                    text = "-"
                else:
                    text, error = w.with_error(found["value"] * then.factor,
                                               None if found["error"] is None
                                               else abs(found["error"] * then.factor))
                    if found["note"]:
                        error, note = "", found["note"]
                    text = w.plus_minus(text, error)
                if session.stale:
                    text += "  (old)"
                    note = f"{note}  (old)" if note else ""
            self.table.setItem(index, 4, w.cell(text))
            self.table.setItem(index, 5, w.cell(note, tip=note))
            noted = noted or bool(note)
            if row.status == "symmetry":
                self.table.setItem(index, 2, w.cell("symmetry"))
                continue
            choices = [("free", "free"), ("fixed", "fixed"), ("tied", "tied")]
            box = w.combo(f"fit {row.name}", choices, row.status,
                          lambda value, name=row.name: self._status(name, value),
                          f"Is {row.name} fitted, held at its value, or tied to others?")
            box.setMinimumContentsLength(5)
            self.table.setCellWidget(index, 2, box)
        self.table.setColumnHidden(5, not noted)
        self.table.resizeColumnsToContents()
        if window.selected_parameter in self.names:
            index = self.names.index(window.selected_parameter)
            self.table.setRangeSelected(QTableWidgetSelectionRange(index, 0, index, 5), True)
        if current[0] >= 0:                          # the keyboard stays where it was
            self.table.setCurrentCell(*current, QItemSelectionModel.SelectionFlag.NoUpdate)
        self.table.blockSignals(False)
        if missing:
            self.missing.setText("\"-\": no value in this convention. " + "; ".join(missing)
                                 + ". Choose another convention to see or change it.")
        self.missing.setVisible(bool(missing))

    def commit_cell(self) -> bool:
        """Take the text of an open cell editor and close it. False: it cannot be read."""
        editor = self.cells.editor
        if editor is None:
            return True
        self.table.commitData(editor)
        if self.cells.refused:
            editor.setFocus()
            return False
        self.table.closeEditor(editor, QAbstractItemDelegate.EndEditHint.NoHint)
        return True

    def drop_cell(self) -> None:
        """Close an open cell editor without taking its text."""
        if self.cells.editor is not None:
            self.table.closeEditor(self.cells.editor,
                                   QAbstractItemDelegate.EndEditHint.RevertModelCache)

    def editor_closed(self) -> None:
        if self.cells.refused:                       # dropped: its message goes with it
            self.cells.refused = False
            self.show_message("")
        self.window_.drafts_changed()
        self.window_.schedule_refresh()              # the table waited for the editor

    def apply_cell(self, name: str, column: int, text: str) -> None:
        """Take the typed value (column 1) or bounds (column 3); ValueError if unreadable."""
        window, session = self.window_, self.session
        factor = state.shown_as(session.problem(), name, window.convention, window.unit).factor
        text = text.strip()
        if column == 1:
            session.set_value(name, None if not text else _float(text) / factor)
            return
        words = text.replace("to", " ").replace(",", " ").split()
        if not text or text == "default":
            session.set_bounds(name, None, None)
        elif len(words) != 2:
            raise ValueError("write the bounds as two numbers, e.g. -500 500")
        else:
            low, high = sorted(_float(x) / factor for x in words)
            session.set_bounds(name, low, high)

    def _heading(self, text: str) -> None:
        index = self.table.rowCount()
        self.table.insertRow(index)
        self.names.append(None)
        item = w.cell(text, bold=True)
        item.setFlags(Qt.ItemFlag.ItemIsEnabled)
        item.setBackground(QColor(self.window_.colours["raised"]))
        self.table.setItem(index, 0, item)
        self.table.setSpan(index, 0, 1, 6)

    def _status(self, name: str, status: str) -> None:
        window = self.window_
        if not window.commit():
            window.schedule_refresh()
            return
        window.selected_parameter = name
        if status == "tied":
            window.ask_tie(name)
        else:
            window.attempt(lambda: self.session.set_status(name, status))

    def _selected(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if rows and self.names[rows[0].row()] is not None:
            name = self.names[rows[0].row()]
            if name != self.window_.selected_parameter:
                if not self.window_.commit():           # the settings of the old one stay
                    self.window_.schedule_refresh()
                    return
                self.window_.selected_parameter = name
                self.window_.refresh_inspector()


def _shown_sentence(text: str) -> str:
    """A sentence of a fit as the window shows it."""
    return w.sentence(w.minus(w.symbols(w.plain(text))))


def _float(text: str) -> float:
    try:
        value = float(text.strip().replace("\u2212", "-"))
    except ValueError:
        raise ValueError(f"{text!r} is not a number; write decimals with a point") from None
    if not np.isfinite(value):
        raise ValueError("the number must be finite")
    return value


class _Questions(QWidget):
    """What advice asks about the data: the sentences, and where a question has its answer in an
    entry, a button that leads there. Nothing is applied by itself."""

    def __init__(self, window):
        super().__init__()
        self.window_ = window
        box = w.column(self, 0, theme.XS)
        box.addWidget(w.section("Questions about the data"))
        self.text = w.label("", "banner-warn", selectable=True)
        self.text.setAccessibleName("questions about the data")
        box.addWidget(self.text)
        self.buttons = QWidget()
        self.row = w.column(self.buttons, 0, theme.XS)
        box.addWidget(self.buttons)
        box.addWidget(w.muted("These are questions, not findings: nothing is changed, and the "
                              "fit can be run as it is."))
        self.shown: tuple = ()
        self.hide()

    def set(self, lines: list[str], targets: list[tuple[str, str, str, str | None]]) -> None:
        self.text.set_messages([w.symbols(w.minus(line)) for line in lines])
        self.setVisible(bool(lines))
        if tuple(targets) == self.shown:
            return
        self.shown = tuple(targets)
        while (item := self.row.takeAt(0)) is not None:
            if item.widget() is not None:
                item.widget().deleteLater()
        line: list = []                          # two buttons side by side
        for words, page, name, step in targets:
            section = "site" if page == "site" else f"set:{self.window_.selected_set}"
            button = w.button(w.symbols(words), lambda s=section, n=name, k=step:
                              self.window_.go_to(s, n, k))
            line.append(button)
            if len(line) == 2:
                self._line(line)
                line = []
        if line:
            self._line(line)

    def _line(self, buttons: list) -> None:
        holder = QWidget()
        holder.setLayout(w.row(*buttons))
        self.row.addWidget(holder)


# ---------------------------------------------------------------- data

class DataPage(Page):
    """All data sets at a glance."""

    heading = "Data"

    def __init__(self, window):
        super().__init__(window)
        self.empty = w.label("")
        self.layout_.addWidget(self.empty)
        self.import_ = w.button("Import files...", window.import_dialog, "Spectra, magnetisation, "
                                "susceptibility, heat capacity, g values, levels (Ctrl+I)")
        buttons = w.row(self.import_, w.button("Type observed levels",
                                               lambda: window.show_section("levels"),
                                               "Energies of crystal-field levels"))
        self.layout_.addLayout(buttons)
        self.table = w.table("data sets", ["Name", "Kind", "Points", "File or source", "State"])
        self.table.cellDoubleClicked.connect(self._open)
        self.table.itemActivated.connect(lambda item: self._open(item.row(), 0))
        self.layout_.addWidget(self.table, 1000)
        self.layout_.addStretch(1)
        w.align_right(self.table, (2,))
        self.questions = _Questions(window)
        self.layout_.insertWidget(self.layout_.count() - 1, self.questions)
        self.rows: list[str] = []

    def refresh(self) -> None:
        session = self.session
        problem = session.problem()
        entries = []
        observed = len(state.observed_levels(problem))
        if problem.levels:
            entries.append(("levels", "Level energies", observed, "typed in the project", "ok"))
        for name in session.names:
            entry = session.entry(name)
            loaded = self.window_.ensure_loaded(name)
            kind = state.KIND_TITLES.get(entry["recipe"]["kind"], (entry["recipe"]["kind"],))[0]
            if loaded is None:
                points, what = "", "reading..."
            elif loaded.error:
                points, what = "", state.in_window(loaded.error)
            else:
                points, what = len(loaded.data), "ok"
            entries.append((name, kind, points, Path(entry["file"]).name, what))
        self.rows = [e[0] for e in entries]
        self.table.setRowCount(len(entries))
        for i, values in enumerate(entries):
            for j, value in enumerate(values):
                self.table.setItem(i, j, w.cell(value, number=j == 2, tip=str(value)))
        self.table.setVisible(bool(entries))
        messages = self.window_.questions()
        self.questions.set(state.data_questions(messages, session.names), [])
        w.set_primary(self.import_, not entries)
        self.empty.setText("" if entries else "No data yet: import a file, drop it on the window, "
                           "or type the levels.")
        self.empty.setVisible(not entries)

    def _open(self, row: int, _column: int) -> None:
        self.window_.show_section("levels" if self.rows[row] == "levels" else
                                  f"set:{self.rows[row]}")


class SetPage(Page):
    """One data set: its points (and the fit, if there is one)."""

    heading = "Data set"

    def __init__(self, window):
        super().__init__(window)
        self.problem_ = w.label("", "banner-error", selectable=True)
        self.layout_.addWidget(self.problem_)
        self.questions = _Questions(window)
        self.layout_.addWidget(self.questions)
        self.plot = DataPlot(window.colours)
        self.plot.before_export = window.commit
        self.plot.report_error = self.show_message
        self.plot.range_chosen.connect(self._range)
        self.layout_.addWidget(self.plot, 1)
        self.notes = w.label("", "banner-warn", selectable=True)
        self.layout_.addWidget(self.notes)
        self.information = w.label("", "banner-info", selectable=True)
        self.information.setAccessibleName("what was assumed for this data set")
        self.layout_.addWidget(self.information)
        self.name = ""

    def refresh(self) -> None:
        session, name = self.session, self.window_.selected_set
        self.name = name
        self.head.setText(name)
        loaded = self.window_.ensure_loaded(name)
        error, warnings, said = "", [], []
        asked, targets = [], []
        if loaded is None:
            self.plot.set_data(name, None, caption="Reading the file...")
        elif loaded.error:
            error = f"This data set cannot be read: {state.in_window(loaded.error)}"
            self.plot.set_data(name, None, caption="")
        else:
            data = loaded.data
            entry = session.entry(name)
            fit = self.window_.fit_of(name)
            caption = (f"{state.KIND_TITLES.get(data.kind, (data.kind,))[0]}, {len(data)} points"
                       + (", with the fit" if fit else ""))
            self.plot.set_data(name, state.plot_series(data), fit, caption)
            warnings, said = state.set_messages(data)
            warnings += [state.package_warning(t) for t in dict.fromkeys(loaded.warnings)]
            asked = state.questions_for(self.window_.questions(), name, session.names)
            targets = [t for line in asked
                       for t in state.advice_targets(entry, loaded.table, line)]
            warnings, said = ([w.sentence(w.plain(n).removeprefix(f"{name}: ")) for n in part]
                              for part in (warnings, said))
            if assumed := getattr(data, "assumed", None):
                said.append(f"Assumed: {'; '.join(assumed)}.")
            if not data.known:
                said.append("No sigma is given: the fit estimates it from the residuals of this "
                            "data set, and chi2 of this set then tests nothing.")
            self.plot.select.setEnabled(data.axis is not None and "columns" in entry["recipe"])
        self.questions.set(asked, list(dict.fromkeys(targets)))
        self.problem_.setText(w.sentence(w.symbols(error)))
        self.problem_.setVisible(bool(error))
        for label, lines in ((self.notes, warnings), (self.information, said)):
            label.set_messages([w.symbols(line) for line in lines])
            label.setVisible(bool(lines))

    def _range(self, low: float, high: float, keep: bool) -> None:
        self.window_.change(lambda: self.session.range_step(self.name, low, high, keep))


class LevelsPage(Page):
    heading = "Observed levels"

    def __init__(self, window):
        super().__init__(window)
        self.unit = w.combo("unit of the typed levels", [(w.symbols(u), u) for u in state.UNITS],
                            "cm^-1", self._unit, "Unit of the energies that you type")
        self.header.addWidget(w.muted("Unit"))
        self.header.addWidget(self.unit)
        self.layout_.addWidget(w.muted(
            "One line per multiplet: \"2F7/2: 0 231.3+-0.5 - 491.4@E1/2\". A minus sign alone "
            "marks a level that was not observed, +- gives its standard deviation, @ its irrep. "
            "Energies count from the ground level."))
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.setChildrenCollapsible(False)
        top = QWidget()
        box = w.column(top, 0, theme.XS)
        self.editor = QPlainTextEdit()
        self.editor.setAccessibleName("observed levels, one multiplet per line")
        self.editor.setPlaceholderText("2F7/2: 0 231.3 395.7 491.4\n2F5/2: 10321.2 10439.5")
        self.editor.setFont(style.mono())
        self.editor.setTabChangesFocus(True)
        self.editor.textChanged.connect(self._typed)
        box.addWidget(self.editor, 1)
        self.apply = w.button("Apply levels", self._apply, "Take the typed levels into the project "
                              "(Ctrl+Return)")
        self.apply.setShortcut("Ctrl+Return")
        box.addLayout(w.row(self.apply))
        splitter.addWidget(top)
        self.diagram = LevelDiagram(window.colours)
        splitter.addWidget(self.diagram)
        splitter.setSizes([theme.DIAGRAM_MIN, 2 * theme.DIAGRAM_MIN])
        splitter.setHandleWidth(theme.EDGE)
        self.layout_.addWidget(splitter, 1)
        self.current = "cm^-1"

    def refresh(self) -> None:
        session = self.session
        draft = self.window_.drafts.waiting.get(("levels",))
        text = draft.texts["text"] if draft else session.levels_text(self.current)
        if self.editor.toPlainText() != text:
            drafts.write(self.editor, text)
        locked = session.levels_locked
        self.editor.setReadOnly(locked)
        self.apply.setEnabled(not locked)
        if locked:
            self.show_message("These levels hold g values, which this form cannot express: edit "
                              "them in the project file.")
        self.unit.setCurrentIndex(self.unit.findData(self.current))
        self.window_.show_levels(self.diagram)

    def _typed(self) -> None:
        session, waiting = self.session, self.window_.drafts.waiting
        text, unit = self.editor.toPlainText(), self.current
        if text == session.levels_text(unit):
            waiting.pop(("levels",), None)
        else:
            waiting["levels",] = drafts.Draft(
                {"text": text}, lambda t: self.session.set_levels(t["text"], unit))
        self.window_.drafts_changed()

    def _unit(self, unit: str) -> None:
        if self.window_.commit():                           # typed in the old unit
            self.current = unit
        self.window_.schedule_refresh()

    def _apply(self) -> None:
        self.window_.drafts.commit(("levels",))


# ---------------------------------------------------------------- fit

class FitPage(Page):
    heading = "Fit"

    def __init__(self, window):
        super().__init__(window)
        self.blockers = w.label("", "banner-warn")
        self.blockers.setAccessibleName("what the fit still needs")
        self.layout_.addWidget(self.blockers)
        self.step = _NextStep(window)
        self.layout_.addWidget(self.step)
        self.what = w.label("")
        self.layout_.addWidget(self.what)
        self.run = w.button("Run fit", window.run_fit, "Start the fit (F5)", primary=True)
        self.stop = w.button("Stop", window.stop_fit, "Stop the fit now (Esc)")
        self.layout_.addLayout(w.row(self.run, self.stop))
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setAccessibleName("progress of the fit")
        self.layout_.addWidget(self.bar)
        self.state_ = w.label("", selectable=True)
        self.state_.setAccessibleName("state of the fit")
        self.layout_.addWidget(self.state_)
        self.error = w.label("", "banner-error", selectable=True)
        self.layout_.addWidget(self.error)
        self.said = w.label("", "banner-warn", selectable=True)
        self.said.setAccessibleName("warnings during the fit")
        self.layout_.addWidget(self.said)
        self.layout_.addSpacing(theme.S)
        self.layout_.addWidget(w.section("The same fit on the command line"))
        self.command = w.line("command line of this fit", read_only=True,
                              tip="Run this in the folder of the saved project")
        self.command.setFont(style.mono())
        self.layout_.addWidget(self.command)
        self.unsaved = w.muted("Save the project (Ctrl+S) to get the command: it reads the saved "
                               "file.")
        self.layout_.addWidget(self.unsaved)
        self.layout_.addStretch(1)

    def refresh(self) -> None:
        session = self.session
        blockers = session.blockers()
        self.blockers.set_messages([w.symbols(line) for line in blockers])
        self.blockers.setVisible(bool(blockers))
        self.step.refresh()
        problem = session.problem()
        free = [names.parameter(r.name) for r in session.parameter_rows() if r.status == "free"]
        sets = session.names + (["observed levels"] if problem.levels else [])
        count = f"{len(free)} free parameter{'' if len(free) == 1 else 's'}"
        self.what.setText(f"{count}: {', '.join(free) or 'none'}\n"
                          f"Data: {', '.join(sets) or 'none'}")
        running = session.running
        self.run.setEnabled(not running and not blockers)
        self.stop.setEnabled(running)
        self.error.setText(w.symbols(session.fit_error and f"The fit failed: {session.fit_error}"))
        self.error.setVisible(bool(session.fit_error))
        said = [state.package_warning(t) for t in session.fit_log]
        self.said.set_messages([w.symbols(t) for t in said])
        self.said.setVisible(bool(said) and (running or bool(session.fit_error)))
        saved = session.path is not None and not session.dirty
        self.command.setText(state.command_text(session.path.name, self.window_.fit_options())
                             if saved else "")
        self.command.setCursorPosition(0)
        self.command.setVisible(saved)
        self.unsaved.setVisible(not saved)
        self.progress()

    def progress(self) -> None:
        """Called while the fit runs."""
        session = self.session
        job, found = session.job, session.progress
        self.bar.hide()                              # shown only for progress that is known
        if session.running:
            if found is None:
                text = "Searching for start points..."
            else:
                done, total, lowest = found
                self.bar.setRange(0, total)
                self.bar.setValue(done)
                self.bar.setVisible(job is not None and done < total)
                text = f"Refined start {done} of {total}; best chi2 so far {chi2_text(lowest)}"
                if done >= total:
                    text = f"Working out errors; best chi2 {chi2_text(lowest)}"
            text += f". {job.elapsed:.0f} s"
        elif job is None:
            text = "No fit has run in this session." if session.result is None else ""
        elif self.window_.stopped:
            text = f"Stopped after {job.elapsed:.1f} s. Nothing was changed."
        elif session.fit_error:
            text = ""
        elif session.result is not None and job.ended is not None:
            result = session.result
            text = (f"Finished in {job.elapsed:.1f} s: chi2 = {chi2_text(result.chi2)}, dof = "
                    f"{result.dof}. See Result.")
        else:
            text = "Stopped."
        self.state_.setText(w.symbols(text))


# ---------------------------------------------------------------- result

def _part() -> tuple:
    """(widget, its column) of one tab."""
    out = QWidget()
    box = w.column(out, 0, theme.S)
    box.setContentsMargins(0, theme.M, 0, 0)
    return out, box


class ResultPage(Page):
    heading = "Result"

    def __init__(self, window):
        super().__init__(window)
        self.unit, self.convention = selectors(window)
        self.selectors = [w.muted("Unit"), self.unit, w.muted("Convention"), self.convention]
        for widget in self.selectors:
            self.header.addWidget(widget)
        self.empty = w.label("")
        self.layout_.addWidget(self.empty)
        self.start = _NextStep(window, run=True)
        self.layout_.addWidget(self.start)
        # what the result claims comes first, then what needs attention; what was assumed has a tab
        self.claim = w.label("", "banner-info", selectable=True)
        self.claim.setAccessibleName("state of the result")
        self.layout_.addWidget(self.claim)
        self.warnings = w.label("", "banner-warn", selectable=True)
        self.warnings.setAccessibleName("warnings of the fit")
        self.layout_.addWidget(self.warnings)
        self.cause = QWidget()                       # shown where a set is missed
        self.cause.setLayout(w.row(w.button(
            "Look for the cause of the misfit", self._to_cause,
            "Try known mistakes on the data and search again", name="look for the cause")))
        self.layout_.addWidget(self.cause)
        self.which = QWidget()                       # with several solutions: which one is shown
        box = w.column(self.which, 0, theme.XS)
        self.choose = w.combo("solution shown", [], None, self._choose)
        self.choose.setMinimumContentsLength(14)
        box.addLayout(w.row(w.muted("Solution shown"), self.choose))
        self.choose_line = w.label("")
        box.addWidget(self.choose_line)
        self.layout_.addWidget(self.which)
        self.tabs = _Tabs()
        self.tabs.setAccessibleName("parts of the result")
        self.tabs.tabBar().setAccessibleName("parts of the result")
        self.layout_.addWidget(self.tabs, 1000)
        self.layout_.addStretch(1)

        self.parameters = w.table("result parameters", ["Parameter", "Value \u00b1 error", "Note",
                                                      "Error without enlargement"])
        self.parameters.setItemDelegateForColumn(1, w.Aligned(self.parameters))
        holder, box = _part()
        self.under = w.muted("")
        box.addWidget(self.under)
        box.addWidget(self.parameters, 1000)
        self.equal = w.label("", selectable=True)
        self.equal.setAccessibleName("other parameter sets with the same calculated values")
        box.addWidget(self.equal)
        self.misfit = w.label("")
        box.addWidget(self.misfit)
        box.addWidget(w.section("\u03c7\u00b2 of each data set"))
        self.whole = w.muted("")
        box.addWidget(self.whole)
        self.sets = w.table("chi2 of each data set", ["Data set", "Points", "\u03c7\u00b2",
                                                      "\u03c7\u00b2 per point", "Note"])
        w.align_right(self.sets, (1, 2, 3))
        box.addWidget(self.sets, 1000)
        box.addStretch(1)
        self.tabs.addTab(holder, "Parameters")

        others, box = _part()
        self.alike = w.muted("")
        box.addWidget(self.alike)
        self.minima = w.table("solutions that fit the data", ["Solution", "\u03c7\u00b2"])
        self.minima.itemSelectionChanged.connect(self._picked)
        box.addWidget(self.minima, 1000)
        self.use = w.button("Use as start values", self._use,
                            "Make the chosen solution the start values of the next fit; a local "
                            "fit from the start values then refines that solution")
        self.more = w.button("Show all", self._more, "Show every solution, or only the first "
                             f"{state.FEW}")
        self.count = w.muted("")
        box.addLayout(w.row(self.use, self.more, self.count))
        box.addStretch(1)
        self.others = self.tabs.addTab(others, "Solutions")

        data, box = _part()
        self.data_tab = data
        self.choice = w.combo("data set of the plot", [], None, lambda _: self._plot())
        self.choice.setMinimumContentsLength(20)
        box.addLayout(w.row(w.muted("Data set"), self.choice))
        self.plot = DataPlot(window.colours, selectable=False)
        self.plot.before_export = window.commit
        self.plot.report_error = self.show_message
        box.addWidget(self.plot, 1000)
        self.levels = w.table("observed and calculated levels",
                              ["Level", "Observed", "Calculated", "Calc. - obs.", "Irrep"])
        w.align_right(self.levels, (1, 2, 3))
        box.addWidget(self.levels, 1000)
        self.level_numbers = w.muted("")
        box.addWidget(self.level_numbers)
        self.matched = w.table("observed lines and the calculated lines they are compared with",
                               ["Line", "Field", "Obs.", "Calc.", "Diff.", "Levels"])
        w.align_right(self.matched, (0, 2, 3, 4))
        self.matched.setMinimumHeight(7 * theme.ROW)                # six lines and the heads
        box.addWidget(self.matched, 1000)
        self.matching = w.muted("Levels are numbered from 0, the lowest; in a field a, b, ... are "
                                "the states of a level, the lowest first. A line goes to the "
                                "nearest calculated line; \"(file)\": the file assigns it.")
        self.matching.setToolTip("Diff.: calculated minus observed. A curve follows its two "
                                 "states by their order in energy, so it bends where states "
                                 "cross.")
        box.addWidget(self.matching)
        box.addStretch(1)
        self.tabs.addTab(data, "Data and fit")
        self.tall = False
        self.tabs.currentChanged.connect(lambda _: self._height())

        self.diagram = LevelDiagram(window.colours, heading=False)   # the tab says it
        self.tabs.addTab(self.diagram, "Levels")

        information, box = _part()
        self.determine = w.muted("")
        box.addWidget(self.determine)
        self.information = w.table("which data determine what", ["Parameter", "all data"])
        box.addWidget(self.information, 1000)
        box.addStretch(1)
        self.informations = self.tabs.addTab(information, "By data set")

        correlations, box = _part()
        self.correlations = w.table("correlations of the parameters", ["Parameter"])
        box.addWidget(self.correlations, 1000)
        box.addStretch(1)
        self.correlated = self.tabs.addTab(correlations, "Correlations")

        assumed, box = _part()
        self.notes = w.label("", selectable=True)
        self.notes.setAccessibleName("assumptions of the fit")
        box.addWidget(self.notes)
        box.addStretch(1)
        self.assumed = self.tabs.addTab(assumed, "Assumptions")

        self._causes_tab()

        report, box = _part()
        self.printed = w.muted("")
        box.addWidget(self.printed)
        self.report = QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setAccessibleName("full text of the result")
        self.report.setFont(style.mono())
        self.report.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.report.setTabChangesFocus(True)
        box.addWidget(self.report, 1)
        self.tabs.addTab(report, "Full text")
        # the order of Tab: what another tab shows was not there when it was last set
        self.tabs.currentChanged.connect(lambda _: self.window_._tab_order())
        self.written = ""                             # what the full text shows
        self.solutions: list = []                     # parameters of each listed solution
        self.of = None                                # the result that `shown` counts in
        self.shown = 0                                # the solution chosen, 0: the best
        self.viewed = 0                               # the solution the tabs show
        self.mark = ""                                # what that one is, if it is not the first
        self.everything = False                       # are all solutions listed?
        self.current = None                           # its result

    # ------------------------------------------------------------ the cause of a misfit
    def _causes_tab(self) -> None:
        causes, box = _part()
        box.addWidget(w.muted("Tries known mistakes (units, amounts, the ion) on the data and "
                              "searches all of them again, for up to two minutes. Nothing is "
                              "changed: what comes out says what to check."))
        self.search = w.button("Search for the cause", self.window_.run_explain,
                               name="search for the cause")
        self.halt = w.button("Stop", self.window_.stop_explain, "Stop the search (Esc)",
                             name="stop the search")
        box.addLayout(w.row(self.search, self.halt))
        self.elapsed = w.label("")
        self.elapsed.setAccessibleName("state of the search")
        box.addWidget(self.elapsed)
        self.found = QWidget()
        self.found.setAccessibleName("what the search found")
        self.found_box = w.column(self.found, 0, theme.S)
        box.addWidget(self.found)
        self.explain_said = w.label("", "banner-warn", selectable=True)
        box.addWidget(self.explain_said)
        self.cannot = w.muted(_CANNOT)                # always to be seen
        self.cannot.setAccessibleName("what the search cannot recognise")
        box.addWidget(self.cannot)
        box.addStretch(1)
        self.causes = causes
        self.tabs.addTab(causes, "Misfit cause")
        self.found_shown: list | None = []

    def _to_cause(self) -> None:
        self.tabs.setCurrentWidget(self.causes)
        self.window_.run_explain()

    def searching(self) -> None:
        """Called while the search runs, and after it."""
        session = self.session
        job, running = session.explaining, session.explaining_now
        stale = session.stale
        self.search.setEnabled(session.result is not None and not running and not stale)
        self.halt.setEnabled(running)
        if running:
            text = f"Searching... {job.elapsed:.0f} s of at most {state.EXPLAIN_SECONDS:.0f} s"
        elif session.explain_error:
            text = w.sentence(w.symbols(w.plain(session.explain_error)))
        elif session.explanation is not None:
            text = (f"Searched in {job.elapsed:.1f} s." if job is not None else "")
        else:
            text = "Not searched yet."
        if stale:
            text += " The result is out of date: run the fit again before searching."
        self.elapsed.setText(text)
        said = [state.package_warning(t) for t in dict.fromkeys(session.explain_log)]
        self.explain_said.set_messages([w.symbols(t) for t in said])
        self.explain_said.setVisible(bool(said))

    def _explanation(self) -> None:
        """The sentences of explain, those with "either ... or ..." with their choices as
        equals."""
        found = self.session.explanation
        self.searching()
        if found == self.found_shown:
            return
        self.found_shown = found
        while (item := self.found_box.takeAt(0)) is not None:
            if item.widget() is not None:
                item.widget().hide()
                item.widget().deleteLater()
        for said in found or []:
            if said == _CANNOT:
                continue
            head, choices, tail = state.explain_choices(said)
            self.found_box.addWidget(w.label(_shown_sentence(head), selectable=True))
            for choice in choices:
                holder = QWidget()
                box = w.column(holder, 0, 0)
                box.setContentsMargins(theme.L, 0, 0, 0)
                label = w.label(w.minus(w.symbols(w.plain(choice))), selectable=True)
                label.setAccessibleName("one possible cause")
                box.addWidget(label)
                self.found_box.addWidget(holder)
            if tail:
                self.found_box.addWidget(w.label(_shown_sentence(tail), selectable=True))

    def refresh(self) -> None:
        session, window = self.session, self.window_
        result = session.result
        self.tabs.setVisible(result is not None)
        for widget in self.selectors:
            widget.setVisible(result is not None)
        if result is None:
            self.of = self.current = None
            self.empty.setText("No result yet. A fit gives the parameters with their errors, "
                               "data against fit and which data determine what.")
            self.empty.show()
            self.start.refresh()
            for widget in (self.claim, self.warnings, self.cause, self.which):
                widget.hide()
            return
        self.empty.hide()
        self.start.hide()
        problem = session.result_problem
        show_selectors(window, self.unit, self.convention, problem)
        if result is not self.of:
            self.of, self.shown, self.everything = result, 0, False
        current = self._current(result)
        self.current = current
        # the banners speak of the solution that the tabs show, with its own sentence
        role, icon = state.tone(current)
        if (self.claim.property("role"), self.claim.property("icon")) != (f"banner-{role}", icon):
            self.claim.setProperty("role", f"banner-{role}")
            self.claim.setProperty("icon", icon)
            self.claim.style().unpolish(self.claim)
            self.claim.style().polish(self.claim)
        self.claim.set_messages([_shown_sentence(state.claim(current)[1])])
        self.claim.show()
        warnings, notes = state.messages(current)
        if why := session.stale_why:
            warnings.insert(0, f"Out of date. {why} No curve is drawn and no report is written "
                               "until then.")
        extra = state.extra_warnings(session.fit_log, [*current.warnings, *warnings, *notes])
        self.warnings.set_messages([_shown_sentence(t) for t in warnings]
                                   + [w.symbols(t) for t in extra])
        self.warnings.setVisible(bool(warnings or extra))
        missed = not result.stopped and (bool(result.misfit)
                                         or state.claim(result)[0] == "failed")
        self.cause.setVisible(missed and not session.stale and session.explanation is None
                              and not session.explaining_now)
        self._explanation()
        self.notes.set_messages([_shown_sentence(t) for t in notes])
        self.tabs.setTabVisible(self.assumed, bool(notes))
        self.tabs.setTabVisible(self.tabs.indexOf(self.causes), bool(
            missed or session.explanation is not None or session.explaining_now
            or session.explain_error))
        self._parameters(current, problem)
        self._sets(current)
        self.parameters.setMinimumHeight(self.parameters.sizeHint().height())   # all rows
        self.sets.setMinimumHeight(                     # several rows stay in view: the page
            theme.ROW * (min(self.sets.rowCount(), theme.TABLE_ROWS) + 1) + theme.S)
        self.tabs.updateGeometry()                      # scrolls before a tab closes up
        sets = [s.name for s in current.problem.data if s.name in current.curves()]
        if len(sets) < len(current.sets):
            sets.append("levels")
        chosen = self.choice.currentData()
        self.choice.clear()
        for name in sets:
            self.choice.addItem(name, name)
        self.choice.setCurrentIndex(max(self.choice.findData(chosen), 0))
        self._plot()
        window.show_levels(self.diagram, current,
                           f"Calculated with the parameters of solution {self.viewed + 1}, "
                           f"{self.mark}." if self.viewed else "")
        failed = state.claim(current)[0] in ("failed", "unfinished")  # no errors to tabulate
        self.tabs.setTabVisible(self.informations, not failed)
        self.tabs.setTabVisible(self.correlated, not failed)
        self._information(current, problem)
        self._correlations(current, problem)
        self._solutions(result)
        self.printed.setText("As the command line prints it"
                             + (" for the best solution" if self.which.isVisibleTo(self) else "")
                             + ": cm\u207b\u00b9 and the starkfield convention, whatever is chosen "
                             "above.")
        if (text := result.summary()) != self.written:     # keeps scroll and selection
            self.written = text
            self.report.setPlainText(text)

    def _current(self, result):
        """The result that the tabs show: the best, or the chosen one of several solutions."""
        self.mark = "not the best"
        self.viewed = 0
        several = result.state == "several" and len(result.solutions) > 1
        self.which.setVisible(several)
        if not several:
            return result
        count = len(result.solutions)
        self.choose.blockSignals(True)
        self.choose.clear()
        for i in range(count):
            self.choose.addItem("1, the best" if not i else str(i + 1), i)
        self.choose.setCurrentIndex(self.shown)
        self.choose.blockSignals(False)
        if not self.shown:
            self.choose_line.setText(f"Solution 1 of {count}: the best.")
            return result
        number = self.shown + 1
        other = self.window_.solution_of(result, self.shown)
        if other is None:
            self.choose_line.setText(f"Computing solution {number}; the tabs still show "
                                     "solution 1.")
        elif isinstance(other, str):
            self.choose_line.setText(f"Solution {number} cannot be computed: {other} The tabs "
                                     "show solution 1.")
        else:
            worse = result.solutions[self.shown]["chi2"] - result.chi2
            if abs(result.solutions[self.shown]["distance"]) <= state.SAME:   # as the banner
                self.mark = "which fits equally well"
                how = ". It fits as well as solution 1."
            else:
                how = (f", not the best: its \u03c7\u00b2 is {'higher' if worse > 0 else 'lower'} "
                       f"by {abs(worse):.3g}.")
            self.viewed = self.shown
            self.choose_line.setText(w.minus(f"The tabs show solution {number} of {count}{how} "
                                             "Reports and scripts always show solution 1."))
            return other
        return result

    def _choose(self, index: int) -> None:
        if index is not None and index != self.shown:
            self.shown = index
            self.window_.schedule_refresh()

    def _picked(self) -> None:
        if (row := self.minima.currentRow()) >= 0:
            self._choose(row)

    def _shown(self, problem, name: str) -> state.Shown:
        return state.shown_as(problem, name, self.window_.convention, self.window_.unit)

    def _parameters(self, result, problem) -> None:
        window, table = self.window_, self.parameters
        unit, old = w.symbols(window.unit), ", old" if self.session.stale else ""
        found = state.parameter_results(result)
        kind = state.claim(result)[0]
        head = "Value" if kind in ("failed", "unfinished") else "Value \u00b1 error"
        table.horizontalHeaderItem(1).setText(f"{head} ({unit}{old})")
        table.setRowCount(len(found))
        missing, noted = [], False
        for i, row in enumerate(found):
            shown = self._shown(problem, row["name"])
            text, note, alone = "-", "", ""
            if shown.factor is None:
                missing.append(shown.why)
            else:
                value, error = w.with_error(row["value"] * shown.factor,
                                            None if row["error"] is None
                                            else abs(row["error"] * shown.factor))
                note = row["note"]
                text = w.plus_minus(value, "" if note else error)
                own = ""
                if "." in row["name"]:                 # a width of a data set: its own unit
                    own = w.symbols(_unit(result, row["name"]))
                    text += f" {own}" if own != unit else ""
                if row["unscaled"] is not None and error and not note:
                    plain_ = w.with_error(row["value"] * shown.factor,
                                          abs(row["unscaled"] * shown.factor))[1]
                    alone = f"\u00b1 {plain_}" + (f" {own}" if own not in ("", unit) else "")
            noted = noted or bool(note)
            name = names.parameter(shown.name)
            for j, value in enumerate((name, text, note, alone or "-")):
                table.setItem(i, j, w.cell(value, bold=j == 0, number=j == 3,
                                           tip=shown.why or (row["name"] if not j else value)))
        table.setColumnHidden(2, not noted)
        table.setColumnHidden(3, not (result.misfit and kind not in ("failed", "unfinished")))
        lines = [f"Crystal-field parameters in the {window.convention} convention."
                 + (" \"-\": no value in this convention (" + "; ".join(missing) + ")."
                    if missing else "")]
        if kind in ("failed", "unfinished"):
            lines.append(f"No error bars: {state.no_fit(self.of)}.")
        elif state.claim(self.of)[0] == "several":
            count = len(self.of.solutions)
            lines.append(f"Solution {self.viewed + 1} of {count}, "
                         f"{self.mark if self.viewed else 'the best'}; the errors hold only "
                         "around it.")
        if problem.k != 1.0:
            lines.append(f"Orbital reduction k = {problem.k:g}, held fixed.")
        self.under.setText(" ".join(lines))
        said = "" if self.viewed else state.equivalent_note(self.of)
        self.equal.setText(w.minus(said))
        self.equal.setVisible(bool(said))
        note = state.misfit_note(result)
        self.misfit.setText(f"{note} The last column has the errors without this." if note
                            else "")
        self.misfit.setVisible(bool(note))
        table.resizeColumnsToContents()

    def _sets(self, result) -> None:
        """chi2 of each data set: many easy points must not hide one bad set."""
        self.whole.setText(w.minus(" ".join(state.chi2_notes(result))))
        self.whole.setVisible(bool(self.whole.text()))
        table, rows = self.sets, state.set_chi2(result)
        table.setRowCount(len(rows))
        for i, row in enumerate(rows):
            per = "-" if row["per_point"] is None else w.number(row["per_point"], 3)
            values = (row["name"], row["points"], w.minus(chi2_text(row["chi2"], 4)), per,
                      row["note"])
            for j, value in enumerate(values):
                table.setItem(i, j, w.cell(value, bold=j == 0, number=0 < j < 4, tip=str(value)))
        table.setColumnHidden(4, not any(r["note"] for r in rows))
        table.resizeColumnsToContents()

    def _matched(self, result, name: str) -> None:
        """Which calculated line each observed line of a set is compared with."""
        table, rows = self.matched, state.line_table(result, name)
        data = next(s for s in result.problem.data if s.name == name)
        unit, field = w.symbols(data.unit), any(r["B"] for r in rows)
        for column, text in ((2, "Obs."), (3, "Calc."), (4, "Diff.")):
            table.horizontalHeaderItem(column).setText(f"{text} ({unit})")
        table.setRowCount(len(rows))
        for i, row in enumerate(rows):
            at = f"{w.number(row['B'], 6)} T, {row['direction']}" if row["B"] else "0"
            values = [row["line"], at, w.number(row["observed"], 7),
                      w.number(row["calculated"], 7),
                      w.number(state.no_rounding(row["calculated"] - row["observed"]), 3),
                      f"{row['states'][0]} \u2192 {row['states'][1]}"
                      + (" (file)" if row["given"] else "")]
            for j, value in enumerate(values):
                table.setItem(i, j, w.cell(value, number=j in (0, 2, 3, 4), tip=str(value)))
        table.setColumnHidden(1, not field)
        table.resizeColumnsToContents()

    def _height(self) -> None:
        """Room for the table of the lines, on its tab only: the page then scrolls."""
        shown = self.tall and self.tabs.currentWidget() is self.data_tab
        self.data_tab.setMinimumHeight(theme.LINES_TAB if shown else 0)

    def _plot(self) -> None:
        session, result, name = self.session, self.current, self.choice.currentData()
        if result is None or name is None:
            return
        data = next((s for s in result.problem.data if s.name == name), None)
        stale = session.stale
        lines = data is not None and data.kind == "lines" and not stale
        for widget in (self.matched, self.matching):
            widget.setVisible(lines)
        self.tall = lines
        self._height()
        if lines:
            self._matched(result, name)
        fit = None if stale else self.window_.fit_of(name, result)
        if data is not None and stale:                 # the data as they are now, without a fit
            loaded = (self.window_.ensure_loaded(name) if name in session.names else None)
            data = None if loaded is None else loaded.data
            self.plot.setVisible(data is not None)
            self.levels.hide()
            self.level_numbers.hide()
            if data is not None:
                self.plot.set_data(name, state.plot_series(data), None, f"{name}: data only")
            return
        is_curve = data is not None and fit is not None
        said = "" if is_curve or stale or name != "levels" else state.level_summary(result,
                                                                                self.window_.unit)
        self.level_numbers.setText(w.symbols(said))
        self.level_numbers.setVisible(bool(said))
        self.plot.setVisible(is_curve)
        self.levels.setVisible(not is_curve)
        if is_curve:
            other = f", solution {self.viewed + 1}, {self.mark}" if self.viewed else ""
            self.plot.set_data(name, state.plot_series(data), fit,
                               f"{state.KIND_TITLES.get(data.kind, (data.kind,))[0]}: {name}{other}")
            return
        unit = self.window_.unit
        factor = unit_factor("cm^-1", unit)
        rows = [r for r in result.table() if r["label"].startswith(f"{name}: ")]
        self.levels.setHorizontalHeaderLabels(
            ["Level", f"Observed ({w.symbols(unit)})", "Calculated", "Calc. - obs.", "Irrep"])
        self.levels.setRowCount(len(rows))
        for i, row in enumerate(rows):
            values = [row["label"].removeprefix(f"{name}: "),
                      w.number(row["observed"] * factor, 7),
                      "-" if stale else w.number(row["calculated"] * factor, 7),
                      "-" if stale else w.number(state.no_rounding(row["difference"]) * factor, 3),
                      row["irrep"] or ""]
            for j, text in enumerate(values):
                self.levels.setItem(i, j, w.cell(text, number=j in (1, 2, 3)))

    def _information(self, result, problem) -> None:
        headers, rows = state.information(result)
        table = self.information
        table.setColumnCount(len(headers) + 1)
        table.setHorizontalHeaderLabels(["Parameter", *headers])
        table.setRowCount(len(rows))
        w.align_right(table, range(1, len(headers) + 1))
        beside = (", or in the unit beside the name," if any("." in n for n, _ in rows) else "")
        self.determine.setText(
            f"Standard error in {w.symbols(self.window_.unit)}{beside} with all data, and without "
            "one data set (to first order, without a new fit). \"Not determined\": those data "
            "leave it open.")
        for i, (name, errors) in enumerate(rows):
            shown = self._shown(problem, name)
            own = f" [{w.symbols(_unit(result, name))}]" if "." in name else ""   # its own unit
            table.setItem(i, 0, w.cell(names.parameter(shown.name) + own, bold=True,
                                       tip=shown.why or name))
            for j, error in enumerate(errors, 1):
                if shown.factor is None:
                    text = "-"
                elif np.isfinite(error):
                    text = w.number(abs(error * shown.factor), 2)
                else:
                    text = "not determined"
                table.setItem(i, j, w.cell(text, number=np.isfinite(error), tip=shown.why))
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        table.horizontalHeader().setStretchLastSection(False)

    def _correlations(self, result, problem) -> None:
        errors = result.errors
        kept = [n for n in result.free if np.isfinite(errors[n])]
        indices = [result.free.index(n) for n in kept]
        shown = [self._shown(problem, n) for n in kept]
        table = self.correlations
        table.setColumnCount(len(kept) + 1)
        table.setHorizontalHeaderLabels(["Parameter", *(names.parameter(s.name) for s in shown)])
        table.setRowCount(len(kept))
        matrix = result.correlations
        accent = QColor(self.window_.colours["select"])
        base = QColor(self.window_.colours["window"])
        w.align_right(table, range(1, len(shown) + 1))
        for i, a in enumerate(indices):
            table.setItem(i, 0, w.cell(names.parameter(shown[i].name), bold=True,
                                       tip=shown[i].why or kept[i]))
            for j, b in enumerate(indices):
                fa, fb = shown[i].factor, shown[j].factor
                if fa is None or fb is None:
                    table.setItem(i, j + 1, w.cell("-", number=True,
                                                   tip=shown[i].why or shown[j].why))
                    continue
                value = float(matrix[a, b]) * np.sign(fa * fb)    # a negative factor flips it
                text = f"{value:+.2f}" if round(value, 2) else "0.00"       # never "-0.00"
                item = w.cell(text, number=True,
                              tip=w.minus(f"{shown[i].name} and {shown[j].name}: "
                                          f"{round(value, 3) + 0.0:+.3f}"))
                share = min(abs(value), 1.0)
                item.setBackground(QColor(*(round(x + share * (y - x)) for x, y in
                                            zip(base.getRgb()[:3], accent.getRgb()[:3]))))
                table.setItem(i, j + 1, item)
        table.horizontalHeader().setStretchLastSection(False)

    def _solutions(self, result) -> None:
        """The table of the solutions that the fit names. The first few, and all on request."""
        window = self.window_
        found = result.solutions if result.state == "several" else []
        self.solutions = [s["params"] for s in found]
        self.tabs.setTabVisible(self.others, bool(found))
        if not found:
            return
        problem = self.session.result_problem
        unit = w.symbols(window.unit)
        free = result.free
        shown = [self._shown(problem, n) for n in free]
        total = len(found)
        self.alike.setText(f"{total} solutions {state.alike(result)}. The best is listed first; "
                           "choosing one shows its parameters, levels and curves in the other "
                           f"tabs. Parameters in {unit}.")
        chosen = self.shown
        limit = total if self.everything or chosen >= state.FEW else min(total, state.FEW)
        self.more.setVisible(total > state.FEW)
        self.count.setVisible(total > state.FEW)
        self.more.setText(f"Show only the first {state.FEW}" if limit == total
                          else f"Show all {total}")
        self.count.setText(f"{limit} of {total} shown")
        found = found[:limit]
        factor = unit_factor("cm^-1", window.unit)
        extra = state.MISFIT_COLUMNS if result.misfit else ()
        with_g = any(s["g"] is not None for s in found)
        headers = ["Solution", "\u03c7\u00b2", *(key for key, _ in extra),
                   *(f"{names.parameter(n)} [{w.symbols(_unit(result, n))}]" if "." in n
                     else names.parameter(s.name)
                     for n, s in zip(free, shown)), f"Lowest levels ({unit})",
                   *(["Ground |g| along x, y, z"] if with_g else [])]
        numbers = 2 + len(extra) + len(free)              # columns 1 to numbers - 1
        table = self.minima
        table.blockSignals(True)
        table.setColumnCount(len(headers))
        table.setHorizontalHeaderLabels(headers)
        for j, (_, tip) in enumerate(extra, 2):
            table.horizontalHeaderItem(j).setToolTip(w.symbols(tip))
        w.align_right(table, range(1, numbers))
        table.setRowCount(len(found))
        for i, solution in enumerate(found):
            values = [i + 1, chi2_text(solution["chi2"])]
            for key, _ in extra:                          # of the best: nothing to compare
                value = solution[key]
                values.append("-" if not i else "\u221e" if value == np.inf
                              else chi2_text(value, 3))
            for name, s in zip(free, shown):
                value = solution["params"].get(name)
                values.append("-" if value is None or s.factor is None else
                              w.number(value * s.factor, 6))
            lowest = sorted({round(e * factor, 1) + 0.0 for e in solution["levels"]})[:8]
            values.append(", ".join(f"{e:g}" for e in lowest))
            if with_g:
                g = solution["g"]
                values.append("-" if g is None else ", ".join(f"{v:.3f}" for v in g))
            for j, text in enumerate(values):
                tip = w.symbols(extra[j - 2][1]) if 2 <= j < 2 + len(extra) else str(text)
                table.setItem(i, j, w.cell(text, number=0 < j < numbers, tip=tip))
        table.resizeColumnsToContents()                    # the table scrolls sideways if need be
        table.horizontalHeader().setStretchLastSection(False)
        table.setCurrentCell(min(chosen, len(found) - 1), 0)
        table.selectRow(min(chosen, len(found) - 1))
        table.blockSignals(False)
        self.use.setEnabled(not self.session.stale)

    def _more(self) -> None:
        self.everything = self.minima.rowCount() < len(self.solutions)
        if not self.everything:                  # back to the first few: one of them is chosen
            if self.shown >= state.FEW:
                self.shown = 0
            if self.minima.currentRow() >= state.FEW:
                self.minima.setCurrentCell(0, 0)
        self.window_.schedule_refresh()

    def _use(self) -> None:
        row = self.minima.currentRow()
        if 0 <= row < len(self.solutions):
            values = self.solutions[row]
            if self.window_.change(lambda: self.session.use_as_start(values)):
                self.window_.statusBar().showMessage(
                    f"Solution {row + 1} is now the start of the next fit (F5).", 8000)


# ---------------------------------------------------------------- prediction

class PredictPage(Page):
    """What starkfield.predict says of a measurement: its curves, numbers, warnings and notes."""

    heading = "Prediction"

    def __init__(self, window):
        super().__init__(window)
        self.source = w.muted("")
        self.source.setAccessibleName("where the parameters come from")
        self.layout_.addWidget(self.source)
        self.predict = w.button("Predict", window.run_prediction, "Calculate the quantity at the "
                                "conditions on the right", primary=True)
        self.stop = w.button("Stop", window.stop_prediction, "Stop the calculation (Esc)",
                             name="stop the prediction")
        self.layout_.addLayout(w.row(self.predict, self.stop))
        self.state_ = w.label("", selectable=True)
        self.state_.setAccessibleName("state of the prediction")
        self.layout_.addWidget(self.state_)
        self.error = w.label("", "banner-error", selectable=True)
        self.error.setAccessibleName("why there is no prediction")
        self.layout_.addWidget(self.error)
        self.old = w.label("", "banner-warn", selectable=True)
        self.layout_.addWidget(self.old)
        self.warnings = w.label("", "banner-warn", selectable=True)
        self.warnings.setAccessibleName("warnings of the prediction")
        self.layout_.addWidget(self.warnings)
        self.choice = w.combo("table of the prediction", [], None, lambda _: self._table())
        self.choice.setMinimumContentsLength(24)
        self.chooser = QWidget()
        self.chooser.setLayout(w.row(w.muted("Table"), self.choice))
        self.layout_.addWidget(self.chooser)
        self.plot = PredictionPlot(window.colours)
        self.layout_.addWidget(self.plot, 1000)
        self.said = w.muted("")                        # what a plot says in words
        self.said.setAccessibleName("summary of the prediction")
        self.layout_.addWidget(self.said)
        self.numbers = QPlainTextEdit()                 # levels and g values: tables
        self.numbers.setReadOnly(True)
        self.numbers.setAccessibleName("numbers of the prediction")
        self.numbers.setFont(style.mono())
        self.numbers.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.numbers.setTabChangesFocus(True)
        self.layout_.addWidget(self.numbers)
        self.notes = w.label("", "banner-info", selectable=True)
        self.notes.setAccessibleName("notes of the prediction")
        self.layout_.addWidget(self.notes)
        self.save = w.button("Save numbers (CSV)...", window.export_prediction_dialog,
                             "One CSV file per table, and the notes, in a folder")
        self.picture = w.button("Save picture...", window.save_picture_dialog, "SVG or PNG")
        self.report = w.check("Put it in the report", False, self._report,
                              "A section with these curves and numbers in the HTML report of the "
                              "fit (Ctrl+E)", "put the prediction in the report")
        self.saving = QWidget()
        self.saving.setLayout(w.row(self.save, self.picture, self.report))
        self.layout_.addWidget(self.saving)
        self.why_not = w.muted("")
        self.why_not.setAccessibleName("why the report does not hold it")
        self.layout_.addWidget(self.why_not)
        self.layout_.addStretch(1)
        self.of = None                                  # the prediction that is drawn

    def _report(self, on: bool) -> None:
        self.window_.change(lambda: self.session.set_prediction(in_report=on))

    def refresh(self) -> None:
        session = self.session
        self.source.setText(session.prediction_source()[1])
        running = session.predicting_now
        self.predict.setEnabled(not running)
        self.stop.setEnabled(running)
        error = session.prediction_error
        self.error.setText(w.sentence(w.symbols(w.plain(error))))
        self.error.setVisible(bool(error))
        found = session.prediction
        self.old.setText(session.prediction_stale)
        self.old.setVisible(bool(session.prediction_stale))
        warnings = [] if found is None else [_shown_sentence(t) for t in found.warnings]
        warnings += [w.symbols(state.package_warning(t)) for t in session.prediction_warnings()
                     if not t.startswith("predict: ")]
        warnings = [names.from_one(t) for t in warnings]
        self.warnings.set_messages(warnings)
        self.warnings.setVisible(bool(warnings))
        notes = [] if found is None else [names.from_one(_shown_sentence(t)) for t in found.notes]
        self.notes.set_messages(notes)
        self.notes.setVisible(bool(notes))
        if found is not self.of:
            self.of = found
            names_ = [] if found is None else list(found.quantities)
            self.choice.clear()
            for name in names_:
                self.choice.addItem(w.symbols(name), name)
            self._table()
            text = "" if found is None else "\n".join(
                line for line in found.summary().splitlines()
                if not line.startswith(("Warning: ", "Note: "))).strip()
            text = names.from_one(w.symbols(w.plain(text)))
            self.numbers.setPlainText(text)
            self.said.setText(text)
            height = (text.count("\n") + 2) * self.numbers.fontMetrics().lineSpacing() + theme.XL
            self.numbers.setMinimumHeight(min(height, 2 * theme.DIAGRAM_MIN))
            self.numbers.setMaximumHeight(height + theme.XL)
        self.chooser.setVisible(found is not None and len(found.quantities) > 1 and any(
            q.quantity not in ("levels", "g") for q in found.quantities.values()))
        tables = found is not None and "levels" in found.quantities
        self.numbers.setVisible(tables)
        self.said.setVisible(found is not None and not tables and bool(self.said.text()))
        self.saving.setVisible(found is not None)
        current = found is not None and not session.prediction_stale
        self.save.setEnabled(current)
        self.picture.setEnabled(current and self.plot.table is not None)
        self.report.blockSignals(True)
        self.report.setChecked(session.prediction_settings["in_report"])
        self.report.blockSignals(False)
        why = session.report_prediction()[1]
        self.why_not.setText(why)
        self.why_not.setVisible(bool(why) and found is not None)
        self.progress()

    def _table(self) -> None:
        """The chosen table as a plot; levels and g values are numbers only."""
        found, name = self.session.prediction, self.choice.currentData()
        table = None
        if found is not None and name is not None:
            table = found.quantities[name]
            if table.quantity in ("levels", "g"):
                table = None
        self.plot.setVisible(table is not None)
        self.plot.show_table(table)

    def progress(self) -> None:
        """Called while the calculation runs."""
        session = self.session
        job = session.predicting
        if session.predicting_now:
            said = [w.plain(t.removeprefix("predict: ")) for t in session.prediction_log
                    if t.startswith("predict: ")]
            text = " ".join([f"Calculating... {job.elapsed:.0f} s.", *map(w.sentence, said[-1:])])
        elif session.prediction is None:
            text = ("" if session.prediction_error else "No prediction yet. Choose the quantity "
                    "and its conditions on the right, then press Predict.")
        else:
            text = "" if job is None else f"Calculated in {job.elapsed:.1f} s."
        self.state_.setText(text)
        self.state_.setVisible(bool(text))
