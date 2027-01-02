# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""The window of the desktop program: the project on the left in the order of the work, the page of
the chosen line in the middle, its settings on the right."""
from __future__ import annotations

import copy
import json
import logging
import math
import sys
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QEvent, QRect, QSettings, QSize, Qt, QTimer
from PySide6.QtGui import (QAction, QActionGroup, QColor, QCursor, QFontMetrics, QIcon, QKeySequence,
                           QPen)
from PySide6.QtWidgets import (QAbstractSpinBox, QApplication, QComboBox, QFileDialog, QLineEdit,
                               QMainWindow, QMenu, QMessageBox,
                               QSplitter, QStackedWidget, QStyle, QStyledItemDelegate,
                               QTabWidget, QToolBar,
                               QTreeWidget, QTreeWidgetItem, QWidget)

from .. import __version__, io, readers
from .._citation import MARK
from ..fit import datasets
from . import icons, pages, state, style, theme
from . import widgets as w
from .drafts import Drafts
from .importer import ImportDialog
from .start import StartDialog
from .inspector import Inspector

log = logging.getLogger(__name__)

SECTIONS = (("site", "Ion and site"), ("parameters", "Parameters"), ("data", "Data"),
            ("fit", "Fit"), ("result", "Result"), ("predict", "Prediction"))
_STATE_WORDS = {"ok": "complete", "todo": "needs input", "warn": "warning", "run": "running"}
_STATE_ICONS = {"ok": ("ok", "muted"), "todo": ("todo", "muted"), "warn": ("warn", "warn"),
                "run": ("busy", "accent")}
_HINT = Qt.ItemDataRole.UserRole + 1
_GUIDE = (
    "The list on the left is the order of the work: ion and site, parameters, data, fit, result, "
    "prediction. "
    "The settings of what is chosen are on the right.\n\n"
    "Drop measurement files on the window to import them. Every change can be undone. A saved "
    "project is a problem file: 'starkfield fit project.json' repeats the fit on the command line."
    "\n\nCtrl+N new, Ctrl+O open, Ctrl+S save, Ctrl+I import, Ctrl+E report, F5 run, Esc stop, "
    "Ctrl+1 to Ctrl+6 the six parts, Ctrl+Z and Ctrl+Y undo and redo.")


def _short(key: str, what: str, sentence: str) -> str:
    """At most three words for the list on the left; the whole sentence is its tool tip."""
    if key.startswith("set:"):
        return "cannot be read" if what == "warn" else sentence.split(", ")[-1]
    if key == "result":
        if what == "ok" or sentence.endswith(("warning", "warnings")):
            return sentence.split(",")[0]
        if sentence.startswith(("no fit", "out of date")):
            return sentence.split(":")[0]
        for part, short in (("no acceptable", "no acceptable fit"),
                            ("not finished", "not finished"), ("several", "several solutions"),
                            ("misses data", "model misses data"), ("one start", "one start only"),
                            ("assumed sigma", "sigma in doubt"),
                            ("see the", "see the result")):
            if part in sentence:
                return short
        return "not all determined"
    if len(sentence.split()) <= 3 and ":" not in sentence:
        return sentence
    if key == "fit":
        return "failed" if what == "warn" else "not ready"
    return {"site": "no point group", "parameters": "none free",
            "data": "cannot be read"}.get(key, sentence)


def _levels_key(problem, params) -> str:
    """What the calculated levels depend on."""
    return json.dumps([problem.ion, problem.basis, problem.multiplet, problem.group,
                       problem.setting, problem.free_ion, problem.truncate, repr(problem.k),
                       sorted((n, float(v)) for n, v in params.items())])


class _NavDelegate(QStyledItemDelegate):
    """Two lines: what the part is, and its state in words."""

    def __init__(self, window):
        super().__init__(window)
        self.window_ = window

    def sizeHint(self, option, index) -> QSize:
        height = option.fontMetrics.height() + QFontMetrics(style.font("caption")).height()
        pad = theme.XS if index.parent().isValid() else theme.M     # the data sets: close
        return QSize(theme.NAV_MIN, height + 2 * pad)

    def paint(self, painter, option, index) -> None:
        c = self.window_.colours
        painter.save()
        half = theme.XS // 2
        area = option.rect.adjusted(half, half, -half, -half)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        if selected or option.state & QStyle.StateFlag.State_MouseOver:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(c["select" if selected else "raised"]))
            painter.drawRoundedRect(area, theme.RADIUS, theme.RADIUS)
        if option.state & QStyle.StateFlag.State_HasFocus:
            painter.setPen(QPen(QColor(c["accent"]), theme.RING))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(area, theme.RADIUS, theme.RADIUS)
        height = option.fontMetrics.height()
        small = QFontMetrics(style.font("caption")).height()
        top = area.top() + (area.height() - height - small) // 2
        icon = index.data(Qt.ItemDataRole.DecorationRole)
        left = area.left() + theme.S
        if isinstance(icon, QIcon):
            icon.paint(painter, QRect(left, top + (height - theme.ICON) // 2, theme.ICON, theme.ICON))
        left += theme.ICON + theme.S
        width = area.right() - left - theme.XS
        painter.setFont(style.font(bold=True))
        painter.setPen(QColor(c["accent" if selected else "text"]))         # the current part
        title = painter.fontMetrics().elidedText(index.data() or "", Qt.TextElideMode.ElideRight,
                                                 width)
        painter.drawText(QRect(left, top, width, height),
                         Qt.AlignmentFlag.AlignVCenter, title)
        painter.setFont(style.font("caption"))
        painter.setPen(QColor(c["muted"]))
        hint = painter.fontMetrics().elidedText(index.data(_HINT) or "",
                                                Qt.TextElideMode.ElideRight, width)
        painter.drawText(QRect(left, top + height, width, small),
                         Qt.AlignmentFlag.AlignVCenter, hint)
        painter.restore()


class MainWindow(QMainWindow):
    """project : a file to open. theme : "light", "dark" or "system". settings : where recent files
    and the window size are remembered (a test gives its own)."""

    def __init__(self, theme_name: str = "system", settings: QSettings | None = None):
        super().__init__()
        self.settings = settings or QSettings("starkfield", "gui")
        self.theme_name = theme_name
        if theme_name == "system":
            self.theme_name = str(self.settings.value("theme", "system"))
        self.colours = style.apply(QApplication.instance(), self.theme_name)
        self.session = state.Session()
        self.unit, self.convention = "cm^-1", "starkfield"
        self.section = "site"
        self.selected_parameter: str | None = None
        self.selected_set = ""
        self.selected_step = 0
        self.stopped = False
        self.limit = ""                            # time limit of a fit, s, as typed
        self.advice: tuple = (None, [])            # what advice said of the data as they are
        readers.formats()                          # load the readers and the plug-ins here:
        datasets.kinds()                           # two threads cannot do it at once
        self.tasks = w.Tasks(self)
        self.drafts = Drafts(self)                # typed text that is not yet in the project
        self.ask = self._ask                      # "save", "discard" or "cancel"
        self.ask_typed = self._ask_typed          # discard text that cannot be read?
        self.confirm = self._confirm              # replace these files?
        self.ask_copy = self._ask_copy            # "copy", "leave" or "cancel"
        self._scheduled = self._focus_tie = False
        self._levels: dict[str, list] = {}
        self._of_result: dict = {}                    # curves and solutions of results

        self.resize(*theme.WINDOW)
        self.setAcceptDrops(True)
        self.nav = QTreeWidget()
        self.nav.setObjectName("side")
        self.nav.setAccessibleName("parts of the project")
        self.nav.setHeaderHidden(True)
        self.nav.setIndentation(theme.L)
        self.nav.setRootIsDecorated(False)
        self.nav.setMouseTracking(True)
        self.nav.setItemDelegate(_NavDelegate(self))
        self.nav.setMinimumWidth(theme.NAV_MIN)
        self.items: dict[str, QTreeWidgetItem] = {}
        for key, title in SECTIONS:
            item = QTreeWidgetItem([title])
            item.setData(0, Qt.ItemDataRole.UserRole, key)
            self.nav.addTopLevelItem(item)
            self.items[key] = item
        self.items["data"].setExpanded(True)
        self.nav.currentItemChanged.connect(self._chosen)

        self.stack = QStackedWidget()
        self.pages = {"site": pages.SitePage(self), "parameters": pages.ParametersPage(self),
                      "data": pages.DataPage(self), "levels": pages.LevelsPage(self),
                      "set": pages.SetPage(self), "fit": pages.FitPage(self),
                      "result": pages.ResultPage(self), "predict": pages.PredictPage(self)}
        for page in self.pages.values():
            page.holder = pages.Holder(page)
            self.stack.addWidget(page.holder)
        self.inspector = Inspector(self)
        self.inspector.setMinimumWidth(theme.INSPECTOR_MIN)
        self.inspector.setObjectName("side")

        split = QSplitter()
        split.setChildrenCollapsible(False)
        for widget in (self.nav, self.stack, self.inspector):
            split.addWidget(widget)
        split.setStretchFactor(1, 1)
        split.setSizes([theme.NAV, theme.WINDOW[0] - theme.NAV - theme.INSPECTOR, theme.INSPECTOR])
        split.setHandleWidth(theme.EDGE)
        self.splitter = split
        holder = QWidget()
        w.column(holder, 0, 0).addWidget(split)
        self.setCentralWidget(holder)

        self.timer = QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self._poll)
        self._actions()
        self.statusBar().showMessage("Ready")
        if geometry := self.settings.value("geometry"):
            self.restoreGeometry(geometry)
        hints = QApplication.styleHints()
        if hasattr(hints, "colorSchemeChanged"):
            hints.colorSchemeChanged.connect(self._system_theme)
        self.session.changed = self.schedule_refresh
        self.refresh()

    # ------------------------------------------------------------ actions and menus
    def _action(self, text: str, slot, keys="", tip: str = "", icon: str = "") -> QAction:
        action = QAction(text, self)
        if keys:
            keys = keys if isinstance(keys, list) else [keys]
            action.setShortcuts([QKeySequence(k) for k in keys])
        hint = tip or text.rstrip(".")
        action.setToolTip(f"{hint} ({keys[0]})" if keys else hint)
        action.setStatusTip(hint)
        action.triggered.connect(lambda *_: slot())
        if icon:
            self._icons[action] = icon
        return action

    def _actions(self) -> None:
        self._icons: dict[QAction, str] = {}
        a = self._action
        self.new_menu = QMenu("New project", self)
        self.new_menu.setToolTipsVisible(True)
        for key, (title, purpose, _) in state.TEMPLATES.items():
            action = a(title, lambda k=key: self.new_project(k), tip=purpose)
            action.setToolTip(purpose)
            self.new_menu.addAction(action)
        self.new_menu.addSeparator()
        for how, title in state.STARTS.items():
            self.new_menu.addAction(a(f"{title}...", lambda h=how: self.start_dialog(h)))
        self.act_new = a("New", lambda: self.new_menu.popup(QCursor.pos()), "Ctrl+N",
                         "New project: from a template, a structure, published values or levels",
                         "new")
        self.act_open = a("Open...", self.open_dialog, "Ctrl+O", "Open a project or problem file",
                          "open")
        self.act_save = a("Save", self.save, "Ctrl+S", "Save the project", "save")
        act_save_as = a("Save as...", self.save_as_dialog, "Ctrl+Shift+S")
        self.act_import = a("Import data...", self.import_dialog, "Ctrl+I",
                            "Import measurement files", "import")
        self.act_report = a("Export report (HTML)...", self.export_report_dialog, "Ctrl+E",
                            "One HTML file with data, assumptions, parameters and figures",
                            "report")
        self.act_folder = a("Export report folder...", self.export_folder_dialog)
        self.act_script = a("Export Python script...", self.export_script_dialog)
        act_quit = a("Quit", self.close, "Ctrl+Q")
        self.act_undo = a("Undo", self.undo, "Ctrl+Z", icon="undo")
        self.act_redo = a("Redo", self.redo, ["Ctrl+Y", "Ctrl+Shift+Z"], icon="redo")
        self.act_run = a("Run fit", self.run_fit, "F5", "Start the fit", "run")
        self.act_stop = a("Stop", self.stop_work, "Esc", "Stop the calculation that runs", "stop")

        bar = self.menuBar()
        menu = bar.addMenu("&File")
        menu.addMenu(self.new_menu)
        menu.addAction(self.act_open)
        self.recent_menu = menu.addMenu("Open recent")
        self.recent_menu.aboutToShow.connect(self._fill_recent)
        for action in (self.act_save, act_save_as, None, self.act_import, None, self.act_report,
                       self.act_folder, self.act_script, None, act_quit):
            menu.addSeparator() if action is None else menu.addAction(action)
        menu = bar.addMenu("&Edit")
        menu.addAction(self.act_undo)
        menu.addAction(self.act_redo)
        menu = bar.addMenu("F&it")
        menu.addAction(self.act_run)
        menu.addAction(self.act_stop)
        menu = bar.addMenu("&View")
        for number, (key, title) in enumerate(SECTIONS, 1):
            menu.addAction(a(title, lambda k=key: self.show_section(k), f"Ctrl+{number}"))
        themes = menu.addMenu("Theme")
        group = QActionGroup(self)
        self.theme_actions = {}
        for text, name in (("As the system", "system"), ("Light", "light"), ("Dark", "dark")):
            action = self.theme_actions[name] = a(text, lambda n=name: self.set_theme(n))
            action.setCheckable(True)
            action.setChecked(name == self.theme_name)
            group.addAction(action)
            themes.addAction(action)
        menu = bar.addMenu("&Help")
        menu.addAction(a("Short guide", lambda: self._about("Short guide", _GUIDE), "F1"))
        menu.addAction(a("About", lambda: self._about(
            "About", f"starkfield {__version__}\nCrystal-field calculations and fits.\n"
            f"Free software under the GNU General Public License, version 3.\n{MARK}")))

        tools = self.tools = QToolBar("Main")
        tools.setObjectName("main")
        tools.setMovable(False)
        tools.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        tools.setIconSize(QSize(theme.ICON, theme.ICON))
        for action in (self.act_new, self.act_open, self.act_save, self.act_import, None,
                       self.act_undo, self.act_redo, None, self.act_run, self.act_stop,
                       self.act_report):
            if action is None:
                tools.addSeparator()
            elif action is self.act_run:       # its button can be the filled one
                run = self.run_button = style.ToolButton()
                run.setDefaultAction(action)
                run.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
                run.setIconSize(tools.iconSize())
                tools.addWidget(run)
            else:
                tools.addAction(action)
        short = {self.act_open: "Open", self.act_import: "Import", self.act_report: "Report"}
        for action, text in short.items():
            action.setIconText(text)
        for action in tools.actions():
            if button := tools.widgetForAction(action):
                own = getattr(button, "defaultAction", lambda: None)() or action
                button.setAccessibleName(own.iconText())
                button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.addToolBar(tools)
        self._colour_icons()

    def _colour_icons(self) -> None:
        for action, name in self._icons.items():
            colour = "text"
            if action is self.act_run and self.run_button.property("primary") == "true":
                colour = "on_accent"
            action.setIcon(icons.icon(name, self.colours[colour], self.colours["muted"]))

    def _about(self, title: str, text: str) -> None:
        QMessageBox(QMessageBox.Icon.NoIcon, title, text, QMessageBox.StandardButton.Ok,
                    self).exec()

    # ------------------------------------------------------------ theme
    def set_theme(self, name: str) -> None:
        if self.commit():
            self._apply_theme(name)
        self.theme_actions[self.theme_name].setChecked(True)

    def _apply_theme(self, name: str) -> None:
        self.theme_name = name
        self.settings.setValue("theme", name)
        self.colours = style.apply(QApplication.instance(), name)
        self._colour_icons()
        for page in self.pages.values():
            page.restyle()
        self.schedule_refresh()

    def _system_theme(self, *_) -> None:
        if self.theme_name == "system" and theme.system_scheme() != self.colours["name"]:
            self._apply_theme("system")            # only colours: typed text stays

    # ------------------------------------------------------------ typed text
    def commit(self) -> bool:
        """Take everything that was typed into the project: before it is saved, fitted, exported,
        undone or left. False: a text cannot be read; nothing else may then happen."""
        return self.pages["parameters"].commit_cell() and self.drafts.commit()

    def change(self, action, redraw: bool = False) -> bool:
        """A change by a button, list or menu: first what was typed, then ``action``."""
        if not self.commit():
            self.schedule_refresh()                # a list shows its old choice again
            return False
        return self.attempt(action, redraw)

    def drafts_refused(self) -> None:
        self.page.discard.setVisible(True)
        self.drafts_changed()

    def drafts_changed(self) -> None:
        """Typed text counts as unsaved work, and may be what a fit still needs."""
        if not self.typed:
            self.page.discard.hide()
        self.setWindowModified(self.session.dirty or self.typed)
        self._enable()

    @property
    def typed(self) -> bool:
        """Typed text that is not yet in the project."""
        return bool(self.drafts) or self.pages["parameters"].cells.typed

    def discard_typed(self) -> None:
        self.pages["parameters"].drop_cell()
        self.page.show_message("")
        self.drafts.clear()
        self.refresh()

    # ------------------------------------------------------------ what is shown
    @property
    def page(self) -> pages.Page:
        return self.pages["set" if self.section.startswith("set:") else self.section]

    def show_section(self, section: str) -> bool:
        if section == self.section:
            return True
        if not self.commit():
            self.schedule_refresh()                # the list shows the page that stays
            return False
        self.section = section
        if section.startswith("set:"):
            self.selected_set, self.selected_step = section[4:], 0
        self.page.show_message("")
        self.schedule_refresh()
        return True

    def _chosen(self, item, _previous=None) -> None:
        if item is not None:
            self.show_section(item.data(0, Qt.ItemDataRole.UserRole))

    def schedule_refresh(self) -> None:
        """Refresh once, after the signal that is being handled: its widget may be rebuilt."""
        if not self._scheduled:
            self._scheduled = True
            QTimer.singleShot(0, self.refresh)

    def refresh(self) -> None:
        self._scheduled = False
        session = self.session
        if self.section.startswith("set:") and self.section[4:] not in session.names:
            self.section = "data"
        if self.convention == "stevens" and not state.stevens_exists(session.problem()):
            self.convention = "starkfield"
        self._advise()
        self._fill_nav()
        self.stack.setCurrentWidget(self.page.holder)
        self.page.refresh()
        self.inspector.refresh()
        if self._focus_tie:
            self._focus_tie = False
            if tie := getattr(self.inspector, "tie", None):
                tie.setFocus()
        self.setWindowTitle(f"{session.title}[*] - starkfield")
        self.setWindowModified(session.dirty or self.typed)
        self._enable()
        self._tab_order()

    def _enable(self) -> None:
        session, typed = self.session, self.typed
        self.act_undo.setEnabled(session.can_undo or typed)
        self.act_redo.setEnabled(session.can_redo)
        self.act_run.setEnabled(not session.running and (typed or not session.blockers()))
        self.act_stop.setEnabled(session.running or session.predicting_now
                                 or session.explaining_now)
        current = session.result is not None and not session.stale
        for action in (self.act_report, self.act_folder):
            action.setEnabled(current)             # an old result is not written out
        self.act_script.setEnabled(session.result is not None)
        # one filled button: the tool bar's, unless the page has its own "Run fit"
        own = self.section in ("fit", "predict") or (self.section == "result"
                                                     and session.result is None)
        w.set_primary(self.run_button, not own)
        self._colour_icons()

    def _tab_order(self) -> None:
        """Parts of the project, then the page, its settings and the tool bar."""
        chain = [self.nav]
        for holder in (self.page, self.inspector):
            found = [c for c in holder.findChildren(QWidget) if c.isVisibleTo(self)
                     and c.focusPolicy() & Qt.FocusPolicy.TabFocus
                     and not isinstance(c.parentWidget(), (QComboBox, QAbstractSpinBox))]
            # Qt makes the pages of a tab widget before its bar: the bar goes first, so that Tab
            # leads from it into the table it has brought up
            for tabs in holder.findChildren(QTabWidget):
                inside = [c for c in found if c is not tabs.tabBar() and tabs.isAncestorOf(c)]
                if tabs.tabBar() in found and inside:
                    found.remove(tabs.tabBar())
                    found.insert(found.index(inside[0]), tabs.tabBar())
            chain += found
        for action in self.tools.actions():
            if (button := self.tools.widgetForAction(action)) is None:
                continue
            if action.isSeparator():
                button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            elif button.focusPolicy() != Qt.FocusPolicy.NoFocus:
                chain.append(button)
        for first, second in zip(chain, chain[1:]):
            QWidget.setTabOrder(first, second)

    def refresh_inspector(self) -> None:
        """Rebuild the right side only, after the signal that is being handled."""
        def rebuild():
            self.inspector.refresh()
            self._tab_order()               # its new fields come before the tool bar
        QTimer.singleShot(0, rebuild)

    def _fill_nav(self) -> None:
        session, c = self.session, self.colours
        status = session.status()

        def show(item, title, what, sentence):
            name, colour = _STATE_ICONS[what]
            item.setText(0, title)
            sentence = w.symbols(sentence)
            item.setData(0, _HINT, _short(item.data(0, Qt.ItemDataRole.UserRole), what, sentence))
            item.setIcon(0, icons.icon(name, c[colour]))
            item.setToolTip(0, sentence)
            item.setData(0, Qt.ItemDataRole.AccessibleTextRole,
                         f"{title}: {_STATE_WORDS[what]}, {sentence}")

        self.nav.blockSignals(True)
        for key, title in SECTIONS:
            show(self.items[key], title, *status[key])
        data = self.items["data"]
        problem = session.problem()
        observed = len(state.observed_levels(problem))
        wanted = [("levels", "Observed levels", "ok" if observed else "todo",
                   f"{observed} level{'s' if observed != 1 else ''}" if observed else
                   "type energies here")]
        for name in session.names:
            entry, found = session.entry(name), session.loaded(name)
            kind = state.KIND_TITLES.get(entry["recipe"]["kind"], (entry["recipe"]["kind"],))[0]
            if found is None:
                what, sentence = "ok", kind
            elif found.error:
                what, sentence = "warn", state.in_window(found.error)
            else:
                what, sentence = "ok", f"{kind}, {len(found.data)} points"
                if count := len(state.questions_for(self.questions(), name, session.names)):
                    sentence += f", {count} question{'s' if count > 1 else ''}"
            wanted.append((f"set:{name}", name, what, sentence))
        while data.childCount() > len(wanted):
            data.removeChild(data.child(data.childCount() - 1))
        for i, (key, title, what, sentence) in enumerate(wanted):
            if i == data.childCount():
                data.addChild(QTreeWidgetItem())
            item = data.child(i)
            item.setData(0, Qt.ItemDataRole.UserRole, key)
            show(item, title, what, sentence)
            if key == self.section:
                self.nav.setCurrentItem(item)
        if self.section in self.items:
            self.nav.setCurrentItem(self.items[self.section])
        data.setExpanded(True)
        self.nav.blockSignals(False)
        self.nav.viewport().update()

    def next_step(self) -> tuple:
        """(words for a button, what it does): the next thing that is missing."""
        status = self.session.status()
        if status["data"][0] == "todo":
            return "Import data...", self.import_dialog
        if status["parameters"][0] == "todo":
            return "Go to Parameters", lambda: self.show_section("parameters")
        if self.session.blockers():
            return "Go to Fit", lambda: self.show_section("fit")
        return "Run fit", self.run_fit

    def focused_name(self, inside: QWidget) -> str:
        """The accessible name of the control of ``inside`` that has the keyboard."""
        focus = QApplication.focusWidget()
        return focus.accessibleName() if focus is not None and inside.isAncestorOf(focus) else ""

    def restore_focus(self, inside: QWidget, name: str, cursor: int | None = None) -> None:
        if not name:
            return
        for child in inside.widget().findChildren(QWidget):
            if child.accessibleName() == name:
                child.setFocus()
                if cursor is not None and isinstance(child, QLineEdit):
                    child.setCursorPosition(cursor)
                return

    # ------------------------------------------------------------ changes
    def attempt(self, action, redraw: bool = False) -> bool:
        """Run a change; a refused one is explained above the page. True if it worked."""
        self.page.show_message("")
        try:
            action()
        except (ValueError, KeyError, OSError, ImportError) as error:
            text = str(error.args[0] if isinstance(error, KeyError) else error)
            if isinstance(error, OSError) and error.strerror:
                text = f"{error.filename}: {error.strerror}"
            text = w.sentence(text)
            self.page.show_message(text)
            self.statusBar().showMessage(text, 15000)
            self.schedule_refresh()
            return False
        if redraw:
            self.schedule_refresh()
        return True

    def undo(self) -> None:
        if self.commit():
            self.session.undo()

    def redo(self) -> None:
        if self.commit():
            self.session.redo()

    def ask_tie(self, name: str) -> None:
        self.selected_parameter, self._focus_tie = name, True
        self.statusBar().showMessage(f"Type on the right what {name} is tied to, then Return.",
                                     15000)
        self.schedule_refresh()

    def set_unit(self, unit: str) -> None:
        if self.commit():
            self.unit = unit
        self.schedule_refresh()

    def set_convention(self, convention: str) -> None:
        if self.commit():
            self.convention = convention
        self.schedule_refresh()

    def set_method(self, method: str) -> None:
        if self.commit():
            self.method = method
        self._options_changed()

    def set_seed(self, seed: int) -> None:
        self.seed = seed
        self._options_changed()

    def set_starts(self, text: str) -> None:
        text = text.strip()
        if text and not (text.isdigit() and int(text) > 0):
            raise ValueError("The number of starts must be a positive whole number, or empty for "
                             "the default.")
        self.starts = text
        self._options_changed()

    def _options_changed(self) -> None:
        """The command line and the mark of unsaved changes follow; the right side is not rebuilt
        while it is used."""
        self.setWindowModified(self.session.dirty or self.typed)
        if self.section == "fit":
            self.page.refresh()

    def rename_set(self, new: str) -> None:
        old = self.selected_set
        self.session.rename_data(old, new)
        if new.strip():
            self.selected_set = new.strip()
            if self.section == f"set:{old}":
                self.section = f"set:{self.selected_set}"

    def remove_set(self, name: str) -> None:
        self.session.remove_data(name)
        self.section = "data"

    # ------------------------------------------------------------ data in the background
    def ensure_loaded(self, name: str):
        """The data set as read, or None while it is read in a thread."""
        session = self.session
        found = session.loaded(name)
        if found is not None:
            return found
        key = session.data_key(name)
        doc, folder = copy.deepcopy(session.doc), session.folder

        def then(out, error):
            if error is not None:
                out = state.Loaded(key, error=f"{type(error).__name__}: {error}")
            session.cache[name] = out
            self.schedule_refresh()
        self.tasks.start(("load", key), lambda: state.load_entry(doc, folder, name), then)
        return None

    def fit_of(self, name: str, result=None) -> dict | None:
        """The fitted curve of a data set (of ``result``, by default the best); None once the
        project or a data file has changed."""
        session = self.session
        if session.result is None or session.stale:
            return None
        result = session.result if result is None else result
        fit = state.fit_series(result, name)
        if fit is not None:
            lines = self.lines_of(result, name)
            if isinstance(lines, str):      # without lines the points are marked
                fit["lines"], fit["why"] = [], f"{lines}. The calculated values are marked at " \
                                                "the data."
            else:
                fit["lines"] = lines
            if any(s.name == name and s.kind == "lines" for s in result.problem.data):
                ranges = self._computed(
                    ("ranges", id(result), name), result, lambda own: state.line_ranges(
                        next(s for s in own.problem.data if s.name == name), own))
                fit["ranges"] = ranges if isinstance(ranges, list) else []
        return fit

    def lines_of(self, result, name: str) -> list | str | None:
        """:func:`~starkfield.gui.state.model_lines`; None while they are computed, a sentence
        if they fail."""
        def calculate(own):
            try:
                return state.model_lines(own, name)
            except Exception as error:              # a curve must never cost the window
                log.warning("no curve of %s: %s", name, error, exc_info=True)
                return state.curve_failure(error)
        return self._computed(("lines", id(result), name), result, calculate)

    def solution_of(self, result, index: int):
        """``result.solution(index)``: None while it is computed, a sentence if it fails."""
        return self._computed(("solution", id(result), index), result,
                              lambda own: own.solution(index))

    def _computed(self, key, result, function: Callable):
        """``function(a copy of result)``, computed in a thread and kept: None meanwhile, the
        message as a string if it raises."""
        if key in self._of_result:
            return self._of_result[key][1]
        if not self.tasks.running(key):
            if key[0] == "solution":              # only the one chosen last is wanted
                self.tasks.drop_waiting("solution")
            own = copy.deepcopy(result)           # the thread gets a result of its own

            def then(out, error):
                if error:
                    log.warning("%s: %s", key[0], error)
                self._of_result[key] = result, str(error) if error else out   # keeps id() unique
                while len(self._of_result) > 32:
                    del self._of_result[next(iter(self._of_result))]
                self.schedule_refresh()
            self.tasks.start(key, lambda: function(own), then)
        return None

    def show_levels(self, diagram, result=None, note: str = "") -> None:
        """Calculated (computed in a thread) and observed levels in a diagram; after a fit those of
        ``result``, by default the best."""
        session = self.session
        problem = session.problem()
        observed = state.observed_levels(problem)
        if session.result is not None and not session.stale:
            fitted = session.result if result is None else result
            params = {n: v for n, v in fitted.params.items() if "." not in n}
            note = note or "Calculated with the fitted parameters."
        else:
            note = ""
            try:
                params = problem.params()
            except (ValueError, KeyError):
                params = None
            if params is None or not any(params.get(n) for n in state._cf_names(problem)):
                diagram.set_levels([], observed, self.unit, "Calculated levels appear when the "
                                   "crystal-field parameters have values: run a fit, or type "
                                   "start values.")
                return
            note = "Calculated with the values of the project, not fitted."
        found = self.levels_of(problem, params)
        if found is None:
            diagram.set_levels([], observed, self.unit, "Computing the levels...")
        elif isinstance(found, str):
            diagram.set_levels([], observed, self.unit, found)
        else:
            diagram.set_levels(found, observed, self.unit, note)

    def levels_of(self, problem, params):
        """The levels of ``problem`` at ``params``: a list, a sentence why there is none, or None
        while they are computed in a thread (a refresh follows)."""
        key = _levels_key(problem, params)
        if key in self._levels:
            return self._levels[key]
        values = dict(params)

        def then(out, error):
            self._levels[key] = f"The levels cannot be computed: {error}" if error else out
            while len(self._levels) > 16:
                del self._levels[next(iter(self._levels))]
            self.schedule_refresh()
        self.tasks.start(("levels", key), lambda: state.calculated_levels(problem, values), then)
        return None

    # ------------------------------------------------------------ fit
    # the settings of the search: kept with the project, so that they are saved with it
    @property
    def method(self) -> str:
        return self.session.search.get("method", "multistart")

    @method.setter
    def method(self, value: str) -> None:
        self.session.set_search("method", value, "multistart")

    @property
    def seed(self) -> int:
        return self.session.search.get("seed", 0)

    @seed.setter
    def seed(self, value: int) -> None:
        self.session.set_search("seed", value, 0)

    @property
    def starts(self) -> str:
        """The number of starts as typed; "" for the default of the fit."""
        return str(self.session.search.get("n_starts", ""))

    @starts.setter
    def starts(self, text: str) -> None:
        self.session.set_search("n_starts", int(text) if text else None, None)

    def set_limit(self, text: str) -> None:
        text = text.strip()
        if text:
            try:
                value = float(text)
            except ValueError:
                value = math.nan
            if not (math.isfinite(value) and value > 0):
                raise ValueError("The time limit is a number of seconds above 0, or empty for "
                                 "none.")
        self.limit = text
        self._options_changed()

    def fit_options(self) -> dict:
        out = {"method": self.method, "seed": self.seed}
        if self.starts:
            out["n_starts"] = int(self.starts)
        if self.limit and self.method == "multistart":
            out["max_seconds"] = float(self.limit)
        return out

    def run_fit(self) -> None:
        if self.session.running or not self.commit() or not self.show_section("fit"):
            return
        self.stopped = False
        if self.attempt(lambda: self.session.start_fit(**self.fit_options())):
            self.statusBar().showMessage("The fit is running; Esc stops it.")
            self.timer.start()
        self.refresh()

    def stop_work(self) -> None:
        """Esc and the Stop button: the fit if one runs, else the prediction or the search for a
        cause."""
        if self.session.running:
            self.stop_fit()
        elif self.session.predicting_now:
            self.stop_prediction()
        else:
            self.stop_explain()

    def stop_fit(self) -> None:
        if not self.session.running:
            return
        self.session.stop_fit()
        self.stopped = True
        if not (self.session.predicting_now or self.session.explaining_now):
            self.timer.stop()
        self.statusBar().showMessage("The fit was stopped.", 8000)
        self.refresh()

    # ------------------------------------------------------------ prediction and explain
    def run_prediction(self) -> None:
        if self.session.predicting_now or not self.commit() or not self.show_section("predict"):
            return
        if self.attempt(self.session.start_prediction):
            self.statusBar().showMessage("Predicting; Esc stops it.")
            self.timer.start()
        self.refresh()

    def stop_prediction(self) -> None:
        if not self.session.predicting_now:
            return
        self.session.stop_prediction()
        self.statusBar().showMessage("The prediction was stopped.", 8000)
        self.refresh()

    def run_explain(self) -> None:
        if self.session.explaining_now or not self.commit():
            return
        if self.attempt(self.session.start_explain):
            self.statusBar().showMessage("Looking for the cause of the misfit; Esc stops it.")
            self.timer.start()
        self.refresh()

    def stop_explain(self) -> None:
        if not self.session.explaining_now:
            return
        self.session.stop_explain()
        self.statusBar().showMessage("The search was stopped.", 8000)
        self.refresh()

    def _poll(self) -> None:
        session = self.session
        fit = session.poll()
        if fit in ("done", "error"):
            self.statusBar().showMessage(
                "The fit has finished: see Result." if fit == "done" else
                f"The fit failed: {session.fit_error}", 15000)
            if fit == "done" and self.section == "fit":
                self.show_section("result")
            self.refresh()
        elif session.running and self.section == "fit":
            self.pages["fit"].progress()
        predicted = session.poll_prediction()
        if predicted in ("done", "error"):
            self.statusBar().showMessage(
                "The prediction is ready." if predicted == "done" else
                "The prediction was refused.", 8000)
            self.refresh()
        elif session.predicting_now and self.section == "predict":
            self.pages["predict"].progress()
        explained = session.poll_explain()
        if explained in ("done", "error"):
            self.statusBar().showMessage("The search for the cause is over.", 8000)
            self.refresh()
        elif session.explaining_now and self.section == "result":
            self.pages["result"].searching()
        if not (session.running or session.predicting_now or session.explaining_now):
            self.timer.stop()

    # ------------------------------------------------------------ advice on the data
    def _advise(self) -> None:
        """Ask check.advice of the data sets that are read, in a thread, when they or the project
        have changed."""
        session = self.session
        loaded = [session.loaded(name) for name in session.names]
        if not session.names or any(found is None for found in loaded):
            return
        key = json.dumps([session.doc, [found.key for found in loaded]], sort_keys=True)
        if key == self.advice[0] or self.tasks.running(("advice", key)):
            return
        self.tasks.drop_waiting("advice")
        doc, folder = copy.deepcopy(session.doc), session.folder
        datasets_ = [found.data for found in loaded if found.data is not None]

        def then(out, error):
            if error:                           # advice must never cost the window
                log.warning("no advice: %s", error)
            self.advice = key, [] if error else out
            self.schedule_refresh()
        self.tasks.start(("advice", key), lambda: state.advise(doc, folder, datasets_), then)

    def questions(self) -> list[str]:
        """What advice says of the data as they are; [] while it is not known."""
        session = self.session
        loaded = [session.loaded(name) for name in session.names]
        if not session.names or any(found is None for found in loaded):
            return []
        key = json.dumps([session.doc, [found.key for found in loaded]], sort_keys=True)
        return self.advice[1] if key == self.advice[0] else []

    def go_to(self, section: str, name: str, step: str | None = None) -> None:
        """Show a page and give the keyboard to the field ``name`` of its settings."""
        if not self.show_section(section):
            return
        if step is not None:
            items = self.session.steps_of(self.selected_set)
            self.selected_step = next((i for i, (s, on) in enumerate(items)
                                       if on and s["step"] == step), self.selected_step)
        self.refresh()
        fields = self.inspector.widget().findChildren(QWidget)
        found = ([f for f in fields if f.accessibleName() == name]     # else with its unit
                 or [f for f in fields if f.accessibleName().startswith(f"{name} (")])
        if found:
            self.inspector.ensureWidgetVisible(found[0])
            found[0].setFocus()

    # ------------------------------------------------------------ files
    def _ask(self) -> str:
        """The one question before the project is left: "save", "discard" or "cancel"."""
        session, lost = self.session, []
        if session.running:
            lost.append("A fit is running; it will be stopped.")
        if session.unreported:
            old = (" is out of date (the project has changed since). It" if session.stale else "")
            lost.append(f"The result of the last fit{old} is in no report, and the project file "
                        "does not hold results.")
        title = ("Unsaved changes" if session.dirty else
                 "A fit is running" if session.running else "Result not exported")
        save = f"Save the changes to {session.title}?" if session.dirty else ""
        buttons = QMessageBox.StandardButton
        box = QMessageBox(QMessageBox.Icon.NoIcon, title,
                          "\n\n".join([*lost, *([save] if save else [])]), buttons.Cancel, self)
        if session.dirty:
            keep = box.addButton(buttons.Save)
            drop = box.addButton(buttons.Discard)
        else:
            keep = None
            drop = box.addButton("Stop the fit" if session.running else "Discard the result",
                                 QMessageBox.ButtonRole.DestructiveRole)
        box.setDefaultButton(buttons.Cancel if lost else buttons.Save)
        box.exec()
        clicked = box.clickedButton()
        return "discard" if clicked is drop else "save" if keep and clicked is keep else "cancel"

    def _ask_typed(self) -> str:
        buttons = QMessageBox.StandardButton
        box = QMessageBox(QMessageBox.Icon.NoIcon, "Typed text",
                          f"{self.page.message.text()}\n\nDiscard what you typed?",
                          buttons.Cancel, self)
        drop = box.addButton(buttons.Discard)
        box.setDefaultButton(buttons.Cancel)
        box.exec()
        return "discard" if box.clickedButton() is drop else "cancel"

    def _confirm(self, text: str) -> bool:
        box = QMessageBox(QMessageBox.Icon.NoIcon, "Replace", text,
                          QMessageBox.StandardButton.Cancel, self)
        replace = box.addButton("Replace", QMessageBox.ButtonRole.DestructiveRole)
        box.setDefaultButton(QMessageBox.StandardButton.Cancel)
        box.exec()
        return box.clickedButton() is replace

    def _ask_copy(self, names: list[str]) -> str:
        box = QMessageBox(
            QMessageBox.Icon.NoIcon, "Data files outside the project",
            "These data files lie outside the folder of the project:\n" + "\n".join(names[:12])
            + ("\n..." if len(names) > 12 else "")
            + "\n\nCopy them into the report folder too? Without them repeat.py runs only where "
              "they are.", QMessageBox.StandardButton.Cancel, self)
        copy_ = box.addButton("Copy them", QMessageBox.ButtonRole.AcceptRole)
        leave = box.addButton("Leave them out", QMessageBox.ButtonRole.DestructiveRole)
        box.setDefaultButton(leave)
        box.exec()
        return {copy_: "copy", leave: "leave"}.get(box.clickedButton(), "cancel")

    def may_discard(self) -> bool:
        """Typed text, unsaved changes, a running fit and a result that is in no report: save,
        drop them, or stop here."""
        typed = not self.commit()
        if typed and self.ask_typed() != "discard":
            return False
        session = self.session
        while session.dirty or session.running or session.unreported:
            running = session.running
            answer = self.ask()
            if answer != "cancel" and running and not session.running:
                continue                # the fit ended behind the question: ask what is true now
            return self._save() if answer == "save" else answer == "discard"
        return True

    def _fresh_view(self) -> None:
        self.section, self.selected_set, self.selected_parameter = "site", "", None
        self.selected_step, self.stopped = 0, False
        self.timer.stop()
        self.pages["parameters"].drop_cell()
        self.drafts.clear()
        self.statusBar().showMessage("Ready")        # not what the last project said
        for page in self.pages.values():
            page.show_message("")
        self.refresh()

    def new_project(self, template: str) -> None:
        if self.may_discard():
            self.session.new(template)
            self._fresh_view()

    def start_dialog(self, how: str, run: bool = True) -> StartDialog | None:
        """The dialog that starts a project from a structure, published values or levels."""
        self.commit()      # typed text that cannot be read is asked about before the project
        dialog = StartDialog(how, self.start_from, self)
        if run:
            dialog.open()
        return dialog

    def start_from(self, prepared) -> bool:
        if not self.may_discard():
            return False
        self.session.start(prepared)
        self._fresh_view()
        return True

    def open_path(self, path) -> bool:
        if not self.may_discard():
            return False
        if not self.attempt(lambda: self.session.open(path)):
            return False
        self._remember(self.session.path)
        self._fresh_view()
        return True

    def open_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open", self._folder(),
                                              "Projects (*.json *.txt);;All files (*)")
        if path:
            self.open_path(path)

    def save(self) -> bool:
        return self.commit() and self._save()

    def _save(self) -> bool:
        path = self.session.path
        if path is None or path.suffix.lower() != ".json":
            return self._save_dialog()
        return self._write(path)

    def save_as(self, path) -> bool:
        return self.commit() and self._write(path)

    def _write(self, path) -> bool:
        found = []
        if not self.attempt(lambda: found.append(self.session.changed_on_disk(path))):
            return False
        if found[0] and not self.confirm(
                f"{self.session.path.name} was changed outside this window since it was read or "
                "saved. Replace it with the project as it is here?"):
            return False
        if not self.attempt(lambda: self.session.save(path)):
            return False
        self._remember(self.session.path)
        self.statusBar().showMessage(f"Saved {self.session.path.name}", 8000)
        if self.session.prediction_note:
            self.page.show_message(self.session.prediction_note, "info")
        self.refresh()
        return True

    def save_as_dialog(self) -> bool:
        return self.commit() and self._save_dialog()

    def _save_dialog(self) -> bool:
        start = str(Path(self._folder()) / (f"{self.session.path.stem}.json" if self.session.path
                                            else "project.json"))
        path, _ = QFileDialog.getSaveFileName(self, "Save the project", start, "Project (*.json)")
        return bool(path) and self._write(path)

    def _folder(self) -> str:
        if self.session.folder:
            return str(self.session.folder)
        recent = self.recent()
        return str(Path(recent[0]).parent) if recent else ""

    def recent(self) -> list[str]:
        value = self.settings.value("recent", [])
        return [value] if isinstance(value, str) else list(value or [])

    def _remember(self, path: Path) -> None:
        found = [str(path), *(p for p in self.recent() if p != str(path))]
        self.settings.setValue("recent", found[:8])

    def _fill_recent(self) -> None:
        self.recent_menu.clear()
        for path in self.recent():
            action = self.recent_menu.addAction(path)
            action.triggered.connect(lambda *_, p=path: self.open_path(p))
        if not self.recent():
            self.recent_menu.addAction("Nothing yet").setEnabled(False)

    def import_dialog(self, paths=(), run: bool = True) -> ImportDialog | None:
        if not self.commit():
            return None
        dialog = ImportDialog(self.session, self.colours, paths, self)
        dialog.finished.connect(lambda _: self._imported(dialog.imported))
        if run:
            dialog.open()
            if not paths:
                dialog.choose()
        return dialog

    def _imported(self, names: list[str]) -> None:
        if names:
            self.statusBar().showMessage(f"Imported {', '.join(names)}", 8000)
            self.show_section(f"set:{names[0]}" if len(names) == 1 else "data")

    # ------------------------------------------------------------ exports
    def export_report(self, target) -> bool:
        """The report as a .html file or into a folder; nothing is replaced without a yes."""
        if not self.commit():
            return False
        target, found = Path(target), []
        if not self.attempt(lambda: found.extend(self.session.report_target(target))):
            return False
        if found and not self.session.stale:
            what = (str(found[0]) if found == [target.resolve()] else
                    f"these files of the earlier report in {target}:\n"
                    + ", ".join(p.name for p in found))
            if not self.confirm(f"Replace {what}?"):
                return False
        left, include = [], False
        if target.suffix.lower() not in (".html", ".htm") and not self.session.stale:
            if not self.attempt(lambda: left.extend(self.session.outside_files())):
                return False
            if left:
                answer = self.ask_copy(left)
                if answer == "cancel":
                    return False
                include = answer == "copy"
        if not self.attempt(lambda: self.session.write_report(target, overwrite=bool(found),
                                                              include_outside=include)):
            return False
        said = []
        if why := self.session.report_prediction()[1]:     # ticked, but not usable
            said.append(f"Report written to {target.name} without the prediction. {why}")
        if left and not include:
            said.append(f"Report written to {target.name} without {', '.join(left)}: outside the "
                        "project folder, so not copied. Export again to copy.")
        if said:                                       # stays on the page
            self.page.show_message(" ".join(said), "info")
        self.statusBar().showMessage(" ".join(said) or f"Report written to {target.name}.", 8000)
        return True

    def export_prediction(self, folder) -> bool:
        """The CSV files of the prediction, in ``folder``; nothing is replaced without a yes."""
        if not self.commit():
            return False
        written = []
        try:
            written = self.session.save_prediction_csv(folder)
        except FileExistsError as error:
            if not self.confirm(f"Replace {Path(error.filename).name} and the other files of "
                                f"the prediction in {Path(folder).name}?"):
                return False
            if not self.attempt(lambda: written.extend(
                    self.session.save_prediction_csv(folder, overwrite=True))):
                return False
        except (ValueError, OSError) as error:
            self.page.show_message(w.sentence(str(error)))
            return False
        self.statusBar().showMessage(f"{len(written)} files written to {Path(folder).name}", 8000)
        return True

    def export_prediction_dialog(self) -> None:
        stem = self.session.path.stem if self.session.path else "project"
        if path := self._target_dialog("Name of a folder for the CSV files",
                                       f"{stem}_prediction", "All files (*)"):
            self.export_prediction(path)

    def save_picture(self, path) -> bool:
        if not self.commit():
            return False
        if why := self.session.prediction_stale:       # a typed entry, taken just now, too
            self.page.show_message(f"No picture is written. {why}")
            return False
        path = Path(path)
        if path.exists() and not self.confirm(f"Replace {path}?"):
            return False
        if not self.attempt(lambda: self.pages["predict"].plot.export(path)):
            return False
        self.statusBar().showMessage(f"Picture written to {path.name}", 8000)
        return True

    def save_picture_dialog(self) -> None:
        if path := self._target_dialog("Save the picture", "prediction.svg",
                                       "SVG (*.svg);;PNG (*.png)"):
            self.save_picture(path if path.lower().endswith((".svg", ".png")) else path + ".svg")

    def export_script(self, target) -> bool:
        if not self.commit():
            return False
        target = Path(target)
        if target.exists() and not self.confirm(f"Replace {target}?"):
            return False
        if not self.attempt(lambda: self.session.write_script(target)):
            return False
        self.statusBar().showMessage(f"Script written to {target.name}", 8000)
        return True

    def _target_dialog(self, title: str, name: str, filters: str) -> str:
        """A name to write to; the question before a file is replaced is asked by the export."""
        return QFileDialog.getSaveFileName(
            self, title, str(Path(self._folder()) / name), filters,
            options=QFileDialog.Option.DontConfirmOverwrite)[0]

    def _may_report(self) -> bool:
        """What was typed is taken first; no name is asked for a report that would be refused."""
        if not self.commit():
            return False
        if not self.session.stale:
            return True
        self.page.show_message(f"{self.session.stale_why} No report of an old result is written.")
        self.schedule_refresh()
        return False

    def export_report_dialog(self) -> None:
        if self._may_report() and (path := self._target_dialog("Export report", "report.html",
                                                               "HTML (*.html)")):
            self.export_report(path if path.lower().endswith(".html") else path + ".html")

    def folder_name(self) -> str:
        """The name offered for a new report folder."""
        stem = self.session.path.stem if self.session.path else "project"
        return f"{stem}_report"

    def export_folder_dialog(self) -> None:
        if self._may_report() and (path := self._target_dialog("Name of the new report folder",
                                                               self.folder_name(),
                                                               "All files (*)")):
            self.export_report(path)

    def export_script_dialog(self) -> None:
        if not self.commit() or ((self.session.path is None or self.session.dirty)
                                 and not self._save()):
            return
        if path := self._target_dialog("Export script", "repeat_fit.py", "Python (*.py)"):
            self.export_script(path)

    # ------------------------------------------------------------ drop and close
    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        self.drop([u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()])

    def drop(self, paths: list[str], run: bool = True) -> ImportDialog | None:
        """A dropped project is opened; everything else goes to the import dialog."""
        if len(paths) == 1 and _is_project(Path(paths[0])):
            self.open_path(paths[0])
            return None
        return self.import_dialog(paths, run) if paths else None

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.ActivationChange and self.isActiveWindow() and \
                hasattr(self, "inspector") and self.session.result is not None:
            self.schedule_refresh()                # a data file may have changed meanwhile

    def closeEvent(self, event) -> None:
        if not self.may_discard():
            event.ignore()
            return
        self.session.stop_fit()
        self.session.stop_prediction()
        self.session.stop_explain()
        self.timer.stop()
        self.settings.setValue("geometry", self.saveGeometry())
        self.hide()                                # no frozen window while a thread ends
        self.tasks.drop_waiting()
        self.tasks.pool.waitForDone(5000)
        event.accept()


def _is_project(path: Path) -> bool:
    """A problem file of starkfield (JSON or text), by its first lines."""
    if path.suffix.lower() not in (".json", ".txt"):
        return False
    try:
        with open(path, encoding="utf-8", errors="replace") as file:
            head = file.read(4000)
    except OSError:
        return False
    if path.suffix.lower() == ".json":
        return f'"{io.PROBLEM}"' in head
    lines = [line.split("#")[0].strip() for line in head.splitlines()]
    return next((line.split()[0] for line in lines if line), "") == "ion"


def main(project: str | None = None, theme_name: str = "system") -> int:
    """Show the window and wait until it is closed."""
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("starkfield")
    window = MainWindow(theme_name)
    window.show()
    if project:
        window.open_path(project)
    return app.exec()
