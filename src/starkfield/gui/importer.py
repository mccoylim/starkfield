# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""The import dialog: several files at once; for each the detected format, a preview, and either a
recipe of the library or the choice of kind, columns, units and conditions. What the program
proposes is marked as a suggestion. No Qt is needed to build the recipe (:func:`build_recipe`)."""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QDialog, QFileDialog, QLineEdit, QListWidget, QListWidgetItem,
                               QPushButton, QScrollArea, QSplitter, QTabWidget, QWidget)

from ..readers import _part_name
from ..recipe import NAME, Recipe, arguments, canonical, library, user_folder
from . import plots, state, theme
from . import widgets as w
from .inspector import text_of, value_of

_XY = {"optical-spectrum": ("energy", "signal"), "neutron-spectrum": ("energy", "intensity"),
       "magnetization": ("B", "M"), "susceptibility": ("T", "chi"),
       "heat-capacity": ("T", "C"), "levels": (None, "levels"), "g-values": ("angle", "values"),
       "resonance-fields": ("angle", "fields"), "lines": ("B", "energy"),
       "epr-spectrum": ("fields", "signal")}
_Y = {"magnetization": "M", "susceptibility": "chi", "heat-capacity": "C"}
_ARGUMENTS = {"energy": "Energy", "signal": "Signal", "intensity": "Intensity", "B": "Field B",
              "M": "Moment M", "T": "Temperature T", "chi": "Susceptibility or moment",
              "C": "Heat capacity", "levels": "Level energy", "irrep": "Irrep",
              "multiplet": "Multiplet", "values": "g value", "fields": "Line field",
              "directions": "Direction (words)", "angle": "Angle of B", "nx": "Direction x",
              "ny": "Direction y", "nz": "Direction z", "sigma": "Sigma (error)",
              "_H": "Applied field", "assignment": "Assignment"}
#: and where a kind means something else by an argument
_KIND_ARGUMENTS = {"lines": {"energy": "Line position", "directions": "Direction of B"},
                   "epr-spectrum": {"fields": "Swept field"}}
_UNITS = ("cm^-1", "meV", "nm", "nm_air", "THz", "GHz", "K", "T", "mT", "Oe", "kOe", "G", "kG", "emu", "emu/mol",
          "emu/g", "mu_B", "J/(mol K)", "mJ/(mol K)", "uJ/K", "deg")
_ASKED = ("T", "Ei", "Q", "frequency")     # conditions of one measurement, not of the instrument


@dataclass
class FileState:
    """The choices for one file. recipe: a name of the library, or "" to choose by hand."""

    path: Path
    name: str
    info: state.FileInfo | None = None
    error: str = ""
    recipe: str = ""
    part: int = 0
    kind: str = ""
    suggested: str = ""
    why: str = ""
    columns: dict = field(default_factory=dict)
    units: dict = field(default_factory=dict)
    options: dict = field(default_factory=dict)        # key -> typed text
    save: bool = False
    save_name: str = ""
    everything: bool = False                          # show all options
    asks: tuple = ()                                  # what a proposed recipe asks for it
    hints: list = field(default_factory=list)        # entries that a refusal asked for
    named: list = field(default_factory=list)        # columns that a refusal offered to leave out
    more: bool = False                                # show all of the recipe's description

    @property
    def table(self):
        return None if self.info is None else self.info.tables[self.part]


def unit_of(fs: FileState, column: str) -> str:
    return canonical(fs.units.get(column) or fs.table.units.get(column, ""))


def sample_unit(fs: FileState) -> str:
    """The unit of the data column if it is of a whole sample, else ""."""
    argument = _Y.get(fs.kind)
    column = fs.columns.get(argument)
    if not column or column not in fs.table.columns:
        return ""
    unit = unit_of(fs, column)
    return unit if unit in state.SAMPLE_UNITS[argument] else ""


def from_moment(fs: FileState) -> bool:
    """Is the susceptibility to be made from a moment (divided by the field)?"""
    column = fs.columns.get("chi")
    return (fs.kind == "susceptibility" and bool(column) and column in fs.table.columns
            and unit_of(fs, column) in (*state.SAMPLE_UNITS["chi"], "mu_B"))


def map_axis(fs: FileState) -> str:
    """"Q", "angle" or "x" if the file is a map that has to be cut before it is one spectrum."""
    return next((a for a in ("Q", "angle", "x") if f"{a}_min" in fs.asks), "")


def needed(fs: FileState) -> list[state.Option]:
    """The fields that this file needs beyond its columns, each labelled with its unit."""
    if fs.recipe:
        try:
            recipe = Recipe.load(fs.recipe, project=fs.path.parent)
        except ValueError:
            return []
        kind = recipe.kind
        out = [state.asked_option(n, True, kind) for n in recipe.asks()]
        out += [state.asked_option(n, False, kind) for n in recipe.optional()]
        # a condition that the recipe takes from the file's header, which this file does not have
        out += [replace(state.option(key), required=True)
                for key, value in recipe.options.items()
                if isinstance(value, str) and value.startswith("meta:") and fs.table is not None
                and value[len("meta:"):] not in fs.table.meta]
        if kind in ("magnetization", "susceptibility"):
            out.append(state.option("direction"))
        columns, stated = recipe.columns, recipe.units
        set_ = recipe.options
    else:
        out, kind, set_ = _proposed_needs(fs), fs.kind, {}
        columns, stated = fs.columns, fs.units
    out += [state.asked_option(key, False, kind) for key in fs.hints]     # asked by a refusal
    once: dict = {}
    for spec in out:
        once.setdefault(spec.key, spec)
    out = sorted(once.values(), key=lambda s: s.key not in fs.hints)      # what solves a refusal
    typed = {k: v for k, v in fs.options.items() if v.strip()}
    units = state.column_units(kind, columns, stated, fs.table, dict(set_) | typed)
    return [state.in_unit(o, kind, units) for o in out]


def _proposed_needs(fs: FileState) -> list[state.Option]:
    """:func:`needed` of a file without a recipe."""
    columns = {a: c for a, c in fs.columns.items() if c and not a.startswith("_")}
    out = []
    if unit := sample_unit(fs):
        if unit in ("emu", "A m^2", "J/K", "mJ/K", "uJ/K"):
            out.append(replace(state.option("mass"), required=True))
        out += [replace(state.option(k), required=True) for k in ("molar_mass", "ions")]
    elif fs.kind == "heat-capacity" and columns.get("C"):
        out.append(replace(state.option("ions"), required=True))    # per mole of which?
    column = fs.columns.get("energy")
    if fs.kind == "optical-spectrum" and column and unit_of(fs, column) == "nm":
        out.append(replace(state.option("medium"), required=True))
    specs = state.option_specs(fs.kind, columns)
    if axis := map_axis(fs):
        out += [replace(state.option(k), required=True)
                for k in (f"{axis}_min", f"{axis}_max", "E_step")]
        if axis == "Q":
            specs = [s for s in specs if s.key != "Q"]
    if "angle" in columns:
        out.append(state.Option("plane", "Plane of the angle", "[direction at 0, at 90 degrees], "
                                "e.g. [\"z\", \"x\"]", None, True))
    # what a proposal asks for is not left at a default: absorption or emission, |Q|
    specs = [replace(s, required=True) if s.key in fs.asks else s for s in specs]
    if from_moment(fs) and not fs.columns.get("_H"):
        specs = [replace(s, required=True) if s.key == "field" else s for s in specs]
    if fs.kind == "lines":
        # one field for all lines if no column gives it, and then its direction
        if "B" not in columns:
            out.append(state.option("B"))
        if ("B" in columns or fs.options.get("B", "").strip()) and not any(
                columns.get(a) for a in ("angle", "nx", "directions")):
            out.append(replace(state.option("directions"), required=True))
    if fs.kind == "epr-spectrum" and "frequency_GHz" in fs.table.meta:
        stated = f"The file states {fs.table.meta['frequency_GHz']:g} GHz; empty: that one"
        specs = [replace(s, required=False, tip=stated) if s.key == "frequency" else s
                 for s in specs]
    have = {o.key for o in out}
    data = set(arguments(fs.kind))                      # those are columns, not fields
    out += [s for s in specs if s.key not in have and s.key not in data]
    return out


def lacking(fs: FileState) -> list[str]:
    """Labels of the fields and of the columns that still have to be filled in."""
    missing = [o.label for o in needed(fs) if o.required and not fs.options.get(o.key, "").strip()]
    if fs.recipe:
        return missing
    if not any(fs.columns.values()):
        return [*missing, "the column of the data"]
    x, y = _XY[fs.kind]
    return missing + [argument_title(fs.kind, a) for a in (x, y) if a in arguments(fs.kind)
                      and not fs.columns.get(a) and not (a == "T" and fs.options.get("T"))
                      and not (a == "B" and fs.kind == "lines")]      # zero field needs none


def argument_title(kind: str, argument: str) -> str:
    """What the dialog calls the column of an argument of a kind of data."""
    return _KIND_ARGUMENTS.get(kind, {}).get(argument) or _ARGUMENTS.get(argument, argument)


def build_recipe(fs: FileState) -> tuple[Recipe, dict]:
    """(recipe, values of its "ask:NAME") from the choices for a file; ValueError says what is
    missing."""
    missing = [o.label for o in needed(fs) if o.required and not fs.options.get(o.key, "").strip()]
    if missing:
        raise ValueError(f"fill in: {', '.join(missing)}")
    wanted = {o.key for o in needed(fs)}
    typed = {k: value_of(v) for k, v in fs.options.items() if v.strip() and k in wanted}
    part = _part_name(fs.info.tables, fs.part) if len(fs.info.tables) > 1 else None
    if fs.recipe:
        recipe = Recipe.load(fs.recipe, project=fs.path.parent)
        return (recipe if part is None else replace(recipe, part=part)), typed

    columns = {a: c for a, c in fs.columns.items() if c}
    if not columns:
        raise ValueError("choose at least the column of the data")
    if missing := lacking(fs):
        raise ValueError(f"choose the column of: {', '.join(missing)}")
    units = {c: u for c, u in fs.units.items() if u and c in columns.values()}
    steps, values, options = [], {}, dict(typed)
    table = fs.table
    if any(not np.isfinite(table.columns[c]).all() for c in columns.values() if c in table.columns):
        steps.append({"step": "drop_missing"})

    def ask(key):
        values[key] = typed[key]
        options.pop(key, None)
        return f"ask:{key}"

    if axis := map_axis(fs):        # a map is cut and binned, never pooled into one spectrum
        steps.append({"step": "crop", "column": "@_Q", "low": ask(f"{axis}_min"),
                      "high": ask(f"{axis}_max")})
        steps.append({"step": "rebin", "x": "@energy", "width": ask("E_step")})
        if axis == "Q":
            options["Q"] = ["ask:Q_min", "ask:Q_max"]
    elif "_Q" in columns:
        if "Q" in typed:
            del columns["_Q"]
        else:
            options["Q"] = "column:@_Q"
    if "medium" in typed:
        steps.append({"step": "air_to_vacuum", "column": "@energy", "medium": ask("medium")})
    if unit := sample_unit(fs):
        argument = _Y[fs.kind]
        molar = {"step": "molar", "column": f"@{argument}", "ions": ask("ions"),
                 "molar_mass": ask("molar_mass")}
        if "mass" in typed:
            molar |= {"mass": ask("mass"), "mass_unit": "mg"}
        if fs.kind == "magnetization":
            molar["to"] = "mu_B"
        steps.append(molar)
    elif "ions" in typed:
        steps.append({"step": "molar", "column": "@C", "ions": ask("ions")})
    if from_moment(fs):
        step = {"step": "susceptibility", "column": "@chi"}
        if columns.get("_H"):
            step["field"] = "@_H"
            options.setdefault("field", "column:@_H")
        else:
            unit = str(typed.get("field_unit") or "T")
            step |= {"field": typed["field"], "field_unit": unit}
            options["field_unit"] = unit
        steps.append(step)
    elif "_H" in columns:
        options.setdefault("field", "column:@_H")
    if (fs.kind == "epr-spectrum" and "frequency" not in options
            and "frequency_GHz" in table.meta):
        options["frequency"] = "meta:frequency_GHz"      # the condition that the file states
    for key in _ASKED:
        if key in typed and key in options:
            options[key] = ask(key)
    header = {"BYAPP": str(table.meta["BYAPP"]).split(",")[0]} if "BYAPP" in table.meta else {}
    match = {"extension": fs.path.suffix.lower(), **({"header": header} if header else {})}
    recipe = Recipe(fs.kind, columns, fs.info.format, {}, part, units, steps, options, match,
                    title=fs.save_name if fs.save else "")
    return recipe, values


def _read(path: Path, project) -> tuple:
    """For a thread: what the file holds, and what to suggest."""
    info = state.inspect_file(path, project)
    kind, why = state.suggest_kind(info.tables[0])
    columns = {}
    if kind:
        columns = state.suggest_columns(info, kind)[0]
    return info, kind, why, columns, state.proposal_asks(info, kind) if kind else ()


class ImportDialog(QDialog):
    """``entries`` of the files that were imported are added to the session by the dialog."""

    def __init__(self, session: state.Session, colours: dict, paths=(), parent=None):
        super().__init__(parent)
        self.session, self.colours = session, colours
        self.files: list[FileState] = []
        self.tasks = w.Tasks(self)
        self.imported: list[str] = []
        self._scheduled = False
        self.setWindowTitle("Import data")
        self.resize(*theme.DIALOG)
        self.setMinimumSize(*theme.DIALOG_MINIMUM)
        self.setAcceptDrops(True)
        outer = w.column(self, theme.L, theme.M)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)

        left = QWidget()
        box = w.column(left, 0, theme.S)
        box.addWidget(w.section("Files", first=True))
        self.list = QListWidget()
        self.list.setAccessibleName("files to import")
        self.list.setObjectName("files")                  # flat, as the list of the window
        self.list.setWordWrap(True)                       # "needs: ..." is read in full
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.list.currentRowChanged.connect(lambda _: self.refresh())
        box.addWidget(self.list, 1)
        box.addLayout(w.row(w.button("Add files...", self.choose), w.button(
            "Remove", self.remove, "Take the file out of this list", name="remove file")))
        split.addWidget(left)

        self.scroll = QScrollArea()
        self.scroll.setMinimumWidth(theme.DIALOG_COLUMNS[1])     # its fields are not cut short
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        split.addWidget(self.scroll)

        right = QWidget()
        box = w.column(right, 0, theme.S)
        self.format = w.muted("")
        box.addWidget(self.format)
        self.notes = w.label("", "banner-warn", selectable=True)
        box.addWidget(self.notes)
        self.tabs = QTabWidget()
        self.tabs.tabBar().setAccessibleName("table or plot of the preview")
        self.preview = w.table("preview of the file", [])
        self.tabs.addTab(self.preview, "Table")
        self.plot = pg.PlotWidget(axisItems=plots._axes())
        self.plot.setAccessibleName("preview plot")
        self.plot.setMenuEnabled(False)
        self.tabs.addTab(self.plot, "Plot")
        box.addWidget(self.tabs, 1)
        split.addWidget(right)
        split.setSizes(list(theme.DIALOG_COLUMNS))
        split.setHandleWidth(theme.EDGE)
        outer.addWidget(split, 1)

        self.message = w.label("", "banner-error", selectable=True)
        self.message.hide()
        outer.addWidget(self.message)
        self.all = w.button("Use these settings for all files", self.apply_to_all,
                            "Copy kind, columns, units, recipe and conditions to the files with "
                            "the same columns")
        self.ok = w.button("Import", self.import_files, "Add the files to the project (Ctrl+Return)",
                           primary=True)
        for keys in ("Ctrl+Return", "Ctrl+Enter"):
            QShortcut(QKeySequence(keys), self, lambda: self.ok.isEnabled() and self.import_files())
        buttons = w.row(self.all, stretch=False)
        buttons.addStretch(1)
        buttons.addWidget(w.button("Close", self.reject, "Close without importing"))
        buttons.addWidget(self.ok)
        outer.addLayout(buttons)
        self.add(paths)
        self.refresh()

    # ------------------------------------------------------------ files
    @property
    def current(self) -> FileState | None:
        row = self.list.currentRow()
        return self.files[row] if 0 <= row < len(self.files) else None

    def choose(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Data files")
        self.add(paths)

    def add(self, paths) -> None:
        taken = {f.name for f in self.files}
        for path in map(Path, paths):
            if not path.is_file() or any(f.path == path for f in self.files):
                continue
            stem = re.sub(r"[^A-Za-z0-9_+-]+", "_", path.stem) or "data"
            name, i = self.session.free_name(stem), 2
            while name in taken:
                name, i = self.session.free_name(f"{stem}_{i}"), i + 1
            taken.add(name)
            fs = FileState(path, name, save_name=path.suffix.lstrip(".") + "_recipe")
            self.files.append(fs)
            self.list.addItem(QListWidgetItem(path.name))
            project = self.session.folder
            self.tasks.start(("read", str(path)), lambda p=path, d=project: _read(p, d),
                             lambda out, error, f=fs: self._was_read(f, out, error))
        if self.list.currentRow() < 0 and self.files:
            self.list.setCurrentRow(0)

    def _was_read(self, fs: FileState, out, error) -> None:
        if fs not in self.files:
            return
        if error is not None:
            fs.error = str(error)
        else:
            fs.info, fs.suggested, fs.why, fs.columns, fs.asks = out
            fs.kind = fs.suggested or "optical-spectrum"
            if not fs.suggested:
                fs.columns = dict.fromkeys(arguments(fs.kind))
            if fs.info.marked:          # of several, one of the kind that the file looks like
                found = [(name, Recipe.load(name, project=fs.path.parent).kind)
                         for name in fs.info.marked]
                fs.recipe, fs.kind = next((f for f in found if f[1] == fs.suggested), found[0])
        self.refresh()

    def remove(self) -> None:
        row = self.list.currentRow()
        if 0 <= row < len(self.files):
            del self.files[row]
            self.list.takeItem(row)
            self.refresh()

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        self.add([u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()])

    # ------------------------------------------------------------ the form
    def keyPressEvent(self, event) -> None:
        """Return goes on to the next field; it imports only with Ctrl or on the button."""
        if event.key() not in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            super().keyPressEvent(event)
            return
        focus = self.focusWidget()
        if isinstance(focus, QPushButton):
            focus.click()
        elif not event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.focusNextPrevChild(True)

    def _marks(self) -> None:
        """What the list says of each file."""
        for i, fs in enumerate(self.files):
            if fs.info is None:
                mark = "  (cannot be read)" if fs.error else "  (reading...)"
                why = state.in_window(fs.error, fs.kind)
            elif missing := lacking(fs):
                mark, why = f"  (needs: {w.symbols(', '.join(missing))})", state.in_window(fs.error, fs.kind)
            else:
                mark, why = "  (not imported)" if fs.error else "", state.in_window(fs.error, fs.kind)
            self.list.item(i).setText(fs.path.name + mark)
            self.list.item(i).setToolTip(why or str(fs.path))

    def refresh(self) -> None:
        self._scheduled = False
        focus = self.focusWidget().accessibleName() if self.focusWidget() else ""
        fs = self.current
        self._marks()
        if (old := self.scroll.takeWidget()) is not None:
            for child in old.findChildren(QWidget):
                child.blockSignals(True)                  # what is thrown away says nothing more
            old.hide()
            old.deleteLater()
        body = QWidget()
        box = w.column(body, theme.S, theme.S)
        error = state.in_window(fs.error, fs.kind) if fs else ""
        self.message.setText(w.sentence(w.symbols(error)))
        self.message.setVisible(bool(error))
        self.ok.setEnabled(any(f.info is not None for f in self.files))
        self.all.setEnabled(len(self.files) > 1)
        if fs is None or fs.info is None:
            box.addWidget(w.label("Add files, or drop them on this window." if fs is None else
                                  ("This file cannot be read." if fs.error else "Reading...")))
            box.addStretch(1)
            self.scroll.setWidget(body)
            self.format.setText("")
            self.notes.hide()
            self.preview.setRowCount(0)
            self.preview.setColumnCount(0)
            self.plot.clear()
            return
        self._form(box, fs)
        w.align_forms(body)
        box.addStretch(1)
        self.scroll.setWidget(body)
        self._preview(fs)
        if focus:
            for child in body.findChildren(QWidget):
                if child.accessibleName() == focus:
                    child.setFocus()
                    break

    def _later(self) -> None:
        """Rebuild the form after the signal that is being handled: its widget goes."""
        if not self._scheduled:
            self._scheduled = True
            QTimer.singleShot(0, self.refresh)

    def _set(self, what: str, value, key=None) -> None:
        fs = self.current
        if fs is None:
            return
        if key is None:
            setattr(fs, what, value)
        else:
            getattr(fs, what)[key] = value
        if what == "kind":
            try:
                fs.columns = state.suggest_columns(fs.info, value, fs.part)[0]
            except ValueError:
                fs.columns = dict.fromkeys(arguments(value))
        if what in ("kind", "part"):
            fs.asks = state.proposal_asks(fs.info, fs.kind, fs.part)
        if what in ("kind", "part", "recipe"):
            fs.hints, fs.named = [], []                    # a refusal of other choices
        if what in ("kind", "recipe", "part", "columns", "units", "everything", "more"):
            if what == "recipe" and value:
                fs.kind = Recipe.load(value, project=fs.path.parent).kind
            self._later()

    def _typed(self, fs: FileState, what: str, text: str, key=None) -> None:
        """Keep what is typed as it is typed, so that Ctrl+Return takes it too."""
        if key is None:
            setattr(fs, what, text.strip())
        else:
            getattr(fs, what)[key] = text
        self._marks()

    def _line(self, name: str, fs: FileState, what: str, key=None, **more) -> QLineEdit:
        held = getattr(fs, what) if key is None else getattr(fs, what).get(key, "")
        edit = w.line(name, held, **more)
        edit.textChanged.connect(lambda text: self._typed(fs, what, text, key))
        return edit

    def _form(self, box, fs: FileState) -> None:
        form = w.form()
        form.addRow("Name", self._line("name of the new data set", fs, "name"))
        known = library(fs.path.parent)
        choices = [(f"{n}  (suggested)", n) for n in fs.info.marked]
        choices.append(("choose the columns myself", ""))
        choices += [(n, n) for n in known if n not in fs.info.marked]
        form.addRow("Recipe", w.combo("recipe of the file", choices, fs.recipe,
                                      lambda v: self._set("recipe", v),
                                      "A recipe of your library, or choose by hand below"))
        if len(fs.info.tables) > 1:
            parts = [(t.label or f"part {i}", i) for i, t in enumerate(fs.info.tables)]
            form.addRow("Table", w.combo("table in the file", parts, fs.part,
                                         lambda v: self._set("part", v),
                                         "The file holds several tables"))
        if fs.recipe:
            try:
                recipe = Recipe.load(fs.recipe, project=fs.path.parent)
            except ValueError as error:
                box.addWidget(w.banner(str(error), "error"))
                return
            box.addLayout(form)
            box.addWidget(w.label(recipe.title or fs.recipe, bold=True))
            self._describe(box, fs, recipe.description)
        else:
            kinds_ = [(title + ("  (suggested)" if k == fs.suggested else ""), k)
                      for k, (title, _) in state.KIND_TITLES.items()]
            form.addRow("Kind of data", w.combo("kind of data", kinds_, fs.kind,
                                                lambda v: self._set("kind", v),
                                                "What was measured"))
            box.addLayout(form)
            if fs.suggested == fs.kind and fs.why:
                box.addWidget(w.muted(f"Suggested because {fs.why}. Please check."))
            self._columns(box, fs)
        self._conditions(box, fs)
        box.addWidget(w.section("Keep the choices"))
        if not fs.recipe:
            box.addWidget(w.check("Save as a recipe for this instrument", fs.save,
                                  lambda on: self._set("save", on),
                                  f"Written to {user_folder()}; later files like this one are "
                                  "then recognised"))
            form = w.form()
            form.addRow("Recipe name", self._line("name of the recipe", fs, "save_name"))
            box.addLayout(form)
        else:
            box.addWidget(w.muted("The project stores the recipe with the data set."))

    def _describe(self, box, fs: FileState, text: str) -> None:
        """The first sentence; the rest behind "More", so that the fields stay in view."""
        first, *rest = re.split(r"(?<=\.)\s+(?=[A-Z])", text.strip(), maxsplit=1)
        box.addWidget(w.muted(text if fs.more else first))
        if rest:
            box.addLayout(w.row(w.button("Less" if fs.more else "More", lambda: self._set(
                "more", not fs.more), "The rest of the description of the recipe",
                name="more about the recipe")))

    def _columns(self, box, fs: FileState) -> None:
        box.addWidget(w.section("Columns"))
        table = fs.table
        names = [*table.columns, *table.text]

        def shown(column):
            unit = table.units.get(column, "")
            return f"{column}  [{unit}]" if unit else column
        wanted = list(arguments(fs.kind))
        if fs.kind in ("susceptibility", "heat-capacity"):
            wanted.append("_H")
        wanted.append("sigma")
        form = w.form()
        for argument in wanted:
            items = [("not in the file", None), *((shown(n), n) for n in names)]
            form.addRow(argument_title(fs.kind, argument), w.combo(
                f"column of {argument}", items, fs.columns.get(argument),
                lambda v, a=argument: self._set("columns", v, a),
                "A column of the file; a suggestion is chosen where the units leave one"))
        box.addLayout(form)
        box.addWidget(w.muted("Filled in where the units or names of the columns leave one "
                              "choice. Please check them against the preview."))
        unitless = [c for c in dict.fromkeys(filter(None, fs.columns.values()))
                    if c in table.columns and not table.units[c]]
        if unitless:
            box.addWidget(w.muted("The file states no unit for these columns:"))
            form = w.form()
            for column in unitless:
                box_ = w.combo(f"unit of {column}", ["", *_UNITS], fs.units.get(column, ""),
                               lambda v, c=column: self._set("units", v, c), "Unit of the column",
                               editable=True)
                box_.editTextChanged.connect(
                    lambda text, c=column: self._typed(fs, "units", text.strip(), c))
                form.addRow(column, box_)
            box.addLayout(form)

    def _conditions(self, box, fs: FileState) -> None:
        specs = needed(fs)
        if not specs:
            return
        box.addWidget(w.section("Conditions"))
        main = {"T", "Ei", "Q", "direction", "background", "resolution", "frequency", "sigma",
                "field", "lattice", "kind", "upper", "B", "energy_unit", "at_0", "at_90",
                "detectors", "geometry"}
        form = w.form()
        hidden = 0
        for spec in specs:
            if not (spec.required or spec.key in main or fs.everything
                    or fs.options.get(spec.key) or spec.key in fs.hints):
                hidden += 1
                continue
            label = w.symbols(spec.label) + ("\u00a0*" if spec.required else "")
            current = fs.options.get(spec.key, "")
            if spec.key == "ignore" and fs.named:
                form.addRow(label, self._left_out(fs, spec))
            elif spec.choices:
                unset = "not given" if spec.default is None else f"default ({spec.default})"
                items = [("choose..." if spec.required else unset, ""),
                         *spec.choices]
                form.addRow(label, w.combo(spec.label, items, current,
                                           lambda v, k=spec.key: self._set("options", v, k),
                                           spec.tip))
            elif isinstance(spec.default, bool):
                form.addRow(label, w.check(
                    "", current == "true" if current else spec.default,
                    lambda on, k=spec.key: self._set("options", text_of(on), k), spec.tip,
                    spec.label))
            else:
                placeholder = ("needed" if spec.required else "" if spec.default is None else
                               f"default {text_of(spec.default)}")
                edit = w.line(spec.label, current, tip=spec.tip, placeholder=placeholder)
                edit.textChanged.connect(
                    lambda text, k=spec.key: self._typed(fs, "options", text, k))
                form.addRow(label, edit)
        box.addLayout(form)
        if fs.recipe and (said := Recipe.load(fs.recipe, project=fs.path.parent).header_says(
                fs.path, fs.table.meta)):
            box.addWidget(w.muted(said))
        if hidden:
            box.addWidget(w.button(f"Show {hidden} more options", lambda: self._set(
                "everything", True), "Options that are seldom needed", name="show all options"))
        if any(s.required for s in specs):
            box.addWidget(w.muted("* needed"))

    def _left_out(self, fs: FileState, spec) -> QWidget:
        """A box per column that a refusal offered to leave out; none is ticked for the user."""
        holder = QWidget()
        box = w.column(holder, 0, theme.XS)
        ticked = [n.strip() for n in fs.options.get("ignore", "").split(",") if n.strip()]

        def toggle(on: bool, name: str) -> None:
            now = [n.strip() for n in fs.options.get("ignore", "").split(",") if n.strip()]
            now = [n for n in now if n != name] + ([name] if on else [])
            self._typed(fs, "options", ", ".join(now), "ignore")
        for name in dict.fromkeys([*fs.named, *ticked]):
            box.addWidget(w.check(name, name in ticked,
                                  lambda on, n=name: toggle(on, n), spec.tip,
                                  f"leave out column {name}"))
        return holder

    # ------------------------------------------------------------ preview
    def _preview(self, fs: FileState) -> None:
        table = fs.table
        self.format.setText(f"Format detected: {fs.info.format}. {len(table)} rows.")
        self.format.setToolTip("\n".join(f"{k} = {v}" for k, v in list(table.meta.items())[:30]
                                         if not str(k).startswith("_")))
        self.notes.set_messages([w.symbols(w.plain(note)) for note in table.notes])
        self.notes.setVisible(bool(table.notes))
        names = [*table.columns, *table.text]
        shown = min(len(table), 100)
        self.preview.setColumnCount(len(names))
        self.preview.setRowCount(shown)
        self.preview.setHorizontalHeaderLabels(
            [w.symbols(f"{n} [{table.units[n]}]") if table.units.get(n) else n for n in names])
        for j, name in enumerate(names):
            values = table.columns.get(name)
            side = Qt.AlignmentFlag.AlignLeft if values is None else Qt.AlignmentFlag.AlignRight
            head = self.preview.horizontalHeaderItem(j)      # a name stands over its numbers
            head.setTextAlignment(side | Qt.AlignmentFlag.AlignVCenter)
            for i in range(shown):
                text = table.text[name][i] if values is None else w.number(float(values[i]), 8)
                self.preview.setItem(i, j, w.cell(text, number=values is not None))
        self.preview.resizeColumnsToContents()
        self._plot(fs)

    def _plot(self, fs: FileState) -> None:
        table, c = fs.table, self.colours
        columns = fs.columns
        if fs.recipe:
            try:
                recipe = Recipe.load(fs.recipe, project=fs.path.parent)
            except ValueError:
                return
            columns = {a: next((n for n in (v if isinstance(v, list) else [v])
                                if n in table.columns and np.isfinite(table.columns[n]).any()),
                               None) for a, v in recipe.columns.items()}
        x_arg, y_arg = _XY.get(fs.kind, (None, None))
        self.plot.clear()
        self.plot.setBackground(c["surface"])
        plots._style(self.plot.getPlotItem(), c)
        y = columns.get(y_arg)
        x = columns.get(x_arg)
        if y not in table.columns:
            self.plot.setTitle("Choose the column of the data to see it here", color=c["muted"])
            return
        self.plot.setTitle(None)
        values = table.columns[y]
        at = table.columns[x] if x in table.columns else np.arange(len(values), dtype=float)
        good = np.isfinite(at) & np.isfinite(values)
        self.plot.plot(at[good], values[good], pen=None, symbol="o", symbolSize=theme.MARKER_SMALL,
                       symbolBrush=c["series"][0], symbolPen=None)
        plots._label(self.plot.getPlotItem(), "left", w.symbols(y), c)
        plots._label(self.plot.getPlotItem(), "bottom",
                     w.symbols(x) if x in table.columns else "row", c)
        self.plot.autoRange()

    # ------------------------------------------------------------ import
    def apply_to_all(self) -> None:
        fs = self.current
        if fs is None or fs.info is None:
            return
        same = [f for f in self.files if f is not fs and f.info is not None
                and list(f.table.columns) == list(fs.table.columns)]
        for other in same:
            for key in ("recipe", "kind", "columns", "units", "options", "hints", "named"):
                setattr(other, key, copy.deepcopy(getattr(fs, key)))
        skipped = len(self.files) - 1 - len(same)
        self.message.setText(f"Settings copied to {len(same)} file(s)"
                             + (f"; {skipped} with other columns are unchanged." if skipped
                                else "."))
        self.message.setVisible(True)

    def import_files(self) -> None:
        """Add every file that is complete; the others stay, with the reason."""
        jobs = []
        for fs in self.files:
            if fs.info is None:
                continue
            fs.error = ""
            try:
                recipe, values = build_recipe(fs)
                if fs.save and not fs.recipe:
                    if not NAME.fullmatch(fs.save_name):
                        raise ValueError("give the recipe a plain name")
                jobs.append((fs, recipe, values))
            except ValueError as error:
                fs.error = str(error)
        doc, folder = copy.deepcopy(self.session.doc), self.session.folder
        work = [(fs.path, self.session.free_name(fs.name), recipe, values)
                for fs, recipe, values in jobs]

        def read():
            out = []
            names = {e["name"] for e in doc.get("data", [])}
            for path, name, recipe, values in work:
                stem, i = name, 2
                while name in names:
                    name, i = f"{stem}_{i}", i + 1
                try:
                    entry, _ = state.make_entry(doc, folder, path, name, recipe, values)
                except ValueError as error:
                    out.append(str(error))
                    continue
                names.add(name)
                doc.setdefault("data", []).append(entry)
                doc["version"] = 2
                out.append(entry)
            return out

        self.ok.setEnabled(False)
        self.tasks.start("import", read, lambda out, error: self._imported(jobs, out, error))

    def _imported(self, jobs, out, error) -> None:
        self.ok.setEnabled(True)
        if error is not None:
            self.message.setText(f"Import failed: {error}")
            self.message.setVisible(True)
            return
        entries, done = [], []
        for (fs, recipe, _), result in zip(jobs, out):
            if isinstance(result, str):
                fs.error = result
                # the fields that the refusal names are shown, so that it can be solved here
                fs.hints = list(dict.fromkeys([*fs.hints, *state.asked_in(result)]))
                if column := state.ignore_named(result):
                    fs.named = list(dict.fromkeys([*fs.named, column]))
                continue
            if fs.save and not fs.recipe:
                try:
                    user_folder().mkdir(parents=True, exist_ok=True)
                    recipe.save(user_folder() / f"{fs.save_name}.json")
                except OSError as failure:
                    fs.error = (f"the recipe was not saved: {failure.strerror or failure}; "
                                "choose another name, or untick saving")
                    continue
            entries.append(result)
            done.append(fs)
        if entries:
            self.session.add_entries(entries)
            self.imported += [e["name"] for e in entries]
        for fs in done:
            row = self.files.index(fs)
            del self.files[row]
            self.list.takeItem(row)
        if not self.files:
            self.accept()
            return
        self.refresh()
