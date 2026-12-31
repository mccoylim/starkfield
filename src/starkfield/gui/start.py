# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""The dialog that starts a project from a crystal structure, from published parameters or from
observed levels. What is typed goes to :func:`state.start_project`; the sentences of what was
assumed are shown before the project is made."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QComboBox, QDialog, QFileDialog, QPlainTextEdit, QScrollArea,
                               QWidget)

from ..ion import SUPPORTED_IONS
from ..symmetry import HERMANN_MAUGUIN
from . import names, state, theme
from . import widgets as w

#: the convention of published parameters; the paper states it, so none is chosen for the user
_CONVENTIONS = (("choose...", ""), ("Wybourne, as Reid, Dieke and qlanth write it", "starkfield"),
                ("Wybourne-Carnall, with B and S", "carnall"),
                ("Stevens, of the ground multiplet", "stevens"),
                ("Hutchings, A times <r^n>", "ar"))
_ENERGY_UNITS = ("cm^-1", "meV", "K", "THz", "GHz")
_INTRO = {
    "cif": "The crystal-field parameters are estimated from a point-charge model of the "
           "structure. They are a place to start a fit, not a result.",
    "parameters": "Type the values as the publication prints them, and state its convention and "
                  "unit. All parameters of the site group stay free for a fit.",
    "levels": "Type the observed level energies. The project starts with all parameters of the "
              "site group free; the levels are what a fit is compared with.",
}
_EXAMPLE = {"parameters": "B20 = -216\nB40 = 80\nB43 = 1200",
            "levels": "2F7/2: 0 231 424 543\n2F5/2: 10293 10427 10697"}


class StartDialog(QDialog):
    """``create(prepared)`` makes the project; it returns False to keep the dialog open.
    ``prepared`` is the last check of what is typed, or None."""

    def __init__(self, how: str, create: Callable, parent=None):
        super().__init__(parent)
        self.how, self.create = how, create
        self.prepared = None
        self._path = ""
        self._asked = 0                                    # a check of older text is dropped
        self.tasks = w.Tasks(self)
        self.setWindowTitle(state.STARTS[how])
        self.resize(*theme.START)
        self.setMinimumSize(*theme.START_MINIMUM)
        outer = w.column(self, theme.L, theme.M)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        body = QWidget()
        box = w.column(body, theme.S, theme.S)
        box.addWidget(w.muted(_INTRO[how]))
        form = w.form()
        self.fields: dict[str, QWidget] = {}
        getattr(self, f"_{how}")(form)
        box.addLayout(form)
        if how != "cif":
            self.text = QPlainTextEdit()
            self.text.setAccessibleName("parameters" if how == "parameters" else "observed levels")
            self.text.setPlaceholderText(_EXAMPLE[how])
            self.text.setTabChangesFocus(True)
            self.text.textChanged.connect(self._changed)
            box.addWidget(w.muted("One parameter per line, as \"B20 = -216\"." if how ==
                                  "parameters" else "One multiplet per line, the energies after "
                                  "a colon, lowest first; lines without a name form one list."))
            box.addWidget(self.text, 1)
        self.notes_head = w.section("What is assumed")
        self.notes = w.label("", "banner-info", selectable=True)
        self.notes.setAccessibleName("what is assumed")
        box.addWidget(self.notes_head)
        box.addWidget(self.notes)
        box.addStretch(0 if how != "cif" else 1)
        w.align_forms(body)
        self.scroll.setWidget(body)
        outer.addWidget(self.scroll, 1)
        self.message = w.label("", "banner-error", selectable=True)
        outer.addWidget(self.message)
        self.check = w.button("Check what is assumed", self.run_check,
                              "Read what is typed and say what the project assumes")
        self.ok = w.button("Create project", self.make, "Make the project (Ctrl+Return)",
                           primary=True)
        for button in (self.check, self.ok):
            button.setAutoDefault(False)
        for keys in ("Ctrl+Return", "Ctrl+Enter"):
            QShortcut(QKeySequence(keys), self, lambda: self.ok.isEnabled() and self.make())
        buttons = w.row(self.check, stretch=False)
        buttons.addStretch(1)
        close = w.button("Close", self.reject, "Close without making a project")
        close.setAutoDefault(False)
        buttons.addWidget(close)
        buttons.addWidget(self.ok)
        outer.addLayout(buttons)
        self._changed()

    # ------------------------------------------------------------ the fields
    def _combo(self, form, key: str, label: str, items, tip: str, current="") -> QComboBox:
        box = w.combo(label, items, current, lambda _: self._changed(), tip)
        form.addRow(label, box)
        self.fields[key] = box
        return box

    def _line(self, form, key: str, label: str, tip: str, placeholder: str = ""):
        edit = w.line(label, tip=tip, placeholder=placeholder)
        edit.textChanged.connect(lambda _: self._changed())
        form.addRow(label, edit)
        self.fields[key] = edit
        return edit

    def _ions(self, form, first: str) -> None:
        self._combo(form, "ion", "Ion", [(first, ""), *((i, i) for i in SUPPORTED_IONS)],
                    "Element and charge of the magnetic ion")

    def _groups(self, form, first: str) -> None:
        groups = [(first, ""), *((f"{n}  ({hm})", n) for n, hm in HERMANN_MAUGUIN.items())]
        self._combo(form, "group", "Point group", groups,
                    "Site symmetry of the ion; it decides which parameters exist")

    def _units(self, form) -> None:
        units = [("choose...", ""), *((w.symbols(u), u) for u in _ENERGY_UNITS)]
        self._combo(form, "unit", "Unit of the values", units,
                    "The unit of the numbers that are typed; it is never guessed")

    def _cif(self, form) -> None:
        self.file = w.line("CIF file", read_only=True, placeholder="none chosen")
        choose = w.button("Choose...", self.choose, "A crystal structure in CIF format",
                          name="choose the CIF file")
        choose.setAutoDefault(False)
        row = w.row(self.file, choose, stretch=False)
        row.setStretch(0, 1)
        form.addRow("CIF file", row)
        self.fields["file"] = self.file
        self.sites = self._combo(form, "site", "Site of the ion", [("choose the file first", "")],
                                 "The crystallographic site that the magnetic ion takes")
        self.sites.setEnabled(False)
        self._ions(form, "as the file states it")
        self._line(form, "charges", "Ligand charges", "In units of the elementary charge, for "
                   "example \"O = -2\"; empty: the oxidation states of the file", "O = -2")
        self._line(form, "rmax", "Largest ligand distance (\u00c5)",
                   "Ligands beyond it are left out", "default")

    def _parameters(self, form) -> None:
        self._ions(form, "choose...")
        self._combo(form, "convention", "Convention",
                    [(w.symbols(text), value) for text, value in _CONVENTIONS],
                    "How the publication writes its parameters")
        self._units(form)
        self._combo(form, "basis", "Basis", [(label, key) for key, label in names.BASES.items()],
                    "All states: J mixing included. One multiplet: fast, no J mixing", "full")
        self._groups(form, "the highest that allows the set")

    def _levels(self, form) -> None:
        self._ions(form, "choose...")
        self._units(form)
        self._groups(form, "none (all parameters free)")

    def choose(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Crystal structure", "",
                                              "CIF (*.cif);;All files (*)")
        if path:
            self.read(path)

    def read(self, path: str | Path) -> None:
        """Take a CIF file: its sites are offered, the only candidate chosen."""
        self._path = str(path)
        self.file.setText(Path(path).name)
        self.file.setToolTip(str(path))
        self.sites.clear()
        self.sites.setEnabled(False)
        try:
            sites, candidates = state.cif_sites(path)
        except ValueError as error:
            self.sites.addItem("the file cannot be read", "")
            self._changed()
            self._say(str(error))
            return
        offered = [(label, element) for label, element in sites
                   if not candidates or label in candidates]
        if len(offered) != 1:
            self.sites.addItem("choose...", "")
        for label, element in offered:
            self.sites.addItem(f"{label}  ({element})", label)
        self.sites.setEnabled(True)
        self._changed()

    # ------------------------------------------------------------ check and make
    def values(self) -> dict:
        out = {}
        for key, box in self.fields.items():
            out[key] = box.currentData() if isinstance(box, QComboBox) else box.text()
        if self.how == "cif":
            out["file"] = self._path
        else:
            out["text"] = self.text.toPlainText()
        return out

    def _changed(self) -> None:
        """What was checked no longer holds once a field changes."""
        self._asked += 1
        self.prepared = None
        if not hasattr(self, "ok"):
            return
        self.ok.setEnabled(False)
        self.notes.hide()
        self.notes_head.hide()
        self.message.hide()

    def _say(self, sentence: str) -> None:
        self.message.setText(w.sentence(w.symbols(sentence)))
        self.message.show()

    def run_check(self) -> None:
        if self.tasks.busy:
            return
        self._changed()
        values, how, asked = self.values(), self.how, self._asked

        def then(prepared, error):
            if asked != self._asked:
                return
            if error is not None:
                self._say(str(error) if isinstance(error, ValueError)
                          else f"{type(error).__name__}: {error}")
                return
            self.prepared = prepared
            self.notes.set_messages([w.minus(w.symbols(note)) for note in prepared.notes]
                                    or ["Nothing beyond what is typed."])
            self.notes.show()
            self.notes_head.show()
            self.ok.setEnabled(True)
            QTimer.singleShot(0, lambda: self.scroll.verticalScrollBar().setValue(
                self.notes_head.y()))                  # the sentences are read first
        self.tasks.start(("start", asked), lambda: state.start_project(how, values), then)

    def make(self) -> None:
        if self.prepared is not None and self.create(self.prepared):
            self.accept()
