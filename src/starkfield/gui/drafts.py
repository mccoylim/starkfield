# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Text that was typed into a field and is not yet in the project.

One rule for every field of the window: what is typed is kept here until it has been taken into the
project. A refresh puts it back into its field; only success, Escape or "Discard the typed text"
drop it. :meth:`starkfield.gui.window.MainWindow.commit` takes everything that is waiting before
the window saves, fits, exports, imports, undoes, changes the page, the theme, the unit or the
convention, or closes.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import QComboBox, QPlainTextEdit, QWidget


@dataclass
class Draft:
    texts: dict          # field -> what it holds
    apply: Callable      # takes texts; raises ValueError if they cannot be read


def read(editor: QWidget) -> str:
    if isinstance(editor, QPlainTextEdit):
        return editor.toPlainText()
    return editor.currentText() if isinstance(editor, QComboBox) else editor.text()


def write(editor: QWidget, text: str) -> None:
    blocked = editor.blockSignals(True)
    if isinstance(editor, QPlainTextEdit):
        editor.setPlainText(text)
    elif isinstance(editor, QComboBox):
        editor.setEditText(text)
    else:
        editor.setText(text)
        editor.setModified(True)
    editor.blockSignals(blocked)


class Drafts(QObject):
    """The typed texts that wait, by the field (or group of fields) that holds them."""

    def __init__(self, window):
        super().__init__(window)
        self.window_ = window
        self.waiting: dict[tuple, Draft] = {}
        self._escape: dict[QObject, tuple] = {}         # editor -> (key, editors, initial)

    def __bool__(self) -> bool:
        return bool(self.waiting)

    def bind(self, key: tuple, editors: dict, apply: Callable, leave: bool = False) -> None:
        """Watch ``editors`` (field -> line edit or editable combo), which show what the project
        holds. ``apply`` gets {field: text}. leave: take the text when the field loses the
        keyboard, for a field that stands alone; a group waits for Return or its button."""
        initial = {f: read(e) for f, e in editors.items()}
        if draft := self.waiting.get(key):
            draft.apply = apply
            for name, editor in editors.items():
                if name in draft.texts and draft.texts[name] != initial[name]:
                    write(editor, draft.texts[name])

        def typed(*_):
            texts = {f: read(e) for f, e in editors.items()}
            if texts == initial:
                self.waiting.pop(key, None)
            else:
                self.waiting[key] = Draft(texts, apply)
            self.window_.drafts_changed()

        for editor in editors.values():
            line = editor.lineEdit() if isinstance(editor, QComboBox) else editor
            line.textEdited.connect(typed)
            line.returnPressed.connect(lambda: self.commit(key))
            if isinstance(editor, QComboBox):
                editor.activated.connect(typed)
            if leave:
                line.editingFinished.connect(lambda: self.commit(key))
            self._escape[line] = key, editor, editors, initial
            line.installEventFilter(self)
            line.destroyed.connect(lambda _=None, e=line: self._escape.pop(e, None))

    def eventFilter(self, watched, event) -> bool:
        """Escape in a field with typed text takes the text back (and does not stop the fit)."""
        kind = event.type()
        if kind in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress) and (
                event.key() == Qt.Key.Key_Escape) and (found := self._escape.get(watched)):
            key, _, editors, initial = found
            if key in self.waiting:
                if kind == QEvent.Type.ShortcutOverride:
                    event.accept()
                    return True
                del self.waiting[key]
                for name, editor in editors.items():
                    write(editor, initial[name])
                self.window_.drafts_changed()
                return True
        return False

    def commit(self, key: tuple | None = None) -> bool:
        """Take one waiting text (or all) into the project. False: one cannot be read; it stays,
        and the message above the page says why."""
        for one in list(self.waiting) if key is None else [key]:
            draft = self.waiting.pop(one, None)
            if draft is None:
                continue
            if not self.window_.attempt(lambda d=draft: d.apply(d.texts), redraw=True):
                self.waiting[one] = draft
                self.window_.drafts_refused()
                return False
        self.window_.drafts_changed()
        return True

    def apply(self, key: tuple, editors: dict, apply: Callable) -> bool:
        """The button of a form: take what its fields hold, typed or not."""
        if key in self.waiting:
            return self.commit(key)
        texts = {f: read(e) for f, e in editors.items()}
        return self.window_.attempt(lambda: apply(texts), redraw=True)

    def clear(self) -> None:
        self.waiting.clear()
        self.window_.drafts_changed()
