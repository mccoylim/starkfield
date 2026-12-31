# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Small building blocks of the window: labelled controls that all have an accessible name, inline
messages, tables, and work in a thread."""
from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from html import escape

from PySide6.QtCore import QObject, QRect, QRunnable, QSize, Qt, QThreadPool, Signal
from PySide6.QtGui import QFontMetricsF, QPainter, QPalette
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QFormLayout,
                               QHBoxLayout, QHeaderView, QLabel, QLineEdit, QPushButton,
                               QSizePolicy, QSpinBox, QStyle, QStyledItemDelegate,
                               QStyleOptionSpinBox, QStyleOptionViewItem,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from . import icons, style, theme
from .names import MINUS, minus, plain, sentence, symbols  # noqa: F401  (used as w.minus ...)

# ---------------------------------------------------------------- work off the main thread


class _Signals(QObject):
    done = Signal(object, object)                      # (result, exception)


class _Task(QRunnable):
    def __init__(self, function):
        super().__init__()
        self.function, self.signals = function, _Signals()
        self.setAutoDelete(False)

    def run(self):
        try:
            out, error = self.function(), None
        except BaseException as failure:                # given to the main thread
            out, error = None, failure
        try:
            self.signals.done.emit(out, error)
        except RuntimeError:                            # the window was closed meanwhile
            pass


class Tasks(QObject):
    """Runs functions in threads and hands the result to the main thread. A function must not
    touch widgets or the session."""

    idle = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(2)
        self._running: dict = {}

    @property
    def busy(self) -> bool:
        return bool(self._running)

    def running(self, key) -> bool:
        return key in self._running

    def start(self, key, function: Callable, then: Callable) -> None:
        """``then(result, exception)`` on the main thread. A key that is running is not started
        again."""
        if key in self._running:
            return
        task = _Task(function)
        self._running[key] = task, then
        task.signals.done.connect(lambda out, error, key=key: self._finish(key, out, error),
                                  Qt.ConnectionType.QueuedConnection)
        self.pool.start(task)

    def drop_waiting(self, what: str | None = None) -> None:
        """Forget the tasks that no thread has started: all, or those with key[0] == what."""
        for key, (task, _) in list(self._running.items()):
            if what in (None, key[0]) and self.pool.tryTake(task):
                del self._running[key]

    def _finish(self, key, out, error) -> None:
        _, then = self._running.pop(key)
        then(out, error)
        if not self._running:
            self.idle.emit()


# ---------------------------------------------------------------- controls

# ---------------------------------------------------------------- text

class Text(QLabel):
    """A label of running text with the line height of the theme; text() is the plain text. A
    wide label keeps its lines at the measure of the theme and leaves the rest empty."""

    def __init__(self, text: str = ""):
        super().__init__()
        self._plain, self._lines, self._spare = "", (), 0
        self.setTextFormat(Qt.TextFormat.RichText)
        self.setText(text)

    def setText(self, text: str) -> None:
        self._plain, self._lines = text, ()
        self._show()

    def text(self) -> str:
        return self._plain

    def set_messages(self, lines: Sequence[str]) -> None:
        """One message as it is; several as a list with a hanging indent."""
        if len(lines) < 2:
            self.setText("".join(lines))
            return
        self._plain, self._lines = "\n".join(lines), tuple(lines)
        self._show()

    def _show(self) -> None:
        if not self._lines:
            QLabel.setText(self, style.paragraphs(self._plain, self._spare))
            return
        bullet = style.running("\u2022")           # a table keeps the bullets close to the icon
        rows = []
        for i, line in enumerate(self._lines):
            below = theme.XS * (i < len(self._lines) - 1)
            body = style.running(escape(line, quote=False), below, self._spare)
            rows.append(f'<tr><td style="padding-right:{theme.S}px">{bullet}</td>'
                        f"<td>{body}</td></tr>")
        QLabel.setText(self, f'<table cellspacing="0" cellpadding="0">{"".join(rows)}</table>')

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        padding = (theme.BANNER_INDENT + theme.M
                   if str(self.property("role")).startswith("banner") else 0)
        spare = max(self.width() - padding - style.measure(self.font()), 0) if self.wordWrap() else 0
        if spare != self._spare:
            self._spare = spare
            self._show()

    # the empty room is not wanted room: without this a label that was wide once stays wide
    def sizeHint(self) -> QSize:
        hint = super().sizeHint()
        return QSize(max(hint.width() - self._spare, 0), hint.height())

    def minimumSizeHint(self) -> QSize:
        hint = super().minimumSizeHint()
        return QSize(max(hint.width() - self._spare, 0), hint.height())


class Banner(Text):
    """A message on its tint, with the icon of its kind (the role "banner-<kind>"), or the one
    named by the property "icon" ("": none)."""

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        kind = self.property("icon")
        if kind is None:
            kind = str(self.property("role")).partition("-")[2]
        if not kind:                                   # a state that has no icon
            return
        colour = self.palette().color(QPalette.ColorRole.WindowText).name()    # of the role
        line = theme.LINE_HEIGHT * QFontMetricsF(self.font()).height() / 1.33
        painter = QPainter(self)
        painter.drawPixmap(theme.M, round(theme.S + max(line - theme.ICON, 0) / 2),
                           icons.pixmap(kind, colour))


def label(text: str = "", role: str = "", wrap: bool = True, selectable: bool = False,
          bold: bool = False) -> Text:
    """role: "", "muted", "title", "section", "banner-error", "banner-warn", "banner-info"."""
    out = (Banner if role.startswith("banner") else Text)()
    out.setWordWrap(wrap)
    out.setIndent(0)                                # headings and text share one left edge
    if role:
        out.setProperty("role", role)
    if role in ("title", "section"):
        out.setFont(style.font(role, True))
    elif role == "muted":
        out.setFont(style.font("caption", bold))
    elif bold:
        out.setFont(style.font("body", True))
    out.setText(text)
    if selectable:
        out.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse
                                    | Qt.TextInteractionFlag.TextSelectableByKeyboard)
    return out


def path(text: str, name: str) -> QLineEdit:
    """A path or file name to read and copy: it scrolls, where a label cannot break it and would
    make its panel wider. ``name``: what it is, for a screen reader."""
    out = QLineEdit(text)
    out.setReadOnly(True)
    out.setCursorPosition(0)
    out.setToolTip(text)
    out.setAccessibleName(name)
    return out


def title(text: str) -> Text:
    return label(text, "title")


def section(text: str, first: bool = False) -> Text:
    """A heading of a part; it has more room above than below, unless it is the first."""
    out = label(text, "section")
    out.setProperty("gap", "false" if first else "true")
    return out


def muted(text: str) -> Text:
    return label(text, "muted")


def banner(text: str, kind: str = "warn") -> Text:
    """An inline message; kind "error", "warn" or "info"."""
    prefix = {"error": "Error: ", "warn": "", "info": ""}[kind]
    out = label(prefix + text, f"banner-{kind}", selectable=True)
    out.setAccessibleName(f"{kind} message")
    return out


# ---------------------------------------------------------------- controls

class Button(QPushButton):
    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        style.ring(self)


def set_primary(widget: QWidget, on: bool) -> None:
    """Make a button the filled one, or not."""
    wanted = "true" if on else "false"
    if widget.property("primary") != wanted:
        widget.setProperty("primary", wanted)
        widget.style().unpolish(widget)
        widget.style().polish(widget)
        widget.update()


def button(text: str, slot: Callable | None = None, tip: str = "", primary: bool = False,
           name: str = "") -> QPushButton:
    out = Button(text)
    out.setAccessibleName(name or text)
    out.setToolTip(tip)
    out.setAutoDefault(False)
    out.setProperty("primary", "true" if primary else "false")
    if slot is not None:
        out.clicked.connect(lambda *_: slot())
    return out


def line(name: str, text: str = "", on_change: Callable[[str], None] | None = None,
         tip: str = "", placeholder: str = "", read_only: bool = False) -> QLineEdit:
    """``on_change(text)`` when editing ends and the text has changed."""
    out = QLineEdit(text)
    out.setAccessibleName(name)
    out.setToolTip(tip)
    out.setPlaceholderText(placeholder)
    out.setReadOnly(read_only)
    out.setCursorPosition(0)
    if on_change is not None:
        last = [text]

        def finished():
            if out.text() != last[0]:
                last[0] = out.text()
                on_change(out.text())
        out.editingFinished.connect(finished)
    return out


def _arrow(widget: QWidget, name: str, area: QRect) -> None:
    """The arrow of a choice, in the colour of its text. A style sheet that shapes the button
    part of a combo or spin box draws no arrow of its own."""
    role = QPalette.ColorRole.Text
    group = QPalette.ColorGroup.Normal if widget.isEnabled() else QPalette.ColorGroup.Disabled
    image = icons.pixmap(name, widget.palette().color(group, role).name())
    painter = QPainter(widget)
    painter.drawPixmap(area.center().x() - theme.ICON // 2 + 1,
                       area.center().y() - theme.ICON // 2 + 1, image)
    painter.end()


class Combo(QComboBox):
    """A choice with its arrow. The tool tip starts with the chosen text, which a narrow window
    may cut."""

    def __init__(self, tip: str = ""):
        super().__init__()
        self._tip = tip
        self.currentTextChanged.connect(self._name_choice)
        self._name_choice("")

    def _name_choice(self, text: str) -> None:
        self.setToolTip("\n".join(filter(None, (text, self._tip))))

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        _arrow(self, "down", QRect(self.width() - theme.XL, 0, theme.XL, self.height()))


class Spin(QSpinBox):
    """A number with its two arrows."""

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        option = QStyleOptionSpinBox()
        self.initStyleOption(option)
        for part, name in ((QStyle.SubControl.SC_SpinBoxUp, "up"),
                           (QStyle.SubControl.SC_SpinBoxDown, "down")):
            _arrow(self, name, self.style().subControlRect(
                QStyle.ComplexControl.CC_SpinBox, option, part, self))


def combo(name: str, items: Sequence, current=None, on_change: Callable | None = None,
          tip: str = "", editable: bool = False) -> QComboBox:
    """items: texts, or (text, value) pairs; ``on_change(value)``."""
    out = Combo(tip)
    out.setAccessibleName(name)
    out.setEditable(editable)
    if editable:
        out.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)      # typing adds no entry
    out.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    out.setMinimumContentsLength(6)
    for item in items:
        text, value = item if isinstance(item, tuple) else (item, item)
        out.addItem(str(text), value)
    index = out.findData(current)
    if index >= 0:
        out.setCurrentIndex(index)
    elif editable and current is not None:
        out.setEditText(str(current))
    if on_change is not None:
        out.activated.connect(lambda i: on_change(out.itemData(i)))
        if editable:
            out.lineEdit().editingFinished.connect(
                lambda: on_change(out.currentText()) if out.currentText() != str(current) else None)
    return out


def check(text: str, checked: bool = False, on_change: Callable[[bool], None] | None = None,
          tip: str = "", name: str = "") -> QCheckBox:
    out = QCheckBox(text)
    out.setAccessibleName(name or text)
    out.setToolTip(tip)
    out.setChecked(checked)
    if on_change is not None:
        out.toggled.connect(on_change)
    return out


def form() -> QFormLayout:
    out = QFormLayout()
    out.setContentsMargins(0, 0, 0, 0)
    out.setHorizontalSpacing(theme.S)
    out.setVerticalSpacing(theme.S)
    out.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    out.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
    return out


def row(*widgets, stretch: bool = True, spacing: int = theme.S) -> QHBoxLayout:
    out = QHBoxLayout()
    out.setContentsMargins(0, 0, 0, 0)
    out.setSpacing(spacing)
    for w in widgets:
        if w is None:
            out.addStretch(1)
        else:
            out.addWidget(w)
    if stretch and None not in widgets:
        out.addStretch(1)
    return out


def column(parent: QWidget | None = None, margin: int = theme.M,
           spacing: int = theme.S) -> QVBoxLayout:
    out = QVBoxLayout(parent) if parent is not None else QVBoxLayout()
    out.setContentsMargins(margin, margin, margin, margin)
    out.setSpacing(spacing)
    return out


# ---------------------------------------------------------------- tables

_PLUS_MINUS = " \u00b1 "
#: a number at the start of a cell: (whole, the rest of the cell)
_NUMBER = re.compile(r"([\u2212+-]?\d+)(.*)", re.S)


class Numbers(QStyledItemDelegate):
    """Shows a minus sign; the text of the item stays as it is."""

    def displayText(self, value, locale) -> str:
        return minus(value) if isinstance(value, str) else super().displayText(value, locale)


def _pieces(text: str) -> list[str] | None:
    """A cell "12.3 ± 0.4" as [whole, rest, whole of the error, rest]; None if it is no number."""
    value, _, error = minus(text).partition(_PLUS_MINUS)
    out = []
    for part in (value, error):
        found = _NUMBER.fullmatch(part)
        out += list(found.groups()) if found else [part, ""]
    return out if _NUMBER.fullmatch(value) else None


class Aligned(Numbers):
    """A column of "value ± error": the values stand with their decimal signs under each other,
    then the sign, and the error directly behind it."""

    def _widths(self, index, metrics) -> list[float]:
        model, out = index.model(), [0.0] * 3
        for i in range(model.rowCount()):
            pieces = _pieces(str(model.index(i, index.column()).data() or ""))
            if pieces:
                found = (pieces[0], pieces[1], pieces[2] + pieces[3])
                out = [max(a, metrics.horizontalAdvance(b)) for a, b in zip(out, found)]
        return out

    def places(self, pieces, widths, metrics) -> list[tuple[str, float]]:
        """(text, where it starts) of the parts of one cell, from its left edge."""
        whole, rest, error, unit = pieces
        out = [(whole, widths[0] - metrics.horizontalAdvance(whole)), (rest, widths[0])]
        if error:
            sign = widths[0] + widths[1]
            out += [(_PLUS_MINUS, sign),
                    (error + unit, sign + metrics.horizontalAdvance(_PLUS_MINUS))]
        return out

    def sizeHint(self, option, index) -> QSize:
        hint = super().sizeHint(option, index)
        if _pieces(str(index.data() or "")) is None:
            return hint
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        metrics = QFontMetricsF(opt.font)
        width = sum(self._widths(index, metrics)) + metrics.horizontalAdvance(_PLUS_MINUS)
        return QSize(round(width) + 3 * theme.S, hint.height())

    def paint(self, painter, option, index) -> None:
        pieces = _pieces(str(index.data() or ""))
        if pieces is None:
            super().paint(painter, option, index)
            return
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        opt.text = ""
        owner = opt.widget
        (owner.style() if owner else QApplication.style()).drawControl(
            QStyle.ControlElement.CE_ItemViewItem, opt, painter, owner)
        metrics = QFontMetricsF(opt.font)
        widths = self._widths(index, metrics)
        painter.save()
        painter.setFont(opt.font)
        painter.setPen(opt.palette.color(QPalette.ColorRole.Text))
        area = option.rect
        y = round(area.center().y() + (metrics.ascent() - metrics.descent()) / 2) + 1
        for text, start in self.places(pieces, widths, metrics):
            painter.drawText(round(area.left() + theme.S + start), y, text)
        painter.restore()


class Table(QTableWidget):
    """A table that ends where its rows end; a longer one scrolls."""

    def __init__(self, rows: int, columns: int):
        super().__init__(rows, columns)
        model = self.model()
        for signal in (model.rowsInserted, model.rowsRemoved, model.modelReset):
            signal.connect(self.updateGeometry)     # a slot: it goes with the table

    def sizeHint(self) -> QSize:
        header, bar = self.horizontalHeader(), self.horizontalScrollBar()
        height = header.sizeHint().height() + self.verticalHeader().length() + 2 * theme.RING
        if header.length() > self.width() - 2 * theme.RING:
            height += bar.sizeHint().height()
        return QSize(super().sizeHint().width(), height)

    def minimumSizeHint(self) -> QSize:
        return QSize(super().minimumSizeHint().width(),
                     min(self.sizeHint().height(), 4 * theme.ROW))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.updateGeometry()


def table(name: str, headers: Sequence[str], rows: int = 0, editable: bool = False,
          kind: type = Table) -> QTableWidget:
    out = kind(rows, len(headers))
    out.setAccessibleName(name)
    out.setHorizontalHeaderLabels(list(headers))
    out.setProperty("editable", "true" if editable else "false")
    out.setItemDelegate(Numbers(out))
    out.setShowGrid(False)
    out.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
    out.verticalHeader().setVisible(False)
    out.verticalHeader().setMinimumSectionSize(theme.ROW)
    out.verticalHeader().setDefaultSectionSize(theme.ROW)
    out.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    out.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    if not editable:
        out.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    out.setTabKeyNavigation(False)
    out.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    out.horizontalHeader().setMinimumSectionSize(theme.COLUMN_MIN)
    out.horizontalHeader().setHighlightSections(False)
    out.horizontalHeader().setDefaultAlignment(Qt.AlignmentFlag.AlignLeft
                                               | Qt.AlignmentFlag.AlignVCenter)
    return out


def align_right(out: QTableWidget, columns) -> None:
    """The names of columns of numbers stand over the numbers."""
    for column_ in columns:
        out.horizontalHeaderItem(column_).setTextAlignment(Qt.AlignmentFlag.AlignRight
                                                           | Qt.AlignmentFlag.AlignVCenter)


def cell(text: str, editable: bool = False, number: bool = False, tip: str = "",
         bold: bool = False) -> QTableWidgetItem:
    out = QTableWidgetItem(str(text))
    flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
    if editable:
        flags |= Qt.ItemFlag.ItemIsEditable
    out.setFlags(flags)
    if number:
        out.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    if tip:
        out.setToolTip(tip)
    out.setFont(style.font("body", bold))
    return out


def number(value, digits: int = 6) -> str:
    """A number for a table; "-" if there is none."""
    if value is None or value != value or value in (float("inf"), float("-inf")):
        return "-"
    return f"{value:.{digits}g}"


def with_error(value: float, error: float | None) -> tuple[str, str]:
    """(value, error) rounded to two significant digits of the error."""
    if error is None or not 0 < error < float("inf"):
        return number(value, 6), ""
    decimals = max(1 - int(f"{error:.1e}".split("e")[1]), 0)
    return f"{value:.{decimals}f}", f"{error:.{decimals}f}"


def plus_minus(value: str, error: str) -> str:
    """"value ± error", or the value alone."""
    return f"{value}{_PLUS_MINUS}{error}" if error else value


def align_forms(holder: QWidget) -> None:
    """One column of labels for all forms inside ``holder``, so that all fields have one edge."""
    for layout in holder.findChildren(QFormLayout):
        layout.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        for i in range(layout.rowCount()):
            item = layout.itemAt(i, QFormLayout.ItemRole.LabelRole)
            if item is not None and isinstance(item.widget(), QLabel):
                item.widget().setWordWrap(True)
                text = item.widget().text().replace("/", "/\u2060")    # no break inside g/mol
                item.widget().setText(text)
                item.widget().setFixedWidth(theme.LABEL)
