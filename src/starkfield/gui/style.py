# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""The look of :mod:`.theme` applied to the program: the font, the palette, the style sheet, and a
few things that a style sheet cannot draw (arrows, check boxes, the focus ring of a filled
button)."""
from __future__ import annotations

import logging
import sys
from html import escape

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (QColor, QFont, QFontDatabase, QFontMetricsF, QGuiApplication,
                           QPainter, QPalette, QPen, QPolygonF)
from PySide6.QtWidgets import QApplication, QProxyStyle, QStyle, QToolButton, QWidget

from . import icons, theme

log = logging.getLogger(__name__)
_family: str | None = None


def load_fonts() -> str:
    """The family of the program's font: Source Sans 3 from the package, or, if it cannot be
    loaded, the system's."""
    global _family
    if _family is None:
        found = []
        for file, _ in theme.FACES.values():
            number = QFontDatabase.addApplicationFont(str(theme.FONTS / file))
            families = QFontDatabase.applicationFontFamilies(number) if number >= 0 else []
            if not families:
                log.warning("the font %s cannot be loaded; the system font is used", file)
            found += families
        _family = theme.FAMILY if theme.FAMILY in found else QApplication.font().family()
    return _family


def _points(role: str) -> float:
    size = theme.BODY_PT_MAC if sys.platform == "darwin" else theme.BODY_PT
    screen = QGuiApplication.primaryScreen()
    dots = screen.logicalDotsPerInchY() if screen is not None else 96
    return max(size * theme.SCALE[role], theme.MIN_PX * 72 / dots)


def font(role: str = "body", bold: bool = False) -> QFont:
    """A step of the type scale: "title", "section", "body" or "caption"; bold is Semibold."""
    out = QFont(load_fonts())
    out.setPointSizeF(_points(role))
    out.setWeight(QFont.Weight.DemiBold if bold else QFont.Weight.Normal)
    if hasattr(out, "setFeature"):          # figures of one width, as Source Sans has them anyway
        out.setFeature(QFont.Tag("tnum"), 1)
    return out


def mono() -> QFont:
    """The system's monospaced font, for code and the contents of files only."""
    out = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
    out.setPointSizeF(_points("body"))
    return out


def measure(face: QFont) -> int:
    """The width in pixels of the longest line of running text, from a sentence: what Qt calls the
    average width of a character differs between Windows and Linux."""
    text = "the data do not choose between the two solutions, and others may fit as well "
    return round(theme.MEASURE * QFontMetricsF(face).horizontalAdvance(text) / len(text))


def running(body: str, below: int = 0, right: int = 0) -> str:
    """Rich text of running lines with the line height of the theme. ``body`` is HTML; ``below``
    is the room after this block and ``right`` the room left empty beside it, in pixels."""
    face = font()
    screen = QGuiApplication.primaryScreen()
    pixels = face.pointSizeF() * (screen.logicalDotsPerInchY() if screen else 96) / 72
    percent = round(100 * theme.LINE_HEIGHT * pixels / QFontMetricsF(face).lineSpacing())
    return (f'<div style="line-height:{percent}%; white-space:pre-wrap; margin-bottom:{below}px; '
            f'margin-right:{right}px">'
            f"{body}</div>")


def paragraphs(text: str, right: int = 0) -> str:
    """Plain text as running rich text."""
    return running(escape(text, quote=False), right=right) if text else ""


def ring(widget: QWidget) -> None:
    """The focus ring of a filled button: inside the edge, so that it stands out on the fill."""
    if not (widget.hasFocus() and widget.property("primary") == "true"):
        return
    painter = QPainter(widget)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QPen(widget.palette().color(QPalette.ColorRole.BrightText), theme.RING))
    inset = 1.5 * theme.RING
    painter.drawRoundedRect(QRectF(widget.rect()).adjusted(inset, inset, -inset, -inset),
                            theme.RADIUS / 2, theme.RADIUS / 2)
    painter.end()


class ToolButton(QToolButton):
    """A button of the tool bar that can be the filled one of the window."""

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        ring(self)


class _Look(QProxyStyle):
    """Fusion with the arrows and check boxes of this program."""

    _ARROWS = {QStyle.PrimitiveElement.PE_IndicatorArrowDown: "down",
               QStyle.PrimitiveElement.PE_IndicatorArrowUp: "up"}
    _BOXES = (QStyle.PrimitiveElement.PE_IndicatorCheckBox,
              QStyle.PrimitiveElement.PE_IndicatorItemViewItemCheck)

    def __init__(self, colours: dict):
        super().__init__("Fusion")
        self.colours = colours

    def drawPrimitive(self, element, option, painter, widget=None) -> None:
        if element in self._ARROWS:
            enabled = bool(option.state & QStyle.StateFlag.State_Enabled)
            name = "text" if enabled else "muted"
            side = min(theme.ICON, max(option.rect.width(), option.rect.height()))
            image = icons.pixmap(self._ARROWS[element], self.colours[name], side)
            painter.drawPixmap(option.rect.center().x() - side // 2,
                               option.rect.center().y() - side // 2, image)
        elif element in self._BOXES:
            self._box(option, painter)
        else:
            super().drawPrimitive(element, option, painter, widget)

    def pixelMetric(self, metric, option=None, widget=None) -> int:
        if metric in (QStyle.PixelMetric.PM_IndicatorWidth,
                      QStyle.PixelMetric.PM_IndicatorHeight):
            return theme.CHECK
        return super().pixelMetric(metric, option, widget)

    def _box(self, option, painter) -> None:
        c, state = self.colours, option.state
        enabled = bool(state & QStyle.StateFlag.State_Enabled)
        on = bool(state & QStyle.StateFlag.State_On)
        inset = 1.5 * theme.EDGE
        area = QRectF(option.rect).adjusted(inset, inset, -inset, -inset)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if on:
            fill = edge = c["text" if enabled else "muted"]
        else:
            hover = bool(state & QStyle.StateFlag.State_MouseOver)
            beside = hover or bool(state & QStyle.StateFlag.State_Selected)
            fill = c["raised" if hover else "surface" if enabled else "window"]
            edge = c["border" if not enabled else "muted" if beside else "control"]
        painter.setPen(QPen(QColor(edge), theme.EDGE))
        painter.setBrush(QColor(fill))
        painter.drawRoundedRect(area, theme.RADIUS / 2, theme.RADIUS / 2)
        if on:
            painter.setPen(QPen(QColor(c["surface"]), theme.RING, Qt.PenStyle.SolidLine,
                                Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            x, y, side = area.x(), area.y(), area.width()
            painter.drawPolyline(QPolygonF([QPointF(x + side * a, y + side * b) for a, b in
                                            ((0.2, 0.52), (0.42, 0.72), (0.8, 0.3))]))
        if state & QStyle.StateFlag.State_HasFocus:
            painter.setPen(QPen(QColor(c["accent"]), theme.RING))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(QRectF(option.rect).adjusted(1, 1, -1, -1), theme.RADIUS,
                                    theme.RADIUS)
        painter.restore()


def palette(c: dict) -> QPalette:
    p = QPalette()
    roles = {"Window": "window", "Base": "surface", "AlternateBase": "window",
             "Button": "surface", "Text": "text", "WindowText": "text", "ButtonText": "text",
             "Highlight": "select", "HighlightedText": "text", "ToolTipBase": "raised",
             "ToolTipText": "text", "PlaceholderText": "muted", "Link": "accent",
             "BrightText": "on_accent", "Mid": "border", "Dark": "control", "Light": "surface",
             "Shadow": "border"}
    for role, key in roles.items():
        p.setColor(getattr(QPalette.ColorRole, role), QColor(c[key]))
    for role in ("Text", "WindowText", "ButtonText"):
        p.setColor(QPalette.ColorGroup.Disabled, getattr(QPalette.ColorRole, role),
                   QColor(c["muted"]))
    return p


#: names in braces are colours of the theme or the sizes below
_SHEET = """
QMainWindow, QDialog {{ background: {window}; }}
QWidget#side, QScrollArea#side {{ background: {surface}; }}
QSplitter::handle {{ background: {border}; }}
QToolTip {{ background: {raised}; color: {text}; border: {edge}px solid {control};
    padding: {xs}px {s}px; }}
QMenuBar {{ background: {window}; }}
QMenuBar::item {{ padding: {xs}px {s}px; border-radius: {radius}px; }}
QMenuBar::item:selected, QMenu::item:selected {{ background: {select}; color: {text}; }}
QMenu {{ background: {surface}; border: {edge}px solid {control}; padding: {xs}px; }}
QMenu::item {{ padding: {xs}px {xl}px {xs}px {m}px; }}
QMenu::item:disabled {{ color: {muted}; }}
QMenu::indicator {{ width: {check}px; height: {check}px; margin-left: {xs}px; }}
QMenu::separator {{ height: {edge}px; background: {border}; margin: {xs}px {s}px; }}
QStatusBar {{ background: {window}; border-top: {edge}px solid {border}; color: {muted}; }}

QToolBar {{ background: {window}; border: 0; border-bottom: {edge}px solid {border};
    spacing: {xs}px; padding: {xs}px {s}px; }}
QToolBar::separator {{ background: {border}; width: {edge}px; margin: {xs}px {s}px; }}
QToolButton {{ border: {ring}px solid transparent; border-radius: {radius}px;
    padding: 0 {s}px; min-height: {inner}px; }}
QToolButton:hover {{ background: {raised}; }}
QToolButton:pressed, QToolButton:checked {{ background: {select}; }}
QToolButton:focus {{ border-color: {accent}; }}
QToolButton:disabled {{ color: {muted}; }}
QToolButton[primary="true"] {{ background: {accent}; color: {on_accent}; font-weight: 600;
    border-color: {accent}; padding: 0 {m}px; }}
QToolButton[primary="true"]:hover {{ background: {accent_hover}; border-color: {accent_hover}; }}
QToolButton[primary="true"]:pressed {{ background: {accent_pressed};
    border-color: {accent_pressed}; }}
QToolButton[primary="true"]:focus {{ border-color: {text}; }}
QToolButton[primary="true"]:disabled {{ background: {raised}; color: {muted};
    border-color: {border}; }}

QPushButton {{ background: {surface}; color: {text}; border: {edge}px solid {control};
    border-radius: {radius}px; padding: 0 {m}px; min-height: {field}px; }}
QPushButton:hover {{ background: {raised}; border-color: {muted}; }}
QPushButton:pressed, QPushButton:checked {{ background: {select}; border-color: {muted}; }}
QPushButton:checked {{ border-color: {text}; }}
QPushButton:focus {{ border: {ring}px solid {accent}; padding: 0 {m_ring}px;
    min-height: {inner}px; }}
QPushButton:disabled {{ color: {muted}; background: {window}; border-color: {border}; }}
QPushButton[menu="true"] {{ padding-right: {xl}px; }}
QPushButton::menu-indicator {{ subcontrol-origin: padding; subcontrol-position: center right;
    right: {xs}px; width: {icon}px; }}
QPushButton[primary="true"] {{ background: {accent}; color: {on_accent}; font-weight: 600;
    border-color: {accent}; }}
QPushButton[primary="true"]:hover {{ background: {accent_hover}; border-color: {accent_hover}; }}
QPushButton[primary="true"]:pressed {{ background: {accent_pressed};
    border-color: {accent_pressed}; }}
QPushButton[primary="true"]:focus {{ border-color: {text}; }}
QPushButton[primary="true"]:disabled {{ background: {raised}; color: {muted};
    border-color: {border}; }}

QLineEdit, QComboBox, QSpinBox {{ background: {surface}; color: {text};
    border: {edge}px solid {control}; border-radius: {radius}px; padding: 0 {s}px;
    min-height: {field}px; selection-background-color: {select}; selection-color: {text};
    placeholder-text-color: {muted}; }}
QLineEdit:hover, QComboBox:hover, QSpinBox:hover {{ border-color: {muted}; }}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus {{ border: {ring}px solid {accent};
    padding: 0 {s_ring}px; min-height: {inner}px; }}
QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled, QLineEdit:read-only {{
    background: {window}; border-color: {border}; }}
QLineEdit:read-only:focus {{ border-color: {accent}; }}
QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled {{ color: {muted}; }}
QComboBox {{ padding-right: {xl}px; }}
QComboBox:focus {{ padding-right: {xl_ring}px; }}
QComboBox::drop-down {{ subcontrol-origin: padding; subcontrol-position: center right;
    width: {xl}px; border: 0; }}
QComboBox QLineEdit, QSpinBox QLineEdit {{ background: transparent; border: 0; padding: 0;
    placeholder-text-color: {muted};
    min-height: 0; }}
QComboBox QAbstractItemView {{ background: {surface}; border: {edge}px solid {control};
    selection-background-color: {select}; selection-color: {text}; outline: 0; }}
QComboBox QAbstractItemView::item {{ min-height: {height}px; padding: 0 {s}px; }}
QSpinBox::up-button, QSpinBox::down-button {{ subcontrol-origin: border; width: {xl}px;
    border: 0; background: transparent; }}
QSpinBox::up-button {{ subcontrol-position: top right; }}
QSpinBox::down-button {{ subcontrol-position: bottom right; }}
QSpinBox::up-button:hover, QSpinBox::down-button:hover {{ background: {raised}; }}
QPlainTextEdit {{ background: {surface}; color: {text}; border: {ring}px solid {border};
    border-radius: {radius}px; padding: {xs}px; selection-background-color: {select};
    selection-color: {text}; placeholder-text-color: {muted}; }}
QPlainTextEdit:read-only {{ background: {window}; }}
QPlainTextEdit:focus {{ border-color: {accent}; }}

QTreeWidget, QListWidget, QTableWidget {{ border: {ring}px solid transparent; outline: 0;
    border-radius: {radius}px; }}
QTreeWidget, QListWidget {{ background: {surface}; }}
QTreeWidget#side {{ border: 0; }}
QTreeView::branch {{ background: {surface}; }}
QListWidget:focus {{ border-color: {accent}; }}
QListWidget::item {{ min-height: {field}px; padding: 0 {xs}px; }}
QListWidget::item:hover {{ background: {raised}; }}
QListWidget::item:selected {{ background: {select}; color: {text}; }}
QListWidget#files {{ background: transparent; border: 0; }}
QListWidget#files::item {{ border: {ring}px solid transparent; border-radius: {radius}px; }}
QListWidget#files::item:focus {{ border-color: {accent}; }}
QTableWidget {{ background: {window}; }}
QTableWidget[editable="false"]:focus {{ border-color: {accent}; }}
QTableWidget::item {{ padding: 0 {s}px; border-bottom: {edge}px solid {grid}; }}
QTableWidget::item:selected {{ background: {select}; color: {text}; }}
QTableWidget QComboBox {{ min-height: {cell}px; border-color: {muted}; }}
QTableWidget QComboBox:focus {{ min-height: {cell_ring}px; }}
QTableWidget QLineEdit {{ min-height: 0; border-radius: 0; padding: 0 {s_ring}px;
    border: {ring}px solid {accent}; }}
QHeaderView {{ background: {window}; border: 0; }}
QHeaderView::section {{ background: {window}; color: {muted}; border: 0; font-weight: 600;
    border-bottom: {edge}px solid {control}; padding: {xs}px {s}px; }}
QTableCornerButton::section {{ background: {window}; border: 0; }}
QAbstractScrollArea::corner {{ background: transparent; border: 0; }}

QTabWidget::pane {{ border: 0; border-top: {edge}px solid {border}; }}
QTabBar::tear {{ width: 0; border: 0; }}
QTabBar::tab {{ background: transparent; color: {muted}; padding: {xs}px {xs}px;
    min-height: {inner}px; border: {ring}px solid transparent;
    border-bottom: {ring}px solid transparent; }}
QTabBar::tab:hover {{ color: {text}; background: {raised}; }}
QTabBar::tab:selected {{ color: {text}; border-bottom-color: {accent}; }}
QTabBar::tab:selected:focus {{ border-color: {accent}; border-radius: {radius}px; }}
QTabBar::scroller {{ width: {xl}px; }}
QTabBar QToolButton {{ background: {window}; border: {edge}px solid {border}; padding: 0;
    min-height: 0; border-radius: 0; }}

QScrollArea {{ border: 0; background: transparent; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QProgressBar {{ background: {raised}; border: 0; border-radius: {radius}px;
    max-height: {bar}px; }}
QProgressBar::chunk {{ background: {muted}; border-radius: {radius}px; }}
QScrollBar {{ background: transparent; border: 0; margin: 0; }}
QScrollBar:vertical {{ width: {scroll}px; }}
QScrollBar:horizontal {{ height: {scroll}px; }}
QScrollBar::handle {{ background: {control}; border: 0; border-radius: {radius}px; margin: {edge}px; }}
QScrollBar::handle:vertical {{ min-height: {xl}px; }}
QScrollBar::handle:horizontal {{ min-width: {xl}px; }}
QScrollBar::handle:hover, QScrollBar::handle:pressed {{ background: {muted}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; border: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QCheckBox {{ spacing: {s}px; min-height: {field}px; }}

QLabel[role="muted"] {{ color: {muted}; }}
QLabel[role="title"], QLabel[role="section"] {{ color: {text}; }}
QLabel[role="section"][gap="true"] {{ padding-top: {l}px; }}
QLabel[role="banner-error"] {{ background: {error_bg}; color: {error}; }}
QLabel[role="banner-warn"] {{ background: {warn_bg}; color: {warn}; }}
QLabel[role="banner-info"] {{ background: {raised}; color: {text}; }}
QLabel[role^="banner"] {{ border-radius: {radius}px;
    padding: {s}px {m}px {s}px {indent}px; }}
"""


def style_sheet(c: dict) -> str:
    sizes = {name.lower(): getattr(theme, name) for name in
             ("XS", "S", "M", "L", "XL", "RADIUS", "EDGE", "RING", "HEIGHT", "CHECK", "ICON",
              "BAR", "SCROLL")}
    sizes |= {"field": theme.HEIGHT - 2 * theme.EDGE, "inner": theme.HEIGHT - 2 * theme.RING,
              "cell": theme.HEIGHT - 2 * theme.RING, "cell_ring": theme.HEIGHT - 3 * theme.RING,
              "indent": theme.BANNER_INDENT, "s_ring": theme.S - theme.EDGE,
              "m_ring": theme.M - theme.EDGE, "xl_ring": theme.XL - theme.EDGE}
    return _SHEET.format(**sizes, **{k: v for k, v in c.items() if isinstance(v, str)})


def apply(app: QApplication, name: str) -> dict:
    """Set the style of the application; returns the colours."""
    hints = app.styleHints()
    if hasattr(hints, "setColorScheme"):    # the title bar follows it, not the palette
        hints.setColorScheme({"light": Qt.ColorScheme.Light, "dark": Qt.ColorScheme.Dark}.get(
            name, Qt.ColorScheme.Unknown))
    c = theme.colours(name)
    app.setStyle(_Look(c))
    app.setPalette(palette(c))
    app.setStyleSheet(style_sheet(c))
    # last: a new style brings back the system's own fonts for menus, tables and lists (Windows)
    app.setFont(font())
    return c
