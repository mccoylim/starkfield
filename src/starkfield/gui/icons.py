# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""The icons of the desktop program: simple drawings on a 24 x 24 grid, made for this package, in
the colour that is asked for."""
from __future__ import annotations

from PySide6.QtCore import QByteArray, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

from . import theme



def pixmap(name: str, colour: str, size: int = theme.ICON, ratio: float = 2.0) -> QPixmap:
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
           f'stroke="{colour}" stroke-width="{theme.STROKE}" stroke-linecap="round" '
           f'stroke-linejoin="round">{theme.SHAPES[name]}</svg>')
    out = QPixmap(round(size * ratio), round(size * ratio))
    out.fill(Qt.GlobalColor.transparent)
    painter = QPainter(out)
    QSvgRenderer(QByteArray(svg.encode())).render(painter)
    painter.end()
    out.setDevicePixelRatio(ratio)
    return out


def icon(name: str, colour: str, disabled: str = "") -> QIcon:
    out = QIcon(pixmap(name, colour))
    if disabled:
        out.addPixmap(pixmap(name, disabled), QIcon.Mode.Disabled)
    return out
