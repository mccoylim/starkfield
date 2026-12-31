# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""The plots: data against fit with residuals below, and the level diagram. pyqtgraph."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from pyqtgraph.exporters import ImageExporter
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QAction, QColor, QPainter
from PySide6.QtSvg import QSvgGenerator
from PySide6.QtWidgets import QFileDialog, QGraphicsItem, QMenu, QWidget

from .. import __version__
from .._citation import MARK
from ..field import unit_factor
from . import names, style, theme
from . import widgets as w

pg.setConfigOptions(antialias=True)
QWIDGETSIZE_MAX = 2**24 - 1                             # Qt's "no limit"

_SYMBOLS = ("o", "s", "t", "d", "+", "x")
_DASHES = (Qt.PenStyle.SolidLine, Qt.PenStyle.DashLine, Qt.PenStyle.DashDotLine,
           Qt.PenStyle.DotLine)


def _rings(plot, x, y, c: dict, name: str | None) -> None:
    """Calculated values that no line joins: rings, so that the data stay visible."""
    plot.plot(x, y, pen=None, symbol="o", symbolSize=theme.MARKER_RING, symbolBrush=None,
              symbolPen=pg.mkPen(c["text"], width=theme.LINE), name=name)


class _Axis(pg.AxisItem):
    """Negative numbers with a minus sign, not a hyphen; a label at the very end of an axis is
    drawn, not dropped."""

    def boundingRect(self):
        return super().boundingRect().adjusted(-theme.XL, -theme.S, theme.XL, theme.S)

    def updateAutoSIPrefix(self):
        """Never: the label names the unit of the numbers. (pyqtgraph 0.14 scales them by 1000
        again when the prefix is switched off a second time, as on a change of theme.)"""
        self.autoSIPrefixScale = 1.0
        self.labelUnitPrefix = ""
        self.picture = None

    def tickStrings(self, values, scale, spacing) -> list[str]:
        return [text.replace("-", w.MINUS) for text in super().tickStrings(values, scale, spacing)]


def _axes() -> dict:
    return {side: _Axis(side) for side in ("left", "bottom")}


def _style(plot, c: dict) -> None:
    for name in ("left", "bottom"):
        axis = plot.getAxis(name)
        axis.setPen(pg.mkPen(c["border"]))
        axis.setTextPen(pg.mkPen(c["muted"]))
        axis.enableAutoSIPrefix(False)
        axis.setStyle(tickFont=style.font("caption"))
        axis.label.setFont(style.font("caption"))
    plot.showGrid(x=True, y=True, alpha=0.18)


def _label(plot, side: str, text: str, c: dict) -> None:
    plot.setLabel(side, text, color=c["muted"])
    plot.getAxis(side).label.setFont(style.font("caption"))


class DataPlot(QWidget):
    """One data set: points (with error bars where sigma is given), the fit, and (data - fit)/sigma
    below. A range can be selected with the mouse or typed, to keep or to leave out."""

    range_chosen = Signal(float, float, bool)           # low, high, keep

    def __init__(self, colours: dict, selectable: bool = True, parent=None):
        super().__init__(parent)
        self.colours = colours
        self.series: dict | None = None
        self.fit: dict | None = None
        self.name = ""
        #: called before an export; False stops it (typed text that cannot be read)
        self.before_export = lambda: True
        #: where a refused export is explained; None: under the plot
        self.report_error = None
        self._key = None
        layout = w.column(self, 0, theme.XS)

        self.caption = w.section("", first=True)
        self.caption.setMinimumWidth(theme.COLUMN_MIN)    # wraps before the window must grow
        self.select = w.button("Select range", tip="Choose a part of the data to keep or to "
                               "leave out", name="select a range of the plot")
        self.select.setCheckable(True)
        self.select.toggled.connect(self._selecting)
        self.select.setVisible(selectable)
        reset = w.button("Reset view", self.reset_view, "Show all points (drag to pan, wheel to "
                         "zoom)", name="reset the view of the plot")
        export = w.button("Export", tip="Save the plot or its numbers", name="export the plot")
        menu = QMenu(export)
        for text, kind in (("Plot as SVG...", "svg"), ("Plot as PNG...", "png"),
                           ("Numbers as CSV...", "csv")):
            action = QAction(text, menu)
            action.triggered.connect(lambda *_, k=kind: self.export_dialog(k))
            menu.addAction(action)
        export.setMenu(menu)
        self.why = w.muted("")                  # why there is no calculated curve
        self.why.hide()
        top = w.row(stretch=False)
        top.addWidget(self.caption, 1)
        for widget in (self.select, reset, export):
            top.addWidget(widget)
        layout.addLayout(top)
        layout.addWidget(self.why)
        # lines of several multiplets on one axis: one of them, so that a splitting is seen
        self.part = w.combo("part of the axis shown", [], None, self._show_part,
                            "Zoom to the lines of one part of the axis")
        self.part.setMinimumContentsLength(20)
        self.parts = QWidget()
        self.parts.setLayout(w.row(w.muted("Lines shown"), self.part))
        self.parts.hide()
        layout.addWidget(self.parts)
        self.ranges: list = []

        self.low = w.line("range from", placeholder="from", tip="Lower end of the range")
        self.high = w.line("range to", placeholder="to", tip="Upper end of the range")
        for edit in (self.low, self.high):
            edit.setMaximumWidth(theme.FIELD_NARROW)
            edit.editingFinished.connect(self._typed)
        self.keep = w.button("Keep only this range", lambda: self._choose(True),
                             "Adds the recipe step 'crop'")
        self.drop = w.button("Leave this range out", lambda: self._choose(False),
                             "Adds the recipe step 'mask'")
        self.bar = QWidget()
        bar = w.row(w.muted("Range"), self.low, self.high, self.keep, self.drop, stretch=False)
        bar.addStretch(1)
        self.bar.setLayout(bar)
        self.bar.hide()
        layout.addWidget(self.bar)

        self.canvas = pg.GraphicsLayoutWidget()
        self.canvas.setAccessibleName("plot of data and fit")
        self.canvas.setMinimumHeight(theme.PLOT_MIN)
        self.top = self.canvas.addPlot(row=1, col=0, axisItems=_axes())
        self.bottom = self.canvas.addPlot(row=2, col=0, axisItems=_axes())
        self.bottom.setXLink(self.top)
        self.canvas.ci.layout.setRowStretchFactor(1, 3)
        self.canvas.ci.layout.setRowStretchFactor(2, 1)
        for plot in (self.top, self.bottom):
            plot.getAxis("left").setWidth(theme.AXIS_WIDTH)
            plot.setMenuEnabled(False)
        size = f"{style.font('caption').pointSizeF():.4g}pt"
        self.legend = pg.LegendItem(colCount=4, labelTextSize=size)      # never on the data
        self.canvas.addItem(self.legend, row=0, col=0)
        self.top.legend = self.legend                       # named curves are listed there
        self.legend.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, False)
        self.canvas.ci.layout.setRowStretchFactor(0, 0)
        self.canvas.ci.layout.setRowMaximumHeight(0, theme.LEGEND_ROW)
        self.canvas.ci.layout.setAlignment(self.legend, Qt.AlignmentFlag.AlignLeft)
        self.region = pg.LinearRegionItem()
        self.region.sigRegionChanged.connect(self._dragged)
        layout.addWidget(self.canvas, 1)
        self.readout = w.muted("")
        self.readout.setMinimumHeight(self.readout.fontMetrics().height())
        layout.addWidget(self.readout)
        self.canvas.scene().sigMouseMoved.connect(self._moved)
        self.restyle(colours)

    # ------------------------------------------------------------ contents
    def restyle(self, c: dict) -> None:
        self.colours = c
        self.canvas.setBackground(c["surface"])
        for plot in (self.top, self.bottom):
            _style(plot, c)
        self.legend.setLabelTextColor(c["text"])
        self.region.setBrush(pg.mkBrush(c["muted"] + "30"))
        for line in self.region.lines:
            line.setPen(pg.mkPen(c["text"], width=theme.LINE_STRONG))
        if self.series is not None:
            self._draw()

    def set_data(self, name: str, series: dict | None, fit: dict | None = None,
                 caption: str = "") -> None:
        """series: of :func:`~starkfield.gui.state.plot_series`; fit: calculated, sigma, residual
        and "lines", those of :func:`~starkfield.gui.state.model_lines` once they are there."""
        self.name, self.series, self.fit = name, series, fit
        self.caption.setText(caption or name)
        key = None if series is None else (name, len(series["x"]), series["xlabel"],
                                           float(np.min(series["x"])), float(np.max(series["x"])))
        new, self._key = key != self._key, key
        self._draw()
        if new:
            self.select.setChecked(False)
            self.reset_view()
        self._offer((fit or {}).get("ranges") or (series or {}).get("ranges") or [], new)

    def _offer(self, ranges: list, new: bool) -> None:
        """The choice of the part of the axis; "all" after other data are shown."""
        if ranges == self.ranges and not new:
            return
        place = 0 if new else max(self.part.currentIndex(), 0)
        self.ranges = ranges
        self.part.blockSignals(True)
        self.part.clear()
        for i, words in enumerate(["all", *(words for words, _, _ in ranges)]):
            self.part.addItem(w.symbols(words), i)
        self.part.setCurrentIndex(place if place <= len(ranges) else 0)
        self.part.blockSignals(False)
        self.parts.setVisible(bool(ranges))
        if self.part.currentIndex():
            self._show_part(self.part.currentIndex())

    def _show_part(self, index: int) -> None:
        if not index:
            self.reset_view()
            return
        _, low, high = self.ranges[index - 1]
        full = max(h for _, _, h in self.ranges) - min(a for _, a, _ in self.ranges)
        pad = max(0.15 * (high - low), 0.002 * full)
        self.top.setYRange(low - pad, high + pad, padding=0)

    def _draw(self) -> None:
        c, series, fit = self.colours, self.series, self.fit
        for plot in (self.top, self.bottom):
            plot.clear()
        self.legend.clear()
        if self.select.isChecked():
            self.top.addItem(self.region, ignoreBounds=True)
        self._residuals(fit is not None)
        why = (fit or {}).get("why", "")
        self.why.setText(w.minus(w.symbols(w.plain(why))))
        self.why.setVisible(bool(why))
        if series is None:
            return
        x, y, group = series["x"], series["y"], series["group"]
        _label(self.top, "left", w.symbols(series["ylabel"]), c)
        _label(self.top, "bottom", "" if fit is not None else w.symbols(series["xlabel"]), c)
        _label(self.bottom, "bottom", w.symbols(series["xlabel"]), c)
        _label(self.bottom, "left", "(data \u2212 fit) / \u03c3", c)
        sigma = fit["sigma"] if fit is not None and series["sigma"] is None else series["sigma"]
        values = np.unique(group)
        if len(values) > len(c["series"]):
            values = [None]
        named = len(values) > 1 or fit is not None         # no legend for one series
        self.legend.setVisible(named)
        self.canvas.ci.layout.setRowMaximumHeight(0, theme.LEGEND_ROW if named else 0)
        for i, value in enumerate(values):
            rows = np.arange(len(x)) if value is None else np.flatnonzero(group == value)
            rows = rows[np.argsort(x[rows], kind="stable")]
            colour = c["series"][i % len(c["series"])]
            label = (f"{series['group_name']} = {value:.4g} K"
                     if series["group_name"] and value is not None else "data")
            if value is not None and len(values) > 1 and "labels" in series:
                label = series["labels"][int(value)]
            if series["sigma"] is not None and len(rows) <= 500:
                s = np.broadcast_to(sigma, x.shape)[rows]
                self.top.addItem(pg.ErrorBarItem(x=x[rows], y=y[rows], top=s, bottom=s,
                                                 pen=pg.mkPen(colour, width=theme.LINE)))
            many = len(rows) > 3000
            self.top.plot(x[rows], y[rows], name=label, symbol=None if many else _SYMBOLS[i % 6],
                          pen=pg.mkPen(colour, width=theme.LINE) if many else None, symbolSize=theme.MARKER,
                          symbolBrush=colour, symbolPen=pg.mkPen(colour))
            if fit is None:
                continue
            lines = fit.get("lines")        # None while they are computed; [] without an abscissa
            marks = series.get("marks", False)      # a mark at each calculated position
            if lines is not None and (marks or not lines):
                _rings(self.top, x[rows], fit["calculated"][rows], c,
                       ("calculated" if marks else "fit") if i == len(values) - 1 else None)
            self.bottom.plot(x[rows], fit["residual"][rows], pen=None, symbol=_SYMBOLS[i % 6],
                             symbolSize=theme.MARKER_SMALL, symbolBrush=colour, symbolPen=None)
        if fit is not None:
            self.bottom.addItem(pg.InfiniteLine(0.0, angle=0, pen=pg.mkPen(c["muted"])))
            self._model(fit.get("lines") or [])
        self.legend.setColumnCount(min(4, max(1, len(self.legend.items))))
        self.legend.layout.invalidate()                     # as wide as its names, no more
        self.legend.setMaximumWidth(self.legend.layout.effectiveSizeHint(
            Qt.SizeHint.PreferredSize).width() + theme.S)
        for limit in (self.legend.setMinimumHeight, self.legend.setMaximumHeight):
            limit(-1 if named else 0)    # -1: its own; else a hidden legend keeps its band
        _legend_room(self.canvas, self.legend, named)

    def _model(self, lines: list) -> None:
        """The calculated curve on its fine grid, one item with breaks between curves and
        stretches; a stretch of one point is a ring. The curves of lines in a field are drawn
        for each direction in its colour and named in the legend."""
        c, series = self.colours, self.series
        long = [(x, y, g) for x, y, g in lines if len(x) > 1]
        alone = [(x[0], y[0]) for x, y, _ in lines if len(x) == 1]
        several = len(series.get("labels", ())) > 1
        told = several and len(np.unique(series["group"])) <= len(c["series"])     # colours
        for group in dict.fromkeys(g for _, _, g in long):
            own = [(x, y) for x, y, g in long if g == group]
            x = np.concatenate([np.append(part, np.nan) for part, _ in own])
            y = np.concatenate([np.append(part, np.nan) for _, part in own])
            colour, name = c["text"], "fit"
            if told and group is not None:     # the colour of the points: by their order
                place = list(np.unique(series["group"])).index(group)
                colour, name = c["series"][place], f"fit, {series['labels'][group]}"
            elif group is not None and group != long[0][2]:
                name = None                    # one entry for curves of one colour
            self.top.plot(x, y, pen=pg.mkPen(colour, width=theme.LINE_MODEL), name=name,
                          connect="finite")
        if alone:
            _rings(self.top, *np.array(alone).T, c, None if long else "fit")

    def _residuals(self, shown: bool) -> None:
        """Show the residuals, or give their height to the data."""
        layout = self.canvas.ci.layout
        self.bottom.setVisible(shown)
        layout.setRowStretchFactor(2, 1 if shown else 0)
        layout.setRowMinimumHeight(2, 0)
        layout.setRowMaximumHeight(2, QWIDGETSIZE_MAX if shown else 0)
        self.bottom.setMaximumHeight(QWIDGETSIZE_MAX if shown else 0)

    def reset_view(self) -> None:
        self.top.enableAutoRange()
        self.top.autoRange(padding=0.04)
        # x follows the data plot. A range asked of the residuals too, before they are laid
        # out, moves the data plot as well and hides points.
        self.bottom.vb.enableAutoRange(pg.ViewBox.YAxis)

    # ------------------------------------------------------------ cursor and range
    def _moved(self, position) -> None:
        for plot in (self.top, self.bottom):
            if self.series is not None and plot.sceneBoundingRect().contains(position):
                at = plot.vb.mapSceneToView(position)
                value = self.series["ylabel"] if plot is self.top else "residual"
                self.readout.setText(w.minus(w.symbols(f"{self.series['xlabel']}: {at.x():.6g}     "
                                                       f"{value}: {at.y():.6g}")))
                return

    def _selecting(self, on: bool) -> None:
        self.bar.setVisible(on)
        if on and self.series is not None:
            x = self.series["x"]
            low, high = float(x.min()), float(x.max())
            self.region.setRegion((low + 0.35 * (high - low), low + 0.65 * (high - low)))
            self.top.addItem(self.region, ignoreBounds=True)
            self._dragged()
        else:
            self.top.removeItem(self.region)

    def _dragged(self) -> None:
        low, high = self.region.getRegion()
        for edit, value in ((self.low, low), (self.high, high)):
            if not edit.hasFocus():
                edit.setText(f"{value:.6g}")

    def _typed(self) -> None:
        try:
            low, high = float(self.low.text()), float(self.high.text())
        except ValueError:
            return
        if low <= high:
            self.region.blockSignals(True)
            self.region.setRegion((low, high))
            self.region.blockSignals(False)

    def _choose(self, keep: bool) -> None:
        self._typed()
        low, high = self.region.getRegion()
        self.range_chosen.emit(float(f"{low:.8g}"), float(f"{high:.8g}"), keep)    # no float noise

    # ------------------------------------------------------------ export
    def export_dialog(self, kind: str) -> None:
        if self.series is None or not self.before_export():
            return
        filters = {"svg": "SVG (*.svg)", "png": "PNG (*.png)", "csv": "CSV (*.csv)"}
        start = f"{self.name}_plot.{kind}"     # not the name of the data file itself
        path, _ = QFileDialog.getSaveFileName(self, "Export", start, filters[kind])
        if not path:
            return
        try:
            self.export(path)
        except (OSError, ValueError) as error:
            why = getattr(error, "strerror", None) or error
            (self.report_error or self.readout.setText)(f"{Path(path).name} was not written: {why}")

    def export(self, path: str | Path) -> None:
        """SVG, PNG or CSV, by the ending of ``path``. Pictures are drawn in the light colours."""
        path = Path(path)
        if self.series is None:
            raise ValueError("there is nothing to export")
        if path.suffix.lower() == ".csv":
            write_csv(path, self.series, self.fit)
            return
        from . import theme
        before = self.colours
        self.restyle(theme.colours("light"))
        try:
            if path.suffix.lower() == ".svg":
                write_svg(self.canvas, path)
            else:
                write_png(self.canvas, path)
        finally:
            self.restyle(before)


def write_svg(canvas, path: Path) -> None:
    """The plot as drawn, as vectors. (pyqtgraph's own SVG exporter fails with Qt 6.12.)"""
    items = [i for i in canvas.scene().items() if hasattr(i, "setExportMode")]
    generator = QSvgGenerator()
    generator.setFileName(str(path))
    generator.setTitle(f"starkfield {__version__}")
    generator.setDescription(MARK)
    size = canvas.viewport().size()
    generator.setSize(QSize(size.width(), size.height()))
    generator.setViewBox(canvas.viewport().rect())
    generator.setResolution(canvas.logicalDpiX())    # or the cached axes come out scaled
    painter = QPainter()
    if not painter.begin(generator):
        raise ValueError(f"{path.name} could not be written")
    try:
        for item in items:                          # symbols as paths, not as pictures
            item.setExportMode(True, {"antialias": True, "painter": painter,
                                      "resolutionScale": 1.0})
        canvas.render(painter)
    finally:
        for item in items:
            item.setExportMode(False)
        painter.end()


def write_png(canvas, path: Path) -> None:
    """The plot as drawn, at least theme.EXPORT_WIDTH wide; the mark is its text "Software"."""
    exporter = ImageExporter(canvas.scene())
    exporter.parameters()["width"] = max(int(exporter.parameters()["width"]), theme.EXPORT_WIDTH)
    image = exporter.export(str(path), toBytes=True)
    image.setText("Software", MARK)
    if not image.save(str(path)):
        raise ValueError(f"{path.name} could not be written")


def write_csv(path: Path, series: dict, fit: dict | None) -> None:
    """x, observed, sigma, calculated (and the group of each point), as the report writes them."""
    n = len(series["x"])
    sigma = series["sigma"] if series["sigma"] is not None else (fit or {}).get("sigma")
    header = [series["xlabel"], "observed", "sigma", "calculated"]
    columns = [series["x"], series["y"],
               np.full(n, "") if sigma is None else np.broadcast_to(sigma, n),
               np.full(n, "") if fit is None else fit["calculated"]]
    if series["group_name"]:
        header.append(f"{series['group_name']} (K)")
        columns.append(series["group"])
    if "labels" in series:
        header.append("field")
        columns.append([series["labels"][int(g)] for g in series["group"]])
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        for values in zip(*columns):
            writer.writerow([v if isinstance(v, str) else repr(float(v)) for v in values])


def _legend_room(canvas, legend, shown: bool) -> None:
    """Make the canvas higher by what a legend takes beyond one row: the plot keeps its height."""
    rows = -(-len(legend.items) // legend.columnCount) if shown else 0
    high = legend.layout.effectiveSizeHint(Qt.SizeHint.PreferredSize).height()
    canvas.setMinimumHeight(theme.PLOT_MIN + (round(high * (rows - 1) / rows) if rows > 1 else 0))


class PredictionPlot(QWidget):
    """One table of a prediction: a curve per solution and column, its band shaded; points where
    the axis is a number in a list and not a quantity. Nothing is calculated here."""

    def __init__(self, colours: dict, parent=None):
        super().__init__(parent)
        self.colours = colours
        self.table = None                       # a Quantity of starkfield.predict
        layout = w.column(self, 0, theme.XS)
        self.canvas = pg.GraphicsLayoutWidget()
        self.canvas.setAccessibleName("plot of the prediction")
        self.canvas.setMinimumHeight(theme.PLOT_MIN)
        self.plot = self.canvas.addPlot(row=1, col=0, axisItems=_axes())
        self.plot.getAxis("left").setWidth(theme.AXIS_WIDTH)
        self.plot.setMenuEnabled(False)
        size = f"{style.font('caption').pointSizeF():.4g}pt"
        self.legend = pg.LegendItem(colCount=3, labelTextSize=size)      # never on the data
        self.canvas.addItem(self.legend, row=0, col=0)
        self.plot.legend = self.legend
        self.legend.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, False)
        self.canvas.ci.layout.setRowStretchFactor(0, 0)
        self.canvas.ci.layout.setAlignment(self.legend, Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.canvas, 1)
        self.unnamed = w.muted("")                  # why there is no legend, if so
        self.unnamed.hide()
        layout.addWidget(self.unnamed)
        self.restyle(colours)

    def restyle(self, c: dict) -> None:
        self.colours = c
        self.canvas.setBackground(c["surface"])
        _style(self.plot, c)
        self.legend.setLabelTextColor(c["text"])
        self._draw()

    def show_table(self, table) -> None:
        self.table = table
        self._draw()
        if table is not None:
            self.plot.enableAutoRange()
            self.plot.autoRange(padding=0.04)

    def _draw(self) -> None:
        c, q = self.colours, self.table
        self.plot.clear()
        self.legend.clear()
        if q is None:
            return
        points = q.axis_name == "direction" or len(q.axis) < 3
        entries = len(q.columns) * len(q.curves)
        named = 1 < entries <= theme.LEGEND_MOST
        styles = names.curve_styles(len(q.columns), len(q.curves), len(c["series"]),
                                    len(_DASHES))
        for s, (solution, curve) in enumerate(q.curves.items()):
            for j, column in enumerate(q.columns):
                colour, dash = c["series"][styles[s, j][0]], styles[s, j][1]
                name = column if len(q.curves) == 1 else f"{column}, {solution}"
                if len(q.columns) == 1 and len(q.curves) > 1:
                    name = solution
                name = w.symbols(names.from_one(name)) if named else None
                y = curve["values"][:, j]
                pen = pg.mkPen(colour, width=theme.LINE_MODEL, style=_DASHES[dash])
                if curve["lower"] is not None:
                    self._band(q.axis, curve["lower"][:, j], curve["upper"][:, j], colour, points)
                if points:
                    self.plot.plot(q.axis, y, pen=None, symbol=_SYMBOLS[dash],
                                   symbolSize=theme.MARKER, symbolBrush=colour,
                                   symbolPen=pg.mkPen(colour), name=name)
                else:
                    self.plot.plot(q.axis, y, pen=pen, name=name, connect="finite")
        self.legend.setVisible(named)
        self.unnamed.setText(names.unnamed_note(styles))
        self.unnamed.setVisible(entries > theme.LEGEND_MOST)
        self.legend.setColumnCount(min(3, max(1, len(self.legend.items))))
        self.legend.layout.invalidate()
        self.legend.setMaximumWidth(self.legend.layout.effectiveSizeHint(
            Qt.SizeHint.PreferredSize).width() + theme.S)
        for limit in (self.legend.setMinimumHeight, self.legend.setMaximumHeight):
            limit(-1 if named else 0)
        _legend_room(self.canvas, self.legend, named)
        self.canvas.ci.layout.setRowMaximumHeight(0, QWIDGETSIZE_MAX if named else 0)
        unit = f" ({q.axis_unit})" if q.axis_unit else ""
        _label(self.plot, "bottom", w.symbols(q.axis_name + unit), c)
        words = names.AXIS_WORDS.get(q.quantity, q.quantity)
        _label(self.plot, "left", w.symbols(f"{words} ({q.unit})" if q.unit else words), c)

    def _band(self, x, low, high, colour: str, points: bool) -> None:
        """The band between ``low`` and ``high``, over the stretches where both are numbers."""
        if points:
            good = np.isfinite(low) & np.isfinite(high)
            self.plot.addItem(pg.ErrorBarItem(x=x[good], y=low[good], height=None,
                                              top=(high - low)[good], bottom=0 * low[good],
                                              pen=pg.mkPen(colour, width=theme.LINE)))
            return
        good = np.isfinite(low) & np.isfinite(high)
        edges = np.flatnonzero(np.diff(np.concatenate(([0], good.astype(int), [0]))))
        for start, stop in zip(edges[::2], edges[1::2]):
            if stop - start < 2:
                continue
            curves = [pg.PlotCurveItem(x[start:stop], part[start:stop], pen=None)
                      for part in (low, high)]
            fill = QColor(colour)
            fill.setAlpha(theme.BAND_ALPHA)
            self.plot.addItem(pg.FillBetweenItem(*curves, brush=pg.mkBrush(fill)))

    def export(self, path: str | Path) -> None:
        """SVG or PNG, by the ending of ``path``, in the light colours."""
        path = Path(path)
        if self.table is None:
            raise ValueError("there is no picture to save")
        before = self.colours
        self.restyle(theme.colours("light"))
        try:
            if path.suffix.lower() == ".svg":
                write_svg(self.canvas, path)
            else:
                write_png(self.canvas, path)
        finally:
            self.restyle(before)


def _spread(values: list[float], gap: float) -> list[float]:
    """Positions of labels at ``values`` (sorted) moved apart to at least ``gap``."""
    groups: list[list] = []                              # [centre, count]
    for value in values:
        groups.append([value, 1])
        while len(groups) > 1:
            (a, n), (b, m) = groups[-2], groups[-1]
            if b - a >= gap * (n + m) / 2:
                break
            groups[-2:] = [[(a * n + b * m) / (n + m), n + m]]
    return [centre + gap * (i - (n - 1) / 2) for centre, n in groups for i in range(n)]


class LevelDiagram(QWidget):
    """Calculated levels on the left, observed ones on the right, one multiplet or all."""

    def __init__(self, colours: dict, heading: bool = True, parent=None):
        super().__init__(parent)
        self.colours = colours
        self.calculated: list[dict] = []
        self.observed: list[dict] = []
        self.unit = "cm^-1"
        self.wanted: str | None = None
        layout = w.column(self, 0, theme.XS)
        self.choice = w.combo("multiplet shown in the level diagram", [], None, self._chose,
                              "Which multiplet to draw")
        self.choice.setMinimumContentsLength(12)
        self.note = w.muted("")
        top = w.row(*([w.section("Levels")] if heading else []), self.choice, stretch=False)
        top.addStretch(1)
        layout.addLayout(top)
        layout.addWidget(self.note)
        self.canvas = pg.PlotWidget(axisItems=_axes())
        self.canvas.setAccessibleName("level diagram")
        self.canvas.setMinimumHeight(theme.DIAGRAM_MIN)
        self.canvas.setMenuEnabled(False)
        self.canvas.setMouseEnabled(x=False, y=True)
        self.canvas.hideAxis("bottom")
        layout.addWidget(self.canvas, 1)
        layout.addStretch(0)
        self.restyle(colours)

    def restyle(self, c: dict) -> None:
        self.colours = c
        self.canvas.setBackground(c["surface"])
        _style(self.canvas.getPlotItem(), c)
        self._draw()

    def set_levels(self, calculated: list[dict], observed: list[dict], unit: str = "cm^-1",
                   note: str = "") -> None:
        self.calculated, self.observed, self.unit = calculated, observed, unit
        self.note.setText(note)
        self.note.setVisible(bool(note))
        labels = list(dict.fromkeys(                            # observed ones alone are drawn too
            v["multiplet"] for v in (calculated or observed)))
        if self.wanted not in (*labels, "all"):
            self.wanted = labels[0] if labels else None
        self.choice.setEnabled(bool(labels))
        self.choice.blockSignals(True)
        self.choice.clear()
        for name in labels:
            self.choice.addItem(name or "observed levels", name)
        if len(labels) > 1:
            self.choice.addItem("all multiplets", "all")
        self.choice.setCurrentIndex(self.choice.findData(self.wanted))
        self.choice.blockSignals(False)
        self.choice.setVisible(len(labels) > 1)
        self._draw()

    def _chose(self, name: str) -> None:
        self.wanted = name
        self._draw()

    def _draw(self) -> None:
        plot, c = self.canvas.getPlotItem(), self.colours
        plot.clear()
        factor = unit_factor("cm^-1", self.unit)
        _label(plot, "left", f"energy ({w.symbols(self.unit)})", c)
        self.canvas.setVisible(bool(self.calculated or self.observed))
        if not self.calculated and not self.observed:
            return
        chosen = [v for v in self.calculated if self.wanted in ("all", v["multiplet"])]
        observed = [v for v in self.observed
                    if self.wanted == "all" or v["multiplet"] in (self.wanted, None)]
        base = 0.0
        if chosen and self.observed and self.wanted != "all":
            # observed energies are relative to the ground level or to the multiplet's lowest
            low = min(v["energy"] for v in chosen)
            values = [v["energy"] for v in observed]
            if values and abs(min(values) - low) > abs(min(values)):
                base = low
        shown = [v["energy"] + base for v in observed]
        everything = [v["energy"] for v in chosen] + shown
        if not everything:
            return
        low, high = min(everything), max(everything)
        span = (high - low or 1.0) * factor
        height = max(self.canvas.height(), theme.DIAGRAM_MIN)
        gap = span * (self.fontMetrics().height() + 2) / (0.86 * height)
        many = self.wanted == "all"              # then the multiplets are named, not the levels
        for side, values, texts, colour in (
                (0, [v["energy"] * factor for v in chosen],
                 [f"{v['energy'] * factor:.5g}  {v['irrep']}" for v in chosen], c["series"][0]),
                (1, [e * factor for e in shown],
                 [f"{e * factor:.5g}" for e in shown], c["series"][1])):
            x0, x1 = (1.0, 2.0) if side == 0 else (2.6, 3.6)
            for value in values:
                plot.plot([x0, x1], [value, value], pen=pg.mkPen(colour, width=theme.LINE_STRONG))
            if many and side == 1:
                continue
            if many:                                         # one label per multiplet
                names = dict.fromkeys(v["multiplet"] for v in chosen)
                values = [float(np.mean([v["energy"] for v in chosen if v["multiplet"] == n]))
                          * factor for n in names]
                texts = list(names)
            order = np.argsort(values, kind="stable")
            places = _spread([values[i] for i in order], gap)
            last = -np.inf
            for place, i in zip(places, order):
                if many:                                     # leave out what would overlap
                    if values[i] - last < gap:
                        continue
                    place = last = values[i]
                anchor = x0 - 0.12 if side == 0 else x1 + 0.12
                plot.plot([x0 if side == 0 else x1, anchor], [values[i], place],
                          pen=pg.mkPen(c["border"]))
                text = pg.TextItem(texts[i], color=c["text"],
                                   anchor=(1.0 if side == 0 else 0.0, 0.5))
                text.setFont(style.font("caption"))
                text.setPos(anchor, place)
                plot.addItem(text, ignoreBounds=True)
        if chosen and shown:                                        # nearest calculated level
            for value in shown:
                near = min((v["energy"] for v in chosen), key=lambda e: abs(e - value))
                plot.plot([2.0, 2.6], [near * factor, value * factor],
                          pen=pg.mkPen(c["muted"], style=Qt.PenStyle.DashLine))
        for x, text in ((1.5, "calculated"), (3.1, "observed")):
            if (text == "calculated" and chosen) or (text == "observed" and shown):
                head = pg.TextItem(text, color=c["muted"], anchor=(0.5, 1.0))
                head.setFont(style.font("caption", True))
                head.setPos(x, high * factor + 0.04 * span)
                plot.addItem(head, ignoreBounds=True)
        plot.setXRange(-0.4, 4.6, padding=0)
        plot.setYRange(low * factor - 0.06 * span, high * factor + 0.14 * span, padding=0)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._draw()                                     # label spacing follows the height
