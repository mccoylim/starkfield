# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Plots: levels, Zeeman and Breit-Rabi diagrams, fit residuals, correlations, matrices, spectra,
maps.

Every function draws into ``ax`` (a new figure if None) and returns the Axes; nothing is shown or
saved. The text is 9 pt. Colours are those of M. Okabe and K. Ito (colour-blind safe), and line
style, marker or a printed number always carries the same information. Needs matplotlib
(``pip install "starkfield[plot]"``).
"""
from __future__ import annotations

import logging
import warnings
from collections.abc import Mapping

import numpy as np

from .field import unit_factor

log = logging.getLogger(__name__)

__all__ = ["plot_levels", "plot_zeeman", "plot_residuals", "plot_correlations", "plot_matrix",
           "plot_spectrum", "plot_map", "wavelength_color"]

FONT = 9                      # pt
_LINE = 1.3 * FONT            # distance of two text lines, pt
_BLACK, _BLUE, _ORANGE, _GREEN, _PURPLE = "#000000", "#0072B2", "#D55E00", "#009E73", "#CC79A7"
_STYLES = ((_BLUE, "-"), (_ORANGE, "--"), (_GREEN, "-."), (_PURPLE, ":"),
           (_BLACK, (0, (6, 2, 1, 2))))


def _axes(ax, size):
    if ax is None:
        import matplotlib.pyplot as plt
        ax = plt.figure(figsize=size, layout="constrained").add_subplot()
    ax.tick_params(labelsize=FONT)
    return ax


def _label(ax, x: str, y: str):
    ax.set_xlabel(x, fontsize=FONT)
    ax.set_ylabel(y, fontsize=FONT)
    return ax


def _unit_text(unit: str) -> str:
    return "cm$^{-1}$" if unit in ("cm^-1", "cm-1") else unit


def _height(ax) -> float:
    """Height of the axes in points."""
    ax.figure.canvas.draw()                                  # settles the layout
    return ax.get_window_extent().height * 72 / ax.figure.dpi


def _make_room(ax) -> None:
    """Enlarge a figure made here until all texts are inside it, the axes keep half of its first
    size and a legend covers at most 60 % of their height."""
    from matplotlib.transforms import Bbox
    figure = ax.figure
    half = 0.5 * figure.get_size_inches()
    for _ in range(8):
        with warnings.catch_warnings():       # the layout can fail while the figure is too small
            warnings.simplefilter("ignore")
            figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        # the tight box of matplotlib leaves out the length of the axis labels
        labels = [axis.label.get_window_extent(renderer) for a in figure.axes
                  for axis in (a.xaxis, a.yaxis) if axis.label.get_text()]
        content = Bbox.union([figure.get_tightbbox(renderer),                        # inches
                              *(b.transformed(figure.dpi_scale_trans.inverted()) for b in labels)])
        size = figure.get_size_inches()
        need, box = half, ax.get_window_extent(renderer)
        if ax.get_legend():
            legend = ax.get_legend().get_window_extent(renderer)
            need = np.maximum(half, [legend.width / figure.dpi, legend.height / 0.6 / figure.dpi])
        grow = np.maximum(np.maximum(-content.min, 0) + np.maximum(content.max - size, 0),
                          need - np.array([box.width, box.height]) / figure.dpi)
        if grow.max() <= 0.01:
            return
        figure.set_size_inches(size + np.maximum(grow, 0))


def _spread(y, distance: float) -> np.ndarray:
    """Positions closest to ``y`` (least squares, same order) that are at least ``distance`` apart.

    With z_i = y_i - i distance (sorted) this is isotonic regression: pool neighbours that violate
    the order and give them their mean.
    """
    order = np.argsort(y, kind="stable")
    pools: list = []
    for i, value in enumerate(np.asarray(y, float)[order]):
        pools.append([value - i * distance, 1])
        while len(pools) > 1 and pools[-2][0] > pools[-1][0]:
            (b, n), (a, m) = pools.pop(), pools.pop()
            pools.append([(a * m + b * n) / (m + n), m + n])
    out = np.empty(len(order))
    starts = np.repeat([p[0] for p in pools], [p[1] for p in pools])
    out[order] = starts + distance * np.arange(len(order))
    return out


# ---------------------------------------------------------------- level diagram

def _part(level, name: str, default=None):
    """``name`` of an observed level given as a dict or a ``Level``; ``default`` for a number."""
    if isinstance(level, Mapping):
        return level.get(name)
    return getattr(level, name, default)


def _observed_energies(levels) -> list[float]:
    values = [_part(level, "energy", level) for level in levels]
    return [float(v) for v in values if v is not None and np.isfinite(v)]


def _by_multiplet(scheme, observed) -> dict[str, list[float]]:
    """{label of the scheme: observed energies}. A level of a flat list without a "multiplet" goes
    to the multiplet whose calculated levels are nearest."""
    if isinstance(observed, Mapping):
        return {scheme.multiplet(k).label: _observed_energies(v) for k, v in observed.items()}
    multiplets, out = scheme.multiplets(), {}
    for level in () if observed is None else observed:
        for e in _observed_energies([level]):
            absolute = scheme.energies[0] + e
            name = _part(level, "multiplet")
            found = scheme.multiplet(name) if name else min(multiplets, key=lambda m: max(
                m.energies.min() - absolute, absolute - m.energies.max(), 0.0))
            out.setdefault(found.label, []).append(e)
    return out


def _band_scale(spans, least, room: float) -> float:
    """Points per energy unit such that the bands max(least, scale * span) fill ``room``."""
    low, high = 0.0, room / max(max(spans), 1e-9)
    for _ in range(60):
        middle = (low + high) / 2
        used = sum(max(a, middle * s) for a, s in zip(least, spans))
        low, high = (middle, high) if used < room else (low, middle)
    return low


def plot_levels(scheme, observed: Mapping | list | np.ndarray | None = None, multiplets=None,
                unit: str = "cm^-1", ax=None):
    """Level diagram, one band per multiplet, with the empty energy ranges between them cut out.

    scheme : :class:`~starkfield.levels.LevelScheme` with eigenvectors.
    observed : ``{"4I15/2": [0, 17, None, ...]}`` in cm^-1 above the ground level, drawn on the left
        (the ``levels`` of a :class:`starkfield.io.Problem` can be given as they are). Entries can
        be numbers, dicts or :class:`~starkfield.fit.levels.Level`. In a flat list or array each
        level is drawn in the multiplet whose calculated levels are nearest.
    multiplets : labels to show; default those observed, otherwise the lowest three.

    All bands have the same energy scale. Numbers that would overlap are moved apart and joined to
    their level by a thin line. ``ax`` must not share its x or y axis with other axes.
    """
    if ax is not None and any(len(shared.get_siblings(ax)) > 1
                              for shared in (ax.get_shared_x_axes(), ax.get_shared_y_axes())):
        raise ValueError("a level diagram has its own limits and ticks: give axes that do not "
                         "share x or y (no sharex, sharey or twinx)")
    observed = _by_multiplet(scheme, observed)
    if multiplets is None:
        multiplets = list(observed) or [m.label for m in scheme.multiplets()[:3]]
    groups = sorted((scheme.multiplet(m) for m in multiplets), key=lambda m: m.barycentre)
    count = [max(len(m.energies), len(observed.get(m.label, ()))) for m in groups]
    factor = unit_factor("cm^-1", unit)

    head = 1.6 * _LINE                                        # room for the title of a band
    least = [(n - 1) * _LINE for n in count]
    needed = sum(least) + len(groups) * (head + _LINE) + 2 * _LINE
    ax = _axes(ax, (3.6 if observed else 2.8, max(3.0, 1.15 * needed / 72)))
    ax.set_xticks([])
    ax.set_yticks([])
    height = _height(ax)
    if height < needed:
        log.warning("the axes are too low for %d labels: %.1f inch are needed", sum(count),
                    needed / 72)
    data = [(m, m.energies - scheme.energies[0], np.sort(observed.get(m.label, [])))
            for m in groups]
    ranges = [(min([*c, *o]), max([*c, *o])) for _, c, o in data]
    spans = [b - a for a, b in ranges]
    scale = _band_scale(spans, least, max(height, needed) - needed + sum(least))
    left, right = (0.0, 1.0), (1.5, 2.5) if observed else (0.0, 1.0)
    bottom = _LINE
    digits = 1 if factor * max(b for _, b in ranges) >= 10 else 3
    for i, ((m, calculated, seen), (low, high), room) in enumerate(zip(data, ranges, least)):
        band = max(room, scale * (high - low))
        base = bottom + (band - scale * (high - low)) / 2
        place = lambda e: base + scale * (np.asarray(e) - low)
        texts = [f"{e * factor:.{digits}f}  {scheme.irreps[j] or ''}".rstrip()
                 for e, j in zip(calculated, m.indices)]
        _column(ax, place(calculated), right, texts, +1, _BLUE, "-")
        if len(seen):
            texts = [f"{e * factor:.{digits}f}" for e in seen]
            _column(ax, place(seen), left, texts, -1, _BLACK, (0, (4, 1.5)))
        ax.text((left[0] + right[1]) / 2, bottom + band + 0.6 * _LINE, m.label, ha="center",
                va="bottom", fontsize=FONT, weight="bold")
        if i:                                                 # the cut in the energy axis
            cut = bottom - _LINE
            for shift in (-2, 2):
                ax.plot([-0.012, 0.012], [cut + shift - 3, cut + shift + 3], color=_BLACK, lw=0.8,
                        transform=ax.get_yaxis_transform(), clip_on=False)
        bottom += band + head + _LINE
    ax.set_ylim(0, bottom)
    ax.set_xlim(left[0] - (1.25 if observed else 0.15),
                right[1] + (1.7 if any(scheme.irreps) else 1.05))
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_ylabel(f"Energy ({_unit_text(unit)})", fontsize=FONT)
    for (a, b), name in ((left, "observed"), (right, "calculated")) if observed else ():
        ax.text((a + b) / 2, 0, name, ha="center", va="top", fontsize=FONT)
    return ax


def _column(ax, y, x, texts, side: int, color, style) -> None:
    """Level lines from x[0] to x[1] with their labels on one side (+1 right, -1 left)."""
    ax.hlines(y, *x, color=color, linestyle=style, lw=1.3)
    edge = x[1] if side > 0 else x[0]
    for at, moved, text in zip(y, _spread(y, _LINE), texts):
        ax.plot([edge + side * 0.03, edge + side * 0.2], [at, moved], color="0.6", lw=0.6)
        ax.text(edge + side * 0.23, moved, text, fontsize=FONT, va="center",
                ha="left" if side > 0 else "right")


# ---------------------------------------------------------------- levels in a magnetic field

def plot_zeeman(levels, fields=None, unit: str | None = None, x=None, xlabel: str | None = None,
                relative: bool = False, ax=None):
    """Energies against magnetic field, numbered at the right-hand side.

    levels : a :class:`~starkfield.magnetism.ZeemanPath`, or a
        :class:`~starkfield.hyperfine.SpinSystem` with ``fields``, an array (n, 3) in tesla
        (Breit-Rabi diagram). States are numbered from 0 at the first field; those of a
        ``SpinSystem`` by energy at every field.
    unit : default cm^-1 for a path, GHz for a spin system.
    x, xlabel : another horizontal axis (e.g. an angle). Default: B along the direction of the
        largest field, signed.
    relative : measure from the lowest state at each field. Otherwise the energies of a path are
        measured from the lowest state at the first field, and those of a spin system are absolute.
    """
    if hasattr(levels, "energies"):
        fields, energies, own = levels.fields, levels.energies - levels.energies[0].min(), "cm^-1"
    else:
        if fields is None:
            raise ValueError("give the fields for a SpinSystem")
        fields = np.atleast_2d(np.asarray(fields, float))
        energies, own = np.array([levels.levels(b) for b in fields]), "GHz"
    if not np.isfinite(energies).all():
        raise ValueError("the energies contain nan or inf: check the fields and the parameters")
    unit = unit or own
    energies = energies * unit_factor(own, unit)
    if relative:
        energies = energies - energies.min(axis=1, keepdims=True)
    if x is None:
        size = np.linalg.norm(fields, axis=1)
        axis = fields[size.argmax()] / (size.max() or 1.0)
        x = fields @ axis
        if np.abs(size - np.abs(x)).max() > 1e-6 * size.max():
            raise ValueError("the field changes direction; give x and xlabel")
        xlabel = xlabel or "Magnetic field (T)"
    own_figure = ax is None
    ax = _axes(ax, (3.6, max(2.8, 1.2 * _LINE * energies.shape[1] / 72)))
    for i, e in enumerate(energies.T):
        color, style = _STYLES[i % len(_STYLES)]
        ax.plot(x, e, color=color, ls=style, lw=1.2)
    _label(ax, xlabel or "", f"Energy ({_unit_text(unit)})")
    last = int(np.argmax(x))
    ax.margins(x=0)
    if own_figure:
        _make_room(ax)
    low, high = ax.get_ylim()
    height = _height(ax)
    if height < _LINE * energies.shape[1]:
        log.info("too many states to number them")
        return ax
    spread = _spread(energies[last], _LINE * (high - low) / height)
    for i, (at, moved) in enumerate(zip(energies[last], spread)):
        ax.annotate(str(i), (1, at), (12, (moved - at) / (high - low) * height),
                    xycoords=("axes fraction", "data"), textcoords="offset points", fontsize=FONT,
                    va="center", arrowprops={"arrowstyle": "-", "color": "0.6", "lw": 0.6,
                                             "shrinkA": 0, "shrinkB": 0, "relpos": (0, 0.5)})
    return ax


# ---------------------------------------------------------------- fits

def plot_residuals(result, unit: str = "cm^-1", ax=None):
    """Calculated minus observed energy of every datum.

    result : a ``FitResult`` of a level fit, or rows with ``label`` and ``difference`` (cm^-1) as in
        its ``table()``. Data that are not levels (g values) and the level that
        defines the zero of energy are left out. The band is +- the rms.
    """
    rows = result.table() if hasattr(result, "table") else list(result)
    if any(row.get("irrep") for row in rows):
        rows = [row for row in rows if row.get("irrep")]
    rows = [row for row in rows if not row["label"].endswith("(zero)")]
    d = np.array([row["difference"] for row in rows], float) * unit_factor("cm^-1", unit)
    own_figure = ax is None
    ax = _axes(ax, (3.6, max(2.0, 0.8 + 1.25 * _LINE * len(rows) / 72)))
    y = np.arange(len(rows))
    rms = np.sqrt(np.nanmean(d**2))
    ax.axvspan(-rms, rms, color="0.9", lw=0)
    ax.axvline(0, color=_BLACK, lw=0.8)
    ax.hlines(y, 0, d, color=_BLUE, lw=1.2)
    ax.plot(d, y, "o", color=_BLUE, ms=4)
    ax.set_yticks(y, [row["label"] for row in rows], fontsize=FONT)
    ax.set_ylim(len(rows) - 0.4, -0.6)
    _label(ax, f"Calculated $-$ observed ({_unit_text(unit)})\n(band: rms = {rms:.2g})", "")
    if own_figure:
        _make_room(ax)
    return ax


def plot_correlations(result, names=None, ax=None):
    """Correlation matrix with its values printed.

    result : a ``FitResult``, or the matrix itself with ``names``. "-" marks undetermined entries.
    """
    if hasattr(result, "correlations"):
        names, matrix = result.free, result.correlations
    else:
        matrix = result
    matrix = np.asarray(matrix, float)
    n = len(matrix)
    if names is None or matrix.shape != (n, n) or len(names) != n:
        raise ValueError("need a square matrix and one name per row")
    side = 1.4 + 0.42 * n
    own_figure = ax is None
    ax = _axes(ax, (side + 0.7, side))
    image = ax.imshow(np.ma.masked_invalid(matrix), cmap="RdBu_r", vmin=-1, vmax=1,
                      aspect="auto")
    ax.set_facecolor("0.9")
    for i, j in np.ndindex(n, n):
        r = matrix[i, j]
        ax.text(j, i, f"{r:.2f}" if np.isfinite(r) else "-", ha="center", va="center",
                fontsize=FONT, color="white" if abs(r) > 0.6 else _BLACK)
    ax.set_xticks(range(n), names, rotation=90, fontsize=FONT)
    ax.set_yticks(range(n), names, fontsize=FONT)
    bar = ax.figure.colorbar(image, ax=ax, shrink=0.8)
    bar.set_label("Correlation", fontsize=FONT)
    bar.ax.tick_params(labelsize=FONT)
    if own_figure:
        _make_room(ax)
    return ax


def plot_matrix(hamiltonian, params, ax=None, **options):
    """Absolute values of the matrix elements of H (cm^-1, logarithmic), exact zeros left white.

    options : the field and k, as in :meth:`starkfield.hamiltonian.Hamiltonian.matrix`. Up to 20 SLJ
    levels are separated by lines and named; crowded names are moved apart and joined to the middle
    of their block by a thin line.
    """
    from matplotlib.colors import LogNorm
    ion = hamiltonian.ion
    size = np.ma.masked_equal(np.abs(hamiltonian.matrix(params, **options)), 0.0)
    names = [level.label for level in ion.levels] if len(ion.levels) <= 20 else []
    side = max(3.6, (len(names) * _LINE + 90) / 72)          # inch, room for the names
    ax = _axes(ax, (side + 0.8, side))
    some = size.count() > 0                                  # H = 0 has no logarithmic scale
    image = ax.imshow(size, cmap="viridis_r", norm=LogNorm() if some else None,
                      interpolation="nearest")
    if some:
        bar = ax.figure.colorbar(image, ax=ax)
        bar.set_label("|H$_{ij}$| (cm$^{-1}$)", fontsize=FONT)
        bar.ax.tick_params(labelsize=FONT)
    if names:
        edges = np.append(np.flatnonzero(np.diff(ion.level_index, prepend=-1)), ion.dim) - 0.5
        ax.hlines(edges, -0.5, ion.dim - 0.5, color="0.7", lw=0.5)
        ax.vlines(edges, -0.5, ion.dim - 0.5, color="0.7", lw=0.5)
        _name_blocks(ax, (edges[1:] + edges[:-1]) / 2, names, ion.dim)
    return ax


def _name_blocks(ax, middle, names, dim: int) -> None:
    """Names of the diagonal blocks on both axes, as tick labels if they have room there."""
    height = _height(ax)                                     # the image is square
    if len(names) < 2 or np.diff(middle).min() * height / dim >= _LINE:
        ax.set_yticks(middle, names, fontsize=FONT)
        ax.set_xticks(middle, names, fontsize=FONT, rotation=90)
        return
    ax.set_xticks([])
    ax.set_yticks([])
    line = {"arrowstyle": "-", "color": "0.6", "lw": 0.6, "shrinkA": 0, "shrinkB": 0}
    left = [ax.annotate(name, (0, at), (-14, 0), xycoords=("axes fraction", "data"),
                        textcoords="offset points", fontsize=FONT, ha="right", va="center",
                        arrowprops=line | {"relpos": (1, 0.5)}) for name, at in zip(names, middle)]
    below = [ax.annotate(name, (at, 0), (0, -14), xycoords=("data", "axes fraction"),
                         textcoords="offset points", fontsize=FONT, ha="center", va="top",
                         rotation=90, arrowprops=line | {"relpos": (0.5, 1)})
             for name, at in zip(names, middle)]
    for _ in range(3):                                       # the names change the layout
        height = _height(ax)
        moved = (_spread(middle, _LINE * dim / height) - middle) * height / dim
        for row, column, shift in zip(left, below, moved):
            row.xyann, column.xyann = (-14, -shift), (shift, -14)     # y of the image runs down
    if height < len(names) * _LINE:
        log.warning("the axes are too small for %d names; enlarge them", len(names))


# ---------------------------------------------------------------- spectra

def wavelength_color(wavelength) -> np.ndarray:
    """RGB (0 to 1) of light of a wavelength in nm, for display only; grey if it is invisible.

    Linear between pure screen colours: blue 440, cyan 490, green 510, yellow 580, red 645 nm.
    """
    nodes = [380, 440, 490, 510, 580, 645, 750]
    rgb = [(.5, 0, 0, 0, 1, 1, .5), (0, 0, 1, 1, 1, 0, 0), (.5, 1, 1, 0, 0, 0, 0)]
    return np.stack([np.interp(wavelength, nodes, c, left=.5, right=.5) for c in rgb], axis=-1)


def plot_spectrum(x, y, data=None, sticks=None, xlabel: str = "Energy transfer (meV)",
                  ylabel: str = "Intensity", ax=None):
    """Calculated spectrum, with measured points if given.

    y : one curve, or ``{label: curve}``, on the axis x.
    data : (x, y) or (x, y, error), as returned by :func:`starkfield.io.read_columns`.
    sticks : (positions, strengths) of the lines, drawn below the curves on a scale of their own, or
        (positions, strengths, colours), for example with the colours of :func:`wavelength_color`.
    """
    own_figure = ax is None
    ax = _axes(ax, (3.6, 2.8))
    if data is not None:
        dx, dy, *error = data
        ax.errorbar(dx, dy, error[0] if error else None, fmt="o", ms=3, color="0.45", lw=0.8,
                    label="data", zorder=1)
    curves = y if isinstance(y, Mapping) else {"calculated" if data is not None else None: y}
    if len(curves) > len(_STYLES):
        raise ValueError(f"at most {len(_STYLES)} curves can be told apart")
    for (label, curve), (color, style) in zip(curves.items(), _STYLES):
        ax.plot(x, curve, color=color, ls=style, lw=1.4, label=label, zorder=2)
    if sticks is not None:
        at, strength = (np.asarray(s, float) for s in sticks[:2])
        inside = (at >= np.min(x)) & (at <= np.max(x))
        low, high = ax.get_ylim()
        length = 0.15 * (high - low) * strength[inside] / strength[inside].max(initial=1e-300)
        ax.vlines(at[inside], low - 0.18 * (high - low), low - 0.18 * (high - low) + length,
                  color=np.asarray(sticks[2])[inside] if len(sticks) > 2 else _BLACK, lw=1)
        ax.set_ylim(low - 0.2 * (high - low), None)
    ax.margins(x=0)
    _label(ax, xlabel, ylabel)
    legend = None
    if data is not None or isinstance(y, Mapping):
        legend = ax.legend(fontsize=FONT, frameon=False, loc="upper right")
    if own_figure:
        _make_room(ax)
    if legend:                                               # raise the top above the curves
        height = _height(ax)
        covered = ax.get_window_extent().y1 - legend.get_window_extent().y0
        share = min(covered * 72 / ax.figure.dpi / height, 0.75)
        low, high = ax.get_ylim()
        ax.set_ylim(low, low + (high - low) / (1 - share))
    return ax


def plot_map(x, y, z, xlabel: str = r"$Q$ ($\mathrm{\AA}^{-1}$)",
             ylabel: str = "Energy transfer (meV)", zlabel: str = "Intensity",
             vmin: float | None = None, vmax: float | None = None, ax=None):
    """Colour map of z, shape (len(y), len(x)): S(Q, E) from ``Neutron.sqw``, intensity
    against field...

    x and y are the centres of the pixels; along an axis with a single value the pixel is 1 wide.
    Missing points (nan) are grey.
    """
    x, y, z = (np.asarray(a, float) for a in (x, y, z))
    if z.shape != (len(y), len(x)):
        raise ValueError(f"z has shape {z.shape}, expected (len(y), len(x)) = {len(y), len(x)}")
    own_figure = ax is None
    ax = _axes(ax, (3.9, 3.0))
    # "nearest" gives a single centre a pixel of no width, so its two edges are given
    x, y = (c[0] + np.array([-0.5, 0.5]) if len(c) == 1 else
            np.concatenate([[1.5 * c[0] - 0.5 * c[1]], (c[1:] + c[:-1]) / 2,
                            [1.5 * c[-1] - 0.5 * c[-2]]]) for c in (x, y))
    image = ax.pcolormesh(x, y, np.ma.masked_invalid(z), cmap="cividis", vmin=vmin, vmax=vmax,
                          shading="flat", rasterized=True)
    ax.set_facecolor("0.8")
    bar = ax.figure.colorbar(image, ax=ax)
    bar.set_label(zlabel, fontsize=FONT)
    bar.ax.tick_params(labelsize=FONT)
    _label(ax, xlabel, ylabel)
    if own_figure:
        _make_room(ax)
    return ax
