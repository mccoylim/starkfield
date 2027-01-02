# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""A map is not one curve: an angle, temperature or field series would be taken as one spectrum.

A column that the data set does not take may be a second axis. It is compared between the parts of
the file that measure the same x. Three outcomes:

ask    the reader knows the second axis, or x flies back and the column differs between whole
       sweeps by more than 5 % (an angle, a wavelength, a word: at all) and clearly more than it
       moves inside them (``_judge``);
warn   any other difference: all rows are read as one curve, and a note says so;
quiet  the column moves as much inside the parts as between them, drifts by little, follows x, or
       is a clock.

``curve=V`` takes whole sweeps where x flies back, else the stretches between lasting changes of
the column, always those of one printed value. Not seen: a map whose slow axis is x, curves of
under three rows, curves whose windows of x do not overlap, a sweep that begins beyond the end of
the one before it (the two are taken for one), a second axis given in words where x
does not fly back and the words change inside most sweeps.
"""
from __future__ import annotations

import re
from typing import NamedTuple

import numpy as np

from . import _steps
from ._question import Question, offer
from .readers import Table

#: how the note of the second outcome begins; the window shows such a note as a warning
SEVERAL = "several curves?"
#: kind -> the arguments that can be the x of its curve
_X = {"epr-spectrum": ("fields",), "optical-spectrum": ("energy",),
      "neutron-spectrum": ("energy",), "magnetization": ("B", "T"),
      "susceptibility": ("T",), "heat-capacity": ("T",)}
#: arguments of one value per point: they may differ between the curves
_PER_POINT = {"epr-spectrum": ("signal",), "optical-spectrum": ("signal",),
              "neutron-spectrum": ("intensity", "_Q", "_monitor"),
              "magnetization": ("M", "B", "T"), "susceptibility": ("chi",),
              "heat-capacity": ("C",)}
#: MultiVu writes dozens of readings of the instrument (centre position, pressure, status ...).
#: In its table, also as a copy in a spreadsheet, only what the user sets can tell curves apart.
_MULTIVU = {"Transport Action", "Measure Count", "SQUID Status", "System Status", "Chamber Temp"}
_SET_IN_MULTIVU = {"Temperature", "Sample Temp", "Average Temp", "Magnetic Field", "Field",
                   "AC Frequency", "AC Drive", "Rotation Angle"}
#: units in which a percentage of the value says nothing
_NO_PERCENT = {"deg", "rad", "nm", "um", "µm", "μm", "cm^-1", "eV", "meV"}


class _Axis(NamedTuple):
    """A column that differs between ``parts`` (rows of each) of the file."""
    name: str
    parts: list
    values: np.ndarray      # of the column in each part
    apart: float            # values closer than this cannot be told apart


def _sweeps(x: np.ndarray) -> list[np.ndarray]:
    """Rows of each sweep: a new one where x jumps back against its direction, wherever it lands.
    Pieces of under three rows between jumps (a wrong x) start no sweep."""
    rows = np.flatnonzero(np.isfinite(x))
    x = x[rows]
    if len(x) < 6:
        return [rows]
    step = np.abs(np.diff(x))
    usual = np.median(step[step > 0]) if (step > 0).any() else 0.0
    while (jump := step > 3 * usual).mean() > 0.25:             # x held for a few rows at a time
        usual = np.median(step[jump])
    around = np.lib.stride_tricks.sliding_window_view(np.pad(step, 4, mode="edge"), 9)
    jump &= step > 3 * np.median(around, axis=1)                # a coarse survey before fine zooms
    edges = [0, *(np.flatnonzero(jump) + 1), len(x)]
    pieces = [(a, b) for a, b in zip(edges, edges[1:]) if b - a >= 3]
    if not pieces:
        return [rows]
    seen, last, cuts = x[slice(*pieces[0])], 0.0, []
    for (a, b), (c, d) in zip(pieces, pieces[1:]):
        back, span = x[c] - x[b - 1], np.ptp(seen)
        far = seen[np.abs(seen - seen[-1]) > 0.1 * span]                # where x came from
        local = max(last, step[max(a, b - 4):b - 1].max())
        if (len(far) and back * (seen[-1] - far[-1]) < 0
                and abs(back) > max(0.1 * span, 1.5 * local)):
            turn = [e for e in edges if b <= e <= c]       # the longest step back, the last such
            cuts.append(max(turn, key=lambda e: (round((x[e] - x[e - 1]) / back, 6), e)))
            seen, last = x[c:d], 0.0
        else:
            seen, last = np.r_[seen, x[c:d]], abs(back)
    return np.split(rows, cuts)


def _branches(x: np.ndarray, rows: np.ndarray) -> list[np.ndarray]:
    """The rows cut where x turns back by more than a tenth of its range."""
    values = x[rows].tolist()
    need = 0.1 * np.ptp(values)
    top = bottom = way = 0
    cuts = [0]
    for i, v in enumerate(values):
        top, bottom = (i if v > values[top] else top), (i if v < values[bottom] else bottom)
        if way >= 0 and values[top] - v > need:
            turn, way, bottom = top, -1, i
        elif way <= 0 and v - values[bottom] > need:
            turn, way, top = bottom, 1, i
        else:
            continue
        if turn + 1 - cuts[-1] > 1:                     # the row after a jump opens its branch
            cuts.append(turn + 1)
    return np.split(rows, cuts[1:])


def _stretches(column: np.ndarray, rows: np.ndarray, least: float) -> list[np.ndarray]:
    """The rows cut at the lasting changes of the column: where the medians of the five rows
    before and after differ by more than ``least`` and by more than they usually do."""
    rows = rows[np.isfinite(column[rows])]
    v, w = column[rows], 5
    if len(v) < 2 * w:
        return [rows]
    level = np.median(np.lib.stride_tricks.sliding_window_view(v, w), axis=1)
    change = np.abs(level[w:] - level[:-w])                        # at row i + w
    least = max(least, 3 * np.median(np.abs(np.diff(v))), 3 * np.median(change))
    near, cuts = np.zeros(len(v) + 1, bool), []
    for i in np.argsort(-change, kind="stable"):
        if change[i] <= least:
            break
        if near[i + w]:
            continue
        around = v[i:i + 2 * w]                                    # the split that fits it best
        before = np.r_[0, np.cumsum(np.abs(around - level[i]))]
        after = np.r_[0, np.cumsum(np.abs(around - level[i + w]))]
        cut = i + int(np.argmin(before + after[-1] - after))
        if not near[cut]:
            cuts.append(cut)
        near[max(cut - w // 2, 0):cut + w // 2 + 1] = True
    return [p for p in np.split(rows, sorted(cuts)) if len(p)]


def _floor(table: Table, name: str) -> float:
    """Below this two values of a column are one: 1 mT of a field (remanence), else rounding."""
    unit = _steps.canonical(table.units[name])
    if unit in _steps.TESLA:
        return 1e-3 / _steps.TESLA[unit]
    size = np.abs(table.columns[name][np.isfinite(table.columns[name])])
    return 1e-6 * float(np.percentile(size, 90)) if len(size) else 0.0


def _spread(values: np.ndarray) -> float:
    return float(np.subtract(*np.percentile(values, [90, 10]))) if len(values) else 0.0


def _clusters(values: np.ndarray, within) -> list[np.ndarray]:
    """Places of the values in groups that begin at a value and end ``within(value)`` above it:
    never by a chain of close ones. NaN is in none."""
    out, first = [], None
    for i in np.argsort(values, kind="stable")[:np.isfinite(values).sum()]:
        if first is None or values[i] - first > within(first):
            out.append([])
            first = values[i]
        out[-1].append(i)
    return [np.array(group) for group in out]


def _numbers(table: Table, name: str) -> np.ndarray:
    """The column; a word is the number of its first appearance."""
    if name not in table.text:
        return table.columns[name]
    place = {word: i for i, word in enumerate(dict.fromkeys(table.text[name]))}
    return np.array([place[word] for word in table.text[name]], float)


def _measure(table: Table, name: str, parts: list):
    """(the value of the column in each part, what it moves inside one, its last printed digit if
    that flickers to and fro inside a part, else 0, and that digit). The value is the median. The
    first and last tenth of a part do not count for the others: a reading may lag."""
    column = _numbers(table, name)
    inner = [column[p[len(p) // 10:len(p) - len(p) // 10]] for p in parts]
    inner = [v[np.isfinite(v)] for v in inner]
    held = [np.sort(v[np.isfinite(v)]) for v in (column[p] for p in parts)]
    values = np.array([v[len(v) // 2] if len(v) else np.nan for v in held])
    moves = float(np.median([_spread(v) for v in inner if len(v)] or [0.0]))
    if name in table.text:
        return values, moves, 0.0, 0.0
    floor, known = _floor(table, name), column[np.isfinite(column)]
    digit = next((10.0**-d for d in range(16)
                  if np.all(np.abs(known - np.round(known, d)) <= floor)), 0.0)
    flicker = digit if any(
        all((np.abs(np.diff(v) - way * digit) <= 0.01 * digit).any() for way in (1, -1))
        for v in inner) else 0.0
    return values, moves if moves > max(floor, 1.01 * flicker) else 0.0, 1.01 * flicker, digit


def _runs_on(column: np.ndarray, parts: list, values: np.ndarray, apart: float) -> bool:
    """Whether the column drifts on from one part to the next as it does inside one."""
    ends = []
    for v in (column[p][np.isfinite(column[p])] for p in parts):
        k = 3 if len(v) >= 9 else 1
        ends.append((np.median(v[:k]), np.median(v[-k:])) if len(v) else (np.nan, np.nan))
    first, last = np.array(ends).T
    step = np.abs(np.diff(values))
    differ = step > apart
    return bool(differ.any()
                and np.median(np.abs(first[1:] - last[:-1])[differ] / step[differ]) < 0.35
                and np.median(step[differ]) <= 2 * np.nanmedian(np.abs(last - first)))


def _clock(table: Table, name: str) -> bool:
    """A time or a date, by its unit, name or words, that runs one way."""
    if name in table.text:
        return all(re.search(r"\b(\d\d?:\d\d|\d{4}([-/.])\d\d?\2\d\d?|\d\d?([-/.])\d\d?\3\d{4})\b", word)
                   for word in table.text[name] if word)
    unit = _steps.canonical(table.units[name])
    step = np.diff(table.columns[name][np.isfinite(table.columns[name])])
    return bool((unit in ("s", "ms", "min", "h")
                 or not unit and re.search("time|stamp|date", name.lower()))
                and (np.all(step >= 0) or np.all(step <= 0)))


def _follows(table: Table, name: str, x: str) -> bool:
    """Whether the column is a second reading of x: a straight line against it, point by point, with
    a value in half of the rows and in eight at least."""
    if name in table.text:
        return False
    both = np.isfinite(table.columns[name]) & np.isfinite(table.columns[x])
    a, b = table.columns[name][both], table.columns[x][both]
    if len(a) < max(8, len(both) / 2) or not _spread(a) or not _spread(b):
        return False
    a, b = (a - np.median(a)) / _spread(a), (b - np.median(b)) / _spread(b)
    return any(np.percentile(np.abs(d - np.median(d)), 90) <= 0.05 for d in (a - b, a + b))


def _difference(table: Table, name: str, x: str, others: list, parts: list,
                values: np.ndarray) -> float:
    """The largest difference of the column between two parts that measure the same x (half of the
    shorter range or more) and that no taken column (``others``: T, B) tells apart already. A
    taken column of the same unit tells what it resolves, another one 5 %."""
    low, high = np.array([(np.nanmin(table.columns[x][p]), np.nanmax(table.columns[x][p]))
                          for p in parts]).T
    told = []
    for other in others:
        value, moves, flicker, _ = _measure(table, other, parts)
        same = name in table.columns and (_steps.canonical(table.units[name])
                                          == _steps.canonical(table.units[other]))
        told.append((value, max(_floor(table, other), flicker, 0.5 * moves), 0.0 if same else 0.05))
    largest = 0.0
    for i in range(len(parts)):
        need = 0.5 * np.minimum(high - low, high[i] - low[i])
        pair = (need > 0) & (np.minimum(high, high[i]) - np.maximum(low, low[i]) >= need)
        for value, least, share in told:
            pair &= ~(np.abs(value - value[i]) > max(least, share * abs(value[i])))
        largest = max(largest, np.nanmax(np.abs(values - values[i])[pair], initial=0.0))
    return float(largest)


def _judge(table: Table, name: str, x: str, others: list, parts: list, flies: bool):
    """("ask", "warn" or "", the axis, how clear it is) for a column over ``parts``: the sweeps if
    x ``flies`` back, else its branches."""
    values, moves, flicker, digit = _measure(table, name, parts)
    words = name in table.text
    floor = 0.0 if words else _floor(table, name)
    axis = _Axis(name, parts, values, max(floor, flicker, 0.5 * moves))
    clock = _clock(table, name)
    step = np.diff(_numbers(table, name))                          # of points, scans or repeats
    counter = words or not table.units[name] and np.isin(step[np.isfinite(step)], (0, 1)).all()
    if moves and (clock or words or counter and np.nanmedian(step) == 1) or clock and not flies:
        return "", axis, 0.0
    d = _difference(table, name, x, others, parts, values)
    percent = not words and _steps.canonical(table.units[name]) not in _NO_PERCENT
    large = d > 0.05 * np.nanmedian(np.abs(values))
    # a drift goes on from sweep to sweep; without sweeps, it has no lasting change beyond digits
    runs = bool(moves) and (
        _runs_on(table.columns[name], parts, values, axis.apart) if flies else
        len(_stretches(table.columns[name], np.arange(len(table)), max(floor, 3 * digit))) == 1)
    never = (not flies or clock or runs or counter and not words
             or re.search("helium|level", name.lower()))
    clear = d / max(moves, flicker, floor, 1e-300)
    if moves:
        ask = d > 3 * moves
        warn = d > moves and (large or not runs and (d > 3 * moves or not percent))
    else:
        ask = d > max(floor, flicker, 1.01 * digit if digit < 1 else 0.0)
        slips = not flies and any(len(np.unique(_numbers(table, name)[p])) > 1 for p in parts)
        warn = d > max(floor, 3 * digit if slips else 3 * flicker)
    return ("ask" if ask and (large or not percent) and not never else
            "warn" if warn or ask and flies and not (moves and percent) else ""), axis, clear


def _geometry(table: Table, name: str) -> bool:
    """In a map against |Q| that the recipe takes: what says where a point was measured."""
    if _steps.canonical(table.units[name]) in ("deg", "rad", "1/angstrom"):
        return True
    detector, values = table.pixels.get("detector"), table.columns[name]
    if detector is None:
        return False
    order = np.lexsort((values, detector))
    return bool(np.all((np.diff(values[order]) == 0) | (np.diff(detector[order]) != 0)))


def _explained(table: Table, name: str, q: np.ndarray) -> bool:
    """In a map against |Q| that the recipe takes, whether the column is no second axis: it says
    where a point was measured, numbers the spectra, or is given by |Q| (one value wherever |Q|
    is the same). A temperature or a field is never explained by |Q|."""
    rows = _clusters(q, lambda first: 0.01 * abs(first))
    if name in table.text:
        return all(len({table.text[name][i] for i in r}) == 1 for r in rows)
    unit, column = _steps.canonical(table.units[name]), table.columns[name]
    if unit == "K" or unit in _steps.TESLA:
        return False
    levels = np.unique(column[np.isfinite(column)])
    if _geometry(table, name):
        return True
    if not unit and len(levels) > 1 and np.all(np.diff(levels) == 1):             # a counter
        middle = np.sort([np.median(q[column == v]) for v in levels])
        if np.all(np.diff(middle) > 1e-3 * np.abs(middle[:-1])):
            return True
    found = [column[r][np.isfinite(column[r])] for r in rows]
    return all(_spread(v) <= 0.01 * abs(np.median(v)) + _floor(table, name)
               for v in found if len(v))


def _axes(table: Table, kind: str, columns: dict, left_out: set):
    """(x, the columns to ask about, those to warn about, the likeliest first)."""
    taken = {columns[a] for a in (*_PER_POINT[kind], "sigma", *_X[kind]) if a in columns}
    warned = None, [], []
    for argument in _X[kind]:
        if (x := columns.get(argument)) not in table.columns:
            continue
        values = table.columns[x][np.isfinite(table.columns[x])]
        # a temperature that is held wobbles: it is the x of a curve if it changes by more
        narrow = 0.02 if argument == "T" else 1e-3
        if not len(values) or _spread(values) <= (narrow * abs(np.median(values))
                                                  + _floor(table, x)):
            continue
        ask, warn = [], []
        for name in table.meta.get("_second", []):                        # the reader knows them
            if name in table.columns and name not in taken | left_out:
                column = table.columns[name]
                levels = np.unique(column[np.isfinite(column)])
                if len(levels) > 1 and not ("_Q" in columns and _geometry(table, name)):
                    ask.append(_Axis(name, [np.flatnonzero(column == v) for v in levels], levels,
                                     0.0))
        others = [columns[a] for a in _X[kind]
                  if columns.get(a) in table.columns and columns[a] != x]
        parts = _sweeps(table.columns[x])
        if not (flies := len(parts) > 1):
            parts = [p for p in _branches(table.columns[x], parts[0]) if len(p) >= 3]
        names = [*table.columns, *table.text]
        if table.format == "quantum-design" or len(_MULTIVU & set(names)) > 1:
            names = [n for n in names if n in _SET_IN_MULTIVU]
        for name in names if len(parts) > 1 else []:
            if (name in taken | left_out | {axis.name for axis in ask}
                    or name in table.columns and _steps._holds_errors(table, name)
                    or _follows(table, name, x)
                    or "_Q" in columns and _explained(table, name, table.columns[columns["_Q"]])):
                continue
            outcome, axis, clear = _judge(table, name, x, others, parts, flies)
            if outcome == "ask":
                ask.append(axis)
            elif outcome:
                still = all(len(np.unique(_numbers(table, name)[p])) == 1 for p in parts)
                if not (flies or still or name in table.text):      # what curve= can take
                    least = max(_floor(table, name), _measure(table, name, parts)[2])
                    cut = _stretches(table.columns[name], np.arange(len(table)), least)
                    value, moves, *_ = _measure(table, name, cut)
                    apart = max(least, 0.5 * moves)
                    if len(_levels(stretched := _Axis(name, cut, value, apart))[0]) > 1:
                        axis = stretched
                warn.append((name in table.text, -clear, len(warn), axis))
        warn = [axis for *_, axis in sorted(warn, key=lambda w: w[:3])]
        if ask:
            return x, ask, warn
        if warn and not warned[2]:
            warned = x, [], warn
    return warned


def _levels(axis: _Axis):
    """(the parts of each curve, its value, the value in as many digits as tell it apart)."""
    groups = _clusters(axis.values, lambda first: axis.apart)
    levels = np.array([np.sort(axis.values[g])[len(g) // 2] for g in groups])
    short = [f"{v:g}" for v in levels]
    close = 0.1 * np.diff(levels).min(initial=np.inf)
    return groups, levels, short if np.all(np.abs(np.array(short, float) - levels) <= close) else [
        repr(float(v)) for v in levels]


def _also_held(table: Table, x: str, axis: _Axis, group, level: float,
               value: float, gap: float) -> list[float]:
    """Other values than ``value`` that the column holds for three rows or more in the parts of one
    curve, by more than 0.2 of the ``gap`` to the next one. In a part with several values one must
    begin where x turns or jumps: a drift or a switch within a sweep is no second curve."""
    out, flies = [], len(_sweeps(table.columns[x])) > 1
    for part in (axis.parts[i] for i in group):
        part = part[np.isfinite(table.columns[x][part])]
        step = np.diff(table.columns[x][part])
        turns = (step * np.median(step) < 0) | (np.abs(step) > 3 * np.median(np.abs(step)))
        held = _stretches(table.columns[axis.name], part, 0.2 * gap)
        cuts = np.searchsorted(part, [p[0] for p in held[1:]])
        if (flies and any(turns[max(c - 3, 0):c + 2].any() for c in cuts) if len(cuts) else
                abs(level - value) > 0.2 * gap):
            medians = [float(np.median(table.columns[axis.name][p])) for p in held if len(p) >= 3]
            out += [m for m in medians if abs(m - value) > 0.2 * gap]
    return out


def one_curve(table: Table, kind: str, columns: dict, options: dict, answers: list,
              ignored: list) -> Table:
    """``table`` if it is or may be one curve for ``kind`` (then with a note), else the curve that
    ``answers`` pick (one value for each further axis; each is taken from the list), else
    ValueError with the question.
    columns : {argument: column} of the recipe; ignored : the columns of ``ignore``."""
    if kind not in _X or _PER_POINT[kind][0] not in columns:
        return table          # without its data column the recipe is refused for that, later
    pooled = {s.removeprefix("range:") for v in options.values()        # "range:Q": all of it
              for s in (v if isinstance(v, list) else [v])
              if isinstance(s, str) and s.startswith("range:")}
    picked = []
    while answers != ["together"]:
        x, ask, warn = _axes(table, kind, columns, set(ignored) | pooled)
        if not (found := ask or warn):
            break
        name, parts, _, apart = found[0]
        groups, levels, said = _levels(found[0])
        words = list(dict.fromkeys(table.text.get(name, [])))
        unit = "" if words else f" {_steps.canonical(table.units[name])}".rstrip()
        what = (f"{len(words)} values ({', '.join(map(repr, words[:8]))})" if words else
                f"{len(levels)} values from {said[0]} to {said[-1]}{unit}")
        before = "".join(f"{v}," for v in picked)
        if not ask and not answers:
            if not any(t.startswith(SEVERAL) for t in table.meta.get("_tell", [])):
                more = [repr(a.name) if a.name in table.text else
                        f"{a.name!r} ({np.nanmin(a.values):g} to {np.nanmax(a.values):g}"
                        f" {_steps.canonical(table.units[a.name])}".rstrip() + ")"
                        for a in warn[1:3]]
                both = [f"If they belong together, say so (curve={before}together), and this "
                        "warning ends"]
                if not words:
                    both.append(f"To take one, give its value of {name!r} (curve={before}{said[0]})")
                if len(_sweeps(table.columns[x])) > 1:
                    both.reverse()
                _steps._tell(table, (
                    f"{SEVERAL} Rows at the same {x!r} differ in {name!r} ({what})"
                    f"{''.join(f', {m}' for m in more)}, and all {len(table)} rows are read as one "
                    f"curve. {'. '.join(both)}"))
            break
        also = f" (also changing: {', '.join(repr(a.name) for a in ask[1:4])})" if ask[1:] else ""
        head = (f"column {name!r} has {what}, each with its own sweep of {x!r}{also}: this is a "
                f"table of several curves, and {kind} takes one")
        ways = ("Leave out a column that says nothing about the sample, such as a direction, range "
                f"or status code (ignore={name}), or read all rows as one curve, as repeats of a "
                f"measurement are (curve={before}together)")
        others = [*offer("curve", {f"{before}together": "all rows are one curve, as repeats are"}),
                  *offer("ignore", {name: "this column says nothing about the sample"})]
        if words:
            raise Question(f"{head}. Give a file of one of them (curve= takes numbers, not "
                           f"words). {ways}", others)
        if not answers:
            choices = {f"{before}{v}": f"{name} = {v}{unit}" for v in said[:50]}
            raise Question(f"{head}. Take one by its value of {name!r} "
                           f"(curve={before}{said[0]}). {ways}", offer("curve", choices) + others)
        word = answers[0]
        try:
            value = float(word)
        except ValueError:
            raise ValueError(f"curve={word}: give a value of the column {name!r} ({what}). "
                             f"{ways}") from None
        order = np.argsort(np.abs(levels - value), kind="stable")
        near, off = order[0], abs(levels[order[0]] - value)
        gap = np.abs(np.delete(levels, near) - levels[near]).min(initial=np.inf)
        if not off <= max(apart, min(0.01 * abs(levels[near]) + 1e-12, 0.25 * gap)):
            nearest = ", ".join(said[i] for i in np.sort(order[:4]))
            raise ValueError(f"curve={before}{word}: {name!r} has no value {value:g}{unit}; it has "
                             f"{what}, the nearest {nearest}. {ways}")
        picked.append(answers.pop(0))
        label = np.full(len(table), -1)
        for i, part in enumerate(parts):
            label[part] = i in groups[near]
        # a row of no part (no x, no reading) goes with the part before it, the first with the next
        known = np.flatnonzero(label >= 0)
        label = label[known[np.maximum(np.searchsorted(known, np.arange(len(table)),
                                                      side="right") - 1, 0)]]
        also = _also_held(table, x, found[0], groups[near], levels[near], value, gap)
        n = len(table)
        table = _steps.copy_table(table)
        _steps.keep_rows(table, label == 1)
        _steps._tell(table, f"curve: {name} = {said[near]}{unit} taken of {len(levels)} curves "
                            f"({len(table)} of {n} rows)")
        if also:
            held = " to ".join(f"{v:g}" for v in sorted({min(also), max(also)}))
            _steps._tell(table, f"{SEVERAL} The rows taken for {name} = {said[near]}{unit} also "
                                f"hold {held}{unit}: {x!r} does not start again between the "
                                "curves or has a wrong value. Give a file of one curve")
    return table
