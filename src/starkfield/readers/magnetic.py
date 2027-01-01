# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-FileCopyrightText: 2006-2024 Stefan Stoll and other contributors
# SPDX-License-Identifier: GPL-3.0-only AND MIT
"""Magnetometers, calorimeters and EPR spectrometers.

``quantum-design``  .dat files of MultiVu: MPMS, MPMS3, PPMS VSM, ACMS and the heat-capacity option
``bruker-bes3t``    Bruker BES3T: .DSC (description) with .DTA (data), from Elexsys and EMX
``bruker-esp``      Bruker ESP and WinEPR: .par with .spc

Values are those of the file: field in Oe or G, moments in emu, spectrometer intensities without
any scaling by gain, power or number of scans.

The Quantum Design files have no published specification; the reader follows their [Header] and
[Data] layout, tested on public MPMS (RSO), MPMS3, ACMS and heat-capacity files. PPMS VSM files have
the same layout; the reader has not been tested on one.

The Bruker readers are ported from eprload_BrukerBES3T.m and eprload_BrukerESP.m of EasySpin
(https://github.com/StollLab/EasySpin), Copyright (c) 2006-2024 Stefan Stoll and other
contributors, MIT licence (full notice in THIRD_PARTY_NOTICES.md). EasySpin cites Bruker's BES3T
description.

Tested on public files: BES3T 1-D and 2-D and WinEPR .par/.spc 1-D, against the text exports
published with them. Not tested on a real file:
big-endian integer files of ESP machines, ESP 2-D, nonlinear BES3T axes (.XGF, .YGF).
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np

from . import Table, reader
from ._util import note_unended
from .text import decode, read_text, unique_columns

_POINTS = 20_000_000          # most data points of one EPR file
_PARAMETERS = 20_000_000      # largest parameter file, bytes


def _number(word: str) -> float | None:
    try:
        return float(word)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------- Quantum Design

_UNIT = re.compile(r"^(?P<name>.*?)\s*\((?P<unit>[^()]*)\)$")     # "Samp HC (J/mole-K)"
_KEY = re.compile(r"^([A-Z][A-Z0-9_]+)(:.*)?$")                  # "MASS:Sample Mass (mg)"
_CLASSIC = ("NAME", "WEIGHT", "AREA", "LENGTH", "SHAPE", "COMMENT", "SEQUENCE FILE",
            "BACKGROUND DATA FILE")                             # "INFO, WEIGHT, 13.310"


def _is_qd(head: bytes) -> bool:
    text = decode(head).lstrip("\ufeff")
    return bool(re.match(r"(?:\s*;.*\n)*\s*\[Header\]", text)) and any(
        word in text for word in ("BYAPP", "FILEOPENTIME", "[Data]"))


def _header_line(words: list[str], meta: dict) -> None:
    key = words[0].upper()
    if key in ("TITLE", "BYAPP", "FILEOPENTIME"):
        meta[key] = ", ".join(w for w in words[1:] if w)
        return
    if key != "INFO" or not any(words[1:]):
        return
    rest = words[1:]
    meta.setdefault("INFO", []).append(",".join(rest).rstrip(","))
    name = value = ""
    if rest[0].rstrip(":") in _CLASSIC:                                  # key first
        name, value = rest[0].rstrip(":"), ",".join(rest[1:]).rstrip(",")
    elif len(rest) >= 2 and (match := _KEY.match(rest[-1])):             # value first
        name, value = match[1], ",".join(rest[:-1])
    elif len(rest) == 1 and ":" in rest[0]:
        name, _, value = rest[0].partition(":")
    value = value.strip()
    if name and value:
        number = _number(value)
        meta[name.strip()] = value if number is None else number


def _qd_table(names: list[str], rows: list, meta: dict, name: str) -> Table:
    """The table of one [Data] section; ``rows`` are [(line number, words)]."""
    n = len(names)
    comment = next((i for i, c in enumerate(names) if c.startswith("Comment")), None)
    stamps = {i for i, c in enumerate(names) if c.startswith("Time Stamp") or c == "Time"} | {comment}
    data, comments, beside = [], [], []
    for number, words in rows:
        note = comment is not None and len(words) > comment and words[comment]
        if note and all(_number(w) is None for i, w in enumerate(words) if i not in stamps):
            text = ", ".join(w for i, w in enumerate(words) if w and i not in stamps - {comment})
            comments.append(f"line {number}: {text}")
            continue
        if len(words) < n or any(words[n:]):
            raise ValueError(f"{name}, line {number}: {len(words)} entries for {n} columns "
                             "(a truncated file?)")
        values = []
        for i, word in enumerate(words[:n]):
            value = np.nan if not word or i == comment else _number(word)
            if value is None:
                raise ValueError(f"{name}, line {number}: {names[i]!r} is {word!r}, not a number")
            values.append(value)
        data.append(values)
        beside.append(words[comment] if comment is not None else "")
    if not data:
        raise ValueError(f"{name}: a [Data] section without data")
    keep = [i for i in range(n) if i != comment]
    pairs = [(m["name"], m["unit"]) if (m := _UNIT.match(names[i])) and m["name"] else (names[i], "")
             for i in keep]
    array = np.array(data)[:, keep]
    columns, units = unique_columns([p[0] for p in pairs], array.T, [p[1] for p in pairs])
    notes, text = [], {}
    if comments:
        meta = {**meta, "comments": comments}
        notes.append(f"{len(comments)} comment rows hold no data: see meta['comments']")
    if any(beside):
        text = {names[comment].removesuffix("()").strip(): beside}
        notes.append(f"{sum(map(bool, beside))} data rows carry a comment: see .text")
    return Table(columns, units, meta, text=text, notes=notes)


@reader("quantum-design", title="Quantum Design MultiVu (.dat)", extensions=(".dat",),
        sniff=_is_qd)
def read_quantum_design(path: str | Path) -> list[Table]:
    """One table for each [Data] section; blank cells are nan.

    ``meta`` holds TITLE, BYAPP, the INFO lines (``meta["INFO"]``, and by key: sample mass, molar
    mass ...) as the file writes them, and the comment rows; comments that stand on data rows are
    in ``text["Comment"]``. MultiVu does not write the unit of
    every INFO value: check mass and molar mass before using them.
    """
    path = Path(path)
    sections: list[tuple[dict, list[str], list]] = []
    meta: dict = {}
    state = ""
    text = read_text(path)
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        if line.startswith("["):
            if line.startswith("[Header]"):
                state, meta = "header", {}
                continue
            if line.startswith("[Data]") and state == "header":
                state = "names"
                continue
        if line.startswith(";"):
            continue
        try:
            words = [w.strip() for w in next(csv.reader([line], skipinitialspace=True))]
        except csv.Error as error:
            raise ValueError(f"{path.name}, line {number}: {error}") from None
        if state == "header":
            _header_line(words, meta)
        elif state == "names":
            while words and not words[-1]:
                words.pop()
            sections.append((meta, words, []))
            state = "data"
        elif state == "data":
            sections[-1][2].append((number, words))
    if not sections:
        raise ValueError(f"{path.name}: no [Header] and [Data] with column names")
    tables = [_qd_table(names, rows, meta, path.name) for meta, names, rows in sections]
    if len(tables) > 1:
        for i, table in enumerate(tables, 1):
            table.label = f"data {i}"
    note_unended(text, tables)
    return tables


# ---------------------------------------------------------------- Bruker EPR

def _sibling(path: Path, ending: str) -> Path:
    """The file of the same name with another extension, in either case; that of ``path`` first."""
    cases = (str.lower, str.upper) if path.suffix.islower() else (str.upper, str.lower)
    for suffix in (case(ending) for case in cases):
        if (other := path.with_suffix(suffix)).is_file():
            return other
    raise ValueError(f"{path.name}: the file {path.stem}{ending.upper()} that belongs to it is "
                     "missing")


def _integer(keys: dict, key: str, default: int | None = None) -> int:
    value = _number(keys[key].split()[0]) if keys.get(key) else default
    if value is None or not 1 <= value <= _POINTS or value != int(value):
        raise ValueError(f"{key} = {keys.get(key)!r} is not a number of points")
    return int(value)


def _real(keys: dict, key: str) -> float:
    words = keys.get(key, "").split()
    value = _number(words[0]) if words else None
    if value is None or not np.isfinite(value):
        raise ValueError(f"{key} = {keys.get(key)!r} is not a number")
    return value


def _binary(path: Path, dtype: np.dtype, count: int) -> np.ndarray:
    """Exactly ``count`` numbers; the size of the file must agree."""
    size = path.stat().st_size
    if count > 2 * _POINTS or size != count * dtype.itemsize:
        raise ValueError(f"{path.name} has {size} bytes; its parameter file states {count} numbers "
                         f"of {dtype.itemsize} bytes")
    with np.errstate(invalid="ignore"):                 # a signalling nan of a damaged file
        data = np.fromfile(path, dtype, count).astype(float)
    if len(data) != count:
        raise ValueError(f"{path.name} changed while it was read; read it again when it is complete")
    return data


def _long_table(axes: list, signals: list, meta: dict) -> Table:
    """axes [(name, unit, values)], the first fastest; signals [(name, unit, flat values)]."""
    grids = np.meshgrid(*(a[2] for a in reversed(axes)), indexing="ij")[::-1]
    entries = [(n, u, g.ravel()) for (n, u, _), g in zip(axes, grids)] + signals
    names, units, values = zip(*entries)
    columns, units = unique_columns(names, values, units)
    if len(axes) > 1:
        meta = {**meta, "_second": list(columns)[:len(axes)]}        # the axes: see _curves
    return Table(columns, units, meta)


def _read_dsc(path: Path) -> dict[str, str]:
    """Keys of the descriptor and the standard parameter layers."""
    text = read_text(path, _PARAMETERS)
    text = re.sub(r"\\(\r\n|\n|\r)", "\0", text)               # continued lines
    keys: dict[str, str] = {}
    for line in re.split(r"\r\n|\n|\r", text):
        line = line.replace("\0", "").strip()
        if line.startswith(("#DSL", "#MHL")):                      # device settings, history
            break
        if not line or not line[0].isalpha():
            continue
        key, *value = line.split(None, 1)
        value = value[0].strip() if value else ""
        keys[key] = value[1:-1] if len(value) > 1 and value[0] == value[-1] == "'" else value
    return keys


_BES3T_TYPES = {"C": "i1", "S": "i2", "I": "i4", "F": "f4", "D": "f8"}


def _bes3t_axis(path: Path, keys: dict, a: str, n: int, order: str) -> tuple[str, str, np.ndarray]:
    kind = keys.get(f"{a}TYP", "IDX")
    if kind == "IGD":                                          # nonlinear axis in its own file
        code = keys.get(f"{a}FMT", "D")
        if code not in _BES3T_TYPES:
            raise ValueError(f"{a}FMT = {code} is not known")
        values = _binary(_sibling(path, f".{a}GF"), np.dtype(order + _BES3T_TYPES[code]), n)
    elif kind == "IDX":
        width = _real(keys, f"{a}WID")
        if n > 1 and width == 0:
            raise ValueError(f"the {a} axis has zero width")
        values = _real(keys, f"{a}MIN") + np.linspace(0.0, width, n)
    else:
        raise ValueError(f"{a}TYP = {kind} is not supported")
    return keys.get(f"{a}NAM") or a, keys.get(f"{a}UNI", ""), values


@reader("bruker-bes3t", title="Bruker BES3T (.DSC and .DTA)", extensions=(".dsc", ".dta"),
        sniff=lambda head: b"#DESC" in head[:4000])
def read_bes3t(path: str | Path) -> list[Table]:
    """One table: the axis (field in G, time ...), for 2-D data the second axis, and the signal,
    with "real" and "imag" parts for complex data. ``meta`` holds the keys of the #DESC and #SPL
    layers, ``frequency_GHz`` (MWFQ) and ``temperature_K`` (STMP) if the file states them.
    """
    path = Path(path)
    dsc = path if path.suffix.lower() == ".dsc" else _sibling(path, ".dsc")
    dta = _sibling(dsc, ".dta")
    keys = _read_dsc(dsc)
    try:
        order = {"BIG": ">", "LIT": "<"}[keys.get("BSEQ", "BIG")]
        kinds = keys.get("IKKF", "REAL").split(",")
        formats = keys["IRFMT"].split(",")
        if set(kinds) - {"REAL", "CPLX"} or len(formats) != len(kinds) or len(set(formats)) != 1:
            raise ValueError(f"IKKF = {keys.get('IKKF')} with IRFMT = {keys['IRFMT']}")
        if keys.get("IIFMT") and set(keys["IIFMT"].split(",")) != {formats[0]}:
            raise ValueError("different number formats of real and imaginary part")
        dtype = np.dtype(order + _BES3T_TYPES[formats[0]])
        nx, ny = _integer(keys, "XPTS"), _integer(keys, "YPTS", 1)
        if _integer(keys, "ZPTS", 1) > 1:
            raise ValueError("three-dimensional data are not supported")
        if nx * ny > _POINTS:
            raise ValueError(f"{nx} x {ny} points are too many")
        parts = [(i, part) for i, kind in enumerate(kinds)
                 for part in (("real", "imag") if kind == "CPLX" else ("",))]
        data = _binary(dta, dtype, nx * ny * len(parts)).reshape(nx * ny, len(parts))
        axes = [_bes3t_axis(dsc, keys, "X", nx, order)]
        if ny > 1:
            axes.append(_bes3t_axis(dsc, keys, "Y", ny, order))
        names = keys.get("IRNAM", "").split(",")
        units = keys.get("IRUNI", "").split(",")
        signals = []
        for column, (i, part) in enumerate(parts):
            name = (names[i] if i < len(names) else "").strip(" '") or "Intensity"
            name += f" {i + 1}" if len(kinds) > 1 else ""
            unit = (units[i] if i < len(units) else "").strip(" '")
            value = data[:, column]
            tag = "II" if part == "imag" else "IR"             # value = offset + slope * stored
            for suffix, apply in (("TSP", np.multiply), ("TOF", np.add)):
                if keys.get(tag + suffix):
                    value = apply(value, float(keys[tag + suffix].split(",")[i]))
            signals.append((f"{name} {part}".strip(), unit, value))
    except (KeyError, IndexError) as error:
        raise ValueError(f"{dsc.name}: missing or unknown entry {error}") from None
    except ValueError as error:
        raise ValueError(f"{dsc.name}: {error}") from None
    meta: dict = dict(keys)
    if (frequency := _number(keys.get("MWFQ", ""))) is not None:
        meta["frequency_GHz"] = frequency / 1e9
    if (temperature := _number((keys.get("STMP", "").split() or [""])[0])) is not None:
        meta["temperature_K"] = temperature
    tables = [_long_table(axes, signals, meta)]
    if "BSEQ" not in keys:
        tables[0].notes.append(f"{dsc.name} does not state the byte order (BSEQ): big-endian is "
                               "taken")
    note_unended(read_text(dsc, _PARAMETERS), tables)
    return tables


def _read_par(path: Path) -> dict[str, str]:
    keys: dict[str, str] = {}
    last = ""
    for line in re.split(r"\r\n|\n|\r", read_text(path, _PARAMETERS)):
        words = line.split(None, 1)
        if not words:
            continue
        if not words[0][0].isalpha():
            if last and line[0].isspace() and words[0][0] in "0123456789+-.":   # continued value
                keys[last] = f"{keys[last]} {line.strip()}"
            else:
                last = ""
            continue
        last = words[0]
        keys[last] = words[1].strip().strip("'") if len(words) > 1 else ""
    return keys


def _esp_axes(keys: dict, nx: int, ny: int) -> list[tuple[str, str, np.ndarray]]:
    experiment = keys.get("JEX", "field-sweep")
    field = experiment == "field-sweep"
    name = "Field" if field else experiment
    unit = keys.get("XXUN") or (keys.get("JUN") or "G" if field else "")

    def have(*wanted):
        return all(keys.get(k) for k in wanted)

    if experiment == "Time-Sweep":
        step = _real(keys, "RCT") / 1000.0                       # RCT is in ms
        first = ("Time", "s", step * np.arange(nx))
    elif experiment != "ENDOR" and ny > 1 and have("XXWI", "XYWI"):
        low = (_real(keys, "XXLB") if have("XXLB") else _real(keys, "GST") if have("GST")
               else _real(keys, "HCF") - _real(keys, "HSW") / 2 if have("HCF", "HSW") else 0.0)
        first = (name, unit, low + np.linspace(0.0, _real(keys, "XXWI"), nx))
    elif have("GST", "GSI"):
        first = (name, unit, _real(keys, "GST") + np.linspace(0.0, _real(keys, "GSI"), nx))
    elif have("HCF", "HSW"):
        half = _real(keys, "HSW") / 2
        first = (name, unit, _real(keys, "HCF") + np.linspace(-half, half, nx))
    else:
        raise ValueError("the range of the x axis (GST and GSI, or HCF and HSW) is missing")
    if ny == 1:
        return [first]
    low = _real(keys, "XYLB") if have("XYLB") else 0.0
    return [first, (keys.get("JEY") or "Y", keys.get("XYUN", ""),
                    low + np.linspace(0.0, _real(keys, "XYWI"), ny))]


def _esp_disagreements(keys: dict, data: np.ndarray, nx: int) -> list[str]:
    """A .par file states some things twice: the least and the largest stored number (MIN, MAX)
    and the field sweep (GST and GSI, or HCF and HSW)."""
    notes = []
    low, high = (_number(keys.get(k)) for k in ("MIN", "MAX"))
    if low is not None and high is not None and not np.allclose(
            [data.min(), data.max()], [low, high], rtol=0, atol=1e-5 * abs(high - low) + 1e-6):
        notes.append(f"the parameter file gives MIN = {low:g} and MAX = {high:g}, the data run "
                     f"from {data.min():g} to {data.max():g}: one of the two files is damaged, or "
                     "they do not belong together")
    start, width, centre, sweep = (_number(keys.get(k)) for k in ("GST", "GSI", "HCF", "HSW"))
    if None not in (start, width, centre, sweep) and keys.get("JEX", "field-sweep") == "field-sweep"\
            and max(abs(start + width / 2 - centre), abs(width - sweep)) > 2 * abs(width) / nx:
        notes.append(f"the field sweep is given twice and the two differ: {start:g} + {width:g} "
                     f"(GST, GSI) is taken, the centre and width are {centre:g} and {sweep:g} "
                     "(HCF, HSW)")
    return notes


@reader("bruker-esp", title="Bruker ESP and WinEPR (.par and .spc)", extensions=(".par", ".spc"))
def read_esp(path: str | Path) -> list[Table]:
    """One table: field (or time, frequency) and intensity, for 2-D data the second axis. Files of
    WinEPR ("DOS") hold 4-byte reals, those of ESP machines big-endian 4-byte integers. ``meta``
    holds the parameters, ``frequency_GHz`` (MF) and ``temperature_K`` (TE) if the file has them.
    """
    path = Path(path)
    par = path if path.suffix.lower() == ".par" else _sibling(path, ".par")
    spc = _sibling(par, ".spc")
    keys = _read_par(par)
    try:
        if not any(k in keys for k in ("ANZ", "RES", "XPLS", "SSX")):
            raise ValueError("no number of points (ANZ, RES, XPLS or SSX)")
        flags = int(_real(keys, "JSS")) if keys.get("JSS") else 0
        is_complex, two = bool(flags & 16), bool(flags & 4096)
        half = 2 if is_complex else 1
        nx = ny = 1
        if two and keys.get("SSX"):
            nx = _integer(keys, "SSX") // half
        if two and keys.get("SSY"):
            ny = _integer(keys, "SSY")
        if not two and keys.get("ANZ"):
            nx = _integer(keys, "ANZ") // half
        for key in ("RES", "XPLS"):
            if keys.get(key):
                nx = _integer(keys, key)
        if two and keys.get("REY"):
            ny = _integer(keys, "REY")
        if nx < 2 or nx * ny > _POINTS:
            raise ValueError(f"{nx} x {ny} points")
        dtype = np.dtype("<f4" if "DOS" in keys else ">i4")
        data = _binary(spc, dtype, nx * ny * half).reshape(nx * ny, half)
        axes = _esp_axes(keys, nx, ny)
    except ValueError as error:
        raise ValueError(f"{par.name}: {error}") from None
    signals = [(f"Intensity {part}".strip(), "", data[:, i])
               for i, part in enumerate(("real", "imag") if is_complex else ("",))]
    meta: dict = dict(keys)
    for key, name in (("MF", "frequency_GHz"), ("TE", "temperature_K")):
        if (value := _number(keys.get(key, ""))) is not None and value > 0:
            meta[name] = value
    tables = [_long_table(axes, signals, meta)]
    tables[0].notes += _esp_disagreements(keys, data, nx)
    note_unended(read_text(par, _PARAMETERS), tables)
    return tables
