# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Readers of optical spectrometer files.

JCAMP-DX (``jcamp``), Galactic/Thermo SPC (``spc``), Princeton Instruments SPE (``princeton-spe``),
Bruker OPUS (``opus``), and the text exports of Andor (``andor``), Ocean Optics (``ocean``) and
Horiba LabSpec (``labspec``). Columns and units are those of the file; a unit is "" where the file
states none. A wavelength unit is "nm"; none of these formats states air or vacuum, and the notes of
a table with wavelengths say so.
"""
from __future__ import annotations

import re
import struct
import xml.etree.ElementTree as ElementTree
import xml.parsers.expat
from pathlib import Path

import numpy as np

from . import Table, reader
from ._util import (
    check_points,
    check_tables,
    keep,
    note_unended,
    number,
    only_value_error,
    read_bytes,
    read_text,
)

# ----------------------------------------------------------------------------- JCAMP-DX

_ASDF = re.compile(r"""
    (?P<affn>[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]\d{1,3})?) |
    (?P<sqz>[@A-Ia-i](?:\d+)?(?:\.\d*)?) |
    (?P<dif>[%J-Rj-r](?:\d+)?(?:\.\d*)?) |
    (?P<dup>[S-Zs](?:\d+)?) |
    (?P<gap>\?) |
    (?P<sep>[\s,;]+) |
    (?P<bad>.)
""", re.VERBOSE)
_PSEUDO = {c: s * d for chars, s, first in (("@ABCDEFGHI", 1, 0), ("abcdefghi", -1, 1),
                                            ("%JKLMNOPQR", 1, 0), ("jklmnopqr", -1, 1),
                                            ("STUVWXYZs", 1, 1))
           for d, c in enumerate(chars, first)}
_XNAMES = {"1/CM": ("wavenumber", "cm^-1"), "CM-1": ("wavenumber", "cm^-1"),
           "NANOMETERS": ("wavelength", "nm"), "NM": ("wavelength", "nm"),
           "MICROMETERS": ("wavelength", "um"), "SECONDS": ("time", "s")}


def _is_jcamp(head: bytes) -> bool:
    text = head.decode("latin-1").lstrip("\xef\xbb\xbf \t\r\n")
    while text.startswith("$$"):
        text = text.partition("\n")[2].lstrip()
    return re.match(r"##\s*TITLE\s*=", text, re.I) is not None


def _pseudo(token: str) -> float:
    """Value of an SQZ, DIF or DUP token: its first letter stands for sign and leading digit."""
    lead = _PSEUDO[token[0]]
    text = f"{abs(lead)}{token[1:]}"
    return float(text) * (-1 if lead < 0 else 1)


def _decode_xydata(path, lines: list[str], npoints: int):
    """Ordinates of an (X++(Y..Y)) table in any ASDF form (McDonald and Wilks, section 5), with the
    abscissa check point and the position of the first ordinate of every line."""
    values: list[float] = []
    checks: list[tuple[float, int]] = []
    in_dif = False
    for line in lines:
        tokens = [(m.lastgroup, m.group()) for m in _ASDF.finditer(line) if m.lastgroup != "sep"]
        if not tokens:
            continue
        if tokens[0][0] != "affn" or any(kind == "bad" for kind, _ in tokens):
            raise ValueError(f"{path.name}: unreadable data line {line[:40]!r}")
        y_check = in_dif and bool(values)
        x = float(tokens[0][1])
        last, step, start = "", 0.0, len(values)
        for i, (kind, token) in enumerate(tokens[1:]):
            if kind == "dup":
                count = int(_pseudo(token))
                if not last or len(values) + count - 1 > npoints:
                    raise ValueError(f"{path.name}: duplicate count {count} is not possible")
                for _ in range(count - 1):
                    values.append(values[-1] + step if last == "dif" else values[-1])
                continue
            if kind == "dif":
                if not values or np.isnan(values[-1]):
                    raise ValueError(f"{path.name}: a difference without a value before it")
                step = _pseudo(token)
                values.append(values[-1] + step)
                last = "dif"
            else:
                value = np.nan if kind == "gap" else (
                    float(token) if kind == "affn" else _pseudo(token))
                if i == 0 and y_check:               # repeats the last value: check, do not keep
                    start -= 1
                    if not np.isnan(values[-1]) and abs(value - values[-1]) > 0.5:
                        raise ValueError(f"{path.name}: Y check fails at x = {x:g}")
                    values[-1] = value
                else:
                    values.append(value)
                last = "abs"
            if len(values) > npoints:
                raise ValueError(f"{path.name}: more than NPOINTS = {npoints} ordinates")
        in_dif = last == "dif"
        if len(values) > start:
            checks.append((x, start))
    if len(values) != npoints:
        raise ValueError(f"{path.name}: {len(values)} ordinates, NPOINTS = {npoints}")
    return np.array(values), checks


def _jcamp_blocks(path, text: str):
    """(records, table label, table form, table lines) of every block that holds a table, the
    records of the blocks that hold none, and the lines that belong to no block."""
    stack: list[dict] = []
    blocks, without, outside = [], [], []
    current = None                                   # lines of the open table

    def close(block):
        records = block["records"]
        for label, more in block["more"].items():
            records[label] = "\n".join([records[label], *more])
        if block["tables"]:
            blocks.extend((records, *table) for table in block["tables"])
        else:
            without.append(records)

    for raw in text.split("\n"):
        line = raw.split("$$", 1)[0].rstrip()
        match = re.match(r"\s*##([^=]*)=(.*)", line)
        if not match:
            if current is not None:
                current.append(line)
            elif stack and line.strip() and stack[-1]["last"]:
                stack[-1]["more"].setdefault(stack[-1]["last"], []).append(line.strip())
            elif line.strip():
                outside.append(line.strip())
            continue
        current = None
        label = re.sub(r"[\s\-/_]", "", match[1]).upper()
        value = match[2].strip()
        if label == "TITLE":
            if len(stack) >= 20:
                raise ValueError(f"{path.name}: blocks nested too deeply")
            stack.append({"records": {"TITLE": value}, "tables": [], "last": "TITLE", "more": {}})
            continue
        if not stack:
            outside.append(line.strip())
            continue
        block = stack[-1]
        if label == "END":
            close(stack.pop())
        elif label == "NTUPLES":
            raise ValueError(f"{path.name}: JCAMP-DX NTUPLES are not supported")
        elif label in ("XYDATA", "XYPOINTS", "PEAKTABLE"):
            current, block["last"] = [], ""
            block["tables"].append((label, value.replace(" ", "").upper(), current))
        else:
            block["records"][label], block["last"] = value, label
            block["more"].pop(label, None)
    if stack:
        raise ValueError(f"{path.name}: ##END= is missing (truncated file?)")
    check_tables(path, len(blocks))
    if len(blocks) * max((len(b[0]) for b in blocks), default=0) > 1_000_000:
        raise ValueError(f"{path.name}: too many header records for so many tables")
    return blocks, without, outside


def _xy_table(path, records: dict, label: str, form: str, lines: list[str], used: int) -> Table:
    """``used`` : points of the tables before this one, for the limit per file."""
    def value(name, default=None):
        if name in records:
            if not records[name].split():
                raise ValueError(f"{path.name}: ##{name}= is empty")
            return number(path, records[name].split()[0])
        if default is None:
            raise ValueError(f"{path.name}: ##{name}= is missing")
        return default

    xfactor, yfactor = value("XFACTOR", 1.0), value("YFACTOR", 1.0)
    xunit = records.get("XUNITS", "")
    xname, xunit = _XNAMES.get(xunit.upper(), ("x", xunit))
    columns, units, notes = {}, {}, []
    if label == "XYDATA":
        if form != "(X++(Y..Y))":
            raise ValueError(f"{path.name}: XYDATA of the form {form} is not supported")
        npoints = int(value("NPOINTS"))
        check_points(path, used + npoints)
        if any(len(line) > 100_000 for line in lines):
            raise ValueError(f"{path.name}: a data line of more than 100000 characters")
        y, checks = _decode_xydata(path, lines, npoints)
        if np.any(np.isinf(y)):
            raise ValueError(f"{path.name}: an ordinate is too large for a number")
        first, last = value("FIRSTX"), value("LASTX")
        x = np.linspace(first, last, npoints)
        step = (last - first) / max(npoints - 1, 1)
        for abscissa, i in checks:                   # every line states where it starts
            if step and abs(abscissa * xfactor - x[min(i, npoints - 1)]) > 1.5 * abs(step):
                raise ValueError(f"{path.name}: X check fails at x = {abscissa * xfactor:g}")
        columns, y = {xname: x}, y * yfactor
        for name in ("XFACTOR", "YFACTOR"):
            if name not in records:
                notes.append(f"##{name}= is missing, so 1 is taken: check the scale of the data")
        notes += _first_ordinate(records, y)
    else:
        names = {"(XY..XY)": "xy", "(XYW..XYW)": "xyw"}.get(form)
        if names is None:
            raise ValueError(f"{path.name}: {label} of the form {form} is not supported")
        items = [s for line in lines for s in re.split(r"[\s,;]+", line) if s]
        if not items or len(items) % len(names):
            raise ValueError(f"{path.name}: incomplete {form} table")
        check_points(path, used + len(items) // len(names))
        table = np.array([np.nan if s == "?" else number(path, s) for s in items])
        table = table.reshape(-1, len(names))
        stated = value("NPOINTS", len(table))
        if stated != len(table):
            raise ValueError(f"{path.name}: {len(table)} points in the table, NPOINTS = {stated:g} "
                             "(a truncated or damaged file?)")
        columns, y = {xname: table[:, 0] * xfactor}, table[:, 1] * yfactor
        if "w" in names:
            columns["width"], units["width"] = table[:, 2] * xfactor, xunit
    columns["intensity"] = y
    units.update({xname: xunit, "intensity": records.get("YUNITS", "")})
    return Table(columns, units, meta=dict(records), label=records.get("TITLE", ""), notes=notes)


def _first_ordinate(records: dict, y: np.ndarray) -> list[str]:
    """##FIRSTY= repeats the first ordinate: a note if the table does not start with it."""
    try:
        stated = float(records.get("FIRSTY", "").split()[0])
    except (IndexError, ValueError):
        return []
    if not np.isfinite(y[0]) or abs(stated - y[0]) <= 1e-3 * np.nanmax(np.abs(y)):
        return []
    return [f"the header gives FIRSTY = {stated:g}, but the first ordinate is {y[0]:g}: check the "
            "data"]


@reader("jcamp", title="JCAMP-DX spectra", extensions=(".jdx", ".dx", ".jcm"), sniff=_is_jcamp)
@only_value_error
def read_jcamp(path) -> list[Table]:
    """JCAMP-DX: XYDATA (AFFN, PAC, SQZ, DIF, DUP), XYPOINTS and peak tables, also in compound
    files; NTUPLES are refused. One table per block; the header records are in ``meta``.

    The specification is R. S. McDonald and P. A. Wilks, Appl. Spectrosc. 42, 151 (1988),
    https://iupac.org/wp-content/uploads/2021/08/JCAMP-DX_IR_1988.pdf . The line starts are
    compared with FIRSTX, LASTX and NPOINTS and the ordinate check values of DIF lines are verified.
    Tested on the examples of Table VI of the paper and on real test files (not stored here).
    """
    path = Path(path)
    blocks, without, outside = _jcamp_blocks(path, read_text(path))
    tables, used = [], 0
    for block in blocks:
        tables.append(_xy_table(path, *block, used))
        used += len(tables[-1])
    if tables and without:
        tables[0].meta["blocks without a table"] = [
            "\n".join(f"{k}={v}" for k, v in records.items()) for records in without]
        tables[0].notes.append("the header records of blocks without a table are in meta")
    if tables and outside:
        tables[0].meta["lines outside blocks"] = outside[:1000]
        tables[0].notes.append(f"{len(outside)} lines belong to no block; they are not data")
    return tables


# ----------------------------------------------------------------------------- Galactic SPC

_SPC_X = {1: ("wavenumber", "cm^-1"), 2: ("wavelength", "um"), 3: ("wavelength", "nm"),
          4: ("time", "s"), 5: ("time", "min"), 6: ("frequency", "Hz"), 7: ("frequency", "kHz"),
          8: ("frequency", "MHz"), 13: ("raman_shift", "cm^-1"), 14: ("energy", "eV"),
          18: ("angle", "deg"), 23: ("time", "ms"), 24: ("time", "us"), 25: ("time", "ns"),
          26: ("frequency", "GHz")}
_SPC_Y = {1: "Interferogram", 2: "Absorbance", 3: "Kubelka-Munk", 4: "Counts", 5: "Volts",
          6: "Degrees", 7: "Milliamps", 8: "Millimeters", 9: "Millivolts", 10: "Log(1/R)",
          11: "Percent", 12: "Intensity", 13: "Relative Intensity", 14: "Energy",
          16: "Decibel", 128: "Transmission", 129: "Reflectance", 131: "Emission"}
_TSPREC, _TMULTI, _TRANDM, _TORDRD, _TALABS, _TXYXYS, _TXVALS = 1, 4, 8, 16, 32, 64, 128


def _is_spc(head: bytes) -> bool:
    """A new-format SPC header. Bruker EPR files also end in .spc but are bare numbers, so the
    version byte and every code of the header must be plausible."""
    if len(head) < 544 or head[1] != 0x4B:
        return False
    flags, _, _, _, npoints, first, last, nsub, xtype, ytype, ztype = struct.unpack_from(
        "<BBBbIddIBBB", head)
    return (not (flags & _TXYXYS and not flags & _TXVALS) and npoints <= 50_000_000
            and nsub <= 10_000_000 and all(v == 0 or 1e-30 < abs(v) < 1e15 for v in (first, last))
            and all(t <= 30 or t == 255 for t in (xtype, ztype, head[324]))
            and (ytype <= 26 or 128 <= ytype <= 131 or ytype == 255))


@reader("spc", title="Galactic/Thermo SPC", extensions=(".spc",), sniff=_is_spc)
@only_value_error
def read_spc(path) -> list[Table]:
    """SPC files of the new little-endian format (version byte 0x4B), with even, common uneven or
    per-spectrum abscissae. One table per subfile; ``meta["z"]`` is its z value.

    Layout from Galactic's SPC.H and "Universal Data Format Specification" (1997) as tabulated in
    https://github.com/cheminfo/spc-parser/blob/main/docs/galactic-spec.md . The old format (0x4D)
    and big-endian files are refused.

    The tests write files by the specification. Real files of https://github.com/rohanisaac/spc were
    read outside the tests (not stored here: their origin is unclear) and agree with that project's
    text exports: s_evenx, s_xy, RAMAN, HENE25 and KRY3 in x and y, m_xyxy in y (that project reads
    its x as integers, the specification says float32).
    """
    path = Path(path)
    data = read_bytes(path)
    if len(data) < 544 or data[1] != 0x4B:
        raise ValueError(f"{path.name}: not a new-format SPC file (version byte 0x4B)")
    flags, _, _, fexp, npoints, first, last, nsub, xtype, ytype, ztype = struct.unpack_from(
        "<BBBbIddIBBB", data)
    zinc = struct.unpack_from("<f", data, 312)[0]
    memo = data[88:218].split(b"\0")[0].decode("latin-1").strip()
    labels = [s.decode("latin-1").strip() for s in data[218:248].split(b"\0")[:3]]
    xname, xunit = _SPC_X.get(xtype, ("x", ""))
    if flags & _TALABS and labels and labels[0]:
        xname, xunit = "x", ""
        for word, unit, name in (("wavenumber", "cm", "wavenumber"),
                                 ("wavelength", "nm", "wavelength")):
            if word in labels[0].lower() and unit in labels[0].lower():
                xname, xunit = name, "cm^-1" if unit == "cm" else "nm"
    meta = {"memo": memo, "labels": labels, "x_code": xtype, "y_code": ytype, "z_code": ztype}

    own_x = bool(flags & _TXYXYS)
    nsub = check_tables(path, (nsub or 1) if flags & _TMULTI else 1)
    logoff = struct.unpack_from("<I", data, 248)[0]
    notes = []
    if logoff and 512 <= logoff <= len(data) - 64:           # the log block LOGSTC
        size, _, textoff = struct.unpack_from("<3I", data, logoff)
        text = data[logoff + textoff:logoff + min(size, 1 << 20)] if 64 <= textoff < size else b""
        meta["log"] = text.split(b"\0")[0].decode("latin-1").strip()
        if size > 64 and textoff > 64:
            notes.append("the binary part of the SPC log block is not read")
    if nsub > len(data) // 32:
        raise ValueError(f"{path.name}: {nsub} subfiles do not fit in the file")
    pos, common = 512, None

    def array(at, count, kind):
        size = count * np.dtype(kind).itemsize
        if at < 0 or at + size > len(data):
            raise ValueError(f"{path.name}: truncated (data beyond the end of the file)")
        return np.frombuffer(data, kind, count, at), at + size

    directory = None
    if own_x:
        if npoints and 512 <= npoints <= len(data) - 12 * nsub:    # npoints is then its offset
            directory = [struct.unpack_from("<I", data, npoints + 12 * i)[0] for i in range(nsub)]
    else:
        check_points(path, npoints)
        check_points(path, npoints * nsub)
        if flags & _TXVALS:
            common, pos = array(pos, npoints, "<f4")
        else:
            common = np.linspace(first, last, npoints)

    tables, total, z0, step = [], 0, 0.0, 0.0
    for i in range(nsub):
        if directory:
            pos = directory[i]
        if not 512 <= pos <= len(data) - 32:
            raise ValueError(f"{path.name}: truncated (no subfile {i})")
        _, subexp, _, time, next_time, _, subpoints = struct.unpack_from("<BbHfffI", data, pos)
        pos += 32
        n, x = npoints, common
        if own_x:
            n = check_points(path, subpoints)
            total = check_points(path, total + n)
            x, pos = array(pos, n, "<f4")
        exponent = subexp if flags & _TMULTI and fexp != -128 else fexp
        if exponent == -128:
            y, pos = array(pos, n, "<f4")
        else:
            bits = 16 if flags & _TSPREC else 32
            y, pos = array(pos, n, f"<i{bits // 8}")
            y = y * 2.0 ** (exponent - bits)
        if i == 0:
            z0, step = time, zinc or next_time - time
        even = flags & _TMULTI and not flags & (_TORDRD | _TRANDM) and np.isfinite(step)
        z = z0 + step * i if even and step else time
        tables.append(Table({xname: x, "intensity": y}, {xname: xunit,
                                                         "intensity": _SPC_Y.get(ytype, "")},
                            meta={**meta, "z": float(z)}, notes=notes,
                            label=f"subfile {i}" if nsub > 1 else ""))
    end = logoff if 512 <= logoff <= len(data) else len(data)
    if not own_x and pos < end:
        tables[0].notes.append(f"{end - pos} bytes after the last subfile are not read: check "
                               "the number of points and of subfiles")
    return tables


# ----------------------------------------------------------------------------- Princeton SPE

_SPE_HEADER = 4100
_SPE_TYPES = {0: "<f4", 1: "<i4", 2: "<i2", 3: "<u2", 5: "<f8", 6: "<i1", 8: "<u4"}
_SPE_PIXELS = {"MonochromeUnsigned16": "<u2", "MonochromeUnsigned32": "<u4",
               "MonochromeFloating32": "<f4"}


def _is_spe(head: bytes) -> bool:
    return len(head) >= _SPE_HEADER and struct.unpack_from("<i", head, 2996)[0] == 0x01234567


def _spe_table(frame, width, height, axis, meta, notes, label) -> Table:
    """``axis`` : (x, is it a wavelength, wavelength errors or None)."""
    x, calibrated, errors = axis
    name, unit = ("wavelength", "nm") if calibrated else ("pixel", "")
    columns, units = {name: x}, {name: unit}
    if errors is not None:
        columns["wavelength_error"], units["wavelength_error"] = errors, "nm"
    if height > 1:                                  # an image, in long form
        columns = {"row": np.repeat(np.arange(height), width),
                   **{key: np.tile(column, height) for key, column in columns.items()}}
        meta = {**meta, "_second": ["row"]}                                 # see _curves
    columns["intensity"] = frame
    return Table(columns, units, meta=meta, notes=notes, label=label)


def _spe2(path, data) -> list[Table]:
    width, = struct.unpack_from("<H", data, 42)
    kind, = struct.unpack_from("<h", data, 108)
    height, = struct.unpack_from("<H", data, 656)
    frames, = struct.unpack_from("<i", data, 1446)
    rois, = struct.unpack_from("<h", data, 1510)
    if kind not in _SPE_TYPES or width < 1 or height < 1 or frames < 1:
        raise ValueError(f"{path.name}: implausible SPE header")
    if rois > 1:
        raise ValueError(f"{path.name}: several regions in SPE 2.x are not supported")
    check_points(path, width * height * frames)
    check_tables(path, frames)
    dtype = np.dtype(_SPE_TYPES[kind])
    end = _SPE_HEADER + width * height * frames * dtype.itemsize
    if end > len(data):
        raise ValueError(f"{path.name}: truncated")
    valid, order = data[3098], data[3101]
    x, calibrated = np.arange(width, dtype=float), False
    meta = {"spe_version": round(float(struct.unpack_from("<f", data, 1992)[0]), 2),
            "exposure_s": float(struct.unpack_from("<f", data, 10)[0])}
    if valid and 1 <= order <= 5:
        coefficients = struct.unpack_from("<6d", data, 3263)[:order + 1]
        wavelength = np.polynomial.polynomial.polyval(np.arange(1.0, width + 1), coefficients)
        if np.all(np.isfinite(wavelength)) and np.any(np.diff(wavelength) != 0):
            x, calibrated = wavelength, True
            meta["calibration"] = "header polynomial of the pixel number from 1, taken as nm"
    comments = [data[200 + 80 * i:280 + 80 * i].split(b"\0")[0].decode("latin-1").strip()
                for i in range(5)]
    if any(comments):
        meta["comments"] = comments
    notes = ["of the SPE 2.x header only version, exposure, comments, frame size and calibration "
             "are read"]
    if not calibrated:
        notes.append("no usable wavelength calibration in the header: the abscissa is the pixel")
    if len(data) > end:
        notes.append(f"{len(data) - end} bytes after the last frame are not read")
    tables = []
    for i in range(frames):
        frame = np.frombuffer(data, dtype, width * height,
                              _SPE_HEADER + i * width * height * dtype.itemsize)
        tables.append(_spe_table(frame, width, height, (x, calibrated, None), meta, notes,
                                 f"frame {i}" if frames > 1 else ""))
    return tables


def _check_xml(path, footer: bytes) -> None:
    """Refuse a document type declaration (so no entities), whatever the encoding."""
    def refuse(*_):
        raise ValueError(f"{path.name}: the XML footer declares a document type; refused")

    parser = xml.parsers.expat.ParserCreate()
    parser.StartDoctypeDeclHandler = refuse
    try:
        parser.Parse(footer, True)
    except xml.parsers.expat.ExpatError as error:
        raise ValueError(f"{path.name}: broken XML footer ({error})") from None


def _spe3_axis(path, mapping, sensor, information, width: int):
    """((x, is it a wavelength, errors), why it is not a wavelength) of one region."""
    pixels = (np.arange(width, dtype=float), False, None)
    if mapping is None:
        return pixels, "the footer has no wavelength calibration"
    if information is not None and mapping.get("orientation") != information.get("orientation"):
        return pixels, "the orientation of the calibration differs from that of the sensor"
    text, errors = mapping.findtext("Wavelength"), None
    if text:
        wavelength = np.array([number(path, s) for s in text.split(",")])
    elif text := mapping.findtext("WavelengthError"):        # "wavelength,error wavelength,error"
        pairs = [s.split(",") for s in text.split()]
        if any(len(p) != 2 for p in pairs):
            return pixels, "the WavelengthError list is not made of pairs"
        wavelength, errors = np.array([[number(path, s) for s in p] for p in pairs]).T
    else:
        return pixels, "the calibration holds no wavelength list"
    start, binning = 0, 1
    if sensor is not None and len(wavelength) != width:
        start = _xml_int(path, sensor, "x", "0")
        binning = _xml_int(path, sensor, "xBinning", "1")
    if binning < 1 or start + width * binning > len(wavelength):
        return pixels, "the wavelength list does not fit the region"
    cut = slice(start, start + width * binning)

    def binned(column):
        return None if column is None else column[cut].reshape(width, binning).mean(axis=1)

    return (binned(wavelength), True, binned(errors)), ""


def _xml_int(path, element, name, default=None) -> int:
    text = element.get(name, default)
    if text is None or not str(text).isdigit():
        raise ValueError(f"{path.name}: SPE footer lacks {name}")
    return int(text)


def _spe3(path, data) -> list[Table]:
    offset, = struct.unpack_from("<Q", data, 678)
    if not _SPE_HEADER <= offset < len(data):
        raise ValueError(f"{path.name}: truncated (no XML footer)")
    if len(data) - offset > 8 << 20:
        raise ValueError(f"{path.name}: an XML footer of more than 8 MB")
    footer = data[offset:].rstrip(b"\0")
    _check_xml(path, footer)
    try:
        root = ElementTree.fromstring(footer)
    except ElementTree.ParseError as error:          # namespaces: what _check_xml does not see
        raise ValueError(f"{path.name}: broken XML footer ({error})") from None
    for element in root.iter():
        element.tag = element.tag.rpartition("}")[2]
    block = root.find("DataFormat/DataBlock")
    if block is None or block.get("pixelFormat") not in _SPE_PIXELS:
        raise ValueError(f"{path.name}: unknown data block or pixel format")
    dtype = np.dtype(_SPE_PIXELS[block.get("pixelFormat")])
    frames, stride = _xml_int(path, block, "count"), _xml_int(path, block, "stride")
    regions = block.findall("DataBlock")
    sizes = [(_xml_int(path, r, "width"), _xml_int(path, r, "height"), _xml_int(path, r, "stride"))
             for r in regions]
    check_points(path, frames * sum(w * h for w, h, _ in sizes))
    check_tables(path, frames * len(sizes))
    if not all(w and h for w, h, _ in sizes):
        raise ValueError(f"{path.name}: a region without pixels")
    if (_SPE_HEADER + frames * stride > offset or sum(s for *_, s in sizes) > stride
            or any(w * h * dtype.itemsize > s for w, h, s in sizes)):
        raise ValueError(f"{path.name}: the frames of the footer do not fit the data")
    calibrations = {e.get("id"): e for e in root.findall("Calibrations/*")}
    origin = root.find(".//Origin")
    meta = {"spe_version": 3.0}
    if origin is not None:
        meta.update({k: origin.get(k) for k in ("created", "software", "softwareVersion")
                     if origin.get(k)})
    notes = []
    if len(footer) <= 1 << 20:
        meta["xml_footer"] = footer.decode("utf-8", errors="replace")
    else:
        notes.append("the XML footer is over 1 MB and not kept")
    if extra := stride - sum(s for *_, s in sizes):
        notes.append(f"{extra} bytes of per-frame metadata (time stamps) are not read")
    if gap := offset - _SPE_HEADER - frames * stride:
        notes.append(f"{gap} bytes between the last frame and the XML footer are not read: check "
                     "the number of frames")

    axes = []
    for region, (width, _, _) in zip(regions, sizes):
        ids = (region.get("calibrations", "") + "," + block.get("calibrations", "")).split(",")
        found = {calibrations[i].tag: calibrations[i] for i in ids if i in calibrations}
        axes.append(_spe3_axis(path, found.get("WavelengthMapping"), found.get("SensorMapping"),
                               found.get("SensorInformation"), width))

    tables = []
    for i in range(frames):
        pos = _SPE_HEADER + i * stride
        for j, ((width, height, size), (axis, why)) in enumerate(zip(sizes, axes)):
            frame = np.frombuffer(data, dtype, width * height, pos)
            pos += size
            parts = ([f"frame {i}"] if frames > 1 else []) + (
                [f"region {j}"] if len(sizes) > 1 else [])
            here = notes + ([f"the abscissa is the pixel: {why}"] if why else [])
            tables.append(_spe_table(frame, width, height, axis, meta, here, " ".join(parts)))
    return tables


@reader("princeton-spe", title="Princeton Instruments SPE", extensions=(".spe",), sniff=_is_spe)
@only_value_error
def read_princeton_spe(path) -> list[Table]:
    """SPE 2.x and 3.x (WinSpec, LightField, Andor SOLIS export). One table per frame and region;
    images are in long form with a ``row`` column. Without a calibration the abscissa is ``pixel``.

    SPE 3.x takes the wavelengths of the XML footer (nm; binned pixels are averaged), also from a
    ``WavelengthError`` list, which adds the column ``wavelength_error``. SPE 2.x has a polynomial in
    the pixel number, counted from 1 (as in https://github.com/wojdyr/xylib,
    ``xylib/winspec_spe.cpp``, LGPL; other readers agree), whose unit the header does not name; it
    is taken as nm (``meta["calibration"]``). Header offsets as in
    https://github.com/antoinetue/spexread (MIT). Tested on a real SPE 2.5 file of that project and,
    not stored here, on LightField files; the vendor's specification could not be opened.
    """
    path = Path(path)
    data = read_bytes(path)
    if len(data) < _SPE_HEADER:
        raise ValueError(f"{path.name}: shorter than an SPE header")
    version, = struct.unpack_from("<f", data, 1992)
    if not 1 <= version < 4:
        raise ValueError(f"{path.name}: not an SPE file (header version {version:g})")
    return _spe3(path, data) if version >= 3 else _spe2(path, data)


# ----------------------------------------------------------------------------- Bruker OPUS

_OPUS_MAGIC = b"\n\n\xfe\xfe"
_OPUS_KINDS = {1: "spectrum", 2: "interferogram", 3: "phase", 4: "absorbance", 5: "transmittance",
               6: "Kubelka-Munk", 7: "trace", 10: "Raman", 11: "emission", 12: "reflectance",
               14: "power", 15: "log reflectance", 16: "ATR", 17: "photoacoustic"}


def _opus_type(code: int) -> tuple[int, ...]:
    """The six bit fields of a block type."""
    return tuple(code >> shift & (1 << bits) - 1
                 for shift, bits in ((0, 2), (2, 2), (4, 6), (10, 7), (17, 2), (19, 3)))


def _opus_parameters(path, block: bytes) -> dict:
    """Records name(4) type(int16) size(int16, in 2-byte words) value, up to END."""
    out, pos = {}, 0
    while pos + 8 <= len(block):
        name = block[pos:pos + 3].decode("latin-1")
        if name == "END":
            break
        kind, size = struct.unpack_from("<2h", block, pos + 4)
        if size < 0 or pos + 8 + 2 * size > len(block):
            raise ValueError(f"{path.name}: broken OPUS parameter block")
        value = block[pos + 8:pos + 8 + 2 * size]
        if kind == 0 and len(value) >= 4:
            out[name] = struct.unpack_from("<i", value)[0]
        elif kind == 1 and len(value) >= 8:
            out[name] = struct.unpack_from("<d", value)[0]
        else:
            out[name] = value.split(b"\0")[0].decode("latin-1")
        pos += 8 + 2 * size
    return out


def _real(value) -> float:
    """A numeric OPUS parameter; nan for a missing one or one of words."""
    return float(value) if isinstance(value, int | float) else np.nan


def _opus_usable(p: dict) -> bool:
    """Whether status parameters give a number of points and an abscissa (damaged ones may not)."""
    return isinstance(p.get("NPT"), int) and np.isfinite(
        [_real(p.get("FXV")), _real(p.get("LXV")), _real(p.get("CSF", 1.0))]).all()


@reader("opus", title="Bruker OPUS", extensions=(".0", ".1", ".2", ".3"),
        sniff=lambda head: head.startswith(_OPUS_MAGIC))
@only_value_error
def read_opus(path) -> list[Table]:
    """Bruker OPUS binary files: one table per one-dimensional data block (``meta`` holds its data
    status parameters). Data series (3D blocks) are left out.

    Bruker publishes no specification; the layout follows https://github.com/joshduran/brukeropus
    (MIT). Tested on the example file of that project, cut to two spectra.
    """
    path = Path(path)
    data = read_bytes(path)
    if len(data) < 24 or not data.startswith(_OPUS_MAGIC):
        raise ValueError(f"{path.name}: not an OPUS file")
    start, maximum = struct.unpack_from("<2i", data, 12)
    if not (24 <= start <= len(data) and 0 < maximum <= 10_000):
        raise ValueError(f"{path.name}: implausible OPUS directory")
    blocks = []
    for i in range(min(maximum, (len(data) - start) // 12)):
        code, words, at = struct.unpack_from("<3i", data, start + 12 * i)
        if at <= 0:
            break
        if words < 0 or at + 4 * words > len(data):
            raise ValueError(f"{path.name}: truncated (a block ends beyond the file)")
        blocks.append((_opus_type(code), at, 4 * words))
    if sum(size for t, _, size in blocks if t[2] > 0) > 4 << 20:
        raise ValueError(f"{path.name}: more than 4 MB of parameter blocks")
    status, parameters, left_out = [], {}, []
    for t, at, size in blocks:
        if t[2] == 1:
            status.append((t, _opus_parameters(path, data[at:at + size])))
        elif t[2] > 1:                      # instrument, acquisition and other settings
            for key, value in _opus_parameters(path, data[at:at + size]).items():
                keep(parameters, f"{ {1: 'sample ', 2: 'reference '}.get(t[1], '') }{key}",
                     str(value))
        elif t[3] == 0 and size:
            left_out.append("the history or another text block")
    tables, total = [], 0
    for t, at, size in blocks:
        if not (t[2] == 0 and t[3] not in (0, 13)):
            continue
        if t[5] in (2, 5):
            left_out.append("a data series or report block")
            continue
        candidates = [p for s, p in status if s[:2] == t[:2] and s[3:] == t[3:]
                      and _opus_usable(p) and 0 < p["NPT"] <= size // 4]
        if not candidates:
            left_out.append("a data block without matching status parameters")
            continue
        found = None
        for p in candidates:
            n, dtype = p["NPT"], "<i4" if p.get("DPF") == 2 else "<f4"
            skip = size // 4 - n if t[5] == 4 else 0             # compact blocks have a header
            y = p.get("CSF", 1.0) * np.frombuffer(data, dtype, n, at + 4 * skip).astype(float)
            low, high = (_real(p.get(k)) for k in ("MNY", "MXY"))
            matches = np.isclose(y.min(), low) and np.isclose(y.max(), high)
            if matches or found is None:
                found = p, y
            if matches:
                break
        p, y = found
        stated = [_real(p.get(k)) for k in ("MNY", "MXY")]
        differs = np.isfinite(stated).all() and not np.allclose([y.min(), y.max()], stated)
        total = check_points(path, total + len(y))
        x = np.linspace(p["FXV"], p["LXV"], len(y))
        dxu = p.get("DXU", "")
        name, unit = {"WN": ("wavenumber", "cm^-1"), "MI": ("wavelength", "um"),
                      "LGW": ("wavenumber", "cm^-1"), "PNT": ("point", "")}.get(dxu, ("x", dxu))
        if dxu == "LGW":
            x = np.exp(x)
        label = " ".join(s for s in ({1: "sample", 2: "reference"}.get(t[1], ""),
                                     _OPUS_KINDS.get(t[3] % 32, f"type {t[3]}")) if s)
        if label in [old.label for old in tables]:
            label = f"{label} {len(tables)}"
        check_tables(path, len(tables) + 1)
        tables.append(Table({name: x, "intensity": y}, {name: unit},
                            meta={**parameters, **p}, label=label))
        if differs:
            tables[-1].notes.append("the values of this block do not agree with the least and the "
                                    "largest value that the file states: it may be damaged")
    for table in tables:
        table.notes += [f"not read: {s}" for s in dict.fromkeys(left_out)]
    return tables


# ----------------------------------------------------------------------------- text exports

def _split(line: str) -> list[str]:
    """Fields of a data line: tab, semicolon or blank separated (then a comma is a decimal
    comma), else comma separated. Blanks and commas that both separate fields are ambiguous
    (decimal commas?): no fields."""
    line = line.strip().rstrip(",;")
    if "\t" in line or ";" in line:
        return [s.replace(",", ".") for s in re.split(r"[\t; ]+", line) if s]
    if re.search(r"[^, ] +[^, ]", line) and re.search(r"[^, ],[^, ]", line):
        return []
    return [s for s in re.split(r"[, ]+", line) if s]


def _numbers(line: str) -> list[float] | None:
    try:
        return [float(s) for s in _split(line)] or None
    except ValueError:
        return None


def _rectangle(path, rows) -> np.ndarray:
    if not rows:
        raise ValueError(f"{path.name}: no data lines")
    if len({len(r) for r in rows}) != 1 or len(rows[0]) < 2:
        raise ValueError(f"{path.name}: data lines of unequal length or with one column only")
    check_points(path, len(rows) * (len(rows[0]) - 1))
    return np.array(rows)


@reader("andor", title="Andor ASCII export", extensions=(".asc",))
@only_value_error
def read_andor(path) -> list[Table]:
    """Andor SOLIS ASCII export: an abscissa column and one or more count columns, with "key: value"
    lines before or after. Several count columns (image, tracks, kinetic series) are given in long
    form with their number in ``column``; blocks stacked under each other (the abscissa starts
    again) are one table each. The file names no unit for the abscissa: it is ``x`` with unit "", or
    ``pixel`` if it counts 1, 2, 3, ... Lines with blank separated numbers and decimal commas are
    refused as ambiguous.

    ``.asc`` is also used for other text files: read those with ``format="text"``. A file without any
    "key: value" line is read, with a note that says this.

    No specification is published; tested on a real file of
    https://github.com/fujiisoup/sif_parser (BSD-3-Clause).
    """
    try:
        tables = _andor(Path(path))
    except ValueError as error:
        raise ValueError(f'{error}; if this is not an Andor export, give format="text"') from None
    if not tables[0].meta:
        for table in tables:
            table.notes.append('no "key: value" lines of an Andor export: if this is not one, give '
                               'format="text"')
    return tables


def _andor(path: Path) -> list[Table]:
    rows, meta, between = [], {}, ""
    text = read_text(path)
    for line in text.split("\n"):
        if not line.strip():
            continue
        row = _numbers(line)
        if row is not None:
            if between and row[0] != rows[0][0]:                # not the start of a new block
                raise ValueError(f"{path.name}: the line {between[:40]!r} stands between the "
                                 "data: is the file damaged?")
            between = ""
            rows.append(row)
        elif ":" in line:
            key, _, value = line.partition(":")
            keep(meta, key.strip(), value.strip())
            between = line if rows else ""
        else:
            raise ValueError(f"{path.name}: unreadable line {line[:40]!r}")
    table = _rectangle(path, rows)
    starts = np.flatnonzero(table[:, 0] == table[0, 0])
    size = len(table) if len(starts) == 1 else int(starts[1])
    step = np.diff(table[:size, 0])
    if (len(starts) > 1 and size < 2) or not (np.all(step > 0) or np.all(step < 0)):
        raise ValueError(f"{path.name}: the abscissa is not strictly monotonic (a comma as both "
                         "separator and decimal mark?)")
    check_tables(path, len(table) // size)
    x = table[:size, 0]
    if len(table) % size \
            or not np.array_equal(table[:, 0], np.tile(x, len(table) // size)):
        raise ValueError(f"{path.name}: the abscissa repeats, not in equal blocks")
    name = "pixel" if np.array_equal(x, np.arange(1, size + 1)) else "x"
    unit = str(meta.get("Data Type", "")).lower()
    tables, blocks = [], len(table) // size
    for k in range(blocks):
        counts = table[k * size:(k + 1) * size, 1:]
        n = counts.shape[1]
        columns = {name: x, "intensity": counts[:, 0]} if n == 1 else {
            "column": np.repeat(np.arange(n), size), name: np.tile(x, n),
            "intensity": counts.T.ravel()}
        tables.append(Table(columns, {"intensity": unit},                   # "_second": _curves
                            meta=meta if n == 1 else {**meta, "_second": ["column"]},
                            label=f"block {k}" if blocks > 1 else ""))
    note_unended(text, tables)
    return tables


def _is_ocean(head: bytes) -> bool:
    return b"SpectraSuite Data File" in head or re.search(
        rb">>>>>Begin[\w ]*Spectral Data<<<<<", head) is not None


@reader("ocean", title="Ocean Optics text export", sniff=_is_ocean)
@only_value_error
def read_ocean(path) -> list[Table]:
    """Ocean Optics / Ocean Insight text export (SpectraSuite, and files with the same
    ``>>>>>Begin ... Spectral Data<<<<<`` marker). The first column is the wavelength in nm, unless
    the header gives another "XAxis mode"; the programs do not write the unit.

    No specification is published; tested on a real SpectraSuite file
    (doi:10.5281/zenodo.4785018, CC-BY 4.0), not on an OceanView file.
    """
    path = Path(path)
    meta, rows, inside, other = {}, [], False, []
    text = read_text(path)
    for line in text.split("\n"):
        if line.startswith(">>>>>"):
            inside = "Begin" in line
        elif inside:
            if line.strip():
                row = _numbers(line)
                if row is None:
                    raise ValueError(f"{path.name}: unreadable data line {line[:40]!r}")
                rows.append(row)
        elif ":" in line:
            key, _, value = line.partition(":")
            keep(meta, key.strip(), value.strip())
        elif line.strip():
            other.append(line.strip())
    if other:
        meta["other lines"] = other
    table = _rectangle(path, rows)
    declared = [v for k, v in meta.items() if k.startswith("Number of Pixels")]
    if declared and declared[0].isdigit() and int(declared[0]) != len(table):
        raise ValueError(f"{path.name}: {len(table)} of {declared[0]} pixels (truncated file?)")
    mode = meta.get("XAxis mode", "Wavelengths")
    name, unit = ("wavelength", "nm") if mode == "Wavelengths" else ("x", "")
    columns = {name: table[:, 0]}
    for i in range(1, table.shape[1]):
        columns["intensity" if table.shape[1] == 2 else f"intensity{i}"] = table[:, i]
    tables = [Table(columns, {name: unit}, meta=meta)]
    note_unended(text, tables)
    return tables


def _is_labspec(head: bytes) -> bool:
    return re.match(rb"(?:\xef\xbb\xbf)?#[^\n=]*=\t", head) is not None and (
        b"#Acq" in head or b"#AxisUnit" in head)


@reader("labspec", title="Horiba LabSpec text export", sniff=_is_labspec)
@only_value_error
def read_labspec(path) -> list[Table]:
    """Horiba LabSpec text export of one spectrum: ``#key=<tab>value`` lines, then two columns.
    The file does not say whether the abscissa is a Raman shift or a wavelength, so it is ``x``
    with unit "". Map exports (several columns) are refused.

    No specification is published; written from the layout of public LabSpec 6 exports, tested on
    one of them (not stored here, no licence).
    """
    path = Path(path)
    meta, rows, between = {}, [], ""
    text = read_text(path)
    for line in text.split("\n"):
        if line.startswith("#"):
            if rows and "=" not in line:
                between = line
            key, _, value = line[1:].partition("=")
            keep(meta, key.strip(), value.strip())
        elif line.strip():
            row = _numbers(line)
            if row is None or len(row) != 2 or line.startswith("\t"):
                raise ValueError(f"{path.name}: not a single spectrum (maps are not supported)")
            if between:
                raise ValueError(f"{path.name}: the line {between[:40]!r} stands between the data: "
                                 "is the file damaged?")
            rows.append(row)
    table = _rectangle(path, rows)
    tables = [Table({"x": table[:, 0], "intensity": table[:, 1]}, meta=meta)]
    note_unended(text, tables)
    return tables
