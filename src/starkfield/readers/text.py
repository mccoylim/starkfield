# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Delimited text, spreadsheets, NumPy and HDF5 files.

Formats: ``text`` (any delimited text), ``xlsx`` (needs openpyxl), ``npy``, ``npz`` and ``hdf5``
(any HDF5 or NeXus file, needs h5py). Binary Origin projects (.opj, .opju) are not read: export the
worksheet from Origin as text (File > Export > ASCII) and read that.

Nothing is dropped. What cannot be read as a number is kept and named in ``Table.notes``:

- Text is read row by row. A row that holds a number is data, also if some of its cells are words;
  so is a row of "NA", "--" or "-" only. Rows without a number, and comment lines, are header.
- A column in which at least as many cells are words as are numbers goes to ``Table.text``. In other
  columns a word (OVLD, NA) becomes nan, and a note gives how many, which and the first line. Empty
  cells are nan without a note.
- The last header line with one entry for each column gives the names, "Energy (meV)" or "T [K]"
  also the unit. Two such lines directly above the data are names and units. Columns without a name
  are "column 1", ... Column names that are numbers (temperatures) look like data and are read as
  data: give ``skip=`` so that the line is header.
- A table is the run of rows with the same number of cells below its names. Inside it a row with too
  few or too many cells, or a line without any number, is an error that names the line. A new header,
  two blank lines, or another number of cells after a blank line start a new table.
- Lines above the names, also with numbers ("Mass (mg),12.3"), are ``meta["header"]``.
- Lines below the last row (END, "3 points", "Total,3,", a cut-off line, a summary after a blank
  line) are ``meta["footer"]``, and a note quotes each with its number.
- The delimiter is the one that most rows of numbers share. "1,5" with nothing else to go by is
  refused: give ``delimiter=`` or ``decimal=``. Thousands separators are not read.

Spreadsheet: cells that are separated by empty columns, or by empty rows with a new header or two
empty rows, are separate tables. A sheet or part without numbers is named in the notes; so is a
sheet or table that cannot be read, with the reason, and the others are returned.
HDF5: one table per group and length of its one-dimensional datasets, units from the ``units`` or
``unit`` attribute. Links to other files and data stored in other files are not followed.

The NumPy, HDF5 and spreadsheet layouts follow the file format libraries (numpy.lib.format, h5py,
openpyxl). Tested on files written by these libraries and on text written for the tests, not on
files of particular instruments.
"""
from __future__ import annotations

import csv
import datetime
import re
import sys
import tokenize
import zipfile
import zlib
from array import array as packed
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import Table, reader
from ._util import check_heaps, hdf5_elsewhere, hdf5_errors, note_unended

LIMIT = 200_000_000                  # largest unpacked archive, in bytes
TEXT_LIMIT = 60_000_000              # largest text file; reading needs about 10 times as much
_ROWS = 4_000_000                    # most lines of a text file
_WORDS = 3_000_000                   # most cells that are not numbers
_VALUES = 50_000_000                 # most numbers taken from one binary file
_COMMENTS = ("#", "%", "!", "'")
_MISSING = ("", "na", "n/a", "--", "-")          # words that say: no value here
_UNITS = set("""K mK T mT G kG Oe kOe emu A mA V mV s ms us µs ns min h Hz kHz MHz GHz THz meV eV
    cm-1 cm^-1 1/cm nm um µm Å counts cps a.u. arb.u. deg rad % Pa Torr mbar bar mg g mol J/K uJ/K
    µJ/K J/mol/K mJ/mol/K emu/g emu/mol emu/Oe muB uB µB A/m""".split())
_BRACKET = re.compile(r"^(?P<name>.*?)(?P<gap>\s*)(?P<open>[(\[])"
                      r"(?P<unit>(?:[^()\[\]]|\([^()\[\]]*\))*)[)\]]$")          # also "Cp (J/(mol K))"
_GROUPED = re.compile(r"[+-]?\d{1,3}(?:[ ,.'\u00a0\u202f]\d{3})+(?:[.,]\d+)?")   # 1,000.5
_THREE = re.compile(r"[+-]?[1-9]\d{0,2},\d{3}")             # 1,250: one and a quarter, or 1250
_WITH_UNIT = re.compile(r"[+-]?\d+(?:[.,]\d+)?\s*([^\d\s.,]\S*)")   # 1 T, 10K
_THOUSANDS = " (thousands separators are not read: export the numbers without them)"


# ---------------------------------------------------------------- lines (also used by starkfield.io)

def decode(data: bytes) -> str:
    """Text of a file: UTF-8 or UTF-16 (with or without byte order mark), else Latin-1."""
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16", errors="replace")
    head = data[:1000]
    even, odd = head[::2].count(0), head[1::2].count(0)
    if len(data) >= 16 and len(data) % 2 == 0 and max(even, odd) > 0.4 * len(head) / 2 \
            and min(even, odd) < 0.05 * len(head) / 2:
        text = data.decode("utf-16-le" if odd > even else "utf-16-be", errors="replace")
        if "\0" not in text:                  # UTF-16 without a byte order mark, not stray zeros
            return text
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.removeprefix(b"\xef\xbb\xbf").decode("latin-1")


def read_text(path: str | Path, limit: int | None = TEXT_LIMIT) -> str:
    """Text of a file; a binary file is refused, and one of more than ``limit`` bytes (None: any
    size)."""
    path = Path(path)
    if limit is None:
        data = path.read_bytes()
    else:
        with path.open("rb") as file:
            data = file.read(limit + 1)
        if len(data) > limit:
            size = f"{limit // 10**6} MB" if limit >= 10**6 else f"{limit} bytes"
            raise ValueError(f"{path.name}: more than {size}, too large for a text file here: cut "
                             "it to the part you need, or write fewer digits or columns")
    text = decode(data)
    if "\0" in text:
        raise ValueError(f"{path.name}: this is a binary file, not text")
    return text


def is_number(word: str) -> bool:
    """Whether ``word`` is a number; "" (after a trailing delimiter) counts as one."""
    try:
        float(word or 0)
    except ValueError:
        return False
    return True


def guess_delimiter(line: str) -> str | None:
    """Delimiter of a row of numbers: tab, semicolon, comma, else None (blanks)."""
    if found := next((d for d in "\t;" if d in line), None):
        return found
    return "," if "," in line and all(map(is_number, line.split(","))) else None


def decimal_comma(split, delimiter: str | None) -> bool:
    """Whether commas are decimal signs: none of the rows of numbers in ``split``
    [(line, words), ...] holds a dot, and the comma does not separate. Headers do not count."""
    return delimiter in ("\t", ";", None) and not any(
        "." in line for line, words in split
        if all(w and is_number(w.replace(",", ".")) for w in words))


def fortran(word: str, comma: bool) -> str:
    """A number as ``float`` takes it: D exponents, and a decimal comma if ``comma``."""
    return _FORTRAN.sub("e", word.replace(",", ".") if comma else word)


def three_digits(word: str) -> bool:
    """"1,250": a decimal comma, or a separator of thousands."""
    return bool(_THREE.fullmatch(word))


def holds_numbers(words: list[str], comma: bool) -> bool:
    """Whether a cell of a line holds a number, also one with a unit ("1 T") or with a separator of
    thousands."""
    for word in (w.replace("\u2212", "-") for w in words if w):
        unit = _WITH_UNIT.fullmatch(word)
        if is_number(fortran(word, comma)) or _GROUPED.fullmatch(word) \
                or (unit and unit[1] in _UNITS):
            return True
    return False


def unread_row(words: list[str], width: int) -> bool:
    """Whether a line that was not read is a row of the table rather than a header: as many cells
    as the rows, at least one number, and nothing but numbers, miswritten ones and missing marks."""
    return (len(words) == width and any(is_number(w) for w in words if w)
            and all(w.lower() in _MISSING or is_number(w.replace("\u2212", "-"))
                    or _GROUPED.fullmatch(w) or is_number(fortran(w, True)) for w in words))


def name_unit(text: str) -> tuple[str, str]:
    """("Energy", "meV") of "Energy (meV)" or "Energy [meV]"; no unit: (text, "").

    A round bracket without a space before it, as in "M(H)", is a unit only if it is a known one.
    """
    text = text.strip().strip('"').strip()
    if len(text) > 200:                                        # no name is that long
        return text, ""
    match = _BRACKET.match(text)
    if match and match["name"] and (match["gap"] or match["open"] == "[" or match["unit"] in _UNITS):
        return match["name"].strip(), match["unit"].strip()
    return text, ""


def unique_columns(names, values, units) -> tuple[dict, dict]:
    """Dictionaries of columns and units; a name that comes twice gets a number."""
    columns, unit, count = {}, {}, {}
    for i, (name, value, u) in enumerate(zip(names, values, units), 1):
        name = new = name or f"column {i}"
        while new in columns:
            count[name] = count.get(name, 1) + 1
            new = f"{name} {count[name]}"
        columns[new], unit[new] = value, u
    return columns, unit


# ---------------------------------------------------------------- blocks of a table

_FORTRAN = re.compile(r"(?<=[\d.])[dD](?=[+-]?\d)")             # 1.0D+03
_RULE = re.compile(r"^[\s|+]*([-=_*])\1\1[-=_*+|\s]*$")            # a line that only rules off


class _NoNumbers(ValueError):
    """No table holds a column of numbers."""


@dataclass
class _Head:
    """A line that is not data: a comment, or a row without any number."""

    index: int                       # line or row number
    fields: list[str]
    raw: str
    comment: bool = False


class _Block:
    """The rows of one table, held in arrays so that a long file does not need much memory."""

    def __init__(self, header: list[_Head]):
        self.header = header
        self.values = packed("d")                  # all cells; nan where no number
        self.start, self.index = packed("q"), packed("q")
        self.length, self.width = packed("l"), packed("l")          # cells; without empty ones at end
        self.signs = packed("b")                   # 1: a decimal point in the row, 2: a comma
        self.words: dict[int, dict[int, str]] = {}                # column -> {row: word}
        self.direct: _Head | None = None     # the line, directly under rows, that ended them
        self.above: list[_Head] = []         # lines with numbers that are header
        self.footer: list[_Head] = []

    def add(self, index: int, fields: list[str], values: list[float], words: list,
            signs: int) -> None:
        for column, word in words:
            self.words.setdefault(column, {})[len(self.index)] = word
        self.start.append(len(self.values))
        self.values.extend(values)
        self.index.append(index)
        self.signs.append(signs)
        self.length.append(len(fields))
        width = len(fields)
        while width and not fields[width - 1].strip():
            width -= 1
        self.width.append(width)

    def common_length(self) -> int:
        lengths = Counter(self.length)
        return max(lengths, key=lengths.get)

    def numeric_first(self) -> bool:
        return 2 * len(self.words.get(0, ())) < len(self.index)

    def labelled(self) -> bool:
        """Whether every row has the form name, number (and perhaps a unit)."""
        return (len(self.words.get(0, ())) == len(self.index)
                and all(sum(not np.isnan(v) for v in self.values[s:s + n]) == 1
                        for s, n in zip(self.start, self.length)))

    def cut(self, rows: int) -> None:
        """Keep the first rows only."""
        del self.values[self.start[rows]:]
        for array in (self.start, self.index, self.length, self.width, self.signs):
            del array[rows:]
        self.words = {j: kept for j, w in self.words.items()
                      if (kept := {r: v for r, v in w.items() if r < rows})}


class _Numbers:
    """Turns the cells of a row into numbers and notes which decimal signs they have."""

    def __init__(self, comma: bool):
        self.comma = comma
        self.decimals, self.grouped = 0, True     # commas read; could they all part thousands?

    def __call__(self, fields: list[str], where: int) -> tuple[list[float], list, bool, int]:
        """(values, [(column, word)], whether the row is data, signs): a row is data if it holds a
        number, or if all its filled cells say that a value is missing."""
        values, words, number, missing, signs = [], [], False, False, 0
        for column, word in enumerate(fields):
            try:
                values.append(float(word))
                number = True
                if "." in word:
                    signs |= 1
                continue
            except ValueError:
                pass
            word = word.strip()
            value = np.nan
            if word:
                other = _FORTRAN.sub("e", word)
                if self.comma and "," in other:
                    other = other.replace(",", ".")
                try:
                    value = float(other)
                    number = True
                    if "," in word:
                        signs |= 2
                        self.decimals += 1
                        self.grouped = self.grouped and bool(_THREE.fullmatch(word))
                except ValueError:
                    words.append((column, word))
                    missing = missing or word.lower() in _MISSING
            values.append(value)
        data = number or missing and all(w.lower() in _MISSING for _, w in words)
        return values, words, data, signs


def _blocks(items, numbers: _Numbers, name: str) -> tuple[list[_Block], list[_Head]]:
    """Blocks of rows with their headers, and the lines after the last one. ``items`` yields
    (number, kind, fields, raw), kind "line", "comment", "blank" or "skip" (set aside by the user)."""
    blocks: list[_Block] = []
    pending: list[_Head] = []
    blanks, separated, last_length, worded = 0, True, 0, 0
    stray, summary = None, False      # a line under a row that is no row; in a summary below a table
    for index, kind, fields, raw in items:
        if kind == "blank":
            blanks, separated, stray = blanks + 1, True, None
            continue
        if kind == "comment":
            pending.append(_Head(index, fields, raw, True))
            separated = True
            continue
        if kind == "line":
            values, words, data, signs = numbers(fields, index)
        if kind == "skip" or not data:
            if kind == "line" and blocks and not separated and stray is None:
                stray = _Head(index, fields, raw)
                pending.append(stray)
            else:
                pending.append(_Head(index, fields, raw))
            continue
        # after a blank line, "Total,3," or "Mean,..." below numbers, or a lone "3,,": no data point
        lone = len(fields) > 1 and not any(f.strip() for f in fields[1:])
        label = words and words[0][0] == 0 and words[0][1].lower() not in _MISSING
        if (blocks and blanks and (lone or label and blocks[-1].numeric_first())
                and (summary or all(p.comment for p in pending))):
            blocks[-1].footer.append(_Head(index, fields, raw))
            summary = True
            continue
        if (not blocks or any(not p.comment for p in pending) or blanks >= 2
                or blanks and (pending or len(fields) != last_length)):
            blocks.append(_Block(pending))
            blocks[-1].direct = stray
        blocks[-1].add(index, fields, values, words, signs)
        worded += len(words)
        if worded > _WORDS:
            raise ValueError(f"{name}: more than {_WORDS} cells that are not numbers")
        pending, blanks, separated, last_length = [], 0, False, len(fields)
        stray, summary = None, False
        if len(blocks[-1].index) > _ROWS:
            raise ValueError(f"{name}: more than {_ROWS} rows")
    return blocks, pending


def _heads(block: _Block) -> bool:
    """Whether the line directly above the rows of a sheet names columns: a new table begins there,
    whatever stands further up (a MultiVu file pasted into a sheet)."""
    above = block.header[-1]
    words = [w for w in above.fields if w]
    return (above.index == block.index[0] - 1 and len(words) >= 2
            and 2 * len(words) >= block.common_length() and not any(map(is_number, words)))


def _join(blocks: list[_Block], delimiter: str | None, head, name: str,
          failed: list[str] | None = None) -> list[_Block]:
    """Settle where tables begin and end: rows above the column names are header, rows below the
    last one that fit no table are footer, and a line that is no row between rows is an error; with
    ``failed`` (a sheet) it is added there instead, and the tables on both sides are not returned.
    ``head(number)`` gives a line again."""
    for i in range(len(blocks) - 1, 0, -1):                                   # above the names
        above, block = blocks[i - 1], blocks[i]
        width = block.length[0]
        if not any(_names(block.header, delimiter, width, [])[0]):
            continue
        if any(_names(above.header, delimiter, max(above.length), [])[0]):
            continue
        shorter = max(above.length) != width and len(above.index) <= len(block.index)
        small = len(block.header) + len(above.index) < 10_000     # no preamble is longer than this
        if small and (above.labelled() or block.direct and shorter):
            rows = [head(n) for n in above.index]
            block.header = [*above.header, *rows, *above.footer, *block.header]
            block.above = [*above.above, *rows]
            block.direct = above.direct
            del blocks[i - 1]
    kept, broken = blocks[:1], []
    n = kept[0].common_length() if kept else 0                 # of the last table
    for i, block in enumerate(blocks[1:], 1):                                 # below the table
        alone = (i == len(blocks) - 1 and len(block.index) == 1
                 and all(p.comment for p in block.header))
        odd = all(block.length[r] < n or block.width[r] > n or 0 in block.words
                  for r in range(len(block.index)))
        if (block.direct and odd and not any(_names(block.header, delimiter, n, [])[0])
                or alone and (block.length[0] < n or block.width[0] == 1 < n)):
            kept[-1].footer += [*block.header, *map(head, block.index), *block.footer]
        else:
            if block.direct and not (failed is not None and _heads(block)):
                why = (f"{name}, line {block.direct.index}: not a row of numbers: "
                       f"{block.direct.raw!r}")
                if failed is None:
                    raise ValueError(why)
                failed.append(why)
                broken += [kept[-1], block]
            kept.append(block)
            n = block.common_length()
    kept = [block for block in kept if block not in broken]
    for block in kept:                                 # rows at the end that do not fit the others
        n = block.common_length()
        labels = sorted(r for r, w in block.words.get(0, {}).items() if w.lower() not in _MISSING)
        labelled = set(labels)
        firsts = [(min(w), w) for w in block.words.values()]     # column: its first word, all
        k = len(block.index)
        while k > 1:
            r = k - 1
            label = r in labelled and 2 * bisect_left(labels, r) < r
            # blanks cannot mark a missing value: a first word in a column of numbers is remark
            remark = delimiter is None and any(
                first == r and w[r].lower() not in _MISSING for first, w in firsts)
            if not (block.length[r] < n or block.width[r] > n or label or remark):
                break
            k = r
        if k < len(block.index):
            block.footer = [*map(head, block.index[k:]), *block.footer]
            block.cut(k)
    return kept


def _header_splits(line: _Head, delimiter: str | None) -> list[list[str]]:
    """Possible ways to cut a header line into one entry per column, the likeliest first. The last
    two cut at single blanks."""
    if delimiter == "cells" or len(line.raw) > 10_000:       # too long for a header
        return [line.fields]
    raw = line.raw
    splits = []
    if delimiter:
        try:
            splits = [next(csv.reader([raw], delimiter=delimiter, skipinitialspace=True))]
        except (csv.Error, StopIteration):
            pass
    if splits and delimiter in raw:          # cut by the delimiter of the data, nothing else
        return splits
    splits += [re.split(r"\t|\s{2,}", raw.strip()),
               re.findall(r"[^\s(\[]+(?:\s*[(\[][^)\]]*[)\]])?|[(\[][^)\]]*[)\]]", raw),
               raw.split()]
    return splits


def _fit(line: _Head, delimiter: str | None, n: int, strict: bool = False) -> list[str] | None:
    """The entries of a header line if there is one for each of n columns. ``strict``: not by
    cutting at single blanks, which also cuts a title into words."""
    splits = _header_splits(line, delimiter)
    if strict and len(splits) > 1:
        splits = splits[:-2]
    for split in splits:
        split = [w.strip().strip('"').strip() for w in split]
        while len(split) > n and not split[-1]:
            split.pop()
        if len(split) == n and any(split) and not all(w and is_number(w) for w in split):
            return split
    return None


def _is_units(words: list[str]) -> bool:
    return any(words) and all(w in _UNITS or w in ("", "-") or w[0] + w[-1] in ("()", "[]")
                              for w in words)


def _names(header: list[_Head], delimiter: str | None, n: int,
           notes: list[str]) -> tuple[list[str], list[str]]:
    """Names and units of n columns from the header of a block."""
    rows = [p for p in header if not p.comment]
    tail = [*header[-1:], *rows[-1:-4:-1]]        # comments and lines of units may stand below
    full = [p for p in tail if all(_fit(p, delimiter, n) or [""])]
    under = []                                  # units under a full line of names, if there are
    if len(header) > 1 and header[-2].index == header[-1].index - 1:
        names = _fit(header[-2], delimiter, n)
        if names and all(names) and not _is_units(names):
            under = header[-1:]
    for last in [*under, *(full or tail)]:
        words = _fit(last, delimiter, n)
        if words is None:
            continue
        before = header[:next(i for i, p in enumerate(header) if p is last)]
        above = before[-1] if before and before[-1].index == last.index - 1 else None
        if above is not None and (names := _fit(above, delimiter, n)) and all(names) \
                and not _is_units(names):
            known = _is_units(words)
            two_rows = (n > 1 and not above.comment and not last.comment
                        and _fit(above, delimiter, n, strict=True)
                        and _fit(last, delimiter, n, strict=True))
            if known or two_rows:
                pairs = [name_unit(w) for w in names]
                units = [w.strip("()[]") if w != "-" else "" for w in words]
                if not known:
                    notes.append(f"the two rows above the data were taken as names "
                                 f"({above.raw!r}) and units ({last.raw!r})")
                return [p[0] for p in pairs], [u or p[1] for u, p in zip(units, pairs)]
            if not above.comment and not last.comment:
                notes.append(f"the column names are from {last.raw!r}; the line above, "
                             f"{above.raw!r}, might hold them instead")
        if last is not header[-1] and not header[-1].comment:
            notes.append(f"the column names are from {last.raw.strip()!r}; the header lines below "
                         "it are in meta['header']")
        pairs = [name_unit(w) for w in words]
        return [p[0] for p in pairs], [p[1] for p in pairs]
    if rows:
        notes.append("the header lines do not give one name for each column; see meta['header']")
    return [""] * n, [""] * n


def _table_of(block: _Block, delimiter: str | None, name: str, cells, meta: dict,
              label: str) -> tuple[Table | None, list[str]]:
    """The table of a block, or None if no column holds numbers; and the notes on it.
    ``cells(number)`` gives the cells of a line again, for the columns of words."""
    lengths = Counter(block.length)
    n = max(lengths, key=lengths.get)
    numbered = {p.index for p in block.above}
    naming = [p for p in block.header if p.index not in numbered]    # rows with numbers name nothing
    used = max(block.width)
    if used < n:                                          # all rows end in empty cells
        n = next((k for k in (n, n - 1) if k > used       # one with a name stays
                  and any(all(_fit(p, delimiter, k) or [""]) for p in naming[-2:])),
                 max(used, 1))
    length, width = np.array(block.length), np.array(block.width)
    if (bad := (length < n) | (width > n)).any():
        row = int(np.argmax(bad))
        raise ValueError(f"{name}, line {block.index[row]}: {width[row]} columns, expected {n} "
                         "(skip= sets lines above a table aside)")
    values = np.frombuffer(block.values)
    if (length == n).all():
        data = values.reshape(-1, n).T.copy()
    else:
        data = values[np.array(block.start)[None, :] + np.arange(n)[:, None]]
    notes: list[str] = []
    one = "row" if delimiter == "cells" else "line"
    names, units = _names(naming, delimiter, n, notes)
    all_names = list(unique_columns(names, [None] * n, units)[0])
    columns, texts, column_units = {}, {}, {}
    for j, (column, unit) in enumerate(zip(all_names, units)):
        words = block.words.get(j, {})
        real = sum(w.lower() not in _MISSING for w in words.values())
        # words: at least as many cells that are words as cells that are numbers
        if real and real >= np.count_nonzero(~np.isnan(data[j])):
            texts[column] = [(f[j].strip() if j < len(f) else "")
                             for f in (cells(i) for i in block.index)]
            hint = _THOUSANDS if all(_GROUPED.fullmatch(w) for w in words.values()) else ""
            notes.append(f"column {column!r} holds words; it is in .text, not in .columns{hint}")
            continue
        columns[column], column_units[column] = data[j], unit
        if words:
            first = min(words)
            kinds = ", ".join(repr(w) for w in list(dict.fromkeys(words.values()))[:5])
            hint = _THOUSANDS if all(_GROUPED.fullmatch(w) for w in words.values()) else ""
            notes.append(f"column {column!r}: {len(words)} cells are not numbers ({kinds}) and are "
                         f"nan, the first in {one} {block.index[first]}{hint}")
    if any(0 in w for w in block.words.values()) and not any(names) and len(block.index) > 1:
        notes.append(f"{one} {block.index[0]} holds words and numbers and is read as data; if it "
                     f"holds the column names, give skip={block.index[0]}")
    elif (len(block.index) > 1 and any(not p.comment for p in block.header)
          and (np.isnan(data[:, 0]) & ~np.isnan(data[:, 1])
               & ~np.isin(np.arange(n), [j for j, w in block.words.items() if 0 in w])).any()):
        notes.append(f"{one} {block.index[0]}, the first row of data, has cells without a number; "
                     f"if it belongs to the header, give skip={block.index[0]}")
    if not columns:
        return None, [f"the rows from {one} {block.index[0]} hold no column of numbers and are not "
                      "returned"]
    meta = {**meta, "header": [p.raw for p in block.header]}
    return Table(columns, column_units, meta, label, text=texts, notes=notes), []


def _set_aside(footer: list[_Head], place) -> list[str]:
    rows = [p for p in footer if not p.comment]
    notes = [f"{place(p.index)} is not a row of the table and is in meta['footer']: {p.raw[:80]!r}"
             for p in rows[:20]]
    if len(rows) > 20:
        notes.append(f"and {len(rows) - 20} more such lines, the last one {place(rows[-1].index)}")
    return notes


def _tables(items, numbers: _Numbers, delimiter: str | None, name: str, head,
            meta: dict, place=lambda number: f"line {number}", label=lambda block, i, n: "",
            failed: list[str] | None = None) -> list:
    """The tables of the lines that ``items`` yields. ``head(number)`` gives a line again,
    ``place(number)`` says where it is. With ``failed``, a table that cannot be read is named there
    and the others are returned."""
    blocks, rest = _blocks(items, numbers, name)
    if blocks:
        blocks[-1].footer += rest
    blocks = _join(blocks, delimiter, head, name, failed)
    dot = comma = 0
    for block in blocks:
        for index, signs in zip(block.index, block.signs):
            dot = dot or (signs & 1 and index)
            comma = comma or (signs & 2 and index)
    if dot and comma:
        raise ValueError(f"{name}: a decimal point (line {dot}) and a decimal comma "
                         f"(line {comma}); give decimal= and delimiter=")
    tables, notes = [], []
    for i, block in enumerate(blocks, 1):
        try:
            table, lost = _table_of(block, delimiter, name, lambda number: head(number).fields,
                                    meta, label(block, i, len(blocks)))
        except ValueError as error:
            if failed is None:
                raise
            failed.append(str(error))
            continue
        if block.above:
            lost.append(f"{place(block.above[0].index)} to {place(block.above[-1].index)} hold "
                        "numbers but stand above the column names: see meta['header']")
        lost += _set_aside(block.footer, place)
        if not table:
            notes += lost
            continue
        if block.footer:
            table.meta["footer"] = [p.raw for p in block.footer]
        table.notes += lost
        if comma:
            table.meta["decimal"] = ","
        tables.append(table)
    if not tables:
        if failed:
            raise ValueError(failed[0])
        raise _NoNumbers(f"{name}: no numbers found; " + "; ".join(notes)[:500])
    tables[0].notes += notes
    return tables


# ---------------------------------------------------------------- text

def _split(line: str, delimiter: str | None) -> list[str]:
    if delimiter is None:
        return line.split()
    return next(csv.reader([line], delimiter=delimiter, skipinitialspace=True), [])


def _strip(line: str, delimiter: str | None) -> str:
    """Without blanks at the ends; a tab that separates is an empty cell and stays."""
    return line.strip(" \r\n\f\v" if delimiter == "\t" else None)


def _decimal_word(word: str) -> bool:
    """A number, perhaps with a decimal comma, and no comma at either end."""
    return word[:1] != "," and word[-1:] != "," and word.count(",") <= 1 \
        and is_number(word.replace(",", "."))


def _delimiter_of(lines: list[str], decimal: str | None, name: str) -> str | None:
    """The delimiter that splits most rows of numbers. ``lines`` hold no comments or blanks."""
    digits = [s for s in lines if any(c.isdigit() for c in s)]
    rows = [s for s in digits if is_number(re.split(r"[\t;, ]", s)[0].strip('"') or "x")] or digits
    if not rows:
        return None
    for sign in "\t;":
        if 2 * sum(sign in s for s in rows) >= len(rows):
            return sign
    blank = sum(len(s.split()) > 1 and all(map(_decimal_word, s.split())) for s in rows)
    with_comma = [s for s in rows if "," in s]
    if 2 * blank > len(rows) or 2 * len(with_comma) < len(rows) or decimal == ",":
        return None
    # "1,5" alone is a number with a decimal comma or two columns; something must decide
    if decimal == "." or any(not re.fullmatch(r"[+-]?\d+,\d+", s) for s in with_comma):
        return ","
    first = lines.index(with_comma[0])
    if any(len(_split(s, ",")) == 2 and not any(map(is_number, _split(s, ",")))
           for s in lines[:first]):                       # a header "x,y"
        return ","
    raise ValueError(f"{name}: {with_comma[0]!r} may be two columns or one number with a decimal "
                     'comma; give delimiter="," or decimal=","')


@reader("text", title="Delimited text", fallback=True,
        extensions=(".txt", ".csv", ".dat", ".tsv", ".asc", ".xy", ".xye", ".prn"))
def read_delimited(path: str | Path, delimiter: str | None = None, decimal: str | None = None,
                   comments: str | tuple[str, ...] = _COMMENTS, encoding: str | None = None,
                   skip: int = 0, limit: int = TEXT_LIMIT) -> list[Table]:
    """Tables of a text file (see the module docstring).

    delimiter : "\\t", ";", "," or None to guess it (blanks if none of these).
    decimal : "." or ","; None: the comma where the comma does not separate. Thousands separators
    are not read ("1,000" is 1).
    comments : signs, or words, that begin a comment line. encoding : overrides the detection.
    skip : so many lines at the top are header, whatever they hold.
    """
    path = Path(path)
    text = read_text(path, limit)                     # refuses large and binary files
    if encoding:
        with path.open("rb") as file:
            data = file.read(limit + 1)
        try:
            text = data.decode(encoding)
        except (UnicodeError, LookupError) as error:
            raise ValueError(f"{path.name}: cannot be read as {encoding} ({error})") from None
    if text.count("\n") > _ROWS or text.count("\r") > _ROWS:
        raise ValueError(f"{path.name}: more than {_ROWS} lines: cut it to the part you need")
    lines = text.splitlines()
    end = text[-200:]                      # kept to see whether the last line was finished
    del text
    signs = tuple(comments)
    if decimal not in (None, ".", ",") or decimal == "," == delimiter:
        raise ValueError('decimal must be "." or "," and differ from the delimiter')
    if delimiter is None:
        sample = lines[skip:skip + 2000] + lines[max(skip + 2000, len(lines) - 200):]
        sample = [s for s in map(str.strip, sample) if s and not s.startswith(signs)]
        delimiter = _delimiter_of(sample, decimal, path.name)

    def items():
        for number, raw in enumerate(lines, 1):
            raw = _strip(raw, delimiter)
            if raw.lstrip().startswith(signs) and number > skip:
                bare = raw.strip().lstrip("".join(s for s in signs if len(s) == 1)).strip()
                yield number, "comment", [], bare
                continue
            if number > skip and _RULE.match(raw):     # "-----" under the names says nothing
                continue
            try:
                fields = _split(raw, delimiter)
            except csv.Error as error:
                raise ValueError(f"{path.name}, line {number}: {error}") from None
            if number <= skip:
                yield number, "skip", fields, raw
            elif raw and any(w and not w.isspace() for w in fields):
                yield number, "line", fields, raw
            else:
                yield number, "blank", fields, raw

    def head(number):
        raw = _strip(lines[number - 1], delimiter)
        return _Head(number, _split(raw, delimiter), raw)

    numbers = _Numbers(decimal == "," if decimal else delimiter != ",")
    meta = {"delimiter": delimiter or "blanks", "decimal": "," if decimal == "," else "."}
    tables = _tables(items(), numbers, delimiter, path.name, head, meta,
                     label=lambda block, i, n: f"block {i}" if n > 1 else "")
    note_unended(end, tables)
    if decimal is None and numbers.decimals and numbers.grouped:
        tables[0].notes.append("commas were read as decimal signs (\"1,000\" is 1); if they "
                               "separate thousands, export the numbers without them")
    return tables


# ---------------------------------------------------------------- spreadsheets

def check_archive(path: Path, limit: int = LIMIT) -> None:
    """A zip archive (xlsx, npz) that would unpack to more than ``limit`` bytes is refused."""
    try:
        with zipfile.ZipFile(path) as archive:
            size = sum(i.file_size for i in archive.infolist())
    except (zipfile.BadZipFile, OSError, NotImplementedError) as error:
        raise ValueError(f"{path.name}: not a readable zip archive: {error}") from None
    if size > limit:
        raise ValueError(f"{path.name}: unpacks to {size} bytes, more than {limit}")


def _cells(path: Path, formulas: bool) -> dict[str, dict[tuple[int, int], object]]:
    """sheet -> {(row, column): value} of the filled cells."""
    import openpyxl
    with path.open("rb") as file:           # openpyxl refuses a path by its ending
        book = openpyxl.load_workbook(file, read_only=True, data_only=not formulas)
        try:
            sheets, seen = {}, 0
            for sheet in book.worksheets:
                sheet.reset_dimensions()             # the stated size of a sheet may be anything
                cells = sheets[sheet.title] = {}
                for i, row in enumerate(sheet.iter_rows(values_only=True), 1):
                    seen += 1 + len(row)
                    if seen > _VALUES // 20:
                        raise ValueError(f"{path.name}: the sheets are too large")
                    cells.update({(i, j): v for j, v in enumerate(row, 1) if v not in (None, "")})
            return sheets
        finally:
            book.close()


def _regions(cells: dict) -> list[list[tuple[int, int]]]:
    """Cells cut at empty columns, each part ordered by rows: tables that stand side by side."""
    group, last = {}, None
    for j in sorted({j for _, j in cells}):
        group[j] = group[last] if last == j - 1 else j
        last = j
    regions: dict[int, list] = {}
    for key in sorted(cells):
        regions.setdefault(group[key[1]], []).append(key)
    return [regions[g] for g in sorted(regions)]


def _cell_text(value) -> str:
    if isinstance(value, datetime.datetime | datetime.date):
        from openpyxl.utils.datetime import to_excel
        return repr(float(to_excel(value)))               # days, as the spreadsheet counts them
    return value.strip() if isinstance(value, str) else repr(value)


_ZIP, _OLE = b"PK\x03\x04", b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"


def _is_workbook(path: Path) -> bool:
    """A workbook whatever its name; else the old format or a password (an OLE file) under the
    ending of a workbook, which :func:`read_xlsx` explains."""
    with path.open("rb") as file:
        if file.read(8) == _OLE:
            return path.suffix.lower() in (".xls", ".xlsx", ".xlsm")
    with zipfile.ZipFile(path) as archive:
        return "xl/workbook.xml" in archive.namelist()


@reader("xlsx", title="Excel workbook", extensions=(".xlsx", ".xlsm"), needs="openpyxl",
        sniff=lambda head: head.startswith((_ZIP, _OLE)), probe=_is_workbook)
def read_xlsx(path: str | Path, skip: int = 0) -> list[Table]:
    """Tables of all sheets of a workbook. Formulas give the value that the file holds for them;
    dates become the day numbers of Excel. skip : so many rows at the top of every sheet are header,
    whatever they hold (for column names that are numbers)."""
    path = Path(path)
    with path.open("rb") as file:
        if file.read(8) == _OLE:
            raise ValueError(f"{path.name}: an Excel workbook in the old format (97-2003), or one "
                             "with a password, which is not read: open it in a spreadsheet and "
                             "save it as .xlsx without a password")
    from openpyxl.utils import get_column_letter
    check_archive(path)
    try:
        values, formulas = _cells(path, False), _cells(path, True)
    except ValueError:
        raise
    except Exception as error:                  # openpyxl raises many kinds for a broken file
        raise ValueError(f"{path.name}: not a readable workbook: {error!r}") from None
    tables, notes = [], []
    lost, unread, errors = [], {}, []       # what is not returned: notes, sheet -> why, errors
    gaps = []                   # tables before and after each sheet that is not wholly read
    for sheet, cells in values.items():
        found, failed, said = [], [], len(notes)
        where = f"{path.name}, sheet {sheet}"
        for (i, j), formula in formulas[sheet].items():
            if isinstance(formula, str) and formula.startswith("=") and (i, j) not in cells:
                failed.append(f"{path.name}, {sheet}!{get_column_letter(j)}{i}: the file holds no "
                              "value of this formula; open and save it in a spreadsheet")
                break
        for keys in [] if failed else _regions(cells):
            left, right = min(j for _, j in keys), max(j for _, j in keys)
            rows = sorted({i for i, _ in keys})
            if len(rows) * (right - left + 1) > _VALUES // 20:
                failed.append(f"{where}: the table is too large")
                continue
            grid = {i: [_cell_text(cells[i, j]) if (i, j) in cells else ""
                        for j in range(left, right + 1)] for i in rows}

            def items():
                previous = 0
                for i, fields in grid.items():
                    if previous and i > previous + 1:           # two empty rows: a new table
                        yield i, "blank", [], ""
                        yield i, "blank", [], ""
                    previous = i
                    yield i, "skip" if i <= skip else "line", fields, "  ".join(filter(None, fields))

            span = f"{get_column_letter(left)}{{0}}:{get_column_letter(right)}{{0}}"

            def head(number):
                return _Head(number, grid[number], "  ".join(filter(None, grid[number])))

            def place(number):
                return f"row {span.format(number)}"

            def area(block, i, n):
                return (f"{get_column_letter(left)}{block.index[0]}:"
                        f"{get_column_letter(right)}{block.index[-1]}")

            if not any(_Numbers(False)(row, i)[2] for i, row in grid.items() if i > skip):
                words = "; ".join(head(i).raw for i in grid)
                notes.append(f"sheet {sheet!r}, column {get_column_letter(left)}: no numbers, not "
                             f"returned: {words[:200]!r}")
                continue
            before = len(failed)
            try:
                part = _tables(items(), _Numbers(False), "cells", where, head, {"sheet": sheet},
                               place, area, failed)
            except _NoNumbers as error:
                notes.append(f"sheet {sheet!r}: {error}")
                continue
            except ValueError as error:
                if len(failed) == before:
                    failed.append(str(error))
                continue
            notes += [f"sheet {sheet!r}: {note}" for table in part for note in table.notes]
            for table in part:
                table.notes.clear()
            found += part
        if not cells:
            notes.append(f"sheet {sheet!r} is empty")
        for table in found:
            table.label = sheet if len(found) == 1 else f"{sheet}!{table.label}"
            tables.append(table)
        if failed:
            why = failed[0].removeprefix(where).removeprefix(f"{path.name}, ").lstrip(",: ")[:300]
            if len(failed) > 1:
                why += f" (and {len(failed) - 1} more such places)"
            what = "a table is not returned" if found else "not read"
            lost.append(f"sheet {sheet!r}: {what}: {why}")
            errors.append(failed[0])
            gaps.append((len(tables) - len(found), len(tables)))
        if not found:
            unread[sheet] = (lost[-1] if failed else
                             "; ".join(notes[said:]) or f"sheet {sheet!r} holds no numbers")[:500]
    if not tables:
        if errors:
            more = f" (and {len(errors) - 1} more sheets cannot be read)" if errors[1:] else ""
            raise ValueError(errors[0] + more)
        raise ValueError(f"{path.name}: no numbers found; " + "; ".join(notes)[:500])
    tables[0].notes += notes
    for table in tables:                # whichever table is taken, it says what is missing
        table.notes += lost
        table.unread = unread
        if gaps:
            table.sure = (gaps[0][0], len(tables) - gaps[-1][1])
    return tables


# ---------------------------------------------------------------- NumPy

def _load_npy(file, size: int, name: str) -> np.ndarray:
    """One .npy array from a stream of ``size`` bytes, after its header has been checked."""
    try:
        version = np.lib.format.read_magic(file)
        header = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                  else np.lib.format.read_array_header_2_0)
        shape, _, dtype = header(file)
        if dtype.hasobject:
            raise ValueError("it holds Python objects, which are not unpickled")
        count = int(np.prod(shape, dtype=object))
        if count > _VALUES or count * dtype.itemsize > size:
            raise ValueError(f"the header states {shape}, more than the file holds")
        file.seek(0)
        return np.lib.format.read_array(file, allow_pickle=False)
    except (ValueError, EOFError, SyntaxError, TypeError, zipfile.BadZipFile,
            NotImplementedError, RuntimeError, MemoryError, zlib.error,
            tokenize.TokenError) as error:
        raise ValueError(f"{name}: not a readable NumPy array: {error}") from None


def _array_columns(key: str, array: np.ndarray) -> list[tuple[str, np.ndarray]] | None:
    """Columns of an array of one or two dimensions; None if it holds none."""
    if array.dtype.names:
        parts = [_array_columns(n, array[n]) for n in array.dtype.names]
        return None if array.ndim != 1 or None in parts else sum(parts, [])
    if array.dtype.kind not in "fiub" + "c" or array.ndim not in (1, 2) or not array.size:
        return None
    if array.ndim == 2:
        if array.shape[1] > 10_000:
            return None
        return sum((_array_columns(f"{key or 'column'} {i + 1}", c)
                    for i, c in enumerate(array.T)), [])
    if array.dtype.kind == "c":
        return [(f"{key} real".strip(), array.real), (f"{key} imag".strip(), array.imag)]
    return [(key, array.astype(float))]


def _grouped(items: list, words: list, meta: dict, label: str = "") -> list[Table]:
    """One table for each length of the columns [(name, values, unit)]; columns of words
    [(name, list)] join the table of their length. Words of a length of their own are lost to the
    tables, so the caller names them."""
    lengths = list(dict.fromkeys(len(v) for _, v, _ in items))
    tables = []
    for n in lengths:
        names, values, units = zip(*(x for x in items if len(x[1]) == n))
        columns, units = unique_columns(names, values, units)
        text = {name if name not in columns else f"{name} 2": list(w)
                for name, w in words if len(w) == n}
        extra = f"length {n}" if len(lengths) > 1 else ""
        tables.append(Table(columns, units, dict(meta), ", ".join(x for x in (label, extra) if x),
                            text=text))
    return tables


def _words_of(array: np.ndarray) -> list[str] | None:
    """A one-dimensional array of texts as a list; None if it is something else."""
    if array.ndim != 1 or array.size < 2 or array.dtype.kind not in "SUO":
        return None
    out = plain(array) if array.size <= 100 else [
        x.decode("utf-8", errors="replace") if isinstance(x, bytes) else x for x in array.tolist()]
    return out if isinstance(out, list) and all(isinstance(x, str) for x in out) else None


def _noted(tables: list[Table], not_read: list[str], words: list) -> list[Table]:
    """Name in the first table everything that no table holds."""
    lengths = {len(t) for t in tables}
    lost = not_read + [f"{name} (words, {len(w)} of them)" for name, w in words
                       if len(w) not in lengths]
    if lost:
        tables[0].notes.append("not read into a table: " + ", ".join(lost[:50])
                               + (" ..." if len(lost) > 50 else ""))
    return tables


def _arrays_to_tables(arrays: dict[str, np.ndarray], name: str) -> list[Table]:
    items, words, meta, not_read = [], [], {}, []
    for key, array in arrays.items():
        if array.ndim == 0 and array.dtype.kind in "fiubU":
            meta[key] = array.item()
        elif columns := _array_columns(key, array):
            for column, values in columns:
                short, unit = name_unit(column)
                items.append((short, values, unit))
        elif (texts := _words_of(array)) is not None:
            words.append((key, texts))
        else:
            not_read.append(f"{key} {array.shape} {array.dtype}")
    if not items:
        raise ValueError(f"{name}: no numeric arrays of one or two dimensions")
    return _noted(_grouped(items, words, meta), not_read, words)


@reader("npy", title="NumPy array", extensions=(".npy",),
        sniff=lambda head: head.startswith(b"\x93NUMPY"))
def read_npy(path: str | Path) -> list[Table]:
    """A saved array: the columns of an (N, m) array, or the fields of a structured one."""
    path = Path(path)
    with path.open("rb") as file:
        array = _load_npy(file, path.stat().st_size, path.name)
        more = bool(file.read(1))
    tables = _arrays_to_tables({"": array}, path.name)
    if more:
        tables[0].notes.append("the file holds more bytes than its array: only the first array is "
                               "read (is the header damaged?)")
    return tables


@reader("npz", title="NumPy archive", extensions=(".npz",))
def read_npz(path: str | Path) -> list[Table]:
    """Arrays of an archive; those of equal length are the columns of one table."""
    path = Path(path)
    check_archive(path)
    arrays, total = {}, 0
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            try:
                with archive.open(info) as member:
                    array = _load_npy(member, info.file_size, f"{path.name}: {info.filename}")
            except (zipfile.BadZipFile, RuntimeError, NotImplementedError, OSError,
                    zlib.error) as error:
                raise ValueError(f"{path.name}: {info.filename}: {error}") from None
            total += array.size
            if total > _VALUES:
                raise ValueError(f"{path.name}: more than {_VALUES} numbers")
            arrays[info.filename.removesuffix(".npy")] = array
    return _arrays_to_tables(arrays, path.name)


# ---------------------------------------------------------------- HDF5

def plain(value):
    """An HDF5 attribute or scalar as str, float, int or a list of them; None if it is neither."""
    value = np.asarray(value)
    if value.size > 100 or value.dtype.kind not in "fiubSUO":
        return None
    out = value.tolist()

    def text(x):
        if isinstance(x, list):
            return [text(y) for y in x]
        if isinstance(x, bytes):
            return x.decode("utf-8", errors="replace")
        return x if isinstance(x, str | int | float) else str(x)

    out = text(out)
    return out[0] if isinstance(out, list) and len(out) == 1 else out


def _walk_hdf5(file, name: str):
    """(path, group) of every group, following only the hard links of this file."""
    import h5py
    stack, seen = [("/", file["/"])], set()
    while stack:
        where, group = stack.pop()
        if group.id in seen:
            continue
        seen.add(group.id)
        if len(seen) > 10_000:
            raise ValueError(f"{name}: more than 10000 groups")
        yield where, group
        for key in reversed(list(group)):
            if not hdf5_elsewhere(group, key) \
                    and group.get(key, getclass=True) is h5py.Group:
                stack.append((f"{where.rstrip('/')}/{key}", group[key]))


@reader("hdf5", title="HDF5 or NeXus file", fallback=True, needs="h5py",
        extensions=(".h5", ".hdf5", ".he5", ".nxs"),
        sniff=lambda head: head.startswith(b"\x89HDF\r\n\x1a\n"))
def read_hdf5(path: str | Path) -> list[Table]:
    """The one-dimensional datasets of every group, those of equal length together.

    Scalars, texts and attributes of the group go to ``meta``; what is not returned is named in the
    ``notes`` of the first table, with their shapes (2-D data, links, data stored elsewhere).
    """
    import h5py
    path = Path(path)
    tables, total, lost, all_words = [], 0, [], []
    with hdf5_errors(path):
        check_heaps(path)
        sys.audit("starkfield.h5py", str(path), "r")      # opened in C
        with h5py.File(path, "r") as file:
            for where, group in _walk_hdf5(file, path.name):
                items, words, meta, not_read = [], [], {}, []
                for key, value in group.attrs.items():
                    if (value := plain(value)) is not None:
                        meta[key] = value
                for key in group:
                    if (why := hdf5_elsewhere(group, key)) == "a link":
                        not_read.append(f"{key} ({why})")
                        continue
                    if group.get(key, getclass=True) is not h5py.Dataset:
                        continue
                    data = group[key]
                    if why or data.shape is None:
                        not_read.append(f"{key} (stored elsewhere or empty)")
                    elif data.ndim == 1 and data.size > 1 and data.dtype.kind in "fiub":
                        total += data.size
                        if total > _VALUES:
                            raise ValueError(f"{path.name}: more than {_VALUES} numbers")
                        unit = plain(data.attrs.get("units", data.attrs.get("unit", "")))
                        items.append((key, data[()], str(unit or "")))
                    elif data.ndim == 1 and 1 < data.size <= 1_000_000 \
                            and (h5py.check_string_dtype(data.dtype) or data.dtype.kind == "S") \
                            and data.dtype.itemsize <= 1000 \
                            and (texts := _words_of(data[()])) is not None:
                        words.append((key, texts))
                    elif data.size == 1 and data.dtype.itemsize <= 10_000 \
                            and (value := plain(data[()])) is not None:
                        meta[key] = value
                    else:
                        not_read.append(f"{key} {data.shape} {data.dtype}")
                prefix = where.rstrip("/") + "/"
                lost += [prefix + x for x in not_read]
                lengths = {len(v) for _, v, _ in items}
                all_words += [(prefix + n, w) for n, w in words if len(w) not in lengths]
                if items:
                    tables += _grouped(items, words, meta, where)
    if not tables:
        raise ValueError(f"{path.name}: no one-dimensional numeric datasets")
    lost += [f"{n} (words, {len(w)} of them)" for n, w in all_words]
    return _noted(tables, lost, [])
