# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Measured data from instrument files.

``read(path)`` recognises the format and returns a :class:`Table`: named columns, their units and
the header. ``formats()`` lists what is known. A laboratory adds its own format in a few lines::

    from starkfield.readers import Table, reader

    @reader("our-lock-in", extensions=(".lia",), title="Lock-in sweeps of our laboratory")
    def read_lock_in(path):
        ...
        return [Table({"field": b, "signal": v}, {"field": "T", "signal": "V"})]

An installed package offers its readers to every program that uses starkfield through the entry-point
group ``starkfield.readers``; each entry point names a module that registers readers when imported.

A reader keeps everything it cannot read as a number, and says so: columns of words are in
``Table.text``, and ``Table.notes`` tells what was set aside or assumed.

A reader never guesses physics. It reports the columns and units that the file states, and an empty
unit where the file states none; which column is the energy, and in which unit, is chosen later.
"""
from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from importlib import import_module, metadata
from pathlib import Path

import numpy as np

from .._question import Question, offer

log = logging.getLogger(__name__)

__all__ = ["Table", "Format", "reader", "read", "read_all", "formats", "detect"]

#: Modules of this package that register readers.
_BUILT_IN: tuple[str, ...] = (
    "optical",
    "neutron",
    "text",
    "magnetic",
)
_HEAD = 8192                                             # bytes that a ``sniff`` function gets


@dataclass(eq=False)
class Table:
    """One measured curve or map: columns of equal length, as they stand in the file.

    columns : name -> 1-D float array; a map is in long form, one row per point, nan where a value
        is missing. units : name -> unit as written in the file, "" if it states none.
    text : name -> list of str, columns of words (sample names, times, comments), as long as the
        numeric ones. notes : plain sentences on what a reader set aside or assumed.
    meta : header values (str, float, int or lists of them). label : which part of the file this is
        (sheet, scan, frame), "" if there is only one. source, format : file name without its
        folder, and the name of the reader; filled in by :func:`read_all`.
    masks : what is known of how the file writes a pixel that was not measured, a sentence or "".
        Part of the question about points 0 +- 0; nothing is decided from it.
    pixels : of a map of detectors and energies, per row, "detector" (its number) and "dead" (the
        detector is 0 +- 0 at every energy of the file).
    unread : name of a part of the file that no table holds (a sheet of a workbook) -> why.
    sure : None, or how many tables from the start and from the end have the numbers that they would
        have if all of the file had been read.
    """

    columns: dict[str, np.ndarray]
    units: dict[str, str] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    label: str = ""
    source: str = ""
    format: str = ""
    text: dict[str, list[str]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    unread: dict[str, str] = field(default_factory=dict)
    sure: tuple[int, int] | None = None
    masks: str = ""
    pixels: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self):
        with np.errstate(invalid="ignore"):             # a signalling nan of a damaged file
            self.columns = {str(n): np.asarray(c, float) for n, c in self.columns.items()}
        if not self.columns or any(c.ndim != 1 for c in self.columns.values()):
            raise ValueError("a table needs one-dimensional columns")
        self.text = {str(n): [str(w) for w in c] for n, c in self.text.items()}
        self.notes = [str(n) for n in self.notes]
        if len({len(c) for c in [*self.columns.values(), *self.text.values()]}) != 1:
            raise ValueError("the columns of a table must have the same length")
        if both := set(self.text) & set(self.columns):
            raise ValueError(f"columns of numbers and of words: {', '.join(sorted(both))}")
        if unknown := set(self.units) - set(self.columns):
            raise ValueError(f"units for unknown columns: {', '.join(sorted(unknown))}")
        self.units = {n: str(self.units.get(n, "")) for n in self.columns}

    def __len__(self) -> int:
        return len(next(iter(self.columns.values())))

    def __getitem__(self, name: str) -> np.ndarray:
        try:
            return self.columns[name]
        except KeyError:
            raise KeyError(f"no column {name!r}; there are {', '.join(self.columns)}") from None


@dataclass(frozen=True)
class Format:
    """A registered reader. ``function(path, **options)`` returns a list of tables; ``sniff(head)``
    says from the first bytes of a file whether it has this format, and ``probe(path)``, where the
    first bytes cannot tell (HDF5), looks into a file that fits them; ``needs`` names the optional
    package that the reader imports."""

    name: str
    title: str
    function: Callable[..., list[Table]]
    extensions: tuple[str, ...] = ()
    sniff: Callable[[bytes], bool] | None = None
    needs: str = ""
    fallback: bool = False             # yields to any other format that fits
    probe: Callable[[Path], bool] | None = None


_FORMATS: dict[str, Format] = {}
_loaded = _loading = False
_lock = threading.RLock()                       # re-entrant: a module being loaded may ask too


def reader(name: str, *, title: str = "", extensions: tuple[str, ...] = (),
           sniff: Callable[[bytes], bool] | None = None, needs: str = "",
           replace: bool = False, fallback: bool = False,
           probe: Callable[[Path], bool] | None = None) -> Callable:
    """Decorator that registers ``function(path, **options) -> list[Table]`` as format ``name``."""
    def register(function):
        if name in _FORMATS and not replace:
            raise ValueError(f"the format {name!r} exists; use replace=True to replace it")
        endings = tuple(e.lower() for e in extensions)
        if wrong := [e for e in endings if not e.startswith(".")]:
            raise ValueError(f"an extension starts with a dot: {', '.join(wrong)}")
        _FORMATS[name] = Format(name, title or name, function, endings, sniff, needs, fallback,
                                probe)
        return function
    return register


def _load() -> None:
    """Import the built-in readers and those of installed packages, once; other threads wait."""
    global _loaded, _loading
    if _loaded:
        return
    with _lock:
        if _loaded or _loading:
            return
        _loading = True
        try:
            for module in _BUILT_IN:
                import_module(f"{__name__}.{module}")
            for entry in metadata.entry_points(group="starkfield.readers"):
                try:
                    entry.load()
                except Exception as error:     # a broken add-on must not take the others with it
                    log.warning("the readers of %s could not be loaded: %s", entry.value, error)
            _loaded = True
        finally:
            _loading = False


def formats() -> Mapping[str, Format]:
    """All known formats by name."""
    _load()
    return dict(_FORMATS)


def _fits(format: Format, path: Path) -> bool:
    """What the probe of a format says; if it cannot look (h5py missing, damaged file), the
    extension decides."""
    if format.probe is None:
        return True
    try:
        return format.probe(path)
    except Exception:
        return path.suffix.lower() in format.extensions


def detect(path: str | Path) -> list[str]:
    """Names of the formats that fit the file: by its content, else by its extension."""
    path = Path(path)
    suffix = path.suffix.lower()
    known = formats().values()
    with path.open("rb") as file:
        head = file.read(_HEAD)
    if head[:2] in (b"\xff\xfe", b"\xfe\xff"):                    # sniff the text of UTF-16
        head = head.decode("utf-16", errors="replace").encode("utf-8")
    head = head.removeprefix(b"\xef\xbb\xbf")                       # and not the byte order mark
    found = [f for f in known if f.sniff and f.sniff(head) and _fits(f, path)]
    if found:
        found = [f for f in found if suffix in f.extensions] or found
    else:                       # a format that looks at the content has already said no
        found = [f for f in known if suffix in f.extensions]
        found = [f for f in found if not f.sniff] or found
    return [f.name for f in ([f for f in found if not f.fallback] or found)]


def read_all(path: str | Path, format: str | None = None, **options) -> list[Table]:
    """Every table (scan, sheet, frame) of a file. ``options`` go to the reader."""
    path = Path(path)
    if format is None:
        found = detect(path)
        if len(found) != 1:
            hint = f"it could be {', '.join(found)}" if found else "its format is not recognised"
            raise ValueError(f"{path.name}: {hint}; give format=, one of {', '.join(formats())}")
        format = found[0]
    elif format not in formats():
        raise ValueError(f"unknown format {format!r}; known are {', '.join(formats())}")
    tables = _FORMATS[format].function(path, **options)
    if not tables:
        raise ValueError(f"{path.name}: no data found")
    for table in tables:
        table.source, table.format = path.name, format
    return tables


def _holds(tables: list[Table], number: int) -> bool:
    """Whether ``number`` counts over no part of the file that could not be read."""
    sure = tables[0].sure
    return sure is None or 0 <= number < sure[0] or -sure[1] <= number < 0


def _part_name(tables: list[Table], index: int) -> int | str:
    """What to give as ``part`` for ``tables[index]``: its number, or its label where not certain."""
    return index if _holds(tables, index) else tables[index].label


def _part_answer(tables: list[Table], index: int) -> str:
    """_part_name as the word of --set, which reads 2 as a number and not as a label."""
    label = tables[index].label
    try:
        json.loads(label)
    except ValueError:
        if label:
            return label
    return str(_part_name(tables, index))


def _uncertain(tables: list[Table], number) -> str:
    names = ", ".join(repr(t.label) for t in tables[:20])
    return (f"part {number} is not certain: it counts over a sheet that is not wholly read; give "
            f"the name of the table, one of {names}")


def read(path: str | Path, format: str | None = None, part: int | str | None = None,
         **options) -> Table:
    """One table of a file; ``part`` is its number (from 0) or label if the file holds several."""
    tables = read_all(path, format, **options)
    if part is None:
        if len(tables) > 1:
            names = ", ".join(t.label or str(i) for i, t in enumerate(tables[:20]))
            raise Question(f"{Path(path).name} holds {len(tables)} tables; choose part= from "
                           + names, offer("part", {_part_answer(tables, i): f"table {i} of the file"
                                                   for i in range(min(len(tables), 50))}))
        return tables[0]
    if isinstance(part, str):
        found = [t for t in tables if t.label == part]
        if not found and part in tables[0].unread:
            raise ValueError(f"{Path(path).name}: {tables[0].unread[part]}")
        if len(found) != 1:
            raise ValueError(f"{len(found)} tables are called {part!r}")
        return found[0]
    if not _holds(tables, part):
        raise ValueError(f"{Path(path).name}: {_uncertain(tables, part)}")
    if not -len(tables) <= part < len(tables):
        raise ValueError(f"{Path(path).name} holds {len(tables)} tables; there is no part {part}")
    return tables[part]
