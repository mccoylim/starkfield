# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Limits and small helpers shared by the optical and neutron readers.

The limits hold per file, not per block or entry, and are checked before the arrays are made. With
them the largest file that is accepted needs less than about 1 GB of memory.
"""
from __future__ import annotations

import contextlib
import functools
import inspect
import mmap
import stat
from pathlib import Path

import numpy as np

MAX_BYTES = 256 << 20            # largest binary file read into memory
MAX_TEXT = 64 << 20              # largest text file
MAX_TOKENS = 8_000_000           # most fields (blank, comma or semicolon separated) of a text file
MAX_POINTS = 5_000_000           # most data points of all tables of one file
MAX_TABLES = 10_000              # most tables of one file

AIR_OR_VACUUM = "the file does not say whether wavelengths are in air or vacuum"
UNENDED = ("the file does not end with a line break: if it was cut off, its last number may be "
           "shorter than it was written")
_SEPARATOR = np.isin(np.arange(256), list(b" \t\r\n,;"))


def read_bytes(path, limit: int | None = None) -> bytes:
    """The whole file, refused if it is larger than ``limit`` (MAX_BYTES) or grows while read."""
    path = Path(path)
    limit = MAX_BYTES if limit is None else limit
    status = path.stat()
    if not stat.S_ISREG(status.st_mode):            # a pipe has no size to compare with
        return path.read_bytes()
    size = status.st_size
    if size > limit:                                # read(limit) would reserve all of it at once
        raise ValueError(f"{path.name}: larger than {limit >> 20} MB, more than is read here: cut "
                         "it, or export a smaller part of the data")
    with path.open("rb") as file:
        data = file.read(size + 1)
    if len(data) > size:
        raise ValueError(f"{path.name}: the file grew while it was read; if it is still being "
                         "written, read it again when it is complete")
    return data


def note_unended(text: str, tables) -> None:
    """A note on the last table if the last line holds numbers and has no line break: the sign of
    a file that was cut off inside that line."""
    if tables and text and text[-1] not in "\r\n" \
            and any(c.isdigit() for c in text[-200:].splitlines()[-1]):
        tables[-1].notes.append(UNENDED)


def read_text(path) -> str:
    """The file as text: UTF-8, UTF-16 with a byte order mark, else Latin-1 (old instrument
    programs); line ends become ``\\n``."""
    data = read_bytes(path, MAX_TEXT)
    separator = _SEPARATOR[np.frombuffer(data, np.uint8)]
    if np.count_nonzero(separator[:-1] & ~separator[1:]) >= MAX_TOKENS:
        raise ValueError(f"{Path(path).name}: more than {MAX_TOKENS} fields: cut it to the part "
                         "you need")
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = data.decode("utf-16", errors="replace")
        return text.replace("\r\n", "\n").replace("\r", "\n")
    try:
        if len(data) > 16 << 20:       # one wide character would make all of it four bytes wide
            raise UnicodeDecodeError("utf-8", b"", 0, 1, "")
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.removeprefix(b"\xef\xbb\xbf").decode("latin-1")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def check_points(path, n: int) -> int:
    """``n`` if it is a believable number of points of one file, else ValueError."""
    if not 0 < n <= MAX_POINTS:
        raise ValueError(f"{Path(path).name}: {n} points declared (1 to {MAX_POINTS} allowed)")
    return int(n)


def check_tables(path, n: int) -> int:
    if n > MAX_TABLES:
        raise ValueError(f"{Path(path).name}: more than {MAX_TABLES} tables")
    return n


def number(path, text: str) -> float:
    """``float`` with the file name in the message."""
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"{Path(path).name}: {text[:30]!r} is not a number") from None


def keep(meta: dict, key: str, value: str) -> None:
    """A header entry; a key that comes again is appended, not overwritten."""
    meta[key] = f"{meta[key]}; {value}" if key in meta else value


def only_value_error(function):
    """Whatever a damaged file provokes in a reader is reported as ValueError."""
    signature = inspect.signature(function)

    @functools.wraps(function)
    def wrapper(path, *args, **kwargs):
        signature.bind(path, *args, **kwargs)          # a wrong option stays a TypeError
        try:
            tables = function(path, *args, **kwargs)
        except (ValueError, FileNotFoundError, PermissionError, IsADirectoryError):
            raise
        except Exception as error:
            raise ValueError(f"{Path(path).name}: damaged or unsupported file "
                             f"({type(error).__name__}: {error})") from None
        for table in tables:
            if "wavelength" in table.columns:
                table.notes.append(AIR_OR_VACUUM)
        return tables
    return wrapper


def check_heaps(path) -> None:
    """Refuse an HDF5 file with a damaged global heap (where variable length strings live).

    libhdf5 loops forever, out of reach of Python, on a heap object that does not advance
    (H5HG__cache_heap_deserialize). Heaps are found by their signature; lengths are of 8 bytes, as
    HDF5 writes them by default. Call it before the file is opened.
    """
    path = Path(path)
    if not path.stat().st_size:
        return
    with path.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
        at = data.find(b"GCOL\x01\0\0\0")
        while at >= 0:
            end = at + int.from_bytes(data[at + 8:at + 16], "little")
            pos = at + 16
            while pos + 16 <= min(end, len(data)):
                index = int.from_bytes(data[pos:pos + 2], "little")
                length = int.from_bytes(data[pos + 8:pos + 16], "little")
                step = length if index == 0 else 16 + (length + 7 & ~7)
                if not 16 <= step <= end - pos:
                    raise ValueError(f"{path.name}: damaged HDF5 global heap")
                pos += step
            at = data.find(b"GCOL\x01\0\0\0", at + 8)


@contextlib.contextmanager
def hdf5_errors(path: Path):
    """What h5py and libhdf5 raise for a damaged file, while it is opened or read inside the
    ``with`` block, is a ValueError that names the file."""
    try:
        yield
    except (PermissionError, IsADirectoryError, FileNotFoundError):
        raise                                                        # these name the file
    except (OSError, RuntimeError, KeyError, TypeError, ValueError) as error:
        if str(error).startswith(path.name):                         # one of our own sentences
            raise
        raise ValueError(f"{path.name}: not a readable HDF5 file ({error})") from None


def hdf5_elsewhere(group, key: str) -> str:
    """Why ``group[key]`` of an HDF5 file must not be read: only the file itself is read, so links
    to other places (soft or external) and data stored in other files are out. "" if it may."""
    import h5py
    if group.get(key, getclass=True, getlink=True) is not h5py.HardLink:
        return "a link"
    if group.get(key, getclass=True) is h5py.Dataset:
        data = group[key]
        if data.external or data.is_virtual:
            return "stored elsewhere"
    return ""
