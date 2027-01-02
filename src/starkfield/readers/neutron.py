# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Readers of neutron scattering files.

Time-of-flight data: NXspe (``nxspe``), ISIS/Mantid ASCII SPE (``isis-spe``, with a ``.phx`` or
``.par`` detector file), processed Mantid NeXus (``mantid-nxs``), DAVE group files (``dave-grp``).
Triple-axis scans: ILL ASCII (``ill-tas``), SPICE (``spice``), NIST ICE (``nist-ice``).

Two-dimensional data are in long form, one row per detector and energy, with columns "Q" or
"angle" (degrees, the scattering angle 2 theta), "E" (energy transfer, neutron energy loss
positive), "I" and "dI"; masked points are nan.

HDF5 files are read by libhdf5, which can fail on damaged files in ways Python cannot catch: one
such endless loop (a damaged global heap) is checked for before the file is opened; others may
exist.
"""
from __future__ import annotations

import re
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from scipy import constants as _c

from . import Table, reader
from ._util import (
    MAX_POINTS,
    check_heaps,
    check_points,
    check_tables,
    hdf5_elsewhere,
    hdf5_errors,
    keep,
    note_unended,
    number,
    only_value_error,
    read_text,
)

#: E = HBAR2_2M k**2 for a neutron: meV for k in 1/angstrom (2.0721).
HBAR2_2M = _c.hbar**2 / (2 * _c.m_n) / (1e-3 * _c.e) / 1e-20
_HDF5 = b"\x89HDF\r\n\x1a\n"


def momentum_transfer(angle, energy, ei=None, ef=None) -> np.ndarray:
    """|Q| in 1/angstrom for the scattering angle 2 theta (degrees) and the energy transfer
    E = Ei - Ef (meV), given the incident energy ei (direct geometry) or the final energy ef
    (indirect geometry); nan where the other energy would be negative.

    Q**2 = ki**2 + kf**2 - 2 ki kf cos(2 theta) with E = hbar**2 k**2 / 2 m.
    """
    if (ei is None) == (ef is None):
        raise ValueError("give either ei or ef")
    energy = np.asarray(energy, float)
    incident = ei if ef is None else ef + energy
    final = ei - energy if ef is None else ef
    with np.errstate(invalid="ignore"):
        ki, kf = np.sqrt(incident / HBAR2_2M), np.sqrt(final / HBAR2_2M)
        q2 = ki**2 + kf**2 - 2 * ki * kf * np.cos(np.radians(angle))
        return np.sqrt(np.maximum(q2, 0.0))


def _centres(path, edges, n: int) -> np.ndarray:
    """Bin centres from ``n`` + 1 boundaries, or the ``n`` points themselves."""
    edges = np.asarray(edges, float)
    if len(edges) == n + 1:
        return 0.5 * (edges[1:] + edges[:-1])
    if len(edges) == n:
        return edges
    raise ValueError(f"{path.name}: {len(edges)} axis values for {n} points")


def _pixels(table: Table, signal, error, masks: str) -> None:
    """Say which rows of a long form belong to one detector, and what is known of how the format
    writes masked pixels (both go into the question about points 0 +- 0)."""
    zero = (signal == 0) & (error == 0)
    dead = zero.any(1) & (zero | ~np.isfinite(signal)).all(1)
    table.masks = masks
    table.pixels = {"detector": np.repeat(np.arange(len(signal)), signal.shape[1]),
                    "dead": np.repeat(dead, signal.shape[1])}


def _map(axis, unit, values, e, signal, error, ei=None, ef=None, meta=None, label="",
         extra=None) -> Table:
    """Long form of an array (len(values), len(e)); |Q| is added to angles if Ei or Ef is known
    (ef may be one value per row). extra : more columns of one value per row."""
    columns = {axis: np.repeat(values, len(e))}
    units = {axis: unit}
    columns["E"], units["E"] = np.tile(e, len(values)), "meV"
    if axis == "angle" and (ei or ef is not None):
        if ef is not None:
            ef = np.repeat(np.broadcast_to(ef, len(values)), len(e))
        columns["Q"] = momentum_transfer(columns["angle"], columns["E"], ei, ef)
        units["Q"] = "1/angstrom"
    columns["I"], columns["dI"] = signal.ravel(), error.ravel()
    for name, column in (extra or {}).items():
        columns[name], units[name] = np.repeat(column[0], len(e)), column[1]
    meta = {**(meta or {}), "_second": [axis]}                            # see _curves
    return Table(columns, units, meta=meta, label=label)


# ----------------------------------------------------------------------------- ISIS SPE

def _is_isis_spe(head: bytes) -> bool:
    return re.match(rb"[ \t]{0,8}\d+[ \t]+\d+[ \t]*\r?\n###", head) is not None


def _detector_angles(path: Path) -> np.ndarray:
    """Scattering angles of a PHX (third column) or PAR (second column) detector file."""
    column = {".phx": 2, ".par": 1}.get(path.suffix.lower())
    if column is None:
        raise ValueError(f"{path.name}: a detector file is a .phx or .par file")
    lines = [s.split() for s in read_text(path).split("\n") if s.strip()]
    if not lines or len(lines[0]) != 1 or not lines[0][0].isdigit() \
            or int(lines[0][0]) != len(lines) - 1:
        raise ValueError(f"{path.name}: the first line must be the number of detectors")
    if any(len(row) <= column for row in lines[1:]):
        raise ValueError(f"{path.name}: short detector line")
    return np.array([number(path, row[column]) for row in lines[1:]])


@reader("isis-spe", title="ISIS/Mantid ASCII SPE", extensions=(".spe",), sniff=_is_isis_spe)
@only_value_error
def read_isis_spe(path, detectors=None, ei: float | None = None) -> list[Table]:
    """ASCII SPE: S(detector, E) with errors on a common energy grid.

    detectors : a ``.phx`` or ``.par`` file that gives the scattering angle of every detector; the
    grid inside the SPE file is often only the detector number. ei : incident energy (meV), which
    the file does not hold (an ISIS SPE file is a direct-geometry reduction); with it and the
    angles a column "Q" is added. Values of -1e20 or less
    are masked points.

    Layout as written and read by Mantid (SaveSPE, LoadSPE, SavePHX, SavePAR;
    https://github.com/mantidproject/mantid): fields of 10 characters, 8 to a line. Tested on a
    real-format file of https://github.com/neutronpy/neutronpy (MIT).
    """
    path = Path(path)
    text = read_text(path)
    lines = text.split("\n")
    header = re.match(r"\s*(\d+)\s+(\d+)\s*$", lines[0])
    if not header:
        raise ValueError(f"{path.name}: the first line must hold detectors and energy bins")
    ndet, ne = int(header[1]), int(header[2])
    check_points(path, ndet * ne)
    blocks: list[tuple[str, list[float]]] = []
    for line in lines[1:]:
        if line.startswith("###"):
            blocks.append((line[3:].strip(), []))
        elif line.strip():
            if not blocks:
                raise ValueError(f"{path.name}: a '###' line is missing")
            line = line.rstrip()
            blocks[-1][1].extend(number(path, line[i:i + 10]) for i in range(0, len(line), 10))
    if len(blocks) != 2 + 2 * ndet:
        raise ValueError(f"{path.name}: truncated or damaged ({len(blocks)} blocks)")
    (grid, first), (_, energies) = blocks[0], blocks[1]
    if any(len(values) != ne for _, values in blocks[2:]) or len(energies) != ne + 1:
        raise ValueError(f"{path.name}: a block has the wrong number of values")
    signal = np.array([v for _, v in blocks[2::2]])
    error = np.array([v for _, v in blocks[3::2]])
    masked = signal <= -1e20
    signal[masked], error[masked] = np.nan, np.nan

    values = np.array(first[:ndet + 1])
    if len(values) < ndet:
        raise ValueError(f"{path.name}: the first grid is too short")
    meta, notes = {"grid": grid}, []
    if detectors is not None:
        angles = _detector_angles(Path(detectors))
        if len(angles) != ndet:
            raise ValueError(f"{path.name}: {ndet} detectors, but {len(angles)} in the file of them")
        axis, unit, values = "angle", "deg", angles
        notes.append(f"scattering angles from {Path(detectors).name}; the grid of the SPE file "
                     "itself is not kept")
    else:
        counted = np.array_equal(values, np.arange(len(values)) + 0.5)
        if len(values) == ndet + 1:
            values = 0.5 * (values[1:] + values[:-1])
        if "Q" in grid:
            axis, unit = "Q", "1/angstrom"
        elif "Phi" in grid and not counted:
            axis, unit = "angle", "deg"
        else:
            axis, unit = ("detector" if counted else "x"), ""
    if ei is not None:
        meta["Ei"] = float(ei)
    table = _map(axis, unit, values, _centres(path, energies, ne), signal, error, ei, meta=meta)
    table.notes += notes
    _pixels(table, signal, error, "An SPE file from Mantid holds masked detectors as "
            "-1e30; pixels that counted nothing and bins masked with MaskBins are both 0 0.")
    note_unended(text, [table])
    return [table]


# ----------------------------------------------------------------------------- HDF5

@contextmanager
def _hdf5(path):
    """The open file. What h5py raises for a damaged one, while it is opened or while it is read
    inside the ``with`` block, is a ValueError that names the file."""
    try:
        import h5py
    except ImportError:
        raise ValueError(f"{path.name}: reading it needs h5py (pip install h5py)") from None
    with hdf5_errors(path):
        check_heaps(path)
        sys.audit("starkfield.h5py", str(path), "r")      # opened in C
        with h5py.File(path, "r") as file:
            yield file


def _child(path, group, name: str):
    """``group[name]``, None if it is missing. Only the file itself is read: a link to another
    place (soft or external) and data stored in other files are refused."""
    import h5py
    node = group
    for part in name.split("/"):
        if not isinstance(node, h5py.Group):
            return None
        if node.get(part, getlink=True) is None:
            return None
        if why := hdf5_elsewhere(node, part):
            raise ValueError(f"{path.name}: {node.name}/{part} is {why}; it is not read")
        node = node[part]
    if isinstance(node, h5py.Dataset):
        chunk = int(np.prod(node.chunks, dtype=float)) if node.chunks else 0
        if max(chunk, 1) * node.dtype.itemsize > 8 * MAX_POINTS:
            raise ValueError(f"{path.name}: {node.name} has too large a block to read")
    return node


def _size(path, item) -> int:
    """Number of elements of a numeric dataset, checked against the limit."""
    if not hasattr(item, "shape"):
        raise ValueError(f"{path.name}: {item.name} is not a dataset")
    size = 1
    for n in item.shape if item.shape is not None else (0,):
        size *= int(n)
    check_points(path, size)
    if item.dtype.kind not in "fiu":
        raise ValueError(f"{path.name}: {item.name} is not numeric")
    return size


def _dataset(path, group, name) -> np.ndarray:
    """A numeric array of a group, its size checked before it is read."""
    item = _child(path, group, name)
    if not hasattr(item, "shape"):
        raise ValueError(f"{path.name}: {group.name}/{name} is missing")
    _size(path, item)
    return np.asarray(item[()], float)


def _string(value) -> str:
    value = np.ravel(value)[0] if np.size(value) else ""
    return value.decode("latin-1") if isinstance(value, bytes) else str(value)


def _text(path, group, name) -> str:
    item = _child(path, group, name)
    if not hasattr(item, "shape") or item.size != 1 or item.dtype.itemsize > 100_000:
        return ""
    return _string(item[()]).strip()


def _others(entry, used: tuple[str, ...]) -> tuple[dict, str]:
    """What an entry holds besides the datasets ``used``: single values by path, and a sentence
    that names the rest (at most 200 objects are looked at)."""
    import h5py
    single, rest, stack, seen = {}, [], [("", entry)], 0
    while stack and seen < 200:
        prefix, group = stack.pop()
        for key in group:
            seen += 1
            name = prefix + key
            if seen > 200:
                break
            if name in used:
                continue
            if why := hdf5_elsewhere(group, key):
                rest.append(f"{name} ({why})")
                continue
            item = group[key]
            if isinstance(item, h5py.Group):
                stack.append((name + "/", item))
            elif isinstance(item, h5py.Dataset) and item.shape is not None \
                    and item.size == 1 and item.dtype.kind in "fiuSO" \
                    and item.dtype.itemsize <= 10_000 and item.chunks is None:
                value = item[()]
                single[name] = _string(value) if item.dtype.kind in "SO" \
                    else np.ravel(value)[0].item()
            else:
                rest.append(name)
    more = " and more" if stack or len(rest) > 30 else ""
    return single, f"not read: {', '.join(rest[:30])}{more}" if rest else ""


def _geometry(path, entry, fixed: np.ndarray, spectra: int, stated: str | None):
    """(ei, ef, note) of an NXspe entry: what the fixed energy is and so how to get |Q|."""
    good = bool(np.all(np.isfinite(fixed) & (fixed > 0)))
    if stated == "indirect":
        if good and fixed.size in (1, spectra):
            ef = float(fixed[0]) if fixed.size == 1 else fixed
            return None, ef, "indirect geometry as stated by the user: fixed_energy is Ef"
        return None, None, "no Q: fixed_energy does not give one final energy per spectrum"
    if not good or fixed.size != 1:
        return None, None, f"no Q: fixed_energy holds {fixed.size} value(s), no single energy"
    if stated == "direct":
        return float(fixed[0]), None, "direct geometry as stated by the user: fixed_energy is Ei"
    # Mantid's SaveNXSPE writes a Fermi chopper with the incident energy for direct geometry only
    chopper = _child(path, entry, "instrument/fermi/energy")
    if chopper is not None and np.isclose(_dataset(path, entry, "instrument/fermi/energy"),
                                          fixed[0], rtol=1e-4).all():
        return float(fixed[0]), None, "direct geometry (the file has a Fermi chopper energy)"
    return None, None, ("no Q: the file does not say whether fixed_energy is the incident or the "
                        "final energy; give geometry='direct' or geometry='indirect'")


_MANTID_ENTRY = "mantid_workspace"


def _is_nxspe(path, name: str, entry) -> bool:
    return hasattr(entry, "keys") and _text(path, entry, "definition").upper() == "NXSPE"


def _is_mantid(path, name: str, entry) -> bool:
    return name.startswith(_MANTID_ENTRY)


def _holds(path, kind) -> bool:
    """Whether a top-level entry of an HDF5 file is of a kind; for ``detect``."""
    path = Path(path)
    with _hdf5(path) as file:
        return any(kind(path, name, file[name]) for name in file
                   if not hdf5_elsewhere(file, name))


@reader("nxspe", title="NXspe (NeXus)", extensions=(".nxspe",), needs="h5py",
        sniff=lambda head: head.startswith(_HDF5), probe=lambda path: _holds(path, _is_nxspe))
@only_value_error
def read_nxspe(path, geometry: str | None = None) -> list[Table]:
    """NXspe files: columns "angle", "E", "I", "dI", and "Q" if it is known what the fixed energy
    is. Points that are not finite or at most -1e10 are masked (nan).

    geometry : "direct" (fixed_energy is Ei) or "indirect" (it is Ef, one value or one per
    spectrum, and Ei = Ef + E). If not given, "Q" is added only when the file holds the Fermi
    chopper energy ``instrument/fermi/energy`` that agrees with fixed_energy, as Mantid writes it
    for direct geometry. The table's notes say what was done.

    Application definition NXspe (https://manual.nexusformat.org/classes/applications/NXspe.html);
    shapes and the marking of the geometry as in Mantid's LoadNXSPE and SaveNXSPE. Tested on a file
    written here by the definition and, not stored here, on two files of the Mantid test data.
    """
    if geometry not in (None, "direct", "indirect"):            # before the file is opened
        raise ValueError("geometry is 'direct' or 'indirect'")
    path = Path(path)
    tables, total = [], 0
    with _hdf5(path) as file:
        for name in file:
            entry = _child(path, file, name)
            if not _is_nxspe(path, name, entry):
                continue
            data, info = _child(path, entry, "data"), _child(path, entry, "NXSPE_info")
            if data is None or info is None:
                raise ValueError(f"{path.name}: {name} lacks data or NXSPE_info")
            item = _child(path, data, "data")
            if not hasattr(item, "shape"):
                raise ValueError(f"{path.name}: {name} has no data")
            total = check_points(path, total + _size(path, item))
            check_tables(path, len(tables) + 1)
            signal, error = _dataset(path, data, "data"), _dataset(path, data, "error")
            polar = _dataset(path, data, "polar")
            if signal.ndim != 2 or error.shape != signal.shape or polar.shape != signal.shape[:1]:
                raise ValueError(f"{path.name}: data, error and polar do not fit together")
            e = _centres(path, _dataset(path, data, "energy"), signal.shape[1])
            fixed = _dataset(path, info, "fixed_energy").ravel()
            energy = _child(path, data, "energy")
            unit = _string(energy.attrs.get("units", "meV"))
            if unit.lower() == "mev":
                ei, ef, note = _geometry(path, entry, fixed, len(polar), geometry)
            else:
                ei, ef, note = None, None, f"no Q: the energies are in {unit!r}, not meV"
            masked = ~np.isfinite(signal) | (signal <= -1e10)
            signal[masked], error[masked] = np.nan, np.nan
            extra, used = {}, ["data/data", "data/error", "data/polar", "data/energy",
                               "NXSPE_info/fixed_energy"]
            for key, column_unit in (("azimuthal", "deg"), ("polar_width", "deg"),
                                     ("azimuthal_width", "deg"), ("distance", "m")):
                column = _child(path, data, key)
                if getattr(column, "shape", None) == polar.shape:
                    column_unit = _string(column.attrs.get("units", column_unit))
                    extra[key] = (_dataset(path, data, key), column_unit)
                    used.append(f"data/{key}")
            meta, rest = _others(entry, tuple(used))
            meta["fixed_energy"] = fixed.tolist() if fixed.size > 1 else float(fixed[0])
            if ei is not None:
                meta["Ei"] = ei
            if ef is not None and np.ndim(ef) == 0:
                meta["Ef"] = ef
            if "NXSPE_info/psi" in meta:
                meta["psi"] = meta["NXSPE_info/psi"]
            table = _map("angle", "deg", polar, e, signal, error, ei, ef, meta, name, extra)
            table.units["E"] = unit
            table.notes += [s for s in (note, rest) if s]
            _pixels(table, signal, error, "An NXspe file from Mantid holds masked "
                    "detectors as nan; pixels that counted nothing, spectra without a detector "
                    "and bins masked with MaskBins are all 0 0.")
            tables.append(table)
    if not tables:
        raise ValueError(f"{path.name}: no NXspe entry")
    if len(tables) == 1:
        tables[0].label = ""
    return tables


_MANTID_AXES = {"DeltaE": ("E", "meV"), "DeltaE_inWavenumber": ("E", "cm^-1"),
                "DeltaE_inFrequency": ("E", "GHz"), "MomentumTransfer": ("Q", "1/angstrom"),
                "Degrees": ("angle", "deg"), "Theta": ("angle", "deg"), "Phi": ("angle", "deg"),
                "spectraNumber": ("spectrum", ""), "SpectraNumber": ("spectrum", "")}


def _bin_masks(path, group, values, errors) -> str:
    """What the file says of masked bins, for the question about points 0 +- 0.

    Mantid stores a masked bin as value 0 and error 0 and lists it in masked_spectra (rows of
    [spectrum, offset into masked_bins]). Its SaveNexusProcessed numbers the spectra there by their
    order in the list, not by their index, so the file does not say which points are masked.
    """
    if _child(path, group, "masked_bins") is None:
        return ""
    bins = _dataset(path, group, "masked_bins").ravel().astype(int)
    m = values.shape[1]
    if np.any((bins < 0) | (bins >= m)):
        raise ValueError(f"{path.name}: the list of masked bins does not fit the data")
    listed = np.zeros(m, bool)
    listed[bins] = True
    zero = (values == 0) & (errors == 0) & listed
    return (f"The file lists {listed.sum()} of {m} bins as masked in some spectrum, and "
            f"{np.count_nonzero(zero)} points there are 0 +- 0; it does not reliably say in which "
            "spectrum (Mantid writes the order of the masked spectra, not their index).")


def _workspace(path, entry, group, name) -> Table:
    values, errors = _dataset(path, group, "values"), _dataset(path, group, "errors")
    x, y_item = _dataset(path, group, "axis1"), _child(path, group, "axis2")
    if y_item is not None and not hasattr(y_item, "shape"):
        raise ValueError(f"{path.name}: {y_item.name} is not a dataset")
    if values.ndim != 2 or errors.shape != values.shape:
        raise ValueError(f"{path.name}: values and errors do not fit together")
    n, m = values.shape
    signal = _child(path, group, "values")
    notes, text, meta = [], {}, {"title": _text(path, entry, "title")}
    area = _child(path, group, "frac_area")
    if area is not None and _string(area.attrs.get("finalized", "1")) != "1":
        raise ValueError(f"{path.name}: rebinned data that are not finalized (not yet divided by "
                         "the fractional area) are not supported")
    xunit = _string(_child(path, group, "axis1").attrs.get("units", ""))
    yunit = "" if y_item is None else _string(y_item.attrs.get("units", ""))
    unit = _string(signal.attrs.get("units", ""))
    xname, xlabel = _MANTID_AXES.get(xunit, ("x", xunit))
    histogram = x.shape[-1] == m + 1
    if x.ndim == 1:
        x = np.broadcast_to(_centres(path, x, m), (n, m))
    elif x.ndim == 2 and len(x) == n and x.shape[1] in (m, m + 1):
        x = 0.5 * (x[:, 1:] + x[:, :-1]) if histogram else x
    else:
        raise ValueError(f"{path.name}: axis1 does not fit the values")
    distribution = _string(_child(path, group, "axis1").attrs.get("distribution", ""))
    meta.update({"x_unit": xunit, "y_unit": yunit, "histogram": int(histogram),
                 "distribution": distribution})
    if histogram:
        notes.append("x are bin centres; I is " + (
            "divided by the bin width (a distribution)" if distribution == "1" else
            "the content of each bin, not divided by its width" if distribution == "0" else
            "as stored (the file does not say if it is divided by the bin width)"))
    notes.append(listed := _bin_masks(path, group, values, errors))
    if getattr(area, "shape", None) == values.shape:
        uncovered = _dataset(path, group, "frac_area") == 0
        if uncovered.any():
            values[uncovered], errors[uncovered] = np.nan, np.nan
            notes.append(f"{uncovered.sum()} bins that no detector covers (frac_area 0) are nan")
    columns, units = {}, {}
    if n > 1:
        yname, ylabel = _MANTID_AXES.get(yunit, ("y", yunit))
        if yname == xname:
            raise ValueError(f"{path.name}: both axes are {xname}")
        if y_item is None or y_item.dtype.kind in "SO":
            if y_item is not None:
                if y_item.shape != (n,) or y_item.dtype.itemsize > 1000:
                    raise ValueError(f"{path.name}: axis2 does not fit the values")
                text["axis2"] = [s for s in map(_string, y_item[()]) for _ in range(m)]
            yname, ylabel, y = "spectrum", "", np.arange(n, dtype=float)
        else:
            y = _centres(path, _dataset(path, group, "axis2"), n)
        columns[yname], units[yname] = np.repeat(y, m), ylabel
    columns[xname], units[xname] = x.ravel(), xlabel
    columns["I"], units["I"] = values.ravel(), unit
    columns["dI"], units["dI"] = errors.ravel(), unit
    used = ["values", "errors", "axis1", "axis2", "masked_spectra", "masked_bins", "mask_weights"]
    widths = _child(path, group, "xerrors")
    if getattr(widths, "shape", None) == (n, m):
        columns[f"d{xname}"] = _dataset(path, group, "xerrors").ravel()
        units[f"d{xname}"] = xlabel
        used.append("xerrors")
    single, rest = _others(entry, ("title", "workspace_name", *(f"workspace/{k}" for k in used)))
    meta.update(single)
    notes.append(rest)
    if n > 1:
        meta["_second"] = [yname]                                          # see _curves
    table = Table(columns, units, meta=meta, label=_text(path, entry, "workspace_name") or name,
                  text=text, notes=[s for s in notes if s])
    masks = "Mantid writes masked detectors and masked bins as 0 0. " + listed
    if n > 1 and yname in ("spectrum", "angle"):
        _pixels(table, values, errors, masks.strip())
    table.masks = masks.strip()
    return table


@reader("mantid-nxs", title="Mantid processed NeXus", extensions=(".nxs",), needs="h5py",
        sniff=lambda head: head.startswith(_HDF5), probe=lambda path: _holds(path, _is_mantid))
@only_value_error
def read_mantid(path) -> list[Table]:
    """Workspaces saved by Mantid's SaveNexusProcessed (histograms, not events). The axes are named
    after their Mantid unit (DeltaE: "E", MomentumTransfer: "Q"); a workspace of several spectra is
    in long form. Bin edges become bin centres; ``meta["distribution"]`` is "1" if I is already
    divided by the bin width. Masked bins and spectra are nan. Detector positions are not read.

    Layout seen in Mantid's test file iris26176_graphite002_sqw.nxs, and as written and read by its
    SaveNexusProcessed and LoadNexusProcessed (https://github.com/mantidproject/mantid); tested on a
    file written here in that layout and, not stored here, on that test file.
    """
    path = Path(path)
    tables, total = [], 0
    with _hdf5(path) as file:
        for name in file:
            if not name.startswith(_MANTID_ENTRY):
                continue
            entry = _child(path, file, name)
            group = _child(path, entry, "workspace")
            values = _child(path, group, "values") if group is not None else None
            if values is None:
                continue
            total = check_points(path, total + _size(path, values))
            check_tables(path, len(tables) + 1)
            tables.append(_workspace(path, entry, group, name))
    if not tables:
        raise ValueError(f"{path.name}: no processed Mantid workspace with histograms")
    if len(tables) == 1:
        tables[0].label = ""
    return tables


# ----------------------------------------------------------------------------- DAVE

@reader("dave-grp", title="DAVE group file", extensions=(".grp",),
        sniff=lambda head: re.match(rb"#\s*Number of [^\n]* values", head) is not None)
@only_value_error
def read_dave_grp(path) -> list[Table]:
    """DAVE ASCII group files (NIST): x values, y values and one block of "value error" lines per
    y value. The units are those of the comment lines (often ueV); a caption with "energy" gives
    the column "E", one with "Q" the column "Q". Points "0 0" are kept: the file does not tell no data from
    nothing counted, so a recipe that averages them asks (``zeros``).

    Layout as written and read by Mantid's SaveDaveGrp and LoadDaveGrp
    (https://github.com/mantidproject/mantid). Tested on a file written here in that layout and,
    not stored here, on Mantid's DaveAscii.grp.
    """
    path = Path(path)
    blocks: list[tuple[str, list[list[float]]]] = []
    text = read_text(path)
    for line in text.split("\n"):
        line = line.strip()
        if line.startswith("#"):
            blocks.append((line.lstrip("# "), []))
        elif line:
            if not blocks:
                raise ValueError(f"{path.name}: a '#' line is missing")
            blocks[-1][1].append([number(path, s) for s in line.split()])
    if len(blocks) < 5 or any(len(b) != 1 or len(b[0]) != 1 for _, b in blocks[:2]):
        raise ValueError(f"{path.name}: not a DAVE group file")
    nx, ny = (int(b[0][0]) for _, b in blocks[:2])
    check_points(path, nx * ny)
    axes = []
    for (caption, rows), n, fallback in zip(blocks[2:4], (nx, ny), ("x", "y")):
        if len(rows) != n or any(len(r) != 1 for r in rows):
            raise ValueError(f"{path.name}: {len(rows)} axis values where {n} are declared")
        match = re.match(r"(.*?)\s*(?:\((.*)\))?\s*values", caption, re.I)
        words, unit = (match[1], match[2] or "") if match else ("", "")
        name = "E" if "energy" in words.lower() else "Q" if re.match(r"q\b", words, re.I) \
            else fallback
        unit = {"1/angstroms": "1/angstrom"}.get(unit.lower(), unit)
        axes.append((name, unit, np.array([r[0] for r in rows])))
    groups, comments = [], []
    for caption, rows in blocks[4:]:
        if caption.startswith("Group"):
            groups.append(rows)
        else:
            if rows:
                raise ValueError(f"{path.name}: numbers under the line {caption[:40]!r}")
            comments.append(caption)
    if len(groups) != ny or any(len(g) != nx or any(len(r) != 2 for r in g) for g in groups):
        raise ValueError(f"{path.name}: truncated or damaged groups")
    data = np.array(groups)
    (xname, xunit, x), (yname, yunit, y) = axes
    if xname == yname:
        raise ValueError(f"{path.name}: both axes are {xname}")
    signal, error = data[:, :, 0].ravel(), data[:, :, 1].ravel()
    columns = {yname: np.repeat(y, nx), xname: np.tile(x, ny), "I": signal, "dI": error}
    tables = [Table(columns, {yname: yunit, xname: xunit},                 # "_second": _curves
                    meta=({"comments": comments} if comments else {}) | {"_second": [yname]})]
    note_unended(text, tables)
    return tables


# ----------------------------------------------------------------------------- triple axis

def _scan(path, names: list[str], rows: list[list[str]], meta: dict) -> list[Table]:
    """A table from the column names and the data lines of a scan; a column that does not hold
    numbers only is kept as words."""
    if not names or not rows:
        raise ValueError(f"{path.name}: no column names or no data lines")
    if len(set(names)) != len(names):
        raise ValueError(f"{path.name}: two columns have the same name")
    check_points(path, len(names) * len(rows))
    for i, row in enumerate(rows):
        if len(row) != len(names):
            raise ValueError(f"{path.name}: data line {i + 1} has {len(row)} values for "
                             f"{len(names)} columns")
    columns, text = {}, {}
    for i, name in enumerate(names):
        try:
            columns[name] = np.array([float(row[i]) for row in rows])
        except ValueError:
            text[name] = [row[i] for row in rows]
    if not columns:
        raise ValueError(f"{path.name}: no column of numbers")
    notes = [f"columns of words: {', '.join(text)}"] if text else []
    return [Table(columns, meta=meta, text=text, notes=notes)]


def _count_note(table: Table, name: str, planned: int | None = None, repeats: bool = False) -> None:
    """The column that numbers the points of a scan tells of lines that are lost, and so does the
    number of points that the command of the scan asks for. With ``repeats`` a point may stand on
    several lines, one for each polarisation."""
    if name not in table.columns:
        points = len(table)
    else:
        step = np.diff(table[name], prepend=0.0)
        points = len(np.unique(table[name]))
        if step[0] != 1 or not np.isin(step[1:], (0, 1) if repeats else 1).all():
            table.notes.append(f"the point numbers in column {name!r} do not count 1, 2, 3, ...: "
                               "lines are missing or damaged")
    if planned is not None and points != planned:
        table.notes.append(f"the command asks for NP = {planned} points and the file holds "
                           f"{points}: the scan was stopped or is still running, or lines are "
                           "missing")


@reader("ill-tas", title="ILL triple-axis ASCII",
        sniff=lambda head: b"ILL TAS data" in head)
@only_value_error
def read_ill_tas(path) -> list[Table]:
    """ILL ASCII files of triple-axis spectrometers: the columns after ``DATA_:``, with their names
    as written (QH, QK, QL, EN, M1, TIME, CNTS ...). The unit of EN is the one the header states
    (``UN=``). The file states no errors, so none are given. ``meta["header"]`` is the whole
    header.

    Tested on a real file of https://github.com/neutronpy/neutronpy (MIT).
    """
    path = Path(path)
    text = read_text(path)
    lines = text.split("\n")
    start = next((i for i, s in enumerate(lines) if s.startswith("DATA_:")), None)
    if start is None or start + 2 > len(lines):
        raise ValueError(f"{path.name}: no DATA_: section")
    meta = {"header": "\n".join(lines[:start])}
    for line in lines[:start]:
        match = re.match(r"([A-Z]{4}[A-Z_]): (.*)", line)
        if match:
            keep(meta, match[1].rstrip("_"), match[2].strip())
    rows, after = [], []
    for i in range(start + 2, len(lines)):
        if lines[i].startswith("Finished"):
            after = [s for s in lines[i:] if s.strip()]
            break
        if lines[i].strip():
            rows.append(lines[i].split())
    tables = _scan(path, lines[start + 1].split(), rows, meta)
    units = set(re.findall(r"\bUN=\s*([A-Za-z]+)", meta["header"]))
    if after:
        meta["after the data"] = "\n".join(after)
    if len(units) == 1 and "EN" in tables[0].columns:
        tables[0].units["EN"] = units.pop()
    command = " ".join(s[6:] for s in lines[:start] if s.startswith("COMND:"))
    planned = re.search(r"\bNP\s+(\d+)\b", command, re.I)
    _count_note(tables[0], "PNT", int(planned[1]) if planned else None, repeats=True)
    note_unended(text, tables)
    return tables


@reader("spice", title="SPICE scan (HFIR)",
        sniff=lambda head: head.startswith(b"#") and b"# col_headers" in head)
@only_value_error
def read_spice(path) -> list[Table]:
    """SPICE scan files of the triple-axis spectrometers at HFIR: header "# key = value", column
    names after "# col_headers =", one data line per point. Other comment lines are kept in
    ``meta["comments"]``. The file states no units.

    Tested on real files of https://github.com/neutronpy/neutronpy (MIT).
    """
    path = Path(path)
    meta, names, rows, comments, expect = {}, [], [], [], False
    text = read_text(path)
    for line in text.split("\n"):
        if line.startswith("#"):
            body = line[1:].strip()
            if expect:
                names, expect = body.split(), False
            elif body.startswith("col_headers"):
                expect = True
            elif " = " in body:
                key, _, value = body.partition(" = ")
                keep(meta, key.strip(), value.strip())
            elif body:
                comments.append(body)
        elif line.strip():
            rows.append(line.split())
    if comments:
        meta["comments"] = comments
    tables = _scan(path, names, rows, meta)
    _count_note(tables[0], "Pt.")
    if not any("scan completed" in comment for comment in comments):
        tables[0].notes.append("no closing line \"scan completed\": the scan was stopped or is still "
                               "running, or the file was cut")
    note_unended(text, tables)
    return tables


@reader("nist-ice", title="NIST ICE scan", extensions=(".bt4", ".bt7", ".bt9", ".ng5"),
        sniff=lambda head: head.startswith(b"#ICE"))
@only_value_error
def read_nist_ice(path) -> list[Table]:
    """NIST ICE scan files: header "#Key value", names after "#Columns". The file states no units.
    Columns of words or arrays are kept in ``text``; a data line with a different number of fields
    than there are names is refused.

    Tested on real files of https://github.com/neutronpy/neutronpy (MIT).
    """
    path = Path(path)
    text = read_text(path)
    if not text.startswith("#ICE"):
        raise ValueError(f"{path.name}: not an ICE file (it starts with #ICE)")
    meta, names, rows = {}, [], []
    for line in text.split("\n"):
        if line.startswith("#"):
            key, _, value = line[1:].partition(" ")
            if key == "Columns":
                names = value.split()
            else:
                keep(meta, key, value.strip())
        elif line.strip():
            rows.append(line.split())
    tables = _scan(path, names, rows, meta)
    planned = meta.get("Npoints", "")
    if planned.isdigit() and int(planned) != len(rows):
        tables[0].notes.append(f"the header states {planned} points and the file holds {len(rows)}: "
                               "the scan was stopped, or lines are missing")
    note_unended(text, tables)
    return tables
