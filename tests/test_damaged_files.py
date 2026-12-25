"""Every reader on damaged files: a table, or a ValueError or OSError with a sentence that names the
file. Cut, empty, header only, changed bytes, deleted lines or blocks, wrong extension, a folder, no
permission and a file that grows, for every format of ``starkfield formats`` and for
:func:`starkfield.io.read_columns` and :func:`~starkfield.io.read_map`."""
import difflib
import os
import re
import shutil
import struct
import threading
import time
import zipfile
from collections import Counter
from functools import partial
from pathlib import Path

import numpy as np
import pytest
from test_readers_neutron import DAVE, write_mantid, write_nxspe
from test_readers_optical import DIFDUP, jcamp, opus, spc_bytes, spe3, subfile

from starkfield.io import read_columns, read_map
from starkfield.readers import _util, formats, read_all
from starkfield.readers import text as text_readers

DATA = Path(__file__).parent / "data"
BYTE_CHANGES, DELETIONS, CUTS, SEED = 200, 40, 20, 13
SLOWEST = 5.0                                                        # seconds for one damaged file


# ---------------------------------------------------------------- one good file of every format

def _copy(source):
    def make(folder):
        return [Path(shutil.copy(DATA / source, folder / Path(source).name))]
    return make


def _pair(first, second):
    def make(folder):
        return [Path(shutil.copy(DATA / "magnetic" / n, folder / n)) for n in (first, second)]
    return make


def _write(name, content):
    def make(folder):
        path = folder / name
        path.write_bytes(content if isinstance(content, bytes) else content.encode("latin-1"))
        return [path]
    return make


def _save(name, save):
    def make(folder):
        save(folder / name)
        return [folder / name]
    return make


def _fixed_times(path):
    """The same bytes in every run and on every host, so that a seed repeats a failure: openpyxl
    and numpy write the present time into the zip file."""
    with zipfile.ZipFile(path) as old:
        entries = [(name, old.read(name)) for name in old.namelist()]
    with zipfile.ZipFile(path, "w") as new:                                 # stored, not deflated
        for name, data in entries:
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            data = re.sub(rb"\d{4}-\d\d-\d\dT[\d:.]+Z", b"2020-01-01T00:00:00Z", data)
            new.writestr(info, data)


def _xlsx(path):
    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.Workbook()
    book.active.append(["E (meV)", "I"])
    for i in range(20):
        book.active.append([0.5 * i, 100.0 + i])
    book.save(path)
    _fixed_times(path)


def _npz(path):
    np.savez(path, E=np.arange(20.0), I=np.ones(20))
    _fixed_times(path)


def _hdf5(path):
    h5py = pytest.importorskip("h5py")
    with h5py.File(path, "w") as file:
        group = file.create_group("entry/data")
        group["E"] = np.linspace(0.0, 10.0, 40)
        group["E"].attrs["units"] = "meV"
        group["I"] = np.arange(40.0)
        group["temperature"] = 4.0


TEXT = "# a run\nE (meV),I,dI\n" + "".join(f"{0.5 * i:.2f},{100 + i:.1f},1.5\n" for i in range(30))
LABSPEC = "#Acq. time (s)=\t1\n#AxisUnit=\tnm\n" + "".join(
    f"{500 + 0.5 * i}\t{10 + i}\n" for i in range(30))
JCAMP = jcamp(DIFDUP)
POINTS = ("##TITLE= p\n##NPOINTS= 4\n##XUNITS= 1/CM\n##XYPOINTS= (XY..XY)\n"
          "1, 5; 2, 6\n3, 7; 4, 8\n##END=\n")
SPC = spc_bytes(npoints=50, body=subfile(range(50)))

#: id -> (format or function, makes the files; the first one is read, all of them are damaged)
SAMPLES = {
    "jcamp": ("jcamp", _write("a.jdx", JCAMP)),
    "jcamp-points": ("jcamp", _write("a.dx", POINTS)),
    "spc": ("spc", _write("a.spc", SPC)),
    "spe2": ("princeton-spe", _copy("optical/andor_step_and_glue.spe")),
    "spe3": ("princeton-spe", _write("a.spe", spe3())),
    "opus": ("opus", _write("a.0", opus("WN", 400.0, 500.0, range(40)))),
    "opus-real": ("opus", _copy("optical/opus_two_spectra.0")),
    "andor": ("andor", _copy("optical/andor_raman1.asc")),
    "ocean": ("ocean", _copy("optical/ocean_spectrasuite.txt")),
    "labspec": ("labspec", _write("a.txt", LABSPEC)),
    "isis-spe": ("isis-spe", _copy("neutron/mslice.spe")),
    "nxspe": ("nxspe", _save("a.nxspe", write_nxspe)),
    "mantid-nxs": ("mantid-nxs",
                   _save("a.nxs", lambda p: write_mantid(p, [[5.0, 6, 7]] * 3, [[1.0, 2, 3]] * 3))),
    "dave-grp": ("dave-grp", _write("a.grp", DAVE)),
    "ill-tas": ("ill-tas", _copy("neutron/ill_tas_scan.dat")),
    "spice": ("spice", _copy("neutron/spice_scan.dat")),
    "nist-ice": ("nist-ice", _copy("neutron/nist_ice_scan.bt7")),
    "text": ("text", _write("a.csv", TEXT)),
    "xlsx": ("xlsx", _save("a.xlsx", _xlsx)),
    "npy": ("npy", _save("a.npy", lambda p: np.save(p, np.arange(60.0).reshape(20, 3)))),
    "npz": ("npz", _save("a.npz", _npz)),
    "hdf5": ("hdf5", _save("a.h5", _hdf5)),
    "quantum-design": ("quantum-design", _copy("magnetic/mpms3.dat")),
    "quantum-design-hc": ("quantum-design", _copy("magnetic/heat_capacity.dat")),
    "bruker-bes3t": ("bruker-bes3t", _pair("bes3t_cw.DSC", "bes3t_cw.DTA")),
    "bruker-esp": ("bruker-esp", _pair("winepr_cw.par", "winepr_cw.spc")),
    "read_columns": (read_columns, _write("a.dat", TEXT)),
    "read_map": (read_map, _write("a.map", "".join(
        f"{i % 5} {i // 5} {i}.5\n" for i in range(30)))),
    "read_map-matrix": (partial(read_map, layout="matrix"), _write("a.mat", "T/B,1,2,3,4\n" + "".join(
        f"{i},{i}.5,{i + 1}.5,{i + 2}.5,{i + 3}.5\n" for i in range(10, 40)))),
}
_TEXTUAL = {".jdx", ".dx", ".asc", ".txt", ".grp", ".dat", ".bt7", ".csv", ".dsc", ".par", ".map",
            ".mat"}


def test_every_format_has_a_sample():
    assert set(formats()) <= {kind for kind, _ in SAMPLES.values()}


# ---------------------------------------------------------------- damage

def header_only(path: Path) -> bytes | None:
    """The file up to where the data begin; None if the data are not a part of this file."""
    data = path.read_bytes()
    markers = {".jdx": b"599.860@", ".dx": b"1, 5;", ".asc": b"405.23318", ".grp": b"# Group 0",
               ".csv": b"0.00,", ".bt7": None, ".dat": None, ".txt": None}
    sizes = {".spc": 512, ".0": 24 + 3 * 12, ".npy": 128}
    if path.suffix == ".spe":
        return data[:4100] if data[:4] != b"   3" else data[:data.index(b"###", 20)]
    if path.suffix in sizes:
        return data[:sizes[path.suffix]]
    for marker in (b">>>>>Begin Processed Spectral Data<<<<<\n", b"#AxisUnit=\tnm\n",
                   b"[Data]\n", b"[Data]\r\n", b"DATA_:", b"col_headers", b"#Columns"):
        if marker in data:
            return data[:data.index(marker) + len(marker)] + b"\n"
    marker = markers.get(path.suffix)
    return data[:data.index(marker)] if marker else None


def cuts(data: bytes):
    for k in range(1, CUTS + 1):
        yield f"cut {k}", data[:k * len(data) // (CUTS + 1)]


def byte_changes(data: bytes, textual: bool, rng, n=BYTE_CHANGES):
    """One byte (every fourth case eight in a row) is replaced; half of the places are in the first
    600 bytes, where headers and size fields are."""
    signs = b"0123456789-+.,;eE \t\n:=#\0x\xff"
    for k in range(n):
        out = bytearray(data)
        at = int(rng.integers(len(data) if k % 2 else min(len(data), 600)))
        for i in range(at, min(at + (8 if k % 4 == 3 else 1), len(data))):
            out[i] = signs[rng.integers(len(signs))] if textual and k % 3 else rng.integers(256)
        yield f"bytes {k} at {at}", bytes(out)


def deletions(data: bytes, textual: bool, rng, n=DELETIONS):
    lines = data.splitlines(keepends=True)
    for k in range(n):
        if textual and len(lines) > 1:
            i = int(rng.integers(len(lines)))
            j = i + 1 + (int(rng.integers(len(lines) - i)) if k % 4 == 3 else 0)
            yield f"lines {i} to {j} deleted", b"".join(lines[:i] + lines[j:])
        else:
            i = int(rng.integers(len(data)))
            j = i + 1 + int(rng.integers(max(1, len(data) // (4 if k % 4 == 3 else 100))))
            yield f"bytes {i} to {j} deleted", data[:i] + data[j:]


def outcome(kind, path: Path, names, **options):
    """The result of reading ``path``, or None after a refusal that names one of the files."""
    started = time.perf_counter()
    try:
        result = kind(path, **options) if callable(kind) else read_all(path, kind, **options)
    except (ValueError, OSError) as error:
        sentence = str(error)
        assert any(name in sentence for name in names), sentence
        assert "damaged or unsupported file (" not in sentence, sentence   # the net of last resort
        result = None
    assert time.perf_counter() - started < SLOWEST, f"{path.name} took too long"
    return result


# ---------------------------------------------------------------- what is in the table

#: these state no number of lines or points: a removed line cannot be seen, see the report
WITHOUT_COUNT = {"text", "andor", "labspec", "spice", "quantum-design", "quantum-design-hc",
                 "read_columns", "read_map", "read_map-matrix"}
PER_LINE = {"read_map-matrix": 4}        # numbers of a column on one line of a text file, if not one


def look(result):
    """(rows, {column: its numbers as words}, notes) of what a reader or function returned."""
    if isinstance(result, np.ndarray):                                  # read_columns
        columns = {str(i): c for i, c in enumerate(result)}
        rows, notes = result.shape[1], set()
    elif isinstance(result, tuple):                                     # read_map
        x, y, z = result
        j, i = np.nonzero(np.isfinite(z))
        columns, rows, notes = {"point": np.column_stack([x[i], y[j], z[j, i]])}, len(i), set()
    else:
        columns = {name: np.concatenate([t.columns[name] for t in result if name in t.columns])
                   for t in result for name in t.columns}
        rows = sum(len(t) for t in result)
        notes = {note for t in result for note in t.notes}
    return rows, {n: list(map(repr, c.tolist())) for n, c in columns.items()}, notes


def changed(new: list, old: list) -> int:
    """How many entries of ``new`` differ from ``old``: place by place if both are as long, else
    those not found, in order, in ``old``."""
    if len(new) == len(old):
        return sum(a != b for a, b in zip(new, old))
    matcher = difflib.SequenceMatcher(None, old, new, autojunk=False)
    return len(new) - sum(block.size for block in matcher.get_matching_blocks())


_FIRST_NUMBERS = re.compile(rb"^[ \t,]*[-+]?[\d.]", re.M)        # a line that begins with a number


def check_table(sample, label, good: bytes, content: bytes, bare, textual, original, result):
    """A table from a damaged file: no more rows than before; all rows, or a note; and the rows of
    lines that were not damaged are the same."""
    (rows0, columns0, notes0), (rows, columns, notes) = original, look(result)
    where = f"{sample}, {label}"
    cut = ": cut " in label
    at = next((i for i, (a, b) in enumerate(zip(good, content)) if a != b), len(content))
    start = len(bare or b"")
    if textual:                                    # the line of column names is header too
        numbers = _FIRST_NUMBERS.search(good, start)
        start = numbers.start() if numbers else len(good)
    header_as_row = rows == rows0 + 1 and textual and at < start      # a damaged name is a number:
    assert rows <= rows0 or header_as_row and notes - notes0, \
        f"{where}: {rows} rows of {rows0}"                              # said in a note
    if sample not in WITHOUT_COUNT:
        assert rows >= rows0 or notes - notes0, f"{where}: {rows} rows of {rows0} and no note"
    if notes - notes0 or not (cut or textual) or not (textual or bare) or at < start:
        return                               # a note says it, or header or binary data were hit
    if ": bytes " in label and textual:             # one byte or eight: in two lines at most
        lines = 2 + sum(content[at:at + 8].count(end) for end in (b"\n", b"\r"))
    else:
        lines = 1 if cut else 0                                        # the last line of a cut
    for name in columns.keys() & columns0.keys():
        if name == "point":                            # read_map puts its points on a grid
            new, old = (Counter(map(repr, c[name])) for c in (columns, columns0))
            n = sum((new - old).values())
        else:
            n = changed(columns[name], columns0[name])
        assert n <= lines * PER_LINE.get(sample, 1), f"{where}: {n} numbers of {name!r} changed"


@pytest.fixture(scope="module", autouse=True)
def memory_limit():
    """A damaged size field must not take gigabytes: the address space may grow by 2 GB only."""
    try:
        import resource
        used = int(Path("/proc/self/statm").read_text().split()[0]) * os.sysconf("SC_PAGE_SIZE")
    except (ImportError, OSError):                                       # not Linux
        yield
        return
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    limit = used + (2 << 30)
    resource.setrlimit(resource.RLIMIT_AS, (limit if hard < 0 else min(limit, hard), hard))
    yield
    resource.setrlimit(resource.RLIMIT_AS, (soft, hard))


@pytest.mark.parametrize("sample", SAMPLES)
def test_damaged(tmp_path, sample):
    kind, make = SAMPLES[sample]
    paths = make(tmp_path)
    main, names = paths[0], [p.name for p in paths]
    original = look(outcome(kind, main, names))
    rng = np.random.default_rng(SEED)
    for path in paths:                                     # each file of a pair in its turn
        good = path.read_bytes()
        textual = path.suffix.lower() in _TEXTUAL
        bare = header_only(path)
        cases = [("empty", b""), *([("header only", bare)] if bare is not None else []),
                 *cuts(good), *byte_changes(good, textual, rng, BYTE_CHANGES // len(paths)),
                 *deletions(good, textual, rng, DELETIONS // len(paths))]
        for label, content in cases:
            path.write_bytes(content)
            try:
                result = outcome(kind, main, names)
            except BaseException:
                print(f"{sample}, {path.name}: {label}")
                raise
            if label not in ("empty", "header only") and result is not None:
                check_table(sample, f"{path.name}: {label}", good, content, bare, textual, original,
                            result)
            elif label in ("empty", "header only"):
                assert result is None, f"{sample}: a file without data gave some"
        path.write_bytes(good)


@pytest.mark.parametrize("sample", SAMPLES)
def test_wrong_extension_folder_growth_and_permission(tmp_path, sample, monkeypatch):
    kind, make = SAMPLES[sample]
    paths = make(tmp_path)
    main, names = paths[0], [p.name for p in paths]
    good = main.read_bytes()

    for ending in (".xyz", ".csv", ".par", ".npy"):                 # also without naming a format
        other = tmp_path / f"wrong{ending}"
        other.write_bytes(good)
        outcome(kind, other, [other.name, other.stem])
        if not callable(kind):
            outcome(None, other, [other.name, other.stem])
        other.unlink()

    main.write_bytes(good + good[-200:])                            # grown: more at the end
    outcome(kind, main, names)
    main.write_bytes(good)
    original = look(outcome(kind, main, names))
    real = Path.stat

    def stale(path, **keywords):                  # the size was asked before the file grew
        state = real(path, **keywords)
        if path != main:
            return state
        return os.stat_result([*state[:6], state.st_size // 2, *state[7:]])

    with monkeypatch.context() as patch:
        patch.setattr(Path, "stat", stale)
        result = outcome(kind, main, names)
    assert result is None or look(result)[:2] == original[:2]      # not silently shortened

    for path in paths:
        path.chmod(0)
        if not os.access(path, os.R_OK):                 # root and Windows can still read it
            assert outcome(kind, main, names) is None
        path.chmod(0o600)

    main.unlink()
    main.mkdir()
    assert outcome(kind, main, names) is None


def test_archive_that_states_too_much(tmp_path):
    """A zip entry whose stated size is far beyond the file must not be unpacked."""
    path = tmp_path / "a.npz"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("x.npy", b"\0" * (300 << 20))
    assert outcome("npz", path, [path.name]) is None


def test_well_formed_files_without_data(tmp_path):
    """Formats whose header is not the start of the file."""
    np.save(tmp_path / "a.npy", np.zeros((0, 3)))
    np.savez(tmp_path / "a.npz", E=np.zeros(0), I=np.zeros(0))
    with zipfile.ZipFile(tmp_path / "bare.xlsx", "w"):
        pass
    cases = [("npy", "a.npy"), ("npz", "a.npz"), ("xlsx", "bare.xlsx")]
    h5py = pytest.importorskip("h5py")
    with h5py.File(tmp_path / "a.h5", "w") as file:
        file.create_group("entry/data")
    cases += [(kind, "a.h5") for kind in ("hdf5", "nxspe", "mantid-nxs")]
    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.Workbook()
    book.active.append(["E (meV)", "I"])
    book.save(tmp_path / "a.xlsx")
    cases.append(("xlsx", "a.xlsx"))
    for kind, name in cases:
        assert outcome(kind, tmp_path / name, [name]) is None, kind


# ---------------------------------------------------------------- what the readers can check

def _noted(path, content, words, kind=None):
    """Reading the changed file gives a table with a note that holds ``words``."""
    path.write_bytes(content if isinstance(content, bytes) else content.encode("latin-1"))
    notes = [note for table in read_all(path, kind) for note in table.notes]
    assert any(words in note for note in notes), (words, notes)


def _refused(path, content, words, kind=None):
    path.write_bytes(content if isinstance(content, bytes) else content.encode("latin-1"))
    with pytest.raises(ValueError, match=words) as error:
        read_all(path, kind)
    assert path.name in str(error.value)


def test_a_cut_last_line_is_noted(tmp_path):
    for sample in ("text", "labspec", "andor", "ocean", "isis-spe", "dave-grp", "ill-tas", "spice",
                   "nist-ice", "quantum-design", "bruker-bes3t", "bruker-esp"):
        kind, make = SAMPLES[sample]
        folder = tmp_path / sample
        folder.mkdir()
        main = make(folder)[0]
        assert not any("line break" in n for t in read_all(main, kind) for n in t.notes), sample
    _noted(tmp_path / "a.csv", TEXT[:-4], "line break")
    _noted(tmp_path / "b.txt", LABSPEC[:-2], "line break", "labspec")


def test_counts_that_the_formats_state(tmp_path):
    _refused(tmp_path / "a.dx", POINTS.replace("3, 7; 4, 8\n", ""), "NPOINTS", "jcamp")
    _noted(tmp_path / "a.jdx", JCAMP.replace("##YFACTOR= 0.001\n", ""), "YFACTOR")
    _noted(tmp_path / "b.jdx", JCAMP.replace("##XYDATA", "##FIRSTY= 5\n##XYDATA"), "FIRSTY")
    fewer = spc_bytes(npoints=40, body=subfile(range(50)))
    _noted(tmp_path / "a.spc", fewer, "after the last subfile")
    content = bytearray(opus("WN", 400.0, 500.0, range(40)))
    content[-4:] = np.array(99.0, "<f4").tobytes()                    # one value of the spectrum
    _noted(tmp_path / "a.0", bytes(content), "largest value")
    np.save(tmp_path / "a.npy", np.arange(6.0))
    _noted(tmp_path / "a.npy", (tmp_path / "a.npy").read_bytes() + bytes(8), "more bytes")

    nist = (DATA / "neutron/nist_ice_scan.bt7").read_bytes().splitlines(keepends=True)
    _noted(tmp_path / "a.bt7", b"".join(nist[:-1]), "header states 25")
    for name, counter, stopped in (("ill_tas_scan.dat", "PNT", "NP = 9"),
                                   ("spice_scan.dat", "Pt.", "stopped")):
        lines = (DATA / "neutron" / name).read_bytes().splitlines(keepends=True)
        first = next(i for i, s in enumerate(lines) if s.split()[:1] == [b"1"])
        _noted(tmp_path / name, b"".join(lines[:first] + lines[first + 1:]), counter)
        end = next(i for i, s in enumerate(lines) if i > first and (
            s.startswith(b"Finished") or s.startswith(b"# Sum")))
        if name.startswith("ill"):
            end -= 1                              # the end line says nothing: one point less
        _noted(tmp_path / name, b"".join(lines[:end]), stopped)


def test_bruker_statements_that_disagree(tmp_path):
    par, spc = _pair("winepr_cw.par", "winepr_cw.spc")(tmp_path)
    good = par.read_bytes()
    assert not any(t.notes for t in read_all(par))
    _noted(par, good.replace(b"GSI 8.000000e+003", b"GSI 8.000000e+002"), "given twice")
    _noted(par, good.replace(b"MAX 8014971", b"MAX 9014971"), "MAX")
    dsc, _ = _pair("bes3t_cw.DSC", "bes3t_cw.DTA")(tmp_path)
    _noted(dsc, dsc.read_bytes().replace(b"BSEQ", b"BSEO"), "byte order")


def test_a_stray_line_between_the_data(tmp_path):
    lines = (DATA / "optical/andor_raman1.asc").read_bytes().splitlines(keepends=True)
    _refused(tmp_path / "a.asc", b"".join(lines[:9] + [b"4:5\n"] + lines[9:]), "between", "andor")
    _refused(tmp_path / "a.txt", LABSPEC.replace("\n503.0", "\n#03.0"), "between", "labspec")


def test_read_map_needs_a_matrix(tmp_path):
    path = tmp_path / "a.map"
    path.write_text("0 1 2\n")
    with pytest.raises(ValueError, match="a.map"):
        read_map(path, layout="matrix")
    path.write_text("")
    with pytest.raises(ValueError, match="a.map"):
        read_columns(path)


def test_hdf5_names_and_types_that_a_damaged_file_has(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = write_mantid(tmp_path / "a.nxs", [[1.0, 2.0]], [[0.1, 0.2]])
    with h5py.File(path, "a") as file:
        file["mantid_workspace_1/a type"] = np.dtype("f8")           # neither group nor dataset
    assert "a type" in " ".join(outcome("mantid-nxs", path, [path.name])[0].notes)
    path = tmp_path / "a.h5"
    with h5py.File(path, "w") as file:
        file.create_dataset(b"\x82\xdc", data=np.arange(3.0))         # a name that is not UTF-8
    outcome("hdf5", path, [path.name])


# ---------------------------------------------------------------- units and text

def _numbers_of(tables) -> str:
    return repr([(list(t.columns), [c.tolist() for c in t.columns.values()]) for t in tables])


@pytest.mark.parametrize("sample", [s for s, (kind, _) in SAMPLES.items() if not callable(kind)])
def test_encodings_and_line_ends(tmp_path, sample):
    """A file saved again with another encoding or other line ends gives the same numbers, also
    when its format is detected."""
    kind, make = SAMPLES[sample]
    main = make(tmp_path)[0]
    if main.suffix.lower() not in _TEXTUAL:
        return                                                          # a binary format
    good = main.read_bytes()
    reference = _numbers_of(read_all(main, kind))
    text = good.decode("latin-1").replace("\r\n", "\n").replace("\r", "\n")
    for name, content in [("byte order mark", b"\xef\xbb\xbf" + good),
                          ("Windows", text.replace("\n", "\r\n").encode("latin-1")),
                          ("Mac", text.replace("\n", "\r").encode("latin-1")),
                          ("UTF-8", text.encode("utf-8")), ("UTF-16", text.encode("utf-16"))]:
        main.write_bytes(content)
        assert _numbers_of(read_all(main, kind)) == reference, name
        assert _numbers_of(read_all(main)) == reference, f"{name}, detected"


@pytest.mark.parametrize("text, x, y", [
    ("x;y\n1,5;2,5\n2,5;3,5\n", [1.5, 2.5], [2.5, 3.5]),            # decimal commas
    ("x\ty\t\n1,5\t2,5\t\n2,5\t3,5\t\n", [1.5, 2.5], [2.5, 3.5]),   # tabs, trailing separators
    ("1.0D+01 2.0D+00\n2.0d+01 3.0D+00\n", [10, 20], [2, 3]),       # Fortran exponents
    ("x,y,\n1,2,\n3,4,\n", [1, 3], [2, 4]),
    ("x,y\n1,2\n# between\n3,4\n% and\n5,6\n", [1, 3, 5], [2, 4, 6]),
])
def test_spellings_of_numbers(tmp_path, text, x, y):
    path = tmp_path / "a.txt"
    path.write_text(text)
    table = read_all(path, "text")[0]
    assert [c.tolist() for c in table.columns.values()] == [x, y]
    assert read_columns(path).tolist() == [x, y]


def test_words_for_missing_values(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("x,y\n1,nan\n2,--\n3,4\n")
    table = read_all(path)[0]
    assert np.isnan(table["y"][:2]).all() and table["y"][2] == 4 and "'--'" in table.notes[0]
    with pytest.raises(ValueError, match="line 3"):
        read_columns(path)


@pytest.mark.parametrize("text", [
    "x\ty\n1\t1,000.5\n2\t2,500.5\n3\t999.0\n",                  # thousands, English
    'x,y\n1,"1,000.5"\n2,"2,500.5"\n3,999.0\n',
    "x;y\n1;1.000,5\n2;2.500,5\n3;999,0\n",                      # thousands, German
    "x;y\n1;1 000,5\n2;2 500,5\n3;999,0\n",                      # thousands, French
    "x y\n1 --\n2 3\n3 4\n",                                     # a first row with no value
    "x y\n1 \u22122.5\n2 3\n",                                   # a typographic minus
])
def test_a_first_row_is_not_taken_for_a_header(tmp_path, text):
    """read_columns refuses it; the reader keeps every row and says what it could not read."""
    path = tmp_path / "a.txt"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="line 2: not a row of numbers"):
        read_columns(path)
    table = read_all(path, "text")[0]
    assert len(table) == len(text.splitlines()) - 1 and table.notes
    if "000" in text:
        assert "thousands separators" in table.notes[0]


def test_commas_that_may_part_thousands(tmp_path, caplog):
    path = tmp_path / "a.txt"
    path.write_text("x\ty\n1\t1,000\n2\t2,500\n")
    table = read_all(path, "text")[0]
    assert table["y"].tolist() == [1.0, 2.5] and "thousands" in table.notes[-1]
    assert read_columns(path)[1].tolist() == [1.0, 2.5] and "1,000" in caplog.text
    assert not read_all(path, "text", decimal=",")[0].notes                  # said by the user


def test_an_xml_footer_that_only_namespaces_refuse(tmp_path):
    _refused(tmp_path / "a.spe", spe3("<a:b/>"), "broken XML footer", "princeton-spe")


# ---------------------------------------------------------------- the corner of a matrix

X3, Y2 = [1.0, 2.0, 3.0], [10.0, 20.0]
Z23 = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
ROWS = "10,1,2,3\n20,4,5,6\n"


def _matrix(tmp_path, text):
    path = tmp_path / "a.map"
    path.write_bytes(text.encode())
    return [a.tolist() for a in read_map(path, layout="matrix")]


@pytest.mark.parametrize("text", [
    "T\\B 1 2 3\n10 1 2 3\n20 4 5 6\n",
    "T \\ B 1 2 3\n10 1 2 3\n20 4 5 6\n",                       # blanks in the corner
    "   1 2 3\n10 1 2 3\n20 4 5 6\n",                           # a blank corner, blanks
    "\t1\t2\t3\n10\t1\t2\t3\n20\t4\t5\t6\n",                    # a blank corner, tabs (pandas)
    ",1.0,2.0,3.0\n" + ROWS,                                    # pandas to_csv
    "T,1.0,2.0,3.0\n" + ROWS,                                   # pandas, a named index
    ";1;2;3\n10;1;2;3\n20;4;5;6\n",
    "-,1,2,3\n" + ROWS,
    "- 1 2 3\n10 1 2 3\n20 4 5 6\n",
    "T/B,1,2,3\n" + ROWS,
    "T/B,1,2,3\nK,,,\n" + ROWS,                                 # a line of units without numbers
    "a map\nT/B,1,2,3\n" + ROWS,
    '"T/B",1,2,3\n' + ROWS,                                     # quoted, as spreadsheets write it
    '"T\\B" 1 2 3\n10 1 2 3\n20 4 5 6\n',
    "0,1,2,3\n" + ROWS,                                         # a number in the corner: as before
    "nan,1,2,3\n" + ROWS,
    "a map\n0,1,2,3\n" + ROWS,
    '"measured at 4 K"\n0 1 2 3\n10 1 2 3\n20 4 5 6\n',         # a quoted comment
    "0,1,2,3\n10,1,2,3\n\"end\"\n20,4,5,6\n",
    "T;1,0;2,0;3,0\n10;1,0;2,0;3,0\n20;4,0;5,0;6,0\n",       # decimal commas
])
def test_the_corner_of_a_matrix(tmp_path, text):
    assert _matrix(tmp_path, text) == [X3, Y2, Z23]


def test_matrices_of_one_two_and_many_columns(tmp_path):
    assert _matrix(tmp_path, "T\\B 1\n10 1\n20 4\n30 5\n") == [[1], [10, 20, 30], [[1], [4], [5]]]
    assert _matrix(tmp_path, "T\\B 1 2\n10 1 2\n20 4 5\n") == [[1, 2], Y2, [[1, 2], [4, 5]]]
    z = np.arange(600.0).reshape(3, 200)
    text = "T/B," + ",".join(map(str, range(200))) + "\n" + "".join(
        f"{i}," + ",".join(map(str, row)) + "\n" for i, row in enumerate(z.tolist()))
    x, y, got = _matrix(tmp_path, text)
    assert x == list(range(200)) and y == [0, 1, 2] and got == z.tolist()


@pytest.mark.parametrize("head", [
    "T/B,1 T,2 T,3 T",                                          # units in the axis
    "T/B,1T,2T,3T",
    "T/B,H=1,H=2,H=3",
    "T/B,1,2",                                                  # a number missing
    "T/B,1,2,3,4",
    "T/B,1,2,x",
    "T/B,1 000,2 000,3 000",
])
def test_a_line_above_a_matrix_that_cannot_be_its_axis(tmp_path, head):
    with pytest.raises(ValueError, match="line 1") as error:
        _matrix(tmp_path, head + "\n" + ROWS)
    assert repr(head) in str(error.value) and "bare numbers" in str(error.value)


@pytest.mark.parametrize("text, x, doubtful", [
    ("run 12 5\n1 2 3\n4 5 6\n", [12, 5], True),
    ("fields 1 2 3\n0 1 2 3\n10 4 5 6\n", X3, True),
    ("T\\B 1 2 3\n10 4 5 6\n20 7 8 9\n", X3, False),
    ("T\\B 3 2 1\n10 4 5 6\n20 7 8 9\n", X3[::-1], False),
])
def test_a_line_with_words_taken_as_the_x_axis_is_named(tmp_path, caplog, text, x, doubtful):
    """A title such as "run 12 5" has the form of an axis: the log says what was taken."""
    caplog.set_level("INFO")
    assert _matrix(tmp_path, text)[0] == x
    record, = [r for r in caplog.records if "taken as the x axis" in r.getMessage()]
    assert (record.levelname == "WARNING") == doubtful and "line 1" in record.getMessage()


def test_a_matrix_with_every_cell_in_quotes(tmp_path):
    assert _matrix(tmp_path, '"0","1","2","3"\n10,1,2,3\n20,4,5,6\n')[0] == X3
    quoted = _matrix(tmp_path, '"0","1","2"\n"10","4","5"\n"20","7","8"\n')
    assert quoted == [[1, 2], Y2, [[4, 5], [7, 8]]]


def test_a_damaged_first_row_of_a_matrix_is_not_taken_for_the_axis(tmp_path):
    for text in ("T,1,2,3\n10,1,2\n20,4,5,6\n", "T,1,2,3\n10,--,2,3\n20,4,5,6\n",
                 "0 1 3\n10 1 2 3\n20 4 5 6\n", "T,1,2,3\n1O,1,2,3\n20,4,5,6\n",
                 "T,1,2,3\n,5,6,7\n20,4,5,6\n",
                 "T,1,2,3\n10,1,2,=\n60:\n20,4,5,6\n30,7,8,9\n",             # the first row broken
                 "T,1,2,3\n10,1,2,9-\n5=e,1,2,3\n20,4,5,6\n"):
        with pytest.raises(ValueError, match="a.map"):
            _matrix(tmp_path, text)


@pytest.mark.parametrize("head", [",0,1", "-,0,1", "NA;0;1", "n/a,0,1", ",0,1\n-,1"])
def test_read_columns_takes_a_row_with_an_empty_first_cell_as_a_header(tmp_path, caplog, head):
    path = tmp_path / "a.txt"
    d = ";" if ";" in head else ","
    path.write_text(head + f"\n0{d}1.5{d}2.5\n1{d}3.5{d}4.5\n" if head != ",0,1\n-,1"
                    else ",0\n-,1\n0,1.5\n1,3.5\n")
    assert read_columns(path)[1].tolist() == [1.5, 3.5]
    assert "taken as a header" in caplog.text


# ---------------------------------------------------------------- large files, pipes, options

def test_read_columns_and_read_map_have_no_size_limit_of_their_own(tmp_path, monkeypatch):
    monkeypatch.setattr(text_readers.read_text, "__defaults__", (100,))     # its own limit
    path = tmp_path / "a.csv"
    path.write_text(TEXT)
    assert read_columns(path).shape == (3, 30)
    path.write_text("".join(f"{i % 5} {i // 5} {i}.5\n" for i in range(30)))
    assert read_map(path)[2].shape == (6, 5)
    path.write_bytes(b"\0\0\0" * 100)                                 # still refused: binary
    with pytest.raises(ValueError, match="binary"):
        read_map(path)


@pytest.mark.parametrize("sample, name, module", [
    ("text", "TEXT_LIMIT", text_readers), ("andor", "MAX_TEXT", _util)])
def test_a_refusal_for_size_says_what_to_do(tmp_path, monkeypatch, sample, name, module):
    kind, make = SAMPLES[sample]
    main = make(tmp_path)[0]
    monkeypatch.setattr(module, name, 100)
    options = {"limit": 100} if sample == "text" else {}
    with pytest.raises(ValueError, match="cut") as error:
        read_all(main, kind, **options)
    assert main.name in str(error.value)


def _from_a_pipe(tmp_path, content, read):
    if not hasattr(os, "mkfifo"):
        pytest.skip("no named pipes here")
    pipe = tmp_path / "pipe"
    os.mkfifo(pipe)
    writer = threading.Thread(target=pipe.write_bytes, args=(content,), daemon=True)
    writer.start()
    result = read(pipe)
    writer.join(5)
    pipe.unlink()
    return result


def test_a_pipe_is_read(tmp_path):
    content = (DATA / "neutron/mslice.spe").read_bytes()
    table = _from_a_pipe(tmp_path, content, lambda p: read_all(p, "isis-spe"))[0]
    assert _numbers_of([table]) == _numbers_of(read_all(DATA / "neutron/mslice.spe"))
    assert _from_a_pipe(tmp_path, TEXT.encode(), read_columns).shape == (3, 30)


def test_a_wrong_option_is_not_a_damaged_file(tmp_path):
    path = write_nxspe(tmp_path / "a.nxspe")
    with pytest.raises(ValueError, match="^geometry is 'direct' or 'indirect'$"):
        read_all(path, "nxspe", geometry="directt")


def test_labspec_comments_after_the_data(tmp_path):
    path = tmp_path / "a.txt"
    for end in ("# end of export\n", "#\n", "# one\n#two\n"):
        path.write_text(LABSPEC + end)
        assert len(read_all(path, "labspec")[0]) == 30
    _refused(path, LABSPEC + "# end\n600\t1\n", "between", "labspec")


# ---------------------------------------------------------------- the point numbers of a scan

def _ill(np_, points, pal=None):
    """An ILL scan file with these point numbers, and PAL if given."""
    command = f"COMND: SC QH 1 0 0 DQH 0.1 0 0 {np_} MN 1000\n"
    names = "PNT PAL CNTS" if pal else "PNT CNTS"
    rows = "".join(f"{p} {pal[i]} 7\n" if pal else f"{p} 7\n" for i, p in enumerate(points))
    return f"INSTR: IN20\n{command}DATA_:\n{names}\n{rows}"


@pytest.mark.parametrize("content, words", [
    (_ill("NP 3", [1, 2, 3]), None),                             # complete, no end line
    (_ill("np 3", [1, 2, 3]), None),
    (_ill("NP 2", [1, 1, 2, 2], pal=[1, 2, 1, 2]), None),        # polarised: a PNT per PAL
    (_ill("", [1, 2, 3]), None),                                 # nothing to compare with
    (_ill("NP 4", [1, 2, 3]), "NP = 4"),
    (_ill("NP 3", [1, 1, 2, 2], pal=[1, 2, 1, 2]), "NP = 3"),
    (_ill("", [1, 3]), "1, 2, 3"),
    (_ill("", [2, 3]), "1, 2, 3"),
])
def test_ill_points(tmp_path, content, words):
    path = tmp_path / "a.dat"
    path.write_text(content)
    notes = read_all(path, "ill-tas")[0].notes
    assert not notes if words is None else any(words in n for n in notes), notes


# ---------------------------------------------------------------- checks with no damage case

def test_a_stale_size_is_refused(tmp_path, monkeypatch):
    path = tmp_path / "a.bin"
    path.write_bytes(bytes(100))
    real = Path.stat
    monkeypatch.setattr(Path, "stat", lambda p, **k: os.stat_result(
        [*real(p, **k)[:6], 50, *real(p, **k)[7:]]))
    with pytest.raises(ValueError, match="grew"):
        _util.read_bytes(path)


def test_an_spe3_footer_that_starts_late_is_noted(tmp_path):
    content = bytearray(spe3())
    footer = content.index(b"<SpeFormat")
    content[footer:footer] = bytes(24)
    struct.pack_into("<Q", content, 678, footer + 24)
    _noted(tmp_path / "a.spe", bytes(content), "between the last frame", "princeton-spe")


def test_bruker_data_of_another_size_are_refused(tmp_path):
    dsc, dta = _pair("bes3t_cw.DSC", "bes3t_cw.DTA")(tmp_path)
    good = dta.read_bytes()
    for content in (good + good[-16:], good[:-16]):
        dta.write_bytes(content)
        with pytest.raises(ValueError, match="parameter file states"):
            read_all(dsc)


@pytest.mark.parametrize("kind, write", [
    ("mantid-nxs", lambda p: write_mantid(p, [[5.0, 6, 7]] * 3, [[1.0, 2, 3]] * 3)),
    ("nxspe", write_nxspe),
])
def test_hdf5_objects_of_another_kind(tmp_path, kind, write):
    """Each dataset in its turn is a named datatype, or a group: a table or a sentence."""
    h5py = pytest.importorskip("h5py")
    good = write(tmp_path / f"good.{kind}")
    names = []
    with h5py.File(good) as file:
        file.visititems(lambda name, item: names.append(name)
                        if isinstance(item, h5py.Dataset) else None)
    assert names
    path = tmp_path / ("a.nxs" if kind == "mantid-nxs" else "a.nxspe")
    for name in names:
        for other in ("datatype", "group"):
            shutil.copy(good, path)
            with h5py.File(path, "a") as file:
                del file[name]
                if other == "group":
                    file.create_group(name)
                else:
                    file[name] = np.dtype("f8")
            outcome(kind, path, [path.name])
