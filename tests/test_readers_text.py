"""Text, spreadsheet, NumPy and HDF5 readers on files written here by the formats' own rules."""
import datetime
import io
import zipfile

import numpy as np
import pytest

from starkfield._steps import canonical
from starkfield.io import read_columns
from starkfield.readers import detect, formats, read, read_all
from starkfield.readers.text import name_unit


def write(tmp_path, content, name="data.txt"):
    path = tmp_path / name
    path.write_bytes(content.encode() if isinstance(content, str) else content)
    return path


def values(table):
    return {name: column.tolist() for name, column in table.columns.items()}


@pytest.mark.parametrize("content, units", [
    ("Energy (meV),T [K]\n1.5,10\n2.5,20\n", ("meV", "K")),
    ("Energy (meV);T [K]\n1,5;10\n2,5;20\n", ("meV", "K")),
    ('"Energy (meV)","T (K)"\n"1.5","10"\n"2.5","20"\n', ("meV", "K")),
    ("# Energy T\n# meV K\n1.5 10\n2.5 20\n", ("meV", "K")),
    ("run 7, 2.5 h\nEnergy\tT\nmeV\tK\n1,5\t10\n2,5\t20\n", ("meV", "K")),
    ("Energy (meV)  T [K]\n1.5  10\n2.5  20\n", ("meV", "K")),
    ("Energy T\n1.5 10\n2.5 20\n", ("", "")),
])
def test_names_and_units(tmp_path, content, units):
    table = read(write(tmp_path, content))
    assert table.format == "text" and values(table) == {"Energy": [1.5, 2.5], "T": [10, 20]}
    assert tuple(table.units.values()) == units


@pytest.mark.parametrize("title, name, unit", [
    ("Cp (J/(mol K))", "Cp", "J/(mol K)"), ("Cp [J/(mol·K)]", "Cp", "J/(mol·K)"),
    ("chi (a) (emu/mol)", "chi (a)", "emu/mol"), ("M(H) (emu)", "M(H)", "emu"),
    ("J/(mol K)", "J/(mol K)", ""), ("M(H)", "M(H)", ""), ("C (J/(mol K)", "C (J/(mol K)", ""),
])
def test_unit_with_brackets(tmp_path, title, name, unit):
    assert name_unit(title) == (name, unit)
    table = read(write(tmp_path, f"T (K)\t{title}\n2\t0.5\n3\t0.7\n"))
    assert table.units == {"T": "K", name: unit}
    assert "mol" not in unit or canonical(unit) in ("J/(mol K)", "emu/mol")


def test_columns_without_names(tmp_path):
    table = read(write(tmp_path, "1 2 3\n4 5 6\n"))
    assert values(table) == {"column 1": [1, 4], "column 2": [2, 5], "column 3": [3, 6]}


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "utf-16-le", "latin-1"])
def test_encodings(tmp_path, encoding):
    table = read(write(tmp_path, "T (µK);M (emu)\n1;2\n".encode(encoding)))
    assert table.units == {"T": "µK", "M": "emu"} and values(table) == {"T": [1], "M": [2]}


def test_missing_values(tmp_path):
    table = read(write(tmp_path, "a,b,c\n1,,\n2,NA,\n3,4,\n"))
    np.testing.assert_array_equal(table["b"], [np.nan, np.nan, 4])
    assert np.isnan(table["c"]).all() and len(table) == 3


def test_several_blocks(tmp_path):
    text = "# first\nx y\n1 2\n3 4\n\n\n5 6\n\nA B C\n7 8 9\n\nend of file\n"
    tables = read_all(write(tmp_path, text))
    assert [t.label for t in tables] == ["block 1", "block 2", "block 3"]
    assert [len(t) for t in tables] == [2, 1, 1] and list(tables[2].columns) == ["A", "B", "C"]
    assert tables[2].meta["footer"] == ["end of file"]
    assert len(read(write(tmp_path, "1 2\n\n3 4\n"))) == 2          # one empty line: one table


@pytest.mark.parametrize("content, line", [
    ("x y\n1 2\n3 4 5\n6 7\n", 3), ("1 2\n3\n4 5\n", 2), ("x y\n1 2 err\n3 4\n5 6\n", 2),
    ("a,b\n1,2\n3,4,5\n6,7\n", 3), ("1 2\nEND\n3 4\n", 2), ("x,y\n1,2\n3,4\n5\n6,7\n", 4),
    ("x,y,z\n1,2,3\n4,5,6\n7.\n8,9,10\n", 4), ("x;y\n1,5;2\n3,5;4\n5\n6;7\n", 4),
])
def test_bad_rows_name_their_line(tmp_path, content, line):
    with pytest.raises(ValueError, match=f"line {line}:"):
        read(write(tmp_path, content))


def test_comment_signs_can_be_chosen(tmp_path):
    assert len(read(write(tmp_path, "1 2\nEND\n"), comments=("#", "END"))) == 1


@pytest.mark.parametrize("content, message", [
    ("only words\n", "no numbers"), (b"\x01\0\0\0\x02\0\0\0abc" * 20, "binary|no numbers"),
    ("", "no numbers"),
])
def test_text_that_is_none(tmp_path, content, message):
    with pytest.raises(ValueError, match=message):
        read(write(tmp_path, content), format="text")


def test_large_text_is_refused(tmp_path):
    with pytest.raises(ValueError, match="too large"):
        read(write(tmp_path, "1 2\n" * 100), limit=50)


def test_read_columns_reads_utf16_as_well(tmp_path):
    assert read_columns(write(tmp_path, "x y\n1 2\n".encode("utf-16"))).tolist() == [[1], [2]]


def test_npy_and_npz(tmp_path):
    np.save(tmp_path / "a.npy", np.arange(6.0).reshape(3, 2))
    assert values(read(tmp_path / "a.npy")) == {"column 1": [0, 2, 4], "column 2": [1, 3, 5]}
    np.savez(tmp_path / "a.npz", **{"E (meV)": np.arange(3), "I": np.ones(3), "Ei": 25.0,
                                    "other": np.arange(5), "cube": np.zeros((2, 2, 2))})
    first, second = read_all(tmp_path / "a.npz")
    assert first.units == {"E": "meV", "I": ""} and first.meta["Ei"] == 25
    assert values(second) == {"other": [0, 1, 2, 3, 4]} and "cube" in first.notes[0]


def test_hostile_numpy_files(tmp_path):
    np.save(tmp_path / "o.npy", np.array([{}], dtype=object), allow_pickle=True)
    with pytest.raises(ValueError, match="not unpickled"):
        read(tmp_path / "o.npy")
    huge = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        huge, {"descr": "<f8", "fortran_order": False, "shape": (10**12,)})
    with pytest.raises(ValueError, match="more than the file holds"):
        read(write(tmp_path, huge.getvalue(), "h.npy"))
    with zipfile.ZipFile(tmp_path / "h.npz", "w") as archive:
        archive.writestr("x.npy", huge.getvalue())
    with pytest.raises(ValueError, match="more than the file holds"):
        read(tmp_path / "h.npz")
    for name, content in [("cut.npy", b"\x93NUMPY\x01\x00"), ("cut.npz", b"PK\x03\x04")]:
        with pytest.raises(ValueError):
            read(write(tmp_path, content, name))


def test_xlsx(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "run"
    for row in [["Er glass"], ["E (meV)", "I", None, "T (K)"], [1, 2.5, None, 3],
                [2, None, None, 4], [3, 4.5]]:
        sheet.append(row)
    other = book.create_sheet("more")
    other.append(["x", "y"])
    other.append([1, 2])
    book.save(tmp_path / "a.xlsx")
    left, right, more = read_all(tmp_path / "a.xlsx")
    assert (left.label, right.label, more.label) == ("run!A3:B5", "run!D3:D4", "more")
    assert left.units == {"E": "meV", "I": ""} and left.meta["header"][0] == "Er glass"
    np.testing.assert_array_equal(left["I"], [2.5, np.nan, 4.5])
    assert values(right) == {"T": [3, 4]} and right.units["T"] == "K"
    sheet["B4"] = "bad"
    book.save(tmp_path / "b.xlsx")
    changed = read_all(tmp_path / "b.xlsx")[0]
    assert np.isnan(changed["I"][1]) and "row 4" in changed.notes[0]
    sheet["B4"] = "=A4*2"                                 # no program has computed it
    book.save(tmp_path / "c.xlsx")
    (kept,) = read_all(tmp_path / "c.xlsx")               # the other sheet is read
    assert kept.label == "more" and "sheet 'run': not read: run!B4" in "\n".join(kept.notes)
    with pytest.raises(ValueError, match="run!B4"):
        read(tmp_path / "c.xlsx", part="run")
    with pytest.raises(ValueError, match="not a readable"):
        read_all(write(tmp_path, "no zip", "d.xlsx"))


def test_hdf5(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "a.nxs"
    with h5py.File(tmp_path / "other.h5", "w") as file:
        file["secret"] = np.arange(3.0)
    with h5py.File(path, "w") as file:
        group = file.create_group("entry/data")
        group["E"] = np.arange(3.0)
        group["E"].attrs["units"] = "meV"
        group["I"] = np.arange(3)
        group["temperature"] = 4.0
        group["outside"] = h5py.ExternalLink(str(tmp_path / "other.h5"), "secret")
        file["entry/again"] = file["entry"]                             # a cycle of hard links
    table = read(path)
    assert detect(path) == ["hdf5"] and table.label == "/entry/data"
    assert table.units == {"E": "meV", "I": ""} and values(table)["I"] == [0, 1, 2]
    assert table.meta["temperature"] == 4 and "outside" in table.notes[0]
    with pytest.raises(ValueError, match="not a readable HDF5"):
        read(write(tmp_path, b"\x89HDF\r\n\x1a\n" + b"junk", "cut.h5"))


def test_registry():
    assert {"text", "xlsx", "npy", "npz", "hdf5"} <= set(formats())


@pytest.mark.parametrize("content, numbers, words", [
    ("B,M,E\n1,OVLD,OVLD\n2,5,1\n3,6,1\n", {"B": [1, 2, 3], "M": [-1, 5, 6], "E": [-1, 1, 1]}, {}),
    ("a,b\nNA,NA\n2,3\n", {"a": [-1, 2], "b": [-1, 3]}, {}),
    ("sample,B,M\nA,1,2\nA,2,3\n,3,4\n,4,5\n", {"B": [1, 2, 3, 4], "M": [2, 3, 4, 5]},
     {"sample": ["A", "A", "", ""]}),
    ("name,T,M\nsampleA,2,1\nsampleB,3,4\n1,4,5\n2,5,6\n", {"T": [2, 3, 4, 5], "M": [1, 4, 5, 6]},
     {"name": ["sampleA", "sampleB", "1", "2"]}),
    ("time,B,M\n12:00:01,1,2\n", {"B": [1], "M": [2]}, {"time": ["12:00:01"]}),
    ("x\ty\n1.0D+03\t-\n2\t3\n", {"x": [1000, 2], "y": [-1, 3]}, {}),
])
def test_nothing_is_dropped(tmp_path, content, numbers, words):
    """Rows with words stay (-1 stands for nan), and every column set aside or nan has a note."""
    table = read(write(tmp_path, content))
    assert {n: np.nan_to_num(c, nan=-1).tolist() for n, c in table.columns.items()} == numbers
    assert table.text == words
    changed = sum(np.isnan(c).any() for c in table.columns.values()) + len(words)
    assert len(table.notes) == changed


def test_notes_name_the_cells(tmp_path):
    table = read(write(tmp_path, "B,M\n1,2\n2,OVLD\n3,OVLD\n4,5\n5,6\n"))
    assert table.notes == ["column 'M': 2 cells are not numbers ('OVLD') and are nan, the first in "
                           "line 3"]


def test_every_part_is_returned_or_named(tmp_path):
    first, second = read_all(write(tmp_path, "x,y\n1,2\n3,4\n\nsample,T\nA,10\nB,20\n\nThe end\n"))
    assert second.text == {"sample": ["A", "B"]} and values(second) == {"T": [10, 20]}
    assert "line 9" in second.notes[-1] and second.meta["footer"] == ["The end"]


@pytest.mark.parametrize("header, units", [
    ("Field,Moment\nGauss,memu", ("Gauss", "memu")),
    ("Temperature\tHeat\ndegC\tmW", ("degC", "mW")),
])
def test_unknown_units_do_not_replace_the_names(tmp_path, header, units):
    rows = "\n1\t2\n" if "\t" in header else "\n1,2\n"
    table = read(write(tmp_path, header + rows))
    assert tuple(table.units.values()) == units and list(table.columns)[0] in header.split("\n")[0]
    assert "taken as names" in table.notes[0]


def test_a_title_that_could_be_names_is_noted(tmp_path):
    table = read(write(tmp_path, "Title line\nField Moment\n1 2\n"))
    assert list(table.columns) == ["Field", "Moment"] and "Title line" in table.notes[0]


def test_column_names_that_are_numbers(tmp_path):
    path = write(tmp_path, "T\\B,100,200\n1,2,3\n4,5,6\n")
    table = read(path)
    assert len(table) == 3 and "skip=1" in table.notes[-1]       # nothing lost, and said
    named = read(path, skip=1)
    assert values(named) == {"T\\B": [1, 4], "100": [2, 5], "200": [3, 6]} and not named.notes


def test_decimal_comma_or_two_columns(tmp_path):
    path = write(tmp_path, "1,5\n2,5\n")
    with pytest.raises(ValueError, match="delimiter="):
        read(path)
    assert values(read(path, delimiter=",")) == {"column 1": [1, 2], "column 2": [5, 5]}
    assert values(read(path, decimal=",")) == {"column 1": [1.5, 2.5]}
    with pytest.raises(ValueError, match="decimal="):
        read(write(tmp_path, "1,5;2\n3;4.5\n"))


def test_columns_of_words_in_a_workbook_and_in_arrays(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.Workbook()
    book.active.title = "ok"
    for row in [["x", "y"], [1, 2], ["3", "OVLD"], [4, 5]]:
        book.active.append(row)
    for title, rows in [("samples", [["Sample", "TV"], ["Fe1", 121.5], ["Fe2", 122.8]]),
                        ("readme", [["measured on Monday"]]), ("blank", [])]:
        sheet = book.create_sheet(title)
        for row in rows:
            sheet.append(row)
    book.save(tmp_path / "a.xlsx")
    first, second = read_all(tmp_path / "a.xlsx")
    assert np.isnan(first["y"][1]) and "OVLD" in first.notes[0]
    assert second.text == {"Sample": ["Fe1", "Fe2"]} and second["TV"].tolist() == [121.5, 122.8]
    notes = " ".join(first.notes)
    assert "'readme'" in notes and "measured on Monday" in notes and "'blank' is empty" in notes
    np.savez(tmp_path / "a.npz", x=np.arange(3.0), name=np.array(["a", "b", "c"]),
             other=np.array(["d", "e"]))
    table = read(tmp_path / "a.npz")
    assert table.text == {"name": ["a", "b", "c"]} and "other (words, 2" in table.notes[0]


def test_hdf5_data_stored_elsewhere_is_not_followed(tmp_path):
    h5py = pytest.importorskip("h5py")
    (tmp_path / "secret.bin").write_bytes(np.arange(3.0).tobytes())
    with h5py.File(tmp_path / "a.h5", "w") as file:
        file["x"] = np.arange(3.0)
        file.create_dataset("out", (3,), "f8", external=[(str(tmp_path / "secret.bin"), 0, 24)])
        file["sample"] = np.array([b"a", b"b", b"c"])
    table = read(tmp_path / "a.h5")
    assert list(table.columns) == ["x"] and "stored elsewhere" in table.notes[0]
    assert table.text == {"sample": ["a", "b", "c"]}


def test_a_workbook_that_unpacks_too_large(tmp_path):
    pytest.importorskip("openpyxl")
    with zipfile.ZipFile(tmp_path / "a.xlsx", "w", zipfile.ZIP_DEFLATED) as archive:
        with archive.open("xl/big.xml", "w") as member:
            for _ in range(201):
                member.write(bytes(1_000_000))
    with pytest.raises(ValueError, match="unpacks to"):
        read(tmp_path / "a.xlsx")


def test_empty_cells_at_the_ends_of_a_tab_line(tmp_path):
    table = read(write(tmp_path, "n\tT\tM\n\t2\t3\n2\t\t\n3\t4\t5\n"))
    np.testing.assert_array_equal(table["n"], [np.nan, 2, 3])
    np.testing.assert_array_equal(table["T"], [2, np.nan, 4])
    assert len(table) == 3 and "first row of data" in table.notes[0]


def test_names_above_lines_of_units(tmp_path):
    """As some programs export: names, then lines of units with empty cells."""
    table = read(write(tmp_path, "T\tchi\nTemperature (K)\t\nTemperature (K)\t\n2\t3\n"))
    assert list(table.columns) == ["T", "chi"] and "from 'T\\tchi'" in table.notes[0]
    table = read(write(tmp_path, "T\tC\n\tmJ/gK\n\t12\n0.5\t1\n0.6\t2\n"))
    assert len(table) == 3 and list(table.columns) == ["T", "C"]           # the "12" is kept
    assert any("skip=3" in note for note in table.notes)


@pytest.mark.parametrize("text, names", [
    ("Mass (mg);12.3\nB (T);M (emu)\n1,5;2,5\n3,5;4,5\n", ["B", "M"]),
    ("Temperature,4.2,K\nB,M,E\n1,2,3\n4,5,6\n", ["B", "M", "E"]),
    ("Mass,12.3\nDate,2024\n\nB,M\n1,2\n3,4\n", ["B", "M"]),
    ("[Info]\nINFO\tmass\t12.3\n[Data]\nB (T)\tM (emu)\n1\t2\n3\t4\n", ["B", "M"]),
    ("2024 run\nB M E\n1 2 3\n4 5 6\n", ["B", "M", "E"]),
])
def test_lines_with_numbers_above_the_names_are_header(tmp_path, text, names):
    table = read(write(tmp_path, text))
    assert list(table.columns) == names and len(table) == 2
    assert text.split("\n")[0] in table.meta["header"]
    assert any("above the column names" in note for note in table.notes)


@pytest.mark.parametrize("text, footer", [
    ("B,M,E\n1,10,1\n2,20,1\n\nTotal,3,\n", ["Total,3,"]),
    ("B,M,E\n1,10,1\n2,20,1\n\nMean,20,1\nMax,30,1\n", ["Mean,20,1", "Max,30,1"]),
    ("B,M,E\n1,10,1\n2,20,1\nTotal,3,\n", ["Total,3,"]),
    ("B,M,E\n1,10,1\n2,20,1\nEND\n", ["END"]),
    ("B,M,E\n1,10,1\n2,20,1\n3 points\n", ["3 points"]),
    ("B,M,E\n1,10,1\n2,20,1\n3,3\n", ["3,3"]),
    ("B,M,E\n1,10,1\n2,20,1\n\n3\n", ["3"]),
    ("B,M,E\n1,10,1\n2,20,1\n\n3,,\n", ["3,,"]),
    ("B,M,E\n1,10,1\n2,20,1\nEND\n3 points\n", ["END", "3 points"]),
    ("B M\n1 10\n2 20\n3 points\n", ["3 points"]),
])
def test_lines_below_the_table_are_footer(tmp_path, text, footer):
    table = read(write(tmp_path, text))
    assert table["B"].tolist() == [1, 2] and table["M"].tolist() == [10, 20] and not table.text
    assert table.meta["footer"] == footer
    first = text.split("\n").index(footer[0]) + 1
    assert any(f"line {first} " in note and repr(footer[0]) in note for note in table.notes)


def test_footers_of_a_workbook_name_their_cells(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.append(["Measured", datetime.datetime(2024, 3, 5)])
    for row in (["B", "M"], [1, 10], [2, 20], ["Total", 30], ["3 points"]):
        sheet.append(row)
    book.save(tmp_path / "a.xlsx")
    table = read(tmp_path / "a.xlsx")
    assert values(table) == {"B": [1, 2], "M": [10, 20]} and not table.text
    assert table.meta["footer"] == ["Total  30", "3 points"]
    assert any("row A5:B5" in note and "Total" in note for note in table.notes)
    assert any("row A1:B1" in note and "above the column names" in note for note in table.notes)


def test_a_ruled_line_is_not_a_name(tmp_path):
    table = read(write(tmp_path, "B     M\n-----  -----\n1     2\n=====\n3     4\n"))
    assert values(table) == {"B": [1, 3], "M": [2, 4]} and set(table.units.values()) == {""}


def test_the_delimiter_is_that_of_most_rows(tmp_path):
    for text in ("x,y\n1,2\n3,4\n5,6\n7 points; done\n", "x;y\n1;2\n3;4\n5;6\n7 ok\n"):
        table = read(write(tmp_path, text))
        assert values(table) == {"x": [1, 3, 5], "y": [2, 4, 6]}


def test_a_blank_line_and_another_width_start_a_table(tmp_path):
    first, second = read_all(write(tmp_path, "1,2,3\n4,5,6\n\n7,8\n9,10\n"))
    assert len(first.columns) == 3 and values(second) == {"column 1": [7, 9], "column 2": [8, 10]}


def test_a_wider_line_above_a_workbook_table_adds_no_column(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.Workbook()
    for row in (["Temperature", 4, "K"], ["B", "M"], [1, 10], [2, 20]):
        book.active.append(row)
    book.save(tmp_path / "a.xlsx")
    assert values(read(tmp_path / "a.xlsx")) == {"B": [1, 2], "M": [10, 20]}


def test_hdf5_damaged_global_heap_does_not_hang(tmp_path):
    """A heap object of length zero (the free space, index 0) makes libhdf5 loop forever."""
    h5py = pytest.importorskip("h5py")
    with h5py.File(tmp_path / "a.h5", "w") as file:
        file["x"] = np.arange(3.0)
        file.create_dataset("sample", data=["a", "bb", "c"], dtype=h5py.string_dtype())
    content = bytearray((tmp_path / "a.h5").read_bytes())
    at = content.index(b"GCOL")
    content[at + 16:at + 32] = bytes(16)
    (tmp_path / "bad.h5").write_bytes(bytes(content))
    with pytest.raises(ValueError, match="global heap"):
        read(tmp_path / "bad.h5")


def test_a_sheet_that_cannot_be_read_does_not_take_the_others(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.Workbook()
    good = book.active
    good.title = "results"
    for row in [["T (K)", "chi"], [2, 0.5], [3, 0.4]]:
        good.append(row)
    raw = book.create_sheet("raw")                        # a line of words between numbers
    for row in [[1, 2], ["Release 1.1.16"], [3, 4]]:
        raw.append(row)
    stale = book.create_sheet("stale")                    # a formula that no program computed
    stale.append([1, "=A1*2"])
    book.save(tmp_path / "a.xlsx")

    (table,) = read_all(tmp_path / "a.xlsx")
    assert table.label == "results" and values(table) == {"T": [2, 3], "chi": [0.5, 0.4]}
    notes = "\n".join(table.notes)
    assert "sheet 'raw': not read: line 2: not a row of numbers" in notes, notes
    assert "sheet 'stale': not read" in notes and "no value of this formula" in notes
    assert read(tmp_path / "a.xlsx", part="results").label == "results"
    for part, why in (("raw", "line 2: not a row of numbers"), ("stale", "formula")):
        with pytest.raises(ValueError, match=f"sheet '{part}': not read: .*{why}"):
            read(tmp_path / "a.xlsx", part=part)

    del book["results"], book["stale"]                    # nothing left: an error, as before
    book.save(tmp_path / "b.xlsx")
    with pytest.raises(ValueError, match="sheet raw, line 2: not a row of numbers"):
        read_all(tmp_path / "b.xlsx")


def test_a_table_that_cannot_be_read_does_not_take_the_others_of_its_sheet(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "run"
    for row in [["a", "b"], [1, 2], ["stray"], [3, 4], [], [], ["x", "y"], [5, 6], [7, 8]]:
        sheet.append(row)
    book.save(tmp_path / "a.xlsx")
    (table,) = read_all(tmp_path / "a.xlsx")     # neither half of the broken table is returned
    assert values(table) == {"x": [5, 7], "y": [6, 8]}
    assert "sheet 'run': a table is not returned: line 3" in "\n".join(table.notes), table.notes


def test_the_command_line_names_the_sheets_that_it_cannot_read(tmp_path, capsys):
    openpyxl = pytest.importorskip("openpyxl")
    from starkfield.cli import main
    book = openpyxl.Workbook()
    for row in [["T (K)", "chi"], [2, 0.5]]:
        book.active.append(row)
    book.create_sheet("two").append([1, 2])
    bad = book.create_sheet("bad")
    for row in [[1, 2], ["text"], [3, 4]]:
        bad.append(row)
    book.save(tmp_path / "a.xlsx")
    assert not main(["data", str(tmp_path / "a.xlsx")])
    assert capsys.readouterr().out.count("sheet 'bad': not read") == 1
    assert main(["data", str(tmp_path / "a.xlsx"), "--part", "bad"])
    assert "not a row of numbers" in capsys.readouterr().err


def test_a_headed_table_below_lines_that_cannot_be_read(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")           # a MultiVu file pasted into a sheet
    book = openpyxl.Workbook()
    for row in [["[Header]"], ["TIME", 1, 2], ["INFO"], ["OPEN", 3, 4],
                ["[Data]"], ["Comment", "Temperature (K)", "Moment (emu)"], [None, 2, 0.5],
                [None, 3, 0.4]]:
        book.active.append(row)
    book.save(tmp_path / "a.xlsx")
    table = read_all(tmp_path / "a.xlsx")[-1]
    assert table["Temperature"].tolist() == [2, 3] and table["Moment"].tolist() == [0.5, 0.4]
    assert "a table is not returned: line 3" in "\n".join(table.notes), table.notes


def _three_fields(path, bad: int):
    """A workbook of three sheets of which the one at ``bad`` cannot be read."""
    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.Workbook()
    book.remove(book.active)
    for i, name in enumerate(["5 T", "1 T", "0.1 T"]):
        sheet = book.create_sheet(name)
        rows = [["T (K)", "chi"], [2, i], [3, i]]
        for row in rows[:2] + [["sample moved"]] + rows[2:] if i == bad else rows:
            sheet.append(row)
    book.save(path)
    return path


def test_a_number_never_means_another_sheet(tmp_path, capsys):
    from starkfield.cli import main
    from starkfield.gui import state
    from starkfield.recipe import propose

    first = _three_fields(tmp_path / "first.xlsx", bad=0)
    for number in (0, 1, -3):                   # counted over a sheet of unknown length
        with pytest.raises(ValueError, match="'1 T', '0.1 T'"):
            read(first, part=number)
    assert read(first, part=-1).label == read(first, part="0.1 T").label == "0.1 T"
    assert read(first, part=-2).label == "1 T"  # nothing is missing between these and the end
    assert not main(["data", str(first)])
    out = capsys.readouterr().out
    assert "part '1 T'" in out and "part 0" not in out and "part 1" not in out
    assert main(["data", str(first), "--part", "0"])
    assert "'1 T', '0.1 T'" in capsys.readouterr().err
    info = state.inspect_file(first)            # the window has a list and counts in it
    columns, _ = state.suggest_columns(info, "susceptibility", 1)
    assert columns["T"] == "T"
    assert propose(first, "susceptibility", part="1 T")[0].part == "1 T"

    middle = _three_fields(tmp_path / "middle.xlsx", bad=1)
    assert read(middle, part=0).label == "5 T" and read(middle, part=-1).label == "0.1 T"
    for number in (1, -2):
        with pytest.raises(ValueError, match="'5 T', '0.1 T'"):
            read(middle, part=number)
    assert not main(["data", str(middle), "--part", "0.1 T"])
    assert "part '0.1 T'" in capsys.readouterr().out

    good = _three_fields(tmp_path / "good.xlsx", bad=-1)
    assert [read(good, part=n).label for n in (0, 1, 2, -3)] == ["5 T", "1 T", "0.1 T", "5 T"]
    assert not main(["data", str(good), "--part", "2"])
    assert "'0.1 T'" in capsys.readouterr().out


def test_the_window_writes_a_name_where_a_number_is_not_certain(tmp_path):
    pytest.importorskip("PySide6")
    from starkfield.gui import state
    from starkfield.gui.importer import FileState, build_recipe

    for bad, part in [(0, "1 T"), (-1, 0)]:
        path = _three_fields(tmp_path / f"{bad}.xlsx", bad=bad)
        info = state.inspect_file(path)
        fs = FileState(path, "chi", info=info, kind="susceptibility",
                       columns={"T": "T", "chi": "chi"}, units={"chi": "emu/mol"},
                       options={"field": "1"})
        assert build_recipe(fs)[0].part == part


@pytest.mark.parametrize("name", ["new.xls", "new", "new.xlsx"])
def test_a_workbook_is_known_by_its_content(tmp_path, name):
    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.Workbook()
    for row in [["x", "y"], [1, 2], [3, 4]]:
        book.active.append(row)
    book.save(tmp_path / name)
    assert detect(tmp_path / name) == ["xlsx"]
    for format in (None, "xlsx"):
        assert values(read(tmp_path / name, format)) == {"x": [1.0, 3.0], "y": [2.0, 4.0]}


@pytest.mark.parametrize("name", ["old.xls", "locked.xlsx"])
def test_an_old_workbook_is_refused_with_what_to_do(tmp_path, name):
    path = write(tmp_path, b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + bytes(600), name)
    for format in (None, "xlsx"):
        with pytest.raises(ValueError, match="old format .* save it as .xlsx"):
            read(path, format)


def test_a_zip_archive_of_numbers_is_no_workbook(tmp_path):
    np.savez(tmp_path / "a.npz", x=np.arange(3.0))
    np.savez(tmp_path / "b.xls.npz", x=np.arange(3.0))
    assert detect(tmp_path / "a.npz") == ["npz"] == detect(tmp_path / "b.xls.npz")
