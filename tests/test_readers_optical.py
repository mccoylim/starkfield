"""Optical readers: published examples, real files (tests/data/optical/SOURCES.md), bad input."""
import struct
from pathlib import Path

import numpy as np
import pytest

from starkfield.readers import detect, formats, read, read_all

DATA = Path(__file__).parent / "data" / "optical"


def save(tmp_path, name, content):
    path = tmp_path / name
    path.write_bytes(content if isinstance(content, bytes) else content.encode("latin-1"))
    return path


# ----------------------------------------------------------------------------- JCAMP-DX

# McDonald and Wilks, Appl. Spectrosc. 42, 151 (1988), Table VI: 53 ordinates, written there as a
# fixed-width table (VI.1) and in DIFDUP form (VI.3).
FIXED = """599.860 0 0 0 0 2 4 4 4 7
617.220 5 4 4 5 5 7 10 11 11
634.579 6 5 7 6 9 9 7 10 10
651.938 9 10 11 12 15 16 16 14 17
669.298 38 38 35 38 42 47 54 59 66
686.657 75 78 88 96 104 110 121 128"""
DIFDUP = """599.860@VKT%TLkj%J%KLJ%njKjL%kL%jJULJ%kLK1%lLMNPNPRLJ0QTOJ1P
700.158A28 $$ checkpoint"""


def jcamp(data, npoints=53, extra=""):
    return (f"##TITLE= Table VI\n##JCAMP-DX= 4.24\n##DATA TYPE= INFRARED SPECTRUM\n"
            f"##XUNITS= 1/CM\n##YUNITS= ABSORBANCE\n##FIRSTX= 599.860\n##LASTX= 700.158\n"
            f"##NPOINTS= {npoints}\n##YFACTOR= 0.001\n{extra}##XYDATA= (X++(Y..Y))\n{data}\n##END=\n")


@pytest.mark.parametrize("data", [FIXED, DIFDUP], ids=["AFFN", "DIFDUP"])
def test_jcamp_published_example(tmp_path, data):
    table = read(save(tmp_path, "vi.jdx", jcamp(data)))
    expected = [int(s) for line in FIXED.split("\n") for s in line.split()[1:]]
    assert np.allclose(table["intensity"], 0.001 * np.array(expected), rtol=0, atol=1e-12)
    assert table["wavenumber"][[0, -1]] == pytest.approx([599.860, 700.158])
    assert np.diff(table["wavenumber"]) == pytest.approx(np.full(52, (700.158 - 599.860) / 52))
    assert table.units == {"wavenumber": "cm^-1", "intensity": "ABSORBANCE"}
    assert table.format == "jcamp"


def test_jcamp_forms_of_table_viib(tmp_path):
    """Table VIIb: the same ten ordinates in PAC, SQZ, DIF and DIFDUP form."""
    expected = [1, 2, 3, 3, 2, 1, 0, -1, -2, -3]
    for form in ("1+2+3+3+2+1+0-1-2-3", "1BCCBA@abc", "1JJ%jjjjjj", "1JT%jX"):
        text = (f"##TITLE= x\n##FIRSTX= 1\n##LASTX= 10\n##NPOINTS= 10\n"
                f"##XYDATA= (X++(Y..Y))\n1{form if form[0] == '+' else ' ' + form}\n##END=\n")
        assert read(save(tmp_path, "a.dx", text))["intensity"] == pytest.approx(expected), form


def test_jcamp_points_peaks_and_compound(tmp_path):
    inner = "##TITLE= a\n##XUNITS= NANOMETERS\n##YFACTOR= 2\n##XYPOINTS= (XY..XY)\n400, 1; 500, ?\n"
    peaks = "##TITLE= b\n##PEAK TABLE= (XYW..XYW)\n10,5,1 20,7,2\n##END=\n"
    text = f"##TITLE= both\n##DATA TYPE= LINK\n##BLOCKS= 2\n{inner}##END=\n{peaks}##END=\n"
    a, b = read_all(save(tmp_path, "c.jdx", text))
    assert (a.label, a.units["wavelength"]) == ("a", "nm")
    assert a["intensity"][0] == 2 and np.isnan(a["intensity"][1])
    assert b["x"].tolist() == [10, 20] and b["width"].tolist() == [1, 2]


@pytest.mark.parametrize("text, message", [
    (jcamp(FIXED, npoints=54), "53 ordinates"),
    (jcamp(FIXED, npoints=10**12), "points declared"),
    (jcamp(DIFDUP.replace("A28", "A29")), "Y check"),
    (jcamp(FIXED.replace("634.579", "934.579")), "X check"),
    (jcamp("599.860 1" + "S9999999", npoints=53), "duplicate count"),
    (jcamp(FIXED).replace("##END=", ""), "END"),
    ("##TITLE= x\n##NTUPLES= NMR\n##END=\n", "NTUPLES"),
])
def test_jcamp_bad_files(tmp_path, text, message):
    with pytest.raises(ValueError, match=message):
        read(save(tmp_path, "bad.jdx", text))


# ----------------------------------------------------------------------------- SPC

def spc_bytes(flags=0, fexp=-128, npoints=3, nsub=1, body=b"", xtype=3, zinc=0.0):
    head = struct.pack("<BBBbIddIBBB", flags, 0x4B, 0, fexp, npoints, 400.0, 500.0, nsub, xtype, 2, 0)
    head = head.ljust(312, b"\0") + struct.pack("<f", zinc)
    return head.ljust(512, b"\0") + body


def subfile(values, z=0.0, kind="f", exponent=0):
    return struct.pack("<BbHfffIIf4x", 0, exponent, 0, z, z + 1, 0, 0, 0, 0) + struct.pack(
        f"<{len(values)}{kind}", *values)


def test_spc_even_common_and_own_abscissae(tmp_path):
    """Float ordinates on an even abscissa (FFIRST to FLAST), on a common list after the header
    (TXVALS) and on a list of every subfile without a directory (TXYXYS)."""
    even = read(save(tmp_path, "e.spc", spc_bytes(xtype=1, body=subfile([0.5, -1.5, 2.5]))))
    assert (even.format, even.units) == ("spc", {"wavenumber": "cm^-1", "intensity": "Absorbance"})
    assert even["wavenumber"].tolist() == [400, 450, 500]
    assert even["intensity"].tolist() == [0.5, -1.5, 2.5]
    common = np.array([9, 7, 2], "<f4").tobytes() + subfile([1, 2, 3])
    table = read(save(tmp_path, "c.spc", spc_bytes(flags=0x80, xtype=4, body=common)))
    assert table["time"].tolist() == [9, 7, 2] and table["intensity"].tolist() == [1, 2, 3]

    def sub(x, y):
        return (struct.pack("<BbHfffIIf4x", 0, 0, 0, 0, 0, 0, len(x), 0, 0)
                + np.array(x, "<f4").tobytes() + np.array(y, "<f4").tobytes())

    body = sub([1, 2, 3], [4, 5, 6]) + sub([10, 20], [30, 40])
    a, b = read_all(save(tmp_path, "o.spc", spc_bytes(flags=0xC4, npoints=0, nsub=2, body=body)))
    assert a["wavelength"].tolist() == [1, 2, 3] and b["wavelength"].tolist() == [10, 20]
    assert b["intensity"].tolist() == [30, 40]


def test_spc_log_text_is_kept(tmp_path):
    body = subfile([1.0, 2.0, 3.0])
    log = struct.pack("<5I", 64 + 6, 64, 64, 0, 0).ljust(64, b"\0") + b"a=1\r\n\0"
    content = bytearray(spc_bytes(body=body + log))
    struct.pack_into("<I", content, 248, 512 + len(body))
    assert read(save(tmp_path, "l.spc", bytes(content))).meta["log"] == "a=1"


def test_spc_scaled_integers_and_multifile(tmp_path):
    """y = integer * 2**(exponent - 32 or 16); even z from the increment of the header."""
    one = read(save(tmp_path, "a.spc", spc_bytes(fexp=2, body=subfile([2**30] * 3, kind="i"))))
    assert one["intensity"].tolist() == [1, 1, 1] and one["wavelength"].tolist() == [400, 450, 500]
    short = spc_bytes(flags=1, fexp=2, body=subfile([2**14] * 3, kind="h"))
    assert read(save(tmp_path, "b.spc", short))["intensity"].tolist() == [1, 1, 1]
    multi = spc_bytes(flags=4, nsub=2, zinc=2.5, body=subfile([1, 2, 3], 10) + subfile([4, 5, 6]))
    tables = read_all(save(tmp_path, "m.spc", multi))
    assert [t.meta["z"] for t in tables] == [10, 12.5]
    assert tables[1]["intensity"].tolist() == [4, 5, 6]


@pytest.mark.parametrize("content, message", [
    (spc_bytes(npoints=2**31, body=b"\0" * 64), "points declared"),
    (spc_bytes(npoints=1000, body=b"\0" * 64), "truncated"),
    (spc_bytes(flags=4, nsub=2**31, body=b"\0" * 64), "tables"),
    (spc_bytes(flags=0xC4, nsub=1, npoints=0, body=b"\0" * 32), "points declared"),
    (b"\0\x4d" + b"\0" * 600, "new-format"),
    (b"short", "new-format"),
])
def test_spc_bad_files(tmp_path, content, message):
    with pytest.raises(ValueError, match=message):
        read(save(tmp_path, "bad.spc", content), format="spc")


def test_spc_is_told_from_bruker_epr(tmp_path):
    """.spc is also Bruker's extension for bare numbers: a real Bruker file and two synthetic
    ones are not taken for Galactic files by their content."""
    spc = formats()["spc"]
    assert spc.sniff(spc_bytes(body=subfile([1.0, 2.0, 3.0])))
    assert not spc.sniff((DATA / "bruker_epr_not_spc.spc").read_bytes())
    t = np.linspace(0, 30, 2048)
    for values in ((1e5 * np.sin(t)).astype(">i4"), np.sin(t).astype("<f4")):
        assert not spc.sniff(values.tobytes())
    with pytest.raises(ValueError, match="new-format"):
        read(DATA / "bruker_epr_not_spc.spc", format="spc")


# ----------------------------------------------------------------------------- Princeton SPE

def test_spe2_real_step_and_glue():
    """Andor's SPE 2.5 export: the polynomial of pixels 1 ... 4711 spans 150 to 850 nm; maximum
    and mean counts as in the tests of antoinetue/spexread."""
    table = read(DATA / "andor_step_and_glue.spe")
    assert (table.format, len(table), table.units["wavelength"]) == ("princeton-spe", 4711, "nm")
    assert table["wavelength"][[0, -1]] == pytest.approx([150, 850], abs=1e-4)
    assert table["intensity"].max() == pytest.approx(2338.5261, abs=1e-4)
    assert table["intensity"].mean() == pytest.approx(2324.5513, abs=1e-3)


FOOTER = """<SpeFormat version="3.0" xmlns="http://www.princetoninstruments.com/spe/2009">
<DataFormat><DataBlock type="Frame" count="2" pixelFormat="MonochromeUnsigned16" size="16"
 stride="24"><DataBlock type="Region" calibrations="1,2" width="4" height="1" size="8" stride="8"/>
<DataBlock type="Region" calibrations="1,3" width="2" height="2" size="8" stride="8"/></DataBlock>
</DataFormat><Calibrations>
<WavelengthMapping id="1" orientation="Normal"><Wavelength>500,501,502,503,504,505,506,507
</Wavelength></WavelengthMapping>
<SensorMapping id="2" x="0" y="0" width="4" height="1" xBinning="1" yBinning="1"/>
<SensorMapping id="3" x="2" y="1" width="4" height="2" xBinning="2" yBinning="1"/>
</Calibrations></SpeFormat>"""


def spe3(footer=FOOTER, offset=None):
    head = bytearray(4100)
    frames = b"".join(np.arange(8 * i, 8 * i + 8, dtype="<u2").tobytes() + b"\0" * 8
                      for i in range(2))
    struct.pack_into("<Q", head, 678, offset or 4100 + len(frames))
    struct.pack_into("<f", head, 1992, 3.0)
    struct.pack_into("<i", head, 2996, 0x01234567)
    return bytes(head) + frames + footer.encode()


def test_spe3_regions_frames_and_binning(tmp_path):
    tables = read_all(save(tmp_path, "a.spe", spe3()))
    assert [t.label for t in tables] == ["frame 0 region 0", "frame 0 region 1",
                                         "frame 1 region 0", "frame 1 region 1"]
    assert tables[0]["wavelength"].tolist() == [500, 501, 502, 503]
    assert tables[1]["wavelength"].tolist() == [502.5, 504.5] * 2       # binned by 2 from x = 2
    assert tables[1]["row"].tolist() == [0, 0, 1, 1]
    assert tables[3]["intensity"].tolist() == [12, 13, 14, 15]


@pytest.mark.parametrize("content, message", [
    (spe3()[:4120], "truncated"),
    (spe3(offset=10**15), "truncated"),
    (spe3('<!DOCTYPE a [<!ENTITY b SYSTEM "file:///x">]><a>&b;</a>'), "document type"),
    (spe3("<SpeFormat>"), "broken XML"),
    (spe3(FOOTER.replace('count="2"', 'count="999999999"')), "points declared"),
    (spe3(FOOTER.replace('stride="24"', 'stride="4000"')), "do not fit"),
    (spe3()[:100], "shorter"),
])
def test_spe_bad_files(tmp_path, content, message):
    with pytest.raises(ValueError, match=message):
        read_all(save(tmp_path, "bad.spe", content), format="princeton-spe")


def test_spe2_huge_header(tmp_path):
    head = bytearray((DATA / "andor_step_and_glue.spe").read_bytes())
    struct.pack_into("<i", head, 1446, 2**30)
    with pytest.raises(ValueError, match="points declared"):
        read(save(tmp_path, "huge.spe", bytes(head)))


# ----------------------------------------------------------------------------- OPUS

def test_opus_real_file():
    """Each block of OPUS states the least and largest value of its spectrum (MNY, MXY)."""
    tables = read_all(DATA / "opus_two_spectra.0")
    assert [t.label for t in tables] == ["sample spectrum", "absorbance"]
    for table in tables:
        assert len(table) == table.meta["NPT"] == 4927
        assert table["intensity"].min() == pytest.approx(table.meta["MNY"])
        assert table["intensity"].max() == pytest.approx(table.meta["MXY"])
        assert table["wavenumber"][[0, -1]] == pytest.approx([table.meta["FXV"],
                                                              table.meta["LXV"]])
        assert table.units["wavenumber"] == "cm^-1"
    assert detect(DATA / "opus_two_spectra.0") == ["opus"]


def test_opus_bad_files(tmp_path):
    good = (DATA / "opus_two_spectra.0").read_bytes()
    with pytest.raises(ValueError, match="truncated|implausible"):
        read_all(save(tmp_path, "a.0", good[:5000]))
    with pytest.raises(ValueError, match="implausible"):
        read_all(save(tmp_path, "b.0", good[:16] + struct.pack("<i", 2**30) + good[20:]))
    with pytest.raises(ValueError, match="not an OPUS"):
        read_all(save(tmp_path, "c.0", b"text"), format="opus")


# ----------------------------------------------------------------------------- text exports

def test_andor_real_file():
    table = read(DATA / "andor_raman1.asc")
    assert (table.format, len(table), list(table.columns)) == ("andor", 1024, ["x", "intensity"])
    assert table["x"][:2].tolist() == [405.23318, 405.28183]
    assert table["intensity"][:2].tolist() == [280099, 282936]
    assert table.units == {"x": "", "intensity": "counts"}
    assert table.meta["Wavelength (nm)"] == "430"


def test_andor_image_and_decimal_comma(tmp_path):
    text = "1\t10,5\t20\n2\t11\t21\n\nData Type:\tCounts\n"
    table = read(save(tmp_path, "i.asc", text))
    assert table["column"].tolist() == [0, 0, 1, 1] and table["pixel"].tolist() == [1, 2, 1, 2]
    assert table["intensity"].tolist() == [10.5, 11, 20, 21]


def test_ocean_real_file():
    table = read(DATA / "ocean_spectrasuite.txt")
    assert (table.format, len(table)) == ("ocean", int(table.meta["Number of Pixels in Processed Spectrum"]))
    assert table["wavelength"][:2].tolist() == [291.48, 291.93]
    assert table["intensity"][0] == 10.44 and table.units["wavelength"] == "nm"


def test_labspec(tmp_path):
    """The layout of a LabSpec 6 export."""
    text = "#Acq. time (s)=\t30\n#Laser (nm)=\t532 \n#Title=\ta\n300.697\t1357\n302.483\t1339\n"
    table = read(save(tmp_path, "l.txt", text))
    assert (table.format, table.meta["Laser (nm)"]) == ("labspec", "532")
    assert table["x"].tolist() == [300.697, 302.483] and table.units["x"] == ""
    with pytest.raises(ValueError, match="maps"):
        read(save(tmp_path, "m.txt", text.replace("300.697\t1357", "\t300\t301")))


@pytest.mark.parametrize("name, text, message", [
    ("a.asc", "1 2\n3 4 5\n", "unequal"),
    ("b.asc", "nothing here\n", "unreadable"),
    ("c.asc", "Date and Time: now\n", "no data"),
    ("d.txt", "SpectraSuite Data File\nNumber of Pixels in Processed Spectrum: 9\n"
              ">>>>>Begin Processed Spectral Data<<<<<\n1\t2\n", "truncated"),
])
def test_text_bad_files(tmp_path, name, text, message):
    with pytest.raises(ValueError, match=message):
        read(save(tmp_path, name, text))


def test_file_size_limit(tmp_path, monkeypatch):
    from starkfield.readers import _util

    monkeypatch.setattr(_util, "MAX_TEXT", 100)
    with pytest.raises(ValueError, match="larger than"):
        read(save(tmp_path, "big.jdx", "##JCAMP-DX=4.24\n" + "x" * 200), format="jcamp")


def test_limits_are_per_file(tmp_path, monkeypatch):
    from starkfield.readers import _util

    monkeypatch.setattr(_util, "MAX_POINTS", 100)          # each block alone has 53 points
    block = jcamp(FIXED)
    assert len(read(save(tmp_path, "one.jdx", block))) == 53
    with pytest.raises(ValueError, match="106 points"):
        read_all(save(tmp_path, "two.jdx", "##TITLE= two\n" + block + block + "##END=\n"))


@pytest.mark.parametrize("text", [
    jcamp(FIXED).replace("##NPOINTS= 53", "##NPOINTS="),
    jcamp(FIXED).replace("##NPOINTS= 53", "##NPOINTS= inf"),
    jcamp("599.860 1S" + "9" * 5000),
    jcamp("599.860 A" + "9" * 400, npoints=1),
])
def test_jcamp_damage_is_a_value_error(tmp_path, text):
    with pytest.raises(ValueError):
        read(save(tmp_path, "bad.jdx", text))


def test_what_is_not_data_is_kept(tmp_path):
    text = "junk\n##TITLE= both\n##OWNER= lab\n" + jcamp(FIXED) + "##END=\n"
    table = read(save(tmp_path, "k.jdx", text))
    assert table.meta["lines outside blocks"] == ["junk"]
    assert "OWNER=lab" in table.meta["blocks without a table"][0]


def test_wavelengths_say_nothing_of_air(tmp_path):
    table = read(DATA / "andor_step_and_glue.spe")
    assert "the file does not say whether wavelengths are in air or vacuum" in table.notes
    wavenumbers = spc_bytes(xtype=1, body=subfile([1.0, 2.0, 3.0]))
    assert "the file does not say" not in " ".join(read(save(tmp_path, "w.spc", wavenumbers)).notes)


def test_spc_directory_and_exponents(tmp_path):
    """Own abscissae: the directory, not the order in the file, gives the subfiles; a multifile
    of integers has one exponent per subfile; without zinc, z steps by the first z increment."""
    def sub(x, y, z, exponent):
        return (struct.pack("<BbHfffIIf4x", 0, exponent, 0, z, z + 2, 0, len(x), 0, 0)
                + np.array(x, "<f4").tobytes() + np.array(y, "<i4").tobytes())

    first, second = sub([1, 2], [2**30] * 2, 10, 2), sub([3, 4], [2**30] * 2, 12, 3)
    body = second + first
    directory = 512 + len(body)
    entries = struct.pack("<IIf", 512 + len(second), 0, 10) + struct.pack("<IIf", 512, 0, 12)
    content = spc_bytes(flags=0xC4, fexp=1, npoints=directory, nsub=2, body=body + entries)
    a, b = read_all(save(tmp_path, "d.spc", content))
    assert a["x" if "x" in a.columns else "wavelength"].tolist() == [1, 2]
    assert a["intensity"].tolist() == [1, 1] and b["intensity"].tolist() == [2, 2]
    assert [a.meta["z"], b.meta["z"]] == [10, 12]


def test_xypoints_xfactor(tmp_path):
    text = "##TITLE= p\n##XFACTOR= 10\n##XYPOINTS= (XY..XY)\n1, 5; 2, 6\n##END=\n"
    assert read(save(tmp_path, "p.jdx", text))["x"].tolist() == [10, 20]


def spe2(kind, values, valid=1):
    head = bytearray(4100)
    struct.pack_into("<H", head, 42, len(values))
    struct.pack_into("<h", head, 108, {"<i2": 2, "<u2": 3}[kind])
    struct.pack_into("<H", head, 656, 1)
    struct.pack_into("<i", head, 1446, 1)
    struct.pack_into("<f", head, 1992, 2.5)
    head[3098], head[3101] = valid, 1
    struct.pack_into("<2d", head, 3263, 100.0, 10.0)
    head[200:205] = b"hello"
    return bytes(head) + np.array(values, kind).tobytes()


def test_spe2_data_type_calibration_flag_and_pixels_from_one(tmp_path):
    table = read(save(tmp_path, "a.spe", spe2("<i2", [-1, 2, 3])), format="princeton-spe")
    assert table["intensity"].tolist() == [-1, 2, 3]
    assert table["wavelength"].tolist() == [110, 120, 130] and table.meta["comments"][0] == "hello"
    table = read(save(tmp_path, "b.spe", spe2("<u2", [1, 2], valid=0)), format="princeton-spe")
    assert list(table.columns) == ["pixel", "intensity"]
    assert any("calibration" in note for note in table.notes)


def test_spe3_wavelength_errors_and_reasons(tmp_path):
    pairs = " ".join(f"{500 + i},{0.1 * i:.1f}" for i in range(8))
    footer = FOOTER.replace("<Wavelength>500,501,502,503,504,505,506,507\n</Wavelength>",
                            f"<WavelengthError>{pairs}</WavelengthError>")
    tables = read_all(save(tmp_path, "a.spe", spe3(footer)))
    assert tables[0]["wavelength"].tolist() == [500, 501, 502, 503]
    assert tables[0]["wavelength_error"] == pytest.approx([0, 0.1, 0.2, 0.3])
    assert tables[1]["wavelength_error"] == pytest.approx([0.25, 0.45] * 2)
    none = read_all(save(tmp_path, "b.spe", spe3(FOOTER.replace("WavelengthMapping", "Other"))))
    assert "pixel" in none[0].columns
    assert any("no wavelength calibration" in note for note in none[0].notes)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16", "utf-16-be", "utf-16-le"])
def test_xml_with_a_document_type_is_refused(tmp_path, encoding):
    text = '<!DOCTYPE a [<!ENTITY b "bbbb">]><a>&b;</a>'
    if encoding != "utf-8":
        text = f'<?xml version="1.0" encoding="{encoding.upper()}"?>' + text
    content = spe3("")[:4100 + 48] + text.encode(encoding)
    with pytest.raises(ValueError, match="document type|broken XML|multi-byte"):
        read_all(save(tmp_path, "x.spe", content), format="princeton-spe")


def opus(dxu, fxv, lxv, values, compact=False, factor=1.0):
    """A file with one absorbance block and its status block, as brukeropus lays them out."""
    def record(name, kind, value):
        payload = {0: struct.pack("<i", value) if kind == 0 else b"", 1: b"", 3: b""}[kind]
        if kind == 1:
            payload = struct.pack("<d", value)
        if kind == 3:
            payload = value.encode().ljust(4, b"\0")
        return name.encode() + b"\0" + struct.pack("<2h", kind, len(payload) // 2) + payload

    y = np.array(values, "<f4")
    status = (record("NPT", 0, len(y)) + record("FXV", 1, fxv) + record("LXV", 1, lxv)
              + record("CSF", 1, factor) + record("DXU", 3, dxu)
              + record("MNY", 1, float(y.min() * factor))
              + record("MXY", 1, float(y.max() * factor)) + b"END\0" + b"\0" * 4)
    data = (b"\0" * 8 if compact else b"") + y.tobytes()
    code = 4 << 10 | (4 << 19 if compact else 0)          # kind 4, form 4 = compact
    start = 24 + 2 * 12
    directory = struct.pack("<3i", code | 1 << 4, len(status) // 4, start) + struct.pack(
        "<3i", code, len(data) // 4, start + len(status))
    head = b"\n\n\xfe\xfe" + b"\0" * 8 + struct.pack("<3i", 24, 2, 2)
    return head + directory + status + data


def test_opus_log_axis_compact_block_and_scale_factor(tmp_path):
    content = opus("LGW", np.log(400.0), np.log(1600.0), [1, 2, 3], compact=True, factor=2.0)
    table = read(save(tmp_path, "a.0", content))
    assert table["wavenumber"] == pytest.approx([400, 800, 1600])
    assert table["intensity"].tolist() == [2, 4, 6]


GRID = "ncols 3\nnrows 2\nxllcorner 0\nyllcorner 0\ncellsize 1\n1 2 3\n4 5 6\n"


def test_asc_that_is_not_an_andor_export(tmp_path):
    """An ESRI ASCII grid and a table with a title line: the error names format="text"."""
    for name, text in (("grid.asc", GRID), ("table.asc", "B (T), M (emu)\n1, 2\n3, 4\n")):
        path = save(tmp_path, name, text)
        with pytest.raises(ValueError, match='format="text"'):
            read(path)
        assert read_all(path, format="text")
    table = read(save(tmp_path, "bare.asc", "1,5\n2,6\n"))
    assert table.format == "andor" and any('format="text"' in note for note in table.notes)


@pytest.mark.parametrize("text", ["405,2,100\n405,7,101\n406,2,99\n406,7,98\n",
                                  "405,2,100\n405,7,101\n", "1 5\n3 6\n2 7\n"])
def test_andor_abscissa_must_be_monotonic(tmp_path, text):
    """A comma as separator and as decimal mark repeats x: refused."""
    with pytest.raises(ValueError, match="monotonic|repeats"):
        read(save(tmp_path, "c.asc", text))
