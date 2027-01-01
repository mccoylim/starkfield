"""Quantum Design and Bruker readers: public files (see tests/data/magnetic/README.md), checked
against physics and the authors' own exports, and files written here by the formats' rules."""
from pathlib import Path

import numpy as np
import pytest

from starkfield.readers import detect, read, read_all
from starkfield.recipe import Recipe

DATA = Path(__file__).parent / "data" / "magnetic"


def test_heat_capacity_file():
    """The molar heat capacity follows from the other columns and from mass and molar mass in the
    header; C/T and T^2 as the program wrote them."""
    table = read(DATA / "heat_capacity.dat")
    assert table.format == "quantum-design" and table.units["Samp HC"] == "J/mole-K"
    assert table.units["Total HC"] == "µJ/K" and table.units["Field"] == "Oersted"
    assert table.meta["MASS"] == 15.8 and table.meta["MOLWGHT"] == 625.559
    moles = table.meta["MASS"] * 1e-3 / table.meta["MOLWGHT"]
    sample = (table["Total HC"] - table["Addenda HC"]) * 1e-6 / moles
    assert table["Samp HC"] == pytest.approx(sample, rel=1e-5)
    assert table["Samp HC/Temp"] == pytest.approx(table["Samp HC"] / table["Sample Temp"], rel=1e-4)
    assert table["Temp Squared"] == pytest.approx(table["Sample Temp"] ** 2, rel=1e-5)
    assert "addenda was obtained" in " ".join(table.meta["comments"])
    assert np.isnan(table["Puck Temp"]).all()                                      # blank cells


@pytest.mark.parametrize("name, columns, first", [
    ("mpms_rso", ("Field", "Temperature", "Long Moment"), (999.9999, 2.003893, 0.1224032)),
    ("mpms3", ("Magnetic Field", "Temperature", "Moment"), None),
    ("acms", ("Magnetic Field", "Temperature", "Signal"), (49.92, 2.0001538, -2.10131047566732)),
])
def test_magnetometer_files(name, columns, first):
    path = DATA / f"{name}.dat"
    assert detect(path) == ["quantum-design"]
    table = read(path)
    assert [table.units[c] for c in columns][:2] == ["Oe", "K"]
    assert len(table) >= 6 and "BYAPP" in table.meta
    if first:
        assert [table[c][0] for c in columns] == pytest.approx(first, rel=1e-6)
    else:                                                  # 100 Oe, field cooled, read on warming
        assert table["Magnetic Field"] == pytest.approx(100, abs=1)
        assert table.units["Moment"] == "emu" and table.meta["SAMPLE_MASS"] == 12.9
        assert np.all(np.diff(table["Temperature"]) > 0)


def test_info_lines():
    meta = read(DATA / "mpms_rso.dat").meta
    assert meta["NAME"] == "RXn66" and meta["WEIGHT"] == 13.31
    assert any(line.strip().startswith("WEIGHT") for line in meta["INFO"])


DAT = """[Header]
BYAPP,VSM
INFO,QD100,SAMPLE_MATERIAL
INFO,2.5,SAMPLE_MASS
[Data]
Comment,Temperature (K),Moment (emu),M. Std. Err. (emu)
,2,0.5,
"set field, then wait",,,
,3,0.4,0.01
"""


def test_sections_comments_and_blanks(tmp_path):
    path = tmp_path / "vsm.dat"
    path.write_text(DAT + DAT.replace("0.4", "0.3"))
    first, second = read_all(path)
    assert (first.label, second.label) == ("data 1", "data 2") and second["Moment"][1] == 0.3
    assert list(first.columns) == ["Temperature", "Moment", "M. Std. Err."]
    np.testing.assert_array_equal(first["M. Std. Err."], [np.nan, 0.01])
    assert first.meta["comments"] == ["line 8: set field, then wait"]


@pytest.mark.parametrize("content, message", [
    (DAT.replace(",3,0.4,0.01", ",3,0."), "truncated"), (DAT.replace("0.4", "x"), "line 9"),
    (DAT.split("[Data]")[0], "no \\[Header\\]"), (DAT.split(",2,0.5")[0], "without data"),
    ('[Header]\nBYAPP,VSM\n[Data]\nComment,a\n,"' + "9" * 200_000 + '\n', "line 5"),
], ids=["cut", "word", "no header", "no data", "long number"])       # Windows limits names
def test_bad_dat_files(tmp_path, content, message):
    path = tmp_path / "bad.dat"
    path.write_text(content)
    with pytest.raises(ValueError, match=message):
        read(path, format="quantum-design")


@pytest.mark.parametrize("name", ["bes3t_cw.DSC", "bes3t_cw.DTA", "winepr_cw.par",
                                  "winepr_cw.spc"])
def test_epr_files_against_the_authors_export(name):
    bes3t = name.startswith("bes3t")
    table = read(DATA / name)
    text = (DATA / f"{name.split('.')[0]}_export.txt").read_text().replace(",", ".")
    x, y = np.array([line.split() for line in text.splitlines()], float).T
    step = 100 if bes3t else 250                                # every such line was kept
    assert table.units["Field"] == "G"
    if bes3t:
        assert table.format == "bruker-bes3t" and len(table) == 2000
        assert table["Field"][::step] == pytest.approx(x)
        assert table["Intensity"][::step] == pytest.approx(y, abs=1e-6)
        assert table.meta["frequency_GHz"] == pytest.approx(9.443349)
    else:                              # the export is in mT and divided by one constant
        assert table.format == "bruker-esp" and len(table) == 4000
        assert table["Field"][::step] / 10 == pytest.approx(x, abs=1e-5)
        ratio = table["Intensity"][::step] / y
        assert ratio == pytest.approx(np.full(len(y), ratio[0]), rel=1e-6)
        assert table.meta["frequency_GHz"] == pytest.approx(9.421391)


def bes3t(folder, data, dtype, extra="", nx=3, ny=2, order="LIT"):
    (folder / "a.DSC").write_text(
        f"#DESC\t1.2 * x\nBSEQ\t{order}\nIKKF\tCPLX\nIRFMT\t{dtype}\nXTYP\tIDX\nYTYP\tIDX\n"
        f"XPTS\t{nx}\nXMIN\t3000\nXWID\t20\nYPTS\t{ny}\nYMIN\t0\nYWID\t5\nXNAM\t'Field'\n"
        f"XUNI\t'G'\nYNAM\t'Time'\nYUNI\t'ns'\n{extra}#SPL\t1.2\nMWFQ\t9.5e9\nSTMP\t5.0\n"
        "#DSL\t1.0\nXPTS\t999\n")
    (folder / "a.DTA").write_bytes(data)
    return folder / "a.DSC"


def test_bes3t_complex_two_dimensions(tmp_path):
    stored = np.arange(12, dtype="<i4")                  # re, im of 3 fields at 2 times
    table = read(bes3t(tmp_path, stored.tobytes(), "I", "IRTOF\t1.0\nIRTSP\t0.5\n"))
    assert table["Field"].tolist() == [3000, 3010, 3020] * 2
    assert table["Time"].tolist() == [0, 0, 0, 5, 5, 5] and table.units["Time"] == "ns"
    assert table["Intensity real"].tolist() == (1 + 0.5 * stored[::2]).tolist()
    assert table["Intensity imag"].tolist() == stored[1::2].tolist()
    assert table.meta["temperature_K"] == 5 and table.meta["XPTS"] == "3"


def test_bes3t_nonlinear_axis(tmp_path):
    path = bes3t(tmp_path, np.zeros(12, ">f4").tobytes(), "F", order="BIG")
    path.write_text(path.read_text().replace("YTYP\tIDX", "YTYP\tIGD\nYFMT\tD"))
    with pytest.raises(ValueError, match="a.YGF"):
        read(path)
    (tmp_path / "a.YGF").write_bytes(np.array([1.0, 7.0], ">f8").tobytes())
    assert read(path)["Time"].tolist() == [1, 1, 1, 7, 7, 7]


@pytest.mark.parametrize("change, message", [
    (("XPTS\t3\n", "XPTS\t1000000000000\n"), "not a number of points"),
    (("XPTS\t3\n", "XPTS\t4\n"), "has 48 bytes"), (("XPTS\t3\n", ""), "not a number of points"),
    (("IRFMT\tI\n", ""), "IRFMT"), (("IRFMT\tI", "IRFMT\tA"), "'A'"),
    (("YTYP\tIDX", "YTYP\tNTUP"), "not supported"), (("XMIN\t3000", "XMIN\tfoo"), "XMIN"),
])
def test_bad_bes3t_files(tmp_path, change, message):
    path = bes3t(tmp_path, np.zeros(12, "<i4").tobytes(), "I")
    path.write_text(path.read_text().replace(*change))
    with pytest.raises(ValueError, match=message):
        read(path)


def test_missing_partner(tmp_path):
    (tmp_path / "a.DTA").write_bytes(bytes(8))
    with pytest.raises(ValueError, match="a.DSC"):
        read(tmp_path / "a.DTA")
    (tmp_path / "b.par").write_text("ANZ 2\n")
    with pytest.raises(ValueError, match="b.SPC"):
        read(tmp_path / "b.par")


def test_partner_in_the_case_of_the_given_file(tmp_path):
    """Where a.spc and a.SPC are two files, a.par belongs to the first."""
    (tmp_path / "a.SPC").write_bytes(b"other")
    for ending in (".par", ".spc"):
        (tmp_path / f"a{ending}").write_bytes((DATA / f"winepr_cw{ending}").read_bytes())
    for ending in (".par", ".spc"):
        np.testing.assert_array_equal(read(tmp_path / f"a{ending}")["Intensity"],
                                      read(DATA / f"winepr_cw{ending}")["Intensity"])


def test_esp_machine_integers(tmp_path):
    """No key "DOS": big-endian 4-byte integers; JSS bit 4: real and imaginary part in turn."""
    (tmp_path / "a.par").write_bytes(b"JSS 16\rANZ 6\rGST 3000\rGSI 10\rMF 9.5\rTE 4.2\r")
    (tmp_path / "a.spc").write_bytes(np.array([1, -1, 2, -2, 3, -3], ">i4").tobytes())
    table = read(tmp_path / "a.spc")
    assert table["Field"].tolist() == [3000, 3005, 3010]
    assert table["Intensity real"].tolist() == [1, 2, 3]
    assert table["Intensity imag"].tolist() == [-1, -2, -3]
    assert table.meta["temperature_K"] == 4.2 and table.meta["frequency_GHz"] == 9.5


@pytest.mark.parametrize("par, message", [
    ("DOS\nANZ 3\nGST 0\nGSI 1\n", "has 8 bytes"), ("DOS\nANZ 2\n", "range of the x axis"),
    ("DOS\nANZ 99999999999\n", "not a number of points"), ("DOS\nGST 0\n", "no number of points"),
    ("DOS\nANZ two\n", "not a number of points"),
])
def test_bad_esp_files(tmp_path, par, message):
    (tmp_path / "a.par").write_text(par)
    (tmp_path / "a.spc").write_bytes(bytes(8))
    with pytest.raises(ValueError, match=message):
        read(tmp_path / "a.par")


@pytest.mark.parametrize("par, columns", [
    ("DOS\nANZ 3\nHCF 3000\nHSW 10\n", {"Field": [2995, 3000, 3005]}),
    ("DOS\nANZ 3\nJEX Time-Sweep\nRCT 20\n", {"Time": [0, 0.02, 0.04]}),
    ("DOS\nJSS 4096\nSSX 3\nREY 2\nXXLB 10\nXXWI 4\nXYLB 1\nXYWI 6\n",
     {"Field": [10, 12, 14, 10, 12, 14], "Y": [1, 1, 1, 7, 7, 7]}),
])
def test_esp_axes(tmp_path, par, columns):
    (tmp_path / "a.par").write_text(par)
    n = len(next(iter(columns.values())))
    (tmp_path / "a.spc").write_bytes(np.arange(n, dtype="<f4").tobytes())
    table = read(tmp_path / "a.par")
    for name, values in columns.items():
        assert table[name] == pytest.approx(values)
    assert table["Intensity"].tolist() == list(range(n))


def test_comments_on_data_rows_and_extra_entries(tmp_path):
    path = tmp_path / "a.dat"
    path.write_text(DAT.replace(",3,0.4", "touchdown = 1 mm,3,0.4"))
    table = read(path)
    assert table.text == {"Comment": ["", "touchdown = 1 mm"]} and len(table.notes) == 2
    path.write_text(DAT.replace(",3,0.4,0.01", ",3,0.4,0.01,7"))
    with pytest.raises(ValueError, match="5 entries for 4 columns"):
        read(path)


_INFO = "INFO,30.2,SAMPLE_MASS\nINFO,672.031,SAMPLE_MOLECULAR_WEIGHT"


def _multivu(path, moment="", ac="", info=_INFO):
    """A small MPMS3 file of three points."""
    rows = "".join(f",{t},1000,{moment},{ac}\n" for t in (2, 3, 4))
    path.write_text(f"[Header]\nBYAPP,MPMS3,1.0\n{info}\n[Data]\nComment,Temperature (K),"
                    f"Magnetic Field (Oe),Moment (emu),AC Moment (emu)\n{rows}")
    return path


def test_the_refusal_names_the_empty_column(tmp_path):
    recipe = Recipe.load("qd_mt").filled(mass=1.0, molar_mass=600.0, ions=1)
    with pytest.raises(ValueError, match="column 'Moment' is empty in every row; .*AC suscept"):
        recipe.apply(_multivu(tmp_path / "ac.dat", ac="1e-5"))
    with pytest.raises(ValueError, match="column 'Moment' is empty in every row$"):
        recipe.apply(_multivu(tmp_path / "none.dat"))


def test_a_recipe_names_what_the_header_states(tmp_path):
    recipe = Recipe.load("qd_mt").filled(ions=1)
    path = _multivu(tmp_path / "a.dat", moment="1e-4")
    with pytest.raises(ValueError, match="SAMPLE_MASS = 30.2 .no unit stated. and "
                                         "SAMPLE_MOLECULAR_WEIGHT = "
                                         "672.031 .no unit stated.* mass in mg and molar_mass"):
        recipe.apply(path)                              # named, never used by itself
    # 0 or nothing in the header: nothing is said
    with pytest.raises(ValueError) as error:
        recipe.apply(_multivu(tmp_path / "b.dat", moment="1e-4",
                              info="INFO,0,SAMPLE_MASS\nINFO,,SAMPLE_MOLECULAR_WEIGHT"))
    assert "header" not in str(error.value)
    # only what is still asked
    said = recipe.filled(mass=30.0).header_says(path)
    assert "SAMPLE_MOLECULAR_WEIGHT" in said and "SAMPLE_MASS" not in said


def test_the_heat_capacity_recipe_names_what_the_header_states(tmp_path):
    def ppms(mass, molar):
        path = tmp_path / "hc.dat"
        path.write_text(f"[Header]\nBYAPP,HeatCapacity,3.9\nINFO,{mass},MASS:Sample Mass (mg)\n"
                        f"INFO,{molar},MOLWGHT:Formula Weight (g/mole)\n[Data]\n"
                        "Sample Temp (Kelvin),Field (Oersted),Samp HC (µJ/K),Samp HC Err (µJ/K)\n"
                        "2,0,1.5,0.01\n3,0,4,0.02\n", encoding="utf-8")
        return path

    def refused(recipe, mass=13.7, molar=747.344):
        with pytest.raises(ValueError) as error:
            recipe.apply(ppms(mass, molar))
        return str(error.value)

    recipe = Recipe.load("qd_hc")
    named = "MASS = 13.7 (mg) and MOLWGHT = 747.344 (g/mole)"
    assert named in refused(recipe)                              # with the question for the ions
    said = refused(recipe.filled(ions=3))                        # the step that needs the mass
    assert "mass" in said and named in said, said
    said = refused(recipe.filled(ions=3, mass=13.7))
    assert "MOLWGHT = 747.344" in said and "MASS = " not in said, said
    assert "header" not in refused(recipe.filled(ions=3), mass=0, molar="")
