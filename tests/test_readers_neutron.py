"""Neutron readers: real files (tests/data/neutron/SOURCES.md), files written in the published
layouts, the kinematics of the momentum transfer, and bad input."""
import sys
from pathlib import Path

import numpy as np
import pytest

from starkfield.readers import detect, read, read_all
from starkfield.readers._util import check_heaps
from starkfield.readers.neutron import HBAR2_2M, momentum_transfer

DATA = Path(__file__).parent / "data" / "neutron"


def save(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="latin-1")
    return path


def test_momentum_transfer_closed_forms():
    """E = 2.0721 meV A^2 k^2 (the usual constant); elastic Q = 2 k sin(theta); forward and back
    scattering give the difference and the sum of the wave numbers."""
    assert HBAR2_2M == pytest.approx(2.0721, abs=2e-4)
    ki, kf = np.sqrt(25 / HBAR2_2M), np.sqrt(16 / HBAR2_2M)
    angle = np.array([10.0, 90.0, 150.0])
    assert momentum_transfer(angle, 0, 25) == pytest.approx(2 * ki * np.sin(np.radians(angle) / 2))
    assert momentum_transfer([0, 180], 9, 25) == pytest.approx([ki - kf, ki + kf])
    assert np.isnan(momentum_transfer(90, 26, 25))


# ----------------------------------------------------------------------------- SPE ASCII

def numbers(values):
    return "".join(f"{v:<10.4G}" + ("\n" if i % 8 == 7 else "") for i, v in enumerate(values)) + (
        "\n" if len(values) % 8 else "")


def spe_text(signal, error, energy, grid, name="Phi"):
    """As Mantid's SaveSPE writes it."""
    text = f"{len(signal):8d}{len(energy) - 1:8d}\n### {name} Grid\n{numbers(grid)}"
    text += f"### Energy Grid\n{numbers(energy)}"
    for y, e in zip(signal, error):
        text += f"### S(Phi,w)\n{numbers(y)}### Errors\n{numbers(e)}"
    return text


SIGNAL = [[1, 2, 3, 4, 5, 6, 7, 8, 9], [-1e30] * 9]
ENERGY = list(range(-4, 6))


def test_isis_spe_with_detector_files(tmp_path):
    path = save(tmp_path, "a.spe", spe_text(SIGNAL, SIGNAL, ENERGY, [0.5, 1.5, 2.5]))
    bare = read(path)
    assert (bare.format, list(bare.columns)) == ("isis-spe", ["detector", "E", "I", "dI"])
    assert bare["detector"][[0, -1]].tolist() == [1, 2]                  # only a count
    assert bare["E"][:9].tolist() == [e + 0.5 for e in ENERGY[:-1]]
    assert bare["I"][:9].tolist() == SIGNAL[0]
    assert np.isnan(bare["I"][9:]).all() and np.isnan(bare["dI"][9:]).all()
    phx = save(tmp_path, "d.phx", " 2\n 4.0 0 30.0 0.0 1 1 1\n 4.0 0 90.0 0.0 1 1 2\n")
    par = save(tmp_path, "d.par", " 2\n" + "".join(
        f"{4.0:10.3f}{a:10.3f}{0.0:10.3f}{0.02:10.3f}{0.3:10.3f}{i:10d}\n"
        for i, a in ((1, 30), (2, 90))))
    for detectors in (phx, par):
        table = read(path, detectors=detectors, ei=20)
        assert table["angle"][[0, -1]].tolist() == [30, 90]
        assert table["Q"] == pytest.approx(momentum_transfer(table["angle"], table["E"], 20))
        assert table.units["Q"] == "1/angstrom" and table.meta["Ei"] == 20


def test_isis_spe_q_grid_and_real_format():
    """neutronpy's file in the DCS-MSlice layout: 35 rows along [H,H,0], 66 energies; -1e20 masks."""
    table = read(DATA / "mslice.spe")
    assert (len(table), list(table.columns)) == (35 * 66, ["x", "E", "I", "dI"])
    assert table.meta["grid"] == "[H,H,0]"
    assert table["I"][:5] == pytest.approx([-0.0217, -0.0145, 0.0187, 0.0230, 0.0241])
    assert np.isnan(table["I"][5:20]).all()
    assert table["E"][0] == pytest.approx((0.0082875 + 0.033181) / 2)


@pytest.mark.parametrize("change, message", [
    (lambda s: s[:-60], "wrong number|truncated"),
    (lambda s: s.replace("       2       9", "99999999999999 9"), "points declared|first line"),
    (lambda s: s.replace("       2       9", "       3       9"), "truncated"),
    (lambda s: s.replace("-4 ", "xx "), "not a number"),
])
def test_isis_spe_bad_files(tmp_path, change, message):
    text = change(spe_text(SIGNAL, SIGNAL, ENERGY, [0.5, 1.5, 2.5]))
    with pytest.raises(ValueError, match=message):
        read(save(tmp_path, "bad.spe", text), format="isis-spe")


def test_detector_file_must_match(tmp_path):
    path = save(tmp_path, "a.spe", spe_text(SIGNAL, SIGNAL, ENERGY, [0.5, 1.5, 2.5]))
    with pytest.raises(ValueError, match="detectors"):
        read(path, detectors=save(tmp_path, "d.phx", " 1\n 4 0 30 0 1 1 1\n"))


# ----------------------------------------------------------------------------- HDF5

def write_nxspe(path, ei=25.0, chopper=True):
    h5py = pytest.importorskip("h5py")
    with h5py.File(path, "w") as file:
        entry = file.create_group("ws")
        entry["definition"] = [b"NXSPE"]
        entry["NXSPE_info/fixed_energy"] = np.atleast_1d(ei)
        if chopper:
            entry["instrument/fermi/energy"] = np.atleast_1d(ei)
        entry["data/polar"] = [30.0, 90.0]
        entry["data/energy"] = [-1.0, 1.0, 3.0, 5.0]
        entry["data/data"] = [[1.0, 2.0, 3.0], [-1e30, np.nan, -1e10]]
        entry["data/error"] = [[0.1, 0.2, 0.3], [0.0] * 3]
    return path


def test_nxspe(tmp_path):
    table = read(write_nxspe(tmp_path / "a.nxspe"))
    assert (table.format, list(table.columns)) == ("nxspe", ["angle", "E", "Q", "I", "dI"])
    assert table["E"].tolist() == [0, 2, 4] * 2 and table["I"][:3].tolist() == [1, 2, 3]
    assert np.isnan(table["I"][3:]).all() and np.isnan(table["dI"][3:]).all()
    assert table["Q"] == pytest.approx(momentum_transfer(table["angle"], table["E"], 25))
    assert table.meta["Ei"] == 25 and any("Fermi" in note for note in table.notes)
    assert detect(tmp_path / "a.nxspe") == ["nxspe"]


def test_mantid_processed(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "w.nxs"
    with h5py.File(path, "w") as file:
        entry = file.create_group("mantid_workspace_1")
        group = entry.create_group("workspace")
        group["values"] = [[1.0, 2.0], [3.0, 4.0]]
        group["errors"] = [[0.1, 0.2], [0.3, 0.4]]
        group["axis1"] = [0.0, 2.0, 4.0]
        group["axis2"] = [1.0, 2.0, 3.0]
        group["axis1"].attrs["units"] = np.bytes_("DeltaE")
        group["axis2"].attrs["units"] = np.bytes_("MomentumTransfer")
    table = read(path)
    assert (table.format, list(table.columns)) == ("mantid-nxs", ["Q", "E", "I", "dI"])
    assert table["Q"].tolist() == [1.5, 1.5, 2.5, 2.5] and table["E"].tolist() == [1, 3, 1, 3]
    assert table["dI"].tolist() == [0.1, 0.2, 0.3, 0.4]
    assert table.units == {"Q": "1/angstrom", "E": "meV", "I": "", "dI": ""}


def test_hdf5_bad_files(tmp_path):
    h5py = pytest.importorskip("h5py")
    with h5py.File(tmp_path / "huge.nxspe", "w") as file:
        entry = file.create_group("ws")
        entry["definition"] = [b"NXSPE"]
        entry.create_group("NXSPE_info")
        entry.create_dataset("data/data", shape=(10**6, 10**6), dtype="f8", chunks=(10, 10))
    with pytest.raises(ValueError, match="points declared"):
        read(tmp_path / "huge.nxspe")
    good = write_nxspe(tmp_path / "a.nxspe").read_bytes()
    (tmp_path / "cut.nxspe").write_bytes(good[:600])
    with pytest.raises(ValueError, match="HDF5"):
        read(tmp_path / "cut.nxspe")
    with h5py.File(tmp_path / "empty.nxs", "w"):
        pass
    with pytest.raises(ValueError, match="no processed"):
        read(tmp_path / "empty.nxs", format="mantid-nxs")


# ----------------------------------------------------------------------------- DAVE

DAVE = """# Number of energy transfer values
3
# Number of Q transfer values
2
# energy transfer (ueV) values
-1
0
1
# Q transfer (1/Angstroms) values
0.5
0.7
# Group 0
1 0.1
2 0.2
3 0.3
# Group 1
4 0.4
5 0.5
nan 0
#F notes after the data
"""


def test_dave(tmp_path):
    table = read(save(tmp_path, "a.grp", DAVE))
    assert table.units == {"Q": "1/angstrom", "E": "ueV", "I": "", "dI": ""}
    assert table["Q"].tolist() == [0.5] * 3 + [0.7] * 3
    assert table["I"][:5].tolist() == [1, 2, 3, 4, 5] and np.isnan(table["I"][5])
    zero = read(save(tmp_path, "z.grp", DAVE.replace("5 0.5", "0 0")))
    assert zero["I"][4] == zero["dI"][4] == 0             # kept: a recipe that averages asks
    for bad, message in ((DAVE.replace("\n2\n", "\n3\n", 1), "declared"),
                         (DAVE.replace("5 0.5\n", ""), "truncated"),
                         (DAVE.replace("\n3\n", "\n300000000\n", 1), "points declared")):
        with pytest.raises(ValueError, match=message):
            read(save(tmp_path, "b.grp", bad))


# ----------------------------------------------------------------------------- triple axis

def test_triple_axis_real_files():
    ill = read(DATA / "ill_tas_scan.dat")
    assert (ill.format, len(ill), ill.meta["INSTR"]) == ("ill-tas", 9, "FLEX")
    assert ill["EN"][0] == 1.801 and ill["CNTS"][:3].tolist() == [238, 341, 276]
    assert ill.units["EN"] == "meV" and ill.units["CNTS"] == ""       # "UN=meV" in the header
    assert "POSQE" in ill.meta["header"]
    spice = read(DATA / "spice_scan.dat")
    assert (spice.format, len(spice)) == ("spice", 41)
    assert spice["h"][0] == 0.5998 and spice["detector"][0] == 93
    # the file sums its own counts in a footer: 4064 for one scan of this pair
    assert spice["detector"].sum() == 4064
    ice = read(DATA / "nist_ice_scan.bt7")
    assert (ice.format, len(ice), ice.meta["InstrName"]) == ("nist-ice", 25, "BT7")
    assert ice["QX"][-1] == 2.3 and ice["Detector"][-1] == 12 and len(ice.text["FLIP"]) == 25


@pytest.mark.parametrize("name, message", [
    ("ill_tas_scan.dat", "values for"), ("spice_scan.dat", "values for"),
    ("nist_ice_scan.bt7", "values for"),
])
def test_triple_axis_truncated(tmp_path, name, message):
    lines = (DATA / name).read_text(encoding="latin-1").rstrip().split("\n")
    while lines[-1].startswith(("#", "Finished")):
        lines.pop()
    lines[-1] = lines[-1][:len(lines[-1]) // 2]
    with pytest.raises(ValueError, match=message):
        read_all(save(tmp_path, name, "\n".join(lines)))


def test_nxspe_geometry(tmp_path):
    """Q only if the fixed energy is known to be Ei (Fermi chopper energy or the user) or Ef (the
    user). Indirect, by hand: Ef = 1.84 meV, 2 theta = 90 deg, so Q**2 = (Ei + Ef) / 2.0721 with
    Ei = 1.34 (E = -0.5) or 2.34 (E = +0.5): Q = 1.2388 and 1.4203 1/angstrom."""
    plain = write_nxspe(tmp_path / "a.nxspe", chopper=False)
    table = read(plain)
    assert "Q" not in table.columns and "Ei" not in table.meta
    assert any("does not say" in note for note in table.notes)
    assert "Q" in read(plain, geometry="direct").columns
    h5py = pytest.importorskip("h5py")
    for name, fixed in (("one", [1.84]), ("each", [1.84, 1.84])):
        path = write_nxspe(tmp_path / f"{name}.nxspe", ei=fixed, chopper=False)
        with h5py.File(path, "r+") as file:
            del file["ws/data/energy"], file["ws/data/polar"]
            file["ws/data/energy"] = [-0.5, 0.5]
            file["ws/data/polar"] = [90.0, 90.0]
            del file["ws/data/data"], file["ws/data/error"]
            file["ws/data/data"] = np.ones((2, 1))
            file["ws/data/error"] = np.ones((2, 1))
            del file["ws/data/energy"]
            file["ws/data/energy"] = [-0.5]
        table = read(path, geometry="indirect")
        assert table["Q"] == pytest.approx([1.2388] * 2, abs=1e-4)
        with h5py.File(path, "r+") as file:
            file["ws/data/energy"][0] = 0.5
        assert read(path, geometry="indirect")["Q"] == pytest.approx([1.4203] * 2, abs=1e-4)
    several = read(tmp_path / "each.nxspe")
    assert "Q" not in several.columns and several.meta["fixed_energy"] == [1.84, 1.84]
    with pytest.raises(ValueError, match="geometry is"):
        read(plain, geometry="sideways")


def write_mantid(path, values, errors, **more):
    h5py = pytest.importorskip("h5py")
    values = np.asarray(values, float)
    with h5py.File(path, "w") as file:
        group = file.create_group("mantid_workspace_1/workspace")
        group["values"] = values
        group["errors"] = errors
        group["axis1"] = np.arange(values.shape[1] + 1.0)
        group["axis2"] = np.arange(1.0, len(values) + 1)
        group["values"].attrs["units"] = np.bytes_("Counts")
        group["axis1"].attrs["units"] = np.bytes_("DeltaE")
        group["axis1"].attrs["distribution"] = np.bytes_("0")
        group["axis2"].attrs["units"] = np.bytes_("spectraNumber")
        for key, value in more.items():
            group[key] = value
    return path


def test_mantid_masked_bins_and_spectra(tmp_path):
    """A masked bin is 0 +- 0 in the file. Mantid writes the order of the masked spectrum, not its
    index, in masked_spectra: here the masked bin is in the second spectrum but listed as 0."""
    path = write_mantid(tmp_path / "m.nxs", [[5, 6, 7], [5, 0, 7], [0, 0, 0]],
                        [[1, 2, 3], [1, 0, 1], [0, 0, 0]],
                        masked_spectra=np.array([[0, 0]], "i4"),
                        masked_bins=np.array([1], "u8"), mask_weights=[1.0])
    table = read(path)
    assert np.isfinite(table["I"]).all() and np.isfinite(table["dI"]).all()     # asked, not decided
    assert "lists 1 of 3 bins as masked in some spectrum, and 2 points there" in table.masks
    assert table.units["I"] == "Counts" and table.meta["distribution"] == "0"
    assert table["E"][:3].tolist() == [0.5, 1.5, 2.5]
    assert any("not divided by its width" in note for note in table.notes)


def test_mantid_other_cases(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = write_mantid(tmp_path / "f.nxs", [[1, 2]], [[1, 1]], frac_area=[[0.5, 0.5]])
    with h5py.File(path, "r+") as file:
        file["mantid_workspace_1/workspace/frac_area"].attrs["finalized"] = np.bytes_("0")
    with pytest.raises(ValueError, match="not finalized"):
        read(path)
    path = write_mantid(tmp_path / "t.nxs", [[1, 2], [3, 4]], [[1, 1], [1, 1]])
    with h5py.File(path, "r+") as file:
        group = file["mantid_workspace_1/workspace"]
        del group["axis1"], group["axis2"]
        group["axis1"] = [[0.0, 2.0, 4.0], [1.0, 3.0, 5.0]]       # each spectrum its own bins
        group["axis2"] = [b"left", b"right"]
    table = read(path)
    assert table["x"].tolist() == [1, 3, 2, 4] and table.text["axis2"] == ["left"] * 2 + ["right"] * 2


def test_hdf5_reads_only_the_file_itself(tmp_path):
    h5py = pytest.importorskip("h5py")
    with h5py.File(tmp_path / "other.h5", "w") as file:
        file["v"] = [[11.0, 22.0]]
    np.array([11.0, 22.0]).tofile(tmp_path / "raw.bin")
    for name in ("external link", "external data", "soft link"):
        path = write_mantid(tmp_path / "x.nxs", [[1, 2]], [[1, 1]])
        with h5py.File(path, "r+") as file:
            group = file["mantid_workspace_1/workspace"]
            del group["values"]
            if name == "external link":
                group["values"] = h5py.ExternalLink(str(tmp_path / "other.h5"), "/v")
            elif name == "soft link":
                group["values"] = h5py.SoftLink("/nowhere")
            else:
                group.create_dataset("values", (1, 2), "f8",
                                     external=[(str(tmp_path / "raw.bin"), 0, 16)])
        with pytest.raises(ValueError, match="a link|stored elsewhere"):
            read(path, format="mantid-nxs")


def test_limits_are_per_file(tmp_path, monkeypatch):
    from starkfield.readers import _util

    h5py = pytest.importorskip("h5py")
    path = write_mantid(tmp_path / "l.nxs", [[1, 2, 3]], [[1, 1, 1]])
    with h5py.File(path, "r+") as file:
        file["mantid_workspace_2"] = file["mantid_workspace_1"]       # hard links
    assert len(read_all(path)) == 2
    monkeypatch.setattr(_util, "MAX_POINTS", 5)
    with pytest.raises(ValueError, match="6 points"):
        read_all(path)


@pytest.mark.parametrize("damage", ["data is a dataset", "scalar polar", "scalar axis"])
def test_hdf5_damage_is_a_value_error(tmp_path, damage):
    h5py = pytest.importorskip("h5py")
    if damage == "scalar axis":
        path = write_mantid(tmp_path / "d.nxs", [[1, 2]], [[1, 1]])
        with h5py.File(path, "r+") as file:
            del file["mantid_workspace_1/workspace/axis1"]
            file["mantid_workspace_1/workspace/axis1"] = 1.0
    else:
        path = write_nxspe(tmp_path / "d.nxspe")
        with h5py.File(path, "r+") as file:
            key = "ws/data" if damage == "data is a dataset" else "ws/data/polar"
            del file[key]
            file[key] = 1.0
    with pytest.raises(ValueError):
        read(path)


def test_damaged_global_heap_does_not_hang(tmp_path):
    """A heap object of length zero (the free space, index 0) makes libhdf5 loop forever."""
    content = bytearray(write_nxspe(tmp_path / "a.nxspe").read_bytes())
    at = content.index(b"GCOL")
    content[at + 16:at + 32] = bytes(16)
    (tmp_path / "bad.nxspe").write_bytes(bytes(content))
    with pytest.raises(ValueError, match="global heap"):
        read(tmp_path / "bad.nxspe")


def test_mantid_mask_keeps_real_counts(tmp_path):
    """Bin 1 is masked in the third spectrum only, listed as spectrum 0: the 9 +- 3 counts of the
    first stay. The 0 +- 0 of the second cannot be told from a masked bin: a step that averages asks."""
    path = write_mantid(tmp_path / "m.nxs", [[5, 9, 7], [4, 0, 3], [6, 0, 2]],
                        [[1, 3, 1], [1, 0, 1], [1, 0, 1]],
                        masked_spectra=np.array([[0, 0]], "i4"),
                        masked_bins=np.array([1], "u8"), mask_weights=[1.0])
    table = read(path)
    assert table["I"][1::3].tolist()[0] == 9 and table["dI"][1] == 3
    assert np.isfinite(table["I"]).all()
    assert any("does not reliably say in which spectrum" in note for note in table.notes)


@pytest.mark.parametrize("entries", [1, 3, 6, 25])
def test_many_workspaces_are_still_mantid(tmp_path, entries):
    """With several entries the names lie far into the file: detection has to open it."""
    h5py = pytest.importorskip("h5py")
    path = write_mantid(tmp_path / "w.nxs", [[1, 2, 3]] * 2, [[1, 1, 1]] * 2)
    with h5py.File(path, "r+") as file:
        for i in range(2, entries + 1):
            file.copy("mantid_workspace_1", f"mantid_workspace_{i}")
    for name in ("w.nxs", "w.dat2"):                       # also with an unknown extension
        other = path.parent / name
        other.write_bytes(path.read_bytes())
        assert detect(other) == ["mantid-nxs"]
    tables = read_all(path)
    assert len(tables) == entries and all(len(t) == 6 and "I" in t.columns for t in tables)
    generic = read_all(path, format="hdf5")                # which says what it leaves out
    assert "values (2, 3)" in generic[0].notes[0]


def test_hdf5_kinds_are_judged_by_content(tmp_path, monkeypatch):
    h5py = pytest.importorskip("h5py")
    nxspe = write_nxspe(tmp_path / "a.nxspe")
    (tmp_path / "a.bin").write_bytes(nxspe.read_bytes())
    assert detect(tmp_path / "a.bin") == ["nxspe"]
    with h5py.File(tmp_path / "plain.nxs", "w") as file:
        file["x"] = [1.0, 2.0]
    assert detect(tmp_path / "plain.nxs") == ["hdf5"]
    monkeypatch.setitem(sys.modules, "h5py", None)          # not installed: the extension decides
    assert detect(nxspe) == ["nxspe"] and detect(tmp_path / "plain.nxs") == ["mantid-nxs"]


def test_chopper_energy_that_disagrees(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = write_nxspe(tmp_path / "a.nxspe")
    with h5py.File(path, "r+") as file:
        file["ws/instrument/fermi/energy"][0] = 40.0          # fixed_energy is 25
    table = read(path)
    assert "Q" not in table.columns and any("does not say" in note for note in table.notes)


@pytest.mark.parametrize("length", [0, 8, 10**9])
def test_heap_steps_out_of_bounds(tmp_path, length):
    """The free space of a global heap (index 0) must be at least 16 bytes and end in the heap."""
    content = bytearray(write_nxspe(tmp_path / "a.nxspe").read_bytes())
    at = content.index(b"GCOL")
    content[at + 16:at + 32] = bytes(8) + length.to_bytes(8, "little")
    (tmp_path / "bad.nxspe").write_bytes(bytes(content))
    with pytest.raises(ValueError, match="global heap"):
        check_heaps(tmp_path / "bad.nxspe")
