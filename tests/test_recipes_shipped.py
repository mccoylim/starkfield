"""The shipped recipes of 1.3, each from a file of its kind to the fit result.

The data are calculated from the planted Yb3+ field of :mod:`test_file_to_result` (energies from
the whole matrix, not from the data set classes), written in the format of the instrument, read by
the shipped recipe and fitted from 2 % away. The planted values come back within 3 errors and no
misfit is named. Each recipe is also given one wrong file or one missing entry: a sentence.
"""
import numpy as np
import pytest
from test_file_to_result import (
    EI,
    FULL,
    MASS,
    MOLAR_EMU,
    MOLAR_MASS,
    NEUTRON_E,
    SCANS,
    TRUTH,
    H,
    multivu,
    noisy,
    nxspe_file,
    neutron,
)

from starkfield import magnetism
from starkfield.cli import main
from starkfield.constants import GHZ, G_S, MU_B
from starkfield.epr import field_swept_spectrum, resonance_fields
from starkfield.field import unit_factor
from starkfield.fit.data import DataFit
from starkfield.hyperfine import SpinSystem
from starkfield.recipe import Recipe, find, library

SHIPPED = ["emission", "peak_list", "zeeman_lines", "epr_spectrum", "epr_fields",
           "triple_axis", "nxspe_cut", "qd_inverse_chi"]
ALL, BULK, DOUBLET = ["B20", "B40", "B44"], ["B20", "B40"], ["B44"]


def check(data, free):
    given = {n: v for n, v in FULL.items() if n not in free}
    start = {n: 1.02 * TRUTH[n] for n in free}
    result = DataFit(H, data, {**given, **start}, free=free).fit("lm")
    assert result.state != "failed" and not result.misfit, (result.state, result.warnings)
    for name in free:
        error = result.errors[name]
        assert 0 < error < 0.04 * abs(TRUTH[name]), (name, result.params[name], error)
        assert abs(result.params[name] - TRUTH[name]) < 3 * error, (name, result.params[name], error)


def refused(recipe, path, *words):
    with pytest.raises(ValueError) as error:
        recipe.apply(path)
    text = str(error.value)
    assert all(w in text for w in words), text


def write(folder, name, header, rows):
    path = folder / name
    path.write_text(header + "\n" + "".join(",".join(map(str, row)) + "\n" for row in rows),
                    encoding="utf-8")
    return path


def test_all_are_shipped_and_listed(capsys):
    assert set(SHIPPED) <= set(library())
    for name in SHIPPED:
        recipe = Recipe.load(name)
        assert recipe.title and len(recipe.description) > 150
    assert main(["recipe", "list"]) == 0
    out = capsys.readouterr().out
    assert all(name in out for name in SHIPPED)


# ---------------------------------------------------------------- optical

def test_emission(tmp_path):
    """2F5/2 to 2F7/2 at 100 K, counts per nm on a wavelength axis, lines of any strength."""
    E = H.solve(FULL).energies
    low, high = E[:4], E[4:]
    lines = high[:, None] - low[None, :]
    nm = np.linspace(1e7 / (lines.max() + 80), 1e7 / (lines.min() - 80), 900)
    nu = 1e7 / nm
    strength = np.random.default_rng(3).uniform(0.5, 1.5, lines.shape)
    weight = np.exp(-(high - high[0]) / (0.6950348 * 100.0))
    y = sum(weight[i] * strength[i, f] * np.exp(-4 * np.log(2) * ((nu - lines[i, f]) / 15) ** 2)
            for i in range(3) for f in range(4)) * 1e7 / nm**2
    y = noisy(y / y.max() * 1000, 3.0)
    path = write(tmp_path, "pl.csv", "Wavelength (nm),Intensity",
                 zip(nm.round(5), y.round(3)))
    recipe = Recipe.load("emission")
    refused(recipe, path, "T=...", "medium=...", "upper=...")
    check(recipe.filled(T=100.0, medium="vacuum", upper="2F5/2").apply(path), ALL)
    bare = write(tmp_path, "bare.csv", "Wavelength,Intensity", zip(nm.round(5), y.round(3)))
    refused(recipe.filled(T=100.0, medium="vacuum", upper="2F5/2"), bare, "energy_unit=")
    check(recipe.filled(T=100.0, medium="vacuum", upper="2F5/2", energy_unit="nm").apply(bare),
          ALL)


def test_peak_list(tmp_path):
    E = H.solve(FULL).energies
    hot = [E[2] - E[1], E[3] - E[1], E[3] - E[2]]                   # seen at 100 K
    values = noisy(np.r_[E[1:] - E[0], hot], 0.5)
    path = write(tmp_path, "p.csv", "energy (cm^-1),error,intensity",
                 [(round(v, 4), 0.5, 1) for v in values])
    recipe = Recipe.load("peak_list")
    refused(recipe, path, "T=...")
    data = recipe.filled(T=100.0).apply(path)
    assert data.known and len(data) == len(values)
    check(data, ALL)
    plain = write(tmp_path, "q.csv", "wavenumber (cm^-1)", [(round(v, 4),) for v in values])
    data = recipe.filled(T=100.0).apply(plain)
    assert not data.known and data.intensity is None
    check(data, ALL)
    wrong = write(tmp_path, "w.csv", "a,b", [(1, 2)])
    refused(recipe.filled(T=100.0), wrong, "no column", "energy")
    # a file with a field is not read as a zero-field list
    field = write(tmp_path, "f.csv", "energy (cm^-1),field (T)", [(round(values[0], 4), 5)])
    refused(recipe.filled(T=100.0), field, "zeeman_lines")


def zeeman_rows():
    rows = []
    for B in (2.0, 6.0):
        for direction, n in (("x", (1, 0, 0)), ("z", (0, 0, 1))):
            E = np.linalg.eigvalsh(H.matrix(FULL, B * np.array(n, float)))
            for i, f in ((0, 2), (1, 3), (0, 4), (1, 5), (0, 6), (1, 7)):
                rows.append((E[f] - E[i], B, direction))
    return rows


def test_zeeman_lines(tmp_path):
    rows = zeeman_rows()
    energy = noisy(np.array([r[0] for r in rows]), 0.3) * unit_factor("cm^-1", "GHz")
    path = write(tmp_path, "z.csv", "energy (GHz),field (mT),direction,error",
                 [(round(e, 3), 1000 * B, d, round(0.3 * unit_factor("cm^-1", "GHz"), 3))
                  for e, (_, B, d) in zip(energy, rows)])
    recipe = Recipe.load("zeeman_lines")
    refused(recipe, path, "T=...")
    check(recipe.filled(T=20.0).apply(path), ALL)
    # the direction from the command line. No fit of this half: along z alone the Zeeman
    # components lie close, and a fit from 2 % away ends in a second minimum (see the report)
    along = write(tmp_path, "one.csv", "energy (GHz),field (mT)",
                  [(round(e, 3), 1000 * B) for e, (_, B, d) in zip(energy, rows) if d == "z"])
    refused(recipe.filled(T=20.0), along, "direction")
    data = recipe.filled(T=20.0, direction="z").apply(along)
    assert data.directions.tolist() == [[0, 0, 1]] * len(data)


# ---------------------------------------------------------------- EPR

def spin_system():
    zeeman = [MU_B / GHZ * (H.ion.operator("L" + a) + G_S * H.ion.operator("S" + a)).toarray()
              for a in "xyz"]
    return SpinSystem(H.matrix(FULL) / GHZ, zeeman)


def bruker(folder, gauss, signal, frequency=True):
    """A BES3T pair as Xepr writes it: big-endian doubles and the descriptor."""
    lines = ["#DESC\t1.2 * DESCRIPTOR INFORMATION ***", "BSEQ\tBIG", "IKKF\tREAL", "XTYP\tIDX",
             "YTYP\tNODATA", "IRFMT\tD", f"XPTS\t{len(gauss)}", f"XMIN\t{gauss[0]:.6f}",
             f"XWID\t{gauss[-1] - gauss[0]:.6f}", "TITL\t'x'", "IRNAM\t'Intensity'",
             "XNAM\t'Field'", "IRUNI\t''", "XUNI\t'G'", "#SPL\t1.2 * STANDARD PARAMETER LAYER"]
    if frequency:
        lines.append("MWFQ    9.500000e+09")
    (folder / "a.DSC").write_text("\n".join(lines) + "\n", encoding="latin-1")
    np.asarray(signal, ">f8").tofile(folder / "a.DTA")
    return folder / "a.DSC"


def test_epr_spectrum(tmp_path):
    system = spin_system()
    line = max(resonance_fields(system, 9.5, (1, 0, 0), 3.0, T=10.0), key=lambda s: s.intensity)
    gauss = np.linspace(1e4 * line.B - 300, 1e4 * line.B + 300, 241)
    y = field_swept_spectrum(system, 9.5, 1e-4 * gauss, (1, 0, 0), width_mT=4.0, derivative=True,
                             T=10.0)
    y = noisy(y / np.abs(y).max(), 0.02)
    path = bruker(tmp_path, gauss, y)
    recipe = Recipe.load("epr_spectrum")
    assert "epr_spectrum" in find(path)
    refused(recipe, path, "T=...")
    data = recipe.filled(T=10.0, direction="x").apply(path)
    assert data.frequency == pytest.approx(9.5)
    check(data, DOUBLET)
    bare = bruker(tmp_path, gauss, y, frequency=False)
    refused(recipe.filled(T=10.0, direction="x"), bare, "frequency=")
    data = recipe.filled(T=10.0, direction="x", frequency=9.5).apply(bare)
    check(data, DOUBLET)


def test_epr_fields(tmp_path):
    from scipy.optimize import brentq
    angle = np.linspace(0.0, 90.0, 7)
    fields = []
    for t in np.radians(angle):
        n = np.array([np.cos(t - np.pi / 2), 0.0, np.cos(t)])          # z at 0, x at 90

        def gap(B):
            E = np.linalg.eigvalsh(H.matrix(FULL, B * n))[:2]
            return (E[1] - E[0]) / GHZ - 9.5
        fields.append(1e3 * brentq(gap, 0.01, 2.0))
    fields = noisy(np.array(fields), 0.3)
    path = write(tmp_path, "r.csv", "field (mT),angle (deg),error",
                 [(round(f, 3), a, 0.3) for f, a in zip(fields, angle)])
    recipe = Recipe.load("epr_fields")
    refused(recipe, path, "frequency=...", "T=...", "at_0=...", "at_90=...")
    filled = recipe.filled(frequency=9.5, T=10.0, at_0="z", at_90="x")
    check(filled.apply(path), DOUBLET)
    wrong = write(tmp_path, "w.csv", "field (mT)", [(100,)])
    refused(filled, wrong, "no column", "angle")


# ---------------------------------------------------------------- neutrons

@pytest.mark.parametrize("format", SCANS)
def test_triple_axis(tmp_path, format):
    path = SCANS[format](tmp_path)[0]
    recipe = Recipe.load("triple_axis")
    refused(recipe, path, "T=...", "Q=...")
    filled = recipe.filled(T=100.0, Q=1.5)
    if format != "ill-tas":                                  # SPICE and ICE state no unit
        refused(filled, path, "energy_unit=")
        filled = recipe.filled(T=100.0, Q=1.5, energy_unit="meV")
    check(filled.apply(path), ALL)


def test_triple_axis_wrong_file():
    """A public scan in Q, not in energy: a sentence."""
    recipe = Recipe.load("triple_axis").filled(T=100.0, Q=1.5, energy_unit="meV")
    refused(recipe, "tests/data/neutron/nist_ice_scan.bt7", "not a scan in energy")


def spe(folder):
    """ASCII SPE and its .phx, as Mantid writes them."""
    def block(values):
        return "".join("".join(f"{v:10.3E}" for v in values[i:i + 8]) + "\n"
                       for i in range(0, len(values), 8))
    edges = np.append(NEUTRON_E - 0.125, NEUTRON_E[-1] + 0.125)
    text = f"{3:8d}{len(NEUTRON_E):8d}\n### Phi Grid\n{block(np.arange(3) + 0.5)}"
    text += f"### Energy Grid\n{block(edges)}"
    for i in range(3):
        text += f"### S(Phi,w)\n{block(neutron(seed=10 + i))}"
        text += f"### Errors\n{block(np.full(len(NEUTRON_E), 5.0))}"
    (folder / "a.spe").write_text(text)
    (folder / "d.phx").write_text("3\n" + "".join(
        f"{i} 0 {angle} 0 1 1 {i}\n" for i, angle in enumerate([20, 30, 40], 1)))
    return folder / "a.spe"


CUT = dict(Q_min=0.3, Q_max=3.5, E_step=0.25, T=100.0)


def test_nxspe_cut(tmp_path):
    path = nxspe_file(tmp_path)[0]
    recipe = Recipe.load("nxspe_cut")
    assert find(path) == ["nxspe_cut"]
    refused(recipe, path, "Q_min=...", "E_step=...", "T=...")
    refused(recipe.filled(**CUT), path, "ki_over_kf=yes")          # this file does not say
    check(recipe.filled(**CUT, ki_over_kf="no").apply(path), ALL)


def test_spe_cut(tmp_path):
    path = spe(tmp_path)
    recipe = Recipe.load("nxspe_cut")
    refused(recipe.filled(**CUT), path, "detectors=", "Ei=")
    filled = recipe.filled(**CUT, detectors="file:d.phx", Ei=EI, ki_over_kf="no")
    assert tmp_path / "d.phx" in filled.data_files(path)
    check(filled.apply(path), ALL)


# ---------------------------------------------------------------- MultiVu

CHI0 = -2e-4                                                              # emu/mol
TEMPERATURES = np.linspace(4.0, 300.0, 40)


def magnetometer(folder, in_inverse=False):
    """M(T) at 1000 Oe of a sample with diamagnetism. Noise as the fit takes it: the same at
    every point of chi (that of the moment), or, with ``in_inverse``, of 1/chi."""
    M = np.array([magnetism.powder_magnetization(H, FULL, t, 0.1, n=16) for t in TEMPERATURES])
    chi = M * MOLAR_EMU / 1000.0                                          # emu/mol
    chi = (1 / noisy(1 / chi, 1e-3 * np.median(1 / chi)) if in_inverse
           else noisy(chi, 2e-3 * np.median(chi)))
    emu = (chi + CHI0) * 1000.0 * MASS * 1e-3 / MOLAR_MASS
    return multivu(folder, "MPMS3", ["Temperature (K)", "Magnetic Field (Oe)", "Moment (emu)",
                                     "M. Std. Err. (emu)"],
                   zip(TEMPERATURES, np.full(40, 1000.0), emu, 1e-3 * emu))


@pytest.mark.parametrize("quantity, unit", [("chi", "emu/mol"), ("inverse", "mol/emu")])
def test_qd_inverse_chi(tmp_path, quantity, unit):
    path = magnetometer(tmp_path, quantity == "inverse")
    recipe = Recipe.load("qd_inverse_chi")
    refused(recipe, path, "mass=...", "molar_mass=...", "ions=...", "chi0=...", "quantity=...")
    filled = recipe.filled(mass=MASS, molar_mass=MOLAR_MASS, ions=1, chi0=CHI0, quantity=quantity)
    data = filled.apply(path)
    assert data.quantity == quantity and data.units["y"] == unit
    check(data, BULK)
    wrong = write(tmp_path, "w.csv", "T,chi", [(1, 2)])
    refused(filled, wrong, "w.csv")


def test_qd_errors_follow_into_inverse(tmp_path):
    """A column of errors added to the recipe: the same data and errors as chi either way."""
    path = magnetometer(tmp_path)
    recipe = Recipe.load("qd_inverse_chi")
    recipe.columns = {**recipe.columns, "sigma": "M. Std. Err."}
    fill = dict(mass=MASS, molar_mass=MOLAR_MASS, ions=1, chi0=0.0)
    chi = recipe.filled(**fill, quantity="chi").apply(path)
    inverse = recipe.filled(**fill, quantity="inverse").apply(path)
    assert inverse.y == pytest.approx(chi.y) and inverse.shape == pytest.approx(chi.shape)


# ---------------------------------------------------------------- command line

def test_command_line(tmp_path, capsys):
    path = write(tmp_path / "", "p.csv", "energy (cm^-1)", [(300.0,), (500.0,)])
    assert main(["data", str(path), "--recipe", "peak_list", "--set", "T=10"]) == 0
    assert "lines, 2 data" in capsys.readouterr().out
    assert main(["data", str(path), "--recipe", "peak_list"]) != 0
    captured = capsys.readouterr()
    assert "T=..." in captured.err and "Traceback" not in captured.err


# ---------------------------------------------------------------- columns that are not used

def test_unused_columns_are_named_and_fields_and_errors_not_dropped(tmp_path):
    recipe = Recipe.load("peak_list").filled(T=10.0)
    data = recipe.apply(write(tmp_path, "a.csv", "energy (cm^-1),note,Magnetic Field (T)",
                              [(300, 1, 0), (500, 2, 0)]))
    assert data.B.tolist() == [0, 0] and "not used: note, Magnetic Field" in data.history
    other = write(tmp_path, "b.csv", "energy (cm^-1),Hext (T)", [(300, 5), (500, 5)])
    refused(recipe, other, "'Hext'", "magnetic field", "ignore=Hext")
    assert "not used: Hext" in recipe.filled(ignore="Hext").apply(other).history
    zero = write(tmp_path, "z.csv", "energy (cm^-1),Hext (T)", [(300, 0), (500, 0)])
    assert "not used: Hext" in recipe.apply(zero).history
    refused(recipe.filled(ignore="Hxt"), other, "no column of that name")
    refused(Recipe.load("emission").filled(T=1.0, medium="vacuum", upper="2F5/2"),
            write(tmp_path, "c.csv", "Wavelength (nm),Intensity,B (mT)", [(1000, 1, 90)]),
            "magnetic field")
    for header in ("energy err", "stderr", "position uncertainty"):
        names = header.split(",")[0]
        path = write(tmp_path, "e.csv", f"energy (cm^-1),error,{names}", [(300, 1, 2)])
        refused(recipe, path, f"'{names}'", "errors", "ignore=")
    for name in ("err", "std", "uncertainty", "dE", "energy error"):
        path = write(tmp_path, "f.csv", f"energy (cm^-1),{name}", [(300, 2), (500, 3)])
        assert recipe.apply(path).shape.tolist() == [2, 3], name


def test_lines_kind_upper_assignment_and_components(tmp_path):
    path = write(tmp_path, "a.csv", "energy (cm^-1),assignment,nx,ny,nz,field (T)",
                 [(5800, "0-1", 1, 0, 0, 1), (5900, "0-2", 0, 1, 0, 1)])
    recipe = Recipe.load("zeeman_lines").filled(T=10.0, kind="emission", upper="2F5/2")
    data = recipe.apply(path)
    assert data.emission and data.upper == "2F5/2"
    assert data.assigned.tolist() == [[0, 1], [0, 2]]
    assert data.directions.tolist() == [[1, 0, 0], [0, 1, 0]]
    plain = write(tmp_path, "p.csv", "energy (cm^-1),assignment", [(300, "0-1")])
    data = Recipe.load("peak_list").filled(T=1.0, kind="emission", upper="2F5/2").apply(plain)
    assert data.emission and data.upper == "2F5/2" and data.assigned.tolist() == [[0, 1]]


def test_directions(tmp_path):
    recipe = Recipe.load("zeeman_lines").filled(T=10.0)
    one = write(tmp_path, "a.csv", "energy (cm^-1),field (T)", [(300, 1)])
    for text, vector in (("Z", [0, 0, 1]), ("[0 1 0]", [0, 1, 0]), ([1, 0, 0], [1, 0, 0])):
        assert recipe.filled(direction=text).apply(one).directions.tolist() == [vector]
    refused(recipe.filled(direction="c"), one, "a, b and c", "[0 0 1]")
    refused(recipe.filled(direction="[001]"), one, "[0 0 1]")
    cell = write(tmp_path, "b.csv", "energy (cm^-1),field (T),direction", [(300, 1, "c")])
    refused(recipe, cell, "a, b and c")
    refused(recipe.filled(direction="z"), cell, "given")
    both = write(tmp_path, "c.csv", "energy (cm^-1),field (T),nx,ny,nz", [(300, 1, 1, 0, 0)])
    refused(recipe.filled(direction="z"), both, "more than once")
    part = write(tmp_path, "d.csv", "energy (cm^-1),field (T),ny", [(300, 1, 1)])
    refused(recipe, part, "all of nx, ny, nz")
    angle = write(tmp_path, "e.csv", "energy (cm^-1),field (T),angle (deg)", [(300, 1, 90)])
    refused(recipe.filled(direction="z"), angle, "more than once")
    refused(recipe, angle, "plane")
    data = recipe.filled(at_0="z", at_90="X").apply(angle)
    assert data.directions[0] == pytest.approx([1, 0, 0])


def test_epr_options(tmp_path):
    path = write(tmp_path, "r.csv", "field (mT),angle (deg),error", [(100, 0, 0.5), (90, 90, 0.7)])
    fields = Recipe.load("epr_fields").filled(T=10.0, at_0="Z", at_90="x")
    data = fields.filled(frequency=9.5).apply(path)
    assert data.known and data.shape == pytest.approx([5e-4, 7e-4])
    refused(fields.filled(frequency=9.5e9), path, "GHz")
    sweep = write(tmp_path, "s.csv", "field (mT),intensity", [(100, 0), (101, 1), (102, 0)])
    data = Recipe.load("epr_spectrum").filled(T=10.0, frequency=9.5).apply(sweep)
    assert data.direction is None and len(data.background()) == 2


def test_emission_is_per_nm(tmp_path):
    path = write(tmp_path, "a.csv", "Wavelength (nm),Intensity",
                 [(1000 + i, i) for i in range(20)])
    recipe = Recipe.load("emission").filled(T=10.0, upper="2F5/2", medium="vacuum")
    data = recipe.apply(path)
    assert data.per_axis == pytest.approx(1e7 / (1000 + np.arange(20)) ** 2, rel=1e-6)
    air = write(tmp_path, "b.csv", "wavelength (nm),Intensity", [(1000 + i, i) for i in range(20)])
    nm_air = write(tmp_path, "c.csv", "wavenumber (cm^-1)", [(10000,)])
    lines = Recipe.load("peak_list").filled(T=1.0)
    listed = write(tmp_path, "d.csv", "wavelength (nm)", [(1000,)])
    assert lines.filled(energy_unit="nm_air").apply(listed).y[0] == pytest.approx(9997.26, abs=0.05)
    refused(lines.filled(energy_unit="meV"), listed, "do not state another one (energy_unit=")
    refused(lines.filled(energy_unit="meV"), nm_air, "do not state another one (energy_unit=")
    in_air = Recipe.load("emission").filled(T=10.0, upper="2F5/2", medium="air", energy_unit="nm_air")
    assert in_air.apply(air).x[0] < 1e4


# ---------------------------------------------------------------- neutron traps

def scan(folder, header="", names="EN CNTS", rows=None, unit="meV"):
    rows = rows or [(e, 100 + e) for e in range(5, 15)]
    body = "".join(f"{i} " + " ".join(map(str, r)) + "\n" for i, r in enumerate(rows, 1))
    path = folder / "s.dat"
    path.write_text(f"ILL TAS data in the new ASCII format follow\nPOSQE: EN=1, UN={unit}\n"
                    f"{header}DATA_:\n PNT {names}\n{body}")
    return path


def test_triple_axis_what_the_file_says(tmp_path):
    recipe = Recipe.load("triple_axis").filled(T=10.0, Q=1.5)
    assert recipe.apply(scan(tmp_path, unit="MEV")).units["energy"] == "meV"
    thz = recipe.filled(Ei=50.0).apply(scan(tmp_path, unit="THZ",
                                            rows=[(1 + 0.1 * i, i) for i in range(9)]))
    assert thz.Ei == pytest.approx(50.0, rel=1e-6) and thz.units["energy"] == "THz"  # held in meV
    refused(recipe, scan(tmp_path, names="EN CNTS QH", rows=[(3.9953, 1, 1.0), (3.9954, 2, 1.1)]),
            "not a scan in energy")
    refused(recipe, scan(tmp_path, "PARAM: FX= 1., KFIX= 2.66\n"), "incident energy", "Ei=")
    assert recipe.filled(Ei=30.0).apply(
        scan(tmp_path, "PARAM: FX= 1., KFIX= 2.66\n")).Ei == 30.0
    refused(recipe.filled(Ei=30.0), scan(tmp_path, "PARAM: FX= 2., KFIX= 1.55\n"), "leave Ei out")
    monitor = scan(tmp_path, names="EN CNTS M1 error",
                   rows=[(5, 10, 1, 1), (6, 40, 4, 4), (7, 25, 2.5, 2.5)])
    data = recipe.apply(monitor)
    assert data.y == pytest.approx([25, 25, 25]) and data.shape == pytest.approx([2.5] * 3)
    assert any("monitor" in line for line in data.history)
    refused(recipe, "tests/data/neutron/spice_scan.dat", "energy_unit=")
    refused(recipe.filled(energy_unit="meV"), "tests/data/neutron/spice_scan.dat",
            "not a scan in energy")


def flagged(folder, flag):
    path = nxspe_file(folder)[0]
    if flag is not None:
        import h5py
        with h5py.File(path, "a") as file:
            file["ws/NXSPE_info/ki_over_kf_scaling"] = [flag]
    return path


@pytest.mark.parametrize("name", ["nxspe_cut", "neutron_cut"])
def test_ki_over_kf_is_applied_once(tmp_path, name):
    recipe = Recipe.load(name).filled(**CUT)
    if name == "neutron_cut":
        recipe = recipe.filled(Ei=EI)
        recipe.format = "nxspe"
    done = recipe.apply(flagged(tmp_path, 1))
    assert done.Ei is None and not any("no Ei" in a for a in done.assumed)
    raw = recipe.apply(flagged(tmp_path, 0))
    assert raw.Ei == EI
    refused(recipe.filled(ki_over_kf="yes"), flagged(tmp_path, 0), "contradicts")
    bare = flagged(tmp_path, None)
    if name == "nxspe_cut":
        refused(recipe, bare, "ki_over_kf=yes")
        assert recipe.filled(ki_over_kf="yes").apply(bare).Ei is None
        check(recipe.filled(ki_over_kf="no").apply(bare), ALL)
        refused(recipe.filled(Ei=EI), bare, "leave out detectors and Ei")
    else:
        assert recipe.apply(bare).Ei == EI                            # as before


def test_cut_takes_the_range_and_the_errors(tmp_path):
    path = flagged(tmp_path, 0)
    wide = Recipe.load("nxspe_cut").filled(**CUT).apply(path)
    assert wide.known and wide.Q.min() == CUT["Q_min"] and wide.Q.max() == CUT["Q_max"]
    narrow = Recipe.load("nxspe_cut").filled(**CUT | {"Q_max": 2.0}).apply(path)
    assert any(line.startswith("crop:") for line in narrow.history)
    assert narrow.shape.mean() > wide.shape.mean()           # fewer points in each bin
    refused(Recipe.load("nxspe_cut").filled(**CUT, detectors="file:no.phx", Ei=EI),
            spe(tmp_path), "no.phx")


def test_chi0_and_one_over_chi(tmp_path):
    path = magnetometer(tmp_path)
    recipe = Recipe.load("qd_inverse_chi").filled(mass=MASS, molar_mass=MOLAR_MASS, ions=1,
                                                  quantity="inverse")
    assert recipe.filled(chi0=0.0).apply(path).field == pytest.approx(0.1)
    for value in (1e-4, -100.0, -0.02):
        refused(recipe.filled(chi0=value), path, "negative" if value > 0 else "diamagnetism", "emu/mol")
    zero = multivu(tmp_path, "MPMS3", ["Temperature (K)", "Magnetic Field (Oe)", "Moment (emu)"],
                   [(2, 1000, 0.0), (3, 1000, 1e-3)])
    refused(recipe.filled(chi0=0.0), zero, "1/chi", "quantity=chi")


# ---------------------------------------------------------------- round three

@pytest.mark.parametrize("part", [0.05, 0.01, 0.0005])
def test_chi0_of_a_dilute_crystal(tmp_path, part):
    """-1.5e-4 emu/mol of formula units is -0.3 per mole of ion at 0.05 % of ions."""
    path = magnetometer(tmp_path)
    recipe = Recipe.load("qd_inverse_chi").filled(mass=MASS, molar_mass=MOLAR_MASS, ions=part,
                                                  quantity="chi")
    with_ = recipe.filled(chi0=-1.5e-4 / part).apply(path)
    without = recipe.filled(chi0=0.0).apply(path)
    assert with_.y - without.y == pytest.approx(np.full(len(with_), 1.5e-4 / part), rel=1e-6)
    refused(recipe.filled(chi0=-150.0 / part), path, "1e-6 emu/mol")
    refused(recipe.filled(chi0=1.5e-4), path, "negative")


def test_chi0_limit_in_si(tmp_path):
    path = magnetometer(tmp_path)
    recipe = Recipe.load("qd_inverse_chi").filled(mass=MASS, molar_mass=MOLAR_MASS, ions=1,
                                                  quantity="chi", chi0=-2e-8)
    recipe.steps[-1] = {**recipe.steps[-1], "chi0_unit": "m^3/mol"}
    recipe.apply(path)                                      # -0.0016 emu/mol
    recipe.steps[-1] = {**recipe.steps[-1], "chi0": -2e-7}
    refused(recipe, path, "0.01")                           # -0.016 emu/mol


def test_ignore_a_column_in_use(tmp_path):
    recipe = Recipe.load("peak_list").filled(T=10.0)
    path = write(tmp_path, "a.csv", "energy (cm^-1),error,Hext (T)", [(300, 2, 5), (500, 3, 5)])
    refused(recipe.filled(ignore="error"), path, "'Hext'")          # other columns still checked
    data = recipe.filled(ignore="error,Hext").apply(path)
    assert not data.known and any("sigma is estimated" in line for line in data.history)
    refused(recipe.filled(ignore="energy"), path, "cannot be left out")
    triple = Recipe.load("triple_axis").filled(T=10.0, Q=1.5, ignore="M1")
    data = triple.apply(scan(tmp_path, names="EN CNTS M1", rows=[(5, 10, 1), (6, 40, 4)]))
    assert data.y.tolist() == [10, 40] and any("not divided" in s for s in data.history)
    hot = Recipe.load("qd_inverse_chi").filled(mass=1, molar_mass=1, ions=1, chi0=0,
                                               quantity="chi", ignore="Temperature")
    refused(hot, magnetometer(tmp_path), "cannot be left out")


def test_only_errors_of_the_fitted_quantity_are_refused(tmp_path):
    recipe = Recipe.load("peak_list").filled(T=1.0)
    for name in ("dQ (1/angstrom)", "intensity error", "field error (mT)", "dchi", "error (K)",
                 "temperature std"):
        path = write(tmp_path, "a.csv", f"energy (cm^-1),error,{name}", [(300, 1, 2)])
        data = recipe.apply(path)
        assert any(s.startswith("not used:") for s in data.history), name
    for name in ("std", "position error", "wavenumber_err", "dE (cm^-1)", "fit error (cm^-1)"):
        path = write(tmp_path, "b.csv", f"energy (cm^-1),error,{name}", [(300, 1, 2)])
        refused(recipe, path, "errors are taken from 'error' already", "ignore=")


def test_monitor_of_zeros(tmp_path):
    recipe = Recipe.load("triple_axis").filled(T=10.0, Q=1.5)
    other = recipe.apply(scan(tmp_path, names="EN CNTS M1 M2",
                              rows=[(5, 10, 0, 1), (6, 40, 0, 4)]))
    assert other.y == pytest.approx([25, 25])
    none = recipe.apply(scan(tmp_path, names="EN CNTS M1", rows=[(5, 10, 0), (6, 40, 0)]))
    assert none.y.tolist() == [10, 40] and any("not normalised" in s for s in none.history)


def test_field_column_of_a_peak_list(tmp_path):
    recipe = Recipe.load("peak_list").filled(T=1.0)
    for name in ("field (T)", "field", "H", "B", "Hext", "applied field"):
        refused(recipe, write(tmp_path, "a.csv", f"energy (cm^-1),{name}", [(300, 5)]),
                "zeeman_lines")
        recipe.apply(write(tmp_path, "b.csv", f"energy (cm^-1),{name}", [(300, 0)]))


def test_scan_in_energy_or_not(tmp_path):
    recipe = Recipe.load("triple_axis").filled(T=10.0, Q=1.5)
    assert len(recipe.apply(scan(tmp_path, rows=[(40 + 0.1 * i, i + 1) for i in range(5)]))) == 5
    for column, values in (("QH", (1.0, 1.5)), ("TT", (2.0, 30.0))):
        refused(recipe, scan(tmp_path, names=f"EN CNTS {column}",
                             rows=[(4.0, 1, values[0]), (4.001, 2, values[1])]),
                "not a scan in energy", column)


def test_fixed_energy_of_ice_and_spice(tmp_path):
    recipe = Recipe.load("triple_axis").filled(T=10.0, Q=1.5, energy_unit="meV")
    ice = tmp_path / "a.bt7"

    def nist(word):
        ice.write_text(f"#ICE 0.4.0\n#FixedE {word} 14.7\n#Columns E Detector\n4 1\n5 2\n")
        return ice
    refused(recipe.filled(Ei=20.0), nist("Ef"), "leave Ei out")
    refused(recipe, nist("Ei"), "incident energy")
    spice = tmp_path / "a.dat"

    def hfir(ei, ef):
        spice.write_text("# scan = 1\n# col_headers =\n#  Pt. e detector ei ef\n"
                         f"1 4 1 {ei[0]} {ef[0]}\n2 5 2 {ei[1]} {ef[1]}\n# scan completed.\n")
        return spice
    refused(recipe.filled(Ei=20.0), hfir((18.7, 19.7), (14.7, 14.7)), "leave Ei out")
    refused(recipe, hfir((14.7, 14.7), (10.7, 9.7)), "incident energy")


def test_one_line_on_kf_over_ki_and_the_angle(tmp_path):
    recipe = Recipe.load("triple_axis").filled(T=10.0, Q=1.5, Ei=30.0, ki_over_kf="yes")
    data = recipe.apply(scan(tmp_path, "PARAM: FX= 1., KFIX= 2.66\n"))
    assert data.Ei is None and sum("kf/ki" in s or "ki/kf" in s for s in data.history) == 1
    lines = Recipe.load("zeeman_lines").filled(T=1.0)
    plain = write(tmp_path, "a.csv", "energy (cm^-1),field (T)", [(300, 1)])
    angle = write(tmp_path, "b.csv", "energy (cm^-1),field (T),angle (deg)", [(300, 1, 0)])
    refused(lines.filled(at_0="z", direction="z"), plain, "both", "(at_0=..., at_90=...)")
    refused(lines.filled(at_0="z"), angle, "both", "(at_0=..., at_90=...)")
    refused(lines.filled(at_0="z", at_90="x", direction="z"), plain, "column of angles")
