"""From a file to a fit result, for every reader and every kind of data that its files can hold.

A crystal field is planted (Yb3+ on a D4h site, B60 = B64 = 0), each kind of data is calculated from
it outside :mod:`starkfield.fit.datasets`, noise is added, the data are written in the format of each
reader, a recipe turns the file into a data set and :class:`~starkfield.fit.data.DataFit` fits it.
The planted values must come back within 4 standard errors, and the errors must be small against
the values, so that a wrong unit or column could not pass.

The fit starts 2 % away from the planted values and only polishes (``method="lm"``): the search for
starts is tested with the fit; here it is the way from the file to the data set. Fitted: B20, B40,
B44 (levels, spectra, neutrons); B20, B40 with B44 given (bulk, where one curve does not fix three);
B44 with B20, B40 given (g values and resonance fields, which only see the mixing of one doublet).

Pairs (reader, kind):

- text, xlsx, npy, npz, hdf5: all eight kinds (the neutron map by the shipped ``neutron_cut``);
- jcamp, spc, princeton-spe, opus, andor, ocean, labspec: optical spectrum;
- isis-spe, nxspe, mantid-nxs, dave-grp: neutron map; ill-tas, spice, nist-ice: one constant-Q scan;
- quantum-design: magnetisation, susceptibility and heat capacity, by the shipped recipes.

Left out: bruker-bes3t and bruker-esp, whose files hold a field-swept EPR curve, for which there is
no kind of data set yet; every other pair, because such a file cannot hold that kind of data (a
spectrometer file has no magnetisation against field, a magnetometer file no spectrum).
"""
from dataclasses import replace
import numpy as np
import pytest
from scipy import constants as sc
from scipy.optimize import brentq
from test_readers_optical import opus, spc_bytes, spe2, subfile

from starkfield import Hamiltonian, Ion, free_ion, magnetism
from starkfield.constants import GHZ
from starkfield.fit.data import DataFit
from starkfield.neutron import Neutron
from starkfield.readers import formats
from starkfield.recipe import Recipe

H = Hamiltonian(Ion("Yb3+"), "D4h")
FREE_ION = free_ion("Yb3+")
TRUTH = {"B20": 300.0, "B40": -450.0, "B44": 300.0}                     # cm^-1, Wybourne
FULL = {**FREE_ION, **TRUTH}
FREE = {"all": ["B20", "B40", "B44"], "bulk": ["B20", "B40"], "doublet": ["B44"]}
EI, FWHM = 50.0, 1.5                                                     # neutrons, meV
NEUTRON_E = np.arange(4.0, 40.0, 0.25)
Q_VALUES = [1.0, 1.5, 2.0]
MOLAR_EMU = sc.N_A * sc.physical_constants["Bohr magneton"][0] * 1e3    # emu/mol of 1 mu_B
MASS, MOLAR_MASS = 20.0, 400.0                                           # mg, g/mol


def noisy(values, sigma, seed=1):
    return values + np.random.default_rng(seed).normal(0.0, sigma, np.shape(values))


# ---------------------------------------------------------------- the data, from the planted field

def optical(x_nu):
    """Absorption 2F7/2 to 2F5/2 at 150 K on the wavenumbers x_nu: Gaussian lines at the planted
    energies, of arbitrary strengths (the fit solves for them)."""
    scheme = H.solve(FULL)
    low, high = scheme.energies[:4], scheme.energies[4:]
    strength = np.random.default_rng(2).uniform(0.5, 1.5, (4, 3))
    weight = np.exp(-(low - low[0]) / (0.6950348 * 150.0))
    y = sum(weight[i] * strength[i, f] * np.exp(-4 * np.log(2) * ((x_nu - (high[f] - low[i])) / 15) ** 2)
            for i in range(4) for f in range(3))
    return noisy(1000.0 * y, 3.0)


def optical_range():
    scheme = H.solve(FULL)
    return (scheme.energies[4] - scheme.energies[3] - 80.0,
            scheme.energies[-1] - scheme.energies[0] + 80.0)


def neutron(Ei=EI, normalised=False, seed=3):
    """I(E) at 100 K (the same at every |Q|, so the form factor is one factor of the scale)."""
    y = Neutron(H.solve(FULL)).spectrum(NEUTRON_E, 100.0, Ei, FWHM, normalised=normalised,
                                         elastic=False)
    y = 1000.0 * y / y.max()
    return noisy(y, 5.0, seed)


def neutron_map():
    """Long form: Q, E, I, dI."""
    rows = [np.column_stack([np.full(len(NEUTRON_E), q), NEUTRON_E, neutron(seed=10 + i),
                             np.full(len(NEUTRON_E), 5.0)]) for i, q in enumerate(Q_VALUES)]
    return dict(zip(["Q", "E", "I", "dI"], np.vstack(rows).T))


def levels():
    energies = noisy(H.solve(FULL).energies, 0.5)
    return {"E": energies - energies[0], "dE": np.full(len(energies), 0.7)}


def magnetisation():
    B = np.tile(np.linspace(0.5, 14.0, 15), 3)
    T = np.repeat([2.0, 40.0, 120.0], 15)
    M = np.concatenate([magnetism.magnetization(H, FULL, t, np.outer(B[:15], [0, 0, 1]))[:, 2]
                        for t in (2.0, 40.0, 120.0)])
    return {"B": B, "M": noisy(M, 2e-3), "T": T, "dM": np.full(len(B), 2e-3)}


def susceptibility():
    T = np.linspace(4.0, 300.0, 40)
    chi = magnetism.susceptibility(H, FULL, T)[:, 2, 2]
    return {"T": T, "chi": noisy(chi, 2e-3 * chi), "dchi": 2e-3 * chi}


def heat():
    T = np.linspace(10.0, 250.0, 40)
    C = magnetism.heat_capacity(H.solve(FULL), T)
    return {"T": T, "C": noisy(C, 0.01), "dC": np.full(len(T), 0.01)}


def g_values():
    G = H.solve(FULL).g_tensor(0).G
    angle = np.linspace(0.0, 90.0, 7)
    n = np.column_stack([np.sin(np.radians(angle)), 0 * angle, np.cos(np.radians(angle))])
    g = np.sqrt(np.einsum("na,ab,nb->n", n, G, n))
    return {"g": noisy(g, 0.002), "angle": angle, "dg": np.full(len(g), 0.002)}


def resonance_fields():
    """The field at which the lowest two states, of the full matrix in that field, differ by
    9.5 GHz."""
    angle = np.linspace(0.0, 90.0, 7)
    fields = []
    for t in np.radians(angle):
        n = np.array([np.sin(t), 0.0, np.cos(t)])

        def gap(B):
            E = np.linalg.eigvalsh(H.matrix(FULL, B * n))[:2]
            return (E[1] - E[0]) / GHZ - 9.5
        fields.append(1e3 * brentq(gap, 0.01, 2.0))
    return {"B": noisy(np.array(fields), 0.3), "angle": angle, "dB": np.full(len(angle), 0.3)}


#: kind -> (data, recipe without the file format, free parameters)
ZX = ["z", "x"]
TABLES = {
    "levels": (levels, Recipe("levels", columns={"levels": "E", "sigma": "dE"},
                              units={"E": "cm^-1", "dE": "cm^-1"}), "all"),
    "optical-spectrum": (None, Recipe("optical-spectrum", columns={"energy": "nu", "signal": "A"},
                                      units={"nu": "cm^-1"}, options={"T": 150.0}), "all"),
    "neutron-spectrum": (neutron_map, replace(Recipe.load("neutron_cut"), units={"E": "meV"}).filled(
        Q_min=0.5, Q_max=2.5, E_step=0.25, T=100.0, Ei=EI), "all"),
    "magnetization": (magnetisation, Recipe(
        "magnetization", columns={"B": "B", "M": "M", "T": "T", "sigma": "dM"},
        units={"B": "T", "M": "mu_B", "T": "K", "dM": "mu_B"}, options={"direction": "z"}), "bulk"),
    "susceptibility": (susceptibility, Recipe(
        "susceptibility", columns={"T": "T", "chi": "chi", "sigma": "dchi"},
        units={"T": "K", "chi": "emu/mol", "dchi": "emu/mol"}, options={"direction": "z"}), "bulk"),
    "heat-capacity": (heat, Recipe(
        "heat-capacity", columns={"T": "T", "C": "C", "sigma": "dC"},
        units={"T": "K", "C": "J/(mol K)", "dC": "J/(mol K)"}), "bulk"),
    "g-values": (g_values, Recipe(
        "g-values", columns={"values": "g", "angle": "angle", "sigma": "dg"},
        units={"angle": "deg"}, options={"plane": ZX}), "doublet"),
    "resonance-fields": (resonance_fields, Recipe(
        "resonance-fields", columns={"fields": "B", "angle": "angle", "sigma": "dB"},
        units={"B": "mT", "dB": "mT", "angle": "deg"},
        options={"plane": ZX, "frequency": 9.5, "T": 10.0}), "doublet"),
}


def optical_table():
    nu = np.arange(*optical_range(), 2.0)
    return {"nu": nu, "A": optical(nu)}


# ---------------------------------------------------------------- tables in the general formats

def as_text(folder, columns):
    path = folder / "a.csv"
    rows = zip(*columns.values())
    path.write_text(",".join(columns) + "\n" + "".join(
        ",".join(f"{v:.10g}" for v in row) + "\n" for row in rows))
    return path


def as_xlsx(folder, columns):
    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.Workbook()
    book.active.append(list(columns))
    for row in zip(*columns.values()):
        book.active.append([float(v) for v in row])
    book.save(folder / "a.xlsx")
    return folder / "a.xlsx"


def as_npy(folder, columns):
    array = np.zeros(len(next(iter(columns.values()))), [(n, "f8") for n in columns])
    for name, values in columns.items():
        array[name] = values
    np.save(folder / "a.npy", array)
    return folder / "a.npy"


def as_npz(folder, columns):
    np.savez(folder / "a.npz", **columns)
    return folder / "a.npz"


def as_hdf5(folder, columns):
    h5py = pytest.importorskip("h5py")
    with h5py.File(folder / "a.h5", "w") as file:
        for name, values in columns.items():
            file[f"entry/{name}"] = values
    return folder / "a.h5"


GENERAL = {"text": as_text, "xlsx": as_xlsx, "npy": as_npy, "npz": as_npz, "hdf5": as_hdf5}


# ---------------------------------------------------------------- the fit

def check(recipe, path, free, **options):
    """The planted values come back from the file."""
    data = recipe.apply(path)
    names = FREE[free]
    given = {n: v for n, v in FULL.items() if n not in names}
    start = {n: 1.02 * TRUTH[n] for n in names}
    result = DataFit(H, data, {**given, **start}, free=names).fit("lm", **options)
    assert result.state != "failed" and not result.misfit, (result.state, result.warnings)
    for name in names:
        error = result.errors[name]
        assert 0 < error < 0.04 * abs(TRUTH[name]), (name, result.params[name], error)
        assert abs(result.params[name] - TRUTH[name]) < 4 * error, (name, result.params[name], error)
    return result


def test_every_reader_has_a_pair_or_a_reason():
    covered = {*GENERAL, *OPTICAL, *NEUTRON, *SCANS, "quantum-design"}
    assert set(formats()) - covered == {"bruker-bes3t", "bruker-esp"}


@pytest.mark.parametrize("kind", TABLES)
@pytest.mark.parametrize("format", GENERAL)
def test_general_formats(tmp_path, format, kind):
    make, recipe, free = TABLES[kind]
    path = GENERAL[format](tmp_path, (make or optical_table)())
    check(recipe, path, free)


# ---------------------------------------------------------------- optical spectrometers

def _axis_nm():
    low, high = optical_range()
    return np.linspace(1e7 / high, 1e7 / low, 900)


def jcamp_file(folder):
    nu = np.arange(*optical_range(), 2.0)
    pairs = "".join(f"{x:.4f}, {y:.3f}\n" for x, y in zip(nu, optical(nu)))
    (folder / "a.jdx").write_text(f"##TITLE= a\n##NPOINTS= {len(nu)}\n##XUNITS= 1/CM\n"
                                  f"##YUNITS= ABSORBANCE\n##XYPOINTS= (XY..XY)\n{pairs}##END=\n")
    return folder / "a.jdx", {"energy": "wavenumber", "signal": "intensity"}, {}


def spc_file(folder):
    low, high = optical_range()
    nu = np.linspace(low, high, 900)
    content = bytearray(spc_bytes(npoints=900, xtype=1, body=subfile(optical(nu))))
    content[8:24] = np.array([low, high], "<f8").tobytes()                      # FFIRST, FLAST
    (folder / "a.spc").write_bytes(content)
    return folder / "a.spc", {"energy": "wavenumber", "signal": "intensity"}, {}


def spe_file(folder):
    """SPE 2.x with the calibration polynomial of the pixel number from 1."""
    nm = _axis_nm()
    step = nm[1] - nm[0]
    counts = np.round(10.0 * optical(1e7 / nm) + 100).astype("u2")
    content = bytearray(spe2("<u2", counts))
    content[3263:3279] = np.array([nm[0] - step, step], "<f8").tobytes()
    (folder / "a.spe").write_bytes(content)
    return folder / "a.spe", {"energy": "wavelength", "signal": "intensity"}, {}


def opus_file(folder):
    low, high = optical_range()
    nu = np.linspace(high, low, 900)
    (folder / "a.0").write_bytes(opus("WN", high, low, optical(nu)))
    return folder / "a.0", {"energy": "wavenumber", "signal": "intensity"}, {}


def andor_file(folder):
    nm = _axis_nm()
    rows = "".join(f"{x:.5f}\t{y:.6g}\t\n" for x, y in zip(nm, optical(1e7 / nm)))
    (folder / "a.asc").write_text(rows + "\nSerial Number: 1\n")
    return folder / "a.asc", {"energy": "x", "signal": "intensity"}, {"x": "nm"}


def ocean_file(folder):
    nm = _axis_nm()
    rows = "".join(f"{x:.4f}\t{y:.3f}\n" for x, y in zip(nm, optical(1e7 / nm)))
    (folder / "a.txt").write_text(
        f"SpectraSuite Data File\nNumber of Pixels in Processed Spectrum: {len(nm)}\n"
        f">>>>>Begin Processed Spectral Data<<<<<\n{rows}>>>>>End Processed Spectral Data<<<<<\n")
    return folder / "a.txt", {"energy": "wavelength", "signal": "intensity"}, {}


def labspec_file(folder):
    nm = _axis_nm()
    rows = "".join(f"{x:.4f}\t{y:.3f}\n" for x, y in zip(nm, optical(1e7 / nm)))
    (folder / "a.txt").write_text(f"#Acq. time (s)=\t1\n#AxisUnit=\tnm\n{rows}")
    return folder / "a.txt", {"energy": "x", "signal": "intensity"}, {"x": "nm"}


OPTICAL = {"jcamp": jcamp_file, "spc": spc_file, "princeton-spe": spe_file, "opus": opus_file,
           "andor": andor_file, "ocean": ocean_file, "labspec": labspec_file}


@pytest.mark.parametrize("format", OPTICAL)
def test_optical_spectrometers(tmp_path, format):
    path, columns, units = OPTICAL[format](tmp_path)
    recipe = Recipe("optical-spectrum", format=format, columns=columns, units=units,
                    options={"T": 150.0, "background": "constant"})
    check(recipe, path, "all")


# ---------------------------------------------------------------- neutron maps

def isis_file(folder):
    def block(values):
        return "".join("".join(f"{v:10.3E}" for v in values[i:i + 8]) + "\n"
                       for i in range(0, len(values), 8))
    n, ne = len(Q_VALUES), len(NEUTRON_E)
    edges = np.append(NEUTRON_E - 0.125, NEUTRON_E[-1] + 0.125)
    text = f"{n:8d}{ne:8d}\n### Phi Grid\n{block(np.arange(n) + 0.5)}### Energy Grid\n{block(edges)}"
    for i in range(n):
        text += f"### S(Phi,w)\n{block(neutron(seed=10 + i))}### Errors\n{block(np.full(ne, 5.0))}"
    (folder / "a.spe").write_text(text)
    (folder / "d.phx").write_text(f"{n}\n" + "".join(
        f"{i} 0 {angle} 0 1 1 {i}\n" for i, angle in enumerate([20, 30, 40], 1)))
    return folder / "a.spe", {"detectors": "file:d.phx", "ei": EI}


def nxspe_file(folder):
    h5py = pytest.importorskip("h5py")
    with h5py.File(folder / "a.nxspe", "w") as file:
        entry = file.create_group("ws")
        entry["definition"] = [b"NXSPE"]
        entry["NXSPE_info/fixed_energy"] = [EI]
        entry["instrument/fermi/energy"] = [EI]
        entry["data/polar"] = [20.0, 30.0, 40.0]
        entry["data/energy"] = np.append(NEUTRON_E - 0.125, NEUTRON_E[-1] + 0.125)
        entry["data/data"] = [neutron(seed=10 + i) for i in range(3)]
        entry["data/error"] = np.full((3, len(NEUTRON_E)), 5.0)
    return folder / "a.nxspe", {}


def mantid_file(folder):
    h5py = pytest.importorskip("h5py")
    with h5py.File(folder / "a.nxs", "w") as file:
        group = file.create_group("mantid_workspace_1/workspace")
        group["values"] = [neutron(seed=10 + i) for i in range(3)]
        group["errors"] = np.full((3, len(NEUTRON_E)), 5.0)
        group["axis1"] = np.append(NEUTRON_E - 0.125, NEUTRON_E[-1] + 0.125)
        group["axis2"] = Q_VALUES
        group["axis1"].attrs["units"] = np.bytes_("DeltaE")
        group["axis2"].attrs["units"] = np.bytes_("MomentumTransfer")
    return folder / "a.nxs", {}


def dave_file(folder):
    def column(values):
        return "".join(f"{v:.6g}\n" for v in values)
    text = (f"# Number of energy transfer values\n{len(NEUTRON_E)}\n# Number of Q transfer values\n3\n"
            f"# energy transfer (meV) values\n{column(NEUTRON_E)}"
            f"# Q transfer (1/Angstroms) values\n{column(Q_VALUES)}")
    for i in range(3):
        text += f"# Group {i}\n" + "".join(f"{v:.6g} 5\n" for v in neutron(seed=10 + i))
    (folder / "a.grp").write_text(text)
    return folder / "a.grp", {}


NEUTRON = {"isis-spe": isis_file, "nxspe": nxspe_file, "mantid-nxs": mantid_file,
           "dave-grp": dave_file}


@pytest.mark.parametrize("format", NEUTRON)
def test_neutron_maps(tmp_path, format):
    path, options = NEUTRON[format](tmp_path)
    recipe = Recipe.load("neutron_cut").filled(Q_min=0.3, Q_max=3.5, E_step=0.25, T=100.0, Ei=EI)
    recipe.format, recipe.reader = format, options
    check(recipe, path, "all")


# ---------------------------------------------------------------- triple-axis scans

def _scan_rows(counts):
    return "".join(f"{i} {e:.4f} {c:.3f}\n" for i, (e, c) in enumerate(zip(NEUTRON_E, counts), 1))


def ill_file(folder):
    counts = neutron(None, normalised=True)
    (folder / "a.dat").write_text(
        "ILL TAS data in the new ASCII format follow\nPOSQE: QH=0, QK=0, QL=2, EN=1, UN=meV\n"
        f"DATA_:\n PNT EN CNTS\n{_scan_rows(counts)}Finished at 10-Jul-15 02:12:05\n")
    return folder / "a.dat", ("EN", "CNTS"), {}


def spice_file(folder):
    counts = neutron(None, normalised=True)
    (folder / "a.dat").write_text(f"# scan = 2\n# col_headers =\n#  Pt. e detector\n"
                                  f"{_scan_rows(counts)}# scan completed.\n")
    return folder / "a.dat", ("e", "detector"), {"e": "meV"}


def nist_file(folder):
    counts = neutron(None, normalised=True)
    (folder / "a.bt7").write_text(f"#ICE 0.4.0\n#Npoints {len(NEUTRON_E)}\n#Columns Pt E Detector\n"
                                  f"{_scan_rows(counts)}")
    return folder / "a.bt7", ("E", "Detector"), {"E": "meV"}


SCANS = {"ill-tas": ill_file, "spice": spice_file, "nist-ice": nist_file}


@pytest.mark.parametrize("format", SCANS)
def test_triple_axis_scans(tmp_path, format):
    path, (energy, intensity), units = SCANS[format](tmp_path)
    recipe = Recipe("neutron-spectrum", format=format, units=units,
                    columns={"energy": energy, "intensity": intensity},
                    options={"T": 100.0, "Q": 1.5})
    check(recipe, path, "all")


# ---------------------------------------------------------------- MultiVu

def multivu(folder, app, names, rows):
    body = "".join(",".join(f"{v:.10g}" for v in row) + "\n" for row in rows)
    (folder / "a.dat").write_text(f"[Header]\nBYAPP,{app},1.0\n[Data]\n{','.join(names)}\n{body}")
    return folder / "a.dat"


def test_multivu_magnetization(tmp_path):
    B = np.tile(np.linspace(0.5, 7.0, 15), 3)
    T = np.repeat([2.0, 40.0, 120.0], 15)
    M = np.array([magnetism.powder_magnetization(H, FULL, t, b, n=16) for t, b in zip(T, B)])
    emu = noisy(M, 5e-4) * MOLAR_EMU * MASS * 1e-3 / MOLAR_MASS
    path = multivu(tmp_path, "MPMS3", ["Magnetic Field (Oe)", "Moment (emu)", "Temperature (K)"],
                   zip(1e4 * B, emu, T))
    recipe = Recipe.load("qd_mh").filled(mass=MASS, molar_mass=MOLAR_MASS, ions=1)
    check(recipe, path, "bulk")


def test_multivu_susceptibility(tmp_path):
    """The noise of the moment is the same at every point, as the recipe, which takes no column
    of errors, assumes: with noise in proportion to the moment the values still come back to about
    1 %, but the standard errors are several times too small."""
    T = np.linspace(4.0, 300.0, 40)
    M = np.array([magnetism.powder_magnetization(H, FULL, t, 0.1, n=16) for t in T])
    emu = noisy(M, 2e-3 * np.median(M)) * MOLAR_EMU * MASS * 1e-3 / MOLAR_MASS
    path = multivu(tmp_path, "MPMS3", ["Temperature (K)", "Magnetic Field (Oe)", "Moment (emu)"],
                   zip(T, np.full(40, 1000.0), emu))
    recipe = Recipe.load("qd_mt").filled(mass=MASS, molar_mass=MOLAR_MASS, ions=1)
    check(recipe, path, "bulk")


def test_multivu_heat_capacity(tmp_path):
    data = heat()
    names = ["Sample Temp (Kelvin)", "Field (Oersted)", "Samp HC (J/mole-K)",
             "Samp HC Err (J/mole-K)"]
    path = multivu(tmp_path, "HeatCapacity", names,
                   zip(data["T"], np.zeros(40), data["C"], data["dC"]))
    recipe = Recipe.load("qd_hc").filled(ions=1)
    recipe.options = {**recipe.options, "lattice": False}
    check(recipe, path, "bulk")
