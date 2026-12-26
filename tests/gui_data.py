"""Files of simulated measurements for the tests and screenshots of the desktop program.

Yb3+ in D2d, ground multiplet. The files are made with the forward modules at known parameters:
levels, a magnetisation file in the layout of Quantum Design MultiVu and a neutron cut.
"""
import numpy as np
from scipy import constants

from starkfield import Hamiltonian, Ion
from starkfield.constants import GHZ, G_S, MU_B
from starkfield.gui import state
from starkfield.epr import field_swept_spectrum, resonance_fields
from starkfield.hyperfine import SpinSystem
from starkfield.magnetism import powder_magnetization
from starkfield.neutron import Neutron
from starkfield.symmetry import PointGroup

TRUTH = {"B20": 400.0, "B40": -800.0, "B44": -900.0, "B60": -23.0, "B64": -512.0}
EMU = constants.N_A * constants.physical_constants["Bohr magneton"][0] * 1e3  # emu/mol per mu_B
MASS, MOLAR = 12.0, 300.0                                               # mg, g/mol


def hamiltonian():
    return Hamiltonian(Ion("Yb3+", basis="multiplet"), PointGroup("D2d"))


def levels(seed=1):
    """Level energies above the ground state (cm^-1) with 1 cm^-1 of noise."""
    energies = hamiltonian().solve(TRUTH).energies
    energies = energies[1:] - energies[0]
    return energies + np.random.default_rng(seed).standard_normal(len(energies))


def multivu(path, seed=2):
    """M(H) of a powder at 2 and 20 K, moment in emu of a 12 mg sample: 40 points."""
    fields = np.tile(np.linspace(0.35, 7.0, 20), 2)
    temperatures = np.repeat([2.0, 20.0], 20)
    h = hamiltonian()
    m = np.array([powder_magnetization(h, TRUTH, T, B) for T, B in zip(temperatures, fields)])
    noise = 1 + 0.003 * np.random.default_rng(seed).standard_normal(len(m))
    moment = m * noise * EMU * MASS * 1e-3 / MOLAR
    rows = [f"{t:.10g},{b * 1e4:.10g},{v:.10g}"
            for t, b, v in zip(temperatures, fields, moment)]
    path.write_text("\n".join(["[Header]", "BYAPP,MPMS3,1.0", "[Data]",
                               "Temperature (K),Magnetic Field (Oe),Moment (emu)", *rows]) + "\n",
                    encoding="utf-8")
    return path


def neutron(path, seed=3):
    """A powder spectrum at 5 K, Ei = 80 meV, |Q| = 2 1/angstrom: E (meV), I, dI."""
    E = np.arange(5.0, 75.0, 0.4)
    y = Neutron(hamiltonian().solve(TRUTH)).spectrum(E, 5.0, 80.0, 2.5, Q=2.0,
                                                     form_factor="Yb3+", elastic=False)
    sigma = 0.02 * y.max()
    y = y + sigma * np.random.default_rng(seed).standard_normal(len(E))
    rows = [f"{e:.10g},{v:.10g},{sigma:.6g}" for e, v in zip(E, y)]
    path.write_text("\n".join(["E (meV),I,dI", *rows]) + "\n", encoding="utf-8")
    return path


MH_VALUES = {"mass": MASS, "molar_mass": MOLAR, "ions": 1}


def lines_file(folder):
    """Zeeman lines of Yb3+ (ground multiplet, the truth) along x and z at 2 and 6 T, 0.3 cm^-1."""
    H, rows = hamiltonian(), []
    for B in (2.0, 6.0):
        for direction, n in (("x", (1, 0, 0)), ("z", (0, 0, 1))):
            E = np.linalg.eigvalsh(H.matrix(TRUTH, B * np.array(n, float)))
            rows += [(E[f] - E[i], B, direction)
                     for i, f in ((0, 2), (1, 3), (0, 4), (1, 5), (0, 6), (1, 7))]
    noise = 0.3 * np.random.default_rng(5).standard_normal(len(rows))
    text = "".join(f"{e + d:.4f},{B:g},{n},0.3\n" for (e, B, n), d in zip(rows, noise))
    (folder / "z.csv").write_text("energy (cm^-1),field (T),direction,error\n" + text,
                                  encoding="utf-8")
    return folder / "z.csv"


def sweep_file(folder):
    """A field sweep at 9.5 GHz along x of the ground doublet, first derivative, 2 % noise."""
    H = hamiltonian()
    zeeman = [MU_B / GHZ * (H.ion.operator("L" + a) + G_S * H.ion.operator("S" + a)).toarray()
              for a in "xyz"]
    system = SpinSystem(H.matrix(TRUTH) / GHZ, zeeman)
    line = max(resonance_fields(system, 9.5, (1, 0, 0), 3.0, T=10.0), key=lambda s: s.intensity)
    field = np.linspace(line.B - 0.03, line.B + 0.03, 121)
    y = field_swept_spectrum(system, 9.5, field, (1, 0, 0), width_mT=4.0, derivative=True, T=10.0)
    y = y / np.abs(y).max() + 0.02 * np.random.default_rng(7).standard_normal(len(y))
    text = "".join(f"{1e3 * b:.6f},{v:.6f}\n" for b, v in zip(field, y))
    (folder / "s.csv").write_text("field (mT),intensity\n" + text, encoding="utf-8")
    return folder / "s.csv"


def full_start():
    """A start of Yb3+ in D2d with both multiplets, the crystal field at the truth."""
    return state.start_project("parameters", {
        "ion": "Yb3+", "convention": "starkfield", "unit": "cm^-1", "group": "D2d",
        "basis": "full", "text": "\n".join(f"{n} = {v}" for n, v in TRUTH.items())})


def ascending_file(folder):
    """Zeeman lines of both multiplets of Yb3+ along x and z at 2 and 6 T, sorted by energy: the
    first line of each direction is a low one, the last ones go to 2F5/2."""
    problem = full_start().problem
    H, params = problem.hamiltonian, problem._known()
    rows = []
    for B in (2.0, 6.0):
        for direction, n in (("x", (1, 0, 0)), ("z", (0, 0, 1))):
            E = np.linalg.eigvalsh(H.matrix(params, B * np.array(n, float)))
            rows += [(E[f] - E[i], B, direction)
                     for i, f in ((0, 2), (1, 3), (0, 4), (0, 8), (1, 9), (0, 10))]
    rows.sort()
    noise = 0.3 * np.random.default_rng(5).standard_normal(len(rows))
    text = "".join(f"{e + d:.4f},{B:g},{n},0.3\n" for (e, B, n), d in zip(rows, noise))
    (folder / "a.csv").write_text("energy (cm^-1),field (T),direction,error\n" + text,
                                  encoding="utf-8")
    return folder / "a.csv"
