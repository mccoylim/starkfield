"""Files of simulated measurements for the tests and screenshots of the desktop program.

Yb3+ in D2d, ground multiplet. The files are made with the forward modules at known parameters:
levels, a magnetisation file in the layout of Quantum Design MultiVu and a neutron cut.
"""
import numpy as np
from scipy import constants

from starkfield import Hamiltonian, Ion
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
