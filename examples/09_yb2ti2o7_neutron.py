"""Yb3+ in Yb2Ti2O7: what follows from a crystal field fitted to neutron spectra?

Paper: J. Gaudet et al., Phys. Rev. B 92, 134420 (2015), 10.1103/PhysRevB.92.134420, read as the
preprint arXiv:1507.08200v1: six Stevens parameters fitted to powder spectra (Table I), the
resulting levels and wavefunctions (Table II) and the ground-state g values (text). The spectra are
printed only as figures, so there is no refit here.

We compute the levels, wavefunctions and g values from the printed parameters, then the inelastic
intensities and the susceptibility, for which the paper prints no numbers to compare.

    python examples/09_yb2ti2o7_neutron.py [--plot spectrum.png]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from starkfield import Hamiltonian, Ion
from starkfield.constants import MEV
from starkfield.field import convert
from starkfield.magnetism import susceptibility
from starkfield.neutron import Neutron

DATA = Path(__file__).parent / "literature" / "yb_yb2ti2o7_gaudet2015.json"
# half a unit of the last printed digit of each parameter (meV)
ROUNDING = {"B20": 5e-4, "B40": 5e-5, "B43": 5e-4, "B60": 5e-5, "B63": 5e-4, "B66": 5e-4}


def main(plot=None):
    data = json.loads(DATA.read_text(encoding="utf-8"))
    ion = Ion("Yb3+", basis="multiplet")
    model = Hamiltonian(ion, "D3d")

    def solve(values):
        params = convert(values, "stevens", "starkfield", ion=ion, unit_from="meV")
        return params, model.solve(params)

    def meV(scheme):
        return (scheme.energies - scheme.energies[0]) / MEV

    values = data["parameters"]["values"]
    params, scheme = solve(values)
    printed = np.array([row[0] for row in data["levels"]["2F7/2"]], float)
    # how far the levels can move within the rounding of the printed parameters (first order)
    rounding = sum(np.abs(meV(solve({**values, n: values[n] + d})[1]) - meV(scheme))
                   for n, d in ROUNDING.items())

    table = np.array(data["eigenvectors"]["rows"], float)          # mJ = -7/2 ... 7/2
    weights = [np.sum(np.abs(scheme.states_of(k)) ** 2, axis=1) / 2 for k in range(4)]
    off = max(np.abs(w - np.sum(table[2 * k:2 * k + 2] ** 2, axis=0) / 2).max()
              for k, w in enumerate(weights))

    # g values: ours, the printed ones, and those of the printed ground-state eigenvectors
    tensor = scheme.g_tensor(0).G
    g_ours = np.sqrt([tensor[2, 2], tensor[0, 0]])
    printed_g = data["g_values"][0]
    g_text = np.array([printed_g["g_par"], printed_g["g_perp"]])
    m, lande = np.arange(-3.5, 4), 8 / 7
    a, b = table[:2] / np.linalg.norm(table[:2], axis=1, keepdims=True)
    ladder = np.sqrt(3.5 * 4.5 - m[:-1] * (m[:-1] + 1))            # <m+1|J+|m>
    g_table = lande * np.array([2 * abs(a ** 2 @ m), abs(a[1:] @ (ladder * b[:-1]))])

    neutron = Neutron(scheme)
    transfer, sigma = neutron.transitions(T=data["temperature_K"])
    lines = np.array([sigma[np.abs(transfer - e) < 0.01].sum() for e in meV(scheme)[1:]])
    chi_t = {T: np.diag(susceptibility(model, params, T)) * T for T in (5, 300)}

    out = {"levels": meV(scheme), "printed": printed, "rounding": rounding, "weights_off": off,
           "g": g_ours, "g_text": g_text, "g_table": g_table, "lines": lines, "chi_t": chi_t}

    print(f"{'':34}{'printed':>26}{'ours':>26}")
    print(f"{'levels (meV)':34}{str(printed):>26}{np.round(out['levels'], 3)!s:>26}")
    print(f"{'  rounding of the parameters':34}{'':>26}{np.round(rounding, 2)!s:>26}")
    print(f"{'g_z, g_perp (text)':34}{str(g_text):>26}{np.round(g_ours, 2)!s:>26}")
    print(f"{'g_z, g_perp from printed Table II':34}{'':>26}{np.round(g_table, 2)!s:>26}")
    print(f"Largest difference of a wavefunction weight from Table II: {off:.4f}")
    print("\nPowder cross-sections from the ground doublet at Q -> 0 (mb/sr/ion): "
          + ", ".join(f"{e:.1f} meV: {s:.1f}" for e, s in zip(out["levels"][1:], lines)))
    print("chi T (emu K/mol, x and z): " + "; ".join(
        f"{T} K: {c[0]:.3f}, {c[2]:.3f}" for T, c in chi_t.items()))
    if plot:
        import matplotlib.pyplot as plt
        energy = np.linspace(50, 140, 600)
        def widths(e):                                       # resolution FWHM of the paper
            return float(np.interp(e, [0, 80, 115], [2.8, 1.4, 1.0]))

        figure, ax = plt.subplots()
        ax.plot(energy, neutron.spectrum(energy, 5, 150, widths, gamma=3.5, Q=4.9,
                                         form_factor="Yb3+"))
        ax.set(xlabel="Energy transfer (meV)", ylabel="mb/sr/meV/ion")
        figure.savefig(plot, dpi=150)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plot", metavar="FILE")
    main(**vars(parser.parse_args()))
