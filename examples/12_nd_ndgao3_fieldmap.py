"""Nd3+ in NdGaO3: does a published crystal field give the slopes of optical lines in a field?

Data: Hiraishi et al., Phys. Rev. B 113, 094450 (2026), 10.1103/v44b-jszm, open data
10.5281/zenodo.17584847 (CC-BY 4.0): transmission of Z1 (4I9/2) -> R1 (4F3/2) below 40 mK.
Crystal field: Novak et al. (2013), from first principles, so nothing was fitted to optical data.

NdGaO3 is an antiferromagnet (T_N 0.97 K) and starkfield has one ion, so only fields where the
exchange field might be constant are used, and the narrow lines 250 GHz above the main lines
(ions next to defects, after the paper; the main lines are saturated). Each map has its own line
position nu0; its "scale", a factor on the field, is then the slope over the calculated one.
* B || c below 0.85 T: two sublattices give lines nu0 +- slope B. So does one ion whose two ground
  states are equally populated (pumping = 1).
* The mirror of the site allows one pair of lines in each polarisation. InFieldFit's free transition
  operator cannot be told this; magnetic-dipole intensities of the same mirror parity can.

    python examples/12_nd_ndgao3_fieldmap.py
"""
import json
from pathlib import Path

import numpy as np

from starkfield import Hamiltonian, Ion
from starkfield.constants import MU_B
from starkfield.fit.infield import FieldMap, InFieldFit, Transition
from starkfield.freeion import free_ion

FOLDER = Path(__file__).parent / "literature"
META = json.loads((FOLDER / "nd_ndgao3_hiraishi2026.json").read_text(encoding="utf-8"))
MEV, GHZ_PER_CM = 8.065543937, 29.9792458
SLOPE = MU_B * GHZ_PER_CM                               # GHz/T: slope = SLOPE (g_low +- g_up) / 2
# light field of a magnetic dipole with the mirror parity of the electric dipole of each polarisation
PARITY = {"sigma": [(0, 0, 1)], "pi": [(1, 0, 0), (0, 1, 0)]}
# name: frequencies (GHz), a position read off the map (T, GHz), field ranges (T), the first is used
MAPS = {
    "sigma_c": ((232, 286), (0.0, 265.0), [(0, 0.5), (0, 0.3), (0.2, 0.6), (0.3, 0.85),
                                           (0.4, 0.85)]),
    "pi_c": ((228, 280), (0.0, 253.0), [(0, 0.5), (0, 0.3), (0.2, 0.6), (0.3, 0.85), (0.4, 0.85)]),
    "pi_b": ((240, 290), (2.4, 263.0), [(2.0, 3.0), (1.8, 3.0), (2.4, 3.0), (2.0, 2.6)]),
}


def parameters() -> dict:
    cf = {name: value * MEV for name, value in META["parameters"]["values_meV"].items()}
    return {**free_ion("Nd3+", "LaF3"), **cf}


def prediction(scheme) -> dict:
    """g of Z1 and R1 along a, b, c, and the calculated slope (GHz/T) of each map."""
    levels = [int(scheme.multiplet(m).indices[0]) for m in ("4I9/2", "4F3/2")]
    g = {name: [scheme.g_tensor(i).along(d) for d in np.eye(3)]
         for name, i in zip(("Z1", "R1"), levels)}
    ground = scheme.multiplet("4I9/2").energies
    (low_b, low_c), (up_b, up_c) = g["Z1"][1:], g["R1"][1:]
    return {"g": g, "g45": scheme.g_tensor(levels[0]).along([1, 1, 0]),
            "energies_meV": (ground - ground[0]) / MEV,
            # B || b breaks the mirror; the line between the two lower Zeeman states is the strong one
            "slopes": {"sigma_c": SLOPE * (low_c + up_c) / 2, "pi_c": SLOPE * (low_c - up_c) / 2,
                       "pi_b": SLOPE * (low_b - up_b) / 2}}


def nonlinear(hamiltonian, slope: float, B: float) -> float:
    """Shift (GHz) of the upper sigma line at B (T, along c) from its straight line: the Zeeman term
    in the whole 4f3 basis (364 states), so with all mixing of levels and multiplets."""
    zero, field = (hamiltonian.solve(parameters(), B=(0, 0, b)) for b in (0, B))
    low, up = (int(zero.degeneracy[:zero.multiplet(m).indices[0]].sum()) for m in ("4I9/2", "4F3/2"))
    change = field.states - zero.states
    return float(change[up + 1] - change[low]) * GHZ_PER_CM - slope * B


def field_map(name: str, fields: tuple, parity=None) -> FieldMap:
    """One map cropped from the data; the noise is measured at 210-225 GHz, where no line is."""
    pol, axis = name.split("_")
    data = np.load(FOLDER / META["data_file"])
    B, f = data[f"B_{axis}"], data[f"f_{axis}"]
    keep = (B > fields[0] - 1e-6) & (B < fields[1] + 1e-6)
    T = data[f"T_{name}"].astype(float)[:, keep]
    empty = (f > 210) & (f < 225)
    smooth = np.polynomial.polynomial.polyfit(f[empty], T[empty], 3)
    noise = float(np.std(T[empty] - np.polynomial.polynomial.polyval(f[empty], smooth).T))
    low, high = MAPS[name][0]
    rows = (f > low) & (f < high)
    light = {"intensity": "md", "polarization": PARITY[parity or pol]} if axis == "c" else {}
    return FieldMap(f[rows], B[keep], T[rows], Transition(("4I9/2", 0), ("4F3/2", 0), **light),
                    name=name, unit="GHz", direction=(0, 0, 1) if axis == "c" else (0, 1, 0),
                    response="transmission", background=2, sigma=noise)


def fit_map(name: str, slope: float, fields=None, free_slope=True, parity=None):
    """Fit position, width and (with ``free_slope``) the field factor. Returns FitResult, map."""
    data = field_map(name, fields or MAPS[name][2][0], parity)
    field, position = MAPS[name][1]
    values = {"nu0": (position - slope * field) / GHZ_PER_CM, "gauss": 5 / GHZ_PER_CM, "scale": 1.0,
              "T": 0.04, "pumping": float(name.endswith("_c"))}
    free = [f"{name}.nu0", f"{name}.gauss"] + ([f"{name}.scale"] if free_slope else [])
    fit = InFieldFit(Hamiltonian(Ion("Nd3+"), "Cs"), data,
                     parameters() | {f"{name}.{n}": v for n, v in values.items()}, free=free)
    return fit.fit(method="lm"), data


def main():
    hamiltonian = Hamiltonian(Ion("Nd3+"), "Cs")
    predicted = prediction(hamiltonian.solve(parameters()))
    curved = nonlinear(hamiltonian, predicted["slopes"]["sigma_c"], 0.8)
    z1, printed = predicted["g"]["Z1"], META["g_values"]
    print(f"g of Z1 along a, b, c, 45 deg: {np.round(z1, 3)} {predicted['g45']:.3f}; printed: "
          f"{printed['Z1_calculated_a_b_c']} {printed['Z1_calculated_45deg_in_ab']}")
    ratios, rms = {}, {}
    print("map      calculated (GHz/T)  measured/calculated  range over field ranges  rms/noise")
    for name, (_, _, ranges) in MAPS.items():
        slope = predicted["slopes"][name]
        fits = [fit_map(name, slope, fields)[0] for fields in ranges]
        ratios[name] = [abs(r.values[f"{name}.scale"]) for r in fits]
        rms[name] = float(np.sqrt(fits[0].chi2 / fits[0].n_data))
        print(f"{name:8} {slope:18.2f} {ratios[name][0]:20.3f}  {min(ratios[name]):.3f} - "
              f"{max(ratios[name]):.3f}  {rms[name]:19.2f}")
    # g_c from the two B || c slopes, range by range
    s, p = (np.array(ratios[m]) * predicted["slopes"][m] * 2 / SLOPE for m in ("sigma_c", "pi_c"))
    g = {"Z1": (s + p) / 2, "R1": (s - p) / 2}
    print("g_c from the data (branches meeting at B = 0): " + ", ".join(
        f"{n} {v[0]:.2f} ({v.min():.2f} - {v.max():.2f}), calculated {predicted['g'][n][2]:.2f}"
        for n, v in g.items()))
    low, high = min(ratios["pi_b"]), max(ratios["pi_b"])
    print(f"Verdict: pi, B || b agrees (ratio {low:.2f}-{high:.2f}); along c the ratios depend on the "
          f"fields used, pi {min(ratios['pi_c']):.2f}-{max(ratios['pi_c']):.2f}.\n"
          "The upper sigma branch along c bends down by about 8 GHz at 0.8 T; the nonlinear Zeeman\n"
          f"effect of one ion gives {curved:+.2f} GHz. The paper suspects a changing exchange field, which "
          "this\npackage does not model.")
    return {"nonlinear": curved, "prediction": predicted, "ratios": ratios, "rms": rms, "g": g}


if __name__ == "__main__":
    main()
