"""Yb3+ in CaF2 under uniaxial stress: two measured g shifts against point charges.

Data: Calvo, Oseroff, Fainstein, Passeggi and Tovar, Phys. Rev. B 9, 4888 (1974), Table I. The
Gamma7 ground doublet of the cubic centre is isotropic; a compression P along [110] gives
dg/g = A sin^2(theta) + B (field in the (110) plane, theta from [001]). B is the response to the
tetragonal strain alone and 2A/3 + B to the trigonal strain alone.

Model: the 2F7/2 multiplet; eight F- point charges at a sqrt(3)/4 that follow the strain of the
crystal; the cubic field only fixes the measured Gamma8 - Gamma7 splitting (604 cm^-1). Nothing
is fitted. The paper applies factors for further neighbour shells; we do not.

    python examples/13_yb_caf2_stress.py
"""
import json
from math import sqrt
from pathlib import Path

import numpy as np
from scipy.constants import g as GRAVITY

from starkfield import Hamiltonian, Ion
from starkfield.environment import Environment, reference_shape
from starkfield.magnetism import g_tensor, zeeman_operators
from starkfield.response import g_response, strain_coupling, strain_field, strain_from_stress

DATA = Path(__file__).parent / "literature" / "yb_caf2_calvo1974.json"
KG_CM2 = GRAVITY * 1e4 / 1e9                       # 1 kg/cm^2 in GPa


def compliance(s11, s12, s44):
    """Cubic compliance matrix (Voigt) in 1/GPa from values in 1e-12 / Pa."""
    out = np.zeros((6, 6))
    out[:3, :3] = s12
    np.fill_diagonal(out[:3, :3], s11)
    out[3:, 3:] = s44 * np.eye(3)
    return out * 1e-3


def cubic_scheme(splitting):
    """2F7/2 in a cubic field with the Gamma7 doublet ``splitting`` cm^-1 below Gamma8."""
    h = Hamiltonian(Ion("Yb3+", basis="multiplet", multiplet="2F7/2"), "Oh")
    trial = h.solve({"B40": -1000.0})
    gap = trial.energies[1] - trial.energies[0]
    return h.solve({"B40": -1000.0 * splitting / gap})


def coefficients(scheme, env, S, **options):
    """(2A/3 + B, B) in 1e-6 per kg/cm^2 of compression along [110]."""
    n = np.array([1.0, 1.0, 0.0]) / sqrt(2)
    strain = strain_from_stress(-KG_CM2 * np.outer(n, n), S)
    V = strain_field(strain_coupling(env, **options), strain)
    change = g_response(scheme, V, 0)
    zeeman = [scheme.states_of(0).conj().T @ (op @ scheme.states_of(0))
              for op in zeeman_operators(scheme.ion)]
    g = g_tensor(zeeman).along([0, 0, 1])

    def shift(direction):
        d = np.asarray(direction) / np.linalg.norm(direction)
        return 1e6 * d @ change @ d / (2 * g**2)

    b, a_plus_b = shift([0, 0, 1]), shift([1, -1, 0])
    return np.array([(2 * a_plus_b + b) / 3, b])


def verdicts(calculated, measured, ratio_error):
    """(signs agree for all rows of ``calculated``, ratio of the first row agrees within the
    error). The rows are (2A/3 + B, B)."""
    signs = bool(np.all(np.sign(calculated) == np.sign(measured)))
    x, y = calculated[0]
    return signs, bool(abs(x / y - measured[0] / measured[1]) < ratio_error)


def main():
    data = json.loads(DATA.read_text(encoding="utf-8"))
    shifts, crystal = data["stress_shifts"], data["crystal"]
    env = Environment(reference_shape("cube") * crystal["lattice_constant_angstrom"] / 4,
                      -1.0, ion="Yb3+")
    scheme = cubic_scheme(shifts["splitting_gamma7_gamma8_cm"])
    S = compliance(**crystal["compliance_1e-12_per_Pa"])
    measured = np.array([shifts["measured_1e6"][n][0] for n in ("2A/3+B", "B")])
    errors = np.array([shifts["measured_1e6"][n][1] for n in ("2A/3+B", "B")])
    ratio = measured[0] / measured[1]
    out = {"measured": measured, "ratio_measured": ratio,
           "ratio_error": abs(ratio) * np.linalg.norm(errors / measured),
           "bare": coefficients(scheme, env, S, shielding=False),
           "shielded": coefficients(scheme, env, S),
           "rank2": coefficients(scheme, env, S, shielding=False, k=(2,)),
           "published": np.array([shifts["published_point_charges_1e6"][n]["total"]
                                  for n in ("2A/3+B", "B")])}

    print(f"{'1e-6 per kg/cm^2':28}{'2A/3+B':>8}{'B':>8}{'ratio':>8}")
    print(f"{'measured':28}{measured[0]:8.2f}{measured[1]:8.2f}{ratio:8.2f} +- "
          f"{out['ratio_error']:.2f}")
    for name, label in (("bare", "point charges"), ("shielded", "with Sternheimer shielding"),
                        ("rank2", "rank 2 alone, unshielded"), ("published", "paper, as printed")):
        x, y = out[name]
        print(f"{label:28}{x:8.2f}{y:8.2f}{x / y:8.2f}")
    print(f"{'paper, shear strain halved':28}{out['published'][0] / 2:8.2f}")
    out["signs"], out["ratio_agrees"] = verdicts(np.array([out["bare"], out["shielded"]]),
                                                 measured, out["ratio_error"])
    size = np.r_[out["bare"], out["shielded"]] / np.r_[measured, measured]
    print(f"\nVerdict: signs {'agree' if out['signs'] else 'DISAGREE'}; ratio "
          f"{'agrees' if out['ratio_agrees'] else 'DISAGREES'} within the error if the ligands "
          f"follow the crystal\n(internal strain not modelled); calculated / measured sizes "
          f"{size.min():.1f} to {size.max():.1f} (no parameter fitted).")
    return out


if __name__ == "__main__":
    main()
