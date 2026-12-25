"""KErSe2: a crystal field fitted to powder neutron spectra at 1.8, 15 and 100 K and the powder
susceptibility, from the authors' data files.

Paper: A. Scheie, V. O. Garlea, L. D. Sanjeewa, J. Xing and A. S. Sefat, Phys. Rev. B 101, 144432
(2020), 10.1103/PhysRevB.101.144432, read as arXiv:2001.03175v3. Er3+ on a D3d site, J = 15/2, six
Stevens parameters. The data are from the authors' PyCrystalField repository (GPL-3.0); see
literature/kerse2/SOURCES.md. The project file literature/kerse2/kerse2.json reads them through
three recipes, so the same fit runs from the command line:

    starkfield fit examples/literature/kerse2/kerse2.json
    starkfield report examples/literature/kerse2/kerse2.json --method lm

Nothing here is determined. Two published parameter sets describe these powder data about equally
well: the paper's Model 1 (easy plane, Table I) and Model 2 (easy axis, Table II, Appendix B). The
powder data prefer Model 2. The magnetisation of a single crystal, which is not fitted, favours
Model 1, the choice of the paper, by its anisotropy (H || ab above H || c); for H || ab at 5.4 T
Model 2 is closer. The model also misses the data by far more than their errors;
starkfield says so and enlarges the error bars, which still do not contain the error of the model.

The paper lets the level energies fall with temperature (Appendix B). starkfield has no such
parameter: the recipes multiply each energy axis by 1 + 2.17e-4 T (the authors' notebook has this
value for Model 1 and 2.03e-4 for Model 2). The factor was added after the first fit: without it the
fourth level misses the 0.05 meV that had been set beforehand as agreement, and a search without
start values and with all sigmas estimated then turns on single points of the cuts. The
susceptibility, measured at 1 T, is calculated in zero field: in a field each fit takes more than 10
times longer and the parameters come out the same.

    python examples/14_kerse2_neutron.py            # a few seconds
    python examples/14_kerse2_neutron.py --blind    # also searches without a start value, a few
                                                    # minutes on 4 cores
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from starkfield import Ion
from starkfield.constants import MEV, MU_B_SI, N_A
from starkfield.field import convert
from starkfield.fit.data import DataFit
from starkfield.io import parse_problem
from starkfield.magnetism import magnetization
from starkfield.readers import read

HERE = Path(__file__).parent / "literature" / "kerse2"
NAMES = ["B20", "B40", "B43", "B60", "B63", "B66"]
# Published numbers: Scheie et al., PRB 101, 144432 (2020), for KErSe2; parameters are Stevens, meV
# Table I, Model 1: (value, error)
TABLE_I = {"B20": (-2.773e-2, 0.33e-2), "B40": (-3.987e-4, 0.05e-4), "B43": (-1.416e-2, 0.02e-2),
           "B60": (3.152e-6, 0.02e-6), "B63": (-7.616e-6, 1.94e-6), "B66": (3.275e-5, 0.19e-5)}
# Table II, Model 2 (no errors printed)
TABLE_II = {"B20": 2.720e-2, "B40": -4.864e-4, "B43": 1.282e-2, "B60": 1.028e-6,
            "B63": 4.764e-5, "B66": 2.113e-5}
TABLE_IV = [0, 0.903, 3.491, 5.134, 5.538, 23.3, 25.2, 25.4]      # Table IV: levels, meV
REDUCED_CHI2 = (31.9, 29.8)                                       # Appendix B: Models 1 and 2
OBSERVED = [0.915, 3.504, 5.15, 5.56]                             # Sec. III: peaks at 1.8 K, meV
G_PRINTED = [6.0, 4.9]                                            # Sec. IV: g_perp, g_z, printed
#                                                                   as 2<J>, without g_J = 6/5
MOMENT_FILES = (("Hpara_2K.dc.dat", 0), ("Hperp_2K.dc.dat", 2))   # H || ab (x), H || c (z)
MASS_MG, MOLAR_MASS = 0.560, 364.30                               # Sec. II (mass); KErSe2
# factors from the package convention (cm^-1) to Stevens parameters in meV
TO_MEV = {n: convert({n: 1.0}, "starkfield", "stevens", ion=Ion("Er3+", basis="multiplet"),
                     unit_to="meV")[n] for n in NAMES}


def project(calibrated=True):
    """The project file; ``calibrated=False`` reads the energy axes as they were measured."""
    spec = json.loads((HERE / "kerse2.json").read_text(encoding="utf-8"))
    for entry in spec["data"]:
        if not calibrated and "calibration" in entry.get("set", {}):
            entry["set"]["calibration"] = 1.0
    return parse_problem(json.dumps(spec), HERE)


def measured_moment(file, field):
    """M (mu_B per Er) at ``field`` (tesla) from the MPMS file; its first rows are bad points."""
    table = read(HERE / file)
    H, M = (table.columns[c][4:] for c in ("Field", "Long Moment"))
    order = np.argsort(H)
    moles = MASS_MG * 1e-3 / MOLAR_MASS
    return float(np.interp(field * 1e4, H[order], M[order])) / moles / (N_A * MU_B_SI * 1e3)


def describe(result):
    """Parameters (Stevens meV), errors, levels (meV) and g (x, z) of a fit."""
    scheme = result.scheme()
    G = scheme.g_tensor(0).G
    curve = result.curves()["chi"]
    return {
        "values": {n: TO_MEV[n] * result.values[n] for n in NAMES},
        # enlarged for the misfit of the model, and from the sigmas alone
        "errors": {n: abs(TO_MEV[n]) * result.errors[n] for n in NAMES},
        "unscaled": {n: abs(TO_MEV[n]) * result.unscaled_errors[n] for n in NAMES},
        "levels": (scheme.energies - scheme.energies[0]) / MEV,
        "g": np.sqrt([G[0, 0], G[2, 2]]), "chi2": result.chi2, "dof": result.dof,
        "neutron_chi2": sum(float(c) for n, (c, _) in result.sets.items() if n != "chi"),
        # the cuts alone: their points less the 21 parameters (the susceptibility takes none)
        "cuts_reduced": sum(float(c) for n, (c, _) in result.sets.items() if n != "chi")
        / (result.dof - result.sets["chi"][1]),
        "chi_rms": np.sqrt(np.mean((curve["calculated"] / curve["observed"] - 1) ** 2)),
        "misfit": list(result.misfit)}


def pulls(found):
    """(fit - Table I) in units of the two errors together. The signs of B43 and of B63 depend on
    the choice of axes; only their product means something, so magnitudes are compared."""
    out = {}
    for name, (value, error) in TABLE_I.items():
        ours = found["values"][name]
        if name in ("B43", "B63"):
            ours, value = abs(ours), abs(value)
        out[name] = (ours - value) / np.hypot(found["errors"][name], error)
    return out


def search(seed=0):
    """A fit without start values, from all four data sets."""
    problem = project()
    fit = DataFit(problem.hamiltonian, problem.data_sets(), free=list(problem.free))
    return fit.fit(seed=seed, workers=min(4, os.cpu_count() or 1))


def main(blind=False):
    out = {}
    # control: the authors' parameters through our model
    scheme = project().solve()
    G = scheme.g_tensor(0).G
    out["authors_levels"] = (scheme.energies - scheme.energies[0]) / MEV
    out["authors_g"] = np.sqrt([G[0, 0], G[2, 2]])
    print("Levels (meV) from Table I:", np.round(out["authors_levels"], 3))
    print("Table IV of the paper:    ", TABLE_IV)
    print(f"g_perp, g_z from Table I: {np.round(out['authors_g'], 2)}; printed {G_PRINTED}; "
          f"printed times 6/5: {np.round(np.multiply(G_PRINTED, 1.2), 1)}")

    second = convert(TABLE_II, "stevens", "starkfield", ion=Ion("Er3+", basis="multiplet"),
                     unit_from="meV")
    for label, calibrated, start in (("model1", True, None), ("model1_raw", False, None),
                                     ("model2", True, second)):
        problem = project(calibrated)
        result = problem.data_fit().fit("lm", start=start or problem.start())
        out[label] = describe(result)
        if label == "model1":
            print("\nWhat starkfield says of the fit from Table I:\n" + result.state_text)

    for label, title, paper in (("model1", "Model 1 (easy plane), Table I", TABLE_I),
                                ("model2", "Model 2 (easy axis), Table II", TABLE_II)):
        found = out[label]
        print(f"\n{title}: chi2 = {found['chi2']:.0f}; cuts alone, chi2 per degree of freedom "
              f"{found['cuts_reduced']:.1f}")
        print("  Stevens meV; error: enlarged for the misfit of "
              f"{', '.join(found['misfit'])} (unscaled: from the sigmas alone)")
        for name in NAMES:
            value = paper[name][0] if paper is TABLE_I else paper[name]
            print(f"  {name}: {found['values'][name]:11.4g} +- {found['errors'][name]:.2g} "
                  f"(unscaled {found['unscaled'][name]:.2g})   paper {value:11.4g}")
        print("  levels (meV):", np.round(found["levels"], 3))
        print("  g_perp, g_z:", np.round(found["g"], 2))
        print(f"  susceptibility, rms of calculated / measured - 1: {found['chi_rms']:.3f}")
    print("\n(fit - Table I) / both errors:",
          {n: round(float(v), 2) for n, v in pulls(out["model1"]).items()})

    print("\nObserved minus fitted levels at 1.8 K (meV), Model 1:")
    for label, title in (("model1", "with the temperature factor"),
                         ("model1_raw", "energy axes as measured    ")):
        found = out[label]
        print(f"  {title}: {np.round(OBSERVED - found['levels'][1:5], 3)}, "
              f"cuts chi2/dof = {found['cuts_reduced']:.1f}")

    out["ratio"] = out["model2"]["neutron_chi2"] / out["model1"]["neutron_chi2"]
    paper = REDUCED_CHI2[1] / REDUCED_CHI2[0]
    print(f"\nNeutron chi2, Model 2 / Model 1: {out['ratio']:.2f} (paper, reduced chi2: "
          f"{REDUCED_CHI2[1]} / {REDUCED_CHI2[0]} = {paper:.2f})")

    print("\nMagnetisation at 2 K (mu_B per Er), not fitted:")
    problem = project()
    for key, field in (("moment", 1.0), ("moment_top", 5.4)):
        out[key] = {}
        for file, axis in MOMENT_FILES:
            B = np.zeros(3)
            B[axis] = field
            row = [measured_moment(file, field)]
            for m in ("model1", "model2"):
                params = problem.params() | {n: out[m]["values"][n] / TO_MEV[n] for n in NAMES}
                row.append(float(magnetization(problem.hamiltonian, params, 2.0, B)[axis]))
            out[key]["xyz"[axis]] = row
            print(f"  H || {'ab' if axis == 0 else 'c '} at {field} T: measured {row[0]:.2f}, "
                  f"model 1 {row[1]:.2f}, model 2 {row[2]:.2f}")

    print("\nNothing here is determined: both models describe the powder data about equally well.\n"
          "The powder data prefer Model 2. The magnetisation, not fitted, favours Model 1 by its "
          "anisotropy;\nfor H || ab at 5.4 T Model 2 is closer.")

    if blind:
        result = search()
        out["blind"] = result
        print(f"\nWithout a start value: {result.state_text}")
        for s in result.solutions:
            print(f"  chi2 {s['chi2']:.0f}: B20 {s['params']['B20'] * TO_MEV['B20']:.4g} meV, "
                  f"|g| (x, y, z) {np.round(s['g'], 2)}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--blind", action="store_true")
    main(parser.parse_args().blind)
