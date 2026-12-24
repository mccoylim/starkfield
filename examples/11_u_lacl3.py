"""U3+ (5f3) in LaCl3: do we get Carnall's levels from Carnall's parameters, and is his fit the best?

Paper: W. T. Carnall, report ANL-89/39 (1989), 10.2172/7017566, the report version of J. Chem.
Phys. 96, 8713 (1992): free-ion and D3h crystal-field parameters fitted to 82 levels (Table 3),
with observed and calculated levels up to 25800 cm^-1 (Appendix I). The measured g values of the
ground doublet are not in the report; they are taken from the tables of I. Ursu and V. Lupei, Bull.
Magn. Reson. 6, 162 (1984), p. 221, which quote C. A. Hutchison et al., Phys. Rev. 102, 292 (1956)
and B. Bleaney et al., Proc. Phys. Soc. B 69, 1167 (1956).

We (1) compute all 364 states from the printed parameters and compare with the printed calculated
levels, which decides which magnetic operators the report used; (2) compare both with experiment;
(3) refit, keeping the report's assignment of every level and freeing first the four B^k_q and then
everything the report freed; (4) predict the g values.

    python examples/11_u_lacl3.py
"""
import json
from pathlib import Path

import numpy as np

from starkfield import Hamiltonian, Ion
from starkfield.fit.general import fit

DATA = Path(__file__).parent / "literature" / "u_lacl3_carnall1989.json"
# crystal quantum number mu -> irrep of D3h for an odd number of f electrons
IRREP = {"1/2": "E5/2", "3/2": "E3/2", "5/2": "E1/2"}
CF = ["B20", "B40", "B60", "B66"]
# the 17 parameters that the report varied; P4 and P6 follow P2 (footnote b of its Table 3)
VARIED = ["F2", "F4", "F6", "zeta", "alpha", "beta", "gamma", "T2", "T3", "T4", "T6", "T7",
          "P2_cw", *CF]
TIED = {"P4_cw": 0.5, "P6_cw": 0.1}
MAGNETIC = ("M0", "M2", "M4", "P2", "P4", "P6")


def old_operators(printed):
    """The printed values under the names of the old Crosswhite tables (M0_cw ... P6_cw)."""
    return {f"{n}_cw" if n in MAGNETIC else n: v for n, v in printed.items()}


def read():
    """The data file, and per printed row: irrep, observed (nan if not) and calculated energy."""
    data = json.loads(DATA.read_text(encoding="utf-8"))
    irreps = np.array([IRREP[row[2]] for rows in data["levels"].values() for row in rows])
    observed = np.array([np.nan if row[0] is None else row[0]
                         for rows in data["levels"].values() for row in rows])
    printed = np.array([x for name in data["levels"] for x in data["published_calculated"][name]],
                       float)
    return data, irreps, observed, printed


def positions(irreps, printed):
    """Position of every row among the levels of its irrep, counted by the printed energy."""
    out = np.empty(len(printed), int)
    for name in set(irreps):
        mine = np.flatnonzero(irreps == name)
        out[mine[np.argsort(printed[mine], kind="stable")]] = np.arange(len(mine))
    return out


class Assigned:
    """Residual of the observed levels with the report's assignment and one fitted common shift."""

    n_offsets = 1

    def __init__(self, hamiltonian, base, names, irreps, position, observed):
        self.hamiltonian, self.base, self.names = hamiltonian, base, names
        seen = ~np.isnan(observed)
        self.rows = list(zip(irreps[seen], position[seen]))
        self.all_rows = list(zip(irreps, position))
        self.observed = observed[seen]

    def params(self, x):
        out = {**self.base, **x}
        if "P2_cw" in x:
            out |= {n: ratio * x["P2_cw"] for n, ratio in TIED.items()}
        return out

    def indices(self, scheme, rows):
        """Index in the level scheme of each (irrep, position)."""
        labels = np.array(scheme.irreps)
        where = {name: np.flatnonzero(labels == name) for name in IRREP.values()}
        return np.array([where[name][k] for name, k in rows])

    def levels(self, x):
        """Calculated energies of every row of the table."""
        scheme = self.hamiltonian.solve(self.params(x), vectors=False)
        return scheme.energies[self.indices(scheme, self.all_rows)]

    def __call__(self, x):
        scheme = self.hamiltonian.solve(self.params(x), vectors=False)
        d = scheme.energies[self.indices(scheme, self.rows)] - self.observed
        return d - d.mean()

    def jacobian(self, x):
        full = self.params(x)
        ties = [n for n in TIED if "P2_cw" in self.names]
        slopes = self.hamiltonian.jacobian(full, [*self.names, *ties])
        for k, name in enumerate(ties):
            slopes[:, self.names.index("P2_cw")] += TIED[name] * slopes[:, len(self.names) + k]
        scheme = self.hamiltonian.solve(full, vectors=False)
        d = slopes[self.indices(scheme, self.rows), :len(self.names)]
        return d - d.mean(axis=0)


def shifted(calculated, target):
    """calculated - target after the best common shift."""
    d = calculated - target
    return d - d.mean()


def rms(d):
    return float(np.sqrt(np.mean(np.square(d))))


def main():
    data, irreps, observed, printed = read()
    seen = ~np.isnan(observed)
    position = positions(irreps, printed)
    plain = {**data["free_ion"]["values"], **data["parameters"]["values"]}
    theirs = old_operators(plain)
    hamiltonian = Hamiltonian(Ion("U3+"), "D3h")
    model = Assigned(hamiltonian, theirs, CF, irreps, position, observed)

    # 1. printed parameters against printed calculated levels, with alternatives
    def against_printed(params):
        model.base = params
        return shifted(model.levels({}), printed)

    checks = {"old operators (cw)": theirs,
              "correct operators": plain,
              "cw, B66 reversed": {**theirs, "B66": -theirs["B66"]},
              "cw, T4 = 88": {**theirs, "T4": 88.0}}
    differences = {name: against_printed(p) for name, p in checks.items()}
    model.base = theirs
    d = differences["old operators (cw)"]
    misprints = [(int(printed[i]), round(float(printed[i] + d[i]), 1))
                 for i in np.flatnonzero(np.abs(d) > 2)]

    # 2. against experiment
    printed_residual = shifted(printed[seen], observed[seen])
    ours_residual = model({})

    # 3. refits with the report's assignment
    start = {n: theirs[n] for n in CF}
    four = fit(model, CF, start, jac=model.jacobian)
    rng = np.random.default_rng(0)                  # other starts, to look for another minimum
    others = [fit(model, CF, {n: float(rng.uniform(-2000, 2000)) for n in CF},
                  jac=model.jacobian) for _ in range(8)]
    lowest = min(other.chi2 for other in others)
    whole = Assigned(hamiltonian, theirs, VARIED, irreps, position, observed)
    every = fit(whole, VARIED, {n: theirs[n] for n in VARIED}, jac=whole.jacobian)

    # 4. g values of the ground doublet
    def ground_g(params):
        tensor = hamiltonian.solve(params).g_tensor(0).G
        return float(np.sqrt(tensor[2, 2])), float(np.sqrt(tensor[0, 0]))

    n = int(seen.sum())
    printed_ec = np.array([x for name in data["levels"]
                           for x in data["published_difference"][name] if x is not None], float)
    out = {
        "rows": len(printed), "observed": n,
        "printed_rms": {name: rms(v) for name, v in differences.items()},
        "beyond_2": int(np.sum(np.abs(d) > 2)), "misprints": misprints,
        "theirs_rms": rms(printed_residual), "ours_rms": rms(ours_residual),
        "sigma_17": float(np.sqrt(printed_ec @ printed_ec / (n - 17))),
        "four_rms": rms(model(four.values)), "four": four.values, "four_errors": four.scaled_errors,
        "four_dof": four.dof, "lowest_other": float(np.sqrt(lowest / n)),
        "every_rms": rms(whole(every.values)), "every": every.values,
        "every_errors": every.scaled_errors, "every_dof": every.dof,
        "g_theirs": ground_g(theirs), "g_four": ground_g(model.params(four.values)),
        "g_every": ground_g(whole.params(every.values)),
        "g_scaled": {f: ground_g({**theirs, "B66": f * theirs["B66"]}) for f in (0.8, 0.6)},
        "g_measured": (data["g_values"][0]["g_par"], data["g_values"][0]["g_perp"])}

    print(f"{out['rows']} printed levels, {n} observed. Printed parameters against printed "
          "calculated levels (rms, cm^-1):")
    for name, value in out["printed_rms"].items():
        print(f"    {name:22}{value:7.2f}")
    print(f"    with cw, {out['beyond_2']} levels differ by more than 2 cm^-1 (printed, ours): "
          f"{out['misprints']}")
    print(f"\nAgainst experiment, rms over {n} levels: report's calculated column "
          f"{out['theirs_rms']:.2f}, our levels from its parameters {out['ours_rms']:.2f}.")
    print("\nRefits with the report's assignment, one common shift:")
    print(f"    {'':30}{'rms':>7}{'dof':>5}" + "".join(f"{name:>8}" for name in CF))
    for label, value, dof, values in (
            ("printed parameters", out["ours_rms"], "-", theirs),
            ("four B^k_q refitted", out["four_rms"], four.dof, four.values),
            ("all 17 of the report refitted", out["every_rms"], every.dof, every.values)):
        print(f"    {label:30}{value:7.2f}{dof:>5}"
              + "".join(f"{values[k]:8.0f}" for k in CF))
    print("    errors of the four (scaled by sqrt(chi2/dof)): "
          + ", ".join(f"{four.scaled_errors[k]:.0f}" for k in CF)
          + f"; eight random starts reach no lower than rms {out['lowest_other']:.2f}")
    print(f"\nGround doublet |g_par|, |g_perp|: measured {out['g_measured'][0]}, "
          f"{out['g_measured'][1]}; printed parameters {out['g_theirs'][0]:.2f}, "
          f"{out['g_theirs'][1]:.2f}; four refitted {out['g_four'][0]:.2f}, "
          f"{out['g_four'][1]:.2f}; all refitted {out['g_every'][0]:.2f}, "
          f"{out['g_every'][1]:.2f}.")
    print("B66 alone scaled by 0.8, 0.6: " + "; ".join(
        f"{par:.2f}, {perp:.2f}" for par, perp in out["g_scaled"].values())
        + ". No one value gives both.")
    return out


if __name__ == "__main__":
    main()
