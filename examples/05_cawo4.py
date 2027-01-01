"""Nd3+ and Er3+ in CaWO4: did the 1971 fits find the best crystal field of their model?

Paper: J. G. Gualtieri and G. P. de Lhery, J. Chem. Phys. 55, 1541 (1971), 10.1063/1.1676277,
Tables I-IV: five B^k_q (B20, B40, B44, B60, B64) fitted to the splittings of a few multiplets,
each with its own centre, in intermediate coupling without J mixing (Nd set B, levels only; Er
set D).

Set D, as starkfield computes it, does not give the observed ground doublet of Er3+: the doublet
with M = +-3/2 mod 4 lies 11.5 cm^-1 above its lowest one.

We rebuild that model from starkfield's LaF3 free-ion states, block by block of S4, and certify the
global minimum for the printed representations. Then we refit the same data with the same five
parameters and J mixing, and leave each level out in turn. For Er the rebuilt model is not theirs:
their wavefunctions are not printed, and their own set fits it worse than they report.

    python examples/05_cawo4.py
"""
import json
from pathlib import Path

import numpy as np

from starkfield import Hamiltonian, Ion, LevelFit, free_ion
from starkfield.fit.certify import LevelProblem, certify
from starkfield.fit.uncertainty import leave_one_out
from starkfield.magnetism import zeeman_operators

DATA = Path(__file__).parent / "literature"
NAMES = ["B20", "B40", "B44", "B60", "B64"]
# the paper's G7 holds the states |+-1/2>, |-+7/2>, |+-9/2> (M = 1/2 mod 4), G6 the others
M_MOD_4 = {"G7": 0.5, "G6": 2.5}
IRREP = {"G7": "1E3/2+2E3/2", "G6": "1E1/2+2E1/2"}   # the same two in starkfield's names


def no_j_mixing(ion, levels):
    """One LevelProblem per multiplet: B^k_q inside its intermediate-coupled free-ion states."""
    free = Hamiltonian(ion, "S4").solve(free_ion(ion.name))
    full = Hamiltonian(ion, "S4")
    operators = [full.matrix({n: 1.0}, csr=True) for n in NAMES]
    mu_z = zeeman_operators(ion, 1.0)[2]
    problems = []
    for name, rows in levels.items():
        u = np.hstack([free.states_of(i) for i in free.multiplet(name).indices])
        moment, v = np.linalg.eigh(u.conj().T @ (mu_z @ u))        # proportional to J_z
        j = (u.shape[1] - 1) / 2
        m = np.round(2 * j * moment / moment.max()) / 2
        states = u @ v
        blocks = []
        for target in M_MOD_4.values():                            # one state per Kramers pair
            b = states[:, np.isclose((m - target) % 4, 0)]
            derivatives = np.array([b.conj().T @ (op @ b) for op in operators])
            blocks.append((np.zeros(derivatives.shape[1:]), derivatives))
        energies = [np.nan if row[0] is None else row[0] for row in rows]
        which = [list(M_MOD_4).index(row[2]) for row in rows]
        problems.append(LevelProblem(blocks, energies, irreps=which, offset="free"))
    return problems


def chi2_of(problems, params):
    """Sum of squares of a parameter set in that model, with the best centre of each multiplet."""
    total = 0.0
    for p in problems:
        calc = [np.linalg.eigvalsh(np.tensordot([params[n] for n in NAMES], b.h, 1))
                for b in p.blocks]
        diff = np.array([calc[b][k] for b, k in zip(p.irreps, p.positions)]) - p.energies
        total += float(np.sum((diff - diff.mean()) ** 2))
    return total


def main():
    out = {}
    for key, name, skip in (("nd", "Nd3+", {"4F3/2"}), ("er", "Er3+", {"4I15/2"})):
        data = json.loads((DATA / f"{key}_cawo4_gualtieri1971.json").read_text(encoding="utf-8"))
        published = (data["parameter_sets"]["B"] if key == "nd" else data["parameters"])["values"]
        levels = {m: rows for m, rows in data["levels"].items() if m not in skip}
        problems = no_j_mixing(Ion(name), levels)
        seen = [sum(not np.isnan(e) for e in p.energies) for p in problems]
        n, informative = sum(seen), sum(k for k in seen if k > 1)
        proof = certify(problems, (-2500, 2500), names=NAMES, near=0.02)

        observed = {m: [{"energy": r[0], "irrep": IRREP[r[2]]} for r in rows]
                    for m, rows in levels.items()}
        fit = LevelFit(name, observed, "S4", free=NAMES, fixed=free_ion(name), offset="multiplet")
        mixed = fit.fit(n_starts=30, seed=0)
        loo = leave_one_out(mixed)
        close = [{k: m.params[k] for k in NAMES} for m in mixed.minima
                 if m.chi2 < 1.02 * mixed.chi2]
        theirs = np.sqrt(chi2_of(problems, published) / n)
        regions = None if proof.regions is None else len(proof.regions)    # None: not finished
        out[key] = r = {
            "n": n, "informative": informative, "published": published, "published_rms": theirs,
            "dof": informative - sum(k > 1 for k in seen) - len(NAMES),
            "certified_rms": np.sqrt(proof.chi2 / n), "certified": dict(zip(NAMES, proof.x)),
            "finished": proof.finished, "covers_all": proof.covers_all, "gap": proof.gap,
            "regions": regions,
            "mixed_rms": mixed.rms, "mixed": {k: mixed.values[k] for k in NAMES},
            "errors": {k: mixed.scaled_errors[k] for k in NAMES}, "close": close,
            "loo_rms": loo.rms}

        def row(values):
            return "  ".join(f"{values[k]:7.0f}" for k in NAMES)

        print(f"\n{name} in CaWO4, {n} levels ({r['dof']} degrees of freedom), rms in cm^-1")
        print(f"{'':36}{'rms':>6}  " + "  ".join(f"{k:>7}" for k in NAMES))
        print(f"{'published set, no J mixing':36}{r['published_rms']:6.2f}  {row(published)}")
        best = "certified minimum" if proof.finished else "uncertified best"
        print(f"{best + ', no J mixing':36}{r['certified_rms']:6.2f}  "
              f"{row(r['certified'])}")
        print(f"{'refit with J mixing':36}{r['mixed_rms']:6.2f}  {row(r['mixed'])}")
        print(f"{'  errors (scaled by sqrt(chi2/dof))':44}{row(r['errors'])}")
        print(f"Certificate, search box |B^k_q| <= 2500 cm^-1: finished {proof.finished}, "
              f"covers all parameter values {proof.covers_all},\ngap in chi2 {proof.gap:.3g}, "
              f"regions within 2 %: {'not listed' if regions is None else regions} "
              "(not counting -B44, -B64, which give the same levels).")
        print(f"J-mixed refit: minima within 1 % in rms: {len(close)}; leave-one-out rms "
              f"{loo.rms:.1f}.")
        for other in close[1:]:
            print(f"{'  another such minimum':44}{row(other)}")
    return out


if __name__ == "__main__":
    main()
