"""Er3+ in YVO4: is the published crystal field the best one, and how well is it fixed?

Paper: J. A. Capobianco, P. Kabro, F. S. Ermeneux, R. Moncorge, M. Bettinelli and E. Cavalli,
Chem. Phys. 214, 329 (1997), 10.1016/S0301-0104(96)00318-7: five B^k_q (D2d) fitted to the levels
of 14 multiplets with the aqueous-ion free-ion parameters; printed rms 6.71 cm^-1. Table 3 lists
58 observed energies (the text says 59). The ground-state g values are not in the paper: they are
U. Ranon's EPR values, Phys. Lett. A 28, 228 (1968), as quoted by T. Xie et al., Phys. Rev. B
104, 054111 (2021).

We fit the same five parameters to the same 58 energies, with each multiplet's centre free, from
many random starts; leave each level out in turn; then ask whether the model can also give the
g values. The paper's G6/G7 labels are not used (they do not match our wavefunctions one to one).
"rms" of the published set is computed here, not copied: our J mixing differs a little from theirs.
No certificate: 364 states are too many for one.

    python examples/04_er_yvo4.py [--full] [--plot correlations.png]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from starkfield import Hamiltonian, Ion, LevelFit, PointGroup
from starkfield.fit.uncertainty import leave_one_out
from starkfield.freeion import racah_to_slater

DATA = Path(__file__).parent / "literature" / "er_yvo4_capobianco1997.json"


def main(plot=None, full=False):
    data = json.loads(DATA.read_text(encoding="utf-8"))
    free = racah_to_slater(data["free_ion"]["values"])
    published = data["parameters"]["values"]
    names = PointGroup("D2d").allowed_parameters()
    label = data["starkfield_labels"]
    levels = {label.get(m, m): [{"energy": row[0]} for row in rows]
              for m, rows in data["levels"].items()}
    fit = LevelFit("Er3+", levels, "D2d", free=names, fixed=free, offset="multiplet")

    def rms(values):
        return float(np.sqrt(np.mean(fit(values) ** 2)))

    def ground_g(scheme):
        tensor = scheme.g_tensor(0).G
        return float(np.sqrt(tensor[2, 2])), float(np.sqrt(tensor[0, 0]))

    near = fit.fit(method="lm", start=published)
    best = fit.fit(n_starts=400 if full else 50, seed=1)
    # minima within 1 % of the best rms: can the data tell them apart?
    close = [(float(np.sqrt(m.chi2 / best.n_data)), {n: m.params[n] for n in names})
             for m in best.minima if m.chi2 < 1.02 * best.chi2]
    loo = leave_one_out(best)

    measured = data["g_values"][0]
    with_g = {m: [dict(v) for v in rows] for m, rows in levels.items()}
    with_g["4I15/2"][0].update(g={"z": measured["g_par"], "x": measured["g_perp"]}, g_sigma=0.01)
    joint = LevelFit("Er3+", with_g, "D2d", free=names, fixed=free, offset="multiplet", sigma=6.9)
    tries = [joint.fit(method="lm", start={n: m.params[n] for n in names})
             for m in best.minima[:6]]
    tries += [joint.fit(n_starts=200, seed=0)] if full else []
    both = min(tries, key=lambda r: r.chi2)

    at_published = Hamiltonian(Ion("Er3+"), "D2d").solve({**free, **published})
    seen = [sum(v["energy"] is not None for v in rows) for rows in levels.values()]
    informative = sum(n for n in seen if n > 1)     # one level and a free centre says nothing
    out = {"informative": informative, "dof": informative - sum(n > 1 for n in seen) - len(names),
           "n_levels": best.n_data, "published_rms": rms(published), "near_rms": near.rms,
           "best_rms": best.rms, "best": {n: best.values[n] for n in names},
           "errors": {n: best.scaled_errors[n] for n in names}, "close": close,
           "loo_rms": loo.rms, "loo_spread": np.ptp(loo.values, axis=0),
           "g_published": ground_g(at_published), "g_best": ground_g(best.scheme()),
           "g_joint": ground_g(both.scheme()),
           "joint_level_rms": rms(both.values), "joint": {n: both.values[n] for n in names}}

    def row(values):
        return "  ".join(f"{values[n]:7.1f}" for n in names)

    print(f"{'':30}{'rms':>6}  " + "  ".join(f"{n:>7}" for n in names))
    print(f"{'published set, our rms':30}{out['published_rms']:6.2f}  {row(published)}")
    print(f"{'local fit from it':30}{near.rms:6.2f}  {row(near.values)}")
    for k, (value, params) in enumerate(close):
        print(f"{f'minimum {k + 1} of many starts':30}{value:6.2f}  {row(params)}")
    print(f"{'errors (scaled by sqrt(chi2/dof))':38}{row(out['errors'])}")
    print(f"{'levels and ground g':30}{out['joint_level_rms']:6.2f}  {row(both.values)}")
    print(f"{informative} informative levels, {out['dof']} degrees of freedom.")
    print(f"\nLeave one level out ({best.n_data} fits): rms of the prediction {loo.rms:.1f} cm^-1; "
          f"the rms of the fit is {best.rms:.2f}.")
    print(f"Ground g_par, g_perp: measured {measured['g_par']}, {measured['g_perp']}; published "
          f"set {out['g_published'][0]:.2f}, {out['g_published'][1]:.2f}; levels only "
          f"{out['g_best'][0]:.2f}, {out['g_best'][1]:.2f};\nwith g in the fit "
          f"{out['g_joint'][0]:.2f}, {out['g_joint'][1]:.2f}.")
    if plot:
        from starkfield.plot import plot_correlations
        plot_correlations(best).figure.savefig(plot, dpi=150)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--full", action="store_true", help="400 starts (minutes)")
    parser.add_argument("--plot", metavar="FILE")
    main(**vars(parser.parse_args()))
