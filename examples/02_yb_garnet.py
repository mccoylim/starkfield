"""Yb3+ in Y3Al5O12: what do seven energy levels say about a D2 crystal field?

Paper: R. A. Buchanan, K. A. Wickersheim, J. J. Pearson and G. F. Herrmann, Phys. Rev. 159, 245
(1967), 10.1103/PhysRev.159.245: the seven levels of 4f13 in the garnet. The abstract of the
companion paper (J. J. Pearson et al., Phys. Rev. 159, 251) states ten-parameter fits of energies
and g values; its tables were not read, so no parameters are compared here. The g values are older
EPR results quoted from T. Boettger et al., Phys. Rev. B 94, 045134 (2016); their error 0.05 is
our assumption.

D2 allows nine B^k_q, and zeta makes ten unknowns; seven levels are six differences. We fit the
levels alone from random starts, then with the three g values, and ask which predictions stay open.
No certificate: ten parameters are too many for one. --full uses 100 starts instead of 12 and also
moves the g values by their error to see which predictions follow (8 local refits from the best
fit, so the spreads found are lower bounds).

    python examples/02_yb_garnet.py [--full] [--plot levels.png]
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from starkfield import LevelFit, PointGroup

DATA = Path(__file__).parent / "literature" / "yb_yag_buchanan1967.json"
G_SIGMA = 0.05  # assumed error of the g values


def doublets(result):
    """Sorted |g| of the ground doublet, the next one and the lowest doublet of 2F5/2."""
    scheme = result.scheme()
    return np.array([np.sort(scheme.g_tensor(i).values) for i in (0, 1, 4)])


def row(values):
    return "  ".join(f"{v:.2f}" for v in values)


def span(low, high):
    return "  ".join(f"{a:.2f}-{b:.2f}" for a, b in zip(low, high))


def main(plot=None, full=False):
    data = json.loads(DATA.read_text(encoding="utf-8"))
    measured = np.sort(data["g_values"][0]["principal"])
    free = ["zeta", *PointGroup("D2").allowed_parameters()]

    def model(g=None):
        levels = {m: [{"energy": e, "sigma": s} for e, s, _ in rows]
                  for m, rows in data["levels"].items()}
        if g is not None:
            levels["2F7/2"][0].update(g=list(g), g_sigma=G_SIGMA)
        return LevelFit("Yb3+", levels, "D2", free=free, bounds={"zeta": (2700, 3100)})

    # the same random starting points for both: levels only first, then add the g values
    rng = np.random.default_rng(1)
    levels_only, with_g = model(), model(measured)
    starts = 100 if full else 12
    alone, joint = [], []
    for _ in range(starts):
        start = {"zeta": 2900.0} | {n: rng.uniform(-800, 800) for n in free[1:]}
        first = levels_only.fit(method="lm", start=start)
        alone.append(first)
        joint.append(with_g.fit(method="lm", start=first.values))
    exact = [r for r in alone if r.chi2 < 1e-6]
    ground = np.array([doublets(r)[0] for r in exact])
    best = min(joint, key=lambda r: r.chi2)
    family = [r for r in joint if r.chi2 < best.chi2 + 0.01]
    # D2 allows six axis choices with identical levels: are the best fits only those?
    copies = [best.values, *best.equivalents]
    one_set = all(any(max(abs(r.values[n] - c[n]) for n in free) < 1 for c in copies)
                  for r in family)
    g_fit, g_next, g_upper = doublets(best)
    out = {"exact": len(exact), "starts": starts, "hits": len(family), "one_set": one_set,
           "open_levels": len(exact[0].identifiability.undetermined),
           "open_with_g": len(best.identifiability.undetermined), "chi2_with_g": best.chi2,
           "g_low": ground.min(axis=0), "g_high": ground.max(axis=0),
           "g_fit": g_fit, "g_next": g_next, "g_upper": g_upper}

    print(f"""Levels alone: {len(exact)} of {starts} local fits reproduce all seven levels.
{out['open_levels']} combinations of the ten parameters do not change any level (to first order).

With the three g values (9 data, 10 unknowns): best chi2 = {best.chi2:.3f}, found from {len(family)}
of {starts} starts (best found, not certified). One set up to the choice of axes: {one_set}.
No start reaches the measured g values exactly, and at the best one the Jacobian still has
{out['open_with_g']} flat directions, so there are no error bars.

                                 measured            ours
ground |g|, levels alone         {row(measured)}    {span(out['g_low'], out['g_high'])}
ground |g|, fitted with g        {row(measured)}    {row(g_fit)}
second 2F7/2 doublet |g|         not measured here   {row(g_next)}
lowest 2F5/2 doublet |g|         not measured here   {row(g_upper)}""")

    if full:  # move every g value up or down by its error (8 sign choices) and refit
        moved, chi2 = [], []
        for signs in itertools.product((-1, 1), repeat=3):
            shifted = model(measured + G_SIGMA * np.array(signs))
            r = shifted.fit(method="lm", start=best.values)
            moved.append(doublets(r))
            chi2.append(r.chi2)
        low, high = np.min(moved, axis=0), np.max(moved, axis=0)
        out.update(next_low=low[1], next_high=high[1], upper_low=low[2], upper_high=high[2])
        print(f"""
Each g datum moved by +-{G_SIGMA}, one local refit from the best fit for each of the 8 sign
choices, so these spreads are lower bounds (largest chi2 {max(chi2):.1f}):
second 2F7/2 doublet |g|         {span(low[1], high[1])}
lowest 2F5/2 doublet |g|         {span(low[2], high[2])}""")
    if plot:
        from starkfield.plot import plot_levels
        ax = plot_levels(best.scheme(), multiplets=["2F7/2"],
                         observed={"2F7/2": [r[0] for r in data["levels"]["2F7/2"]]})
        ax.figure.savefig(plot, dpi=150)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--full", action="store_true", help="100 starts and g shifts (minutes)")
    parser.add_argument("--plot", metavar="FILE")
    main(**vars(parser.parse_args()))
