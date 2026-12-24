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
asks what the data allow for the g values of the two doublets that were not measured: the smallest
and the largest value of each among all parameters in the bounds with chi2 <= best chi2 + 1, which
is the usual 68 % interval of one quantity if the stated errors are right. The ends are searched
for (1800 local searches) and are not certified.

    python examples/02_yb_garnet.py [--full] [--plot levels.png]
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from starkfield import LevelFit, PointGroup
from starkfield.magnetism import zeeman_operators

DATA = Path(__file__).parent / "literature" / "yb_yag_buchanan1967.json"
G_SIGMA = 0.05  # assumed error of the g values
DOUBLETS = (0, 1, 4)  # the ground doublet, the next one and the lowest doublet of 2F5/2
ROUNDS = 150  # of g_ranges: 1800 local searches


def doublets(result):
    """Sorted |g| of the ground doublet, the next one and the lowest doublet of 2F5/2."""
    scheme = result.scheme()
    return np.array([np.sort(scheme.g_tensor(i).values) for i in DOUBLETS])


def row(values):
    return "  ".join(f"{v:.2f}" for v in values)


def span(low, high):
    return "  ".join(f"{a:.2f}-{b:.2f}" for a, b in zip(low, high))


def evaluator(data, hamiltonian, free, measured):
    """x (the free parameters) -> the nine residuals of the fit with g, their derivatives, g^2 of
    the three DOUBLETS (ascending) and its derivatives. The same numbers as the fit computes,
    written out with numpy because the search below needs some 10^5 of them."""
    operators = np.array([hamiltonian.matrix({name: 1.0}) for name in free])
    zeeman = np.array([z.toarray() for z in zeeman_operators(hamiltonian.ion)])
    rows = [row for rows in data["levels"].values() for row in rows][1:]    # the first is the zero
    observed, sigma = np.array([row[:2] for row in rows], float).T

    def evaluate(x):
        energy, states = np.linalg.eigh(np.tensordot(x, operators, 1))
        elements = states.conj().T @ operators @ states                     # <m|dH/dx|n>
        levels = (energy[::2] + energy[1::2]) / 2                           # seven doublets
        slopes = np.diagonal(elements, axis1=1, axis2=2).real.T
        slopes = (slopes[::2] + slopes[1::2]) / 2
        squares, derivatives = [], []
        for i in DOUBLETS:  # G = g g^T, G_ab = 2 tr(Z_a Z_b), and first-order perturbation theory
            pair = [2 * i, 2 * i + 1]
            z = states.conj().T @ zeeman @ states[:, pair]                  # <m|Z_a|pair>
            inside = z[:, pair]                             # traceless in a Kramers doublet
            g2, axes = np.linalg.eigh(2 * np.einsum("aij,bji->ab", inside, inside).real)
            gap = levels[i] - energy
            gap[pair] = np.inf
            mixing = elements[:, :, pair] / gap[:, None]
            dz = np.einsum("pmj,amk->pajk", mixing.conj(), z)
            dz = dz + dz.conj().swapaxes(2, 3)
            half = 2 * np.einsum("paij,bji->pab", dz, inside).real
            squares.append(g2)
            derivatives.append(np.einsum("ak,pab,bk->kp", axes, half + half.swapaxes(1, 2), axes))
        ground = np.sqrt(np.maximum(squares[0], 1e-12))
        residual = np.r_[(levels[1:] - levels[0] - observed) / sigma, (ground - measured) / G_SIGMA]
        jacobian = np.vstack([(slopes[1:] - slopes[0]) / sigma[:, None],
                              derivatives[0] / (2 * G_SIGMA * ground[:, None])])
        return residual, jacobian, np.array(squares), np.array(derivatives)

    return evaluate


def search(evaluate, x0, end, limit, bounds):
    """Local search from x0 for one end (doublet, which g, -1 smallest or +1 largest) with
    chi2 <= limit: (g, x), or None if it ends outside.

    SLSQP on z = (x/100, t, u). The residuals are variables u, tied to x by u = r(x), so that the
    narrow curved valley is the simple condition |u|^2 <= limit. t bounds the g^2 that is asked for
    and those above it (below, for the smallest), so that two of them may cross.
    """
    doublet, which, sign = end
    side = slice(which, 3) if sign > 0 else slice(0, which + 1)
    n, last = len(x0), [None, None]

    def at(z):
        if z[:n].tobytes() != last[0]:
            last[:] = z[:n].tobytes(), evaluate(100 * z[:n])
        return last[1]

    def tied(z):
        return at(z)[0] - z[n + 1:]

    def tied_slopes(z):
        return np.column_stack([100 * at(z)[1], np.zeros(9), -np.eye(9)])

    def inside(z):
        return np.r_[limit - z[n + 1:] @ z[n + 1:], sign * (at(z)[2][doublet][side] - z[n])]

    def inside_slopes(z):
        g2 = 100 * sign * at(z)[3][doublet][side]
        below = np.column_stack([g2, np.full(len(g2), -sign), np.zeros((len(g2), 9))])
        return np.vstack([np.r_[np.zeros(n + 1), -2 * z[n + 1:]], below])

    residual, _, squares, _ = evaluate(x0)
    u0 = residual * min(1.0, np.sqrt(limit / (residual @ residual)))
    z0 = np.r_[x0 / 100, squares[doublet][which], u0]
    t = np.eye(len(z0))[n]
    low, high = bounds
    solution = minimize(lambda z: -sign * z[n], z0, jac=lambda z: -sign * t, method="SLSQP",
                        bounds=[*zip(low / 100, high / 100), (0, None), *[(None, None)] * 9],
                        constraints=[{"type": "eq", "fun": tied, "jac": tied_slopes},
                                     {"type": "ineq", "fun": inside, "jac": inside_slopes}],
                        options={"maxiter": 60, "ftol": 1e-9})
    x = np.clip(100 * solution.x[:n], low, high)
    residual, _, squares, _ = evaluate(x)
    if residual @ residual > limit + 1e-6:
        return None
    return np.sqrt(max(squares[doublet][which], 0.0)), x


def g_ranges(evaluate, start, limit, bounds, rounds=ROUNDS, seed=0):
    """Smallest and largest value of every g of the two unmeasured doublets with chi2 <= limit:
    {end: (g, x)}.

    Each round makes one local search per end, from a point near the best one found so far for that
    end or, half of the time, for any other end: the ends lie close together in the ten
    parameters, so what is found for one g helps the others.
    """
    rng = np.random.default_rng(seed)
    ends = [(doublet, which, sign) for doublet in (1, 2) for which in range(3) for sign in (-1, 1)]
    found = {end: (-end[2] * np.inf, start) for end in ends}
    with warnings.catch_warnings():     # SciPy 1.15 reports each step that SLSQP clips to bounds
        warnings.filterwarnings("ignore", "Values in x were outside bounds", RuntimeWarning)
        for turn in range(rounds):
            for end in ends:
                x = found[end if rng.random() < 0.5 else ends[rng.integers(len(ends))]][1]
                if turn:
                    x = np.clip(x + rng.normal(0, 100, len(x)), *bounds)
                new = search(evaluate, x, end, limit, bounds)
                if new and end[2] * (new[0] - found[end][0]) > 1e-6:
                    found[end] = new
    return found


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

    print("""
The first row is the spread of the exact fits found, so at least that wide. The last two rows are
one point, the best fit; the data allow much more (--full).""")

    if full:  # how far can the g values of the unmeasured doublets move while chi2 stays small?
        limit = best.chi2 + 1
        bounds = best.problem.lo, best.problem.hi
        evaluate = evaluator(data, with_g.hamiltonian, free, measured)
        found = g_ranges(evaluate, best.x, limit, bounds)
        ends = np.array([[[found[d, k, s][0] for k in range(3)] for d in (1, 2)] for s in (-1, 1)])
        out.update(next_low=ends[0, 0], upper_low=ends[0, 1], next_high=ends[1, 0],
                   upper_high=ends[1, 1], limit=limit,
                   end_points={e: (g, dict(zip(free, x))) for e, (g, x) in found.items()})

        def text(d, k, s):  # an end that sits on a bound is set by the bound, not by the data
            g, x = found[d, k, s]
            return "bound" if np.any((x <= bounds[0]) | (x >= bounds[1])) else f"{g:.2f}"

        spans = ["  ".join(f"{text(d, k, -1)}-{text(d, k, 1)}" for k in range(3)) for d in (1, 2)]
        print(f"""
What the data allow: all parameters in the bounds with chi2 <= {limit:.2f} (the best plus 1). Each
g value on its own; they do not reach their ends together.
second 2F7/2 doublet |g|         {spans[0]}
lowest 2F5/2 doublet |g|         {spans[1]}
The ends were searched for, not certified: the true ranges can only be wider.""")
    if plot:
        from starkfield.plot import plot_levels
        ax = plot_levels(best.scheme(), multiplets=["2F7/2"],
                         observed={"2F7/2": [r[0] for r in data["levels"]["2F7/2"]]})
        ax.figure.savefig(plot, dpi=150)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--full", action="store_true", help="100 starts and the g ranges (minutes)")
    parser.add_argument("--plot", metavar="FILE")
    main(**vars(parser.parse_args()))
