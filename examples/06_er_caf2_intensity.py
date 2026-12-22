"""Er3+ in CaF2 (C3v centre): which intensity parameters fit the measured oscillator strengths?

Paper: M. D. Moull et al., arXiv:2409.15622v2 (2024), 10.48550/arXiv.2409.15622 (a preprint; no
journal version was found). It gives a crystal field, measured and calculated
oscillator strengths f from the two lowest levels, unpolarised, and six intensity parameters
A^lambda_tp (t = 2, 4, 6 with p = 0 only). The weights of its intensity fit are not stated.

f is quadratic in the six A, so f = f_MD + A^T O A with a fixed matrix O per line. Replacing A A^T
by any positive matrix W makes the fit convex (starkfield.fit.intensity.psd_fit): its minimum is a
bound that no choice of A can beat. If W comes out with rank 1 the bound is reached; otherwise we
report the bound and the best A found by local fits from many starts. We use the printed crystal
field, all lines the paper does not mark as left out, and F4 + F5 of 2H11/2 as their sum (they are
6.7 cm^-1 apart and mix). The result depends on the weights, so four choices are shown.

    python examples/06_er_caf2_intensity.py
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from starkfield import Hamiltonian, Ion, PointGroup
from starkfield.fit.intensity import psd_fit
from starkfield.optical import Transitions

DATA = Path(__file__).parent / "literature" / "er_caf2_moull2024.json"


def level_scheme(data):
    """The paper's crystal field with the operator tables of Carnall et al. (the _cw names)."""
    free = dict(data["free_ion"]["values"])
    del free["E_avg"]                                   # only energy differences are used
    m0, p2, ratio = free.pop("M0"), free.pop("P2"), data["free_ion"]["ratios"]
    free |= {"M0_cw": m0, "M2_cw": m0 * ratio["M2/M0"], "M4_cw": m0 * ratio["M4/M0"],
             "P2_cw": p2, "P4_cw": p2 * ratio["P4/P2"], "P6_cw": p2 * ratio["P6/P2"]}
    params = {**free, **data["parameters"]["values"]}
    return Hamiltonian(Ion("Er3+"), PointGroup("C3v")).solve(params)


def main():
    data = json.loads(DATA.read_text(encoding="utf-8"))
    scheme = level_scheme(data)
    table = data["intensity"]["oscillator_strengths_from_Z1_1e-10"]
    published, names = data["intensity"]["A_tp"], list(data["intensity"]["A_tp"])
    lines_used = []                  # (multiplet, [level numbers whose f are added])
    for label, rows in table.items():
        for k in range(len(rows)):
            group = [3, 4] if (label, k) == ("2H11/2", 3) else [k]
            left_out = data["excluded_from_fit"]["strength"]
            skipped = (label, k) == ("2H11/2", 4) or [label, k] in left_out
            if not skipped and all(rows[i][0] is not None for i in group):
                lines_used.append((label, group))
    measured = np.array([sum(table[m][i][0] for i in g) for m, g in lines_used], float)
    printed = np.array([sum(table[m][i][1] for i in g) for m, g in lines_used], float)

    def strengths(a):
        """f (1e-10) of the lines used, for A in 1e-12 cm."""
        transitions = Transitions(scheme, A={n: v * 1e-12 for n, v in zip(names, a)}, group="C3v")
        lines = transitions.lines("absorption", n=data["intensity"]["refractive_index"],
                                  initial=[0, 1])
        out = []
        for label, group in lines_used:
            multiplet = scheme.multiplet(data["starkfield_labels"].get(label, label))
            energies = multiplet.energies[group] - scheme.energies[0]
            out.append(sum(lines.strength[np.argmin(np.abs(lines.energy - e))] for e in energies))
        return 1e10 * np.array(out)

    md, unit = strengths(np.zeros(6)), np.eye(6)    # f = f_MD + A^T O A: each O from 21 evaluations
    diagonal = [strengths(u) - md for u in unit]
    o = np.zeros((len(measured), 6, 6))
    for i in range(6):
        o[:, i, i] = diagonal[i]
        for j in range(i + 1, 6):
            cross = strengths(unit[i] + unit[j]) - md - diagonal[i] - diagonal[j]
            o[:, i, j] = o[:, j, i] = cross / 2
    a0 = np.array([published[n] for n in names], float)
    out = {"n_lines": len(measured), "published": a0,
           "printed_vs_ours": float(np.max(np.abs(strengths(a0) - printed) / (printed + 50)))}

    short = np.array([label not in ("2H11/2", "4F7/2") for label, _ in lines_used])
    cases = {"equal": (np.ones_like(measured), slice(None)),
             "sqrt(f)": (np.sqrt(measured + 100), slice(None)),
             "relative": (0.2 * measured + 100, slice(None)),
             "equal, short": (np.ones_like(measured), short)}
    rng = np.random.default_rng(0)
    starts = [a0] + [rng.normal(0, 300, 6) for _ in range(50)]
    print(f"{'weights (error of f)':22}{'lines':>6}{'bound':>11}{'best found':>12}"
          f"{'printed A':>11}{'rank of W':>10}")
    for name, (sigma, keep) in cases.items():
        convex = psd_fit([o[keep]], (measured - md)[keep], sigma[keep])

        def residual(a):
            return (md + np.einsum("kij,i,j->k", o, a, a) - measured)[keep] / sigma[keep]

        fits = [least_squares(residual, a, x_scale=100) for a in starts]
        best = min(fits, key=lambda r: r.cost)
        eigen = np.linalg.eigvalsh(convex.matrices[0])
        out[name] = r = {
            "lines": len(residual(a0)), "bound": convex.chi2 - 2 * convex.gap,
            "best": 2 * best.cost, "published_chi2": float(np.sum(residual(a0) ** 2)),
            "rank": int(np.sum(eigen > 1e-6 * eigen[-1])),
            "A": best.x * np.sign(best.x[0]),           # the overall sign of A is free
            "hits": int(sum(f.cost < 1.001 * best.cost for f in fits))}
        print(f"{name:22}{r['lines']:6d}{r['bound']:11.4g}{r['best']:12.4g}"
              f"{r['published_chi2']:11.4g}{r['rank']:10d}")
    print("\nA^lambda_tp in 1e-12 cm" + "".join(f"{n:>7}" for n in names))
    print(f"{'printed':23}" + "".join(f"{v:7.0f}" for v in a0))
    for name in cases:
        print(f"{'best, ' + name:23}" + "".join(f"{v:7.0f}" for v in out[name]["A"]))
    print(f"""
bound: no A gives a smaller sum of ((f_calc - f_meas)/error)^2. A rank above 1 means the bound
is not reached by any A found, so the best fit is not certified. 'short' leaves out 2H11/2 and
4F7/2. Our f from the printed A against the printed calculation: largest difference \
{100 * out['printed_vs_ours']:.0f} %.""")
    return out


if __name__ == "__main__":
    main()
