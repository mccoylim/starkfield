"""Er3+ in CaF2 (C3v): do the published intensity parameters come out of the paper's own fit?

Paper: M. D. Moull et al., arXiv:2409.15622v2 (2024), 10.48550/arXiv.2409.15622 (a preprint). It
gives a field, f measured and calculated (Table 2) and six A^lambda_t0 (Table 5). Sec. 5.3.1: they
minimise the sum of |(measured - calculated)/(measured + calculated)|^2, and say that with
|measured - calculated|^2 instead "the sign of A^2_10 became negative". We repeat both (23 lines as
printed; 22 with F4 + F5 of 2H11/2, which mix, added). Equal weights have a convex bound; the ratio
is not quadratic in f and has none. Every A has a twin with the same f on every line.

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
    free = {k: v for k, v in data["free_ion"]["values"].items() if k != "E_avg"}
    m0, p2, ratio = free.pop("M0"), free.pop("P2"), data["free_ion"]["ratios"]
    free |= {"M0_cw": m0, "M2_cw": m0 * ratio["M2/M0"], "M4_cw": m0 * ratio["M4/M0"],
             "P2_cw": p2, "P4_cw": p2 * ratio["P4/P2"], "P6_cw": p2 * ratio["P6/P2"]}
    return Hamiltonian(Ion("Er3+"), PointGroup("C3v")).solve(free | data["parameters"]["values"])


def twin(a):
    """Each pair (A_{lambda-1,0}, A_{lambda+1,0}) reflected: the dipole along C3 changes sign."""
    pairs, lam = np.reshape(a, (3, 2)).astype(float), np.array([[2], [4], [6]])
    n = np.hstack([-np.sqrt(lam), np.sqrt(lam + 1)]) / np.sqrt(2 * lam + 1)
    return (pairs - 2 * np.sum(pairs * n, axis=1, keepdims=True) * n).ravel()


def intensity_data(data, scheme, add_h):
    """Measured and printed f (1e-10), f_MD and O of each line, and f(A)."""
    table = data["intensity"]["oscillator_strengths_from_Z1_1e-10"]
    used = []                        # (multiplet, [level numbers whose f are added])
    for label, rows in table.items():
        for k in range(len(rows)):
            group = [3, 4] if add_h and (label, k) == ("2H11/2", 3) else [k]
            skip = [label, k] in data["excluded_from_fit"]["strength"]
            skip |= add_h and (label, k) == ("2H11/2", 4)
            if not skip and all(rows[i][0] is not None for i in group):
                used.append((label, group))

    energies = [scheme.multiplet(data["starkfield_labels"].get(m, m)).energies[g]
                - scheme.energies[0] for m, g in used]

    def strengths(a):
        """f of the lines used, for A in 1e-12 cm."""
        named = {n: v * 1e-12 for n, v in zip(data["intensity"]["A_tp"], a)}
        lines = Transitions(scheme, A=named, group="C3v").lines(
            "absorption", n=data["intensity"]["refractive_index"], initial=[0, 1])
        return 1e10 * np.array([sum(lines.strength[np.argmin(np.abs(lines.energy - e))]
                                    for e in line) for line in energies])

    md, unit = strengths(np.zeros(6)), np.eye(6)             # each O from 42 evaluations
    one = np.array([strengths(u) - md for u in unit])                            # (6, lines)
    o = np.array([[(strengths(u + v) - md - one[i] - one[j]) / 2 for j, v in enumerate(unit)]
                  for i, u in enumerate(unit)]).transpose(2, 0, 1)
    measured, printed = (np.array([sum(table[m][i][c] for i in g) for m, g in used], float)
                         for c in (0, 1))
    return measured, printed, md, o, strengths


def fit_lines(measured, md, o, a0, starts, relative):
    """The paper's objective (relative) or equal weights: local fit from a0 and many starts."""
    def residual(a):
        f = md + np.einsum("kij,i,j->k", o, a, a)
        return (f - measured) / (f + measured if relative else 1)

    fits = sorted((least_squares(residual, a, x_scale=100) for a in starts), key=lambda r: r.cost)
    local = least_squares(residual, a0, x_scale=100, xtol=1e-12, ftol=1e-12)
    chi2 = np.array([2 * fit.cost for fit in fits])
    minima = chi2[np.insert(np.diff(chi2) > 1e-3 * chi2[:-1], 0, True)]     # twins share one
    x = fits[0].x                                      # the sign of A is free: nearest the printed
    out = {"lines": len(measured), "bound": None, "best": chi2[0], "minima": minima,
           "published_chi2": float(np.sum(residual(a0) ** 2)), "local": 2 * local.cost,
           "local_A": local.x, "A": max((x, -x, twin(x), -twin(x)), key=lambda a: a @ a0)}
    if not relative:                                   # quadratic in f, so A A^T can be relaxed
        convex = psd_fit([o], measured - md, np.ones_like(measured))
        out |= {"bound": convex.chi2 - 2 * convex.gap,
                "rank": int(np.linalg.matrix_rank(convex.matrices[0], rtol=1e-6, hermitian=True))}
    return out


def main():
    data = json.loads(DATA.read_text(encoding="utf-8"))
    scheme, names = level_scheme(data), list(data["intensity"]["A_tp"])
    a0 = np.array(list(data["intensity"]["A_tp"].values()), float)
    starts = [a0, *np.random.default_rng(0).normal(0, 300, (300, 6))]
    out, twin_off, rows = {"published": a0}, 0.0, {"printed": a0, "twin of printed": twin(a0)}
    print("objective              lines      bound  best found  printed A  local fit from it")
    for add_h, suffix in ((False, ""), (True, ", F4+F5 summed")):
        measured, printed, md, o, strengths = intensity_data(data, scheme, add_h)
        f0 = strengths(a0)
        twin_off = max(twin_off, float(np.max(np.abs(strengths(twin(a0)) / f0 - 1))))
        out["printed_vs_ours" + suffix] = float(np.max(np.abs(f0 - printed) / (printed + 50)))
        for kind in ("paper", "equal"):
            r = out[kind + suffix] = fit_lines(measured, md, o, a0, starts, kind == "paper")
            bound = "none" if r["bound"] is None else f"{r['bound']:.4g}"
            print(f"{kind + suffix:22}{r['lines']:6d}{bound:>11}{r['best']:12.4g}"
                  f"{r['published_chi2']:11.4g}{r['local']:19.4g}")
            rows |= {f"{kind}{suffix}: from printed": r["local_A"], f"{kind}{suffix}: best": r["A"]}
    out["twin_off"] = twin_off                  # largest relative change of any f
    print("\nA^lambda_t0 in 1e-12 cm" + "".join(f"{n:>7}" for n in names))
    for name, a in rows.items():
        print(f"{name:33}" + "".join(f"{v:7.0f}" for v in a))
    return out


if __name__ == "__main__":
    main()
