"""Er3+ in LiYF4: do the levels alone predict the measured g values?

Paper: S. M. Kulpa, J. Phys. Chem. Solids 36, 1317 (1975), 10.1016/0022-3697(75)90210-3, Table 2:
18 levels at 2 K with S4 representations, g along c of 11 doublets, g_perp of the ground doublet,
and N. Karayianis's calculated g, fitted to another group's levels. The widely copied LiYF4 set
(J. Cheng et al., J. Rare Earths 34, 1048 (2016); read here only through qlanth) is compared too.

We fit the levels only, each multiplet's centre free and the free-ion part of the 2016 set, and
predict |g|; then levels and g together (assumed errors 1 cm^-1 and 0.1). D2d (five B^k_q) is the
usual approximation; S4 has six (axes chosen so that B44i = 0). Three multiplets give one level,
which a free centre fits exactly: "rms inf" is over the other, informative levels.

    python examples/03_er_liyf4.py [--full] [--plot levels.png]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from starkfield import Hamiltonian, Ion, LevelFit, PointGroup, free_ion
from starkfield.freeion import crystal_field

DATA = Path(__file__).parent / "literature" / "er_liyf4_kulpa1975.json"
# the paper's Gamma labels in starkfield's names
IRREPS = {"D2d": {"G5,6": "E1/2", "G7,8": "E3/2"},
          "S4": {"G5,6": "1E1/2+2E1/2", "G7,8": "1E3/2+2E3/2"}}


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def main(plot=None, full=False):
    data, out = json.loads(DATA.read_text(encoding="utf-8")), {}
    free, published = free_ion("Er3+", "LiYF4"), crystal_field("Er3+", "LiYF4")
    entries = {(e["multiplet"], e["level"]): e for e in data["g_values"]}
    measured = {k: abs(e["g_par"]) for k, e in entries.items() if e["g_par"] is not None}
    z1, g_perp = ("4I15/2", 0), entries["4I15/2", 0]["g_perp"]
    seen = [sum(r[0] is not None for r in rows) for rows in data["levels"].values()]
    informative = sum(n for n in seen if n > 1)          # one level and a free centre: no news
    out.update(n_levels=sum(seen), informative=informative)

    def model(group, with_g=False):
        levels = {m: [{"energy": e, "irrep": IRREPS[group].get(i)} for e, _, i in rows]
                  for m, rows in data["levels"].items()}
        if with_g:
            for (m, k), g in measured.items():
                g = {"z": g, "x": g_perp} if (m, k) == z1 else {"z": g}
                levels[m][k].update(g=g, g_sigma=0.1)
        names = [n for n in PointGroup(group).allowed_parameters() if n != "B44i"]
        return LevelFit("Er3+", levels, group, free=names, fixed=free, offset="multiplet")

    def compare(values, group):
        """Level rms; |g| of the level with the same representation and rank as each measured."""
        scheme = Hamiltonian(Ion("Er3+"), group).solve({**free, **values})
        squares = float(np.sum(np.square(model(group)(values))))  # one-level multiplets add zero
        def tensor(key):
            rows, k = data["levels"][key[0]], key[1]
            same = [i for i in scheme.multiplet(key[0]).indices
                    if scheme.irreps[i] == IRREPS[group][rows[k][2]]]
            return scheme.g_tensor(same[sum(r[2] == rows[k][2] for r in rows[:k])]).G
        g = {k: np.sqrt(tensor(k)[2, 2]) for k in measured}
        ground = scheme.irreps[0] == IRREPS[group][data["levels"]["4I15/2"][0][2]]
        return {"level_rms": np.sqrt(squares / sum(seen)),
                "informative_rms": np.sqrt(squares / informative),
                "g_rms": rms([g[k] - measured[k] for k in measured]), "g_z1": float(g[z1]),
                "g_perp": float(np.sqrt(tensor(z1)[0, 0])), "ground_ok": bool(ground), "g": g}
    out["cheng"] = compare(published, "D2d")
    for group in ("D2d", "S4"):
        fit = model(group).fit(n_starts=100 if full else 20, seed=0)
        out[group] = {**compare(fit.values, group), "values": fit.values, "errors": fit.errors,
                      "dof": informative - sum(n > 1 for n in seen) - len(fit.free)}
        # other minima of the same level data predict other g values
        out[group]["minima"] = [(float(np.sqrt(m.chi2 / informative)),
                                 compare(m.params, group)["g_rms"]) for m in fit.minima[:2]]
        # levels and g: start from several minima of the levels, keep the smallest chi2
        joint = model(group, with_g=True)
        tries = [joint.fit(method="lm", start={n: m.params[n] for n in fit.free})
                 for m in fit.minima[:4]]
        tries += [joint.fit(n_starts=100, seed=0)] if full else []
        both = min(tries, key=lambda r: r.chi2)
        out[group + " with g"] = {**compare(both.values, group), "chi2": both.chi2,
                                  "values": both.values}
    # the paper's column of calculated g (Karayianis), compared on the doublets it covers
    covered = [k for k in measured if entries[k]["calc"] is not None]
    out["karayianis_g_rms"] = rms([abs(entries[k]["calc"]) - measured[k] for k in covered])
    out["s4_g_rms_same"] = rms([out["S4"]["g"][k] - measured[k] for k in covered])

    print(f"{'':34}{'rms all':>8}{'rms inf':>8}{'g rms':>7}{'Z1 g_par':>10}{'Z1 g_perp':>11}")
    print(f"{'measured (Kulpa)':34}{'':>23}{measured[z1]:10.3f}{g_perp:11.2f}")
    for name, key in (("2016 set, not fitted here", "cheng"), ("D2d, levels only", "D2d"),
                      ("S4, levels only", "S4"), ("D2d, levels and g", "D2d with g"),
                      ("S4, levels and g", "S4 with g")):
        r = out[key]
        note = "" if r["ground_ok"] else "  calculated ground level is not Z1"
        print(f"{name:34}{r['level_rms']:8.2f}{r['informative_rms']:8.2f}{r['g_rms']:7.2f}"
              f"{r['g_z1']:10.2f}{r['g_perp']:11.2f}{note}")
    s4 = out["S4"]
    print(f"\nDegrees of freedom, levels only: D2d {out['D2d']['dof']}, S4 {out['S4']['dof']}.\n"
          f"{len(measured)} measured |g_par|; 'g rms' of the levels-only rows is a prediction.\n"
          f"On the {len(covered)} doublets Karayianis lists: his g rms "
          f"{out['karayianis_g_rms']:.2f}, ours (S4, levels only) {out['s4_g_rms_same']:.2f}.")
    print("Two best D2d minima of the levels (rms inf, g rms): "
          + ", ".join(f"({a:.2f}, {b:.2f})" for a, b in out["D2d"]["minima"]))
    print("S4 parameters from the levels (errors for 1 cm^-1 per level): " + ", ".join(
        f"{n} {v:.0f}+-{s4['errors'][n]:.0f}" for n, v in s4["values"].items()))
    if plot:
        from starkfield.plot import plot_levels
        scheme = Hamiltonian(Ion("Er3+"), "S4").solve({**free, **s4["values"]})
        seen_two = {m: [r[0] for r in data["levels"][m]] for m in ("4I15/2", "4I13/2")}
        plot_levels(scheme, observed=seen_two).figure.savefig(plot, dpi=150)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--full", action="store_true", help="100 starts for every fit (minutes)")
    parser.add_argument("--plot", metavar="FILE")
    main(**vars(parser.parse_args()))
