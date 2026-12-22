"""171Yb3+ in YVO4 and Y2SiO5: which zero-field transitions ignore magnetic noise, and how well?

Papers: J. M. Kindem et al., Phys. Rev. B 98, 024404 (2018), 10.1103/PhysRevB.98.024404 (YVO4),
and A. Tiranov et al., Phys. Rev. B 98, 195110 (2018), 10.1103/PhysRevB.98.195110 (Y2SiO5). Both
print spin Hamiltonians H = mu_B B.g.S + I.A.S - mu_N g_n B.I and zero-field level spacings.

We build those Hamiltonians, compare the spacings and the measured ODMR lines, and take the second
derivative of each transition frequency with field (the first one vanishes at a ZEFOZ point).
For the YVO4 ground state Kindem prints no g matrix, only g_par < 0 and an electron splitting rate
of 85 GHz/T along c, so there the field is along c only. The tensors come from EPR (YVO4 ground
state) and from spectroscopy like that compared here: a check of transcription and conventions.

    python examples/08_yb171.py
"""
import json
from pathlib import Path

import numpy as np

from starkfield.constants import GHZ, MU_B
from starkfield.hyperfine import SpinSystem, find_zefoz

DATA = Path(__file__).parent / "literature"
MU_B_GHZ = MU_B / GHZ                               # GHz per tesla for g = 1


def load(name):
    return json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))


def yvo4(data, state):
    """Axial tensors, z along c. Unprinted ground-state g_perp is left 0."""
    hyperfine = data["hyperfine"]
    par, perp = (float(np.ravel(hyperfine["A_GHz"][state][k])[0]) for k in ("par", "perp"))
    g = data["g_values"][state]
    if g is None:
        rate = hyperfine["electron_splitting_rate_GHz_per_T"][state]
        g_par, g_perp = -rate / MU_B_GHZ, 0.0                   # the paper: g_par < 0
    else:
        g_par, g_perp = g["par"][0], g["perp"][0]
    return SpinSystem.from_tensors(g=np.diag([g_perp, g_perp, g_par]), A=np.diag([perp, perp, par]),
                                   I=0.5, g_n=hyperfine["g_n"])


def main():
    kindem, tiranov = load("yb_yvo4_kindem2018"), load("yb_y2sio5_tiranov2018")
    out = {"spacings": [], "odmr": {}, "clocks": {}}

    print(f"{'zero-field spacings (GHz)':28}{'printed':>24}{'ours':>26}")
    systems = {("YVO4", state): yvo4(kindem, state) for state in ("ground", "excited")}
    for site, states in tiranov["hyperfine"]["sites"].items():
        for state, block in states.items():
            systems[f"Y2SiO5 {site}", state] = SpinSystem.from_tensors(
                g=tiranov["g_values"][f"site {site}"][state]["matrix"], A=block["A_matrix"],
                I=0.5, g_n=tiranov["hyperfine"]["g_n"])
    for (host, state), system in systems.items():
        if host == "YVO4":
            printed = kindem["hyperfine"]["zero_field_splittings_GHz"][state]
        else:
            printed = tiranov["hyperfine"]["sites"][host.split()[1]][state]["zero_field_splittings"]
        steps = np.diff(system.levels())
        ours = steps[steps > 1e-6]                  # a doublet gives a zero step
        out["spacings"].append((host, state, np.array(printed), ours))
        print(f"{host + ' ' + state:28}{str(printed):>24}" + f"{np.round(ours, 3)!s:>26}")

    print("\nMeasured ODMR lines (MHz, Y2SiO5 ground) and the nearest level difference")
    for site, lines in tiranov["hyperfine"]["odmr_lines_MHz"].items():
        levels = systems[f"Y2SiO5 {site}", "ground"].levels()
        differences = 1000 * np.subtract.outer(levels, levels).ravel()
        off = [float(differences[np.argmin(np.abs(differences - x))] - x) for x in lines]
        out["odmr"][site] = off
        print(f"  site {site}: " + ", ".join(f"{x} ({d:+.1f})" for x, d in zip(lines, off)))

    print("\nLargest second derivative at zero field (MHz/mT^2 = 1000 GHz/T^2)")
    kindem_ground = systems["YVO4", "ground"].transition(2, 3)
    a_perp = abs(float(np.ravel(kindem["hyperfine"]["A_GHz"]["ground"]["perp"])[0]))
    rate = kindem["hyperfine"]["electron_splitting_rate_GHz_per_T"]["ground"]
    out["yvo4_ground"] = {"ours": kindem_ground.curvature[2, 2] / 1000,
                          "closed": (-rate + kindem["hyperfine"]["g_n"] * 7.6226e-3) ** 2
                          / a_perp / 1000}
    print(f"  YVO4 ground, {kindem_ground.frequency:.3f} GHz, B along c: "
          f"{out['yvo4_ground']['ours']:.2f} (closed form (g_par mu_B + g_n mu_N)^2 / A_perp: "
          f"{out['yvo4_ground']['closed']:.2f})")
    excited = systems["YVO4", "excited"].transition(0, 1)
    out["yvo4_excited"] = np.abs(np.linalg.eigvalsh(excited.curvature)).max() / 1000
    print(f"  YVO4 excited, {excited.frequency:.3f} GHz: {out['yvo4_excited']:.3f}")
    for site in tiranov["hyperfine"]["sites"]:
        system = systems[f"Y2SiO5 {site}", "ground"]
        rows = []
        for lower, upper in ((i, j) for i in range(4) for j in range(i + 1, 4)):
            zero = system.transition(lower, upper)
            elsewhere = find_zefoz(system, lower, upper, 0.1, starts=20)
            rows.append((zero.frequency, np.abs(np.linalg.eigvalsh(zero.curvature)).max() / 1000,
                         float(np.linalg.norm(zero.gradient)),
                         sum(np.linalg.norm(p.B) > 1e-6 for p in elsewhere)))
        out["clocks"][site] = rows
        print(f"  Y2SiO5 site {site} ground: " + ", ".join(
            f"{f:.3f} GHz: {c:.2f}" for f, c, _, _ in rows))
        print(f"    largest |first derivative| at zero field {max(r[2] for r in rows):.1e} MHz/mT; "
              f"other ZEFOZ points found within 0.1 T: {sum(r[3] for r in rows)}")
    return out


if __name__ == "__main__":
    main()
