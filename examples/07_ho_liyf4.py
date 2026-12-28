"""Ho3+ in LiYF4: how far do the zero-field hyperfine splittings follow from a crystal field?

Paper: G. Matmon, S. A. Lynch, T. F. Rosenbaum, A. J. Fisher and G. Aeppli, Phys. Rev. B 94,
205132 (2016), 10.1103/PhysRevB.94.205132, Tables I and IV-VIII: measured spacings of the
hyperfine lines of crystal-field doublets, and calculated ones from a crystal field fitted
elsewhere to LiHoF4 data, with the printed hyperfine constant of 5I8.

We take the same crystal field and compute the splittings with starkfield: a_l from the tabulated
<r^-3> and the 165Ho nuclear moment, so the paper's constant is not used and nothing here is
fitted to these splittings. Levels are matched by representation and rank inside it. Magnitudes
are compared: the paper prints spacings with signs, and its calculated sign differs from the
measured one for 4 of the 13, while this script computes no sign. Then the
ground doublet in a field along c: the fields where electro-nuclear levels of the two electron
states cross. The paper reports no measurements in a field, so that part is not compared.

    python examples/07_ho_liyf4.py [--plot levels.png]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from starkfield import Hamiltonian, Ion, free_ion
from starkfield.constants import GHZ, MU_B
from starkfield.field import convert
from starkfield.hyperfine import hyperfine_levels

DATA = Path(__file__).parent / "literature" / "ho_liyf4_matmon2016.json"
IRREPS = {"G1": "A", "G2": "B", "G34": "1E+2E"}


def main(plot=None):
    data = json.loads(DATA.read_text(encoding="utf-8"))
    field = convert(data["parameters"]["values"], "stevens", "starkfield",
                    ion=Ion("Ho3+", basis="multiplet"), unit_from="meV")
    scheme = Hamiltonian(Ion("Ho3+"), "S4").solve((free_ion("Ho3+"), field))

    rows = []                        # (multiplet, row of the paper's level list, measured, printed)
    for name, entries in data["hyperfine"]["average_splitting_cm-1"].items():
        if name == "description":
            continue
        for index, measured, printed in entries:
            irreps = [IRREPS.get(r[2]) for r in data["levels"][name]]
            same = [i for i in scheme.multiplet(name).indices
                    if scheme.irreps[i] == irreps[index]]
            level = same[irreps[:index].count(irreps[index])]
            # the 12 nearest levels exactly: in 5I6 and 5I5 one is only 0.07 and 0.23 cm^-1 away
            states = hyperfine_levels(scheme, "165Ho", levels=[level], method="truncated",
                                      extra=12).energies
            # eight hyperfine components of a doublet: seven equal steps from end to end
            ours = float(np.ptp(states)) * GHZ / 7 if scheme.degeneracy[level] == 2 else 0.0
            if measured is not None:
                rows.append((name, index, abs(measured), abs(printed), ours))  # magnitudes

    measured, printed, ours = (np.array([r[k] for r in rows]) for k in (2, 3, 4))
    low = np.array([r[0] in ("5I8", "5I7") for r in rows])

    def rms(values, mask=slice(None)):
        return float(np.sqrt(np.mean((values - measured)[mask] ** 2)))

    print(f"{'|splitting| (cm^-1)':20}{'measured':>10}{'printed':>9}{'ours':>8}")
    for name, index, m, p, o in rows:
        print(f"{name + ' level ' + str(index + 1):20}{m:10.3f}{p:9.3f}{o:8.3f}")
    print(f"{'rms, all ' + str(len(rows)):30}{rms(printed):9.3f}{rms(ours):8.3f}")
    print(f"{'rms, 5I8 and 5I7':30}{rms(printed, low):9.3f}"
          f"{rms(ours, low):8.3f}")

    # ground doublet in a field along c: states (electron +-, m_I) cross every spacing/(g mu_B)
    g_par = float(max(scheme.g_tensor(0).values))
    step = ours[0] / (g_par * MU_B)
    fields = np.array([[0.0, 0.0, n * step] for n in (1, 2, 3)])
    levels = hyperfine_levels(scheme, "165Ho", levels=[0], B=fields)
    meeting = [int(np.sum(np.diff(np.sort(e)) * GHZ < 0.2 * ours[0])) for e in levels.energies]
    print(f"\nGround doublet: g_par = {g_par:.2f}, spacing {ours[0]:.4f} cm^-1; levels cross every "
          f"{1e3 * step:.1f} mT along c.\nPairs of states within 0.2 of the spacing at 1, 2, 3 "
          f"steps: {meeting}.")
    if plot:
        from starkfield.plot import plot_zeeman
        grid = np.array([[0.0, 0.0, b] for b in np.linspace(0, 4 * step, 201)])
        plot_zeeman(levels.system, grid).figure.savefig(plot, dpi=150)
    return {"rows": rows, "rms_printed": rms(printed), "rms_ours": rms(ours),
            "rms_printed_low": rms(printed, low), "rms_ours_low": rms(ours, low),
            "g_par": g_par, "step_mT": 1e3 * step, "meeting": meeting}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plot", metavar="FILE")
    main(**vars(parser.parse_args()))
