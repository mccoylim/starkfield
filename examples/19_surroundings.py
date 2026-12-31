"""Er3+:CaWO4, an even isotope: from the crystal structure to the limit that the 183W nuclei set to
the echo of the ion, and on to a hole pattern and a comb.

The page is docs/tutorial_surroundings.md. Numbers taken from papers:

* structure: R. M. Hazen, L. W. Finger and J. W. E. Mariathasan, J. Phys. Chem. Solids 46, 253
  (1985), ambient pressure, COD 9009627. The header of that file allows use within the scientific
  community with attribution to the article;
* M. Le Dantec et al., arXiv:2106.14974: g of the ground doublet Z1 (p. 4), the field of 67.2 mT
  in the ab plane (p. 5), 47 degrees from a and T2 = 23.2 +- 0.5 ms measured (p. 6), 27.2 ms
  calculated there (p. 15), 183W abundance 0.145 (p. 36);
* S. Ourari et al., arXiv:2301.03564: g of Z1 and of Y1 from optical spectra of an implanted
  sample (p. 16), lifetime of Y1 6.3 ms and optical line width 730 MHz (p. 2).

The share of decays that flip the spin, the optical depth and the optical T2 are assumed.

    python examples/19_surroundings.py          # well under a minute on one core
"""
import contextlib
import logging
import tempfile
import textwrap
from dataclasses import replace
from pathlib import Path

import numpy as np

from starkfield.cif import read_cif
from starkfield.coherence import nuclear_echo
from starkfield.hyperfine import SpinHamiltonian, isotope
from starkfield.holes import burn, hole_positions
from starkfield.memory import afc_best_finesse, afc_efficiency
from starkfield.nuclei import EchoModulation, coupling, host_nuclei

OPERATIONS = """x,y,z 1/2+x,1/2+y,1/2+z 3/4+y,1/4-x,1/4-z 1/4+y,3/4-x,3/4-z 3/4-y,1/4+x,1/4+z
1/4-y,3/4+x,3/4+z 1/2+x,y,1/2-z x,1/2+y,-z 1/2-x,-y,1/2+z -x,1/2-y,z 3/4-y,3/4+x,3/4-z
1/4-y,1/4+x,1/4-z 3/4+y,3/4-x,3/4+z 1/4+y,1/4-x,1/4+z -x,-y,-z 1/2-x,1/2-y,1/2-z""".split()
CIF = "\n".join([
    "data_CaWO4", "_cell_length_a 5.2429", "_cell_length_b 5.2429", "_cell_length_c 11.3737",
    "_cell_angle_alpha 90", "_cell_angle_beta 90", "_cell_angle_gamma 90",
    "loop_", "_symmetry_equiv_pos_as_xyz", *OPERATIONS,
    "loop_", "_atom_site_label", "_atom_site_fract_x", "_atom_site_fract_y", "_atom_site_fract_z",
    "Ca 0 0.25 0.625", "W 0 0.25 0.125", "O 0.1488 0.0038 0.2159"])

G = np.diag([8.38, 8.38, 1.247])                # Z1, arXiv:2106.14974
ABUNDANCE = 0.145                               # of 183W there; the isotope table has 0.1431
FIELD, ANGLE = 0.0672, 47.0                     # tesla, and degrees from a in the ab plane
LEFT_OVER = 1e-5                                # tesla, a field left over at "zero field"
#: (bath radius, r_pair) in angstrom; the second is the one used
BATHS = ((60, 15), (80, 15), (100, 15), (80, 10), (80, 20))
OCCUPATIONS = 3
TIMES = np.linspace(0, 60e-3, 61)               # total free evolution 2 tau, s
CALCULATED, MEASURED, ERROR = 27.2, 23.2, 0.5   # ms, arXiv:2106.14974
#: ms, quoted from the manual, not computed here: radius 110, r_pair 20, 3 baths, at 67 mT
CONVERGED = 27.6
# optical spectroscopy of arXiv:2301.03564: (g across c, g along c)
G_GROUND, G_EXCITED = (8.6, 1.4), (7.6, 1.3)
LIFETIME = 6.3e-3                               # s, of Y1
HOLE_FIELD = 1e-3                               # tesla, splittings far below the 730 MHz line
FLIP = 0.1                                      # assumed share of decays that flip the spin
PHOTONS, BURN_WIDTH = 20.0, 1e-3                # assumed dose; GHz
DEPTHS = (1.0, 4.0)                             # assumed peak optical depth of the comb
STORAGE, OPTICAL_T2 = 1e-6, 10e-6               # s; the T2 is assumed


def in_plane(size, angle=ANGLE):
    """A field of ``size`` tesla in the ab plane, ``angle`` degrees from a."""
    return size * np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle)), 0.0])


def doublet(g):
    return SpinHamiltonian.from_tensors(g=g, I=0).system()


def along_and_across(nucleus):
    """(A_par, A_perp) in kHz of a nucleus for the ion's spin along the field."""
    u = in_plane(1.0)
    v = coupling(nucleus, G) @ u                # g is the same everywhere in the ab plane
    return 1e6 * float(u @ v), 1e6 * float(np.linalg.norm(v - (u @ v) * u))


@contextlib.contextmanager
def log_to(handler):
    """What starkfield logs goes to ``handler`` alone; afterwards as before."""
    log = logging.getLogger("starkfield")
    before = log.handlers, log.propagate
    log.handlers, log.propagate = [handler], False
    try:
        yield
    finally:
        log.handlers, log.propagate = before


class Kept(logging.Handler):
    def __init__(self):
        super().__init__()
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def main():
    out = {}
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "cawo4.cif"
        path.write_text(CIF, encoding="utf-8")
        crystal = read_cif(path)
    w = replace(isotope("183W"), abundance=ABUNDANCE)
    ion = doublet(G)
    B = in_plane(FIELD)

    # ---- 1. the nuclei and their axes
    a_axis, c_axis = crystal.cartesian([1, 0, 0]), crystal.cartesian([0, 0, 1])
    print(f"CaWO4, the Ca site: symmetry {crystal.site_symmetry('Ca')}; a = {a_axis[0]:.4f} "
          f"angstrom along x, c = {c_axis[2]:.4f} angstrom along z")
    near = host_nuclei(crystal, "Ca", 6.0, "crystal", isotopes=[w])
    echo = EchoModulation(ion, 0, 1, B, near)
    shells: dict = {}
    for nucleus, row in zip(near, echo.frequencies):
        par, perp = along_and_across(nucleus)
        key = (round(nucleus.distance, 3), round(par, 1))
        shells.setdefault(key, []).append((nucleus, par, perp, 1e6 * row.a[0], 1e6 * row.b[0],
                                           row.contrast))
    out["shells"] = shells
    print(f"\n183W within 6 angstrom at {1e3 * FIELD:.1f} mT, {ANGLE:.0f} deg from a: distance "
          "(angstrom), couplings and splittings (kHz)")
    print("  positions  distance  one of them (x, y, z)     A_par  A_perp   lower   upper  "
          "contrast")
    for (distance, _), members in sorted(shells.items(), key=lambda s: (s[0][0], -s[0][1])):
        nucleus, par, perp, lower, upper, contrast = max(
            members, key=lambda m: tuple(np.round(m[0].position, 3)))
        x, y, z = np.round(nucleus.position, 3) + 0.0
        print(f"  {len(members):9d}  {distance:8.3f}  ({x:6.3f}, {y:6.3f}, {z:6.3f})  {par:8.1f}  "
              f"{perp:6.1f}  {lower:6.1f}  {upper:6.1f}  {contrast:8.3f}")

    # the two checks of the axes
    def unchanged(g):
        G2 = g @ g.T                        # g itself depends on the axes of the effective spin
        return all(np.allclose(R @ G2 @ R.T, G2) for R in crystal.site_rotations("Ca"))
    wrong_z = np.diag([1.247, 8.38, 8.38])
    out["invariant"] = (unchanged(G), unchanged(wrong_z))
    nearest = [n for n in near if n.distance < 3.8]
    turned = host_nuclei(crystal, "Ca", 3.8, np.array(
        [[1, 1, 0], [-1, 1, 0], [0, 0, np.sqrt(2)]]) / np.sqrt(2), isotopes=[w])
    out["nearest"] = sorted({round(along_and_across(n)[0]) for n in nearest})
    out["turned"] = sorted({round(along_and_across(n)[0]) for n in turned})
    kept_c = "yes" if out["invariant"][0] else "no"
    kept_x = "yes" if out["invariant"][1] else "no"
    print(f"\ng g^T is unchanged by every rotation of the Ca site: {kept_c}"
          f"; with its small value along x instead of z: {kept_x}")
    print(f"the 183W at 3.707 angstrom couple with A_par = {out['nearest'][0]} and "
          f"{out['nearest'][1]} kHz; with x taken along [110]\ninstead of a they would give "
          f"{out['turned'][0]} and {out['turned'][1]} kHz")

    # ---- 2. one nucleus, and where the frozen ion stops
    nucleus, _, _, lower, upper, contrast = max(
        (m for members in shells.values() for m in members),
        key=lambda m: (round(m[5], 6), tuple(np.round(m[0].position, 3))))
    x, y, z = np.round(nucleus.position, 3) + 0.0
    out["one"] = (lower, upper, contrast, 1 - 2 * contrast, 1 - 2 * ABUNDANCE * contrast)
    out["second order"] = 1e9 * echo.second_order
    tau = np.linspace(0, 100e-6, 2001)
    together = echo.two_pulse(tau)          # every position, by its abundance
    out["together"] = float(together.min())
    print(f"\none 183W at ({x:.3f}, {y:.3f}, {z:.3f}) angstrom, the deepest modulation:")
    print(f"  splittings {lower:.1f} kHz (ion in the lower state) and {upper:.1f} kHz (upper); "
          f"contrast {contrast:.3f}")
    print(f"  two-pulse amplitude V(tau) with this nucleus there: down to {out['one'][3]:.2f}; "
          f"over its abundance: down to {out['one'][4]:.2f}")
    print(f"  frequencies of V in tau: {lower:.1f}, {upper:.1f}, {abs(upper - lower):.1f} and "
          f"{upper + lower:.1f} kHz")
    print(f"  all {len(near)} positions within 6 angstrom: V falls to {out['together']:.2f}"
          f" within tau = {1e6 * tau[-1]:.0f} us")
    print(f"  frozen ion: splittings wrong by up to {out['second order']:.2f} Hz")

    kept = Kept()
    with log_to(kept):
        low = EchoModulation(ion, 0, 1, in_plane(LEFT_OVER), near)
    out["left over"] = (low.frozen, 1e6 * low.second_order, kept.messages)
    print(f"\nthe same nuclei at {1e6 * LEFT_OVER:.0f} uT, the warning:")
    print(textwrap.fill(kept.messages[0], 96, initial_indent="  ", subsequent_indent="  "))

    # ---- 3. all nuclei: the limit of T2
    print(f"\nT2 upper limit from 183W alone at {1e3 * FIELD:.1f} mT, {ANGLE:.0f} deg: pairs "
          f"(order 2), {OCCUPATIONS} baths, 2 tau up to {1e3 * TIMES[-1]:.0f} ms")
    print("  radius  r_pair  nuclei  T2 (ms)     x  times not used")
    out["baths"] = {}
    for radius, r_pair in BATHS:
        bath = host_nuclei(crystal, "Ca", float(radius), "crystal", isotopes=[w])
        with log_to(logging.NullHandler()):     # the table counts the times that are not used
            result = nuclear_echo(ion, 0, 1, B, bath, TIMES, r_pair=float(r_pair),
                                  occupations=OCCUPATIONS)
        t2 = result.t2()
        out["baths"][radius, r_pair] = (result.count, 1e3 * t2.seconds, t2.x, t2.left_out,
                                        t2.modulation)
        print(f"  {radius:6d}  {r_pair:6d}  {result.count:6.0f}  {1e3 * t2.seconds:7.2f}  "
              f"{t2.x:4.2f}  {t2.left_out:2d} of {len(TIMES)}")
    used = out["baths"][BATHS[1]][1]
    out["above"] = 100 * (used / CONVERGED - 1)
    print(f"  radius 80, r_pair 15: {used:.1f} ms; converged (manual, not computed here): "
          f"{CONVERGED} ms\n  so this smaller bath is {out['above']:.0f} % high")
    print(f"  arXiv:2106.14974: {CALCULATED} ms calculated, {MEASURED} +- {ERROR} ms measured")

    # ---- 5. holes
    B_hole = in_plane(HOLE_FIELD)

    def levels(across, along):
        return doublet(np.diag([across, across, along])).levels(B_hole)

    ground, excited = levels(*G_GROUND), levels(*G_EXCITED)
    table = [[1 - FLIP, FLIP], [FLIP, 1 - FLIP]]            # [upper, lower]
    lines = (ground, excited, table)
    features = {}
    for hole in hole_positions(lines):
        features.setdefault(round(1e3 * hole.offset, 1) + 0.0, hole)
    burnt = burn(lines, [(0.0, PHOTONS)], width=BURN_WIDTH)
    out["splittings"] = (1e3 * float(np.diff(ground)[0]), 1e3 * float(np.diff(excited)[0]))
    out["holes"] = {MHz: (hole.kind, float(burnt.spectrum(hole.offset)))
                    for MHz, hole in features.items()}
    print(f"\nholes at {1e3 * HOLE_FIELD:.0f} mT: ground doublet split by "
          f"{out['splittings'][0]:.1f} MHz, excited by {out['splittings'][1]:.1f} MHz")
    print(f"  assumed: burn width {1e3 * BURN_WIDTH:.0f} MHz, {PHOTONS:.0f} photons, "
          f"{100 * FLIP:.0f} % of the decays flip the spin")
    print("  offset (MHz)  kind      change of the absorption")
    for MHz, (kind, change) in sorted(out["holes"].items()):
        print(f"  {MHz:12.1f}  {kind:8}  {change:+.3f}")
    bulk = 1e3 * float(np.diff(levels(8.38, 1.247))[0])
    out["bulk"] = (bulk, bulk - out["splittings"][1])
    print(f"  with the ground g of the bulk crystal, 8.38 for {G_GROUND[0]}: "
          f"ground {bulk:.1f} MHz, "
          f"the inner antiholes at {out['bulk'][1]:.1f} MHz")

    # ---- the comb
    print("\ncomb with Gaussian teeth at the best finesse F; the peak optical depth d is assumed")
    print("    d  forward    F  backward    F")
    out["comb"] = {}
    for d in DEPTHS:
        row = []
        for direction in ("forward", "backward"):
            F = float(afc_best_finesse(d, direction=direction))
            row += [float(afc_efficiency(d, F, direction=direction)), F]
        out["comb"][d] = row
        print(f"  {d:3.0f}  {row[0]:7.3f}  {row[1]:3.1f}  {row[2]:8.3f}  {row[3]:3.1f}")
    out["decay"] = tuple(
        float(afc_efficiency(4, 5, storage_time=STORAGE, T2=T2) / afc_efficiency(4, 5))
        for T2 in (OPTICAL_T2, 2 * LIFETIME))
    print(f"  after {1e6 * STORAGE:.0f} us of storage the efficiency is "
          f"times {out['decay'][0]:.2f} "
          f"with an assumed optical T2 of {1e6 * OPTICAL_T2:.0f} us,\n  and times "
          f"{out['decay'][1]:.4f} with T2 = 2 T1 = {2e3 * LIFETIME:.1f} ms, the most that the "
          f"lifetime allows")
    return out


if __name__ == "__main__":
    main()
