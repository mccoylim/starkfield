"""167Er3+:CaWO4: what the published tensors say about a microwave memory, and where they stop.

The page is docs/tutorial_memory.md, part 3. Two records of the ground doublet Z1, each fitted by its
authors to their own spectra:

* er167-cawo4-z1-marsh2026: J. A. Marsh et al., arXiv:2601.16362, the matrices on p. 4;
* er167-cawo4-z1-mair2026: G. Mair et al., arXiv:2611.38235 (a preprint), Table II, p. 10, with the
  terms of rank 3 and 4.

Both use the nuclear g factor of the bare nucleus. The nucleus of an ion in a crystal has another
one, which follows from the crystal field. Two published crystal fields give it here: E. G. Bernal,
J. Chem. Phys. 55, 2538 (1971), in the values that arXiv:0911.4818 (p. 1) quotes, and J. G.
Gualtieri and G. P. de Lhery, J. Chem. Phys. 55, 1541 (1971), the file in examples/literature.

The noise (7 uT, and 14 uT for host and erbium together) is from the two papers, the temperature of
50 mK from Marsh et al.

    python examples/18_er_cawo4_memory.py          # about 15 s
    python examples/18_er_cawo4_memory.py --full   # about 2 min: the slopes from all 2912 states
"""
import json
import logging
import sys
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np

from starkfield import Hamiltonian, Ion, clock_points, draw_tensors, free_ion, library, spread
from starkfield.constants import GHZ, H_SI, K_B_SI
from starkfield.field import convert
from starkfield.hyperfine import hyperfine_levels, spin_hamiltonian

DATA = Path(__file__).parent / "literature" / "er_cawo4_gualtieri1971.json"
# Bernal: A_n^m <r^n> in cm^-1
BERNAL = {"A20": 231.0, "A40": -90.0, "A44": 852.0, "A60": -0.6, "A64": 396.0, "A6-4": 75.0}
NOISE = 7e-6                                    # standard deviation of each field component, T
TEMPERATURE = 0.050                             # K
G_N = -0.1618                                   # bare nucleus; gives Table II of Marsh et al.
A_AXIS, B_AXIS, C_AXIS = (1, 0, 0), (0, 1, 0), (0, 0, 1)
# Table II of Marsh et al.: (lower, upper) state, field (T), MHz, |S2| in 1e-3 GHz/T^2
TABLE = {(5, 6): ((1.569, 0, 0), 449.6, 2.04), (13, 14): ((1.587, 0, 0), 441.8, 1.93),
         (14, 15): ((1.980, 0, 0), 445.6, 1.24), (6, 7): ((1.997, 0, 0), 455.4, 1.26),
         (12, 14): ((0, 0, 4.208), 77.40, 1240)}
ZERO_LINES = ((0, 15), (4, 11), (3, 12))        # K and the two G lines
MEASURED_T2 = {"K": 95, "G": 652}               # us, 34 ppm sample, Mair et al. p. 11
SCAN_STEP = 1e-4                                # T
SIZES = (0.2, 1.0)                              # T, fields for the slope of a nuclear line
EXTRA = 7                                       # the other doublets of the ground multiplet 4I15/2


def rotation(degrees):
    """Turn about c."""
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def populations(system, B):
    """Thermal population of each of the 16 states."""
    E = system.levels(B)
    p = np.exp(-(E - E[0]) * 1e9 * H_SI / (K_B_SI * TEMPERATURE))
    return p / p.sum()


def half_curvature(transition):
    """|S2| as Mair et al. define it: half the largest second derivative, GHz/T^2."""
    return float(np.abs(np.linalg.eigvalsh(transition.curvature)).max() / 2)


def paper_sum(system, pair, B, noise):
    """Mair et al., p. 11: 1/(pi T2) = |S1| dB + |S2| dB^2, S1 the slope at the field there is and
    S2 that of the line at zero field; GHz."""
    S1 = np.linalg.norm(system.transition(*pair, B).gradient)
    return float(S1 * noise + half_curvature(system.transition(*pair)) * noise**2)


def zero_field(model):
    """The clock lines at zero field between states 0-7 and 8-15 that a microwave drives."""
    between = [(i, j) for i in range(8) for j in range(8, 16)]        # the lines in the GHz range
    points = clock_points(model, 0.05, pairs=between, starts=0, noise=NOISE)
    return [p for p in points if np.linalg.norm(p.B) < 1e-6 and p.frequency > 0.1
            and np.linalg.norm(p.strength) > 0.1]


def along(model, pair, axis, b_max=3.0, starts=6):
    """The clock points of one line at positive fields along an axis, the weakest field first."""
    points = clock_points(model, b_max, pairs=[pair], directions=[axis], starts=starts)
    return sorted((p for p in points if p.B @ np.array(axis, float) > 1e-3),
                  key=lambda p: np.linalg.norm(p.B))


@contextmanager
def quiet():
    """Without the notes of the records, which the page says itself; afterwards as before."""
    log = logging.getLogger("starkfield")
    level = log.level
    log.setLevel(logging.ERROR)
    try:
        yield
    finally:
        log.setLevel(level)


@quiet()
def main(full=False):
    """full: diagonalise every crystal-field state where the default takes the ground multiplet."""
    records = [library.load(f"er167-cawo4-z1-{name}") for name in ("marsh2026", "mair2026")]
    marsh, mair = records[0].spin_hamiltonian(g_n=G_N), records[1].spin_hamiltonian()
    ring = marsh.system()

    # ---- the crystal fields: tensors, and the full second-order system, of the ion in each
    cf, Z2 = {}, {}
    for name, field in (("Bernal", convert(BERNAL, "ar", "starkfield")),
                        ("Gualtieri",
                         json.loads(DATA.read_text(encoding="utf-8"))["parameters"]["values"])):
        scheme = Hamiltonian(Ion("Er3+"), "S4").solve({**free_ion("Er3+"), **field})
        # the lattice tensor that turns the calculated quadrupole tensor into the measured one
        lattice = marsh.Q - spin_hamiltonian(scheme, 0, "167Er", lattice=np.zeros((3, 3))).Q
        Z2[name] = float(scheme.energies[1] - scheme.energies[0]) / GHZ    # GHz; one entry a doublet
        cf[name] = (spin_hamiltonian(scheme, 0, "167Er", lattice=lattice),
                    hyperfine_levels(scheme, "167Er", 0, lattice=lattice).system,
                    scheme, lattice)
    out = {}
    out["Z2"], out["measured T2"] = Z2, MEASURED_T2
    method = "full" if full else "truncated"
    how = ("all 2912 states of each crystal field" if full else
           f"the {8 * (2 * EXTRA + 2)} states of the ground multiplet ({2 * EXTRA + 2} electronic "
           f"times 8 nuclear), which give what all 2912 states give")

    # ---- zero field
    print("zero-field clock lines that a microwave drives: |S2| in MHz/mT^2, width in kHz")
    print("  set        states    GHz       |S2|   width at 7 uT   at 14 uT   drive (GHz/T)")
    out["zero"] = {}
    for name, model in (("marsh2026", marsh), ("mair2026", mair)):
        for p in zero_field(model):
            row = (p.frequency, p.bend / 2, p.width(NOISE), p.width(2 * NOISE),
                   float(np.linalg.norm(p.strength)))
            out["zero"][name, p.lower, p.upper] = row
            print(f"  {name:10} {(p.lower, p.upper)!s:8} {row[0]:.4f}  {1e-3 * row[1]:6.3g}   "
                  f"{1e6 * row[2]:10.3g}   {1e6 * row[3]:9.3g}   {row[4]:8.2g}")

    E = {name: 1e3 * model.system().levels() for name, model in (("marsh", marsh), ("mair", mair))}
    out["pairs"] = {name: (float(e[4] - e[3]), float(e[12] - e[11])) for name, e in E.items()}
    print(f"\nsplitting of the pairs of states behind the G lines, MHz: marsh2026 "
          f"{out['pairs']['marsh'][0] + 0.0:.3f} and {out['pairs']['marsh'][1] + 0.0:.3f}, "
          f"mair2026 {out['pairs']['mair'][0]:.3f} and {out['pairs']['mair'][1]:.3f}")

    # what the added terms do to |S2| at zero field
    moment = max(abs(half_curvature(replace(mair, g_n=h.g_n).system().transition(*pair))
                     / half_curvature(mair.system().transition(*pair)) - 1)
                 for h, *_ in cf.values() for pair in ZERO_LINES)
    missing = max(abs(half_curvature(second.transition(*pair))
                      / half_curvature(h.system().transition(*pair)) - 1)
                  for h, second, *_ in cf.values() for pair in ZERO_LINES)
    out["zero change"] = (float(moment), float(missing))
    print(f"at zero field |S2| of K and G changes by at most {100 * moment:.1f} % with the g_n of a "
          f"crystal field, and by at most\n{100 * missing:.1f} % between the full second-order "
          f"calculation of a crystal field and its own tensors")

    lines = mair.system()
    print("\nmair2026 with a static field left along c (lines K (0, 15), G (4, 11)), kHz")
    print("  left over   noise    rms K   rms G    sum K   sum G    K/G of the sum")
    out["residual"] = {}
    for noise in (NOISE, 2 * NOISE):
        for left in (0.0, 1e-5, 1.7e-5):
            B = (0, 0, left)
            rms = [1e6 * lines.transition(*pair, B).width(noise) for pair in ((0, 15), (4, 11))]
            total = [1e6 * paper_sum(lines, pair, B, noise) for pair in ((0, 15), (4, 11))]
            key = (round(1e6 * left), round(1e6 * noise))
            out["residual"][key] = (*rms, *total)
            print(f"  {key[0]:2d} uT       {key[1]:2d} uT   {rms[0]:6.2f}  {rms[1]:6.3f}   "
                  f"{total[0]:6.2f}  {total[1]:6.3f}   {total[0] / total[1]:5.1f}")
    out["measured ratio"] = MEASURED_T2["G"] / MEASURED_T2["K"]
    print(f"  measured: T2 = {MEASURED_T2['G']} us (G) and {MEASURED_T2['K']} us (K), ratio "
          f"{out['measured ratio']:.1f}")

    # ---- clock points along a, with the bare g_n and with that of each crystal field
    models = {"bare": marsh, **{name: replace(marsh, g_n=h.g_n) for name, (h, *_) in cf.items()}}
    points = {(pair, name): along(model, pair, A_AXIS, starts=40)
              for pair in ((4, 5), (5, 6), (13, 14), (6, 7), (14, 15))
              for name, model in models.items()}

    # ---- at a field: first Table II as printed, with the bare g_n
    print("\nTable II of Marsh et al. (calculated there) with g_n = -0.1618 (|S2| in 1e-3 GHz/T^2)")
    print("  states    field (T)         MHz             |S2|")
    print("            here   printed    here   printed  here   printed")
    out["table"] = {}
    for pair, (B, MHz, S2) in TABLE.items():
        here = along(marsh, pair, C_AXIS, 5.0) if B[2] else points[pair, "bare"]
        p = min(here, key=lambda p: np.linalg.norm(p.B - B))
        out["table"][pair] = (float(np.linalg.norm(p.B)), 1e3 * p.frequency, 1e3 * p.bend / 2)
        size, found, half = out["table"][pair]
        print(f"  {pair!s:9} {size:6.3f}  {max(B):6.3f}   {found:7.2f}  {MHz:7.2f}  {half:6.2f}  "
              f"{S2:6.2f}")

    # ---- the same with the g_n of the ion in the crystal
    out["g_n"] = {name: (float(h.g_n[0, 0]), float(h.g_n[2, 2])) for name, (h, *_) in cf.items()}
    print(f"\ng_n across and along c: bare nucleus {G_N} and {G_N}; "
          + "; ".join(f"{name} {perp:.2f} and {par:.2f}" for name, (perp, par) in out["g_n"].items()))
    print("\nclock points along a up to 3 T, mT (MHz): tensors of marsh2026 with three values of g_n")
    print(f"  {'states':9} {'bare':42} {'Bernal':28} Gualtieri")
    out["moved"] = {}
    for pair in ((4, 5), (5, 6), (13, 14), (6, 7), (14, 15)):
        out["moved"][pair] = {name: [(1e3 * float(np.linalg.norm(p.B)), 1e3 * p.frequency)
                                     for p in points[pair, name]] for name in models}
        cells = ["  ".join(f"{B:.1f} ({f:.1f})" for B, f in found) or "none"
                 for found in out["moved"][pair].values()]
        print(f"  {pair!s:9} {cells[0]:42} {cells[1]:28} {cells[2]}")

    # ---- the crystal fields' own full systems: their own g and A, and every second-order term
    print("\nthe line (5, 6) in the full second-order system of each crystal field, fields in the "
          "ab plane\nup to 0.1 T; one point for each azimuth from a, modulo 90 deg; width at 7 uT")
    print("  crystal field   mT     azimuth (deg)    MHz    width (Hz)   turned by 22.5 deg: "
          "width (Hz), shift (kHz)")
    turn = np.array([[np.cos(np.pi / 8), -np.sin(np.pi / 8), 0],
                     [np.sin(np.pi / 8), np.cos(np.pi / 8), 0], [0, 0, 1]])
    out["own"], out["own (4, 5)"], out["own high"] = {}, {}, {}
    near = {1: [], 5: []}                      # widths that many degrees off a point's azimuth
    for name, (_, second, *_) in cf.items():
        search = clock_points(second, 0.1, pairs=[(5, 6)], directions=[A_AXIS, B_AXIS], starts=20,
                              noise=NOISE)
        found = {}
        for p in search:
            mT = 1e3 * float(np.linalg.norm(p.B))
            if 5 < mT < 100:
                azimuth = round(float(np.degrees(np.arctan2(p.B[1], p.B[0])))) % 90
                found.setdefault((azimuth, round(mT, 1)), p)
        out["own"][name] = []
        for (azimuth, _), p in sorted(found.items()):
            off = second.transition(5, 6, turn @ p.B)
            row = (1e3 * float(np.linalg.norm(p.B)), azimuth, 1e3 * p.frequency, 1e9 * p.width(),
                   1e9 * off.width(NOISE), 1e6 * (off.frequency - p.frequency))
            out["own"][name].append(row)
            for degrees, widths in near.items():
                widths += [1e9 * second.transition(5, 6, rotation(d) @ p.B).width(NOISE)
                           for d in (degrees, -degrees)]
            print(f"  {name:13} {row[0]:6.2f}   {row[1]:6d}        {row[2]:7.2f}   {row[3]:7.2g}   "
                  f"              {row[4]:7.0f}    {row[5]:6.0f}")
    for name, (_, second, *_) in cf.items():
        search = clock_points(second, 0.3, pairs=[(4, 5)], directions=[A_AXIS, B_AXIS], starts=16)
        out["own (4, 5)"][name] = sorted({round(1e3 * float(np.linalg.norm(p.B)), 1)
                                          for p in search if np.linalg.norm(p.B) > 1e-3})
        high = [float(np.linalg.norm(p.B)) for pair in ((5, 6), (13, 14), (6, 7), (14, 15))
                for p in clock_points(second, 3.0, pairs=[pair], directions=[A_AXIS, B_AXIS],
                                      starts=8)]
        out["own high"][name] = max(high)
        print(f"  {name}: (4, 5) up to 0.3 T only at {out['own (4, 5)'][name]} mT; the lines near "
              f"1.6 and 2 T of Table II have their\n    largest clock field at {max(high):.2f} T "
              f"(searched to 3 T)")

    # where second order stops: the same two levels of one crystal field, with more levels
    _, second, scheme, lattice = cf["Gualtieri"]
    strong = np.array([[1.57, 0, 0], [2.65, 0, 0]])
    E = hyperfine_levels(scheme, "167Er", 0, strong, method=method, extra=EXTRA,
                         lattice=lattice).energies
    out["second order off"] = tuple(
        1e3 * abs(float(np.subtract(*second.levels(B)[[j, i]]) - (levels[j] - levels[i])))
        for B, levels, (i, j) in zip(strong, E, ((5, 6), (13, 14))))
    print(f"  second order is off by {out['second order off'][0]:.0f} MHz on (5, 6) at 1.57 T along a "
          f"and by {out['second order off'][1]:.0f} MHz on (13, 14) at\n  2.65 T (Gualtieri)")

    # ---- the line to try: how finely to scan, and what else moves it
    chosen = points[(5, 6), "bare"][0]
    size = float(np.linalg.norm(chosen.B))
    u = chosen.B / size
    tilt = np.radians(1.0)
    pop = populations(ring, chosen.B)
    out["chosen"] = (1e3 * size, 1e3 * chosen.frequency, float(np.linalg.norm(chosen.strength)),
                     float(pop[5] - pop[6]))
    print(f"\n(5, 6) of marsh2026 along a: {out['chosen'][0]:.1f} mT, {out['chosen'][1]:.1f} MHz, "
          f"drive {out['chosen'][2]:.0f} GHz/T, population difference "
          f"{100 * out['chosen'][3]:.1f} %")
    out["offsets"] = {}
    for name, B in (("at the point", chosen.B), ("|B| 0.1 mT too large", chosen.B + SCAN_STEP * u),
                    ("tilted by 1 deg to c", size * (np.cos(tilt) * u
                                                     + np.sin(tilt) * np.array(C_AXIS, float)))):
        out["offsets"][name] = 1e9 * ring.transition(5, 6, B).width(NOISE)
        print(f"  {name:22} width at 7 uT {out['offsets'][name]:6.2g} Hz")
    out["step"] = 1e3 * SCAN_STEP                                             # mT
    out["off azimuth"] = {degrees: (min(w), max(w)) for degrees, w in near.items()}
    for degrees, (low, high) in out["off azimuth"].items():
        print(f"  {degrees} deg off the azimuth of a point, in the two crystal fields: {low:.0f} to "
              f"{high:.0f} Hz")
    scatter = spread(chosen, draw_tensors(records[0], 100, seed=1, g_n=G_N))
    out["spread"] = 1e3 * float(np.nanstd(np.linalg.norm(scatter.B, axis=1)))
    reversed_ = replace(marsh, A=-marsh.A, Q=-marsh.Q)
    there = along(reversed_, (5, 6), A_AXIS, 0.2, starts=10)[0]
    out["reversed"] = 1e3 * float(np.linalg.norm(there.B))
    print(f"  errors that Marsh et al. print, 100 draws: the field scatters by {out['spread']:.1f} "
          f"mT (rms)\n  with the signs of A and Q both reversed the point is at "
          f"{out['reversed']:.1f} mT")

    # ---- the measurement that decides g_n: one nuclear line in a field across c
    across = [np.array([np.cos(a), np.sin(a), 0]) for a in np.radians((0, 45))]
    print(f"\nslope of the nuclear line (3, 4) with the size of a field across c, MHz/T, at 0 and 45 "
          f"deg from a, from\n{how}.\ng_n read: the value with which the g, A and Q of that crystal "
          f"field give the mean of the two slopes")
    print("  field  model                0 deg   45 deg    mean   g_n read  g_n true   "
          "second order at 0, 45")
    out["slopes"] = {}
    for B0 in SIZES:
        s = [1e3 * float(ring.transition(3, 4, B0 * u).gradient @ u) for u in across]
        out["slopes"]["bare", B0] = (*s, float(np.mean(s)))
        print(f"  {B0:.1f} T  marsh2026, bare g_n  {s[0]:6.1f}  {s[1]:6.1f}  {np.mean(s):6.1f}")
    for name, (h, second, scheme, lattice) in cf.items():
        fields = np.array([B0 * (1 + d) * u for B0 in SIZES for u in across for d in (-2e-3, 2e-3)])
        E = hyperfine_levels(scheme, "167Er", 0, fields, method=method, extra=EXTRA,
                             lattice=lattice).energies
        f = 1e3 * (E[:, 4] - E[:, 3])
        slopes = (f[1::2] - f[::2]).reshape(2, 2) / (4e-3 * np.array(SIZES)[:, None])
        for B0, s in zip(SIZES, slopes):
            s0, s1 = (1e3 * replace(h, g_n=g * np.eye(3), octupole=None, hexadecapole=None).system()
                      .transition(3, 4, (B0, 0, 0)).gradient[0] for g in (0.0, -10.0))
            read, *each = -10.0 * (np.array([s.mean(), *s]) - s0) / (s1 - s0)
            other = [1e3 * float(second.transition(3, 4, B0 * u).gradient @ u) for u in across]
            out["slopes"][name, B0] = (float(s[0]), float(s[1]), float(s.mean()), float(read), *other,
                                        *(float(g) for g in each))
            print(f"  {B0:.1f} T  {name:19}  {s[0]:6.1f}  {s[1]:6.1f}  {s.mean():6.1f}   "
                  f"{read:7.1f}   {h.g_n[0, 0]:7.1f}   {other[0]:8.1f}  {other[1]:6.1f}")
    B = (SIZES[0], 0, 0)
    t = ring.transition(3, 4, B)
    pop = populations(ring, B)
    _, states = np.linalg.eigh(ring.hamiltonian(B))
    drive = np.linalg.norm([states[:, 4].conj() @ h @ states[:, 3] for h in ring.H1])
    out["line"] = (1e3 * t.frequency, float(drive), float(pop[3] - pop[4]))
    print(f"  the line in marsh2026 at {SIZES[0]} T: {out['line'][0]:.1f} MHz, drive "
          f"{out['line'][1]:.1f} GHz/T, population difference {100 * out['line'][2]:.1f} %")
    return out


if __name__ == "__main__":
    main("--full" in sys.argv[1:])
