"""151Eu3+:Y2SiO5, site 1: from the published tensors to a memory at a clock field.

The page is docs/tutorial_memory.md, part 1. Tensors: Y. Ma et al., arXiv:1711.01814, Table 1, p. 9
(library records eu151-y2sio5-1-{7f0,5d0}-ma2017). They are compared with

* the 21 measured branching ratios of arXiv:2507.05140, Table II, p. 10 (bold entries), at
  (-30.8, 227, 0) mT in D1, D2, b (p. 11). They choose among the sign solutions;
* the zero-field table measured in an earlier study, arXiv:1710.07591, Table II, p. 8 (errors 3
  points). It is not used for the choice;
* the clock field of Ma et al. (Fig. 5, p. 12), and the field that arXiv:2511.12537 measured
  (p. 2), with its calculated branching table (Table I, p. 2).

The tensors were fitted by their authors to their own spectra, so agreement with the zero-field
splittings is no test. The noise of 10 uT and the window of 1 MHz below are examples, not
measurements.

    python examples/16_eu_yso_memory.py          # a few seconds
"""
import numpy as np

from starkfield import HyperfineLines, clock_points, draw_tensors, library, spread
from starkfield.hyperfine import branching, match_branching

NOISE = 1e-5                                # standard deviation of each field component, T
WINDOW = 1.0                                # MHz: lines closer than this are not told apart
x = np.nan
# rows: ground levels, columns: excited levels, both from the lowest; percent
MEASURED = np.array([[84.7, 3.6, 2.7, 7.8, x, 3.5], [3.8, 85.5, 7.5, x, x, x],
                     [9.0, x, 62.9, 4.0, x, 18.5], [x, 7.2, x, 64.8, 16.8, x],
                     [x, x, 17.2, x, 4.8, 72.7], [x, x, 6.0, 15.5, 73.0, x]]) / 100
ZERO_FIELD = np.array([[85, 10, 5], [12, 68, 20], [3, 22, 75]]) / 100          # doublets
LV_TABLE = np.array([[57, 18, 12, 10, 1, 2], [32, 54, 1, 6, 0, 7], [6, 18, 44, 10, 1, 21],
                     [0, 10, 14, 42, 4, 30], [4, 0, 23, 27, 8, 38], [1, 0, 6, 5, 86, 2]]) / 100
MA_FIELD = 1.261 * np.array([-0.5914, 0.5239, 0.6130])          # T, frame of the tensors
LV_SIZE, LV_DIRECTION = 1.2968, np.array([-0.544, -0.601, 0.586])     # T, D1 x D2 x b of Lv
MA_DIRECTION = np.array([-0.5600, 0.5073, 0.6550])     # the same field in D1, D2, b as Ma et al. print it
MA_FIT_KHZ = 14.0                                       # error of their fit, per peak (p. 8)
# splittings at that field as Lv et al. draw them in Fig. 2a (p. 3), MHz, ground and excited
LV_LEVELS = ((0.890, 40.473, 12.456, 11.674, 39.410), (23.871, 55.993, 23.265, 79.902, 21.905))


def angle(a, b):
    """Degrees between two directions."""
    c = a @ b / np.linalg.norm(a) / np.linalg.norm(b)
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def main():
    records = [library.load(f"eu151-y2sio5-1-{level}-ma2017") for level in ("7f0", "5d0")]
    ground, excited = (r.spin_hamiltonian() for r in records)
    out = {}

    print("zero-field splittings, MHz (fitted by the authors)")
    for name, one in (("7F0", ground), ("5D0", excited)):
        levels = 1e3 * one.system().levels()
        out[name] = levels[2::2] - levels[:-2:2]
        print(f"  {name}: {out[name][0]:.2f} {out[name][1]:.2f}")

    # ---- the subsite, then the signs
    c2 = records[0].axis("C2")
    other = ground.image(c2)
    out["at Ma field"] = [1e3 * h.system().transition(2, 3, MA_FIELD).frequency
                            for h in (ground, other)]
    print(f"\n3g-4g at the printed clock field: {out['at Ma field'][0]:.2f} MHz with the printed "
          f"tensors, {out['at Ma field'][1]:.3f} MHz with their image")
    ground, excited = other, excited.image(c2)

    frame = records[0].crystal_axes()                        # rows D1, D2, b
    rabi_field = np.array([-30.8, 227.0, 0.0]) / 1e3 @ frame
    first, second = match_branching(ground, excited, [(rabi_field, MEASURED)], error=0.02)[:2]
    out["match"] = (first.rms, first.largest, second.rms)
    out["printed"] = float(np.nanmax(np.abs(branching(ground, excited, rabi_field) - MEASURED)))
    print("\nsign choice from 21 measured ratios at 230 mT, deviations in points")
    print(f"  printed signs: largest {100 * out['printed']:.0f}")
    print(f"  best solution: rms {100 * first.rms:.1f}, largest {100 * first.largest:.1f}; "
          f"next best: rms {100 * second.rms:.1f}")
    for name, lower, upper in (("printed", ground, excited), ("chosen", first.lower, first.upper)):
        table = branching(lower, upper).reshape(3, 2, 3, 2).sum((1, 3)) / 2
        out[f"zero {name}"] = float(np.abs(table - ZERO_FIELD).max())
    print(f"  zero-field table, not used: chosen within {100 * out['zero chosen']:.1f}, printed "
          f"signs within {100 * out['zero printed']:.1f}")
    ground, excited = first.lower, first.upper

    # ---- the clock field
    system = ground.system()
    points = clock_points(system, 1.5, pairs=[(2, 3)], noise=NOISE, starts=40)
    print("\nclock points of 3g-4g with every field component within 1.5 T")
    for p in points:
        print(f"  |B| = {np.linalg.norm(p.B):.4f} T: {1e3 * p.frequency:.3f} MHz, largest "
              f"curvature {p.bend:.3g} kHz/mT^2, width {1e9 * p.width():.2g} Hz")
    point = min(points, key=lambda p: abs(np.linalg.norm(p.B) - 1.261))
    size = float(np.linalg.norm(point.B))
    u = point.B / size
    out["clock"] = (size, 1e3 * point.frequency, 1e9 * point.width(), point.bend)
    crystal = frame @ u
    turned = np.array([LV_DIRECTION[1], -LV_DIRECTION[0], LV_DIRECTION[2]])   # if (-D2, D1)
    out["Lv angles"] = tuple(min(a, 180 - a) for a in (angle(crystal, v)
                                                       for v in (LV_DIRECTION, turned)))
    print(f"  direction in the frame of the tensors: {np.round(u, 4)}")
    print(f"  direction in D1, D2, b of Ma et al.: {np.round(crystal, 3)}")
    print(f"  measured by Lv et al.: {LV_SIZE} T along {LV_DIRECTION} in their D1 x D2 x b; "
          f"size ratio {LV_SIZE / size:.3f}")
    print(f"  their direction is {out['Lv angles'][0]:.0f} deg from ours if the axes are the same, "
          f"{out['Lv angles'][1]:.1f} deg if their D1, D2 are -D2, D1 of Ma et al.")
    # other relations of the axes; the other subsite is the turn by 180 deg about b
    flipped = LV_DIRECTION * [1, -1, 1]                       # D2 alone reversed
    both = turned * [-1, -1, 1]                               # D1, D2 = D2, -D1
    out["D2 reversed"] = angle(crystal, flipped)
    out["other subsite"] = angle(crystal * [-1, -1, 1], both)
    out["Ma angle"] = angle(crystal, MA_DIRECTION)
    print(f"  {out['D2 reversed']:.1f} deg with D2 alone reversed; with D1, D2 = D2, -D1 the other "
          f"subsite is {out['other subsite']:.1f} deg from their direction")
    print(f"  Ma et al. print their clock field as {MA_DIRECTION} in D1, D2, b: "
          f"{out['Ma angle']:.1f} deg from ours")

    # ---- how exactly the field has to be set
    across = np.linalg.svd(u[None])[2][1:]                   # two directions normal to the field
    turns = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    around = np.cos(turns)[:, None] * across[0] + np.sin(turns)[:, None] * across[1]
    cases = [("at the point", [point.B]),
             ("|B| 1 mT too large", [point.B + 1e-3 * u]),
             ("1 mT across", point.B + 1e-3 * around),
             ("tilted by 0.1 deg", size * (np.cos(np.radians(0.1)) * u
                                           + np.sin(np.radians(0.1)) * around)),
             ("tilted by 1 deg", size * (np.cos(np.radians(1.0)) * u
                                         + np.sin(np.radians(1.0)) * around))]
    print(f"\nfield noise {1e6 * NOISE:.0f} uT per component; over all directions of the offset:")
    print("  field                  shift (Hz) up to   slope (kHz/mT)      width (Hz)")
    out["offsets"] = {}
    for name, fields in cases:
        found = [system.transition(2, 3, B) for B in fields]
        shift = max(abs(t.frequency - point.frequency) for t in found) * 1e9
        slopes = [1e3 * np.linalg.norm(t.gradient) for t in found]
        widths = [1e9 * t.width(NOISE) for t in found]
        out["offsets"][name] = (shift, min(widths), max(widths))
        slope = f"{min(slopes):.3f} to {max(slopes):.3f}"
        line = f"{min(widths):.3g} to {max(widths):.3g}"
        print(f"  {name:20} {round(shift, 1) + 0.0:14.1f}     {slope:16}  {line}")

    # ---- what the printed errors allow
    samples = draw_tensors(records[0], 200, seed=1, like=ground)
    scatter = spread(point, samples)
    distance = np.linalg.norm(scatter.B - point.B, axis=1)
    lengths = np.linalg.norm(scatter.B, axis=1)
    tilt = np.array([angle(B, u) for B in scatter.B])
    out["spread"] = tuple(float(np.percentile(v, 68)) for v in
                          (1e3 * distance, tilt, 1e3 * np.abs(lengths - size)))
    out["spread"] += (1e6 * float(np.std(scatter.frequency)),
                      1e6 * float(np.std(scatter.at_nominal)), 1e3 * scatter.residual)
    print("\nprinted errors of the 7F0 record, each value drawn on its own, 200 times")
    print(f"  68 % of the clock points lie within {out['spread'][0]:.0f} mT of the nominal one "
          f"({out['spread'][1]:.1f} deg, {out['spread'][2]:.0f} mT in size)")
    print(f"  frequency at the followed point: +- {out['spread'][3]:.1f} kHz; at the nominal field "
          f"+- {out['spread'][4]:.0f} kHz, slope left {out['spread'][5]:.1f} kHz/mT (rms)")

    # are draws like these still a fit of the data? The fit used spectra at 80 mT, along the 201
    # directions of its Eq. (3) (p. 5): the four lines from the lowest doublet to the middle one and
    # the four from the middle to the upper one
    t = np.linspace(-1, 1, 201)
    round_ = np.sqrt(1 - t**2)
    grid = 0.08 * np.stack([round_ * np.cos(6 * np.pi * t), round_ * np.sin(6 * np.pi * t), t], 1)

    def lines(h):
        """(the five splittings between neighbouring levels, the eight fitted lines), GHz."""
        one = h.system()
        E = np.array([one.levels(B) for B in grid])
        eight = [E[:, i + 2] - E[:, j] for low in (0, 2) for i in (low, low + 1)
                 for j in (low, low + 1)]
        return np.diff(E, axis=1), np.array(eight)

    nominal = lines(ground)
    moved = [[np.sqrt(np.mean((a - b)**2)) for a, b in zip(lines(s), nominal)] for s in samples]
    splittings, eight = 1e6 * np.median(moved, axis=0)
    out["draws move"] = (float(splittings), float(eight))
    out["fit error"] = MA_FIT_KHZ
    print(f"  at the 80 mT of the fitted spectra one draw moves the eight fitted lines by "
          f"{eight:.0f} kHz and the\n  splittings by {splittings:.0f} kHz (rms, median of the "
          f"draws); Ma et al. state about {MA_FIT_KHZ:.0f} kHz per peak")

    # ---- the optical lines there
    at = HyperfineLines.from_tensors(ground, excited).at(point.B)
    strength, frequency = at.strength().T, 1e3 * at.frequency.T          # [ground, excited]
    out["Lv table"] = float(np.abs(strength - LV_TABLE).max())
    printed = branching(records[0].spin_hamiltonian().image(c2),
                        records[1].spin_hamiltonian().image(c2), point.B)
    out["Lv table, printed"] = float(np.abs(printed - LV_TABLE).max())
    print(f"\nbranching at the clock field against the CALCULATED table of Lv et al.: chosen "
          f"within {100 * out['Lv table']:.1f} points, printed signs within "
          f"{100 * out['Lv table, printed']:.0f}")
    levels = [1e3 * at.lower_energies, 1e3 * at.upper_energies]
    for name, e in zip(("7F0", "5D0"), levels):
        print(f"  {name} splittings, MHz: {' '.join(f'{v:.2f}' for v in np.diff(e))}")
    apart = [np.diff(e) - np.array(theirs) for e, theirs in zip(levels, LV_LEVELS)]
    out["Lv splittings"] = tuple(float(np.abs(d).max()) for d in apart)
    print(f"  calculated by Lv et al. (Fig. 2a): ground within {out['Lv splittings'][0]:.2f} MHz, "
          f"excited within {out['Lv splittings'][1]:.2f} MHz")
    scaled = HyperfineLines.from_tensors(ground, excited).at(LV_SIZE * u)
    apart = [np.diff(e) - np.array(theirs) for e, theirs in
             zip((1e3 * scaled.lower_energies, 1e3 * scaled.upper_energies), LV_LEVELS)]
    out["Lv splittings, measured size"] = tuple(float(np.abs(d).max()) for d in apart)
    print(f"  the same at {LV_SIZE} T along the direction found here: ground within "
          f"{out['Lv splittings, measured size'][0]:.2f} MHz, excited within "
          f"{out['Lv splittings, measured size'][1]:.2f} MHz")

    print("\nLambda systems on the clock pair 3g, 4g (lines in MHz from the line centre)")
    print("  to     3g line  strength    4g line  strength   smaller/larger   product")
    out["lambda"] = []
    for e in range(6):
        ratio = at.lambda_ratio(e, 2, 3)
        ratio = min(ratio, 1 / ratio)
        a, b = strength[2, e], strength[3, e]
        out["lambda"].append((float(a), float(b), ratio))
        print(f"  {e + 1}e  {frequency[2, e]:9.2f}  {a:8.3f}  {frequency[3, e]:9.2f}  {b:8.3f}"
              f"   {ratio:14.2f}  {a * b:8.3f}")

    names = [(g, e) for g in range(6) for e in range(6)]
    close = [(p, q) for i, p in enumerate(names) for q in names[i + 1:]
             if abs(frequency[p] - frequency[q]) < WINDOW]
    strong = [(p, q) for p, q in close if min(strength[p], strength[q]) >= 0.05]
    out["close"] = (len(close), len(strong))
    print(f"\nline pairs of one ion closer than {WINDOW:g} MHz: {len(close)} of 630; both lines "
          f"with a strength of 0.05 or more: {len(strong)}")
    for p, q in strong:
        print(f"  {p[0] + 1}g-{p[1] + 1}e and {q[0] + 1}g-{q[1] + 1}e: "
              f"{abs(frequency[p] - frequency[q]):.2f} MHz apart")
    theirs = abs(LV_LEVELS[1][2] - LV_LEVELS[0][2] - LV_LEVELS[0][3])
    out["3g-3e to 5g-4e, Lv"] = theirs
    print(f"  3g-3e to 5g-4e with the splittings of Lv et al.: {theirs:.2f} MHz")
    out["nearest"] = {}
    for e in (2, 3, 5):
        for g in (2, 3):
            gap, other = min((abs(frequency[g, e] - frequency[q]), q) for q in names
                             if q != (g, e) and strength[q] >= 0.05)
            out["nearest"][g, e] = float(gap)
            print(f"  nearest line of strength 0.05 or more to {g + 1}g-{e + 1}e: "
                  f"{other[0] + 1}g-{other[1] + 1}e, {gap:.2f} MHz away")
    return out


if __name__ == "__main__":
    main()
