# Clock points (ZEFOZ): fields where a transition has no first-order Zeeman shift.
import numpy as np
from starkfield import HyperfineLines, clock_points, draw_tensors, library, spread


def show(points, number):
    print("states   B (mT)                      f (MHz)  kHz/mT^2  width (Hz)")
    for p in points[:number]:
        B = np.round(1e3 * p.B, 2) + 0.0
        print(f"{p.lower} -> {p.upper}   {str(B):26}{1e3 * p.frequency:9.3f}{p.bend:10.3g}"
              f"{1e9 * p.width():12.3g}")


# 1. All pairs of the ground state of 141Pr3+:La2(WO4)3 up to 0.1 T, sorted by the width that a
# field noise of 10 uT (standard deviation of each component) makes
record = library.load("pr141-la2wo43-3h4-lovric2011")
points = clock_points(record.spin_hamiltonian(), 0.1, noise=1e-5, starts=40)
show(points, 4)

# the printed errors move the point; each sample is followed from the printed field
point = next(p for p in points if (p.lower, p.upper) == (3, 4) and p.frequency < 0.0127)
out = spread(point, draw_tensors(record, 50, seed=1))
print(f"3 -> 4 in 50 draws: lost {100 * out.lost:.0f} %, field +-",
      np.round(1e3 * np.nanstd(out.B, axis=0), 1), "mT,")
print(f"  frequency +- {1e3 * np.nanstd(out.frequency):.4f} MHz; at the printed field the "
      f"slope left is {out.residual:.3f} kHz/uT (rms)")


# 2. Optical lines 7F0 - 5D0 of 151Eu3+:Y2SiO5 from two records; MHz from the line centre
def eu(level):
    record = library.load(f"eu151-y2sio5-1-{level}-ma2017")
    return record.spin_hamiltonian().image(record.axis("C2"))  # the subsite of the clock field


lines = HyperfineLines.from_tensors(eu("7f0"), eu("5d0"))
show(clock_points(lines, 1.5, pairs=[(2, 2), (3, 2)], noise=1e-5, starts=30), 3)

# 3. Zero field of 171Yb3+:YVO4 (starts=0 looks there only; g_n of the nucleus given by hand)
yb = library.load("yb171-yvo4-z1-ruskuc2021").spin_hamiltonian(g_n=0.987)
zero = clock_points(yb, 0.05, starts=0)
for p in zero:
    print(f"{p.lower} -> {p.upper} at B = 0: {p.frequency:.3f} GHz,",
          "d2f/dB_a^2 =", ", ".join(f"{v:.1f}" for v in np.diag(p.curvature)), "GHz/T^2")
print(zero.notes[0])
