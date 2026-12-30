"""Nd3+:YVO4, Z1 to Y1 at 879 nm: a Lambda system, or a cycling line, in a small field.

The page is docs/tutorial_memory.md, part 2. Compared with M. Afzelius et al., arXiv:1002.2917:
g of Z1 and Y1 (p. 3, taken there from an earlier study), R = strength of the weaker pi line over
the stronger one from one ground state, calculated 0.270 at 45 degrees from c and 0.278 at 51
degrees (p. 4), measured 0.29(2) at 45 degrees and 0.31 T, and the fitted absorption depths of the
four lines (p. 5). The paper's R is calculated from the same g values as used here, so only the
measured value tests anything.

The crystal field is that of F. G. Anderson et al., Phys. Rev. B 50, 14802 (1994), Table IV
(p. 14807), with x in a mirror plane: "-4m2". It was fitted to levels, not to g or intensities. The
intensity parameters are not known and are drawn at random.

Decay across c over decay along c. The fitted depths measure absorption, and in a birefringent
crystal the ratio of the decay rates differs from that of the depths by the refractive indices. A
wave with E across c sees n_o, one with E along c n_e, so a depth goes as |d|^2 / n of its wave.
The decay into all directions goes as n_o |d|^2 for a dipole along c and as
(3 n_o^2 + n_e^2) |d|^2 / (4 n_o) for one across c (count the two waves of every direction). A
local-field factor of a direction of d acts alike in both and cancels. n_o = 1.97 and n_e = 2.18
at 879 nm are calculated, not measured there, from the Sellmeier equation of a supplier's data
sheet (Laser Components, YVO4):
https://www.lasercomponents.com/fileadmin/user_upload/home/Datasheets/diverse-laser-optics/laser-rods-crystals/yvo4crys.pdf

    python examples/17_nd_yvo4_lambda.py          # a few seconds
"""
import numpy as np

from starkfield import Hamiltonian, HyperfineLines, Ion, free_ion, library
from starkfield.hyperfine import SpinHamiltonian
from starkfield.optical import expand_intensity, intensity_basis

CF = {"B20": -141, "B40": 616, "B60": -1158, "B44": 1008, "B64": -285}           # cm^-1
FIELD = 0.31                                                                     # T
MEASURED = (0.29, 0.02)                                     # R of pi light at 45 degrees
DEPTHS_PI, DEPTHS_SIGMA = (0.75, 2.62), (0.070, 0.025)      # fitted, lines a-d and b-c, p. 5
N_O, N_E = 1.97, 2.18                                       # at 879 nm, see above
DEPTH_RATIO = sum(DEPTHS_SIGMA) / sum(DEPTHS_PI)            # absorption, one sigma over pi
SIGMA = DEPTH_RATIO * (3 * N_O**2 + N_E**2) / (4 * N_O * N_E)     # decay, across c over along c


def direction(degrees):
    """Unit vector at this angle from c, in the a-c plane."""
    t = np.radians(degrees)
    return np.array([np.sin(t), 0.0, np.cos(t)])


def from_tensors(spins, degrees, sign=1):
    """Lines from the two measured g tensors. They say nothing about the dipole between the two
    doublets; its c component is put in by hand, the unit matrix (sign 1) for x in a mirror plane
    and diag(1, -1) (sign -1) for x on a two-fold axis."""
    ed = np.zeros((3, 2, 2))
    ed[2] = np.diag([1.0, sign])
    return HyperfineLines.from_tensors(*spins, ed=ed).at(FIELD * direction(degrees))


def smaller(at):
    """Weaker over stronger pi line from the lower excited state."""
    r = at.lambda_ratio(0, 0, 1, "pi")
    return float(min(r, 1 / r)) if r else 0.0


def lines(scheme, y1, symbol, seed):
    """Lines Z1 - Y1 with random intensity parameters of the site group ``symbol``."""
    rng = np.random.default_rng(seed)
    A = expand_intensity({n: 1e-9 * rng.normal() for n in intensity_basis(symbol)}, symbol)
    return HyperfineLines(scheme, None, 0, y1, A=A, group=symbol)


def cyclicity(at):
    """(into pi light only, into all light) for the decay from the lower Y1 state back to the Z1
    state that pi light connects it with most strongly. All light: pi with weight 1, the two
    transverse directions with SIGMA; decay to other levels than Z1 is not counted,
    so the second number is an upper bound."""
    pi = at.branching(0, "pi")
    home = int(np.argmax(pi))
    total = pi.copy()
    for e in ((1, 0, 0), (0, 1, 0)):
        total += SIGMA * at.branching(0, e, k=(0, 0, 1))
    stay = total[home] / (1 + 2 * SIGMA)
    return (at.cyclicity(0, home, "pi"), float(1 / (1 - stay)))


def main():
    records = [library.load(f"nd-yvo4-{level}-afzelius2010") for level in ("z1", "y1")]
    # the paper: its equations need the printed g values negative
    spins = [SpinHamiltonian.from_tensors(0, g=-r.spin_hamiltonian().g, signs_known=True)
             for r in records]
    out = {}
    print("g values           Z1 par, perp      Y1 par, perp")
    measured = [(r.values["g_par"]["value"], r.values["g_perp"]["value"]) for r in records]
    print(f"  measured         {measured[0][0]:.3f}  {measured[0][1]:.3f}      "
          f"{measured[1][0]:.3f}  {measured[1][1]:.3f}")

    scheme = Hamiltonian(Ion("Nd3+"), "-4m2").solve({**free_ion("Nd3+"), **CF})
    y1 = int(scheme.multiplet("4F3/2").indices[0])
    model = []
    for level in (0, y1):
        g = scheme.g_tensor(level)
        model.append((g.along((0, 0, 1)), g.along((1, 0, 0))))
    out["g model"] = model
    print(f"  crystal field    {model[0][0]:.3f}  {model[0][1]:.3f}      "
          f"{model[1][0]:.3f}  {model[1][1]:.3f}")

    # ---- the ratio against the angle
    sets = [lines(scheme, y1, "-4m2", seed) for seed in range(30)]
    print(f"\nR of pi light at {FIELD} T against the angle from c")
    print("  angle   g tensors   crystal field (middle of 30 sets)   cycles: pi only   all light")
    out["R"], out["cycles"] = {}, {}
    for degrees in (0, 10, 20, 30, 45, 51, 60, 70, 80):
        tensor = smaller(from_tensors(spins, degrees))
        found = [s.at(FIELD * direction(degrees)) for s in sets]
        ratio = float(np.median([smaller(at) for at in found]))
        alone, every = cyclicity(found[0])
        out["R"][degrees], out["cycles"][degrees] = (tensor, ratio), (alone, every)
        text = "> 10000" if alone > 1e4 else f"{alone:.2f}"
        print(f"  {degrees:4}    {tensor:8.3f}    {ratio:8.3f}                            "
              f"{text:>10}   {every:8.2f}")

    angles = np.arange(0, 90.01, 0.1)
    curve = np.array([smaller(from_tensors(spins, a)) for a in angles])
    best = float(angles[curve.argmax()])
    flat = angles[curve >= 0.95 * curve.max()]
    out["maximum"] = (best, float(curve.max()), float(flat[0]), float(flat[-1]))
    print(f"  largest R from the g tensors: {curve.max():.3f} at {best:.0f} degrees; within 5 % of "
          f"it from {flat[0]:.0f} to {flat[-1]:.0f} degrees")
    change = abs(curve[460] - curve[440]) / 2
    out["per degree"] = change
    print(f"  at 45 degrees R changes by {change:.4f} per degree; measured: {MEASURED[0]:.2f}"
          f"({round(100 * MEASURED[1])})")

    # ---- the wrong axis setting
    wrong = [lines(scheme, y1, "-42m", seed) for seed in range(30)]
    ratio = float(np.median([smaller(s.at(FIELD * direction(45))) for s in wrong]))
    out["wrong"] = (smaller(from_tensors(spins, 45, -1)), ratio)
    print(f"\nthe other axis setting (x on a two-fold axis) at 45 degrees: R = {out['wrong'][0]:.2f} "
          f"from the g tensors, {out['wrong'][1]:.2f} from the crystal field")

    # ---- the four lines and the polarisation, at 45 degrees
    measured_g = from_tensors(spins, 45)
    ground, excited = measured_g.lower_energies, measured_g.upper_energies
    positions = excited[:, None] - ground[None, :]
    positions -= positions.mean()
    out["splittings"] = (float(np.diff(ground)[0]), float(np.diff(excited)[0]))
    out["positions"] = np.sort(positions.ravel())
    print(f"\nat 45 degrees, from the measured g: ground splitting {out['splittings'][0]:.2f} GHz, "
          f"excited {out['splittings'][1]:.2f} GHz; lines at "
          f"{' '.join(f'{v:+.2f}' for v in out['positions'])} GHz")
    at = sets[0].at(FIELD * direction(45))
    weak = int(at.lambda_ratio(0, 0, 1, "pi") > 1)       # the weaker pi partner
    out["polarisation"] = {}
    print("the weaker pi line over the stronger one, same two lines, other polarisations:")
    for name, e, k in (("E along c", (0, 0, 1), (1, 0, 0)),
                       ("E across c, in the plane of B and c", (1, 0, 0), (0, 1, 0)),
                       ("E across c and across B", (0, 1, 0), (1, 0, 0))):
        out["polarisation"][name] = float(at.lambda_ratio(0, weak, 1 - weak, e, k))
        print(f"  {name:36} {out['polarisation'][name]:.3f}")

    # ---- cyclicity: how much the sigma decay matters
    out["limit"] = 1 + 1 / (2 * SIGMA)
    out["decay over depth"] = SIGMA / DEPTH_RATIO
    print(f"\nfield along c: pi light is closed; all light gives {out['cycles'][0][1]:.1f} cycles "
          f"with sigma/pi = {SIGMA:.3f} per direction in decay, {DEPTH_RATIO:.3f} in absorption "
          f"({1 + 1 / (4 * SIGMA):.0f} and "
          f"{1 + 1 / SIGMA:.0f} for twice and half of it)")
    # those count only the decay back to Z1; the rest of the decay leaves the Lambda system
    f = 0.5                                              # an example, not a value for this ion
    beta = 1 - 1 / out["cycles"][0][1]
    out["cycles with f"] = 1 / (1 - f * beta)
    print(f"if only a fraction f of all decays ends in Z1: cycles = 1/(1 - f beta) with beta = "
          f"{beta:.3f}; {out['cycles with f']:.1f} for f = {f}")
    return out


if __name__ == "__main__":
    main()
