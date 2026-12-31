"""Er3+:CaWO4, an even isotope: how long the spin lives, what cuts its echo short, and how far
each number can be trusted.

The page is docs/tutorial_rates.md. Numbers taken from papers:

* structure: R. M. Hazen, L. W. Finger and J. W. E. Mariathasan, J. Phys. Chem. Solids 46, 253
  (1985), ambient pressure, COD 9009627. The header of that file allows use within the scientific
  community with attribution to the article;
* crystal field: E. G. Bernal, J. Chem. Phys. 55, 2538 (1971), in the values that arXiv:0911.4818
  (p. 1) quotes;
* sound and cut-off: arXiv:2408.04732, Lame constants mu 40.78 and lambda 57.94 GPa (Table 3),
  largest acoustic phonon frequency 2.72 THz (Table 5);
* first excited level of Er3+:CaWO4, 20.3 cm^-1: arXiv:2301.03564, Table S1;
* M. Le Dantec et al., arXiv:2106.14974: g (p. 4), the field of 67.2 mT (p. 5), 47 degrees from a
  and T2 = 23.2 +- 0.5 ms (p. 6), erbium without nuclear spin 0.7e13 cm^-3 (p. 24), line widths
  and excitation bandwidths (pp. 29, 30), instantaneous diffusion, calculated (pp. 29, 30) and
  fitted (p. 31), T1 = 4.8 s tanh(h nu / 2 k T) up to 0.52 K (pp. 31, 32).

Assumptions of this page: point charges -2 on the eight nearest O for the strain coupling; 7.881
GHz for the measured T1 (its figure gives no frequency or angle); the rates of section 2 are made up
from the published law; 1 ppm of erbium as a second concentration; for 167Er the quadrupole of the
open shell alone (starkfield warns that the lattice part is missing).

    python examples/20_rates.py          # well under a minute on one core
"""
import contextlib
import logging
import tempfile
import textwrap
from dataclasses import replace
from pathlib import Path

import numpy as np

from starkfield import Hamiltonian, Ion, dopants, free_ion
from starkfield.cif import read_cif
from starkfield.coherence import nuclear_echo
from starkfield.constants import GHZ, H_SI, K_B, K_B_SI
from starkfield.field import convert, rotate
from starkfield.hyperfine import SpinHamiltonian, isotope
from starkfield.ligand_field import point_charge_field
from starkfield.nuclei import host_nuclei
from starkfield.relaxation import Lattice, SpinLattice, fit_rates
from starkfield.response import strain_coupling

OPERATIONS = """x,y,z 1/2+x,1/2+y,1/2+z 3/4+y,1/4-x,1/4-z 1/4+y,3/4-x,3/4-z 3/4-y,1/4+x,1/4+z
1/4-y,3/4+x,3/4+z 1/2+x,y,1/2-z x,1/2+y,-z 1/2-x,-y,1/2+z -x,1/2-y,z 3/4-y,3/4+x,3/4-z
1/4-y,1/4+x,1/4-z 3/4+y,3/4-x,3/4+z 1/4+y,1/4-x,1/4+z -x,-y,-z 1/2-x,1/2-y,1/2-z""".split()
A, C = 5.2429, 11.3737                                  # angstrom
CIF = "\n".join([
    "data_CaWO4", f"_cell_length_a {A}", f"_cell_length_b {A}", f"_cell_length_c {C}",
    "_cell_angle_alpha 90", "_cell_angle_beta 90", "_cell_angle_gamma 90",
    "loop_", "_symmetry_equiv_pos_as_xyz", *OPERATIONS,
    "loop_", "_atom_site_label", "_atom_site_fract_x", "_atom_site_fract_y", "_atom_site_fract_z",
    "Ca 0 0.25 0.625", "W 0 0.25 0.125", "O 0.1488 0.0038 0.2159"])

BERNAL = {"A20": 231.0, "A40": -90.0, "A44": 852.0, "A60": -0.6, "A64": 396.0,
          "A6-4": 75.0}                                 # A_n^m <r^n>, cm^-1
MU, LAMBDA = 40.78, 57.94                               # GPa
ACOUSTIC = 2.72                                         # THz
DENSITY = 6.12                                          # g/cm^3: 4 CaWO4 in the cell
Z2 = 20.3                                               # cm^-1, measured

G = np.diag([8.38, 8.38, 1.247])
FIELD, ANGLE = 0.0672, 47.0                             # tesla, and degrees from a in the ab plane
FREQUENCY = 7.881                                       # GHz
T1_ZERO, T1_UP_TO = 4.8, 0.52                           # s, K
TEMPERATURES = (0.01, 0.1, 0.5, 1.0, 2.0, 4.0, 6.0, 10.0)
ERBIUM = 0.7e13                                         # cm^-3, without nuclear spin
CA_SITES = 4 / (A * A * C * 1e-24)                      # cm^-3
PPM = 1e-6 * CA_SITES
SPIN_LINE = 10e6                                        # Hz, full width at 47 degrees
#: (angle, excitation bandwidth MHz, spin line width MHz, their Eq. 11 in ms)
DIFFUSION = ((47, 0.25, 10.0, 400), (47, 0.58, 11.0, 190), (32, 0.58, 1.8, 31))
FITTED_ID, FITTED_ERROR = 33, 2                         # ms, at 32 degrees
ABUNDANCE = 0.145                                       # of 183W
RADIUS, R_PAIR, OCCUPATIONS = 80.0, 15.0, 3             # of the bath of 183W
PULSES = ((1, 60e-3), (2, 100e-3), (4, 150e-3))         # (pi pulses, longest total time s)
MEASURED_T2 = 23.2                                      # ms


def in_plane(size, angle=ANGLE):
    """A field of ``size`` tesla in the ab plane, ``angle`` degrees from a."""
    return size * np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle)), 0.0])


def measured_rate(T):
    """1/T1 (1/s) of the published law."""
    return 1 / T1_ZERO / np.tanh(H_SI * FREQUENCY * 1e9 / (2 * K_B_SI * T))


def lattice_of_cawo4():
    v_l, v_t = (np.sqrt(modulus / DENSITY) * 1e3 for modulus in (LAMBDA + 2 * MU, MU))
    return Lattice(DENSITY, v_l, v_t, debye=ACOUSTIC * 1e12 * H_SI / K_B_SI)


def spin_lattice(crystal):
    """The ion at FREQUENCY, the field ANGLE degrees from a."""
    env = crystal.environment("Ca", n=8, elements=("O",), charges={"O": -2.0}, ion="Er3+")
    coupling, charges = strain_coupling(env), point_charge_field(env)
    field = convert(BERNAL, "ar", "starkfield")
    # Bernal's axes are turned about c from a: turn his B44 onto the phase of the point charges
    turn = -(np.angle(charges["B44"] + 1j * charges["B44i"]) - np.angle(field["B44"])) / 4
    field = rotate(field, np.array([[np.cos(turn), -np.sin(turn), 0],
                                    [np.sin(turn), np.cos(turn), 0], [0, 0, 1]]))
    params = {**free_ion("Er3+"), **field}
    B = FIELD
    for _ in range(3):                                  # the field that gives FREQUENCY
        ion = SpinLattice.from_field(Hamiltonian(Ion("Er3+")), params, in_plane(B), coupling,
                                     lattice_of_cawo4(), n_states=16, because="point charges")
        B *= FREQUENCY * GHZ / ion.energies[1]
    return ion, B, params, coupling


def parts(shares):
    """(direct, by way of Z2, of Z3, of higher levels, Raman), %."""
    out = [0.0] * 5
    for name, value in shares.items():
        if name in ("direct", "Raman"):
            k = 0 if name == "direct" else 4
        else:
            E = float(name.split()[1])                  # "via 21.96 cm^-1"
            k = 1 if E < 24 else 2 if E < 35 else 3
        out[k] += 100 * value
    return out


class Kept(logging.Handler):
    def __init__(self):
        super().__init__()
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


@contextlib.contextmanager
def kept_log():
    """What starkfield logs, kept in a list instead of shown."""
    log, kept = logging.getLogger("starkfield"), Kept()
    before = log.handlers, log.propagate
    log.handlers, log.propagate = [kept], False
    try:
        yield kept.messages
    finally:
        log.handlers, log.propagate = before


def wrapped(text):
    print(textwrap.fill(str(text), 96, initial_indent="  ", subsequent_indent="  "))


def relaxation(ion, out):
    print(f"Er3+:CaWO4, T1 of the ground doublet at {FREQUENCY} GHz, {ANGLE:.0f} deg from a "
          "(times in s, shares in %)")
    print("  T (K)        T1     from       to  direct     Z2     Z3    Z4+  Raman  "
          "rotated  measured")
    out["t1"] = {}
    for T in TEMPERATURES:
        result = ion.t1(T, 0, 1)
        time, (low, high) = result.t1.value, result.t1.range
        most = 1 / ion.least(T, 0, 1).value
        share = parts(result.shares)
        law = 1 / measured_rate(T) if T <= T1_UP_TO else None
        out["t1"][T] = (time, low, high, share, most, law, result.t1.factor)
        print(f"  {T:5g}  {time:8.2g} {low:8.2g} {high:8.2g}  "
              + "  ".join(f"{x:5.1f}" for x in share)
              + f"  {most:7.2g}  " + ("       -" if law is None else f"{law:8.2g}"))
    out["faster"] = 1 / measured_rate(0.01) / out["t1"][0.01][0]
    # energies are not in the grade: what the error of Z2 alone does to the rate through it at 2 K
    out["levels"] = [float(ion.energies[k]) for k in (2, 4, 6)]
    out["energy factor"] = float(np.exp((out["levels"][0] - Z2) / (K_B * 2.0)))
    print(f"  at 10 mK the calculation is {out['faster']:.1f} times too fast")
    print(f"  calculated levels Z2, Z3, Z4: {out['levels'][0]:.1f}, {out['levels'][1]:.1f} and "
          f"{out['levels'][2]:.1f} cm^-1; Z2 measured {Z2}. At 2 K this error alone is a factor "
          f"{out['energy factor']:.1f}")


def fitted(ion, out):
    T = np.linspace(0.02, T1_UP_TO, 11)
    truth = measured_rate(T)
    error = 0.05 * truth
    rate = truth + error * np.random.default_rng(1).standard_normal(len(T))
    fit = fit_rates(T, rate, error, [("direct", FREQUENCY), ("power", 9), ("orbach", Z2)])
    print(f"\nfit of {len(T)} rates made up from the published law, 20 to {1e3 * T1_UP_TO:.0f} mK, "
          "5 % errors (1/s)")
    print(textwrap.indent(str(fit), "  "))
    print("  prediction, with its 95 % band, and the calculation of section 1")
    print("  T (K)     value       low      high  section 1")
    out["band"] = {}
    for Tp in (0.3, 1.0, 2.0):
        with kept_log() as messages:
            value, low, high = fit.predict(Tp)
        calculated = 1 / ion.t1(Tp, 0, 1).t1.value
        out["band"][Tp] = (float(value), float(low), float(high), calculated)
        print(f"  {Tp:5g}  {value:8.2g}  {low:8.2g}  {high:8.2g}  {calculated:9.2g}")
    out["limits"] = dict(fit.limits)
    out["direct"] = (fit.amplitudes[f"direct {FREQUENCY:g} GHz"],
                     fit.errors[f"direct {FREQUENCY:g} GHz"])
    print("  the warning at 2 K:")
    wrapped(messages[0])


def span(graded):
    low, high = graded.range
    return f"{low:.2g} to {high:.2g}"


def neighbours(out):
    spin = SpinHamiltonian.from_tensors(g=G, I=0).system()
    m = dopants.moments(spin, 0, 1, in_plane(FIELD))

    print(f"\ninstantaneous diffusion, {ERBIUM:.1g} cm^-3 of erbium without nuclear spin "
          "(T2 in ms)")
    print("  angle  bandwidth  line (MHz)  flipped   here  their Eq. 11")
    out["instantaneous"] = []
    for angle, bandwidth, width, theirs in DIFFUSION:
        rate = dopants.instantaneous_diffusion(m.change, m.change, ERBIUM, bandwidth / width)
        out["instantaneous"].append((angle, 1e3 / rate.value, theirs, rate.factor))
        print(f"  {angle:5d}  {bandwidth:9.2f}  {width:10.1f}  {bandwidth / width:7.3f}  "
              f"{1e3 / rate.value:5.1f}  {theirs:12d}")
    print(f"  fitted to their echo decay at 32 deg: {FITTED_ID} +- {FITTED_ERROR} ms")

    print("\nspectral diffusion by the other erbium ions, two-pulse echo")
    print("  cm^-3     T (K)  width (Hz)                T_M (s)                 "
          "T_M with flip-flops (s)")
    out["flips"], out["width"], out["memory"] = {}, {}, {}
    table, cold = [], []
    for density in (ERBIUM, PPM):
        flips = dopants.flip_flop_rate(m.transition, m.transition, density, SPIN_LINE, 0.0)
        out["flips"][density] = flips
        for T in (0.1, 0.5, 0.01):
            width = dopants.spectral_diffusion(m.change, m.change, density, m.frequency, T)
            out["width"][density, T] = width.value
            cells = []
            for shared in (0.0, flips):
                memory, _ = dopants.phase_memory(width, float(measured_rate(T)), flip_flops=shared)
                out["memory"][density, T, shared is flips] = (memory.value, *memory.range)
                cells.append(f"{memory.value:.2g} ({span(memory)})")
            if T == 0.01:
                cold.append(f"  at 10 mK, {density:.2g} cm^-3: width {width.value:.1g} Hz, "
                            f"T_M {out['memory'][density, T, False][0]:.1g} s")
                continue
            wide = f"{width.value:.2g} ({span(width)})"
            table.append(f"  {density:7.2g}  {T:5g}  {wide:24}  {cells[0]:22}  {cells[1]}")
    print(*table, sep="\n")
    for density, flips in out["flips"].items():
        print(f"  flip-flop rate at {density:.2g} cm^-3: {span(flips)} 1/s")
    print(*cold, sep="\n")
    out["ppm instantaneous"] = 1e3 / dopants.instantaneous_diffusion(
        m.change, m.change, PPM, DIFFUSION[1][1] / DIFFUSION[1][2]).value
    print(f"  instantaneous diffusion at {PPM:.2g} cm^-3, 47 deg, second bandwidth: "
          f"T2 {out['ppm instantaneous']:.2f} ms")


def nuclei(crystal, out):
    spin = SpinHamiltonian.from_tensors(g=G, I=0).system()
    w = replace(isotope("183W"), abundance=ABUNDANCE)
    bath = host_nuclei(crystal, "Ca", RADIUS, "crystal", isotopes=[w])
    print(f"\n183W within {RADIUS:.0f} angstrom at {1e3 * FIELD:.1f} mT, pairs up to {R_PAIR:.0f} "
          f"angstrom, {OCCUPATIONS} baths: ideal pi pulses, CPMG")
    out["pulses"] = {}
    for pulses, longest in PULSES:
        with kept_log():                                # t2() below says what failed
            echo = nuclear_echo(spin, 0, 1, in_plane(FIELD), bath,
                                np.linspace(0, longest, 61), r_pair=R_PAIR,
                                occupations=OCCUPATIONS, pulses=pulses)
        t2 = echo.t2()
        out["pulses"][pulses] = t2
        print(f"{pulses} pi pulse{'s' if pulses > 1 else ''}, total time up to "
              f"{1e3 * longest:.0f} ms:")
        wrapped(t2)


def nuclear_spin(B, params, coupling, out):
    with kept_log():                                   # warns: no lattice part of the quadrupole
        ion = SpinLattice.from_hyperfine(Hamiltonian(Ion("Er3+")), params, "167Er", in_plane(B),
                                         coupling, lattice_of_cawo4(), n_states=8,
                                         because="point charges")
    print(f"\n167Er at {1e3 * B:.1f} mT, 10 mK: one pair of states in which the electron spin "
          "flips, one in which only\nthe nuclear spin changes")
    out["nuclear"] = {}
    for b in (15, 1):
        result = ion.t1(0.01, 0, b)
        nu = float(ion.energies[b] / GHZ)
        out["nuclear"][b] = (nu, result.t1.value, *result.t1.range, result.weight)
        print(f"0-{b}: {nu:.3f} GHz, weight {result.weight:.2f}, T1 = {result.t1}")


def summary(out):
    cold = out["t1"][0.01]
    ours = out["instantaneous"]
    print("\nwhat limits what, at 10 to 100 mK")
    print("  process                          time                 how far to trust it")
    rows = [
        ("spin-lattice relaxation, T1", f"{cold[1]:.2g} to {cold[2]:.2g} s",
         f"order of magnitude; measured {T1_ZERO} s"),
        ("T1, rotation alone", f"{cold[4]:.2g} s", "longest T1, to a factor 2"),
        ("nuclei of 183W, Hahn echo", f"{1e3 * out['pulses'][1].seconds:.1f} ms",
         "upper limit for these tensors"),
        ("nuclei of 183W, 2 and 4 pulses", "none", "the expansion fails"),
        ("instantaneous diffusion, 47 deg", f"{ours[1][1]:.0f} ms",
         "exact for density and fraction flipped"),
        ("instantaneous diffusion, 32 deg", f"{ours[2][1]:.0f} ms",
         "exact for density and fraction flipped"),
        ("erbium spectral diffusion, 0.1 K",
         "{1:.2g} to {2:.2g} s".format(*out["memory"][ERBIUM, 0.1, True]), "order of magnitude"),
    ]
    for process, time, trust in rows:
        print(f"  {process:31}  {time:19}  {trust}")
    print(f"  measured echo at 10 mK, 47 deg: T2 = {MEASURED_T2} ms")


def main():
    out = {}
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "cawo4.cif"
        path.write_text(CIF, encoding="utf-8")
        crystal = read_cif(path)
    ion, B, params, coupling = spin_lattice(crystal)
    relaxation(ion, out)
    fitted(ion, out)
    neighbours(out)
    nuclei(crystal, out)
    nuclear_spin(B, params, coupling, out)
    summary(out)
    return out


if __name__ == "__main__":
    main()
