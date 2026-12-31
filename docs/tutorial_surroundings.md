# Tutorial: from a crystal structure to the limit of a memory

How long can a rare-earth ion store something? This page follows one host all the way: Er3+, an isotope without nuclear
spin, on the calcium site of CaWO4, with the field in the ab plane. The nuclei with spin around it are 183W. The script
prints every number in the grey blocks and takes well under a minute on one core:

```sh
python examples/19_surroundings.py
```

## 1. From the structure to the nearest 183W

The coordinates are those of Hazen, Finger and Mariathasan, J. Phys. Chem. Solids 46, 253 (1985), at ambient pressure,
entry 9009627 of the Crystallography Open Database. The header of that file allows use within the scientific community
with attribution to the article. The abundance 0.145 of 183W and the g tensor are those of M. Le Dantec et al.,
[arXiv:2106.14974](https://arxiv.org/abs/2106.14974) (pp. 36 and 4). The isotope table of starkfield has 0.1431.

```python
from dataclasses import replace
from pathlib import Path

import numpy as np
from starkfield.cif import read_cif
from starkfield.hyperfine import isotope
from starkfield.nuclei import coupling, host_nuclei

operations = """x,y,z 1/2+x,1/2+y,1/2+z 3/4+y,1/4-x,1/4-z 1/4+y,3/4-x,3/4-z 3/4-y,1/4+x,1/4+z
1/4-y,3/4+x,3/4+z 1/2+x,y,1/2-z x,1/2+y,-z 1/2-x,-y,1/2+z -x,1/2-y,z 3/4-y,3/4+x,3/4-z
1/4-y,1/4+x,1/4-z 3/4+y,3/4-x,3/4+z 1/4+y,1/4-x,1/4+z -x,-y,-z 1/2-x,1/2-y,1/2-z""".split()
cell = [f"_cell_length_{x} {v}" for x, v in zip("abc", (5.2429, 5.2429, 11.3737))]
cell += [f"_cell_angle_{x} 90" for x in ("alpha", "beta", "gamma")]
Path("cawo4.cif").write_text("\n".join([
    "data_CaWO4", *cell, "loop_", "_symmetry_equiv_pos_as_xyz", *operations,
    "loop_", "_atom_site_label", "_atom_site_fract_x", "_atom_site_fract_y", "_atom_site_fract_z",
    "Ca 0 0.25 0.625", "W 0 0.25 0.125", "O 0.1488 0.0038 0.2159"]))

crystal = read_cif("cawo4.cif")
w = replace(isotope("183W"), abundance=0.145)
g = np.diag([8.38, 8.38, 1.247])                                  # of the doublet Z1
u = np.array([np.cos(np.radians(47)), np.sin(np.radians(47)), 0])  # the field: 47 deg from a
for n in host_nuclei(crystal, "Ca", 3.8, "crystal", isotopes=[w]):
    x, y, z = n.position.round(3) + 0.0
    parallel = 1e6 * u @ coupling(n, g) @ u                        # GHz to kHz
    print(f"{n.distance:.3f} A at ({x:6.3f}, {y:6.3f}, {z:6.3f}): {parallel:6.1f} kHz")
```

```text
3.707 A at (-2.621, -2.621,  0.000):  544.9 kHz
3.707 A at (-2.621,  2.621,  0.000): -272.0 kHz
3.707 A at ( 2.621, -2.621,  0.000): -272.0 kHz
3.707 A at ( 2.621,  2.621,  0.000):  544.9 kHz
```

The nearest tungsten positions are four at 3.707 angstrom, in the ab plane at 45 degrees from a. Each holds 183W with
probability 0.145. The number printed is the coupling along the field, from point dipoles.

**Which axes.** `host_nuclei` always asks for them, because nothing in a result shows that the axes of a structure file
and of a tensor were mixed up. Here the g tensor is written in the crystal's own a, b, c, and the field angle is counted
from a, so the answer is `"crystal"`. Two checks, the first with the rotations R of the ion's site,
`crystal.site_rotations("Ca")`: each must leave g g^T unchanged, R g g^T R^T = g g^T (g itself also depends on the axes
of the effective spin, which are free). The rotations of the whole crystal are the wrong ones: some take one site to
another and would reject a correct tensor. A site of symmetry C1 or Ci has no rotation that says anything, and cannot be
checked this way.

```text
g g^T is unchanged by every rotation of the Ca site: yes; with its small value along x instead of z: no
the 183W at 3.707 angstrom couple with A_par = -272 and 545 kHz; with x taken along [110]
instead of a they would give 108 and 165 kHz
```

The first check catches a wrong c axis. It cannot fix x when g is the same along x and y. For that, take the axis from
the source (the paper counts its field angle from a, p. 4), and compare the near couplings with a measurement.

## 2. What one near nucleus does

The ion has a different moment in its two states, so a near nucleus sees two different fields and has two splittings. If
the two fields are not parallel, the two-pulse echo is modulated:
V(tau) = 1 - (k/2) (1 - cos 2 pi a tau) (1 - cos 2 pi b tau), with the splittings a and b and the contrast k.

```text
183W within 6 angstrom at 67.2 mT, 47 deg from a: distance (angstrom), couplings and splittings (kHz)
  positions  distance  one of them (x, y, z)     A_par  A_perp   lower   upper  contrast
          2     3.707  ( 2.621,  2.621,  0.000)     544.9    28.6   393.0   152.9     0.003
          2     3.707  ( 2.621, -2.621,  0.000)    -272.0    28.6    21.2   256.6     0.397
          2     3.867  ( 0.000,  2.621,  2.843)     -63.2   310.5   178.8   217.2     0.925
          2     3.867  ( 2.621,  0.000, -2.843)     -86.3   295.7   166.7   220.4     0.937
          2     5.687  ( 0.000,  0.000,  5.687)     -75.6     0.0    82.5   158.1     0.000
```

The nearest nuclei are not the ones that modulate most. The field is 2 degrees from the line to one pair of them, so
their two fields are nearly parallel. The second shell modulates most:

```text
one 183W at (2.621, 0.000, -2.843) angstrom, the deepest modulation:
  splittings 166.7 kHz (ion in the lower state) and 220.4 kHz (upper); contrast 0.937
  two-pulse amplitude V(tau) with this nucleus there: down to -0.87; over its abundance: down to 0.73
  frequencies of V in tau: 166.7, 220.4, 53.6 and 387.1 kHz
  all 10 positions within 6 angstrom: V falls to 0.30 within tau = 100 us
  frozen ion: splittings wrong by up to 0.70 Hz
```

`EchoModulation` treats the ion as frozen: a fixed moment in each state. This holds where the levels of the ion lie far
apart compared with the coupling, as at 67.2 mT. It does not hold near zero field:

```text
the same nuclei at 10 uT, the warning:
  the frozen ion does not hold for state 0: the 183W at 3.71 angstrom couples it with 0.137 MHz
  to a state 1.17 MHz away. It gets the splittings wrong by up to 4.59 kHz, and the ion's first-
  order field gives 137 kHz. Treat such nuclei exactly with with_nuclei.
```

There, `with_nuclei` puts the ion and the near nuclei into one exact matrix.

## 3. The limit of T2 from all nuclei

Le Dantec et al. calculate T2 = 27.2 ms at 47 degrees (p. 15, a bath of 11 nm radius, pairs of nuclei) and measure
23.2 +- 0.5 ms at 10 mK (p. 6). Here the full Hamiltonian is used at their field of 67.2 mT (p. 5); they drop the terms
that do not conserve the Zeeman energies.

```python
from starkfield.coherence import nuclear_echo
from starkfield.hyperfine import SpinHamiltonian

ion = SpinHamiltonian.from_tensors(g=g, I=0).system()
bath = host_nuclei(crystal, "Ca", 80.0, "crystal", isotopes=[w])
echo = nuclear_echo(ion, 0, 1, 0.0672 * u, bath, np.linspace(0, 60e-3, 61),     # 2 tau up to 60 ms
                    r_pair=15.0, occupations=3)
t2 = echo.t2()
print(f"T2 {1e3 * t2.seconds:.1f} ms, x = {t2.x:.2f}")
```

```text
T2 28.6 ms, x = 2.64
```

The run also warns that the expansion fails at one of the 61 times. That time is not used in the fit. The result depends
on the radius of the bath and on `r_pair`, the largest distance within a pair:

```text
T2 upper limit from 183W alone at 67.2 mT, 47 deg: pairs (order 2), 3 baths, 2 tau up to 60 ms
  radius  r_pair  nuclei  T2 (ms)     x  times not used
      60      15    1696    32.86  2.25   3 of 61
      80      15    4029    28.60  2.64   1 of 61
     100      15    7837    27.97  2.71   1 of 61
      80      10    4029    29.86  2.63   2 of 61
      80      20    4029    28.31  2.63   1 of 61
  radius 80, r_pair 15: 28.6 ms; converged (manual, not computed here): 27.6 ms
  so this smaller bath is 4 % high
  arXiv:2106.14974: 27.2 ms calculated, 23.2 +- 0.5 ms measured
```

**Upper limit** means that the echo of many ions should not last longer than this, for these tensors and point-dipole
couplings: it is the decay from these nuclei alone, and other sources of decay are expected to add to it. A single ion
with few near nuclei can last longer. The measured 23.2 ms is below it.

Left out: other dopants and their spins, instantaneous diffusion, spin-lattice relaxation, the rare 17O and 43Ca, contact
interaction, the relaxation of the lattice around Er3+, and clusters of three and more nuclei. For the last, the manual
has a check: at radius 80 and `r_pair` 12, triples change T2 by 0.03 ms.

## 4. A host with quadrupole nuclei

A nucleus with I >= 1 usually has unequally spaced levels in a crystal, and then two neighbours of one kind can exchange
spin only between matching spacings. In YVO4 this is 51V, I = 7/2. Without its quadrupole tensor the 51V flip too freely,
the computed decay is too fast, and `t2()` calls its number an estimate, not a limit. Give the tensor in GHz, per site of the
structure file, in the Cartesian axes of the crystal, for the atom as listed there:
`host_nuclei(crystal, "Y", 40.0, "crystal", quadrupole={"V": np.diag([0, 0, 171e-6])})`. This is Q/2 pi = 171 kHz in
H = Q I_z^2 with z along c, from NMR on bulk YVO4 ([arXiv:2108.12723](https://arxiv.org/abs/2108.12723), supplement,
Eq. S4, p. 22, after Bleaney et al. 1982). The same page finds 165 kHz for the 51V next to Yb3+, so near a dopant the bulk
value is an approximation. `host_nuclei` warns of every nucleus without a tensor. Where symmetry forbids one, give a zero one.

## 5. From the ion to the memory

Spectral holes need the two doublets of the optical line. S. Ourari et al.,
[arXiv:2301.03564](https://arxiv.org/abs/2301.03564) (p. 16), measured g = 8.6 and 1.4 (across and along c) for Z1 and
7.6 and 1.3 for Y1 optically, in an implanted sample. Their Z1 values differ from the 8.38 and 1.247 above, which they put
within the calibration of their magnet. The hole model takes the optical line, 730 MHz wide there (p. 2), as much broader
than all splittings, hence 1 mT: the outermost antihole is then at 227 MHz, still a third of the width. How often a decay
flips the spin is not known for your polarisation: 10 % is assumed.
`hole_positions` lists the holes and antiholes, `burn` solves for their depths:

```text
holes at 1 mT: ground doublet split by 120.4 MHz, excited by 106.4 MHz
  assumed: burn width 1 MHz, 20 photons, 10 % of the decays flip the spin
  offset (MHz)  kind      change of the absorption
        -226.7  antihole  +0.042
        -120.4  antihole  +0.417
        -106.4  hole      -0.417
         -14.0  antihole  +0.376
           0.0  hole      -0.835
          14.0  antihole  +0.376
         106.4  hole      -0.417
         120.4  antihole  +0.417
         226.7  antihole  +0.042
  with the ground g of the bulk crystal, 8.38 for 8.6: ground 117.3 MHz, the inner antiholes at 10.9 MHz
```

The positions of the holes are as good as the two g values, the depths only as good as the assumed numbers.

The optical depth of your crystal is not in any source used here, so it is assumed:

```text
comb with Gaussian teeth at the best finesse F; the peak optical depth d is assumed
    d  forward    F  backward    F
    1    0.040  2.9     0.040  2.9
    4    0.251  3.9     0.278  3.7
  after 1 us of storage the efficiency is times 0.67 with an assumed optical T2 of 10 us,
  and times 0.9997 with T2 = 2 T1 = 12.6 ms, the most that the lifetime allows
```

The efficiency of a comb falls as exp(-4 t / T2) with the storage time t, where T2 is the optical one. This page does not
compute it. It is at most twice the lifetime of Y1, 6.3 ms (Ourari et al., p. 2). Storing for longer as a spin wave needs a
third ground level: an even isotope has only two, and the pumping that prepares a comb puts ions into the second one. An
isotope with nuclear spin, such as 167Er, has more. Here the limit of section 3 is that of a spin echo on the ground
doublet, at its field of 67.2 mT; at the 1 mT of the holes it was not computed.

## 6. What this cannot tell you

How long your echo lasts: other spins in the crystal and relaxation are not in the limit.
The couplings of the nearest nuclei: point dipoles on the lattice of the undoped crystal, no contact term.
The optical coherence, optical depth and branching of your crystal in your polarisation.
**Measure first:** the modulation of the two-pulse echo at short delays, at two field angles. It tests axes and couplings.
