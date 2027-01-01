# Tutorial: from a paper to a quantum memory

Three worked pages. Each starts from published parameters and ends with the transitions to use, the field, how exactly the
field has to be set, and what the calculation cannot tell you. Each has a script in `examples/` that prints every number in
the grey blocks. Run it from the top folder of the package. Noise levels, temperatures and line widths that are assumed are
named where they are used.

A *width* on these pages is the standard deviation of a transition frequency when the field has a random offset that stays
still during one measurement. It is not a coherence time.

1. [151Eu3+:Y2SiO5](#1-151eu3y2sio5-a-spin-wave-memory-at-a-clock-field), a spin-wave memory at a clock field
2. [Nd3+:YVO4](#2-nd3yvo4-a-lambda-system-in-a-small-field), a Lambda system in a small field
3. [167Er3+:CaWO4](#3-167er3cawo4-a-microwave-memory), a microwave memory

## 1. 151Eu3+:Y2SiO5, a spin-wave memory at a clock field

The aim is a spin transition of the ground state whose frequency has no first-order Zeeman shift, and the optical lines
that reach both of its levels. The parameters are the quadrupole and Zeeman tensors of 7F0 and 5D0 of site 1 of Y. Ma et
al., [arXiv:1711.01814](https://arxiv.org/abs/1711.01814), Table 1 (p. 9), fitted by the authors to their own spectra.

```sh
python examples/16_eu_yso_memory.py
```

The six levels of 7F0 are called 1g to 6g from the lowest, those of 5D0 1e to 6e. The clock pair is 3g, 4g
(states 2 and 3 in Python, which counts from 0).

```python
import numpy as np
from starkfield import clock_points, library

records = [library.load(f"eu151-y2sio5-1-{level}-ma2017") for level in ("7f0", "5d0")]
c2 = records[0].axis("C2")
ground, excited = (r.spin_hamiltonian().image(c2) for r in records)      # the other subsite
point = clock_points(ground, 1.5, pairs=[(2, 3)], starts=40)[0]
print(f"{np.linalg.norm(point.B):.4f} T, {1e3 * point.frequency:.3f} MHz, {point.bend:.3g} kHz/mT^2")
```

```text
1.2618 T, 12.457 MHz, 0.0495 kHz/mT^2
```

### Start: the splittings, the subsite and the signs

```text
zero-field splittings, MHz (fitted by the authors)
  7F0: 46.18 34.54
  5D0: 75.03 101.65

3g-4g at the printed clock field: 17.00 MHz with the printed tensors, 12.457 MHz with their image
```

The splittings were fitted, so they test nothing (another study measures 46.25 and 34.54 MHz in 7F0, arXiv:1710.07591,
Table II, p. 8). Two things that the tensors alone do not settle come next.

**The subsite.** The crystal has two magnetic subsites, turned into each other by the two-fold axis. The printed tensors
belong to one of them and the clock field printed in the same paper to the other: at that field the printed tensors give
17.00 MHz for 3g-4g, their image under the axis 12.457 MHz. That is why the code above takes `.image(c2)`. In your crystal
both subsites are present, and one field brings only one of them to its clock point.

**The signs.** Levels do not show the signs of the Zeeman tensor and the matching orientation of the quadrupole tensor
(`equivalents()` lists the 8 choices per state). Line strengths do. `match_branching` compares all of them with a measured
table, here the 21 bold ratios of [arXiv:2507.05140](https://arxiv.org/abs/2507.05140), Table II (p. 10), taken at 230 mT:

```text
sign choice from 21 measured ratios at 230 mT, deviations in points
  printed signs: largest 81
  best solution: rms 1.4, largest 2.4; next best: rms 11.4
  zero-field table, not used: chosen within 2.6, printed signs within 14.6
```

With the printed signs the branching is wrong by up to 81 points. The chosen signs also agree with a zero-field table of an
earlier study ([arXiv:1710.07591](https://arxiv.org/abs/1710.07591), Table II, p. 8, errors 3 points), which played no part
in the choice. The measured field lies in the D1-D2 plane, so this table cannot tell the two subsites apart.

### The clock field

```text
clock points of 3g-4g with every field component within 1.5 T
  |B| = 1.2618 T: 12.457 MHz, largest curvature 0.0495 kHz/mT^2, width 0.0039 Hz
  |B| = 1.9992 T: 26.034 MHz, largest curvature 0.0917 kHz/mT^2, width 0.0067 Hz
  direction in the frame of the tensors: [-0.5925  0.5235  0.6123]
  direction in D1, D2, b of Ma et al.: [-0.622  0.539  0.568]
  measured by Lv et al.: 1.2968 T along [-0.544 -0.601  0.586] in their D1 x D2 x b; size ratio 1.028
  their direction is 70 deg from ours if the axes are the same, 1.6 deg if their D1, D2 are -D2, D1 of Ma et al.
  5.8 deg with D2 alone reversed; with D1, D2 = D2, -D1 the other subsite is 1.6 deg from their direction
  Ma et al. print their clock field as [-0.56    0.5073  0.655 ] in D1, D2, b: 6.4 deg from ours
```

The first point is the one in use. Lv et al. ([arXiv:2511.12537](https://arxiv.org/abs/2511.12537), p. 2) found it at
1.2968 T, measured with an NMR probe, 2.8 % above the calculation. Ma et al. say that the calibration of their coil is not
in their uncertainties and expect it below 5 % (p. 9). The directions agree to 1.6 degrees if the D1 of Lv is -D2 of Ma and
the D2 of Lv is D1 of Ma. **Neither paper states that relation; it is our inference**, and the comparison does not fix it:
with D2 alone reversed the gap is 5.8 degrees, and with D1, D2 = D2, -D1 it is 1.6 degrees again, for the other subsite.
Ma et al. also print the clock field itself (Fig. 5, p. 12), 6.4 degrees in D1, D2, b from the direction that follows from
their Table 1; the loader says that this vector does not follow from the printed angles of the axes. Check the handedness of your own axes
before you trust a sign. The second point, at 2 T, is in neither paper.

### How exactly the field has to be set

The noise of 10 uT per component is an example.

```text
field noise 10 uT per component; over all directions of the offset:
  field                  shift (Hz) up to   slope (kHz/mT)      width (Hz)
  at the point                    0.0     0.000 to 0.000    0.00394 to 0.00394
  |B| 1 mT too large             15.6     0.042 to 0.042    0.421 to 0.421
  1 mT across                    10.8     0.019 to 0.031    0.194 to 0.31
  tilted by 0.1 deg              52.4     0.043 to 0.068    0.427 to 0.683
  tilted by 1 deg              5276.9     0.422 to 0.686    4.22 to 6.86
```

At the point the width is 0.004 Hz. A wrong size by 1 mT, or a tilt of 0.1 degrees, makes it about 100 times larger; a tilt
of 1 degree makes it more than 1000 times larger. These widths come from a static field alone. The published two-pulse
echo of this transition is T2 = 18.7 +- 0.7 s at 1.65 K in a 10 mm crystal (Lv et al., p. 2); our numbers do not predict
it.

### What the printed errors allow

```text
printed errors of the 7F0 record, each value drawn on its own, 200 times
  68 % of the clock points lie within 102 mT of the nominal one (4.0 deg, 51 mT in size)
  frequency at the followed point: +- 0.6 kHz; at the nominal field +- 56 kHz, slope left 1.5 kHz/mT (rms)
  at the 80 mT of the fitted spectra one draw moves the eight fitted lines by 41 kHz and the
  splittings by 58 kHz (rms, median of the draws); Ma et al. state about 14 kHz per peak
```

These draws are too wide, by a factor of 3 to 4: at the field of the spectra that were fitted (p. 5) one draw moves them by
that much more than the error of the fit (p. 8). So the values cannot be independent, or the printed column is not a
standard deviation. Read the measured gap instead, 2.8 % in size and 1.6 degrees. Start at the calculated field and
optimise on the echo, as Lv et al. did with two goniometers.

### The optical lines at that field

```text
Lambda systems on the clock pair 3g, 4g (lines in MHz from the line centre)
  to     3g line  strength    4g line  strength   smaller/larger   product
  1e      19.06     0.056       6.60     0.001             0.01     0.000
  2e      43.04     0.187      30.59     0.097             0.52     0.018
  3e      99.12     0.440      86.66     0.151             0.34     0.066
  4e     122.98     0.103     110.52     0.413             0.25     0.043
  5e     202.86     0.010     190.41     0.034             0.30     0.000
  6e     223.67     0.204     211.22     0.305             0.67     0.062
```

```text
  3g-3e and 5g-4e: 0.27 MHz apart
  3g-3e to 5g-4e with the splittings of Lv et al.: 0.86 MHz
```

The calculated table of Lv et al. (Table I, p. 2) agrees with the chosen signs to 1.1 points and not with the printed
ones, and their splittings (Fig. 2a) agree with ours within 0.01 MHz in the ground and 1.1 MHz in the excited state. A
Lambda system needs one excited level with strength from both 3g and 4g. The signal line of Lv et al. is 3g-3e, the
strongest, with 2e as the auxiliary level. 6e shares the strength most evenly.

A hole or an optical pulse of 1 MHz width (an example) cannot pick one of two lines closer than that. 10 of the 630 pairs
of lines of one ion are that close, 5 of them with both lines of a strength of 0.05 or more. The signal line 3g-3e has a
neighbour 0.27 MHz away, but this distance rests on excited splittings that are less sure than the ground ones: with those
of Lv et al. the two lines are 0.86 MHz apart. In an inhomogeneously broadened line each frequency is also resonant with
other transitions in other ions. Class cleaning deals with that; it is not modelled here.

### What this does not tell you

The coherence time and the spin lifetime; the optical depth and the absorption of your crystal; the electric-dipole strength
and its polarisation (the table gives only how one excited level divides its strength); the optical and spin inhomogeneous
widths; which of the two subsites your field reaches, which depends on how the crystal is mounted.

**Measure first:** the 12.46 MHz line as a function of the field direction near the calculated one. Where it stops moving is
your clock field. One spectrum at a known field in a second direction then checks your axes and their handedness.

## 2. Nd3+:YVO4, a Lambda system in a small field

The line is Z1 (4I9/2) to Y1 (4F3/2) at 879 nm. The ground and the excited state are doublets, split by a field B in the
a-c plane at an angle from the c axis. With pi light (E along c), each of the two excited states reaches both ground states:
a Lambda system. R is the strength of the weaker line over the stronger one.

```sh
python examples/17_nd_yvo4_lambda.py
```

There are two routes to the lines. The first takes the two g tensors (M. Afzelius et al.,
[arXiv:1002.2917](https://arxiv.org/abs/1002.2917), p. 3, taken there from an earlier study). They say nothing about the
dipole between the two doublets, which is put in by hand. Which matrix it is depends on the symmetry of the two states.
Here it is the unit matrix for x in a mirror plane, as the second route and the measured R confirm:

```python
import numpy as np
from starkfield import HyperfineLines, library
from starkfield.hyperfine import SpinHamiltonian

g = [library.load(f"nd-yvo4-{level}-afzelius2010").spin_hamiltonian().g for level in ("z1", "y1")]
z1, y1 = (SpinHamiltonian.from_tensors(0, g=-one, signs_known=True) for one in g)     # the paper: g < 0
along_c = [np.zeros((2, 2)), np.zeros((2, 2)), np.eye(2)]           # the dipole of pi light, by hand
lines = HyperfineLines.from_tensors(z1, y1, ed=along_c)
at = lines.at(0.31 * np.array([np.sin(np.pi / 4), 0, np.cos(np.pi / 4)]))       # tesla, 45 degrees
print(f"R = {at.lambda_ratio(0, 1, 0, 'pi'):.3f}")
```

```text
R = 0.270
```

The second route is the crystal field of F. G. Anderson et al. (Phys. Rev. B 50, 14802, 1994, Table IV), which was fitted to
levels only, with its x axis in a mirror plane: `Hamiltonian(Ion("Nd3+"), "-4m2")`. The intensity parameters are not known,
so 30 random sets are used.

### R and the angle

```text
g values           Z1 par, perp      Y1 par, perp
  measured         0.915  2.361      1.130  0.280
  crystal field    0.878  2.381      1.148  0.306
```

```text
R of pi light at 0.31 T against the angle from c
  angle   g tensors   crystal field (middle of 30 sets)   cycles: pi only   all light
     0       0.000       0.000                               > 10000      19.58
    10       0.038       0.041                                 25.37      11.64
    20       0.119       0.126                                  8.91       6.66
    30       0.198       0.205                                  5.87       4.98
    45       0.270       0.270                                  4.70       4.24
    51       0.278       0.274                                  4.65       4.23
    60       0.261       0.252                                  4.97       4.52
    70       0.196       0.183                                  6.48       5.72
    80       0.080       0.071                                 15.05      11.18
  largest R from the g tensors: 0.278 at 51 degrees; within 5 % of it from 43 to 59 degrees
  at 45 degrees R changes by 0.0024 per degree; measured: 0.29(2)
```

The paper calculates 0.270 at 45 degrees and 0.278 at 51 degrees from the same g values, so agreement with that is no
test. The measurement is: 0.29(2) at 45 degrees and 0.31 T (p. 5). The crystal field, which uses neither g nor an
intensity, gives the same curve within 0.013. For a Lambda system any angle from 43 to 59 degrees is within 5 % of the best.

The other choice of the x axis (`"-42m"`) gives a very different R, and the measurement rules it out:

```text
the other axis setting (x on a two-fold axis) at 45 degrees: R = 0.78 from the g tensors, 0.86 from the crystal field
```

### The four lines and the polarisation

```text
at 45 degrees, from the measured g: ground splitting 7.77 GHz, excited 3.57 GHz; lines at -5.67 -2.10 +2.10 +5.67 GHz
the weaker pi line over the stronger one, same two lines, other polarisations:
  E along c                            0.270
  E across c, in the plane of B and c  3.708
  E across c and across B              1.208
```

At 0.31 T the four lines are at least 3.6 GHz apart, above the inhomogeneous broadening of about 2 GHz of the paper's sample
(p. 4). Light with E across c drives the same lines with other ratios, and the ratio depends on where E points relative to
the field, so set the polarisation before comparing with a measured R.

### The same line for read-out of one ion

For single-ion read-out one wants an ion that decays back to the state it was excited from. The columns "cycles" above count
the decays before it lands in the other ground state: into pi light only, and into all light with the sigma decay taken from
the measured absorption (p. 5). Both columns use the first of the random sets.

The crystal is birefringent, so the decay across c over that along c is not the ratio of the absorption depths. A depth
goes as |d|^2 over the refractive index of the wave, n_o for E across c and n_e for E along c. The decay into all
directions goes as n_o |d|^2 for a dipole along c and as (3 n_o^2 + n_e^2) |d|^2 / (4 n_o) for one across c. The ratio of
the depths, 0.028, is therefore multiplied by (3 n_o^2 + n_e^2) / (4 n_o n_e) = 0.954, which gives 0.027. A local-field
factor of a direction of the dipole acts alike in absorption and decay and cancels. The indices at 879 nm, n_o = 1.97
and n_e = 2.18, are calculated from the Sellmeier equation of a supplier's data sheet ([Laser Components,
YVO4](https://www.lasercomponents.com/fileadmin/user_upload/home/Datasheets/diverse-laser-optics/laser-rods-crystals/yvo4crys.pdf)),
not measured at 879 nm.

```text
field along c: pi light is closed; all light gives 19.6 cycles with sigma/pi = 0.027 per direction in decay, 0.028 in absorption (10 and 38 for twice and half of it)
```

With the field along c, pi light does not connect the two ground states at all, and the sigma decay limits the number to
about 20. A cavity that enhances only pi light moves the number towards the "pi only" column. Both count decay within Z1 and
Y1 only, so they are upper bounds. Y1 also decays to other levels of 4I9/2 and to the higher 4I multiplets. If a fraction
f of all decays ends in Z1, the number is 1/(1 - f beta), with beta the fraction of the decays into Z1 that return to the
state excited from:

```text
if only a fraction f of all decays ends in Z1: cycles = 1/(1 - f beta) with beta = 0.949; 1.9 for f = 0.5
```

The 0.5 is an example. f is not calculated here and can take most of the 20 away, so get it from a measured branching
before you count on single-ion read-out.

### What this does not tell you

The coherence time; the optical depth and the absolute dipole strength (the intensity parameters are random); inhomogeneous
widths; coupling to the nuclear spins of vanadium; the hyperfine structure of 143Nd and 145Nd (the model is for the
isotopes without nuclear spin); decay from Y1 to other levels than Z1.

**Measure first:** the two pi absorption strengths at 45 degrees with the field on, which give R, and the two splittings at
a known field (7.77 and 3.57 GHz at 0.31 T), which test the g values and your field.

## 3. 167Er3+:CaWO4, a microwave memory

The ground doublet with the nuclear spin 7/2 has 16 states, with transitions from the MHz to the GHz range. Two published sets,
each fitted by its authors to their own spectra:

* J. A. Marsh et al., [arXiv:2601.16362](https://arxiv.org/abs/2601.16362), matrices on p. 4: g, A and Q.
* G. Mair et al., [arXiv:2611.38235](https://arxiv.org/abs/2611.38235), Table II (p. 10), with terms of rank 3 and 4.
  **This is a preprint of one group, not peer reviewed.**

```sh
python examples/18_er_cawo4_memory.py
```

The field noise is taken at two values per component. Mair et al. (p. 11) quote 7 uT, estimated for the host and the dopants
of a 100 ppm crystal. Marsh et al. (p. 5) give about 7 uT each from the host and from the erbium spins at zero field, so
14 uT is shown too. The temperature, 50 mK, is that of Marsh et al.

The finding in short: **the zero-field lines can be used as published; the published tensors cannot say at which field a
clock point lies.**

```python
from starkfield import clock_points, library

mair = library.load("er167-cawo4-z1-mair2026").spin_hamiltonian()
points = clock_points(mair, 0.05, pairs=[(4, 11), (3, 12), (0, 15)], starts=0, noise=7e-6)
print(points.table())
```

```text
lower upper      Bx mT      By mT      Bz mT         GHz    GHz/T^2  width kHz   strength  hits
    4    11     0.0000     0.0000     0.0000    3.026572       7521     0.3794        8.7     1
    3    12     0.0000     0.0000     0.0000    3.027981       7732     0.3911        8.7     1
    0    15     0.0000     0.0000     0.0000    3.484869  1.303e+05      6.384       8.73     1
Only zero field was looked at (starts = 0).
```

The column GHz/T^2 is the largest second derivative (1 GHz/T^2 = 1 kHz/mT^2). The |S2| of Mair et al. and of Table II of
Marsh et al. is half of it. (Table I of Marsh et al., p. 5, lists 127.8 MHz/mT^2 for the line K, which is the derivative
itself.)

### Start at zero field

Both sets rest on spectra measured here.

```text
zero-field clock lines that a microwave drives: |S2| in MHz/mT^2, width in kHz
  set        states    GHz       |S2|   width at 7 uT   at 14 uT   drive (GHz/T)
  marsh2026  (0, 15)  3.4844    63.9         6.26          25        8.8
  mair2026   (4, 11)  3.0266    3.76        0.379        1.52        8.7
  mair2026   (3, 12)  3.0280    3.87        0.391        1.56        8.7
  mair2026   (0, 15)  3.4849    65.1         6.38        25.5        8.7

splitting of the pairs of states behind the G lines, MHz: marsh2026 0.000 and 0.000, mair2026 0.858 and 0.550
at zero field |S2| of K and G changes by at most 0.3 % with the g_n of a crystal field, and by at most
6.5 % between the full second-order calculation of a crystal field and its own tensors
```

The line K at 3.484 GHz is in both sets. The lines G at 3.027 GHz need the two pairs of states to be split, which the
rank-3 and rank-4 terms of the preprint do; with g, A and Q alone the pairs are degenerate. The last two lines say that what
the tensors lack, and what matters so much at a field (below), changes little at zero field.

**A field left over.** Mair et al. (p. 11) predict a coherence time approximately 17 times longer for G than for K and
measure less: 652 and 95 us in their 34 ppm sample, 414 and 36 us in the 50 ppm one. They write that the difference may be
attributed to an uncompensated static field, and that 9 to 17 uT along c would be sufficient to account for it.

```text
mair2026 with a static field left along c (lines K (0, 15), G (4, 11)), kHz
  left over   noise    rms K   rms G    sum K   sum G    K/G of the sum
   0 uT        7 uT     6.38   0.379     3.19   0.184    17.3
  10 uT        7 uT     6.38   0.421     3.20   0.366     8.7
  17 uT        7 uT     6.38   0.489     3.20   0.493     6.5
   0 uT       14 uT    25.53   1.517    12.77   0.737    17.3
  10 uT       14 uT    25.53   1.560    12.78   1.101    11.6
  17 uT       14 uT    25.53   1.638    12.79   1.355     9.4
  measured: T2 = 652 us (G) and 95 us (K), ratio 6.9
```

The sum is the paper's formula, slope term plus curvature term; rms is the width of these pages. With 7 uT of noise a
residual 10 uT already takes the ratio from 17 to 8.7. With 14 uT it gives 11.6, so the size of the residual field that
explains the data depends on the noise assumed. Compensate the field along c in any case.

### Why these tensors cannot name a point at a field

At a field, two things are missing from these tensors. First, both papers use the g_n of the bare nucleus, -0.1618 (Marsh
et al. do not print the number; it is the one that gives their Table II). In the crystal the electrons of the ion add to the
moment of the nucleus, differently along and across c, and the crystal field says by how much. Second, no g, A and Q has
the terms that are linear in B and quadratic in I. The manual gives their size for 167Er in CaWO4 with the four crystal
fields used below, 0.1 to 0.5 MHz at 10 mT and 0.4 to 8 MHz at 0.1 T, and says to use `hyperfine_levels` there.

Table II of Marsh et al. is a calculation with that bare g_n (p. 3 and p. 5); their spectra go to 200 mT. starkfield gives the
same numbers from the same input:

```text
Table II of Marsh et al. (calculated there) with g_n = -0.1618 (|S2| in 1e-3 GHz/T^2)
  states    field (T)         MHz             |S2|
            here   printed    here   printed  here   printed
  (5, 6)     1.568   1.569    449.54   449.60    2.04    2.04
  (13, 14)   1.587   1.587    441.76   441.80    1.93    1.93
  (14, 15)   1.979   1.980    445.60   445.60    1.24    1.24
  (6, 7)     1.996   1.997    455.41   455.40    1.26    1.26
  (12, 14)   4.207   4.208     77.38    77.40  1238.89  1240.00
```

Now put in the g_n of a crystal field. Two sources give one here:

* E. G. Bernal (J. Chem. Phys. 55, 2538, 1971, as quoted in arXiv:0911.4818, p. 1) fitted a field to levels and to the
  four measured g values of the two lowest doublets (along and across c: 1.247 and 8.38 for Z1, 3.42 and 6.98 for Z2).
  That his field gives about those values is therefore no test of it.
* The levels of 4I15/2 and 4I13/2 of D. E. Wortman (J. Chem. Phys. 54, 314, 1971, Table VI) are a measurement of their
  own. The script fits a field to them without any g value. (Wortman chose the symmetry labels of the levels with the
  measured g in view.) These 15 levels do not fix g_n, so the script takes the best fit and the two fields at the ends
  of the 95 % range of g_n across c: those with the `largest` and the `smallest` g_n in size. The range is that of this
  model (free-ion values of LaF3, no orbital reduction).

The crystal field "Set D" of J. G. Gualtieri and G. P. de Lhery (`examples/05_cawo4.py`) is not used here: its lowest
doublet is not the observed one. Everything else stays as measured by Marsh et al.

```text
crystal field fitted to the 15 levels of Wortman: rms 3.35 cm^-1, 7 degrees of freedom. 95 % range of
g_n across c: -17.2 to -4.5; along c: -15.1 to -3.8 (bare nucleus: -0.1618)

fields, their ground doublet Z1 and the g_n of the ion in them (Bernal's was fitted to the measured g)
  field      Z1 holds M  g along c  g across  next holds M  at (GHz)  g_n across  g_n along
  measured   +-3/2           1.247      8.38  +-1/2         about 600
  Bernal     +-3/2           1.329      8.44  +-1/2               658       -6.51      -6.85
  levels     +-3/2           1.165      8.42  +-1/2               633       -7.50      -6.45
  largest    +-3/2           0.795      8.36  +-1/2               303      -17.17      -9.43
  smallest   +-3/2           1.809      8.39  +-3/2               572       -4.52      -9.88
```

```text
clock points along a up to 3 T, mT (MHz): tensors of marsh2026 with five values of g_n
  states    g_n across c     points
  (4, 5)      -0.16 bare     8.5 (221.3)  113.2 (447.0)  979.8 (443.2)
              -6.51 Bernal   8.4 (221.3)
              -7.50 levels   8.4 (221.3)
             -17.17 largest  8.4 (221.2)
              -4.52 smallest 8.4 (221.3)
  (5, 6)      -0.16 bare     49.7 (483.6)  1568.4 (449.5)
              -6.51 Bernal   51.0 (485.9)  235.8 (469.8)
              -7.50 levels   51.2 (486.3)  218.4 (471.5)
             -17.17 largest  53.9 (490.1)  136.0 (484.0)
              -4.52 smallest 50.6 (485.2)  286.5 (465.8)
  (13, 14)    -0.16 bare     1586.6 (441.8)
              -6.51 Bernal   255.3 (420.6)
              -7.50 levels   238.1 (418.8)
             -17.17 largest  158.5 (404.7)
              -4.52 smallest 305.6 (424.8)
  (6, 7)      -0.16 bare     1996.1 (455.4)
              -6.51 Bernal   321.4 (482.0)
              -7.50 levels   299.8 (484.3)
             -17.17 largest  200.5 (502.0)
              -4.52 smallest 384.3 (476.7)
  (14, 15)    -0.16 bare     1979.2 (445.6)
              -6.51 Bernal   304.5 (419.8)
              -7.50 levels   283.0 (417.6)
             -17.17 largest  183.8 (401.1)
              -4.52 smallest 367.4 (424.9)
```

The points near 1.6 and 2 T move to 0.1 to 0.4 T, by a factor of 5 to 12. The point of (4, 5) at 113 mT is gone. The point
of (5, 6) near 50 mT stays and moves by 1 to 4 mT. None of this depends on which of the four fields is taken. Where in 0.1
to 0.4 T a point lies does: each of these lines differs by a factor of 1.9 to 2.1 between the fields.

This changes one term only. The second-order system of each crystal field (`hyperfine_levels`) has the largest of the
others too, but with the g and A of that crystal field instead of the measured ones:

```text
the line (5, 6) of each crystal field in a field in the ab plane up to 0.1 T. The point (mT,
azimuth, MHz) is from the states of the ground multiplet; the width at 7 uT and what turning does
are from the full second-order system. Azimuths, one point for each modulo 90 deg, are from
the x axis of each field (B44 real), which levels do not tie to a
  crystal field   mT     azimuth (deg)    MHz    width (Hz)   turned by 22.5 deg: width (Hz), shift (kHz)
  Bernal         47.42       25         462.98       1.4                     146       203
  Bernal         48.08       70         463.40       1.3                     149      -212
  levels         46.76       28         463.22       1.5                     185       247
  levels         47.58       73         463.73       1.4                     189      -263
  largest        45.86       36         464.44       1.6                     501       629
  largest        48.21       81         465.82       1.2                     536      -755
  smallest       49.85        0         456.88       1.2                      57        89
  smallest       50.09       45         457.06       1.2                      57       -90
  Bernal: (4, 5) up to 0.3 T only at [7.8, 7.9] mT; the lines near 1.6 and 2 T of Table II have their
    largest clock field at 0.56 T (searched to 3 T)
  levels: (4, 5) up to 0.3 T only at [7.9] mT; the lines near 1.6 and 2 T of Table II have their
    largest clock field at 0.56 T (searched to 3 T)
  largest: (4, 5) up to 0.3 T only at [8.0, 8.1] mT; the lines near 1.6 and 2 T of Table II have their
    largest clock field at 0.45 T (searched to 3 T)
  smallest: (4, 5) up to 0.3 T only at [7.6] mT; the lines near 1.6 and 2 T of Table II have their
    largest clock field at 0.55 T (searched to 3 T)
  second order is off by 19 MHz on (5, 6) at 1.57 T and by 84 MHz on (13, 14) at 2.65 T,
  both along x of the field fitted to the levels
```

The terms of the second kind break the ring of equal points around c. The good azimuth is not the same for the four fields,
and levels do not say where a lies in the plane. 22.5 degrees from it the line is 100 to 800 kHz away and about 50 to 450
times wider. The field and frequency of each point in the table are from the states of the ground multiplet, and a
calculation with all 2912 states puts them within 0.1 mT and 0.1 MHz. Second order alone misses by up to 0.11 mT and
55 kHz, most at the largest g_n. The searches use random starts and are not proven to find every point.

Second order holds only while the Zeeman energy of the electron is small against the distance to the next doublet, Z2. Across
c it is 180 to 310 GHz between 1.57 and 2.65 T. Z2 is at 660 GHz (Bernal) and 630 GHz (the best fit to Wortman's levels) in
these models, and about 600 GHz is quoted for the crystal (Mair et al., p. 3). The two ends differ from that. The end with
the largest g_n puts it at 300 GHz, half its value; the fit allows it because its model misses the levels by 3.35 cm^-1 rms.
At the other end the next doublet, at 570 GHz, is of the wrong symmetry (M = +-3/2 mod 4) and the observed one lies above it,
at 700 GHz: that fit belongs to the 95 % range as defined here, since the labels of the levels are fitted and the order of the
two kinds is not, and a range that asked for the observed order would stop short of it. The last two lines above show what
second order does there, and `hyperfine_levels` warns of it. So no point above about 1 T can be trusted, in any column: not
Table II itself.

### What to try

* **Without a magnet:** G at 3.027 GHz (0.38 kHz wide at 7 uT, 1.5 kHz at 14 uT), if the preprint holds; else K at
  3.484 GHz (6.3 to 25 kHz).
* **With a field:** (5, 6), with the field in the a-b plane near 50 to 55 mT, at about 484 to 490 MHz. Scan the size from
  about 40 to 60 mT and the azimuth over 90 degrees; the full crystal-field systems above put it lower, at 46 to 50 mT and
  457 to 466 MHz. Its width is not promised: the models above give from 1 Hz to some hundred Hz.
* We do not recommend (4, 5) at 113 mT, or any of the points near 1.6 and 2 T.

How finely to scan, in the simplest model:

```text
(5, 6) of marsh2026 along a: 49.7 mT, 483.6 MHz, drive 18 GHz/T, population difference 1.9 %
  at the point           width at 7 uT    1.5 Hz
  |B| 0.1 mT too large   width at 7 uT     29 Hz
  tilted by 1 deg to c   width at 7 uT     44 Hz
  1 deg off the azimuth of a point, in the crystal fields: 4 to 31 Hz
  5 deg off the azimuth of a point, in the crystal fields: 17 to 152 Hz
  errors that Marsh et al. print, 100 draws: the field scatters by 0.6 mT (rms)
  with the signs of A and Q both reversed the point is at 43.7 mT
```

Step the size by about 0.1 mT and keep the field within a fraction of a degree of the a-b plane. Step the azimuth by 1 degree
or less: 1 degree off the best one already gives 4 to 31 Hz, 5 degrees 20 to 150 Hz. The printed errors matter less than
g_n. The place also rests on the sign of A along c, which Mair et al. fix from line intensities (p. 7).

### The measurement that decides

Measure the g_n tensor. Across c, it shows in how any nuclear line of the lower doublet moves with the size of the field.
Take the line (3, 4) near 0.2 T, at two azimuths 45 degrees apart (with `--full` the script computes this table from all
2912 states, in about 5 minutes):

```text
slope of the nuclear line (3, 4) with the size of a field across c, MHz/T, at 0 and 45 deg from x (a for
marsh2026, each crystal field's own x axis for the others), from
the 128 states of the ground multiplet (16 electronic times 8 nuclear), which give what all 2912 states give.
g_n read: the value with which the g, A and Q of that crystal field give the mean of the two slopes
  field  model                0 deg   45 deg    mean   g_n read  g_n true   second order at 0, 45
  0.2 T  marsh2026, bare g_n    27.9    27.9    27.9
  1.0 T  marsh2026, bare g_n     1.8     1.8     1.8
  0.2 T  Bernal                 70.7    71.9    71.3      -6.3      -6.5       73.2    73.3
  1.0 T  Bernal                 39.3    43.4    41.4      -5.4      -6.5       50.0    50.1
  0.2 T  levels                 76.2    78.6    77.4      -7.2      -7.5       80.0    80.1
  1.0 T  levels                 42.1    50.4    46.3      -6.0      -7.5       57.3    57.7
  0.2 T  largest               128.7   149.2   138.9     -15.5     -17.2      151.9   153.0
  1.0 T  largest                54.7   105.9    80.3     -10.5     -17.2      130.2   132.4
  0.2 T  smallest               60.1    59.1    59.6      -4.4      -4.5       60.4    60.3
  1.0 T  smallest               33.3    29.5    31.4      -4.0      -4.5       35.2    35.1
  the line in marsh2026 at 0.2 T: 432.4 MHz, drive 4.3 GHz/T, population difference 3.6 %
```

At 0.2 T the slope is 28 MHz/T with the bare g_n and, as the mean of the two azimuths, 60 to 139 MHz/T with the four crystal
fields. Read back with g, A, Q and a free g_n, the mean gives a g_n that is 2 to 10 % too small in size, and one azimuth alone
can be off by 18 %. That tells the bare value from an enhanced one and places the (5, 6) point; it is not a measurement of
g_n to a percent. Use the ground multiplet or all states here, not second order, which is off by up to 23 MHz/T. At 1 T
the slope reads g_n 10 to 39 % too small (-5.4 for -6.5, -10 for -17): the Zeeman energy of the electron, about 116 GHz, is then no longer
small against Z2.

The answer may already exist: Marsh et al. fitted spectra of several field directions up to 200 mT, of which the
paper shows those along c between 2.6 and 3.8 GHz (Fig. 3, p. 4), and it does not say that g_n was varied. A new fit of the
spectra across c with g_n free would tell. With g_n known, search again with it (`replace(tensors, g_n=...)`). Note that g and A of both papers were
fitted with the bare value, so a new fit of your spectra with the new g_n would move them a little.

### What this does not tell you

The coherence time: at zero field the preprint measures 652 us for G and 95 us for K, at a spin temperature that it puts at
13 mK (p. 7). Marsh et al. compute more than 3 s for fields near 2 T (p. 6), for points that move as above. Also not
here: the flips of the erbium electron spins and their effect on each other; strain, which the records leave out and which
splits the m_F = +-1 pairs; the inhomogeneous width; the coupling to your resonator; the effect of the drive on neighbouring
transitions.

**Measure first:** the zero-field spectrum. K near 3.484 GHz checks the hyperfine values; whether there are two lines at
3.0266 and 3.0280 GHz, 1.4 MHz apart, checks the preprint. Then the nuclear line in a field across c, and only then the scan
for (5, 6).
