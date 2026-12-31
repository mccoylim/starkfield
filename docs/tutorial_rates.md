# Tutorial: how long the spin of Er3+ in CaWO4 lives, and what cuts it short

One ion all the way: Er3+, an isotope without nuclear spin, in CaWO4, 7.881 GHz, the field in the ab plane 47 degrees
from a. M. Le Dantec et al., [arXiv:2106.14974](https://arxiv.org/abs/2106.14974), measured it there, below 1 K.

**The answer.** At 10 mK the spin relaxes with T1 = 4.8 s (measured). The calculation here says 1.4 s and is good to
an order of magnitude. The echo dies much earlier, at T2 = 23.2 ms (measured). The 183W nuclei alone allow 28.6 ms.
The other erbium ions, at 0.7e13 cm^-3, do little at this angle. Above 1 K relaxation itself gets fast, by the
calculation to microseconds at 4 K; no measurement used here checks that.

Section 5 adds the nuclear spin, with the isotope 167Er.
`python examples/20_rates.py` prints every number of the grey blocks, well under a minute on one core.

## 1. T1 from one coupling and one phonon bath

Inputs: the structure of Hazen et al., J. Phys. Chem. Solids 46, 253 (1985), COD 9009627. The crystal field of Bernal,
J. Chem. Phys. 55, 2538 (1971), in the values of [arXiv:0911.4818](https://arxiv.org/abs/0911.4818) (p. 1). The strain
coupling of point charges -2 on the eight nearest O (**assumed**, and the weakest input). An isotropic crystal with
6.12 g/cm^3 (4 CaWO4 per cell), Lame constants 40.78 and 57.94 GPa, and no phonon above 2.72 THz
([arXiv:2408.04732](https://arxiv.org/abs/2408.04732), Tables 3 and 5).

```python
from pathlib import Path

import numpy as np
from starkfield import Hamiltonian, Ion, free_ion
from starkfield.cif import read_cif
from starkfield.field import convert, rotate
from starkfield.ligand_field import point_charge_field
from starkfield.relaxation import Lattice, SpinLattice, fit_rates
from starkfield.response import strain_coupling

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
env = crystal.environment("Ca", n=8, elements=("O",), charges={"O": -2.0}, ion="Er3+")
field = convert({"A20": 231.0, "A40": -90.0, "A44": 852.0, "A60": -0.6, "A64": 396.0, "A6-4": 75.0},
                "ar", "starkfield")
charges = point_charge_field(env)      # Bernal's axes are turned about c: match the phase of B44
turn = -(np.angle(charges["B44"] + 1j * charges["B44i"]) - np.angle(field["B44"])) / 4
field = rotate(field, np.array([[np.cos(turn), -np.sin(turn), 0], [np.sin(turn), np.cos(turn), 0],
                                [0, 0, 1]]))
lattice = Lattice(6.12, v_l=4774, v_t=2581, debye=130.5)       # g/cm^3, m/s, K
u = np.array([np.cos(np.radians(47)), np.sin(np.radians(47)), 0])
ion = SpinLattice.from_field(Hamiltonian(Ion("Er3+")), {**free_ion("Er3+"), **field}, 0.066687 * u,
                             strain_coupling(env), lattice, n_states=16, because="point charges")
print(ion.t1(2.0, 0, 1))
print("1/T1 at 10 mK is at least", ion.least(0.01, 0, 1))
```

```text
T1 = 0.0005 to 0.07 s (order of magnitude: coupling: point charges; isotropic Debye crystal, trusted within a factor 2 by judgement; level energies as given)
  via 21.96 cm^-1 48 %, via 22.18 cm^-1 45.1 %, direct 4.42 %, via 26.94 cm^-1 1.28 %, via 27.2 cm^-1 1.07 %, Raman 0.211 %
  1/T1 goes as T^15.19 here
1/T1 at 10 mK is at least 0.014 1/s (within a factor 2: rotation of the surroundings only; isotropic Debye crystal, trusted within this factor by judgement)
```

`because=` names your coupling; its factor defaults to 10 for the coupling squared. From a factor of 3 on a number is
printed as a range; `.value` is its middle. `least` needs no coupling: a turn of the surroundings by a phonon follows
from the crystal field. Over temperature, with each process's share of the transfer:

```text
Er3+:CaWO4, T1 of the ground doublet at 7.881 GHz, 47 deg from a (times in s, shares in %)
  T (K)        T1     from       to  direct     Z2     Z3    Z4+  Raman  rotated  measured
   0.01       1.4     0.13       16  100.0    0.0    0.0    0.0    0.0       71       4.8
    0.1       1.4     0.12       15  100.0    0.0    0.0    0.0    0.0       68       4.6
    0.5      0.52    0.047      5.7  100.0    0.0    0.0    0.0    0.0       26       1.7
      1      0.27    0.024        3  100.0    0.0    0.0    0.0    0.0       13         -
      2     0.006  0.00053    0.068    4.4   93.0    2.3    0.0    0.2     0.14         -
      4   2.1e-06  1.9e-07  2.3e-05    0.0   86.9   13.1    0.1   -0.0  5.2e-05         -
      6   1.3e-07  1.2e-08  1.4e-06    0.0   77.0   20.7    2.3   -0.0  3.5e-06         -
     10     1e-08  9.3e-10  1.2e-07    0.0   55.0   21.9   23.2   -0.1  2.1e-07         -
```

"rotated" is T1 from the rotation of the surroundings alone (`least`), so roughly the longest T1. It holds to a factor 2
itself, and at 2 K and above it carries the error of the level energies as well (below).

"measured" is the law T1 = 4.8 s tanh(h nu / 2 k T) that the paper fits to its data up to 0.52 K (pp. 31, 32). Its
figure gives no frequency or angle: 7.881 GHz is **assumed**, and with angle T1 runs from about 4 to 15 s (p. 16).

**Where it is off.** At 10 mK the calculation is 3.3 times too fast, inside its range. The temperature law is that of
the direct process, as measured. Above 1 K the relaxation goes by way of the excited doublet Z2 (the Orbach process).
The calculated Z2 lies at 22.0 cm^-1, the measured one at 20.3 (arXiv:2301.03564, Table S1), and this error alone is a
factor 3.3 in the rate at 2 K. **The grade covers the coupling and the sound, not the level energies**; `because` says
"level energies as given" where the paths through other levels matter. Raman is small here; a slightly negative share is
second order on top of the steps through real levels.

## 2. Fitting measured rates: what the data do not show

The rates here are **made up**: 11 points from the published law between 20 and 520 mK with 5 % noise. Name the
processes that could act. One that the data do not show gets an upper limit instead of a value.

```python
T = np.linspace(0.02, 0.52, 11)
truth = 1 / 4.8 / np.tanh(6.62607015e-34 * 7.881e9 / (2 * 1.380649e-23 * T))      # 1/s
error = 0.05 * truth
rate = truth + error * np.random.default_rng(1).standard_normal(len(T))
fit = fit_rates(T, rate, error, [("direct", 7.881), ("power", 9), ("orbach", 20.3)])
print(fit)
```

```text
direct 7.881 GHz       0.2105 +- 0.0031
T^9                    not shown, below 16.9 (95 %)
orbach 20.3 cm^-1      not shown, below 1.14e+23 (95 %)
chi2 = 4 for 8 degrees of freedom
```

The limits are what these data cannot exclude, not estimates. A prediction carries them in its band:

```text
  T (K)     value       low      high  section 1
    0.3      0.38      0.36      0.39        1.2
      1       1.1       1.1   4.2e+10        3.7
      2       2.2       2.1   9.2e+16    1.7e+02
```

Inside the data the band is narrow. At 1 K its upper end is no rate anyone expects: **data below 0.52 K say nothing
about 1 K**. Section 1 has 170 1/s at 2 K, where the direct law alone gives 2.2. Only points above 1 K can tell.

## 3. The other erbium ions

The paper has 0.7e13 cm^-3 of erbium without nuclear spin (p. 24). The pulses flip some of them (instantaneous
diffusion), and they flip by themselves (spectral diffusion). The moments here are those of g = 8.38 in the ab plane.

```python
from starkfield import dopants
from starkfield.hyperfine import SpinHamiltonian

spin = SpinHamiltonian.from_tensors(g=np.diag([8.38, 8.38, 1.247]), I=0).system()
m = dopants.moments(spin, 0, 1, 0.0672 * u)
print(dopants.instantaneous_diffusion(m.change, m.change, 0.7e13, 0.58 / 1.8))     # at 32 deg
width = dopants.spectral_diffusion(m.change, m.change, 0.7e13, m.frequency, 0.1)  # 0.1 K
print(dopants.phase_memory(width, 1 / 4.6)[0])                                   # T1 measured at 0.1 K: 4.6 s
```

```text
32.72 1/s (exact for the static first-order coupling of magnetic dipoles at random positions, for the densities and flipped fractions given)
0.3 to 7 s (order of magnitude: independent ions at random positions; a measured width is as far off as this)
```

The same call gives T2 = 394 and 187 ms for the paper's two set-ups at 47 degrees, where its Eq. 11 has 400 and 190
(pp. 29, 30). At 32 degrees the line is narrow, more ions are flipped, and the paper sees it: it fits 33 ms (p. 31)
where its formula says 31, and 30.6 comes out here. "Exact" is for the density given and the flipped fraction
(bandwidth over line width), the paper's rough estimate.

Spectral diffusion does little here: at 10 mK the neighbours are polarised and T_M comes out as 7e+26 s, which says only
that these ions do nothing there. At 1 ppm of the Ca sites (**a second concentration, assumed**, same line) and 0.1 K they
would matter: T_M is 34 ms (8.7 to 130) without flip-flops and 1.2 ms (0.067 to 23) with them. The paper's T2 falls on
warming. At its 0.7e13 cm^-3 erbium alone gives 68 ms to 1.2 s at 0.5 K. Beside the 23.2 ms measured at 10 mK the low end
would shorten the echo by a quarter at most (167Er is not counted), so erbium explains no larger drop. The authors name
other paramagnetic impurities (p. 7).

## 4. The nuclei, with one and with several pulses

```python
from dataclasses import replace
from starkfield.coherence import nuclear_echo
from starkfield.hyperfine import isotope
from starkfield.nuclei import host_nuclei

w = replace(isotope("183W"), abundance=0.145)                     # the paper's, p. 36
bath = host_nuclei(crystal, "Ca", 80.0, "crystal", isotopes=[w])
echo = nuclear_echo(spin, 0, 1, 0.0672 * u, bath, np.linspace(0, 100e-3, 61), r_pair=15.0,
                    occupations=3, pulses=2)
print(echo.t2())
```

```text
no T2 upper limit for CPMG with 2 pi pulses: the expansion fails at 9 of 61 times (from the first |L| above 1 on, or where clusters whose divisor nears zero decide); and the envelope stays above 1/e (lowest 0.72): longer times count only where the expansion holds, and it already fails at some; try them, or another order, r_pair or bath, or fewer pulses
```

With one pulse (the Hahn echo) the limit is 28.6 ms; the manual's larger bath gives 27.6, the paper calculates 27.2
and measures 23.2. With 2 and with 4 pulses **no limit comes out**: the cluster expansion fails for these strongly
modulating nuclei, and longer times do not help here (tried to 300 ms with a 60 angstrom bath: the envelope then rises
again). So this page cannot say what dynamical decoupling would gain. The paper did not try it (p. 26).

## 5. With the nuclear spin: 167Er (I = 7/2)

At the field of section 1, states numbered by energy: from 0 to 15 the electron spin flips, from 0 to 1 only the nucleus.

```python
nuclear = SpinLattice.from_hyperfine(Hamiltonian(Ion("Er3+")), {**free_ion("Er3+"), **field}, "167Er", 0.066687 * u,
                                     strain_coupling(env), lattice, n_states=8, because="point charges")
for b in (15, 1):
    result = nuclear.t1(0.01, 0, b)                               # 10 mK
    print(f"0-{b}: {nuclear.energies[b] * 29.9792458:.3f} GHz, weight {result.weight:.2f}, T1 = {result.t1}")
```

```text
0-15: 10.860 GHz, weight 0.99, T1 = 0.03 to 3 s (order of magnitude: coupling: point charges; phonons on the electron only, other spins not included; isotropic Debye crystal, trusted within a factor 2 by judgement)
0-1: 0.414 GHz, weight 0.25, T1 = 4000 to 500000 s (order of magnitude: coupling: point charges; phonons on the electron only, other spins not included; isotropic Debye crystal, trusted within a factor 2 by judgement)
```

The flip is faster than in the even isotope as it lies higher (nu^-5). The second time is no lifetime to quote: it holds a
quarter of the recovery, and "for the lifetime of a nuclear spin, what often decides is not here: strain and rotation
acting on the hyperfine and quadrupole tensors, and the coupling to other spins" (`from_hyperfine`). The quadrupole also
lacks its lattice part, and a warning says so.

## 6. What limits what, and how far to trust it

```text
what limits what, at 10 to 100 mK
  process                          time                 how far to trust it
  spin-lattice relaxation, T1      0.13 to 16 s         order of magnitude; measured 4.8 s
  T1, rotation alone               71 s                 longest T1, to a factor 2
  nuclei of 183W, Hahn echo        28.6 ms              upper limit for these tensors
  nuclei of 183W, 2 and 4 pulses   none                 the expansion fails
  instantaneous diffusion, 47 deg  187 ms               exact for density and fraction flipped
  instantaneous diffusion, 32 deg  31 ms                exact for density and fraction flipped
  erbium spectral diffusion, 0.1 K  0.32 to 7.1 s        order of magnitude
  measured echo at 10 mK, 47 deg: T2 = 23.2 ms
```

Not in it: other paramagnetic impurities and electric field noise, relaxation through a resonator, a phonon bottleneck,
optical and local phonons, the direction dependence of the sound, contact and exchange coupling. At a clock transition
or a zero-field singlet the ion is not frozen: use `clock_echo`, whose time is an estimate only.
