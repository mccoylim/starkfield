# Tutorial: from a published field to levels, g values, susceptibility and a spectrum

You have a paper that prints crystal-field parameters, and you want to know what they imply. The example is
Er3+ in CaF2 at a site of C3v symmetry, where an oxygen ion has replaced a neighbouring fluorine. M. D. Moull
and co-workers fitted its levels and line intensities ([arXiv:2409.15622v2](https://doi.org/10.48550/arXiv.2409.15622),
a preprint, Tables 2 to 5). Their numbers are in `examples/literature/er_caf2_moull2024.json`. Run the blocks in order
from the top folder of the package.

## 1. The parameters

Energies are in cm^-1. The first group of parameters belongs to the free ion, the second to the crystal field.

```python
import json
import numpy as np
from starkfield import CrystalField, Hamiltonian, Ion

paper = json.load(open("examples/literature/er_caf2_moull2024.json", encoding="utf-8"))
free = dict(paper["free_ion"]["values"])
print({name: free[name] for name in ("F2", "F4", "F6", "zeta", "M0", "P2")})
field = CrystalField(paper["parameters"]["values"], group="C3v", source="Moull et al. 2024")
print(field.to_text())
```

```text
{'F2': 96493, 'F4': 68015, 'F6': 53967, 'zeta': 2362, 'M0': 3.86, 'P2': 594}
# point group: C3v
# convention: starkfield; unit: cm^-1
# source: Moull et al. 2024
B20               1268
B40               1760
B43               1233
B60                792
B63               -658
B66                418
```

`CrystalField` checks the names against the point group. A `B44` would raise an error here, because C3v forbids it.

Two details need care in every paper.

- **Convention.** This paper uses the form called `starkfield` in this package. If yours prints Stevens or `A_n^m <r^n>` values,
  convert them first (see [conventions.md](conventions.md)).
- **Magnetic free-ion operators.** Values of `M0` and `P2` belong to the operator tables of the original fit. Most published sets
  used the old Crosswhite tables, which have names that end in `_cw`. `M2`, `M4`, `P4` and `P6` follow from fixed ratios.
  We assume the old tables here, and step 2 tests the assumption.

```python
ratios = paper["free_ion"]["ratios"]
m0, p2 = free.pop("M0"), free.pop("P2")
free.pop("E_avg")                                         # shifts all levels alike
free.update({"M0_cw": m0, "M2_cw": ratios["M2/M0"] * m0, "M4_cw": ratios["M4/M0"] * m0,
             "P2_cw": p2, "P4_cw": ratios["P4/P2"] * p2, "P6_cw": ratios["P6/P2"] * p2})
```

## 2. The levels

`Ion("Er3+")` holds all 364 states of 4f11. The Hamiltonian is solved in one block per irreducible representation.

```python
ion = Ion("Er3+")
model = Hamiltonian(ion, "C3v")
scheme = model.solve((free, field))
print("\n".join(scheme.to_table().splitlines()[:9]))

for label in ("4I15/2", "4I13/2"):
    ours = scheme.multiplet(label).energies - scheme.energies[0]
    printed = np.array(paper["published_calculated"][label])
    measured = np.array([row[0] for row in paper["levels"][label]], float)      # nan: not seen
    print(label, "ours    ", ours.round(1))
    print(label, "printed ", (printed - paper["published_calculated"]["4I15/2"][0]).round(1))
    print(label, "measured", measured)
```

```text
level        E/cm^-1  g  irrep         multiplet    composition
    0         0.0000  2  E1/2          4I15/2       0.50 |4I15/2, +-1/2> + 0.27 |4I15/2, +-7/2>
    1        48.0580  2  1E3/2+2E3/2   4I15/2       0.48 |4I15/2, +-9/2> + 0.48 |4I15/2, +-3/2>
    2       102.5046  2  E1/2          4I15/2       0.79 |4I15/2, +-11/2> + 0.14 |4I15/2, +-5/2>
    3       195.1652  2  E1/2          4I15/2       0.93 |4I15/2, +-13/2> + 0.03 |2K15/2, +-13/2>
    4       416.7392  2  E1/2          4I15/2       0.62 |4I15/2, +-5/2> + 0.20 |4I15/2, +-7/2>
    5       437.9643  2  1E3/2+2E3/2   4I15/2       0.49 |4I15/2, +-3/2> + 0.46 |4I15/2, +-9/2>
    6       452.4126  2  E1/2          4I15/2       0.47 |4I15/2, +-7/2> + 0.41 |4I15/2, +-1/2>
    7       751.4934  2  1E3/2+2E3/2   4I15/2       0.94 |4I15/2, +-15/2> + 0.03 |4I15/2, +-9/2>
4I15/2 ours     [  0.   48.1 102.5 195.2 416.7 438.  452.4 751.5]
4I15/2 printed  [  0.   48.1 102.7 195.4 416.9 438.2 452.6 751.6]
4I15/2 measured [  0.  51. 100. 200. 429. 444. 460. 750.]
4I13/2 ours     [6574.9 6602.9 6678.6 6789.2 6814.8 6832.3 7074.2]
4I13/2 printed  [6584.4 6612.5 6688.2 6798.8 6824.4 6841.9 7083.7]
4I13/2 measured [6589.6 6615.5 6685.8 6802.7 6822.9    nan    nan]
```

The printed levels count from the centre used in the fit, so we subtract the printed ground level. The ground multiplet
agrees with the printed one to 0.2 cm^-1. All of 4I13/2 lies about 10 cm^-1 lower than printed, while its splittings agree. So
compare centres and splittings separately, for the two versions of the magnetic operators.

```python
def compare(parameters):
    levels = model.solve((parameters, field))
    for label in ("4I13/2", "4I11/2", "4F9/2", "4S3/2"):
        printed = np.array(paper["published_calculated"][label]) - 2.8      # 2.8: printed ground level
        shift = levels.multiplet(label).energies - levels.energies[0] - printed
        print(f"  {label}: centre {shift.mean():6.1f}, splittings within {np.ptp(shift):.1f}")

print("old tables (_cw)")
compare(free)
print("correct operators")
compare({name.removesuffix("_cw"): value for name, value in free.items()})
```

```text
old tables (_cw)
  4I13/2: centre   -9.6, splittings within 0.1
  4I11/2: centre  -16.0, splittings within 0.3
  4F9/2: centre   -8.8, splittings within 1.0
  4S3/2: centre  -10.7, splittings within 0.3
correct operators
  4I13/2: centre  -17.3, splittings within 0.1
  4I11/2: centre  -18.9, splittings within 0.9
  4F9/2: centre  -31.8, splittings within 3.3
  4S3/2: centre  -42.1, splittings within 0.1
```

The old tables come closer, which supports the assumption. A difference of 9 to 16 cm^-1 in the centres remains. We do not know its
origin. It hardly touches what follows, because g values and splittings do not depend on it. The splittings show that we read the
crystal field and its convention as the authors did. The distance to the *measured* levels is a different matter. It is the error of
the model.

## 3. The g tensor of the ground doublet

```python
g = scheme.g_tensor(0)
print("along C3:", round(g.along([0, 0, 1]), 2), " across:", round(g.along([1, 0, 0]), 2))
print("printed :", paper["g_values"]["calculated_par_perp"]["Z1"], "(parallel, perpendicular)")
print("composition:", scheme.composition(0, n=4))
for i in range(1, 4):
    print(i, scheme.irreps[i], scheme.g_tensor(i).values.round(2))
```

```text
along C3: 2.34  across: 8.95
printed : [8.95, 2.34] (parallel, perpendicular)
composition: [('4I15/2', -0.5, 0.2515160808590783), ('4I15/2', 0.5, 0.2515160808590783), ('4I15/2', -3.5, 0.13631164341615928), ('4I15/2', 3.5, 0.13631164341615923)]
1 1E3/2+2E3/2 [0.   0.   6.86]
2 E1/2 [ 1.26  1.26 11.46]
3 E1/2 [ 1.09  1.09 14.95]
```

The numbers agree with the paper, but what it prints as parallel to C3 comes out across it. Symmetry decides who is right. A doublet of the type 1E3/2+2E3/2 cannot have a moment across a threefold axis, so two of its g values are zero.
The paper prints zero in the *parallel* column of just these doublets. The columns of the table seem to be exchanged. A calculation is a good way
to find such slips, in a paper and in your own notes.

## 4. The susceptibility

```python
from starkfield.magnetism import susceptibility

print("   T/K   chi T along C3   across   powder    (emu K/mol)")
for T in (2, 20, 100, 300):
    chi = susceptibility(model, (free, field), T)
    print(f"{T:6} {chi[2, 2] * T:12.2f} {chi[0, 0] * T:10.2f} {np.trace(chi) / 3 * T:8.2f}")
free_ion = Hamiltonian(Ion("Er3+", basis="multiplet"))     # no field: 16 degenerate states
print("free 4I15/2 ion:", round(susceptibility(free_ion, {}, 300)[0, 0] * 300, 2))
```

```text
   T/K   chi T along C3   across   powder    (emu K/mol)
     2         0.53       7.94     5.47
    20         0.85      11.31     7.82
   100         4.70      12.97    10.21
   300         8.45      12.37    11.06
free 4I15/2 ion: 11.49
```

At low temperature only the ground doublet counts, and the moment lies mainly across C3. At 300 K the average approaches the
Curie constant of the free multiplet, `N_A mu_B^2 g_J^2 J(J+1) / 3 k_B`.

## 5. The absorption spectrum near 1.5 um

The paper also gives six intensity parameters `A^lambda_tp`. They describe the electric dipole moment that the odd part of the
crystal field lends to the 4f states. With them, and with the magnetic dipole that needs no parameter, every line has an absolute
strength.

```python
from starkfield.optical import Transitions, absorption_spectrum

A = {name: value * 1e-12 for name, value in paper["intensity"]["A_tp"].items()}                 # cm
light = Transitions(scheme, A=A, group="C3v")
n = paper["intensity"]["refractive_index"]
lines = light.lines("absorption", initial=[0, 1], final=(6500, 7200), n=n)      # from Z1
printed = [row[1] for row in paper["intensity"]["oscillator_strengths_from_Z1_1e-10"]["4I13/2"]]
print("energy      ", lines.energy.round(1))
print("f/1e-10     ", (1e10 * lines.strength).round())
print("printed calc", printed)

x = np.linspace(6400, 7200, 8001)                         # cm^-1
for T in (4, 77):
    everything = light.lines("absorption", initial=(0, 800), final=(6500, 7200), n=n)
    sigma = absorption_spectrum(everything, x, T, fwhm=2.0)                     # cm^2
    strongest = x[1:-1][(sigma[1:-1] > sigma[:-2]) & (sigma[1:-1] > sigma[2:])
                        & (sigma[1:-1] > 0.2 * sigma.max())]
    print(f"{T} K, lines above a fifth of the strongest:", strongest.round(1))
```

```text
energy       [6574.9 6602.9 6678.6 6789.2 6814.8 6832.3 7074.2]
f/1e-10      [2513.  774.  458.  407.  762. 1187.  202.]
printed calc [2522, 778, 460, 409, 766, 1193, 202]
4 K, lines above a fifth of the strongest: [6574.9 6602.9 6814.8 6832.3]
77 K, lines above a fifth of the strongest: [6526.8 6554.9 6574.9 6602.9 6766.8 6814.8 6832.3]
```

At 77 K lines from the second and third levels appear. The width of 2 cm^-1 is an input and not a result. To draw the spectrum use
`starkfield.plot.plot_spectrum(x, sigma)`.

## What you may conclude

- The parameters give the printed splittings, g values and strengths, so the transcription of the crystal field is right.
- They were *fitted* to these levels, to the g values of the ground doublet and to line strengths. Agreement with those data is no test of the model. The
  susceptibility and the 77 K spectrum are predictions, and a measurement of either would be a test.
- The error bars of the parameters are in the paper. To see what they mean for a prediction, repeat step 3 with parameters moved
  within them.
