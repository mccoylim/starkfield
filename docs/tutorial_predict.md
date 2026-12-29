# Tutorial: what a measurement would show

You have crystal-field parameters, from a paper or from your own fit, and want to know what the next measurement will see and how sure
that is. `predict` answers both. Run the blocks in order from the top folder of the package.

## 1. A published set with its errors

Er3+ in CaF2 at a site of C3v symmetry, fitted by M. D. Moull et al., [arXiv:2409.15622v2](https://arxiv.org/abs/2409.15622) (2024),
Tables 2-5. The paper gives an error for most parameters.

```python
import json
import numpy as np
from starkfield.predict import predict
from starkfield.prepare import from_parameters

paper = json.load(open("examples/literature/er_caf2_moull2024.json", encoding="utf-8"))
ratios = paper["free_ion"]["ratios"]
values = paper["parameters"]["values"] | paper["free_ion"]["values"]
m0, p2 = values.pop("M0"), values.pop("P2")                  # the paper's magnetic operators
values |= {"M0_cw": m0, "M2_cw": ratios["M2/M0"] * m0, "M4_cw": ratios["M4/M0"] * m0,
           "P2_cw": p2, "P4_cw": ratios["P4/P2"] * p2, "P6_cw": ratios["P6/P2"] * p2}
values.pop("E_avg")                                        # shifts all levels alike
errors = paper["parameters"]["errors"] | paper["free_ion"]["errors"]
errors.pop("E_avg")

problem = from_parameters("Er3+", values, convention="starkfield", unit="cm^-1", group="C3v").problem
found = predict(problem, errors=errors, level=0.95)
levels, g = (found[name].curves["solution 0"] for name in ("levels", "g"))
for i in range(4):
    print(f"Z{i + 1}: {levels['values'][i, 0]:6.1f} cm^-1 ({levels['lower'][i, 0]:.1f} to {levels['upper'][i, 0]:.1f})"
          f"   g_z {g['values'][i, 2]:5.2f}   g_x {g['values'][i, 0]:5.2f}")
```

```text
Z1:    0.0 cm^-1 (0.0 to 0.0)   g_z  2.34   g_x  8.95
Z2:   48.1 cm^-1 (36.0 to 60.2)   g_z  6.86   g_x  0.00
Z3:  102.5 cm^-1 (74.3 to 130.7)   g_z 11.46   g_x  1.26
Z4:  195.2 cm^-1 (153.3 to 237.1)   g_z 14.95   g_x  1.09
```

The band says how far the levels move within the errors of the parameters. The errors of a published set are usually correlated, but
the correlations are rarely printed; `predict` takes the errors as independent and says so:

```python
for note in found.notes:
    print(note)
```

```text
The values of B20, B40, B43, B60, B63, B66 are taken as written (they are marked free in the problem): no fit was made here.
The errors of B20, B40, B43, B60, B63, B66, F2, F4, F6, zeta (cm^-1) are taken as independent; published errors are correlated, so the band can be too wide or too narrow. Parameters without an error are held fixed.
g: in places the derivative and the draws disagree by more than 20 % (levels that cross, a curved dependence, a parameter at its bound); there the band is the quantiles of the draws, widened where needed to contain the curve.
The band is the uncertainty of the parameters alone: not the noise of the coming measurement, not the error of the model, not that of parameters held fixed. It rests on the errors given: if those are too small, so is the band.
Not in the model: exchange and dipolar fields between the ions, hyperfine structure, phonons (vibronic shifts and sidebands), demagnetisation and diamagnetic signals.
```

## 2. From a fit

A fit result knows the covariance of its parameters and whether the data fix them. Here the eight levels of the ground multiplet of
Er3+ in LiYF4 (S. M. Kulpa, J. Phys. Chem. Solids 36, 1317 (1975), Table 2) are fitted in the multiplet basis with the symmetry D2d, a
common approximation of the S4 site. We give the levels an error of 2 cm^-1, which is about what these approximations are worth, not the
error of the measurement. The g values of the paper are kept aside.

```python
from starkfield import Hamiltonian, Ion
from starkfield.fit import datasets
from starkfield.fit.data import DataFit

data = json.load(open("examples/literature/er_liyf4_kulpa1975.json", encoding="utf-8"))
irrep = {"G5,6": "E1/2", "G7,8": "E3/2"}
observed = [{"energy": e, "irrep": irrep[label]} for e, _, label in data["levels"]["4I15/2"]]
h = Hamiltonian(Ion("Er3+", basis="multiplet"), "D2d")
result = DataFit(h, datasets.Levels(observed, 2.0, offset="common")).fit(n_starts=20)
print(result.state)
found = predict(result, ["levels", "magnetization"], T=2.0, B=[1.0, 4.0, 7.0], direction=["x", "z"])
print(found.summary().split("g, solution 0:")[0])          # the summary goes on with every g and the notes
for name in ("solution 0", "solution 1"):
    g = found["g"].curves[name]
    (x, _, z), half = g["values"][0], (g["upper"] - g["lower"])[0] / 2
    print(f"ground level, {name}: g_x {x:.2f} +- {half[0]:.2f}   g_z {z:.2f} +- {half[2]:.2f}")
```

```text
several
Warning: Not determined: 2 different solutions fit equally well (chi2 within 4 of the best: 0.770299, 1.36222). The error bars hold only around the one shown.

Bands: 68.3 % of the uncertainty of the parameters.

levels (cm^-1), solution 0:
  level  irrep  degeneracy  multiplet        energy
      0   E1/2           2     4I15/2   0.0000 +- 0
      1   E3/2           2     4I15/2   18.2 +- 2.1
      2   E1/2           2     4I15/2   29.2 +- 2.8
      3   E3/2           2     4I15/2   56.6 +- 2.1
      4   E3/2           2     4I15/2  252.1 +- 2.4
      5   E3/2           2     4I15/2  291.4 +- 2.8
      6   E1/2           2     4I15/2  321.7 +- 2.0
      7   E1/2           2     4I15/2  346.6 +- 2.5

levels (cm^-1), solution 0, axes turned 1: the same as solution 0

levels (cm^-1), solution 1:
  level  irrep  degeneracy  multiplet        energy
      0   E1/2           2     4I15/2   0.0000 +- 0
      1   E3/2           2     4I15/2   19.3 +- 2.2
      2   E1/2           2     4I15/2   29.2 +- 2.7
      3   E3/2           2     4I15/2   57.4 +- 2.4
      4   E3/2           2     4I15/2  253.8 +- 2.4
      5   E3/2           2     4I15/2  290.7 +- 2.7
      6   E1/2           2     4I15/2  321.4 +- 1.8
      7   E1/2           2     4I15/2  347.9 +- 2.6

levels (cm^-1), solution 1, axes turned 1: the same as solution 1


ground level, solution 0: g_x 7.92 +- 0.16   g_z 1.17 +- 0.32
ground level, solution 1: g_x 7.69 +- 0.19   g_z 4.70 +- 0.42
```

```python
for c in sorted(found["magnetization x"].curves.values(), key=lambda c: c["values"][2, 0]):
    print(f"M_x at 7 T = {c['values'][2, 0]:.2f} mu_B ({c['lower'][2, 0]:.2f} to {c['upper'][2, 0]:.2f})")
```

```text
M_x at 7 T = 5.46 mu_B (5.40 to 5.52)
M_x at 7 T = 5.49 mu_B (5.45 to 5.53)
M_x at 7 T = 5.65 mu_B (5.63 to 5.67)
M_x at 7 T = 6.94 mu_B (6.80 to 7.08)
```

Eight levels leave two solutions, and each has two settings of the axes that the levels cannot tell apart. At S4, C4, C3, C6 and C2
such sets can also be the field turned upside down and about z, with other signs of its parameters. There is one curve for each,
never a mean: a magnetisation measurement along x would decide between several of them. Warnings of the fit are printed first, word
for word; where the fit says that the stated errors are too small, the band uses the scaled errors. The paper quotes g = 8.1 across and 3.137 along
the c axis for the ground level. Both solutions come near the first; along c one says 1.2 +- 0.3 and the other 4.7 +- 0.4, and neither
agrees. That is the error of the model (D2d for an S4 site, one multiplet only), which no band contains.

## 3. Tables, figures and the command line

```python
import tempfile
folder = tempfile.mkdtemp()
for path in found.to_csv(folder):
    print(path.name)
```

```text
notes.txt
levels.csv
g.csv
magnetization_x.csv
magnetization_z.csv
```

`found.plot()` draws one panel per table with the bands shaded (it needs matplotlib). On the command line the same is

```bash
starkfield template --out yb.txt
starkfield fit yb.txt --out fit.json --json
starkfield predict fit.json --quantity magnetization --T 2 --B 0:7:0.1 --direction x --direction z -o predicted
starkfield predict yb.txt --quantity neutron --T 5 --resolution 0.5 --unit meV --error B20=12
```

The quantities are `levels` (with g), `magnetization`, `chi`, `chiT`, `inverse_chi`, `heat_capacity`, `neutron`, `absorption`,
`emission`, `lines` (transition energies against B) and `epr` (resonance fields against the direction of B).

Two more things to know. At a site without a two-fold axis across z or a vertical mirror (S4, C3, C4 ...) nothing in the symmetry says where x
lies, and a fit says it only if it determined the angle: data that depend on it, the imaginary partner (e.g. B44i) free, an error
of the angle (read off the whole field or off its terms of one rank) below 10 degrees, and a second check by refits with the field
turned. Otherwise a quantity in a direction off z is given as its smallest and largest value over that angle (`any direction in the
plane`, or `on the cone about z` for a direction like 1,0,1), and polarised light whose spectrum depends on that angle is refused,
with the polarisations that can be asked for. And a number without a band says why (`no error: ...`). A problem file without a fit
is taken in its own axes.

Where the data only just fix the angle, the band of a quantity off z is too narrow: in simulated S4 fits of this kind the 68 % and
95 % bands of M across z held the true value in only 46 to 55 % and 72 to 85 % of the cases (ordinary fits with x fixed: 68 and
95 %).

To fix x at S4 or C4 with M(H), measure along a second direction about 20 degrees from the first: in simulations that mostly separates
the two angles that one direction leaves, while 45 degrees mostly does not.

What the band is: the uncertainty of the parameters. It does not contain the noise of the coming measurement, the error of the model
(exchange between the ions, hyperfine structure, phonons, demagnetisation are all left out) or the errors of values held fixed. A fit
of few levels with an estimated error has few degrees of freedom, and its band may well be too narrow. The band rests on the errors
stated for the data: if those are too small, so is the band.
