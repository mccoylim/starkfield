# Tutorial: from measured levels to a crystal field

You have measured Stark levels and want the crystal field. The example is Er3+ in LiYF4 at 2 K, with 18 levels from
S. M. Kulpa, J. Phys. Chem. Solids 36, 1317 (1975), [Table 2](https://doi.org/10.1016/0022-3697(75)90210-3). The same table lists
g values, which we keep aside. They will test the fit. Run the blocks in order from the top folder of the package; the whole page takes
about a minute.

## 1. The data

```python
import json
import numpy as np
from starkfield import LevelFit, PointGroup, free_ion

paper = json.load(open("examples/literature/er_liyf4_kulpa1975.json", encoding="utf-8"))
for multiplet, rows in paper["levels"].items():
    print(multiplet, [(energy, irrep) for energy, sigma, irrep in rows if energy is not None])
```

```text
4I15/2 [(0, 'G5,6'), (17.25, 'G7,8'), (28.97, 'G5,6'), (55.7, 'G7,8'), (252, 'G7,8'), (291, 'G7,8'), (320, 'G5,6'), (347, 'G5,6')]
4I13/2 [(6534.65, 'G7,8'), (6538.58, 'G5,6'), (6578.98, 'G5,6'), (6673.93, 'G7,8'), (6697.24, 'G5,6'), (6723.6, 'G7,8'), (6737.55, 'G5,6')]
4I11/2 [(10217.85, 'G7,8')]
4F9/2 [(15302.08, 'G7,8')]
4S3/2 [(18432.44, 'G5,6')]
```

The paper assigns a symmetry label to each level. That is worth as much as the energies, because it says which calculated level a
measured one belongs to. We translate the labels of the paper into those of the program.

```python
labels = {"D2d": {"G5,6": "E1/2", "G7,8": "E3/2"},
          "S4": {"G5,6": "1E1/2+2E1/2", "G7,8": "1E3/2+2E3/2"}}

def observed(group):
    return {multiplet: [{"energy": energy, "irrep": labels[group].get(irrep)}
                        for energy, sigma, irrep in rows]
            for multiplet, rows in paper["levels"].items()}
```

A level that was not seen has the energy `None`. Never leave it out silently or guess a value: the fit must know that a level is missing.

## 2. The model

The site has S4 symmetry. It is often treated as D2d, which has one parameter fewer.

```python
print("D2d:", PointGroup("D2d").allowed_parameters())
print("S4: ", PointGroup("S4").free_parameters(fix_axes=True))
```

```text
D2d: ['B20', 'B40', 'B44', 'B60', 'B64']
S4:  ['B20', 'B40', 'B44', 'B60', 'B64', 'B64i']
```

S4 leaves the direction of x open. `fix_axes=True` uses this freedom to remove `B44i`. If you fit both `B44` and `B44i`, one combination
only turns the axes and has no error bar.

The free-ion parameters stay at the values of a published set for LiYF4 (Cheng et al. 2016, taken from qlanth). They place the
multiplets, but not to within 1 cm^-1. So we use `offset="multiplet"`: each multiplet gets a free shift, and only splittings count.

The choice of the zero deserves a thought. The paper gives the ground level as 0, but it was measured like all others.

| `offset` | meaning | use it when |
|---|---|---|
| `"ground"` | the level at 0 is exact and is no datum | lines start from the ground level and the free-ion part is fitted |
| `"common"` | one shift; the level at 0 is a datum with its error | the ground level was measured like the rest |
| `"multiplet"` | one shift per multiplet | the free-ion part is not to be trusted |

## 3. Many starts

```python
def model(group):
    return LevelFit("Er3+", observed(group), group, fixed=free_ion("Er3+", "LiYF4"),
                    free=PointGroup(group).free_parameters(fix_axes=True), offset="multiplet")

d2d = model("D2d").fit(n_starts=20)
print("data:", d2d.n_data, " parameters:", len(d2d.free), " shifts:", d2d.n_offsets, " dof:", d2d.dof)
for minimum in d2d.minima:
    print(f"rms {np.sqrt(minimum.chi2 / d2d.n_data):5.2f}  from {minimum.found:2} starts  ",
          {name: round(minimum.params[name]) for name in d2d.free})
```

```text
data: 18  parameters: 5  shifts: 5  dof: 8
rms  2.69  from  8 starts   {'B20': 379, 'B40': -759, 'B44': 903, 'B60': -32, 'B64': 641}
rms  3.73  from 12 starts   {'B20': 312, 'B40': -637, 'B44': 1087, 'B60': -48, 'B64': 591}
```

There are two minima. More than half of the starts end in the worse one, whose rms does not look alarming by itself. Look at this list
after every fit.

## 4. The certificate

More starts make a better minimum less likely, but they prove nothing. For few parameters the program can prove it.

```python
d2d = model("D2d").certify(d2d)
certificate = d2d.certificate
print("certified:", d2d.certified)
print(f"chi2 = {certificate.chi2:.2f}, and no parameters in the box give less than "
      f"{certificate.lower_bound:.2f}")
print({name: tuple(round(limit) for limit in limits) for name, limits in d2d.bounds.items()})
```

```text
certified: True
chi2 = 130.39, and no parameters in the box give less than 130.26
{'B20': (-3048, 3048), 'B40': (-4855, 4855), 'B44': (-3433, 3433), 'B60': (-2780, 2780), 'B64': (-1966, 1966)}
```

This closes one question only. No D2d field *in this box*, with *these* levels, labels and free-ion parameters, fits better than an rms of
2.7 cm^-1. The paper quotes 0.7 to 1.3 cm^-1 for most of the low levels, so the model is not good enough. A certificate can be bad news.

## 5. The better model

```python
s4 = model("S4").fit(n_starts=20)
print(s4.summary())
```

```text
Best fit found: chi2 = 2.94115, 18 data, dof = 7, rms = 0.4042, sigma = 0.6482; method 'multistart', reached from 20 of 20 starts, 1 distinct minima.
Global minimum: not certified. This is the best of the minima found, which proves nothing about others.
Parameters: all determined to first order by the data.

parameter         value      error     scaled                  bounds
B20            383.0808    14.2145     9.2138       [-3048.2, 3048.2]
B40           -748.5822    15.0100     9.7295       [-4854.9, 4854.9]
B44           -956.5724    11.0487     7.1618       [-3432.9, 3432.9]
B60            -27.8746     5.0527     3.2752       [-2780.2, 2780.2]
B64           -605.3156     3.9273     2.5457       [-1965.9, 1965.9]
B64i           141.2436     6.8772     4.4578       [-1965.9, 1965.9]
(error: from the given sigmas; scaled: times sqrt(chi2/dof))

datum                        observed   calculated   calc-obs  irrep
4I15/2 0                        0.000       -0.038     -0.038  1E1/2+2E1/2
4I15/2 17.25                   17.250       17.158     -0.092  1E3/2+2E3/2
4I15/2 28.97                   28.970       29.222      0.252  1E1/2+2E1/2
4I15/2 55.7                    55.700       55.976      0.276  1E3/2+2E3/2
4I15/2 252                    252.000      252.124      0.124  1E3/2+2E3/2
4I15/2 291                    291.000      291.066      0.066  1E3/2+2E3/2
4I15/2 320                    320.000      320.126      0.126  1E1/2+2E1/2
4I15/2 347                    347.000      346.286     -0.714  1E1/2+2E1/2
4I13/2 6534.65               6534.650     6534.474     -0.176  1E3/2+2E3/2
4I13/2 6538.58               6538.580     6538.891      0.311  1E1/2+2E1/2
4I13/2 6578.98               6578.980     6578.061     -0.919  1E1/2+2E1/2
4I13/2 6673.93               6673.930     6673.617     -0.313  1E3/2+2E3/2
4I13/2 6697.24               6697.240     6697.640      0.400  1E1/2+2E1/2
4I13/2 6723.6                6723.600     6723.327     -0.273  1E3/2+2E3/2
4I13/2 6737.55               6737.550     6738.521      0.971  1E1/2+2E1/2
4I11/2 10217.9              10217.850    10217.850      0.000  1E3/2+2E3/2
4F9/2 15302.1               15302.080    15302.080      0.000  1E3/2+2E3/2
4S3/2 18432.4               18432.440    18432.440      0.000  1E1/2+2E1/2
7 other parameter set(s) give the same levels (re-labelled axes, see .equivalents).
```

One more parameter lowers the rms from 2.7 to 0.4 cm^-1. All starts lead to the same minimum. A certificate for
six parameters takes minutes instead of seconds, so it is not part of this page. `model("S4").certify(s4, max_seconds=600)` took 332 s on a
desktop computer and proved that no parameters in the box give less than chi2 = 2.938, where the fit has 2.941. Without that run the right words are *best fit found*.

## 6. The errors

We gave every level the error 1 cm^-1, which is a guess. The paper quotes 0.2 to 6 cm^-1. Three estimates help to judge the error bars.

```python
from starkfield.fit.uncertainty import leave_one_out, profile

print("        value   error  scaled   profile, 68 %")
for name in s4.free:
    p = profile(s4, name)
    print(f"{name:5} {s4.values[name]:7.0f} {s4.errors[name]:7.1f} {s4.scaled_errors[name]:7.1f}"
          f"   {p.lower:.0f} to {p.upper:.0f}")
left_out = leave_one_out(s4)
print(f"rms of the fit {s4.rms:.2f}, of levels predicted from the others {left_out.rms:.2f}")
print("not predictable:", [name for name, e in zip(left_out.labels, left_out.errors) if np.isnan(e)])
```

```text
        value   error  scaled   profile, 68 %
B20       383    14.2     9.2   369 to 397
B40      -749    15.0     9.7   -763 to -734
B44      -957    11.0     7.2   -967 to -946
B60       -28     5.1     3.3   -33 to -23
B64      -605     3.9     2.5   -609 to -601
B64i      141     6.9     4.5   134 to 148
rms of the fit 0.40, of levels predicted from the others 0.94
not predictable: ['4I11/2 10217.9', '4F9/2 15302.1', '4S3/2 18432.4']
```

- `error` rests on the 1 cm^-1. `scaled` multiplies it by `sqrt(chi2/dof)`, as if the scatter told the true error. Here it is smaller,
  because the levels fit better than 1 cm^-1. With 7 degrees of freedom this factor is itself uncertain, so quote the larger value.
- The profile agrees with the linear errors, so the fit is close to linear around the minimum.
- A level left out is predicted worse than a fitted one is reproduced. This number tells how well the model
  predicts levels.
- Three multiplets have one measured level each. The free shift takes it up, so these levels say nothing about the field.

None of these numbers contains the error of the model itself: fixed free-ion parameters, and one field for all multiplets.

## 7. A prediction

The g values were not used so far. The paper prints them for 11 doublets along c, and quotes g across c for the ground doublet.

```python
def compare_g(fit, group):
    scheme, calculated, measured = fit.scheme(), [], []
    for entry in paper["g_values"]:
        if entry["g_par"] is None:
            continue
        rows, k = paper["levels"][entry["multiplet"]], entry["level"]
        same = [i for i in scheme.multiplet(entry["multiplet"]).indices
                if scheme.irreps[i] == labels[group][rows[k][2]]]
        rank = sum(row[2] == rows[k][2] for row in rows[:k])         # which of this symmetry
        calculated.append(scheme.g_tensor(same[rank]).along([0, 0, 1]))
        measured.append(abs(entry["g_par"]))
    return np.array(calculated), np.array(measured)

for group, fit in (("D2d", d2d), ("S4", s4)):
    calculated, measured = compare_g(fit, group)
    print(f"{group}: rms of g along c {np.sqrt(np.mean((calculated - measured) ** 2)):.2f}")
print("measured  ", measured)
print("S4 predicts", calculated.round(2))
ground = s4.scheme().g_tensor(0)
print("ground doublet across c:", round(ground.along([1, 0, 0]), 2), "measured", 8.10)
```

```text
D2d: rms of g along c 1.11
S4: rms of g along c 0.62
measured   [3.137 7.97  0.11  2.38  1.37  1.13  4.07  5.86  1.44  9.84  5.26 ]
S4 predicts [ 2.57  7.5   0.65  3.31  1.53  1.52  5.14  6.92  1.34 10.01  5.31]
ground doublet across c: 8.31 measured 8.1
```

The levels alone predict g with a typical error of 0.6, on values between 0.1 and 10. The S4 field does better here than the D2d field. The ground doublet comes out at 2.57
where EPR gives 3.137, far outside the experimental error. The next step is a fit to levels and g together: give the ground level the entries
`"g": {"z": 3.137, "x": 8.10}, "g_sigma": 0.1`. After that the g values are no longer predictions.

## 8. How to report it

> We fitted six crystal-field parameters (S4, B44i = 0 by choice of axes) to 18 levels of Er3+:LiYF4 (Kulpa 1975) with the
> published symmetry labels, equal weights and one free shift per multiplet. The free-ion parameters were fixed at a published set. The fit has an rms of
> 0.40 cm^-1 with 7 degrees of freedom. It was reached from all 20 starting points, and a certificate shows that it is the global minimum for these labels
> in the box |B20| < 3048, |B40| < 4855, |B44| < 3433, |B60| < 2780, |B64|, |B64i| < 1966 cm^-1. Errors are one standard
> deviation for 1 cm^-1 per level and do not include errors of the model. Leaving out one level at a time, the rms of the prediction is
> 0.94 cm^-1. The g values were not fitted. They are predicted with an rms of 0.62 for 11 doublets.

State the model, the data, the labels, the weights, the zero, the number of starts, and what was predicted rather than fitted. Say
"certified" only with the box and the assignment beside it.
