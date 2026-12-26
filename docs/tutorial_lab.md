# Your own instrument

A laboratory usually has at least one file that no program knows, one correction that is always
applied, and one quantity of its own. This page adds all of them to starkfield in the order in which
they are used: a **reader** (file to table), a **step** (table to table), a **kind** of data (what
the numbers mean for the Hamiltonian) and a **recipe** (which of these to use for a file). Run the
blocks from top to bottom; they write their files into the current folder.

If your files are text with named columns, or come from one of the formats of `starkfield formats`,
you need only the recipe: see the last sections.

## A file that nothing knows

Our example is a home-built torque magnetometer. It records the difference of the susceptibility
along c and along a of a single crystal, chi_c - chi_a, in its own counts. We make such a file, with
a calibration in the header. (The numbers are simulated: Yb3+ with B20 = 400 cm^-1, noise added.)

```python
from pathlib import Path

import numpy as np

from starkfield import Hamiltonian, Ion, PointGroup, free_ion
from starkfield.magnetism import susceptibility

h = Hamiltonian(Ion("Yb3+"), PointGroup("D2d"))
truth = free_ion("Yb3+") | {"B20": 400.0, "B40": -800.0, "B44": -900.0, "B60": -23.0,
                            "B64": -512.0}
T = np.linspace(10.0, 300.0, 15)
chi = susceptibility(h, truth, T)
counts = (chi[:, 2, 2] - chi[:, 0, 0]) * 2.0e6 + 20.0 * np.random.default_rng(1).normal(size=15)
rows = "".join(f"{t:.2f} {c:.1f}\n" for t, c in zip(T, counts))
Path("run7.tq").write_text("TORQUE 1\nemu_per_mol_per_count 5.0e-7\nDATA\n" + rows)
print(Path("run7.tq").read_text()[:80])
```

```text
TORQUE 1
emu_per_mol_per_count 5.0e-7
DATA
10.00 -250800.2
30.71 -80630.3
51.43 
```

## The reader

A reader is a function from a path to a list of `Table`s, registered under a name. It reports what
the file says: columns, units and header. It does not convert or interpret; an empty unit means that
the file states none. Refuse what you do not understand instead of guessing.

```python
from starkfield.readers import Table, read, reader


@reader("our-torque", title="Torque magnetometer of our laboratory", extensions=(".tq",))
def read_torque(path):
    lines = Path(path).read_text().split("\n")
    if lines[0] != "TORQUE 1" or "DATA" not in lines:
        raise ValueError(f"{path}: not a file of version 1 of the torque magnetometer")
    start = lines.index("DATA")
    meta = {key: float(value) for key, value in (line.split() for line in lines[1:start])}
    data = np.array([line.split() for line in lines[start + 1:] if line], float)
    return [Table({"T": data[:, 0], "torque": data[:, 1]}, {"T": "K", "torque": "counts"}, meta)]


table = read("run7.tq")
print(table.format, table.units, table.meta)
```

```text
our-torque {'T': 'K', 'torque': 'counts'} {'emu_per_mol_per_count': 5e-07}
```

## The step

A step takes a table and returns a changed copy, and appends one sentence to `table.notes`, which
ends up in the report. Ours applies the calibration. Check units: a step must refuse a column it was
not made for. The built-in ones (`starkfield.recipe.steps()`) crop, mask, rebin, subtract a
background, convert units and so on. There is no smoothing: it correlates the errors of neighbouring
points, and the error bars of a fit to smoothed data would be too small; use `rebin`.

```python
from starkfield.recipe import step


@step("calibrate_torque")
def calibrate_torque(table, column, emu_per_mol_per_count):
    if table.units[column] != "counts":
        raise ValueError(f"calibrate_torque: {column!r} is not in counts")
    out = Table(dict(table.columns), table.units | {column: "emu/mol"}, table.meta, table.label,
                table.source, table.format, table.text, list(table.notes))
    out.columns[column] = out.columns[column] * emu_per_mol_per_count
    out.notes.append(f"calibrate_torque: {emu_per_mol_per_count:g} emu/mol per count")
    return out
```

## The kind of data

A kind says how the measured quantity follows from the Hamiltonian. It is a subclass of `DataSet`
with a method `physics(model, values)` that returns the calculated values (and, optionally, their
derivatives; `None` means numerical ones). `model.hamiltonian` and `model.scheme` are the
Hamiltonian and its solution at the parameters of the moment. `recipe_columns` states the unit that
each column must have, `recipe_y` which argument is the measured one.

```python
from starkfield.fit.datasets import DataSet, kind


@kind("chi-anisotropy")
class ChiAnisotropy(DataSet):
    """chi_c - chi_a (emu/mol) against temperature (K)."""

    recipe_columns = {"T": "K", "difference": "emu/mol"}
    recipe_y = "difference"

    def __init__(self, T, difference, sigma=None, name="anisotropy"):
        super().__init__(name, difference, sigma, axis=T)

    def physics(self, model, values):
        chi = susceptibility(model.hamiltonian, model.scheme.params, self.axis, k=model.k)
        return chi[:, 2, 2] - chi[:, 0, 0], None
```

## The recipe

The recipe joins the three. `"meta:..."` takes a value from the header of the file, so the
calibration of each run is used. `"ask:NAME"` would ask for a value per file, such as a mass.

```python
from starkfield.recipe import Recipe

recipe = Recipe(
    "chi-anisotropy",
    format="our-torque",
    columns={"T": "T", "difference": "torque"},
    steps=[{"step": "calibrate_torque", "column": "torque",
            "emu_per_mol_per_count": "meta:emu_per_mol_per_count"}],
    match={"extension": ".tq"},
    title="Torque magnetometer: chi_c - chi_a",
)
recipe.save("our_torque.json")
data = recipe.apply("run7.tq")
print("\n".join(data.history))
```

```text
read run7.tq (format our-torque)
calibrate_torque: 5e-07 emu/mol per count
T = column 'T' in K
difference = column 'torque' in emu/mol
no sigma given: it is estimated from the residuals of this data set
```

## The project and the fit

A project file names the data files and their recipes. Here B20 is to be fitted and the other
parameters are held. No sigma is given, so it is estimated from the residuals, and the result says
so.

```python
from starkfield.io import load_problem, save_problem
from starkfield.report import write_report

Path("torque.txt").write_text("""
ion       Yb3+
group     D2d
free_ion  LaF3
[parameters]
B20  free
B40  -800
B44  -900
B60  -23
B64  -512
[data]
torque  run7.tq  our_torque
""")
problem = load_problem("torque.txt")
result = problem.data_fit().fit()
print(f"B20 = {result.values['B20']:.2f} +- {result.errors['B20']:.2f} cm^-1")
save_problem(problem, "torque.json")          # the recipe is now written out in the project
files = write_report(result, problem, "torque_report")
print([p.name for p in files])
```

```text
B20 = 399.90 +- 0.08 cm^-1
['report.html', 'repeat.py', 'parameters.csv', 'data_torque.csv', 'project.json', 'run7.tq']
```

`torque.json` repeats the recipe, so it loads without `our_torque.json`, and it records the sha256
of `run7.tq`: a changed file gives a warning. The reader, the step and the kind are code, so they
must be installed where the project is opened.

## Keeping recipes, and the command line

`Recipe.load("our_torque")` looks beside the project, then in your user folder
(`starkfield recipe list` prints it; set `STARKFIELD_RECIPES` to share a folder), then among the
shipped examples. `match` lets a file find its recipe:

```python
from starkfield.recipe import find

print(Recipe.load("our_torque", project=".").title, find("run7.tq", project="."))
```

```text
Torque magnetometer: chi_c - chi_a ['our_torque']
```

The shipped recipes (`starkfield recipe show NAME` prints what each assumes and asks):

| recipe | for which file | give per file |
|---|---|---|
| `absorption` | absorbance against wavelength | T, medium |
| `emission` | emission spectrum against wavelength | T, medium, upper |
| `peak_list` | observed lines in zero field, one per row | T |
| `zeeman_lines` | observed lines with field and direction | T; direction if no column has it |
| `epr_spectrum` | one field sweep (Bruker, or field and intensity) | T; frequency if not in the file; direction for a crystal |
| `epr_fields` | resonance fields against angle | frequency, T, at_0, at_90 |
| `neutron_cut` | table of Q, E, I, dI | Q_min, Q_max, E_step, T, Ei |
| `nxspe_cut` | NXspe or SPE powder map | Q_min, Q_max, E_step, T; for SPE detectors, Ei |
| `triple_axis` | constant-Q scan (ILL, SPICE, ICE) | T, Q; energy_unit if not in the file |
| `qd_mh` | MultiVu M(H) | mass, molar_mass, ions |
| `qd_mt` | MultiVu M(T) as M/H | mass, molar_mass, ions |
| `qd_inverse_chi` | MultiVu M(T) as 1/chi or chi(T), diamagnetism subtracted | mass, molar_mass, ions, chi0, quantity |
| `qd_hc` | PPMS heat capacity | ions; mass and molar_mass if per sample |

For files that starkfield reads already, no code is needed. To try it, we make a magnetisation file
as a Quantum Design MPMS3 writes it (simulated again: M(H) at 2 K of 12.3 mg with 400 g/mol) and a
project file that will use the recipe made below:

```python
from starkfield.magnetism import powder_magnetization

fields = np.linspace(0.5, 7.0, 14)                                      # tesla
moment = np.array([powder_magnetization(h, truth, 2.0, B) for B in fields])
emu = moment * 5584.94 * 12.3e-3 / 400.0                                # 5584.94 emu/mol per mu_B
emu *= 1 + 0.002 * np.random.default_rng(2).normal(size=14)
rows = "".join(f"2.0,{B * 1e4:.1f},{m:.6e}\n" for B, m in zip(fields, emu))
Path("mh.dat").write_text("[Header]\nBYAPP,MPMS3,1.0\n[Data]\n"
                          "Temperature (K),Magnetic Field (Oe),Moment (emu)\n" + rows)
Path("project.txt").write_text("""
ion       Yb3+
group     D2d
free_ion  LaF3
[parameters]
B20  free
B40  -800
B44  -900
B60  -23
B64  -512
[data]
mh  mh.dat  our_vsm  mass=12.3 molar_mass=400 ions=1
""")
```

Then, on the command line:

```sh
starkfield data mh.dat                                              # columns, units, header
starkfield recipe new mh.dat --kind magnetization --user our_vsm    # a proposed recipe: check it
starkfield data mh.dat --recipe our_vsm --set mass=12.3 --set molar_mass=400 --set ions=1
starkfield recipe show qd_mh --out our_mh.json                      # a shipped recipe, to edit
starkfield report project.txt                                       # fit, and write project_report/
```

`recipe new` proposes a column for each quantity and the step that makes the moment of the sample a
moment per ion; it says what it chose, and what differs from sample to sample (`mass`, `molar_mass`,
`ions`) is left to be given. A line of the `[data]` section is `name file recipe NAME=value ...`;
see `starkfield.io`. The report folder holds a copy of `mh.dat`, so it can be sent as it is:
`repeat.py` in it repeats the fit. The report also lists what was assumed, here among other things
a powder average.

The command line and other programs know your reader, step and kind if they are installed as a
package that names its modules in entry points; importing the package is not needed:

```toml
[project.entry-points."starkfield.readers"]
our_lab = "our_lab.torque"
[project.entry-points."starkfield.steps"]
our_lab = "our_lab.torque"
[project.entry-points."starkfield.datasets"]
our_lab = "our_lab.torque"
```

Test a new reader, step or kind against something known before you trust a fit with it: a file
whose values you can check by eye, and a calculation by another route.
