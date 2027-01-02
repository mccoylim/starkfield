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

Neutron files write a pixel that counted nothing as 0 with error 0, and some write a pixel that was
not measured in the same way. The numbers do not say which is which, so `rebin` and the other
steps that average or subtract stop and ask when a file holds such points (cells that no scattering
or no detector reaches are left out by themselves). Answer `zeros=counted`, `zeros=missing` or, for
the detectors of NXspe, SPE and Mantid files, `zeros=detectors` (detectors that are zero at every
energy are not measured, the other zeros were counted), and `background_zeros=` for a background
file. Give it to the step, with `--set zeros=counted` to `starkfield data --recipe`, on the data
line of a text project, or as `"zeros": "counted"` under `options` of the recipe (in a `.json`
project, of the recipe inside `data`). A wrong answer makes weak regions too low or too high.

Name the errors: give `sigma` in the columns of the recipe and of `subtract`. Without it starkfield
knows them only by a name such as `err`, `error`, `sigma` or `dI`, and asks nothing where no column
is called so. Call |Q| `Q` or name it as `_Q`: under another name the cells that no scattering
reaches are not left out, and `zeros=counted` counts them.

A spectrum, a curve M(H) and a scan over temperature are one curve each. A file that clearly holds several (an EPR
sweep at each of 37 angles, spectra at five temperatures) is not read as one: starkfield names the column
that tells the curves apart and its values. `curve=45` takes the curve at that value, in the same places as
`zeros=` above, `curve=together` reads all rows, for repeats of one measurement, and `ignore=COLUMN` leaves out a
column that says nothing about the sample (direction, range, status code). If it is not clear (loops one after
the other, a temperature that differs by little or rises slowly), all rows are read as one curve and a note
that begins with "several curves?" says which column differs: answer it with `curve=` too. Look at
the plot of the data before a fit, since the column cannot always tell:

- not seen: a map written with the angle running fastest (the field is the slow axis), curves whose ranges of x do not
  overlap, and steps of a few last digits between loops;
- a further sweep that begins above the end of the one before it, or up and down sweeps of different ranges, can be
  taken together with its neighbour by `curve=45`. A warning then says which values the rows hold; if
  the gap in x is as small as its steps there is none, so compare the number of rows in the history;
- a missing value where one loop ends and the next begins gives `curve=45` one row too many;
- a file name, a gain or a range code for each scan is asked about: answer `ignore=COLUMN`;
- a temperature that settles or a pressure that drifts during good loops gives the warning: answer `curve=together`.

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
so: one size for all points of a set. Where the noise of your instrument is a part of each value, say
so, as a column or as `sigma=0.5%` (susceptibility, magnetisation, heat capacity and g values). The
percentage is taken of the final values, after the steps of the recipe, and a value below 1 % of the
largest gets the error of one at 1 %; a column of errors goes through the steps. For a
bulk quantity that spans decades the fit warns if this would move a parameter far.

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

## What the program notices by itself

Before a fit, `starkfield fit` prints `check the input:` where data look wrong for the ion: more
moment than the ion can carry, a field or an energy beyond the usual instruments, a level below the
ground level, a multiplet whose given levels average far from where the free ion has it, a signal cut
off at the top, and these:

- columns of M and B that look exchanged: the values read as the moment rise in even steps (in one
  sweep, or in up to three) and those read as the field do not, or the moment per tesla grows with the
  field, or the moment is above what the ion can carry. Two of these signs are needed, and a field
  column that was set is never asked about;
- more moment than the Curie law allows in fields this small (kOe, mT or Oe declared as T), or a
  low-field slope 4 times above or below the susceptibility of another set at that temperature (not
  against a chi taken at a field at which the ion saturates there);
- chi T of a powder between 150 and 350 K that a crystal field of up to 1500 cm^-1 does not give this
  ion (limits from random fields, which rare fields pass), with the ions that would have it. Where
  chi T still changes at the top, and always for Gd3+, exchange between the ions is asked first;
- an optical axis or a line list with no line of the ion to another multiplet in the unit declared,
  and one with the numbers read as nm, angstrom, cm^-1, eV, meV, THz or GHz (not where the file
  states its unit; units other than nm only above 2000 cm^-1, below which lines inside one multiplet
  can lie; no reading above 45000 cm^-1). Where no start is stated, the question adds that the lines
  may start from an excited multiplet or need two photons. A line counts as one of the ion up to
  1000 cm^-1 from a transition of the free ion on the side to which the splitting of the ground level
  takes it (above in absorption, below in emission), and 400 cm^-1 plus 3 kT on the other side (plus
  1000 cm^-1 where a line is assigned, since it may start from any level). What these reaches exceed
  400 cm^-1 by is for a single line and a narrow axis; it shrinks by the width of an axis, or by
  200 cm^-1 for each further line of a list, since data that cover the split levels need no such room.

These are questions. Nothing is changed. Right data are sometimes asked about too: a chi T under
strong exchange, and line lists from two-photon or excited-state absorption with no start stated.

`--explain` adds a search after a misfit. It puts one known mistake at a time right and fits again:
units of the field, of chi and of energies (taken from the unit that you declared), exchanged columns
of M and B (from more starts, with the errors of that set estimated anew), the size of a set (mass,
molar mass, ions per formula unit), and, with susceptibility or magnetisation data, up to four other
rare-earth ions that the high-temperature chi T and the largest moment allow, each with its crystal
field fitted freely. Another ion is named only if that field splits its ground multiplet by at most
1500 cm^-1 with no parameter at its bound, and the sentence states the splitting: a wholly free field
can bend a wrong ion to the data. Exchanged columns are tried first where the question before the fit
asked about them, and else after the sizes, in what time is left. The misfit "goes away" with a change only if no
set is missed then. If no change does that, one can be named as removing most of the misfit, not all:
for each set that it changes and that was missed, it takes away at least 90 % of chi2 above the number
of data (for an estimated sigma, of the squared residual), and no other set gets worse by more than
10 %. A set is then still missed: something else may be wrong, the model may not be complete, or the
search with this change may not have found the best values. A size of more than 10 times, or below a
tenth, is not named in this way unless it is within 10 % of a factor that a unit or an amount gives
(2, 1000, 4 pi, emu/mol against mu_B, SI against CGS): no one could use such a number. Where the data
do not decide between several (chi2 within 25), all of them are named as "either ... or ...". A size
that the data fix to worse than 5 % is given as "about N times", with the range that fits. The search
takes up to 120 s (`--max-seconds`, also with a method that takes no time limit) and lists what it
left untried if that was not enough. "No single mistake that was tried explains the misfit" is no
all-clear: it may come from two mistakes at once or from one that is not tried. Without a misfit no
search is made: only errors far too large for the scatter and the nm question (from 600 cm^-1) are
looked at. A fit that the time limit stopped has to be finished first.

Neither sees a small impurity, exchange between the ions, two sites, an offset common to all
energies, a wrong point group, axis or temperature, or a powder taken for a crystal, and they can
miss a wrong ion and exchanged columns of M and B (the table below). A fit without a misfit can
still rest on a wrong unit or ion.

How often it helps, on 182 simulated cases with one mistake each (Tb, Dy, Ho, Tm, Pr, Ce and Sm;
M(H) at 2 K and chi(T), all crystal-field parameters free; 91 powders, 91 crystals along z; the
thresholds were not set on these cases; fits limited to 600 s, the search to 120 s, six to eight cases
at a time, one core each, on a 32-core workstation):

| mistake | cases | named | among several | most of it: right | in part | wrong size | nothing said | no misfit |
|---|---|---|---|---|---|---|---|---|
| field in kOe, or mT | 28 | 16 | 8 | 0 | 0 | 0 | 1 | 3 |
| size of one set (x2, x1.15, SI, 4 pi) | 70 | 55 | 0 | 0 | 0 | 0 | 0 | 15 |
| size of both sets (x2, x1.15) | 28 | 15 | 0 | 0 | 7 | 2 | 1 | 3 |
| wrong ion | 28 | 14 | 7 | 3 | 0 | 0 | 1 | 3 |
| M and B exchanged | 14 | 9 | 1 | 0 | 0 | 0 | 0 | 4 |
| 5 % of another ion | 14 | 0 | 0 | 8 | 0 | 0 | 5 | 1 |

"Named": the misfit goes away with the right mistake, stated alone. "Among several": the right one
is one of an "either ... or"; in 4 of the cases with a field in mT, exchanged columns stood beside
it, which was not the mistake. "Most of it" is the sentence that one change removes most of the
misfit, not all. "In part" is a factor shared by both sets that was reported for one of them, and
"wrong size" a factor 2 reported as another number. In the wrong-ion row the right ion was named by a
trial in 19 cases and by the older question about chi T in 2; the 3 of "most of it" are Sm data, and
Sm is not among the ions that are tried: the sentence gives a size and names another ion among the
possible causes.

Before the fit, the question about the columns was asked for 11 of the 14 exchanged cases (13 of 14
asked or named), and the question from chi T listed the right ion for 18 of the 28 wrong-ion cases.
An ion was also asked about on 20 cases with the right ion, where the size is wrong or an impurity
is present; the questions name these causes too.

The powders are slow: 25 of the 91 fits ran into the 600 s limit and 17 searches into the 120 s,
15 of them leaving mistakes untried, mostly another ion and exchanged columns, which are tried after
the sizes. A longer `--max-seconds` helps there. All fits of the crystals finished within their
limit, and all searches.

Levels and optical spectra behave differently (84 more cases, Yb, Pr and Tm). Level energies in meV
or kelvin declared as cm^-1 were all asked about before the fit (12 of 12), and the 8 that missed
the model were named with the right unit. An optical spectrum in a wrong unit (36 cases, air against
vacuum among them) mostly gives no misfit, because its lines can be fitted as other lines: in 28
cases nothing was tried, in 5 the right unit was named (alone or as one of two) and in 3 nothing that
was tried explained the misfit.
