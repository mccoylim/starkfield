# The project (problem) file

One ion on one site, as plain text or as JSON (`starkfield schema project`). `-` instead of a file
name reads it from the standard input; names of data files then start at the current folder.

```text
ion       Yb3+
group     D2d            # point group of the site
unit      cm^-1          # of every energy in the file: cm^-1, meV, K, GHz, THz
free_ion  LaF3           # a published set of free-ion parameters, or give zeta, F2 ... below

[parameters]             # name value | name value free | name free | name = 0.5 other
B20  400  free
B40  -800 free -2000 0   # start value and bounds

[levels]                 # multiplet: energies; "-" not observed; 17.2+-0.5; 17.2@E1/2
2F7/2: 0 231.3 395.7 491.4

[data]                   # name, file, recipe, NAME=value that the recipe asks for
mh    powder.dat  qd_mh  mass=12.3  molar_mass=380.2  ions=1
```

Without `free` and without a crystal-field value, every parameter that the group allows is free.
`convention` says in what convention the parameters are written (`starkfield`, `carnall`, `ar`,
`stevens`), default `starkfield`.

`point_charges` names the parameters that still have the point-charge estimates of `new --cif`.
While it does, everything calculated from the file is labelled an estimate, and a fit that holds
such a value says so and is not `determined`. A fit does not change
the file; remove a name (or the line) when you type a published or fitted value in its place.
In JSON such a project has `"version": 3` (1.6 does not read it), one with `data` 2, else 1.
A `g` of a level is `[g1, g2, g3]` or `{"z": 2.0}` (with `g_sigma`), not a single number.

## Data files and recipes

`starkfield data FILE` shows what is read: columns, units, header. A recipe (`starkfield recipe
list`, `recipe new FILE --kind KIND`) says which column is what. `starkfield data FILE --recipe R`
applies it without a fit. Values that a recipe asks for, and answers to questions, are given

- after the recipe in the `[data]` line: `zeros=counted`,
- in JSON under `"set"` of the entry,
- with `--set`: `data FILE --recipe R --set zeros=counted`, or for a project
  `fit project.txt --set mh.zeros=counted` (`mh`: the name of the data set).

Also given this way: the unit of a column (`units.COLUMN=T`), an option of a step of the recipe
(`diamagnetic.field=1000`) and which table of a file that holds several (`part=NAME`).

The errors of a data set are a column `sigma`, or one number in the unit of the data (`sigma=0.01`), or,
for a susceptibility, a magnetisation, a heat capacity and g values, a percentage of each value
(`sigma=0.5%`): of the final value, after the steps of the recipe, and a value below 1 % of the
largest gets the error of one at 1 %. Without them one size is estimated per set. Give what the person who measured states;
do not make one up.

A file with several curves (an angle sweep, a temperature series) is a question for the kinds that
take one curve: `curve=45` takes the curve at that value, `curve=together` reads all rows as one,
`ignore=COLUMN` says that the column does not matter. Where it is not clear, all rows are read as
one curve and the warning "several curves?" says so: ask the person who measured before you use
the result.

A question names everything that the file leaves open, as far as one call can see it: answer all
of it in the next call. Options of one name, and options that stand for each other, are
alternatives: give one of `curve` / `ignore`, and one of `--n` / `--rmax` of `charges`.
