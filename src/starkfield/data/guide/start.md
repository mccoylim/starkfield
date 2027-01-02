# starkfield: a guide for a language model

starkfield calculates and fits crystal-field levels of open-shell ions (4f, 5f, 3d, 4d, 5d) and what
follows from them: g values, magnetisation, optical, neutron and EPR spectra. You drive it through
the command `starkfield` (or `python -m starkfield`). More: `starkfield guide json` (documents, errors,
exit codes), `starkfield guide files` (the project file), `starkfield guide conventions` (the
Hamiltonian of each convention), `starkfield schema project`.

What has no command (spin Hamiltonians, clock points, relaxation times, echo, hole burning ...):
`starkfield guide python`. No need to read the source: `python -c "help(...)"` names the rest.

A chat app that cannot run commands uses `starkfield mcp FOLDER` (`docs/llm.md`): its tool `run` takes
the words after `starkfield`, without `--json`.

## How to work

1. Use `--json`. One document goes to the standard output; read `claim` before any value.
2. Start a project: `new` (from levels, published parameters or a CIF file) or `template`.
3. `levels` shows what the parameters of a project, or of a result of `fit --json`, give. `fit`
   fits them to levels and data sets.
4. `predict fit.json` gives what a measurement would show, with error bands. `report` writes it all.
5. A question (exit code 3) asks for something that no file states. Ask the person who knows.
   Never pick the answer that makes the error go away.

## What a claim allows you to say

Exit code: 0 result, 1 result with `claim.determined` false (a local fit that was asked for as
local, describes the data, has no crystal-field or free-ion parameter at a bound, holds no
point-charge values and has no set in `sigma_doubted`: 0), 2 error, 3 question. 1 is not a crash: the document is complete, and its
`claim` says what holds.

| `claim.state` | You may say |
|---|---|
| `single` | The parameters with their errors, if `determined` is true. It is the one solution a search found, not a proof. |
| `local` | "A fit gives ..."; other solutions were not looked for. Exit code 1 if the clock or too few data cut the search, or the search cannot vouch for the solution: `state_text` says so. |
| `several` | Quote all of `result.solutions`; the errors hold only around the first. |
| `open` | Only the parameters that have an error. The others are not determined. |
| `unfinished` | No values as results. Give a larger `--max-seconds`. |
| `failed` | Nothing. Check ion, point group and units; after a stop by the clock give a larger `--max-seconds`. |
| `level_fit` | Numbers of a fit that does not ask whether the model describes the levels. |
| `calculated` | "Calculated from these parameters". Not measured, not fitted. |
| `start_values` | As `calculated`, and: these are start values, the fit is still to be run. |
| `estimate` | Signs and orders of magnitude only (point charges; a project of `new --cif` keeps this while its key `point_charges` names parameters). |
| `start` | A project, no result. |
| `read`, `exact` | What a file holds; what group theory or a change of convention gives. |

If `claim.estimates` names parameters, a fit held them at point-charge estimates: its values
depend on those, and no error bar contains their error.

If `claim.sigma_doubted` names a data set, it was given without errors, one size was assumed and
the data do not support that: `determined` is false (exit code 1), and the values themselves may be
wrong by several of their error bars. Do not quote them, also not with a caveat. Give `sigma` and fit
again: `--set SET.sigma=P%`. If nobody knows the errors, start with P = 0.5, then take the P that
brings chi2 of that set to about its number of points, and say that you assumed it.

If `claim.at_bound` names parameters, they ended at a bound: widen it or fix them; without their
errors `determined` is false.

If `claim.misfit` names a data set, the model misses it by more than its errors: say so with every
number. `claim.grade` says what error bars rest on. They never contain the error of the model.

## Which basis

`basis full` (the default), with `free_ion LaF3` or the free-ion parameters of the host, holds all
states. Take it for a fit. `basis multiplet` is one J multiplet without its mixing with the others. Take
it only to use or compare Stevens parameters, and above all not for Ce3+, Sm3+ and Eu3+, where the
next multiplet changes g values and the susceptibility. Parameters differ between the two: quote the basis.

## Conventions

- Energies in cm^-1 unless the file or `--unit` says otherwise (1 meV = 8.065544 cm^-1), field in
  tesla, temperature in kelvin, lengths in angstrom.
- H = sum_kq B^k_q C^k_q with C^k_q = sqrt(4 pi/(2k+1)) Y_kq (Racah normalisation, Condon-Shortley
  phases), summed over the open-shell electrons, and B^k_{-q} = (-1)^q conj(B^k_q). Only q >= 0 is
  written: `B44` is the real part, `B44i` the imaginary part. B20 = 2 A20<r^2>.
- z is the main axis of the site; x lies on a two-fold axis or in a mirror plane, except for D3 in the
  default setting (two-fold axis along y). `axes` of `levels --json` says it for the group at hand.
- Zeeman term mu_B B.(k L + g_s S).

## The five most likely mistakes

1. Reading `params` without `claim`: a failed fit also has numbers.
2. Parameters of another convention (Stevens B_n^m, A_n^m<r^n>, Carnall): say `convention` in the
   file or use `convert`. Papers that write "Wybourne" mean two different things.
3. Units: meV taken as cm^-1, gauss as tesla. State the unit in the file; do not convert by hand.
4. Axes: parameters hold in the axes of the site. Where the group does not fix x (S4, C4, C3 ...),
   B44 and B44i depend on that choice; `result.equivalents` lists sets that give the same values.
5. Quoting start values or point charges as results.

## Further mistakes

- The order of hyperfine levels depends on the sign of A; energies alone often do not fix it.
- A level fit compares energies and knows no selection rules: a measurement (neutrons, light) may
  not reach every level. Write `-` for a level not seen; `spectrum` shows which lines are weak.
- Errors of single parameters are usually correlated (`result.correlations`, in the order of
  `result.free`): do not combine them as if independent.
- For the error of anything calculated from a fit, use `predict fit.json`: do not draw parameters
  at random yourself.
- Effective moment in cgs: mu_eff = sqrt(8 chi T) mu_B, chi in emu per mole of the ion, T in K
  (`predict --quantity chiT` gives chi T).
- Peak positions are not read off a measured spectrum without a model: `data` reads the file,
  `fit` fits the crystal field to the whole spectrum or to level energies that you give. Without a
  model, fit the peaks yourself. g from EPR line positions: `guide python`.
- g values and rotation patterns are data sets too: kinds `g-values`, `resonance-fields`, `lines`,
  `epr-spectrum`, and `spin-tensors` for measured g, A, Q tensors. `levels --json` gives the
  principal g of every doublet with its axes.

## Commands

Each line runs as written, in this order, in an empty folder. `-` instead of a project file reads
it from the standard input.

```sh
starkfield template --out yb.txt
starkfield template --json
starkfield new --ion Yb3+ --group D2d --unit cm^-1 --levels "2F7/2: 0 231 396 491" -o new.json --json
starkfield levels yb.txt --json
starkfield fit yb.txt --starts 4 --json --out fit.json
starkfield levels fit.json --json
starkfield predict fit.json --quantity magnetization --T 2 --B 0:7:1 --json
starkfield report yb.txt --starts 4 --out report --json
starkfield spectrum yb.txt --range 0 80 --fwhm 2 --temperature 10 --json
starkfield symmetry D2d --J 7/2 5/2 --json
starkfield convert A20=50 A44=-900 --from ar --json
starkfield convert --result fit.json --to carnall --unit-to meV --json
starkfield charges toy.cif --n 6 --json
starkfield new --cif toy.cif --site Yb1 -o from_cif.json --json
starkfield data mh.csv --json
starkfield data mh.csv --recipe vsm.json --json
starkfield recipe list --json
starkfield recipe show qd_mh
starkfield recipe new mh.csv --kind magnetization --out mine.json
starkfield formats --json
starkfield schema result
starkfield cite --json
starkfield guide json
starkfield guide conventions
```

`starkfield gui` opens a window and is for a person.

The files of these lines. `toy.cif` (a made-up octahedron):

```text file=toy.cif
data_toy
_cell_length_a 10
_cell_length_b 10
_cell_length_c 10
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
_symmetry_equiv_pos_as_xyz
x,y,z
loop_
_atom_type_symbol
_atom_type_oxidation_number
Yb3+ 3
O2- -2
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Yb1 Yb3+ 0 0 0
O1 O2- 0.22 0 0
O2 O2- -0.22 0 0
O3 O2- 0 0.22 0
O4 O2- 0 -0.22 0
O5 O2- 0 0 0.23
O6 O2- 0 0 -0.23
```

`mh.csv`:

```text file=mh.csv
B (T),T (K),M (mu_B)
1,2,0.62
2,2,1.07
3,2,1.36
4,2,1.53
```

`vsm.json` (a recipe: which column is what):

```text file=vsm.json
{"recipe": 1, "kind": "magnetization", "columns": {"B": "B", "M": "M", "T": "T"}}
```
