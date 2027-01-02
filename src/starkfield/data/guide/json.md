# Documents, errors and exit codes of `--json`

The standard output holds one JSON document and nothing else. Progress and warnings go to the
standard error; warnings are also in the document. Without `--json` the program prints text and
exits with 0, 1 (error or question) or 2 (wrong use).

## What every document with a result starts with

`format` (name) and `version` (number of that format), `starkfield`, `claim`, `warnings` (list of
sentences), `notes` (list of sentences), then the keys of the command, and `made_with` (the line
that asks for the citation). `claim` holds `state`, `state_text`, `determined` (true, false or
null: nothing was fitted to data or the fit does not judge its model), `misfit` ({data set: factor}),
`grade`, `at_bound` (free parameters that ended at a bound), `estimates` (parameters that a fit
held at point-charge estimates), `local_because` (of the state `local`: `one`, `de`,
`annealing`, `basinhopping`, `time`, `few` or `doubt`; else null) and `sigma_doubted` (data sets
without errors for which the one sigma assumed for them is in doubt: `determined` is then false,
the exit code 1, and the values are not to be quoted). Read it before the values. With
`--out FILE` the document is in the file and the standard output holds `starkfield-written`: `of`,
`claim`, `warnings`, `notes`, `files`.

## Keys of each command

| Command | `format` | Keys |
|---|---|---|
| `levels` | `starkfield-levels` | `ion`, `basis`, `group`, `setting`, `axes` (where x, y, z lie), `field`, `unit`, `zero`, `params`, `params_unit`, `convention`, `levels` (each: `level`, `energy`, `degeneracy`, `irrep`, `multiplet`, `composition`, and of a doublet in zero field `g`) |
| `fit` | `starkfield-result` | `problem` (a project file), `assumed`, `fitted_by`, `levels` (`offset`, `rms`, `sigma`), `units`, `definitions`, `possible_causes`, `result` (`params`, `free`, `values`, `errors`, `chi2`, `dof`, `solutions`, `table` ...; all in `starkfield schema result`) |
| `predict` | `starkfield-prediction` | `level` (of the band), `state`, `solutions`, `quantities` (each: `quantity`, `axis_name`, `axis_unit`, `axis`, `columns`, `unit`, `curves` per solution), `files` |
| `report` | `starkfield-report` | `files` |
| `new` | `starkfield-new` | `file`, `problem` |
| `spectrum` | `starkfield-spectrum` | `kind`, `temperature`, `note`, `x`, `y`, `x_label`, `y_label` |
| `charges` | `starkfield-charges` | `ion`, `site`, `site_symmetry`, `ligand_symmetry`, `axes`, `unit`, `convention`, `radial_integrals`, `params`, `ligands` (each: `label`, `charge`, `distance`, `vector`) |
| `symmetry` | `starkfield-symmetry` | `group`, `hermann_mauguin`, `order`, `free`, `ties`, `levels` |
| `convert` | `starkfield-conversion` | `convention`, `unit`, `params`; with `--result` also `errors`, `scaled_errors`, `other_solutions` (each: `params`, `chi2`), and the claim, warnings and notes of the fit |
| `data --recipe` | `starkfield-data` | `file`, `kind`, `points`, `sigma_given`, `history`, `assumed`, `advice`, `rows` |
| `data` | in `document` | `file`, `format` (the reader, as before 1.7), `recipes`, `tables` (each: `label`, `rows`, `units`, `columns`, `text`, `meta`, `notes`) |
| `cite` | `starkfield-cite` | `bibtex` |
| `guide` | `starkfield-guide` | `topic`, `topics`, `text` |

`levels` also takes the file that `fit --json --out` wrote: the levels of the fitted parameters,
with the `claim`, warnings and notes of that fit.

`g` of a doublet: `principal` (three of `value`, `axis`: |g| and its direction in the frame of the
crystal field) and, where two are equal, `parallel`, `perpendicular`, `parallel_axis` (null: all
three equal). Of equal values any axes in their plane serve.

A number that does not exist is null.

These have no `claim` and keep the form they had before: `formats` (an array), `recipe list` (an
object by name: `kind`, `title`, `asks`, `optional`; broken files under `.broken`), `recipe show` and `recipe new` (the recipe
itself, `"recipe": 1`), `template` (a project file), `schema` (a JSON Schema).

## Errors and questions

```
{"format": "starkfield-error", "version": 1,
 "error": {"kind": "...", "message": "...", "where": "...", "options": []}}
```

| `kind` | Meaning | Exit code |
|---|---|---|
| `usage` | arguments that cannot be used as given | 2 |
| `file` | a file is missing, exists already or cannot be written | 2 |
| `data` | the content of an input is wrong; the message says what | 2 |
| `fit` | the calculation of the fit failed | 2 |
| `internal` | a fault of the program (traceback on the standard error) | 2 |
| `question` | an input that nothing states is needed | 3 |

`options` of a question: `{"name", "answer", "means", "give"}` each. `answer` is null where a
value has to be typed (`VALUE` in `give`). `give` says how: a flag or `--set NAME=ANSWER`, also
for the unit of a column (`units.COLUMN`) and an option of a step (`diamagnetic.field`). The
message says what each answer does to the numbers. Only the person who made the measurement
knows what points 0 +- 0 are or in which unit an instrument writes.

Exit code 0: a result. 1: a result whose `claim.determined` is false, except a local fit that was
asked for as local (`local_because` is not `time`, `few` or `doubt`: one start,
as with `--method lm` or `--starts 1`), describes the data, has no crystal-field or free-ion parameter
at a bound, holds no point-charge values and has no set in `sigma_doubted`.
3 also: `recipe new` wrote a recipe that still has "?" for a column (with `--out` the names are in
`to_choose`, and `notes` say why): choose them in the file. If the reader of the standard output
closes the pipe early, the code is 2 (without `--json` 1) and nothing is said.
