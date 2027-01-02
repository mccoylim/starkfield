# Changelog

## 1.7.0 - 2027-01-02

### Added

- **For programs and language models.** `starkfield guide` (and `guide python`, `json`, `files`, `conventions`) explains how to work
  with the program and what each result allows one to say. With `--json` every command that gives a result writes one document; its
  key `claim` comes before the values and says whether a fit is determined, which data the model misses, and which parameters ended
  at a bound or were held at point-charge estimates. Errors and questions are documents too; a question lists its answers and how to
  give them. `starkfield schema project|recipe|result` gives JSON Schemas. `-` reads a project from the standard input.
- **`starkfield mcp FOLDER`** (`pip install "starkfield[mcp]"`, Python 3.11), a connector for chat apps that cannot run commands: an MCP
  server with the tools `guide`, `schema`, `files` and `run`. It reads only below FOLDER (and Python, the installed packages and the
  user folder of recipes), writes only with `--write`, and opens no network connection. See `docs/llm.md`.
- `--set` for `fit`, `report` and `recipe new`, also for the unit of a column (`units.COLUMN=`), an option of a step and the table of a
  file (`part=`); `convert --result`; `charges --charge` and `--rk`; `new --levels` with `--basis`; g values with their axes.
- `sigma` as a percentage of each value (`sigma=0.5%`) for a susceptibility, a magnetisation, a heat capacity and g values: in a
  recipe, a `[data]` line, `--set` and JSON.
  It is a part of the final value, after all steps (with a warning after `subtract`, `baseline`, `average_repeats` or
  `rebin`), and a value below 1 % of the largest gets the error of one at 1 %.
- **A warning where one assumed size of the errors decides a result.** A susceptibility, magnetisation or heat capacity without
  errors gets one sigma for all points; noise that is proportional to the value then gives wrong parameters with small error bars.
  The fit now says what the parameters would be with errors proportional to the value, where one moves by more than 2 error bars
  and the residuals do not speak for one size. The fit is then not "determined" (`sigma_doubted` in the claim and the result;
  exit code 1 under `--json`), and neither is one whose estimated sigma is more than 3 times the scatter from point to point.
  Curves of fewer than about 10 points without errors are more often left undetermined by this. No number of a fit changes.
  `docs/data_fit_checks.md` has the simulations.
- `levels` also takes a result of `fit --json` (levels of the fitted values, with the claim of that fit) and says the basis, the
  form of the parameters and where x, y, z lie (JSON: `basis`, `setting`, `axes`).
- The older warning of a scatter that grows with the signal is left out for a set that has the new one, and names `sigma=0.5%`.
  The text of `levels` and `convert` from a result file says a misfit factor below 1.05 as "slightly" and does not repeat the
  claim among the warnings.
- For a cubic group `levels` says that x, y and z lie along the cubic axes (not "z the main axis").
- The guide shows Stevens parameters from Python and g values from EPR line positions at several angles.

### Changed

- **Exit codes with `--json`:** an error is 2 (it was 1), a question 3, and a fit whose values are not determined 1 (it was 0). Without
  `--json` nothing changes.
- **A project of `new --cif` is called an estimate** until its point-charge values are fitted or replaced (key `point_charges`). Such a
  project file has version 3, which 1.6 and older refuse to read. Without that key files are as before.
- A level of a project with one number as `g` is refused when the file is read, not only by the fit: give `[g1, g2, g3]` or
  `{"z": 2.0}`.
- EPR spectra with narrow gaussian lines are faster, because each line is calculated only near its centre: a powder spectrum of Yb3+
  within a fit took 0.45 instead of 1.14 s, one of Er3+ 0.85 instead of 1.14 s (3 mT wide, 2048 fields, one core). With hyperfine
  structure the search for the lines takes most of the time and little is gained. Values change by rounding.
- The warning "check the power of ten" says when it judges a start value, and no longer judges derivatives (strain couplings).
  A free parameter without a value is answered with what to do.

### Fixed

- `fit --certify` and `--method stages` of a project that marks nothing as free: all parameters that the group allows are free, as
  for `fit` without them; they were refused.
- `starkfield levels FILE --json > out.json` no longer warns that the new, still empty `out.json` is not a readable recipe.
- The manual and `docs/conventions.md` name D3 as the exception among the default axes: its two-fold axis is y, not x. The
  program always used y.
- The text of an open fit, or of one with several solutions, says when the time limit ended its search; before, only a warning did.
- The memory of error bands, and of fits of data in a field, no longer grows with every set of parameters until the garbage collector
  runs: bands of Dy3+ in the whole basis took more than 2 GB, now about 0.5 GB.

## 1.6.2 - 2027-01-01

### Fixed

- **A wrong result without a warning: a map was fitted as one curve.** An angle sweep in one Bruker file (a second axis with 37
  values) went into the fit as one powder spectrum. The kinds that take one curve now refuse a table of which the reader knows the
  second axis, or whose x column starts again while another column differs clearly (by more than 5 %; an angle, a wavelength or a
  word: at all), with the axis, its number of values and range. `curve=VALUE` takes one of them, `curve=together` reads all rows,
  `ignore=COLUMN` leaves the column out. Where it is not clear (loops one after the other, small differences, slow changes) the rows
  are read as one curve with a warning, "several curves?", and so is a curve whose rows hold other values too.
  `docs/tutorial_lab.md` lists what is not seen. Arrays given to a data set in Python are not checked.
- **`max_seconds` (`--max-seconds`) is kept for a slow EPR powder.** Nothing is calculated again at a point already calculated, and
  error bars that do not fit into the limit are left out, with the time they take. A warning says so if one evaluation alone is longer
  than the limit. The memory of a powder spectrum no longer grows with fields times lines. A fit that reached a minimum without the
  time for its error bars has the new state `unfinished` (not `failed`) and names a limit that gives them. The time for the error
  bars is kept free of the search where they take at most half of the limit, and they are begun where they would end at most a tenth
  of the limit past it. **A limit is now kept, so a fit that overran it in 1.6.1 (98 s at a limit of 45 s) can now end without error
  bars, as `unfinished` or `failed`.**
- An Excel workbook of the new format is read whatever its name, also as `.xls`. An old `.xls` is refused with what to do.
- After a crop to a window where every point is 0 +- 0, errors named after their column (`dI` of `I`) are still seen, and the question
  is asked. `Std. Dev.`, `Error bar` and `Standard deviation` are matched beside a column.
- The question about points 0 +- 0 is broken into lines.
- **Example 18 and part 3 of the memory tutorial used a crystal field with the wrong ground doublet for 167Er in CaWO4** (set D of
  Gualtieri and de Lhery, fitted to 4F levels only). Every value labelled "Gualtieri" there was wrong, among them g_n = -21.6 across c.
  Fits to Wortman's levels of 4I15/2 and 4I13/2 replace it. They do not fix g_n: -17 to -4.5 across c (95 % range). Azimuths of the
  crystal-field rows count from the x axis of each field, not from a.
- The same field had given two statements of the manual on 167Er in CaWO4: with an antishielding of -80 Q_zz becomes negative (it
  said positive), and the field terms that the tensors miss are 0.1 to 0.5 MHz at 10 mT and 0.4 to 8 MHz at 0.1 T (it said 0.1 to 0.6
  and 1 to 9 MHz).

## 1.6.1 - 2027-01-01

### Fixed

- **Wrong numbers without a warning, in all published versions (1.3.0 to 1.6.0): averages of data with points without counts.** The
  steps `rebin`, `average_repeats` (so also the recipes `nxspe_cut` and `neutron_cut`), `subtract` and `baseline` left out every point
  with an error of 0. A detector pixel that counted nothing is written as 0 +- 0, so the means of weak regions came out too high, up to
  8.6 times in a published file; strong peaks were right. Apply the recipe to such files again and repeat the fits made from them.
- **These steps now ask what the points 0 +- 0 are**, wherever the data they use are 0 with an error of 0 (the errors by the column that
  the recipe names, else by any column whose name says so, as `err`, `sigma` or `dI`), since some files write what was not measured in the same way: `zeros=counted`, `zeros=missing` or, for the detectors of NXspe, SPE and Mantid files, `zeros=detectors` (detectors that are
  0 +- 0 at every energy are missing, the other zeros were counted), and `background_zeros=` for a background file. `shift` and
  `diamagnetic` ask too for a column with errors. Give the answer to the step, with `--set zeros=...` to `starkfield data --recipe`, on
  the data line of a text project, or as `"zeros": "..."` under `options` of a recipe, also of the one inside a project saved by 1.6.0.
- Points 0 +- 0 where no scattering reaches at the given Ei or Ef, and Mantid bins that no detector covers, are left out without the
  question; the first if |Q| is the column `_Q` of the recipe or is called `Q`, else the question says that it is not known. Points 0 +- 0 of DAVE .grp files, and of Mantid files in empty spectra or in bins that the file lists as masked, are no
  longer turned into missing values on reading.
- The summary no longer says "no Ei" for intensities that the file has already multiplied by k_i/k_f.
- Excel: a sheet that cannot be read no longer stops the whole workbook. It is named with the reason, and the other sheets are read. A
  formula without a stored value now stops only its own sheet. A part given by a number that counts over such a sheet is refused; give the name of the
  table.
- The message for a file without usable rows names the empty columns, and says when a MultiVu file holds only AC susceptibility.
- Where a recipe asks for the mass or molar mass, the message shows what the MultiVu header states. It is never used by itself.

### Added

- A question before a fit when chi T of a powder falls on warming further than a crystal field takes it, as with a sample holder left in.
- A warning for a crystal-field parameter far larger than any published one, as from a misprinted power of ten.
- `starkfield fit` and `starkfield report` say on stderr that a long fit is still running, how far it is and how to limit it. A joint
  powder fit of magnetisation and susceptibility can take over half an hour, most of it in the search for other solutions.

## 1.6.0 - 2026-12-31

### Added

- `starkfield.grade`: a calculated number with its unit, the factor within which it is expected to hold and the input that sets this
  factor. From a factor of 3 on only the range is printed.
- `starkfield.relaxation`: spin-lattice relaxation of a crystal-field level scheme from one strain coupling and one phonon bath. `t1`
  gives the time with the share of the direct, Orbach and Raman processes, `least` what the rotation of the surroundings alone
  gives without any coupling parameter, and `fit_rates` fits measured rates with limits for the processes that the data do not show.
  `SpinLattice.from_hyperfine` takes the nuclear spin of an isotope along, for the T1 between hyperfine states.
- `starkfield.dopants`: what the other paramagnetic ions do, for anisotropic g tensors, any field direction and several groups of ions:
  `instantaneous_diffusion` (exact for the static dipole coupling), `flip_flop_rate` (to a factor 30), and `spectral_diffusion`
  (width to a factor 15) with the two- and three-pulse echo and the phase memory time that follow.
- `coherence.nuclear_echo` takes `pulses=n`: n ideal pi pulses (CPMG) for a frozen ion.
- `starkfield.clock_echo`: the echo of an ion that is not frozen, at a clock transition or in a zero-field singlet, with the levels of
  the ion in every cluster of nuclei. Its time is always an estimate, and nothing is fitted after the first failure of the expansion.
- Tutorial `docs/tutorial_rates.md` with `examples/20_rates.py`: relaxation and diffusion rates of Er3+:CaWO4, each with its grade.
- `starkfield.holes`: an inhomogeneous line of finite width (`line=`), and burning through a crystal that absorbs the light (`depth=`):
  populations along the crystal, optical depth before and after, transmitted light, and an estimate of the numerical error.
- `starkfield.memory.comb` reads spacing, depth, background and finesse of a comb from an absorption spectrum, and the efficiency of
  the first echo from the spectrum itself.
- `memory.afc_efficiency(direction="cavity", R2=)`: a comb in a one-sided cavity whose input mirror is matched to the crystal.

### Changed

- `holes.burn` with `lifetime`: excited ions stay excited from one step to the next; 1.5.0 let all of them decay after every step.
  Results differ where steps follow each other within a few lifetimes. A wait of 20 lifetimes (0 photons) between the steps gives
  the old ones.
- `coherence.nuclear_echo`: the second order of a frozen ion holds the term of its spin Hamiltonian that is quadratic in the field
  (`H2`). 1.5.0 left it out, which was wrong for such ions beside near light nuclei; ions without this term are unchanged.

## 1.5.0 - 2026-12-31

### Added

- `starkfield.nuclei`: the nuclei around the ion. `host_nuclei` lists them from a CIF file with abundance and occupancy,
  `coupling` gives the dipole tensor, `EchoModulation` the splittings and the two- and three-pulse modulation of an echo
  (frozen ion), and `with_nuclei` puts the ion and a few nuclei into one matrix. It warns where the frozen ion does not hold,
  for delays that are too long for it, and for the nuclei of magnetic host ions.
- `starkfield.coherence`: `nuclear_echo`, the two-pulse echo of a frozen ion with the nuclei of its host (cluster-correlation
  expansion with the second order of the coupling to the ion). `t2()` gives an upper limit of T2 from these nuclei alone, an
  estimate where quadrupole tensors are missing, or says why neither. Times at which the expansion fails are marked.
- `starkfield.holes`: every hole and antihole of a burn frequency between two hyperfine manifolds, and the populations and the
  spectrum after a sequence of burning steps (rate equations, inhomogeneous line much broader than the splittings).
- `docs/tutorial_surroundings.md` and `examples/19_surroundings.py`: from the crystal structure of CaWO4 to the T2 limit that
  183W sets to Er3+, and on to a hole pattern and a comb.
- `starkfield.memory`: optical depth, efficiency and best finesse of an atomic frequency comb, Purcell factor and shortened
  lifetime, cooperativity, each with its source and range.
- `export.to_qutip` hands a spin system to QuTiP (`pip install "starkfield[qutip]"`), and `export.write_easyspin` writes a spin
  Hamiltonian for EasySpin 6. The file names what EasySpin cannot hold, with limits for the error of the levels.
- `cif.Crystal.site_rotations`: the Cartesian rotations of the site group of one atom.
- The isotope table holds all natural isotopes with nuclear spin from hydrogen to uranium.
- Files that the package writes name the version and how to cite it (`starkfield cite`, `starkfield.citation()`); no number
  changes. CSV, project files and recipes are unchanged.
- Checks of the input name more laboratory mistakes: a lattice left in or over-subtracted in a heat capacity, EPR fields
  in a wrong unit, a reversed first derivative or energy transfer, and chi, chi T and 1/chi declared one for another.

### Changed

- Text written with `--out` by `spectrum`, `charges` and `convert` has one more comment line at the top.

## 1.4.0 - 2026-12-30

### Added

- Spin Hamiltonians from papers (`starkfield.hyperfine`): `principal` builds a tensor from principal values and Euler
  angles, `SpinHamiltonian.from_tensors` takes published tensors, `rotated` and `image` give turned axes and the other
  site of a pair, and `equivalents` lists the sign solutions that have the same levels at every field.
- `branching`: relative strengths of the optical lines between the hyperfine levels of two singlets. It warns by how much
  they can change when the signs of the tensors are not known; `match_branching` chooses the signs from a measured table
  and says when the table does not decide.
- `starkfield.library`: 35 published parameter sets (Eu, Pr, Er and Yb in Y2SiO5, Er and Yb in CaWO4, Nd and Yb in YVO4, Pr in
  Y3Al5O12 and La2(WO4)3) with the numbers as printed, source, conventions, status and notes. `search` finds them and
  `load` returns one. `Record.spin_hamiltonian`, `parameters`, `axis` and `crystal_axes` build the objects; a warning
  names every choice that the paper does not make.
- `HyperfineLines`: strengths, frequencies, branching, Lambda ratio and cyclicity of the optical lines between the
  hyperfine levels of two crystal-field levels at any field, from a crystal field with intensity parameters or from two
  spin Hamiltonians of a paper with their dipole matrices.
- Hyperfine data in the joint fit (`starkfield.fit.hyperfine_sets`): `HyperfineTransitions` takes assigned frequencies at any
  field, `SpinTensors` the tensors g, A, Q and M of a level, both beside levels, spectra and bulk data. <r^-3>, kappa, R_Q and
  gamma_inf of an isotope can be fitted, with priors. Tensors are compared after the turn of the effective spin that fits
  best; signs that no interval shows are left open unless you say that they are known, and only distinct printed numbers
  count as data. A fit that stops where second order ends names the level that comes too close. Python only.
- Example 15 and four library records: the hyperfine tensors of 167Er:Y2SiO5 in arXiv:2206.09080 and the g tensors of
  arXiv:1809.01058 follow from their crystal fields in the papers' basis of two multiplets (`truncate=9000`), and not with
  all states.
- `clock_points`: the fields where spin transitions or optical hyperfine lines have no first-order Zeeman shift (ZEFOZ), for
  all pairs of levels at once, with curvature, width under a given field noise (compared with exactly diagonalised fields),
  drive strength and shifts with other perturbations. Rings, spheres and lines of points and degenerate levels at zero field
  are treated (very small or very sharp rings can stay unmarked). The search runs as two independent halves and says when
  they differ; it does not prove a list complete (for optical lines agreeing halves are no proof at all). Places where
  rounding hides the slope are counted in a note. Points where other crystal-field levels come too close are marked or left
  out. `spread` follows a point through tensors changed within their errors (samples of an optical line have to be between
  the same crystal-field levels), which `draw_tensors` draws from a library record (one value where the site symmetry makes
  two numbers equal; the axis C2 of the other subsite stays as printed), for the subsite and sign choice in use (`like`).
  `Transition.width` gives the width at any field.
- `HyperfineLines.at` warns, as `hyperfine_levels` does, where second order becomes uncertain in a field.
- `epr.field_swept_spectrum(method="fields")` sums all pairs of levels at every swept field, with the line shape in
  frequency (`width_GHz`). It is right at clock transitions, where the line method loses or overestimates intensity: flat lines, turning points that
  miss the frequency by less than the width, and a slope that changes across the width. It diagonalises once per field and direction.
  The default method and fits are unchanged.
- `predict` takes the refractive index `n` and the local field `local` of absorption and emission spectra (also
  `starkfield predict --n --local`), and its note names both.
- `absorption_spectrum` and `emission_spectrum` refuse options such as `n` with a finished `LineList`, which ignored them.
- `docs/tutorial_memory.md`: three worked pages from published parameters to a quantum memory (151Eu:Y2SiO5, Nd:YVO4,
  167Er:CaWO4), with `examples/16` to `18`.
- Hyperfine terms of rank 3 and 4 in the nuclear spin: `SpinHamiltonian.octupole` and `.hexadecapole`, with
  `tetragonal_octupole` and `tetragonal_hexadecapole` for the coefficients of a paper, and three records for 167Er, 171Yb and
  173Yb in CaWO4. `spin_hamiltonian` returns them from second order. For a Kramers doublet or a singlet the levels of its
  `system()` now agree with second order at zero field; they change by up to 1.5 MHz for 167Er:CaWO4.

## 1.3.0 - 2026-12-30

The first public version. The entries say what changed since 1.2.0, which like 1.0.0 and 1.1.0 was not published.

### Added

- `starkfield new` and `starkfield.prepare` start a project from a CIF file (site symmetry, axes, point-charge
  estimate), from published parameters in any supported convention, or from observed levels (the number of levels per
  multiplet is checked against the point group).
- Line positions as data (`Lines`, kind "lines"): peak lists and Zeeman lines, assigned or not. The search tries more starts,
  looks for the reversed crystal field, and says when lines lie too close together to tell which is which. Unassigned lines
  of an ion with many levels in a field, such as Er3+, are often not solved; the result says so.
- EPR spectra as data (`EPRSpectrum`, kind "epr-spectrum"): one field-swept curve, without hyperfine structure.
- Eight more shipped recipes: emission, peak list, Zeeman lines, EPR spectrum, EPR resonance fields, triple-axis scan, NXspe or
  SPE cut, Quantum Design chi or 1/chi. A recipe can have optional columns, ask for the unit of a column and leave one out
  (`ignore`).
- `starkfield predict` and `starkfield.predict.predict`: levels, g values, magnetisation, susceptibility, heat capacity,
  neutron and optical spectra, lines in a field and EPR fields from a problem file or the result of a fit, one curve per
  solution, with a band for the uncertainty of the parameters. Where neither the site symmetry nor the data say where x
  lies, a quantity off z is given as a range over that angle, and polarised light whose spectrum depends on it is refused.
  A band can be too wide for a parameter at its bound (a note says so) and too narrow off z where the data only just fix
  x. A result file keeps what the bands need.
- `result.equivalents` of a `DataFit` also has the fields that match the data equally well once they are turned upside down
  and by any angle about the axis that S4, C4, C6, C3, C2 and their centred forms leave open. They have other signs (e.g.
  of B64); `predict` gives each its own curve.
- A warning says when a quadrupole tensor lacks the lattice part (neither `gamma_inf` nor `lattice`): its sign can be wrong.
  `SpinHamiltonian` marks such a Q as "open shell only".
- A warning says which axis setting is taken for D2d, D3h, D3, C3v and D3d when intensity parameters are used and the name
  does not state it. `docs/conventions.md` describes the settings, with Nd3+ in YVO4 as the published case.
- `InFieldFit` warns when the lattice part of a nuclear quadrupole coupling is neither given nor free. That warning comes
  once per fit and once per `transition_response`.
- Point groups can be named 321 or 312, 3m1 or 31m, -3m1 or -31m, which states where x is; `starkfield new` keeps it.
- Before a fit, `starkfield fit` prints what looks wrong in the data: moment, field, energies, levels far from the free ion,
  cut-off signals, an axis or line list in another unit (nm read as cm^-1, for one), exchanged columns of M and B, a field
  in another unit and a chi T that crystal fields do not give the ion. These are questions, and right data are sometimes
  asked about too; nothing is changed (`starkfield.check.advice`, `result.advice`).
- Window: a project can be started from a CIF file, published parameters or observed levels; line lists and EPR spectra can be
  imported, fitted and shown; a curve that cannot be drawn no longer stops a report. The shipped recipes for Zeeman lines
  and EPR ask for the unit of the field (`field_unit`) where the column does not state it.
- Window: a page predicts any quantity of `predict` from the project or the fit result, shows its warnings and notes, saves
  the numbers as CSV and puts them into the report on request (the conditions are kept beside the project in
  `NAME.prediction.json`). The questions of `advice` stand beside the data, with a button to the entry concerned; `explain`
  runs on request. The orbital reduction factor (held at the value typed), the axis setting of the point group and a time
  limit can be entered; other parameter sets that match the data equally well are listed beside the result.
- Magnetic fields can be given in kOe and kG.
- `starkfield fit --explain` (`starkfield.check.explain`) tries the known mistakes of units, columns and amounts after a
  misfit, and up to four other rare-earth ions, each only with a crystal field that splits its ground multiplet by at most
  1500 cm^-1. It names the change that removes the misfit or most of it, all of them where the data do not decide, and
  what a time limit left untried. It can miss a wrong ion and exchanged columns; `docs/tutorial_lab.md` has the counts.
- Window on Windows: menus and tables no longer start in the small system font, the title bar follows the theme, a long folder
  path no longer pushes text out of the side panel, and a plot keeps its height when its legend needs several rows.
- `DataFit`: a set with one spare point (e.g. three levels and two parameters) could be left unjudged because of a rounding
  error, so that a fit with a very large chi2 got error bars instead of "no acceptable fit".
- The orbital reduction factor k now applies to neutron and magnetic-dipole intensities as it does to g values and
  magnetisation, also inside a joint fit; before, they took k = 1 and said nothing. `Neutron`, `Transitions`,
  `response.perturbed` and `transition_response` take `k`. The level fit (`--certify`, `--method stages`) refuses g values
  with k other than 1. Results with k = 1 are unchanged.
- `DataFit.fit(max_seconds=...)`: the search stops in time, the start values included; then the errors are calculated,
  which is not cut short and takes a few seconds for a whole basis (Er3+ with magnetisation data: 2 to 5 s after limits
  of 1 to 20 s). Before, it could run more than twice as long. A refinement that the limit cut returns the chi2 of its
  own level assignment; a note says how many points as good as the best one were left out unrefined; a fit that only
  the limit stopped short of a minimum says so and judges nothing about the model.
- After a fit with `max_seconds`, `to_dict()` and `predict` give the check of the angle about z (sites that leave x open)
  only what the fit left of that time, at least 5 s; before, up to 120 s more. A check that does not finish is said as
  before, and the angle counts as unknown.
- `max_seconds` of level fits and general fits also ends the screening of the start points; before, all of them
  (1024) were calculated whatever the limit. A warning says how many were looked at.
- A model without a value near the solution (a general fit whose residual raises ValueError) no longer ends the error
  analysis, nor a basin hop, with that error. With more unknowns than data and a parameter at a bound the result no
  longer asks for "at least 0 more" data. `summary()` shows a small parameter or error with three significant digits,
  not as 0.0000.
- A parameter with a curved effect is named as such also where another parameter has no effect at all; before, neither
  was named.
- A data set with less than one spare point is not judged for a misfit; if its chi2 is above 25, a warning now says so,
  and a fit with as many unknowns as data whose total chi2 is above 25 names the set with the largest part of it
  (before, a fit with a chi2 of 1e8 could come without a word about it). The state of the result is as before.
- With a truncated basis and a free free-ion parameter, the slopes of every data set (g values, magnetisation, spectra,
  lines, ...) missed the change of the retained basis and were wrong, mostly zero: errors and fits of such parameters
  were unreliable. They are now differences, as for level energies.
- With k other than 1, the Jacobian of the level energies with g values used k = 1 in a truncated basis, and
  `result.scheme()` of a level fit gave the g values of k = 1. `VibronicModel` takes `k`.
- A fit no longer stops with a numpy error where no rotation of the field is found to refine from (scipy 1.10).
- The nine 5d spin-orbit constants with no source are gone; `spin_orbit` says that no sourced value is known.

### Changed

- Powder EPR spectra of crystal sites are faster in fits, with the same values: directions that the site symmetry makes
  equal are calculated once (tested on the matrices first), and the derivative of a spectrum comes from perturbation
  theory on its resonances. At the default `points=40`, a fit of three parameters on one core takes 40 s (Yb3+ at S4 and
  D2), 5 min (Er3+ at S4) or 11 min (Er3+ at C2).
- A wrong input that cannot be meant is refused in words: fields, frequencies and temperatures outside their limits, an
  empty or full shell, a free ion without spin-orbit coupling.
- `k` of `Hamiltonian.matrix`, `energies` and `solve`, and `vectors` of `solve`, are given by name: `solve(params, B, 0.8)`
  set `vectors` and left k at 1, and is now a `TypeError`.
- numpy 2.0 and scipy 1.15 are the oldest supported versions (matplotlib 3.8.4 and h5py 3.11 for the extras). New extra
  `yaml` for phonopy files. The licence expression names the MIT tables and the OFL font beside GPL-3.0-only.
- Readers refuse a damaged file with a sentence that names it, and add a note where the file's own counts, sizes,
  extrema or end lines do not agree with what was read. UTF-16 and UTF-8 with a byte order mark are read.
- `read_map(layout="matrix")` takes the x axis behind any corner (a word, blanks, "-"), logs the line if that corner is
  a word, and refuses a line above the data that it cannot use, for example a title with numbers or column names with
  digits; start such a line with `#`. Before, the first row could be lost.
- A unit with brackets of its own is read from a column title, such as `Cp (J/(mol K))`.
- `read_columns` no longer drops a first row that it cannot read; D exponents and quoted cells are read. A comma that may
  separate thousands is reported, not guessed.
- Recipes name every column of the file that they do not use, and refuse an unused column of fields or of errors of the
  fitted quantity. The incident energy Ei of a neutron recipe is always in meV; before, it was read in the unit of the
  energy axis. The factor kf/ki follows the mark in an NXspe file.
- Hyperfine levels in second order: a crystal-field level too close to the group is now an error that names it
  (coupling/gap above 0.3). The coupling counts both the direct one and the one through a third level. A warning gives
  the estimated error and the remedy from 0.1 on, or if that error is above
  10 MHz or 5 % of the spread of the levels, as in 167Er:Y2SiO5 above some 0.3 T. Before, lines could be wrong by
  hundreds of MHz, and by orders of magnitude next to a close level, without a warning. `resonance_fields`,
  `rotation_pattern` and `field_swept_spectrum` give the same warning for the fields of the lines.

## 1.2.0 - not published

### Added

- `fit.data.DataFit`: one fit of the Hamiltonian parameters to level energies, optical and neutron spectra,
  magnetisation, susceptibility, heat capacity, g values and EPR resonance fields. Scales, backgrounds and line
  strengths are solved inside the fit; a sigma that is not given is estimated from the residuals. A laboratory can
  add its own kind of data.
- A neutron cut leaves out the elastic line as far as the peak in the data reaches, and the result warns if a misfit may
  come from its tail. Curves without any change, columns of unequal length and a single level are refused in words.
- Its result states what it claims ("failed", "open", "several", "local" or "single"), lists other solutions, gives
  the error of each parameter with all data and without each set, and names what was assumed. A data set that the
  model misses by more than its errors is named (`result.misfit`) and the error bars are enlarged. What these claims
  did in simulations, the bad cases included, is in `docs/data_fit_checks.md`.
- Readers for delimited text, Excel, NumPy and HDF5 files; Quantum Design `.dat`; Bruker EPR (BES3T, ESP/WinEPR);
  JCAMP-DX, Galactic SPC, Princeton SPE 2 and 3, Bruker OPUS, Andor ASCII, Ocean Insight and LabSpec text; NXspe,
  ISIS SPE with PHX/PAR, Mantid processed NeXus, DAVE grp, and ILL, SPICE and NIST ICE triple-axis scans.
- Recipes (`recipe`): how a file becomes a data set, as JSON, with steps such as crop, rebin, subtract and unit
  conversions; five are shipped. Readers, steps and kinds of your own are registered by decorators or entry points
  (`docs/tutorial_lab.md`).
- Problem files can list data files with their recipes (then format version 2) and keep method, seed and number of
  starts of the fit (`search`).
- `report`: an HTML report with the data and figures (with matplotlib), CSV tables, copies of the data files and a
  script that repeats the fit.
- Commands `data`, `recipe`, `formats`, `report` and `gui`.
- A desktop program, `starkfield gui` (extra `gui`, `docs/gui.md`): import of files, parameters with units and
  conventions, fits that can be stopped, results, report and script export. It saves a problem file that
  `starkfield fit` reads. It and the report use the typeface Source Sans 3, which comes with the package.
- Example 14: the crystal field of KErSe2 from the authors' neutron cuts and susceptibility (A. Scheie et al.,
  Phys. Rev. B 101, 144432 (2020)).

### Changed

- `starkfield fit` fits level energies alone with `DataFit`, as the window and the report do, so numbers and claims
  can differ from 1.1: errors are enlarged for a misfit, and a model that does not fit gets no error bars. It takes
  longer, uses 20 starts by default instead of 50, and applies the `k` of the problem file to g values. Without free
  parameters and without crystal-field values in the file, all that the group allows are free. `--certify` and
  `--method stages` still use `LevelFit`, and the output says so.
- `powder_magnetization` chooses and refines its directions itself and warns if its largest grid is not enough
  (before: `n=8` about the crystal z axis; `n` still gives a fixed grid).
- `field_swept_spectrum(powder=n)` takes other directions, on half a sphere about the easy axis where time reversal
  allows it, so its numbers change.
- Level and general fits: a point also counts as a minimum if one more step would lower chi2 by less than 0.001, and
  a parameter that stops just short of a bound (0.03 of its error, at most 1e-5 of the range) counts as at it.
- `io.read_columns` and `io.read_map` also read UTF-16.

### Fixed

- Powder averages of the magnetisation: the old default was off by 1 % for an Ising doublet.
- Powder EPR spectra of strongly anisotropic ions: with g = 16 and 2 and `powder=120` they were off by 54 %.
- `fit.general` with many data no longer builds a matrix that grows with the square of their number.

## 1.1.0 - not published

- `response`: coupling to strain, stress and electric fields; first- and second-order shifts of levels,
  derivatives of g tensors and of hyperfine transitions.
- `epr`: all resonance fields of a `SpinSystem` in a field range, with a bound that shows that none is
  missed; line strengths, field-swept and powder spectra, rotation patterns.
- `InFieldFit`: a constant exchange field on each site (`exchange_x0`, ...; in tesla), on the magnetic moment or on
  the spin only (`exchange="moment" | "spin"`), for magnetically ordered crystals.
- Field-map fits: `Transition(rule="electric" | "magnetic")` restricts the fitted transition operator
  to what the site group allows for the polarisation of the light. New `PointGroup.vector_operators`.
  A zero polarisation vector is now refused.
- Example 12 (Nd3+:NdGaO3) uses the selection rule. Sigma and pi are offset at B = 0; if they share a position
  without exchange, R1 is split by 12.1 GHz. Moment and spin exchange are not told apart, the pi slope along c
  still disagrees and the bending sigma line stays unexplained.
- Field-map fits no longer crash when a free strain reaches 0 or when a free width has no line that sees it.
- Example 02 (Yb3+ in a garnet) gives for each g value that was not measured the range that chi2 <= best + 1 allows,
  not the spread of eight refits, which was too narrow and depended on the computer.
- T and Th in the setting "111": `B63i` of Pr3+, Nd3+, Pm3+ and Ho3+ is no longer refused as "not real".

## 1.0.0 - not published

First version.

- Ions and l^n shells (4f, 5f, 3d, 4d, 5d) in full, term or multiplet bases; all 32 point groups.
- Levels, wave functions, g tensors, magnetisation, susceptibility, heat capacity, entropy and
  partition function.
- Fits of levels, intensities, field maps and user data, with uncertainties; certificates of the
  global minimum for level fits with few parameters.
- Optical and neutron spectra, hyperfine structure, coupling to phonons, nuclear diffraction.
- CIF files, ligand environments, point-charge and superposition models.
- Command line, problem files, matrix export and plots.
- Published analyses repeated as scripts in `examples/`, for lanthanides, a d ion (Cr3+ in ruby) and an
  actinide (U3+ in LaCl3).

### Changes during review, before the first release

- Radial integrals of Cu2+, Zr+, Pd4+ and Cd3+ and spin-orbit constants of Rh4+, Pd3+, W2+ and Re3+
  corrected against the original sources; the data files name the source of each row, or say that
  none was found.
- The default of `offset` (`LevelFit`, `InFieldFit`, problem files) is `"auto"`: `"common"` if the level observed at 0
  has its own sigma, else `"ground"`. `result.offset` and the summary name the one used.
- LiYF4 set: the ratios of the paper (M4/M0 = 0.38, P4/P2 = 0.75, P6/P2 = 0.5) and the full magnetic
  operators, so its names are `M0` ... `P6` and no longer `M0_soo` ...
- Level fits count two solutions as one only if a rotation that turns one field into the other is found.
  They assign a level that is alone with its fitted shift by its g values, and leave such levels out of
  the residual bootstrap. A certificate reports the chi2 of the reported parameters.
- A level fit also says that the observed ground level is not the lowest calculated one if the level at
  0 has its own sigma.
- No function replaces a file unless `overwrite=True`, and a failed write leaves the old file.
  `fit --json` writes a file that `load_result` reads; `levels --json` states the unit of the parameters.
- Problem files refuse decimal commas, true or false, infinite numbers, wrong types and repeated keys;
  the level fit refuses a problem with a magnetic field; extra operators cannot be named `Lx` ... `Jz`.
- Vibronic models keep a copy of their couplings and check their size before using memory; phonons must
  be finite and orthogonal at each q-point; diffraction refuses inconsistent input; plot layout fixes.
- Field maps in emission: magnetic-dipole intensities for circular light belonged to the opposite
  helicity. Linear and unpolarised light were right.
- T and Th in the setting "111": `B63i` of Pr3+, Nd3+, Pm3+ and Ho3+ is no longer refused as "not real".
