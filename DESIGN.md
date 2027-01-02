# starkfield: design contract

Internal document for contributors. `docs/` holds the user manual, the optimality chapter (`optimality.tex`), the comparison with
three other programs (`parity.md`, its claims checked by `tests/test_parity.py`) and the published analyses repeated with starkfield
(`literature.md`). `examples/` holds one script per case of `literature.md`, with the data and their sources in
`examples/literature/`; `tests/test_examples.py` checks the numbers quoted.

## Goal

One readable Python package that covers what PyCrystalField, qlanth and YouZhiSan do, for any l^n shell (4f, 5f, 3d, 4d, 5d), with fits that come with
uncertainties and, where the mathematics allows it, a certificate of optimality.

## Rules for every module

1. Dependencies: numpy and scipy only. Optional: matplotlib, imported inside plotting functions; h5py, openpyxl and PyYAML, imported when
   such a file is read or written; PySide6 and pyqtgraph, imported only in `gui/`; the MCP SDK, imported only by `starkfield mcp`.
2. No printing (use `logging.getLogger(__name__)`; examples and the command line may print), no global side effects, no writes
unless the
   caller gives a path. No absolute paths, e-mail addresses, host names or collaborator names.
3. Every public function has a docstring with units, a formula or reference where one applies, and
   a short example if the use is not obvious. Type hints on public signatures.
4. Plain, readable code: short functions, physics names, comments that say why. No feature that is
   not in this document.
5. **Provenance.** Every number copied from the literature carries a DOI or full citation beside it.
   If the source cannot be named, the number does not go in. Unpublished data, from any laboratory,
   never go in.
6. **Licences.** The package is GPL-3.0-only.
   - dieke and PyCrystalField are GPL-3.0: code or tables may be ported; say so in the file header
     and in `THIRD_PARTY_NOTICES.md`.
   - qlanth is MIT: tables may be ported, keeping its copyright notice in `THIRD_PARTY_NOTICES.md`.
   - YouZhiSan is AGPL-3.0: do **not** copy or paraphrase its code. Re-implement the feature from
     the physics. Published level positions are facts and may be used, citing the original paper.
7. Tests check physics, not the implementation: closed forms, sum rules, published numbers, or an
   independent package. A test that only repeats the code's own output is not a test.
   The default suite takes about half an hour on one core and CI runs it in four parts; mark a test that takes
   more than a few seconds `slow`.
8. Say what is not known. Do not weaken a tolerance to make a test pass; find the cause.

## Conventions (fixed; everything converts to these)

- Energies in cm^-1, field in tesla, temperature in kelvin, angles in radians, lengths in angstrom.
- Constants from `starkfield.constants` (CODATA via scipy.constants), g_s = 2.00231930436.
- Racah normalised tensors C^k_q = sqrt(4 pi/(2k+1)) Y_kq, Condon-Shortley phases.
- H_CF = sum_k sum_{q=-k}^{k} B^k_q C^k_q with B^k_{-q} = (-1)^q conj(B^k_q). That is
  B^k_q C^k_q + (-1)^q conj(B^k_q) C^k_{-q} for each q > 0 (as in dieke and qlanth). This convention is
  called `"starkfield"`. Other conventions (Carnall's printed form `"carnall"`, Stevens B_n^m, Stevens
  A_n^m<r^n>, bare A_n^m) only appear in `field.py` converters. The name `"wybourne"` is refused, because
  papers use it both for this form and for Carnall's B (C_-q + (-1)^q C_q).
- Irrep labels are those of the full operations, including the parity (-1)^(n l) of the shell: Er3+ in O_h
  has E1/2u levels. Blocks and level counts do not depend on it.
- Parameter names are strings: `B20`, `B44` (real part), `B44i` (imaginary part); free ion `F2 F4 F6
  zeta alpha beta gamma T2 T3 T4 T6 T7 T8 M0 M2 M4 P2 P4 P6`, `E0` (barycentre shift).
  Parameters travel as plain `dict[str, float]` in cm^-1. d shells: `F2 F4 zeta alpha beta`.
- Zeeman: H_Z = mu_B B.(kL + g_s S). mu_B in cm^-1/T.
- Many-electron basis: |alpha S L J M>, levels ordered as in `Shell.levels`, M ascending within a
  level. Time reversal: Theta|J M> = (-1)^(J-M)|J -M> up to a level-independent phase; operator
  matrices of C^k_q are real in this basis.
- Shells more than half full use the tables of the conjugate shell with the standard sign rules
  (zeta, C^k_q, T_i change sign; F^k, alpha, beta, gamma, M^k, P^k, L, S do not; a one-body double
  tensor w^(kappa k) takes (-1)^(kappa+k+1)), so published parameters for n > 7 can be used as printed.
  Exception: T2 for n > 7 is -T2 plus a multiple of the F^k operator e3, as in dieke and qlanth.
- Magnetic operators come in named variants. `M0 M2 M4 P2 P4 P6` are correct; `M0_soo`, `M0_ss` are the
  spin-other-orbit and spin-spin parts; `M0_cw ... P6_cw` are the old Crosswhite tables with their known
  errors, needed only to reproduce fits made with them (Carnall 1989). Literature sets use the names they need.

## Modules and public API

`angular.py` : `wigner3j, wigner6j, wigner9j, clebsch_gordan` (exact factorial arithmetic, cached, half-integers),
`wigner_d(j, alpha, beta, gamma)`.

`shell.py` : `Shell(l, n)`: terms with (W)(U), seniority and Nielson-Koster style labels, levels, reduced
matrix elements. Built from Slater determinants at fixed M; tables cached in `data/` as npz made by
`tools/build_tables.py`. Reduced elements are in the Wigner-Eckart (Edmonds) convention.
Attributes: `terms`, `levels` (dataclasses with S, L, J, label), `dim`,
`scalar(name) -> (nlevel, nlevel)`, `reduced(kind, k) -> (nlevel, nlevel)` for
`U` (k = 2, 4, 6...), `L`, `S`, and one-body double tensors `W(kappa, k, K)`; `cfp()` gives the coefficients of
fractional parentage.

`ion.py` : `Ion("Er3+", basis="full" | "term" | "multiplet", multiplet=None)`; also `Ion.shell(l, n)`.
- `basis="full"`: all states. `"term"`: ground (or named) LS term, i.e. J-mixing inside one term.
  `"multiplet"`: one J multiplet, i.e. Stevens operators, no J-mixing; any named multiplet, e.g. `"4I13/2"`.
- `.n, .l, .J, .M, .labels, .dim, .levels`
- `.operator(name)` -> scipy CSR matrix for any parameter name above, plus `Lx Ly Lz Sx Sy Sz Jx Jy Jz`.
- `.C(k, q)`, `.U(k, q)` , `.W(kappa, k, K, Q)` -> CSR.
- `.lande_g(level)`, `.stevens_factors(level)` (computed, not tabulated).

`freeion.py` : named literature sets `free_ion("Er3+", source="LaF3")`, host lists, ratio rules
(M2 = 0.56 M0, M4 = 0.31 M0 [0.38 M0 in the LaF3 set, whose printed levels follow it], P4 = 0.5 P2, P6 = 0.1 P2; the LiYF4 set has M4 = 0.38 M0, P4 = 0.75 P2, P6 = 0.5 P2), `racah_to_slater`,
`slater_to_racah`, `hole_conjugate`, `to_orthogonal`, `from_orthogonal`.

`symmetry.py` : `PointGroup("D2d")` for all 32 groups: Schoenflies and Hermann-Mauguin names, operations, double-group
irreps, `allowed_parameters(kmax=6)`, `constraints()` (ties, e.g. B44 = sqrt(5/14) B40 in O_h),
`free_parameters(kmax=6)` (those without a tie), `level_irreps(J, parity)`, `stark_count(J)`, `adapted_basis(j_list, parity)`,
`vector_operators(j_list, bra, ket, axial=False)` (basis of the matrix elements that a polar or axial vector operator of the ion
can have between two sets of states). All computed from the generators, not typed in.

`field.py` : `CrystalField(params, group=None, convention="starkfield", ...)`; `convert(params, from_, to, ion=None)`,
`rotate(params, R)`, `strength(params)` (N_v and S_k), `rescale(params, ion_from, ion_to, rk_from=, rk_to=)`,
`standardise(params)` (rhombic standardisation), `equivalent_solutions(params, group)` (other axes, same levels), text/LaTeX
tables, units cm^-1/meV/K.

`hamiltonian.py` : `Hamiltonian(ion, group=None, truncate=None, extra=None)`; `.matrix(params, B=None, *, k=1)`,
`.solve(params, B=None) -> LevelScheme`, `.energies(params)`, `.jacobian(params, names)` (Hellmann-Feynman),
`.blocks(names, fixed)` (each block as a linear function of the parameters, the input of `certify`).
Uses the symmetry-adapted blocks; one representative per degenerate partner. `extra={name: matrix}` adds operators of the
user, `truncate=` drops high free-ion states, `.export(path, params=None, overwrite=False)` (`.npz`, `.h5`, `.json`) and
`.symbolic(i, j)` hand the matrices to other programs.

`levels.py` : `LevelScheme`: `energies`, `vectors`, `degeneracy`, `irreps`, `multiplet(label)`, `composition(i)`,
`states_of(i)`, `to_table()`, `to_latex()`, `to_csv()`, `eigenvector_table()`, `g_tensor(i)`, `truncation_error`.

`epr.py` : `resonance_fields` (adaptive search, completeness proof in the module docstring), `rotation_pattern`,
`field_swept_spectrum` (single crystal or powder);
`response.py` : `strain_coupling, strain_field, strain_from_stress, electric_operator, level_response, perturbed, g_response,
transition_response`: levels, g tensors and hyperfine transitions under strain, stress and electric fields;
`magnetism.py` : `zeeman_levels, g_tensor, magnetization, powder_magnetization, heat_capacity, entropy, partition_function`;
`susceptibility(hamiltonian, params, T, method="vanvleck" | "field", units="cgs" | "si", molecular_field=0, B=None)`, the tensor
dM_a/dH_b
at zero field or in the field `B` (tesla), and `inverse_susceptibility`.

`hyperfine.py` : `isotope` (sourced table), `hyperfine_levels` (second order, truncated with error estimate, or all states;
nuclear Zeeman, lattice and open-shell quadrupole), `spin_hamiltonian` (g, A, Q, g_n tensors of a doublet, pair or singlet),
`SpinSystem` (levels and field derivatives of transitions), `find_zefoz`. Energies in GHz.
Published tensors: principal values with Euler angles, subsite image, the 8 sign solutions of a singlet, branching ratios
between two singlets and the choice of the solution from a measured table.
Ranks 3 and 4 in I (`SpinHamiltonian.octupole`, `.hexadecapole`): GHz, real Racah operators in the order and phases of
`B{k}{q}`, `B{k}{q}i`. No general framework for any rank. An octupole only for a doublet. Code that rebuilds a SpinHamiltonian
from g, A and Q carries both or says that it drops them.
`_derivatives` is the only code for field derivatives of hyperfine levels.

`clock.py` : `clock_points`, `ClockPoint`, `ClockPoints`, `spread`, `draw_tensors`. Anticrossings are surfaces in field space: `_slide`
steps along them and `_settle` returns to the surface after each step. Zero field by degenerate perturbation theory
(`_zero_field`). `spread` interpolates the matrices from the nominal system to each sample. No claim of completeness anywhere.
`_Side` takes the middle of the spectrum out of H0 (`_Model.offset` adds it back to frequencies). The search ignores rounding; ends
where it can change the slope by more than the tolerance are kept apart (`_Found.hidden`) and only counted.

`hyperfine_lines.py` : `HyperfineLines` (two crystal-field levels, or two published spin Hamiltonians) and `LinesAtField`. A model
space of whole J multiplets and every level within 500 cm^-1; levels outside in second order in the energies and first order in
the states, so that the dipole is linear in B. Degenerate states share their strengths evenly.

`library.py` : published parameter records (`data/library/*.json`), `search` and `load`. Numbers as printed, nothing
converted; `recipe` (data) says how they make a SpinHamiltonian or a parameter dict; a missing statement is null with a note;
status transcribed, recomputed or disputed; loading a disputed record logs one warning.

`optical.py` : `Transitions(scheme, A=None)`: magnetic-dipole line and oscillator strengths, A rates, branching ratios; Judd-Ofelt
(Omega_2,4,6; U^2
tables; fit of Omegas with covariance); crystal-field induced electric dipole with A^lambda_tp;
polarised zero-field and Zeeman line lists; `absorption_spectrum`, `emission_spectrum`, `mcd_spectrum`.

`neutron.py` : `Neutron(scheme)`: dipole cross-sections, `.spectrum(E, T, Ei, resolution, gamma)`, custom lineshapes, 2D S(Q, E) with
`.sqw(Q, E, ...)`.

`formfactor.py` : <j_n(Q)> from the International Tables and `form_factor(ion, Q)` in the dipole approximation.

`cif.py` : CIF reader (symmetry operations), `Site`, `Crystal` (neighbours, site symmetry, environments).

`environment.py` : `Environment` (ion and ligands), point-group detection, axes choice, continuous shape measure,
ligand export and plot.

`ligand_field.py` : `point_charge_field`, `point_charge_matrix`, `superposition_model`, `superposition_matrix`,
`fit_superposition`.

`radial.py` : <r^k> tables with sources, shielding.

`spin_dependent.py` : `spin_dependent_operators(ion, group, ranks=(2, 4, 6))`, the relativistic terms w^(1 kappa)K_Q allowed by
the group, for
`Hamiltonian(extra=...)`.

`export.py` : file formats of `Hamiltonian.export` (npz, HDF5, json; self-describing: ion, group, units, conventions, basis
states) and exact square roots for `Hamiltonian.symbolic`.

`diffraction.py` : nuclear `structure_factor` and `multiple_scattering` (Renninger effect) of a `Crystal`.

`phonon.py` : `VibronicModel(scheme, [Mode(energy, coupling), ...], n_quanta)`, linear coupling to several modes with several
quanta, neutron,
optical and phonon spectra; `coupling_from_displacement`, `Phonons` and `read_phonopy` get V from a structure.

`fit/` :
- `_core.py` : the `Problem` interface of all fits, local refinement, global searches, the time limit and the worker processes.
- `result.py` : `FitResult` (three separate statements: best fit, global minimum, parameters), covariance, identifiability.
- `assign.py` : optimal order-preserving assignment of observed to calculated levels, missing levels, labels.
- `levels.py` : `LevelFit(ion, data, group, free=..., fixed=..., ties=..., bounds=...)`; 
  `.fit(method="multistart"|"lm"|"stages"|"de"|"basinhopping"|"annealing", start=None, n_starts=50, max_seconds=None, workers=1)`
  -> `FitResult` with parameters, covariance, correlations, residual table, chi2, dof, AIC/BIC, identifiability report. `start`
  may be the
  `params` of a result or minimum. `max_seconds` (no new start after it) and `workers` (processes, same result as one) are for
  "multistart" and "stages". A level that is alone with its fitted shift is not counted as a datum. `.certify(result, box=None)`.
- `general.py` : `fit(residual, names, start)` and `joint(...)`: any user residual (susceptibility, neutron, g values, several
  data sets).
- `uncertainty.py` : covariance, profile likelihood, bootstrap, leave-one-out, MCMC, coverage test.
- `certify.py` : global-optimality certificate by branch and bound (see `docs/optimality.tex`).
  `certify(problems, box=None, near=None, symmetries="auto", max_seconds=60, max_memory=5e8)` takes `LevelProblem`s, also built by
  hand.
  Sign symmetries are derived from the matrices in any basis of the states (a unitary similarity per block, verified numerically, its
  error in the bound); one that exchanges blocks must be stated. Minima are never merged because their chi2 is close.
- `infield.py` : `InFieldFit(hamiltonian, [FieldMap(...), ...], params, free=...)`, joint fit of intensity maps against field or
  angle, levels (`LevelFit`), `GValue` and `Gap` data.
  Transition strengths, background and gains are solved inside each evaluation; the errors allow for correlated pixels. `MapReport` per map.
  Constant exchange field per site, on k L + g_s S or g_s S; not self-consistent.
  With `Transition(rule="electric" | "magnetic")` the matrix is Q w Q^+, the space that the zero-field site group allows for
  the light of the photon.
- `_field_states.py` : states and line positions in a field for `infield.py`: Zeeman and diamagnetic terms inside the multiplets of a
  transition, all others in second order, then the nuclear terms.
- `intensity.py` : `linear_fit` (least squares, optionally non-negative) and `psd_fit` (positive-semidefinite transition matrices,
  first-order
  method), with a duality gap; gap = inf means that nothing is guaranteed, and is warned about. `_solve_psd` and `_psd_gap`: an
  interior-point solver and its bound for the many ill-conditioned problems inside `infield.py`.

`magnetism.py`, `epr.py` powder averages : Gauss points in cos(theta) on a half sphere about the principal axis of the
susceptibility that stands apart, equal steps in phi (both halves in `epr` where H(-B) has other levels). `magnetism` refines the grid
itself (phi in multiples of 12) and warns at its largest one; `epr` takes the number from the caller.

`io.py` : `Problem` (one JSON or text file: ion, group, parameters, levels, data sets, search), `run_fit` (the one way the command line
and the window fit), results, measured spectra and maps.
`cli.py` : `starkfield new|levels|predict|fit|report|data|recipe|formats|symmetry|convert|spectrum|charges|template|cite|schema|guide|gui|mcp`; `__main__.py` : the same
as `python -m starkfield`.
`_connector.py` : `starkfield mcp`, the MCP server (four tools). `_sandbox.py` : the process of one of its runs, whose audit hook holds
files to one folder. A file that is opened in C is announced with `sys.audit("starkfield.h5py", path, mode)` first.
`plot.py` : `plot_levels, plot_zeeman, plot_residuals, plot_correlations, plot_matrix(hamiltonian, params), plot_spectrum,
plot_map`, drawn
into given axes; `wavelength_color(nm)` for display.


### Measured data of every kind (version 1.2)

The rule for all of it: the user says what was measured, the program says what follows from it. Nothing is guessed silently.
Every assumption that is made for the user (free-ion set, estimated sigma, start values, sign) is named in the result.

`readers/` : `read(path) -> Table`, `read_all`, `formats`, `detect`, and the decorator `reader` for further formats (also through the
entry-point group `starkfield.readers`). One module per family: `text.py` (delimited text, spreadsheets, HDF5, npz), `optical.py`,
`magnetic.py` (magnetometers, calorimeters, EPR), `neutron.py`. numpy and the standard library only; h5py and openpyxl are optional and
imported inside the reader. A reader is built from a published description of the format or from files that are free to use, never
from code with an incompatible licence, and its docstring names that source and says whether it was tested on a real file.

`fit/datasets.py` : what a measurement of each kind means for a Hamiltonian. `DataSet` is the base class; the kinds are
- `Levels` : level energies, irreps and g values (the matching and the shifts are those of `LevelFit`);
- `OpticalSpectrum` : absorption or emission against energy at a temperature;
- `NeutronSpectrum` : intensity against energy transfer at T, Ei, |Q| (or a range of Q), with a resolution function;
- `Magnetization`, `Susceptibility` (chi, chi T or 1/chi), `HeatCapacity` : powder or along a direction;
- `GValues`, `ResonanceFields` : g values and EPR line fields against the direction of B;
- `Lines` : positions of observed lines, with or without a field, assigned or not. The lines at one field are matched one-to-one to
  the calculated transitions, anew at every evaluation. The search also tries the solutions with all crystal-field parameters
  reversed. Lines without assignment are "single" only if at least 5 searches end in the solution and the lines are not too
  dense to tell apart (`Lines.crowding` below 0.2);
- `EPRSpectrum` : one field-swept curve as by `epr.field_swept_spectrum` (both use `epr._Sweep`, which also gives the
  derivative by perturbation theory), without hyperfine structure.
- `HyperfineTransitions`, `SpinTensors` (`fit/hyperfine_sets.py`) : hyperfine frequencies and the tensors g, A, Q, M of a level, from
  the second-order effective Hamiltonian with analytic slopes. The best turn O of the effective spin is found at every
  evaluation (24 or 48 starts where each element has its own error) and its three angles are linear terms; this equals
  comparing g g^T, A A^T, g A^T and one sign, and keeps the errors of g and A as given. The degrees of freedom count distinct
  printed numbers less what the turns absorb of them. Constants of a nucleus belong to the isotope, not to a data set. Where a
  level comes too close for second order (coupling/gap above 0.3) there is no value, and the search shortens its step.
A `DataSet` has a `name`, `sigma`, its own nonlinear parameters (`<name>.fwhm` ...) with start and bounds, and linear terms (scale,
backgrounds, a lattice heat capacity) that are eliminated inside each evaluation, each with an optional prior (value, sigma).
`kind` registers the class under a name (entry-point group `starkfield.datasets`), so that a laboratory can add its own.

`fit/data.py` : `DataFit(hamiltonian, [data sets], params, free="auto", ties=, bounds=, k=)` and `.fit(method, ...)` -> `DataResult`,
a `FitResult` that says what it claims. The one fit of measured data: the command line, the window and the report use it, also for
level energies alone (`LevelFit` stays for certificates and `method="stages"`). One ion on one site, no interaction between ions;
field maps are fits of `fit/infield.py`.
- One evaluation solves the Hamiltonian once for all data sets (`fit/_model.py`: levels, states, states in a field, each kept).
- `free="auto"` frees the crystal-field parameters that the group allows; free-ion parameters stay at the values of `params`.
- An unknown sigma is estimated from the residuals of its data set, with the correlation of neighbouring points, and the result says so.
  One size per set. For a bulk quantity that spans more than a factor of 5 the result also warns (`check.claims`) where errors
  proportional to the value would move a parameter by more than 2 error bars (Gauss-Newton steps, no new fit) and the likelihood of
  the residuals does not clearly speak for one size. That set, and a bulk set whose estimated sigma is more than 3 times the
  scatter from point to point, is named in `sigma_doubted`, `state_text` says so and `determined` is false: a value that rests on
  an assumption which the data do not support is not determined. The weights are never changed by the program. A recipe takes `sigma` as a
  percentage of each value for bulk quantities and g values (of the value after all steps, at least that of 1 %
  of the largest); the classes take numbers and arrays only.
- The search starts from the level data where there are any; else from the peak positions of spectra read as levels and from spectra
  broadened first and sharpened in steps; else from a screen of the bounds. Then `fit/_rivals.py` looks for other solutions with the
  levels of the best ones.
- `result.state` (`fit/_claims.py`), tried in this order: "failed" (no converged minimum, or the model does not describe a set; no
  error bar), "unfinished" (a minimum was reached, the time limit left no time to test it or for the error bars; set by the fit, not
  by `state_of`; no error bar, nothing judged), "open" (parameters or combinations that the data leave open get no error bar), "several" (another solution is close; the
  errors hold around the one shown), "local" (one solution, others not looked for to the end: `lm` and other methods, one start, a time
  limit, too few data), "single" (a multistart that ended in time found one). `result.determined`: "single" without a misfit.
- Misfit: `result.misfit` = {set: factor} of the sets that the model misses by more than their errors; the errors are enlarged for it
  and do not contain the error of the model. With a misfit, a solution that does not fit clearly worse counts as close.
- "failed" cannot tell a wrong ion or group from an error of the model. What the rules do in simulations: `docs/data_fit_checks.md`.
- `result.sets`: chi2 and points of each set. `result.information`: for each parameter the error with all data and without each set
  (from the Jacobian, no new fit). `result.solution(i)`, `result.curve(name, axis)`.

What a `DataResult` says besides its parameters:
- `result.equivalents` (each solution has its own list too): parameter sets that give the same calculated values: the turns and
  mirrorings of the axes that the group allows, and, where the group leaves only one axis open (S4, C4, C4h, C6, C3h, C6h, C3, C3i,
  C2, Cs, C2h), the field turned upside down and then about that axis, at each angle where all calculated values agree to 0.1
  sigma (`fit/data.py`, `_flipped`). Empty without a crystal field, or where a parameter of an extra operator is free.
- `result.stopped`: the time limit alone ended the fit before a minimum (`fit/_claims.py`, `stopped`). The state is then "failed",
  there is no misfit and no error bar, `check.explain` searches nothing, and the text asks for a larger `max_seconds`.
  It is part of `to_dict`.
- `result.advice`: the sentences of `check.advice` for the input. Suggestions; no number depends on them.

`k`, the orbital reduction factor: one fixed number of a problem file or of `DataFit(k=)`, never fitted. It acts on the magnetic
moment k L + g_s S alone (Zeeman term, g values, magnetisation, chi and heat capacity in a field, neutron and magnetic-dipole light
intensities, EPR), not on the hyperfine operator N. The free-ion line strengths and Judd-Ofelt use k = 1, field maps have
`k_par` and `k_perp`, and the level fit refuses g values with k != 1 (`--certify`, `--method stages`).

Time limits (`max_seconds`):
- `DataFit.fit` ("multistart"): the search, start values included, stops after 80 %; the best point is refined up to the limit,
  for at least 1 s; the errors are calculated afterwards and are not cut short. A refinement that the limit cuts ends at its
  lowest point (`Problem.deadline`, `fit/_core.py`).
- `LevelFit` ("multistart", "stages"): no new start begins after the limit; the first one always runs.
- Inside `DataFit`, the refits that ask whether the direction of x counts have 120 s; a check not finished does not pass.
- `check.explain(max_seconds=120)`: its trials end at the limit and the mistakes not tried are listed (`time_limit`,
  `check_time`, `OutOfTime`, a `BaseException` so that no search takes it for a failed start).

`check.py` : `advice(problem, data=None, params=None)` -> sentences about what looks wrong in the input before a fit (what the free
ion allows, damaged columns, sets given twice); it costs nothing and changes nothing. `explain(result, max_seconds=, n_starts=)`
-> the known mistakes (field, energy and moment units, chi against chi T and 1/chi, exchanged columns of M and B, amount, ion)
that would remove the misfit of a `DataResult`, each tried by a new search; mistakes that the data cannot separate are named together. Nothing is put
right for the user. `starkfield fit` prints the first always, the second with `--explain`.

`_steps.py`, `recipe.py` : from a file to a `DataSet`: format, part, which column is what, units, then named steps in order (`crop`,
`mask`, `scale`, `shift`, `subtract`, `rebin`, `air_to_vacuum`, `molar`, `demagnetise` ...; decorator `step`, entry-point group
`starkfield.steps`). A recipe is plain JSON, so a laboratory keeps one per instrument; `propose` suggests one for a file. No smoothing:
it correlates the errors. A column list that contains "" is optional; under "units", "@arg" stands for the column taken for arg; the
option quantity = "inverse" turns the chi of the step susceptibility into 1/chi. Unused columns are named; an unused column of fields or
errors is refused unless `ignore` names it.

Project file: a problem file whose `data` lists {name, file, recipe written out, sha256} (format version 2) and whose `search` keeps
method, seed and number of starts; paths are relative to its folder. `Problem.data_fit()` builds the fit.

`prepare.py` : the start of a project (`starkfield new`). `from_cif(path, site, ion)` (site symmetry, axes, point-charge estimate),
`from_parameters(ion, params, convention=, unit=)` (published values in a supported convention) and
`from_levels(ion, levels, group=, unit=)` (observed levels, no start values) each return `Prepared(problem, notes)`:
an `io.Problem` in cm^-1 and the package convention, ready for `save_problem`, and sentences that say what was taken for the user.
`candidate_sites(crystal)` lists the sites whose own ion has a point-charge model.

`predict.py` : what a measurement would show. `predict(source, quantities, ...)` -> `Prediction`, with `source` a `Problem`, a
`DataResult`, or the path of a problem file or of `starkfield fit --json`. It adds no physics: it evaluates the data kinds of the
fit at the best parameters of each solution, so a prediction is what a fit would calculate. A `Quantity` holds value, lower and
upper per solution; solutions are never averaged. The band is the uncertainty of the parameters alone, from their covariance
(times chi2/dof where the fit warns that the sigmas are too small), checked against draws; without a covariance there is no band
and `why` says so. Where the point group does not fix x, x counts as known only if the fit determined the angle and refits at
turned angles are worse; otherwise a quantity off z is the smallest and the largest value over the angle.

`report.py` : a result with its data as one HTML file or a folder (HTML, CSV tables, copies of the data files, project file, the script
that repeats the fit). A file outside the project folder is copied only on request. A parameter without an error bar has none in any
table.

`gui/` : desktop program, `starkfield gui [project]`, extra `[gui]` (PySide6, pyqtgraph). Five pages: ion and site, parameters, data,
fit, result. `gui/state.py` holds everything that is not drawing and imports no Qt. The program only does what the package does: it
saves a project file that `starkfield fit` repeats. Fits run in a process of their own and can be stopped. A result of changed input is
marked out of date. Described in `docs/gui.md`.

### The surroundings of the ion (version 1.5)

Signs. The electron moment is -mu_B g.S and the moment of a nucleus +mu_N g_n I, as in H = mu_B B.g.S - mu_N g_n B.I. The dipole
coupling of a host nucleus at r (from the ion) in H = I.A.S is therefore
A = (mu_0/4 pi) mu_B mu_N g_n (3 r r^T/r^2 - 1).g / r^3, first index nucleus, last index effective spin, as in `SpinHamiltonian`.
Units as elsewhere: GHz, tesla, angstrom. Tensors and positions of host nuclei are in the axes of the crystal field.

`data/isotopes.json` : all natural isotopes with nuclear spin, hydrogen to uranium, besides those of the open-shell ions.

`nuclei.py` : the nuclei around the ion. `host_nuclei(crystal, site, rmax, axes)` -> list of `HostNucleus` (isotope, position,
abundance, label, optional quadrupole tensor); `axes` is always asked for, because the axes of a CIF file and of a crystal field differ
without any sign of it in the result. `coupling(nucleus, g)` is the tensor A above.
- Frozen ion: in a state with moment m = -dE/dB the nucleus sees H = -mu_N g_n (B + B_ion(m)).I + I.Q.I. Right where the levels of the
  ion lie much further apart than the coupling; `EchoModulation` says so where they do not. `second_order` is the error of a splitting, from each nucleus diagonalised
  with the ion; nuclei that act on each other through the ion are not in it.
- `EchoModulation` : frequencies and modulation of the two- and three-pulse echo between two states of the ion, product over the
  nuclei, each with its abundance.
- `with_nuclei(spin_hamiltonian, nuclei)` -> `SpinSystem` of the ion and a few host nuclei, diagonalised together: exact for an ion
  without a quadratic term. With one (second order), the part of one nucleus's own field that is odd in the two field components
  is left out (size X B^2, doublets only), and the warnings of the ion judge by the span of all levels, which the nuclei widen.
The lattice is that of the undoped crystal; how it relaxes around the ion is not known and is not guessed.

`holes.py` : hole burning. Positions of holes and antiholes from two sets of levels; depths from branching, relaxation given by the user and
rate equations. Positions are exact for the levels given. A dose is the number of photons per ion, averaged over the lower states,
with all its lines lit: a trace, so it means the same at every field.

`memory.py` : algebra only, each formula with its source and range: optical depth, efficiency of an atomic frequency comb, Purcell factor,
cooperativity. Results are bounds for ideal conditions and say so.

`export.py` : `to_qutip(system)` (optional qutip) and `write_easyspin(spin_hamiltonian, path)`, each checked by the other program.

`coherence.py` : the limit that the host nuclei alone set to an echo. Cluster-correlation expansion for a frozen ion (two states with
fixed moments, `nuclei.py`) with the second order of the coupling to it. Clusters of nuclei that are all within `r_pair` of each other are
propagated exactly (two for results, three to check), average over random occupations of the lattice.
Decided 2026-12-30 instead of an interface to PyCCE: its last version, 1.1.1 (January 2024), imports with neither scipy 1.15 nor
numpy 2, which starkfield needs, and treats tensors of g wrongly. PyCCE in an environment of its own is one of the checks.
Not here: clock transitions, where the ion is not frozen (refused with the reason), electron spins as a bath, pulses with errors,
relaxation, contact hyperfine interaction. A result carries its convergence (order, radii, occupations) and marks the times at which the
expansion fails. A coherence time is called an upper limit, or an estimate where a quadrupole tensor is missing.

### Rates, with their grade (version 1.6)

A rate is only as good as its weakest input, so it is returned as `grade.Graded`: value, unit, the factor within which it is expected
to hold, and the input that sets this factor. From a factor of 3 on only the range is printed. A rate never rests on a value that the
user did not give: no default sound velocity, density, concentration or strain coupling.

`relaxation.py` : spin-lattice relaxation from one coupling and one phonon bath, so that no process can be left out unnoticed.
- Bath: isotropic Debye crystal (density, v_l, v_t, Debye energy). The displacement gradient u_ab = d_b u_a at the ion couples as
  sum_ab V_ab u_ab. In an isotropic crystal the spectral density of u is diagonal in the nine combinations of rank 0 (1), 1 (3, the
  rotation) and 2 (5): V_m with J_m(w) = g_m w^3. Every rate below is a sum over m of these operators.
- The strain parts of V are the derivatives of `response.strain_coupling` (or measured ones). The rotation part needs no parameter:
  a phonon that turns the surroundings gives i[H_CF, J]; between two eigenstates it follows from their energies, J and the Zeeman term
  (E. M. Chudnovsky, D. A. Garanin, R. Schilling, Phys. Rev. B 72, 094426 (2005)). It is the least that relaxation can be.
- One phonon: rate matrix between ALL states given, with detailed balance. Its slowest modes hold the direct process and the Orbach
  process together, also with several intermediate levels.
- Two phonons (Raman): second order in V with the energies of the phonons in the denominators, integrated to the Debye energy. The
  double pole at a real intermediate level is the Orbach process, already counted, and is removed. T^9, B^2 T^7 and T^5 are results, not input.
- Levels closer than 100 of their widths keep their coherence (partial secular master equation, the coherences solved at rest): rate
  equations alone are several times too fast for a Kramers doublet at low field. A level broader than 0.2 of its distance to the two
  states widens the grade, one broader than the distance gives no number. A ground level of more than two states at zero field is refused.
- Raman between a or b and every state, and between all pairs within 7 kT of the lower of a and b. With a nuclear spin the phonons act on
  the electron only: strain on the hyperfine and quadrupole tensors is missing, and the docstring says that it often decides.
- Grade: the factor given for the coupling squared, its square for the Raman part, and 2 for the isotropic Debye crystal (a judgement).
- Not in it: terms quadratic in the strain, optical and dispersive phonons, phonon bottleneck, local modes, other spins.
- `fit_rates` (in `rate_fit.py`, also reached through `relaxation`): a measured rate or width against temperature as a sum of named processes with amplitudes that are not negative. A process
  that the data do not show gets an upper limit, and a prediction outside the measured range carries these limits in its band: a Raman process hidden
  below 2 K can decide the lifetime at 4 K.

`dopants.py` : point dipoles at random positions, for anisotropic g tensors, field directions and several subsites. Instantaneous diffusion
is exact for the static coupling. The width of spectral diffusion holds to a factor 15 and the flip-flop rate (a tenth of the golden
rule, no temperature) to a factor 30, both set from published Er:Y2SiO5 cases. The echo is that of a telegraph
neighbour, exact for any rate and waiting time where both of its states are equally filled; flip-flop neighbours have Levy-distributed rates. Where the moments change within the
fields of the neighbours `moments` warns, and a zero change of moment is refused.

`coherence.py`, extended: `pulses=n` ideal pi pulses (CPMG; XY4 and XY8 are the same for a frozen ion only).
`clock_echo.py` : the ion is not frozen, its levels are in every cluster and the other nuclei stay in sampled product states, for clock
transitions and zero-field singlets. This expansion converges worse: in small baths of near nuclei order 3 can be off by 0.1 where
order 2 differs from it by 0.01. So its time is never called a limit; `T2Limit.estimate` says what it rests on.

`holes.py`, extended (solver in `_thick.py`): burning in a crystal that is optically thick, with an inhomogeneous line of finite width. The
light is followed frequency piece by frequency piece; `Burnt.error` compares two cuttings that share no edge. `memory.comb` reads
the depth, background, finesse and echo of a comb from the spectrum.

### Use by programs and language models (version 1.7)

`headless.py` : the contract of `--json`: the envelope of a document, `claim` before every value, error and question documents, exit
codes. Keys are added, never renamed or removed. `schema.py` : JSON Schemas, made from the tables of the readers, not written by hand.
`_question.py` : `Question`, a `ValueError` with the possible answers; an input that nothing states is asked for, never assumed.
`data/guide/` : the only source of the guide; `AGENTS.md` and `llms.txt` point to it, and the tests run its examples.
No compiled part: for the stacks of small matrices that take most of a slow powder fit, C++ calling LAPACK was no faster than numpy.
No threads of our own: they gained at most 24 % and only for 10 to 17 states, because numpy's OpenBLAS starts its own above that.

## Optimality: what is claimed

Only claims with a proof or a machine-checked certificate use the word "optimal".
1. Order-preserving assignment: exact optimum (dynamic programming), proof by exchange argument.
2. Block diagonalisation: the blocks are the smallest possible for a generic field of the given
   symmetry (Schur). Checked by computing the dimension of the commutant.
3. Linear sub-problems (intensities, Omegas, barycentres): convex; duality gap reported.
4. Level fits: every fit reports first- and second-order optimality at the solution. For up to about
   5-6 free parameters, branch and bound with Ky Fan bounds (sums of the lowest m eigenvalues are
   concave in the parameters) gives a lower bound on chi2 over the whole box, hence a gap.
5. Uncertainties: compared with the Cramer-Rao bound and by simulated coverage.
Everything else (run time, larger fits) is reported as a measurement, never as a proof.
