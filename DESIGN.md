# starkfield: design contract

Internal document for contributors. The user manual is in `docs/`.

## Goal

One readable Python package that covers what PyCrystalField, qlanth and YouZhiSan do, for any l^n shell (4f, 5f, 3d, 4d, 5d), with fits that come with
uncertainties and, where the mathematics allows it, a certificate of optimality.

## Rules for every module

1. Dependencies: numpy and scipy only. matplotlib is imported inside plotting functions.
2. No printing (use `logging.getLogger(__name__)`), no global side effects, no writes unless the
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
   Default suite must finish in about two minutes; mark longer tests `slow`.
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

`angular.py` : `wigner3j, wigner6j, clebsch_gordan` (exact factorial arithmetic, cached, half-integers),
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
(M2 = 0.56 M0, M4 = 0.31 M0 [0.38 M0 in the LaF3 set, whose printed levels follow it], P4 = 0.5 P2, P6 = 0.1 P2), `racah_to_slater`,
`slater_to_racah`, `hole_conjugate`, `to_orthogonal`, `from_orthogonal`.

`symmetry.py` : `PointGroup("D2d")` for all 32 groups: Schoenflies and Hermann-Mauguin names, operations, double-group
irreps, `allowed_parameters(kmax=6)`, `constraints()` (ties, e.g. B44 = sqrt(5/14) B40 in O_h),
`stark_count(J)`, `adapted_basis(ion)`. All computed from the generators, not typed in.

`field.py` : `CrystalField(params, convention="starkfield", ...)`; `convert(params, from_, to, ion)`,
`rotate(params, R)`, `strength(params)` (N_v and S_k), `rescale(params, ion_from, ion_to)`,
`standardise(params)` (rhombic standardisation), text/LaTeX tables, units cm^-1/meV/K.

`hamiltonian.py` : `Hamiltonian(ion, group=None)`; `.matrix(params, B=None, k=1)`,
`.solve(params, B=None) -> LevelScheme`, `.energies(params)`, `.jacobian(params)` (Hellmann-Feynman).
Uses the symmetry-adapted blocks; one representative per degenerate partner. `extra={name: matrix}` adds operators of the
user, `truncate=` drops high free-ion states, `.export(path)` and `.symbolic(i, j)` hand the matrices to other programs.

`levels.py` : `LevelScheme`: `energies`, `vectors`, `degeneracy`, `irreps`, `multiplet(label)`, `composition(i)`,
`to_table()`, `to_latex()`, `to_csv()`, `g_tensor(i)`.

`magnetism.py` : `zeeman_levels, g_tensor, magnetization, susceptibility (Van Vleck and finite-field), heat_capacity,
entropy, powder averages`.

`hyperfine.py` : `isotope` (sourced table), `hyperfine_levels` (second order, truncated with error estimate, or all states;
nuclear Zeeman, lattice and open-shell quadrupole), `spin_hamiltonian` (g, A, Q, g_n tensors of a doublet, pair or singlet),
`SpinSystem` (levels and field derivatives of transitions), `find_zefoz`. Energies in GHz.

`optical.py` : magnetic-dipole line and oscillator strengths, A rates, branching ratios; Judd-Ofelt (Omega_2,4,6; U^2
tables; fit of Omegas with covariance); crystal-field induced electric dipole with A^lambda_tp;
polarised zero-field and Zeeman line lists; `absorption_spectrum`.

`neutron.py` : dipole cross-sections, form factors, `spectrum(E, T, Ei, resolution, gamma)`, custom lineshapes, 2D S(Q, E).

`cif.py` : CIF reader (symmetry operations), `Site`, `Crystal` (neighbours, site symmetry, environments).

`environment.py` : `Environment` (ion and ligands), point-group detection, axes choice, continuous shape measure,
ligand export and plot.

`ligand_field.py` : `point_charge_field`, `point_charge_matrix`, `superposition_model`, `superposition_matrix`,
`fit_superposition`.

`radial.py` : <r^k> tables with sources, shielding.

`spin_dependent.py` : `spin_dependent_operators(ion, group)`, the relativistic terms w^(1 kappa)K_Q allowed by the group, for
`Hamiltonian(extra=...)`.

`export.py` : file formats of `Hamiltonian.export` (npz, json) and exact square roots for `Hamiltonian.symbolic`.

`diffraction.py` : nuclear `structure_factor` and `multiple_scattering` (Renninger effect) of a `Crystal`.

`phonon.py` : `VibronicModel(scheme, [Mode(E, V), ...], n_quanta)`, linear coupling to several modes with several quanta, neutron,
optical and phonon spectra; `coupling_from_displacement`, `Phonons` and `read_phonopy` get V from a structure.

`fit/` :
- `assign.py` : optimal order-preserving assignment of observed to calculated levels, missing levels, labels.
- `levels.py` : `LevelFit(ion, data, group, free=..., fixed=..., ties=..., bounds=...)`; `.fit(method="multistart"|"lm"|"de"|"basinhopping"|"annealing")`
  -> `FitResult` with parameters, covariance, correlations, residual table, chi2, dof, AIC/BIC, identifiability report.
- `general.py` : fit any user residual (susceptibility, neutron, g values, several data sets).
- `uncertainty.py` : covariance, profile likelihood, bootstrap, leave-one-out, MCMC, coverage test.
- `certify.py` : global-optimality certificate by branch and bound (see `docs/optimality.tex`).
- `infield.py` : `InFieldFit([FieldMap(...), ...], ...)`, joint fit of intensity maps against field or angle, levels (`LevelFit`), `GValue` and `Gap` data.
  Transition strengths, background and gains are solved inside each evaluation; the errors allow for correlated pixels. `MapReport` per map.
- `intensity.py` : convex fit of positive-semidefinite transition matrices with a duality-gap certificate.

`io.py` : `Problem` (one JSON or text file: ion, group, parameters, levels), results, measured spectra and maps.
`cli.py` : `starkfield levels|fit|symmetry|convert|spectrum|charges|template`.
`plot.py` : level diagram, Zeeman/Breit-Rabi, fit residuals, correlation matrix, spectra, maps. Draws into given axes.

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
