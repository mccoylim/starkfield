# What starkfield covers, compared with three other programs

The table lists what PyCrystalField, qlanth and YouZhiSan offer, the function of starkfield that does
the same, and a test that checks it. It is a guide for users who come from one of them, and it does
not list what only starkfield has. A row that starts with "no" in the starkfield column gives the
reason and, if there is one, another way.

| Program | Version compared | Purpose |
|---|---|---|
| [PyCrystalField](https://github.com/asche1/PyCrystalField) | 2.4.1 by its README (`setup.py` says 2.3.11), commit de5abbf (July 2026) | crystal fields of one multiplet or one term, point charges, neutron scattering, magnetism; Python |
| [qlanth](https://github.com/zia-lab/qlanth) | 1.4.2, commit 14563fd (February 2026) | lanthanides in the full 4f^n basis, optical transitions, level fits; Mathematica |
| [YouZhiSan](https://github.com/QiDawei98/YouZhiSan) | commit 583c4f2 (November 2026) | fits of optical levels, multiplet by multiplet; Python |

starkfield owes much to them: tests compare its numbers with PyCrystalField and qlanth. YouZhiSan
builds on PyCrystalField, so what it inherits is not repeated. The columns rest on the source code of
the three programs.

Function names in the starkfield column leave out the leading `starkfield.`; names in brackets are
arguments. Tests are in the folder `tests`.

## Ions, shells and operators

| Feature | PyCrystalField | qlanth | YouZhiSan | starkfield | Test |
|---|---|---|---|---|---|
| Ions covered | trivalent lanthanides, U3+, U4+; many 3d, 4d, 5d ions in the basis of one term | f^1 to f^13 (`AllowedNKSLTerms`) | Ce3+ to Yb3+ without Gd3+; excited terms for nine of them | `ion.Ion`, `ion.SUPPORTED_IONS` (4f, 5f, 3d, 4d, 5d, or any p, d, f shell) | `test_ion.py::test_ion_names`, `test_shell.py::test_f_shell_counts`, `test_shell.py::test_d_shell_counts` |
| Lande factors | `LandeGFactor` | `LandeFactor` | no | `ion.Ion.lande_g` | `test_ion.py::test_lande_g` |
| Terms, seniority, Nielson-Koster labels | no | `AllowedNKSLTerms`, `Seniority`, `FindNKLSTerm` | no | `shell.Shell`, `shell.Term`, `shell.Shell.find_term` | `test_shell.py::test_labels_follow_nielson_and_koster`, `test_shell.py::test_level_lookup` |
| Bases of all states, of one term, of one multiplet | one term (`LS_CFLevels`) or one multiplet (`CFLevels`) | all states (`BasisLSJMJ`) or levels (`BasisLSJ`) | one multiplet at a time | `ion.Ion` (`basis=`) | `test_ion.py::test_truncated_bases_are_projections`, `test_magnetism.py::test_full_and_term_basis_field_moment` |
| Angular momentum matrices | `Operator`, `LSOperator` | `AngularMomentumMatrices` | no | `ion.Ion.operator` | `test_ion.py::test_angular_momentum_algebra` |
| Rotation of states and operators | `Ket.R` | no | no | `angular.wigner_d`, `field.rotate` | `test_angular.py::test_wigner_d`, `test_field.py::test_rotation_matches_wigner_matrices_and_keeps_levels` |
| 3j and 6j symbols | no | `ThreeJay`, `SixJay` | no | `angular.wigner3j`, `angular.wigner6j`, `angular.wigner9j` | `test_angular.py::test_known_values`, `test_angular.py::test_6j_orthogonality`, `test_angular.py::test_9j_with_a_zero_is_a_6j` |
| Coefficients of fractional parentage | no | `CFP`, `CFPExpander` | no | `shell.Shell.cfp` | `test_cfp.py::test_one_electron_tensors_from_fractional_parentage`, `test_cfp.py::test_against_qlanth` |
| Unit tensors U^k and V^1k | no | `ReducedUk`, `ReducedV1k`, `UkOperator` | no | `shell.Shell.reduced`, `ion.Ion.U`, `ion.Ion.W` | `test_shell.py::test_sum_rule_of_unit_tensors`, `test_shell.py::test_term_tables_against_qlanth` |
| Shells more than half full | per multiplet | `HoleElectronConjugation` | per multiplet | `shell.Shell`, `freeion.hole_conjugate` | `test_shell.py::test_hole_rules_against_direct_construction`, `test_freeion.py::test_hole_conjugation` |
| Stevens operators | `StevensOp`, `LS_StevensOp` | no | through PyCrystalField | `field.stevens_operator`, `field.tesseral_polynomial` | `test_field.py::test_stevens_operators_against_hutchings`, `test_field.py::test_tesseral_polynomials` |
| Stevens factors alpha, beta, gamma, excited multiplets included | ground multiplets (`theta`), ground terms (`LStheta`) | no | tables for ground and excited terms | `ion.Ion.stevens_factors` (computed for every multiplet) | `test_ion.py::test_stevens_factors`, `test_ion.py::test_half_filled_and_excited_factors` |
| A user's own Stevens factors | no | no | no: a second built-in table (`ALT_THET`) | `field.convert` (`theta=`) | `test_field.py::test_every_factor_goes_with_its_own_rank`, `test_parity.py::test_multiplets_with_their_own_factors_are_fitted_together` |

## Symmetry and conventions

| Feature | PyCrystalField | qlanth | YouZhiSan | starkfield | Test |
|---|---|---|---|---|---|
| Allowed crystal-field parameters of a point group | no | `CrystalFieldForm` | table per site symmetry | `symmetry.PointGroup.allowed_parameters` | `test_symmetry.py::test_all_32_groups_and_names`, `test_symmetry.py::test_allowed_parameters_against_qlanth` |
| Ties of the cubic groups | no | in `CrystalFieldForm` | yes | `symmetry.PointGroup.constraints` | `test_symmetry.py::test_cubic_ties_match_lea_leask_wolf_and_takegahara` |
| Number of Stark levels, check of a level list | no | no | yes | `symmetry.PointGroup.stark_count`, `fit.levels.LevelFit` (refuses more levels than a multiplet has; fewer are allowed) | `test_symmetry.py::test_stark_counts`, `test_fit_levels.py::test_wrong_input` |
| Conversion between Stevens and Wybourne parameters | `StevensToWybourne`, `WybourneToStevens` | no | no | `field.convert`, `field.CrystalField.to` | `test_field.py::test_stevens_conversion_reproduces_the_hamiltonian`, `test_field.py::test_round_trips` |
| Parameters A_n^m <r^n> that hold for all multiplets | no | no | yes | `field.convert` (`"ar"`) | `test_field.py::test_ar_values_and_errors` |
| Slater and Racah parameters | no | `FtoE`, `EtoF` | no | `freeion.slater_to_racah`, `freeion.racah_to_slater` | `test_freeion.py::test_racah_parameters` |
| Orthogonal free-ion parameters | no | mostly orthogonal set (`FromNonOrthogonalToMostlyOrthogonal`) | no | `freeion.to_orthogonal`, `freeion.from_orthogonal` (E, alpha, beta, gamma, T2, as in qlanth; M^k and P^k are not orthogonalised) | `test_freeion.py::test_orthogonal_parameters` |
| Units | meV | cm^-1 | meV | `field.unit_factor`, `optical.to_wavenumber` (cm^-1 inside; meV, K, GHz, nm at the edges) | `test_field.py::test_units`, `test_optical.py::test_units_and_air` |

## Structures and models of the crystal field

| Feature | PyCrystalField | qlanth | YouZhiSan | starkfield | Test |
|---|---|---|---|---|---|
| CIF reader | `CifFile` | no | through PyCrystalField | `cif.read_cif` | `test_cif.py::test_wyckoff_positions_of_known_structures`, `test_cif.py::test_numbers_quotes_operators_and_special_positions` |
| Coordination shell by neighbour groups, number or distance | `importCIF` | no | through PyCrystalField | `cif.Crystal.neighbours`, `cif.Crystal.environment` | `test_cif.py::test_neighbours_against_brute_force`, `test_cif.py::test_neighbour_arguments` |
| Point group and axes of the site | `FindPointGroupSymOps` | no | through PyCrystalField | `environment.Environment.find_symmetry`, `environment.Environment.choose_axes` | `test_environment.py::test_point_group_and_symmetry_axes` |
| Axes given by the user or by a near symmetry | `findZaxis`, `importCIF` | no | through PyCrystalField | `environment.Environment.choose_axes` | `test_environment.py::test_user_and_inertia_axes`, `test_environment.py::test_shape_axes_of_distorted_polyhedra` |
| Continuous shape measure | `ContinuousShapeMeasure` | no | no | `environment.continuous_shape_measure` | `test_environment.py::test_continuous_shape_measure` |
| Direct and reciprocal lattice coordinates | `lattice` | no | no | `cif.Crystal.cartesian`, `diffraction.reciprocal_lattice` | `test_diffraction.py::test_oblique_cell_and_bad_planes`, `test_cif.py::test_site_distances` |
| Radial integrals and shielding | `RadialIntegral`, `RadialIntegral_TM` | no | no | `radial.radial_integrals`, `radial.shielding_factors` | `test_radial.py::test_published_values_and_units` |
| Spin-orbit constants of transition-metal ions; which ions have data | `checkTMexist` | no | no | `radial.spin_orbit`, `radial.ions` | `test_radial.py::test_trends_of_the_transition_metals` |
| Point charges, rare earths | `Ligands.PointChargeModel` | no | `PCM_Ar`, through PyCrystalField | `ligand_field.point_charge_field` | `test_ligand_field.py::test_cubic_closed_forms`, `test_ligand_field.py::test_against_pycrystalfield` |
| Point charges, transition metals; own radial integrals | `TMPointChargeModel`, `UnknownTMPointChargeModel` | no | no | `ligand_field.point_charge_field` (`rk=`) | `test_parity.py::test_point_charges_around_a_transition_metal` |
| Equivalent ligands with one charge | in `PointChargeModel` | no | no | `ligand_field.point_charge_matrix` (`groups=`), `environment.Environment.equivalent_groups` | `test_ligand_field.py::test_charge_derivative_groups_and_fit` |
| Fit of the ligand charges | `FitCharges` | no | no | `fit.general.fit` | `test_general_fit.py::test_point_charges_from_levels` |
| Transfer of a field to another ion | `rescaleCEF` | no | no | `field.rescale` (the user gives the radial integrals, for example from `radial.radial_integrals`) | `test_field.py::test_rescale` |
| Export and drawing of the ligand cluster | `exportCif`, `plotPCF` | no | drawing, through PyCrystalField | `environment.Environment.to_cif`, `environment.Environment.to_xyz`, `environment.Environment.plot` | `test_environment.py::test_export_round_trip`, `test_environment.py::test_plot` |

## Hamiltonian

| Feature | PyCrystalField | qlanth | YouZhiSan | starkfield | Test |
|---|---|---|---|---|---|
| Crystal field from given parameters | `CFLevels.Bdict`, `CFLevels.newCoeff` | `CrystalField` | `HAM_Eigen` | `hamiltonian.Hamiltonian.solve` | `test_hamiltonian.py::test_multiplet_basis_against_pycrystalfield`, `test_hamiltonian.py::test_levels_against_dieke` |
| A user's own operator or matrix | `CFLevels.Hamiltonian` | no option (the returned matrix is a Mathematica array) | no | `hamiltonian.Hamiltonian` (`extra=`) | `test_spin_dependent.py::test_blocks_agree_with_the_dense_matrix`, `test_spin_dependent.py::test_extra_operators_are_checked` |
| Electrostatic and spin-orbit interaction | spin-orbit in one term (`LS_CFLevels`) | `Electrostatic`, `SpinOrbit` | no | `shell.Shell.scalar` | `test_shell.py::test_electrostatic_energies`, `test_shell.py::test_spin_orbit_lande_rule` |
| Configuration interaction alpha, beta, gamma | no | `ElectrostaticConfigInteraction`, `CasimirG2`, `CasimirSO7` | no | `shell.Shell.scalar` | `test_shell.py::test_free_ion_hamiltonian_against_dieke`, `test_freeion.py::test_orthogonal_parameters` |
| Three-body operators T^i | no | `ThreeBodyTables` | no | `shell.Shell.scalar` | `test_shell.py::test_three_body_operators_are_orthogonal`, `test_shell.py::test_term_tables_against_qlanth` |
| Spin-spin, spin-other-orbit and P^k operators | no | `SpinSpin`, `SOOandECSO` | no | `shell.Shell.scalar` | `test_shell.py::test_spin_spin_against_the_magnetic_dipole_interaction`, `test_shell.py::test_term_tables_against_qlanth` |
| Corrected or historical tables of the magnetic operators | no | option `ChenDeltas` of `MagneticInteractions` | no | `shell.Shell.scalar` (`M0`, or `M0_cw`) | `test_freeion.py::test_carnall_needs_the_crosswhite_operators` |
| Blocks of the Hamiltonian | no | blocks of J and J' (`JJBlockMatrix`) | no | `hamiltonian.Hamiltonian.blocks` (blocks by irrep of the site group) | `test_hamiltonian.py::test_blocks_equal_full_diagonalisation`, `test_symmetry.py::test_blocks_are_minimal` |
| Basis truncated at an energy | no | in `ClassicalFit` | no | `hamiltonian.Hamiltonian` (`truncate=`) | `test_hamiltonian.py::test_truncation_and_its_error_estimate` |
| Free-ion levels | no | `LevelSolver`, `FreeHam` | no | `optical.free_ion_states`, `hamiltonian.Hamiltonian.solve` | `test_freeion.py::test_carnall_levels`, `test_optical.py::test_squared_u_against_carnall_laf3` |
| Zeeman term | `CFLevels.magnetization` | option `IncludeZeeman` of `EffectiveHamiltonian` | no | `hamiltonian.Hamiltonian.solve` (`B=`), `magnetism.zeeman_levels` | `test_hamiltonian.py::test_field_uses_the_full_matrix`, `test_magnetism.py::test_tracking_through_zero_field` |
| Matrices for other programs | no | `ExportToH5`, `ToPythonSparseFunction` | no | `hamiltonian.Hamiltonian.export` (npz, json, and HDF5 if h5py is installed) | `test_export.py::test_round_trip` |
| Symbolic matrix elements | no | `ToPythonSymPyExpression`, `HamTeX` | no | `hamiltonian.Hamiltonian.symbolic` | `test_export.py::test_formulas_evaluate_to_the_matrix` |

## Levels and wave functions

| Feature | PyCrystalField | qlanth | YouZhiSan | starkfield | Test |
|---|---|---|---|---|---|
| Levels above the ground level | `CFLevels.diagonalize` | `IonSolver`, `ShiftedLevels` | yes | `levels.LevelScheme.relative` | `test_freeion.py::test_liyf4_levels`, `test_levels.py::test_multiplets_partition_the_levels` |
| Composition of the states | `printEigenvectors` | `ParseStates`, `ParseStatesByProbabilitySum` | `HAM_Eigen` | `levels.LevelScheme.composition`, `levels.LevelScheme.eigenvector_table` | `test_levels.py::test_composition`, `test_levels.py::test_expectation_and_eigenvector_table` |
| LaTeX tables of levels, states and parameters | `printLaTexEigenvectors`, `printLaTexCEFparams` | `PrettySaundersSLJ` | states, option `LaTeX` | `levels.LevelScheme.to_latex`, `field.CrystalField.to_latex` | `test_levels.py::test_units_and_tables`, `test_field.py::test_crystal_field_checks_and_tables` |
| Expectation values | `gsExpectation` | no | no | `levels.LevelScheme.expectation` | `test_levels.py::test_expectation_and_eigenvector_table` |

## Magnetism and thermodynamics

| Feature | PyCrystalField | qlanth | YouZhiSan | starkfield | Test |
|---|---|---|---|---|---|
| g tensor of a doublet | `gtensor` | no | no | `levels.LevelScheme.g_tensor` | `test_levels.py::test_cubic_doublets`, `test_literature_data.py::test_moull_g_values` |
| g values from the Zeeman splitting | `gtensorzeeman` | no | no | `magnetism.zeeman_levels` | `test_parity.py::test_g_values_from_the_zeeman_splitting` |
| Magnetisation, single crystal and powder | `CFLevels.magnetization` | no | no | `magnetism.magnetization`, `magnetism.powder_magnetization` | `test_magnetism.py::test_brillouin_function`, `test_magnetism.py::test_powder_accuracy` |
| Zero-field susceptibility, by perturbation and by differences | `susceptibilityPert`, `CFLevels.susceptibility` | no | no | `magnetism.susceptibility` | `test_magnetism.py::test_van_vleck_equals_finite_field`, `test_magnetism.py::test_curie_value_and_units` |
| Differential susceptibility dM/dH in a finite field | `CFLevels.susceptibility`, `LS_CFLevels.susceptibilityDeriv` | no | no | `magnetism.susceptibility` (`B=`; for a powder take the difference of `powder_magnetization` at two fields) | `test_magnetism.py::test_differential_susceptibility_of_a_free_multiplet`, `test_magnetism.py::test_differential_susceptibility_is_the_slope_of_the_magnetization`, `test_hamiltonian.py::test_multiplet_basis_against_pycrystalfield` |
| Heat capacity and partition function | `Cp_from_CEF`, `partition_func` | no | no | `magnetism.heat_capacity`, `magnetism.entropy`, `magnetism.partition_function` | `test_magnetism.py::test_schottky_two_levels`, `test_magnetism.py::test_heat_capacity_is_t_ds_dt`, `test_magnetism.py::test_partition_function_two_levels` |

## Optical transitions

| Feature | PyCrystalField | qlanth | YouZhiSan | starkfield | Test |
|---|---|---|---|---|---|
| Magnetic-dipole line strengths, rates and oscillator strengths | no | `MagDipLineStrength`, `MagDipoleRates`, `GroundMagDipoleOscillatorStrength` | no | `optical.Transitions`, `optical.oscillator_strength`, `optical.einstein_a` | `test_optical.py::test_md_oscillator_strength_against_carnall_1968`, `test_optical.py::test_md_emission_rates_against_published` |
| Forced electric-dipole lines between crystal-field levels | no | `EffectiveElectricDipole`, `ElectricDipLineStrength` | no | `optical.dipole_operator`, `optical.Transitions.lines` | `test_optical.py::test_effective_dipole_is_a_polar_vector_of_the_site`, `test_optical.py::test_kramers_selection_rules_d2d` |
| Judd-Ofelt oscillator strengths and squared U^k | no | `LevelElecDipoleOscillatorStrength`, `JuddOfeltUkSquared` | no | `optical.FreeIon.u2`, `optical.fit_judd_ofelt` | `test_optical.py::test_squared_u_against_carnall_laf3`, `test_optical.py::test_judd_ofelt_fit` |
| Line lists and spectra | no | `SpectrumPlot` | no | `optical.absorption_spectrum`, `optical.emission_spectrum` | `test_optical.py::test_spectrum_area`, `test_optical.py::test_polarised_emission_integrates_to_the_rate` |

## Neutron scattering

| Feature | PyCrystalField | qlanth | YouZhiSan | starkfield | Test |
|---|---|---|---|---|---|
| Intensity of a transition | `transitionIntensity` | no | no | `neutron.Neutron.strengths`, `neutron.Neutron.transitions` | `test_neutron.py::test_sum_rule`, `test_neutron.py::test_directions_average_to_the_powder` |
| Powder spectrum with resolution and line width | `neutronSpectrum`, `normalizedNeutronSpectrum` | no | no | `neutron.Neutron.spectrum` | `test_neutron.py::test_against_pycrystalfield`, `test_neutron.py::test_complex_field` |
| A user's own line shape | `neutronSpectrum_customLineshape` | no | no | `neutron.Neutron.spectrum` (`lineshape=`) | `test_neutron.py::test_spectrum_options` |
| Dependence on Q: form factor and Debye-Waller factor | `neutronSpectrum2D`, `RE_FormFactor` | no | no | `neutron.Neutron.sqw`, `formfactor.form_factor` | `test_neutron.py::test_spectrum_options`, `test_formfactor.py::test_dipole_approximation_against_pycrystalfield` |
| Form factors of 3d ions | data files, not connected to the spectra | no | no | `formfactor.form_factor` | `test_formfactor.py::test_lande_factors_and_d_ions` |
| Nuclear structure factors | `CifFile.StructureFactor` | no | no | `diffraction.structure_factor` | `test_diffraction.py::test_diamond`, `test_diffraction.py::test_absorbing_crystal_without_inversion` |
| Multiple Bragg scattering | `CifFile.MultipleScattering` | no | no | `diffraction.multiple_scattering` | `test_diffraction.py::test_multiple_scattering_by_hand`, `test_diffraction.py::test_forbidden_reflection_of_diamond` |

## Phonons

| Feature | PyCrystalField | qlanth | YouZhiSan | starkfield | Test |
|---|---|---|---|---|---|
| Levels coupled to a phonon | one mode with 0 or 1 quantum (`CEF_Phon_obj`) | no | no | `phonon.VibronicModel` (several modes, any number of quanta) | `test_phonon.py::test_displaced_oscillator`, `test_phonon.py::test_levels_and_spectrum_against_pycrystalfield` |
| Crystal-field and phonon spectra of the coupled system | `normalizedCEFNeutronSpectrum`, `PhononNeutronSpectrum` | no | no | `phonon.VibronicModel.neutron`, `phonon.VibronicModel.phonon_spectrum` | `test_phonon.py::test_neutron_sum_rule`, `test_phonon.py::test_phonon_spectrum` |
| Coupling from a phonopy calculation | `DFT_phonon_CEF` | no | no | `phonon.read_phonopy`, `phonon.coupling_from_displacement` | `test_phonon.py::test_read_phonopy`, `test_phonon.py::test_displacement_against_pycrystalfield` |
| Fit of the phonon energy and the coupling | `CEF_Phon_obj.fitdata` | no | no | `fit.general.fit` | `test_parity.py::test_phonon_energy_and_coupling_are_fitted` |

## Fits

| Feature | PyCrystalField | qlanth | YouZhiSan | starkfield | Test |
|---|---|---|---|---|---|
| Fit of levels of several multiplets | no | `ClassicalFit` | yes, without mixing between multiplets | `fit.levels.LevelFit` | `test_fit_levels.py::test_planted_erbium_without_a_start`, `test_fit_levels.py::test_planted_parameters_without_a_start` |
| Fit in orthogonal parameters | no | `MostlyOrthogonalFit` | no | `fit.general.fit` with `freeion.from_orthogonal` in the residual. Without bounds and with the whole set free the best fit is the same as in F^k, alpha, beta, gamma, T2; otherwise it is not | `test_general_fit.py::test_fit_in_orthogonal_parameters` |
| Fit of any data with a user's cost | `CFLevels.fitdata`, `makeFitFunction` | no | no | `fit.general.fit`, `fit.general.joint` | `test_general_fit.py::test_orbital_reduction_from_susceptibility_and_joint_fit` |
| Global search | `fitdata_GlobalOpt` (basin hopping) | `SimulatedAnnealingSolver`, in `qalculations.m` (Er and Nd, within 1 % of a stored solution read from a fixed path) | random starts, then basin hopping and annealing | `fit.levels.LevelFit.fit` (multistart and others; `fit.certify.certify` gives a lower bound of chi2 over the box) | `test_fit_levels.py::test_other_searches`, `test_certify.py::test_minimum_equals_best_of_many_local_fits` |
| Search for a set time, on all processor cores | no | `maxTimeInMin` of `SimulatedAnnealingSolver` (one core, limits as above) | `MCTIME` times the random first stage, one worker on each core; basin hopping and annealing then run to their end | `fit.levels.LevelFit.fit` (`max_seconds=`, `workers=`; it ends earlier when `n_starts` are done) | `test_general_fit.py::test_time_limit_of_a_search`, `test_general_fit.py::test_two_workers_give_the_result_of_one`, `test_fit_levels.py::test_workers_and_time_limit_of_level_fits` |
| Fixed parameters, ratios and ties | fixed values, in `makeFitFunction` | `constraints` (replacement rules) of `ClassicalFit`; `caseConstraints` holds those for LaF3 | cubic ties only; a parameter not listed is zero | `fit.levels.LevelFit` (`fixed=`, `ties=`), `freeion.apply_ratios` | `test_fit_levels.py::test_ties_to_free_and_fixed_parameters`, `test_freeion.py::test_ratio_rules` |
| Bounds | no | `Constrainer` gives ranges, which no function of the package calls; `ClassicalFit` and `MostlyOrthogonalFit` take none; `SimulatedAnnealingSolver` stays within 1 % of its start; `FreeIonSolver` has fixed lower limits | `BOUNDS` | `fit.levels.LevelFit` (`bounds=`) | `test_fit_levels.py::test_bound_is_reported` |
| Assignment of observed to calculated levels, missing levels, labels | no | `FlowMatching`, `GreedyMatching`, `energyAndLabelCostFunTemplate` | sorted energies, `None` for a missing one | `fit.assign.assign_levels` | `test_assign.py::test_matches_brute_force`, `test_fit_levels.py::test_missing_level_is_found`, `test_fit_levels.py::test_irrep_labels_change_the_assignment` |
| Common shift of the energies | no | option `AddConstantShift` of `ClassicalFit` | no: energies are counted from the first observed level of each multiplet | `fit.levels.LevelFit` (`offset=`) | `test_assign.py::test_complete_levels_with_a_common_shift`, `test_assign.py::test_offset_per_multiplet_and_missing_levels`, `test_general_fit.py::test_orbital_reduction_from_susceptibility_and_joint_fit` |
| Errors of fitted parameters | not part of the package | `EllipsoidBoundingBox`, in `ClassicalFit` | no | `fit.result.FitResult.errors`, `fit.uncertainty.profile`, `fit.uncertainty.bootstrap`, `fit.uncertainty.mcmc` | `test_uncertainty.py::test_level_fit_all_methods_agree`, `test_uncertainty.py::test_coverage_and_cramer_rao_bound` |
| Report: parameters, observed and calculated levels | parameters and chi2 | yes | yes | `fit.result.FitResult.summary`, `fit.result.FitResult.table` | `test_fit_levels.py::test_reports` |
| Progress of a running fit | no | `ProgressNotebook` | no | `fit.levels.LevelFit.fit` (`callback=`) | `test_fit_levels.py::test_reports` |

## Input, output and pictures

| Feature | PyCrystalField | qlanth | YouZhiSan | starkfield | Test |
|---|---|---|---|---|---|
| Command line | no | no | script with an input file | `cli.main` (`starkfield`, or `python -m starkfield`) | `test_cli.py::test_levels`, `test_cli.py::test_as_a_program` |
| Text file with ion, site symmetry, bounds and levels | no | no | yes | `io.load_problem`, `io.template` (own format; the files of YouZhiSan are not read) | `test_io.py::test_text_problem`, `test_cli.py::test_template` |
| Measured spectra and maps from text files | `importfile`, `importGridfile` | no | no | `io.read_columns`, `io.read_map` | `test_io.py::test_read_columns`, `test_io.py::test_read_map` |
| Background through given points | `backgroundfunction` | no | no | `io.background` | `test_io.py::test_background` |
| Level diagram, observed and calculated | no | `EnergyLevelDiagram` | yes | `plot.plot_levels` | `test_plot.py::test_level_diagram` |
| Picture of a spectrum | no | `SpectrumPlot` | no | `plot.plot_spectrum` | `test_plot.py::test_spectrum_and_map` |
| Lines drawn in the colour of their wavelength | no | `WaveToRGB` | no | `plot.wavelength_color`, as the third entry of `sticks` in `plot.plot_spectrum` | `test_plot.py::test_colour_of_a_wavelength` |
| Picture of the Hamiltonian matrix | no | `HamiltonianMatrixPlot` | no | `plot.plot_matrix` | `test_plot.py::test_matrix` |
| Typesetting and notebook helpers | no | `LabeledGrid`, `AutoGraphicsGrid`, `HelperNotebook` | no | no: they belong to the Mathematica notebook | - |
| Rounding a value to its error | no | `RoundValueWithUncertainty` | no | `fit.result.FitResult.to_latex` (two significant digits of the error) | `test_general_fit.py::test_latex_shows_two_digits_of_the_error` |

## Stored data and examples

| Feature | PyCrystalField | qlanth | YouZhiSan | starkfield | Test |
|---|---|---|---|---|---|
| Parameters of lanthanides in LaF3 | no | `LoadLaF3Parameters`, `LoadCarnall` | no | `freeion.free_ion`, `freeion.crystal_field` | `test_freeion.py::test_carnall_levels` |
| Parameters of lanthanides in LiYF4 | no | `paramsChengLiYF4` | no | `freeion.literature_set` | `test_freeion.py::test_liyf4_parameters`, `test_freeion.py::test_liyf4_ratios_and_operators`, `test_freeion.py::test_liyf4_printed_g`, `test_freeion.py::test_liyf4_set_against_qlanth` |
| Measured levels from the literature | in the examples | LaF3 and LiYF4 | 19 publications | 20 files in `examples/literature`, plain JSON for the scripts in `examples` (no loader; they are data sheets, not problem files for `io.load_problem`). The LaF3 levels are not among them | `test_literature_data.py::test_format`, `test_literature_data.py::test_capobianco_calculated_levels` |
| Worked examples | notebooks and scripts | notebooks | input files | 20 scripts in `examples`, each repeating a published analysis or calculation; results in `docs/literature.md` and the tutorials | `test_examples.py::test_tm_caf2` |

## Where results can differ

These points matter when you compare numbers. They were read in the source of the versions above, and
later versions may differ.

- **PyCrystalField, neutron intensities of complex states.** In the one-multiplet class `CFLevels`,
  `transitionIntensity`, `neutronSpectrum`, `normalizedNeutronSpectrum`, the two methods ending in
  `_customLineshape` and, through them, the two ending in `2D` use the real part of the eigenvectors.
  That is exact when the Hamiltonian is real, as it is without parameters of negative m. For lower
  symmetries the intensities then depend on the choice of axes; starkfield uses the complex vectors
  (`test_neutron.py::test_complex_field`). In the one-term class `LS_CFLevels`, `neutronSpectrum` and
  `normalizedNeutronSpectrum` use the complex vectors, but keep only the 12 lowest states.
- **PyCrystalField, Debye-Waller factor.** The spectra that take a mean-square displacement u^2
  multiply by exp(+Q^2 u^2/3). The usual factor for the intensity is exp(-Q^2 u^2/3). starkfield uses
  exp(-Q^2 `msd`), where `msd` is the displacement along one axis, u^2/3
  (`test_neutron.py::test_spectrum_options`).
- **PyCrystalField, phonons.** The phonon space has two states, 0 and 1 quantum, which suits weak
  coupling. The operator Jy enters through its real part, which is zero, so the y polarisation is
  missing (`test_phonon.py::test_levels_and_spectrum_against_pycrystalfield`).
- **qlanth, ratios of the LiYF4 set.** The data file `chengLiYF4.m` holds M0 and P2 only. The LiYF4 fit
  in `qalculations.m` (`FitLiYF4`) ties M2 = 0.56 M0, M4 = 0.38 M0, P4 = 0.75 P2 and P6 = 0.5 P2, as
  the paper does (p. 1049); `ClassicalFit` by default takes M4 = 0.31 M0, P4 = 0.5 P2 and P6 = 0.1 P2.
  starkfield uses the paper's ratios for this set.
- **qlanth, orthogonal operators.** The option `OperatorBasis -> "Orthogonal"` is documented as not
  implemented. The mostly orthogonal set is available and is the one that starkfield converts to and
  from.
- **YouZhiSan, multiplets.** Each multiplet is fitted on its own, without mixing between multiplets.
  starkfield mixes all states by default. Use `Ion(..., basis="multiplet")` to compare the two.
- **YouZhiSan, zero of each multiplet.** No shift is fitted. Observed energies are counted from the
  first observed level of the multiplet, and calculated ones from the level at the same position, so
  the error of that one level enters every other difference. starkfield can fit a shift per multiplet
  (`offset="multiplet"`), which treats all levels alike.
