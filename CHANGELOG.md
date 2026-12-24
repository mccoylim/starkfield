# Changelog

## 0.2.0 - unreleased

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

## 0.1.0 - unreleased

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
