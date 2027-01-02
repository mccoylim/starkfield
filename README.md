# starkfield

starkfield computes the crystal-field levels, spectra and magnetic properties of open-shell ions
(4f, 5f, 3d, 4d, 5d) in a Python package that needs only numpy and scipy. It fits the parameters to
measured data and reports their uncertainties and correlations. For level fits with a few
parameters it can also bound chi-square from below, which shows whether a fit is the global minimum.

**If you use starkfield in research, please cite it** in the paper, thesis, talk or data set: M. Lim,
*starkfield* 1.7.0 (2027), https://doi.org/10.5281/zenodo.25807400 (BibTeX on GitHub).

## Install

It needs Python 3.10, numpy 2.0 and scipy 1.15, or later ones:

```
pip install starkfield              # numpy and scipy only
pip install "starkfield[plot]"      # with matplotlib
pip install "starkfield[hdf5,excel,yaml]"   # to read HDF5, Excel and phonopy files
pip install "starkfield[gui]"       # the desktop program
```

## Example

The ground multiplet of Er3+ in LiYF4, with the site symmetry S4 approximated by D2d:

<!-- example -->
```python
from starkfield import Ion, LevelFit

# 4I15/2 levels in cm^-1: S. M. Kulpa, J. Phys. Chem. Solids 36, 1317 (1975)
levels = {"4I15/2": [0, 17.25, 28.97, 55.7, 252, 291, 320, 347]}
ion = Ion("Er3+", basis="multiplet")                     # one J multiplet: no J mixing
fit = LevelFit(ion, levels, "D2d", free=["B20", "B40", "B44", "B60", "B64"])
result = fit.certify(fit.fit())                          # fit, then bound chi2 from below
print(f"rms {result.rms:.2f} cm^-1, global minimum certified: {result.certified}")
for name, value in result.values.items():
    print(f"{name} {value:7.1f} +/- {result.scaled_errors[name]:.1f}")
print(f"ground g_par {result.scheme().g_tensor(0).along([0, 0, 1]):.2f}")
```

<!-- output -->
```
rms 0.70 cm^-1, global minimum certified: True
B20   690.0 +/- 17.6
B40  -956.5 +/- 17.1
B44   798.4 +/- 10.3
B60     2.8 +/- 6.3
B64   577.2 +/- 3.6
ground g_par 1.22
```

The fit is certified and still wrong about the g value: EPR gives g_par = 3.137 (Sattler and Nemarich
1971, quoted by Kulpa). See the limits below. Changing the sign of both B44 and B64 gives the same levels.

There is also a command line: `starkfield template --out yb.txt`, then `starkfield levels yb.txt`;
`starkfield --help` lists the other commands. A language model should begin with `starkfield guide`.
With `--json` each result says first what it may be used for, and a question, such as the unit of a
column, comes with its possible answers. Check numbers yourself before you publish them. A chat app
that cannot run commands needs [the connector](https://github.com/mccoylim/starkfield/blob/main/docs/llm.md): `pip install "starkfield[mcp]"`.

## Data of every kind

- One fit to level energies, optical and neutron spectra, magnetisation, susceptibility, heat
  capacity, g values, line positions in a field (assigned or not), EPR fields and EPR spectra
  together. The result says what it determines, which data sets the model misses and what each set
  fixes ([how far to trust that](https://github.com/mccoylim/starkfield/blob/main/docs/data_fit_checks.md)).
- Measurement files are read by format, and a recipe says what the columns mean. A project file lists
  them; `starkfield report project.json` fits it and writes an HTML report and the script that
  repeats the fit ([tutorial for your own instrument](https://github.com/mccoylim/starkfield/blob/main/docs/tutorial_lab.md)).
- `starkfield new` starts a project from a CIF file, published parameters or levels, and says what it assumed.
- Before a fit, `starkfield fit` names data that look wrong for the ion. After a misfit, `--explain`
  tries the known mistakes of units, columns and amounts; it misses some.
- `starkfield predict` shows what the next measurement would see, with a band for the uncertainty of
  the parameters, and a range where nothing fixes x ([tutorial](https://github.com/mccoylim/starkfield/blob/main/docs/tutorial_predict.md)).
- [The same in a window](https://github.com/mccoylim/starkfield/blob/main/docs/gui.md): `starkfield gui`.

## What is in it

| Task | Modules |
|---|---|
| Ions, operators, l^n shells, symmetry of the site | `ion`, `shell`, `symmetry` |
| Parameter conventions, published free-ion sets | `field`, `freeion` |
| Levels and wave functions, g tensors, magnetisation, susceptibility, heat capacity | `hamiltonian`, `levels`, `magnetism` |
| Fits of levels, data of every kind, intensities, field maps or your own data; errors; certificates | `fit` |
| Data files, recipes, reports, the desktop program | `readers`, `recipe`, `report`, `gui` |
| Start of a project; what a measurement would show | `prepare`, `predict` |
| Optical lines (magnetic and electric dipole, Judd-Ofelt), neutron spectra | `optical`, `neutron` |
| Strain, stress and electric fields; coupling to phonons | `response`, `phonon` |
| EPR: resonance fields, field-swept and powder spectra | `epr` |
| Hyperfine levels, spin Hamiltonians (calculated or from a paper) | `hyperfine` |
| Clock transitions (ZEFOZ), spin and optical, with width under field noise | `clock` |
| Strengths, branching and cyclicity of the optical lines between hyperfine levels | `hyperfine_lines` |
| Nuclei around the ion, echo modulation, the T2 limit they set; hole burning; memory and cavity formulas | `nuclei`, `coherence`, `holes`, `memory` |
| Echo of an ion that is not frozen (clock transitions, zero-field singlets); echo and diffusion from other dopants | `clock_echo`, `dopants` |
| Spin-lattice relaxation (T1), with or without nuclear spin; fits of measured rates; how far a rate can be trusted | `relaxation`, `rate_fit`, `grade` |
| Published parameter sets with source and status | `library` |
| Structures: CIF files, ligands, point charges, superposition model, nuclear diffraction | `cif`, `environment`, `ligand_field`, `diffraction` |
| Problem and project files, export of matrices and to QuTiP and EasySpin, command line, plots | `io`, `export`, `cli`, `plot` |

## Where to read on

- [Manual](https://github.com/mccoylim/starkfield/blob/main/docs/manual.tex) (LaTeX source; its fonts are in TeX Live, collection fontsextra)
- Tutorials: [levels](https://github.com/mccoylim/starkfield/blob/main/docs/tutorial_levels.md), [fits](https://github.com/mccoylim/starkfield/blob/main/docs/tutorial_fit.md),
  [predictions](https://github.com/mccoylim/starkfield/blob/main/docs/tutorial_predict.md), [relaxation and diffusion rates](https://github.com/mccoylim/starkfield/blob/main/docs/tutorial_rates.md),
  [from a paper to a quantum memory](https://github.com/mccoylim/starkfield/blob/main/docs/tutorial_memory.md), [from a crystal structure to a T2 limit](https://github.com/mccoylim/starkfield/blob/main/docs/tutorial_surroundings.md)
- [Conventions](https://github.com/mccoylim/starkfield/blob/main/docs/conventions.md): units, operators, parameter names
- [Published analyses repeated](https://github.com/mccoylim/starkfield/blob/main/docs/literature.md), with the scripts in `examples/`
- [Comparison with PyCrystalField, qlanth and YouZhiSan](https://github.com/mccoylim/starkfield/blob/main/docs/parity.md), feature by feature
- [What is proved to be optimal](https://github.com/mccoylim/starkfield/blob/main/docs/optimality.tex)
- [Run time and memory](https://github.com/mccoylim/starkfield/blob/main/benchmarks/README.md), including where starkfield is slower

## How results are checked

The tests compare with closed forms, sum rules, published numbers and independent routes. Tests
marked `crosscheck` compare with dieke, PyCrystalField and the tables of qlanth, and need them
installed. Run `pip install -e ".[test]"`, then `python -m pytest`; `-m slow` selects the long tests.

## Limits to know before trusting a fit

- A certificate is about one model, data set, assignment of levels and weights, inside the stated
  region. It does not say that the model is right, as the example shows. It is computed in double
  precision, not interval arithmetic, and is practical for up to about 5 or 6 free parameters.
- Without a certificate, the best fit is only the best one found. In the example many of the local
  fits end in other minima. Unassigned line lists of Er3+ in a field are usually not solved.
- Levels alone often do not fix the field. Very different wave functions can give the same energies.
  Check g values, intensities or other data, and read the warnings in `result.summary()`.
- Error bars are linearised (`starkfield.fit.uncertainty` has profile likelihood, bootstrap and
  MCMC), and with bulk data and level energies a smooth error of the model can leave them too small.
  A prediction band holds the uncertainty of the parameters only and can be much too narrow.
- With `offset="ground"` the level at zero is exact. If it was measured like the others, give it
  its own `sigma`: the default `offset="auto"` then uses `"common"`. Without that
  `sigma` it uses `"ground"`, and the errors of a measured zero come out too small.
- The joint fit (`DataFit`) takes one ion on one site, with no interaction between ions; field maps
  are a fit of their own (`starkfield.fit.infield`). Line positions and EPR spectra leave out
  hyperfine structure; lifetimes and branching ratios are not data of the joint fit.
- A result "failed" cannot tell a wrong ion or point group from an error of the model, and a wrong
  ion or group often passes without any misfit.
- `basis="multiplet"` and `basis="term"` leave out mixing with other states.
- Parameter names mean B^k_q of the operators C^k_q. Printed values in another convention must be converted
  first (`starkfield.field.convert`). Free-ion sets fitted with older operator tables keep their own names, such as `M0_cw`.
- Point-charge estimates give signs and orders of magnitude, not parameters to quote.
- A calculated rate comes with the factor within which it is expected to hold; errors of the level energies are not in it.

## Licence and citation

Copyright (C) 2026 McCoy Lim. GNU General Public License, version 3 only (`LICENSE`); code and
tables from other projects are listed in `THIRD_PARTY_NOTICES.md`. `CITATION.cff` has the citation
for reference managers. Cite also the sources of the data and parameter sets that you use.
