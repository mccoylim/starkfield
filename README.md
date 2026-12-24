# starkfield

starkfield computes the crystal-field levels, spectra and magnetic properties of open-shell ions
(4f, 5f, 3d, 4d, 5d) in a Python package that needs only numpy and scipy. It fits the parameters to
measured data and reports their uncertainties and correlations. For level fits with a few
parameters it can also bound chi-square from below, which shows whether a fit is the global minimum.

## Install

It needs Python 3.10 or later. starkfield is not on PyPI; install it from a checkout:

```
pip install .              # numpy and scipy only
pip install ".[plot]"      # with matplotlib
pip install ".[hdf5]"      # with h5py, for HDF5 export
```

Reading phonopy files also needs PyYAML.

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

The fit is certified and still wrong about the g value: EPR gives g_par = 3.137 (Sattler and
Nemarich 1971, quoted by Kulpa). See the limits below. Changing the sign of both B44 and B64 gives
the same levels.

There is also a command line: `starkfield template --out yb.txt`, then `starkfield levels yb.txt`;
`starkfield --help` lists the other commands.

## What is in it

| Task | Modules |
|---|---|
| Ions, operators, l^n shells, symmetry of the site | `ion`, `shell`, `symmetry` |
| Parameter conventions, published free-ion sets | `field`, `freeion` |
| Levels and wave functions, g tensors, magnetisation, susceptibility, heat capacity | `hamiltonian`, `levels`, `magnetism` |
| Fits of levels, intensities, field maps or your own data; errors; certificates | `fit` |
| Optical lines (magnetic and electric dipole, Judd-Ofelt), neutron spectra | `optical`, `neutron` |
| Strain, stress and electric fields | `response` |
| EPR: resonance fields, field-swept and powder spectra | `epr` |
| Hyperfine levels, spin Hamiltonians, clock transitions | `hyperfine` |
| Structures: CIF files, ligands, point charges, superposition model | `cif`, `environment`, `ligand_field` |
| Coupling to phonons, nuclear diffraction | `phonon`, `diffraction` |
| Problem files, matrix export, command line, plots | `io`, `export`, `cli`, `plot` |

## Where to read on

- [Manual](docs/manual.tex) (LaTeX source; its fonts are in TeX Live, collection fontsextra)
- Tutorials: [levels](docs/tutorial_levels.md), [fits](docs/tutorial_fit.md)
- [Conventions](docs/conventions.md): units, operators, parameter names
- [Published analyses repeated](docs/literature.md), with the scripts in `examples/`
- [Comparison with PyCrystalField, qlanth and YouZhiSan](docs/parity.md), feature by feature
- [What is proved to be optimal](docs/optimality.tex)
- [Run time and memory](benchmarks/README.md), including where starkfield is slower

## How results are checked

The tests compare with closed forms, sum rules, published numbers and independent routes. Tests
marked `crosscheck` compare with dieke, PyCrystalField and the tables of qlanth, and need them
installed. Run `pip install -e ".[test]"`, then `python -m pytest`; `-m slow` selects the long
tests.

## Limits to know before trusting a fit

- A certificate is about one model, data set, assignment of levels and weights, inside the stated
  region. It does not say that the model is right, as the example shows. It is computed in double
  precision, not interval arithmetic, and is practical for up to about 5 or 6 free parameters.
- Without a certificate, the best fit is only the best one found. In the example many of the local
  fits end in other minima.
- Levels alone often do not fix the field. Very different wave functions can give the same energies.
  Check g values, intensities or other data, and read the warnings in `result.summary()`.
- Error bars are linearised. `starkfield.fit.uncertainty` has profile likelihood, bootstrap and
  MCMC. With as many data as parameters, a fit does not test the model.
- With `offset="ground"` the level at zero is exact. If it was measured like the others, give it
  its own `sigma`: the default `offset="auto"` then uses `"common"`. Without that
  `sigma` it uses `"ground"`, and the errors of a measured zero come out too small.
- `basis="multiplet"` and `basis="term"` leave out mixing with other states.
- Parameter names mean B^k_q of the operators C^k_q. Printed values in another convention must be
  converted first (`starkfield.field.convert`). Free-ion sets fitted with older operator tables keep
  their own names, such as `M0_cw`.
- Point-charge estimates give signs and orders of magnitude, not parameters to quote.

## Licence and citation

starkfield is distributed under the GNU General Public License, version 3 only (`LICENSE`). Code
and tables from other projects are listed in `THIRD_PARTY_NOTICES.md`. To cite the software, use
`CITATION.cff`; cite also the sources of the data and parameter sets that you use.
