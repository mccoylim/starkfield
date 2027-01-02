# Conventions

One page to look things up. The [manual](manual.tex) explains the same in words. The numbers on this
page come from the code blocks, which the test suite runs.

## Hamiltonian

    H = sum_p p O_p  +  sum_kq B^k_q C^k_q  +  mu_B B.(k L + g_s S)

| Item | Convention |
|---|---|
| Tensor operators | `C^k_q = sqrt(4 pi/(2k+1)) Y_kq` summed over the open-shell electrons, Condon-Shortley phases |
| Negative q | `B^k_{-q} = (-1)^q conj(B^k_q)`. Only `q >= 0` is given: `B44` is the real part, `B44i` the imaginary part |
| States | `\|S L J M>`, levels in the order of `Ion.levels`, `M` ascending |
| Time reversal | `Theta \|J M> = (-1)^(J-M) \|J -M>` |
| More than half full | published parameters are used as printed; the sign rules for holes are inside the operators |
| Irrep labels | full site operations, parity `(-1)^(n l)` included: `E1/2u` for Er3+ in `Oh` |
| Zeeman term | electron moment `mu = -mu_B (k L + g_s S)`, `g_s = 2.00231930436`, `k` the orbital reduction factor (1) |

`k` acts on the moment alone: the Zeeman term, g values, magnetisation (also susceptibility and heat capacity in
a field), neutron and magnetic-dipole light intensities and EPR. The magnetic hyperfine operator `N = L - (dipolar
part)` takes no `k`: the orbital hyperfine term has its own radial factor `<r^-3>`, which `r3` scales, and the
`k` of the Zeeman term is not the same number.

## Names of crystal-field conventions

The field of the example is `B^4_3 = 496 cm^-1` alone, on the 2F7/2 multiplet of Yb3+. The last column
is this number in each convention. Odd q shows the sign that papers disagree on.

| Name | Term in H for q > 0 | B^4_3 = 496 cm^-1 becomes |
|---|---|---|
| `starkfield` | `B (C_q + (-1)^q C_-q) + i B' (C_q - (-1)^q C_-q)`, `B'` = `B43i` | `B43` = 496.0 cm^-1 |
| `carnall` | `B (C_-q + (-1)^q C_q) + i S (C_-q - (-1)^q C_q)` | `B43` = -496.0 cm^-1 |
| `ar` | `A_n^m <r^n>` times the Cartesian polynomial of Hutchings | `A43` = -1467.2 cm^-1 |
| `stevens` | `B_n^m O_n^m`, `B_n^m = theta_n A_n^m <r^n>`, one multiplet | `B43` = 2.5406 cm^-1 |
| `a` | bare `A_n^m`, needs `<r^n>` | `A43` = -12921.5 cm^-1/angstrom^4 |

Between the first two rows all real parts with odd q and all imaginary parts with even q change sign.
`qlanth`, `dieke` and `reid` are other names of `starkfield`, `hutchings` of `ar`. The name
`wybourne` is refused, because papers use it for the first two rows alike.

In the last three rows the imaginary part belongs to the name with `-m` and takes the sign opposite
to that of the real part: `A_n^m <r^n> = (-1)^m lambda_nm Re B^n_m` and `A_n^{-m} <r^n> = -(-1)^m
lambda_nm Im B^n_m` (`lambda_nm` is `starkfield.field.stevens_lambda`), times `theta_n` for
`stevens` and divided by `<r^n>` for `a`. The code below shows this with `B43i` = 496 cm^-1 added to
the field.

```python
from starkfield import Ion
from starkfield.field import convert
from starkfield.radial import radial_integrals

yb = Ion("Yb3+", basis="multiplet")
rk = tuple(radial_integrals("Yb3+").values())             # <r^2>, <r^4>, <r^6> in angstrom^k
for name in ("starkfield", "carnall", "ar", "stevens", "a"):
    print(f"{name:12}", convert({"B43": 496.0, "B43i": 496.0}, "starkfield", name, ion=yb, rk=rk))
```

```text
starkfield   {'B43': 496.0, 'B43i': 496.0}
carnall      {'B43': -496.0, 'S43': 496.0}
ar           {'A43': -1467.187786208705, 'A4-3': 1467.187786208705}
stevens      {'B43': 2.5405849111839043, 'B4-3': -2.5405849111839043}
a            {'A43': -12921.49043622062, 'A4-3': 12921.49043622062}
```

## Axes and rotations

- z is the main axis of the site; x lies on a two-fold axis or in a mirror plane, except for D3 in the
  default setting, whose two-fold axis is along y. The other settings are listed in
  `starkfield.symmetry`, and `axes` of `levels --json` says where x, y, z lie for the group at hand.
- `rotate(params, R)` turns the field and leaves the axes: `V'(r) = V(R^-1 r)`.
- Euler angles `(alpha, beta, gamma)` in radians mean `R = Rz(alpha) Ry(beta) Rz(gamma)`.
- A turn by `alpha` about z multiplies `B^k_q` by `exp(-i q alpha)`: 45 degrees reverses `B44` and
  `B64`, 180 degrees reverses `B43` and `B63`.

```python
from math import pi
from starkfield.field import rotate

print({name: round(value, 6) for name, value in rotate({"B44": 100.0}, (pi / 8, 0, 0)).items()})
print({name: round(value, 6) for name, value in rotate({"B43": 100.0}, (pi, 0, 0)).items()})
print({name: round(value, 6) for name, value in rotate({"B20": 100.0}, (0, pi / 2, 0)).items()})
```

```text
{'B44i': -100.0}
{'B43': -100.0}
{'B20': -50.0, 'B22': 61.237244}
```

### Settings that the name does not state

`D2d`, `D3h`, `D3`, `C3v` and `D3d` have two settings, which allow different intensity parameters `A^lambda_tp`.
Where these are used and the name does not state the setting, a warning says which one is taken, for `D2d`:

> Site group D2d without its axis setting: x is taken along a two-fold axis ("-42m"). If x lies in a mirror
> plane in your axes, give "-4m2". Levels and g values are the same either way; polarised intensities and
> directions in the xy plane are not.

The setting is stated by the symbol: the second position is the x direction. `-42m`, `-4m2`; `-62m`, `-6m2`;
and for the trigonal groups `312` or `321` (D3), `31m` or `3m1` (C3v), `-31m` or `-3m1` (D3d), of which the first
of each pair is the default (two-fold axis or mirror normal along y).

A published case: the crystal field of Nd3+ in YVO4 of F. G. Anderson et al., Phys. Rev. B 50, 14802 (1994),
Table IV, has x in a mirror plane. The ratio `R` of the two pi lines from the split ground doublet, at
0.31 T and 45 degrees to c, is printed as 0.270 and measured as 0.29(2) (arXiv:1002.2917, p. 4; computed there
from another parameter set). J mixing leaves a weak dependence on the values of `A^lambda_tp`: for 300 random sets
the middle value is 0.270 and nine in ten lie between 0.269 and 0.273. With the wrong setting the middle value is 0.83:

```python
import numpy as np
from starkfield import Hamiltonian, Ion, free_ion
from starkfield.optical import Transitions, expand_intensity, intensity_basis

field_cm = {"B20": -141, "B40": 616, "B60": -1158, "B44": 1008, "B64": -285}
nd = Hamiltonian(Ion("Nd3+"), "D2d").solve({**free_ion("Nd3+"), **field_cm})
y1 = int(nd.degeneracy[:nd.multiplet("4F3/2").indices[0]].sum())        # first state of Y1
B = 0.31 * np.array([np.sin(np.pi / 4), 0, np.cos(np.pi / 4)])          # tesla
rng = np.random.default_rng(0)
for symbol in ("-4m2", "D2d"):
    A = expand_intensity({n: 1e-11 * rng.normal() for n in intensity_basis(symbol)}, symbol)
    pi = Transitions(nd, A=A, group=symbol).zeeman(B).ed[2, y1]         # E along c
    print(f"{symbol:5} R = {abs(pi[1] / pi[0])**2:.3f}")
```

```text
-4m2  R = 0.270
D2d   R = 0.825
```

## Units

| Quantity | Unit |
|---|---|
| energies, `B^k_q`, free-ion parameters | cm^-1 |
| hyperfine energies and tensors | GHz (E/h); field slopes GHz/T = MHz/mT, curvatures GHz/T^2 = kHz/mT^2 |
| neutron energy transfer | meV; cross-sections mb/sr per ion, spectra mb/sr/meV |
| field, temperature, angle, length | T, K, rad, angstrom |
| magnetisation | mu_B per ion |
| susceptibility | emu/mol (cm^3/mol), or m^3/mol with `units="si"` |
| heat capacity, entropy | J/(mol K) |
| quadrupole moment, nuclear moment | barn, mu_N |
| `A^lambda_tp`; `Omega_lambda` | cm; cm^2 |

```python
from starkfield.constants import GHZ, K_B, MEV, MU_B

print(f"1 meV = {MEV:.4f} cm^-1, 1 K = {K_B:.5f} cm^-1, 1 cm^-1 = {1 / GHZ:.4f} GHz")
print(f"mu_B = {MU_B:.6f} cm^-1/T = {MU_B / GHZ:.4f} GHz/T")
```

```text
1 meV = 8.0655 cm^-1, 1 K = 0.69503 cm^-1, 1 cm^-1 = 29.9792 GHz
mu_B = 0.466864 cm^-1/T = 13.9962 GHz/T
```

## g values

A doublet has `H = mu_B B.g.S` with `S = 1/2`. Only `g g^T` can be observed, and for a Kramers doublet the
sign of `det g`. `g_tensor(i).values` are the principal `|g|`, ascending, and `.signed` is `g_x g_y g_z` with its sign. A
positive `g` means that the state with moment along the field, the lower one, has `S` against the field. The
free ion shows the sign: a doublet of pure `M = +-1/2` has `g_z = g_J > 0`.

```python
from starkfield import Hamiltonian

print("g_J of 2F7/2:", round(yb.lande_g(), 4))
doublet = Hamiltonian(yb, "D2d").solve({"B20": 500.0}).g_tensor(0)      # M = +-1/2 lowest
print(doublet.values.round(3), round(doublet.signed, 2))
```

```text
g_J of 2F7/2: 1.1432
[1.143 4.573 4.573] 23.9
```

## Hyperfine terms

    H = mu_B B.g.S + I.A.S + I.Q.I - mu_N g_n B.I

- The first index of `g` belongs to the field and that of `A` to the nuclear spin. Papers that write `S.A.I`
  print the transpose.
- `g_n = mu/I` has the sign of the nuclear moment, and the nuclear Zeeman term has a minus sign.
- `A` changes sign with the nuclear moment: 171Yb and 173Yb show both cases. `Q` is symmetric and traceless.

Terms of rank 3 and 4 in `I` (`octupole`, `hexadecapole` of `SpinHamiltonian`, GHz like `A`; zero when `None`):

    H_3 = sum_aq octupole[a, q] S_a O_3q(I),    H_4 = sum_q hexadecapole[q] O_4q(I)

| Item | Convention |
|---|---|
| `O_kq` | `O_k0 = C_k0`, `O_kq = C_kq + (-1)^q C_k,-q`, `O_kqi = i (C_kq - (-1)^q C_k,-q)`, `C_kq` the Racah tensor of `I` with `C_kk = (-1)^k sqrt((2k)!)/(2^k k!) I+^k` |
| Order | `0, 1, 1i, ..., k, ki`: the order and phases of `B{k}{q}`, `B{k}{q}i` of the crystal field |
| `octupole[a, q]` | `a` = x, y, z of `S`; 3 x 7; needs `I >= 3/2` and a doublet |
| `hexadecapole[q]` | 9 numbers; needs `I >= 2` |
| `rotated(R)` | turns both with the ion; `S` keeps its axes |

```python
from starkfield.hyperfine import isotope, spin_hamiltonian

ground = Hamiltonian(yb, "D2d").solve({"B20": 500.0})
for name in ("171Yb", "173Yb"):
    tensors = spin_hamiltonian(ground, 0, name)
    print(name, "g_n =", round(isotope(name).g_n, 4), " g_z =", round(tensors.g[2, 2], 3),
          " A_z =", round(tensors.A[2, 2], 3), "GHz")
```

```text
171Yb g_n = 0.9846  g_z = 1.143  A_z = 0.847 GHz
173Yb g_n = -0.2712  g_z = 1.143  A_z = -0.235 GHz
```

### Spin Hamiltonians from a paper

`SpinHamiltonian.from_tensors` takes GHz and GHz/T; papers print MHz and MHz/T.

| Item | Convention |
|---|---|
| `M` | for papers with `H = B.M.I + I.Q.I`: GHz/T, first index the field; `g_n = -M/mu_N` |
| `g`, `A` | first index of `g` the field, of `A` the nuclear spin; `S.A.I` papers print the transposed `A` |
| `principal(values, angles)` | `R diag(values) R^T`, degrees, `R = Rz(a) Ry(b) Rz(c)` active; `passive=True` for `R^T` |
| `rotated(R)` | turns the ion, `r -> R r`, as `field.rotate` (which takes radians); `S` keeps its axes |
| `image(axis)` | the other site of a pair made by a twofold axis; the levels differ for a general field |
| `branching(lower, upper, B)` | rows the lower, columns the upper levels, ascending energy; both of the same site |

A paper prints one of the two subsites, not always the one of its field: compare a printed splitting at a
printed field with `image`. For an electronic singlet, the levels at every field fix a symmetric `M` and `Q` only
up to 8 solutions, `M O` and `O^T Q O` with `O` a sign change along principal axes of `M` (`equivalents`). All have
the same levels, and a linearly polarised RF field drives their lines with the same strengths; those with `det M`
reversed exchange the two circular senses. Their optical branching ratios differ (at `B = 0` the sign of `M` as a
whole does not matter). Tensors from a paper are therefore taken as `signs_known=False`; `match_branching` chooses
among the solutions from a measured table. The common sign of `M` of two states does not show in levels, linear RF
or branching ratios; circularly polarised RF would show it.

```python
from starkfield.hyperfine import SpinHamiltonian, principal

M = principal([0.0118, 0.00475, -0.00583], [-153.2, -68.3, 10.1])        # GHz/T
Q = principal([2.736e-3, -2.736e-3, -12.382e-3], [-171.7, -51.2, 49.4])  # GHz
eu = SpinHamiltonian.from_tensors(I=2.5, Q=Q, M=M)
others = eu.equivalents()
B = (0.3, -0.2, 0.5)
print(len(others), "solutions, largest difference of a level (kHz):",
      round(1e6 * max(abs(o.system().levels(B) - eu.system().levels(B)).max() for o in others), 3))
```

```text
8 solutions, largest difference of a level (kHz): 0.0
```

### Records of the library

`library.load(id)` returns numbers as printed. The record builds the objects from them by its field `recipe`, so
that no rotation, sign or unit is written by hand. A warning names every choice that the paper does not make.

| Call | Result |
|---|---|
| `spin_hamiltonian(g_n=None)` | `SpinHamiltonian`, GHz and GHz/T, axes of `record.frame`; `g_n`: the printed value, else from `isotope` (also where the paper neglects the term); none where the paper prints M; `octupole` and `hexadecapole` where the paper fits them |
| `parameters()` | dict in cm^-1 for `Hamiltonian(Ion(record.ion), record.point_group).solve`; M2, M4, P4, P6 from the LaF3 ratios |
| `axis("C2")`, `axis("D1")`, `axis("D2")` | unit vector in the frame of what is built; only what the paper prints |
| `crystal_axes()` | rotation with rows D1, D2, b (the nearest rotation of the printed directions): `spin_hamiltonian().rotated(crystal_axes())` |

- D1 and D2 are axes: two papers may choose opposite senses, and both reversed is the other subsite.
- The D1, D2, C2 of arXiv:1711.01814 are orthogonal only to 5e-5, which `rotated` refuses. `crystal_axes()` takes
  the nearest rotation and the log says how far off the printed ones are.
- A recipe is checked when it is used: a wrong name, key or unit raises a `ValueError` with the id of the record.
- The records `*-cawo4-z1-mair2026` leave out the strain term of their paper, which depends on the sample (a warning says so).
- A praseodymium record with undefined Euler angles is built in its principal axes and has no `axis`.
- A crystal-field record of Er3+:Y2SiO5 gives g tensors with xz and yz opposite to the tables of its paper; multiply
  the odd-q parameters by -1 for their orientation.

### Hyperfine data in a joint fit

`HyperfineTransitions` and `SpinTensors` of `starkfield.fit.hyperfine_sets`.

| Item | Convention |
|---|---|
| States | numbered from 0 by ascending energy among all states of the group at that field, equal energies counted each; the assignment follows this order |
| Units | frequencies and errors in MHz unless `unit` says otherwise; `B` in tesla, in the axes of the crystal field |
| `site` | rotation `R`, `r -> R r`, from the ion of the crystal field to the one measured, as `rotated(R)`; the field that ion feels is `R^T B` |
| Tensors | first index of `g` the field, of `A` the nuclear spin; compared after the best rotation of `S`, which takes 3 of the 18 numbers of `g` and `A`. Only distinct numbers are data: a symmetric tensor holds 6, an axial one 2, zeros set by the form or the site symmetry none |
| Signs of a paper | `g`, `g_n` reversed together keep all levels; `A`, `Q` reversed together keep all intervals and reverse their order (exactly only if `octupole` and `hexadecapole` are reversed too; the fit does not compare these two). With `signs_known=False` (default of `from_tensors`) the best of these four is compared and noted, with `True` the signs count. Without `A` among the parts, `det g` does not count, and the sign of `Q` (and of `g_n` in a doublet) is also tried reversed alone, since only `A` could show it; where one of them is taken reversed, a warning says so if the tensors hold an `A` with which their levels are not those of the solution. `g` reversed against a `g_n` of the sign of the nucleus changes the levels at a field (a warning says so) |
| Error of `Q` | one number is that of xy, xz and yz; the diagonal has sqrt(2) times it; the trace is not compared |
| Error of `g`, `A` | of the printed number; one that stands at n places of the tensor (xy = yx, or xx = yy of an axial one) gets sqrt(n) times it at each, so that it counts once |
| Sign of `A` | follows from the nuclear moment. For the lines of a paper with `A > 0` and a negative moment (167Er), state n of the paper, counted from 0, is `2(2I + 1) - 1 - n` |
| `gamma_inf`, `R_Q` | comparing `Q` needs a nucleus with `gamma_inf`; `gamma_inf = 1` switches the lattice off |

### Optical lines between hyperfine levels

`HyperfineLines` of two crystal-field levels, or of two spin Hamiltonians.

| Item | Convention |
|---|---|
| Tables | `[upper, lower]`, states of each group by ascending energy from 0; `branching` has the upper level as row |
| `ed`, `md` | `<u|-D|l>` in cm and `<u|mu|l>/mu_B` of the electrons, as in `Transitions`; the nucleus does not couple to light |
| `from_tensors` | doublets in the states `m_S = -1/2, +1/2` of each tensor's `S`; two singlets take one vector `(3,)` |
| Time reversal | between Kramers doublets: electric `a0 + i a.sigma`, magnetic `i m0 + m.sigma`, real `a0, a, m0, m`, one common phase |
| `frequency` | GHz from `centre`, the crystal-field energy between the lowest levels of the two groups |
| Degeneracy | states closer than 1 kHz (or than rounding) share their strengths evenly |
| `pol`, `k` | a travelling wave; in a standing wave, as in a cavity, `E.d` and `mu.B` add differently |
| Signs | tensors with `signs_known=False` log that the strengths depend on the signs of `g` and the axes of `S` |
| `cyclicity` | `1/(1 - beta)`, `beta` the fraction of the decays of the upper state that returns to the lower level; decay inside the two groups only |
| Reversed field | `strength(E, k, -B)` of a line `i -> f` is `strength(conj(E), -k, B)` of the line of the time-reversed states |

With electric dipole alone, or magnetic alone, `-B` leaves the strengths of linearly polarised light unchanged. With
both they interfere, and only reversing `k` as well restores them.

### Clock points

`clock_points`, `spread` and `draw_tensors`.

| Item | Convention |
|---|---|
| Frequency | spin: `E(upper) - E(lower)`, GHz; optical: from the centre of the line, `E_u - E_l` |
| `lower`, `upper` | states by ascending energy at the field of the point, from 0; optical: of each group |
| `curvature` | second derivative `d2f/dB_a dB_b`, GHz/T^2 = kHz/mT^2; `bend` its largest eigenvalue in size |
| Other units | 1 Hz/G^2 = 0.1 GHz/T^2, 1 kHz/G = 0.01 GHz/T; papers that print half of `bend` exist |
| `width` | standard deviation `sqrt(g.S.g + tr(CSCS)/2)` for field noise of covariance `S` (T^2), static during a measurement; for the noise of the search that of 4000 diagonalised fields where this is off by more than 10 % (`exact`) |
| Spin `strength` | `\|<u\|dH/dB_a\|l>\|` for a = x, y, z, GHz/T: a field `b cos(2 pi f t)` along a has the Rabi frequency `b` times this |
| `perturbations` | Hermitian matrices in GHz per unit in the basis of the system; optical: (lower, upper) |
| `-B` | listed once, `mirrored=True`, where time reversal gives the point there |
| `ring`, `shape` | a direction along which the frequency does not change, and whether the point is one of a `"ring"`, a `"sphere"` or a `"line"` of points; listed once |
| `doubt` | (estimated error in GHz, sentence) where crystal-field levels left out of a second-order system come close, by the rule of `hyperfine_levels`; points with coupling/gap above 0.3 are not listed |
| Bare `g_n` | tensors of a doublet from a paper mostly have the `g_n` of the nucleus alone. The other crystal-field levels change it (167Er3+: principal values of 0.7 to 8 in Y2SiO5 from published fields and of 4 to 17 in CaWO4 from a published field and fits to measured levels, against 0.16), so points away from zero field move or vanish; `notes` says so |
| Zero field | a line between states that split there is listed if it has no slope in any direction; `curvature` is NaN if it depends on the direction other than by one tensor |

## EPR field sweeps

`field_swept_spectrum` returns, for each swept field B, absorption per unit of B with `method="lines"` (area
probability x population difference / \|d nu/dB\| of each resonance) and the sum over all pairs of levels of probability x
population difference x shape(nu - E_j + E_i, `width_GHz`) with `method="fields"`. The two are in the same units: where
the slope and the probability are constant across the width they are the same function. Probability is \|<j\|b1.dH/dB\|i>\|^2
in (GHz/T)^2 and the shape has unit area in GHz. With `T=None` every pair has the population difference 1/dim.

## Refractive index

`n` is the refractive index of the host at the photon energy and `local` the local-field factor of the electric dipole
(`"virtual"` (n^2 + 2)/3, `"empty"` 3 n^2/(2 n^2 + 1), `"none"` 1). Absorption goes as L^2/n (electric) and n (magnetic),
emission as n L^2 and n^3. In a biaxial crystal such as Y2SiO5 `n` is the index for the polarisation of the light: make
one call of `predict`, or of a spectrum, per polarisation with its own `n`. No Sellmeier formula is built in.

## Scattering

- Form factors use `s = Q/(4 pi)` with `Q` in 1/angstrom, and `<j_n>` for `n > 0` carries the factor `s^2`.
  `form_factor` is an amplitude: the cross-section contains its square.
- The Debye-Waller factor of the intensity is `exp(-Q^2 msd)`, `msd` being the mean square displacement along Q alone,
  in angstrom^2.
- The nuclear structure factor is `F = sum_j b_j exp(-2 pi i (h x + k y + l z))` for the momentum `kf - ki = G`
  that the neutron gains. An absorbing nucleus has `b = b' - i b''` with `b'' > 0`.

```python
import numpy as np
from starkfield.cif import Crystal, Site, parse_symop
from starkfield.diffraction import structure_factor
from starkfield.formfactor import form_factor

print("f(Yb3+) at Q = 0, 2, 5:", form_factor("Yb3+", np.array([0.0, 2.0, 5.0])).round(3))
atom = Site("X1", "X", np.array([0.25, 0.0, 0.0]), np.zeros(3))                # one atom at x = 1/4
crystal = Crystal((5.0, 5.0, 5.0, 90, 90, 90), [atom], [parse_symop("x,y,z")])
print("F(1 0 0) for b = 1:", structure_factor(crystal, [1, 0, 0], {"X": 1.0}).round(6))
```

```text
f(Yb3+) at Q = 0, 2, 5: [1.    0.921 0.636]
F(1 0 0) for b = 1: -1j
```
