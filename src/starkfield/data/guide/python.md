# From Python: what has no command

Use a command where there is one: `levels` (with g values), `fit`, `predict` (magnetisation, chi,
heat capacity, g, EPR, spectra, with error bands), `report`, `spectrum`, `charges`, `symmetry`,
`convert`. The rest is below. Each block runs as written. The numbers in them are made up unless a
block loads a published record. `python -c "import starkfield.epr; help(starkfield.epr)"` names the
rest of a module; no source needs reading.

| Purpose | Call | The answer |
|---|---|---|
| From a project or a `fit --json` file | `load_problem`, `load_result` | `.hamiltonian`, `.params()`, a dict |
| Stevens and other conventions | `CrystalField(...).to` | `.params` |
| Levels and g of a multiplet or of the full shell | `Hamiltonian.solve`, `g_tensor` | `.energies`, `.values`, `.axes` |
| Magnetisation, powder and single crystal | `magnetization`, `powder_magnetization` | array, mu_B per ion |
| Hyperfine tensors from a crystal field | `spin_hamiltonian` | `.g`, `.A`, `.Q` |
| Levels from given tensors | `SpinHamiltonian.from_tensors` | `.system().levels(B)` |
| Field-insensitive (clock) points | `clock_points` | `.B`, `.frequency`, `.curvature` |
| Resonance fields | `resonance_fields` | `.B`, `.probability` |
| g values from EPR line positions | `fit.general.fit` | `.values`, `.errors` |
| Spin-lattice relaxation | `SpinLattice.t1` | `.t1` (with grade), `.shares` |
| Echo decay from host nuclei | `nuclear_echo` | `.curve`, `.t2()` |
| Dephasing by other ions | `instantaneous_diffusion`, `spectral_diffusion` | `.value`, `.range` |
| Hole burning | `hole_positions`, `burn` | `.offset`, `.spectrum(f)` |
| Point charges of your own | `point_charge_field` | dict of B^k_q |
| Published parameters | `library.search`, `load` | `.values`, `.spin_hamiltonian()` |
| Radiative rates | `Transitions.rates` | array [upper, lower] |
| Memory figures | `optical_depth`, `afc_efficiency` | number |

Units: crystal-field energies in cm^-1; spin Hamiltonians and hyperfine levels in GHz; fields in
tesla; temperatures in kelvin; lengths in angstrom. Levels and states are numbered from 0 by
ascending energy. Vectors and tensors are in the axes of the crystal field, x, y, z in that order
(library records: see below). `dopants` takes and gives frequencies in Hz, not GHz.

## From a project or a fit

`load_problem` reads a project; `load_result` gives the `result` of a fit file (`params`, `errors`,
`free`, `chi2` ...). The claim is not in it: read `claim` of the document and pass it on with the
numbers.

```python
import json
from pathlib import Path
from starkfield import io
from starkfield.cli import main
Path("yb.json").write_text(json.dumps({"ion": "Yb3+", "basis": "multiplet", "group": "D2d",
    "parameters": {"B20": 400, "B40": -800, "B44": -900, "B60": -23, "B64": -512},
    "free": ["B20"], "levels": [0, 295.0, 416.8, 532.6]}))
main(["fit", "yb.json", "--json", "--out", "fit.json"])   # as a shell command; prints its summary
claim = json.loads(Path("fit.json").read_text(encoding="utf-8"))["claim"]
print("determined:", claim["determined"], "-", claim["state_text"])
problem = io.load_problem("yb.json")                      # .params(): start values of the free ones
# a fit made here, problem.data_fit().fit(): .values, .errors, .covariance and .correlations are
# attributes; .summary(), .statements() and .to_dict() are methods
result = io.load_result("fit.json")                       # ["params"]: all, as fitted
scheme = problem.hamiltonian.solve(result["params"], k=problem.k)
print(scheme.energies.round(1), "cm^-1")
```

## Stevens parameters

```python
import numpy as np
from starkfield import CrystalField, Hamiltonian, Ion
from starkfield.magnetism import magnetization
# No mapping of your own: CrystalField takes convention= "stevens", "carnall", "ar" or "a".
# H = sum B_n^m O_n^m on one J multiplet, here in cm^-1 (from meV: times 8.065544); made-up
# numbers. B4-4 is the sine partner of B44, called B44i in "starkfield" and S44 in "carnall".
# Shell: starkfield convert B20=0.25 B4-4=0.012 --from stevens --ion Er3+
stevens = {"B20": 0.25, "B40": -7e-3, "B44": 0.04, "B4-4": 0.012,
           "B60": 6e-5, "B64": -8e-4, "B6-4": 3e-4}
ion = Ion("Er3+", "multiplet")
field = CrystalField(stevens, group="S4", convention="stevens")
ours = field.to("starkfield", ion).params      # B20, B40, B44, B44i ... in cm^-1
print({name: round(value, 2) for name, value in ours.items()})
print({name: round(value, 2) for name, value in field.to("carnall", ion).params.items()})
h = Hamiltonian(ion, "S4")
scheme = h.solve(ours)
print("levels", (scheme.energies - scheme.energies[0]).round(2), "cm^-1")
g = scheme.g_tensor(0)                                       # of the ground doublet
print("g along z", round(g.along([0, 0, 1]), 3), " principal g", g.values.round(3))
M = magnetization(h, ours, 2.0, np.array([0, 0, 5.0]))       # the vector Mx, My, Mz
print("M_z at 2 K, 5 T along z:", M[2].round(3), "mu_B per ion")
```

## Levels and g values

`basis="multiplet"` is one J multiplet (Stevens operators, no J mixing): for the ground multiplet,
with parameters that were fitted that way. `basis="full"` holds all states and needs free-ion
parameters: for excited multiplets, optics and most published sets. The same B^k_q give different
numbers in the two, so quote the basis with the parameters.

`scheme.energies` has one entry per state; `multiplet(label).energies` one per level, and
`.indices` are the level numbers that `g_tensor` takes. `g.values` are the principal |g|,
ascending; `g.axes[:, i]` is the axis of `g.values[i]`; `g.along(n)` is |g| for a field along n.

```python
import starkfield as sf
field = {"B20": 400, "B40": -800, "B44": -900, "B60": -23, "B64": -512}          # cm^-1
for basis in ("multiplet", "full"):
    ion = sf.Ion("Yb3+", basis)
    free = sf.free_ion("Yb3+", "LaF3") if basis == "full" else {}
    scheme = sf.Hamiltonian(ion, "D2d").solve({**free, **field})
    ground = scheme.multiplet(ion.ground.label)
    g = scheme.g_tensor(int(ground.indices[0]))
    print(basis, (ground.energies - ground.energies[0]).round(1), "cm^-1")
    print("  principal g", g.values.round(3), " g along z", round(g.along([0, 0, 1]), 3))
```

## Magnetisation

`magnetization` returns the vector M_x, M_y, M_z: shape (temperatures, fields, 3), scalar axes
removed. `powder_magnetization` returns M along the field, averaged over directions.

```python
import numpy as np
from starkfield import Hamiltonian, Ion
from starkfield.magnetism import magnetization, powder_magnetization
h = Hamiltonian(Ion("Yb3+", "multiplet"), "D2d")
field = {"B20": 400, "B40": -800, "B44": -900, "B60": -23, "B64": -512}          # cm^-1
print("powder, 2 K, 5 T:", round(powder_magnetization(h, field, 2.0, 5.0), 4), "mu_B per ion")
M = magnetization(h, field, 2.0, np.array([[0, 0, 5.0], [5.0, 0, 0]]))     # shape (2 fields, 3)
print("crystal, 5 T: M_z for B along z", M[0, 2].round(4), " M_x for B along x", M[1, 0].round(4))
```

## Hyperfine tensors from a crystal field

H = mu_B B.g.S + I.A.S + I.Q.I - mu_N B.g_n.I with S = 1/2. The first index of g is the field
axis, of A the nuclear-spin axis; the second is an axis of the effective spin S. The signs and
turns of the S axes are a convention: `help(spin_hamiltonian)`. For I >= 1 give `gamma_inf` or
`lattice`, or Q has no lattice part and can have the wrong sign.

```python
from starkfield import Hamiltonian, Ion
from starkfield.hyperfine import spin_hamiltonian
field = {"B20": 400, "B40": -800, "B44": -900, "B60": -23, "B64": -512}          # cm^-1
scheme = Hamiltonian(Ion("Yb3+", "multiplet"), "D2d").solve(field)
sh = spin_hamiltonian(scheme, 0, "171Yb")                          # level 0, the ground doublet
print("g\n", sh.g.round(3))
print("A (GHz)\n", sh.A.round(3))
```

## Levels from given tensors

`principal(values, angles)` builds a tensor from principal values and Euler angles (degrees); papers
differ in their angles, so check a number the paper prints. `levels(B)` gives GHz, ascending.

```python
import numpy as np
from starkfield.hyperfine import SpinHamiltonian, principal
g = principal([1.0, 2.0, 6.0], [0, 30, 0])
system = SpinHamiltonian.from_tensors(I=0.5, g=g, A=np.diag([0.5, 1.5, 3.0])).system()   # A in GHz
print("zero field:", system.levels().round(4), "GHz")
print("0.1 T along z:", system.levels([0, 0, 0.1]).round(4), "GHz")
```

## Clock points and their curvature

Each point is a field where the frequency of one transition (`lower`, `upper`) has no first-order
Zeeman shift. `curvature[a, b]` = d2f/dB_a dB_b in GHz/T^2, a, b over x, y, z; its eigenvalues are
the second-order sensitivities. A search is not a proof: read `found.notes`. The second search is
for the donor Bi in Si (published constants, nuclear Zeeman term left out), at a finite field.

```python
import numpy as np
from starkfield import clock_points
from starkfield.hyperfine import SpinSystem
system = SpinSystem.from_tensors(g=np.diag([2.0, 2.0, 6.0]), A=np.diag([0.5, 1.5, 3.0]), I=0.5)
found = clock_points(system, b_max=0.1, starts=40)
for p in found:
    bend = np.linalg.eigvalsh(p.curvature) if np.isfinite(p.curvature).all() else p.curvature
    print(f"{p.lower}-{p.upper} at {p.B.round(4)} T: {p.frequency:.4f} GHz, curvature",
          np.round(bend, 1), "GHz/T^2")
print(found.notes)
bi = SpinSystem.from_tensors(g=2.0003 * np.eye(3), A=1.4754 * np.eye(3), I=4.5)
for p in clock_points(bi, b_max=0.1, pairs=[(5, 12)], directions=[[0, 0, 1]], starts=10):
    print(f"Bi in Si, {p.lower}-{p.upper} at {p.B[2]:.4f} T: {p.frequency:.4f} GHz")
```

## Resonance fields

Every field up to `b_max` along one direction where two levels differ by the microwave frequency.
`B` is in tesla; `probability` in (GHz/T)^2, near 0 for a forbidden line. `rotation_pattern` does
it for many directions.

```python
import numpy as np
from starkfield.epr import resonance_fields
from starkfield.hyperfine import SpinSystem
system = SpinSystem.from_tensors(g=np.diag([2.0, 2.0, 6.0]), A=np.diag([0.5, 1.5, 3.0]), I=0.5)
for r in resonance_fields(system, 9.6, [0, 0, 1], 1.0, T=4.0):                     # 9.6 GHz
    print(f"{r.lower}-{r.upper}: {r.B:.4f} T, probability {r.probability:.3g}")
```

## g values from EPR line positions

```python
import numpy as np
from starkfield.constants import GHZ, MU_B
from starkfield.fit.general import fit
# One line per angle in one plane of rotation needs no crystal-field model.
# Effective spin 1/2, no hyperfine structure: h nu = mu_B g B and, t = angle - t0,
# g^2 = g1^2 cos^2 t + g2^2 sin^2 t. g1, g2: the largest and smallest |g| in this plane, principal
# values only if the plane holds two principal axes. Which is g parallel needs the crystal
# direction of one angle: nothing here can tell, so ask, and until then call neither "parallel".
angle = np.arange(0, 180, 20)                  # degrees from any zero; made-up data
B = np.array([0.1312, 0.1153, 0.1122, 0.1213, 0.1461, 0.1975, 0.2641, 0.2339, 0.1677])    # T
nu = 9.4                                       # GHz
def residual(p):
    t = np.radians(angle - p["t0"])
    g = np.hypot(p["g1"] * np.cos(t), p["g2"] * np.sin(t))
    return (nu * GHZ / (MU_B * g) - B) / 2e-4  # (calculated - observed) / error of a field, T
seen = nu * GHZ / (MU_B * B)
start = {"g1": seen.max(), "g2": seen.min(), "t0": float(angle[seen.argmax()])}
result = fit(residual, list(start), start)
print({n: (round(v, 3), round(result.errors[n], 3)) for n, v in result.values.items()})
```

## Relaxation times and their grade

Nothing of the host is assumed: give density, both speeds of sound, Debye temperature, the strain
coupling with the factor within which its square holds and what it rests on, field and temperature.

`t1` is a `Graded`: `value`, `unit`, `factor`, `because`. The truth is expected between value/factor
and value*factor (`range`). Print the object: from a factor of 3 on only the range is printed, and
only the range should be quoted. `exponent` is d ln(1/T1) / d ln T. The factor does not cover
processes that are not in the model (other spins, phonon bottleneck, local modes). `shares` says
which process carries the rate.

```python
from starkfield import Hamiltonian, Ion
from starkfield.environment import Environment
from starkfield.ligand_field import point_charge_field
from starkfield.relaxation import Lattice, SpinLattice
from starkfield.response import strain_coupling
env = Environment([[2.25, 0, 0], [-2.25, 0, 0], [0, 2.25, 0], [0, -2.25, 0], [0, 0, 2.4],
                   [0, 0, -2.4]], -2.0, ion="Yb3+")                  # ligands in angstrom, charges
h = Hamiltonian(Ion("Yb3+", "multiplet"))
lattice = Lattice(density=4.2, v_l=6000, v_t=3500, debye=300)        # g/cm^3, m/s, m/s, K
ion = SpinLattice.from_field(h, point_charge_field(env), [0, 0, 1.0], strain_coupling(env),
                             lattice, factor=10, because="point charges")
result = ion.t1(4.0, 0, 1)                                           # 4 K, states 0 and 1
print(result)
print("range:", result.t1.range, result.t1.unit)       # printed above with ends of one figure
```

## Echo decay from host nuclei

`times` is the total free evolution (2 tau) in seconds, `curve` the echo at those times, `t2()`
the decay time (`.seconds`): an upper limit for the nuclei alone (with nuclei of I >= 1 and no
quadrupole tensor only an estimate), or the reason why it gives none.
Raise the radius of the bath and `r_pair` until the time stops changing. Here Er3+:CaWO4 with the
183W nuclei. `host_nuclei(crystal, site, rmax, axes)` makes such a list from a CIF file.

```python
import numpy as np
from starkfield.coherence import nuclear_echo
from starkfield.hyperfine import SpinSystem
from starkfield.nuclei import HostNucleus
spin = SpinSystem.from_tensors(g=np.diag([8.38, 8.38, 1.247]))      # Er3+:CaWO4, arXiv:2106.14974
a, c = 5.2429, 11.3737           # angstrom; Hazen et al., J. Phys. Chem. Solids 46, 253 (1985)
basis = np.array([[0, 0, .5], [0, .5, .25], [.5, .5, 1], [.5, 1, .75]])      # W seen from Ca
cells = np.array(list(np.ndindex(33, 33, 17))) - [16, 16, 8]
r = (cells[:, None] + basis).reshape(-1, 3) * [a, a, c]
d = np.linalg.norm(r, axis=1)
nuclei = [HostNucleus("183W", p, abundance=0.143) for p in r[(d > 0.1) & (d < 80)]]
times = np.linspace(0, 60e-3, 61)
echo = nuclear_echo(spin, 0, 1, [0.3, 0.25, 0], nuclei, times, r_pair=16, occupations=1)
print("echo at 0, 20, 40 ms:", echo.curve[[0, 20, 40]].round(3))
print(echo.t2())
```

## Dephasing by other ions

`moments` gives the change of the magnetic moment (mu_B) of the transition. Concentration (ions per
cm^3) and temperature are yours to give. The results are `Graded`: a rate in 1/s, a width in Hz.

```python
import numpy as np
from starkfield.dopants import instantaneous_diffusion, moments, spectral_diffusion
from starkfield.hyperfine import SpinSystem
spin = SpinSystem.from_tensors(g=np.diag([2.0, 2.0, 6.0]))
m = moments(spin, 0, 1, [0, 0, 0.05])                        # m.frequency in Hz
print("1/T2 by the pulses:", instantaneous_diffusion(m.change, m.change, 1e17, excited=0.5))
print("width of the jumps:", spectral_diffusion(m.change, m.change, 1e17, m.frequency, 1.5))
```

## Hole burning

`lines` are (lower levels in GHz, upper levels in GHz, strengths [upper, lower]). A hole or antihole
`offset` is probe minus burn frequency in GHz. `spectrum(offsets)` is the change of absorption:
0 unchanged, -1 transparent.

```python
from starkfield.holes import burn, hole_positions
lines = ([0, 0.5], [0, 0.3], [[0.7, 0.3], [0.3, 0.7]])
for hole in hole_positions(lines):
    print(hole.kind, round(hole.offset, 3), "GHz")
burnt = burn(lines, [(0.0, 100.0)], width=1e-3)       # (frequency GHz, photons), width GHz
print("change at the burn frequency:", round(float(burnt.spectrum(0.0)), 3))
```

## Point charges of your own

Ligand positions from the ion in angstrom and charges in e. The result is an estimate: signs and
orders of magnitude. From a CIF file: `starkfield charges --charge NAME=VALUE --rk R2 R4 R6`.

```python
from starkfield.environment import Environment
from starkfield.ligand_field import point_charge_field
env = Environment([[2.3, 0, 0], [-2.3, 0, 0], [0, 2.3, 0], [0, -2.3, 0], [0, 0, 2.1],
                   [0, 0, -2.1]], [-1.5, -1.5, -1.5, -1.5, -2, -2], ion="Er3+")
print({name: round(value, 1) for name, value in point_charge_field(env).items() if value}, "cm^-1")
```

## Published parameters

A record keeps the numbers as printed, with their source and `status` (transcribed, recomputed or
disputed). `spin_hamiltonian()` or `parameters()` (cm^-1) turns them into objects of the package.
Their tensors are in the axes of `record.frame`, which need not be those of a crystal field;
`record.crystal_axes()` gives the rotation to the crystal's (D1, D2, b) where the paper states it.

```python
from starkfield import library
print(library.search("Er3+", "Y2SiO5", "spin_hamiltonian"))
record = library.load("er167-y2sio5-1-z1-chen2018")
print(record.status, "-", record.cite())
print("lowest levels:", record.spin_hamiltonian().system().levels()[:4].round(3), "GHz")
```

## Radiative rates

`rates(n)` is the array A[upper, lower] in 1/s between states. Without intensity parameters `A=` it
is magnetic dipole only, so 1/sum is an upper limit of the radiative lifetime.

```python
from starkfield import Hamiltonian, Ion, free_ion
from starkfield.optical import Transitions
field = {"B20": 400, "B40": -800, "B44": -900, "B60": -23, "B64": -512}          # cm^-1
scheme = Hamiltonian(Ion("Yb3+"), "D2d").solve({**free_ion("Yb3+"), **field})
A = Transitions(scheme).rates(n=1.8)                     # Yb3+: states 0-7 are 2F7/2, 8-13 2F5/2
print("lifetime of state 8 (magnetic dipole alone):", round(1e3 / A[8, :8].sum(), 2), "ms")
```

## Memory figures

Algebra for ideal conditions: `afc_efficiency` is an upper limit, `optical_depth` is exact for the
numbers given. `help(starkfield.memory)` lists the others.

```python
from starkfield.memory import afc_efficiency, optical_depth
d = optical_depth(3.7e-5, 1.24e17, 0.1, 2.0, n=2.1785, local="empty")   # f, ions/cm^3, cm, GHz
print("peak optical depth:", round(float(d), 2))
print("comb of finesse 4, forward:", round(float(afc_efficiency(d, 4)), 3))
```

## Also

`starkfield.response` (strain and electric fields), `starkfield.phonon` (vibronic lines),
`starkfield.optical` (`fit_judd_ofelt`, intensity parameters), `starkfield.fit.infield` (maps
against field), `starkfield.diffraction`. `help()` of each says how.
