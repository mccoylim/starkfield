import numpy as np
from starkfield import Hamiltonian, Ion, free_ion
from starkfield.fit import datasets
from starkfield.fit.data import DataFit

# simulated lines of Yb3+: a planted field, noise of 0.3 cm^-1
h = Hamiltonian(Ion("Yb3+"), "D2d")
truth = free_ion("Yb3+") | {"B20": -200.0, "B40": 350.0, "B44": 900.0, "B60": -550.0, "B64": -60.0}
rng = np.random.default_rng(1)
energy, B, direction = [], [], []
for field, along in ((0.0, "z"), (5.0, "z"), (5.0, "x")):
    n = np.eye(3)["xyz".index(along)]
    E = h.solve(truth, B=field * n).energies if field else h.solve(truth).relative
    lines = E[2:14:2] - E[0] if field else E[1:]          # from the lowest state
    energy += list(lines + rng.normal(0, 0.3, len(lines)))
    B += [field] * len(lines)
    direction += [along] * len(lines)

seen = datasets.Lines(np.round(energy, 2), 0.3, B=B, directions=direction)   # no assignment
result = DataFit(h, seen, truth, free=["B20", "B40", "B44"]).fit()
print(f"{len(energy)} lines, state {result.state}, chi2 {result.chi2:.1f}, dof {result.dof}")
for name in result.free:
    print(f"{name} {result.values[name]:7.1f} +- {result.errors[name]:.1f}   planted {truth[name]:6.0f}")
