from dataclasses import replace
import numpy as np
from starkfield import Hamiltonian, Ion
from starkfield.fit.data import DataFit
from starkfield.fit.datasets import Levels
from starkfield.fit.hyperfine_sets import HyperfineTransitions, Nucleus, SpinTensors
from starkfield.hyperfine import hyperfine_levels, spin_hamiltonian

# Simulated data of a made-up crystal field: Yb3+ on a D2d site, with the isotope 173Yb
h, rng = Hamiltonian(Ion("Yb3+", basis="multiplet"), "D2d"), np.random.default_rng(1)
true = {"B20": 150.0, "B40": -300.0, "B44": 500.0, "B60": -600.0, "B64": 40.0}
scheme, constants = h.solve(true), {"r3": 11.0, "gamma_inf": -60.0}
data = [Levels((scheme.energies - scheme.energies[0]).round(), sigma=0.5)]

nucleus = Nucleus("173Yb", r3=12.5, gamma_inf=-80.0,                  # shared by all sets below
                  free={"r3": (8, 16), "gamma_inf": (-200, 0)})
for level in (0, 1):
    t = spin_hamiltonian(scheme, level, "173Yb", **constants)
    t = replace(t, g=t.g + rng.normal(0, 0.02, (3, 3)), A=t.A + rng.normal(0, 0.002, (3, 3)))
    data.append(SpinTensors(t, nucleus, {"g": 0.02, "A": 2.0}, level=level, name=f"tensors {level}"))
lower, upper = [0, 1, 3, 5, 6, 8], [5, 6, 8, 9, 10, 11]
e = 1e3 * hyperfine_levels(scheme, "173Yb", 0, **constants).energies  # MHz
data.append(HyperfineTransitions(e[upper] - e[lower] + rng.normal(0, 0.5, 6), lower, upper,
                                 nucleus, sigma=0.5, name="lines"))

alone = DataFit(h, data[:1], true).fit("lm", start=true)
print("levels alone:", alone.state)
near = {name: 1.05 * value for name, value in true.items()}
joint = DataFit(h, data, true).fit("lm", start=near)
print(f"all: {joint.state}, chi2 = {joint.chi2:.1f}, dof = {joint.dof}")
for name in joint.errors:
    print(f"{name:16} {joint.values[name]:8.2f} +- {joint.errors[name]:.2g}",
          f"  true {({'173Yb.' + n: v for n, v in constants.items()} | true)[name]:.1f}")
