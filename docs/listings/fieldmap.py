import numpy as np
from starkfield import Hamiltonian, Ion
from starkfield.fit.infield import FieldMap, InFieldFit, Transition

truth = {"zeta": 2900.0, "B20": -200.0, "B40": 350.0, "B44": 900.0, "B60": -550.0, "B64": -60.0,
         "map.nu0": 0.3, "map.gauss": 0.6, "map.T": 6.0}
nu, B = np.linspace(-8, 8, 161), np.linspace(0, 6, 13)    # detuning (cm^-1), field (T)
line = Transition(("2F7/2", 0), ("2F5/2", 0))
empty = FieldMap(nu, B, np.zeros((161, 13)), line, direction=(0.6, 0.0), sigma=1.0)
model = Hamiltonian(Ion("Yb3+"), "D2d")
data = InFieldFit(model, empty, truth, free=["map.nu0"]).simulate(noise=0.02, seed=1)

free = ["B20", "B44", "map.nu0", "map.gauss", "map.T"]
start = {**truth, "B20": -170.0, "B44": 870.0, "map.nu0": 0.2, "map.gauss": 0.8, "map.T": 8.0}
fit = InFieldFit(model, data, start, free=free)
result = fit.fit()
for name in free:
    d = 1 if name.startswith("B") else 3             # decimals that mean something
    print(f"{name:10} {result.values[name]:9.{d}f} +- {result.errors[name]:.{d}f}",
          f"  true {truth[name]}")
report = fit.report(result)[0]
print(f"chi2 = {result.chi2:.0f}, dof = {result.dof}, intensities {report.n_intensities}, "
      f"gap {report.gap:.1e}, correlation {report.correlation:.2f}")
g = [fit.scheme(p).g_tensor(0).values.round(3) for p in (result.values, truth)]
print("ground g, fitted and true:", *g)
