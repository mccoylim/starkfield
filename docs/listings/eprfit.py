import numpy as np
from starkfield import Hamiltonian, Ion
from starkfield.epr import field_swept_spectrum
from starkfield.fit import datasets
from starkfield.fit.data import DataFit
from starkfield.hyperfine import SpinSystem

# simulated field sweeps of the ground doublet of Yb3+, 9.5 GHz and 5 K, noise 2 % of the peak
h = Hamiltonian(Ion("Yb3+", basis="multiplet"), "D2d")
truth = {"B20": 400.0, "B40": -800.0, "B44": -900.0, "B60": -23.0, "B64": -512.0}
ground = h.solve(truth).g_tensor(0)
doublet = SpinSystem.from_tensors(np.diag([ground.along(axis) for axis in np.eye(3)]))
rng = np.random.default_rng(3)
sets = []
for along in ("z", "x"):
    n = np.eye(3)["xyz".index(along)]
    g = ground.along(n)
    fields = np.linspace(0.9, 1.1, 201) * 9.5 / (13.996245 * g)          # tesla, around resonance
    signal = field_swept_spectrum(doublet, 9.5, fields, n, T=5.0, width_mT=4.0, derivative=True)
    signal += rng.normal(0, 0.02 * np.abs(signal).max(), len(fields))
    sets.append(datasets.EPRSpectrum(fields, signal, 9.5, 5.0, direction=along, name=f"sweep_{along}"))

result = DataFit(h, sets, truth, free=["B20"]).fit()
print("state", result.state)
for one in result.solutions:
    print(f"B20 {one['params']['B20']:.2f} cm^-1 (planted {truth['B20']:.0f}), chi2 {one['chi2']:.1f}")
for along in ("z", "x"):
    print(f"width along {along}: {result.values[f'sweep_{along}.width']:.2f} mT, planted 4")
