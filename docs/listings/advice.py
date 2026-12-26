import numpy as np
from starkfield import Hamiltonian, Ion
from starkfield.check import explain
from starkfield.fit import datasets
from starkfield.fit.data import DataFit
from starkfield.magnetism import powder_magnetization, susceptibility

# simulated Yb3+; the susceptibility is a factor 4 pi too large, a common slip of units
h = Hamiltonian(Ion("Yb3+", basis="multiplet"), "D2d")
truth = {"B20": 400.0, "B40": -800.0, "B44": -900.0, "B60": -23.0, "B64": -512.0}
T, B = np.linspace(5.0, 300.0, 30), np.linspace(0.5, 7.0, 14)
chi = susceptibility(h, truth, T).trace(axis1=1, axis2=2) / 3
M = np.array([powder_magnetization(h, truth, 2.0, b) for b in B])
rng = np.random.default_rng(1)
data = [datasets.Susceptibility(T, 4 * np.pi * chi * (1 + 0.005 * rng.normal(size=30)),
                                name="chi"),
        datasets.Magnetization(B, M + 0.003 * rng.normal(size=14), 2.0, name="mh")]
result = DataFit(h, data, truth, free=["B20"]).fit()
for text in result.advice:
    print("check the input:", text)
print("missed:", ", ".join(result.misfit))
for text in explain(result):
    print(text)
