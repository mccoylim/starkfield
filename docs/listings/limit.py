import time

import numpy as np
from starkfield import Hamiltonian, Ion
from starkfield.fit import datasets
from starkfield.fit.data import DataFit
from starkfield.magnetism import magnetization


class Slow(datasets.Magnetization):
    """A large problem in small: every evaluation waits half a second."""

    def physics(self, model, values):
        time.sleep(0.5)
        return super().physics(model, values)


h = Hamiltonian(Ion("Yb3+", basis="multiplet"), "D2d")
truth = {"B20": 400.0, "B40": -800.0, "B44": -900.0, "B60": -23.0, "B64": -512.0}
B = np.linspace(0.5, 7.0, 14)
data = [Slow(B, [magnetization(h, truth, 2.0, b * n)[i] for b in B], 2.0, 0.01, direction=n, name=a)
        for i, (a, n) in enumerate(zip("xz", np.eye(3)[[0, 2]]))]
result = DataFit(h, data, truth | {"B20": -200.0, "B40": 300.0},
                 free=["B20", "B40"]).fit(max_seconds=2)
print("state", result.state, "  stopped:", result.stopped)
print(result.state_text)
