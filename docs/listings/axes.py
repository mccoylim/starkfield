import numpy as np
from starkfield import Hamiltonian, Ion
from starkfield.field import equivalent_solutions, rotate

field = {"B20": 300.0, "B40": -400.0, "B44": 700.0, "B60": -600.0, "B64": 150.0}
turned = rotate(field, (np.pi / 4, 0, 0))                # 45 degrees about z
print({name: round(value, 6) for name, value in turned.items()})

model = Hamiltonian(Ion("Er3+", basis="multiplet"), "D2d")
print("largest change of a level:",
      f"{np.abs(model.energies(field) - model.energies(turned)).max():.1e} cm^-1")
print("parameter sets with these levels:", len(equivalent_solutions(field, "D2d")))
