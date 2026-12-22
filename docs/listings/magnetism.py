import numpy as np
from starkfield import Hamiltonian, Ion
from starkfield.field import convert
from starkfield.magnetism import (entropy, heat_capacity, magnetization, powder_magnetization,
                                  susceptibility, zeeman_levels)

yb = Ion("Yb3+", basis="multiplet")                       # Yb2Ti2O7, Gaudet 2015
field = convert({"B20": 1.135, "B40": -0.0615, "B43": 0.315, "B60": 0.0011, "B63": 0.037,
                 "B66": 0.005}, "stevens", "starkfield", ion=yb, unit_from="meV")
model = Hamiltonian(yb, "D3d")
scheme = model.solve(field)
print("levels:", scheme.relative.round(1), " g:", scheme.g_tensor(0).values.round(2))

print("   T/K   chi T (x)   chi T (z)  emu K/mol    C       S  J/(mol K)")
for T in (2, 10, 100, 300):
    chi = susceptibility(model, field, T)
    print(f"{T:6} {chi[0, 0] * T:11.3f} {chi[2, 2] * T:11.3f} {heat_capacity(scheme, T):16.3f} "
          f"{entropy(scheme, T):7.3f}")

print("M at 2 K, 7 T along x and z:", magnetization(model, field, 2, [7, 0, 0])[0].round(3),
      magnetization(model, field, 2, [0, 0, 7])[2].round(3))
print("powder, n = 8 and 12:", *(round(powder_magnetization(model, field, 2, 7, n=n), 4)
                                 for n in (8, 12)))

path = zeeman_levels(model, field, np.outer(np.linspace(0, 7, 8), [0, 0, 1]), n_states=2)
print("splitting at 7 T along z:", round(path.energies[-1].max() - path.energies[-1].min(), 3))
