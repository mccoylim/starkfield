from starkfield import Hamiltonian, Ion, free_ion
from starkfield.hyperfine import spin_hamiltonian
from starkfield.neutron import Neutron

h = Hamiltonian(Ion("Yb3+"), "D2d")
params = free_ion("Yb3+") | {"B20": 400.0, "B40": -800.0, "B44": -900.0, "B60": -23.0, "B64": -512.0}
for k in (1.0, 0.9):
    scheme = h.solve(params, k=k)
    doublet = spin_hamiltonian(scheme, 0, "171Yb")
    energy, strength = Neutron(scheme).transitions(T=5)
    print(f"k = {k}: first level {scheme.relative[1]:.1f} cm^-1, g_z {scheme.g_tensor(0).along([0, 0, 1]):.3f},"
          f" neutron sum {strength.sum():.1f} mb/sr, A_z {doublet.A[2, 2]:.3f} GHz")
