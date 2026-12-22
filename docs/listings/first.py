from starkfield import Hamiltonian, Ion, free_ion
from starkfield.freeion import crystal_field

ion = Ion("Er3+")                                      # all 364 states of 4f11
params = {**free_ion("Er3+", "LaF3"), **crystal_field("Er3+", "LaF3")}      # cm^-1
scheme = Hamiltonian(ion, "C2v").solve(params)

ground = scheme.energies[0]
for label in ("4I15/2", "4I13/2"):
    print(label, (scheme.multiplet(label).energies - ground).round(1))
print("g values of the ground doublet:", scheme.g_tensor(0).values.round(2))
