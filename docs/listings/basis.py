from starkfield import Hamiltonian, Ion, free_ion
from starkfield.freeion import crystal_field

free, field = free_ion("Er3+", "LaF3"), crystal_field("Er3+", "LaF3")
for basis in ("full", "term", "multiplet"):
    ion = Ion("Er3+", basis=basis)
    params = field if basis == "multiplet" else {**free, **field}
    levels = Hamiltonian(ion, "C2v").solve(params).multiplet("4I15/2")
    print(f"{basis:10}{ion.dim:4} states  ", (levels.energies - levels.energies[0]).round(1))
