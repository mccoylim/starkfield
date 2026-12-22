from starkfield import Hamiltonian, Ion, free_ion
from starkfield.freeion import crystal_field

model = Hamiltonian(Ion("Er3+"), "C2v")
scheme = model.solve({**free_ion("Er3+"), **crystal_field("Er3+")})
print("\n".join(scheme.to_table(components=1).splitlines()[:6]))
print([(label, M, round(weight, 3)) for label, M, weight in scheme.composition(0, n=4)])
print("<Jz> in the ground doublet:", scheme.expectation(0, "Jz").round(2))

g = scheme.g_tensor(0)
print("|g|:", g.values.round(2), " product with sign:", round(g.signed, 1))
print("axes (columns):", g.axes.round(3).tolist())
print("along [1, 1, 0]:", round(g.along([1, 1, 0]), 2))
