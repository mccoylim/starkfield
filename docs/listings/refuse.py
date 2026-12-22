from starkfield import CrystalField, Hamiltonian, Ion

exact = CrystalField({"B40": -1510.0, "B60": 435.0}, group="Oh").params
rounded = {name: round(value) for name, value in exact.items()}
yb = Ion("Yb3+", basis="multiplet")
for group, field in (("Oh", exact), ("C1", exact), ("C1", rounded)):
    scheme = Hamiltonian(yb, group).solve(field)
    print(group, "levels at", scheme.relative.round(1), "with", scheme.degeneracy, "states")
    try:
        print("   level 1:", scheme.g_tensor(1).values.round(2))
    except ValueError as error:
        print("   level 1:", error)
