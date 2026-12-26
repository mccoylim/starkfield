import json
from starkfield import Hamiltonian, Ion, free_ion
from starkfield.fit import datasets
from starkfield.fit.data import DataFit
from starkfield.predict import predict

# Er3+ in LiYF4, levels of S. M. Kulpa, J. Phys. Chem. Solids 36, 1317 (1975), Table 2
paper = json.load(open("examples/literature/er_liyf4_kulpa1975.json", encoding="utf-8"))
irrep = {"G5,6": "1E1/2+2E1/2", "G7,8": "1E3/2+2E3/2"}
levels = {m: [{"energy": e, "irrep": irrep.get(r)} for e, _, r in rows]
          for m, rows in paper["levels"].items() if m.startswith("4I")}
h = Hamiltonian(Ion("Er3+", basis="term"), "S4")          # B44i = 0: a choice of axes
result = DataFit(h, datasets.Levels(levels, 1.0, offset="multiplet"), free_ion("Er3+", "LiYF4"),
                 free=["B20", "B40", "B44", "B60", "B64", "B64i"]).fit()
print("state", result.state, "  other sets with the same data:", len(result.equivalents))
print("B64 of them:", sorted({round(one["B64"]) for one in result.equivalents}))

found = predict(result, "magnetization", T=2.0, B=[1.0, 7.0], direction=["x", "z"])
for quantity in found.quantities.values():
    print(f"{quantity.name} (mu_B)")
    for solution, curve in quantity.curves.items():
        for i, B in enumerate(quantity.axis):
            print(f"  {solution}, {B:g} T: " + "  ".join(
                f"{column} {curve['values'][i, j]:.2f}"
                f" ({curve['lower'][i, j]:.2f} to {curve['upper'][i, j]:.2f})"
                for j, column in enumerate(quantity.columns)))
for note in found.notes:
    if "angle" in note:
        print(note)
