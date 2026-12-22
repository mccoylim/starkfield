import numpy as np
from starkfield import Ion
from starkfield.cif import read_cif
from starkfield.field import convert, rotate
from starkfield.ligand_field import fit_superposition, point_charge_field, superposition_model

crystal = read_cif("tests/data/yb2ti2o7.cif")
print("site symmetry of Yb1:", crystal.site_symmetry("Yb1"))
env = crystal.environment("Yb1", n=8).choose_axes("symmetry")
print("ligands:", env.find_symmetry()[1], env.distances.round(3))

fitted = convert({"B20": 1.135, "B40": -0.0615, "B43": 0.315,       # meV, Gaudet 2015
                  "B60": 0.0011, "B63": 0.037, "B66": 0.005},
                 "stevens", "starkfield", ion=Ion("Yb3+"), unit_from="meV")
fitted = rotate(fitted, (np.pi, 0, 0))                    # x axis as in env
charges = point_charge_field(env)                         # O2-, shielded <r^k>
bare = point_charge_field(env, shielding=False)
power = {2: 5, 4: 8, 6: 12}                               # assumed exponents
intrinsic = fit_superposition(env, fitted, power, R0=2.3)
newman = superposition_model(env, intrinsic, power, R0=2.3)

print("      fitted   charges  unshielded  superposition")
for name, value in fitted.items():
    print(f"{name} {value:8.0f} {charges[name]:9.0f} {bare[name]:11.0f} {newman[name]:14.0f}")
print({f"A{k}": round(value, 1) for k, value in intrinsic.items()})
