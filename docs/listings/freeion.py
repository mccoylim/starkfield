from starkfield import Ion, free_ion
from starkfield.freeion import literature_set, slater_to_racah, to_orthogonal
from starkfield.optical import free_ion_states

er = free_ion("Er3+", "LaF3")
print({name: er[name] for name in ("F2", "F4", "F6", "zeta", "alpha", "beta", "gamma", "T2")})
print({name: round(er[name], 2) for name in ("M0_cw", "M2_cw", "M4_cw", "P2_cw", "P4_cw", "P6_cw")})
print("ratios:", literature_set("LaF3")["ratios"])

levels = free_ion_states(Ion("Er3+"), er)
for label, energy in list(zip(levels.labels, levels.energies - levels.energies[0]))[:6]:
    print(f"{label:12}{energy:9.1f}")

racah = slater_to_racah({name: er[name] for name in ("F2", "F4", "F6")})
print({name: round(value, 2) for name, value in racah.items()})
electric = {name: er[name] for name in ("F2", "F4", "F6", "alpha", "beta", "gamma", "T2")}
print({name: round(value, 2) for name, value in to_orthogonal(electric, n=11).items()})
