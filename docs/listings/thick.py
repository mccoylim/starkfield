import numpy as np
from starkfield.holes import burn
from starkfield.memory import afc_best_finesse, comb

# Pr3+:Y2SiO5 as above (levels and strengths of arXiv:cond-mat/0408515), now a crystal of
# optical depth 10 with an inhomogeneous line 5 GHz wide
MHz = 1e-3                                                        # in GHz
ground = np.array([0.0, 17.3, 27.5]) * MHz
excited = np.array([0.0, 4.6, 9.4]) * MHz
pr = (ground, excited, [[0.05, 0.40, 0.55], [0.02, 0.60, 0.38], [0.93, 0.01, 0.07]])

# 1. A pit: broad light on 16 and on 30 MHz. Only up to 27.5 - 9.4 = 18.1 MHz can every ion
# leave the range
for wide in (16, 30):
    pit = burn(pr, [([(0.0, wide * MHz)], 1000)], depth=10, line=(0.0, 5.0))
    before, after = pit.absorption(wide / 2 * MHz)
    print(f"{wide} MHz: optical depth {before:.2f} before, {after:.2f} in the middle after")

# 2. A comb of 20 teeth in one line that is pumped away into a level out of the light's reach
away = ([0.0, 1.0], [0.0], [[0.5, 0.5]])
d, spacing = 4.0, 1 * MHz
finesse = float(afc_best_finesse(d, teeth="square"))              # for this depth
gap = spacing * (1 - 1 / finesse)
gaps = [(m * spacing - gap / 2, m * spacing + gap / 2) for m in range(21)]
x = (np.arange(10000) + 0.5) / 10000 * 20 * spacing
for photons in (60, 6):
    burnt = burn(away, [(gaps, photons)], weights=[1, 0], depth=d, line=(0.0, 5.0))
    found = comb(x, burnt.absorption(x)[1], spacing)
    through = burnt.transmission[0][:, 2].mean()
    print(f"{photons:2} photons, {through:.0%} of them got through: d = {found.d:.2f}, "
          f"background {found.d0:.2f}, finesse {found.finesse:.2f} ({found.teeth}), "
          f"first echo {found.efficiency:.3f}")
print(f"the estimated error of a population: {burnt.error:.0e}")
