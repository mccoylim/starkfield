import numpy as np
from starkfield.holes import burn, hole_positions
from starkfield.memory import afc_best_finesse, afc_efficiency, cooperativity

# Pr3+:Y2SiO5, 3H4 - 1D2: M. Nilsson et al., arXiv:cond-mat/0408515, splittings of Fig. 4 and
# relative strengths of Table 1, here as [upper, lower] with the levels by ascending energy
MHz = 1e-3                                                        # in GHz
ground = np.array([0.0, 17.3, 27.5]) * MHz                        # +-5/2, +-3/2, +-1/2
excited = np.array([0.0, 4.6, 9.4]) * MHz                         # +-1/2, +-3/2, +-5/2
table = [[0.05, 0.40, 0.55], [0.02, 0.60, 0.38], [0.93, 0.01, 0.07]]
pr = (ground, excited, table)

# 1. Where one burn frequency changes the spectrum: exact for these levels
found = hole_positions(pr)
for kind in ("hole", "antihole"):
    places = {round(h.offset / MHz, 3) for h in found if h.kind == kind}
    print(f"{kind}s at {len(places)} offsets")

# 2. One peak out of the line (their Appendix A): clean, empty the pit, burn back
steps = [([(-3 * MHz, 3 * MHz), (7.2 * MHz, 13.2 * MHz), (33.9 * MHz, 39.9 * MHz)], 1e4),
         ([(-3 * MHz, 12 * MHz)], 1e4),
         (36.9 * MHz, 10.0)]                       # 10 photons per ion, were all its lines lit
peak = burn(pr, steps, width=0.1 * MHz)
print(peak)
print("ions of the peak in 5/2, 3/2, 1/2:", np.round(peak.population(0, 2, 0.0), 3))
heights = 1 + peak.spectrum(np.array([0.0, 4.6, 9.4]) * MHz)      # 1 is the unburnt line
print("peaks at 0, 4.6, 9.4 MHz:", np.round(heights, 3))

# 3. A comb of peaks as a memory: upper limits
for d in (4, 40):
    for direction in ("forward", "backward"):
        finesse = afc_best_finesse(d, direction=direction)
        echo = afc_efficiency(d, finesse, direction=direction)
        print(f"d = {d:2}, {direction:8}: best finesse {finesse:5.2f}, efficiency {echo:.2f}")

# Er3+:Y2SiO5 at a silicon cavity, A. M. Dibos et al., arXiv:1711.10368: g, kappa and Gamma_0
# over 2 pi, in Hz
print(f"cooperativity {cooperativity(2.08e6, 3.85e9, 14):.0f}")
