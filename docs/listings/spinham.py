import numpy as np
from starkfield.constants import GHZ, MU_B
from starkfield.hyperfine import SpinSystem, find_zefoz

# 171Yb3+ in YVO4, ground doublet: J. M. Kindem et al., Phys. Rev. B 98, 024404 (2018)
g_par = 85 / (MU_B / GHZ)                                 # from the printed 85 GHz/T
ground = SpinSystem.from_tensors(g=np.diag([0, 0, g_par]), A=np.diag([0.675, 0.675, -4.82]),
                                 I=0.5, g_n=0.987)        # g across c is not printed: left 0
print("spacings (GHz):", np.diff(ground.levels()).round(3), " printed: 2.073, 0.675")

for lower, upper in ((0, 2), (2, 3)):
    line = ground.transition(lower, upper, [0, 0, 1e-3])  # at 1 mT along c
    print(f"{lower}-{upper}: {line.frequency:.4f} GHz, slope {line.gradient[2]:.2f} MHz/mT")

for point in find_zefoz(ground, 2, 3, b_max=0.1, directions=[[0, 0, 1]]):
    print("zero slope at", point.B.round(4), "T: curvature along c",
          round(point.curvature[2, 2] / 1e3, 2), "MHz/mT^2,",
          f"shift for 0.01 mT below {1e6 * point.sensitivity(1e-5):.2f} kHz")
