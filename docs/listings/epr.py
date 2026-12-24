import numpy as np

from starkfield.constants import GHZ, MU_B
from starkfield.epr import resonance_fields, rotation_pattern
from starkfield.hyperfine import SpinSystem

# ruby, S = 3/2: H = D (S_z^2 - 5/4) + mu_B B.g.S, z along c; 2D = -11.493 GHz
m = np.arange(4) - 1.5
plus = np.diag(np.sqrt(3.75 - m[:-1] * (m[:-1] + 1)), -1)
spin = [(plus + plus.T) / 2, (plus - plus.T) / 2j, np.diag(m)]
g = (1.9819, 1.9819, 1.9817)
ruby = SpinSystem(-11.493 / 2 * (spin[2] @ spin[2] - 1.25 * np.eye(4)),
                  [gg * MU_B / GHZ * s for gg, s in zip(g, spin)])

print("field along c, 9.5 GHz")
for line in resonance_fields(ruby, 9.5, (0, 0, 1), 1.0):
    print(f"{1e3 * line.B:8.2f} mT  levels {line.lower}-{line.upper}  "
          f"intensity {line.intensity:6.1f}")

angles = np.radians([30, 60, 90])
pattern = rotation_pattern(ruby, 9.5, (0, 1, 0), 1.0, angles=angles, start=(0, 0, 1))
for angle, lines in zip(angles, pattern.resonances):
    print(f"{np.degrees(angle):3.0f} deg:", "  ".join(f"{1e3 * line.B:.2f}" for line in lines))
