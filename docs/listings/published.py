import numpy as np
from starkfield.hyperfine import (SpinHamiltonian, branching, find_zefoz, match_branching,
                                  principal)

# 151Eu3+:Y2SiO5, site 1: Y. Ma et al., arXiv:1711.01814, Table 1. Degrees, MHz/T and MHz.


def state(angles_m, g, angles_q, E, D):
    return SpinHamiltonian.from_tensors(2.5, M=principal(np.array(g) / 1e3, angles_m),
                                        Q=principal(np.array([-E, E, D]) / 1e3, angles_q))


def axis(theta, phi):
    t, p = np.radians([theta, phi])
    return np.array([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)])


ground = state((-153.2297, -68.3, 10.113), (11.802, 4.7502, -5.827),
               (-171.681, -51.16, 49.4), -2.7359, -12.3819)
excited = state((-79.51, 89.65, -68.670), (9.59, 9.444, 10.189),
                (35.4201, -30.44, 1.3725), 5.8713, 27.18611)

field = 1.261 * np.array([-0.5914, 0.5239, 0.6130])       # the printed clock field, tesla
b = axis(3.20, 331.76)                                     # the twofold axis
for name, one in (("printed tensors", ground), ("their image", ground.image(b))):
    print(f"{name:15}: {1e3 * one.system().transition(2, 3, field).frequency:.3f} MHz")

ground, excited = ground.image(b), excited.image(b)        # the site of that field
point = min(find_zefoz(ground.system(), 2, 3, b_max=1.5),
            key=lambda p: np.linalg.norm(p.B - field))
print(f"no first-order shift at {np.linalg.norm(point.B):.4f} T, {1e3 * point.frequency:.3f} MHz")

# Branching ratios at that field, as printed in arXiv:2511.12537, Table I (rows ground)
table = np.array([[57, 18, 12, 10, 1, 2], [32, 54, 1, 6, 0, 7], [6, 18, 44, 10, 1, 21],
                  [0, 10, 14, 42, 4, 30], [4, 0, 23, 27, 8, 38], [1, 0, 6, 5, 86, 2]]) / 100
print(f"tensors as printed: up to {np.abs(branching(ground, excited, point.B) - table).max():.2f} "
      "from the table")
first, second = match_branching(ground, excited, [(point.B, table)])[:2]
print(f"best solution: rms {first.rms:.3f}, largest {first.largest:.3f}; next: rms {second.rms:.3f}")
