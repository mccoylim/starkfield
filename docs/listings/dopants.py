import numpy as np
from starkfield import dopants
from starkfield.hyperfine import SpinHamiltonian
from starkfield.nuclei import moment


def tensor(xx, yy, zz, xy, xz, yz):
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


# Er3+:Y2SiO5 site 1, axes (D1, D2, b): g of the ground (arXiv:1201.4610) and of the excited
# state (quoted in arXiv:1809.01058). The second orientation of the site: two-fold axis b
turn = np.diag([-1, -1, 1])
ground, excited = ([SpinHamiltonian.from_tensors(g=g, I=0).system() for g in (G, turn @ G @ turn)]
                   for G in (tensor(2.92, 8.19, 5.52, -3.08, -3.68, 5.96),
                             tensor(1.95, 4.23, 7.89, -2.21, -3.58, 4.99)))

B = (2.25, 0, 0)                                             # tesla along D1
spins = [dopants.moments(s, 0, 1, B) for s in ground]        # of the ground doublet
optical = [moment(e, 0, B) - moment(g, 0, B) for e, g in zip(excited, ground)]
each = [0.02e-2 * 1.83e22 / 4] * 2          # Er per cm^3 and orientation on site 1, 0.02 % of Y

width = dopants.spectral_diffusion(optical[0], [m.change for m in spins], each,
                                   [m.frequency for m in spins], 1.6)
print("spectral diffusion width:", width)
rate, linewidth = 15.8e3, 3.2e3     # spin flips (1/s) and the rest (Hz), as fitted by Boettger
T_M, x = dopants.phase_memory(width, rate, linewidth=linewidth)
print(f"phase memory time: {T_M}, x = {x:.2f}")
echo = dopants.diffusion_echo(5e-6, width.value, rate, waiting=1e-4, linewidth=linewidth)
print(f"echo after tau = 5 us, waiting 100 us: {echo:.3f}")

# the pulses excite 1 % of the ions, which shifts the others
shift = dopants.instantaneous_diffusion(optical[0], optical, each, 0.01)
print("excitation-induced diffusion:", shift)

# flip-flops at 10 ppm, 0.3 mT at 133 degrees from D1, spin line of 5 MHz (arXiv:1811.10285);
# 78 % of the ions have no nuclear spin
B = 3e-4 * np.array([np.cos(np.radians(133)), np.sin(np.radians(133)), 0])
t = [dopants.moments(s, 0, 1, B).transition for s in ground]
each = [10e-6 * 1.83e22 / 4 * 0.78] * 2
print("flip-flop rate:", dopants.flip_flop_rate(t[0], t, each, 5e6, 0.0))
