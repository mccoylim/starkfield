import numpy as np
from starkfield import Hamiltonian, Ion
from starkfield.freeion import apply_ratios
from starkfield.optical import Transitions, absorption_spectrum, intensity_basis

# Er3+ in CaF2, C3v centre: M. D. Moull et al., arXiv:2409.15622v2 (2024), Tables 3 and 5
free = {"F2": 96493, "F4": 68015, "F6": 53967, "zeta": 2362, "alpha": 17.8, "beta": -582,
        "gamma": 1800, "T2": 400, "T3": 43, "T4": 73, "T6": -271, "T7": 308, "T8": 299,
        "M0_cw": 3.86, "M2_cw": 0.558 * 3.86, "M4_cw": 0.377 * 3.86,
        "P2_cw": 594, "P4_cw": 0.75 * 594, "P6_cw": 0.5 * 594}
field = {"B20": 1268, "B40": 1760, "B43": 1233, "B60": 792, "B63": -658, "B66": 418}
A = {"A210": 486, "A230": 110, "A430": -189, "A450": -133, "A650": 74, "A670": -197}  # 1e-12 cm

print("independent parameters in C3v:", len(intensity_basis("C3v")))
scheme = Hamiltonian(Ion("Er3+"), "C3v").solve({**free, **field})
light = Transitions(scheme, A={name: value * 1e-12 for name, value in A.items()}, group="C3v")
md_only = Transitions(scheme)

window = dict(final=(6500, 7200), n=1.43)                 # cm^-1 above the ground state
lines, md = (t.lines("absorption", initial=[0, 1], **window) for t in (light, md_only))
print("from Z1:  energy   f / 1e-10   of which MD")
for energy, f, f_md in zip(lines.energy, lines.strength, md.strength):
    print(f"{energy:16.1f} {1e10 * f:11.0f} {1e10 * f_md:13.0f}")

x = np.linspace(6450, 7150, 7001)
for T in (4, 77):
    everything = light.lines("absorption", initial=(0, 800), **window)
    y = absorption_spectrum(everything, x, T, fwhm=2.0)
    print(f"{T} K: largest cross-section {y.max():.2e} cm^2 at {x[y.argmax()]:.1f} cm^-1")
