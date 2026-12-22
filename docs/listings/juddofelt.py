import numpy as np
from starkfield import Ion, free_ion
from starkfield.optical import fit_judd_ofelt, free_ion_states, oscillator_strength

er = free_ion_states(Ion("Er3+"), free_ion("Er3+", "LaF3"))
u2, s_md = er.u2, er.s_md
bands = ["4I13/2", "4I11/2", "4I9/2", "4F9/2", "4S3/2", "2H(2)11/2", "4F7/2"]
final = [er.find(label) for label in bands]
nu = er.energies[final] - er.energies[0]
for label, i in zip(bands, final):
    print(f"{label:10} U2 = {u2[:, 0, i].round(4)}")

omega, n = np.array([2.0, 1.0, 1.5]) * 1e-20, 1.6         # cm^2, assumed for this example
f_ed, f_md = oscillator_strength(nu, u2[:, 0, final].T @ omega, s_md[0, final], g_lower=16, n=n)
measured = (f_ed + f_md) * (1 + 0.05 * np.random.default_rng(0).normal(size=7))      # 5 % noise
fit = fit_judd_ofelt(nu, measured, u2[:, 0, final].T, 16, n, s_md[0, final], 0.05 * measured)
print("Omega / 1e-20 cm^2:", (fit.omega * 1e20).round(2), "+-", (fit.errors * 1e20).round(2))

decay = er.radiative("4I13/2", omega=fit.omega, n=n)
print("4I13/2: A_ed, A_md =", decay["A_ed"][0].round(1), decay["A_md"][0].round(1),
      "1/s, lifetime", round(decay["lifetime"] * 1e3, 2), "ms")
