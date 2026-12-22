# continues magnetism.py
from starkfield.constants import MEV
from starkfield.neutron import SIGMA_0, Neutron

neutron = Neutron(scheme)
transfer, sigma = neutron.transitions(T=5)                # every pair of states
for energy in scheme.relative / MEV:                      # cm^-1 to meV
    line = np.abs(transfer - energy) < 0.01
    print(f"{energy:7.2f} meV  {sigma[line].sum():6.1f} mb/sr")
J, g = 3.5, yb.lande_g()
print("sum:", round(sigma.sum(), 1), " (2/3) g^2 J(J+1) sigma_0:",
      round(2 / 3 * g**2 * J * (J + 1) * SIGMA_0, 1))

E = np.linspace(60, 130, 1401)
curve = neutron.spectrum(E, T=5, Ei=150, resolution=2.0, gamma=1.0, Q=4.0, form_factor="Yb3+")
print("largest value:", round(curve.max(), 2), "mb/sr/meV at", round(E[curve.argmax()], 1), "meV")
