from starkfield import Hamiltonian, Ion
from starkfield.phonon import Mode, VibronicModel, zero_point_amplitude

yb = Hamiltonian(Ion("Yb3+", basis="multiplet"), "D2d").solve(
    {"B20": -200.0, "B40": 350.0, "B44": 900.0, "B60": -550.0, "B64": -60.0})
print("electronic levels:", yb.relative.round(1))
for energy in (150.0, 280.0):                             # cm^-1; V is assumed
    model = VibronicModel(yb, [Mode(energy, {"B21": 60.0})], n_quanta=6)
    print(f"\nmode at {energy:.0f} cm^-1; adding a quantum moves the levels by at most "
          f"{model.convergence().max():.1e} cm^-1")
    print(model.to_table(n_levels=5))
print("\nzero-point amplitude of O at 280 cm^-1:",
      round(float(zero_point_amplitude(280.0, 15.999)), 4), "angstrom")
