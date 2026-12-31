import numpy as np

from starkfield import Hamiltonian, Ion
from starkfield.environment import Environment, reference_shape
from starkfield.ligand_field import point_charge_field
from starkfield.relaxation import Lattice, SpinLattice, fit_rates
from starkfield.response import strain_coupling

vertices = reference_shape("cube") / 3**0.5             # a cube, top face pulled out: C4v
vertices[vertices[:, 2] > 0, 2] *= 1.3
env = Environment(2.3 * vertices, -2.0, ion="Yb3+")
lattice = Lattice(density=5.0, v_l=5000, v_t=2800, debye=300)     # g/cm^3, m/s, K
ion = SpinLattice.from_field(Hamiltonian(Ion("Yb3+", basis="multiplet")),
                             point_charge_field(env), [0.1, 0.0, 0.1],      # B in tesla
                             strain_coupling(env), lattice, factor=10, because="point charges")
for T in (3.0, 10.0):
    print(f"at {T:g} K: {ion.t1(T, 0, 1)}")
print("1/T1 at 3 K is at least", ion.least(3.0, 0, 1))

T = np.linspace(1.5, 4.0, 12)                           # "measured" rates, made up here
truth = 0.2 / np.tanh(0.24 / T) + 2e-4 * T**9           # 1/s
error = 0.05 * truth
rate = truth + error * np.random.default_rng(1).standard_normal(len(T))
fit = fit_rates(T, rate, error, [("direct", 10.0), ("power", 9), ("orbach", 40.0)])
print(fit)
value, low, high = fit.predict(6.0)
print(f"1/T1 at 6 K: {value:.0f} 1/s, between {low:.0f} and {high:.0f} (at least 95 %)")
