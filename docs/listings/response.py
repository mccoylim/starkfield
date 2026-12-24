import numpy as np

from starkfield import Hamiltonian, Ion
from starkfield.environment import Environment, reference_shape
from starkfield.ligand_field import point_charge_field
from starkfield.optical import expand_intensity, intensity_basis
from starkfield.response import (electric_operator, level_response, strain_coupling,
                                 strain_field, strain_from_stress)

vertices = reference_shape("cube") / 3**0.5             # a cube, top face pulled out: C4v
vertices[vertices[:, 2] > 0, 2] *= 1.3
env = Environment(2.3 * vertices, -2.0, ion="Yb3+")
ion = Ion("Yb3+", basis="multiplet")
scheme = Hamiltonian(ion).solve(point_charge_field(env))

compliance = np.zeros((6, 6))                  # an isotropic solid, E = 200 GPa, nu = 0.3
compliance[:3, :3] = -0.3 / 200.0
compliance[np.arange(3), np.arange(3)] = 1 / 200.0
compliance[3:, 3:] = np.eye(3) * 2.6 / 200.0
strain = strain_from_stress(np.diag([0.0, 0.0, -0.1]), compliance)  # 0.1 GPa along z
V = strain_field(strain_coupling(env), strain)
first, second = level_response(scheme, V)
print("levels (cm^-1):     ", scheme.relative.round(1))
print("shift (cm^-1):      ", np.round([a[0] - first[0][0] for a in first], 3))

A = {name: 2e-11 for name in list(intensity_basis("C4v"))[:2]}      # in cm, invented
A = expand_intensity(A, "C4v")
for name, field in (("E along x", [1e6, 0, 0]), ("E along z", [0, 0, 1e6])):
    H_E = electric_operator(ion, A, field, group="C4v")     # field in V/m
    first, second = level_response(scheme, H_E)
    largest = max(float(abs(a).max()) for a in first)
    largest = 0.0 if largest < 1e-12 else largest        # zero by symmetry, up to rounding
    print(f"{name} first order: {largest:.2e} cm^-1")
