"""Environments and parameter helpers shared by the environment and ligand-field tests."""
import numpy as np

from starkfield.environment import Environment, reference_shape
from starkfield.ligand_field import point_charge_field

UNIT_RK = {k: 1.0 for k in range(1, 7)}


def bare(env, k=(2, 4, 6)):
    """Point-charge parameters with <r^k> = 1 and no shielding."""
    return point_charge_field(env, rk=UNIT_RK, k=k, shielding=False)


def octahedron(q=-2.0, R=2.3):
    return Environment(R * reference_shape("octahedron"), q, ion="Yb3+")


def random_env(seed=3, n=7):
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(n, 3))
    vectors *= rng.uniform(2.1, 2.9, size=(n, 1)) / np.linalg.norm(vectors, axis=1)[:, None]
    return Environment(vectors, rng.uniform(-2, 1, size=n), ion="Er3+")
