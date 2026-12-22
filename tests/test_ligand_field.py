"""Point-charge and superposition-model parameters."""
from pathlib import Path

import numpy as np
import pytest
from env_helpers import bare, octahedron, random_env
from scipy.spatial.transform import Rotation
from scipy.special import eval_legendre

from starkfield import ligand_field as lf
from starkfield.cif import read_cif
from starkfield.environment import Environment, reference_shape
from starkfield.ligand_field import (COULOMB, point_charge_field, point_charge_matrix,
                                     superposition_model)
from starkfield.radial import radial_integrals

DATA = Path(__file__).parent / "data"


def c_tensor(k, q, n):
    return lf._spherical_tensors(k, np.atleast_2d(n))[k, q]


def potential(params, directions):
    """sum_kq B^k_q C^k_q(n), with B^k_-q = (-1)^q conj(B^k_q)."""
    total = 0.0
    for name, value in params.items():
        k, q, imaginary = int(name[1]), int(name[2]), name.endswith("i")
        term = (1j if imaginary else 1) * value * c_tensor(k, q, directions)
        total = total + (term.real if q == 0 else 2 * term.real)
    return total


@pytest.mark.parametrize("shape, count, p4, p6", [
    ("octahedron", 6, 7 / 2, 3 / 4), ("cube", 8, -28 / 9, 16 / 9)])
def test_cubic_closed_forms(shape, count, p4, p6):
    """B^k_0 = -C q <r^k> / R^(k+1) sum P_k; B44 = sqrt(5/14) B40, B64 = -sqrt(7/2) B60."""
    q, R = -2.0, 2.3
    vertices = reference_shape(shape)
    env = Environment(R * vertices / np.linalg.norm(vertices, axis=1)[:, None], q)
    assert len(env.vectors) == count
    B = bare(env)
    assert B["B40"] == pytest.approx(-COULOMB * q * p4 / R**5, rel=1e-12)
    assert B["B60"] == pytest.approx(-COULOMB * q * p6 / R**7, rel=1e-12)
    assert B["B44"] == pytest.approx(np.sqrt(5 / 14) * B["B40"], rel=1e-12)
    assert B["B64"] == pytest.approx(-np.sqrt(7 / 2) * B["B60"], rel=1e-12)
    others = set(B) - {"B40", "B44", "B60", "B64"}
    assert all(B[name] == 0 for name in others)


def test_square_antiprism_closed_form():
    q, R, theta = -1.0, 2.4, np.radians(58.0)
    vertices = [[np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)]
                for t, phase in ((theta, 0), (np.pi - theta, np.pi / 4))
                for p in phase + np.arange(4) * np.pi / 2]
    B = bare(Environment(R * np.array(vertices), q), k=(1, 2, 3, 4, 5, 6))
    for k in (2, 4, 6):
        assert B[f"B{k}0"] == pytest.approx(
            -COULOMB * q * 8 * eval_legendre(k, np.cos(theta)) / R ** (k + 1), rel=1e-12)
    # odd rank: C^5_4 = (3/16) sqrt(70) sin^4 cos, the two squares add
    c54 = 3 / 16 * np.sqrt(70) * np.sin(theta) ** 4 * np.cos(theta)
    assert B["B54"] == pytest.approx(-COULOMB * q * 8 * c54 / R**6, rel=1e-12)
    assert all(v == 0 for name, v in B.items() if name not in ("B20", "B40", "B60", "B54"))


def test_tensors_against_scipy():
    special = pytest.importorskip("scipy.special")
    if not hasattr(special, "sph_harm_y"):
        pytest.skip("scipy < 1.15")
    n = np.random.default_rng(0).normal(size=(20, 3))
    theta = np.arccos(n[:, 2] / np.linalg.norm(n, axis=1))
    phi = np.arctan2(n[:, 1], n[:, 0])
    ours = lf._spherical_tensors(7, n)
    for (k, q), value in ours.items():
        reference = np.sqrt(4 * np.pi / (2 * k + 1)) * special.sph_harm_y(k, q, theta, phi)
        np.testing.assert_allclose(value, reference, atol=1e-12)


def test_addition_theorem_against_numerical_integration():
    """Project -C sum_j q_j / |r - R_j| on C^k_q over a sphere of radius r < R: ranks 1-6."""
    env, r = random_env(), 0.7
    x, w = np.polynomial.legendre.leggauss(48)
    phi = 2 * np.pi * np.arange(96) / 96
    sin = np.sqrt(1 - x**2)
    grid = np.stack([np.outer(sin, np.cos(phi)), np.outer(sin, np.sin(phi)),
                     np.outer(x, np.ones_like(phi))], axis=-1).reshape(-1, 3)
    weights = np.repeat(w, len(phi)) * 2 * np.pi / len(phi)
    V = -COULOMB * sum(q / np.linalg.norm(r * grid - R, axis=1)
                       for q, R in zip(env.charges, env.vectors))
    rk = {k: r**k for k in range(1, 7)}
    B = point_charge_field(env, rk=rk, k=tuple(range(1, 7)), shielding=False)
    for k in range(1, 7):
        for q in range(k + 1):
            overlap = np.sum(weights * V * c_tensor(k, q, grid).conj())
            projected = (2 * k + 1) / (4 * np.pi) * overlap
            analytic = B[f"B{k}{q}"] + 1j * B.get(f"B{k}{q}i", 0.0)
            assert abs(projected - analytic) < 1e-9 * COULOMB / 2.1


def test_rotation_covariance():
    env = random_env()
    R = Rotation.from_euler("zyz", [0.3, 1.1, -2.0]).as_matrix()
    directions = np.random.default_rng(1).normal(size=(30, 3))
    for operation in (R, -R):                            # proper and improper
        before = potential(bare(env, k=(1, 2, 3, 4, 5, 6)), directions)
        after = potential(bare(env.rotated(operation), k=(1, 2, 3, 4, 5, 6)),
                          directions @ operation.T)
        np.testing.assert_allclose(after, before, rtol=1e-10)
    np.testing.assert_allclose(env.rotated(R).axes, R)
    with pytest.raises(ValueError):
        env.rotated(2 * R)


def test_radial_factor_and_shielding():
    env = octahedron()
    plain = point_charge_field(env, shielding=False)
    screened = point_charge_field(env)
    rk = radial_integrals("Yb3+")
    assert plain["B40"] == pytest.approx(bare(env)["B40"] * rk[4])
    assert screened["B40"] == pytest.approx(plain["B40"] * (1 + 0.0725))   # sigma_4(Yb) < 0
    assert screened["B20"] == pytest.approx(plain["B20"])
    assert point_charge_field(env, shielding={4: 0.5})["B40"] == pytest.approx(plain["B40"] / 2)
    assert set(point_charge_field(env, ion="Ni2+")) == {"B20", "B21", "B21i", "B22", "B22i", "B40",
                                                        "B41", "B41i", "B42", "B42i", "B43",
                                                        "B43i", "B44", "B44i"}
    with pytest.raises(ValueError, match="odd k"):
        point_charge_field(env, k=(3,))


def test_charge_derivative_groups_and_fit():
    crystal = read_cif(DATA / "yb2ti2o7.cif")
    env = crystal.environment("Yb1", n=8).choose_axes()
    groups = env.equivalent_groups()
    assert sorted(np.bincount(groups)) == [2, 6]         # O' and O(48f)
    names, M = point_charge_matrix(env, groups=groups)
    true = np.array([-1.3, -0.7])
    env.charges = true[groups]
    B = point_charge_field(env)
    np.testing.assert_allclose(M @ true, [B[n] for n in names], atol=1e-8)
    fitted = np.linalg.lstsq(M, np.array([B[n] for n in names]), rcond=None)[0]
    np.testing.assert_allclose(fitted, true, rtol=1e-10)


# B_n^m in meV (ground multiplet) from PyCrystalField 2.3.10, importCIF on the files in data/,
# with the quantisation axes it chose (lattice directions z, y).
PCF = {
    "yb2ti2o7": ("Yb1", 8, [1, 1, 1], [-1, 1, 0], (2 / 63, -2 / 1155, 4 / 27027),
                 {(2, 0): 0.535522, (4, 0): -0.0443088, (4, 3): -0.334726, (6, 0): 0.000329568,
                  (6, 3): -0.00302494, (6, 6): 0.00313667}),
    "naerse2": ("Er1", 6, [0, 0, 1], [1, 1, 0], (4 / 1575, 2 / 45045, 8 / 3864861),
                {(2, 0): -0.030686, (4, 0): -0.000261525, (4, 3): -0.00791373,
                 (6, 0): 7.33767e-07, (6, 3): -5.10437e-06, (6, 6): 6.70784e-06}),
    "pr2cuo4": ("Pr1", 8, [0, 0, 1], [0, 1, 0], (-52 / 2475, -4 / 5445, 272 / 4459455),
                {(2, 0): -0.708339, (4, 0): 0.0276933, (4, 4): -0.147099, (6, 0): 0.000222317,
                 (6, 4): 0.00479063}),
}
# Stevens B_n^m = theta_n * Lambda_nm * (-1)^m * B^n_m (Wybourne)
LAMBDA = {(2, 0): 1 / 2, (4, 0): 1 / 8, (4, 3): np.sqrt(35) / 2, (4, 4): np.sqrt(70) / 8,
          (6, 0): 1 / 16, (6, 3): np.sqrt(105) / 8, (6, 4): 3 * np.sqrt(14) / 16,
          (6, 6): np.sqrt(231) / 16}


@pytest.mark.parametrize("name", PCF)
def test_against_pycrystalfield(name):
    site, n, z, y, theta, reference = PCF[name]
    crystal = read_cif(DATA / f"{name}.cif")
    env = crystal.environment(site, n=n)
    for local in (env.choose_axes(z=crystal.cartesian(z), y=crystal.cartesian(y)),
                  env.choose_axes("symmetry")):
        B = point_charge_field(local)
        meV = 8.065543937                                 # cm^-1
        ours = {(k, q): theta[k // 2 - 1] * LAMBDA[k, q] * (-1) ** q * B[f"B{k}{q}"] / meV
                for k, q in reference}
        for key, value in reference.items():
            # 2e-5: PyCrystalField's rounded e^2 and a0, and the six printed figures
            assert abs(ours[key]) == pytest.approx(abs(value), rel=2e-5), (name, key)
        allowed = {f"B{k}{q}" for k, q in reference}
        assert all(v == 0 for key, v in B.items() if key not in allowed)
    explicit = point_charge_field(env.choose_axes(z=crystal.cartesian(z), y=crystal.cartesian(y)))
    for (k, q), value in reference.items():              # signs too, in the same frame
        assert np.sign(explicit[f"B{k}{q}"] * theta[k // 2 - 1] * (-1) ** q) == np.sign(value)


# --------------------------------------------------------------------------- superposition model

def test_superposition_reproduces_point_charges():
    env = random_env()
    env.charges[:] = -2.0
    R0 = 2.4
    power = {k: k + 1 for k in (2, 4, 6)}
    bbar = {k: 2.0 * COULOMB * radial_integrals("Er3+")[k] / R0 ** (k + 1) for k in power}
    model = superposition_model(env, bbar, power, R0, normalisation="wybourne")
    charges = point_charge_field(env, shielding=False)
    for name in charges:
        assert model[name] == pytest.approx(charges[name], abs=1e-9)


def test_stevens_intrinsic_parameters():
    """One ligand on z at R0: B_20 = 2 Abar_2, B_40 = 8 Abar_4, B_60 = 16 Abar_6."""
    env = Environment([[0, 0, 2.5]], -2)
    B = superposition_model(env, {2: 100.0, 4: 10.0, 6: 1.0}, {2: 7, 4: 12, 6: 11}, 2.5)
    assert (B["B20"], B["B40"], B["B60"]) == (200.0, 80.0, 16.0)


def test_superposition_fit():
    env = random_env()
    types = ["a", "a", "a", "b", "b", "b", "b"]
    intrinsic = {"a": {2: 300.0, 4: 60.0, 6: 20.0}, "b": {2: 150.0, 4: 40.0, 6: 30.0}}
    power = {2: 7.0, 4: 12.0, 6: 11.0}
    B = superposition_model(env, intrinsic, power, 2.4, types=types)
    fitted = lf.fit_superposition(env, B, power, 2.4, types=types)
    for kind, values in intrinsic.items():
        for k, value in values.items():
            assert fitted[kind][k] == pytest.approx(value, rel=1e-9)
    R = Rotation.from_euler("zyz", [0.2, 0.5, 0.8]).as_matrix()
    noisy = {n: v * 1.05 if n.startswith("B4") else v for n, v in B.items()}
    one = lf.fit_superposition(env, noisy, power, 2.4)
    assert one.keys() == power.keys()
    turned = env.rotated(R)                               # the weighted fit ignores the frame
    B_turned = superposition_model(turned, intrinsic, power, 2.4, types=types)
    np.testing.assert_allclose(
        list(lf.fit_superposition(turned, B_turned, power, 2.4).values()),
        list(lf.fit_superposition(env, B, power, 2.4).values()), rtol=1e-9)


def test_input_that_is_not_finite_or_has_negative_groups():
    env = Environment([[0, 0, 2.3]], [np.nan], ion="Er3+")
    with pytest.raises(ValueError, match="finite"):
        point_charge_field(env)
    env = Environment([[0, 0, 2.3]], [-2.0], ion="Er3+")
    with pytest.raises(ValueError, match="finite"):
        point_charge_field(env, rk={4: np.nan})
    with pytest.raises(ValueError, match="start at 0"):
        point_charge_matrix(env, groups=[-1])
