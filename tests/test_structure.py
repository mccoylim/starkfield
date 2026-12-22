"""CIF reading, environments and point-charge / superposition fields."""
import itertools
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from scipy.special import eval_legendre

from starkfield import structure as st
from starkfield.radial import radial_integrals
from starkfield.structure import (COULOMB, CIFError, Environment, continuous_shape_measure,
                                  parse_symop, point_charge_field, point_charge_matrix, read_cif,
                                  reference_shape, superposition_model)

DATA = Path(__file__).parent / "data"
UNIT_RK = {k: 1.0 for k in range(1, 7)}


def bare(env, k=(2, 4, 6)):
    """Point-charge parameters with <r^k> = 1 and no shielding."""
    return point_charge_field(env, rk=UNIT_RK, k=k, shielding=False)


def c_tensor(k, q, n):
    return st._spherical_tensors(k, np.atleast_2d(n))[k, q]


def potential(params, directions):
    """sum_kq B^k_q C^k_q(n), with B^k_-q = (-1)^q conj(B^k_q)."""
    total = 0.0
    for name, value in params.items():
        k, q, imaginary = int(name[1]), int(name[2]), name.endswith("i")
        term = (1j if imaginary else 1) * value * c_tensor(k, q, directions)
        total = total + (term.real if q == 0 else 2 * term.real)
    return total


# ----------------------------------------------------------------------------------- CIF reader

HEADER = """data_test
_cell_length_a 5.000(2)
_cell_length_b 5.000(2)
_cell_length_c 8.0000(13)
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 120
"""
ATOMS = """loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_disorder_group
Y1 Y3+ 0.3333 0.6667 0.25000(4) 1 .
O1 O-2 0.45 0.10(3) 0.10 0.5(1) 1
"""


def write(tmp_path, text):
    path = tmp_path / "case.cif"
    path.write_text(text, encoding="utf-8")
    return path


def test_numbers_quotes_operators_and_special_positions(tmp_path):
    text = ("# comment\n" + HEADER
            + "_publ_section_title\n;\nA title with 'quotes' and\n_a_fake\n;\n"
            "loop_\n_space_group_symop_id\n_space_group_symop_operation_xyz\n"
            "1 'x, y, z'\n2 \"-y, x-y, z\"\n3 '-x+y,-x,z'\n" + ATOMS)
    crystal = read_cif(write(tmp_path, text))
    assert crystal.cell[2] == 8.0 and crystal.cell_su[2] == pytest.approx(0.0013)
    assert crystal.cell_su[0] == pytest.approx(0.002)
    y, o = crystal.sites
    assert (y.element, y.oxidation, o.element, o.oxidation) == ("Y", 3, "O", -2)
    np.testing.assert_allclose(y.frac, [1 / 3, 2 / 3, 0.25], atol=1e-12)  # snapped onto the 3-fold
    assert y.su[2] == pytest.approx(4e-5) and o.su[1] == pytest.approx(0.03)
    assert not y.disordered and o.disordered and o.occupancy == 0.5 and o.disorder_group == "1"
    assert crystal.multiplicity("Y1") == 1 and crystal.multiplicity("O1") == 3
    assert crystal.site_symmetry("Y1") == "C3"
    env = crystal.environment("Y1", n=3)
    np.testing.assert_allclose(env.charges, -1.0)        # -2 times occupancy 1/2


@pytest.mark.parametrize("a, b", [("1/2+x, 1/2-y, -z", "x+1/2,-y+1/2,-z"),
                                  ("-X+Y, +y, 0.25+Z", "y-x,y,z+1/4"),
                                  ("x-y+0.3333, x+0.6667, z", "1/3+x-y, 2/3+x, z")])
def test_equivalent_operator_spellings(a, b):
    for first, second in zip(parse_symop(a), parse_symop(b)):
        np.testing.assert_allclose(first, second, atol=1e-12)


def test_missing_symmetry_and_other_errors(tmp_path):
    assert len(read_cif(write(tmp_path, HEADER + ATOMS)).operations) == 1
    assert len(read_cif(write(tmp_path, HEADER + "_space_group_IT_number 1\n" + ATOMS)).sites) == 2
    with pytest.raises(CIFError, match="no symmetry operation loop"):
        read_cif(write(tmp_path, HEADER + "_symmetry_space_group_name_H-M 'P 63/m'\n" + ATOMS))
    loop = "loop_\n_symmetry_equiv_pos_as_xyz\n"
    with pytest.raises(CIFError, match="do not form a group"):
        read_cif(write(tmp_path, HEADER + loop + "'x,y,z'\n'-y,x-y,z'\n" + ATOMS))
    with pytest.raises(CIFError, match="does not preserve"):
        read_cif(write(tmp_path, HEADER + loop + "'x,y,z'\n'-y,x,z'\n'-x,-y,z'\n'y,-x,z'\n"
                       + ATOMS))
    with pytest.raises(CIFError, match="do not fill"):
        read_cif(write(tmp_path, HEADER + ATOMS + "extra\n"))
    with pytest.raises(CIFError, match="_cell_length_a"):
        read_cif(write(tmp_path, ATOMS.join(["data_x\n", ""])))
    with pytest.raises(CIFError, match="unterminated quote"):
        read_cif(write(tmp_path, HEADER + "_chemical_name 'oops\n" + ATOMS))
    with pytest.raises(CIFError, match="cannot read symmetry"):
        parse_symop("x,y,w")
    # no data_ header
    assert len(read_cif(write(tmp_path, HEADER.replace("data_test\n", "") + ATOMS)).sites) == 2


@pytest.mark.parametrize("name, site, multiplicity, symmetry", [
    ("yb2ti2o7", "Yb1", 16, "D3d"), ("yb2ti2o7", "Ti1", 16, "D3d"), ("yb2ti2o7", "O1", 8, "Td"),
    ("yb2ti2o7", "O2", 48, "C2v"), ("naerse2", "Er1", 3, "D3d"), ("naerse2", "Se1", 6, "C3v"),
    ("pr2cuo4", "Pr1", 4, "C4v"), ("pr2cuo4", "Cu1", 2, "D4h"), ("pr2cuo4", "O2", 4, "D2d")])
def test_wyckoff_positions_of_known_structures(name, site, multiplicity, symmetry):
    crystal = read_cif(DATA / f"{name}.cif")
    assert crystal.multiplicity(site) == multiplicity
    assert crystal.site_symmetry(site) == symmetry


def test_neighbours_against_brute_force(tmp_path):
    text = """data_t
_cell_length_a 4.1
_cell_length_b 5.3
_cell_length_c 3.7
_cell_angle_alpha 63
_cell_angle_beta 118
_cell_angle_gamma 131
loop_
_atom_site_label
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
La1 0.11 0.23 0.37
O1 0.61 0.93 0.07
"""
    crystal = read_cif(write(tmp_path, text))
    brute = []
    for shift in itertools.product(range(-7, 8), repeat=3):
        for site in crystal.sites:
            d = np.linalg.norm(crystal.cartesian(site.frac - crystal.sites[0].frac + shift))
            if 0.05 < d <= 7.0:
                brute.append(d)
    found = crystal.neighbours("La1", rmax=7.0)
    np.testing.assert_allclose([a.distance for a in found], sorted(brute))
    assert [a.distance for a in crystal.neighbours("La1", n=25)] == [a.distance for a in found[:25]]


def test_mixed_ligand_site(tmp_path):
    """O/F sharing one position: one ligand with the average charge, and n counts positions."""
    cell = "".join(f"_cell_length_{x} 10\n" for x in "abc")
    rows = ["Y1 Y3+ 0.5 0.5 0.5 1"]
    for i, (axis, sign) in enumerate(itertools.product(range(3), (1, -1))):
        f = [0.5, 0.5, 0.5]
        f[axis] += 0.22 * sign
        rows += [f"O{i} O2- {f[0]} {f[1]} {f[2]} 0.75", f"F{i} F1- {f[0]} {f[1]} {f[2]} 0.25"]
    tags = "".join(f"_atom_site_{t}\n" for t in
                   ("label", "type_symbol", "fract_x", "fract_y", "fract_z", "occupancy"))
    crystal = read_cif(write(tmp_path, "data_m\n" + cell + "loop_\n" + tags + "\n".join(rows)))
    assert len(crystal.neighbours("Y1", n=6)) == 12
    env = crystal.environment("Y1", n=6)
    np.testing.assert_allclose(env.charges, -1.75)
    assert env.elements == ["O"] * 6 and env.find_symmetry()[1] == "Oh"


# ------------------------------------------------------------------------------ point charges

def octahedron(q=-2.0, R=2.3):
    return Environment(R * reference_shape("octahedron"), q, ion="Yb3+")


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


def random_env(seed=3, n=7):
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(n, 3))
    vectors *= rng.uniform(2.1, 2.9, size=(n, 1)) / np.linalg.norm(vectors, axis=1)[:, None]
    return Environment(vectors, rng.uniform(-2, 1, size=n), ion="Er3+")


def test_tensors_against_scipy():
    special = pytest.importorskip("scipy.special")
    if not hasattr(special, "sph_harm_y"):
        pytest.skip("scipy < 1.15")
    n = np.random.default_rng(0).normal(size=(20, 3))
    theta = np.arccos(n[:, 2] / np.linalg.norm(n, axis=1))
    phi = np.arctan2(n[:, 1], n[:, 0])
    ours = st._spherical_tensors(7, n)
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


def test_site_distances():
    env = read_cif(DATA / "yb2ti2o7.cif").environment("Yb1", n=8)
    a, x = 10.01247, 0.33180
    short = a * np.sqrt(3) / 8                            # 8b - 16d
    long = a * np.sqrt((x - 0.5) ** 2 + 2 * (0.125 - 0.5 + 0.25) ** 2)   # 48f - 16d
    np.testing.assert_allclose(sorted(env.distances), [short] * 2 + [long] * 6, rtol=1e-6)
    operations, name = env.find_symmetry()
    assert (env.ion, name, len(operations)) == ("Yb3+", "D3d", 12)


# -------------------------------------------------------------------------- point groups, axes

def rot(axis, n):
    return Rotation.from_rotvec(2 * np.pi / n * np.array(axis) / np.linalg.norm(axis)).as_matrix()


E, INV = np.eye(3), -np.eye(3)
X, Y, Z, D = [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]


def mirror(normal):
    return -rot(normal, 2)


def S(n):
    return mirror(Z) @ rot(Z, n)


# name: (generators, order, q divisor for even rank, real)
GROUPS = {
    "C1": ([E], 1, 1, False), "Ci": ([INV], 2, 1, False), "Cs": ([mirror(Z)], 2, 2, False),
    "C2": ([rot(Z, 2)], 2, 2, False), "C2h": ([rot(Z, 2), INV], 4, 2, False),
    "C2v": ([rot(Z, 2), mirror(Y)], 4, 2, True), "D2": ([rot(Z, 2), rot(X, 2)], 4, 2, True),
    "D2h": ([rot(Z, 2), rot(X, 2), INV], 8, 2, True), "C4": ([rot(Z, 4)], 4, 4, False),
    "S4": ([S(4)], 4, 4, False), "C4h": ([rot(Z, 4), INV], 8, 4, False),
    "C4v": ([rot(Z, 4), mirror(Y)], 8, 4, True), "D2d": ([S(4), rot(X, 2)], 8, 4, True),
    "D4": ([rot(Z, 4), rot(X, 2)], 8, 4, True), "D4h": ([rot(Z, 4), rot(X, 2), INV], 16, 4, True),
    "C3": ([rot(Z, 3)], 3, 3, False), "S6": ([rot(Z, 3), INV], 6, 3, False),
    "C3v": ([rot(Z, 3), mirror(Y)], 6, 3, True), "D3": ([rot(Z, 3), rot(Y, 2)], 6, 3, True),
    "D3d": ([rot(Z, 3), rot(Y, 2), INV], 12, 3, True), "C6": ([rot(Z, 6)], 6, 6, False),
    "C3h": ([rot(Z, 3), mirror(Z)], 6, 6, False), "C6h": ([rot(Z, 6), INV], 12, 6, False),
    "C6v": ([rot(Z, 6), mirror(Y)], 12, 6, True),
    "D3h": ([rot(Z, 3), mirror(Z), mirror(Y)], 12, 6, True),
    "D6": ([rot(Z, 6), rot(X, 2)], 12, 6, True), "D6h": ([rot(Z, 6), rot(X, 2), INV], 24, 6, True),
    "T": ([rot(Z, 2), rot(D, 3)], 12, 2, True), "Th": ([rot(Z, 2), rot(D, 3), INV], 24, 2, True),
    "Td": ([S(4), rot(D, 3)], 24, 4, True), "O": ([rot(Z, 4), rot(D, 3)], 24, 4, True),
    "Oh": ([rot(Z, 4), rot(D, 3), INV], 48, 4, True),
    "D4d": ([S(8), rot(X, 2)], 16, 8, True), "C5v": ([rot(Z, 5), mirror(Y)], 10, 5, True),
}


def closure(generators):
    group = [E]
    for g in group:                                       # the list grows while we walk it
        for h in generators:
            if all(np.abs(g @ h - k).max() > 1e-6 for k in group):
                group.append(g @ h)
    return group


def orbit_environment(name):
    """Orbits of three general points, each with its own charge: symmetry exactly ``name``."""
    vectors, charges = [], []
    seeds = [(2.0, 0.53, 0.31), (0.57, 2.31, 1.13), (1.21, 0.30, -2.17)]   # off all mirrors
    for charge, seed in zip((-2.0, -1.5, -1.0), seeds):
        for g in closure(GROUPS[name][0]):
            vectors.append(g @ seed)
            charges.append(charge)
    return Environment(np.array(vectors), np.array(charges), ion="Er3+")


@pytest.mark.parametrize("name", GROUPS)
def test_point_group_and_symmetry_axes(name):
    _, order, divisor, real = GROUPS[name]
    env = orbit_environment(name)
    R = Rotation.from_euler("zyz", [0.7, 1.3, 2.1]).as_matrix()
    noise = np.random.default_rng(2).normal(scale=0.003, size=env.vectors.shape)
    turned = env.rotated(R)
    operations, found = turned.find_symmetry(tol=0.02)
    assert (found, len(operations)) == (name, order)
    turned.vectors = turned.vectors + noise               # approximate symmetry
    assert turned.find_symmetry(tol=0.05)[1] == name
    B = bare(env.rotated(R).choose_axes("symmetry"))
    scale = max(abs(v) for v in B.values())
    for key, value in B.items():
        q = int(key[2])
        if q % divisor or (real and key.endswith("i")):
            assert abs(value) < 1e-8 * scale, key
    if name in ("Td", "O", "Oh"):                        # quantised along the cube axes
        assert B["B44"] == pytest.approx(np.sqrt(5 / 14) * B["B40"])


def test_near_symmetry_is_not_over_reported():
    env = octahedron()
    env.vectors[0] *= 1.1
    assert env.find_symmetry()[1] == "C4v"
    assert env.find_symmetry(tol=0.3)[1] == "Oh"
    linear = Environment([[0, 0, 2.0], [0, 0, -2.0]], -2)
    assert linear.find_symmetry()[1] == "Dinfh"


def test_user_and_inertia_axes():
    env = random_env()
    z, y = np.array([1.0, 2.0, 2.0]), np.array([0.0, 1.0, 0.5])
    local = env.choose_axes(z=z, y=y)
    np.testing.assert_allclose(local.axes @ z / 3, [0, 0, 1], atol=1e-12)
    assert abs((local.axes @ y)[0]) < 1e-12 and (local.axes @ y)[1] > 0
    assert np.linalg.det(local.axes) == pytest.approx(1)
    bar = Environment([[0.1, 0, 3], [0, 0.2, -3], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], -1)
    R = Rotation.from_euler("zyz", [0.4, 0.9, 0.2]).as_matrix()
    z_local = bar.rotated(R).choose_axes("inertia").axes @ [0, 0, 1]   # axes includes R
    assert abs(z_local[2]) > 0.99
    with pytest.raises(ValueError):
        env.choose_axes(z=z, y=z)
    with pytest.raises(ValueError):
        env.choose_axes("magic")


@pytest.mark.parametrize("shape, fold", [("octahedron", 4), ("trigonal_prism", 3),
                                         ("square_antiprism", 4), ("pentagonal_bipyramid", 5)])
def test_shape_axes_of_distorted_polyhedra(shape, fold):
    ideal = reference_shape(shape)
    vertices = 2.3 * ideal / np.linalg.norm(ideal, axis=1)[:, None]
    noisy = vertices + np.random.default_rng(5).normal(scale=0.04, size=vertices.shape)
    R = Rotation.from_euler("zyz", [1.0, 0.8, -0.5]).as_matrix()
    local = Environment(noisy, -2).rotated(R).choose_axes("shape")
    ideal_axis = local.axes @ [0, 0, 1]                   # ideal z seen in the chosen frame
    if shape == "octahedron":
        assert np.abs(ideal_axis).max() > 0.999
    else:
        assert abs(ideal_axis[2]) > 0.999
    # |B^k_q| of the q forbidden by the ideal axis does not depend on the x axis: the chosen z
    # must do as well as the ideal one on the same distorted ligands (within 30 %)
    def forbidden(environment):
        return np.sqrt(sum(v**2 for k, v in bare(environment).items() if int(k[2]) % fold))

    assert forbidden(local) < 1.3 * forbidden(Environment(noisy, -2))


def test_continuous_shape_measure():
    # literature: S(OC-6 / TPR-6) = 16.74, Alvarez et al., New J. Chem. 26, 996 (2002);
    # S(T-4 / SP-4) = 33.33, Cirera et al., Inorg. Chem. 43, 4651 (2004)
    assert continuous_shape_measure(reference_shape("trigonal_prism"),
                                    "octahedron") == pytest.approx(16.737, abs=2e-3)
    assert continuous_shape_measure(reference_shape("tetrahedron"),
                                    "square") == pytest.approx(100 / 3, abs=1e-6)
    env = octahedron().rotated(Rotation.from_euler("z", 0.3).as_matrix())
    env.vectors += [0.01, 0.0, 0.0]
    assert env.continuous_shape_measure("octahedron") < 0.01
    # the multistart labelling search agrees with all 720 labellings
    q = np.random.default_rng(1).normal(size=(6, 3))
    q_full = np.vstack([q, np.zeros(3)])
    q_full -= q_full.mean(axis=0)
    p = np.vstack([reference_shape("octahedron"), np.zeros(3)])
    best = 0.0
    for perm in itertools.permutations(range(6)):
        U, s, Vt = np.linalg.svd(q_full.T @ p[[*perm, 6]])
        s[-1] *= np.sign(np.linalg.det(U @ Vt))
        best = max(best, s.sum())
    brute = 100 * (1 - best**2 / ((q_full**2).sum() * (p**2).sum()))
    assert continuous_shape_measure(q, "octahedron") == pytest.approx(brute, rel=1e-9)
    with pytest.raises(ValueError):
        continuous_shape_measure(q, "cube")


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
    fitted = st.fit_superposition(env, B, power, 2.4, types=types)
    for kind, values in intrinsic.items():
        for k, value in values.items():
            assert fitted[kind][k] == pytest.approx(value, rel=1e-9)
    R = Rotation.from_euler("zyz", [0.2, 0.5, 0.8]).as_matrix()
    noisy = {n: v * 1.05 if n.startswith("B4") else v for n, v in B.items()}
    one = st.fit_superposition(env, noisy, power, 2.4)
    assert one.keys() == power.keys()
    turned = env.rotated(R)                               # the weighted fit ignores the frame
    B_turned = superposition_model(turned, intrinsic, power, 2.4, types=types)
    np.testing.assert_allclose(
        list(st.fit_superposition(turned, B_turned, power, 2.4).values()),
        list(st.fit_superposition(env, B, power, 2.4).values()), rtol=1e-9)


# -------------------------------------------------------------------------------------- export

def test_export_round_trip(tmp_path):
    env = read_cif(DATA / "yb2ti2o7.cif").environment("Yb1", n=8,
                                                      charges={"O1": -1.5, "O2": -1.25})
    env.to_cif(tmp_path / "env.cif")
    again = read_cif(tmp_path / "env.cif").environment("M0", n=8)
    assert again.ion == "Yb3+"
    for name, value in point_charge_field(env).items():
        assert point_charge_field(again)[name] == pytest.approx(value, rel=1e-6, abs=1e-6)
    lines = env.to_xyz(tmp_path / "env.xyz").splitlines()
    assert lines[0] == "9" and lines[2].startswith("Yb 0.0") and len(lines) == 11


def test_plot():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ax = octahedron().plot()
    assert ax.get_legend() is not None
    plt.close("all")
