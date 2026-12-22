"""Point-group detection, quantisation axes, shape measure and export."""
import itertools
from pathlib import Path

import numpy as np
import pytest
from env_helpers import bare, octahedron, random_env
from scipy.spatial.transform import Rotation

from starkfield.cif import read_cif
from starkfield.environment import Environment, continuous_shape_measure, reference_shape
from starkfield.ligand_field import point_charge_field

DATA = Path(__file__).parent / "data"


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
    for write, name in ((env.to_cif, "env.cif"), (env.to_xyz, "env.xyz")):
        with pytest.raises(FileExistsError):
            write(tmp_path / name)
        assert write(tmp_path / name, overwrite=True) == (tmp_path / name).read_text(encoding="utf-8")


def test_plot():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ax = octahedron().plot()
    assert ax.get_legend() is not None
    plt.close("all")


def test_short_repr():
    env = read_cif(DATA / "yb2ti2o7.cif").environment("Yb1", n=8)
    head = "Environment Yb3+: 8 ligands (O 8), distances 2.168-2.443 angstrom"
    assert repr(env) == head                             # the point group is not computed here
    env.find_symmetry()
    assert repr(env) == head + "\n  point group D3d (tol 0.05 angstrom)"
    env.charges[0] = -1.0                                # the stored name is now stale
    assert repr(env) == head
    assert "point group" not in repr(env.rotated(np.eye(3)))


# ---------------------------------------------------------------- cases that once gave a wrong result


def test_unnamed_ion_and_ligands_survive_export(tmp_path):
    env = Environment([[0, 0, 2.0], [2.1, 0, 0], [0, 2.2, 0]], [-2, -2, -1])
    env.to_cif(tmp_path / "env.cif")
    again = read_cif(tmp_path / "env.cif").environment("M0", n=3)
    assert again.ion is None and again.elements == ["X"] * 3
    np.testing.assert_allclose(again.vectors, env.vectors, atol=1e-8)
    np.testing.assert_allclose(again.charges, env.charges)


def test_shape_measure_with_the_ion_off_the_centre_of_the_vertices():
    """The ion of a square pyramid is at the centre of its base, not at the mean of the vertices."""
    pyramid = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1.0]])
    R = Rotation.from_euler("zyz", [0.3, 1.1, -0.7]).as_matrix()
    turned = 2.3 * pyramid[[3, 1, 4, 0, 2]] @ R.T
    assert continuous_shape_measure(turned, pyramid) < 1e-9
    assert continuous_shape_measure(turned, pyramid, include_center=False) < 1e-9
    assert continuous_shape_measure(pyramid - [0, 0, 0.2], pyramid) > 0.1      # the ion counts
    assert continuous_shape_measure([[0, 0, 2.0]], np.array([[1.0, 0, 0]])) < 1e-9


def test_shape_measure_distinguishes_hands():
    chiral = np.array([[1, 0, 0], [0, 1.4, 0], [0, 0, 1.9], [-0.8, -0.9, 0.3]])
    assert continuous_shape_measure(chiral, chiral) < 1e-9
    assert continuous_shape_measure(-chiral, chiral) > 1
    assert continuous_shape_measure(-chiral, -chiral) < 1e-9


@pytest.mark.parametrize("points", [np.zeros((4, 3)), np.full((4, 3), np.nan)])
def test_points_without_a_shape(points):
    with pytest.raises(ValueError, match="no shape"):
        continuous_shape_measure(points, "tetrahedron")


def test_edges_of_the_reference_shapes():
    """Shortest edges in units of the centre-vertex distance, from elementary geometry."""
    edges = {"tetrahedron": [np.sqrt(8 / 3)] * 6, "square": [np.sqrt(2)] * 4,
             "octahedron": [np.sqrt(2)] * 12, "cube": [2 / np.sqrt(3)] * 12,
             "trigonal_prism": [np.sqrt(12 / 7)] * 9,
             "square_antiprism": [1 / np.sqrt(0.5 + 2**-2.5)] * 16,
             "pentagonal_bipyramid": [2 * np.sin(np.pi / 5)] * 5 + [np.sqrt(2)] * 10}
    for name, expected in edges.items():
        v = reference_shape(name)
        radius = np.linalg.norm(v, axis=1)
        np.testing.assert_allclose(radius, radius[0], rtol=1e-12)
        i, j = np.triu_indices(len(v), 1)
        found = np.sort(np.linalg.norm(v[i] - v[j], axis=1))[:len(expected)] / radius[0]
        np.testing.assert_allclose(found, expected, rtol=1e-12, err_msg=name)


@pytest.mark.parametrize("name", ["Td", "Th", "O", "Oh"])
def test_cubic_group_along_the_threefold_axis(name):
    """With z along [111] and y along a mirror normal or two-fold axis, all B^k_q are real."""
    B = bare(orbit_environment(name).choose_axes(z=[1, 1, 1]))
    scale = max(abs(v) for v in B.values())
    for key, value in B.items():
        if int(key[2]) % 3 or (key.endswith("i") and name != "Th"):
            assert abs(value) < 1e-8 * scale, key
    if name != "Th":
        assert abs(B["B43"]) == pytest.approx(np.sqrt(10 / 7) * abs(B["B40"]))
