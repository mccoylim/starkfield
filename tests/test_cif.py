"""CIF reading, symmetry operations, neighbours and ligand lists."""
import itertools
from pathlib import Path

import numpy as np
import pytest

from starkfield.cif import CIFError, Crystal, Site, parse_symop, read_cif

DATA = Path(__file__).parent / "data"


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


def test_without_oxidation_states_every_atom_is_a_ligand_and_it_is_said(tmp_path, caplog):
    tags = "".join(f"_atom_site_{t}\n" for t in
                   ("label", "type_symbol", "fract_x", "fract_y", "fract_z"))
    cell = "".join(f"_cell_length_{x} 10\n" for x in "abc")
    rows = "Y1 Y 0 0 0\nO1 O 0.22 0 0\nP1 P 0 0.3 0\n"
    crystal = read_cif(write(tmp_path, "data_n\n" + cell + "loop_\n" + tags + rows))
    env = crystal.environment("Y1", n=2, charges={"O": -2.0, "P": 5.0})
    assert env.elements == ["O", "P"]
    assert "every atom counts as a ligand" in caplog.text


def test_site_distances():
    env = read_cif(DATA / "yb2ti2o7.cif").environment("Yb1", n=8)
    a, x = 10.01247, 0.33180
    short = a * np.sqrt(3) / 8                            # 8b - 16d
    long = a * np.sqrt((x - 0.5) ** 2 + 2 * (0.125 - 0.5 + 0.25) ** 2)   # 48f - 16d
    np.testing.assert_allclose(sorted(env.distances), [short] * 2 + [long] * 6, rtol=1e-6)
    operations, name = env.find_symmetry()
    assert (env.ion, name, len(operations)) == ("Yb3+", "D3d", 12)


def test_short_reprs():
    crystal = read_cif(DATA / "yb2ti2o7.cif")
    assert repr(crystal).splitlines() == [
        "Crystal yb2ti2o7: 192 symmetry operations",
        "  a=10.0125 b=10.0125 c=10.0125 angstrom, alpha=90 beta=90 gamma=90 deg",
        "  4 sites: Yb1, Ti1, O1, O2"]
    assert repr(crystal.sites[0]) == "Site(Yb1: Yb +3, frac (0.5, 0.5, 0.5), occupancy 1)"
    assert "\n" not in repr(crystal.neighbours("Yb1", n=1)[0])
    crystal.sites = crystal.sites * 10                   # a long site list is cut
    assert repr(crystal).endswith("and 32 more") and len(repr(crystal).splitlines()) == 3


# ---------------------------------------------------------------- cases that once gave a wrong result


def cell_of(lattice):
    """(a, b, c, alpha, beta, gamma) of three row vectors."""
    a, b, c = lattice

    def angle(u, v):
        return np.degrees(np.arccos(u @ v / np.linalg.norm(u) / np.linalg.norm(v)))
    return (*np.linalg.norm(lattice, axis=1), angle(b, c), angle(a, c), angle(a, b))


def crystal_of(lattice, fractions):
    sites = [Site(f"O{i}", "O", np.array(f), np.zeros(3), oxidation=-2)
             for i, f in enumerate(fractions)]
    return Crystal(cell_of(lattice), sites, [parse_symop("x,y,z")])


def direct_distances(lattice, fractions, rmax, cells=6):
    """Distances from atom 0, summed over all cells; the coordinates are first moved to one cell."""
    shifts = np.array(list(itertools.product(range(-cells, cells + 1), repeat=3)))
    f = np.array(fractions) % 1
    d = np.linalg.norm((f[:, None] - f[0] + shifts) @ lattice, axis=2).ravel()
    return np.sort(d[(d > 0.05) & (d <= rmax)])


def test_neighbours_for_coordinates_outside_the_cell():
    rng = np.random.default_rng(1)
    for _ in range(20):
        lattice = np.diag(rng.uniform(4, 6, 3)) + rng.uniform(-1, 1, (3, 3))
        fractions = rng.uniform(-3, 3, (4, 3))
        found = [a.distance for a in crystal_of(lattice, fractions).neighbours(0, rmax=8.0)]
        np.testing.assert_allclose(found, direct_distances(lattice, fractions, 8.0), atol=1e-9)


@pytest.mark.parametrize("k", [3, 70, -70])
def test_very_skewed_cells(k):
    """The same crystal in the cell (a, b + k a, c + a - b): gamma is 1 or 179 degrees for |k| = 70."""
    lattice = np.array([[4.0, 0, 0], [0.7, 4.9, 0], [0.3, 0.9, 6.0]])
    U = np.array([[1, 0, 0], [k, 1, 0], [1, -1, 1]])
    fractions = np.random.default_rng(2).uniform(-1, 1, (3, 3))
    skewed = crystal_of(U @ lattice, fractions @ np.linalg.inv(U))
    assert abs(k) < 70 or min(skewed.cell[5], 180 - skewed.cell[5]) < 1.1
    expected = direct_distances(lattice, fractions, 9.0)
    for found, reference in ((skewed.neighbours(0, rmax=9.0), expected),
                             (skewed.neighbours(0, n=12), expected[:12])):
        np.testing.assert_allclose([a.distance for a in found], reference, atol=1e-8)
    for f1, f2 in itertools.combinations(fractions, 2):     # shortest distance over all images
        shifts = np.array(list(itertools.product(range(-3, 4), repeat=3)))
        exact = np.linalg.norm((f1 - f2 + shifts) @ lattice, axis=1).min()
        assert skewed._distance(f1 @ np.linalg.inv(U), f2 @ np.linalg.inv(U)) == pytest.approx(exact)


def test_repeated_operations_and_tabs(tmp_path):
    ops = "loop_\n_symmetry_equiv_pos_as_xyz\n'x,y,z'\n'-y,x-y,z'\n'-x+y,\t-x, z'\n"
    once = read_cif(write(tmp_path, HEADER + ops + ATOMS))
    twice = read_cif(write(tmp_path, HEADER + ops + "'x,y,z+1'\n'-y,x-y,z'\n" + ATOMS))
    for crystal in (once, twice):
        assert len(crystal.operations) == 3 and crystal.site_symmetry("Y1") == "C3"
        assert crystal.multiplicity("O1") == 3
    with pytest.raises(CIFError, match="do not form a group"):       # x + 0.02 is missing
        read_cif(write(tmp_path, HEADER + "loop_\n_symmetry_equiv_pos_as_xyz\n'x,y,z'\n'x+0.01,y,z'\n"
                       + ATOMS))


@pytest.mark.parametrize("tags", [
    "_space_group_IT_number ?\n_space_group_name_H-M_alt 'P -1'\n", "_space_group_name_Hall '-P 1'\n",
    "_space_group_name_H-M_alt 'P 1'\n_space_group_name_H-M_full 'P 2/m 2/m 2/m'\n",
    "_symmetry_space_group_name_Hall '-P 1'\n", "_symmetry_Int_Tables_number 2\n"])
def test_declared_group_without_operations(tmp_path, tags):
    with pytest.raises(CIFError, match="symmetry operation loop"):
        read_cif(write(tmp_path, HEADER + tags + ATOMS))
    p1 = "_space_group_IT_number 1\n_space_group_name_H-M_alt 'P 1'\n_space_group_name_Hall 'P 1'\n"
    assert len(read_cif(write(tmp_path, HEADER + p1 + ATOMS)).operations) == 1


CUBE = "data_c\n" + "".join(f"_cell_length_{x} 10\n" for x in "abc") + "loop_\n"


def test_sites_without_or_with_repeated_labels(tmp_path):
    tags = "".join(f"_atom_site_{t}\n" for t in ("type_symbol", "fract_x", "fract_y", "fract_z"))
    crystal = read_cif(write(tmp_path, CUBE + tags + "Er3+ 0 0 0\nO2- 0.2 0 0\nO2- 0.3 0 0\n"))
    assert [a.distance for a in crystal.neighbours("Er3+", rmax=3.5)] == pytest.approx([2, 3])
    assert [s.label for s in crystal.sites] == ["Er3+", "O2-_1", "O2-_2"]
    crystal = read_cif(write(tmp_path, CUBE + tags.replace("type_symbol", "label")
                             + "Er1 0 0 0\nO1 0.2 0 0\nO1 0.3 0 0\n"))
    assert [a.distance for a in crystal.neighbours("Er1", rmax=3.5)] == pytest.approx([2, 3])


@pytest.mark.parametrize("rows, match", [
    ("Er1 0 0 0 1\nO1 0.2 0 0 -1\n", "O1 has occupancy -1"),
    ("Er1 0 0 0 1\nO1 0.2 0 0 1.2\n", "O1 has occupancy 1.2"),
    ("Er1 0 0 0 1\nO1 0.2 0 0 0.7\nF1 1.2 0 0 0.6\n", "share a position")])
def test_impossible_occupancies(tmp_path, rows, match):
    tags = "".join(f"_atom_site_{t}\n" for t in ("label", "fract_x", "fract_y", "fract_z", "occupancy"))
    with pytest.raises(CIFError, match=match):
        read_cif(write(tmp_path, CUBE + tags + rows))
    thirds = "Er1 0 0 0 1\nO1 0.2 0 0 0.334\nF1 0.2 0 0 0.334\nN1 0.2 0 0 0.334\n"     # rounded
    assert len(read_cif(write(tmp_path, CUBE + tags + thirds)).sites) == 4


def test_neighbour_arguments():
    crystal = read_cif(DATA / "naerse2.cif")
    for bad in (dict(n=0), dict(n=-1), dict(rmax=0.0), dict(rmax=-2.0), dict(rmax=np.inf)):
        with pytest.raises(ValueError, match="n must be"):
            crystal.neighbours("Er1", **bad)


def test_site_rotations_are_those_of_the_site_not_of_the_crystal(tmp_path):
    """A C4v crystal with an ion on a mirror, y -> -y: g g^T may then differ along x and y, which
    the rotations of the crystal (they take the position to others) do not allow."""
    ops = ["x,y,z", "-x,-y,z", "-y,x,z", "y,-x,z", "x,-y,z", "-x,y,z", "-y,-x,z", "y,x,z"]
    text = ("data_t\n" + "".join(f"_cell_length_{x} 10\n" for x in "abc")
            + "".join(f"_cell_angle_{x} 90\n" for x in ("alpha", "beta", "gamma"))
            + "loop_\n_symmetry_equiv_pos_as_xyz\n" + "".join(f"'{o}'\n" for o in ops)
            + "loop_\n_atom_site_label\n_atom_site_type_symbol\n_atom_site_fract_x\n"
            "_atom_site_fract_y\n_atom_site_fract_z\nY1 Y 0.1 0 0\nY2 Y 0.12 0.23 0.05\n")
    crystal = read_cif(write(tmp_path, text))
    identity, mirror = sorted(crystal.site_rotations("Y1"), key=lambda R: -np.trace(R))
    np.testing.assert_allclose(identity, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(mirror, np.diag([1, -1, 1]), atol=1e-12)
    G = np.diag([9.0, 25.0, 49.0])
    assert all(np.allclose(R @ G @ R.T, G) for R in crystal.site_rotations("Y1"))
    assert not all(np.allclose(R @ G @ R.T, G) for R in crystal.rotations())
    only, = crystal.site_rotations("Y2")                        # C1: nothing to check with
    np.testing.assert_allclose(only, np.eye(3), atol=1e-12)
