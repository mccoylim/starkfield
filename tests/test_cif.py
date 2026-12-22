"""CIF reading, symmetry operations, neighbours and ligand lists."""
import itertools
from pathlib import Path

import numpy as np
import pytest

from starkfield.cif import CIFError, parse_symop, read_cif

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
