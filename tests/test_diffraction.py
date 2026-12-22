"""Structure factors (extinction rules, Friedel's law) and multiple scattering (Ewald sphere)."""
import itertools
from math import pi, sqrt

import numpy as np
import pytest

from starkfield.cif import Crystal, Site, parse_symop
from starkfield.diffraction import multiple_scattering, reciprocal_lattice, structure_factor

FCC = [(0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0)]
HKL = np.array(list(itertools.product(range(-4, 5), repeat=3)))


def crystal(atoms, cell=(4.0, 4.0, 4.0, 90, 90, 90), operations=("x,y,z",)):
    """Crystal from [(element, position)] or [(element, position, occupancy)]."""
    sites = [Site(f"{a[0]}{i}", a[0], np.array(a[1], float), np.zeros(3), *a[2:])
             for i, a in enumerate(atoms)]
    return Crystal(cell, sites, [parse_symop(x) for x in operations])


def shifted(points, by):
    return [tuple(np.add(p, by)) for p in points]


def test_body_centred():
    f = structure_factor(crystal([("Fe", (0, 0, 0)), ("Fe", (.5, .5, .5))]), HKL, {"Fe": 9.45})
    np.testing.assert_allclose(f, np.where(HKL.sum(axis=1) % 2 == 0, 18.9, 0), atol=1e-12)


def test_face_centred_and_rock_salt():
    parity = HKL % 2
    unmixed = (parity == parity[:, :1]).all(axis=1)
    even = unmixed & (parity[:, 0] == 0)
    fcc = crystal([("Na", p) for p in FCC])
    np.testing.assert_allclose(structure_factor(fcc, HKL, {"Na": 1.0}), 4.0 * unmixed, atol=1e-12)
    salt = crystal([("Na", p) for p in FCC] + [("Cl", p) for p in shifted(FCC, (.5, .5, .5))])
    np.testing.assert_allclose(structure_factor(salt, HKL, {"Na": 3.0, "Cl": 9.0}),
                               np.where(even, 48.0, -24.0 * unmixed), atol=1e-12)


def diamond(a=3.567):
    return crystal([("C", p) for p in FCC + shifted(FCC, (.25, .25, .25))], (a, a, a, 90, 90, 90))


def test_diamond():
    """|F|^2 / b^2 = 64 (h+k+l = 4n), 32 (odd), 0 (4n + 2 or mixed)."""
    f2 = np.abs(structure_factor(diamond(), HKL, {"C": 1.0})) ** 2
    parity, total = HKL % 2, HKL.sum(axis=1)
    unmixed = (parity == parity[:, :1]).all(axis=1)
    expected = unmixed * np.select([total % 2 == 1, total % 4 == 0], [32, 64], 0)
    np.testing.assert_allclose(f2, expected, atol=1e-11)


def test_screw_axis_from_the_operations():
    """P 4_1: 00l only for l = 4n, and |F| is equal for hkl and -k h l."""
    p41 = crystal([("O", (.13, .27, .4))], (5, 5, 7, 90, 90, 90),
                  ("x,y,z", "-y,x,z+1/4", "-x,-y,z+1/2", "y,-x,z+3/4"))
    axis = np.array([(0, 0, n) for n in range(9)])
    f = np.abs(structure_factor(p41, axis, {"O": 5.8}))
    np.testing.assert_allclose(f, [23.2, 0, 0, 0] * 2 + [23.2], atol=1e-12)
    turned = np.stack([-HKL[:, 1], HKL[:, 0], HKL[:, 2]], axis=1)
    np.testing.assert_allclose(np.abs(structure_factor(p41, HKL, {"O": 5.8})),
                               np.abs(structure_factor(p41, turned, {"O": 5.8})), atol=1e-11)


TRICLINIC = crystal([("O", (.1, .2, .3), .7), ("Yb", (.6, .15, .8)), ("H", (.45, .7, .05))],
                    (4.1, 5.3, 6.2, 82, 97, 104))


def test_friedel():
    """F(-G) = F(G)* for real lengths; absorption breaks |F(G)| = |F(-G)| without an inversion."""
    lengths = {"O": 5.803, "Yb": 12.4, "H": -3.739}
    f, opposite = (structure_factor(TRICLINIC, s * HKL, lengths) for s in (1, -1))
    np.testing.assert_allclose(opposite, f.conj(), atol=1e-11)
    lengths["Yb"] = 12.4 - 3j
    f, opposite = (np.abs(structure_factor(TRICLINIC, s * HKL, lengths)) for s in (1, -1))
    assert np.abs(f - opposite).max() > 1


def test_absorbing_crystal_without_inversion():
    """The amplitude <kf| sum b delta(r - R) |ki> of plane waves, for the kf = ki + G of the module.

    CdTe: Cd at (000) and Te at (1/4 1/4 1/4), both + fcc, and b = b' - i b'' with b'' > 0 for an
    absorber, so F(111) = 4 (b_Cd + i b_Te) and F(-1-1-1) = 4 (b_Cd - i b_Te).
    """
    lengths = {"Cd": 4.87 - 0.70j, "Te": 5.80}
    cdte = crystal([("Cd", p) for p in FCC] + [("Te", p) for p in shifted(FCC, (.25, .25, .25))],
                   (6.48, 6.48, 6.48, 90, 90, 90))
    f = structure_factor(cdte, [(1, 1, 1), (-1, -1, -1)], lengths)
    expected = [4 * (4.87 - .70j + 5.80j), 4 * (4.87 - .70j - 5.80j)]
    np.testing.assert_allclose(f, expected, atol=1e-12)
    assert abs(f[0]) ** 2 < abs(f[1]) ** 2 - 200
    lengths = {"O": 5.803, "Yb": 12.4 - 3j, "H": -3.739}
    ki = np.array([0.7, -1.1, 2.3])
    for hkl in [(1, 2, -1), (-1, -2, 1), (0, 3, 2)]:
        kf = ki + hkl @ reciprocal_lattice(TRICLINIC)
        amplitude = 0
        for site, b in zip(TRICLINIC.sites, (0.7 * lengths["O"], lengths["Yb"], lengths["H"])):
            r = site.frac @ TRICLINIC.lattice
            amplitude += np.conj(np.exp(1j * kf @ r)) * b * np.exp(1j * ki @ r)
        assert structure_factor(TRICLINIC, hkl, lengths) == pytest.approx(amplitude, abs=1e-11)


def test_occupancy_labels_and_displacements():
    hkl, lengths = [1, 2, -1], {"O": 5.0, "Yb": 12.0, "H1": 99.0, "H2": -4.0}
    u = {"O": 0.01, "Yb": 0.004, "H": 0.03}
    g = 2 * pi * np.linalg.solve(TRICLINIC.lattice, hkl)     # a_i . G = 2 pi h_i
    expected = sum(b * np.exp(-g @ g * w / 2) * np.exp(-2j * pi * np.dot(hkl, x)) for b, w, x in [
        (3.5, .01, (.1, .2, .3)), (12, .004, (.6, .15, .8)), (-4, .03, (.45, .7, .05))])
    assert structure_factor(TRICLINIC, hkl, lengths, u) == pytest.approx(expected, abs=1e-12)
    assert structure_factor(TRICLINIC, (0, 0, 0), lengths, u) == pytest.approx(11.5)
    with pytest.raises(ValueError, match="scattering length for H2"):
        structure_factor(TRICLINIC, hkl, {"O": 1, "Yb": 1})
    with pytest.raises(ValueError, match="integers"):
        structure_factor(TRICLINIC, (0.5, 0, 0), lengths)


def energy(k):
    """meV; E = hbar^2 k^2 / 2m = 2.0721 k^2 (k in 1/angstrom)."""
    return 2.072125 * k * k


def test_multiple_scattering_by_hand():
    """Simple cubic, a = 4, reflection 100 in the (hk0) plane, in units of 2 pi/a.

    ki = (-1/2, y, 0), so G1 = (h, k, l) is on the sphere if h^2 - h + k^2 + l^2 + 2 y k = 0. For
    y = 1/2, i.e. k^2 = 1/2, the only solutions besides 000 and 100 are (0, -1, 0) and (1, -1, 0).
    """
    unit, sc = 2 * pi / 4, crystal([("Po", (0, 0, 0))])
    plane, lengths = ((1, 0, 0), (0, 1, 0)), {"Po": 2.0}
    found = multiple_scattering(sc, (1, 0, 0), energy(unit / sqrt(2)), plane, lengths, 0.01)
    assert {x[:2] for x in found} == {((0, -1, 0), (1, 1, 0)), ((1, -1, 0), (0, 1, 0))}
    for x in found:
        assert x.mismatch == pytest.approx(0, abs=1e-5) and x.strength == pytest.approx(16)
    # Off the condition, y = 0.55, both points miss by hypot(0.5, 0.45) - hypot(0.5, 0.55)
    k = np.hypot(.5, .55) * unit
    assert multiple_scattering(sc, (1, 0, 0), energy(k), plane, lengths, 0.01) == []
    found = multiple_scattering(sc, (1, 0, 0), energy(k), plane, lengths, 0.12)
    assert len(found) == 2
    for x in found:
        assert x.mismatch == pytest.approx(unit * (np.hypot(.5, .45) - np.hypot(.5, .55)), abs=1e-5)


@pytest.mark.parametrize("e", [14.0, 20.0, 40.0, 110.0])
def test_forbidden_reflection_of_diamond(e):
    """222 of diamond has F = 0 and appears by multiple scattering; against a direct search."""
    c, lengths = diamond(), {"C": 6.646}
    if e < 19:                                              # 2.0721 (G/2)^2 = 19.3 meV
        with pytest.raises(ValueError, match="energy >= 19.29"):
            multiple_scattering(c, (2, 2, 2), e, ((1, 1, 1), (1, -1, 0)), lengths)
        return
    assert abs(structure_factor(c, (2, 2, 2), lengths)) < 1e-10
    found = multiple_scattering(c, (2, 2, 2), e, ((1, 1, 1), (1, -1, 0)), lengths, 0.05)
    # sorted by mismatch; symmetry-equivalent processes tie up to the last digits
    assert found and np.diff([abs(x.mismatch) for x in found]).min() > -1e-9
    # direct search: ki from its two defining equations, 2 ki.G1 + G1^2 = mismatch (mismatch + 2k)
    unit, k = 2 * pi / 3.567, sqrt(e / 2.072125)
    g, side = unit * np.array([2, 2, 2]), np.array([1, -1, 0]) / sqrt(2)
    grid, sets = np.array(list(itertools.product(range(-12, 13), repeat=3))), []
    f2 = np.abs(structure_factor(c, grid, lengths)) ** 2 * np.abs(
        structure_factor(c, 2 - grid, lengths)) ** 2
    for sign in (1, -1):
        ki = -g / 2 + sign * sqrt(k * k - g @ g / 4) * side
        d = np.linalg.norm(ki + unit * grid, axis=1) - k
        on = (np.abs(d) < 0.05) & (f2 > 1e-6) & grid.any(axis=1) & (grid != 2).any(axis=1)
        sets.append({tuple(x) for x in grid[on].tolist()})
    assert {x.first for x in found} in sets
    swapped = multiple_scattering(c, (2, 2, 2), e, ((1, -1, 0), (1, 1, 1)), lengths, 0.05)
    assert {(x.second, x.first) for x in swapped} == {(x.first, x.second) for x in found}
    assert {x.first for x in swapped} in sets


def test_oblique_cell_and_bad_planes():
    lengths = {"O": 5.803, "Yb": 12.4, "H": -3.739}
    k, basis = 2.5, reciprocal_lattice(TRICLINIC)
    np.testing.assert_allclose(TRICLINIC.lattice @ basis.T, 2 * pi * np.eye(3), atol=1e-12)
    floor = ((1, 0, 0), (0, 1, 0))
    found = multiple_scattering(TRICLINIC, (1, 1, 0), energy(k), floor, lengths, 0.2)
    assert len(found) > 5
    for x in found:                                        # strengths against the structure factors
        assert tuple(np.add(x.first, x.second)) == (1, 1, 0) and abs(x.mismatch) <= 0.2
        f = structure_factor(TRICLINIC, [x.first, x.second], lengths)
        assert x.strength == pytest.approx(np.prod(np.abs(f) ** 2))
    for plane, message in [(((1, 0, 0), (0, 0, 1)), "does not lie"),
                           (((1, 1, 0), (2, 2, 0)), "parallel")]:
        with pytest.raises(ValueError, match=message):
            multiple_scattering(TRICLINIC, (1, 1, 0), 20.0, plane, lengths)
    with pytest.raises(ValueError, match="tolerance"):
        multiple_scattering(TRICLINIC, (1, 1, 0), 20.0, floor, lengths, tolerance=-0.1)
    with pytest.raises(ValueError, match="not all zero"):
        multiple_scattering(TRICLINIC, (0, 0, 0), 20.0, floor, lengths)


def test_default_tolerance():
    """4 A cubic at 2.6 meV: two processes miss the Ewald sphere by less than 0.05 1/angstrom."""
    c, plane = crystal([("Po", (0, 0, 0))]), ((1, 0, 0), (0, 1, 0))
    found = multiple_scattering(c, (1, 0, 0), 2.6, plane, {"Po": 2.0})
    assert len(found) == 2 and all(0.005 < abs(x.mismatch) <= 0.05 for x in found)


@pytest.mark.parametrize("arguments, message", [
    ({"energy": np.nan}, "energy"), ({"energy": -1.0}, "energy"), ({"energy": 0.0}, "energy"),
    ({"energy": np.inf}, "energy"), ({"tolerance": np.inf}, "tolerance"),
    ({"tolerance": np.nan}, "tolerance"), ({"lengths": {"Po": np.nan}}, "scattering length of Po"),
    ({"u_iso": {"Po": np.nan}}, "displacement of Po"), ({"hkl": (np.inf, 0, 0)}, "hkl"),
    ({"hkl": (1j, 0, 0)}, "hkl"), ({"plane": [(1, 0, 0)]}, "two vectors"),
    ({"plane": [(1, 0, 0), (0, np.nan, 0)]}, "plane")])
def test_nonsense_is_refused(arguments, message):
    given = {"crystal": crystal([("Po", (0, 0, 0))]), "hkl": (1, 0, 0), "energy": 20.0,
             "plane": ((1, 0, 0), (0, 1, 0)), "lengths": {"Po": 2.0}} | arguments
    with pytest.raises(ValueError, match=message):
        multiple_scattering(**given)


def test_structure_factor_refuses_nonsense():
    c = crystal([("Po", (0, 0, 0))])
    for hkl, lengths, message in [((np.inf, 0, 0), {"Po": 1.0}, "hkl"),
                                  ((1j, 0, 0), {"Po": 1.0}, "hkl"),
                                  ((1, 0, 0), {"Po": np.inf}, "finite")]:
        with pytest.raises(ValueError, match=message):
            structure_factor(c, hkl, lengths)
