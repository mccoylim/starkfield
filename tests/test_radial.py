"""Radial tables: unit conversions, shielding and trends."""
import logging

import numpy as np
import pytest

from starkfield.constants import A0_ANGSTROM
from starkfield.radial import (_doubts, _soc, ions, parse_ion, radial_integrals, shell_of,
                               shielding_factors, spin_orbit)


def test_ion_names_and_shells():
    assert parse_ion("Er3+") == parse_ion("Er+3") == ("Er", 3)
    assert parse_ion("Ni+") == ("Ni", 1) and parse_ion("Fe") == ("Fe", 0)
    expected = {"Ce3+": (3, 1), "Gd3+": (3, 7), "Er3+": (3, 11), "Yb3+": (3, 13), "Yb2+": (3, 14),
                "Lu3+": (3, 14), "U3+": (3, 3), "U4+": (3, 2), "Ti3+": (2, 1), "Mn2+": (2, 5),
                "Cu2+": (2, 9), "Ru3+": (2, 5), "Pt4+": (2, 6)}
    assert {ion: shell_of(ion) for ion in expected} == expected
    assert all(shell_of(ion) and radial_integrals(ion)[2] > 0 for ion in ions())
    assert radial_integrals("Zr+")[2] == 1.734 and spin_orbit("Zr+") == 347
    with pytest.raises(ValueError):
        shell_of("O2-")


def test_published_values_and_units():
    # Edvardsson & Klintenberg (1998), Er3+: <r^2> = 0.773 a0^2, sigma_2 = 0.544
    assert radial_integrals("Er3+", units="au")[2] == pytest.approx(0.773)
    assert radial_integrals("Er3+")[2] == pytest.approx(0.773 * 0.529177210903**2)
    assert radial_integrals("Er3+", units="au", shielded=True)[2] == pytest.approx(0.773 * 0.456)
    assert shielding_factors("Er3+") == {2: 0.544, 4: -0.0427, 6: -0.0310}
    # Freeman et al. (1976), U4+
    assert radial_integrals("U4+", units="au")[6] == pytest.approx(47.774)
    assert shielding_factors("U4+") == {}
    # Haverkort (2005) is tabulated in angstrom
    assert radial_integrals("Cu2+") == {2: 0.295, 4: 0.214}
    assert radial_integrals("Cu2+", units="au")[4] == pytest.approx(0.214 / A0_ANGSTROM**4)
    assert spin_orbit("Cu2+") == 829 and spin_orbit("Ti3+") == 154
    # rows that differ from PyCrystalField: Haverkort (2005); Koseki et al. (2019), tables S6, S7
    assert radial_integrals("Pd4+") == {2: 0.507, 4: 0.434}
    assert radial_integrals("Cd3+") == {2: 0.467, 4: 0.385}
    assert spin_orbit("Rh4+") == pytest.approx(0.191 * 8065.544, abs=0.6)        # eV
    assert [spin_orbit(x) for x in ("Pd3+", "W2+", "Re3+")] == [1640, 1500, 2500]
    with pytest.raises(KeyError):
        radial_integrals("Ce4+")


@pytest.mark.parametrize("k", [2, 4, 6])
def test_lanthanide_contraction(k):
    series = "Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu".split()
    values = [radial_integrals(f"{e}3+")[k] for e in series]
    assert np.all(np.diff(values) < 0)


def test_higher_charge_is_more_compact():
    for low, high in (("Ti2+", "Ti3+"), ("Fe2+", "Fe3+"), ("Mn2+", "Mn4+"), ("U3+", "U4+")):
        assert radial_integrals(high)[2] < radial_integrals(low)[2]


def test_moment_inequality():
    """<r^2>^2 <= <r^4> and <r^4>^2 <= <r^2> <r^6> for any density (Cauchy-Schwarz)."""
    for ion in ions():
        r = radial_integrals(ion)
        assert r[2] ** 2 < r[4] and (6 not in r or r[4] ** 2 < r[2] * r[6]), ion


D_SERIES = ("Ti V Cr Mn Fe Co Ni Cu", "Y Zr Nb Mo Tc Ru Rh Pd Ag Cd", "Hf Ta W Re Os Ir Pt Au")


def pairs(table):
    """(ion, more compact ion): next element with the same charge, next charge of an element."""
    for row in D_SERIES:
        lines = [[f"{e}{q}+" for e in row.split()] for q in range(1, 8)]
        lines += [[f"{e}{q}+" for q in range(1, 8)] for e in row.split()]
        for line in lines:
            known = [ion for ion in line if ion in table]
            yield from zip(known, known[1:])


def test_trends_of_the_transition_metals():
    """Without the doubtful rows, d shells contract; zeta grows along a series and with charge."""
    doubt_r, doubt_soc = (_doubts(f"transition_metal_{x}.csv") for x in ("r", "soc"))
    assert set(doubt_r) == {"W6+"}
    assert set(doubt_soc) == {"W2+", "W6+", "Re3+"}
    r2 = {ion: radial_integrals(ion)[2] for ion in ions()
          if shell_of(ion)[0] == 2 and ion not in doubt_r}
    zeta = {ion: z for ion, z in _soc().items() if ion not in doubt_soc}
    assert all(r2[b] < r2[a] for a, b in pairs(r2))
    assert all(zeta[b] >= zeta[a] for a, b in pairs(zeta))


def test_doubtful_rows_are_reported(caplog):
    with caplog.at_level(logging.WARNING, "starkfield"):
        radial_integrals("Zr+"), spin_orbit("Zr+")
        assert not caplog.records
        radial_integrals("W6+"), spin_orbit("Re3+")
    assert ["W6+" in caplog.messages[0], "Re3+" in caplog.messages[1]] == [True, True]


@pytest.mark.parametrize("ion", "Ta2+ Os2+ Os6+ Os7+ Ir2+ Ir3+ Pt2+ Pt4+ Au3+".split())
def test_no_spin_orbit_constant_without_a_source(ion):
    with pytest.raises(KeyError, match="no sourced value"):
        spin_orbit(ion)
