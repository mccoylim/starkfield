"""Radial tables: unit conversions, shielding and trends."""
import numpy as np
import pytest

from starkfield.constants import A0_ANGSTROM
from starkfield.radial import (ions, parse_ion, radial_integrals, shell_of,
                               shielding_factors, spin_orbit)


def test_ion_names_and_shells():
    assert parse_ion("Er3+") == parse_ion("Er+3") == ("Er", 3)
    assert parse_ion("Ni+") == ("Ni", 1) and parse_ion("Fe") == ("Fe", 0)
    expected = {"Ce3+": (3, 1), "Gd3+": (3, 7), "Er3+": (3, 11), "Yb3+": (3, 13), "Yb2+": (3, 14),
                "Lu3+": (3, 14), "U3+": (3, 3), "U4+": (3, 2), "Ti3+": (2, 1), "Mn2+": (2, 5),
                "Cu2+": (2, 9), "Ru3+": (2, 5), "Pt4+": (2, 6)}
    assert {ion: shell_of(ion) for ion in expected} == expected
    assert all(shell_of(ion) and radial_integrals(ion)[2] > 0 for ion in ions())
    assert radial_integrals("Zr+")[2] == 4.102 and spin_orbit("Zr+") == 347
    with pytest.raises(ValueError):
        shell_of("O2-")


def test_published_values_and_units():
    # Edvardsson & Klintenberg (1998), Er3+: <r^2> = 0.773 a0^2, sigma_2 = 0.544
    assert radial_integrals("Er3+", units="au")[2] == pytest.approx(0.773)
    assert radial_integrals("Er3+")[2] == pytest.approx(0.773 * 0.529177210903**2)
    assert radial_integrals("Er3+", units="au", shielded=True)[2] == pytest.approx(0.773 * 0.456)
    # Freeman et al. (1976), U4+
    assert radial_integrals("U4+", units="au")[6] == pytest.approx(47.774)
    assert shielding_factors("U4+") == {}
    # Haverkort (2005) is tabulated in angstrom
    assert radial_integrals("Cu2+") == {2: 0.295, 4: 0.210}
    assert radial_integrals("Cu2+", units="au")[4] == pytest.approx(0.210 / A0_ANGSTROM**4)
    assert spin_orbit("Cu2+") == 829 and spin_orbit("Ti3+") == 154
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
