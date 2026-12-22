"""Magnetic form factors: normalisation, radial-integral limits and PyCrystalField values."""
import numpy as np
import pytest

from starkfield.formfactor import (available, coefficients, form_factor, hund_lande_g,
                                   radial_bessel)
from starkfield.radial import ions, parse_ion, radial_integrals


def _name(key):                                          # "Er3" -> "Er3+"
    element = key.rstrip("0123456789")
    charge = int(key[len(element):])
    return f"{element}{charge}+" if charge else element


def test_unit_value_at_zero_q():
    # the published fits are not constrained; their largest departure from 1 is 0.0023
    assert max(abs(radial_bessel(_name(k), 0.0) - 1) for k in available(0)) < 0.0025
    for n in (2, 4, 6):
        assert all(radial_bessel(_name(k), 0.0, n) == 0 for k in available(n))
    assert form_factor("Er3+", 0.0) == pytest.approx(1.0, abs=0.0025)


def test_small_q_limit_matches_radial_integrals():
    """<j0> = 1 - Q^2 <r^2>/6 and <j2> = Q^2 <r^2>/15, with independent <r^2> tables.

    The fits and the Hartree-Fock radial integrals differ by up to about 10 %."""
    q = 0.02 * 4 * np.pi
    checked = 0
    for ion in ions():
        element, charge = parse_ion(ion)
        if f"{element}{charge}" not in available(2) or element in ("Zr", "Pr"):
            continue
        r2 = radial_integrals(ion)[2]
        limit0 = (coefficients(ion)[[0, 2, 4, 6]].sum() - radial_bessel(ion, q)) / (q**2 / 6)
        limit2 = coefficients(ion, 2)[[0, 2, 4, 6]].sum() / (16 * np.pi**2 / 15)
        assert 0.90 < limit2 / r2 < 1.01, ion
        assert 0.90 < limit0 / r2 < 1.02, ion
        checked += 1
    assert checked >= 28


# (j0 + j2 (2-g)/g)^2 from PyCrystalField 2.3.10, pcf_lib.form_factors.RE_FormFactor
PCF = {"Yb3+": [0.9585228591432055, 0.6993043042760114, 0.28982094059055935, 0.05996073019304995],
       "Er3+": [0.9529563994962924, 0.6650261520308314, 0.2464195215940031, 0.042164582927242955],
       "Tb3+": [0.9363722848977851, 0.5745238599707393, 0.14995295385352597, 0.012174216664303225],
       "Nd3+": [0.9690415252917121, 0.7477129436920504, 0.3238075640265319, 0.06358868359396232]}


@pytest.mark.parametrize("ion", PCF)
def test_dipole_approximation_against_pycrystalfield(ion):
    q = np.array([1.0, 3.0, 6.0, 10.0])
    np.testing.assert_allclose(form_factor(ion, q) ** 2, PCF[ion], rtol=1e-12)


def test_lande_factors_and_d_ions():
    for ion, g in (("Ce3+", 6 / 7), ("Er3+", 6 / 5), ("Yb3+", 8 / 7), ("Gd3+", 2.0),
                   ("Ni2+", 5 / 4)):
        assert hund_lande_g(ion) == pytest.approx(g)
    with pytest.raises(ValueError):
        form_factor("Fe2+", 1.0)
    np.testing.assert_allclose(form_factor("Fe2+", 2.0, g=2), radial_bessel("Fe2+", 2.0))
    with pytest.raises(KeyError):
        coefficients("Ce3+")                             # the source tables have Ce2+ only
    assert set(available(6)) >= {"Er3", "U3"}
