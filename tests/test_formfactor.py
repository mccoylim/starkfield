"""Magnetic form factors: normalisation, radial-integral limits and PyCrystalField values."""
import logging

import numpy as np
import pytest
from scipy.special import spherical_jn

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


@pytest.mark.parametrize("ion", ["Er3+", "Nd3+"])
def test_higher_orders_against_a_slater_orbital(ion):
    """r R ~ r^4 exp(-z r) with <r^2> = 22.5 / z^2 gives <j4> and <j6> to better than a factor 1.7.

    The published fits have the prefactor s^2 in all orders; s^n would be wrong by 4 to 100 here."""
    r = np.linspace(0, 12, 6001)
    density = r**8 * np.exp(-2 * np.sqrt(22.5 / radial_integrals(ion)[2]) * r)
    density /= density.sum()
    for n in (4, 6):
        for q in (6.0, 9.0, 12.0):
            ratio = radial_bessel(ion, q, n) / (density @ spherical_jn(n, q * r))
            assert 1 / 1.7 < ratio < 1.7, (n, q)


def test_orbital_coefficient_of_multiplet_and_quenched_spin():
    """f = [L (j0 + j2) + 2 S j0] / (L + 2 S) with L and S along the moment."""
    q = np.array([1.0, 3.0, 6.0])
    j0, j2 = radial_bessel("Ni2+", q), radial_bessel("Ni2+", q, 2)

    def from_moments(L, S):
        return (L * (j0 + j2) + 2 * S * j0) / (L + 2 * S)
    # 3F4: S = 1, L = 3, J = 4 give g = 5/4 and projections S = (g - 1) J, L = (2 - g) J
    np.testing.assert_allclose(form_factor("Ni2+", q, moment="multiplet"), from_moments(3.0, 1.0))
    # quenched S = 1 with an orbital moment of 0.25 muB: g = 2.25
    np.testing.assert_allclose(form_factor("Ni2+", q, g=2.25, moment="spin"), from_moments(0.25, 1.0))
    assert form_factor("Ni2+", 3.0, g=2.25, moment="spin") > radial_bessel("Ni2+", 3.0)
    with pytest.raises(ValueError, match="moment="):
        form_factor("Ni2+", 3.0, g=2.25)
    with pytest.raises(ValueError, match="give g"):
        form_factor("Ni2+", 3.0, moment="spin")
    with pytest.raises(ValueError, match="moment must"):
        form_factor("Ni2+", 3.0, g=2.0, moment="quenched")


def test_warning_beyond_the_range_of_the_fits(caplog):
    with caplog.at_level(logging.WARNING, "starkfield"):
        radial_bessel("Mn2+", 4 * np.pi * 1.5)
        radial_bessel("Er3+", 4 * np.pi * 1.2)
        assert not caplog.records
        radial_bessel("Mn2+", [1.0, 4 * np.pi * 1.6])
        radial_bessel("Er3+", 4 * np.pi * 1.3)
    assert len(caplog.records) == 2 and "beyond the range" in caplog.text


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


def test_no_form_factor_without_a_moment():
    """f is a ratio of moments: undefined for g = 0 and J = 0."""
    for moment in ("multiplet", "spin"):
        with pytest.raises(ValueError, match="g = 0"):
            form_factor("Er3+", 1.0, g=0, moment=moment)
    with pytest.raises(ValueError, match="J = 0"):
        form_factor("Eu3+", 1.0)
