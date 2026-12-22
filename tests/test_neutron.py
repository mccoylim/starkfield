"""Neutron cross-sections against sum rules, closed forms and PyCrystalField.

The PyCrystalField numbers were made with version 2.3.10b (R. Scheie, J. Appl. Cryst. 54, 356
(2021), 10.1107/S160057672001554X):

    lv = PyCrystalField.CFLevels.Bdict(ion, B)        # Stevens B_n^m in meV
    lv.diagonalize()
    lv.neutronSpectrum(E, Temp=T, Ei=25, ResFunc=lambda x: 0.8, gamma=0.2)

It returns sum_{n m} p_n |<m|J|n>|^2 Voigt(E) k'/k, with both widths FWHM; ours is (2/3) g_J^2
(gamma r0/2)^2 times that. PyCrystalField keeps only ``eigenvectors.real`` in the matrix elements,
which is right for a real Hamiltonian only (see ``test_complex_field``). It also skips initial
states with population below 1e-3, so T is chosen with no such state (40 K Er, 60 K Yb).
"""
import numpy as np
import pytest

from starkfield import Hamiltonian, Ion, free_ion
from starkfield.constants import G_S, K_B, MEV, MU_B
from starkfield.field import convert
from starkfield.formfactor import form_factor, radial_bessel
from starkfield.neutron import SIGMA_0, Neutron

E = np.array([-1.0, 0.0, 1.5, 3.0, 5.0, 7.0, 9.0, 12.0])          # meV

ER_PARAMS = {"B20": -3.0e-2, "B40": 2.0e-4, "B44": 1.0e-3, "B60": 1.5e-6, "B64": 8.0e-6}
ER_LEVELS = [0.0, 1.071496, 4.011802, 5.741151, 8.0045, 8.186609, 9.986217, 10.074902]
ER_SPECTRUM = [6.5465279664, 30.935280581, 5.5192078053, 5.4859723048, 0.84280502531,
               0.39774883243, 0.21003956668, 0.015134280875]

# Yb3+ with an O_2^2 term, and the same field turned by 45 degrees about z (O_2^2 -> O_2^-2)
YB_REAL = {"B20": 0.5, "B22": 0.8, "B40": 0.01}
YB_TURNED = {"B20": 0.5, "B2-2": 0.8, "B40": 0.01}
YB_LEVELS = [0.0, 6.278758, 16.855137, 28.238806]
YB_SPECTRUM = [0.64676071766, 9.6048491839, 0.17438917174, 0.043801112488, 0.077959581069,
               0.43458736615, 0.024059062387, 0.026836205002]
YB_TURNED_PCF = [0.059781385615, 0.88929262391, 0.015932522667, 0.0035058124053,
                 0.0015045422778, 0.0016515180386, 0.00098377414357, 0.0033462537971]


def solve(name, stevens, B=(0, 0, 0)):
    """Ground multiplet in a Stevens field given in meV."""
    ion = Ion(name, basis="multiplet")
    wybourne = convert(stevens, "stevens", "starkfield", ion, unit_from="meV", unit_to="cm^-1")
    h = sum(MU_B * b * (ion.operator("L" + a) + 2.00231930436 * ion.operator("S" + a))
            for a, b in zip("xyz", B)) + 0 * ion.operator("E0")
    for key, value in wybourne.items():
        k, q, imag = int(key[1]), int(key[2]), key.endswith("i")
        value = value * (1j if imag else 1)
        h = h + value * ion.C(k, q)
        if q:
            h = h + (-1) ** q * np.conj(value) * ion.C(k, -q)
    energies, vectors = np.linalg.eigh(h.toarray())
    return ion, energies, vectors


def spectrum(name, params, T):
    ion, energies, vectors = solve(name, params)
    ours = Neutron(ion, energies, vectors).spectrum(E, T=T, Ei=25, resolution=0.8, gamma=0.2)
    return ours / (2 / 3 * ion.lande_g() ** 2 * SIGMA_0), (energies - energies[0]) / MEV


@pytest.mark.parametrize("name, params, T, levels, reference", [
    ("Er3+", ER_PARAMS, 40, ER_LEVELS, ER_SPECTRUM),
    ("Yb3+", YB_REAL, 60, YB_LEVELS, YB_SPECTRUM)])
def test_against_pycrystalfield(name, params, T, levels, reference):
    ours, energies = spectrum(name, params, T)
    np.testing.assert_allclose(energies[::2], levels, atol=2e-6)
    np.testing.assert_allclose(ours, reference, rtol=2e-5)


def test_complex_field():
    """Turning the crystal about z cannot change the powder spectrum. PyCrystalField, which drops
    Im(eigenvectors), changes it by an order of magnitude; the levels stay the same."""
    turned, energies = spectrum("Yb3+", YB_TURNED, 60)
    np.testing.assert_allclose(energies[::2], YB_LEVELS, atol=2e-6)
    np.testing.assert_allclose(turned, YB_SPECTRUM, rtol=2e-5)
    assert YB_SPECTRUM[1] / YB_TURNED_PCF[1] > 10


def test_constant():
    """(gamma r0)^2 = 290.6 mb (Squires 1978, ch. 7), so (gamma r0/2)^2 = 72.65 mb."""
    assert SIGMA_0 == pytest.approx(72.65, abs=0.01)


@pytest.fixture(scope="module")
def er():
    ion, energies, vectors = solve("Er3+", {**ER_PARAMS, "B2-2": 0.01}, B=(1.0, 0.5, 2.0))
    return ion, Neutron(ion, energies, vectors)


@pytest.mark.parametrize("T", [0.05, 10.0, 300.0])
def test_sum_rule(er, T):
    ion, n = er
    total = 2 / 3 * ion.lande_g() ** 2 * 7.5 * 8.5 * SIGMA_0
    assert n.transitions(T)[1].sum() == pytest.approx(total, rel=1e-12)
    x = np.arange(-40, 40, 0.005)
    y = n.spectrum(x, T, None, resolution=lambda e0: 0.2 + 0.01 * abs(e0), normalised=True)
    assert np.trapezoid(y, x) == pytest.approx(total, rel=1e-8)


def test_directions_average_to_the_powder(er):
    _, n = er
    mean = sum(n.strengths(q) for q in np.eye(3)) / 3
    np.testing.assert_allclose(mean, n.strengths(), atol=1e-10)
    # Q along z sees only the moment components normal to z
    np.testing.assert_allclose(n.strengths((0, 0, 3.0)),
                               np.sum(np.abs(n.moments[:2]) ** 2, axis=0).T, atol=1e-10)


def test_both_moment_forms_agree_in_a_multiplet(er):
    ion, n = er
    _, energies, vectors = solve("Er3+", {**ER_PARAMS, "B2-2": 0.01}, B=(1.0, 0.5, 2.0))
    other = Neutron(ion, energies, vectors, form="multiplet")
    np.testing.assert_allclose(np.abs(other.moments), np.abs(n.moments), atol=1e-8)


def test_detailed_balance(er):
    _, n = er
    T = 12.0
    energy, sigma = n.transitions(T)
    N = len(n.energies)
    energy, sigma = energy.reshape(N, N), sigma.reshape(N, N)
    np.testing.assert_allclose(energy, -energy.T)
    np.testing.assert_allclose(sigma.T, sigma * np.exp(-energy * MEV / (K_B * T)),
                               atol=1e-12 * sigma.max())


def test_zeeman_doublet_closed_form():
    """Yb3+ multiplet in a field, from |7/2, -7/2>: |J_z|^2 = 49/4 (elastic) and
    |J_x|^2 + |J_y|^2 = J = 7/2 (to M = -5/2, at the energy g_J mu_B B)."""
    ion = Ion("Yb3+", basis="multiplet")
    g = ion.lande_g()
    energies, vectors = g * MU_B * 5.0 * ion.M, np.eye(8)
    energy, sigma = Neutron(ion, energies, vectors, form="multiplet").transitions(T=0)
    np.testing.assert_allclose(sigma[0], SIGMA_0 * 2 / 3 * g**2 * 49 / 4, rtol=1e-12)
    np.testing.assert_allclose(sigma[1], SIGMA_0 * 2 / 3 * g**2 * 7 / 2, rtol=1e-12)
    assert energy[1] == pytest.approx(g * MU_B * 5.0 / MEV)


def test_spectrum_options(er):
    _, n = er
    x = np.linspace(-3, 12, 301)
    args = dict(T=20.0, Ei=15.0, resolution=0.3, gamma=0.1)
    plain = n.spectrum(x, **args)
    flat = n.spectrum(x, **args, normalised=True)
    np.testing.assert_allclose(plain, flat * np.sqrt((15.0 - x) / 15.0), rtol=1e-12)

    def f(Q):
        return np.exp(-0.05 * np.asarray(Q) ** 2)

    Q = np.array([0.0, 1.0, 3.0])
    grid = n.sqw(Q, x, **args, form_factor=f, msd=0.004)
    np.testing.assert_allclose(grid, np.outer(plain, f(Q) ** 2 * np.exp(-0.004 * Q**2)))
    np.testing.assert_allclose(n.spectrum(x, **args, Q=3.0, form_factor=f, msd=0.004), grid[:, 2])

    def gauss(E, e0):
        s = 0.3 / np.sqrt(8 * np.log(2))
        return np.exp(-((E - e0) ** 2) / (2 * s**2)) / (s * np.sqrt(2 * np.pi))

    np.testing.assert_allclose(n.spectrum(x, 20.0, 15.0, 0.3, lineshape=gauss),
                               n.spectrum(x, 20.0, 15.0, 0.3), rtol=1e-10, atol=1e-12)
    # quasi-elastic line: its own Lorentzian width, or left out
    wide = n.spectrum(x, **args, gamma_elastic=2.0)
    without = n.spectrum(x, **args, elastic=False)
    zero = np.argmin(np.abs(x))
    assert without[zero] < wide[zero] < plain[zero]
    with pytest.raises(ValueError, match="Ei"):
        n.spectrum(x, 20.0, None, 0.3)


# ---------------------------------------------------------------- form factors

def intensity(n, Q, ion_name, low, high, **options):
    """Cross-section of the lines between ``low`` and ``high`` meV at each Q."""
    E = np.linspace(low, high, 4001)
    grid = n.sqw(Q, E, 1.0, None, 5.0, normalised=True, form_factor=ion_name, **options)
    return np.trapezoid(grid, E, axis=0)


@pytest.mark.parametrize("name, other", [("Yb3+", "2F5/2"), ("Sm3+", "6H7/2")])
def test_form_factor_inside_and_between_multiplets(name, other):
    """Inside a multiplet M(Q) = g_J J [j0 + (g_s - g_J)/((g_s - 1) g_J) j2], which is the usual
    j0 + (2 - g_J)/g_J j2 for g_s = 2; to another J of the same L S it is (L + g_s S)
    [j0 - j2/(g_s - 1)], since L + S has no matrix element there (Lovesey 1984, vol. 2)."""
    ion = Ion(name, basis="term")
    ground, excited = ion.states_of(), ion.states_of(other)
    n = Neutron(ion, np.where(ion.J == ion.ground.J, 0, 100 * MEV), np.eye(ion.dim))
    Q = np.array([0.0, 2.0, 4.0, 6.0])
    j0, j2, g = radial_bessel(name, Q, 0), radial_bessel(name, Q, 2), ion.lande_g()
    J = ion.ground.J
    inside = intensity(n, Q, name, -40, 40)
    f = j0 + (G_S - g) / ((G_S - 1) * g) * j2
    assert inside == pytest.approx(SIGMA_0 * 2 / 3 * g**2 * J * (J + 1) * f**2, rel=1e-6)
    # form_factor has g_s = 2, which matters most for Sm3+ (g_J = 2/7)
    assert inside / inside[0] == pytest.approx((form_factor(name, Q) / form_factor(name, 0.0)) ** 2,
                                               rel=1e-2)
    between = intensity(n, Q, name, 60, 140)
    strength = n.strengths()[ground, excited].sum() / (2 * J + 1)
    assert between == pytest.approx(SIGMA_0 * strength * (j0 - j2 / (G_S - 1)) ** 2, rel=1e-6)


def test_form_factor_of_a_singlet_ground_state():
    """Eu3+ 7F0 -> 7F1 has a dipole intensity and the form factor j0 - j2, though 7F0 has no g_J.
    <7F1||L + g_s S||7F0>^2 = 12 (g_s - 1)^2 for pure L S states."""
    ion = Ion("Eu3+", basis="term")
    scheme = Hamiltonian(ion, "Oh").solve({"zeta": 1300.0})
    assert scheme.degeneracy[:2].tolist() == [1, 3]
    gap = scheme.relative[1] / MEV
    Q = np.array([0.0, 2.0, 5.0])
    j0, j2 = radial_bessel("Eu3+", Q, 0), radial_bessel("Eu3+", Q, 2)
    y = intensity(Neutron(scheme), Q, "Eu3+", gap - 25, gap + 25)
    assert y == pytest.approx(SIGMA_0 * 2 / 3 * 12 * (G_S - 1) ** 2 * (j0 - j2 / (G_S - 1)) ** 2,
                              rel=1e-6)


def test_both_forms_agree_at_any_q_in_a_multiplet(er):
    ion, n = er
    _, energies, vectors = solve("Er3+", {**ER_PARAMS, "B2-2": 0.01}, B=(1.0, 0.5, 2.0))
    other = Neutron(ion, energies, vectors, form="multiplet")
    x = np.linspace(-5, 12, 60)
    for q in (None, [1.0, 2.0, -1.0]):
        a, b = (m.spectrum(x, 20.0, 15.0, 0.5, Q=3.0, form_factor="Er3+", direction=q, msd=0.01)
                for m in (n, other))
        np.testing.assert_allclose(a, b, rtol=1e-9)
        scalar = n.spectrum(x, 20.0, 15.0, 0.5, Q=3.0, direction=q, msd=0.01,
                            form_factor=lambda Q: form_factor("Er3+", Q))
        np.testing.assert_allclose(a, scalar, rtol=2e-3)            # g_s = 2 in form_factor
        assert not np.allclose(a, n.spectrum(x, 20.0, 15.0, 0.5, direction=q), rtol=0.1)


def test_multiplet_form_refuses_other_multiplets():
    scheme = Hamiltonian(Ion("Yb3+"), "D2d").solve({"zeta": 2900.0, "B20": 300.0})
    with pytest.raises(ValueError, match="L.S"):
        Neutron(scheme, form="multiplet")
    # a pure excited multiplet of the full basis is fine, with its own g_J
    ion = Ion("Yb3+")
    v = np.eye(14)[:, ion.states_of("2F5/2")]
    pure = Neutron(ion, np.zeros(6), v, form="multiplet", level="2F5/2")
    np.testing.assert_allclose(pure.moments, Neutron(ion, np.zeros(6), v).moments, atol=1e-12)
    np.testing.assert_allclose(pure.orbital, Neutron(ion, np.zeros(6), v).orbital, atol=1e-12)
    with pytest.raises(ValueError, match="J = 0"):
        Neutron(Ion("Eu3+", basis="multiplet"), [0.0], np.eye(1), form="multiplet")


def test_bad_arguments(er):
    _, n = er
    for q in ([0, 0, 0], [np.nan, 0, 1]):
        with pytest.raises(ValueError, match="direction"):
            n.transitions(5.0, q)
    for Ei in (0.0, -3.0, np.nan):
        with pytest.raises(ValueError, match="Ei"):
            n.spectrum(E, 5.0, Ei, 0.3)
    for T in (np.nan, -1.0):
        with pytest.raises(ValueError, match="T must"):
            n.spectrum(E, T, 15.0, 0.3)
    with pytest.raises(ValueError, match="Q must"):
        n.spectrum(E, 5.0, 15.0, 0.3, Q=np.nan)


def test_ground_doublet_in_a_tiny_field_at_zero_temperature():
    """1e-7 T splits the ground doublet: at T = 0 only the lower state scatters."""
    ion = Ion("Yb3+", basis="multiplet")
    h = Hamiltonian(ion, "D2d")
    scheme = h.solve({"B20": 300.0}, B=[0, 0, 1e-7])
    energy, sigma = Neutron(scheme).transitions(0.0)
    sigma = sigma.reshape(8, 8)
    assert sigma[0].sum() > 0 and not sigma[1:].any()
