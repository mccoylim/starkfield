"""Optical intensities against published numbers, closed forms, sum rules and group theory.

References
[ANL]  W. T. Carnall, H. Crosswhite, H. M. Crosswhite, Energy level structure and transition
       probabilities in the spectra of the trivalent lanthanides in LaF3, Argonne National
       Laboratory report (1978), 10.2172/6417825. Appendix IV/XII Table 2 (U^2), XIV (Omega).
[C68]  W. T. Carnall, P. R. Fields, K. Rajnak, J. Chem. Phys. 49, 4412 (1968), Table 1, as
       reprinted in italics in Table II of [DZ].
[DZ]   C. M. Dodson, R. Zia, Phys. Rev. B 86, 125102 (2012) (arXiv:1208.2642).
"""
import logging

import numpy as np
import pytest
from scipy import constants as sc

from starkfield import Hamiltonian, Ion, PointGroup, free_ion
from starkfield._rotations import block_diagonal, su2_from_rotation, wigner_d_su2
from starkfield.constants import G_S, K_B, MU_B
from starkfield.fit import datasets as ds
from starkfield.fit.data import DataFit
from starkfield.optical import (
    Transitions,
    absorption_spectrum,
    air_index,
    check_intensity,
    dipole_operator,
    einstein_a,
    emission_spectrum,
    expand_intensity,
    fit_judd_ofelt,
    free_ion_states,
    from_wavenumber,
    integrated_cross_section,
    intensity_basis,
    mcd_spectrum,
    omega_parameters,
    oscillator_strength,
    to_wavenumber,
    voigt,
)


@pytest.fixture(scope="module")
def free():
    cache = {}

    def get(name):
        if name not in cache:
            cache[name] = free_ion_states(Ion(name), free_ion(name))
        return cache[name]

    return get


def level_at(f, energy, J):
    """Level of angular momentum J nearest to ``energy`` above the ground level."""
    candidates = np.flatnonzero(f.J == J)
    return candidates[np.argmin(np.abs(f.energies[candidates] - f.energies[0] - energy))]


# ------------------------------------------------------------ U^(k) and magnetic dipole

# (final level energy in LaF3 cm^-1, J, U2, U4, U6) from the ground level, [ANL]
ER_U2 = (217, [(6712, 6.5, 0.0195, 0.1172, 1.4325), (10346, 5.5, 0.0276, 0.0002, 0.3942),
               (12597, 4.5, 0.0, 0.1587, 0.0072), (19337, 5.5, 0.7158, 0.4138, 0.0927),
               (18583, 1.5, 0.0, 0.0, 0.2225), (20715, 3.5, 0.0, 0.1465, 0.6272),
               (24756, 4.5, 0.0, 0.0243, 0.2147), (26631, 5.5, 0.9156, 0.5263, 0.1167),
               (27922, 7.5, 0.0213, 0.0039, 0.0735), (217, 7.5, 0.2463, 0.3803, 1.8611)])
ND_U2 = (235, [(2114, 5.5, 0.0194, 0.1072, 1.1639), (4098, 6.5, 0.0, 0.0135, 0.4549),
               (6148, 7.5, 0.0, 0.0, 0.0452), (11621, 1.5, 0.0, 0.2283, 0.0554),
               (12660, 2.5, 0.0006, 0.2337, 0.3983), (12768, 4.5, 0.0095, 0.0082, 0.1195),
               (13619, 3.5, 0.0011, 0.0406, 0.4272), (13691, 1.5, 0.0, 0.0025, 0.2347),
               (14899, 4.5, 0.0009, 0.0092, 0.0406), (17428, 2.5, 0.8975, 0.4126, 0.0346),
               (17469, 3.5, 0.0707, 0.1720, 0.0274), (235, 4.5, 0.1195, 0.1727, 0.6892)])


@pytest.mark.parametrize("name, data", [("Er3+", ER_U2), ("Nd3+", ND_U2)])
def test_squared_u_against_carnall_laf3(free, name, data):
    """[ANL] used the 1978 LaF3 free-ion fit, we use the 1989 one: worst difference 0.005."""
    f = free(name)
    ground, rows = data
    for energy, J, *reference in rows:
        i = level_at(f, energy - ground, J)
        assert abs(f.energies[i] - f.energies[0] - (energy - ground)) < 100
        np.testing.assert_allclose(f.u2[:, 0, i], reference, atol=0.0055, err_msg=str(energy))


# (ion, upper level, P'_MD x 1e8 of [C68] from the ground level)
MD_CARNALL = [("Pr3+", "3H5", 9.76), ("Nd3+", "4I11/2", 14.11), ("Pm3+", "5I5", 16.36),
              ("Sm3+", "6H7/2", 17.51), ("Eu3+", "7F1", 17.73), ("Tb3+", "7F5", 12.11),
              ("Dy3+", "6H13/2", 22.68), ("Ho3+", "5I7", 29.47), ("Er3+", "4I13/2", 30.82),
              ("Tm3+", "3H5", 27.25), ("Yb3+", "2F5/2", 17.76)]


@pytest.mark.parametrize("name, upper, reference", MD_CARNALL)
def test_md_oscillator_strength_against_carnall_1968(free, name, upper, reference):
    """[C68] is for the aquo ions, we use LaF3 free-ion parameters, hence 2 %."""
    f = free(name)
    u = f.find(upper)
    value = oscillator_strength(f.energies[u] - f.energies[0], 0, f.s_md[0, u],
                                2 * f.J[0] + 1)[1]
    assert value * 1e8 == pytest.approx(reference, rel=0.02)


def test_md_emission_rates_against_published(free):
    er = free("Er3+")
    nu = er.energies[1] - er.energies[0]
    a = einstein_a(nu, 0, er.s_md[1, 0], 14)[1]
    # [DZ] 10.17 s^-1 at 6534 cm^-1; the rate goes as nu^3
    assert a * (6534 / nu) ** 3 == pytest.approx(10.17, rel=2e-3)
    # Eu 5D0 -> 7F1, A = 14.65 s^-1 n^3: M. H. V. Werts, R. T. F. Jukes, J. W. Verhoeven,
    # Phys. Chem. Chem. Phys. 4, 1542 (2002), 10.1039/b107770h
    eu = free("Eu3+")
    up, low = eu.find("5D0"), eu.find("7F1")
    for n in (1.0, 1.5):
        a = einstein_a(eu.energies[up] - eu.energies[low], 0, eu.s_md[up, low], 1, n)[1]
        assert a == pytest.approx(14.65 * n**3, rel=0.02)


def test_pure_ls_md_reduced_element():
    """<J||L+gS||J-1>^2 = (g_s-1)^2 (S+L+J+1)(S+L-J+1)(J+S-L)(J-S+L)/(4J): 48/14 for Yb3+."""
    yb = free_ion_states(Ion("Yb3+"), {"zeta": 2900.0})
    assert yb.s_md[0, 1] == pytest.approx((G_S - 1) ** 2 * 48 / 14, rel=1e-12)


def test_er_laf3_lifetime_with_anl_matrix_elements(free):
    """4S3/2 of Er:LaF3 with Omega of [ANL] App. XIV: the rate from the U^2 printed in [ANL],
    summed with the Gaussian-units formula A = 64 pi^4 e^2 nu^3 chi S / (3 h (2J+1)), against
    ``FreeIon.radiative``. (The 1020 us quoted there from Weber 1967 is 11 % shorter.)"""
    omega = np.array([1.07, 0.28, 0.63]) * 1e-20
    rows = {217: (0, 0, 0.2225), 6712: (0, 0, 0.3419), 10346: (0, 0.0046, 0.0773),
            12597: (0, 0.0765, 0.2569), 15455: (0, 0.0001, 0.0228)}
    n, e_esu, h_cgs = 1.6, 4.80320471e-10, 6.62607015e-27
    chi = n * ((n**2 + 2) / 3) ** 2
    rate = sum(64 * np.pi**4 * e_esu**2 * (18583 - e) ** 3 * chi * np.dot(omega, u)
               / (3 * h_cgs * 4) for e, u in rows.items())
    result = free("Er3+").radiative("4S3/2", omega, n=n)
    assert result["lifetime"] == pytest.approx(1 / rate, rel=0.02)
    assert result["branching"].sum() == pytest.approx(1)


# ------------------------------------------------------------ sum rules

def random_intensity(group, seed=0, l=3):
    rng = np.random.default_rng(seed)
    free = {name: 1e-10 * rng.standard_normal() for name in intensity_basis(group, l)}
    return expand_intensity(free, group, l)


def test_sum_over_states_gives_reduced_elements_and_judd_ofelt(free):
    """sum_{M M' q} |<J M|D_q|J' M'>|^2 = sum Omega U^2 with Omega = sum |A_tp|^2/(2 lambda+1)."""
    er = free("Er3+")
    A = random_intensity("C1")
    lower, upper = er.states([0]), er.states([1])
    energies = np.concatenate([lower[0], upper[0]])
    vectors = np.hstack([lower[1], upper[1]])
    t = Transitions(er.ion, energies, vectors, A=A)
    s_ed, s_md = t.line_strength(slice(0, 16), slice(16, 30))
    assert s_md == pytest.approx(er.s_md[0, 1], rel=1e-10)
    assert s_ed == pytest.approx(er.s_ed(omega_parameters(A))[0, 1], rel=1e-10, abs=0)
    # multiplet oscillator strength = average over the initial states of the state-to-state ones
    f_states = 8 * np.pi**2 * sc.m_e * sc.c * np.diff(er.energies[:2])[0] * 100 / sc.h
    f_states *= t.intensity("isotropic")[16:, :16].sum() / 16 * 1e-4
    f_ed, f_md = oscillator_strength(er.energies[1] - er.energies[0], s_ed, s_md, 16)
    assert f_states == pytest.approx(f_ed + f_md, rel=1e-10, abs=0)


@pytest.fixture(scope="module")
def d2d():
    """Er3+ 4I term in a D2d field, with a random allowed set of intensity parameters."""
    ion = Ion("Er3+", basis="term")
    h = 2380 * ion.operator("zeta")
    h = h + 280 * ion.C(2, 0) - 800 * ion.C(4, 0) - 40 * ion.C(6, 0)
    h = h + 680 * (ion.C(4, 4) + ion.C(4, -4)) + 250 * (ion.C(6, 4) + ion.C(6, -4))
    energies, vectors = np.linalg.eigh(h.toarray())
    return Transitions(ion, energies, vectors, A=random_intensity("D2d", 3)), vectors


def test_orientation_average_and_interference(d2d):
    t, _ = d2d
    iso = t.intensity("isotropic", n=1.7)
    axes = np.eye(3)
    combos = [(e, sign * k) for e in axes for k in axes if e @ k == 0 for sign in (1, -1)]
    mean = sum(t.intensity(e, k, n=1.7) for e, k in combos) / len(combos)
    np.testing.assert_allclose(mean, iso, atol=1e-10 * iso.max())
    circular = t.intensity("+") + t.intensity("-")
    linear = t.intensity(axes[0], axes[2]) + t.intensity(axes[1], axes[2])
    np.testing.assert_allclose(circular, linear, atol=1e-10 * linear.max())
    # k -> -k flips only the ED-MD cross term; D2d is gyrotropic, so it is not zero
    e, k = np.array([1.0, 0, 0]), np.array([0.0, 0, 1])
    forward, back = t.intensity(e, k), t.intensity(e, -k)
    assert np.abs(forward - back).max() > 1e-3 * forward.max()


def test_einstein_relation_between_line_lists(d2d):
    """Thermal emission = 8 pi c n^2 nu^2 exp(-h c nu / kT) x absorption (McCumber), and the
    emission strengths are the rate matrix."""
    t, _ = d2d
    n, T = 1.8, 300.0
    a = t.lines("absorption", n=n)
    e = t.lines("emission", n=n)
    absorption = {(i, f): (nu, s) for nu, i, f, s in
                  zip(a.energy, a.initial, a.final, a.weighted(T))}
    checked = 0
    for nu, i, f, s in zip(e.energy, e.initial, e.final, e.weighted(T)):
        if s < 1e-3 * e.weighted(T).max():
            continue
        nu_a, f_abs = absorption[f, i]
        sigma = integrated_cross_section(f_abs)
        assert nu_a == nu
        assert s == pytest.approx(8 * np.pi * sc.c * 100 * n**2 * nu**2 * sigma
                                  * np.exp(-nu / (K_B * T)), rel=1e-6)
        checked += 1
    assert checked > 20
    rates = t.rates(n=n)
    assert np.sum(e.strength * e.g_initial) == pytest.approx(rates.sum(), rel=1e-6)


def test_polarised_emission_integrates_to_the_rate(d2d):
    """dA/dOmega averaged over directions and summed over two polarisations, times 4 pi."""
    t, _ = d2d
    total = t.lines("emission", initial=slice(16, 18))
    axes = np.eye(3)
    combos = [(e, sign * k) for e in axes for k in axes if e @ k == 0 for sign in (1, -1)]
    summed = 0
    for e, k in combos:
        summed += t.lines("emission", pol=e, k=k, initial=slice(16, 18)).strength.sum()
    assert summed / len(combos) * 2 * 4 * np.pi == pytest.approx(total.strength.sum(), rel=1e-9)


# ------------------------------------------------------------ symmetry

@pytest.mark.parametrize("group", ["D2d", "S4", "C3v", "D3", "Td", "C2"])
def test_effective_dipole_is_a_polar_vector_of_the_site(group):
    """U(g) (e.D) U(g)^+ = (g e).D for every operation; U acts with the rotation part of g."""
    ion = Ion("Er3+", basis="term")
    d = dipole_operator(ion, random_intensity(group, 5), group)
    np.testing.assert_allclose(d, d.conj().transpose(0, 2, 1), atol=1e-22)
    scale = np.abs(d).max()
    assert scale > 0
    e = np.array([0.3, -0.5, 0.81])
    for g in PointGroup(group).operations:
        u = su2_from_rotation(np.linalg.det(g) * g)
        rotation = block_diagonal([wigner_d_su2(v.J, u) for v in ion.levels]).toarray()
        left = rotation @ np.tensordot(e, d, 1) @ rotation.conj().T
        np.testing.assert_allclose(left, np.tensordot(g @ e, d, 1), atol=1e-9 * scale)


def test_intensity_parameter_counts():
    assert len(intensity_basis("D3")) == 12                 # Burdick et al. (2003), sec. 1
    assert intensity_basis("Ci") == {} and intensity_basis("Oh") == {}
    assert len(intensity_basis("C1")) == 81                 # sum of 2t + 1
    assert sorted(intensity_basis("D2d", l=2)) == ["A222i", "A232i", "A432i", "A442i", "A452i"]


def test_wrong_symmetry_is_rejected():
    ion = Ion("Er3+", basis="term")
    check_intensity(random_intensity("D2d"), "D2d")
    for bad in ({"A232": 1e-10}, {"A211": 1e-10}, {"A222i": 1e-10, "A232i": 0.0, "A231": 1e-10}):
        with pytest.raises(ValueError, match="site symmetry"):
            dipole_operator(ion, bad, "D2d")
    with pytest.raises(ValueError, match="no such"):
        dipole_operator(ion, {"A220": 1e-10})               # A_t0 is imaginary for even t
    with pytest.raises(ValueError, match="not independent"):
        expand_intensity({"A212": 1.0}, "D2d")


def irrep_of(group, ion, vectors):
    """Irrep name of each eigenvector ("1E"/"2E" merged)."""
    blocks = PointGroup(group).adapted_basis(ion).blocks
    weights: dict = {}
    for b in blocks:
        w = sum(np.sum(np.abs(v.conj().T @ vectors) ** 2, axis=0) for v in b.rows)
        name = "E" if b.irrep in ("1E", "2E") else b.irrep      # conjugate pair of S4
        weights[name] = weights.get(name, 0) + w
    names, weight = list(weights), np.array(list(weights.values()))
    assert np.all(weight.max(axis=0) > 1 - 1e-6)
    return np.array([names[i] for i in weight.argmax(axis=0)])


def forbidden(t, names, pol, k, allowed):
    """Largest intensity among pairs that are not allowed, and among the allowed ones."""
    s = t.intensity(pol, k)
    ok = np.array([[frozenset((a, b)) in allowed for b in names] for a in names])
    return s[~ok].max(), s[ok].max()


def pairs(*items):
    return {frozenset(p) for p in items}


def test_kramers_selection_rules_d2d(d2d):
    t, vectors = d2d
    names = irrep_of("D2d", t.ion, vectors)
    g6, g7 = sorted(set(names))
    same, cross = pairs((g6,), (g7,)), pairs((g6, g7))
    ed_only = Transitions(t.ion, t.energies, vectors, A=random_intensity("D2d", 3))
    ed_only.md = np.zeros_like(ed_only.md)
    md_only = Transitions(t.ion, t.energies, vectors)
    x, y, z = np.eye(3)
    # ED: E || c (B2) only between different irreps; E perpendicular c (E) between any
    bad, good = forbidden(ed_only, names, z, x, cross)
    assert bad < 1e-20 * good
    assert forbidden(ed_only, names, y, x, cross)[0] > 1e-3 * forbidden(ed_only, names, y, x,
                                                                        cross)[1]
    # MD: sigma has B || c (A2), only within one irrep
    bad, good = forbidden(md_only, names, "sigma", None, same)
    assert bad < 1e-20 * good


@pytest.mark.parametrize("group, params", [
    ("D2d", {"20": 300, "40": -600, "44": 500, "60": 100, "64": 200}),
    ("S4", {"20": 300, "40": -600, "44": 500 + 230j, "60": 100, "64": 200 - 150j}),
])
def test_non_kramers_selection_rules(group, params):
    """Eu3+ 7F0 -> 7F2 (ED) and 7F0 -> 7F1 (MD)."""
    ion = Ion("Eu3+", basis="term")
    h = 1300 * ion.operator("zeta")
    for name, value in params.items():
        k, q = int(name[0]), int(name[1])
        h = h + value * ion.C(k, q) if q == 0 else h + value * ion.C(k, q) + np.conj(value) * ion.C(
            k, -q)
    energies, vectors = np.linalg.eigh(h.toarray())
    names = irrep_of(group, ion, vectors)
    assert names[0].startswith("A")
    z_like = {"D2d": {"B2"}, "S4": {"B"}}[group]
    final = np.arange(4, 9)                                              # 7F2
    md = Transitions(ion, energies, vectors)
    ed = Transitions(ion, energies, vectors, A=random_intensity(group, 7), group=group)
    ed.md = np.zeros_like(ed.md)                                         # ED alone
    for e, allowed in (((0, 0, 1), z_like), ((0, 1, 0), {"E"})):        # pi, sigma
        s = ed.intensity(e, (1, 0, 0))[final, 0]
        ok = np.isin(names[final], list(allowed))
        assert ok.any() and (~ok).any()
        assert s[~ok].max() < 1e-20 * s[ok].max()
        assert s[ok].min() > 0
    ground_one = np.arange(1, 4)                                         # 7F1
    for pol, allowed in (("pi", {"E"}), ("sigma", {"A2"} if group == "D2d" else {"A"})):
        s = md.intensity(pol)[ground_one, 0]
        ok = np.isin(names[ground_one], list(allowed))
        assert s[~ok].max(initial=0) < 1e-20 * s[ok].max()


# ------------------------------------------------------------ Zeeman, spectra, units, fit

def test_zeeman_circular_lines(free):
    """Yb3+ in a field along z: helicity +/- drives Delta M = +/-1 at mu_B B (g' M' - g M)."""
    yb = free("Yb3+")
    e, v = yb.states([0, 1])
    b = 5.0
    t = Transitions(yb.ion, e, v).zeeman((0, 0, b))
    g = [yb.ion.lande_g("2F7/2"), yb.ion.lande_g("2F5/2")]
    for pol, delta in (("+", 1), ("-", -1)):
        lines = t.lines(pol=pol, tol=1e-3, cutoff=1e-12, initial=slice(0, 8), final=slice(8, 14))
        expected = sorted(e[8] - e[0] + MU_B * b * (g[1] * (m + delta) - g[0] * m)
                          for m in np.arange(-3.5, 4) if abs(m + delta) <= 2.5)
        np.testing.assert_allclose(np.sort(lines.energy), expected, atol=2e-3)
    x = np.linspace(10150, 10350, 4001)
    mcd = mcd_spectrum(t, x, T=2.0, fwhm=2.0)
    total = absorption_spectrum(t, x, T=2.0, fwhm=2.0, pol="+")
    assert np.abs(mcd).max() > 0.5 * total.max()
    np.testing.assert_allclose(mcd_spectrum(Transitions(yb.ion, e, v), x, T=2.0, fwhm=2.0), 0,
                               atol=1e-12 * total.max())


@pytest.mark.parametrize("shape, fwhm", [("gaussian", 2.0), ("lorentzian", 0.2),
                                         ("pseudo-voigt", 0.5), ("voigt", (2.0, 0.3))])
def test_spectrum_area(d2d, shape, fwhm):
    t, _ = d2d
    lines = t.lines("absorption", final=slice(16, 30), initial=slice(0, 16))
    x = np.arange(lines.energy.min() - 1000, lines.energy.max() + 1000, 0.02)
    y = absorption_spectrum(lines, x, T=20.0, fwhm=fwhm, shape=shape)
    assert np.trapezoid(y, x) == pytest.approx(
        integrated_cross_section(lines.weighted(20.0)).sum(), rel=1e-3, abs=0)
    y_nm = absorption_spectrum(lines, from_wavenumber(x[::500], "nm"), 20.0, fwhm, shape,
                               unit="nm")
    np.testing.assert_allclose(y_nm, y[::500], rtol=1e-6, atol=1e-30)


def test_emission_spectrum_of_one_manifold(d2d):
    t, _ = d2d
    lines = t.lines("emission", initial=slice(16, 30))
    x = np.arange(5000, 8000, 0.25)
    y = emission_spectrum(lines, x, T=10.0, fwhm=2.0)
    weights = np.exp(-(t.energies[16:30] - t.energies[16]) / (K_B * 10.0))
    mean_rate = weights @ t.rates()[16:30, :16].sum(axis=1) / weights.sum()
    assert np.trapezoid(y, x) == pytest.approx(mean_rate, rel=1e-6)


def test_units_and_air():
    assert to_wavenumber(1538.0, "nm") == pytest.approx(1e7 / 1538)
    assert to_wavenumber(195.0, "THz") == pytest.approx(195e12 / 2.99792458e10)
    # standard air at the He-Ne line, n - 1 = 2.765e-4 (Peck and Reeder 1972)
    assert air_index(632.99) - 1 == pytest.approx(2.765e-4, abs=5e-7)
    for unit in ("nm", "nm_air", "THz", "cm^-1"):
        assert to_wavenumber(from_wavenumber(6500.0, unit), unit) == pytest.approx(6500.0,
                                                                                  rel=1e-12)


def test_judd_ofelt_fit():
    """Er3+ bands with the [ANL] matrix elements: exact data give Omega back, noisy data scatter
    as the returned covariance says, and the MD part is removed first."""
    rows = ER_U2[1][:8]
    nu = np.array([r[0] - ER_U2[0] for r in rows], float)
    u2 = np.array([r[2:] for r in rows])
    s_md = np.where(np.arange(len(rows)) == 0, 2.6, 0.0)
    true = np.array([1.07, 0.28, 0.63]) * 1e-20
    f_ed, f_md = oscillator_strength(nu, u2 @ true, s_md, 16, 1.5)
    fit = fit_judd_ofelt(nu, f_ed + f_md, u2, 16, n=1.5, s_md=s_md)
    np.testing.assert_allclose(fit.omega, true, rtol=1e-10)
    assert fit.rms < 1e-15 and fit.f_md[0] > 0
    sigma = 2e-8
    rng = np.random.default_rng(1)
    draws = [fit_judd_ofelt(nu, f_ed + f_md + sigma * rng.standard_normal(len(nu)), u2, 16, n=1.5,
                            s_md=s_md, sigma=sigma) for _ in range(2000)]
    scatter = np.cov(np.array([d.omega for d in draws]).T)
    np.testing.assert_allclose(scatter, draws[0].covariance, rtol=0.12, atol=0.05 * scatter.max())
    with pytest.raises(ValueError, match="do not determine"):
        fit_judd_ofelt(nu[:3], f_ed[:3], u2[[4, 4, 4]], 16)


def test_level_scheme_adapter():
    """A LevelScheme (one energy per level, vectors for every state) is accepted as it is."""
    hamiltonian = pytest.importorskip("starkfield.hamiltonian")
    ion = Ion("Yb3+")
    params = {"zeta": 2900.0, "B20": 300.0, "B40": -200.0, "B44": 500.0, "B60": 50.0, "B64": 20.0}
    scheme = hamiltonian.Hamiltonian(ion, "D2d").solve(params)
    t = Transitions(scheme)
    np.testing.assert_allclose(t.energies, scheme.states)
    assert len(t.lines()) == len(scheme) * (len(scheme) - 1) / 2


# ------------------------------------------------------------ populations and parts of levels

@pytest.fixture(scope="module")
def yb_scheme():
    return Hamiltonian(Ion("Yb3+"), "D2d").solve({"zeta": 2900.0, "B20": 300.0, "B44": -500.0})


@pytest.mark.parametrize("T", [0.0, 1e-9, 1e-6, 5.0, 300.0])
@pytest.mark.parametrize("kind", ["absorption", "emission"])
def test_weights_do_not_depend_on_the_grouping(T, kind):
    """1e-6 T splits the ground doublet by about 5e-7 cm^-1. Whatever ``tol``, the total is
    sum_i p_i sum_f f_if with the population of every single state."""
    params = {"zeta": 2900.0, "B20": 300.0}
    t = Transitions(Hamiltonian(Ion("Yb3+")).solve(params, B=[0, 0, 1e-6]))
    low, high = slice(0, 8), slice(8, 14)
    initial, final = (low, high) if kind == "absorption" else (high, low)
    e = t.energies[initial] - t.energies[initial].min()
    p = (e == 0) if T == 0 else np.exp(-e / (K_B * T))
    p = p / p.sum()
    if kind == "absorption":
        nu = t.energies[high] - t.energies[low][:, None]
        s_md = np.sum(np.abs(t.md[:, high, low]) ** 2, axis=0).T
        single = oscillator_strength(nu, 0, s_md)[1].sum(axis=1)
    else:
        single = t.rates()[high, low].sum(axis=1)
    assert np.diff(t.energies[:2])[0] == pytest.approx(8 / 7 * MU_B * 1e-6, rel=0.02)
    for tol in (0.0, 1e-9, 1e-6, 1e-4, 1.0):
        lines = t.lines(kind, tol=tol, initial=initial, final=final)
        assert lines.weighted(T).sum() == pytest.approx(p @ single, rel=1e-9, abs=0)


def test_part_of_a_degenerate_level(yb_scheme):
    """Either state of a Kramers doublet absorbs unpolarised light as the doublet does."""
    t = Transitions(yb_scheme)
    whole = t.lines(initial=[0, 1], final=slice(8, 14))
    parts = [t.lines(initial=[i], final=slice(8, 14)) for i in (0, 1)]
    for i, part in enumerate(parts):
        assert part.strength == pytest.approx(whole.strength, rel=1e-9, abs=0)
        assert set(part.g_initial) == {1} and set(part.initial) == {i}
        # only half of the level's population takes part
        assert part.weighted(4.0) == pytest.approx(whole.weighted(4.0) / 2, rel=1e-9, abs=0)
    assert set(whole.g_initial) == {2}
    # a single final state: the two of a doublet add up
    split = [t.lines(initial=[0], final=[f]).strength.sum() for f in (8, 9)]
    assert sum(split) == pytest.approx(t.lines(initial=[0], final=[8, 9]).strength.sum(), abs=0)
    assert len(t.lines(initial=[0], final=[1])) == 0          # inside one level
    assert t.lines(initial=(1e6, 2e6)).weighted(5.0).size == 0


def test_absorption_follows_from_the_rates(yb_scheme):
    """Integral of sigma over wavenumber = (g_u/g_l) A / (8 pi c n^2 nu^2) (Fuechtbauer-Ladenburg),
    here from the ground doublet at T = 0 to the lowest excited doublet."""
    t, n = Transitions(yb_scheme), 1.6
    nu = t.energies[8] - t.energies[0]
    rate = t.rates(n=n)[8:10, :2].sum() / 2
    x = np.linspace(nu - 20, nu + 20, 2001)
    y = absorption_spectrum(t, x, 0.0, fwhm=2.0, n=n, final=[8, 9])
    c_cm = sc.c * 100
    assert np.trapezoid(y, x) == pytest.approx(rate / (8 * np.pi * c_cm * n**2 * nu**2), rel=1e-6,
                                               abs=0)


# ------------------------------------------------------------ signs

def test_sign_of_the_interference():
    """Rosenfeld: a transition with rotatory strength R = Im(<i|d|f>.<f|m|i>) > 0 absorbs more
    left circular light (positive helicity). For random orientation |E.d + (k x E).m|^2 gives
    I(+) - I(-) = 4 R/3 (L. Rosenfeld, Z. Phys. 52, 161 (1929), 10.1007/BF01342393)."""
    ion = Ion("Er3+", basis="term")
    h = Hamiltonian(ion, "D3")
    scheme = h.solve({"zeta": 2380.0, "B20": 200.0, "B40": -500.0, "B43": 600.0, "B60": 90.0})
    A = random_intensity("D3", 2)
    t = Transitions(scheme, A=A, group="D3")
    v = scheme.vectors
    length = 1.9307963e-11                          # hbar/(2 m c), cm: the moment mu_B/(e c)
    d = np.array([-v.conj().T @ x @ v for x in dipole_operator(ion, A)])
    m = np.array([-length * v.conj().T @ (ion.operator("L" + a) + G_S * ion.operator("S" + a)) @ v
                  for a in "xyz"])
    rotatory = np.imag(np.sum(d.conj() * m, axis=0))              # [f, i], <i|d|f> = conj <f|d|i>
    axes = np.vstack([np.eye(3), -np.eye(3)])
    measured = np.mean([t.intensity("+", k) - t.intensity("-", k) for k in axes], axis=0)
    scale = np.abs(measured).max()
    assert scale > 1e-3 * t.intensity().max()
    assert np.abs(measured - 4 / 3 * rotatory).max() < 1e-6 * scale


def test_zeeman_of_the_electric_dipole(yb_scheme):
    """States dressed by ``zeeman`` against states solved in the oblique field, ED and MD."""
    B, params = np.array([3.0, -2.0, 4.0]), yb_scheme.params
    A = random_intensity("D2d", 4)
    dressed = Transitions(yb_scheme, A=A).zeeman(B)
    solved = Transitions(Hamiltonian(Ion("Yb3+"), "D2d").solve(params, B=B), A=A)
    for d in (dressed.ed, dressed.md):
        assert np.abs(d - d.conj().transpose(0, 2, 1)).max() < 1e-12 * np.abs(d).max()
    for pol in ("isotropic", "pi", "+"):
        a, b = dressed.intensity(pol), solved.intensity(pol)
        assert np.abs(a - b).max() < 1e-9 * b.max()


# ------------------------------------------------------------ arguments and limits

def test_judd_ofelt_covariance_of_nearly_dependent_bands(caplog):
    u2 = np.array([[1, 1, 0], [1, 1 + 1e-6, 0], [0, 0, 1], [0, 0, 2.0]])
    with caplog.at_level(logging.WARNING, "starkfield"):
        good = fit_judd_ofelt(1e4, np.ones(4) * 1e-6, np.eye(4, 3) + 0.1, 16, sigma=1e-8)
        assert good.condition < 10 and not caplog.records
        fit = fit_judd_ofelt(1e4, u2 @ [1.0, 2.0, 3.0] * 1e-8, u2, 16, sigma=1e-8)
    assert fit.condition == pytest.approx(4e6, rel=0.01) and "conditioned" in caplog.text
    # exact inverse: Omega_4 = (y2 - y1)/1e-6 for these rows
    unit = oscillator_strength(1e4, 1e-20, 0, 16)[0]
    assert fit.errors[1] * 1e20 == pytest.approx(np.sqrt(2) * 1e-8 / unit / 1e-6, rel=1e-6)
    assert fit.errors[2] * 1e20 == pytest.approx(1e-8 / unit / np.sqrt(5), rel=1e-6)
    worst = np.array([[1, 1, 0], [1, 1 + 1e-8, 0], [0, 0, 1], [0, 0, 2.0]])
    cov = fit_judd_ofelt(1e4, np.ones(4) * 1e-6, worst, 16, sigma=1e-8).covariance
    assert np.all(np.diag(cov) > 0)
    assert np.linalg.eigvalsh(cov)[0] > -1e-14 * np.trace(cov)


def test_intensity_values_are_checked():
    for bad, message in (({"A232i": np.nan}, "finite"), ({"A232": 1e-10 + 2e-10j}, "complex")):
        for call in (lambda a: check_intensity(a, "D2d"), omega_parameters,
                     lambda a: expand_intensity(a, "D2d"),
                     lambda a: dipole_operator(Ion("Yb3+"), a)):
            with pytest.raises(ValueError, match=message):
                call(bad)
    for name in ("A210", "A212", "B20", "A232j"):
        with pytest.raises(ValueError, match="no such|site symmetry"):
            check_intensity({name: 0.0 if name != "A210" else 1.0}, "Oh")
    with pytest.raises(ValueError, match="no such"):
        check_intensity({"A212": 1e-10}, "D2d")


def test_bad_arguments_and_limits(yb_scheme):
    t = Transitions(yb_scheme)
    for widths in ((-1.0, 0.0), (1.0, -0.5), (np.nan, 1.0), (0.0, 0.0)):
        with pytest.raises(ValueError, match="width"):
            voigt(0.0, *widths)
    for options in (dict(pol="+", k=[0, 0, 0]), dict(pol=[0, 0, 0], k=[0, 0, 1]),
                    dict(pol=[1, 0, 0], k=[0, 0, 0]), dict(pol=[1, 0, 0], k=[0, np.nan, 1])):
        with pytest.raises(ValueError, match="zero|finite"):
            t.lines(**options)
    for T in (-1.0, np.nan):
        with pytest.raises(ValueError, match="T must"):
            t.lines().weighted(T)
    with pytest.raises(ValueError, match="3-vector"):
        t.zeeman([0, 0, np.nan])
    yb = free_ion_states(Ion("Yb3+"), {"zeta": 2900.0})
    ground = yb.radiative(0)
    assert ground["lifetime"] == np.inf and len(ground["A_md"]) == len(ground["branching"]) == 0


@pytest.mark.parametrize("unit", ["nm", "nm_air", "THz", "cm^-1"])
def test_emission_per_unit_of_the_axis(yb_scheme, unit):
    """With ``per="axis"`` the integral over the axis is the rate, whatever its unit."""
    lines = Transitions(yb_scheme).lines("emission", initial=slice(8, 14), final=slice(0, 8))
    ends = from_wavenumber([lines.energy.min() - 60, lines.energy.max() + 60], unit)
    x = np.linspace(*np.sort(ends), 20001)
    y = emission_spectrum(lines, x, 100.0, 5.0, unit=unit, per="axis")
    assert np.trapezoid(y, x) == pytest.approx(lines.weighted(100.0).sum(), rel=1e-6)
    with pytest.raises(ValueError, match="per"):
        emission_spectrum(lines, x, 100.0, per="nm")


# ---------------------------------------------------------------- the axis setting

#: Nd3+:YVO4, F. G. Anderson et al., Phys. Rev. B 50, 14802 (1994), Table IV (cm^-1); their x lies
#: in a mirror plane (p. 14807).
ND_YVO4 = {"B20": -141, "B40": 616, "B60": -1158, "B44": 1008, "B64": -285}


@pytest.fixture(scope="module")
def nd_yvo4():
    return Hamiltonian(Ion("Nd3+"), "D2d").solve({**free_ion("Nd3+"), **ND_YVO4})


@pytest.mark.parametrize("symbol, ratio, spread", [("-4m2", 0.270, 1e-3), ("D2d", 0.82, 0.01)])
def test_branching_ratio_needs_the_right_setting(nd_yvo4, symbol, ratio, spread):
    """R of the two pi lines into the lower Y1 state at 0.31 T, 45 degrees from c: 0.270 printed,
    0.29(2) measured (arXiv:1002.2917, p. 4). J mixing leaves a weak dependence on the intensity
    parameters, so the median over random sets is compared."""
    y1 = int(nd_yvo4.degeneracy[:nd_yvo4.multiplet("4F3/2").indices[0]].sum())
    field = 0.31 * np.array([np.sin(np.pi / 4), 0, np.cos(np.pi / 4)])
    found = []
    for seed in range(21):
        A = random_intensity(symbol, seed)
        lines = Transitions(nd_yvo4, A=A, group=symbol).zeeman(field)
        lower, upper = lines.ed[2, y1, :2]
        found.append(abs(upper / lower) ** 2)
    assert np.median(found) == pytest.approx(ratio, abs=spread)


def settings_said(caplog, call):
    caplog.clear()
    with caplog.at_level(logging.WARNING, "starkfield"):
        call()
    return [r.getMessage() for r in caplog.records if "axis setting" in r.getMessage()]


@pytest.mark.parametrize("group, other", [("D2d", '"-4m2"'), ("d3h", '"-6m2"'), ("D3", '"x"'),
                                          ("3m", '"x"'), ("D3d", '"x"')])
def test_unstated_setting_is_said_once_per_call(caplog, group, other):
    basis = intensity_basis(group)
    free = {name: 1e-10 for name in basis}
    A = expand_intensity(free, group)
    ion = Ion("Yb3+")
    calls = [lambda: intensity_basis(group), lambda: expand_intensity(free, group),
             lambda: check_intensity(A, group), lambda: dipole_operator(ion, A, group)]
    if A:                                                    # D3d has inversion: no A
        calls.append(lambda: Transitions(ion, np.zeros(ion.dim), np.eye(ion.dim), A=A,
                                         group=group))
    for call in calls:
        said = settings_said(caplog, call)
        assert len(said) == 1 and other in said[0]
    # one group object, as a fit holds it: once, however often it is used
    site = PointGroup(group)
    assert len(settings_said(caplog, lambda: [intensity_basis(site) for _ in range(3)])) == 1
    assert not settings_said(caplog, lambda: dipole_operator(ion, A, site))


@pytest.mark.parametrize("name, setting", [("-42m", None), ("-4m2", None), ("D2d", "mirror"),
                                           ("-62m", None), ("-6m2", None), ("D3", "x"),
                                           ("C3v", "x"), ("C4v", None), ("S4", None)])
def test_stated_or_single_setting_is_not_said(caplog, name, setting):
    assert not settings_said(caplog, lambda: intensity_basis(PointGroup(name, setting)))


def test_no_setting_to_say_without_electric_dipole(caplog, nd_yvo4):
    assert not settings_said(caplog, lambda: Transitions(nd_yvo4, group="D2d"))


def test_fit_with_optical_spectra_says_the_setting_once(caplog):
    ion, params = Ion("Yb3+"), {"B20": 250.0, "B40": -400.0, "B44": 600.0}
    fixed = {"zeta": 2900.0}
    truth = Hamiltonian(ion, "-42m")
    A = expand_intensity({name: 1e-10 for name in intensity_basis("-42m")}, "-42m")
    lines = Transitions(truth.solve(params | fixed), A=A, group=truth.group)
    nu = np.arange(9500.0, 11500.0, 2.0)

    def fit():
        h = Hamiltonian(ion, "D2d")
        data = []
        for pol in ("pi", "sigma"):
            y = absorption_spectrum(lines, nu, 100.0, fwhm=10.0, pol=pol)
            data.append(ds.OpticalSpectrum(nu, y, 100.0, 1e-3 * y.max(), A=A, pol=pol, fwhm=10.0,
                                           name=pol))
        start = {name: 1.02 * value for name, value in params.items()}
        result = DataFit(h, data, start | fixed, free=list(params)).fit("lm")
        assert result.values["B20"] == pytest.approx(250.0, rel=1e-3)

    assert len(settings_said(caplog, fit)) == 1


@pytest.mark.parametrize("group, names", [("D3", ("312", "321")), ("C3v", ("31m", "3m1")),
                                          ("D3d", ("-31m", "-3m1"))])
def test_the_setting_warning_names_both_symbols(caplog, group, names):
    said, = settings_said(caplog, lambda: intensity_basis(group))
    assert all(f'"{name}"' in said for name in names)
    for name in names:
        assert not settings_said(caplog, lambda: intensity_basis(name))


def test_spectra_refuse_options_of_a_finished_line_list():
    """n and the other options belong to lines(); with a LineList they were ignored."""
    params = {**free_ion("Yb3+"), "B20": -380, "B40": 1230, "B44": -1110, "B60": -310, "B64": 20}
    light = Transitions(Hamiltonian(Ion("Yb3+"), "D2d").solve(params), A={"A232i": 1e-11},
                        group="D2d")
    x = np.linspace(9500, 11500, 50)
    for kind, spectrum in (("absorption", absorption_spectrum), ("emission", emission_spectrum)):
        assert spectrum(light, x, 10.0, 20.0, n=1.8) == pytest.approx(
            spectrum(light.lines(kind, n=1.8), x, 10.0, 20.0))
        with pytest.raises(ValueError, match="n: these options"):
            spectrum(light.lines(kind), x, 10.0, 20.0, n=1.8)
