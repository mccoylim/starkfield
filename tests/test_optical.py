"""Optical intensities against published numbers, closed forms, sum rules and group theory.

References
[ANL]  W. T. Carnall, H. Crosswhite, H. M. Crosswhite, Energy level structure and transition
       probabilities in the spectra of the trivalent lanthanides in LaF3, Argonne National
       Laboratory report (1978), 10.2172/6417825. Appendix IV/XII Table 2 (U^2), XIV (Omega).
[C68]  W. T. Carnall, P. R. Fields, K. Rajnak, J. Chem. Phys. 49, 4412 (1968), Table 1, as
       reprinted in italics in Table II of [DZ].
[DZ]   C. M. Dodson, R. Zia, Phys. Rev. B 86, 125102 (2012) (arXiv:1208.2642).
"""
import numpy as np
import pytest
from scipy import constants as sc
from scipy import sparse

from starkfield import Ion, PointGroup, free_ion
from starkfield._rotations import su2_from_rotation, wigner_d_su2
from starkfield.constants import G_S, K_B, MU_B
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
    assert s_ed == pytest.approx(er.s_ed(omega_parameters(A))[0, 1], rel=1e-10)
    # multiplet oscillator strength = average over the initial states of the state-to-state ones
    f_states = 8 * np.pi**2 * sc.m_e * sc.c * np.diff(er.energies[:2])[0] * 100 / sc.h
    f_states *= t.intensity("isotropic")[16:, :16].sum() / 16 * 1e-4
    f_ed, f_md = oscillator_strength(er.energies[1] - er.energies[0], s_ed, s_md, 16)
    assert f_states == pytest.approx(f_ed + f_md, rel=1e-10)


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
        rotation = sparse.block_diag([wigner_d_su2(v.J, u) for v in ion.levels]).toarray()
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
    for bad in ({"A232": 1e-10}, {"A212": 1e-10}, {"A222i": 1e-10, "A232i": 0.0, "A231": 1e-10}):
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
        integrated_cross_section(lines.weighted(20.0)).sum(), rel=1e-3)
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
