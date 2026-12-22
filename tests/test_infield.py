"""Fits of field maps: the forward model against the full product space, the elimination of the
intensities, and recovery of planted parameters. All parameters are invented."""
from dataclasses import replace

import numpy as np
import pytest
from scipy import constants as sc
from scipy.special import sph_harm_y

from starkfield import Hamiltonian, Ion
from starkfield.constants import A0_ANGSTROM, G_S, GHZ, K_B, MU_B
from starkfield.fit import infield
from starkfield.fit.infield import FieldMap, Gap, GValue, InFieldFit, Transition
from starkfield.fit.intensity import psd_fit
from starkfield.fit.uncertainty import bootstrap, coverage, leave_one_out, profile
from starkfield.hyperfine import _MAGNETIC, Isotope, _couplings
from starkfield.optical import from_wavenumber, voigt
from starkfield.radial import radial_integrals

YB = {"zeta": 2900.0, "B20": 250.0, "B40": -400.0, "B44": 600.0, "B60": 300.0, "B64": -200.0}
NU = np.linspace(-8, 8, 161)
FIELDS = np.linspace(0, 6, 13)
TILTED = (0.6, 0.3)
LINE = Transition(("2F7/2", 0), ("2F5/2", 0))
SHAPE = {"m.nu0": 0.3, "m.gauss": 0.6, "m.T": 6.0}
TWO_FOLD = np.diag([1.0, -1.0, -1.0])


@pytest.fixture(scope="module")
def yb():
    return Hamiltonian(Ion("Yb3+"), "D2d")


def blank(nu=NU, field=FIELDS, transitions=LINE, **options):
    options = {"name": "m", "direction": TILTED, "sigma": 1.0, **options}
    return FieldMap(nu, field, np.zeros((len(nu), len(field))), transitions, **options)


def channels(ion, n, seed=0):
    """Random transition operators."""
    rng = np.random.default_rng(seed)
    return [rng.normal(size=(ion.dim,) * 2) + 1j * rng.normal(size=(ion.dim,) * 2)
            for _ in range(n)]


# -------------------------------------------------------------- forward model

def product_space_spectra(h, p, fields, nu, operators, *, k=(1.0, 1.0), r2=0.0, T, gauss,
                          initial, final, nucleus=None, options=None):
    """Spectra (n_B, n_nu) from the full Hamiltonian in (ion basis) x (nuclear spin).

    initial, final : (first, last) electronic state of the two manifolds.
    """
    ion, spectra = h.ion, []
    d = 1 if nucleus is None else round(2 * nucleus.I) + 1
    c = None if nucleus is None else _couplings(h.solve(p), nucleus, **options)
    dia = sc.e**2 * 1e-20 / (12 * sc.m_e) / (sc.h * sc.c * 100) * r2
    for B in fields:
        size = np.linalg.norm(B)
        electron = h.matrix(p).astype(complex)
        for a, factor in enumerate((k[1], k[1], k[0])):
            electron += MU_B * B[a] * (factor * ion.operator("L" + "xyz"[a])
                                       + G_S * ion.operator("S" + "xyz"[a])).toarray()
        if size:                                   # P2(cos(B, r)) by the addition theorem
            theta, phi = np.arccos(B[2] / size), np.arctan2(B[1], B[0])
            for q in range(-2, 3):
                y = np.sqrt(4 * np.pi / 5) * sph_harm_y(2, q, theta, phi)
                electron -= dia * size**2 * np.conj(y) * ion.C(2, q).toarray()
        total = np.kron(electron, np.eye(d))
        if c is not None:
            own = c.nuclear + np.tensordot(B, c.nuclear_zeeman, 1)
            total += GHZ * (np.kron(np.eye(ion.dim), own)
                            + sum(np.kron(e.toarray(), n) for e, n in c.terms))
        e, v = np.linalg.eigh(total)
        low, high = (slice(i * d, j * d) for i, j in (initial, final))
        weight = np.exp(-(e[low] - e[low][0]) / (K_B * T))
        strength = sum(np.abs(v[:, high].conj().T @ np.kron(o, np.eye(d)) @ v[:, low]) ** 2
                       for o in operators) * weight / weight.sum()
        position = e[high][:, None] - e[low]
        shape = voigt(nu[:, None, None] - position, gauss)
        spectra.append(np.sum(shape * strength, axis=(1, 2)))
    return np.array(spectra)


def zero_field_projectors(h, p, *groups):
    v = h.solve(p).vectors
    return [v[:, a:b] @ v[:, a:b].conj().T for a, b in groups]


def test_forward_model_is_the_full_diagonalisation(yb):
    """Electronic folding, diamagnetic term, orbital reduction, two isotopes with hyperfine
    structure and random transition operators against the undivided problem."""
    odd = Isotope("odd", 1.5, 0.9, 1.5, 0.3)
    p = {**YB, "k_par": 0.9, "k_perp": 1.1, "m.T": 9.0, "m.gauss": 0.3, "m.offset": 0.2,
         "even.abundance": 0.7, "odd.shift": 0.4, "odd.r3": 13.0, "odd.kappa": -0.1,
         "odd.Pzz": 0.4, "odd.Pxx": -0.3, "odd.Pyy": -0.1, "odd.Pxy": 0.2}
    e = yb.solve(YB).relative
    nu = e[4] + np.linspace(-9, 9, 181)
    data = blank(nu, np.array([0.0, 1.0, 2.5]), Transition(("2F7/2", 0), ("2F5/2", 0)),
                 absolute=True, background=None)
    fit = InFieldFit(yb, data, p, free=["B20"], r2=0.5, neighbours=3, cutoff=0,
                     isotopes=[Isotope("even", 0, 0), odd])
    operators = channels(yb.ion, 2)
    y = fit.simulate(operators=operators)[0].intensity.T
    low, high = zero_field_projectors(yb, YB, (0, 2), (8, 10))
    options = {"k": (0.9, 1.1), "r2": 0.5, "T": 9.0, "gauss": 0.3, "initial": (0, 8),
               "final": (8, 14)}
    tensor = np.array([[-0.3, 0.2, 0], [0.2, -0.1, 0], [0, 0, 0.4]])
    fields = data.fields(fit.problem.constant)[0]
    projected = [high @ o @ low for o in operators]
    direct = 0.7 * product_space_spectra(yb, YB, fields, nu - 0.2, projected, **options)
    direct += 0.3 * product_space_spectra(
        yb, YB, fields, nu - 0.6, projected, nucleus=odd,
        options={"r3": 13.0, "kappa": -0.1, "lattice": tensor}, **options)
    assert np.abs(y - direct).max() < 1e-3 * direct.max()


def test_magnetic_dipole_intensities_of_two_sites(yb):
    """Calculated intensities for a given polarisation, all levels of both multiplets included."""
    p = {**YB, "m.T": 40.0, "m.gauss": 3.0}
    nu = np.linspace(10000, 10700, 350)
    light = [0.3, 0.5, -0.8]
    data = blank(nu, np.array([0.0, 3.0]), Transition(("2F7/2", range(4)), ("2F5/2", range(3)),
                                                      intensity="md", polarization=[light]),
                 absolute=True, sites=[np.eye(3), TWO_FOLD], background=None)
    nu += yb.solve(YB).relative[4] - 10300
    data = replace(data, spectral=nu, intensity=data.intensity)
    y = InFieldFit(yb, data, p, free=["B20"], r2=0, cutoff=0).simulate()[0].intensity.T
    moments = [(yb.ion.operator("L" + a) + G_S * yb.ion.operator("S" + a)).toarray()
               for a in "xyz"]
    light = np.array(light) / np.linalg.norm(light)
    direct = 0.0
    for r in (np.eye(3), TWO_FOLD):
        operator = np.tensordot(r.T @ light, moments, 1)
        fields = data.fields(InFieldFit(yb, data, p, free=["B20"]).problem.constant)[0] @ r
        direct = direct + product_space_spectra(yb, YB, fields, nu, [operator], T=40.0, gauss=3.0,
                                                initial=(0, 8), final=(8, 14))
    assert np.abs(y - direct).max() < 1e-3 * direct.max()


def test_default_diamagnetic_term_is_the_tabulated_one(yb):
    p = {**YB, "m.T": 9.0, "m.offset": 0.0, "m.gauss": 0.3}
    e = yb.solve(YB).relative
    data = blank(e[4] + NU, absolute=True)
    tabulated = radial_integrals("Yb3+")[2]
    a, b, none = (InFieldFit(yb, data, p, free=["B20"], r2=r).simulate()[0].intensity
                  for r in (None, tabulated, 0))
    assert np.array_equal(a, b) and not np.array_equal(a, none)


def test_overlapping_multiplets_and_the_whole_ion(yb):
    """A tuple of labels and None name the same states as the separate manifolds."""
    p = {**YB, "m.T": 6.0, "m.gauss": 0.5, "m.nu0": 0.0}
    spectra = []
    for upper in (("2F5/2", 0), (("2F5/2", "2F7/2"), 4), (None, 4)):
        data = blank(transitions=Transition(("2F7/2", 0), upper, intensity="uniform"))
        spectra.append(InFieldFit(yb, data, p, free=["B20"]).simulate()[0].intensity)
    assert np.allclose(spectra[1], spectra[2], atol=1e-10)
    assert np.allclose(spectra[0], spectra[1], atol=2e-3 * spectra[0].max())


def test_agrees_with_the_earlier_implementation(yb):
    """Two sites, two isotopes, optical pumping and the diamagnetic term. The numbers are from the
    author's earlier program, written independently of this package, for the invented parameters
    below (it normalised lines to unit height for FWHM 0.4)."""
    p = {**YB, "zeta": 10150 / 3.5, "m.nu0": 0.3, "m.gauss": 0.4, "m.T": 6.0, "m.pumping": 0.3,
         "odd.r3": 3 / (_MAGNETIC * 0.8), "odd.kappa": -0.05, "odd.shift": 2 * GHZ}

    def about(axis, t):
        c, s = np.cos(np.radians(t)), np.sin(np.radians(t))
        return np.array({"z": [[c, -s, 0], [s, c, 0], [0, 0, 1]],
                         "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]]}[axis])

    tilt = about("z", 20) @ about("y", 35) @ about("z", -20)
    data = blank(np.linspace(-6, 6, 241), np.array([0, 1.5, 3, 5]),
                 Transition(("2F7/2", 0), ("2F5/2", 0), intensity="uniform"),
                 direction=np.radians([35, 20]), sites=[np.eye(3), tilt.T])
    fit = InFieldFit(yb, data, p, free=["B20"], r2=2 * A0_ANGSTROM**2, neighbours=3,
                     isotopes=[Isotope("even", 0, 0, 0, 0.6), Isotope("odd", 0.5, 0.4, 0, 0.4)])
    y = fit.simulate()[0].intensity.T[:, 60:190:12] * 0.2 / np.sqrt(np.log(2) / np.pi)
    old = [[0, 0, 0, 0, 5.81406179e-06, 8.11304310e-01, 1.17515392e+00, 1.53558976e-03,
            9.44385170e-11, 0, 0],
           [0, 5.55729932e-07, 8.11651239e-02, 4.96115244e-01, 2.67563997e-01, 2.07810850e-01,
            1.46259643e-01, 6.30597708e-01, 6.10719870e-01, 2.45849219e-01, 6.20019192e-05],
           [1.46929574e-01, 1.58987791e-01, 2.30963522e-04, 2.92755670e-01, 2.44272040e-01,
            4.10249998e-05, 1.40110720e-06, 1.74171537e-01, 6.60437553e-01, 1.36749048e-02,
            9.89060451e-02],
           [4.58049051e-08, 2.66759510e-02, 1.00772228e-01, 1.34381607e-01, 6.87813347e-06,
            2.97524222e-15, 0, 1.12735782e-09, 1.15823334e-02, 6.03142254e-01, 7.35244076e-01]]
    assert np.abs(y - old).max() < 5e-6


def test_a_line_counts_the_same_in_any_basis_of_its_doublets(yb):
    """The operator W turns with the basis; spectra, residuals and eigenvalues of W do not."""
    fit = InFieldFit(yb, blank(), {**YB, **SHAPE}, free=["B20"])
    data = fit.simulate(noise=0.02, operators=channels(yb.ion, 2))[0]
    fit = InFieldFit(yb, data, {**YB, **SHAPE}, free=["B20"])
    values = fit.problem.constant | {"B20": YB["B20"]}
    scheme, turned = yb.solve(YB), []
    rng = np.random.default_rng(1)
    vectors = scheme.vectors.copy()
    for i in range(0, 14, 2):
        u, _ = np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
        vectors[:, i:i + 2] = vectors[:, i:i + 2] @ u
    m = fit.problem.maps[0]
    for s in (scheme, replace(scheme, vectors=vectors)):
        zero = infield._ZeroField(fit._ion, s, values)
        solution = m.solve(zero, m.sides(zero, values), values)
        w = np.tensordot(solution.v, infield._hermitian_basis([4]), 1)
        turned.append((solution.residual, np.linalg.eigvalsh(w), w))
    assert np.allclose(turned[0][0], turned[1][0], atol=1e-5)
    assert np.sum(turned[0][0] ** 2) == pytest.approx(np.sum(turned[1][0] ** 2), rel=1e-10)
    assert not np.allclose(turned[0][2], turned[1][2], atol=0.1 * turned[0][1].max())


# -------------------------------------------------------------- axes, units, geometry

def test_units_of_axis_and_field(yb):
    p = {**YB, **SHAPE}
    reference = InFieldFit(yb, blank(), p, free=["B20"]).simulate()[0].intensity
    for unit, factor in (("GHz", 1 / GHZ), ("THz", 1e-3 / GHZ),
                         ("meV", 1e3 * sc.h * sc.c * 100 / sc.e)):
        y = InFieldFit(yb, blank(NU * factor, unit=unit), p, free=["B20"]).simulate()[0]
        assert np.allclose(y.intensity, reference, atol=1e-6)
    for unit, factor in (("mT", 1e3), ("G", 1e4)):
        y = InFieldFit(yb, blank(field=FIELDS * factor, field_unit=unit), p, free=["B20"])
        assert np.allclose(y.simulate()[0].intensity, reference, atol=1e-9)
    for unit in ("nm", "nm_air"):
        data = blank(from_wavenumber(10200 + NU, unit), unit=unit)
        y = InFieldFit(yb, data, {**p, "m.nu0": 10200.3}, free=["B20"]).simulate()[0]
        assert np.allclose(y.intensity, reference, atol=1e-5)


@pytest.mark.parametrize("scan", ["theta", "phi"])
def test_rotation_of_the_field(yb, scan):
    """An angle scan is a set of maps at fixed directions; sites turn the field."""
    p = {**YB, **SHAPE, "m.B": 4.0}
    angles = np.array([0.0, 25.0, 70.0])
    data = blank(field=angles, field_unit="deg", scan=scan, sites=[np.eye(3), TWO_FOLD])
    y = InFieldFit(yb, data, p, free=["B20"]).simulate(operators=channels(yb.ion, 1))[0].intensity
    for i, angle in enumerate(np.radians(angles)):
        theta, phi = np.array(TILTED) + (angle, 0) if scan == "theta" else TILTED + np.array(
            (0, angle))
        n = np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])
        total = 0
        for direction in (n, TWO_FOLD @ n):
            one = blank(field=np.array([4.0]), direction=direction)
            total = total + InFieldFit(yb, one, {**YB, **SHAPE}, free=["B20"]).simulate(
                operators=channels(yb.ion, 1))[0].intensity[:, 0]
        assert np.allclose(y[:, i], total, atol=1e-9 * total.max())


def test_emission_is_the_reverse_absorption(yb):
    """Thermal populations in the upper manifold, photon energy = upper - lower state."""
    p = {**YB, "m.T": 4.0, "m.gauss": 0.5}
    nu = yb.solve(YB).relative[4] + NU
    line = Transition(("2F5/2", 0), ("2F7/2", 0))
    data = blank(nu, np.array([0.0, 2.0, 4.0]), line, kind="emission", absolute=True)
    fit = InFieldFit(yb, data, p, free=["B20"], r2=0, cutoff=0)
    operators = channels(yb.ion, 1)
    y = fit.simulate(operators=operators)[0].intensity.T
    low, high = zero_field_projectors(yb, YB, (0, 2), (8, 10))
    direct = product_space_spectra(yb, YB, data.fields(fit.problem.constant)[0], -nu,
                                   [low @ operators[0] @ high], T=4.0, gauss=0.5,
                                   initial=(8, 14), final=(0, 8))
    assert np.abs(y - direct).max() < 2e-3 * direct.max()


def test_strain_broadens_in_proportion_to_the_shift(yb):
    """Second moment of the high-field line pattern at pumping = 1 grows by the extra variance."""
    p = {**YB, **SHAPE, "m.nu0": 0.0, "m.pumping": 1.0}
    nu = np.linspace(-40, 40, 2001)
    data = blank(nu, np.array([0.0, 5.0]),
                 Transition(("2F7/2", 0), ("2F5/2", 0), intensity="uniform"))
    fit = InFieldFit(yb, data, p, free=["B20"], r2=0, cutoff=0)
    plain, broad = (fit.simulate({"m.strain": s})[0].intensity for s in (0.0, 0.1))
    assert np.allclose(plain[:, 0], broad[:, 0])
    area = plain[:, 1].sum()
    assert broad[:, 1].sum() == pytest.approx(area)
    # sum of the squared shifts = second moment of the pattern without the line width
    shift2 = nu**2 @ plain[:, 1] / area - 0.6**2 / (8 * np.log(2))
    extra = nu**2 @ (broad[:, 1] - plain[:, 1]) / area
    assert extra == pytest.approx(0.1**2 * shift2 / (8 * np.log(2)), rel=1e-6)


# -------------------------------------------------------------- line shape and solver

@pytest.mark.parametrize("gauss, lorentz", [(0.8, 0.0), (0.5, 0.7), (0.0, 0.9), (0.02, 0.9)])
def test_profile_and_its_slopes(gauss, lorentz):
    x, general = np.linspace(-3, 3, 41), lorentz > 0
    p, by_position, by_gauss, *by_lorentz = infield._profile(x, gauss, lorentz, general, True)
    assert np.allclose(p, voigt(x, gauss, lorentz), atol=2e-5 * p.max())
    h = 1e-5

    def slope(up, down):
        return (infield._profile(*up, general)[0] - infield._profile(*down, general)[0]) / (2 * h)
    assert np.allclose(by_position, slope((x - h, gauss, lorentz), (x + h, gauss, lorentz)),
                       atol=1e-7)
    if gauss:
        assert np.allclose(by_gauss, slope((x, gauss + h, lorentz), (x, gauss - h, lorentz)),
                           atol=1e-6)
    if gauss > 1e-3 * lorentz > 0:
        assert np.allclose(by_lorentz[0], slope((x, gauss, lorentz + h), (x, gauss, lorentz - h)),
                           atol=1e-6)


def test_interior_point_solver_against_the_first_order_one():
    """Same minimum as ``psd_fit``, a valid lower bound, and unreachable data."""
    rng = np.random.default_rng(3)
    for sizes in ([3], [2, 4]):
        u = [rng.normal(size=(60, n)) + 1j * rng.normal(size=(60, n)) for n in sizes]
        b = rng.normal(size=60) + 0.5
        a = np.concatenate([infield._features(x) for x in u], axis=1)
        v, gap = infield._solve_psd(a.T @ a, a.T @ b, sizes, b @ b)
        other = psd_fit([x[:, :, None] * x[:, None, :].conj() for x in u], b, tol=1e-10)
        cost = np.sum((a @ v - b) ** 2)
        assert cost == pytest.approx(2 * other.cost, rel=1e-6)
        assert 0 <= gap < 1e-8 * (b @ b)
        w = np.tensordot(v, infield._hermitian_basis(sizes), 1)
        assert np.linalg.eigvalsh(w)[0] > -1e-9 * np.abs(w).max()
    a = np.abs(a)
    v, _ = infield._solve_psd(a.T @ a, -a.T @ np.ones(60), sizes, 60.0)       # negative data
    assert np.abs(a[:, :sizes[0]] @ v[:sizes[0]]).max() < 1e-4


def test_whitening_makes_the_noise_white(yb):
    """The transformation maps the covariance s_i s_j rho^|i-j| to the unit matrix, and restarts
    after a missing pixel (a slight loss of information, not a bias)."""
    n, rho = 12, 0.7
    sigma = np.linspace(1, 2, n)[:, None] * np.ones((1, 2))
    y = np.zeros((n, 2))
    y[5, 1] = np.nan
    data = FieldMap(np.arange(n), [0, 1], y, LINE, sigma=sigma, correlation=rho)
    model = infield._MapModel(InFieldFit(yb, blank(), {**YB, **SHAPE}, free=["B20"])._ion, data, 0)
    white = model.white(np.broadcast_to(np.eye(n), (2, n, n)), True).transpose(0, 2, 1)
    i = np.arange(n)
    noise = np.outer(sigma[:, 0], sigma[:, 0]) * rho ** np.abs(i[:, None] - i)
    assert np.allclose(white[0] @ noise @ white[0].T, np.eye(n))
    second = white[1] @ noise @ white[1].T
    assert np.allclose(np.diag(second), np.arange(n) != 5)
    assert np.allclose(second[:5, :5], np.eye(5)) and np.allclose(second[6:, 6:], np.eye(6))


# -------------------------------------------------------------- recovery, feature by feature

SECOND = Transition(("2F7/2", 0), ("2F5/2", 1))
UNIFORM = Transition(("2F7/2", 0), ("2F5/2", 0), intensity="uniform")
CASES = {
    # name: (options of the map, values, free parameters and their displacements)
    "background": ({"background": 2}, {}, {"m.nu0": 0.05, "m.gauss": 0.1, "B20": 8}),
    "gains": ({"gains": True}, {}, {"m.nu0": 0.05, "m.gauss": 0.1, "B20": 8}),
    "transmission": ({"response": "transmission"}, {}, {"m.nu0": 0.05, "B20": 8}),
    "saturating": ({"response": "saturating"}, {"m.saturation": 1.4},
                   {"m.saturation": 0.1, "m.nu0": 0.05, "B20": 8}),
    "voigt": ({}, {"m.lorentz": 0.4}, {"m.gauss": 0.1, "m.lorentz": -0.1, "B20": 8}),
    "lorentz": ({"background": 0}, {"m.gauss": 0.0, "m.lorentz": 0.5},
                {"m.lorentz": 0.1, "m.nu0": 0.05}),
    "strain": ({}, {"m.strain": 0.1}, {"m.gauss": 0.1, "m.strain": 0.05, "B20": 8}),
    "field axis": ({}, {"m.scale": 1.02, "m.B0": 0.05}, {"m.scale": 0.02, "m.B0": -0.05}),
    "direction": ({}, {}, {"m.theta": 0.04, "m.nu0": 0.05}),
    "uniform and pumping": ({"transitions": UNIFORM}, {"m.pumping": 0.4},
                            {"m.pumping": 0.1, "m.nu0": 0.05, "B20": 8}),
    "magnetic dipole": ({"transitions": Transition(("2F7/2", 0), ("2F5/2", 0), intensity="md")},
                        {"m.T": 3.0}, {"m.T": 0.3, "k_par": 0.02, "k_perp": 0.02}),
    "emission": ({"kind": "emission", "transitions": Transition(("2F5/2", 0), ("2F7/2", 0))}, {},
                 {"m.nu0": 0.05, "m.gauss": 0.1, "B20": 8}),
    "two transitions": ({"transitions": [LINE, SECOND]}, {"m.nu1": -1.0},
                        {"m.nu0": 0.05, "m.nu1": 0.05, "B20": 8}),
    "group of two levels": ({"transitions": Transition(("2F7/2", 0), ("2F5/2", (0, 1))),
                             "spectral": np.linspace(-60, 90, 401)}, {"m.gauss": 4.0},
                            {"m.nu0": 0.3, "m.gauss": 0.3}),
    "sites": ({"sites": [np.eye(3), TWO_FOLD]}, {}, {"m.nu0": 0.05, "m.gauss": 0.1, "B20": 8}),
    "shared operator": ({"sites": [np.eye(3), np.eye(3)[[1, 2, 0]]], "shared_operator": True,
                         "transitions": UNIFORM}, {"m.weight1": 0.6},
                        {"m.weight1": 0.1, "m.nu0": 0.05}),
    "rotation": ({"scan": "theta", "field": np.linspace(0, 90, 13), "field_unit": "deg",
                  "direction": (0, 0.2)}, {"m.B": 5.0}, {"m.B": 0.1, "m.nu0": 0.05}),
    "correlated": ({"correlation": 0.6}, {}, {"m.nu0": 0.05, "m.gauss": 0.1, "B20": 8}),
    "missing pixels": ({}, {}, {"m.nu0": 0.05, "m.gauss": 0.1, "B20": 8}),
    "isotopes": ({"spectral": np.linspace(-6, 6, 241), "field": np.linspace(0, 4, 7),
                  "transitions": UNIFORM},
                 {"m.gauss": 0.15, "odd.r3": 13.0, "odd.shift": 0.05, "odd.abundance": 0.3},
                 {"odd.r3": 0.5, "odd.shift": 0.02, "odd.abundance": 0.05, "m.nu0": 0.01}),
}


def planted(yb, name, noise=0.02, seed=0):
    """(fit that starts beside the truth, truth) for one of the CASES."""
    options, values, steps = CASES[name]
    options = dict(options)
    data = blank(options.pop("spectral", NU), options.pop("field", FIELDS),
                 options.pop("transitions", LINE), **options)
    truth = {**YB, **SHAPE, **values}
    if data.scan != "field":
        truth |= {"m.B": values["m.B"]}
    isotopes = [Isotope("even", 0, 0, 0, 0.7), Isotope("odd", 0.5, 0.5)] \
        if name == "isotopes" else None
    make = {"isotopes": isotopes, "free": list(steps)}
    ideal = InFieldFit(yb, data, truth, **make)
    # one operator of unit order, so that the absorbance is of order one
    size = 1.0 if data.response == "linear" else 0.7
    data = ideal.simulate(noise=noise, seed=seed,
                          operators=[size * c for c in channels(yb.ion, 1, seed=5)])[0]
    y, rng = data.intensity.copy(), np.random.default_rng(seed + 100)
    if data.response == "linear" and data.background is not None:
        ramp = np.polynomial.Polynomial([0.3, 0.1, 0.05][:data.background + 1])
        if data.gains:
            y *= np.linspace(0.8, 1.2, y.shape[1])
        y += y.max() * ramp(np.linspace(-1, 1, len(y)))[:, None] * rng.normal(size=y.shape[1])
    if name == "missing pixels":
        y[rng.random(y.shape) < 0.2] = np.nan
        y[:, 4] = np.nan
    data = replace(data, intensity=y)
    known = {n: ideal._start[n] for n in steps}
    start = truth | {n: known[n] + d for n, d in steps.items()}
    return InFieldFit(yb, data, start, **make), known


@pytest.mark.parametrize("name", CASES)
def test_gradient_of_the_projected_cost(yb, name):
    """J^T r is the derivative of chi2/2, with intensities, background and gains refitted."""
    fit, _ = planted(yb, name)
    p = fit.problem
    x = fit._vector(None)
    gradient, r = p.jacobian(x).T @ p.residual(x), p.residual(x)
    for j, displacement in enumerate(CASES[name][2].values()):
        h = 1e-3 * abs(displacement)
        up, down = (np.sum(p.residual(x + s * h * np.eye(len(x))[j]) ** 2) for s in (1, -1))
        numeric = (up - down) / (4 * h)
        noise = 1e-9 * (r @ r) / h
        assert gradient[j] == pytest.approx(numeric, rel=2e-3, abs=noise), p.names[j]


@pytest.mark.parametrize("name", CASES)
def test_recovery(yb, name):
    fit, truth = planted(yb, name)
    result = fit.fit()
    report = fit.report(result)[0]
    assert result.optimality.is_minimum and result.determined, result.summary()
    for n, value in truth.items():
        assert abs(result.values[n] - value) < 4 * result.errors[n], n
    assert abs(result.chi2 - result.dof) < 5 * np.sqrt(2 * result.dof)
    assert abs(report.correlation) < 0.1
    assert not [w for w in result.warnings if "correlated" in w or "optimal" in w]
    if fit.maps[0].response == "linear" and not fit.maps[0].gains:
        assert report.gap < 1e-4


@pytest.mark.parametrize("name", [n for n, c in CASES.items() if c[0].get("transitions") is UNIFORM
                                  or n == "magnetic dipole"])
def test_jacobian_by_differences(yb, name):
    """With one intensity per line pattern the projection is smooth and each column can be checked,
    at the planted parameters, where hyperfine states are degenerate in zero field."""
    fit, truth = planted(yb, name)
    x = fit._vector(truth)
    j = fit.problem.jacobian(x)
    for k, displacement in enumerate(CASES[name][2].values()):
        step = 1e-2 * abs(displacement) * np.eye(len(x))[k]
        numeric = (fit.problem.residual(x + step) - fit.problem.residual(x - step)) / (
            2 * step[k])
        # J leaves out r-dependent terms: (relative change of the scale) x noise
        error = np.linalg.norm(j[:, k] - numeric) / np.linalg.norm(numeric)
        assert error < 0.03, fit.problem.names[k]


def test_gains_are_recovered(yb):
    """Gains and intensities share one scale: the mean gain is 1."""
    fit, _ = planted(yb, "gains", noise=0.002)
    gains = fit.report(fit.fit())[0].gains
    assert gains.mean() == pytest.approx(1)
    assert np.allclose(gains, np.linspace(0.8, 1.2, 13), atol=0.005)


# -------------------------------------------------------------- operators, counting

def test_a_rank_two_operator_is_recovered(yb):
    """Rotations in two skew planes determine all 16 numbers of W for a pair of doublets."""
    data = blank(field=np.arange(0, 360, 10.0), scan="phi", field_unit="deg", direction=(0.9, 0.0),
                 background=None, sites=[np.eye(3), np.eye(3)[[1, 2, 0]]], shared_operator=True)
    p = {**YB, **SHAPE, "m.B": 5.0}
    fit = InFieldFit(yb, data, p, free=["m.nu0"])
    operators = channels(yb.ion, 2, seed=2)
    data = fit.simulate(operators=operators, noise=1e-3)[0]
    fit = InFieldFit(yb, data, p, free=["m.nu0"])
    report = fit.report(fit.fit())[0]
    zero = fit.problem.evaluate(fit._vector(None))[1]
    truth = fit._operator(zero, LINE, operators)
    w = np.linalg.eigvalsh(report.operators[0])
    # n x n matrices of rank r have n^2 - (n - r)^2 free numbers
    assert report.n_intensities == 16 - np.sum(w < 1e-6 * w[-1]) ** 2
    assert np.linalg.eigvalsh(truth)[:2] == pytest.approx(0, abs=1e-12)
    assert np.allclose(report.operators[0], truth, atol=0.02 * np.trace(truth).real)
    assert w[1] < 0.01 * w.sum() < w[2]


def test_degrees_of_freedom(yb):
    """Counted by hand: one scale, (degree + 1) numbers per spectrum, relative gains."""
    p = {**YB, **SHAPE}
    for options, n in (({"background": None}, 1), ({"background": 1}, 1 + 2 * 13),
                       ({"gains": True}, 1 + 13 + 12)):
        data = InFieldFit(yb, blank(transitions=UNIFORM, **options), p,
                          free=["B20"]).simulate(noise=0.01)[0]
        fit = InFieldFit(yb, data, p, free=["B20", "m.nu0"])
        result = fit.fit()
        assert fit.n_offsets == result.n_offsets == n
        assert result.dof == NU.size * 13 - n - 2


def test_errors_are_those_of_the_joint_linear_problem(yb):
    """(J^T J)^-1 is the block of the full covariance in which scale and background vary too."""
    p = {**YB, **SHAPE}
    names = ["m.nu0", "m.gauss", "m.scale"]
    data = InFieldFit(yb, blank(transitions=UNIFORM), p, free=names).simulate(noise=0.02)[0]
    fit = InFieldFit(yb, data, p, free=names)
    x, h = fit._vector(None), 1e-4
    s = data.sigma

    def model(x):                                            # line part for a fixed scale
        return fit.simulate(dict(zip(names, x)))[0].intensity.T.ravel() / s
    columns = [(model(x + h * e) - model(x - h * e)) / (2 * h) for e in np.eye(3)]
    levels = np.repeat(np.eye(13), NU.size, axis=0) / s
    full = np.column_stack([*columns, model(x), levels])
    expected = np.linalg.inv(full.T @ full)[:3, :3]
    j = fit.problem.jacobian(x)
    v = fit.problem.evaluate(x)[2][0][1].v[0]                # fitted scale, close to 1
    assert v == pytest.approx(1, abs=0.02)
    assert np.allclose(np.linalg.inv(j.T @ j) * v**2, expected, rtol=1e-3, atol=1e-10)


# -------------------------------------------------------------- joint fits

def joint_fit(yb, noise=0.02, seed=0):
    """Two maps, levels, a g value and a gap; a tie of the temperatures."""
    scheme = yb.solve(YB)
    e = scheme.relative
    rng = np.random.default_rng(seed)
    p = {**YB, **SHAPE, "b.nu0": -0.2, "b.gauss": 0.5, "b.T": 6.0}
    maps = [blank(), blank(name="b", direction=(np.pi / 2, 0.0), transitions=SECOND)]
    simulated = InFieldFit(yb, maps, p, free=["B20"]).simulate(noise=noise, seed=seed)
    g = scheme.g_tensor(0).along([0, 0, 1]) + 0.01 * rng.normal()
    steps = {"zeta": 3, "B20": 15, "B40": 15, "B44": -15, "B60": 15, "B64": 15, "m.T": 0.5,
             "m.nu0": 0.05, "b.nu0": 0.05, "m.gauss": 0.05, "b.gauss": 0.05}
    start = {n: v + steps.get(n, 0) for n, v in p.items() if n != "b.T"}
    levels = [{"energy": float(v), "sigma": 0.5} for v in e + 0.5 * rng.normal(size=7) * (e > 0)]
    fit = InFieldFit(
        yb, simulated, start, free=list(steps), ties={"b.T": {"m.T": 1}},
        levels=[lv["energy"] for lv in levels], sigma=0.5,
        g_values=[GValue(("2F7/2", 0), (0, 0, 1), g, 0.01)],
        gaps=[Gap(("2F7/2", 1), ("2F7/2", 2), e[2] - e[1] + 0.2 * rng.normal(), 0.2)])
    return fit, {n: p[n] for n in steps}


def test_joint_fit_recovers_the_crystal_field(yb):
    fit, truth = joint_fit(yb)
    result = fit.fit()
    assert result.optimality.is_minimum and result.determined, result.summary()
    for n, value in truth.items():
        assert abs(result.values[n] - value) < 4 * result.errors[n], n
    assert result.params["b.T"] == result.params["m.T"]
    assert list(result.sets) == ["levels", "g values and gaps", "m", "b"]
    assert sum(c for c, _ in result.sets.values()) == pytest.approx(result.chi2)
    assert abs(result.chi2 - result.dof) < 5 * np.sqrt(2 * result.dof)
    text = result.summary()
    assert "m (chi2 gap)" in str(result.table()) and "B44" in text
    assert fit.scheme(result.values).energies == pytest.approx(yb.energies(
        {n: result.values[n] for n in YB}))
    with pytest.raises(ValueError, match="same information"):
        leave_one_out(result)


def test_low_symmetry_kramers_ion():
    """Er3+ in C2, in the ground term: seven crystal-field numbers from a map and the levels."""
    h = Hamiltonian(Ion("Er3+", basis="term"), "C2")
    field = {"B20": 180.0, "B22": -90.0, "B40": -300.0, "B42": 150.0, "B42i": 120.0, "B44": -200.0,
             "B44i": 160.0, "B60": 120.0, "B62": 80.0, "B62i": -60.0, "B64": 140.0, "B64i": 90.0,
             "B66": -50.0, "B66i": 70.0}
    p = {"zeta": 2400.0, **field}
    line = Transition(("4I15/2", 0), ("4I13/2", 0))
    data = blank(field=np.linspace(0, 3, 9), transitions=line, sites=[np.eye(3), TWO_FOLD],
                 background=1)
    shape = {"m.nu0": 0.2, "m.gauss": 0.5, "m.T": 5.0}
    steps = {"B20": 6, "B22": 6, "B40": 6, "B42": 6, "B42i": 6, "B44": -6, "B60": 4, "m.nu0": 0.05,
             "m.gauss": 0.05}
    truth = {**p, **shape}
    simulated = InFieldFit(h, data, truth, free=["B20"]).simulate(noise=0.02)
    start = {n: v + steps.get(n, 0) for n, v in truth.items()}
    e = h.solve(p).relative[:15]
    e = e + 0.3 * np.random.default_rng(4).normal(size=15) * (np.arange(15) > 0)
    fit = InFieldFit(h, simulated, start, free=list(steps), levels=list(e), sigma=0.3)
    result = fit.fit()
    assert result.optimality.is_minimum and result.determined, result.summary()
    for n in steps:
        assert abs(result.values[n] - truth[n]) < 4 * result.errors[n], n
    assert abs(result.chi2 - result.dof) < 5 * np.sqrt(2 * result.dof)


def test_g_values_know_the_orbital_reduction(yb):
    """g along z of the ground doublet, with k L, from the matrix elements themselves."""
    v = yb.solve(YB).vectors[:, :2]
    m = v.conj().T @ (0.8 * yb.ion.operator("Lz") + G_S * yb.ion.operator("Sz")) @ v
    expected = 2 * np.linalg.eigvalsh(m)[1]
    fit = InFieldFit(yb, blank(), {**YB, **SHAPE, "k_par": 0.8}, free=["k_par"],
                     g_values=[GValue(("2F7/2", 0), (0, 0, 1), expected, 1e-3)])
    assert fit.residual()[0] == pytest.approx(0, abs=1e-6)


# -------------------------------------------------------------- uncertainties

def test_profile_and_bootstrap_agree_with_the_error_bars(yb):
    fit, _ = planted(yb, "background")
    result = fit.fit()
    interval = profile(result, "B20")
    error = result.errors["B20"]
    assert interval.upper - result.values["B20"] == pytest.approx(error, rel=0.1)
    assert result.values["B20"] - interval.lower == pytest.approx(error, rel=0.1)
    samples = bootstrap(result, n=40)
    assert samples.failed == 0
    ratio = samples.errors["B20"] / error
    assert abs(ratio - 1) < 4 / np.sqrt(80)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["background", "correlated", "strain"])
def test_coverage_of_the_error_bars(yb, name):
    """68 % intervals hold the truth in 68 % of 200 simulated experiments."""
    result = planted(yb, name)[0].fit()
    c = coverage(result, n=200)
    assert c.failed == 0
    assert np.all(np.abs(c.fraction - 0.68) < 4 * c.binomial), c
    assert np.all(np.abs(c.scatter_ratio - 1) < 4 / np.sqrt(400)), c


@pytest.mark.slow
def test_coverage_of_a_joint_fit(yb):
    c = coverage(joint_fit(yb)[0].fit(), n=150)
    assert c.failed == 0
    assert np.all(np.abs(c.fraction - 0.68) < 4 * c.binomial), c


def test_ignored_correlation_is_noticed(yb):
    """Fitted as white, correlated noise gives too small errors: by sqrt((1+rho)/(1-rho)) = 2 for
    lines much wider than the correlation length. The fit says so."""
    p = {**YB, **SHAPE, "m.gauss": 1.5}
    data = blank(np.linspace(-8, 8, 801), np.linspace(0, 6, 5), UNIFORM, correlation=0.6)
    data = InFieldFit(yb, data, p, free=["B20"]).simulate(noise=0.05)[0]
    fit = InFieldFit(yb, data, p, free=["B20", "m.nu0"])
    right = fit.fit()
    white = InFieldFit(yb, replace(data, correlation=0.0), p, free=["B20", "m.nu0"]).fit()
    assert any("correlated" in w for w in white.warnings)
    assert not right.warnings or not any("correlated" in w for w in right.warnings)
    assert right.errors["m.nu0"] / white.errors["m.nu0"] == pytest.approx(2, rel=0.02)
    assert fit.report(right)[0].n_effective == pytest.approx(801 * 5 / 4)


# -------------------------------------------------------------- refusals

def test_wrong_input_is_refused(yb):
    p = {**YB, **SHAPE}
    with pytest.raises(ValueError, match="shape"):
        FieldMap(NU, FIELDS, np.zeros((13, 161)), LINE)
    with pytest.raises(ValueError, match="does not fit scan"):
        blank(field_unit="deg")
    with pytest.raises(ValueError, match="rotation"):
        blank(sites=[2 * np.eye(3)])
    with pytest.raises(ValueError, match="noiseless"):
        FieldMap(NU, FIELDS, np.zeros((161, 13)), LINE)
    with pytest.raises(ValueError, match="unknown parameters: m.width"):
        InFieldFit(yb, blank(), {**p, "m.width": 1}, free=["B20"])
    with pytest.raises(ValueError, match="give a value for m.T"):
        InFieldFit(yb, blank(), {**YB, "m.nu0": 0}, free=["B20"])
    with pytest.raises(ValueError, match="needs a width"):
        InFieldFit(yb, blank(), {**YB, "m.nu0": 0, "m.T": 5}, free=["B20"]).residual()
    with pytest.raises(ValueError, match="circular"):
        InFieldFit(yb, blank(), p, free=["B20"], ties={"B40": {"B60": 1}, "B60": {"B40": 1}})
    with pytest.raises(ValueError, match="does not exist"):
        InFieldFit(yb, blank(transitions=Transition(("2F7/2", 4), ("2F5/2", 0))), p,
                   free=["B20"]).residual()
    with pytest.raises(ValueError, match="outside the bounds"):
        InFieldFit(yb, blank(), p, free=["B20"], bounds={"B20": (0, 10)}).fit()
    with pytest.raises(ValueError, match="truncate"):
        InFieldFit(Hamiltonian(Ion("Yb3+"), "D2d", truncate=20000), blank(), p, free=["zeta"])
    with pytest.raises(ValueError, match="names"):
        InFieldFit(yb, [blank(), blank()], p, free=["B20"])


def test_sigma_is_estimated_from_neighbouring_pixels():
    rng = np.random.default_rng(0)
    wide = np.exp(-(NU / 3) ** 2)[:, None] * np.ones(60)
    data = FieldMap(NU, np.arange(60.0), wide + 0.05 * rng.normal(size=wide.shape), LINE)
    assert data.sigma == pytest.approx(0.05, rel=0.05)
