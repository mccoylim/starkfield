"""Fits of field maps: the forward model against the full product space, the elimination of the
intensities, and recovery of planted parameters. All parameters are invented."""
import logging
from dataclasses import replace

import numpy as np
import pytest
from scipy import constants as sc
from scipy.special import sph_harm_y

from starkfield import Hamiltonian, Ion
from starkfield._rotations import block_diagonal, rotation_matrix, wigner_d_su2
from starkfield.constants import A0_ANGSTROM, G_S, GHZ, K_B, MU_B
from starkfield.fit import infield
from starkfield.fit.infield import FieldMap, Gap, GValue, InFieldFit, Transition
from starkfield.fit.intensity import _hermitian_basis
from starkfield.fit.levels import Level, LevelFit
from starkfield.fit.uncertainty import bootstrap, coverage, leave_one_out, profile
from starkfield.hyperfine import _MAGNETIC, Isotope, _couplings
from starkfield.optical import (Transitions, dipole_operator, expand_intensity, from_wavenumber,
                                intensity_basis, voigt)
from starkfield.radial import radial_integrals

YB = {"zeta": 2900.0, "B20": 250.0, "B40": -400.0, "B44": 600.0, "B60": 300.0, "B64": -200.0}
NU = np.linspace(-8, 8, 161)
FIELDS = np.linspace(0, 6, 13)
TILTED = (0.6, 0.3)
LINE = Transition(("2F7/2", 0), ("2F5/2", 0))
SHAPE = {"m.nu0": 0.3, "m.gauss": 0.6, "m.T": 6.0}
TWO_FOLD = np.diag([1.0, -1.0, -1.0])
#: A rotation by 1 rad about (1, 2, 3): not symmetric, unlike a two-fold rotation.
_AXIS = np.cross(np.eye(3), np.array([1.0, 2.0, 3.0]) / np.sqrt(14))
TURNED = np.eye(3) + np.sin(1.0) * _AXIS + (1 - np.cos(1.0)) * _AXIS @ _AXIS
#: Two antiferromagnetic sublattices.
OPPOSITE = {f"m.exchange_{a}1": {f"m.exchange_{a}0": -1} for a in "xz"}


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
                          initial, final, nucleus=None, options=None, exchange=(0, 0, 0),
                          spin=False):
    """Spectra (n_B, n_nu) from the full Hamiltonian in (ion basis) x (nuclear spin).

    initial, final : (first, last) electronic state of the two manifolds.
    exchange : molecular field in the site frame; on g_s S if ``spin``, else on k L + g_s S.
    """
    ion, spectra = h.ion, []
    d = 1 if nucleus is None else round(2 * nucleus.I) + 1
    c = None if nucleus is None else _couplings(h.solve(p), nucleus, **options)
    dia = sc.e**2 * 1e-20 / (12 * sc.m_e) / (sc.h * sc.c * 100) * r2
    for B in fields:
        size = np.linalg.norm(B)
        electron = h.matrix(p).astype(complex)
        for a, factor in enumerate((k[1], k[1], k[0])):
            orbital = factor * ion.operator("L" + "xyz"[a])
            spins = G_S * ion.operator("S" + "xyz"[a])
            electron += MU_B * B[a] * (orbital + spins).toarray()
            electron += MU_B * exchange[a] * (spins if spin else orbital + spins).toarray()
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


@pytest.mark.parametrize("rule", [None, "electric"])
def test_a_line_counts_the_same_in_any_basis_of_its_doublets(yb, rule):
    """The operator W turns with the basis; spectra, residuals and eigenvalues of W do not."""
    line = replace(LINE, rule=rule, polarization=[[1, 0, 0]])
    fit = InFieldFit(yb, blank(transitions=line), {**YB, **SHAPE}, free=["B20"])
    data = fit.simulate(noise=0.02, operators=channels(yb.ion, 2))[0]
    fit = InFieldFit(yb, replace(data, transitions=[line]), {**YB, **SHAPE}, free=["B20"])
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
        q = solution.spaces[0]
        n = m.sizes(zero, solution.spaces)[0]
        assert n == (4 if rule is None else 1)
        w = np.tensordot(solution.v, _hermitian_basis([n]), 1)
        w = w if q is None else q @ w @ q.conj().T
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


@pytest.mark.parametrize("e", [(1, 1j, 0), (1, -1j, 0), (1, 0.4 + 0.3j, 0.2j)])
def test_a_photon_is_emitted_as_it_is_absorbed(yb, e):
    """The same photon has the same lines both ways, |<b|e.M|a>| = |<a|e*.M|b>|, if all states are
    equally populated; the photon of the opposite helicity has others."""
    ends = ("2F7/2", 0), ("2F5/2", 0)
    p = {**YB, "m.nu0": 0.0, "m.gauss": 0.3, "m.T": 1e7}
    spectra = {}
    for kind, line in (("absorption", ends), ("emission", ends[::-1])):
        for name, light in (("e", e), ("e*", np.conj(e))):
            data = blank(np.linspace(-15, 15, 301), np.array([10.0]), kind=kind, background=None,
                         transitions=Transition(*line, "md", [light]))
            y = InFieldFit(yb, data, p, free=["m.nu0"], r2=0).simulate()[0].intensity
            spectra[kind, name] = y / y.sum()
    np.testing.assert_allclose(spectra["emission", "e"], spectra["absorption", "e"], atol=1e-6)
    assert np.abs(spectra["emission", "e*"] - spectra["absorption", "e"]).max() > 1e-2


def test_strain_broadens_in_proportion_to_the_zeeman_energy(yb):
    """Every line of a group of two levels against <b|H_Z|b> - <a|H_Z|a> of the full Hamiltonian;
    at zero field nothing is broadened."""
    upper = Transition(("2F7/2", 0), ("2F5/2", (0, 1)))
    data = blank(np.linspace(-400, 400, 401), np.array([0.0, 1.0]), upper)
    fit = InFieldFit(yb, data, {**YB, **SHAPE, "m.strain": 0.1}, free=["B20"], r2=0, cutoff=0)
    values, zero, solved = fit.problem.evaluate(fit._vector(None))
    lines = solved[0][1].lines
    B = data.fields(values)[0]
    assert np.allclose(lines.gauss[0], 0.6)
    e, v = np.linalg.eigh(yb.matrix(YB, B=B[1]))
    zeeman = yb.matrix(YB, B=B[1]) - yb.matrix(YB)
    energy = np.einsum("pi,pq,qi->i", v.conj(), zeeman, v).real
    shift = (energy[8:, None] - energy[:8]).ravel()
    position = (e[8:, None] - e[:8]).ravel()
    e0 = yb.solve(YB).states
    found = lines.nu[1] - 0.3 + (e0[8:12].mean() - e0[:2].mean())
    at = np.abs(found[:, None] - position).argmin(axis=1)
    assert np.allclose(found, position[at], atol=2e-3)
    assert np.allclose(lines.gauss[1], np.hypot(0.6, 0.1 * shift[at]), rtol=2e-3)


def test_start_names_are_checked(yb):
    """A misspelt name, or another value of a fixed parameter, must not be ignored."""
    fit = InFieldFit(yb, blank(), YB | {"m.nu0": 0.0, "m.gauss": 0.6, "m.T": 5.0},
                     free=["m.nu0"])
    with pytest.raises(ValueError, match="unknown parameters: m.nu;"):
        fit.fit(start={"m.nu": 0.1})
    with pytest.raises(ValueError, match="B20 = 1, here"):
        fit.fit(start={"B20": 1.0})


def test_strain_started_at_zero_is_found(yb):
    """Its effect starts with strain^2: zero is a stationary point of chi2."""
    fit, truth = planted(yb, "strain")
    start = {**fit._start, "m.strain": 0.0}
    result = fit.fit(start=start)
    assert abs(result.values["m.strain"] - truth["m.strain"]) < 4 * result.errors["m.strain"]
    assert fit.fit(start=result.params).chi2 == pytest.approx(result.chi2, rel=1e-6)


def test_strain_may_reach_zero(yb):
    """A derivative at strain 0 moves it away from 0: the states need their magnetic part, zeros
    there. The width is even in the strain, so its column is zero."""
    fit, _ = planted(yb, "strain")
    jacobian = fit.problem.jacobian(fit._vector({**fit._start, "m.strain": 0.0}))
    at = fit.problem.names.index("m.strain")
    assert np.all(jacobian[:, at] == 0) and np.any(jacobian != 0)


def test_a_width_that_no_line_has_is_reported(yb):
    """A free width of a map without lines: the identifiability check steps towards gauss = 0,
    where a line has no width and the model no value."""
    p = {**YB, **SHAPE}
    ideal = InFieldFit(yb, blank(), p, free=["m.nu0"])
    data = ideal.simulate(noise=0.02, operators=channels(yb.ion, 1, seed=5))[0]
    flat = replace(blank(name="flat", background=0),
                   intensity=np.full((len(NU), len(FIELDS)), 0.8))
    p |= {f"flat.{n}": p[f"m.{n}"] for n in ("nu0", "gauss", "T")}
    result = InFieldFit(yb, [data, flat], p, free=["m.nu0", "flat.gauss"]).fit("lm")
    assert result.identifiability.undetermined == [{"flat.gauss": 1.0}]
    assert result.identifiability.acts == [False]


def test_improper_sites_act_on_axial_vectors(yb):
    """An inversion image responds like the original; a mirror plane like the two-fold axis."""
    p = {**YB, **SHAPE}
    line = Transition(("2F7/2", 0), ("2F5/2", 0), intensity="md", polarization=[[1, 1j, 0]])

    def spectrum(*sites):
        return InFieldFit(yb, blank(transitions=line, sites=sites), p, free=["B20"]).simulate()[
            0].intensity
    assert np.allclose(spectrum(np.eye(3), -np.eye(3)), 2 * spectrum(np.eye(3)))
    assert np.allclose(spectrum(-TWO_FOLD), spectrum(TWO_FOLD))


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


def test_whitening_makes_the_noise_white(yb):
    """The transformation maps the covariance s_i s_j rho^|i-j| of the valid pixels to the unit
    matrix, also across missing ones, and simulated noise has that covariance."""
    n, rho = 12, 0.7
    sigma = np.linspace(1, 2, n)[:, None] * np.ones((1, 3))
    y = np.zeros((n, 3))
    y[5, 1] = y[[0, 3, 4, 5, 9, 11], 2] = np.nan
    data = FieldMap(np.arange(n), [0, 1, 2], y, LINE, sigma=sigma, correlation=rho)
    model = infield._MapModel(InFieldFit(yb, blank(), {**YB, **SHAPE}, free=["B20"])._ion, data, 0)
    unit = np.broadcast_to(np.eye(n), (3, n, n))
    white = model.white(unit, True).transpose(0, 2, 1)
    colour = np.array([model.coloured(np.tile(e, (3, 1))) for e in np.eye(n)]).transpose(1, 2, 0)
    i = np.arange(n)
    noise = np.outer(sigma[:, 0], sigma[:, 0]) * rho ** np.abs(i[:, None] - i)
    for b in range(3):
        k = np.flatnonzero(model.valid[b])
        whitened = white[b] @ noise @ white[b].T
        assert np.allclose(whitened[np.ix_(k, k)], np.eye(len(k)))
        c = colour[b][np.ix_(k, k)]
        assert np.allclose(c @ c.T, noise[np.ix_(k, k)])


# -------------------------------------------------------------- recovery, feature by feature

SECOND = Transition(("2F7/2", 0), ("2F5/2", 1))
UNIFORM = Transition(("2F7/2", 0), ("2F5/2", 0), intensity="uniform")
SIGMA = Transition(("2F7/2", 0), ("2F5/2", 0), rule="electric", polarization=[[1, 0, 0]])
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
    "electric rule": ({"transitions": SIGMA}, {},
                      {"m.nu0": 0.05, "m.gauss": 0.1, "B20": 8, "B44": 8}),
    "magnetic rule, two sites": (
        {"transitions": Transition(("2F7/2", 0), ("2F5/2", 0), rule="magnetic",
                                   polarization=[[1, 0, 0]]), "sites": [np.eye(3), TWO_FOLD]},
        {}, {"m.nu0": 0.05, "B20": 8, "k_par": 0.02}),
    "rule on two levels": ({"transitions": Transition(("2F7/2", 0), ("2F5/2", (0, 1)),
                                                      rule="electric", polarization=[[1, 0, 0]]),
                            "spectral": np.linspace(-60, 90, 401)}, {"m.gauss": 4.0},
                           {"m.nu0": 0.3, "m.gauss": 0.3}),
    "correlated": ({"correlation": 0.6}, {}, {"m.nu0": 0.05, "m.gauss": 0.1, "B20": 8}),
    "missing pixels": ({}, {}, {"m.nu0": 0.05, "m.gauss": 0.1, "B20": 8}),
    "correlated, missing": ({"correlation": 0.6}, {}, {"m.nu0": 0.05, "m.gauss": 0.1, "B20": 8}),
    "exchange, sublattices": ({"sites": [np.eye(3)] * 2, "transitions": UNIFORM},
                              {"m.exchange_x0": 0.8, "m.exchange_z0": 1.5},
                              {"m.exchange_x0": 0.15, "m.exchange_z0": -0.15, "k_par": 0.02,
                               "m.nu0": 0.05}),
    "exchange, spin": ({"sites": [np.eye(3)] * 2, "transitions": UNIFORM},
                       {"m.exchange_x0": 2.0, "m.exchange_z0": 3.0},
                       {"m.exchange_x0": 0.3, "m.exchange_z0": -0.3, "B20": 8, "m.nu0": 0.05}),
    # x stays fixed: with free W it is correlated (0.98) with z
    "exchange, free operators": ({"sites": [np.eye(3)] * 2},
                                 {"m.exchange_x0": 0.8, "m.exchange_z0": 1.5},
                                 {"m.exchange_z0": -0.15, "m.nu0": 0.05}),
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
    if name.startswith("exchange"):
        make |= {"ties": OPPOSITE, "exchange": "spin" if "spin" in name else "moment"}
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
    if "missing" in name:
        y[rng.random(y.shape) < 0.25] = np.nan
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
                                  or n in ("magnetic dipole", "electric rule")])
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


def chi2_slopes(fit, steps):
    """(J^T r, numerical derivative of chi2/2) at the start values."""
    p, x = fit.problem, fit._vector(None)
    numeric = [(np.sum(p.residual(x + e) ** 2) - np.sum(p.residual(x - e) ** 2)) / (4 * h)
               for h, e in zip(steps, np.diag(steps))]
    return p.jacobian(x).T @ p.residual(x), np.array(numeric)


@pytest.mark.parametrize("direction", [(0.0, 0.0), (0.6, 0.3)])
@pytest.mark.parametrize("group", ["D2d", "C2"])
def test_gradient_of_a_line_between_singlets(group, direction):
    """Singlets have no first-order Zeeman effect: everything comes from the second order."""
    field = {"B20": 300.0, "B40": -400.0, "B44": 600.0, "B60": 100.0, "B64": 50.0}
    if group == "C2":
        field |= {"B22": 80.0, "B42": 100.0, "B42i": -60.0, "B44i": 90.0}
    h = Hamiltonian(Ion("Eu3+", basis="term"), group)
    p = {"zeta": 1330.0, **field, "m.nu0": 0.1, "m.gauss": 0.6, "m.T": 6.0}
    scheme = h.solve({"zeta": 1330.0, **field})
    upper = [k for k, i in enumerate(scheme.multiplet("7F1").indices) if scheme.degeneracy[i] == 1]
    data = blank(np.linspace(-3, 3, 121), np.linspace(0, 12, 7),
                 Transition(("7F0", 0), ("7F1", upper[0])), direction=direction)
    free = ["zeta", *(["B20", "B22", "B42i"] if group == "C2" else ["B20", "B44"])]
    data = InFieldFit(h, data, p, free=free).simulate(operators=channels(h.ion, 1, 5),
                                                      noise=0.02)[0]
    shifted = p | {n: p[n] + (30.0 if n != "zeta" else 25.0) for n in free}
    slope, numeric = chi2_slopes(InFieldFit(h, data, shifted, free=free), np.full(len(free), 1.0))
    assert np.abs(numeric).max() > 1
    assert np.allclose(slope, numeric, rtol=1e-3, atol=1e-3 * np.abs(numeric).max())


@pytest.mark.parametrize("case", ["operator", "circular md", "nuclear spin", "zero field only",
                                  "cancelled by exchange"])
def test_gradient_where_states_are_degenerate(yb, case):
    """A spectrum at B = 0 in the map: the sorted levels have a cusp there, the spectrum not."""
    line, options = LINE, {}
    p = {**YB, **SHAPE}
    if case == "circular md":
        line = Transition(("2F7/2", 0), ("2F5/2", 0), intensity="md", polarization=[[1, 1j, 0]])
    if case in ("nuclear spin", "zero field only"):
        options = {"isotopes": [Isotope("odd", 1.5, 0.5, 0, 1.0)]}
        p["odd.r3"] = 13.0
    fields = np.array([0.0] if case == "zero field only" else [0.0, 1.0, 3.0])
    along_z = "md" in case or "exchange" in case
    data = blank(field=fields, transitions=line, direction=(0.0, 0.0) if along_z else TILTED)
    free = ["m.B0", "B20", "k_perp"]
    if "exchange" in case:                              # the two fields cancel at 1 T
        free, p["m.exchange_z0"] = ["m.exchange_z0", "B20", "k_par"], -1.0
    data = InFieldFit(yb, data, p, free=free, **options).simulate(
        operators=channels(yb.ion, 1, 5), noise=0.02)[0]
    fit = InFieldFit(yb, data, {**p, "m.nu0": 0.35, "B20": 262.0}, free=free, **options)
    slope, numeric = chi2_slopes(fit, np.array([2e-4, 0.1, 1e-3]))
    size = 1e-3 * np.abs(numeric).max() + (0.5 if case == "zero field only" else 0.0)
    assert np.allclose(slope, numeric, rtol=1e-3, atol=size)


def test_no_line_in_the_window(yb):
    """The residual is that of the background alone, and a global search can start there."""
    p = {**YB, **SHAPE}
    data = InFieldFit(yb, blank(), p, free=["m.nu0"]).simulate(noise=0.05)[0]
    fit = InFieldFit(yb, data, {**p, "m.nu0": 100.0}, free=["m.nu0"], bounds={"m.nu0": (-150, 150)})
    y = data.intensity
    assert np.sum(fit.residual() ** 2) == pytest.approx(
        np.sum((y - y.mean(axis=0)) ** 2) / data.sigma**2)
    assert np.all(fit.problem.jacobian(fit._vector(None)) == 0)
    assert any("no line" in w for w in fit.problem.warnings(fit._vector(None)))
    found = fit.fit("multistart", n_starts=6, n_screen=256)
    assert found.values["m.nu0"] == pytest.approx(0.3, abs=4 * found.errors["m.nu0"])


def test_the_scale_of_sigma_does_not_change_the_count(yb):
    """With all sigmas wrong by 1000 the fit counts the same intensities; errors scale."""
    fit, _ = planted(yb, "background")
    a = fit.fit()
    for factor in (1e3, 1e-3):
        data = replace(fit.maps[0], sigma=fit.maps[0].sigma * factor)
        b = InFieldFit(yb, data, {**YB, **SHAPE, **fit._start}, free=a.free).fit()
        assert b.n_offsets == a.n_offsets
        assert b.scaled_errors["B20"] == pytest.approx(a.scaled_errors["B20"], rel=1e-4)


def test_gains_of_empty_and_inverted_spectra(yb):
    """A gain cannot be negative, and a spectrum without data counts no gain."""
    p = {**YB, **SHAPE}
    data = InFieldFit(yb, blank(transitions=UNIFORM, gains=True), p, free=["B20"]).simulate(
        noise=0.01)[0]
    y = data.intensity.copy()
    y[:, 3], y[:, [5, 6]] = -y[:, 3], np.nan
    fit = InFieldFit(yb, replace(data, intensity=y), p, free=["m.nu0"])
    report = fit.report()[0]
    assert report.gains[3] == 0 and np.all(np.delete(report.gains, 3) > 0.9)
    assert report.n_intensities == 1
    assert fit.n_offsets == 1 + 11 + 9                  # scale, backgrounds, 10 gains of mean 1


def test_warnings_of_the_map(yb):
    """Photon energy, accidental degeneracy, and a correlation that is set too large."""
    p = {**YB, **SHAPE}
    x = np.array([250.0])

    def warned(data, **values):
        return " ".join(InFieldFit(yb, data, p | values, free=["B20"]).problem.warnings(x))
    data = InFieldFit(yb, blank(), p, free=["B20"]).simulate(noise=0.05)[0]
    assert not warned(data)
    assert "anticorrelated" in warned(replace(data, correlation=0.5))
    inside = Transition(("2F7/2", 0), ("2F7/2", 1))
    far_infrared = InFieldFit(yb, blank(transitions=inside), p, free=["B20"]).simulate(
        noise=0.05)[0]
    assert "stimulated" in warned(far_infrared)
    # two multiplets that meet: the field couples them at first order
    ion = Hamiltonian(Ion("Yb3+"), None)
    line = Transition(("2F7/2", 0), ("2F5/2", 0))
    fit = InFieldFit(ion, blank(transitions=line), {"zeta": 1e-9, "B20": 1.0, **SHAPE},
                     free=["B20"])
    assert any("mixes a manifold" in w for w in fit.problem.warnings(np.array([1.0])))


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
@pytest.mark.parametrize("name", ["background", "correlated, missing", "strain",
                                  "exchange, sublattices"])
def test_coverage_of_the_error_bars(yb, name):
    """68 % intervals hold the truth in 68 % of 200 simulated experiments, with the noise added
    to the raw pixels."""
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

def test_simulate_keeps_the_ties_to_an_overridden_value(yb):
    """Also to a value that is not free, and through a chain of ties."""
    make = {"free": ["m.nu0"], "r2": 0, "ties": {"m.exchange_z1": {"m.exchange_z0": -1},
                                                 "m.exchange_x0": {"m.exchange_z1": 0.5}}}
    given = {**YB, **SHAPE, "m.exchange_z0": 1.0}
    data = blank(sites=[np.eye(3)] * 2)
    overridden = InFieldFit(yb, data, given, **make).simulate({"m.exchange_z0": 2.0})[0]
    direct = InFieldFit(yb, data, {**given, "m.exchange_z0": 2.0}, **make).simulate()[0]
    assert np.allclose(overridden.intensity, direct.intensity, atol=1e-9 * direct.intensity.max())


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


def test_sigma_is_estimated_from_differences_of_pixels():
    rng = np.random.default_rng(0)
    wide = np.exp(-(NU / 3) ** 2)[:, None] * np.ones(60)
    data = FieldMap(NU, np.arange(60.0), wide + 0.05 * rng.normal(size=wide.shape), LINE)
    assert data.sigma == pytest.approx(0.05, rel=0.05)


def noisy_lines(rho=0.0, snr=30, n=512, fields=20, seed=0):
    """Gaussian lines of 4 pixels FWHM all over the window, plus AR(1) noise of unit variance."""
    rng = np.random.default_rng(seed)
    x = np.arange(n)[:, None, None]
    centres = rng.uniform(0, n, (n // 8, fields))
    heights = snr * rng.uniform(0.3, 1, (n // 8, fields))
    y = np.sum(heights * np.exp(-4 * np.log(2) * ((x - centres) / 4) ** 2), axis=1)
    noise = rng.normal(size=(n, fields))
    for i in range(1, n):
        noise[i] = rho * noise[i - 1] + np.sqrt(1 - rho**2) * noise[i]
    return y + noise


def estimate(y, **options):
    return FieldMap(np.arange(len(y)), np.arange(y.shape[1]), y, LINE, **options).sigma


@pytest.mark.parametrize("rho", [0.0, 0.5])
def test_sigma_of_a_map_full_of_lines(rho):
    """Unit noise is recovered within its scatter (about 1.5 % here); first differences give 2.6
    (rho = 0) and 3.3 (rho = 0.5) on these maps, because they count the slopes as noise."""
    assert estimate(noisy_lines(rho), correlation=rho) == pytest.approx(1, rel=0.05)


def test_sigma_with_correlation_that_is_not_given_is_too_small():
    """Fifth differences c of AR(1) noise have the variance sum c_i c_j rho^|i-j|, not sum c_i^2:
    the estimate is low by the square root of the ratio."""
    rho, c = 0.5, np.array([1, -5, 10, -10, 5, -1])
    low = np.sqrt(c @ rho ** np.abs(np.subtract.outer(range(6), range(6))) @ c / (c @ c))
    assert low == pytest.approx(0.60, abs=0.005)                      # the docstring number
    assert estimate(noisy_lines(rho, snr=0)) == pytest.approx(low, rel=0.05)


def test_sigma_with_gaps_and_short_spectra():
    y = noisy_lines()
    rng = np.random.default_rng(1)
    y[rng.random(y.shape) < 0.3] = np.nan
    y[100:150] = np.nan
    assert estimate(y) == pytest.approx(1, rel=0.15)                  # few complete stencils
    noise = rng.normal(size=(10, 400))
    for pixels in (2, 4, 10):                                         # lower orders, then the fifth
        assert estimate(noise[:pixels]) == pytest.approx(1, rel=0.15)
    noise[1::2] = np.nan                                              # no two neighbours
    with pytest.raises(ValueError, match="noiseless"), pytest.warns(RuntimeWarning):
        estimate(noise)


def test_default_sigma_uses_a_high_order_only_with_enough_stencils():
    """A large map with 30 % of the pixels masked has over 1000 complete fifth differences: they are
    used (a lower order would count the lines). One spectrum with a single run of six pixels has one:
    a lower order is used (from one value no spread follows)."""
    y = noisy_lines()
    y[np.random.default_rng(1).random(y.shape) < 0.3] = np.nan
    assert estimate(y) == pytest.approx(1, rel=0.08)
    fine = np.arange(161) / 8               # 8 x interpolated: differences vanish up to round-off
    rough = np.random.default_rng(4).normal(size=(22, 13))
    with pytest.raises(ValueError, match="interpolated"):
        estimate(np.stack([np.interp(fine, np.arange(22), w) for w in rough.T], axis=1))
    one = np.random.default_rng(2).normal(size=(600, 1))
    one[5::6] = np.nan
    one[5] = 0.0
    assert estimate(one) == pytest.approx(1, rel=0.2)


@pytest.mark.parametrize("shape", [(161, 13), (10, 13)])
def test_doubtful_default_sigma_is_reported(yb, caplog, shape):
    rng = np.random.default_rng(3)
    white = rng.normal(size=(shape[0] + 1, shape[1]))
    assert not FieldMap(np.arange(shape[0]), np.arange(13), white[1:], LINE).doubtful_sigma
    assert not caplog.records
    x = np.arange(shape[0]) / 4                        # linear interpolation onto a 4 x finer grid
    smoothed = np.stack([np.interp(x, np.arange(len(white)), w) for w in white.T], axis=1)
    data = FieldMap(np.arange(shape[0]), np.arange(13), smoothed, LINE)
    assert data.doubtful_sigma and data.sigma < 0.3           # the noise is about 0.8
    assert "unreliable" in caplog.text


def test_doubtful_default_sigma_is_in_the_warnings_of_a_fit(yb):
    fit = planted(yb, next(iter(CASES)))[0]
    assert not [w for w in fit.fit().warnings if "unreliable" in w]
    fit.maps[0].doubtful_sigma = True
    assert [w for w in fit.fit().warnings if "unreliable" in w]


def test_missing_bound_of_the_intensities_is_reported(yb, monkeypatch):
    """gap = inf means that nothing is proved about the intensities; it must not pass in silence."""
    fit, _ = planted(yb, next(iter(CASES)))
    result = fit.fit()
    assert not [w for w in result.warnings if "guaranteed" in w]
    monkeypatch.setattr("starkfield.fit.infield._psd_gap", lambda *args: np.inf)
    said = [w for w in fit.fit().warnings if "not guaranteed" in w]
    assert len(said) == 1 and "chi2 gap inf" in said[0]


def test_single_level_with_its_own_shift_beside_a_map(yb):
    """It is counted neither as a datum nor as a shift: the statistics are those without it."""
    given = {**YB, **SHAPE}
    maps = InFieldFit(yb, blank(), given, free=["B20"]).simulate(noise=0.02, seed=1)
    lower = {"2F7/2": yb.solve(YB).relative[:4].tolist()}
    options = dict(free=["B20", "m.nu0"], offset="multiplet")
    a, b = (InFieldFit(yb, maps, given, levels=levels, **options).fit()
            for levels in (lower, {**lower, "2F5/2": [10300.0]}))
    assert (a.n_data, a.n_offsets, a.dof) == (b.n_data, b.n_offsets, b.dof)
    assert a.sets["levels"][1] == b.sets["levels"][1] == 4


@pytest.mark.parametrize("zero, options, used", [
    (Level(0.0, sigma=0.5), {}, "common"), (0.0, {}, "ground"),
    (0.0, {"offset": "common"}, "common")])
def test_levels_count_from_zero_as_in_a_level_fit(yb, zero, options, used):
    """A map of zeros says nothing (no background, no intensity), so the levels alone decide."""
    free = ["B20", "B40"]
    e = yb.solve(YB).relative[1:]
    levels = [zero, *(e + 0.5 * np.random.default_rng(0).normal(size=e.size))]
    start = {"B20": 260.0, "B40": -390.0}
    alone = LevelFit(yb.ion, levels, "D2d", free=free, sigma=0.5, **options,
                     fixed={n: v for n, v in YB.items() if n not in free})
    alone = alone.fit(method="lm", start=start)
    joint = InFieldFit(yb, blank(background=None), {**YB, **SHAPE, **start}, free=free,
                       levels=levels, sigma=0.5, **options).fit()
    assert joint.offset == alone.offset == used == joint.to_dict()["offset"]
    assert f"Zero of energy: offset='{used}'" in joint.summary()
    assert (joint.n_offsets, joint.sets["levels"][1]) == (alone.n_offsets, alone.n_data)
    assert joint.chi2 == pytest.approx(alone.chi2, rel=1e-6)
    assert joint.errors == pytest.approx(alone.errors, rel=1e-4)


@pytest.mark.parametrize("sigma", [None, 1.0])           # offset "ground" and "common"
@pytest.mark.parametrize("ground", [0, 1])
def test_a_wrong_ground_level_is_in_the_first_statement(yb, ground, sigma):
    """The second level observed as the ground level: a level fit says so first, and so does this."""
    scheme = yb.solve(YB)
    levels = [Level(scheme.relative[i] - scheme.relative[ground], irrep=scheme.irreps[i],
                    sigma=sigma if i == ground else None)
              for i in range(ground, 4)]
    fit = InFieldFit(yb, blank(background=None), {**YB, **SHAPE}, free=["B20"], levels=levels)
    text = "The calculated ground level is not the observed one: 1 level(s) lie below"
    assert fit.fit().statements()["best_fit"].startswith(text) is (ground == 1)


# -------------------------------------------------------------- exchange field

@pytest.mark.parametrize("mode", ["moment", "spin"])
@pytest.mark.parametrize("whole", [True, False])
def test_exchange_field_is_the_full_diagonalisation(yb, mode, whole):
    """Tilted applied and exchange fields, another exchange field on each of two sites, the second
    turned by a general rotation, orbital reduction and diamagnetic term against the undivided
    Hamiltonian. With all states in the manifold and a nucleus of large moment the two agree to
    rounding, so the nucleus does not see the exchange field; with one multiplet each, to the third
    order of the fields."""
    odd = Isotope("odd", 1.5, 30.0, 1.5, 1.0) if whole else None
    line = Transition((None, 0), (None, 4)) if whole else LINE
    exchange = np.array([[1.5, -0.7, 2.0], [-0.4, 1.1, -1.2]])
    p = {**YB, "k_par": 0.9, "k_perp": 1.1, "m.T": 9.0, "m.gauss": 0.3, "m.offset": 0.2}
    p |= {f"m.exchange_{a}{s}": exchange[s, i] for s in range(2) for i, a in enumerate("xyz")}
    if odd:
        p |= {"odd.r3": 13.0, "odd.kappa": -0.1, "odd.Pzz": 0.4, "odd.Pxx": -0.4}
    nu = yb.solve(YB).relative[4] + np.linspace(-12, 12, 241)
    data = blank(nu, np.array([0.0, 1.0, 2.5]), line, absolute=True, background=None,
                 sites=[np.eye(3), TURNED])
    fit = InFieldFit(yb, data, p, free=["B20"], r2=0.5, neighbours=6, cutoff=0, exchange=mode,
                     isotopes=[odd] if odd else None)
    operators = channels(yb.ion, 2)
    y = fit.simulate(operators=operators)[0].intensity.T
    low, high = zero_field_projectors(yb, YB, (0, 2), (8, 10))
    projected = [high @ o @ low for o in operators]
    fields = data.fields(fit.problem.constant)
    lattice = np.diag([-0.4, 0.0, 0.4])
    direct = sum(product_space_spectra(
        yb, YB, fields[s], nu - 0.2, projected, k=(0.9, 1.1), r2=0.5, T=9.0, gauss=0.3,
        initial=(0, 8), final=(8, 14), nucleus=odd, exchange=exchange[s] @ rotation,
        spin=mode == "spin", options={"r3": 13.0, "kappa": -0.1, "lattice": lattice})
        for s, rotation in enumerate([np.eye(3), TURNED]))
    assert np.abs(y - direct).max() < (1e-8 if whole else 1e-5) * direct.max()


def test_exchange_on_the_moment_is_an_applied_field(yb):
    """Without diamagnetic term and nucleus only B + B_ex enters: the spectra are those of that
    applied field, strain included. Along the field axis B_ex and B0 are one parameter."""
    p = {**YB, **SHAPE, "m.strain": 0.1, "k_par": 0.9}
    exchange = np.array([1.0, -2.0, 1.5])
    theta, phi = TILTED
    n = np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])
    fields, operators = np.array([0.0, 1.0, 3.0]), channels(yb.ion, 1)
    with_exchange = p | {f"m.exchange_{a}0": exchange[i] for i, a in enumerate("xyz")}
    y = InFieldFit(yb, blank(field=fields), with_exchange, free=["B20"], r2=0).simulate(
        operators=operators)[0].intensity
    for i, B in enumerate(fields):
        total = B * n + exchange
        one = blank(field=np.array([np.linalg.norm(total)]), direction=total)
        other = InFieldFit(yb, one, p, free=["B20"], r2=0).simulate(operators=operators)[0]
        assert np.allclose(y[:, i], other.intensity[:, 0], atol=1e-9 * other.intensity.max())
    free = ["m.B0", "m.exchange_z0"]
    given = p | {"m.exchange_z0": 0.7}
    data = blank(direction=(0.0, 0.0))
    data = InFieldFit(yb, data, given, free=free, r2=0).simulate(noise=0.02,
                                                                operators=operators)[0]
    j = InFieldFit(yb, data, given | {"m.nu0": 0.35}, free=free, r2=0)
    j = j.problem.jacobian(np.array([0.0, 0.7]))
    assert np.abs(j).max() > 1
    assert np.allclose(j[:, 0], -j[:, 1], atol=1e-6 * np.abs(j).max())


def test_two_sublattices_of_isolated_doublets():
    """Closed form. A multiplet in an axial field has states |M>: with B and B_ex = +-b along the
    axis the lines |+-M_i> -> |+-M_f> are at nu0 +- (g_f -+ g_i) mu_B (B +- b)/2, g = 2 g_J |M|,
    with the Boltzmann weight of the initial state."""
    h = Hamiltonian(Ion("Yb3+", basis="multiplet", multiplet="2F7/2"), "D2d")
    crystal, b, T = {"B20": 800.0}, 1.3, 4.0
    p = {**crystal, "m.nu0": 0.3, "m.gauss": 0.5, "m.T": T, "m.exchange_z0": b}
    nu, fields = np.linspace(-10, 10, 401), np.array([0.0, 1.0, 2.5, 5.0])
    data = blank(nu, fields, Transition(("2F7/2", 0), ("2F7/2", 1), intensity="uniform"),
                 direction=(0.0, 0.0), sites=[np.eye(3)] * 2, background=None)
    fit = InFieldFit(h, data, p, free=["m.nu0"], r2=0, cutoff=0,
                     ties={"m.exchange_z1": {"m.exchange_z0": -1}})
    y = fit.simulate()[0].intensity
    M, energy = np.array(h.ion.M, float), np.diag(h.matrix(crystal)).real
    order = np.argsort(energy, kind="stable")
    low, high = order[:2], order[2:4]
    g_J = 1 + (G_S - 1) / 7                     # L = 3, S = 1/2, J = 7/2
    expected = np.zeros_like(y)
    for column, B in enumerate(fields):
        for total in (B + b, B - b):
            level = energy + g_J * MU_B * M * total
            weight = np.exp(-(level - level.min()) / (K_B * T))
            for i in low:
                for f in high:
                    position = 0.3 + g_J * MU_B * total * (M[f] - M[i])
                    expected[:, column] += weight[i] / weight.sum() * voigt(nu - position, 0.5)
    g_i, g_f = (2 * g_J * abs(M[k[0]]) for k in (low, high))
    assert g_i != g_f and set(np.abs(M[low])) != set(np.abs(M[high]))
    assert np.allclose(y, expected, atol=1e-8 * expected.max())
    found = np.sort(fit.problem.evaluate(fit._vector(None))[2][0][1].lines.nu[3])
    positions = [0.3 + s * (g_f + t * g_i) * MU_B * (5.0 + u * b) / 2
                 for s in (1, -1) for t in (1, -1) for u in (1, -1)]
    assert np.allclose(found, np.sort(positions), atol=1e-9)


@pytest.mark.parametrize("mode", ["moment", "spin"])
def test_spin_exchange_splits_multiplets_by_g_j_minus_1(yb, mode):
    """Exchange alone along the axis of a very weak axial field: a doublet |+-M> of a J multiplet
    splits by g mu_B b 2|M| with g = g_J ("moment") or g_s (g_J - 1)/(g_s - 1) ("spin"), which has
    opposite signs in 2F7/2 and 2F5/2."""
    h, weak, b = Hamiltonian(Ion("Yb3+"), "D2d"), {"zeta": 2900.0, "B20": 0.5}, 3.0
    p = {**weak, "m.nu0": 0.3, "m.gauss": 0.3, "m.T": 6.0, "m.exchange_z0": b}
    data = blank(field=np.array([0.0]), transitions=UNIFORM, direction=(0.0, 0.0))
    fit = InFieldFit(h, data, p, free=["m.nu0"], r2=0, exchange=mode)
    lines = fit.problem.evaluate(fit._vector(None))[2][0][1].lines
    found = np.sort(lines.nu[0][lines.active[0]])
    scheme = h.solve(weak)
    starts = np.r_[0, np.cumsum(scheme.degeneracy)]
    squared = h.ion.operator("Jz") @ h.ion.operator("Jz")
    half = []
    for label, sign in (("2F7/2", 1), ("2F5/2", -1)):
        g_J = 1 + sign * (G_S - 1) / 7
        g = g_J if mode == "moment" else G_S * (g_J - 1) / (G_S - 1)
        i = scheme.multiplet(label).indices[0]
        v = scheme.vectors[:, starts[i]:starts[i + 1]]
        M = np.sqrt(np.trace(v.conj().T @ (squared @ v)).real / 2)
        half.append(g * MU_B * b * M)
    lines = [0.3 + s * half[1] + t * half[0] for s in (1, -1) for t in (1, -1)]
    assert np.allclose(found, np.sort(lines), atol=1e-3)


@pytest.mark.parametrize("name", ["sites", "magnetic dipole", "strain", "isotopes"])
def test_free_exchange_at_zero_changes_nothing(yb, name):
    """The six-vector form at B_ex = 0 against the three-vector form used without exchange."""
    fit, truth = planted(yb, name)
    values = {**YB, **SHAPE, **CASES[name][1], **fit._start}
    isotopes = [Isotope("even", 0, 0, 0, 0.7), Isotope("odd", 0.5, 0.5)] \
        if name == "isotopes" else None
    free = list(truth)
    six = InFieldFit(yb, fit.maps[0], values, free=[*free, "m.exchange_x0"], isotopes=isotopes)
    x = fit._vector(None)
    a, b = fit.problem, six.problem
    assert len(a.evaluate(x)[1].operators) == 3 and len(b.evaluate(np.r_[x, 0])[1].operators) == 6
    r, j = a.residual(x), a.jacobian(x)
    assert np.allclose(b.residual(np.r_[x, 0]), r, atol=1e-7 * np.abs(r).max())
    other = b.jacobian(np.r_[x, 0])
    assert np.allclose(other[:, :-1], j, atol=1e-6 * np.abs(j).max())
    assert np.abs(other[:, -1]).max() > 0


@pytest.mark.parametrize("mode", ["moment", "spin"])
def test_g_values_do_not_see_the_exchange_field(yb, mode):
    """g of the ground doublet is that of the applied field, from the matrix elements themselves."""
    v = yb.solve(YB).vectors[:, :2]
    m = v.conj().T @ (yb.ion.operator("Lz") + G_S * yb.ion.operator("Sz")) @ v
    fit = InFieldFit(yb, blank(), {**YB, **SHAPE, "m.exchange_z0": 3.0}, free=["B20"],
                     exchange=mode,
                     g_values=[GValue(("2F7/2", 0), (0, 0, 1), 2 * np.linalg.eigvalsh(m)[1], 1e-3)])
    assert fit.residual()[0] == pytest.approx(0, abs=1e-6)


def test_the_exchange_field_counts_in_the_mixing_warning():
    """Two multiplets that meet, no applied field: the exchange field alone couples them."""
    ion = Hamiltonian(Ion("Yb3+"), None)

    def warned(exchange):
        p = {"zeta": 1e-9, "B20": 1.0, **SHAPE, "m.exchange_z0": exchange}
        fit = InFieldFit(ion, blank(field=np.array([0.0])), p, free=["B20"])
        return any("mixes a manifold" in w for w in fit.problem.warnings(np.array([1.0])))
    assert warned(1.0) and not warned(0.0)


def test_a_small_exchange_field_is_not_a_detection(yb):
    """Free operator, B on the fourfold axis and B_ex across it: chi2 has a cusp with its maximum
    at B_ex = 0, and noise alone gives a field of more than 3 error bars. The fit says so, and says
    nothing of the kind for a real field."""
    free, axial = ["m.exchange_x0"], blank(direction=(0.0, 0.0))
    fits = {}
    for truth in (0.0, 1.5):
        given = {**YB, **SHAPE, "m.exchange_x0": truth}
        data = InFieldFit(yb, axial, given, free=free).simulate(
            noise=0.02, seed=1, operators=channels(yb.ion, 1, 5))[0]
        fit = InFieldFit(yb, data, {**YB, **SHAPE}, free=free)
        fits[truth] = fit, fit.fit()
        assert any("raises chi2 by only" in w for w in fits[truth][1].warnings) is (truth == 0)
    fit, result = fits[0.0]
    assert abs(result.values[free[0]]) > 3 * result.errors[free[0]]

    def chi2(x):
        r = fit.residual({free[0]: x})
        return r @ r
    zero, h = chi2(0.0), 1e-4
    assert chi2(h) == pytest.approx(chi2(-h), rel=1e-10) and chi2(h) < zero
    assert (zero - chi2(2 * h)) / (zero - chi2(h)) == pytest.approx(2, rel=0.05)  # parabola: 4


def test_wrong_exchange_input_is_refused(yb):
    p = {**YB, **SHAPE}
    with pytest.raises(ValueError, match="exchange must be"):
        InFieldFit(yb, blank(), p, free=["B20"], exchange="heisenberg")
    with pytest.raises(ValueError, match="unknown parameters: m.exchange_z1"):
        InFieldFit(yb, blank(), {**p, "m.exchange_z1": 1.0}, free=["B20"])
    with pytest.raises(ValueError, match="unknown parameters: m.exchange_z$"):
        InFieldFit(yb, blank(), p, free=["m.exchange_z"])


@pytest.mark.parametrize("bounds, sign", [(None, 0), ((-4.0, 0.0), -1)])
def test_exchange_of_two_sublattices_is_found_from_zero(yb, bounds, sign):
    """At B_ex = 0 the sublattices are alike, their intensities are not separately defined and chi2
    has a cusp: a fit from the default must not stay there (from exactly 0 this one ends at 7.8 T),
    also if 0 is the upper bound."""
    make = {"free": ["m.exchange_x0"], "ties": OPPOSITE}
    data = blank(sites=[np.eye(3)] * 2)
    data = InFieldFit(yb, data, {**YB, **SHAPE, "m.exchange_x0": 1.5}, **make)
    data = data.simulate(noise=0.02, operators=channels(yb.ion, 1, 5))[0]
    make["bounds"] = {"m.exchange_x0": bounds} if bounds else None
    result = InFieldFit(yb, data, {**YB, **SHAPE}, **make).fit()
    found, error = result.values["m.exchange_x0"], result.errors["m.exchange_x0"]
    assert abs(abs(found) - 1.5) < 4 * error < 0.1
    assert sign == 0 or np.sign(found) == sign


def test_two_exchange_components_with_free_operators(yb):
    """Both are found, and the fit says that they are strongly correlated (the case "exchange, free
    operators" therefore frees only one, as test_recovery allows no such warning)."""
    free, truth = ["m.exchange_x0", "m.exchange_z0"], np.array([0.8, 1.5])
    make = {"free": free, "ties": OPPOSITE}
    given = {**YB, **SHAPE, **dict(zip(free, truth))}
    data = blank(sites=[np.eye(3)] * 2)
    data = InFieldFit(yb, data, given, **make).simulate(noise=0.02,
                                                        operators=channels(yb.ion, 1, 5))[0]
    result = InFieldFit(yb, data, {**YB, **SHAPE}, **make).fit()
    found = np.array([result.values[n] for n in free])
    errors = np.array([result.errors[n] for n in free])
    assert np.all(np.abs(np.abs(found) - truth) < 4 * errors) and found[0] * found[1] > 0
    assert any("strongly correlated" in w for w in result.warnings)


def test_exchange_fields_that_a_free_operator_cannot_tell_apart(yb):
    """Either sign for two opposite sublattices; and for B along the fourfold axis of a D2d site,
    the images under the site symmetry of an exchange field perpendicular to it."""
    def chi2(fit, x, y):
        r = fit.residual({"m.exchange_x0": x, "m.exchange_y0": y})
        return r @ r

    given = {**YB, **SHAPE, "m.exchange_x0": 1.0, "m.exchange_y0": 0.4}
    free, operators = ["m.exchange_x0", "m.exchange_y0"], channels(yb.ion, 1, 5)
    opposite = {f"m.exchange_{a}1": {f"m.exchange_{a}0": -1} for a in "xy"}
    cases = [({"sites": [np.eye(3)] * 2}, opposite, [(-1.0, -0.4)]),
             ({"direction": (0.0, 0.0)}, None, [(-1.0, -0.4), (-1.0, 0.4), (0.4, 1.0)])]
    for options, ties, images in cases:
        data = InFieldFit(yb, blank(**options), given, free=free, ties=ties)
        data = data.simulate(noise=0.02, operators=operators)[0]
        fit = InFieldFit(yb, data, given, free=free, ties=ties)
        best = chi2(fit, 1.0, 0.4)
        assert best < 1.2 * data.intensity.size < 10 * best < chi2(fit, 0.0, 0.0)
        for image in images:
            assert chi2(fit, *image) == pytest.approx(best, rel=1e-6), image


# -------------------------------------------------------------- selection rules

#: crystal-field groups for the rules: E irreps and three-fold levels in C3v, D3, Td and O.
RULE_GROUPS = ["Cs", "C2v", "D2d", "S4", "C3v", "D3", "Td"]
AXES = np.eye(3)


def site(group, ion="Yb3+", seed=3):
    """Hamiltonian, random parameters allowed by the group, and the levels of two multiplets."""
    basis, pair = (("full", ("2F7/2", "2F5/2")) if ion == "Yb3+"
                   else ("term", ("3H4", "3H5")))
    h = Hamiltonian(Ion(ion, basis=basis), group)
    rng = np.random.default_rng(seed)
    p = {"zeta": 2900.0 if ion == "Yb3+" else 750.0}
    p |= {n: float(rng.uniform(-400, 400)) for n in h.group.free_parameters(2 * h.ion.l)}
    scheme = h.solve(p)
    levels = [[(int(i), scheme.states_of(i), scheme.irreps[i])
               for i in scheme.multiplet(label).indices] for label in pair]
    return h, p, levels


def allowed(h, final, initial, rule, e):
    """Q of the line initial -> final (entries of ``site``) for the light vector e."""
    light = np.atleast_2d(e) / np.linalg.norm(e)
    operators = h.group.vector_operators(h.ion, final[1], initial[1], axial=rule == "magnetic")
    return infield._allowed(operators, light)


def elements(final, initial, operator):
    """conj <t|D|s> as a vector over the pairs (t, s), the d of the module."""
    return (final[1].conj().T @ operator @ initial[1]).conj().ravel()


def outside(q, d):
    """Length of the part of d that is not in the span of the orthonormal columns of q."""
    return np.linalg.norm(d - q @ (q.conj().T @ d))


def multiplicity_dimension(group, final, initial, rule, axis):
    """Dimension of the allowed space from characters alone: the multiplicities in
    Gamma_f x Gamma_i* of the irreps that the vector ``axis`` contains."""
    irreps = {i.label: i for i in group.irreps}

    def character(level):
        chi = sum(irreps[name].characters for name in level[2].split("+"))
        return chi * (level[1].shape[1] / chi[0].real)        # 2 if time reversal doubles it

    pauli = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
    rotations = np.array([[[np.trace(a @ u @ b @ u.conj().T).real / 2 for b in pauli]
                           for a in pauli] for u in group._su2])
    if rule == "electric":
        rotations = rotations * group._det[:, None, None]
    product = character(final) * character(initial).conj()
    n = 0
    for irrep in group.irreps:
        projected = irrep.dim * np.tensordot(irrep.characters.conj(), rotations @ axis, 1)
        if np.linalg.norm(projected) > 1e-6 * len(rotations):
            n += int(round(np.vdot(irrep.characters, product).real / len(rotations)))
    return n


@pytest.mark.parametrize("ion", ["Yb3+", "Pr3+"])
@pytest.mark.parametrize("group", RULE_GROUPS + ["O"])
def test_dimension_of_the_allowed_space_is_that_of_character_theory(group, ion):
    h, _, (ground, excited) = site(group, ion)
    seen = set()
    for i in ground:
        for f in excited:
            for rule in ("electric", "magnetic"):
                for axis in AXES:
                    n = allowed(h, f, i, rule, axis).shape[1]
                    assert n == multiplicity_dimension(h.group, f, i, rule, axis), (i[2], f[2])
                    seen.add(min(n, 1))
    assert 1 in seen                       # with one doublet irrep (Cs, C2v) no line is forbidden


@pytest.mark.parametrize("group", RULE_GROUPS)
def test_moments_and_induced_dipoles_obey_their_rules(group):
    """L + g_s S under "magnetic", and the crystal-field induced electric dipole of optical.py
    under "electric": both lie in the space, for real and circular light."""
    h, _, (ground, excited) = site(group)
    rng = np.random.default_rng(4)
    A = expand_intensity({n: float(rng.normal()) for n in intensity_basis(h.group)}, h.group)
    operators = {
        "magnetic": np.array([(h.ion.operator("L" + a) + G_S * h.ion.operator("S" + a)).toarray()
                              for a in "xyz"]),
        "electric": dipole_operator(h.ion, A, h.group) / np.abs(list(A.values())).max()}
    largest = {rule: 0.0 for rule in operators}
    for e in [*AXES, rng.normal(size=3), np.array([1, 1j, 0]), rng.normal(size=3) + 1j]:
        e = e / np.linalg.norm(e)
        for i in ground:
            for f in excited:
                for rule, vector in operators.items():
                    d = elements(f, i, np.tensordot(e, vector, 1))
                    assert outside(allowed(h, f, i, rule, e), d) < 1e-8
                    largest[rule] = max(largest[rule], np.linalg.norm(d))
    assert min(largest.values()) > 0.1


def test_mirror_separates_the_two_polarisations():
    """Cs: light along the mirror normal and light in the mirror plane reach orthogonal spaces,
    and the moment along x has nothing in the space of z."""
    h, _, (ground, excited) = site("Cs")
    for i in ground:
        for f in excited:
            for rule in ("electric", "magnetic"):
                z, x, y = (allowed(h, f, i, rule, AXES[a]) for a in (2, 0, 1))
                assert z.shape[1] == x.shape[1] == y.shape[1] == 2
                assert np.abs(z.conj().T @ np.hstack([x, y])).max() < 1e-10
            d = elements(f, i, (h.ion.operator("Lx") + G_S * h.ion.operator("Sx")).toarray())
            assert outside(z, d) == pytest.approx(np.linalg.norm(d), rel=1e-10)


@pytest.mark.parametrize("group, expected", [
    # (rule, light along z or in the plane): n for two doublets of the same and of different irreps.
    # D2d: E1/2 x E1/2 = A1 + A2 + E and E1/2 x E3/2 = B1 + B2 + E; polar z is B2, axial z is A2.
    ("D2d", {("electric", 2): (0, 1), ("electric", 0): (1, 1),
             ("magnetic", 2): (1, 0), ("magnetic", 0): (1, 1)}),
    # S4: the same with twice the numbers; polar z is B, axial z is A.
    ("S4", {("electric", 2): (0, 2), ("electric", 0): (2, 2),
            ("magnetic", 2): (2, 0), ("magnetic", 0): (2, 2)})])
def test_selection_rules_of_kramers_doublets(group, expected):
    h, _, (ground, excited) = site(group)
    found = set()
    for i in ground:
        for f in excited:
            found.add(i[2] == f[2])
            for (rule, axis), n in expected.items():
                for a in (axis,) if axis == 2 else (0, 1):
                    assert allowed(h, f, i, rule, AXES[a]).shape[1] == n[i[2] != f[2]]
    assert found == {True, False}


@pytest.mark.parametrize("group, ion", [("D2d", "Yb3+"), ("C3v", "Pr3+"), ("D3", "Yb3+"),
                                        ("Td", "Pr3+"), ("O", "Pr3+")])
def test_first_order_change_keeps_the_representation(group, ion):
    """Under ``_ZeroField.moved`` the states of a group of levels still transform with the same
    matrices, so the Q of the solved point stays valid: D B' = B' U exactly, for a large step."""
    h, p, (ground, excited) = site(group, ion)
    pair = ("2F7/2", "2F5/2") if ion == "Yb3+" else ("3H4", "3H5")
    line = Transition((pair[0], (1, 2)), (pair[1], (0, 1)))
    fit = InFieldFit(h, blank(transitions=line), {**p, **SHAPE}, free=["m.nu0"])
    zero = fit._ion.solve(fit.problem.values(fit._vector(None)))

    def states(z):
        return [z.manifolds[k].vectors @ z.manifolds[k].group(i)[0]
                for k, i in (line.final, line.initial)]

    for g in h.group.operations:
        u = h.group._lift(g)[0]
        D = block_diagonal([wigner_d_su2(level.J, u) for level in h.ion.levels]).toarray()
        kept = [b.conj().T @ D @ b for b in states(zero)]
        for name in h.group.free_parameters(2 * h.ion.l):
            for U, b, old in zip(kept, states(zero.moved(name, (25.0,))[0]), states(zero)):
                assert np.abs(D @ b - b @ U).max() < 1e-9
                if name != "B20":
                    assert np.abs(b - old).max() > 1e-6                              # it moved


# ---------------------------------------------------- rules inside the fit

def induced(h, e, seed=8):
    """The electric dipole along e for random intensity parameters allowed at the site."""
    rng = np.random.default_rng(seed)
    A = expand_intensity({n: float(rng.normal()) for n in intensity_basis(h.group)}, h.group)
    d = np.tensordot(np.asarray(e, float), dipole_operator(h.ion, A, h.group), 1)
    return d / np.abs(d).max()


def test_a_rule_keeps_the_fit_and_sharpens_it(yb):
    """A map of an allowed operator is fitted to the noise level with and without the rule; the rule
    leaves one intensity, the same chi2 within the lost freedom and smaller errors."""
    truth = {**YB, **SHAPE}
    free = {"m.nu0": 0.03, "m.gauss": 0.05, "B20": 6.0, "B44": -8.0}
    operators = [induced(yb, AXES[0])]
    ideal = InFieldFit(yb, blank(transitions=SIGMA), truth, free=list(free))
    free_data = InFieldFit(yb, blank(), truth, free=list(free)).simulate(operators=operators)[0]
    with_rule = ideal.simulate(operators=operators)[0]
    assert np.allclose(with_rule.intensity, free_data.intensity,
                       atol=1e-10 * free_data.intensity.max())     # nothing is projected away
    data = ideal.simulate(noise=0.02, operators=operators)[0]
    start = truth | {n: truth[n] + d for n, d in free.items()}
    found = {}
    for name, transition in (("free", LINE), ("rule", SIGMA)):
        fit = InFieldFit(yb, replace(data, transitions=[transition]), start, free=list(free))
        result = fit.fit()
        found[name] = result, fit.report(result)[0], fit
    (loose, loose_report, _), (tight, tight_report, fit) = found["free"], found["rule"]
    assert tight_report.n_intensities == 1 < loose_report.n_intensities
    lost = loose_report.n_intensities - tight_report.n_intensities
    assert tight.dof == loose.dof + lost
    assert -1e-3 < tight.chi2 - loose.chi2 < lost + 5 * np.sqrt(2 * lost)
    assert tight_report.gap < 1e-4
    for n in free:
        assert abs(tight.values[n] - truth[n]) < 4 * tight.errors[n], n
        assert tight.errors[n] < 1.001 * loose.errors[n], n
    assert sum(tight.errors[n] / loose.errors[n] for n in free) < 0.99 * len(free)
    zero = fit.problem.evaluate(tight.x)[1]
    W = fit._operator(zero, SIGMA, operators)
    assert np.allclose(tight_report.operators[0], W, atol=0.05 * np.trace(W).real)


def test_a_rule_and_an_exchange_field_together(yb):
    """The rule belongs to the site without exchange, which mixes the states like an applied field:
    nothing of an allowed operator is projected away, and the field of two opposite sublattices is
    found."""
    operators, free = [induced(yb, AXES[0])], ["m.exchange_z0", "m.nu0"]
    truth = {**YB, **SHAPE, "m.exchange_x0": 0.9, "m.exchange_z0": 1.5}
    make = {"free": free, "ties": OPPOSITE}
    ruled, unruled = (InFieldFit(yb, blank(transitions=t, sites=[np.eye(3)] * 2), truth, **make)
                      for t in (SIGMA, LINE))
    y = ruled.simulate(operators=operators)[0].intensity
    assert np.allclose(y, unruled.simulate(operators=operators)[0].intensity,
                       atol=1e-10 * y.max())
    data = ruled.simulate(noise=0.02, operators=operators)[0]
    fit = InFieldFit(yb, data, truth | {"m.exchange_z0": 1.1, "m.nu0": 0.05}, **make)
    result = fit.fit()
    assert fit.report(result)[0].n_intensities <= 2
    for n in free:
        assert abs(result.values[n] - truth.get(n, 0)) < 4 * result.errors[n] < 0.1, n


def test_given_operators_are_projected(yb):
    """D2d, doublets of different irreps: the dipole along z lies outside the space of x, so the
    rule leaves it out of an operator that has both; without the rule it is seen."""
    scheme = yb.solve(YB)
    ground, excited = (scheme.multiplet(label).indices for label in ("2F7/2", "2F5/2"))
    other = next(k for k, i in enumerate(excited) if scheme.irreps[i] != scheme.irreps[ground[0]])
    x, z = induced(yb, AXES[0]), induced(yb, AXES[2])
    p = {**YB, **SHAPE}
    spectra = {}
    for rule in ("electric", None):
        line = Transition(("2F7/2", 0), ("2F5/2", other), rule=rule, polarization=[[1, 0, 0]])
        fit = InFieldFit(yb, blank(transitions=line), p, free=["B20"])
        spectra[rule] = [fit.simulate(operators=[o])[0].intensity for o in (x, x + z)]
    allowed_part, both = spectra["electric"]
    assert allowed_part.max() > 0
    assert np.allclose(both, allowed_part, atol=1e-10 * allowed_part.max())
    allowed_part, both = spectra[None]
    assert np.abs(both - allowed_part).max() > 0.1 * allowed_part.max()
    with pytest.raises(ValueError, match="needs operators"):
        InFieldFit(yb, blank(transitions=SIGMA), p, free=["B20"]).simulate()


def test_refused_rules(yb):
    for kwargs, message in [({"rule": "e1"}, "rule must be"),
                            ({"rule": "electric", "intensity": "md"}, "needs intensity"),
                            ({"rule": "magnetic", "intensity": "uniform"}, "needs intensity"),
                            ({"polarization": [[0, 0, 0]]}, "non-zero"),
                            ({"polarization": [[1, 0]]}, "non-zero")]:
        with pytest.raises(ValueError, match=message):
            Transition(("2F7/2", 0), ("2F5/2", 0), **kwargs)

    def build(h, transition, p, **options):
        return InFieldFit(h, blank(transitions=transition, **options), {**p, **SHAPE},
                          free=["m.nu0"])

    for group in ("Oh", "D2h", "Ci"):                              # inversion: no electric dipole
        h, p, _ = site(group)
        line = Transition(("2F7/2", 0), ("2F5/2", 0), rule="electric")
        with pytest.raises(ValueError, match="forbidden by " + group):
            build(h, line, p)
    for group in (None, "C1"):                                     # a rule without any effect
        with pytest.raises(ValueError, match="without a site group"):
            build(Hamiltonian(yb.ion, group), SIGMA, YB)
        build(Hamiltonian(yb.ion, group), LINE, YB)
    scheme = yb.solve(YB)
    ground, excited = (scheme.multiplet(label).indices for label in ("2F7/2", "2F5/2"))
    same = next(k for k, i in enumerate(excited) if scheme.irreps[i] == scheme.irreps[ground[0]])
    pi = Transition(("2F7/2", 0), ("2F5/2", same), rule="electric", polarization=[[0, 0, 1]])
    with pytest.raises(ValueError, match="forbidden by D2d .* at the start values"):
        build(yb, pi, YB)

    quarter = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])          # about z: x becomes y
    line = replace(pi, polarization=[[1, 0, 0]])
    shared = {"sites": [np.eye(3), quarter], "shared_operator": True}
    with pytest.raises(ValueError, match="same operators"):
        build(yb, line, YB, **shared)
    build(yb, line, YB, sites=[np.eye(3), quarter]).residual()       # own operators: accepted
    build(yb, replace(pi, polarization=None), YB, **shared).residual()      # x, y and z together


def test_a_site_that_the_rule_forbids_is_dark(yb):
    """Light along z for one site and in the plane for its image: only the second contributes."""
    scheme = yb.solve(YB)
    ground, excited = (scheme.multiplet(label).indices for label in ("2F7/2", "2F5/2"))
    same = next(k for k, i in enumerate(excited) if scheme.irreps[i] == scheme.irreps[ground[0]])
    line = Transition(("2F7/2", 0), ("2F5/2", same), rule="electric", polarization=[[0, 0, 1]])
    turn = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])            # about x: z becomes y
    p = {**YB, **SHAPE, "m.nu0": 0.3}
    operators = [induced(yb, AXES[1])]
    spectra = {}
    for name, sites in (("both", [np.eye(3), turn]), ("second", [turn])):
        fit = InFieldFit(yb, blank(transitions=line, sites=sites), p, free=["B20"])
        spectra[name] = fit.simulate(operators=operators)[0]
    assert spectra["both"].intensity.max() > 0
    assert np.allclose(spectra["both"].intensity, spectra["second"].intensity,
                       atol=1e-12 * spectra["both"].intensity.max())
    fit = InFieldFit(yb, blank(transitions=line, sites=[np.eye(3), turn]), p, free=["B20"])
    data = fit.simulate(noise=0.02, operators=operators)[0]
    report = InFieldFit(yb, data, p, free=["B20"]).report(p)[0]
    assert np.abs(report.operators[0]).max() == 0 and np.abs(report.operators[1]).max() > 0
    assert report.n_intensities == 1 and report.gap < 1e-4


def pi_line(level, rule="electric", polarization=(0, 0, 1)):
    return Transition(("2F7/2", 0), ("2F5/2", level), rule=rule, polarization=[polarization])


@pytest.mark.parametrize("truth, level, noise", [(-160.0, 2, 0.02), (-450.0, 2, 0.02),
                                                 (-125.0, 1, 1.0)])
def test_a_level_crossing_does_not_lose_the_fit(yb, truth, level, noise):
    """z-polarised line to excited level 1: allowed at the start B20 = -20, but excited levels 1
    and 2 cross on the way to the truth, where level 1 has the irrep of the ground level."""
    free = ["B20", "B44", "m.nu0"]
    values = {**YB, **SHAPE, "B20": truth}
    data = InFieldFit(yb, blank(transitions=pi_line(level)), values, free=free).simulate(
        noise=noise, operators=[induced(yb, AXES[2])])[0]
    fit = InFieldFit(yb, replace(data, transitions=[pi_line(1)]), {**values, "B20": -20.0},
                     free=free)
    before = np.sum(fit.residual() ** 2)
    result = fit.fit()
    assert np.isfinite(result.chi2) and result.chi2 < before
    dark = not fit.report(result)[0].operators[0].any()
    assert dark == any("is forbidden" in w for w in result.warnings)
    found = profile(result, "B20")                       # refits on both sides of the crossing
    assert np.all(np.isfinite(found.chi2))


def test_a_forbidden_line_at_the_end_of_a_fit_is_reported(yb):
    """Started where the line is forbidden (start=), the fit has nothing to go on and says so."""
    values = {**YB, **SHAPE, "B20": -20.0}
    free = ["B20", "m.nu0"]
    data = InFieldFit(yb, blank(transitions=pi_line(1)), values, free=free).simulate(
        noise=0.02, operators=[induced(yb, AXES[2])])[0]
    fit = InFieldFit(yb, data, values, free=free)
    assert not [w for w in fit.fit().warnings if "forbidden" in w]
    result = fit.fit(start={"B20": -160.0})
    assert [w for w in result.warnings if "is forbidden and has no intensity" in w]
    assert np.isfinite(result.chi2) and fit.report(result)[0].n_intensities == 0


def test_shared_sites_that_differ_after_a_crossing_take_the_sum():
    """Pr3+ in D2d, (1, 0, 1) on two sites a quarter turn apart about z. Level 3 of 3H5 is a B2
    singlet at B20 = 0, reached by z alone, which both sites see alike; at B20 = 200 it is an E
    doublet, reached by x for one site and y for the other: the operator then has both."""
    h, p, _ = site("D2d", "Pr3+")
    line = Transition(("3H4", 0), ("3H5", 3), rule="electric", polarization=[[1, 0, 1]])
    quarter = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    sites = {"sites": [np.eye(3), quarter], "shared_operator": True}

    def build(B20):
        return InFieldFit(h, blank(transitions=line, **sites), {**p, **SHAPE, "B20": B20},
                          free=["B20"])

    with pytest.raises(ValueError, match="same operators"):
        build(200.0)
    fit = build(0.0)
    for B20, shape in ((0.0, (1, 1)), (200.0, (2, 2))):
        _, _, solved = fit.problem.evaluate(np.array([B20]))
        assert solved[0][1].spaces[0].shape == shape


@pytest.mark.parametrize("sign", [1, -1])
def test_rule_on_a_general_site_rotation(yb, sign):
    """Site R with light e and field along n is the unrotated site with R^T e and R^T n (det R) n:
    fields are axial vectors. R is general (R and R^T differ), proper or improper."""
    R = sign * rotation_matrix((1, 2, 3), 0.7)
    e = np.array([1.0, 0.4 + 0.3j, -0.7])
    n = np.array([0.5, -0.2, 0.8])
    p = {**YB, **SHAPE}
    spectra = []
    for sites, light, direction in (([R], e, n), ([np.eye(3)], R.T @ e, sign * R.T @ n)):
        data = blank(transitions=pi_line(0, polarization=light), sites=sites, direction=direction)
        fit = InFieldFit(yb, data, p, free=["B20"])
        spectra.append(fit.simulate(operators=channels(yb.ion, 1))[0].intensity)
    assert spectra[0].max() > 0
    assert np.allclose(spectra[0], spectra[1], atol=1e-9 * spectra[1].max())


def test_circular_light_in_emission_is_the_conjugate_amplitude(yb):
    """A photon e is absorbed with <u|e.D|l> and emitted with <l|e*.D|u>. Line strengths of both
    from optical.Transitions, in a field along z where the helicities differ. The groups are the
    whole multiplets: the field mixes their levels."""
    e = np.array([1, 1j, 0]) / np.sqrt(2)
    rng = np.random.default_rng(8)
    A = expand_intensity({n: float(rng.normal()) for n in intensity_basis(yb.group)}, yb.group)
    A = {name: value / max(map(abs, A.values())) for name, value in A.items()}
    D = dipole_operator(yb.ion, A, yb.group)
    states = Transitions(yb.solve(YB), A=A, group=yb.group).zeeman([0.0, 0.0, 4.0])
    strength = np.abs(np.tensordot(e, states.ed, 1)) ** 2       # [upper, lower]: absorption of e
    nu = yb.solve(YB).relative[4] + np.linspace(-9, 9, 181)
    E, T, gauss = states.energies, 40.0, 0.5
    lower, upper = ("2F7/2", range(4)), ("2F5/2", range(3))
    for kind, photon, initial, final in (("absorption", e, (0, 8), (8, 14)),
                                         ("emission", e.conj(), (8, 14), (0, 8))):
        manifold = E[:8] if kind == "absorption" else E[8:]
        partition = np.exp(-(manifold - manifold[0]) / (K_B * T)).sum()
        expected = sum(
            np.exp(-(E[i] - manifold[0]) / (K_B * T)) / partition
            * strength[max(i, f), min(i, f)] * voigt(nu - abs(E[f] - E[i]), gauss)
            for i in range(*initial) for f in range(*final))
        groups = (lower, upper) if kind == "absorption" else (upper, lower)
        line = Transition(*groups, rule="electric", polarization=[e])
        p = {**YB, "m.T": T, "m.gauss": gauss, "m.offset": 0.0}
        how = {"kind": kind, "absolute": True, "direction": (0, 0), "background": None}
        operator = [np.tensordot(photon, D, 1)]
        data = blank(nu, np.array([4.0]), line, **how)
        y = InFieldFit(yb, data, p, free=["B20"], r2=0).simulate(operators=operator)[0]
        assert np.abs(y.intensity[:, 0] - expected).max() < 2e-3 * expected.max(), kind
        other = replace(y, transitions=[replace(line, polarization=[e.conj()])])
        right, wrong = (InFieldFit(yb, m, p, free=["B20"], r2=0).report(p)[0].r_squared
                        for m in (y, other))
        assert right > 1 - 1e-9 and wrong < 0.5, kind


@pytest.mark.parametrize("group, ion, rule", [
    ("C3v", "Pr3+", "electric"), ("C3v", "Pr3+", "magnetic"), ("Td", "Pr3+", "magnetic"),
    ("D3", "Yb3+", "electric")])
def test_gradient_with_a_rule_and_degenerate_levels(group, ion, rule):
    """J^T r against differences of chi2 with free crystal-field parameters, k_par and two sites;
    both levels are degenerate (E doublets, T triplets)."""
    h, p, multiplets = site(group, ion)
    (low, i), (high, f) = [next((k, level) for k, level in enumerate(levels)
                                if level[1].shape[1] > 1) for levels in multiplets]
    pair = ("2F7/2", "2F5/2") if ion == "Yb3+" else ("3H4", "3H5")
    line = Transition((pair[0], low), (pair[1], high), rule=rule)
    assert allowed(h, f, i, rule, AXES).shape[1] >= 1
    names = [*h.group.free_parameters(6)[:2], "k_par", "m.nu0"]
    p = {**p, **SHAPE, "m.gauss": 2.0, "m.T": 300.0, "k_par": 1.0}
    data = blank(np.linspace(-20, 20, 201), np.array([0.0, 2.0, 5.0]), line,
                 sites=[np.eye(3), TWO_FOLD])
    data = InFieldFit(h, data, p, free=names).simulate(
        noise=0.02, operators=channels(h.ion, 1, 5))[0]
    start = p | {n: p[n] + d for n, d in zip(names, (1.0, -1.0, 0.02, 0.1))}
    j, k = chi2_slopes(InFieldFit(h, data, start, free=names), [2e-2, 2e-2, 2e-4, 2e-3])
    assert j == pytest.approx(k, rel=5e-3, abs=1e-3 * np.abs(k).max())


def test_a_fit_of_a_quadrupolar_isotope_does_not_flood_the_log(yb, caplog):
    """173Yb has a quadrupole moment; a fit that evaluates the model many times stays quiet."""
    data = blank(field=FIELDS[:3])
    params = {**YB, **SHAPE}
    with caplog.at_level(logging.WARNING, "starkfield"):
        fit = InFieldFit(yb, data, params, free=["B20"], isotopes=["173Yb"])
        for _ in range(3):
            fit.simulate(operators=channels(yb.ion, 1))
    assert not [r for r in caplog.records if "quadrupole" in r.getMessage()]


@pytest.mark.parametrize("nucleus, extra, free, said", [
    ("173Yb", {}, [], 1), ("171Yb", {}, [], 0),                              # I = 5/2, 1/2
    ("173Yb", {"173Yb.Pzz": 0.0}, [], 0), ("173Yb", {}, ["173Yb.Pzz"], 0)])
def test_fit_says_that_the_lattice_quadrupole_is_missing(yb, nucleus, extra, free, said):
    params = {**YB, **SHAPE, **extra}
    data = InFieldFit(yb, blank(field=FIELDS[:3]), params, free=["B20"], isotopes=[nucleus]
                      ).simulate(noise=0.01, operators=channels(yb.ion, 1))
    result = InFieldFit(yb, data, params, free=["B20", *free], isotopes=[nucleus]).fit("lm")
    found = [w for w in result.warnings if "lattice part is missing" in w]
    assert len(found) == said
    assert all(nucleus in w and "Pzz" in w for w in found)
