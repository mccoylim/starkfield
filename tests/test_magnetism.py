"""Magnetism against closed forms: Lande, Brillouin, Curie, Van Vleck = finite field."""
import tracemalloc

import numpy as np
import pytest
from scipy.integrate import lebedev_rule

from starkfield import Hamiltonian, Ion, free_ion, magnetism
from starkfield.constants import G_S, K_B, K_B_SI, MU_B, MU_B_SI, N_A
from starkfield.field import rotate
from starkfield.freeion import crystal_field
from starkfield.magnetism import (entropy, g_tensor, heat_capacity, inverse_susceptibility,
                                  magnetization, partition_function, powder_magnetization,
                                  sphere_quadrature, susceptibility, zeeman_levels,
                                  zeeman_operators)

GAS = N_A * K_B_SI
EMU_PER_MU_B = N_A * MU_B_SI * 0.1             # emu/mol of 1 mu_B/T per ion


def brillouin(j, x):
    a, b = (2 * j + 1) / (2 * j), 1 / (2 * j)
    return a / np.tanh(a * x) - b / np.tanh(b * x)


@pytest.fixture(scope="module")
def free():
    """Er3+ 4I15/2 without crystal field."""
    return Hamiltonian(Ion("Er3+", basis="multiplet"))


@pytest.fixture(scope="module")
def low_symmetry():
    """Er3+ 4I15/2 in a triclinic field."""
    params = {"B20": 200.0, "B21": 80.0, "B22i": -60.0, "B40": -300.0, "B43": 120.0,
              "B44": -250.0, "B62": 90.0, "B65i": -40.0}
    return Hamiltonian(Ion("Er3+", basis="multiplet")), params


# ---------------------------------------------------------------- Zeeman

def test_multiplet_moment_is_g_j():
    ion = Ion("Er3+", basis="multiplet")
    for op, axis in zip(zeeman_operators(ion), "xyz"):
        assert np.abs((op - ion.lande_g() * ion.operator("J" + axis)).toarray()).max() < 1e-12


@pytest.mark.parametrize("name", ["Er3+", "Sm3+"])
def test_free_ion_slopes_in_intermediate_coupling(name):
    """Without a crystal field the ground multiplet splits as g M mu_B B with
    g = sum_alpha |c_alpha|^2 g_J(alpha), c the free-ion eigenvector: L + g_s S is diagonal
    in S L. Mixing with other J shifts +M and -M equally, so E(M) - E(-M) is linear in B."""
    ion = Ion(name)
    params = free_ion(name)
    j = ion.ground.J
    pick = [lev.index for lev in ion.levels]
    matrix = sum(v * ion.configuration.scalar(n)[np.ix_(pick, pick)] for n, v in params.items())
    members = [i for i, lev in enumerate(ion.levels) if lev.J == j]
    c = np.linalg.eigh(matrix[np.ix_(members, members)])[1][:, 0]
    g = sum(c_a**2 * ion.lande_g(ion.levels[i]) for i, c_a in zip(members, c))
    assert g != pytest.approx(ion.lande_g(), abs=1e-4)
    field = 0.1
    e = Hamiltonian(ion).energies(params, B=[0, 0, field])[:round(2 * j) + 1]
    odd = (e - e[::-1]) / (2 * MU_B * field)
    assert odd == pytest.approx(g * (np.arange(len(e)) - j), rel=1e-6)


def test_tracking_through_zero_field(free):
    """Free-ion lines are straight and cross at B = 0: tracked states follow them."""
    ion = free.ion
    fields = np.outer(np.linspace(-2, 2, 9), [0.6, 0.0, 0.8])
    path = zeeman_levels(free, {}, fields, vectors=True)
    slope = (path.energies[-1] - path.energies[0]) / 4
    line = path.energies[0] + np.outer(np.linspace(0, 4, 9), slope)
    assert np.abs(path.energies - line).max() < 1e-10
    assert np.sort(slope) == pytest.approx(ion.lande_g() * MU_B * ion.M, abs=1e-12)
    overlap = np.abs(np.einsum("fij,fij->fj", path.vectors[:-1].conj(), path.vectors[1:]))
    assert overlap.min() == pytest.approx(1, abs=1e-10)
    start = zeeman_levels(free, {}, fields[4:], n_states=16)
    assert np.abs(start.energies[-1] - start.energies[1] * 4).max() < 1e-10


def test_tracking_a_path_from_zero_with_a_crystal_field(low_symmetry):
    h, params = low_symmetry
    fields = np.outer(np.linspace(0, 6, 61), [0, 0, 1.0])
    path = zeeman_levels(h, params, fields, n_states=4)
    assert path.energies.shape == (61, 4)
    assert path.energies[0] == pytest.approx(h.solve(params).states[:4])
    for f in (10, 60):
        assert np.sort(h.eigenstates(params, fields[f])[0])[:4] == pytest.approx(
            np.sort(path.energies[f]), abs=1e-9)
    assert np.abs(np.diff(path.energies, 2, axis=0)).max() < 0.02      # no jumps


# ---------------------------------------------------------------- magnetisation

def test_brillouin_function(free):
    ion = free.ion
    j, g = 7.5, ion.lande_g()
    for T, b in ((2.0, 1.0), (10.0, 5.0), (300.0, 30.0)):
        expected = g * j * brillouin(j, g * j * MU_B * b / (K_B * T))
        direction = np.array([1.0, 2.0, -2.0]) / 3
        assert magnetization(free, {}, T, b * direction) == pytest.approx(expected * direction)
        assert powder_magnetization(free, {}, T, b, n=4) == pytest.approx(expected)
    assert magnetization(free, {}, 0.0, [0, 0, 1.0]) == pytest.approx([0, 0, g * j])
    out = magnetization(free, {}, [2.0, 20.0], [[0, 0, 1.0], [0, 0, 2.0], [1.0, 0, 0]])
    assert out.shape == (2, 3, 3)


def test_kramers_doublet_at_zero_temperature(low_symmetry):
    """M along the field is g(n)/2 + a B, with a = 2 mu_B sum_k |<0|Z|k>|^2/(E_k - E_0) from the
    excited levels (Van Vleck), averaged over the two states of the doublet."""
    h, params = low_symmetry
    n = np.array([0.0, 0.6, 0.8])
    half_g = h.solve(params).g_tensor(0).along(n) / 2
    e, v = h.eigenstates(params)
    z = sum(c * (v.conj().T @ (op @ v)) for c, op in zip(n, zeeman_operators(h.ion)))
    slope = 2 * MU_B * (np.abs(z[:2, 2:]) ** 2 / (e[2:] - e[0])).sum() / 2
    for b in (1e-4, 1e-3):
        m = magnetization(h, params, 0.0, b * n) @ n
        assert m == pytest.approx(half_g + slope * b, rel=1e-6)
        assert (m - half_g) / b == pytest.approx(slope, rel=1e-3)


def test_full_and_term_basis_field_moment():
    """The bases are nested limits: large F^k removes the mixing of terms (full -> term), a large
    zeta the mixing of J (term -> multiplet), both with errors that fall as 1/scale."""
    free, field = free_ion("Er3+"), crystal_field("Er3+")

    def moment(basis, scaled=(), scale=1):
        h = Hamiltonian(Ion("Er3+", basis=basis), "C2v")
        params = {n: v * scale if n in scaled else v for n, v in free.items()} | field
        m = magnetization(h, field if basis == "multiplet" else params, 5.0, [0, 0, 3.0])
        assert np.abs(m[:2]).max() < 1e-9
        return m[2]

    slater = ("F2", "F4", "F6")
    term, one = moment("term"), moment("multiplet")
    for limit, basis, names in ((term, "full", slater), (one, "term", ("zeta",))):
        near, far = (moment(basis, names, s) - limit for s in (100, 1000))
        assert far == pytest.approx(near / 10, rel=0.05)
        assert abs(far) < 1e-3 * limit
    assert moment("full") == pytest.approx(term, rel=0.1)       # Er3+ itself: 6 %


def test_sphere_quadrature():
    d, w = sphere_quadrature(4)
    x, y, z = d.T
    assert w.sum() == pytest.approx(1)
    assert w @ z**2 == pytest.approx(1 / 3) and w @ x**4 == pytest.approx(1 / 5)
    assert w @ (x * y * z) ** 2 == pytest.approx(1 / 105)
    assert w @ x**6 == pytest.approx(1 / 7)


def test_powder_accuracy(low_symmetry):
    """Default grid against a Lebedev rule of degree 41, an independent quadrature."""
    h, params = low_symmetry
    points, weights = lebedev_rule(41)
    m = magnetization(h, params, 10.0, 5.0 * points.T)
    exact = np.einsum("da,ad,d->", m, points, weights) / weights.sum()
    assert powder_magnetization(h, params, 10.0, 5.0) == pytest.approx(exact, rel=1e-5)
    assert powder_magnetization(h, params, 10.0, 5.0, n=16) == pytest.approx(exact, rel=1e-10)


# ---------------------------------------------------------------- susceptibility

def test_van_vleck_equals_finite_field(low_symmetry):
    h, params = low_symmetry
    T = [2.0, 30.0, 300.0]
    a = susceptibility(h, params, T)
    b = susceptibility(h, params, T, method="field")
    assert a.shape == (3, 3, 3) and np.allclose(a, a.transpose(0, 2, 1))
    assert np.abs(a[1] - np.diag(np.diag(a[1]))).max() > 1e-3 * np.abs(a[1]).max()
    assert np.abs(a - b).max() < 1e-6 * np.abs(a).max()


def test_van_vleck_equals_finite_field_full_basis():
    h = Hamiltonian(Ion("Nd3+"), "D2d")
    params = {**free_ion("Nd3+", "LiYF4"), **crystal_field("Nd3+", "LiYF4")}
    a = susceptibility(h, params, 20.0, k=0.97)
    b = susceptibility(h, params, 20.0, k=0.97, method="field")
    assert np.abs(a - b).max() < 1e-6 * np.abs(a).max()
    assert a[0, 0] == pytest.approx(a[1, 1])


def test_curie_value_and_units(low_symmetry):
    """chi T -> N_A mu_B^2 g_J^2 J(J+1) / 3 k_B, which in cgs is g_J^2 J(J+1) / 8 emu K/mol."""
    h, params = low_symmetry
    ion = h.ion
    mu_cgs, k_cgs = MU_B_SI * 1e3, K_B_SI * 1e7              # erg/G, erg/K
    exact = N_A * mu_cgs**2 * ion.lande_g() ** 2 * 7.5 * 8.5 / (3 * k_cgs)
    assert exact == pytest.approx(ion.lande_g() ** 2 * 7.5 * 8.5 / 8, rel=5e-4)
    chi = susceptibility(h, params, 1e5)
    assert np.trace(chi) / 3 * 1e5 == pytest.approx(exact, rel=1e-4)
    si = susceptibility(h, params, 1e5, units="si")
    assert si == pytest.approx(chi * 4e-6 * np.pi, rel=1e-12, abs=0)
    assert inverse_susceptibility(h, params, 1e5) == pytest.approx(3 / np.trace(chi))
    assert inverse_susceptibility(h, params, 1e5, [0, 0, 2.0]) == pytest.approx(1 / chi[2, 2])


def test_molecular_field(low_symmetry, free):
    """Curie-Weiss: 1/chi = T/C - lambda' for the free ion; and Van Vleck = self-consistent."""
    lam = -0.3                                               # T per mu_B
    per_mu_b = 1e6 / (4 * np.pi) * N_A * MU_B_SI * 4e-7 * np.pi     # emu/mol per mu_B/T
    T = np.array([20.0, 100.0])
    bare = inverse_susceptibility(free, {}, T)
    assert inverse_susceptibility(free, {}, T, molecular_field=lam) == pytest.approx(
        bare - lam / per_mu_b, rel=1e-6)
    h, params = low_symmetry
    a = susceptibility(h, params, 10.0, molecular_field=lam)
    b = susceptibility(h, params, 10.0, molecular_field=lam, method="field", step=1e-3)
    assert np.abs(a - b).max() < 1e-6 * np.abs(a).max()
    m = magnetization(h, params, 4.0, [0, 0, 3.0], molecular_field=lam)
    assert magnetization(h, params, 4.0, np.array([0, 0, 3.0]) + lam * m) == pytest.approx(m)


def test_differential_susceptibility_of_a_free_multiplet(free):
    """Along B it is dM/dB with M the Brillouin function; across B it is M/B."""
    j, g = 7.5, free.ion.lande_g()
    slope = g * j * MU_B / K_B
    n = np.array([1.0, 2.0, -2.0]) / 3
    for T, b in ((2.0, 1.0), (10.0, 5.0), (3.0, 20.0)):
        x, dx = slope * b / T, 1e-5
        along = (brillouin(j, x + dx) - brillouin(j, x - dx)) / (2 * dx) * g * j * slope / T
        across = g * j * brillouin(j, x) / b
        expected = across * np.eye(3) + (along - across) * np.outer(n, n)
        chi = susceptibility(free, {}, T, B=b * n) / EMU_PER_MU_B
        np.testing.assert_allclose(chi, expected, atol=1e-8 * across)


@pytest.mark.parametrize("coupling", [0.0, -0.3, 0.02])
def test_differential_susceptibility_is_the_slope_of_the_magnetization(low_symmetry, coupling):
    h, params = low_symmetry
    B, T, d = np.array([1.0, -3.0, 6.0]), np.array([0.8, 4.0, 40.0]), 1e-3
    chi = susceptibility(h, params, T, B=B, molecular_field=coupling)
    m = [[magnetization(h, params, T, B + s * d * e, molecular_field=coupling) for s in (1, -1)]
         for e in np.eye(3)]
    slope = np.array([(a - b) / (2 * d) for a, b in m]).transpose(1, 2, 0) * EMU_PER_MU_B
    assert np.abs(chi - slope).max() < 1e-6 * np.abs(chi).max()
    numeric = susceptibility(h, params, T, B=B, molecular_field=coupling, method="field", step=d)
    assert np.abs(chi - numeric).max() < 1e-6 * np.abs(chi).max()
    zero = susceptibility(h, params, T, molecular_field=coupling)
    assert np.abs(chi - zero).max() > 0.05 * np.abs(zero).max()
    np.testing.assert_array_equal(susceptibility(h, params, T, B=[0, 0, 0],
                                                 molecular_field=coupling), zero)


def test_inverse_susceptibility_in_a_field(low_symmetry):
    h, params = low_symmetry
    chi = susceptibility(h, params, 5.0, B=[0, 0, 4.0])
    assert inverse_susceptibility(h, params, 5.0, [0, 0, 1], B=[0, 0, 4.0]) == pytest.approx(
        1 / chi[2, 2])
    with pytest.raises(ValueError, match="powder"):
        inverse_susceptibility(h, params, 5.0, B=[0, 0, 4.0])
    with pytest.raises(ValueError, match="B must be a 3-vector"):
        susceptibility(h, params, 5.0, B=4.0)


# ---------------------------------------------------------------- heat capacity and entropy

def test_entropy_limits(low_symmetry):
    h, params = low_symmetry
    scheme = h.solve(params)
    assert entropy(scheme, 1e6) == pytest.approx(GAS * np.log(16), rel=1e-6)
    assert entropy(scheme, 0.05) == pytest.approx(GAS * np.log(2), rel=1e-6)


def test_schottky_two_levels():
    gap = 10.0                                               # cm^-1, two doublets
    levels = np.array([0.0, 0.0, gap, gap])
    T = np.array([3.0, 8.0, 40.0])
    x = gap / (K_B * T)
    exact = GAS * x**2 * np.exp(x) / (1 + np.exp(x)) ** 2
    assert heat_capacity(levels, T, degeneracy=1) == pytest.approx(exact)
    assert heat_capacity([0.0, gap], T, degeneracy=[2, 2]) == pytest.approx(exact)
    assert isinstance(heat_capacity(levels, 3.0, degeneracy=1), float)


def test_heat_capacity_is_t_ds_dt(low_symmetry):
    h, params = low_symmetry
    scheme = h.solve(params)
    T, d = 25.0, 1e-3
    numeric = T * (entropy(scheme, T + d) - entropy(scheme, T - d)) / (2 * d)
    assert heat_capacity(scheme, T) == pytest.approx(numeric, rel=1e-6)


def test_partition_function_two_levels():
    gap = 10.0                                  # cm^-1, a doublet below a quartet
    T = np.array([0.0, 3.0, 8.0, 40.0])
    exact = [2.0, *(2 + 4 * np.exp(-gap / (K_B * t)) for t in T[1:])]
    assert partition_function([0.0, gap], T, degeneracy=[2, 4]) == pytest.approx(exact)
    # the energies count from the ground level, whatever zero the input has
    assert partition_function([200.0, 200.0 + gap], T, degeneracy=[2, 4]) == pytest.approx(exact)
    assert partition_function([gap, 0.0], T, degeneracy=[4, 2]) == pytest.approx(exact)
    assert partition_function([0.0, gap], 1e9, degeneracy=[2, 4]) == pytest.approx(6, rel=1e-7)
    assert isinstance(partition_function([0.0, gap], 3.0, degeneracy=1), float)


def test_entropy_is_r_times_ln_z_plus_mean_energy(low_symmetry):
    h, params = low_symmetry
    scheme = h.solve(params)
    e = scheme.states - scheme.states.min()
    for T in (2.0, 25.0, 300.0):
        weights = np.exp(-e / (K_B * T))
        mean = e @ weights / weights.sum()
        z = partition_function(scheme, T)
        assert entropy(scheme, T) == pytest.approx(GAS * (np.log(z) + mean / (K_B * T)))


def test_g_s_is_the_package_value():
    """A lone s-like check of the sign and size of the moment: 2P3/2 of p^1 has g_J = (2+g_s)/3."""
    ion = Ion.shell(1, 1, basis="multiplet", multiplet="2P3/2")
    m = magnetization(Hamiltonian(ion), {}, 0.0, [0, 0, 1.0])
    assert m[2] == pytest.approx(1.5 * (2 + G_S) / 3)


def test_zero_temperature_limits_and_weights():
    """Cubic Yb3+: S(0) = R ln(g_0), C(0) = 0, S(inf) = R ln 8 only with the degeneracies."""
    h = Hamiltonian(Ion("Yb3+", basis="multiplet"), "Oh")
    params = {"B40": -400.0}
    scheme = h.solve(params)
    T = np.array([0.0, 1e-3, 1e7])
    assert entropy(scheme, T) == pytest.approx(
        GAS * np.log([scheme.degeneracy[0], scheme.degeneracy[0], 8]))
    assert heat_capacity(scheme, T) == pytest.approx([0, 0, 0], abs=1e-6)
    assert entropy(scheme, 0.0) == pytest.approx(GAS * np.log(scheme.degeneracy[0]))
    levels = h.energies(params)
    for f in (entropy, heat_capacity):
        assert f(levels, 90.0, degeneracy=scheme.degeneracy) == pytest.approx(f(scheme, 90.0))
        with pytest.raises(ValueError, match="degeneracy"):
            f(levels, 90.0)
        with pytest.raises(ValueError, match="own"):
            f(scheme, 90.0, degeneracy=1)
        for bad in (-1.0, np.nan):
            with pytest.raises(ValueError, match="T must"):
                f(scheme, bad)


# ---------------------------------------------------------------- small splittings, low temperature

def test_van_vleck_of_a_tunnel_splitting():
    """B44 splits |+-2> of 3H4 by 4.7e-7 cm^-1. The two states alone give
    dm_z/dB_z = 2 mu_B (g/2)^2 tanh(gap/2kT)/gap: Curie at high T, constant at low T."""
    h = Hamiltonian(Ion("Pr3+", basis="multiplet"), "D4")
    params = {"B20": 500.0, "B44": 0.1}
    scheme = h.solve(params)
    gap = scheme.relative[1]
    assert 4e-7 < gap < 5e-7
    half_g = scheme.g_tensor(0, 1).along([0, 0, 1]) / 2
    molar = 1e6 / (4 * np.pi) * N_A * MU_B_SI * 4e-7 * np.pi
    T = np.array([1e-8, 1e-7, 1e-6, 1e-4])
    exact = molar * 2 * MU_B * half_g**2 * np.tanh(gap / (2 * K_B * T)) / gap
    assert susceptibility(h, params, T)[:, 2, 2] == pytest.approx(exact, rel=1e-6)
    numeric = susceptibility(h, params, 1e-7, method="field", step=1e-9)[2, 2]
    assert susceptibility(h, params, 1e-7)[2, 2] == pytest.approx(numeric, rel=1e-4)


def test_van_vleck_scales():
    """chi(s H, s T) = chi(H, T)/s: no energy is special, down to s = 1e-9."""
    h = Hamiltonian(Ion("Er3+", basis="multiplet"))
    params = {"B20": 200.0, "B22": -60.0, "B43": 120.0}
    chi = susceptibility(h, params, 20.0)
    for s in (1e-3, 1e-7, 1e-9):
        small = susceptibility(h, {n: s * v for n, v in params.items()}, s * 20.0)
        assert np.abs(small * s - chi).max() < 1e-10 * np.abs(chi).max()


@pytest.mark.parametrize("b", [1e-3, 1e-6, 1e-7, 1e-9])
def test_saturation_in_a_small_field(b):
    """At T = 0 the moment of a Kramers doublet along z is g_z/2, however small the field."""
    h = Hamiltonian(Ion("Yb3+", basis="multiplet"), "D2d")
    params = {"B20": 300.0, "B40": -400.0}
    half_g = h.solve(params).g_tensor(0).along([0, 0, 1]) / 2
    # the Van Vleck slope adds less than 0.02 mu_B/T
    assert magnetization(h, params, 0.0, [0, 0, b])[2] == pytest.approx(half_g, abs=0.02 * b + 1e-6)


def test_tracked_states_are_eigenstates():
    """2P3/2 of p^1, from 1 T along z to 1e-7 T along x, where the splitting is 6e-8 cm^-1."""
    ion = Ion.shell(1, 1, basis="multiplet", multiplet="2P3/2")
    fields = np.array([[0, 0, 1.0], [1e-7, 0, 0], [0, 1e-7, 0]])
    path = zeeman_levels(Hamiltonian(ion), {}, fields, vectors=True)
    for field, e, v in zip(fields, path.energies, path.vectors):
        matrix = sum(MU_B * b * op for b, op in zip(field, zeeman_operators(ion)))
        assert np.linalg.norm(matrix @ v - v * e) < 1e-12 * np.linalg.norm(e)
        assert np.abs(v.conj().T @ v - np.eye(4)).max() < 1e-12


@pytest.mark.parametrize("truncate", [None, 20000.0])
@pytest.mark.parametrize("direction", [[0, 0, 1.0], [0.6, 0.48, 0.64]])
def test_paths_hold_the_levels_of_every_field(truncate, direction):
    """The invariant blocks of a path against a new diagonalisation at each field."""
    ion = Ion("Pr3+")
    params = {**free_ion("Pr3+"), "B20": 300.0, "B44": -500.0, "B64i": 200.0}
    h = Hamiltonian(ion, "C4", truncate=truncate)
    fields = np.outer([0.0, 0.5, 8.0, 30.0], direction)
    path = zeeman_levels(h, params, fields, k=0.9, vectors=True)
    for field, e, v in zip(fields, path.energies, path.vectors):
        assert np.sort(e) == pytest.approx(h.eigenstates(params, field, 0.9)[0], abs=1e-8)
        projected = v.conj().T @ h.matrix(params, field, k=0.9) @ v
        assert np.abs(projected - np.diag(e)).max() < 1e-7
    few = zeeman_levels(h, params, fields, k=0.9, vectors=True, n_states=5)
    assert few.energies == pytest.approx(path.energies[:, :5], abs=1e-9)
    overlap = np.einsum("fij,fij->fj", few.vectors.conj(), path.vectors[:, :, :5])
    assert np.abs(overlap) == pytest.approx(np.ones((4, 5)))


def test_a_path_stores_only_the_states_asked_for():
    ion = Ion("Nd3+")
    h, params = Hamiltonian(ion), {**free_ion("Nd3+"), "B20": 300.0, "B44": -500.0}
    fields = np.outer(np.linspace(1, 2, 30), [0, 0, 1.0])
    zeeman_levels(h, params, fields[:2])                             # fill the caches
    tracemalloc.start()
    zeeman_levels(h, params, fields, vectors=True, n_states=4)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 0.5 * len(fields) * ion.dim**2 * 8                  # all vectors, real


def test_sign_of_the_moment_matrices():
    """mu = -mu_B (L + g_s S): the state |J, M> has mu_z/mu_B = -g_J M."""
    ion = Ion("Yb3+", basis="multiplet")
    scheme = Hamiltonian(ion, "D2d").solve({"B20": -100.0})
    v = scheme.states_of(0)
    jz = (v.conj().T @ (ion.operator("Jz") @ v)).real
    assert np.sort(np.diag(jz)) == pytest.approx([-3.5, 3.5])
    assert scheme.g_tensor(0).matrices[2] == pytest.approx(-ion.lande_g() * jz, abs=1e-10)
    pauli = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    assert g_tensor(pauli).matrices == pytest.approx(-pauli)
    # and it lowers the energy: M is along B
    assert magnetization(Hamiltonian(ion), {}, 1.0, [0, 0, 1.0])[2] > 0


def test_bad_fields_and_temperatures(low_symmetry):
    h, params = low_symmetry
    with pytest.raises(ValueError, match="3-vector"):
        zeeman_levels(h, params, [[0, 0, 1.0], [0, np.nan, 0]])
    with pytest.raises(ValueError, match="3-vector"):
        magnetization(h, params, 1.0, [0, 0, np.inf])
    for bad in (np.nan, -1.0, np.inf):
        with pytest.raises(ValueError, match="T must"):
            magnetization(h, params, bad, [0, 0, 1.0])
        with pytest.raises(ValueError, match="T must"):
            susceptibility(h, params, bad)
    with pytest.raises(ValueError, match="direction"):
        inverse_susceptibility(h, params, 5.0, [0, 0, 0])


def brute_powder(h, params, T, B, n_theta=300, n_phi=192):
    """Powder M from H = H_CF + mu_B B.(L + g_s S) on a product grid about the crystal z axis."""
    scheme = h.solve(params)
    H0 = (scheme.vectors * scheme.states) @ scheme.vectors.conj().T
    Z = np.array([op.toarray() for op in zeeman_operators(h.ion)])
    x, w = np.polynomial.legendre.leggauss(n_theta)
    x, w = (x + 1) / 2, w / 2
    phi = 2 * np.pi * np.arange(n_phi) / n_phi
    out = 0.0
    for p in phi:
        n = np.stack([np.sqrt(1 - x**2) * np.cos(p), np.sqrt(1 - x**2) * np.sin(p), x], axis=1)
        along = np.tensordot(n, Z, 1)
        e, v = np.linalg.eigh(H0 + MU_B * B * along)
        boltzmann = np.exp(-(e - e[:, :1]) / (K_B * T))
        moment = -np.einsum("fik,fij,fjk->fk", v.conj(), along, v).real
        out += w @ (np.sum(boltzmann * moment, axis=1) / boltzmann.sum(axis=1)) / n_phi
    return out


@pytest.mark.parametrize("B, T", [(7.0, 2.0), (14.0, 2.0), (1.0, 0.4), (5.0, 0.5)])
def test_powder_default_of_an_ising_doublet(B, T):
    """The moment along B has a kink where B is normal to the easy axis; the old default grid of
    8 x 8 directions about the crystal axis was off by 1 %."""
    h = Hamiltonian(Ion("Yb3+", basis="multiplet"), "D3d")
    params = {"B20": -1500.0}
    exact = brute_powder(h, params, T, B, n_phi=1)                  # an axial site: one phi
    assert powder_magnetization(h, params, T, B) == pytest.approx(exact, rel=2e-5)
    assert powder_magnetization(h, params, T, B, n=8) != pytest.approx(exact, rel=5e-3)


@pytest.mark.parametrize("ion, group, params", [
    ("Yb3+", "D3d", {"B20": 1500.0}),                                       # easy plane
    ("Yb3+", "C2v", {"B20": 300.0, "B22": -500.0, "B40": -600.0, "B44": 250.0, "B64": 80.0}),
    ("Tm3+", "D3d", {"B20": 300.0, "B40": -500.0, "B43": -200.0, "B60": -350.0}),  # Van Vleck
    ("Tb3+", "C2v", {"B20": -400.0, "B22": 30.0, "B40": -100.0, "B66": 20.0}),    # quasi-doublet
    ("Yb3+", "C1", {"B20": 200.0, "B21": 80.0, "B22i": -60.0, "B40": -30.0, "B43": 12.0})])
def test_powder_default_of_every_kind_of_anisotropy(ion, group, params):
    h = Hamiltonian(Ion(ion, basis="multiplet"), group)
    for B, T in ((7.0, 0.7), (2.0, 20.0)):
        exact = brute_powder(h, params, T, B)
        assert powder_magnetization(h, params, T, B) == pytest.approx(exact, rel=3e-5, abs=1e-8)


def test_powder_default_follows_the_axis():
    """The same crystal field turned away from z gives the same powder value."""
    h = Hamiltonian(Ion("Yb3+", basis="multiplet"), "C1")
    turned = rotate({"B20": -1500.0}, (0.7, 1.1, 0.3))
    assert powder_magnetization(h, turned, 2.0, 7.0) == pytest.approx(
        brute_powder(h, {"B20": -1500.0}, 2.0, 7.0, n_phi=1), rel=2e-5)


def test_powder_grid_sees_a_twelve_fold_variation():
    """1 + cos(12 phi) averages to 1. With points at phi = 0 the first grids, 1 and 12 steps,
    would both give 2 and agree."""
    z = np.array([0.0, 0.0, 1.0])

    def average(n_theta, n_phi):
        directions, weights = magnetism._half_sphere(z, n_theta, n_phi)
        phi = np.arctan2(directions[:, 1], directions[:, 0])
        return np.array([weights @ (1 + np.cos(12 * phi))])

    _, value, worst = magnetism._refined_grid(average, lambda values: 1e-6)
    assert worst <= 1 and value == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("group, params, equal", [
    ("D2d", {"B20": 400.0, "B40": -800.0, "B44": -900.0, "B60": -23.0, "B64": -512.0}, 8),
    ("D3d", {"B20": 300.0, "B40": -500.0, "B43": -200.0, "B60": 50.0, "B63": 90.0}, 6),
    ("S4", {"B20": 300.0, "B40": -500.0, "B44": -200.0, "B64": 90.0, "B64i": 300.0}, 4),
    ("C2v", {"B20": 300.0, "B22": -500.0, "B40": -600.0, "B44": 250.0}, 4),
    ("Cs", {"B20": 100.0, "B22": -500.0, "B22i": 300.0, "B44": 250.0}, 2),
    ("C1", {"B20": 200.0, "B21": 80.0, "B22i": -60.0, "B43": 120.0}, 1)])
def test_directions_that_the_site_makes_equal_are_merged(group, params, equal):
    """The merged grid has the same average of M.n as all directions, about z and about another
    axis, and is smaller by the number of images on a half sphere."""
    h = Hamiltonian(Ion("Yb3+", basis="multiplet"), group)

    def average(directions, weights):
        m = magnetization(h, params, 2.0, 5.0 * directions)
        return weights @ np.einsum("da,da->d", m, directions)

    for axis in ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0)):
        every = magnetism._half_sphere(np.array(axis), 3, 24)
        some = magnetism._merged_grid(h.group, axis, 3, 24)
        assert some[1].sum() == pytest.approx(1.0, abs=1e-14)
        assert average(*some) == pytest.approx(average(*every), rel=1e-12)
        if axis[2]:
            assert len(every[0]) == equal * len(some[0])


def test_a_grid_that_did_before_is_kept_only_if_it_still_does():
    calls = []

    def average(n_theta, n_phi):
        calls.append((n_theta, n_phi))
        return np.array([1.0 + error * (n_theta == 12)])

    for error, kept in ((0.0, True), (1.0, False)):
        calls.clear()
        grid, value, worst = magnetism._refined_grid(average, lambda values: 1e-3, last=(16, 24))
        assert worst <= 1 and value == pytest.approx(1.0)
        assert (grid == (16, 24) and len(calls) == 2) is kept
