"""Magnetism against closed forms: Lande, Brillouin, Curie, Van Vleck = finite field."""
import numpy as np
import pytest
from scipy.integrate import lebedev_rule

from starkfield import Hamiltonian, Ion, free_ion
from starkfield.constants import G_S, K_B, K_B_SI, MU_B, MU_B_SI, N_A
from starkfield.freeion import crystal_field
from starkfield.magnetism import (entropy, heat_capacity, inverse_susceptibility, magnetization,
                                  powder_magnetization, sphere_quadrature, susceptibility,
                                  zeeman_levels, zeeman_operators)

GAS = N_A * K_B_SI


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
    assert si == pytest.approx(chi * 4e-6 * np.pi)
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
    assert heat_capacity(levels, T) == pytest.approx(GAS * x**2 * np.exp(x) / (1 + np.exp(x)) ** 2)
    assert isinstance(heat_capacity(levels, 3.0), float)


def test_heat_capacity_is_t_ds_dt(low_symmetry):
    h, params = low_symmetry
    scheme = h.solve(params)
    T, d = 25.0, 1e-3
    numeric = T * (entropy(scheme, T + d) - entropy(scheme, T - d)) / (2 * d)
    assert heat_capacity(scheme, T) == pytest.approx(numeric, rel=1e-6)


def test_g_s_is_the_package_value():
    """A lone s-like check of the sign and size of the moment: 2P3/2 of p^1 has g_J = (2+g_s)/3."""
    ion = Ion.shell(1, 1, basis="multiplet", multiplet="2P3/2")
    m = magnetization(Hamiltonian(ion), {}, 0.0, [0, 0, 1.0])
    assert m[2] == pytest.approx(1.5 * (2 + G_S) / 3)
