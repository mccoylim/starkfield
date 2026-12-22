"""Vibronic coupling: closed forms, perturbation theory, sum rules, displacement derivatives."""
import tracemalloc
from math import exp, factorial, sqrt
from types import MappingProxyType

import numpy as np
import pytest
from scipy import sparse

from starkfield import Hamiltonian, Ion
from starkfield._rotations import rotation_matrix
from starkfield.constants import GHZ, MEV
from starkfield.environment import Environment
from starkfield.field import CrystalField, convert, rotate
from starkfield.ligand_field import point_charge_field, superposition_model
from starkfield.neutron import SIGMA_0, Neutron
from starkfield.phonon import (Mode, Phonons, VibronicModel, coupling_from_displacement,
                               read_phonopy, zero_point_amplitude)

FIELD = {"B20": 300.0, "B40": -400.0, "B44": -700.0}
LOW = {"B21": 40.0, "B22": 60.0, "B43": 90.0, "B66i": 30.0}            # couples everything


@pytest.fixture(scope="module")
def ytterbium():
    return Hamiltonian(Ion("Yb3+", basis="multiplet"), "D2d").solve(FIELD)


def level_projector(scheme, i):
    v = scheme.states_of(i)
    return v @ v.conj().T


# ---------------------------------------------------------------- closed forms

def test_displaced_oscillator(ytterbium):
    """V = g: every level moves by -g^2/E and keeps its phonon ladder."""
    g, energy = 90.0, 150.0
    model = VibronicModel(ytterbium, [(energy, g * np.eye(8))], n_quanta=20)
    ladder = np.sort((ytterbium.states[:, None] + energy * np.arange(21)).ravel()) - g**2 / energy
    assert model.energies[:40] == pytest.approx(ladder[:40], abs=1e-6)
    assert model.mean_quanta[:2, 0] == pytest.approx([(g / energy) ** 2] * 2)
    assert model.convergence(40).max() < 1e-6


def test_franck_condon_weights(ytterbium):
    """A mode displaced in the excited doublet only: Poisson-distributed phonon side bands."""
    energy, s = 130.0, 0.8
    v = energy * sqrt(s) * level_projector(ytterbium, 3)
    model = VibronicModel(ytterbium, [Mode(energy, v)], n_quanta=25)
    jump = np.zeros((8, 8))
    jump[6, 0] = 1.0                                           # from level 0 to level 3
    strength = np.abs(model.dress(jump)) ** 2
    shift = model.energies - model.energies[0]
    gap = ytterbium.relative[3] - s * energy
    ground = model.vectors[:, :2]
    assert np.abs(ground.reshape(8, 26, 2)[:, 1:]).max() < 1e-10     # no phonon in the ground level
    for n in range(7):
        line = np.abs(shift - gap - n * energy) < 1e-5
        assert strength[line][:, :2].sum() == pytest.approx(exp(-s) * s**n / factorial(n), abs=1e-9)


def test_two_modes_are_independent(ytterbium):
    a, b = (120.0, 30.0 * np.eye(8)), (210.0, 50.0 * np.eye(8))
    model = VibronicModel(ytterbium, [a, b], n_quanta=[9, 8])
    shift = -900 / 120 - 2500 / 210
    assert model.energies[0] == pytest.approx(ytterbium.energies[0] + shift, abs=1e-6)
    assert model.mean_quanta[0] == pytest.approx([(30 / 120) ** 2, (50 / 210) ** 2], abs=1e-6)
    assert model.quanta.shape == (90, 2) and model.phonon_weights.sum(axis=1) == pytest.approx(1)


def test_second_order_shift(ytterbium):
    """Weak coupling: Delta E_i = -sum_j |V_ij|^2 / (E_j + E - E_i), summed over a doublet."""
    ion, energy, scale = ytterbium.ion, 170.0, 0.05
    v = scale * Hamiltonian(ion).matrix(LOW)
    v_e = ytterbium.vectors.conj().T @ v @ ytterbium.vectors
    e = ytterbium.states
    model = VibronicModel(ytterbium, [(energy, {n: scale * x for n, x in LOW.items()})], n_quanta=2)
    expected = -np.sum(np.abs(v_e) ** 2 / (e[:, None] + energy - e[None, :]), axis=0)[:2].mean()
    assert model.energies[:2].mean() - e[0] == pytest.approx(expected, rel=1e-3)


def test_resonance_splitting():
    """A phonon at the energy of a crystal-field transition: |1; 0> and |0; 1> split by 2 |V_01|,
    less (g/E)^2/8 of it from the terms that do not conserve the number of excitations."""
    scheme = Hamiltonian(Ion("Yb3+", basis="multiplet"), "C2v").solve(
        FIELD | {"B22": 80.0}, B=(0.0, 0.0, 4.0))                    # singlets
    energy, g = scheme.relative[2], 0.1
    a, b = scheme.states_of(0)[:, 0], scheme.states_of(2)[:, 0]
    v = g * np.exp(0.7j) * np.outer(a, b.conj())
    model = VibronicModel(scheme, [(energy, v + v.conj().T)], n_quanta=3)
    pair = np.flatnonzero(np.abs(model.energies - scheme.energies[2]) < 3 * g)
    assert len(pair) == 2
    assert np.diff(model.energies[pair])[0] == pytest.approx(2 * g, rel=1e-6)
    weights = model.electronic_weights[pair][:, [0, 2]]
    assert weights == pytest.approx(np.full((2, 2), 0.5), abs=1e-3)
    assert model.mean_quanta[pair, 0] == pytest.approx([0.5, 0.5], abs=1e-3)


# ---------------------------------------------------------------- general properties

@pytest.fixture(scope="module")
def coupled(ytterbium):
    modes = [Mode(140.0, LOW, "a"), Mode(260.0, {"B20": 35.0}, "b")]
    return VibronicModel(ytterbium, modes, (3, 2))


def test_kramers_degeneracy_and_weights(coupled):
    e = coupled.energies
    assert e[::2] == pytest.approx(e[1::2], abs=1e-8)
    assert np.diff(e[::2]).min() > 1e-4
    assert coupled.electronic_weights.sum(axis=1) == pytest.approx(1)
    assert coupled.electronic_weights.shape == (96, 4)
    lines = coupled.to_table(n_levels=5).splitlines()
    assert len(lines) == 6 and "|0; 0,0>" in lines[1]


def test_neutron_sum_rule(coupled, ytterbium):
    """The coupling moves magnetic intensity between lines but keeps <M^2> of the multiplet."""
    dressed, bare = coupled.neutron(form="multiplet"), Neutron(ytterbium, form="multiplet")
    g = ytterbium.ion.lande_g()
    for T in (0, 80, 3000):
        total = dressed.transitions(T)[1].sum() / SIGMA_0
        assert total == pytest.approx(2 / 3 * g**2 * 63 / 4, rel=1e-10)
    # a line appears near the phonon energy, where the uncoupled ion has none
    energy, sigma = dressed.transitions(0)
    sideband = np.abs(energy - 140 / MEV) < 2
    assert sigma[sideband].sum() > 1e-3 * sigma.sum()
    without = VibronicModel(ytterbium, [Mode(140.0, {})], 2).neutron(form="multiplet")
    x = np.linspace(-5, 70, 300)
    assert without.spectrum(x, 5, 90, 1.0) == pytest.approx(
        bare.spectrum(x, 5, 90, 1.0), rel=1e-9, abs=1e-12)


def test_optical_sum_rule():
    """Magnetic-dipole strength between the multiplets of Yb3+ is shared, not changed."""
    scheme = Hamiltonian(Ion("Yb3+"), "D2d").solve(FIELD | {"zeta": 2900.0})
    model = VibronicModel(scheme, [(200.0, LOW)], n_quanta=2)
    t = model.transitions()
    assert t.md.shape == (3, 42, 42)
    bare = VibronicModel(scheme, [(200.0, {})], n_quanta=2).transitions()
    assert np.sum(np.abs(t.md[:, :, :]) ** 2) == pytest.approx(np.sum(np.abs(bare.md) ** 2))
    lines = t.lines("absorption", initial=slice(0, 2), final=(9000.0, 12000.0), cutoff=1e-14)
    assert len(lines) > 3                                      # 3 without the coupling
    electronic = VibronicModel(scheme, [(200.0, {})], 0).transitions()
    from starkfield.optical import Transitions
    assert np.abs(electronic.md) == pytest.approx(np.abs(Transitions(scheme).md), abs=1e-9)


def test_phonon_spectrum(ytterbium):
    """Uncoupled: |<1|a + a+|0>|^2 (n + 1) at +E and n at -E, with n of Bose at most n_quanta."""
    model = VibronicModel(ytterbium, [(100.0, {})], n_quanta=12)
    x = np.linspace(-130, 130, 5201)
    y = model.phonon_spectrum(x, T=100.0, fwhm=2.0)
    n = 1 / (np.exp(100 / (0.6950348 * 100.0)) - 1)
    step = x[1] - x[0]
    assert y[x > 50].sum() * step == pytest.approx(n + 1, rel=1e-3)
    assert y[x < -50].sum() * step == pytest.approx(n, rel=1e-3)


def test_lorentzian_width_is_a_fwhm(ytterbium):
    model = VibronicModel(ytterbium, [(100.0, {})], n_quanta=2)
    top, half = model.phonon_spectrum(np.array([100.0, 105.0]), T=1.0, fwhm=1e-3, gamma=10.0)
    assert half / top == pytest.approx(0.5, rel=1e-6)


def test_thermal_spectra_need_enough_quanta(ytterbium, caplog):
    """300 K, 100 cm^-1: the Stokes area is n + 1 = 2.63. A cut at n_quanta = N leaves the sum of
    (n + 1) p_n over n < N, with p_n the populations of the N + 1 levels."""
    x = np.linspace(0.5, 400, 8000)
    boltzmann = np.exp(-100 / (0.6950348 * 300.0))
    for quanta, warned in ((3, True), (20, False)):
        caplog.clear()
        model = VibronicModel(ytterbium, [Mode(100.0, {}, "soft"), (900.0, {})], (quanta, 1))
        area = model.phonon_spectrum(x, 300.0, 2.0).sum() * (x[1] - x[0])
        p = boltzmann ** np.arange(quanta + 1)
        assert area == pytest.approx(np.arange(quanta + 1) @ p / p.sum() / boltzmann, rel=1e-3)
        assert ("soft" in caplog.text and "n_quanta" in caplog.text) == warned
    assert area == pytest.approx(1 / (1 - boltzmann), rel=2e-3)


def test_spectrum_without_quanta(ytterbium, caplog):
    y = VibronicModel(ytterbium, [(100.0, {})], 0).phonon_spectrum(np.zeros((2, 3)), 300.0, 2.0)
    assert np.array_equal(y, np.zeros((2, 3))) and not caplog.text


def test_emax(ytterbium):
    limit = ytterbium.relative[1] + 1
    small = VibronicModel(ytterbium, [(140.0, LOW)], 3, emax=limit)
    assert small.n_states == 4 * 4
    v = ytterbium.vectors[:, :4]
    projector = v @ v.conj().T
    full = VibronicModel(ytterbium, [(140.0, projector @ Hamiltonian(ytterbium.ion).matrix(LOW)
                                      @ projector)], 3)
    assert np.isclose(full.energies[:, None], small.energies, atol=1e-8).any(axis=0).all()
    kept = small.neutron(form="multiplet").transitions(3000)[1].sum()
    assert 0 < kept < VibronicModel(ytterbium, [(140.0, LOW)], 3).neutron(
        form="multiplet").transitions(3000)[1].sum()


def test_arguments(ytterbium):
    h = Hamiltonian(ytterbium.ion, "D2d")
    same = VibronicModel(h, [(140.0, LOW)], 1, params=FIELD)
    assert same.energies == pytest.approx(VibronicModel(ytterbium, [(140.0, LOW)], 1).energies)
    for modes, n, message in [([], 1, "at least one mode"), ([(-5.0, LOW)], 1, "positive"),
                              ([(5.0, LOW)], [1, 2], "one per mode"), ([(5.0, LOW)], 900, "limit"),
                              ([(5.0, np.eye(3))], 1, "shape"),
                              ([(5.0, np.triu(np.ones((8, 8))))], 1, "Hermitian")]:
        with pytest.raises(ValueError, match=message):
            VibronicModel(ytterbium, modes, n)
    with pytest.raises(ValueError, match="params"):
        VibronicModel(h, [(5.0, LOW)])


def test_dressed_operators_with_complex_eigenvectors(ytterbium):
    """<f|O|i> against U^+ (O x 1) U and <f|a + a^+|i> against U^+ (1 x (a + a^+)) U, with U the
    eigenvectors in the product basis."""
    model = VibronicModel(ytterbium, [(140.0, LOW | {"B22i": 45.0})], n_quanta=2)
    u = model.vectors
    assert np.abs(u.imag).max() > 0.1
    rng = np.random.default_rng(3)
    o = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    ladder = np.diag(np.sqrt(np.arange(1, 3)), 1)
    expected = u.conj().T @ np.kron(o, np.eye(3)) @ u
    assert model.dress(o) == pytest.approx(expected, abs=1e-12)
    assert model.dress(np.eye(8)) == pytest.approx(np.eye(24), abs=1e-12)
    expected = u.conj().T @ np.kron(np.eye(8), ladder + ladder.T) @ u
    assert model.displacement() == pytest.approx(expected, abs=1e-12)


def test_table_computes_the_mean_quanta_once(coupled, monkeypatch):
    """One product over all states per table, not one per printed level."""
    calls, mean = [], VibronicModel.mean_quanta
    monkeypatch.setattr(VibronicModel, "mean_quanta",
                        property(lambda self: (calls.append(1), mean.fget(self))[1]))
    assert len(coupled.to_table(n_levels=5).splitlines()) == 6 and len(calls) == 1


def test_default_number_of_quanta(ytterbium):
    model = VibronicModel(ytterbium, [(140.0, LOW)])
    assert model.n_quanta == (3,) and model.n_states == 8 * 4


@pytest.mark.parametrize("make", [dict, CrystalField, lambda d: Hamiltonian(
    Ion("Yb3+", basis="multiplet")).matrix(d), lambda d: Hamiltonian(
        Ion("Yb3+", basis="multiplet")).matrix(d, csr=True)])
def test_model_keeps_its_couplings(ytterbium, make):
    """A coupling that is changed afterwards does not change the model."""
    coupling = make(dict(LOW))
    model = VibronicModel(ytterbium, [(140.0, coupling)], 2)
    before = model.matrix()
    if isinstance(coupling, dict):
        coupling["B22"] = 400.0
    elif isinstance(coupling, CrystalField):
        coupling.params["B22"] = 400.0
    else:
        coupling *= 5
    assert np.array_equal(model.matrix(), before)
    assert model.convergence(4).max() < 1.0


def test_size_is_checked_before_memory_is_used(ytterbium):
    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="2097152 vibronic states"):
            VibronicModel(ytterbium, [(100.0, {})] * 9, 3)
        assert tracemalloc.get_traced_memory()[1] < 5e6
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("arguments, message", [
    ({"emax": -1.0}, "emax"), ({"emax": np.nan}, "emax"), ({"n_quanta": np.inf}, "n_quanta"),
    ({"modes": [(100.0, np.full((8, 8), np.nan))]}, "nan or inf"),
    ({"modes": [(100.0, sparse.csr_matrix(np.diag([np.inf] * 8)))]}, "nan or inf")])
def test_nonfinite_model_arguments(ytterbium, arguments, message):
    with pytest.raises(ValueError, match=message):
        VibronicModel(ytterbium, **{"modes": [(100.0, {})], "n_quanta": 1} | arguments)


def test_nonfinite_coupling_and_amplitude():
    env = Environment([[0, 0, 2.3]], -2.0, ion="Er3+")
    with pytest.raises(ValueError, match="model returned B20 = nan"):
        coupling_from_displacement(env, [[0, 0, 0.05]], lambda e: {"B20": np.nan})
    with pytest.raises(ValueError, match="displacements contain"):
        coupling_from_displacement(env, [[0, 0, np.nan]])
    for energy, mass in ((0, 16), (-1, 16), (np.nan, 16), (100, 0), (100, np.inf)):
        with pytest.raises(ValueError, match="positive, finite"):
            zero_point_amplitude(energy, mass)


# ---------------------------------------------------------------- displacements

def test_zero_point_amplitude():
    """x^2 = hbar/(2 M omega): 2.0901 meV angstrom^2 u / (M E), from hbar^2/(2 u)."""
    assert zero_point_amplitude(100.0, 16.0) ** 2 == pytest.approx(
        2.09008 * MEV / (16.0 * 100.0), rel=1e-5)


def test_radial_and_transverse_displacement():
    """One charge at distance R: moving it outwards gives dB^k/dR = -(k + 1) B^k / R; moving it
    sideways is a rotation of the field."""
    r = 2.3
    env = Environment([[0, 0, r]], [-2.0], ion="Er3+")
    b = point_charge_field(env)
    radial = coupling_from_displacement(env, [[0, 0, 0.05]])
    assert set(radial) == {"B20", "B40", "B60"}
    for k in (2, 4, 6):
        assert radial[f"B{k}0"] == pytest.approx(-(k + 1) * b[f"B{k}0"] / r * 0.05, rel=1e-6)
    sideways = coupling_from_displacement(env, [[0.05, 0, 0]])
    angle = 1e-4
    turned = [rotate(b, rotation_matrix((0, 1, 0), s * angle)) for s in (1, -1)]
    for name in ("B21", "B41", "B61"):
        expected = (turned[0][name] - turned[1][name]) / (2 * angle) * 0.05 / r
        assert sideways[name] == pytest.approx(expected, rel=1e-6)
    assert all(n[2] == "1" for n in sideways)


def test_even_and_odd_modes_of_an_octahedron():
    """Breathing keeps Oh; the E_g mode gives B20; odd modes have no linear coupling at an inversion
    centre."""
    v = 2.3 * np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])
    env = Environment(v, -2.0, ion="Er3+")
    breathing = coupling_from_displacement(env, 0.05 * v / 2.3)
    b = point_charge_field(env)
    assert set(breathing) == {"B40", "B44", "B60", "B64"}
    assert breathing["B40"] == pytest.approx(-5 * b["B40"] / 2.3 * 0.05, rel=1e-6)
    tetragonal = coupling_from_displacement(env, v * [-0.5, -0.5, 1])
    assert "B20" in tetragonal and "B22" not in tetragonal
    assert coupling_from_displacement(env, np.tile([0.01, 0.02, 0.03], (6, 1))) == {}
    model = lambda e: superposition_model(e, {4: 50.0}, {4: 9.0}, 2.3)
    ours = coupling_from_displacement(env, 0.05 * v / 2.3, model)
    assert ours["B40"] == pytest.approx(-9 * model(env)["B40"] / 2.3 * 0.05, rel=1e-6)
    with pytest.raises(ValueError, match="one displacement per ligand"):
        coupling_from_displacement(env, [[0, 0, 1]])


def test_derivative_of_a_crystal_field():
    """``model`` may return a CrystalField in any convention that needs no ion."""
    env = Environment([[0.4, 0.1, 2.2], [1.9, -1.0, 0.3]], -2.0, ion="Er3+")
    u = [[0.01, 0.02, -0.03], [0.02, 0.0, 0.01]]
    model = lambda e: superposition_model(e, {2: 300.0, 4: 50.0}, {2: 5.0, 4: 9.0}, 2.3)
    expected = coupling_from_displacement(env, u, model)
    assert coupling_from_displacement(env, u, lambda e: CrystalField(model(e))) == expected
    other = coupling_from_displacement(env, u, lambda e: CrystalField(model(e)).to("ar"))
    assert other == pytest.approx(expected)


# ---------------------------------------------------------------- phonons of a crystal

def synthetic_phonons(q, seed=0):
    """Random but valid eigenvectors for a three-atom crystal: any unitary matrix at a general q; at
    q = -q, real ones times the phase exp(-2 pi i q.r_j) that phonopy's convention requires."""
    rng = np.random.default_rng(seed)
    lattice = np.array([[4.0, 0.3, -0.2], [0.1, 5.0, 0.4], [0.5, 0.2, 6.0]])
    positions = np.array([[0.05, 0.1, 0.0], [0.5, 0.45, 0.1], [0.4, 0.0, 0.55]])
    x = rng.normal(size=(9, 9)) + (0 if np.allclose(2 * np.asarray(q) % 1, 0) else 1j) * rng.normal(
        size=(9, 9))
    e = np.linalg.qr(x)[0].T.reshape(9, 3, 3).astype(complex)
    e = e * np.exp(-2j * np.pi * positions @ np.asarray(q))[None, :, None]
    e = e * np.exp(2j * np.pi * rng.random(9))[:, None, None]             # arbitrary phases
    energies = rng.uniform(80, 500, 9)
    return Phonons(lattice, positions, [170.0, 16.0, 35.0], q, energies[None], e[None],
                   ["Yb", "O", "Cl"])


def environment_of(phonons, axes=np.eye(3)):
    """Six ligands around atom 0: atoms 1 and 2 in several cells."""
    cells = [(1, (0, 0, 0)), (1, (-1, 0, 0)), (1, (0, -1, 0)), (2, (0, 0, 0)), (2, (0, 0, -1)),
             (2, (-1, 0, -1))]
    f = np.array([phonons.positions[j] + c - phonons.positions[0] for j, c in cells])
    vectors = f @ phonons.lattice @ np.asarray(axes).T
    return Environment(vectors, [-2, -2, -2, -1, -1, -1], ion="Yb3+"), cells


@pytest.mark.parametrize("q", [(0, 0, 0), (0.5, 0, 0.5), (0.2, 0.35, -0.1)])
def test_displacement_correlations(q):
    """Completeness of the eigenvectors fixes sum_modes E u_i u_j^T = (hbar^2/2)
    Re[(phase_i e_i/sqrt M_i - e_0/sqrt M_0)(...)^+] whatever the eigenvectors are. One wavevector
    or one pair +-q stands for every branch, so the sum is the same for both."""
    phonons = synthetic_phonons(q)
    axes = rotation_matrix((1, 2, 3), 0.8)
    env, cells = environment_of(phonons, axes)
    total = np.zeros((18, 18))
    count = 0
    for band in range(9):
        for u in phonons.displacements(env, 0, 0, band, rotation=axes):
            total += phonons.energies[0, band] * np.outer(u.ravel(), u.ravel())
            count += 1
    pair = 1 if np.allclose(2 * np.array(q) % 1, 0) else 2
    assert count == 9 * pair
    unit = zero_point_amplitude(1.0, 1.0) ** 2
    m = phonons.masses
    expected = np.zeros((6, 6))
    for i, (a, c) in enumerate(cells):
        for j, (b, d) in enumerate(cells):
            r = np.array(c) - np.array(d)                   # same atom: only the cell differs
            expected[i, j] = 1 / m[0] + (a == b) * np.cos(2 * np.pi * r @ np.array(q)) / m[a]
    assert total == pytest.approx(unit * np.kron(expected, np.eye(3)), abs=1e-9)


def spring_crystal(name, q=(0, 0, 0.5)):
    """Phonons of a polar crystal with central and transverse springs. The dynamical matrix has the
    phases exp(i q.(r_j + l - r_i)) of phonopy, so it is complex at a zone boundary and the solver
    returns arbitrary complex mixtures of degenerate modes."""
    if name == "tetragonal":
        lattice = np.diag([4.0, 4.0, 5.0])
        positions = np.array([[0, 0, 0.03], [0.5, 0.5, 0.27], [0, 0, 0.46]])
    else:
        lattice = np.array([[4.0, 0, 0], [-2.0, 2 * sqrt(3), 0], [0, 0, 5.5]])
        positions = np.array([[0, 0, 0.02], [1 / 3, 2 / 3, 0.21], [2 / 3, 1 / 3, 0.33],
                              [0, 0, 0.55]])
    masses, n = np.array([90.0, 16.0, 35.0, 28.0])[:len(positions)], len(positions)
    d = np.zeros((n, 3, n, 3), complex)
    for i, j, *cell in np.ndindex(n, n, 5, 5, 5):
        f = positions[j] + np.array(cell) - 2 - positions[i]
        r = np.linalg.norm(f @ lattice)
        if 0 < r < 4.6:
            e = f @ lattice / r
            k = 2e6 * np.exp(-r) * (1 + i + j) * (np.outer(e, e) + 0.2 * np.eye(3))
            d[i, :, i] += k / masses[i]
            d[i, :, j] -= k / sqrt(masses[i] * masses[j]) * np.exp(2j * np.pi * f @ np.array(q))
    w, v = np.linalg.eigh(d.reshape(3 * n, 3 * n))
    return Phonons(lattice, positions, masses, q, np.sqrt(w)[None], v.T.reshape(1, 3 * n, n, 3))


def neighbours_of(phonons):
    """Three cells of every other atom around atom 0: (environment, [(atom, cell)])."""
    cells = [(j, np.array(c)) for j in range(1, len(phonons.positions))
             for c in ((0, 0, 0), (0, 0, -1), (-1, 0, 0))]
    p = phonons.positions
    return Environment([(p[j] + c - p[0]) @ phonons.lattice for j, c in cells], -1.0,
                       ion="Yb3+"), cells


@pytest.mark.parametrize("name, degenerate", [("tetragonal", 6), ("trigonal", 8)])
def test_degenerate_modes_at_the_zone_boundary(name, degenerate):
    """Each degenerate level must give the correlations sum_b u_b u_b^T of its eigenspace, which no
    choice of eigenvectors changes: Re sum_b (moved_b)(moved_b)^+."""
    phonons = spring_crystal(name)
    env, cells = neighbours_of(phonons)
    energies = phonons.energies[0]
    levels = np.split(np.arange(len(energies)), np.flatnonzero(np.diff(energies) > 1e-6) + 1)
    assert sum(len(b) for b in levels if len(b) > 1) == degenerate
    for bands in levels:
        ours = expected = 0
        for b in bands:
            u, = phonons.displacements(env, 0, 0, b, rotation=np.eye(3))
            ours = ours + np.outer(u, u)
            e = phonons.eigenvectors[0, b] * zero_point_amplitude(energies[b],
                                                                  phonons.masses)[:, None]
            phase = [np.exp(2j * np.pi * phonons.q[0] @ (phonons.positions[j] + c
                                                       - phonons.positions[0])) for j, c in cells]
            w = np.array([f * e[j] - e[0] for f, (j, _) in zip(phase, cells)])
            expected = expected + np.outer(w, w.conj())
        assert np.abs(np.imag(expected)).max() < 1e-12
        assert ours == pytest.approx(np.real(expected), abs=1e-12)


def test_real_eigenvectors_are_kept():
    """Degenerate eigenvectors that are real already come back unchanged, up to a sign."""
    phonons = synthetic_phonons((0.5, 0, 0.5))
    env, _ = environment_of(phonons)
    alone = [phonons.displacements(env, 0, 0, b, rotation=np.eye(3))[0] for b in range(3)]
    amplitude = np.sqrt(phonons.energies[0, :3])
    phonons.energies[0, :3] = 200.0
    for b in range(3):
        u = phonons.displacements(env, 0, 0, b, rotation=np.eye(3))[0] * sqrt(200) / amplitude[b]
        assert u * np.sign(np.vdot(u, alone[b])) == pytest.approx(alone[b], abs=1e-12)


def test_all_bands_degenerate():
    """An Einstein crystal: any unitary matrix is a set of eigenvectors, the patterns stay real."""
    phonons = synthetic_phonons((0.2, 0.35, -0.1))
    phonons.q[:], phonons.energies[:] = 0.0, 150.0
    env, _ = environment_of(phonons)
    u = np.array([phonons.displacements(env, 0, 0, b, rotation=np.eye(3))[0] for b in range(9)])
    square = 150.0 * np.einsum("bix,biy->ixy", u, u)[0]        # ligand 0 is atom 1
    unit = zero_point_amplitude(1.0, 1.0) ** 2
    assert square == pytest.approx(unit * (1 / 170 + 1 / 16) * np.eye(3))


def test_mode_does_not_depend_on_the_frame():
    """The same crystal described in two orientations gives the same operator up to a rotation."""
    phonons = synthetic_phonons((0.2, 0.35, -0.1))
    env, _ = environment_of(phonons)
    axes = rotation_matrix((1, -2, 0.5), 1.1)
    turned, _ = environment_of(phonons, axes)
    ion = Ion("Yb3+", basis="multiplet")
    for band in (0, 5):
        ours = phonons.modes(env, 0, 0, band, rotation=np.eye(3))
        other = phonons.modes(turned, 0, 0, band, rotation=axes)
        assert [m.label for m in ours] == [f"q0 band {band} cos", f"q0 band {band} sin"]
        for a, b in zip(ours, other):
            assert a.energy == phonons.energies[0, band]
            e, f = (np.linalg.eigvalsh(m.matrix(ion).toarray()) for m in (a, b))
            assert e == pytest.approx(f, abs=1e-5 * np.abs(e).max())
            one, four = (phonons.displacements(env, 0, 0, band, rotation=np.eye(3), cells=n)
                         for n in (1, 4))
        assert four[0] == pytest.approx(one[0] / 2)


def test_default_rotation_follows_crystal():
    """An environment built by Crystal (x along a) is matched without a rotation argument."""
    from starkfield.cif import Crystal, Site
    phonons = synthetic_phonons((0, 0, 0))
    lengths = np.linalg.norm(phonons.lattice, axis=1)
    unit = phonons.lattice / lengths[:, None]
    angles = [np.degrees(np.arccos(unit[i] @ unit[j])) for i, j in ((1, 2), (0, 2), (0, 1))]
    sites = [Site(f"{s}1", s, p, np.zeros(3), oxidation=o)
             for s, p, o in zip(phonons.symbols, phonons.positions, (3, -2, -1))]
    crystal = Crystal((*lengths, *angles), sites, [(np.eye(3), np.zeros(3))])
    env = crystal.environment("Yb1", n=6).choose_axes("inertia")
    u = phonons.displacements(env, 0, 0, 4)[0]
    back = env.vectors @ phonons._rotation(env)                 # in the frame of the phonons
    moved = phonons.displacements(Environment(back, env.charges), 0, 0, 4, rotation=np.eye(3))[0]
    assert u @ phonons._rotation(env) == pytest.approx(moved)
    with pytest.raises(ValueError, match="nearest atom"):
        phonons.displacements(env, 0, 0, 4, rotation=np.eye(3))


def test_phonon_errors():
    phonons = synthetic_phonons((0, 0, 0))
    env, _ = environment_of(phonons)
    phonons.energies[0, 2] = -30.0
    with pytest.raises(ValueError, match="acoustic or unstable"):
        phonons.displacements(env, 0, 0, 2, rotation=np.eye(3))
    for cells in (0, -2, np.nan):
        with pytest.raises(ValueError, match="cells"):
            phonons.displacements(env, 0, 0, 1, rotation=np.eye(3), cells=cells)
    e = phonons.eigenvectors[0]
    real = [e[b] * np.exp(-0.5j * np.angle(np.sum(e[b] ** 2))) for b in (0, 1)]
    phonons.eigenvectors[0, 0] = (real[0] + 1j * real[1]) / sqrt(2)
    with pytest.raises(ValueError, match="partner"):
        phonons.displacements(env, 0, 0, 0, rotation=np.eye(3))
    with pytest.raises(ValueError, match="normalised"):
        Phonons(phonons.lattice, phonons.positions, phonons.masses, phonons.q, phonons.energies,
                2 * phonons.eigenvectors)
    with pytest.raises(ValueError, match="shape"):
        Phonons(phonons.lattice, phonons.positions, phonons.masses, phonons.q, phonons.energies, e)


def test_read_phonopy(tmp_path):
    yaml = pytest.importorskip("yaml")
    phonons = synthetic_phonons((0.2, 0.35, -0.1))
    data = {"natom": 3, "lattice": phonons.lattice.tolist(), "points": [
        {"symbol": s, "coordinates": p.tolist(), "mass": float(m)}
        for s, p, m in zip(phonons.symbols, phonons.positions, phonons.masses)],
        "phonon": [{"q-position": phonons.q[0].tolist(), "band": [
            {"frequency": float(energy / (1000 * GHZ)),
             "eigenvector": [[[float(c.real), float(c.imag)] for c in atom] for atom in vector]}
            for energy, vector in zip(phonons.energies[0], phonons.eigenvectors[0])]}]}
    path = tmp_path / "mesh.yaml"
    path.write_text(yaml.safe_dump(data))
    read = read_phonopy(path)
    for name in ("lattice", "positions", "masses", "q", "energies", "eigenvectors"):
        assert getattr(read, name) == pytest.approx(getattr(phonons, name)), name
    assert read.symbols == ["Yb", "O", "Cl"]
    for band in data["phonon"][0]["band"]:
        del band["eigenvector"]
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="no eigenvectors"):
        read_phonopy(path)
    path.write_text("a: 1")
    with pytest.raises(ValueError, match="not a phonopy"):
        read_phonopy(path)


def test_yaml_missing(monkeypatch, tmp_path):
    import sys
    monkeypatch.setitem(sys.modules, "yaml", None)
    with pytest.raises(ImportError, match="PyYAML"):
        read_phonopy(tmp_path / "mesh.yaml")


# ---------------------------------------------------------------- PyCrystalField

@pytest.fixture(scope="module")
def pcf():
    cef = pytest.importorskip("PyCrystalField.PyCrystalField")
    return cef, pytest.importorskip("pcf_lib.PhononCEFlib")


@pytest.mark.crosscheck
def test_levels_and_spectrum_against_pycrystalfield(pcf):
    """One mode, one quantum. PyCrystalField takes ``Jy.O.real``, which is zero, so its intensity
    has the x and z components only; ours is compared without y."""
    cef, lib = pcf
    ion = Ion("Yb3+", basis="multiplet")
    scale = lambda b: dict(convert(b, "starkfield", "stevens", ion, unit_to="meV"))
    static, change = FIELD, {"B20": 30.0, "B22": -50.0, "B42": 60.0}
    theirs = cef.CFLevels.Bdict("Yb3+", scale(static))
    v = cef.CFLevels.Bdict("Yb3+", scale(change)).H
    model = lib.CEF_Phon_obj(theirs, v)
    model.diagonalize(18.0, 1.0)
    ours = VibronicModel(Hamiltonian(ion, "D2d").solve(static), [(18.0 * MEV, change)], n_quanta=1)
    assert (ours.energies - ours.energies[0]) / MEV == pytest.approx(model.eigenvalues, abs=2e-5)
    x = np.linspace(-10, 80, 91)
    reference = model.normalizedCEFNeutronSpectrum(x, lambda e: 1.5, gamma=0.3, Temp=20)
    n = ours.neutron(form="multiplet")
    n.moments[1] = 0
    spectrum = n.spectrum(x, 20, None, 1.5, 0.3, normalised=True)
    assert spectrum / (2 / 3 * SIGMA_0 * ion.lande_g() ** 2) == pytest.approx(
        reference, rel=2e-3, abs=2e-3 * reference.max())


@pytest.mark.crosscheck
def test_displacement_against_pycrystalfield(pcf):
    """dH/dQ of a distorted cube from two point-charge models of PyCrystalField. (Its own
    ``DFT_phonon_CEF.PhononOperator`` keeps the old ligand distances and, at a site with inversion,
    drops the m < 0 terms; both are put right by building the ligands afresh.)"""
    cef, _ = pcf
    rng = np.random.default_rng(4)
    v = np.array([[x, y, z] for x in (1, -1) for y in (1, -1) for z in (1.1, -1.1)]) * 1.35
    u = rng.normal(size=v.shape) * 0.03
    h = 0.02
    plus, minus = (cef.Ligands(ion="Er3+", ligandPos=v + s * h * u).PointChargeModel(
        printB=False, LigandCharge=-2).H for s in (1, -1))
    ion = Ion("Er3+", basis="multiplet")
    ours = Mode(1.0, coupling_from_displacement(Environment(v, -2.0, ion="Er3+"), u)).matrix(ion)
    expected = np.linalg.eigvalsh((plus - minus) / (2 * h))
    assert np.linalg.eigvalsh(ours.toarray()) / MEV == pytest.approx(
        expected, abs=1e-3 * np.abs(expected).max())


def test_neutron_form_factor_acts_on_the_vibronic_states(coupled, ytterbium):
    """Inside one multiplet L is proportional to J, so <j2> only rescales the whole spectrum."""
    x = np.linspace(-5, 70, 60)
    plain = coupled.neutron().spectrum(x, 5, 90, 1.0)
    at_q = coupled.neutron().spectrum(x, 5, 90, 1.0, Q=4.0, form_factor="Yb3+")
    scale = Neutron(ytterbium).spectrum(x, 5, 90, 1.0, Q=4.0, form_factor="Yb3+").sum() / Neutron(
        ytterbium).spectrum(x, 5, 90, 1.0).sum()
    assert at_q == pytest.approx(scale * plain, rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("name, value, message", [
    ("masses", [np.nan], "masses"), ("masses", [0.0], "masses"), ("masses", [-16.0], "masses"),
    ("energies", [[np.nan, 100.0]], "energies"), ("q", [np.nan, 0, 0], "q of the"),
    ("lattice", np.full((3, 3), np.nan), "lattice"), ("positions", [[np.inf, 0, 0]], "positions"),
    ("eigenvectors", [[[[np.nan, 0, 0]], [[0, 1, 0]]]], "eigenvectors"),
    ("eigenvectors", [[[[1, 0, 0]], [[1, 0, 0]]]], "orthogonal")])
def test_phonons_are_checked(name, value, message):
    good = {"lattice": 4 * np.eye(3), "positions": [[0, 0, 0]], "masses": [16.0], "q": [0, 0, 0],
            "energies": [[100.0, 100.0]], "eigenvectors": [[[[1, 0, 0]], [[0, 1, 0]]]]}
    Phonons(**good)
    with pytest.raises(ValueError, match=message):
        Phonons(**good | {name: value})


def test_coupling_as_a_read_only_mapping():
    scheme = Hamiltonian(Ion("Ce3+", basis="multiplet"), "D2d").solve({"B20": 300.0})
    values = {"B20": 10.0}
    view = VibronicModel(scheme, [Mode(100.0, MappingProxyType(values))])
    plain = VibronicModel(scheme, [Mode(100.0, dict(values))])
    before = view.matrix()
    values["B20"] = 99.0                                    # the model has its own copy
    np.testing.assert_array_equal(view.matrix(), before)
    np.testing.assert_array_equal(view.energies, plain.energies)
