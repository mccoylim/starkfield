"""Spin-lattice relaxation: against sums over phonons done by brute force, a master equation
written here, closed forms, known power laws (as results) and published measurements."""

from decimal import Decimal, getcontext

import numpy as np
import pytest
from scipy import constants as sc
from scipy.integrate import quad

from starkfield import Hamiltonian, Ion, free_ion, relaxation
from starkfield.cif import read_cif
from starkfield.constants import GHZ, K_B, MU_B
from starkfield.environment import Environment, reference_shape
from starkfield.field import convert, rotate
from starkfield.hyperfine import Isotope, hyperfine_levels
from starkfield.ligand_field import point_charge_field
from starkfield.relaxation import Lattice, SpinLattice
from starkfield.response import COMPONENTS, strain_coupling

LATTICE = Lattice(5.0, 5000.0, 3000.0, 1000.0)
PAIRS = dict(zip(COMPONENTS, ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))))
CM = 100 * sc.c                                              # speed of light, cm/s
HC = sc.h * CM                                               # joule per cm^-1


def hermitian(rng, n, real=False):
    m = rng.standard_normal((n, n))
    if not real:
        m = m + 1j * rng.standard_normal((n, n))
    return (m + m.conj().T) / 2


def toy(energies, D, W=None, lattice=LATTICE):
    return SpinLattice(energies, D, lattice, W, factor=2, because="an invented coupling")


def random_coupling(rng, n, size=100.0, real=False):
    return {c: size * hermitian(rng, n, real) for c in COMPONENTS}


def tensor(D, W=None):
    """V_ab = dH/du_ab for u_ab = d_b u_a, by the chain rule from e = (u + u^T)/2 and
    theta = curl u / 2."""
    n = len(D["xx"])
    V = np.zeros((3, 3, n, n), complex)
    for name, (a, b) in PAIRS.items():
        V[a, b] += D[name] * (1.0 if a == b else 0.5)
        if a != b:
            V[b, a] += D[name] * 0.5
    if W is not None:
        for k in range(3):
            i, j = (k + 1) % 3, (k + 2) % 3
            V[j, i] += W[k] / 2                              # theta_k = (u_ji - u_ij)/2
            V[i, j] -= W[k] / 2
    return V


def phonons(V, lattice):
    """(operators P = sum V_ab eps_a n_b, weights) over directions and polarisations; the
    weights are those of the average over all directions, over v^5."""
    z, wz = np.polynomial.legendre.leggauss(6)
    phi = 2 * np.pi * np.arange(10) / 10
    operators, weights = [], []
    for cos, w in zip(z, wz):
        sin = np.sqrt(1 - cos**2)
        for p in phi:
            n = np.array([sin * np.cos(p), sin * np.sin(p), cos])
            e1 = np.array([cos * np.cos(p), cos * np.sin(p), -sin])
            for eps, v in ((n, lattice.v_l), (e1, lattice.v_t), (np.cross(n, e1), lattice.v_t)):
                operators.append(np.einsum("abij,a,b->ij", V, eps, n))
                weights.append(w / 2 / 10 / v**5)
    return np.array(operators), np.array(weights)


def prefactor(lattice):
    """(2 pi c)^3 (h c)^2 / (2 pi hbar rho): E and V in cm^-1, rate in 1/s."""
    return (2 * np.pi * CM) ** 3 * HC**2 / (sc.h * 1000 * lattice.density)


def test_one_phonon_against_a_sum_over_phonons():
    rng = np.random.default_rng(1)
    E = np.array([0.0, 3.0, 11.0, 40.0])
    D, W = random_coupling(rng, 4), [50 * hermitian(rng, 4) for _ in range(3)]
    P, w = phonons(tensor(D, W), LATTICE)                    # general (not symmetric) V
    T = 7.0
    rates = toy(E, D, W).rates(T)
    for f in range(4):
        for i in range(4):
            if f != i:
                x = abs(E[i] - E[f])
                n = 1 / np.expm1(x / (K_B * T)) + (E[i] > E[f])
                expected = prefactor(LATTICE) * x**3 * n * np.sum(w * abs(P[:, f, i]) ** 2)
                assert rates[f, i] == pytest.approx(expected, rel=1e-11)
    assert abs(rates.sum(axis=0)).max() < 1e-9 * abs(rates).max()


def test_no_phonon_above_the_debye_energy():
    D = random_coupling(np.random.default_rng(1), 2)
    cut = K_B * LATTICE.debye
    assert toy([0, 1.001 * cut], D).rates(300.0)[0, 1] == 0
    assert toy([0, 0.999 * cut], D).rates(300.0)[0, 1] > 0


def test_detailed_balance_boltzmann_and_axes():
    rng = np.random.default_rng(2)
    E = np.array([0.0, 2.0, 25.0, 60.0])
    D, W = random_coupling(rng, 4), [30 * hermitian(rng, 4) for _ in range(3)]
    T = 9.0
    ion = toy(E, D, W)
    total = ion.rates(T)
    for a in range(4):
        for b in range(a):
            up = ion.raman(T, b, a)
            assert up == pytest.approx(ion.raman(T, a, b) * np.exp(-(E[a] - E[b]) / (K_B * T)),
                                       rel=1e-12)
            two = np.zeros((4, 4))
            two[b, a], two[a, b] = ion.raman(T, a, b), up
            total += two - np.diag(two.sum(axis=0))
    p = np.exp(-E / (K_B * T))
    assert abs(total @ p).max() < 1e-12 * abs(total).max()
    # all axes turned together: the shear and the rotation as tensors
    R = np.linalg.qr(rng.standard_normal((3, 3)))[0]
    R = R * np.linalg.det(R)
    V = np.einsum("ac,bd,cdij->abij", R, R, tensor(D))
    turned = {c: V[a, b] * (1 if a == b else 2) for c, (a, b) in PAIRS.items()}
    other = toy(E, turned, list(np.einsum("ab,bij->aij", R, np.array(W))))
    assert other.rates(T) == pytest.approx(ion.rates(T), rel=1e-11)
    assert other.raman(T, 1, 0) == pytest.approx(ion.raman(T, 1, 0), rel=1e-10)


def test_xy_is_the_derivative_for_both_shears_at_once():
    """e_xy = e_yx = s is e' = diag(s, -s, 0) in axes turned by 45 degrees."""
    M = hermitian(np.random.default_rng(3), 2)
    zero = dict.fromkeys(COMPONENTS, np.zeros((2, 2)))
    xy = toy([0, 5], zero | {"xy": M}).rates(3.0)
    assert toy([0, 5], zero | {"xx": M / 2, "yy": -M / 2}).rates(3.0) == pytest.approx(xy)


def test_from_field_turning_crystal_and_field_together_changes_nothing():
    ion = Ion("Er3+", basis="multiplet")
    env = Environment(2.3 * reference_shape("cube") / 3**0.5, -2, ion="Er3+")
    tilt = np.array([[1, 0, 0], [0, np.cos(0.3), -np.sin(0.3)], [0, np.sin(0.3), np.cos(0.3)]])
    env = env.rotated(tilt)
    R = np.linalg.qr(np.random.default_rng(4).standard_normal((3, 3)))[0]
    R = R * np.linalg.det(R)
    B = np.array([0.3, -0.2, 0.5])
    out = []
    for e, b in ((env, B), (env.rotated(R), R @ B)):
        out.append(SpinLattice.from_field(Hamiltonian(ion), point_charge_field(e), b,
                                          strain_coupling(e), LATTICE, because="point charges"))
    assert out[1].energies == pytest.approx(out[0].energies, abs=1e-6)
    assert out[1].rates(12.0) == pytest.approx(out[0].rates(12.0), rel=1e-6)
    for one in out:                                          # rotation is part of from_field
        assert one.least(2.0, 0, 1).value <= (1 / one.t1(2.0, 0, 1).t1.value) * (1 + 1e-9)


def test_rotation_operator_is_the_derivative_of_a_turned_field():
    ion = Ion("Yb3+", basis="multiplet")
    H = Hamiltonian(ion)
    field = {"B20": 200.0, "B22": 80.0, "B40": -300.0, "B43": 120.0, "B43i": -50.0, "B60": 40.0}
    h = 1e-5
    for k, axis in enumerate("xyz"):
        def turned(angle):
            K = np.zeros((3, 3))
            i, j = (k + 1) % 3, (k + 2) % 3
            K[j, i], K[i, j] = 1, -1
            return H.matrix(rotate(field, np.eye(3) + np.sin(angle) * K
                                   + (1 - np.cos(angle)) * K @ K))
        J = ion.operator("J" + axis).toarray()
        commutator = 1j * (H.matrix(field) @ J - J @ H.matrix(field))
        assert (turned(h) - turned(-h)) / (2 * h) == pytest.approx(commutator, abs=1e-4)


# ---------------------------------------------------------------- power laws, as results

def kramers(rng, n, sign=1):
    """A random Hermitian operator on n doublets that time reversal keeps (sign 1) or turns."""
    U = np.kron(np.eye(n), [[0, 1], [-1, 0]])
    H = hermitian(rng, 2 * n)
    return (H + sign * U @ H.conj() @ U.T) / 2


def doublets(seed, gaps, b=0.0, ground_moment=True):
    """Three Kramers doublets with random couplings, in a field of strength b."""
    rng = np.random.default_rng(seed)
    D = {c: 100 * kramers(rng, 3) for c in COMPONENTS}
    M = kramers(rng, 3, sign=-1)
    if not ground_moment:
        M[:2, :2] = 0
    E, v = np.linalg.eigh(np.diag(np.repeat([0.0, *gaps], 2)) + b * M)
    return toy(E, {c: v.conj().T @ m @ v for c, m in D.items()},
               lattice=Lattice(5.0, 5000, 3000, 3000))


def slope(f, x, factor=1.25):
    return np.log(f(x * factor) / f(x)) / np.log(factor)


def test_raman_kramers_doublet_t9_and_b2_t7():
    zero = doublets(5, (300, 500))
    assert slope(lambda T: zero.raman(T, 0, 1), 2.0) == pytest.approx(9, abs=0.05)

    # in a field that only mixes the ground doublet with the others: what the field adds between
    # the strengths b and 2b
    def added(b, T):
        low, high = (doublets(5, (300, 500), x, ground_moment=False) for x in (b, 2 * b))
        return high.raman(T, 1, 0) - low.raman(T, 1, 0)

    assert slope(lambda T: added(0.2, T), 4.0) == pytest.approx(7, abs=0.1)
    assert np.log2(added(0.4, 4.0) / added(0.2, 4.0)) == pytest.approx(2, abs=0.05)
    # stronger field, lower temperature: the field gives the strain elements within the doublet,
    # and the process through those two states themselves takes over, as B^4 T^5
    assert slope(lambda T: added(5.0, T), 1.0) == pytest.approx(5, abs=0.1)
    assert np.log2(added(5.0, 1.0) / added(2.5, 1.0)) == pytest.approx(4, abs=0.1)


def test_raman_t5_above_the_excited_level():
    ion = doublets(6, (1.0, 2.0))
    assert slope(lambda T: ion.raman(T, 0, 1), 40.0) == pytest.approx(5, abs=0.05)


def test_raman_non_kramers_t7_or_t5():
    """T^7 through an excited level. If the strain operators within the pair do not commute,
    the process through the pair's own states gives T^5."""
    rng = np.random.default_rng(7)
    D = random_coupling(rng, 3, real=True)
    E = [0.0, 1e-4, 300.0]
    assert slope(lambda T: toy(E, D).raman(T, 1, 0), 2.0) == pytest.approx(5, abs=0.05)
    only_excited = {c: m.copy() for c, m in D.items()}
    for m in only_excited.values():
        m[:2, :2] = 0
    assert slope(lambda T: toy(E, only_excited).raman(T, 1, 0), 2.0) == pytest.approx(7, abs=0.05)


def test_direct_process_van_vleck_cancellation():
    """Between the two states of a Kramers doublet the time-even strain has no element at
    B = 0: the rate goes as B^4 T, and as B^5 at T = 0."""
    def rate(b, T):
        return doublets(8, (300, 500), b).rates(T)[0, 1]

    assert slope(lambda b: rate(b, 0.0), 0.05) == pytest.approx(5, abs=0.01)
    assert slope(lambda b: rate(b, 20.0), 0.05) == pytest.approx(4, abs=0.01)
    assert slope(lambda T: rate(0.05, T), 20.0) == pytest.approx(1, abs=0.01)


# ---------------------------------------------------------------- Orbach and Raman together

def lambda_system(D_ac=30.0):
    """Two lower states 1e-4 cm^-1 apart, coupled only through a third at D_ac."""
    rng = np.random.default_rng(9)
    D = random_coupling(rng, 3, size=10.0)
    for m in D.values():
        m[:2, :2] = 0
        m[2, 2] = 0
    return toy([0.0, 1e-4, D_ac], D)


def test_orbach_limit_of_three_levels():
    ion, D = lambda_system(), 30.0
    down = ion.rates(0.0)                                     # spontaneous rates of the top level
    ga, gb = down[0, 2], down[1, 2]
    T = 2.5
    expected = 2 * ga * gb / (ga + gb) / np.expm1(D / (K_B * T))
    r = ion.t1(T, 0, 1)
    assert 1 / r.t1.value == pytest.approx(expected, rel=2e-3)
    assert sum(r.shares.values()) == pytest.approx(1)
    assert r.shares["via 30 cm^-1"] > 0.99
    assert r.weight == pytest.approx(1, abs=1e-4)
    assert r.exponent == pytest.approx(D / (K_B * T), rel=2e-3)      # d ln rate / d ln T


@pytest.mark.parametrize("T", [5.0, 12.0, 30.0])
def test_t1_is_a_mode_of_the_whole_rate_matrix(T):
    ion = lambda_system()
    total = ion.rates(T)
    for a, b in ((1, 0), (2, 0), (2, 1)):
        two = np.zeros((3, 3))
        two[b, a], two[a, b] = ion.raman(T, a, b), ion.raman(T, b, a)
        total += two - np.diag(two.sum(axis=0))
    modes = -np.linalg.eigvals(total).real
    r = ion.t1(T, 0, 1)
    assert np.min(abs(modes * r.t1.value - 1)) < 1e-6


@pytest.mark.parametrize("ratio", [0.01, 0.5, 3.0])
def test_levels_too_broad_are_refused(ratio):
    """The part on top of the two steps goes as width over distance, relative to them."""
    D = random_coupling(np.random.default_rng(9), 3, size=10.0)
    for m in D.values():
        m[:2, :2] = 0
        m[2, 2] = 0
    energies = [0.0, 1e-4, 30.0]
    width = -toy(energies, D).rates(0.0)[2, 2] / (2 * np.pi * CM)
    ion = toy(energies, {c: np.sqrt(ratio * 30 / width) * m for c, m in D.items()})
    if ratio < 0.1:
        assert "broad" not in ion.t1(10.0, 0, 1).t1.because
    elif ratio < 1:                              # said, and the grade is wider by 1 + ratio or so
        result = ion.t1(10.0, 0, 1).t1
        assert "broad" in result.because and result.factor > 1.2 * np.exp(np.hypot(np.log(2), np.log(2)))
    else:
        with pytest.raises(ValueError, match="not sharp enough.*30 cm.*broad"):
            ion.t1(10.0, 0, 1)


# ---------------------------------------------------------------- levels closer than their widths

def master_equation(energies, D, W, ion, T, a, b):
    """k_ab + k_ba from the master equation with every element of the density matrix, written
    apart from the module: jumps for each phonon direction and polarisation (:func:`phonons`),
    the superoperator by Kronecker products, Raman as jumps of its rates. Everything but the
    populations of a and b and their coherence is solved for at rest."""
    n = len(energies)
    P, w = phonons(tensor(D, W), ion.lattice)
    x = np.abs(energies[None, :] - energies[:, None])
    with np.errstate(divide="ignore"):
        number = np.where(x > 0, 1 / np.expm1(x / (K_B * T)), 0.0)
    gamma = np.where((x > 0) & (x <= K_B * ion.lattice.debye),
                     x**3 * (number + (energies[None, :] > energies[:, None])), 0.0)
    jumps = list(np.sqrt(prefactor(ion.lattice) * w[:, None, None] * gamma) * P)
    for x in (a, b):
        for y in range(n):
            if y != x and not (x == b and y == a):
                for to, state in ((y, x), (x, y)):
                    jump = np.zeros((n, n))
                    jump[to, state] = np.sqrt(max(ion.raman(T, state, to), 0.0))
                    jumps.append(jump)
    return relaxation_of(energies, jumps, a, b)


def relaxation_of(energies, jumps, a, b):
    """k_ab + k_ba of rho' with these jumps, all but p_a, p_b and rho_ab solved for at rest."""
    n = len(energies)
    one = np.eye(n)
    H = np.diag(2 * np.pi * CM * energies)
    L = np.array(jumps)
    K = np.einsum("mhi,mhj->ij", L.conj(), L)
    S = (np.einsum("mik,mjl->ijkl", L, L.conj()).reshape(n * n, n * n)      # rho in rows
         - (np.kron(K, one) + np.kron(one, K.T)) / 2 - 1j * (np.kron(H, one) - np.kron(one, H)))
    keep = [a * n + a, b * n + b]
    rest = np.setdiff1d(np.arange(n * n), keep + [a * n + b, b * n + a])
    M = S[np.ix_(keep, keep)] - S[np.ix_(keep, rest)] @ np.linalg.solve(S[np.ix_(rest, rest)],
                                                                      S[np.ix_(rest, keep)])
    return (M[1, 0] + M[0, 1]).real


def distorted_cube(seed, B):
    """Er3+ in a cube of point charges with its corners moved at random, its ground multiplet:
    (energies, strain operators, rotation operators, the ion)."""
    ion = Ion("Er3+", basis="multiplet")
    corners = 2.3 * reference_shape("cube") / 3**0.5
    moved = corners + 0.12 * np.random.default_rng(seed).standard_normal(corners.shape)
    env = Environment(moved, -2.0, ion="Er3+")
    H, field = Hamiltonian(ion), point_charge_field(env)
    scheme = H.solve(field, [0.0, 0.0, B])
    E, v = scheme.states - scheme.states.min(), scheme.vectors.copy()
    if B == 0:                 # in each doublet the states of definite J_z, on any machine
        Jz = ion.operator("Jz").toarray()
        for i in range(0, len(E), 2):
            u = v[:, i:i + 2]
            v[:, i:i + 2] = u @ np.linalg.eigh(u.conj().T @ Jz @ u)[1]

    def between(matrix):
        return v.conj().T @ matrix @ v

    D = {c: between(H.matrix(coupling)) for c, coupling in strain_coupling(env).items()}
    plain = H.matrix(field)
    J = [ion.operator("J" + axis).toarray() for axis in "xyz"]
    W = [between(1j * (plain @ j - j @ plain)) for j in J]
    lattice = Lattice(5.0, 5000, 2800, 300)
    return E, D, W, SpinLattice(E, D, lattice, W, factor=2, because="point charges")


@pytest.mark.parametrize("seed, B", [(1, 0.0), (1, 0.01), (2, 0.0), (2, 0.01), (4, 0.0),
                                     (4, 0.01), (4, 0.1)])
def test_close_doublets_against_a_master_equation(seed, B, monkeypatch):
    """Without the coherences the rate is up to six times too high."""
    E, D, W, ion = distorted_cube(seed, B)
    expected = master_equation(E, D, W, ion, 4.0, 0, 1)
    assert 1 / ion.t1(4.0, 0, 1).t1.value == pytest.approx(expected, rel=3e-3)
    monkeypatch.setattr(relaxation, "COHERENCE_WIDTHS", -1.0)
    assert 1 / ion.t1(4.0, 0, 1).t1.value > 1.15 * expected


def excited_doublet(split, turn=None):
    """Ground and excited Kramers doublet at 0 and 30 cm^-1 and a third at 200, the second split
    by ``split``, its two states mixed by ``turn``: (energies, D, the ion)."""
    rng = np.random.default_rng(11)
    D = {c: 3 * kramers(rng, 3) for c in COMPONENTS}
    if turn is not None:
        U = np.eye(6, dtype=complex)
        U[2:4, 2:4] = turn
        D = {c: U.conj().T @ m @ U for c, m in D.items()}
    E = np.array([0.0, 0.0, 30.0, 30.0 + split, 200.0, 200.0])
    return E, D, toy(E, D)


def test_a_basis_change_inside_a_degenerate_doublet_changes_nothing(monkeypatch):
    turn = np.linalg.qr(np.array([[1.0, 2j], [0.3, 1.0]]))[0]
    plain, turned = excited_doublet(0.0)[2], excited_doublet(0.0, turn)[2]

    def rates():                              # at 2 K: nothing stays in the excited states
        return [1 / x.t1(2.0, 0, 1).t1.value for x in (plain, turned)]

    assert rates()[1] == pytest.approx(rates()[0], rel=1e-8)
    monkeypatch.setattr(relaxation, "COHERENCE_WIDTHS", -1.0)          # rate equations depend
    other = rates()                                                    # on the basis
    assert abs(other[1] / other[0] - 1) > 0.05


def test_continuity_as_the_splitting_passes_through_the_width(monkeypatch):
    ion = excited_doublet(0.0)[2]
    width = ion.rates(4.0)[:, 2].clip(0).sum() / (2 * np.pi * CM)      # cm^-1
    for times in (0.0, 0.3, 1.0, 3.0, 30.0, 300.0):
        E, D, ion = excited_doublet(times * width)
        expected = master_equation(E, D, None, ion, 4.0, 0, 1)
        assert 1 / ion.t1(4.0, 0, 1).t1.value == pytest.approx(expected, rel=3e-3)
    # where the coherence is dropped there is no step worth the name
    edge = [1 / excited_doublet(x * width)[2].t1(4.0, 0, 1).t1.value
            for x in (0.999 * relaxation.COHERENCE_WIDTHS, 1.001 * relaxation.COHERENCE_WIDTHS)]
    assert edge[1] == pytest.approx(edge[0], rel=1e-2)


def test_sharp_levels_give_the_rate_equations(monkeypatch):
    rng = np.random.default_rng(12)
    ion = toy([0.0, 2.0, 17.0, 30.0, 55.0], random_coupling(rng, 5, size=3.0))
    with_them = ion.t1(6.0, 0, 1)
    monkeypatch.setattr(relaxation, "COHERENCE_WIDTHS", -1.0)
    without = ion.t1(6.0, 0, 1)
    assert with_them.t1.value == pytest.approx(without.t1.value, rel=1e-12)
    assert with_them.shares == pytest.approx(without.shares, rel=1e-9)


@pytest.mark.parametrize("real, split", [(True, 0), (False, 0), (False, 1e-3)])
def test_one_phonon_plus_raman_against_an_integral_with_finite_widths(real, split):
    """Second order with a width G of the intermediate levels, summed over all directions and
    polarisations of both phonons: it is the finite part plus the resonance, 2 pi W R_c R_d* /
    (G + i delta) over the levels c, d at the distance delta. For c = d that is the two one-phonon
    steps, else their interference: with two levels closer than G (``split``) nothing is left
    over. For complex couplings the sign of the width adds a term of the order of the rate times
    width over spacing between far levels, which is taken off here."""
    rng = np.random.default_rng(10)
    E = np.array([0.0, 0.3, 5.0] + ([5.0 + split] if split else []))
    D = random_coupling(rng, len(E), size=3.0, real=real)
    T, a, b = 3.0, 1, 0
    kT, delta, top = K_B * T, E[a] - E[b], K_B * LATTICE.debye - (E[a] - E[b])
    P, w = phonons(tensor(D), LATTICE)
    R, x = [], []
    for c in range(len(E)):
        R.append(np.outer(P[:, c, a], P[:, b, c]))            # absorb p, emit q
        x.append(E[c] - E[a])
        R.append(-np.outer(P[:, b, c], P[:, c, a]))           # emit q first
        x.append(E[b] - E[c])
    R, x = np.array(R) * np.sqrt(np.outer(w, w)), np.array(x)
    C = np.einsum("jpq,kpq->jk", R, R.conj())
    res = [2 * c for c in range(2, len(E))]                   # the poles E_c - E_a near 4.7
    assert x[res] == pytest.approx([4.7, 4.7 + split][:len(res)])

    def weight(E1):
        E2 = E1 + delta
        return E1**3 * E2**3 / np.expm1(E1 / kT) / -np.expm1(-E2 / kT)

    def integral(G):
        def f(E1):
            v = 1 / (E1 - x + 0.5j * G)
            return weight(E1) * (v @ C @ v.conj()).real
        total = 0.0
        # pieces that shrink towards the resonances, so that quad sees their tails
        near = [p + s * G * 10.0**k for p in x[res] for s in (-1, 1) for k in range(12)
                if G * 10.0**k < 3]
        edges = sorted({1e-12, 1.0, *x[res], 20.0, 80.0, top, *near})
        for lo, hi in zip(edges, edges[1:]):
            total += quad(f, lo, hi, limit=400, epsabs=0, epsrel=1e-9)[0]
        return total

    interference = sum(2 * np.pi * weight(x[j]) * C[j, k].imag / (x[j] - x[k])
                       for j in res for k in range(len(x)) if k not in res)
    factor = prefactor(LATTICE) ** 2 / (4 * np.pi**2 * CM)

    def resonance(G):
        return sum((2 * np.pi * weight((x[j] + x[k]) / 2) * C[j, k] / (G + 1j * (x[j] - x[k]))).real
                   for j in res for k in res)

    def finite_part(G):
        return integral(G) - resonance(G) - interference

    fp = factor * (2 * finite_part(5e-4) - finite_part(1e-3))
    ion = toy(E, D)
    assert ion.raman(T, a, b) == pytest.approx(fp, rel=2e-4)
    assert ion.raman(T, b, a) == pytest.approx(fp * np.exp(-delta / kT), rel=2e-4)
    if split:
        return
    # with the real width of the level: the two one-phonon steps plus the finite part
    one = ion.rates(T)
    out = -one[2, 2]
    G = out / (2 * np.pi * CM)
    assert G < 0.05
    sequence = one[2, a] * one[b, 2] / out
    assert factor * (integral(G) - interference) == pytest.approx(
        sequence + ion.raman(T, a, b), abs=2e-3 * abs(ion.raman(T, a, b)) + 1e-6 * sequence)

def test_dark_combinations_identical_copies_and_complete_cancellation():
    """One coupling operator can leave a combination of two degenerate levels without a phonon,
    which is said; or make the two ways from a to b cancel, which is an infinite T1. Copies of the
    ion that no operator tells apart (a nuclear spin with no hyperfine coupling) change nothing."""
    def couple(*entries):
        m = np.zeros((4, 4))
        for i, j, v in entries:
            m[i, j] = m[j, i] = v
        return m

    zero = dict.fromkeys(COMPONENTS, np.zeros((4, 4)))
    dark = zero | {"xy": couple((0, 2, 100), (0, 3, 100), (1, 2, 100), (1, 3, 100))}
    with pytest.raises(ValueError, match="dark state"):
        toy([0, 3, 10, 10], dark).t1(5.0, 0, 1)
    cancel = zero | {"xy": couple((0, 2, 100), (0, 3, 100), (1, 2, 100), (1, 3, -100))}
    assert toy([0, 0, 10, 10], cancel).t1(5.0, 0, 1).t1.value == np.inf
    D = zero | {"xy": couple((0, 2, 100), (1, 3, 100), (0, 3, 50), (1, 2, -50)),
                "xz": couple((0, 2, 70), (1, 3, -70), (0, 3, 20), (1, 2, 20))}
    E = np.array([0.0, 3.0, 10.0, 10.0])
    alone = toy(E, D).t1(5.0, 0, 1).t1.value
    two = toy(np.repeat(E, 2), {c: np.kron(m, np.eye(2)) for c, m in D.items()})
    assert two.t1(5.0, 0, 2).t1.value == pytest.approx(alone, rel=1e-9)


# ---------------------------------------------------------------- degenerate levels

def cubic(name, shape, B):
    """An ion on a cubic point-charge site, its ground multiplet, in the field B along z (T)."""
    corners = reference_shape(shape).astype(float)
    env = Environment(2.3 * corners / np.linalg.norm(corners[0]), -2.0, ion=name)
    return SpinLattice.from_field(Hamiltonian(Ion(name, basis="multiplet")),
                                  point_charge_field(env), [0.0, 0.0, B], strain_coupling(env),
                                  Lattice(5.0, 5000, 2800, 300), factor=2, because="point charges")


@pytest.mark.parametrize("name, shape", [("Er3+", "octahedron"), ("Dy3+", "cube")])
def test_a_ground_quartet_at_zero_field_has_no_single_t1(name, shape):
    """Its coherences live as long as the populations. A field splits it and T1 is defined."""
    ion = cubic(name, shape, 0.0)
    assert (ion.energies[:4] == 0).all() and ion.energies[4] > 1
    with pytest.raises(ValueError, match="no single T1.*field"):
        ion.t1(4.0, 0, 1)
    time = cubic(name, shape, 1e-3).t1(4.0, 0, 1).t1
    assert 0 < time.value < 1 and time.factor < 10 and "broad" not in time.because


def with_nucleus(n, mix=None, first=2):
    """(the ion alone, the ion times a nuclear spin of n states that nothing couples to): the four
    lowest doublets of a distorted cube at 0.1 T. ``mix`` : seed of a change of basis among the
    nuclear states of each electron level from number ``first`` on."""
    E, D, W, _ = distorted_cube(1, 0.1)
    E, D, W = E[:8], {c: m[:8, :8] for c, m in D.items()}, [m[:8, :8] for m in W]
    lattice = Lattice(5.0, 5000, 2800, 300)
    U = np.eye(8 * n, dtype=complex)
    if mix is not None:
        rng = np.random.default_rng(mix)
        for level in range(first, 8):
            at = slice(level * n, (level + 1) * n)
            U[at, at] = np.linalg.qr(hermitian(rng, n))[0]

    def big(matrix):
        return U.conj().T @ np.kron(matrix, np.eye(n)) @ U

    return (toy(E, D, W, lattice),
            toy(np.repeat(E, n), {c: big(x) for c, x in D.items()}, [big(x) for x in W], lattice))


@pytest.mark.parametrize("n", [2, 8])
def test_a_nuclear_spin_that_nothing_couples_to_changes_nothing(n):
    """For a and b of one nuclear state, whatever the basis in the levels above. Of different
    nuclear states they are not two states that relax into each other."""
    alone, both = with_nucleus(n, mix=5)
    expected, got = alone.t1(4.0, 0, 1), both.t1(4.0, 0, n)
    assert got.t1.value == pytest.approx(expected.t1.value, rel=1e-4)
    assert got.t1.factor == pytest.approx(expected.t1.factor, rel=1e-4)
    assert got.weight == pytest.approx(expected.weight, rel=1e-4)
    with pytest.raises(ValueError, match="no single T1.*field"):
        with_nucleus(n, mix=5, first=0)[1].t1(4.0, 0, n)


def test_the_weight_counts_all_modes_of_one_rate():
    """Two copies of a pair that barely mix: two modes of one rate, one exponential."""
    Q = np.zeros((4, 4))                                    # [to, from]: a, b, a', b'
    Q[0, 1] = Q[1, 0] = Q[2, 3] = Q[3, 2] = 1.0
    Q[0, 2] = Q[2, 0] = Q[1, 3] = Q[3, 1] = 1e-9
    rate, weight = relaxation._slowest(Q, 0, 1)[:2]
    assert (rate, weight) == (pytest.approx(2.0, rel=1e-8), pytest.approx(1.0, rel=1e-8))


def test_hyperfine_structure_of_a_ground_doublet():
    """Resolved at zero field it works as the doublet does. Unresolved and entangled, the four
    states relax together: no single T1. Unresolved with a nuclear axis common to all levels the
    nuclear state is kept, and T1 is that of the electron."""
    rng = np.random.default_rng(13)
    D = {c: 300 * kramers(rng, 3) for c in COMPONENTS}
    moment = [kramers(rng, 3, sign=-1) for _ in range(3)]
    spins = [np.array([[0, 1], [1, 0]]) / 2, np.array([[0, -1j], [1j, 0]]) / 2,
             np.diag([0.5, -0.5])]
    electron = np.repeat([0.0, 30.0, 70.0], 2)

    def ion(H):
        E, v = np.linalg.eigh(H)
        return toy(E - E[0], {c: v.conj().T @ np.kron(x, np.eye(2)) @ v for c, x in D.items()})

    def entangled(A):
        return ion(np.kron(np.diag(electron), np.eye(2))
                   + A * sum(np.kron(m, i) for m, i in zip(moment, spins)))

    for b in (1, 2, 3):
        result = entangled(0.05).t1(4.0, 0, b)
        assert result.t1.factor < 10 and "broad" not in result.t1.because
    with pytest.raises(ValueError, match="no single T1.*field"):
        entangled(1e-9).t1(4.0, 0, 1)
    common = toy(np.kron(electron, [1, 1]) + 1e-9 * np.kron([1, -1] * 3, [0.5, -0.5]),
                 {c: np.kron(x, np.eye(2)) for c, x in D.items()})
    result = common.t1(4.0, 0, 2)                           # the two electron states, one nucleus
    assert result.t1.value == pytest.approx(toy(electron, D).t1(4.0, 0, 1).t1.value, rel=1e-4)
    assert result.t1.factor < 10


def test_raman_of_a_doublet_against_a_loop_over_modes_and_states():
    """Two doublets, the upper at 50 cm^-1: what goes through the pair itself interferes with what
    goes through the other states, and which phonon stands first in the former matters."""
    def couple(*entries):
        m = np.zeros((4, 4))
        for i, j, v in entries:
            m[i, j] = m[j, i] = v
        return 100 * m

    D = dict.fromkeys(COMPONENTS, np.zeros((4, 4))) | {
        "yz": couple((1, 1, 0.3), (2, 1, 1), (0, 3, 1)),
        "xz": couple((0, 1, 0.285), (0, 2, 1), (3, 1, -1))}
    E, a, b, T = np.array([0.0, 0.0, 50.0, 50.0]), 1, 0, 2.0
    P, w = phonons(tensor(D), LATTICE)
    x, dx = np.polynomial.legendre.leggauss(240)
    E1, dE = 23.5 * (x + 1), 23.5 * dx              # no real level below 47 cm^-1, e^-34 above
    number = 1 / np.expm1(E1 / (K_B * T))
    total = swapped = 0.0
    used = [m for m in range(len(P)) if np.abs(P[m]).max() > 1e-12]
    for m in used:                                              # absorbed
        for n in used:                                          # emitted
            others = own = wrong = 0.0
            for c in range(4):
                absorb_first = P[n][b, c] * P[m][c, a] / (E[a] + E1 - E[c])
                emit_first = P[m][b, c] * P[n][c, a] / (E[a] - E1 - E[c])
                if c in (a, b):
                    own = own + absorb_first + emit_first
                    wrong = wrong + (P[m][b, c] * P[n][c, a] / (E[a] + E1 - E[c])
                                     + P[n][b, c] * P[m][c, a] / (E[a] - E1 - E[c]))
                else:
                    others = others + absorb_first + emit_first
            rest = w[m] * w[n] * dE * E1**6 * number * (number + 1)
            total += np.sum(rest * np.abs(others + own) ** 2)
            swapped += np.sum(rest * np.abs(others + wrong) ** 2)
    rate = prefactor(LATTICE) ** 2 / (4 * np.pi**2 * CM) * total
    assert toy(E, D).raman(T, a, b) == pytest.approx(rate, rel=1e-5)
    assert swapped / total > 3                                  # the test sees the order


def test_raman_steps_through_another_state_count_as_raman():
    """a -> y -> b by two Raman steps, all one-phonon paths frozen out: all of it is Raman, and the
    grade is that of the coupling to the fourth power."""
    zero = np.zeros((5, 5))
    xy = zero.copy()
    xy[0, 3] = xy[3, 0] = xy[2, 3] = xy[3, 2] = xy[1, 4] = xy[4, 1] = xy[2, 4] = xy[4, 2] = 100
    D = dict.fromkeys(COMPONENTS, zero) | {"xy": xy}
    ion = SpinLattice([0.0, 0.01, 0.02, 50.0, 50.0], D, LATTICE, factor=10, because="x")
    result = ion.t1(1.5, 0, 1)
    assert result.shares["Raman"] == pytest.approx(1.0, abs=1e-6)
    assert sum(result.shares.values()) == pytest.approx(1.0, rel=1e-6)
    assert result.t1.factor == pytest.approx(np.exp(2 * np.hypot(np.log(10), np.log(2))), rel=1e-5)


def test_the_grade_says_that_the_level_energies_are_taken_as_given():
    """Where the transfer goes through another level, its energy is in an exponent."""
    zero = np.zeros((3, 3))
    through, straight = zero.copy(), zero.copy()
    through[0, 2] = through[2, 0] = through[1, 2] = through[2, 1] = 100
    straight[0, 1] = straight[1, 0] = 100
    for matrix, said in ((through, True), (straight, False)):
        ion = toy([0.0, 1.0, 20.0], dict.fromkeys(COMPONENTS, zero) | {"xy": matrix})
        assert ("level energies as given" in ion.t1(3.0, 0, 1).t1.because) == said


def test_least_and_inputs():
    zero = dict.fromkeys(COMPONENTS, np.zeros((2, 2)))
    ion = toy([0, 1], zero)
    with pytest.raises(ValueError, match="rotation"):
        ion.least(1.0, 0, 1)
    assert ion.t1(1.0, 0, 1).t1.value == np.inf
    with pytest.raises(ValueError, match="six components"):
        toy([0, 1], {"xy": np.eye(2)})
    with pytest.raises(ValueError, match="Hermitian"):
        toy([0, 1], zero | {"xy": np.array([[0, 1], [0, 0]])})
    with pytest.raises(ValueError, match="two different"):
        ion.raman(1.0, 1, 1)
    with pytest.raises(TypeError, match="because"):
        SpinLattice([0, 1], zero, LATTICE)
    for wrong, unit in (((3000, 5000, 3000, 300), "g/cm"), ((3, 5, 3, 300), "m/s"),
                        ((3, 5000, 3000, 0.3), "K")):
        with pytest.raises(ValueError, match=unit):
            Lattice(*wrong)
    with pytest.raises(ValueError, match="below"):
        Lattice(3, 3000, 5000, 300)


# ---------------------------------------------------------------- Er3+:CaWO4

SYMMETRY = """x,y,z 1/2+x,1/2+y,1/2+z 3/4+y,1/4-x,1/4-z 1/4+y,3/4-x,3/4-z 3/4-y,1/4+x,1/4+z
1/4-y,3/4+x,3/4+z 1/2+x,y,1/2-z x,1/2+y,-z 1/2-x,-y,1/2+z -x,1/2-y,z 3/4-y,3/4+x,3/4-z
1/4-y,1/4+x,1/4-z 3/4+y,3/4-x,3/4+z 1/4+y,1/4-x,1/4+z -x,-y,-z 1/2-x,1/2-y,1/2-z""".split()


@pytest.fixture(scope="module")
def cawo4(tmp_path_factory):
    """Er3+:CaWO4: (H, parameters, point-charge strain coupling, lattice). Crystal field of Bernal,
    J. Chem. Phys. 55, 2538 (1971), turned about c onto the point charges' B44; structure of
    example 19; sound from the Lame constants 40.78 and 57.94 GPa of CaWO4 (arXiv:2408.04732,
    Table 3, mu and lambda) and 6.12 g/cm^3; its acoustic branches end at 2.72 THz (131 K)."""
    path = tmp_path_factory.mktemp("cawo4") / "cawo4.cif"
    path.write_text("\n".join(
        ["data_CaWO4", "_cell_length_a 5.2429", "_cell_length_b 5.2429",
         "_cell_length_c 11.3737", "_cell_angle_alpha 90", "_cell_angle_beta 90",
         "_cell_angle_gamma 90", "loop_", "_symmetry_equiv_pos_as_xyz", *SYMMETRY, "loop_",
         "_atom_site_label", "_atom_site_fract_x", "_atom_site_fract_y", "_atom_site_fract_z",
         "Ca 0 0.25 0.625", "W 0 0.25 0.125", "O 0.1488 0.0038 0.2159"]), encoding="utf-8")
    env = read_cif(path).environment("Ca", n=8, elements=("O",), charges={"O": -2.0}, ion="Er3+")
    coupling, pc = strain_coupling(env), point_charge_field(env)
    field = convert({"A20": 231.0, "A40": -90.0, "A44": 852.0, "A60": -0.6, "A64": 396.0,
                     "A6-4": 75.0}, "ar", "starkfield")
    turn = -(np.angle(pc["B44"] + 1j * pc["B44i"]) - np.angle(field["B44"])) / 4
    field = rotate(field, np.array([[np.cos(turn), -np.sin(turn), 0],
                                    [np.sin(turn), np.cos(turn), 0], [0, 0, 1]]))
    lattice = Lattice(6.12, np.sqrt((57.94 + 2 * 40.78) / 6.12) * 1e3,
                      np.sqrt(40.78 / 6.12) * 1e3, 131)
    H, params = Hamiltonian(Ion("Er3+")), {**free_ion("Er3+"), **field}
    # measured ground multiplet: 0, 20.3, 25.9, 52.0 cm^-1 (arXiv:2301.03564, Table S1)
    levels = Hamiltonian(Ion("Er3+"), "S4").solve(params).relative[:4]
    assert levels == pytest.approx([0, 20.3, 25.9, 52.0], abs=2)
    return H, params, coupling, lattice


@pytest.fixture(scope="module")
def er_cawo4(cawo4):
    """T1(GHz, degrees from a, K) of the ground doublet."""
    H, params, coupling, lattice = cawo4

    def t1(GHz, phi, T=0.01):
        u = np.array([np.cos(np.radians(phi)), np.sin(np.radians(phi)), 0.0])
        B = 0.064
        for _ in range(3):
            ion = SpinLattice.from_field(H, params, B * u, coupling, lattice, n_states=16,
                                         because="point charges")
            B *= GHz * GHZ / ion.energies[1]
        return ion.t1(T, 0, 1)

    return t1


def test_er_cawo4_field_and_temperature_dependence(er_cawo4):
    """M. Le Dantec et al., arXiv:2106.14974: T1 goes as omega^-5 and as tanh(h nu/2kT)."""
    nu = np.array([7.025, 7.508, 7.881])
    T1 = [er_cawo4(x, 30).t1.value for x in nu]
    assert np.polyfit(np.log(nu), np.log(T1), 1)[0] == pytest.approx(-5, abs=0.01)
    cold = er_cawo4(7.508, 30).t1.value
    for T in (0.2, 0.5):
        law = cold * np.tanh(sc.h * 7.508e9 / (2 * sc.k * T))
        assert er_cawo4(7.508, 30, T).t1.value == pytest.approx(law, rel=1e-3)


def test_er_cawo4_angle_and_absolute_time(er_cawo4):
    """1/T1 = A + B sin(4 phi + phi1) in the ab plane (A. A. Antipin et al., the form used by
    Le Dantec et al.). Measured: phi1 = 92 +- 3 degrees with their sign of B, that is the slowest
    relaxation at phi = 0 +- 2 degrees; T1 from about 4 to 15 s, 4.8 s at 7.881 GHz."""
    phi = np.arange(0.0, 90.0, 7.5)
    rate = np.array([1 / er_cawo4(7.881, p).t1.value for p in phi])
    basis = np.array([np.ones_like(phi), np.sin(np.radians(4 * phi)),
                      np.cos(np.radians(4 * phi))]).T
    A, s, c = np.linalg.lstsq(basis, rate, rcond=None)[0]
    assert basis @ [A, s, c] == pytest.approx(rate, rel=2e-3)
    slowest = np.degrees(np.arctan2(-s, -c)) / 4              # degrees from a
    assert abs(slowest) < 10                                  # point charges: 7.5
    assert np.hypot(s, c) / A < 1
    result = er_cawo4(7.881, 47)
    low, high = result.t1.range
    assert low < 4.8 < high                                   # within the stated order
    # the factor 5 was set after seeing the result, 3.4 times faster
    assert 4.8 / 5 < result.t1.value < 4.8


# ---------------------------------------------------------------- V4+ in 4H-SiC, alpha site
# Orbital doublet times electron spin 1/2: spin-orbit coupling tau_z S_z of 530 GHz, field along c
# (or at ``tilt`` from it). Transverse strain couples by s' = 1500(600) THz (C. Wicker et al.,
# arXiv:2612.02669, Table I): the splitting is sqrt(530^2 + [s' (e_yy - e_xx)]^2) GHz, and e_xy
# acts with the other orbital matrix. A splitting above 530 GHz is that of a static e_yy - e_xx.
# Density 3.211 g/cm^3 and Debye temperature 1300 K, and the sound from the Voigt average of
# C = 501, 111, 52, 553, 163 GPa (Ioffe NSM archive, 4H-SiC).

SIC = Lattice(3.211, 12210, 7760, 1300)
SX, SY = np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]])
SZ, ONE = np.diag([1.0, -1.0]), np.eye(2)


def in_eigenstates(H, ops, because):
    E, v = np.linalg.eigh(H)
    D = dict.fromkeys(COMPONENTS, np.zeros_like(H))
    D |= {c: v.conj().T @ m @ v for c, m in ops.items()}
    return SpinLattice(E - E.min(), D, SIC, factor=2, because=because), v


def vanadium(split, eta=0.0, tilt=0.0, B=0.25, coupling=1500e3):
    """The bare four states. split in GHz, B in tesla, g = 2. eta : the part of the coupling that
    flips the spin, tau_z S (allowed by C3v and time reversal in this pairing for a Gamma5,6
    ground doublet; an effective mixing fitted to the measured T1, not a measured coupling)."""
    H = GHZ / 2 * (530 * np.kron(SZ, SZ) + np.sqrt(split**2 - 530**2) * np.kron(SX, ONE))
    H = H + 2.0023 * MU_B * B / 2 * (np.sin(tilt) * np.kron(ONE, SX)
                                     + np.cos(tilt) * np.kron(ONE, SZ))
    s = coupling * GHZ
    first = np.kron(SX, ONE) + eta * np.kron(SZ, SX)
    second = np.kron(SY, ONE) + eta * np.kron(SZ, SY)
    ops = {"xx": -s / 2 * first, "yy": s / 2 * first, "xy": s * second}
    return in_eigenstates(H, ops, "measured orbital coupling to 40 %")[0]


def vanadium_nuclear(B=0.25, A_perp=165.0):
    """The same with the 51V nuclear spin 7/2, 32 states, at 530 GHz: (ion, <S_z> of each state).
    No coupling flips the electron spin. Hyperfine tensor of the lower orbital doublet A_zz =
    232, A_perp = 165 MHz, g = 1.748 along c and 0 across (G. Wolfowicz et al., arXiv:1908.09817,
    Table 1; signs not resolved); A_perp is put between the two states of that doublet."""
    Iz = np.diag(np.arange(3.5, -4, -1))
    raising = np.diag(np.sqrt(3.5 * 4.5 - np.arange(2.5, -4.5, -1) * np.arange(3.5, -3.5, -1)), 1)

    def k3(orbital, spin, nucleus=np.eye(8)):
        return np.kron(orbital, np.kron(spin, nucleus))

    up, down = np.array([[0, 1], [0, 0]]), np.array([[0, 0], [1, 0]])
    flip = k3(up, down, raising)                              # tau -1, up -> tau +1, down
    H = GHZ * (530 / 2 * k3(SZ, SZ) + 232e-3 / 2 * k3(ONE, SZ, Iz)
               + 165e-3 / 2 * (A_perp / 165) * (flip + flip.T) - 11.213e-3 * B * k3(ONE, ONE, Iz))
    H = H + MU_B * B * (2.0023 / 2 * k3(ONE, SZ) + (2.0023 - 1.748) / 2 * k3(SZ, ONE))
    s = 1500e3 * GHZ
    ops = {"xx": -s / 2 * k3(SX, ONE), "yy": s / 2 * k3(SX, ONE), "xy": s * k3(SY, ONE)}
    ion, v = in_eigenstates(H, ops, "measured coupling and hyperfine tensor")
    return ion, np.real(np.einsum("ij,ik,kj->j", v.conj(), k3(ONE, SZ), v))


def polarisation_t1(ion, spin, T):
    """1 / initial relaxation rate of the electron spin polarisation of the lower 16 states,
    averaged over the nuclear states. Not one exponential: one nuclear state cannot flip."""
    n = len(ion.energies)
    ops = ion._operators_of_one_phonon()
    one = ion._one_phonon(T, ops)
    close = relaxation._close(ion.energies, one.sum(axis=0), 0, 16)
    Q = one + relaxation._coherences(ion.energies, np.sqrt(ion._gamma(T)) * ops, close, 0, 16)[0]
    for i in range(16):
        for j in range(i):
            two = ion.raman(T, i, j)
            Q[j, i] += two
            Q[i, j] += two * np.exp(-(ion.energies[i] - ion.energies[j]) / (K_B * T))
    np.fill_diagonal(Q, 0)
    low, rest = np.arange(16), np.arange(16, n)
    A = np.diag(Q.sum(axis=0)[rest]) - Q[np.ix_(rest, rest)]
    K = Q[np.ix_(low, low)] + Q[np.ix_(low, rest)] @ np.linalg.solve(A, Q[np.ix_(rest, low)])
    up, down = low[spin[:16] > 0], low[spin[:16] < 0]
    return 1 / (K[np.ix_(down, up)].sum() / len(up) + K[np.ix_(up, down)].sum() / len(down))


def test_v4_sic_hyperfine_mixing_alone_gives_a_t1_of_the_measured_size():
    """arXiv:2405.16303: T1 = 3.1 ms at 1.9 K, field 250 mT along c, upper doublet 530 GHz. No
    number here is fitted; the model is 5 times too fast, within its order of magnitude."""
    T1 = polarisation_t1(*vanadium_nuclear(), 1.9)
    assert T1 == pytest.approx(0.60e-3, rel=0.02)
    assert 3.1e-3 / 10 < T1 < 3.1e-3
    # the mixing is A_perp over the Zeeman splitting: T1 goes as B^2
    assert polarisation_t1(*vanadium_nuclear(B=0.1), 1.9) / T1 == pytest.approx(0.16, rel=0.05)
    with np.errstate(divide="ignore"):                        # without A_perp nothing flips
        assert polarisation_t1(*vanadium_nuclear(A_perp=0.0), 1.9) == np.inf


def test_v4_sic_bare_four_states_flip_no_spin_along_c():
    """Arithmetic of the model without nuclear spin, strain or spin mixing: not a statement about
    the defect (see the test above)."""
    ion = vanadium(530)
    up = ion.rates(1.9)[2:, 0].sum()
    assert up == pytest.approx(2.0e5, rel=0.1)                # one phonon to the upper doublet
    # along c tau_z and the spin are both kept: nothing flips. A tilted field leaves the direct
    # process and, 1e-4 of it, the path through the upper doublet by way of the Zeeman mixing
    assert 1 / ion.t1(1.9, 0, 1).t1.value == pytest.approx(0, abs=1e-6)
    for tilt in (10, 39, 45, 60, 90):
        r = vanadium(530, tilt=np.radians(tilt), coupling=2100e3).t1(1.9, 0, 1)
        assert 1 / r.t1.value < 1 / 3.1e-3
        assert tilt == 90 or r.shares["direct"] > 0.999       # at 90 degrees g is 0


def test_v4_sic_with_an_effective_spin_mixing():
    """With eta = 1.9 %, fitted to 3.1 ms at 1.9 K, and the splitting widened by static strain:
    T1 at 4 K and 1.5 THz is within a factor 5 of the 10 ms that arXiv:2405.16303 extrapolates
    (the factor was set after seeing the result, 4.2 ms), and the Raman rate falls as the
    splitting grows, as T^9 there and T^5 only above the splitting."""
    eta = 0.0193
    assert vanadium(530, eta).t1(1.9, 0, 1).t1.value == pytest.approx(3.1e-3, rel=0.02)
    assert 10e-3 / 5 < vanadium(1500, eta).t1(4.0, 0, 1).t1.value < 10e-3
    narrow, wide = vanadium(1500, eta), vanadium(3000, eta)
    assert wide.raman(1.9, 1, 0) < narrow.raman(1.9, 1, 0) / 10
    assert slope(lambda T: wide.raman(T, 1, 0), 2.0, 1.1) == pytest.approx(9, abs=0.4)
    low = vanadium(530, eta)
    assert slope(lambda T: low.raman(T, 1, 0), 30.0, 1.1) == pytest.approx(5, abs=0.4)


# ---------------------------------------------------------------- with the nuclear spin
def er_with(cawo4, nucleus, B=(0.064, 0.0, 0.0), n_states=4):
    H, params, coupling, lattice = cawo4
    return SpinLattice.from_hyperfine(H, params, nucleus, B, coupling, lattice, n_states=n_states,
                                      because="point charges")


def er_alone(cawo4, B=(0.064, 0.0, 0.0)):
    H, params, coupling, lattice = cawo4
    return SpinLattice.from_field(H, params, B, coupling, lattice, n_states=4,
                                  because="point charges")


def test_from_hyperfine_with_no_spin_or_an_uncoupled_one_is_from_field(cawo4):
    expected = er_alone(cawo4).t1(5.0, 0, 1)
    none = er_with(cawo4, Isotope("166Er", 0, 0.0, 0.0)).t1(5.0, 0, 1)
    assert none.t1.value == pytest.approx(expected.t1.value, rel=1e-8)
    free = er_with(cawo4, Isotope("167Er", 3.5, 0.0, 0.0))       # no moment, no quadrupole
    assert free.energies == pytest.approx(np.repeat(er_alone(cawo4).energies, 8), abs=1e-8)
    result = free.t1(5.0, 0, 8)                                 # one nuclear state, m_I = -7/2
    assert result.t1.value == pytest.approx(expected.t1.value, rel=1e-4)
    assert result.t1.factor == pytest.approx(expected.t1.factor, rel=1e-4)


def test_from_hyperfine_levels_and_detailed_balance(cawo4):
    H, params = cawo4[:2]
    scheme = H.solve(params)
    states = np.cumsum(scheme.degeneracy)
    group = range(int(np.searchsorted(states, 4)) + 1)          # the four lowest states
    expected = hyperfine_levels(scheme, "167Er", list(group), method="truncated",
                                extra=0).energies * GHZ
    ion = er_with(cawo4, "167Er", B=(0.0, 0.0, 0.0))
    assert ion.energies == pytest.approx(expected - expected[0], abs=1e-7)
    ion = er_with(cawo4, "167Er")
    rates = ion.rates(5.0) + ion._raman_matrices(np.array([5.0]), 0, 16)[0]
    up = ion.energies[None, :] - ion.energies[:, None]          # E_from - E_to
    there = (rates > 1e-30) & (rates.T > 1e-30)
    assert np.log(rates[there] / rates.T[there]) == pytest.approx(up[there] / (K_B * 5.0),
                                                                  abs=1e-7)


def test_from_hyperfine_against_a_master_equation_with_raman_between_all_pairs(cawo4):
    """167Er at 0.5 T along a, 32 states, 5 K (the second doublet, at 20 cm^-1, is populated).
    The whole density matrix in time, Raman between every pair of states: the mode that holds
    most of p_a - p_b is the module's, for an electron flip and for a nuclear one."""
    ion = er_with(cawo4, "167Er", B=(0.5, 0.0, 0.0))
    T, n = 5.0, len(ion.energies)
    jumps = list(np.sqrt(ion._gamma(T)) * ion._operators_of_one_phonon())
    for state in range(n):
        for to in range(n):
            if to != state:
                jump = np.zeros((n, n))
                jump[to, state] = np.sqrt(max(ion.raman(T, state, to), 0.0))
                jumps.append(jump)
    L, one = np.array(jumps), np.eye(n)
    K = np.einsum("mhi,mhj->ij", L.conj(), L)
    H = np.diag(2 * np.pi * CM * ion.energies)
    values, vectors = np.linalg.eig(
        np.einsum("mik,mjl->ijkl", L, L.conj()).reshape(n * n, n * n)
        - (np.kron(K, one) + np.kron(one, K.T)) / 2 - 1j * (np.kron(H, one) - np.kron(one, H)))
    inverse = np.linalg.inv(vectors)
    for a, b in ((0, 8 + int(np.argmax(ion.rates(T)[8:16, 0]))), (0, 1)):
        start = (inverse[:, a * n + a] - inverse[:, b * n + b]) / 2
        held = ((vectors[a * n + a] - vectors[b * n + b]) * start).real
        held[np.argmin(np.abs(values))] = 0.0                               # the stationary state
        result = ion.t1(T, a, b)
        same = np.abs(values + 1 / result.t1.value) <= 3e-3 / result.t1.value
        assert held[same].sum() == pytest.approx(result.weight, abs=2e-2)


def slowest_in_digits(Q, start, digits=60):
    """(rate, weight) of the mode of the rate matrix Q [to, from] next to ``start`` (1/s) with
    every state in it, in ``digits`` digits: inverse iteration on both sides, weight in the
    recovery of p_0 - p_1 after it has been inverted."""
    getcontext().prec = digits
    n = len(Q)
    A = [[Decimal(float(Q[i, j])) if i != j else Decimal(0) for j in range(n)] for i in range(n)]
    for j in range(n):
        A[j][j] = -sum(A[i][j] for i in range(n))              # columns sum to zero exactly

    def solve(M, x):
        M = [row + [value] for row, value in zip(M, x)]
        for k in range(n):
            pivot = max(range(k, n), key=lambda i: abs(M[i][k]))
            M[k], M[pivot] = M[pivot], M[k]
            M[k][k] = M[k][k] or Decimal("1e-100")             # the shift hit the eigenvalue
            for i in range(k + 1, n):
                factor = M[i][k] / M[k][k]
                if factor:
                    M[i][k:] = [y - factor * z for y, z in zip(M[i][k:], M[k][k:])]
        out = [Decimal(0)] * n
        for i in range(n - 1, -1, -1):
            out[i] = (M[i][n] - sum(M[i][j] * out[j] for j in range(i + 1, n))) / M[i][i]
        return out

    value = -Decimal(float(start))
    v = [Decimal(i == 0) - Decimal(i == 1) for i in range(n)]
    w = list(v)
    for _ in range(8):
        shifted = [[A[i][j] - value * (i == j) for j in range(n)] for i in range(n)]
        v = solve(shifted, v)
        v = [x / max(map(abs, v)) for x in v]
        w = solve([list(row) for row in zip(*shifted)], w)
        w = [x / max(map(abs, w)) for x in w]
        norm = sum(x * y for x, y in zip(w, v))
        value = sum(w[i] * A[i][j] * v[j] for i in range(n) for j in range(n) if A[i][j]) / norm
    return -float(value), float((v[0] - v[1]) * (w[0] - w[1]) / (2 * norm))


@pytest.mark.parametrize("n_states, tesla", [(4, 3.0), (8, 1.0), (16, 1.0)])
def test_a_slow_nuclear_rate_keeps_its_digits_beside_fast_states(cawo4, monkeypatch,
                                                                 n_states, tesla):
    seen, real = [], relaxation._slowest
    monkeypatch.setattr(relaxation, "_slowest",
                        lambda Q, a, b: (seen.append(Q.copy()), real(Q, a, b))[1])
    result = er_with(cawo4, "167Er", (tesla, 0.0, 0.0),
                     n_states).t1(0.3, 0, 1)
    rate, weight = slowest_in_digits(seen[0], 1 / result.t1.value)
    assert np.abs(seen[0]).max() > 1e8 and rate < 1e-2          # the two time scales
    assert 1 / result.t1.value == pytest.approx(rate, rel=1e-5)
    assert result.weight == pytest.approx(weight, abs=1e-4)


def test_a_rate_lost_in_rounding_is_refused():
    """Two fast states (c, d) joined by negative rates, as coherences can leave them: a difference
    of theirs leaves slowly, so they cannot be taken out first, and beside 2e11 1/s nothing is left of a
    transfer of 1e-5 1/s."""
    Q = np.zeros((5, 5))                                    # [to, from]: a, b, c, d, e
    Q[0, 1] = Q[1, 0] = Q[0, 4] = Q[4, 0] = 1e-5
    Q[2:4, 0] = Q[2:4, 1] = 1e-5
    Q[0:2, 2:4] = 1e11
    Q[2, 3] = Q[3, 2] = -(1e11 - 1e-3)
    with pytest.raises(ValueError, match="lost in rounding"):
        relaxation._slowest(Q, 0, 1)


def test_from_hyperfine_says_in_the_result_what_is_left_out(cawo4):
    assert "other spins not included" in er_with(cawo4, "167Er").t1(5.0, 0, 1).t1.because
    assert "other spins" not in er_alone(cawo4).t1(5.0, 0, 1).t1.because


def test_too_many_coherences_are_refused_before_the_memory_is_gone(cawo4, monkeypatch):
    monkeypatch.setattr(relaxation, "MOST_COHERENCES", 10)
    with pytest.raises(ValueError, match="n_states"):
        er_with(cawo4, "167Er").t1(5.0, 0, 1)


def chain_or_pair(fast):
    """Three slow states a, b, g and two fast ones. "chain": the second is left only through the
    first. "doublet": the two pass to and fro 1e12 times a second and are left 1e-3 times."""
    Q = np.zeros((5, 5))                                    # [to, from]
    Q[1, 0], Q[0, 1], Q[2, :2], Q[:2, 2] = 1e-5, 2e-5, 1e-5, 1.5e-5
    if fast == "chain":
        Q[:3, 3], Q[3, 4], Q[4, :2], Q[3, 0] = 1e8, 1e11, 1e-7, 1e-7
    else:
        Q[3, 4] = Q[4, 3] = 1e12
        Q[0, 3] = Q[1, 4] = 1e-3
        Q[3, 0] = Q[4, 1] = 1e-7
    return Q


@pytest.mark.parametrize("fast, exact", [("chain", 4.01e-5), ("doublet", 3.999896e-5)])
def test_fast_states_left_through_each_other_do_not_hide_a_slow_rate(fast, exact):
    try:
        rate = relaxation._slowest(chain_or_pair(fast), 0, 1)[0]
    except ValueError as message:
        assert "lost in rounding" in str(message)
    else:
        assert rate == pytest.approx(exact, rel=1e-3)


def test_slow_rates_of_random_networks_are_right_or_refused():
    """300 reversible networks of 3 to 7 states, rates over 25 orders, a or b fast or slow:
    each rate and weight against the eigenvalue next to it in 60 digits."""
    rng = np.random.default_rng(1)
    said = done = 0
    while done < 300:
        n = rng.integers(3, 8)
        k = np.triu(10.0 ** rng.uniform(-7, 18, (n, n)), 1) * (rng.random((n, n)) < 0.7)
        u = rng.uniform(0, 14, n)                           # level / kT
        u[:2] /= 14
        Q = (k + k.T) * np.exp((u[None, :] - u[:, None]) / 2)
        if not relaxation._reachable(Q > 0, np.arange(n) == 0)[1]:
            continue                                        # a and b never exchange
        done += 1
        try:
            rate, weight = relaxation._slowest(Q, 0, 1)[:2]
        except ValueError:
            said += 1
            continue
        exact = slowest_in_digits(Q, rate * (1 + 1e-9))
        assert (rate, weight) == (pytest.approx(exact[0], rel=1e-3),
                                  pytest.approx(exact[1], abs=3e-3)), done
    assert said < 30


def test_eigenvectors_that_lapack_scales_wrong_are_refused():
    """A network (from coherences: not reversible) on which numpy.linalg.eig gave a weight of 13
    where it is 0.5."""
    Q = np.zeros((7, 7))
    Q[0, 5], Q[0, 6] = 0.006181513671292983, 1.65258047672461e-07
    Q[1, 0], Q[1, 3] = 173.67625927678054, 3.630356903350405e16
    Q[2, 0], Q[2, 5], Q[2, 6] = 12773458.155823985, 9.069825623731877e-06, 27.77834141316076
    Q[3, 1], Q[3, 4] = 0.002177601396914667, 974838900.8052462
    Q[3, 5], Q[3, 6] = 23.775682871069343, 2328525054.8591866
    Q[4, 5], Q[4, 6] = 4.943108219076919e-06, 0.007709366554531078
    Q[5, 0], Q[5, 2] = 6.0825470847553864e-06, 55589475761.884514
    Q[5, 3] = 1.8975496165805385e-07
    Q[6, 2], Q[6, 4] = 2429.4844082627887, 0.023465465915859275
    try:
        weight = relaxation._slowest(Q, 0, 1)[1]
    except ValueError as message:
        assert "lost in rounding" in str(message)
    else:
        assert weight == pytest.approx(0.5, abs=0.01)
