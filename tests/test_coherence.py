"""The echo decay by the host nuclei: exact small baths, published values, another program, limits.

Every exact reference here builds its own Hamiltonians and propagates the whole bath."""
import logging
from dataclasses import replace
from math import pi

import numpy as np
import pytest
from scipy.constants import h as PLANCK
from scipy.constants import mu_0, physical_constants

from starkfield import Hamiltonian, Ion, coherence, free_ion
from starkfield.coherence import NuclearEcho, nuclear_echo
from starkfield.field import convert
from starkfield.hyperfine import Isotope, SpinHamiltonian, SpinSystem, hyperfine_levels, isotope
from starkfield.nuclei import EchoModulation, HostNucleus, with_nuclei

MU_B_J = physical_constants["Bohr magneton"][0]
MU_N_J = physical_constants["nuclear magneton"][0]
G_ER = np.diag([8.38, 8.38, 1.247])                  # Er3+:CaWO4, arXiv:2106.14974


def doublet(g) -> SpinSystem:
    return SpinHamiltonian.from_tensors(g=g, I=0).system()


def in_plane(size, angle) -> np.ndarray:
    """A field of ``size`` tesla in the ab plane, ``angle`` degrees from a."""
    return size * np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle)), 0.0])


def scheelite(radius, abundance=0.145) -> list[HostNucleus]:
    """183W around a calcium site of CaWO4 (a = 5.2429, c = 11.3737 angstrom, Hazen et al.,
    J. Phys. Chem. Solids 46, 253, 1985). Seen from Ca at 4b, W at 4a of I41/a is a body-centred
    tetragonal lattice with two points; the oxygen positions do not enter."""
    a, c = 5.2429, 11.3737
    basis = np.array([[0, 0, .5], [0, .5, .25]])
    basis = np.vstack([basis, basis + .5])
    n = [int(radius / a) + 2, int(radius / a) + 2, int(radius / c) + 2]
    cells = np.stack(np.meshgrid(*[np.arange(-k, k + 1) for k in n], indexing="ij"), -1)
    r = ((cells.reshape(-1, 1, 3) + basis).reshape(-1, 3)) * [a, a, c]
    size = np.linalg.norm(r, axis=1)
    keep = np.flatnonzero((size <= radius) & (size > 0.1))
    keep = keep[np.argsort(size[keep], kind="stable")]
    w = replace(isotope("183W"), abundance=abundance)
    return [HostNucleus(w, r[k], abundance) for k in keep]


def diamond_like(a, name, radius) -> list[HostNucleus]:
    """The positions of the diamond structure (cube edge a) around one of them."""
    fcc = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
    basis = np.vstack([fcc, fcc + .25])
    n = int(radius / a) + 2
    cells = np.stack(np.meshgrid(*[np.arange(-n, n + 1)] * 3, indexing="ij"), -1)
    r = (cells.reshape(-1, 1, 3) + basis).reshape(-1, 3) * a
    size = np.linalg.norm(r, axis=1)
    keep = np.flatnonzero((size <= radius) & (size > 0.1))
    keep = keep[np.argsort(size[keep], kind="stable")]
    spin = isotope(name)
    return [HostNucleus(spin, r[k], spin.abundance) for k in keep]


# ---------------------------------------------------------------- the reference written here

def spin(I) -> list[np.ndarray]:
    """I_x, I_y, I_z, m descending (the order does not matter for a trace)."""
    m = I - np.arange(round(2 * I) + 1)
    up = np.diag(np.sqrt(I * (I + 1) - m[1:] * (m[1:] + 1)), 1)
    return [(up + up.T) / 2, (up - up.T) / 2j, np.diag(m)]


def dipole(r) -> np.ndarray:
    size = np.linalg.norm(r)
    n = r / size
    return mu_0 / (4 * pi) * (3 * np.outer(n, n) - np.eye(3)) / (size * 1e-10) ** 3


def state_and_tensor(ion: SpinSystem, state, B):
    """The moment (J/T) of a state and M_ab = sum <s|dH_a|j><j|dH_b|s>/(E_s - E_j)."""
    H1 = [np.asarray(h) for h in ion.H1]
    energies, vectors = np.linalg.eigh(np.asarray(ion.H0) + sum(b * h for b, h in zip(B, H1)))
    s = vectors[:, state]
    moment = -np.array([(s.conj() @ h @ s).real for h in H1]) * PLANCK * 1e9
    M = np.zeros((3, 3), complex)
    for j in range(len(energies)):
        if j != state:
            row = np.array([s.conj() @ h @ vectors[:, j] for h in H1])
            M += np.outer(row, row.conj()) / (energies[state] - energies[j])
    return moment, M


def whole_bath(ion, states, B, nuclei, times, pulses=1) -> np.ndarray:
    """The echo of all the nuclei propagated together: two pulses (times = 2 tau) or, with
    ``pulses`` = n, the pi pulses at t (k - 1/2)/n."""
    sizes = [round(2 * n.isotope.I) + 1 for n in nuclei]
    spins = []
    for k, n in enumerate(nuclei):
        left, right = np.eye(int(np.prod(sizes[:k]))), np.eye(int(np.prod(sizes[k + 1:])))
        spins.append([np.kron(np.kron(left, s), right) for s in spin(n.isotope.I)])
    U = []
    for state in states:
        moment, M = state_and_tensor(ion, state, B)
        H = 0
        for k, one in enumerate(nuclei):
            g = one.isotope.g_n
            own = MU_N_J * g * dipole(one.position)                 # tesla per unit of I
            field = B + dipole(one.position) @ moment
            H = H - MU_N_J * g / (PLANCK * 1e9) * sum(field[a] * spins[k][a] for a in range(3))
            N = own @ M @ own
            if one.Q is not None:
                N = N + one.Q
            H = H + sum(N[a, b] * spins[k][a] @ spins[k][b] for a in range(3) for b in range(3))
            for j, two in enumerate(nuclei[:k]):
                h = two.isotope.g_n
                C = -MU_N_J**2 * g * h / (PLANCK * 1e9) * dipole(one.position - two.position)
                C = C + own @ (2 * M.real) @ (MU_N_J * h * dipole(two.position))
                H = H + sum(C[a, b] * spins[k][a] @ spins[j][b] for a in range(3) for b in range(3))
        U.append(np.linalg.eigh(H))
    out = []
    for t in times:
        s = t / (2 * pulses)
        segments = [s] + [2 * s] * (pulses - 1) + [s]
        ends = []
        for first in (0, 1):                        # the branch that starts in a, in b
            end = np.eye(len(U[0][0]))
            for k, dt in enumerate(segments):
                w, v = U[(first + k) % 2]
                end = (v * np.exp(-2j * pi * 1e9 * w * dt)) @ (v.conj().T @ end)
            ends.append(end)
        out.append(np.vdot(ends[1], ends[0]).real / len(ends[0]))
    return np.array(out)


def all_of(nuclei) -> list[HostNucleus]:
    return [replace(n, abundance=1.0) for n in nuclei]


def scattered(names, radius=(3.0, 6.0), seed=3) -> list[HostNucleus]:
    rng = np.random.default_rng(seed)
    out = []
    for name in names:
        r = rng.normal(size=3)
        out.append(HostNucleus(name, rng.uniform(*radius) * r / np.linalg.norm(r)))
    return out


# ---------------------------------------------------------------- against exact propagation

def test_order_of_all_nuclei_is_exact_for_spin_half():
    nuclei = scattered(["19F", "1H", "183W", "29Si", "19F", "1H"])
    ion, B = doublet(G_ER), np.array([0.05, 0.02, 0.03])
    times = np.linspace(0, 3e-4, 13)
    out = nuclear_echo(ion, 0, 1, B, nuclei, times, order=6, r_pair=100.0, occupations=1)
    exact = whole_bath(ion, (0, 1), B, nuclei, times)
    assert np.abs(exact - 1).max() > 0.1                    # something happens
    assert out.curve == pytest.approx(exact, abs=1e-9)
    two = nuclear_echo(ion, 0, 1, B, nuclei, times, order=2, r_pair=100.0, occupations=1)
    assert np.abs(two.curve - exact).max() > 1e-9           # and order 2 is not yet exact


def test_order_of_all_nuclei_is_exact_for_spin_seven_halves():
    rng = np.random.default_rng(5)
    nuclei = []
    for one in scattered(["51V", "51V", "51V"], radius=(3.0, 4.5), seed=11):
        q = rng.normal(size=(3, 3)) * 5e-5                  # GHz, a quadrupole tensor per site
        nuclei.append(replace(one, Q=q + q.T - 2 * np.trace(q) / 3 * np.eye(3)))
    ion, B = doublet(G_ER), np.array([0.04, 0.01, 0.02])
    times = np.array([0, 1e-6, 7e-6, 3e-5, 1e-4])
    out = nuclear_echo(ion, 0, 1, B, nuclei, times, order=3, r_pair=100.0, occupations=1)
    exact = whole_bath(ion, (0, 1), B, nuclei, times)
    assert np.abs(exact - 1).max() > 0.1
    assert out.curve == pytest.approx(exact, abs=1e-9)


@pytest.mark.parametrize("pulses", [2, 3, 4])
def test_cpmg_of_all_nuclei_is_exact_for_spin_half(pulses):
    nuclei = scattered(["19F", "1H", "183W", "29Si", "19F", "1H"])
    ion, B = doublet(G_ER), np.array([0.05, 0.02, 0.03])
    times = np.linspace(0, 6e-4, 13)
    run = dict(r_pair=100.0, occupations=1, pulses=pulses)
    out = nuclear_echo(ion, 0, 1, B, nuclei, times, order=6, **run)
    exact = whole_bath(ion, (0, 1), B, nuclei, times, pulses)
    hahn = whole_bath(ion, (0, 1), B, nuclei, times)
    assert np.abs(exact - hahn).max() > 0.05                # the pulses change the echo
    assert out.curve == pytest.approx(exact, abs=1e-9)
    two = nuclear_echo(ion, 0, 1, B, nuclei, times, order=2, **run)
    assert np.abs(two.curve - exact).max() > 1e-9
    # the ion free to flip instead of frozen: third order through the ion is what differs
    assert np.abs(full_echo(ion, (0, 1), B, nuclei, times, pulses) - exact).max() < 1e-3


@pytest.mark.parametrize("N, allowed", [(4, 1e-4), (6, 1e-3), (8, 1e-3), (10, 1e-3)])
def test_order_two_against_the_whole_bath_of_a_real_crystal(N, allowed):
    """The N nearest 183W of CaWO4, all present, 67 mT: what order 2 misses of the exact echo of
    this closed bath."""
    nuclei = all_of(scheelite(8.0)[:N])
    ion, B = doublet(G_ER), in_plane(0.067, 47)
    times = np.linspace(0, 4e-3, 41)
    out = nuclear_echo(ion, 0, 1, B, nuclei, times, order=2, r_pair=100.0, occupations=1)
    exact = whole_bath(ion, (0, 1), B, nuclei, times)
    missed = np.abs(out.curve - exact).max()
    print(f"N = {N}: order 2 misses at most {missed:.2g}; exact echo down to {exact.min():.2g}")
    assert missed < allowed


def dressed_echo(ion, states, B, nuclei, times) -> np.ndarray:
    """The echo from the exact Hamiltonians of the states a and b: the ion and the nuclei are
    diagonalised together and the levels of each state folded back onto the nuclei alone."""
    system = with_nuclei(ion, nuclei)
    energies, vectors = np.linalg.eigh(system.hamiltonian(B))
    m = system.dim // ion.dim
    ion_energies, ion_states = np.linalg.eigh(ion.hamiltonian(B))
    U = []
    for state in states:
        onto = np.kron(ion_states[:, state].conj(), np.eye(m))          # <s| on the ion
        parts = onto @ vectors
        mine = np.sort(np.argsort(np.sum(np.abs(parts) ** 2, axis=0))[-m:])
        u, _, vt = np.linalg.svd(parts[:, mine])
        turn = u @ vt                                    # nearest unitary (Loewdin)
        U.append((energies[mine] - ion_energies[state], turn))
    out = []
    for t in times:
        a, b = ((v * np.exp(-2j * pi * 1e9 * w * t / 2)) @ v.conj().T for w, v in U)
        out.append(np.vdot(a @ b, b @ a).real / m)
    return np.array(out)


@pytest.mark.parametrize("quadratic", ["spin", "plain"])
def test_the_second_order_holds_the_quadratic_term_of_the_ion(quadratic):
    """g along the field only, so no nucleus mixes the two states by it: the whole second order is
    the ion's own quadratic term (Y_xxz B_x B_x S_z, or B X B). One 2H (I = 1) and two near protons
    against the exact echo of the ion and the nuclei together: without that term off by up to 0.29."""
    Y = np.zeros((3, 3, 3))
    Y[0, 0, 2] = 50.0
    term = {"spin": dict(quadratic_spin=Y), "plain": dict(quadratic=np.diag([50.0, 20.0, 0.0]))}
    ion = SpinSystem.from_tensors(g=np.diag([0.0, 0, 2]), **term[quadratic])
    B, times = np.array([0.0, 0, 0.1]), np.linspace(0, 4e-3, 81)
    for name, where in (("2H", [(2.5, 0, 1)]), ("1H", [(2.0, 0, 0), (0, 2.2, 1)])):
        nuclei = [HostNucleus(isotope(name), np.array(r, float)) for r in where]
        out = nuclear_echo(ion, 0, 1, B, nuclei, times, order=2, r_pair=100.0, occupations=1)
        assert out.curve == pytest.approx(dressed_echo(ion, (0, 1), B, nuclei, times), abs=1e-7)


def test_the_second_order_of_a_rare_earth_holds_the_levels_folded_into_it():
    """Er3+ as hyperfine_levels gives it by second order keeps the other crystal-field levels in H2.
    Two protons 4 angstrom away, against the exact echo of that same ion: off by 0.054 without H2 in
    the second order of the coupling, by 0.0042 with it. The bound follows what was found: it guards
    against change and does not show accuracy."""
    field = convert({"A20": 231.0, "A40": -90.0, "A44": 852.0, "A60": -0.6, "A64": 396.0,
                     "A6-4": 75.0}, "ar", "starkfield")               # Er3+:CaWO4, Bernal
    scheme = Hamiltonian(Ion("Er3+")).solve({**free_ion("Er3+"), **field})
    B, times = in_plane(0.067, 47), np.linspace(0, 4e-3, 81)
    ion = hyperfine_levels(scheme, "166Er", levels=(0,), B=B, method="second-order").system
    nuclei = [HostNucleus(isotope("1H"), np.array(r, float)) for r in ((4.0, 0, 0), (0, 4.2, 1))]
    out = nuclear_echo(ion, 0, 1, B, nuclei, times, order=2, r_pair=100.0, occupations=1)
    assert np.abs(out.curve - dressed_echo(ion, (0, 1), B, nuclei, times)).max() < 0.01


def full_echo(ion, states, B, nuclei, times, pulses=1) -> np.ndarray:
    """The echo with the ion free to flip: ideal pulses on its states a and b, and exact evolution
    of ion and nuclei together."""
    system = with_nuclei(ion, nuclei)
    energies, vectors = np.linalg.eigh(system.hamiltonian(B))
    m = system.dim // ion.dim
    kets = np.linalg.eigh(ion.hamiltonian(B))[1]
    a, b = (np.kron(kets[:, [state]], np.eye(m)) for state in states)
    pulse = np.eye(system.dim) - a @ a.conj().T - b @ b.conj().T + a @ b.conj().T + b @ a.conj().T
    out = []
    for t in times:
        U, U2 = ((vectors * np.exp(-2j * pi * 1e9 * energies * t / k)) @ vectors.conj().T
                 for k in (2 * pulses, pulses))
        end = U @ (a + b)
        for k in range(pulses):
            end = (U2 if k < pulses - 1 else U) @ (pulse @ end)
        out.append(np.vdot(b.conj().T @ end, a.conj().T @ end).real / m)
    return np.array(out)


def test_second_order_against_ion_and_nuclei_diagonalised_together(monkeypatch):
    """At 3 mT two protons and two 19F near an ion with g = 8.38 couple more through the ion than
    directly, and each is moved by its own second order. The expansion at full order with both
    stays near the exact echo; without the coupling through the ion, or without either, not."""
    nuclei = scattered(["19F", "19F", "1H", "1H"], radius=(4.5, 6.0), seed=2)
    ion, B = doublet(G_ER), in_plane(0.003, 30)
    times = np.linspace(0, 6e-4, 61)
    exact = dressed_echo(ion, (0, 1), B, nuclei, times)
    run = dict(order=4, r_pair=100.0, occupations=1)
    with_both = nuclear_echo(ion, 0, 1, B, nuclei, times, **run)
    monkeypatch.setattr(coherence._Bath, "through", lambda self, i, j, side: 0)
    alone_only = nuclear_echo(ion, 0, 1, B, nuclei, times, **run)
    monkeypatch.setattr(coherence._Bath, "alone", lambda self, i, side: 0)
    neither = nuclear_echo(ion, 0, 1, B, nuclei, times, **run)
    near, half, far = (np.abs(x.curve - exact).max() for x in (with_both, alone_only, neither))
    print(f"off the exact echo by {near:.2g} with the second order, {half:.2g} without the coupling "
          f"through the ion, {far:.2g} without either; rms {1e9 * with_both.through_ion:.0f} Hz "
          f"through, {1e9 * with_both.direct:.0f} Hz direct")
    assert with_both.through_ion > with_both.direct
    assert near < 0.006 and far > 0.05 and half > 3 * near


RHOMBIC = np.array([[3.1, 0.8, -0.5], [0.8, 6.4, 1.1], [-0.5, 1.1, 1.7]])


@pytest.mark.parametrize("name, g, mT, seed", [("19F", G_ER, 3, 1), ("1H", RHOMBIC, 3, 4),
                                               ("51V", RHOMBIC, 5, 6)])
def test_one_nucleus_is_right_to_second_order(name, g, mT, seed):
    """Order 1 against the ion and the nucleus diagonalised together; EchoModulation, with the
    first order alone, is much farther off."""
    nuclei = scattered([name], radius=(3.0, 3.5), seed=seed)
    ion, B = doublet(g), 1e-3 * mT * np.array([0.5, 0.3, 0.81])
    times = np.linspace(0, 2e-5, 201)
    exact = dressed_echo(ion, (0, 1), B, nuclei, times)
    ours = np.abs(nuclear_echo(ion, 0, 1, B, nuclei, times, order=1, occupations=1).curve - exact)
    frozen = np.abs(EchoModulation(ion, 0, 1, B, nuclei).two_pulse(times / 2) - exact)
    print(f"{name}: off by {ours.max():.2g} with the second order, {frozen.max():.2g} without")
    assert ours.max() < 0.005 and frozen.max() > 10 * ours.max()


def test_a_coupling_through_the_ion_that_is_not_small_is_said(caplog):
    nuclei = scattered(["19F", "19F", "1H", "1H"], radius=(4.5, 6.0), seed=2)
    with caplog.at_level(logging.WARNING, "starkfield"):
        out = nuclear_echo(doublet(G_ER), 0, 1, in_plane(0.003, 30), nuclei, [1e-4], r_pair=50.0,
                           occupations=1)
    assert "couple through the ion" in caplog.text and "Hz rms" in caplog.text
    assert "through the ion (included)" in " ".join(repr(out).split())


# ---------------------------------------------------------------- order 1, time axis, secular

ISING = np.diag([0.0, 0.0, 8.38])       # no matrix element between its states: no second order


def test_order_one_is_the_echo_modulation_against_twice_tau():
    """Where the second order vanishes (an Ising ion) order 1 is EchoModulation."""
    nuclei = scattered(["19F", "183W", "51V", "27Al"], radius=(2.5, 4.0))
    nuclei[2] = replace(nuclei[2], Q=np.diag([-1.0, -1.0, 2.0]) * 4e-5)
    ion, B = doublet(ISING), np.array([0.01, 0.005, 0.006])
    times = np.linspace(0, 2e-5, 41)
    out = nuclear_echo(ion, 0, 1, B, all_of(nuclei), times, order=1, occupations=3)
    known = EchoModulation(ion, 0, 1, B, all_of(nuclei))
    assert out.third_order < 1e-12
    assert out.curve == pytest.approx(known.two_pulse(times / 2), abs=1e-10)
    assert np.abs(out.curve - known.two_pulse(times)).max() > 0.1     # times is 2 tau, not tau
    assert out.envelope == pytest.approx(np.ones_like(times))
    assert out.spread == pytest.approx(0)
    assert out.t2().seconds is None and "order 1" in str(out.t2())


def test_random_occupations_average_to_the_echo_modulation():
    nuclei = [replace(n, abundance=0.5) for n in scattered(["19F", "183W", "19F"], (3.0, 4.0))]
    ion, B = doublet(ISING), np.array([0.01, 0.005, 0.006])
    times = np.linspace(0, 2e-5, 21)
    out = nuclear_echo(ion, 0, 1, B, nuclei, times, order=1, occupations=4000)
    known = EchoModulation(ion, 0, 1, B, nuclei).two_pulse(times / 2)
    assert np.abs(out.curve - known).max() < 5 * out.spread.max() / np.sqrt(4000) + 1e-12


def test_what_the_secular_approximation_changes():
    """arXiv:2106.14974 drops the non-secular terms. Here that is the limit of a high field along
    the same direction: the nuclei are the same, order 1 is 1 and nothing couples through the ion.
    At the 67 mT of the experiment the echo is strongly modulated."""
    nuclei = scheelite(25.0)
    ion = doublet(G_ER)
    times = np.linspace(0, 8e-3, 81)
    run = dict(r_pair=10.0, occupations=2, seed=1)
    high = nuclear_echo(ion, 0, 1, in_plane(1000.0, 47), nuclei, times, **run)
    low = nuclear_echo(ion, 0, 1, in_plane(0.067, 47), nuclei, times, **run)
    assert np.abs(high.modulation - 1).max() < 1e-6
    assert high.through_ion < 1e-4 * high.direct
    assert low.modulation.min() < 0.7
    assert np.abs(low.curve - high.curve).max() > 0.2
    assert low.through_ion > 0.02 * low.direct


# ---------------------------------------------------------------- published values

def le_dantec(angle, radius, r_pair, occupations, times, seed=0):
    """arXiv:2106.14974, supplement 2: secular (here: 1000 T), 183W with abundance 0.145."""
    return nuclear_echo(doublet(G_ER), 0, 1, in_plane(1000.0, angle), scheelite(radius), times,
                        r_pair=r_pair, occupations=occupations, seed=seed)


@pytest.mark.slow
@pytest.mark.parametrize("angle, paper", [(47, 27.2e-3), (32, 24.7e-3)])
def test_er_cawo4_coherence_of_le_dantec(angle, paper):
    """CCE-2, bath radius 11 nm: T2 = 27.2 ms (x = 2.74) at 47 degrees, 24.7 ms at 32. The paper
    does not state its pair cut-off: 20 angstrom is where T2 has stopped falling (30 angstrom
    changes it by less than 1 %). It says one bath configuration is nearly the same as 50, so
    the printed numbers are compared within the scatter between single configurations, computed
    here. Obtained: 27.7 and 25.2 ms with 3 configurations, 1.7 and 1.9 % above the paper (single
    ones: 27.45 +- 0.59 and 25.14 +- 0.73 ms)."""
    times = np.linspace(0, 60e-3, 101)
    out = le_dantec(angle, 110.0, 20.0, 3, times)
    t2 = out.t2()
    one = [le_dantec(angle, 110.0, 20.0, 1, times, seed=s).t2().seconds for s in range(1, 9)]
    print(f"{angle} degrees: {t2}; paper {1e3 * paper} ms; single configurations "
          f"{1e3 * np.mean(one):.2f} +- {1e3 * np.std(one):.2f} ms\n{out!r}")
    assert t2.seconds == pytest.approx(paper, abs=np.std(one))
    assert t2.x == pytest.approx(2.74, abs=0.1)


def periclase(radius) -> list[HostNucleus]:
    """25Mg and 17O around a magnesium of MgO (rock salt, a = 4.217 angstrom, Sasaki et al. 1979,
    COD 1000053)."""
    fcc = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
    n = int(radius / 4.217) + 2
    cells = np.stack(np.meshgrid(*[np.arange(-n, n + 1)] * 3, indexing="ij"), -1).reshape(-1, 1, 3)
    out = []
    for name, shift in (("25Mg", 0.0), ("17O", np.array([.5, 0, 0]))):
        r = (cells + fcc + shift).reshape(-1, 3) * 4.217
        size = np.linalg.norm(r, axis=1)
        keep = np.flatnonzero((size <= radius) & (size > 0.1))
        one = isotope(name)
        out += [HostNucleus(one, r[k], one.abundance)
                for k in keep[np.argsort(size[keep], kind="stable")]]
    return out


@pytest.mark.slow
@pytest.mark.parametrize("host, plotted", [("diamond", 0.85e-3), ("Si", 1.04e-3), ("MgO", 0.85e-3)])
def test_hosts_of_kanai(host, plotted):
    """Kanai et al., arXiv:2102.02986, Fig. 1b: g = 2, 5 T, CCE-2, T2 against the total time.
    ``plotted`` is the time at which the curve of the figure crosses 1/e, read from the figure. The
    figure does not state the direction of the field; [111] is taken because it fits all three (the
    caption of Fig. 2a names [111] for the diamond structure and [001] for other structures, and
    along [001] one gets 1.0 ms for diamond and MgO, 1.8 ms for Si). The labels printed in the
    figure (0.97(12), 1.24(23), 0.90(8) ms) are higher than its own curves, for a reason that is
    not known. Cube edges: diamond, COD 9008564 (Wyckoff, Crystal Structures 1, 1963); Si, CODATA
    (physics.nist.gov, asil); MgO, COD 1000053."""
    if host == "MgO":
        nuclei, r_pair, occupations = periclase(30.0), 12.0, 16
    else:
        a, name = (3.56679, "13C") if host == "diamond" else (5.431020511, "29Si")
        nuclei = diamond_like(a, name, 12 * a if host == "diamond" else 10 * a)
        r_pair, occupations = 2.6 * a, 32
    out = nuclear_echo(doublet(2 * np.eye(3)), 0, 1, 5.0 * np.ones(3) / np.sqrt(3), nuclei,
                       np.linspace(0, 3e-3, 61), r_pair=r_pair, occupations=occupations)
    t2 = out.t2()
    print(f"{host}: {t2}; plotted {1e3 * plotted} ms\n{out!r}")
    assert t2.seconds == pytest.approx(plotted, rel=0.1)


# ---------------------------------------------------------------- another program

# PyCCE 1.1.1 (numpy 1.26.4, scipy 1.11.4), conventional CCE, second_order=False: the Hahn echo of
# the cases below. The same positions and nuclear moments were given to it. CaWO4: 2 tau =
# PYCCE_TIMES (ms); diamond: 11 times from 0 to 2 ms.
PYCCE_TIMES = np.concatenate([np.linspace(0, 0.04, 9), np.linspace(2.5, 20.0, 8)])
PYCCE = {
    "CaWO4": {1: [1.0, 0.381317, 0.081367, 0.630116, 0.90426, 0.742897, 0.203083, 0.824017,
                  0.240656, 0.883969, 0.906353, 0.984585, 0.796127, 0.6089, 0.898391, 0.740881,
                  0.205955],
              2: [1.0, 0.381317, 0.081367, 0.630116, 0.90426, 0.742897, 0.203083, 0.824017,
                  0.240656, 0.883229, 0.902237, 0.973106, 0.776905, 0.582439, 0.837746, 0.671472,
                  0.17998]},
    "diamond": {1: [1.0, 0.999998, 0.999998, 0.999997, 0.999993, 0.999997, 0.999996, 0.999992,
                    0.999991, 0.999995, 0.999998],
                2: [1.0, 0.967873, 0.755934, 0.477672, 0.240244, 0.082053, 0.021924, 0.0069,
                    0.003455, 0.00193, 0.000899]}}


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("host", ["CaWO4", "diamond"])
def test_the_same_bath_in_pycce(host, order, monkeypatch):
    """One occupation each. CaWO4: 183W around the ion, g = 2.0023, 50 mT along a, pairs up to 8
    angstrom; diamond: 13C, g = 2, 5 T along [111], 9 angstrom. PyCCE leaves the second order of
    the ion out by default, so it is left out here too. The programs differ by their physical
    constants: at 20 ms a nuclear phase of the CaWO4 case is 1e4 rad."""
    monkeypatch.setattr(coherence._Bath, "through", lambda self, i, j, side: 0)
    monkeypatch.setattr(coherence._Bath, "alone", lambda self, i, side: 0)
    if host == "CaWO4":
        every, p, g = scheelite(30.0), 0.145, 2.00231930436
        B, r_pair, times = (0.05, 0, 0), 8.0, 1e-3 * PYCCE_TIMES
    else:
        every, p, g = diamond_like(3.56679, "13C", 40.0), 0.0107, 2.0
        B, r_pair, times = 5.0 * np.ones(3) / np.sqrt(3), 9.0, np.linspace(0, 2e-3, 11)
    keep = np.random.default_rng(0).random(len(every)) < p
    nuclei = all_of([n for n, k in zip(every, keep) if k])
    assert len(nuclei) == (209 if host == "CaWO4" else 502)
    out = nuclear_echo(doublet(g * np.eye(3)), 0, 1, B, nuclei, times, order=order, r_pair=r_pair,
                       occupations=1)
    assert out.curve == pytest.approx(np.array(PYCCE[host][order]), abs=1e-4)


# ---------------------------------------------------------------- limits and invariances

def bath_of_fluorine(abundance=1.0):
    return [replace(n, abundance=abundance) for n in scattered(["19F"] * 6, (3.0, 7.0), seed=8)]


def run(nuclei, B=(0.05, 0.02, 0.03), g=G_ER, times=np.linspace(0, 2e-4, 21), **more):
    more = {"r_pair": 100.0, "occupations": 1, **more}
    return nuclear_echo(doublet(g), 0, 1, np.array(B), nuclei, times, **more)


def test_dilute_limit():
    one = run(bath_of_fluorine(), order=1)
    assert np.abs(one.curve - 1).max() > 0.05
    for p in (1e-2, 1e-3):
        out = run(bath_of_fluorine(p), occupations=20000, seed=4)
        assert np.abs(out.curve - 1).max() < 12 * p
    assert run(bath_of_fluorine(1e-12)).curve == pytest.approx(1)


def test_high_field_has_no_modulation():
    assert np.abs(run(bath_of_fluorine(), B=(50, 20, 30)).modulation - 1).max() < 1e-4
    assert np.abs(run(bath_of_fluorine()).modulation - 1).max() > 0.05


def test_a_nucleus_without_moment_changes_nothing():
    silent = HostNucleus(Isotope("silent", 0.5, 0.0, 0.0, 1.0), (1.0, 2.0, 2.0))
    base = run(bath_of_fluorine())
    more = run(bath_of_fluorine() + [silent])
    assert more.curve == pytest.approx(base.curve, abs=1e-12)
    assert more.envelope == pytest.approx(base.envelope, abs=1e-12)


def test_turning_everything_changes_nothing():
    rng = np.random.default_rng(1)
    turn, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    turn *= np.linalg.det(turn)
    B = np.array([0.05, 0.02, 0.03])
    turned = [replace(n, position=turn @ n.position) for n in bath_of_fluorine()]
    base, other = run(bath_of_fluorine()), run(turned, B=turn @ B, g=turn @ G_ER @ turn.T)
    assert other.curve == pytest.approx(base.curve, abs=1e-9)
    assert other.envelope == pytest.approx(base.envelope, rel=1e-9, abs=1e-9)    # up to 35 here


def test_order_of_the_list_and_the_seed():
    nuclei = bath_of_fluorine(0.5)
    base = run(nuclei, occupations=10, seed=7)
    assert run(nuclei[::-1], occupations=10, seed=7).curve == pytest.approx(base.curve, abs=1e-12)
    assert np.array_equal(run(nuclei, occupations=10, seed=7).curve, base.curve)
    assert np.abs(run(nuclei, occupations=10, seed=8).curve - base.curve).max() > 1e-3
    assert base.spread.max() > 0


def test_two_isotopes_on_one_position_are_never_both_there():
    half = [HostNucleus("63Cu", (3.0, 1.0, 1.0), 0.7), HostNucleus("65Cu", (3.0, 1.0, 1.0), 0.3)]
    drawn = coherence._draw(half, 2000, 0)
    assert drawn.shape == (2000, 1)
    assert np.mean(drawn == 0) == pytest.approx(0.7, abs=0.03) and not np.any(drawn < 0)
    with pytest.raises(ValueError, match="more than one atom on one position"):
        coherence._draw([HostNucleus("63Cu", (3, 1, 1), 0.7), HostNucleus("65Cu", (3, 1, 1), 0.7)],
                        1, 0)


# ---------------------------------------------------------------- what is refused and reported

def test_a_clock_point_and_a_zero_field_singlet_are_refused():
    """171Yb:YVO4 of arXiv:2108.12723: at zero field two of its states are singlets without a
    moment; and a hyperfine clock transition a microtesla from its turning point."""
    nuclei = [HostNucleus("89Y", (2.0, 2.0, 2.0))]
    yb = SpinSystem.from_tensors(g=np.diag([0.85, 0.85, -6.08]), A=np.diag([0.675, 0.675, -4.82]),
                                 I=0.5)
    iso = SpinSystem.from_tensors(g=2 * np.eye(3), A=3.0 * np.eye(3), I=0.5)
    for ion, a, b, B in ((yb, 2, 3, (0, 0, 0.0)), (iso, 0, 2, (0, 0, 1e-6))):
        with pytest.raises(ValueError, match="refused for states.*moments differ by .* mu_B.*kHz") as error:
            nuclear_echo(ion, a, b, B, nuclei, [1e-3], r_pair=5.0)
        assert "frozen" not in str(error.value)


def test_wrong_input():
    nuclei = bath_of_fluorine()
    for bad, words in ((dict(times=[[1.0]]), "times"), (dict(times=[-1.0]), "times"),
                       (dict(r_pair=None), "r_pair"), (dict(order=0), "order"),
                       (dict(occupations=0), "occupations")):
        with pytest.raises(ValueError, match=words):
            run(nuclei, **bad)
    with pytest.raises(ValueError, match="no nuclei"):
        run([])


def test_clusters_whose_divisor_nears_zero_are_counted():
    """Where the field is that of the ion at the nuclei, single nuclei modulate to zero: the
    fraction of clusters that divide by this is reported and the envelope without
    them is beside the full envelope."""
    nuclei = scattered(["1H"] * 6, (3.0, 4.0), seed=12)
    out = run(nuclei, B=(0.05, 0.03, 0.04), times=np.linspace(0, 3e-6, 61))
    assert out.flagged.max() > 0 and out.flagged[0] == 0
    assert np.abs(out.envelope - out.envelope_without).max() > 1e-3
    assert np.all((out.flagged >= 0) & (out.flagged <= 1))


def test_convergence_is_the_same_bath_with_less():
    nuclei = scheelite(14.0)
    times = np.linspace(0, 4e-2, 9)
    fix = dict(B=in_plane(1000.0, 47), times=times, occupations=2, seed=3)
    out = run(all_of(nuclei), r_pair=8.0, order=3, **fix)
    less = run(all_of(nuclei), r_pair=6.4, order=2, **fix)
    two = run(all_of(nuclei), r_pair=8.0, order=2, **fix)
    assert set(out.convergence) == {"r_pair", "radius", "order", "error"}
    assert set(two.convergence) == {"r_pair", "radius", "error"}
    assert out.convergence["order"] == pytest.approx(two.envelope, abs=1e-10)
    assert two.convergence["r_pair"] == pytest.approx(less.envelope, abs=1e-10)
    inner = [n for n in all_of(nuclei) if n.distance <= 0.8 * two.radius]
    assert two.convergence["radius"] == pytest.approx(
        run(inner, r_pair=8.0, **fix).envelope, abs=1e-10)


# ---------------------------------------------------------------- T2

def made(times, envelope, **more) -> NuclearEcho:
    one = np.ones_like(times)
    fields = dict(times=times, curve=envelope, spread=0 * one, envelope=envelope, modulation=one,
                  envelope_without=envelope, flagged=0 * one, impossible=one < 0, convergence={},
                  order=2, r_pair=8.0, radius=20.0, count=10.0, occupations=1, bare=(0, 10),
                  checked=8, third_order=0.0, through_ion=0.0, direct=1e-9, mixing=0.0,
                  min_temperature=1e-6)
    return NuclearEcho(**{**fields, **more})


def test_t2_of_a_stretched_exponential_is_found_and_called_an_upper_limit():
    times = np.linspace(0, 80e-3, 81)[::-1]                      # in any order
    t2 = made(times, np.exp(-(times / 27e-3) ** 2.7)).t2()
    assert t2.seconds == pytest.approx(27e-3, rel=1e-6) and t2.x == pytest.approx(2.7, rel=1e-6)
    assert "upper limit" in str(t2) and "2 tau" in str(t2) and t2.until < 50e-3


@pytest.mark.parametrize("shape, words", [
    (lambda t: 0.5 + 0.5 * np.exp(-(t / 0.2) ** 2), "stays above 1/e"),
    (lambda t: 0.2 + 0.8 * np.exp(-(t / 0.2) ** 2), "floor"),
    (lambda t: np.exp(-t / 0.3) * (0.3 + 0.7 * np.cos(9 * t) ** 2), "rises again"),   # before 0.05
    (lambda t: np.cos(9 * t) ** 2, "comes back to 1.00, above 1/e"),
    (lambda t: np.exp(-t / 2) * np.cos(9 * t) ** 2, "comes back to 0.84, above 1/e"),
    (lambda t: np.exp(-(t / 0.02) ** 2), "finer time axis"),
])
def test_t2_is_not_given(shape, words):
    times = np.linspace(0, 1.0, 101)
    t2 = made(times, shape(times)).t2()
    assert t2.seconds is None and words in str(t2) and "upper limit" in str(t2)


def test_a_misfit_under_many_pulses_also_names_too_few_occupations():
    times = np.linspace(0, 1.0, 101)
    floor = 0.2 + 0.8 * np.exp(-(times / 0.2) ** 2)
    assert "occupations" not in str(made(times, floor, occupations=8).t2())
    t2 = made(times, floor, occupations=8, pulses=4).t2()
    assert t2.seconds is None and "or too few occupations (8): give more" in str(t2)


@pytest.mark.parametrize("pulses", [1, 2])
def test_longer_times_are_not_advised_where_they_cannot_count(pulses):
    times = np.linspace(0, 1.0, 101)
    envelope = np.exp(-(times / 2.0) ** 2)                          # above 1/e throughout
    words = str(made(times, envelope, pulses=pulses).t2())
    assert "stays above 1/e (lowest 0.78): give longer times" in words      # nothing has failed
    over = str(made(times, envelope, pulses=pulses, impossible=np.arange(101) == 90).t2())
    assert "give longer times" not in over and "longer times cannot help" in over
    assert ("fewer pulses" in over) == (pulses > 1) and "another order, r_pair or bath" in over
    spiked = envelope.copy()
    spiked[[12, 31]] += 0.6                             # two times that the small divisors decide
    some = str(made(times, spiked, envelope_without=envelope, pulses=pulses).t2())
    assert "cannot help" not in some and "longer times count only where the expansion holds" in some


def test_t2_is_not_given_when_the_clusters_near_zero_decide():
    times = np.linspace(0, 1.0, 101)
    envelope = np.exp(-(times / 0.3) ** 2)
    t2 = made(times, envelope, envelope_without=np.exp(-(times / 0.4) ** 2)).t2()
    assert t2.seconds is None and "divisor" in str(t2)


def test_t2_leaves_out_single_times_where_the_clusters_near_zero_decide():
    times = np.linspace(0, 1.0, 101)
    smooth = np.exp(-(times / 0.3) ** 2)
    spiked = smooth.copy()
    spiked[[12, 31]] += 0.6
    t2 = made(times, spiked, envelope_without=smooth).t2()
    assert t2.seconds == pytest.approx(0.3, rel=1e-6) and t2.left_out == 2
    assert "2 times left out" in str(t2)


def test_t2_needs_four_different_times_and_says_where_the_fit_starts():
    same = np.full(6, 0.35)
    assert "finer time axis" in str(made(same, np.exp(-(same / 0.3) ** 2)).t2())
    times = np.linspace(0.2, 1.0, 81)
    t2 = made(times, np.exp(-(times / 0.4) ** 2)).t2()
    assert t2.since == 0.2 and "from 200 to" in str(t2)


def test_t2_gives_first_that_the_expansion_has_failed():
    times = np.linspace(0, 1.0, 101)
    out = made(times, np.exp(-(times / 0.3) ** 2) * (1 + np.cos(40 * times)),
               impossible=np.arange(101) == 4)                  # one time, and all after it go
    assert str(out.t2()).startswith("no T2 upper limit: the expansion fails")
    assert out.usable[3] and not out.usable[4:].any() and "NOT usable" in repr(
        made(times, out.envelope, impossible=out.impossible, convergence={"error": 0 * times}))


# ---------------------------------------------------------------- what the result claims

def cubic(name, a, radius, Q=None) -> list[HostNucleus]:
    """A made-up dense bath: one nucleus in every cube of edge a, the ion at a cube corner."""
    n = int(radius / a) + 1
    cells = np.stack(np.meshgrid(*[np.arange(-n, n)] * 3, indexing="ij"), -1).reshape(-1, 3)
    r = (cells + 0.5) * a
    return [HostNucleus(name, x, Q=Q) for x in r[np.linalg.norm(r, axis=1) <= radius]]


def test_without_quadrupole_tensors_the_time_is_an_estimate():
    """51V flips freely where no tensor is given; the tensor keeps it, and the echo lasts longer. A
    zero tensor says that there is none."""
    ion = doublet(np.diag([0.85, 0.85, 6.08]))
    times = np.linspace(0, 3e-4, 61)
    none, zero, axial = (nuclear_echo(ion, 0, 1, (3.0, 0, 0), cubic("51V", 4.0, 13.0, Q), times,
                                      r_pair=6.0, occupations=1)
                         for Q in (None, np.zeros((3, 3)), np.diag([-1.0, -1.0, 2.0]) * 1e-4))
    print(none.t2(), zero.t2(), axial.t2(), sep="\n")
    assert none.bare == (136, 136) and zero.bare == axial.bare == (0, 136)
    assert ("estimate" in str(none.t2()) and "not a limit: no quadrupole tensor for 136 of 136 "
            "nuclei; where symmetry forbids one (the cubic sites of MgO) give a zero tensor, elsewhere "
            "the real echo can last longer" in str(none.t2()))
    assert str(zero.t2()).startswith("T2 upper limit")
    assert zero.t2().seconds == none.t2().seconds
    assert "estimate" not in str(axial.t2())
    assert axial.envelope[6] > 2 * none.envelope[6]             # at 30 us


def test_a_curve_above_one_is_told_and_nothing_after_it_is_used(caplog):
    """In a dense bath that modulates the echo the truncated product leaves every bound."""
    with caplog.at_level(logging.WARNING, "starkfield"):
        out = nuclear_echo(doublet(2 * np.eye(3)), 0, 1, (0, 0, 0.1), cubic("19F", 2.73, 8.0),
                           np.linspace(0, 1e-4, 101), r_pair=6.0, occupations=1)
    assert np.abs(out.curve).max() > 10 and out.impossible.any()      # not clipped
    assert not out.usable[out.times >= out.times[out.impossible].min()].any()
    assert "|L| above 1" in caplog.text and "1 of 1 occupations" in caplog.text
    assert "spoils the mean" in caplog.text and "first at 2 tau" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING, "starkfield"):
        nuclear_echo(doublet(2 * np.eye(3)), 0, 1, (0, 0, 0.1), cubic("19F", 2.73, 8.0),
                     np.linspace(0, 1e-4, 101), r_pair=6.0, occupations=1, pulses=2)
    assert "first at total free evolution = " in caplog.text
    assert str(out.t2()).startswith("no T2 upper limit: the expansion fails")


def nv() -> SpinSystem:
    """The NV centre of diamond, field along its axis: S = 1, D = 2.87 GHz, g = 2.0028
    (Doherty et al., Phys. Rep. 528, 1, 2013, arXiv:1302.3288). Level 0 is m_S = 0, level 1 is
    m_S = -1 below 0.102 T."""
    s = spin(1)
    return SpinSystem(2.87 * s[2] @ s[2], [2.0028 * MU_B_J / PLANCK / 1e9 * x for x in s])


def around_nv() -> list[HostNucleus]:
    """13C on the positions of diamond, turned so that the NV axis [111] is z."""
    turn = np.array([[1, -1, 0], [1, 1, -2], [1, 1, 1]]) / np.sqrt([[2], [6], [3]])
    return [replace(n, position=turn @ n.position, abundance=1.0)
            for n in diamond_like(3.56679, "13C", 8.0)]


@pytest.mark.parametrize("tesla, allowed", [(0.01, 1e-4), (0.03, 1e-4), (0.1, 0.006)])
def test_nv_centre_with_13c_beyond_5_angstrom(tesla, allowed):
    """m_S = 0 has nearly no moment: the second order is all that moves a nucleus beyond the bare
    Zeeman splitting, and the frozen ion holds. A near position that no occupation draws does not
    stop it. At 100 mT, 2 mT below the crossing of the two states, third order is 0.07 radian by the
    longest time, which the result says, and the echo is off by 0.005."""
    every = around_nv()
    far = [n for n in every if n.distance > 5]
    nuclei = [far[0], far[5], far[11]]
    ion, B = nv(), np.array([0, 0, tesla])
    times = np.linspace(0, 1.6e-3, 161)
    near = replace(every[0], abundance=1e-12)
    out = nuclear_echo(ion, 0, 1, B, [near, *nuclei], times, order=3, r_pair=100.0, occupations=1)
    exact = dressed_echo(ion, (0, 1), B, nuclei, times)
    print(f"{tesla} T: off by {np.abs(out.curve - exact).max():.2g}")
    assert np.abs(exact - 1).max() > 0.05
    assert out.curve == pytest.approx(exact, abs=allowed)
    assert (2 * pi * 1e9 * out.third_order * times[-1] > 0.02) == (tesla == 0.1)


def test_a_drawn_nucleus_that_mixes_the_ion_is_refused_by_name():
    """At 101.8 mT m_S = 0 and -1 of the NV centre are 16 MHz apart, and the 13C on the axis next to
    the vacancy is too close; a proton next to an ion with a small transverse g at 0.1 mT mixes its
    two states."""
    near = max(around_nv()[:4], key=lambda n: n.position[2])
    assert near.position == pytest.approx([0, 0, 1.5445], abs=1e-3)
    words = r"moments differ by .*for the 13C .*abundance 1\).*leave it out of the list"
    with pytest.raises(ValueError, match=words):
        nuclear_echo(nv(), 0, 1, (0, 0, 0.101812), [near], [1e-4], r_pair=5.0, occupations=1)
    words = r"not frozen next to this nucleus, which mixes state .*for the 1H"
    with pytest.raises(ValueError, match=words):
        nuclear_echo(doublet(np.diag([0.5, 0.5, 8.0])), 0, 1, (0, 0, 1e-4),
                     [HostNucleus("1H", (2.0, 0, 0))], [1e-4], r_pair=5.0, occupations=1)


@pytest.mark.parametrize("factor, warned", [(0.6, False), (1.0, True), (1.5, False)])
def test_two_nuclei_that_flip_with_the_ion_are_warned(factor, warned, caplog):
    """171Yb, states 0 and 1, the field 1 degree off the ab plane: at 2.23 mT a gap of the ion is
    what two protons take in flipping together. The expansion keeps the ion where it is and is far
    off there, though third_order and mixing are small; away from that field it is right."""
    ion = SpinSystem.from_tensors(g=np.diag([0.85, 0.85, -6.08]), A=np.diag([0.675, 0.675, -4.82]),
                                  I=0.5)
    nuclei = [HostNucleus("1H", r) for r in ((-2.0652, 2.1905, 3.6093), (2.1637, 3.8153, -0.8084))]
    B = 2.23e-3 * factor * np.array([np.cos(np.radians(1)), 0, np.sin(np.radians(1))])
    times = np.linspace(0, 1e-4, 201)
    with caplog.at_level(logging.WARNING, "starkfield"):
        out = nuclear_echo(ion, 0, 1, B, nuclei, times, r_pair=10.0, occupations=1)
    off = np.abs(out.curve - full_echo(ion, (0, 1), B, nuclei, times)).max()
    print(f"{2.23 * factor:.3g} mT: off by {off:.2g}, mixing {out.mixing:.1g}")
    assert ("the ion can flip with two nuclei" in caplog.text) == warned
    assert off > 0.1 if warned else off < 0.01
    if warned:                                  # and no other sign of it
        assert out.mixing < 1e-4 and 2 * pi * 1e9 * out.third_order * times[-1] < 0.02


def test_every_part_of_a_cluster_is_a_cluster():
    """Order 3 with a short r_pair: a chain i-j-k whose ends are farther apart is no cluster, so
    that no coupling is counted twice; three nuclei in a row then give the product of two pairs."""
    row = [HostNucleus("19F", (4.0, 3.0 * k, 0.0)) for k in range(3)]
    two = run(row, order=2, r_pair=3.5)
    three = run(row, order=3, r_pair=3.5)
    assert three.envelope == pytest.approx(two.envelope, abs=1e-12)
    assert np.abs(run(row, order=3, r_pair=7.0).envelope - two.envelope).max() > 1e-6


def test_result_says_what_is_left_out():
    text = " ".join(repr(run(bath_of_fluorine())).split())
    assert repr(run(bath_of_fluorine())).startswith("NuclearEcho: no T2 upper limit:")
    for words in ("upper limit", "left out", "frozen ion", "infinite temperature", "through the ion",
                  "largest change of the envelope", "contact hyperfine interaction"):
        assert words in text


# ---------------------------------------------------------------- speed

@pytest.mark.slow
def test_speed():
    """A few hundred 183W, 50 occupations, 100 times, order 2."""
    import time
    nuclei = scheelite(40.0, 0.1431)
    start = time.perf_counter()
    out = nuclear_echo(doublet(G_ER), 0, 1, in_plane(0.067, 47), nuclei,
                       np.linspace(0, 40e-3, 100), r_pair=10.0, occupations=50)
    took = time.perf_counter() - start
    print(f"{out.count:.0f} nuclei, 50 occupations, 100 times: {took:.1f} s")
    assert 300 < out.count < 700
    assert took < 120


def test_the_standard_error_is_that_of_a_sample(monkeypatch):
    """std(N - 1)/sqrt(N) over the baths; one bath says nothing of the scatter."""
    ion = doublet(np.diag([8.38, 8.38, 1.247]))
    baths, expand = [], coherence._expand
    monkeypatch.setattr(coherence, "_expand", lambda *a: baths.append(expand(*a)) or baths[-1])

    def run(occupations):
        baths.clear()
        return nuclear_echo(ion, 0, 1, in_plane(0.0672, 47), scheelite(12), np.linspace(0, 4e-3, 5),
                            r_pair=6.0, occupations=occupations)

    three = run(3)
    envelopes = np.array([b["envelope"].real for b in baths])
    assert len(envelopes) == 3                                 # three different baths
    np.testing.assert_allclose(three.convergence["error"],
                               envelopes.std(0, ddof=1) / np.sqrt(3), rtol=1e-10, atol=1e-15)
    one = run(1)
    assert np.all(np.isnan(one.convergence["error"]))
    assert "over the occupations unknown (one occupation)" in " ".join(repr(one).split())
    assert "nan" not in repr(one)


def test_t2_tells_a_revival_after_the_fit_and_does_not_refuse():
    times = np.linspace(0, 0.2, 201)
    envelope = np.exp(-(times / 0.02) ** 2) + 0.11 * np.exp(-((times - 0.18) / 0.005) ** 2)
    t2 = made(times, envelope).t2()
    assert t2.seconds == pytest.approx(0.02, rel=1e-6) and t2.until < 0.05
    assert t2.revival == pytest.approx(0.11, rel=1e-6) and "rises again by 0.11" in str(t2)
    plain = made(times, np.exp(-(times / 0.02) ** 2)).t2()
    assert plain.revival == 0 and "rises again" not in str(plain)


def test_t2_a_return_below_1_over_e_is_told_with_the_time():
    """exp(-t/0.3) cos^2(9t) falls to 0 and returns to 0.32: the time of the first decay."""
    times = np.linspace(0, 1.0, 101)
    t2 = made(times, np.exp(-times / 0.3) * np.cos(9 * times) ** 2).t2()
    assert t2.seconds == pytest.approx(0.0857, rel=1e-3)
    assert t2.revival == pytest.approx(0.322, abs=1e-3)
    assert "rises again by 0.32" in str(t2) and "first decay for this bath" in str(t2)


def test_t2_of_a_small_bath_that_revives_is_refused():
    """Two proton pairs 9 to 11 angstrom from the ion: the echo is gone at 22 us and comes back
    in full, so no time limits it."""
    nuclei = [HostNucleus("1H", x) for x in ((-1.0, 8.1, 5.3), (-1.5, 9.0, 6.6), (5.4, -7.7, 2.3),
                                             (5.2, -7.9, 0.8))]
    echo = nuclear_echo(doublet(np.diag([3.0, 3.0, 6.0])), 0, 1, (0, 0, 1.0), nuclei,
                        np.linspace(0, 4e-4, 201), r_pair=6.0, occupations=1)
    early = echo.times <= 22e-6
    assert echo.envelope[early].min() < 0.05 and echo.envelope[~early].max() > 0.9
    t2 = echo.t2()
    assert t2.seconds is None and "above 1/e" in str(t2) and "use a larger one" in str(t2)


def test_t2_of_cpmg_names_the_sequence_and_the_time():
    t = np.linspace(0, 3, 31)
    hahn, four = (made(t, np.exp(-t**2), pulses=n).t2() for n in (1, 4))
    assert "t = 2 tau, fitted to the envelope" in str(hahn) and "CPMG" not in str(hahn)
    assert "CPMG with 4 pi pulses" in str(four) and "t = total free evolution" in str(four)
    assert four.seconds == hahn.seconds and four.pulses == 4
    nothing = str(made(t, np.ones(31), pulses=4).t2())
    assert nothing.startswith("no T2 upper limit for CPMG with 4 pi pulses: ")
    assert "CPMG with 4 pi pulses" in repr(made(t, np.exp(-t**2), pulses=4))


@pytest.mark.parametrize("pulses", [0, 1.5])
def test_pulses_is_a_whole_number(pulses):
    with pytest.raises(ValueError, match="pulses are whole numbers"):
        nuclear_echo(doublet(G_ER), 0, 1, (0, 0, 0.1), scattered(["19F"]), [1e-5], order=1,
                     pulses=pulses)


@pytest.mark.slow
def test_cpmg_of_an_nv_centre_against_zhao_ho_liu():
    """N. Zhao, S.-W. Ho and R.-B. Liu, Phys. Rev. B 85, 115303 (2012), arXiv:1108.2343, inset of
    Fig. 15(a), read from the figure (+- 0.1 ms): NV centre, natural 13C, 0.3 T along its axis, the
    time of 1/e against the number N of pi pulses; one bath configuration there, 20 here. Obtained
    1.10, 1.57, 2.64, 3.75, 4.34, 5.28 ms: within 12 %, and about N^0.68 (the paper: linear,
    0.45 + 0.55 N ms)."""
    every = diamond_like(3.56679, "13C", 40.0)
    for pulses, paper in ((1, 1.0e-3), (2, 1.5e-3), (4, 2.65e-3), (6, 3.7e-3), (8, 4.85e-3),
                          (10, 5.95e-3)):
        times = np.linspace(0, 1.6 * paper, 41)
        out = nuclear_echo(nv(), 1, 2, (0, 0, 0.3), every, times, r_pair=8.0, occupations=20,
                           pulses=pulses)
        t, y = out.times[out.usable], out.envelope[out.usable]
        k = int(np.argmax(y < 1 / np.e))
        seconds = float(np.interp(1 / np.e, [y[k], y[k - 1]], [t[k], t[k - 1]]))
        print(f"N = {pulses}: 1/e at {1e3 * seconds:.3g} ms, paper {1e3 * paper:.3g}; {out.t2()}")
        # this bound follows what was found: it guards against change, not accuracy
        assert seconds == pytest.approx(paper, rel=0.12)
