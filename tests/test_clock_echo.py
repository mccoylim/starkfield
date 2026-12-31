"""The echo of an ion that is not frozen: exact small baths, the frozen limit, a published value,
another program, and what is marked or refused.

The exact reference builds its own Hamiltonian of the ion and all nuclei and traces over the bath."""
import importlib
from dataclasses import replace
from math import pi, prod

import numpy as np
import pytest
from scipy.constants import h as PLANCK


from starkfield.coherence import nuclear_echo
from starkfield.hyperfine import SpinHamiltonian, SpinSystem, isotope
from starkfield.nuclei import HostNucleus
from test_coherence import (G_ER, MU_B_J, MU_N_J, all_of, dipole, doublet, in_plane, scattered,
                            scheelite, spin, whole_bath)

module = importlib.import_module("starkfield.clock_echo")
ClockEcho, clock_echo = module.ClockEcho, module.clock_echo


def yb_yvo4() -> SpinSystem:
    """171Yb3+:YVO4, ground doublet, the values of the library record yb171-yvo4-z1-ruskuc2021
    (A = 0.675, 0.675, -4.82 GHz, g = 0.85, 0.85, -6.08; S = 1/2, I = 1/2)."""
    return SpinSystem.from_tensors(g=np.diag([0.85, 0.85, -6.08]), A=np.diag([0.675, 0.675, -4.82]),
                                   I=0.5)


def triplet(D, E, g=2.0028) -> SpinSystem:
    """S = 1 with D Sz^2 + E (Sx^2 - Sy^2) in GHz."""
    s = [np.array(x) for x in spin(1)]
    beta = g * MU_B_J / PLANCK / 1e9
    return SpinSystem(D * s[2] @ s[2] + E * (s[0] @ s[0] - s[1] @ s[1]), [beta * x for x in s])


def singlets() -> SpinSystem:
    """The basal divacancy kh of 4H-SiC (M. Onizhuk et al., PRX Quantum 2, 010311 (2021), Sec. IV):
    D = 1.334 GHz, E = 18.4 MHz; at zero field its three levels are singlets, |0> and |+> = the
    upper of the other two make the clock transition (levels 0 and 2)."""
    return triplet(1.334, 0.0184)


def exact(ion, states, B, nuclei, times, pulses=1) -> np.ndarray:
    """Re <a|rho|b> / (1/2) of the ion and every nucleus propagated together, the nuclei at
    infinite temperature; ideal pi pulses swap the levels a and b of the bare ion."""
    B = np.asarray(B, float)
    sizes = [round(2 * n.isotope.I) + 1 for n in nuclei]
    m, K = prod(sizes), ion.dim
    spins = []
    for k, n in enumerate(nuclei):
        left, right = np.eye(prod(sizes[:k])), np.eye(prod(sizes[k + 1:]))
        spins.append([np.kron(np.kron(left, s), right) for s in spin(n.isotope.I)])
    H1 = [np.asarray(h) for h in ion.H1]
    bare = np.asarray(ion.H0) + sum(b * h for b, h in zip(B, H1))
    H = np.kron(bare, np.eye(m))
    for k, one in enumerate(nuclei):
        moment = MU_N_J * one.isotope.g_n                                   # J/T per unit of I
        own = -moment / (PLANCK * 1e9) * sum(B[a] * spins[k][a] for a in range(3))
        for j, two in enumerate(nuclei[:k]):
            C = -moment * MU_N_J * two.isotope.g_n / (PLANCK * 1e9) * dipole(one.position
                                                                              - two.position)
            own = own + sum(C[a, b] * spins[k][a] @ spins[j][b] for a in range(3) for b in range(3))
        H = H + np.kron(np.eye(K), own)
        D = dipole(one.position)
        for a in range(3):                                  # the field of the nucleus at the ion
            H = H + np.kron(H1[a], moment * sum(D[a, b] * spins[k][b] for b in range(3)))
    E, V = np.linalg.eigh(H)
    kets = np.linalg.eigh(bare)[1]
    ka, kb = (np.kron(kets[:, [s]], np.eye(m)) for s in states)
    swap = np.eye(K * m) - ka @ ka.conj().T - kb @ kb.conj().T + ka @ kb.conj().T + kb @ ka.conj().T
    out = []
    for t in times:
        psi = (ka + kb) / np.sqrt(2)
        for k, dt in enumerate([t / (2 * pulses)] + [t / pulses] * (pulses - 1)
                               + [t / (2 * pulses)]):
            if k:
                psi = swap @ psi
            psi = V @ (np.exp(-2j * pi * 1e9 * E * dt)[:, None] * (V.conj().T @ psi))
        out.append(2 * np.vdot(kb.conj().T @ psi, ka.conj().T @ psi).real / m)
    return np.array(out)


# name: (ion, a, b, B in tesla, nuclei, (seed, distances), longest time in s, allowed miss of order 2
# at the usable times for 1, 2 and 4 pulses)
CASES = {
    "171Yb zero field": (yb_yvo4, 2, 3, (0, 0, 0.0), ["1H", "19F", "89Y", "1H", "19F"],
                         (3, (3.0, 6.0)), 2e-3, (0.12, 0.08, 0.12)),
    "171Yb 2 mT": (yb_yvo4, 2, 3, (0.002, 0, 0.0005), ["89Y"] * 5, (3, (3.9, 6.0)), 4e-2,
                   (0.2, 0.1, 0.12)),
    "singlets zero field": (singlets, 0, 2, (0, 0, 0.0), ["29Si", "13C", "29Si", "13C", "29Si"],
                            (1, (4.0, 9.0)), 1e-3, (1e-3, 1e-4, 1e-5)),
    "singlets 1 mT": (singlets, 0, 2, (0, 0, 1e-3), ["29Si", "13C", "29Si", "13C", "29Si"],
                      (1, (4.0, 9.0)), 1e-3, (0.02, 0.02, 0.01)),
}


def case(name):
    ion, a, b, B, names, (seed, radius), longest, allowed = CASES[name]
    nuclei = all_of(scattered(names, radius, seed))
    return ion(), a, b, np.array(B, float), nuclei, np.linspace(0, longest, 21), allowed


# ---------------------------------------------------------------- against exact propagation

@pytest.mark.parametrize("pulses", [1, 2, 4])
@pytest.mark.parametrize("name", CASES)
def test_against_the_exact_echo(name, pulses):
    """With every nucleus in one cluster and every level of the ion the result is the exact echo.
    Order 2 is an approximation: what it misses at the usable times is printed and bounded here. The
    bounds follow what was found: they guard against change and do not show accuracy."""
    ion, a, b, B, nuclei, times, allowed = case(name)
    truth = exact(ion, (a, b), B, nuclei, times, pulses)
    assert truth.min() < 0.9999 and truth[0] == pytest.approx(1)
    run = dict(samples=10**6, pulses=pulses, r_pair=100.0, levels=ion.dim)
    every = clock_echo(ion, a, b, B, nuclei, times, order=len(nuclei), **run)
    assert every.exhaustive and every.occupations == 2 ** len(nuclei)
    assert every.curve == pytest.approx(truth, abs=1e-6)     # rounding: 1e7 rad of phase by 1 ms
    two = clock_echo(ion, a, b, B, nuclei, times, order=2, **run)
    missed = np.abs(two.curve - truth)[two.usable].max()
    print(f"{name}, {pulses} pulses: exact down to {truth.min():.3f}; order 2 misses {missed:.2g} "
          f"at the usable times, {np.sum(~two.usable)} of 21 marked")
    assert missed < allowed[[1, 2, 4].index(pulses)]


def test_levels_left_out_act_in_second_order():
    """A level that no nucleus mixes into a or b by more than 1e-4 is not in the clusters; the
    curve moves by about that much. Every level kept is exact (the test above)."""
    ion, a, b, B, nuclei, times, _ = case("171Yb zero field")
    truth = exact(ion, (a, b), B, nuclei, times)
    run = dict(order=5, r_pair=100.0, samples=10**6)
    default = clock_echo(ion, a, b, B, nuclei, times, **run)
    assert default.kept == 2 < default.ion_levels and default.mixing <= 1e-4
    # these bounds follow what was found: they guard against change, not accuracy
    assert np.abs(default.curve - truth).max() < 2e-4
    ion, a, b, B, nuclei, times, _ = case("singlets 1 mT")
    truth = exact(ion, (a, b), B, nuclei, times)
    assert clock_echo(ion, a, b, B, nuclei, times, **run).kept == 3
    two = clock_echo(ion, a, b, B, nuclei, times, levels=2, **run)
    assert two.mixing > 1e-4 and 1e-5 < np.abs(two.curve - truth).max() < 2e-3


def test_random_bath_states_scatter_around_the_exact_mean():
    ion, a, b, B = singlets(), 0, 2, (0, 0, 1e-3)
    nuclei = all_of(scattered(["29Si", "13C"] * 4, (4.0, 9.0), 1))
    times = np.linspace(0, 1e-3, 11)
    run = dict(order=2, r_pair=100.0)
    every = clock_echo(ion, a, b, B, nuclei, times, samples=256, **run)
    some = clock_echo(ion, a, b, B, nuclei, times, samples=100, seed=1, **run)
    assert every.exhaustive and not some.exhaustive and some.occupations == 100
    error = some.convergence["error"][1:]
    assert error.max() > 0.003 and np.all(np.abs(some.curve - every.curve)[1:] < 4 * error)


# ---------------------------------------------------------------- the frozen limit

@pytest.mark.parametrize("pulses", [1, 2])
def test_frozen_ion_small_bath_against_nuclear_echo_and_exact(pulses):
    """Er:CaWO4 at 67 mT with the 8 nearest 183W, all present: the ion's own levels in the clusters
    change nothing that the frozen-ion result has not."""
    nuclei = all_of(scheelite(8.0)[:8])
    ion, B = doublet(G_ER), in_plane(0.067, 47)
    times = np.linspace(0, 4e-3, 41)
    truth = whole_bath(ion, (0, 1), B, nuclei, times, pulses)
    out = clock_echo(ion, 0, 1, B, nuclei, times, order=2, r_pair=100.0, samples=256,
                     pulses=pulses)
    frozen = nuclear_echo(ion, 0, 1, B, nuclei, times, order=2, r_pair=100.0, occupations=1,
                          pulses=pulses)
    assert out.exhaustive and out.kept == 2 and out.usable.all()
    print(f"{pulses} pulses: clock_echo off the exact echo by {np.abs(out.curve - truth).max():.2g},"
          f" nuclear_echo by {np.abs(frozen.curve - truth).max():.2g}")
    # these bounds follow what was found: they guard against change, not accuracy
    assert np.abs(out.curve - truth).max() < 2e-3
    assert np.abs(out.curve - frozen.curve).max() < {1: 1e-3, 2: 0.06}[pulses]


def test_frozen_ion_large_bath_agrees_with_nuclear_echo():
    nuclei = scheelite(20.0)
    ion, B = doublet(G_ER), in_plane(3.0, 47)
    times = np.linspace(0, 60e-3, 21)
    run = dict(r_pair=8.0, seed=0)
    out = clock_echo(ion, 0, 1, B, nuclei, times, samples=32, **run)
    frozen = nuclear_echo(ion, 0, 1, B, nuclei, times, occupations=32, **run)
    assert not out.exhaustive and out.count == frozen.count       # the same occupations
    # these bounds follow what was found: they guard against change, not accuracy
    assert np.abs(out.curve - frozen.curve).max() < 3e-3


@pytest.mark.slow
def test_frozen_ion_t2_agrees_with_nuclear_echo():
    """Er:CaWO4 at 3 T, 183W within 60 angstrom, pairs to 14: T2 = 32.6 ms from nuclear_echo and
    32.5 ms from clock_echo."""
    nuclei = scheelite(60.0)
    ion, B = doublet(G_ER), in_plane(3.0, 47)
    times = np.linspace(0, 60e-3, 41)
    frozen = nuclear_echo(ion, 0, 1, B, nuclei, times, r_pair=14.0, occupations=16).t2()
    free = clock_echo(ion, 0, 1, B, nuclei, times, r_pair=14.0, samples=16).t2()
    print(f"nuclear_echo: {frozen}\nclock_echo: {free}")
    # these bounds follow what was found: they guard against change, not accuracy
    assert free.seconds == pytest.approx(frozen.seconds, rel=0.02)
    assert str(free).startswith("T2 estimate") and str(frozen).startswith("T2 upper limit")


# ---------------------------------------------------------------- a published clock transition

def divacancy(radius, azz=1e6) -> tuple[np.ndarray, list[str]]:
    """Positions (angstrom, relative to V_Si) and isotopes around the basal divacancy kh of 4H-SiC in
    the frame of its bond: z along V_Si -> V_C. The lattice is ideal stacking ABCB with a = 3.081
    and 15.1248/6 angstrom per bilayer (6H-SiC, G. C. Capitani et al., Am. Mineral. 92, 403
    (2007), COD 9010158; no 4H entry was opened). V_Si sits on a hexagonal site, V_C on the cubic
    site below it. Nuclei with |A_zz| above ``azz`` Hz (the paper's weakly coupled bath keeps those
    below 1 MHz) are left out; A_zz is that of point dipoles with the electron at V_Si."""
    a, height = 3.081, 15.1248 / 6
    site = {"A": (0, 0), "B": (1 / 3, 2 / 3), "C": (2 / 3, 1 / 3)}
    a1, a2 = np.array([a, 0, 0]), np.array([-a / 2, a * np.sqrt(3) / 2, 0])
    n, m = int(radius / a) + 3, int(radius / height) + 6
    i, j = np.meshgrid(np.arange(-2 * n, 2 * n + 1), np.arange(-2 * n, 2 * n + 1))
    sites, names = [], []
    for layer in range(-m, m):
        u, v = site["ABCB"[layer % 4]]
        xy = (i.ravel()[:, None] + u) * a1 + (j.ravel()[:, None] + v) * a2
        for name, dz in (("29Si", 0.0), ("13C", 0.75 * height)):
            sites.append(xy + [0, 0, layer * height + dz])
            names += [name] * len(xy)
    r, names = np.vstack(sites), np.array(names)                    # V_Si at the origin, layer 0
    size = np.linalg.norm(r, axis=1)
    below = (np.abs(size - 0.75 * height) < 0.1) & (names == "13C") & (r[:, 2] < 0)
    vc = r[np.flatnonzero(below)[0]]
    z = vc / np.linalg.norm(vc)
    x = np.array([0, 0, 1.0]) - z[2] * z
    x /= np.linalg.norm(x)
    keep = (size <= radius) & (size > 0.1) & (np.linalg.norm(r - vc, axis=1) > 0.1)
    order = np.flatnonzero(keep)[np.argsort(size[keep], kind="stable")]
    position = r[order] @ np.array([x, np.cross(z, x), z]).T
    ge = 2.0028 * MU_B_J / PLANCK
    a_zz = [ge * MU_N_J * isotope(name).g_n * dipole(p)[2, 2]
            for name, p in zip(names[order], position)]
    weak = np.abs(a_zz) <= azz
    return position[weak], list(names[order][weak])


ABUNDANCE = {"29Si": 0.047, "13C": 0.011}           # the paper's natural abundances


def sic_bath(radius) -> list[HostNucleus]:
    position, names = divacancy(radius)
    return [HostNucleus(replace(isotope(n), abundance=ABUNDANCE[n]), p, ABUNDANCE[n])
            for p, n in zip(position, names)]


@pytest.mark.slow
def test_basal_divacancy_in_sic_against_onizhuk():
    """Onizhuk et al.: the ensemble Hahn-echo T2 of kh at zero field is 1.15 ms (hyperfine tensors
    from density functional theory within 1 nm). Here, point dipoles, 100 bath states each with its
    own occupation, 40 angstrom, pairs to 8. Two states leave the bound from 1.4 ms on, so no time
    is fitted. Up to 1.3 ms the curve falls to 0.39, still above 1/e: the decay here is slower."""
    times = np.linspace(0, 2.3e-3, 24)
    out = clock_echo(singlets(), 0, 2, (0, 0, 0), sic_bath(40.0), times, r_pair=8.0, samples=100)
    t2 = out.t2()
    print(f"{t2}; paper 1.15 ms\n{out!r}")
    assert t2.seconds is None and "the expansion fails" in t2.why
    assert times[out.usable].max() == pytest.approx(1.3e-3)
    # these bounds follow what was found: they guard against change, not accuracy
    assert 1 / np.e < out.curve[out.usable].min() < 0.45


@pytest.mark.slow
def test_a_bath_where_the_expansion_fails_early_gets_no_time():
    """The kh positions with the zero-field splitting of hk (D 1.222, E 0.082 GHz), 100 states of
    seed 2, order 2: the expansion fails first at 2.1 ms. A fit that passes over the failed times and
    takes the later ones would state 2.7 ms."""
    times = np.linspace(0, 4.5e-3, 16)
    out = clock_echo(triplet(1.222, 0.082), 0, 2, (0, 0, 0), sic_bath(40.0), times, r_pair=8.0,
                     samples=100, seed=2)
    print(out)
    assert out.t2().seconds is None and "the expansion fails" in out.t2().why
    assert not out.usable[np.argmax(~out.usable):].any()


# ---------------------------------------------------------------- another program

def pycce_case():
    """One occupation and one bath state of the divacancy: (nuclei, m_z of each, times in s)."""
    every = sic_bath(15.0)
    rng = np.random.default_rng(7)
    nuclei = all_of([n for n in every if rng.random() < n.abundance])
    return nuclei, rng.choice([-0.5, 0.5], len(nuclei)), np.linspace(0, 2e-3, 11)


# PyCCE 1.1.1 (Python 3.11.18), method "gcce", order 2, r_dipole 8, the same positions, nuclear g and
# pure bath state; its real part of the coherence. Keys: (B_z in tesla, pulses). With the pulses of
# pycce_echo in place of its own, clock_echo agrees to 1e-6, 1.4e-5 (at a time where the expansion
# fails in both programs, |L| near 1; 1e-6 elsewhere) and 7e-6.
PYCCE = {(0.0, 1): [1.000000, 0.864816, -0.124730, 0.055930, -0.145450, -0.128155, 0.000568, 0.012303,
                    0.030896, -0.011342, 0.016030],
         (0.0, 2): [1.000000, 0.530947, 0.533622, 0.031423, -0.035493, 0.020709, 0.000857, -1.062092,
                    -0.000213, 0.890556, 0.000960],
         (0.001, 1): [1.000000, 0.194752, 0.000143, -0.000002, -0.000001, -0.001687, 0.015241,
                      0.021141, -0.005469, -0.000005, 0.000006]}


def pycce_echo(static_z):
    """PyCCE 1.1.1's pulses, as the matrices it builds (its ``runner.rotations``) show them, in
    place of clock_echo's: a and b are those of the ion in the static z field of the whole bath,
    ``static_z()`` in tesla; the first pulse is i(|a><b| + |b><a|) and the second, at 90 degrees to
    it, |a><b| - |b><a|; both take away what is outside a and b. The result is divided by that of
    the ion alone, which these two pulses leave negated."""
    def echo(ion, H, ket, tau, pulses):
        n, d = ion.K, H.shape[1] // ion.K
        W = np.linalg.eigh(np.diag(ion.E) + ion.P[2] * static_z())[1]
        W = W * np.exp(-1j * np.angle(np.diagonal(W)))          # the ion's own phases
        T = np.kron(W, np.eye(d))
        E, V = np.linalg.eigh(T.conj().T @ H @ T)
        start = np.zeros(n, complex)
        start[[ion.a, ion.b]] = 1 / np.sqrt(2)
        rotations = []
        for ab, ba in ((1j, 1j), (1, -1))[:pulses]:
            rotations.append(np.zeros((n, n), complex))
            rotations[-1][ion.a, ion.b], rotations[-1][ion.b, ion.a] = ab, ba
        alone = np.linalg.multi_dot([*rotations[::-1], start[:, None]])[:, 0] if pulses > 1 else (
            rotations[0] @ start)

        def free(x, t):
            return V @ (np.exp(-2j * np.pi * 1e9 * E[:, :, None] * t) * (V.conj().swapaxes(1, 2) @ x))

        psi = (start[None, :, None] * ket[:, None, :]).reshape(len(H), -1, 1)
        x = free(psi * np.ones(len(tau)), tau)
        for k, R in enumerate(rotations):
            x = free(np.kron(R, np.eye(d)) @ x, tau if k == pulses - 1 else 2 * tau)
        x = x.reshape(len(H), n, d, len(tau))
        return (np.sum(x[:, ion.a] * x[:, ion.b].conj(), axis=1)
                / (alone[ion.a] * alone[ion.b].conj()))
    return echo


@pytest.mark.parametrize("key", [(0.0, 1), (0.0, 2), (0.001, 1)])
def test_the_same_bath_state_in_pycce(key, monkeypatch):
    """PyCCE takes states of I_z, its pulses are those of pycce_echo, and of the static fields of
    the nuclei outside a cluster it keeps the z component only (on the ion and on the cluster's
    nuclei): clock_echo is set to these for the comparison. The bounds follow what was found: they
    guard against change and do not show the accuracy of either program."""
    tesla, pulses = key
    nuclei, m, times = pycce_case()
    field = {}

    def along_z(ion, bath, nuclei_, B):
        field["z"] = float(bath.f[:, 2, 2] @ m)
        states = tuple(np.eye(2, dtype=complex) for _ in nuclei_)          # -1/2, +1/2
        mean = tuple(np.array([[0, 0], [0, 0], [-0.5, 0.5]]) for _ in nuclei_)
        return replace(bath, chi=states, mean=mean)

    def the_state(nuclei_, bath, samples, seed):
        return np.arange(len(m))[None], (m > 0).astype(int)[None], np.ones(1), False

    monkeypatch.setattr(module._Ion, "quantise", along_z)
    monkeypatch.setattr(module, "_echo", pycce_echo(lambda: field["z"]))
    real = module._outside

    def secular(bath, static, ids):     # PyCCE keeps the z component of the fields of outside nuclei
        field, v = real(bath, static, ids)
        field[:, :2], v[:, :, :2] = 0, 0
        return field, v

    monkeypatch.setattr(module, "_outside", secular)
    monkeypatch.setattr(module, "_samples", the_state)
    out = clock_echo(triplet(1.334, 0.0184, g=2.00231930436), 0, 2, (0, 0, tesla), nuclei, times,
                     order=2, r_pair=8.0, samples=1, pulses=pulses, levels=3)
    difference = np.abs(out.curve - np.array(PYCCE[key]))
    print(f"{key}: off PyCCE by {difference.max():.2g}; {np.round(difference, 6).tolist()}")
    assert difference.max() < {(0.0, 1): 3e-6, (0.0, 2): 3e-5, (0.001, 1): 2e-5}[key]


# ---------------------------------------------------------------- what is marked, said or refused

def small(**more):
    ion, a, b, B, nuclei, times, _ = case("singlets 1 mT")
    return clock_echo(ion, a, b, B, nuclei, times, r_pair=100.0, **more)


def test_times_where_the_expansion_fails_are_marked_and_nothing_is_clipped(caplog):
    """Strongly coupled 1H and 19F next to a clock point: single nuclei take the coherence through
    zero, and the pair factors leave every bound."""
    ion = yb_yvo4()
    nuclei = all_of(scattered(["1H", "19F", "89Y", "1H", "19F"], (3.0, 6.0), 3))
    times = np.linspace(0, 2e-3, 21)
    out = clock_echo(ion, 2, 3, (0.002, 0, 0.0005), nuclei, times, r_pair=100.0, samples=32)
    assert out.impossible.any() and not out.usable[np.argmax(out.impossible):].any()
    assert np.abs(out.curve).max() > 2                  # as computed: not clipped
    assert "expansion fails" in caplog.text and "|L| above 1.02 in" in caplog.text
    assert out.t2().seconds is None
    assert "NOT usable" in repr(out)


def test_no_time_without_scatter_pairs_or_enough_bath_states():
    assert "order 1 has no coupling" in small(order=1).t2().why
    assert "one bath state shows no scatter" in small(samples=1).t2().why
    few = small(samples=3)
    assert not few.exhaustive and "bath states leave the curve uncertain" in few.t2().why
    assert "give more samples" in str(few.t2())


def test_the_time_is_an_estimate_at_every_order():
    """Made-up curves in a result of clock_echo: the reason says what the time rests on, and no
    result, with a time or without, speaks of a limit."""
    t = np.linspace(0, 3e-3, 31)
    curve = np.exp(-(t / 1e-3) ** 2)
    flat = np.ones_like(t)
    out = replace(small(samples=10**6, order=3), times=t, curve=curve, envelope=curve,
                  envelope_without=curve, impossible=flat < 0, convergence={"order": curve.copy()})
    assert str(out.t2()).startswith("T2 estimate 1 ms: one order lower changes the curve by 0 (")
    assert "fitted to the curve" in str(out.t2())
    other = replace(out, convergence={"order": curve + 0.2})
    assert str(other.t2()).startswith("T2 estimate 1 ms: one order lower changes the curve by 0.2: "
                                      "the expansion has not converged (")
    two = replace(out, order=2)
    assert "order 2 is not checked" in str(two.t2()) and "up to a third" in " ".join(repr(two).split())
    bumped = np.where(t > 2.6e-3, 0.2, curve)
    later = replace(out, curve=bumped, envelope=bumped, envelope_without=bumped)
    words = str(later.t2())
    assert "the curve rises again" in words and "the time is that of the first decay" in words
    failed = replace(out, impossible=(t > 4e-4) & (t < 1.2e-3))
    assert failed.t2().seconds is None and "move the mean" in failed.t2().why
    assert str(failed.t2()).startswith("no T2 estimate: ")
    assert not failed.usable[t > 4e-4].any()            # nothing after the first failure is fitted
    for result in (out, other, two, later, failed):
        assert "limit" not in str(result.t2()) and "limit" not in repr(result)


def test_order_3_can_state_a_time_shorter_than_the_exact_echo():
    """171Yb3+ at zero field with six 89Y 4 to 7 angstrom away, the Hahn echo: at order 3 one order
    lower changes the curve by 0.013 only, yet the curve is off the exact one by 0.07 and the time
    is 35 ms where the exact echo passes 1/e at 41 ms. So the time is no limit and is not called
    one. The bounds follow what was found: they guard against change and do not show accuracy."""
    ion, nuclei = yb_yvo4(), all_of(scattered(["89Y"] * 6, (3.9, 7.0), 54))
    times = np.linspace(0, 5e-2, 51)
    truth = exact(ion, (2, 3), (0, 0, 0), nuclei, times)
    out = clock_echo(ion, 2, 3, (0, 0, 0), nuclei, times, order=3, r_pair=100.0, samples=10**6)
    off = np.abs(out.curve - truth)[out.usable].max()
    k = int(np.argmax(truth < 1 / np.e))
    later = np.interp(1 / np.e, [truth[k], truth[k - 1]], [times[k], times[k - 1]])
    t2 = out.t2()
    print(f"off by {off:.3g}; {t2}; exact passes 1/e at {1e3 * later:.4g} ms")
    assert off == pytest.approx(0.071, abs=0.005)
    assert t2.seconds < 0.9 * later
    assert str(t2).startswith("T2 estimate 35.02 ms: one order lower changes the curve by 0.013")
    assert "limit" not in str(t2) and "limit" not in repr(out)


def test_order_2_can_be_far_off_without_a_mark_and_order_3_shows_it():
    """Six 89Y 4 to 6 angstrom from 171Yb3+ at zero field, four pi pulses: the ion couples them all
    to one another, and pairs are not enough."""
    ion, nuclei = yb_yvo4(), all_of(scattered(["89Y"] * 6, (3.9, 6.0), 3))
    times = np.linspace(0, 4e-2, 21)
    truth = exact(ion, (2, 3), (0, 0, 0), nuclei, times, 4)
    run = dict(samples=10**6, r_pair=100.0, pulses=4, levels=4)
    two = clock_echo(ion, 2, 3, (0, 0, 0), nuclei, times, order=2, **run)
    three = clock_echo(ion, 2, 3, (0, 0, 0), nuclei, times, order=3, **run)
    # these bounds follow what was found: they guard against change, not accuracy
    assert two.usable.all() and np.abs(two.curve - truth).max() > 0.3
    assert np.abs(three.convergence["order"] - three.curve).max() > 0.2
    assert not str(two.t2()).startswith("T2 upper limit")


def test_min_temperature_counts_the_applied_field():
    """1H at 7 T: the Zeeman splitting alone is h x 298.0 MHz = k x 14.30 mK, far above what the
    moment of the ion adds some angstrom away."""
    nuclei = all_of(scattered(["1H", "1H"], (5.0, 8.0), 1))
    out = clock_echo(singlets(), 0, 1, (0, 0, 7.0), nuclei, [1e-6], order=1, samples=1)
    expected = 6.62607015e-34 * 42.577478e6 * 7.0 / 1.380649e-23
    assert out.min_temperature == pytest.approx(expected, rel=0.01)


@pytest.mark.parametrize("a, b", [(0, 2), (2, 0)])
def test_third_order_uses_the_gap_of_the_level_that_couples(a, b):
    """Levels at 0, 0.05 and 5 GHz; a field along x couples only the upper two. With the middle one
    left out, the third order on the top level is V^3 / (4.95 GHz)^2, whatever the small gap to the
    bottom one."""
    coupling = np.zeros((3, 3))
    coupling[1, 2] = coupling[2, 1] = 30.0                                  # GHz/T
    nothing = np.zeros((3, 3))
    ion = SpinSystem(np.diag([0.0, 0.05, 5.0]), [coupling, nothing, nothing])
    nuclei = all_of([HostNucleus(isotope("1H"), np.array([3.0, 0.0, 0.0]))])
    out = clock_echo(ion, a, b, (0, 0, 0), nuclei, [1e-6], order=1, samples=1, levels=2)
    r3 = 3.0e-10 ** 3
    along = 5.0507837e-27 * isotope("1H").g_n * 1e-7 * 2 / r3           # tesla, mu_N g D_xx
    mixed = 0.5 * 30.0 * along                                          # GHz
    assert out.kept == 2
    assert out.third_order == pytest.approx(mixed ** 3 / 4.95 ** 2, rel=0.01)


def test_several_pulses_are_named():
    out = small(samples=10**6, pulses=4)
    assert out.pulses == 4 and "CPMG with 4 pi pulses" in repr(out)


def test_an_ion_that_nuclear_echo_refuses_names_clock_echo():
    ion, a, b, B, nuclei, times, _ = case("singlets zero field")
    with pytest.raises(ValueError, match=r"starkfield\.clock_echo\.clock_echo"):
        nuclear_echo(ion, a, b, B, nuclei, times, r_pair=10.0)


@pytest.mark.parametrize("more, words", [
    (dict(times=[-1e-6]), "none negative"),
    (dict(order=0), "whole numbers"),
    (dict(samples=1.5), "whole numbers"),
    (dict(r_pair=None), "r_pair"),
    (dict(nuclei=[]), "no nuclei"),
    (dict(b=0), "two different levels"),
    (dict(B=(0, 0)), "three numbers|3"),
    (dict(levels=1), "whole number from 2 to the 3"),
    (dict(system=doublet(G_ER), b=1, B=(0, 0, 0)), "degenerate"),
])
def test_wrong_input(more, words):
    ion, a, b, B, nuclei, times, _ = case("singlets zero field")
    given = dict(system=ion, a=a, b=b, B=B, nuclei=nuclei, times=times, r_pair=10.0)
    given.update(more)
    with pytest.raises(ValueError, match=words):
        clock_echo(**given)


def test_wrong_system_and_too_large_a_cluster():
    with pytest.raises(TypeError, match=r"h\.system\(\)"):
        clock_echo(SpinHamiltonian.from_tensors(g=G_ER, I=0), 0, 1, (0, 0, 1), [], [0.0])
    with pytest.raises(TypeError, match="one SpinSystem"):
        clock_echo(None, 0, 1, (0, 0, 1), [], [0.0])
    nuclei = scattered(["51V"] * 5, (3.0, 6.0), 1)
    with pytest.raises(ValueError, match="more than 4096"):
        clock_echo(singlets(), 0, 2, (0, 0, 0), nuclei, [1e-6], order=4, r_pair=100.0)
