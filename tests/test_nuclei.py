"""The nuclei around the ion: the isotope table, host nuclei, couplings and echo modulation."""
import json
import logging
import time
from importlib.resources import files
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from scipy.constants import h as PLANCK
from scipy.constants import mu_0, physical_constants
from scipy.linalg import eigh

from starkfield import Hamiltonian, Ion, free_ion
from starkfield.cif import read_cif
from starkfield.constants import GHZ, MU_N
from starkfield.hyperfine import (Isotope, SpinHamiltonian, SpinSystem, _bare_system, _couplings,
                                  _spin, _states, isotope, spin_hamiltonian)
from starkfield.nuclei import (EchoModulation, HostNucleus, coupling, field_at, host_nuclei, moment,
                              nuclear_hamiltonian, with_nuclei)

ROWS = json.loads((files("starkfield") / "data" / "isotopes.json").read_text("utf-8"))["isotopes"]


# ---------------------------------------------------------------- the isotope table

def test_table_is_consistent():
    assert len({r["isotope"] for r in ROWS}) == len(ROWS) == 161
    assert [(r["Z"], r["A"]) for r in ROWS] == sorted((r["Z"], r["A"]) for r in ROWS)
    abundance = {}
    for r in ROWS:
        assert r["isotope"] == f"{r['A']}{r['element']}" and (2 * r["I"]) % 2 == r["A"] % 2
        abundance[r["element"]] = abundance.get(r["element"], 0.0) + r["abundance"]
        if r["I"] == 0:
            assert r["mu"] == 0 and r["Q"] == 0
        elif r["I"] < 1:
            assert r["mu"] != 0 and r["Q"] == 0
        else:
            assert r["mu"] != 0 and (r["Q"] is None) == (r["isotope"] == "231Pa")
    assert max(abundance.values()) < 1 + 1e-5


def test_table_agrees_with_its_cross_check():
    """No sign and no factor of two between a value used and the one in 'differences'."""
    for r in ROWS:
        for name, other in r.get("differences", {}).items():
            if name != "not_in_cross_check" and r[name] is not None:
                assert 0.5 < r[name] / other < 2, (r["isotope"], name)


def test_gyromagnetic_ratios_against_codata():
    """g_n mu_N / h (MHz/T) of the proton and the helion against CODATA (scipy.constants)."""
    proton = physical_constants["proton gyromag. ratio in MHz/T"][0]
    assert isotope("1H").g_n * MU_N / GHZ * 1e3 == pytest.approx(proton, rel=1e-8)
    helion = physical_constants["shielded helion gyromag. ratio in MHz/T"][0]
    assert -isotope("3He").g_n * MU_N / GHZ * 1e3 == pytest.approx(helion, rel=1e-4)


def test_unknown_isotope_names_those_of_the_element():
    with pytest.raises(ValueError, match="of Y the table has 89Y$"):
        isotope("Y89")
    with pytest.raises(ValueError, match="of Er the table has 162Er, .*170Er$") as error:
        isotope("165Er")
    assert "Yb" not in str(error.value)
    with pytest.raises(ValueError, match="mass number and then the element"):
        isotope("Xx")


def test_missing_quadrupole_moment_is_said_not_taken_as_zero():
    assert isotope("231Pa").Q is None
    hamiltonian = Hamiltonian(Ion("Er3+", basis="multiplet"), group="D2d")
    values = dict(free_ion("Er3+", source="LaF3"), B20=200.0, B40=-500.0, B44=-700.0)
    with pytest.raises(ValueError, match="no quadrupole moment of unknown"):
        spin_hamiltonian(hamiltonian.solve(values), 0, Isotope("unknown", 1.5, 1.0, None))


# ---------------------------------------------------------------- signs and published numbers

MU_B_J = physical_constants["Bohr magneton"][0]
MU_N_J = physical_constants["nuclear magneton"][0]


def tensor(xx, yy, zz, xy=0.0, xz=0.0, yz=0.0) -> np.ndarray:
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]], float)


@pytest.mark.parametrize("direction, along", [((0, 0, 1), True), ((1, 0, 0), False)])
def test_coupling_is_that_of_two_classical_moments(direction, along):
    """Ion in the lower state of B along z and a proton with m_I = 1/2: both moments point along z.
    On the common axis they attract, side by side they repel."""
    g, r = 6.0, 3.0
    proton = HostNucleus("1H", r * np.array(direction))
    electron, nuclear = g / 2 * MU_B_J, isotope("1H").g_n / 2 * MU_N_J                # J/T, along z
    n = np.array(direction, float)
    classical = -mu_0 / (4 * np.pi) / (r * 1e-10) ** 3 * electron * nuclear * (3 * n[2] ** 2 - 1)
    assert (classical < 0) == along
    # H = I.A.S with S_z = -1/2 (lower state for g > 0) and I_z = +1/2
    quantum = coupling(proton, g * np.eye(3))[2, 2] * (-0.5) * 0.5 * 1e9 * PLANCK
    assert quantum == pytest.approx(classical, rel=1e-7)
    assert -nuclear * field_at(proton, (0, 0, g / 2))[2] == pytest.approx(classical, rel=1e-7)


@pytest.mark.parametrize("position", [(0, -3.6, 1.6), (0, 3.6, 1.6), (-3.6, 0, -1.6),
                                      (3.6, 0, -1.6)])
def test_coupling_is_equation_s7_of_the_171yb_register(position):
    """arXiv:2108.12723, supplement eq. S7: the S_z part of the coupling of 171Yb (g of eq. S2) with
    the four 51V at 3.9 angstrom, H = mu0 mu_B mu_N g_z / (4 pi r^3) S_z
    [3 l n g_vx I_x + 3 m n g_vx I_y + (3 n^2 - 1) g_vz I_z]."""
    r = np.linalg.norm(position)
    l, m, n = np.array(position) / r                                  # noqa: E741
    g_v = isotope("51V").g_n
    prefactor = mu_0 * MU_B_J * MU_N_J * -6.08 / (4 * np.pi * (r * 1e-10) ** 3) / (PLANCK * 1e9)
    expected = prefactor * np.array([3 * l * n * g_v, 3 * m * n * g_v, (3 * n**2 - 1) * g_v])
    A = coupling(HostNucleus("51V", position), np.diag([0.85, 0.85, -6.08]))
    assert A[:, 2] == pytest.approx(expected, rel=1e-7, abs=1e-15)


def test_quadrupole_lines_of_the_51v_register():
    """arXiv:2108.12723: Q/2 pi = 165 kHz of the register gives lines at 330, 660 and 991 kHz (the
    last from the unrounded Q)."""
    vanadium = HostNucleus("51V", (0, -3.6, 1.6), Q=np.diag([0, 0, 165e-6]))
    levels = np.linalg.eigvalsh(nuclear_hamiltonian(vanadium)) * 1e6                # kHz
    assert levels[1::2] == pytest.approx(levels[::2])
    assert np.diff(levels[::2]) == pytest.approx([330, 660, 991], abs=1.5)


# Er:Y2SiO5 site 1, axes (D1, D2, b). The g tensors of Sun et al. (PRB 77, 085124), which both
# papers of Car et al. use, were not read. The ground tensor here is that of McAuslan et al.
# (arXiv:1201.4610, from Guillot-Noel 2006), the excited one Sun's as quoted in arXiv:1809.01058.
# They go with the "orientation II" positions of arXiv:2006.04602, appendix C; a position of
# "orientation I" goes with the tensors turned by C2 about b.
ER_GROUND = tensor(2.92, 8.19, 5.52, -3.08, -3.68, 5.96)
ER_EXCITED = tensor(1.95, 4.23, 7.89, -2.21, -3.58, 4.99)
C2 = np.diag([-1.0, -1.0, 1.0])                              # about b: orientation I <-> II
Y372, Y495, Y546 = (1.79, -2.15, 2.45), (1.66, 1.88, -4.27), (1.01, 5.11, 1.64)


def from_d1(degrees) -> np.ndarray:
    return np.array([np.cos(np.radians(degrees)), np.sin(np.radians(degrees)), 0.0])


def er_ions(turned=False) -> list[SpinHamiltonian]:
    """Ground and excited state."""
    return [SpinHamiltonian.from_tensors(g=C2 @ g @ C2 if turned else g, I=0)
            for g in (ER_GROUND, ER_EXCITED)]


def er_splittings(position, tesla, degrees=225, turned=False, states=(0, 0)):
    """(Delta_g, Delta_e in kHz, contrast of the one state against the other)."""
    pair = [h.system() for h in er_ions(turned)]
    echo = EchoModulation(pair, *states, tesla * from_d1(degrees), [HostNucleus("89Y", position)])
    assert echo.frozen
    row = echo.frequencies[0]
    return row.a[0] * 1e6, row.b[0] * 1e6, row.contrast


def exact_optical_echo(ions, nuclei, B, tau):
    """Two-pulse echo between the lowest states of two electronic states of an ion, each with the
    nuclei in one matrix; ideal pulses on the line between the two states of the bare ion."""
    full = [eigh(with_nuclei(h, nuclei).hamiltonian(B)) for h in ions]
    low = [eigh(h.system().hamiltonian(B))[1][:, 0] for h in ions]
    rest = len(full[0][0]) // len(low[0])
    M = np.kron(np.outer(low[0], low[1].conj()), np.eye(rest))       # excited -> ground
    out = []
    for t in tau:
        g, e = [(V * np.exp(-2j * np.pi * 1e9 * w * t)) @ V.conj().T for w, V in full]
        first = g @ M @ e.conj().T
        second = e @ (M.conj().T @ first @ M.conj().T) @ g.conj().T
        out.append(np.trace(M @ second) / rest)
    return np.real(out)


def test_er_yso_ground_g_factor_at_50_degrees():
    """arXiv:2006.04602, section III: g = 4.8 with the field at 50 degrees from D1."""
    assert np.linalg.norm(ER_GROUND @ from_d1(50)) == pytest.approx(4.8, abs=0.05)


def test_er_yso_zeeman_coefficients():
    """arXiv:1709.01959, Fig. 1, prints 43 and 16 GHz/T with the field at 225 degrees. These
    tensors give 43 and 16 at 220 degrees, and 55 and 24 at 225."""
    def at(degrees):
        return [np.linalg.norm(g @ from_d1(degrees)) * MU_B_J / PLANCK / 1e9
                for g in (ER_GROUND, ER_EXCITED)]

    assert at(220) == pytest.approx([43, 16], abs=0.5)
    assert at(225) == pytest.approx([55.4, 24.5], abs=0.1)


@pytest.mark.parametrize("position, tesla, ours, printed, reversed_moments", [
    (Y372, 0.050, 0.2024, 0.211, 0.140), (Y495, 0.050, 0.2245, 0.254, 0.036),
    (Y495, 0.133, 0.0464, 0.048, 0.012)])
def test_er_yso_contrasts_of_figure_4(position, tesla, ours, printed, reversed_moments):
    """arXiv:2006.04602, Fig. 4 (lowest spin states, 50 degrees): branching contrast read off the
    plot, to about 0.005. Two values agree within 0.01. At 4.95 angstrom and 50 mT the plot shows at
    least 0.254 and we get 0.224: a difference that is not explained. The states with reversed
    moments give 0.14, 0.04 and 0.01."""
    rho = er_splittings(position, tesla, 50)[2]
    assert rho == pytest.approx(ours, abs=5e-4)
    assert (abs(rho - printed) < 0.01) == (ours != 0.2245)
    assert er_splittings(position, tesla, 50, states=(1, 1))[2] == pytest.approx(
        reversed_moments, abs=5e-4)


def test_er_yso_yttrium_at_3_72_angstrom():
    """arXiv:1709.01959, page 3: Delta_g = 260 kHz, Delta_e = 231 kHz, rho = 0.19 for the field at
    225 degrees; its strength is not stated there. Nothing is fitted: at 40 mT 262 and 225 kHz,
    0.20 (at 67 mT it would be 272, 244, 0.19)."""
    g, e, rho = er_splittings(Y372, 0.040)
    assert g == pytest.approx(260, rel=0.03) and e == pytest.approx(231, rel=0.03)
    assert rho == pytest.approx(0.19, abs=0.02)


@pytest.mark.parametrize("position", [Y372, Y546])
def test_er_yso_both_printed_positions_give_the_same_numbers(position):
    """Orientations I and II are a C2 rotation about b apart, tensor and neighbour alike."""
    one = er_splittings(position, 0.040)
    other = er_splittings(C2 @ position, 0.040, turned=True)
    assert other == pytest.approx(one, rel=1e-10)


@pytest.mark.parametrize("tesla, ours, printed, reversed_moments", [
    (0.040, (218.8, 190.1), (49, 33), (64.4, 38.7, 0.25)),
    (0.067, (274.4, 246.0), (41, 41), (45.3, 49.6, 0.50))])
def test_er_yso_yttrium_at_5_46_angstrom_is_not_reproduced(tesla, ours, printed, reversed_moments):
    """arXiv:1709.01959 fits 49 and 33 kHz at 40 mT and 41 and 41 kHz at 67 mT to its echoes. The
    lowest states give 219 and 190, 274 and 246 kHz (contrast 0.01), in agreement with the exact
    levels and echo of ion and nucleus: the printed numbers are not reproduced. Observed, not
    explained: the upper states of both, that is both moments reversed, come near the print."""
    y, B = [HostNucleus("89Y", Y546)], tesla * from_d1(225)
    g, e, _ = er_splittings(Y546, tesla)
    assert (g, e) == pytest.approx(ours, rel=1e-3)
    exact = [np.diff(with_nuclei(h, y).levels(B)[:2])[0] * 1e6 for h in er_ions()]
    assert exact == pytest.approx([g, e], rel=1e-4)
    pair = [h.system() for h in er_ions()]
    tau = np.linspace(0, 20e-6, 81)
    assert exact_optical_echo(er_ions(), y, B, tau) == pytest.approx(
        EchoModulation(pair, 0, 0, B, y).two_pulse(tau), abs=1e-3)
    assert min(g / printed[0], e / printed[1]) > 4
    assert er_splittings(Y546, tesla, states=(1, 1)) == pytest.approx(reversed_moments, abs=0.1)


# ---------------------------------------------------------------- echo modulation

DOUBLET = tensor(2.0, 3.0, 2.5, 0.4, 0.2, -0.3)
TAU = np.linspace(0, 6e-6, 121)


def two_neighbours(quadrupole=True) -> list[HostNucleus]:
    Q = (tensor(-174, -134, 308, -400, -300, -185), tensor(-131, 400, -269, 158, -14, 171))
    return [HostNucleus(name, at, Q=q * 1e-6 if quadrupole else None)
            for name, at, q in zip(("7Li", "23Na"), ((2.6, 1.3, 2.0), (-3.0, -2.0, 1.3)), Q)]


def exact_echo(full, ion, a, b, B, tau, T=None):
    """The echo of the whole system (ion and nuclei in one matrix) with ideal pulses that act on the
    two states of the bare ion: the coherence pathway of the two-pulse or the stimulated echo."""
    w, V = eigh(full.hamiltonian(B))
    rest = full.dim // ion.dim
    v = eigh(ion.hamiltonian(B))[1]

    def ket(i, j):
        return np.kron(np.outer(v[:, i], v[:, j].conj()), np.eye(rest))

    def evolve(rho, t):
        U = (V * np.exp(-2j * np.pi * 1e9 * w * t)) @ V.conj().T
        return U @ rho @ U.conj().T

    swap, start = ket(a, b) + ket(b, a), ket(a, b)
    out = []
    for t in tau:
        first = evolve(start, t)
        if T is None:
            signal = np.trace(start @ evolve(swap @ first @ swap, t))
        else:                               # second pulse stores a population, third reads it
            stored_a = swap @ evolve(first @ swap, T)
            stored_b = evolve(swap @ first, T) @ swap
            signal = np.trace(start @ evolve(stored_a + stored_b, t)) / 2
        out.append(signal / rest)
    return np.real(out)


def test_spin_half_is_the_printed_closed_form():
    """Eq. 5 of arXiv:1709.01959 (amplitude), with rho = 4 p (1 - p), p the overlap of the nuclear
    states of the two ion states: taken here from the eigenvectors, not from the field angle."""
    s = SpinHamiltonian.from_tensors(g=DOUBLET, I=0).system()
    B, y = (0.01, -0.02, 0.015), HostNucleus("89Y", (1.5, 2.0, -1.0))
    echo = EchoModulation(s, 0, 1, B, [y])
    solved = [eigh(nuclear_hamiltonian(y, m, B)) for m in echo.moments]
    p = abs(solved[0][1][:, 0].conj() @ solved[1][1][:, 0]) ** 2
    wa, wb = (2 * np.pi * 1e9 * (e[1] - e[0]) for e, _ in solved)
    assert 4 * p * (1 - p) > 0.1
    assert echo.two_pulse(TAU) == pytest.approx(
        1 - 4 * p * (1 - p) / 2 * (1 - np.cos(wa * TAU)) * (1 - np.cos(wb * TAU)), abs=1e-12)


@pytest.mark.parametrize("T", [None, 2.3e-6])
@pytest.mark.parametrize("quadrupole", [True, False])
def test_echo_against_exact_propagation(quadrupole, T):
    """Two quadrupolar nuclei (or the same without Q) in a field where the ion can be frozen. What
    differs is what is left out: the error of the splittings (below 0.7 kHz here, times 2 pi 6 us =
    0.03 rad per nucleus) and the coupling between the two nuclei (below 0.1 kHz)."""
    h = SpinHamiltonian.from_tensors(g=DOUBLET, I=0)
    s, nuclei = h.system(), two_neighbours(quadrupole)
    B = (-0.033, -0.035, 0.012)
    echo = EchoModulation(s, 0, 1, B, nuclei)
    assert echo.frozen and echo.second_order < 0.7e-6
    V = echo.two_pulse(TAU) if T is None else echo.three_pulse(TAU, T)
    assert 1 - V.min() > 0.2                                           # there is something to test
    assert exact_echo(with_nuclei(h, nuclei), s, 0, 1, B, TAU, T) == pytest.approx(V, abs=0.02)


def test_the_real_part_is_taken_of_the_product():
    """For spins above 1/2 the amplitude of one nucleus is complex: the product of the two real parts
    is off by 0.09 in this case, more than the exact propagation above allows."""
    s = SpinHamiltonian.from_tensors(g=DOUBLET, I=0).system()
    B, nuclei = (-0.033, -0.035, 0.012), two_neighbours()
    one = [EchoModulation(s, 0, 1, B, [n]).two_pulse(TAU) for n in nuclei]
    both = EchoModulation(s, 0, 1, B, nuclei).two_pulse(TAU)
    assert np.abs(one[0] * one[1] - both).max() > 0.05


@pytest.mark.parametrize("tesla, least", [(1e-4, 0.5), (3e-4, 0.2)])
def test_echo_where_the_ion_cannot_be_frozen(tesla, least, caplog):
    """A proton at 2.5 angstrom couples by 5 MHz; the two states are 7 and 21 MHz apart. The frozen
    ion is then wrong by the order of the echo itself, and says so."""
    h = SpinHamiltonian.from_tensors(g=tensor(3, 8, 5, 1, 0.5, -1), I=0)
    s, proton = h.system(), [HostNucleus("1H", (2.0, 0.5, 1.5))]
    B = tesla * np.array([0.6, 0.3, 0.74])
    with caplog.at_level(logging.WARNING, logger="starkfield.nuclei"):
        echo = EchoModulation(s, 0, 1, B, proton)
    assert not echo.frozen and "with_nuclei" in caplog.text and "MHz" in caplog.text
    error = exact_echo(with_nuclei(h, proton), s, 0, 1, B, TAU) - echo.two_pulse(TAU)
    assert np.abs(error).max() > least


def test_zero_field_singlets_of_171yb_are_told_to_be_second_order(caplog):
    """171Yb:YVO4 at B = 0: the qubit states have no moment, so all the ion does to a 51V is second
    order. The warning's estimate is that of the shift of the quadrupole lines in the exact system."""
    yb = SpinHamiltonian.from_tensors(g=np.diag([0.85, 0.85, -6.08]),
                                      A=np.diag([0.675, 0.675, -4.82]), I=0.5)
    s = yb.system()
    vanadium = HostNucleus("51V", (0, -3.6, 1.6), Q=np.diag([0, 0, 165e-6]))
    with caplog.at_level(logging.WARNING, logger="starkfield.nuclei"):
        echo = EchoModulation(s, 2, 3, (0, 0, 0), [vanadium])
    assert not echo.frozen and "wrong by up to" in caplog.text
    assert np.abs(echo.moments).max() < 1e-9
    assert echo.two_pulse(TAU) == pytest.approx(1, abs=1e-12)
    levels = with_nuclei(yb, [vanadium]).levels()
    frozen = np.linalg.eigvalsh(nuclear_hamiltonian(vanadium))
    exact = max(np.ptp(levels[8 * k: 8 * k + 8] - frozen) for k in (2, 3))   # 8 levels per state
    assert echo.second_order == pytest.approx(exact, rel=1e-6)
    assert echo.second_order == pytest.approx(1.7373e-6, rel=1e-3)


@pytest.mark.parametrize("name", ["89Y", "7Li", "51V", "209Bi"])
def test_second_order_bounds_what_the_frozen_ion_gets_wrong(name):
    """Random doublets, fields, positions and quadrupole tensors where the ion counts as frozen:
    no nuclear splitting of the exact ion and nucleus differs from the frozen one by more than
    second_order, and in some case by as much."""
    rng = np.random.default_rng(5)
    ratios = []
    while len(ratios) < 150:
        a = 4 * rng.normal(size=(3, 3))
        h = SpinHamiltonian.from_tensors(g=a + a.T, I=0)
        at, B = rng.normal(size=3), rng.normal(size=3)
        at *= rng.uniform(2.0, 4.0) / np.linalg.norm(at)
        B *= 10 ** rng.uniform(-2.5, -0.5) / np.linalg.norm(B)
        Q = None
        if isotope(name).I >= 1:
            q = rng.normal(size=(3, 3))
            q = q + q.T - 2 * np.trace(q) / 3 * np.eye(3)
            Q = q * 10 ** rng.uniform(-6, -3.5) / np.abs(q).max()
        nucleus = HostNucleus(name, at, Q=Q)
        echo = EchoModulation(h.system(), 0, 1, B, [nucleus])
        if not echo.frozen:
            continue
        m = round(2 * nucleus.isotope.I) + 1
        levels = with_nuclei(h, [nucleus]).levels(B)
        worst = max(np.abs(np.diff(levels[k * m:(k + 1) * m]) - np.diff(np.linalg.eigvalsh(
            nuclear_hamiltonian(nucleus, echo.moments[k], B)))).max() for k in (0, 1))
        assert worst <= echo.second_order * (1 + 1e-6) + 1e-12
        ratios.append(worst / max(echo.second_order, 1e-12))
    assert max(ratios) > 0.99


def test_second_order_of_an_ion_with_more_states_than_are_diagonalised():
    """A doublet with its own nuclear spin 9/2 has 20 states, more than the 16 that enter the
    diagonalisation in full: the reported value is still the change of the exact splitting."""
    h = SpinHamiltonian.from_tensors(g=np.diag([3.0, 8, 5]), A=np.diag([0.6, 0.9, 0.7]), I=4.5)
    rng, ratios = np.random.default_rng(2), []
    for _ in range(30):
        at, B = rng.normal(size=3), rng.normal(size=3)
        at *= rng.uniform(2.0, 4.0) / np.linalg.norm(at)
        B *= 10 ** rng.uniform(-2.0, -0.5) / np.linalg.norm(B)
        nucleus = HostNucleus("89Y", at)
        echo = EchoModulation(h.system(), 0, 1, B, [nucleus])
        if echo.frozen:
            levels = with_nuclei(h, [nucleus]).levels(B)
            worst = max(abs(levels[2 * k + 1] - levels[2 * k] - np.ptp(np.linalg.eigvalsh(
                nuclear_hamiltonian(nucleus, echo.moments[k], B)))) for k in (0, 1))
            ratios.append(worst / echo.second_order)
    assert len(ratios) > 10 and 0.98 < min(ratios) and max(ratios) < 1.02


@pytest.mark.parametrize("states", [30, 32])
def test_up_to_32_states_of_the_ion_enter_in_full(states):
    """An ion with real matrix elements: the second order then leaves the two levels of a spin 1/2
    alone, and what changes their splitting is the third order, through any of the ion's states."""
    rng = np.random.default_rng(4)

    def real(scale):
        a = rng.normal(size=(states, states))
        return scale * (a + a.T) / 2

    ion = SpinSystem(np.diag(np.arange(states) * 1.0), [real(14.0) for _ in range(3)])
    B = (0.001, 0.002, 0.0015)
    for at in ((1.2, -1.1, 1.3), (-0.8, 1.6, 0.9), (1.7, 0.9, -0.6)):
        nucleus = HostNucleus("1H", at)
        echo = EchoModulation(ion, 0, 1, B, [nucleus])
        levels = with_nuclei(ion, [nucleus]).levels(B)
        worst = max(abs(levels[2 * k + 1] - levels[2 * k] - np.ptp(np.linalg.eigvalsh(
            nuclear_hamiltonian(nucleus, echo.moments[k], B)))) for k in (0, 1))
        assert echo.frozen and worst == pytest.approx(echo.second_order, rel=1e-3)


def test_the_delay_warning_for_er_yso_between_0_1_and_0_6_tesla(caplog):
    """Neighbours at ligand distances, along and across the field: the frozen ion holds, and delays
    to 10 us warn in one case only, 0.1 T at 225 degrees, where the 17O is wrong by 4.5 kHz."""
    nuclei = [HostNucleus("89Y", Y372), HostNucleus("29Si", (-2.3, 1.9, 1.2)),
              HostNucleus("17O", (1.2, 1.5, -1.1), Q=tensor(-40, 10, 30, 25, -15, 20) * 1e-5)]
    pair = [h.system() for h in er_ions()]
    told = []
    with caplog.at_level(logging.WARNING, logger="starkfield.nuclei"):
        for tesla in (0.1, 0.3, 0.6):
            for direction in ((1, 0, 0), (0, 1, 0), (0, 0, 1), from_d1(225), (1, 1, 1)):
                B = tesla * np.array(direction) / np.linalg.norm(direction)
                echo = EchoModulation(pair, 0, 0, B, nuclei)
                caplog.clear()
                echo.two_pulse(np.linspace(0, 10e-6, 11))
                assert echo.frozen, (tesla, direction)
                if caplog.records:
                    told.append((tesla, direction, echo.second_order))
    assert len(told) == 1 and told[0][0] == 0.1 and told[0][1] == pytest.approx(from_d1(225))
    assert told[0][2] == pytest.approx(4.5e-6, rel=0.01)


def without_direct_coupling(h, nuclei) -> SpinSystem:
    """A doublet and spin-1/2 nuclei in one matrix with no coupling of the nuclei to each other:
    what is between them goes through the ion. Built from coupling()."""
    ion, n, S = h.system(), len(nuclei), _spin(0.5)
    H0 = np.kron(ion.H0, np.eye(2**n)).astype(complex)
    H1 = [np.kron(x, np.eye(2**n)).astype(complex) for x in ion.H1]
    for k, nucleus in enumerate(nuclei):
        I = [np.kron(np.eye(2**k), np.kron(s, np.eye(2 ** (n - k - 1)))) for s in S]
        A = coupling(nucleus, h.g)
        H0 += sum(A[a, b] * np.kron(S[b], I[a]) for a in range(3) for b in range(3))
        for c in range(3):
            H1[c] -= nucleus.isotope.g_n * MU_N / GHZ * np.kron(np.eye(2), I[c])
    return SpinSystem(H0, H1)


@pytest.mark.parametrize("name, positions, B, found", [
    ("1H", ((-1.04, -1.93, 0.17), (0.98, -0.51, -1.9)), (0.08721, -0.247697, -0.145054), 0.073),
    ("19F", ((-0.165, -0.317, 2.141), (-0.739, 2.04, 0.055), (-1.136, -1.735, -0.639),
             (0.602, 0.779, 1.934), (0.542, 1.958, -0.763), (-1.441, 1.593, -0.311)),
     (0.000683, 0.001024, 0.000244), 0.26)])
def test_what_the_nuclei_do_to_each_other_through_the_ion(name, positions, B, found, caplog):
    """Just below the delay warning (a phase of 0.1 radian), exact matrix without direct coupling
    against two_pulse, which takes the nuclei as independent. The six 19F at 1.3 mT give 0.26, the
    largest of 775 random cases of 2 to 6 equal nuclei: what was found, not a bound."""
    h = SpinHamiltonian.from_tensors(g=DOUBLET, I=0)
    nuclei = [HostNucleus(name, at) for at in positions]
    alone = [HostNucleus(name, positions[0])]
    assert without_direct_coupling(h, alone).levels(B) == pytest.approx(
        with_nuclei(h, alone).levels(B), abs=1e-12)
    with caplog.at_level(logging.WARNING, logger="starkfield.nuclei"):
        echo = EchoModulation(h.system(), 0, 1, B, nuclei)
        tau = np.linspace(0, 0.099 / (2 * np.pi * 1e9 * echo.second_order), 601)
        V = echo.two_pulse(tau)
    assert echo.frozen and not caplog.records
    exact = exact_echo(without_direct_coupling(h, nuclei), h.system(), 0, 1, B, tau)
    assert np.abs(exact - V).max() == pytest.approx(found, abs=0.005)


def test_the_delay_warning_is_a_phase_of_0_1_radian(caplog):
    nuclei = [HostNucleus("1H", (-1.04, -1.93, 0.17))]
    s = SpinHamiltonian.from_tensors(g=DOUBLET, I=0).system()
    echo = EchoModulation(s, 0, 1, (0.08721, -0.247697, -0.145054), nuclei)
    delay = 1 / (2 * np.pi * 1e9 * echo.second_order)                    # one radian
    with caplog.at_level(logging.WARNING, logger="starkfield.nuclei"):
        echo.two_pulse(0.09 * delay)
        assert not caplog.records
        echo.two_pulse(0.11 * delay)
    assert "a phase, not the error of the echo" in caplog.text
    assert "through the ion" in caplog.text and "through the ion" in EchoModulation.__doc__


@pytest.mark.parametrize("three", [False, True])
def test_delays_too_long_for_the_frozen_ion_are_told_once(three, caplog):
    """89Y, 29Si and 19F on the optical line of Er at 3 mT: the frozen ion holds for the
    splittings, but its error of them is a phase of many radians after 10 us."""
    nuclei = [HostNucleus(n, at) for n, at in zip(
        ("89Y", "29Si", "19F"), ((-2.1, 3.3, 0.1), (0.6, 2.4, -1.9), (2.1, 0.9, 0.0)))]
    B, tau = 0.003 * from_d1(45), np.linspace(0, 10e-6, 201)
    with caplog.at_level(logging.WARNING, logger="starkfield.nuclei"):
        echo = EchoModulation([h.system() for h in er_ions()], 0, 0, B, nuclei)
        assert echo.frozen and not caplog.records
        if three:
            echo.three_pulse(1e-9, 1e-9)
            assert not caplog.records
            echo.three_pulse(1e-9, 10e-6)
            echo.three_pulse(5e-6, 5e-6)
        else:
            echo.two_pulse(1e-9)
            assert not caplog.records
            error = exact_optical_echo(er_ions(), nuclei, B, tau) - echo.two_pulse(tau)
            assert np.abs(error).max() > 0.3
            echo.two_pulse(tau)
    assert len(caplog.records) == 1 and "delays" in caplog.text


def test_abundance_nought_and_one():
    s = SpinHamiltonian.from_tensors(g=DOUBLET, I=0).system()
    B = (0.01, -0.02, 0.015)

    def trace(abundance):
        return EchoModulation(s, 0, 1, B, [HostNucleus("89Y", (1.5, 2, -1), abundance)]).two_pulse(
            TAU)

    assert trace(0.0) == pytest.approx(1, abs=1e-15)
    assert trace(0.3) == pytest.approx(0.7 + 0.3 * trace(1.0), abs=1e-14)


@pytest.mark.parametrize("T", [None, 1.7e-6])
@pytest.mark.parametrize("names", [("183W",), ("6Li", "7Li")])
def test_abundance_is_the_average_over_occupations(names, T):
    """Each position holds one of the isotopes or none with spin: the sum over every occupation of a
    small cluster, weighted with its probability."""
    s = SpinHamiltonian.from_tensors(g=DOUBLET, I=0).system()
    B = (0.01, -0.02, 0.015)
    positions = [(2.0, 1.0, 1.5), (-1.5, 2.0, 1.0), (1.0, -2.5, -1.0), (-2.0, -1.0, -2.0)]
    share = {n: isotope(n).abundance for n in names}                       # 183W: 0.1431
    Q = tensor(-40, 10, 30, 25, -15, 20) * 1e-6

    def nucleus(name, at, abundance):
        return HostNucleus(name, at, abundance, Q=Q if isotope(name).I >= 1 else None)

    def trace(nuclei):
        echo = EchoModulation(s, 0, 1, B, nuclei)
        return echo.two_pulse(TAU) if T is None else echo.three_pulse(TAU, T)

    mixed = trace([nucleus(n, at, share[n]) for at in positions for n in names])
    total = 0.0
    for occupation in product((None, *names), repeat=len(positions)):
        weight = np.prod([share[n] if n else 1 - sum(share.values()) for n in occupation])
        present = [nucleus(n, at, 1.0) for n, at in zip(occupation, positions) if n]
        total = total + weight * trace(present)
    assert 1 - mixed.min() > 1e-3
    assert mixed == pytest.approx(total, abs=1e-12)


def test_what_is_refused():
    h = SpinHamiltonian.from_tensors(g=DOUBLET, I=0)
    y = HostNucleus("89Y", (1.5, 2, -1))
    with pytest.raises(TypeError, match="h.system"):
        EchoModulation(h, 0, 1, (0, 0, 0.1), [y])
    with pytest.raises(ValueError, match="two different states"):
        EchoModulation(h.system(), 1, -1, (0, 0, 0.1), [y])
    with pytest.raises(ValueError, match="there is no state 2"):
        EchoModulation(h.system(), 0, 2, (0, 0, 0.1), [y])
    with pytest.raises(ValueError, match="degenerate"):
        EchoModulation(h.system(), 0, 1, (0, 0, 0), [y])
    with pytest.raises(ValueError, match="more than one atom"):
        EchoModulation(h.system(), 0, 1, (0, 0, 0.1), [y, y])
    with pytest.raises(ValueError, match="no nuclear spin"):
        HostNucleus(Isotope("16O", 0, 0.0), (1, 0, 0))
    with pytest.raises(ValueError, match="between 0 and 1"):
        HostNucleus("89Y", (1, 0, 0), 1.2)
    with pytest.raises(ValueError, match="choose one isotope"):
        with_nuclei(h, [y, y])
    many = [HostNucleus("89Y", (3 * k, 2, 1)) for k in range(12)]
    with pytest.raises(ValueError, match="8192 states, more than the 4096"):
        with_nuclei(h, many)


# ---------------------------------------------------------------- ion and nuclei in one matrix

def test_moment_is_minus_the_slope_of_the_level():
    s = SpinHamiltonian.from_tensors(g=np.diag([0.85, 0.85, -6.08]),
                                     A=np.diag([0.675, 0.675, -4.82]), I=0.5).system()
    B, step = np.array([0.02, 0.03, 0.05]), 1e-5
    for state in range(4):
        slope = [(s.levels(B + step * e)[state] - s.levels(B - step * e)[state]) / (2 * step)
                 for e in np.eye(3)]
        assert moment(s, state, B) == pytest.approx(-np.array(slope) * GHZ / MU_B_J * PLANCK * 1e9
                                                    / GHZ, rel=1e-6)


@pytest.mark.parametrize("name", ["89Y", "51V"])
def test_one_nucleus_is_the_spin_hamiltonian_with_its_coupling(name):
    """with_nuclei builds H from moments and fields; from_tensors from A of coupling()."""
    g = tensor(3, 8, 5, 1, 0.5, -1)
    Q = tensor(-40, 10, 30, 25, -15, 20) * 1e-6 if name == "51V" else None
    n = HostNucleus(name, (1.2, -1.6, 0.9), Q=Q)
    h = SpinHamiltonian.from_tensors(g=g, I=0)
    expected = SpinSystem.from_tensors(g=g, A=coupling(n, g), I=n.isotope.I, Q=Q,
                                       g_n=n.isotope.g_n)
    B = (0.001, 0.0005, -0.002)
    assert with_nuclei(h, [n]).levels(B) == pytest.approx(expected.levels(B), abs=1e-12)


def test_the_nuclei_keep_their_own_dipole_coupling():
    """An ion without moment and two protons 2 angstrom apart along z: the Pake levels -d/2 (twice),
    0 and d, d = mu0 (g_n mu_N)^2 / (4 pi r^3), each twice for the two states of the ion."""
    ion = SpinHamiltonian.from_tensors(g=np.zeros((3, 3)), I=0)
    protons = [HostNucleus("1H", (3, 0, z)) for z in (-1.0, 1.0)]
    d = mu_0 * (isotope("1H").g_n * MU_N_J) ** 2 / (4 * np.pi * (2e-10) ** 3) / (PLANCK * 1e9)
    levels = with_nuclei(ion, protons).levels()
    assert levels == pytest.approx(np.repeat([-d / 2, -d / 2, 0, d], 2), rel=1e-7, abs=1e-12)


# ---------------------------------------------------------------- from a crystal

CIF = """data_test
_cell_length_a 10
_cell_length_b 10
_cell_length_c 12
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
_symmetry_equiv_pos_as_xyz
'x, y, z'
'-x, -y, z'
'-y, x, z'
'y, -x, z'
'x, -y, z'
'-x, y, z'
'-y, -x, z'
'y, x, z'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Y1 Y 0.0 0.0 0.0 1
Li1 Li 0.12 0.23 0.05 0.5
Tc1 Tc 0.0 0.0 0.5 1
Ar1 Ar 0.5 0.5 0.0 1
"""
LISTED = np.array([0.12 * 10, 0.23 * 10, 0.05 * 12])                  # angstrom


def radial(position, size=1e-4) -> np.ndarray:
    n = position / np.linalg.norm(position)
    return size * (3 * np.outer(n, n) - np.eye(3))


@pytest.fixture
def crystal(tmp_path):
    path = tmp_path / "test.cif"
    path.write_text(CIF)
    return read_cif(path)


def turned(angle=0.7, tilt=0.4) -> np.ndarray:
    c, s, C, S = np.cos(angle), np.sin(angle), np.cos(tilt), np.sin(tilt)
    return (np.array([[1, 0, 0], [0, C, -S], [0, S, C]])
            @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]))


def test_quadrupole_tensor_turns_with_each_neighbour(crystal):
    """A tensor along the line to the ion on the listed atom stays so on all eight images (mirrors
    among them), in any axes; 6Li gets the same field gradient with its own Q."""
    R = turned()
    nuclei = host_nuclei(crystal, "Y1", 4.0, R, quadrupole={"Li1": radial(LISTED)})
    assert sorted(n.isotope.name for n in nuclei) == ["6Li"] * 8 + ["7Li"] * 8
    ratio = (isotope("6Li").Q / 1) / (isotope("7Li").Q / 3)
    for n in nuclei:
        factor = 1.0 if n.isotope.name == "7Li" else ratio
        assert n.Q == pytest.approx(factor * radial(n.position), abs=1e-12)
        assert n.abundance == pytest.approx(0.5 * n.isotope.abundance)
        assert n.distance == pytest.approx(np.linalg.norm(LISTED)) and n.label == "Li1"
    seven = [n for n in nuclei if n.isotope.name == "7Li"]
    images = {tuple(np.round(R.T @ n.position, 6)) for n in seven}
    assert len(images) == 8 and tuple(np.round(LISTED, 6)) in images


def test_host_nuclei_says_what_it_leaves_out(crystal, caplog):
    with caplog.at_level(logging.WARNING, logger="starkfield.nuclei"):
        nuclei = host_nuclei(crystal, "Y1", 7.5, "crystal")
    assert "no data for the nuclei of Tc" in caplog.text
    assert "Ar" not in caplog.text                        # argon has no natural isotope with spin
    assert "no quadrupole tensor for 6Li on Li1, 7Li on Li1" in caplog.text
    assert {n.isotope.name for n in nuclei} == {"6Li", "7Li"} and all(n.Q is None for n in nuclei)
    assert np.all(np.diff([n.distance for n in nuclei]) > -1e-9)
    caplog.clear()
    enriched = Isotope("7Li", 1.5, isotope("7Li").mu, isotope("7Li").Q, 1.0)
    only = host_nuclei(crystal, "Y1", 4.0, "crystal", isotopes=[enriched],
                       quadrupole={"Li1": radial(LISTED)})
    assert len(only) == 8 and only[0].abundance == 0.5 and not caplog.text
    with caplog.at_level(logging.WARNING, logger="starkfield.nuclei"):
        assert host_nuclei(crystal, "Y1", 4.0, "crystal", isotopes=["89Y"]) == []
    assert "no position within 4 angstrom holds 89Y" in caplog.text


def test_host_nuclei_refuses(crystal):
    with pytest.raises(ValueError, match="right-handed"):
        host_nuclei(crystal, "Y1", 4.0, np.diag([1.0, 1.0, -1.0]))
    with pytest.raises(TypeError, match="axes"):
        host_nuclei(crystal, "Y1", 4.0)
    with pytest.raises(ValueError, match="symmetry of its site"):
        host_nuclei(crystal, "Y1", 4.0, "crystal", quadrupole={"Y1": tensor(1, 2, -3) * 1e-4})
    with pytest.raises(ValueError, match="no site 'Li'"):
        host_nuclei(crystal, "Y1", 4.0, "crystal", quadrupole={"Li": radial(LISTED)})
    with pytest.raises(ValueError, match="abundance above zero"):
        host_nuclei(crystal, "Y1", 4.0, "crystal",
                    isotopes=[Isotope("own", 0.5, 1.0, 0.0, 0.0)])


def test_turning_everything_changes_nothing(crystal):
    """Crystal axes, g tensor and field turned together; turning the axes alone does change it."""
    R = turned()
    g, B = tensor(3, 8, 5, 1, 0.5, -1), np.array([0.01, -0.02, 0.015])

    def numbers(axes, g, B):
        nuclei = host_nuclei(crystal, "Y1", 4.0, axes, quadrupole={"Li1": radial(LISTED)})
        echo = EchoModulation(SpinHamiltonian.from_tensors(g=g, I=0).system(), 0, 1, B, nuclei)
        rows = np.concatenate([np.r_[row.a, row.b] for row in echo.frequencies])
        return rows, np.r_[echo.two_pulse(TAU), echo.three_pulse(TAU, 1e-6)]

    rows, trace = numbers("crystal", g, B)
    turned_rows, turned_trace = numbers(R, R @ g @ R.T, R @ B)
    assert turned_rows == pytest.approx(rows, rel=1e-9) and turned_trace == pytest.approx(
        trace, abs=1e-9)
    wrong_rows, wrong_trace = numbers(R, g, B)
    assert np.abs(wrong_rows / rows - 1).max() > 0.05 and np.abs(wrong_trace - trace).max() > 0.05


def test_speed_for_spin_half():
    """The requirement: 1e6 position-times per second, a few hundred nuclei within a second."""
    s = SpinHamiltonian.from_tensors(g=DOUBLET, I=0).system()
    rng = np.random.default_rng(1)
    nuclei = [HostNucleus("89Y", at, 0.5) for at in rng.uniform(-20, 20, (300, 3))]
    tau = np.linspace(0, 1e-4, 10000)
    start = time.perf_counter()
    echo = EchoModulation(s, 0, 1, (0.03, 0.0, 0.02), nuclei)
    echo.two_pulse(tau[:1000])
    built = time.perf_counter()
    echo.two_pulse(tau)
    two = time.perf_counter()
    echo.three_pulse(tau, 1e-5)
    three = time.perf_counter()
    assert built - start < 1.0
    assert 300 * len(tau) / (two - built) > 1e6 and 300 * len(tau) / (three - two) > 1e6


def test_deuterium_of_a_file_is_2h(tmp_path):
    path = tmp_path / "heavy.cif"
    path.write_text(CIF.replace("Tc1 Tc", "D1 D"))
    nuclei = host_nuclei(read_cif(path), "Y1", 7.0, "crystal")
    deuterons = [n for n in nuclei if n.label == "D1"]
    assert deuterons and all(n.isotope.name == "2H" and n.abundance == 1 for n in deuterons)
    protons = host_nuclei(read_cif(path), "Y1", 7.0, "crystal", isotopes=["1H", "7Li"])
    assert {n.isotope.name for n in protons} == {"7Li"}             # no 1H on a D position
    named = host_nuclei(read_cif(path), "Y1", 7.0, "crystal", isotopes=["2H"])
    assert named and all(n.abundance == 1 and n.label == "D1" for n in named)
    table = host_nuclei(read_cif(path), "Y1", 7.0, "crystal", isotopes=[isotope("2H")])
    assert table and all(n.abundance == 1 for n in table)          # the table's own object too
    own = Isotope("2H", 1.0, isotope("2H").mu, isotope("2H").Q, 0.5)
    given = host_nuclei(read_cif(path), "Y1", 7.0, "crystal", isotopes=[own])
    assert given and all(n.abundance == 0.5 for n in given)         # an Isotope keeps its own
    path.write_text(CIF.replace("Tc1 Tc", "H1 H"))
    light = host_nuclei(read_cif(path), "Y1", 7.0, "crystal", isotopes=["2H"])
    assert light and all(n.abundance == isotope("2H").abundance for n in light)    # natural H


def test_nuclei_of_open_shell_host_ions_are_flagged(tmp_path, caplog):
    """NaErSe2: the 167Er neighbours carry their own 4f electrons. By the oxidation state where the
    file has one, else by the element."""
    crystal = read_cif(Path(__file__).parent / "data" / "naerse2.cif")
    with caplog.at_level(logging.WARNING, logger="starkfield.nuclei"):
        host_nuclei(crystal, "Er1", 4.2, "crystal")
    flagged = [r.getMessage() for r in caplog.records if "open d or f shell" in r.getMessage()]
    assert len(flagged) == 1 and flagged[0].startswith("Er:")
    assert "unless the ion is diamagnetic" in flagged[0]
    ions = ["Cu1+", "Cu2+", "Lu3+", "Eu2+", "V5+", "V4+", "Fe", "Ti", "Y3+", "Zn2+"]
    path = tmp_path / "ions.cif"
    path.write_text(CIF.split("Y1 Y")[0].replace("_atom_site_occupancy\n", "") + "".join(
        f"A{k} {ion} 0.0 0.0 {0.08 * k:.2f}\n" for k, ion in enumerate(["Y3+", *ions])))
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="starkfield.nuclei"):
        host_nuclei(read_cif(path), "A0", 12.0, "crystal")
    flagged = [r.getMessage() for r in caplog.records if "open d or f shell" in r.getMessage()]
    assert flagged[0].split(":")[0] == "Cu, Eu, Fe, V"


def small_cif(tmp_path, rows, group=True):
    text = ("data_t\n" + "".join(f"_cell_length_{x} 10\n" for x in "abc")
            + "".join(f"_cell_angle_{x} 90\n" for x in ("alpha", "beta", "gamma"))
            + "loop_\n_symmetry_equiv_pos_as_xyz\n'x,y,z'\nloop_\n_atom_site_label\n"
            "_atom_site_type_symbol\n_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n"
            "_atom_site_occupancy\n" + "_atom_site_disorder_group\n" * group + "\n".join(rows))
    path = tmp_path / "small.cif"
    path.write_text(text, encoding="utf-8")
    return read_cif(path)


ION = "Y1 Y 0 0 0 1"
# the rows after the ion (label, element, x, y, z, occupancy, disorder group), cell edge 10 angstrom
SPLIT = {
    "groups 0.3 apart": (["F1A F 0.2 0 0 0.5 1", "F1B F 0.23 0 0 0.5 2"], "F1A, F1B"),
    "no groups 0.9 apart": (["F1A F 0.2 0 0 0.5 .", "F1B F 0.29 0 0 0.5 ."], "F1A, F1B"),
    "groups 1.1 apart": (["F1A F 0.2 0 0 0.5 1", "F1B F 0.31 0 0 0.5 2"], None),
    "ice, half H": (["O1 O 0.3 0 0 1 .", "O2 O 0.575 0 0 1 .", "H1 H 0.399 0 0 0.5 .",
                     "H2 H 0.476 0 0 0.5 ."], "H1, H2"),
    "Y and Lu on one site": (["Y2 Y 0.3 0 0 0.5 1", "Lu2 Lu 0.3 0 0 0.5 2"], None),
    "one isotope with a group": (["F1 F 0.3 0 0 1 0"], None),
    "H2": (["H1 H 0.3 0 0 1 .", "H2 H 0.374 0 0 1 ."], None),
    "O-H by X-rays": (["O1 O 0.3 0 0 1 .", "H1 H 0.368 0 0 1 ."], None),
    "two full atoms 0.4 apart": (["F1 F 0.3 0 0 1 .", "F2 F 0.34 0 0 1 ."], "F1, F2"),
}


@pytest.mark.parametrize("case", SPLIT)
def test_split_positions_are_warned(case, tmp_path, caplog):
    rows, told = SPLIT[case]
    crystal = small_cif(tmp_path, [f"{ION} .", *rows])
    with caplog.at_level(logging.WARNING, logger="starkfield.nuclei"):
        assert host_nuclei(crystal, "Y1", 8.0, "crystal")
    if told:
        assert f"{told}: split positions" in caplog.text and "one choice at a time" in caplog.text
    else:
        assert "split" not in caplog.text


@pytest.mark.parametrize("rows, told", [
    (["Y1 Y 0 0 0 0.5 .", "Y2 Y 0.04 0 0 0.5 ."], True),       # 0.4 angstrom
    (["Y1 Y 0 0 0 0.5 1", "Y2 Y 0.15 0 0 0.5 2"], True),       # 1.5 angstrom, but disorder groups
    (["Y1 Y 0 0 0 0.5 1", "Lu1 Lu 0 0 0 0.5 2"], False),       # mixed occupancy of the ion's site
    (["Y1 Y 0 0 0 1 .", "F1 F 0.2 0 0 1 ."], False),
])
def test_a_split_site_of_the_ion_is_warned(rows, told, tmp_path, caplog):
    crystal = small_cif(tmp_path, [*rows, "F9 F 0.5 0.5 0.5 1 ."])
    with caplog.at_level(logging.WARNING, logger="starkfield.nuclei"):
        host_nuclei(crystal, "Y1", 9.0, "crystal")
    assert ("Y1: the site of the ion is split" in caplog.text) == told
    assert "split positions" not in caplog.text


def test_an_occupancy_rounded_up_in_the_file(tmp_path):
    crystal = small_cif(tmp_path, ["Y1 Y 0 0 0 1", "Y2 Y 0.3 0 0 1.005"], group=False)
    nucleus, = host_nuclei(crystal, "Y1", 4.0, "crystal")
    assert nucleus.abundance == 1.0


def substituted(ion, nuclei, B) -> np.ndarray:
    """H of ion and nuclei written out with B -> B + sum_k B_k in the ion's Hamiltonian, B_k the
    classical dipole field of the moment mu_N g I of nucleus k; SI constants, GHz."""
    sizes = [round(2 * n.isotope.I) + 1 for n in nuclei]
    one = np.eye(int(np.prod(sizes)))

    def on(k, m):
        return np.kron(np.kron(np.eye(int(np.prod(sizes[:k]))), m),
                       np.eye(int(np.prod(sizes[k + 1:]))))

    def field(moment, r):                               # tesla, operators
        size = np.linalg.norm(r) * 1e-10
        n = r / np.linalg.norm(r)
        along = sum(x * m for x, m in zip(n, moment))
        return [mu_0 / (4 * np.pi * size**3) * (3 * x * along - m) for x, m in zip(n, moment)]

    spins = [[on(k, s) for s in _spin(n.isotope.I)] for k, n in enumerate(nuclei)]
    moments = [[MU_N_J * n.isotope.g_n * s for s in spins[k]] for k, n in enumerate(nuclei)]
    total = [b * one + sum(field(m, n.position)[a] for m, n in zip(moments, nuclei))
             for a, b in enumerate(B)]
    identity = np.eye(ion.dim)
    H = np.kron(ion.H0, one) + sum(np.kron(ion.H1[a], total[a]) for a in range(3))
    H = H + sum(np.kron(ion.H2[a][b], total[a] @ total[b]) for a in range(3) for b in range(3))
    for k, nucleus in enumerate(nuclei):
        H = H - np.kron(identity, sum(b * m for b, m in zip(B, moments[k]))) / (PLANCK * 1e9)
        if nucleus.Q is not None:
            H = H + np.kron(identity, sum(nucleus.Q[a, b] * spins[k][a] @ spins[k][b]
                                          for a in range(3) for b in range(3)))
        for j, other in enumerate(nuclei[:k]):
            there = field(moments[j], nucleus.position - other.position)
            H = H - np.kron(identity, sum(m @ f for m, f in zip(moments[k], there))) / (PLANCK * 1e9)
    return H


def test_a_quadratic_term_sees_the_field_of_the_nuclei():
    X = tensor(-16, -9, -1, 2, 1, -3)                                                    # GHz/T^2
    Y = np.einsum("ab,c->abc", tensor(3, 1, -2, 1, 0, 1), np.array([1.0, -0.5, 2.0]))
    ion = SpinSystem.from_tensors(g=tensor(3, 8, 5, 1, 0.5, -1), A=tensor(1, 2, 3), I=0.5,
                                  quadratic=X, quadratic_spin=Y)
    nuclei = [HostNucleus("1H", (1.3, 1.6, 1.0)),
              HostNucleus("7Li", (-0.5, -1.4, 2.0), Q=tensor(-40, 10, 30, 25, -15, 20) * 1e-6)]
    for B in ((0, 0, 0), (0.02, -0.01, 0.03)):
        H = with_nuclei(ion, nuclei).hamiltonian(B)
        np.testing.assert_allclose(H, substituted(ion, nuclei, B), rtol=0, atol=1e-9)


def test_with_nuclei_against_all_states_of_a_crystal_field(caplog):
    """A Tm3+ singlet with a level 10 cm^-1 away (X = -15 GHz/T^2): the second-order ion and two
    protons against all 91 crystal-field states and the same protons. Without the term
    sum_kl B_k.X.B_l the splittings are wrong by 0.8 kHz."""
    field = {"B20": 377.0, "B40": -1231.0, "B44": 1114.0, "B60": 314.0, "B64": -22.0}
    scheme = Hamiltonian(Ion("Tm3+", "full"), "-42m").solve({**free_ion("Tm3+"), **field})
    h = spin_hamiltonian(scheme, 0, "169Tm")
    vectors, energies = _states(scheme, list(range(len(scheme))))
    full = _bare_system(vectors, energies - energies[0], _couplings(scheme, isotope("169Tm")))
    protons = [HostNucleus("1H", (0, 0, z)) for z in (-2.3, 2.3)]

    def off(system, B):                             # kHz, a common shift apart
        d = system.levels(B) - with_nuclei(full, protons).levels(B)[:8]
        return 1e6 * np.abs(d - d.mean()).max()

    ion = h.system()
    together = with_nuclei(h, protons)
    assert off(together, (0, 0, 0)) < 0.05 and off(together, (0.002, 0, 0.003)) < 0.1
    bare = with_nuclei(SpinSystem(ion.H0, ion.H1), protons)             # without X: it matters
    assert off(bare, (0, 0, 0)) > 0.5 and off(bare, (0.002, 0, 0.003)) > 5
    with caplog.at_level(logging.WARNING, logger="starkfield.hyperfine"):
        together.levels((0, 0, 0))
        assert "second order" not in caplog.text
        together.levels((0, 0, 3.0))                # the warnings of the ion stay
    assert "second order can be wrong" in caplog.text
