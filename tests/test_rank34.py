"""Hyperfine terms of rank 3 and 4 (octupole, hexadecapole) in the spin Hamiltonian.

"The paper" is G. W. Mair et al., arXiv:2611.38235v2, a preprint of one group: Eq. 3-4 (p. 4),
Table II (p. 10), Fig. 5 and Sec. VII (p. 11), Table S1 (p. 16), Eq. S50 (p. 22) and Table S2
(p. 23). It prints no g values; those used here are of arXiv:2106.14974 (p. 4) for Er and of
arXiv:2504.01592v2 (Table S5) for Yb.
"""
import json
import logging
from math import pi, sqrt
from pathlib import Path

import numpy as np
import pytest

from starkfield import Hamiltonian, Ion, LevelFit, free_ion
from starkfield.field import convert, rotate
from starkfield.hyperfine import (
    SpinHamiltonian,
    SpinSystem,
    _spin_frame,
    branching,
    hyperfine_levels,
    isotope,
    match_branching,
    spin_hamiltonian,
    tetragonal_hexadecapole,
    tetragonal_octupole,
)
from starkfield._rotations import euler_matrix, rotation_matrix

ROOT = Path(__file__).parents[1]


def spins(j):
    """Ix, Iy, Iz, m ascending, written here apart from the package's."""
    m = np.arange(int(2 * j) + 1) - j
    up = np.zeros((len(m), len(m)), complex)
    for i, mi in enumerate(m[:-1]):
        up[i + 1, i] = sqrt((j - mi) * (j + mi + 1))
    return (up + up.conj().T) / 2, (up - up.conj().T) / 2j, np.diag(m).astype(complex)


def anti(a, b):
    return a @ b + b @ a


def table_S2(j, k):
    """{q: C~_kq} as printed in Table S2 of the paper (J = j)."""
    ix, iy, iz = spins(j)
    one, x = np.eye(len(iz)), j * (j + 1)
    out = {}
    for sign in (1, -1):
        up = ix + sign * 1j * iy
        up2, up3 = up @ up, up @ up @ up
        if k == 3:
            out[0] = (5 * iz @ iz @ iz - (3 * x - 1) * iz) / 2
            out[sign] = -sign * sqrt(3) / 8 * anti(5 * iz @ iz - (x + 0.5) * one, up)
            out[2 * sign] = sqrt(30) / 8 * anti(iz, up2)
            out[3 * sign] = -sign * sqrt(5) / 4 * up3
        else:
            z2 = iz @ iz
            out[0] = (35 * z2 @ z2 - (30 * x - 25) * z2 + (3 * x**2 - 6 * x) * one) / 8
            out[sign] = -sign * sqrt(5) / 8 * anti(7 * z2 @ iz - (3 * x + 1) * iz, up)
            out[2 * sign] = sqrt(10) / 16 * anti(7 * z2 - (x + 5) * one, up2)
            out[3 * sign] = -sign * sqrt(35) / 8 * anti(iz, up3)
            out[4 * sign] = sqrt(70) / 16 * up2 @ up2
    return out


def real_operators(j, k):
    """The order and phases of the package's crystal-field parameters Bk0, Bk1, Bk1i, ..."""
    c = table_S2(j, k)
    out = [c[0]]
    for q in range(1, k + 1):
        out += [c[q] + (-1) ** q * c[-q], 1j * (c[q] - (-1) ** q * c[-q])]
    return np.array(out)


def unit_terms(I, k):
    """The operator of each element of ``octupole`` / ``hexadecapole``, from the public objects."""
    s = spins(0.5)
    if k == 3:
        for a in range(3):
            for n in range(7):
                c = np.zeros((3, 7))
                c[a, n] = 1.0
                system = SpinHamiltonian.from_tensors(I, g=np.zeros((3, 3)), octupole=c).system()
                yield np.asarray(system.H0), np.kron(s[a], real_operators(I, 3)[n])
    else:
        for n in range(9):
            c = np.zeros(9)
            c[n] = 1.0
            system = SpinHamiltonian.from_tensors(I, hexadecapole=c).system()
            yield np.asarray(system.H0), real_operators(I, 4)[n]


@pytest.mark.parametrize("I,k", [(1.5, 3), (2.5, 3), (3.5, 3), (2.0, 4), (2.5, 4), (3.5, 4)])
def test_operators_are_those_of_table_S2(I, k):
    for got, want in unit_terms(I, k):
        assert np.abs(got - want).max() < 1e-12 * np.abs(want).max()


def test_equations_3_4_and_S50_term_by_term():
    """The paper's explicit operators with its prefactors, against the helpers, I = 7/2."""
    I = 3.5
    ix, iy, iz = spins(I)
    sx, sy, sz = spins(0.5)
    one, x = np.eye(8), I * (I + 1)

    def bar(i, j):                                     # symmetrised I_i I_j I_j, below Eq. 3
        return (i @ j @ j + j @ i @ j + j @ j @ i) / 3

    xi = 5 * iz @ iz - (x + 0.5) * one
    a00, a11, a31, dpar, dperp = 0.7, -1.3, 2.1, 0.4, -0.9
    eq3 = (a00 / 2 * np.kron(sz, 5 * iz @ iz @ iz - (3 * x - 1) * iz)
           - a11 * sqrt(3 / 32) * (np.kron(sx, anti(ix, xi)) + np.kron(sy, anti(iy, xi)))
           + a31 * sqrt(5 / 8) * (np.kron(sx, ix @ ix @ ix - 3 * bar(ix, iy))
                                  + np.kron(sy, iy @ iy @ iy - 3 * bar(iy, ix))))
    up, down = ix + 1j * iy, ix - 1j * iy
    z2 = iz @ iz
    eq4 = (dpar / 8 * (35 * z2 @ z2 - 30 * x * z2 + 25 * z2 + (3 * x**2 - 6 * x) * one)
           + dperp * sqrt(35 / 128) * (np.linalg.matrix_power(up, 4)
                                       + np.linalg.matrix_power(down, 4)))
    c = table_S2(I, 3)                                                  # first form of Eq. S50
    r2 = sqrt(2)
    s50 = (a00 * np.kron(sz, c[0])
           + np.kron(sx, a31 / r2 * (c[-3] - c[3]) - a11 / r2 * (c[-1] - c[1]))
           + np.kron(sy, a31 / (1j * r2) * (c[-3] + c[3]) + a11 / (1j * r2) * (c[-1] + c[1])))
    octupole = tetragonal_octupole(a00, a11, a31)
    hexadecapole = tetragonal_hexadecapole(dpar, dperp)
    H3 = SpinHamiltonian.from_tensors(I, g=np.zeros((3, 3)), octupole=octupole).system().H0
    H4 = SpinHamiltonian.from_tensors(I, g=np.zeros((3, 3)), hexadecapole=hexadecapole).system().H0
    assert np.abs(s50 - eq3).max() < 1e-10                    # the paper agrees with itself
    assert np.abs(H3 - eq3).max() < 1e-10
    assert np.abs(H4 - np.kron(np.eye(2), eq4)).max() < 1e-10


@pytest.mark.parametrize("options,says", [
    (dict(I=1.0, octupole=np.zeros((3, 7)), g=np.eye(3)), "at least 1.5"),
    (dict(I=1.5, hexadecapole=np.zeros(9), g=np.eye(3)), "at least 2"),
    (dict(I=2.5, octupole=np.zeros((3, 7))), "singlet"),
    (dict(I=2.5, octupole=np.zeros((7, 3)), g=np.eye(3)), r"shape \(3, 7\)"),
    (dict(I=2.5, hexadecapole=np.zeros(7)), r"shape \(9,\)"),
    (dict(I=2.5, hexadecapole=1j * np.ones(9)), "real"),
    (dict(I=2.5, hexadecapole=np.full(9, np.nan)), "finite"),
])
def test_refused(options, says):
    with pytest.raises(ValueError, match=says):
        SpinHamiltonian.from_tensors(**options)
    with pytest.raises(ValueError, match=says):
        SpinSystem.from_tensors(**options)


@pytest.mark.parametrize("name, value", [                           # Table II, typed in MHz
    ("octupole", tetragonal_octupole(0, 6.3e-3, 0)),
    ("octupole", tetragonal_octupole(0, 6.3e-3, 29.7e-3)),
    ("hexadecapole", tetragonal_hexadecapole(4.9e-4, 4.6e-4))])
def test_entries_that_look_like_MHz_are_said(name, value, caplog):
    with caplog.at_level(logging.WARNING, "starkfield"):
        SpinHamiltonian.from_tensors(3.5, g=np.eye(3), **{name: value / 1000})
        assert not caplog.text
        SpinHamiltonian.from_tensors(3.5, g=np.eye(3), **{name: value})
    assert "GHz" in caplog.text and name in caplog.text


def random_tensors(rng, I, doublet=True):
    def sym(scale):
        m = rng.normal(size=(3, 3)) * scale
        return (m + m.T) / 2

    options = dict(Q=sym(0.02), hexadecapole=rng.normal(size=9) * 1e-3)
    if doublet:
        options.update(g=sym(3.0), A=rng.normal(size=(3, 3)), g_n=-0.16,
                       octupole=rng.normal(size=(3, 7)) * 1e-2)
    else:
        options.update(M=sym(0.01))
    return SpinHamiltonian.from_tensors(I, **options)


@pytest.mark.parametrize("det", [1, -1])
def test_rotated_and_image_keep_the_levels(det):
    rng = np.random.default_rng(3)
    h = random_tensors(rng, 2.5)
    R = det * euler_matrix(*rng.uniform(0, 2, 3))
    B = rng.normal(size=3) * 0.1
    for turned, field in ((h.rotated(R), det * R @ B),
                          (h.image([1, 2, 2]), rotation_matrix([1, 2, 2], pi) @ B)):
        assert turned.system().levels(field) == pytest.approx(h.system().levels(B), abs=1e-11)


def test_repr_shows_the_terms():
    h = SpinHamiltonian.from_tensors(3.5, g=np.eye(3), octupole=tetragonal_octupole(0, 0, 30e-6),
                                     hexadecapole=tetragonal_hexadecapole(5e-7, 4e-7))
    assert "octupole" in repr(h) and "hexadecapole" in repr(h) and "-0.021213" in repr(h)
    assert "octupole" not in repr(SpinHamiltonian.from_tensors(3.5, g=np.eye(3)))


def test_equivalents_of_a_singlet_turn_the_hexadecapole_too():
    rng = np.random.default_rng(5)
    h = random_tensors(rng, 2.5, doublet=False)
    others = h.equivalents()
    assert len(others) == 8
    B = (0.3, -0.2, 0.5)
    for other in others:
        assert other.system().levels(B) == pytest.approx(h.system().levels(B), abs=1e-12)
    second = random_tensors(rng, 2.5, doublet=False)
    measured = [(B, branching(h, second, B))]
    found = match_branching(h, second, measured, error=0.01)
    assert found[0].rms < 1e-12
    assert found[0].lower.system().levels(B) == pytest.approx(h.system().levels(B), abs=1e-12)


# ---------------------------------------------------------------- second order of a crystal field

def crystal_field(name, seed, **options):
    """A random field without symmetry (C1)."""
    rng = np.random.default_rng(seed)
    ion = Ion(name, **options)
    params = {f"B{k}{q}{s}": float(rng.uniform(-300, 300))
              for k in (2, 4, 6) if k <= 2 * ion.l for q in range(k + 1)
              for s in (("",) if q == 0 else ("", "i"))}
    return {**free_ion(name), **params}, Hamiltonian(ion, "C1")


def er_cawo4():
    """Set D of Gualtieri and de Lhery, a numerical test case here: its level 0 is not the observed
    ground doublet of Er3+ in CaWO4."""
    path = ROOT / "examples" / "literature" / "er_cawo4_gualtieri1971.json"
    field = json.loads(path.read_text(encoding="utf-8"))["parameters"]["values"]
    return Hamiltonian(Ion("Er3+"), "S4").solve({**free_ion("Er3+"), **field})


CASES = [  # ion, seed of the field, isotope, options of Ion, options of the nucleus
    ("Er3+", 1, "167Er", {}, {}),
    ("Er3+", 1, "167Er", {}, dict(gamma_inf=-80.0, R_Q=0.127, kappa=0.05)),
    ("Yb3+", 2, "173Yb", {}, {}),
    ("Nd3+", 3, "143Nd", dict(basis="multiplet"), {}),
    ("Dy3+", 7, "161Dy", dict(basis="multiplet"), {}),
    ("Eu3+", 4, "151Eu", dict(basis="multiplet", multiplet="7F1"), {}),           # singlets
    ("Pr3+", 5, "141Pr", {}, {}),
    ("Ho3+", 6, "165Ho", dict(basis="multiplet"), {}),
    ("Tb3+", 9, "159Tb", dict(basis="multiplet"), {}),                # I = 3/2: no rank 4
]


@pytest.mark.parametrize("name,seed,nucleus,ion,options", CASES)
def test_zero_field_levels_of_the_tensors_are_second_order(name, seed, nucleus, ion, options):
    """At B = 0 the second-order Hamiltonian of a Kramers doublet or a singlet is A, Q, octupole,
    hexadecapole and a constant: nothing is fitted and nothing is left."""
    params, h = crystal_field(name, seed, **ion)
    scheme = h.solve(params)
    tensors = spin_hamiltonian(scheme, 0, nucleus, **options)
    want = hyperfine_levels(scheme, nucleus, 0, **options).energies
    got = tensors.system().levels()
    assert got - got.mean() == pytest.approx(want - want.mean(), abs=1e-10)         # GHz
    assert tensors.residual[0] < 1e-10
    I, doublet = isotope(nucleus).I, scheme.degeneracy[0] == 2
    assert (tensors.octupole is None) == (not doublet or I < 1.5)
    assert (tensors.hexadecapole is None) == (I < 2)
    if tensors.hexadecapole is not None:                 # and the new terms are not nothing
        without = SpinHamiltonian.from_tensors(I, g=tensors.g, A=tensors.A, Q=tensors.Q)
        lv = without.system().levels()
        assert np.abs((lv - lv.mean()) - (want - want.mean())).max() > 1e-9      # 10 x the above


def test_a_nucleus_of_spin_one_half_has_neither():
    tensors = spin_hamiltonian(er_cawo4(), 0, isotope_of_spin_half())
    assert tensors.octupole is None and tensors.hexadecapole is None


def isotope_of_spin_half():
    from starkfield.hyperfine import Isotope
    return Isotope("half", 0.5, -0.5)


@pytest.mark.parametrize("name,seed,nucleus,ion", [("Er3+", 1, "167Er", {}),
                                                   ("Pr3+", 5, "141Pr", {})])
def test_turned_tensors_are_those_of_the_turned_field(name, seed, nucleus, ion):
    params, h = crystal_field(name, seed, **ion)
    scheme = h.solve(params)
    angles = (0.3, 1.1, -0.7)
    field = {key: v for key, v in params.items() if key.startswith("B")}
    turned = h.solve({**free_ion(name), **rotate(field, angles)})
    a = spin_hamiltonian(scheme, 0, nucleus).rotated(euler_matrix(*angles))
    b = spin_hamiltonian(turned, 0, nucleus)
    assert b.hexadecapole == pytest.approx(a.hexadecapole, abs=1e-12)
    if a.g is not None:                       # S keeps its axes: turn it to the standard ones
        frame = _spin_frame(a.g, a.splitting, True)
        assert b.octupole == pytest.approx(frame.T @ a.octupole, abs=1e-12)


def test_tensors_of_rank_1_and_2_are_unchanged():
    """Set D (er_cawo4) before this part (a3ce1d2), same field, MHz; projections orthogonal."""
    h = spin_hamiltonian(er_cawo4(), 0, "167Er")
    assert 1e3 * h.A == pytest.approx(np.diag([-833.84822307, -833.84822307, 96.43016602]),
                                      abs=1e-7)
    assert 1e3 * h.Q == pytest.approx(np.diag([-11.56948999, -11.56948999, 23.13897997]), abs=1e-7)
    assert h.g_n == pytest.approx(np.diag([-21.56111477, -21.56111477, -3.2425555]), abs=1e-7)


def test_two_singlets_have_no_octupole_that_time_reversal_forbids():
    """For a pair of singlets only S_z (along g) is odd in time, as I^3 is."""
    params, h = crystal_field("Ho3+", 6, basis="multiplet")
    scheme = h.solve(params)
    pair = spin_hamiltonian(scheme, (0, 1), "165Ho")
    assert np.abs(pair.octupole[2]).max() > 1e-10
    assert np.abs(pair.octupole[:2]).max() < 1e-9 * np.abs(pair.octupole[2]).max()


# ---------------------------------------------------------------- the paper's numbers (MHz)

#: Table II, rows "This work, Eq. (8)": A_perp, A_par, P_par, delta A_2, alpha_31, alpha_11, d_perp,
#: d_par; alpha_00 = 0 by the authors. Table S1: E_fit of the levels in ascending order.
PAPER = {
    "167Er": (3.5, -871.275, -127.013, -5.104, 0.46, 29.7e-3, 6.3e-3, 4.6e-4, 4.9e-4),
    "171Yb": (0.5, 3083.844, 786.85, 0.0, 0.7, 0.0, 0.0, 0.0, 0.0),
    "173Yb": (2.5, -849.65, -217.03, 13.99, 0.2, 16e-3, 0.0, 0.0, 0.0),
}
G = {"167Er": (8.38, 1.247), "171Yb": (3.916, 1.053), "173Yb": (3.916, 1.053)}
E_FIT = {
    "167Er": [-1685.13, -1636.45, -1635.49, -1477.24, -1476.38, -1154.66, -1154.66, -257.97,
              -257.97, 1177.31, 1177.31, 1550.19, 1550.74, 1739.89, 1740.78, 1799.74],
    "171Yb": [-1738.63, 196.38, 197.05, 1345.21],
    "173Yb": [-1257.5, -1177.1, -1176.7, -908.2, -908.0, -224.6, -224.6, 1053.9, 1054.0, 1238.6,
              1238.9, 1291.4],
}
#: half the last printed digit of E_fit, plus what half the last digit of delta A_2 does to a level
ROUNDING = {"167Er": 0.005 + 0.005, "171Yb": 0.005 + 0.025, "173Yb": 0.05 + 0.05}


def paper_hamiltonian(name, strain=True, alpha_31=None):
    I, perp, par, P, dA2, a31, a11, dperp, dpar = PAPER[name]
    A = np.diag([perp, perp, par])
    A[0, 1] = A[1, 0] = dA2 if strain else 0.0                      # Eq. 5, S_x I_y + S_y I_x
    options = {}
    if I >= 1.5:
        options["octupole"] = tetragonal_octupole(0.0, a11, a31 if alpha_31 is None else alpha_31)
    if I >= 2:
        options["hexadecapole"] = tetragonal_hexadecapole(dpar, dperp)
    options = {key: 1e-3 * value for key, value in options.items()}                     # GHz
    return SpinHamiltonian.from_tensors(
        I, g=np.diag([G[name][0], G[name][0], G[name][1]]), A=1e-3 * A,
        Q=1e-3 * np.diag([-P / 3, -P / 3, 2 * P / 3]), g_n=isotope(name).g_n, **options)


@pytest.mark.parametrize("name", PAPER)
def test_table_S1_levels(name):
    levels = 1e3 * paper_hamiltonian(name).system().levels()
    assert levels == pytest.approx(E_FIT[name], abs=ROUNDING[name])


def test_splittings_of_the_pairs_of_m_F_2():
    """Fig. 4d prints 0.84 and 0.55 MHz ("about"), Table S1 gives 0.86 and 0.55."""
    for strain in (True, False):
        lv = 1e3 * paper_hamiltonian("167Er", strain).system().levels()
        assert lv[4] - lv[3] == pytest.approx(0.86, abs=0.01)
        assert lv[12] - lv[11] == pytest.approx(0.55, abs=0.01)
    none = SpinHamiltonian.from_tensors(3.5, g=np.diag([8.38, 8.38, 1.247]),
                                        A=np.diag([-0.871275, -0.871275, -0.127013]))
    lv = 1e3 * none.system().levels()
    assert lv[4] - lv[3] < 1e-9 and lv[12] - lv[11] < 1e-9


def test_sign_of_alpha_31_beside_d_4_shows_in_the_splittings():
    """The paper says (p. 8) that the sign of alpha_31 does not change frequencies, which holds
    without the hexadecapole. With d_4 = d_perp, alpha_31 alone reversed gives 0.66 and 0.75 MHz;
    only the sign of the product is seen."""
    lv = 1e3 * paper_hamiltonian("167Er", alpha_31=-29.7e-3).system().levels()
    assert (lv[4] - lv[3], lv[12] - lv[11]) == pytest.approx((0.66, 0.75), abs=0.01)
    one = paper_hamiltonian("167Er", strain=False)
    both = SpinHamiltonian.from_tensors(
        3.5, g=one.g, A=one.A, Q=one.Q, g_n=one.g_n,
        octupole=tetragonal_octupole(0.0, 6.3e-6, -29.7e-6),
        hexadecapole=tetragonal_hexadecapole(4.9e-7, -4.6e-7))
    assert both.system().levels() == pytest.approx(one.system().levels(), abs=1e-12)


def S2(system, lower, upper):
    """Largest |eigenvalue| of half the second derivative, MHz/mT^2 (= GHz/T^2 / 1000)."""
    point = system.transition(lower, upper)
    return np.abs(np.linalg.eigvalsh(point.curvature)).max() / 2 / 1000, point


def test_clock_transitions_at_zero_field():
    """Group G (Fig. 5b, Sec. VII): 3.0266 GHz, |S2| = 3.96 (m_F = -2) and 3.82 MHz/mT^2 (+2);
    group K (Fig. 5c): 3.4849 GHz, a curvature 17 times that of G. The Hamiltonian is Eq. 8, with
    the strain delta A_2; without it |S2| of G is 3.87 and 3.76."""
    system = paper_hamiltonian("167Er").system()
    plus, g_plus = S2(system, 4, 11)
    minus, g_minus = S2(system, 3, 12)
    k, k_point = S2(system, 0, 15)
    ideal = paper_hamiltonian("167Er", strain=False).system()
    assert S2(ideal, 3, 12)[0] == pytest.approx(3.87, abs=0.005)
    assert S2(ideal, 4, 11)[0] == pytest.approx(3.76, abs=0.005)
    assert g_plus.frequency == pytest.approx(3.0266, abs=5e-5)
    assert k_point.frequency == pytest.approx(3.4849, abs=5e-5)
    for point in (g_plus, g_minus, k_point):
        assert np.linalg.norm(point.gradient) < 1e-6                       # MHz/mT
    assert minus == pytest.approx(3.96, abs=0.005)
    assert plus == pytest.approx(3.82, abs=0.005)
    assert k / plus == pytest.approx(17, abs=0.5)
    # without the octupole and hexadecapole the G lines move with the field in first order
    rank2 = paper_hamiltonian("167Er", strain=False, alpha_31=0.0)
    rank2 = SpinHamiltonian.from_tensors(3.5, g=rank2.g, A=rank2.A, Q=rank2.Q, g_n=rank2.g_n)
    with pytest.raises(ValueError, match="degenerate"):
        rank2.system().transition(4, 11)


def test_alpha_00_is_taken_up_by_the_rank_2_numbers_at_zero_field():
    """The authors fix alpha_00 = 0 for its correlation with alpha_11 (p. 8). At B = 0 its levels
    are those of a change of A_par, A_perp, P_par and alpha_11: 15, -1.0, -1.9 and 0.11 MHz per MHz
    of alpha_00."""
    base = dict(A_perp=-871.275, A_par=-127.013, P=-5.104, a00=0.0, a11=6.3e-3, a31=29.7e-3)

    def levels(**change):
        p = dict(base, **change)
        h = SpinHamiltonian.from_tensors(
            3.5, g=np.zeros((3, 3)), A=1e-3 * np.diag([p["A_perp"], p["A_perp"], p["A_par"]]),
            Q=1e-3 * p["P"] * np.diag([-1, -1, 2]) / 3,
            octupole=1e-3 * tetragonal_octupole(p["a00"], p["a11"], p["a31"]))
        return 1e3 * h.system().levels()

    def slope(key):
        return (levels(**{key: base[key] + 1e-2}) - levels(**{key: base[key] - 1e-2})) / 2e-2

    names = ["A_perp", "A_par", "P", "a11"]
    others = np.array([slope(n) for n in names]).T
    a00 = slope("a00")
    share = np.linalg.lstsq(others, a00, rcond=None)[0]
    assert share == pytest.approx([-1.0, 15.0, -1.9, 0.11], rel=0.03)
    assert np.linalg.norm(a00 - others @ share) < 1e-3 * np.linalg.norm(a00)


# ---------------------------------------------------------------- the records

@pytest.mark.parametrize("name,key,zero_splitting", [
    ("er167-cawo4-z1-mair2026", "167Er", 0.55), ("yb171-cawo4-z1-mair2026", "171Yb", 0.0),
    ("yb173-cawo4-z1-mair2026", "173Yb", None)])
def test_records_build_the_hamiltonian_of_the_paper(name, key, zero_splitting, caplog):
    """The record leaves delta A_2 out; with it put back, the levels are those of Table S1."""
    from starkfield import library

    record = library.load(name)
    assert record.second_reader and record.status == "recomputed"
    with caplog.at_level(logging.WARNING, "starkfield.library"):
        h = record.spin_hamiltonian()
    assert "preprint" in caplog.text and "left out: delta_A2" in caplog.text
    assert h.system().levels() == pytest.approx(
        paper_hamiltonian(key, strain=False).system().levels(), abs=1e-9)
    A = h.A.copy()
    A[0, 1] = A[1, 0] = 1e-3 * record.values["delta_A2"]["value"]
    strained = SpinHamiltonian.from_tensors(h.I, g=h.g, A=A, Q=h.Q, g_n=h.g_n,
                                            octupole=h.octupole, hexadecapole=h.hexadecapole)
    assert 1e3 * strained.system().levels() == pytest.approx(E_FIT[key], abs=ROUNDING[key])
    if zero_splitting is not None and key == "167Er":
        lv = 1e3 * h.system().levels()
        assert lv[12] - lv[11] == pytest.approx(zero_splitting, abs=0.01)


@pytest.mark.parametrize("change,says", [
    (lambda r: r.recipe.update(P=["P_par"]), "name of a value for P"),
    (lambda r: r.recipe.update(Q=["P_par"] * 3), "no Q beside it"),
    (lambda r: r.recipe.update(octupole=["alpha_11"]), "needs 3 names"),
    (lambda r: r.recipe.update(hexadecapole=["d_par", "d_x"]), "'d_x' for hexadecapole"),
    (lambda r: r.recipe.update(leave_out=["strain"]), "'strain' for leave_out")])
def test_faulty_recipe_of_rank_3_and_4(change, says):
    from starkfield import library

    record = library.load("er167-cawo4-z1-mair2026")
    change(record)
    with pytest.raises(ValueError, match=says):
        record.spin_hamiltonian()


# ---------------------------------------------------------------- the prediction

def er_cawo4_bernal():
    """The field of E. G. Bernal, J. Chem. Phys. 55, 2538 (1971), as quoted in
    arXiv:cond-mat/0703364 (p. 9) and arXiv:0911.4818 (p. 1): Stevens-type B_n^m = A_n^m <r^n>,
    upper signs."""
    field = convert({"A20": 231.0, "A40": -90.0, "A44": 852.0, "A60": -0.6, "A64": 396.0,
                     "A6-4": 75.0}, "ar", "starkfield")
    return Hamiltonian(Ion("Er3+"), "S4").solve({**free_ion("Er3+"), **field})


def test_second_order_terms_agree_with_full_diagonalisation():
    """No perturbation theory on the other side: all 364 x 8 states. The splittings of the m_F = +-2
    pairs, which A and Q alone do not give, agree within 0.01 MHz."""
    scheme = er_cawo4_bernal()
    h = spin_hamiltonian(scheme, 0, "167Er")

    def pairs(levels):
        lv = 1e3 * levels
        return np.array([lv[4] - lv[3], lv[12] - lv[11]])

    full = pairs(hyperfine_levels(scheme, "167Er", 0, method="full").energies)
    assert pairs(h.system().levels()) == pytest.approx(full, abs=0.01)
    assert full.min() > 0.4
    none = SpinHamiltonian.from_tensors(3.5, g=h.g, A=h.A, Q=h.Q)
    assert pairs(none.system().levels()).max() < 1e-6


def er_cawo4_levels():
    """The S4 field fitted to the 15 levels of 4I15/2 and 4I13/2 of D. E. Wortman (examples/18), no
    g value."""
    path = ROOT / "examples" / "literature" / "er_cawo4_wortman1971.json"
    irrep = {"G5,6": "1E1/2+2E1/2", "G7,8": "1E3/2+2E3/2"}
    levels = {name: [{"energy": e, "irrep": irrep[label]} for e, _, label in rows]
              for name, rows in json.loads(path.read_text(encoding="utf-8"))["levels"].items()}
    names = ["B20", "B40", "B44", "B60", "B64", "B64i"]
    result = LevelFit("Er3+", levels, "S4", free=names, fixed=free_ion("Er3+"),
                      offset="multiplet").fit(n_starts=8, seed=0)
    return Hamiltonian(Ion("Er3+"), "S4").solve({**free_ion("Er3+"), **result.values})


def test_sizes_that_literature_md_states():
    """|alpha_31 + i beta_31| and |d_4| of second order (MHz) from two fields of Er:CaWO4 with the
    observed ground doublet. Both are independent of the axes of S and of x and y. The fitted
    values: 0.030 and 4.6e-4."""
    def sizes(scheme):
        h = spin_hamiltonian(scheme, 0, "167Er")
        return (1e3 * np.linalg.norm(h.octupole[:2, 5:]), 1e3 * np.hypot(*h.hexadecapole[7:]), h.A)

    q3, d4, A = sizes(er_cawo4_bernal())
    assert q3 == pytest.approx(0.027, abs=5e-4) and d4 == pytest.approx(5.0e-4, abs=5e-6)
    other3, other4, other_A = sizes(er_cawo4_levels())
    assert other3 == pytest.approx(0.035, abs=5e-4) and other4 == pytest.approx(6.4e-4, abs=5e-6)
    assert np.linalg.det(A) < 0 and np.linalg.det(other_A) < 0    # the sign of A_par
