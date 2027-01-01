"""Hyperfine module: determinants, closed forms, classical electrostatics and published data."""
import json
import logging
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from starkfield import Hamiltonian, Ion, free_ion
from starkfield import hyperfine as hf
from starkfield.angular import wigner3j
from starkfield.constants import C_SI, E_SI, G_S, GHZ, H_SI, MU_0, MU_B, MU_N
from starkfield.environment import Environment
from starkfield.freeion import crystal_field
from starkfield.fit.general import fit
from starkfield.hyperfine import (SpinSystem, find_zefoz, hyperfine_levels, isotope,
                                  spin_hamiltonian)
from starkfield.ligand_field import point_charge_field
from starkfield.response import transition_response

LANTHANIDES = "Ce3+ Pr3+ Nd3+ Pm3+ Sm3+ Tb3+ Dy3+ Ho3+ Er3+ Tm3+ Yb3+".split()
LOW_SYMMETRY = {"B20": 200.0, "B21": 80.0, "B22i": -60.0, "B40": -300.0, "B43": 120.0,
                "B44": -250.0, "B62": 90.0, "B65i": -40.0}
FIELD = np.array([0.03, -0.02, 0.05])


def scheme_of(name, basis="term", params=LOW_SYMMETRY, group=None):
    ion = Ion(name, basis=basis)
    values = dict(params)
    if basis != "multiplet":
        values["zeta"] = free_ion(name)["zeta"]
    return Hamiltonian(ion, group).solve(values)


def relative(energies):
    return energies - energies[..., :1]


def spectral(m):
    return np.abs(np.linalg.eigvalsh(m)).max()


# ---------------------------------------------------------------- operators

def one_electron():
    """l, s, C2_0 and N = l - s + 3 r(r.s) for one f electron (14 x 14), from Y_lm products."""
    m = np.arange(-3, 4)
    plus = np.diag(np.sqrt(12 - m[:-1] * (m[:-1] + 1)), -1)
    l3 = [(plus + plus.T) / 2, (plus - plus.T) / 2j, np.diag(m)]
    s3 = [np.array([[0, 1], [1, 0]]) / 2, np.array([[0, 1j], [-1j, 0]]) / 2, np.diag([-0.5, 0.5])]
    c = {q: np.array([[(-1.0) ** a * 7 * wigner3j(3, 2, 3, 0, 0, 0) * wigner3j(3, 2, 3, -a, q, b)
                       for b in m] for a in m]) for q in range(-2, 3)}
    one = np.eye(7)
    zz, dd = (one + 2 * c[0]) / 3, np.sqrt(2 / 3) * (c[2] + c[-2])           # z^2, x^2 - y^2
    xy = (c[2] - c[-2]) / (1j * np.sqrt(6))
    xz, yz = (c[-1] - c[1]) / np.sqrt(6), 1j * (c[1] + c[-1]) / np.sqrt(6)
    rr = [[(one - zz + dd) / 2, xy, xz], [xy, (one - zz - dd) / 2, yz], [xz, yz, zz]]
    l = [np.kron(a, np.eye(2)) for a in l3]
    s = [np.kron(one, a) for a in s3]
    n = [l[a] - s[a] + 3 * sum(np.kron(rr[a][b], s3[b]) for b in range(3)) for a in range(3)]
    return l, s, np.kron(c[0], np.eye(2)), n


def many_electron(h, n):
    """sum_i h(i) between Slater determinants of n electrons."""
    dets = list(combinations(range(len(h)), n))
    index = {d: i for i, d in enumerate(dets)}
    out = np.zeros((len(dets), len(dets)), complex)
    for j, det in enumerate(dets):
        for place, old in enumerate(det):
            rest = det[:place] + det[place + 1:]
            for new in np.flatnonzero(np.abs(h[:, old]) > 1e-14):
                if new not in rest:
                    target = tuple(sorted((*rest, new)))
                    sign = (-1) ** (place + target.index(new))
                    out[index[target], j] += sign * h[new, old]
    return out


def test_one_electron_construction():
    """r r^T of the reference has unit trace; on m = 0 <z^2> = 1/3 + 2/3 (4/15) = 23/45."""
    c20 = one_electron()[2]
    assert c20[6, 6] == pytest.approx(4 / 15)


@pytest.mark.parametrize("name", ["Pr3+", "Er3+"])
def test_n_operator_equals_determinants(name):
    """The spectrum of a random Hermitian mixture of N, L, S and C2_0 agrees for f^2 and f^11; this
    fixes N relative to L and S (magnitude and sign) without a map between the two bases."""
    ion = Ion(name)
    l, s, c20, n = one_electron()
    ours = ([ion.operator("L" + a) for a in "xyz"] + [ion.operator("S" + a) for a in "xyz"]
            + [ion.C(2, 0)] + hf._n_operator(ion))
    weights = np.random.default_rng(1).normal(size=10)
    reference = many_electron(sum(w * o for w, o in zip(weights, [*l, *s, c20, *n])), ion.n)
    mixed = sum(w * o for w, o in zip(weights, ours)).toarray()
    assert np.abs(np.linalg.eigvalsh(mixed) - np.linalg.eigvalsh(reference)).max() < 1e-10


def test_n_is_a_hermitian_time_odd_vector():
    ion = Ion("Nd3+", basis="term")
    n = [x.toarray() for x in hf._n_operator(ion)]
    j = [ion.operator("J" + a).toarray() for a in "xyz"]
    for a in range(3):
        assert np.abs(n[a] - n[a].conj().T).max() < 1e-12
        b, c = (a + 1) % 3, (a + 2) % 3
        assert np.abs(j[a] @ n[b] - n[b] @ j[a] - 1j * n[c]).max() < 1e-12
        assert np.abs(j[a] @ n[a] - n[a] @ j[a]).max() < 1e-12
    flip = np.zeros((ion.dim, ion.dim))                       # Theta |J M> = (-1)^(J-M) |J -M>
    for level in ion.levels:
        where = np.arange(ion.dim)[ion.states_of(level)]
        flip[where[::-1], where] = (-1.0) ** np.round(level.J - ion.M[where])
    for x in n:
        assert np.abs(flip @ x.conj() @ flip.T + x).max() < 1e-12


def n_closed_form(ion):
    """<J||N||J> of a Hund ground level, with N = <J||N||J> J (Abragam and Bleaney 1970):
    {L(L+1) + X + xi [L(L+1)S(S+1) - 2 L(L+1) X - 3 X^2]} / J(J+1), X = <L.S>. Not compared
    with their table of values."""
    l, level = ion.l, ion.ground
    ll, ss, jj = (x * (x + 1) for x in (level.L, level.S, level.J))
    x = (jj - ll - ss) / 2
    xi = (2 * l + 1 - 4 * level.S) / (level.S * (2 * l - 1) * (2 * l + 3) * (2 * level.L - 1))
    return (ll + x + xi * (ll * ss - 2 * ll * x - 3 * x * x)) / jj


def n_reduced(ion):
    return hf._n_operator(ion)[2].diagonal()[-1].real / ion.ground.J


@pytest.mark.parametrize("name", LANTHANIDES)
def test_reduced_n_closed_form(name):
    ion = Ion(name, basis="multiplet")
    assert n_reduced(ion) == pytest.approx(n_closed_form(ion), abs=1e-12)
    jz, nz = ion.operator("Jz"), hf._n_operator(ion)[2]
    assert np.abs((nz - n_reduced(ion) * jz).toarray()).max() < 1e-12


# ---------------------------------------------------------------- published hyperfine constants

# J |A_J| (MHz) of the trivalent ions from paramagnetic resonance: B. Bleaney, J. Phys. Soc. Jpn.
# 17, Suppl. B-I, 435 (1962), Table I (a_0'), magnitudes.
BLEANEY = {"141Pr": (4300, 200), "143Nd": (960, 20), "159Tb": (3180, 30), "161Dy": (820, 20),
           "163Dy": (1140, 20), "165Ho": (6500, 60), "167Er": (930, 20), "169Tm": (2300, 50),
           "171Yb": (3100, 10), "173Yb": (850, 5)}


def free_ion_a(name, kappa=0.0):
    """J A_J in MHz with the default <r^-3>."""
    nucleus = isotope(name)
    ion = Ion(name.lstrip("0123456789") + "3+", basis="multiplet")
    spin = (ion.lande_g() - 1) / (G_S - 1) * ion.ground.J
    a_l = hf._MAGNETIC * nucleus.g_n * hf._R_MINUS_3[ion.name]
    return 1e3 * a_l * (n_reduced(ion) * ion.ground.J - kappa * spin)


@pytest.mark.parametrize("name", BLEANEY)
def test_free_ion_a_j(name):
    """<r^-3> of Judd and Lindgren is the only input. Heavy ions agree to 7 %; for Pr and Nd these
    <r^-3> are too small (a property of that table: the implied <r^-3> is 5.0(2) for Pr)."""
    measured, error = BLEANEY[name]
    calculated = free_ion_a(name)
    limit = 0.17 if name in ("141Pr", "143Nd") else 0.07
    assert np.sign(calculated) == np.sign(isotope(name).mu)
    assert abs(calculated) == pytest.approx(measured, rel=limit, abs=error)


def test_core_polarisation_sign():
    """Eu2+ 4f7 8S7/2 has L = 0, so A is the contact term alone. J A = -360 MHz for 151Eu
    (Bleaney 1962, Table I) with mu > 0: H = -kappa a_l S.I needs kappa > 0."""
    ion = Ion("Eu2+", basis="multiplet")
    assert abs(n_reduced(ion)) < 1e-12
    scheme = Hamiltonian(ion).solve({"B20": 1.0})
    nucleus = isotope("151Eu")
    couplings = hf._couplings(scheme, nucleus, r3=7.0, kappa=0.1)
    contact = couplings.terms[2][0].diagonal()[-1].real                      # M = +7/2
    assert contact < 0
    assert contact == pytest.approx(-0.1 * hf._MAGNETIC * nucleus.g_n * 7.0 * 3.5)
    # In the heavy lanthanides S is parallel to J, so the same term lowers |A|.
    assert abs(free_ion_a("159Tb", 0.05)) < abs(free_ion_a("159Tb"))


def test_isotopes():
    assert isotope("171Yb").I == 0.5 and isotope("166Er").I == 0
    assert isotope("167Er").g_n == pytest.approx(-0.5623 / 3.5)
    with pytest.raises(ValueError, match="unknown isotope"):
        isotope("999Er")
    with pytest.raises(ValueError, match="not an isotope"):
        hyperfine_levels(scheme_of("Yb3+"), "167Er")


# ---------------------------------------------------------------- quadrupole terms

def quadrupole_matrix(name, isotope_name, **options):
    """Quadrupole part of H in the ground multiplet x nucleus, GHz."""
    scheme = scheme_of(name, "multiplet")
    c = hf._couplings(scheme, isotope(isotope_name), **options)
    one = np.eye(scheme.ion.dim)
    return (sum(np.kron(e.toarray(), k) for e, k in c.terms[3:]) + np.kron(one, c.nuclear),
            scheme.ion)


@pytest.mark.parametrize("name, nucleus", [("Er3+", "167Er"), ("Tb3+", "159Tb"), ("Pr3+", "141Pr")])
def test_open_shell_quadrupole_is_b_j(name, nucleus):
    """H = B_J [3 (I.J)^2 + (3/2) I.J - I(I+1) J(J+1)] / (2I(2I-1) J(2J-1)), with
    B_J = -e^2 Q <r^-3> alpha_J J(2J-1) / (4 pi eps0) (Abragam and Bleaney 1970)."""
    h, ion = quadrupole_matrix(name, nucleus)
    n, j = isotope(nucleus), ion.ground.J
    dot = sum(np.kron(ion.operator("J" + a).toarray(), k) for a, k in zip("xyz", hf._spin(n.I)))
    b = (-hf._ELECTRIC * n.Q * hf._R_MINUS_3[name] * ion.stevens_factors()[2] * j * (2 * j - 1))
    size = n.I * (n.I + 1) * j * (j + 1)
    form = (3 * dot @ dot + 1.5 * dot - size * np.eye(len(dot)))
    expected = b * form / (2 * n.I * (2 * n.I - 1) * j * (2 * j - 1))
    assert spectral(h - expected) < 1e-12 * spectral(h)


@pytest.mark.parametrize("name, nucleus, per_barn",
                         [("Er3+", "167Er", -23), ("Yb3+", "173Yb", -140)])
def test_open_shell_quadrupole_published(name, nucleus, per_barn):
    """P/Q (MHz/barn) in H = P (I_z^2 - I(I+1)/3) at J_z = J; Bleaney 1962, Table I, calculated by
    him with the same <r^-3>."""
    h, ion = quadrupole_matrix(name, nucleus)
    n = isotope(nucleus)
    top = h[-round(2 * n.I + 1):, -round(2 * n.I + 1):].diagonal().real      # M = J
    p = (top[-1] - top[-2]) / (n.I**2 - (n.I - 1) ** 2)
    assert 1e3 * p / n.Q == pytest.approx(per_barn, abs=0.6)


def test_lattice_quadrupole_of_point_charges():
    """Classical energy of a nuclear quadrupole in the field of charges q_j at R_j:
    H = sum_ab V_ab eQ/(6 I(2I-1)) [3/2 (I_a I_b + I_b I_a) - delta_ab I(I+1)],
    V_ab = q e/(4 pi eps0) (3 n_a n_b - delta_ab)/R^3. B^2_q comes from ligand_field."""
    vectors = np.array([[0.3, 1.9, 1.1], [-1.4, 0.2, -1.8], [2.2, -0.7, 0.4]])
    charges = np.array([-2.0, -1.0, 1.5])
    params = point_charge_field(Environment(vectors, charges), "Er3+", k=(2,))
    scheme = Hamiltonian(Ion("Er3+", basis="multiplet")).solve(params)
    nucleus, gamma = isotope("167Er"), -9.0
    ours = hf._couplings(scheme, nucleus, gamma_inf=gamma).nuclear
    r = np.linalg.norm(vectors, axis=1)
    v = sum(q * (3 * np.outer(x, x) / d**2 - np.eye(3)) / d**3
            for q, x, d in zip(charges, vectors, r))                          # e/(4 pi eps0) A^-3
    ghz = E_SI**2 * MU_0 * C_SI**2 / (4 * np.pi) * 1e30 * 1e-28 / H_SI / 1e9
    i, spin = nucleus.I, hf._spin(nucleus.I)
    form = np.einsum("ab,aij,bjk->ik", v, spin, spin)                         # V is traceless
    expected = (1 - gamma) * ghz * nucleus.Q / (2 * i * (2 * i - 1)) * form
    assert spectral(ours - expected) < 1e-9 * spectral(expected)


def test_lattice_sign_for_a_charge_on_z():
    """A prolate nucleus (Q > 0) points at a negative charge on z: I_z = +-I lies lowest."""
    params = point_charge_field(Environment(np.array([[0, 0, 2.0]]), -1.0), "Er3+", k=(2,))
    scheme = Hamiltonian(Ion("Er3+", basis="multiplet")).solve(params)
    diagonal = hf._couplings(scheme, isotope("167Er"), gamma_inf=0.0).nuclear.diagonal().real
    assert params["B20"] > 0 and diagonal.argmin() in (0, 7) and diagonal.argmax() in (3, 4)


def test_lattice_tensor_input():
    p = np.diag([1e-3, 2e-3, -3e-3])
    scheme = scheme_of("Er3+", "multiplet")
    given = hf._couplings(scheme, isotope("167Er"), lattice=p).nuclear
    tensors = SpinSystem.from_tensors(I=3.5, Q=p)
    assert np.abs(given - tensors.H0).max() < 1e-15
    with pytest.raises(ValueError, match="either"):
        hyperfine_levels(scheme, "167Er", lattice=p, gamma_inf=-80.0)


def test_nuclear_zeeman_sign():
    """mu > 0 (171Yb): m_I = +1/2 is lower in a field along +z, by mu/I mu_N B."""
    system = SpinSystem.from_tensors(I=0.5, g_n=isotope("171Yb").g_n)
    energy = system.hamiltonian([0, 0, 1.0]).diagonal().real                  # m_I ascending
    assert energy[1] < energy[0]
    assert energy[0] - energy[1] == pytest.approx(2 * 0.4923 * MU_N / GHZ)


# ---------------------------------------------------------------- levels of an ion

def test_free_ion_interval_rule():
    """Without a crystal field, H = A J.I: E_F = A [F(F+1) - J(J+1) - I(I+1)]/2 for 171Yb."""
    scheme = Hamiltonian(Ion("Yb3+", basis="multiplet")).solve({})
    result = hyperfine_levels(scheme, "171Yb", levels=range(len(scheme)), method="full")
    a = free_ion_a("171Yb") / 3.5e3
    f = np.repeat([3, 4], [7, 9])
    assert result.energies == pytest.approx(a * (f * (f + 1) - 63 / 4 - 3 / 4) / 2, abs=1e-9)


def test_second_order_error_is_third_order():
    """The effective levels miss the exact ones by O(<r^-3>^3): doubling the coupling
    multiplies the error by about 8 (4 would mean an error in the second-order terms)."""
    scheme = scheme_of("Er3+", "multiplet")

    def error(r3):
        full, folded = (hyperfine_levels(scheme, "167Er", method=m, r3=r3).energies
                        for m in ("full", "second-order"))
        return np.abs(full - folded).max(), np.ptp(full)

    (small, width), (large, _) = error(20.0), error(40.0)
    assert 7 < large / small < 9.5
    assert small < 2e-2 * width


def test_second_order_in_field_and_of_a_group():
    """Field on: errors stay third order when hyperfine and Zeeman terms are scaled together."""
    scheme = scheme_of("Pr3+", "multiplet")
    errors = []
    for scale in (0.125, 0.25):           # at scale 1 fourth-order terms already show (ratio 10)
        options = dict(levels=(0, 1), B=scale * 0.2 * np.array([1.0, 2.0, 2.0]), r3=5.0 * scale)
        nucleus = hf.Isotope("test", 2.5, 4.266, -0.077)
        full, folded = (hyperfine_levels(scheme, nucleus, method=m, **options).energies
                        for m in ("full", "second-order"))
        errors.append(np.abs(full - folded).max())
    assert 7 < errors[1] / errors[0] < 9


def test_truncated_reports_its_error():
    """``remainder`` is second order, so its relative error is linear in the coupling strength."""
    scheme = scheme_of("Er3+")
    full = hyperfine_levels(scheme, "167Er", B=FIELD, method="full")
    assert full.growth == full.remainder == 0 and full.system.dim == 416
    for extra in (0, 3, 8):
        part = hyperfine_levels(scheme, "167Er", B=FIELD, method="truncated", extra=extra)
        true = hf._spread(full.energies - part.energies)
        assert part.system.dim == 16 * (extra + 1)
        assert part.remainder == pytest.approx(true, rel=0.1)
        larger = hyperfine_levels(scheme, "167Er", B=FIELD, method="truncated",
                                  extra=max(2 * extra, 2))
        assert part.growth == pytest.approx(hf._spread(larger.energies - part.energies), abs=1e-9)
    misfit = []
    for scale in (0.25, 0.5):
        options = dict(B=scale * FIELD, r3=10.1 * scale)
        full = hyperfine_levels(scheme, "167Er", method="full", **options)
        part = hyperfine_levels(scheme, "167Er", method="truncated", extra=0, **options)
        misfit.append(part.remainder / hf._spread(full.energies - part.energies) - 1)
    assert misfit[0] < 0.015 and misfit[1] / misfit[0] == pytest.approx(2, rel=0.1)
    assert "growth" in repr(part) and len(repr(part).splitlines()) < 10


def test_several_isotopes_and_fields():
    scheme = scheme_of("Yb3+")
    out = hyperfine_levels(scheme, ["170Yb", "171Yb", "173Yb"], B=[[0, 0, 0], FIELD])
    assert [out[n].energies.shape for n in out] == [(2, 2), (2, 4), (2, 12)]
    even = out["170Yb"].energies
    g = scheme.g_tensor(0).along(FIELD)
    split = even[:, 1] - even[:, 0]
    assert split == pytest.approx([0, g * MU_B * np.linalg.norm(FIELD) / GHZ], abs=1e-7)


def test_refusals():
    scheme = scheme_of("Yb3+")
    with pytest.raises(ValueError, match="B = 0"):
        hyperfine_levels(Hamiltonian(Ion("Yb3+")).solve({"zeta": 2900.0}, B=[0, 0, 1]), "171Yb")
    with pytest.raises(ValueError, match="method"):
        hyperfine_levels(scheme, "171Yb", method="exact")
    with pytest.raises(ValueError, match="degenerate"):
        hyperfine_levels(Hamiltonian(Ion("Yb3+")).solve({"zeta": 2900.0}), "171Yb")
    with pytest.raises(ValueError, match="r3"):
        hyperfine_levels(Hamiltonian(Ion("Cr3+", basis="term")).solve({"zeta": 270.0}), "53Cr")


@pytest.mark.slow
def test_full_er_space():
    """All 2912 states of 167Er3+ 4f11 against second order and the truncated space."""
    params = free_ion("Er3+") | crystal_field("Er3+")
    scheme = Hamiltonian(Ion("Er3+"), "C2v").solve(params)
    full = hyperfine_levels(scheme, "167Er", method="full")
    assert full.system.dim == 2912
    part = hyperfine_levels(scheme, "167Er", method="truncated", extra=25)
    folded = hyperfine_levels(scheme, "167Er")
    print(np.ptp(full.energies), hf._spread(full.energies - part.energies), part.remainder,
          part.growth, hf._spread(full.energies - folded.energies))
    assert part.remainder == pytest.approx(hf._spread(full.energies - part.energies), rel=0.05)
    assert hf._spread(full.energies - folded.energies) < 1e-3 * np.ptp(full.energies)


# ---------------------------------------------------------------- levels close to the group

D2 = {"B20": 300.0, "B40": -200.0, "B44": 100.0, "B60": 200.0, "B64": 30.0}


def close_singlets(ion, nucleus, B, **field):
    """(coupling/gap, estimate, error, spread of the levels) of second order for every singlet that
    has another level within 8 cm^-1, against method="full"."""
    scheme = Hamiltonian(Ion(ion, basis="multiplet"), "D2").solve(D2 | field)
    name, couplings = hf._prepare(scheme, nucleus, dict(r3=None))
    for k in np.flatnonzero(np.diff(scheme.energies) < 8):
        inner, e = hf._states(scheme, [k])
        near = hf._Near.of(inner, e, {i: (scheme.states_of(i), scheme.energies[i] / GHZ)
                                      for i in range(len(scheme)) if i != k}, couplings)
        ratio, estimate = near.judge(B)
        if 1e-2 < ratio.max() < hf._TOO_CLOSE:
            second, full = (hyperfine_levels(scheme, nucleus, k, B, method=m).energies
                            for m in ("second-order", "full"))
            yield ratio.max(), estimate, hf._spread(second - full), np.ptp(full)


def test_the_limit_of_second_order_follows_from_its_error():
    """The numbers behind _CLOSE and _TOO_CLOSE (0.1 and 0.3)."""
    rows = np.array([row for ion, nucleus in (("Tb3+", "159Tb"), ("Ho3+", "165Ho"))
                     for b22 in (100.0, 300.0) for B in ((0, 0, 0), (0, 0, 0.05), (0.1, 0.2, 0.2))
                     for row in close_singlets(ion, nucleus, B, B22=b22)])
    rows = rows[rows[:, 2] > 1e-5]                                      # 10 kHz
    ratio, estimate, error, spread = rows.T
    fair = ratio >= hf._CLOSE
    assert fair.sum() > 10 and (~fair).sum() > 5
    assert np.all(estimate[fair] > 0.5 * error[fair]) and np.median(estimate / error) < 6
    assert error[~fair].max() < 0.051 and np.median((error / spread)[fair]) < 0.05


def test_close_level_is_refused_or_told(caplog):
    """A singlet of Tb3+ 0.0057 cm^-1 from the next: 150 GHz came out where 2.5 GHz is right."""
    solve = Hamiltonian(Ion("Tb3+", basis="multiplet"), "D2").solve
    scheme = solve(D2 | {"B22": 1.0})
    with pytest.raises(ValueError, match="level 1 .0.0057 cm.*add level 1 to the group"):
        hyperfine_levels(scheme, "159Tb", 0, [0, 0, 0.01])
    with pytest.raises(ValueError, match="add level 1"):
        spin_hamiltonian(scheme, 0, "159Tb")
    pair, full = (hyperfine_levels(scheme, "159Tb", (0, 1), [0, 0, 0.01], method=m).energies
                  for m in ("second-order", "full"))
    assert pair == pytest.approx(full, abs=1e-3)
    assert hf._spread(pair - full) < 1e-3 * np.ptp(full)


def test_field_that_brings_levels_close(caplog):
    """Allowed without a field, told and then refused as the field grows; the tensors tell it too,
    also in turned axes."""
    scheme = scheme_of("Er3+")
    axis = np.array([0.6, 0.3, 0.74])
    near = spin_hamiltonian(scheme, 0, "167Er", gamma_inf=-60.0)
    ratios = {b: near.near.judge(b * axis)[0].max() for b in np.geomspace(0.1, 60, 60)}
    fair = next(b for b, r in ratios.items() if r > 0.15)
    far = next(b for b, r in ratios.items() if r > 0.4)
    assert ratios[min(ratios)] < 0.1 and near.near.safe <= fair
    with caplog.at_level(logging.WARNING, "starkfield.hyperfine"):
        hyperfine_levels(scheme, "167Er", 0, 0.99 * near.near.safe * axis, gamma_inf=-60.0)
        near.system().levels(0.99 * near.near.safe * axis)
        assert not caplog.records
        hyperfine_levels(scheme, "167Er", 0, fair * axis, gamma_inf=-60.0)
        assert "second order can be wrong by about" in caplog.text
        with pytest.raises(ValueError, match="for second order .*add level"):
            hyperfine_levels(scheme, "167Er", 0, far * axis, gamma_inf=-60.0)
        caplog.clear()
        R = hf.rotation_matrix([1.0, 2.0, 0.5], 1.1)
        system = near.rotated(R).system()
        system.levels(fair * R @ axis)
        system.levels(fair * R @ axis)
        assert len(caplog.records) == 1 and "can be wrong" in caplog.text
        system.levels(far * R @ axis)
        assert "second order does not hold there" in caplog.text


def spoken(caplog, call):
    """(what ``call`` returns, the warnings about levels left out)."""
    caplog.clear()
    with caplog.at_level(logging.WARNING, "starkfield"):
        out = call()
    return out, [t for r in caplog.records if "second order" in (t := r.getMessage())
                 and "quadrupole tensor" not in t]


def test_an_error_that_matters_is_told_far_from_the_limit(caplog):
    """Pr3+ in D3: coupling/gap is 0.03 only, but the levels of the singlet span 0.09 MHz, and
    second order is 2.9 MHz off."""
    field = {"B20": 326.82, "B40": -376.02, "B43": -281.83, "B60": -138.81, "B63": -321.64,
             "B66": -65.67}
    scheme = Hamiltonian(Ion("Pr3+", basis="multiplet"), "D3").solve(field)
    second, said = spoken(caplog, lambda: hyperfine_levels(scheme, "141Pr", 2, gamma_inf=-80.0))
    full = hyperfine_levels(scheme, "141Pr", 2, gamma_inf=-80.0, method="full")
    assert hf._spread(second.energies - full.energies) == pytest.approx(2.87e-3, abs=2e-5)
    assert np.ptp(full.energies) < 1e-4
    assert len(said) == 1 and "coupling/gap 0.031" in said[0] and "the levels span" in said[0]
    assert "to the group, or use hyperfine_levels with method='truncated'" in said[0]
    assert len(spoken(caplog, lambda: spin_hamiltonian(scheme, 2, "141Pr", gamma_inf=-80.0))[1]) == 1


def test_a_field_makes_the_error_matter_once_per_call(caplog):
    """167Er: the error grows as the third power of the field, far below coupling/gap 0.1."""
    scheme = scheme_of("Er3+")
    axis = np.array([0.6, 0.3, 0.74])

    def levels(b, method="second-order"):
        return hyperfine_levels(scheme, "167Er", 0, np.multiply.outer(b, axis), method=method,
                                gamma_inf=-60.0, extra=20)

    fields = np.array([0.01, 0.1, 0.2, 0.3, 0.5])
    second, exact = levels(fields), levels(fields, "truncated")
    error = [hf._spread(a - b) for a, b in zip(second.energies, exact.energies)]
    near = second.system._near
    for b, e in zip(fields, error):
        (_, said), (ratio, estimate) = spoken(caplog, lambda b=b: levels(b)), near.judge(b * axis)
        assert ratio.max() < hf._CLOSE and estimate > 0.5 * e
        assert len(said) == (estimate > 0.010) and (said or e < 0.010)
    assert error[0] < 1e-3 and error[-1] > 0.02
    # one message for many fields, about the worst; a system speaks again when it is ten times worse
    _, said = spoken(caplog, lambda: levels(fields))
    assert len(said) == 1 and "at B = [0.3, 0.15, 0.37] T" in said[0]
    system = spin_hamiltonian(scheme, 0, "167Er", gamma_inf=-60.0).system()
    _, said = spoken(caplog, lambda: [system.levels(b * axis) for b in np.linspace(0, 1, 101)])
    assert 2 <= len(said) <= 3
    # a search visits many fields and speaks of the points that it returns
    points, said = spoken(caplog, lambda: find_zefoz(
        spin_hamiltonian(scheme, 0, "167Er", gamma_inf=-60.0).system(), 3, 5, 1.0, starts=5))
    assert len(said) <= 1
    if not said:
        assert all(np.linalg.norm(p.B) < 1 for p in points)


def test_safe_is_safe_in_every_direction():
    """Below ``within(limit)`` no direction reaches the limit."""
    rng = np.random.default_rng(0)
    for name, nucleus in (("Er3+", "167Er"), ("Nd3+", "143Nd"), ("Yb3+", "171Yb")):
        near = spin_hamiltonian(scheme_of(name, "multiplet"), 0, nucleus, gamma_inf=-60.0).near
        for limit in (1e-4, 0.010, 1.0):
            b = near.within(limit)
            assert b < 100
            for axis in rng.normal(size=(20, 3)) if b > 0 else ():
                ratio, error = near.judge(b * axis / np.linalg.norm(axis))
                assert error < limit and ratio.max(initial=0) < hf._CLOSE
        assert near.safe == near.within(0.010)


def test_equal_levels_are_no_error(caplog):
    """The two states of 169Tm in a singlet stay equal without a field, whatever second order
    does to both."""
    scheme = Hamiltonian(Ion("Tm3+", basis="multiplet"), "D2").solve(D2)
    second, said = spoken(caplog, lambda: hyperfine_levels(scheme, "169Tm", 0))
    assert np.ptp(second.energies) < 1e-9 and not said


# ---------------------------------------------------------------- spin Hamiltonian

@pytest.mark.parametrize("name, nucleus", [("Er3+", "167Er"), ("Yb3+", "173Yb"), ("Nd3+", "143Nd")])
def test_kramers_spin_hamiltonian(name, nucleus):
    """The tensors reproduce the second-order levels, g agrees with LevelScheme.g_tensor, and for a
    pure multiplet A = A_J g/g_J up to the second-order terms."""
    scheme = scheme_of(name, "multiplet")
    h = spin_hamiltonian(scheme, 0, nucleus)
    reference = scheme.g_tensor(0)
    assert h.g @ h.g.T == pytest.approx(reference.G, abs=1e-9)
    assert np.linalg.det(h.g) == pytest.approx(reference.signed, abs=1e-9)
    assert h.g == pytest.approx(h.g.T, abs=1e-9)
    folded = hyperfine_levels(scheme, nucleus, B=FIELD).energies
    tensors = h.system().levels(FIELD)
    misfit = np.abs(relative(folded) - relative(tensors)).max()
    assert misfit < 2 * h.residual[0] + 0.2 * h.residual[1]
    assert h.residual[0] < 0.01 * np.ptp(folded)
    a = 1e-3 * free_ion_a(nucleus) / scheme.ion.ground.J / scheme.ion.lande_g()
    assert np.abs(h.A - a * h.g).max() < 0.02 * np.abs(h.A).max()
    assert len(repr(h).splitlines()) < 10


def test_axial_signs():
    """D4h doublets of Yb3+ 2F7/2: g is diagonal and axial, with the observable sign of det g."""
    scheme = scheme_of("Yb3+", "multiplet", {"B20": 500.0, "B40": 100.0, "B44": 700.0}, "D4h")
    for level in range(4):
        h = spin_hamiltonian(scheme, level, "171Yb")
        assert h.g[0, 0] == pytest.approx(h.g[1, 1], abs=1e-9)
        assert np.abs(h.g - np.diag(h.g.diagonal())).max() < 1e-9
        assert np.linalg.det(h.g) == pytest.approx(scheme.g_tensor(level).signed)


def test_non_kramers_pair_and_singlet():
    """Pr3+: a singlet has only Q and g_n; a pair of singlets also D.S and a rank-1 g."""
    scheme = scheme_of("Pr3+", "multiplet")
    single = spin_hamiltonian(scheme, 0, "141Pr")
    assert single.g is None and single.A is None
    folded = hyperfine_levels(scheme, "141Pr", B=FIELD).energies
    misfit = np.abs(relative(single.system().levels(FIELD)) - relative(folded)).max()
    assert misfit < 2 * single.residual[0] < 1e-7           # rank-4 terms in I: quadrupole squared
    assert single.residual[1] < 1e-9
    assert np.abs(np.linalg.eigvalsh(single.g_n)).max() > 2 * isotope("141Pr").g_n     # enhanced
    pair = spin_hamiltonian(scheme, (0, 1), "141Pr")
    gap = (scheme.energies[1] - scheme.energies[0]) / GHZ
    assert np.abs(pair.g[:, :2]).max() < 1e-9 and np.linalg.norm(pair.g[:, 2]) > 0.1
    assert pair.splitting[1:] == pytest.approx([0, 0], abs=1e-6)
    assert pair.splitting[0] == pytest.approx(gap, rel=1e-2)


def test_pseudo_nuclear_zeeman_closed_form():
    """Van Vleck singlet of a pure multiplet: g_n mu_N -> g_n mu_N delta_ab
    + 2 A_J g_J mu_B sum_r Re<0|J_a|r><r|J_b|0> / (E_r - E_0) and Q_ab = -A_J^2 (same sum),
    traceless; 4f quadrupole switched off by R_Q = 1."""
    scheme = scheme_of("Pr3+", "multiplet")
    ion, nucleus = scheme.ion, isotope("141Pr")
    a = 1e-3 * free_ion_a("141Pr") / 4
    ground = scheme.vectors[:, 0]
    m = np.array([scheme.vectors.conj().T @ (ion.operator("J" + x) @ ground) for x in "xyz"])[:, 1:]
    gaps = (scheme.states[1:] - scheme.states[0]) / GHZ
    sums = np.real((m.conj() / gaps) @ m.T)
    h = spin_hamiltonian(scheme, 0, "141Pr", R_Q=1.0)
    mu_b, mu_n = MU_B / GHZ, MU_N / GHZ
    enhanced = nucleus.g_n * np.eye(3) + 2 * a * ion.lande_g() * mu_b * sums / mu_n
    assert h.g_n == pytest.approx(enhanced, rel=1e-9)
    q = -a**2 * sums
    assert h.Q == pytest.approx(q - np.trace(q) / 3 * np.eye(3), abs=1e-12)


# ---------------------------------------------------------------- published spin Hamiltonians

def axial(par, perp):
    return np.diag([perp, perp, par])


# 171Yb3+:YVO4. Kindem et al., Phys. Rev. B 98, 024404 (2018), arXiv:1805.01068: A (GHz), g_n,
# excited g. Ground g values: quoted in the supplement of arXiv:1907.12161 (section 6.5).
YB_GROUND = SpinSystem.from_tensors(axial(-6.08, 0.85), axial(-4.82, 0.675), 0.5, g_n=0.987)
YB_EXCITED = SpinSystem.from_tensors(axial(2.51, 1.7), axial(4.86, 3.37), 0.5, g_n=0.987)


def test_yb_yvo4_zero_field():
    """Splittings marked in Fig. 1 of the paper: 0.675 GHz (ground), 3.370 GHz (excited); the others
    follow from the eigenvalues A_par/4 (twice), -A_par/4 +- A_perp/2."""
    ground, excited = YB_GROUND.levels(), YB_EXCITED.levels()
    assert np.diff(ground) == pytest.approx([0, 4.82 / 2 - 0.675 / 2, 0.675], abs=1e-9)
    assert np.diff(excited) == pytest.approx([3.37, 4.86 / 2 - 3.37 / 2, 0], abs=1e-9)


def test_yb_yvo4_in_field():
    """Nuclear spin line at 440 mT along c: 2410.77 MHz (Fig. 6, centre read off the plot). A_par is
    given to 10 MHz, so A_par/2 allows +-2.5 MHz."""
    levels = YB_GROUND.levels([0, 0, 0.44])
    lines = 1e3 * np.array([levels[1] - levels[0], levels[3] - levels[2]])
    assert np.abs(lines - 2410.77).min() < 2.5


def symmetric(xx, yy, zz, xy, xz, yz):
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


def test_er_yso_ground_state():
    """167Er3+:Y2SiO5 site 1. Tensors of Chen et al., Phys. Rev. B 97, 024419 (2018), as printed
    in Table I of the supplement of Horvath et al., Phys. Rev. Lett. 123, 057401 (2019),
    arXiv:1809.01058, against the zero-field levels (GHz) printed in its Table IV.

    The printed levels are all 0.10 % larger than those of the printed tensors (up to 5.3 MHz, more
    than rounding). The reason is not known; at B = 0 this Hamiltonian contains no constants. The
    test keeps this difference visible. The wrong sign of Q would shift levels by 330 MHz."""
    g = symmetric(2.90, 8.90, 5.12, -2.95, -3.56, 5.57)
    a = 1e-3 * symmetric(274.29, 827.50, 706.15, -202.52, -350.82, 635.15)
    q = 1e-3 * symmetric(10.40, -5.95, -4.44, -9.12, -9.96, -14.32)
    levels = SpinSystem.from_tensors(g, a, 3.5, q).levels()
    published = [0, 0, .8643, .8645, 1.6455, 1.6672, 2.1919, 2.7385, 3.0662, 3.5237, 4.0143, 4.0437,
                 4.7145, 4.7154, 5.4199, 5.4199]
    ratio = np.array(published[2:]) / (levels - levels[0])[2:]
    assert ratio.mean() == pytest.approx(1.0010, abs=1e-4)
    assert np.ptp(ratio) < 2e-4 and levels[1] - levels[0] < 5e-5
    wrong = SpinSystem.from_tensors(g, a, 3.5, -q).levels()
    assert np.abs(wrong - wrong[0] - published).max() > 0.3


# ---------------------------------------------------------------- derivatives and ZEFOZ

@pytest.mark.parametrize("quadratic", [False, True])
def test_derivatives_against_finite_differences(quadratic):
    if quadratic:                                     # second-order system: H2 is not zero
        system = hf._second_order_system(scheme_of("Pr3+", "multiplet"), [0, 1], hf._couplings(
            scheme_of("Pr3+", "multiplet"), isotope("141Pr")))
    else:
        system = hyperfine_levels(scheme_of("Yb3+", "multiplet"), "173Yb").system
    b, step = np.array([0.031, -0.02, 0.044]), 1e-4
    exact = system.transition(1, 4, b)

    def frequency(x):
        e = system.levels(x)
        return e[4] - e[1]

    def slope(x):
        return system.transition(1, 4, x).gradient

    shifts = step * np.eye(3)
    gradient = [(frequency(b + d) - frequency(b - d)) / (2 * step) for d in shifts]
    curvature = [(slope(b + d) - slope(b - d)) / (2 * step) for d in shifts]
    assert exact.gradient == pytest.approx(np.array(gradient), rel=1e-4, abs=1e-5)
    assert exact.curvature == pytest.approx(np.array(curvature), rel=1e-3, abs=1e-3)
    with pytest.raises(ValueError, match="degenerate"):
        SpinSystem.from_tensors(g=np.eye(3)).transition(0, 1)


def test_zefoz_analytic():
    """H = A S.I + a B Sz - b B Iz, A > 0. The states m = +1, E = A/4 + (a - b) B/2, and
    m = 0 (upper), E = -A/4 + sqrt(A^2 + (a + b)^2 B^2)/2, are parallel where
    B = +-A (a - b) / (2 (a + b) sqrt(a b)), for a, b > 0."""
    coupling, g, g_n = 0.01, 2.0, 400.0                # g_n enlarged: b of the order of a
    a, b = g * MU_B / GHZ, g_n * MU_N / GHZ
    system = SpinSystem.from_tensors(g * np.eye(3), coupling * np.eye(3), 0.5, g_n=g_n)
    b0 = coupling * (a - b) / (2 * (a + b) * np.sqrt(a * b))
    levels = system.levels([0, 0, b0])
    energies = {"+1": coupling / 4 + (a - b) * b0 / 2, "-1": coupling / 4 - (a - b) * b0 / 2,
                "0+": -coupling / 4 + np.hypot(coupling, (a + b) * b0) / 2}
    index = {k: int(np.argmin(np.abs(levels - e))) for k, e in energies.items()}
    lower, upper = sorted([index["+1"], index["0+"]])
    points = find_zefoz(system, lower, upper, 3 * b0, directions=[[0, 0, 1]], tolerance=1e-7)
    fields = [p.B[2] for p in points]
    assert min(abs(np.array(fields) - b0)) < 1e-6 * b0
    best = points[int(np.argmin(abs(np.array(fields) - b0)))]
    bend = (a + b) ** 2 * coupling**2 / (2 * np.hypot(coupling, (a + b) * b0) ** 3)
    assert abs(best.curvature[2, 2]) == pytest.approx(bend, rel=1e-6)
    db = 1e-3 * b0
    actual = np.diff(system.levels([0, 0, b0 + db])[[lower, upper]])[0] - best.frequency
    assert abs(actual) == pytest.approx(bend * db**2 / 2, rel=1e-2)
    assert abs(actual) <= 1.01 * best.sensitivity(db)


def test_zefoz_at_zero_field():
    """171Yb:YVO4: 0.675 GHz transition, f = sqrt(A_perp^2 + (g_par mu_B + g_n mu_N)^2 Bz^2), so
    d2f/dBz2 = (g_par mu_B - ...)^2 / A_perp; B = 0 is a ZEFOZ point by time reversal."""
    points = find_zefoz(YB_GROUND, 2, 3, 0.05, starts=5)
    zero = min(points, key=lambda p: np.linalg.norm(p.B))
    assert np.linalg.norm(zero.B) < 1e-9 and zero.frequency == pytest.approx(0.675)
    slope = -6.08 * MU_B / GHZ + 0.987 * MU_N / GHZ
    assert zero.curvature[2, 2] == pytest.approx(slope**2 / 0.675, rel=1e-9)


def test_zefoz_low_symmetry():
    """Points found in three dimensions are stationary by finite differences too."""
    system = hyperfine_levels(scheme_of("Er3+", "multiplet"), "167Er").system
    points = [p for p in find_zefoz(system, 6, 7, 0.1, starts=15) if np.linalg.norm(p.B) > 1e-6]
    assert points
    for p in points:
        for axis in np.eye(3):
            def slope(h):
                up, down = (np.diff(system.levels(p.B + x * axis)[6:8])[0] for x in (h, -h))
                return (up - down) / (2 * h)
            assert abs(4 * slope(1e-6) - slope(2e-6)) / 3 < 1e-5         # Richardson
    # time reversal: every point has its partner at -B
    assert all(any(np.allclose(p.B, -q.B, atol=1e-7) for q in points) for p in points)


# ---------------------------------------------------------------- quadratic Zeeman splitting

E_DOUBLET = {"B20": 500.0, "B40": -100.0, "B44": 400.0}


def test_quadratic_splitting_of_a_non_kramers_doublet():
    """Pr3+ E doublet of D4, field normal to the axis: g is zero there and the splitting grows as
    B^2. Without a nucleus the spin Hamiltonian has to give that of the crystal-field levels."""
    h = Hamiltonian(Ion("Pr3+", basis="multiplet"), "D4")
    scheme = h.solve(E_DOUBLET)
    level = scheme.degeneracy.tolist().index(2)
    model = spin_hamiltonian(scheme, level, hf.Isotope("none", 0, 0.0))
    assert model.residual == pytest.approx((0, 0, 0), abs=1e-9)
    for direction in ([1, 0, 0], [1, 1, 0], [0.8, 0.3, 0.0]):
        for b, error in ((0.1, 1e-4), (2.0, 5e-3)):           # the next term is of order B^4
            field = b * np.array(direction, float)
            states = h.solve(E_DOUBLET, B=field).states
            near = np.sort(np.abs(states - scheme.energies[level]).argsort()[:2])
            exact = np.ptp(states[near]) / GHZ
            assert np.ptp(model.system().levels(field)) == pytest.approx(exact, rel=error)
    assert np.ptp(model.system().levels([2.0, 0, 0])) == pytest.approx(2.06, abs=0.01)
    y = model.quadratic_spin
    assert y == pytest.approx(y.transpose(1, 0, 2)) and "Y = " in repr(model)
    assert np.abs(y[:, :, 2]).max() < 1e-12 * np.abs(y).max()       # S_z is odd in time


def test_quadratic_splitting_with_a_nucleus():
    """The tensors stay within ``residual`` of the second-order levels, also at 2 T."""
    scheme = Hamiltonian(Ion("Pr3+", basis="multiplet"), "D4").solve(E_DOUBLET)
    level = scheme.degeneracy.tolist().index(2)
    model = spin_hamiltonian(scheme, level, "141Pr")
    assert model.residual[2] < 1e-9
    for field in ([0.5, 0, 0], [2.0, 0, 0], [1.4, 1.4, 0], [0.3, 0.2, 1.0]):
        folded = hyperfine_levels(scheme, "141Pr", (level,), field).energies
        ours = model.system().levels(field)
        bound = model.residual[0] + model.residual[1] * np.abs(field).sum()
        difference = (folded - folded.mean()) - (ours - ours.mean())
        assert np.abs(difference).max() < bound


def test_quadratic_splitting_of_a_pair_of_singlets():
    """169Tm3+ with r3 = 0: levels of the tensors and of the second-order system are the same."""
    params = {"B20": 10.0, "B22": 3.0, "B21i": 2.0, "B44": 7.0}
    scheme = Hamiltonian(Ion("Tm3+", basis="multiplet")).solve(params)
    model = spin_hamiltonian(scheme, (0, 1), "169Tm", r3=0.0)
    for field in ([0.01, 0, 0], [0.02, -0.01, 0.03]):
        folded = hyperfine_levels(scheme, "169Tm", (0, 1), field, r3=0.0).energies
        assert relative(model.system().levels(field)) == pytest.approx(relative(folded), abs=1e-8)
        without = SpinSystem.from_tensors(model.g, model.A, 0.5, model.Q, model.g_n,
                                          model.splitting, model.quadratic).levels(field)
        assert np.abs(relative(without) - relative(folded)).max() > 1e-6


def test_no_quadratic_splitting_of_a_kramers_doublet():
    """B B S is odd in time."""
    model = spin_hamiltonian(scheme_of("Er3+", "multiplet"), 0, "167Er")
    assert np.abs(model.quadratic_spin).max() < 1e-9 * np.abs(model.quadratic).max()
    assert "Y = " not in repr(model)
    single = spin_hamiltonian(scheme_of("Pr3+", "multiplet"), 0, "141Pr")
    assert single.quadratic_spin is None and len(single.residual) == 3


# ---------------------------------------------------------------- crossings, signs, truncation

def test_truncated_follows_a_clean_crossing():
    """With B20 alone and B along z, |M> are the eigenstates: E = E_M + g_J mu_B B M, also after
    the levels of the group have crossed others."""
    ion = Ion("Er3+", basis="multiplet")
    scheme = Hamiltonian(ion, "D2d").solve({"B20": 1.0})
    m = abs(scheme.composition(0, 1)[0][1])
    fields = np.array([0.001, 0.05, 0.2, 1.0])
    out = hyperfine_levels(scheme, "166Er", (0,), np.outer(fields, [0, 0, 1.0]), "truncated")
    zeeman = ion.lande_g() * MU_B * m * fields / GHZ
    assert out.energies == pytest.approx(np.outer(zeeman, [-1, 1]), rel=1e-9)
    # the hyperfine coupling of 167Er is larger than the gap of 0.0076 cm^-1 to the next level
    with pytest.raises(ValueError, match="mixes strongly"):
        hyperfine_levels(scheme, "167Er", (0,), [0, 0, 0.05], "truncated")
    with pytest.raises(ValueError, match="mixes strongly"):
        hyperfine_levels(scheme, "166Er", (0,), [1.0, 0, 0], "truncated")


def test_no_sign_for_a_doublet_without_determinant():
    """B20 < 0: |+-M> has g = 2 g_J M along z only, except |+-1/2>. det g = 0, so g_zz >= 0."""
    ion = Ion("Er3+", basis="multiplet")
    scheme = Hamiltonian(ion, "D2d").solve({"B20": -500.0})
    for i in range(len(scheme)):
        m = abs(scheme.composition(i, 1)[0][1])
        g = spin_hamiltonian(scheme, i, "166Er").g
        assert g[2, 2] == pytest.approx(2 * ion.lande_g() * m, rel=1e-9)
        if m > 0.5:
            assert np.abs(g - np.diag([0, 0, g[2, 2]])).max() < 1e-6


def test_truncated_scheme_has_no_zero_error(caplog):
    ion, params = Ion("Yb3+"), {"zeta": 2900.0, "B20": 300.0, "B44": 500.0}
    with caplog.at_level(logging.WARNING, "starkfield"):
        whole = hyperfine_levels(Hamiltonian(ion, "D2d").solve(params), "171Yb", method="full")
        assert whole.growth == whole.remainder == 0 and not caplog.records
        cut = Hamiltonian(ion, "D2d", truncate=10.0).solve(params)
        part = hyperfine_levels(cut, "171Yb", method="full")
    assert part.growth is None and part.remainder is None
    assert "6 of 14 states are missing" in caplog.text
    assert np.abs(relative(part.energies) - relative(whole.energies)).max() > 1e-5


def test_derivatives_exist_for_any_resolved_splitting():
    """g mu_B B with B = 1e-10 T is below 1e-8 GHz, but exact."""
    system = SpinSystem.from_tensors(g=2 * np.eye(3))
    line = system.transition(0, 1, [0, 0, 1e-10])
    assert line.gradient == pytest.approx([0, 0, 2 * MU_B / GHZ], rel=1e-12)


def test_bad_tensors_and_isotopes():
    for spin in (0.3, -0.5, np.nan):
        with pytest.raises(ValueError, match="nuclear spin"):
            SpinSystem.from_tensors(I=spin)
        with pytest.raises(ValueError, match="nuclear spin"):
            hf.Isotope("x", spin, 1.0)
    q = np.zeros((3, 3))
    q[0, 1] = 1.0
    for options, message in ((dict(Q=q), "symmetric"), (dict(Q=np.eye(3) * 1j), "real"),
                             (dict(A=np.full((3, 3), np.nan)), "finite"),
                             (dict(g=np.eye(2)), "shape"), (dict(splitting=[1.0, 2.0]), "shape")):
        with pytest.raises(ValueError, match=message):
            SpinSystem.from_tensors(I=1.0, **options)
    with pytest.raises(ValueError, match="finite"):
        hf.Isotope("x", 0.5, np.nan)
    with pytest.raises(ValueError, match="3-vector"):
        SpinSystem.from_tensors(g=np.eye(3)).levels([0, np.inf, 0])


def test_zefoz_partner():
    """The analytic pair +-b0 (see test_zefoz_analytic) from a single start. If H0 holds a constant
    field, the points are not a pair and none is invented."""
    coupling, g, g_n = 0.01, 2.0, 400.0
    a, b = g * MU_B / GHZ, g_n * MU_N / GHZ
    system = SpinSystem.from_tensors(g * np.eye(3), coupling * np.eye(3), 0.5, g_n=g_n)
    b0 = coupling * (a - b) / (2 * (a + b) * np.sqrt(a * b))
    seen = []
    for lower in range(3):
        for upper in range(lower + 1, 4):
            points = find_zefoz(system, lower, upper, 3 * b0, [[0, 0, 1]], starts=3)
            fields = np.sort([p.B[2] for p in points])
            assert fields == pytest.approx(-fields[::-1], abs=1e-9)
            seen += fields.tolist()
            offset = SpinSystem(system.H0 + 0.3 * b0 * system.H1[2], system.H1)
            for p in find_zefoz(offset, lower, upper, 3 * b0, [[0, 0, 1]], starts=3):
                assert np.linalg.norm(offset.transition(lower, upper, p.B).gradient) < 1e-6
    assert np.abs(np.array(seen) - b0).min() < 1e-6 * b0


# ---------------------------------------------------------------- the missing lattice part

def er_cawo4():
    """Set D of Gualtieri and de Lhery for Er3+:CaWO4 (examples/05), a numerical test case: its
    level 0 is not the observed ground doublet, which is 11.5 cm^-1 higher."""
    path = Path(__file__).parents[1] / "examples" / "literature" / "er_cawo4_gualtieri1971.json"
    field = json.loads(path.read_text(encoding="utf-8"))["parameters"]["values"]
    return Hamiltonian(Ion("Er3+"), "S4").solve({**free_ion("Er3+"), **field})


def test_quadrupole_without_lattice_part_is_reported(caplog):
    """167Er3+ in CaWO4: Q_zz = -3.36 MHz measured (arXiv:2601.16362, p. 4). The default has the
    wrong sign and is several times too large, so it must not pass without a word. Set D stands for
    a calculated field here; the listing of the manual shows the same for the observed doublet."""
    scheme = er_cawo4()
    with caplog.at_level(logging.WARNING, "starkfield"):
        tensors = spin_hamiltonian(scheme, 0, "167Er")
    assert 1e3 * tensors.Q[2, 2] > 3 * 3.36
    assert tensors.open_shell_only and "MHz (open shell only)" in repr(tensors)
    assert len(caplog.records) == 1
    for said in ("167Er", "lattice part is missing", "sign", "gamma_inf", "R_Q"):
        assert said in caplog.text
    for options in ({"gamma_inf": 0.0}, {"gamma_inf": -80.0}, {"lattice": np.zeros((3, 3))}):
        caplog.clear()
        with caplog.at_level(logging.WARNING, "starkfield"):
            given = spin_hamiltonian(scheme, 0, "167Er", **options)
            hyperfine_levels(scheme, "167Er", **options)
        assert not caplog.records and not given.open_shell_only
        assert "open shell" not in repr(given)


def test_quadrupole_is_reported_once_per_call(caplog):
    scheme = scheme_of("Nd3+", "multiplet")
    fields = np.outer(np.linspace(0, 0.1, 5), [0, 0, 1])
    with caplog.at_level(logging.WARNING, "starkfield"):
        both = hyperfine_levels(scheme, ["143Nd", "145Nd"], B=fields, method="truncated")
    assert list(both) == ["143Nd", "145Nd"] and len(caplog.records) == 1
    assert "143Nd, 145Nd:" in caplog.text


@pytest.mark.parametrize("ion, nucleus, group, params", [
    ("Yb3+", "171Yb", "D2d", {"B20": 500.0}),                               # I = 1/2
    ("Er3+", "167Er", "Oh", {"B40": 200.0, "B60": 30.0}),                   # cubic
    ("Er3+", "167Er", None, {"B40": 200.0, "B44": 119.5, "B60": 30.0, "B64": -56.1}),
    ("Er3+", "167Er", None, {"B20": 1e-12, "B40": 200.0, "B44": 119.5}),    # rounding
])
def test_quadrupole_is_not_reported_without_cause(caplog, ion, nucleus, group, params):
    scheme = scheme_of(ion, "multiplet", params, group)
    with caplog.at_level(logging.WARNING, "starkfield"):
        hyperfine_levels(scheme, nucleus, method="full")           # no level is singled out
    assert not caplog.records


def test_quadrupole_is_said_once_for_a_response(caplog):
    """transition_response solves the hyperfine problem several times."""
    hamiltonian = Hamiltonian(Ion("Er3+"), "S4")
    field = {"B20": 100.0, "B40": -100.0, "B44": 100.0}
    params = {**free_ion("Er3+"), **field}
    for _ in range(2):                                              # once for each call
        caplog.clear()
        with caplog.at_level(logging.WARNING, "starkfield"):
            transition_response(hamiltonian, params, {"B20": 1.0}, "167Er", [0], 0, 2,
                                B=(0.0, 0.0, 0.1))
        # and once that the next doublet, 0.7 cm^-1 away, makes second order wrong by some 60 MHz
        assert ["lattice" in r.getMessage() for r in caplog.records].count(True) == 1
        assert ["close to the group" in r.getMessage() for r in caplog.records].count(True) == 1
        assert len(caplog.records) == 2


def test_quadrupole_is_said_once_for_a_fit_of_a_model(caplog):
    scheme = er_cawo4()

    def residual(p):
        return np.array([p["a"] * spin_hamiltonian(scheme, 0, "167Er").Q[2, 2] - 0.01])

    for _ in range(2):
        caplog.clear()
        with caplog.at_level(logging.WARNING, "starkfield"):
            fit(residual, ["a"], start={"a": 1.0})
        assert len(caplog.records) == 1
    caplog.clear()
    with caplog.at_level(logging.WARNING, "starkfield"):          # outside a fit: every call
        residual({"a": 1.0})
        residual({"a": 1.0})
    assert len(caplog.records) == 2


def test_docstring_says_that_k_is_not_in_the_hyperfine_term():
    text = " ".join(hyperfine_levels.__doc__.split())
    assert "``r3``; k is not applied to it" in text


class _Plain:
    """A level scheme of made-up energies (GHz), each level one state."""

    def __init__(self, ghz):
        self.energies = np.array(ghz, float) * GHZ
        self.degeneracy = np.ones(len(ghz), int)

    def __len__(self):
        return len(self.energies)

    def states_of(self, i):
        return np.eye(len(self))[:, [i]]


def made_up(ghz, w):
    """(second-order system of level 0, its error in GHz) for the coupling matrix w in GHz."""
    w = np.array(w, float)
    zero = np.zeros_like(w)
    far = 10.0 * np.eye(len(w))                       # moves no level apart: keeps them all in view
    couplings = hf._Couplings([(w, np.eye(1))], np.zeros((1, 1)), [far, zero, zero],
                              np.zeros((3, 1, 1)))
    system = hf._second_order_system(_Plain(ghz), [0], couplings)
    exact = np.linalg.eigvalsh(np.diag(ghz) + w)
    return system, np.abs(exact - system._energies(np.zeros(3))[0]).min()


def test_a_coupling_through_a_third_level_is_in_the_error():
    system, error = made_up([0, 600, 1800], [[0, 20, 20], [20, 0, 20], [20, 20, 0]])
    assert error == pytest.approx(0.01554, abs=1e-5)
    assert system._near.judge()[1] == pytest.approx(error, rel=0.1)
    assert "second order can be wrong by about 16 MHz" in system._near.doubt(np.zeros(3), 1.0)[1]


@pytest.mark.parametrize("gap", [1.0, 0.0])
def test_a_close_level_coupled_only_through_a_third_is_refused(gap):
    with pytest.raises(ValueError, match="level 1 .*add level 1 to the group"):
        made_up([0, gap, 600], [[0, 0, 20], [0, 0, 20], [20, 20, 0]])


def test_a_level_at_the_same_energy_that_nothing_couples_is_no_fault():
    system, error = made_up([0, 0, 600], [[0, 0, 20], [0, 0, 0], [20, 0, 0]])
    assert system._near.judge()[1] == pytest.approx(error, rel=0.01)
