"""Optical lines between hyperfine levels: published branching ratios, selection rules, sum rules,
time reversal and independent diagonalisations."""
import logging
from dataclasses import replace

import numpy as np
import pytest

from starkfield import Hamiltonian, HyperfineLines, Ion, free_ion, hyperfine_lines
from starkfield._rotations import rotation_matrix, wigner_d_rotation
from starkfield.field import rotate
from starkfield.hyperfine import (SpinHamiltonian, branching, hyperfine_levels, match_branching,
                                  principal)
from starkfield.optical import Transitions, expand_intensity, intensity_basis

# D2d field of Yb3+ in YVO4 in the setting "-42m", cm^-1: fitted roughly to published levels and g
# values; only the symmetry of the states matters here
YB = {"B20": -377.0, "B40": 1231.0, "B44": -1114.0, "B60": -314.0, "B64": 22.0}


def yb_scheme(group="-42m", params=YB):
    return Hamiltonian(Ion("Yb3+"), group).solve({**free_ion("Yb3+"), **params})


def random_intensity(group, seed=0, scale=1e-11):
    rng = np.random.default_rng(seed)
    return expand_intensity({n: scale * rng.normal() for n in intensity_basis(group)}, group)


def general_field(seed=1):
    """A field without any symmetry, cm^-1."""
    rng = np.random.default_rng(seed)
    names = [f"B{k}{q}{i}" for k in (2, 4, 6) for q in range(k + 1) for i in ("", "i")
             if q or not i]
    return {name: 200.0 * rng.normal() for name in names}


def shared(matrix, lower, upper):
    """Mean over degenerate states, written out here: energies closer than 1 kHz are one level."""
    out = np.array(matrix, float)
    for axis, energies in ((0, upper), (1, lower)):
        same = np.abs(energies[:, None] - energies[None, :]) < 1e-6
        mean = same / same.sum(axis=1, keepdims=True)
        out = mean @ out if axis == 0 else out @ mean.T
    return out


# ---------------------------------------------------------------- Nd3+:YVO4

# g values and branching ratios of M. Afzelius et al., arXiv:1002.2917, p. 3 and 4: |g_perp| =
# 2.361, |g_par| = 0.915 (4I9/2 Z1), |g_perp| = 0.28, |g_par| = 1.13 (4F3/2 Y1), all taken
# negative; R = 0.270 at 45 degrees from c and 0.278 at 51 degrees, light polarised along c
ND_G = (np.diag([-2.361, -2.361, -0.915]), np.diag([-0.28, -0.28, -1.13]))
ND_R = {45: 0.270, 51: 0.278}


def xz(theta, size=1.0):
    t = np.radians(theta)
    return size * np.array([np.sin(t), 0.0, np.cos(t)])


@pytest.mark.parametrize("theta", [45, 51])
def test_nd_from_the_two_g_tensors(theta):
    """The D2d light along c keeps the label of the effective spin: ed_z is the unit matrix in the
    bases in which both g are negative. The ratio then has a closed form in the two spin axes."""
    lower, upper = (SpinHamiltonian.from_tensors(0, g=g) for g in ND_G)
    ed = np.zeros((3, 2, 2))
    ed[2] = np.eye(2)
    lines = HyperfineLines.from_tensors(lower, upper, ed=ed)
    for size in (0.01, 0.31, 3.0):                     # spin Hamiltonians: no dependence on |B|
        ratio = lines.at(xz(theta, size)).lambda_ratio(0, 1, 0, "pi")
        assert ratio == pytest.approx(ND_R[theta], abs=6e-4)
    w_l, w_u = (g.T @ xz(theta) / np.linalg.norm(g.T @ xz(theta)) for g in ND_G)
    assert ratio == pytest.approx((1 - w_u @ w_l) / (1 + w_u @ w_l), rel=1e-9)


def test_nd_from_the_crystal_field():
    """F. G. Anderson et al., Phys. Rev. B 50, 14802 (1994), Table IV, x in a mirror plane: the
    ratio at 0.31 T for three random sets of intensity parameters; against |B| and against the
    exact diagonalisation of all states."""
    field = {"B20": -141, "B40": 616, "B60": -1158, "B44": 1008, "B64": -285}
    scheme = Hamiltonian(Ion("Nd3+"), "-4m2").solve({**free_ion("Nd3+"), **field})
    y1 = int(scheme.multiplet("4F3/2").indices[0])
    start = int(scheme.degeneracy[:y1].sum())
    for seed in range(3):
        A = random_intensity("-4m2", seed, 1e-9)    # ED far above MD, as measured
        lines = HyperfineLines(scheme, None, 0, y1, A=A, group="-4m2")
        exact = Transitions(scheme, A=A, group="-4m2")
        for theta, value in ((45, 0.270), (51, 0.274)):
            at = lines.at(xz(theta, 0.31))
            ratio = at.lambda_ratio(0, 1, 0, "pi")
            assert ratio == pytest.approx(value, abs=3e-3)
            pi = exact.zeeman(xz(theta, 0.31)).ed[2, start]
            assert abs(at.ed[2, 0, 1] / at.ed[2, 0, 0]) ** 2 == pytest.approx(
                abs(pi[1] / pi[0]) ** 2, abs=2e-5)                  # ED alone against ED alone
        # |B| matters a little, through J mixing by the field: 0.2695 at 0.01 T, 0.272 at 1 T
        small, large = (lines.at(xz(45, b)).lambda_ratio(0, 1, 0, "pi") for b in (0.01, 1.0))
        assert 1e-3 < large - small < 4e-3


# ---------------------------------------------------------------- 171Yb3+:YVO4

# J. M. Kindem et al., Phys. Rev. B 98, 024404 (2018), Table I (examples/literature): the allowed
# lines as (excited, ground) states by ascending energy; ground levels (1,2), 3, 4, excited 1, 2,
# (3,4) of the paper
PI = {(0, 3), (1, 2), (2, 0), (2, 1), (3, 0), (3, 1)}
SIGMA = {(0, 0), (0, 1), (1, 0), (1, 1), (2, 2), (2, 3), (3, 2), (3, 3)}


def allowed(table):
    # the hyperfine mixing with other levels gives forbidden lines up to 5e-6 of the strongest
    return {(int(u), int(i)) for u, i in zip(*np.nonzero(table > 1e-4 * table.max()))}


@pytest.mark.parametrize("group, sign", [("-42m", 1), ("-4m2", -1)])
@pytest.mark.parametrize("seed", [0, 1])
def test_yb_selection_rules(group, sign, seed):
    """The same crystal in both settings of the twofold axes, random intensity parameters."""
    scheme = yb_scheme(group, {**YB, "B44": sign * YB["B44"], "B64": sign * YB["B64"]})
    y1 = int(scheme.multiplet("2F5/2").indices[0])
    lines = HyperfineLines(scheme, "171Yb", 0, y1, A=random_intensity(group, seed), group=group)
    at = lines.at()
    assert np.ptp(at.lower_energies[:2]) < 1e-6 and np.ptp(at.upper_energies[2:]) < 1e-6
    sigma, pi = at.strength("sigma"), at.strength("pi")
    pi_ed = shared(np.abs(at.ed[2]) ** 2, at.lower_energies, at.upper_energies)
    assert allowed(pi_ed) == PI
    # sigma light: magnetic dipole along c does not join the two irreps, ED alone decides
    assert allowed(sigma) == SIGMA
    # pi light: its magnetic field is normal to c and follows the sigma rules
    md = HyperfineLines(scheme, "171Yb", 0, y1).at()
    assert allowed(md.strength("pi")) == SIGMA
    assert pi == pytest.approx(pi_ed * _local(1.0) + md.strength("pi"), abs=1e-2 * pi.max())
    # fixed by symmetry: the pairs 4-1 and 3-2 of the paper; 3 and 4 to the doublet; x = y
    assert pi_ed[0, 3] == pytest.approx(pi_ed[1, 2], rel=1e-4)
    assert sigma[2, 2] == pytest.approx(sigma[2, 3], rel=1e-4)
    assert at.strength((1, 0, 0), k=(0, 1, 0)) == pytest.approx(sigma, abs=1e-9 * sigma.max())


def _local(n):
    return ((n**2 + 2) / 3) ** 2


# ---------------------------------------------------------------- 151Eu3+:Y2SiO5

def eu_state(angles_m, g, angles_q, E, D):
    return SpinHamiltonian.from_tensors(2.5, M=principal(np.array(g) / 1e3, angles_m),
                                        Q=principal(np.array([-E, E, D]) / 1e3, angles_q))


@pytest.fixture(scope="module")
def eu():
    """Y. Ma et al., arXiv:1711.01814, Table 1, the signs chosen by match_branching from the 21
    measured ratios of arXiv:2507.05140, Table II (as docs/listings/published.py)."""
    ground = eu_state((-153.2297, -68.3, 10.113), (11.802, 4.7502, -5.827),
                      (-171.681, -51.16, 49.4), -2.7359, -12.3819)
    excited = eu_state((-79.51, 89.65, -68.670), (9.59, 9.444, 10.189),
                       (35.4201, -30.44, 1.3725), 5.8713, 27.18611)

    def axis(theta, phi):
        t, p = np.radians([theta, phi])
        return np.array([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)])

    b = axis(3.20, 331.76)
    frame = np.array([axis(92.8220, 0.0218), axis(88.4860, 89.9471), b])
    x = np.nan
    measured = np.array([[84.7, 3.6, 2.7, 7.8, x, 3.5], [3.8, 85.5, 7.5, x, x, x],
                         [9.0, x, 62.9, 4.0, x, 18.5], [x, 7.2, x, 64.8, 16.8, x],
                         [x, x, 17.2, x, 4.8, 72.7], [x, x, 6.0, 15.5, 73.0, x]]) / 100
    field = np.array([-30.8, 227.0, 0.0]) / 1e3 @ frame
    best = match_branching(ground.image(b), excited.image(b), [(field, measured)], error=0.02)[0]
    return best.lower, best.upper, field


def test_singlets_are_branching(eu, caplog):
    lower, upper, field = eu
    lines = HyperfineLines.from_tensors(lower, upper)
    dipole = np.array([1.0, -2.0, 0.5]) * 1e-12
    with_ed = HyperfineLines.from_tensors(lower, upper, ed=dipole, centre=17240.0)
    for B in (field, (0.0, 0.0, 0.0), (0.4, -0.2, 0.7)):
        table = branching(lower, upper, B)
        at = lines.at(B)
        assert np.array_equal(at.strength(), table.T)
        assert at.branching() == pytest.approx(table.T, abs=1e-12)
        assert with_ed.at(B).strength("pi") == pytest.approx(
            (dipole[2] * _local(1.0) ** 0.5) ** 2 * table.T, rel=1e-9)
        assert with_ed.at(B).branching() == pytest.approx(table.T, abs=1e-5)     # nu^3
        gaps = [np.linalg.eigvalsh(s.system().hamiltonian(B)) for s in (lower, upper)]
        assert at.frequency == pytest.approx(gaps[1][:, None] - gaps[0][None, :], abs=1e-12)
    assert not caplog.records
    with pytest.raises(ValueError, match="need the dipole"):
        lines.at(field).rates()
    with caplog.at_level(logging.WARNING):                                # signs as printed
        HyperfineLines.from_tensors(replace(lower, signs_known=False), upper).at(field)
    assert "signs of these tensors are not known" in caplog.text


# ---------------------------------------------------------------- Er3+:Y2SiO5 cyclicity

# Er3+:Y2SiO5 site 1, measured g tensors of 4I15/2 Z1 and 4I13/2 Y1: Y. Sun et al., Phys. Rev. B 77
# (2008), as tabulated in arXiv:2206.09080, Table V, rows "Ref. [24]"
ER_G = [np.array([[3.07, -3.14, -3.40], [-3.14, 8.16, 5.76], [-3.40, 5.76, 5.79]]),
        np.array([[1.95, -2.21, -3.58], [-2.21, 4.23, 4.99], [-3.58, 4.99, 7.89]])]
PAULI = [2 * s for s in (np.array([[0, 0.5], [0.5, 0]]), np.array([[0, 0.5j], [-0.5j, 0]]),
                         np.diag([-0.5, 0.5]))]                # states m_S = -1/2, +1/2


@pytest.mark.parametrize("seed", range(4))
def test_er_cyclicity_against_the_direction_of_the_field(seed):
    """M. Raha et al., arXiv:1907.09992, Supplement 2: light of one linear polarisation couples by
    a0 + i a.sigma, here a turn R of the spin by -2 atan(|a|/a0) about a. With the spin axes
    w = g^T B / |g^T B| the cyclicity is then 2 / (1 - w_u . R w_l)."""
    g_l, g_u = ER_G
    # the principal values that the paper quotes (p. 3 of its supplement)
    for g, quoted in ((g_l, (0.56, 1.80, 14.65)), (g_u, (0.25, 0.85, 12.97))):
        assert np.linalg.eigvalsh(g) == pytest.approx(quoted, abs=0.025)
    rng = np.random.default_rng(seed)
    q = rng.normal(size=4)
    dipole = q[0] * np.eye(2) + 1j * sum(a * s for a, s in zip(q[1:], PAULI))
    ed = np.zeros((3, 2, 2), complex)
    ed[2] = dipole * 1e-11
    lower, upper = (SpinHamiltonian.from_tensors(0, g=g) for g in ER_G)
    lines = HyperfineLines.from_tensors(lower, upper, ed=ed)
    turn = rotation_matrix(q[1:], -2 * np.arctan2(np.linalg.norm(q[1:]), q[0]))

    for n in rng.normal(size=(20, 3)):
        w_l, w_u = (g.T @ n / np.linalg.norm(g.T @ n) for g in ER_G)
        at = lines.at(0.01 * n / np.linalg.norm(n))
        assert at.cyclicity(0, 0, "pi") == pytest.approx(2 / (1 - w_u @ turn @ w_l), rel=1e-7)
        assert at.cyclicity(0, 0, "pi") == pytest.approx(at.cyclicity(1, 1, "pi"), rel=1e-7)

    # For a real field direction, one linear polarisation and det g_u det g_l > 0: g_u^T n =
    # c R g_l^T n has a solution with c > 0, a
    # direction with no spin flip at all. The paper says that for
    # these tensors the flip amplitude cannot be made zero in general.
    values, vectors = np.linalg.eig(np.linalg.solve(g_u.T, turn @ g_l.T))
    positive = [i for i, v in enumerate(values) if abs(v.imag) < 1e-12 and v.real > 0]
    assert positive
    n = vectors[:, positive[0]].real
    assert lines.at(0.01 * n / np.linalg.norm(n)).cyclicity(0, 0, "pi") > 1e10


# ---------------------------------------------------------------- sum rules

@pytest.fixture(scope="module")
def low_symmetry():
    params = {**free_ion("Yb3+"), **general_field()}
    names = intensity_basis("C1")
    rng = np.random.default_rng(3)
    A = expand_intensity({n: 1e-11 * rng.normal() for n in names}, "C1")
    return params, A, Hamiltonian(Ion("Yb3+"), "C1").solve(params)


@pytest.mark.parametrize("isotope", ["171Yb", "173Yb"])
def test_sum_rules(low_symmetry, isotope):
    params, A, scheme = low_symmetry
    lines = HyperfineLines(scheme, isotope, 0, 4, A=A)
    electronic = HyperfineLines(scheme, None, 0, 4, A=A)
    exact = Transitions(scheme, A=A)
    n_i = {"171Yb": 2, "173Yb": 6}[isotope]                            # 2 I + 1
    B = np.array([0.2, -0.1, 0.3])
    k = np.array([1.0, 2.0, -1.0])
    for pol, wave in (("isotropic", None), (np.cross(k, [0, 0, 1]), k), ("+", k)):
        total = lines.at(B).strength(pol, wave).sum()
        assert total == pytest.approx(n_i * electronic.at(B).strength(pol, wave).sum(), rel=1e-6)
        # against all states of the ion in the field: states 8 and 9 are Y1
        full = exact.zeeman(B).intensity(pol, wave)[8:10, 0:2].sum()
        assert total == pytest.approx(n_i * full, rel=1e-4)
    at = lines.at(B)
    for table in (at.branching(), at.branching(pol="+", k=k, n=1.8)):
        assert table.sum(axis=1) == pytest.approx(np.ones(2 * n_i))
    # rates against those of the crystal-field doublets
    cf = exact.rates(n=1.8)[8:10, 0:2].sum(axis=1).mean()
    rows = lines.at().rates(n=1.8).sum(axis=1)
    assert rows.mean() == pytest.approx(cf, rel=1e-6)
    assert rows == pytest.approx(cf * np.ones(2 * n_i), rel=1e-3)     # first-order mixing


def turned_intensity(A, R):
    """A^lambda_tp of the crystal turned by R: each (lambda, t) turns as a spherical tensor of
    rank t."""
    out = {}
    for lam, t in sorted({(int(name[1]), int(name[2])) for name in A}):
        full = np.array([A.get(f"A{lam}{t}{abs(p)}", 0) + 1j * A.get(f"A{lam}{t}{abs(p)}i", 0)
                         for p in range(-t, t + 1)])
        for p in range(1, t + 1):
            full[t - p] = (-1) ** (t + p + 1) * np.conj(full[t + p])
        full = wigner_d_rotation(t, R) @ full
        for p in range(t + 1):
            for part, suffix in ((full[t + p].real, ""), (full[t + p].imag, "i")):
                if abs(part) > 1e-25:
                    out[f"A{lam}{t}{p}{suffix}"] = float(part)
    return out


def test_turning_everything_together(low_symmetry):
    params, A, scheme = low_symmetry
    R = rotation_matrix((1.0, -0.4, 0.7), 1.1)
    field = {name: value for name, value in params.items() if name.startswith("B")}
    turned = Hamiltonian(Ion("Yb3+"), "C1").solve({**free_ion("Yb3+"), **rotate(field, R)})
    B, k = np.array([0.2, -0.1, 0.3]), np.array([1.0, 2.0, -1.0])
    E = np.cross(k, [0.0, 0.0, 1.0])
    one = HyperfineLines(scheme, "173Yb", 0, 4, A=A).at(B)
    two = HyperfineLines(turned, "173Yb", 0, 4, A=turned_intensity(A, R)).at(R @ B)
    assert two.frequency == pytest.approx(one.frequency, abs=1e-8)
    want = one.strength(E, k)
    assert two.strength(R @ E, R @ k) == pytest.approx(want, abs=1e-8 * want.max())


def test_time_reversal(low_symmetry):
    """H(-B) = Theta H(B) Theta^-1, D is even and mu odd under Theta: the line of the same energy
    at -B has strength(E, k, -B) = strength(E*, -k, B). For linear light -B is as good as -k and
    not the same as +B: electric and magnetic dipole interfere."""
    _, A, scheme = low_symmetry
    lines = HyperfineLines(scheme, "171Yb", 0, 4, A=A)
    B, k = np.array([0.2, -0.1, 0.3]), np.array([1.0, 2.0, -1.0])
    plus, minus = lines.at(B), lines.at(-B)
    assert minus.frequency == pytest.approx(plus.frequency, abs=1e-9)
    linear = np.cross(k, [0.0, 0.0, 1.0])
    circular = linear / np.linalg.norm(linear) + 1j * np.cross(k, linear) / np.linalg.norm(
        np.cross(k, linear))
    for E in (linear, circular):
        want = plus.strength(np.conj(E), -k, n=1.8)
        assert minus.strength(E, k, n=1.8) == pytest.approx(want, abs=1e-8 * want.max())
    assert minus.strength() == pytest.approx(plus.strength(), abs=1e-8 * plus.strength().max())
    change = np.abs(minus.strength(linear, k) - plus.strength(linear, k))
    assert change.max() > 0.01 * plus.strength(linear, k).max()


# ---------------------------------------------------------------- independent diagonalisations

def test_methods_against_explicit_matrices():
    """A table rebuilt from the full product space of Yb3+ (14 x 2 states) with kron and eigh.

    "full" is that calculation. The model spaces of the default method (all of 2F7/2 and of 2F5/2)
    agree with it; a space of the ground doublet and of the Y1 doublet alone does not.
    """
    scheme = yb_scheme()
    A = random_intensity("-42m", 5)
    B = np.array([0.9, 0.6, 1.2])
    y1 = 4
    system = hyperfine_levels(scheme, "171Yb", method="full").system
    light = Transitions(scheme, A=A, group="-42m")
    lower, upper = slice(0, 4), slice(16, 20)              # 8 x 2 states of 2F7/2 below Y1

    def table(vectors, matrix):
        return np.abs(vectors[:, upper].conj().T @ np.kron(matrix, np.eye(2))
                      @ vectors[:, lower]) ** 2

    energies, vectors = np.linalg.eigh(system.hamiltonian(B))
    ed, md = table(vectors, light.ed[2]), table(vectors, light.md[1])
    zero = (scheme.energies[y1] - scheme.energies[0]) * 29.9792458            # GHz
    want = energies[upper][:, None] - energies[lower][None, :] - zero
    for method, close in (("full", 1e-9), ("second-order", 1e-6)):
        lines = HyperfineLines(scheme, "171Yb", 0, y1, A=A, group="-42m", method=method).at(B)
        assert np.abs(lines.ed[2]) ** 2 == pytest.approx(ed, abs=close * ed.max())
        assert np.abs(lines.md[1]) ** 2 == pytest.approx(md, abs=close * md.max())
        assert lines.frequency == pytest.approx(want, abs=1e-5)                  # 10 kHz
    # the states of each group alone, without the levels that the field mixes into them
    states = [np.linalg.eigh(hyperfine_levels(scheme, "171Yb", [level]).system.hamiltonian(B))[1]
              for level in (0, y1)]
    bare = np.abs(states[1].conj().T @ np.kron(light.ed[2][8:10, 0:2], np.eye(2)) @ states[0]) ** 2
    assert np.abs(bare - ed).max() > 1e-5 * ed.max()


def test_warning_bounds_the_measured_errors(monkeypatch, caplog):
    """151Eu with a model space that is too small on purpose, 7F0 alone, against all states of a
    truncated scheme: as long as no warning came, every line above 1e-3 of the strongest is right
    to 1 %; at 7 T, where they are off by several per cent, it has come."""
    scheme = Hamiltonian(Ion("Eu3+"), "C1", truncate=22000).solve(
        {**free_ion("Eu3+"), **general_field(2)})
    upper = int(scheme.multiplet("5D0").indices[0])
    A = random_intensity("C1", 3)
    monkeypatch.setattr(hyperfine_lines, "_GAP", 1.0)
    new, full = (HyperfineLines(scheme, "151Eu", 0, upper, A=A, method=method)
                 for method in ("second-order", "full"))
    with caplog.at_level(logging.WARNING):
        for size in (0.2, 0.5, 2.0, 7.0):
            B = size * np.array([0.6, 0.3, 0.74])
            x, y = new.at(B).strength("pi"), full.at(B).strength("pi")
            error = np.abs(x / y - 1)[y > 1e-3 * y.max()].max()
            assert outside_warnings(caplog) or error < 1e-2
        assert error > 1e-2 and outside_warnings(caplog)


# ---------------------------------------------------------------- degenerate levels

def stirred(scheme, seed=0):
    """The same scheme with another basis inside every degenerate crystal-field level."""
    rng = np.random.default_rng(seed)
    vectors, start = scheme.vectors.astype(complex), 0
    for size in scheme.degeneracy:
        u = np.linalg.qr(rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size)))[0]
        vectors[:, start:start + size] = vectors[:, start:start + size] @ u
        start += size
    return replace(scheme, vectors=vectors)


@pytest.mark.parametrize("isotope, method", [(None, "second-order"), ("173Yb", "second-order"),
                                             ("171Yb", "full")])
def test_no_number_depends_on_the_eigenvectors(isotope, method):
    """At B = 0 the levels are degenerate: any mixture inside them gives the same numbers. 173Yb
    also has levels 11 kHz apart, which rounding mixes by about 1e-7."""
    scheme = yb_scheme()
    A = random_intensity("-42m")
    one, two = (HyperfineLines(s, isotope, 0, 4, A=A, method=method).at()
                for s in (scheme, stirred(scheme)))
    for get in (lambda at: at.strength("pi"), lambda at: at.strength("+", (1, 0, 1)),
                lambda at: at.rates(), lambda at: at.branching(pol="sigma")):
        want = get(one)
        assert get(two) == pytest.approx(want, abs=1e-6 * want.max())
    assert two.frequency == pytest.approx(one.frequency, abs=1e-5)


def test_degenerate_doublet_without_a_nucleus():
    """Even isotope at B = 0: one level below, one above, each pair of states with a quarter."""
    scheme = yb_scheme()
    at = HyperfineLines(scheme, None, 0, 4, A=random_intensity("-42m")).at()
    table = at.strength()
    assert table == pytest.approx(table[0, 0] * np.ones((2, 2)), rel=1e-9)
    assert at.cyclicity(0, 0) == float("inf")              # one lower level: nowhere else to go
    with pytest.raises(ValueError, match="one degenerate level"):
        at.lambda_ratio(0, 0, 1)


def test_cyclicity_is_the_number_of_cycles():
    lines = HyperfineLines(yb_scheme(), "171Yb", 0, 4, A=random_intensity("-42m"))
    at = lines.at((0.3, 0.0, 0.4))
    row = at.branching(1)
    for lower in range(4):
        assert at.cyclicity(1, lower) == pytest.approx(1 / (1 - row[lower]), rel=1e-9)


# ---------------------------------------------------------------- the model space and its warning

# Er3+ in CaF2, C3v centre: M. D. Moull et al., arXiv:2409.15622v2, Tables 3 and 5, as
# docs/listings/lines.py
ER_FREE = {"F2": 96493, "F4": 68015, "F6": 53967, "zeta": 2362, "alpha": 17.8, "beta": -582,
           "gamma": 1800, "T2": 400, "T3": 43, "T4": 73, "T6": -271, "T7": 308, "T8": 299,
           "M0_cw": 3.86, "M2_cw": 0.558 * 3.86, "M4_cw": 0.377 * 3.86,
           "P2_cw": 594, "P4_cw": 0.75 * 594, "P6_cw": 0.5 * 594}
ER_FIELD = {"B20": 1268, "B40": 1760, "B43": 1233, "B60": 792, "B63": -658, "B66": 418}
ER_A = {name: 1e-12 * value for name, value in
        {"A210": 486, "A230": 110, "A430": -189, "A450": -133, "A650": 74, "A670": -197}.items()}


@pytest.fixture(scope="module")
def er_caf2():
    scheme = Hamiltonian(Ion("Er3+"), "C3v").solve({**ER_FREE, **ER_FIELD})
    return scheme, int(scheme.multiplet("4I13/2").indices[0])


def against_full(er_caf2, isotope, fields, pol, k=None, n=1.0):
    """For each field the largest relative error of a line above 1e-3 of the strongest one, and
    the largest error of a line position (GHz), both against all states of the ion."""
    scheme, upper = er_caf2
    new, full = (HyperfineLines(scheme, isotope, 0, upper, A=ER_A, group="31m", method=method)
                 for method in ("second-order", "full"))
    for B in fields:
        a, b = new.at(B), full.at(B)
        x, y = a.strength(pol, k, n), b.strength(pol, k, n)
        big = y > 1e-3 * y.max()
        yield np.abs(x / y - 1)[big].max(), np.abs(a.frequency - b.frequency).max()


def test_model_space_of_the_even_isotope(er_caf2):
    fields = [size * np.array([1.0, 0.0, 1.0]) / np.sqrt(2) for size in (0.5, 2.0, 7.0)]
    for error, shift in against_full(er_caf2, None, fields, "sigma"):
        assert error < 1e-4 and shift < 1e-3                    # 1 MHz


@pytest.mark.slow
def test_weak_lines_of_167er(er_caf2):
    """Lines forbidden for the nuclear spin need the mixing inside 4I15/2 to all orders: with a
    model space of the ground doublet alone they were wrong by 8 % at 1 T and 96 % at 2 T."""
    fields = [size * np.array([0.6, 0.3, 0.74]) for size in (1.0, 2.0)]
    for error, shift in against_full(er_caf2, "167Er", fields, (1, 1j, 0), (0, 0, 1), 1.43):
        assert error < 1e-4 and shift < 1e-3


def outside_warnings(caplog):
    return [r for r in caplog.records if "outside the model space" in r.message]


def test_warning_comes_again_when_it_is_much_worse(monkeypatch, caplog):
    monkeypatch.setattr(hyperfine_lines, "_OUTSIDE", 1e-12)
    lines = HyperfineLines(yb_scheme(), None, 0, 4, A=random_intensity("-42m"))
    with caplog.at_level(logging.WARNING):
        for size in (1.0, 1.01, 7.0, 7.01):
            lines.at((size, 0.0, size))
    assert len(outside_warnings(caplog)) == 2


# ---------------------------------------------------------------- what a user can get wrong

def test_electric_dipole_is_judged_in_its_own_units():
    """ED is of the order of 1e-11 cm and MD of 1 mu_B: neither may hide an error of the other."""
    lower, upper = (SpinHamiltonian.from_tensors(0, g=g, signs_known=True) for g in ER_G)
    none, one = np.zeros((2, 2)), np.eye(2)
    ed = 1e-11 * np.array([one + 1j * PAULI[0], none, 1j * PAULI[2]])
    md = np.array([PAULI[1], none, 1j * one + PAULI[2]])
    HyperfineLines.from_tensors(lower, upper, ed=ed, md=md)
    HyperfineLines.from_tensors(lower, upper, ed=ed, md=1e-20j * np.array([one, one, one]))
    for bad_ed, bad_md in ((1j * ed, md), (ed, 1j * md),
                           (ed + 1e-12j * np.array([none, none, one]), md)):
        with pytest.raises(ValueError, match="time reversal"):
            HyperfineLines.from_tensors(lower, upper, ed=bad_ed, md=bad_md)


def test_unknown_signs_are_said_once(monkeypatch, caplog):
    lower, upper = (SpinHamiltonian.from_tensors(0, g=g) for g in ND_G)
    ed = np.zeros((3, 2, 2))
    ed[2] = np.eye(2)
    with caplog.at_level(logging.WARNING):
        lines = HyperfineLines.from_tensors(lower, upper, ed=ed)
        lines.at((0, 0, 0.1))
        lines.at((0, 0, 0.2))
    assert [("signs of these tensors" in r.message) for r in caplog.records] == [True]
    caplog.clear()
    HyperfineLines.from_tensors(*(replace(h, signs_known=True) for h in (lower, upper)), ed=ed)
    assert not caplog.records
    # singlets with a dipole: branching() and its sign solutions are not computed per field
    monkeypatch.setattr(hyperfine_lines, "branching", None)
    singlet = SpinHamiltonian.from_tensors(0.5, g_n=1.0)
    HyperfineLines.from_tensors(singlet, singlet, ed=np.ones(3)).at((0, 0, 1))


def test_centre_index_and_an_upper_state_without_decay():
    lower, upper = (SpinHamiltonian.from_tensors(0, g=g, signs_known=True) for g in ER_G)
    ed = np.array([np.eye(2)] * 3) * 1e-11
    with pytest.raises(ValueError, match="positive number"):
        HyperfineLines.from_tensors(lower, upper, ed=ed, centre=0.0)
    with pytest.raises(ValueError, match="below a hyperfine splitting"):
        HyperfineLines.from_tensors(lower, upper, ed=ed, centre=1e-3).at((0.1, 0.2, 0.3)).rates()
    at = HyperfineLines.from_tensors(lower, upper, ed=ed, centre=6500.0).at((0.1, 0.2, 0.3))
    for n in (np.nan, 0.0, -1.0):
        for call in (lambda: at.strength("pi", n=n), lambda: at.rates(n=n)):
            with pytest.raises(ValueError, match="refractive index"):
                call()
    dark = np.zeros((3, 2, 1))
    dark[2, 0] = 1e-11
    doublet = SpinHamiltonian.from_tensors(0, g=np.diag([1.0, 1.0, 2.0]))
    lines = HyperfineLines.from_tensors(SpinHamiltonian.from_tensors(0), doublet, ed=dark)
    assert len(lines.at((0, 0, 0.1)).table("pi").splitlines()) == 2


# ---------------------------------------------------------------- input and text

def test_magnetic_dipole_only_says_so_once(caplog):
    with caplog.at_level(logging.WARNING):
        lines = HyperfineLines(yb_scheme(), "171Yb", 0, 4)
        for b in (0.1, 0.2, 0.3):
            lines.at((0, 0, b))
    assert [r.message for r in caplog.records if "electric-dipole" in r.message] == [
        "no intensity parameters A: the electric-dipole part of every line is missing, and it is "
        "often the larger one"]
    assert np.all(lines.at((0, 0, 0.1)).ed == 0)


def test_refusals_and_text():
    scheme = yb_scheme()
    with pytest.raises(ValueError, match="must all lie above"):
        HyperfineLines(scheme, "171Yb", 4, 0, A={"A232i": 1e-11})
    with pytest.raises(ValueError, match="method"):
        HyperfineLines(scheme, "171Yb", 0, 4, method="truncated")
    lower, upper = (SpinHamiltonian.from_tensors(0, g=g) for g in ND_G)
    with pytest.raises(ValueError, match="give ed or md"):
        HyperfineLines.from_tensors(lower, upper)
    with pytest.raises(ValueError, match="shape"):
        HyperfineLines.from_tensors(lower, upper, ed=np.ones(3))
    with pytest.raises(ValueError, match="spins"):
        HyperfineLines.from_tensors(lower, SpinHamiltonian.from_tensors(0.5, g=ND_G[1]), ed=1)
    # any one matrix is allowed with a suitable phase of the two doublets; a mixture is not
    none, mixed = np.zeros((2, 2)), np.eye(2) + PAULI[0]
    for x, z in ((PAULI[0], np.eye(2)), (none, mixed), (none, np.diag([1, 0]))):
        with pytest.raises(ValueError, match="time reversal"):
            HyperfineLines.from_tensors(lower, upper, ed=[x, none, z])
    with pytest.raises(ValueError, match="time reversal"):            # ED and MD share the phase
        HyperfineLines.from_tensors(lower, upper, ed=[none, none, np.eye(2)],
                                    md=[none, none, np.eye(2)])
    good_ed = np.exp(0.7j) * np.array([1j * PAULI[0], none, np.eye(2) + 1j * PAULI[2]])
    good_md = np.exp(0.7j) * np.array([PAULI[1], none, 1j * np.eye(2) + PAULI[2]])
    HyperfineLines.from_tensors(lower, upper, ed=good_ed, md=good_md)
    lines = HyperfineLines(scheme, "171Yb", 0, 4, A=random_intensity("-42m"))
    assert repr(lines) == ("HyperfineLines(171Yb, crystal-field levels [0] -> [4], second-order, "
                           f"16 x 12 states, centre {lines.centre:.2f} cm^-1)")
    at = lines.at()
    assert repr(at).startswith("LinesAtField(B = [0. 0. 0.] T: 4 lower and 4 upper states")
    text = at.table("pi", "sigma").splitlines()
    assert text[0].split() == ["lower", "upper", "GHz", "pi", "sigma", "branching"]
    assert len(text) == 15


def test_levels_outside_the_model_space_are_told(caplog):
    """The rule of hyperfine_levels holds for lines too: in a high field the levels outside the model
    space are named, once, where hyperfine_levels names them for the levels of that space."""
    field = {"B20": -300, "B22": 120, "B40": 900, "B42": 200, "B44": -900, "B60": -300, "B62": 100,
             "B64": 150, "B66": 80}
    scheme = Hamiltonian(Ion("Tm3+"), "C2v").solve({**free_ion("Tm3+"), **field})
    upper = int(scheme.multiplets()[4].indices[0])
    ground = int(scheme.multiplets()[0].indices[0])
    lines, full = (HyperfineLines(scheme, "169Tm", ground, upper, method=m)
                   for m in ("second-order", "full"))
    high = np.array([6.0, 7.5, 11.4])

    def said(call):
        caplog.clear()
        with caplog.at_level(logging.WARNING, "starkfield"):
            out = call()
        return out, [r.getMessage() for r in caplog.records if "second order" in r.getMessage()]

    space = hyperfine_lines._model_space(scheme, [upper])
    _, levels = said(lambda: hyperfine_levels(scheme, "169Tm", space, high))
    assert not said(lambda: lines.at(high / 10))[1]
    at, told = said(lambda: lines.at(high))
    assert len(levels) == len(told) == 1
    assert told[0].split(": second order")[0] == levels[0].split(": second order")[0]
    assert "method='full'" in told[0] and "add level" not in told[0]
    assert not said(lambda: lines.at(high))[1]
    error = np.abs(at.frequency - full.at(high).frequency).max()
    assert 1e-3 < error < 0.057                       # GHz: true 3 MHz, estimated 57 MHz
