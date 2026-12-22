"""Spin-dependent operators and user operators in the Hamiltonian."""
import numpy as np
import pytest

from starkfield import Hamiltonian, Ion, PointGroup
from starkfield.spin_dependent import spin_dependent_operators

FIELD = {"zeta": 2900.0, "B20": 200.0, "B40": -150.0, "B44": -800.0, "B60": 30.0, "B64": 90.0}


def dense(m):
    return m.toarray() if hasattr(m, "toarray") else np.asarray(m)


# ---------------------------------------------------------------- the operators

@pytest.mark.parametrize("name", ["Ce3+", "Pr3+", "Yb3+", "Ti3+"])
def test_rank_zero_is_spin_orbit(name):
    """sum_i s_i.l_i = -sqrt(s(s+1)(2s+1) l(l+1)(2l+1) / 3) sum_i w^(11)0: both sides have the
    same one-electron norm, Tr (l.s)^2 = s(s+1)(2s+1) l(l+1)(2l+1) / 3."""
    ion = Ion(name)
    w = dense(ion.W(1, 1, 0, 0))
    l = ion.l
    factor = -np.sqrt(1.5 * l * (l + 1) * (2 * l + 1) / 3)
    assert factor * w == pytest.approx(dense(ion.operator("zeta")), abs=1e-10)
    only, = spin_dependent_operators(ion, "Oh", ranks=(0,)).values()
    zeta = dense(ion.operator("zeta"))
    ratio = np.vdot(zeta, dense(only)) / np.vdot(zeta, zeta)
    assert dense(only) == pytest.approx(ratio * zeta, abs=1e-10)


@pytest.mark.parametrize("name", ["Ti3+", "Ce3+"])
def test_factor_to_unit_tensors(name):
    """w^(1 kappa)K_Q of one electron has Frobenius norm 1, and W = N w (even K) or i N w (odd K)
    with the N that the docstring lists: a published b_K(1 kappa) enters as b / N."""
    ion = Ion(name)
    listed = {2: {2: 0.7559, 4: 0.5634}, 3: {2: 0.8641, 4: 0.5318, 6: 0.5010}}[ion.l]
    for text in (f"{n:.4f}" for n in listed.values()):
        assert text in spin_dependent_operators.__doc__
    listed[1] = listed[3] = listed[2]
    for rank, factor in listed.items():
        for key, w in spin_dependent_operators(ion, "C1", ranks=(rank,)).items():
            kappa, q = int(key[1]), int(key[4])
            unit, partner = (dense(ion.W(1, kappa, rank, s * q)) for s in (1, -1))
            assert np.linalg.norm(unit) == pytest.approx(1)
            if q == 0:
                expected = unit
            else:
                sign = -1 if key.endswith("i") else 1
                expected = (1j if key.endswith("i") else 1) * (unit + sign * (-1) ** q * partner)
            assert dense(w) == pytest.approx((1j if rank % 2 else 1) * factor * expected, abs=1e-4)


def test_docstring_statements():
    """K = 0 is W10_0; the odd ranks vanish inside one J multiplet."""
    assert list(spin_dependent_operators(Ion("Pr3+"), "D2d", ranks=(0,))) == ["W10_0"]
    odd = spin_dependent_operators(Ion("Er3+", basis="multiplet"), "C1", ranks=(1, 3, 5, 7))
    assert len(odd) > 20 and max(abs(w).max() for w in odd.values()) < 1e-12
    assert "W10_0" in spin_dependent_operators.__doc__
    assert "W11_0" not in spin_dependent_operators.__doc__


def test_d2d_names_and_norm():
    """The eight D2d operators, each with the Frobenius norm of the ordinary one of that K, Q."""
    for ion in (Ion("Ce3+"), Ion("Pr3+")):
        h = Hamiltonian(ion, "D2d")
        operators = spin_dependent_operators(ion, "D2d")
        assert list(operators) == ["W12_0", "W32_0", "W34_0", "W34_4", "W54_0", "W54_4",
                                   "W56_0", "W56_4"]
        for name, w in operators.items():
            c = h.operator("B" + name[2] + name[4])
            assert np.linalg.norm(dense(w)) == pytest.approx(np.linalg.norm(dense(c)))


@pytest.mark.parametrize("group", ["C1", "Ci", "Cs", "S4", "C4h", "D2d", "D3", "C3v", "D3h", "D6h",
                                   "Th", "Td", "Oh"])
def test_operators_span_all_invariant_one_electron_operators(group):
    """Together with C^K, K = 0 ... 6, all ranks give a basis of the invariant, Hermitian, time-even
    matrices of one f electron. Their number comes from averages of random matrices."""
    ion, group = Ion("Ce3+"), PointGroup(group)
    flat = lambda ms: np.array([np.r_[dense(m).real.ravel(), dense(m).imag.ravel()] for m in ms])
    generic = flat(group.invariant_matrices(ion, count=120))
    h = Hamiltonian(ion, group)
    ordinary = [np.eye(14)] + [h.operator(n) for n in group.free_parameters(6)]
    spin = list(spin_dependent_operators(ion, group, ranks=range(8)).values())
    ours = flat(ordinary + spin)
    rank = np.linalg.matrix_rank
    assert rank(ours, 1e-8) == len(ours) == rank(generic, 1e-8)
    assert rank(np.vstack([ours, generic]), 1e-8) == len(ours)


@pytest.mark.parametrize("group, count", [("D2d", 8), ("Oh", 3), ("C1", 41)])
def test_count(group, count):
    """Invariants of rank K times the allowed kappa: K = 2, 4 twice, K = 6 once for f electrons."""
    characters = lambda k, g: np.sin((k + 0.5) * g) / np.sin(g / 2) if g > 1e-9 else 2 * k + 1
    ops = PointGroup(group).operations
    angles = [np.arccos(np.clip((np.trace(g * np.linalg.det(g)) - 1) / 2, -1, 1)) for g in ops]
    expected = sum(n * round(np.mean([characters(k, a) for a in angles]))
                   for k, n in ((2, 2), (4, 2), (6, 1)))
    assert expected == count == len(spin_dependent_operators(Ion("Ce3+"), group))


def test_group_and_rank_arguments():
    """Only no group at all means C1; whole numbers may be floats."""
    ion = Ion("Ce3+")
    with pytest.raises(ValueError, match="group"):
        spin_dependent_operators(ion, "")
    assert len(spin_dependent_operators(ion)) == 41
    assert list(spin_dependent_operators(ion, "D2d", ranks=[2.0, np.float64(4)])) == list(
        spin_dependent_operators(ion, "D2d", ranks=(2, 4)))
    for rank in (-1, 2.5, np.nan, np.inf):
        with pytest.raises(ValueError, match="ranks"):
            spin_dependent_operators(ion, "D2d", ranks=[rank])


def test_one_multiplet_is_proportional_to_the_ordinary_field():
    """Wigner-Eckart: inside one J level every rank-K tensor is proportional to C^K."""
    ion = Ion("Er3+", basis="multiplet")
    c = dense(Hamiltonian(ion, "D2d").operator("B44"))
    for name in ("W34_4", "W54_4"):
        w = dense(spin_dependent_operators(ion, "D2d")[name])
        assert w == pytest.approx(np.vdot(c, w) / np.vdot(c, c) * c, abs=1e-12)


# ---------------------------------------------------------------- in the Hamiltonian

@pytest.fixture(scope="module")
def ytterbium():
    ion = Ion("Yb3+")
    operators = spin_dependent_operators(ion, "D2d")
    values = dict(zip(operators, np.random.default_rng(1).uniform(-90, 90, len(operators))))
    return Hamiltonian(ion, "D2d", extra=operators), FIELD | values, operators


def test_blocks_agree_with_the_dense_matrix(ytterbium):
    h, params, operators = ytterbium
    full = Hamiltonian(h.ion, "D2d").matrix(FIELD)
    full = full + sum(params[n] * dense(w) for n, w in operators.items())
    e = np.linalg.eigvalsh(full)
    assert e[::2] == pytest.approx(e[1::2], abs=1e-8)                   # Kramers
    assert h.solve(params).states == pytest.approx(e, abs=1e-8)
    assert h.matrix(params) == pytest.approx(full, abs=1e-10)
    in_field = np.linalg.eigvalsh(h.matrix(params, B=(0.3, 0.1, 2.0)))
    assert h.energies(params, B=(0.3, 0.1, 2.0)) == pytest.approx(in_field, abs=1e-8)


def test_jacobian_blocks_and_batches(ytterbium):
    h, params, operators = ytterbium
    names = ["B44", "W34_4", "W12_0"]
    j = h.jacobian(params, names)
    for i, name in enumerate(names):
        up, down = (h.energies(params | {name: params[name] + s}) for s in (0.01, -0.01))
        assert j[:, i] == pytest.approx((up - down) / 0.02, abs=1e-5)
    fixed = {n: v for n, v in params.items() if n not in names}
    levels = h.evaluate_many([[params[n] for n in names]], names, fixed)[0]
    assert levels == pytest.approx(h.energies(params), abs=1e-8)


def test_extra_operators_are_checked():
    ion = Ion("Pr3+", basis="multiplet")
    jz, jx = (dense(ion.operator(n)) for n in ("Jz", "Jx"))
    make = lambda m, group="D4", name="X": Hamiltonian(ion, group, extra={name: m})
    make(jz @ jz)
    for matrix, message in [(jz @ jz @ jx @ jx, "Hermitian"), (jz, "time-even"),
                            (jx @ jx, "invariant under D4"), (np.eye(3), "shape"),
                            (np.full((9, 9), np.nan), "finite")]:
        with pytest.raises(ValueError, match=message):
            make(matrix)
    make(jx @ jx, "D2")
    make(jx @ jx, None)
    for name in ("B20", "zeta", "_Lz"):
        with pytest.raises(ValueError, match="name"):
            make(jz @ jz, name=name)
    with pytest.raises(ValueError, match="unknown"):
        Hamiltonian(ion, "D4").solve({"X": 1.0})


def test_truncation_estimate_covers_extra_operators():
    ion = Ion("Er3+")
    extra = {n: w for n, w in spin_dependent_operators(ion, "D2d").items() if n[2] == "4"}
    from starkfield import free_ion
    p = free_ion("Er3+") | {"B20": -200.0, "B44": 900.0, "W34_4": 120.0, "W54_0": 80.0}
    full = Hamiltonian(ion, "D2d", extra=extra).solve(p)
    cut = Hamiltonian(ion, "D2d", extra=extra, truncate=25000.0).solve(p)
    error = cut.energies[:8] - full.energies[:8]
    assert np.all(error > 0) and cut.truncation_error[:8] == pytest.approx(error, rel=0.15)
