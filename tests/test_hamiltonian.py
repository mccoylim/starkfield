"""Hamiltonian: blocks against dense diagonalisation, other codes, derivatives, truncation."""
from functools import lru_cache
from itertools import islice, permutations

import numpy as np
import pytest

from starkfield import CrystalField, Hamiltonian, Ion, PointGroup, free_ion
from starkfield.constants import G_S, MEV, MU_B, MU_B_SI, N_A
from starkfield.field import convert
from starkfield.freeion import crystal_field
from starkfield.magnetism import magnetization, susceptibility
from starkfield.symmetry import HERMANN_MAUGUIN

ERROR_STATE = np.geterr()


def literature(name, source):
    return {**free_ion(name, source), **crystal_field(name, source)}


def crosswhite(params):
    """The same numbers applied to the Crosswhite operators, which are those of dieke."""
    return {name + "_cw" if name in ("M0", "M2", "M4", "P2", "P4", "P6") else name: value
            for name, value in params.items()}


def random_field(group, seed=0, scale=300.0, l=3):
    rng = np.random.default_rng(seed)
    return {n: scale * rng.standard_normal()
            for n in PointGroup(group).free_parameters(2 * l)}


def dense_levels(h, params, B=None):
    """All states by diagonalising the full matrix, with no blocks at all."""
    return np.linalg.eigvalsh(h.matrix(params, B))


# ---------------------------------------------------------------- reference numbers

@pytest.mark.parametrize("name, reference", [
    ("Er3+", [0, 5.8, 6.7, 45.6, 250.0, 287.3, 319.4, 339.2, 6546.0]),
    ("Yb3+", [0, 231.3, 395.7, 491.4, 10321.2, 10439.5, 10710.5]),
])
def test_liyf4_levels_equal_dieke(name, reference):
    """Levels computed with dieke 0.5 for the LiYF4 parameters of Cheng et al. (2016),
    J. Rare Earths 34, 1048, 10.1016/S1002-0721(16)60133-3, with the ratios of p. 1049 (printed to
    0.1 cm^-1)."""
    e = Hamiltonian(Ion(name), "D2d").energies(crosswhite(literature(name, "LiYF4")))
    assert np.abs(e[:len(reference)] - e[0] - reference).max() < 0.06


@lru_cache(maxsize=None)
def dieke_ion(n):
    dieke = pytest.importorskip("dieke")
    np.seterr(**ERROR_STATE)                 # importing dieke makes numpy raise on underflow
    return dieke.RareEarthIon(n)


@pytest.mark.crosscheck
@pytest.mark.parametrize("name, source, group", [
    ("Er3+", "LaF3", "C2v"), ("Er3+", "LiYF4", "D2d"), ("Yb3+", "LiYF4", "D2d")])
def test_levels_against_dieke(name, source, group):
    """Same levels up to a common shift: for n > 7 our F^k are those of the conjugate shell. The
    digits printed in dieke's tables allow 3e-3 cm^-1 (sum of |parameter| x table error). T7 is
    left out because dieke's f^11 table has one wrong entry (see test_shell.py)."""
    params = crosswhite(literature(name, source))
    params.pop("T7", None)
    ion = Ion(name)
    theirs = dieke_ion(ion.n)
    total = 0
    for key, value in params.items():
        key = key.removesuffix("_cw")
        if key.startswith("B"):
            k, q = int(key[1]), int(key[2])
            matrix = theirs.Cmatrix(k, q)
            if q:
                matrix = matrix + (-1) ** q * theirs.Cmatrix(k, -q)
        else:
            matrix = theirs.FreeIonMatrix[key.upper()]
        total = total + value * matrix
    e = np.linalg.eigvalsh(total.toarray() if hasattr(total, "toarray") else total)
    ours = Hamiltonian(ion, group).solve(params, vectors=False).states
    assert np.abs((ours - ours.mean()) - (e - e.mean())).max() < 3e-3


# ---------------------------------------------------------------- blocks against full matrix

CASES = [
    ("Er3+", "C2v", literature("Er3+", "LaF3")),
    ("Er3+", "D2d", literature("Er3+", "LiYF4")),
    ("Yb3+", "D2d", literature("Yb3+", "LiYF4")),
    # one case per kind of block: real (Pr), Kramers-doubled (Nd C1), conjugate pairs (C4, C3)
    ("Pr3+", None, {**free_ion("Pr3+"), **random_field("C1", 1)}),
    ("Nd3+", None, {**free_ion("Nd3+"), **random_field("C1", 2)}),
    ("Ce3+", "C4", {"zeta": 650.0, **random_field("C4", 3)}),
    ("Pr3+", "C3", {**free_ion("Pr3+"), **random_field("C3", 4)}),
    ("Yb3+", "Oh", {"zeta": 2900.0, "B40": 300.0, "B60": 40.0}),
    ("Yb3+", "Cs", {"zeta": 2900.0, **random_field("Cs", 5)}),
    ("Cr3+", "D3", {"F2": 7e4, "F4": 5e4, "zeta": 250.0, **random_field("D3", 6, 5e3, l=2)}),
]


@pytest.mark.parametrize("name, group, params", CASES,
                         ids=[f"{c[0]}-{c[1]}" for c in CASES])
def test_blocks_equal_full_diagonalisation(name, group, params):
    h = Hamiltonian(Ion(name), group)
    matrix = h.matrix(params)
    exact = np.linalg.eigvalsh(matrix)
    scale = np.abs(exact).max()
    scheme = h.solve(params)
    assert np.abs(scheme.states - exact).max() < 1e-8 * scale
    assert np.abs(h.energies(params) - scheme.energies).max() < 1e-8 * scale
    v = scheme.vectors
    assert np.abs(v.conj().T @ v - np.eye(len(exact))).max() < 1e-9
    assert np.abs(matrix @ v - v * scheme.states).max() < 1e-9 * scale


def test_field_uses_the_full_matrix():
    h = Hamiltonian(Ion("Nd3+"), "D2d")
    params = literature("Nd3+", "LiYF4")
    for field in ([0, 0, 5.0], [1.0, -2.0, 0.5]):
        scheme = h.solve(params, B=field, k=0.95)
        matrix = h.matrix(params, B=field, k=0.95)
        assert np.abs(scheme.states - np.linalg.eigvalsh(matrix)).max() < 1e-8
        assert np.abs(matrix @ scheme.vectors - scheme.vectors * scheme.states).max() < 1e-7
        assert set(scheme.degeneracy) == {1} and set(scheme.irreps) == {None}
    csr = h.matrix(params, B=[0, 0, 1.0], csr=True)
    assert np.abs(csr.toarray() - h.matrix(params, B=[0, 0, 1.0])).max() == 0
    assert np.array_equal(h.energies(params, B=[0, 0, 0]), h.energies(params))


def test_degeneracies_and_irreps():
    scheme = Hamiltonian(Ion("Yb3+"), "Oh").solve({"zeta": 2900.0, "B40": 300.0})
    # J = 7/2 = Gamma6 + Gamma7 + Gamma8, J = 5/2 = Gamma7 + Gamma8
    assert sorted(scheme.degeneracy[:3]) == [2, 2, 4] and sorted(scheme.degeneracy[3:]) == [2, 4]
    assert sorted(x.rstrip("gu") for x in scheme.irreps) == ["E1/2", "E5/2", "E5/2", "F3/2", "F3/2"]
    c4 = Hamiltonian(Ion("Ce3+"), "C4").solve({"zeta": 650.0, "B20": 100.0, "B44": 200.0})
    assert set(c4.degeneracy) == {2} and all("+" in x for x in c4.irreps)


# ---------------------------------------------------------------- parameters

def test_parameter_forms_and_errors():
    ion = Ion("Yb3+")
    h = Hamiltonian(ion, "Oh")
    tie = np.sqrt(5 / 14)
    base = {"zeta": 2900.0, "B40": 300.0}
    e = h.energies(base)
    assert np.allclose(h.energies({**base, "B44": 300 * tie}), e)
    assert np.allclose(h.energies({**base, "B44": round(300 * tie, 0)}), e)    # rounded print
    assert np.allclose(h.energies(CrystalField({"B40": 300.0}, group="Oh", source="x")
                                  .params | {"zeta": 2900.0}), e)
    assert np.allclose(h.energies(({"zeta": 2900.0}, CrystalField({"B40": 300.0}, group="Oh"))), e)
    with pytest.raises(ValueError, match="requires B44"):
        h.energies({**base, "B44": 100.0})
    with pytest.raises(ValueError, match="requires B44"):
        h.energies({"zeta": 2900.0, "B44": 100.0})
    with pytest.raises(ValueError, match="not allowed in Oh"):
        h.energies({**base, "B20": 10.0})
    with pytest.raises(ValueError, match="unknown"):
        h.energies({**base, "B30": 1.0})
    with pytest.raises(ValueError, match="unknown"):
        h.energies({**base, "Zeta": 1.0})
    with pytest.raises(ValueError, match="given twice"):
        h.energies((base, {"zeta": 1.0}))
    with pytest.raises(ValueError, match="tied"):
        h.jacobian(base, ["B44"])
    with pytest.raises(ValueError, match="both fixed and variable"):
        h.blocks(["B40"], fixed=base)


def test_stevens_field_in_multiplet_basis():
    """A Stevens-convention CrystalField gives the same levels as its Wybourne form."""
    ion = Ion("Er3+", basis="multiplet")
    wybourne = {"B20": 200.0, "B44": -300.0, "B60": 50.0}
    stevens = convert(wybourne, "starkfield", "stevens", ion)
    h = Hamiltonian(ion, "D2d")
    assert np.allclose(h.energies(CrystalField(stevens, convention="stevens")),
                       h.energies(wybourne))


# Er3+ 4I15/2, all 27 Stevens parameters non-zero (meV). Levels (meV) and magnetisation from
# PyCrystalField 2.3.10b, CFLevels.Bdict("Er3+", STEVENS).diagonalize(), and
# .magnetization(g_J, T, B) with g_J = 1.200463860872 (it returns g_J <J>, i.e. -M).
STEVENS = {
    "B2-2": -0.0297, "B2-1": 0.01829, "B20": 0.009045, "B21": -0.03468, "B22": 0.03921,
    "B4-4": 0.0001135, "B4-3": 0.0002315, "B4-2": -0.0004727, "B4-1": 0.0004088, "B40": -3.516e-05,
    "B41": -0.0004214, "B42": 0.0006392, "B43": -0.0004274, "B44": -0.0001161, "B6-6": 2.262e-06,
    "B6-5": -3.274e-06, "B6-4": 2.046e-06, "B6-3": 9.163e-07, "B6-2": -3.702e-06,
    "B6-1": 4.228e-06, "B60": -1.779e-06, "B61": -2.273e-06, "B62": 5.208e-06, "B63": -4.785e-06,
    "B64": 9.255e-07, "B65": 3.994e-06, "B66": -6.594e-06}
PCF_LEVELS = [0.0, 1.4444255, 3.01822588, 3.59177531, 5.07727632, 6.18798773, 7.94952404,
              11.71861973]
PCF_M = [(2.0, [2.0, -3.0, 4.0], [-1.22751719, -3.90837293, 7.18218147]),
         (20.0, [1.0, 0.0, 0.0], [0.462284, 0.28931889, -0.07049243]),
         (20.0, [0.0, 1.0, 0.0], [0.28726403, 1.13738906, -0.14978313])]
# .susceptibility(g_J, [2, 20], B, 0.003): derivative of the same -M (mu_B/T) for B along itself
PCF_CHI = [([2.0, -3.0, 4.0], [[-0.037230902, 0.0569361908, -0.0518449098],
                               [0.01693385, 0.3386530524, -0.5332675546]]),
           ([0.0, 0.0, 6.0], [[-0.0625169853, -0.0768502422, -0.0974574916],
                              [0.0124034014, 0.0775305809, -0.5093857545]])]


def test_multiplet_basis_against_pycrystalfield():
    ion = Ion("Er3+", basis="multiplet")
    params = convert({n: v * MEV for n, v in STEVENS.items()}, "stevens", "starkfield", ion)
    h = Hamiltonian(ion)
    scheme = h.solve(params)
    assert np.abs(scheme.relative / MEV - PCF_LEVELS).max() < 2e-8
    for T, field, expected in PCF_M:
        # PyCrystalField rounds mu_B and k_B at the 1e-6 level
        assert np.abs(magnetization(h, params, T, field) - expected).max() < 1e-5
    for field, expected in PCF_CHI:
        chi = susceptibility(h, params, [2.0, 20.0], B=field) / (N_A * MU_B_SI * 0.1)
        slope = -chi @ field / np.linalg.norm(field)
        assert np.abs(slope - expected).max() < 5e-6


# ---------------------------------------------------------------- derivatives

def central_difference(h, params, names, step=2e-3, B=None):
    """Central differences at ``step`` and ``step``/2, extrapolated to remove the step^2 error."""
    def slope(name, d):
        x = params.get(name, 0.0)
        return (h.energies(params | {name: x + d}, B)
                - h.energies(params | {name: x - d}, B)) / (2 * d)
    return np.array([(4 * slope(n, step / 2) - slope(n, step)) / 3 for n in names]).T


@pytest.mark.parametrize("name, group, params, names, field", [
    ("Er3+", "D2d", literature("Er3+", "LiYF4"),
     ["B20", "B40", "B44", "B64", "zeta", "F2", "M0", "E0"], None),
    ("Nd3+", None, {**free_ion("Nd3+"), **random_field("C1", 2)},
     ["B21", "B21i", "B43i", "B66", "alpha"], None),
    ("Pr3+", "C3", {**free_ion("Pr3+"), **random_field("C3", 4)}, ["B20", "B63i", "B66"], None),
    ("Yb3+", "Oh", {"zeta": 2900.0, "B40": 300.0, "B60": 40.0}, ["B40", "B60", "zeta"], None),
    ("Nd3+", "D2d", literature("Nd3+", "LiYF4"), ["B20", "B44"], [1.0, 2.0, 3.0]),
])
def test_jacobian_against_central_differences(name, group, params, names, field):
    h = Hamiltonian(Ion(name), group)
    exact = h.jacobian(params, names, B=field)
    assert exact.shape == (len(h.energies(params, field)), len(names))
    numeric = central_difference(h, params, names, B=field)
    assert np.abs(exact - numeric).max() < 1e-6 * np.abs(exact).max()


def test_jacobian_of_a_degenerate_level_is_its_barycentre():
    """A cubic Gamma8 quartet solved without symmetry: the four states move apart under B20,
    but all rows carry the derivative of their mean."""
    h = Hamiltonian(Ion("Yb3+"))
    params = {"zeta": 2900.0, "B40": 300.0, "B44": 300 * np.sqrt(5 / 14)}
    e = h.energies(params)
    d = h.jacobian(params, ["B20", "B22", "B40"])
    quartet = next(i for i in range(len(e) - 1) if e[i + 1] - e[i] < 1e-7)
    pair = [quartet, quartet + 1]
    assert np.allclose(d[pair[0]], d[pair[1]])
    numeric = central_difference(h, params, ["B20", "B22", "B40"])[pair].mean(axis=0)
    assert np.abs(d[pair[0]] - numeric).max() < 1e-6 * np.abs(d).max()


# ---------------------------------------------------------------- linear blocks and batches

def test_blocks_and_evaluate_many():
    h = Hamiltonian(Ion("Er3+"), "D2d")
    params = literature("Er3+", "LiYF4")
    names = ["B20", "B44", "zeta"]
    fixed = {n: v for n, v in params.items() if n not in names}
    blocks = h.blocks(names, fixed)
    assert [b.irrep for b in blocks] == ["E1/2", "E3/2"]
    assert all(np.isrealobj(b.constant) and np.isrealobj(b.derivatives) for b in blocks)
    assert sum(b.degeneracy * len(b.constant) // b.repeat for b in blocks) == 364
    x = np.array([params[n] for n in names])
    X = np.array([x, x + [30.0, -20.0, 5.0], x * 0.9])
    from_blocks = np.sort(np.concatenate(
        [np.linalg.eigvalsh(b.matrix(x))[::b.repeat] for b in blocks]))
    many = h.evaluate_many(X, names, fixed)
    assert np.abs(from_blocks - h.energies(params)).max() < 1e-8
    for row, values in zip(many, X):
        assert np.abs(row - h.energies(fixed | dict(zip(names, values)))).max() < 1e-8


def test_blocks_of_kramers_doubled_and_tied_blocks():
    h = Hamiltonian(Ion("Yb3+"), "Oh")
    (first, *_) = blocks = h.blocks(["B40"], {"zeta": 2900.0})
    levels = np.sort(np.concatenate(
        [np.linalg.eigvalsh(b.matrix([250.0]))[::b.repeat] for b in blocks]))
    assert np.abs(levels - h.energies({"zeta": 2900.0, "B40": 250.0})).max() < 1e-8
    assert np.isrealobj(first.derivatives)
    c1 = Hamiltonian(Ion("Yb3+")).blocks(["B21i"], {"zeta": 2900.0, "B20": 100.0})
    assert len(c1) == 1 and c1[0].repeat == 2 and c1[0].degeneracy == 2


# ---------------------------------------------------------------- truncation

def test_truncation_and_its_error_estimate():
    ion = Ion("Er3+")
    params = literature("Er3+", "LiYF4")
    full = Hamiltonian(ion, "D2d").energies(params)
    errors = []
    for emax in (20000.0, 35000.0):
        small = Hamiltonian(ion, "D2d", truncate=emax).solve(params)
        true = small.energies[:15] - full[:15]          # 4I15/2 and 4I13/2
        estimate = small.truncation_error[:15]
        assert np.all(true > 0) and np.all(estimate > 0)
        assert np.all((estimate > 0.5 * true) & (estimate < 2 * true))
        assert small.vectors.shape == (364, small.degeneracy.sum()) and len(small) < len(full)
        errors.append(true.max())
    assert errors[1] < errors[0]


def test_truncation_above_everything_is_exact():
    h = Hamiltonian(Ion("Yb3+"), "D2d", truncate=1e9)
    params = literature("Yb3+", "LiYF4")
    scheme = h.solve(params)
    assert np.abs(scheme.energies - Hamiltonian(Ion("Yb3+"), "D2d").energies(params)).max() < 1e-8
    assert np.all(scheme.truncation_error == 0)
    with pytest.raises(ValueError, match="truncate"):
        h.blocks(["zeta"])
    moved = params | {"zeta": 2800.0}
    many = h.evaluate_many([[2800.0]], ["zeta"], params | {"zeta": 0.0})
    assert np.abs(many[0] - Hamiltonian(Ion("Yb3+"), "D2d").energies(moved)).max() < 1e-8


@pytest.mark.parametrize("group", ["C1", "C2v", "S4", "D2d"])
def test_truncation_keeps_whole_multiplets(group):
    """A cut exactly on a multiplet keeps its 2J + 1 states, in every block of every group."""
    ion, params = Ion("Er3+"), literature("Er3+", "LiYF4")
    free = {n: v for n, v in params.items() if n in ion.configuration.scalar_names}
    first = np.unique(Hamiltonian(ion, "D2d").solve(free).relative.round(6))[1]      # 4I13/2
    cut = Hamiltonian(ion).solve(free).relative
    cut = cut[np.abs(cut - first) < 1e-3][0]
    for emax, states in ((0.0, 16), (cut - 1e-3, 16), (cut, 30)):
        h = Hamiltonian(ion, group, truncate=emax)
        scheme = h.solve(params)
        assert scheme.degeneracy.sum() == states
        assert len(h.solve(params, B=[0, 0.1, 0.2]).states) == states
        fixed = {n: v for n, v in params.items() if n != "B20"}
        assert h.evaluate_many([[params["B20"]]], ["B20"], fixed)[0] == pytest.approx(
            scheme.energies, abs=1e-8)
        # the same retained space as the whole multiplets in C1
        whole = Hamiltonian(ion, truncate=1.0 if states == 16 else cut + 1.0).solve(params)
        assert scheme.states == pytest.approx(whole.states, abs=1e-8)


def test_truncation_that_empties_a_block():
    """3H4 = A1 + E + T1 + T2 in O: no state of A2."""
    scheme = Hamiltonian(Ion("Pr3+"), "O", truncate=0.0).solve({**free_ion("Pr3+"), "B40": 500.0})
    assert sorted(zip(scheme.irreps, scheme.degeneracy)) == [("A1", 1), ("E", 2), ("T1", 3),
                                                             ("T2", 3)]
    with pytest.raises(ValueError, match="truncate"):
        Hamiltonian(Ion("Pr3+"), truncate=-1.0)


# ---------------------------------------------------------------- order, caches, arguments

@pytest.mark.parametrize("b20", [1e-7, -1e-7, 3e-9])
def test_energies_ascend_whatever_the_scale(b20):
    """The levels of B20 C20 in J = 7/2 are proportional to B20, however small."""
    h = Hamiltonian(Ion("Yb3+", basis="multiplet"), "D4")
    unit = np.sort(np.sign(b20) * h.energies({"B20": 1.0}))
    e = h.solve({"B20": b20}).energies
    assert np.all(np.diff(e) > 0)
    assert e == pytest.approx(abs(b20) * unit, rel=1e-12, abs=0)
    assert np.array_equal(h.evaluate_many([[b20]], ["B20"])[0], h.energies({"B20": b20}))


def test_jacobian_of_nearly_degenerate_levels():
    """B44 splits |+-2> of 3H4 by 4.7e-7 cm^-1, in second order: d(split)/dB44 = 2 split/B44."""
    h = Hamiltonian(Ion("Pr3+", basis="multiplet"))
    params = {"B20": 500.0, "B44": 0.1}
    e = h.energies(params)
    slope = h.jacobian(params, ["B44"])[:, 0]
    wide = np.diff(h.energies(params | {"B44": 1.0})[:2])[0]
    assert 1e-8 < e[1] - e[0] < 1e-6
    assert slope[1] - slope[0] == pytest.approx((e[1] - e[0]) / 0.1 * 2, rel=1e-3)
    assert wide == pytest.approx((e[1] - e[0]) * 100, rel=1e-3)         # second order in B44


def test_operators_are_read_only_and_not_shared():
    user = np.diag(np.arange(-3.5, 4) ** 2)
    h = Hamiltonian(Ion("Yb3+", basis="multiplet"), "D2d", extra={"Q": user})
    params = {"B20": 300.0, "B44": 50.0, "Q": 2.0}
    before = h.energies(params)
    for name in ("B20", "B44", "Q"):
        with pytest.raises(ValueError, match="read-only"):
            h.operator(name).data[:] *= 2
        own = h.operator(name)
        own.data = own.data * 2                                   # changes this object only
    user *= 2
    assert np.array_equal(Hamiltonian.matrix(h, params), h.matrix(params))
    assert np.array_equal(np.linalg.eigvalsh(h.matrix(params))[::2].round(8), before.round(8))
    assert h.operator("Q").toarray()[0, 0] == 3.5**2


def test_cache_does_not_grow_with_the_order_or_number_of_parameter_sets():
    h = Hamiltonian(Ion("Yb3+"), "C2v")
    params = {"zeta": 2900.0, "B20": 100.0, "B22": 50.0, "B40": 80.0, "B44": -90.0}
    e = h.energies(params)
    size = len(h._designs)
    for order in islice(permutations(params), 40):
        assert np.array_equal(h.energies({n: params[n] for n in order}), e)
    assert len(h._designs) == size
    names = [f"B{k}{q}" for k in (2, 4, 6) for q in range(0, k + 1, 2)]
    for i in range(1, 2 ** 7):
        h.energies({n: 10.0 for j, n in enumerate(names[:7]) if i >> j & 1})
    assert len(h._designs) <= 32
    assert np.array_equal(h.energies(params), e)


def test_orbital_reduction_factor():
    """k scales L only: at k = 0 the field sees g_s S, at k the operator k L + g_s S."""
    ion = Ion("Yb3+")
    h, field = Hamiltonian(ion), np.array([3.0, -2.0, 5.0])
    zero = h.matrix({"zeta": 2900.0})
    for k in (0.0, 0.8, 1.0):
        zeeman = sum(MU_B * b * (k * ion.operator("L" + a) + G_S * ion.operator("S" + a))
                     for a, b in zip("xyz", field)).toarray()
        expected = np.linalg.eigvalsh(zero + zeeman)
        assert h.solve({"zeta": 2900.0}, field, k=k).energies == pytest.approx(expected, abs=1e-8)
    # without spin-orbit coupling the states are |m_l, m_s>, E = mu_B B (k m_l + g_s m_s)
    levels = np.add.outer(0.5 * np.arange(-3, 4), G_S * np.array([-0.5, 0.5])).ravel()
    assert h.energies({}, [0, 0, 2.0], k=0.5) == pytest.approx(2 * MU_B * np.sort(levels))


def test_bad_arguments():
    h = Hamiltonian(Ion("Yb3+", basis="multiplet"), "D4")
    params = {"B20": 300.0, "B40": 200.0}
    for field in ([np.nan, 0, 0], [0, 0, np.inf], [1.0, 2.0], 3.0):
        with pytest.raises(ValueError, match="3-vector"):
            h.energies(params, B=field)
    for bad in (np.nan, np.inf):
        with pytest.raises(ValueError, match="finite"):
            h.evaluate_many([[bad]], ["B20"])
    with pytest.raises(ValueError, match="text"):
        h.solve("B20")
    with pytest.raises(ValueError, match="text"):
        h.jacobian(params, "B20")
    names = ["B20", "B40"]
    assert np.array_equal(h.jacobian(params, iter(names)), h.jacobian(params, names))
    assert len(h.blocks(iter(names))[0].derivatives) == 2
    assert np.array_equal(h.evaluate_many([[1.0, 2.0]], iter(names)),
                          h.evaluate_many([[1.0, 2.0]], names))


@pytest.mark.parametrize("ion", ["Pr3+", "Tb3+", "Er3+"])
def test_every_parameter_in_every_group_and_setting(ion):
    """Blocks against the full matrix. A block that is zero by symmetry holds only rounding: B63i
    of Pr3+ in T, setting "111", was refused as "not real"."""
    ion = Ion(ion, basis="multiplet")
    other = {"C2": "y", "Cs": "y", "C2h": "y", "D2d": "mirror", "D3": "x", "C3v": "x", "D3d": "x",
             "D3h": "y", "T": "111", "Th": "111", "O": "111", "Td": "111", "Oh": "111"}
    for name, setting in [*((n, None) for n in HERMANN_MAUGUIN), *other.items()]:
        h = Hamiltonian(ion, PointGroup(name, setting))
        for p in h.group.free_parameters(6):
            levels = h.solve({p: 100.0}).states
            full = np.linalg.eigvalsh(h.matrix({p: 100.0}))
            assert levels - levels[0] == pytest.approx(full - full[0], abs=1e-9), (name, setting, p)


def test_k_and_vectors_are_given_by_name():
    """``solve(params, B, 0.8)`` once meant vectors=0.8 and left k at 1 without a word."""
    h = Hamiltonian(Ion("Yb3+", basis="multiplet"), "D2d")
    for method in (h.matrix, h.energies, h.solve):
        with pytest.raises(TypeError, match="positional argument"):
            method({"B20": 100.0}, (0, 0, 1.0), 0.8)


@pytest.mark.parametrize("ion, group, name, fine, wrong", [
    ("Yb3+", "D3h", "B66", 1.5e3, 2.9e6),              # a misprinted power of ten
    ("U3+", "D3h", "B66", 3e4, 6e4),
    ("Cr3+", "Oh", "B40", 42000.0, 4.2e5),             # 10 Dq = 20000 cm^-1 is a usual d field
])
def test_a_parameter_too_large_to_be_one_is_said_once(ion, group, name, fine, wrong, caplog):
    h = Hamiltonian(Ion(ion, "multiplet" if ion != "Cr3+" else "full"), group)
    h.energies({name: fine})
    assert not caplog.messages
    for _ in range(3):
        h.energies({name: wrong})                      # no error, one warning
    (text,) = caplog.messages
    assert name in text and "check the power of ten, the unit and the convention" in text
