"""Hamiltonian: blocks against dense diagonalisation, other codes, derivatives, truncation."""
from functools import lru_cache

import numpy as np
import pytest

from starkfield import CrystalField, Hamiltonian, Ion, PointGroup, free_ion
from starkfield.constants import MEV
from starkfield.field import convert
from starkfield.freeion import crystal_field
from starkfield.magnetism import magnetization

ERROR_STATE = np.geterr()


def literature(name, source):
    return {**free_ion(name, source), **crystal_field(name, source)}


def crosswhite(params):
    """The same numbers applied to the Crosswhite operators, which are those of dieke."""
    out = {}
    for name, value in params.items():
        name = name.replace("_soo", "_cw")
        out[name + "_cw" if name in ("P2", "P4", "P6") else name] = value
    return out


def random_field(group, seed=0, scale=300.0, l=3):
    rng = np.random.default_rng(seed)
    return {n: scale * rng.standard_normal()
            for n in PointGroup(group).free_parameters(2 * l)}


def dense_levels(h, params, B=None):
    """All states by diagonalising the full matrix, with no blocks at all."""
    return np.linalg.eigvalsh(h.matrix(params, B))


# ---------------------------------------------------------------- reference numbers

@pytest.mark.parametrize("name, reference", [
    ("Er3+", [0, 5.8, 6.7, 45.6, 250.0, 287.2, 319.4, 339.2, 6558.1]),
    ("Yb3+", [0, 231.3, 395.7, 491.4, 10321.2, 10439.5, 10710.5]),
])
def test_liyf4_levels_equal_dieke(name, reference):
    """Levels computed with dieke 0.5 for the LiYF4 parameters of Cheng et al. (2016),
    J. Rare Earths 34, 1048, 10.1016/S1002-0721(16)60133-3 (printed to 0.1 cm^-1)."""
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


def test_multiplet_basis_against_pycrystalfield():
    ion = Ion("Er3+", basis="multiplet")
    params = convert({n: v * MEV for n, v in STEVENS.items()}, "stevens", "starkfield", ion)
    h = Hamiltonian(ion)
    scheme = h.solve(params)
    assert np.abs(scheme.relative / MEV - PCF_LEVELS).max() < 2e-8
    for T, field, expected in PCF_M:
        # PyCrystalField rounds mu_B and k_B at the 1e-6 level
        assert np.abs(magnetization(h, params, T, field) - expected).max() < 1e-5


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
     ["B20", "B40", "B44", "B64", "zeta", "F2", "M0_soo", "E0"], None),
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
