"""Level schemes: multiplets, compositions, g tensors (closed forms) and tables."""
import csv
import re

import numpy as np
import pytest

from starkfield import Hamiltonian, Ion, free_ion
from starkfield.constants import G_S, K_B, MEV
from starkfield.freeion import crystal_field
from starkfield.levels import equal_groups, populations


@pytest.fixture(scope="module")
def erbium():
    params = {**free_ion("Er3+", "LiYF4"), **crystal_field("Er3+", "LiYF4")}
    return Hamiltonian(Ion("Er3+"), "D2d").solve(params)


def multiplet_ion(name, label=None):
    return Ion(name, basis="multiplet", multiplet=label)


# ---------------------------------------------------------------- multiplets

def test_multiplets_partition_the_levels(erbium):
    groups = erbium.multiplets()
    assert len(groups) == 41
    assert sorted(i for m in groups for i in m.indices) == list(range(len(erbium)))
    assert all(m.degeneracy.sum() == round(2 * m.J) + 1 for m in groups)
    assert [m.label for m in groups[:3]] == ["4I15/2", "4I13/2", "4I11/2"]


def test_multiplet_barycentre_and_splitting(erbium):
    ground = erbium.multiplet("4I15/2")
    assert list(ground.indices) == list(range(8)) and np.all(ground.weights > 0.97)
    assert ground.splitting == pytest.approx(erbium.energies[7] - erbium.energies[0])
    assert ground.barycentre == pytest.approx(erbium.energies[:8].mean())
    assert erbium.multiplet("4I13/2").energies.size == 7
    # repeated terms: without the number, the lowest multiplet of that S L J
    h11 = erbium.multiplet("2H11/2")
    both = [erbium.multiplet(f"2H({i})11/2").barycentre for i in (1, 2)]
    assert h11.barycentre == min(both) and 18000 < h11.barycentre - erbium.energies[0] < 20000
    with pytest.raises(ValueError, match="available"):
        erbium.multiplet("9Z1/2")


def test_composition(erbium):
    for i in (0, 5, 20):
        parts = erbium.composition(i, erbium.ion.dim)
        assert sum(w for *_, w in parts) == pytest.approx(1)
        top = erbium.composition(i, 2)
        assert len(top) == 2 and top[0][2] == pytest.approx(top[1][2])     # +M and -M
        assert top[0][1] == -top[1][1] and top[0][2] >= parts[5][2]


# ---------------------------------------------------------------- g tensors

@pytest.mark.parametrize("name, label", [("Yb3+", None), ("Er3+", None), ("Sm3+", None)])
def test_pure_m_doublets(name, label):
    """In an axial field |J, +-M> has g_par = 2 g_J |M|, g_perp = 0, except M = 1/2 where
    g_perp = g_J (J + 1/2) (Abragam and Bleaney, ch. 5)."""
    ion = multiplet_ion(name, label)
    j, g_j = ion.levels[0].J, ion.lande_g()
    scheme = Hamiltonian(ion).solve({"B20": 500.0})
    assert len(scheme) == j + 0.5
    for i in range(len(scheme)):
        m = abs(scheme.composition(i, 1)[0][1])
        g = scheme.g_tensor(i)
        perp = abs(g_j) * (j + 0.5) if m == 0.5 else 0.0
        assert g.along([0, 0, 1]) == pytest.approx(2 * abs(g_j) * m, abs=1e-10)
        assert g.along([1, 0, 0]) == pytest.approx(perp, abs=1e-7)
        assert g.along([0, 1, 0]) == pytest.approx(perp, abs=1e-7)
        assert g.signed == pytest.approx(g_j**3 * (j + 0.5) ** 2 if m == 0.5 else 0, abs=1e-9)


@pytest.mark.parametrize("name, label", [("Sm3+", "6F1/2"), ("Nd3+", "4F3/2")])
def test_free_ion_lande_factor_and_its_sign(name, label):
    """A free J multiplet of two states is isotropic with g = g_J; 6F1/2 has g_J < 0. The four
    states of 4F3/2 come out as two coincident doublets, neither of which has a g tensor."""
    ion = multiplet_ion(name, label)
    scheme = Hamiltonian(ion).solve({"zeta": 1000.0})
    if ion.levels[0].J == 0.5:
        g = scheme.g_tensor(0)
        g_j = ion.lande_g()
        assert g_j < 0
        assert g.values == pytest.approx([abs(g_j)] * 3)
        assert g.signed == pytest.approx(g_j**3)
        assert np.abs(np.trace(g.matrices, axis1=1, axis2=2)).max() < 1e-12
    else:
        with pytest.raises(ValueError, match="doublet"):
            scheme.g_tensor(0)


def test_spin_half_gives_the_electron_g_factor():
    ion = Ion.shell(1, 1, basis="multiplet", multiplet="2P1/2")
    g = Hamiltonian(ion).solve({}).g_tensor(0)
    assert g.values == pytest.approx([(4 - G_S) / 3] * 3)        # g_J of 2P1/2


@pytest.mark.parametrize("name, gamma6, gamma7", [("Yb3+", 7 / 3, 3), ("Dy3+", 5, 17 / 3),
                                                  ("Er3+", 5, 17 / 3)])
def test_cubic_doublets(name, gamma6, gamma7):
    """Cubic Gamma6 and Gamma7 doublets of J = 7/2 and 15/2 are isotropic with |g| = c g_J:
    c = 7/3, 3 (J = 7/2) and 5, 17/3 (J = 15/2), whatever B4 and B6 (K. R. Lea, M. J. M. Leask,
    W. P. Wolf, J. Phys. Chem. Solids 23, 1381 (1962), 10.1016/0022-3697(62)90192-0;
    Abragam and Bleaney, ch. 5). Gamma6 is E1/2 of O, Gamma7 is E5/2."""
    ion = multiplet_ion(name)
    g_j = ion.lande_g()
    h = Hamiltonian(ion, "O")
    for fields in ({"B40": 400.0, "B60": 70.0}, {"B40": -250.0, "B60": 110.0}):
        scheme = h.solve(fields)
        seen = set()
        for i, irrep in enumerate(scheme.irreps):
            if scheme.degeneracy[i] != 2:
                continue
            expected = {"E1/2": gamma6, "E5/2": gamma7}[irrep] * abs(g_j)
            g = scheme.g_tensor(i)
            assert g.values == pytest.approx([expected] * 3, rel=1e-10)
            assert abs(g.signed) == pytest.approx(expected**3, rel=1e-10)
            seen.add(irrep)
        assert seen == {"E1/2", "E5/2"}


def test_non_kramers_doublets_and_quasi_doublets():
    ion = multiplet_ion("Pr3+")                          # 3H4
    g_j = ion.lande_g()
    scheme = Hamiltonian(ion).solve({"B20": 500.0})      # |0>, |+-1> ... |+-4>
    doublets = [i for i in range(len(scheme)) if scheme.degeneracy[i] == 2]
    # without a group the two states of +-M are separate levels of equal energy
    singles = {}
    for i in range(len(scheme)):
        singles.setdefault(abs(scheme.composition(i, 1)[0][1]), []).append(i)
    assert not doublets and sorted(map(len, singles.values())) == [1, 2, 2, 2, 2]
    for m, pair in singles.items():
        if m:
            g = scheme.g_tensor(*pair)
            assert g.values == pytest.approx([0, 0, 2 * g_j * m], abs=1e-9)
            assert g.signed is None and abs(g.axes[:, 2]) == pytest.approx([0, 0, 1], abs=1e-9)
    # B44 splits |+-2> into two singlets: a quasi-doublet with g = 4 g_J along z
    split = Hamiltonian(ion, "D4").solve({"B20": 500.0, "B44": 1.0})
    pair = [i for i in range(len(split))
            if abs(split.composition(i, 1)[0][1]) == 2 and split.irreps[i] != "E"]
    pure = [i for i in pair if split.composition(i, 1)[0][2] > 0.49]
    assert len(pure) == 2
    assert split.g_tensor(*pure).along([0, 0, 1]) == pytest.approx(4 * g_j, rel=1e-4)
    # an E doublet of a tetragonal site is a true non-Kramers doublet
    e = next(i for i, x in enumerate(split.irreps) if split.degeneracy[i] == 2)
    g = split.g_tensor(e)
    assert g.signed is None and g.values[:2] == pytest.approx([0, 0], abs=1e-9)


def test_g_tensor_axes_follow_a_rotation():
    """Rotating the field rotates G; principal values do not change."""
    from starkfield.field import rotate
    from starkfield._rotations import euler_matrix
    params = {"B20": 300.0, "B22": 150.0, "B40": -200.0}
    r = euler_matrix(0.3, 0.8, -0.5)
    h = Hamiltonian(multiplet_ion("Er3+"))
    a = h.solve(params).g_tensor(0)
    b = h.solve(rotate(params, r)).g_tensor(0)
    assert b.G == pytest.approx(r @ a.G @ r.T, abs=1e-8)
    assert b.signed == pytest.approx(a.signed)


# ---------------------------------------------------------------- tables and units

def test_units_and_tables(erbium, tmp_path):
    assert erbium.energies_in("meV")[1] == pytest.approx(erbium.relative[1] / MEV)
    assert erbium.energies_in("cm^-1", zero="absolute")[0] == erbium.energies[0]
    assert erbium.states.size == 364 and erbium.states_of(-1).shape == (364, 2)
    lines = erbium.to_table().splitlines()
    assert len(lines) == len(erbium) + 1 and "4I15/2" in lines[1] and "E1/2" in lines[1]
    path = tmp_path / "levels.csv"
    text = erbium.to_csv(path, unit="K")
    assert path.read_text(encoding="utf-8") == text
    with pytest.raises(FileExistsError):
        erbium.to_csv(path)
    assert path.read_text(encoding="utf-8") == text
    assert erbium.to_csv(path, overwrite=True) == path.read_text(encoding="utf-8") != text
    rows = list(csv.reader(text.splitlines()))
    assert rows[0][1] == "energy (K)" and len(rows) == len(erbium) + 1
    assert float(rows[2][1]) == pytest.approx(erbium.energies_in("K")[1])
    latex = erbium.to_latex("meV")
    assert latex.startswith(r"\begin{tabular}") and latex.count(r"\\") == len(erbium) + 1


def test_expectation_and_eigenvector_table():
    """D2d mixes M with M +- 4: an E doublet of J = 7/2 is a |3/2> + b |-5/2>, in closed form."""
    ion = multiplet_ion("Yb3+")
    scheme = Hamiltonian(ion, "D2d").solve({"B20": 300.0, "B44": -500.0})
    for i in range(4):
        jz = scheme.expectation(i, "Jz")
        weights = {m: w for _, m, w in scheme.composition(i, 8)}
        assert jz == pytest.approx(-jz[::-1]) and jz[1] >= 0        # Kramers partners
        pair = (1.5, 2.5) if weights[1.5] + weights[2.5] > 0.25 else (0.5, 3.5)
        a, b = (2 * weights[m] for m in pair)                       # weights within one partner
        assert jz[1] == pytest.approx(abs(a * pair[0] - b * pair[1]))
        g = scheme.g_tensor(i)
        assert g.along((0, 0, 1)) == pytest.approx(2 * ion.lande_g() * jz[1])
    assert scheme.expectation(0, np.eye(8)) == pytest.approx([1, 1])
    lines = scheme.eigenvector_table(components=8).splitlines()
    assert len(lines) == 1 + 8
    amplitudes = [[float(x) for x in re.findall(r"([+-]?\d\.\d{3}) \|", line)]
                  for line in lines[1:]]
    assert [sum(a**2 for a in row) for row in amplitudes] == pytest.approx([1] * 8, abs=3e-3)
    assert all(row[0] > 0 for row in amplitudes)
    latex = scheme.eigenvector_table([0], latex=True)
    assert latex.count(r"\\") == 3 and r"{}^{2}\mathrm{F}_{7/2}" in latex
    assert "Composition" in scheme.to_latex(components=2)
    assert scheme.to_latex(components=2).count(r"\pm") == 8


def test_no_vectors():
    scheme = Hamiltonian(Ion("Yb3+"), "D2d").solve({"zeta": 2900.0, "B20": 100.0}, vectors=False)
    assert "E1/2" in scheme.to_table()
    with pytest.raises(ValueError, match="vectors"):
        scheme.multiplet("2F7/2")
    with pytest.raises(ValueError, match="vectors"):
        scheme.g_tensor(0)


# ---------------------------------------------------------------- degeneracy and populations

def test_barycentre_counts_states():
    """A crystal field is traceless in a multiplet, so its barycentre stays at 0, but only with
    the quartet of a cubic field counted twice as often as a doublet."""
    ion = multiplet_ion("Yb3+")
    m = Hamiltonian(ion, "Oh").solve({"B40": 400.0, "B60": 70.0}).multiplet("2F7/2")
    assert sorted(m.degeneracy) == [2, 2, 4]
    assert m.barycentre == pytest.approx(0, abs=1e-10)
    assert abs(m.energies.mean()) > 0.5


def test_populations():
    """Only states equal within rounding share the ground population; the scale does not matter."""
    for scale in (1e-9, 1.0, 1e5):
        assert populations(np.array([0.0, 1e-7, 1.0]) * scale, 0.0).tolist() == [1, 0, 0]
        assert populations(np.array([-1.0, -1.0 + 4e-16, 2.0]) * scale, 0).tolist() == [.5, .5, 0]
    e = np.array([5.0, 5.0 + 1e-7, 9.0])
    t = 1e-7 / K_B
    assert populations(e, t)[1] / populations(e, t)[0] == pytest.approx(np.exp(-1), rel=1e-7)
    assert populations(e, 1e-300).tolist() == [1, 0, 0]
    assert equal_groups([3.0, 1.0, 3.0, 2.0]).tolist() == [2, 0, 2, 1]
    for bad in (-1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="T must"):
            populations(e, bad)


def test_ground_states_of_the_full_basis_are_equal_within_rounding():
    """Without symmetry the 16 states of free 4I15/2 come from one dense matrix."""
    e = np.linalg.eigvalsh(Hamiltonian(Ion("Er3+")).matrix(free_ion("Er3+")))
    assert np.ptp(e[:16]) > 0
    assert populations(e, 0.0)[:17] == pytest.approx([1 / 16] * 16 + [0])


def test_g_tensor_does_not_depend_on_the_energy_scale():
    h = Hamiltonian(multiplet_ion("Er3+"), "D2d")
    big, small = ({"B20": 200.0 * s, "B40": -300.0 * s} for s in (1.0, 1e-9))
    for i in range(8):
        assert h.solve(small).g_tensor(i).G == pytest.approx(h.solve(big).g_tensor(i).G, abs=1e-9)
    with pytest.raises(ValueError, match="twice"):
        Hamiltonian(multiplet_ion("Pr3+")).solve({"B20": 1.0, "B22": 0.3}).g_tensor(0, 0)
    with pytest.raises(ValueError, match="direction"):
        h.solve(big).g_tensor(0).along([0, 0, 0])


def test_multiplet_removed_by_truncation():
    h = Hamiltonian(Ion("Yb3+"), "D2d", truncate=5000.0)
    scheme = h.solve({"zeta": 2900.0, "B20": 300.0})
    assert len(scheme.multiplet("2F7/2").indices) == 4
    with pytest.raises(ValueError, match="truncat"):
        scheme.multiplet("2F5/2")
