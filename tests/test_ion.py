"""Ion: operator algebra, Stevens factors, bases, and complete crystal-field matrices."""
import warnings
from fractions import Fraction as F
from time import perf_counter

import numpy as np
import pytest

from starkfield import Ion
from starkfield.angular import clebsch_gordan
from starkfield.constants import G_S
from starkfield.ion import SUPPORTED_IONS, electron_configuration

# Stevens (1952); Hutchings, Solid State Phys. 16, 227 (1964), Table VII
STEVENS = {
    "Ce3+": ("2F5/2", F(-2, 35), F(2, 315), F(0)),
    "Pr3+": ("3H4", F(-52, 2475), F(-4, 5445), F(272, 4459455)),
    "Nd3+": ("4I9/2", F(-7, 1089), F(-136, 467181), F(-1615, 42513471)),
    "Pm3+": ("5I4", F(14, 1815), F(952, 2335905), F(2584, 42513471)),
    "Sm3+": ("6H5/2", F(13, 315), F(26, 10395), F(0)),
    "Tb3+": ("7F6", F(-1, 99), F(2, 16335), F(-1, 891891)),
    "Dy3+": ("6H15/2", F(-2, 315), F(-8, 135135), F(4, 3864861)),
    "Ho3+": ("5I8", F(-1, 450), F(-1, 30030), F(-5, 3864861)),
    "Er3+": ("4I15/2", F(4, 1575), F(2, 45045), F(8, 3864861)),
    "Tm3+": ("3H6", F(1, 99), F(8, 49005), F(-5, 891891)),
    "Yb3+": ("2F7/2", F(2, 63), F(-2, 1155), F(4, 27027)),
}


def largest(x):
    return abs(x).max()


@pytest.mark.parametrize("name", STEVENS)
def test_stevens_factors(name):
    label, *expected = STEVENS[name]
    ion = Ion(name, basis="multiplet")
    assert ion.levels[0].label == label
    for k, value in zip((2, 4, 6), expected):
        assert ion.stevens_factors()[k] == pytest.approx(float(value), rel=1e-11, abs=1e-18)


def test_half_filled_and_excited_factors():
    assert all(abs(x) < 1e-15 for x in Ion("Gd3+").stevens_factors().values())
    assert Ion("Eu3+").stevens_factors() == {2: 0, 4: 0, 6: 0}
    # Yb3+ 2F5/2 is the hole counterpart of Ce3+ 2F5/2
    assert Ion("Yb3+").stevens_factors("2F5/2")[2] == pytest.approx(2 / 35, abs=1e-14)


@pytest.mark.parametrize("ion", [Ion("Pr3+"), Ion("Er3+"), Ion.shell(2, 5), Ion.shell(2, 8),
                                 Ion.shell(1, 2), Ion("Tb3+", basis="term")], ids=repr)
def test_angular_momentum_algebra(ion):
    vec = {v: [ion.operator(v + a) for a in "xyz"] for v in "LSJ"}
    for x, y, z in vec.values():
        for a, b, c in ((x, y, z), (y, z, x), (z, x, y)):
            assert largest(a @ b - b @ a - 1j * c) < 1e-10
    for a in vec["L"]:
        for b in vec["S"]:
            assert largest(a @ b - b @ a) < 1e-10
    for name, value in (("L", [ion.levels[i].L for i in ion.level_index]),
                        ("S", [ion.levels[i].S for i in ion.level_index]), ("J", ion.J)):
        square = sum(a @ a for a in vec[name]).toarray()
        value = np.asarray(value, float)
        assert np.abs(square - np.diag(value * (value + 1))).max() < 1e-10
    assert np.abs(vec["J"][2].toarray() - np.diag(ion.M)).max() < 1e-12


@pytest.mark.parametrize("ion", [Ion("Nd3+"), Ion("Ho3+", basis="term"), Ion.shell(2, 7)], ids=repr)
def test_tensors_transform_as_tensors(ion):
    """[J_z, C_q] = q C_q, [J_+, C_q] = sqrt(k(k+1) - q(q+1)) C_{q+1}, C_{-q} = (-1)^q C_q^+."""
    up = ion.operator("Jx") + 1j * ion.operator("Jy")
    for k in range(2, 2 * ion.l + 1, 2):
        for q in range(-k, k + 1):
            c = ion.C(k, q)
            assert c.dtype == float
            assert largest(c.T - (-1) ** q * ion.C(k, -q)) < 1e-13
            assert largest(ion.operator("Jz") @ c - c @ ion.operator("Jz") - q * c) < 1e-12
            if q < k:
                lhs = up @ c - c @ up
                assert largest(lhs - np.sqrt(k * (k + 1) - q * (q + 1)) * ion.C(k, q + 1)) < 1e-12


@pytest.mark.parametrize("name", ["Pr3+", "Er3+"])
def test_double_tensors_from_known_operators(name):
    """W reproduces the number operator, L, S, s.l, and sum_i (s x u)^K for one electron or hole."""
    ion = Ion(name)
    identity = np.eye(ion.dim)
    # w^(00) = 1/sqrt(4l+2) per electron
    assert np.abs(ion.W(0, 0, 0, 0).toarray() - ion.n / np.sqrt(14) * identity).max() < 1e-12
    # sqrt(l(l+1)(2l+1)) sqrt2 / sqrt3 = sqrt56 and sqrt(3/2) sqrt7 / sqrt3 = sqrt(7/2)
    assert largest(np.sqrt(56) * ion.W(0, 1, 1, 0) - ion.operator("Lz")) < 1e-12
    assert largest(np.sqrt(3.5) * ion.W(1, 0, 1, 0) - ion.operator("Sz")) < 1e-12
    assert largest(-np.sqrt(42) * ion.W(1, 1, 0, 0) - ion.operator("zeta")) < 1e-12


@pytest.mark.parametrize("n, sign", [(1, 1), (13, -1)])
def test_double_tensor_of_one_electron(n, sign):
    """w^(1 2)1 of f^1 from s and C^2 matrices; f^13 has the sign (-1)^(kappa + k + 1) = +1."""
    ion = Ion.shell(3, n)
    # in f^1 the product s_mu C^2_q of many-electron matrices is the one-electron operator
    s = {1: -(ion.operator("Sx") + 1j * ion.operator("Sy")) / np.sqrt(2), 0: ion.operator("Sz"),
         -1: (ion.operator("Sx") - 1j * ion.operator("Sy")) / np.sqrt(2)}
    for q in (-1, 0, 1):
        product = sum(clebsch_gordan(1, mu, 2, q - mu, 1, q) * s[mu] @ ion.U(2, q - mu)
                      for mu in (-1, 0, 1))
        # in f^13 both s and u^2 are minus-hole operators times known signs: s -> s, u^2 -> -u^2
        assert largest(product - sign * ion.W(1, 2, 1, q) / np.sqrt(10)) < 1e-12


def test_lande_g():
    assert Ion("Yb3+").lande_g() == pytest.approx(8 / 7, abs=1e-3)
    er = Ion("Er3+")
    for label in ("4I15/2", "4I13/2", "2H(2)11/2"):
        part = er.states_of(label)
        moment = (er.operator("Lz") + G_S * er.operator("Sz"))[part, part].diagonal()
        assert np.allclose(moment, er.lande_g(label) * er.M[part], atol=1e-12)
    assert np.isnan(Ion("Eu3+").lande_g())


def test_operators_with_known_constants():
    """Checks that do not take G_S or a sign from the package itself."""
    ion = Ion("Er3+")
    assert np.array_equal(ion.operator("E0").toarray(), np.eye(ion.dim))
    assert Ion("Gd3+").lande_g() == pytest.approx(2.00231930436, abs=1e-10)     # CODATA, pure spin
    # 4I15/2: 1 + (g_s - 1) / 5
    assert ion.lande_g() == pytest.approx(1.200463861, abs=1e-8)


@pytest.mark.parametrize("change", [
    lambda m: m.__imul__(2), lambda m: m.data.__setitem__(0, 9), lambda m: m.setdiag(7),
    lambda m: m.__setitem__((0, 1), 5), lambda m: m.__setitem__((0, 0), 5),
    lambda m: setattr(m, "data", m.data * 3), lambda m: m.eliminate_zeros(),
    lambda m: m.resize((3, 3))])
def test_returned_matrices_cannot_corrupt_the_cache(change):
    ion = Ion("Pr3+")
    calls = [lambda: ion.C(2, 0), lambda: ion.U(3, 1), lambda: ion.W(1, 1, 0, 0),
             lambda: ion.operator("zeta"), lambda: ion.operator("Lz"), lambda: ion.operator("Jy")]
    for call in calls:
        before = call().toarray()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                # sparsity-structure warning of scipy
            try:
                change(call())
            except (ValueError, TypeError):                # read-only storage is a good answer too
                pass
        assert np.array_equal(call().toarray(), before)
        mine = call().copy()
        mine *= 2                                          # a copy is an ordinary matrix
        assert np.array_equal(mine.toarray(), 2 * before)


def test_levels_of_another_configuration_are_rejected():
    er, yb = Ion("Er3+"), Ion("Yb3+")
    foreign = er.configuration.find_level("4S3/2")
    for method in (yb.stevens_factors, yb.lande_g, yb.states_of):
        with pytest.raises(ValueError, match="4S3/2"):
            method(foreign)
    assert er.stevens_factors(er.levels[3]) == er.stevens_factors(er.levels[3].label)


def test_truncated_bases_are_projections():
    full = Ion("Nd3+")
    term, level = Ion("Nd3+", basis="term"), Ion("Nd3+", basis="multiplet", multiplet="4I13/2")
    assert (term.dim, level.dim) == (52, 14)
    for small, labels in ((term, ["4I9/2", "4I11/2", "4I13/2", "4I15/2"]), (level, ["4I13/2"])):
        pick = np.concatenate([np.arange(full.dim)[full.states_of(x)] for x in labels])
        for name in ("zeta", "Lx", "Jy", "M0"):
            assert largest(full.operator(name)[pick][:, pick] - small.operator(name)) < 1e-13
        assert largest(full.C(4, 3)[pick][:, pick] - small.C(4, 3)) < 1e-13


def test_ion_names():
    expected = {"La3+": ("4f", 3, 0), "Ce3+": ("4f", 3, 1), "Yb3+": ("4f", 3, 13),
                "Eu2+": ("4f", 3, 7), "Tb4+": ("4f", 3, 7), "U3+": ("5f", 3, 3),
                "U4+": ("5f", 3, 2), "Pu3+": ("5f", 3, 5), "Cm3+": ("5f", 3, 7),
                "Cr3+": ("3d", 2, 3), "Fe2+": ("3d", 2, 6), "Cu2+": ("3d", 2, 9),
                "Ru3+": ("4d", 2, 5), "Ir4+": ("5d", 2, 5), "Os5+": ("5d", 2, 3)}
    for name, configuration in expected.items():
        assert electron_configuration(name) == configuration
    assert electron_configuration("Er+3") == electron_configuration("Er3+")
    for name in SUPPORTED_IONS:
        assert 0 <= electron_configuration(name)[2] <= 14
        Ion(name, basis="multiplet")
    from starkfield.ion import ion_name                    # the parser shared with free_ion
    for name in ("Er+3", " er3+ ", "ER3+"):
        assert ion_name(name) == "Er3+"
    with pytest.raises(ValueError, match="integer"):
        Ion.shell(3, 10.5)
    with pytest.raises(ValueError, match="unknown ion"):
        Ion("Xx3+")


def test_construction_is_fast():
    start = perf_counter()
    er = Ion("Er3+")
    er.C(2, 0), er.operator("zeta")
    assert perf_counter() - start < 1.0
    start = perf_counter()
    gd = Ion("Gd3+")
    gd.C(6, 0), gd.operator("F2"), gd.operator("M0"), gd.operator("Lx")
    assert perf_counter() - start < 4.0


@pytest.mark.crosscheck
@pytest.mark.parametrize("n", [2, 3, 11, 12])
def test_crystal_field_spectrum_against_dieke(n):
    """Random low-symmetry field with F^k, zeta and a magnetic field: all levels to about 1e-6."""
    with np.errstate():                                   # dieke sets np.seterr(all="raise")
        dieke = pytest.importorskip("dieke")
    theirs, ours, rng = dieke.RareEarthIon(n), Ion.shell(3, n), np.random.default_rng(n)
    a, b = 0, 0
    for name, value in (("F2", 9e4), ("F4", 6e4), ("F6", 5e4), ("zeta", 2e3)):
        a = a + value * theirs.FreeIonMatrix[name.upper()].toarray()
        b = b + value * ours.operator(name)
    for name in ("Lx", "Ly", "Lz", "Sx", "Sy", "Sz"):
        value = 50 * rng.standard_normal()
        a, b = a + value * theirs.FreeIonMatrix[name].toarray(), b + value * ours.operator(name)
    for k in (2, 4, 6):
        for q in range(k + 1):
            x = 500 * (rng.standard_normal() + 1j * rng.standard_normal() * (q > 0))
            for sign, y in ((1, x), (-1, (-1) ** q * np.conj(x)))[:1 if q == 0 else 2]:
                a = a + y * theirs.Cmatrix(k, sign * q).toarray()
                b = b + y * ours.C(k, sign * q)
    a, b = np.linalg.eigvalsh(a), np.linalg.eigvalsh(b.toarray())
    a, b = a - a.mean(), b - b.mean()
    assert np.abs(a - b).max() < 1e-6 * np.abs(b).max()
