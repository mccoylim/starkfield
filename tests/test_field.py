"""Conventions, units, rotations and standardisation of crystal-field parameters.

``PCF_LAMBDA`` is the table ``LambdaConstants`` of PyCrystalField (GPL-3.0; A. Scheie,
J. Appl. Cryst. 54, 356 (2021), 10.1107/S160057672001554X). The Stevens operators compared with
are those tabulated by M. T. Hutchings, Solid State Phys. 16, 227 (1964),
10.1016/S0081-1947(08)60517-2.
"""

from math import sqrt

import numpy as np
import pytest
from scipy.special import sph_harm_y

from starkfield.angular import wigner3j, wigner_d
from starkfield.field import (
    _find_rotation,
    _third_order,
    CrystalField,
    convert,
    equivalent_solutions,
    rescale,
    rotate,
    standardise,
    stevens_lambda,
    stevens_operator,
    strength,
    tesseral_polynomial,
    unit_factor,
)
from starkfield.symmetry import HERMANN_MAUGUIN, PointGroup

PCF_LAMBDA = {
    2: [1 / 2, sqrt(6), sqrt(6) / 2],
    4: [1 / 8, sqrt(5) / 2, sqrt(10) / 4, sqrt(35) / 2, sqrt(70) / 8],
    6: [1 / 16, sqrt(42) / 8, sqrt(105) / 16, sqrt(105) / 8, sqrt(14) * 3 / 16,
        sqrt(77) * 3 / 8, sqrt(231) / 16],
}


def random_params(rng, scale=1.0, ranks=(2, 4, 6)):
    out = {}
    for k in ranks:
        for q in range(k + 1):
            out[f"B{k}{q}"] = scale * rng.standard_normal()
            if q:
                out[f"B{k}{q}i"] = scale * rng.standard_normal()
    return out


def component(params, k, q):
    """B^k_q for any q in the package convention."""
    value = params.get(f"B{k}{abs(q)}", 0) + 1j * params.get(f"B{k}{abs(q)}i", 0)
    return value if q >= 0 else (-1) ** q * np.conj(value)


def tensor(j, k, q):
    m = np.arange(-j, j + 1)
    return np.array([[(-1) ** round(j - a) * wigner3j(j, k, j, -a, q, b) for b in m] for a in m])


def hamiltonian(j, params, reduced=None):
    reduced = reduced or {2: 3.0, 4: -2.0, 6: 5.0}
    return sum(component(params, k, q) * reduced[k] * tensor(j, k, q)
               for k in (2, 4, 6) for q in range(-k, k + 1))


def assert_same(a, b, tol):
    for name in set(a) | set(b):
        assert a.get(name, 0) == pytest.approx(b.get(name, 0), abs=tol), name


def test_lambda_factors_agree_with_pycrystalfield():
    for n, row in PCF_LAMBDA.items():
        for m, value in enumerate(row):
            assert stevens_lambda(n, m) == pytest.approx(value, rel=1e-15)
            assert stevens_lambda(n, -m) == stevens_lambda(n, m)


def test_tesseral_polynomials():
    assert tesseral_polynomial(2, 0) == {2: 3, 0: -1}
    assert tesseral_polynomial(4, 0) == {4: 35, 2: -30, 0: 3}
    assert tesseral_polynomial(4, 3) == {1: 1}
    assert tesseral_polynomial(6, 2) == {4: 33, 2: -18, 0: 1}


def test_stevens_operators_against_hutchings():
    j = 7.5
    x = j * (j + 1)
    m = np.arange(-j, j + 1)
    jz, one = np.diag(m), np.eye(len(m))
    jp = np.diag(np.sqrt((j - m[:-1]) * (j + m[:-1] + 1)), -1)
    z = lambda n: np.linalg.matrix_power(jz, n)  # noqa: E731
    table = {
        (2, 0): 3 * z(2) - x * one,
        (4, 0): 35 * z(4) - (30 * x - 25) * z(2) + (3 * x**2 - 6 * x) * one,
        (6, 0): 231 * z(6) - 105 * (3 * x - 7) * z(4) + (105 * x**2 - 525 * x + 294) * z(2)
        - (5 * x**3 - 40 * x**2 + 60 * x) * one,
    }
    for (n, q), g, sign, factor in [
        ((4, 2), 7 * z(2) - (x + 5) * one, 1, 0.25),
        ((4, -2), 7 * z(2) - (x + 5) * one, -1, -0.25j),
        ((6, 3), 11 * z(3) - (3 * x + 59) * jz, 1, 0.25),
        ((6, -4), 11 * z(2) - (x + 38) * one, -1, -0.25j),
    ]:
        ladder = np.linalg.matrix_power(jp, abs(q))
        s = ladder + sign * ladder.T
        table[n, q] = factor * (g @ s + s @ g)
    for (n, q), expected in table.items():
        np.testing.assert_allclose(stevens_operator(j, n, q), expected,
                                   atol=1e-12 * np.abs(expected).max())


@pytest.mark.parametrize("j", [4, 7.5, 8])
def test_stevens_conversion_reproduces_the_hamiltonian(j):
    """sum B^k_q C^k_q == sum B_n^m O_n^m for every component, both signs of m."""
    rng = np.random.default_rng(int(2 * j))
    params = random_params(rng)
    theta = {2: 0.013, 4: -0.00027, 6: 3.1e-6}
    # reduced elements fixed by C^k_0 = theta_k lambda_k0 O_k^0
    reduced = {k: theta[k] * stevens_lambda(k, 0) * stevens_operator(j, k, 0)[-1, -1].real
               / tensor(j, k, 0)[-1, -1] for k in (2, 4, 6)}
    for k in (2, 4, 6):
        np.testing.assert_allclose(reduced[k] * tensor(j, k, 0),
                                   theta[k] * stevens_lambda(k, 0) * stevens_operator(j, k, 0),
                                   atol=1e-15)
    h = hamiltonian(j, params, reduced)
    stevens = convert(params, "starkfield", "stevens", theta=theta)
    h2 = sum(v * stevens_operator(j, int(n[1]), int(n[2:])) for n, v in stevens.items())
    np.testing.assert_allclose(h2, h, atol=1e-13 * np.abs(h).max())


def test_stevens_conversion_with_the_ion_module():
    ion_module = pytest.importorskip("starkfield.ion")
    params = random_params(np.random.default_rng(3))
    for name, level in [("Er3+", None), ("Yb3+", None), ("Nd3+", None), ("Pr3+", "3H4")]:
        ion = ion_module.Ion(name, basis="multiplet", multiplet=level)
        h = sum(component(params, k, q) * ion.C(k, q).toarray()
                for k in (2, 4, 6) for q in range(-k, k + 1))
        stevens = convert(params, "starkfield", "stevens", ion)
        h2 = sum(v * stevens_operator(float(ion.J[0]), int(n[1]), int(n[2:]))
                 for n, v in stevens.items())
        np.testing.assert_allclose(h2, h, atol=1e-13 * np.abs(h).max())


def test_carnall_convention_reproduces_the_hamiltonian():
    """H = B (C_-q + (-1)^q C_q) + i S (C_-q - (-1)^q C_q)."""
    j = 7.5
    params = random_params(np.random.default_rng(4))
    other = convert(params, "starkfield", "carnall")
    h = 0
    for k in (2, 4, 6):
        h = h + other[f"B{k}0"] * tensor(j, k, 0)
        for q in range(1, k + 1):
            a, b = tensor(j, k, -q), (-1) ** q * tensor(j, k, q)
            h = h + other[f"B{k}{q}"] * (a + b) + 1j * other[f"S{k}{q}"] * (a - b)
    expected = hamiltonian(j, params, {2: 1, 4: 1, 6: 1})
    np.testing.assert_allclose(h, expected, atol=1e-13)


def test_convention_names():
    params = {"B43": 1.0, "B43i": 2.0}
    for alias in ("qlanth", "dieke", "reid", "Starkfield"):
        assert convert(params, alias, "starkfield") == params
    assert convert(params, "starkfield", "wybourne-carnall") == {"B43": -1.0, "S43": 2.0}
    for call in (lambda: convert(params, "wybourne", "stevens", theta=(1, 1, 1)),
                 lambda: convert(params, "starkfield", "Wybourne"),
                 lambda: CrystalField(params, convention="wybourne"),
                 lambda: rescale(params, rk_from=(1, 1, 1), rk_to=(1, 1, 1),
                                 convention="wybourne")):
        with pytest.raises(ValueError, match="(?s)ambiguous.*starkfield.*carnall"):
            call()


# explicit Cartesian harmonics on the unit sphere (Hutchings 1964, up to the
# common factor), Re for m >= 0 and Im for m < 0 of (x + iy)^|m|
CARTESIAN = {
    (2, 0): lambda x, y, z: 3 * z**2 - 1,
    (2, 1): lambda x, y, z: x * z,
    (2, -1): lambda x, y, z: y * z,
    (2, 2): lambda x, y, z: x**2 - y**2,
    (2, -2): lambda x, y, z: 2 * x * y,
    (4, 0): lambda x, y, z: 35 * z**4 - 30 * z**2 + 3,
    (4, 3): lambda x, y, z: z * (x**3 - 3 * x * y**2),
    (4, -3): lambda x, y, z: z * (3 * x**2 * y - y**3),
    (4, 4): lambda x, y, z: x**4 - 6 * x**2 * y**2 + y**4,
    (4, -4): lambda x, y, z: 4 * x * y * (x**2 - y**2),
    (6, 0): lambda x, y, z: 231 * z**6 - 315 * z**4 + 105 * z**2 - 5,
    (6, 4): lambda x, y, z: (11 * z**2 - 1) * (x**4 - 6 * x**2 * y**2 + y**4),
    (6, -4): lambda x, y, z: (11 * z**2 - 1) * 4 * x * y * (x**2 - y**2),
    (6, 6): lambda x, y, z: x**6 - 15 * x**4 * y**2 + 15 * x**2 * y**4 - y**6,
    (6, -6): lambda x, y, z: 6 * x**5 * y - 20 * x**3 * y**3 + 6 * x * y**5,
}


@pytest.mark.parametrize("n, m", CARTESIAN)
def test_lattice_sum_conventions_give_the_same_potential(n, m):
    """A_n^m <r^n> f_nm(direction) = sum_q B^n_q C^n_q(direction), C = sqrt(4 pi/(2n+1)) Y, with
    unequal <r^n>, so that every moment must go with its own rank."""
    rk = {2: 0.6, 4: 1.1, 6: 4.0}
    rng = np.random.default_rng(12)
    theta, phi = np.arccos(rng.uniform(-1, 1, 20)), rng.uniform(0, 2 * np.pi, 20)
    xyz = np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)
    for convention, moment, context in [("ar", 1.0, {}), ("a", rk[n], {"rk": tuple(rk.values())}),
                                        ("a", rk[n], {"rk": rk})]:
        ours = convert({f"A{n}{m}": 2.5}, convention, "starkfield", **context)
        v = sum(component(ours, n, q) * sqrt(4 * np.pi / (2 * n + 1)) * sph_harm_y(n, q, theta, phi)
                for q in range(-n, n + 1))
        np.testing.assert_allclose(v, 2.5 * moment * CARTESIAN[n, m](*xyz), atol=1e-12)


def test_every_factor_goes_with_its_own_rank():
    """B_n^0 = theta_n lambda_n0 B^n_0 and A_n^0 = lambda_n0 B^n_0 / <r^n>, lambda = 1/2, 1/8,
    1/16, with theta and <r^n> as sequences and as dicts."""
    params = {"B20": 2.0, "B40": 8.0, "B60": 16.0}
    for values in ((3.0, 5.0, 7.0), {2: 3.0, 4: 5.0, 6: 7.0}):
        assert convert(params, "starkfield", "stevens", theta=values) == pytest.approx(
            {"B20": 3.0, "B40": 5.0, "B60": 7.0}, rel=1e-14)
        assert convert(params, "starkfield", "a", rk=values) == pytest.approx(
            {"A20": 1 / 3, "A40": 1 / 5, "A60": 1 / 7}, rel=1e-14)
    # Stevens B_n^m = theta_n A_n^m <r^n>
    assert convert({"A4-3": 2.0}, "a", "stevens", theta=(3, 5, 7), rk=(11, 13, 17)) == {
        "B43": 0.0, "B4-3": pytest.approx(2 * 5 * 13)}


def test_stevens_factors_of_an_excited_level():
    """One electron: <C^2_0> = -(2j-1)/(4(j+1)) at m = j, and C^2_0 = (alpha_J/2) O_2^0 with
    O_2^0 = j(2j-1), so alpha_J = -1/(2j(j+1)): -2/35 for 2F5/2 and -2/63 for 2F7/2."""
    ion = pytest.importorskip("starkfield.ion").Ion("Ce3+")
    for level, j in ((None, 2.5), ("2F7/2", 3.5)):
        out = convert({"B20": 1.0}, "starkfield", "stevens", ion, level=level)
        assert out["B20"] == pytest.approx(-1 / (2 * j * (j + 1)) / 2, rel=1e-12)


def test_non_finite_values_are_rejected():
    nan, inf = float("nan"), float("inf")
    ones = (1, 1, 1)
    for call in (
        lambda: rotate({"B20": 1, "B21": nan}, (0, 0, 0)),
        lambda: strength({"B20": inf}),
        lambda: standardise({"B20": 1, "B22": nan}),
        lambda: equivalent_solutions({"B20": inf}),
        lambda: convert({"B20": nan}, "starkfield", "ar"),
        lambda: convert({"B20": 1.0}, "starkfield", "stevens", theta=(nan, 1, 1)),
        lambda: convert({"B20": 1.0}, "starkfield", "a", rk=(inf, 1, 1)),
        lambda: CrystalField({"B20": nan}),
        lambda: CrystalField({"B40": 1, "B21i": inf}, group="Oh"),
        lambda: rescale({"B20": nan}, rk_from=ones, rk_to=ones),
        lambda: rescale({"A20": inf}, rk_from=ones, rk_to=ones, convention="a"),
        lambda: rescale({"B20": 1.0}, rk_from=ones, rk_to=(nan, 1, 1)),
    ):
        with pytest.raises(ValueError, match="finite"):
            call()


def test_no_underflow_error_when_numpy_raises():
    """Importing dieke leaves numpy raising on underflow."""
    params = {"B20": 1.0, "B22": 1e-200, "B60": 1.0, "B66": 1e-170}
    with np.errstate(all="raise"):
        rotate(params, (0.1, 1e-200, 0.3))
        strength(params)
        standardise(params)
        equivalent_solutions({"B20": 1.0, "B22": 1e-3}, "D2h")
        assert CrystalField({"B40": 1.0}, group="Oh").params["B44"] > 0


def test_round_trips():
    params = random_params(np.random.default_rng(5))
    context = {"theta": (0.013, -0.00027, 3.1e-6), "rk": (0.6, 1.1, 4.0)}
    conventions = ["starkfield", "carnall", "stevens", "ar", "a"]
    for first in conventions:
        start = convert(params, "starkfield", first, **context)
        for second in conventions:
            there = convert(start, first, second, **context)
            back = convert(there, second, first, **context)
            assert set(back) == set(start)
            for name, value in start.items():
                assert back[name] == pytest.approx(value, rel=1e-13, abs=0), (first, second, name)


def test_ar_values_and_errors():
    assert convert({"A20": 1.0}, "ar", "starkfield") == {"B20": 2.0}
    assert convert({"A20": 1.0}, "a", "starkfield", rk=(3, 1, 1)) == {"B20": 6.0}
    with pytest.raises(ValueError):
        convert({"B20": 1.0}, "starkfield", "stevens")             # no theta
    with pytest.raises(ValueError):
        convert({"B66": 1.0}, "stevens", "starkfield", theta=(1, 1, 0))
    with pytest.raises(ValueError):
        convert({"B24": 1.0}, "starkfield", "ar")                # q > k
    with pytest.raises(ValueError):
        convert({"B20": 1.0}, "starkfield", "racah")


def test_units():
    assert unit_factor("meV", "cm^-1") == pytest.approx(8.065543937, rel=1e-9)
    assert unit_factor("cm^-1", "K") == pytest.approx(1.438776877, rel=1e-9)
    assert unit_factor("cm^-1", "GHz") == pytest.approx(29.9792458, rel=1e-12)
    assert unit_factor("THz", "GHz") == pytest.approx(1000)
    out = convert({"B20": 1.0}, "starkfield", "starkfield", unit_from="meV", unit_to="K")
    assert out["B20"] == pytest.approx(11.604518, rel=1e-6)


def test_rotation_matches_wigner_matrices_and_keeps_levels():
    j = 8
    rng = np.random.default_rng(6)
    params = random_params(rng, 200)
    for angles in rng.random((5, 3)) * 2 * np.pi:
        turned = rotate(params, angles)
        h, ht = hamiltonian(j, params), hamiltonian(j, turned)
        d = wigner_d(j, *angles)
        np.testing.assert_allclose(ht, d @ h @ d.conj().T, atol=1e-10)
        np.testing.assert_allclose(np.linalg.eigvalsh(ht), np.linalg.eigvalsh(h), atol=1e-10)
        a, b = strength(params), strength(turned)
        assert a.keys() == b.keys() and all(a[n] == pytest.approx(b[n], rel=1e-13) for n in a)


def test_rotation_keeps_the_full_f11_spectrum():
    ion = pytest.importorskip("starkfield.ion").Ion("Er3+")
    free = (2376 * ion.operator("zeta") + 97483 * ion.operator("F2")).toarray()
    rng = np.random.default_rng(7)
    params = random_params(rng, 300)
    levels = []
    for p in (params, rotate(params, rng.random(3) * 6)):
        h = free + sum(component(p, k, q) * ion.C(k, q).toarray()
                       for k in (2, 4, 6) for q in range(-k, k + 1))
        levels.append(np.linalg.eigvalsh(h))
    np.testing.assert_allclose(levels[0], levels[1], atol=1e-9)
    np.testing.assert_allclose(levels[0] - levels[0][0], levels[1] - levels[1][0], atol=1e-9)


def test_improper_rotation():
    params = {"B20": 1.0, "B32": 2.0, "B44": 3.0}
    assert_same(rotate(params, -np.eye(3)), {"B20": 1.0, "B32": -2.0, "B44": 3.0}, 1e-14)
    with pytest.raises(ValueError):
        rotate(params, 2 * np.eye(3))


def test_strength():
    s = strength({"B20": 3.0, "B44": 1.0})
    assert s["S2"] == pytest.approx(sqrt(9 / 5))
    assert s["S4"] == pytest.approx(sqrt(2 / 9))
    assert s["S"] == pytest.approx(sqrt((9 / 5 + 2 / 9) / 3))
    assert s["Nv"] == pytest.approx(sqrt(4 * np.pi * (9 / 5 + 2 / 9)))


def test_rescale():
    args = {"rk_from": (1.0, 2.0, 4.0), "rk_to": (2.0, 2.0, 1.0)}
    assert rescale({"B20": 1, "B44": 1, "B66i": 1}, **args) == {"B20": 2, "B44": 1, "B66i": 0.25}
    out = rescale({"B4-4": 1.0}, theta_from=(1, 2, 1), theta_to=(1, -4, 1),
                  convention="stevens", **args)
    assert out == {"B4-4": -2.0}
    assert rescale({"A20": 1.0}, convention="a", **args) == {"A20": 1.0}


def test_rescale_uses_only_the_ranks_present():
    """theta_6 = 0 for J = 5/2 (2J < 6), so Ce3+ and Sm3+ have no gamma."""
    from starkfield import Ion

    ones = {"rk_from": (1, 1, 1), "rk_to": (1, 1, 1), "convention": "stevens"}
    ce, nd = Ion("Ce3+"), Ion("Nd3+")
    alpha = {ion: ion.stevens_factors()[2] for ion in (ce, nd)}
    assert rescale({"B20": 1.0}, ce, nd, **ones)["B20"] == pytest.approx(alpha[nd] / alpha[ce])
    assert rescale({"B20": 1.0, "B60": 0.0}, ce, nd, **ones)["B60"] == 0
    assert rescale({"B60": 1.0}, nd, ce, **ones) == {"B60": 0.0}
    with pytest.raises(ValueError, match="theta_6 = 0"):
        rescale({"B60": 1.0}, ce, nd, **ones)
    with pytest.raises(ValueError, match="rank 6"):                     # d shell: ranks 2 and 4
        rescale({"B60": 1.0}, Ion("Cr3+"), Ion("Co2+"), **ones)
    with pytest.raises(ValueError, match="<r.2> = 0"):
        rescale({"B20": 1.0}, rk_from=(0, 1, 1), rk_to=(1, 1, 1))


@pytest.mark.parametrize("convention, bad", [
    ("starkfield", ["B29", "X44", "S44", "B4-4", "B20i", "B2", "B00", "B22x"]),
    ("carnall", ["B44i", "S40", "X44", "B29"]),
    ("stevens", ["B2-3", "A20", "B44i", "B2-0", "B2"]), ("ar", ["B20", "A2-3"]), ("a", ["B20", "X44"]),
])
def test_names_are_validated(convention, bad):
    ones = (1, 1, 1)
    for name in bad:
        for call in (lambda: rescale({name: 1.0}, rk_from=ones, rk_to=ones, theta_from=ones,
                                     theta_to=ones, convention=convention),
                     lambda: convert({name: 1.0}, convention, "starkfield", theta=ones, rk=ones),
                     lambda: CrystalField({name: 1.0}, convention=convention)):
            with pytest.raises(ValueError):
                call()


def check_standard(out):
    assert not {"B21", "B21i", "B22i"} & set(out)
    ratio = out.get("B22", 0) / out["B20"]
    assert -1e-12 <= ratio <= 1 / sqrt(6) + 1e-12


def test_standardise_triclinic_is_canonical():
    rng = np.random.default_rng(8)
    for _ in range(20):
        params = random_params(rng, 100)
        out, r = standardise(params)
        check_standard(out)
        assert_same(rotate(params, r), out, 1e-9)
        assert np.linalg.det(r) == pytest.approx(1)
        again, _ = standardise(rotate(params, rng.random(3) * 6))
        assert_same(again, out, 1e-8)
        np.testing.assert_allclose(np.linalg.eigvalsh(hamiltonian(6, out)),
                                   np.linalg.eigvalsh(hamiltonian(6, params)), atol=1e-10)


@pytest.mark.parametrize("names", [
    "B20 B40 B44 B44i B60 B64 B64i", "B20 B40 B43 B43i B60 B63 B63i B66 B66i",
    "B20 B40 B60 B66 B66i", "B40 B44 B60 B64",
])
def test_standardise_axial_and_cubic(names):
    """Rank 2 axial or absent: the turn about z is fixed by the next off-axial parameter."""
    rng = np.random.default_rng(9)
    for _ in range(5):
        params = {n: 100 * rng.standard_normal() for n in names.split()}
        out, _ = standardise(params)
        angles = rng.random(3) * 6 if "B20" in params else (rng.random() * 6, 0, 0)
        again, _ = standardise(rotate(params, angles))
        assert_same(again, out, 1e-8)
        imaginary = [n for n in out if n.endswith("i")]
        assert len(imaginary) < len([n for n in params if n.endswith("i")]) or "B20" not in params


def test_equivalent_solutions():
    rhombic = {"B20": 100.0, "B22": 10.0, "B40": 30.0, "B42": 5.0, "B44": 7.0}
    for params, group, count in [(rhombic, "D2h", 6), ({"B20": 1.0, "B44": 7.0}, "D4h", 2),
                                 ({"B20": 1.0, "B66": 7.0}, "D6h", 2)]:
        solutions = equivalent_solutions(params, group)
        assert len(solutions) == count
        assert_same(solutions[0][0], params, 1e-12)
        reference = np.linalg.eigvalsh(hamiltonian(8, params))
        for other, _ in solutions:
            np.testing.assert_allclose(np.linalg.eigvalsh(hamiltonian(8, other)), reference,
                                       atol=1e-10)
    assert len(equivalent_solutions(rhombic)) == 6


def test_equivalent_solutions_keep_the_cubic_ties():
    """A turn by 45 degrees about z maps B44 = sqrt(5/14) B40 to -sqrt(5/14) B40: allowed names,
    but not a cubic field with these axes. T and T_h have one real partner, the quarter turn
    that exchanges x and y and changes the sign of the B62 - B66 invariant."""
    tie = {"B44": 100 * sqrt(5 / 14)}
    for name, extra, count in [("Oh", {}, 1), ("O", {}, 1), ("Td", {}, 1), ("T", {"B62": 7.0}, 2),
                               ("Th", {"B62": 7.0}, 2)]:
        given = {"B40": 100.0, **extra}
        solutions = equivalent_solutions(given, name)
        assert len(solutions) == count
        assert solutions[0][0]["B44"] == pytest.approx(tie["B44"])          # tie filled in
        for params, r in solutions:
            CrystalField(params, group=name)
            assert_same(rotate(solutions[0][0], r), params, 1e-9)
        if extra:
            assert solutions[1][0]["B62"] == pytest.approx(-7.0)
    assert len(equivalent_solutions({"B40": 100.0, "B44": 59.8}, "Oh")) == 1     # rounded
    with pytest.raises(ValueError, match="not allowed"):
        equivalent_solutions({"B20": 1.0}, "Oh")


def test_ties_fill_only_what_is_missing():
    """T_h with z along [111]: B66 and B66i are both tied; a supplied one is never changed."""
    group = PointGroup("Th", "111")
    ties = group.constraints()
    free = {n: v for n, v in zip(group.free_parameters(), (3.0, -2.0, 1.0, 5.0))}
    full = free | {n: sum(c * free[f] for f, c in tie.items()) for n, tie in ties.items()}
    assert {"B66", "B66i"} <= set(ties)
    assert CrystalField(free, group).params == pytest.approx(full)
    for missing in ties:
        for convention in ("starkfield", "carnall", "stevens"):
            factors = {"theta": (1, 1, 1)}
            complete = convert(full, "starkfield", convention, **factors)
            (gone,) = [n for n, v in convert({missing: 1.0}, "starkfield", convention,
                                             **factors).items() if v]
            given = {n: v for n, v in complete.items() if n != gone}
            filled = CrystalField(given, group, convention).params
            assert filled == pytest.approx(complete), (missing, convention)
            assert {n: filled[n] for n in given} == given


def test_crystal_field_rotation_and_units():
    """90 degrees about z: B^k_q -> exp(-i q pi/2) B^k_q. 1 meV = 8.0655 cm^-1."""
    field = CrystalField({"B20": 10.0, "B21": 3.0, "B22i": 2.0}, source="x").rotate((np.pi / 2, 0, 0))
    assert_same(field.params, {"B20": 10.0, "B21i": -3.0, "B22i": -2.0}, 1e-14)
    assert (field.source, field.convention) == ("x", "starkfield")
    value = CrystalField({"B20": 80.65543937}).to_text("meV").splitlines()[-1].split()
    assert value[0] == "B20" and float(value[1]) == pytest.approx(10.0, rel=1e-7)


def test_bare_lattice_sums_carry_their_length_unit():
    """A_n^m is an energy per length^n: 0.529177^n smaller in cm^-1/a0^n than in cm^-1/angstrom^n
    for the same field, since <r^n> is larger by the inverse factor in a0^n."""
    a0 = 0.529177210903
    field = CrystalField({"B20": 200.0, "B40": 80.0})
    angstrom = field.to("a", rk=(0.2, 0.1, 0.1))
    bohr = field.to("a", rk=(0.2 / a0**2, 0.1 / a0**4, 0.1 / a0**6), length="a0")
    assert bohr.params["A20"] == pytest.approx(angstrom.params["A20"] * a0**2)
    assert bohr.params["A40"] == pytest.approx(angstrom.params["A40"] * a0**4)
    assert "unit: cm^-1/angstrom^n" in angstrom.to_text()
    assert "unit: meV/a0^n" in bohr.to_text("meV")
    assert r"cm$^{-1}$/$a_0^n$" in bohr.to_latex() and r"/\AA$^n$" in angstrom.to_latex()
    assert "^n" not in field.to("ar").to_text()                # A_n^m <r^n> is an energy
    assert bohr.to("starkfield", rk=(0.2 / a0**2, 0.1 / a0**4, 1)).params == pytest.approx(
        field.params)
    with pytest.raises(ValueError, match="length"):
        CrystalField({"A20": 1.0}, convention="a", length="nm")
    with pytest.raises(ValueError, match="length"):            # would only change the label
        angstrom.to("a", rk=(1, 1, 1), length="a0")


def test_crystal_field_checks_and_tables():
    cubic = CrystalField({"B40": 100.0, "B60": 10.0}, group="Oh", source="example")
    assert cubic.params["B44"] == pytest.approx(100 * sqrt(5 / 14))
    assert cubic.params["B64"] == pytest.approx(-10 * sqrt(7 / 2))
    CrystalField({"B40": 100.0, "B44": 59.8}, group="Oh")        # rounded value accepted
    with pytest.raises(ValueError):
        CrystalField({"B40": 100.0, "B44": 100.0}, group="Oh")
    with pytest.raises(ValueError):
        CrystalField({"B20": 1.0}, group="Oh")
    with pytest.raises(ValueError):
        CrystalField({"B43": 1.0}, group="D2d")
    stevens = CrystalField({"B40": 1e-3}, group="Oh", convention="stevens")
    assert stevens.params["B44"] == pytest.approx(5e-3)
    carnall = CrystalField({"B44": 1.0, "B43": 0.0}, group="D4h", convention="carnall")
    assert carnall.to("starkfield").params["B44"] == 1.0
    assert "B44" in cubic.to_text() and "source: example" in cubic.to_text()
    assert r"$B^{4}_{4}$ & 59.7614" in cubic.to_latex()
    assert r"$B_{4}^{4}$" in cubic.to("stevens", theta=(1, 1, 1)).to_latex("meV")
    assert cubic.strength()["S4"] > 0
    assert cubic.rotate((0.1, 0.2, 0.3)).group is None


@pytest.mark.parametrize("kmax", [4, 6])
def test_third_order_invariants_under_rotations(kmax):
    """Unchanged by any rotation, reversed with the sign of the field, for every site group."""
    rng = np.random.default_rng(kmax)
    for name in HERMANN_MAUGUIN:                            # all 32 point groups
        group = PointGroup(name)
        allowed = group.allowed_parameters(kmax)
        if not allowed:
            continue
        params = CrystalField({n: rng.uniform(-500, 500) for n in allowed
                               if n not in group.constraints(kmax)}, group).params
        errors = {k: 1.0 for k in sorted({int(n[1]) for n in params})}
        a = _third_order(params, errors)
        assert a, name
        turned = _third_order(rotate(params, rng.uniform(0, 6, 3)), errors)
        flipped = _third_order({n: -v for n, v in params.items()}, errors)
        for key, (value, allowed_difference) in a.items():
            assert turned[key][0] == pytest.approx(value, abs=1e-6 * allowed_difference), name
            assert flipped[key][0] == pytest.approx(-value, abs=1e-6 * allowed_difference), name
            assert turned[key][1] == pytest.approx(allowed_difference, rel=1e-6), name


def test_third_order_invariants_feel_the_relative_orientation_of_the_ranks():
    """B44 and B64 change sign together under a rotation by 45 degrees, not one of them alone."""
    both = {"B40": 100.0, "B44": 200.0, "B60": 50.0, "B64": 80.0}
    errors = {4: 1.0, 6: 1.0}
    a = _third_order(both, errors)
    same = _third_order(both | {"B44": -200.0, "B64": -80.0}, errors)
    other = _third_order(both | {"B64": -80.0}, errors)
    assert strength(both) == strength(both | {"B64": -80.0})
    assert set(a) == {(4, 4, 4), (4, 4, 6), (4, 6, 6), (6, 6, 6)}
    assert all(same[k][0] == pytest.approx(a[k][0]) for k in a)
    assert abs(other[4, 4, 6][0] - a[4, 4, 6][0]) > a[4, 4, 6][1]


def test_third_order_allowed_difference_covers_the_allowed_errors():
    """A change of each tensor by up to its allowed error keeps I within the difference allowed."""
    rng = np.random.default_rng(0)
    names = PointGroup("C1").allowed_parameters()
    errors = {2: 3.0, 4: 2.0, 6: 1.5}
    for _ in range(50):
        params = {n: rng.uniform(-300, 300) for n in names}
        change = {n: rng.normal() for n in names}
        lengths = strength(change)
        moved = {n: v + change[n] * errors[int(n[1])] / lengths[f"S{n[1]}"]
                 for n, v in params.items()}
        a, b = _third_order(params, errors), _third_order(moved, errors)
        assert all(abs(b[k][0] - value) <= allowed for k, (value, allowed) in a.items())


def test_rotation_between_two_fields():
    """The matrix that is returned turns one field into the other; no matrix for another field."""
    a = {"B20": 200.0, "B22": 90.0, "B40": -400.0, "B43": 150.0, "B60": 80.0, "B65i": 120.0}
    b = rotate(a, (0.4, 1.1, -2.0))
    errors = {2: 0.01, 4: 0.01, 6: 0.01}
    turned = rotate(a, _find_rotation(a, b, errors))
    for name in {*turned, *b}:
        assert turned.get(name, 0.0) == pytest.approx(b.get(name, 0.0), abs=0.05)
    np.testing.assert_array_equal(_find_rotation(a, a, errors), np.eye(3))
    assert _find_rotation(a, {n: -v for n, v in b.items()}, errors) is None
    assert _find_rotation({"B40": 1000.0, "B44": 790.5694}, {"B40": 1285.3571, "B44": 546.7436},
                          {4: 2.0}) is None


def test_no_rotation_where_no_point_of_the_grid_comes_near():
    """A field a hundred times weaker: its overlap is at most 0.01 |b|^2, so there is no start for
    the refinement. That is None, not an error (scipy before 1.15 refuses an empty set of angles)."""
    assert _find_rotation({"B20": 1.0}, {"B20": 100.0, "B22": 40.0}, {2: 0.01}) is None
