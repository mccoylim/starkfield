"""Conventions, units, rotations and standardisation of crystal-field parameters.

``PCF_LAMBDA`` is the table ``LambdaConstants`` of PyCrystalField (GPL-3.0; A. Scheie,
J. Appl. Cryst. 54, 356 (2021), 10.1107/S160057672001554X). The Stevens operators compared with
are those tabulated by M. T. Hutchings, Solid State Phys. 16, 227 (1964).
"""

from math import sqrt

import numpy as np
import pytest

from starkfield.angular import wigner3j, wigner_d
from starkfield.field import (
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
    stevens = convert(params, "wybourne", "stevens", theta=theta)
    h2 = sum(v * stevens_operator(j, int(n[1]), int(n[2:])) for n, v in stevens.items())
    np.testing.assert_allclose(h2, h, atol=1e-13 * np.abs(h).max())


def test_stevens_conversion_with_the_ion_module():
    ion_module = pytest.importorskip("starkfield.ion")
    params = random_params(np.random.default_rng(3))
    for name, level in [("Er3+", None), ("Yb3+", None), ("Nd3+", None), ("Pr3+", "3H4")]:
        ion = ion_module.Ion(name, basis="multiplet", multiplet=level)
        h = sum(component(params, k, q) * ion.C(k, q).toarray()
                for k in (2, 4, 6) for q in range(-k, k + 1))
        stevens = convert(params, "wybourne", "stevens", ion)
        h2 = sum(v * stevens_operator(float(ion.J[0]), int(n[1]), int(n[2:]))
                 for n, v in stevens.items())
        np.testing.assert_allclose(h2, h, atol=1e-13 * np.abs(h).max())


@pytest.mark.parametrize("convention", ["qlanth", "carnall"])
def test_bs_conventions_reproduce_the_hamiltonian(convention):
    j = 7.5
    params = random_params(np.random.default_rng(4))
    other = convert(params, "wybourne", convention)
    h = 0
    for k in (2, 4, 6):
        h = h + other[f"B{k}0"] * tensor(j, k, 0)
        for q in range(1, k + 1):
            first, second = (q, -q) if convention == "qlanth" else (-q, q)
            a, b = tensor(j, k, first), (-1) ** q * tensor(j, k, second)
            h = h + other[f"B{k}{q}"] * (a + b) + 1j * other[f"S{k}{q}"] * (a - b)
    expected = hamiltonian(j, params, {2: 1, 4: 1, 6: 1})
    np.testing.assert_allclose(h, expected, atol=1e-13)


def test_round_trips():
    params = random_params(np.random.default_rng(5))
    context = {"theta": (0.013, -0.00027, 3.1e-6), "rk": (0.6, 1.1, 4.0)}
    conventions = ["wybourne", "qlanth", "carnall", "stevens", "ar", "a"]
    for first in conventions:
        start = convert(params, "wybourne", first, **context)
        for second in conventions:
            there = convert(start, first, second, **context)
            back = convert(there, second, first, **context)
            assert set(back) == set(start)
            for name, value in start.items():
                assert back[name] == pytest.approx(value, rel=1e-13, abs=0), (first, second, name)


def test_ar_values_and_errors():
    assert convert({"A20": 1.0}, "ar", "wybourne") == {"B20": 2.0}
    assert convert({"A20": 1.0}, "a", "wybourne", rk=(3, 1, 1)) == {"B20": 6.0}
    with pytest.raises(ValueError):
        convert({"B20": 1.0}, "wybourne", "stevens")             # no theta
    with pytest.raises(ValueError):
        convert({"B66": 1.0}, "stevens", "wybourne", theta=(1, 1, 0))
    with pytest.raises(ValueError):
        convert({"B24": 1.0}, "wybourne", "ar")                  # q > k
    with pytest.raises(ValueError):
        convert({"B20": 1.0}, "wybourne", "racah")


def test_units():
    assert unit_factor("meV", "cm^-1") == pytest.approx(8.065543937, rel=1e-9)
    assert unit_factor("cm^-1", "K") == pytest.approx(1.438776877, rel=1e-9)
    assert unit_factor("cm^-1", "GHz") == pytest.approx(29.9792458, rel=1e-12)
    assert unit_factor("THz", "GHz") == pytest.approx(1000)
    out = convert({"B20": 1.0}, "wybourne", "wybourne", unit_from="meV", unit_to="K")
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
    assert carnall.to("wybourne").params["B44"] == 1.0
    assert "B44" in cubic.to_text() and "source: example" in cubic.to_text()
    assert r"$B^{4}_{4}$ & 59.7614" in cubic.to_latex()
    assert r"$B_{4}^{4}$" in cubic.to("stevens", theta=(1, 1, 1)).to_latex("meV")
    assert cubic.strength()["S4"] > 0
    assert cubic.rotate((0.1, 0.2, 0.3)).group is None
