"""Literature sets against published levels, and changes of parametrisation."""
import numpy as np
import pytest

from starkfield import Ion, free_ion
from starkfield.freeion import (apply_ratios, crystal_field, from_orthogonal, hole_conjugate,
                                hosts, ions, literature_set, racah_to_slater, slater_to_racah,
                                to_orthogonal)

# Calculated levels of Carnall et al., J. Chem. Phys. 90, 3443 (1989), as listed in the tests of
# dieke (GPL-3.0); 6113 of Nd is corrected to 6313 there.
CARNALL = {
    "Pr3+": [0.2, 71, 95, 138, 183, 221, 333, 444, 463, 2126, 2158, 2191, 2284, 2290, 2295, 2318,
             2399, 2412, 2438, 2540, 4179, 4200, 4283, 4321, 4384, 4467, 4478, 4496],
    "Nd3+": [5, 48, 153, 304, 513, 1965, 2027, 2070, 2089, 2193, 2226, 3902, 3970, 4033, 4087, 4115,
             4205, 4267, 5804, 5871, 5999, 6163, 6185, 6313, 6445, 6538, 11596, 11638],
    "Er3+": [-22, 27, 92, 176, 193, 289, 375, 420, 6612, 6637, 6686, 6699, 6732, 6771, 6830, 10300,
             10314, 10336, 10351, 10365, 10405],
}


def levels(ion, params, field):
    h = sum(value * ion.operator(name) for name, value in params.items())
    for name, value in field.items():
        k, q = int(name[1]), int(name[2])
        h = h + value * ion.C(k, q)
        if q:
            h = h + (-1) ** q * value * ion.C(k, -q)
    return np.linalg.eigvalsh(h.toarray())


def errors(name, params):
    ion = Ion(name)
    e = levels(ion, params, crystal_field(name))[::2 if ion.n % 2 else 1]
    published = np.array(CARNALL[name], float)
    return (e[:len(published)] - e[0]) - (published - published[0])


@pytest.mark.parametrize("name, tolerance", [("Pr3+", 1.0), ("Nd3+", 2.0), ("Er3+", 1.1)])
def test_carnall_levels(name, tolerance):
    """Same tolerances as dieke's own tests, with our operators."""
    assert np.abs(errors(name, free_ion(name))).max() < tolerance


def test_carnall_needs_the_crosswhite_operators():
    """With the correct M^k, P^k elements the same parameters miss 4I13/2 of Er by over 20 cm^-1."""
    params = {name.replace("_cw", "_soo" if name[0] == "M" else ""): value
              for name, value in free_ion("Er3+").items()}
    assert np.abs(errors("Er3+", params)).max() > 20


def test_every_set_builds_a_hamiltonian():
    assert hosts() == ["LaF3", "LiYF4"] and len(ions("LaF3")) == 13
    for source in hosts():
        assert literature_set(source)["doi"].startswith("10.")
        for name in ions(source):
            ion = Ion(name, basis="multiplet")
            assert free_ion(name, source)["zeta"] > 0
            levels(ion, free_ion(name, source), crystal_field(name, source))
    with pytest.raises(ValueError, match="available"):
        free_ion("Er3+", "water")


def test_liyf4_levels():
    """Measured lowest levels compiled by Cheng et al. (2016), as listed in qlanth (MIT).

    The published sets fit all measured levels of an ion to 10-15 cm^-1 rms, which is the test here:
    a wrong sign or normalisation of any B^k_q gives several tens of cm^-1.
    """
    for name, step, measured in (("Er3+", 2, [0, 17, 28, 57, 255, 290, 320, 355]),
                                 ("Nd3+", 2, [0, 136, 179, 244, 524, 1997, 2040, 2042, 2077]),
                                 ("Ho3+", 1, [0, 0, 7, 23, 48, 57, 72, 72, 213])):
        e = levels(Ion(name), free_ion(name, "LiYF4"), crystal_field(name, "LiYF4"))[::step]
        assert np.std(e[:len(measured)] - measured) < 15, name


def test_ratio_rules():
    p = apply_ratios({"M0_soo": 2.0, "P2": 10.0})
    assert p == pytest.approx({"M0_soo": 2, "M2_soo": 1.12, "M4_soo": 0.62, "P2": 10, "P4": 5,
                               "P6": 1})


def test_racah_parameters():
    """d^2: E(3P) - E(3F) = 15 B; f^2: E(3P) - E(3H) = 42 E3 ... from Racah's term formulas."""
    ion = Ion.shell(2, 2)
    p = racah_to_slater({"B": 1.0, "C": 0.0})
    h = sum(v * ion.operator(k) for k, v in p.items())
    energy = {lab: h[i, i] for i, lab in enumerate(ion.labels)}
    assert energy["3P0"] - energy["3F2"] == pytest.approx(15, abs=1e-12)
    f = Ion.shell(3, 2)
    for racah, h_p, h_f in (({"E1": 0, "E2": 0, "E3": 1.0}, 42, 9), ({"E1": 1.0, "E2": 0, "E3": 0}, 0, 0)):
        h = sum(v * f.operator(k) for k, v in racah_to_slater(racah).items())
        energy = {lab: h[i, i] for i, lab in enumerate(f.labels)}
        assert energy["3P0"] - energy["3H4"] == pytest.approx(h_p, abs=1e-11)
        assert energy["3F2"] - energy["3H4"] == pytest.approx(h_f, abs=1e-11)
    for start in ({"F2": 7e4, "F4": 5e4, "zeta": 1.0}, {"F2": 7e4, "F4": 5e4, "F6": 3e4}):
        assert racah_to_slater(slater_to_racah(start)) == pytest.approx(start, rel=1e-13)


def test_hole_conjugation():
    """Er3+ parameters in f^11 and their conjugates in f^3 give the same levels."""
    p, field = free_ion("Er3+"), crystal_field("Er3+")
    a = levels(Ion.shell(3, 11), p, field)
    b = levels(Ion.shell(3, 3), hole_conjugate(p), hole_conjugate(field))
    assert np.abs((a - a.mean()) - (b - b.mean())).max() < 1e-8
    assert hole_conjugate({"B": 900.0, "C": 3000.0}) == {"B": 900.0, "C": 3000.0}


@pytest.mark.parametrize("n", [3, 6, 11])
def test_orthogonal_parameters(n):
    """The operators of the primed parameters are orthogonal in f^n, and the change is invertible."""
    ion = Ion.shell(3, n, basis="full").configuration
    weight = np.array([lev.degeneracy for lev in ion.levels])
    rows = []
    for name in ("E1p", "E2p", "E3p", "alphap", "betap", "gammap", "T2p", "T3"):
        m = sum(v * ion.scalar(k) for k, v in from_orthogonal({name: 1.0}, n).items() if v)
        m = m - np.eye(len(m)) * (np.diag(m) @ weight) / weight.sum()
        rows.append((m * np.sqrt(weight)[:, None]).ravel())
    x = np.array(rows) / np.linalg.norm(rows, axis=1)[:, None]
    assert np.abs(x @ x.T - np.eye(len(x))).max() < 1e-12
    p = free_ion("Er3+")
    assert from_orthogonal(to_orthogonal(p, n), n) == pytest.approx(p, rel=1e-12)


@pytest.mark.crosscheck
@pytest.mark.parametrize("n", range(2, 13))
def test_laf3_set_against_dieke(n):
    dieke = pytest.importorskip("dieke")
    names = "Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb".split()
    theirs = dieke.readLaF3params(n)
    if "F2" not in theirs:
        pytest.skip("not in dieke's spreadsheet")
    name = names[n - 1] + "3+"
    ours = {**free_ion(name), **crystal_field(name)}
    ours = {k.removesuffix("_cw").upper(): v for k, v in ours.items()}
    theirs = {k: v for k, v in theirs.items() if k not in ("nf", "n", "sigma") and v}
    if name == "Dy3+":
        # dieke's spreadsheet has +590; qlanth and all neighbouring ions have a negative B62
        assert ours["B62"] == -590 and theirs.pop("B62") == 590 and ours.pop("B62")
    assert ours == pytest.approx(theirs)
