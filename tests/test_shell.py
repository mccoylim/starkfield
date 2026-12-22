"""Shell tables: counting, group theory, published values and independent packages.

The crosscheck tests need dieke, or the qlanth data folder given in STARKFIELD_QLANTH.
"""
import ast
import importlib.util
import os
import re
from math import comb, sqrt
from pathlib import Path

import numpy as np
import pytest

import starkfield.shell as shell_module
from starkfield import Ion
from starkfield.shell import Shell

F_TERMS = [1, 1, 7, 17, 47, 73, 119, 119]                 # Nielson and Koster (1963)
F_LEVELS = [1, 2, 13, 41, 107, 198, 295, 327]


@pytest.mark.parametrize("n", range(15))
def test_f_shell_counts(n):
    s, m = Shell(3, n), min(n, 14 - n)
    assert (len(s.terms), len(s.levels)) == (F_TERMS[m], F_LEVELS[m])
    assert s.dim == comb(14, n) == sum(lev.degeneracy for lev in s.levels)


@pytest.mark.parametrize("n, terms", [(1, 1), (2, 5), (3, 8), (4, 16), (5, 16), (8, 5)])
def test_d_shell_counts(n, terms):
    s = Shell(2, n)
    assert len(s.terms) == terms
    assert comb(10, n) == sum(lev.degeneracy for lev in s.levels)


def test_labels_follow_nielson_and_koster():
    """(W)(U) and seniority of some repeated terms, from the published tables."""
    f3 = {t.label: (t.seniority, t.W, t.U) for t in Shell(3, 3).terms}
    assert f3["2H1"] == (3, (2, 1, 0), (1, 1)) and f3["2H2"] == (3, (2, 1, 0), (2, 1))
    assert f3["2F1"] == (1, (1, 0, 0), (1, 0)) and f3["4I"] == (3, (1, 1, 1), (2, 0))
    f7 = {t.label: (t.seniority, t.W, t.U) for t in Shell(3, 7).terms}
    assert f7["2F10"] == (7, (2, 2, 2), (4, 0)) and f7["6P"] == (5, (1, 1, 0), (1, 1))
    assert {t.label: t.seniority for t in Shell(2, 3).terms}["2D1"] == 1


@pytest.mark.parametrize("l, n, label", [(3, 2, "3H4"), (3, 6, "7F0"), (3, 7, "8S7/2"),
                                         (3, 11, "4I15/2"), (2, 2, "3F2"), (2, 8, "3F4")])
def test_hund_ground_level(l, n, label):
    assert Shell(l, n).ground.label == label


def test_level_lookup():
    s = Shell(3, 11)
    assert s.find_level("2H2_11/2") is s.find_level("2H(2)11/2")
    with pytest.raises(ValueError, match=r"2H\(1\)11/2"):
        s.find_level("2H11/2")
    assert s.find_term("2H(2)") is s.find_term("2H2") is not s.find_term("2H1")
    assert s.find_term("4I(1)") is s.find_term("4I1") is s.find_term("4I")
    for label in ("2H(11)", "2H11", "2H", "4I2", "4I11"):
        with pytest.raises(ValueError, match="no term"):
            s.find_term(label)


@pytest.mark.parametrize("n", [2.5, 2 + 1e-3, float("nan"), "3"])
def test_occupation_must_be_an_integer(n):
    with pytest.raises(ValueError, match="integer"):
        Shell(3, n)
    assert Shell(3, 3.0).n == 3


def test_shared_arrays_are_frozen_before_they_are_published():
    """Another thread must never see a writeable cached array."""
    class Watched(dict):
        def __setitem__(self, key, value):
            assert not value.flags.writeable, key
            super().__setitem__(key, value)

        def setdefault(self, key, value=None):
            if key not in self:
                self[key] = value
            return self[key]

    s = Shell(3, 3)
    s._cache = Watched()
    s.reduced("C", 2), s.reduced("W", 1, 1, 0), s.scalar("F2"), s.scalar("E0")
    assert len(s._cache) >= 4
    with pytest.raises(ValueError):
        s.scalar("F2")[0, 0] = 1
    assert not any(m.flags.writeable for m in s._table["ops"].values())


@pytest.mark.parametrize("n", [2, 3, 5, 7, 10])
def test_sum_rule_of_unit_tensors(n):
    """Tr(T^+ T) = Tr(t^+ t) comb(4l, n-1) for T = sum_i t(i) with a traceless one-electron t."""
    s = Shell(3, n)
    for k in range(1, 7):
        x = sqrt(2 / (2 * k + 1)) * s.term_reduced(0, k)
        expected = 2 * comb(12, n - 1)                    # 2: spin; one-electron sum is 1 per spin
        assert np.sum(x * x) == pytest.approx(expected, rel=1e-12)
    for kappa, k in [(1, 0), (1, 1), (1, 4)]:
        x = s.term_reduced(kappa, k)
        assert np.sum(x * x) == pytest.approx((2 * kappa + 1) * (2 * k + 1) * comb(12, n - 1),
                                              rel=1e-12)


def test_electrostatic_energies():
    """Closed forms: d^2 terms (Condon and Shortley) and f^2 terms, relative to another term."""
    def energy(s, label, k):
        lev = next(v for v in s.levels if v.term.label == label)
        return s.scalar(f"F{k}")[lev.index, lev.index]

    d2 = Shell(2, 2)
    # subscripted: 3F = -8 F2 - 9 F4, 3P = 7 F2 - 84 F4, 1S = 14 F2 + 126 F4; D = 49, 441
    for label, a, b in [("3F", -8, -9), ("3P", 7, -84), ("1S", 14, 126), ("1D", -3, 36),
                        ("1G", 4, 1)]:
        assert energy(d2, label, 2) == pytest.approx(a / 49, abs=1e-14)
        assert energy(d2, label, 4) == pytest.approx(b / 441, abs=1e-14)
    f2 = Shell(3, 2)
    # 3H = -25 F2 - 51 F4 - 13 F6, 3F = -10 F2 - 33 F4 - 286 F6, 1S = 60 F2 + 198 F4 + 1716 F6
    for label, values in [("3H", (-25, -51, -13)), ("3F", (-10, -33, -286)),
                          ("1S", (60, 198, 1716))]:
        for k, x, d in zip((2, 4, 6), values, (225, 1089, 184041 / 25)):
            assert energy(f2, label, k) == pytest.approx(x / d, abs=1e-13)


def test_spin_spin_against_the_magnetic_dipole_interaction():
    """The M0 part of H_ss, with its sign, from two electrons in the product space f x f.

    H_ss = alpha^2 [s1.s2 - 3 (s1.n)(s2.n)] / r12^3 (atomic units). To lowest order in r< / r> the
    direction n is that of the outer electron, so with M0 = (alpha^2 / 8) <1 / r>^3>
    H_ss = 4 M0 sum_i [s1.s2 - 3 (s1.n_i)(s2.n_i)], each electron being the outer one half the time.
    """
    f = Ion.shell(3, 1)
    s = [f.operator("S" + a).toarray() for a in "xyz"]
    c = {q: f.C(2, q).toarray() for q in range(-2, 3)}
    # n_a n_b - delta_ab / 3 from C^2_q: x^2 - y^2, xy, xz, yz and z^2
    diff, zz = (c[2] + c[-2]) / np.sqrt(6), c[0] / 3
    xy = (c[2] - c[-2]) / np.sqrt(6) / 1j
    xz, yz = (c[-1] - c[1]) / np.sqrt(6), 1j * (c[-1] + c[1]) / np.sqrt(6)
    nn = [[diff - zz, xy, xz], [xy, -diff - zz, yz], [xz, yz, 2 * zz]]
    # sum_i over the outer electron; s_a commutes with n_a n_b
    h = sum(-12 * (np.kron(s[a] @ nn[a][b], s[b]) + np.kron(s[a], s[b] @ nn[a][b]))
            for a in range(3) for b in range(3))
    size = f.dim
    pairs = [(i, j) for i in range(size) for j in range(i)]
    basis = np.zeros((size * size, len(pairs)))
    for column, (i, j) in enumerate(pairs):
        basis[i * size + j, column], basis[j * size + i, column] = np.sqrt(0.5), -np.sqrt(0.5)
    expected = np.linalg.eigvalsh(basis.T @ h @ basis)
    f2 = Ion.shell(3, 2)
    spin_spin = (f2.operator("M0") - f2.operator("M0_soo")).toarray()
    assert np.abs(expected).max() > 3 and expected[0] != pytest.approx(-expected[-1], rel=0.1)
    assert np.linalg.eigvalsh(spin_spin) == pytest.approx(expected, abs=1e-12)
    level = f2.configuration.find_level("3P0").index
    assert f2.configuration.scalar("M0_ss")[level, level] == pytest.approx(-4, abs=1e-12)


@pytest.mark.parametrize("l, n", [(3, 3), (3, 6), (3, 11), (2, 4)])
def test_spin_orbit_lande_rule(l, n):
    """Diagonal elements of the ground term follow (zeta / 2S)(+-) [J(J+1)-L(L+1)-S(S+1)]/2."""
    s = Shell(l, n)
    zeta, sign = s.scalar("zeta"), -1 if n > 2 * l + 1 else 1
    for lev in s.levels:
        if lev.term is s.ground.term:
            x = (lev.J * (lev.J + 1) - lev.L * (lev.L + 1) - lev.S * (lev.S + 1)) / 2
            assert zeta[lev.index, lev.index] == pytest.approx(sign * x / (2 * lev.S), abs=1e-12)


def test_three_body_operators_are_orthogonal():
    """Judd and Suskin's operators are orthogonal to each other and to e3 in every f^n."""
    names = ["T2p", "T3", "T4", "T6", "T7", "T8", "T12", "T14", "T15", "T16", "T17", "T18", "T19"]
    for n in (3, 5, 7, 9):
        s = Shell(3, n)
        weight = np.sqrt([lev.degeneracy for lev in s.levels])[:, None]
        e3 = sum(c * s.scalar(f"F{k}") for k, c in shell_module._E3.items())
        x = np.array([(weight * m).ravel() for m in [e3] + [s.scalar(name) for name in names]])
        x /= np.linalg.norm(x, axis=1)[:, None]
        assert np.abs(x @ x.T - np.eye(len(x))).max() < 1e-12


# ------------------------------------------------------------ rebuilding from determinants
def builder():
    path = Path(__file__).parents[1] / "tools" / "build_tables.py"
    if not path.exists():
        pytest.skip("tools/ is not part of this installation")
    spec = importlib.util.spec_from_file_location("build_tables", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def direct_shell(tools, l, n, folder):
    """Shell of l^n, n > 2l + 1, built from its own determinants instead of the conjugate shell."""
    path = tools.save(l, n, folder)
    with np.load(path) as data:
        raw = {key: data[key] for key in data.files}
    s = Shell(l, n)
    fresh = Shell.__new__(Shell)
    fresh.__dict__.update(s.__dict__)
    two_s, big_l = raw["two_s"].astype(int), raw["big_l"].astype(int)
    parity = 1 - 2 * (((two_s[:, None] - two_s) // 2 + big_l[:, None] - big_l) % 2)
    ops, start = {}, 0
    for key, count in zip(raw["names"], raw["counts"]):
        i, j, x = (raw[c][start:start + count] for c in ("rows", "cols", "values"))
        start += count
        ops[str(key)] = m = np.zeros((len(two_s),) * 2)
        m[j, i] = x if key[0] in "FT" else parity[j, i] * x
        m[i, j] = x
    fresh._table = {**raw, "ops": ops}
    fresh.conjugate, fresh._cache = False, {}
    return fresh


@pytest.mark.parametrize("l, n", [(2, 7), (3, 11), (3, 12)])
def test_hole_rules_against_direct_construction(l, n, tmp_path):
    """The sign rules for n > 2l + 1 give the spectra of the real n-electron operators."""
    direct, ours = direct_shell(builder(), l, n, tmp_path), Shell(l, n)
    names = [x for x in ours.scalar_names if x != "E0" and not x.endswith("_cw")]
    rng = np.random.default_rng(1)
    for chosen in [names] + [[x] for x in names]:
        c = rng.standard_normal(len(chosen))
        a, b = (np.linalg.eigvalsh(sum(x * s.scalar(k) for x, k in zip(c, chosen)))
                for s in (direct, ours))
        shift = a - b
        # only the F^k may differ, by a constant
        assert np.ptp(shift) < 1e-10, chosen
        if not any(x[0] == "F" for x in chosen):
            assert abs(shift).max() < 1e-10, chosen
    for kind in [("L",), ("S",), ("C", 2), ("W", 1, 2, 1), ("W", 1, 3, 2)]:
        a, b = (np.linalg.svd(s.reduced(*kind), compute_uv=False) for s in (direct, ours))
        assert np.abs(a - b).max() < 1e-10, kind


@pytest.mark.slow
def test_shipped_tables_are_reproducible(tmp_path):
    tools = builder()
    for letter, l, n in [("p", 1, 3), ("d", 2, 5), ("f", 3, 4), ("f", 3, 6)]:
        new = np.load(tools.save(l, n, tmp_path))
        old = np.load(tools.ROOT / "src/starkfield/data" / f"shell_{letter}{n}.npz")
        for key in old.files:
            same = new[key] == old[key] if new[key].dtype.kind == "U" else np.isclose(
                new[key], old[key], rtol=0, atol=1e-11)
            assert np.all(same), key


# ------------------------------------------------------------ comparison with other packages
def unit_tensor(s, k):
    """<alpha S L||U^k||alpha' S L'> reduced in L only, as tabulated by Nielson and Koster."""
    return (sqrt(2 / (2 * k + 1)) * s.term_reduced(0, k)
            / np.sqrt([2 * t.S + 1 for t in s.terms]))


def align(s, theirs, extra=()):
    """Orthogonal G with ours = G theirs G^T: term signs, and rotations of repeated (W)(U) pairs.

    Found from U^2, U^4, U^6; signs that these leave open from the term matrices in ``extra``
    [(ours, theirs)].
    """
    size, ours = len(s.terms), {k: unit_tensor(s, k) for k in (2, 4, 6)}
    ro, rt = np.eye(size), np.eye(size)
    probe = np.array([1 + .7 * t.L + .13 * t.L ** 2 + 3 * t.U[0] + 1.7 * t.U[1] + 5 * t.W[0]
                      + 2.2 * t.W[1] + .9 * t.W[2] for t in s.terms])
    groups = {}
    for t in s.terms:
        groups.setdefault((t.S, t.L, t.W, t.U), []).append(t.index)
    for g in groups.values():
        if len(g) > 1:
            vectors = []
            for u in (ours, theirs):
                m = sum(w * (u[k][g] * probe) @ u[k][g].T for k, w in ((2, 1), (4, .37), (6, .21)))
                vectors.append(np.linalg.eigh(m)[1])
            ro[np.ix_(g, g)], rt[np.ix_(g, g)] = vectors
    pairs = ([(ro.T @ ours[k] @ ro, rt.T @ theirs[k] @ rt) for k in ours]
             + [(ro.T @ a @ ro, rt.T @ b @ rt) for a, b in extra])
    sign = np.zeros(size)
    for root in range(size):
        if sign[root]:
            continue
        sign[root], stack = 1, [root]
        while stack:
            i = stack.pop()
            for a, b in pairs:
                for j in np.flatnonzero((np.abs(a[i]) > 1e-3) & (sign == 0)):
                    if abs(b[i, j]) > 1e-3:
                        sign[j] = sign[i] * np.sign(a[i, j] * b[i, j])
                        stack.append(j)
    return ro @ np.diag(sign) @ rt.T


# Entries of dieke's Crosswhite tables that differ from ours by more than their rounding, after
# the errors of Chen et al. (2008) have been put in on our side ("_cw" operators).
# In f^6 the sign of 1S3 in the T_i is opposite to that in all other operators. The zeta entry of
# f^5 (2G2 with itself) is only a rounding-size error: 4e-5, just above the tables' own rounding.
DIEKE_ERRORS = {
    3: {"T7": {("2L", "2L")}},
    5: {"zeta": {("2G2", "2G2")}},
    6: {"T2": {("1S2", "1S3")}, "T3": {("1S1", "1S3")}, "T6": {("1S2", "1S3")},
        "T7": {("1S3", "1S4")}, "T4": {("1S3", "1S4"), ("1Q", "1Q")}},
    7: {"T2": {("2F2", "2F3"), ("2F2", "2F8"), ("2F3", "2F4"), ("2F3", "2F6"), ("2F4", "2F8"),
               ("2F6", "2F8")},
        "T3": {("2F1", "2F8")},
        "T4": {("2F3", "2F9"), ("2F10", "2F3"), ("2F5", "2F8"), ("2F7", "2F8")},
        "T6": {("2F2", "2F3"), ("2F4", "2F8"), ("2F6", "2F8")},
        "T7": {("2F3", "2F9"), ("2F10", "2F3"), ("2F5", "2F8"), ("2F7", "2F8")}},
}
DIEKE_ERRORS[8] = {**DIEKE_ERRORS[6], "T2": {("1S2", "1S3"), ("3N", "3N"), ("3O", "3O")}}
DIEKE_ERRORS[9], DIEKE_ERRORS[11] = DIEKE_ERRORS[5], DIEKE_ERRORS[3]
# rounding of the tables (absolute, matrix elements up to about 40)
DIEKE_ROUNDING = {2: 1.1e-5, 3: 1e-5, 4: 1e-5, 5: 3e-5, 6: 4e-4, 7: 4e-4}
GREEK = {"ZETA": "zeta", "ALPHA": "alpha", "BETA": "beta", "GAMMA": "gamma"}


@pytest.mark.crosscheck
@pytest.mark.parametrize("n", range(2, 13))
def test_free_ion_hamiltonian_against_dieke(n):
    """Every operator element by element, then the spectrum of a random free-ion Hamiltonian."""
    with np.errstate():                                   # dieke sets np.seterr(all="raise")
        dieke = pytest.importorskip("dieke")
    m = min(n, 14 - n)
    s = Shell(3, n)
    levels, matrices, terms, uk, _ = dieke.read_crosswhite(n)
    index = {t.label: t.index for t in s.terms}

    def term_of(label):                                  # '2 2H' -> 2H2, '0 2F' -> 2F10
        full = label[2:4] + ("10" if label[0] == "0" else label[0])
        return index.get(full, index.get(label[2:4]))

    big_l = np.array([t.L for t in s.terms])
    parity = (-1.0) ** (big_l[:, None] - big_l)
    order, theirs = [term_of(t) for t in terms], {}
    for i, k in enumerate((2, 4, 6)):
        x = np.zeros((len(s.terms),) * 2)
        x[np.ix_(order, order)] = uk[i]
        theirs[k] = np.where(np.abs(x) >= np.abs(x.T), x, parity * x.T)

    # permute dieke's levels into our order
    position = {(lev.term.index, lev.J): lev.index for lev in s.levels}
    perm = np.array([position[term_of(x), dieke.JfromLevelLabel(x)] for x in levels])
    data = {}
    for name, matrix in matrices.items():
        if name != ".01ALPH":
            x = np.zeros((len(levels),) * 2)
            x[np.ix_(perm, perm)] = matrix.toarray()
            data[GREEK.get(name, name)] = x
    # signs that U^k leaves open (different S, isolated 1S) from spin-orbit coupling
    where = np.array([lev.term.index for lev in s.levels])

    ours_zeta = s.scalar("zeta")
    g = align(Shell(3, m), theirs)
    big = np.array([[g[a.term.index, b.term.index] * (a.J == b.J) for b in s.levels]
                    for a in s.levels])
    turned = big @ data["zeta"] @ big.T
    spin = np.array([lev.S for lev in s.levels])
    spins = sorted(set(spin))
    # first whole spin sectors against the next lower one, then single terms against all others
    groups = [(np.flatnonzero(spin == b), np.flatnonzero(spin == a))
              for a, b in zip(spins, spins[1:])]
    groups += [(np.flatnonzero(where == t.index), np.flatnonzero(where != t.index))
               for t in s.terms]
    for mine, rest in groups:
        if np.sum((turned * ours_zeta)[np.ix_(mine, rest)]) < -1e-6:
            g[np.unique(where[mine])] *= -1
            turned[mine] *= -1
            turned[:, mine] *= -1
    big = np.array([[g[a.term.index, b.term.index] * (a.J == b.J) for b in s.levels]
                    for a in s.levels])

    rng = np.random.default_rng(n)
    total_ours, total_theirs, size, found = 0, 0, 0, {}
    assert set(data) >= {"F2", "F4", "F6", "zeta", "alpha", "beta", "gamma", "M0", "P6"}
    for name, x in data.items():
        y = s.scalar(name + "_cw" if name[0] in "MP" else name)
        y = big.T @ y @ big                               # into dieke's phases
        if name in ("F2", "F4", "F6", "alpha", "beta", "gamma"):
            y = y + np.eye(len(y)) * np.median(np.diag(x - y))       # dieke's are traceless
        wrong = np.abs(x - y) > DIEKE_ROUNDING[m]
        if wrong.any():
            found[name] = {tuple(sorted((s.levels[i].term.label, s.levels[j].term.label)))
                           for i, j in np.argwhere(wrong)}
        c = rng.standard_normal() / max(1, np.abs(y).max())
        total_ours, total_theirs = total_ours + c * y, total_theirs + c * np.where(wrong, y, x)
        size += abs(c)
    assert found == DIEKE_ERRORS.get(n, {})
    a, b = np.linalg.eigvalsh(total_ours), np.linalg.eigvalsh(total_theirs)
    assert np.abs(a - b).max() < (5e-6 if m < 5 else 5e-5) * np.abs(a).max()


def _qlanth_folder():
    folder = os.environ.get("STARKFIELD_QLANTH")
    if not folder:
        pytest.skip("set STARKFIELD_QLANTH to the data folder of qlanth")
    return Path(folder)


def _evaluate(text, names):
    """Value of a Mathematica expression made of numbers, Sqrt, + - * / ^ and symbols."""
    text = text.replace("Sqrt[", "sqrt(").replace("]", ")").replace("^", "**").replace("\n", " ")

    def go(x):
        if isinstance(x, ast.Constant):
            return x.value
        if isinstance(x, ast.Name):
            return names.get(x.id, 0.0)
        if isinstance(x, ast.UnaryOp):
            return -go(x.operand)
        if isinstance(x, ast.Call) and x.func.id == "sqrt":
            return sqrt(go(x.args[0]))
        if isinstance(x, ast.BinOp):
            a, b = go(x.left), go(x.right)
            return {ast.Add: lambda: a + b, ast.Sub: lambda: a - b, ast.Mult: lambda: a * b,
                    ast.Div: lambda: a / b, ast.Pow: lambda: a ** b}[type(x.op)]()
        raise ValueError(text)

    return go(ast.parse(f"({text.strip()})", mode="eval").body)


def _association(text):
    """[(key parts, value text)] of '{a, b} -> x, ...'."""
    found = re.findall(r"\{([^{}]*)\}\s*->\s*([^{}|]*?)(?=,\s*\{|\|>)", text)
    return [([p.strip().strip('"') for p in key.split(",")], value) for key, value in found]


@pytest.mark.crosscheck
@pytest.mark.parametrize("n", range(2, 8))
def test_term_tables_against_qlanth(n):
    """U^k, V^(11), F^k, spin-other-orbit + P^k, spin-spin and T_i, all from fractional parentage."""
    folder, s = _qlanth_folder(), Shell(3, n)
    index, size = {t.label: t.index for t in s.terms}, len(s.terms)
    ops = s._table["ops"]

    def read(file, where, bra, names={}):
        out = np.zeros((size, size))
        for key, value in _association((folder / file).read_text()):
            if int(key[0]) == n and where(key):
                out[index[key[bra]], index[key[bra + 1]]] = _evaluate(value, names)
        return out

    theirs = {k: read("ReducedUkTable.m", lambda key, k=k: int(key[4]) == k, 2) for k in (2, 4, 6)}
    v11 = sqrt(6) * read("ReducedV1kTable.m", lambda key: int(key[3]) == 1, 1)
    g = align(s, theirs, [(ops["W11"], v11)])

    def check(ours, table):
        assert np.abs(ours - g @ table @ g.T).max() < 1e-10

    for k in theirs:
        check(unit_tensor(s, k), theirs[k])
    check(ops["W11"], v11)
    everything = lambda key: True                          # noqa: E731
    for k in (2, 4, 6):
        # theirs contain the constant that makes the operator traceless
        x = g @ read("ElectrostaticTable.m", everything, 1, {f"F{k}": 1.0}) @ g.T - ops[f"F{k}"]
        assert np.abs(x - x[0, 0] * np.eye(size)).max() < 1e-10
    prescale = {"P2": 1 / 225, "P4": 1 / 1089, "P6": 25 / 184041}
    for name in ("M0", "M2", "M4", "P2", "P4", "P6"):
        check(ops[name + ":1"], read("ReducedSOOandECSOLSTable.m", everything, 1,
                                     {name: prescale.get(name, 1.0)}))
        if name[0] == "M":
            check(ops[name + ":2"], read("ReducedT22Table.m", everything, 1, {name: 1.0}))
    if n >= 3:
        text = (folder / "ThreeBodyTables.m").read_text()
        text = text[text.index(f"{n} -> <|T2 ->"):]
        for name in ("T2", "T2p", "T3", "T4", "T6", "T7", "T8", "T12", "T14", "T15", "T16", "T17",
                     "T18", "T19"):
            table = np.zeros((size, size))
            body = re.search(rf"\b{name} -> <\|(.*?\|>)", text, re.S)[1]
            for (bra, ket), value in _association(body):
                table[index[bra], index[ket]] = _evaluate(value, {"t2Switch": 1.0})
            check(ops[name], table)
