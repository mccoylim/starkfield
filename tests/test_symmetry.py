"""Point groups against standard group theory and independent diagonalisation.

Stark-level counts: W. A. Runciman, Philos. Mag. 1, 1075 (1956), 10.1080/14786435608238189;
C. Gorller-Walrand and K. Binnemans, Handbook Phys. Chem. Rare Earths 23, 121 (1996),
10.1016/S0168-1273(96)23006-5.
The table ``QLANTH`` is transcribed from qlanth (MIT licence),
data/crystalFieldFunctionalForms.m, after Benelli and Gatteschi, *Introduction to Molecular
Magnetism* (Wiley, 2015), table 3.3, 10.1002/9783527690541.
"""

import itertools
from collections import Counter

import numpy as np
import pytest

from starkfield._rotations import block_diagonal, su2_from_rotation, wigner_d_su2
from starkfield.angular import wigner3j
from starkfield.field import convert, rotate
from starkfield.symmetry import (
    HERMANN_MAUGUIN,
    PointGroup,
    _commutant,
    _key,
    canonical_name,
    parse_param,
)

SYSTEMS = {
    "cubic": "T Th O Td Oh",
    "hexagonal": "C6 C3h C6h D6 C6v D3h D6h",
    "trigonal": "C3 C3i D3 C3v D3d",
    "tetragonal": "C4 S4 C4h D4 C4v D2d D4h",
    "low": "C1 Ci C2 Cs C2h D2 C2v D2h",
}
GROUPS = [g for names in SYSTEMS.values() for g in names.split()]

# Number of Stark levels for J = 0..8 and J = 1/2..17/2
INTEGER_J = {
    "cubic": [1, 1, 2, 3, 4, 4, 6, 6, 7],
    "hexagonal": [1, 2, 3, 5, 6, 7, 9, 10, 11],
    "trigonal": [1, 2, 3, 5, 6, 7, 9, 10, 11],
    "tetragonal": [1, 2, 4, 5, 7, 8, 10, 11, 13],
    "low": [1, 3, 5, 7, 9, 11, 13, 15, 17],
}
HALF_J = {"cubic": [1, 1, 2, 3, 3, 4, 5, 5, 6], "other": [1, 2, 3, 4, 5, 6, 7, 8, 9]}
F11_GROUPS = ["D2d", "S4", "D3h", "C3v", "Oh", "Td", "T", "C2v", "C1"]


def system(group):
    return next(name for name, members in SYSTEMS.items() if group in members.split())


def shell_j_values(ell, n):
    """J of every level of l^n, from counting Slater determinants."""
    orbitals = [2 * ml + ms for ml in range(-ell, ell + 1) for ms in (-1, 1)]  # 2 m_j
    count = Counter(sum(c) for c in itertools.combinations(orbitals, n))
    return [tm / 2 for tm in sorted(count, reverse=True) if tm >= 0
            for _ in range(count[tm] - count.get(tm + 2, 0))]


def test_all_32_groups_and_names():
    assert sorted(GROUPS) == sorted(HERMANN_MAUGUIN) and len(GROUPS) == 32
    for name, hm in HERMANN_MAUGUIN.items():
        assert canonical_name(hm) == canonical_name(name.upper()) == name
    assert [canonical_name(n) for n in ("c1h", "S2", "s6", "d2d")] == ["Cs", "Ci", "C3i", "D2d"]
    with pytest.raises(ValueError):
        PointGroup("D5h")
    with pytest.raises(ValueError):
        PointGroup("D2d", setting="y")


def test_hermann_mauguin_symbols_keep_the_orientation():
    """The second position of the symbol is the x direction (International Tables A): "2" for a
    two-fold axis along x, "m" for a mirror normal to x. xyz-type functions tell them apart."""
    x = np.array([1.0, 0, 0])
    for symbol, two_fold, odd in [("-42m", True, "B32i"), ("-4m2", False, "B32"),
                                  ("-62m", True, "B33"), ("-6m2", False, "B33i")]:
        g = PointGroup(symbol)
        assert g.hm == symbol
        has_axis = any(np.allclose(op @ x, x) and np.linalg.det(op) > 0
                       for op in g.operations[1:])
        has_mirror = any(np.allclose(op, np.diag([-1, 1, 1])) for op in g.operations)
        assert (has_axis, has_mirror) == (two_fold, not two_fold), symbol
        assert [n for n in g.allowed_parameters(3, odd=True) if n[1] == "3"] == [odd]
    assert PointGroup("D2d", "mirror").hm == "-4m2" and PointGroup("D3h").hm == "-62m"
    assert PointGroup("-4m2", "mirror").setting == "mirror"
    for symbol, setting in [("-42m", "mirror"), ("-62m", "y")]:
        with pytest.raises(ValueError, match="orientation"):
            PointGroup(symbol, setting)
    with pytest.raises(ValueError, match="mm2"):             # its two-fold axis is along x
        PointGroup("2mm")


@pytest.mark.parametrize("name", GROUPS)
def test_group_structure(name):
    orders = dict(zip(HERMANN_MAUGUIN, [1, 2, 2, 2, 4, 4, 4, 8, 4, 4, 8, 8, 8, 8, 16, 3, 6, 6, 6,
                                        12, 6, 6, 12, 12, 12, 12, 24, 12, 24, 24, 24, 48]))
    g = PointGroup(name)
    assert g.order == orders[name]
    assert sum(len(c) for c in g.classes) == g.order
    assert sum(i.dim**2 for i in g.irreps) == 2 * g.order
    assert sum(i.dim**2 for i in g.irreps if not i.spinor) == g.order
    assert len([i for i in g.irreps if not i.spinor]) == len(g.classes)


def test_labels():
    labels = {name: {i.label for i in PointGroup(name).irreps} for name in ("Oh", "D3h", "C3v")}
    assert {"A1g", "A2g", "Eg", "T1u", "T2u", "E1/2g", "E5/2g", "F3/2u"} <= labels["Oh"]
    assert labels["D3h"] == {"A1'", "A2'", "E'", "A1''", "A2''", "E''", "E1/2", "E3/2", "E5/2"}
    assert labels["C3v"] == {"A1", "A2", "E", "E1/2", "1E3/2", "2E3/2"}
    bethe = {i.label: i.bethe for i in PointGroup("O").irreps}
    assert bethe == {"A1": "Gamma1", "A2": "Gamma2", "E": "Gamma3", "T1": "Gamma4",
                     "T2": "Gamma5", "E1/2": "Gamma6", "E5/2": "Gamma7", "F3/2": "Gamma8"}


def spinor_counts(g, orbital):
    """How often each spinor irrep occurs in orbital x spin 1/2; ``orbital(op)`` is the character
    of the orbital functions under the full operation, reflections included. The two double-group
    elements over one operation contribute equally, so one of them is enough."""
    counts = {}
    for irrep in (i for i in g.irreps if i.spinor):
        overlap = sum(np.conj(irrep.characters[g._element(op)]) * orbital(op)
                      * np.trace(su2_from_rotation(np.linalg.det(op) * op)) for op in g.operations)
        counts[irrep.label] = int(round((overlap / g.order).real))
    return {label: n for label, n in counts.items() if n}


@pytest.mark.parametrize("name", GROUPS)
def test_labels_of_odd_states(name):
    """One p electron: (x, y, z) transform with the matrix of the operation itself, so p x spin
    contains J = 1/2 and 3/2 of an odd shell; J = 1/2 alone is (sigma.r)|s>, i.e. spin 1/2 times
    the pseudoscalar det(g). An s electron gives the even J = 1/2."""
    g = PointGroup(name)
    p = Counter(g.multiplicities(0.5, parity=-1)) + Counter(g.multiplicities(1.5, parity=-1))
    assert p == spinor_counts(g, np.trace)
    assert g.multiplicities(0.5, parity=-1) == spinor_counts(g, np.linalg.det)
    assert g.multiplicities(0.5) == spinor_counts(g, lambda op: 1.0)
    for j in (2, 3.5):                       # parity changes labels, not the number of levels
        assert Counter((n, d) for _, n, d in g.level_irreps(j)) == Counter(
            (n, d) for _, n, d in g.level_irreps(j, parity=-1))


def test_published_labels_of_odd_shells():
    """Zinc blende (T_d): the s-like conduction band is Gamma6 (E1/2), the p-like valence band
    splits into Gamma8 (F3/2, J = 3/2) and Gamma7 (E5/2, J = 1/2): G. Dresselhaus, Phys. Rev. 100,
    580 (1955), 10.1103/PhysRev.100.580. In D2d z is B2 and det(g) is B1; E1/2 x B1 = E3/2, so
    the p-like J = 1/2 is E3/2. In O_h every state of an odd shell is u."""
    td, d2d = PointGroup("Td"), PointGroup("D2d")
    assert td.multiplicities(0.5) == {"E1/2": 1}
    assert td.multiplicities(0.5, parity=-1) == {"E5/2": 1}
    assert td.multiplicities(1.5, parity=-1) == {"F3/2": 1}
    assert d2d.multiplicities(0.5, parity=-1) == {"E3/2": 1}
    assert d2d.multiplicities(0, parity=-1) == {"B1": 1}
    with pytest.raises(ValueError, match="parity"):
        d2d.multiplicities(0.5, parity=0)


def test_shell_parity_comes_from_the_ion():
    from starkfield import Ion

    def sizes(group, ion, **kw):
        return {b.irrep: b.size for b in PointGroup(group).adapted_basis(ion, **kw).blocks}

    p1 = Ion.shell(1, 1)                                                 # J = 1/2 and 3/2
    assert sizes("Td", p1) == {"E5/2": 1, "F3/2": 1}
    assert sizes("Td", p1, parity=1) == {"E1/2": 1, "F3/2": 1}
    assert sizes("Oh", Ion("Yb3+")) == {"E1/2u": 1, "E5/2u": 2, "F3/2u": 2}
    assert all("g" in label for ion in ("Pr3+", "Cr3+") for label in sizes("Oh", Ion(ion)))
    # Yb3+ in D2d: 7/2 and 5/2 give 4 + 3 doublets; the even labels are exchanged
    odd, even = sizes("D2d", Ion("Yb3+")), sizes("D2d", [3.5, 2.5])
    assert (odd["E1/2"], odd["E3/2"]) == (even["E3/2"], even["E1/2"]) == (4, 3)


@pytest.mark.parametrize("parity", [1, -1])
@pytest.mark.parametrize("name", GROUPS)
def test_blocks_transform_as_their_label(name, parity):
    """Character of every block under the full operations, det(g)^p D^J(g)."""
    g = PointGroup(name)
    js = [2.5, 3, 4, 7.5]
    blocks = g.adapted_basis(js, parity=parity).blocks
    characters = {i.label: i.characters for i in g.irreps}
    for op in g.operations:
        det = round(np.linalg.det(op))
        u = su2_from_rotation(det * op)
        full = block_diagonal([(det if parity < 0 else 1) * wigner_d_su2(j, u) for j in js])
        for b in blocks:
            trace = sum((v.conj().T @ full @ v).trace() for v in b.rows)
            assert trace == pytest.approx(b.size * characters[b.irrep][g._element(op)], abs=1e-9)
    firsts = [b.irrep[0] for i, b in enumerate(blocks) if b.partner > i]
    assert set(firsts) <= {"1"}


@pytest.mark.parametrize("name", GROUPS)
def test_stark_counts(name):
    g = PointGroup(name)
    assert [g.stark_count(j) for j in range(9)] == INTEGER_J[system(name)]
    half = HALF_J["cubic" if system(name) == "cubic" else "other"]
    assert [g.stark_count(j + 0.5) for j in range(9)] == half


@pytest.mark.parametrize("name", GROUPS)
def test_levels_of_a_random_invariant_matrix(name):
    """Independent of the characters: count the degeneracies numerically."""
    g = PointGroup(name)
    for tj in range(18):
        e = np.linalg.eigvalsh(g.invariant_matrices([tj / 2], 1, seed=tj)[0])
        breaks = np.flatnonzero(np.diff(e) > 1e-8) + 1
        found = Counter(len(c) for c in np.split(e, breaks))
        expected = Counter()
        for _, n, degeneracy in g.level_irreps(tj / 2):
            expected[degeneracy] += n
        assert found == expected, (name, tj / 2)


# ---------------------------------------------------------------- allowed parameters

_C1 = "B02 B04 B06 B12 B14 B16 B22 B24 B26 B34 B36 B44 B46 B56 B66 " \
      "S14 S16 S22 S24 S26 S34 S36 S44 S46 S56 S66"
QLANTH = {   # names are B_qk (real part) and S_qk (imaginary part), q before k
    "C1 Ci": _C1,
    "Cs C2 C2h": "B02 B04 B06 B22 B24 B26 B44 B46 B66 S24 S26 S44 S46 S66",
    "C2v D2 D2h": "B02 B04 B06 B22 B24 B26 B44 B46 B66",
    "S4 C4 C4h": "B02 B04 B06 B44 B46 S46",
    "D2d C4v D4 D4h": "B02 B04 B06 B44 B46",
    "C3 C3i": "B02 B04 B06 B34 B36 B66 S36 S66",
    "C3v D3 D3d": "B02 B04 B06 B34 B36 B66",
    "C3h D3h C6 C6h C6v D6 D6h": "B02 B04 B06 B66",
    "T Th Td O Oh": "B04 B06 B44 B46",
}


def qlanth_names(group):
    text = next(v for k, v in QLANTH.items() if group in k.split())
    return {f"B{n[2]}{n[1]}{'i' if n[0] == 'S' else ''}" for n in text.split()}


@pytest.mark.parametrize("name", GROUPS)
def test_allowed_parameters_against_qlanth(name):
    """Equal after removing the axis-fixing parameters, except two documented cases."""
    g = PointGroup(name)
    removable = set(g.free_parameters()) - set(g.free_parameters(fix_axes=True))
    ours = set(g.allowed_parameters()) - removable
    theirs = qlanth_names(name)
    extra, missing = ours - theirs, theirs - ours
    if name in ("T", "Th"):      # qlanth lacks the second sixth-rank invariant
        assert (extra, missing) == ({"B62", "B66"}, set())
    elif name in ("C1", "Ci"):   # qlanth removes only B21i of the three axis parameters
        assert (extra, missing) == (set(), {"B21", "B22i"})
        assert set(g.allowed_parameters()) - theirs == {"B21i"}
    else:
        assert (extra, missing) == (set(), set())


def test_odd_ranks():
    oh = PointGroup("Oh")
    assert oh.allowed_parameters(7, odd=True) == oh.allowed_parameters(7)
    d2d = PointGroup("D2d").allowed_parameters(7, odd=True)
    assert [n for n in d2d if parse_param(n)[0] % 2] == ["B32i", "B52i", "B72i", "B76i"]
    mirror = PointGroup("D2d", "mirror").allowed_parameters(7, odd=True)
    assert [n for n in mirror if parse_param(n)[0] % 2] == ["B32", "B52", "B72", "B76"]
    assert [n for n in PointGroup("Td").allowed_parameters(5, odd=True)
            if n.startswith("B3")] == ["B32i"]


def test_cubic_ties_match_lea_leask_wolf_and_takegahara():
    """K. R. Lea, M. J. M. Leask, W. P. Wolf, J. Phys. Chem. Solids 23, 1381 (1962),
    10.1016/0022-3697(62)90192-0: B4 (O40 + 5 O44) + B6 (O60 - 21 O64). K. Takegahara,
    H. Harima, A. Yanase, J. Phys. Soc. Jpn. 70, 1190 (2001), 10.1143/JPSJ.70.1190: T_h adds
    B6t (O62 - O66)."""
    for name in ("O", "Td", "Oh", "T", "Th"):
        ties = PointGroup(name).constraints()
        assert ties["B44"]["B40"] == pytest.approx(np.sqrt(5 / 14), abs=1e-13)
        assert ties["B64"]["B60"] == pytest.approx(-np.sqrt(7 / 2), abs=1e-13)
        field = {"B40": 1.0, "B60": 1.0, "B44": ties["B44"]["B40"], "B64": ties["B64"]["B60"]}
        if name in ("T", "Th"):
            assert ties["B66"] == {"B62": pytest.approx(-np.sqrt(5 / 11), abs=1e-13)}
            field.update({"B62": 1.0, "B66": ties["B66"]["B62"]})
        s = convert(field, "starkfield", "stevens", theta=(1, 1, 1))
        assert s["B44"] / s["B40"] == pytest.approx(5)
        assert s["B64"] / s["B60"] == pytest.approx(-21)
        if name in ("T", "Th"):
            assert s["B66"] / s["B62"] == pytest.approx(-1)


def random_field(group, rng, fix_axes=False):
    values = {n: rng.standard_normal() for n in group.free_parameters(fix_axes=fix_axes)}
    for name, tie in group.constraints().items():
        values[name] = sum(c * values[f] for f, c in tie.items())
    return values


_FRAME_111 = np.array([[1, 1, -2], [-1, 1, 0], [1, 1, 1]]) / np.sqrt([[6], [2], [3]])


def _about(axis, angle):
    c, s = np.cos(angle), np.sin(angle)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


SETTINGS = [
    ("C2", "y", _about("x", -np.pi / 2)), ("Cs", "y", _about("x", -np.pi / 2)),
    ("C2h", "y", _about("x", -np.pi / 2)), ("D2d", "mirror", _about("z", np.pi / 4)),
    # -90 degrees takes +y to +x; +90 (+y to -x) would exchange the conjugate pair 1E3/2, 2E3/2
    ("D3", "x", _about("z", -np.pi / 2)), ("C3v", "x", _about("z", -np.pi / 2)),
    ("D3d", "x", _about("z", -np.pi / 2)), ("D3h", "y", _about("z", np.pi / 2)),
    ("T", "111", _FRAME_111), ("Th", "111", _FRAME_111), ("O", "111", _FRAME_111),
    ("Td", "111", _FRAME_111), ("Oh", "111", _FRAME_111),
]


@pytest.mark.parametrize("name,setting,rotation", SETTINGS)
def test_character_table_does_not_depend_on_the_setting(name, setting, rotation):
    """chi(g) in the default setting = chi(R g R^+) in the other, label by label, spinor irreps
    included, so products and selection rules agree as well."""
    default, other = PointGroup(name), PointGroup(name, setting)
    lift = su2_from_rotation(rotation)
    image = [other._index[_key(lift @ u @ lift.conj().T, [det])]
             for u, det in zip(default._su2, default._det)]
    theirs = {i.label: i.characters for i in other.irreps}
    assert theirs.keys() == {i.label for i in default.irreps}
    for irrep in default.irreps:
        np.testing.assert_allclose(theirs[irrep.label][image], irrep.characters, atol=1e-10,
                                   err_msg=irrep.label)


@pytest.mark.parametrize("setting", [None, "mirror"])
def test_z_is_b2_in_d2d(setting):
    """Standard D2d table: z transforms as B2, the rotation R_z as A2, x^2 - y^2 or xy (whichever
    is even under the two-fold axes C2') as B1."""
    g = PointGroup("D2d", setting)
    table = {i.label: i.characters for i in g.irreps}
    for op in g.operations:
        e = g._element(op)
        assert table["B2"][e] == pytest.approx(op[2, 2])
        assert table["A2"][e] == pytest.approx(op[2, 2] * np.linalg.det(op))
        assert table["B1"][e] == pytest.approx(np.linalg.det(op))


@pytest.mark.parametrize("name,setting,rotation", SETTINGS)
def test_settings_are_rotations_of_the_default(name, setting, rotation):
    """A rotated default-setting field has the form the other setting allows."""
    default, other = PointGroup(name), PointGroup(name, setting)
    turned = rotate(random_field(default, np.random.default_rng(1)), rotation)
    turned = {n: v for n, v in turned.items() if abs(v) > 1e-10}
    assert set(turned) <= set(other.allowed_parameters())
    for tied, tie in other.constraints().items():
        expected = sum(c * turned.get(f, 0) for f, c in tie.items())
        assert turned.get(tied, 0) == pytest.approx(expected, abs=1e-10)
    assert len(other.free_parameters()) == len(default.free_parameters())


# ---------------------------------------------------------------- symmetry-adapted basis

def off_block(basis, h):
    """(norm outside the blocks, largest difference between rows, largest Im of real blocks,
    eigenvalue error, unitarity error)."""
    u = basis.unitary()
    m = np.asarray(u.conj().T @ (h @ u.toarray()))
    start, rows_differ, imaginary, energies = 0, 0.0, 0.0, []
    for block in basis.blocks:
        first = None
        for _ in block.rows:
            stop = start + block.size
            sub = m[start:stop, start:stop].copy()
            first = sub if first is None else first
            rows_differ = max(rows_differ, np.abs(sub - first).max())
            m[start:stop, start:stop] = 0
            start = stop
        if block.real:
            imaginary = max(imaginary, np.abs(first.imag).max())
        energies += list(np.linalg.eigvalsh(first)) * block.dim
    error = np.abs(np.sort(energies) - np.linalg.eigvalsh(h)).max()
    unitary = np.abs((u.conj().T @ u).toarray() - np.eye(basis.dim)).max()
    return np.linalg.norm(m), rows_differ, imaginary, error, unitary


@pytest.mark.parametrize("name", F11_GROUPS)
def test_generic_invariant_matrix_f11(name):
    """A group average of a random matrix on the 364 states of f^11 (spectral norm set to 1)."""
    g = PointGroup(name)
    js = shell_j_values(3, 11)
    basis = g.adapted_basis(js)
    assert basis.dim == 364
    h = g.invariant_matrices(js, 1)[0]
    h /= np.abs(np.linalg.eigvalsh(h)).max()
    assert max(off_block(basis, h)) < 1e-12


@pytest.fixture(scope="module")
def erbium():
    ion_module = pytest.importorskip("starkfield.ion")
    return ion_module.Ion("Er3+")


@pytest.mark.parametrize("name", F11_GROUPS)
def test_crystal_field_hamiltonian_f11(name, erbium):
    """Free ion plus a random allowed crystal field built from the Ion's own C^k_q."""
    g = PointGroup(name)
    basis = g.adapted_basis(erbium)
    h = sum(x * erbium.operator(p) for p, x in
            {"F2": 97483, "F4": 67904, "F6": 54010, "zeta": 2376}.items()).toarray().astype(complex)
    for p, value in random_field(g, np.random.default_rng(2)).items():
        k, q, imag = parse_param(p)
        value = 500 * value * (1j if imag else 1)
        h += value * erbium.C(k, q).toarray()
        if q:
            h += (-1) ** q * np.conj(value) * erbium.C(k, -q).toarray()
    assert np.abs(h - h.conj().T).max() < 1e-9
    scale = np.abs(np.linalg.eigvalsh(h)).max()
    assert max(off_block(basis, h / scale)) < 1e-12


def test_block_bookkeeping():
    """Kramers ions: C1 gives one quaternionic block; D2d two inequivalent real doublets."""
    js = shell_j_values(3, 11)
    with pytest.raises(ValueError, match="empty"):
        PointGroup("D2d").adapted_basis([])
    for bad in (0.3, -1, float("nan")):
        with pytest.raises(ValueError, match="half-integer"):
            PointGroup("D2d").adapted_basis([1.5, bad])
        with pytest.raises(ValueError, match="half-integer"):
            PointGroup("D2d").stark_count(bad)
    (c1,) = PointGroup("C1").adapted_basis(js).blocks
    d2d = PointGroup("D2d").adapted_basis(js).blocks
    assert (c1.kind, c1.size, c1.degeneracy) == ("b", 364, 2)
    assert [(b.irrep, b.size, b.degeneracy, b.real) for b in d2d] == [
        ("E1/2", 91, 2, True), ("E3/2", 91, 2, True)]
    s4 = PointGroup("S4").adapted_basis(js).blocks
    assert [b.partner for b in s4] == [1, 0, 3, 2] and {b.kind for b in s4} == {"c"}
    assert sum(b.size * b.dim for b in s4) == 364


@pytest.mark.parametrize("name", GROUPS)
def test_blocks_are_minimal(name):
    g = PointGroup(name)
    for js in ([0, 1, 2, 3, 4, 6], [0.5, 1.5, 2.5, 3.5, 4.5, 7.5]):
        assert g.is_minimal(js), (name, js)


@pytest.mark.parametrize("name", F11_GROUPS)
def test_blocks_are_minimal_f11(name):
    g = PointGroup(name)
    assert g.is_minimal(shell_j_values(3, 11))


def test_commutant_of_nearly_degenerate_matrices():
    """D and D + eps E with D = diag(1, 2, 3) and E fully off-diagonal: any eps != 0 leaves only
    the scalars. Rounding noise and a real but tiny coupling cannot be told apart near 1e-10."""
    d, e = np.diag([1.0, 2.0, 3.0]), np.ones((3, 3)) - np.eye(3)
    assert _commutant([d, d + 1e-8 * e]) == 1
    assert _commutant([d, d + 1e-3 * e]) == 1
    assert _commutant([d, d]) == 3
    assert _commutant([d, 1e-13 * e]) == 3           # noise of an operator that vanishes
    assert _commutant([np.eye(3), d + e]) == 3       # non-degenerate: its own commutant
    assert _commutant([np.eye(3), d, e]) == 1        # an uninformative first matrix is harmless
    with pytest.raises(RuntimeError, match="ambiguous"):
        _commutant([d, d + 3e-10 * e])
    with pytest.raises(ValueError, match="Hermitian"):
        _commutant([d, d + np.triu(e)])


def test_commutant_refuses_impossible_sizes():
    with pytest.raises(ValueError, match="too large"):
        _commutant([np.eye(364), np.eye(364)])
    with pytest.raises(ValueError, match="too large"):
        PointGroup("C1").invariant_matrices(shell_j_values(3, 7))
    basis_c1 = PointGroup("C1")
    with pytest.raises(ValueError, match="too large"):
        basis_c1.commutant_dimension(shell_j_values(3, 7))


def test_number_of_matrices_for_quaternion_blocks():
    """H_1 can be made diagonal and the off-diagonal quaternions of H_2 real along a chain of
    states. J = 3/2 (2 x 2 quaternions) has one off-diagonal element, so H_2, H_3, H_4 are needed
    for real, complex, quaternion: the commutants of R, C and H in M_4(C) have dimension 4, 2, 1.
    J = 5/2 has two more elements that stay generic, one step sooner."""
    g = PointGroup("C1")
    for j, expected in [(1.5, {2: 4, 3: 2, 4: 1, 5: 1}), (2.5, {2: 2, 3: 1, 4: 1})]:
        for count, dimension in expected.items():
            found = {g.commutant_dimension([j], g.invariant_matrices([j], count, seed))
                     for seed in range(10)}
            assert found == {dimension}, (j, count)


def test_works_when_numpy_raises_on_underflow():
    """Importing dieke leaves numpy in this state."""
    with np.errstate(all="raise"):
        for name in GROUPS:
            basis = PointGroup(name).adapted_basis([0, 4, 7.5, 12.5])
            assert basis.dim == 52
        assert PointGroup("Oh").is_minimal([2, 3, 4])


def tensor(j, k, q):
    """C^k_q on one multiplet up to its reduced element (Wigner-Eckart)."""
    m = np.arange(-j, j + 1)
    return np.array([[(-1) ** round(j - a) * wigner3j(j, k, j, -a, q, b) for b in m] for a in m])


def multiplet_field(j, values):
    h = 0
    for name, value in values.items():
        k, q, imag = parse_param(name)
        value = value * (1j if imag else 1)
        h = h + value * tensor(j, k, q)
        if q:
            h = h + (-1) ** q * np.conj(value) * tensor(j, k, -q)
    return h


@pytest.mark.parametrize("name", GROUPS)
def test_blocks_are_minimal_for_crystal_fields(name):
    """Minimality also holds for the family of rank <= 6 crystal fields, not just generic
    invariant matrices."""
    g = PointGroup(name)
    for j in (6, 7.5, 8):
        hs = [multiplet_field(j, random_field(g, np.random.default_rng(s))) for s in range(6)]
        assert g.is_minimal([j], hs), (name, j)


@pytest.mark.parametrize("name", ["C6", "C3h", "C6h"])
def test_hexagonal_field_with_axes_fixed_has_d6_blocks(name):
    """With B66i turned away the C6-type family is a D6 field and splits further (integer J)."""
    g, d6 = PointGroup(name), PointGroup("D6")
    assert set(g.free_parameters(fix_axes=True)) == set(d6.free_parameters())
    hs = [multiplet_field(6, random_field(g, np.random.default_rng(s), True)) for s in range(6)]
    assert not g.is_minimal([6], hs)
    assert d6.is_minimal([6], hs)


def test_f7_basis():
    js = shell_j_values(3, 7)
    assert len(js) == 327
    for name in ("Oh", "D2d", "C1"):
        basis = PointGroup(name).adapted_basis(js)
        assert basis.dim == 3432
        assert sum(b.size * b.dim for b in basis.blocks) == 3432
        u = basis.unitary()
        assert np.abs((u.conj().T @ u - np.eye(3432))).max() < 1e-12


@pytest.mark.parametrize("symbol, name, axis", [
    ("321", "D3", 0), ("312", "D3", 1), ("3m1", "C3v", 0), ("31m", "C3v", 1),
    ("-3m1", "D3d", 0), ("-31m", "D3d", 1)])
def test_trigonal_symbols_say_where_x_is(symbol, name, axis):
    """The second position of the symbol is the x direction: a two-fold axis along x, or (3m) a
    mirror with its normal along x."""
    group = PointGroup(symbol)
    assert group.name == name and group.setting_stated
    turn = 2 * np.outer(np.eye(3)[axis], np.eye(3)[axis]) - np.eye(3)
    operation = -turn if name == "C3v" else turn
    assert np.abs(group.operations - operation).max(axis=(1, 2)).min() < 1e-8


@pytest.mark.parametrize("symbol, setting", [("312", "x"), ("31m", "x"), ("-31m", "x")])
def test_symbol_and_setting_must_agree(symbol, setting):
    with pytest.raises(ValueError, match="contradicts"):
        PointGroup(symbol, setting)


@pytest.mark.parametrize("name", ["T", "Th", "O", "Td", "Oh"])
def test_the_words_for_the_axes_of_a_cubic_group(name):
    said = PointGroup(name)._axes()
    assert said == "x, y and z along the cubic axes [100], [010] and [001]"
    assert PointGroup(name, setting="111")._axes() == "z along [111], x along [1 1 -2]"
