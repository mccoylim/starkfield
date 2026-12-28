"""The library of published parameters: form of the records, and what follows from them.

Two kinds of expected numbers stand here. Printed ones carry their page in the arXiv PDF that the
record names. Regression values, marked "regression", are output of this code, kept to notice a
change; no paper prints them.
"""
import itertools
import json
import logging
import re
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import brentq

import starkfield
from starkfield import Hamiltonian, Ion, free_ion, library
from starkfield.constants import GHZ, MU_N
from starkfield.hyperfine import SpinSystem, find_zefoz, isotope, spin_hamiltonian

FOLDER = Path(starkfield.__file__).parent / "data" / "library"
IDS = sorted(path.stem for path in FOLDER.glob("*.json"))
FIELDS = [f.name for f in fields(library.Record)]
UNITS = {"cm^-1", "MHz", "MHz/T", "kHz/G", "deg", "1"}
MHZ_PER_T = MU_N / GHZ * 1e3                                  # mu_N / h


def values(name):
    return {key: entry["value"] for key, entry in library.load(name).values.items()}


def recomputed(name):
    """A record that a test of this file reproduces says so."""
    assert library.load(name).status == "recomputed"
    return values(name)


# ---------------------------------------------------------------- form

def no_repeats(pairs):
    keys = [key for key, _ in pairs]
    assert len(keys) == len(set(keys)), f"a key is given twice: {keys}"
    return dict(pairs)


@pytest.mark.parametrize("name", IDS)
def test_record_is_complete(name):
    record = json.loads((FOLDER / f"{name}.json").read_text(encoding="utf-8"),
                        object_pairs_hook=no_repeats)
    assert sorted(record) == sorted(FIELDS)
    assert record["id"] == name and re.fullmatch(r"[a-z0-9-]+", name)
    assert record["kind"] in library.KINDS
    assert record["status"] in ("transcribed", "recomputed", "disputed")
    assert isinstance(record["second_reader"], bool)
    for key in ("ion", "host", "site", "convention"):
        assert record[key], key
    assert record["values"]
    for key, entry in record["values"].items():
        assert sorted(entry) == ["error", "unit", "value"], key
        assert entry["unit"] in UNITS, key
        assert np.isfinite(entry["value"]), key
        assert entry["error"] is None or entry["error"] > 0, key
    source = record["source"]
    assert sorted(source) == ["arxiv", "doi", "page", "table", "version"]
    assert source["arxiv"] or source["doi"]
    assert source["table"] and source["version"] and source["page"] > 0
    assert record["status"] == "transcribed" or record["check"]
    # what is not stated is null and a note or a sentence says so
    assert record["notes"]
    if any(entry["error"] is not None for entry in record["values"].values()):
        assert record["error_kind"] or any("parentheses" in note for note in record["notes"])


def test_search():
    assert library.search() == IDS and len(IDS) == 15
    assert library.search(host="CaWO4") == ["er167-cawo4-z1-marsh2026"]
    assert library.search(ion="Er3+", host="Y2SiO5", kind="crystal_field") == [
        "er-y2sio5-1-cf-horvath2018", "er-y2sio5-1-cf-jobbitt2022", "er-y2sio5-2-cf-jobbitt2022"]
    with pytest.raises(ValueError, match="crystal_field"):
        library.search(kind="cf")


def test_search_reads_what_is_meant():
    erbium = library.search(ion="Er3+")
    assert len(erbium) == 8
    assert library.search(ion="Er") == library.search(ion=" er3+ ") == erbium
    assert library.search(ion="167Er") == erbium             # the records of no isotope too
    assert library.search(ion="166er") == ["er-y2sio5-1-cf-jobbitt2022",
                                           "er-y2sio5-2-cf-jobbitt2022"]
    assert library.search(ion="Er2+") == library.search(ion="E") == []
    assert library.search(host=" YVO4 ") == library.search(host="yvo4") != []
    for wrong in ({"ion": 68}, {"host": 5}):
        with pytest.raises(ValueError, match="is a string"):
            library.search(**wrong)


def test_search_says_what_there_is(caplog):
    with caplog.at_level(logging.INFO, "starkfield.library"):
        assert library.search(ion="Er3+", host="YVO4") == []  # both are there: nothing to say
        assert not caplog.records
        assert library.search(ion="Tm3+", host="LiYF4") == []
    assert len(caplog.records) == 1 and "\n" not in caplog.text.strip()
    for word in ("ion 'Tm3+'", "host 'LiYF4'", "Er3+", "Eu3+", "Nd3+", "Pr3+", "CaWO4", "Y2SiO5"):
        assert word in caplog.text


def test_load(caplog):
    with caplog.at_level(logging.WARNING, "starkfield.library"):
        record = library.load("nd-yvo4-z1-afzelius2010")
        assert not caplog.records
        library.load("pr141-y2sio5-1-3h4-fraval2003")
    assert len(caplog.records) == 1 and "752 G" in caplog.text
    with pytest.raises(AttributeError):                        # frozen
        record.status = "transcribed"
    text = repr(record)
    assert "g_perp   = 2.361" in text and "read once" not in text
    assert "numbers read once only" in repr(replace(record, second_reader=False))
    assert record.cite() in " ".join(text.split()) and "arXiv:1002.2917" in record.cite()
    record.values["g_par"]["value"] = 0.0                      # a copy: the library is unchanged
    assert values("nd-yvo4-z1-afzelius2010")["g_par"] == 0.915


@pytest.mark.parametrize("name", IDS)
def test_repr_shows_every_digit_and_the_conventions(name):
    record = library.load(name)
    text = repr(record)
    found = {}
    for line in text.splitlines():
        m = re.fullmatch(r"  (\S+)\s+= (-?[0-9.]+)(?: \+- ([0-9.]+))?(?: (\S+))?", line)
        if m:
            found[m[1]] = (float(m[2]), None if m[3] is None else float(m[3]), m[4] or "1")
    assert found == {k: (e["value"], e["error"], e["unit"]) for k, e in record.values.items()}
    if record.temperature_K is not None:
        assert float(re.search(r", ([0-9.]+) K\n", text)[1]) == record.temperature_K
    flat = " ".join(text.split())
    for part in (record.convention, record.angles, record.error_kind, *record.fixed, *record.notes):
        assert part is None or " ".join(part.split()) in flat
    assert max(map(len, text.splitlines())) <= 100


@pytest.mark.parametrize("wrong", ["nd-yvo4-z1", "../library/nd-yvo4-z1-afzelius2010", ""])
def test_unknown_id(wrong):
    with pytest.raises(ValueError, match="nearest ids"):
        library.load(wrong)


# ---------------------------------------------------------------- Eu:Y2SiO5, arXiv:1711.01814

def rz(a):
    a = np.radians(a)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def ry(a):
    a = np.radians(a)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def nuclear_system(M, Q):
    """H = B.M.I + I.Q.I, spin 5/2; M in MHz/T, Q in MHz."""
    return SpinSystem.from_tensors(I=2.5, Q=Q / 1e3, g_n=-M / MHZ_PER_T)


def eu_ma(level):
    """(M, Q) of Eqs. 4 to 7, p. 7."""
    v = recomputed(f"eu151-y2sio5-1-{level}-ma2017")
    out = []
    for suffix, diagonal in (("M", [v["g1"], v["g2"], v["g3"]]),
                             ("Q", [-v["E"], v["E"], v["D"]])):
        R = rz(v[f"alpha_{suffix}"]) @ ry(v[f"beta_{suffix}"]) @ rz(v[f"gamma_{suffix}"])
        out.append(R @ np.diag(diagonal) @ R.T)
    return out


def direction(theta, phi):
    t, p = np.radians([theta, phi])
    return np.array([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)])


@pytest.mark.parametrize("level, zero_field, at_clock_field", [
    ("7f0", [46.18, 34.54], [0.89, 40.48, 12.46, 11.67, 39.42]),          # Figs. 1 and 5
    ("5d0", [75.03, 101.65], [23.94, 56.09, 23.86, 79.86, 20.87])])
def test_eu_ma_splittings(level, zero_field, at_clock_field):
    M, Q = eu_ma(level)
    levels = 1e3 * nuclear_system(M, Q).levels()
    assert levels[2::2] - levels[:-2:2] == pytest.approx(zero_field, abs=0.005)
    v = values(f"eu151-y2sio5-1-{level}-ma2017")
    n = direction(v["theta_C2"], v["phi_C2"])
    C2 = 2 * np.outer(n, n) - np.eye(3)
    B = 1.261 * np.array([-0.5914, 0.5239, 0.6130])                       # p. 12
    other = 1e3 * np.diff(nuclear_system(C2 @ M @ C2, C2 @ Q @ C2).levels(B))
    assert other == pytest.approx(at_clock_field, abs=0.015)
    printed = 1e3 * np.diff(nuclear_system(M, Q).levels(B))
    if level == "7f0":                                   # the note about the subsite; regression
        assert printed[2] == pytest.approx(17.00, abs=0.005)


def test_eu_ma_axes_disagree_with_the_printed_direction():
    """The note about [D1, D2, b], p. 12."""
    v = values("eu151-y2sio5-1-7f0-ma2017")
    axes = np.array([direction(v[f"theta_{a}"], v[f"phi_{a}"]) for a in ("D1", "D2", "C2")])
    B = np.array([-0.5914, 0.5239, 0.6130])
    assert axes @ B == pytest.approx([-0.6207, 0.5394, 0.5691], abs=2e-4)
    assert axes.T @ B == pytest.approx([-0.5600, 0.5073, 0.6550], abs=3e-4)


# ---------------------------------------------------------------- Eu:Y2SiO5, arXiv:1710.07591

def passive(a, b, c):
    """R(a, b, c) = Rz(c) Ry(b) Rz(a) with the matrices of Eqs. A2bis to A4, p. 11."""
    return rz(c).T @ ry(b).T @ rz(a).T


def eu_zambrini(level):
    v = recomputed(f"eu151-y2sio5-1-{level}-zambrini2017")
    out = []
    for suffix, diagonal in (("M", [v["g1"], v["g2"], v["g3"]]),
                             ("Q", [-v["E"], v["E"], v["D"]])):
        R = passive(v[f"alpha_{suffix}"], v[f"beta_{suffix}"], v[f"gamma_{suffix}"])
        out.append(R @ np.diag(diagonal) @ R.T)
    return out


def overlaps(ground, excited):
    """|<g|e>|^2 between the zero-field doublets, rows +-1/2, +-3/2, +-5/2 of the ground level
    (which has D < 0, so +-5/2 is lowest), in per cent."""
    u, v = (np.linalg.eigh(nuclear_system(*s).hamiltonian())[1] for s in (ground, excited))
    p = np.abs(u.conj().T @ v) ** 2
    return 100 * np.array([[p[i:i + 2, j:j + 2].sum() / 2 for j in (0, 2, 4)] for i in (4, 2, 0)])


MEASURED_STRENGTHS = [[3, 22, 75], [12, 68, 20], [85, 10, 5]]       # Table II, p. 8, +-3 each


def test_eu_zambrini_splittings_and_strengths():
    ground, excited = eu_zambrini("7f0"), eu_zambrini("5d0")
    for tensors, printed in ((ground, [46.18, 34.54]), (excited, [75, 102])):       # p. 9
        levels = 1e3 * nuclear_system(*tensors).levels()
        assert levels[2::2] - levels[:-2:2] == pytest.approx(printed, abs=0.012)
    calculated = [[2, 18, 80], [12, 71, 17], [87, 10, 3]]           # Table II, p. 8
    assert overlaps(ground, excited) == pytest.approx(np.array(calculated), abs=1)


def test_eu_ma_strengths_differ_from_the_measured_ones():
    """The notes of the Ma records about relative signs; 14.6 and 2.6 points are regression."""
    ground, excited = eu_ma("7f0"), eu_ma("5d0")
    difference = np.abs(overlaps(ground, excited) - MEASURED_STRENGTHS).max()
    assert difference == pytest.approx(14.6, abs=0.05)
    v = values("eu151-y2sio5-1-7f0-ma2017")
    R = rz(v["alpha_M"]) @ ry(v["beta_M"]) @ rz(v["gamma_M"])
    C2 = 2 * np.outer(R[:, 1], R[:, 1]) - np.eye(3)
    M, Q = ground
    other = (R @ np.diag([v["g1"], -v["g2"], v["g3"]]) @ R.T, C2 @ Q @ C2)
    for B in ((1.261, 0, 0), (0.3, -0.5, 0.8)):                       # the same spectra
        assert nuclear_system(*other).levels(B) == pytest.approx(
            nuclear_system(M, Q).levels(B), abs=1e-12)
    assert np.abs(overlaps(other, excited) - MEASURED_STRENGTHS).max() == pytest.approx(2.6,
                                                                                       abs=0.05)


@pytest.mark.parametrize("level, Q, M, integer_angles", [                     # p. 11 and 12
    ("7f0",
     [[-3.0685, -2.4714, 6.7354], [-2.4714, -4.2007, 2.4588], [6.7354, 2.4588, -5.1106]],
     [[3.8330, -0.896, -4.7029], [-0.8958, 3.3680, -3.7497], [-4.7029, -3.7497, -8.2410]], 0.09),
    ("5d0",
     [[4.8095, -1.5956, 13.0154], [-1.5956, 4.3611, 7.0101], [13.0154, 7.0101, 18.0894]],
     [[9.1340, -0.0248, 0.0032], [-0.0248, 9.1347, -0.0092], [0.0032, -0.0092, 9.0713]], 0.15)])
def test_eu_zambrini_crystal_frame(level, Q, M, integer_angles):
    v = values(f"eu151-y2sio5-1-{level}-zambrini2017")
    lab_M, lab_Q = eu_zambrini(level)

    def worst(alpha, beta):
        R = passive(alpha, beta, v["gamma"])
        return max(np.abs(R @ lab_M @ R.T - M).max(), np.abs(R @ lab_Q @ R.T - Q).max())

    assert abs(v["alpha_C2"] + 140.3) <= 0.5 and abs(v["beta_C2"] - 172.3) <= 0.5
    assert worst(-140.3, 172.3) < 0.02                             # regression bound
    # regression: how far the integer angles as printed are
    assert worst(v["alpha_C2"], v["beta_C2"]) == pytest.approx(integer_angles, abs=0.005)


# ---------------------------------------------------------------- Pr:Y2SiO5, quant-ph/0306169

def pr_system(exchanged=False):
    """In the principal axes, which M and Q share."""
    assert library.load("pr141-y2sio5-1-3h4-fraval2003").status == "disputed"
    v = values("pr141-y2sio5-1-3h4-fraval2003")
    g = [v["gx"], v["gy"], v["gz"]]
    if exchanged:
        g = [g[1], g[0], g[2]]
    return nuclear_system(10 * np.diag(g), np.diag([-v["E"], v["E"], v["D"]]))  # kHz/G = 10 MHz/T


def test_pr_zero_field():
    levels = 1e3 * pr_system().levels()
    assert levels[2::2] - levels[:-2:2] == pytest.approx([10.19, 17.31], abs=0.005)


@pytest.mark.parametrize("exchanged, gauss", [(False, 752.0), (True, 801.9)])    # regression
def test_pr_critical_point_is_not_where_printed(exchanged, gauss):
    line = pr_system(exchanged).transition(1, 2, (0, gauss * 1e-4, 0))
    assert 1e3 * line.frequency == pytest.approx(8.647, abs=0.001)   # regression; printed 8.63
    assert np.linalg.norm(line.gradient) < 1e-3                            # GHz/T: critical


def test_pr_miss_at_the_printed_size_of_field():
    """The note: at 783 G along y. Regression values."""
    line = pr_system().transition(1, 2, (0, 0.0783, 0))
    assert 1e3 * line.frequency == pytest.approx(8.649, abs=0.0005)
    assert 100 * line.gradient == pytest.approx([0, 0.127, 0], abs=0.0005)          # kHz/G


@pytest.mark.slow
def test_pr_has_no_critical_point_at_the_printed_field():
    """Every pair, both ways round: nothing near (783 G, 8.63 MHz). The size of the field and the
    frequency do not depend on the Euler angles. A point found there would end the dispute."""
    size = np.linalg.norm([732, 173, -219])
    for exchanged in (False, True):
        system = pr_system(exchanged)
        for lower, upper in itertools.combinations(range(6), 2):
            for point in find_zefoz(system, lower, upper, 0.12, starts=150):
                assert (abs(1e4 * np.linalg.norm(point.B) - size) > 10
                        or abs(1e3 * point.frequency - 8.63) > 0.01)


# ---------------------------------------------------------------- Er:Y2SiO5 crystal fields

ER_SETS = {                                     # Z1-Z8 and Y1-Y7 printed as calculated, cm^-1
    "er-y2sio5-1-cf-jobbitt2022": (                                          # Table I, p. 6
        [-10, 39, 72, 111, 179, 416, 474, 509], [6518, 6564, 6599, 6637, 6805, 6866, 6887],
        (386.6, 948.2, 183.8)),                                  # S2, S4, S6, Table III, p. 8
    "er-y2sio5-2-cf-jobbitt2022": (                                          # Table II, p. 7
        [-1, 29, 66, 129, 170, 313, 347, 408], [6515, 6570, 6596, 6637, 6733, 6767, 6813],
        (363.1, 653.3, 151.5)),
    "er-y2sio5-1-cf-horvath2018": (                        # Supplemental Table III, PDF p. 10
        [15, 47, 75, 130, 199, 388, 462, 508], [6522, 6560, 6583, 6640, 6777, 6833, 6867],
        (399.0, 862.9, 189.6))}                     # printed in arXiv:2206.09080, Table III
_solved = {}


def er_solve(v):
    """The level scheme of the values of a record, with the M and P that the paper does not print
    taken from the LaF3 set of Carnall et al. (old Crosswhite operators)."""
    params = free_ion("Er3+")
    ours = {"Eavg": "E0", "M0": "M0_cw", "P2": "P2_cw"}
    for key, value in v.items():
        if key in ("a_l", "a_Q", "A", "Q"):                   # hyperfine
            continue
        if key in ("Mtot", "Ptot"):                           # the split is not printed
            assert value == params["M0_cw" if key == "Mtot" else "P2_cw"]
            continue
        params[ours.get(key, key)] = value
    return Hamiltonian(Ion("Er3+"), "C1").solve(params)


def er_levels(name):
    if name not in _solved:
        _solved[name] = er_solve(values(name))
    return _solved[name]


@pytest.mark.parametrize("name", ER_SETS)
def test_er_crystal_field_strengths(name):
    v = values(name)
    for k, printed in zip((2, 4, 6), ER_SETS[name][2]):                    # Eq. 5, p. 9
        squares = v[f"B{k}0"] ** 2 + 2 * sum(v[f"B{k}{q}"] ** 2 + v[f"B{k}{q}i"] ** 2
                                             for q in range(1, k + 1))
        assert np.sqrt(squares / (2 * k + 1)) == pytest.approx(printed, abs=0.06)


@pytest.mark.parametrize("name", ["er-y2sio5-1-cf-jobbitt2022", "er-y2sio5-2-cf-jobbitt2022"])
def test_er_jobbitt_levels(name):
    z, y, _ = ER_SETS[name]
    assert library.load(name).status == "recomputed"
    shift = er_levels(name).energies[:15] - (z + y)      # zero of energy: a convention
    assert np.abs(shift - shift.mean()).max() < 1.3      # printed to 1 cm^-1


@pytest.mark.parametrize("site, moved", [(1, 91.6), (2, 39.7)])                  # regression
def test_er_jobbitt_levels_depend_on_the_odd_q_terms(site, moved):
    """The check of the record: the imaginary parts of odd q reversed."""
    name = f"er-y2sio5-{site}-cf-jobbitt2022"
    other = {key: (-value if re.fullmatch("B.[135]i", key) else value)
             for key, value in values(name).items()}
    ours = er_levels(name).energies[:15]
    assert np.abs(er_solve(other).energies[:15] - ours).max() == pytest.approx(moved, abs=0.1)


def test_er_horvath_splittings():
    z, y, _ = ER_SETS["er-y2sio5-1-cf-horvath2018"]
    assert library.load("er-y2sio5-1-cf-horvath2018").status == "transcribed"
    energies = er_levels("er-y2sio5-1-cf-horvath2018").energies
    shift_z, shift_y = energies[:8] - z, energies[8:15] - y
    assert np.ptp(shift_z) < 1 and np.ptp(shift_y) < 1
    assert shift_y.mean() - shift_z.mean() == pytest.approx(24.4, abs=0.5)  # regression: a miss


C2_B = np.diag([-1.0, -1.0, 1.0])                                   # 180 degrees about z = b


@pytest.mark.parametrize("level, printed", [       # xx yy zz xy xz yz, Supplemental Table I, PDF
    (0, [2.10, 8.37, 5.49, -3.43, -3.21, 5.16]),                                      # p. 7
    (8, [2.04, 4.44, 7.94, -2.24, -3.40, 5.15])])
def test_er_horvath_g_is_turned_about_b(level, printed):
    """The note of the record: xz and yz of g g^T have the other sign; after the turn the two
    agree to 6 % of the largest element (regression bound)."""
    g = symmetric(dict(zip(("g_xx", "g_yy", "g_zz", "g_xy", "g_xz", "g_yz"), printed)), "g")
    calculated = er_levels("er-y2sio5-1-cf-horvath2018").g_tensor(level).G
    assert np.array_equal(np.sign((g @ g)[2, :2]), -np.sign(calculated[2, :2]))
    turned = C2_B @ g @ C2_B
    assert np.abs(turned @ turned - calculated).max() < 0.06 * np.abs(calculated).max()


@pytest.mark.parametrize("name, printed", [                 # g along D1, D2, b; Tables I and II
    ("er-y2sio5-1-cf-jobbitt2022", {0: [5.47, 11.06, 8.18], 8: [3.93, 6.82, 10.24]}),
    ("er-y2sio5-2-cf-jobbitt2022", {0: [14.65, 2.21, 3.13], 8: [12.37, 0.70, 5.01]})])
def test_er_jobbitt_g(name, printed):
    for level, g in printed.items():
        tensor = er_levels(name).g_tensor(level)
        assert [tensor.along(axis) for axis in np.eye(3)] == pytest.approx(g, abs=0.3)


def symmetric(v, name):
    return np.array([[v[f"{name}_{min(a, b)}{max(a, b)}"] for b in "xyz"] for a in "xyz"])


@pytest.mark.parametrize("site, label, level, percent", [                        # regression
    (1, "z1", 0, 2), (1, "y1", 8, 5), (2, "z1", 0, 4), (2, "y1", 8, 2)])
def test_er_spin_hamiltonians(site, label, level, percent):
    """Calculated by the paper from its own crystal field: g g^T has xz and yz of the other sign
    than the package's, and agrees after a turn by 180 degrees about b, to the stated per cent of
    its largest element. Q is traceless as printed."""
    name = f"er167-y2sio5-{site}-{label}-jobbitt2022"
    assert library.load(name).status == "transcribed"
    v = values(name)
    calculated = er_levels(f"er-y2sio5-{site}-cf-jobbitt2022").g_tensor(level).G
    g = symmetric(v, "g")
    assert np.array_equal(np.sign((g @ g)[2, :2]), -np.sign(calculated[2, :2]))
    turned = C2_B @ g @ C2_B
    worst = 100 * np.abs(turned @ turned - calculated).max() / np.abs(calculated).max()
    assert worst <= percent + 0.5
    assert np.trace(symmetric(v, "Q")) == pytest.approx(0, abs=0.015)


@pytest.mark.parametrize("site, label, level", [(1, "z1", 0), (1, "y1", 8), (2, "z1", 0),
                                                (2, "y1", 8)])
def test_er_hyperfine_tensors_have_the_printed_signs(site, label, level):
    """Not to print precision: A g^T (observable) follows the package's estimate up to one negative
    factor near -1, and every component of Q has the sign of the open-shell estimate. A lost minus
    sign in the record would show."""
    v = values(f"er167-y2sio5-{site}-{label}-jobbitt2022")
    ours = spin_hamiltonian(er_levels(f"er-y2sio5-{site}-cf-jobbitt2022"), level, "167Er")
    estimate = 1e3 * C2_B @ ours.A @ ours.g.T @ C2_B
    printed = symmetric(v, "A") @ symmetric(v, "g").T
    factor = np.sum(estimate * printed) / np.sum(estimate**2)
    assert -1.15 < factor < -0.95
    assert np.abs(printed - factor * estimate).max() < 0.035 * np.abs(printed).max()
    assert np.array_equal(np.sign(C2_B @ ours.Q @ C2_B), np.sign(symmetric(v, "Q")))


# ---------------------------------------------------------------- Er:CaWO4, arXiv:2601.16362

G_N = -0.1618                  # not printed: inferred from the critical fields of Table II
TABLE_II = [(5, 6, 0, 1.569, 449.6, 2.04), (13, 14, 0, 1.587, 441.8, 1.93),          # p. 5:
            (14, 15, 0, 1.980, 445.6, 1.24), (6, 7, 0, 1.997, 455.4, 1.26),  # states, axis of B,
            (12, 14, 2, 4.208, 77.40, 1240)]                     # T, MHz, |S2| in MHz/T^2


def cawo4(g_n=G_N, A_zz=None, Q_xx=None):
    v = values("er167-cawo4-z1-marsh2026")
    assert library.load("er167-cawo4-z1-marsh2026").status == "recomputed"
    g, A, Q = (np.diag([v[f"{name}_{a}{a}"] for a in "xyz"]) for name in "gAQ")
    if A_zz is not None:
        A[2, 2] = A_zz
    if Q_xx is not None:
        Q = np.diag([Q_xx, Q_xx, -2 * Q_xx])
    return SpinSystem.from_tensors(g, A / 1e3, 3.5, Q / 1e3, g_n=g_n)


def critical(system, lower, upper, axis, near):
    """The line at the field along ``axis``, near ``near`` tesla, where its gradient vanishes."""
    def at(b):
        return system.transition(lower, upper, b * np.eye(3)[axis])
    b = brentq(lambda b: at(b).gradient[axis], near - 0.03, near + 0.03, xtol=1e-8)
    line = at(b)
    assert np.linalg.norm(line.gradient) < 1e-8                                    # GHz/T
    return b, line


def half_curvature(line):                                              # |S2| of p. 3, MHz/T^2
    return 1e3 * np.abs(np.linalg.eigvalsh(line.curvature)).max() / 2


@pytest.mark.parametrize("lower, upper, axis, tesla, mhz, S2", TABLE_II)
def test_cawo4_clock_lines(lower, upper, axis, tesla, mhz, S2):
    b, line = critical(cawo4(), lower, upper, axis, tesla)
    assert b == pytest.approx(tesla, abs=0.0012 + 1e-4)
    assert 1e3 * line.frequency == pytest.approx(mhz, abs=0.06)
    assert half_curvature(line) == pytest.approx(S2, abs=0.005 if S2 < 100 else 5)


@pytest.mark.parametrize("row, tesla", list(zip(TABLE_II, [1.5740, 1.5922, 1.9863, 2.0032, 4.2216])))
def test_cawo4_critical_fields_with_the_g_n_of_the_package(row, tesla):
    """Regression values: off by 0.005 to 0.014 T from the printed ones."""
    b, _ = critical(cawo4(isotope("167Er").g_n), *row[:4])
    assert b == pytest.approx(tesla, abs=2e-4)


def test_cawo4_S2_at_a_given_field_is_no_test_of_g_n():
    """The note: within the rounding of Q_xx, at 4.208 T. Regression values."""
    found = [half_curvature(cawo4(Q_xx=q).transition(12, 14, (0, 0, 4.208)))
             for q in (1.675, 1.685)]
    assert found == pytest.approx([1415, 1069], abs=2)


def test_cawo4_zero_field():
    """Table I, p. 5, printed to 0.1 MHz: off by up to 1 MHz with the printed tensors, under
    0.08 MHz with another A_zz and Q_xx. The offsets are regression values."""
    lines = [(0, 15, 3.4844), (1, 13, 3.3759), (3, 11, 3.0272), (5, 9, 2.3328)]

    def off(system):
        levels = system.levels()
        return np.array([1e3 * (levels[j] - levels[i] - ghz) for i, j, ghz in lines])

    assert off(cawo4()) == pytest.approx([-0.04, -0.11, -0.41, -0.98], abs=0.02)
    assert np.abs(off(cawo4(A_zz=-130.49, Q_xx=1.697))).max() < 0.08


# ---------------------------------------------------------------- Nd:YVO4, arXiv:1002.2917

@pytest.mark.parametrize("degrees, ratio", [(45, 0.270), (51, 0.278)])            # p. 4
def test_nd_branching_ratio(degrees, ratio):
    """Effective spins 1/2 in a field at theta from c: each is quantised at tan(zeta) =
    g_perp tan(theta) / g_par, and R_par = tan^2 of half the angle between ground and excited."""
    tilt = [np.arctan(v["g_perp"] / v["g_par"] * np.tan(np.radians(degrees)))
            for v in (recomputed("nd-yvo4-z1-afzelius2010"),
                      recomputed("nd-yvo4-y1-afzelius2010"))]
    assert np.tan((tilt[0] - tilt[1]) / 2) ** 2 == pytest.approx(ratio, abs=5e-4)
