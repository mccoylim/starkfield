"""The library of published parameters: form of the records, and what follows from them.

Two kinds of expected numbers stand here. Printed ones carry their page in the arXiv PDF that the
record names. Regression values, marked "regression", are output of this code, kept to notice a
change; no paper prints them.
"""
import itertools
import json
import logging
import re
import time
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import brentq, linear_sum_assignment

import starkfield
from starkfield import Hamiltonian, Ion, free_ion, library
from starkfield.constants import GHZ, MU_N
from starkfield.hyperfine import (
    _MAGNETIC,
    _R_MINUS_3,
    SpinHamiltonian,
    find_zefoz,
    hyperfine_levels,
    isotope,
    principal,
    spin_hamiltonian,
)

FOLDER = Path(starkfield.__file__).parent / "data" / "library"
IDS = sorted(path.stem for path in FOLDER.glob("*.json"))
FIELDS = [f.name for f in fields(library.Record)]
UNITS = {"cm^-1", "GHz", "MHz", "MHz/T", "kHz/G", "deg", "1"}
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
    assert library.search() == IDS and len(IDS) == 35
    assert library.search(host="CaWO4") == ["er167-cawo4-z1-mair2026", "er167-cawo4-z1-marsh2026",
                                           "yb171-cawo4-z1-mair2026", "yb173-cawo4-z1-mair2026"]
    assert library.search(ion="Er3+", host="Y2SiO5", kind="crystal_field") == [
        "er-y2sio5-1-cf-horvath2018", "er-y2sio5-1-cf-jobbitt2022", "er-y2sio5-2-cf-jobbitt2022"]
    with pytest.raises(ValueError, match="crystal_field"):
        library.search(kind="cf")


def test_search_reads_what_is_meant():
    erbium = library.search(ion="Er3+")
    assert len(erbium) == 15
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

# ---------------------------------------------------------------- what the recipes build

TENSORS = library.search(kind="spin_hamiltonian")


def built(name, g_n=None):
    """The SpinHamiltonian of a record that a test of this file reproduces."""
    return library.load(name).spin_hamiltonian(g_n)


def changed(name, **new):
    """A copy of a record with other values, to ask what a printed number decides."""
    record = library.load(name)
    for key, value in new.items():
        record.values[key]["value"] = value
    return record


def mhz_per_t(h):
    """M of H = B.M.I in MHz/T."""
    return -h.g_n * MHZ_PER_T


def named(part):
    """The names of values that a part of a recipe reads."""
    if isinstance(part, list):
        return {name.lstrip("-") for name in part if isinstance(name, str)}
    keys = ("principal", "angles", "polar")
    return set().union(*(named(part[key]) for key in keys if key in part))


@pytest.mark.parametrize("name", IDS)
def test_recipe_names_printed_values(name):
    """Every name of a recipe is one of values, and no printed value is left unused silently."""
    record = library.load(name)
    recipe = record.recipe
    assert recipe, "a record needs a recipe"
    if record.kind == "crystal_field":
        assert set(recipe["rename"]) | set(recipe["leave_out"]) <= set(record.values)
        assert set(record.parameters()) >= {recipe["rename"].get(n, n)
                                            for n in record.values if n not in recipe["leave_out"]}
        return
    parts = [recipe[key] for key in ("g", "A", "Q", "M") if key in recipe]
    used = set().union(*map(named, parts), *map(named, recipe.get("axes", {}).values()))
    used |= {recipe["g_n"]} if "g_n" in recipe else set()
    used |= {recipe["P"]} if "P" in recipe else set()
    used |= {n for key in ("octupole", "hexadecapole") for n in recipe.get(key, ()) if n}
    assert used <= set(record.values)
    unused = {"alpha", "beta", "gamma"} if name == PR else set()   # R not defined
    unused |= set(recipe.get("leave_out", ()))
    if name == CAWO4:           # second copies of one number of an S4 site; Q_zz = -2 Q_xx
        unused = {"g_yy", "A_yy", "Q_yy", "Q_zz"}
        v = values(name)
        assert (v["g_yy"], v["A_yy"], v["Q_yy"], v["Q_zz"]) == (v["g_xx"], v["A_xx"], v["Q_xx"],
                                                               -2 * v["Q_xx"])
    assert set(record.values) - used == unused


@pytest.mark.parametrize("name", IDS)
def test_built_and_refused(name):
    record = library.load(name)
    if record.kind == "crystal_field":
        with pytest.raises(ValueError, match=r"crystal field record: use parameters\(\)"):
            record.spin_hamiltonian()
    else:
        with pytest.raises(ValueError, match=r"spin hamiltonian record: use spin_hamiltonian\(\)"):
            record.parameters()
        assert record.spin_hamiltonian().system().dim >= 2
    for axis in record.recipe.get("axes", {}):
        assert np.linalg.norm(record.axis(axis)) == pytest.approx(1, abs=1e-12)


@pytest.mark.parametrize("name, axis, why", [
    ("er167-cawo4-z1-marsh2026", "C2", "gives no such direction"),
    ("nd-yvo4-z1-afzelius2010", "C2", "gives no such direction"),
    ("er-y2sio5-1-cf-jobbitt2022", "D1", "it has C2"),
    ("pr141-y2sio5-1-3h4-fraval2003", "C2", "principal axes")])
def test_no_axis_where_none_is_printed(name, axis, why):
    with pytest.raises(ValueError, match=why):
        library.load(name).axis(axis)


@pytest.mark.parametrize("name, words", [
    ("er167-cawo4-z1-marsh2026", ["g_n = -0.16066", "not from the paper", "g_n = -0.1618",
                                  "arXiv:1710.09014 (p. 2)"]),
    ("er167-y2sio5-2-z1-jobbitt2022", ["g_n = -0.16066", "calculated by the paper", "384 MHz"]),
    ("nd-yvo4-z1-afzelius2010", ["negative"]),
    ("pr141-y2sio5-1-3h4-fraval2003", ["principal axes"]),
    ("er-y2sio5-1-cf-jobbitt2022", ["M2_cw = 2.1616", "M4_cw = 1.4668", "P4_cw = 297",
                                    "P6_cw = 59.4", "not printed", "a_l, a_Q", "odd-q"]),
    ("er-y2sio5-1-cf-horvath2018", ["how these are spread", "24 cm^-1"]),
    ("eu151-y2sio5-1-7f0-ma2017", []),
    ("eu151-y2sio5-1-7f0-zambrini2017", [])])
def test_choices_are_said(name, words, caplog):
    record = library.load(name)
    caplog.clear()                                       # a disputed one has warned at load
    with caplog.at_level(logging.WARNING, "starkfield.library"):
        record.parameters() if record.kind == "crystal_field" else record.spin_hamiltonian()
    assert len(caplog.records) == bool(words)
    for word in words:
        assert word in caplog.text


def test_axis_warning(caplog):
    with caplog.at_level(logging.WARNING, "starkfield.library"):
        library.load("eu151-y2sio5-1-7f0-ma2017").axis("C2")
        assert not caplog.records
        library.load("eu151-y2sio5-1-7f0-ma2017").axis("D1")
    assert "does not follow" in caplog.text


def test_g_n_only_where_the_paper_has_the_term():
    for name in ("eu151-y2sio5-1-7f0-ma2017", "pr141-y2sio5-1-3h4-fraval2003",
                 "nd-yvo4-z1-afzelius2010"):
        with pytest.raises(ValueError, match="takes no g_n"):
            library.load(name).spin_hamiltonian(g_n=-0.16)
    assert built("er167-cawo4-z1-marsh2026", -0.2).g_n == pytest.approx(-0.2 * np.eye(3))
    assert built("er167-cawo4-z1-marsh2026").g_n == pytest.approx(
        isotope("167Er").g_n * np.eye(3))


def test_building_takes_milliseconds():
    records = [library.load(name) for name in TENSORS]
    start = time.perf_counter()
    for record in records:
        record.spin_hamiltonian()
    assert time.perf_counter() - start < 0.5                  # 12 records, about 0.4 ms each


# ---------------------------------------------------------------- blind check of three recipes
# The numbers and matrices below were typed from the page images, not taken from the JSON files.

def test_blind_eu_ma_5d0():
    """arXiv:1711.01814: Table 1, p. 9; eqs. 4 to 7, p. 7."""
    def R(a, b, c):
        a, b, c = np.radians([a, b, c])
        return (np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
                @ np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
                @ np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]]))
    Rm, Rq = R(-79.51, 89.65, -68.670), R(35.4201, -30.44, 1.3725)
    M = Rm @ np.diag([9.59, 9.444, 10.189]) @ Rm.T                                     # MHz/T
    Q = Rq @ np.diag([-5.8713, 5.8713, 27.18611]) @ Rq.T                               # MHz
    h = built("eu151-y2sio5-1-5d0-ma2017")
    assert mhz_per_t(h) == pytest.approx(M, abs=1e-10)
    assert 1e3 * h.Q == pytest.approx(Q, abs=1e-10)
    assert h.g is None and h.I == 2.5


def test_blind_eu_zambrini_5d0():
    """arXiv:1710.07591: Table I, p. 7; eqs. A1 to A4, p. 11."""
    def R(a, b, c):
        a, b, c = np.radians([a, b, c])
        def Rz(x):
            return np.array([[np.cos(x), np.sin(x), 0], [-np.sin(x), np.cos(x), 0], [0, 0, 1]])
        Ry = np.array([[np.cos(b), 0, -np.sin(b)], [0, 1, 0], [np.sin(b), 0, np.cos(b)]])
        return Rz(c) @ Ry @ Rz(a)
    Rm, Rq = R(70.53, 5.0, 62.17), R(165.30, 154.91, 107.81)
    M = Rm @ np.diag([9.11, 9.158, 9.069]) @ Rm.T
    Q = Rq @ np.diag([-5.85, 5.85, 27.26]) @ Rq.T
    h = built("eu151-y2sio5-1-5d0-zambrini2017")
    assert mhz_per_t(h) == pytest.approx(M, abs=1e-10)
    assert 1e3 * h.Q == pytest.approx(Q, abs=1e-10)


def test_blind_er_jobbitt_site2_z1():
    """arXiv:2206.09080: Table V, row 'This study', p. 9."""
    g = [[14.47, -1.89, 2.37], [-1.89, 1.51, 0.02], [2.37, 0.02, 1.65]]
    A = [[1541.77, -200.91, 253.34], [-200.91, 159.17, 1.61], [253.34, 1.61, 175.52]]     # MHz
    Q = [[-4.49, 0.85, -1.45], [0.85, 2.81, -1.15], [-1.45, -1.15, 1.69]]                 # MHz
    h = built("er167-y2sio5-2-z1-jobbitt2022")
    assert h.g == pytest.approx(np.array(g), abs=1e-12)
    assert 1e3 * h.A == pytest.approx(np.array(A), abs=1e-10)
    assert 1e3 * h.Q == pytest.approx(np.array(Q), abs=1e-12)
    assert h.I == 3.5


# ---------------------------------------------------------------- Eu:Y2SiO5, arXiv:1711.01814

FIELD = 1.261 * np.array([-0.5914, 0.5239, 0.6130])                                   # p. 12


@pytest.mark.parametrize("level, zero_field, at_clock_field, to", [
    ("7f0", [46.18, 34.54], [0.89, 40.48, 12.46, 11.67, 39.42], 0.015),       # Figs. 1 and 5
    ("5d0", [75.03, 101.65], [23.94, 56.09, 23.86, 79.86, 20.87], 0.0055)])   # 79.855: "0.005"
def test_eu_ma_splittings(level, zero_field, at_clock_field, to):
    name = f"eu151-y2sio5-1-{level}-ma2017"
    recomputed(name)
    h = built(name)
    levels = 1e3 * h.system().levels()
    assert levels[2::2] - levels[:-2:2] == pytest.approx(zero_field, abs=0.005)
    other = h.image(library.load(name).axis("C2"))
    assert 1e3 * np.diff(other.system().levels(FIELD)) == pytest.approx(at_clock_field, abs=to)
    printed = 1e3 * np.diff(h.system().levels(FIELD))
    if level == "7f0":                                   # the note about the subsite; regression
        assert printed[2] == pytest.approx(17.00, abs=0.005)


def test_eu_ma_axes():
    """One set for both levels. The notes: the printed [D1, D2, b] vector follows from the
    transposed matrix, and eq. 8 as printed is no rotation."""
    ground, excited = (library.load(f"eu151-y2sio5-1-{level}-ma2017") for level in ("7f0", "5d0"))
    for name in ("C2", "D1", "D2"):
        assert np.array_equal(ground.axis(name), excited.axis(name))
    axes = np.array([ground.axis(name) for name in ("D1", "D2", "C2")])
    B = np.array([-0.5914, 0.5239, 0.6130])
    assert axes @ B == pytest.approx([-0.6207, 0.5394, 0.5691], abs=2e-4)
    assert axes.T @ B == pytest.approx([-0.5600, 0.5073, 0.6550], abs=3e-4)
    off = np.abs(axes @ axes.T - np.eye(3)).max()              # printed angles: not quite orthogonal
    assert 1e-6 < off < 1e-4
    n = ground.axis("C2")
    J = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])              # eq. 9
    assert np.eye(3) + 2 * J @ J == pytest.approx(2 * np.outer(n, n) - np.eye(3))
    wrong = np.eye(3) + 2 * J @ J.T                                                   # eq. 8
    assert np.abs(wrong @ wrong.T - np.eye(3)).max() > 1


# ---------------------------------------------------------------- Eu:Y2SiO5, arXiv:1710.07591

def overlaps(ground, excited):
    """|<g|e>|^2 between the zero-field doublets, rows +-1/2, +-3/2, +-5/2 of the ground level
    (which has D < 0, so +-5/2 is lowest), in per cent."""
    u, v = (np.linalg.eigh(h.system().hamiltonian())[1] for h in (ground, excited))
    p = np.abs(u.conj().T @ v) ** 2
    return 100 * np.array([[p[i:i + 2, j:j + 2].sum() / 2 for j in (0, 2, 4)] for i in (4, 2, 0)])


MEASURED_STRENGTHS = [[3, 22, 75], [12, 68, 20], [85, 10, 5]]       # Table II, p. 8, +-3 each


def test_eu_zambrini_splittings_and_strengths():
    """Table II to 1 point with the printed signs: both levels are in one frame and subsite."""
    names = [f"eu151-y2sio5-1-{level}-zambrini2017" for level in ("7f0", "5d0")]
    for name, printed in zip(names, ([46.18, 34.54], [75, 102])):                  # p. 9
        recomputed(name)
        levels = 1e3 * built(name).system().levels()
        assert levels[2::2] - levels[:-2:2] == pytest.approx(printed, abs=0.012)
        assert len(built(name).equivalents()) == 8                  # App. B: 8 sign choices
    calculated = [[2, 18, 80], [12, 71, 17], [87, 10, 3]]           # Table II, p. 8
    ground, excited = map(built, names)
    assert overlaps(ground, excited) == pytest.approx(np.array(calculated), abs=1)
    axis = library.load(names[0]).axis("C2")                        # one subsite turned alone
    assert np.abs(overlaps(ground.image(axis), excited) - calculated).max() > 5


def test_eu_zambrini_axes():
    """p. 5: D1, D2, b lie close to Y, X, Z of the laboratory (axes, so up to their sense)."""
    ground, excited = (library.load(f"eu151-y2sio5-1-{level}-zambrini2017")
                       for level in ("7f0", "5d0"))
    for name, near in (("D1", 1), ("D2", 0), ("C2", 2)):
        assert np.array_equal(ground.axis(name), excited.axis(name))
        assert abs(ground.axis(name)[near]) > 0.98


def test_eu_ma_strengths_differ_from_the_measured_ones():
    """The notes of the Ma records about relative signs; 14.6 and 2.6 points are regression."""
    ground, excited = built("eu151-y2sio5-1-7f0-ma2017"), built("eu151-y2sio5-1-5d0-ma2017")
    difference = np.abs(overlaps(ground, excited) - MEASURED_STRENGTHS).max()
    assert difference == pytest.approx(14.6, abs=0.05)
    g2 = values("eu151-y2sio5-1-7f0-ma2017")["g2"]
    size, vectors = np.linalg.eigh(mhz_per_t(ground))
    n = vectors[:, np.argmin(np.abs(size - g2))]                  # second principal axis of M
    C2 = 2 * np.outer(n, n) - np.eye(3)
    other = replace(ground, g_n=ground.g_n + 2 * g2 / MHZ_PER_T * np.outer(n, n),
                    Q=C2 @ ground.Q @ C2)
    for B in ((1.261, 0, 0), (0.3, -0.5, 0.8)):                       # the same spectra
        assert other.system().levels(B) == pytest.approx(ground.system().levels(B), abs=1e-12)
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
    name = f"eu151-y2sio5-1-{level}-zambrini2017"

    def worst(record, transpose=False):
        R = np.array([record.axis(a) for a in ("D1", "D2", "C2")])
        h = built(name).rotated(R.T if transpose else R)
        return max(np.abs(mhz_per_t(h) - M).max(), np.abs(1e3 * h.Q - Q).max())

    v = values(name)
    assert abs(v["alpha_C2"] + 140.3) <= 0.5 and abs(v["beta_C2"] - 172.3) <= 0.5
    assert worst(changed(name, alpha_C2=-140.3, beta_C2=172.3)) < 0.02          # regression bound
    # regression: how far the integer angles as printed are
    assert worst(library.load(name)) == pytest.approx(integer_angles, abs=0.005)
    # the wording of p. 11, R^T M R, is over three times further off
    assert worst(library.load(name), transpose=True) > 3 * integer_angles


@pytest.mark.parametrize("level, zero, at_1T, line, as_printed", [
    ("7f0", 0.015, 2.243, 4.366, 27.55), ("5d0", 0.440, 2.698, 4.628, 41.21)])
def test_eu_the_two_data_sets(level, zero, at_1T, line, as_printed):
    """Ma and Zambrini describe one site. In (D1, D2, b), over random fields of 1 T, their levels
    agree to 2 to 3 MHz and their lines to under 5 MHz (the nuclear Zeeman effect there is over
    20 MHz), and only if D1 and D2 of one are both reversed, that is if the two print different
    subsites. Regression values; those of the lines are in the notes of the four records."""
    ma, za = (library.load(f"eu151-y2sio5-1-{level}-{paper}")
              for paper in ("ma2017", "zambrini2017"))
    in_ma = ma.spin_hamiltonian().rotated(ma.crystal_axes())
    in_za = za.spin_hamiltonian().rotated(za.crystal_axes())
    assert np.abs(in_ma.system().levels() - in_za.system().levels()).max() * 1e3 == pytest.approx(
        zero, abs=0.001)
    fields = np.random.default_rng(1).standard_normal((20000, 3))
    fields /= np.linalg.norm(fields, axis=1)[:, None]

    def levels(h):                                                                        # MHz
        s = h.system()
        return 1e3 * np.linalg.eigvalsh(s.H0 + np.einsum("na,aij->nij", fields, np.array(s.H1)))

    i, j = np.triu_indices(6, 1)
    theirs = levels(in_za)
    turned = levels(in_ma.image((0, 0, 1)))                              # D1 and D2 reversed
    lines = np.abs((turned - theirs)[:, j] - (turned - theirs)[:, i]).max()
    printed = levels(in_ma) - theirs
    assert np.abs((turned - theirs)[:200]).max() == pytest.approx(at_1T, abs=0.002)
    assert lines == pytest.approx(line, abs=0.002)
    assert np.abs(printed[:, j] - printed[:, i]).max() == pytest.approx(as_printed, abs=0.02)
    for record in (ma, za):
        note = " ".join(record.notes)
        assert f"up to {as_printed:.0f} MHz as printed" in note
        assert f"up to {lines:.1f} MHz once D1 and D2" in note
    for signs in ((1, -1, -1), (-1, 1, -1)):
        assert np.abs(levels(in_ma.rotated(np.diag(signs))) - theirs)[:200].max() > 13
    assert np.abs(theirs - 1e3 * in_za.system().levels()).max() > 20


# ---------------------------------------------------------------- Pr:Y2SiO5, quant-ph/0306169

PR = "pr141-y2sio5-1-3h4-fraval2003"


def pr_system(exchanged=False):
    """In the principal axes, which M and Q share."""
    assert library.load(PR).status == "disputed"
    v = values(PR)
    record = changed(PR, gx=v["gy"], gy=v["gx"]) if exchanged else library.load(PR)
    return record.spin_hamiltonian().system()


def test_pr_zero_field():
    levels = 1e3 * pr_system().levels()
    assert levels[2::2] - levels[:-2:2] == pytest.approx([10.19, 17.31], abs=0.005)


def test_pr_does_not_depend_on_the_euler_angles():
    h, B = built(PR), np.array([0.0732, 0.0173, -0.0219])
    R = principal([1.0, 2.0, 3.0], [1, 2, 3])                     # any rotation will do
    R = np.linalg.eigh(R)[1]
    assert h.rotated(R).system().levels(R @ B * np.sign(np.linalg.det(R))) == pytest.approx(
        h.system().levels(B), abs=1e-12)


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


def er_solve(params):
    return Hamiltonian(Ion("Er3+"), "C1").solve(params)


def er_levels(name):
    """The level scheme of the parameters that the record builds."""
    if name not in _solved:
        _solved[name] = er_solve(library.load(name).parameters())
    return _solved[name]


def test_er_parameters_are_the_printed_values():
    record = library.load("er-y2sio5-1-cf-jobbitt2022")
    params, carnall = record.parameters(), free_ion("Er3+")
    assert params["E0"] == 35491.3 and params["M0_cw"] == 3.86 and params["B44i"] == 1210.5
    for name in ("M2_cw", "M4_cw", "P4_cw", "P6_cw"):
        assert params[name] == carnall[name]
    assert not {"a_l", "a_Q", "Eavg", "M0", "P2"} & set(params)
    horvath = library.load("er-y2sio5-1-cf-horvath2018").parameters()
    assert horvath["M0_cw"] == carnall["M0_cw"] and horvath["P2_cw"] == carnall["P2_cw"]


@pytest.mark.parametrize("name", ER_SETS)
def test_er_crystal_field_strengths(name):
    v = library.load(name).parameters()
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
             for key, value in library.load(name).parameters().items()}
    ours = er_levels(name).energies[:15]
    assert np.abs(er_solve(other).energies[:15] - ours).max() == pytest.approx(moved, abs=0.1)


def test_er_horvath_splittings():
    z, y, _ = ER_SETS["er-y2sio5-1-cf-horvath2018"]
    assert library.load("er-y2sio5-1-cf-horvath2018").status == "transcribed"
    energies = er_levels("er-y2sio5-1-cf-horvath2018").energies
    shift_z, shift_y = energies[:8] - z, energies[8:15] - y
    assert np.ptp(shift_z) < 1 and np.ptp(shift_y) < 1
    assert shift_y.mean() - shift_z.mean() == pytest.approx(24.4, abs=0.5)  # regression: a miss


def symmetric(v, name):
    return np.array([[v[f"{name}_{min(a, b)}{max(a, b)}"] for b in "xyz"] for a in "xyz"])


@pytest.mark.parametrize("level, printed", [       # xx yy zz xy xz yz, Supplemental Table I, PDF
    (0, [2.10, 8.37, 5.49, -3.43, -3.21, 5.16]),                                      # p. 7
    (8, [2.04, 4.44, 7.94, -2.24, -3.40, 5.15])])
def test_er_horvath_g_is_turned_about_b(level, printed):
    """The note of the record: xz and yz of g g^T have the other sign; after the turn the two
    agree to 6 % of the largest element (regression bound)."""
    record = library.load("er-y2sio5-1-cf-horvath2018")
    g = symmetric(dict(zip(("g_xx", "g_yy", "g_zz", "g_xy", "g_xz", "g_yz"), printed)), "g")
    calculated = er_levels(record.id).g_tensor(level).G
    assert np.array_equal(np.sign((g @ g)[2, :2]), -np.sign(calculated[2, :2]))
    C2 = 2 * np.outer(record.axis("C2"), record.axis("C2")) - np.eye(3)
    turned = C2 @ g @ C2
    assert np.abs(turned @ turned - calculated).max() < 0.06 * np.abs(calculated).max()


@pytest.mark.parametrize("name, printed", [                 # g along D1, D2, b; Tables I and II
    ("er-y2sio5-1-cf-jobbitt2022", {0: [5.47, 11.06, 8.18], 8: [3.93, 6.82, 10.24]}),
    ("er-y2sio5-2-cf-jobbitt2022", {0: [14.65, 2.21, 3.13], 8: [12.37, 0.70, 5.01]})])
def test_er_jobbitt_g(name, printed):
    for level, g in printed.items():
        tensor = er_levels(name).g_tensor(level)
        assert [tensor.along(axis) for axis in np.eye(3)] == pytest.approx(g, abs=0.3)


# site, level of Table V, level index, per cent of g g^T and of A g^T that the check states
ER_TENSORS = [(1, "z1", 0, 2, 1), (1, "y1", 8, 5, 1.5), (2, "z1", 0, 4, 3.5), (2, "y1", 8, 2, 2)]


@pytest.mark.parametrize("site, label, level, percent, percent_A", ER_TENSORS)        # regression
def test_er_tensors_against_the_crystal_field(site, label, level, percent, percent_A):
    """Both records of the paper, both as built. The tensors, turned by the C2 of the record,
    agree with the field to the stated per cent of the largest element; A has one common negative
    factor to the estimate, and Q has the signs of the open-shell estimate."""
    record = library.load(f"er167-y2sio5-{site}-{label}-jobbitt2022")
    scheme = er_levels(f"er-y2sio5-{site}-cf-jobbitt2022")
    printed, ours = record.spin_hamiltonian(), spin_hamiltonian(scheme, level, "167Er")
    turned = printed.image(record.axis("C2"))
    calculated = scheme.g_tensor(level).G
    assert np.array_equal(np.sign((printed.g @ printed.g)[2, :2]), -np.sign(calculated[2, :2]))
    worst = 100 * np.abs(turned.g @ turned.g.T - calculated).max() / np.abs(calculated).max()
    assert worst <= percent + 0.5
    estimate, found = ours.A @ ours.g.T, turned.A @ turned.g.T
    factor = np.sum(estimate * found) / np.sum(estimate**2)
    assert -1.15 < factor < -0.95
    assert np.abs(found - factor * estimate).max() < (percent_A + 0.3) / 100 * np.abs(found).max()
    assert np.array_equal(np.sign(turned.Q), np.sign(ours.Q))
    assert np.trace(turned.Q) == pytest.approx(0, abs=1.5e-5)                       # GHz


# The basis of the papers: 4I15/2 and 4I13/2 alone (arXiv:1809.01058, supplement, PDF p. 8;
# arXiv:2206.09080, p. 5). Per cent of the largest element of g g^T there and with all states.
ER_BASIS = [("er167-y2sio5-1-z1-horvath2018", 0.05, 5.3), ("er167-y2sio5-1-y1-horvath2018", 0.05, 3.5),
            ("er167-y2sio5-1-z1-jobbitt2022", 0.08, 1.9), ("er167-y2sio5-1-y1-jobbitt2022", 0.04, 4.6),
            ("er167-y2sio5-2-z1-jobbitt2022", 0.09, 3.5), ("er167-y2sio5-2-y1-jobbitt2022", 0.07, 1.7)]
# (r3, R_Q, kappa) fitted to the 13 lines that arXiv:1809.01058 calculates (examples/literature),
# with a_l > 0 as the papers have it; for the other fields r3 goes with the printed a_l and
# r3 (1 - R_Q) with the printed a_Q.
ER_LINES = {"r3": 10.4957, "R_Q": 0.6311, "kappa": -0.2122, "gamma_inf": 1.0}
POSITIVE = replace(isotope("167Er"), mu=-isotope("167Er").mu)


def er_field(tensors):
    """The crystal-field record of the paper of these tensors, and the level index."""
    _, _, site, label, paper = tensors.split("-")
    return f"er-y2sio5-{site}-cf-{paper}", {"z1": 0, "y1": 8}[label]


def er_small(name):
    """The level scheme of the record in the states of 4I15/2 and 4I13/2 alone."""
    if (name, 9000) not in _solved:
        _solved[name, 9000] = Hamiltonian(Ion("Er3+"), "C1", truncate=9000).solve(
            library.load(name).parameters())
    return _solved[name, 9000]


def per_cent(ours, printed):
    return 100 * np.abs(ours - printed).max() / np.abs(printed).max()


@pytest.mark.parametrize("name, small, whole", ER_BASIS)
def test_er_g_follows_in_the_basis_of_the_paper(name, small, whole):
    field, level = er_field(name)
    record = library.load(name)
    turned = built(name).image(record.axis("C2"))
    printed = turned.g @ turned.g.T
    assert er_small(field).degeneracy.sum() == 30
    assert per_cent(er_small(field).g_tensor(level).G, printed) < small
    assert per_cent(er_levels(field).g_tensor(level).G, printed) == pytest.approx(whole, abs=0.06)
    assert "truncate=9000" in record.check
    crystal = library.load(field)
    assert "truncate=9000" in crystal.check and "truncate=9000" in " ".join(crystal.notes)
    assert "truncate=9000" in crystal.recipe["warning"]


@pytest.mark.parametrize("name, A, Q", [
    ("er167-y2sio5-1-z1-jobbitt2022", 0.03, 0.04), ("er167-y2sio5-1-y1-jobbitt2022", 0.10, 0.07),
    ("er167-y2sio5-2-z1-jobbitt2022", 0.16, 0.11), ("er167-y2sio5-2-y1-jobbitt2022", 0.15, 0.04)])
def test_er_A_and_Q_follow_without_a_fitted_number(name, A, Q):
    """The check of the four records: the constants come from another paper of the authors."""
    record = library.load(name)
    assert record.status == "recomputed" and f"to {A:.2f} % and Q to {Q:.2f} MHz" in record.check
    field, level = er_field(name)
    here, there = (library.load(n).values for n in (field, "er-y2sio5-1-cf-horvath2018"))
    r3 = ER_LINES["r3"] * here["a_l"]["value"] / there["A"]["value"]
    shell = ER_LINES["r3"] * (1 - ER_LINES["R_Q"]) * here["a_Q"]["value"] / there["Q"]["value"]
    ours = spin_hamiltonian(er_small(field), level, POSITIVE, r3=r3, R_Q=1 - shell / r3,
                            kappa=ER_LINES["kappa"], gamma_inf=1.0)
    turned = built(name).image(record.axis("C2"))
    assert per_cent(ours.A @ ours.g.T, turned.A @ turned.g.T) < A
    assert 1e3 * np.abs(ours.Q - turned.Q).max() < Q                                     # MHz


def test_er_hyperfine_levels_follow_from_the_field():
    """The constants reproduce the 13 lines they were fitted to, and the crystal-field column of
    Table IV (sixteen levels of Z1), to which nothing was fitted, to 0.5 MHz."""
    data = json.loads((Path(__file__).parents[1] / "examples" / "literature"
                       / "er_y2sio5_horvath2018.json").read_text(encoding="utf-8"))["hyperfine"]
    # odd q as built: the tables of the paper belong to the ion turned about b, and B is along D2
    scheme = er_small("er-y2sio5-1-cf-horvath2018")

    def levels(i, B=0.0):
        return 1e3 * hyperfine_levels(scheme, POSITIVE, (i,), [0, B, 0], **ER_LINES).energies

    off = [levels(i, B)[int(b) - 1] - levels(i, B)[int(a) - 1] - theirs
           for i, label in ((0, "Z1"), (8, "Y1")) for a, b, theirs, _, B in data["lines"][label]]
    assert len(off) == 13 and np.abs(off).max() < 0.4
    printed = 1e3 * np.array(data["Z1_zero_field_GHz"]["crystal field"])
    assert np.abs(levels(0) - levels(0)[0] - printed).max() == pytest.approx(0.50, abs=0.01)


# The sign of A. Measured zero-field lines of site 1: arXiv:1809.01058, supplement, Table V, PDF
# p. 11, typed from the page: (level, level, MHz), numbered from 1 in each multiplet (the paper's
# Y1 starts at 129).
CHEN_LINES = {
    "z1": [(1, 3, 880.0), (2, 4, 880.4), (6, 8, 953.5), (7, 9, 775.0), (7, 10, 1169.0),
           (8, 10, 824.7), (9, 11, 931.5)],
    "y1": [(7, 9, 1011.3), (7, 10, 1097.7), (8, 9, 667.7), (8, 10, 753.4), (9, 10, 85.2),
           (14, 16, 726.9)]}
TABLE_IV = [0, 0, .8643, .8645, 1.6455, 1.6672, 2.1919, 2.7385, 3.0662, 3.5237,      # same page,
            4.0143, 4.0437, 4.7145, 4.7154, 5.4199, 5.4199]      # spin Hamiltonian of Chen, GHz
HORVATH = {                          # g, A, Q (xx yy zz xy xz yz): supplement Table I, PDF p. 7
    "z1": ([2.10, 8.37, 5.49, -3.43, -3.21, 5.16],
           [200.80, 911.27, 586.95, -344.23, -362.61, 586.95],
           [9.32, -6.37, -2.95, 1.92, 2.26, -9.55]),
    "y1": ([2.04, 4.44, 7.94, -2.24, -3.40, 5.15],
           [271.96, 583.12, 1058.43, -293.37, -447.76, 684.97],
           [7.47, 0.93, -6.50, 3.62, 5.54, -9.27])}
CHEN = ([2.90, 8.90, 5.12, -2.95, -3.56, 5.57], [274.29, 827.50, 706.15, -202.52, -350.82, 635.15],
        [10.40, -5.95, -4.44, -9.12, -9.96, -14.32])
ER_SIGN = [(1, "z1", 14.05), (1, "y1", 179.06), (2, "z1", 384.29), (2, "y1", 140.81)]  # regression


def mhz(h, B=(0, 0, 0)):
    return 1e3 * h.system().levels(B)


def apart(levels):
    """Every difference of two levels, the pair (i, j) always at the same place."""
    i, j = np.triu_indices(len(levels), 1)
    return levels[j] - levels[i]


def reversed_A(h):
    return replace(h, A=-h.A)


def missed(h, lines):
    """Calculated minus measured, MHz, with the level numbers of the paper."""
    e = mhz(h)
    return np.array([e[j - 1] - e[i - 1] - measured for i, j, measured in lines])


def rms(x):
    return np.sqrt(np.mean(np.square(x)))


def best_pairs(h, lines):
    """rms miss with each line given to a pair of levels of its own, whichever suits."""
    cost = (np.array([line[2] for line in lines])[:, None] - apart(mhz(h))) ** 2
    return np.sqrt(cost[linear_sum_assignment(cost)].mean())


def er_note(name="er167-y2sio5-1-z1-jobbitt2022"):
    return " ".join(library.load(name).notes)


@pytest.mark.parametrize("site, label, most", ER_SIGN)
def test_er_sign_of_A_is_seen_in_the_lines(site, label, most, caplog):
    """The warning: how far a line between the same two levels moves with A alone reversed."""
    record = library.load(f"er167-y2sio5-{site}-{label}-jobbitt2022")
    h = record.spin_hamiltonian()
    moved = apart(mhz(reversed_A(h))) - apart(mhz(h))
    assert np.abs(moved).max() == pytest.approx(most, abs=0.01)
    assert f"by up to {np.abs(moved).max():.0f} MHz" in caplog.text
    assert "printed frequencies do not decide" in caplog.text
    assert f"{most:.1f}" in er_note()                             # the long version has all four
    k = np.argmax(np.abs(moved))                                  # that pair, as the user asks it
    i, j = (int(n[k]) for n in np.triu_indices(16, 1))
    one, two = (x.system().transition(i, j).frequency for x in (h, reversed_A(h)))
    assert 1e3 * abs(two - one) == pytest.approx(most, abs=0.01)


@pytest.mark.parametrize("site, label, most", ER_SIGN)
def test_er_A_and_Q_reversed_together(site, label, most):
    """Every interval stays, at zero field and in a field, and the order is inverted."""
    h = built(f"er167-y2sio5-{site}-{label}-jobbitt2022")
    both = replace(h, A=-h.A, Q=-h.Q)
    for B in ((0, 0, 0), (0.3, -0.2, 0.5)):
        assert np.diff(mhz(both, B)) == pytest.approx(np.diff(mhz(h, B))[::-1], abs=1e-6)


@pytest.mark.parametrize("label, root, worst, other", [("z1", 47, 75, 44), ("y1", 75, 143, 155)])
def test_er_site1_misses_the_measured_lines(label, root, worst, other, caplog):
    name = f"er167-y2sio5-1-{label}-jobbitt2022"
    h = library.load(name).spin_hamiltonian()
    miss = missed(h, CHEN_LINES[label])
    assert (round(rms(miss)), round(np.abs(miss).max())) == (root, worst)
    assert f"by {root} MHz rms, {worst} MHz at worst" in caplog.text
    assert round(rms(missed(reversed_A(h), CHEN_LINES[label]))) == other
    assert f"{len(miss)} lines: {root} / {other}." in er_note()


@pytest.mark.parametrize("name", ["er167-y2sio5-2-z1-jobbitt2022", "er167-y2sio5-2-y1-jobbitt2022"])
def test_er_site2_says_that_it_was_not_compared(name, caplog):
    library.load(name).spin_hamiltonian()
    assert "not compared with measured zero-field lines" in caplog.text


def test_er_rows_of_the_note_on_other_tensors():
    """Rows 3 and 4 of the note, and the computed a_l of its first sentence."""
    g_n = isotope("167Er").g_n
    rows = []
    for label in ("z1", "y1"):
        g, A, Q = (symmetric(dict(zip(("t_xx", "t_yy", "t_zz", "t_xy", "t_xz", "t_yz"), part)), "t")
                   for part in HORVATH[label])
        h = SpinHamiltonian.from_tensors(3.5, g=g, A=A / 1e3, Q=Q / 1e3, g_n=g_n)
        lines = CHEN_LINES[label]
        rows.append([rms(missed(h, lines)), rms(missed(reversed_A(h), lines)),
                     best_pairs(h, lines), best_pairs(reversed_A(h), lines)])
    assert rows[0] == pytest.approx([9.3, 44.8, 8.6, 28.4], abs=0.05)
    assert rows[1] == pytest.approx([4.1, 183.0, 4.1, 3.3], abs=0.05)
    note = er_note()
    assert "Z1: 9.3 / 45;" in note and "8.6 / 28." in note
    assert "4.1 / 183;" in note and "4.1 / 3.3." in note
    a_l = _MAGNETIC * g_n * _R_MINUS_3["Er3+"] / 29.9792458               # GHz to cm^-1
    assert a_l == pytest.approx(-0.005164, abs=5e-7) and f"{a_l:.6f} cm^-1" in note


@pytest.mark.parametrize("site, measured, most", [                      # ref. [25] in Table V
    (1, [10.40, -5.95, -4.44, -9.12, -9.96, -14.32], 14),
    (2, [-10.5, -19.5, 30.0, -22.8, -3.1, -17.7], 28)])
def test_er_Q_differs_from_the_measured_set(site, measured, most):
    Q = 1e3 * built(f"er167-y2sio5-{site}-z1-jobbitt2022").Q
    ref = symmetric(dict(zip(("Q_xx", "Q_yy", "Q_zz", "Q_xy", "Q_xz", "Q_yz"), measured)), "Q")
    assert np.abs(Q - ref).max() == pytest.approx(most, abs=0.5)


# ---------------------------------------------------------------- Er:CaWO4, arXiv:2601.16362

CAWO4 = "er167-cawo4-z1-marsh2026"
G_N = -0.1618                  # not printed: inferred from the critical fields of Table II
TABLE_II = [(5, 6, 0, 1.569, 449.6, 2.04), (13, 14, 0, 1.587, 441.8, 1.93),          # p. 5:
            (14, 15, 0, 1.980, 445.6, 1.24), (6, 7, 0, 1.997, 455.4, 1.26),  # states, axis of B,
            (12, 14, 2, 4.208, 77.40, 1240)]                     # T, MHz, |S2| in MHz/T^2


def cawo4(g_n=G_N, **other):
    assert library.load(CAWO4).status == "recomputed"
    return changed(CAWO4, **other).spin_hamiltonian(g_n).system()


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
    """What the default gives. Regression values: off by 0.005 to 0.014 T from the printed."""
    b, _ = critical(cawo4(g_n=None), *row[:4])
    assert b == pytest.approx(tesla, abs=2e-4)


def test_cawo4_S2_at_a_given_field_is_no_test_of_g_n():
    """The note: within the rounding of Q_xx, at 4.208 T. Regression values."""
    found = [half_curvature(cawo4(Q_xx=q, Q_yy=q, Q_zz=-2 * q).transition(12, 14, (0, 0, 4.208)))
             for q in (1.675, 1.685)]
    assert found == pytest.approx([1415, 1069], abs=2)


def test_cawo4_zero_field():
    """Table I, p. 5, printed to 0.1 MHz: off by up to 1 MHz with the printed tensors, under
    0.08 MHz with another A_zz and Q_xx. The offsets are regression values. Its |S2| of the clock
    line, 127.8e3 GHz/T^2, is the full second derivative."""
    lines = [(0, 15, 3.4844), (1, 13, 3.3759), (3, 11, 3.0272), (5, 9, 2.3328)]

    def off(system):
        levels = system.levels()
        return np.array([1e3 * (levels[j] - levels[i] - ghz) for i, j, ghz in lines])

    assert off(cawo4()) == pytest.approx([-0.04, -0.11, -0.41, -0.98], abs=0.02)
    other = cawo4(A_zz=-130.49, Q_xx=1.697, Q_yy=1.697, Q_zz=-3.394)
    assert np.abs(off(other)).max() < 0.08
    full = np.abs(np.linalg.eigvalsh(cawo4().transition(0, 15).curvature)).max()
    assert full == pytest.approx(127.8e3, abs=50)


# ---------------------------------------------------------------- Nd:YVO4, arXiv:1002.2917

def test_nd_g_values():
    for level, across, along in (("z1", 2.361, 0.915), ("y1", 0.28, 1.13)):
        h = built(f"nd-yvo4-{level}-afzelius2010")
        assert h.g == pytest.approx(np.diag([across, across, along])) and h.I == 0


@pytest.mark.parametrize("degrees, ratio", [(45, 0.270), (51, 0.278)])            # p. 4
def test_nd_branching_ratio(degrees, ratio):
    """Effective spins 1/2 of the built objects in one field at theta from c: R_par is the
    strength that changes the spin state over the one that keeps it."""
    t = np.radians(degrees)
    states = []
    for level in ("z1", "y1"):
        recomputed(f"nd-yvo4-{level}-afzelius2010")
        system = built(f"nd-yvo4-{level}-afzelius2010").system()
        states.append(np.linalg.eigh(system.hamiltonian((np.sin(t), 0, np.cos(t))))[1])
    p = np.abs(states[0].conj().T @ states[1]) ** 2
    assert p[0, 1] / p[0, 0] == pytest.approx(ratio, abs=5e-4)


# ---------------------------------------------------------------- the axes (D1, D2, b)

def test_crystal_axes(caplog):
    """The nearest rotation of the printed D1, D2, b, ready for rotated()."""
    for name in (n for n in IDS if "eu151" in n or "horvath" in n):
        record = library.load(name)
        caplog.clear()
        with caplog.at_level(logging.WARNING, "starkfield.library"):
            R = record.crystal_axes()
        assert R @ R.T == pytest.approx(np.eye(3), abs=1e-12)
        assert np.linalg.det(R) == pytest.approx(1)
        printed = np.array([record.axis(a) for a in ("D1", "D2", "C2")])
        assert R == pytest.approx(printed, abs=5e-5)
        if "ma2017" in name:                               # 4.9e-5 off: said, and the warning once
            assert len(caplog.records) > 0 and "off from orthogonal by 4.9e-05" in caplog.text
            assert caplog.records[0].getMessage().count("does not follow") == 1
        elif record.kind == "spin_hamiltonian":
            assert not caplog.records
        if record.kind == "spin_hamiltonian":
            turned = record.spin_hamiltonian().rotated(R)            # no hand step
            assert turned.system().levels(R @ FIELD) == pytest.approx(
                record.spin_hamiltonian().system().levels(FIELD), abs=1e-12)
    assert library.load("er-y2sio5-1-cf-horvath2018").crystal_axes() == pytest.approx(np.eye(3))


@pytest.mark.parametrize("name, why", [
    ("er167-y2sio5-1-z1-jobbitt2022", "does not give D1, D2 and b"),
    ("nd-yvo4-z1-afzelius2010", "does not give D1, D2 and b"),
    ("pr141-y2sio5-1-3h4-fraval2003", "principal axes")])
def test_no_crystal_axes(name, why):
    with pytest.raises(ValueError, match=f"{name} has no crystal axes, since .*{why}"):
        library.load(name).crystal_axes()


def test_left_handed_axes_are_refused():
    record = library.load("er-y2sio5-1-cf-horvath2018")
    record.recipe["axes"]["D1"] = {"vector": [-1, 0, 0]}
    with pytest.raises(ValueError, match="left-handed"):
        record.crystal_axes()


def test_axis_in_small_letters():
    with pytest.raises(ValueError, match="has no axis 'c2': did you mean 'C2'"):
        library.load("er167-y2sio5-1-z1-jobbitt2022").axis("c2")


# ---------------------------------------------------------------- faulty recipes

TENSOR = "er167-y2sio5-1-z1-jobbitt2022"
ANGLES = "eu151-y2sio5-1-7f0-zambrini2017"
CRYSTAL = "er-y2sio5-1-cf-jobbitt2022"
SIX = ["Q_xx", "Q_yy", "Q_zz", "Q_xy", "Q_xz", "Q_yz"]


def unit_of(*names, unit):
    def change(record):
        for name in names:
            record.values[name]["unit"] = unit
    return change


def recipe(**new):
    def change(record):
        for key, value in new.items():
            record.recipe.pop(key, None) if value is None else record.recipe.update({key: value})
    return change


def in_recipe(key, part, value):
    def change(record):
        record.recipe[key].pop(part) if value is None else record.recipe[key].update({part: value})
    return change


@pytest.mark.parametrize("name, change, says", [
    (TENSOR, recipe(Q=SIX[:5]), "needs 3 or 6 names for Q"),
    (TENSOR, recipe(Q=SIX + SIX[:3]), "needs 3 or 6 names for Q"),
    (TENSOR, recipe(Q=None, q=SIX), "has the unknown key 'q'"),
    (TENSOR, recipe(Q=["Q_yx"] + SIX[1:]), "names 'Q_yx' for Q, which is not in values"),
    (TENSOR, unit_of("Q_xx", unit="GHz"), "reads Q_xx for Q in 'GHz', which has to be MHz"),
    (TENSOR, unit_of("g_xx", unit="MHz"), "reads g_xx for g in 'MHz', which has to be 1"),
    (TENSOR, recipe(g=None, A=None, Q=None), "gives no tensor"),
    (ANGLES, recipe(passive=None), "so needs passive, true or false"),
    (ANGLES, recipe(passive="yes"), "so needs passive, true or false"),
    (ANGLES, recipe(convention=None), "needs the convention 'zyz'"),
    (ANGLES, recipe(convention="xyz"), "needs the convention 'zyz'"),
    (ANGLES, unit_of("alpha_Q", unit="rad"), "reads alpha_Q for the angles of Q in 'rad'"),
    (ANGLES, unit_of("alpha_C2", unit="rad"), "reads alpha_C2 for axis C2 in 'rad'"),
    (ANGLES, in_recipe("M", "principal", ["g1", "g2"]), "needs 3 names for M"),
    (ANGLES, in_recipe("M", "principal", None), "needs 'principal'"),
    (ANGLES, in_recipe("M", "angels", [1, 2, 3]), "needs 'principal'"),
    (ANGLES, in_recipe("axes", "C2", {"row": 3, "angles": []}), "for axis C2"),
    (ANGLES, in_recipe("axes", "C2", {"vector": [0, 0]}), "for the vector of axis C2"),
    (CRYSTAL, unit_of("F2", unit="meV"), "reads F2 for the crystal field in 'meV'"),
    (CRYSTAL, recipe(leave_out=["a_l", "a_q"]), "names 'a_q' for leave_out"),
    (CRYSTAL, recipe(ratios=None), "lacks 'ratios'"),
    (CRYSTAL, recipe(Q=SIX), "has the unknown key 'Q'"),
    (TENSOR, lambda record: record.recipe.clear(), "is missing")])
def test_faulty_recipe(name, change, says):
    record = library.load(name)
    change(record)
    build = record.parameters if record.kind == "crystal_field" else record.spin_hamiltonian
    for call in (build, lambda: record.axis("C2")):
        with pytest.raises(ValueError, match=re.escape(says)) as error:
            call()
        assert str(error.value).startswith(f"the recipe of {record.id} ")
        assert "\n" not in str(error.value)


@pytest.mark.parametrize("name", IDS)
def test_shipped_recipes_pass(name):
    library.load(name)._check_recipe()


def test_record_file_without_a_recipe(monkeypatch):
    """It loads and shows its numbers; only building from it is refused."""
    plain = library._read(TENSOR)
    del plain["recipe"]
    monkeypatch.setattr(library, "_read", lambda name: plain)
    record = library.load(TENSOR)
    assert "A_xx     = 317.2 MHz" in repr(record)
    with pytest.raises(ValueError, match="is missing, so nothing can be built"):
        record.spin_hamiltonian()


def test_a_traceless_Q_from_two_names():
    """null as the third name of Q: Q_zz = -(Q_xx + Q_yy); any other place for it is refused."""
    record = library.load(CAWO4)
    two = replace(record, recipe={**record.recipe, "Q": ["Q_xx", "Q_xx", None]})
    q = two.spin_hamiltonian(g_n=-0.16).Q
    assert q[2, 2] == -2 * q[0, 0] and np.trace(q) == 0
    for wrong in (["Q_xx", None, "Q_zz"], ["Q_xx", "Q_xx", None, None, None, None]):
        with pytest.raises(ValueError, match="not in values"):
            replace(record, recipe={**record.recipe, "Q": wrong}).spin_hamiltonian(g_n=-0.16)
    with pytest.raises(ValueError, match="not in values"):
        replace(record, recipe={**record.recipe, "g": ["g_xx", "g_xx", None]}).spin_hamiltonian()
