# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""A table of several curves is not taken as one: angle, temperature and field series."""
import subprocess
import sys

import numpy as np
import pytest

from starkfield import _curves
from starkfield._curves import SEVERAL
from starkfield.gui import state
from starkfield.readers import read as read_table
from starkfield.recipe import Recipe

FIELD = np.linspace(100.0, 500.0, 41)
EPR = Recipe.load("epr_spectrum").filled(T=8, frequency=9.6)


def table(path, names, *columns):
    rows = zip(*(np.asarray(c).tolist() for c in columns))
    path.write_text("\n".join([",".join(names), *(",".join(map(str, r)) for r in rows)]) + "\n")
    return path


def sweeps(path, second, name="angle (deg)", back=False, jitter=0.0):
    """A field sweep for each value of ``second``, the same numbers whatever it is."""
    field = np.concatenate([FIELD[::-1] if back and i % 2 else FIELD for i in range(len(second))])
    rng = np.random.default_rng(1)
    value = np.repeat(second, len(FIELD)) + jitter * rng.standard_normal(len(field))
    return table(path, ["Field (mT)", name, "Intensity"], field, value, rng.random(len(field)))


# ------------------------------------------------------------------ the rule, case by case
# A case: the x of each sweep, how many sweeps, the further columns, and what is expected:
# "one" curve without a word, "asks COLUMN", "warns COLUMN", or (curve=..., the sweeps taken).

RNG = np.random.default_rng(1)


def each(values, n=len(FIELD)):
    """One value through each sweep of n rows."""
    return np.repeat(values, n)


def read(values, noise, n=len(FIELD)):
    return each(values, n) + noise * RNG.standard_normal(n * len(values))


def ramp(values, rise, n=len(FIELD)):
    """A value at each sweep that rises by ``rise`` within it."""
    return each(values, n) + rise * (np.tile(np.linspace(0, 1, n), len(values)) - 0.5)


def glitch(values, row, wrong):
    values = values.copy()
    values[row] = wrong
    return values


def flicker(values, digit, n=len(FIELD)):
    """Readings rounded to ``digit`` that go to and fro by one."""
    return np.round(each(np.asarray(values, float), n) + digit * RNG.integers(0, 2, n * len(values)), 6)


def late(values, rows):
    return np.r_[values[:1].repeat(rows), values[:-rows]]


def case(name, expected, columns, x=FIELD, sweeps=None, kind="epr-spectrum"):
    sweeps = sweeps or len(next(iter(columns.values()))) // len(x)
    return pytest.param(kind, np.tile(x, sweeps), len(x), columns, expected, id=name)


UP_DOWN = np.r_[FIELD, FIELD[::-1]]
STEPS = 10 + 0.5 * np.arange(21)
UNEVEN = [5, 10, 10.5, 20, 40]
LOOP = np.r_[np.linspace(0, 7, 15), np.linspace(6.5, -7, 28), np.linspace(-6.5, 7, 28)]
CLOSED = np.r_[np.linspace(7, -7, 29), np.linspace(-6.5, 7, 28)]          # ends where it begins
FROM_0 = np.r_[LOOP[:43], np.linspace(-6.5, 0, 14)]
SCAN = np.linspace(2.0, 300.0, 100)
E = np.linspace(2.0, 20.0, 19)
Q = each([1.0, 1.5, 2.0], 19)
MH = {"kind": "magnetization"}
CASES = [
    # set values: beyond 5 % (an angle, a wavelength: any difference) asks; else a warning
    case("angles", "asks angle", {"angle (deg)": each(np.arange(0, 181, 5))}),
    case("angles by 1 deg", (150, [150]), {"angle (deg)": each(np.arange(181))}),
    case("angles by 2 deg", (300, [150]), {"angle (deg)": each(np.arange(0, 360, 2))}),
    case("angles by 0.5 deg", (90, [2]), {"angle (deg)": each(np.arange(89, 92, 0.5))}),
    case("T by 2 K", (250, [25]), {"T (K)": each(np.arange(200, 301, 2))}),
    case("T by 0.5 K at 290 K", "warns T", {"T (K)": each(np.arange(290, 293, 0.5))}),
    case("T 2.00 and 2.03", "warns T", {"T (K)": each([2.0, 2.03])}),
    case("power 1.00 and 1.02", "warns power", {"power (mW)": each([1.0, 1.02])}),
    case("a counter of repeats", "warns repeat", {"repeat": each([1, 2, 3])}),
    case("small unit", (2e-10, [1]), {"power (W)": each([1e-10, 2e-10, 4e-10, 8e-10])}),
    case("H 1000 and 1001 Oe", "one", {"H (Oe)": each([1000, 1001])}),
    case("H 1000 and 1012 Oe", "warns H", {"H (Oe)": each([1000, 1012])}),
    case("two columns", ([45, 30], [3]), {"th": each([0, 45], 82),
                                          "ph": np.tile(each([0, 30]), 2)}),
    case("a wrong reading", "asks T", {"T (K)": glitch(each([5, 10, 20, 40]), 50, 300)}),
    case("up and down, set T", "warns T", {"T (K)": each([8.0, 8.04])}, UP_DOWN[:41], 2),
    case("direction of the sweep", "asks direction", {"direction": each([1, -1])}),
    case("a range code that changes", "warns range",
         {"range": np.r_[each([1]), each([1], 20), each([2], 21)]}),
    # readings: refused beyond 5 % and 3 times what they move in a sweep, else a warning
    case("repeats", "one", {"T (K)": read([8, 8, 8], 0.01)}),
    case("T 2.000 and 2.015", "warns T", {"T (K)": read([2.0, 2.015], 0.002)}),
    case("T 8.00 and 8.04", "warns T", {"T (K)": read([8.0, 8.04], 0.001)}),
    case("power read as 1.00 and 1.02", "warns power", {"power (mW)": read([1.0, 1.02], 0.001)}),
    case("T 5 and 50 K", "asks T", {"T (K)": read([5, 50], 0.05)}),
    case("21 steps of 0.5 K, 0.2 K drift", "asks T", {"T (K)": ramp(STEPS, 0.2)}),
    case("21 steps of 0.5 K, 0.3 K drift", "asks T", {"T (K)": ramp(STEPS, 0.3)}),
    case("uneven steps, curve=10", (10, [1]), {"T (K)": ramp(UNEVEN, 0.2)}),
    case("uneven steps, curve=10.25", "no value", {"T (K)": ramp(UNEVEN, 0.2)}),
    case("a reference 10 % apart", "asks ref", {"ref": read([1.0, 1.05, 1.1], 0.002)}),
    # what runs on through the file is no second axis
    case("drift through repeats", "warns T", {"T (K)": np.linspace(8, 9, 5 * len(FIELD))}),
    case("point number", "one", {"point": np.arange(2 * len(FIELD))}),
    case("time with a pause", "one",
         {"time (s)": 10.0 * np.arange(82) + each([0, 2000])}),
    case("T settles in one sweep", "one", {"T (K)": 8 + np.exp(-np.arange(41) / 5)}),
    case("a stepped thermometer", "one", {"T (K)": np.round(np.linspace(4, 4.5, 41), 1)}),
    # loops and short curves
    case("virgin loops", (45, [1]), {"angle": each([0, 45, 90], len(LOOP))}, LOOP,
         kind="magnetization"),
    case("closed loops", "warns angle", {"angle": each([0, 45, 90], len(CLOSED))}, CLOSED,
         kind="magnetization"),
    case("3 points a curve", "warns angle", {"angle": each([0, 30, 60, 90], 3)},
         np.linspace(1.0, 7.0, 3), kind="magnetization"),
    case("3 points a curve, curve=30", (30, [1]), {"angle": each([0, 30, 60, 90], 3)},
         np.linspace(1.0, 7.0, 3), kind="magnetization"),
    case("a loop, T read", "one", {"T_s (K)": 2 + 0.01 * RNG.standard_normal(len(LOOP))}, LOOP,
         kind="magnetization"),
    case("a loop, T up at high field", "one", {"T_s (K)": 2 + 0.1 * (np.abs(LOOP) > 4)}, LOOP,
         kind="magnetization"),
    case("a loop with time", "one", {"time (s)": 10.0 * np.arange(len(LOOP))}, LOOP,
         kind="magnetization"),
    case("scans at two fields", "asks H", {"H (T)": each([0.1, 5.0], 100)}, SCAN,
         kind="susceptibility"),
    case("ZFC and FC", "asks mode", {"mode": each(["ZFC", "FC"], 100)}, SCAN,
         kind="susceptibility"),
    # a map against |Q| that the recipe takes
    case("H at constant Q", "one", {"Q": Q, "H": Q}, E, kind="neutron-spectrum"),
    case("numbered spectra, Q moves", "one",
         {"Q": Q + 0.01 * np.tile(E, 3), "spectrum": each([1, 2, 3], 19)}, E,
         kind="neutron-spectrum"),
    case("T that follows Q", "asks T", {"Q": each([1.0, 2.0], 19), "T (K)": each([5, 50], 19)},
         E, kind="neutron-spectrum"),
    case("two T at the same Q", "asks T",
         {"Q": np.tile(each([1.0, 2.0], 19), 2), "T (K)": each([5, 50], 38)}, E,
         kind="neutron-spectrum"),
    # sweeps that fly back: what is refused, what is read, and the whole sweeps that are taken
    *[case(f"T flickers by its last digit, {n} rows", (10, [0]), {"T (K)": flicker([10, 20, 30], 0.01, n)},
           np.linspace(100.0, 500.0, n)) for n in (41, 2000)],
    *[case(f"encoder flickers at 45 deg, {n} rows", (45, [1]),
           {"angle (deg)": flicker([0, 45, 90], 0.1, n)}, np.linspace(100.0, 500.0, n))
      for n in (41, 2000)],
    case("repeats, T flickers", "one", {"T (K)": flicker([10, 10, 10], 0.01)}),
    case("noisy encoder 80-84 deg", "asks angle", {"angle (deg)": read([80, 82, 84], 0.3)}),
    case("noisy encoder, curve=82", (82, [1]), {"angle (deg)": read([80, 82, 84], 0.3)}),
    case("noisy encoder 170-178 deg", (174, [1]), {"angle (deg)": read([170, 174, 178], 0.5)}),
    case("noisy encoder 0-4 deg", (0, [0]), {"angle (deg)": read([0, 2, 4], 0.3)}),
    case("noisy encoder, steps of 5 deg", (20, [4]), {"angle (deg)": read(np.arange(0, 46, 5), 1.0)}),
    case("wavemeter 1530-1540 nm", "asks laser", {"laser (nm)": read(np.arange(1530, 1541, 2), 0.01)}),
    case("resonant map", "asks excitation", {"excitation (nm)": each(np.arange(975.0, 986))},
         np.linspace(970.0, 990.0, 41), kind="optical-spectrum"),
    case("a second reading of x", "one", {"gauss (G)": 10 * np.tile(FIELD, 2) + read([3, 3], 0.5)}),
    case("T 5 to 300 K through 60 spectra", "warns T", {"T (K)": np.linspace(5, 300, 60 * 41)}),
    case("laser lags three rows", "warns laser", {"laser (nm)": late(read(np.arange(1530, 1540, 2), 0.02), 3)}),
    case("T lags two rows", (20, [1]), {"T (K)": np.roll(each([10, 20, 30]), 2)}),
    case("angle lags two rows, 1 deg", (2, [2]), {"angle (deg)": late(each(np.arange(6)), 2)}),
    case("bad first reading", (20, [1]), {"T (K)": glitch(each([10, 20, 30]), 41, 999)}),
    case("no reading at the change", (20, [1]), {"T (K)": glitch(each([10.0, 20, 30]), [40, 41, 42], np.nan)}),
    case("a sweep without a reading", (20, [1]),
         {"T (K)": glitch(each([10.0, 20, 30]), slice(82, 123), np.nan)}),
    case("repeats with the helium level", "warns helium", {"helium (%)": each([85.2, 84.1, 83.0])}),
    case("repeats on two days", "warns date", {"date": each(["2026-12-31", "2027-01-01"])}),
    case("repeats, one T logged for each", "warns T", {"T (K)": each([8.00, 8.01, 8.03])}),
    case("repeats, one frequency for each", "warns frequency",
         {"frequency (GHz)": each([9.60012, 9.60009, 9.60021])}),
    case("T in words", "asks label", {"label": each(["1.8 K", "5.0 K", "10.0 K"])}),
    case("T in words, loops", "warns label", {"label": each(["0.1T", "1.0T"], len(CLOSED))}, CLOSED, **MH),
    case("delay time in us", "asks delay time", {"delay time (us)": each([1, 2, 5])}),
    case("time of day", "one", {"when": [f"{10 + i // 60}:{i % 60:02d}" for i in range(82)]}),
    case("loop, day.month.year", "one", {"day": each(["31.12.2026", "01.01.2027"], 36)[:71]}, LOOP, **MH),
    case("T only in the first row of a sweep", "asks T",
         {"T (K)": np.where(np.arange(123) % 41, np.nan, each([10.0, 20, 30]))}),
    case("loop, T settles", "one", {"T_s (K)": 10 + 0.1 * np.exp(-np.arange(71) / 20)}, LOOP, **MH),
    case("repeats, T one digit apart", "warns T", {"T (K)": each([10.00, 10.01])}),
    case("a drift by little through repeats", "one", {"T (K)": np.linspace(8, 8.05, 5 * 41)}),
    # one loop M(H): the instrument drifts and flickers
    case("loop, T flickers", "one", {"T_s (K)": flicker([10], 0.01, len(LOOP))}, LOOP, **MH),
    case("loop, T drifts by digits", "one", {"T_s (K)": np.round(np.linspace(10, 10.03, 71), 2)},
         LOOP, **MH),
    case("loop, helium level", "one", {"helium (%)": np.linspace(80, 78.5, 71)}, LOOP, **MH),
    case("loop, helium level in whole %", "one", {"helium (%)": np.round(np.linspace(80.4, 77.6, 71))},
         LOOP, **MH),
    case("loop, pressure to 2 digits", "one", {"p (mbar)": flicker([1.2e-3], 1e-4, 71)}, LOOP, **MH),
    case("loop, time in minutes", "one", {"time (min)": np.arange(71) // 6}, LOOP, **MH),
    case("loop, time in 0.1 h", "one", {"time (h)": np.round(np.arange(71) / 90, 1)}, LOOP, **MH),
    case("loop, midnight", "one", {"date": each(["2026-12-31", "2027-01-01"], 36)[:71]}, LOOP, **MH),
    case("loop, midnight as a number", "one", {"date": each([20261231, 20270101], 36)[:71]}, LOOP,
         **MH),
    # isotherms: the T that is taken tells them apart
    *[case(f"isotherms {step} K apart at 100 K, set point", "one",
           {"T (K)": read(100 + step * np.arange(4), 0.01, 57), "set (K)": each(100 + step * np.arange(4), 57)},
           CLOSED, **MH) for step in (1, 5)],
    case("isotherms 40 to 44 K, two thermometers", "one",
         {"T (K)": read([40, 42, 44], 0.01, 41), "T2 (K)": read([40.3, 42.3, 44.3], 0.01, 41)},
         np.linspace(0, 7, 41), **MH),
    case("angles at a T that wobbles", "asks angle",
         {"T (K)": each([2.00, 2.01, 2.02]), "angle (deg)": each([0, 45, 90])},
         np.linspace(0, 7, 41), **MH),
    # x does not fly back: read, with a warning
    case("up and down, noisy encoder", "warns angle", {"angle (deg)": read(np.arange(0, 21, 5), 1, 82)},
         UP_DOWN),
    case("up and down, curve=10", (10, [2]), {"angle (deg)": read(np.arange(0, 21, 5), 0.5, 82)}, UP_DOWN),
    case("closed loops, curve=45", (45, [1]), {"angle": each([0, 45, 90], 57)}, CLOSED, **MH),
    case("closed loops, no reading at the change", "warns angle",
         {"angle": glitch(each([0.0, 45, 90], 57), [56, 57, 113, 114], np.nan)}, CLOSED, **MH),
    case("loops from 0, angle 80 to 84", "warns angle", {"angle (deg)": read([80, 82, 84], 0.2, 57)},
         FROM_0, **MH),
    case("loops from 0, 19 angles", "warns angle", {"angle (deg)": read(np.arange(0, 91, 5), 1, 57)},
         FROM_0, **MH),
    case("one zigzag, T 5 to 300 K", "warns T", {"T (K)": np.linspace(5, 300, 820)}, UP_DOWN),
]
NAMES = {"epr-spectrum": ("Field (mT)", "fields", "signal", {"T": 8, "frequency": 9.6}, {}),
         "optical-spectrum": ("E (nm)", "energy", "signal", {"T": 5}, {}),
         "magnetization": ("B", "B", "M", {"T": 2}, {"B": "T", "I": "mu_B"}),
         "susceptibility": ("T (K)", "T", "chi", {"field": 0.1}, {"I": "emu/mol"}),
         "neutron-spectrum": ("E (meV)", "energy", "intensity", {"T": 5}, {})}


@pytest.mark.parametrize("kind, x, n, columns, expected", CASES)
def test_the_rule(tmp_path, kind, x, n, columns, expected):
    name, argument, data, options, units = NAMES[kind]
    path = table(tmp_path / "t.csv", [name, *columns, "I"], x, *columns.values(),
                 np.arange(float(len(x))))                       # which rows were taken
    mapped = {argument: name.split(" (")[0], data: "I"}
    if "Q" in columns:
        mapped["_Q"] = "Q"
    if kind == "magnetization" and "T (K)" in columns:
        mapped, options = mapped | {"T": "T"}, {}
    recipe = Recipe(kind, columns=mapped, options=options, units=units)
    if expected == "one" or expected[:5] == "warns":
        data = recipe.apply(path)
        said = [note for note in data.notes if SEVERAL in note]
        assert len(data) == len(x) and len(said) == (expected != "one")
        if said:
            assert f" differ in '{expected[6:]}' (" in said[0] and "curve=together" in said[0]
            assert any(SEVERAL in line for line in data.history)
            assert not any(SEVERAL in n for n in recipe.filled(curve="together").apply(path).notes)
    elif expected == "no value":
        with pytest.raises(ValueError, match="has no value"):
            recipe.filled(curve=10.25).apply(path)
    elif isinstance(expected, str):
        with pytest.raises(ValueError, match=f"column '{expected[5:]}' has") as said:
            recipe.apply(path)
        assert all(way in str(said.value) for way in ("curve=", "curve=together", "ignore="))
        assert len(recipe.filled(curve="together").apply(path)) == len(x)
    else:
        value, taken = expected
        got = recipe.filled(curve=value).apply(path).y
        assert sorted(set((got // n).astype(int))) == taken and len(got) == n * len(taken)


@pytest.mark.parametrize("kind, x, n, columns, expected", [
    c for c in CASES if c.values[4] != "one"])
def test_every_value_offered_takes_its_sweeps(tmp_path, kind, x, n, columns, expected):
    """The curves of all values together are the file, none of its rows twice; where x flies back
    each is whole sweeps; and the value typed in is that of the column in the curve."""
    name, argument, data, options, units = NAMES[kind]
    path = table(tmp_path / "t.csv", [name, *columns, "I"], x, *columns.values(), np.arange(float(len(x))))
    mapped = {argument: name.split(" (")[0], data: "I"} | ({"_Q": "Q"} if "Q" in columns else {})
    if kind == "magnetization" and "T (K)" in columns:
        mapped, options = mapped | {"T": "T"}, {}
    recipe = Recipe(kind, columns=mapped, options=options, units=units)
    _, ask, warn = _curves._axes(read_table(path), kind, mapped, set())
    axis = (ask or warn)[0]
    column = next(c for k, c in columns.items() if k.split(" (")[0] == axis.name)
    if isinstance(column[0], str):
        return
    said = _curves._levels(axis)[2]
    assert len(said) > 1
    rows, whole = [], len(_curves._sweeps(np.asarray(x, float))) > 1
    for value in said:
        cut = _curves.one_curve(read_table(path), kind, mapped, {}, [value, "together"], [])
        assert not any("also hold" in note for note in cut.meta["_tell"])
        got = cut.columns["I"].astype(int)
        assert np.nanmedian(column[got]) == pytest.approx(float(value), abs=1e-9 + 1.01 * axis.apart)
        assert not whole or len(got) % n == 0 and len(np.unique(got // n)) * n == len(got)
        rows += got.tolist()
    lost = {i for p, v in zip(axis.parts, axis.values) if np.isnan(v) for i in p}
    assert sorted(rows) == sorted(set(range(len(x))) - lost)
    if len(columns) == 1:
        assert len(recipe.filled(curve=said[0]).apply(path)) > 0


WIDE, ZOOM = (100, 500), (200, 400)


@pytest.mark.parametrize("windows", [
    (WIDE, ZOOM), (WIDE, ZOOM, WIDE), (WIDE, WIDE, ZOOM, ZOOM), (WIDE, (150, 500)) * 2, (WIDE,) * 5 + (ZOOM,) * 5,
    (ZOOM, WIDE, ZOOM), (WIDE, (380, 420), (300, 340), (250, 290), (200, 240)), (WIDE, (400, 500), (420, 480)), ((500, 100), (400, 200), (450, 130))], ids=str)
def test_sweeps_of_different_ranges(tmp_path, windows):
    """A survey and then zooms: each angle is its own sweep, also with a wrong x in one of them."""
    x = np.concatenate([np.linspace(*w, 41) for w in windows])
    angle = each(10 * np.arange(len(windows)))
    for wrong in (None, 999.0):
        if wrong:
            x[20] = wrong
        path = table(tmp_path / "w.csv", ["Field (mT)", "angle (deg)", "Intensity"], x, angle, np.arange(float(len(x))))
        with pytest.raises(ValueError, match=f"'angle' has {len(windows)} values"):
            EPR.apply(path)
        for i in range(len(windows)):
            assert EPR.filled(curve=10 * i).apply(path).y.tolist() == list(range(41 * i, 41 * i + 41))


def test_points_on_the_way_back_go_with_their_sweep():
    x = np.r_[np.linspace(100, 500, 41), 400, 300, 200]
    assert [len(s) for s in _curves._sweeps(np.tile(x, 3))] == [44, 44, 44]


@pytest.mark.parametrize("windows", [
    (WIDE, (100, 200), (300, 400)),                                    # the second zoom begins above the first
    (WIDE, (450, 130), (150, 500)),                                    # down, then up: x only turns
])
def test_a_pick_that_holds_two_curves_says_so(tmp_path, windows):
    x = np.concatenate([np.linspace(*w, 41) for w in windows])
    for noise in (0, 1):
        path = table(tmp_path / "p.csv", ["Field (mT)", "angle (deg)", "Intensity"], x, read([0, 30, 60], noise),
                     np.arange(123.0))
        said = [n for v in (0, 30, 60) for n in _curves.one_curve(
            read_table(path), "epr-spectrum", {"fields": "Field", "signal": "Intensity"}, {},
            [str(_nearest(path, v)), "together"], []).meta["_tell"] if "also hold" in n]
        assert said and all(n.startswith(SEVERAL) and "Give a file of one curve" in n for n in said)
    data = EPR.filled(curve=_nearest(path, 60)).apply(path)
    assert any("also hold" in n for n in state.set_messages(data)[0])                    # a warning in the window


def _nearest(path, value):
    """The offered value next to this one."""
    _, ask, warn = _curves._axes(read_table(path), "epr-spectrum", {"fields": "Field", "signal": "Intensity"}, set())
    return min(map(float, _curves._levels((ask or warn)[0])[2]), key=lambda v: abs(v - value))


def test_x_held_for_a_few_rows_is_one_sweep():
    stairs = np.repeat(np.r_[np.arange(2, 11), np.arange(9, 1, -1)], 3) + 1e-3 * np.tile([0, 1, 2], 17)
    assert len(_curves._sweeps(stairs)) == 1
    assert [len(s) for s in _curves._sweeps(np.tile(stairs[:27], 2))] == [27, 27]


def test_the_warning_is_seen(tmp_path):
    path = table(tmp_path / "r.csv", ["Field (mT)", "T (K)", "p", "Intensity"], np.tile(FIELD, 2),
                 each([8.0, 8.04]) + np.tile([0, 0.003], 41), read([1, 2], 0.1), np.arange(82.0))
    recipe = EPR.filled(ignore="p")
    data = recipe.apply(path)
    (note,) = [n for n in data.notes if SEVERAL in n]
    assert "'T' (2 values from 8 to 8.043 K)" in note and "(curve=8)" in note
    (shown,) = [n for n in state.set_messages(data)[0] if SEVERAL in n]           # the window
    assert state.option("curve").label in shown
    assert "curve" in state.asked_in(note)
    assert note.index("(curve=8)") < note.index("(curve=together)")
    # loops one after the other may well be one measurement: that answer comes first
    loops = table(tmp_path / "l.csv", ["Field (mT)", "T (K)", "Intensity"], np.tile(UP_DOWN, 2), each([5, 9], 82),
                  np.arange(164.0))
    (two,) = [n for n in EPR.apply(loops).notes if SEVERAL in n]
    assert two.index("(curve=together)") < two.index("(curve=5)")
    out = subprocess.run([sys.executable, "-m", "starkfield", "data", "--recipe", "epr_spectrum",
                          str(path), "--set", "T=8", "--set", "frequency=9.6", "--set", "ignore=p"],
                         capture_output=True, text=True).stdout
    assert f"note: {note}" in out
    # a mean over the rows does not hide it, and it is said once
    mean = Recipe("epr-spectrum", columns=recipe.columns, units=recipe.units, options=recipe.options,
                  steps=[{"step": "average_repeats", "x": "Field", "tolerance": 0.1}])
    assert sum(SEVERAL in line for line in mean.apply(path).history) == 1


def test_the_question_and_the_answer(tmp_path):
    path = sweeps(tmp_path / "a.csv", np.linspace(0, 180, 37))
    with pytest.raises(ValueError) as said:
        EPR.apply(path)
    text = str(said.value)
    assert "'angle' has 37 values from 0 to 180" in text and "(curve=0)" in text
    assert "'Field'" in text
    one = EPR.filled(curve=45).apply(path)
    assert any("angle = 45 deg taken of 37 curves" in line for line in one.history)
    with pytest.raises(ValueError, match="no value 47"):
        EPR.filled(curve=47).apply(path)
    with pytest.raises(ValueError, match="curve=45"):
        EPR.filled(curve=45).apply(sweeps(tmp_path / "one.csv", [45.0]))
    # the window shows an entry for the answer
    assert "curve" in state.asked_in(text)
    assert state.ignore_named(text) == "angle"
    assert state.ignore_named("x (ignore=B (T)), or y (curve=together)") == "B (T)"
    assert state.option("curve").label in state.in_window(text, "epr-spectrum")


def test_two_further_axes(tmp_path):
    T, H = np.repeat([2.0, 5.0], 2), np.tile([1.0, 3.0], 2)
    path = table(tmp_path / "g.csv", ["Field (mT)", "T (K)", "power", "Intensity"],
                 np.tile(FIELD, 4), np.repeat(T, 41), np.repeat(H, 41), np.arange(164.0))
    with pytest.raises(ValueError, match="'T' has 2 values"):
        EPR.apply(path)
    with pytest.raises(ValueError, match="curve=2,1"):
        EPR.filled(curve=2).apply(path)
    one = EPR.filled(curve="5,3").apply(path)
    assert one.y[0] == 123.0 and len(one) == 41


def test_magnetization_reads_temperatures_together_but_not_directions(tmp_path):
    B = np.tile(np.linspace(0.5, 7, 14), 4)
    T = np.repeat([2.0, 5.0, 2.0, 5.0], 14)
    way = np.repeat(["ab", "ab", "c", "c"], 14)
    mh = Recipe("magnetization", columns={"B": "B", "M": "M", "T": "T"},
                units={"B": "T", "M": "mu_B", "T": "K"})
    assert len(mh.apply(table(tmp_path / "t.csv", ["B", "T", "M"], B[:28], T[:28], B[:28]))) == 28
    path = table(tmp_path / "d.csv", ["B", "T", "way", "M"], B, T, way, B)
    with pytest.raises(ValueError, match="'way' has 2 values \\('ab', 'c'\\).*word"):
        mh.apply(path)
    assert len(mh.filled(curve="together").apply(path)) == 56


def test_temperature_scans_at_two_fields(tmp_path):
    T = np.tile(np.linspace(2.0, 30.0, 15), 2)
    H = np.repeat([0.0, 5.0], 15)
    path = table(tmp_path / "c.csv", ["T", "H", "C"], T, H, 1.0 + T)
    hc = Recipe("heat-capacity", columns={"T": "T", "C": "C", "_H": "H"},
                units={"T": "K", "C": "J/(mol K)", "H": "T"}, options={"field": "column:@_H"})
    with pytest.raises(ValueError, match="'H' has 2 values from 0 to 5 T.*curve=0"):
        hc.apply(path)
    assert len(hc.filled(curve=5).apply(path)) == 15


def test_neutron_cut_averages_q_but_not_temperature(tmp_path):
    E, Q = np.linspace(2.0, 20.0, 19), np.array([1.0, 1.5, 2.0])
    n = len(E) * len(Q)
    e, q = np.tile(E, 6), np.tile(np.repeat(Q, len(E)), 2)
    cut = Recipe.load("neutron_cut").filled(T=5, Ei=30, Q_min=0.5, Q_max=2.5, E_step=1.0)
    one = table(tmp_path / "q.csv", ["Q", "E (meV)", "I", "dI"], q[:n], e[:n], 1 + e[:n], 0 * e[:n] + 1)
    assert len(cut.apply(one)) > 10
    two = table(tmp_path / "t.csv", ["Q", "E (meV)", "I", "dI", "T (K)"], q, e[:2 * n], 1 + e[:2 * n],
                0 * q + 1, np.repeat([5.0, 50.0], n))
    with pytest.raises(ValueError, match="'T' has 2 values from 5 to 50"):
        cut.apply(two)
    assert len(cut.filled(curve=50).apply(two)) == len(cut.apply(one))
    flat = Recipe("neutron-spectrum", columns={"energy": "E", "intensity": "I"},
                  options={"T": 5})
    with pytest.raises(ValueError, match="'Q' has 3 values"):
        flat.apply(one)


def test_bruker_second_axis_is_known(tmp_path):
    # two-point sweeps: too short to be told by the numbers, the reader says what the axes are
    par = tmp_path / "m.par"
    par.write_text("DOS  Format\nJSS 4096\nSSX 4\nSSY 3\nXXLB 3000\nXXWI 100\nXYLB 0\n"
                   "XYWI 90\nJEX field-sweep\nJEY angle-sweep\nXXUN G\nXYUN deg\nMF 9.6\n")
    np.arange(12, dtype="<f4").tofile(tmp_path / "m.spc")
    with pytest.raises(ValueError, match="'angle-sweep' has 3 values from 0 to 90 deg"):
        EPR.apply(par)
    assert list(EPR.filled(curve=45).apply(par).y) == [4, 5, 6, 7]


def test_a_temperature_that_only_wobbles_is_no_x(tmp_path):
    """M against H at 2 K, taken for a susceptibility: the refusal is about the field."""
    field = np.repeat(np.linspace(100.0, 70000.0, 21), 6)
    T = 2 + 0.005 * np.random.default_rng(0).standard_normal(len(field))
    path = table(tmp_path / "mh.csv", ["T (K)", "Field (Oe)", "M (emu/mol)"], T, field, field)
    recipe = Recipe("susceptibility", columns={"T": "T", "chi": "M"}, units={"M": "emu/mol"},
                    options={"B": "column:Field"})
    with pytest.raises(ValueError, match="needs a column with one value"):
        recipe.apply(path)


def test_a_second_thermometer_is_no_second_axis(tmp_path):
    """One that lags by two readings at the change of temperature."""
    T = np.repeat([2.0, 4.0], 18) + 5e-4 * np.random.default_rng(0).standard_normal(36)
    field = np.tile(np.linspace(0.0, 70000.0, 18), 2)
    path = table(tmp_path / "mh.csv", ["T (K)", "T2 (K)", "Field (Oe)", "M (emu/mol)"],
                 T, np.r_[T[:2], T[:-2]], field, field)
    recipe = Recipe("susceptibility", columns={"T": "T", "chi": "M"}, units={"M": "emu/mol"},
                    options={"B": "column:Field"})
    with pytest.raises(ValueError, match="needs a column with one value"):
        recipe.apply(path)


@pytest.mark.parametrize("step", ["average_repeats", "baseline", "rebin"])
def test_the_look_comes_before_a_step_over_the_rows(tmp_path, step):
    entry = {"average_repeats": {"x": "Field", "tolerance": 0.1},
             "baseline": {"x": "Field", "y": "Intensity", "degree": 1, "ranges": [[100, 150]]},
             "rebin": {"x": "Field", "width": 10.0}}[step]
    recipe = Recipe("epr-spectrum", columns={"fields": "Field", "signal": "Intensity"},
                    units={"Field": "mT"}, options={"T": 8, "frequency": 9.6},
                    steps=[{"step": step, **entry}])
    y = np.random.default_rng(0).random(164)
    angle = np.repeat([0, 30, 60, 90], 41)
    path = table(tmp_path / "s.csv", ["Field", "angle", "Intensity"], np.tile(FIELD, 4), angle, y)
    one = table(tmp_path / "o.csv", ["Field", "angle", "Intensity"], FIELD, angle[:41], y[:41])
    with pytest.raises(ValueError, match="'angle' has 4 values"):
        recipe.apply(path)
    assert recipe.filled(curve=0).apply(path).y == pytest.approx(recipe.apply(one).y)


def test_a_fit_lists_it_as_a_warning():
    from starkfield.fit.data import _WARNED
    assert SEVERAL in _WARNED
