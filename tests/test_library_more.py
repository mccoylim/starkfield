"""The second set of library records: what each one reproduces of its paper.

Printed numbers carry their page in the arXiv PDF that the record names, unless another paper is
named. Numbers marked "regression" are output of this code, kept to notice a change.
"""
import itertools
import logging
from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import least_squares

from starkfield import library
from starkfield.constants import GHZ, MU_B, MU_N
from starkfield.hyperfine import find_zefoz, isotope, principal

NEW = [f"er167-y2sio5-{s}" for s in ("1-z1-chen2018", "2-z1-chen2018", "1-z1-horvath2018",
                                     "1-y1-horvath2018")]
NEW += [f"pr141-{s}" for s in ("y2sio5-2-3h4-xiao2020", "y2sio5-2-1d2-xiao2020",
                               "y3al5o12-1d2-mcauslan2012", "la2wo43-3h4-lovric2011",
                               "la2wo43-1d2-lovric2011")]
NEW += ["yb171-yvo4-z1-ruskuc2021", "yb171-yvo4-y1-kindem2018"]
NEW += [f"yb171-y2sio5-{s}-{level}-tiranov2018" for s in (1, 2) for level in ("z1", "y1")]


def built(name, **kwargs):
    return library.load(name).spin_hamiltonian(**kwargs)


def values(name):
    return {key: entry["value"] for key, entry in library.load(name).values.items()}


def sym(xx, yy, zz, xy, xz, yz):
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]], float)


def mhz(h, B=(0, 0, 0)):
    return 1e3 * h.system().levels(B)


def doublets(h):
    """The intervals of the zero-field doublets of a singlet with I = 5/2, MHz."""
    levels = mhz(h)
    return levels[2::2] - levels[:-2:2]


def intervals(h):
    """Every difference of two zero-field levels, MHz."""
    return np.array([b - a for a, b in itertools.combinations(mhz(h), 2)])


def rms(x):
    return np.sqrt(np.mean(np.square(x)))


@pytest.mark.parametrize("name", NEW)
def test_new_record(name):
    record = library.load(name)
    assert record.second_reader is True
    assert record.spin_hamiltonian().system().dim >= 2
    assert record.status in ("recomputed", "transcribed")
    for axis in record.recipe.get("axes", {}):
        assert np.linalg.norm(record.axis(axis)) == pytest.approx(1)


# ---------------------------------------------------------------- recipes: a printed g_n, GHz

PRINTED_G_N = {"er167-y2sio5-1-z1-chen2018": -0.1618, "er167-y2sio5-2-z1-chen2018": -0.1618,  # p. 2
               "yb171-y2sio5-1-z1-tiranov2018": 0.987, "yb171-y2sio5-1-y1-tiranov2018": 0.987,
               "yb171-y2sio5-2-z1-tiranov2018": 0.987, "yb171-y2sio5-2-y1-tiranov2018": 0.987,  # p. 2
               "yb171-yvo4-y1-kindem2018": 0.987,                                              # p. 5
               "er167-y2sio5-1-z1-mcauslan2012": -0.1618,                                      # p. 2
               "er167-y2sio5-2-z1-mcauslan2012": -0.1618}


def test_printed_g_n_is_a_value():
    assert {n for n in library.search() if "g_n" in library.load(n).recipe} == set(PRINTED_G_N)


@pytest.mark.parametrize("name, g_n", PRINTED_G_N.items())
def test_printed_g_n_is_the_default(name, g_n, caplog):
    record = library.load(name)
    assert record.recipe["g_n"] == "g_n" and record.values["g_n"]["value"] == g_n
    with caplog.at_level(logging.WARNING, "starkfield.library"):
        h = built(name)
    assert h.g_n == pytest.approx(g_n * np.eye(3))
    assert "isotope(" not in caplog.text
    assert built(name, g_n=0.0).g_n == pytest.approx(0 * np.eye(3))


@pytest.mark.parametrize("wrong, words", [(-0.16, "needs the name of a value for g_n"),
                                          (None, "needs the name of a value for g_n"),
                                          ("gamma", "'gamma' for g_n, which is not in values"),
                                          ("Ax", "reads Ax for g_n in 'MHz'")])
def test_faulty_g_n(wrong, words):
    record = library.load("er167-y2sio5-1-z1-chen2018")
    record.recipe["g_n"] = wrong
    with pytest.raises(ValueError, match=words):
        record.spin_hamiltonian()


def test_no_g_n_beside_M():
    record = library.load("pr141-la2wo43-1d2-lovric2011")
    record.recipe["g_n"] = "gx"
    with pytest.raises(ValueError, match="no M beside it"):
        record.spin_hamiltonian()


def test_A_in_GHz():
    h = built("yb171-yvo4-z1-ruskuc2021")
    assert h.A == pytest.approx(np.diag([0.675, 0.675, -4.82]))
    assert h.g == pytest.approx(np.diag([0.85, 0.85, -6.08]))


@pytest.mark.parametrize("name, words", [
    ("er167-y2sio5-1-z1-chen2018", ["g_n = -0.1618", "85 MHz", "opposite overall sign",
                                    "inverted"]),
    ("er167-y2sio5-2-z1-chen2018", ["82 and 98 MHz"]),
    ("er167-y2sio5-1-z1-horvath2018", ["calculated", "A is positive", "55 MHz"]),
    ("er167-y2sio5-1-y1-horvath2018", ["calculated", "A is positive"]),
    ("pr141-y2sio5-2-1d2-xiao2020", ["subsite"]),
    ("pr141-y3al5o12-1d2-mcauslan2012", ["quoted", "second-order"]),
    ("pr141-la2wo43-3h4-lovric2011", ["mounted anew", "subsites"]),
    ("pr141-la2wo43-1d2-lovric2011", ["mounted anew", "subsites"]),
    ("yb171-yvo4-z1-ruskuc2021", ["isotope(", "3.3 MHz lower", "2410.8 MHz"]),
    ("yb171-y2sio5-1-z1-tiranov2018", ["2865.6", "from p. 5"]),
    ("yb171-y2sio5-2-z1-tiranov2018", ["217 MHz", "subsite"]),
    ("yb171-y2sio5-2-y1-tiranov2018", ["subsite"])])
def test_choices_are_said(name, words, caplog):
    with caplog.at_level(logging.WARNING, "starkfield.library"):
        built(name)
    for word in words:
        assert word in caplog.text


@pytest.mark.parametrize("name", ["er167-y2sio5-1-z1-chen2018", "er167-y2sio5-2-z1-chen2018",
                                  "er167-y2sio5-1-z1-horvath2018", "yb171-yvo4-y1-kindem2018",
                                  "pr141-la2wo43-1d2-lovric2011", "yb171-y2sio5-1-y1-tiranov2018",
                                  "yb171-y2sio5-2-y1-tiranov2018"])
def test_no_independent_number_followed(name):
    assert library.load(name).status == "transcribed"


# ---------------------------------------------------------------- 167Er:Y2SiO5, measured

CHEN = {1: (sym(2.90, 8.90, 5.12, -2.95, -3.56, 5.57),                 # eqs. 4 to 9, p. 5
            sym(274.3, 827.5, 706.1, -202.5, -350.8, 635.2),
            sym(10.4, -6.0, -4.4, -9.1, -10.0, -14.3), (9.03, 15.7), (151.87, 49.48, 296.67)),
        2: (sym(14.37, 1.93, 1.44, -1.77, 2.40, -0.43),
            sym(-1565.3, -15.3, 127.8, 219.0, -124.4, -0.7),
            sym(-10.5, -19.5, 30.0, -22.8, -3.1, -17.7), (6, 36.1), (142.81, 77.5, 16.8))}


@pytest.mark.parametrize("site, g_to, A_to, Q_to", [(1, 0.005, 0.6, 0.05), (2, 0.006, 1.3, 0.4)])
def test_er_chen_matrices_follow_from_table_i(site, g_to, A_to, Q_to):
    g, A, Q, (Qx, Qy), angles = CHEN[site]
    h = built(f"er167-y2sio5-{site}-z1-chen2018")
    assert h.g == pytest.approx(g, abs=g_to)
    assert 1e3 * h.A == pytest.approx(A, abs=A_to)
    assert 1e3 * h.Q == pytest.approx(Q, abs=1e-12)
    # Table I, p. 6: Q_z = -(Q_x + Q_y)
    assert principal([Qx, Qy, -Qx - Qy], angles, "zxz") == pytest.approx(Q, abs=Q_to)


TABLE_IV_CHEN = [0, 0, .8643, .8645, 1.6455, 1.6672, 2.1919, 2.7385, 3.0662, 3.5237,     # GHz
                 4.0143, 4.0437, 4.7145, 4.7154, 5.4199, 5.4199]        # arXiv:1809.01058,
TABLE_IV_CF = [0, 0, .8736, .8737, 1.6942, 1.7037, 2.3355, 2.6710, 3.1102, 3.5052,   # supplement,
               4.0424, 4.0482, 4.7107, 4.7107, 5.3482, 5.3482]                        # PDF p. 11
# Table V, same page: levels numbered from 1 in each multiplet, crystal-field model, measured (MHz)
LINES = {"z1": [(1, 3, 873.8, 880.0), (2, 4, 873.4, 880.4), (6, 8, 967.3, 953.5),
                (7, 9, 774.6, 775.0), (7, 10, 1169.6, 1169.0), (8, 10, 834.1, 824.7),
                (9, 11, 932.3, 931.5)],
         "y1": [(7, 9, 1011.6, 1011.3), (7, 10, 1098.3, 1097.7), (8, 9, 666.8, 667.7),
                (8, 10, 753.5, 753.4), (9, 10, 86.7, 85.2), (14, 16, 726.5, 726.9)]}


def lines(h, label):
    """(calculated, crystal-field column, measured) in MHz. The first two lines of Z1, marked with
    a dagger in Table V, are at 0.5 mT; the field is taken along D2, that of the paper's sweeps."""
    zero, small = mhz(h), mhz(h, (0, 5e-4, 0))
    calculated = []
    for i, j, *_ in LINES[label]:
        e = small if label == "z1" and i <= 2 else zero
        calculated.append(e[j - 1] - e[i - 1])
    return (np.array(calculated), *np.array([row[2:] for row in LINES[label]]).T)


def test_er_chen_levels_of_another_paper():
    levels = mhz(built("er167-y2sio5-1-z1-chen2018"))
    assert levels - levels[0] == pytest.approx(1e3 * np.array(TABLE_IV_CHEN), abs=5.5)


def test_er_chen_fig_3():
    """p. 6, the four strong zero-field lines near 3.1 GHz. Part of the data of the paper's fit."""
    levels = mhz(built("er167-y2sio5-1-z1-chen2018")) / 1e3
    found = [levels[j - 1] - levels[i - 1] for i, j in ((6, 14), (5, 13), (3, 11), (4, 12))]
    assert found == pytest.approx([3.0451, 3.0656, 3.1467, 3.1759], abs=5e-5)       # regression
    assert found == pytest.approx([3.045, 3.066, 3.147, 3.176], abs=5e-4)    # Fig. 3(b), bars
    assert found == pytest.approx([3.047, 3.067, 3.147, 3.177], abs=2e-3)    # Fig. 3(a), measured


def test_er_chen_misses_lines_measured_later():
    """The note and the warning. A regression value."""
    calculated, _, measured = lines(built("er167-y2sio5-1-z1-chen2018"), "z1")
    assert rms(calculated - measured) == pytest.approx(85, abs=0.5)


def test_er_chen_sites_have_opposite_signs_of_A():
    """g_n of 167Er is negative, and so is A/g of its free ion."""
    ratio = [v["Az"] / v["gz"] for v in map(values, (f"er167-y2sio5-{s}-z1-chen2018"
                                                     for s in (1, 2)))]
    assert ratio == pytest.approx([104, -107], abs=0.5)


# ---------------------------------------------------------------- 167Er:Y2SiO5, calculated

@pytest.mark.parametrize("label, worst, root, to_column", [("z1", 15, 9.3, 16),
                                                           ("y1", 6.8, 4.1, 6.5)])
def test_er_horvath_lines(label, worst, root, to_column):
    calculated, column, measured = lines(built(f"er167-y2sio5-1-{label}-horvath2018"), label)
    assert np.abs(calculated - measured).max() < worst
    assert rms(calculated - measured) == pytest.approx(root, abs=0.05)
    assert np.abs(calculated - column).max() < to_column


def test_er_horvath_level_table_does_not_follow():
    """Table IV, crystal-field column. One element of A fitted to it (regression): it mends the
    levels and spoils the measured lines, so the cause is not identified."""
    name = "er167-y2sio5-1-z1-horvath2018"
    column = 1e3 * np.array(TABLE_IV_CF)

    def off(ayz):
        record = library.load(name)
        record.values["A_yz"]["value"] = ayz
        h = record.spin_hamiltonian()
        levels = mhz(h)
        calculated, _, measured = lines(h, "z1")
        return levels - levels[0] - column, rms(calculated - measured)

    assert np.abs(off(586.95)[0]).max() == pytest.approx(55, abs=0.5)
    fit = least_squares(lambda x: off(x[0])[0], [586.95])
    assert fit.x[0] == pytest.approx(567.6, abs=0.1)
    assert rms(fit.fun) == pytest.approx(4.0, abs=0.05)
    assert off(fit.x[0])[1] == pytest.approx(11.2, abs=0.1)


@pytest.mark.parametrize("label", ["z1", "y1"])
def test_er_horvath_A_and_Q_reversed_together(label):
    h = built(f"er167-y2sio5-1-{label}-horvath2018")
    record = library.load(f"er167-y2sio5-1-{label}-horvath2018")
    for key, entry in record.values.items():
        if key[0] in "AQ":
            entry["value"] *= -1
    other = record.spin_hamiltonian(g_n=0.0)
    for B in ((0, 0, 0), (0.3, -0.2, 0.5)):
        levels = mhz(built(f"er167-y2sio5-1-{label}-horvath2018", g_n=0.0), B)
        assert np.diff(mhz(other, B)) == pytest.approx(np.diff(levels)[::-1], abs=1e-6)
    assert other.A == pytest.approx(-h.A)


# ---------------------------------------------------------------- 141Pr:Y2SiO5, site 2

XIAO = {"3h4": "pr141-y2sio5-2-3h4-xiao2020", "1d2": "pr141-y2sio5-2-1d2-xiao2020"}
EQ9 = {"3h4": (sym(-0.234, -0.996, -0.099, 0.471, -0.136, -0.455),             # MHz, p. 11
               sym(3.232, 4.390, 2.288, -0.527, -0.188, -0.457)),              # kHz/G
       "1d2": (sym(-0.278, -0.079, -0.295, -0.336, 0.076, 0.235),
               sym(1.561, 1.524, 1.555, -0.013, 0.114, 0.150))}
CRITICAL = np.array([255.60, 80.55, 341.05]) * 1e-4                                  # T, p. 13


def test_pr_site2_zero_field():                                          # Fig. 1, p. 4
    assert doublets(built(XIAO["3h4"])) == pytest.approx([4.93, 3.78], abs=0.002)
    assert doublets(built(XIAO["1d2"])) == pytest.approx([2.29, 2.29], abs=0.01)


def test_pr_site2_critical_point():
    system = built(XIAO["3h4"]).system()
    line = system.transition(3, 4, CRITICAL)
    assert 1e3 * line.frequency == pytest.approx(3.13, abs=0.005)
    assert 1e5 * np.linalg.norm(line.gradient) < 0.25                       # Hz/G
    found = find_zefoz(system, 3, 4, 0.05, starts=60)
    point = min(found, key=lambda p: np.linalg.norm(p.B - CRITICAL))
    assert np.linalg.norm(point.B - CRITICAL) < 2e-6                        # 0.02 G
    curvature = 10 * np.linalg.eigvalsh(point.curvature)                    # Hz/G^2
    assert curvature == pytest.approx([-99.1, -13.4, 5.7], abs=0.1)         # regression


@pytest.mark.parametrize("level, Q_off, M_off, Q_axes, M_axes", [       # regression: MHz, kHz/G
    ("3h4", 0.0005, 0.0033, 0.038, 0.061), ("1d2", 0.0003, 0.0025, 0.021, 0.025)])
def test_pr_site2_eq9_is_table_1_turned_by_the_transpose(level, Q_off, M_off, Q_axes, M_axes):
    record = library.load(XIAO[level])
    h, axes = record.spin_hamiltonian(), record.crystal_axes()
    Q, M = EQ9[level]

    def off(turn):
        turned = h.rotated(turn)
        return (np.abs(1e3 * turned.Q - Q).max(),
                np.abs(-turned.g_n * MU_N / GHZ * 1e2 - M).max())                    # kHz/G

    assert off(axes.T) == (pytest.approx(Q_off, abs=5e-5), pytest.approx(M_off, abs=5e-5))
    assert off(axes) == (pytest.approx(Q_axes, abs=5e-4), pytest.approx(M_axes, abs=5e-4))


def test_pr_site2_eq9_has_the_tilt_of_C2_reversed():
    """The turn between the record's axes and those of Eq. 9 is twice theta_C2. The printed D1 is
    normal to the printed C2 (p. 10), not to C2 with its tilt reversed."""
    record = library.load(XIAO["3h4"])
    axes = record.crystal_axes()
    turn = axes @ axes                                       # from axes.T to axes
    angle = np.degrees(np.arccos((np.trace(turn) - 1) / 2))
    assert angle == pytest.approx(4.339, abs=0.001)
    assert angle == pytest.approx(2 * record.values["theta_C2"]["value"], abs=0.002)
    D1, C2 = record.axis("D1"), record.axis("C2")
    assert D1 @ C2 == pytest.approx(0, abs=1e-4)
    assert np.degrees(np.arccos(D1 @ (C2 * [-1, -1, 1]))) - 90 == pytest.approx(4.2, abs=0.05)


# ---------------------------------------------------------------- 141Pr:Y3Al5O12

def test_pr_yag_zero_field():                                            # Table I, p. 3
    h = built("pr141-y3al5o12-1d2-mcauslan2012")
    assert doublets(h) == pytest.approx([6.41, 8.32], abs=0.015)
    assert -h.g_n * MU_N / GHZ * 1e2 == pytest.approx(np.diag([1.39, 1.68, 1.62]))   # Table II


# ---------------------------------------------------------------- 141Pr:La2(WO4)3

LA = {"3h4": "pr141-la2wo43-3h4-lovric2011", "1d2": "pr141-la2wo43-1d2-lovric2011"}
B_OPT = np.array([57.5, 4.0, -36.1]) * 1e-3                                           # T, p. 11


def test_pr_lawo_zero_field():                                           # Fig. 1, p. 3
    # 14.87 is met only to 0.012 MHz; the rms miss of the fit is 32 kHz (p. 7)
    assert doublets(built(LA["3h4"])) == pytest.approx([24.44, 14.87], abs=0.013)
    assert doublets(built(LA["1d2"])) == pytest.approx([4.94, 7.23], abs=0.005)


def test_pr_lawo_critical_point():
    system = built(LA["3h4"]).system()
    line = system.transition(3, 4, B_OPT)
    assert 1e3 * line.frequency == pytest.approx(12.6, abs=0.005)
    found = find_zefoz(system, 3, 4, 0.1, starts=60)
    point = min(found, key=lambda p: np.linalg.norm(p.B - B_OPT))
    assert 1e3 * point.B == pytest.approx(1e3 * B_OPT, abs=0.06)         # printed to 0.1 mT
    assert 1e3 * point.frequency == pytest.approx(12.602, abs=0.001)     # regression
    # along z, printed about 8.2 kHz/mT^2 (p. 12); GHz/T^2 = kHz/mT^2
    assert abs(point.curvature[2, 2]) == pytest.approx(8.2, abs=0.05)


def test_pr_lawo_largest_curvature():                        # p. 12: s2 about 12 kHz/mT^2
    curvature = built(LA["3h4"]).system().transition(3, 4, B_OPT).curvature
    largest = np.abs(np.linalg.eigvalsh(curvature)).max()
    assert largest == pytest.approx(12, abs=0.05)
    assert largest == pytest.approx(11.998, abs=0.001)                                # regression


def test_pr_lawo_temperatures():                             # caption of Fig. 2, p. 4
    assert [library.load(LA[level]).temperature_K for level in ("3h4", "1d2")] == [4.5, 2.4]


def test_pr_lawo_point_needs_the_passive_matrices():
    """With active Euler matrices the printed field is no critical point."""
    record = library.load(LA["3h4"])
    record.recipe["passive"] = False
    system = record.spin_hamiltonian().system()
    for lower, upper in itertools.combinations(range(6), 2):
        line = system.transition(lower, upper, B_OPT)
        if abs(1e3 * line.frequency - 12.6) < 0.3:
            assert np.linalg.norm(line.gradient) > 0.01                  # GHz/T = MHz/mT


# ---------------------------------------------------------------- 171Yb:YVO4

@pytest.mark.parametrize("name, zero, slope, to", [
    ("yb171-yvo4-z1-ruskuc2021", [2073, 675], 85, 0.6),     # Fig. 1 of arXiv:1805.01068, p. 6
    ("yb171-yvo4-y1-kindem2018", [3370, 746], 35, 1.1)])
def test_yb_yvo4(name, zero, slope, to):
    h = built(name)
    levels = mhz(h)
    found = np.diff(levels)
    assert np.sort(found[found > 1])[::-1] == pytest.approx(sorted(zero, reverse=True), abs=to)
    # Zeeman slope along c, GHz/T, of a line that conserves the nuclear spin, at 1 T
    step = (mhz(h, (0, 0, 1.001)) - mhz(h, (0, 0, 1.0))) / 1.0
    assert step[2] - step[0] == pytest.approx(slope, abs=0.2)
    assert slope == pytest.approx(abs(h.g[2, 2]) * MU_B / GHZ, abs=0.2)


def test_yb_yvo4_nuclear_line_of_fig_6():
    """arXiv:1805.01068, p. 16: the line 1-2 of the ground state at 440 mT along c, peak at
    2410.8 MHz (read from the figure, width 250 kHz). It flips the nuclear spin."""
    def line(A_par=-4.82, **kwargs):
        record = library.load("yb171-yvo4-z1-ruskuc2021")
        record.values["A_par"]["value"] = A_par
        levels = mhz(record.spin_hamiltonian(**kwargs), (0, 0, 0.44))
        return levels[1] - levels[0]

    measured = 2410.8
    # A_par is printed to 0.01 GHz: all that rounding allows
    assert line(-4.815) < measured < line(-4.825)
    assert abs(line() - measured) < line(-4.825) - line()                          # 2.5 MHz
    assert line(-4.825, g_n=0.0) < measured - 1                  # without the term: outside
    assert line() == pytest.approx(2410.3, abs=0.05)                               # regression
    assert line() - line(g_n=0.0) == pytest.approx(3.3, abs=0.05)


# ---------------------------------------------------------------- 171Yb:Y2SiO5

TIRANOV = {  # site, level: principal values of A (GHz) and zxz angles, the same of |g| (Table I, p. 7)
    (1, "z1"): ((0.481, 1.159, 5.251), (72.25, 92.11, 63.92), (0.31, 1.60, 6.53), (72.8, 88.7, 66.2)),
    (1, "y1"): ((1.44, 1.82, 7.20), (73.88, 84.76, 90.13), (0.8, 1.0, 3.4), (77, 84, -7)),
    (2, "z1"): ((-0.1259, 1.1835, 4.8668), (45.86, 11.13, 2.97), (0.13, 1.50, 6.06),
                (59.10, 11.8, -12.6)),
    (2, "y1"): ((2.34, 2.90, 6.49), (51.07, 14.11, -0.67), (1.0, 1.4, 3.3), (54, 23, -10))}


def tiranov(site, level):
    return built(f"yb171-y2sio5-{site}-{level}-tiranov2018")


@pytest.mark.parametrize("site, resonances, to", [
    (1, [2046, 2385, 2869, 3208], 3.5), (2, [528, 655, 2370, 2496, 3025], 0.8)])        # p. 5
def test_yb_yso_odmr(site, resonances, to):
    found = intervals(tiranov(site, "z1"))
    for line in resonances:
        assert np.abs(found - line).min() < to


@pytest.mark.parametrize("site, level, gaps", [                          # Fig. 1, p. 3, GHz
    (1, "z1", [0.823, 2.046, 0.339]), (1, "y1", [1.64, 2.67, 0.18]),
    (2, "z1", [0.528, 1.842, 0.655]), (2, "y1", [2.62, 1.79, 0.28])])
def test_yb_yso_intervals(site, level, gaps):
    assert np.diff(mhz(tiranov(site, level))) / 1e3 == pytest.approx(gaps, abs=0.0055)


@pytest.mark.parametrize("site, level", TIRANOV)
def test_yb_yso_matrices_against_table_i(site, level):
    A, angles_A, g, angles_g = TIRANOV[site, level]
    h = tiranov(site, level)
    off_A = np.abs(principal(A, angles_A, "zxz") - h.A).max()
    off_g = np.abs(principal(g, angles_g, "zxz") - h.g).max()
    if (site, level) == (1, "y1"):                                       # the note: A does not
        assert off_A > 0.02
        assert np.linalg.eigvalsh(h.A) == pytest.approx([1.465, 1.825, 7.171], abs=0.001)
    else:
        assert off_A < 0.0015
    if (site, level) == (1, "z1"):                                       # the note: beta_g
        assert off_g == pytest.approx(0.26, abs=0.005)
        other = principal(g, (angles_g[0], 91.3, angles_g[2]), "zxz")
        assert other == pytest.approx(h.g, abs=0.002)
    else:
        assert off_g < 0.006


def test_yb_isotope_g_n():
    """The g_n of the package differs from the printed 0.987 by 0.25 %."""
    assert isotope("171Yb").g_n == pytest.approx(0.987, abs=0.003)


def axes_apart(a, b):
    """Degrees between the principal axes i of ``a`` and j of ``b``, both by rising value."""
    u, v = np.linalg.eigh(a)[1], np.linalg.eigh(b)[1]
    return np.degrees(np.arccos(np.clip(np.abs(u.T @ v), 0, 1)))


def test_yb_yso_site_1_measured_lines_give_A():
    """Eq. 2, p. 2, with the A of the note; the lines of p. 5. The record's tensor misses two."""
    A1, A2, A3 = 0.484e3, 1.162e3, 5.254e3                                              # MHz
    levels = np.sort([(-A3 - (A1 + A2)) / 4, (-A3 + (A1 + A2)) / 4,
                      (A3 - (A2 - A1)) / 4, (A3 + (A2 - A1)) / 4])
    found = [b - a for a, b in itertools.combinations(levels, 2)]
    for measured in (2046, 2385, 2869, 3208):
        assert np.abs(np.array(found) - measured).min() < 1e-9
    of_record = intervals(tiranov(1, "z1"))
    for tensor, measured in ((2865.6, 2869), (3204.7, 3208)):
        assert np.abs(of_record - tensor).min() < 0.05                           # regression
        assert np.abs(of_record - measured).min() > 3                 # the linewidth: 1.2 at most


@pytest.mark.parametrize("level, at, seen", [("z1", 29, 30), ("y1", 73, 80)])          # p. 7
def test_yb_yso_avoided_crossings(level, at, seen):
    """Levels 2 and 3 of site I in a field along D1."""
    h = tiranov(1, level)
    millitesla = np.arange(10, 120, 0.25)
    gap = [np.diff(mhz(h, (b / 1e3, 0, 0)))[1] for b in millitesla]
    found = millitesla[np.argmin(gap)]
    assert found == pytest.approx(at, abs=0.3)                                   # regression
    assert found == pytest.approx(seen, rel=0.1)                        # "around", as printed


def test_yb_yso_site_1_excited_axes_are_exchanged():
    apart = axes_apart(tiranov(1, "y1").A, tiranov(1, "y1").g)
    assert apart[0, 0] == pytest.approx(83, abs=0.5) and apart[1, 1] == pytest.approx(83, abs=0.5)
    assert apart[0, 1] < 10 and apart[1, 0] < 10
    for site, level in ((1, "z1"), (2, "z1"), (2, "y1")):
        assert np.diag(axes_apart(tiranov(site, level).A, tiranov(site, level).g)).max() < 12


def test_yb_yso_site_2_signs_of_g():
    h = tiranov(2, "z1")
    size, vectors = np.linalg.eigh(h.g)
    assert size[0] > 0                                       # the matrix takes all positive
    assert np.linalg.eigvalsh(h.A) / size == pytest.approx([-0.97, 0.79, 0.80], abs=0.005)
    other = replace(h, g=(vectors * (size * [-1, 1, 1])) @ vectors.T)
    fields = np.random.default_rng(0).standard_normal((2000, 3))
    fields *= 0.1 / np.linalg.norm(fields, axis=1)[:, None]                             # T
    change = [np.abs(np.diff(mhz(h, B)) - np.diff(mhz(other, B))).max() for B in fields]
    assert np.max(change) == pytest.approx(217, abs=1)                           # regression
    assert np.median(change) == pytest.approx(6, abs=0.5)


def test_yb_yso_site_2_subsite():
    """The largest axes do not say which subsite; all three together speak for the pair as
    printed."""
    ground, excited = tiranov(2, "z1"), tiranov(2, "y1")
    for name, printed, other, within in (("g", 11.3, 3.6, 12), ("A", 3.2, 6.1, 4)):
        here = axes_apart(getattr(ground, name), getattr(excited, name))
        turned = axes_apart(getattr(ground, name), getattr(excited.image((0, 0, 1)), name))
        assert here[2, 2] == pytest.approx(printed, abs=0.05)
        assert turned[2, 2] == pytest.approx(other, abs=0.05)
        assert np.diag(here).max() < within
        assert np.all((np.diag(turned)[:2] > 86.5) & (np.diag(turned)[:2] < 88.5))
