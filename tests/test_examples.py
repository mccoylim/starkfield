"""The numbers that docs/literature.md states, from the scripts in examples/.

Each script's main() runs once; tolerances are the digits printed. The three longest scripts and
the --full runs are marked slow.
"""
import contextlib
import io
import runpy
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

EXAMPLES = Path(__file__).parents[1] / "examples"


@lru_cache(maxsize=None)
def run(name, full=False):
    main = runpy.run_path(str(EXAMPLES / f"{name}.py"))["main"]
    with contextlib.redirect_stdout(io.StringIO()):
        return main(full=True) if full else main()


def close(value, printed, digits=2):
    """value rounds to the printed number (half a unit of the last digit, and a little)."""
    np.testing.assert_allclose(value, printed, rtol=0, atol=0.51 * 10.0**-digits)


def test_tm_caf2():
    r = run("01_tm_caf2")
    close(r["lambda"], 18.65)
    close(r["mu"], 1.09)
    close([r["zeta"], r["B40"], r["B60"]], [2513.4, -1510.7, 435.6], 1)
    close(r["unseen_two"], 544.7, 1)
    close(r["unseen_full"], 608.6, 1)
    assert r["certified_two"] and r["certified_full"]
    assert r["exact_fits_without_irreps"] == 6


@pytest.mark.slow
def test_yb_garnet():
    r = run("02_yb_garnet")
    assert (r["exact"], r["open_levels"], r["open_with_g"], r["one_set"]) == (12, 4, 2, True)
    close(r["chi2_with_g"], 0.451, 3)
    close(r["g_fit"], [2.45, 3.76, 3.86])
    close(r["g_next"], [2.28, 2.41, 3.00])
    close(r["g_upper"], [0.21, 1.59, 2.66])
    close(r["g_low"], [1.01, 2.73, 2.79])
    close(r["g_high"], [2.65, 4.21, 5.02])


@pytest.mark.slow
def test_yb_garnet_full():
    r = run("02_yb_garnet", full=True)
    assert (r["exact"], r["hits"], r["one_set"]) == (100, 22, True)
    close(r["g_low"], [0.05, 0.41, 2.79])
    close(r["g_high"], [2.95, 4.22, 5.09])
    close(r["next_low"], [0.73, 1.84, 2.70])
    close(r["next_high"], [2.33, 2.61, 3.39])
    close(r["upper_low"], [0.20, 1.45, 2.59])
    close(r["upper_high"], [0.32, 1.90, 2.82])


def check_liyf4(r):
    table = {"cheng": (4.91, 2.25, 8.44, 4.47), "D2d": (2.69, 1.11, 3.90, 7.99),
             "S4": (0.40, 0.62, 2.57, 8.31), "D2d with g": (4.08, 0.24, 3.34, 8.09),
             "S4 with g": (1.43, 0.12, 3.24, 8.14)}
    for key, (level, g, z1, perp) in table.items():
        row = r[key]
        close([row["level_rms"], row["g_rms"], row["g_z1"], row["g_perp"]], [level, g, z1, perp])
        assert row["ground_ok"] == (key != "D2d with g")
    close(r["karayianis_g_rms"], 1.31)
    close(r["s4_g_rms_same"], 0.68)
    close(r["D2d"]["minima"], [(2.69, 1.11), (3.73, 0.55)])
    close(r["S4"]["values"]["B64i"], 141, 0)


def test_er_liyf4():
    check_liyf4(run("03_er_liyf4"))


@pytest.mark.slow
def test_er_liyf4_full():
    check_liyf4(run("03_er_liyf4", full=True))


def check_yvo4(r):
    close([r["published_rms"], r["near_rms"], r["best_rms"]], [7.05, 6.93, 6.88])
    close([value for value, _ in r["close"]], [6.88, 6.90, 6.93])
    close([r["best"]["B20"], r["best"]["B40"]], [-192.1, 208.0], 1)
    close([[params["B20"], params["B40"]] for _, params in r["close"]],
          [[-192.1, 208.0], [-205.8, 224.3], [-222.5, 185.9]], 1)
    close(list(r["errors"].values()), [24.3, 39.4, 28.5, 24.8, 26.8], 1)
    close(r["loo_rms"], 10.1, 1)
    close(r["g_published"], [6.26, 5.71])
    close(r["g_best"], [6.01, 5.81])
    close(r["g_joint"], [3.57, 7.13])
    close(r["joint_level_rms"], 8.75)


@pytest.mark.slow
def test_er_yvo4():
    check_yvo4(run("04_er_yvo4"))


@pytest.mark.slow
def test_er_yvo4_full():
    check_yvo4(run("04_er_yvo4", full=True))


@pytest.mark.slow
def test_cawo4():
    r = run("05_cawo4")
    nd, er = r["nd"], r["er"]
    close([nd["published_rms"], nd["certified_rms"], nd["mixed_rms"]], [9.51, 9.44, 3.85])
    close([er["published_rms"], er["certified_rms"], er["mixed_rms"]], [10.32, 4.64, 6.33])
    close([nd["loo_rms"], er["loo_rms"]], [6.6, 20.7], 1)
    assert nd["finished"] and er["finished"]
    assert (nd["regions"], er["regions"]) == (2, 2)
    assert (len(nd["close"]), len(er["close"])) == (1, 2)
    close([er["close"][0]["B40"], er["close"][1]["B40"]], [130, -227], 0)
    close([nd["certified"][k] for k in ("B20", "B40", "B60")], [611, -1121, 6], 0)
    close([abs(nd["certified"]["B44"]), abs(nd["certified"]["B64"])], [1112, 937], 0)
    close([nd["mixed"]["B20"], nd["mixed"]["B40"]], [524, -917], 0)


def test_er_caf2_intensity():
    r = run("06_er_caf2_intensity")
    for name, lines, bound, best, published in (
            ("equal", 22, 1.39e7, 2.201e7, 2.288e8), ("sqrt(f)", 22, 5820, 8828, 1.620e4),
            ("relative", 22, 32.53, 45.11, 57.14), ("equal, short", 17, 1.811e6, 2.002e6, 1.150e7)):
        row = r[name]
        assert (row["lines"], row["rank"]) == (lines, 4)
        np.testing.assert_allclose([row["bound"], row["best"], row["published_chi2"]],
                                   [bound, best, published], rtol=3e-3)
        assert row["bound"] <= row["best"] < row["published_chi2"]
    assert r["printed_vs_ours"] < 0.025
    cases = ("equal", "sqrt(f)", "relative", "equal, short")
    close([r[name]["A"][0] for name in cases], [438, 60, 196, 466], 0)


def test_ho_liyf4():
    r = run("07_ho_liyf4")
    assert len(r["rows"]) == 13
    close([r["rms_printed"], r["rms_ours"]], [0.063, 0.064], 3)
    close([r["rms_printed_low"], r["rms_ours_low"]], [0.016, 0.015], 3)
    close(r["rows"][0][2:], [0.146, 0.131, 0.146], 3)
    close(r["g_par"], 13.80)
    close(r["step_mT"], 22.6, 1)
    assert r["meeting"] == [7, 6, 5]


def test_yb171():
    r = run("08_yb171")
    for host, state, printed, ours in r["spacings"]:
        # worst printed spacings: Y2SiO5 site I, 3 MHz (ground) and 5 MHz (excited state)
        np.testing.assert_allclose(ours, printed, rtol=0, atol=0.0055, err_msg=f"{host} {state}")
    close(r["odmr"]["I"], [-0.1, 0.1, -3.4, -3.3], 1)
    assert max(np.abs(r["odmr"]["II"])) < 0.85
    close([r["yvo4_ground"]["ours"], r["yvo4_ground"]["closed"]], [10.71, 10.71])
    close(r["yvo4_excited"], 0.366, 3)
    close(sorted(row[1] for row in r["clocks"]["I"]), [7.22, 7.22, 10.19, 17.41, 17.41, 24.62])
    close(sorted(row[1] for row in r["clocks"]["II"]), [1.30, 1.32, 10.95, 12.26, 12.27, 13.58])
    assert all(row[3] == 0 and row[2] < 1e-9 for rows in r["clocks"].values() for row in rows)


def test_yb2ti2o7_neutron():
    r = run("09_yb2ti2o7_neutron")
    close(r["levels"], [0, 76.799, 82.119, 116.243], 3)
    assert np.all(np.abs(r["levels"] - r["printed"]) <= r["rounding"] + 1e-12)
    assert r["weights_off"] < 5e-4
    close(r["g"], [1.99, 3.75])
    close(r["g_table"], [1.99, 3.75])
    close(r["lines"], [117.2, 412.2, 78.5], 1)
    close([r["chi_t"][5][0], r["chi_t"][5][2], r["chi_t"][300][0], r["chi_t"][300][2]],
          [1.343, 0.376, 2.419, 0.930], 3)
