"""The numbers that docs/literature.md states, from the scripts in examples/.

Each script's main() runs once; tolerances are the digits printed. The three longest scripts and
the --full runs are marked slow.
"""
import contextlib
import io
import json
import runpy
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from starkfield import Hamiltonian, Ion
from starkfield.angular import wigner3j
from starkfield.constants import MU_B
from starkfield.magnetism import zeeman_operators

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
    assert (r["informative"], r["dof"]) == (3, 0)    # the level used as zero has no residual
    assert r["exact_fits_without_irreps"] == 7


def check_open_ground(r):
    """The exact fits stop anywhere in a flat valley, so the ends of the range differ between
    computers. What holds everywhere: it is wide and contains the measured g values."""
    assert np.all(r["g_high"] - r["g_low"] > 1.4)
    assert np.all((r["g_low"] < [2.47, 3.78, 3.87]) & (r["g_high"] > [2.47, 3.78, 3.87]))


@pytest.mark.slow
def test_yb_garnet():
    r = run("02_yb_garnet")
    assert (r["exact"], r["open_levels"], r["open_with_g"], r["one_set"]) == (12, 4, 2, True)
    close(r["chi2_with_g"], 0.451, 3)
    close(r["g_fit"], [2.45, 3.76, 3.86])
    close(r["g_next"], [2.28, 2.41, 3.00])
    close(r["g_upper"], [0.21, 1.59, 2.66])
    check_open_ground(r)


@pytest.mark.slow
def test_yb_garnet_full():
    r = run("02_yb_garnet", full=True)
    assert (r["exact"], r["hits"], r["one_set"]) == (100, 22, True)
    check_open_ground(r)
    # two flat directions remain with g: differences of 0.01 between computers were seen
    ends = {"next_low": [0.73, 1.84, 2.70], "next_high": [2.33, 2.61, 3.39],
            "upper_low": [0.20, 1.45, 2.59], "upper_high": [0.32, 1.90, 2.82]}
    for key, expected in ends.items():
        np.testing.assert_allclose(r[key], expected, rtol=0, atol=0.03, err_msg=key)


def check_liyf4(r):
    table = {"cheng": (4.91, 2.25, 8.45, 4.46), "D2d": (2.69, 1.11, 3.90, 7.99),
             "S4": (0.41, 0.62, 2.57, 8.31), "D2d with g": (4.07, 0.24, 3.34, 8.09),
             "S4 with g": (1.44, 0.12, 3.24, 8.14)}
    for key, (level, g, z1, perp) in table.items():
        row = r[key]
        close([row["level_rms"], row["g_rms"], row["g_z1"], row["g_perp"]], [level, g, z1, perp])
        assert row["ground_ok"] == (key != "D2d with g")
    # three multiplets with one level each and a free centre say nothing: 15 informative levels
    assert (r["n_levels"], r["informative"]) == (18, 15)
    assert (r["D2d"]["dof"], r["S4"]["dof"]) == (8, 7)    # 15 - 2 centres - 5 or 6 parameters
    close([r[key]["informative_rms"] for key in table], [5.38, 2.95, 0.45, 4.46, 1.57])
    close(r["karayianis_g_rms"], 1.31)
    close(r["s4_g_rms_same"], 0.68)
    close(r["D2d"]["minima"], [(2.95, 1.11), (4.08, 0.54)])   # rms over 15 levels
    close(abs(r["S4"]["values"]["B64i"]), 141, 0)            # its sign depends on the axes


def test_er_liyf4():
    check_liyf4(run("03_er_liyf4"))


@pytest.mark.slow
def test_er_liyf4_full():
    check_liyf4(run("03_er_liyf4", full=True))


def check_yvo4(r):
    close([r["published_rms"], r["near_rms"], r["best_rms"]], [7.05, 6.93, 6.88])
    # no multiplet has a single observed level: all 58 inform; 13 centres and 5 parameters
    assert (r["n_levels"], r["informative"], r["dof"]) == (58, 58, 40)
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
    # Er: the bound holds for all parameter values; Nd: only inside the box of 2500 cm^-1
    assert er["covers_all"] and not nd["covers_all"]
    for part in (nd, er):                                # the gap is within the 0.1 % of certify
        assert 0 <= part["gap"] <= 1e-3 * part["n"] * part["certified_rms"] ** 2 + 1e-6
    assert (nd["n"], nd["informative"], nd["dof"]) == (24, 24, 15)
    assert (er["n"], er["informative"], er["dof"]) == (14, 14, 5)
    assert (nd["regions"], er["regions"]) == (1, 1)      # B44, B64 -> -B44, -B64 is not counted
    assert (len(nd["close"]), len(er["close"])) == (1, 2)
    close([er["close"][0]["B40"], er["close"][1]["B40"]], [130, -227], 0)
    close([nd["certified"][k] for k in ("B20", "B40", "B60")], [611, -1121, 6], 0)
    close([abs(nd["certified"]["B44"]), abs(nd["certified"]["B64"])], [1112, 937], 0)
    close([nd["mixed"]["B20"], nd["mixed"]["B40"]], [524, -917], 0)


def test_er_caf2_intensity():
    r = run("06_er_caf2_intensity")
    # the paper's own objective, sum of ((meas - calc)/(meas + calc))^2 (sec. 5.3.1)
    paper, summed = r["paper"], r["paper, F4+F5 summed"]
    assert (paper["lines"], summed["lines"]) == (23, 22)
    assert paper["bound"] is None and summed["bound"] is None     # not quadratic in f
    close([paper["published_chi2"], paper["local"], paper["best"]], [2.035, 2.035, 2.021], 3)
    assert np.max(np.abs(paper["local_A"] - r["published"])) < 4.5      # the fit is reproduced
    close([summed["published_chi2"], summed["local"], summed["best"]], [1.846, 1.824, 1.798], 3)
    close(summed["local_A"], [497, 160, -182, -132, 83, -189], 0)
    close(summed["minima"][:3], [1.798, 1.817, 1.824], 3)
    for name, bound, best, published in (("equal", 1.0753e8, 1.0850e8, 3.2356e8),
                                         ("equal, F4+F5 summed", 1.390e7, 2.201e7, 2.288e8)):
        row = r[name]
        assert row["rank"] == 4
        np.testing.assert_allclose([row["bound"], row["best"], row["published_chi2"]],
                                   [bound, best, published], rtol=3e-3)
        assert row["bound"] <= row["best"] < row["published_chi2"]
        assert row["local_A"][0] > 0 > row["local_A"][1]       # A230 changes sign, A210 does not
    assert r["printed_vs_ours, F4+F5 summed"] < 0.025     # their f from their A, as ours
    close(r["printed_vs_ours"], 0.067)        # line by line: F4 and F5 of 2H11/2 mix
    assert r["twin_off"] < 1e-9              # reflected A give the same f on every line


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
    # the paper gives g_par < 0; with the other sign this would be 10.71
    close([r["yvo4_ground"]["ours"], r["yvo4_ground"]["closed"]], [10.70, 10.70])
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


def test_cr_al2o3():
    r = run("10_cr_al2o3")
    fits, ground = r["fits"], r["ground"]
    names = ("no alpha", "alpha", "alpha, iso")
    assert [(fits[n]["n"], fits[n]["dof"]) for n in names] == [(13, 7), (13, 6), (13, 6)]
    close([fits[n]["chi2"] for n in names], [586.9, 30.9, 30.7], 1)
    close([r["rms"][n] for n in ("published", *names)], [743, 287, 67, 67], 0)
    close([r["parameters"]["alpha"][n] for n in ("10Dq", "B", "C", "K", "Kp", "zeta", "alpha")],
          [18102, 707, 2759, -211, -342, 160, 138], 0)
    # ground splitting: positive means |+-3/2> below, as observed (11.46 GHz)
    close([ground[n]["split_GHz"] for n in ("published", *names)], [1.6, 15.5, 4.9, 5.6], 1)
    close(r["split_error"], 2.3, 1)
    np.testing.assert_allclose([value for _, value in r["other_minima"]], [0.1, 66.2],
                               rtol=0.01, atol=0.1)
    close([ground[n]["g_par"] for n in names], [1.977, 1.989, 1.978], 3)
    close([ground[n]["g_perp"] for n in names], [1.978, 1.990, 1.979], 3)
    close([ground[n]["R1"][0] for n in ("published", *names)], [2.46, 2.37, 2.33, 2.42])
    close([ground[n]["R2"][0] for n in ("published", *names)], [1.46, 1.46, 1.67, 1.56])
    close([ground[n]["R1"][1] for n in names], [0.101, 0.007, 0.003], 3)


def cr_al2o3():
    return runpy.run_path(str(EXAMPLES / "10_cr_al2o3.py"))


def c_tensor(k, q):
    """<2 m'|H|2 m> of one d electron for unit B^k_q: C^k_q, plus (-1)^q C^k_-q when q > 0."""
    def c(q):
        return 5 * wigner3j(2, k, 2, 0, 0, 0) * np.array(
            [[(-1) ** a * wigner3j(2, k, 2, -a, q, b) for b in range(-2, 3)]
             for a in range(-2, 3)])
    return c(q) + (-1) ** q * c(-q) if q else c(0)


def test_cr_al2o3_conversion():
    """The B^k_q give the trigonal field as defined: elements between cubic d orbitals."""
    g = cr_al2o3()
    ten_dq, K, Kp = 18000.0, -300.0, -100.0
    field = g["trigonal_field"](ten_dq, K, Kp)
    v = sum(value * c_tensor(int(n[1]), int(n[2])) for n, value in field.items())
    ket = dict(zip(range(-2, 3), np.eye(5)))
    # the sign s in the pair (x+, u+) follows the sign of B43; lz = -1 on x+
    s = np.sign(v[0, 3])                                             # <-2|V|1>
    x = np.sqrt(2 / 3) * ket[-2] - s * np.sqrt(1 / 3) * ket[1]
    u = np.sqrt(1 / 3) * ket[-2] + s * np.sqrt(2 / 3) * ket[1]
    lz = np.diag(np.arange(-2, 3))
    np.testing.assert_allclose([x @ lz @ x, -(x @ lz @ u) / np.sqrt(2)], [-1, 1], atol=1e-12)
    np.testing.assert_allclose(
        [x @ v @ x, -(x @ v @ u) / np.sqrt(2), ket[0] @ v @ ket[0], u @ v @ u],
        [-0.4 * ten_dq + K, Kp, -0.4 * ten_dq - 2 * K, 0.6 * ten_dq], atol=1e-8)
    # the same matrix from the package's d^1 ion: each orbital level twice
    energies = Hamiltonian(Ion.shell(2, 1), "C3v").solve(field).states
    np.testing.assert_allclose(energies, np.repeat(np.linalg.eigvalsh(v), 2), atol=1e-8)


def test_cr_al2o3_operators_and_cubic_limit():
    g = cr_al2o3()
    ion = g["model"]()[0]
    ell = g["one_electron_l"]()
    assert abs(g["spin_orbit_operator"](ion, ell) - ion.operator("zeta")).max() < 1e-10
    assert abs(g["orbital_operator"](ion, ell[2]) - ion.operator("Lz")).max() < 1e-10
    # cubic field only: Tanabe and Sugano's strong-field results for d^3
    ten_dq, B = 18000.0, 700.0
    p = {"10Dq": ten_dq, "B": B, "C": 3000.0, "K": 0.0, "Kp": 0.0, "zeta": 0.0}
    scheme, _, _, at = g["analyse"](p, 1.0)
    assert set(scheme.degeneracy) == {2}                             # Kramers doublets only
    dq = ten_dq / 10
    root = 0.5 * np.sqrt(225 * B**2 + 100 * dq**2 - 180 * B * dq)
    np.testing.assert_allclose([at["4T2 sigma"], at["4T2 pi"]], ten_dq, atol=1e-6)
    np.testing.assert_allclose([at["4T1a sigma"], at["4T1a pi"]], 7.5 * B + 15 * dq - root,
                               atol=1e-6)
    np.testing.assert_allclose(at["4T1b"], 7.5 * B + 15 * dq + root, atol=1e-6)


def test_cr_al2o3_e_and_a():
    """E and A of 4T2 and 4T1 are found by symmetry, in either order."""
    g = cr_al2o3()
    p = {"10Dq": 18000.0, "B": 700.0, "C": 3000.0, "zeta": 0.0}
    for K, Kp, a_below in ((-206.0, -343.0, False), (235.0, -564.0, True)):
        scheme, quartet, _, at = g["analyse"]({**p, "K": K, "Kp": Kp}, 1.0)
        zero = scheme.energies[quartet[:2]].mean()
        for name, levels in (("4T2", quartet[2:8]), ("4T1a", quartet[8:14])):
            energy, count = np.unique(np.round(scheme.energies[levels] - zero, 5),
                                      return_counts=True)
            e, a = energy[count == 4], energy[count == 2]      # Kramers doublets in E and A
            np.testing.assert_allclose([at[name + " sigma"], at[name + " pi"]], [e, a],
                                       atol=1e-4)
            if name == "4T2":
                assert (a[0] < e[0]) == a_below


def test_cr_al2o3_sign_of_the_splitting():
    """With |+-1/2> lowest the splitting is negative and g is still that of |+-1/2>."""
    g = cr_al2o3()
    p = {"10Dq": 18712.0, "B": 573.0, "C": 3460.0, "K": -298.0, "Kp": 105.0, "zeta": 202.0}
    out = g["ground_and_g"](p, 0.86, 0.72, 0.86)
    close(out["split_GHz"], -2.9, 1)
    close([out["g_par"], out["g_perp"]], [1.987, 1.986], 3)


def test_u_lacl3():
    r = run("11_u_lacl3")
    assert (r["rows"], r["observed"]) == (151, 82)          # Table 3 says 82 levels fitted
    checks = r["printed_rms"]
    close([checks["old operators (cw)"], checks["correct operators"], checks["cw, T4 = 88"]],
          [1.26, 18.84, 31.15])
    # B66 -> -B66 is a turn of the axes by 30 degrees: no level can tell the sign
    np.testing.assert_allclose(checks["cw, B66 reversed"], checks["old operators (cw)"], rtol=1e-9)
    assert r["beyond_2"] == 4
    assert [printed for printed, _ in r["misprints"]] == [41, 228, 419, 9882]
    close([r["theirs_rms"], r["ours_rms"], r["four_rms"], r["every_rms"]],
          [25.15, 25.26, 25.26, 25.01])
    close(r["sigma_17"], 28.26)
    assert (r["four_dof"], r["every_dof"]) == (77, 64)       # 82 - 4 - 1 and 82 - 17 - 1
    close(r["lowest_other"], 25.26)
    printed = json.loads((EXAMPLES / "literature" / "u_lacl3_carnall1989.json")
                         .read_text(encoding="utf-8"))
    values = {**printed["free_ion"]["values"], **printed["parameters"]["values"]}
    errors = {**printed["free_ion"]["errors"], **printed["parameters"]["errors"]}
    for name, value in r["every"].items():                   # the report's fit is reproduced
        key = name.removesuffix("_cw")
        assert abs(value - values[key]) < 0.5 * errors[key], name
        np.testing.assert_allclose(r["every_errors"][name], errors[key], rtol=0.15, err_msg=name)
    close(r["g_theirs"], [3.88, 2.15])
    close(r["g_every"], [3.86, 2.16])
    close([r["g_scaled"][0.8], r["g_scaled"][0.6]], [[4.21, 1.89], [4.55, 1.55]])
    assert r["g_measured"] == (4.153, 1.520)


def test_u_lacl3_table():
    """Transcription: the printed E - C column against the two energy columns."""
    data = json.loads((EXAMPLES / "literature" / "u_lacl3_carnall1989.json")
                      .read_text(encoding="utf-8"))
    wrong = []
    for name, rows in data["levels"].items():
        for row, calc, diff in zip(rows, data["published_calculated"][name],
                                   data["published_difference"][name], strict=True):
            assert (row[0] is None) == (diff is None), (name, calc)
            if row[0] is not None and row[0] - calc != diff:
                wrong.append(calc)
    # five rows of the report do not add up (checked on the page images): kept as printed
    assert wrong == [228, 439, 4455, 9882, 22754]


NDGAO3 = "12_nd_ndgao3_fieldmap"


def test_nd_ndgao3_prediction():
    """The printed crystal field gives the printed g values and levels (frame and conventions)."""
    r = run(NDGAO3)
    # g along a, b, c and at 45 degrees in the a b plane (the latter fixes the sign of the
    # imaginary parts), Table I of Novak et al.; their B^k_q are printed to 0.01 meV
    np.testing.assert_allclose(r["prediction"]["g"]["Z1"], [1.998, 2.735, 2.576], atol=0.0025)
    np.testing.assert_allclose(r["prediction"]["g45"], 1.907, atol=0.0025)
    np.testing.assert_allclose(r["prediction"]["energies_meV"], [0.0, 10.90, 22.77, 55.09, 66.61],
                               atol=0.05)


def test_nd_ndgao3_ratios():
    """The numbers of docs/literature.md: first field range, then lowest and highest."""
    r = run(NDGAO3)
    for name, numbers in (("sigma_c", [1.003, 0.937, 1.049]), ("pi_c", [1.175, 1.128, 1.176]),
                          ("pi_b", [0.961, 0.933, 0.995])):
        v = r["ratios"][name]
        close([v[0], min(v), max(v)], numbers, 3)
    close([r["g"]["Z1"][0], r["g"]["Z1"].min(), r["g"]["Z1"].max()], [2.74, 2.59, 2.82])
    close([r["g"]["R1"][0], r["g"]["R1"].min(), r["g"]["R1"].max()], [0.59, 0.52, 0.66])


def positions(name, fields, starts, width):
    """Line positions in each spectrum without starkfield: Gaussian dips on a straight background.
    ``starts(B)``: one start position per line."""
    from scipy.optimize import least_squares

    data = np.load(EXAMPLES / "literature" / "nd_ndgao3_hiraishi2026.npz")
    f, B = data[f"f_{name[-1]}"], data[f"B_{name[-1]}"]
    T = data[f"T_{name}"].astype(float)
    used, out = B[(B > fields[0] - 1e-6) & (B < fields[1] + 1e-6)], []
    for field in used:
        start = np.array(starts(field), float)
        window = (f > start.min() - 12) & (f < start.max() + 12)
        x, y = f[window], T[window, np.argmin(abs(B - field))]
        n = len(start)

        def residual(p):
            at, depth, (base, tilt, w) = p[:n], p[n:2 * n], p[2 * n:]
            shape = np.exp(-4 * np.log(2) * ((x[:, None] - at) / w) ** 2)
            return base + tilt * (x - x.mean()) - shape @ depth - y

        first = [*start, *[0.07] * n, np.median(y), 0, width]
        low = [*(start - 4), *[0] * n, 0, -0.02, 2]
        high = [*(start + 4), *[1] * n, 1.5, 0.02, 10]
        out.append(least_squares(residual, first, bounds=(low, high), loss="soft_l1",
                                 f_scale=0.01).x[:n])
    return used, np.array(out).T


def slope_of(B, x, low, high):
    keep = (B > low - 1e-6) & (B < high + 1e-6)
    return np.polyfit(B[keep], x[keep], 1)[0]


def test_nd_ndgao3_nonlinear_zeeman_effect_is_small():
    """The whole basis against second-order perturbation theory, and far below the 8 GHz observed."""
    h = Hamiltonian(Ion("Nd3+"), "Cs")
    scheme = h.solve(runpy.run_path(str(EXAMPLES / f"{NDGAO3}.py"))["parameters"]())
    z = scheme.vectors.conj().T @ (zeeman_operators(h.ion)[2] @ scheme.vectors)
    e, shift = scheme.states, {}
    for name in ("4I9/2", "4F3/2"):
        i = int(scheme.degeneracy[:scheme.multiplet(name).indices[0]].sum())
        others = np.setdiff1d(np.arange(len(e)), [i, i + 1])
        pair = np.linalg.eigh(z[i:i + 2, i:i + 2])[1]
        across = np.abs(z[others, i:i + 2] @ pair)**2
        # both states of a Kramers doublet move alike
        shift[name] = (across / (e[i] - e[others])[:, None]).sum(0) * (MU_B * 0.8)**2 * 29.9792458
        assert shift[name][0] == pytest.approx(shift[name][1], rel=1e-6)
    expected = shift["4F3/2"][0] - shift["4I9/2"][0]
    found = run(NDGAO3)["nonlinear"]
    assert found == pytest.approx(expected, rel=0.02)
    assert 0 < found < 0.1


def test_nd_ndgao3_sigma_c_bends():
    """Read from the spectra alone: the upper branch bends, the lower one is straight and near the
    calculated 23.2 GHz/T. One ion in a constant exchange field gives two straight lines."""
    B, (up, down) = positions("sigma_c", (0.2, 0.8), lambda b: (
        np.interp(b, [0.2, 0.4, 0.6, 0.8], [270, 274, 276.5, 276.5]),
        np.interp(b, [0.2, 0.4, 0.6, 0.8], [260.5, 255.4, 250.9, 245.5])), 4.5)
    assert slope_of(B, up, 0.2, 0.4) > 17
    assert slope_of(B, up, 0.6, 0.8) < 8
    calculated = run(NDGAO3)["prediction"]["slopes"]["sigma_c"]
    for part in ((0.2, 0.5), (0.5, 0.8)):
        assert abs(-slope_of(B, down, *part) / calculated - 1) < 0.1


def test_nd_ndgao3_pi_c_depends_on_the_intercept():
    """Half the splitting of the pi branches: forced through B = 0 or not."""
    B, (up, down) = positions("pi_c", (0.2, 0.85), lambda b: (253 + 14 * b, 253 - 14 * b), 8.0)
    half, calculated = (up - down) / 2, run(NDGAO3)["prediction"]["slopes"]["pi_c"]
    through_zero = np.dot(B, half) / np.dot(B, B) / calculated
    free, intercept = np.polyfit(B, half, 1) / [calculated, 1]
    assert 1.12 < through_zero < 1.18
    assert 1.03 < free < 1.12 and intercept > 0.2


def test_nd_ndgao3_pi_b_by_peak_tracking():
    B, (line,) = positions("pi_b", (2.0, 3.0), lambda b: (257.8 + 13.4 * (b - 2),), 4.0)
    r = run(NDGAO3)
    fitted = r["ratios"]["pi_b"][0] * r["prediction"]["slopes"]["pi_b"]
    assert abs(slope_of(B, line, 2.0, 3.0) / fitted - 1) < 0.04


def test_nd_ndgao3_noise():
    """The noise given to the fit against a second estimate, from neighbouring pixels."""
    field_map = runpy.run_path(str(EXAMPLES / f"{NDGAO3}.py"))["field_map"]
    data = np.load(EXAMPLES / "literature" / "nd_ndgao3_hiraishi2026.npz")
    for name, fields in (("sigma_c", (0, 0.5)), ("pi_c", (0, 0.5)), ("pi_b", (2.0, 3.0))):
        B, f = data[f"B_{name[-1]}"], data[f"f_{name[-1]}"]
        used = (B > fields[0] - 1e-6) & (B < fields[1] + 1e-6)
        step = np.diff(data[f"T_{name}"].astype(float)[(f > 210) & (f < 225)][:, used], axis=0)
        second = 1.4826 * np.median(abs(step - np.median(step))) / np.sqrt(2)
        assert 0.75 < field_map(name, fields).sigma / second < 1.35, name


def test_nd_ndgao3_selection_rules():
    """With the calculated slopes, the mirror parity of each polarisation fits, the other not."""
    ns = runpy.run_path(str(EXAMPLES / f"{NDGAO3}.py"))
    for name, other in (("sigma_c", "pi"), ("pi_c", "sigma")):
        slope = run(NDGAO3)["prediction"]["slopes"][name]
        right, wrong = (ns["fit_map"](name, slope, free_slope=False, parity=p)[0].chi2
                        for p in (None, other))
        assert wrong > 1.8 * right


@pytest.mark.slow
def test_nd_ndgao3_free_operator_does_not_fix_the_slope():
    """With a free transition operator the pi line along c has two minima far apart."""
    ns = runpy.run_path(str(EXAMPLES / f"{NDGAO3}.py"))
    data = ns["field_map"]("pi_c", (0, 0.5))
    transition = ns["Transition"](("4I9/2", 0), ("4F3/2", 0))
    free_map = ns["FieldMap"](data.spectral, data.field, data.intensity, transition, name="pi_c",
                              unit="GHz", response="transmission", background=2, sigma=data.sigma)
    found = []
    for scale in (1.0, 1.2):
        values = {"nu0": 253 / ns["GHZ_PER_CM"], "gauss": 5 / ns["GHZ_PER_CM"], "scale": scale,
                  "T": 0.04, "pumping": 1.0}
        fit = ns["InFieldFit"](ns["Hamiltonian"](ns["Ion"]("Nd3+"), "Cs"), free_map,
                               ns["parameters"]() | {f"pi_c.{n}": v for n, v in values.items()},
                               free=["pi_c.nu0", "pi_c.gauss", "pi_c.scale"])
        result = fit.fit(method="lm")
        found.append((abs(result.values["pi_c.scale"]), result.chi2))
    (low, chi2_low), (high, chi2_high) = sorted(found)
    assert high / low > 1.3
    assert abs(chi2_high / chi2_low - 1) < 0.1


def yb_caf2():
    """(script namespace, data file) of example 13."""
    ns = runpy.run_path(str(EXAMPLES / "13_yb_caf2_stress.py"))
    return ns, json.loads(ns["DATA"].read_text(encoding="utf-8"))


def test_yb_caf2_stress():
    r = run("13_yb_caf2_stress")
    close(r["measured"], [2.10, -0.60])
    close([r["ratio_measured"], r["ratio_error"]], [-3.50, 0.40])
    close(r["bare"], [3.65, -1.13])
    close(r["shielded"], [1.47, -0.43])
    close(r["rank2"], [3.78, -1.20])
    close(r["published"], [4.91, -0.74])
    assert r["signs"] and r["ratio_agrees"]


def test_yb_caf2_verdicts_can_fail():
    verdicts = yb_caf2()[0]["verdicts"]
    measured = np.array([2.10, -0.60])
    assert verdicts(np.array([[3.65, -1.13]]), measured, 0.4) == (True, True)
    assert verdicts(np.array([[3.65, 1.13]]), measured, 0.4) == (False, False)
    assert verdicts(np.array([[4.91, -0.74]]), measured, 0.4) == (True, False)    # as printed
    assert verdicts(np.array([[3.65, -1.13], [-1.0, -1.0]]), measured, 0.4) == (False, True)


def test_yb_caf2_rank2_by_an_independent_dense_calculation():
    """The same numbers from 8 x 8 angular momentum matrices and point charges, without
    starkfield's operators, strain coupling or g tensors: exact diagonalisation and finite
    differences. Only <r^2> is taken from the package; alpha_J = 2/63 (Stevens) for 2F7/2."""
    from scipy.constants import angstrom, c, e, epsilon_0, g, h

    from starkfield.radial import radial_integrals

    J, m = 3.5, np.arange(-3.5, 4.0)
    up = np.diag(np.sqrt(J * (J + 1) - m[:-1] * (m[:-1] + 1)), -1)
    j = [(up + up.T) / 2, (up - up.T) / 2j, np.diag(m)]
    x = J * (J + 1)
    z2 = j[2] @ j[2]
    o40 = 35 * z2 @ z2 - (30 * x - 25) * z2 + (3 * x**2 - 6 * x) * np.eye(8)
    up4 = np.linalg.matrix_power(up, 4)
    cubic = o40 + 5 * (up4 + up4.T) / 2
    levels = np.linalg.eigvalsh(cubic)
    if np.ptp(levels[:2]) > 1e-6:                     # the doublet is the ground level
        cubic, levels = -cubic, -levels[::-1]
    H0 = cubic * 604 / (levels[2] - levels[0])
    # an electron near ligands of charge -e: + e^2 <r^2> alpha_J P2 / (4 pi eps0 R^3), in cm^-1
    K = e**2 / (4 * np.pi * epsilon_0 * angstrom) / (h * c * 100)
    K *= radial_integrals("Yb3+")[2] * 2 / 63
    ligands = np.array([[a, b, d] for a in (-1, 1) for b in (-1, 1) for d in (-1, 1)]) * 5.462 / 4

    def crystal_field(strain):
        T = 0
        for R in ligands @ (np.eye(3) + strain):
            r = np.linalg.norm(R)
            T = T + (3 * np.outer(R, R) / r**2 - np.eye(3)) / (2 * r**3)
        return K * sum(T[a, b] * j[a] @ j[b] for a in range(3) for b in range(3))

    s11, s12, s44 = np.array([6.83, -1.53, 29.58]) * 1e-12
    P = g * 1e4                                        # 1 kg/cm^2 in Pa, compression
    xy = -P * s44 / 4                                  # 2 e_xy = s44 sigma_xy, sigma_xy = -P/2
    strain = np.array([[-P * (s11 + s12) / 2, xy, 0], [xy, -P * (s11 + s12) / 2, 0],
                       [0, 0, -P * s12]])

    def g_along(n, lam):
        v = np.linalg.eigh(H0 + crystal_field(lam * strain) - crystal_field(0 * strain))[1][:, :2]
        nj = sum(a * b for a, b in zip(n / np.linalg.norm(n), j))
        return np.ptp(np.linalg.eigvalsh(v.conj().T @ nj @ v))

    def shift(n):
        n, step = np.array(n, float), 200.0            # 200 kg/cm^2, then per 1 kg/cm^2
        return 1e6 * (g_along(n, step) - g_along(n, -step)) / (2 * step * g_along(n, 0))

    b, a_plus_b = shift([0, 0, 1]), shift([1, -1, 0])
    np.testing.assert_allclose([(2 * a_plus_b + b) / 3, b],
                               run("13_yb_caf2_stress")["rank2"], rtol=1e-4, atol=0)


def test_yb_caf2_ratio_and_the_published_shear_strain():
    """Rank 2 alone: (2A/3 + B) / B = -(8/9) s44 / (s11 - s12), whatever the charge, <r^2>,
    distance or splitting. The paper's printed rank-2 coefficients (G5 = -G3 in its Eq. (9))
    and rank-2 terms give twice that."""
    data = yb_caf2()[1]
    shifts, S = data["stress_shifts"], data["crystal"]["compliance_1e-12_per_Pa"]
    ratio = -8 / 9 * S["s44"] / (S["s11"] - S["s12"])
    x, y = run("13_yb_caf2_stress")["rank2"]
    assert x / y == pytest.approx(ratio, rel=1e-5)
    eq10 = shifts["published_rank2_coefficients_eq10"]
    published = shifts["published_point_charges_1e6"]
    terms = published["2A/3+B"]["by_rank"][0] / published["B"]["by_rank"][0]
    for printed in (-eq10["2A/3+B per G5"] / eq10["B per G3"], terms):
        assert printed / ratio == pytest.approx(2, abs=0.1)        # printed to 2 to 4 digits
    for row in published.values():
        assert sum(row["by_rank"]) == pytest.approx(row["total"], abs=0.011)


def test_yb_caf2_compliance_source_matters_little():
    """The other quoted stiffnesses change the calculated trigonal / tetragonal ratio by
    under 1 %."""
    ns, data = yb_caf2()
    c = data["crystal"]["check_stiffness_GPa"]
    difference = 1e3 / (c["c11"] - c["c12"])                        # s11 - s12, 1e-12 / Pa
    total = 1e3 / (c["c11"] + 2 * c["c12"])                         # s11 + 2 s12
    S = ns["compliance"]((2 * difference + total) / 3, (total - difference) / 3, 1e3 / c["c44"])
    env = ns["Environment"](ns["reference_shape"]("cube") * data["crystal"]
                            ["lattice_constant_angstrom"] / 4, -1.0, ion="Yb3+")
    x, y = ns["coefficients"](ns["cubic_scheme"](604), env, S, shielding=False)
    bare = run("13_yb_caf2_stress")["bare"]
    assert x / y == pytest.approx(bare[0] / bare[1], rel=0.01)


def test_yb_caf2_internal_strain_moves_the_ratio_only():
    """The F sublattices shifted against each other by u_z = zeta e_xy a/4, with the sign of
    x y z of the ligand: B stays, the ratio covers the range stated in docs/literature.md."""
    ns, data = yb_caf2()
    a = data["crystal"]["lattice_constant_angstrom"]
    env = ns["Environment"](ns["reference_shape"]("cube") * a / 4, -1.0, ion="Yb3+")
    scheme = ns["cubic_scheme"](604)
    S = ns["compliance"](**data["crystal"]["compliance_1e-12_per_Pa"])
    bare = run("13_yb_caf2_stress")["bare"]
    for zeta, ratio in ((-0.5, -1.12), (-0.03, -3.11), (0.16, -3.92), (0.5, -5.36)):
        u = np.zeros((8, 3))
        u[:, 2] = zeta * a / 4 * np.prod(np.sign(env.vectors), axis=1)
        x, y = ns["coefficients"](scheme, env, S, internal={"xy": u}, shielding=False)
        assert y == pytest.approx(bare[1], rel=1e-6)
        close(x / y, ratio)
