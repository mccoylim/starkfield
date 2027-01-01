"""The numbers that docs/literature.md states, from the scripts in examples/.

Each script's main() runs once; tolerances are the digits printed. The three longest scripts and
the --full runs are marked slow.
"""
import contextlib
import hashlib
import io
import json
import re
import runpy
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import eigh

from starkfield import Hamiltonian, Ion, LevelFit, PointGroup
from starkfield.angular import wigner3j
from starkfield.constants import G_S, H_SI, K_B, K_B_SI, MU_0, MU_B, MU_B_SI
from starkfield.fit import infield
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


def yb_garnet_with_g():
    """The fit of examples/02_yb_garnet.py to levels and ground g, built here from its data."""
    path = EXAMPLES / "literature" / "yb_yag_buchanan1967.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    levels = {m: [{"energy": e, "sigma": s} for e, s, _ in rows]
              for m, rows in data["levels"].items()}
    levels["2F7/2"][0].update(g=data["g_values"][0]["principal"], g_sigma=0.05)
    return LevelFit("Yb3+", levels, "D2", free=["zeta", *PointGroup("D2").allowed_parameters()],
                    bounds={"zeta": (2700, 3100)})


@pytest.mark.slow
def test_yb_garnet_full():
    r = run("02_yb_garnet", full=True)
    assert (r["exact"], r["hits"], r["one_set"]) == (100, 22, True)
    check_open_ground(r)
    # the ends of what chi2 <= best + 1 allows, for each g of the two unmeasured doublets
    close(r["next_low"], [0.10, 1.40, 2.50])
    close(r["next_high"], [2.51, 2.90, 5.80])
    close(r["upper_low"], [0.00, 1.30, 2.47])
    close(r["upper_high"], [0.37, 1.85, 2.89])
    assert np.all((r["next_low"] <= r["g_next"]) & (r["g_next"] <= r["next_high"]))
    assert np.all((r["upper_low"] <= r["g_upper"]) & (r["g_upper"] <= r["upper_high"]))
    # every end is reached: LevelFit's own residuals and g tensors at the parameters found
    model = yb_garnet_with_g()
    assert r["limit"] == r["chi2_with_g"] + 1
    bounds = dict(zip(model.problem.names, zip(model.problem.lo, model.problem.hi)))
    assert len(r["end_points"]) == 12
    for (doublet, which, _), (g, params) in r["end_points"].items():
        assert np.sum(model(params) ** 2) <= r["limit"] + 1e-5
        scheme = model.hamiltonian.solve(params)
        level = (0, 1, 4)[doublet]
        np.testing.assert_allclose(scheme.g_tensor(level).values[which], g, atol=1e-6)
        assert all(low < params[name] < high for name, (low, high) in bounds.items())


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


@lru_cache(maxsize=None)
def ndgao3():
    """The namespace of example 12."""
    return runpy.run_path(str(EXAMPLES / f"{NDGAO3}.py"))


@lru_cache(maxsize=None)
def nd_full_basis():
    """All 364 states of 4f3 at zero field, and in that basis k L + g_s S and g_s S (x, y, z);
    the index of the lower state of R1, and the mirror class (M - 1/2 mod 2) of the basis states."""
    h = Hamiltonian(Ion("Nd3+"), "Cs")
    scheme = h.solve(ndgao3()["parameters"]())
    V = scheme.vectors
    operators = {"moment": zeeman_operators(h.ion),
                 "spin": [G_S * h.ion.operator("S" + a) for a in "xyz"]}
    moved = {form: [V.conj().T @ (op @ V) for op in three] for form, three in operators.items()}
    up = int(scheme.degeneracy[:scheme.multiplet("4F3/2").indices[0]].sum())
    return scheme, moved, up, np.round(h.ion.M - 0.5).astype(int) % 2


def nd_field(B, b, form="moment"):
    """Eigenvalues (GHz) and states in the whole basis: applied field B along c, exchange field b
    (a vector, T) on the moment or on the spin."""
    scheme, moved, _, _ = nd_full_basis()
    H = np.diag(scheme.states) + MU_B * (B * moved["moment"][2]
                                         + sum(x * op for x, op in zip(b, moved[form])))
    energies, states = np.linalg.eigh(H)
    return energies * 29.9792458, scheme.vectors @ states


def test_nd_ndgao3_prediction():
    """The printed crystal field gives the printed g values and levels (frame and conventions)."""
    ns = ndgao3()
    r = ns["prediction"](Hamiltonian(Ion("Nd3+"), "Cs").solve(ns["parameters"]()))
    # g along a, b, c and at 45 degrees in the a b plane (the latter fixes the sign of the
    # imaginary parts), Table I of Novak et al.; their B^k_q are printed to 0.01 meV
    np.testing.assert_allclose(r["g"]["Z1"], [1.998, 2.735, 2.576], atol=0.0025)
    np.testing.assert_allclose(r["g45"], 1.907, atol=0.0025)
    np.testing.assert_allclose(r["energies_meV"], [0.0, 10.90, 22.77, 55.09, 66.61], atol=0.05)
    close([r["slopes"][m] for m in ("sigma_c", "pi_c", "pi_b")], [23.20, 12.82, 13.58])


@pytest.mark.parametrize("form, b, excited", [("moment", 1.585, 16.4), ("spin", 1.974, 33.5)])
def test_nd_ndgao3_exchange_in_the_whole_basis(form, b, excited):
    """The splittings that the printed exchange constants give (Z1: 2 J_out - 4 J_in = 2.74 K =
    57.1 GHz), that sigma (same mirror class) is above pi at B = 0, and the two slopes."""
    _, _, up, cls = nd_full_basis()
    energies, states = nd_field(0.0, (0, 0, b), form)
    assert energies[1] - energies[0] == pytest.approx(57.1, abs=0.15)
    assert energies[up + 1] - energies[up] == pytest.approx(excited, abs=0.15)
    weight = [np.sum(np.abs(states[cls == 0, i])**2) for i in (0, 1, up, up + 1)]
    np.testing.assert_allclose(np.round(weight, 8), [weight[0], 1 - weight[0], 1 - weight[0],
                                                     weight[0]], atol=1e-6)
    lines = []
    for B in (0.1, 0.3):
        e = nd_field(B, (0, 0, b), form)[0]
        lines.append([e[up + 1] - e[0], e[up] - e[0]])          # sigma, pi
    # the sign of b says which sublattice. Second order in the total field (up to 2.3 T here)
    # adds up to 0.3 GHz/T to both slopes and drops out of their difference, g(R1) mu_B
    slopes = np.abs(np.diff(lines, axis=0)[0]) / 0.2
    np.testing.assert_allclose(slopes, [23.2, 12.8], atol=0.35)
    assert slopes[0] - slopes[1] == pytest.approx(10.38, abs=0.03)


@pytest.mark.parametrize("form", ["moment", "spin"])
def test_nd_ndgao3_constant_exchange_cannot_bend_the_upper_sigma_line(form):
    """From the lower ground state to the upper excited one: the largest eigenvalue of a matrix
    linear in B minus the smallest of another, so convex in B for every constant exchange field.
    Checked in the whole basis (second order is all that is left) for random fields."""
    up, rng = nd_full_basis()[2], np.random.default_rng(3)
    B = np.linspace(0, 0.9, 7)
    for _ in range(6):
        b = rng.normal(size=3)
        b *= rng.uniform(0.2, 3) / np.linalg.norm(b)
        line = [np.subtract(*nd_field(x, b, form)[0][[up + 1, 0]]) for x in B]
        assert np.diff(line, 2).min() / (B[1] - B[0])**2 > -0.1          # GHz/T^2; data: -46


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


def sigma_c_branches():
    return positions("sigma_c", (0.1, 0.85), lambda b: (
        np.interp(b, [0.2, 0.4, 0.6, 0.8], [270, 274, 276.5, 276.5]),
        np.interp(b, [0.2, 0.4, 0.6, 0.8], [260.5, 255.4, 250.9, 245.5])), 4.5)


def pi_c_branches():
    return positions("pi_c", (0.1, 0.85), lambda b: (253 + 14 * b, 253 - 14 * b), 8.0)


def test_nd_ndgao3_nonlinear_zeeman_effect_is_small():
    """The whole basis against second-order perturbation theory, and far below the 7 GHz observed."""
    ns = ndgao3()
    h = Hamiltonian(Ion("Nd3+"), "Cs")
    scheme = h.solve(ns["parameters"]())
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
    found = ns["nonlinear"](h, ns["prediction"](scheme)["slopes"]["sigma_c"], 0.8)
    assert found == pytest.approx(expected, rel=0.02)
    assert 0 < found < 0.1


def test_nd_ndgao3_sigma_c_bends():
    """Read from the spectra alone: the upper branch bends, the lower one is straight and near the
    calculated 23.2 GHz/T."""
    B, (up, down) = sigma_c_branches()
    assert slope_of(B, up, 0.2, 0.4) > 17
    assert slope_of(B, up, 0.6, 0.8) < 8
    assert 2 * np.polyfit(B, up, 2)[0] < -30                     # GHz/T^2
    assert abs(2 * np.polyfit(B, down, 2)[0]) < 8
    # the slopes quoted: positions good to 0.3 GHz over 0.2-0.35 T give about 1 GHz/T
    for part, upper in (((0.1, 0.3), 23), ((0.3, 0.6), 13), ((0.5, 0.85), 2)):
        assert slope_of(B, up, *part) == pytest.approx(upper, abs=1)
        assert -slope_of(B, down, *part) == pytest.approx(25, abs=1.5)
    for part in ((0.2, 0.5), (0.5, 0.8)):
        assert abs(-slope_of(B, down, *part) / 23.20 - 1) < 0.1
    # at 0.8 T about 7 GHz below the calculated straight line from the position at B = 0
    _, (zero,) = positions("sigma_c", (0, 0.05), lambda b: (266,), 6)
    assert zero.mean() + 23.20 * 0.8 - up[np.argmin(abs(B - 0.8))] == pytest.approx(7, abs=1)


def test_nd_ndgao3_mean_field_would_need_heating():
    """Each sublattice in the field of the other one, B_i = B + b m_j with m_j the magnetisation
    of sublattice j: the bend of 7 GHz at 0.8 T needs 0.33 K (b = 1.16 T; 0.04 K measured) and
    then bends the upper pi branch by 3.9 GHz. That branch departs from a straight line by 1-2 GHz,
    the lower one, for which no bend is predicted, by 0.8-4.5."""
    from scipy.optimize import brentq

    def bend(T, b, B=0.8, g=2.574):
        a = g * MU_B / (2 * K_B * T)
        up, other = 1.0, 1.0
        for _ in range(500):
            up = np.tanh(a * (B + b * other))
            other = np.tanh(a * (b * up - B))
        return 23.20 * b * (1 - other)

    temperature = [brentq(lambda T: bend(T, b) - 7, 0.1, 1.5) for b in (1.163, 1.585)]
    close(temperature, [0.33, 0.60])
    assert bend(0.04, 1.163) < 1e-3
    close(7 * 12.82 / 23.20, 3.9, 1)
    B, (up, down) = pi_c_branches()
    for branch, expected in ((up, (0.9, 2.1)), (down, (0.8, 4.6))):
        departure = [np.mean((branch - np.polyval(np.polyfit(B[(B < hi + 1e-6) & (B > lo - 1e-6)],
                                                             branch[(B < hi + 1e-6)
                                                                    & (B > lo - 1e-6)], 1), B))
                             [B > 0.75 - 1e-6])
                     for lo, hi in ((0.1, 0.4), (0.1, 0.5), (0.2, 0.55), (0.1, 0.6))]
        assert expected[0] - 0.1 < np.abs(departure).min()
        assert np.abs(departure).max() < expected[1] + 0.1


def test_nd_ndgao3_pi_c_depends_on_the_intercept():
    """Half the splitting of the pi branches: forced through B = 0 or not."""
    B, (up, down) = positions("pi_c", (0.2, 0.85), lambda b: (253 + 14 * b, 253 - 14 * b), 8.0)
    half = (up - down) / 2
    through_zero = np.dot(B, half) / np.dot(B, B) / 12.82
    free, intercept = np.polyfit(B, half, 1) / [12.82, 1]
    assert 1.12 < through_zero < 1.18
    near(free, 1.10, 0.02)                  # a line with its own intercept: error about 0.01
    assert intercept > 0.2


# Tolerances of numbers fitted to the NdGaO3 maps. The last quoted digit differs between library
# versions, so each follows from the error of the number. Slope factors: statistical errors 0.003 to
# 0.018 (and too small: the residuals are 1.2 to 1.9 times the noise).
SLOPE_TOL = 0.01


def near(value, expected, tolerance):
    np.testing.assert_allclose(value, expected, rtol=0, atol=tolerance)


def test_nd_ndgao3_one_map_slopes():
    """The first field range and window of each map; pi with B || b also by peak tracking, and the
    slope does not depend on the exchange field that is held."""
    fit_map = ndgao3()["fit_map"]
    for name, ratio in (("sigma_c", 1.00), ("pi_c", 1.16), ("pi_b", 0.96)):
        result = fit_map(name)
        near(abs(result.values[f"{name}.scale"]), ratio, SLOPE_TOL)
        if name == "pi_b":
            B, (line,) = positions(name, (2.0, 3.0), lambda b: (257.8 + 13.4 * (b - 2),), 4.0)
            assert abs(slope_of(B, line, 2.0, 3.0) / (ratio * 13.58) - 1) < 0.04
        else:
            other = fit_map(name, b=1.5)
            near(other.values[f"{name}.scale"], result.values[f"{name}.scale"], SLOPE_TOL)


def test_nd_ndgao3_exchange_fit():
    """Sigma and pi with one position: the fitted field is the offset at B = 0 (read here from the
    spectra alone) in units of g(R1) mu_B. Two positions and no exchange fit as well. With one
    field for both multiplets the spin fits worse than the moment."""
    ns = ndgao3()
    moment, spin = (ns["fit_exchange"]((0, 0.5), exchange=form)[0] for form in ("moment", "spin"))
    b = moment.values["sigma_c.exchange_z0"]
    near(b, 1.16, 0.01)                                 # statistical error 0.004 T
    split = 0.7416 * MU_B * 29.9792458 * b
    near(split, 12.1, 0.1)                              # the same error in GHz
    apart = sum(ns["fit_map"](name, (0, 0.5), b=0.0, pumping=1.0).chi2
                for name in ("sigma_c", "pi_c"))
    # chi2 of 5000 pixels is uncertain by about 100: a few units are the same fit
    near(apart, moment.chi2, 2)
    near(spin.chi2 - moment.chi2, 72, 5)
    dips = [positions(name, (0, 0.05), lambda _, x=start: (x,), 6)[1].ravel()
            for name, start in (("sigma_c", 266), ("pi_c", 253.5))]
    for found, (low, high) in zip(dips, ((265.0, 265.3), (252.4, 252.8))):
        assert low - 0.2 < found.min() and found.max() < high + 0.2    # pixels of 0.5 GHz
    assert split == pytest.approx(dips[0].mean() - dips[1].mean(), abs=1.0)


def test_nd_ndgao3_noise():
    """The noise given to the fit against second differences along the field, block by block; it
    rises with frequency in the maps along c, and a line-free window below the lines misses that."""
    noise = ndgao3()["noise"]
    data = np.load(EXAMPLES / "literature" / "nd_ndgao3_hiraishi2026.npz")
    for name in ("sigma_c", "pi_c", "pi_b"):
        f, T = data[f"f_{name[-1]}"], data[f"T_{name}"].astype(float)
        sigma = noise(f, T)
        for block in np.array_split(np.arange(len(f)), 6):
            d = np.diff(T[block], 2, axis=1)
            along_field = 1.4826 * np.median(abs(d - np.median(d))) / np.sqrt(6)
            assert 0.75 < sigma[block].mean() / along_field < 1.25, name
        empty = (f > 210) & (f < 225)
        smooth = np.polynomial.polynomial.polyfit(f[empty], T[empty], 3)
        window = np.std(T[empty] - np.polynomial.polynomial.polyval(f[empty], smooth).T)
        at_the_lines = sigma[np.argmin(abs(f - 255))] / window
        if name != "pi_b":
            assert 1.1 < at_the_lines < 1.25, name
        else:
            assert 0.9 < at_the_lines < 1.1


@pytest.mark.slow
def test_nd_ndgao3_main():
    """What the script prints by default."""
    r = run(NDGAO3)
    for name, numbers in (("sigma_c", [1.00, 0.93, 1.04]), ("pi_c", [1.16, 1.11, 1.17]),
                          ("pi_b", [0.96, 0.93, 1.00])):
        v = r["ratios"][name]
        near([v[0], min(v), max(v)], numbers, SLOPE_TOL)
    # one decimal is quoted; the noise itself is known to about 10 %
    for name, numbers in (("sigma_c", [1.2, 1.6]), ("pi_c", [1.2, 1.9]), ("pi_b", [1.4, 1.5])):
        near([min(r["rms"][name]), max(r["rms"][name])], numbers, 0.1)
    near([r["rules"][name] for name in ("sigma_c", "pi_c", "pi_b")], [5.33, 3.39, 1.00], 0.05)
    for part in ((0, 0.5), (0, 0.85)):
        near(r["apart"][part], r["moment"][0, part]["chi2"], 2)
    literature = r["literature"]                        # no fit: printed constants and our g
    close([literature["moment"]["b"], literature["spin"]["b"]], [1.58, 1.97])
    close([literature["moment"]["Z1"], literature["moment"]["R1"], literature["spin"]["R1"]],
          [57.1, 16.4, 33.5], 1)
    near([r["b_R1"]["moment"], r["b_R1"]["spin"]], [1.16, 0.71], 0.01)


@pytest.mark.slow
def test_nd_ndgao3_every_window():
    """The spreads of docs/literature.md: every field range and frequency window."""
    r = run(NDGAO3, True)

    def span(values, numbers, tolerance):
        near([min(values), max(values)], numbers, tolerance)

    for name, numbers in (("sigma_c", [0.93, 1.04]), ("pi_c", [1.11, 1.18]),
                          ("pi_b", [0.93, 1.00])):
        span(r["ratios"][name], numbers, SLOPE_TOL)
    # sum and difference of the slopes: 0.018 * 12.8 GHz/T is 0.02 in g
    near([r["g"]["Z1"][0], r["g"]["R1"][0]], [2.72, 0.59], 0.02)
    span(r["g"]["Z1"], [2.57, 2.81], 0.02)
    span(r["g"]["R1"], [0.51, 0.67], 0.02)
    joint = r["moment"].values()
    b = [v["b"] for v in joint]
    span(b, [0.93, 1.22], 0.01)
    span([r["g_splitting"]["R1"] * MU_B * 29.9792458 * x for x in b], [9.6, 12.7], 0.1)
    span([v["sigma_c"] for v in joint], [0.93, 1.04], SLOPE_TOL)
    span([v["pi_c"] for v in joint], [1.11, 1.17], SLOPE_TOL)
    span([v["chi2"] / v["dof"] for v in joint], [1.5, 3.1], 0.1)
    for fields, low, high in (((0, 0.3), -1, 1), ((0, 0.5), 65, 85), ((0, 0.85), 10000, 12000)):
        worse = [r["spin"][i, fields]["chi2"] - r["moment"][i, fields]["chi2"] for i in range(3)]
        assert low < min(worse) and max(worse) < high
    # many minima: which one is reached depends on the library, hence 10 %
    for part, drop, reduced, pi_c in (((0, 0.5), 370, 1.5, 1.6), ((0, 0.85), 2040, 2.5, 1.5)):
        numbers = r["any_field"][part]
        assert numbers["drop"] == pytest.approx(drop, rel=0.1)
        near([numbers["reduced"], numbers["pi_c"]], [reduced, pi_c], 0.1)


def fit_with_ground_field(monkeypatch, ns, form, ratio, free_pumping=False):
    """Sigma and pi along c with one position, 0-0.85 T; the exchange field on Z1 is ``ratio`` times
    that on R1. The module has one field for both, so the states of Z1 are made here. Returns
    FitResult, the field on R1 (T) and the splitting of Z1 (GHz)."""
    scheme = ns["site"]().solve(ns["parameters"]())
    g, slope = ns["splitting_g"](scheme, form), ns["SLOPE"]
    real = infield._electronuclear

    def own_field(ion, zero, key, levels, B, *rest):
        if key == "4I9/2":
            B = B * np.array([1, 1, 1, ratio, ratio, ratio])
        return real(ion, zero, key, levels, B, *rest)

    start = 12.1 / (g["R1"] * slope)
    with monkeypatch.context() as patched:
        patched.setattr(infield, "_electronuclear", own_field)
        maps = [ns["field_map"](name, (0, 0.85)) for name in ("sigma_c", "pi_c")]
        _, fit = ns["fit_maps"](maps, start, form, free_b=True, free_pumping=free_pumping)
        # the position that belongs to this ground splitting
        nu0 = (265.0 - (g["R1"] + ratio * g["Z1"]) * slope * start / 2) / 29.9792458
        result = fit.fit(method="lm", start={
            "sigma_c.nu0": nu0, "sigma_c.exchange_z0": start, "sigma_c.scale": 1.0,
            "pi_c.scale": 1.0, "sigma_c.gauss": 5 / 29.9792458, "pi_c.gauss": 5 / 29.9792458})
    b = abs(result.values["sigma_c.exchange_z0"])
    return result, b, ratio * g["Z1"] * slope * b


@pytest.mark.slow
def test_nd_ndgao3_ground_splitting(monkeypatch):
    """With a field of its own on Z1 the spin fits as well as the moment: the maps only ask that the
    ground doublet does not cross below 0.85 T, a splitting above about 33 GHz."""
    ns = ndgao3()
    reference = ns["fit_exchange"]((0, 0.85))[0].chi2
    near(reference, 25604, 100)                         # chi2 of 9000 pixels, uncertain by 130
    for ratio, split, low, high in ((1.0, 22.8, 10000, 12000), (1.5, 30.3, 500, 1500),
                                    (1.75, 33.6, -100, 100), (2.73, 52.1, -5, 5)):
        result, b, z1 = fit_with_ground_field(monkeypatch, ns, "spin", ratio)
        assert low < result.chi2 - reference < high, ratio
        near(z1, split, 0.5)
    near(b, 0.66, 0.01)                                 # the field on R1, statistical error 0.002
    for ratio, low, high in ((0.7, 1000, 2500), (0.85, -100, 100)):    # 29 and 33 GHz
        result = fit_with_ground_field(monkeypatch, ns, "moment", ratio)[0]
        assert low < result.chi2 - reference < high, ratio
    # one field for both on the spin: free populations do not repair the crossing
    assert fit_with_ground_field(monkeypatch, ns, "spin", 1.0, True)[0].chi2 - reference > 5000


@pytest.mark.slow
def test_nd_ndgao3_dark_spot():
    """One spectrum of the pi map has a dark spot at 231 GHz, 0.725 T. Masking 3 GHz around it
    moves no slope by 0.01, but takes about 6000 off chi2 in the field ranges that hold it."""
    ns = ndgao3()
    fields, windows = ns["MAPS"]["pi_c"]
    for window in windows:
        for part in fields:
            if part[1] < 0.725:
                continue
            data = ns["field_map"]("pi_c", part, window)
            spot = ((abs(data.nu[:, None] * 29.9792458 - 231) < 3)     # stored in cm^-1
                    & (abs(data.field[None, :] - 0.725) < 0.01))
            assert spot.sum() >= 5              # the narrowest window holds only its edge
            sigma = np.where(spot, 1e6, np.broadcast_to(data.sigma, spot.shape))
            whole, masked = (ns["fit_maps"]([m], 1.0)[0]
                             for m in (data, replace(data, sigma=sigma)))
            near(masked.values["pi_c.scale"], whole.values["pi_c.scale"], SLOPE_TOL)
            if window == windows[0]:
                assert whole.chi2 - masked.chi2 == pytest.approx(6000, rel=0.05)


@pytest.mark.slow
def test_nd_ndgao3_free_operator_has_two_minima():
    """One ion with both ground states filled and a free operator: the pi map along c has a second,
    lower minimum far off. The selection rule removes it, and so do the two sublattices; with these
    the rule costs less than 1 in chi2."""
    ns = ndgao3()
    free = ns["field_map"]("pi_c", (0, 0.5), light="free")
    one = replace(free, sites=None, shared_operator=False)
    (low, chi2_low), (high, chi2_high) = sorted(
        (abs(r.values["pi_c.scale"]), r.chi2) for r in (
            ns["fit_maps"]([one], 0.0, pumping=1.0, start_scale=s)[0] for s in (1.0, 1.2)))
    near([low, high], [0.78, 1.17], SLOPE_TOL)
    near([chi2_low, chi2_high], [3809, 4011], 10)       # chi2 of 2000 pixels, uncertain by 60
    ruled = ns["fit_map"]("pi_c")
    for start in (0.6, 1.0):
        two = ns["fit_maps"]([free], 1.0, start_scale=start)[0]
        near(two.values["pi_c.scale"], ruled.values["pi_c.scale"], SLOPE_TOL)
        assert abs(two.chi2 - ruled.chi2) < 1


@pytest.mark.slow
def test_nd_ndgao3_calibration():
    """chi2 falls by far more on the data than on maps simulated without what is fitted (the docs
    quote calibrate(104, seed=0): data 11333 and 367, largest of the simulations 13 and 19; 3 here,
    which takes a minute)."""
    for any_field, low, high in ((False, 11000, 11700), (True, 330, 410)):
        on_data, falls = ndgao3()["calibrate"](3, any_field=any_field)
        assert low < on_data < high
        assert falls.max() < 30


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


def test_kerse2_files_are_the_authors():
    """The data files are unchanged: their checksums are those of SOURCES.md."""
    folder = EXAMPLES / "literature" / "kerse2"
    listed = {}
    for line in (folder / "SOURCES.md").read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.split("|")]
        if len(cells) > 5 and len(cells[4]) == 64:
            listed[cells[1]] = cells[4]
    assert len(listed) == 6
    for name, checksum in listed.items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == checksum, name


def test_kerse2_neutron():
    """Scheie et al., PRB 101, 144432 (2020). Its errors are 1 to 25 % of the values (Table I).
    With the energy correction the fits from the published sets land within 1 % of Table I and 2 %
    of Table II; without it Table I comes out within 8 %. The recipes keep the authors' points."""
    r = run("14_kerse2_neutron")
    example = runpy.run_path(str(EXAMPLES / "14_kerse2_neutron.py"))
    # Table IV: the low levels to 0.004 meV, the three high ones are printed to 0.1 meV
    np.testing.assert_allclose(r["authors_levels"][:5], example["TABLE_IV"][:5], atol=0.004)
    np.testing.assert_allclose(r["authors_levels"][5:], example["TABLE_IV"][5:], atol=0.05)
    # the literature numbers as the paper prints them (Sec. III; Appendix B)
    assert example["OBSERVED"] == [0.915, 3.504, 5.15, 5.56]
    assert example["REDUCED_CHI2"] == (31.9, 29.8)
    # the fitted points of the authors' notebook: 289, cut on the energy axis as measured
    for calibrated in (True, False):
        cuts = example["project"](calibrated).data_sets()[:3]
        assert [len(cut.x) for cut in cuts] == [59, 115, 115]
    # the printed g are 2<J>, without the Lande factor 6/5 of Er3+ (as the authors' code gives it)
    np.testing.assert_allclose(r["authors_g"], 1.2 * np.array([6.0, 4.9]), atol=0.05)

    for name, (value, _) in example["TABLE_I"].items():
        assert abs(r["model1"]["values"][name]) == pytest.approx(abs(value), rel=0.01), name
        assert abs(r["model1_raw"]["values"][name]) == pytest.approx(abs(value), rel=0.08), name
    for name, value in example["TABLE_II"].items():
        assert abs(r["model2"]["values"][name]) == pytest.approx(abs(value), rel=0.02), name
    for label in ("model1", "model2"):
        v = r[label]["values"]
        assert v["B43"] * v["B63"] > 0 and (v["B20"] < 0) == (label == "model1")
    assert np.all(np.abs(list(example["pulls"](r["model1"]).values())) < 1)
    assert np.all(np.abs(list(example["pulls"](r["model1_raw"]).values())) < 2)

    # the model misses the cuts: said, and the errors are enlarged for it
    for label in ("model1", "model1_raw", "model2"):
        assert {"cold", "warm", "hot"} <= set(r[label]["misfit"])
        assert all(r[label]["errors"][n] > r[label]["unscaled"][n] for n in example["NAMES"])

    # observed peaks: all within 0.05 meV with the correction; without it the fourth is not
    observed = np.array(example["OBSERVED"])
    assert np.all(np.abs(observed - r["model1"]["levels"][1:5]) < 0.05)
    assert 0.05 < np.abs(observed - r["model1_raw"]["levels"][1:5]).max() < 0.07
    close(r["model1"]["g"], [7.2, 5.9], 1)
    np.testing.assert_allclose([r["model1"]["chi_rms"], r["model1_raw"]["chi_rms"]], 0.044,
                               atol=0.002)
    close([r["model1"]["cuts_reduced"], r["model1_raw"]["cuts_reduced"]], [53, 71], 0)
    close(r["ratio"], 0.94)                 # the paper: 29.8 / 31.9
    assert r["model2"]["g"][0] < 0.01
    close(r["model2"]["g"][1], 11.6, 1)

    # M(H) at 2 K, not fitted: measured, Model 1, Model 2 (mu_B per Er), H || ab (x) and c (z)
    for key, printed in (("moment", {"x": [4.66, 4.31, 1.98], "z": [2.00, 2.67, 5.80]}),
                         ("moment_top", {"x": [7.28, 6.55, 6.97], "z": [5.92, 6.12, 6.86]})):
        for axis, values in printed.items():
            np.testing.assert_allclose(r[key][axis], values, rtol=0, atol=0.01, err_msg=key + axis)
    # the anisotropy at 1 T picks the easy plane; for H || ab at 5.4 T Model 2 is the closer one
    for measured, one, two in r["moment"].values():
        assert abs(one - measured) < abs(two - measured)
    assert r["moment"]["x"][1] > r["moment"]["z"][1] and r["moment"]["x"][2] < r["moment"]["z"][2]
    top = r["moment_top"]
    assert abs(top["x"][2] - top["x"][0]) < abs(top["x"][1] - top["x"][0])
    assert abs(top["z"][1] - top["z"][0]) < abs(top["z"][2] - top["z"][0])


@pytest.mark.slow
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_kerse2_without_start(seed):
    """From no start value nothing is determined: both published models are listed, and the
    powder data prefer Model 2."""
    example = runpy.run_path(str(EXAMPLES / "14_kerse2_neutron.py"))
    result = example["search"](seed)
    assert result.state == "several" and not result.determined
    second, first = result.solutions
    assert second["chi2"] < first["chi2"]
    for solution, table, tolerance in ((first, "TABLE_I", 0.01), (second, "TABLE_II", 0.02)):
        for name, value in example[table].items():
            value = value[0] if table == "TABLE_I" else value
            found = abs(solution["params"][name] * example["TO_MEV"][name])
            assert found == pytest.approx(abs(value), rel=tolerance), (table, name)


# ---- docs/tutorial_memory.md and its scripts, examples/16 to 18
MEMORY = {"1": "16_eu_yso_memory", "2": "17_nd_yvo4_lambda", "3": "18_er_cawo4_memory"}


@lru_cache(maxsize=None)
def shown(name):
    """(what main() returns, what it prints)."""
    main = runpy.run_path(str(EXAMPLES / f"{name}.py"))["main"]
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        result = main()
    return result, out.getvalue()


def check_quotes(text, name):
    """Every block of ``text`` that is not the output of its own code is a piece of what the script
    ``name`` prints."""
    from test_docs import BLOCK, assert_same
    blocks = re.findall(r"```text\n(.*?)```", BLOCK.sub("", text), re.S)
    assert blocks
    printed = shown(name)[1].splitlines()
    for block in blocks:
        first, size = block.split("\n", 1)[0].split()[:2], len(block.splitlines())
        starts = [i for i, line in enumerate(printed) if line.split()[:2] == first]
        assert starts, f"not printed:\n{block}"
        for i in starts:
            try:
                assert_same(block, "\n".join(printed[i:i + size]))
                break
            except AssertionError:
                if i == starts[-1]:
                    raise


@pytest.mark.parametrize("part", list(MEMORY))
def test_memory_page_quotes_the_script(part):
    """Every block of the page that is not the output of its own code is a piece of what the script
    of that part prints."""
    from test_docs import page
    check_quotes(page("tutorial_memory").split("\n## ")[int(part)], MEMORY[part])


def test_eu_yso_memory():
    r = shown("16_eu_yso_memory")[0]
    # fitted (Ma et al.), and measured in another study: arXiv:1710.07591, Table II, p. 8
    close(r["7F0"], [46.18, 34.54])
    close(r["5D0"], [75.03, 101.65])
    np.testing.assert_allclose(r["7F0"], [46.25, 34.54], atol=0.1)
    # only the image of the printed tensors has the line that Lv et al. measure at 12.456 MHz
    printed, image = r["at Ma field"]
    assert abs(image - 12.456) < 0.005 < 1 < abs(printed - 12.456)
    rms, largest, second = r["match"]
    assert rms < 0.02 and largest < 0.03 and second > 5 * rms and r["printed"] > 0.5
    assert r["zero chosen"] <= 0.03 < 0.1 < r["zero printed"]        # errors of that table: 3 points

    size, MHz, width_Hz, bend = r["clock"]
    assert abs(size - 1.261) < 0.001          # Ma et al., Fig. 5: 0.8 mT apart, their last digit is 1 mT
    close(MHz, 12.456)                                           # Lv et al., p. 2
    assert 0.95 < 1.2968 / size < 1.05                           # their field, Ma's coil below 5 %
    assert r["Lv angles"][1] < 2 < 30 < r["Lv angles"][0]

    offsets = r["offsets"]
    assert offsets["at the point"][2] == pytest.approx(width_Hz, rel=1e-3)
    for i in (1, 2):                                    # first order in the offset: ten times each
        assert offsets["tilted by 1 deg"][i] / offsets["tilted by 0.1 deg"][i] == pytest.approx(
            10, rel=0.05)
    assert offsets["1 mT across"][1] > 40 * width_Hz
    *_, at_point, nominal, _ = r["spread"]
    assert at_point < 1 < 20 < nominal                           # kHz: the point moves, not f

    assert r["Lv table"] <= 0.015 < 0.5 < r["Lv table, printed"]    # their table has two digits
    assert r["Lv splittings"][0] < 0.02 and 0.5 < r["Lv splittings"][1] < 1.5
    close(r["nearest"][2, 2], 0.27)
    close(r["3g-3e to 5g-4e, Lv"], 0.87, 1)
    close(r["D2 reversed"], 5.8, 1)
    assert r["other subsite"] == pytest.approx(r["Lv angles"][1], abs=1e-6)
    assert 5 < r["Ma angle"] < 8                            # their own print of the direction
    splittings, lines = r["draws move"]                          # kHz, against their 14 kHz
    assert 2.5 < lines / r["fit error"] < 3.5 < splittings / r["fit error"] < 4.5


def test_nd_yvo4_lambda():
    r = shown("17_nd_yvo4_lambda")[0]
    g = {"ground": (0.915, 2.361), "excited": (1.130, 0.280)}       # (par, perp), Afzelius p. 3

    def closed_form(degrees, sign=1):
        t = np.radians(degrees)
        a, b = (np.arctan2(perp * np.sin(t), par * np.cos(t)) for par, perp in g.values())
        return np.tan((a - sign * b) / 2) ** 2

    for degrees, (tensor, crystal) in r["R"].items():
        assert tensor == pytest.approx(closed_form(degrees), abs=1e-9)
        assert crystal == pytest.approx(tensor, abs=0.015)      # no g value goes into this one
    close([r["R"][45][0], r["R"][51][0]], [0.270, 0.278], 3)    # printed, p. 4
    assert abs(r["R"][45][1] - 0.29) < 2 * 0.02                 # measured, p. 5
    best, value, low, high = r["maximum"]
    assert abs(best - 51) < 1 and abs(value - 0.278) < 0.001 and low < 45 < 51 < high
    assert r["wrong"][0] == pytest.approx(closed_form(45, -1), abs=1e-9)
    assert min(r["wrong"]) > 0.7

    t = np.radians(45)
    ground, excited = (MU_B_SI * 0.31 * np.hypot(par * np.cos(t), perp * np.sin(t))
                       / H_SI / 1e9 for par, perp in g.values())
    np.testing.assert_allclose(r["splittings"], (ground, excited), rtol=1e-3)
    close(r["positions"], [-5.67, -2.10, 2.10, 5.67])
    ratios = list(r["polarisation"].values())
    assert ratios[1] == pytest.approx(1 / ratios[0], rel=0.01) and 1 < ratios[2] < ratios[1]
    alone, every = r["cycles"][45]
    assert alone == pytest.approx(1 + 1 / r["R"][45][1], rel=0.02) and every < alone
    assert r["cycles"][0][1] == pytest.approx(r["limit"], rel=0.02)
    close(r["cycles with f"], 1 / (1 - 0.5 * (1 - 1 / r["cycles"][0][1])), 6)


def test_nd_yvo4_decay_across_c_over_along_c():
    """In a uniaxial crystal (c = z) the absorption depth of a wave goes as |d|^2 / n, and the decay
    rate of a dipole is the sum over the two waves of every direction s of n^3 |d.e|^2, with
    e.eps.e = 1 and (1 - s s^T) e = eps e / n^2. The factor of the script, from the ratio of the
    depths to the ratio of the decay rates across and along c, against that sum."""
    r = shown("17_nd_yvo4_lambda")[0]
    ns = runpy.run_path(str(EXAMPLES / "17_nd_yvo4_lambda.py"))
    n_o, n_e = ns["N_O"], ns["N_E"]
    at = 0.879 ** 2                    # um^2: the Sellmeier equation of the data sheet at 879 nm
    assert n_o == pytest.approx(np.sqrt(3.77834 + 0.069736 / (at - 0.04724) - 0.0108133 * at),
                                abs=0.005)
    assert n_e == pytest.approx(np.sqrt(4.59905 + 0.110534 / (at - 0.04813) - 0.0122676 * at),
                                abs=0.005)
    eps = np.diag([n_o ** 2, n_o ** 2, n_e ** 2])
    nodes, weights = np.polynomial.legendre.leggauss(30)
    rate = np.zeros(3)
    for c, weight in zip(nodes, weights):
        for phi in np.linspace(0, 2 * np.pi, 40, endpoint=False):
            s = np.array([np.sqrt(1 - c * c) * np.cos(phi), np.sqrt(1 - c * c) * np.sin(phi), c])
            over_n2, e = eigh(np.eye(3) - np.outer(s, s), eps)
            rate += weight * (e[:, 1:] ** 2 @ over_n2[1:] ** -1.5)      # the first is s itself
    factor = rate[0] / rate[2] * n_o / n_e
    assert r["decay over depth"] == pytest.approx(factor, rel=1e-9)
    depth = (0.070 + 0.025) / (0.75 + 2.62)                             # sigma over pi, p. 5
    assert r["limit"] == pytest.approx(1 + 1 / (2 * factor * depth), rel=1e-9)
    close(r["limit"], 19.6, 1)


def test_er_cawo4_memory():
    r = shown("18_er_cawo4_memory")[0]
    # Marsh et al., Table II: field (T), MHz, |S2| (1e-3 GHz/T^2)
    table = {(5, 6): (1.569, 449.6, 2.04), (13, 14): (1.587, 441.8, 1.93),
             (14, 15): (1.980, 445.6, 1.24), (6, 7): (1.997, 455.4, 1.26),
             (12, 14): (4.208, 77.40, 1240)}
    for pair, (field, MHz, S2) in table.items():
        size, found, half = r["table"][pair]
        assert abs(size - field) < 0.0015 and abs(found - MHz) < 0.07
        assert half == pytest.approx(S2, rel=0.005)

    zero = r["zero"]
    assert set(zero) == {("marsh2026", 0, 15), ("mair2026", 4, 11), ("mair2026", 3, 12),
                         ("mair2026", 0, 15)}
    close(zero["mair2026", 4, 11][0], 3.0266, 4)                 # p. 11
    close(zero["mair2026", 0, 15][0], 3.4849, 4)
    # |S2| without the strain term, as the record states it (the paper, with it: 3.96 and 3.82)
    close([1e-3 * zero["mair2026", a, b][1] for a, b in ((3, 12), (4, 11))], [3.87, 3.76])
    close(r["pairs"]["mair"], [0.86, 0.55])                      # measured, Mair et al.
    assert max(np.abs(r["pairs"]["marsh"])) < 1e-6
    moment, missing = r["zero change"]
    assert moment < 0.005                          # another g_n, at zero field
    close(100 * missing, 6.5, 1)                   # the terms that the tensors lack, at zero field

    ratio = {key: total[2] / total[3] for key, total in r["residual"].items()}   # (uT left, noise)
    assert ratio[0, 7] == pytest.approx(17, rel=0.05)            # p. 11
    assert ratio[17, 7] < r["measured ratio"] < ratio[10, 7] < 9 < ratio[10, 14]

    # the crystal fields: g_n across c of Bernal's as in test_rank34, and the range levels allow
    names = ("Bernal", "levels", "largest", "smallest")
    close([r["g_n"][name][0] for name in names], [-6.51, -7.50, -17.17, -4.52])
    close([r["g_n"][name][1] for name in names], [-6.85, -6.45, -9.43, -9.88])
    close(r["range"]["across"], [-17.17, -4.52])
    close(r["range"]["along"], [-15.11, -3.80])
    close(r["fit"][0], 3.35)
    assert r["fit"][1] == 7
    moved = r["moved"]
    assert any(abs(B - 113.2) < 0.1 for B, _ in moved[4, 5]["bare"])
    for name in names:
        assert max(B for B, _ in moved[4, 5][name]) < 10         # no point near 113 mT
        for pair in ((5, 6), (13, 14), (6, 7), (14, 15)):        # none near 1.6 or 2 T, none at MHz
            assert max(B for B, _ in moved[pair][name]) < 500
            assert min(f for _, f in moved[pair][name]) > 100
        assert 49 < min(B for B, _ in moved[5, 6][name]) < 56
        assert max(r["own (4, 5)"][name]) < 10 and r["own high"][name] < 0.6
        for mT, _, _, width, _, _ in r["own"][name]:
            assert 40 < mT < 60 and width < 5
    times = [row[4] / row[3] for name in names for row in r["own"][name]]     # 22.5 deg away
    assert [min(times), max(times)] == pytest.approx([47.4, 459], rel=0.02)
    mT, MHz, drive, difference = r["chosen"]
    assert abs(mT - 49.7) < 0.1 and drive > 10 and difference > 0.01
    assert 0.3 < r["spread"] < 1 and 40 < r["reversed"] < 47   # mT

    close(r["second order off"], [18.6, 83.7], 1)                # MHz, at 1.57 and 2.65 T
    slopes = r["slopes"]          # 0 deg, 45 deg, mean, g_n read, second order (2), read (2)
    assert slopes["bare", 0.2][2] < 30 and slopes["bare", 1.0][2] < 3
    for name in names:
        true = r["g_n"][name][0]
        assert slopes[name, 0.2][2] > 2 * slopes["bare", 0.2][2]     # tells them apart
        assert slopes[name, 0.2][3] == pytest.approx(true, rel=0.1)  # reads g_n back
    # which 1 T does not: too small by these percentages
    close([100 * (1 - slopes[name, 1.0][3] / r["g_n"][name][0]) for name in names],
          [18, 20, 39, 10], 0)
    assert r["line"][1] > 0.5 and r["line"][2] > 0.02            # the line can be seen
    (low, high), (low5, high5) = r["off azimuth"][1], r["off azimuth"][5]        # Hz
    close([low, high], [3.7, 30.7], 1)
    close([low5, high5], [17, 152], 0)
    assert 4 < low5 / low < 6 and 4 < high5 / high < 6           # a kink in azimuth


def test_er_cawo4_memory_ground_doublets():
    """Z1 of every crystal field of the example holds M = +-3/2 mod 4, as observed, and has g within
    0.6 (along c) and 0.1 (across) of the measured 1.247 and 8.38. The lowest doublet of set D of
    Gualtieri and de Lhery, which the example took before, passes these g limits: its irrep is what
    catches it. Its doublet of the observed irrep, 11.54 cm^-1 higher, fails them.

    The second doublet holds M = +-1/2, as observed, except at the smallest g_n, where the order of
    the two kinds is not that of the levels."""
    from starkfield import free_ion

    def ground(field):
        scheme = Hamiltonian(Ion("Er3+"), "S4").solve({**free_ion("Er3+"), **field})
        return scheme, scheme.irreps[0], scheme.g_tensor(0)

    def near(g):
        return abs(g.along((0, 0, 1)) - 1.247) < 0.6 and abs(g.along((1, 0, 0)) - 8.38) < 0.1

    observed, other = "1E1/2+2E1/2", "1E3/2+2E3/2"               # M = +-3/2 and +-1/2 mod 4
    r = shown("18_er_cawo4_memory")[0]
    assert set(r["fields"]) == {"Bernal", "levels", "largest", "smallest"}
    for name, field in r["fields"].items():
        scheme, irrep, g = ground(field)
        assert irrep == observed and near(g), name
        second = observed if name == "smallest" else other
        assert scheme.irreps[1] == r["next"][name] == second, name
    close([r["Z2"]["smallest"], r["Z2 +-1/2"]["smallest"]], [572, 700], 0)         # GHz
    for name in ("Bernal", "levels", "largest"):
        assert r["Z2 +-1/2"][name] == r["Z2"][name]
    path = EXAMPLES / "literature" / "er_cawo4_gualtieri1971.json"
    scheme, irrep, g = ground(json.loads(path.read_text(encoding="utf-8"))["parameters"]["values"])
    assert irrep == other and near(g)
    i = list(scheme.irreps).index(observed)                      # its doublet of the right kind
    close((scheme.energies[i] - scheme.energies[0]), 11.54)
    assert not near(scheme.g_tensor(i))


def test_er_cawo4_memory_terms_that_the_tensors_miss():
    """docs/manual.tex: rms over the 16 states of what the tensors of Z1 miss at a field, against
    the states of the ground multiplet, over 203 directions of the field, and what ranks 3 and 4
    bring at zero field."""
    from starkfield import free_ion, library
    from starkfield.hyperfine import hyperfine_levels, spin_hamiltonian

    def rms(d):                                                  # MHz, about the mean of the states
        return 1e3 * np.std(d, axis=-1)

    z = (np.arange(200) + 0.5) / 200                             # Fibonacci points and x, y, z
    a = np.pi * (3 - np.sqrt(5)) * np.arange(200)
    s = np.sqrt(1 - z**2)
    directions = np.vstack([np.eye(3), np.column_stack([s * np.cos(a), s * np.sin(a), z])])
    fields = shown("18_er_cawo4_memory")[0]["fields"]
    Q = library.load("er167-cawo4-z1-marsh2026").spin_hamiltonian(g_n=-0.1618).Q
    missed, brought = {}, {}
    for name, field in fields.items():
        scheme = Hamiltonian(Ion("Er3+"), "S4").solve({**free_ion("Er3+"), **field})
        lattice = Q - spin_hamiltonian(scheme, 0, "167Er", lattice=np.zeros((3, 3))).Q
        h = spin_hamiltonian(scheme, 0, "167Er", lattice=lattice)
        tensors, two = h.system(), replace(h, octupole=None, hexadecapole=None).system()
        brought[name] = rms(tensors.levels((0, 0, 0)) - two.levels((0, 0, 0)))
        for size in (0.01, 0.1):                                 # tesla
            exact = hyperfine_levels(scheme, "167Er", 0, size * directions, method="truncated",
                                     extra=7, lattice=lattice).energies
            d = rms(exact - np.array([tensors.levels(B) for B in size * directions]))
            missed[name, size] = d.min(), d.max()

    def span(names, size):
        return min(missed[n, size][0] for n in names), max(missed[n, size][1] for n in names)

    every, first = tuple(fields), ("Bernal", "levels")
    (a, b), (c, d) = span(every, 0.01), span(every, 0.1)
    (e, f), (p, q) = span(first, 0.01), span(first, 0.1)
    manual = (Path(__file__).parents[1] / "docs" / "manual.tex").read_text(encoding="utf-8")
    assert (f"{a:.1f} to {b:.1f}\\,MHz (rms) at 10\\,mT and {c:.1f} to {d:.0f}\\,MHz at 0.1\\,T"
            in manual)
    assert f"{e:.2f} to {f:.2f} and {p:.1f} to {q:.1f}\\,MHz" in manual
    assert (f"({min(brought.values()):.1f} to {max(brought.values()):.1f}\\,MHz at zero field)"
            in manual)
    assert all(missed[name, 0.1][0] > brought[name] for name in every)      # "at 0.1 T it is more"


def test_er_cawo4_memory_second_order_sizes():
    """The sizes of rank 3 and 4 that docs/literature.md states at the ends of the range of g_n."""
    from starkfield import free_ion
    from starkfield.hyperfine import spin_hamiltonian

    fields = shown("18_er_cawo4_memory")[0]["fields"]
    for name, q3, d4 in (("largest", 0.101, 1.8e-3), ("smallest", 0.007, 1.7e-4)):
        scheme = Hamiltonian(Ion("Er3+"), "S4").solve({**free_ion("Er3+"), **fields[name]})
        h = spin_hamiltonian(scheme, 0, "167Er")
        close(1e3 * np.linalg.norm(h.octupole[:2, 5:]), q3, 3)
        assert 1e3 * np.hypot(*h.hexadecapole[7:]) == pytest.approx(d4, rel=0.03)
        assert np.linalg.det(h.A) < 0                            # A_par of the paper's sign


def test_er_cawo4_memory_points_of_second_order_miss():
    """Part 3: the table's points are from the states of the ground multiplet; second order alone
    misses them by up to 0.11 mT and 55 kHz, most at the largest g_n."""
    from starkfield import free_ion, library
    from starkfield.hyperfine import hyperfine_levels, spin_hamiltonian

    r = shown("18_er_cawo4_memory")[0]
    Q = library.load("er167-cawo4-z1-marsh2026").spin_hamiltonian(g_n=-0.1618).Q
    size, frequency = {}, {}
    for name, field in r["fields"].items():
        scheme = Hamiltonian(Ion("Er3+"), "S4").solve({**free_ion("Er3+"), **field})
        lattice = Q - spin_hamiltonian(scheme, 0, "167Er", lattice=np.zeros((3, 3))).Q
        second = hyperfine_levels(scheme, "167Er", 0, lattice=lattice).system
        for mT, azimuth, MHz, *_ in r["own"][name]:
            a = np.radians(azimuth)
            B = 1e-3 * mT * np.array([np.cos(a), np.sin(a), 0])
            for _ in range(3):                     # Newton to the stationary point of second order
                t = second.transition(5, 6, B)
                B[:2] -= np.linalg.solve(t.curvature[:2, :2], t.gradient[:2])
            size[name, azimuth] = 1e3 * np.linalg.norm(B) - mT                               # mT
            frequency[name, azimuth] = 1e6 * second.transition(5, 6, B).frequency - 1e3 * MHz  # kHz
    for missed, most in ((size, 0.11), (frequency, 55)):
        worst = max(missed, key=lambda key: abs(missed[key]))
        assert worst[0] == "largest"
        assert abs(missed[worst]) == pytest.approx(most, rel=0.05)


def advice_eu(r):
    """The numbers that part 1 states in its own words, from the script's results."""
    size, MHz, width, _ = r["clock"]
    splittings, lines = r["draws move"]
    at_point = r["offsets"]["at the point"][1]
    times = min(r["offsets"][name][1] for name in ("|B| 1 mT too large", "tilted by 0.1 deg"))
    much = r["offsets"]["tilted by 1 deg"][1] / at_point
    gap = 100 * (1.2968 / size - 1)                             # measured by Lv et al.
    return {
        "width at the point": f"the width is {width:.3f} Hz",
        "measured above": f"{gap:.1f} % above the calculation",
        "axes": f"agree to {r['Lv angles'][1]:.1f} degrees",
        "D2 reversed": f"the gap is {r['D2 reversed']:.1f} degrees",
        "other subsite": f"it is {r['other subsite']:.1f} degrees again",
        "Ma's vector": f"{r['Ma angle']:.1f} degrees in D1, D2, b",
        "what to trust": f"{gap:.1f} % in size and {r['Lv angles'][1]:.1f} degrees",
        "branching": f"the chosen signs to {100 * r['Lv table']:.1f} points",
        "splittings": f"within {r['Lv splittings'][0]:.2f} MHz in the ground and "
                      f"{r['Lv splittings'][1]:.1f} MHz",
        "close pairs": f"{r['close'][0]} of the 630 pairs",
        "strong pairs": f"{r['close'][1]} of them with both lines",
        "neighbour": f"neighbour {r['nearest'][2, 2]:.2f} MHz away",
        "their neighbour": f"two lines are {r['3g-3e to 5g-4e, Lv']:.2f} MHz apart",
        "too wide": f"by a factor of {lines / r['fit error']:.0f} to {splittings / r['fit error']:.0f}",
        "offsets": f"about {10**round(np.log10(times / at_point)):.0f} times larger",
        "1 degree": f"more than {10**int(np.log10(much))} times larger",
        "line to measure": f"the {MHz:.2f} MHz line",
        "echo, cited": "T2 = 18.7 +- 0.7 s",                 # Lv et al., p. 2
    }


def advice_nd(r):
    best, _, low, high = r["maximum"]
    cycles = r["cycles"][0][1]
    return {
        "good angles": f"from {low:.0f} to {high:.0f} degrees is within 5 %",
        "lines apart": f"at least {np.diff(r['positions']).min():.1f} GHz apart",
        "splittings": f"({r['splittings'][0]:.2f} and {r['splittings'][1]:.2f} GHz at 0.31 T)",
        "cycles": f"the number to about {cycles:.0f}",
        "what f takes": f"most of the {cycles:.0f} away",
    }


def advice_er(r):
    G = r["zero"]["mair2026", 4, 11]                 # GHz, |S2|, width at 7 and 14 uT, drive
    K = r["zero"]["marsh2026", 0, 15]
    G2 = r["zero"]["mair2026", 3, 12]
    total = {key: row[2] / row[3] for key, row in r["residual"].items()}
    names = ("Bernal", "levels", "largest", "smallest")

    def nuclear(pair, name):                         # the points near 400 to 500 MHz, mT
        return max(B for B, f in r["moved"][pair][name] if f > 100)

    pairs = ((13, 14), (6, 7), (14, 15), (5, 6))
    new = [nuclear(pair, name) for pair in pairs for name in names]
    factors = [nuclear(pair, "bare") / nuclear(pair, name) for pair in pairs for name in names]
    low = [min(r["moved"][5, 6][name]) for name in ("bare", *names)]           # (mT, MHz)
    shifts = [abs(B - low[0][0]) for B, _ in low[1:]]
    own = [row for name in names for row in r["own"][name]]      # mT, az, MHz, w, turned, shift
    moves = [abs(row[5]) for row in own]
    every = [B for B, _ in low] + [row[0] for row in own]
    (one, five), slopes = (r["off azimuth"][d] for d in (1, 5)), r["slopes"]
    at_02 = {name: slopes[name, 0.2] for name in names}  # 0, 45, mean, read, second (2), read (2)
    true = {name: r["g_n"][name][0] for name in names}
    short = {name: 100 * (1 - at_02[name][3] / true[name]) for name in names}
    alone = max(100 * abs(1 - g / true[name]) for name in names for g in at_02[name][6:])
    second = max(abs(at_02[name][4 + i] - at_02[name][i]) for name in names for i in (0, 1))
    at_1 = {name: slopes[name, 1.0][3] for name in names}
    under = [100 * (1 - at_1[name] / true[name]) for name in names]
    spread = [max(ms) / min(ms)
              for ms in ([nuclear(pair, name) for name in names] for pair in pairs)]
    zeeman = 8.3 * MU_B_SI / H_SI / 1e9              # GHz/T across c, g of Marsh et al.
    manual = (Path(__file__).parents[1] / "docs" / "manual.tex").read_text(encoding="utf-8")
    a, b, c, d = re.search(r"(\S+) to (\S+)\\,MHz \(rms\) at 10\\,mT and (\S+) to (\S+)\\,MHz at "
                           r"0\.1\\,T", manual).groups()
    T2 = r["measured T2"]
    return {
        "G width": f"({1e6 * G[2]:.2f} kHz wide at 7 uT, {1e6 * G[3]:.1f} kHz at 14 uT)",
        "K width": f"({1e6 * K[2]:.1f} to {1e6 * K[3]:.0f} kHz)",
        "G lines": f"two lines at {G[0]:.4f} and {G2[0]:.4f} GHz, {1e3 * (G2[0] - G[0]):.1f} MHz",
        "G": f"G at {G[0]:.3f} GHz",
        "K": f"K near {K[0]:.3f} GHz",
        "K derivative": f"{2e-3 * K[1]:.1f} MHz/mT^2",
        "residual": f"from {total[0, 7]:.0f} to {total[10, 7]:.1f}",
        "residual, 14 uT": f"it gives {total[10, 14]:.1f}",
        "measured": f"{T2['G']} and {T2['K']} us in their 34 ppm sample",
        "measured again": f"{T2['G']} us for G and {T2['K']} us for K",
        "terms missing": f"{a} to {b} MHz at 10 mT and {c} to {d} MHz at 0.1 T",
        "moved to": f"move to {min(new) / 1e3:.1f} to {max(new) / 1e3:.1f} T",
        "by a factor": f"a factor of {min(factors):.0f} to {max(factors):.0f}",
        "(4, 5)": f"(4, 5) at {sorted(B for B, _ in r['moved'][4, 5]['bare'])[1]:.0f} mT",
        "(5, 6) moves": f"by {min(shifts):.0f} to {max(shifts):.0f} mT",
        "shift off azimuth": f"{round(min(moves), -2):.0f} to {round(max(moves), -2):.0f} kHz away",
        "field to try": f"near {5 * round(min(low)[0] / 5):.0f} to {5 * round(max(low)[0] / 5):.0f} "
                        "mT",
        "frequency to try": f"at about {min(f for _, f in low):.0f} to "
                            f"{max(f for _, f in low):.0f} MHz",
        "scan": f"from about {10 * np.floor(min(every) / 10):.0f} to "
                f"{10 * np.ceil(max(every) / 10):.0f} mT",
        "full systems": f"at {min(row[0] for row in own):.0f} to {max(row[0] for row in own):.0f} mT "
                        f"and {min(row[2] for row in own):.0f} to {max(row[2] for row in own):.0f} MHz",
        "period": "azimuth over 90 degrees",             # S4: the pattern repeats four times
        "field step": f"by about {r['step']:.1f} mT",
        "azimuth step": f"gives {one[0]:.0f} to {one[1]:.0f} Hz, 5 degrees {round(five[0], -1):.0f} "
                        f"to {round(five[1], -1):.0f} Hz",
        "Zeeman across c": f"{round(1.57 * zeeman, -1):.0f} to {round(2.65 * zeeman, -1):.0f} GHz",
        "Z2": f"Z2 is at {round(r['Z2']['Bernal'], -1):.0f} GHz (Bernal) and "
              f"{round(r['Z2']['levels'], -1):.0f} GHz",
        "Z2 at the largest": f"puts it at {round(r['Z2']['largest'], -1):.0f} GHz",
        "wrong symmetry": f"the next doublet, at {round(r['Z2']['smallest'], -1):.0f} GHz, is "
                          "of the wrong symmetry",
        "observed kind": f"at {round(r['Z2 +-1/2']['smallest'], -1):.0f} GHz: that fit",
        "spread": f"a factor of {min(spread):.1f} to {max(spread):.1f}",
        "slope, bare": f"{slopes['bare', 0.2][2]:.0f} MHz/T with the bare g_n",
        "slopes": f"{min(a[2] for a in at_02.values()):.0f} to "
                  f"{max(a[2] for a in at_02.values()):.0f} MHz/T",
        "read back": f"{min(short.values()):.0f} to {max(short.values()):.0f} % too small",
        "one azimuth": f"off by {alone:.0f} %",
        "second order": f"off by up to {second:.0f} MHz/T",
        "at 1 T": f"g_n {min(under):.0f} to {max(under):.0f} % too small "
                  f"({at_1['Bernal']:.1f} for {true['Bernal']:.1f}, {at_1['largest']:.0f} for "
                  f"{true['largest']:.0f})",
        "Zeeman at 1 T": f"about {zeeman:.0f} GHz",
        # cited from the papers, not computed here
        "Mair's ratio": "approximately 17 times longer",     # p. 11
        "their reason": "may be attributed",
        "their field": "9 to 17 uT",
        "their 50 ppm sample": "414 and 36 us",
        "spin temperature": "13 mK",                         # p. 7
        "Marsh's estimate": "more than 3 s",                 # p. 6
        "Marsh's spectra": "between 2.6 and 3.8 GHz",        # Fig. 3, p. 4
        "measured Z2": "about 600 GHz is quoted",             # Mair et al., p. 3
    }


ADVICE = {"1": advice_eu, "2": advice_nd, "3": advice_er}


@pytest.mark.parametrize("part", list(ADVICE))
def test_memory_page_advice_follows_from_the_script(part):
    """The numbers in the prose, not only those in the grey blocks: name -> text that the page must
    have, made from what the script of that part returns (and a few cited from the papers)."""
    from test_docs import BLOCK, page
    text = page("tutorial_memory").split("\n## ")[int(part)]
    prose = " ".join(re.sub(r"```.*?```", "", BLOCK.sub("", text), flags=re.S).split())
    missing = {name: said for name, said in ADVICE[part](shown(MEMORY[part])[0]).items()
               if " ".join(said.split()) not in prose}
    assert not missing, missing
    # said twice on part 3: both times the same number, which the table above then holds
    assert len(set(re.findall(r"\(4, 5\) at (\d+) mT", prose))) == (1 if part == "3" else 0)


@pytest.mark.slow
def test_er_cawo4_memory_with_every_state():
    """Part 3 quotes slopes and (5, 6) points computed with the states of the ground multiplet:
    all 2912 states of every crystal field give the same."""

    from starkfield import free_ion, library
    from starkfield.hyperfine import hyperfine_levels, spin_hamiltonian

    r = shown("18_er_cawo4_memory")[0]
    every = run("18_er_cawo4_memory", True)
    for key, row in r["slopes"].items():                          # MHz/T and g_n
        assert every["slopes"][key] == pytest.approx(row, abs=0.05)
    assert every["second order off"] == pytest.approx(r["second order off"], abs=0.5)

    Q = library.load("er167-cawo4-z1-marsh2026").spin_hamiltonian(g_n=-0.1618).Q
    for name, field in r["fields"].items():
        scheme = Hamiltonian(Ion("Er3+"), "S4").solve({**free_ion("Er3+"), **field})
        lattice = Q - spin_hamiltonian(scheme, 0, "167Er", lattice=np.zeros((3, 3))).Q
        for mT, azimuth, MHz, *_ in r["own"][name]:
            a = np.radians(azimuth)
            along = np.array([np.cos(a), np.sin(a), 0])
            fields = np.array([(1e-3 * mT + d) * along for d in (-1e-4, 0, 1e-4)])
            E = hyperfine_levels(scheme, "167Er", 0, fields, method="full", lattice=lattice).energies
            low, middle, high = 1e3 * (E[:, 6] - E[:, 5])
            assert abs(1e-4 * (low - high) / (2 * (low - 2 * middle + high))) < 1e-4       # tesla
            assert abs(middle - MHz) < 0.1


# ---- docs/tutorial_surroundings.md and examples/19_surroundings.py
def test_surroundings_page_quotes_the_script():
    from test_docs import page
    check_quotes(page("tutorial_surroundings"), "19_surroundings")


def test_surroundings():
    """Against point dipoles, two-level splittings, hole positions and comb formulas written here."""
    from starkfield.hyperfine import isotope

    r = shown("19_surroundings")[0]
    g_n, B, phi = isotope("183W").g_n, 0.0672, np.radians(47)
    u = np.array([np.cos(phi), np.sin(phi), 0])
    larmor = 1e-3 * MU_B_SI / 1836.15267343 * g_n * B / H_SI                     # kHz
    for members in r["shells"].values():
        for nucleus, par, perp, lower, upper, contrast in members:
            # 1e-7 = mu_0 / 4 pi; A = scale (3 n n^T - 1) u, kHz, with g = 8.38 in the ab plane
            x, n = np.linalg.norm(nucleus.position), nucleus.position / nucleus.distance
            scale = 1e-10 * MU_B_SI**2 / 1836.15267343 * g_n * 8.38 / H_SI / (x * 1e-10) ** 3
            A = scale * (3 * n * (n @ u) - u)
            assert (par, perp) == pytest.approx((u @ A, np.linalg.norm(A - (u @ A) * u)), rel=1e-6,
                                                abs=1e-3)
            a, b = larmor * u + A / 2, larmor * u - A / 2
            assert (lower, upper) == pytest.approx((np.linalg.norm(a), np.linalg.norm(b)), rel=1e-6)
            assert contrast == pytest.approx(
                (np.linalg.norm(np.cross(a, b)) / lower / upper) ** 2, abs=1e-9)
    assert r["invariant"] == (True, False)
    assert r["nearest"] == [-272, 545] and r["turned"] == [108, 165]
    lower, upper, contrast, alone, on_average = r["one"]
    assert alone == pytest.approx(1 - 2 * contrast) and contrast > 0.9
    assert on_average == pytest.approx(1 - 2 * 0.145 * contrast)
    frozen, _, messages = r["left over"]
    assert not frozen and messages[0].startswith("the frozen ion does not hold")
    assert r["second order"] < 1                                                # Hz at 67.2 mT

    T2 = {key: row[1] for key, row in r["baths"].items()}                        # ms
    assert T2[60, 15] > T2[80, 15] > T2[100, 15] and T2[80, 10] > T2[80, 15] > T2[80, 20]
    assert T2[100, 15] == pytest.approx(27.6, rel=0.03)                          # the manual's
    assert T2[80, 15] == pytest.approx(27.2, rel=0.1) and T2[80, 20] > 23.2 + 0.5
    manual = (Path(__file__).parents[1] / "docs" / "manual.tex").read_text(encoding="utf-8")
    assert "the envelope gives 27.6 and" in manual

    ground, excited = (1e-6 * g * MU_B_SI * 1e-3 / H_SI for g in (8.6, 7.6))     # MHz at 1 mT
    assert r["splittings"] == pytest.approx((ground, excited))
    expected = {0.0: "hole", excited: "hole", ground: "antihole", ground - excited: "antihole",
                ground + excited: "antihole"}
    expected |= {-offset: kind for offset, kind in expected.items()}
    assert {o: k for o, (k, _) in r["holes"].items()} == {
        round(o, 1) + 0.0: k for o, k in expected.items()}
    change = {o: c for o, (_, c) in r["holes"].items()}
    assert all(c == pytest.approx(change[-o], abs=1e-9) for o, c in change.items())
    assert sum(change.values()) == pytest.approx(0, abs=1e-9)    # the absorption is only moved
    assert change[0.0] < 0 < change[round(ground, 1)]
    assert r["bulk"][1] == pytest.approx(1e-6 * 0.78 * MU_B_SI * 1e-3 / H_SI)

    for d, (forward, F, backward, G) in r["comb"].items():
        for efficiency, finesse, back in ((forward, F, False), (backward, G, True)):
            def closed(f):
                t = d / f * np.sqrt(np.pi / (4 * np.log(2)))
                head = (1 - np.exp(-t)) ** 2 if back else t**2 * np.exp(-t)
                return head * np.exp(-(np.pi**2) / (2 * np.log(2) * f**2))
            assert efficiency == pytest.approx(closed(finesse))
            assert closed(finesse) > max(closed(0.99 * finesse), closed(1.01 * finesse))
    assert r["decay"] == pytest.approx((np.exp(-0.4), np.exp(-4e-6 / 12.6e-3)))


def test_surroundings_page_advice_follows_from_the_script():
    """The numbers in the prose: name -> text that the page must have, from the script or cited."""
    from test_docs import BLOCK, page

    from starkfield.hyperfine import isotope
    r = shown("19_surroundings")[0]
    text = page("tutorial_surroundings")
    prose = " ".join(re.sub(r"```.*?```", "", BLOCK.sub("", text), flags=re.S).split())
    near = [m[0] for members in r["shells"].values() for m in members]
    first = min(n.distance for n in near)
    said = {
        "nearest": f"four at {first:.3f} angstrom",
        "abundance": f"probability {near[0].abundance:.3f}",
        "natural": f"starkfield has {isotope('183W').abundance:.4f}",
        "field": "their field of 67.2 mT",
        "left out time": "at one of the 61 times" if r["baths"][80, 15][3] == 1 else "?",
        # cited
        "calculated": "T2 = 27.2 ms", "measured": "23.2 +- 0.5 ms",
        "g ground": "g = 8.6 and 1.4", "g excited": "7.6 and 1.3", "line": "730 MHz",
        "lifetime": "Y1, 6.3 ms", "tensor": "171 kHz", "near the dopant": "165 kHz",
        "outermost": f"antihole is then at {max(r['holes']):.0f} MHz", "below": "23.2 ms is below it",
        "triples": "triples change T2 by 0.03 ms",       # manual: 28.83 and 28.86
    }
    missing = {name: words for name, words in said.items() if words not in prose}
    assert not missing, missing
    manual = (Path(__file__).parents[1] / "docs" / "manual.tex").read_text(encoding="utf-8")
    assert "2: 28.83 & 3: 28.86" in manual


def test_surroundings_page_quadrupole_call(tmp_path):
    """The call that the page shows is accepted and puts the tensor on every 51V. The structure
    here is a stand-in with the labels and the tetragonal cell of YVO4, without its symmetry."""
    from test_docs import page

    from starkfield.cif import read_cif
    from starkfield.coherence import T2Limit
    from starkfield.nuclei import host_nuclei
    path = tmp_path / "stand_in.cif"
    path.write_text("\n".join([
        "data_stand_in", "_cell_length_a 7.12", "_cell_length_b 7.12", "_cell_length_c 6.29",
        "_cell_angle_alpha 90", "_cell_angle_beta 90", "_cell_angle_gamma 90", "loop_",
        "_atom_site_label", "_atom_site_fract_x", "_atom_site_fract_y", "_atom_site_fract_z",
        "Y 0 0 0", "V 0 0 0.5"]), encoding="utf-8")
    call, = re.findall(r"`(host_nuclei\(crystal, \"Y\".*?)`", page("tutorial_surroundings"))
    nuclei = eval(call, {"host_nuclei": host_nuclei, "np": np, "crystal": read_cif(path)})
    vanadium = [n for n in nuclei if n.isotope.name == "51V"]
    assert vanadium
    for n in vanadium:
        np.testing.assert_allclose(n.Q, np.diag([0, 0, 171e-6]), atol=1e-12)
    assert "estimate" in str(T2Limit(1e-3, 2.0, bare=1, drawn=2))
    assert "not a limit" in str(T2Limit(1e-3, 2.0, bare=1, drawn=2))


# ---- docs/tutorial_rates.md and examples/20_rates.py
def test_rates_page_quotes_the_script():
    from test_docs import page
    check_quotes(page("tutorial_rates"), "20_rates")


def test_rates():
    """Against the tanh law of the direct process, the closed forms of an isotropic moment for both
    kinds of diffusion, and the published numbers."""
    r = shown("20_rates")[0]
    x = H_SI * 7.881e9 / (2 * K_B_SI)                           # h nu / 2 k, K
    cold = r["t1"][0.01]
    for T, (time, low, high, share, most, law, factor) in r["t1"].items():
        assert low < time < high and time < most                # rotation alone is a floor
        g = np.exp(np.hypot(np.log(10), np.log(2)))             # coupling squared and sound
        assert g * (1 - 1e-9) <= factor < 1.05 * g              # a little more with Raman
        assert sum(share) == pytest.approx(100, abs=0.5)
        if T <= 0.5:                                            # direct process: tanh
            assert share[0] == pytest.approx(100, abs=0.01)
            assert time == pytest.approx(cold[0] * np.tanh(x / T), rel=1e-3)
            assert law == pytest.approx(4.8 * np.tanh(x / T))
            assert low < law < high
    assert 3 < r["faster"] < 4 and r["t1"][4.0][3][1] > 80
    assert r["energy factor"] == pytest.approx(np.exp((r["levels"][0] - 20.3) / (0.69503 * 2)),
                                               rel=1e-3)

    value, error = r["direct"]
    assert abs(value - 1 / 4.8) < 3 * error
    assert set(r["limits"]) == {"T^9", "orbach 20.3 cm^-1"}
    for _, low, high, calculated in list(r["band"].values())[1:]:
        assert low < calculated < high and high > 1e9           # the data cannot tell

    # g = 8.38 in the plane: 1/T2 = pi mu0 (g mu_B)^2 n p / (9 sqrt 3 hbar), width = that/pi at p = 1
    per_ion = np.pi * MU_0 * (8.38 * MU_B_SI) ** 2 / (9 * np.sqrt(3) * H_SI / (2 * np.pi)) * 1e6
    for (angle, ms, theirs, factor), p in zip(r["instantaneous"],
                                              (0.25 / 10, 0.58 / 11, 0.58 / 1.8)):
        assert 1e3 / ms == pytest.approx(per_ion * 0.7e13 * p, rel=1e-3) and factor == 1
        assert ms == pytest.approx(theirs, rel=0.03)
    for (density, T), width in r["width"].items():
        assert width == pytest.approx(per_ion * density / np.pi / np.cosh(x / T) ** 2, rel=1e-3)
    ppm = 1e-6 * 4 / (5.2429**2 * 11.3737 * 1e-24)
    assert r["ppm instantaneous"] == pytest.approx(1e3 / (per_ion * ppm * 0.58 / 11), rel=1e-3)
    # one slow rate R, no flip-flops: exp(-pi width tau S) = 1/e at 2 tau = T_M, with x = R tau and
    # S = x - 2 x^2/3 + ... for a neighbour that flips up and down
    for T in (0.1, 0.5):
        rate = 1 / (4.8 * np.tanh(x / T))
        first = tau = 1 / np.sqrt(np.pi * r["width"][0.7e13, T] * rate)
        for _ in range(30):
            tau = first / np.sqrt(1 - 2 * rate * tau / 3)
        assert r["memory"][0.7e13, T, False][0] == pytest.approx(2 * tau, rel=1e-2)
    assert r["memory"][0.7e13, 0.01, False][0] > 1e20       # polarised neighbours do nothing
    assert r["memory"][ppm, 0.1, True][0] < r["memory"][ppm, 0.1, False][0] / 10

    # 167Er: the electron flip follows nu^-5 from the even isotope; the nuclear pair is far slower
    (nu, flip, *_, weight), (_, spin, *_, part) = r["nuclear"][15], r["nuclear"][1]
    assert flip == pytest.approx(cold[0] * (7.881 / nu) ** 5, rel=0.15) and weight > 0.95
    assert spin > 1e4 * flip and part < 0.5

    hahn, two, four = (r["pulses"][n] for n in (1, 2, 4))
    assert hahn.seconds == pytest.approx(27.2e-3, rel=0.1) and hahn.seconds > 23.2e-3
    assert two.seconds is None and four.seconds is None and "the expansion fails" in two.why


def test_rates_page_advice_follows_from_the_script():
    """The numbers in the prose: name -> text that the page must have, from the script or cited."""
    from test_docs import BLOCK, page
    r = shown("20_rates")[0]
    text = page("tutorial_rates")
    prose = " ".join(re.sub(r"```.*?```", "", BLOCK.sub("", text), flags=re.S).split())
    hahn = 1e3 * r["pulses"][1].seconds
    ppm = 1e-6 * 4 / (5.2429**2 * 11.3737 * 1e-24)
    said = {
        "at 2 K": f"has {float(format(r['band'][2.0][3], '.2g')):.0f} 1/s",
        "calculated T1": f"says {r['t1'][0.01][0]:.1f} s", "faster": f"{r['faster']:.1f} times",
        "Z2": f"lies at {r['levels'][0]:.1f} cm^-1", "energy": f"factor {r['energy factor']:.1f}",
        "nuclei": f"alone allow {hahn:.1f} ms",
        # cited
        "measured T1": "T1 = 4.8 s", "measured T2": "T2 = 23.2 ms", "law": "up to 0.52 K",
        "angles": "from about 4 to 15 s", "erbium": "0.7e13 cm^-3", "fitted": "fits 33 ms",
        "their formula": "formula says 31", "nuclei there": "calculates 27.2",
        "at 47 deg": "T2 = {:.0f} and {:.0f} ms".format(*(x[1] for x in r["instantaneous"][:2])),
        "at 32 deg": f"{r['instantaneous'][2][1]:.1f} comes out",
        "erbium at 0.5 K": "gives {:.0f} ms to {:.1f} s at 0.5 K".format(
            1e3 * r["memory"][0.7e13, 0.5, True][1], r["memory"][0.7e13, 0.5, True][2]),
        "a quarter at most": "by a quarter at most" if (
            1 / (1 + 0.0232 / r["memory"][0.7e13, 0.5, True][1]) > 0.74) else "?",
        "1 ppm": "T_M is {:.0f} ms".format(1e3 * r["memory"][ppm, 0.1, False][0]),
        "its range": "({:g} to {:g}) without flip-flops".format(
            *(float(format(1e3 * v, ".2g")) for v in r["memory"][ppm, 0.1, False][1:])),
        "with flips": "and {:.2g} ms ({:.2g} to {:.2g}) with them".format(
            *(1e3 * v for v in r["memory"][ppm, 0.1, True])),
        "10 mK": f"as {r['memory'][0.7e13, 0.01, False][0]:.0e} s",
        "a quarter": "holds a quarter of the recovery",
    }
    missing = {name: words for name, words in said.items() if words not in prose}
    assert not missing, missing
    manual = (Path(__file__).parents[1] / "docs" / "manual.tex").read_text(encoding="utf-8")
    assert "the envelope gives 27.6 and" in manual
