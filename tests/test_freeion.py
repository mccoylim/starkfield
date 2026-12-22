"""Literature sets against published levels, and changes of parametrisation."""
import os
import re
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest

import starkfield
from starkfield import Hamiltonian, Ion, free_ion
from starkfield.freeion import (apply_ratios, crystal_field, from_orthogonal, hole_conjugate,
                                hosts, ions, literature_set, racah_to_slater, slater_to_racah,
                                to_orthogonal)

# Calculated levels (cm^-1) of Carnall et al., J. Chem. Phys. 90, 3443 (1989), 10.1063/1.455853, in
# rising order, transcribed through qlanth data/Carnall.m (MIT): the lowest 60, or all of f^1 and
# f^13; one per Kramers doublet. Eu and Tb stop at the end of 7F (see test_carnall_levels).
CARNALL = {
    "Ce3+": [-3, 152, 284, 2235, 2274, 2586, 2783],
    "Pr3+": [0.2, 71, 95, 138, 183, 221, 333, 444, 463, 2126, 2158, 2191, 2284, 2290, 2295, 2318,
            2399, 2412, 2438, 2540, 4179, 4200, 4283, 4321, 4384, 4467, 4478, 4496, 4508, 4590,
            4693, 4712, 4814, 5145, 5182, 5185, 5270, 5276, 6456, 6490, 6508, 6579, 6600, 6628,
            6740, 6918, 6936, 6950, 6952, 6953, 6983, 7034, 7096, 7152, 9721, 9762, 9860, 9927,
            9958, 9996],
    "Nd3+": [5, 48, 153, 304, 513, 1965, 2027, 2070, 2089, 2193, 2226, 3902, 3970, 4033, 4087, 4115,
            4205, 4267, 5804, 5871, 5999, 6163, 6185, 6313, 6445, 6538, 11596, 11638, 12576, 12595,
            12633, 12680, 12704, 12761, 12847, 12874, 13521, 13591, 13670, 13678, 13690, 13725,
            14840, 14860, 14891, 14925, 14955, 16025, 16043, 16049, 16067, 16093, 16136, 17301,
            17318, 17360, 17492, 17512, 17567, 17607],
    "Pm3+": [0, 135, 189, 233, 266, 294, 332, 437, 474, 1667, 1710, 1717, 1769, 1769, 1810, 1812,
            1821, 1828, 1829, 1845, 3285, 3322, 3326, 3369, 3376, 3389, 3392, 3413, 3413, 3416,
            3439, 3462, 3470, 5042, 5045, 5059, 5060, 5066, 5074, 5078, 5084, 5086, 5090, 5110,
            5114, 5116, 5143, 5149, 6556, 6605, 6621, 6653, 6672, 6746, 6763, 6824, 6827, 6857,
            6959, 6977],
    "Sm3+": [-6, 53, 135, 990, 1027, 1205, 1262, 2193, 2233, 2332, 2408, 2468, 3510, 3553, 3628,
            3667, 3739, 3793, 4947, 4975, 5004, 5042, 5059, 5114, 5170, 6300, 6334, 6417, 6465,
            6472, 6553, 6578, 6605, 6666, 6724, 6738, 7177, 7190, 7239, 8008, 8026, 8059, 8108,
            9173, 9189, 9223, 9243, 9281, 10567, 10583, 10590, 10621, 10633, 10656, 17863, 17960,
            18087, 18933, 18951, 20041],
    "Eu3+": [-13, 318, 372, 412, 943, 974, 1012, 1110, 1118, 1839, 1855, 1866, 1893, 1894, 1919,
            2010, 2593, 2768, 2822, 2896, 2900, 2972, 2987, 3065, 3075, 3787, 3809, 3873, 3931,
            3995, 4005, 4036, 4056, 4061, 4096, 4109, 4934, 4950, 5012, 5039, 5046, 5046, 5124,
            5129, 5130, 5151, 5168, 5176, 5182],
    "Gd3+": [19.6, 19.7, 19.8, 19.9, 32169, 32177, 32194, 32224, 32774, 32780, 32802, 33368, 33386,
            35934, 35945, 35964, 35979, 36277, 36286, 36303, 36311, 36323, 36351, 36351, 36352,
            36354, 36355, 36357, 36360, 36362, 36364, 36554, 36563, 36572, 36585, 36590, 36606,
            36671, 36680, 36683, 36696, 36699, 36707, 36713, 36714, 36715, 36724, 36725, 36729,
            36747, 36753, 36760, 39647, 39681, 39709, 39731, 39747, 40620, 40734, 40737],
    "Tb3+": [-6, 0, 13, 20, 26, 58, 86, 88, 108, 119, 162, 233, 244, 2035, 2043, 2063, 2076, 2082,
            2131, 2133, 2167, 2261, 2263, 2313, 3281, 3293, 3383, 3396, 3397, 3441, 3446, 3506,
            3685, 4331, 4407, 4415, 4425, 4442, 4448, 4473, 5041, 5045, 5161, 5164, 5200, 5522,
            5586, 5632, 5806],
    "Dy3+": [0, 28, 76, 126, 188, 209, 296, 316, 3502, 3568, 3602, 3624, 3639, 3678, 3681, 5875,
            5912, 5918, 5934, 5973, 6024, 7630, 7673, 7728, 7776, 7828, 7832, 7841, 7862, 7927,
            7998, 8065, 8996, 9085, 9091, 9139, 9185, 9238, 9265, 9330, 9435, 10220, 10284, 10346,
            11038, 11099, 11138, 11142, 12466, 12501, 12517, 13288, 13296, 13839, 21058, 21131,
            21147, 21190, 21358, 21996],
    "Ho3+": [-2, 3, 29, 54, 67, 130, 151, 221, 222, 232, 298, 307, 324, 339, 388, 391, 410, 5182,
            5182, 5242, 5243, 5244, 5248, 5250, 5256, 5268, 5276, 5276, 5291, 5293, 5300, 5303,
            8722, 8723, 8732, 8735, 8740, 8754, 8767, 8776, 8778, 8791, 8812, 8817, 8839, 11298,
            11303, 11303, 11314, 11315, 11319, 11333, 11338, 11360, 11369, 11392, 13260, 13285,
            13382, 13388],
    "Er3+": [-22, 27, 92, 176, 193, 289, 375, 420, 6612, 6637, 6686, 6699, 6732, 6771, 6830, 10300,
            10314, 10336, 10351, 10364, 10405, 12392, 12512, 12596, 12681, 12720, 15406, 15443,
            15462, 15488, 15538, 18577, 18610, 19299, 19324, 19344, 19371, 19379, 19430, 20654,
            20697, 20735, 20790, 22380, 22389, 22414, 22692, 22748, 24587, 24698, 24755, 24831,
            24864, 26534, 26559, 26586, 26637, 26640, 26700, 27608],
    "Tm3+": [-4, 66, 76, 131, 197, 198, 254, 273, 339, 346, 386, 399, 420, 5613, 5703, 5820, 5838,
            5857, 5863, 5905, 5924, 5941, 8293, 8331, 8337, 8368, 8415, 8442, 8446, 8464, 8499,
            8562, 8568, 12553, 12578, 12690, 12719, 12770, 12819, 12824, 12863, 12890, 14522, 14537,
            14538, 14556, 14588, 14593, 14627, 15144, 15171, 15193, 15240, 15264, 21041, 21198,
            21319, 21339, 21372, 21382],
    "Yb3+": [26, 78, 178, 382, 10301, 10389, 10571],
}


def levels(ion, params, field):
    h = sum(value * ion.operator(name) for name, value in params.items())
    for name, value in field.items():
        k, q = int(name[1]), int(name[2])
        h = h + value * ion.C(k, q)
        if q:
            h = h + (-1) ** q * value * ion.C(k, -q)
    return np.linalg.eigvalsh(h.toarray())


def errors(name, params, field=None):
    """Our levels minus the published ones, after removal of the median difference (E0)."""
    ion, published = Ion(name), np.array(CARNALL[name], float)
    e = levels(ion, params, field or crystal_field(name))[::2 if ion.n % 2 else 1]
    difference = e[:len(published)] - published
    return difference - np.median(difference)


@pytest.mark.parametrize("name, largest, median", [
    ("Ce3+", 0.6, 0.5), ("Pr3+", 1.0, 0.3), ("Nd3+", 1.3, 0.4), ("Pm3+", 1.0, 0.3),
    ("Sm3+", 5.0, 0.6), ("Dy3+", 5.0, 0.4), ("Ho3+", 1.3, 0.5), ("Er3+", 1.1, 0.4),
    ("Tm3+", 1.3, 0.5),
    *(pytest.param(*x, marks=pytest.mark.slow) for x in (
        ("Eu3+", 2.0, 0.8), ("Gd3+", 5.0, 0.9), ("Tb3+", 2.0, 0.8)))])
def test_carnall_levels(name, largest, median):
    """The printed parameters, rounded to 1 cm^-1 (T^i, P2) or 0.01 (M0), give the printed levels.

    Not explained: the highest multiplet groups listed for Sm and Dy come out 3 to 5 cm^-1 lower
    than printed, single Gd levels differ by up to 4 cm^-1, and 5D4 of Tb (beyond this list) is
    30 cm^-1 higher.
    """
    x = np.abs(errors(name, free_ion(name)))
    assert x.max() < largest and np.median(x) < median


def test_carnall_ytterbium_levels_have_the_field_reversed():
    """The paper copied the field of Tm for Yb; its Yb levels follow only with all signs reversed.

    One hole in f^14 has the energies -(zeta s.l + H_cf) of one electron, which fixes our sign.
    """
    p, field = free_ion("Yb3+"), crystal_field("Yb3+")
    assert np.abs(errors("Yb3+", p)).max() > 50
    assert np.abs(errors("Yb3+", p, {k: -v for k, v in field.items()})).max() < 1.6
    one_electron = levels(Ion("Ce3+"), p, field)
    assert levels(Ion("Yb3+"), p, field) == pytest.approx(np.sort(-one_electron), abs=1e-8)


def test_carnall_ratio_is_the_one_of_the_text():
    """Table I prints M4 = 0.31 M0 and the text (p. 3453) 0.38; the printed levels follow 0.38."""
    assert literature_set("LaF3")["ratios"]["M4/M0"] == 0.38
    for name in ("Nd3+", "Pm3+", "Er3+"):
        p = free_ion(name)
        rms = [np.std(errors(name, {**p, "M4_cw": r * p["M0_cw"]})) for r in (0.31, 0.38, 0.45)]
        assert rms[1] < 0.9 * min(rms[0], rms[2]), name


def test_sign_of_the_dysprosium_b62():
    p, field = free_ion("Dy3+"), crystal_field("Dy3+")
    assert field["B62"] == -590
    assert np.median(np.abs(errors("Dy3+", p, {**field, "B62": 590.0}))) > 10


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


# Cheng et al., J. Rare Earths 34, 1048 (2016), Table 1, as listed in qlanth data/chengLiYF4.m
# (MIT) and compared with the paper: zeta, B20, B40, B44, B60, B64
CHENG = {
    "Ce3+": (630, 354, -1043, -1249, -65, -1069), "Pr3+": (748, 512, -1127, -1239, -85, -1205),
    "Nd3+": (877, 391, -1031, -1271, -28, -1046), "Sm3+": (1168, 370, -757, -941, -67, -895),
    "Eu3+": (1329, 339, -733, -1067, -36, -764), "Tb3+": (1702, 413, -867, -1114, -41, -736),
    "Dy3+": (1895, 360, -737, -943, -35, -700), "Ho3+": (2126, 386, -629, -841, -33, -687),
    "Er3+": (2377, 325, -749, -1014, -19, -635), "Tm3+": (2632, 339, -627, -913, -39, -584),
    "Yb3+": (2916, 446, -560, -843, -23, -512),
}


def test_liyf4_parameters():
    """Signs and values against the source table: the levels cannot check the small ones."""
    assert set(ions("LiYF4")) == set(CHENG)
    for name, row in CHENG.items():
        field = crystal_field(name, "LiYF4")
        assert (free_ion(name, "LiYF4")["zeta"], *field.values()) == row
        assert list(field) == ["B20", "B40", "B44", "B60", "B64"]


def test_liyf4_ratios_and_operators():
    """p. 1049: M2 = 0.56 M0, M4 = 0.38 M0, P4 = 0.75 P2, P6 = 0.5 P2; M^s are the spin-spin and
    spin-other-orbit interactions, so the operators are the full ones, under the plain names."""
    record = literature_set("LiYF4")
    assert record["magnetic_operators"] == "full"
    for name in ions("LiYF4"):
        p, table = free_ion(name, "LiYF4"), record["ions"][name]["free_ion"]
        assert not any("_" in key for key in p)
        if "M0" in table:
            m0, p2 = table["M0"], table["P2"]
            assert [p[k] for k in ("M0", "M2", "M4", "P2", "P4", "P6")] == pytest.approx(
                [m0, 0.56 * m0, 0.38 * m0, p2, 0.75 * p2, 0.5 * p2])
        else:
            assert name in ("Ce3+", "Yb3+") and p == table


def ground_g(name, **change):
    """(g_z, g_x) of the lowest doublet of the LiYF4 set."""
    params = {**free_ion(name, "LiYF4"), **crystal_field(name, "LiYF4"), **change}
    t = Hamiltonian(Ion(name), "D2d").solve(params).g_tensor(0)
    return [t.along([0, 0, 1]), t.along([1, 0, 0])]


@pytest.mark.parametrize("name, printed", [
    ("Ce3+", (2.761, 1.576)), ("Nd3+", (1.550, 2.674)), ("Sm3+", (0.455, 0.739)),
    ("Dy3+", (0.899, 9.168))])
def test_liyf4_printed_g(name, printed):
    """Table 3, "Calc." from the fitted parameters; ours differ by up to 0.004."""
    assert ground_g(name) == pytest.approx(printed, abs=0.004)


def test_liyf4_printed_g_of_er_and_yb():
    """The two that do not follow from the printed integers as closely.

    Er3+: Table 3 prints 8.452, 4.376 and we get 8.446, 4.456. Half a unit in the printed B^k_q
    moves them by up to 0.08 and 0.13 (B44 and B64 the most). The values proposed on p. 1051,
    B64 = -580 and B20 = 344, are printed to give 3.062, 8.037; we get 3.065, 8.148.
    Yb3+: g_z is printed as 1.338; Table 1's B20 = 446 gives 1.076, and 1.338 needs B20 near 325,
    so the paper is not consistent with itself. The trend values of Table 2 give their printed pair.
    """
    assert ground_g("Er3+") == pytest.approx((8.446, 4.456), abs=0.001)
    assert ground_g("Er3+", B64=-580.0, B20=344.0) == pytest.approx((3.065, 8.148), abs=0.001)
    assert ground_g("Yb3+") == pytest.approx((1.076, 3.980), abs=0.001)
    assert ground_g("Yb3+", B20=325.0)[0] == pytest.approx(1.338, abs=0.001)
    trend = dict(B20=328.0, B40=-544.0, B44=-798.0, B60=-23.0, B64=-516.0)
    assert ground_g("Yb3+", **trend) == pytest.approx((1.310, 3.980), abs=0.002)


@pytest.mark.crosscheck
def test_liyf4_set_against_qlanth():
    """All parameters, free-ion ones included, against qlanth's file."""
    folder = os.environ.get("STARKFIELD_QLANTH")
    if not folder:
        pytest.skip("set STARKFIELD_QLANTH to the data folder of qlanth")
    text = (Path(folder) / "chengLiYF4.m").read_text().replace("\\[", "").replace("]", "")
    found = re.findall(r'"(\w\w)"\s*->\s*<\|(.*?)\|>', text, re.S)
    assert len(found) >= len(CHENG)
    for element, body in found:
        theirs = {}
        for key, value in re.findall(r"(\w+)\s*->\s*(-?[\d.]+)", body):
            if re.fullmatch(r"B\d\d", key):
                key = f"B{key[2]}{key[1]}"
            elif len(key) > 2:
                key = key.lower()
            if float(value):
                theirs[key] = float(value)
        entry = literature_set("LiYF4")["ions"][element + "3+"]
        assert {**entry["free_ion"], **entry["crystal_field"]} == theirs, element


def test_liyf4_levels():
    """Measured lowest levels compiled by Cheng et al. (2016), as listed in qlanth (MIT).

    The lowest 8 or 9 measured levels of three ions must agree to 15 cm^-1 rms. That checks
    normalisation and the large parameters only: a reversed B60 (all three ions), B40 (Er) or B20
    (Ho), M4/M0 = 0.31 or 0.38 and the spin-spin part of M^k all stay within that error. The signs
    are checked in test_liyf4_parameters, the ratios in test_liyf4_ratios_and_operators.
    """
    for name, step, measured in (("Er3+", 2, [0, 17, 28, 57, 255, 290, 320, 355]),
                                 ("Nd3+", 2, [0, 136, 179, 244, 524, 1997, 2040, 2042, 2077]),
                                 ("Ho3+", 1, [0, 0, 7, 23, 48, 57, 72, 72, 213])):
        e = levels(Ion(name), free_ion(name, "LiYF4"), crystal_field(name, "LiYF4"))[::step]
        assert np.std(e[:len(measured)] - measured) < 15, name


def test_names_and_operator_choice(caplog):
    assert free_ion("Er+3") == free_ion("er3+") == free_ion("Er3+")
    assert crystal_field("Er+3") == crystal_field("Er3+")
    published = free_ion("Er3+")
    assert not caplog.records
    correct = free_ion("Er3+", operators="correct")
    assert set(correct) >= {"M0", "M2", "M4", "P2", "P4", "P6"}
    assert not any("_" in name for name in correct)
    assert "not fitted" in caplog.text
    assert correct["M0"] == published["M0_cw"]
    caplog.clear()                                  # fitted with the correct operators: the same
    assert free_ion("Er3+", "LiYF4", operators="correct") == free_ion("Er3+", "LiYF4")
    assert not caplog.records
    caplog.clear()
    free_ion("Yb3+", operators="correct")                  # no M^k or P^k: nothing to warn about
    assert not caplog.records
    with pytest.raises(ValueError, match="published"):
        free_ion("Er3+", operators="wrong")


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
    cases = (({"E1": 0, "E2": 0, "E3": 1.0}, 42, 9), ({"E1": 1.0, "E2": 0, "E3": 0}, 0, 0))
    for racah, h_p, h_f in cases:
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
    # every field parameter is odd, the imaginary ones too; M^k and P^k are even
    mixed = {"B20": 1.0, "B44i": 2.0, "B64": -3.0, "B64i": -4.0, "zeta": 5.0, "M0_cw": 6.0,
             "P2": 7.0}
    assert hole_conjugate(mixed) == {"B20": -1, "B44i": -2, "B64": 3, "B64i": 4, "zeta": -5,
                                     "M0_cw": 6, "P2": 7}
    for name in ("B4-4", "S44", "B45", "B40i", "B80", "A20", "b20", "T1"):
        with pytest.raises(ValueError, match=re.escape(name)):
            hole_conjugate({"zeta": 1.0, name: 1.0})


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


@pytest.mark.parametrize("n", [3, 7, 11])
def test_t2_and_t2p_together(n):
    """T2 t2 + T2p t2' stays the same operator (up to E0) when both are given."""
    shell = Ion.shell(3, n).configuration
    weight = np.array([lev.degeneracy for lev in shell.levels])

    def operator(params):
        m = sum(v * shell.scalar(k) for k, v in params.items())
        return m - np.eye(len(m)) * (np.diag(m) @ weight) / weight.sum()

    start = {"T2": 2.0, "T2p": 1.0, "F2": 3.0}
    orthogonal = to_orthogonal(start, n)
    back = from_orthogonal(orthogonal, n)
    assert "T2" not in orthogonal and "T2p" not in back
    assert np.abs(operator(back) - operator(start)).max() < 1e-12
    both = {**orthogonal, "T2p": orthogonal["T2p"] - 2, "T2": 2.0}
    expected = from_orthogonal({k: v for k, v in both.items() if k != "T2"}, n)
    total = operator(expected) + operator({"T2": 2.0})
    assert np.abs(operator(from_orthogonal(both, n)) - total).max() < 1e-12


def test_mixed_parametrisations_are_rejected():
    """F^k next to E'^k has no single meaning; the values must not be dropped silently."""
    with pytest.raises(ValueError, match="F2"):
        from_orthogonal({"F2": 1.0, "E1p": 2.0}, 3)
    with pytest.raises(ValueError, match="alphap"):
        to_orthogonal({"F2": 1.0, "alphap": 2.0}, 3)


def test_public_names():
    """Everything the package advertises can be imported, and so can the command line, if any."""
    for name in starkfield.__all__:
        assert getattr(starkfield, name) is not None, name
    path = Path(__file__).parents[1] / "pyproject.toml"
    if path.exists():
        text = path.read_text(encoding="utf-8")
        for module, function in re.findall(r'^starkfield = "([\w.]+):(\w+)"', text, re.M):
            assert callable(getattr(import_module(module), function))


@pytest.mark.crosscheck
@pytest.mark.parametrize("n", range(2, 13))
def test_laf3_set_against_dieke(n):
    with np.errstate():                                   # dieke sets np.seterr(all="raise")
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
    # dieke keeps M4 = 0.31 M0 of the paper's Table I; we follow its text and printed levels
    assert theirs.pop("M4") == pytest.approx(0.31 * theirs["M0"])
    assert ours.pop("M4") == pytest.approx(0.38 * ours["M0"])
    assert ours == pytest.approx(theirs)
