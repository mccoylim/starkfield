"""The files in examples/literature: format, level counts, symmetry, published numbers."""
import json
import re
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
from scipy import constants as sc

from starkfield import Hamiltonian, Ion, PointGroup
from starkfield._rotations import rotation_matrix
from starkfield.constants import K_B
from starkfield.field import convert
from starkfield.freeion import crystal_field, free_ion, racah_to_slater
from starkfield.hyperfine import SpinSystem
from starkfield.magnetism import g_tensor, zeeman_operators
from starkfield.optical import Transitions, dipole_operator, einstein_a, oscillator_strength

FOLDER = Path(__file__).resolve().parents[1] / "examples" / "literature"
FILES = sorted(FOLDER.glob("*.json"))
REQUIRED = {"title", "ion", "host", "site_symmetry", "symmetry_used", "citation", "doi", "table",
            "units", "levels", "parameters", "free_ion", "g_values", "hyperfine",
            "published_fit", "transcribed_from", "checked", "notes"}
# "4I15/2", "2H(2)11/2", "7F0"; other keys of "levels" are not J multiplets
MULTIPLET = re.compile(r"^\d[SPDFGHIKLMNOQ](?:\(\d\))?(\d+)(/2)?$")


def load(name: str) -> dict:
    return json.loads((FOLDER / f"{name}.json").read_text(encoding="utf-8"))


def j_of(label: str) -> float | None:
    match = MULTIPLET.match(label)
    return None if match is None else int(match[1]) / (2 if match[2] else 1)


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_format(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    assert REQUIRED <= set(data), sorted(REQUIRED - set(data))
    assert re.match(r"^10\.\d{4,9}/\S+$", data["doi"])
    assert data["table"].strip() and data["citation"].strip() and data["checked"].strip()
    assert data["transcribed_from"].startswith(("paper", "secondary:"))
    assert re.match(r"^[a-z0-9]+_[a-z0-9]+_[a-z]+\d{4}$", path.stem)
    for rows in data["levels"].values():
        for energy, sigma, irrep in rows:
            assert energy is None or isinstance(energy, (int, float))
            assert sigma is None or sigma >= 0
            assert irrep is None or isinstance(irrep, str)


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_level_counts_and_allowed_parameters(path):
    """A multiplet lists as many rows as the true site symmetry splits it into."""
    data = json.loads(path.read_text(encoding="utf-8"))
    group = PointGroup(data["symmetry_used"])
    for label, rows in data["levels"].items():
        j = j_of(label)
        if j is not None:
            assert len(rows) == group.stark_count(j), label
    parameters = data["parameters"]
    values = (parameters.get("values") if parameters.get("convention") == "starkfield"
              else parameters.get("starkfield"))          # papers with another convention
    if values:
        allowed = set(group.allowed_parameters())
        assert set(values) <= allowed, set(values) - allowed


@lru_cache(maxsize=None)
def ion(name: str) -> Ion:
    return Ion(name)


def splitting_deviations(data, scheme) -> dict[str, np.ndarray]:
    """Ours - published calculated, per multiplet, after removing each multiplet's mean.

    Used where the authors let the multiplet centres float.
    """
    out = {}
    labels = data.get("starkfield_labels", {})
    for name, published in data["published_calculated"].items():
        ours = scheme.multiplet(labels.get(name, name)).energies
        assert len(ours) == len(published), name
        keep = [i for i, x in enumerate(published) if x is not None]
        ours, theirs = ours[keep], np.array([published[i] for i in keep], float)
        out[name] = (ours - ours.mean()) - (theirs - theirs.mean())
    return out


# ------------------------------------------------------------------ Er3+:YVO4, Capobianco 1997
def test_capobianco_calculated_levels():
    """Printed B^k_q and free-ion set give the printed calculated splittings.

    Tolerance 2 cm^-1: the levels are printed as integers and the authors moved each multiplet to
    a fitted centre (up to 200 cm^-1 from the free-ion one), which changes the J-mixing
    denominators slightly. 2H9/2 and 2K15/2 have close J-mixing neighbours (2G, 4G9/2): 5 cm^-1.
    """
    data = load("er_yvo4_capobianco1997")
    scheme = Hamiltonian(ion("Er3+"), "D2d").solve(
        (racah_to_slater(data["free_ion"]["values"]), data["parameters"]["values"]))
    for name, deviation in splitting_deviations(data, scheme).items():
        limit = 5.0 if name in ("2H9/2", "2K15/2") else 2.0
        assert np.abs(deviation).max() < limit, (name, deviation)


def test_capobianco_printed_residuals():
    """Sec. 4.2 quotes rms 6.71 cm^-1; the printed table itself gives 6.75 over its 58 levels."""
    data = load("er_yvo4_capobianco1997")
    difference = [calc - row[0]
                  for name, rows in data["levels"].items()
                  for row, calc in zip(rows, data["published_calculated"][name])
                  if row[0] is not None]
    assert len(difference) == 58
    assert np.sqrt(np.mean(np.square(difference))) == pytest.approx(6.75, abs=0.01)


# ------------------------------------------------------------------ Yb3+ garnets, Buchanan 1967
@pytest.mark.parametrize("host", ["ygg", "ybgg", "yag", "ybag"])
def test_buchanan_levels_follow_from_the_lines(host):
    """Table I: B, C end on the upper 2F5/2 levels; D, E, F start at its lowest one, A."""
    data = load(f"yb_{host}_buchanan1967")
    lines = data["transition_lines"]
    a = lines["A"]
    expected = [0, a - lines["D"], a - lines["E"] if "E" in lines else None, a - lines["F"],
                a, lines["B"], lines["C"]]
    assert [row[0] for row in data["levels"]["2F7/2"] + data["levels"]["2F5/2"]] == expected


# ------------------------------------------------------------------ Tm2+:CaF2, Kiss 1962
CUBIC = {"E1/2": "E1/2u", "E5/2": "E5/2u", "G": "F3/2u"}       # Kiss's irreps -> ours (4f13)


def kiss_formulas(data, name) -> dict[str, float]:
    """Fig. 2: level = a lambda + b mu from the centre of the multiplet."""
    p = data["parameters"]["values"]
    return {irrep: float(Fraction(a)) * p["lambda"] + float(Fraction(b)) * p["mu"]
            for irrep, (a, b) in data["published_formulas"][name].items()}


def test_kiss_two_parameters_reproduce_the_two_splittings():
    """Within the rounding of lambda (0.05 x 22) and mu (0.005 x 168)."""
    data = load("tm_caf2_kiss1962")
    lower, upper = kiss_formulas(data, "2F7/2"), kiss_formulas(data, "2F5/2")
    lines = list(data["transition_lines"].values())
    assert upper["G"] - upper["E5/2"] == pytest.approx(lines[2] - lines[0], abs=1.1)
    assert lower["G"] - lower["E5/2"] == pytest.approx(lines[0] - lines[1], abs=1.9)
    assert lower["G"] - lower["E1/2"] == pytest.approx(9, abs=0.5)
    observed = [row[0] for row in data["levels"]["2F7/2"]]
    assert observed[2] == pytest.approx(lines[0] - lines[1])


@pytest.mark.parametrize("name", ["2F7/2", "2F5/2"])
def test_kiss_formulas_are_our_hamiltonian_without_j_mixing(name):
    data = load("tm_caf2_kiss1962")
    single = Ion("Tm2+", basis="multiplet", multiplet=name)
    scheme = Hamiltonian(single, "Oh").solve(data["parameters"]["starkfield"])
    ours = dict(zip(scheme.irreps, scheme.energies))
    for irrep, energy in kiss_formulas(data, name).items():
        assert ours[CUBIC[irrep]] == pytest.approx(energy, abs=1e-6)


def test_kiss_j_mixing_moves_the_unobserved_level_above_g():
    """The note of the data file: the same three lines, fitted in the full 4f13 basis."""
    lines = list(load("tm_caf2_kiss1962")["transition_lines"].values())
    scheme = Hamiltonian(ion("Tm2+"), "Oh").solve({"zeta": 2513.44, "B40": -1510.72,
                                                   "B60": 435.65})
    assert list(scheme.irreps) == ["E5/2u", "F3/2u", "E1/2u", "E5/2u", "F3/2u"]
    e = scheme.relative
    assert [e[3], e[3] - e[1], e[4]] == pytest.approx(lines, abs=0.05)
    assert e[2] == pytest.approx(608.6, abs=0.1)


# ------------------------------------------------------------------ Er3+:LiYF4, Kulpa 1975
def test_kulpa_irreps_and_levels_against_the_2016_parameter_set():
    """An independent route: the LiYF4 set of Cheng et al. (2016) was not fitted to this table.

    Every printed irrep must come out (G5,6 -> E1/2, G7,8 -> E3/2), which tests the assignment of
    the rows. The energies follow within 25 cm^-1 only (Z3: 6.9 against 28.97), a coarse guard
    against misread digits.
    """
    data = load("er_liyf4_kulpa1975")
    scheme = Hamiltonian(ion("Er3+"), "S4").solve(
        (free_ion("Er3+", "LiYF4"), crystal_field("Er3+", "LiYF4")))
    ours = {"G5,6": "1E1/2+2E1/2", "G7,8": "1E3/2+2E3/2"}
    for name, rows in data["levels"].items():
        m = scheme.multiplet(name)
        energies = m.energies - scheme.energies[0]
        for k, (energy, _, irrep) in enumerate(rows):
            if energy is not None:
                assert scheme.irreps[m.indices[k]] == ours[irrep], (name, k)
                if name in ("4I15/2", "4I13/2"):
                    assert energies[k] == pytest.approx(energy, abs=25), (name, k)


def test_kulpa_g_sum_rule():
    """p. 1321: the measured g_par of the three G7,8 levels of 4I13/2 add to 3.16 +- 0.23."""
    data = load("er_liyf4_kulpa1975")
    rows = data["levels"]["4I13/2"]
    g = [e["g_par"] for e in data["g_values"]
         if e["multiplet"] == "4I13/2" and rows[e["level"]][2] == "G7,8"]
    assert len(g) == 3 and sum(g) == pytest.approx(3.16, abs=0.005)


# ------------------------------------------------------- Nd3+, Er3+ in CaWO4, Gualtieri 1971
@lru_cache(maxsize=None)
def free_ion_states(name: str):
    return Hamiltonian(ion(name), "S4").solve(free_ion(name))


def intermediate(name: str, multiplet: str) -> np.ndarray:
    """Free-ion states of one multiplet (LaF3 set): intermediate coupling without J mixing."""
    scheme = free_ion_states(name)
    return np.hstack([scheme.states_of(i) for i in scheme.multiplet(multiplet).indices])


def centred(energies) -> np.ndarray:
    energies = np.sort(np.asarray(energies, float))
    return energies - energies.mean()


def cawo4_deviation(name, params, multiplet, printed, coupling="intermediate") -> np.ndarray:
    if coupling == "LS":
        single = Ion(name, basis="multiplet", multiplet=multiplet)
        ours = Hamiltonian(single, "S4").solve(params).energies
    else:
        u = intermediate(name, multiplet)
        h = Hamiltonian(ion(name), "S4").matrix(params, csr=True)
        ours = np.linalg.eigvalsh(u.conj().T @ (h @ u))[::2]       # Kramers pairs
    return centred(ours) - centred(printed)


@pytest.mark.parametrize("key, coupling, limit",
                         [("A", "LS", 1.5), ("B", "intermediate", 0.5),
                          ("C", "intermediate", 0.5)])
def test_gualtieri_nd_calculated_levels(key, coupling, limit):
    """Printed with one decimal and integer parameters: rounding gives about 0.5 cm^-1.

    B and C follow in intermediate coupling without J mixing; A in pure Russell-Saunders coupling,
    where the small difference of the reduced elements between the two shows: 1.5 cm^-1.
    """
    data = load("nd_cawo4_gualtieri1971")
    for multiplet, row in data["table_II"].items():
        if f"set_{key}" in row:
            d = cawo4_deviation("Nd3+", data["parameter_sets"][key]["values"], multiplet,
                                row[f"set_{key}"], coupling)
            assert np.abs(d).max() < limit, (multiplet, d)


@pytest.mark.parametrize("key", ["B", "C"])
def test_gualtieri_nd_ground_g_values(key):
    """Table III, to 1 per cent: the doublet inside the intermediate-coupled 4I9/2."""
    data = load("nd_cawo4_gualtieri1971")
    printed = data["parameter_sets"][key]
    u = intermediate("Nd3+", "4I9/2")
    h = Hamiltonian(ion("Nd3+"), "S4").matrix(printed["values"], csr=True)
    pair = u @ np.linalg.eigh(u.conj().T @ (h @ u))[1][:, :2]
    g = g_tensor([pair.conj().T @ (op @ pair) for op in zeeman_operators(ion("Nd3+"), 1.0)],
                 kramers=True)
    assert np.sqrt(g.G[2, 2]) == pytest.approx(printed["g_par"], rel=0.01)
    assert np.sqrt(g.G[0, 0]) == pytest.approx(printed["g_perp"], rel=0.01)


@pytest.mark.parametrize("multiplet, limit", [
    ("4F3/2", 3.0), ("4F5/2", 1.5), ("4F7/2", 5.0),
    pytest.param("4F9/2", 5.0, marks=pytest.mark.xfail(
        strict=True, reason="finding: 13.7 cm^-1; the authors' wavefunctions are not given")),
])
def test_gualtieri_er_calculated_levels(multiplet, limit):
    """The authors' free-ion wavefunctions are not printed, ours are of the LaF3 set: a few
    cm^-1 (4F3/2 is pure B20, so its 2.5 cm^-1 is the 7 per cent difference of one matrix
    element)."""
    data = load("er_cawo4_gualtieri1971")
    d = cawo4_deviation("Er3+", data["parameters"]["values"], multiplet,
                        data["published_calculated"][multiplet])
    assert np.abs(d).max() < limit, d


@pytest.mark.parametrize("name, table", [("nd_cawo4_gualtieri1971", "table_II"),
                                         ("er_cawo4_gualtieri1971", "table_IV")])
def test_gualtieri_relative_energies_match_the_wavenumbers(name, table):
    """Each printed column of observed values is the Table I wavenumbers minus one centre."""
    data = load(name)
    for multiplet, row in data[table].items():
        observed = np.array([r[0] for r in data["levels"][multiplet] if r[0] is not None])
        for column in ("exp1", "exp2", "exp"):
            if column in row:
                relative = np.array([x for x in row[column] if x is not None])
                off = np.abs(observed[:, None] - (relative + observed.max() - relative.max()))
                # printed misprints or roundings named in the notes are at most 4 cm^-1
                assert off.min(axis=0).max() < 4.5, (multiplet, column, off.min(axis=0))


# ------------------------------------------------------------------ Ho3+:LiYF4, Matmon 2016
IRREPS_S4 = {"G1": "A", "G2": "B", "G34": "1E+2E"}


@lru_cache(maxsize=None)
def matmon_scheme():
    """Table I (Stevens, meV, on 5I8) taken into the full basis with the LaF3 free ion."""
    data = load("ho_liyf4_matmon2016")
    cf = convert(data["parameters"]["values"], "stevens", "starkfield",
                 ion=Ion("Ho3+", basis="multiplet"), unit_from="meV")
    return Hamiltonian(ion("Ho3+"), "S4").solve((free_ion("Ho3+"), cf))


@pytest.mark.parametrize("multiplet, tolerance", [("5I8", 3), ("5I7", 15), ("5I6", 15),
                                                  ("5I5", 15), ("5F5", 15)])
def test_matmon_levels_and_symmetries(multiplet, tolerance):
    """The parameters are those of LiHoF4, fitted in 5I8 only: 3 cm^-1 there, 15 above.

    Levels are counted from the lowest of the multiplet. Near-degenerate pairs may swap, so each
    observed level needs a calculated level of its symmetry, not of its rank.
    """
    data = load("ho_liyf4_matmon2016")
    rows = data["levels"][multiplet]
    m = matmon_scheme().multiplet(multiplet)
    ours = m.energies - m.energies[0]
    irreps = [matmon_scheme().irreps[i] for i in m.indices]
    observed = [(e, IRREPS_S4[g]) for e, _, g in rows if e is not None]
    for energy, irrep in observed:
        same = [x for x, name in zip(ours, irreps) if name == irrep]
        assert min(abs(x - (energy - observed[0][0])) for x in same) < tolerance, (energy, irrep)


def test_matmon_ground_multiplet_order_and_hyperfine():
    """A_8 <J_z> is the spacing of the hyperfine lines; A_8/k_B = 38.63 mK.

    Ground doublet: 0.146 cm^-1 measured. The paper's own calculated column is 11 per cent lower
    (see the notes of the file).
    """
    data = load("ho_liyf4_matmon2016")
    scheme = matmon_scheme()
    rows = data["levels"]["5I8"]
    assert [scheme.irreps[i] for i in range(6)] == [IRREPS_S4[g] for _, _, g in rows[:6]]
    a8 = data["hyperfine"]["A8_over_kB_mK"] * 1e-3 * K_B
    splitting = {}
    for index, measured, calculated in data["hyperfine"]["average_splitting_cm-1"]["5I8"]:
        states = scheme.states_of(index)
        jz = states.conj().T @ (scheme.ion.operator("Jz") @ states)
        splitting[index] = a8 * np.linalg.eigvalsh(jz)[-1], measured, calculated
    ours, measured, _ = splitting[0]
    assert ours == pytest.approx(abs(measured), rel=0.03)
    for ours, _, calculated in splitting.values():
        assert abs(calculated) / ours == pytest.approx(0.885, abs=0.02)


def test_matmon_state_energies_follow_from_the_lines():
    """Line from 8.n plus the energy of 8.n is the level, to the width of the hyperfine octet."""
    data = load("ho_liyf4_matmon2016")
    ground = {f"8.{n + 1}": row[0] for n, row in enumerate(data["levels"]["5I8"])}
    for multiplet, n in (("5I7", "7"), ("5I6", "6"), ("5I5", "5"), ("5F5", "F5")):
        for line in data["transitions"][multiplet]:
            upper, initial, frequency = line[:3]
            if "-" in upper or (upper, frequency) == ("7.3", 5156.43):    # see the notes
                continue
            level = data["levels"][multiplet][int(upper.split(".")[1]) - 1][0]
            assert frequency + ground[initial] == pytest.approx(level, abs=0.35), line


# ------------------------------------------------------------------ 171Yb3+:Y2SiO5, Tiranov 2018
def zxz(principal, angles_deg):
    """R diag(principal) R^T with R = Rz(alpha) Rx(beta) Rz(gamma), the paper's eqs. A1-A4."""
    z, x = (0, 0, 1), (1, 0, 0)
    a, b, c = np.radians(angles_deg)
    r = rotation_matrix(z, a) @ rotation_matrix(x, b) @ rotation_matrix(z, c)
    return r @ np.diag(principal) @ r.T


SITE_STATES = [(site, state) for site in ("I", "II") for state in ("ground", "excited")]
# half a unit of the last digit of the principal values and angles, plus that of the matrix
EULER_TOL = {("A", "ground"): 0.002, ("A", "excited"): 0.007,
             ("g", "ground"): 0.015, ("g", "excited"): 0.06}
EULER_FINDINGS = {("g", "I", "ground"): "beta_g is printed as 88.7; the matrix needs 91.3",
                  ("A", "I", "excited"): "Table I principal values differ from the matrix"}


def tiranov(site, state):
    data = load("yb_y2sio5_tiranov2018")
    return data, data["hyperfine"]["sites"][site][state], data["g_values"][f"site {site}"][state]


@pytest.mark.parametrize("name,site,state", [
    pytest.param(name, site, state, marks=(
        [pytest.mark.xfail(strict=True, reason=EULER_FINDINGS[name, site, state])]
        if (name, site, state) in EULER_FINDINGS else []))
    for name in ("A", "g") for site, state in SITE_STATES])
def test_tiranov_euler_angles_give_the_printed_matrices(name, site, state):
    _, a, g = tiranov(site, state)
    if name == "A":
        rebuilt, printed = zxz(a["A_principal"], a["A_euler_deg"]), a["A_matrix"]
    else:
        rebuilt, printed = zxz(g["principal_abs"], g["euler_deg"]), g["matrix"]
    np.testing.assert_allclose(rebuilt, printed, atol=EULER_TOL[name, state])


def test_tiranov_beta_g_with_the_supplement_matches():
    """The one angle changed: beta -> 180 - beta."""
    _, _, g = tiranov("I", "ground")
    alpha, beta, gamma = g["euler_deg"]
    np.testing.assert_allclose(zxz(g["principal_abs"], [alpha, 180 - beta, gamma]), g["matrix"],
                               atol=EULER_TOL["g", "ground"])


def tiranov_levels(site, state):
    data, a, g = tiranov(site, state)
    system = SpinSystem.from_tensors(g=g["matrix"], A=a["A_matrix"], I=0.5,
                                     g_n=data["hyperfine"]["g_n"])
    return data, a, system.levels()


@pytest.mark.parametrize("site,state", [
    pytest.param("I", "ground", marks=pytest.mark.xfail(
        strict=True, reason="0.820 GHz from the printed matrix against 0.823 in Fig. 1")),
    *SITE_STATES[1:]])
def test_tiranov_zero_field_splittings(site, state):
    """The printed A matrices give the level diagrams of Fig. 1.

    Half a unit of the last digit in Fig. 1 (1 MHz ground, 10 MHz excited) plus the 1 MHz rounding
    of the matrix elements.
    """
    _, a, levels = tiranov_levels(site, state)
    tol = 0.0015 if state == "ground" else 0.0065
    np.testing.assert_allclose(np.diff(levels), a["zero_field_splittings"], atol=tol)


@pytest.mark.parametrize("site", [
    pytest.param("I", marks=pytest.mark.xfail(strict=True,
                 reason="2869 and 3208 MHz lines: the printed tensor is 3.4 MHz low")),
    "II"])
def test_tiranov_odmr_lines(site):
    """Each measured zero-field line is a level difference, to the linewidth (about 1 MHz)."""
    data, _, levels = tiranov_levels(site, "ground")
    differences = 1000 * np.subtract.outer(levels, levels).ravel()
    for line in data["hyperfine"]["odmr_lines_MHz"][site]:
        assert np.abs(differences - line).min() < 1.5, line


# ----------------------------------------------------- Ln(oda)3 intensity parameters, Burdick 2003
LNODA = ["Nd", "Sm", "Eu", "Dy", "Ho", "Er"]
PI_NAMES = ["B4_3pi", "B6_3pi", "B6_6pi"]


def coefficient(component, lam, q) -> float:
    """Im of the coefficient of U^lambda_q in a Cartesian component of D_eff (f^1 unit tensors)."""
    u = ion("Ce3+").U(lam, q).toarray()
    value = np.vdot(u, component) / np.vdot(u, u)
    assert abs(value.real) < 1e-9
    return value.imag


def vector_parameters(A) -> dict[str, float]:
    """B^lambda_l of D_x (sigma) and D_z (pi) from the package's dipole operator."""
    x, _, z = dipole_operator(ion("Ce3+"), A, group="D3")
    out = {name: coefficient(z, int(name[1]), int(name[3])) for name in PI_NAMES}
    data = load("ln_lnoda_burdick2003")["intensity_parameters"]
    for name in data["sigma_intensities_and_rotatory"]["Nd"]["values"]:
        out[name] = coefficient(x, int(name[1]), int(name[3]))
    return out


@pytest.mark.parametrize("metal", LNODA)
@pytest.mark.parametrize("sign", [1, -1], ids=["set1", "set2"])
def test_burdick_table7_gives_tables_4_and_6(metal, sign):
    """A^lambda_tp of Table 7 -> D_eff -> the fitted x and z parameters.

    Both tables are printed as integers, hence 1.0. Set 2 reverses the pi parameters.
    """
    data = load("ln_lnoda_burdick2003")["intensity_parameters"]
    ours = vector_parameters(data["A_tp"][metal]["set1" if sign > 0 else "set2"])
    printed = {k: sign * v[0] for k, v in data["pi"][metal]["values"].items()}
    printed |= {k: v[0] for k, v in data["sigma_intensities_and_rotatory"][metal]["values"].items()}
    if metal == "Sm":                          # test_burdick_sm_pi_rank6
        del printed["B6_3pi"], printed["B6_6pi"]
    assert set(printed) <= set(ours)
    for name, value in printed.items():
        assert ours[name] == pytest.approx(value, abs=1.0), name


@pytest.mark.xfail(strict=True, reason="Table 4 prints 277 and -64; Table 7 implies 220 and -58")
def test_burdick_sm_pi_rank6():
    data = load("ln_lnoda_burdick2003")["intensity_parameters"]
    ours = vector_parameters(data["A_tp"]["Sm"]["set1"])
    for name in ("B6_3pi", "B6_6pi"):
        assert ours[name] == pytest.approx(data["pi"]["Sm"]["values"][name][0], abs=1.0), name


def test_burdick_interpolations_use_the_table7_sm_values():
    """The paper's linear trends (Dy, printed; Er, quoted in the text) over Nd, Sm, Eu and Ho.

    They come out with Sm B6 from Table 7, not with the Table 4 values.
    """
    data = load("ln_lnoda_burdick2003")["intensity_parameters"]
    sm = vector_parameters(data["A_tp"]["Sm"]["set1"])
    z = {"Nd": 60, "Sm": 62, "Eu": 63, "Ho": 67}
    for name, er in zip(PI_NAMES, (260, 292, 163)):
        values = [data["pi"][m]["values"][name][0] for m in z]
        if name != "B4_3pi":
            values[1] = sm[name]
        line = np.polyfit(list(z.values()), values, 1)
        assert np.polyval(line, 66) == pytest.approx(data["pi"]["Dy"]["values"][name][0], abs=1.0)
        assert np.polyval(line, 68) == pytest.approx(er, abs=1.0)


def test_burdick_best_minima_are_the_nd_columns():
    """The first row of Tables 1-3 is the NdODA column of Tables 4-6; rows ascend in std dev."""
    data = load("ln_lnoda_burdick2003")["intensity_parameters"]
    for table, column, rows in (("table_1_pi", "pi", 4), ("table_2_sigma", "sigma_intensities", 15),
                                ("table_3_sigma_rotatory", "sigma_intensities_and_rotatory", 4)):
        minima = data["Nd_local_minima"][table]
        std = [m["std_dev"][0] for m in minima]
        assert len(minima) == rows and std == sorted(std)
        assert std[0] == data[column]["Nd"]["std_dev"]
        best = {k: v[0] for k, v in data[column]["Nd"]["values"].items()}
        assert {k: v[0] for k, v in minima[0]["values"].items()} == best


# ------------------------------------------------------------------ 171Yb3+:YVO4, Kindem 2018
def kindem(state):
    data = load("yb_yvo4_kindem2018")
    par, perp = (np.ravel(data["hyperfine"]["A_GHz"][state][k])[0] for k in ("par", "perp"))
    g = data["g_values"][state]                      # not printed for the ground state
    g = np.zeros((3, 3)) if g is None else np.diag([g["perp"][0], g["perp"][0], g["par"][0]])
    return data, SpinSystem.from_tensors(g=g, A=np.diag([perp, perp, par]), I=0.5,
                                         g_n=data["hyperfine"]["g_n"])


@pytest.mark.parametrize("state", ["ground", "excited"])
def test_kindem_zero_field_levels(state):
    """A tensors -> one doublet and two singlets with the Fig. 1(b) splittings (to 1 MHz).

    Excited state: A is printed to 10 MHz, the splittings to 1 MHz; they agree to 1 MHz.
    """
    data, system = kindem(state)
    levels = system.levels()
    gaps = np.diff(levels)
    doublet = 0 if state == "ground" else 2
    assert gaps[doublet] == pytest.approx(0, abs=1e-9)
    np.testing.assert_allclose(np.delete(gaps, doublet),
                               data["hyperfine"]["zero_field_splittings_GHz"][state], atol=1.5e-3)


def test_kindem_excited_electron_splitting_rate():
    """g_par mu_B is the 35 GHz/T of Fig. 1(c): electron flip at high field along c."""
    data, system = kindem("excited")
    lower, upper = system.levels((0, 0, 10.0)), system.levels((0, 0, 11.0))
    rate = (upper[2:].mean() - upper[:2].mean()) - (lower[2:].mean() - lower[:2].mean())
    assert rate == pytest.approx(data["hyperfine"]["electron_splitting_rate_GHz_per_T"]["excited"],
                                 abs=0.5)


def test_kindem_oscillator_strengths_and_rates():
    """Table I: f from the absorption areas (eq. 10), and 1/tau from f (eq. 11).

    Eq. 10 divides the local-field factor out of f, so f gives the dipole strength at n = 1
    (summed over polarizations, per lower state) and einstein_a puts the medium back.
    """
    data = load("yb_yvo4_kindem2018")["optical"]
    h_over_k = 1e9 * sc.h / sc.k / data["temperature_K"]
    ground = {"1,2": (0.0, 2), "3": (2.073, 1), "4": (2.748, 1)}          # GHz, degeneracy
    partition = sum(g * np.exp(-e * h_over_k) for e, g in ground.values())
    upper_degeneracy = {"1": 1, "2": 1, "3,4": 2}
    nu = 1e7 / data["wavelength_nm"]
    for name, lower, upper, pol, area, f_1e6, rate in data["table_I"]:
        n = data["refractive_index"][pol]
        energy, g_lower = ground[lower]
        density = data["number_density_cm-3"] * 1e6 * g_lower * np.exp(-energy * h_over_k)
        density /= partition
        polarizations = 1 if pol == "pi" else 2            # E || c once, E || a twice
        f = (4 * sc.epsilon_0 * sc.m_e * sc.c / sc.e**2 / density
             * polarizations * 9 * n / (n**2 + 2) ** 2 * area * 1e9 * 100)
        assert 1e6 * f == pytest.approx(f_1e6, rel=0.04), name
        strength = f_1e6 * 1e-6 * g_lower / (3 * oscillator_strength(nu, 1.0)[0])
        a = einstein_a(nu, strength, g_upper=upper_degeneracy[upper], n=n)[0]
        assert a / 1000 == pytest.approx(rate, abs=0.07), name


# ------------------------------------------------------------------ Er3+ C3v(O2-):CaF2, Moull 2024
@lru_cache(maxsize=1)
def moull():
    """(data, level scheme) from Table 3, with the operator tables of Carnall et al. (_cw)."""
    data = load("er_caf2_moull2024")
    free = dict(data["free_ion"]["values"])
    del free["E_avg"]                                     # only levels relative to Z1 are compared
    m0, p2 = free.pop("M0"), free.pop("P2")
    ratio = data["free_ion"]["ratios"]
    free |= {"M0_cw": m0, "M2_cw": m0 * ratio["M2/M0"], "M4_cw": m0 * ratio["M4/M0"],
             "P2_cw": p2, "P4_cw": p2 * ratio["P4/P2"], "P6_cw": p2 * ratio["P6/P2"]}
    params = {**free, **data["parameters"]["values"]}
    return data, Hamiltonian(ion("Er3+"), PointGroup("C3v")).solve(params)


def moull_multiplet(label):
    data, scheme = moull()
    return scheme.multiplet(data["starkfield_labels"].get(label, label))


def test_moull_splittings_and_irreps():
    """Splittings to 1.0 cm^-1: printed to 0.1, from parameters rounded to 1 cm^-1."""
    data, scheme = moull()
    for label, rows in data["levels"].items():
        ours = moull_multiplet(label)
        assert [scheme.irreps[i] for i in ours.indices] == [r[2] for r in rows], label
        theirs = np.array(data["published_calculated"][label])
        np.testing.assert_allclose(ours.energies - ours.energies.mean(), theirs - theirs.mean(),
                                   atol=1.0, err_msg=label)


@pytest.mark.xfail(strict=True, reason="multiplet centres differ by 5 to 18 cm^-1")
def test_moull_multiplet_centres():
    data, scheme = moull()
    z1 = data["published_calculated"]["4I15/2"][0]
    for label, theirs in data["published_calculated"].items():
        ours = moull_multiplet(label).energies - scheme.energies[0]
        assert ours.mean() == pytest.approx(np.mean(theirs) - z1, abs=1.0), label


def test_moull_centre_offsets_as_documented():
    """The size of that finding, with both sets of magnetic operators (docs/literature.md, 6)."""
    data, cw = moull()
    free = {k: v for k, v in data["free_ion"]["values"].items() if k != "E_avg"}
    m0, p2, ratio = free.pop("M0"), free.pop("P2"), data["free_ion"]["ratios"]
    free |= {"M0": m0, "M2": m0 * ratio["M2/M0"], "M4": m0 * ratio["M4/M0"],
             "P2": p2, "P4": p2 * ratio["P4/P2"], "P6": p2 * ratio["P6/P2"]}
    corrected = Hamiltonian(ion("Er3+"), PointGroup("C3v")).solve(
        {**free, **data["parameters"]["values"]})
    z1 = data["published_calculated"]["4I15/2"][0]
    for scheme, low, high, split in ((cw, -17.5, -4.9, 0.65), (corrected, -49.2, -13.2, 2.2)):
        offsets, worst = [], 0.0
        for label, theirs in data["published_calculated"].items():
            multiplet = scheme.multiplet(data["starkfield_labels"].get(label, label))
            ours, theirs = multiplet.energies - scheme.energies[0], np.array(theirs) - z1
            offsets.append(ours.mean() - theirs.mean())
            worst = max(worst, np.abs(ours - theirs - offsets[-1]).max())
        assert (min(offsets[1:]), max(offsets[1:])) == pytest.approx((low, high), abs=0.06)
        assert worst == pytest.approx(split, abs=0.06)


def test_moull_g_values():
    """All 15 doublets to the printed 0.01, with the two columns of Table 4 exchanged.

    As printed, "g_par" vanishes for the g5,6 doublets; symmetry says g_perp does.
    """
    data, scheme = moull()
    levels = [*moull_multiplet("4I15/2").indices, *moull_multiplet("4I13/2").indices]
    names = [f"Z{n}" for n in range(1, 9)] + [f"Y{n}" for n in range(1, 8)]
    for i, name in zip(levels, names):
        g = np.sqrt(np.diag(scheme.g_tensor(i).G))        # x, y, z with z the C3 axis
        printed_par, printed_perp = data["g_values"]["calculated_par_perp"][name]
        np.testing.assert_allclose(g, [printed_par, printed_par, printed_perp], atol=0.015,
                                   err_msg=name)
        if scheme.irreps[i] != "E1/2":
            assert g[0] == pytest.approx(0, abs=1e-6) and printed_par == 0


def moull_transitions():
    data, scheme = moull()
    A = {name: value * 1e-12 for name, value in data["intensity"]["A_tp"].items()}
    return data, scheme, Transitions(scheme, A=A, group="C3v")


def test_moull_einstein_a_and_lifetime():
    """A(Y1 -> Z) to 2 %: n is quoted as 1.43 (CaF2: 1.434, 0.8 % in n^3)."""
    data, scheme, transitions = moull_transitions()
    rates = transitions.rates(n=data["intensity"]["refractive_index"])

    def states(i):
        return np.flatnonzero(np.abs(transitions.energies - scheme.energies[i]) < 1e-6)

    y1 = states(moull_multiplet("4I13/2").indices[0])
    ours = np.array([rates[np.ix_(y1, states(i))].sum() / len(y1)
                     for i in moull_multiplet("4I15/2").indices])
    printed = list(data["intensity"]["einstein_a_from_Y1_s-1"].values())
    np.testing.assert_allclose(ours, printed, rtol=0.02, atol=0.006)
    lifetime = data["intensity"]["lifetime_ms"]["calculated"]
    assert 1000 / ours.sum() == pytest.approx(lifetime, rel=0.03)


def test_moull_oscillator_strengths():
    """f from Z1, unpolarised, to 3 %. 2H11/2 F4 and F5 (6.7 cm^-1 apart) mix: their sum."""
    data, scheme, transitions = moull_transitions()
    lines = transitions.lines("absorption", n=data["intensity"]["refractive_index"],
                              initial=[0, 1])
    for label, rows in data["intensity"]["oscillator_strengths_from_Z1_1e-10"].items():
        energies = moull_multiplet(label).energies - scheme.energies[0]
        nearest = [np.argmin(np.abs(lines.energy - e)) for e in energies]
        np.testing.assert_allclose(lines.energy[nearest], energies, atol=1e-3)
        ours = 1e10 * lines.strength[nearest]
        theirs = np.array([calculated for _, calculated in rows], float)
        if label == "2H11/2":
            ours = np.r_[ours[:3], ours[3] + ours[4], ours[5:]]
            theirs = np.r_[theirs[:3], theirs[3] + theirs[4], theirs[5:]]
        np.testing.assert_allclose(ours, theirs, rtol=0.03, atol=1.5, err_msg=label)
