"""starkfield.prepare and ``starkfield new``: projects from a structure, a published set, levels."""
import json
import re
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from starkfield import Hamiltonian, Ion, PointGroup, free_ion
from starkfield._rotations import rotation_matrix
from starkfield.cif import read_cif
from starkfield.cli import main
from starkfield.constants import MEV
from starkfield.environment import Environment
from starkfield.field import CrystalField, rotate
from starkfield.freeion import crystal_field, racah_to_slater
from starkfield.io import load_problem, save_problem
from starkfield.ligand_field import point_charge_field
from starkfield.prepare import from_cif, from_levels, from_parameters
from starkfield.symmetry import HERMANN_MAUGUIN
from test_literature_data import load, splitting_deviations

DATA = Path(__file__).parent / "data"
# file, site, group of the site, ion of the file, ligands of the first shell, z axis
CRYSTALS = [("yb2ti2o7", "Yb1", "D3d", "Yb3+", 8, (1, 1, 1)),
            ("naerse2", "Er1", "D3d", "Er3+", 6, (0, 0, 1)),
            ("pr2cuo4", "Pr1", "C4v", "Pr3+", 8, (0, 0, 1))]


def energies(problem):
    return problem.solve().relative


@pytest.mark.parametrize("name, site, group, ion, ligands, z", CRYSTALS)
def test_from_cif(name, site, group, ion, ligands, z, tmp_path, capsys):
    start = from_cif(DATA / f"{name}.cif", site, ion)
    problem = start.problem
    assert (problem.group, problem.ion, problem.free_ion) == (group, ion, "LaF3")
    assert problem.free == list(problem.parameters) == problem.hamiltonian.group.free_parameters(6)
    said = " ".join(start.notes)
    assert "point-charge estimate" in said and "Nothing is fixed" in said
    assert f"Ligands: {ligands} atoms" in said

    # the independent route: the same ligands in the crystal axes, without any symmetry
    env = read_cif(DATA / f"{name}.cif").environment(site, n=ligands)
    plain = Hamiltonian(Ion(ion)).solve((free_ion(ion), point_charge_field(env))).relative
    scheme = problem.solve()
    np.testing.assert_allclose(np.repeat(scheme.relative, scheme.degeneracy),
                               np.repeat(plain, Hamiltonian(Ion(ion)).solve(
                                   (free_ion(ion), point_charge_field(env))).degeneracy),
                               atol=1e-6)
    # z is the symmetry axis of the site, as a direction of the (here orthogonal or hexagonal) cell
    said_z = said.split("z along [")[1].split("]")[0]
    np.testing.assert_array_equal(np.abs([int(c) for c in said_z.split()]), z)

    path = tmp_path / "project.json"
    save_problem(problem, path)
    again = load_problem(path)
    assert again.to_dict() == problem.to_dict()
    ground = Ion(ion).ground.label                    # synthetic levels of the start itself
    found = scheme.multiplet(ground).energies
    again.levels = {ground: [float(e - found[0]) for e in found]}
    save_problem(again, path, overwrite=True)
    assert main(["fit", str(path), "--method", "lm"]) == 0, capsys.readouterr().err


def symop(W, t24):
    """An operation as a CIF writes it; ``t24``: its translation in 24ths."""
    return "'" + ", ".join(
        "".join(f"{'+' if c > 0 else '-'}{x}" * abs(c) for c, x in zip(row, "xyz") if c)
        + f"+{v}/24" for row, v in zip(W, t24)) + "'"


def write_cif(path, crystal, turn, shift):
    """``crystal`` with the axes renamed cyclically (``turn``: 0, 1, 2) and the origin moved."""
    P = np.roll(np.eye(3), turn, axis=0)
    cell = [*np.roll(crystal.cell[:3], turn), *np.roll(crystal.cell[3:], turn)]
    lines = ["data_turned"]
    lines += [f"_cell_length_{x} {v:.8f}" for x, v in zip("abc", cell[:3])]
    lines += [f"_cell_angle_{x} {v:.8f}" for x, v in zip(("alpha", "beta", "gamma"), cell[3:])]
    lines += ["loop_", "_space_group_symop_operation_xyz"]
    for W, t in crystal.operations:
        W2 = np.round(P @ W @ P.T).astype(int)
        t2 = np.round((P @ t + shift - W2 @ shift) * 24).astype(int) % 24
        lines.append(symop(W2, t2))
    symbol = {s.label: f"{s.element}{abs(int(s.oxidation))}{'+' if s.oxidation > 0 else '-'}"
              for s in crystal.sites}
    lines += ["loop_", "_atom_type_symbol", "_atom_type_oxidation_number"]
    lines += [f"{symbol[s.label]} {s.oxidation:g}" for s in
              {symbol[s.label]: s for s in crystal.sites}.values()]
    lines += ["loop_", "_atom_site_label", "_atom_site_type_symbol", "_atom_site_fract_x",
              "_atom_site_fract_y", "_atom_site_fract_z"]
    for s in crystal.sites:
        f = P @ s.frac + shift
        lines.append(f"{s.label} {symbol[s.label]} {f[0]:.10f} {f[1]:.10f} {f[2]:.10f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.mark.parametrize("name, site, group, ion, ligands, z", CRYSTALS)
@pytest.mark.parametrize("turn", [1, 2])
def test_from_cif_in_another_setting(name, site, group, ion, ligands, z, turn, tmp_path):
    """Levels and group do not depend on the names of the axes or on the origin."""
    path = tmp_path / "turned.cif"
    write_cif(path, read_cif(DATA / f"{name}.cif"), turn, np.array([0.5, 0.25, 0.125]))
    first = from_cif(DATA / f"{name}.cif", site, ion).problem
    second = from_cif(path, site, ion).problem
    assert second.group == group
    np.testing.assert_allclose(energies(second), energies(first), atol=1e-5)


# the groups that live on a hexagonal lattice; the others are put on a cubic one
HEXAGONAL = ("C3", "C3i", "D3", "C3v", "D3d", "C6", "C3h", "C6h", "D6", "C6v", "D3h", "D6h")


@pytest.mark.parametrize("name", HERMANN_MAUGUIN)
def test_every_point_group(name, tmp_path):
    """A structure for each group: it is found, and the start has the levels of its charges."""
    gamma = 120 if name in HEXAGONAL else 90
    a, b = 8 * np.array([1.0, 0, 0]), 8 * np.array([np.cos(np.radians(gamma)),
                                                    np.sin(np.radians(gamma)), 0])
    M = np.column_stack([a, b, [0, 0, 8.0]])
    ops = [symop(np.round(np.linalg.inv(M) @ g @ M).astype(int), np.zeros(3, int))
           for g in PointGroup(name).operations]
    path = tmp_path / "group.cif"
    path.write_text("\n".join([
        "data_g", "_cell_length_a 8", "_cell_length_b 8", "_cell_length_c 8",
        f"_cell_angle_gamma {gamma}", "loop_", "_space_group_symop_operation_xyz", *ops,
        "loop_", "_atom_site_label", "_atom_site_type_symbol", "_atom_site_fract_x",
        "_atom_site_fract_y", "_atom_site_fract_z", "Y1 Y3+ 0 0 0", "O1 O2- 0.31 0.07 0.13",
        "O2 O2- 0.06 0.19 0.29"]) + "\n", encoding="utf-8")
    start = from_cif(path, "Y1", "Er3+", rmax=3.5)
    problem = start.problem
    assert problem.group == name
    env = read_cif(path).environment("Y1", rmax=3.5, ion="Er3+")
    plain = Hamiltonian(Ion("Er3+", basis="term")).solve(
        (free_ion("Er3+"), point_charge_field(env)))
    ours = Hamiltonian(Ion("Er3+", basis="term"), problem.hamiltonian.group).solve(problem.params())
    np.testing.assert_allclose(np.repeat(ours.relative, ours.degeneracy),
                               np.repeat(plain.relative, plain.degeneracy), atol=1e-6)
    turning = {"C2": "B22i", "Cs": "B22i", "C2h": "B22i", "C3": "B43i", "C3i": "B43i",
               "C4": "B44i", "S4": "B44i", "C4h": "B44i", "C6": "B66i", "C3h": "B66i",
               "C6h": "B66i"}.get(name)
    if turning:
        assert problem.parameters[turning] == pytest.approx(0, abs=1e-6)
        assert f"{turning} is 0 in the start" in " ".join(start.notes)


# ---------------------------------------------------------------- published sets

def values(name, key="values"):
    return load(name)["parameters"][key]


def test_capobianco():
    data = load("er_yvo4_capobianco1997")
    free = racah_to_slater(data["free_ion"]["values"])
    start = from_parameters("Er3+", {**free, **values("er_yvo4_capobianco1997")},
                            convention="starkfield", unit="cm^-1", group="D2d")
    assert start.problem.free_ion is None
    for name, deviation in splitting_deviations(data, start.problem.solve()).items():
        assert np.abs(deviation).max() < (5.0 if name in ("2H9/2", "2K15/2") else 2.0), name


def test_moull():
    data = load("er_caf2_moull2024")
    free = dict(data["free_ion"]["values"])
    del free["E_avg"]
    m0, p2, ratio = free.pop("M0"), free.pop("P2"), data["free_ion"]["ratios"]
    free |= {"M0_cw": m0, "M2_cw": m0 * ratio["M2/M0"], "M4_cw": m0 * ratio["M4/M0"],
             "P2_cw": p2, "P4_cw": p2 * ratio["P4/P2"], "P6_cw": p2 * ratio["P6/P2"]}
    start = from_parameters("Er3+", {**free, **values("er_caf2_moull2024")},
                            convention="starkfield", unit="cm^-1", group="C3v")
    for name, deviation in splitting_deviations(data, start.problem.solve()).items():
        assert np.abs(deviation).max() < 1.0, (name, deviation)


def test_matmon_stevens_mev():
    data = load("ho_liyf4_matmon2016")
    start = from_parameters("Ho3+", values("ho_liyf4_matmon2016"), convention="stevens",
                            unit="meV", group="S4")
    scheme = start.problem.solve()
    m = scheme.multiplet("5I8")
    ours, irreps = m.energies - m.energies[0], [scheme.irreps[i] for i in m.indices]
    names = {"G1": "A", "G2": "B", "G34": "1E+2E"}
    observed = [(e, names[g]) for e, _, g in data["levels"]["5I8"] if e is not None]
    for energy, irrep in observed:                    # the tolerance of test_literature_data
        same = [x for x, name in zip(ours, irreps) if name == irrep]
        assert min(abs(x - (energy - observed[0][0])) for x in same) < 3, (energy, irrep)
    assert "ground multiplet" in " ".join(start.notes)


def test_gaudet_stevens_multiplet():
    """Table II of the paper; examples/09 gives 76.799, 82.119, 116.243 meV from the printed set."""
    start = from_parameters("Yb3+", values("yb_yb2ti2o7_gaudet2015"), convention="stevens",
                            unit="meV", group="D3d", basis="multiplet")
    np.testing.assert_allclose(energies(start.problem) / MEV, [0, 76.799, 82.119, 116.243],
                               atol=1e-3)


def test_novak_mev_without_a_group():
    """NdGaO3, Table I of Novak et al.: Z2 ... Z5 at 10.9, 22.77, 55.09, 66.61 meV."""
    data = load("nd_ndgao3_hiraishi2026")
    start = from_parameters("Nd3+", data["parameters"]["values_meV"], convention="starkfield",
                            unit="meV")
    assert start.problem.group == "C2h"
    np.testing.assert_allclose(energies(start.problem)[:5] / MEV, data["g_values"]["Z1_to_Z5_meV"],
                               atol=0.06)


def test_carnall_u_lacl3():
    """The printed set against the printed calculated levels: rms 1.26 cm^-1, as in example 11."""
    data = load("u_lacl3_carnall1989")
    printed = {**data["free_ion"]["values"], **data["parameters"]["values"]}
    magnetic = ("M0", "M2", "M4", "P2", "P4", "P6")   # fitted with the old operators
    printed = {f"{n}_cw" if n in magnetic else n: v for n, v in printed.items()}
    start = from_parameters("U3+", printed, convention="starkfield", unit="cm^-1", group="D3h")
    scheme = start.problem.solve()
    irrep = {"1/2": "E5/2", "3/2": "E3/2", "5/2": "E1/2"}
    ours, theirs = [], []
    for name in irrep.values():                       # rank by rank within each irrep
        calculated = sorted(x for label, rows in data["levels"].items() for row, x in
                            zip(rows, data["published_calculated"][label]) if irrep[row[2]] == name)
        mine = [e for e, label in zip(scheme.energies, scheme.irreps) if label == name]
        ours += mine[:len(calculated)]
        theirs += calculated
    d = np.array(ours) - theirs
    assert np.sqrt(np.mean((d - d.mean()) ** 2)) == pytest.approx(1.26, abs=0.02)


def test_kiss_cubic():
    """Fig. 2 of Kiss: level = a lambda + b mu; B40 = -77 lambda, B60 = 514.8 mu."""
    data = load("tm_caf2_kiss1962")
    start = from_parameters("Tm2+", data["parameters"]["starkfield"], convention="starkfield",
                            unit="cm^-1", group="Oh", basis="multiplet")
    scheme = start.problem.solve()
    ours = dict(zip(scheme.irreps, scheme.energies))
    lam, mu = data["parameters"]["values"]["lambda"], data["parameters"]["values"]["mu"]
    names = {"E1/2": "E1/2u", "E5/2": "E5/2u", "G": "F3/2u"}
    for irrep, (a, b) in data["published_formulas"]["2F7/2"].items():
        a, b = Fraction(a), Fraction(b)                               # "-21", "7/2" ...
        assert ours[names[irrep]] == pytest.approx(a * lam + b * mu, abs=1e-6)
    assert "B44, B64 are tied by Oh" in " ".join(start.notes)


PUBLISHED = [  # ion, file, key of the values, convention, unit, group of the site, one it forbids
    ("Er3+", "er_yvo4_capobianco1997", "values", "starkfield", "cm^-1", "D2d", "B43"),
    ("Er3+", "er_caf2_moull2024", "values", "starkfield", "cm^-1", "C3v", "B44"),
    ("Er3+", "er_cawo4_gualtieri1971", "values", "starkfield", "cm^-1", "S4", "B66"),
    ("Nd3+", "nd_cawo4_gualtieri1971", "values", "starkfield", "cm^-1", "S4", "B63"),
    ("Ho3+", "ho_liyf4_matmon2016", "values", "stevens", "meV", "S4", "B4-3"),
    ("Yb3+", "yb_yb2ti2o7_gaudet2015", "values", "stevens", "meV", "D3d", "B44"),
    ("Nd3+", "nd_ndgao3_hiraishi2026", "values_meV", "starkfield", "meV", "Cs", "B21"),
    ("U3+", "u_lacl3_carnall1989", "values", "starkfield", "cm^-1", "D3h", "B43"),
    ("Cr3+", "cr_al2o3_fairbank1975", "starkfield", "starkfield", "cm^-1", "C3v", "B44"),
]


@pytest.mark.parametrize("ion, name, key, convention, unit, group, forbidden", PUBLISHED,
                         ids=[p[1] for p in PUBLISHED])
def test_published_sets(ion, name, key, convention, unit, group, forbidden):
    params = values(name, key)
    stated = from_parameters(ion, params, convention=convention, unit=unit, group=group,
                             basis="multiplet").problem
    found = from_parameters(ion, params, convention=convention, unit=unit, basis="multiplet")
    np.testing.assert_allclose(energies(found.problem), energies(stated), atol=1e-6)
    with pytest.raises(ValueError, match=f"{forbidden} not allowed by the point group {group}"):
        from_parameters(ion, {**params, forbidden: 1.0}, convention=convention, unit=unit,
                        group=group)


def test_carnall_names_and_units():
    """carnall differs by signs, B^k_q = (-1)^q (B - iS); the unit is read."""
    ours = from_parameters("Nd3+", {"B43": 100.0, "S43": 20.0}, convention="carnall", unit="meV",
                           group="C3").problem
    assert ours.parameters["B43"] == pytest.approx(-100 * MEV)
    assert ours.parameters["B43i"] == pytest.approx(20 * MEV)
    with pytest.raises(ValueError, match="B43, S43 not allowed"):
        from_parameters("Nd3+", {"B43": 1.0, "S43": 1.0}, convention="carnall", unit="meV",
                        group="D4h")


def test_highest_group():
    # Er:YVO4 (D2d): an even-rank field cannot tell D2d from D4h, D4 and C4v
    yvo4 = from_parameters("Er3+", values("er_yvo4_capobianco1997"), convention="starkfield",
                           unit="cm^-1")
    assert yvo4.problem.group == "D4h" and "D4, C4v, D2d allow the same" in yvo4.notes[1]
    assert "inversion" in yvo4.notes[1]
    # Er:LiYF4: the LiYF4 set of the package is a D2d approximation; with B64i it is S4
    approx = crystal_field("Er3+", "LiYF4")
    assert from_parameters("Er3+", approx, convention="starkfield", unit="cm^-1"
                           ).problem.group == "D4h"
    s4 = from_parameters("Er3+", {**approx, "B64i": 100.0}, convention="starkfield", unit="cm^-1")
    assert s4.problem.group == "C4h" and "C4, S4 allow the same" in s4.notes[1]
    # Tm:CaF2, all four parameters of the cubic field
    cubic = CrystalField(load("tm_caf2_kiss1962")["parameters"]["starkfield"], group="Oh").params
    tm = from_parameters("Tm2+", cubic, convention="starkfield", unit="cm^-1")
    assert tm.problem.group == "Oh" and "O, Td allow the same" in tm.notes[1]
    # B40 and B60 alone are an axial field: said, and the cubic reading only asked
    axial = from_parameters("Tm2+", {"B40": -1440.0, "B60": 556.0}, convention="starkfield",
                            unit="cm^-1")
    assert axial.problem.group == "D6h" and "did you mean the group Oh?" in " ".join(axial.notes)
    # along [111] the cubic field has other parameters: the setting is found
    frame = np.array([[1, 1, -2], [-1, 1, 0], [1, 1, 1]], float)
    frame /= np.linalg.norm(frame, axis=1)[:, None]
    turned = from_parameters("Tm2+", rotate(cubic, frame), convention="starkfield", unit="cm^-1")
    assert (turned.problem.group, turned.problem.setting) == ("Oh", "111")
    np.testing.assert_allclose(energies(turned.problem), energies(tm.problem), atol=1e-6)
    stated = from_parameters("Tm2+", rotate(cubic, frame), convention="starkfield", unit="cm^-1",
                             group="Oh")
    assert stated.problem.setting == "111"


@pytest.mark.parametrize("params, options, said", [
    ({"B20": 1.0, "Q": 2.0}, {}, "cannot read the parameter 'Q'"),
    ({"B20": "x"}, {}, "must be a finite number"),
    ({"B20": float("nan")}, {}, "must be a finite number"),
    ({"B20": 0.0}, {}, "no crystal-field parameter"),
    ({}, {}, "give the parameters"),
    ({"B30": 1.0}, {}, "rank 3"),
    ({"A20": 1.0}, {"convention": "a"}, "need <r"),
    ({"B20": 1.0}, {"convention": "wybourne"}, "ambiguous"),
    ({"B20": 1.0}, {"unit": "eV"}, "unknown unit"),
    ({"B20": 1.0}, {"group": "D7"}, "unknown point group"),
    ({"B20": 1.0}, {"basis": "all"}, "basis must be"),
    ({"B40": 100.0, "B44": 100.0}, {"group": "Oh"}, "break a relation"),
    ({"B20": 1.0, "M0": 3.0}, {}, "cannot be combined"),
])
def test_wrong_parameters(params, options, said):
    with pytest.raises(ValueError, match=said):
        from_parameters("Er3+", params, **{"convention": "starkfield", "unit": "cm^-1", **options})


def test_free_ion_values():
    one = from_parameters("Er3+", {"zeta": 2370.0, "B20": 100.0}, convention="starkfield",
                          unit="cm^-1")
    assert one.problem.free_ion == "LaF3" and one.problem.params()["zeta"] == 2370.0
    assert "except zeta" in one.notes[-1]
    with pytest.raises(ValueError, match="incomplete: F4, zeta are missing"):
        from_parameters("Cr3+", {"F2": 7000.0, "B40": -2e4}, convention="starkfield", unit="cm^-1")


# ---------------------------------------------------------------- levels

def test_from_levels(tmp_path):
    start = from_levels("Yb3+", {"2F7/2": [0, 231, 396, 491], "2F5/2": [None, float("nan")]},
                        group="D2d", unit="cm^-1")
    assert start.problem.free == ["B20", "B40", "B44", "B60", "B64"]
    assert start.problem.levels == {"2F7/2": [0, 231, 396, 491], "2F5/2": [None, None]}
    save_problem(start.problem, tmp_path / "yb.json")
    result = load_problem(tmp_path / "yb.json").data_fit().fit(n_starts=3)
    assert result.state in ("open", "failed", "local")    # 3 differences, 5 parameters
    assert "3 energies" not in start.notes[0] and "cannot determine" in " ".join(start.notes)
    mev = from_levels("Yb3+", [0, {"energy": 28.7, "sigma": 0.1}], unit="meV").problem
    assert mev.group is None and len(mev.free) == 27           # C1: 5 + 9 + 13
    assert mev.levels[1]["energy"] == pytest.approx(28.7 * MEV)
    with pytest.raises(ValueError, match="none of them is 0"):              # fit refuses it
        from_levels("Yb3+", {"2F7/2": [10, 241, 406, 501]}, group="D2d", unit="cm^-1")


@pytest.mark.parametrize("ion, levels, group, said", [
    ("Yb3+", {"2F7/2": [0, 1, 2, 3, 4]}, "D2d", "5 levels .* at most 4 in D2d; no point group"),
    ("Yb3+", {"2F7/2": [0, 0, 1, 1, 2, 2]}, None, "is a doublet listed as two"),
    ("Tb3+", {"7F6": list(range(11))}, "D4h", "at most 10 in D4h; 11 need a lower symmetry, for"),
    ("Er3+", {"4I15/3": [0]}, None, "no multiplet '4I15/3'"),
    ("Er3+", {"4I15/2": [0], "4I 15/2": [1]}, None, "given twice"),
    ("Er3+", {"4I15/2": 3.0}, None, "must be a list"),
    ("Er3+", {"4I15/2": ["a"]}, None, "cannot read the level 'a'"),
    ("Er3+", {"4I15/2": [float("inf")]}, None, "cannot read the level"),
    ("Er3+", {"4I15/2": [None]}, None, "no observed level"),
    ("Er3+", [{"energy": 1, "sigma": -1}], None, "sigma must be positive"),
    ("Er3+", [{"energy": 1, "colour": "red"}], None, "unknown keys"),
    ("Xx3+", [0], None, "unknown ion 'Xx3\\+': write"),
])
def test_wrong_levels(ion, levels, group, said):
    with pytest.raises(ValueError, match=said):
        from_levels(ion, levels, group=group, unit="cm^-1")


# ---------------------------------------------------------------- structures that need a word

def cif_text(tmp_path, atoms, types=("Y3+ 3", "O2- -2"), name="x", a=6):
    lines = [f"data_{name}", f"_cell_length_a {a}", f"_cell_length_b {a}", f"_cell_length_c {a}",
             "loop_", "_space_group_symop_operation_xyz", "'x,y,z'", "'-x,-y,-z'"]
    if types:
        lines += ["loop_", "_atom_type_symbol", "_atom_type_oxidation_number", *types]
    lines += ["loop_", "_atom_site_label", "_atom_site_type_symbol", "_atom_site_fract_x",
              "_atom_site_fract_y", "_atom_site_fract_z", "_atom_site_occupancy", *atoms]
    path = tmp_path / f"{name}.cif"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


ATOMS = ["Y1 Y 0 0 0 1", "O1 O 0.38 0 0 1", "O2 O 0 0.39 0 1", "O3 O 0 0 0.4 1"]


def test_missing_charges(tmp_path):
    path = cif_text(tmp_path, ATOMS, types=())
    with pytest.raises(ValueError, match="no charge .* for O1, O2, O3.*O = -2"):
        from_cif(path, "Y1", "Er3+")
    with_charges = from_cif(path, "Y1", "Er3+", charges={"O": -2})
    given = from_cif(cif_text(tmp_path, ATOMS, name="y", types=()), "Y1", "Er3+",
                     charges={"O": -2.0, "Y1": 3})
    np.testing.assert_allclose(energies(with_charges.problem), energies(given.problem))
    # one ligand without a charge is not left out silently
    mixed = cif_text(tmp_path, [*ATOMS[:3], "F1 F 0 0 0.4 1"], name="f")
    with pytest.raises(ValueError, match="no charge .* for F1"):
        from_cif(mixed, "Y1", "Er3+")
    with pytest.raises(ValueError, match="'Oxx', but x.cif has no such site"):
        from_cif(cif_text(tmp_path, ATOMS), "Y1", "Er3+", charges={"Oxx": -2})


def test_disorder_doping_and_wrong_site(tmp_path):
    path = cif_text(tmp_path, ["Y1 Y 0 0 0 0.5", *ATOMS[1:3], "O3 O 0 0 0.4 0.5"],
                    types=("Y 3", "O -2"))
    said = " ".join(from_cif(path, "Y1", "Er3+").notes)
    assert "disordered (occupancy 0.5)" in said and "partly occupied" in said
    assert "Er3+ is put on the site of Y (Y1)" in said
    assert "compensated" not in said
    cr = " ".join(from_cif(DATA / "yb2ti2o7.cif", "Ti1", "Yb3+").notes)
    assert "charge +4 and Yb3+ has +3" in cr
    with pytest.raises(ValueError, match="no site 'Er2' in yb2ti2o7.cif; its sites are Yb1"):
        from_cif(DATA / "yb2ti2o7.cif", "Er2", "Er3+")
    with pytest.raises(ValueError, match="no positive charge"):
        from_cif(DATA / "yb2ti2o7.cif", "O1", None)
    with pytest.raises(ValueError, match="between 0 and 30"):
        from_cif(DATA / "yb2ti2o7.cif", "Yb1", "Yb3+", rmax=-1)
    with pytest.raises(ValueError, match="no ligand within 1 angstrom of Yb1; the nearest"):
        from_cif(DATA / "yb2ti2o7.cif", "Yb1", "Yb3+", rmax=1)
    with pytest.raises(ValueError, match="no data block 'z'"):
        from_cif(DATA / "yb2ti2o7.cif", "Yb1", "Yb3+", block="z")
    with pytest.raises(ValueError, match="charge of O must be a number .*, not 'x'"):
        from_cif(DATA / "yb2ti2o7.cif", "Yb1", "Yb3+", charges={"O": "x"})
    (tmp_path / "bad.cif").write_text("garbage", encoding="utf-8")
    with pytest.raises(ValueError, match="cannot read bad.cif as a CIF file"):
        from_cif(tmp_path / "bad.cif", "Y1", "Er3+")
    d = from_cif(DATA / "yb2ti2o7.cif", "Ti1", "Cr3+")
    assert d.problem.free_ion is None and "no literature set" in d.notes[-1]


# ---------------------------------------------------------------- command line

def run(capsys, *argv):
    code = main([str(a) for a in argv])
    out, err = capsys.readouterr()
    return code, out, err


def test_cli_new(capsys, tmp_path):
    out = tmp_path / "p.json"
    code, said, err = run(capsys, "new", "--cif", DATA / "yb2ti2o7.cif", "-o", out, "--levels",
                          "2F7/2: 0 618 660 937", "--unit", "cm^-1")
    assert code == 0 and "estimate" in said and err == ""
    assert load_problem(out).levels == {"2F7/2": [0, 618, 660, 937]}
    assert run(capsys, "fit", out, "--method", "lm")[0] == 0
    assert "--overwrite" in run(capsys, "new", "--cif", DATA / "yb2ti2o7.cif", "-o", out)[2]

    code, said, _ = run(capsys, "new", "--ion", "Er3+", "--parameters", "B20=-216", "B40=196",
                        "B44=908", "--convention", "starkfield", "--unit", "cm^-1", "--group",
                        "D2d", "-o", out, "--overwrite", "--json")
    assert code == 0 and json.loads(said)["problem"]["group"] == "D2d"

    lines = tmp_path / "levels.txt"
    lines.write_text("[levels]\n2F7/2: 0 231+-0.5 396@E3/2 -   # measured\n", encoding="utf-8")
    assert run(capsys, "new", "--ion", "Yb3+", "--levels", lines, "--unit", "cm^-1", "-o", out,
               "--group", "D2d", "--overwrite")[0] == 0
    assert load_problem(out).levels["2F7/2"][1] == {"energy": 231.0, "sigma": 0.5}

    code, _, err = run(capsys, "new", "--ion", "Yb3+", "--levels", tmp_path / "gone.dat", "--unit",
                       "cm^-1", "-o", out)
    assert code == 1 and "there is no file" in err
    code, _, err = run(capsys, "new", "--ion", "Yb3+", "--levels", "2F7/2: 0 1 2 3 4", "--unit",
                       "cm^-1", "-o", tmp_path / "no.json")
    assert code == 1 and "at most 4" in err and not (tmp_path / "no.json").exists()


@pytest.mark.parametrize("argv", [
    ["-o", "p"],
    ["--ion", "Yb3+", "--levels", "0 1", "-o", "p"],
    ["--ion", "Yb3+", "--parameters", "B20=1", "--unit", "cm^-1", "-o", "p"],
    ["--cif", "f", "--parameters", "B20=1", "-o", "p"],
    ["--cif", "f", "--group", "D2d", "-o", "p"],
    ["--cif", "f"],
    ["--ion", "Yb3+", "--levels", "0 1", "--unit", "K", "--rmax", "3", "-o", "p"],
])
def test_cli_new_wrong_use(capsys, argv):
    with pytest.raises(SystemExit) as exit_:
        main(["new", *argv])
    assert exit_.value.code == 2 and "error:" in capsys.readouterr().err


# ---------------------------------------------------------------- the point-charge start

def test_the_ligands_are_the_atoms_chosen(tmp_path):
    """S2- ligands and S6+, an element twice: only the anions are in the sum."""
    atoms = ["Y1 Y3+ 0 0 0 1", "S1 S2- 0.42 0 0 1", "S2 S2- 0 0.43 0.02 1",
             "S3 S2- 0.02 0 0.44 1", "S4 S6+ 0.3 0.3 0 1"]
    path = cif_text(tmp_path, atoms, types=("Y3+ 3", "S2- -2", "S6+ 6"))
    total = {}
    for frac in ((0.42, 0, 0), (0, 0.43, 0.02), (0.02, 0, 0.44)):      # 2.5 to 2.6 angstrom
        for sign in (1, -1):                                        # the inversion of P-1
            one = Environment(sign * 6.0 * np.array([frac]), -2.0, ion="Er3+")
            for name, value in point_charge_field(one).items():
                total[name] = total.get(name, 0.0) + value
    start = from_cif(path, "Y1", "Er3+", rmax=3.0)
    for name, value in start.problem.parameters.items():
        assert value == pytest.approx(total.get(name, 0.0), abs=1e-6), name
    said = " ".join(start.notes)
    assert "Ligands: 6 atoms" in said
    assert "Left out" in said and "2 cations" in said and "2 S4 (+6 e)" in said
    default = " ".join(from_cif(path, "Y1", "Er3+").notes)              # the default shell too
    assert "2 S4 (+6 e)" in default and "S4 +6 e" not in default.split("Left out")[0]


def test_default_shell_next_atom_and_small_shells(tmp_path):
    """Shells at 2.0, 2.4 and 2.9 angstrom: the cut is below 1.4 times the nearest distance."""
    atoms = ["Y1 Y3+ 0 0 0 1", f"O1 O2- {2 / 12:.8f} 0 0 1", "O2 O2- 0 0.2 0 1",
             f"O3 O2- 0 0 {2.9 / 12:.8f} 1"]
    path = cif_text(tmp_path, atoms, a=12)
    said = " ".join(from_cif(path, "Y1", "Er3+").notes)
    assert "Ligands: 4 atoms" in said and "at 2.000 to 2.400 angstrom" in said
    assert "the next one is at 2.900" in said
    assert "ligands are in the sum" not in said and "Left out" not in said
    assert "Only 2 ligands are in the sum" in " ".join(from_cif(path, "Y1", "Er3+", rmax=2.1).notes)


def test_equivalent_sites_with_other_axes():
    said = " ".join(from_cif(DATA / "yb2ti2o7.cif", "Yb1", "Yb3+").notes)
    assert "4 different orientations" in said and "one of them" in said
    for name, site in (("pr2cuo4", "Pr1"), ("naerse2", "Er1")):
        assert "orientations" not in " ".join(from_cif(DATA / f"{name}.cif", site, None).notes)


def test_the_axes_are_saved_and_are_those_of_the_values(tmp_path):
    start = from_cif(DATA / "yb2ti2o7.cif", "Yb1", "Yb3+")
    save_problem(start.problem, tmp_path / "p.json")
    said = load_problem(tmp_path / "p.json").citation
    crystal = read_cif(DATA / "yb2ti2o7.cif")
    words = re.findall(r"([xyz]) along \[([-\d .]+)\]", said)
    matrix = np.array([row.split() for row in
                       re.search(r": \[([-\d.; ]+)\]", said)[1].split(";")], float)
    assert [axis for axis, _ in words] == ["x", "y", "z"]
    for (_, uvw), row in zip(words, matrix):
        u = crystal.cartesian(np.array(uvw.split(), float))
        np.testing.assert_allclose(u / np.linalg.norm(u), row, atol=1e-3)
    assert all(f"{axis} along [{uvw}]" in " ".join(start.notes) for axis, uvw in words)
    u, _, vt = np.linalg.svd(matrix)                    # printed to 4 decimals: make orthogonal
    near = [a for a in crystal.neighbours("Yb1", rmax=3.0) if a.oxidation < 0]
    total = point_charge_field(Environment(np.array([u @ vt @ a.vector for a in near]),
                                           [a.oxidation for a in near], ion="Yb3+"))
    for name, value in total.items():
        assert start.problem.parameters.get(name, 0.0) == pytest.approx(value, abs=0.5), name


@pytest.mark.parametrize("charge, said", [
    ({"O": 2}, "the file has -2"), ({"O": 0}, "adds nothing"), ({"O": -5}, "larger in size than 4"),
])
def test_charges_to_check(charge, said):
    notes = from_cif(DATA / "yb2ti2o7.cif", "Yb1", "Yb3+", charges=charge).notes
    assert any(n.startswith("Check the charge of O") and said in n for n in notes)
    sensible = from_cif(DATA / "yb2ti2o7.cif", "Yb1", "Yb3+", charges={"O": -1.5, "Yb1": 3})
    assert not any(n.startswith("Check the charge") for n in sensible.notes)


# ---------------------------------------------------------------- what a fit would refuse

@pytest.mark.parametrize("basis, levels, said", [
    ("multiplet", ["4I13/2: 0 30"], "4I13/2 is not in the multiplet basis of Er3+"),
    ("multiplet", ["0 1 2 3 4 5 6 7 8"], "at most 8"),
    ("full", ["4I15/2: 10 20 30 40 50 60 70 80"], "none of them is 0"),
    ("full", ["4I15/2: 0 30", "4I13/2: 0 20"], "Several multiplets have a level at 0"),
    ("full", ["4I15/2: 0"], "only sets the zero"),
    ("full", ["4I15/2: 0 20@E9"], "starkfield fit would refuse these levels: .*E9"),
])
def test_new_refuses_what_fit_would(basis, levels, said, capsys, tmp_path):
    out = tmp_path / "p.json"
    code, _, err = run(capsys, "new", "--ion", "Er3+", "--parameters", "B20=1", "--convention",
                       "starkfield", "--unit", "cm^-1", "--group", "D2d", "--basis", basis,
                       "--levels", *levels, "-o", out)
    assert code == 1 and re.search(said, err) and not out.exists(), err


def test_new_with_levels_can_be_fitted(capsys, tmp_path):
    out = tmp_path / "p.json"
    for basis, levels in (("multiplet", "4I15/2: 0 30 52"), ("term", "4I13/2: 6500 6550")):
        code, _, err = run(capsys, "new", "--ion", "Er3+", "--parameters", "B20=1",
                           "--convention", "starkfield", "--unit", "cm^-1", "--group", "D2d",
                           "--basis", basis, "--levels", levels, "-o", out, "--overwrite")
        assert code == 0, err
        load_problem(out).data_fit()
    run(capsys, "new", "--ion", "Cr3+", "--levels", "4F3/2: 0 2", "--unit", "cm^-1", "--group",
        "C3v", "-o", out, "--overwrite")
    assert load_problem(out).levels == {"4F3/2": [0, 2]}


# ---------------------------------------------------------------- turned, rounded, unreadable

D2D = {"B20": -216.0, "B40": 196.0, "B44": 908.0, "B60": -682.0, "B64": 37.0}


@pytest.mark.parametrize("angle", [17.0, 22.5])
def test_turned_axes_are_pointed_out(angle):
    turned = rotate(D2D, rotation_matrix((0, 0, 1), np.radians(angle)))
    options = {"convention": "starkfield", "unit": "cm^-1"}
    start = from_parameters("Er3+", turned, **options)
    assert start.problem.group == "C4h"
    for name, value in turned.items():                                          # not turned
        assert start.problem.parameters[name] == pytest.approx(value, abs=1e-9)
    said = " ".join(start.notes)
    by = float(re.search(r"turned about z by (-?[\d.]+) degrees", said)[1])
    assert "D4h" in said
    # turning the axes by that angle turns the field the other way
    back = rotate(turned, rotation_matrix((0, 0, 1), np.radians(-by)))
    CrystalField(back, group="D2d")
    with pytest.raises(ValueError, match="turned about z by -?[0-9.]+ degrees"):
        from_parameters("Er3+", turned, group="D2d", **options)


def test_groups_are_suggested_only_where_they_can_hold():
    options = {"convention": "starkfield", "unit": "cm^-1"}
    assert "Oh" not in " ".join(from_parameters("Tm2+", {"B20": 100.0}, **options).notes)
    assert "Oh?" not in " ".join(
        from_parameters("Tm2+", {"B20": 100.0, "B40": 5.0}, **options).notes)
    # the ties of Oh, off by 0.7 %: more than a published value is checked to, 0.5 %
    rounded = {"B40": 100.0, "B44": 60.2, "B60": 10.0, "B64": -18.85}
    said = " ".join(from_parameters("Tm2+", rounded, **options).notes)
    assert "within 1 %" in said and "Oh" in said
    with pytest.raises(ValueError, match="break a relation.*within 1 %.*rounding.*B40, B60"):
        from_parameters("Tm2+", rounded, group="Oh", **options)
    far = rounded | {"B44": 66.0}
    assert "within 1 %" not in " ".join(from_parameters("Tm2+", far, **options).notes)
    with pytest.raises(ValueError, match="break a relation") as refused:
        from_parameters("Tm2+", far, group="Oh", **options)
    assert "rounding" not in str(refused.value)


def test_messages_in_words(capsys, tmp_path):
    with pytest.raises(ValueError, match="Stevens factor of rank 4 is zero .* of Cr3\\+"):
        from_parameters("Cr3+", {"B40": 1.0}, convention="stevens", unit="cm^-1")
    binary = tmp_path / "levels.bin"
    binary.write_bytes(b"\xff\xfe\x00\x81")
    code, _, err = run(capsys, "new", "--ion", "Yb3+", "--levels", binary, "--unit", "cm^-1",
                       "-o", tmp_path / "p.json")
    assert code == 1 and "is not a text file" in err and "codec" not in err


# ---------------------------------------------------------------- advice and limits

# Tm:CaF2 (Kiss 1962) and a made cubic set, z along a four-fold axis; along [111] by ALONG_111
CUBIC = {"tm_caf2": CrystalField(load("tm_caf2_kiss1962")["parameters"]["starkfield"],
                                 group="Oh").params,
         "made": CrystalField({"B40": 100.0, "B60": 10.0}, group="Oh").params}
AXIAL = [{"B40": -1440.0, "B60": 556.0}, {"B20": 100.0}, {"B20": 100.0, "B40": 5.0}]
ALONG_111 = np.array([[1, 1, -2], [-1, 1, 0], [1, 1, 1]]) / np.sqrt([[6.0], [2.0], [3.0]])
PLAIN = {"convention": "starkfield", "unit": "cm^-1"}


def states(problem):
    """The energy of every state: rounding splits levels that the exact set keeps together."""
    scheme = problem.solve()
    return np.repeat(scheme.relative, scheme.degeneracy)


def follow_the_advice(params, group, expected):
    """Notes (or the refusal) for ``params``; each set of values they ask for must give the
    levels ``expected``, within 1 % of the splitting."""
    try:
        said = " ".join(from_parameters("Tm2+", params, group=group, **PLAIN).notes)
    except ValueError as error:
        said = str(error)
    asked = []
    if found := re.search(r"ties of (\w+).*independent values \(([^)]*)\) with that group", said):
        asked.append(({n: params[n] for n in found[2].split(", ")}, found[1]))
    if "leave the group out" in said:
        asked.append((params, None))
    for values, name in asked:
        given = from_parameters("Tm2+", values, group=name, **PLAIN).problem
        np.testing.assert_allclose(states(given), expected, atol=0.01 * expected.max())
    return said


@pytest.mark.parametrize("off", [1.0, 1.008, 0.992])
@pytest.mark.parametrize("along", ["100", "111"])
@pytest.mark.parametrize("name", CUBIC)
@pytest.mark.parametrize("group", [None, "Oh"])
def test_advice_on_cubic_sets_keeps_the_levels(group, name, along, off):
    exact = CUBIC[name]
    expected = states(from_parameters("Tm2+", exact, group="Oh", **PLAIN).problem)
    params = dict(exact if along == "100" else rotate(exact, ALONG_111))
    params["B44" if along == "100" else "B43"] *= off
    said = follow_the_advice(params, group, expected)
    if off == 1.0:
        assert "within 1 %" not in said
    elif along == "100":
        assert "within 1 %" in said and "independent values (B40, B60)" in said
    else:
        assert "within 1 %" in said and "z along a three-fold axis" in said
        assert "cannot take that setting" in said and "independent values" not in said
        assert "not allowed" not in said


@pytest.mark.parametrize("params", AXIAL)
def test_advice_on_axial_sets_keeps_the_levels(params):
    levels = states(from_parameters("Tm2+", params, **PLAIN).problem)
    follow_the_advice(params, None, levels)


@pytest.mark.parametrize("off, within", [(1.008, True), (1.012, False),
                                         (0.992, True), (0.988, False)])
def test_the_limit_for_rounded_ties(off, within):
    params = CUBIC["made"] | {"B44": CUBIC["made"]["B44"] * off}
    notes = " ".join(from_parameters("Tm2+", params, **PLAIN).notes)
    assert ("within 1 %" in notes) == within


@pytest.mark.parametrize("part, within", [(0.008, True), (0.012, False)])
def test_the_limit_for_a_part_left_after_a_turn(part, within):
    turned = rotate(D2D | {"B64i": part * D2D["B64"]},
                    rotation_matrix((0, 0, 1), np.radians(17.0)))
    start = from_parameters("Er3+", turned, **PLAIN)
    assert start.problem.group == "C4h"
    assert ("allowed by D4h" in " ".join(start.notes)) == within


@pytest.mark.parametrize("types, charges, asked", [
    ((), {"O": 2, "Y1": 3}, True),                      # no charges in the file
    ((), {"O": 0, "Y1": 3}, True),
    (("Y 3", "O 2"), None, False),                      # all positive, as the file has it
    (("Y 3", "O 0"), None, True),                       # no charge at all
    ((), {"O": -2, "Y1": 3}, False),
])
def test_a_ligand_that_is_not_negative(types, charges, asked, tmp_path):
    path = cif_text(tmp_path, ATOMS, types=types)
    notes = from_cif(path, "Y1", "Er3+", charges=charges).notes
    assert any(n.startswith("Check the charge of O1") for n in notes) == asked


@pytest.mark.parametrize("stated, group, setting", [
    ("-42m", "D2d", None), ("-4m2", "D2d", "mirror"), ("312", "D3", None), ("321", "D3", "x"),
    ("31m", "C3v", None), ("3m1", "C3v", "x"), ("-31m", "D3d", None), ("-3m1", "D3d", "x")])
def test_a_stated_setting_is_kept(stated, group, setting):
    params = {"B20": 100.0, "B40": -200.0}
    for start in (from_parameters("Er3+", params, group=stated, convention="starkfield",
                                  unit="cm^-1"),
                  from_levels("Er3+", {"4I15/2": [0, 20, 50]}, group=stated, unit="cm^-1")):
        site = start.problem.hamiltonian.group
        assert (site.name, site.setting, site.setting_stated) == (group, setting, True)
