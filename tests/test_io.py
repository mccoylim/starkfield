"""Problem files, results, measured spectra."""
import json
import sys
from types import ModuleType

import numpy as np
import pytest

from starkfield import Hamiltonian, Ion
from starkfield.constants import GHZ, K_B, MEV
from starkfield.field import convert
from starkfield.freeion import free_ion
from starkfield.io import (background, load_problem, load_result, parse_problem, read_columns,
                           read_map, save_problem, save_result, template, write_text)

TEXT = """
ion Yb3+   # comment
group: D2d
unit = meV
sigma 0.1
field 0 0 1.5
citation Someone, J. Something 1, 2
[parameters]
zeta 360
B20  50   free
B40  free -120 10
B44  = -2 B40 + 0.5*B20 - B20
[levels]
2F7/2: 0 28.7+-0.5 -
2F7/2: 60.9@E1/2
2F5/2: 1280
"""


# ---------------------------------------------------------------- problems

def test_text_problem():
    p = parse_problem(TEXT)
    assert (p.ion, p.group, p.free, p.citation) == (
        "Yb3+", "D2d", ["B20", "B40"], "Someone, J. Something 1, 2")
    assert p.parameters == pytest.approx({"zeta": 360 * MEV, "B20": 50 * MEV, "B40": None})
    assert p.bounds["B40"] == pytest.approx([-120 * MEV, 10 * MEV])
    assert p.ties == {"B44": {"B40": -2.0, "B20": -0.5}}
    assert p.sigma == pytest.approx(0.1 * MEV) and p.field == [0, 0, 1.5]
    first, second, missing, last = p.levels["2F7/2"]
    assert first == 0 and missing is None
    assert second == pytest.approx({"energy": 28.7 * MEV, "sigma": 0.5 * MEV})
    assert last == {"energy": pytest.approx(60.9 * MEV), "irrep": "E1/2"}
    assert p.start() == {"B20": pytest.approx(50 * MEV)}
    with pytest.raises(ValueError, match="no value for B40"):
        p.params()


def test_round_trip(tmp_path):
    path = tmp_path / "problem.json"
    p = parse_problem(TEXT)
    save_problem(p, path)
    assert load_problem(path) == p
    with pytest.raises(FileExistsError):
        save_problem(p, path)
    save_problem(p, path, overwrite=True)
    assert json.loads(path.read_text(encoding="utf-8"))["unit"] == "cm^-1"
    assert parse_problem(template("json")) == parse_problem(template())


@pytest.mark.parametrize("unit, factor", [("meV", MEV), ("GHz", GHZ), ("K", K_B)])
def test_the_truncation_energy_has_the_unit_of_the_file(unit, factor):
    p = parse_problem(f"ion Pr3+\nunit {unit}\ntruncate 1000\nsigma 2")
    assert p.truncate == pytest.approx(1000 * factor) and p.sigma == pytest.approx(2 * factor)


@pytest.mark.parametrize("convention", ["starkfield", "carnall", "ar", "stevens"])
def test_conventions_give_the_same_levels(convention):
    """One field written in four conventions, imaginary parts included; ties follow."""
    ion = Ion("Er3+", basis="multiplet")
    b = {"B20": 300.0, "B40": -200.0, "B43": 500.0, "B43i": -150.0, "B66": 90.0}
    reference = Hamiltonian(ion).solve(b)
    printed = convert(b, "starkfield", convention, ion)
    free = next(iter(convert({"B43": 1.0}, "starkfield", convention, ion)))
    data = {"ion": "Er3+", "basis": "multiplet", "convention": convention, "parameters": printed,
            "free": [free], "bounds": {free: sorted([0, 2 * printed[free]])}}
    p = parse_problem(json.dumps(data))
    assert p.params() == pytest.approx(b)
    assert p.free == ["B43"] and p.bounds["B43"] == pytest.approx([0, 1000])
    assert p.solve().relative == pytest.approx(reference.relative, abs=1e-9)
    b43, b40 = (next(iter(convert({n: 1.0}, "starkfield", convention, ion).items()))
                for n in ("B43", "B40"))
    tied = {n: v for n, v in printed.items() if n != b43[0]}
    ratio = printed[b43[0]] / printed[b40[0]]
    p = parse_problem(json.dumps(data | {"free": [], "bounds": {}, "parameters": tied,
                                         "ties": {b43[0]: {b40[0]: ratio}}}))
    assert p.params() == pytest.approx(b)


def test_literature_set_and_cubic_ties():
    p = parse_problem("ion Er3+\ngroup Oh\nfree_ion LaF3\n[parameters]\n"
                      "zeta 2400\nB40 100\nB44 59.8")
    values = p.params()
    assert values["zeta"] == 2400 and values["F2"] == free_ion("Er3+")["F2"]
    assert "B44" not in values                       # follows from B40
    with pytest.raises(ValueError, match="requires B44"):
        parse_problem("ion Er3+\ngroup Oh\n[parameters]\nB40 100\nB44 80")


@pytest.mark.parametrize("text, message", [
    ("group D2d", "'ion' is missing"),
    ("ion Xx3+", "unknown ion"),
    ("ion Yb3+\ncolour red", "line 2: unknown key 'colour'"),
    ("ion Yb3+\n[parameters]\nB20 abc", "line 3"),
    ("ion Yb3+\n[parameters]\nB20 1 free 3", "line 3: write"),
    ("ion Yb3+\n[parameters]\nB20 1\nB20 2", "line 4: B20 is given twice"),
    ("ion Yb3+\n[parameters]\nB21 = 3 +", "line 3: cannot read the tie"),
    ("ion Yb3+\ngroup D2d\n[parameters]\nB22 1", "not allowed in D2d"),
    ("ion Yb3+\n[levels]\n2F7/2 0 1", "line 3"),
    ("ion Yb3+\n[levels]\n2F7/2: 0 1x", "cannot read the level"),
    ("ion Yb3+\nconvention wybourne", "ambiguous"),
    ("ion Yb3+\nconvention stevens", "multiplet"),
    ("ion Yb3+\nunit eV", "unknown unit"),
    ("ion Yb3+\n[other]", "unknown section"),
    ('{"ion": "Yb3+", "colour": 1}', "unknown keys: colour"),
    ('{"ion": "Yb3+", "parameters": {"B20": "3"}}', "wrong type"),
    ('{"ion": "Yb3+", "parameters": {"B20": null}}', "no value for the fixed"),
    ('{"ion": "Yb3+", "levels": [{"E": 3}]}', "unknown keys of a level"),
    ('{"ion": "Yb3+", "version": 2}', "version 2"),
    ('{"ion": ', "not valid JSON"),
    # given twice
    ("ion Yb3+\nunit meV\nunit K", "line 3: 'unit' is given twice"),
    ("ion Yb3+\nion Er3+", "line 2: 'ion' is given twice"),
    ('{"ion": "Yb3+", "parameters": {"B43": 1, "B43": 2}}', "'B43' is given twice"),
    ('{"ion": "Yb3+", "levels": [{"energy": 1, "energy": 2}]}', "'energy' is given twice"),
    # a decimal comma
    ("ion Yb3+\n[levels]\n2F7/2: 0 12,5 31", r"line 3: cannot read '12,5': .* \(12\.5\)"),
    ("ion Yb3+\n[levels]\n2F7/2: 0 ,5 31", "decimals with a point"),
    ("ion Yb3+\n[levels]\n2F7/2: 0 31+-0,5", "decimals with a point"),
    ("ion Yb3+\nfield 0 0 1,5", "'field' must be three numbers"),
    # booleans and numbers that are not finite
    ('{"ion": "Yb3+", "parameters": {"B20": true}}', "parameters.B20: true is not allowed"),
    ('{"ion": "Yb3+", "levels": [true]}', r"levels\[0\]: true is not allowed"),
    ('{"ion": "Yb3+", "levels": [0, 1e999]}', r"levels\[1\]: inf is not allowed"),
    ('{"ion": "Yb3+", "levels": [NaN]}', "nan is not allowed"),
    ('{"ion": "Yb3+", "parameters": {"B20": 1' + "0" * 400 + "}}", "huge integer is not allowed"),
    ("ion Yb3+\n[levels]\n2F7/2: 0 1e999", "inf is not allowed"),
    ("ion Yb3+\nsigma inf", "sigma: inf is not allowed"),
    # types
    ("ion Yb3+\nsigma none", "'sigma' must be a number, not null"),
    ('{"ion": "Yb3+", "k": null}', "'k' must be a number, not null"),
    ("ion none", "'ion' must be a text"),
    ("ion Yb3+\nconvention none", "'convention' must be a text"),
    ('{"ion": "Yb3+", "temperature": "4"}', "'temperature' must be a number or null"),
    ('{"ion": "Yb3+", "field": "001"}', "'field' must be three numbers"),
    ('{"ion": "Yb3+", "free": "B20"}', "'free' must be a list"),
])
def test_errors_name_the_place(text, message, tmp_path):
    path = tmp_path / "bad.txt"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message) as error:
        load_problem(path)
    assert "bad.txt" in str(error.value)


def test_commas_followed_by_a_blank_separate_levels():
    p = parse_problem("ion Yb3+\n[levels]\n2F7/2: 0, 12.5, -, 31")
    assert p.levels == {"2F7/2": [0, 12.5, None, 31]}


def test_a_level_fit_refuses_a_field():
    p = parse_problem("ion Yb3+\nbasis multiplet\nfield 0 0 8\n[parameters]\nB20 400 free\n"
                      "[levels]\n2F7/2: 0 40 120 240")
    with pytest.raises(ValueError, match="zero field.*starkfield.fit.infield"):
        p.level_fit()
    p.field = [0, 0, 0]
    assert p.level_fit() is not None


def test_a_changed_entry_is_used_by_the_next_solve():
    p = parse_problem("ion Yb3+\nbasis multiplet\n[parameters]\nzeta 2376\nB20 300")
    assert p.solve().degeneracy.sum() == 8
    assert p.hamiltonian is p.hamiltonian                   # kept while nothing changes
    p.ion = "Er3+"
    assert p.solve().degeneracy.sum() == 16                 # 2J + 1 of 4I15/2
    p.multiplet = "4I13/2"
    assert p.solve().degeneracy.sum() == 14
    p.basis, p.multiplet = "term", None
    assert p.solve().degeneracy.sum() == 52                 # 4I
    p.group = "D2d"
    assert p.hamiltonian.group.name == "D2d"
    p.group, p.setting = "C2v", None
    assert p.hamiltonian.group.name == "C2v"
    p.truncate = 100.0
    assert p.hamiltonian.truncate == 100.0 and p.solve().degeneracy.sum() == 16


def test_circular_ties():
    p = parse_problem("ion Yb3+\n[parameters]\nB20 = 2 B40\nB40 = 0.5 B20")
    with pytest.raises(ValueError, match="circular"):
        p.params()


@pytest.mark.parametrize("zero, used", [("0", "ground"), ("0+-0.5", "common")])
def test_offset_of_a_problem_file(zero, used):
    """The file says "auto" unless it says otherwise; LevelFit decides."""
    text = (f"ion Yb3+\nbasis multiplet\ngroup D2d\n[parameters]\nB20 400 free\n"
            f"[levels]\n2F7/2: {zero} 231 396 491\n")
    p = parse_problem(text)
    assert p.offset == "auto" == p.to_dict()["offset"]
    assert p.level_fit().problem.offset == used
    again = parse_problem(json.dumps(p.to_dict()))
    assert again.level_fit().problem.offset == used
    given = parse_problem("offset multiplet\n" + text)
    assert given.offset == "multiplet" == given.level_fit().problem.offset


def test_level_fit_gets_the_problem(monkeypatch):
    """The arguments of LevelFit, seen by a stand-in."""
    stub = ModuleType("starkfield.fit.levels")
    stub.LevelFit = lambda ion, levels, group, **options: (ion.name, levels, group.name, options)
    monkeypatch.setitem(sys.modules, "starkfield.fit.levels", stub)
    p = parse_problem(TEXT)
    p.field = None                                          # level fits are done at zero field
    ion, levels, group, options = p.level_fit()
    assert (ion, group, levels) == ("Yb3+", "D2d", p.levels)
    assert options["fixed"] == {"zeta": pytest.approx(360 * MEV)}
    assert options["free"] == ["B20", "B40"] and options["ties"] == p.ties
    assert options["bounds"]["B40"] == tuple(p.bounds["B40"]) and options["offset"] == "auto"
    with pytest.raises(ValueError, match="needs observed levels"):
        parse_problem("ion Yb3+").level_fit()


# ---------------------------------------------------------------- results

def test_results(tmp_path):
    class Result:
        def to_dict(self):
            return {"x": np.arange(3), "chi2": np.float64(2.5), "error": float("nan"),
                    "ok": np.bool_(True), "sets": {"a": (1, 2)}}

    path = tmp_path / "result.json"
    save_result(Result(), path)
    assert load_result(path) == {"x": [0, 1, 2], "chi2": 2.5, "error": None, "ok": True,
                                 "sets": {"a": [1, 2]}}
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        save_result({"x": 1}, path)
    assert path.read_bytes() == before
    save_result({"x": 1}, path, overwrite=True)
    assert load_result(path) == {"x": 1}
    save_problem(parse_problem("ion Yb3+"), tmp_path / "p.json")
    with pytest.raises(ValueError, match="not a starkfield result"):
        load_result(tmp_path / "p.json")


@pytest.mark.parametrize("overwrite", [False, True])
def test_a_failed_write_keeps_what_was_there(tmp_path, overwrite):
    path = tmp_path / "result.json"
    if overwrite:
        path.write_text("old")
    with pytest.raises(UnicodeEncodeError):                     # half a surrogate pair
        save_result({"a": "\ud800"}, path, overwrite=overwrite)
    assert [p.name for p in tmp_path.iterdir()] == (["result.json"] if overwrite else [])
    assert not overwrite or path.read_text() == "old"


@pytest.mark.parametrize("overwrite", [False, True])
def test_a_write_error_names_the_file(tmp_path, overwrite):
    path = tmp_path / "no such folder" / "a.txt"
    with pytest.raises(FileNotFoundError) as error:
        write_text("x", path, overwrite)
    assert error.value.filename == str(path)


# ---------------------------------------------------------------- spectra

@pytest.mark.parametrize("text", [
    "# E I dI\n1.5 10 1\n2.5 20 2\n\n3.5 30 3\n",
    "E,I,dI\n1.5,10,1\n2.5,20,2\n3.5,30,3\n",
    "Energy\tI\tdI\n1.5\t10\t1\n2.5\t20\t2\n3.5\t30\t3\n",
    "1,5;10;1\n2,5;20;2\n3,5;30;3\n",
    "1,5 10 1\n2,5 20 2\n3,5 30 3\n",
    "1.5, 10, 1,\n2.5, 20, 2,\n3.5, 30, 3,\n",
    "\ufeff! VAX style\n  1.5E+00  1.0E1  1\n  2.5E+00  2.0E1  2\n  3.5E+00  3.0E1  3",
])
def test_read_columns(tmp_path, text):
    path = tmp_path / "data.txt"
    path.write_text(text, encoding="utf-8")
    x, y, error = read_columns(path)
    assert x.tolist() == [1.5, 2.5, 3.5] and y.tolist() == [10, 20, 30]
    assert error.tolist() == [1, 2, 3]
    assert read_columns(path, window=(2, 3)).tolist() == [[2.5], [20], [2]]
    assert read_columns(path, columns=(1, 0)).tolist() == [[10, 20, 30], [1.5, 2.5, 3.5]]


@pytest.mark.parametrize("text", [
    "Energy;I (arb.)\n1,5;10\n2,5;20\n", "E (eV)\tI (a.u.)\n1,5\t10\n2,5\t20\n",
    "x y (a.u.)\n1,5 10\n2,5 20\n",
])
def test_a_dot_in_the_header_does_not_set_the_decimal_sign(tmp_path, text):
    path = tmp_path / "data.txt"
    path.write_text(text, encoding="utf-8")
    assert read_columns(path).tolist() == [[1.5, 2.5], [10, 20]]


@pytest.mark.parametrize("text, message", [
    ("1 2\n3 4 5\n", "line 2: 3 columns"), ("1 2\n3 x\n", "line 2: not a row"),
    ("only words\n", "no numbers"), ("1 2 3 4 5\n", "choose some"), ("1\n2\n", "choose some"),
    ("1 2\n3 4\n", "no data between"),
])
def test_read_columns_errors(tmp_path, text, message):
    path = tmp_path / "data.txt"
    path.write_text(text)
    with pytest.raises(ValueError, match=message):
        read_columns(path, window=(50, 60))


def test_read_map(tmp_path):
    x, y = np.array([0.5, 1.0, 1.5]), np.array([-1.0, 4.0])
    z = np.array([[1, 2, 3], [4, 5, 6.5]])
    long, matrix = tmp_path / "long.txt", tmp_path / "matrix.txt"
    points = [(a, b, z[j, i]) for i, a in enumerate(x) for j, b in enumerate(y)]
    np.savetxt(long, points[::-1])
    np.savetxt(matrix, np.vstack([np.r_[0, x], np.c_[y, z]]), delimiter=",")
    for got in (read_map(long), read_map(matrix, layout="matrix")):
        assert all(a == pytest.approx(b) for a, b in zip(got, (x, y, z)))
    np.savetxt(long, points[1:])
    assert np.isnan(read_map(long)[2][0, 0])
    np.savetxt(long, points + points[:1])
    with pytest.raises(ValueError, match="twice"):
        read_map(long)


def test_a_map_that_is_no_grid_is_refused(tmp_path, monkeypatch):
    path = tmp_path / "map.txt"
    np.savetxt(path, np.c_[np.arange(10), np.arange(10), np.ones(10)])
    assert read_map(path)[2].shape == (10, 10)                  # ten places per row: still read
    np.savetxt(path, np.c_[np.arange(30), np.arange(30), np.ones(30)])
    monkeypatch.setattr(np, "full", lambda *a, **k: pytest.fail("the grid was allocated"))
    with pytest.raises(ValueError, match="30 points would need a grid of 30 x 30"):
        read_map(path)


def test_background():
    points = [(3, 2.0), (0, 1.0), (1, 2.0)]
    assert background([-1, 0.5, 2, 9], points) == pytest.approx([1, 1.5, 2, 2])
    x = np.linspace(0, 3, 7)
    straight = [(a, 3 * a - 1) for a in (0, 1, 2.5, 3)]
    assert background(x, straight, "spline") == pytest.approx(3 * x - 1)
    curved = background([0, 1, 3, 5], points, "spline")
    assert curved == pytest.approx([1, 2, 2, 2])                      # through the points
    with pytest.raises(ValueError, match="same x"):
        background(x, [(1, 1), (1, 2)])
