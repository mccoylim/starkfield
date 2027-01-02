"""Every question the package asks: each answer, given exactly as its "give" says, must be taken,
so that the same answer is not asked for again. Commands are started as processes."""
import json
import re
import shlex
from pathlib import Path

import pytest
from test_headless import document, guide_files, question, sf

import starkfield
from starkfield import io as files

#: what a program types where "give" says VALUE
VALUES = {"temperature": 5, "T": 5, "B": 1, "resolution": 2, "directions": "z", "upper": "2F5/2",
          "frequency": 9.6, "n": 6, "rmax": 3, "gain": 2, "ion": "Yb3+", "Ei": 30,
          "diamagnetic.field": 1000, "sigma": 0.01, "mass": 10, "molar_mass": 300, "ions": 1,
          "charge": -2, "background_zeros": "missing", "Q_min": 0.5, "Q_max": 3.5,
          "E_step": 1}
MOMENT = "T (K),Moment Value\n" + "".join(f"{t},{2 / t}\n" for t in range(2, 12))


def recipe(kind, columns, **more):
    return json.dumps({"recipe": 1, "kind": kind, "columns": columns, **more})


def chi_recipe(*steps_, **more):
    return recipe("susceptibility", {"T": "T", "chi": "Moment Value"},
                  steps=list(steps_), **more)


def cif(charged: bool) -> str:
    y, o = ("Yb3+", "O2-") if charged else ("Yb", "O")
    rows = [f"Yb1 {y} 0 0 0"]
    for i, (a, s) in enumerate([(a, s) for a in range(3) for s in (1, -1)]):
        f = [0.0, 0.0, 0.0]
        f[a] = s * (0.22 if a < 2 else 0.25)
        rows.append(f"O{i + 1} {o} " + " ".join(f"{v:g}" for v in f))
    return ("data_t\n" + "".join(f"_cell_length_{x} 10\n" for x in "abc")
            + "loop_\n_atom_site_label\n_atom_site_type_symbol\n_atom_site_fract_x\n"
            "_atom_site_fract_y\n_atom_site_fract_z\n" + "\n".join(rows) + "\n")


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    path = tmp_path_factory.mktemp("questions")
    parameters = files.template().split("[levels]")[0]
    written = dict(guide_files()) | {
        "yb.txt": files.template(), "toy.cif": cif(True), "bare.cif": cif(False),
        "moment.csv": MOMENT,                                   # a column without a unit
        "moment_unit.csv": MOMENT.replace("Moment Value", "Moment Value (mu_B)"),
        "field.csv": "T (K),B (T),M (mu_B)\n" + "".join(f"{t},1,{2 / t}\n" for t in range(2, 12)),
        "diamagnetic.json": recipe(
            "magnetization", {"T": "T", "B": "B", "M": "M"},
            steps=[{"step": "diamagnetic", "column": "M", "chi0": -1e-4, "chi0_unit": "emu/mol"}]),
        "susceptibility.json": chi_recipe(
            {"step": "susceptibility", "column": "Moment Value", "field": 1000}),
        "step_unit.json": chi_recipe(
            {"step": "susceptibility", "column": "Moment Value", "field": 1000,
             "field_unit": "Oe"}),
        "plain.json": chi_recipe(),                             # no unit for the recipe itself
        "asked.json": chi_recipe(units={"@chi": "ask?:chi_unit"}),
        "ei.json": recipe("neutron-spectrum", {"energy": "EN", "intensity": "CNTS"},
                          options={"T": 10, "Q": 1.5}),
        "kikf.json": recipe("neutron-spectrum", {"energy": "E", "intensity": "I"},
                            units={"E": "meV"},
                            options={"T": 10, "Q": 1.5, "Ei": 30, "ki_over_kf": "from-file"}),
        "kikf.csv": "E,I\n" + "".join(f"{e},{100 + e}\n" for e in range(5, 15)),
        "tas.dat": "ILL TAS data in the new ASCII format follow\nPOSQE: EN=1, UN=meV\n"
                   "PARAM: FX= 1., KFIX= 2.66\nDATA_:\n PNT EN CNTS\n"
                   + "".join(f"{i} {i + 4} {100 + i}\n" for i in range(1, 11)),
        "few.csv": "B (T),T (K),M (mu_B)\n1,2,0.6\n2,2,1.0\n",
        "few project.txt": parameters + '[data]\n"my set" few.csv vsm.json\n',
        "gain.json": recipe("magnetization", {"T": "T", "B": "B", "M": "M"},
                            steps=[{"step": "scale", "column": "M", "factor": "ask:gain"}]),
        "zeros.csv": "B (T),T (K),M (mu_B),err\n0.2,2,0,0\n1,2,0.62,0.01\n2,2,1.07,0.01\n",
        "background.csv": "B (T),M (mu_B),err\n0.2,0,0\n1,0.01,0.001\n2,0.02,0.001\n",
        "rebin.json": recipe("magnetization", {"B": "B", "M": "M", "T": "T", "sigma": "err"},
                             steps=[{"step": "rebin", "x": "B", "width": 0.5}]),
        "subtract.json": recipe(
            "magnetization", {"B": "B", "M": "M", "T": "T", "sigma": "err"},
            steps=[{"step": "subtract", "file": "background.csv", "x": "B", "y": "M",
                    "columns": {"x": "B", "y": "M", "sigma": "err"}}]),
        "two.csv": "T (K),C (J/(mol K)),angle (deg)\n" + "".join(
            f"{t},{0.1 * t + h},{h}\n" for h in (0, 1) for t in (2, 3, 4, 5, 6)),
        "heat.json": recipe("heat-capacity", {"T": "T", "C": "C"}),
        "words.csv": "T (K),C (J/(mol K)),sample\n" + "".join(
            f"{t},{0.1 * t + h},{word}\n" for h, word in enumerate("ab") for t in (2, 3, 4, 5, 6)),
        "cut.csv": "Q,E,I,dI\n" + "".join(
            f"{q},{e},{0 if e == 4 else e * q},{0 if e == 4 else 1}\n"
            for q in (1, 2, 3) for e in range(1, 9)),
    }
    for name, body in written.items():
        (path / name).write_text(body, encoding="utf-8")
    return path


def given(option: dict) -> list[str]:
    """The words of "give" with VALUE replaced."""
    name = option["name"]
    puts = iter((0, 100) if name == "window" else (VALUES.get(name),) * 2)
    return [word.replace("VALUE", str(next(puts))) if "VALUE" in word else word
            for word in shlex.split(option["give"])]


CASES = {
    "step field": ["data", "field.csv", "--recipe", "diamagnetic.json"],
    "step field unit": ["data", "moment_unit.csv", "--recipe", "susceptibility.json"],
    "unit a step needs": ["data", "moment.csv", "--recipe", "step_unit.json"],
    "unit the kind needs": ["data", "moment.csv", "--recipe", "plain.json"],
    "unit the recipe asks": ["data", "moment.csv", "--recipe", "asked.json"],
    "value the recipe asks": ["data", "field.csv", "--recipe", "gain.json"],
    "fixed Ei": ["data", "tas.dat", "--recipe", "ei.json"],
    "ki over kf": ["data", "kikf.csv", "--recipe", "kikf.json"],
    "zeros": ["data", "zeros.csv", "--recipe", "rebin.json"],
    "zeros of a background": ["data", "zeros.csv", "--recipe", "subtract.json"],
    "several curves": ["data", "two.csv", "--recipe", "heat.json"],
    "curves told by a word": ["data", "words.csv", "--recipe", "heat.json"],
    "all that a library recipe leaves open": ["data", "cut.csv", "--recipe", "neutron_cut"],
    "temperature": ["spectrum", "yb.txt", "--range", 0, 9, "--fwhm", 1],
    "values of a prediction": ["predict", "yb.txt", "--quantity", "magnetization"],
    "window": ["predict", "yb.txt", "--quantity", "absorption"],
    "ligands": ["charges", "toy.cif"],
    "site": ["charges", "bare.cif"],
    "ion": ["charges", "bare.cif", "--site", "Yb1", "--n", 6],
    "charges of a file without": ["charges", "bare.cif", "--site", "Yb1", "--ion", "Yb3+",
                                  "--n", 6],
    "new without charges": ["new", "--cif", "bare.cif", "--site", "Yb1", "--ion", "Yb3+"],
    "new without a site": ["new", "--cif", "bare.cif"],
    "new without an ion": ["new", "--cif", "bare.cif", "--site", "Yb1"],
    "unit of levels": ["new", "--ion", "Yb3+", "--levels", "0 231 396 491"],
    "unit and convention": ["new", "--ion", "Yb3+", "--group", "D2d", "--parameters", "B20=400"],
    "sigma": ["fit", "few project.txt", "--starts", 1],
}
#: an answer may here be followed by an error that is no question: an absorption spectrum also
#: needs intensity parameters
THEN_AN_ERROR = {"window"}
#: where the package makes a question, per module: a new one needs a case above (the tables of a
#: file have a test of their own)
SITES = {"_curves.py": 2, "_steps.py": 5, "cif.py": 1, "cli.py": 5, "fit/data.py": 1,
         "predict.py": 1, "prepare.py": 2, "readers/__init__.py": 1, "recipe.py": 6}


def test_no_question_without_a_case():
    source = Path(starkfield.__file__).parent
    found = {}
    for path in source.rglob("*.py"):
        made = len(re.findall(r"(?<!class )\bQuestion\((?!message: str)",
                              path.read_text(encoding="utf-8")))
        if made and path.name != "_question.py":
            found[path.relative_to(source).as_posix()] = made
    assert found == SITES


@pytest.mark.parametrize("case", CASES)
def test_every_answer_is_taken(folder, case):
    argv = CASES[case]
    asked = question(folder, *argv)
    for option in asked["options"]:
        done = sf(folder, *argv, *given(option), "--json")
        assert "Traceback" not in done.stderr, (option, done.stderr)
        out = json.loads(done.stdout)
        if done.returncode == 3:
            again = [o["give"] for o in out["error"]["options"]]
            assert option["give"] not in again, (option, out["error"]["message"])
        else:
            assert done.returncode in ((0, 1, 2) if case in THEN_AN_ERROR else (0, 1)), (
                option, done.stdout)


def answered(folder, argv):
    """Answer question after question until there is a result."""
    argv = list(argv)
    for _ in range(8):
        done = sf(folder, *argv, "--json")
        out = json.loads(done.stdout)
        if done.returncode != 3:
            assert done.returncode in (0, 1), (argv, out)
            return out
        firsts = {}
        for option in out["error"]["options"]:
            of = option["give"].split("=")[0] if option["name"] == "charge" else ""
            firsts.setdefault((option["name"], of), option)      # one answer each
        options = list(firsts.values())
        for either in ({"n", "rmax"}, {"curve", "ignore"}):     # one of the two
            if either <= {o["name"] for o in options}:
                options.remove(next(o for o in reversed(options) if o["name"] in either))
        argv += [word for option in options for word in given(option)]
    raise AssertionError(argv)


# an absorption spectrum also needs intensity parameters, which are no question yet
@pytest.mark.parametrize("case", [c for c in CASES if c not in ("fixed Ei", "sigma", "window")])
def test_the_answers_lead_to_a_result(folder, case):
    answered(folder, CASES[case])


def test_a_data_set_with_a_blank_in_its_name(folder):
    option = question(folder, "fit", "few project.txt", "--starts", 1)["options"][0]
    assert option["give"] == '--set "my set.sigma=VALUE"'


def test_an_oxide_is_offered_once(folder):
    options = question(folder, "new", "--cif", "bare.cif", "--site", "Yb1", "--ion",
                       "Yb3+")["options"]
    assert {(o["answer"], o["give"]) for o in options} >= {("-2", "--charge O=-2")}
    out = document(folder, "new", "--cif", "bare.cif", "--site", "Yb1", "--ion", "Yb3+",
                   "--charge", "O=-2", "--charge", "Yb=3", "-o", "start.json", "--json")
    assert out["problem"]["point_charges"] == out["problem"]["free"]


def test_the_table_of_a_file_with_several(folder):
    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.Workbook()
    book.active.title = "run 1"
    book.create_sheet("2")                                  # a label that reads as a number
    for sheet in book.worksheets:
        for row in [["T (K)", "C (J/(mol K))"], [2, 0.5], [3, 0.7], [4, 0.8], [5, 0.9]]:
            sheet.append(row)
    book.save(folder / "two.xlsx")
    (folder / "heat.json").write_text(recipe("heat-capacity", {"T": "T", "C": "C"}),
                                      encoding="utf-8")
    for argv in (["data", "two.xlsx", "--recipe", "heat.json"],
                 ["recipe", "new", "two.xlsx", "--kind", "heat-capacity"]):
        options = question(folder, *argv)["options"]
        assert [o["give"] for o in options] == ['--set "part=run 1"', "--set part=1"]
        for option in options:
            done = sf(folder, *argv, *given(option), "--json")
            assert done.returncode == 0, (option, done.stdout)
