"""What ``--json`` promises a program: one document, its claim, its errors and exit codes, the
schemas and the guide. Every command is started as a process."""
import json
import re
import shlex
import subprocess
import sys
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import pytest

from starkfield import cli, headless
from starkfield import io as files
from starkfield.cli import _parser
from starkfield.fit import _claims
from starkfield.fit.result import Optimality
from starkfield.recipe import Recipe, library
from starkfield.schema import schema

ROOT = Path(__file__).parents[1]
GUIDE = ROOT / "src" / "starkfield" / "data" / "guide"
HEADER = ["version", "starkfield", "claim", "warnings", "notes"]


def sf(folder, *argv, stdin=None):
    return subprocess.run([sys.executable, "-m", "starkfield", *map(str, argv)], cwd=folder,
                          input=stdin, capture_output=True, encoding="utf-8")


def document(folder, *argv, code=0, stdin=None):
    done = sf(folder, *argv, stdin=stdin)
    assert done.returncode == code, (argv, done.stdout, done.stderr)
    assert "Traceback" not in done.stderr, done.stderr
    return json.loads(done.stdout)                  # one document and nothing else


def guide_files() -> dict[str, str]:
    text = (GUIDE / "start.md").read_text(encoding="utf-8")
    return dict((name, body) for name, body in re.findall(r"```text file=(\S+)\n(.*?)```", text,
                                                          re.S))


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    path = tmp_path_factory.mktemp("headless")
    for name, body in guide_files().items():
        (path / name).write_text(body, encoding="utf-8")
    (path / "yb.txt").write_text(files.template(), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def fitted(folder):
    assert sf(folder, "fit", "yb.txt", "--starts", 4, "--json", "--out", "fit.json").returncode == 0
    return json.loads((folder / "fit.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- a check of a schema

_TYPE = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None),
         "number": (int, float), "integer": int}


def wrong(value, said: dict, where="$") -> list[str]:
    """What of JSON Schema these schemas use."""
    if "anyOf" in said:
        tried = [wrong(value, s, where) for s in said["anyOf"]]
        return [] if not all(tried) else [f"{where}: none of anyOf: {tried}"]
    if "const" in said:
        return [] if value == said["const"] else [f"{where}: not {said['const']!r}"]
    if "enum" in said:
        return [] if value in said["enum"] else [f"{where}: {value!r} not in {said['enum']}"]
    if "type" in said:
        kinds = said["type"] if isinstance(said["type"], list) else [said["type"]]
        if not any(isinstance(value, _TYPE[k]) and (k == "boolean" or not isinstance(value, bool))
                   for k in kinds):
            return [f"{where}: {value!r} is not {kinds}"]
    out = []
    if isinstance(value, dict):
        out += [f"{where}: {k} missing" for k in said.get("required", []) if k not in value]
        other = said.get("additionalProperties", {})
        for key, item in value.items():
            if key in said.get("properties", {}):
                out += wrong(item, said["properties"][key], f"{where}.{key}")
            elif other is False:
                out.append(f"{where}: unknown key {key}")
            else:
                out += wrong(item, other, f"{where}.{key}")
    if isinstance(value, list):
        for i, item in enumerate(value):
            out += wrong(item, said.get("items", {}), f"{where}[{i}]")
        if not said.get("minItems", 0) <= len(value) <= said.get("maxItems", len(value)):
            out.append(f"{where}: {len(value)} items")
    return out


# ---------------------------------------------------------------- documents

COMMANDS = {
    "levels": ["levels", "yb.txt"],
    "spectrum": ["spectrum", "yb.txt", "--range", 0, 80, "--fwhm", 2, "--temperature", 10],
    "symmetry": ["symmetry", "D2d", "--J", "7/2"],
    "conversion": ["convert", "A20=50", "--from", "ar"],
    "charges": ["charges", "toy.cif", "--n", 6],
    "new": ["new", "--cif", "toy.cif", "--site", "Yb1"],
    "data": ["data", "mh.csv", "--recipe", "vsm.json"],
    "prediction": ["predict", "yb.txt"],
    "cite": ["cite"],
    "guide": ["guide"],
    "report": ["report", "yb.txt", "--starts", 4, "--out", "rep", "--overwrite"],
}


@pytest.mark.parametrize("name", COMMANDS)
def test_document(folder, name):
    out = document(folder, *COMMANDS[name], "--json")
    assert out["format"] == f"starkfield-{name}" and out["version"] == 1
    head = [k for k in HEADER if k in out]
    assert list(out)[1:1 + len(head)] == head           # the claim before any value
    assert ("claim" in out) == (name not in ("cite", "guide"))
    if "claim" in out:
        assert list(out["claim"]) == list(headless.CLAIM) and out["claim"]["state_text"]
    named = set(re.findall(r"`([\w-]+)`", (GUIDE / "json.md").read_text(encoding="utf-8")))
    assert set(out) <= named | {"made_with", "format", "version"}, set(out) - named


def test_data_listing_keeps_its_format(folder):
    out = document(folder, "data", "mh.csv", "--json")
    assert out["document"] == "starkfield-data" and out["format"] == "text"
    assert list(out)[:4] == ["document", "version", "starkfield", "claim"]


def test_warnings_are_in_the_document_too(folder):
    done = sf(folder, "levels", "yb.txt", "--field", 0, 0, 150, "--json")
    assert "pulsed magnets" in done.stderr
    assert any("pulsed magnets" in w for w in json.loads(done.stdout)["warnings"])


def test_values_that_were_not_fitted(folder):
    claim = document(folder, "levels", "yb.txt", "--json")["claim"]
    assert claim["state"] == "start_values" and claim["determined"] is None
    assert "B20" in claim["state_text"]
    assert document(folder, "charges", "toy.cif", "--n", 6, "--json")["claim"]["state"] == (
        "estimate")


def test_fit_and_prediction_of_it(folder, fitted):
    assert list(fitted)[:7] == ["format", "version", "starkfield", "made_with", "claim",
                                "warnings", "notes"]
    assert list(fitted).index("claim") < list(fitted).index("result")
    assert fitted["claim"]["state"] == "single" and fitted["claim"]["determined"] is True
    assert files.load_result(folder / "fit.json") == fitted["result"]
    out = document(folder, "predict", "fit.json", "--json")
    assert out["claim"]["state"] == "single" and out["claim"]["determined"] is True
    text = (folder / "fit.json").read_text(encoding="utf-8")
    piped = document(folder, "predict", "-", "--json", stdin=text)
    assert piped["quantities"] == out["quantities"] and piped["claim"] == out["claim"]


def test_a_claim_that_is_not_good_exits_with_1(folder):
    """Two levels cannot fix four free parameters; the numbers are there, the claim says no."""
    few = files.template().split("[levels]")[0] + "[levels]\n2F7/2: 0 231 - -\n"
    (folder / "few.txt").write_text(few, encoding="utf-8")
    out = document(folder, "fit", "few.txt", "--starts", 2, "--json", code=1)
    assert out["claim"]["determined"] is False and out["claim"]["state"] in ("open", "failed")
    assert out["result"]["params"]                          # given, behind the claim
    (folder / "few.json").write_text(json.dumps(out), encoding="utf-8")
    assert document(folder, "predict", "few.json", "--json", code=1)["claim"] == out["claim"]
    assert sf(folder, "fit", "few.txt", "--starts", 2).returncode == 0     # text: as before


def test_standard_input(folder):
    text = files.template()
    for argv in (["levels", "-"], ["spectrum", "-", "--range", 0, 9, "--fwhm", 1, "--temperature",
                                   4], ["predict", "-"]):
        assert document(folder, *argv, "--json", stdin=text)["claim"]["state"] == "start_values"
    assert document(folder, "fit", "-", "--starts", 4, "--json", stdin=text)["claim"]["determined"]
    assert sf(folder, "levels", "-", stdin=text).stdout.startswith("level")
    assert document(folder, "report", "-", "--json", stdin=text,
                    code=2)["error"]["kind"] == "usage"
    bad = document(folder, "levels", "-", "--json", stdin="colour red", code=2)["error"]
    assert bad["kind"] == "data" and "standard input: line 1" in bad["message"]


# ---------------------------------------------------------------- errors and questions

@pytest.mark.parametrize("argv, kind, where", [
    (["levels"], "usage", "starkfield levels"),
    (["levels", "yb.txt", "--latex"], "usage", "starkfield levels"),
    (["nothing"], "usage", "starkfield"),
    (["levels", "none.txt"], "file", "none.txt"),
    (["convert", "B20=1", "B20=2"], "usage", "starkfield convert"),
    (["symmetry", "D7"], "data", ""),
    (["fit", "yb.txt", "--method", "lm", "--workers", 2], "usage", "starkfield fit"),
    (["fit", "yb.txt", "--starts", 0], "usage", "starkfield fit"),
    (["convert", "B20=1e308", "--unit-to", "GHz"], "data", ""),
    (["fit", "yb.txt", "--set", "zeros=counted"], "usage", "starkfield fit"),
    (["template", "--out", "yb.txt"], "file", "yb.txt"),
])
def test_errors(folder, argv, kind, where):
    done = sf(folder, *argv, "--json")
    assert done.returncode == 2 and "starkfield: error:" in done.stderr
    out = json.loads(done.stdout)
    assert out["format"] == "starkfield-error" and out["version"] == 1
    assert list(out["error"]) == ["kind", "message", "where", "options"]
    assert (out["error"]["kind"], out["error"]["where"]) == (kind, where), out["error"]
    assert out["error"]["message"] and kind in headless.KINDS


def test_a_fault_of_the_program_is_a_document_too(folder):
    """A command that is made to fail: "internal", the traceback on the standard error only."""
    code = ("import sys; from starkfield import cli; cli._cite = lambda args: 1 / 0; "
            "sys.exit(cli.main(['cite', '--json']))")
    done = subprocess.run([sys.executable, "-c", code], cwd=folder, capture_output=True,
                          encoding="utf-8")
    assert done.returncode == 2 and "Traceback" in done.stderr
    error = json.loads(done.stdout)["error"]
    assert error["kind"] == "internal" and "ZeroDivisionError" in error["message"]


def test_without_json_the_codes_are_as_before(folder):
    for argv, code in ((["levels"], 2), (["levels", "none.txt"], 1),
                       (["charges", "toy.cif"], 1), (["levels", "yb.txt"], 0)):
        done = sf(folder, *argv)
        assert done.returncode == code and "{" not in done.stdout


def question(folder, *argv):
    error = document(folder, *argv, "--json", code=3)["error"]
    assert error["kind"] == "question" and error["message"] and error["options"]
    assert all(list(o) == ["name", "answer", "means", "give"] for o in error["options"])
    return error


def test_questions_of_the_command_line(folder):
    asks = question(folder, "spectrum", "yb.txt", "--range", 0, 9, "--fwhm", 1)
    assert asks["options"][0]["name"] == "temperature"
    assert {o["name"] for o in question(folder, "charges", "toy.cif")["options"]} == {"n", "rmax"}
    asks = question(folder, "new", "--ion", "Yb3+", "--levels", "0 231 396 491")
    assert "cm^-1" in [o["answer"] for o in asks["options"]]
    assert {o["name"] for o in question(folder, "predict", "yb.txt", "--quantity",
                                        "magnetization")["options"]} == {"T", "B"}


ZEROS = "B (T),T (K),M (mu_B),err\n0.2,2,0,0\n1,2,0.62,0.01\n2,2,1.07,0.01\n3,2,1.36,0.01\n"
RECIPE = {"recipe": 1, "kind": "magnetization",
          "columns": {"B": "B", "M": "M", "T": "T", "sigma": "err"},
          "steps": [{"step": "rebin", "x": "B", "width": 0.5}]}


def test_the_zeros_question_and_its_answer(folder):
    (folder / "zeros.csv").write_text(ZEROS, encoding="utf-8")
    (folder / "rebin.json").write_text(json.dumps(RECIPE), encoding="utf-8")
    asks = question(folder, "data", "zeros.csv", "--recipe", "rebin.json")
    gives = {o["answer"]: o["give"] for o in asks["options"]}
    assert set(gives) == {"counted", "missing"}
    out = document(folder, "data", "zeros.csv", "--recipe", "rebin.json",
                   *shlex.split(gives["missing"]), "--json")
    assert out["points"] == 3

    project = files.template().split("[levels]")[0] + "[data]\nmh zeros.csv rebin.json\n"
    (folder / "project.txt").write_text(project, encoding="utf-8")
    asks = question(folder, "fit", "project.txt")
    assert asks["options"][0]["give"] == "--set mh.zeros=counted"
    done = sf(folder, "fit", "project.txt", *shlex.split(asks["options"][0]["give"]), "--starts", 1,
              "--max-seconds", 5, "--json")
    assert done.returncode in (0, 1), done.stdout
    out = json.loads(done.stdout)
    assert out["problem"]["data"][0]["recipe"]["options"]["zeros"] == "counted"


def test_the_curve_and_unit_questions(folder):
    rows = "".join(f"{t},{0.1 * t + h},{h}\n" for h in (0, 1) for t in (2, 3, 4, 5, 6))
    (folder / "two.csv").write_text("T (K),C (J/(mol K)),angle (deg)\n" + rows, encoding="utf-8")
    heat = {"recipe": 1, "kind": "heat-capacity", "columns": {"T": "T", "C": "C"}}
    (folder / "heat.json").write_text(json.dumps(heat), encoding="utf-8")
    asks = question(folder, "data", "two.csv", "--recipe", "heat.json")
    assert [(o["name"], o["answer"]) for o in asks["options"]] == [
        ("curve", "0"), ("curve", "1"), ("curve", "together"), ("ignore", "angle")]
    for option, points in zip(asks["options"], (5, 5, 10, 10)):
        out = document(folder, "data", "two.csv", "--recipe", "heat.json",
                       *shlex.split(option["give"]), "--json")
        assert out["points"] == points

    (folder / "bare.csv").write_text("B,T,M\n1,2,0.6\n2,2,1.0\n", encoding="utf-8")
    asks = question(folder, "data", "bare.csv", "--recipe", "vsm.json")
    assert asks["options"][0]["name"] == "units.B"
    assert asks["options"][0]["give"].startswith("--set units.B=")


def test_a_value_that_a_recipe_asks_for(folder):
    recipe = dict(RECIPE, steps=[{"step": "scale", "column": "M", "factor": "ask:gain"}])
    (folder / "gain.json").write_text(json.dumps(recipe), encoding="utf-8")
    asks = question(folder, "data", "mh.csv", "--recipe", "gain.json")
    assert asks["options"] == [{"name": "gain", "answer": None, "means": "gain",
                                "give": "--set gain=VALUE"}]


# ---------------------------------------------------------------- what trial users ran into

@pytest.fixture
def cut(tmp_path):
    """A powder map in long form: no unit on Q and E, zeros with error 0 at one energy."""
    rows = [f"{q},{e},{0 if e == 4 else e * q},{0 if e == 4 else 1}"
            for q in (1, 2, 3) for e in range(1, 9)]
    (tmp_path / "cut.csv").write_text("\n".join(["Q,E,I,dI", *rows]) + "\n", encoding="utf-8")
    return tmp_path


def test_one_document_lists_all_open_questions(cut):
    first = question(cut, "data", "cut.csv", "--recipe", "neutron_cut")
    needed = {"Q_min", "Q_max", "E_step", "T", "Ei", "energy_unit", "zeros"}
    assert {o["name"] for o in first["options"]} == needed
    values = {"Q_min": 0.5, "Q_max": 3.5, "E_step": 1, "T": 5, "Ei": 15}
    given = [w for n, v in values.items() for w in ("--set", f"{n}={v}")]
    second = question(cut, "data", "cut.csv", "--recipe", "neutron_cut", *given)
    assert {o["name"] for o in second["options"]} == {"energy_unit", "zeros"}
    out = document(cut, "data", "cut.csv", "--recipe", "neutron_cut", *given,
                   "--set", "energy_unit=meV", "--set", "zeros=missing", "--json")
    assert out["points"] > 0


def test_a_column_of_q_without_a_unit_is_not_called_unknown(cut):
    values = {"Q_min": 0.5, "Q_max": 3.5, "E_step": 1, "T": 5, "Ei": 15, "energy_unit": "meV"}
    given = [w for n, v in values.items() for w in ("--set", f"{n}={v}")]
    said = question(cut, "data", "cut.csv", "--recipe", "neutron_cut", *given)["message"]
    assert "The column 'Q' of |Q| states no unit" in said and "No column is known" not in said


def test_charges_and_radial_integrals_of_ones_own(folder):
    plain = document(folder, "charges", "toy.cif", "--n", 6, "--json")
    half = document(folder, "charges", "toy.cif", "--n", 6, "--charge", "O1=-1", "--charge",
                    "O2=-1", "--json")
    assert half["params"] != plain["params"] and half["claim"]["state"] == "estimate"
    own = document(folder, "charges", "toy.cif", "--n", 6, "--rk", 0.2, 0.1, 0.1, "--json")
    assert "as given" in own["radial_integrals"] and own["params"] != plain["params"]
    assert "point-charge estimate" in sf(folder, "charges", "toy.cif", "--n", 6).stdout.split("\n")[0]
    assert sf(folder, "charges", "toy.cif", "--n", 6, "--charge", "Xx=-2").returncode == 1
    text = (folder / "toy.cif").read_text(encoding="utf-8")
    bare = text.replace("_atom_type_oxidation_number\nYb3+ 3\nO2- -2", "").replace("O2-", "O")
    (folder / "bare.cif").write_text(bare.replace("loop_\n_atom_type_symbol\n\n", ""),
                                     encoding="utf-8")
    asked = question(folder, "charges", "bare.cif", "--site", "Yb1", "--n", 6, "--ion", "Yb3+")
    assert [o["give"] for o in asked["options"]] == ["--charge O=-2"]


def test_g_values_come_with_their_axes(folder):
    levels = document(folder, "levels", "yb.txt", "--json")["levels"]
    g = levels[0]["g"]
    assert [sorted(p) for p in g["principal"]] == [["axis", "value"]] * 3
    assert abs(g["parallel_axis"][2]) == pytest.approx(1)           # D2d: z is the unique axis
    values = [p["value"] for p in g["principal"]]
    assert sorted(values) == pytest.approx(sorted([g["parallel"], *[g["perpendicular"]] * 2]))
    assert not any("g" in entry for entry in
                   document(folder, "levels", "yb.txt", "--field", 0, 0, 1, "--json")["levels"])


def test_new_asks_at_once_and_takes_a_basis(folder):
    asked = question(folder, "new", "--ion", "Yb3+", "--parameters", "B20=1")
    assert {o["name"] for o in asked["options"]} == {"unit", "convention"}
    out = document(folder, "new", "--ion", "Er3+", "--group", "Oh", "--unit", "meV", "--basis",
                   "multiplet", "--levels", "4I15/2: 0 3 7", "--json")
    assert out["problem"]["basis"] == "multiplet" and not out["problem"].get("free_ion")


def test_units_of_a_fit_and_conversion_of_its_errors(folder, fitted):
    assert fitted["units"]["params"] == "cm^-1" and fitted["units"]["convention"] == "starkfield"
    errors = {n: e for n, e in fitted["result"]["errors"].items()
              if n.startswith("B") and e is not None}                   # zeta is not converted
    assert errors
    out = document(folder, "convert", "--result", "fit.json", "--unit-to", "meV", "--json")
    assert out["claim"] == fitted["claim"]
    for name, error in errors.items():
        assert out["errors"][name] == pytest.approx(error / 8.065544, rel=1e-6)
        assert out["params"][name] == pytest.approx(fitted["result"]["params"][name] / 8.065544,
                                                    rel=1e-6)
    carnall = document(folder, "convert", "--result", "fit.json", "--to", "carnall", "--json")
    assert sorted(carnall["errors"].values()) == pytest.approx(sorted(errors.values()))
    stevens = document(folder, "convert", "--result", "fit.json", "--to", "stevens", "--json")
    assert stevens["errors"]
    for name, error in stevens["errors"].items():      # linear: the same factor as the value
        ours = name.replace("-", "")
        factor = stevens["params"][name] / fitted["result"]["params"][ours]
        assert error == pytest.approx(abs(factor) * errors[ours], rel=1e-6)
    assert " +- " in sf(folder, "convert", "--result", "fit.json").stdout
    text = sf(folder, "fit", "yb.txt", "--starts", 4).stdout
    assert "Units: parameters" in text and "sigma =" in text
    assert "B^k_-q = (-1)^q conj(B^k_q)" in sf(folder, "convert", "-h").stdout


# ---------------------------------------------------------------- schemas

def test_project_schema_and_reader_agree(folder):
    said = schema("project")
    assert set(said["properties"]) == {"format", "version", "unit", "convention"} | {
        f.name for f in fields(files.Problem)}
    good = files.parse_problem(files.template()).to_dict()
    assert wrong(good, said) == []
    for key in said["properties"]:
        if key in ("format", "version"):
            continue
        bad = good | {key: 17 if key not in ("sigma", "k", "temperature", "truncate") else "a"}
        assert wrong(bad, said), key
        with pytest.raises(ValueError):
            files.parse_problem(json.dumps(bad))
    for key in ("unit", "basis", "offset"):             # what the schema allows is read
        for value in said["properties"][key]["enum"]:
            bare = {"ion": "Yb3+", "basis": "multiplet", key: value}
            files.parse_problem(json.dumps(bare))
    assert wrong(good | {"colour": 1}, said)


def test_recipe_schema(folder):
    said = schema("recipe")
    assert set(said["properties"]) == {"recipe"} | {f.name for f in fields(Recipe)}
    for path in library().values():
        assert wrong(Recipe.load(path).to_dict(), said) == [], path.name
    bad = dict(RECIPE, steps=[{"step": "rebin", "colour": 1}])
    assert wrong(bad, said)
    with pytest.raises(ValueError):
        Recipe.from_dict(bad)


def test_result_schema(folder, fitted):
    said = schema("result")
    assert wrong(fitted, said) == []
    keys = set(said["properties"]["result"]["properties"])
    level = document(folder, "fit", "yb.txt", "--starts", 2, "--method", "stages", "--json")
    assert level["claim"]["state"] == "level_fit" and level["claim"]["determined"] is None
    assert wrong(level, said) == []
    assert set(fitted["result"]) | set(level["result"]) <= keys
    assert keys - set(fitted["result"]) <= {"offset", "estimates", "local_because",
                                                   "sigma_doubted"}                      # if so
    assert document(folder, "schema", "result", "--json") == said


# ---------------------------------------------------------------- the guide

def test_guide_is_short_and_its_topics_exist(folder):
    assert len((GUIDE / "start.md").read_text(encoding="utf-8").split()) < 1500
    assert sorted(p.stem for p in GUIDE.glob("*.md")) == sorted(headless.TOPICS)
    for topic in headless.TOPICS:
        assert sf(folder, "guide", topic).stdout.startswith("# ")
    for state in ("single", "local", "several", "open", "unfinished", "failed", "level_fit",
                  "calculated", "start_values", "estimate", "start", "read", "exact"):
        assert f"`{state}`" in (GUIDE / "start.md").read_text(encoding="utf-8")


def python_guide() -> tuple[str, list[str]]:
    """(the words of the page, its examples)"""
    parts = re.split(r"```python\n(.*?)```\n", (GUIDE / "python.md").read_text(encoding="utf-8"),
                     flags=re.S)
    return " ".join(parts[::2]), parts[1::2]


def test_python_guide_is_short_and_shows_every_call():
    words, blocks = python_guide()
    assert len(words.split()) < 1200
    calls = re.findall(r"^\| [^|]+ \| ([^|]+) \|", words, re.M)[1:]          # without the head
    assert len(calls) == len(blocks)
    for cell, block in zip(calls, blocks):             # one example for each line, in its order
        for name in re.findall(r"`([\w.]+)`", cell):
            assert name.split(".")[-1] in block, (name, block)


@pytest.mark.parametrize("block", range(len(python_guide()[1])))
def test_python_guide_example_runs(tmp_path, block):
    done = subprocess.run([sys.executable, "-c", python_guide()[1][block]], cwd=tmp_path,
                          capture_output=True, encoding="utf-8")
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip()                                          # it prints its result


@pytest.mark.slow
def test_every_command_of_the_guide_runs(tmp_path):
    text = (GUIDE / "start.md").read_text(encoding="utf-8")
    for name, body in guide_files().items():
        (tmp_path / name).write_text(body, encoding="utf-8")
    lines = [shlex.split(line)[1:] for block in re.findall(r"```sh\n(.*?)```", text, re.S)
             for line in block.splitlines() if line.startswith("starkfield ")]
    known = _parser(False)._subparsers._group_actions[0].choices
    assert {words[0] for words in lines} == set(known) - {"gui", "mcp"}      # both are servers
    for words in lines:
        done = sf(tmp_path, *words)
        assert done.returncode == 0, (words, done.stdout[-500:], done.stderr)
        if "--json" in words and done.stdout:           # with --out it is in the file
            json.loads(done.stdout)


# ---------------------------------------------------------------- what a critic ran into

def test_conversion_passes_on_what_the_fit_said(folder, fitted):
    record = json.loads(json.dumps(fitted))
    params = record["result"]["params"]
    record["claim"]["misfit"] = {"mh": 2.5}
    record["result"]["warnings"] = ["look at the residuals"]
    record["result"]["solutions"] = [{"params": params, "chi2": 1.0},
                                     {"params": params | {"B44": -params["B44"]}, "chi2": 2.0}]
    text = json.dumps(record)
    out = document(folder, "convert", "--result", "-", "--json", stdin=text, code=1
                   if record["claim"]["determined"] is False else 0)
    assert out["claim"] == record["claim"] and "look at the residuals" in out["warnings"]
    assert out["other_solutions"][0]["params"]["B44"] == pytest.approx(-params["B44"])
    assert "2 solutions" in " ".join(out["notes"])
    said = sf(folder, "convert", "--result", "-", stdin=text).stdout
    for part in ("# misfit: the model misses mh by a factor 2.5", "# warning: look at",
                 "(scaled +- ", "# solution 2, chi2 = 2; the file has no errors for it"):
        assert part in said, said
    damaged = '{"format": "starkfield-result", "version": 1, "result": {}}'
    error = document(folder, "convert", "--result", "-", "--json", stdin=damaged, code=2)["error"]
    assert error["kind"] == "data" and "damaged" in error["message"]


def test_point_charges_stay_an_estimate(folder):
    out = document(folder, "new", "--cif", "toy.cif", "--site", "Yb1", "-o", "charges.json",
                   "--overwrite", "--json")
    assert out["problem"]["point_charges"] == out["problem"]["free"]
    assert not wrong(out["problem"], schema("project"))
    for argv in (["levels", "charges.json"], ["predict", "charges.json"],
                 ["spectrum", "charges.json", "--range", 0, 9, "--fwhm", 1, "--temperature", 4]):
        said = document(folder, *argv, "--json")
        assert said["claim"]["state"] == "estimate", argv
        assert any("point-charge" in w for w in said["warnings"])
    assert "point-charge" in sf(folder, "levels", "charges.json").stderr
    kept = files.load_problem(folder / "charges.json")
    assert kept.point_charges == kept.free

    from starkfield.gui.state import Session
    session = Session()
    session.open(folder / "charges.json")
    first, second = kept.point_charges[:2]
    session.set_value(first, 123.0)
    assert first not in session.doc["point_charges"] and second in session.doc["point_charges"]
    session.use_as_start({n: kept.parameters[n] for n in kept.free})
    assert "point_charges" not in session.doc


def test_what_the_calculation_leaves_out_is_said(folder):
    assert "left out" not in document(folder, "levels", "yb.txt", "--json")["claim"]["grade"]
    (folder / "one.txt").write_text("ion Yb3+\nbasis multiplet\ngroup D2d\n[parameters]\n"
                                    "B20 400\n", encoding="utf-8")
    grade = document(folder, "levels", "one.txt", "--json")["claim"]["grade"]
    assert "J multiplets" in grade


def test_a_parameter_at_a_bound_is_said(folder):
    text = files.template().replace("B60   -23", "B60   -5 free -10 0")
    (folder / "bound.txt").write_text(text, encoding="utf-8")
    out = document(folder, "fit", "bound.txt", "--starts", 4, "--json", code=1)
    assert out["claim"]["at_bound"] == ["B60"] and out["claim"]["determined"] is False
    assert "B60 at a bound" in out["claim"]["grade"] and out["result"]["errors"]["B60"] is None
    (folder / "bound.json").write_text(json.dumps(out), encoding="utf-8")
    assert document(folder, "predict", "bound.json", "--json", code=1)["claim"] == out["claim"]


def test_held_point_charge_values_are_said_wherever_the_fit_goes(folder):
    project = document(folder, "new", "--cif", "toy.cif", "--site", "Yb1", "-o", "held.json",
                       "--overwrite", "--json")["problem"]
    assert project["version"] == 3
    levels = document(folder, "levels", "held.json", "--json")["levels"]
    free, held = project["free"][:1], project["point_charges"][1:]
    project |= {"free": free, "levels": [x["energy"] for x in levels[:4]]}
    (folder / "held.json").write_text(json.dumps(project), encoding="utf-8")
    said = "not fitted but held at point-charge estimates"

    out = document(folder, "fit", "held.json", "--starts", 2, "--json", code=1)
    assert out["claim"]["determined"] is False and out["claim"]["estimates"] == held
    assert said in out["claim"]["state_text"] and held[0] in out["claim"]["grade"]
    assert out["result"]["estimates"] == held and not wrong(out, schema("result"))
    assert said in sf(folder, "fit", "held.json", "--starts", 2).stdout

    (folder / "held_fit.json").write_text(json.dumps(out), encoding="utf-8")
    predicted = document(folder, "predict", "held_fit.json", "--json", code=1)
    assert predicted["claim"] == out["claim"]
    assert any(said in w for w in predicted["warnings"])
    assert said in sf(folder, "predict", "held_fit.json").stdout

    report = document(folder, "report", "held.json", "--out", "held_report", "--overwrite",
                      "--json", code=1)
    assert report["claim"]["determined"] is False and said in report["claim"]["state_text"]
    assert said in (folder / "held_report" / "report.html").read_text(encoding="utf-8")

    from starkfield.gui.state import Session, claim, messages, tone
    _, result = files.run_fit(files.load_problem(folder / "held.json"))
    assert said in claim(result)[1] and tone(result)[0] == "warn" and not result.determined
    assert not any(said in w for w in messages(result)[0])          # once, not twice
    session = Session()
    session.open(folder / "held.json")
    session.use_as_start(result.params)
    assert session.doc["point_charges"] == held                     # only what was free goes


def test_a_project_without_point_charges_keeps_its_version():
    text = '{"ion": "Yb3+", "basis": "multiplet", "parameters": {"B20": 400}%s}'
    plain = files.parse_problem(text % "").to_dict()
    assert plain["version"] == 1 and "point_charges" not in plain
    marked = files.parse_problem(text % ', "point_charges": ["B20"]').to_dict()
    assert marked["version"] == 3 and not wrong(marked, schema("project"))
    assert files.parse_problem(json.dumps(marked)).point_charges == ["B20"]
    with pytest.raises(ValueError, match="version 4 of the problem format is not supported"):
        files.parse_problem(text % ', "version": 4')


def test_one_number_as_g_is_refused_by_loader_and_schema():
    project = {"ion": "Yb3+", "levels": [{"energy": 0, "g": 2.0, "g_sigma": 0.1}]}
    assert wrong(project, schema("project"))
    with pytest.raises(ValueError, match="g of a level: 2.0 is one number"):
        files.parse_problem(json.dumps(project))


def test_a_recipe_with_a_column_to_choose(folder):
    (folder / "odd.csv").write_text("p,q\n1,2\n2,3\n3,5\n4,6\n", encoding="utf-8")
    argv = ["recipe", "new", "odd.csv", "--kind", "magnetization"]
    out = document(folder, *argv, "--json", "--out", "odd.json", "--overwrite", code=3)
    assert out["of"] == "starkfield-recipe" and out["to_choose"]
    assert any("CHOOSE a column" in n for n in out["notes"])
    assert "?" in document(folder, *argv, "--json", code=3)["columns"].values()
    assert sf(folder, *argv).returncode == 0                      # without --json as before


def test_a_negative_seed_and_a_damaged_result(folder, fitted):
    error = document(folder, "fit", "yb.txt", "--seed", -3, "--json", code=2)["error"]
    assert error["kind"] == "usage" and "not a seed" in error["message"]
    for damage in ({"result": {k: v for k, v in fitted["result"].items() if k != "solutions"}
                              | {"state": "several"}},
                   {"problem": "x"}, {"result": []}):
        text = json.dumps(fitted | damage)
        error = document(folder, "predict", "-", "--json", stdin=text, code=2)["error"]
        assert error["kind"] == "data" and "not a complete result file" in error["message"], damage


def test_which_local_fits_exit_with_0(folder):
    from starkfield.fit._claims import _LOCAL
    for why, text in _LOCAL.items():
        claim = headless.claim("local", "x", "", False, local_because=why)
        assert headless.exit_code(claim) == (why in ("time", "few")), why
        old = headless.record_claim({"state": "local", "state_text": f"Fixed; {text}."})
        assert _LOCAL[old["local_because"]] == text                  # a file of 1.6
    for more in ({"at_bound": ["B20"]}, {"estimates": ["B40"]}):
        asked = headless.claim("local", "x", "", False, local_because="one", **more)
        assert headless.exit_code(asked) == 1, more
    doubted = headless.claim("local", "x", "", False, local_because="doubt")
    assert headless.exit_code(doubted) == 1     # the search was asked to vouch for it, and cannot
    one = document(folder, "fit", "yb.txt", "--starts", 1, "--json")
    assert one["claim"]["local_because"] == one["result"]["local_because"] == "one"


def test_with_out_the_claim_is_still_printed(folder):
    out = document(folder, "levels", "yb.txt", "--json", "--out", "levels.json", "--overwrite")
    whole = json.loads((folder / "levels.json").read_text(encoding="utf-8"))
    assert out["format"] == "starkfield-written" and out["of"] == "starkfield-levels"
    assert out["claim"] == whole["claim"] and out["files"] == ["levels.json"]
    assert "levels" not in out


def test_a_broken_recipe_is_named(folder):
    (folder / "torn.json").write_text('{"recipe": 1,', encoding="utf-8")
    (folder / "odd.json").write_text('{"recipe": 1, "kind": "none"}', encoding="utf-8")
    listed = document(folder, "recipe", "list", "--json")
    assert set(listed[".broken"]) >= {"torn", "odd"} and "odd" not in listed
    (folder / "torn.json").unlink()
    (folder / "odd.json").unlink()


@pytest.mark.parametrize("more, code", [([], 1), (["--json"], 2)])
def test_a_closed_pipe(folder, more, code):
    run = subprocess.Popen([sys.executable, "-m", "starkfield", "levels", "yb.txt", *more],
                           cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    run.stdout.close()                                   # before anything is written
    said = run.stderr.read().decode()
    assert run.wait() == code and "Traceback" not in said and "Exception" not in said, said


def test_the_guide_is_found_from_python():
    """Where a language model looks first: the docstring and dir() of the package."""
    import starkfield
    assert "starkfield.guide()" in starkfield.__doc__.split("\n\n")[1]
    assert "guide" in dir(starkfield)
    for topic in headless.TOPICS:
        assert starkfield.guide(topic).startswith("# ")
    with pytest.raises(ValueError, match="start, json, files, conventions, python"):
        starkfield.guide("fits")


# ---------------------------------------------------------------- what a trial of small models met

def test_levels_of_a_result_file(folder, fitted):
    out = document(folder, "levels", "fit.json", "--json")
    assert out["claim"] == fitted["claim"]                  # the state of the fit goes with them
    assert out["params"]["B20"] == pytest.approx(fitted["result"]["params"]["B20"])
    assert out["params"]["zeta"] == pytest.approx(fitted["result"]["params"]["zeta"])
    table = [row["calculated"] for row in fitted["result"]["table"]]
    found = [row["energy"] for row in out["levels"]]
    assert all(min(abs(e - c) for e in found) < 0.01 for c in table if c > 1)
    text = sf(folder, "levels", "-", stdin=json.dumps(fitted))
    assert text.returncode == 0 and f"# of the fit in -: {fitted['claim']['state']}." in text.stdout
    record = json.loads(json.dumps(fitted))
    record["claim"] |= {"determined": False, "misfit": {"levels": 7.0}}
    params = record["result"]["params"]
    record["result"]["solutions"] = [{"params": params}, {"params": params}]
    out = document(folder, "levels", "-", "--json", stdin=json.dumps(record), code=1)
    assert out["claim"] == record["claim"] and "2 solutions" in " ".join(out["notes"])


def test_levels_before_the_fit_say_what_to_do(folder):
    text = "ion Yb3+\nbasis multiplet\ngroup D2d\n[parameters]\nB20 free\n"
    said = document(folder, "levels", "-", "--json", stdin=text, code=2)["error"]["message"]
    assert "no value for B20" in said and "starkfield fit" in said and "start value" in said


def test_a_warning_of_size_says_when_it_judges_a_start_value(folder):
    text = "ion Yb3+\nbasis multiplet\ngroup D2d\n[parameters]\nB20 7e4 free\nB40 100\n"
    out = document(folder, "levels", "-", "--json", stdin=text)
    assert [w for w in out["warnings"] if w.startswith("the start value B20 = ")]
    out = document(folder, "levels", "-", "--json", stdin=text.replace(" free", ""))
    assert [w for w in out["warnings"] if w.startswith("B20 = ")]


@pytest.mark.parametrize("said", ["", "Unable to allocate 2.38 GiB"])
def test_too_little_memory_says_what_to_do(said, monkeypatch, capsys):
    def full(args):
        raise MemoryError(said) if said else MemoryError
    monkeypatch.setattr(cli, "_symmetry", full)
    assert cli.main(["symmetry", "D2d", "--json"]) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["kind"] == "usage" and "ask for less" in error["message"] and said in error["message"]


@pytest.mark.parametrize("searched, cut", [("time", True), ("none", False), ("start", False)])
def test_an_open_fit_that_the_clock_ended_says_so(searched, cut):
    result = SimpleNamespace(state="open", misfit={})
    text = _claims.state_text(result, searched, "B20 is not determined.")
    assert ("The time limit ended the search" in text) is cut


def test_predict_keeps_the_warnings_at_the_top_of_a_result_file(folder, fitted):
    record = json.loads(json.dumps(fitted))
    record["warnings"] = ["said at the top", "said twice"]
    record["result"]["warnings"] = ["said twice", "of the result"]
    out = document(folder, "predict", "-", "--json", stdin=json.dumps(record))
    assert out["warnings"] == ["said at the top", "said twice", "of the result"]
    (folder / "warned.json").write_text(json.dumps(record), encoding="utf-8")
    text = sf(folder, "predict", "warned.json").stdout
    assert all(text.count(f"Warning: {w}") == 1 for w in out["warnings"]), text


def test_what_the_numbers_of_a_fit_leave_out_is_said(folder, fitted):
    bare, mixing = "have no error bars", "J mixing"
    assert [n for n in document(folder, "levels", "fit.json", "--json")["notes"]
            if bare in n and "predict FILE" in n]
    assert bare in sf(folder, "levels", "fit.json").stdout
    assert not any(bare in n for n in document(folder, "levels", "yb.txt", "--json")["notes"])
    level = fitted | {"fitted_by": "the level fit"}         # of which predict gives nothing
    notes = document(folder, "levels", "-", "--json", stdin=json.dumps(level))["notes"]
    assert [n for n in notes if bare in n and "--certify" in n]

    assert fitted["problem"]["basis"] == "full"
    argv = ["convert", "--result", "fit.json", "--to"]
    assert any(mixing in n for n in document(folder, *argv, "stevens", "--json")["notes"])
    assert mixing in sf(folder, *argv, "stevens").stdout
    for to in ("ar", "carnall"):                            # a change of factors only
        assert not any(mixing in n for n in document(folder, *argv, to, "--json")["notes"])
    one = fitted | {"problem": fitted["problem"] | {"basis": "multiplet"}}
    notes = document(folder, "convert", "--result", "-", "--to", "stevens", "--json",
                     stdin=json.dumps(one))["notes"]
    assert not any(mixing in n for n in notes)


def test_a_level_fit_short_of_a_minimum_is_not_determined():
    result = SimpleNamespace(optimality=Optimality(5.0, -1.0, [], 1.0), errors={}, free=[], dof=1,
                             identifiability=SimpleNamespace(undetermined=[]))
    said = headless.fit_claim(result, "Fitted by the level fit.")
    assert said["determined"] is False and "no minimum" in said["grade"]
    assert headless.exit_code(said) == 1
    result.optimality = Optimality(0.0, 2.0, [], 0.0)
    said = headless.fit_claim(result, "Fitted by the level fit.")
    assert said["determined"] is None and "minimum" not in said["grade"]
