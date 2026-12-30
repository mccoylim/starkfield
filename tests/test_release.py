"""The release files: the README example and links, the citation file, versions and the workflow."""
import contextlib
import io
import re
from pathlib import Path

import pytest

import starkfield

ROOT = Path(__file__).parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
# written with the manual; a tree without it has nothing to link to
MANUAL = ("docs/manual.tex", "docs/conventions.md", "docs/tutorial_levels.md",
          "docs/tutorial_fit.md")
HOME = "https://github.com/mccoylim/starkfield/blob/main/"      # links that also work on PyPI
LINKS = [link.removeprefix(HOME) for link in re.findall(r"\]\(([^)#]+)\)", README)]


def block(marker, language=""):
    return re.search(rf"<!-- {marker} -->\n```{language}\n(.*?)```", README, re.S).group(1)


def split_numbers(line):
    """(text with the numbers taken out, the numbers with half a last digit of each)."""
    pattern = r"-?\d+(?:\.\d+)?"
    found = re.findall(pattern, line)
    values = [(float(n), 10.0 ** -len(n.partition(".")[2])) for n in found]
    return re.sub(r"\s+", " ", re.sub(pattern, "#", line)), values


def test_readme_example():
    """The example runs and prints what the README shows, to one unit of each last digit."""
    printed = io.StringIO()
    names = {}
    with contextlib.redirect_stdout(printed):
        exec(compile(block("example", "python"), "README example", "exec"), names)
    ours, shown = printed.getvalue().splitlines(), block("output").splitlines()
    assert len(ours) == len(shown)
    # D2d: B44 and B64 may both change sign without changing any level
    sign = 1.0 if names["result"].values["B44"] > 0 else -1.0
    for line, expected in zip(ours, shown):
        text, values = split_numbers(line)
        reference_text, reference = split_numbers(expected)
        assert text == reference_text
        flip = sign if line.startswith(("B44 ", "B64 ")) else 1.0
        start = 1 if line.startswith("B") else 0            # the first number is part of the name
        for i, ((value, unit), (wanted, _)) in enumerate(zip(values, reference)):
            factor = flip if i == start else 1.0
            assert factor * value == pytest.approx(wanted, abs=1.01 * unit), line
    # what the README says about the example
    assert names["result"].certified
    assert len(names["result"].minima) > 10


@pytest.mark.parametrize("link", LINKS)
def test_readme_links(link):
    assert "://" not in link, "no address until there is a public repository"
    if link in MANUAL and not (ROOT / link).exists():
        pytest.skip(f"{link} is not in this tree yet")
    assert (ROOT / link).is_file()


def test_readme_is_short():
    assert len(README.splitlines()) < 150


def test_readme_names_real_modules():
    """Every module named in the table of contents exists."""
    table = README.split("## What is in it")[1].split("##")[0]
    named = re.findall(r"`(\w+)`", table)
    assert len(named) > 15
    package = Path(starkfield.__file__).parent
    for name in named:
        assert (package / f"{name}.py").is_file() or (package / name).is_dir(), name


def project_value(key):
    """A string value of pyproject.toml (tomllib needs Python 3.11)."""
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    return re.search(rf'^{key} = "([^"]*)"', text, re.M).group(1)


def test_versions_agree():
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    version = starkfield.__version__
    assert project_value("version") == version
    assert re.search(rf"^version: {re.escape(version)}$", citation, re.M)
    assert re.search(rf"^## {re.escape(version)}\b", changelog, re.M)
    # the DOI of all versions together: it leads to the newest one
    doi = re.search(r"^doi: (10\.5281/zenodo\.\d+)$", citation, re.M).group(1)
    assert f"*starkfield* {version} (2026), https://doi.org/{doi}" in " ".join(README.split())


def test_citation_file():
    """The rules of the CFF 1.2.0 schema that bear on this file."""
    yaml = pytest.importorskip("yaml")
    data = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    assert {"cff-version", "message", "title", "authors"} <= set(data)
    assert set(data) <= {"cff-version", "message", "title", "type", "authors", "version",
                         "license", "doi", "repository-code", "abstract", "keywords"}
    assert data["cff-version"] == "1.2.0" and data["type"] in ("software", "dataset")
    # the citation names the licence of the program; the package adds those of the tables and fonts
    assert project_value("license").split(" AND ")[0] == data["license"]
    for key in ("message", "title", "abstract", "version"):
        assert isinstance(data[key], str) and data[key], key
    assert data["keywords"] and len(set(data["keywords"])) == len(data["keywords"])
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    author = data["authors"][0]
    assert set(author) == {"family-names", "given-names"}
    assert f'{author["given-names"]} {author["family-names"]}' in text


def test_workflow():
    """It parses, and every action is pinned to a commit."""
    yaml = pytest.importorskip("yaml")
    path = ROOT / ".github" / "workflows" / "ci.yml"
    if not path.exists():
        pytest.skip("not in the source distribution")
    jobs = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"]
    assert set(jobs) == {"test", "lint", "wheel", "slow", "crosscheck"}
    # the last part of the tests takes every file that the others do not name
    parts = [p["files"].split() for p in jobs["test"]["strategy"]["matrix"]["part"]]
    named = [f for files in parts[:-1] for f in files]
    assert len(set(named)) == len(named) and all((ROOT / f).is_file() for f in named)
    assert parts[-1] == ["tests", *(f"--ignore={f}" for f in named)]
    actions = [step["uses"] for job in jobs.values() for step in job["steps"] if "uses" in step]
    assert actions and all(re.fullmatch(r"[\w/-]+@[0-9a-f]{40}", a) for a in actions)


def test_publish_workflow():
    """Runs on a release only, every action is pinned, and one job alone may ask PyPI for access."""
    yaml = pytest.importorskip("yaml")
    path = ROOT / ".github" / "workflows" / "publish.yml"
    if not path.exists():
        pytest.skip("not in the source distribution")
    flow = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert flow[True] == {"release": {"types": ["published"]}}      # YAML reads the key "on" as True
    assert flow["permissions"] == {"contents": "read"}
    assert [n for n, job in flow["jobs"].items() if "permissions" in job] == ["upload"]
    actions = [s["uses"] for job in flow["jobs"].values() for s in job["steps"] if "uses" in s]
    assert len(actions) == 5 and all(re.fullmatch(r"[\w/-]+@[0-9a-f]{40}", a) for a in actions)
