"""The code in docs/ runs and prints what the pages show.

The manual includes docs/listings/NAME.py (or .sh, command lines) and the output NAME.txt. The
markdown pages have ```python blocks, run from top to bottom, each followed by a ```text block with
its output. Everything runs in a folder with copies of tests/data and examples/literature.

    python tests/test_docs.py [NAME ...]      # write the outputs anew, all or some; then read them

A block that begins with ```python long takes minutes. It has a test of its own, and its output is
written anew only with --long.
"""
import contextlib
import io
import os
import re
import runpy
import shlex
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
DOCS = ROOT / "docs"
LISTINGS = {p.stem: p for p in sorted((DOCS / "listings").glob("*.*")) if p.suffix != ".txt"}
PAGES = ["conventions", "tutorial_levels", "tutorial_fit"]
SLOW = {"fit_nd", "fit_g", "fit_planted", "uncertainty", "tutorial_fit"}
BLOCK = re.compile(r"```python( long)?\n(.*?)```\n(?:\n```text\n(.*?)```\n)?", re.S)
NUMBER = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d*)?(?:e[-+]\d+)?")


def names(everything):
    return [pytest.param(n, marks=pytest.mark.slow) if n in SLOW else n for n in everything]


@contextlib.contextmanager
def workplace():
    """An empty current directory with the data files at their usual paths."""
    before = Path.cwd()
    with tempfile.TemporaryDirectory() as folder:
        for data in ("tests/data", "examples/literature"):
            shutil.copytree(ROOT / data, Path(folder) / data)
        os.chdir(folder)
        try:
            yield
        finally:
            os.chdir(before)


def printed(code, namespace, name="block"):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(code, name, "exec"), namespace)
    return out.getvalue()


def run_listing(name):
    path = LISTINGS[name]
    code = path.read_text(encoding="utf-8")
    if path.suffix == ".sh":
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            from starkfield.cli import main
            for line in code.splitlines():
                print(f"$ {line}")
                assert main(shlex.split(line)[1:]) == 0
        return out.getvalue()
    namespace = {"__name__": "listing"}
    for earlier in re.findall(r"^# continues (\w+)\.py$", code, re.M):
        printed(LISTINGS[earlier].read_text(encoding="utf-8"), namespace, earlier)
    return printed(code, namespace, name)


def run_page(name, long=False):
    """[(shown, printed)] of the code blocks of a page. Long blocks run only if asked for."""
    namespace = {"__name__": "page"}
    return [(shown, printed(code, namespace, name) if long or not slow else shown)
            for slow, code, shown in BLOCK.findall(page(name))]


def page(name):
    return (DOCS / f"{name}.md").read_text(encoding="utf-8")


def assert_same(shown, now):
    """Equal words; numbers equal to one unit of the last digit shown, or both below 1e-6."""
    def words(text):
        return [" ".join(w.split()) for w in NUMBER.split(text)]
    assert words(shown) == words(now), f"shown:\n{shown}\nprinted now:\n{now}"
    for a, b in zip(NUMBER.findall(shown), NUMBER.findall(now)):
        mantissa, _, power = a.partition("e")
        unit = 10.0 ** (int(power or 0) - len(mantissa.partition(".")[2]))
        integer = not power and "." not in mantissa
        close = abs(float(a) - float(b)) <= (0 if integer else 1.01 * unit)
        assert close or max(abs(float(a)), abs(float(b))) < 1e-6, f"shown {a}, now {b}:\n{now}"


@pytest.mark.parametrize("name", names(LISTINGS))
def test_listing(name):
    with workplace():
        assert_same(LISTINGS[name].with_suffix(".txt").read_text(encoding="utf-8"),
                    run_listing(name))


@pytest.mark.parametrize("name", names(PAGES))
def test_page(name):
    with workplace():
        for shown, now in run_page(name):
            assert_same(shown, now)


@pytest.mark.slow
def test_long_blocks():
    """The certificate of the S4 field of Er3+:LiYF4 (minutes)."""
    assert [name for name in PAGES if "```python long" in page(name)] == ["tutorial_fit"]
    with workplace():
        for shown, now in run_page("tutorial_fit", long=True):
            assert_same(shown, now)


def test_manual_uses_every_listing_and_figure():
    text = (DOCS / "manual.tex").read_text(encoding="utf-8")
    assert sorted(re.findall(r"^\\listing\{(\w+)\}", text, re.M)) == sorted(LISTINGS)
    figures = {p.stem for p in (DOCS / "figures").glob("*.pdf")}
    assert set(re.findall(r"\\includegraphics\{figures/(\w+)\}", text)) == figures


def test_conversion_table():
    """Each row of the table of conventions.md, against convert()."""
    from starkfield import Ion
    from starkfield.field import convert
    from starkfield.radial import radial_integrals
    rows = re.findall(r"^\| `(\w+)` \| .* \| `(\w+)` = ([-\d.]+) (\S+) \|$", page("conventions"),
                      re.M)
    assert [r[0] for r in rows] == ["starkfield", "carnall", "ar", "stevens", "a"]
    ion, rk = Ion("Yb3+", basis="multiplet"), tuple(radial_integrals("Yb3+").values())
    for name, parameter, value, unit in rows:
        out = convert({"B43": 496.0}, "starkfield", name, ion=ion, rk=rk)[parameter]
        assert float(value) == pytest.approx(out, abs=0.51 * 10.0 ** -len(value.split(".")[1]))


@pytest.mark.slow
def test_figures(tmp_path):
    runpy.run_path(str(DOCS / "figures" / "make_figures.py"))["main"](tmp_path)
    assert {p.name for p in tmp_path.glob("*.pdf")} == {
        p.name for p in (DOCS / "figures").glob("*.pdf")}


def update(chosen, long=False):
    """Write the outputs of the listings and pages into docs/."""
    for name in chosen or [*LISTINGS, *PAGES]:
        with workplace():
            if name in LISTINGS:
                LISTINGS[name].with_suffix(".txt").write_text(run_listing(name), "utf-8",
                                                              newline="\n")
                continue
            now = iter([out for _, out in run_page(name, long)])

            def block(match):
                out = next(now)
                code = f"```python{match[1] or ''}\n{match[2]}```\n"
                return code + (f"\n```text\n{out}```\n" if out else "")
            text = BLOCK.sub(block, page(name))
        (DOCS / f"{name}.md").write_text(text, "utf-8", newline="\n")


if __name__ == "__main__":
    update([a for a in sys.argv[1:] if a != "--long"], "--long" in sys.argv)
