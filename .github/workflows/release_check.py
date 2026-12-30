"""Checks of the built archives and of an installed wheel, for ci.yml and for use by hand.

    python release_check.py dist CHECKOUT DIST_DIR    # what the wheel and the sdist hold
    python release_check.py smoke CHECKOUT            # with the interpreter that has the wheel
"""
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

SDIST_FOLDERS = ("benchmarks", "docs", "examples", "src", "tests", "tools")
SDIST_FILES = ("CHANGELOG.md", "CITATION.cff", "CONTRIBUTING.md", "DESIGN.md", "LICENSE",
               "README.md", "THIRD_PARTY_NOTICES.md", "conftest.py", "pyproject.toml")
NOTICES = ("LICENSE", "THIRD_PARTY_NOTICES.md", "src/starkfield/fonts/LICENSE-SourceSans3.md")
LEFT_OUT = (".pyc", ".aux", ".log", ".out", ".toc")
# what setuptools adds to a source distribution by itself
GENERATED = ("MANIFEST.in", "PKG-INFO", "setup.cfg")


def files(checkout: Path, folder: str) -> set[str]:
    """Source files below ``checkout / folder``, as posix paths relative to the checkout."""
    out = set()
    for path in (checkout / folder).rglob("*"):
        name = path.relative_to(checkout).as_posix()
        if (path.is_file() and path.suffix not in LEFT_OUT and "__pycache__" not in name
                and ".egg-info" not in name and not name.startswith("docs/_build/")):
            out.add(name)
    return out


def require(missing, what: str) -> None:
    if missing:
        raise SystemExit(f"{what}: {', '.join(sorted(missing))}")


def check_dist(checkout: Path, dist: Path) -> None:
    (wheel,), (sdist,) = dist.glob("*.whl"), dist.glob("*.tar.gz")
    with zipfile.ZipFile(wheel) as archive:
        inside = set(archive.namelist())
    package = {name.removeprefix("src/") for name in files(checkout, "src")}
    require(package - inside, "missing from the wheel")
    require({n for n in inside if n.startswith("starkfield/")} - package, "stray in the wheel")
    require({n for n in NOTICES if not any(m.endswith(f".dist-info/licenses/{n}") for m in inside)},
            "licence files missing from the wheel")

    with tarfile.open(sdist) as archive:
        held = {name.split("/", 1)[1] for name in archive.getnames() if "/" in name}
    wanted = set(SDIST_FILES).union(*(files(checkout, folder) for folder in SDIST_FOLDERS))
    require(wanted - held, "missing from the sdist")
    # anything else is a local file that slipped in
    extra = {n for n in held - wanted - set(GENERATED) if ".egg-info" not in n}
    require({n for n in extra if (checkout / n).is_file() or "__pycache__" in n},
            "must not be in the sdist")
    data = sum(name.startswith("starkfield/data/") for name in inside)
    print(f"{wheel.name}: {len(inside)} files, {data} of them data; {sdist.name}: "
          f"{len(wanted)} expected files present")


def smoke(checkout: Path) -> None:
    import importlib
    import pkgutil
    from importlib.metadata import version

    import starkfield
    installed = Path(starkfield.__file__).resolve().parent
    if checkout.resolve() in installed.parents:
        raise SystemExit(f"starkfield was imported from the checkout: {installed}")
    assert starkfield.__version__ == version("starkfield")

    source = checkout / "src" / "starkfield"
    data = [p.relative_to(source) for p in (source / "data").rglob("*") if p.is_file()]
    require({p.as_posix() for p in data if not (installed / p).is_file()}, "data not installed")
    modules = [m.name for m in pkgutil.walk_packages(starkfield.__path__, "starkfield.")]
    no_qt = []
    for name in modules:
        try:
            importlib.import_module(name)
        except ModuleNotFoundError as error:        # the desktop program is an extra of its own
            if not name.startswith("starkfield.gui.") or error.name not in ("PySide6", "pyqtgraph"):
                raise
            no_qt.append(name)

    # one look into every kind of data file
    from starkfield import library
    from starkfield.formfactor import form_factor
    from starkfield.hyperfine import isotope
    from starkfield.radial import radial_integrals, spin_orbit
    for path in data:
        if path.name.startswith("shell_"):
            letter, n = path.stem[6], int(path.stem[7:])          # shell_f11 -> f, 11
            starkfield.Shell("spdf".index(letter), n)
    assert abs(form_factor("Yb3+", 0.0) - 1) < 5e-3     # fitted coefficients: not exactly 1
    assert radial_integrals("Er3+")[2] > 0 and spin_orbit("Ni2+") > 0 and isotope("171Yb")
    assert all(library.load(name).values for name in library.search())

    levels = starkfield.Hamiltonian(starkfield.Ion("Er3+"), "D2d").solve(
        [starkfield.free_ion("Er3+"), {"B40": 400.0}])
    assert levels.degeneracy.sum() == 364

    program = shutil.which("starkfield", path=str(Path(sys.executable).parent))
    assert program, "the starkfield command is not installed"
    with tempfile.TemporaryDirectory() as folder:
        for command in (["--help"], ["--version"], ["template", "--out", "problem.txt"],
                        ["levels", "problem.txt"]):
            subprocess.run([program, *command], check=True, cwd=folder,
                           stdout=subprocess.DEVNULL)
    print(f"starkfield {starkfield.__version__} at {installed}: {len(modules)} modules, "
          f"{len(no_qt)} of them left out without Qt, "
          f"{len(data)} data files, command line runs")


if __name__ == "__main__":
    command, *paths = sys.argv[1:]
    {"dist": check_dist, "smoke": smoke}[command](*map(Path, paths))
