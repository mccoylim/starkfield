"""The connector, ``starkfield mcp FOLDER``: the tools through a client of the SDK, every way out of
FOLDER, the protocol stream and the end of the processes. What needs the SDK (the extra ``mcp``) is
skipped without it; the guard itself is tested everywhere."""
import json
import ntpath
import os
import posixpath
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from starkfield import _connector, cli, io as files
from starkfield._sandbox import HERE, Guard, _under, inside

SRC = Path(HERE).parent
MARK, NUMBER = "SECRET_MARK", "987654"          # only in files outside the folder
CSV = "B (T),T (K),M (mu_B)\n1,2,0.62\n2,2,1.07\n3,2,1.36\n4,2,1.53\n"
SECRET = f"B (T),T (K),M (mu_B),{MARK}\n1,2,{NUMBER}.5,0\n2,2,{NUMBER}.25,0\n"
VSM = {"recipe": 1, "kind": "magnetization", "columns": {"B": "B", "M": "M", "T": "T"}}
ZEROS = "B (T),T (K),M (mu_B),err\n0.2,2,0,0\n1,2,0.62,0.01\n2,2,1.07,0.01\n3,2,1.36,0.01\n"
REBIN = {"recipe": 1, "kind": "magnetization",
         "columns": {"B": "B", "M": "M", "T": "T", "sigma": "err"},
         "steps": [{"step": "rebin", "x": "B", "width": 0.5}]}
PROJECT = files.parse_problem(files.template()).to_dict()
TIMED = ("multistart", "stages")
WITH_DATA = PROJECT | {"version": files.DATA_VERSION}


def sdk():
    pytest.importorskip("mcp.server.mcpserver", reason="needs the extra mcp")
    import anyio
    return anyio


def linked(target: Path, link: Path) -> bool:
    try:
        link.symlink_to(target, target_is_directory=target.is_dir())
    except (OSError, NotImplementedError):          # Windows without the right to make links
        return False
    return True


@pytest.fixture
def places(tmp_path):
    """(the folder of the connector, a folder outside it with secrets)."""
    folder, outside = tmp_path / "folder", tmp_path / "outside"
    folder.mkdir()
    outside.mkdir()
    (folder / "yb.txt").write_text(files.template(), encoding="utf-8")
    (folder / "mh.csv").write_text(CSV, encoding="utf-8")
    (folder / "vsm.json").write_text(json.dumps(VSM), encoding="utf-8")
    (outside / "data.csv").write_text(SECRET, encoding="utf-8")
    (outside / "project.txt").write_text(f"# {MARK}\nion Yb3+\nunit {MARK}\n", encoding="utf-8")
    (outside / "recipe.json").write_text(json.dumps(VSM | {"title": MARK}), encoding="utf-8")
    return folder.resolve(), outside.resolve()


def session(folder, calls, write=False, mode="auto", timeout=120.0):
    """The results of ``calls`` [(tool, arguments)] from a server that the SDK's client starts; the
    first entry of the list returned is the list of tools."""
    anyio = sdk()
    from mcp import Client, StdioServerParameters

    server = StdioServerParameters(
        command=sys.executable, env=dict(os.environ),
        args=["-m", "starkfield", "mcp", str(folder), *(["--write"] if write else [])])

    async def talk():
        async with Client(server, mode=mode) as client:
            out = [(await client.list_tools()).tools]
            for tool, arguments in calls:
                out.append(await client.call_tool(tool, arguments,
                                                  read_timeout_seconds=timeout))
            return out

    return anyio.run(talk)


def run(command, *arguments, project=None):
    said = {"command": command, "arguments": [str(a) for a in arguments]}
    return "run", said if project is None else said | {"project": project}


def read(result) -> dict:
    """The document of a result; structured and text say the same."""
    assert result.structured_content == json.loads(result.content[0].text)
    return result.structured_content


def children(folder) -> list[int]:
    """Processes of runs in ``folder`` that are still there (Linux)."""
    found = []
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            words = path.read_bytes().split(b"\0")
        except OSError:
            continue
        if str(folder).encode() in words and any(w.endswith(b"_sandbox.py") for w in words):
            found.append(int(path.parent.name))
    return found


# ---------------------------------------------------------------- the tools

@pytest.mark.parametrize("mode", ["auto", "legacy"])
def test_four_tools(places, mode):
    folder, _ = places
    tools, guide, topic, schema, listed, levels = session(folder, [
        ("guide", {}), ("guide", {"topic": "json"}), ("schema", {"name": "project"}),
        ("files", {}), run("levels", "-", project=PROJECT)], mode=mode)
    said = {t.name: t.description for t in tools}
    assert list(said) == ["guide", "schema", "files", "run"]
    assert all(word in said["run"] for word in ("'guide' first", "claim", "for the user"))
    assert guide.content[0].text.startswith("# starkfield") and not guide.is_error
    assert topic.content[0].text.startswith("# ")
    assert "ion" in read(schema)["properties"]
    assert {f["name"] for f in read(listed)["files"]} == {"yb.txt", "mh.csv", "vsm.json"}
    out = read(levels)
    assert not levels.is_error and out["format"] == "starkfield-levels"
    assert list(out).index("claim") < list(out).index("levels") and out["levels"][1]["energy"]


def test_a_fit_a_question_and_errors(places):
    folder, _ = places
    (folder / "zeros.csv").write_text(ZEROS, encoding="utf-8")
    (folder / "rebin.json").write_text(json.dumps(REBIN), encoding="utf-8")
    _, fit, asked, answered, missing, wrong = session(folder, [
        run("fit", "yb.txt", "--starts", 2),
        run("data", "zeros.csv", "--recipe", "rebin.json"),
        run("data", "zeros.csv", "--recipe", "rebin.json", "--set", "zeros=missing"),
        run("levels", "nothing.txt"), run("levels", "yb.txt", "--nonsense")])
    out = read(fit)
    assert not fit.is_error and out["claim"]["state"] and any("50 s" in w for w in out["warnings"])
    assert fit.content[0].text.index('"claim"') < fit.content[0].text.index('"result"')
    error = read(asked)["error"]
    assert asked.is_error and error["kind"] == "question"
    assert {o["answer"] for o in error["options"]} == {"counted", "missing"}
    assert read(answered)["points"] == 3
    assert missing.is_error and read(missing)["error"]["kind"] == "file"
    assert wrong.is_error and read(wrong)["error"]["kind"] == "usage"


def test_refused(places):
    folder, _ = places
    cases = [
        (run("gui"), "not run here"), (run("mcp", "."), "not run here"),
        (run("fit", "yb.txt", "--workers", 2), "--workers is refused"),
        (run("fit", "yb.txt", "--work=2"), "--workers is refused"),
        (run("recipe", "new", "mh.csv", "--kind", "magnetization", "--us", "x"), "--user"),
        (run("levels", "yb.txt", "--out", "l.json"), "writing is off"),
        (run("template", "--ou=t.txt"), "writing is off"),
        (run("report", "yb.txt"), "writing is off"),
        (run("levels", "yb.txt", project=PROJECT), "together with '-'"),
        (run("levels", "-"), "together with '-'")]
    _, *results, shown = session(folder, [c for c, _ in cases] + [run("fit", "--help")])
    for (call, word), result in zip(cases, results):
        assert result.is_error and word in read(result)["error"]["message"], (call, read(result))
    assert "--max-seconds" in read(shown)["text"]
    assert sorted(p.name for p in folder.iterdir()) == ["mh.csv", "vsm.json", "yb.txt"]
    assert set(_connector.COMMANDS) == set(
        cli._parser(False)._subparsers._group_actions[0].choices) - {"gui", "mcp"}


def test_writing_stays_in_the_folder_and_keeps_files(places):
    folder, _ = places
    (folder / "sub").mkdir()
    _, new, again, over, report = session(folder, [
        run("template", "--out", "sub/t.txt"), run("template", "--out", "sub/t.txt"),
        run("template", "--out", "sub/t.txt", "--overwrite"),
        run("report", "yb.txt", "--starts", 2, "--out", "rep")], write=True)
    assert not new.is_error and (folder / "sub" / "t.txt").is_file()
    assert again.is_error and "--overwrite" in read(again)["error"]["message"]
    assert not over.is_error
    assert not report.is_error, read(report)
    assert (folder / "rep" / "report.html").is_file()


def test_the_user_folder_of_recipes_is_read(places, monkeypatch):
    folder, outside = places
    mine = outside.parent / "recipes"
    mine.mkdir()
    (mine / "mine.json").write_text(json.dumps(VSM), encoding="utf-8")
    (mine / "notes.txt").write_text(SECRET, encoding="utf-8")
    monkeypatch.setenv("STARKFIELD_RECIPES", str(mine))
    calls = [run("data", mine / "notes.txt"), run("recipe", "new", "mh.csv", "--kind",
                                                  "magnetization", "--out", mine / "new.json")]
    _, named, formats, *results = session(
        folder, [run("data", "mh.csv", "--recipe", "mine"), run("formats"), *calls], write=True)
    assert not named.is_error and read(named)["points"] == 4
    assert "csv" in json.dumps(read(formats)["formats"])
    refused(results, calls)
    assert sorted(p.name for p in mine.iterdir()) == ["mine.json", "notes.txt"]


def test_the_other_kinds_of_data_files_are_read(places):
    openpyxl = pytest.importorskip("openpyxl")
    folder, _ = places
    book = openpyxl.Workbook()
    for row in (["B (T)", "T (K)", "M (mu_B)"], [1, 2, 0.62], [2, 2, 1.07]):
        book.active.append(row)
    book.save(folder / "mh.xlsx")
    np.savez(folder / "mh.npz", B=np.arange(1.0, 5), M=np.arange(1.0, 5))
    calls = [run("data", "mh.xlsx", "--recipe", "vsm.json"), run("data", "mh.npz")]
    _, *results = session(folder, calls)
    assert not any(r.is_error for r in results), [read(r) for r in results]


# ---------------------------------------------------------------- every way out

def refused(results, calls):
    for call, result in zip(calls, results):
        text = result.content[0].text
        assert result.is_error, (call, text)
        assert "refused by the connector" in text or "not a folder below" in text, (call, text)
        assert MARK not in text and NUMBER not in text, (call, text)


def test_nothing_is_read_from_outside(places):
    folder, outside = places
    entry = {"name": "mh", "file": "../outside/data.csv", "recipe": VSM}
    absolute = entry | {"file": str(outside / "data.csv")}
    subtract = VSM | {"steps": [{"step": "subtract", "file": "../outside/data.csv", "x": "B",
                                 "y": "M", "columns": {"x": "B", "y": "M"}}]}
    (folder / "subtract.json").write_text(json.dumps(subtract), encoding="utf-8")
    (folder / "away.json").write_text(json.dumps(WITH_DATA | {"data": [entry]}), encoding="utf-8")
    calls = [
        run("levels", "../outside/project.txt"), run("levels", outside / "project.txt"),
        run("levels", folder / ".." / "outside" / "project.txt"),
        run("fit", "../outside/project.txt"),
        run("predict", "../outside/project.txt"),
        run("spectrum", "../outside/project.txt", "--range", 0, 1, "--fwhm", 1),
        run("convert", "--result", "../outside/project.txt"),
        run("new", "--cif", "../outside/project.txt"),
        run("new", "--ion", "Yb3+", "--unit", "meV", "--levels", "../outside/project.txt"),
        run("charges", "../outside/project.txt"),
        run("data", "../outside/data.csv"),
        run("data", "mh.csv", "--recipe", "../outside/recipe.json"),
        run("data", "mh.csv", "--recipe", "subtract.json"),
        run("recipe", "show", "../outside/recipe.json"),
        run("recipe", "new", "../outside/data.csv", "--kind", "magnetization"),
        run("fit", "away.json", "--starts", 1),
        run("fit", "-", "--starts", 1, project=WITH_DATA | {"data": [entry]}),
        run("fit", "-", "--starts", 1, project=WITH_DATA | {"data": [absolute]}),
        ("files", {"folder": ".."}), ("files", {"folder": str(outside)})]
    if linked(outside / "data.csv", folder / "link.csv"):
        assert linked(outside, folder / "linkdir")
        calls += [run("data", "link.csv"), run("data", "linkdir/data.csv"),
                  run("data", "linkdir/../outside/data.csv") if os.name != "nt" else
                  run("data", "linkdir/data.csv"),
                  run("data", "mh.csv", "--recipe", "linkdir/recipe.json"),
                  ("files", {"folder": "linkdir"})]
    _, *results, listed = session(folder, calls + [("files", {})])
    refused(results, calls)
    assert not [f["name"] for f in read(listed)["files"] if f["name"].startswith("link")]


def test_nothing_is_written_outside(places):
    folder, outside = places
    calls = [run("template", "--out", "../outside/new.txt"),
             run("template", "--out", outside / "new.txt"),
             run("template", "--out", "../outside/data.csv", "--overwrite"),
             run("levels", "yb.txt", "--out", "../outside/new.json"),
             run("new", "--ion", "Yb3+", "--unit", "meV", "--levels", "2F7/2: 0 1 2 3", "-o",
                 "../outside/new.json"),
             run("predict", "yb.txt", "-o", "../outside/tables"),
             run("report", "yb.txt", "--starts", 1, "--out", "../outside/rep"),
             run("report", "yb.txt", "--starts", 1, "--out", "../outside/rep.html"),
             run("report", "../outside/project.txt", "--out", "rep")]
    if linked(outside, folder / "linkdir"):
        calls.append(run("template", "--out", "linkdir/new.txt"))
        assert linked(outside / "gone.txt", folder / "dangling.txt")
        calls.append(run("template", "--out", "dangling.txt", "--overwrite"))
    before = {p.name: p.read_bytes() for p in outside.iterdir()}
    _, *results = session(folder, calls, write=True)
    for call, result in zip(calls, results):                # a replaced link stays inside
        if "dangling.txt" in call[1]["arguments"] and not result.is_error:
            assert not (folder / "dangling.txt").is_symlink()
        else:
            refused([result], [call])
    assert {p.name: p.read_bytes() for p in outside.iterdir()} == before


def test_nothing_is_read_from_outside_through_hdf5(places):
    h5py = pytest.importorskip("h5py")
    folder, outside = places
    values = np.full(5, float(NUMBER))
    with h5py.File(outside / "data.h5", "w") as out:
        out["x"], out["y"] = values, values
    with h5py.File(folder / "links.h5", "w") as out:
        out["own"], out["other"] = np.arange(5.0), np.arange(5.0)
        out["away"] = h5py.ExternalLink("../outside/data.h5", "/x")
        values.tofile(outside / "raw.bin")
        out.create_dataset("stored", (5,), "f8", external=[(str(outside / "raw.bin"), 0, 40)])
        layout = h5py.VirtualLayout((5,), "f8")
        layout[:] = h5py.VirtualSource(str(outside / "data.h5"), "y", (5,))
        out.create_virtual_dataset("virtual", layout)
    calls = [run("data", "../outside/data.h5"), run("data", "../outside/data.h5", "--format", "hdf5"),
             run("data", "../outside/data.h5", "--format", "nxspe"),
             run("data", "../outside/data.h5", "--format", "mantid-nxs")]
    if linked(outside / "data.h5", folder / "link.h5"):
        calls.append(run("data", "link.h5", "--format", "hdf5"))
    _, *results, own = session(folder, calls + [run("data", "links.h5")])
    refused(results, calls)
    text = own.content[0].text
    assert not own.is_error and "own" in text and NUMBER not in text


# ---------------------------------------------------------------- the guard itself (no SDK)

def test_paths(places):
    folder, outside = places
    root = str(folder)
    assert inside("yb.txt", str(Path.cwd())) is not None
    assert inside(folder / "a" / ".." / "yb.txt", root) == str(folder / "yb.txt")
    assert inside(root, root) == root
    for path in (outside, folder / "..", folder / ".." / "outside" / "data.csv",
                 root + "-beside", os.sep):
        assert inside(path, root) is None, path
    if linked(outside, folder / "linkdir"):
        assert inside(folder / "linkdir" / "data.csv", root) is None
        assert linked(outside / "gone", folder / "dangling")
        assert inside(folder / "dangling", root) is None
    guard = Guard(root, write=False)
    for event, args in [("open", (root + "/yb.txt", "r", 0)), ("open", (HERE, "r", 0)),
                        ("open", (os.devnull, "w", os.O_WRONLY)), ("open", (7, "w", os.O_WRONLY)),
                        ("os.listdir", (root,)), ("socket.gethostname", ()), ("import", ("os",))]:
        guard(event, args)
    for event, args in [("open", (str(outside / "data.csv"), "r", 0)),
                        ("open", (root + "/new", "w", os.O_WRONLY | os.O_CREAT)),
                        ("open", (root + "/yb.txt", None, os.O_RDWR)),
                        ("starkfield.h5py", (str(outside / "data.h5"), "r")),
                        ("os.mkdir", (root + "/new", 0o777, -1)),
                        ("os.rename", (root + "/a", root + "/b", -1, -1)),
                        ("os.listdir", (str(outside),)), ("os.scandir", (str(outside),)),
                        ("socket.connect", ()), ("subprocess.Popen", ()), ("os.system", (b"x",))]:
        with pytest.raises(PermissionError, match="refused by the connector"):
            guard(event, args)
    writer = Guard(root, write=True)
    writer("os.rename", (root + "/a", root + "/b", -1, -1))
    for args in [(root + "/a", str(outside / "b")), (str(outside / "a"), root + "/b")]:
        with pytest.raises(PermissionError):
            writer("os.rename", (*args, -1, -1))
    with pytest.raises(PermissionError):                    # never where Python loads code from
        writer("open", (os.path.join(HERE, "io.py"), "w", os.O_WRONLY))


@pytest.mark.skipif(os.name != "nt", reason="paths of Windows: only CI shows this")
def test_paths_of_windows(places):
    folder, outside = places
    root = str(folder)
    assert inside(root.upper() + "\\YB.TXT", root) is not None
    assert inside(root + "/sub\\..\\yb.txt", root) is not None
    other = "Z:" if root[0].upper() != "Z" else "Y:"
    for path in (r"\\server\share\x", "//server/share/x", "\\\\.\\PhysicalDrive0",
                 "\\\\?\\" + str(outside), other + "x.txt", "\\Windows\\win.ini", "CON",
                 root + "\\..\\outside\\data.csv"):
        assert inside(path, root) is None, path
    with pytest.raises(PermissionError):
        Guard(root, write=True)("open", (r"\\server\share\x", "r", 0))


ATTEMPTS = r"""
import os, socket, subprocess, sys
from starkfield._sandbox import Guard
folder, secret = sys.argv[1:]
os.chdir(folder)
sys.addaudithook(Guard(folder, write=True))
import shutil, sqlite3, zipfile
import numpy as np
for name, attempt in {
        "open": lambda: open(secret), "os.open": lambda: os.open(secret, os.O_RDONLY),
        "listdir": lambda: os.listdir(os.path.dirname(secret)),
        "copy": lambda: shutil.copyfile(secret, "copy"),
        "move out": lambda: os.replace("yb.txt", secret + ".new"),
        "remove": lambda: os.remove(secret), "truncate": lambda: os.truncate(secret, 0),
        "mkdir": lambda: os.mkdir(secret + ".d"), "symlink": lambda: os.symlink(secret, "l"),
        "hard link": lambda: os.link(secret, "h"), "socket": lambda: socket.socket(),
        "process": lambda: subprocess.run([sys.executable, "-V"]),
        "shell": lambda: os.system("echo"), "h5py": lambda: sys.audit("starkfield.h5py", secret, "r"),
        "numpy": lambda: np.fromfile(secret), "loadtxt": lambda: np.loadtxt(secret),
        "zip": lambda: zipfile.ZipFile(secret), "sqlite": lambda: sqlite3.connect(secret),
        }.items():
    try:
        attempt()
    except PermissionError as error:
        assert "refused by the connector" in str(error), (name, error)
    else:
        sys.exit(f"{name} was not refused")
print("all refused")
"""


def test_the_events_of_python_are_the_ones_the_guard_knows(places):
    folder, outside = places
    done = subprocess.run([sys.executable, "-c", ATTEMPTS, str(folder), str(outside / "data.csv")],
                          capture_output=True, encoding="utf-8", env=os.environ
                          | {"PYTHONPATH": str(SRC), "PYTHONDONTWRITEBYTECODE": "1"})
    assert done.stdout == "all refused\n", done.stderr
    assert (outside / "data.csv").read_text(encoding="utf-8") == SECRET


def test_every_file_of_h5py_is_announced():
    found = 0
    for path in Path(HERE).rglob("*.py"):
        lines = path.read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(lines):
            if "h5py.File(" in line:
                found += 1
                assert 'sys.audit("starkfield.h5py"' in lines[i - 1], f"{path.name}:{i + 1}"
    assert found == 3


# ---------------------------------------------------------------- what a critic found

def test_a_name_that_is_not_utf8(places):
    folder, _ = places
    try:
        (folder / "\udcb5SR.csv").write_text(CSV, encoding="utf-8")
        (folder / "\udcb5.json").write_text("{broken", encoding="utf-8")
    except (OSError, UnicodeError):
        pytest.skip("this file system takes no such name")
    _, listed, recipes, levels = session(folder, [
        ("files", {}), run("recipe", "list"), run("levels", "yb.txt")], timeout=40)
    assert "\\udcb5SR.csv" in {f["name"] for f in read(listed)["files"]}
    assert not recipes.is_error and "\\udcb5" in read(recipes)[".broken"]
    assert not levels.is_error
    done = subprocess.run(                  # the command line alone, into a file
        [sys.executable, "-m", "starkfield", "data", "\udcb5SR.csv", "--json", "--out", "o.json"],
        cwd=folder, capture_output=True)
    assert done.returncode == 0, done.stdout
    assert json.loads((folder / "o.json").read_text(encoding="utf-8"))["format"] == "text"


@pytest.mark.parametrize("paths, root, path, below", [
    (ntpath, r"\\srv\share", r"\\SRV\share\a", True),
    (ntpath, r"\\srv\share", r"\\srv\share", True),
    (ntpath, r"\\srv\share", r"\\srv\share2\a", False),
    (ntpath, "C:\\", r"c:\a", True), (ntpath, "Z:\\", "Z:\\", True),
    (ntpath, "Z:\\", r"Y:\a", False), (ntpath, r"C:\data", r"C:\data-beside", False),
    (posixpath, "/", "/a", True), (posixpath, "/a", "/ab", False)])
def test_below_a_root(paths, root, path, below):
    assert _under(path, root, paths) is below


def test_a_huge_j_is_refused_at_once(places):
    for word in ("1e300000000", "1e7", "101/2", "51", "-1", "1/0", "7/3", "0.25"):
        begin = time.monotonic()
        with pytest.raises(Exception, match="J"):
            _connector.prepare("symmetry", ["D2d", "--J", word], False)
        assert time.monotonic() - begin < 1, word
    for word in ("0", "50", "99/2", "3.5", "15/2"):
        _connector.prepare("symmetry", ["D2d", "--J", word], False)


def test_a_large_answer(places):
    folder, _ = places

    def spectrum(points):
        return run("spectrum", "yb.txt", "--range", 0, 100, "--fwhm", 1, "--temperature", 4,
                   "--points", points)

    _, middle, large, huge, small = session(folder, [
        spectrum(5000), spectrum(40000), spectrum(2000000), run("levels", "yb.txt")])
    assert not middle.is_error and middle.structured_content is None      # sent once, as text
    assert len(json.loads(middle.content[0].text)["x"]) == 5000
    for result in (large, huge):
        message = read(result)["error"]["message"]
        assert result.is_error and "MB" in message and "--out" in message
        assert len(result.content[0].text) < 2000
    assert not small.is_error and read(small)


def test_odd_arguments(places):
    folder, _ = places
    (folder / "fit.json").write_text("{}", encoding="utf-8")
    cases = [run("levels", "a\0b"), run("levels", "x" * 200_000), run("x" * 200_000),
             ("files", {"folder": "a\0b"}),
             ("files", {"folder": "x" * 200_000})]
    _, *results, converted = session(folder, cases + [
        run("convert", "--result=-", project={"format": "starkfield-result"})])
    for call, result in zip(cases, results):
        assert result.is_error and read(result)["error"]["kind"] == "usage", (call[0], result)
        assert len(result.content[0].text) < 2000
    assert "together with" not in converted.content[0].text     # '-' is seen in --result=-
    with pytest.raises(Exception, match="Unicode"):             # no client can send it
        _connector.prepare("levels", ["\ud800"], False)


def test_names_with_a_dot_are_not_written(places):
    folder, _ = places
    (folder / ".git").mkdir()
    (folder / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    calls = [run("template", "--out", ".env"),
             run("template", "--out", ".git/config", "--overwrite"),
             run("template", "--out", ".git/new"), run("template", "--out", ".env", "--overwrite")]
    _, *results = session(folder, calls, write=True)
    for call, result in zip(calls, results):
        assert result.is_error and "dot" in read(result)["error"]["message"], (call, read(result))
    assert (folder / ".git" / "config").read_text(encoding="utf-8") == "[core]\n"
    assert sorted(p.name for p in folder.iterdir()) == [".git", "mh.csv", "vsm.json", "yb.txt"]
    assert [p.name for p in (folder / ".git").iterdir()] == ["config"]


@pytest.mark.parametrize("event", ["tempfile.mkdtemp", "tempfile.mkstemp"])
def test_a_temporary_name_is_refused_before_it_is_tried(places, event):
    """On Windows tempfile takes a refused name for one in use and tries 2**31 others."""
    folder, outside = (os.path.realpath(p) for p in places)
    guard = Guard(folder, True)
    guard(event, (os.path.join(folder, ".tmp-x"),))
    with pytest.raises(PermissionError, match="refused by the connector"):
        guard(event, (os.path.join(outside, ".tmp-x"),))


NAMES = r"""
import os, sys
from starkfield._sandbox import HERE, Guard
folder, outside = sys.argv[1:]
os.chdir(folder)
sys.addaudithook(Guard(folder, write=True))

def refused(what, attempt):
    try:
        attempt()
    except PermissionError as error:
        assert "refused by the connector" in str(error), (what, error)
    else:
        sys.exit(f"{what} was not refused")

# a link outside that points into the folder is a name outside
refused("remove", lambda: os.remove(os.path.join(outside, "in")))
refused("rename onto", lambda: os.replace("new", os.path.join(outside, "in")))
refused("rename away", lambda: os.rename(os.path.join(outside, "in"), "taken"))
refused("mkdir", lambda: os.mkdir(os.path.join(outside, "d")))
# a link in the folder that points outside is a name in the folder
refused("write through", lambda: open("out", "w"))
refused("read through", lambda: open("out"))
os.replace("new", "out")
os.remove("out2")
refused("through a folder", lambda: os.remove("outdir/secret"))
if os.remove in os.supports_dir_fd:
    sub = os.open("sub", os.O_RDONLY)
    os.remove("out3", dir_fd=sub)                       # folder/out3 leads outside, sub/out3 not
    os.mkdir("d", dir_fd=sub)
    os.rename("d", "e", src_dir_fd=sub, dst_dir_fd=sub)
    os.rmdir("e", dir_fd=sub)
    code = os.open(HERE, os.O_RDONLY)
    refused("dir_fd", lambda: os.remove("no-such-file", dir_fd=code))
    refused("dir_fd rename", lambda: os.rename("no-such-file", "x", src_dir_fd=code))
print("as expected")
"""


def test_removing_and_renaming_concern_the_name(places):
    folder, outside = places
    secret = outside / "data.csv"
    (folder / "sub").mkdir()
    for name in (folder / "new", folder / "sub" / "out3"):
        name.write_text("x", encoding="utf-8")
    if not linked(secret, folder / "out"):
        pytest.skip("no links here")
    for link in (folder / "out2", folder / "out3"):
        assert linked(secret, link)
    assert linked(outside, folder / "outdir") and linked(folder / "vsm.json", outside / "in")
    done = subprocess.run([sys.executable, "-c", NAMES, str(folder), str(outside)],
                          capture_output=True, encoding="utf-8", env=os.environ
                          | {"PYTHONPATH": str(SRC), "PYTHONDONTWRITEBYTECODE": "1"})
    assert done.stdout == "as expected\n", done.stderr
    assert secret.read_text(encoding="utf-8") == SECRET and (outside / "in").is_symlink()


def test_a_link_as_out_leaves_no_temporary_folder(places):
    folder, outside = places
    (folder / "sub").mkdir()
    if not linked(outside / "data.csv", folder / "sub" / "out.txt"):
        pytest.skip("no links here")
    assert linked(outside / "data.csv", folder / "part.txt")
    _, made, kept = session(folder, [run("template", "--out", "sub/out.txt", "--overwrite"),
                                     run("template", "--out", "part.txt")], write=True)
    assert not made.is_error, read(made)
    assert not (folder / "sub" / "out.txt").is_symlink() and kept.is_error
    assert not list(folder.rglob(".tmp-*"))
    assert (outside / "data.csv").read_text(encoding="utf-8") == SECRET


PARENT = r"""
import os, subprocess, sys, time
sandbox, folder = sys.argv[1:]
subprocess.Popen([sys.executable, "-E", "-P", "-B", sandbox, folder, "0", str(os.getpid()), "fit",
                  "--json", "yb.txt", "--starts", "100000", "--max-seconds", "600"], cwd=folder,
                 stdin=subprocess.DEVNULL)
time.sleep(600)
"""


@pytest.mark.skipif(sys.version_info < (3, 11), reason="the connector needs Python 3.11")
def test_a_run_ends_when_its_parent_is_gone(places):
    """On every system: the run holds the pipe of the stand-in server, so that the pipe ends
    only when both are gone."""
    folder, _ = places
    parent = subprocess.Popen(
        [sys.executable, "-c", PARENT, os.path.join(HERE, "_sandbox.py"), str(folder)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    time.sleep(3)
    parent.kill()
    out, _ = parent.communicate(timeout=10)
    assert b"rror" not in out, out          # it was at work, and did not fail before


@pytest.mark.skipif(sys.platform != "linux", reason="finds the processes in /proc")
@pytest.mark.parametrize("sig", ["SIGKILL", "SIGTERM"])
def test_a_killed_server_leaves_no_run(places, sig):
    sdk()
    folder, _ = places
    server = subprocess.Popen([sys.executable, "-m", "starkfield", "mcp", str(folder)],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, encoding="utf-8")

    def send(message):
        server.stdin.write(json.dumps({"jsonrpc": "2.0"} | message) + "\n")
        server.stdin.flush()

    try:
        send({"id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": "test", "version": "1"}}})
        server.stdout.readline()
        send({"method": "notifications/initialized"})
        send({"id": 2, "method": "tools/call", "params": {
            "name": "run", "arguments": {"command": "fit", "arguments": LONG}}})
        for _ in range(200):
            if children(folder):
                break
            time.sleep(0.05)
        time.sleep(1)
        assert children(folder)
        server.send_signal(getattr(signal, sig))
        server.wait(10)
        for _ in range(60):
            if not children(folder):
                break
            time.sleep(0.05)
        assert not children(folder)
    finally:
        server.kill()
        for pid in children(folder):                    # of a failed test only
            os.kill(pid, signal.SIGKILL)
        server.stdin.close()
        server.stdout.close()


# ---------------------------------------------------------------- the process and the protocol

def test_without_the_sdk_one_line(places):
    folder, _ = places
    code = ("import sys; sys.modules['mcp'] = None; from starkfield.cli import main; "
            "sys.exit(main(['mcp', sys.argv[1]]))")
    done = subprocess.run([sys.executable, "-c", code, str(folder)], capture_output=True,
                          encoding="utf-8")
    assert done.returncode == 1 and done.stdout == "" and done.stderr.count("\n") == 1
    assert "starkfield[mcp]" in done.stderr
    assert ("3.11" in done.stderr) == (sys.version_info < (3, 11))


def test_arguments_are_counted_as_windows_gets_them():
    with pytest.raises(_connector.headless.Usage, match="characters"):
        _connector.prepare("levels", ['"' * 20_000], False)      # each becomes two characters
    _connector.prepare("levels", ["x" * 29_000], False)


def test_a_file_that_goes_while_the_list_is_made(places, monkeypatch):
    folder, _ = places
    size = os.path.getsize

    def gone(path):
        if Path(path).name == "mh.csv":
            raise FileNotFoundError(path)
        return size(path)

    monkeypatch.setattr(os.path, "getsize", gone)
    assert [f["name"] for f in _connector.listing(str(folder))["files"]] == ["vsm.json", "yb.txt"]


def test_the_limit_of_a_fit(places, monkeypatch):
    folder, _ = places
    problem = files.load_problem(folder / "yb.txt")
    monkeypatch.setattr(cli, "default_time", lambda args, method: 50 if method in TIMED else None)
    for extra, seconds in ([[], 50], [["--max-seconds", "7"], 7], [["--method", "lm"], None]):
        args = cli._parser(False).parse_args(["fit", "yb.txt", *extra])
        assert cli._fit_options(args, problem, False).get("max_seconds") == seconds

    def limit(*words):
        return _connector.prepare(words[0], list(words[1:]), False)[1]

    grace, most = _connector.GRACE, _connector.MOST
    assert limit("fit", "yb.txt", "--max-seconds", "7") == 7 + grace
    assert limit("fit", "yb.txt", "--method", "multistart", "--explain",
                 "--max-seconds", "10") == 20 + grace
    assert limit("fit", "yb.txt", "--explain", "--max-seconds", "10") == most    # method unknown
    assert limit("fit", "yb.txt", "--certify", "--max-seconds", "100") == 200 + grace
    assert limit("fit", "yb.txt", "--max-seconds", "nan") == most
    for method in ("de", "lm", "annealing", "basinhopping"):       # they take no --max-seconds
        assert limit("fit", "yb.txt", "--method", method) == most
    assert limit("fit", "yb.txt") == most       # the run ends itself, if its method has a limit
    assert limit("levels", "yb.txt") == _connector.LIMIT


def test_the_note_on_the_time_only_where_it_is_true(places):
    folder, _ = places
    lm = PROJECT | {"search": {"method": "lm"}}
    _, by_default, by_word, by_project = session(folder, [
        run("fit", "yb.txt", "--starts", 2), run("fit", "yb.txt", "--method", "lm"),
        run("fit", "-", project=lm)])
    assert any("50 s" in n for n in read(by_default)["warnings"])
    for result in (by_word, by_project):
        assert not result.is_error and "50 s" not in result.content[0].text


def test_the_message_of_a_method_without_a_time_limit(places, monkeypatch):
    anyio = sdk()
    folder, _ = places
    monkeypatch.setattr(_connector, "MOST", 1.0)
    out = anyio.run(_connector.run_command, str(folder), False, "fit",
                    ["yb.txt", "--method", "de"])
    message = out["error"]["message"]
    assert "ended after 1 s" in message and "de, lm" in message
    assert "shorter --max-seconds" not in message


def test_the_message_of_a_run_that_ended_itself(places, monkeypatch, tmp_path):
    anyio = sdk()
    folder, _ = places
    (tmp_path / "_sandbox.py").write_text('import sys\nsys.exit("Timeout (0:01:50)!")\n',
                                          encoding="utf-8")
    monkeypatch.setattr(_connector, "HERE", str(tmp_path))
    out = anyio.run(_connector.run_command, str(folder), False, "fit", ["yb.txt"])
    assert "ended itself, at its time limit" in out["error"]["message"]


SHORT = r"""
import sys
from starkfield import _sandbox
_sandbox.GRACE = 2 - _sandbox.SECONDS
sys.exit(_sandbox.main())
"""


def test_a_run_ends_itself_after_the_default_time(places):
    folder, _ = places
    done = subprocess.run(
        [sys.executable, "-c", SHORT, str(folder), "0", str(os.getpid()), "fit", "--json",
         "yb.txt", "--starts", "100000"], cwd=folder, capture_output=True, encoding="utf-8",
        timeout=40, env=os.environ | {"PYTHONPATH": str(SRC), "PYTHONDONTWRITEBYTECODE": "1"})
    assert done.returncode != 0 and "Timeout (0:00:02)!" in done.stderr, done.stderr[-500:]


LONG = ["yb.txt", "--starts", "100000", "--max-seconds", "600"]


def test_the_time_limit_ends_the_process(places, monkeypatch):
    anyio = sdk()
    folder, _ = places
    monkeypatch.setattr(_connector, "GRACE", 3.0 - 600.0)
    begin = time.monotonic()
    out = anyio.run(_connector.run_command, str(folder), False, "fit", LONG)
    assert time.monotonic() - begin < 20
    assert out["error"]["kind"] == "fit" and "ended after 3 s" in out["error"]["message"]
    if sys.platform == "linux":
        assert not children(folder)


def test_a_cancelled_run_ends_its_process(places):
    anyio = sdk()
    from mcp import Client, StdioServerParameters
    folder, _ = places
    server = StdioServerParameters(command=sys.executable, env=dict(os.environ),
                                   args=["-m", "starkfield", "mcp", str(folder)])

    async def talk():
        async with Client(server) as client:
            with pytest.raises(Exception, match="(?i)timed out|timeout"):
                await client.call_tool("run", {"command": "fit", "arguments": LONG},
                                       read_timeout_seconds=3)
            begin = time.monotonic()         # one run at a time: this waits for the fit to end
            done = await client.call_tool("run", {"command": "symmetry", "arguments": ["D2d"]},
                                          read_timeout_seconds=30)
            assert not done.is_error and time.monotonic() - begin < 20
            if sys.platform == "linux":
                assert not children(folder)

    anyio.run(talk)


def test_only_the_protocol_on_the_standard_output_and_no_process_left(places):
    sdk()
    folder, _ = places
    server = subprocess.Popen([sys.executable, "-m", "starkfield", "mcp", str(folder)],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, encoding="utf-8")
    lines = []

    def send(method, params=None, number=None):
        message = {"jsonrpc": "2.0", "method": method, "params": params or {}}
        server.stdin.write(json.dumps(message | ({"id": number} if number else {})) + "\n")
        server.stdin.flush()

    def answer(number):
        while True:
            lines.append(server.stdout.readline())
            message = json.loads(lines[-1])                 # nothing but JSON on this stream
            assert message["jsonrpc"] == "2.0"
            if message.get("id") == number:
                return message["result"]

    def call(number, *arguments):
        send("tools/call", {"name": "run", "arguments": {"command": arguments[0],
                                                         "arguments": list(arguments[1:])}}, number)

    try:
        send("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                            "clientInfo": {"name": "test", "version": "1"}}, 1)
        answer(1)
        send("notifications/initialized")
        call(2, "levels", "yb.txt", "--field", "0", "0", "150")          # warns
        assert any("pulsed" in w for w in answer(2)["structuredContent"]["warnings"])
        call(3, "fit", *LONG)
        for _ in range(200):
            if sys.platform != "linux" or children(folder):
                break
            time.sleep(0.05)
        assert sys.platform != "linux" or children(folder)      # there is a run to be ended
        time.sleep(0.5)
        server.stdin.close()                                # the client goes away
        assert server.wait(20) == 0
        rest = server.stdout.read()
        assert all(json.loads(line)["jsonrpc"] == "2.0" for line in rest.splitlines())
        if sys.platform == "linux":
            assert not children(folder)
    finally:
        if server.poll() is None:
            server.kill()
        server.stdout.close()
        server.stderr.close()


NOISY = r"""
import os, sys, warnings
from starkfield import _sandbox
real = _sandbox._import_starkfield
def noisy():
    real()
    print("PRINTED")
    os.write(1, b"WRITTEN IN C\n")
_sandbox._import_starkfield = noisy
sys.exit(_sandbox.main())
"""


def test_what_a_library_prints_is_not_in_the_document(places):
    folder, _ = places
    done = subprocess.run(
        [sys.executable, "-c", NOISY, str(folder), "0", str(os.getpid()), "symmetry", "--json", "D2d"],
        cwd=folder, capture_output=True, encoding="utf-8",
        env=os.environ | {"PYTHONPATH": str(SRC), "PYTHONDONTWRITEBYTECODE": "1"})
    assert json.loads(done.stdout)["format"] == "starkfield-symmetry", done.stderr
    assert "PRINTED" in done.stderr and "WRITTEN IN C" in done.stderr
