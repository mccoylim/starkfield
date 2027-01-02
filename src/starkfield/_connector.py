# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""``starkfield mcp FOLDER``: for a chat app that cannot run commands, an MCP server on standard
input and output with the tools guide, schema, files and run. Every run is a process of its own,
held to FOLDER by :mod:`starkfield._sandbox`. The SDK is imported only in :func:`serve`.
"""
import io
import json
import os
import subprocess
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from typing import Literal

from . import __version__, cli, headless
from .io import _spelled
from ._sandbox import GRACE, HERE, inside

COMMANDS = ("new", "levels", "predict", "fit", "report", "data", "recipe", "formats", "symmetry",
            "convert", "spectrum", "charges", "template", "cite", "schema", "guide")
LIMIT = 300.0       # s: of a command that has no limit of its own
MOST = 3600.0       # s: of any run
_LISTED = 1000      # files
_ANSWER = 1_000_000             # bytes of the largest answer
_TWICE = 100_000                # bytes up to which an answer is also structured content
_ARGUMENTS = 30_000             # characters of all arguments; Windows takes 32 767 with the rest
_LOG = 20_000                   # characters of a run's log that go on to the standard error

_ORDER = ("Read the tool 'guide' first. In an answer read 'claim' before any number. A question "
          "(error kind 'question') is for the user: ask, do not choose the answer yourself.")


def _refuse_odd(words: list, where: str) -> None:
    """Refuse, before anything looks at them, words that no process can be given."""
    try:
        for word in words:
            word.encode("utf-8", "surrogateescape")
    except UnicodeEncodeError:
        raise headless.Usage("an argument is not valid Unicode", where) from None
    if any("\0" in word for word in words):
        raise headless.Usage("an argument holds the character NUL", where)
    # as Windows gets them: one line with quotes and backslashes added, counted in UTF-16
    size = len(subprocess.list2cmdline(words).encode("utf-16-le", "surrogatepass")) // 2
    if size > _ARGUMENTS:
        raise headless.Usage(f"the arguments are {size} characters long on a command line, more "
                             f"than {_ARGUMENTS}; a project is given as 'project'", where)


def prepare(command: str, arguments: list, write: bool) -> tuple[list, float, bool]:
    """(arguments of the process, its time limit, whether it reads the standard input). Raises
    what is refused."""
    _refuse_odd([command, *arguments], "arguments")
    if command not in COMMANDS:
        raise headless.Usage(f"{command!r} is not run here; commands: {', '.join(COMMANDS)}",
                             "command")
    argv = [command, "--json", *arguments]
    args = cli._parser(True).parse_args(argv)
    why = ("--workers is refused: a run is one process" if getattr(args, "workers", None)
           is not None else
           "--user is refused: the user folder of recipes is not written; use --out"
           if getattr(args, "user", None) is not None else
           "writing is off: the connector was started without --write"
           if not write and (command == "report" or args.out is not None) else "")
    if why:
        raise headless.Usage(why, f"starkfield {command}")
    limit = LIMIT
    if command in ("fit", "report"):
        # only the run knows the method of the project, and with it whether a limit applies
        seconds, limit, explain = args.max_seconds, MOST, getattr(args, "explain", False)
        timed = args.method in ("multistart", "stages") or args.method is None and not explain
        if seconds is not None and timed:
            limit = seconds * (2 if explain or getattr(args, "certify", False) else 1) + GRACE
    stdin = any(value == "-" for name, value in vars(args).items() if name != "out")
    return argv, limit if 0 < limit < MOST else MOST, stdin


async def process(argv: list, text: bytes, limit: float, cwd: str) -> tuple:
    """(exit code, or None if it was ended at ``limit``; standard output, or its size if that is
    far too large for an answer; standard error). The process is ended too when the call is
    cancelled."""
    import anyio
    with tempfile.TemporaryFile() as given, tempfile.TemporaryFile() as out, \
            tempfile.TemporaryFile() as log:
        given.write(text)
        given.seek(0)
        child = subprocess.Popen(argv, stdin=given, stdout=out, stderr=log, cwd=cwd,
                                 env=os.environ | {"MPLBACKEND": "Agg"},
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            with anyio.move_on_after(limit):
                while child.poll() is None:
                    await anyio.sleep(0.02)
        finally:
            code = child.poll()
            if code is None:
                child.kill()
                child.wait()
        size = os.fstat(out.fileno()).st_size
        out.seek(0)
        log.seek(0)
        said = size if size > 8 * _ANSWER else out.read().decode("utf-8", "replace")
        return code, said, log.read().decode("utf-8", "replace")


def _too_large(size: int) -> dict:
    return headless.error_document(
        "usage", f"the answer is {size / 1e6:.1f} MB, more than {_ANSWER / 1e6:g} MB, and is not "
        "sent. Ask for less (fewer --points or --draws, larger steps of --T or --B, one --part of "
        "a file), or write it to a file with --out (a connector started with --write).",
        "arguments")


async def run_command(root: str, write: bool, command: str, arguments: list,
                      project: dict | None = None) -> dict:
    """The document of one command, run in the folder ``root``."""
    try:
        with redirect_stdout(io.StringIO()) as shown:
            argv, limit, stdin = prepare(command, arguments, write)
        if (project is None) == stdin:
            raise headless.Usage("give 'project' together with '-' as the argument that stands for "
                                 "it, or neither", "project")
    except headless.Usage as error:
        return headless.error_document("usage", str(error), error.where)
    except SystemExit:                      # --help
        return {"format": "starkfield-help", "version": 1, "text": shown.getvalue()}
    child = [sys.executable, "-E", "-P", "-B", "-X", "utf8", os.path.join(HERE, "_sandbox.py"),
             root, "1" if write else "0", str(os.getpid()), *argv]
    text = b"" if project is None else json.dumps(project).encode()
    code, out, log = await process(child, text, limit, root)
    sys.stderr.write(log[-_LOG:])       # a client that does not read it must not stop the server
    fit = command in ("fit", "report")
    if code is None or code and "Timeout (" in log:         # by this server, or by itself
        when = f"was ended after {limit:g} s" if code is None else "ended itself"
        less = ("Ask for less." if not fit else
                "Ask for fewer --starts or a shorter --max-seconds." if limit < MOST else
                "Ask for fewer --starts. de, lm, annealing and basinhopping take no "
                "--max-seconds; the other methods end their search at it.")
        document = headless.error_document(
            "fit" if fit else "internal",
            f"the process {when}, at its time limit: there is no result. {less}")
    elif isinstance(out, int):
        document = _too_large(out)
    else:
        try:
            document = json.loads(out)
        except ValueError:
            last = (log.strip().splitlines() or ["nothing was said"])[-1]
            document = headless.error_document(
                "internal", f"the process ended with code {code} and no document: {last}")
    if not isinstance(document, dict):      # 'formats' is an array; structured content is an object
        document = {"format": f"starkfield-{command}", "version": 1, command: document}
    return document


def listing(root: str, folder: str = ".") -> dict:
    """Names and sizes of the files below ``folder``; hidden ones and links that lead out of
    ``root`` are left out."""
    try:
        _refuse_odd([folder], "folder")
    except headless.Usage as error:
        return headless.error_document("usage", str(error), error.where)
    top = inside(os.path.join(root, folder), root)
    if top is None or not os.path.isdir(top):
        return headless.error_document("file", "not a folder below the folder of the connector",
                                       folder)
    found = []
    for path, folders, names in os.walk(top):
        folders[:] = sorted(n for n in folders
                            if not n.startswith(".") and inside(os.path.join(path, n), root))
        for name in sorted(n for n in names if not n.startswith(".")):
            shown = os.path.join(path, name)
            real = inside(shown, root)
            if real and os.path.isfile(real):
                if len(found) == _LISTED:
                    return {"format": "starkfield-files", "version": 1, "files": found,
                            "more": True}
                try:
                    size = os.path.getsize(real)
                except OSError:             # removed since the folder was read
                    continue
                found.append({"name": Path(os.path.relpath(shown, root)).as_posix(),
                              "bytes": size})
    return {"format": "starkfield-files", "version": 1, "files": found, "more": False}


def serve(folder: str, write: bool = False) -> None:
    """Serve until the client closes the standard input."""
    import anyio
    from mcp.server import MCPServer
    from mcp.types import CallToolResult, TextContent

    if not os.path.isdir(folder):
        raise ValueError(f"{folder} is not a folder")
    root, one = os.path.realpath(folder), anyio.Lock()
    access = (f"Files are read only below {root}; paths are relative to it. "
              + ("Files are written only there too; an existing one needs --overwrite."
                 if write else "Writing is off."))
    server = MCPServer("starkfield", version=__version__, instructions=f"{_ORDER} {access}",
                       log_level="WARNING")

    def answer(document: dict) -> CallToolResult:
        text = _spelled(json.dumps(document, ensure_ascii=False))
        size = len(text.encode())
        if size > _ANSWER:
            document = _too_large(size)
            text = json.dumps(document)
        return CallToolResult(
            content=[TextContent(type="text", text=text)],
            structured_content=json.loads(text) if len(text) <= _TWICE else None,
            is_error=document.get("format") == "starkfield-error")

    def guide(topic: Literal[headless.TOPICS] = "start") -> str:
        return headless.guide(topic)

    def schema(name: Literal["project", "recipe", "result"] = "project") -> CallToolResult:
        from .schema import schema as made
        return answer(made(name))

    def files(folder: str = ".") -> CallToolResult:
        return answer(listing(root, folder))

    async def run(command: str, arguments: list[str] | None = None,
                  project: dict | None = None) -> CallToolResult:
        async with one:
            return answer(await run_command(root, write, command, arguments or [], project))

    server.tool(structured_output=False, description="How to work with starkfield (crystal-field "
                "levels, spectra and fits), written for you. Read this first.")(guide)
    server.tool(description="JSON Schema of a project file, a recipe file or a fit result.")(schema)
    server.tool(description="Names and sizes of the files in the connector's folder.")(files)
    server.tool(description=f"Run one starkfield command and get its JSON document. command: one "
                f"of {', '.join(COMMANDS)}. arguments: as on the command line, without --json; "
                "['--help'] lists them. project: a project (or result) object, read where an "
                f"argument is '-'. {_ORDER} {access}")(run)
    server.run("stdio")
