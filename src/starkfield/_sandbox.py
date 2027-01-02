# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""One ``run`` of the connector (:mod:`starkfield._connector`), in a process of its own:
``python -E -P -B .../_sandbox.py FOLDER WRITE SERVER COMMAND ARGUMENTS``. It ends itself when
the process SERVER is gone.

A hook of :func:`sys.addaudithook`, set before starkfield is imported, holds the files that the
command opens, lists or changes to FOLDER, and refuses sockets and new processes. It guards against
wrong or misled arguments, not against hostile code in the process. A file that is opened in C
raises no audit event: such a place calls ``sys.audit("starkfield.h5py", path, mode)`` first.
"""
import errno
import faulthandler
import mimetypes
import os
import site
import sys
import sysconfig
import threading
import time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
SECONDS = 50                    # --max-seconds of fit and report where none is given
GRACE = 60.0                    # s: what such a run gets beyond it before its process is ended
_WRITING = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
_CHANGES = ("os.mkdir", "os.remove", "os.rmdir", "os.rename", "os.truncate", "os.utime",
            "os.chmod", "os.chown")
_NEVER = ("socket.", "subprocess.", "os.system", "os.exec", "os.spawn", "os.posix_spawn",
          "os.fork", "os.startfile", "os.link", "os.symlink", "pty.spawn", "sqlite3.",
          "_winapi.CreateProcess", "_winapi.CreateJunction", "_winapi.CreateFile")


def _under(path: str, root: str, paths=os.path) -> bool:
    path, root = paths.normcase(path), paths.normcase(root)
    return path == root or path.startswith(root.rstrip(paths.sep) + paths.sep)


def _remote(path: str) -> bool:
    """A network or device path of Windows (\\\\server\\share, \\\\.\\name)."""
    return os.name == "nt" and path.replace("/", "\\").startswith("\\\\")


def inside(path, folder: str, follow: bool = True) -> str | None:
    """``path`` with links and ".." resolved, if that is ``folder`` or below it; else None. A
    network path outside the folder is not even looked at. ``folder``: resolved. Without
    ``follow`` a link that is the last part stays itself: it is what is removed or renamed."""
    text = os.fsdecode(path)
    if _remote(text) and not _under(os.path.normpath(text), folder):
        return None
    head, name = os.path.split(text)
    if follow or name in ("", ".", ".."):
        real = os.path.realpath(text)
    else:
        real = os.path.join(os.path.realpath(head or "."), name)
    return real if _under(real, folder) else None


def _folder_of(fd: int) -> str:
    """The path of an open folder, for a call that names a file relative to it."""
    if sys.platform == "darwin":
        import fcntl
        return os.fsdecode(fcntl.fcntl(fd, fcntl.F_GETPATH, bytes(1024)).split(b"\0")[0])
    return os.readlink(f"/proc/self/fd/{fd}")


def _python_folders() -> list[str]:
    """What the program itself is made of: Python, the installed packages and starkfield."""
    paths = sysconfig.get_paths()
    found = [paths[name] for name in ("stdlib", "platstdlib", "purelib", "platlib")]
    found += [*site.getsitepackages(), site.getusersitepackages(), HERE]
    return [os.path.realpath(p) for p in found]


class Guard:
    """The audit hook of one run."""

    def __init__(self, folder: str, write: bool):
        self.folder, self.write = os.path.realpath(folder), write
        self.code = _python_folders()
        self.recipes = ""                       # the user folder of recipes: read only

    def check(self, path, writing: bool, follow: bool = True) -> None:
        if isinstance(path, int):               # an open file; it passed when it was opened
            return
        text = os.fsdecode(path)
        if os.path.normcase(text) == os.path.normcase(os.devnull):
            return
        real = inside(text, self.folder, follow)
        if writing:
            if not self.write:
                why = "writing is off (the connector was started without --write)"
            elif real and any(p.startswith(".") and not p.startswith(".tmp-")
                              for p in Path(os.path.relpath(real, self.folder)).parts):
                why = "what has a name that begins with a dot is not written"
            elif real and not any(_under(real, c) and not _under(self.folder, c)
                                  for c in self.code):
                return
            else:
                why = "only files below the folder of the connector are written"
        else:
            if real or (not _remote(text)
                        or any(_under(os.path.normpath(text), c) for c in self.code)) \
                    and self._also_read(os.path.realpath(text)):
                return
            why = "only files below the folder of the connector are read"
        raise PermissionError(errno.EACCES, f"refused by the connector: {why}", text)

    def _also_read(self, real: str) -> bool:
        recipes, here = os.path.normcase(self.recipes), os.path.normcase(real)
        if here == recipes or here.endswith(".json") and os.path.dirname(here) == recipes:
            return True                         # that folder and its .json files, nothing below
        system = ["/sys/fs/cgroup/cpu.max",     # the CPU limit of a container
                  *mimetypes.knownfiles]        # openpyxl reads them
        return (real in map(os.path.realpath, system)
                or any(_under(real, c) for c in self.code))

    def __call__(self, event: str, args: tuple) -> None:
        if event == "open":
            path, mode, flags = args
            self.check(path, bool(flags & _WRITING) or any(c in (mode or "") for c in "wax+"))
        elif event == "starkfield.h5py":
            self.check(args[0], args[1] != "r")
        elif event in ("os.listdir", "os.scandir"):
            self.check("." if args[0] is None else args[0], False)
        elif event in _CHANGES:
            if event == "os.rename":
                named = ((args[0], args[2]), (args[1], args[3]))
            else:
                named = ((args[0], -1 if event == "os.truncate" else args[-1]),)
            for path, fd in named:
                if not isinstance(path, int) and fd not in (None, -1):
                    path = os.path.join(_folder_of(fd), os.fsdecode(path))
                self.check(path, True, event not in ("os.mkdir", "os.remove", "os.rmdir",
                                                     "os.rename"))
        elif event in ("tempfile.mkdtemp", "tempfile.mkstemp"):
            self.check(args[0], True, False)    # a refusal later is tried again without end on Windows
        elif event == "_winapi.CopyFile2":
            self.check(args[0], False)
            self.check(args[1], True)
        elif event.startswith(_NEVER) and event != "socket.gethostname":
            raise PermissionError(f"refused by the connector: {event} (no network, no new "
                                  "processes, no links)")


def _import_starkfield() -> None:
    """The starkfield that this file is part of, also where Python would not find it."""
    from importlib.util import module_from_spec, spec_from_file_location
    spec = spec_from_file_location("starkfield", os.path.join(HERE, "__init__.py"))
    sys.modules["starkfield"] = module = module_from_spec(spec)
    spec.loader.exec_module(module)


def _end_with(server: int) -> None:
    """End this process when the process ``server`` is gone, also if that one was killed."""
    if os.name == "nt":
        import ctypes
        kernel = ctypes.windll.kernel32
        kernel.OpenProcess.restype = ctypes.c_void_p
        kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        handle = kernel.OpenProcess(0x00100000, False, server)              # SYNCHRONIZE

        def wait():
            if handle:
                kernel.WaitForSingleObject(handle, 0xFFFFFFFF)              # without limit
            os._exit(1)
    else:
        def wait():
            while os.getppid() == server:
                time.sleep(0.2)
            os._exit(1)
    threading.Thread(target=wait, daemon=True).start()


def _default_time(args, method: str) -> int | None:
    """--max-seconds of a fit that has none, if its method takes one; the process then ends
    GRACE after it at the latest."""
    if method not in ("multistart", "stages"):
        return None
    twice = getattr(args, "explain", False) or getattr(args, "certify", False)
    faulthandler.dump_traceback_later(SECONDS * (2 if twice else 1) + GRACE, exit=True)
    args.said.append(f"No --max-seconds was given: the search was limited to {SECONDS} s. "
                     "--max-seconds S sets another limit.")
    return SECONDS


def main() -> int:
    folder, write, server, command, *arguments = sys.argv[1:]
    _end_with(int(server))
    guard = Guard(folder, write == "1")
    if command == "report":         # matplotlib reads and makes its font cache before the guard,
        os.chdir(HERE)              # and must not read a matplotlibrc of FOLDER while unguarded
        try:
            import matplotlib.font_manager  # noqa: F401
        except ImportError:
            pass
        os.chdir(folder)
    document = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)                   # what a library prints, also from C, is not in the document
    sys.stdout = sys.stderr
    sys.addaudithook(guard)
    _import_starkfield()
    from starkfield import cli, recipe
    guard.recipes = os.path.realpath(recipe.user_folder())
    cli.default_time = _default_time
    sys.stdout = document
    return cli.main([command, *arguments])


if __name__ == "__main__":
    sys.exit(main())
