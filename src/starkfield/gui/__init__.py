# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""The desktop program: ``starkfield gui [project.json]``. Install it with
``pip install "starkfield[gui]"``.

:mod:`.state` and :mod:`.job` hold everything that is not drawing and import no Qt; the other
modules need PySide6 and pyqtgraph. ``import starkfield`` loads none of this.
"""
from __future__ import annotations

import ctypes
import os
import sys

__all__ = ["run"]

INSTALL = ("the desktop program needs PySide6 and pyqtgraph; install them with: "
           "pip install \"starkfield[gui]\"")


def load_icu() -> None:
    """On Windows, load the ICU library of the system before Qt asks for it.

    Anaconda has an older icuuc.dll of its own, which Python finds first: Qt then fails with "The
    specified procedure could not be found".
    """
    if sys.platform == "win32":
        try:
            ctypes.WinDLL(os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32",
                                       "icuuc.dll"))
        except OSError:             # an old Windows without it: Qt reports what is missing
            pass


def run(project: str | None = None, theme: str = "system") -> int:
    """Open the window, with ``project`` if one is given, and wait until it is closed.

    theme : "system", "light" or "dark".
    """
    load_icu()
    try:
        from .window import main
    except ImportError as error:
        raise ImportError(f"{INSTALL} ({error})") from None
    return main(project, theme)
