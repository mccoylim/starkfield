"""The desktop program: ``starkfield gui [project.json]``. Install it from the sources with
``pip install ".[gui]"``.

:mod:`.state` and :mod:`.job` hold everything that is not drawing and import no Qt; the other
modules need PySide6 and pyqtgraph. ``import starkfield`` loads none of this.
"""
from __future__ import annotations

__all__ = ["run"]

INSTALL = ("the desktop program needs PySide6 and pyqtgraph; install them with: "
           "pip install \".[gui]\" in the folder of the starkfield sources")


def run(project: str | None = None, theme: str = "system") -> int:
    """Open the window, with ``project`` if one is given, and wait until it is closed.

    theme : "system", "light" or "dark".
    """
    try:
        from .window import main
    except ImportError as error:
        raise ImportError(f"{INSTALL} ({error})") from None
    return main(project, theme)
