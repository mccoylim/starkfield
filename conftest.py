"""Doctests of src/starkfield: the modules of the desktop program that need Qt are left out where it is
not installed."""
from importlib.util import find_spec
from pathlib import Path

GUI = Path(__file__).parent / "src" / "starkfield" / "gui"
if find_spec("PySide6") and find_spec("pyqtgraph"):
    from starkfield.gui import load_icu

    load_icu()
    collect_ignore = []
else:
    collect_ignore = [str(p) for p in GUI.glob("*.py")
                      if "\nfrom PySide6" in p.read_text(encoding="utf-8")]
