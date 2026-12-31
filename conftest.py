"""Doctests of src/starkfield: the modules of the desktop program that need Qt are left out where it is
not installed. For every test: it leaves the log as it was."""
import logging
from importlib.util import find_spec
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def the_log_stays_as_it_was():
    """No test, example or listing silences the warnings of what runs after it."""
    yield
    names = [n for n in logging.root.manager.loggerDict if n.startswith("starkfield")]
    logs = [logging.getLogger(n) for n in ("starkfield", *names)]
    changed = [log.name for log in logs if log.level or log.disabled or not log.propagate]
    off = logging.root.manager.disable
    for log in logs:                       # the tests after this one see the log again
        log.disabled, log.propagate = False, True
        log.setLevel(logging.NOTSET)
    logging.disable(logging.NOTSET)
    assert not changed and not off


GUI = Path(__file__).parent / "src" / "starkfield" / "gui"
if find_spec("PySide6") and find_spec("pyqtgraph"):
    from starkfield.gui import load_icu

    load_icu()
    collect_ignore = []
else:
    collect_ignore = [str(p) for p in GUI.glob("*.py")
                      if "\nfrom PySide6" in p.read_text(encoding="utf-8")]
