"""The registry of readers: tables, detection by content and extension, parts, add-ons."""
import logging
import subprocess
import sys
from importlib import metadata

import numpy as np
import pytest

from starkfield import readers
from starkfield.readers import Table, detect, formats, read, read_all, reader


@pytest.fixture
def registry(monkeypatch):
    """A copy of the registry, so that formats made here do not stay."""
    formats()
    monkeypatch.setattr(readers, "_FORMATS", dict(readers._FORMATS))


def test_table():
    table = Table({"a": [1, 2], "b": [3, 4]}, {"a": "T"})
    assert len(table) == 2 and table["b"].dtype == float and table.units == {"a": "T", "b": ""}
    with pytest.raises(KeyError, match="there are a, b"):
        table["c"]
    for columns, units in [({}, {}), ({"a": [1], "b": [1, 2]}, {}), ({"a": np.ones((2, 2))}, {}),
                           ({"a": [1]}, {"z": "T"})]:
        with pytest.raises(ValueError):
            Table(columns, units)


def test_built_in_formats():
    assert {"text", "xlsx", "npy", "npz", "hdf5", "quantum-design", "bruker-bes3t",
            "bruker-esp"} <= set(formats())


def test_detection(tmp_path, registry):
    @reader("lab", extensions=(".dat",), sniff=lambda head: head.startswith(b"LAB"))
    def lab(path):
        return [Table({"x": [1.0]}), Table({"x": [2.0]}, label="second")]

    @reader("other", extensions=(".dat",), sniff=lambda head: head.startswith(b"LAB"))
    def other(path):
        return [Table({"x": [1.0]})]

    path = tmp_path / "a.dat"
    path.write_text("1 2\n")
    assert detect(path) == ["text"]                 # the sniffing formats have said no
    path.write_text("LAB\n")
    assert detect(path) == ["lab", "other"]
    with pytest.raises(ValueError, match="it could be lab, other"):
        read_all(path)
    table = read(path, format="lab", part="second")
    assert (table["x"][0], table.source, table.format) == (2.0, "a.dat", "lab")
    assert read(path, "lab", part=0)["x"][0] == 1
    for part, message in [(None, "holds 2 tables"), (5, "no part 5"), ("third", "0 tables")]:
        with pytest.raises(ValueError, match=message):
            read(path, "lab", part=part)
    with pytest.raises(ValueError, match="unknown format"):
        read(path, "nonsense")
    (tmp_path / "a.bin").write_bytes(b"\x01\x02")
    with pytest.raises(ValueError, match="not recognised"):
        read(tmp_path / "a.bin")


def test_registering(registry):
    with pytest.raises(ValueError, match="exists"):
        reader("text")(lambda path: [])
    reader("text", replace=True)(lambda path: [])
    with pytest.raises(ValueError, match="starts with a dot"):
        reader("new", extensions=("dat",))(lambda path: [])


def test_a_broken_add_on_is_reported(monkeypatch, caplog, registry):
    broken = metadata.EntryPoint("broken", "no_such_module_here", "starkfield.readers")
    monkeypatch.setattr(metadata, "entry_points", lambda group: [broken])
    monkeypatch.setattr(readers, "_loaded", False)
    with caplog.at_level(logging.WARNING):
        assert "text" in formats()
    assert "no_such_module_here" in caplog.text


@pytest.mark.parametrize("module, known, register", [
    ("starkfield.readers", "formats", "reader('slow')(lambda path: [])"),
    ("starkfield.fit.datasets", "kinds", "kind('slow')(type('Slow', (DataSet,), {}))")])
def test_threads_see_every_reader_and_kind(module, known, register):
    """Eight threads ask at once in a fresh interpreter while an add-on takes 0.3 s to load and,
    while it loads, asks for the list itself."""
    code = f"""
import threading, time
from importlib import metadata
from {module} import *
from {module} import {known}

class Slow:
    value = "slow"
    def load(self):
        time.sleep(0.3)
        {known}()
        {register}

metadata.entry_points = lambda group: [Slow()]
start, seen = threading.Barrier(8), []
def ask():
    start.wait()
    seen.append(tuple({known}()))
threads = [threading.Thread(target=ask) for _ in range(8)]
[t.start() for t in threads]
[t.join(60) for t in threads]
assert len(seen) == 8 and len(set(seen)) == 1 and "slow" in seen[0] and len(seen[0]) > 4, seen
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)
