"""examples/05_cawo4.py when the certificate is not finished in its time."""
import contextlib
import importlib
import io
import runpy
from pathlib import Path
from types import SimpleNamespace

import starkfield

EXAMPLE = Path(__file__).parents[1] / "examples" / "05_cawo4.py"
NAMES = ["B20", "B40", "B44", "B60", "B64"]


class Fit:
    """A stand-in for the refits with J mixing, which are not looked at here."""

    def __init__(self, *args, **options):
        pass

    def fit(self, **options):
        values = dict.fromkeys(NAMES, 0.0)
        return SimpleNamespace(minima=[SimpleNamespace(chi2=1.0, params=values)], chi2=1.0,
                               rms=1.0, values=values, scaled_errors=values)


def test_no_certificate_is_claimed(monkeypatch):
    certify = importlib.import_module("starkfield.fit.certify")
    uncertainty = importlib.import_module("starkfield.fit.uncertainty")
    real = certify.certify
    monkeypatch.setattr(certify, "certify",
                        lambda *args, **options: real(*args, max_seconds=1e-9, **options))
    monkeypatch.setattr(starkfield, "LevelFit", Fit)
    monkeypatch.setattr(uncertainty, "leave_one_out", lambda result: SimpleNamespace(rms=1.0))
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        r = runpy.run_path(str(EXAMPLE))["main"]()
    text = out.getvalue()
    for part in r.values():
        assert not part["finished"] and part["regions"] is None and part["gap"] > 1
    assert "certified minimum" not in text and text.count("uncertified best") == 2
    assert text.count("finished False") == 2 and text.count("not listed") == 2
