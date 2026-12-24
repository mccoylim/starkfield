"""tools/make_ndgao3_fieldmap.py: what it says it changes, on a small file of the same layout."""
import runpy
from pathlib import Path

import numpy as np
import pytest

TOOL = Path(__file__).parents[1] / "tools" / "make_ndgao3_fieldmap.py"


def test_crop_and_bin(tmp_path):
    h5py = pytest.importorskip("h5py")
    B = np.linspace(0, 3, 121)
    f = np.linspace(-390, 390, 2001)
    for name in ("sigma_B-parallel-c", "pi_B-parallel-c", "pi_B-parallel-b"):
        with h5py.File(tmp_path / f"NGO_{name}.mat", "w") as h:
            h["B"], h["f"], h["transmission"] = B, f, np.add.outer(f / 1000, B)   # T = f/1000 + B
    out = tmp_path / "out.npz"
    runpy.run_path(str(TOOL))["main"](tmp_path, out)
    data = np.load(out)
    assert sorted(data) == ["B_b", "B_c", "T_pi_b", "T_pi_c", "T_sigma_c", "f_b", "f_c"]
    for name, low, high in (("sigma_c", 0.0, 0.85), ("pi_c", 0.0, 0.85), ("pi_b", 1.8, 3.0)):
        B_out, f_out = data[f"B_{name[-1]}"], data[f"f_{name[-1]}"]
        assert B_out.min() == pytest.approx(low) and B_out.max() == pytest.approx(high)
        assert 205 < f_out.min() and f_out.max() < 300
        assert np.diff(f_out) == pytest.approx(5 * (f[1] - f[0]))    # mean of five pixels
        assert data[f"T_{name}"] == pytest.approx(np.add.outer(f_out / 1000, B_out), abs=2e-3)
