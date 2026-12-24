"""Make examples/literature/nd_ndgao3_hiraishi2026.npz from the open data of Hiraishi et al.

Data: doi:10.5281/zenodo.17584847 (CC-BY 4.0), MATLAB v7.3 (HDF5) files with B (T), f (GHz
relative to 341644 GHz) and transmission(f, B). Changes: three of the four files (sigma and pi with
B || c, pi with B || b); only 205-300 GHz (the satellite lines); only B = 0-0.85 T (c) or 1.8-3 T
(b); mean of 5 neighbouring frequency pixels; stored as 16-bit floats. Needs h5py.

    python tools/make_ndgao3_fieldmap.py FOLDER_WITH_THE_MAT_FILES [--out FILE]
"""
import argparse
from pathlib import Path

import h5py
import numpy as np

OUT = Path(__file__).parents[1] / "examples" / "literature" / "nd_ndgao3_hiraishi2026.npz"
WINDOW = (205.0, 300.0)                                    # GHz
BIN = 5
MAPS = {("sigma", "c"): (0.0, 0.85), ("pi", "c"): (0.0, 0.85), ("pi", "b"): (1.8, 3.0)}  # T


def main(folder, out=OUT):
    data = {}
    for (pol, axis), (low, high) in MAPS.items():
        with h5py.File(Path(folder) / f"NGO_{pol}_B-parallel-{axis}.mat") as h:
            B, f, t = h["B"][()], h["f"][()], h["transmission"][()]
        assert t.shape == (len(f), len(B)), (pol, axis)
        keep = (B > low - 1e-6) & (B < high + 1e-6)
        rows = np.flatnonzero((f > WINDOW[0]) & (f < WINDOW[1]))
        rows = rows[:len(rows) // BIN * BIN]
        data[f"B_{axis}"] = B[keep]
        data[f"f_{axis}"] = f[rows].reshape(-1, BIN).mean(axis=1)
        data[f"T_{pol}_{axis}"] = (t[rows][:, keep].reshape(-1, BIN, keep.sum()).mean(axis=1)
                                   .astype(np.float16))
    np.savez_compressed(out, **data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    main(args.folder, args.out)
