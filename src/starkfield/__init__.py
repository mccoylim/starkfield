# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""starkfield: crystal-field levels, spectra and fits for open-shell ions.

Submodules and the main classes are imported on first use, so ``import starkfield`` stays cheap.
"""
from __future__ import annotations

from importlib import import_module as _import_module

__version__ = "1.5.0"

# public name -> submodule that defines it
_EXPORTS = {
    "citation": "_citation",
    "Ion": "ion",
    "Shell": "shell",
    "free_ion": "freeion",
    "PointGroup": "symmetry",
    "CrystalField": "field",
    "Hamiltonian": "hamiltonian",
    "HyperfineLines": "hyperfine_lines",
    "clock_points": "clock",
    "spread": "clock",
    "draw_tensors": "clock",
    "LevelScheme": "levels",
    "LevelFit": "fit.levels",
}

__all__ = ["__version__", *_EXPORTS]


def __getattr__(name: str):
    if name in _EXPORTS:
        value = getattr(_import_module(f"{__name__}.{_EXPORTS[name]}"), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))
