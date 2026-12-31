# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Radial integrals <r^k>, Sternheimer shielding and transition-metal spin-orbit constants.

The tables in ``data/radial/`` are ported from PyCrystalField (GPL-3.0); each file header names
the original literature source.

>>> round(radial_integrals("Er3+")[2], 4)        # <r^2> in angstrom^2
0.2165
"""
from __future__ import annotations

import logging
import re
from functools import lru_cache
from pathlib import Path

from .constants import A0_ANGSTROM

log = logging.getLogger(__name__)

_DATA = Path(__file__).parent / "data" / "radial"

# elements in order of the filling of each open shell, starting at the group-3 element
_SERIES = {
    3: ("La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu", "Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm"),
    2: ("Sc Ti V Cr Mn Fe Co Ni Cu Zn", "Y Zr Nb Mo Tc Ru Rh Pd Ag Cd",
        "Lu Hf Ta W Re Os Ir Pt Au Hg"),
}


def parse_ion(name: str) -> tuple[str, int]:
    """Split an ion name into element and charge: "Er3+", "Er+3", "Er3" -> ("Er", 3).

    A bare sign means one ("Ni+" -> ("Ni", 1), "F-" -> ("F", -1)); no suffix means neutral.
    """
    m = re.fullmatch(r"\s*([A-Z][a-z]?)\s*(?:(\d*)([+-])|([+-])(\d+)|(\d*))\s*", name)
    if not m:
        raise ValueError(f"cannot read an ion name from {name!r}")
    element, n1, sign1, sign2, n2, bare = m.groups()
    if sign1:
        charge = int(n1 or 1) * (1 if sign1 == "+" else -1)
    elif sign2:
        charge = int(n2) * (1 if sign2 == "+" else -1)
    else:
        charge = int(bare or 0)
    return element, charge


def ion_name(name: str) -> str:
    """Canonical spelling of an ion name, e.g. "Er+3" -> "Er3+"."""
    element, charge = parse_ion(name)
    return element if charge == 0 else f"{element}{abs(charge)}{'+' if charge > 0 else '-'}"


def shell_of(name: str) -> tuple[int, int]:
    """(l, n) of the open d or f shell of a positive ion, e.g. "Er3+" -> (3, 11).

    Assumes the usual ionic filling (outer s electrons removed first).
    """
    element, charge = parse_ion(name)
    for ell, rows in _SERIES.items():
        for row in rows:
            symbols = row.split()
            if charge > 0 and element in symbols:
                n = symbols.index(element) + 3 - charge
                if 0 <= n <= 4 * ell + 2:
                    return ell, n
    raise ValueError(f"no open d or f shell known for {name!r}")


def _read(filename: str) -> dict[str, list[float]]:
    return {ion: [float(v) for v in values] for ion, (values, _) in _rows(filename).items()}


def _doubts(filename: str) -> dict[str, str]:
    """ion -> the reason why the file marks its row as doubtful."""
    return {ion: doubt for ion, (_, doubt) in _rows(filename).items() if doubt}


@lru_cache(maxsize=None)
def _rows(filename: str) -> dict[str, tuple[list[str], str]]:
    """ion -> (numbers, remark); the remark is an optional last column "doubtful: reason"."""
    out = {}
    for line in (_DATA / filename).read_text(encoding="utf-8").splitlines():
        if line and not line.startswith(("#", "ion,")):
            line, _, doubt = line.partition(",doubtful: ")
            ion, *values = line.split(",")
            out[ion_name(ion)] = values, doubt                    # "Zr+" -> "Zr1+"
    return out


@lru_cache(maxsize=None)
def _table() -> dict[str, dict]:
    """ion -> {"r": {k: <r^k> in angstrom^k}, "sigma": {k: shielding}}."""
    out: dict[str, dict] = {}
    for ion, v in _read("rare_earth.csv").items():
        out[ion] = {"sigma": dict(zip((2, 4, 6), v[:3])),
                    "r": {k: x * A0_ANGSTROM**k for k, x in zip((2, 4, 6), v[3:])}}
    for ion, v in _read("actinide.csv").items():
        out[ion] = {"sigma": {}, "r": {k: x * A0_ANGSTROM**k for k, x in zip((2, 4, 6), v)}}
    for ion, v in _read("transition_metal_r.csv").items():
        out[ion] = {"sigma": {}, "r": dict(zip((2, 4), v))}
    return out


def _entry(name: str) -> dict:
    key = ion_name(name)
    if key not in _table():
        raise KeyError(f"no radial integrals for {name!r}; pass <r^k> explicitly (rk=...)")
    return _table()[key]


def ions() -> list[str]:
    """Ions with tabulated radial integrals, in canonical spelling."""
    return list(_table())


def radial_integrals(ion: str, units: str = "angstrom", shielded: bool = False) -> dict[int, float]:
    """{k: <r^k>} of the open shell, in angstrom^k (default) or atomic units (``units="au"``).

    ``shielded=True`` multiplies by (1 - sigma_k), Sternheimer's correction for the screening of
    the external field by the closed shells. It is available for the lanthanides only; for other
    ions the bare values are returned. A warning is logged for rows that the data file marks as
    doubtful.
    """
    if units not in ("angstrom", "au"):
        raise ValueError("units must be 'angstrom' or 'au'")
    e = _entry(ion)
    doubt = _doubts("transition_metal_r.csv").get(ion_name(ion))
    if doubt:
        log.warning("the tabulated <r^k> of %s are doubtful: %s", ion, doubt)
    scale = {k: 1.0 if units == "angstrom" else A0_ANGSTROM**-k for k in e["r"]}
    screen = e["sigma"] if shielded else {}
    return {k: v * scale[k] * (1.0 - screen.get(k, 0.0)) for k, v in e["r"].items()}


def shielding_factors(ion: str) -> dict[int, float]:
    """Sternheimer factors {2: sigma_2, 4: ..., 6: ...}; empty when none are tabulated."""
    return dict(_entry(ion)["sigma"])


@lru_cache(maxsize=None)
def _soc() -> dict[str, float]:
    return {ion: abs(v[0]) for ion, v in _read("transition_metal_soc.csv").items()}


def spin_orbit(ion: str) -> float:
    """One-electron spin-orbit constant zeta (cm^-1, positive) of a transition-metal ion.

    A warning is logged for rows that the data file marks as doubtful.
    """
    key = ion_name(ion)
    if key not in _soc():
        raise KeyError(f"no sourced value of the spin-orbit constant of {ion!r} is known: give "
                       "zeta yourself, from a measurement or a calculation")
    doubt = _doubts("transition_metal_soc.csv").get(key)
    if doubt:
        log.warning("the tabulated spin-orbit constant of %s is doubtful: %s", ion, doubt)
    return _soc()[key]
