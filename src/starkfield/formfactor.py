"""Magnetic form factors <j_n(Q)> and the dipole approximation.

Coefficients: P. J. Brown, International Tables for Crystallography Vol. C, section 4.4.5, as
tabulated by the ILL CCSL; ``data/formfactor/brown_jn.json`` lists the source and the corrections.
With s = Q / (4 pi) and Q in 1/angstrom,

    <j0> = A exp(-a s^2) + B exp(-b s^2) + C exp(-c s^2) + D
    <jn> = s^2 [A exp(-a s^2) + B exp(-b s^2) + C exp(-c s^2) + D],   n = 2, 4, 6.

>>> float(round(form_factor("Er3+", 0.0), 2))
1.0
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .radial import parse_ion, shell_of

_DATA = Path(__file__).parent / "data" / "formfactor" / "brown_jn.json"


@lru_cache(maxsize=None)
def _tables() -> dict[str, dict[str, list[float]]]:
    return json.loads(_DATA.read_text(encoding="utf-8"))["tables"]


def available(n: int = 0) -> list[str]:
    """Ions with a tabulated <j_n>, written like "Er3" (element and charge)."""
    return list(_tables()[f"j{n}"])


def coefficients(ion: str, n: int = 0) -> np.ndarray:
    """[A, a, B, b, C, c, D] of <j_n> for ``ion`` ("Er3+", "Fe", "Ni+")."""
    element, charge = parse_ion(ion)
    table = _tables().get(f"j{n}")
    if table is None:
        raise ValueError("n must be 0, 2, 4 or 6")
    try:
        return np.array(table[f"{element}{charge}"])
    except KeyError:
        raise KeyError(f"no <j{n}> coefficients for {ion!r}") from None


def radial_bessel(ion: str, Q: float | np.ndarray, n: int = 0) -> np.ndarray:
    """<j_n(Q)> at momentum transfer ``Q`` in 1/angstrom."""
    A, a, B, b, C, c, D = coefficients(ion, n)
    s2 = (np.asarray(Q, dtype=float) / (4 * np.pi)) ** 2
    value = A * np.exp(-a * s2) + B * np.exp(-b * s2) + C * np.exp(-c * s2) + D
    return value if n == 0 else s2 * value


def hund_lande_g(ion: str) -> float:
    """Lande g of the Hund's-rule ground multiplet (LS coupling) of a d or f ion."""
    ell, n = shell_of(ion)
    half = 2 * ell + 1
    S = min(n, 2 * half - n) / 2
    m = n if n <= half else n - half  # electrons of the last, unfilled spin direction
    L = m * (half - m) / 2
    J = abs(L - S) if n <= half else L + S
    if J == 0:
        raise ValueError(f"the ground multiplet of {ion!r} has J = 0")
    return 1.5 + (S * (S + 1) - L * (L + 1)) / (2 * J * (J + 1))


def form_factor(ion: str, Q: float | np.ndarray, g: float | None = None) -> np.ndarray:
    """Dipole-approximation form factor f(Q) = <j0> + (2 - g)/g <j2> (an amplitude; the neutron
    cross-section carries f^2). Ref.: S. W. Lovesey, Theory of Neutron Scattering from Condensed
    Matter, Vol. 2 (1984).

    ``g`` is the Lande factor of the multiplet. For f ions it defaults to the Hund's-rule ground
    multiplet. For d ions it must be given (2 for a quenched orbital moment).
    """
    if g is None:
        if shell_of(ion)[0] == 2:
            raise ValueError("give g for a d ion (g = 2 if the orbital moment is quenched)")
        g = hund_lande_g(ion)
    f = radial_bessel(ion, Q, 0)
    if g != 2:
        f = f + (2 - g) / g * radial_bessel(ion, Q, 2)
    return f
