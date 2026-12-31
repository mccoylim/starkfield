# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Magnetic form factors <j_n(Q)> and the dipole approximation.

Coefficients: P. J. Brown, International Tables for Crystallography Vol. C, section 4.4.5, as
tabulated by the ILL CCSL; ``data/formfactor/brown_jn.json`` lists the source and the corrections.
With s = Q / (4 pi) and Q in 1/angstrom,

    <j0> = A exp(-a s^2) + B exp(-b s^2) + C exp(-c s^2) + D
    <jn> = s^2 [A exp(-a s^2) + B exp(-b s^2) + C exp(-c s^2) + D],   n = 2, 4, 6.

These are fits, reported to be made for s up to 1.5 1/angstrom (3d, 4d and 5f ions; Q = 18.8) or 1.2
(4f ions; Q = 15.1). We know these limits from quotations of Brown (2004 edition, p. 461), not from the
book itself. Far beyond them the fits mean nothing: some exponents are negative, and <j0> of Mn2+ grows
without limit. A warning is logged there.

>>> float(round(form_factor("Er3+", 0.0), 2))
1.0
"""
from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path

import numpy as np

from .radial import _SERIES, parse_ion, shell_of

log = logging.getLogger(__name__)

_DATA = Path(__file__).parent / "data" / "formfactor" / "brown_jn.json"


_LANTHANIDES, _ACTINIDES = (set(row.split()) for row in _SERIES[3])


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
    """<j_n(Q)> at momentum transfer ``Q`` in 1/angstrom, up to about 15 (4f) or 19 (other ions)."""
    A, a, B, b, C, c, D = coefficients(ion, n)
    s2 = (np.asarray(Q, dtype=float) / (4 * np.pi)) ** 2
    limit = 1.2 if parse_ion(ion)[0] in _LANTHANIDES else 1.5
    if np.any(s2 > limit**2 * (1 + 1e-9)):
        log.warning("<j%d> of %s is used beyond the range of the fit, Q <= %.1f 1/angstrom", n, ion,
                    4 * np.pi * limit)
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


def form_factor(ion: str, Q: float | np.ndarray, g: float | None = None,
                moment: str | None = None) -> np.ndarray:
    """Dipole-approximation form factor f(Q), an amplitude; the neutron cross-section carries f^2.

    With <L> and <S> along the moment and g_s = 2 (S. W. Lovesey, Theory of Neutron Scattering from
    Condensed Matter, Vol. 2 (1984)),

        f = [L (<j0> + <j2>) + 2 S <j0>] / (L + 2 S) = <j0> + L / (L + 2 S) <j2> .

    ``moment`` says how L follows from ``g``:

    - "multiplet": a J multiplet with Lande factor g. L = (2 - g) J and L + 2 S = g J, so the
      coefficient of <j2> is (2 - g)/g. This is the default for f ions.
    - "spin": a spin whose orbital moment is quenched by the crystal field and partly restored by
      spin-orbit coupling, the usual case for 3d ions. L = (g - 2) S and L + 2 S = g S, so the
      coefficient is (g - 2)/g, of the opposite sign.

    ``g`` defaults to the Hund's-rule ground multiplet for "multiplet". For d ions ``g`` must be given
    (2 for a fully quenched orbital moment), and ``moment`` too if g is not 2.

    f describes the moment of one multiplet or one spin. Transitions between multiplets go as
    <j0> - <j2>; ``Neutron.spectrum(..., form_factor=ion)`` treats both, and also ions with J = 0 or
    g = 0, for which f does not exist.
    """
    if moment not in (None, "multiplet", "spin"):
        raise ValueError(f"moment must be 'multiplet' or 'spin', not {moment!r}")
    if moment is None and parse_ion(ion)[0] in _LANTHANIDES | _ACTINIDES:
        moment = "multiplet"
    if g is None:
        if moment != "multiplet":
            raise ValueError("give g for a d ion (g = 2 if the orbital moment is quenched)")
        g = hund_lande_g(ion)
    if g == 0 or not np.isfinite(g):
        raise ValueError(f"g = {g}: f is the moment at Q over the moment at Q = 0, which needs a "
                         "finite g other than 0; use Neutron.spectrum(..., form_factor=ion)")
    f = radial_bessel(ion, Q, 0)
    if g == 2:
        return f
    if moment is None:
        raise ValueError("for a d ion with g != 2 say moment='spin' (quenched orbital moment, "
                         "the usual case) or 'multiplet' (free-ion J)")
    orbital = (2 - g) / g if moment == "multiplet" else (g - 2) / g
    return f + orbital * radial_bessel(ion, Q, 2)
