# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Free-ion parameter sets from the literature, ratio rules and changes of parametrisation.

Parameters are plain ``dict[str, float]`` in cm^-1 with the names of ``Ion.operator``. The sets live
in ``data/freeion.json`` with their citations. Published M^k and P^k depend on the operator tables
of the original fit, so a set returns them under the name of the operator that was used: ``M0_cw``
(Crosswhite tables with their known errors) for LaF3, the plain ``M0`` (correct operators) for
LiYF4. See :func:`free_ion` and :meth:`starkfield.shell.Shell.scalar`.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from functools import lru_cache
from importlib.resources import files
from math import sqrt

from .ion import ion_name
from .shell import _E3, _MAGNETIC, _THREE_BODY

__all__ = ["free_ion", "crystal_field", "literature_set", "hosts", "ions", "apply_ratios", "RATIOS",
           "racah_to_slater", "slater_to_racah", "hole_conjugate", "to_orthogonal",
           "from_orthogonal"]

#: Usual ratios (hydrogenic or Hartree-Fock estimates), as in Table I of Carnall et al. (1989),
#: 10.1063/1.455853. A set may have its own: M4/M0 = 0.38 in the LaF3 set (see its note), and
#: M4/M0 = 0.38, P4/P2 = 0.75, P6/P2 = 0.5 in the LiYF4 set.
RATIOS = {"M2/M0": 0.56, "M4/M0": 0.31, "P4/P2": 0.5, "P6/P2": 0.1}

# t2 = t2' + (n - 2) e3 / (70 sqrt2): Judd and Suskin (1984), 10.1364/JOSAB.1.000261
_T2_E3 = 1 / (70 * sqrt(2))

# the two parametrisations of the electrostatic interaction and its configuration interaction
_UNPRIMED = ("F2", "F4", "F6", "alpha", "beta", "gamma")
_PRIMED = ("E1p", "E2p", "E3p", "alphap", "betap", "gammap")

# parameter names by their sign under particle-hole conjugation
_ODD = frozenset(("zeta", *_THREE_BODY,
                  *(f"B{k}{q}{i}" for k in (2, 4, 6) for q in range(k + 1) for i in ("", "i")
                    if q or not i)))
_EVEN = frozenset(("E0", *_UNPRIMED, *_PRIMED, "B", "C", "E1", "E2", "E3", *_MAGNETIC))

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _data() -> dict:
    text = (files(__package__) / "data" / "freeion.json").read_text(encoding="utf-8")
    return {key: value for key, value in json.loads(text).items() if not key.startswith("_")}


def hosts() -> list[str]:
    """Names of the available sets (host crystals)."""
    return list(_data())


def ions(source: str = "LaF3") -> list[str]:
    """Ions available in a set."""
    return list(literature_set(source)["ions"])


def literature_set(source: str = "LaF3") -> dict:
    """Copy of the whole record: citation, doi, ratios, magnetic_operators, site_symmetry, note, ions.

    ``magnetic_operators``: "cw" (Crosswhite tables, names ``M0_cw``) or "full" (plain names).
    """
    if source not in _data():
        raise ValueError(f"unknown source {source!r}; available: {', '.join(hosts())}")
    return json.loads(json.dumps(_data()[source]))


def _entry(ion: str, source: str) -> tuple[dict, dict]:
    record, key = literature_set(source), ion_name(ion)
    if key not in record["ions"]:
        raise ValueError(f"no {ion!r} in the {source} set; available: {', '.join(record['ions'])}")
    return record, record["ions"][key]


def free_ion(ion: str, source: str = "LaF3", *,
             operators: str = "published") -> dict[str, float]:
    """Published free-ion parameters (cm^-1), with M2, M4, P4, P6 filled in from the ratio rules.

    Sources: ``"LaF3"``, Carnall, Goodman, Rajnak, Rana, J. Chem. Phys. 90, 3443 (1989);
    ``"LiYF4"``, Cheng et al., J. Rare Earths 34, 1048 (2016).

    A value of M^k or P^k belongs to the operator that was used in its fit. The LaF3 set was
    fitted with the old Crosswhite tables and their errors, so its names carry a suffix:
    ``M0_cw`` ... ``P6_cw``. Keep these names to reproduce the published levels.
    ``operators="correct"`` returns the same numbers under the plain names ``M0`` ... ``P6`` of the
    correct operators and logs a warning, because they were not fitted with those. The LiYF4 set
    uses the correct operators (spin-spin and spin-other-orbit) and has the plain names either way.

    >>> p = free_ion("Er3+")
    >>> p["zeta"], p["M0_cw"], round(p["M2_cw"], 4)
    (2376.0, 3.86, 2.1616)
    """
    if operators not in ("published", "correct"):
        raise ValueError(f"operators must be 'published' or 'correct', not {operators!r}")
    record, entry = _entry(ion, source)
    full = apply_ratios(entry["free_ion"], record["ratios"])
    suffix = record["magnetic_operators"]
    if suffix == "full":                        # fitted with the correct operators: plain names
        return full
    if operators == "correct":
        if any(name[0] in "MP" for name in full):
            log.warning("%s %s: M^k and P^k were not fitted with the correct operators (the set "
                        "uses the '%s' ones); use operators='published' to reproduce the fit",
                        source, ion_name(ion), suffix)
        return full
    names = {f"M{k}": f"M{k}_{suffix}" for k in (0, 2, 4)}
    if suffix == "cw":
        names |= {f"P{k}": f"P{k}_cw" for k in (2, 4, 6)}
    return {names.get(name, name): value for name, value in full.items()}


def crystal_field(ion: str, source: str = "LaF3") -> dict[str, float]:
    """Published crystal-field parameters B^k_q (cm^-1) of the same set, Wybourne normalisation."""
    return _entry(ion, source)[1]["crystal_field"]


def apply_ratios(params: Mapping[str, float],
                 ratios: Mapping[str, float] = RATIOS) -> dict[str, float]:
    """Set M2, M4 from M0 and P4, P6 from P2. Suffixed names (``M0_cw``) keep their suffix.

    >>> apply_ratios({"P2": 100.0})
    {'P2': 100.0, 'P4': 50.0, 'P6': 10.0}
    """
    out = dict(params)
    for rule, ratio in ratios.items():
        target, base = rule.split("/")
        for name, value in params.items():
            if name.split("_")[0] == base:
                out[target + name[2:]] = ratio * value
    return out


def racah_to_slater(params: Mapping[str, float]) -> dict[str, float]:
    """Racah parameters to Slater integrals; other entries are kept.

    d shells, B and C: F^2 = 49 B + 7 C, F^4 = 63 C / 5. f shells, E1, E2, E3:
    F^2 = 225 (E1 + 143 E2 + 11 E3)/42, F^4 = 1089 (E1 - 130 E2 + 4 E3)/77,
    F^6 = 7361.64 (E1 + 35 E2 - 7 E3)/462. The common shift (A, E0) is not included.

    >>> racah_to_slater({"B": 1000.0, "C": 4000.0})
    {'F2': 77000.0, 'F4': 50400.0}
    """
    out = dict(params)
    if "B" in out or "C" in out:
        b, c = out.pop("B"), out.pop("C")
        out.update(F2=49 * b + 7 * c, F4=63 * c / 5)
    elif "E1" in out:
        e1, e2, e3 = (out.pop(name) for name in ("E1", "E2", "E3"))
        out.update(F2=225 * (e1 + 143 * e2 + 11 * e3) / 42,
                   F4=1089 * (e1 - 130 * e2 + 4 * e3) / 77,
                   F6=184041 / 25 * (e1 + 35 * e2 - 7 * e3) / 462)
    else:
        raise ValueError("need B and C (d shell) or E1, E2, E3 (f shell)")
    return out


def slater_to_racah(params: Mapping[str, float]) -> dict[str, float]:
    """Inverse of :func:`racah_to_slater`: B, C if there is no F6, else E1, E2, E3."""
    out = dict(params)
    f2, f4 = out.pop("F2"), out.pop("F4")
    if "F6" not in out:
        c = 5 * f4 / 63
        return {"B": (f2 - 7 * c) / 49, "C": c, **out}
    f2, f4, f6 = f2 / 225, f4 / 1089, out.pop("F6") * 25 / 184041
    return {"E1": (70 * f2 + 231 * f4 + 2002 * f6) / 9, "E2": (f2 - 3 * f4 + 7 * f6) / 9,
            "E3": (5 * f2 + 6 * f4 - 91 * f6) / 3, **out}


def _add_e3(params: dict[str, float], amount: float) -> None:
    """Add amount * e3 to the Hamiltonian by shifting F^2, F^4, F^6."""
    if amount:
        for k, c in _E3.items():
            params[f"F{k}"] = params.get(f"F{k}", 0.0) + amount * c


def hole_conjugate(params: Mapping[str, float]) -> dict[str, float]:
    """Parameters that give l^(4l+2-n) the same levels as ``params`` give l^n (up to a constant).

    zeta, B^k_q and all T_i change sign; F^k, alpha, beta, gamma, M^k, P^k stay. The original T2 is
    not a pure hole-antisymmetric operator: it also shifts F^k by 10 T2 e3 / (70 sqrt 2).
    ``Ion`` already applies these rules, so published parameters of heavy ions need no conversion.
    Racah and primed parameters are accepted too; any other name raises ``ValueError``.
    """
    unknown = [name for name in params if name not in _ODD and name not in _EVEN]
    if unknown:
        raise ValueError(f"cannot conjugate unknown parameters: {', '.join(unknown)}")
    out = {name: -value if name in _ODD else value for name, value in params.items()}
    _add_e3(out, 10 * _T2_E3 * params.get("T2", 0.0))
    return out


def _reject_mixed(params: Mapping[str, float], other: tuple[str, ...]) -> None:
    """The conversion writes these names itself, so given values of them would be lost."""
    mixed = [name for name in other if name in params]
    if mixed:
        raise ValueError(f"mixed parametrisations: {', '.join(mixed)} next to the parameters that "
                         "are converted; give one set only")


def from_orthogonal(params: Mapping[str, float], n: int) -> dict[str, float]:
    """Orthogonal parameters E1p E2p E3p alphap betap gammap T2p of f^n to F^k alpha beta gamma T2.

    The operators of the primed set are mutually orthogonal in f^n, so fitted values are nearly
    uncorrelated. Relations of Judd and Crosswhite, J. Opt. Soc. Am. B 1, 255 (1984),
    10.1364/JOSAB.1.000255, in the form given by qlanth (EffectiveHamiltonian, MIT). A constant
    shift is dropped. Since t2 = t2' + (n - 2) e3 / (70 sqrt 2), T2p adds to T2 and shifts F^k.
    Other entries are kept; F^k, alpha, beta or gamma among them raise ``ValueError``.
    """
    _reject_mixed(params, _UNPRIMED)
    out = dict(params)
    e1, e2, e3, a, b, c = (out.pop(name, 0.0) for name in _PRIMED)
    t2p = out.pop("T2p", 0.0)
    out["F2"] = 15 / 392 * (140 * e1 + 20020 * e2 + 1540 * e3 + 770 * a - 70 * c)
    out["F4"] = 99 / 490 * (70 * e1 - 9100 * e2 + 280 * e3 + 140 * a - 35 * c)
    out["F6"] = 5577 / 7000 * (20 * e1 + 700 * e2 - 140 * e3 - 70 * a - 10 * c)
    out.update(alpha=5 * a / 4, beta=-6 * (5 * a + b), gamma=5 / 2 * (2 * b + 5 * c))
    if t2p:
        out["T2"] = out.get("T2", 0.0) + t2p
        _add_e3(out, -(n - 2) * _T2_E3 * t2p)
    return out


def to_orthogonal(params: Mapping[str, float], n: int) -> dict[str, float]:
    """Inverse of :func:`from_orthogonal`: T2 adds to T2p; primed E, alpha, beta, gamma raise."""
    _reject_mixed(params, _PRIMED)
    out = dict(params)
    t2 = out.pop("T2", 0.0)
    _add_e3(out, (n - 2) * _T2_E3 * t2)
    f2, f4, f6 = (out.pop(name, 0.0) for name in ("F2", "F4", "F6"))
    a = 4 * out.pop("alpha", 0.0) / 5
    b = -out.pop("beta", 0.0) / 6 - 5 * a
    c = (2 * out.pop("gamma", 0.0) / 5 - 2 * b) / 5
    # with alpha', gamma' known, the three F^k relations are Racah's
    racah = slater_to_racah({"F2": f2 - 15 / 392 * (770 * a - 70 * c),
                             "F4": f4 - 99 / 490 * (140 * a - 35 * c),
                             "F6": f6 - 5577 / 7000 * (-70 * a - 10 * c)})
    out.update(E1p=racah["E1"], E2p=racah["E2"], E3p=racah["E3"], alphap=a, betap=b, gammap=c)
    if t2:
        out["T2p"] = out.get("T2p", 0.0) + t2
    return out
