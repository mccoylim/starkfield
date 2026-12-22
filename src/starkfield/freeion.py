"""Free-ion parameter sets from the literature, ratio rules and changes of parametrisation.

Parameters are plain ``dict[str, float]`` in cm^-1 with the names of ``Ion.operator``. The sets live
in ``data/freeion.json`` with their citations. Published M^k and P^k depend on the operator tables
of the original fit, so a set returns them under the name of the operator that was used: ``M0_cw``
(Crosswhite tables with their known errors) for LaF3, ``M0_soo`` (no spin-spin part) for LiYF4. See
:meth:`starkfield.shell.Shell.scalar`.
"""
from __future__ import annotations

import json
import re
from collections.abc import Mapping
from functools import lru_cache
from importlib.resources import files
from math import sqrt

from .shell import _E3

__all__ = ["free_ion", "crystal_field", "literature_set", "hosts", "ions", "apply_ratios", "RATIOS",
           "racah_to_slater", "slater_to_racah", "hole_conjugate", "to_orthogonal",
           "from_orthogonal"]

#: Usual ratios (hydrogenic or Hartree-Fock estimates), as in Carnall et al. (1989),
#: 10.1063/1.455853. Some works take M4/M0 = 0.38.
RATIOS = {"M2/M0": 0.56, "M4/M0": 0.31, "P4/P2": 0.5, "P6/P2": 0.1}

# t2 = t2' + (n - 2) e3 / (70 sqrt2): Judd and Suskin (1984), 10.1364/JOSAB.1.000261
_T2_E3 = 1 / (70 * sqrt(2))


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

    The ratios and the operator choice of the LiYF4 set are assumptions; see its ``note``.
    """
    if source not in _data():
        raise ValueError(f"unknown source {source!r}; available: {', '.join(hosts())}")
    return json.loads(json.dumps(_data()[source]))


def _entry(ion: str, source: str) -> tuple[dict, dict]:
    record = literature_set(source)
    if ion not in record["ions"]:
        raise ValueError(f"no {ion!r} in the {source} set; available: {', '.join(record['ions'])}")
    return record, record["ions"][ion]


def free_ion(ion: str, source: str = "LaF3") -> dict[str, float]:
    """Published free-ion parameters (cm^-1), with M2, M4, P4, P6 filled in from the ratio rules.

    Sources: ``"LaF3"``, Carnall, Goodman, Rajnak, Rana, J. Chem. Phys. 90, 3443 (1989);
    ``"LiYF4"``, Cheng et al., J. Rare Earths 34, 1048 (2016).

    >>> p = free_ion("Er3+")
    >>> p["zeta"], p["M0_cw"], round(p["M2_cw"], 4)
    (2376.0, 3.86, 2.1616)
    """
    record, entry = _entry(ion, source)
    suffix = record["magnetic_operators"]
    names = {f"M{k}": f"M{k}_{suffix}" for k in (0, 2, 4)}
    if suffix == "cw":
        names |= {f"P{k}": f"P{k}_cw" for k in (2, 4, 6)}
    full = apply_ratios(entry["free_ion"], record["ratios"])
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
    """
    odd = re.compile(r"zeta|T\d+p?|B\d\d+i?")          # not Racah's B
    out = {name: -value if odd.fullmatch(name) else value
           for name, value in params.items()}
    _add_e3(out, 10 * _T2_E3 * params.get("T2", 0.0))
    return out


def from_orthogonal(params: Mapping[str, float], n: int) -> dict[str, float]:
    """Orthogonal parameters E1p E2p E3p alphap betap gammap T2p of f^n to F^k alpha beta gamma T2.

    The operators of the primed set are mutually orthogonal in f^n, so fitted values are nearly
    uncorrelated. Relations of Judd and Crosswhite, J. Opt. Soc. Am. B 2, 255 (1985),
    10.1364/JOSAB.2.000255, in the form given by qlanth (EffectiveHamiltonian, MIT). A constant
    shift is dropped. T2 = T2p here, since t2 = t2' + (n - 2) e3 / (70 sqrt 2). Other entries are
    kept.
    """
    out = dict(params)
    e1, e2, e3, a, b, c, t2 = (out.pop(name, 0.0) for name in (
        "E1p", "E2p", "E3p", "alphap", "betap", "gammap", "T2p"))
    out["F2"] = 15 / 392 * (140 * e1 + 20020 * e2 + 1540 * e3 + 770 * a - 70 * c)
    out["F4"] = 99 / 490 * (70 * e1 - 9100 * e2 + 280 * e3 + 140 * a - 35 * c)
    out["F6"] = 5577 / 7000 * (20 * e1 + 700 * e2 - 140 * e3 - 70 * a - 10 * c)
    out.update(alpha=5 * a / 4, beta=-6 * (5 * a + b), gamma=5 / 2 * (2 * b + 5 * c))
    if t2:
        out["T2"] = t2
        _add_e3(out, -(n - 2) * _T2_E3 * t2)
    return out


def to_orthogonal(params: Mapping[str, float], n: int) -> dict[str, float]:
    """Inverse of :func:`from_orthogonal`."""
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
        out["T2p"] = t2
    return out
