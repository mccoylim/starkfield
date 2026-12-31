# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Crystal-field parameters from point charges and from Newman's superposition model.

Energies are in cm^-1, lengths in angstrom. Parameters follow

    H_CF = sum_kq B^k_q C^k_q,    B^k_{-q} = (-1)^q conj(B^k_q),

and are returned as ``{"B20": ..., "B44": Re B^4_4, "B44i": Im B^4_4}`` with q >= 0.

>>> env = read_cif("yb2ti2o7.cif").environment("Yb1", n=8)          # doctest: +SKIP
>>> params = point_charge_field(env.choose_axes("symmetry"))        # doctest: +SKIP
"""
from __future__ import annotations

import logging
from math import factorial, pi, sqrt

import numpy as np
from scipy.constants import epsilon_0

from .constants import C_SI, E_SI, H_SI
from .environment import Environment
from .radial import radial_integrals, shell_of, shielding_factors

log = logging.getLogger(__name__)

# e^2 / (4 pi eps0 h c) in cm^-1 angstrom
COULOMB = E_SI**2 / (4 * pi * epsilon_0 * H_SI * C_SI) * 1e8


def _spherical_tensors(kmax: int, vectors: np.ndarray) -> dict[tuple[int, int], np.ndarray]:
    """C^k_q(theta, phi) = sqrt(4 pi/(2k+1)) Y_kq (Condon-Shortley) for 0 <= q <= k."""
    n = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    cos, sin = n[:, 2], np.hypot(n[:, 0], n[:, 1])
    phase = np.exp(1j * np.arctan2(n[:, 1], n[:, 0]))
    out = {}
    for q in range(kmax + 1):
        diagonal = (-1) ** q * sqrt(factorial(2 * q)) / (2**q * factorial(q)) * sin**q
        previous, current = np.zeros_like(cos), diagonal
        for k in range(q, kmax + 1):
            if k > q:                                    # upward recursion in k
                previous, current = current, ((2 * k - 1) * cos * current - sqrt(
                    (k - 1) ** 2 - q**2) * previous) / sqrt(k**2 - q**2)
            out[k, q] = current * phase**q
    return out


def _linear_system(ranks, vectors: np.ndarray, weight, collect: np.ndarray):
    """(names, M): M[i, g] = Re or Im of sum_j weight(k)_j conj(C^k_q(R_j)) collect[j, g]."""
    tensors = _spherical_tensors(max(ranks), vectors)
    names, rows = [], []
    for k in ranks:
        radial_part = weight(k)
        for q in range(k + 1):
            term = radial_part * np.conj(tensors[k, q])
            names.append(f"B{k}{q}")
            rows.append(term.real @ collect)
            if q:
                names.append(f"B{k}{q}i")
                rows.append(term.imag @ collect)
    return names, np.array(rows)


def point_charge_matrix(env: Environment, ion: str | None = None,
                        k: tuple[int, ...] | None = None,
                        shielding: bool | dict[int, float] = True,
                        rk: dict[int, float] | None = None,
                        groups: np.ndarray | None = None) -> tuple[list[str], np.ndarray]:
    """(names, M) with M[i, g] = dB_i / dq_g in cm^-1 per unit charge, so that B = M @ q.

    ``groups[j]`` (0, 1, ...) is the charge variable of ligand j; by default each ligand has its
    own. ``env.equivalent_groups()`` gives symmetry-equivalent groups. Fit effective charges with
    ``q = numpy.linalg.lstsq(M, B_observed)[0]``. Arguments as in :func:`point_charge_field`.
    """
    ion = ion or env.ion
    if k is None:
        if ion is None:
            raise ValueError("give ion or k")
        k = (2, 4, 6) if shell_of(ion)[0] == 3 else (2, 4)
    supplied = dict(rk or {})
    missing = [n for n in k if n not in supplied]
    if missing:
        if ion is None:
            raise ValueError("give ion or rk")
        table = radial_integrals(ion)
        unknown = [n for n in missing if n not in table]
        if unknown:
            raise ValueError(f"no tabulated <r^k> for k={unknown}; pass rk={{k: value}} in "
                             "angstrom^k (odd k couple opposite-parity states)")
    radial = {}
    for n in k:
        radial[n] = supplied[n] if n in supplied else table[n]
        if isinstance(shielding, dict):
            radial[n] *= 1 - shielding.get(n, 0.0)
        elif shielding and n not in supplied:
            radial[n] *= 1 - shielding_factors(ion).get(n, 0.0)

    groups = np.arange(len(env.vectors)) if groups is None else np.asarray(groups, dtype=int)
    if len(groups) != len(env.vectors):
        raise ValueError("groups needs one entry per ligand")
    if groups.min() < 0:
        raise ValueError("group numbers start at 0")
    collect = np.eye(groups.max() + 1)[groups]           # (ligand, group)
    # addition theorem: -e sum_j e q_j / |r - R_j| with r < R_j
    return _linear_system(k, env.vectors,
                          lambda n: -COULOMB * radial[n] / env.distances ** (n + 1), collect)


def _as_dict(names: list[str], values: np.ndarray) -> dict[str, float]:
    if not np.all(np.isfinite(values)):
        raise ValueError("charges, radial integrals, exponents and intrinsic parameters must be finite")
    floor = 1e-10 * max(np.abs(values).max(), 1.0)       # round-off of symmetry-forbidden terms
    return {n: float(v) if abs(v) > floor else 0.0 for n, v in zip(names, values)}


def point_charge_field(env: Environment, ion: str | None = None,
                       shielding: bool | dict[int, float] = True,
                       rk: dict[int, float] | None = None,
                       k: tuple[int, ...] | None = None) -> dict[str, float]:
    """Point-charge crystal-field parameters in cm^-1:

        B^k_q = -(e^2 / 4 pi eps0) <r^k> (1 - sigma_k) sum_j q_j conj(C^k_q(R_j)) / R_j^(k+1)

    for an electron (charge -e) in the field of charges q_j e. (M. T. Hutchings, Solid State
    Phys. 16, 227 (1964), rewritten in the Wybourne normalisation.)

    ``ion`` defaults to ``env.ion``; ``k`` to (2, 4, 6) for f and (2, 4) for d shells. ``rk``
    gives <r^k> in angstrom^k for any k, including odd ones. ``shielding`` True applies the
    tabulated Sternheimer factors (lanthanides) to tabulated <r^k>; a dict {k: sigma_k} applies
    those; False none. ``rk={t: 1.0}, k=(t,)`` gives bare lattice sums, e.g. the odd-rank A_tp.
    """
    names, M = point_charge_matrix(env, ion, k, shielding, rk)
    return _as_dict(names, M @ env.charges)


_STEVENS = {2: 2.0, 4: 8.0, 6: 16.0}      # Wybourne / Stevens intrinsic parameters, K_k0 = P_k


def superposition_matrix(env: Environment, k: int, power: float, R0: float,
                         normalisation: str = "stevens",
                         types: list[str] | None = None) -> tuple[list[str], list, np.ndarray]:
    """(names, type labels, M) with B = M @ Abar_k(type) for one rank k (superposition model)."""
    if normalisation not in ("stevens", "wybourne"):
        raise ValueError("normalisation must be 'stevens' or 'wybourne'")
    if normalisation == "stevens" and k not in _STEVENS:
        raise ValueError("Stevens-normalised intrinsic parameters exist for k = 2, 4, 6")
    factor = _STEVENS[k] if normalisation == "stevens" else 1.0
    types = ["all"] * len(env.vectors) if types is None else list(types)
    if len(types) != len(env.vectors):
        raise ValueError("types needs one label per ligand")
    kinds = list(dict.fromkeys(types))
    collect = np.eye(len(kinds))[[kinds.index(t) for t in types]]
    names, M = _linear_system((k,), env.vectors,
                              lambda n: factor * (R0 / env.distances) ** power, collect)
    return names, kinds, M


def superposition_model(env: Environment, intrinsic: dict, power: dict[int, float], R0: float,
                        normalisation: str = "stevens",
                        types: list[str] | None = None) -> dict[str, float]:
    """Newman's superposition model, D. J. Newman and B. Ng, Rep. Prog. Phys. 52, 699 (1989):

        B^k_q = sum_j Bbar_k(R_j) conj(C^k_q(R_j)),   Bbar_k(R) = Bbar_k(R0) (R0 / R)^t_k

    ``intrinsic`` is {k: Abar_k(R0)} in cm^-1, or {type: {k: Abar_k}} with ``types`` naming the
    type of each ligand. ``power`` is {k: t_k}. With ``normalisation="stevens"`` the input is
    Newman's Abar_k and Bbar_2 = 2 Abar_2, Bbar_4 = 8 Abar_4, Bbar_6 = 16 Abar_6; with
    "wybourne" the input is Bbar_k itself. Ligand charges are not used.
    """
    by_type = intrinsic if types is not None else {"all": intrinsic}
    out: dict[str, float] = {}
    for k in sorted({k for values in by_type.values() for k in values}):
        names, kinds, M = superposition_matrix(env, k, power[k], R0, normalisation, types)
        values = M @ np.array([by_type[kind].get(k, 0.0) for kind in kinds])
        out.update(_as_dict(names, values))
    return out


def fit_superposition(env: Environment, params: dict[str, float], power: dict[int, float],
                      R0: float, normalisation: str = "stevens",
                      types: list[str] | None = None) -> dict:
    """Least-squares intrinsic parameters for given B^k_q at fixed exponents t_k.

    Returns the ``intrinsic`` argument of :func:`superposition_model`. Components q > 0 are
    weighted twice (q and -q), which makes the fit independent of the choice of axes. Ranks that
    the geometry cannot determine are left out with a warning.
    """
    kinds = list(dict.fromkeys(types)) if types is not None else ["all"]
    out: dict = {kind: {} for kind in kinds}
    for k in power:
        names, _, M = superposition_matrix(env, k, power[k], R0, normalisation, types)
        if not any(n in params for n in names):
            continue
        weight = np.array([1.0 if n == f"B{k}0" else sqrt(2) for n in names])
        target = weight * np.array([params.get(n, 0.0) for n in names])
        solution, _, rank, _ = np.linalg.lstsq(weight[:, None] * M, target, rcond=1e-8)
        if rank < len(kinds) or np.abs(M).max() < 1e-8:
            log.warning("the geometry does not determine the rank-%d intrinsic parameters", k)
            continue
        for kind, value in zip(kinds, solution):
            out[kind][k] = float(value)
    return out if types is not None else out["all"]
