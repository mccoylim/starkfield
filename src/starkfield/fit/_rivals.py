# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""The search for other solutions of a data fit.

Parameter sets that fit a powder spectrum equally well mostly have the same energy levels and differ
in the wavefunctions. So the levels of the best solutions are taken as data: parameter sets that
reproduce them are found by level fits from many starts, and each is then refined on all data,
together with the sets that differ from a solution in the sign of one parameter.
"""
from __future__ import annotations

import logging
from dataclasses import replace

import numpy as np

from ._claims import WITHIN, _SHOWN
from ._core import Local, Search, _distinct, refine
from .datasets import DataSet, Levels, OpticalSpectrum
from .levels import Level

log = logging.getLogger(__name__)

_FROM = 3                   # solutions whose levels and signs are followed
_SETS = 60                  # level solutions for each
_REFINED = 20               # candidates that are refined in full


def levels_at(problem, x: np.ndarray) -> Levels | None:
    """The calculated levels at x as data: the lowest multiplet, and the multiplets within the
    range of an optical spectrum."""
    scheme = problem.model(x).scheme
    multiplets = scheme.multiplets()
    above = [s.x for s in problem.data if isinstance(s, OpticalSpectrum)]
    top = max((float(e.max()) for e in above), default=0.0)
    bottom = min((float(e.min()) for e in above), default=0.0)
    out = []
    for k, m in enumerate(multiplets):
        energies = scheme.energies[m.indices] - scheme.energies[0]
        if k and not (energies.max() >= bottom and energies.min() <= top):
            continue
        label = None if problem.hamiltonian.ion.basis == "multiplet" else m.label
        out += [Level(float(e), multiplet=label) for e in energies]
    if len(out) < 2:
        return None
    span = max(v.energy for v in out)
    return Levels(out, sigma=max(2e-3 * span, 0.1), offset="ground", name="levels of a solution")


def _signs(problem, x: np.ndarray) -> list[np.ndarray]:
    out = []
    for j in range(len(problem.ham_names)):
        if x[j] and problem.lo[j] <= -x[j] <= problem.hi[j]:
            y = x.copy()
            y[j] = -x[j]
            out.append(y)
    return out


def candidates(problem, x: np.ndarray, level_starts, seed: int, n_screen: int) -> list:
    """Start values that may lead to another solution with the levels of x, or to a better one."""
    out = _signs(problem, x)
    levels: DataSet | None = levels_at(problem, x)
    if levels is not None:
        try:
            sets, _ = level_starts(problem, [levels], seed, _SETS, n_screen)
        except ValueError as error:              # e.g. levels that this basis cannot name
            log.info("no level solutions: %s", error)
            sets = []
        out += [np.r_[h, x[len(problem.ham_names):]] for h in sets]
    return out


def follow(problem, points: list, best: float) -> list[Local]:
    """Refine the candidates on all data: all of them coarsely, the best ones in full."""
    coarse = []
    for x in points:
        if coarse and problem.late():
            break
        try:
            coarse.append(refine(problem, x, coarse=True))
        except ValueError as error:
            log.info("candidate failed: %s", error)
    coarse.sort(key=lambda s: s.chi2)
    out = []
    for s, _ in _distinct(problem, [(s, 1) for s in coarse]):
        if (len(out) >= _REFINED or s.chi2 > 3 * min(best, coarse[0].chi2) + 50
                or out and problem.late()):
            break
        try:
            out.append(refine(problem, s.x))
        except ValueError as error:
            log.info("candidate failed: %s", error)
    return out


def _enough(problem, found: Search) -> bool:
    """As many solutions within 4 of the best as a result writes out: more would add nothing."""
    close: list[np.ndarray] = []
    for s, _ in found.minima:
        if len(close) < _SHOWN and s.chi2 - found.best.chi2 <= WITHIN and not any(
                problem.same(s.x, x) for x in close):
            close.append(s.x)
    return len(close) >= _SHOWN


def rivals(problem, found: Search, level_starts, seed: int, n_screen: int, in_time) -> Search:
    """``found`` with the solutions that the levels and signs of its best ones lead to."""
    seen: list[np.ndarray] = []
    for _ in range(2):                  # again from the new ones if the best one has changed
        before = found.best
        if _enough(problem, found):
            return found
        for s, _count in found.minima[:_FROM]:
            if not in_time():
                return found
            if any(problem.same(s.x, x) for x in seen):
                continue
            seen.append(s.x)
            if _enough(problem, found):
                return found
            new = follow(problem, candidates(problem, s.x, level_starts, seed, n_screen),
                         found.best.chi2)
            minima = _distinct(problem, [*found.minima, *((t, 0) for t in new)])
            found = replace(found, best=minima[0][0], minima=minima)
        if found.best.chi2 > before.chi2 - 4:
            break
    return found
