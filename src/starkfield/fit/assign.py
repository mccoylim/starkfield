# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
r"""Optimal assignment of observed to calculated levels (manual, section "The best assignment").

The cost is sum_j w_j (lambda_{s(j)} - c - a_j)^2 for observed levels a, calculated levels lambda, an
injective assignment s and an optional shift c. Every result is an exact minimum:

- fixed c, equal weights (or order demanded): dynamic programming over order-preserving assignments;
- fixed c, unequal weights or partial labels: linear assignment (scipy);
- free c: for one assignment the cost is W c^2 + (a line in c), so its minimum over assignments is
  W c^2 plus the lower envelope of lines. All pieces of the envelope are enumerated, and each gives
  its own best c. In the order-preserving case s(j) can only move up when c grows, so there are at
  most m (n - m) + 1 pieces.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

__all__ = ["Assignment", "assign_levels", "ordered_assignment"]


@dataclass
class Assignment:
    """``index[j]`` is the calculated level of observation j (-1 if its energy is nan).

    ``offset[j]`` is the shift c of observation j (cm^-1), ``residual`` = lambda - c - a, ``cost`` the
    weighted sum of squares.
    """

    index: np.ndarray
    offset: np.ndarray
    residual: np.ndarray
    cost: float


def ordered_assignment(cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cheapest strictly increasing assignment of rows to columns, by dynamic programming.

    cost : (..., m, n) with m <= n; leading axes are independent problems. Returns the column of each
    row (..., m) and the total (...). Work O(m n) per problem.

    >>> ordered_assignment(np.array([[0.0, 9.0, 9.0], [0.0, 5.0, 1.0]]))
    (array([0, 2]), array(1.))
    """
    cost = np.asarray(cost, float)
    m, n = cost.shape[-2:]
    if m > n:
        raise ValueError(f"{m} observed levels but only {n} calculated ones")
    total = np.zeros((*cost.shape[:-2], n + 1))             # D(j, k): j rows, first k columns
    tables = []
    for j in range(m):
        step = np.full_like(total, np.inf)
        step[..., 1:] = total[..., :-1] + cost[..., j, :]   # row j in column k - 1 exactly
        tables.append(step)
        total = np.minimum.accumulate(step, axis=-1)
    index = np.empty((*cost.shape[:-2], m), int)
    stop = np.full((*cost.shape[:-2], 1), n)
    for j in reversed(range(m)):
        allowed = np.where(np.arange(n + 1) <= stop, tables[j], np.inf)
        k = allowed.argmin(-1)
        index[..., j] = k - 1
        stop = k[..., None] - 1
    return index, total[..., -1]


def assign_levels(observed: Sequence[float], calculated: Sequence[float], weights=None, *,
                  labels=None, calculated_labels=None, multiplets=None, calculated_multiplets=None,
                  offset: str | None = None, ordered: bool | None = None) -> Assignment:
    """Best assignment of observed to calculated levels, and the best shift if one is free.

    Parameters
    ----------
    observed, calculated : energies in cm^-1, in any order; nan in ``observed`` marks a missing level.
        Calculated levels without a partner cost nothing.
    weights : 1/sigma^2 of each observed level (default 1).
    labels, calculated_labels : symmetry labels; an observed level only matches a calculated one with an
        equal label. ``None`` as an observed label matches any.
    multiplets, calculated_multiplets : multiplet of each level, treated in the same way.
    offset : ``None``: c = 0; ``"common"``: one free shift; ``"multiplet"``: one per multiplet.
    ordered : ``True`` demands that the energy order is kept within each label; ``False`` allows any
        assignment. The default finds the best of all assignments. For equal weights and complete
        labels that is an ordered one.

    >>> assign_levels([0.0, 52.0], [3.0, 40.0, 54.0], offset="common").index
    array([0, 2])
    """
    a, lam = np.asarray(observed, float), np.asarray(calculated, float)
    w = np.ones(len(a)) if weights is None else np.asarray(weights, float)
    if a.ndim != 1 or lam.ndim != 1 or w.shape != a.shape:
        raise ValueError("observed, calculated and weights must be one-dimensional and consistent")
    if not np.all(np.isfinite(lam)) or not np.all((w > 0) & np.isfinite(w)):
        raise ValueError("calculated levels must be finite and weights positive")
    if offset not in (None, "common", "multiplet"):
        raise ValueError(f"offset must be None, 'common' or 'multiplet', not {offset!r}")
    if (labels is multiplets is None and offset != "multiplet" and len(a) == len(lam) > 0
            and np.all(np.isfinite(a)) and np.ptp(w) <= 1e-12 * w.max()):
        return _complete(a, lam, w, offset == "common")     # the common case in a fit, made fast
    tags = [_pair(labels, calculated_labels, len(a), len(lam), "labels"),
            _pair(multiplets, calculated_multiplets, len(a), len(lam), "multiplets")]
    seen = np.flatnonzero(np.isfinite(a))
    index, shift = np.full(len(a), -1), np.zeros(len(a))
    if len(seen) > len(lam):
        raise ValueError(f"{len(seen)} observed levels but only {len(lam)} calculated ones")

    if offset == "multiplet":
        own = tags[1][0]
        if multiplets is None or any(own[j] is None for j in seen):
            raise ValueError("offset='multiplet' needs the multiplet of every observed level")
        groups = [np.array([j for j in seen if own[j] == name]) for name in dict.fromkeys(
            own[j] for j in seen)]
    else:
        groups = [seen] if len(seen) else []
    for rows in groups:
        match = _Matcher(a[rows], lam, w[rows], _allowed(tags, rows, len(lam)), ordered)
        c = 0.0
        if offset is None:
            index[rows] = match(0.0)
        else:
            index[rows], c = _with_shift(match)
        shift[rows] = c
    residual = np.full(len(a), np.nan)
    residual[seen] = lam[index[seen]] - shift[seen] - a[seen]
    return Assignment(index, shift, residual, float(w[seen] @ residual[seen] ** 2))


def _complete(a, lam, w, free: bool) -> Assignment:
    """All levels observed with equal weights: the k-th belongs to the k-th, whatever the shift."""
    index = np.empty(len(a), int)
    index[a.argsort(kind="stable")] = lam.argsort(kind="stable")
    residual = lam[index] - a
    shift = residual.mean() if free else 0.0
    residual = residual - shift
    return Assignment(index, np.full(len(a), shift), residual, float(w @ residual**2))


def _pair(own, other, m, n, what):
    if own is None:
        return [None] * m, [None] * n
    if other is None:
        raise ValueError(f"{what} need calculated_{what}")
    if len(own) != m or len(other) != n:
        raise ValueError(f"{what} have the wrong length")
    return list(own), list(other)


def _allowed(tags, rows, n) -> np.ndarray:
    """Boolean (len(rows), n): may observation j match level k?"""
    ok = np.ones((len(rows), n), bool)
    for own, other in tags:
        for i, j in enumerate(rows):
            if own[j] is not None:
                ok[i] &= [o == own[j] for o in other]
    return ok


class _Matcher:
    """Best assignment at a given shift c, for one set of observed levels."""

    def __init__(self, a, lam, w, allowed, ordered):
        self.a, self.lam, self.w = a, lam, w
        # classes: observed levels that compete for the same calculated levels
        classes = {}
        for j, row in enumerate(allowed):
            classes.setdefault(row.tobytes(), (row, []))[1].append(j)
        self.parts = []
        disjoint = np.sum([row for row, _ in classes.values()], axis=0).max(initial=0) <= 1
        equal = all(np.ptp(w[j]) <= 1e-12 * w[j].max() for _, j in classes.values())
        if ordered and not disjoint:
            raise ValueError("ordered=True needs a label for every observed level or for none")
        self.dynamic = disjoint and (ordered or (ordered is None and equal))
        if self.dynamic:
            for row, j in classes.values():
                j = np.array(j)
                k = np.flatnonzero(row)
                if len(j) > len(k):
                    raise ValueError(f"{len(j)} observed levels but only {len(k)} calculated ones "
                                     "with the same label")
                self.parts.append((_energy_orders(a, w, j), k[np.argsort(lam[k], kind="stable")]))
        self.allowed = allowed

    def __call__(self, c: float) -> np.ndarray:
        x = self.lam - c - self.a[:, None]
        # cost above that of the nearest allowed level: a large weight then hides no small one
        nearest = np.where(self.allowed, np.abs(x), np.inf).argmin(1)
        x0 = np.take_along_axis(x, nearest[:, None], 1)
        cost = self.w[:, None] * (x - x0) * (x + x0)
        if not self.dynamic:
            cost = np.where(self.allowed, cost, np.inf)
            try:
                return linear_sum_assignment(cost)[1]
            except ValueError as error:
                raise ValueError("too few calculated levels with matching labels") from error
        index = np.empty(len(self.a), int)
        for orders, k in self.parts:
            column, total = ordered_assignment(cost[orders][..., k])
            best = total.argmin()
            index[orders[best]] = k[column[best]]
        return index


def _energy_orders(a, w, j) -> np.ndarray:
    """(orders, len(j)): the ascending orders of the observed levels j worth trying.

    Equal energies have no order. On their levels |lambda - c - a| first falls and then rises, and
    the larger weight belongs to the smaller distance, so the weights rise and then fall: each level,
    from the heaviest to the lightest, goes to the left or to the right of the heavier ones.
    """
    out = [()]
    for energy in np.unique(a[j]):
        tied = [()]
        for i in sorted(j[a[j] == energy], key=lambda i: -w[i]):
            tied = [t for old in tied for t in ((*old, i), (i, *old))]
            tied = list({tuple(w[list(t)]): t for t in tied}.values())   # equal weights: one order
        out = [(*o, *t) for o in out for t in tied]
    return np.array(out)


def _with_shift(match: _Matcher) -> tuple[np.ndarray, float]:
    """Exact joint minimum over assignment and common shift, by enumerating the lower envelope."""
    w = match.w
    share = w / w.sum()
    # a common offset, however large, takes no part in the arithmetic
    zero_a, zero_lam = share @ match.a, match.lam.mean()
    match.a, match.lam = match.a - zero_a, match.lam - zero_lam
    a, lam = match.a, match.lam

    def fit(s):                                             # best shift of s and its cost
        r = lam[s] - a
        c = share @ r
        c += share @ (r - c)
        return w @ (r - c) ** 2, c

    # the best c is a weighted mean of lambda - a, so it lies in this interval
    s_lo = match(lam.min() - a.max() - 1.0)
    s_hi = match(lam.max() - a.min() + 1.0)
    winner = min((s_lo, s_hi), key=lambda s: fit(s)[0])
    stack = [(s_lo, s_hi)]
    while stack:
        left, right = stack.pop()
        # cost(right) - cost(left) = w @ [step (r_left + r_right - 2c)]; levels with the same partner
        # cancel exactly, so that small weights count next to large ones
        step, both = lam[right] - lam[left], lam[right] + lam[left] - 2 * a
        slope = w @ step
        if slope <= 1e-14 * (w @ np.abs(step)):             # parallel lines: nothing in between
            continue
        c = w @ (step * both) / (2 * slope)
        middle = match(c)
        step, both = lam[middle] - lam[left], lam[middle] + lam[left] - 2 * a
        change = w @ (step * (both - 2 * c))
        rounding = 1e-14 * (w @ (np.abs(step) * (np.abs(both) + 2 * abs(c))))
        if change < -rounding:                              # below both lines where they cross
            winner = min((winner, middle), key=lambda s: fit(s)[0])
            stack += [(left, middle), (middle, right)]
    return winner, float(fit(winner)[1] + zero_lam - zero_a)
