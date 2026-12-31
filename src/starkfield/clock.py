# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Clock points (ZEFOZ): fields where a transition has no first-order Zeeman shift.

:func:`clock_points` searches all pairs of levels of a spin system, or all optical lines between the
hyperfine levels of two states, and returns for every point the curvature, the width that a given
field noise makes, the drive strength and, if asked, the shift with other perturbations.
:func:`spread` follows one point through tensors changed within their errors, which
:func:`draw_tensors` draws from the printed errors of a library record.

The derivatives are those of :meth:`starkfield.hyperfine.SpinSystem.transition` (Hellmann-Feynman
and second-order perturbation theory), for many fields at once. A level that is degenerate at the
field is one level of the split states: it has derivatives only if all of them have the same, which
the degenerate perturbation theory of the level decides.

Units: GHz and tesla, so gradients are in GHz/T = MHz/mT and curvatures d2f/dB_a dB_b in
GHz/T^2 = kHz/mT^2. 1 Hz/G^2 = 0.1 GHz/T^2 and 1 kHz/G = 0.01 GHz/T. Some papers print half of
the second derivative and call it the curvature.
"""
from __future__ import annotations

import logging
from collections.abc import Sequence
from copy import copy
from dataclasses import dataclass, replace

import numpy as np
from scipy import sparse

from . import hyperfine
from .hyperfine import (SpinHamiltonian, SpinSystem, _covariance, _derivatives, _images,
                        _sign_choices, _tell, _width)
from .hyperfine_lines import _REMEDY, HyperfineLines
from .levels import rounding

__all__ = ["clock_points", "ClockPoint", "ClockPoints", "spread", "Spread", "draw_tensors"]

log = logging.getLogger(__name__)


# ---------------------------------------------------------------- levels and derivatives

def _dense(matrix) -> np.ndarray:
    return np.asarray(matrix.toarray() if sparse.issparse(matrix) else matrix, complex)


#: Error of a gradient from the rounding of H, over 2 max|E| |<n|D|m>|/gap for the nearest level m. In
#: random bases it came out up to 6e-16 (2.8 eps) for 16 to 128 states, so this is 3.5 times as much.
_ROUNDING = 10 * np.finfo(float).eps


class _Side:
    """One SpinSystem as dense arrays. ``rows`` (None: all) are the basis states of the group whose
    levels are numbered: those of most weight in these rows, as HyperfineLines takes them."""

    def __init__(self, system: SpinSystem, rows: np.ndarray | None, tolerance: float):
        self.tolerance, self.near = tolerance, system._near
        self.H0 = _dense(system.H0)
        self.H1 = np.array([_dense(h) for h in system.H1])
        self.H2 = None if system.H2 is None else np.asarray(system.H2, complex)
        self.dim = len(self.H0)
        self.rows = rows
        self.size = self.dim if rows is None else len(rows)
        # The middle of the spectrum is taken out of H0: a constant there changes no transition
        # but the rounding of the diagonalisation. The energies here are without it.
        values = np.linalg.eigvalsh(self.H0)
        self.middle, self.largest = (values[-1] + values[0]) / 2, (values[-1] - values[0]) / 2
        self.H0 = self.H0 - self.middle * np.eye(self.dim)
        # half of a gap below which rounding decides the derivatives at small fields (see level)
        self.floor = _ROUNDING * self.largest * np.abs(self.H1).max() / tolerance

    def solve(self, B: np.ndarray):
        """(energies, vectors, positions of the group's states, usable) at the fields (n, 3)."""
        H = self.H0 + np.tensordot(B, self.H1, 1)
        if self.H2 is not None:
            H = H + np.einsum("ua,ub,abij->uij", B, B, self.H2, optimize=True)
        energies, vectors = np.linalg.eigh(H)
        if self.rows is None:
            index = np.broadcast_to(np.arange(self.dim), energies.shape)
            return energies, vectors, index, np.ones(len(B), bool)
        weight = np.sum(np.abs(vectors[:, self.rows]) ** 2, axis=1)
        index = np.sort(np.argsort(-weight, axis=1, kind="stable")[:, :self.size], axis=1)
        return energies, vectors, index, np.take_along_axis(weight, index, 1).min(axis=1) > 0.5

    def level(self, solved, B: np.ndarray, j: np.ndarray, k: np.ndarray):
        """(energy, gradient, curvature, usable, mixed) of state ``k`` of the group at the field
        ``j`` of ``solved``, for arrays of j and k; ``B`` are the fields of the same entries. Not
        usable: a level whose split states differ. ``mixed``: by how much the rounding of the
        energies can change the gradient, by mixing the state with a close one; where that is more
        than the tolerance no point is listed."""
        energies, vectors, index, usable = solved
        m, e = index[j, k], energies[j]
        gradient, curvature, elements, inverse = _derivatives(self.H1, self.H2, B, e, vectors[j], m)
        mixed = (2 * _ROUNDING * np.abs(e).max(axis=1, keepdims=True) * np.abs(inverse)
                 * np.linalg.norm(elements, axis=2))
        usable = usable[j]
        same = inverse == 0
        for i in np.flatnonzero(same.sum(axis=1) > 1):
            shared = self.shared(e[i], vectors[j[i]], B[i], np.flatnonzero(same[i]))
            gradient[i], curvature[i] = shared.gradient, shared.curvature
            usable[i] &= not (shared.first or shared.second)
        return e[np.arange(len(m)), m], gradient, curvature, usable, mixed.max(axis=1)

    def crossing(self, B: np.ndarray, below: np.ndarray):
        """The two-level system of the states ``below`` and ``below`` + 1 at the fields B: (half
        the gap, J), its Hamiltonian at B + d being that of a spin 1/2 in 2 (J.d - (0, 0, half))."""
        fields, j = np.unique(B, axis=0, return_inverse=True)
        energies, vectors, index, _ = self.solve(fields)
        j = j.reshape(-1)
        m, n = index[j, below], index[j, below + 1]
        v, w = vectors[j, :, m], vectors[j, :, n]                                      # (M, n)
        x, y = (_images(self.H1, self.H2, B, states) for states in (v, w))          # (3, n, M)
        mixing = np.einsum("mi,aim->ma", v.conj(), y)
        slope = (np.einsum("mi,aim->ma", v.conj(), x) - np.einsum("mi,aim->ma", w.conj(), y)).real
        J = np.stack([mixing.real, -mixing.imag, slope / 2], axis=1)                # (M, 3, 3)
        return (energies[j, n] - energies[j, m]) / 2, J

    def images(self, B: np.ndarray, states: np.ndarray) -> np.ndarray:
        """dH/dB_a at B times the columns ``states``, (3, n, columns)."""
        return _images(self.H1, self.H2, np.broadcast_to(B, (states.shape[1], 3)), states.T)

    def shared(self, energies, vectors, B, states) -> _Shared:
        """Degenerate perturbation theory of the level with the eigenstates ``states``."""
        inside = vectors[:, states]
        x = vectors.conj().T @ self.images(B, inside)                         # <n|D_a|p>, (3, n, d)
        out = np.setdiff1d(np.arange(self.dim), states)
        gap = energies[states].mean() - energies[out]
        half = np.einsum("akp,k,bkq->abpq", x[:, out].conj(), 1 / gap, x[:, out], optimize=True)
        second = half + half.transpose(1, 0, 2, 3)
        if self.H2 is not None:
            second = second + 2 * inside.conj().T @ (self.H2 @ inside)
        first = x[:, states]
        one = np.eye(len(states))
        gradient = np.trace(first, axis1=-2, axis2=-1).real / len(states)
        curvature = np.trace(second, axis1=-2, axis2=-1).real / len(states)
        split1 = np.abs(first - gradient[:, None, None] * one).max()
        split2 = np.abs(second - curvature[..., None, None] * one).max()
        return _Shared(gradient, curvature, first, second,
                       bool(split1 > 1e-9 * max(np.abs(self.H1).max(), 1e-30)),
                       bool(split2 > 1e-7 * max(np.abs(second).max(), 1e-30)))


@dataclass
class _Shared:
    gradient: np.ndarray            # mean over the states of the level
    curvature: np.ndarray
    matrices: np.ndarray            # <p|dH/dB_a|q> in the level, (3, d, d)
    seconds: np.ndarray             # the second-order matrices, (3, 3, d, d)
    first: bool                     # the level splits at first order
    second: bool                    # the states differ at second order


class _Model:
    """A target: its sides and how a pair of states is numbered. The frequency of the pair
    (lower, upper) is E(upper) of the last side minus E(lower) of the first."""

    def __init__(self, target, tolerance: float = 1e-6):
        self.lines, self.tolerance, self.bare = None, tolerance, None
        if isinstance(target, SpinHamiltonian):
            if (target.g is not None and target.I and target.near is None      # given tensors
                    and np.abs(target.g_n).max() > 0
                    and np.ptp(np.linalg.eigvals(target.g_n)) <= 1e-9 * np.abs(target.g_n).max()):
                self.bare = float(target.g_n[0, 0])               # one number: the nucleus alone
            target = target.system()
        if isinstance(target, SpinSystem):
            self.sides = [_Side(target, None, tolerance)]
        elif isinstance(target, HyperfineLines):
            self.lines = target
            systems = (target.lower_system, target.upper_system)
            rows = (None, None)
            if target.method != "tensors":                     # only the levels of the two groups
                target.at()                     # refuses states that are not in them at B = 0
                rows = target._rows
            self.sides = [_Side(s, r, tolerance) for s, r in zip(systems, rows)]
        else:
            raise ValueError("the target is a SpinSystem, a SpinHamiltonian or a HyperfineLines, "
                             f"not {type(target).__name__} (for hyperfine_levels() give .system)")

    def pairs(self, pairs) -> np.ndarray:
        low, up = self.sides[0].size, self.sides[-1].size
        if pairs is None:
            out = [(i, j) for i in range(low) for j in range(up) if self.lines or i < j]
        else:
            try:
                out = [(range(low)[i], range(up)[j]) for i, j in pairs]
            except (IndexError, TypeError, ValueError):
                raise ValueError(f"pairs is a list of (lower, upper) state numbers, lower below "
                                 f"{low} and upper below {up}, not {pairs!r}") from None
            if not self.lines:
                if any(i == j for i, j in out):
                    raise ValueError("a pair needs two different states")
                out = [tuple(sorted(p)) for p in out]
        return np.array(sorted(set(out)), int).reshape(-1, 2)

    @property
    def offset(self) -> float:
        """What the energies of the two sides, each without its middle, leave out of a frequency."""
        return self.sides[-1].middle - self.sides[0].middle

    def evaluate(self, B: np.ndarray, lower: np.ndarray, upper: np.ndarray):
        """(frequency, gradient, curvature, usable, mixed) of the pair (lower[i], upper[i]) at B[i],
        the last two as in :meth:`_Side.level`. Entries at the same field share its
        diagonalisation."""
        n = len(B)
        frequency, gradient = np.empty(n), np.empty((n, 3))
        curvature, usable, mixed = np.empty((n, 3, 3)), np.empty(n, bool), np.empty(n)
        step = max(1, int(1e6 // max(s.dim for s in self.sides) ** 2))        # memory
        for start in range(0, n, step):
            part = slice(start, start + step)
            fields, j = np.unique(B[part], axis=0, return_inverse=True)
            solved = [side.solve(fields) for side in self.sides]
            j = j.reshape(-1)
            low = self.sides[0].level(solved[0], B[part], j, lower[part])
            up = self.sides[-1].level(solved[-1], B[part], j, upper[part])
            frequency[part] = up[0] - low[0] + self.offset
            gradient[part], curvature[part] = up[1] - low[1], up[2] - low[2]
            usable[part], mixed[part] = up[3] & low[3], np.maximum(up[4], low[4])
        return frequency, gradient, curvature, usable, mixed

    def doubt(self, B: np.ndarray) -> tuple[float, str]:
        """(error in GHz, sentence on it) where the crystal-field levels left out of a system in
        second order matter at B, else (0.0, ""); infinite where second order does not hold."""
        worst, remedy = (0.0, ""), {"remedy": _REMEDY} if self.lines else {}
        for side in (s for s in self.sides if s.near is not None):
            energies, _, index, _ = side.solve(B[None])
            worst = max(worst, side.near.doubt(B, np.ptp(energies[0, index[0]]), **remedy))
        return worst

    def frequency(self, B: np.ndarray, lower: int, upper: int) -> np.ndarray:
        """The frequencies of one pair at the fields B, without derivatives."""
        ends = []
        for side, state in ((self.sides[0], lower), (self.sides[-1], upper)):
            energies, _, index, _ = side.solve(B)
            ends.append(np.take_along_axis(energies, index, 1)[:, state])
        return ends[1] - ends[0] + self.offset

    def at(self, B: np.ndarray, pair):
        """For one point: [(side, energies, vectors, position of the state, positions of its
        level)] of the lower and the upper state."""
        out = []
        for side, state in zip((self.sides[0], self.sides[-1]), pair):
            energies, vectors, index, _ = (x[0] for x in side.solve(B[None]))
            m = int(index[state])
            same = np.abs(energies - energies[m]) <= rounding(energies + side.middle)
            out.append((side, energies, vectors, m, np.flatnonzero(same)))
        return out


# ---------------------------------------------------------------- the search

#: A point is converged when a Newton step would move it by less than this share of the box.
_CLOSE = 1e-6
#: Rounds of restarts for a pair, at most, and rounds in a row without a new point that end them.
_ROUNDS = 12
_EMPTY = 2


def _newton(curvature, gradient, axes, floor):
    """The Newton step in the coordinates along ``axes``. A direction along which the gradient is
    below ``floor`` gets none: that is rounding, or the null direction of a ring. A shallow
    valley keeps its step, however much steeper the walls are."""
    U, s, Vt = np.linalg.svd(curvature @ axes.T, full_matrices=False)     # (M,3,k) (M,k) (M,k,k)
    along = np.einsum("mak,ma->mk", U, gradient)
    keep = (np.abs(along) > floor) & (s > 1e-14 * s[:, :1])
    along = np.where(keep, along / np.where(keep, s, 1.0), 0.0)
    return np.einsum("mkj,mk->mj", Vt, along)


def _move(model, axes, at, i, new, lower, upper) -> np.ndarray:
    """Take the steps to ``new`` of the starts ``i`` that lower the gradient; returns which did.
    ``at`` holds [x, frequency, gradient, curvature, usable, mixed] of all starts."""
    values = model.evaluate(new @ axes, lower[i], upper[i])
    better = values[3] & (np.linalg.norm(values[1], axis=1) < np.linalg.norm(at[2][i], axis=1))
    for n, value in zip((0, 1, 2, 3, 5), (new, *values[:3], values[4])):
        at[n][i[better]] = value[better]
    return better


def _valley(model, axes, at, lower, upper, b_max, least, most, project=lambda x, i: x) -> None:
    """Newton steps, shortened until they help, for the starts of ``at`` with a gradient between
    ``least`` and ``most``. ``project`` changes a field that a step would reach."""
    share = np.ones(len(at[0]))
    for _ in range(40):
        size = np.linalg.norm(at[2], axis=1)
        i = np.flatnonzero(at[4] & (size > least) & (size < most) & (share > 1e-3))
        step = _newton(at[3][i], at[2][i], axes, 1e-4 * model.tolerance)
        length = np.linalg.norm(step, axis=1)
        far = length > 0.1 * _CLOSE * b_max
        if not far.any():
            break
        i = i[far]
        step = step[far] * (share[i] * np.minimum(1.0, b_max / 4 / length[far]))[:, None]
        new = project(np.clip(at[0][i] - step, -b_max, b_max), i)
        better = _move(model, axes, at, i, new, lower, upper)
        share[i] = np.where(better, np.minimum(1.0, 4 * share[i]), share[i] / 4)


def _refine(model: _Model, axes, x, lower, upper, b_max):
    """Damped Newton steps (Levenberg-Marquardt) to gradient = 0 for many starts at once, the
    coordinates x along ``axes`` kept within +-b_max and a step within b_max/4. Returns (x,
    frequency, gradient, curvature, mixed, converged): converged means |gradient| below the
    tolerance and a next Newton step below _CLOSE b_max; whether rounding lets one believe that
    slope is for the caller, from ``mixed``."""
    tolerance, longest = model.tolerance, b_max / 4
    x = np.clip(x, -b_max, b_max)
    at = [x, *model.evaluate(x @ axes, lower, upper)]
    _, _, gradient, curvature, usable, mixed = at
    damping = np.full(len(x), 1e-4)
    active = usable.copy()
    for _ in range(150):                         # many, for the long curved valleys of some lines
        i = np.flatnonzero(active)
        if not i.size:
            break
        J = curvature[i] @ axes.T                                                       # (M, 3, k)
        A = J.transpose(0, 2, 1) @ J
        right = np.einsum("mak,ma->mk", J, gradient[i])
        diagonal = np.einsum("mkk->mk", A)
        scale = diagonal.max(axis=1, keepdims=True)
        add = damping[i, None] * np.maximum(diagonal, 1e-6 * scale) + 1e-14 * scale
        add = np.where(scale > 0, add, 1.0)
        step = np.linalg.solve(A + add[:, :, None] * np.eye(len(axes)), right[..., None])[..., 0]
        length = np.linalg.norm(step, axis=1)
        step *= np.minimum(1.0, longest / np.maximum(length, 1e-300))[:, None]
        better = _move(model, axes, at, i, np.clip(x[i] - step, -b_max, b_max), lower, upper)
        damping[i] = np.where(better, np.maximum(damping[i] / 3, 1e-12), 4 * damping[i])
        size = np.linalg.norm(gradient[i], axis=1)
        done = (size < tolerance) & (~better | (length < 1e-9 * longest)) | (damping[i] > 1e8)
        active[i[done | (size < 1e-6 * tolerance)]] = False
    # A flat valley passes |gradient| < tolerance long before the point is reached, and the damped
    # steps do not move along it
    _valley(model, axes, at, lower, upper, b_max, -1.0, 1e4 * tolerance)
    converged = usable & (np.linalg.norm(gradient, axis=1) < tolerance)
    step = _newton(curvature[converged], gradient[converged], axes, 1e-4 * tolerance)
    converged[converged] = np.linalg.norm(step, axis=1) < _CLOSE * b_max
    return *at[:4], mixed, converged


def _starts(rng, starts: int, k: int, b_max: float) -> np.ndarray:
    """``starts`` fields in random directions, their size spread evenly in log|B| from b_max/1000 to
    1.5 b_max (clipped to the box), so that each decade gets as many."""
    direction = rng.normal(size=(starts, k))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    size = b_max * 10 ** rng.uniform(-3, np.log10(1.5), (starts, 1))
    return np.clip(direction * size, -b_max, b_max)


def _anticrossings(side: _Side, axes, x, b_max, rng):
    """Fields where two neighbouring levels of ``side`` nearly meet: (x, state below).

    Close to an anticrossing the two states form a two-level system whose gap is 2 |h + J.d|, with
    h and J from one diagonalisation; the step -J^+ h goes to the smallest gap. Repeated from every
    start for every pair of neighbours, it ends at the anticrossings. Directions along which the
    gap hardly changes are left out of J^+, by a random cut-off: often one direction alone counts,
    and the anticrossings of two levels form a surface, on which the ends spread."""
    below = np.tile(np.arange(side.size - 1), len(x))
    x = np.repeat(x, side.size - 1, axis=0)
    cut = 10 ** rng.uniform(-3, -0.5, len(x))
    for _ in range(8):
        half, J = side.crossing(x @ axes, below)
        step = np.linalg.pinv(J @ axes.T, rcond=cut)[:, :, 2] * half[:, None]
        length = np.linalg.norm(step, axis=1)
        x = x + step * np.minimum(1.0, b_max / 4 / np.maximum(length, 1e-300))[:, None]
    slope = np.linalg.norm(J @ axes.T, ord=2, axis=(1, 2))
    keep = (length * slope < half) & (half > side.floor) & (half < 0.1 * b_max * slope)
    keep &= np.abs(x).max(axis=1) <= b_max
    return x[keep], below[keep]


def _settle(model, axes, x, gradient, lower, upper, side, below):
    """Move x across the anticrossing of the states ``below`` and ``below`` + 1 of a side to where
    the pair has no slope in the steepest direction v of its gap. There half the gap is
    sqrt(w^2 + p^2) with p = s d.v and changes by s p/sqrt(w^2 + p^2) per tesla; the rest of the
    slope of the pair hardly changes over the anticrossing."""
    half, J = model.sides[side].crossing(x @ axes, below)
    half = np.maximum(half, 1e-300)
    U, s, Vt = np.linalg.svd(J @ axes.T, full_matrices=False)
    s, v, p = np.maximum(s[:, 0], 1e-300), Vt[:, 0], -half * U[:, 2, 0]
    sign = np.zeros(len(x))
    if side == len(model.sides) - 1:
        sign += (upper == below + 1) * 1.0 - (upper == below)
    if side == 0:
        sign -= (lower == below + 1) * 1.0 - (lower == below)
    sign *= s
    rest = np.einsum("ma,ma->m", gradient @ axes.T, v) - sign * p / half
    q = -rest / np.where(sign == 0, np.inf, sign)
    w = np.sqrt(np.maximum(half**2 - p**2, 0.0))
    to = np.where(np.abs(q) < 0.999, w * q / np.sqrt(1 - np.minimum(q**2, 0.999)), p)
    return x + ((to - p) / s)[:, None] * v


def _slide(model, axes, x, lower, upper, b_max, side, below):
    """Newton steps along a surface of anticrossings. The slope of a pair changes across it within
    a tiny distance and along it slowly, so a plain step along it leaves the surface and gains
    nothing: here each step is followed by :func:`_settle`. Returns the fields reached."""
    def settle(x, i):
        gradient = model.evaluate(x @ axes, lower[i], upper[i])[1]
        return np.clip(_settle(model, axes, x, gradient, lower[i], upper[i], side, below[i]),
                       -b_max, b_max)

    x = settle(np.clip(x, -b_max, b_max), np.arange(len(x)))
    at = [x, *model.evaluate(x @ axes, lower, upper)]
    _valley(model, axes, at, lower, upper, b_max, model.tolerance, np.inf, settle)
    return at[0]


class _Found:
    """The distinct points of each pair (:meth:`same` says which ends of the search are one), and in
    ``hidden`` the places where the slope is small but rounding can change it by more."""

    def __init__(self, model, axes, pairs, b_max):
        self.model, self.axes, self.b_max = model, axes, b_max
        self.points = {(int(i), int(j)): [] for i, j in pairs}
        self.hidden = {pair: [] for pair in self.points}

    def search(self, x, lower, upper, blind=False) -> None:
        """Refine these starts and add where they end. Only ``blind`` starts count as hits."""
        model, axes, b_max = self.model, self.axes, self.b_max
        x, f, g, c, mixed, ok = _refine(model, axes, x, lower, upper, b_max)
        i = np.flatnonzero(ok)
        i = i[np.lexsort((np.linalg.norm(g[i], axis=1), upper[i], lower[i]))]
        if not i.size:
            return
        x, f, g, c, lower, upper = x[i], f[i], g[i], c[i], lower[i], upper[i]
        mixed = mixed[i]
        clear = mixed <= model.tolerance
        fm, gm, _, okm, _ = model.evaluate(-x @ axes, lower, upper)              # time reversal
        mirrored = (okm & (np.linalg.norm(gm, axis=1) < model.tolerance)
                    & (np.abs(fm - f) <= 1e-9 * np.maximum(np.abs(f), 1.0)))
        B = x @ axes
        for j in np.flatnonzero(mirrored):                    # of B and -B the one with z, y, x > 0
            big = [v for v in B[j][::-1] if abs(v) > _CLOSE * b_max]
            if big and big[0] < 0:
                x[j], B[j], g[j] = -x[j], -B[j], -g[j]
        _, s, vt = np.linalg.svd(c @ axes.T)
        size = np.linalg.norm(B, axis=1)
        size = np.where(size > _CLOSE * b_max, size, b_max)
        # directions without curvature: to rounding, or as much as the slope left allows on a ring
        flat = s <= np.maximum(1e-7 * s[:, :1], 2 * model.tolerance / size[:, None])
        eig = np.linalg.eigvalsh(c)
        left = np.arange(len(x))
        while left.size:
            j = left[0]
            pair = int(lower[j]), int(upper[j])
            mine = (lower[left] == pair[0]) & (upper[left] == pair[1]) & (clear[left] == clear[j])
            here = mine & (np.linalg.norm(B[left] - B[j], axis=1) < _CLOSE * b_max)
            self.add(pair, {"x": x[j], "B": B[j], "f": f[j], "g": g[j], "c": c[j], "eig": eig[j],
                            "null": vt[j][flat[j]], "mirrored": bool(mirrored[j]),
                            "mixed": float(mixed[j]), "hits": int(here.sum()) if blind else 0})
            left = left[~here]

    def add(self, pair, entry) -> bool:
        """Count the entry to the point it belongs to, or make it a new one (True)."""
        points = (self.points if entry["mixed"] <= self.model.tolerance else self.hidden)[pair]
        sign = (1, -1) if entry["mirrored"] else (1,)               # the nearest first: it is cheap
        for other in sorted(points, key=lambda o: min(np.linalg.norm(entry["B"] - s * o["B"])
                                                      for s in sign)):
            if self.same(pair, entry, other):
                hits = entry["hits"] + other["hits"]
                if len(entry["null"]) and tuple(entry["B"].round(6)) > tuple(other["B"].round(6)):
                    other.update(entry)                             # of a ring, always the same end
                other["hits"] = hits
                return False
        points.append(dict(entry))
        return True

    def same(self, pair, a, b) -> bool:
        """One point: closer than _CLOSE b_max (to -B, where B and -B are both points); or both on
        one ring or sphere (:meth:`joined`); or no slope above the tolerance on the way from one to
        the other."""
        close, tolerance = _CLOSE * self.b_max, self.model.tolerance
        signs = sorted((1, -1) if a["mirrored"] else (1,),
                       key=lambda s: np.linalg.norm(a["B"] - s * b["B"]))
        other = signs[0] * b["B"]
        apart = np.linalg.norm(a["B"] - other)
        if apart < close:
            return True
        shift = abs(a["f"] - b["f"])
        size = np.linalg.norm(b["B"])
        if (len(a["null"]) and len(b["null"]) and shift <= 1e-7 * max(abs(b["f"]), 1e-2)
                and abs(np.linalg.norm(a["B"]) - size) <= max(close, 1e-4 * size)
                and np.abs(a["eig"] - b["eig"]).max() <= 1e-4 * np.abs(b["eig"]).max() + 1e-9
                # off its axis a ring can be nearer to the mirror image of another one than to it
                and any(self.joined(pair, a, s * b["x"], b["null"][0]) is not None for s in signs)):
            return True
        if shift > tolerance * apart:
            return False
        way = other + np.linspace(0.1, 0.9, 5)[:, None] * (a["B"] - other)
        _, g, _, ok, mixed = self.model.evaluate(way, *np.tile(pair, (len(way), 1)).T)
        return bool(ok.all() and np.linalg.norm(g, axis=1).max() < tolerance
                    and (a["mixed"] > tolerance or mixed.max() <= tolerance))

    def joined(self, pair, a, y, null) -> np.ndarray | None:
        """A point of the pair between the point a and the one at y, at their |B| and frequency, as
        on a ring or a sphere, or None. Images of a point that no ring joins have none. It is
        looked for from half way along the arc that the soft directions of the two ends give, from
        half way along the chord, and from a quarter turn to each side of that."""
        model, axes, x = self.model, self.axes, a["x"]
        size, apart = np.linalg.norm(x), np.linalg.norm(x - y)
        state, turn = np.array([pair]).T, null * apart / 2
        for to in (*_arc(x, y, a["null"][0], null),
                   (x + y) / 2, (x + y) / 2 + turn, (x + y) / 2 - turn):
            length = np.linalg.norm(to)
            if length <= 0.1 * size:
                continue
            to = to[None] * size / length
            f, g, _, ok, _ = model.evaluate(to @ axes, *state)
            if not (ok[0] and np.linalg.norm(g) < model.tolerance):
                to, f, g, _, _, ok = _refine(model, axes, to, *state, 2 * self.b_max)
            if ((ok[0] or np.linalg.norm(g) < model.tolerance)
                    and max(np.linalg.norm(to[0] - x), np.linalg.norm(to[0] - y)) < 0.8 * apart
                    and abs(np.linalg.norm(to[0]) - size) <= max(_CLOSE * self.b_max, 1e-4 * size)
                    and abs(f[0] - a["f"]) <= 1e-7 * max(abs(a["f"]), 1e-2)):
                return to[0]
        return None

    def near(self, pair, rng, count, k) -> np.ndarray | None:
        """``count`` starts near points of pairs that share a level with ``pair`` (and its own)."""
        shared = [p for other, points in self.points.items() for p in points
                  if not self.model.lines and set(other) & set(pair)
                  or self.model.lines and (other[0] == pair[0] or other[1] == pair[1])]
        if not shared:
            shared = [p for points in self.points.values() for p in points]
        if not shared:
            return None
        x = np.array([p["x"] for p in shared])
        seeds = np.concatenate([x, -x])[rng.integers(2 * len(x), size=count)]
        size = np.maximum(np.linalg.norm(seeds, axis=1, keepdims=True), 1e-2 * self.b_max)
        return seeds + 0.6 * size * 10 ** rng.uniform(-2, 0, (count, 1)) * rng.normal(
            size=(count, k))


def _half(model, axes, pairs, starts, b_max, seed, zero) -> _Found:
    """One search: blind starts, then for each pair rounds of starts near the points found and at
    small gaps of its levels to their neighbours, until _EMPTY
    rounds in a row add none to it. ``zero``: whether zero field is a blind start."""
    rng = np.random.default_rng(seed)
    k = len(axes)
    found = _Found(model, axes, pairs, b_max)
    x = _starts(rng, starts, k, b_max)
    gaps = [_anticrossings(side, axes, x, b_max, rng) for side in model.sides]
    for x0, blind in ((np.zeros((1, k)), zero), (x, True)):
        lower, upper = np.tile(pairs, (len(x0), 1)).T
        found.search(np.repeat(x0, len(pairs), axis=0), lower, upper, blind=blind)     # one field
    empty = dict.fromkeys(found.points, 0)                                         # for all pairs
    count = max(starts // 2, 10)
    for _ in range(_ROUNDS if starts else 0):
        before = {pair: len(points) for pair, points in found.points.items()
                  if empty[pair] < _EMPTY}
        if not before:
            break
        near = {pair: found.near(pair, rng, count, k) for pair in before}
        near = {pair: x for pair, x in near.items() if x is not None}
        if near:
            found.search(np.concatenate(list(near.values())),
                         *np.repeat(list(near), count, axis=0).T)
        for side, (at, below) in enumerate(gaps):
            pick = [(pair, np.flatnonzero(np.isin(below, states) | np.isin(below + 1, states)))
                    for pair in before for states in [pair[side:side + 1] if model.lines else pair]]
            pick = [(pair, rng.choice(mine, count)) for pair, mine in pick if mine.size]
            if pick:
                mine = np.concatenate([m for _, m in pick])
                lower, upper = np.repeat([pair for pair, _ in pick], count, axis=0).T
                found.search(_slide(model, axes, at[mine], lower, upper, b_max, side, below[mine]),
                             lower, upper)
        for pair, number in before.items():
            empty[pair] = 0 if len(found.points[pair]) > number else empty[pair] + 1
    return found


def _search(model, axes, pairs, starts, b_max, seed) -> tuple[_Found, str, bool]:
    """Two independent halves of the search put together, the sentence on what may be missing, and
    whether it is a warning."""
    if not starts:
        return (_half(model, axes, pairs, 0, b_max, seed, True),
                "Only zero field was looked at (starts = 0).", False)
    found, second = (_half(model, axes, pairs, n, b_max, s, zero) for n, s, zero in zip(
        ((starts + 1) // 2, starts // 2), np.random.SeedSequence(seed).spawn(2), (True, False)))

    def away(p) -> bool:                                          # both halves look at zero field
        return bool(np.linalg.norm(p["B"]) > _CLOSE * b_max)

    one, two = (sum(away(p) for points in half.points.values() for p in points)
                for half in (found, second))
    both = two - sum(found.add(pair, p) and away(p)
                     for pair, points in second.points.items() for p in points)
    for pair, places in second.hidden.items():
        for p in places:
            found.add(pair, p)
    return found, *_completeness(one, two, both, starts, model.lines is not None)


def _completeness(one: int, two: int, both: int, starts: int,
                  optical: bool = False) -> tuple[str, bool]:
    """The sentence on two halves of a search that found so many points, and whether to warn. A
    number of missing points from this (one - both)(two - both)/both, as for animals caught twice,
    came out several times too small in tests: the points are not equally hard to meet."""
    end = "No search from random fields is complete."
    if one == two == both:
        found = f"found the same {both} point{'s' * (both != 1)}" if both else "found no point"
        if optical:
            end = ("For optical lines agreeing halves are no proof of that: in the case measured "
                   "(141Pr, six lines) 200 starts missed points although the halves agreed, and "
                   f"1000 starts found all. {end}")
        return f"Two independent halves of the search {found} away from zero field. {end}", False
    return (f"Two independent halves of the search found {one} and {two} points away from zero "
            f"field, only {both} of them in common: others are likely missing from both; search "
            f"with more starts than {starts}. {end}"), True


def _arc(x, y, t, u) -> tuple:
    """The field half way from x to y on the circle with the tangent t at x and u at y (unit
    vectors), if the two turn enough to tell; else nothing."""
    t, u = (v * np.sign(v @ (y - x)) for v in (t, u))                        # both towards y
    turned = np.linalg.norm(t - u)                  # 2 sin(half the angle of the arc)
    if turned <= 1e-6:
        return ()
    rise = np.linalg.norm(y - x) / 2 * np.tan(np.arcsin(min(turned / 2, 1.0)) / 2)
    return ((x + y) / 2 + (t - u) / turned * rise,)


def _circle(a, b, c) -> tuple[float, np.ndarray | None]:
    """(radius, the field one radian past a) of the circle through three fields; (inf, None) if
    they lie on a line."""
    u, v = (np.pad(w - a, (0, 3 - len(a))) for w in (b, c))       # one or two directions too
    normal = np.cross(u, v)
    area = np.linalg.norm(normal)                                          # twice the triangle's
    if area <= 1e-6 * (u @ u + v @ v):
        return np.inf, None
    r = np.cross(normal, (u @ u) * v - (v @ v) * u) / (2 * area**2)          # from the centre to a
    on = (np.cos(1) - 1) * r + np.sin(1) * np.cross(normal / area, r)
    return float(np.linalg.norm(r)), a + on[:len(a)]


def _continuum(found, p, pair) -> tuple[np.ndarray | None, str]:
    """(direction, "ring", "sphere" or "line") if the point is one of a continuum, else (None, "").
    Checked with a long step along each direction without curvature: half the box for a straight
    line of points. For a ring the search from a step of 0.3 |B| has to end at the same |B| and
    more than 0.15 |B| away. Where it does not, shorter steps are tried too. Their end counts if it
    is more than 1e-3 |B| away (nearer, rounding can do it), a point is found between the two, and
    either the end is more than 0.15 of the radius of the circle through the three away or that
    circle goes on as points: one radian from the point on it there is one, within 1 % of the
    radius."""
    model, axes, b_max = found.model, found.axes, found.b_max
    x, size, state = p["x"], np.linalg.norm(p["x"]), np.array([pair]).T
    none = 1e-3 * model.tolerance                                   # a slope that may be rounding

    def reached(to, slope=none):
        """Where a search from ``to`` ends, if that is a point at this |B| and frequency."""
        y, f, g, _, _, ok = _refine(model, axes, to[None], *state, 2 * b_max)  # may leave the box
        same = (abs(np.linalg.norm(y) - size) <= 1e-5 * size
                and abs(f[0] - p["f"]) <= 1e-7 * max(abs(p["f"]), 1e-2))
        return y[0] if same and (ok[0] or np.linalg.norm(g) <= slope) else None

    rings = []
    for null in p["null"]:
        direction = null @ axes
        f, g, _, ok, _ = model.evaluate((x + 0.5 * b_max * null)[None] @ axes, *state)
        if (ok[0] and abs(f[0] - p["f"]) <= 1e-9 * max(abs(p["f"]), 1.0)
                and np.linalg.norm(g) <= none):
            return direction, "line"
        for share in (0.3, 0.03, 0.003) if size > _CLOSE * b_max else ():
            to = x + share * size * null
            y = reached(to * size / np.linalg.norm(to))
            if y is None:
                continue
            chord = np.linalg.norm(y - x)
            if share == 0.3 and chord > 0.15 * size:
                rings.append(direction)
                break
            if chord <= max(10 * _CLOSE * b_max, 1e-3 * size):
                continue
            between = found.joined(pair, p, y, null)
            if between is None:
                continue
            radius, on = _circle(x, between, y)
            if chord <= 0.15 * radius:                                  # a short piece of an arc
                z = None if on is None else reached(on, model.tolerance)   # as joined() does
                if z is None or np.linalg.norm(z - on) > 0.01 * radius:
                    continue
            rings.append(direction)
            break
    return (rings[0], "sphere" if len(rings) > 1 else "ring") if rings else (None, "")


# ---------------------------------------------------------------- zero field

def _zero_field(model, axes, pairs) -> tuple[dict, list[str]]:
    """Lines of levels that split from B = 0 on: ({pair: entry} of those without a slope there,
    sentences on every such level).

    In a field t n the states of a level start as the eigenvectors w of n.F, with F_a the matrices
    of dH/dB_a in the level; their energies are E + t w.(n.F).w + t^2 w.S(n, n).w/2, with S the
    second-order matrices (states with equal slopes: the eigenvectors of S(n, n) among them). A pair
    of states is a clock transition at zero field if the slopes agree for every direction n. If in
    addition the difference of the second derivatives is n.C.n, C is its curvature."""
    zero, tolerance = np.zeros(3), model.tolerance
    n = np.random.default_rng(0).normal(size=(60, 3))
    n /= np.linalg.norm(n, axis=1)[:, None]
    split, branches, sentences = [{}, {}], [{}, {}], []
    names = ("lower ", "upper ") if model.lines else ("",)
    for which, side in enumerate(model.sides):
        energies, vectors, index, _ = (x[0] for x in side.solve(zero[None]))
        for state in np.unique(pairs[:, which] if model.lines else pairs):
            same = np.flatnonzero(np.abs(energies - energies[index[state]])
                                  <= rounding(energies + side.middle))
            states = tuple(int(i) for i in np.flatnonzero(np.isin(index, same)))
            if state in branches[which] or len(states) != len(same):
                continue
            shared = side.shared(energies, vectors, zero, same)
            slopes, bends = _branches(shared, n)
            branches[which].update({s: (energies[same[0]], slopes[:, i], bends[:, i], states)
                                    for i, s in enumerate(states)})
            if shared.first or shared.second:
                along = [np.linalg.eigvalsh(np.tensordot(a, shared.matrices, 1)) for a in axes]
                split[which][states] = (names[which], shared.first, along)
    if not model.lines:
        split[1], branches[1] = split[0], branches[0]
    entries = {}
    for low, up in ((int(i), int(j)) for i, j in pairs):
        if low not in branches[0] or up not in branches[1]:
            continue
        (e0, s0, b0, level0), (e1, s1, b1, level1) = branches[0][low], branches[1][up]
        if not (level0 in split[0] or level1 in split[1]) or not model.lines and level0 == level1:
            continue
        if np.abs(s1 - s0).max() > tolerance:
            continue
        i, j = np.triu_indices(3)
        terms = n[:, i] * n[:, j] * np.where(i == j, 1, 2)
        value = b1 - b0
        c = np.linalg.lstsq(terms, value, rcond=None)[0]
        C = np.zeros((3, 3))
        C[i, j] = C[j, i] = c
        size = np.abs(value).max()
        if np.abs(terms @ c - value).max() > 1e-6 * size:
            C[:] = np.nan
            sentences.append(f"The line {low} -> {up} has no slope at B = 0, but no one curvature: "
                             f"it depends on the direction of the field, {value.min():.4g} to "
                             f"{value.max():.4g} GHz/T^2.")
        entries[low, up] = {"x": np.zeros(len(axes)), "B": zero, "f": e1 - e0 + model.offset,
                            "g": zero, "c": C,
                            "null": [], "mirrored": True, "hits": 1}
    notes = []
    for which in range(len(model.sides)):
        for states, (name, first, along) in split[which].items():
            who = f"At B = 0 the {name}states {', '.join(map(str, states))} are one level that "
            if first:
                slopes = [np.abs(v - v.mean()).max() for v in along]
                steepest = int(np.argmax(slopes))
                who += (f"splits at first order, by up to {slopes[steepest]:.4g} GHz/T along "
                        f"{np.round(axes[steepest], 3) + 0.0}: a line to or from it moves with "
                        "the field and is no clock transition there")
            else:
                who += "has no slope, but its states bend differently"
            mine = [f"{i} -> {j}" for i, j in entries
                    if (which == 0 or not model.lines) and i in states
                    or (which == 1 or not model.lines) and j in states]
            notes.append(who + (f", except {', '.join(mine)}." if mine and first else "."))
    return entries, notes + sentences


def _branches(shared: _Shared, n) -> tuple[np.ndarray, np.ndarray]:
    """First and second derivative of the energies of a level's states along the directions n,
    (directions, states), the states by ascending energy just off zero field."""
    first = np.tensordot(n, shared.matrices, 1)
    second = np.einsum("ma,mb,abpq->mpq", n, n, shared.seconds)
    slopes, w = np.linalg.eigh(first)
    bends = np.empty_like(slopes)
    equal = 1e-6 * np.abs(shared.matrices).max() if shared.first else np.inf
    for m, slope in enumerate(slopes):
        groups = np.split(np.arange(len(slope)), np.flatnonzero(np.diff(slope) > equal) + 1)
        for g in groups:
            bends[m, g] = np.linalg.eigvalsh(w[m][:, g].conj().T @ second[m] @ w[m][:, g])
    return slopes, bends


# ---------------------------------------------------------------- results

@dataclass(frozen=True, eq=False)
class ClockPoint:
    """One field where the frequency of one transition has no slope.

    lower, upper : state numbers, from 0 by ascending energy at B (optical: of the lower and of the
        upper group). B : tesla. frequency : GHz (optical: from the centre of the line).
    gradient (3,) GHz/T, what is left of it; curvature d2f/dB_a dB_b (3, 3) GHz/T^2, NaN at a zero
        field where it depends on the direction of the field (``notes`` of the list say between
        which values).
    strength : for a spin transition |<upper|dH/dB_a|lower>| for a = x, y, z in GHz/T, the matrix
        element that an AC field b_a cos(2 pi f t) drives with (Rabi frequency b_a x strength).
        Where levels are degenerate at B, it is that of one state of the lower level into the upper
        level as a whole: the root of the sum of |<u|dH/dB_a|l>|^2 over the upper states u, its
        square averaged over the lower states l. It is the same for every pair of states of the two
        levels, so do not add it over them.
        For an optical line the strength of
        :meth:`~starkfield.hyperfine_lines.LinesAtField.strength`
        (cm^2, or relative for two singlets without dipoles), 0 for a forbidden line. There
        degenerate states each get an even share, so that all lines add up to the total: one lower
        state absorbs into a degenerate upper level the sum over its states.
    hits : how many of the random starts ended here (or at -B, or on the same ring); 0 for a point
        that only the later starts, at small gaps and near other points, found.
    mirrored : the point is also at -B with the same frequency (time reversal); listed once.
    ring : None, or a unit vector along which the frequency does not change: the point is a sample
        of a continuum of points, and ``shape`` says of which: "ring" (an axial system), "sphere"
        (an isotropic one; both have the |B| of the sample) or "line" (also a plane). This is
        recognised numerically: a ring of a radius below about |B|/1000, or one on which the
        searches fail, stays unmarked and may be listed more than once; and at an extremely sharp
        point rounding leaves the slope below the tolerance over a small piece, which may then be
        called a ring or a sphere.
    derivatives : name -> d(frequency)/d(unit) for the ``perturbations`` of the search.
    exact : None, or (width, shift) in GHz under the ``noise`` of the search from random fields,
        each diagonalised, where the second order is off by more than 10 % of the width.
    doubt : (error in GHz, sentence with its cause and remedy) where crystal-field levels left out
        of the system come close at this field, by the rule of
        :func:`~starkfield.hyperfine.hyperfine_levels`; else (0.0, "").
    """

    lower: int
    upper: int
    B: np.ndarray
    frequency: float
    gradient: np.ndarray
    curvature: np.ndarray
    strength: np.ndarray | float
    hits: int
    mirrored: bool
    ring: np.ndarray | None
    derivatives: dict
    noise: object
    axes: np.ndarray
    shape: str = ""
    exact: tuple[float, float] | None = None
    model: object = None                                      # the target, for spread()
    doubt: tuple[float, str] = (0.0, "")

    @property
    def bend(self) -> float:
        """Largest size of a principal curvature, GHz/T^2."""
        if np.isnan(self.curvature).any():
            return float("nan")
        return float(np.abs(np.linalg.eigvalsh(self.curvature)).max())

    def _checked(self, noise) -> bool:
        """Whether ``exact`` holds for this noise: none given, or that of the search."""
        return self.exact is not None and (noise is None or np.allclose(
            _covariance(noise), _covariance(self.noise), rtol=1e-9, atol=0))

    def width(self, noise=None) -> float:
        """Standard deviation (GHz) of the frequency under Gaussian field noise, to second order:
        sqrt(g.S.g + tr(CSCS)/2), with gradient g, curvature C and covariance S of the field.

        noise : standard deviation per component in tesla, or the covariance (3, 3) in T^2;
        default the ``noise`` of the search. For that noise, given or not, the value is that of
        ``exact`` where there is one. For any other noise it is the formula alone, which holds while
        the noise is small against the field scale on which the curvature changes, such as the width
        of an anticrossing: search with that noise to have it checked. This is the spread of the line
        for slow noise (static during one measurement), not a coherence time T2. The mean of the
        frequency also moves, by :meth:`shift`.
        """
        if self._checked(noise):
            return self.exact[0]
        return _width(self.gradient, self.curvature, self.noise if noise is None else noise)

    def shift(self, noise=None) -> float:
        """Mean shift (GHz) of the frequency under that noise: tr(CS)/2, or that of ``exact``."""
        if self._checked(noise):
            return self.exact[1]
        S = _covariance(self.noise if noise is None else noise)
        return float(np.trace(self.curvature @ S) / 2)

    def __repr__(self) -> str:
        shape = f", one of a {self.shape}" if self.shape else ""
        return (f"ClockPoint({self.lower} -> {self.upper} at B = {np.round(1e3 * self.B, 4)} mT: "
                f"{self.frequency:.6f} GHz, curvature {self.bend:.4g} GHz/T^2, {self.hits} hits"
                f"{shape})")


class ClockPoints(Sequence):
    """The points of :func:`clock_points`, by width if a noise was given, else by the largest
    curvature. ``notes`` are sentences on what is not in the list and why; ``starts`` and ``b_max``
    are those of the search."""

    def __init__(self, points, notes, starts, b_max, noise, optical):
        self._points, self.notes = list(points), list(notes)
        self.starts, self.b_max, self.noise, self._optical = starts, b_max, noise, optical

    def __len__(self) -> int:
        return len(self._points)

    def __getitem__(self, i):
        return self._points[i]

    def table(self, noise=None, limit: int | None = None) -> str:
        """The points as text: states, field (mT), frequency (GHz), largest curvature (GHz/T^2),
        width (kHz), drive strength (spin: length of the vector in GHz/T; optical: as
        :attr:`ClockPoint.strength`), the number of random starts that found the point, and marks
        for a continuum, a forbidden line, a width that is not that of the second order, and the
        estimated error of the levels where crystal-field levels left out come close.
        ``noise``: another one than that of the search gives widths by the second order alone. Sorted
        by width if there is a noise. ``limit`` shows the first rows only."""
        points, widths = self._points, None
        if noise is not None or self.noise is not None:
            widths = {id(p): p.width(noise) for p in points}
            points = sorted(points, key=lambda p: _last(widths[id(p)]))
        width = "" if widths is None else f" {'width kHz':>10}"
        lines = [f"{'lower':>5} {'upper':>5} {'Bx mT':>10} {'By mT':>10} {'Bz mT':>10} "
                 f"{'GHz':>11} {'GHz/T^2':>10}{width} {'strength':>10} {'hits':>5}"]
        for p in points[:limit]:
            x, y, z = (1e3 * p.B).round(4) + 0.0
            width = "" if widths is None else f" {1e6 * widths[id(p)]:10.4g}"
            strength = p.strength if self._optical else np.linalg.norm(p.strength)
            marks = [f"{p.shape}, |B| = {1e3 * np.linalg.norm(p.B):.4f} mT"
                     if p.shape in ("ring", "sphere") else p.shape,
                     "" if np.any(p.strength) else "forbidden",
                     "exact width" if p._checked(noise) else "",
                     f"levels wrong by up to {1e3 * p.doubt[0]:.2g} MHz" if p.doubt[1] else ""]
            lines.append(f"{p.lower:5d} {p.upper:5d} {x:10.4f} {y:10.4f} {z:10.4f} "
                         f"{p.frequency:11.6f} {p.bend:10.4g}{width} {strength:10.3g} "
                         f"{p.hits:5d}  {'; '.join(m for m in marks if m)}".rstrip())
        if limit is not None and len(points) > limit:
            lines.append(f"... {len(points) - limit} more")
        return "\n".join(lines + self.notes)

    def __repr__(self) -> str:
        return (f"ClockPoints({len(self)} points up to {self.b_max:g} T from {self.starts} starts, "
                f"{len(self.notes)} notes)")


def _doubts(doubts, marked: str, refused: str) -> list[str]:
    """Sentences on :meth:`_Model.doubt` at many fields: the largest error for each set of levels,
    and the first field where second order does not hold. The worst goes to the log."""
    worst, far = {}, [text for error, text in doubts if error == np.inf]
    for error, text in sorted(d for d in doubts if 0 < d[0] < np.inf):
        worst[text.partition(" (")[0]] = text
    count = sum(0 < error < np.inf for error, _ in doubts)
    notes = [f"{len(far)} {refused}, for example: {far[0]}."] if far else []
    if worst:
        notes.append(f"{count} {marked}: " + ". Also: ".join(reversed(worst.values())) + ".")
    _tell(far[0] if far else next(reversed(worst.values()), ""))
    return notes


def _hidden(model, found: _Found, at_zero: dict) -> list[str]:
    """The sentence on the places where the slope comes out below the tolerance but rounding can
    change it by more: no point is listed there, so the list has to say it."""
    places = []
    for pair, ends in found.hidden.items():
        listed = found.points[pair] + ([at_zero[pair]] if pair in at_zero else [])
        for p in ends:
            (*_, low), (*_, up, _) = model.at(p["B"], pair)
            if not (model.lines is None and up in low                 # one level: no transition
                    or any(found.same(pair, p, q) for q in listed)
                    or model.doubt(p["B"])[0] == np.inf):
                places.append((pair, p["mixed"]))
    if not places:
        return []
    tolerance, pairs = model.tolerance, sorted({pair for pair, _ in places})
    named = ", ".join(f"{i} -> {j}" for i, j in pairs[:8])
    if len(pairs) > 8:
        named += f" and {len(pairs) - 8} more pairs"
    lifted = sum(mixed <= 10 * tolerance for _, mixed in places)
    help_ = (f"A tolerance = {10 * tolerance:.0e} lifts this limit for {lifted} of them"
             if lifted else "A larger tolerance may lift this limit")
    note = (f"At {len(places)} more place{'s' * (len(places) != 1)} that the search met ({named}) the "
            f"slope comes out below {tolerance:g} GHz/T, but rounding can change it by more, so no "
            f"point is listed there, although there may be one. {help_}; a system with fewer "
            "states has less rounding (second order in place of the full space).")
    log.warning(note)
    return [note]


def _last(value: float) -> float:
    return np.inf if np.isnan(value) else value


def _exact_width(model, p: ClockPoint) -> ClockPoint:
    """The point with ``exact`` set where its second order fails for its noise: on 200 random
    fields of the noise, diagonalised, the standard deviation or the mean of the frequency differs
    from that of the second order on the same fields by more than 10 % of the width. The numbers
    given are then those of 4000 fields (the width to a few per cent). The fields are independent:
    at a clock point the shift is nearly even in the offset, so a field and its mirror image would
    count once."""
    value, axes = np.linalg.eigh(_covariance(p.noise))
    root = axes * np.sqrt(np.maximum(value, 0.0))
    rng = np.random.default_rng(0)

    def shifts(count):
        d = rng.normal(size=(count, 3)) @ root.T
        return d, model.frequency(p.B + d, p.lower, p.upper) - p.frequency

    d, f = shifts(200)
    second = d @ p.gradient + np.einsum("ma,ab,mb->m", d, p.curvature, d) / 2
    off = max(abs(f.std() - second.std()), abs(f.mean() - second.mean()))
    largest = max(side.largest for side in model.sides) + abs(model.offset)
    if off <= 0.1 * second.std() + 1e-12 + _ROUNDING * largest:    # rounding of a frequency
        return p
    f = shifts(4000)[1]
    return replace(p, exact=(float(f.std()), float(f.mean())))


# ---------------------------------------------------------------- the search, public

def clock_points(target, b_max: float, pairs=None, directions=None, starts: int = 200,
                 noise=None, pol="isotropic", perturbations=None, *, k=None, n: float = 1.0,
                 local: str = "virtual", tolerance: float = 1e-6, seed: int = 0) -> ClockPoints:
    """All fields found where a transition frequency of ``target`` has no first-order Zeeman shift.

    Parameters
    ----------
    target : :class:`~starkfield.hyperfine.SpinSystem` or
        :class:`~starkfield.hyperfine.SpinHamiltonian` (spin transitions), or
        :class:`~starkfield.hyperfine_lines.HyperfineLines` (optical lines, frequency = centre +
        E(upper state) - E(lower state); only the states of its two levels count).
    b_max : each field component (along ``directions``) stays within +-b_max tesla.
    pairs : (lower, upper) state numbers; default all pairs of a spin system, all lines of an
        optical target. Each pair costs the same, so name them for a large system.
    directions : rows span the fields searched, e.g. ``[[0, 0, 1]]``; default all. Oblique rows are
        made orthogonal, the first one kept. The whole gradient has to vanish in any case.
    starts : number of random start fields (zero field is one more). They are split into two
        independent halves. In each, a pair is searched from all of its starts, then in rounds from
        starts at small gaps between neighbouring levels, where the sharp points are, and near the
        points found so far, until two rounds in a row add none. Against an independent search the
        default missed points of optical lines: of six lines of 141Pr:Y2SiO5 in 12 runs of 20 (in 5
        of these the two halves agreed), of five lines of 167Er:Y2SiO5 2 to 14 % of them. 800 to
        1000 starts missed 0 to 2 %: give 1000 for optical lines.
    noise : standard deviation of the field (T) or its covariance (T^2): sorts the list by the
        width that it makes (:meth:`ClockPoint.width`), which is compared with random fields for
        every point.
    pol, k, n, local : the light of the optical strengths, as in
        :meth:`~starkfield.hyperfine_lines.LinesAtField.strength`.
    perturbations : {name: change of H per unit}, a Hermitian matrix in GHz per unit in the basis of
        the system; for an optical target a pair (lower, upper) of matrices in the bases of
        ``lower_system`` and ``upper_system``. Each point then has d(frequency)/d(unit).
        Matrices in the basis of the ion, such as those of :mod:`starkfield.response` (cm^-1), are
        first put into that basis: with all levels (method "full") that is
        ``np.kron(c.conj().T @ V @ c, np.eye(2 I + 1)) / constants.GHZ`` with c =
        ``scheme.vectors``.
    tolerance : largest |gradient| accepted, GHz/T. Where two levels are so close that rounding
        alone can change a gradient by more than this, no point is listed, and ``notes`` says at how
        many places the slope came out below it all the same. seed : of the random starts.

    No search from random fields finds every point for certain; an empty list is no proof of
    absence. ``notes`` compares what the two halves found, and the log warns if they differ. At
    zero field degenerate levels are no error: ``notes`` says which levels split there and how
    fast, and a line between split states that has no slope is listed. Levels are numbered by
    energy, so a pair changes its identity where levels truly cross. The fields are those of the
    magnetic subsite that the tensors describe; the points of another subsite are their images
    under the operation that connects the two.

    A system in second order (:func:`~starkfield.hyperfine.hyperfine_levels`,
    :func:`~starkfield.hyperfine.spin_hamiltonian`, optical lines) fails in fields that bring other
    crystal-field levels close. A point there is marked in the table and has a ``doubt``; where the
    second order does not hold at all the point is left out, and ``notes`` says how many.

    Tensors from a paper mostly have the g_n of the bare nucleus. For a doublet the other
    crystal-field levels add to it, for 167Er3+ up to 130 times as much, and the points away
    from zero field move or vanish. ``notes`` and the log say so for a SpinHamiltonian from given
    tensors with one g_n for all directions. A SpinSystem does not carry where its g_n came from,
    so nothing is said for one, nor for tensors from a crystal field or with g_n = 0.
    """
    model = _Model(target, tolerance)
    pairs = model.pairs(pairs)
    if not (np.ndim(b_max) == 0 and np.isfinite(b_max) and b_max > 0):
        raise ValueError(f"b_max is the largest field in tesla, a positive number, not {b_max!r}")
    if not (np.ndim(starts) == 0 and starts == int(starts) and starts >= 0):
        raise ValueError(f"starts is a number of start fields, not {starts!r}")
    axes = np.eye(3) if directions is None else np.atleast_2d(np.asarray(directions, float))
    if axes.ndim != 2 or axes.shape[1] != 3 or len(axes) > 3 or not np.isfinite(axes).all() \
            or np.linalg.matrix_rank(axes) < len(axes):
        raise ValueError("directions are up to three independent field directions, one per row, "
                         f"not {directions!r}")
    q, r = np.linalg.qr(axes.T)
    axes = (q * np.sign(np.diag(r))).T
    if noise is not None:
        _covariance(noise)
    changes = _changes(model, perturbations or {})

    found, completeness, warn = _search(model, axes, pairs, int(starts), b_max, seed)
    at_zero, notes = _zero_field(model, axes, pairs)
    notes += _hidden(model, found, at_zero)
    points, doubts = [], []
    for pair, ends in found.points.items():
        for p in ends + ([at_zero[pair]] if pair in at_zero else []):
            extra = _point(model, p["B"], pair, pol, k, n, local, changes)
            if extra is None:                                    # one level: the pair is no line
                continue
            doubts.append(model.doubt(p["B"]))
            if doubts[-1][0] == np.inf:
                continue
            ring, shape = _continuum(found, p, pair)
            point = ClockPoint(*pair, p["B"].copy(), float(p["f"]), p["g"].copy(), p["c"].copy(),
                               extra[0], p["hits"], p["mirrored"], ring, extra[1], noise, axes,
                               shape, model=model, doubt=doubts[-1])
            points.append(point if noise is None else _exact_width(model, point))
    points.sort(key=lambda p: (_last(p.bend if noise is None else p.width()), p.lower, p.upper))
    if warn:
        log.warning(completeness)
    notes += _doubts(doubts, "points are marked, their levels are uncertain",
                     "more points were found where second order fails and are not listed")
    if model.bare is not None and any(np.linalg.norm(p.B) > 1e-9 * b_max for p in points):
        notes.append(f"these tensors have the g_n of a bare nucleus ({model.bare:.4g}, one number "
                     "for all directions). The other crystal-field levels change it, for 167Er3+ up "
                     "to 130 times, so points away from zero field can move or vanish: "
                     "compare with hyperfine_levels() of a crystal field, or give a measured g_n "
                     "tensor")
        log.warning(notes[-1])
    return ClockPoints(points, [*notes, completeness], int(starts), float(b_max), noise,
                       model.lines is not None)


def _changes(model, perturbations) -> dict:
    """name -> [matrix of the lower side, matrix of the upper side] (the same for a spin system)."""
    out = {}
    for name, value in dict(perturbations).items():
        if model.lines is None:
            parts = [value]
        else:
            if not (isinstance(value, (tuple, list)) and len(value) == 2):
                raise ValueError(f"perturbation {name!r}: for optical lines give a pair of "
                                 "matrices (lower, upper), in GHz per unit")
            parts = list(value)
        parts = [_dense(m) for m in parts]
        for m, side in zip(parts, model.sides):
            if (m.shape != (side.dim, side.dim) or not np.isfinite(m).all()
                    or np.abs(m - m.conj().T).max() > 1e-8 * np.abs(m).max()):
                raise ValueError(f"perturbation {name!r} needs Hermitian {side.dim} x {side.dim} "
                                 f"matrices in the basis of the system, not {m.shape}")
        out[name] = [parts[0], parts[-1]]
    return out


def _point(model, B, pair, pol, k, n, local, changes):
    """(strength, derivatives) at a found point; None if both states are one level."""
    (side, _, low_v, low_m, low), (_, _, up_v, up_m, up) = model.at(B, pair)
    if model.lines is None:
        if up_m in low:
            return None
        x = up_v[:, up].conj().T @ side.images(B, low_v[:, low])        # (3, n_up, n_low)
        strength = np.sqrt(np.sum(np.abs(x) ** 2, axis=(1, 2)) / len(low))     # all upper states
        if np.linalg.norm(strength) <= 1e-9 * np.abs(side.H1).max():     # rounding: forbidden
            strength = np.zeros(3)
    else:
        every = model.lines._at(B).strength(pol, k, n, local)
        strength = float(every[pair[1], pair[0]])
        if strength <= 1e-12 * every.max():                               # rounding: forbidden
            strength = 0.0
    derivatives = {}
    for name, matrices in changes.items():
        value = 0.0
        for sign, matrix, vectors, level in ((-1, matrices[0], low_v, low),
                                             (1, matrices[1], up_v, up)):
            m = vectors[:, level].conj().T @ matrix @ vectors[:, level]
            mean = np.trace(m).real / len(level)
            if np.abs(m - mean * np.eye(len(level))).max() > 1e-9 * np.abs(matrix).max():
                mean = np.nan                       # it splits the degenerate level: no one slope
            value += sign * mean
        derivatives[name] = float(value)
    return strength, derivatives


# ---------------------------------------------------------------- the spread from the errors

@dataclass(frozen=True, eq=False)
class Spread:
    """One point followed through changed tensors (:func:`spread`).

    B (n, 3) tesla and frequency (n,) GHz of the followed point, NaN where it was lost;
    at_nominal (n,) GHz and gradients (n, 3) GHz/T of every sample at the field of the point.
    ``notes`` : sentences on samples in which other crystal-field levels come close, as for
    :func:`clock_points`; where second order does not hold a sample counts as lost.
    """

    point: ClockPoint
    B: np.ndarray
    frequency: np.ndarray
    at_nominal: np.ndarray
    gradients: np.ndarray
    notes: Sequence[str] = ()

    @property
    def lost(self) -> float:
        """Share of the samples in which the point could not be followed to its end."""
        return float(np.isnan(self.frequency).mean())

    @property
    def residual(self) -> float:
        """Rms size of the gradient left at the nominal field, GHz/T: what an experiment set to the
        printed point would see."""
        return float(np.sqrt(np.nanmean(np.sum(self.gradients**2, axis=1))))

    def __repr__(self) -> str:
        kept = ~np.isnan(self.frequency)
        out = [f"Spread of {self.point.lower} -> {self.point.upper} over {len(self.frequency)} "
               f"samples, lost in {100 * self.lost:.3g} %"]
        if self.lost > 0.5:
            out.append(f"  followed in {kept.sum()} samples only: too few for a scatter of the "
                       "field and the frequency")
        else:
            out += [f"  from the {kept.sum()} samples in which it was followed:",
                    f"  field rms deviation {np.round(1e3 * self.B[kept].std(axis=0), 4)} mT about "
                    f"{np.round(1e3 * self.B[kept].mean(axis=0), 4)} mT",
                    f"  frequency {self.frequency[kept].mean():.6f} +- "
                    f"{1e3 * self.frequency[kept].std():.4g} MHz (rms)"]
        out.append(f"  at the nominal field, all samples: frequency +- "
                   f"{1e3 * np.nanstd(self.at_nominal):.4g} MHz, residual gradient "
                   f"{self.residual:.3g} GHz/T (rms)")
        return "\n".join([*out, *(f"  {note}" for note in self.notes)])


def _between(model, sample, t: float):
    """The model with the matrices (1 - t) H + t H' of two models."""
    out = copy(model)
    out.sides = [copy(side) for side in model.sides]
    for side, end in zip(out.sides, sample.sides):
        side.H0, side.H1, side.middle = ((1 - t) * a + t * b for a, b in (
            (side.H0, end.H0), (side.H1, end.H1), (side.middle, end.middle)))
        if side.H2 is not None or end.H2 is not None:
            a, b = (0.0 if h is None else h for h in (side.H2, end.H2))
            side.H2 = (1 - t) * a + t * b
    return out


def _follow(model, sample, axes, x, pair, radius):
    """(x, frequency) of the point x of ``model`` in ``sample``, None if it is lost.

    The matrices go from those of the model to those of the sample in steps, and Newton steps bring
    the point along. A step counts only if its Newton steps shrink fast, so that the point cannot
    jump to another one; else it is halved. The point is lost where the path ends (two points meet
    and vanish) or leaves ``radius``."""
    state, start = np.array([pair]).T, x
    t, dt = 0.0, 0.25
    while t < 1:
        goal = min(1.0, t + dt)
        now, y, last = _between(model, sample, goal), x, np.inf
        for _ in range(12):
            f, g, c, ok, mixed = now.evaluate(y[None] @ axes, *state)
            ok = ok & (mixed <= sample.tolerance)
            step = _newton(c, g, axes, 1e-4 * sample.tolerance)[0]
            length = np.linalg.norm(step)
            if not ok[0] or length > 0.3 * last or length <= 1e-8 * radius:
                break
            y, last = y - step, length
        if ok[0] and length <= 1e-8 * radius and np.linalg.norm(g) < sample.tolerance:
            if np.abs(y - start).max() > radius:
                return None
            x, t, dt = y, goal, 2 * dt
        else:
            dt /= 4
            if dt < 1e-4:
                return None
    return x, f[0]


def spread(point: ClockPoint, samples, radius: float | None = None,
           tolerance: float | None = None) -> Spread:
    """Follow ``point`` through ``samples``: targets like that of :func:`clock_points` with changed
    tensors, for example from :func:`draw_tensors`.

    The tensors of each sample are reached in small steps from the nominal ones and the point is
    followed on the way, so that it stays the same point and does not jump to a neighbour. The
    samples have to be in the basis of the target, as all objects from tensors are. The point counts
    as lost where it vanishes on the way or leaves ``radius`` tesla (default: half of |B|, at least
    30 mT) in a component. The scatter rests on the other samples alone and is narrower than the
    truth if many are lost; the residual gradient at the nominal field rests on all.
    The pair is followed by its state numbers, so a sample of an optical line has to be between
    the same crystal-field levels. ``tolerance`` is that of :func:`clock_points`, for
    the gradient of every sample; default: that of the search that found the point.
    """
    tolerance = point.model.tolerance if tolerance is None else tolerance
    samples = list(samples)
    if not samples:
        raise ValueError("samples is a list of targets with changed tensors")
    size = float(np.linalg.norm(point.B))
    radius = max(0.5 * size, 0.03) if radius is None else radius
    if not (np.isfinite(radius) and radius > 0):
        raise ValueError(f"radius is a field in tesla, a positive number, not {radius!r}")
    x0 = np.linalg.lstsq(point.axes.T, point.B, rcond=None)[0]
    pair = np.array([[point.lower], [point.upper]])
    n = len(samples)
    B, frequency = np.full((n, 3), np.nan), np.full(n, np.nan)
    at_nominal, gradients = np.full(n, np.nan), np.full((n, 3), np.nan)
    doubts = []
    for i, sample in enumerate(samples):
        model = _Model(sample, tolerance)
        model.pairs([(point.lower, point.upper)])                 # the sample has these states
        mine, other = (getattr(m.lines, "levels", None) for m in (point.model, model))
        if mine and other and mine != other:              # the same state numbers, other lines
            raise ValueError(f"sample {i} holds the lines between the crystal-field levels "
                             f"{other[0]} -> {other[1]}, the point those of {mine[0]} -> {mine[1]}")
        if any(np.shape(a.H1) != np.shape(b.H1)
               or np.linalg.norm(a.H1 - b.H1) > 0.5 * np.linalg.norm(a.H1)
               for a, b in zip(point.model.sides, model.sides)):
            raise ValueError(f"sample {i} is not a small change of the target of the point: its "
                             "field terms differ by more than half, or it is in another basis")
        f, g, _, ok, mixed = model.evaluate(point.B[None], *pair)
        if ok[0] and mixed[0] <= tolerance:
            at_nominal[i], gradients[i] = f[0], g[0]
        end = _follow(point.model, model, point.axes, x0, (point.lower, point.upper), radius)
        if end is not None:
            doubts.append(model.doubt(end[0] @ point.axes))
            if doubts[-1][0] < np.inf:
                B[i], frequency[i] = end[0] @ point.axes, end[1]
    if size == 0 and np.isnan(at_nominal).all():
        raise ValueError("this point is at zero field between levels that split there: time "
                         "reversal keeps it at zero field, and there is nothing to follow")
    notes = _doubts(doubts, "samples have uncertain levels at their point",
                    "samples have their point where second order fails and count as lost")
    return Spread(point, B, frequency, at_nominal, gradients, notes)


def draw_tensors(record, n: int, seed: int = 0, g_n: float | None = None,
                 like: SpinHamiltonian | None = None) -> list[SpinHamiltonian]:
    """``n`` SpinHamiltonians of a library record with every value drawn from a normal
    distribution of the printed error, each on its own.

    The log says which values have no error and stay fixed. The correlations of a fit are not in
    a paper's error column, so a spread from these samples is a guide, not a confidence interval.
    ``g_n`` as in :meth:`starkfield.library.Record.spin_hamiltonian`.
    ``like`` : the tensors in use, where they are not those the record prints but the other subsite
    (``h.image(record.axis("C2"))``) or another sign choice (one of ``h.equivalents()``, as from
    :func:`match_branching`), or both; every sample is then of that subsite and that sign choice,
    which :func:`spread` needs. For any other rotation, rotate the samples. A record without printed
    errors raises ``ValueError``: give your own list of changed tensors to :func:`spread` then.
    Where ``like`` is the image about C2, the errors of the direction of the axis C2 are not drawn:
    it is kept as printed, and the log names those values.
    """
    if not (np.ndim(n) == 0 and n == int(n) and n >= 1):
        raise ValueError(f"n is a number of samples, not {n!r}")
    nominal = record.spin_hamiltonian(g_n)                      # its warnings, said once
    used = []
    for part in (record.recipe[t] for t in ("g", "A", "Q", "M", "P", "octupole", "hexadecapole")
                 if t in record.recipe):
        names = ([part] if isinstance(part, str) else part if isinstance(part, list)
                 else [*part["principal"], *part.get("angles", ())])
        used += [name.lstrip("-") for name in names if name is not None]
    used = list(dict.fromkeys(used))
    errors = {name: record.values[name]["error"] for name in used}
    if not any(errors.values()):
        raise ValueError(f"the record {record.id} prints no errors, so nothing can be drawn from "
                         "it: give your own list of changed tensors")
    fixed = [name for name, error in errors.items() if not error]
    recipe = {key: value for key, value in record.recipe.items()
              if key not in ("warning", "leave_out")}                             # said once
    if "M" in recipe or not record.isotope:
        g_n = None
    elif g_n is None:
        g_n = (record.values[recipe["g_n"]]["value"] if "g_n" in recipe
               else hyperfine.isotope(record.isotope).g_n)
    axis = record.axis("C2") if like is not None and "C2" in recipe.get("axes", {}) else None
    if like is not None and _alike(nominal, like, axis)[0] > 1e-6:
        raise ValueError(f"like is not one of the tensors of {record.id}: neither what "
                         "spin_hamiltonian() gives, nor its image about C2, nor one of the "
                         "equivalents() of these" + ("" if "M" in recipe
                                                      else f" (all with g_n = {g_n})"))
    kept = f"; without an error and kept fixed: {', '.join(fixed)}" if fixed else ""
    if axis is not None and _alike(nominal, like, None)[0] > 1e-6:          # like is the image
        how = recipe["axes"]["C2"]
        turned = [name for name in how.get("polar", how.get("angles", ()))
                  if record.values[name]["error"]]
        if turned:
            kept += (f"; the errors of the axis C2 ({', '.join(turned)}) are not drawn: it is kept "
                     "fixed as printed")
    log.warning("%s: values drawn independently with the printed errors (%s); correlations are not "
                "known and not included%s", record.id, record.error_kind or "kind not stated", kept)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(int(n)):
        values = {name: dict(entry, value=entry["value"] + (errors.get(name) or 0.0)
                             * rng.standard_normal())
                  for name, entry in record.values.items()}
        one = replace(record, values=values, recipe=recipe).spin_hamiltonian(g_n)
        if like is not None:
            one = _alike(one, like, axis)[1]
        out.append(replace(one, signs_known=(like or nominal).signs_known))
    return out


def _alike(h: SpinHamiltonian, like: SpinHamiltonian, axis) -> tuple[float, SpinHamiltonian]:
    """(relative distance, tensors) of the subsite and sign choice of h that is closest to like."""
    def distance(other):
        pairs = [(getattr(other, t), getattr(like, t)) for t in ("g", "A", "Q", "g_n")]
        if any((a is None) != (b is None) for a, b in pairs):
            return np.inf
        return sum(np.linalg.norm(a - b) / (np.linalg.norm(b) or 1.0)
                   for a, b in pairs if a is not None)

    sites = [h] if axis is None else [h, h.image(axis)]
    if h.g is None and h.I >= 1:
        sites = [choice for site in sites for choice in _sign_choices(site)]
    return min(((distance(site), site) for site in sites), key=lambda pair: pair[0])
