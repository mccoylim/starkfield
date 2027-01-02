# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Resonance fields, field-swept EPR spectra and rotation patterns of a spin system.

For a field B n (B >= 0) the :class:`~starkfield.hyperfine.SpinSystem` is
H(B) = H0 + B D1 + B^2 K, D1 = sum_a n_a H1[a], K = sum_ab n_a n_b H2[a][b], in GHz and tesla. A
resonance at the microwave frequency nu is a root of f(B) = E_j(B) - E_i(B) - nu, i < j, with the
levels sorted by energy.

The search halves [0, b_max] and excludes a part only by an inequality that holds for any H0, D1,
K. Take the part [m - r, m + r], write spread(X) = largest minus smallest eigenvalue, C = spread(K)
and L = spread(D1) + 2 m C.

1. Weyl: E_j - E_i changes by at most spread(H(m + t) - H(m)) <= R = r L + r^2 C. So there is no
   root if |f(m)| > R + tolerance. This also holds through level crossings.
2. If the gaps of E_i and E_j to their neighbours at m exceed R, both levels stay isolated, and by
   second-order perturbation theory |f''| <= M = 2 C + (S^2/2)(1/g_i + 1/g_j), with S = L + 2 r C
   and g the smallest gap minus R. So there is no root if
   |f(m)| > |f'(m)| r + M r^2 / 2 + tolerance, and exactly one or none if |f'(m)| > M r (f is
   monotonic: a change of sign decides).
3. Otherwise the part is halved, until R <= tolerance or |f'(m)| r + M r^2 / 2 <= tolerance.
   It was not excluded, so |f(m)| <= 2 tolerance and |f| <= 3 tolerance on all of it.

R falls with r, so this ends. A root is never in an excluded part. So every root B* in [0, b_max]
lies in a part of kind 2 (monotonic), where it is the one root and is located, or in a run of parts
of kind 3, on which |f| <= 3 tolerance throughout and for which a field is returned. A double root,
and a miss by less than the tolerance, give a resonance with ``tangent=True`` (but at the ends 0
and b_max, where f is not flat, a root outside by less than the tolerance is returned at the end as
an ordinary line); a miss by more than 2 tolerance gives none; two roots between which |f| stays
below 3 tolerance may come as one or as two. Of two candidates of the same levels, one is dropped
only if (a) they are one root to rounding, or (b) it has no change of sign, the bounds keep |f| <=
3 tolerance from it to the other, and they prove that its own part holds no root.
Roots of one direction within 1e-9 T of each other are put at one field.
The tolerance is raised to ten times the rounding error of the eigenvalues where that is larger.

Transition probabilities are |<j| b1.D |i>|^2 with D_a = dH/dB_a (GHz/T)^2. A field sweep sees each
line with the area probability x population difference / |d(E_j - E_i)/dB|
(R. Aasa and T. Vanngard, J. Magn. Reson. 19, 308 (1975)). This needs d(E_j - E_i)/dB away from
zero; :func:`field_swept_spectrum` with method="fields" does without the search and without it.

>>> from starkfield.hyperfine import SpinSystem
>>> system = SpinSystem.from_tensors(g=2 * np.eye(3))
>>> [round(line.B, 6) for line in resonance_fields(system, 9.5, (0, 0, 1), 1.0)]
[0.339377]
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .constants import GHZ, K_B
from .hyperfine import SpinSystem
from .levels import finite_vector
from .magnetism import _half_sphere, _powder_axis, _thermal_weight

__all__ = ["Resonance", "RotationPattern", "resonance_fields", "rotation_pattern",
           "field_swept_spectrum"]

log = logging.getLogger(__name__)

_CHUNK = 4096                # intervals diagonalised in one call
_MOST = 200_000              # most intervals alive at once
_FLAT = 1e-3                 # GHz/T: a line flatter than this has no field-sweep intensity
_ELEMENTS = 500_000          # method="fields": matrix elements of H diagonalised at once
_PROFILE = 2 ** 22            # line shapes (fields x lines) held at once
_REACH = 4.0                 # widths: further out a gaussian is below 1e-19 of its height
_NARROW = 0.25               # share of the field points within reach below which this pays


@dataclass(frozen=True)
class Resonance:
    """One line: E_upper - E_lower = frequency at the field ``B`` (tesla).

    ``lower`` and ``upper`` number the levels by energy at B. At a degeneracy they are the first
    level of the set; ``states`` counts the states of the line, which all have the same slope.
    ``slope`` is d(E_upper - E_lower)/dB (GHz/T), ``probability`` is |<upper|b1.D|lower>|^2
    (GHz/T)^2 summed over those states, ``population`` the population difference of one lower and
    one upper state. ``tangent``: the frequency touches the resonance condition without a sign
    change that can be resolved.
    """

    B: float
    lower: int
    upper: int
    slope: float
    probability: float
    population: float
    states: tuple[int, int] = (1, 1)
    tangent: bool = False

    @property
    def intensity(self) -> float:
        """probability x population difference."""
        return self.probability * self.population

    @property
    def area(self) -> float:
        """Area of the line in a field sweep, intensity / |slope|; infinite for a flat line."""
        return self.intensity / abs(self.slope) if self.slope else np.inf


@dataclass(frozen=True, eq=False)
class RotationPattern:
    """Resonances for each of ``directions`` (n, 3); ``angles`` (rad) if an axis was given."""

    directions: np.ndarray
    angles: np.ndarray | None
    resonances: list


# ---------------------------------------------------------------- the search

class _Problem:
    """H(B) along several field directions, with the constants of the bounds."""

    def __init__(self, system, frequency, directions, b_max, tolerance):
        if not (np.isfinite(frequency) and frequency > 0):
            raise ValueError("frequency must be positive (GHz)")
        if not (np.isfinite(b_max) and b_max > 0):
            raise ValueError("b_max must be positive (tesla)")
        if not (np.isfinite(tolerance) and tolerance > 0):
            raise ValueError("tolerance must be positive (GHz)")
        self.nu, self.b_max, self.n = float(frequency), float(b_max), directions
        self.H0 = _dense(system.H0)
        self.H1 = np.array([_dense(h) for h in system.H1])
        self.H2 = None if system.H2 is None else np.asarray(system.H2)
        self.dim = len(self.H0)
        self.D1 = np.einsum("ka,aij->kij", directions, self.H1)
        self.K = None
        s2 = norm2 = np.zeros(len(directions))
        if self.H2 is not None:
            self.K = np.einsum("ka,kb,abij->kij", directions, directions, self.H2, optimize=True)
            k = np.linalg.eigvalsh(self.K)
            s2, norm2 = k[:, -1] - k[:, 0], np.abs(k).max(axis=1)
        d1 = np.linalg.eigvalsh(self.D1)
        self.s1, self.s2 = d1[:, -1] - d1[:, 0], s2
        scale = (np.linalg.norm(self.H0, 2) + b_max * np.abs(d1).max() + b_max**2 * norm2.max()
                 + self.nu)
        self.noise = 32 * np.finfo(float).eps * self.dim * scale           # rounding of eigenvalues
        self.ftol = max(tolerance, 10 * self.noise)

    def hamiltonian(self, k, B):
        h = self.H0 + B[:, None, None] * self.D1[k]
        return h if self.K is None else h + (B**2)[:, None, None] * self.K[k]

    def derivative(self, k, B):
        return self.D1[k] if self.K is None else self.D1[k] + 2 * B[:, None, None] * self.K[k]

    def values(self, k, i, j, B):
        """f of the level pairs (i, j) of directions k at the fields B (all 1-D)."""
        # many pairs end at the same field: one diagonalisation for all of them
        points, which = np.unique(np.stack([k, B], axis=1), axis=0, return_inverse=True)
        at, fields = points[:, 0].astype(int), points[:, 1]
        energies = np.zeros((len(points), self.dim))
        for part in _parts(len(points)):
            energies[part] = np.linalg.eigvalsh(self.hamiltonian(at[part], fields[part]))
        which = which.ravel()
        return energies[which, j] - energies[which, i] - self.nu

    def evaluate(self, k, i, j, B):
        """f and f' of the level pairs (i, j) of directions k at the fields B (all 1-D)."""
        f, slope = np.zeros(len(B)), np.zeros(len(B))
        for part in _parts(len(B)):
            energies, vectors = np.linalg.eigh(self.hamiltonian(k[part], B[part]))
            rows = np.arange(len(energies))
            d = self.derivative(k[part], B[part])
            u, v = vectors[rows, :, i[part]], vectors[rows, :, j[part]]
            f[part] = energies[rows, j[part]] - energies[rows, i[part]] - self.nu
            slope[part] = (np.einsum("ni,nij,nj->n", v.conj(), d, v)
                           - np.einsum("ni,nij,nj->n", u.conj(), d, u)).real
        return f, slope

    def bounds(self, k, m, r, I, J):
        """At the midpoints m of intervals of half width r, for the pairs (I, J): f, f', the bound
        R on the change of f, M on |f''| and whether both levels stay isolated (bound M valid)."""
        energies, vectors = np.linalg.eigh(self.hamiltonian(k, m))
        d = self.derivative(k, m)
        slopes = np.sum(vectors.conj() * (d @ vectors), axis=1).real
        steepness = self.s1[k] + 2 * m * self.s2[k]
        R = r * steepness + r**2 * self.s2[k] + self.noise
        gaps = np.diff(energies, axis=1)
        pad = np.full((len(m), 1), np.inf)
        nearest = np.minimum(np.hstack([pad, gaps]), np.hstack([gaps, pad]))
        room = nearest - R[:, None]
        smooth = (room[:, I] > self.noise) & (room[:, J] > self.noise)
        inverse = 1 / np.where(room > self.noise, room, np.inf)
        S = steepness + 2 * r * self.s2[k]
        M = 2 * self.s2[k][:, None] + (S**2 / 2)[:, None] * (inverse[:, I] + inverse[:, J])
        f = energies[:, J] - energies[:, I] - self.nu
        return f, slopes[:, J] - slopes[:, I], R, M, smooth, S

    def certified(self, k, i, j, a, b, level=None) -> bool:
        """Do the bounds prove, on all between a and b, that |f| <= level, or (no level) that f
        has no zero? The part is halved until they do, or cannot."""
        low, high = np.array([min(a, b)]), np.array([max(a, b)])
        for _ in range(60):
            m, r = (low + high) / 2, (high - low) / 2
            f, slope, R, M, smooth, _ = self.bounds(np.full(len(m), k), m, r, [i], [j])
            f, taylor = np.abs(f[:, 0]), np.abs(slope[:, 0]) * r + M[:, 0] * r**2 / 2
            change = np.where(smooth[:, 0], np.minimum(R, taylor + self.noise), R)
            done = f > change if level is None else f + change <= level
            if (f <= self.noise if level is None else f > level).any():
                return False
            low, m, high = low[~done], m[~done], high[~done]
            if not len(m) or len(m) > 500:
                return not len(m)
            low, high = np.concatenate([low, m]), np.concatenate([m, high])
        return False


def _dense(h):
    return h.toarray() if sparse.issparse(h) else np.asarray(h)


def _parts(n):
    return [slice(start, start + _CHUNK) for start in range(0, n, _CHUNK)]


def _search(p: _Problem):
    """Intervals that hold the roots: (monotonic ones, terminal ones), each a tuple of arrays
    (direction, pair, a, b) with |f(midpoint)| added for the terminal ones."""
    I, J = np.triu_indices(p.dim, 1)
    start = np.linspace(0.0, p.b_max, 17)
    k = np.repeat(np.arange(len(p.n)), 16)
    a, b = np.tile(start[:-1], len(p.n)), np.tile(start[1:], len(p.n))
    active = np.ones((len(k), len(I)), bool)
    mono, terminal = [], []
    while len(k):
        children = []
        for part in _parts(len(k)):
            kk, aa, bb = k[part], a[part], b[part]
            m, r = (aa + bb) / 2, (bb - aa) / 2
            f, slope, R, M, smooth, S = p.bounds(kk, m, r, I, J)
            alive = active[part] & (np.abs(f) <= R[:, None] + p.ftol)
            taylor = np.abs(slope) * r[:, None] + M * (r**2 / 2)[:, None]
            alive &= ~(smooth & (np.abs(f) > taylor + p.ftol))
            rising = alive & smooth & (np.abs(slope) > M * r[:, None] + 1e-9 * S[:, None])
            done = alive & ~rising & ((R <= p.ftol)[:, None]
                                      | (smooth & (taylor <= p.ftol)))
            split = alive & ~rising & ~done
            n, pair = np.nonzero(rising)
            mono.append((kk[n], pair, aa[n], bb[n]))
            n, pair = np.nonzero(done)
            terminal.append((kk[n], pair, aa[n], bb[n], np.abs(f[n, pair])))
            on = split.any(axis=1)
            children.append((np.tile(kk[on], 2), np.concatenate([aa[on], m[on]]),
                             np.concatenate([m[on], bb[on]]), np.tile(split[on], (2, 1))))
        k, a, b, active = (np.concatenate([c[x] for c in children]) for x in range(4))
        if len(k) > _MOST:
            raise ValueError("too many intervals: the resonance condition holds, or nearly, over a "
                             "range of fields. This happens for exactly degenerate levels with a "
                             "nearly flat line: remove the uncoupled spin that doubles them, or "
                             "give a larger tolerance")
    join = lambda rows: tuple(np.concatenate(column) for column in zip(*rows))
    return join(mono), join(terminal)


def _bracketed(p, k, i, j, a, b, fa):
    """Roots in [a, b], where f changes sign: Newton, with bisection when it does not help."""
    a, b, x = a.copy(), b.copy(), (a + b) / 2
    best = np.full(len(x), np.inf)
    todo = np.arange(len(x))
    for _ in range(200):
        if not len(todo):
            break
        f, slope = p.evaluate(k[todo], i[todo], j[todo], x[todo])
        left = np.sign(f) == np.sign(fa[todo])
        a[todo] = np.where(left, x[todo], a[todo])
        b[todo] = np.where(left, b[todo], x[todo])
        with np.errstate(divide="ignore", invalid="ignore"):
            newton = x[todo] - f / slope
        good = ((newton > a[todo]) & (newton < b[todo]) & (np.abs(f) < best[todo] / 2))
        best[todo] = np.abs(f)
        finished = ((np.abs(f) <= p.noise) | (b[todo] - a[todo] <= 1e-14 * p.b_max)
                    | (np.abs(f) <= 1e-14 * p.b_max * np.abs(slope)))       # Newton has converged
        x[todo] = np.where(finished, x[todo], np.where(good, newton, (a[todo] + b[todo]) / 2))
        todo = todo[~finished]
    return x


def _end_root(p, a, b, fa, fb):
    """(found, field) of a root at an end of [a, b]: f is zero to rounding, or within the
    tolerance at an end of the whole range."""
    at_a = np.abs(fa) <= np.where(a == 0, p.ftol, p.noise)
    at_b = np.abs(fb) <= np.where(b == p.b_max, p.ftol, p.noise)
    return at_a | at_b, np.where(at_a, a, b)


def _roots(p: _Problem):
    """Arrays (direction, i, j, B, |f|, tangent, loose, lo, hi) of the candidate roots. A root
    is ``loose`` if only the tolerance makes it one: no change of sign, and f(B) is not zero to
    rounding. [lo, hi] is what such a candidate stands for."""
    I, J = np.triu_indices(p.dim, 1)
    (k, pair, a, b), terminal = _search(p)
    i, j = I[pair], J[pair]
    fa, fb = np.split(p.values(*(np.tile(x, 2) for x in (k, i, j)), np.concatenate([a, b])), 2)
    sign = fa * fb < 0
    at_end, B = _end_root(p, a, b, fa, fb)
    B[sign] = _bracketed(p, k[sign], i[sign], j[sign], a[sign], b[sign], fa[sign])
    keep = sign | at_end
    B = B[keep]
    found = [(k[keep], i[keep], j[keep], B, np.zeros(keep.sum(), bool), sign[keep], B, B)]

    k, pair, a, b, size = terminal
    if len(k):
        order = np.lexsort((a, pair, k))
        k, pair, a, b, size = (x[order] for x in (k, pair, a, b, size))
        first = np.ones(len(k), bool)
        first[1:] = (k[1:] != k[:-1]) | (pair[1:] != pair[:-1]) | (a[1:] > b[:-1])
        starts = np.flatnonzero(first)
        stops = np.append(starts[1:], len(k))
        k, i, j, lo, hi = k[starts], I[pair[starts]], J[pair[starts]], a[starts], b[stops - 1]
        middle = np.array([(a + b)[s + np.argmin(size[s:e])] / 2 for s, e in zip(starts, stops)])
        for x, y in zip(lo, hi):
            if y - x > 0.05 * p.b_max:
                log.warning("the resonance condition holds within the tolerance from %.6g to "
                            "%.6g T; one field of this range is reported", x, y)
        (fa, da), (fb, db) = p.evaluate(k, i, j, lo), p.evaluate(k, i, j, hi)
        sign = fa * fb < 0
        at_end, end = _end_root(p, lo, hi, fa, fb)
        turn = ~sign & ~at_end & (da * db < 0)                  # an extremum inside: locate it
        B = np.where(at_end, end, middle)
        B[sign] = _bracketed(p, k[sign], i[sign], j[sign], lo[sign], hi[sign], fa[sign])
        B[turn] = _bracketed_slope(p, k[turn], i[turn], j[turn], lo[turn], hi[turn], da[turn])
        steep = np.where(end == lo, np.abs(da), np.abs(db)) > _FLAT
        found.append((k, i, j, B, ~sign & ~(at_end & steep), sign, lo, hi))
    k, i, j, B, tangent, sign, lo, hi = (np.concatenate(column) for column in zip(*found))
    size = np.abs(p.values(k, i, j, B))
    return k, i, j, B, size, tangent, ~sign & (size > p.noise), lo, hi


def _bracketed_slope(p, k, i, j, a, b, da):
    """Zeros of f' in [a, b] by bisection."""
    a, b = a.copy(), b.copy()
    for _ in range(50 if len(a) else 0):
        x = (a + b) / 2
        left = np.sign(p.evaluate(k, i, j, x)[1]) == np.sign(da)
        a, b = np.where(left, x, a), np.where(left, b, x)
    return (a + b) / 2


# ---------------------------------------------------------------- lines

def _degenerate(energies, level, tolerance):
    """The set of levels around ``level`` that agree with their neighbours within the tolerance."""
    low = high = level
    while low > 0 and energies[low] - energies[low - 1] <= tolerance:
        low -= 1
    while high < len(energies) - 1 and energies[high + 1] - energies[high] <= tolerance:
        high += 1
    return np.arange(low, high + 1)


def _slope_groups(vectors, derivative, tolerance):
    """Degenerate states in the basis that the field selects: [(slope, states)], equal slopes
    together, so that sums over a group do not depend on the basis."""
    if vectors.shape[1] == 1:
        state = vectors[:, 0]
        return [((state.conj() @ derivative @ state).real, vectors)]
    slopes, turn = np.linalg.eigh(vectors.conj().T @ derivative @ vectors)
    vectors = vectors @ turn
    cuts = np.flatnonzero(np.diff(slopes) > tolerance) + 1
    return [(s.mean(), v) for s, v in zip(np.split(slopes, cuts), np.split(vectors, cuts, axis=1))]


def _microwave(b1, n, across=None):
    """(directions, m, 3): rows b such that the probability is the mean of |<j|b.D|i>|^2 over them,
    for the field directions n (directions, 3). across: the directions that choose the pair of rows
    for "perpendicular" (default n)."""
    if isinstance(b1, str):
        if b1 == "parallel":
            return n[:, None]
        if b1 != "perpendicular":
            raise ValueError("b1 must be 'perpendicular', 'parallel' or a vector")
        u = np.cross(n, np.eye(3)[np.argmin(np.abs(n if across is None else across), axis=1)])
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        return np.stack([u, np.cross(n, u)], axis=1)
    if np.iscomplexobj(b1):
        raise ValueError("b1 must be real")
    b = finite_vector(b1, "b1")
    if not np.any(b):
        raise ValueError("b1 must not be zero")
    return np.broadcast_to(b / np.linalg.norm(b), (len(n), 1, 3))


def _one_field(k, B, loose, size):
    """B with the roots of a direction that lie within 1e-9 T of each other put at one field, the
    best of them: all lines there then come from one diagonalisation, so that at a level crossing
    no state is counted twice."""
    order = np.lexsort((B, k))
    new = np.ones(len(B), bool)
    new[1:] = (np.diff(k[order]) != 0) | (np.diff(B[order]) > 1e-9)
    group = np.zeros(len(B), int)
    group[order] = np.cumsum(new) - 1
    best = np.lexsort((size, loose, group))
    return B[best[np.diff(group[best], prepend=-1) > 0]][group]


def _one_root(p, direction, first, second, i, j, B) -> bool:
    """Are two candidates of the level difference (i, j) one root to rounding?"""
    return (B[first] == B[second]
            or p.certified(direction, i, j, B[first], B[second], 4 * p.noise))


def _reduce(p, direction, i, j, members, B, loose, lo, hi, best) -> list:
    """The candidates of one pair of levels (sorted by B), without repeats. A loose candidate
    next to another one, with |f| <= 3 ftol all the way, adds nothing if its own part provably
    has no root."""
    kept = [members[0]]
    for r in members[1:]:
        if _one_root(p, direction, kept[-1], r, i[r], j[r], B):
            kept[-1] = min(kept[-1], r, key=best)
        else:
            kept.append(r)
    for r in [r for r in kept if loose[r]]:
        at = kept.index(r)
        near = kept[max(at - 1, 0):at] + kept[at + 1:at + 2]
        if (any(p.certified(direction, i[r], j[r], B[n], B[r], 3 * p.ftol) for n in near)
                and p.certified(direction, i[r], j[r], lo[r], hi[r])):
            kept.remove(r)
    return kept


def _lines(p: _Problem, b1, T) -> list[list[Resonance]]:
    """The resonances of every direction."""
    if T is not None and not (np.isfinite(T) and T > 0):
        raise ValueError("T must be positive (K) or None")
    k, i, j, B, size, tangent, loose, lo, hi = _roots(p)
    dtol = 10 * p.noise                        # degenerate to rounding, not to the tolerance
    B = _one_field(k, B, loose, size)
    energies = np.zeros((len(k), p.dim))
    vectors = np.zeros((len(k), p.dim, p.dim), complex)
    for part in _parts(len(k)):
        energies[part], vectors[part] = np.linalg.eigh(p.hamiltonian(k[part], B[part]))
    drive = _microwave(b1, p.n)
    best = lambda r: (tangent[r], size[r])
    pairs = {}
    for r in np.argsort(B, kind="stable"):
        pairs.setdefault((k[r], i[r], j[r]), []).append(r)
    groups = {}                                     # the same lines: the same degenerate sets
    for (direction, low, high), members in pairs.items():
        for r in _reduce(p, direction, i, j, members, B, loose, lo, hi, best):
            key = (direction, _degenerate(energies[r], low, dtol)[0],
                   _degenerate(energies[r], high, dtol)[0])
            groups.setdefault(key, []).append(r)
    chosen = []
    for (direction, _, _), members in groups.items():
        members.sort(key=lambda r: B[r])
        kept = [members[0]]
        for r in members[1:]:                       # found from two pairs of a degenerate set
            if _one_root(p, direction, kept[-1], r, i[r], j[r], B):
                kept[-1] = min(kept[-1], r, key=best)
            else:
                kept.append(r)
        chosen += kept
    rows = np.array(chosen, int)
    out = [[] for _ in p.n]
    apart = _apart(energies[rows], i[rows], dtol) & _apart(energies[rows], j[rows], dtol)
    single = iter(_single(p, k[rows][apart], i[rows][apart], j[rows][apart], B[rows][apart],
                          tangent[rows][apart], (energies[rows][apart], vectors[rows][apart]),
                          drive, T))
    for r, alone in zip(chosen, apart):
        out[k[r]] += [next(single)] if alone else _at_root(
            p, k[r], i[r], j[r], B[r], bool(tangent[r]), (energies[r], vectors[r]), drive[k[r]], T,
            dtol)
    for lines in out:
        lines.sort(key=lambda line: (line.B, line.lower, line.upper))
    return out


def _apart(energies, level, tolerance):
    """Where the level of each row (energies (L, dim), ascending) is degenerate with no other."""
    gaps = np.diff(energies, axis=1) > tolerance
    ends = np.ones((len(energies), 1), bool)
    rows = np.arange(len(energies))
    return np.hstack([ends, gaps])[rows, level] & np.hstack([gaps, ends])[rows, level]


def _single(p, k, i, j, B, tangent, states, drive, T) -> list[Resonance]:
    """:func:`_at_root` for many lines at once, between levels that are not degenerate."""
    if not len(B):
        return []
    energies, vectors = states
    rows = np.arange(len(B))
    u, v = vectors[rows, :, i], vectors[rows, :, j]
    components = np.broadcast_to(p.H1, (len(B), *p.H1.shape))
    if p.H2 is not None:
        components = p.H1 + 2 * B[:, None, None, None] * np.einsum("lb,abij->laij", p.n[k], p.H2,
                                                                  optimize=True)
    images = (components @ u[:, None, :, None])[..., 0]                     # dH/dB_a |i>
    elements = np.einsum("lj,laj->la", v.conj(), images, optimize=True)
    probability = np.mean(np.abs(np.einsum("lma,la->lm", drive[k], elements)) ** 2, axis=1)
    along = p.n[k]
    own = (components @ v[:, None, :, None])[..., 0]
    slope = (np.einsum("la,lj,laj->l", along, v.conj(), own, optimize=True)
             - np.einsum("la,lj,laj->l", along, u.conj(), images, optimize=True)).real
    population = np.full(len(B), 1 / p.dim)
    if T is not None:
        weight = np.exp(-(energies - energies[:, :1]) * GHZ / (K_B * T))
        weight /= weight.sum(axis=1, keepdims=True)
        population = weight[rows, i] - weight[rows, j]
    columns = (B, i, j, slope, probability, population, tangent)
    return [Resonance(b, low, high, s, w, n, (1, 1), t)
            for b, low, high, s, w, n, t in zip(*(column.tolist() for column in columns))]


def _at_root(p, k, i, j, B, tangent, states, drive, T, dtol) -> list[Resonance]:
    n = p.n[k]
    energies, vectors = states
    low, high = _degenerate(energies, i, dtol), _degenerate(energies, j, dtol)
    components = p.H1
    if p.H2 is not None:
        components = p.H1 + 2 * B * np.einsum("b,abij->aij", n, p.H2)
    derivative = np.einsum("a,aij->ij", n, components)
    if T is None:
        population = 1 / p.dim
    else:
        weight = np.exp(-(energies - energies[0]) * GHZ / (K_B * T))
        weight /= weight.sum()
        population = weight[low].mean() - weight[high].mean()
    fields = np.tensordot(drive, components, 1)
    tolerance = 1e-7 * max(1.0, p.s1[k] + 2 * B * p.s2[k])
    lines = []
    for slope_low, u in _slope_groups(vectors[:, low], derivative, tolerance):
        for slope_high, v in _slope_groups(vectors[:, high], derivative, tolerance):
            elements = v.conj().T @ fields @ u
            probability = float(np.sum(np.abs(elements) ** 2) / len(fields))
            lines.append(Resonance(float(B), int(low[0]), int(high[0]),
                                   float(slope_high - slope_low), probability, float(population),
                                   (u.shape[1], v.shape[1]), tangent))
    return lines


def _unit(directions) -> np.ndarray:
    n = np.atleast_2d(np.asarray(directions, float))
    length = np.linalg.norm(n, axis=1)
    if n.ndim != 2 or n.shape[1] != 3 or not np.isfinite(n).all() or not (length > 0).all():
        raise ValueError("a direction is a non-zero vector of 3 numbers")
    return n / length[:, None]


def _many(system, frequency, directions, b_max, b1, T, tolerance) -> list[list[Resonance]]:
    """Resonances of many directions, a bounded number at a time."""
    out = []
    for start in range(0, len(directions), 128):
        p = _Problem(system, frequency, directions[start:start + 128], b_max, tolerance)
        out += _lines(p, b1, T)
    return out


# ---------------------------------------------------------------- what need not be calculated

def _is_symmetry(system, R, U, conjugated) -> bool:
    """Is U H(n B) U^+ = H(R n B) (with H* on the left if ``conjugated``) for all n and B?"""
    if np.abs(U.conj().T @ U - np.eye(len(U))).max() > 1e-10:
        return False

    def turns(matrices, expected):
        image = U @ (matrices.conj() if conjugated else matrices) @ U.conj().T
        return np.abs(image - expected).max() <= 1e-11 * np.abs(expected).max()

    H0 = _dense(system.H0)
    H1 = np.array([_dense(h) for h in system.H1])
    if not (turns(H0, H0) and turns(H1, np.tensordot(R.T, H1, 1))):
        return False
    if system.H2 is None:
        return True
    H2 = np.asarray(system.H2)
    return turns(H2, np.einsum("ca,db,cdij->abij", R, R, H2, optimize=True))


def _equivalent(system, n, weights):
    """(first, weights, counts): the number of one direction of every set of ``n`` that a symmetry of the
    system makes equal, with the sum of their weights and their number. ``system.symmetry``, if
    there is one, holds (R, U, conjugated) as in :func:`_is_symmetry`; every one is tested on the
    matrices before it is used. Such directions have the same resonance fields, slopes,
    populations and probabilities (b1 "perpendicular" or "parallel")."""
    label, images = np.arange(len(n)), []
    for R, U, conjugated in getattr(system, "symmetry", ()):
        turned = n @ R.T
        nearest = np.argmax(turned @ n.T, axis=1)
        same = np.linalg.norm(turned - n[nearest], axis=1) < 1e-9
        if (same & (nearest != label)).any() and _is_symmetry(system, R, U, conjugated):
            images.append(np.where(same, nearest, label))
    member = label.copy()
    while True:
        before = member.copy()
        for image in images:
            np.minimum.at(member, image, member.copy())
            member = np.minimum(member, member[image])
        if np.array_equal(member, before):
            break
    first, member, counts = np.unique(member, return_inverse=True, return_counts=True)
    return first, np.bincount(member.ravel(), weights), counts


def _line_slopes(system, changes, turns, n, B, i, j, drive, T):
    """First-order perturbation theory of the lines between the levels i and j at the fields B
    along the directions n (L, 3), with the microwave directions drive (L, m, 3).

    changes : (dH0, dH1, dH2 or None) for every parameter; turns : (dn, ddrive) for every parameter,
    the change of n and of drive with it (a powder grid turns with its axis). Returns the derivatives of the
    resonance field, of d(E_j - E_i)/dB, of the probability and of the population difference,
    each (L, parameters), and a mask of the lines whose two levels are apart from all others,
    without which the first order does not hold.
    """
    H1 = np.array([_dense(h) for h in system.H1])
    d, L = H1.shape[1], len(B)
    rows = np.arange(L)
    H2 = np.zeros((3, 3, d, d)) if system.H2 is None else np.asarray(system.H2)

    def along(h1, h2):
        """(d(H(B n) - H0)/dB_a for every a, (H(B n) - H0))."""
        half = np.einsum("la,abij->lbij", n, h2, optimize=True)
        linear = np.einsum("la,aij->lij", n, h1, optimize=True)
        square = np.einsum("lb,lbij->lij", n, half, optimize=True)
        components = h1 + 2 * B[:, None, None, None] * half
        return components, B[:, None, None] * linear + (B**2)[:, None, None] * square

    components, moved = along(H1, H2)
    E, V = np.linalg.eigh(_dense(system.H0) + moved)
    dagger = V.conj().swapaxes(1, 2)
    u, v = V[rows, :, i], V[rows, :, j]

    def column(h, state):
        """<m|h|state> for every m; h (L, d, d) or (L, k, d, d)."""
        if h.ndim == 3:
            return (dagger @ (h @ state[:, :, None]))[..., 0]
        return (dagger[:, None] @ (h @ state[:, None, :, None]))[..., 0]

    D = np.einsum("la,laij->lij", n, components, optimize=True)
    Di, Dj = column(D, u), column(D, v)
    diagonal = np.sum(V.conj() * (D @ V), axis=1).real
    slope = diagonal[rows, j] - diagonal[rows, i]
    F = np.einsum("lka,laij->lkij", drive, components, optimize=True)
    Ci, Cj = column(F, u), column(F, v)                                        # (L, m, d)
    element = Ci[rows, :, j]

    apart = np.ones(L, bool)
    inverse = []
    for level in (i, j):
        gap = E[rows, level][:, None] - E
        gap[rows, level] = np.inf
        apart &= np.abs(gap).min(axis=1) > 1e-4
        inverse.append(np.divide(1.0, gap, out=np.zeros_like(gap), where=gap != 0))
    if T is not None:
        beta = GHZ / (K_B * T)
        p = np.exp(-(E - E[:, :1]) * beta)
        p /= p.sum(axis=1, keepdims=True)

    out = [np.zeros((L, len(changes))) for _ in range(4)]
    for k, ((d0, d1, d2), (dn, ddrive)) in enumerate(zip(changes, turns)):
        d2 = np.zeros_like(H2) if d2 is None else d2
        dcomponents, dmoved = along(d1, d2)
        dH = d0 + dmoved + B[:, None, None] * np.einsum("la,laij->lij", dn, components, optimize=True)
        dcomponents = dcomponents + 2 * B[:, None, None, None] * np.einsum("lb,abij->laij", dn, H2,
                                                                         optimize=True)
        Ti, Tj = column(dH, u), column(dH, v)
        dB = -(Tj[rows, j] - Ti[rows, i]).real / np.where(slope == 0, np.inf, slope)
        Xi = (Ti + dB[:, None] * Di) * inverse[0]                  # <m|d i>
        Xj = (Tj + dB[:, None] * Dj) * inverse[1]
        # the change of dH/dB_a: with the parameter, and with the field of the resonance
        dcomponents = dcomponents + 2 * dB[:, None, None, None] * np.einsum("la,abij->lbij", n, H2,
                                                                          optimize=True)
        dD = (np.einsum("la,laij->lij", n, dcomponents, optimize=True)
              + np.einsum("la,laij->lij", dn, components, optimize=True))
        ds = (2 * np.sum(Xj.conj() * Dj - Xi.conj() * Di, axis=1).real
              + np.einsum("li,lij,lj->l", v.conj(), dD, v, optimize=True).real
              - np.einsum("li,lij,lj->l", u.conj(), dD, u, optimize=True).real)
        dF = (np.einsum("lka,laij->lkij", drive, dcomponents, optimize=True)
              + np.einsum("lka,laij->lkij", ddrive, components, optimize=True))
        delement = (np.einsum("lm,lkm->lk", Xj.conj(), Ci) + np.einsum("lkm,lm->lk", Cj.conj(), Xi)
                    + np.einsum("li,lkij,lj->lk", v.conj(), dF, u, optimize=True))
        out[0][:, k], out[1][:, k] = dB, ds
        out[2][:, k] = 2 * np.mean((element.conj() * delement).real, axis=1)
        if T is None:
            continue
        dE = np.sum(V.conj() * (dH @ V), axis=1).real + dB[:, None] * diagonal
        dp = -beta * p * (dE - np.sum(p * dE, axis=1, keepdims=True))
        out[3][:, k] = dp[rows, i] - dp[rows, j]
    return (*out, apart)


# ---------------------------------------------------------------- the lines of a field sweep

def _table(lines, weights, counts) -> dict:
    """The lines of all directions as arrays; d is the number of the direction."""
    rows = [(d, r.B, r.lower, r.upper, r.slope, r.probability, r.population, weights[d],
             counts[d], r.states != (1, 1) or r.tangent)
            for d, found in enumerate(lines) for r in found]
    names = ("d", "B", "i", "j", "slope", "probability", "population", "weight", "count", "odd")
    kinds = (int, float, int, int, float, float, float, float, int, bool)
    columns = list(zip(*rows)) if rows else [()] * len(names)
    return {name: np.array(column, kind)
            for name, kind, column in zip(names, kinds, columns)}


def _shape(x, w, shape, eta):
    """:func:`~starkfield.optical.lineshape` with a width ``w`` for every column of x."""
    if shape != "lorentzian":
        sigma = w / np.sqrt(8 * np.log(2))
        gauss = np.exp(-(x / (sigma * np.sqrt(2))) ** 2) / (sigma * np.sqrt(2 * np.pi))
        if shape == "gaussian":
            return gauss
    lorentz = w / 2 / np.pi / (x**2 + (w / 2) ** 2)
    return lorentz if shape == "lorentzian" else eta * lorentz + (1 - eta) * gauss


def _at_fields(p: _Problem, drive, k, B, width, shape, eta, T) -> np.ndarray:
    """method="fields" for the directions k of p at the fields B (both (L,)): the sum over all pairs
    of levels of probability x population difference x line shape."""
    energies, vectors = np.linalg.eigh(p.hamiltonian(k, B))
    if p.H2 is None or not p.H2.any():
        fields = np.einsum("lma,aij->lmij", drive[k], p.H1, optimize=True)
    else:
        components = p.H1 + 2 * B[:, None, None, None] * np.einsum("lb,abij->laij", p.n[k], p.H2,
                                                                  optimize=True)
        fields = np.einsum("lma,laij->lmij", drive[k], components, optimize=True)
    elements = vectors.conj().swapaxes(1, 2)[:, None] @ fields @ vectors[:, None]
    I, J = np.triu_indices(p.dim, 1)
    probability = np.mean(np.abs(elements[:, :, J, I]) ** 2, axis=1)                  # (L, pairs)
    population = 1 / p.dim
    if T is not None:
        weight = np.exp(-(energies - energies[:, :1]) * GHZ / (K_B * T))
        weight /= weight.sum(axis=1, keepdims=True)
        population = weight[:, I] - weight[:, J]
    gap = energies[:, J] - energies[:, I]
    # two states of one degenerate level are no transition
    line = probability * population * (gap > 10 * p.noise)
    return np.sum(line * _shape(p.nu - gap, width, shape, eta), axis=1)


class _Sweep:
    """The lines of one field sweep, found once: its spectrum at any width, and the derivative of
    the spectrum with respect to parameters of the spin system. The arguments are those of
    :func:`field_swept_spectrum`. With method="fields" no lines are searched and there is no
    derivative with respect to parameters.

    Of the directions of a powder that a symmetry of the system makes equal, one is calculated
    (:func:`_equivalent`).
    """

    def __init__(self, system, frequency, fields, direction=(0.0, 0.0, 1.0), *, width_mT=None,
                 width_GHz=None, shape="gaussian", eta=0.5, derivative=False, b1="perpendicular",
                 T=None, powder=None, tolerance=1e-6, method="lines"):
        fields = np.asarray(fields, float)
        if fields.ndim != 1 or not len(fields) or not np.isfinite(fields).all() or fields.min() < 0:
            raise ValueError("fields must be a list of fields >= 0 (tesla)")
        if (width_mT is None) == (width_GHz is None):
            raise ValueError("give exactly one of width_mT and width_GHz")
        if method not in ("lines", "fields"):
            raise ValueError(f"method must be 'lines' or 'fields', not {method!r}")
        if method == "fields" and width_GHz is None:
            raise ValueError('method="fields" puts the line shape on the frequency of every '
                             "transition: give width_GHz, not width_mT")
        width = width_mT if width_GHz is None else width_GHz
        if not (np.isfinite(width) and width > 0):
            raise ValueError("the width must be positive")
        if shape not in ("gaussian", "lorentzian", "pseudo-voigt"):
            raise ValueError("shape must be 'gaussian', 'lorentzian' or 'pseudo-voigt'")
        if powder is None:
            n, weights = _unit(direction), np.ones(1)
            if len(n) != 1:
                raise ValueError("one direction; for a powder give powder=, for others one call "
                                 "each")
        else:
            if not isinstance(b1, str):
                raise ValueError("in a powder b1 is 'perpendicular' or 'parallel'")
        species = [(system, 1.0)] if hasattr(system, "H0") else list(system)
        top = fields.max()
        b_max = top + 5e-3 * width if width_GHz is None else 1.25 * top
        if not b_max > 0:
            if method != "fields":
                raise ValueError("need a field above zero")
            b_max = 1.0     # all fields are zero and nothing is searched: only a scale of rounding
        if T is not None and not (np.isfinite(T) and T > 0):
            raise ValueError("T must be positive (K) or None")
        if powder is not None:
            n, weights = _powder_grid(species[0][0], powder, b_max, T)
        self.fields, self.width, self.in_GHz = fields, width, width_GHz is not None
        self.order = np.argsort(fields, kind="stable")
        self.sorted = fields[self.order]
        self.shape, self.eta, self.derivative = shape, eta, derivative
        self.frequency, self.b_max, self.b1 = frequency, b_max, b1
        self.T, self.tolerance = T, tolerance
        self.powder, self.grid = powder, n
        self.method = method

        self.parts = []
        for one, abundance in species:
            some = (np.arange(len(n)), weights, np.ones(len(n), int)) if powder is None else \
                _equivalent(one, n, weights)
            table = None
            if method == "lines":
                lines = _many(one, frequency, n[some[0]], b_max, b1, T, tolerance)
                table = _table(lines, *some[1:])
            self.parts.append((one, abundance, some, table))
        flat = sum(int(t["count"][(np.abs(t["slope"]) < _FLAT) & (t["probability"] > 1e-12)].sum())
                   for *_, t in self.parts if t is not None)
        if flat:
            log.warning('%d lines flatter than %g GHz/T are left out of the spectrum; '
                        'field_swept_spectrum(..., method="fields") keeps them (a fit keeps the '
                        "line method)", flat, _FLAT)
        twice = sum(self._merged(t) for *_, t in self.parts if t is not None)
        if twice and powder is None:
            log.warning("%d transitions turn back within the width of their line: each resonates "
                        "twice there, and the two lines together are too strong; "
                        'method="fields" is right there', twice)

    def _merged(self, table: dict) -> int:
        """How many transitions have two resonances with slopes of opposite sign closer than the
        mean of their widths in the field: a turning point just beyond the frequency."""
        if not self.in_GHz:
            return 0
        rows = np.flatnonzero((np.abs(table["slope"]) >= _FLAT) & (table["probability"] > 1e-12))
        rows = rows[np.lexsort([table[name][rows] for name in ("B", "j", "i", "d")])]
        a, b = rows[:-1], rows[1:]
        same = np.all([table[name][a] == table[name][b] for name in ("d", "i", "j")], axis=0)
        slope = table["slope"]
        width = self.width * (1 / np.abs(slope[a]) + 1 / np.abs(slope[b])) / 2
        return int(np.sum(same & (slope[a] * slope[b] < 0)
                          & (table["B"][b] - table["B"][a] < width)))

    def _widths(self, B, slope, width) -> np.ndarray:
        """The width of every line in the field (tesla)."""
        return width / slope if self.in_GHz else np.full(len(B), 1e-3 * width)

    def _profile(self, x, w) -> np.ndarray:
        """The profile of unit area at x from the line, or its derivative with the field."""
        if not self.derivative:
            return _shape(x, w, self.shape, self.eta)
        h = 1e-5 * w
        return (_shape(x + h, w, self.shape, self.eta)
                - _shape(x - h, w, self.shape, self.eta)) / (2 * h)

    def _profiles(self, B, slope, width) -> np.ndarray:
        """(fields, lines): :meth:`_profile` of every line."""
        return self._profile(self.fields[:, None] - B, self._widths(B, slope, width))

    def _add(self, B, slope, width, weight) -> np.ndarray:
        """``_profiles(B, slope, width) @ weight``. Where gaussian lines are narrow, each one is
        calculated only within ``_REACH`` widths of it; what is left out is below rounding."""
        if self.shape == "gaussian":
            w = self._widths(B, slope, width)
            first = np.searchsorted(self.sorted, B - _REACH * w)
            count = np.searchsorted(self.sorted, B + _REACH * w, side="right") - first
            if count.sum() < _NARROW * len(B) * len(self.fields):
                line = np.repeat(np.arange(len(B)), count)
                at = np.arange(len(line)) - np.repeat(np.cumsum(count) - count - first, count)
                values = self._profile(self.sorted[at] - B[line], w[line])
                return np.bincount(self.order[at], values * weight[line], len(self.fields))
        return self._profiles(B, slope, width) @ weight

    def _blocks(self, n: int) -> list[slice]:
        """The n lines in parts, so that the memory does not grow with fields times lines."""
        size = max(1, min(_CHUNK, _PROFILE // len(self.fields)))
        return [slice(start, start + size) for start in range(0, n, size)]

    def _sum(self, table: dict, width) -> np.ndarray:
        keep = np.flatnonzero(np.abs(table["slope"]) >= _FLAT)
        out = np.zeros(len(self.fields))
        for part in self._blocks(len(keep)):
            rows = keep[part]
            slope = np.abs(table["slope"][rows])
            area = table["probability"][rows] * table["population"][rows] / slope
            out += self._add(table["B"][rows], slope, width, table["weight"][rows] * area)
        return out

    def spectrum(self, width: float | None = None) -> np.ndarray:
        """The spectrum, by default with the width the lines were searched for."""
        width = self.width if width is None else width
        return sum((abundance * (self._sum(table, width) if self.method == "lines"
                                 else self._direct(system, self.grid[first], weights, width))
                    for system, abundance, (first, weights, _), table in self.parts),
                   np.zeros(len(self.fields)))

    def _direct(self, system, n, weights, width) -> np.ndarray:
        """The sum of method="fields" over the directions n, or its derivative with the field by a
        central difference."""
        fields = self.fields
        out = np.zeros(len(fields))
        size = max(1, _ELEMENTS // system.H0.shape[0] ** 2)       # matrices diagonalised at once
        several = min(128, size)                                  # directions held at once
        for first in range(0, len(n), several):
            p = _Problem(system, self.frequency, n[first:first + several], self.b_max,
                         self.tolerance)
            drive = _microwave(self.b1, p.n)
            total = len(p.n) * len(fields)
            for start in range(0, total, size):
                k, f = np.divmod(np.arange(start, min(start + size, total)), len(fields))
                B = fields[f]
                at = lambda B: _at_fields(p, drive, k, B, width, self.shape, self.eta, self.T)
                if self.derivative:
                    # no transition moves by more than 1e-4 of the width in one step
                    h = 1e-4 * width / np.maximum(p.s1[k] + 2 * B * p.s2[k], 1.0)
                    values = (at(B + h) - at(B - h)) / (2 * h)
                else:
                    if self.T is None:
                        # levels that meet at B = 0 absorb there as in the limit B -> 0
                        B = np.where(B == 0, 1e-6 * width / np.maximum(p.s1[k], 1.0), B)
                    values = at(B)
                out += np.bincount(f, weights[first + k] * values, len(fields))
        return out

    def slopes(self, changes, steps) -> np.ndarray:
        """d spectrum/dp, shape (fields, parameters). changes : (dH0, dH1, dH2 or None) of the
        spin system for every parameter.

        From first-order perturbation theory on the lines found, :func:`_line_slopes`. A
        direction with a line for which that does not hold (two resonances about to meet, a level
        not apart from the others, a slope near the limit of the flat lines) is instead searched
        again at parameters moved by +- ``steps``.

        """
        out = np.zeros((len(self.fields), len(changes)))
        grids = [self._grids(change, step) for change, step in zip(changes, steps)]
        for system, abundance, (first, weights, counts), table in self.parts:
            n = self.grid[first]
            turns = [((up[first] - down[first]) / (2 * step),
                      (_microwave(self.b1, up[first], n) - _microwave(self.b1, down[first], n))
                      / (2 * step)) for (up, down), step in zip(grids, steps)]
            drive = _microwave(self.b1, n)
            slope = np.abs(table["slope"])
            seen = table["probability"] > 1e-12
            bad = seen & (table["odd"] | (slope < 10 * _FLAT))
            keep = np.flatnonzero((slope >= _FLAT) & ~bad)
            found = []
            for start in range(0, len(keep), 512):
                rows = keep[start:start + 512]
                of = table["d"][rows]
                found.append(_line_slopes(
                    system, changes, [(dn[of], dd[of]) for dn, dd in turns], n[of], table["B"][rows],
                    table["i"][rows], table["j"][rows], drive[of], self.T))
            if found:
                dB, ds, dP, dp, apart = (np.concatenate(column) for column in zip(*found))
                bad[keep[~apart]] = seen[keep[~apart]]
            again = np.zeros(len(n), bool)
            again[table["d"][bad]] = True
            if found:
                good = ~again[table["d"][keep]] & apart
                rows = keep[good]
                dB, ds, dP, dp = (x[good] for x in (dB, ds, dP, dp))
                ds = ds * np.sign(table["slope"][rows])[:, None]          # of the absolute value
                B, s = table["B"][rows], slope[rows]
                P, p = table["probability"][rows], table["population"][rows]
                w = self.width / s if self.in_GHz else 1e-3 * self.width
                for k in range(len(changes) if len(rows) else 0):
                    # central differences of every line along its first-order change, with a
                    # step that moves it by 1e-4 of its width or changes its slope by 1e-4
                    rate = np.maximum(np.abs(dB[:, k]) / w, np.abs(ds[:, k]) / s)
                    e = 1e-4 / np.maximum(rate, 1e-4)
                    for sign in (1, -1):
                        at, steep = B + sign * e * dB[:, k], s + sign * e * ds[:, k]
                        area = (P + sign * e * dP[:, k]) * (p + sign * e * dp[:, k]) / steep
                        weight = sign * abundance * table["weight"][rows] * area / (2 * e)
                        for part in self._blocks(len(rows)):
                            out[:, k] += self._add(at[part], steep[part], self.width,
                                                   weight[part])
            if again.any():
                out += abundance * self._searched(
                    system, changes, steps, [(up[first][again], down[first][again])
                                             for up, down in grids], weights[again], counts[again])
        return out

    def _moved(self, system, change, h) -> SpinSystem:
        """``system`` with its matrices moved by h times ``change``."""
        d0, d1, d2 = change
        H2 = system.H2 if d2 is None else np.asarray(system.H2) + h * d2
        H1 = np.array([_dense(one) for one in system.H1])
        return SpinSystem(_dense(system.H0) + h * d0, H1 + h * d1, H2)

    def _grids(self, change, step):
        """The directions at parameters moved by +-step: the grid of a powder turns with the
        axis of the susceptibility, where the site does not fix that axis. If it jumps on one
        side instead (the sign of the axis, another principal axis, half or whole sphere), the
        turn of the other side counts for both: a difference across the jump would divide the
        error of the grid by the step. If it jumps on both, the grid is held."""
        if self.powder is None:
            return self.grid, self.grid
        sides = [_powder_grid(self._moved(self.parts[0][0], change, h), self.powder, self.b_max,
                              self.T)[0] for h in (step, -step)]
        jumps = [len(one) != len(self.grid) or np.abs(one - self.grid).max() > 1e-3
                 for one in sides]
        if any(jumps):
            smooth = self.grid if all(jumps) else sides[jumps.index(False)]
            back = 2 * self.grid - smooth
            back /= np.linalg.norm(back, axis=1, keepdims=True)
            sides = [back if jump else one for jump, one in zip(jumps, sides)]
        return sides

    def _searched(self, system, changes, steps, directions, weights, counts) -> np.ndarray:
        """Central differences of the spectrum of some directions, searched anew; directions: those
        of every parameter moved up and down."""
        out = np.zeros((len(self.fields), len(changes)))
        for k, (change, step, moved) in enumerate(zip(changes, steps, directions)):
            for h, n in zip((step, -step), moved):
                lines = _many(self._moved(system, change, h), self.frequency, n, self.b_max,
                              self.b1, self.T, self.tolerance)
                out[:, k] += self._sum(_table(lines, weights, counts), self.width) / (2 * h)
        return out


def _powder_grid(system, n: int, b_max: float, T: float | None):
    """Directions and weights of a powder average: n Gauss points in cos(theta) times 2 n steps
    in phi on half a sphere, about the principal axis of the zero-field susceptibility (at T, 4 K
    without one) that stands apart from the other two. Both halves where H(-B) has other levels
    than H(B)."""
    dense = [h.toarray() if sparse.issparse(h) else np.asarray(h) for h in (system.H0, *system.H1)]
    H0, H1 = dense[0], np.array(dense[1:])
    e, v = np.linalg.eigh(H0)
    d = v.conj().T @ H1 @ v
    x = (e - e[0]) * GHZ / (K_B * (4.0 if T is None else T))
    p = np.exp(-x) / np.exp(-x).sum()
    weight = np.maximum.outer(p, p) * _thermal_weight(np.abs(np.subtract.outer(x, x)), 1.0)
    mean = np.einsum("ann,n->a", d, p).real
    chi = np.einsum("nm,anm,bnm->ab", weight, d, d.conj()).real - np.outer(mean, mean)
    directions, weights = _half_sphere(_powder_axis(chi), n, 2 * n)
    # two general directions at the largest field
    for along in ((0.36, 0.48, 0.8), (0.8, -0.36, 0.48)):
        linear = b_max * np.tensordot(along, H1, 1)
        square = 0 if system.H2 is None else b_max**2 * np.einsum("a,b,abij->ij", along, along,
                                                                  system.H2)
        up, down = (np.linalg.eigvalsh(H0 + sign * linear + square) for sign in (1, -1))
        if np.abs(up - down).max() > 1e-9 * np.abs(up).max():
            return np.vstack([directions, -directions]), np.tile(weights / 2, 2)
    return directions, weights


def _tell_fields(system, found) -> None:
    """Say once per call if second order, behind a spin system of an ion, is doubtful at the lines:
    ``found`` are (direction, its largest field) pairs. Matrices of one's own have nothing to say."""
    if system._near is None:
        return
    fields = [B * n for n, B in found]
    system._check(fields, (system._energies(b) for b in fields))


# ---------------------------------------------------------------- public functions

def resonance_fields(system, frequency: float, direction, b_max: float, *, b1="perpendicular",
                     T: float | None = None, tolerance: float = 1e-6) -> list[Resonance]:
    """All fields 0 <= B <= b_max (tesla) along ``direction`` where two levels differ by
    ``frequency`` (GHz), sorted by B. Forbidden lines are included, with probability near 0.

    Parameters
    ----------
    system : :class:`~starkfield.hyperfine.SpinSystem`.
    direction : field direction; for the other sign of the field pass -direction.
    b1 : microwave field: "perpendicular" (average over the directions normal to the static
        field), "parallel", or a vector in the laboratory frame.
    T : temperature (K) of the Boltzmann populations. None gives every line the population
        difference 1/dim, its high-temperature form without the constant h nu / k T.
    tolerance : frequency resolution in GHz: a double root, or a miss by less than it, is
        returned with ``tangent=True`` (the module docstring states this exactly and proves that
        no root is missed). Levels count as degenerate only if they agree to rounding.
        A root outside [0, b_max] by less than the tolerance in frequency is returned at that
        end, as an ordinary line.

    The second-order bound needs separate levels. With exactly degenerate ones (a spin that is
    not coupled, for example) a nearly flat line, below about 0.001 to 0.003 GHz/T where dH/dB
    spreads over 100 GHz/T, can take many seconds or raise ``ValueError``. Then leave out the
    uncoupled spin (positions, slopes and intensities are the same, only ``states`` differs), or
    give a larger ``tolerance`` (1e-3 GHz is enough in the case above).
    """
    n = _unit(direction)
    if len(n) != 1:
        raise ValueError("one direction; see rotation_pattern for several")
    lines = _many(system, frequency, n, b_max, b1, T, tolerance)[0]
    if lines:
        _tell_fields(system, [(n[0], lines[-1].B)])
    return lines


def rotation_pattern(system, frequency: float, directions, b_max: float, *, angles=None,
                     start=None, b1="perpendicular", T: float | None = None,
                     tolerance: float = 1e-6) -> RotationPattern:
    """:func:`resonance_fields` against the field direction.

    ``directions`` is a list (n, 3) of directions, or, with ``angles`` (rad), one rotation axis:
    the field is then turned about it, starting (angle 0) from the part of ``start`` normal to
    the axis (by default the laboratory axis least parallel to it).
    """
    if angles is None:
        n = _unit(directions)
    else:
        axis = _unit(directions)
        if len(axis) != 1:
            raise ValueError("with angles, directions is one rotation axis")
        axis = axis[0]
        start = np.eye(3)[np.argmin(np.abs(axis))] if start is None else finite_vector(start,
                                                                                    "start")
        u = start - (start @ axis) * axis
        if np.linalg.norm(u) < 1e-9 * np.linalg.norm(start):
            raise ValueError("start must not be parallel to the axis")
        u /= np.linalg.norm(u)
        angles = np.atleast_1d(np.asarray(angles, float))
        n = np.outer(np.cos(angles), u) + np.outer(np.sin(angles), np.cross(axis, u))
    out = _many(system, frequency, n, b_max, b1, T, tolerance)
    _tell_fields(system, [(one, lines[-1].B) for one, lines in zip(n, out) if lines])
    return RotationPattern(n, angles, out)


def field_swept_spectrum(system, frequency: float, fields, direction=(0.0, 0.0, 1.0), *,
                         width_mT: float | None = None, width_GHz: float | None = None,
                         shape: str = "gaussian", eta: float = 0.5, derivative: bool = False,
                         b1="perpendicular", T: float | None = None, powder: int | None = None,
                         tolerance: float = 1e-6, method: str = "lines") -> np.ndarray:
    """Absorption (or its derivative) at ``fields`` (tesla, >= 0) and ``frequency`` (GHz).

    A line has the area probability x population / |slope| (integrated over B in tesla) and the
    full width ``width_mT``, or ``width_GHz``/|slope| if the width is given in frequency; give
    exactly one. shape: "gaussian", "lorentzian" or "pseudo-voigt" (``eta`` Lorentzian).

    system : a :class:`~starkfield.hyperfine.SpinSystem`, or a list of (system, weight), for
        example isotopes with their abundances (``hyperfine_levels(...).system``).
    powder : average over all directions with this number of Gauss points in cos(theta) and twice
        as many steps in phi, 2 powder^2 directions, as many as ``sphere_quadrature(powder)``
        (``direction`` is then not used). They cover half a sphere, H(-B) having the levels of
        H(B) (else both halves, twice as many), about the axis of the susceptibility that stands
        apart from the other two, so that the fields of a strongly anisotropic ion that change
        fastest lie where the points are dense. The lines of neighbouring directions must
        overlap: for a resonance field that runs over a range W, take powder of 3 W / width or
        more (for an axial spin 1/2 with W / width = 21 the largest error is 22 % with 20, 2 %
        with 40 and below 0.001 % with 80). Compare two values. A direction takes about 0.7 ms
        for 8 states and 6 to 8 ms for 16 (one core of a server processor).
    Resonances are searched up to the largest field plus 5 widths (``width_mT``) or a quarter
    more (``width_GHz``). Lines flatter than 1e-3 GHz/T (turning points) have no finite area in
    this approximation; they are left out, with a warning. Just beyond a turning point the two
    lines of one transition are together too strong, up to many times with ``width_GHz``; a
    warning says so for one direction, not for a powder.

    method : "lines" (above) searches the resonance fields and draws a line at each with a constant
        slope. "fields" diagonalises at every field of ``fields`` and sums, over all pairs of
        levels, probability x population difference x line shape(``frequency`` - E_j + E_i), of
        full width ``width_GHz``, which it needs. It has the same units and is right where "lines"
        loses or overestimates intensity, at clock transitions: flat lines, a turning point that misses the frequency by less
        than the width, and the slope that changes across the width. No resonance is searched
        (``tolerance`` is not used). ``derivative`` is then a central difference in which no
        transition moves by more than 1e-4 of the width. The powder grid is the same. Where the
        slopes and matrix elements are constant across the width the two methods are equal (a
        spin 1/2, to rounding); with ``T`` they differ by up to about a third of the width divided
        by the frequency (0.3 to 4 K) because "fields" takes the population at every field. For 167Er:Y2SiO5 (site 1, B along b,
        40 to 120 mT, 9.5 GHz) the largest difference is 0.025 % of the largest value at a width of
        40 MHz and 0.006 % at 10 MHz. For 16 states, 1000 fields and powder=20 (800 directions)
        "fields" takes 24 to 54 s on one core of a server processor, about three times "lines",
        and twice as long for the derivative; it needs below 200 MB.

    The other arguments are those of :func:`resonance_fields`.
    """
    sweep = _Sweep(system, frequency, fields, direction, width_mT=width_mT, width_GHz=width_GHz,
                   shape=shape, eta=eta, derivative=derivative, b1=b1, T=T, powder=powder,
                   tolerance=tolerance, method=method)
    for one, _, (first, _, _), table in sweep.parts:
        top = np.full(len(first), np.max(fields))
        if table is not None:                       # lines: up to the last one inside the sweep
            last = np.zeros(len(first))
            np.maximum.at(last, table["d"], table["B"])
            top = np.minimum(top, last)
        _tell_fields(one, [(n, B) for n, B in zip(sweep.grid[first], top) if B > 0])
    return sweep.spectrum()
