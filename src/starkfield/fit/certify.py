# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
r"""Certified global minimum of a level fit, by branch and bound.

This implements the section "A certificate for level fits" of the manual; "Step n" below refers to it.
The model is H(x) = H0 + sum_i x_i H_i, given as Hermitian blocks, and the misfit is

    chi2(x) = sum_j w_j (lambda_{k_j}(x) - c - E_j)^2 ,

with a free, fixed or ground-referenced shift c and a *given* assignment j -> k_j of observed to
calculated levels. :func:`certify` returns a :class:`Certificate` with the best x, and a lower bound on
chi2 that holds in the whole region searched.

>>> import numpy as np
>>> h0, h1 = np.zeros((2, 2)), np.array([[[0.0, 1.0], [1.0, 0.0]]])       # levels -|x|, +|x|
>>> problem = LevelProblem([(h0, h1)], [0.0, 10.0])
>>> cert = certify(problem)                       # no box needed: the levels bound x
>>> cert.finished, cert.covers_all, abs(round(float(cert.x[0]), 3))
(True, True, 5.0)
"""
from __future__ import annotations

import itertools
import logging
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

__all__ = ["Block", "LevelProblem", "Certificate", "Region", "certify"]

log = logging.getLogger(__name__)
_EPS = np.finfo(float).eps
_MAX_KEPT = 50_000                                          # simplices grouped into regions


# ---------------------------------------------------------------------------- input


@dataclass(frozen=True, eq=False)
class Block:
    """One block H0 + sum_i x_i H_i of the Hamiltonian (cm^-1).

    h0 : (n, n) Hermitian; h : (d, n, n), one Hermitian matrix per parameter.
    degeneracy : degeneracy of a level of this block in the full spectrum. It is used only to find a
        region that contains all solutions (Step 4), never in chi2: each level counts once.
    repeat : 2 if every eigenvalue occurs twice *inside* the block (Kramers pairs of a "b"-type irrep,
        e.g. odd electron number in C1); the pair is then one level.
    """

    h0: np.ndarray
    h: np.ndarray
    degeneracy: int = 1
    repeat: int = 1

    def __post_init__(self):
        h0, h = (np.asarray(m, complex if np.iscomplexobj(m) else float) for m in (self.h0, self.h))
        if h.ndim != 3 or h0.shape != h.shape[1:] or h0.shape[0] != h0.shape[1]:
            raise ValueError(f"block needs shapes (n, n) and (d, n, n), got {h0.shape}, {h.shape}")
        for m in (h0, *h):
            if not np.allclose(m, m.conj().T, rtol=0, atol=1e-10 * max(np.abs(m).max(), 1e-300)):
                raise ValueError("block matrices must be Hermitian")
        if h0.shape[0] % self.repeat:
            raise ValueError("block size is not a multiple of repeat")
        if np.iscomplexobj(h0) or np.iscomplexobj(h):
            if not np.any(h0.imag) and not np.any(h.imag):
                h0, h = h0.real, h.real
        object.__setattr__(self, "h0", (h0 + h0.conj().T) / 2)
        object.__setattr__(self, "h", (h + h.conj().transpose(0, 2, 1)) / 2)

    @property
    def nlevels(self) -> int:
        return self.h0.shape[0] // self.repeat


def _as_block(b) -> Block:
    if isinstance(b, Block):
        return b
    if hasattr(b, "derivatives"):                           # starkfield.hamiltonian.BlockMatrices
        return Block(b.constant, b.derivatives, b.degeneracy, b.repeat)
    return Block(*b)


@dataclass(eq=False)
class LevelProblem:
    """Observed levels of one multiplet (or one ion) and the blocks that describe them.

    blocks : list of :class:`Block`, the output of ``Hamiltonian(...).blocks(names, fixed)``,
        or tuples ``(h0, h[, degeneracy[, repeat]])``.
    energies : observed levels in cm^-1; ``nan`` marks a level that was not observed.
    weights : 1/sigma^2 for each entry of ``energies`` (default 1).
    positions : index (from 0) of each observed level in the calculated spectrum, ascending. Default
        0, 1, 2, ...
        The certificate is for this assignment only. If the whole spectrum is observed with equal weights
        and no labels, the ascending assignment is also the best of all assignments (exchange argument);
        with missing levels, other choices of ``positions`` need certificates of their own.
    irreps : optional block index of each level. Its position is then counted within that block
        alone. ``None`` entries are counted in the merged spectrum of all blocks.
    offset : ``"free"``: a common shift c is fitted; ``"fixed"``: c = 0; ``"ground"``: energies are
        measured from the lowest calculated level (do not list the ground level itself, or give it
        as 0: it adds nothing).
    """

    blocks: Sequence
    energies: Sequence[float]
    weights: Sequence[float] | None = None
    positions: Sequence[int] | None = None
    irreps: Sequence[int | None] | None = None
    offset: str = "free"

    def __post_init__(self):
        self.blocks = [_as_block(b) for b in self.blocks]
        e = np.asarray(self.energies, float)
        n = len(e)
        w = np.ones(n) if self.weights is None else np.asarray(self.weights, float)
        irreps = [None] * n if self.irreps is None else list(self.irreps)
        if self.positions is None:
            seen: dict = {}
            pos = []
            for b in irreps:
                pos.append(seen.get(b, 0))
                seen[b] = pos[-1] + 1
        else:
            pos = list(self.positions)
        if not len(w) == len(irreps) == len(pos) == n:
            raise ValueError("energies, weights, positions and irreps must have the same length")
        keep = np.isfinite(e)
        self.energies, self.weights = e[keep], w[keep]
        self.positions = [int(p) for p, k in zip(pos, keep) if k]
        self.irreps = [None if b is None else int(b) for b, k in zip(irreps, keep) if k]
        if not len(self.energies):
            raise ValueError("no observed level")
        if not np.all((self.weights > 0) & np.isfinite(self.weights)):
            raise ValueError("weights must be positive and finite; use nan energies for missing levels")
        if self.offset not in ("free", "fixed", "ground"):
            raise ValueError(f"offset must be 'free', 'fixed' or 'ground', not {self.offset!r}")
        if len(set(zip(self.irreps, self.positions))) < len(self.positions):
            raise ValueError("two observed levels are assigned to the same calculated level")
        for b, p in zip(self.irreps, self.positions):
            size = self.nlevels if b is None else self.blocks[b].nlevels
            if not 0 <= p < size:
                raise ValueError(f"level position {p} is outside a spectrum of {size} levels")

    @property
    def nlevels(self) -> int:
        return sum(b.nlevels for b in self.blocks)


# ---------------------------------------------------------------------------- the model


class _Model:
    """chi2 = |A S(x) - e|^2, with S the needed sums of lowest eigenvalues (Step 2).

    A *ladder* is a set of blocks whose merged levels are counted together. Each S_m belongs to one
    ladder and is concave in x.
    """

    def __init__(self, problems: Sequence[LevelProblem]):
        self.problems = problems
        self.blocks: list[Block] = []
        index: dict[int, int] = {}
        ladders: dict[tuple, int] = {}                      # blocks of a ladder -> levels needed
        rows = []                                           # (sqrt(w), {(ladder, k): coeff}, E, group)
        for g, p in enumerate(problems):
            for b in p.blocks:
                if id(b) not in index:
                    index[id(b)] = len(self.blocks)
                    self.blocks.append(b)
            ids = [index[id(b)] for b in p.blocks]
            merged = tuple(ids)
            for b, k, e, w in zip(p.irreps, p.positions, p.energies, p.weights):
                ladder = merged if b is None else (ids[b],)
                ladders[ladder] = max(ladders.get(ladder, 0), k + 1)
                terms = {(ladder, k): 1.0}
                if p.offset == "ground":
                    ladders[merged] = max(ladders.get(merged, 0), 1)
                    terms[merged, 0] = terms.get((merged, 0), 0.0) - 1.0
                rows.append((math.sqrt(w), terms, e, g))
        self.d = self.blocks[0].h.shape[0]
        if self.d == 0 or any(b.h.shape[0] != self.d for b in self.blocks):
            raise ValueError("every block needs one matrix per parameter, and at least one parameter")

        self.ladders = list(ladders.items())
        start, n = {}, 0
        for ladder, count in self.ladders:
            start[ladder] = n
            n += count
        a = np.zeros((len(rows), n))                        # small integers so far, hence exact
        for j, (_, terms, _, _) in enumerate(rows):
            for (ladder, k), coeff in terms.items():        # lambda_k = S_k - S_{k-1}
                a[j, start[ladder] + k] += coeff
                if k:
                    a[j, start[ladder] + k - 1] -= coeff
        sw = np.array([r[0] for r in rows])
        e = np.array([r[2] for r in rows])
        group = np.array([r[3] for r in rows])
        size_a = np.abs(a)                                  # sizes before cancellation, for set_margin
        for g, p in enumerate(problems):
            if p.offset == "free":                          # project the shift out of r
                i = np.flatnonzero(group == g)
                share = p.weights / p.weights.sum()
                constant = np.ptp(a[i], axis=0) == 0        # columns that are a pure shift: exactly 0
                size_a[i] += share @ size_a[i]
                a[i] -= share @ a[i]
                a[np.ix_(i, constant)] = size_a[np.ix_(i, constant)] = 0.0
                e[i] -= share @ e[i]                        # a constant: only its rounding matters,
                e[i] -= share @ e[i]                        # and that is removed here
        a, e = sw[:, None] * a, sw * e
        self.used = np.flatnonzero(np.any(a, axis=0))
        self.order = np.concatenate([np.arange(1, c + 1) for _, c in self.ladders])[self.used]
        self.a, self.e = a[:, self.used], e
        self.size_a = sw[:, None] * size_a[:, self.used]
        self.need = [0] * len(self.blocks)                  # levels wanted from each block
        for ladder, count in self.ladders:
            for b in ladder:
                self.need[b] = max(self.need[b], min(count, self.blocks[b].nlevels))
        self.ndiag = 0
        self.memory = 6e7                                   # bytes for one call of ``sums``
        self.size = max(b.h0.shape[0] for b in self.blocks)
        # complex numbers per point in the largest intermediate arrays, for the memory limit
        self.work = sum(b.h0.size * (4 + (2 if np.iscomplexobj(b.h0) or np.iscomplexobj(b.h) else 0))
                        for b in self.blocks) + self.d * sum(self.need) * 3

    def _levels(self, b: int, x: np.ndarray, grad: bool):
        """Lowest levels (k, need) of a block and their gradients (Hellmann-Feynman)."""
        block, count = self.blocks[b], self.need[b]
        q, states = block.repeat, count * block.repeat
        n = block.h0.shape[0]
        h = block.h0 + (x @ block.h.reshape(self.d, -1)).reshape(len(x), n, n)
        if not grad:
            lam = np.linalg.eigvalsh(h)[:, :states]
            return (lam if q == 1 else lam.reshape(len(x), count, q).mean(2)), None
        lam, v = np.linalg.eigh(h)
        lam, v = lam[:, :states], v[:, :, :states]
        g = np.empty((len(x), states, self.d))
        for i, hi in enumerate(block.h):
            hv = hi @ v
            g[:, :, i] = np.einsum("kan,kan->kn", v.conj(), hv).real
        if q > 1:                                           # trace over a pair / 2 is still admissible
            lam = lam.reshape(len(x), count, q).mean(2)
            g = g.reshape(len(x), count, q, self.d).mean(2)
        return lam, g

    def sums(self, x: np.ndarray, grad: bool = True):
        """S(x) (k, nS) and, if wanted, its gradient (k, nS, d), in memory-bounded chunks."""
        chunk = max(1, int(self.memory / (8 * self.work)))
        if len(x) > chunk:
            parts = [self.sums(x[i:i + chunk], grad) for i in range(0, len(x), chunk)]
            return (np.concatenate([p[0] for p in parts]),
                    np.concatenate([p[1] for p in parts]) if grad else None)
        self.ndiag += len(x)
        per_block = [self._levels(b, x, grad) for b in range(len(self.blocks))]
        lam, g = [], []
        for ladder, count in self.ladders:
            lev = np.concatenate([per_block[b][0] for b in ladder], 1)
            o = np.argsort(lev, axis=1, kind="stable")[:, :count]
            lam.append(np.cumsum(np.take_along_axis(lev, o, 1), 1))
            if grad:
                gr = np.concatenate([per_block[b][1] for b in ladder], 1)
                g.append(np.cumsum(np.take_along_axis(gr, o[:, :, None], 1), 1))
        s = np.concatenate(lam, 1)[:, self.used]
        return s, np.concatenate(g, 1)[:, self.used] if grad else None

    def residual(self, s: np.ndarray) -> np.ndarray:
        return s @ self.a.T - self.e

    def cost(self, s: np.ndarray) -> np.ndarray:
        r = self.residual(s)
        return np.einsum("...j,...j->...", r, r)

    def set_margin(self, xmax: np.ndarray, extra: float = 0.0) -> None:
        """Rounding margin of S_m for |x_i| <= xmax_i (paragraph "Rounding" of the manual).

        Computed eigenvalues, and traces tr[P H] with computed eigenvectors, are those of a matrix
        within a few n eps ||H|| of H, so S_m is good to m times that. ``extra`` bounds the change of a
        level under an approximate symmetry.

        ``margin_e`` covers the arithmetic with A and e, whose errors do not cancel when u.A does. With
        n levels, M sums and |S_m| <= m ||H||, the errors in units of eps (size_a.|S| + 2|e|) are:
        weighted means and their subtraction 2n + 3; A S - e: M + 2; its product with u: n; the sign
        of u.A, which picks chord or tangent, 2n. As |u| = 1, the norm over the levels bounds the sum.
        """
        norm = max(np.linalg.norm(b.h0, 2)
                   + sum(m * np.linalg.norm(h, 2) for m, h in zip(xmax, b.h)) for b in self.blocks)
        self.margin = self.order * (16 * _EPS * (self.size + self.d) * norm + extra)
        size = self.size_a @ (self.order * norm) + 2 * np.abs(self.e)
        self.margin_e = _EPS * (5 * len(self.e) + len(self.used) + 5) * np.linalg.norm(size)


# ---------------------------------------------------------------------------- Step 2: the bound


def _min_norm(atoms: np.ndarray, iterations: int) -> np.ndarray:
    """Approximate point of smallest norm in conv(atoms[k]) for every k (pairwise Frank-Wolfe)."""
    k, p, _ = atoms.shape
    gram = atoms @ atoms.transpose(0, 2, 1)
    diag = np.einsum("kpp->kp", gram)
    r = np.arange(k)
    first = diag.argmin(1)
    t = np.zeros((k, p))
    t[r, first] = 1.0
    g = gram[r, first].copy()                               # g_i = atom_i . x
    for _ in range(iterations):
        a = g.argmin(1)
        b = np.where(t > 0, g, -np.inf).argmax(1)
        curvature = diag[r, a] + diag[r, b] - 2 * gram[r, a, b]
        step = (g[r, b] - g[r, a]) / np.where(curvature > 0, curvature, np.inf)
        step = np.clip(step, 0.0, t[r, b])
        t[r, a] += step
        t[r, b] -= step
        g += step[:, None] * (gram[r, a] - gram[r, b])
    return np.einsum("kp,kpl->kl", t, atoms)


def _lower_bound(model: _Model, lo: np.ndarray, up: np.ndarray, target: float, rounds: int,
                 steps: int = 3) -> np.ndarray:
    """Lower bound of chi2 on each simplex (boxed equation of Step 2).

    lo, up : (k, d+1, nS), values at the vertices of affine functions below and above every S_m on the
    simplex. The residual vectors compatible with them form a polytope; for a direction u the smallest
    u.r on it is at a vertex of the simplex with S = lo or up according to the sign of the coefficient.
    Any u gives a valid bound. u is improved by moving to the minimum-norm point of the polytope points
    found so far, with ``steps`` iterations in each of the ``rounds``. A simplex is left as soon as it
    reaches ``target``, or when a polytope point below target shows that no u can reach it.
    """
    best = np.zeros(len(lo))
    shrink = 1 - 8 * _EPS * len(model.e)                    # |u| and sqrt(w) are rounded as well
    x = model.residual(lo.mean(1))
    todo = np.arange(len(lo))
    for step in range(rounds):
        norm = np.linalg.norm(x, axis=1)
        u = x / np.where(norm > 0, norm, 1.0)[:, None]
        y = u @ model.a
        s = np.where(y[:, None, :] >= 0, lo[todo], up[todo])
        atoms = model.residual(s)
        value = np.einsum("kpl,kl->kp", atoms, u).min(1) - np.abs(y) @ model.margin - model.margin_e
        value = (np.maximum(value, 0.0) * shrink) ** 2
        best[todo] = np.maximum(best[todo], value)
        if step == rounds - 1:
            break
        go = best[todo] < target
        todo, x, atoms = todo[go], x[go], atoms[go]
        if step:
            atoms = np.concatenate([x[:, None], atoms], 1)  # x is itself a point of the polytope
        x = _min_norm(atoms, steps)
        size = np.einsum("kl,kl->k", x, x)
        go = (size >= target) & (size > best[todo] * (1 + 1e-3))
        todo, x = todo[go], x[go]
        if not len(todo):
            break
    return best


# ---------------------------------------------------------------------------- local fits


def _local_fits(model: _Model, x: np.ndarray, lo: np.ndarray, hi: np.ndarray, iterations: int = 60):
    """Levenberg-Marquardt from every row of x at once, kept in the box. Returns x and chi2."""
    x = np.clip(x, lo, hi)
    s, g = model.sums(x)
    r, cost = model.residual(s), model.cost(s)
    mu = np.full(len(x), 1e-3)
    active = np.ones(len(x), bool)
    for _ in range(iterations):
        i = np.flatnonzero(active)
        if not len(i):
            break
        jac = np.einsum("jm,kmd->kjd", model.a, g[i])
        grad = np.einsum("kjd,kj->kd", jac, r[i])
        held = ((x[i] <= lo) & (grad > 0)) | ((x[i] >= hi) & (grad < 0))
        jac = np.where(held[:, None], 0.0, jac)
        grad = np.where(held, 0.0, grad)
        normal = np.einsum("kja,kjb->kab", jac, jac)
        d = np.einsum("kaa->ka", normal)
        d = np.maximum(d, 1e-12 * d.max(1, keepdims=True) + 1e-100)
        lhs = normal + np.einsum("ka,ab->kab", d * mu[i, None], np.eye(model.d))
        step = -np.linalg.solve(lhs, grad[:, :, None])[:, :, 0]
        trial = np.clip(x[i] + step, lo, hi)
        s, g_new = model.sums(trial)
        c = model.cost(s)
        ok = c < cost[i]
        small = cost[i] - c <= 1e-12 * cost[i]
        j = i[ok]
        x[j], r[j], g[j], cost[j] = trial[ok], model.residual(s[ok]), g_new[ok], c[ok]
        mu[i] = np.where(ok, np.maximum(mu[i] / 5, 1e-12), mu[i] * 6)
        active[i] = ~(ok & small) & (mu[i] < 1e8)
    return x, cost


# ---------------------------------------------------------------------------- Step 4: the region


def _all_parameter_box(model: _Model, problems: Sequence[LevelProblem], chi: float):
    """Box containing every x with chi2(x) <= chi^2, or None if the levels do not bound x (Step 4).

    A problem bounds x if its levels bound the spread of the whole spectrum, Q^2 >= sum_k g_k
    (lambda_k - mean)^2 = ||H(x) - mean||_F^2: either every level is observed, or at least the lowest
    and the highest of the merged spectrum. This is an ellipsoid in x if the traceless parts of the
    H_i are linearly independent. With singlets and doublets the degeneracy of the k-th merged level is
    not known, because it depends on x; the largest one is then used for all levels, which is safe.
    With ``irreps`` for all levels each has its own degeneracy.
    The box around it is tightened with von Neumann's trace inequality.
    """
    d = model.d
    boxes, stacked, budget = [], [], 0.0
    for p in problems:
        g = np.array([b.degeneracy for b in p.blocks], float)
        total = sum(gi * b.nlevels for gi, b in zip(g, p.blocks))
        center = p.offset != "fixed"
        ladders = [(tuple(range(len(p.blocks))), None)] if all(i is None for i in p.irreps) else (
            [((b,), b) for b in range(len(p.blocks))] if None not in p.irreps else [])
        observed = dict(zip(zip(p.irreps, p.positions), zip(p.energies, p.weights)))
        if p.offset == "ground":                            # the ground level is at 0 exactly
            observed.setdefault((None, 0), (0.0, np.inf))
        keys = [(name, k) for blocks, name in ladders
                for k in range(sum(p.blocks[b].nlevels for b in blocks))]
        q, delta, e = np.inf, 0.0, None
        if keys and all(k in observed for k in keys):
            e = np.array([observed[k][0] for k in keys])
            wmin = min(observed[k][1] for k in keys)
            level_g = np.array([g[b] if b is not None else g.max() for b, _ in keys])
            if center:
                e = e - (level_g @ e) / level_g.sum()
            delta = math.sqrt(g.max() / wmin) * chi         # ||lambda' - e'||_g <= delta
            q = math.sqrt(level_g @ e**2) + delta
        ends = [(None, 0), (None, p.nlevels - 1)]
        if all(k in observed for k in ends) and ends[0] != ends[1]:
            (e0, w0), (e1, w1) = (observed[k] for k in ends)
            spread = max(e1 - e0 + chi * math.sqrt(1 / w0 + 1 / w1), 0.0)
            if center:
                q = min(q, math.sqrt(total) * spread / 2)   # Popoviciu's inequality
        if not np.isfinite(q):
            continue
        # full-space matrices H0', H_i' without their mean, as rows of a real matrix
        def flat(matrices):
            mean = sum(gi / b.repeat * np.trace(m).real
                       for gi, b, m in zip(g, p.blocks, matrices)) / total if center else 0.0
            shifted = [m - mean * np.eye(len(m)) for m in matrices]
            row = np.concatenate([math.sqrt(gi / b.repeat) * m.ravel()
                                  for gi, b, m in zip(g, p.blocks, shifted)])
            # a multiple of the unit matrix leaves only rounding: it does not act on the differences
            size = math.sqrt(sum(gi / b.repeat * np.linalg.norm(m) ** 2
                                 for gi, b, m in zip(g, p.blocks, matrices)))
            if np.linalg.norm(row) <= 1e-10 * size:
                row, shifted = 0 * row, [0 * m for m in shifted]
            return np.concatenate([row.real, row.imag]), shifted
        v0, _ = flat([b.h0 for b in p.blocks])
        rows, shifted = zip(*(flat([b.h[i] for b in p.blocks]) for i in range(d)))
        rows = np.array(rows)
        stacked.append((v0, rows))
        budget += q * q
        ellipsoid = _ellipsoid(v0, rows, q * q)
        if ellipsoid is None:
            continue
        x0, half, inverse, error = ellipsoid
        low, high = x0 - half - error, x0 + half + error
        if e is not None and center and (len(set(g)) == 1 or None not in p.irreps):
            for i in range(d):                              # x_i - x0_i = <D_i, H(x)'>
                dual = [sum(inverse[i, j] * shifted[j][b] for j in range(d))
                        for b in range(len(p.blocks))]
                eig = [np.linalg.eigvalsh(m)[::b.repeat] for m, b in zip(dual, p.blocks)]
                if len(ladders) == 1:
                    eig = [np.sort(np.concatenate(eig))]
                up = np.concatenate(eig)
                down = np.concatenate([v[::-1] for v in eig])
                slack = math.sqrt(level_g @ up**2) * delta
                high[i] = min(high[i], x0[i] + (level_g * e) @ up + slack + error[i])
                low[i] = max(low[i], x0[i] + (level_g * e) @ down - slack - error[i])
        boxes.append((low, high))
    if len(stacked) > 1:                                    # several multiplets bound x together
        ellipsoid = _ellipsoid(np.concatenate([v for v, _ in stacked]),
                               np.concatenate([r for _, r in stacked], 1), budget)
        if ellipsoid is not None:
            x0, half, _, error = ellipsoid
            boxes.append((x0 - half - error, x0 + half + error))
    if not boxes:
        return None
    low, high = np.max([b[0] for b in boxes], 0), np.min([b[1] for b in boxes], 0)
    pad = 1e-9 * (np.abs(low) + np.abs(high) + (high - low))
    return low - pad, high + pad


def _ellipsoid(v0: np.ndarray, rows: np.ndarray, q2: float):
    """{x: |v0 + x.rows|^2 <= q2} as (centre, half-widths, inverse Gram matrix, rounding error of a
    limit of x); None if unbounded.

    Rounding (paragraph "Rounding" of the manual): the Gram matrix G of the rows scaled to length 1 has
    an error of at most ``small``, so its inverse has a relative error small / (smallest eigenvalue).
    """
    d, n = rows.shape
    scale = np.linalg.norm(rows, axis=1)
    if not np.all(scale > 0):
        return None
    unit = rows / scale[:, None]
    small = 4 * _EPS * n * d
    gram = unit @ unit.T
    lowest = np.linalg.eigvalsh(gram)[0] - small
    if lowest < 1e-10 or small / lowest > 0.1:
        return None
    inverse = np.linalg.inv(gram)
    z0 = -inverse @ (unit @ v0)
    rest = v0 + z0 @ unit
    size = np.linalg.norm(v0) + math.sqrt(d) * np.linalg.norm(z0)
    shift = small / lowest * size                           # error of z0
    # |rest| is smallest at the exact centre: an error of z0 enters its square to second order
    loss = 2 * np.linalg.norm(rest) * small * size + (small * size) ** 2 + d * shift**2
    radius2 = max(q2 - rest @ rest, 0.0) + 1e-12 * q2 + loss
    error = shift + small / lowest * math.sqrt((q2 + radius2) / lowest)
    return (z0 / scale, np.sqrt(radius2 * np.diag(inverse)) / scale, inverse / np.outer(scale, scale),
            error / scale)


# ---------------------------------------------------------------------------- symmetry copies


def _sign_symmetries(model: _Model) -> tuple[list[np.ndarray], np.ndarray]:
    """Sign changes of parameters that leave all levels unchanged, with the size of neglected elements.

    s is found if a unitary matrix U gives U H_i U^+ = s_i H_i and U H0 U^+ = H0 in every block.
    First a diagonal U of signs is tried: a two-colouring of the graph of non-zero matrix elements.
    (Example: B44, B64 -> -B44, -B64.) Only elements as small as the rounding of the largest one
    count as zero. In matrices built by hand the states can be mixed in any way and carry more
    rounding noise: then U is computed, see :func:`_similarity`. The second result is the largest
    norm of what was neglected in H0, H_1, ...; the margin of the bound includes it (see
    :func:`_domain`).
    """
    d = model.d
    found, other, dropped = [], [], np.zeros(d + 1)
    graphs = []
    for b in model.blocks:
        for i, m in enumerate((b.h0, *b.h)):
            size = np.abs(m)
            zero = size <= 64 * _EPS * size.max(initial=0.0)
            dropped[i] = max(dropped[i], np.linalg.norm(np.where(zero, m, 0)))
            graphs.append((len(m), i - 1, np.argwhere(~zero)))
    per_block = [graphs[k:k + d + 1] for k in range(0, len(graphs), d + 1)]
    by_size = sorted(model.blocks, key=lambda b: len(b.h0))
    norm = np.max([np.linalg.norm([b.h0, *b.h], axis=(1, 2)) for b in model.blocks], axis=0)
    for s in itertools.product((1, -1), repeat=d):
        if min(s) == 1:
            continue
        if all(_two_colouring(block, s) for block in per_block):
            found.append(np.array(s))
            continue
        lost = []
        for b in by_size:
            lost.append(_similarity(b, s, norm))
            if lost[-1] is None:
                break
        else:
            other.append((np.array(s), np.max(lost, axis=0)))
    # the search needs a group; a product can fail the test only when rounding is at its limit
    group = {tuple(s) for s in (*found, *(s for s, _ in other))} | {(1,) * d}
    if other and all(tuple(np.multiply(p, q)) in group for p in group for q in group):
        found += [s for s, _ in other]
        dropped = np.maximum(dropped, np.max([lost for _, lost in other], axis=0))
    return found, dropped


def _similarity(block: Block, s, norm: np.ndarray) -> np.ndarray | None:
    """|U H_i U^+ - s_i H_i| for H0, H_1, ... with a unitary U that makes them vanish, else None.

    With two generic combinations A, B of the H_i, and A', B' the same with the signs s, U takes the
    eigenvectors v_a of A to those of A', v'_a, up to phases: U = sum_a p_a |v'_a><v_a|. The phases
    follow from <v'_a|B'|v'_b> = p_a <v_a|B|v_b> p_b*. The final test decides, so the way to U need
    not be exact; a U that is missed (degenerate A) costs time, not correctness. ``norm``: the
    largest |H_i| of all blocks, on whose rounding the noise in this one can depend.
    """
    h = np.array([block.h0, *block.h])
    sign, n = np.array([1, *s]), h.shape[1]
    trace = np.einsum("iaa->i", h)[:, None, None] / n * np.eye(n)
    spread = np.linalg.norm(h - trace, axis=(1, 2))         # a multiple of 1 is always symmetric
    noise = 64 * n * _EPS * norm
    use = spread > noise
    weights = np.random.default_rng(0).uniform(0.5, 1.5, (2, len(h)))
    weights *= use / np.where(use, spread, 1)
    a, b = np.tensordot(weights, h - trace, 1)
    a2, b2 = np.tensordot(weights * sign, h - trace, 1)
    e, e2 = np.linalg.eigvalsh(a), np.linalg.eigvalsh(a2)
    if np.abs(e - e2).max() > 1e-9 or np.diff(e).min(initial=1.0) < 1e-6:
        return None
    v, v2 = np.linalg.eigh(a)[1], np.linalg.eigh(a2)[1]
    first, second = v.conj().T @ b @ v, v2.conj().T @ b2 @ v2
    product = np.where(np.abs(first) > 1e-6, second * first.conj(), 0)      # p_a p_b* |B_ab|^2
    label = connected_components(coo_matrix(product != 0), directed=False)[1]
    phase = np.ones(n, product.dtype)
    for c in range(label.max() + 1):                        # p is the top eigenvector of a part
        i = np.flatnonzero(label == c)
        top = np.linalg.eigh(product[np.ix_(i, i)])[1][:, -1]
        phase[i] = np.where(np.abs(top) > 0, top, 1) / np.where(np.abs(top) > 0, np.abs(top), 1)
    u = (v2 * phase) @ v.conj().T
    lost = np.linalg.norm(u @ h @ u.conj().T - sign[:, None, None] * h, axis=(1, 2))
    lost += np.linalg.norm(u @ u.conj().T - np.eye(n)) * norm
    return lost if np.all(lost <= 1e-12 * spread + noise) else None


def _two_colouring(block, s) -> bool:
    n = block[0][0]
    # doubled graph: vertex a and its negative a+n; consistent iff a and a+n are never connected
    i, j = [], []
    for _, k, edges in block:
        shift = 0 if k < 0 or s[k] > 0 else n
        a, b = edges[:, 0], edges[:, 1]
        i += [a, a + n]
        j += [b + shift, (b + n + shift) % (2 * n)]
    i, j = np.concatenate(i), np.concatenate(j)
    _, label = connected_components(coo_matrix((np.ones(len(i)), (i, j)), (2 * n, 2 * n)), False)
    return bool(np.all(label[:n] != label[n:]))


def _pivots(signs: Sequence[np.ndarray]) -> list[int]:
    """Parameters that can be taken >= 0: pivots of the sign group (row reduction modulo 2)."""
    rows = [np.asarray(s) < 0 for s in signs]
    pivots = []
    while rows:
        row = rows.pop()
        if not row.any():
            continue
        p = int(np.flatnonzero(row)[0])
        pivots.append(p)
        rows = [r ^ row if r[p] else r for r in rows]
    return sorted(pivots)


# ---------------------------------------------------------------------------- Step 3: the search


class _Pool:
    """Open simplices in growing arrays, at most ``capacity``; removal moves the tail into the holes."""

    def __init__(self, arrays, capacity: int):
        self.arrays, self.n, self.capacity = list(arrays), len(arrays[0]), capacity

    def add(self, arrays) -> None:
        k = len(arrays[0])
        if self.n + k > len(self.arrays[0]):
            size = min(max(self.n + k, int(1.5 * self.n)), self.capacity)
            for i, a in enumerate(self.arrays):
                grown = np.empty((size, *a.shape[1:]), a.dtype)
                grown[:self.n] = a[:self.n]
                self.arrays[i] = grown
        for a, new in zip(self.arrays, arrays):
            a[self.n:self.n + k] = new
        self.n += k

    def take(self, idx: np.ndarray):
        out = [a[idx] for a in self.arrays]
        left = self.n - len(idx)
        gone = np.zeros(self.n, bool)
        gone[idx] = True
        tail = left + np.flatnonzero(~gone[left:])
        holes = np.flatnonzero(gone[:left])
        for a in self.arrays:
            a[holes] = a[tail]
        self.n = left
        return out


@dataclass
class _Search:
    lower: float
    finished: bool
    cells: int
    kept: np.ndarray                                        # (k, d+1, d) simplices left at min_size
    chi2: float
    x: np.ndarray


def _search(model: _Model, lo, hi, metric, x, chi2, *, rel=0.0, atol=0.0, threshold=None, min_size,
            max_cells, deadline, memory) -> _Search:
    """Branch and bound on the box: discard a simplex when its bound reaches the target.

    target = ``threshold`` if given, fixed even if a better point turns up; otherwise
    chi2 - max(rel * chi2, atol) with the best chi2 so far. With ``min_size`` > 0 simplices no longer
    than that are kept instead of being cut. ``metric``: (d, d) matrix M; the length of an edge v is
    |M v|. ``memory`` (bytes): half for the store of open simplices, half for the working arrays. The
    search stops unfinished, with a valid bound, when a limit is reached or the store is full.
    """
    d = model.d
    path = np.array([np.vstack([np.zeros(d), np.cumsum(np.eye(d)[list(p)], 0)])
                     for p in itertools.permutations(range(d))])
    vx = np.where(path > 0, hi, lo)                         # Kuhn triangulation, d! simplices
    lower = _values_at_vertices(model, vx)
    centre = (lo + hi)[None] / 2
    s, g = model.sums(centre)
    upper = s + np.einsum("kpi,mi->kpm", vx - centre, g[0])
    per_cell = 8 * (vx[0].size + 2 * lower[0].size + 1)
    capacity = max(int(memory / 2 / (1.5 * per_cell)), 2 * len(vx))      # 1.5: copies while it grows
    pool = _Pool([vx, lower, upper, np.zeros(len(vx))], capacity)
    max_kept = min(_MAX_KEPT, capacity)
    # small enough for the processor cache, large enough that neighbours share their cut points
    batch = int(np.clip(memory / 2 / (40 * per_cell), 16, 1024))
    first, second = np.triu_indices(d + 1, 1)
    rounds, steps = (6, 3) if model.work < 2000 else (20, 6)      # large matrices: work harder here
    floor, cells, kept = np.inf, 0, []

    def target():
        return chi2 - max(rel * chi2, atol) if threshold is None else threshold

    share = batch                                           # simplices per step, about 2 s of work
    n_kept = 0
    while pool.n and cells < max_cells and n_kept <= max_kept and pool.n < capacity:
        begin = time.perf_counter()
        if begin > deadline:
            break
        # a step adds at most one simplex for each one that it cuts
        count = min(share, max_cells - cells, capacity - pool.n)
        if pool.n <= count:
            pick = np.arange(pool.n)
        elif pool.n < capacity / 2:                         # lowest bound first
            pick = np.argpartition(pool.arrays[3][:pool.n], count)[:count]
        else:                                               # newest first: the store grows slowly
            count = min(count, max((capacity - pool.n) // 8, 1))
            pick = np.arange(pool.n - count, pool.n)
        vx, lower, upper, bound = pool.take(pick)
        cells += len(vx)

        # cut point: middle of the longest edge. Neighbours share it, so it is diagonalised once.
        edge = np.einsum("ij,kej->kei", metric, vx[:, first] - vx[:, second])
        length = np.einsum("kei,kei->ke", edge, edge)
        longest = length.argmax(1)
        a, b, r = first[longest], second[longest], np.arange(len(vx))
        middle = (vx[r, a] + vx[r, b]) / 2
        points, inverse = _unique_rows(middle)
        s, g = model.sums(points)
        cost = model.cost(s)
        i = int(cost.argmin())
        if cost[i] < chi2:
            better, value = _local_fits(model, points[i:i + 1], lo, hi)
            x, chi2 = (better[0], float(value[0])) if value[0] < cost[i] else (points[i], float(cost[i]))
        s, g = s[inverse], g[inverse]

        # Step 1: S_m <= tangent at the middle; keep the better of it and the inherited one
        tangent = s[:, None] + np.einsum("kpi,kmi->kpm", vx - middle[:, None], g)
        upper = np.where((tangent.sum(1) < upper.sum(1))[:, None], tangent, upper)
        bound = np.maximum(bound, _lower_bound(model, lower, upper, target(), rounds, steps))
        out = bound >= target()
        small = ~out & (length[r, longest] <= min_size**2)
        if small.any():
            kept.append(vx[small])
            n_kept += len(kept[-1])
        floor = min(floor, bound[out | small].min(initial=np.inf))

        go = np.flatnonzero(~out & ~small)
        for old in (b[go], a[go]):                          # two halves; first test costs no matrix
            k = np.arange(len(go))
            cx, cl, cu = vx[go], lower[go], upper[go]
            mean = (cu[k, a[go]] + cu[k, b[go]]) / 2        # affine, so exact on the middle
            cx[k, old], cl[k, old], cu[k, old] = middle[go], s[go], mean
            cb = np.maximum(bound[go],
                            _lower_bound(model, cl, cu, target(), (rounds + 1) // 2, steps))
            out = cb >= target()
            floor = min(floor, cb[out].min(initial=np.inf))
            pool.add([v[~out] for v in (cx, cl, cu, cb)])
        rate = len(vx) / max(time.perf_counter() - begin, 1e-3)
        left = max(deadline - time.perf_counter(), 0.05)
        share = int(np.clip(rate * min(2.0, left), 32, batch))
    # discarded simplices count too: some were discarded with a bound below the final chi2
    lowest = min(floor, pool.arrays[3][:pool.n].min(initial=np.inf), chi2)
    kept = np.concatenate(kept) if kept else np.empty((0, d + 1, d))
    return _Search(float(max(lowest, 0.0)), pool.n == 0 and n_kept <= max_kept, cells, kept, chi2, x)


def _unique_rows(x: np.ndarray):
    """Distinct rows and the index of each row among them (bitwise comparison)."""
    x = np.ascontiguousarray(x + 0.0)                       # + 0.0 turns -0.0 into 0.0
    keys = x.view(np.dtype((np.void, x.itemsize * x.shape[1]))).ravel()
    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    return x[first], inverse.ravel()


def _values_at_vertices(model: _Model, vx: np.ndarray) -> np.ndarray:
    points, inverse = _unique_rows(vx.reshape(-1, model.d))
    return model.sums(points, grad=False)[0][inverse].reshape(*vx.shape[:2], -1)


# ---------------------------------------------------------------------------- result


@dataclass(repr=False)
class Region:
    """A connected set of simplices that may contain fits with chi2 below the threshold."""

    x: np.ndarray                                           # best point found in it
    chi2: float
    lo: np.ndarray
    hi: np.ndarray
    cells: int

    def __repr__(self) -> str:
        ranges = ", ".join(f"{v:.5g} in [{a:.5g}, {b:.5g}]" for v, a, b in zip(self.x, self.lo, self.hi))
        return f"Region(chi2={self.chi2:.6g}, x: {ranges}, cells={self.cells})"


@dataclass(repr=False)
class Certificate:
    """Result of :func:`certify`. chi2 >= ``lower_bound`` holds for every x between ``lo`` and ``hi``.

    ``covers_all``: the box provably contains every x with chi2(x) <= ``chi2``, so the bound holds for all
    parameter values. ``symmetries``: sign changes of the parameters used to skip equivalent copies;
    ``x`` is the copy whose first sign-changing parameters are not negative.
    If ``symmetry_source`` is "stated by the caller", the bound is conditional on them.
    ``regions_missing``: why ``regions`` is None although ``near`` was given.
    ``condition``: a restriction that the caller of :func:`certify` adds to the claim.
    ``regions``: see ``near`` in :func:`certify`; None if not asked for or not finished. They contain
    every x between ``lo`` and ``hi`` (up to ``symmetries``) with chi2(x) <= ``threshold``.
    """

    x: np.ndarray
    chi2: float
    lower_bound: float
    finished: bool
    covers_all: bool
    lo: np.ndarray
    hi: np.ndarray
    rel_tol: float
    abs_tol: float
    cells: int
    diagonalisations: int
    seconds: float
    names: list[str]
    symmetries: list[np.ndarray] = field(default_factory=list)
    symmetry_source: str = ""
    near: float | None = None
    regions: list[Region] | None = None
    threshold: float | None = None
    condition: str = ""
    regions_missing: str = "the search stopped at its limit"

    def conditions(self) -> list[str]:
        """What the claim depends on, in plain English."""
        out = [self.condition] if self.condition else []
        if self.symmetries and self.symmetry_source == "stated by the caller":
            out.append("The symmetry that you stated was only tested at a few random points: the bound "
                       "is conditional on it.")
        return out

    @property
    def gap(self) -> float:
        """chi2 - lower_bound: the best fit cannot be improved by more than this."""
        return self.chi2 - self.lower_bound

    def __repr__(self) -> str:
        best = ", ".join(f"{n}={v:.6g}" for n, v in zip(self.names, self.x))
        where = "all parameter values" if self.covers_all else "the box only"
        regions = "" if self.regions is None else f"\n  near-optimal regions: {len(self.regions)}"
        return (f"Certificate(chi2={self.chi2:.6g}, lower_bound={self.lower_bound:.6g}, "
                f"finished={self.finished}, covers {where}\n  {best}\n"
                f"  cells={self.cells}, seconds={self.seconds:.1f}{regions})")

    def summary(self) -> str:
        """What was shown, in plain English."""
        best = ", ".join(f"{n} = {v:.6g}" for n, v in zip(self.names, self.x))
        where = ("for all parameter values" if self.covers_all else
                 "inside the box " + ", ".join(f"{a:.6g} <= {n} <= {b:.6g}" for n, a, b in
                                               zip(self.names, self.lo, self.hi)))
        lines = [f"Best fit found: chi2 = {self.chi2:.6g} at {best}."]
        shown = f"No parameters give chi2 below {self.lower_bound:.6g} {where}"
        if self.finished:
            lines.append(f"{shown}: the fit is the global minimum there to within {self.gap:.2g} in chi2.")
        elif self.lower_bound > 0:
            lines.append(f"The search stopped at its limit. {shown}. A better fit, by up to "
                         f"{self.gap:.3g} in chi2, is not excluded.")
        else:
            lines.append(f"The search stopped at its limit before it could exclude anything {where}: "
                         "this is not a certificate, only the best fit found.")
        if not self.covers_all:
            lines.append("Nothing is claimed outside the box.")
        if self.symmetries:
            flips = "; ".join(", ".join(n for n, v in zip(self.names, s) if v < 0) for s in self.symmetries)
            lines.append(f"Changing the sign of all of ({flips}) gives the same levels "
                         f"({self.symmetry_source}); one of each set of copies was searched.")
        lines += self.conditions()
        if self.regions is not None:
            n = len(self.regions)
            lines.append(
                f"Every fit with chi2 <= {self.threshold:.6g} in the region searched lies in "
                + ("one connected region." if n == 1 else f"one of {n} separate regions; the best points "
                   "found in them have chi2 = " + ", ".join(f"{r.chi2:.6g}" for r in self.regions) + "."))
        elif self.near is not None:
            lines.append("The list of near-optimal regions was not completed: "
                         f"{self.regions_missing}. The lower bound does not depend on it.")
        lines.append("This holds for the given model, weights and assignment of levels (another assignment "
                     "needs its own certificate), in double precision "
                     f"with a rounding margin ({self.cells} simplices, {self.diagonalisations} "
                     f"diagonalisations, {self.seconds:.1f} s).")
        return "\n".join(lines)


# ---------------------------------------------------------------------------- driver


def certify(problems: LevelProblem | Sequence[LevelProblem], box=None, *, x0=None,
            names: Sequence[str] | None = None, symmetries="auto", rel_tol: float = 1e-3,
            abs_tol: float = 1e-6, near: float | None = None, resolution: float = 0.02,
            starts: int = 30, max_cells: int = 5_000_000, max_seconds: float = 60.0,
            max_memory: float = 5e8, seed: int = 0) -> Certificate:
    """Find the global minimum of a level fit and prove it, as far as the limits allow.

    Parameters
    ----------
    problems : one :class:`LevelProblem`, or several that share the parameters x (e.g. two J multiplets),
        each with its own shift.
    box : ``(lo, hi)`` in cm^-1, or a dict name -> (lo, hi). With ``None`` the region is computed from the
        levels (Step 4). That needs the full spectrum, or at least its lowest and highest level, for one
        of the problems, and independent parameters; otherwise ValueError. A box is cut down to the
        computed region where there is one.
    x0 : optional starting point(s) for the local fits, inside the region.
    symmetries : ``"auto"`` derives sign changes of the parameters that leave the levels unchanged,
        from the matrices of each block, in whatever basis they are given. It does not find changes
        that exchange blocks, or that mix the repeated levels of a block: state those, else each
        copy is searched and listed. A list of vectors of +-1, one number per parameter,
        states them, e.g. ``[[1, 1, -1]]``; ``None`` uses none. Stated symmetries are only
        tested, at five random points and to 1e-6 cm^-1, so the certificate is then conditional on
        them.
    rel_tol, abs_tol : a simplex is discarded when its bound is above
        chi2_best - max(rel_tol chi2_best, abs_tol). abs_tol (units of chi2) matters only for almost
        perfect fits.
    near : also find all regions with chi2 <= chi2_best + max(near chi2_best, abs_tol), with
        simplices of size ``resolution`` times the size of the box. This threshold is fixed when the
        second search starts, and stored; a better fit found later replaces the best one but does not
        lower the threshold. Regions are merged when they might touch, so two regions in the list are
        proved separate at this threshold. Regions that ``symmetries`` map onto each other are listed
        once, as the copy with the better point. More than one region means that the levels do not
        determine the parameters uniquely. This second search has the same limits.
    starts : number of random local fits for the first incumbent. The certificate does not depend on it.
    max_cells, max_seconds : limits; the bound returned is valid also when a limit stops the search.
    max_memory : bytes for the store of open simplices, the working arrays and the grouping of
        regions (approximate). When
        the store is half full the newest simplices are treated first, which slows its growth; when it
        is full the search stops, with a bound that is valid but not final.
    """
    clock = time.perf_counter()
    if not (0 <= rel_tol < 1 and 0 <= abs_tol < math.inf):
        raise ValueError("certify needs 0 <= rel_tol < 1 and a finite abs_tol >= 0")
    if not (near is None or 0 <= near < math.inf) or not 0 < resolution < math.inf:
        raise ValueError("certify needs near >= 0 and resolution > 0")
    problems = [problems] if isinstance(problems, LevelProblem) else list(problems)
    model = _Model(problems)
    d = model.d
    names = [f"x{i}" for i in range(d)] if names is None else list(names)
    if len(names) != d:
        raise ValueError(f"{len(names)} names for {d} parameters")
    rng = np.random.default_rng(seed)
    if isinstance(box, Mapping):
        box = np.array([box[n] for n in names], float).T
    if box is not None:
        lo, hi = (np.array(np.broadcast_to(v, (d,)), float) for v in box)
        if not (np.all(np.isfinite([lo, hi])) and np.all(lo < hi)):
            raise ValueError("box needs finite lo < hi for every parameter")
        box = lo, hi

    # first incumbent
    seeds = np.empty((0, d)) if x0 is None else np.atleast_2d(np.asarray(x0, float))
    if box is None:
        reference = seeds[:1] if len(seeds) else np.zeros((1, d))
        chi = math.sqrt(float(model.cost(model.sums(reference, False)[0])[0]))
        region = _all_parameter_box(model, problems, chi)
        if region is None:
            raise ValueError("the observed levels do not bound the parameters, so a box is needed "
                             "(all levels, or the lowest and highest, of one complete problem)")
        lo, hi = region
    elif np.any(seeds < lo) or np.any(seeds > hi):
        raise ValueError("x0 is outside the box")
    trial = np.concatenate([seeds, rng.uniform(lo, hi, (max(starts, 0 if len(seeds) else 1), d))])
    trial, costs = _local_fits(model, trial, lo, hi)
    x, chi2 = trial[costs.argmin()], float(costs.min())

    signs, source, dropped = [], "", np.zeros(d + 1)
    if isinstance(symmetries, str):
        if symmetries != "auto":
            raise ValueError("symmetries must be 'auto', None or a list of sign vectors")
        signs, dropped = _sign_symmetries(model)
        source = "derived from the matrices"
    elif symmetries is not None:
        signs = _stated_symmetries(model, symmetries, rng.uniform(lo, hi, (5, d)))
        source = "stated by the caller"

    metric = _edge_metric(model)
    model.memory = min(model.memory, 0.2 * max_memory)
    limits = dict(max_cells=max_cells, memory=0.6 * max_memory)
    domain = _domain(model, problems, box, chi2 + abs_tol, x, signs, dropped)
    if domain.folded:                                       # report the copy in the half searched
        pivots = _pivots(signs)
        turned = next((x * s for s in (1, *signs) if np.all((x * s)[pivots] >= 0)), x)
        if np.any(turned != x):            # its own chi2: a symmetry may hold only to rounding
            x, chi2 = turned, float(model.cost(model.sums(turned[None], False)[0])[0])
            domain = _domain(model, problems, box, chi2 + abs_tol, x, signs, dropped)
    if not domain.folded:
        signs, source = [], ""
    result = _search(model, domain.start, domain.hi, metric, x, chi2, rel=rel_tol, atol=abs_tol,
                     min_size=0.0, deadline=clock + max_seconds, **limits)
    log.info("certify: %d cells, chi2 %.6g, bound %.6g", result.cells, result.chi2, result.lower)
    cert = Certificate(result.x, result.chi2, result.lower, result.finished, domain.covers_all,
                       *((domain.lo, domain.hi) if box is None else box), rel_tol, abs_tol,
                       result.cells, 0, 0.0, names, signs, source, near)
    if near is not None and result.finished:
        cert.threshold = result.chi2 + max(near * result.chi2, abs_tol)
        # the region of all fits up to the threshold is larger than that of the best fit
        domain = _domain(model, problems, box, cert.threshold, result.x, signs, dropped)
        if box is None:
            cert.lo, cert.hi = domain.lo, domain.hi
        size = resolution * float(np.linalg.norm(metric @ (domain.hi - domain.start)))
        second = _search(model, domain.start, domain.hi, metric, result.x, result.chi2,
                         threshold=np.nextafter(cert.threshold, np.inf), min_size=size,  # includes it
                         deadline=time.perf_counter() + max_seconds, **limits)
        cert.cells += second.cells
        found = [second]
        if second.finished:
            try:
                cert.regions = _regions(model, second.kept, metric, domain.start, domain.hi,
                                        signs if domain.folded else [], limits["memory"] / 4)
                found += cert.regions
            except MemoryError:                             # the bound stands without the list
                cert.regions_missing = (f"there was not enough memory to group the "
                                        f"{len(second.kept)} simplices left near the minimum")
        best = min(found, key=lambda f: f.chi2)
        if best.chi2 < cert.chi2:
            cert.x, cert.chi2 = best.x, best.chi2
            cert.lower_bound = min(cert.lower_bound, cert.chi2)
    cert.diagonalisations = model.ndiag
    cert.seconds = time.perf_counter() - clock
    return cert


def _stated_symmetries(model: _Model, symmetries, test: np.ndarray) -> list[np.ndarray]:
    """The symmetries given by the caller and their products, tested at the points ``test``."""
    signs = [np.asarray(s, int) for s in symmetries]
    levels = model.sums(test, False)[0]
    group = {(1,) * model.d}
    for s in signs:
        if s.shape != (model.d,) or not np.all(np.abs(s) == 1):
            raise ValueError("a symmetry is a vector of +1 and -1, one per parameter")
        if not np.allclose(levels, model.sums(test * s, False)[0], rtol=1e-9, atol=1e-6):
            raise ValueError(f"{s} is not a symmetry of the levels")
        group |= {tuple(int(v) for v in s * g) for g in group}
    return [np.array(g) for g in sorted(group) if min(g) < 0]


@dataclass
class _Domain:
    """Box ``lo`` to ``hi``; the search runs from ``start`` to ``hi`` and skips copies if ``folded``."""

    lo: np.ndarray
    hi: np.ndarray
    start: np.ndarray
    folded: bool
    covers_all: bool


def _domain(model: _Model, problems, box, level: float, x, signs, dropped) -> _Domain:
    """Every x with chi2(x) <= ``level``, inside ``box`` if there is one. Sets the rounding margin.

    ``x`` : a point with chi2 <= level, to keep in the domain in spite of rounding.
    """
    region = _all_parameter_box(model, problems, math.sqrt(level))
    covers_all = region is not None and (box is None or bool(np.all(region[0] >= box[0])
                                                             and np.all(region[1] <= box[1])))
    lo, hi = region if box is None else box
    if box is not None and region is not None:
        lo, hi = np.maximum(lo, region[0]), np.minimum(hi, region[1])
    lo, hi = np.minimum(lo, x), np.maximum(hi, x)
    start, folded = lo, False
    if signs:
        # one copy is enough if all copies of the domain lie in the box
        reach = np.where(np.any([s < 0 for s in signs], axis=0), np.maximum(-lo, hi), np.nan)
        low, high = np.fmin(lo, -reach), np.fmax(hi, reach)
        folded = box is None or bool(np.all(low >= box[0]) and np.all(high <= box[1]))
        if folded:
            lo, hi, start = low, high, low.copy()
            start[_pivots(signs)] = 0.0
    xmax = np.maximum(np.abs(lo), np.abs(hi))
    # H_i = K_i + R_i with |R_i| <= dropped_i and D K_i D = s_i K_i, so for the copy s.x of x
    # H(x) - D H(s.x) D = R(x) - D R(s.x) D, of norm <= 2 (dropped_0 + sum |x_i| dropped_i), and no
    # level differs by more. A computed U that is unitary only to delta needs f = 1 + O(delta)
    # times (dropped_0 + sum |x_i| dropped_i) with the polar factor of U as D; f <= 2 if delta<=0.96
    model.set_margin(xmax, extra=2 * float(dropped[0] + xmax @ dropped[1:]) if folded else 0.0)
    return _Domain(lo, hi, start, folded, covers_all)


def _edge_metric(model: _Model) -> np.ndarray:
    """M with |M v| = Frobenius norm of the traceless part of sum_i v_i H_i: compares parameters fairly."""
    rows = []
    for h in np.concatenate([_flat_traceless(b) for b in model.blocks], 1):
        rows.append(np.concatenate([h.real, h.imag]))
    rows = np.array(rows)
    val, vec = np.linalg.eigh(rows @ rows.T)
    val = np.maximum(val, 1e-8 * val.max() if val.max() > 0 else 1.0)
    return np.sqrt(val)[:, None] * vec.T


def _flat_traceless(b: Block) -> np.ndarray:
    n = b.h0.shape[0]
    trace = np.einsum("iaa->i", b.h) / n
    return (b.h - trace[:, None, None] * np.eye(n)).reshape(len(b.h), -1)


def _spheres(simplices: np.ndarray, metric: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centre and radius of a sphere around each simplex, in the metric."""
    y = simplices @ metric.T
    centre = y.mean(1)
    return centre, np.sqrt(((y - centre[:, None]) ** 2).sum(-1).max(1))


def _touching(centre, radius, centre2, radius2, memory: float):
    """Pairs (i, j) of a sphere of the first and one of the second set that touch, as index arrays.

    They come in portions, so that the lists of pairs stay below about ``memory`` bytes.
    """
    reach = (radius.max() + radius2.max()) * (1 + 1e-9)
    near = [np.flatnonzero(np.isfinite(cKDTree(q).query(p, distance_upper_bound=2 * reach)[0]))
            for p, q in ((centre, centre2), (centre2, centre))]
    if not len(near[0]) or not len(near[1]):
        return
    tree = cKDTree(centre2[near[1]])
    number = tree.query_ball_point(centre[near[0]], reach, return_length=True)
    portion = np.cumsum(number) // max(int(memory / 200), 1)                # 200 bytes per pair
    for part in np.split(near[0], np.flatnonzero(np.diff(portion)) + 1):
        pairs = cKDTree(centre[part]).sparse_distance_matrix(tree, reach, output_type="ndarray")
        i, j = part[pairs["i"]], near[1][pairs["j"]]
        close = pairs["v"] <= (radius[i] + radius2[j]) * (1 + 1e-9)
        yield i[close], j[close]


def _groups(simplices: np.ndarray, centre, radius, memory: float) -> np.ndarray:
    """Number of the connected group of each simplex; two are connected if their spheres touch.

    In a filled region almost all pairs are near, too many to list. But simplices with a common
    vertex always touch, which joins most of them; only pairs of different groups are then tested.
    """
    n = len(simplices)
    vertex = _unique_rows(simplices.reshape(-1, simplices.shape[2]))[1] + n
    cell = np.repeat(np.arange(n), simplices.shape[1])
    size = vertex.max() + 1
    graph = coo_matrix((np.ones(len(cell), np.int8), (cell, vertex)), (size, size))
    label = np.unique(connected_components(graph, directed=False)[1][:n], return_inverse=True)[1]
    members = np.bincount(label)
    large = np.flatnonzero(members > 200)
    large = large[np.argsort(members[large])]
    sources = [(label == c, label != c) for c in large if c != members.argmax()]
    sources.append((~np.isin(label, large), np.ones(n, bool)))              # all small ones at once
    edges = np.empty((0, 2), int)
    for one, two in sources:
        one, two = np.flatnonzero(one), np.flatnonzero(two)
        if len(members) == 1 or not len(one):
            continue
        for i, j in _touching(centre[one], radius[one], centre[two], radius[two], memory):
            pairs = np.stack([label[one[i]], label[two[j]]], 1)
            edges = np.unique(np.concatenate([edges, pairs]), axis=0)
    graph = coo_matrix((np.ones(len(edges)), edges.T), (len(members), len(members)))
    return connected_components(graph, directed=False)[1][label]


def _regions(model: _Model, simplices: np.ndarray, metric: np.ndarray, lo, hi,
             signs: Sequence[np.ndarray] = (), memory: float = 1e8) -> list[Region]:
    """Group simplices that may touch, and fit locally in each group.

    ``signs`` : symmetries used to skip copies. Two groups on the edge of the half that was searched
    can be parts of one region, or copies of each other: they are joined if one touches the mirror
    image of the other. ``memory`` : bytes for lists of neighbours.
    """
    if not len(simplices):
        return []
    centre, radius = _spheres(simplices, metric)
    label = _groups(simplices, centre, radius, memory)
    count = label.max() + 1
    points = simplices.mean(1)
    cost = model.cost(model.sums(points, False)[0])
    out = []
    for c in range(count):
        member = np.flatnonzero(label == c)
        low, high = simplices[member].min((0, 1)), simplices[member].max((0, 1))
        begin = points[member[np.argsort(cost[member])[:3]]]
        x, value = _local_fits(model, begin, np.maximum(low, lo), np.minimum(high, hi))
        k = int(value.argmin())
        out.append(Region(x[k], float(value[k]), low, high, len(member)))
    links = set()                                           # (a, b, s): group a touches s times group b
    for k, s in enumerate(signs):
        for i, j in _touching(centre, radius, *_spheres(simplices * s, metric), memory):
            for a, b in {*zip(label[i].tolist(), label[j].tolist())}:
                links |= {(a, b, k), (b, a, k)}
    return _joined(out, [(a, b, signs[k]) for a, b, k in links])


def _joined(regions: list[Region], links: list) -> list[Region]:
    """Union of linked regions, each turned into the copy that touches the best one; best first."""
    out, done = [], set()
    for root in np.argsort([r.chi2 for r in regions], kind="stable").tolist():
        if root in done:
            continue
        done.add(root)
        best, todo = regions[root], [(root, np.ones(len(regions[root].x)))]
        lo, hi, cells = best.lo, best.hi, best.cells
        while todo:
            a, turn = todo.pop()
            for _, b, s in (link for link in links if link[0] == a):
                if b in done:
                    continue
                done.add(b)
                ends = np.array([regions[b].lo, regions[b].hi]) * turn * s
                lo, hi = np.minimum(lo, ends.min(0)), np.maximum(hi, ends.max(0))
                cells += regions[b].cells
                todo.append((b, turn * s))
        out.append(Region(best.x, best.chi2, lo, hi, cells))
    return out
