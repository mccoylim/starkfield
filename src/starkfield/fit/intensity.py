# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
r"""Linear sub-problems with a certificate (manual, section "Linear sub-problems").

:func:`linear_fit`: weighted least squares, optionally with non-negative unknowns, with covariance.
:func:`psd_fit`: min_W 1/2 sum_i (sum_b Re tr(A_ib W_b) - b_i)^2 over positive-semidefinite Hermitian
matrices W_b, e.g. transition matrices |d><d| summed over unresolved channels. Both problems are convex;
the reported ``gap`` bounds how far the result is above the global minimum. It comes from weak duality:

    f* >= <y, b> - |y|^2 / 2    for every y with A^T y <= 0 (negative semidefinite).
"""
from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import nnls

__all__ = ["LinearFit", "PSDFit", "linear_fit", "psd_fit"]

_EPS = np.finfo(float).eps
log = logging.getLogger(__name__)


def _weighted(a, b, sigma):
    a = np.asarray(a, complex if np.iscomplexobj(a) else float)      # small integers would overflow
    b = np.asarray(b, float)
    if b.ndim != 1 or a.shape[0] != len(b):
        raise ValueError("the first axis of the design must match the data")
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("design and data must be finite")
    if sigma is None:
        return a, b
    sigma = np.broadcast_to(np.asarray(sigma, float), b.shape)
    if not np.all((sigma > 0) & np.isfinite(sigma)):
        raise ValueError("sigma must be positive and finite")
    return a / sigma.reshape(-1, *[1] * (a.ndim - 1)), b / sigma


def _dual_value(y: np.ndarray, b: np.ndarray) -> float:
    return float(y @ b - y @ y / 2)


# ---------------------------------------------------------------------------- vectors


@dataclass
class LinearFit:
    """``covariance`` is (A^T A)^-1 of the sigma-weighted design, not scaled by chi2/dof.

    For a non-negative fit it is the covariance with the components at zero held there (their rows are
    0). Components that the data do not determine have infinite variance and nan covariances;
    ``undetermined`` holds an orthonormal basis (rows) of the free combinations. ``gap``: chi2 is
    at most this much above the global minimum. For the unconstrained fit it is 0 up to rounding, unless
    singular values of the design are too small to be told from 0. Whether such a direction can fit the
    data cannot be decided in double precision, so the part of the residual that it could remove is
    counted in the gap. For the non-negative fit it is inf if no bound was found; a warning is then
    logged.
    """

    x: np.ndarray
    covariance: np.ndarray
    chi2: float
    dof: int
    gap: float
    active: np.ndarray
    undetermined: np.ndarray

    @property
    def errors(self) -> np.ndarray:
        """One standard deviation of each component."""
        return np.sqrt(np.diag(self.covariance))


def linear_fit(design, data, sigma=None, nonnegative: bool = False) -> LinearFit:
    """Least squares min sum_i ((A x - b)_i / sigma_i)^2, with x >= 0 if ``nonnegative``.

    >>> fit = linear_fit([[1.0], [1.0]], [1.0, 3.0], sigma=1.0)
    >>> round(float(fit.x[0]), 9), round(float(fit.errors[0]), 6)
    (2.0, 0.707107)
    """
    a, b = _weighted(design, data, sigma)
    a = np.asarray(a, float)
    n = a.shape[1]
    scale = np.linalg.norm(a, axis=0)
    scale[scale == 0] = 1.0
    scaled = a / scale
    if nonnegative:
        x = nnls(scaled, b)[0]
        active = x == 0
    else:
        x = np.linalg.lstsq(scaled, b, rcond=None)[0]
        active = np.zeros(n, bool)
    residual = b - scaled @ x
    chi2 = float(residual @ residual)

    if nonnegative:                                         # dual bound with A^T y <= 0
        y = residual
        excess = max((scaled.T @ residual).max(initial=0.0), 0.0)
        lift = _strictly_positive([scaled[:, i, None, None] for i in range(n)])
        if excess > 0 and lift is not None:
            y = residual - excess * lift
        gap = chi2 - 2 * _dual_value(y, b) if excess == 0 or lift is not None else np.inf
        gap = max(gap, 0.0)
        if gap == np.inf:
            log.warning("linear_fit: no bound was found (gap = inf). It is not guaranteed that "
                        "this non-negative solution is the global minimum.")

    free = np.flatnonzero(~active)
    # the full matrices are needed only for the null space of a design with fewer rows than columns
    u, s, vt = np.linalg.svd(scaled[:, free], full_matrices=len(b) < len(free))
    if not nonnegative:                                     # u spans all A x, also where s is tiny
        directions = min(len(b), np.count_nonzero(scaled.any(axis=0)))
        gap = float(np.sum((u[:, :directions].T @ residual) ** 2))
    rank = int(np.sum(s > max(a.shape) * _EPS * s.max(initial=0.0)))
    null = vt[rank:]
    cov = (vt[:rank].T / s[:rank] ** 2) @ vt[:rank]
    lost = np.linalg.norm(null, axis=0) > 1e-8
    cov[lost] = np.nan
    cov[:, lost] = np.nan
    cov[lost, lost] = np.inf
    covariance = np.zeros((n, n))
    covariance[np.ix_(free, free)] = cov / np.outer(scale[free], scale[free])
    undetermined = np.zeros((len(null), n))
    undetermined[:, free] = null / scale[free]
    if len(null):
        undetermined = np.linalg.qr(undetermined.T)[0].T
    return LinearFit(x / scale, covariance, chi2, len(b) - rank, gap, active, undetermined)


# ---------------------------------------------------------------------------- matrices


@dataclass
class PSDFit:
    """Result of :func:`psd_fit`. ``cost`` = chi2 / 2 = f(W); the global minimum is >= cost - gap.

    ``conditional`` is None if the fit is over all W >= 0; otherwise it is the bound tau that the caller
    gave, and solution, gap and convergence are those of the fit with sum_b tr W_b <= tau. If neither
    kind of bound is available ``gap`` is inf, nothing is guaranteed, and a warning is logged.
    ``converged``: gap <= tol |b|^2 / 2.
    """

    matrices: list[np.ndarray]
    predicted: np.ndarray
    cost: float
    gap: float
    converged: bool
    conditional: float | None
    iterations: int

    @property
    def chi2(self) -> float:
        return 2 * self.cost


def psd_fit(operators: Sequence, data, sigma=None, *, trace_bound: float | None = None,
            tol: float = 1e-8, max_iterations: int = 20000) -> PSDFit:
    """Fit positive-semidefinite matrices to data that are linear in them.

    Parameters
    ----------
    operators : one array (m, n_b, n_b) per block b; the model is y_i = sum_b Re tr(A_b[i] W_b). Only the
        Hermitian part of A_b[i] matters. For amplitudes <f|O|i> with O = sum_p c_p O_p, use the
        outer product of the coefficient vectors. If all A_b are real, W_b is real symmetric: the real
        part of any solution is a solution.
    data, sigma : m numbers and their standard deviations (default 1).
    trace_bound : largest total trace sum_b tr W_b, in the units of W. It constrains the fit if no
        combination of the data is positive for every W, because the minimum may then not exist and has
        no other bound. If there is such a combination it is not needed, and is ignored.
    tol : stop when gap <= tol |b/sigma|^2 / 2.

    The solver is the alternating direction method of multipliers with an exact quadratic step (one
    eigendecomposition of A^T A) and a residual-balanced penalty.

    >>> a = np.array([np.diag([1.0, 0.0]), np.diag([0.0, 1.0])])
    >>> fit = psd_fit([a], [2.0, -1.0])                     # -1 cannot be reached by W >= 0
    >>> np.round(fit.matrices[0], 6).tolist(), round(fit.cost, 6), fit.converged
    ([[2.0, 0.0], [0.0, 0.0]], 0.5, True)
    """
    blocks = [np.asarray(o) for o in operators]
    if trace_bound is not None and not 0 < trace_bound < np.inf:
        raise ValueError("trace_bound must be positive and finite")
    if any(o.ndim != 3 or o.shape[1] != o.shape[2] for o in blocks):
        raise ValueError("each operator array must have shape (m, n, n)")
    weighted = [_weighted(o, data, sigma) for o in blocks]
    b = weighted[0][1]
    ops = [(o + o.conj().transpose(0, 2, 1)) / 2 for o, _ in weighted]
    # one scale per block makes the blocks comparable
    scales = [max(np.linalg.norm(o) / np.sqrt(o.shape[1]), 1e-300) for o in ops]
    lift = _strictly_positive([o / s for o, s in zip(ops, scales)])
    tau = None
    if lift is None and trace_bound is not None:            # one common scale keeps the trace a trace
        scales = [max(scales)] * len(ops)
        tau = trace_bound * scales[0]
    ops = [o / s for o, s in zip(ops, scales)]
    cone = _Cone(ops, tau)
    a = np.concatenate([cone.vector(i, o) for i, o in enumerate(ops)], axis=1)

    half = float(b @ b) / 2
    gram, h = a.T @ a, a.T @ b
    e, q = np.linalg.eigh(gram)
    e = np.maximum(e, 0.0)
    if e[-1] == 0 or half == 0:                             # W = 0 is exact
        zero = np.zeros(a.shape[1])
        return PSDFit(cone.matrices(zero, scales), a @ zero, half, 0.0, True, None, 0)

    qh = q.T @ h
    rho = float(np.sqrt(e[-1] * e[e > 1e-12 * e[-1]].min()))
    z = cone.project(q @ (qh / (e + rho)))
    u = np.zeros_like(z)
    best, cost, lower = z, np.inf, -np.inf
    for iteration in range(1, max_iterations + 1):
        x = q @ ((qh + rho * (q.T @ (z - u))) / (e + rho))
        old, z = z, cone.project(x + u)
        u += x - z
        if iteration % 10 and iteration != max_iterations:
            continue
        w, f, g = _gap(cone, a, b, z, lift, tau)
        lower = max(lower, f - g)
        if f < cost:
            best, cost = w, f
        gap = max(cost - lower, 0.0)
        if gap <= tol * half:
            break
        r, s = np.linalg.norm(x - z), rho * np.linalg.norm(z - old)
        if r * rho * np.linalg.norm(u) > 10 * s * np.linalg.norm(z):
            rho, u = 2 * rho, u / 2
        elif 10 * r * rho * np.linalg.norm(u) < s * np.linalg.norm(z):
            rho, u = rho / 2, u * 2
        if not np.isfinite(gap) and r <= 1e-10 * np.linalg.norm(z) and s <= 1e-10 * np.linalg.norm(h):
            break
    if gap == np.inf:
        log.warning("psd_fit: no bound was found (gap = inf), because no combination of the data "
                    "is positive for every W. It is not guaranteed that this solution is the "
                    "global minimum, or that there is one; trace_bound gives a bound.")
    predicted = a @ best
    if sigma is not None:
        predicted = predicted * np.asarray(sigma, float)
    return PSDFit(cone.matrices(best, scales), predicted, cost, gap, bool(gap <= tol * half),
                  None if tau is None else trace_bound, iteration)


def _gap(cone, a, b, z, lift, tau):
    """Feasible point (z times the best factor), its cost, and cost minus the dual bound."""
    p = a @ z
    size = p @ p
    factor = max(p @ b / size, 0.0) if size > 0 else 0.0
    if tau is not None and factor * cone.trace(z) > tau:
        factor = tau / cone.trace(z)
    z, y = factor * z, b - factor * p
    cost = float(y @ y) / 2
    mu = cone.largest(a.T @ y) + 4 * _EPS * np.linalg.norm(a) * np.linalg.norm(b)
    mu = max(mu, 0.0)
    if lift is not None:
        return z, cost, max(cost - _dual_value(y - mu * lift, b), 0.0)
    if tau is not None:                                     # <g, W> + mu tau with g = -A^T y
        return z, cost, max(-float(z @ (a.T @ y)) + mu * tau, 0.0)
    return z, cost, np.inf


class _Cone:
    """Hermitian blocks as real vectors with the Frobenius inner product.

    ``tau``: optional bound on the total trace of the positive-semidefinite matrices.
    """

    def __init__(self, ops, tau=None):
        self.tau = tau
        self.sizes = [o.shape[1] for o in ops]
        self.real = [not np.iscomplexobj(o) or not np.any(o.imag) for o in ops]
        self.upper = [np.triu_indices(n, 1) for n in self.sizes]
        dims = [n * (n + 1) // 2 if r else n * n for n, r in zip(self.sizes, self.real)]
        ends = np.cumsum([0, *dims])
        self.slices = [slice(i, j) for i, j in zip(ends[:-1], ends[1:])]

    def vector(self, i, m):
        """Vectors of a stack of Hermitian matrices (..., n, n) of block i."""
        rows, cols = self.upper[i]
        off = np.sqrt(2) * m[..., rows, cols]
        parts = [np.einsum("...aa->...a", m).real, off.real]
        return np.concatenate(parts if self.real[i] else [*parts, off.imag], axis=-1)

    def matrix(self, i, v):
        n, (rows, cols) = self.sizes[i], self.upper[i]
        off = v[n:n + len(rows)] / np.sqrt(2)
        if not self.real[i]:
            off = off + 1j * v[n + len(rows):] / np.sqrt(2)
        m = np.zeros((n, n), off.dtype)
        m[rows, cols] = off
        m = m + m.conj().T
        m[np.arange(n), np.arange(n)] = v[:n]
        return m

    def project(self, v):
        """Nearest vector with every block positive semidefinite and a total trace of at most tau."""
        out = np.empty_like(v)
        systems = [np.linalg.eigh(self.matrix(i, v[sl])) for i, sl in enumerate(self.slices)]
        shift = 0.0
        if self.tau is not None:                            # sum max(e - shift, 0) = tau
            e = np.sort(np.concatenate([e for e, _ in systems]))[::-1]
            shift = max(np.max((np.cumsum(e) - self.tau) / np.arange(1, len(e) + 1)), 0.0)
        for i, (sl, (e, q)) in enumerate(zip(self.slices, systems)):
            out[sl] = self.vector(i, (q * np.maximum(e - shift, 0.0)) @ q.conj().T)
        return out

    def trace(self, v) -> float:
        """Sum of the traces of all blocks."""
        return float(sum(v[sl][:n].sum() for sl, n in zip(self.slices, self.sizes)))

    def largest(self, v) -> float:
        """Largest eigenvalue over all blocks."""
        return max(np.linalg.eigvalsh(self.matrix(i, v[sl]))[-1] for i, sl in enumerate(self.slices))

    def matrices(self, v, scales):
        return [self.matrix(i, v[sl]) / s for i, (sl, s) in enumerate(zip(self.slices, scales))]


def _strictly_positive(ops) -> np.ndarray | None:
    """Y with sum_i Y_i A_b[i] >= 1 in every block, or None if none was found.

    The minimum-norm point p = A V of {A V: V >= 0, tr V = 1} satisfies A^T p >= |p|^2 1, so Y exists exactly
    when p is not 0. It is found by the Frank-Wolfe method with a line search; ones and the
    least-squares solution of A^T Y = 1 are tried first.
    """
    def lowest(y):
        value, vector, block = min(
            ((lambda e, q: (e[0], q[:, 0], b))(*np.linalg.eigh(np.tensordot(y, o, 1)))
             for b, o in enumerate(ops)), key=lambda t: t[0])
        return value, np.einsum("iab,a,b->i", ops[block], vector.conj(), vector).real

    m = len(ops[0])
    identity = np.concatenate([np.eye(o.shape[1]).ravel() for o in ops])
    flat = np.concatenate([o.reshape(m, -1) for o in ops], axis=1)
    system = np.vstack([flat.T.real, flat.T.imag])
    guess = np.linalg.lstsq(system, np.concatenate([identity, 0 * identity]), rcond=None)[0]
    size = max(np.linalg.norm(flat, axis=1).max(), 1e-300)
    for y in (guess, np.ones(m)):
        value, _ = lowest(y)
        if value > 1e-6 * np.linalg.norm(y) * size:
            return y / value
    p = np.sum([np.einsum("iaa->i", o).real for o in ops], axis=0) / sum(o.shape[1] for o in ops)
    for _ in range(2000):
        value, atom = lowest(p)
        if value > 0.5 * (p @ p) and value > 1e-6 * np.linalg.norm(p) * size:
            return p / value
        step = p - atom
        length = step @ step
        if length <= 1e-24 * size**2 or p @ p <= 1e-14 * size**2:
            return None
        p = p - np.clip(p @ step / length, 0.0, 1.0) * step
    return None


# ---------------------------------------------------------------------------- many, ill-conditioned

def _hermitian_basis(sizes) -> np.ndarray:
    """Orthonormal basis of the block-diagonal Hermitian matrices, shape (sum n^2, N, N): per block
    the diagonal, then the real, then the imaginary part of each pair (as in :func:`_features`)."""
    total, out = sum(sizes), []
    for n, start in zip(sizes, np.cumsum([0, *sizes])):
        rows, cols = (i + start for i in np.triu_indices(n, 1))
        e = np.zeros((n * n, total, total), complex)
        e[np.arange(n), start + np.arange(n), start + np.arange(n)] = 1
        pairs = np.arange(len(rows))
        for offset, value in ((n, math.sqrt(0.5)), (n + len(rows), 1j * math.sqrt(0.5))):
            e[offset + pairs, rows, cols] = value
            e[offset + pairs, cols, rows] = np.conj(value)
        out.append(e)
    return np.concatenate(out)


def _features(u: np.ndarray) -> np.ndarray:
    """Coefficients of u u^+ in :func:`_hermitian_basis`: u^+ W u = features . coefficients of W."""
    j, k = np.triu_indices(u.shape[-1], 1)
    pair = math.sqrt(2) * u[..., j] * u[..., k].conj()
    return np.concatenate([np.abs(u) ** 2, pair.real, pair.imag], axis=-1)


def _solve_psd(gram: np.ndarray, h: np.ndarray, sizes, size: float) -> np.ndarray:
    """Minimum of |A v - b|^2 over W = sum v_k E_k >= 0 from gram = A^T A, h = A^T b, size = |b|^2.

    E_k: :func:`_hermitian_basis` of blocks of the orders ``sizes``. A primal-dual interior-point
    method (S. Boyd and L. Vandenberghe, *Convex Optimization*, 2004, chapter 11): W Z = mu 1 is
    followed to mu = 0, Z = G v - h being the multiplier of W >= 0. It needs 10-20 steps whatever
    the condition of G, where :func:`psd_fit` can need 1e5, and it ends in the interior of the set
    of solutions: W has the largest rank that they allow. :func:`_psd_gap` bounds the error.
    """
    seen, scale = _congruence(gram, sizes)
    out = np.zeros(len(h))
    if not seen.any() or size <= 0:
        return out
    basis = _hermitian_basis(sizes)
    n, flat = basis.shape[1], basis.reshape(len(basis), -1)
    y = math.sqrt(size)
    # a coefficient that no datum sees has a unit row here and stays at 0; the tiny ridge keeps
    # the other directions that the data hardly see bounded
    g = np.where(np.outer(seen, seen), gram / np.outer(scale, scale), 0.0)
    g[np.diag_indices(len(g))] += np.where(seen, 1e-14, 1.0)
    h = np.where(seen, h / (scale * y), 0.0)

    def matrix(v):
        return np.tensordot(v, basis, 1)

    def vector(m):
        return (flat.conj() @ m.ravel()).real

    def room(m, dm):
        """Largest step that keeps m + step dm positive, at most 1."""
        inverse = np.linalg.inv(np.linalg.cholesky(m))
        lowest = np.linalg.eigvalsh(inverse @ dm @ inverse.conj().T)[0]
        return min(1.0, -0.995 / lowest) if lowest < 0 else 1.0

    w = z = np.eye(n, dtype=complex)
    v = vector(w)
    best = v, np.inf
    for _ in range(60):
        dual = g @ v - h - vector(z)
        mu = np.trace(w @ z).real / n
        error = 2 * n * mu + 2 * np.linalg.norm(dual) * np.linalg.norm(v)
        if error < best[1]:
            best = v, error
        if error < 1e-14 or error > 1e3 * best[1]:
            break
        try:
            inverse = np.linalg.inv(w)
            k = (flat.conj() @ (z @ basis @ inverse).reshape(len(basis), -1).T).real
            factor = cho_factor(g + (k + k.T) / 2)

            def step(target):
                dv = cho_solve(factor, target - dual)
                return dv, matrix(dv), matrix(g @ dv + dual)

            _, dw, dz = step(-vector(z))                                      # aim at mu = 0
            a = min(room(w, dw), room(z, dz))
            aim = mu * (np.trace((w + a * dw) @ (z + a * dz)).real / (n * mu)) ** 3
            second = dz @ dw @ inverse
            dv, dw, dz = step(vector(aim * inverse - z - (second + second.conj().T) / 2))
            a = min(room(w, dw), room(z, dz))
        except np.linalg.LinAlgError:                                         # rounding: at the end
            break
        v = v + a * dv
        w, z = matrix(v), z + a * dz
        z = (z + z.conj().T) / 2
    out[seen] = best[0][seen] * y / scale[seen]
    return out


def _congruence(gram: np.ndarray, sizes) -> tuple[np.ndarray, np.ndarray]:
    """(mask of the coefficients that the data see, their scales d_j d_k).

    W -> D W D with a diagonal D keeps W >= 0 and gives every state the same weight in the data. A
    state 1e-24 times weaker than the strongest one is rounding and counts as not seen.
    """
    power, seen, scale = np.sqrt(np.maximum(np.diag(gram), 0.0)), [], []
    states = [part[:math.isqrt(n)] for n, part in _by_block(power, sizes)]
    floor = 1e-24 * max((float(s.max()) for s in states), default=0.0)
    for s in states:
        d = np.sqrt(np.where(s > floor, s, 1.0))
        rows, cols = np.triu_indices(len(s), 1)
        pairs, both = d[rows] * d[cols], (s[rows] > floor) & (s[cols] > floor)
        scale += [d**2, pairs, pairs]
        seen += [s > floor, both, both]
    return np.concatenate(seen), np.concatenate(scale)


def _psd_gap(gram: np.ndarray, h: np.ndarray, sizes, size: float, v: np.ndarray) -> float:
    """How far |A v - b|^2 can be above its minimum over all W >= 0; inf if nothing is proved.

    Every u with G u - h >= 0 (as a matrix) gives the lower bound |b|^2 - u.G.u: it is the dual
    value of y = b - A u. Here u = v + mu t, where G t >= 1 and mu makes up for what v lacks. No t
    exists if some W >= 0 leaves the data unchanged; states that no datum sees are left out first.
    """
    seen, scale = _congruence(gram, sizes)
    if not seen.any() or size <= 0:
        return 0.0 if not v[seen].any() else np.inf
    orders = [int(part[:math.isqrt(n)].sum()) for n, part in _by_block(seen, sizes)]
    g = (gram / np.outer(scale, scale))[np.ix_(seen, seen)]
    h, v = (h / scale)[seen], (v * scale)[seen]
    orders = [n for n in orders if n]
    basis = [_hermitian_basis([n]) for n in orders]
    ends = np.cumsum([0, *(n * n for n in orders)])

    def lowest(u):
        return min(np.linalg.eigvalsh(np.tensordot(u[a:b], e, 1))[0]
                   for a, b, e in zip(ends, ends[1:], basis))

    rounding = 8 * len(g) * _EPS * np.linalg.norm(g)
    e, q = np.linalg.eigh(g)
    good = e > rounding
    rows = np.sqrt(e[good])[:, None] * q[:, good].T                            # A up to a rotation
    y = _strictly_positive([np.tensordot(rows[:, a:b], m, 1)
                            for a, b, m in zip(ends, ends[1:], basis)])
    if y is None:
        return np.inf
    t = q[:, good] @ (y / np.sqrt(e[good]))
    least = lowest(g @ t) - rounding * np.linalg.norm(t)
    if least <= 0:
        return np.inf
    lack = -lowest(g @ v - h) + rounding * np.linalg.norm(v) + 8 * _EPS * np.linalg.norm(h)
    u = v + max(lack, 0.0) / least * t
    terms = v @ g @ v, -2 * h @ v, u @ g @ u
    return max(float(sum(terms)), 0.0) + rounding * float(v @ v + u @ u) + 8 * _EPS * size


def _tangent(v: np.ndarray, sizes) -> np.ndarray:
    """Projector (on coefficient vectors) on the changes of W that keep the rank of each block."""
    out = np.eye(len(v))
    for (n, part), end in zip(_by_block(v, sizes), np.cumsum([k * k for k in sizes])):
        basis = _hermitian_basis([math.isqrt(n)])
        e, q = np.linalg.eigh(np.tensordot(part, basis, 1))
        empty = q[:, e <= 1e-6 * max(e[-1], 0.0)]
        outside = empty @ empty.conj().T
        lost = basis.reshape(n, -1).conj() @ (outside @ basis @ outside).reshape(n, -1).T
        out[end - n:end, end - n:end] -= lost.real
    return out


def _by_block(v: np.ndarray, sizes) -> list[tuple[int, np.ndarray]]:
    """(number, coefficients) of each block of order n: n^2 numbers."""
    ends = np.cumsum([0, *(n * n for n in sizes)])
    return [(int(b - a), v[a:b]) for a, b in zip(ends, ends[1:])]
