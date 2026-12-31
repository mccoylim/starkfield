# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Private rotation helpers for ``symmetry`` and ``field``: O(3), SU(2) and Wigner D.

Matrices on a multiplet use the basis |J M> with M = -J..J ascending (Condon-Shortley).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import sparse

PAULI = (
    np.array([[0, 1], [1, 0]], complex),
    np.array([[0, -1j], [1j, 0]], complex),
    np.array([[1, 0], [0, -1]], complex),
)


def projections(j: float) -> np.ndarray:
    """M = -j, -j+1, ..., j."""
    return np.arange(int(round(2 * j)) + 1) - j


@lru_cache(maxsize=None)
def spin_matrices(j: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Jx, Jy, Jz with <M+1|J+|M> = sqrt((j-M)(j+M+1))."""
    m = projections(j)
    jp = np.diag(np.sqrt((j - m[:-1]) * (j + m[:-1] + 1)), -1).astype(complex)
    return (jp + jp.T) / 2, (jp - jp.T) / 2j, np.diag(m).astype(complex)


def rotation_matrix(axis, angle: float) -> np.ndarray:
    """Active O(3) rotation by ``angle`` (radians) about ``axis`` (Rodrigues formula)."""
    n = np.asarray(axis, float)
    n = n / np.linalg.norm(n)
    cross = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    return np.eye(3) * np.cos(angle) + np.sin(angle) * cross + (1 - np.cos(angle)) * np.outer(n, n)


def euler_matrix(alpha: float, beta: float, gamma: float) -> np.ndarray:
    """R = Rz(alpha) Ry(beta) Rz(gamma), the active z-y-z convention."""
    z, y = (0, 0, 1), (0, 1, 0)
    return rotation_matrix(z, alpha) @ rotation_matrix(y, beta) @ rotation_matrix(z, gamma)


def su2_from_rotation(r: np.ndarray) -> np.ndarray:
    """One of the two SU(2) matrices u = w - i (x sx + y sy + z sz) of a proper rotation."""
    t = np.trace(r)
    # Shepperd's method: build the quaternion from its largest component
    squares = np.array([1 + t, *(1 + 2 * np.diag(r) - t)]) / 4
    i = int(np.argmax(squares))
    q = np.empty(4)
    q[i] = np.sqrt(squares[i])
    anti = (r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1])
    sym = {(1, 2): r[0, 1] + r[1, 0], (1, 3): r[0, 2] + r[2, 0], (2, 3): r[1, 2] + r[2, 1]}
    for j in range(4):
        if j != i:
            pair = (min(i, j), max(i, j))
            q[j] = (anti[pair[1] - 1] if pair[0] == 0 else sym[pair]) / (4 * q[i])
    q /= np.linalg.norm(q)
    return q[0] * np.eye(2) - 1j * sum(c * s for c, s in zip(q[1:], PAULI))


@np.errstate(under="ignore")         # some packages (dieke) make numpy raise on underflow
def wigner_d_su2(j: float, u: np.ndarray) -> np.ndarray:
    """D^j(u) = exp(-i theta n.J) for u = exp(-i theta n.sigma/2), theta in [0, 2 pi]."""
    w = np.trace(u).real / 2
    v = np.array([(0.5j * np.trace(s @ u)).real for s in PAULI])
    norm = np.linalg.norm(v)
    theta = 2 * np.arctan2(norm, w)
    n = v / norm if norm > 1e-12 else np.array([0.0, 0.0, 1.0])
    generator = sum(c * s for c, s in zip(n, spin_matrices(j)))
    _, vectors = np.linalg.eigh(generator)  # eigenvalues are exactly -j..j, ascending
    return (vectors * np.exp(-1j * theta * projections(j))) @ vectors.conj().T


def wigner_d_rotation(k: int, r: np.ndarray) -> np.ndarray:
    """D^k of a proper rotation matrix (integer k)."""
    return wigner_d_su2(k, su2_from_rotation(r))


def time_reversal_matrix(j: float) -> np.ndarray:
    """T with Theta v = T conj(v), from Theta|j M> = (-1)^(j-M) |j -M>."""
    m = projections(j)
    signs = (-1.0) ** np.round(j - m).astype(int)
    return np.fliplr(np.eye(len(m))) * signs  # column M has its entry in row -M


def block_diagonal(blocks) -> sparse.csr_matrix:
    """Sparse matrix with the given dense blocks on its diagonal. (scipy 1.20 returns a sparse array
    instead if all blocks are dense.)"""
    return sparse.block_diag([sparse.csr_matrix(b) for b in blocks], format="csr")
