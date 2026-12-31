# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Spin-dependent ("relativistic") one-electron crystal-field operators.

The ordinary crystal field acts on the orbital motion only. Relativistic corrections add terms

    sum_i w^(1 kappa)K_Q(i),

spin rank 1 and orbital rank kappa coupled to rank K (B. G. Wybourne, J. Chem. Phys. 43, 4506
(1965), 10.1063/1.1696724). Spin is odd under time reversal, so kappa must be odd.

Two-electron terms such as the spin-correlated crystal field, sum_i s_i.S C^K_Q(i) (B. R. Judd,
Phys. Rev. Lett. 39, 242 (1977), 10.1103/PhysRevLett.39.242), are not included.

>>> from starkfield import Hamiltonian, Ion
>>> yb = Ion("Yb3+")
>>> operators = spin_dependent_operators(yb, "D2d")
>>> list(operators)
['W12_0', 'W32_0', 'W34_0', 'W34_4', 'W54_0', 'W54_4', 'W56_0', 'W56_4']
>>> h = Hamiltonian(yb, "D2d", extra=operators)
>>> h.solve({"zeta": 2900.0, "B20": 200.0, "W12_0": 15.0}).degeneracy.tolist()
[2, 2, 2, 2, 2, 2, 2]
"""
from __future__ import annotations

from math import sqrt

import numpy as np
from scipy import sparse

from .angular import wigner3j
from .symmetry import PointGroup, _rank_columns, _rref

__all__ = ["spin_dependent_operators"]


def _invariants(group: PointGroup, rank: int) -> tuple[np.ndarray, list[int]]:
    """Invariant parity-even fields of any rank, as in ``PointGroup.invariants``.

    The operators are even under inversion for every K, unlike the r^K C^K of a potential.
    """
    projector = sum(np.linalg.det(g) ** rank * group._field_action(rank, g)
                    for g in group.operations) / group.order
    u, s, _ = np.linalg.svd(projector)
    return _rref(u[:, s > 0.5].T)


def _norm(l: int, rank: int) -> float:
    """Frobenius norm of C^rank_q (x) 1_spin for one electron, the same for every q.

    C^K vanishes inside a shell for odd K; there the norm of C^2 is used.
    """
    k = 2 if rank % 2 else rank
    return sqrt(2 / (2 * k + 1)) * (2 * l + 1) * abs(wigner3j(l, k, l, 0, 0, 0))


def spin_dependent_operators(ion, group: PointGroup | str | None = None,
                             ranks=(2, 4, 6)) -> dict[str, sparse.csr_matrix]:
    """Group-invariant, Hermitian, time-even operators sum_i w^(1 kappa)K_Q(i), kappa odd.

    Returns ``{"W<kappa><K>_<Q>": matrix}`` (suffix "i" for an imaginary part) for
    ``Hamiltonian(..., extra=...)``. With T_Q the tensor component, scaled as below,

        W_Q = T_Q + (-1)^Q T_-Q,   W_Qi = i (T_Q - (-1)^Q T_-Q),   W_0 = T_0,

    the same form as the operators of B^K_Q. Where the group ties several Q (cubic groups) the
    operator is the invariant combination, named after its first component. T has the one-electron
    Frobenius norm of C^K, so that the coefficients in cm^-1 compare with B^K_Q. For even K > 0 the
    two norms are also equal in the full basis of l^n, but not in one term or multiplet.

    In terms of ``ion.W(1, kappa, K, Q)``, the w^(1 kappa)K_Q in Judd's normalisation
    (<s l||w^(1 kappa)||s l> = sqrt(3 (2 kappa + 1)), one-electron norm 1), T = N w for even K:

        ======  =======  =======  =======
        N       K = 2    K = 4    K = 6
        ======  =======  =======  =======
        d       0.7559   0.5634
        f       0.8641   0.5318   0.5010
        ======  =======  =======  =======

    A term sum_Q b_Q w_Q of the literature in this normalisation, with b_-Q = (-1)^Q b_Q*,
    therefore has the coefficients Re b_Q / N of W_Q and Im b_Q / N of W_Qi, Q >= 0. For odd K,
    T = i N w with the N of K = 2.

    ranks : the values of K. The default leaves out K = 0, which is the spin-orbit operator
        (W10_0 is proportional to ``zeta``), and odd K, for which no C^K exists in a shell. Inside
        one J multiplet the operators of one even K are all proportional to C^K and those of odd K
        vanish; they are independent of the ordinary field only if several multiplets are fitted.
    """
    group = "C1" if group is None else group
    group = PointGroup(group) if isinstance(group, str) else group
    out = {}
    for rank in ranks:
        if not (np.isfinite(rank) and rank == int(rank) and rank >= 0):
            raise ValueError(f"ranks must be non-negative integers, not {rank!r}")
        rank = int(rank)
        rows, pivots = _invariants(group, rank)
        columns = _rank_columns(rank)
        # w_Q^+ = (-1)^(K + Q) w_-Q for odd kappa: a factor i makes odd K Hermitian
        scale = _norm(ion.l, rank) * (1j if rank % 2 else 1)
        for kappa in range(max(1, rank - 1), min(rank + 1, 2 * ion.l) + 1):
            if kappa % 2 == 0:
                continue
            for row, pivot in zip(rows, pivots):
                q, imag = columns[pivot]
                total = sum(c * _component(ion, kappa, rank, *columns[j])
                            for j, c in enumerate(row) if c)
                name = f"W{kappa}{rank}_{q}{'i' if imag else ''}"
                out[name] = (scale * total).tocsr()
    return out


def _component(ion, kappa: int, rank: int, q: int, imag: bool):
    """w_Q + (-1)^Q w_-Q or i (w_Q - (-1)^Q w_-Q)."""
    w = ion.W(1, kappa, rank, q)
    if q == 0:
        return w
    partner = (-1) ** q * ion.W(1, kappa, rank, -q)
    return 1j * (w - partner) if imag else w + partner
