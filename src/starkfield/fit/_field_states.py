# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""States of an ion in a magnetic field, for :mod:`starkfield.fit.infield`.

The Zeeman, exchange and diamagnetic terms act inside the multiplets of a transition, all other
states in second order (van Vleck). The nuclear terms follow, between the states in the field of a
few neighbouring levels. Parameters are changed by first-order perturbation theory.

With an exchange field, the "field" F is the 6-vector (B, B_ex) with three operators each, else B.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from scipy import constants as sc

from ..constants import C_SI, E_SI, G_S, GHZ, H_SI, MU_B
from ..hamiltonian import Hamiltonian
from ..hyperfine import Isotope, _couplings
from ..magnetism import g_tensor, zeeman_operators

#: e^2 / (12 m_e) in cm^-1 T^-2 angstrom^-2.
_DIAMAGNETIC = E_SI**2 / (12 * sc.m_e) * 1e-20 / (H_SI * C_SI * 100)
_TENSOR = {"Pxx": (0, 0), "Pyy": (1, 1), "Pzz": (2, 2), "Pxy": (0, 1), "Pxz": (0, 2), "Pyz": (1, 2)}


@dataclass(eq=False)
class _Manifold:
    """Zero-field states |p> of some multiplets, and H(F) between them (cm^-1).

    H(F) = H0 + sum_a F_a Z_a + sum_ab F_a F_b H2_ab; ``ranks[i]`` are the positions of the states
    of level i. ``rest``: the other states |q>, with their distances ``gap`` = E_p - E_q, the
    couplings ``across`` = <q|Z_a|p> and ``mixed`` = across / gap. ``error``: weight of other
    multiplets that the field mixes in, per T^2; inf if one of them is degenerate with a |p>.
    """

    vectors: np.ndarray
    H0: np.ndarray
    Z: np.ndarray
    H2: np.ndarray
    ranks: list
    rest: np.ndarray
    gap: np.ndarray
    across: np.ndarray
    mixed: np.ndarray
    error: float

    def group(self, levels) -> tuple[np.ndarray, float]:
        """Zero-field states of these levels in the basis |p>, and their mean energy.

        The basis inside the group is the one closest to the vectors |p>, so that it changes
        smoothly with the parameters.
        """
        ranks = self.positions(levels)
        e, v = np.linalg.eigh(self.H0)
        u, _, wh = np.linalg.svd(v[np.ix_(ranks, ranks)])
        return v[:, ranks] @ (u @ wh).conj().T, float(e[ranks].mean())

    def positions(self, levels) -> np.ndarray:
        if levels is None:
            return np.arange(len(self.H0))
        if max(levels) >= len(self.ranks):
            raise ValueError(f"level {max(levels)} does not exist: the manifold has only "
                             f"{len(self.ranks)} levels")
        return np.concatenate([self.ranks[i] for i in levels])

    def in_field(self, F: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Energies (n_B, m), eigenvectors (n_B, m, m) and H(F) - H0 at the fields F (n_B, 3), or
        (n_B, 6) with the exchange field in the last three."""
        m, n = len(self.H0), F.shape[1]
        square = (F[:, :, None] * F[:, None, :]).reshape(len(F), n * n)
        h = (F @ self.Z.reshape(n, -1) + square @ self.H2.reshape(n * n, -1)).reshape(-1, m, m)
        return *np.linalg.eigh(self.H0 + h), h


class _ZeroField:
    """Zero-field solution of one parameter set, and its manifolds."""

    def __init__(self, model: _Ion, scheme, values: dict):
        self.model, self.scheme = model, scheme
        across, along = (zeeman_operators(model.ion, values[n]) for n in ("k_perp", "k_par"))
        self.moments = [*across[:2], along[2]]                               # -mu_a / mu_B
        self.operators = self.moments          # of F: those of B, then those of B_ex if there is one
        if model.exchange_varies or any(v for n, v in values.items() if ".exchange_" in n):
            self.operators = self.moments + (
                self.moments if model.exchange == "moment"
                else [G_S * model.ion.operator("S" + a) for a in "xyz"])
        self.states = scheme.states
        self.manifolds = {key: self._manifold(key) for key in model.keys}

    def _manifold(self, key) -> _Manifold:
        scheme, starts = self.scheme, np.r_[0, np.cumsum(self.scheme.degeneracy)]
        labels = key if isinstance(key, tuple) else (key,)
        levels = (np.arange(len(scheme)) if key is None else
                  np.unique(np.concatenate([scheme.multiplet(n).indices for n in labels])))
        inside = np.concatenate([np.arange(starts[i], starts[i + 1]) for i in levels])
        outside = np.setdiff1d(np.arange(len(self.states)), inside)
        v, rest = scheme.vectors[:, inside], scheme.vectors[:, outside]
        images = np.array([MU_B * (m @ v) for m in self.operators])
        across = rest.conj().T @ images                                       # <q|Z_a|p>
        gap = self.states[inside] - self.states[outside][:, None]
        near = np.abs(gap) < 1e-6
        gap = np.where(near, np.inf, gap)
        mixed = across / gap
        h2 = _symmetric_product(mixed, across) / 2
        h2[:3, :3] -= self._diamagnetic(v, v)                      # of the applied field only
        lost = np.any(np.abs(across[:, near]) > 1e-6 * MU_B)
        error = np.inf if lost else float(np.max(np.sum(np.abs(mixed) ** 2, axis=1), initial=0.0))
        sizes = np.r_[0, np.cumsum(scheme.degeneracy[levels])]
        ranks = [np.arange(a, b) for a, b in zip(sizes, sizes[1:])]
        return _Manifold(v, np.diag(self.states[inside]), v.conj().T @ images, h2, ranks, rest,
                         gap, across, mixed, error)

    def _diamagnetic(self, bra, ket) -> np.ndarray:
        """Matrices of the diamagnetic term for each B_a B_b."""
        return _DIAMAGNETIC * self.model.r2 * np.array(
            [[bra.conj().T @ (q @ ket) for q in row] for row in self.model.quadrupole])

    def moved(self, name: str, steps) -> list[_ZeroField]:
        """The same for parameter ``name`` changed by each of ``steps``, by first-order
        perturbation theory: states, H0, Z and H2 are linear in the step.

        The error is of second order in the step and cancels in a central difference.
        """
        operator = self.model.hamiltonian.operator(name)
        slopes = {key: self._slopes(m, operator) for key, m in self.manifolds.items()}
        out = []
        for step in steps:
            new = object.__new__(_ZeroField)
            new.__dict__ = dict(self.__dict__, manifolds={
                key: replace(m, **{n: getattr(m, n) + step * d for n, d in slopes[key].items()})
                for key, m in self.manifolds.items()})
            out.append(new)
        return out

    def _slopes(self, m: _Manifold, operator) -> dict[str, np.ndarray]:
        """Derivatives of a manifold with respect to the factor of ``operator`` in H.

        |p> changes by sum_q |q> T_qp and |q> by -sum_p |p> T_qp*, T = <q|O|p>/(E_p - E_q). The
        matrix ``mixed`` = X solves X H_pp - H_qq X = <q|Z|p>, which gives its derivative.
        """
        image, rest = operator @ m.vectors, m.rest.conj().T
        h0, t = m.vectors.conj().T @ image, (rest @ image) / m.gap
        v = m.rest @ t
        images = [MU_B * (operator_a @ v) for operator_a in self.operators]
        z = np.array([m.vectors.conj().T @ i for i in images])
        across = np.array([rest @ i - t @ za for i, za in zip(images, m.Z)])
        mixed = np.array([da - x @ h0 + rest @ (operator @ (m.rest @ x))
                          for da, x in zip(across, m.mixed)]) / m.gap
        h2 = (_symmetric_product(mixed, m.across) + _symmetric_product(m.mixed, across)) / 2
        if self.model.r2:
            dia = self._diamagnetic(m.vectors, v)
            h2[:3, :3] = h2[:3, :3] - dia - dia.conj().transpose(0, 1, 3, 2)
        return {"vectors": v, "H0": h0, "Z": z + z.conj().transpose(0, 2, 1), "H2": h2}

    def g_value(self, datum) -> float:
        """|g| for a ``GValue``."""
        manifold = self.manifolds[datum.level[0]]
        states, _ = manifold.group(datum.level[1])
        if states.shape[1] != 2:
            raise ValueError(f"g value of {datum.level}: the level is not a doublet")
        zeeman = manifold.Z[:3] / MU_B                     # of the applied field, without exchange
        return g_tensor(states.conj().T @ zeeman @ states).along(datum.direction)

    def gap(self, datum) -> float:
        """Energy difference for a ``Gap``."""
        low, high = (self.manifolds[m].group(i)[1] for m, i in (datum.lower, datum.upper))
        return high - low


def _symmetric_product(x, y) -> np.ndarray:
    """x_a^+ y_b + y_a^+ x_b for all a, b."""
    return np.array([[xa.conj().T @ yb + ya.conj().T @ xb for xb, yb in zip(x, y)]
                     for xa, ya in zip(x, y)])


class _Ion:
    """Everything about the ion that does not depend on the parameters."""

    def __init__(self, hamiltonian: Hamiltonian, keys, r2: float, species, neighbours: int,
                 exchange: str, exchange_varies: bool):
        self.hamiltonian, self.ion, self.keys, self.r2 = hamiltonian, hamiltonian.ion, keys, r2
        self.species, self.neighbours = species, neighbours
        self.exchange, self.exchange_varies = exchange, exchange_varies
        self.quadrupole = _cartesian_quadrupole(self.ion)
        self._nuclei: dict = {}

    def solve(self, values: dict) -> _ZeroField:
        known = self.hamiltonian._known
        scheme = self.hamiltonian.solve({n: v for n, v in values.items() if n in known})
        return _ZeroField(self, scheme, values)

    def nuclear(self, nucleus: Isotope, values: dict, scheme):
        """Couplings (GHz) of :mod:`starkfield.hyperfine` for the parameters of this isotope."""
        p = {n.split(".")[1]: v for n, v in values.items() if n.startswith(nucleus.name + ".")}
        key = (nucleus.name, *sorted(i for i in p.items() if i[0] not in ("abundance", "shift")))
        if key not in self._nuclei:
            tensor = np.zeros((3, 3))
            for n, (a, b) in _TENSOR.items():
                tensor[a, b] = tensor[b, a] = p[n]
            if len(self._nuclei) > 20:
                self._nuclei.clear()
            self._nuclei[key] = _couplings(scheme, nucleus, r3=p.get("r3"), kappa=p["kappa"],
                                           R_Q=p["R_Q"], lattice=tensor)
        return self._nuclei[key]


def _cartesian_quadrupole(ion) -> list:
    """[[sum_i (3 r_a r_b - delta_ab)/2]] for unit vectors r_i, from the tensors C^2_q (sparse)."""
    c = {q: ion.C(2, q) for q in range(-2, 3)}
    s = math.sqrt(3 / 8)
    twofold = s * (c[2] + c[-2])                                              # 3 (x^2 - y^2) / 4
    xx, yy = twofold - c[0] / 2, -twofold - c[0] / 2
    xy = -1j * s * (c[2] - c[-2])
    xz, yz = s * (c[-1] - c[1]), 1j * s * (c[1] + c[-1])
    return [[xx, xy, xz], [xy, yy, yz], [xz, yz, c[0]]]


@dataclass(eq=False)
class _Side:
    """States on one side of a transition: energies (n_B, n) (cm^-1), coefficients (n_B, m, d_I, n)
    in the basis |p> x |m_I>, overlaps (n_B, n_group, d_I, n) with the group, mean energy of the
    group, and the electronic energies (n_B, rest) of the manifold that are not among them.
    ``magnetic`` : (n_B, n) mean value of the field terms (applied and exchange) of the electrons
    in each state, or 0."""

    energies: np.ndarray
    states: np.ndarray
    overlap: np.ndarray
    centre: float
    rest: np.ndarray
    magnetic: np.ndarray


def _electronuclear(ion: _Ion, zero: _ZeroField, key, levels, B, nucleus: Isotope, values,
                    magnetic: bool) -> _Side:
    """Electronic states in the field, then the nuclear terms between those near the group.

    B : (n_B, 3), or (n_B, 6) with the exchange field, which does not act on the nuclei."""
    manifold = zero.manifolds[key]
    reference, centre = manifold.group(levels)
    e, v, field_terms = manifold.in_field(B)
    d = round(2 * nucleus.I) + 1
    if d == 1:
        near, states = np.arange(e.shape[1]), v[:, :, None, :]
        energies = e
    else:
        last = len(manifold.ranks) - 1
        lo, hi = (0, last) if levels is None else (max(min(levels) - ion.neighbours, 0),
                                                   min(max(levels) + ion.neighbours, last))
        near = manifold.positions(range(lo, hi + 1))
        c = ion.nuclear(nucleus, values, zero.scheme)
        inner = v[:, :, near]
        n = len(near)
        h = np.zeros((len(B), n, d, n, d), complex)
        for electron, nuclear in c.terms:
            part = manifold.vectors.conj().T @ (electron @ manifold.vectors)
            h += np.multiply.outer(inner.conj().transpose(0, 2, 1) @ part @ inner,
                                   nuclear).transpose(0, 1, 3, 2, 4)
        own = c.nuclear + np.tensordot(B[:, :3], c.nuclear_zeeman, 1)         # (n_B, d, d)
        i = np.arange(n)
        h[:, i, :, i, :] += own
        h = h.reshape(len(B), n * d, n * d) * GHZ
        i = np.arange(n * d)
        h[:, i, i] += np.repeat(e[:, near], d, axis=1)
        energies, w = np.linalg.eigh(h)
        states = (inner @ w.reshape(len(B), n, -1)).reshape(len(B), -1, d, n * d)
    overlap = np.tensordot(reference.conj(), states, (0, 1)).transpose(1, 0, 2, 3)
    mean = np.zeros((len(B), energies.shape[1]))   # zeros: a zero strain may move in a derivative
    if magnetic:
        c = states.reshape(len(B), len(manifold.H0), -1)
        mean = np.sum(c.conj() * (field_terms @ c), axis=1).real.reshape(len(B), d, -1).sum(axis=1)
    return _Side(energies, states, overlap, centre, np.delete(e, near, axis=1), mean)
