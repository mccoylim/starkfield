# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
r"""The Hamiltonian solved once at one set of parameters, for all data sets of :mod:`.data`.

Zero field: energies and states of the whole basis. Their parameter derivatives are first-order
perturbation theory: dE_n = <n|dH|n> (mean over equal states) and |dn> = sum_m |m> X_mn with
X_mn = <m|dH|n>/(E_n - E_m), zero between equal states. Every quantity used here is a sum over
whole sets of equal states, so it does not depend on the basis chosen inside them.

In a field (:class:`Low`) the states up to a cut above the ground state, placed in a gap between the
levels, are diagonalised and all others act in second order,

    H(B) = E + mu_B B.Z - mu_B^2 sum_ab B_a B_b T_ab,   Z = k L + g_s S,
    T_ab = sum_q Z_a|q><q|Z_b/(E_q - E)          (q above the cut),

and the moment is -<dH/d(mu_B B)>.  The third-order terms left out are of the order
(mu_B B)^3/cut^2, for a cut of 3000 cm^-1 and 10 T about 1e-5 cm^-1.  In T_ab between two states
p, p' of different energy the term is the mean of the two with E = E_p and with E = E_p', which
differs from the exact second order by about (E_p - E_p')/(E_q - E_p) of this already small term;
diagonal terms are exact.

Where a free parameter splits a set of equal states (all states at zero crystal field, a quartet
at a cubic point of a lower group) no derivative exists, and a fit that starts there would see
none. The model is then taken at parameters moved by 1e-8 cm^-1, or by 1000 times the rounding of
the energies if that is more (``moved``): too little to change a value, enough to separate the
states.
"""
from __future__ import annotations

from copy import copy
from functools import cached_property, lru_cache

import numpy as np

from ..constants import K_B, MU_B
from ..levels import equal_groups, rounding
from ..magnetism import zeeman_operators

_CHUNK = 256                 # field points contracted at once
_KEEP = 2_000_000            # largest number of eigenvector components kept for the derivative
_APART, _FURTHER = 50.0, 500.0       # cm^-1, see Model.low
_NUDGE = 1e-8                # cm^-1: how far parameters are moved off an exact degeneracy


class Model:
    """Levels and states of ``hamiltonian`` at ``params``; ``names``: the parameters that vary.

    scheme : the :class:`~starkfield.levels.LevelScheme` with eigenvectors. energies, vectors :
    one energy (cm^-1) and one column per state. group : number of the set of equal states of
    every state. ion, k : as given.
    """

    def __init__(self, hamiltonian, params, names, k: float = 1.0):
        self.hamiltonian, self.ion, self.names, self.k = hamiltonian, hamiltonian.ion, names, k
        self._solve(params)
        self.moved, self.noted = self._split(), False      # noted: a data set has said so
        if self.moved:
            step = max(_NUDGE, 1e3 * rounding(self.energies))
            self._solve(dict(params) | {n: params.get(n, 0.0) + step for n in names})
        self._low: dict = {}
        self._dE: list = []                 # dE once it is asked for, shared with the copy of low

    def _solve(self, params) -> None:
        self.params = dict(params)
        self.scheme = self.hamiltonian.solve(params, k=self.k)
        self.energies, self.vectors = self.scheme.states, self.scheme.vectors
        self.group = equal_groups(self.energies)

    def _split(self) -> bool:
        """True if a free parameter splits a set of equal states."""
        count = np.bincount(self.group)
        pair = 2 if self.ion.n % 2 else 1        # a Kramers pair: no crystal field splits it
        sets = [np.flatnonzero(self.group == g) for g in np.flatnonzero(count > pair)]
        if not sets:
            return False
        columns = np.concatenate(sets)
        ends = np.cumsum([0, *map(len, sets)])
        for name in self.names:
            image = self.apply(name, self.vectors[:, columns])
            limit = 1e-6 * np.abs(image).max(initial=0.0)
            for states, a, b in zip(sets, ends, ends[1:]):
                block = self.vectors[:, states].conj().T @ image[:, a:b]
                block -= np.trace(block) / len(states) * np.eye(len(states))
                if np.abs(block).max() > limit:
                    return True
        return False

    def apply(self, name: str, states: np.ndarray) -> np.ndarray:
        """dH/dp applied to vectors in the basis of the ion."""
        return self.hamiltonian.operator(name) @ states

    def operator(self, op, columns=slice(None)) -> np.ndarray:
        """<m|op|n> for all states m and the states n of ``columns``."""
        return self.vectors.conj().T @ (op @ self.vectors[:, columns])

    @property
    def dE(self) -> np.ndarray:
        """dE/dp of every state, shape (p, n)."""
        if not self._dE:
            v = self.vectors
            count = np.bincount(self.group)
            rows = [np.bincount(self.group,
                                np.einsum("ij,ij->j", v.conj(), self.apply(p, v)).real) / count
                    for p in self.names]
            self._dE.append(np.array(rows).reshape(len(self.names), len(count))[:, self.group])
        return self._dE[0]

    def mix(self, columns: np.ndarray) -> np.ndarray:
        """X_mn = d<m|n>/dp for the states n of ``columns``, shape (p, all states, columns)."""
        gap = self.energies[columns][None, :] - self.energies[:, None]
        apart = self.group[:, None] != self.group[columns][None, :]
        inverse = np.divide(1.0, gap, out=np.zeros_like(gap), where=apart)
        v = self.vectors
        return np.array([v.conj().T @ self.apply(p, v[:, columns]) * inverse for p in self.names]
                        ).reshape(len(self.names), len(v.T), len(columns))

    def populations(self, T: float, ensemble=None) -> tuple[np.ndarray, np.ndarray]:
        """(Boltzmann population, its derivative (p, n)) of every state, shared by ``ensemble``
        (a mask; default all states; zeros for an empty one)."""
        inside = np.ones(len(self.energies), bool) if ensemble is None else ensemble
        if not inside.any():
            return np.zeros(len(self.energies)), np.zeros_like(self.dE)
        p = np.where(inside, np.exp(-(self.energies - self.energies[inside].min()) / (K_B * T)
                                    * inside), 0.0)
        p = p / p.sum()
        return p, -p * (self.dE - (self.dE @ p)[:, None]) / (K_B * T)

    def low(self, cut: float) -> Low:
        """The states up to about ``cut`` cm^-1 above the ground state, see :class:`Low`. Second
        order fails between two states close to each other, one on each side of the cut. So it
        goes to the first gap of ``_APART`` at or above ``cut``; without one within ``_FURTHER``,
        to the widest gap there."""
        above = np.sort(self.energies - self.energies.min())
        first = int(np.searchsorted(above, cut, side="right"))
        last = int(np.searchsorted(above, cut + _FURTHER, side="right"))
        gaps = np.append(above, np.inf)[first:last + 1] - above[first - 1:last]
        wide = np.flatnonzero(gaps >= _APART)
        count = first + int(wide[0] if len(wide) else gaps.argmax())
        index = np.flatnonzero(self.energies - self.energies.min() <= above[count - 1])
        if len(index) not in self._low:
            # Low gets a copy without this cache: a way back to ``self`` would be a cycle, which
            # holds the eigenvectors (64 MB for 2000 states) until the garbage collector runs
            model = copy(self)
            model._low = {}
            self._low[len(index)] = Low(model, index)
        return self._low[len(index)]


@lru_cache(maxsize=32)
def _moments(ion, k: float) -> list:
    return zeeman_operators(ion, k)


class Low:
    """The lowest states in a magnetic field, with all others in second order (module docstring).

    E : their energies from the ground state. Z : (3, P, P) matrices of k L_a + g_s S_a.
    T : (3, 3, P, P). index : their numbers among all states. ``dE``, ``dZ``, ``dT``: derivatives,
    leading axis the parameters.
    """

    def __init__(self, model: Model, index: np.ndarray):
        self.model, self.index = model, index
        self._solved: dict = {}             # (fields, directions) -> (size, field states), see moment
        ion = model.ion
        self.E = model.energies[index] - model.energies.min()
        self._moment = _moments(ion, model.k)
        self.U = np.array([model.operator(z, index) for z in self._moment])     # (3, n, P)
        self.Z = self.U[:, index, :]
        outside = np.ones(len(model.energies), bool)
        outside[index] = False
        self.complete = not outside.any()
        if self.complete:
            self.T = np.zeros((3, 3, len(index), len(index)), complex)
            return
        gap = model.energies[:, None] - model.energies[index][None, :]
        inverse = np.divide(1.0, gap, out=np.zeros_like(gap),
                            where=outside[:, None] & (gap != 0))
        self.r = self.U * inverse                                               # R(E_p) Z_a|p>
        self.T = np.array([[(ra.conj().T @ ub + ua.conj().T @ rb) / 2
                            for ub, rb in zip(self.U, self.r)]
                           for ua, ra in zip(self.U, self.r)])

    @property
    def dE(self) -> np.ndarray:
        return self.model.dE[:, self.index]

    @cached_property
    def _mix(self) -> np.ndarray:
        return self.model.mix(self.index)

    @cached_property
    def dZ(self) -> np.ndarray:
        """(p, 3, P, P)."""
        half = np.array([[u.conj().T @ x for u in self.U] for x in self._mix])
        half = half.reshape(len(self._mix), *self.Z.shape)
        return half + half.conj().swapaxes(-1, -2)

    @cached_property
    def dT(self) -> np.ndarray:
        """(p, 3, 3, P, P), the derivative of the Schrieffer-Wolff form of T."""
        model, v = self.model, self.model.vectors
        out = np.zeros((len(model.names), *self.T.shape), complex)
        if self.complete:
            return out
        vr = [v @ r for r in self.r]
        y = [[v.conj().T @ (z @ w) for w in vr] for z in self._moment]
        rr = [[a.conj().T @ b for b in self.r] for a in self.r]
        for i, name in enumerate(model.names):
            x = self._mix[i]
            hr = [model.apply(name, w) for w in vr]
            d = self.dE[i]
            mean = (d[:, None] + d[None, :]) / 2
            turned = [x.conj().T @ r for r in self.r]                    # <dk| r_b>
            for a in range(3):
                for b in range(3):
                    out[i, a, b] = (x.conj().T @ y[a][b] + (x.conj().T @ y[b][a]).conj().T
                                    - (vr[a].conj().T @ hr[b] - mean * rr[a][b])
                                    - self.Z[a] @ turned[b] - turned[a].conj().T @ self.Z[b])
        return out

    # ------------------------------------------------------------ in a field
    def hamiltonian(self, B: np.ndarray) -> np.ndarray:
        """H(B) for fields (F, 3) in tesla, shape (F, P, P)."""
        out = MU_B * np.tensordot(B, self.Z, 1)
        if not self.complete:
            out = out - MU_B**2 * np.einsum("fa,fb,abij->fij", B, B, self.T, optimize=True)
        return out + np.diag(self.E)

    def dhamiltonian(self, B: np.ndarray) -> np.ndarray:
        """dH(B)/dp for one field (3,), shape (p, P, P)."""
        out = MU_B * np.einsum("a,paij->pij", B, self.dZ) + 0j
        if not self.complete:
            out -= MU_B**2 * np.einsum("a,b,pabij->pij", B, B, self.dT, optimize=True)
        out[:, np.arange(len(self.E)), np.arange(len(self.E))] += self.dE
        return out

    def moment(self, strength: np.ndarray, directions: np.ndarray, weights: np.ndarray,
               T: np.ndarray, derivative: bool = False, wanted: np.ndarray | None = None):
        """(sum_d w_d M(B n_d).n_d in mu_B per ion, its derivative or None): the average over the
        ``directions`` (d, 3) with ``weights``, for the field strengths (b,) in tesla and the
        temperatures T (t,). Shapes (t, b) and (t, b, p). wanted : mask (t, b) of the points to
        calculate, the others are 0.

        Every field is diagonalised once for all temperatures, and once for the value and the
        derivative of the same grid, also with other data sets (their own fields) in between."""
        P, p = len(self.E), len(self.model.names)
        value = np.zeros((len(T), len(strength)))
        slope = np.zeros((*value.shape, p)) if derivative else None
        step = max(1, _CHUNK // len(directions))
        blocks = [(slice(i, i + step), slice(j, j + _CHUNK))
                  for i in range(0, len(strength), step)
                  for j in range(0, len(directions), _CHUNK)]
        along = np.tensordot(directions, self.Z, 1)                             # (d, P, P)
        pairs = (directions[:, :, None] * directions[:, None, :]).reshape(-1, 9)
        second = None if self.complete else (pairs @ self.T.reshape(9, P * P)).reshape(-1, P, P)
        key = strength.tobytes(), directions.tobytes()
        solved = self._solved[key][1] if key in self._solved else []
        size = len(strength) * len(directions) * P * P
        for number, (some, part) in enumerate(blocks):
            B = MU_B * strength[some, None, None, None]                         # cm^-1
            z, w = along[part], weights[part]
            if number < len(solved):
                energies, c = solved[number]
            else:
                h = B * z + np.diag(self.E)
                if second is not None:
                    h = h - B**2 * second[part]
                energies, c = np.linalg.eigh(h)
                if size <= _KEEP:
                    solved.append((energies, c))
            image = (-z if second is None else 2 * B * second[part] - z) @ c
            if derivative:
                m = c.conj().swapaxes(-1, -2) @ image
                diagonal = np.einsum("...kk->...k", m).real
            else:
                diagonal = np.einsum("...ik,...ik->...k", c.conj(), image).real
            above = energies - energies[..., :1]
            for t, temperature in enumerate(T):
                rows = np.arange(len(strength))[some]
                pick = slice(None)
                if wanted is not None and not wanted[t, some].all():
                    pick = np.flatnonzero(wanted[t, some])
                    rows = rows[pick]
                    if not len(rows):
                        continue
                kT = K_B * temperature
                population = np.exp(-above[pick] / kT)
                population /= population.sum(axis=-1, keepdims=True)
                mean = np.sum(population * diagonal[pick], axis=-1)             # (b, d)
                value[t, rows] += mean @ w
                if not derivative:
                    continue
                # d<mu> = -tr(G dH) + <mu> tr(rho dH)/kT + tr(rho dmu), summed over d
                v, dagger = c[pick], c[pick].conj().swapaxes(-1, -2)
                flat = energies[pick].reshape(-1, P)
                weight = divided(flat, population.reshape(-1, P), temperature)
                g = v @ (weight.reshape(m[pick].shape) * m[pick]) @ dagger
                rho = (v * population[..., None, :]) @ dagger * w[:, None, None]
                k = (mean / kT)[..., None, None] * rho - g * w[:, None, None]
                change = np.einsum("bdii,pi->bp", k, self.dE)
                x, k = B[pick, 0], k.reshape(len(rows), len(w), P * P)          # (b, 1, 1), (b, d, .)
                rho = rho.reshape(k.shape)
                n = directions[part].T
                change = change + _trace(x * (n @ k) - n @ rho, self.dZ)
                if second is not None:
                    nn = pairs[part].T
                    change = change + _trace(2 * x * (nn @ rho) - x**2 * (nn @ k), self.dT)
                slope[t, rows] += change.real
        if size <= _KEEP and key not in self._solved:          # the oldest go first
            while self._solved and size + sum(n for n, _ in self._solved.values()) > _KEEP:
                del self._solved[next(iter(self._solved))]
            self._solved[key] = size, solved
        return value, slope

    def chi(self, n: np.ndarray, T: np.ndarray, derivative: bool = False):
        """(dM.n/dB along each n of (D, 3) at zero field and the temperatures T (t,), in mu_B per
        tesla and ion, shape (t, D); derivative (t, D, p) or None).

        Van Vleck: mu_B (sum_kl W_kl |Z_kl|^2 - <Z>^2/kT) + 2 mu_B <T>, W the divided difference
        of the populations.
        """
        P = len(self.E)
        z = np.tensordot(n, self.Z, 1)                                          # (D, P, P)
        second = np.einsum("da,db,abkk->dk", n, n, self.T, optimize=True).real
        diagonal = np.diagonal(z, axis1=1, axis2=2).real
        square = (np.abs(z) ** 2).reshape(len(n), -1)
        if derivative:
            dE = self.dE                                                        # (p, P)
            dz = np.tensordot(n, self.dZ, (1, 1))                               # (D, p, P, P)
            fixed = (dz * z.conj()[:, None]).reshape(len(n), len(dE), P * P)
            diagonal_dz = np.einsum("dpkk->dpk", dz).real
            gap = self.E[None, :] - self.E[:, None]                             # E_l - E_k
            near = np.abs(gap) < 1e-6 * K_B * T.min()
            s = square.reshape(len(n), P, P)
            ratio = np.divide(s, gap, out=np.zeros_like(s), where=~near)        # (D, k, l)
            far, close = 2 * ratio.sum(axis=2), (s * near).sum(axis=2)          # (D, k)
            ratio = ratio.transpose(2, 1, 0)                                    # (l, k, D)
        values, slopes = [], []
        step = max(1, 4_000_000 // (P * P * (len(self.model.names) + 1)))
        for start in range(0, len(T), step):
            beta = 1 / (K_B * T[start:start + step])[:, None]                   # (t, 1)
            t = len(beta)
            p = np.exp(-beta * self.E)
            p /= p.sum(axis=1, keepdims=True)
            w = divided(np.broadcast_to(self.E, (t, P)), p, T[start:start + step])
            flat = w.reshape(t, P * P)
            mean = p @ diagonal.T                                               # (t, D)
            values.append(MU_B * (flat @ square.T - beta * mean**2) + 2 * MU_B * (p @ second.T))
            if not derivative:
                continue
            dp = -beta[:, :, None] * p[:, None, :] * (dE - (p @ dE.T)[:, :, None])   # (t, p, P)
            dp_flat = dp.reshape(t * len(dE), P)
            dmean = ((dp_flat @ diagonal.T).reshape(t, len(dE), len(n))
                     + np.einsum("dpk,tk->tpd", diagonal_dz, p))
            # sum_kl dW_kl |Z_kl|^2: far pairs by the quotient rule, close ones W = beta p
            slope = (dp_flat @ far.T + (beta[:, :, None] * dp).reshape(dp_flat.shape) @ close.T)
            c = (w.swapaxes(0, 1) @ ratio).swapaxes(0, 1)                       # (t, P, D)
            slope = slope.reshape(t, len(dE), len(n)) - 2 * (dE @ c)
            slope += 2 * np.einsum("dpi,ti->tpd", fixed, flat, optimize=True).real
            slope = (MU_B * (slope - 2 * beta[:, :, None] * mean[:, None, :] * dmean)
                     + 2 * MU_B * (dp_flat @ second.T).reshape(t, len(dE), len(n)))
            if not self.complete:
                turn = np.einsum("pabkk,tk->tpab", self.dT, p, optimize=True)
                slope += 2 * MU_B * np.einsum("da,db,tpab->tpd", n, n, turn, optimize=True).real
            slopes.append(slope.swapaxes(1, 2))
        return np.concatenate(values), np.concatenate(slopes) if derivative else None


def divided(energies: np.ndarray, p: np.ndarray, T) -> np.ndarray:
    """(p_k - p_l)/(E_l - E_k), and p_k/kT for equal energies, shape (F, P, P); T: one value or
    one per row."""
    gap = np.abs(energies[:, :, None] - energies[:, None, :])
    larger = np.maximum(p[:, :, None], p[:, None, :])
    kT = K_B * np.asarray(T, float).reshape(-1, 1, 1)
    ratio = np.broadcast_to(1 / kT, gap.shape).copy()
    np.divide(-np.expm1(-gap / kT), gap, out=ratio, where=gap > 1e-9)
    return larger * ratio


def _trace(coefficient: np.ndarray, derivative: np.ndarray) -> np.ndarray:
    """sum_{..ij} coefficient[f, .., i, j] derivative[p, .., j, i], shape (f, p)."""
    swapped = np.moveaxis(derivative.swapaxes(-1, -2), 0, -1)
    return (coefficient.reshape(len(coefficient), -1)
            @ swapped.reshape(-1, len(derivative)))
