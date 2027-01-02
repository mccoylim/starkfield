# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Fit of free-ion and crystal-field parameters to observed levels, optionally with g values.

    chi2 = sum_j ((lambda_s(j)(x) - c - E_j) / sigma_j)^2 + sum ((g_calc - g_obs) / sigma_g)^2

with the best assignment s of observed to calculated levels (:mod:`.assign`) and a shift c that is
the lowest calculated level, fitted, or absent.

>>> from starkfield import Ion
>>> yb = Ion("Yb3+", basis="multiplet")                       # 2F7/2 only
>>> fit = LevelFit(yb, {"2F7/2": [0, 231, 396, 491]}, "D2d", free=["B20", "B40"],
...                fixed={"B44": -843.0, "B60": -23.0, "B64": -512.0})
>>> result = fit.fit()
>>> result.n_data, result.dof                                 # three gaps, two parameters
(3, 1)
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np

from ..field import _find_rotation, _third_order, equivalent_solutions, strength
from ..freeion import free_ion
from ..hamiltonian import Hamiltonian
from ..ion import Ion
from ..levels import equal_groups
from ..magnetism import g_tensor, zeeman_operators
from ..symmetry import PointGroup
from ._core import Problem, Search, central_difference, check_time, refine, search
from .assign import assign_levels, ordered_assignment
from .certify import Block, LevelProblem, certify
from .result import MORE_STARTS, FitResult, analyse, is_better

__all__ = ["Level", "LevelFit", "FitResult"]

OFFSETS = ("auto", "ground", "common", "multiplet", None)
_NO_ZERO = ("With offset='ground' the energies are measured from the lowest calculated level, so "
            "no datum can be that level. If they have another zero, use offset='common' or "
            "'multiplet' (only differences count), or None (absolute energies).")
_DIRECTIONS = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
#: Widest default bound of |B^k_q| (cm^-1) by shell: only an order of magnitude, set generously.
#: For d shells B40 = 21 Dq reaches 5e4 in strong octahedral fields.
_WIDEST = {"4f": 5e3, "5f": 2e4}
_WIDEST_D = 1e5


@dataclass(frozen=True)
class Level:
    """One observed level.

    energy : cm^-1; None or nan if it was not observed. sigma : its standard deviation (default: the
    ``sigma`` of the fit). multiplet : e.g. ``"4I13/2"``. irrep : label as in
    ``LevelScheme.irreps``.
    g : for a doublet, the three principal |g| in any order, or a dict from direction
    ("x", "y", "z" or a 3-vector) to |g| = sqrt(n.g g^T.n). g_sigma : their standard deviation, one
    number or the same shape as ``g``.
    """

    energy: float | None = None
    sigma: float | None = None
    multiplet: str | None = None
    irrep: str | None = None
    g: Sequence[float] | Mapping | None = None
    g_sigma: float | Sequence[float] | Mapping | None = None

    @property
    def seen(self) -> bool:
        return self.energy is not None and bool(np.isfinite(self.energy))

    @property
    def label(self) -> str:
        return f"{self.multiplet or ''} {self.energy:.6g}".strip()


@dataclass(frozen=True)
class _GValue:
    """One measured |g| of ``level``: along ``direction``, or the ``rank``-th smallest principal
    one."""

    level: Level
    value: float
    sigma: float
    direction: tuple | None = None
    rank: int | None = None

    @property
    def label(self) -> str:
        if self.direction is None:
            which = str(self.rank + 1)
        else:
            axis = [a for a, v in _DIRECTIONS.items() if v == self.direction]
            which = axis[0] if axis else "(" + ",".join(f"{c:g}" for c in self.direction) + ")"
        return f"g_{which} {self.level.label}"


def _read_levels(data) -> list[Level]:
    """Observed levels from any accepted form of input; ``sigma`` stays None where not given."""
    grouped = data.items() if isinstance(data, Mapping) else [(None, data)]
    out = []
    for multiplet, entries in grouped:
        for entry in entries:
            if isinstance(entry, Mapping):
                entry = Level(**entry)
            elif not isinstance(entry, Level):
                entry = Level(None if entry is None else float(entry))
            if multiplet is not None:
                if entry.multiplet not in (None, multiplet):
                    raise ValueError(f"level listed under {multiplet} says it is {entry.multiplet}")
                entry = replace(entry, multiplet=multiplet)
            if entry.sigma is not None and not (np.isfinite(entry.sigma) and entry.sigma > 0):
                raise ValueError("sigma must be positive and finite")
            if entry.g is not None and not entry.seen:
                raise ValueError("g values need a level with an energy that identifies it")
            if entry.seen:
                out.append(entry)
    if not out:
        raise ValueError("no observed level")
    return out


def _auto_offset(levels: list[Level]) -> str:
    """offset="auto": "common" if the level observed at 0 has its own sigma, so it was measured
    like the others, else "ground". With a level at 0 in several multiplets the energies are within
    each multiplet; "ground" then refuses them and names "multiplet"."""
    zeros = [lev for lev in levels if lev.energy == 0]
    measured = any(lev.sigma is not None for lev in zeros)
    return "common" if measured and len({lev.multiplet for lev in zeros}) == 1 else "ground"


def _read_g(level: Level) -> list[_GValue]:
    if level.g is None:
        return []
    if level.g_sigma is None:
        raise ValueError(f"g values of level {level.label} need g_sigma")
    if isinstance(level.g, Mapping):
        out = []
        for key, value in level.g.items():
            n = _DIRECTIONS.get(key) if isinstance(key, str) else tuple(map(float, key))
            if n is None or len(n) != 3 or not np.any(n):
                raise ValueError(f"g direction must be 'x', 'y', 'z' or a 3-vector, not {key!r}")
            s = level.g_sigma[key] if isinstance(level.g_sigma, Mapping) else level.g_sigma
            out.append(_GValue(level, float(value), float(s), direction=n))
    else:
        g = np.asarray(level.g, float)
        if g.shape != (3,):
            raise ValueError("give three principal g values, or a dict "
                             "{direction: |g|}")
        s = np.broadcast_to(np.asarray(level.g_sigma, float), (3,))
        if np.isnan(g).any():
            raise ValueError("an unknown principal g value leaves the order of the others open; "
                             "give |g| along directions instead")
        order = np.argsort(np.abs(g))
        out = [_GValue(level, float(abs(g[i])), float(s[i]), rank=k) for k, i in enumerate(order)]
    if not all(v.sigma > 0 and np.isfinite(v.sigma) and np.isfinite(v.value) for v in out):
        raise ValueError("g values must be finite and g_sigma positive")
    return out


@dataclass(frozen=True)
class _Fingerprint:
    """One solution, for the comparison with others: the B^k_q, {rank: error allowed in S_k},
    {name: (a number that no rotation changes, difference allowed)}, levels above the lowest."""

    field: dict
    errors: dict
    invariants: dict
    levels: np.ndarray


class _LevelProblem(Problem):
    """chi2 of observed levels as a function of the free parameters.

    A calculated level is identified by its irrep and its position among the levels of that irrep.
    These keys stay with a level when levels of different irreps cross, so r(x) is smooth at a
    fixed match. A match is (key of the reference level or None, key of each energy datum).
    """

    def __init__(self, hamiltonian: Hamiltonian, levels: list[Level], offset: str | None,
                 names: list[str], constant: dict, tied: dict, sigma: float, k: float = 1.0):
        self.hamiltonian, self.offset, self.names = hamiltonian, offset, names
        self.k = k                      # orbital reduction factor: of the g values
        # parameters that vary: value = base + matrix @ x
        self.constant = {n: v for n, v in constant.items() if n not in tied}
        self.vary = [*names, *(n for n, (_, row) in tied.items() if np.any(row))]
        self.base = np.array([0.0] * len(names) + [tied[n][0] for n in self.vary[len(names):]])
        self.matrix = np.vstack([np.eye(len(names)), *(tied[n][1] for n in self.vary[len(names):])])
        self.constant |= {n: b for n, (b, row) in tied.items() if not np.any(row)}

        self.zero = None
        if offset == "ground":
            zeros = [lev for lev in levels if lev.energy == 0]
            if len({lev.multiplet for lev in zeros}) > 1:
                raise ValueError("several multiplets have a level at 0; for energies relative to "
                                 "each multiplet use offset='multiplet'")
            self.zero = zeros[0] if zeros else None
        levels = [replace(lev, sigma=sigma) if lev.sigma is None and lev is not self.zero else lev
                  for lev in levels]
        self.levels = [lev for lev in levels if lev is not self.zero]
        self.g = [v for lev in levels for v in _read_g(lev)]
        self.energies = np.array([lev.energy for lev in self.levels], float)
        self.g_observed = np.array([v.value for v in self.g], float)
        self._index_data()
        self._reference_scheme()
        self._cached = (None, None)
        self._fingerprints: dict = {}
        self._blocks = None
        self.basis_moves = bool(_moves_basis(hamiltonian, self.vary, self.matrix).any())

    def _index_data(self) -> None:
        """Quantities that depend on which data are present."""
        self.sigma = np.array([lev.sigma for lev in self.levels], float)
        self.units = np.concatenate([self.sigma, [v.sigma for v in self.g]])
        self.labels = [lev.label for lev in self.levels] + [v.label for v in self.g]
        # shift group of each energy datum
        names = [lev.multiplet for lev in self.levels]
        if self.offset == "multiplet" and None in names:
            raise ValueError("offset='multiplet' needs the multiplet of every level")
        group = names if self.offset == "multiplet" else [None] * len(names)
        kinds = list(dict.fromkeys(group)) if self.offset in ("common", "multiplet") else []
        self.groups = [np.array([j for j, n in enumerate(group) if n == kind]) for kind in kinds]
        self.n_offsets = len(self.groups)
        # levels that are alone with their fitted shift: their energy residual is always 0
        self.idle_rows = [int(rows[0]) for rows in self.groups if len(rows) == 1]
        self.idle = len(self.idle_rows)
        seen = self.levels + ([self.zero] if self.zero else [])
        self.by_multiplet = (any(lev.multiplet for lev in seen)
                             and self.hamiltonian.ion.basis != "multiplet")

    def _reference_scheme(self) -> None:
        """Order of multiplets and irreps without a crystal field; checks labels and counts."""
        h = self.hamiltonian
        middle = self.params(np.array([_centre(h.ion, n) for n in self.names]))
        free = {n: v for n, v in middle.items() if n in h.ion.configuration.scalar_names}
        single = h.ion.n in (1, 4 * h.ion.l + 1)          # one electron or hole: only zeta acts
        if single and "zeta" in self.vary and not free["zeta"]:
            free["zeta"] = 1000.0                           # any positive value gives the order
        if h.ion.basis != "multiplet" and not any(v for n, v in free.items() if n != "E0"):
            raise ValueError("give the free-ion parameter zeta in 'free' or 'fixed'" if single else
                             "give the free-ion parameters in 'fixed', e.g. free_ion('Er3+')")
        self.reference = scheme = h.solve(free)
        degeneracy = dict(zip(scheme.irreps, scheme.degeneracy.tolist()))
        for lev in self.levels + ([self.zero] if self.zero else []):
            if lev.irrep is not None and lev.irrep not in degeneracy:
                raise ValueError(f"no irrep {lev.irrep!r}; available: {', '.join(degeneracy)}")
            if lev.g is not None:
                sizes = set(degeneracy.values()) if lev.irrep is None else {degeneracy[lev.irrep]}
                if sizes != {2}:
                    raise ValueError(f"g values of {lev.label}: only doublets have them; give the "
                                     "irrep of a doublet")
        self.members = {}
        for name in {lev.multiplet for lev in self.levels} | {self.zero and self.zero.multiplet}:
            if name is None:
                continue
            index = scheme.multiplet(name).indices
            self.members[name] = index
            count = sum(lev.multiplet == name for lev in self.levels)
            count += bool(self.zero and self.zero.multiplet == name)
            if count > len(index):
                raise ValueError(f"{count} observed levels in {name}, which has only {len(index)}")
            if 0 in index:
                self._check_room(count, len(index), f" in {name}")
        self._check_room(len(self.levels), len(scheme), " of this ion")

    def _check_room(self, count: int, size: int, where: str) -> None:
        """Without an observed level at 0 the lowest calculated level is not free for the data."""
        if self.offset == "ground" and self.zero is None and count == size:
            raise ValueError(f"{count} observed levels{where}, which has {size}, and none is at 0. "
                             f"{_NO_ZERO}")

    # ------------------------------------------------------------ parameters and spectra
    def params(self, x: np.ndarray) -> dict[str, float]:
        """Independent parameters of the Hamiltonian at x."""
        return self.constant | dict(zip(self.vary, (self.base + self.matrix @ x).tolist()))

    def all_params(self, x):
        out = self.params(x)
        group = self.hamiltonian.group
        if group is not None:
            for name, tie in group.constraints(2 * self.hamiltonian.ion.l).items():
                if any(free in out for free in tie):
                    out[name] = float(sum(c * out.get(free, 0.0) for free, c in tie.items()))
        return out

    def solve(self, x: np.ndarray, vectors: bool = False):
        """Level scheme at x; the last one is kept, since r and J are asked for in turn."""
        check_time()
        key = np.asarray(x, float).tobytes()
        vectors = vectors or bool(self.g)
        if self._cached[0] != key or (vectors and self._cached[1].vectors is None):
            self._cached = key, self.hamiltonian.solve(self.params(x), vectors=vectors, k=self.k)
        return self._cached[1]

    def spectra(self, points: np.ndarray) -> dict[str, np.ndarray]:
        """Energies of every irrep, ascending, for many points: {irrep: (m, n)}."""
        if self.basis_moves:
            schemes = [self.hamiltonian.solve(self.params(x), vectors=False, k=self.k)
                       for x in points]
            return {name: np.array([s.energies[np.array(s.irreps) == name] for s in schemes])
                    for name in dict.fromkeys(self.reference.irreps)}
        if self._blocks is None:
            self._blocks = self.hamiltonian.blocks(self.vary, self.constant)
        values = self.base + points @ self.matrix.T
        out = {}
        for block in self._blocks:
            size = len(block.constant)
            chunk = max(1, 2_000_000 // size**2)
            parts = [np.linalg.eigvalsh(block.constant + np.tensordot(v, block.derivatives, 1))
                     for v in np.split(values, range(chunk, len(values), chunk))]
            out[block.irrep] = np.concatenate(parts).reshape(
                len(points), -1, block.repeat).mean(axis=2)
        return out

    # ------------------------------------------------------------ assignment
    def match(self, x):
        scheme = self.solve(x, vectors=self.by_multiplet)
        lam = scheme.energies
        owner = [None] * len(lam)
        if self.by_multiplet:
            for name in self.members:
                for i in scheme.multiplet(name).indices:
                    owner[i] = name
        else:                                               # nothing to distinguish
            owner = [next(iter(self.members), None)] * len(lam)
        reference, open_ = None, np.arange(len(lam))
        if self.offset == "ground":
            reference = self._ground(scheme, owner)
            open_ = np.delete(open_, reference)
            lam = lam - lam[reference]
        index = np.empty(0, int)
        if self.levels:
            multiplets = [lev.multiplet for lev in self.levels]
            try:
                found = assign_levels(
                    self.energies, lam[open_], self.sigma**-2,
                    labels=[lev.irrep for lev in self.levels],
                    calculated_labels=[scheme.irreps[i] for i in open_],
                    multiplets=multiplets, calculated_multiplets=[owner[i] for i in open_],
                    offset=None if self.offset == "ground" else self.offset)
            except ValueError as error:
                if self.offset != "ground" or self.zero is not None:
                    raise
                raise ValueError(f"{error}, and none is at 0. {_NO_ZERO}") from error
            index = open_[found.index]
            self._choose_by_g(scheme, owner, open_, index)
        keys = _keys(scheme.irreps)
        return (None if reference is None else keys[reference], tuple(keys[i] for i in index))

    def _choose_by_g(self, scheme, owner, open_, index: np.ndarray) -> None:
        """For a level that is alone with its fitted shift every calculated level agrees in energy,
        so the one whose g values fit best is taken (it is written into ``index``)."""
        for j in self.idle_rows:
            level = self.levels[j]
            data = [k for k, v in enumerate(self.g) if v.level is level]
            found = [i for i in open_ if level.irrep in (None, scheme.irreps[i])
                     and level.multiplet in (None, owner[i]) and scheme.degeneracy[i] == 2]
            misfit = {}
            for i in found if data else ():
                try:
                    tensor = _g_tensor(scheme, i)
                except ValueError:              # it coincides with another level: no g of its own
                    continue
                misfit[i] = sum(((_g_component(tensor, self.g[k])[0] - self.g_observed[k])
                                 / self.g[k].sigma) ** 2 for k in data)
            if misfit:
                index[j] = min(misfit, key=misfit.get)

    def _ground(self, scheme, owner) -> int:
        """Lowest level that agrees with the labels of the observed level at zero."""
        for i, irrep in enumerate(scheme.irreps):
            if self.zero is None or (self.zero.irrep in (None, irrep)
                                     and self.zero.multiplet in (None, owner[i])):
                return i
        raise ValueError(f"no calculated level fits the labels of {self.zero.label}")

    def _indices(self, irreps, match) -> tuple[int | None, np.ndarray]:
        """Positions in the scheme of the reference level and of the matched levels."""
        position = {key: i for i, key in enumerate(_keys(irreps))}
        reference = None if match[0] is None else position[match[0]]
        return reference, np.array([position[key] for key in match[1]], int)

    def assignment(self, x, match) -> tuple[list[str | None], list[int]]:
        """(irrep, position) of every datum as a certificate counts them: within the irrep if its
        label was observed, else (None, number in the whole spectrum)."""
        _, index = self._indices(self.solve(x).irreps, match)
        labelled = [lev.irrep is not None for lev in self.levels]
        return ([key[0] if known else None for key, known in zip(match[1], labelled)],
                [key[1] if known else int(i) for key, known, i in zip(match[1], labelled, index)])

    def levels_below_zero(self, x, match) -> int:
        """Number of calculated levels below the one that is taken as the observed zero."""
        return self._indices(self.solve(x).irreps, match)[0] or 0

    def contradiction(self, x, match) -> str:
        """What is wrong with a solution whatever its chi2; it goes into the first line."""
        below = self.levels_below_zero(x, match) if self.zero is not None else 0
        if self.offset == "common" and self.energies.min() == 0:    # the zero is a datum here
            scheme = self.solve(x)
            _, index = self._indices(scheme.irreps, match)
            zero, sigma = min(((int(i), lev.sigma) for lev, i in zip(self.levels, index)
                               if lev.energy == 0 and 0 in self.members.get(lev.multiplet, [0])),
                              default=(0, 0))
            errors = dict(zip(index.tolist(), self.sigma))          # order within them is open
            below = sum(scheme.energies[zero] - scheme.energies[i]
                        > math.hypot(sigma, errors.get(i, 0)) for i in range(zero))
        return (f"The calculated ground level is not the observed one: {below} level(s) lie below "
                "the level at zero." if below else "")

    # ------------------------------------------------------------ residual and derivatives
    def _centred(self, values: np.ndarray) -> np.ndarray:
        """Remove the fitted shift of each group: the weighted mean along the first axis."""
        w = self.sigma**-2
        out = values.copy()
        for rows in self.groups:
            out[rows] -= w[rows] @ values[rows] / w[rows].sum()
        return out

    def residual(self, x, match=None):
        match = self.match(x) if match is None else match
        scheme = self.solve(x)
        reference, index = self._indices(scheme.irreps, match)
        lam = scheme.energies
        d = lam[index] - (0.0 if reference is None else lam[reference]) - self.energies
        r = self._centred(d) / self.sigma
        if not self.g:
            return r
        tensors: dict = {}
        g = []
        for value in self.g:
            i = self._g_level(value, reference, index)
            tensors.setdefault(i, _g_tensor(scheme, i))
            g.append(_g_component(tensors[i], value)[0])
        return np.concatenate([r, (np.array(g) - self.g_observed) / self.units[len(r):]])

    def _g_level(self, value: _GValue, reference, index) -> int:
        if value.level is self.zero:
            return reference
        return int(index[next(j for j, lev in enumerate(self.levels) if lev is value.level)])

    def jacobian(self, x, match=None):
        match = self.match(x) if match is None else match
        if self.basis_moves:                # Hellmann-Feynman misses the change of the basis
            return central_difference(lambda y: self.residual(y, match), x, self.lo, self.hi)
        slopes = self.hamiltonian.jacobian(self.params(x), self.vary) @ self.matrix
        scheme = self.solve(x, vectors=True)
        reference, index = self._indices(scheme.irreps, match)
        d = slopes[index] - (0.0 if reference is None else slopes[reference])
        out = self._centred(d) / self.sigma[:, None]
        if not self.g:
            return out
        done: dict = {}
        rows = []
        for value in self.g:
            i = self._g_level(value, reference, index)
            if i not in done:
                done[i] = _g_tensor(scheme, i), self.g_slopes(scheme, i)
            tensor, slope = done[i]
            size, n = _g_component(tensor, value)
            rows.append(np.einsum("a,pab,b->p", n, slope, n) / (2 * max(size, 1e-9)))
        return np.vstack([out, np.array(rows) / self.units[len(out):, None]])

    def g_slopes(self, scheme, i: int) -> np.ndarray:
        """dG/dx of a doublet, G = g g^T, shape (p, 3, 3), by first-order perturbation theory.

        With Z_a = k L_a + g_s S_a in the doublet (traces removed), G_ab = 2 tr(Z_a Z_b), and the
        states change by d|j> = sum_m |m> <m|dH|j> / (E_j - E_m) over the states outside it.
        """
        pair, states = scheme.states_of(i), scheme.vectors
        gap = scheme.energies[i] - scheme.states
        group = equal_groups(scheme.states)
        gap[group == group[scheme.degeneracy[:i].sum()]] = np.inf       # the pair itself
        inverse = 1 / gap[:, None]
        z = [states.conj().T @ (op @ pair)
             for op in zeeman_operators(self.hamiltonian.ion, scheme.k)]
        inside = np.array([pair.conj().T @ (states @ za) for za in z])
        inside = inside - np.trace(inside, axis1=1, axis2=2)[:, None, None] / 2 * np.eye(2)
        slopes = []
        for name in self.vary:
            mixing = inverse * (states.conj().T @ (self.hamiltonian.operator(name) @ pair))
            dz = np.array([mixing.conj().T @ za for za in z])
            dz = dz + dz.conj().transpose(0, 2, 1)
            half = 2 * np.einsum("aij,bji->ab", dz, inside).real   # inside is traceless
            slopes.append(half + half.T)
        return np.tensordot(self.matrix.T, np.array(slopes), 1)

    # ------------------------------------------------------------ many points at once
    def batch_chi2(self, points, match=None):
        if self.g or match is None:
            return super().batch_chi2(points, match)
        levels = self.spectra(points)
        d = np.array([levels[name][:, k] for name, k in match[1]])
        if match[0] is not None:
            d = d - levels[match[0][0]][:, match[0][1]]
        d = d - self.energies[:, None]
        return np.sum((self._centred(d) / self.sigma[:, None]) ** 2, axis=0)

    def screen(self, points):
        """chi2 of the energies with multiplets taken in free-ion order, for choosing starts."""
        return np.concatenate([self._screen(part) for part in
                               np.split(points, range(256, len(points), 256))])

    def _screen(self, points):
        levels = self.spectra(points)
        merged = np.sort(np.concatenate(list(levels.values()), axis=1), axis=1)
        if self.offset == "ground":
            levels = {name: e - merged[:, :1] for name, e in levels.items()}
            merged = merged - merged[:, :1]
        sets = []                                # (data in energy order, candidate levels)
        kinds = dict.fromkeys((lev.multiplet, lev.irrep) for lev in self.levels)
        for multiplet, irrep in kinds:
            rows = [j for j, lev in enumerate(self.levels)
                    if (lev.multiplet, lev.irrep) == (multiplet, irrep)]
            ranks = self.members.get(multiplet, np.arange(merged.shape[1]))
            if irrep is None:
                ranks = ranks[ranks > 0] if self.offset == "ground" else ranks
                candidates = merged[:, ranks]
            else:
                keys = _keys(self.reference.irreps)
                candidates = levels[irrep][:, [keys[i][1] for i in ranks if keys[i][0] == irrep]]
            if candidates.shape[1] < len(rows):
                raise ValueError(f"{len(rows)} observed {irrep} levels in {multiplet}, "
                                 f"which has only {candidates.shape[1]}")
            sets.append((np.array(rows)[np.argsort(self.energies[rows])], candidates))
        # a free shift: start from the mean distance and alternate with the assignment
        shift = np.zeros((len(self.energies), len(points)))
        for rows, candidates in sets:
            if self.groups:
                shift[rows] = candidates.mean(axis=1) - self.energies[rows].mean()
        w = self.sigma[:, None] ** -2
        for _ in range(4 if self.groups else 1):
            d = np.zeros_like(shift)
            for rows, candidates in sets:
                target = (shift[rows] + self.energies[rows, None]).T
                away = candidates[:, None, :] - target[:, :, None]
                index, _ = ordered_assignment(w[rows].T[:, :, None] * away**2)
                d[rows] = np.take_along_axis(candidates, index, 1).T - self.energies[rows, None]
            for rows in self.groups:
                shift[rows] = np.sum(w[rows] * d[rows], axis=0) / w[rows].sum()
        return np.sum(w * (d - shift) ** 2, axis=0)

    def same(self, x, y):
        """The same field up to a rotation of the axes. True only if a rotation was found that turns
        one field into the other, each S_k with an error of 1 cm^-1 + 0.1 %, and if the levels in
        the observed range (to 0.05 cm^-1) and the other parameters (with their sign) agree.

        The search can miss a rotation; then one field is listed as two solutions. Extra operators
        are not turned: copies in which one of them changes its sign are listed separately, and with
        an extra operator that is not zero all levels of the ion must agree."""
        x, y = sorted((x, y), key=tuple)                    # the order must not matter
        a, b = self._fingerprint(x), self._fingerprint(y)
        for name, (value, allowed) in a.invariants.items():         # quick, rejects most pairs
            if abs(value - b.invariants[name][0]) > allowed:
                return False
        values = self.all_params(x)
        partial = (self.members and all(lev.multiplet for lev in self.levels)
                   and not any(values.get(n) for n in self.hamiltonian._extra))
        top = 1 + max(i.max() for i in self.members.values()) if partial else len(a.levels)
        if np.any(np.abs(a.levels - b.levels)[:top] >= 0.05):
            return False
        return _find_rotation(a.field, b.field, a.errors) is not None

    @property
    def relation(self) -> str:
        if set(self.vary) & set(self.hamiltonian._extra):
            return ("some can be copies of each other with other axes, because extra operators are "
                    "compared with their sign")
        return "no turn of the axes was found that makes them copies of each other"

    def _fingerprint(self, x) -> _Fingerprint:
        """What :meth:`same` compares, computed once for every x."""
        key = np.asarray(x, float).tobytes()
        if key not in self._fingerprints:
            params, h = self.params(x), self.hamiltonian
            other = {*h.ion.configuration.scalar_names, *h._extra}
            field = {n: v for n, v in self.all_params(x).items() if n not in other}
            strengths = strength(field)
            values = strengths | {n: v for n, v in params.items() if n in other}
            errors = {int(n[1:]): 1 + 1e-3 * v for n, v in strengths.items() if n[1:].isdigit()}
            invariants = {n: (v, 1 + 1e-3 * abs(v)) for n, v in values.items()}
            energies = self.solve(x).energies
            self._fingerprints[key] = _Fingerprint(
                field, errors, invariants | _third_order(field, errors), energies - energies[0])
        return self._fingerprints[key]

    # ------------------------------------------------------------ other data
    def shifted(self, delta):
        new = self._copy()
        n = len(self.energies)
        new.energies = self.energies - self.sigma * delta[:n]
        new.g_observed = self.g_observed - self.units[n:] * delta[n:]
        return new

    def without(self, i):
        """Without datum i; a level goes together with its g values."""
        new = self._copy()
        n = len(self.energies)
        if i < n:
            gone = self.levels[i]
            new.levels = [lev for lev in self.levels if lev is not gone]
            new.energies = np.delete(self.energies, i)
            keep = [k for k, v in enumerate(self.g) if v.level is not gone]
        else:
            keep = [k for k in range(len(self.g)) if k != i - n]
        new.g, new.g_observed = [self.g[k] for k in keep], self.g_observed[keep]
        new._index_data()
        return new

    def _copy(self):
        new = object.__new__(type(self))
        new.__dict__ = dict(self.__dict__, _cached=(None, None), _fingerprints={})
        return new

    def prediction_error(self, i, x, match=None):
        r = self.residual(x, match)
        for rows in self.groups:
            if i in rows:                       # undo the part that datum i has in the shift
                w = self.sigma[rows] ** -2
                share = float(self.sigma[i] ** -2 / w.sum())
                return float(r[i] / (1 - share)) if len(rows) > 1 else np.nan
        return float(r[i])

    # ------------------------------------------------------------ reporting
    def spread(self, r, dof):
        d = r[:len(self.energies)] * self.sigma
        if not len(d):
            return np.nan, np.nan
        total, n = float(d @ d), len(d) - self.idle
        return (math.sqrt(total / n) if n else np.nan,
                math.sqrt(total / dof) if dof > 0 and not self.g else np.nan)

    def sets(self, r):
        n = len(self.energies)
        if not self.g:
            return {}
        return {"levels": (float(r[:n] @ r[:n]), n - self.idle),
                "g values": (float(r[n:] @ r[n:]), len(self.g))}

    def rows(self, x, match=None):
        match = self.match(x) if match is None else match
        r = self.residual(x, match) * self.units
        n = len(self.energies)
        out = []
        if self.zero is not None:
            out.append({"label": f"{self.zero.label} (zero)", "observed": 0.0, "calculated": 0.0,
                        "difference": 0.0, "irrep": match[0][0]})
        for label, e, d, key in zip(self.labels, self.energies, r, match[1]):
            out.append({"label": label, "observed": float(e), "calculated": float(e + d),
                        "difference": float(d), "irrep": key[0]})
        for label, g, d in zip(self.labels[n:], self.g_observed, r[n:]):
            out.append({"label": label, "observed": float(g), "calculated": float(g + d),
                        "difference": float(d), "irrep": None})
        return out

    def equivalents(self, x):
        params = self.params(x)
        free_ion_names = self.hamiltonian.ion.configuration.scalar_names
        cf = {n: v for n, v in params.items() if n not in free_ion_names and v}
        if not cf or set(cf) & set(self.hamiltonian._extra):       # those would have to turn too
            return []
        rest = {n: v for n, v in params.items() if n in free_ion_names}
        return [rest | turned for turned, _ in equivalent_solutions(cf, self.hamiltonian.group)[1:]]

    def warnings(self, x, match=None):
        out = []
        scheme = self.solve(x)
        match = match or self.match(x)
        _, index = self._indices(scheme.irreps, match)
        if text := self.contradiction(x, match):
            out.append(text)
        if self.zero is not None and self.zero.sigma is not None:
            out.append(f"The level at zero was given with sigma = {self.zero.sigma:g}, but "
                       "offset='ground' takes it as exact. Its error is shared by all energies and "
                       "is missing in the error bars; offset='common' includes it.")
        if self.idle_rows:
            alone = ", ".join(self.labels[j] for j in self.idle_rows)
            text = (f"{alone}: the only observed level with this fitted shift, so its energy "
                    "always agrees and tests nothing. It is not counted in n_data, n_offsets and "
                    "rms.")
            if any(v.level is self.levels[j] for j in self.idle_rows for v in self.g):
                text += " Which calculated level it is rests on its g values alone."
            out.append(text)
        if scheme.truncation_error is not None and len(index):
            error = float(np.max(scheme.truncation_error[index]))
            out.append(f"The truncated basis shifts the fitted levels by up to about {error:.2g} "
                       "cm^-1.")
        return out

    def advice(self, x, directions, match=None):
        """Unobserved levels, and g values, that change along the open directions."""
        scheme = self.solve(x, vectors=True)
        slopes = self.hamiltonian.jacobian(self.params(x), self.vary) @ self.matrix
        reference, index = self._indices(scheme.irreps, match or self.match(x))
        used = set(index.tolist()) | ({reference} if reference is not None else set())
        slopes = slopes - (slopes[index].mean(axis=0) if reference is None and len(index)
                           else slopes[reference or 0])
        rest = np.array([i for i in range(len(scheme)) if i not in used], int)
        top = 1.5 * max(self.energies.max(initial=0.0), 100.0)
        near = rest[scheme.relative[rest] <= top]
        help_ = []
        for group in (near, rest):
            moves = np.abs(slopes[group] @ directions.T).max(axis=1, initial=0.0)
            best = [int(group[k]) for k in np.argsort(-moves)[:3] if moves[k] > 1e-3]
            if best:
                help_.append("the unobserved level(s) near " + ", ".join(
                    f"{scheme.relative[i]:.0f} cm^-1 ({scheme.irreps[i]})" for i in sorted(best)))
                break
        i = reference or 0
        if scheme.degeneracy[i] == 2 and not any(v.level is self.zero for v in self.g):
            move = np.einsum("dp,pab->dab", directions, self.g_slopes(scheme, i))
            if np.abs(move).max() > 1e-6:
                help_.append("the g values of the lowest level")
        it = "them" if len(directions) > 1 else "it"
        named = ", ".join(n for n, used in zip(self.names, np.any(directions != 0, axis=0)) if used)
        first = (f"What depends on {it}: {'; '.join(help_)}. " if help_ else
                 f"No level or ground-state g value depends on {it} to first order. ")
        single = self.hamiltonian.ion.basis == "multiplet"
        more = "levels of another multiplet, " if single else ""
        more += "g values of further levels, polarised lines and their intensities"
        return (f"{first}More data can settle this ({more}). Fixing or tying one of {named} "
                "instead only chooses one of the equally good fits.")


def _moves_basis(hamiltonian: Hamiltonian, vary: list[str], matrix: np.ndarray) -> np.ndarray:
    """True for every free parameter (column of ``matrix``, d(values of ``vary``)/dx) that moves
    the retained basis of a truncated Hamiltonian, by changing a free-ion parameter. Hellmann-
    Feynman misses that change, so slopes with respect to such a parameter are differences."""
    free_ion_names = hamiltonian.ion.configuration.scalar_names
    rows = [i for i, name in enumerate(vary) if name in free_ion_names]
    return (hamiltonian.truncate is not None) & np.any(matrix[rows] != 0, axis=0)


def _keys(irreps) -> list[tuple[str, int]]:
    """(irrep, position among the levels of this irrep) of every level."""
    count: dict = {}
    out = []
    for name in irreps:
        out.append((name, count.get(name, 0)))
        count[name] = out[-1][1] + 1
    return out


def _g_tensor(scheme, i: int):
    """g tensor of a doublet, also where a doublet of another irrep has the same energy.

    There ``scheme.g_tensor`` refuses it. But the irreps keep the states apart, and g goes smoothly
    through the crossing, so a fit may pass it or end there (B20 = 0 beside a cubic B40, B44).
    """
    group = equal_groups(scheme.energies)
    same = group == group[i]
    if scheme.degeneracy[i] != 2 or sum(np.array(scheme.irreps)[same] == scheme.irreps[i]) > 1:
        return scheme.g_tensor(i)                           # raises an error that says why
    states = scheme.states_of(i)
    return g_tensor([states.conj().T @ (op @ states)
                     for op in zeeman_operators(scheme.ion, scheme.k)],
                    kramers=scheme.ion.n % 2 == 1)


def _g_component(tensor, value: _GValue) -> tuple[float, np.ndarray]:
    """Calculated |g| of a datum and the direction it belongs to."""
    if value.rank is not None:
        return float(tensor.values[value.rank]), tensor.axes[:, value.rank]
    n = np.array(value.direction)
    return tensor.along(n), n / np.linalg.norm(n)


# ------------------------------------------------------------------------------ default bounds

def _centre(ion: Ion, name: str) -> float:
    """Typical value: the LaF3 set of Carnall et al. for free-ion parameters, 0 otherwise."""
    if name not in ion.configuration.scalar_names:
        return 0.0
    try:
        published = free_ion(ion.name)
    except ValueError:
        return 0.0
    # M^k and P^k have the same size for all variants of their operators
    return next((v for n, v in published.items() if n.split("_")[0] == name.split("_")[0]), 0.0)


def _default_bounds(h: Hamiltonian, levels: list[Level], name: str, start: float | None
                    ) -> tuple[float, float]:
    """See :class:`LevelFit`, "Default bounds"; nan if there is no rule."""
    ion = h.ion
    if name in ion.configuration.scalar_names:
        centre = _centre(ion, name) if start is None else start
        if not centre:
            return np.nan, np.nan
        width = 0.2 if name[0] == "F" or name == "zeta" else 1.0
        return centre - width * abs(centre), centre + width * abs(centre)
    limit = _WIDEST.get(ion.shell_name, _WIDEST_D)
    operator = h.operator(name)
    observed: dict = {}
    for lev in levels:
        observed.setdefault(lev.multiplet, []).append(lev.energy)
    for label, energies in observed.items():
        if len(energies) < 2 or (label is None and ion.basis != "multiplet"):
            continue
        try:
            states = ion.states_of(label)
        except ValueError:                                 # a label this basis does not have
            continue
        block = operator[states, states]
        dim = block.shape[0]
        square = float(np.sum(np.abs(block.data) ** 2)) / dim
        if square < 1e-12:
            continue
        total = h.group.stark_count((dim - 1) / 2) if h.group else (dim + 1) // 2
        widest = np.ptp(energies) * max(total - 1, 1) / (len(energies) - 1)
        limit = min(limit, 2 * (widest / 2) / math.sqrt(square)) if widest > 0 else limit
    return -limit, limit


# ------------------------------------------------------------------------------ the public class

class LevelFit:
    """Least-squares fit of a crystal-field Hamiltonian to observed levels.

    It fits levels and g values alone and does not ask whether the model describes them. Levels
    together with a susceptibility, a magnetisation or spectra: :class:`~starkfield.fit.data.DataFit`,
    or a project file and ``starkfield fit``, which look for other solutions and say what is
    determined (``starkfield.guide()``).

    Parameters
    ----------
    ion : :class:`~starkfield.ion.Ion`, or its name for the full l^n basis.
    levels : ``{"4I15/2": [0, 17, 28, None], ...}`` in cm^-1, or a list of energies if no
        multiplets are known. Entries can be numbers, None/nan (not observed), :class:`Level` or
        dicts with its fields. The position in the list has no meaning: levels are assigned to the
        calculated ones with the lowest total chi2.
    group : point group of the site, or None. Ties required by it are built in.
    free : names of the parameters to fit.
    fixed : all other non-zero parameters: a dict, ``CrystalField``, or a sequence of these.
    ties : linear relations ``{"M2": {"M0": 0.56}}``, i.e. M2 = 0.56 M0, to free or fixed
        parameters.
    bounds : name -> (lo, hi) for free parameters.
    sigma : standard deviation (cm^-1) of levels without one of their own.
    offset : what the energies are measured from.
        ``"auto"`` (default): ``"common"`` if the level observed at 0 has its own sigma, else
        ``"ground"``. ``result.offset`` and ``result.summary()`` say which one was used.
        ``"ground"``: the lowest level. An observed level at exactly 0 defines the zero and is not
        a datum; its labels still say which calculated level is the zero. The zero is taken as
        exact. That is right for transitions that start from the ground level. If the ground level
        was measured like the others, its error is part of every difference, the error bars are too
        small, and :func:`~starkfield.fit.uncertainty.coverage` cannot see it: use ``"common"``.
        ``"common"``: one fitted shift; every level, also one at 0, is a datum with its sigma.
        ``"multiplet"``: one fitted shift per multiplet (only splittings count). A multiplet with
        one observed level then says nothing; it is not counted as a datum, and a warning says so.
        If that level has g values, they are data, and they alone choose the calculated level.
        ``None``: calculated absolute energies.
    truncate, extra : see :class:`~starkfield.hamiltonian.Hamiltonian`. The names in ``extra`` are
        parameters like any other, e.g. those of
        :func:`~starkfield.spin_dependent.spin_dependent_operators`.

    Default bounds
    --------------
    To first order the B^k_q contribute independently to the variance of a multiplet,
    B^2 tr(O^2)/(2J+1) <= variance <= (splitting/2)^2 (Popoviciu), with O the derivative of H. This
    gives |B| <= (splitting/2) / sqrt(tr(O^2)/(2J+1)). The bound is that of the most restrictive
    multiplet, times 2 for J-mixing and intermediate coupling; for a multiplet with missing levels
    the splitting is scaled up by (levels - 1)/(observed - 1). Without a usable multiplet it is a
    generous order of magnitude for the shell. F^k and zeta: 20 % around the start value or the
    LaF3 value of Carnall et al. (1989); other free-ion parameters 100 %. ``result.bounds`` holds
    the box; a solution at a bound gives a warning.
    """

    def __init__(self, ion: Ion | str, levels, group: PointGroup | str | None = None, *,
                 free: Sequence[str], fixed=None,
                 ties: Mapping[str, Mapping[str, float]] | None = None,
                 bounds: Mapping[str, tuple[float, float]] | None = None, sigma: float = 1.0,
                 offset: str | None = "auto", truncate: float | None = None,
                 extra: Mapping | None = None):
        if offset not in OFFSETS:
            raise ValueError(f"offset must be 'auto', 'ground', 'common', 'multiplet' or None, "
                             f"not {offset!r}")
        ion = Ion(ion) if isinstance(ion, str) else ion
        self.hamiltonian = h = Hamiltonian(ion, group, truncate=truncate, extra=extra)
        if not (np.isfinite(sigma) and sigma > 0):
            raise ValueError("sigma must be positive and finite")
        observed = _read_levels(levels)
        if offset == "auto":
            offset = _auto_offset(observed)
        names, constant = list(free), h.resolve(fixed or {})
        tied = self._check(names, fixed, constant, ties or {})
        self._user_bounds = dict(bounds or {})
        if unknown := set(self._user_bounds) - set(names):
            raise ValueError(f"bounds for parameters that are not free: {sorted(unknown)}")
        self._observed = observed
        self.problem = _LevelProblem(h, observed, offset, names, constant, tied, sigma)
        self._set_bounds(self.problem, None)

    def _check(self, names, fixed, constant, ties) -> dict[str, tuple[float, np.ndarray]]:
        """Validate the parameter lists; ties as {name: (constant part, coefficients of x)}."""
        if not names or len(set(names)) < len(names):
            raise ValueError("free must be a list of different parameter names")
        if "E0" in names:
            raise ValueError("E0 is the common shift: use offset='common' instead of fitting it")
        group = self.hamiltonian.group
        kmax = 2 * self.hamiltonian.ion.l
        by_group = group.constraints(kmax) if group else {}
        for name in (*names, *ties):
            if name in by_group:
                raise ValueError(f"{name} is tied by {group.name} to {', '.join(by_group[name])}")
            self.hamiltonian.resolve({name: 1.0})          # unknown or forbidden names raise here
        given = set(constant) | (set(fixed) if isinstance(fixed, Mapping) else set())
        twice = (given & set(names)) | (given & set(ties)) | (set(names) & set(ties))
        if twice:
            raise ValueError(f"given twice (free, fixed or tied): {', '.join(sorted(twice))}")
        out: dict = {}

        def value(name, path=()):
            """(constant part, coefficients) of a parameter, following chains of ties."""
            if name in names:
                return 0.0, np.eye(len(names))[names.index(name)]
            if name in ties:
                if name in path:
                    raise ValueError(f"circular ties: {' -> '.join((*path, name))}")
                parts = [(c, *value(other, (*path, name))) for other, c in ties[name].items()]
                return (sum(c * b for c, b, _ in parts),
                        sum((c * row for c, _, row in parts), np.zeros(len(names))))
            if name not in given:
                raise ValueError(f"a tie refers to {name}, which is neither free nor fixed")
            return constant.get(name, 0.0), np.zeros(len(names))

        for name in ties:
            out[name] = value(name)
        return out

    def _set_bounds(self, p: _LevelProblem, start: Mapping[str, float] | None) -> None:
        """Bounds given by the user, else the default ones; ``start`` None: may still be unknown."""
        box = []
        for n in p.names:
            lo, hi = self._user_bounds.get(n) or _default_bounds(
                self.hamiltonian, self._observed, n, (start or {}).get(n))
            if np.isnan(lo):
                if start is not None:
                    raise ValueError(f"no default bounds for {n}: give its bounds or a start value")
            elif not lo < hi:
                raise ValueError(f"bounds of {n} need lo < hi")
            box.append((float(lo), float(hi)))
        p.lo, p.hi = np.array(box).T

    # ------------------------------------------------------------ fitting
    def fit(self, method: str = "multistart", start: Mapping[str, float] | None = None,
            seed: int = 0, n_starts: int = 50, callback: Callable | None = None,
            max_seconds: float | None = None, workers: int = 1, **options) -> FitResult:
        """Fit and return a :class:`~starkfield.fit.result.FitResult`.

        The default is enough for ordinary level fits; use "lm" to refine known parameters,
        "stages" when free-ion parameters are free too, and "de" (slower), "basinhopping" or
        "annealing" (both often weaker) as an independent check of the best minimum.

        method : ``"multistart"``: Sobol points in the bounds (``n_screen``, default 1024), the
            ``n_starts`` best refined. ``"lm"``: local fit from ``start``. ``"de"`` (differential
            evolution), ``"basinhopping"`` (``n_starts`` hops), ``"annealing"``: scipy's
            optimisers; ``options`` are passed on. ``"stages"``: free-ion parameters from ``start``
            first, then the crystal field by multistart, then all together. Every method ends in
            the same least-squares refinement with the analytic Jacobian, repeated until the
            assignment stays the same. One start in ten or fewer may reach the best minimum, so
            many are needed.
        start : start values by name; required in full for "lm", otherwise an extra starting point
            in which missing entries are the middle of the bounds. It can be the ``params`` of a
            result or minimum: fixed and tied parameters may be named if they have the value that
            they have in this fit.
        callback : called as callback(step, done, total, lowest chi2).
        max_seconds : for "multistart" and "stages": no new start after this time. The result then
            depends on the speed of the computer; ``refined`` and a warning say how many starts were
            done.
        workers : for "multistart" and "stages": number of processes that share the starts, with the
            same result as one. It pays for searches of more than about 10 s. A script must call the
            fit under ``if __name__ == "__main__":``.
        """
        problem = self.problem._copy()                      # results keep their own bounds
        x0 = self._start(problem, start, method)
        kind = np.array([n in self.hamiltonian.ion.configuration.scalar_names
                         for n in problem.names])
        try:
            found = search(problem, method, x0, seed, n_starts, callback, kind,
                           max_seconds=max_seconds, workers=workers, **options)
        except ValueError as error:
            if method != "lm" or "not an isolated doublet" not in str(error):
                raise
            raise ValueError("a measured g value is undefined at the start values or at a point "
                             "the fit reached: its level coincides with another one there; "
                             "try another start (a zero B at 1 cm^-1) or check the bounds and ties "
                             f"({error})") from None
        return analyse(problem, found)

    def _start(self, p, start, method) -> np.ndarray | None:
        if p.n_data == p.idle:
            raise ValueError("no data: with offset='ground' the level at 0 only defines the zero, "
                             "and a single level with a fitted shift of its own says nothing")
        if start is None:
            self._set_bounds(p, {})
            return None
        others = set(start) - set(p.names)
        if unknown := others - set(p.all_params(np.zeros(len(p.names)))):
            raise ValueError(f"start values for unknown parameters: {', '.join(sorted(unknown))}; "
                             f"the free ones are {', '.join(p.names)}")
        if method == "lm" and (missing := set(p.names) - set(start)):
            raise ValueError(f"method='lm' needs start values for {', '.join(sorted(missing))}")
        self._set_bounds(p, start)
        x = np.array([start[n] if n in start else (a + b) / 2
                      for n, a, b in zip(p.names, p.lo, p.hi)], float)
        out = [n for n, v, a, b in zip(p.names, x, p.lo, p.hi) if not a <= v <= b]
        if out:
            raise ValueError(f"start outside the bounds: {', '.join(out)}")
        held = p.all_params(x)                              # fixed and tied parameters
        if other := [n for n in sorted(others) if not np.isclose(start[n], held[n], 1e-6, 1e-6)]:
            raise ValueError("start differs from the value of a fixed or tied parameter: "
                             + ", ".join(f"{n} = {start[n]:g}, here {held[n]:g}" for n in other))
        return x

    # ------------------------------------------------------------ joint fits
    @property
    def n_offsets(self) -> int:
        """Fitted shifts hidden in :meth:`__call__`; counted by
        :func:`starkfield.fit.general.fit`."""
        return self.problem.n_offsets - self.problem.idle

    def __call__(self, params: Mapping[str, float]) -> np.ndarray:
        """Weighted residuals (calculated - observed)/sigma at ``params``, with the best assignment.

        Only the free parameters are read. A level that is alone with its fitted shift is left out,
        as its residual is always 0. This makes a LevelFit one of the data sets of a joint
        fit, see :func:`starkfield.fit.general.joint`.
        """
        missing = [n for n in self.problem.names if n not in params]
        if missing:
            raise ValueError(f"missing parameters: {', '.join(missing)}")
        p = self.problem
        r = p.residual(np.array([params[n] for n in p.names], float))
        return np.delete(r, p.idle_rows)

    # ------------------------------------------------------------ certificate
    def certify(self, result: FitResult | None = None, box=None, **options) -> FitResult:
        """Prove how good a fit is, by :func:`starkfield.fit.certify.certify`.

        The certificate is for the data, bounds and assignment of ``result`` (default: a new
        ``fit()``) and is stored in the returned copy of it. If the search finds a better fit, that
        one is returned, with a certificate for its assignment. A level without an irrep keeps its
        number in the whole spectrum. ``options``: rel_tol, near, max_seconds ... Not available with
        g values.

        box : name -> (lo, hi) to use instead of the bounds; it can be narrower or wider. The fit
            that is returned is the best one inside it and has it as its bounds.

        With ``offset="ground"`` the certificate covers all parameters for which the level observed
        at zero is the calculated ground level, and says nothing about others. A fit in which
        another level is lowest gets no certificate but a warning.
        """
        result = self.fit() if result is None else result
        result = replace(result, certificate=None, warnings=list(result.warnings))
        if box:
            result = _refit_in_box(result, box)
        for _ in range(4):                          # a new assignment needs a new certificate
            problem = result.problem
            if problem.levels_below_zero(result.x, result.match):
                result.warnings.append("No certificate: it would cover only parameters for which "
                                       "the level observed at zero is the calculated ground level.")
                return result
            cert = certify(self._certificate_input(result), (problem.lo, problem.hi), x0=result.x,
                           names=problem.names, **options)
            local = refine(problem, cert.x)
            before = result
            if is_better(local.chi2, result.chi2):
                note = "The certified search found a better minimum than the fit before it."
                result = analyse(problem, Search(local, [(local, 1)], 1, "certify", [note]))
                result.minima += before.minima
            if _same_levels(result, before):
                break
        else:
            result.warnings.append("No certificate: the assignment of the levels kept changing.")
            return result
        if is_better(result.chi2, cert.lower_bound):
            raise RuntimeError(f"internal error, please report: chi2 = {result.chi2:.9g} is below "
                               f"the lower bound {cert.lower_bound:.9g} of its certificate")
        # without a label the lowest level is the zero by definition
        if problem.zero is not None and (problem.zero.irrep or problem.by_multiplet):
            cert.condition = ("It covers only parameters for which the level observed at zero is "
                              "the calculated ground level.")
        result.certificate = cert
        if result.certified:
            result.warnings = [w for w in result.warnings if not w.endswith(MORE_STARTS)]
        return result

    def _certificate_input(self, result: FitResult) -> list[LevelProblem]:
        p = result.problem
        if p.g:
            raise ValueError("a certificate covers energies only, not g values")
        if p.basis_moves:
            raise ValueError("a certificate with a truncated basis needs fixed free-ion "
                             "parameters, because the basis changes with them; fix them or drop "
                             "truncate")
        irreps, positions = p.assignment(result.x, result.match)
        parts = self.hamiltonian.blocks(p.vary, p.constant)
        number = {b.irrep: i for i, b in enumerate(parts)}
        blocks = []
        for b in parts:
            shift = np.tensordot(p.base, b.derivatives, 1)
            blocks.append(Block(b.constant + shift, np.tensordot(p.matrix.T, b.derivatives, 1),
                                b.degeneracy, b.repeat))
        irreps = [None if name is None else number[name] for name in irreps]
        kind = {"ground": "ground", None: "fixed"}.get(p.offset, "free")
        return [LevelProblem(blocks, p.energies[rows], p.sigma[rows] ** -2,
                             [positions[j] for j in rows], [irreps[j] for j in rows], kind)
                for rows in (p.groups or [np.arange(len(p.energies))])]


def _same_levels(a: FitResult, b: FitResult) -> bool:
    """Do both fits assign the zero and the data to the same levels, counted as in a certificate?"""
    if a is b:
        return True
    zero, levels = zip(*((r.problem.levels_below_zero(r.x, r.match),
                          r.problem.assignment(r.x, r.match)) for r in (a, b)))
    return zero[0] == zero[1] and levels[0] == levels[1]


def _refit_in_box(result: FitResult, box: Mapping[str, tuple[float, float]]) -> FitResult:
    """The fit refined inside another box, which becomes its bounds."""
    problem = result.problem._copy()
    if unknown := set(box) - set(problem.names):
        raise ValueError(f"box for parameters that are not free: {sorted(unknown)}")
    limits = result.bounds | dict(box)
    problem.lo, problem.hi = np.array([limits[n] for n in problem.names], float).T
    if not np.all(problem.lo < problem.hi):
        raise ValueError("box needs lo < hi for every parameter")
    local = refine(problem, result.x)
    return analyse(problem, Search(local, [(local, 1)], 1, result.method))
