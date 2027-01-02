# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Crystal-field and Zeeman Hamiltonians: symmetry blocks, levels and parameter derivatives.

    H = sum_p p O_p (free ion) + sum_kq B^k_q C^k_q + mu_B B.(k L + g_s S)        (cm^-1, B in T)

The operators O_p are those of :meth:`starkfield.ion.Ion.operator`. At zero field H is block
diagonal in the symmetry-adapted basis of the point group and only one block per irrep is solved
(one per pair of time-reversal conjugate irreps). With a field the full matrix is used, split into
the connected components of its non-zero pattern.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from ._rotations import block_diagonal, time_reversal_matrix, wigner_d_su2
from .constants import G_S, MU_B
from .field import CrystalField
from .ion import _frozen
from .levels import (LevelScheme, equal_groups, finite_vector, free_ion_multiplets, rounding)
from .symmetry import PointGroup, param_name, parse_param

log = logging.getLogger(__name__)

#: kind of shell -> (a crystal-field parameter above this, in cm^-1, is warned about; the largest
#: published one in the tests, the library and the literature data of this package: Er3+ in CaF2,
#: U3+ in LaCl3, Cr3+ in Al2O3). Nothing published for 4d and 5d: they share the limit of 3d
_FIELD_SIZE = {"4f": (2e4, 1760.0), "5f": (5e4, 1340.0), "d": (2e5, 32000.0)}
_ACTINIDES = ("Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf")

__all__ = ["Hamiltonian", "BlockMatrices"]

_ZEEMAN = ("_Lx", "_Ly", "_Lz", "_Sx", "_Sy", "_Sz")
_RESERVED = ("Lx", "Ly", "Lz", "Sx", "Sy", "Sz", "Jx", "Jy", "Jz")  # not names of extra operators
_MAX_DESIGNS = 32       # assembled operator sets kept, one per block and set of parameter names


@dataclass(eq=False)
class _Sector:
    """An invariant subspace that is diagonalised on its own.

    ``rows`` are isometries (dim x size) onto the rows of an irrep, ``partner_rows`` those of the
    time-reversal conjugate irrep, whose eigenvectors are the complex conjugates. ``repeat`` is
    how often each level occurs inside the block (2 for Kramers-doubled blocks). The full space
    is described by ``rows = [None]``.
    """

    irrep: str | None
    rows: list
    partner_rows: list
    repeat: int
    size: int
    real: bool

    @property
    def degeneracy(self) -> int:
        return (len(self.rows) + len(self.partner_rows)) * self.repeat


@dataclass(frozen=True, eq=False)
class BlockMatrices:
    """One block as a linear function of the parameters: H(x) = constant + sum_n x_n derivatives[n].

    ``degeneracy`` is the degeneracy of each distinct level in the full spectrum; every level
    occurs ``repeat`` times in the block, so the level energies are ``eigvalsh(H)[::repeat]``.
    """

    irrep: str | None
    degeneracy: int
    repeat: int
    constant: np.ndarray
    derivatives: np.ndarray

    def matrix(self, x) -> np.ndarray:
        """H(x), dense."""
        return self.constant + np.tensordot(np.asarray(x, float), self.derivatives, 1)


def _derivative_of(ion) -> Hamiltonian:
    """A Hamiltonian for derivatives dB^k_q/dx, whose size says nothing about a parameter."""
    h = Hamiltonian(ion)
    h._size_said = True
    return h


class Hamiltonian:
    """H of one ion on a site of a given point-group symmetry.

    Parameters
    ----------
    ion : :class:`~starkfield.ion.Ion`.
    group : :class:`~starkfield.symmetry.PointGroup`, its name, or None (no symmetry, C1).
    truncate : None, or Emax in cm^-1. Keep only the free-ion multiplets up to Emax above the
        lowest one, each with all its 2J + 1 states. ``LevelScheme.truncation_error`` then
        estimates, level by level, how far the truncated energy lies above the full one.
    extra : ``{name: matrix}``, further operators in the basis of the ion (dense or sparse, unit
        coefficient = 1 cm^-1), e.g. :func:`starkfield.spin_dependent.spin_dependent_operators`.
        Their names are then parameters like any other (but not ``Lx`` ... ``Jz``). Each must be
        Hermitian, time-even and invariant under the group; ``ValueError`` says which condition
        fails.

    ``params`` arguments are ``dict[str, float]`` in cm^-1, a
    :class:`~starkfield.field.CrystalField`, or a sequence of these, e.g.
    ``(free_ion("Er3+"), field)``. Parameters tied by the group (B44 in Oh) are filled in; if
    given they must agree to 0.5 % and are then replaced by the exact value.

    >>> from starkfield import Ion
    >>> h = Hamiltonian(Ion("Yb3+"), "Oh")
    >>> h.solve({"zeta": 2900.0, "B40": 200.0}).degeneracy.tolist()
    [2, 4, 2, 4, 2]
    """

    def __init__(self, ion, group: PointGroup | str | None = None, *,
                 truncate: float | None = None, extra: Mapping | None = None):
        self.ion = ion
        self.group = PointGroup(group) if isinstance(group, str) else group
        if truncate is not None and not truncate >= 0:
            raise ValueError("truncate must be an energy of at least 0 cm^-1")
        self.truncate = truncate
        kmax = 2 * ion.l
        self._free_ion = set(ion.configuration.scalar_names)
        fields = {param_name(k, q, imag) for k in range(2, kmax + 1, 2) for q in range(k + 1)
                  for imag in (False, True) if q or not imag}
        self._ties = self.group.constraints(kmax) if self.group else {}
        self._allowed = set(self.group.allowed_parameters(kmax)) if self.group else fields
        self._extra = {name: self._checked(name, matrix, self._free_ion | fields)
                       for name, matrix in (extra or {}).items()}
        self._allowed |= set(self._extra)
        self._known = self._free_ion | fields | set(self._extra)
        self._sectors: list[_Sector] | None = None
        self._full = _Sector(None, [None], [], 1, ion.dim, False)
        self._operators: dict[str, sparse.csr_matrix] = {}
        self._block_operators: dict[tuple, sparse.csr_matrix] = {}
        self._designs: dict[tuple, sparse.csc_matrix] = {}
        self._size_said = False                    # a fit would repeat the warning at every step
        self._starts: frozenset = frozenset()      # names whose values are start values
        self._projections: dict[tuple, list] = {}

    def __repr__(self) -> str:
        group = self.group.name if self.group else None
        return (f"Hamiltonian({self.ion!r}, group={group!r}, truncate={self.truncate}"
                + (f", extra={list(self._extra)})" if self._extra else ")"))

    def _checked(self, name: str, matrix, taken: set) -> sparse.csr_matrix:
        """A user operator as CSR, after checking name, shape and symmetries.

        The block solver sees only the invariant, time-even part of an operator, so anything else
        would be dropped without notice.
        """
        if (not isinstance(name, str) or name in taken or name in _RESERVED
                or name.startswith("_")):
            raise ValueError(f"extra operator {name!r}: the name is taken or not allowed; "
                             "choose another")
        m = sparse.csr_matrix(matrix, copy=True)
        if m.shape != (self.ion.dim, self.ion.dim):
            raise ValueError(f"extra operator {name}: shape {m.shape}, but {self.ion.name} has "
                             f"{self.ion.dim} states in this basis")
        size = abs(m).max()
        if not np.isfinite(size):
            raise ValueError(f"extra operator {name}: entries must be finite")

        def require(difference, what):
            error = abs(difference).max()
            if error > 1e-8 * size:
                raise ValueError(f"extra operator {name} {what} "
                                 f"(relative error {error / size:.1g})")

        js = [level.J for level in self.ion.levels]
        require(m - m.conj().T, "is not Hermitian")
        theta = block_diagonal([time_reversal_matrix(j) for j in js])
        require(theta @ m.conj() - m @ theta, "is not time-even")
        for g in self.group.generators if self.group else ():
            u = PointGroup._lift(g)[0]        # all states have one parity, so it cancels
            rotation = block_diagonal([wigner_d_su2(j, u) for j in js])
            require(rotation @ m - m @ rotation, f"is not invariant under {self.group.name}")
        return m

    # ------------------------------------------------------------ parameters
    def resolve(self, params) -> dict[str, float]:
        """The independent non-zero parameters of ``params``, after checking names and symmetry."""
        values = self._as_dict(params)
        unknown = sorted(set(values) - self._known)
        if unknown:
            written = {re.sub(r"[_^:{}]", "", k).upper(): k for k in self._known}
            meant = [written[k] for n in unknown
                     if (k := re.sub(r"[_^:{}]", "", n).upper()) in written]
            raise ValueError(f"unknown parameters for {self.ion.name}: {', '.join(unknown)}"
                             + (f"; did you mean {', '.join(meant)}?" if meant else ""))
        if not np.all(np.isfinite(list(values.values()))):
            raise ValueError("parameters must be finite")
        forbidden = sorted(n for n, v in values.items()
                           if v and n not in self._free_ion and n not in self._allowed)
        if forbidden:
            raise ValueError(f"not allowed in {self.group.name}: {', '.join(forbidden)}")
        size = max((abs(v) for v in values.values()), default=0.0)
        for name, tie in self._ties.items():
            if name in values:
                expected = sum(c * values.get(free, 0.0) for free, c in tie.items())
                slack = 5e-3 * max(abs(values[name]), abs(expected)) + 1e-9 * size
                if abs(values[name] - expected) > slack:
                    raise ValueError(f"{self.group.name} requires {name} = {expected:.6g}")
        self._check_size(values)
        return {n: float(v) for n, v in values.items() if v and n not in self._ties}

    def _check_size(self, values: dict) -> None:
        """Warn, once, of a crystal-field parameter that cannot be one (every level, matrix and fit
        passes here)."""
        l = self.ion.l
        field = [n for n in values if n not in self._free_ion and n not in self._extra]
        if self._size_said or l not in (2, 3) or not field:
            return
        kind = "d" if l == 2 else "5f" if self.ion.name.startswith(_ACTINIDES) else "4f"
        limit, known = _FIELD_SIZE[kind]
        name = max(field, key=lambda n: abs(values[n]))
        if abs(values[name]) <= limit:
            return
        self._size_said = True
        what = f"the start value {name}" if name in self._starts else name
        log.warning("%s = %.3g cm^-1 (starkfield's convention) is %.2g times the largest published "
                    "crystal-field parameter of a %s ion that this package knows (%.5g cm^-1): "
                    "check the power of ten, the unit and the convention", what, values[name],
                    abs(values[name]) / known, "d" if kind == "d" else kind, known)

    def _as_dict(self, params) -> dict:
        if isinstance(params, str):
            raise ValueError(f"parameters must be a dict of values, not the text {params!r}")
        if isinstance(params, CrystalField):
            if params.convention != "starkfield":    # operator conventions need one multiplet
                params = params.to("starkfield",
                                   self.ion if self.ion.basis == "multiplet" else None)
            return dict(params.params)
        if isinstance(params, Mapping):
            return dict(params)
        merged: dict = {}
        for part in params:
            part = self._as_dict(part)
            if merged.keys() & part.keys():
                raise ValueError(f"given twice: {', '.join(sorted(merged.keys() & part.keys()))}")
            merged.update(part)
        return merged

    def _check_names(self, names) -> tuple[str, ...]:
        if isinstance(names, str):
            raise ValueError(f"names must be a list, not the text {names!r}")
        names = tuple(names)
        for name in names:
            if name not in self._known:
                raise ValueError(f"unknown parameter {name!r} for {self.ion.name}")
            if name in self._ties:
                raise ValueError(f"{name} is tied by {self.group.name}; use "
                                 f"{', '.join(self._ties[name])}")
            if name not in self._free_ion and name not in self._allowed:
                raise ValueError(f"not allowed in {self.group.name}: {name}")
        return names

    def _with_field(self, values: dict, B, k: float) -> tuple[dict, list[_Sector]]:
        """Add the Zeeman terms to ``values`` and choose the sectors."""
        field = np.zeros(3) if B is None else finite_vector(B, "B (tesla)")
        if not field.any():
            return values, self._symmetry_sectors()
        factors = MU_B * np.concatenate([k * field, G_S * field])
        zeeman = {name: float(f) for name, f in zip(_ZEEMAN, factors) if f}
        return values | zeeman, [self._full]

    # ------------------------------------------------------------ operators and blocks
    def operator(self, name: str) -> sparse.csr_matrix:
        """dH/dp in the basis of the ion, including the parameters tied to p.

        The arrays are read-only, because they are cached: ``.copy()`` before changing entries.
        """
        if name not in self._operators:
            op = self._bare_operator(name)
            for tied, tie in self._ties.items():
                if name in tie:
                    op = op + tie[name] * self._bare_operator(tied)
            self._operators[name] = _frozen(op.tocsr())
        return copy(self._operators[name])

    def _bare_operator(self, name: str):
        if name in _ZEEMAN:
            return self.ion.operator(name[1:])
        if name in self._free_ion:
            return self.ion.operator(name)
        if name in self._extra:
            return self._extra[name]
        k, q, imag = parse_param(name)
        c = self.ion.C(k, q)
        if q == 0:
            return c
        partner = (-1) ** q * self.ion.C(k, -q)
        return 1j * (c - partner) if imag else c + partner

    def _symmetry_sectors(self) -> list[_Sector]:
        if self._sectors is None:
            group = self.group or PointGroup("C1")
            blocks = group.adapted_basis(self.ion).blocks
            self._sectors = []
            for i, block in enumerate(blocks):
                if block.partner < i:
                    continue
                other = blocks[block.partner] if block.partner > i else None
                label = f"{block.irrep}+{other.irrep}" if other else block.irrep
                self._sectors.append(_Sector(
                    label, block.rows, other.rows if other else [],
                    2 if block.kind == "b" else 1, block.size, block.real))
        return self._sectors

    def _block_operator(self, sector: _Sector, name: str) -> sparse.csr_matrix:
        """rows[0]^+ (dH/dp) rows[0]."""
        v = sector.rows[0]
        if v is None:
            return self.operator(name)
        key = (sector.irrep, name)
        if key not in self._block_operators:
            op = self.operator(name)
            m = (v.conj().T @ (op @ v)).tocsr()
            # against the operator: a block that is zero by symmetry holds only rounding
            scale = np.abs(op.data).max(initial=0.0)
            if sector.real and np.iscomplexobj(m):
                if np.abs(m.data.imag).max(initial=0.0) > 1e-10 * scale:
                    raise RuntimeError(f"block {sector.irrep} of {name} is not real")
                m = m.real
            m.data[np.abs(m.data) < 1e-13 * scale] = 0
            m.eliminate_zeros()
            self._block_operators[key] = m
        return self._block_operators[key]

    def _assemble(self, sector: _Sector, values: dict) -> np.ndarray:
        """Dense block of H: the flattened block operators are the columns of one sparse matrix."""
        size = sector.size
        if not values:
            return np.zeros((size, size))
        names = sorted(values)                 # one design for every order of the parameters
        key = (sector.irrep, *names)
        if key not in self._designs:
            columns = [self._block_operator(sector, n).reshape((size * size, 1)) for n in names]
            if len(self._designs) >= _MAX_DESIGNS:
                del self._designs[next(iter(self._designs))]       # the oldest
            self._designs[key] = sparse.hstack(columns, format="csc")
        weights = np.array([values[n] for n in names], float)
        return (self._designs[key] @ weights).reshape(size, size)

    # ------------------------------------------------------------ diagonalisation
    def _cutoff(self, free: dict) -> float:
        """Energy halfway between the highest retained and the lowest discarded multiplet.

        The multiplet energies are the same whatever the group and the block, so every block of
        every group keeps the same states. Multiplets equal within rounding stay together.
        """
        e = np.concatenate([part[2] for part in free_ion_multiplets(self.ion, free)])
        group = equal_groups(e)
        kept = group <= group[e <= e.min() + self.truncate + rounding(e)].max()
        return np.inf if kept.all() else (e[kept].max() + e[~kept].min()) / 2

    def _free_ion_split(self, sectors: list[_Sector], values: dict) -> list:
        """(kept vectors P, discarded vectors Q, discarded energies) of H_free per sector."""
        free = {n: v for n, v in values.items() if n in self._free_ion}
        key = (sectors[0].irrep, tuple(free.items()))
        if key not in self._projections:
            solved = [_eigh(self._assemble(s, free), split=True) for s in sectors]
            limit = self._cutoff(free)
            self._projections = {key: [(v[:, e <= limit], v[:, e > limit], e[e > limit])
                                       for e, v in solved]}      # keep the latest only
        return self._projections[key]

    def _solve_sectors(self, sectors, values: dict, vectors: bool):
        """Per sector (eigenvalues, eigenvectors in the block basis, truncation error)."""
        splits = self._free_ion_split(sectors, values) if self.truncate is not None else None
        for i, sector in enumerate(sectors):
            h = self._assemble(sector, values)
            if splits is None:
                e, v = _eigh(h, sector is self._full, vectors)
                yield e, v, None
                continue
            kept, dropped, dropped_e = splits[i]
            hp = h @ kept
            e, c = _eigh(kept.conj().T @ hp, sector is self._full)
            residual = np.abs(dropped.conj().T @ (hp @ c)) ** 2      # |<a|V|psi_i>|^2
            gap = dropped_e[:, None] - e
            # second-order (Loewdin) shift; no estimate if a discarded state is not above E_i
            ratio = np.where(gap > 0, residual / np.where(gap > 0, gap, 1), np.inf)
            yield e, kept @ c, ratio.sum(axis=0)

    def _ordered_levels(self, solved: list, sectors: list):
        """Level energies of all sectors in ascending order, with their (sector, position).

        Levels equal within rounding are listed in the order of the sectors, so that the irreps do
        not depend on rounding; the energies themselves always ascend.
        """
        energies, owner, position = [], [], []
        for i, (sector, (e, *_)) in enumerate(zip(sectors, solved)):
            level = e.reshape(-1, sector.repeat).mean(axis=1)
            energies.append(level)
            owner.append(np.full(len(level), i))
            position.append(np.arange(len(level)))
        energies, owner, position = map(np.concatenate, (energies, owner, position))
        order = np.lexsort((owner, equal_groups(energies)))
        return np.sort(energies), owner[order], position[order]

    # ------------------------------------------------------------ public
    def matrix(self, params, B=None, *, k: float = 1.0, csr: bool = False):
        """Full Hamiltonian in the basis of the ion (cm^-1), dense or CSR. Never truncated.

        B: magnetic field in tesla; k: orbital reduction factor in mu_B B.(k L + g_s S).
        """
        values, _ = self._with_field(self.resolve(params), B, k)
        total = sparse.csr_matrix((self.ion.dim, self.ion.dim))
        for name, value in values.items():
            total = total + value * self.operator(name)
        return total.tocsr() if csr else total.toarray()

    def energies(self, params, B=None, *, k: float = 1.0) -> np.ndarray:
        """Level energies (cm^-1), ascending, one per symmetry level (no eigenvectors)."""
        values, sectors = self._with_field(self.resolve(params), B, k)
        solved = list(self._solve_sectors(sectors, values, vectors=False))
        return self._ordered_levels(solved, sectors)[0]

    def solve(self, params, B=None, *, vectors: bool = True, k: float = 1.0) -> LevelScheme:
        """Levels, degeneracies, irreps and (optionally) eigenvectors.

        At zero field a level is one eigenvalue of one symmetry block; degeneracies that the
        declared group does not require appear as separate levels of equal energy. With a field
        every state is a level of degeneracy 1 and the irreps are None.
        """
        values, sectors = self._with_field(self.resolve(params), B, k)
        solved = list(self._solve_sectors(sectors, values, vectors))
        energies, owner, position = self._ordered_levels(solved, sectors)
        degeneracy = np.array([sectors[i].degeneracy for i in owner])
        error = None
        if self.truncate is not None:
            error = np.array([solved[i][2][p * sectors[i].repeat] for i, p in zip(owner, position)])
        states = self._level_vectors(solved, sectors, owner, position) if vectors else None
        return LevelScheme(self.ion, energies, degeneracy, tuple(sectors[i].irrep for i in owner),
                           states, {n: v for n, v in values.items() if n not in _ZEEMAN},
                           np.zeros(3) if B is None else np.array(B, float), k, error)

    def _field_blocks(self, params, fields: np.ndarray, k: float) -> list[tuple]:
        """H(B) = constant + sum_a B_a slopes[a] on each subspace that no field of a path leaves.

        List of (states, constant, slopes): ``states`` (dim, size) spans the subspace, the dense
        matrices are in its basis, and ``slopes`` is {axis: matrix} for the axes in use. For fields
        along a symmetry axis the subspaces are small and need not be found anew at each field.
        """
        values = self.resolve(params)
        constant = self._assemble(self._full, values)
        slopes = {a: (MU_B * (k * self.operator(_ZEEMAN[a])
                              + G_S * self.operator(_ZEEMAN[a + 3]))).toarray()
                  for a in np.flatnonzero(fields.any(axis=0))}
        states = sparse.identity(self.ion.dim, format="csc")
        if self.truncate is not None:
            states = self._free_ion_split([self._full], values)[0][0]
            constant = states.conj().T @ constant @ states
            slopes = {a: states.conj().T @ m @ states for a, m in slopes.items()}
        pattern = sum(((m != 0) for m in slopes.values()), constant != 0)
        count, label = connected_components(sparse.csr_matrix(pattern), directed=False)
        blocks = [np.flatnonzero(label == c) for c in range(count)]
        return [(states[:, i], constant[np.ix_(i, i)],
                 {a: m[np.ix_(i, i)] for a, m in slopes.items()}) for i in blocks]

    def _level_vectors(self, solved, sectors, owner, position) -> np.ndarray:
        """Eigenvectors in the ion basis, shape (dim, n_states), grouped by level."""
        expanded = []
        for sector, (_, v, _) in zip(sectors, solved):
            if sector.rows[0] is None:
                expanded.append([v])
            else:
                expanded.append([np.asarray(r @ v) for r in sector.rows]
                                + [np.asarray(r @ v.conj()) for r in sector.partner_rows])
        dtype = np.result_type(*(x for parts in expanded for x in parts))
        total = sum(sectors[i].degeneracy for i in owner)
        out = np.empty((self.ion.dim, total), dtype)
        column = 0
        for i, p in zip(owner, position):
            repeat = sectors[i].repeat
            for part in expanded[i]:
                out[:, column:column + repeat] = part[:, p * repeat:(p + 1) * repeat]
                column += repeat
        return out

    def eigenstates(self, params, B=None, k: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """(energies of all states, eigenvectors in the ion basis), ascending."""
        scheme = self.solve(params, B, k=k)
        return scheme.states, scheme.vectors

    def jacobian(self, params, names, B=None, k: float = 1.0) -> np.ndarray:
        """d(level energy)/d(parameter), shape (n_levels, n_params), rows as in ``energies``.

        Hellmann-Feynman, dE/dp = <psi|dH/dp|psi>. Eigenvalues of one block that are equal within
        rounding (Kramers pairs, accidental multiplets) all get the trace of dH/dp over their
        eigenspace divided by its size, which is the exact derivative of their barycentre; the
        individual derivatives do not exist there. A parameter with ties (B40 in Oh) includes the
        tied operators. With ``truncate``, derivatives with respect to free-ion parameters
        neglect the change of the retained basis.
        """
        names = self._check_names(names)
        values, sectors = self._with_field(self.resolve(params), B, k)
        solved = list(self._solve_sectors(sectors, values, vectors=True))
        _, owner, position = self._ordered_levels(solved, sectors)
        per_sector = []
        for sector, (e, v, _) in zip(sectors, solved):
            d = np.array([np.einsum("ij,ij->j", v.conj(), self._block_operator(sector, n) @ v).real
                          for n in names]).reshape(len(names), len(e)).T
            d = _cluster_mean(d, e).reshape(-1, sector.repeat, len(names))
            per_sector.append(d.mean(axis=1))
        return np.array([per_sector[i][p] for i, p in zip(owner, position)])

    def blocks(self, names, fixed=None, B=None, k: float = 1.0) -> list[BlockMatrices]:
        """Every independent block as constant + sum_n x_n D_n, dense, real where possible.

        ``names``: the variable parameters x (independent ones; ties are included in D_n).
        ``fixed``: the other parameters. Together the blocks hold each distinct level once
        (see :class:`BlockMatrices`).
        """
        names = self._check_names(names)
        values = {} if fixed is None else self.resolve(fixed)
        if set(names) & set(values):
            raise ValueError(f"both fixed and variable: {', '.join(set(names) & set(values))}")
        if self.truncate is not None and set(names) & self._free_ion:
            raise ValueError("with truncate, the retained basis depends on the free-ion "
                             "parameters; they cannot be variable in blocks()")
        values, sectors = self._with_field(values, B, k)
        splits = self._free_ion_split(sectors, values) if self.truncate is not None else None
        out = []
        for i, sector in enumerate(sectors):
            constant = self._assemble(sector, values)
            matrices = [self._block_operator(sector, n).toarray() for n in names]
            if splits is not None:
                kept = splits[i][0]
                constant = kept.conj().T @ constant @ kept
                matrices = [kept.conj().T @ m @ kept for m in matrices]
            derivatives = (np.array(matrices) if matrices
                           else np.zeros((0, *constant.shape)))
            out.append(BlockMatrices(sector.irrep, sector.degeneracy, sector.repeat,
                                     constant, derivatives))
        return out

    def evaluate_many(self, X, names, fixed=None, B=None, k: float = 1.0) -> np.ndarray:
        """Level energies for many parameter vectors, shape (len(X), n_levels), rows ascending.

        X[m, n] is the value of ``names[n]`` in set m; ``fixed`` holds the other parameters.
        """
        X = np.atleast_2d(np.asarray(X, float))
        names = self._check_names(names)
        if X.shape[1] != len(names):
            raise ValueError(f"X must have {len(names)} columns")
        if not np.isfinite(X).all():
            raise ValueError("parameters must be finite")
        if self.truncate is not None and set(names) & self._free_ion:
            base = {} if fixed is None else self.resolve(fixed)
            return np.array([self.energies(base | dict(zip(names, x)), B, k=k) for x in X])
        out = []
        for block in self.blocks(names, fixed, B, k):
            size = len(block.constant)
            flat = sparse.csr_matrix(block.derivatives.reshape(len(names), size * size).T)
            chunk = max(1, 2_000_000 // max(size * size, 1))
            levels = []
            for start in range(0, len(X), chunk):
                part = X[start:start + chunk]
                stack = (flat @ part.T).T.reshape(len(part), size, size) + block.constant
                e = np.linalg.eigvalsh(stack)
                levels.append(e.reshape(len(part), -1, block.repeat).mean(axis=2))
            out.append(np.vstack(levels))
        return np.sort(np.hstack(out), axis=1)

    def export(self, path, params=None, overwrite: bool = False) -> None:
        """Write the matrix of every parameter to ``path``: ``.npz``, ``.h5`` or ``.json``.

        The file holds dH/dp for each independent parameter p (cm^-1), L and S for the Zeeman term,
        the basis states and the conventions; see :mod:`starkfield.export` for the layout. With
        ``params`` only the matrices of its non-zero parameters are written, and their values too.
        The matrices are those of the whole basis, also with ``truncate``. An existing file raises
        ``FileExistsError`` unless ``overwrite``.
        """
        from .export import write_matrices
        write_matrices(self, path, params, overwrite)

    def symbolic(self, i: int, j: int):
        """<i|H|j> at zero field as a formula, ``(text, latex)``, linear in the parameters.

        Coefficients are written as exact square roots of rational numbers where one fits to 1e-12
        (:func:`starkfield.export.exact_root`), else as decimals. Alternative versions of an
        operator (``M0_soo``, ``M0_cw``, ``T2p``, ...) are left out.

        >>> from starkfield import Ion
        >>> Hamiltonian(Ion.shell(1, 1), "C2v").symbolic(0, 0).text
        'E0 - zeta + 2*alpha'
        """
        from .export import matrix_element
        return matrix_element(self, i, j)


def _eigh(h: np.ndarray, split: bool = False, vectors: bool = True):
    """eigh of a Hermitian matrix; with ``split`` each connected component on its own."""
    if split:
        count, label = connected_components(sparse.csr_matrix(h != 0), directed=False)
        if count > 1:
            e = np.empty(len(h))
            v = np.zeros(h.shape, h.dtype) if vectors else None
            start = 0
            for c in range(count):
                index = np.flatnonzero(label == c)
                stop = start + len(index)
                part_e, part_v = _eigh(h[np.ix_(index, index)], vectors=vectors)
                e[start:stop] = part_e
                if vectors:
                    v[index, start:stop] = part_v
                start = stop
            order = np.argsort(e, kind="stable")
            return e[order], v[:, order] if vectors else None
    if not vectors:
        return np.linalg.eigvalsh(h), None
    return np.linalg.eigh(h)


def _cluster_mean(values: np.ndarray, energies: np.ndarray) -> np.ndarray:
    """Replace the rows of each degenerate cluster of sorted ``energies`` by their mean."""
    edges = np.flatnonzero(np.diff(equal_groups(energies))) + 1
    out = values.copy()
    for start, stop in zip(np.r_[0, edges], np.r_[edges, len(energies)]):
        out[start:stop] = values[start:stop].mean(axis=0)
    return out
