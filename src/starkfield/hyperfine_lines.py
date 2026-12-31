# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Optical lines between the hyperfine levels of two crystal-field levels, at any field.

The light couples to the electrons alone, D x 1 and mu x 1 (D and mu as in
:class:`starkfield.optical.Transitions`); the moment of the nucleus, about 1/1836 of that of an
electron, is left out.

Which states. Each group gets a model space: the crystal-field levels of the J multiplets of its
levels and, again and again, every level closer than 500 cm^-1 to one in the space. Inside the
space the states have all orders of V, the hyperfine and electronic Zeeman terms. The levels
outside are folded into H in second order (as :func:`~starkfield.hyperfine.hyperfine_levels` does
for a group) and mixed into the states in first order,

    |Psi> = |p> + sum_r |r> <r|V|p> / (E_p - E_r),     p in the space, r outside,

so that <Psi_u|D|Psi_l> is linear in B between the states of the two spaces. The states of a group
are the eigenstates with most weight in its levels. A space of the group alone would not do: the
mixing of the levels of one multiplet is large, and a weak line needs all its orders.
method="full" diagonalises all levels of the scheme instead. Against it, up to 7 T, lines above 1e-3
of the strongest agreed to 1e-4 and line positions to 10 kHz (167Er and Er without a nucleus in
CaF2; 171Yb, 141Pr and 151Eu in crystal fields without symmetry). The levels outside a space enter
the strengths in first order only: a warning is logged when their weight in a state exceeds 1e-5,
below which lines were right to 1 % even in model spaces made too small on purpose.
Line positions carry the warning of hyperfine_levels about second order. Its estimate was 17 times the
error or more here (Pr, Nd and Tm, 0.5 to 15 T) and passed 10 MHz above 7 T only.

Degenerate states (closer than 1 kHz, or than rounding in a large diagonalisation) share their
strengths evenly, so that no number depends on the eigenvectors that a computer returns. Levels
some kHz apart (173Yb at B = 0) are resolved only to rounding: 1e-5 of a strength or better.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import eigh

from .constants import GHZ
from .hyperfine import (Isotope, SpinHamiltonian, SpinSystem, _bare_system, _elements, _field,
                        _group, _of_group, _prepare, _second_order_system, _shared, _spin, _states,
                        _warn_open_shell, branching)
from .levels import rounding
from .optical import Transitions, einstein_a

__all__ = ["HyperfineLines", "LinesAtField"]

log = logging.getLogger(__name__)

#: States closer than this (GHz) count as one level.
_RESOLUTION = 1e-6
#: A level closer than this (cm^-1) to one of a model space belongs to it.
_GAP = 500.0
#: What helps against levels outside the model space that come close in a high field.
_REMEDY = "compare with method='full'"
#: Weight of the levels outside the model space above which a warning is logged.
_OUTSIDE = 1e-5


class HyperfineLines:
    """The lines between the hyperfine levels of two crystal-field levels, prepared for many fields.

    Parameters
    ----------
    scheme : zero-field :class:`~starkfield.levels.LevelScheme` with eigenvectors.
    isotope : name ("167Er") or :class:`~starkfield.hyperfine.Isotope`; None for an ion without
        nuclear spin, which leaves the electronic Zeeman levels.
    lower, upper : crystal-field level (index) or levels of each group; ``upper`` lies above.
    A, group : intensity parameters A^lambda_tp (cm) and the site group to check them against, as
        in :class:`~starkfield.optical.Transitions`. Without A there is magnetic dipole only.
    method : "second-order" (the model space of the module docstring) or "full", all levels of the
        scheme: the check, slow for a large shell.
    r3, kappa, R_Q, gamma_inf, lattice : as in :func:`~starkfield.hyperfine.hyperfine_levels`.

    ``lower_system`` and ``upper_system`` are the :class:`~starkfield.hyperfine.SpinSystem` of the
    two model spaces; their levels include those of the other crystal-field levels in the space.
    ``centre`` is the crystal-field energy from ``lower[0]`` to ``upper[0]`` in cm^-1.

    >>> from starkfield import Hamiltonian, Ion, free_ion
    >>> field = {"B20": -380, "B40": 1230, "B44": -1110, "B60": -310, "B64": 20}
    >>> yb = Hamiltonian(Ion("Yb3+"), "D2d").solve({**free_ion("Yb3+"), **field})
    >>> lines = HyperfineLines(yb, None, 0, 4, A={"A232i": 1e-11})
    >>> lines.at((0, 0, 0.1)).strength("pi").shape                    # [upper, lower]
    (2, 2)
    """

    _warned = 0.0                  # weight outside the model space at the last warning
    _rows = (None, None)           # rows of the two systems that belong to the groups' levels

    def __init__(self, scheme, isotope, lower, upper, A=None, group=None,
                 method: str = "second-order", *, r3: float | None = None, kappa: float = 0.0,
                 R_Q: float = 0.0, gamma_inf: float | None = None, lattice=None):
        if method not in ("second-order", "full"):
            raise ValueError("method must be 'second-order' or 'full'")
        options = dict(r3=r3, kappa=kappa, R_Q=R_Q, gamma_inf=gamma_inf, lattice=lattice)
        if isotope is None:
            isotope, options["r3"] = Isotope("no nucleus", 0.0, 0.0), 0.0
        nucleus, couplings = _prepare(scheme, isotope, options)
        low, up = _group(scheme, lower), _group(scheme, upper)
        if set(low) & set(up) or scheme.energies[up].min() <= scheme.energies[low].max():
            raise ValueError(f"the upper levels {up} must all lie above the lower levels {low}")
        light = Transitions(scheme, A=A, group=group)
        if not A:
            log.warning("no intensity parameters A: the electric-dipole part of every line is "
                        "missing, and it is often the larger one")
        _warn_open_shell(scheme, [nucleus], options)
        self.name, self.levels, self.method = nucleus.name, (low, up), method
        self.centre = float(scheme.energies[up[0]] - scheme.energies[low[0]])
        self._build(scheme, couplings, np.concatenate([light.ed, light.md]), method)

    def _build(self, scheme, couplings, dipole, method):
        """The two model spaces and the dipole between them; ``dipole`` is 6 x states x states."""
        n_i = len(couplings.nuclear)
        sides = [_side(scheme, group, couplings, method) for group in self.levels]
        low, up = sides
        self.lower_system, self.upper_system = low.system, up.system
        self._rows = tuple(np.flatnonzero(side.inside) for side in sides)
        between = dipole[:, up.states][:, :, low.states]

        if low.omega.shape[1] or up.omega.shape[1]:
            # D_eff(B) = D + Omega_u^+ D + D Omega_l, four parts: constant and per tesla of B
            one = np.eye(n_i)
            effective = np.zeros((4, 6, up.system.dim, low.system.dim), complex)
            effective[0] = [np.kron(d, one) for d in between]
            for part, (left, right) in enumerate(zip(up.omega, low.omega)):
                left, right = (w.reshape(-1, n_i, w.shape[1]) for w in (left, right))  # r, m_I, p
                for c, d in enumerate(dipole):
                    add = np.einsum("ar,rnx->anx", d[np.ix_(up.states, low.rest)], right)
                    effective[part, c] += add.reshape(effective.shape[2:])
                    add = np.einsum("rnx,rb->xbn", left.conj(), d[np.ix_(up.rest, low.states)])
                    effective[part, c] += add.reshape(effective.shape[2:])

            def amplitude(b, x_l, x_u):
                return x_u.conj().T @ np.tensordot(b, effective, 1) @ x_l
        else:                                               # nothing outside: no matrices to keep
            def amplitude(b, x_l, x_u):
                return _amplitudes(between, x_u, x_l, n_i)

        def solve(B):
            b = np.r_[1.0, B]
            energies, states, weights = [], [], [0.0]
            for side in sides:
                found, vectors, chosen = _of_group(side.system.hamiltonian(B), side.inside)
                if chosen is None:
                    raise ValueError(f"at B = {B} T the states of a group are not mainly in its "
                                     "levels any more; include the levels that they mix with")
                x = vectors[:, chosen]
                energies.append(found[chosen])
                states.append(x)
                if side.gram is not None:
                    outside = np.tensordot(np.outer(b, b), side.gram, 2)
                    weights.append(float(np.sum(x.conj() * (outside @ x), axis=0).real.max()))
            return energies, states, amplitude(b, *states), max(weights), None

        self._solve = solve
        self._resolution = max(_RESOLUTION, *(rounding(s.system.H0.diagonal()) for s in sides))

    @classmethod
    def from_tensors(cls, lower: SpinHamiltonian, upper: SpinHamiltonian, ed=None, md=None,
                     centre: float | None = None) -> HyperfineLines:
        """The lines between two spin Hamiltonians, for example from a paper.

        Parameters
        ----------
        lower, upper : :class:`~starkfield.hyperfine.SpinHamiltonian` of one nucleus, of one site
            and in the same axes.
        ed, md : the electronic part of <upper|-D|lower> (cm) and <upper|mu|lower>/mu_B, Cartesian
            as in :class:`~starkfield.optical.Transitions`. Two singlets: one vector (3,) each, a
            factor common to all lines, so that the relative strengths are those of
            :func:`~starkfield.hyperfine.branching`; both may be left out. With doublets: arrays
            (3, n_upper, n_lower), n = 2 for a doublet, in the states m_S = -1/2, +1/2 of the S
            of each tensor.
        centre : energy of the line without hyperfine structure, cm^-1; needed for rates in s^-1.

        Time reversal. For two Kramers doublets an electric component is a0 + i a.sigma with real
        a0 and a, a magnetic one i m0 + m.sigma with real m0 and m (sigma = 2 S, S in the states
        above), all six components up to one common phase of the two doublets. Other matrices are
        refused; ``ed`` and ``md`` are each judged against their own size. A pair counts as Kramers
        if neither tensor has a splitting D and each g has at least two principal values other than
        0; else the matrices are taken as given.

        Signs. Levels do not show the signs of g (of M for a singlet), and papers often print
        magnitudes; the strengths depend on them and on the axes of S in which ``ed`` and ``md``
        are given. A warning says so unless both tensors have ``signs_known=True``.

        The method of the singlets assumes one electronic factor, which fails for singlets that
        the hyperfine coupling mixes (see :func:`~starkfield.hyperfine.branching`).
        """
        for h in (lower, upper):
            if not isinstance(h, SpinHamiltonian):
                raise ValueError("lower and upper are SpinHamiltonian objects, from "
                                 "spin_hamiltonian() or SpinHamiltonian.from_tensors()")
        if lower.I != upper.I:
            raise ValueError("both states belong to one nucleus, but their spins are "
                             f"{lower.I:g} and {upper.I:g}")
        if centre is not None and not (np.isfinite(centre) and centre > 0):
            raise ValueError("centre is the energy of the optical line in cm^-1, a positive number")
        sizes = tuple(1 if h.g is None else 2 for h in (upper, lower))
        singlets = sizes == (1, 1)
        if ed is None and md is None and not singlets:
            raise ValueError("give ed or md: with an electron spin the strengths depend on the "
                             f"dipole matrices, of shape (3, {sizes[0]}, {sizes[1]})")
        dipole = np.zeros((6, *sizes), complex)
        for start, value, name in ((0, ed, "ed"), (3, md, "md")):
            if value is None:
                continue
            value = np.asarray(value, complex)
            if singlets and value.shape == (3,):
                value = value[:, None, None]
            if value.shape != (3, *sizes) or not np.isfinite(value).all():
                raise ValueError(f"{name} must be finite and of shape (3, {sizes[0]}, {sizes[1]})")
            dipole[start:start + 3] = value
        if all(_is_kramers(h) for h in (lower, upper)):
            _check_time_reversal(dipole)
        if not (lower.signs_known and upper.signs_known):
            log.warning("the signs of these tensors are not known: the strengths depend on the "
                        "signs of g (of M for a singlet) and on the axes of S in which ed and md "
                        "are given, and papers often print magnitudes")
        lower, upper = (replace(h, signs_known=True) for h in (lower, upper))   # said once

        out = object.__new__(cls)
        out.name, out.levels, out.method = f"I = {lower.I:g}", None, "tensors"
        out.centre = None if centre is None else float(centre)
        out.lower_system, out.upper_system = lower.system(), upper.system()
        out._resolution = _RESOLUTION
        n_i = round(2 * lower.I) + 1
        no_dipole = ed is None and md is None

        def solve(B):
            (e_l, v_l), (e_u, v_u) = (eigh(s.hamiltonian(B))
                                      for s in (out.lower_system, out.upper_system))
            amplitude = _amplitudes(dipole, v_u, v_l, n_i)
            relative = branching(lower, upper, B).T if no_dipole else None
            return (e_l, e_u), (v_l, v_u), amplitude, 0.0, relative

        out._solve = solve
        return out

    def __repr__(self) -> str:
        where = "" if self.levels is None else (f", crystal-field levels {self.levels[0]} -> "
                                                f"{self.levels[1]}")
        at = "" if self.centre is None else f", centre {self.centre:.2f} cm^-1"
        return (f"HyperfineLines({self.name}{where}, {self.method}, {self.lower_system.dim} x "
                f"{self.upper_system.dim} states{at})")

    def at(self, B=(0.0, 0.0, 0.0)) -> LinesAtField:
        """The levels and lines in the field B (tesla, the axes of the crystal field)."""
        out = self._at(_field(B))
        for system, energies in ((self.lower_system, out.lower_energies),
                                 (self.upper_system, out.upper_energies)):
            system._check([out.B], [energies], remedy=_REMEDY)
        return out

    def _at(self, B) -> LinesAtField:
        """:meth:`at` without a word about second order in the energies."""
        (e_l, e_u), (v_l, v_u), amplitude, admixture, relative = self._solve(B)
        if admixture > max(_OUTSIDE, 10 * self._warned):       # and again when much worse
            self._warned = admixture
            log.warning("at B = %s T crystal-field levels outside the model space have a weight of "
                        "%.2g in the states. They enter the strengths in first order only, and weak "
                        "lines can be wrong by per cent or more: compare with method='full'",
                        B, admixture)
        return LinesAtField(B, self.centre, e_l, e_u, amplitude[:3], amplitude[3:], v_l, v_u,
                            admixture, relative, self._resolution)


@dataclass(eq=False)
class LinesAtField:
    """Levels and lines of :class:`HyperfineLines` at one field. Tables are indexed [upper, lower],
    states by ascending energy from 0.

    lower_energies, upper_energies : GHz, each from the crystal-field energy of the lowest level of
        its group (from tensors: as their Hamiltonian gives them).
    ed, md : (3, n_upper, n_lower), <u|-D|l> in cm and <u|mu|l>/mu_B, between the states
        ``upper_states`` and ``lower_states`` (columns, in the basis of the two systems). Their
        phases, and their mixture inside a degenerate level, are those of this diagonalisation: use
        :meth:`strength`.
    admixture : largest weight in a state of the crystal-field levels outside its model space
        (0 for "full" and for tensors).
    centre : cm^-1 or None.
    """

    B: np.ndarray
    centre: float | None
    lower_energies: np.ndarray
    upper_energies: np.ndarray
    ed: np.ndarray
    md: np.ndarray
    lower_states: np.ndarray
    upper_states: np.ndarray
    admixture: float
    _relative: np.ndarray | None             # two singlets without ed and md: branching()
    _resolution: float

    def __post_init__(self):
        self._low, self._up = (_shared(e, self._resolution)
                               for e in (self.lower_energies, self.upper_energies))

    @property
    def frequency(self) -> np.ndarray:
        """E_upper - E_lower in GHz from the centre of the line, [upper, lower]."""
        return self.upper_energies[:, None] - self.lower_energies[None, :]

    def _share(self, table):
        return self._up @ table @ self._low.T

    def strength(self, pol="isotropic", k=None, n: float = 1.0,
                 local: str = "virtual") -> np.ndarray:
        """|L_f E.d + n mu.(k x E)/c|^2 / e^2 (cm^2) of every line, [upper, lower], for a
        travelling wave; pol, k, n and local as in
        :meth:`starkfield.optical.Transitions.intensity`.

        For two singlets without ``ed`` and ``md`` there is no dipole: the result is then
        :func:`~starkfield.hyperfine.branching` (rows the upper level, each summing to 1), the
        relative strength for every polarisation.
        """
        _check_index(n)
        if self._relative is not None:
            return self._relative.copy()
        every = (np.arange(len(self.upper_energies)), np.arange(len(self.lower_energies)))
        return self._share(Transitions._intensity(self, *every, pol, k, n, local))

    def _energies(self) -> np.ndarray:
        """Photon energy of every line in cm^-1; 1 for all if the centre is not known."""
        if self.centre is None:
            return np.ones_like(self.frequency)
        energies = self.centre + self.frequency * GHZ
        if energies.min() <= 0:
            raise ValueError(f"the centre {self.centre:g} cm^-1 is below a hyperfine splitting; "
                             "give the energy of the optical line")
        return energies

    def _emission(self, n, local) -> np.ndarray:
        """Rates of all directions and polarisations, in s^-1 if the centre is known."""
        _check_index(n)
        s_ed, s_md = (self._share(np.sum(np.abs(m) ** 2, axis=0)) for m in (self.ed, self.md))
        a_ed, a_md = einstein_a(self._energies(), s_ed, s_md, 1, n, local)
        return a_ed + a_md

    def rates(self, n: float = 1.0, local: str = "virtual") -> np.ndarray:
        """Spontaneous rate of every line in s^-1, [upper, lower], all directions and
        polarisations. n: refractive index."""
        if self.centre is None or self._relative is not None:
            raise ValueError("rates in s^-1 need the dipole (ed, md) and the centre in cm^-1; "
                             "branching() works without them")
        return self._emission(n, local)

    def branching(self, upper: int | None = None, pol=None, k=None, n: float = 1.0,
                  local: str = "virtual") -> np.ndarray:
        """Fraction of the decay of an upper state that ends in each lower state of this pair of
        groups: rows (upper) sum to 1; with ``upper`` that row alone.

        pol None: all directions and polarisations (rates). Else the decay into light of that
        polarisation and direction only, a travelling wave, as for a detector behind a polariser.
        Decay to crystal-field levels outside ``lower`` is not counted. n sets the ratio of
        electric to magnetic dipole.
        """
        if pol is None:
            if k is not None:
                raise ValueError("k belongs to a polarisation: give pol as well")
            table = self._relative if self._relative is not None else self._emission(n, local)
        else:
            table = self.strength(pol, k, n, local)
            if self._relative is None:
                table = table * self._energies() ** 3
        least = 1e-20 * table.max()
        table = table if upper is None else table[upper]
        total = table.sum(axis=-1, keepdims=True)
        if np.any(total <= least):
            raise ValueError("no light of this kind leaves an upper state for the lower group")
        return table / total

    def lambda_ratio(self, upper: int, a: int, b: int, pol="isotropic", k=None, n: float = 1.0,
                     local: str = "virtual") -> float:
        """strength(upper <- a) / strength(upper <- b): how a Lambda system splits its strength
        between the two lower states a and b, for light of polarisation ``pol``."""
        if self._low[a, b]:
            raise ValueError(f"the lower states {a} and {b} are one degenerate level: apply a "
                             "field, or choose states of two levels")
        table = self.strength(pol, k, n, local)
        first, second = float(table[upper, a]), float(table[upper, b])
        if max(first, second) <= 1e-20 * table.max():
            raise ValueError(f"neither line to upper state {upper} is allowed for this light")
        return first / second if second else float("inf")

    def cyclicity(self, upper: int, lower: int, pol=None, k=None, n: float = 1.0,
                  local: str = "virtual") -> float:
        """Mean number of cycles 1/(1 - beta) before the ion leaves the lower level of ``lower``.

        beta = fraction of the decays of ``upper`` that return to the level of the state ``lower``
        (to any state of it, if it is degenerate); beta = 1 - 1/cyclicity. Only decay inside this
        pair of groups is counted. If a fraction f of all decays of ``upper`` ends in this lower
        group and the rest is lost for the cycle, the number is 1/(1 - f beta). Infinite if the
        line is closed. pol, k: count only the decay into that light, see :meth:`branching`.
        """
        row = self.branching(upper, pol, k, n, local)
        others = float(row[self._low[lower] == 0].sum())        # exact also for beta close to 1
        return 1 / others if others else float("inf")

    def table(self, *pols, n: float = 1.0, local: str = "virtual") -> str:
        """The lines as text, by frequency: states, GHz from the centre, the strength (cm^2) for
        each polarisation in ``pols`` (default "isotropic") and the branching of the decay (0 for
        an upper state that does not decay to the lower group). Lines below 1e-6 of the strongest
        in every column are left out.

        Polarisations are names, as in :meth:`strength`. Without a dipole (two singlets) the one
        column holds the relative strengths.
        """
        pols = ("isotropic",) if not pols or self._relative is not None else pols
        columns = [self.strength(p, n=n, local=local) for p in pols]
        every = self._relative if self._relative is not None else self._emission(n, local)
        total = every.sum(axis=1, keepdims=True)
        columns.append(np.divide(every, total, out=np.zeros_like(every),
                                 where=total > 1e-20 * every.max()))
        names = ["relative"] if self._relative is not None else list(pols)
        keep = np.any([c > 1e-6 * c.max() for c in columns], axis=0)
        lines = [f"{'lower':>5} {'upper':>5} {'GHz':>11} " + " ".join(f"{x:>10}" for x in names)
                 + f" {'branching':>10}"]
        columns = [np.where(c > 1e-12 * c.max(), c, 0.0) for c in columns]     # not rounding
        order = sorted(zip(*np.nonzero(keep)),
                       key=lambda i: (round(float(self.frequency[i]), 4), i[1], i[0]))
        for u, low in order:
            values = " ".join(f"{c[u, low]:10.3g}" for c in columns)
            lines.append(f"{low:5d} {u:5d} {self.frequency[u, low]:11.4f} {values}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        at = "" if self.centre is None else f" from {self.centre:.2f} cm^-1"
        out = (f"LinesAtField(B = {np.round(self.B, 6)} T: {len(self.lower_energies)} lower and "
               f"{len(self.upper_energies)} upper states, lines from {self.frequency.min():.4f} "
               f"to {self.frequency.max():.4f} GHz{at}")
        if self.admixture:
            out += f", admixture {self.admixture:.2g}"
        return out + ")"


def _check_index(n) -> None:
    if not (np.ndim(n) == 0 and np.isfinite(n) and n > 0):
        raise ValueError(f"n is a refractive index, one positive number, not {n}")


def _model_space(scheme, group) -> list[int]:
    """The levels of the J multiplets of ``group`` and, again and again, every level closer than
    _GAP to one of these."""
    inside = np.isin(np.arange(len(scheme)), group)
    for multiplet in scheme.multiplets():
        if np.isin(multiplet.indices, group).any():
            inside[multiplet.indices] = True
    while True:
        near = np.abs(scheme.energies[:, None] - scheme.energies[inside]).min(axis=1) < _GAP
        if np.array_equal(near, inside):
            return np.flatnonzero(inside).tolist()
        inside = near


@dataclass(eq=False)
class _Side:
    """One group of levels: the system of its model space."""

    system: SpinSystem
    inside: np.ndarray              # rows of the system that belong to the levels of the group
    states: np.ndarray              # positions of the space among the states of the scheme
    rest: np.ndarray                # and of the states outside it
    omega: np.ndarray               # wave operator from the space to the rest, _wave_operator
    gram: np.ndarray | None         # omega_a^+ omega_b, (4, 4, dim, dim); None if nothing outside


def _side(scheme, group, couplings, method) -> _Side:
    space = list(range(len(scheme))) if method == "full" else _model_space(scheme, group)
    rest = sorted(set(range(len(scheme))) - set(space))
    zero = scheme.energies[group[0]] / GHZ
    n_i = len(couplings.nuclear)
    owner = np.repeat(np.repeat(space, scheme.degeneracy[space]), n_i)
    if rest:
        system = _second_order_system(scheme, space, couplings)      # its zero is space[0]
        shift = zero - scheme.energies[space[0]] / GHZ
        system = SpinSystem(system.H0 - shift * np.eye(system.dim), system.H1, system.H2,
                            system._near)
        omega = _wave_operator(scheme, space, rest, couplings)
        gram = np.array([[a.conj().T @ b for b in omega] for a in omega])
    else:
        vectors, e = _states(scheme, space)
        system = _bare_system(vectors, e - zero, couplings)
        omega, gram = np.zeros((4, 0, system.dim)), None
    positions = (_positions(scheme, space), _positions(scheme, rest))
    return _Side(system, np.isin(owner, group), *positions, omega, gram)


def _positions(scheme, levels) -> np.ndarray:
    """Indices of the states of these levels among all states of the scheme."""
    start = np.r_[0, np.cumsum(scheme.degeneracy)]
    return np.concatenate([np.zeros(0, int), *(np.arange(start[i], start[i + 1]) for i in levels)])


def _wave_operator(scheme, space, rest, couplings) -> np.ndarray:
    """<r|Omega|p> = <r|V|p> / (E_p - E_r), with nuclear states, as four matrices: the hyperfine
    part and those per tesla of B_x, B_y, B_z. Shape (4, n_r n_I, n_p n_I)."""
    inner, e = _states(scheme, space)
    outer, e_out = _states(scheme, rest)
    gap = e[None, :] - e_out[:, None]
    one = np.eye(len(couplings.nuclear))
    fixed = np.zeros((len(e_out) * len(one), len(e) * len(one)), complex)
    for electron, nuclear in couplings.terms:
        fixed += np.kron(_elements(outer, electron, inner) / gap, nuclear)
    return np.array([fixed] + [np.kron(_elements(outer, z, inner) / gap, one)
                               for z in couplings.zeeman])


def _amplitudes(dipole, upper, lower, n_i) -> np.ndarray:
    """<u| d x 1 |l> between states (columns) in the basis electron x nucleus; dipole has the
    shape (components, electron states above, electron states below)."""
    upper, lower = (v.reshape(-1, n_i, v.shape[1]) for v in (upper, lower))
    return np.einsum("ans,cab,bnt->cst", upper.conj(), dipole, lower, optimize=True)


def _is_kramers(h: SpinHamiltonian) -> bool:
    """A doublet that only Kramers' theorem explains: no splitting, g of rank two or three."""
    if h.g is None or np.abs(h.splitting).max() > 1e-9:
        return False
    size = np.linalg.svd(h.g, compute_uv=False)
    return bool(size[1] > 1e-6 * size[0])


def _check_time_reversal(dipole) -> None:
    """Theta D Theta^-1 = D and Theta mu Theta^-1 = -mu between two Kramers doublets."""
    basis = [np.eye(2), *(2 * _spin(0.5))]
    c = np.array([[np.trace(s @ m) / 2 for s in basis] for m in dipole])   # a0, a_x, a_y, a_z
    c[:3, 1:] /= 1j
    c[3:, 0] /= 1j
    largest = [np.abs(c[:3]).max(), np.abs(c[3:]).max()]
    # ED (cm) and MD (mu_B) differ by 1e11 in size: each is judged against its own largest entry,
    # with one common phase. A block at the level of rounding (1e-9 of 1e-11 cm and of 1 mu_B) is not.
    scaled = np.array([block / size for block, size, noise
                       in zip((c[:3], c[3:]), largest, (1e-20, 1e-9)) if size > noise]).ravel()
    phase = np.exp(-0.5j * np.angle(np.sum(scaled**2)))
    if np.abs((scaled * phase).imag).max(initial=0) > 1e-6:
        raise ValueError("these dipole matrices break time reversal between two Kramers doublets: "
                         "an electric component is a0 + i a.sigma with real a0, a, a magnetic "
                         "one i m0 + m.sigma with real m0, m (sigma = 2 S in the states m_S = "
                         "-1/2, +1/2), all with one common phase")
