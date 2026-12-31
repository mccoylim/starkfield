# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Level schemes: energies, degeneracies, compositions, multiplets, g tensors and tables."""
from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import linear_sum_assignment

from .constants import K_B
from .export import replacing
from .field import unit_factor

if TYPE_CHECKING:
    from .magnetism import GTensor

__all__ = ["LevelScheme", "Multiplet"]


# ---------------------------------------------------------------- energies equal within rounding

def rounding(energies) -> float:
    """Difference (cm^-1) up to which two of these eigenvalues may be equal.

    LAPACK returns eigenvalues to p eps ||H||, with ||H|| = max |E| and p a slowly growing function
    of the size. Exactly degenerate free-ion and Kramers states of f^1 to f^4 (up to 1001 states)
    came out up to 39 eps max |E| apart, so 128 leaves a factor of 3. For a full 4f shell this is
    about 1e-9 cm^-1. Pass energies as computed: relative to the ground level they may be much
    smaller than ||H||, and so is the estimate then.
    """
    return 128 * np.finfo(float).eps * float(np.max(np.abs(energies), initial=0.0))


def equal_groups(energies) -> np.ndarray:
    """For each energy the number of its set, counted upwards; a set is equal within rounding."""
    energies = np.asarray(energies, float)
    order = np.argsort(energies, kind="stable")
    group = np.empty(len(energies), int)
    group[order] = np.cumsum(np.diff(energies[order], prepend=energies[order[:1]])
                             > rounding(energies))
    return group


def above_ground(energies) -> np.ndarray:
    """Energies from the lowest one, exactly 0 for the states equal to it within rounding."""
    energies = np.asarray(energies, float)
    shifted = energies - energies.min()
    return np.where(shifted <= rounding(energies), 0.0, shifted)


def populations(energies, T: float) -> np.ndarray:
    """Boltzmann populations of states with these energies (cm^-1, one per state) at T (K).

    At T = 0 the states that equal the lowest within :func:`rounding` share the population. No other
    difference is neglected, at any temperature.
    """
    shifted = above_ground(energies)
    if check_temperature(T) == 0:
        weights = (shifted == 0).astype(float)
    else:
        with np.errstate(over="ignore"):             # a gap far above kT: exp(-inf) = 0
            weights = np.exp(-shifted / (K_B * T))
    return weights / weights.sum()


# ---------------------------------------------------------------- checks of arguments

def check_temperature(T: float) -> float:
    """T, or ``ValueError`` unless it is finite and not negative."""
    if not (np.isfinite(T) and T >= 0):
        raise ValueError(f"T must not be negative or infinite, got {T}")
    return T


def finite_vector(value, name: str, nonzero: bool = False) -> np.ndarray:
    """A 3-vector as an array, or ``ValueError``; ``nonzero`` for directions."""
    vector = np.asarray(value, float)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError(f"{name} must be a 3-vector of finite numbers")
    if nonzero and not vector.any():
        raise ValueError(f"{name} must not be zero")
    return vector


def free_ion_multiplets(ion, params) -> list[tuple[float, np.ndarray, np.ndarray, np.ndarray]]:
    """Free-ion eigenstates per J: (J, positions in ``ion.levels``, energies, vectors as columns).

    Only the free-ion parameters in ``params`` are used. Solved per J, without M, so that the
    2J + 1 states of a multiplet have one energy.
    """
    pick = np.array([lev.index for lev in ion.levels])
    h = np.zeros((len(pick), len(pick)))
    for name, value in params.items():
        if name in ion.configuration.scalar_names:
            h += value * ion.configuration.scalar(name)[np.ix_(pick, pick)]
    js = np.array([lev.J for lev in ion.levels])
    members = [np.flatnonzero(js == j) for j in np.unique(js)]
    return [(float(js[m[0]]), m, *np.linalg.eigh(h[np.ix_(m, m)])) for m in members]


@dataclass(frozen=True, eq=False)
class Multiplet:
    """The crystal-field levels that belong to one free-ion J level.

    ``indices`` refer to the levels of the scheme; ``weights`` is the fraction of each level
    that lies in this free-ion multiplet. Energies in cm^-1.
    """

    label: str
    J: float
    indices: np.ndarray
    energies: np.ndarray
    degeneracy: np.ndarray
    weights: np.ndarray

    @property
    def barycentre(self) -> float:
        """Degeneracy-weighted mean energy."""
        return float(self.energies @ self.degeneracy / self.degeneracy.sum())

    @property
    def splitting(self) -> float:
        """Highest minus lowest level."""
        return float(np.ptp(self.energies))


@dataclass(eq=False)
class LevelScheme:
    """Eigenvalues and eigenvectors of one Hamiltonian, grouped into levels.

    Attributes
    ----------
    ion : the :class:`~starkfield.ion.Ion`.
    energies : one per level, ascending, cm^-1 (absolute; see :attr:`relative`, :attr:`states`).
    degeneracy : states per level.
    irreps : irrep label per level (None with a magnetic field).
    vectors : (dim, n_states) eigenvectors in the ion basis, grouped by level, or None.
    params : independent free-ion and crystal-field parameters used.
    B, k : field (T) and orbital reduction factor.
    truncation_error : per level, estimated (truncated - full) energy in cm^-1, or None.
    """

    ion: object
    energies: np.ndarray
    degeneracy: np.ndarray
    irreps: tuple
    vectors: np.ndarray | None = None
    params: dict = field(default_factory=dict)
    B: np.ndarray = field(default_factory=lambda: np.zeros(3))
    k: float = 1.0
    truncation_error: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.energies)

    def __repr__(self) -> str:
        return (f"LevelScheme({self.ion.name}, {len(self)} levels, "
                f"{int(self.degeneracy.sum())} states)")

    @property
    def states(self) -> np.ndarray:
        """Energy of every state (levels repeated by their degeneracy)."""
        return np.repeat(self.energies, self.degeneracy)

    @property
    def relative(self) -> np.ndarray:
        """Level energies above the lowest level."""
        return self.energies - self.energies[0]

    def energies_in(self, unit: str, zero: str = "ground") -> np.ndarray:
        """Level energies in "cm^-1", "meV", "K", "GHz" or "THz".

        zero="ground": above the lowest level; "absolute": as computed.
        """
        if zero not in ("ground", "absolute"):
            raise ValueError("zero must be 'ground' or 'absolute'")
        values = self.relative if zero == "ground" else self.energies
        return values * unit_factor("cm^-1", unit)

    # ------------------------------------------------------------ states
    def states_of(self, i: int) -> np.ndarray:
        """Eigenvectors (dim, degeneracy) of level i."""
        if self.vectors is None:
            raise ValueError("solve with vectors=True for eigenvectors")
        i = range(len(self))[i]
        start = int(self.degeneracy[:i].sum())
        return self.vectors[:, start:start + int(self.degeneracy[i])]

    def composition(self, i: int, n: int = 3) -> list[tuple[str, float, float]]:
        """The n largest components [(SLJ label, M, weight)] of level i.

        The weight is |<SLJ M|psi>|^2 averaged over the degenerate states, so it does not depend
        on the basis chosen in the level.
        """
        weights = np.mean(np.abs(self.states_of(i)) ** 2, axis=1)
        order = np.lexsort((self.ion.M, -np.round(weights, 10)))[:n]
        return [(self.ion.labels[s], float(self.ion.M[s]), float(weights[s])) for s in order]

    def expectation(self, i: int, operator) -> np.ndarray:
        """Expectation values of an operator in the states of level i, ascending.

        operator: a name known to ``ion.operator`` ("Jz", "Lx", "zeta" ...) or a Hermitian matrix in
        the ion basis. The operator is diagonalised inside the level, so the values do not depend on
        the arbitrary basis of a degenerate level: "Jz" gives +-<Jz> for a Kramers doublet.

        >>> from starkfield import Hamiltonian, Ion
        >>> yb = Hamiltonian(Ion("Yb3+", basis="multiplet"), "D2d").solve({"B20": -100.0})
        >>> yb.expectation(0, "Jz").round(6).tolist()
        [-3.5, 3.5]
        """
        v = self.states_of(i)
        op = self.ion.operator(operator) if isinstance(operator, str) else operator
        return np.linalg.eigvalsh(v.conj().T @ (op @ v))

    def _axial_states(self, i: int) -> np.ndarray:
        """States of level i that diagonalise Jz, largest component real and positive."""
        v = self.states_of(i)
        _, u = np.linalg.eigh(v.conj().T @ (self.ion.operator("Jz") @ v))
        v = v @ u
        size = np.abs(v)
        largest = np.argmax(size > size.max(axis=0) - 1e-9, axis=0)       # the first of equals
        phase = v[largest, np.arange(v.shape[1])]
        return v * (phase.conj() / np.abs(phase))

    # ------------------------------------------------------------ multiplets
    @cached_property
    def _parents(self) -> list[tuple[str, float, float, np.ndarray, np.ndarray]]:
        """Free-ion multiplets (label, J, energy, level positions, amplitudes), by energy.

        They are eigenstates of the free-ion part of H (intermediate coupling). Each takes the
        label of one S L J level, one-to-one, such that the sum of squared amplitudes is largest.
        """
        ion = self.ion
        out = []
        for j, members, e, c in free_ion_multiplets(ion, self.params):
            rows, columns = linear_sum_assignment(c**2, maximize=True)
            out += [(ion.levels[members[r]].label, j, float(e[col]), members, c[:, col])
                    for r, col in zip(rows, columns)]
        return sorted(out, key=lambda parent: parent[2])

    @cached_property
    def _weights(self) -> np.ndarray:
        """(n_levels, n_parents) fraction of each level in each free-ion multiplet."""
        if self.vectors is None:
            raise ValueError("solve with vectors=True for multiplets")
        starts = np.r_[0, np.cumsum(self.degeneracy)[:-1]].astype(int)
        first = np.r_[0, np.cumsum([lev.degeneracy for lev in self.ion.levels])]
        out = []
        for _, j, _, members, c in self._parents:
            amplitude = sum(c_a * self.vectors[first[a]:first[a + 1]]      # rows: M = -J..J
                            for a, c_a in zip(members, c))
            out.append(np.add.reduceat(np.sum(np.abs(amplitude) ** 2, axis=0), starts))
        return np.array(out).T / self.degeneracy[:, None]

    @cached_property
    def _owner(self) -> np.ndarray:
        """Parent of each level: largest weights first, each parent taking at most 2J+1 states."""
        weights = self._weights
        room = [round(2 * p[1]) + 1 for p in self._parents]
        size, left = self.degeneracy.tolist(), len(self)
        owner = np.full(left, -1)
        for flat in np.argsort(-weights, axis=None, kind="stable").tolist():
            i, p = divmod(flat, len(room))
            if owner[i] < 0 and room[p] >= size[i]:
                owner[i] = p
                room[p] -= size[i]
                left -= 1
                if not left:                                # every level has its multiplet
                    break
        return np.where(owner < 0, weights.argmax(axis=1), owner)

    def _multiplet(self, p: int) -> Multiplet:
        label, j = self._parents[p][:2]
        index = np.flatnonzero(self._owner == p)
        return Multiplet(label, j, index, self.energies[index], self.degeneracy[index],
                         self._weights[index, p])

    def multiplet(self, label: str) -> Multiplet:
        """Levels of one free-ion multiplet, e.g. ``"4I13/2"``.

        Multiplets are labelled by S L J levels as in ``ion.levels`` ("2H(2)11/2"); a label
        without the term number ("2H11/2") means the lowest multiplet of that S, L and J. Each
        level goes to the multiplet in which it has most weight, keeping 2J + 1 states per
        multiplet where the degeneracies allow. ``ValueError`` if the scheme holds no level of it,
        because the Hamiltonian was truncated below it.
        """
        wanted = label.replace(" ", "")
        names = [p[0] for p in self._parents]
        matches = ([i for i, n in enumerate(names) if n == wanted]
                   or [i for i, n in enumerate(names) if re.sub(r"\(\d+\)", "", n) == wanted])
        if not matches:
            raise ValueError(f"no multiplet {label!r}; available: {', '.join(names)}")
        found = self._multiplet(matches[0])
        if not len(found.indices):
            raise ValueError(f"no level of {label} in this scheme: it lies above the truncation of "
                             "the Hamiltonian; raise truncate")
        return found

    def multiplets(self) -> list[Multiplet]:
        """All multiplets that hold at least one level, by barycentre."""
        out = [self._multiplet(p) for p in sorted(set(self._owner))]
        return sorted(out, key=lambda m: m.barycentre)

    # ------------------------------------------------------------ magnetism
    def g_tensor(self, i: int, j: int | None = None) -> GTensor:
        """g tensor of a doubly degenerate level i, or of the two singlet levels i and j.

        Valid for Kramers and non-Kramers doublets (for the latter the signed product is None).
        A doublet that coincides with another level (an undeclared symmetry, or no crystal field)
        has no g tensor of its own and is refused. See :func:`starkfield.magnetism.g_tensor`.
        """
        from .magnetism import g_tensor, zeeman_operators     # it imports this module
        v = self.states_of(i)
        if j is not None:
            if range(len(self))[i] == range(len(self))[j]:
                raise ValueError(f"level {i} is given twice; a pair needs two different levels")
            v = np.hstack([v, self.states_of(j)])
        if v.shape[1] != 2:
            raise ValueError(f"need a doublet, got {v.shape[1]} states; "
                             "for two singlets give both level indices")
        chosen = [range(len(self))[n] for n in (i, j) if n is not None]
        group = equal_groups(self.energies)
        for n in chosen:
            others = [int(m) for m in np.flatnonzero(group == group[n]) if m not in chosen]
            if others:
                raise ValueError(f"level {n} is not an isolated doublet: it has the energy of "
                                 f"level {others[0]}; declare the point group of the site")
        matrices = [v.conj().T @ (op @ v) for op in zeeman_operators(self.ion, self.k)]
        return g_tensor(matrices, kramers=self.ion.n % 2 == 1)

    # ------------------------------------------------------------ tables
    def _rows(self, unit: str, zero: str, components: int):
        """(index, energy, degeneracy, irrep, multiplet, composition) per level."""
        energies = self.energies_in(unit, zero)
        owner = None if self.vectors is None else self._owner
        for i, energy in enumerate(energies):
            name = mixture = ""
            if owner is not None:
                name = self._parents[owner[i]][0]
                mixture = " + ".join(f"{w:.2f} |{lab}, {'+-' if m else ''}{_half(m)}>"
                                     for lab, m, w in self._folded(i)[:components])
            yield i, float(energy), int(self.degeneracy[i]), self.irreps[i] or "", name, mixture

    def _folded(self, i: int) -> list[tuple[str, float, float]]:
        """Composition with the weights of +M and -M added."""
        total: dict = {}
        for label, m, w in self.composition(i, self.ion.dim):
            total[label, abs(m)] = total.get((label, abs(m)), 0.0) + w
        ranked = sorted(total.items(), key=lambda item: -item[1])
        return [(label, m, w) for (label, m), w in ranked]

    def to_table(self, unit: str = "cm^-1", zero: str = "ground", components: int = 2) -> str:
        """Plain-text level table."""
        lines = [f"{'level':>5s} {'E/' + unit:>14s} {'g':>2s}  {'irrep':<13s} "
                 f"{'multiplet':<12s} composition"]
        for i, e, g, irrep, name, mixture in self._rows(unit, zero, components):
            lines.append(f"{i:5d} {e:14.4f} {g:2d}  {irrep:<13s} {name:<12s} {mixture}".rstrip())
        return "\n".join(lines)

    def to_csv(self, path=None, unit: str = "cm^-1", zero: str = "ground",
               components: int = 2, overwrite: bool = False) -> str:
        """CSV text; also written to ``path`` if one is given.

        An existing file raises ``FileExistsError`` unless ``overwrite``.
        """
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(["level", f"energy ({unit})", "degeneracy", "irrep", "multiplet",
                         "composition"])
        writer.writerows(self._rows(unit, zero, components))
        text = buffer.getvalue()
        if path is not None:
            with replacing(path, overwrite) as part:
                part.write_text(text, encoding="utf-8", newline="")
        return text

    def eigenvector_table(self, levels=None, unit: str = "cm^-1", zero: str = "ground",
                          components: int = 4, latex: bool = False) -> str:
        """Amplitudes of every state on |SLJ, M>, as text or as a LaTeX tabular.

        levels: level indices, default all. components: number of amplitudes per state, largest
        first. In a degenerate level the states that diagonalise Jz are listed, with the largest
        amplitude real and positive.
        """
        energies = self.energies_in(unit, zero)
        ket = r"\left|{},{}\right\rangle" if latex else "|{}, {}>"
        rows = []
        for i in range(len(self)) if levels is None else levels:
            for v in self._axial_states(i).T:
                order = np.argsort(-np.round(np.abs(v), 10), kind="stable")[:components]
                text = " ".join(_amplitude(v[s]) + " " + ket.format(
                    _label_tex(self.ion.labels[s]) if latex else self.ion.labels[s],
                    _half(self.ion.M[s])) for s in order if abs(v[s]) >= 5e-4)
                rows.append((range(len(self))[i], energies[i], text.removeprefix("+")))
        if not latex:
            return "\n".join([f"{'level':>5s} {'E/' + unit:>14s}  state"]
                             + [f"{i:5d} {e:14.4f}  {text}" for i, e, text in rows])
        return "\n".join([r"\begin{tabular}{rrl}", r"\hline",
                          rf"Level & Energy ({_unit_tex(unit)}) & State \\", r"\hline"]
                         + [rf"{i} & {e:.2f} & ${text}$ \\" for i, e, text in rows]
                         + [r"\hline", r"\end{tabular}"])

    def to_latex(self, unit: str = "cm^-1", zero: str = "ground", components: int = 0) -> str:
        """LaTeX tabular: level, energy, degeneracy, irrep, multiplet.

        ``components`` > 0 adds a column with that many weights |<SLJ, +-M|psi>|^2, as in
        :meth:`to_table`; amplitudes are in :meth:`eigenvector_table`.
        """
        extra, sign = components > 0, r"{\pm}"
        lines = [rf"\begin{{tabular}}{{rrrll{'l' * extra}}}", r"\hline",
                 rf"Level & Energy ({_unit_tex(unit)}) & $g$ & Irrep & Multiplet"
                 + " & Composition" * extra + r" \\", r"\hline"]
        for i, e, g, irrep, name, _ in self._rows(unit, zero, 0):
            row = f"{i} & {e:.2f} & {g} & {irrep} & {name}"
            if extra:
                row += " & $" + " + ".join(
                    rf"{w:.2f}\,\left|{_label_tex(label)},{sign if m else ''}{_half(m)}"
                    r"\right\rangle"
                    for label, m, w in self._folded(i)[:components]) + "$"
            lines.append(row + r" \\")
        return "\n".join(lines + [r"\hline", r"\end{tabular}"])


def _unit_tex(unit: str) -> str:
    return r"cm$^{-1}$" if unit in ("cm^-1", "cm-1") else unit


def _label_tex(label: str) -> str:
    """'2H(2)11/2' as math: superscript multiplicity, subscript J."""
    spin, letter, number, j = re.fullmatch(r"(\d+)([A-Z]+)(\(\d+\))?(.*)", label).groups()
    return rf"{{}}^{{{spin}}}\mathrm{{{letter}}}{number or ''}_{{{j}}}"


def _amplitude(c: complex) -> str:
    """'+0.374', '-0.105' or '+(0.10-0.20i)'."""
    return f"{c.real:+.3f}" if abs(c.imag) < 5e-4 else f"+({c.real:.3f}{c.imag:+.3f}i)"


def _half(x: float) -> str:
    """'4' or '15/2'."""
    return str(round(x)) if float(x).is_integer() else f"{round(2 * x)}/2"
