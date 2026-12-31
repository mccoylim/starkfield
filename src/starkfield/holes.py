# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Spectral hole burning and optical pumping between the hyperfine levels of two crystal-field
levels.

The inhomogeneous line is taken as much broader than all splittings. Ions differ by their shift s:
the line u <- l (upper level u, lower level l) of an ion lies at s + E_u - E_l. So at one burn
frequency every pair (i, j) is resonant for one class of ions, and :func:`hole_positions` lists
where their lines then show as holes and antiholes. :func:`burn` solves the rate equations of
every class by matrix exponentials.

What :func:`burn` rests on: that broad line; no coherence (pulses long against T2, or incoherent
light); no spectral diffusion; no change of the light along the sample; one rate for all ions of a
class (one orientation, polarisation and intensity); every excited ion decays to the lower levels
given, by their branching ratios.

``lines`` is a :class:`~starkfield.hyperfine_lines.LinesAtField`, or three arrays from a paper:
(energies of the lower levels in GHz, of the upper levels, table [upper, lower]). The table holds
the relative strengths of the lines, on one scale: the absorption follows these numbers as given,
and the decay of each upper level its row divided by the row's sum. So no ion leaves the levels
listed, and a table of branching ratios gives the right absorption only if all upper levels have
the same total strength. :func:`~starkfield.hyperfine.branching` returns [lower, upper]: give its
transpose. Positions come out in GHz. ``pol``, ``k`` and ``n`` apply to a LinesAtField only, as
in its ``strength``. Its ``local`` is the default, "virtual". For another give your own table,
``(lines.lower_energies, lines.upper_energies, lines.strength(pol, k, n, local))``; the decay
then follows the rows of that table, so it is that of the light ``pol``.

A degenerate pair (Eu3+ or Pr3+ at zero field) is entered as two states of one energy with each
state-to-state strength. Only if every level, lower and upper, holds the same number of states
(without ``lifetime`` the lower ones are enough) may each be entered as one level, with the
level-to-level strength that papers print: what one of its lower states has on all upper states
of the level together.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from scipy.special import erf

from .hyperfine_lines import LinesAtField

__all__ = ["Hole", "hole_positions", "burn", "Burnt"]

#: Lower levels closer than this (GHz) are one level.
_SAME = 1e-6


class Hole(NamedTuple):
    """One feature of the spectrum after burning at one frequency.

    offset : GHz, probe minus burn frequency.
    kind : "hole" (the line read starts from the level that the burn empties) or "antihole" (from
        another lower level, which gains unless the burn meets a second line of the same ions
        there). Where splittings coincide, several entries share an offset and add to either sign.
    burnt : (upper, lower) of the line that the burn meets in this class of ions.
    read : (upper, lower) of the line of the same ions that lies at ``offset``.
    """

    offset: float
    kind: str
    burnt: tuple[int, int]
    read: tuple[int, int]


def hole_positions(lines, pol="isotropic", k=None, n: float = 1.0) -> list[Hole]:
    """Every hole and antihole of one burn frequency, by offset. The positions are exact for the
    levels given; no depths here, see :func:`burn`.

    One entry for each class (line burnt) and line read, lines of no strength left out. Several
    entries can lie at one offset. Whether an antihole appears also depends on the decay.
    ``lines`` as in the module docstring: a table is [upper, lower], and a square one given as
    [lower, upper] cannot be noticed.

    >>> found = hole_positions(([0, 0.010], [0, 0.003], [[0.7, 0.3], [0.3, 0.7]]))
    >>> sorted({round(1e3 * h.offset) for h in found if h.kind == "antihole"})   # MHz
    [-13, -10, -7, 7, 10, 13]
    """
    lower, upper, strength, _ = _lines(lines, pol, k, n)
    allowed = [(int(u), int(low)) for u, low in np.argwhere(strength > 0)]
    found = []
    for i, j in allowed:
        for u, low in allowed:
            offset = (upper[u] - lower[low]) - (upper[i] - lower[j])
            kind = "hole" if abs(lower[low] - lower[j]) < _SAME else "antihole"
            found.append(Hole(float(offset), kind, (i, j), (u, low)))
    return sorted(found, key=lambda h: h.offset)


def burn(lines, steps, *, width: float | None = None, lifetime: float | None = None,
         relaxation=None, weights=None, pol="isotropic", k=None, n: float = 1.0) -> Burnt:
    """Populations of every class of ions after a sequence of burning steps.

    Parameters
    ----------
    lines : see the module docstring. A table is [upper, lower]; a square one given as
        [lower, upper] cannot be noticed.
    steps : list of ``(frequencies, photons)`` or ``(frequencies, photons, time)``, done one after
        the other. ``frequencies``: a number in GHz, or a list of numbers and ``(low, high)``
        pairs, burnt together. A pair is light on every ion of the range for the whole step: many
        fast sweeps (each with a dose well below 1) or broadband light. One slow sweep meets the
        lines of an ion one after the other and saturates: give it as steps one after the other.
        With ``lifetime`` each such step is as narrow as the laser and lasts as long as the laser
        stays there: a wider one lights an ion longer and more weakly, which saturates less.
        ``photons``: the number of photons that an ion absorbs while the light is on it,
        averaged over the lower states, if all its lines were lit (constant rate, ion staying
        where it was): a line of strength S in ``Burnt.strength`` is driven with photons x S.
        For light of intensity I in W/cm^2 inside the crystal, spread evenly over a width in Hz
        much larger than that of one ion's line: photons = time x I / (h nu) x
        integrated_cross_section(f) x c / width, c in cm/s, f of the whole transition for the
        polarisation used, with the host factors in it. ``time``: seconds, needed with
        ``lifetime`` or ``relaxation``. ``photons`` = 0 with a time is a wait.
    width : GHz, the full width around a single frequency within which lines are pumped, all alike
        (laser, power broadening). Needed for single frequencies, not used for pairs.
    lifetime : of the upper levels in s. With it the excited state is in the equations, and with it
        stimulated emission and saturation. Without it an absorbed photon moves the ion at once,
        right for photons/time much below 1/lifetime. Either way the excited ions have decayed
        before the next step and before the spectrum is read.
    relaxation : rates in 1/s between the lower levels, [to, from], diagonal zero.
    weights : populations of the lower levels before burning (default equal), of every class.

    Ions relax only during the steps.

    >>> table = [[0.7, 0.3], [0.3, 0.7]]
    >>> hole = burn(([0, 0.010], [0, 0.003], table), [(0.0, 100.0)], width=1e-4)
    >>> round(float(hole.spectrum(0.0)), 3)          # all of the absorption there is gone
    -1.0
    """
    lower, upper, strength, decay = _lines(lines, pol, k, n)
    n_l = len(lower)
    if lifetime is not None and not _number(lifetime) > 0:
        raise ValueError(f"the lifetime is a positive number of seconds, not {lifetime}")
    steps = _steps(steps, width, timed=lifetime is not None or relaxation is not None)
    kinetic = _relaxation(relaxation, n_l)
    start = _weights(weights, n_l)

    # between two neighbouring edges of s the same lines meet the same burns
    nu = upper[:, None] - lower[None, :]
    ends = np.array([end for intervals, _, _ in steps for pair in intervals for end in pair])
    edges = np.unique(ends[:, None] - nu[strength > 0][None, :])
    edges = edges[np.r_[True, np.diff(edges) > 1e-12]]           # not the slivers of rounding
    shifts = np.stack([edges[:-1], edges[1:]], axis=1)
    at = shifts.mean(axis=1)[:, None, None] + nu                 # [class, upper, lower]
    hits = np.stack([sum(((at >= low) & (at <= high)) & (strength > 0) for low, high in intervals)
                     for intervals, _, _ in steps], axis=1)      # [class, step, upper, lower]
    met = hits.any(axis=(1, 2, 3))
    shifts, hits = shifts[met], hits[met]

    done: dict = {}

    def step_matrix(index, hit):
        key = (index, hit.tobytes())
        if key not in done:
            _, photons, time = steps[index]
            done[key] = _transfer(strength * hit, decay, photons, time, lifetime, kinetic)
        return done[key]

    def after(pattern):
        p = start
        for index, hit in enumerate(pattern):
            p = step_matrix(index, hit) @ p
        return p

    populations = np.array([after(pattern) for pattern in hits]).reshape(-1, n_l)
    background = after(np.zeros((len(steps), *strength.shape), hits.dtype))
    return Burnt(shifts, populations, background, start, lower, upper, strength)


@dataclass(eq=False)
class Burnt:
    """The result of :func:`burn`. Positions of holes and antiholes are exact for the levels
    given. Depths are only as good as the branching ratios, rates and widths given, and hold under
    the assumptions of the module docstring.

    shifts : (classes, 2), GHz: class c is the ions with ``shifts[c, 0] < s < shifts[c, 1]``,
        whose line u <- l lies at s + E_u - E_l. Only classes that some burn meets are listed.
    populations : (classes, lower levels), each row summing to 1.
    background : populations of all other ions: ``weights`` unless ``relaxation`` moved them.
    weights : populations before burning.
    lower_energies, upper_energies : GHz. strength : [upper, lower] in the unit of ``photons``:
        summed over the upper states it is 1 on average over the lower. As a table again, that of
        a polarised LinesAtField decays by the polarised strengths, so it is not the same.
    """

    shifts: np.ndarray
    populations: np.ndarray
    background: np.ndarray
    weights: np.ndarray
    lower_energies: np.ndarray
    upper_energies: np.ndarray
    strength: np.ndarray

    def population(self, upper: int, lower: int, frequency: float) -> np.ndarray:
        """Populations of the lower levels in the ions whose line upper <- lower lies at
        ``frequency`` (GHz)."""
        s = frequency - (self.upper_energies[upper] - self.lower_energies[lower])
        inside = np.flatnonzero((self.shifts[:, 0] <= s) & (s < self.shifts[:, 1]))
        return (self.populations[inside[0]] if len(inside) else self.background).copy()

    def spectrum(self, offsets, width: float = 0.0, shape: str = "gaussian") -> np.ndarray:
        """Change of the absorption at ``offsets`` (GHz, the frequency axis of the burns), in
        units of the absorption of all lines before burning (the unit of ``strength`` drops out):
        0 is unchanged, -1 transparent, positive an
        antihole.

        width : full width at half maximum in GHz of the line shape of one ion as the probe sees
            it, "gaussian" or "lorentzian"; 0 for none, which leaves the widths of the burns.

        Area. Without relaxation the integral over all offsets is
        sum_classes (width of the class in s) sum_l S_l (p_l - w_l) / sum_l S_l w_l, with S_l the
        sum of the strengths of the lines from level l, p the populations and w the weights. Each
        class keeps its ions, so it is zero if all lower levels absorb equally strongly in total:
        burning then only moves absorption.
        """
        if shape not in ("gaussian", "lorentzian"):
            raise ValueError(f"shape is 'gaussian' or 'lorentzian', not {shape!r}")
        if not _number(width) >= 0:
            raise ValueError(f"the width is 0 or a positive number of GHz, not {width}")

        def below(y):                                   # part of the line shape below y
            if width == 0:
                return np.heaviside(y, 0.5)
            if shape == "gaussian":
                return 0.5 * (1 + erf(y * np.sqrt(4 * np.log(2)) / width))
            return 0.5 + np.arctan(2 * y / width) / np.pi

        before = self.strength.sum(0) @ self.weights
        if not before > 0:
            raise ValueError("there is no absorption before burning to measure the change by: the "
                             "weights put every ion on lower levels that have no line for this "
                             "light. Give a weight to a level that has one")
        x = np.asarray(offsets, float)
        low, high = self.shifts[:, 0], self.shifts[:, 1]
        delta = self.populations - self.background
        change = np.full(x.size, float(self.strength.sum(0) @ (self.background - self.weights)))
        for u, l_ in np.argwhere(self.strength > 0):
            y = x.reshape(-1, 1) - (self.upper_energies[u] - self.lower_energies[l_])
            change += self.strength[u, l_] * ((below(y - low) - below(y - high)) @ delta[:, l_])
        change /= before
        return change.reshape(x.shape)[()]

    def __repr__(self) -> str:
        return (f"Burnt({len(self.shifts)} classes of ions, strength [upper, lower] = "
                f"{self.strength.shape}; positions are exact for the levels "
                "given, depths only as good as the branching ratios, rates and widths)")


def _lines(lines, pol, k, n):
    """(lower energies, upper energies, strength [upper, lower] in the unit of photons,
    branching)."""
    if isinstance(lines, LinesAtField):
        lower, upper = lines.lower_energies, lines.upper_energies
        strength, decay = lines.strength(pol, k, n), lines.branching(n=n)
    else:
        if not (isinstance(pol, str) and pol == "isotropic" and k is None and n == 1):
            raise ValueError("pol, k and n belong to a LinesAtField; a table already holds the "
                             "strengths of your light")
        try:
            lower, upper, strength = (np.array(part, float) for part in lines)
        except (TypeError, ValueError):
            raise ValueError("lines is a LinesAtField, or (lower energies in GHz, upper energies, "
                             "table [upper, lower])") from None
        if not (lower.ndim == upper.ndim == 1 and np.isfinite(lower).all()
                and np.isfinite(upper).all()):
            raise ValueError("the energies of each group are a list of finite numbers in GHz")
        if strength.shape != (len(upper), len(lower)):
            raise ValueError(f"the table must have the shape [upper, lower] = ({len(upper)}, "
                             f"{len(lower)}), not {strength.shape}")
        if not (np.isfinite(strength).all() and strength.min() >= 0):
            raise ValueError("the table holds finite numbers, none negative")
        total = strength.sum(axis=1, keepdims=True)
        if total.min() <= 0:
            raise ValueError("every upper level needs a line to decay by, but a row of the table "
                             "is all zero")
        decay = strength / total
    if not strength.max() > 0:
        raise ValueError("no line has any strength for this light")
    strength[strength < 1e-12 * strength.max()] = 0.0            # rounding
    strength = strength / strength.sum(axis=0).mean()            # the unit of photons
    return np.asarray(lower, float), np.asarray(upper, float), strength, decay


def _steps(steps, width, timed):
    """[(intervals in GHz, photons, time)] of the steps of :func:`burn`."""
    wrong = ValueError("steps is a list of (frequencies, photons) or (frequencies, photons, time)")
    if not isinstance(steps, (list, tuple)) or not steps:
        raise wrong
    out = []
    for step in steps:
        if not isinstance(step, (list, tuple)) or len(step) not in (2, 3):
            raise wrong
        frequencies, photons, time = (*step, None)[:3]
        if not isinstance(frequencies, (list, np.ndarray)):
            frequencies = [frequencies]
        intervals = []
        for f in frequencies:
            f = _floats(f)
            if f.shape == ():
                if not _number(width) > 0:
                    raise ValueError("a single burn frequency needs width, a positive number of "
                                     f"GHz, not {width}")
                f = np.array([f - width / 2, f + width / 2])
            if f.shape != (2,) or not np.isfinite(f).all() or not f[0] < f[1]:
                raise ValueError("a burn is a frequency in GHz or a pair (low, high) with low "
                                 f"below high, not {f}")
            intervals.append((float(f[0]), float(f[1])))
        if not intervals:
            raise ValueError("a step has no burn frequency")
        if not _number(photons) >= 0:
            raise ValueError(f"photons is one number, 0 or more, not {photons}")
        if time is None and timed:
            raise ValueError("with lifetime or relaxation every step needs its time in seconds: "
                             "(frequencies, photons, time)")
        if time is not None and not _number(time) > 0:
            raise ValueError(f"time is a positive number of seconds, not {time}")
        out.append((intervals, float(photons), None if time is None else float(time)))
    return out


def _floats(value) -> np.ndarray:
    """``value`` as floats; NaN, which every check refuses, if it holds no numbers."""
    try:
        return np.array(value, float)
    except (TypeError, ValueError):
        return np.array(np.nan)


def _number(value) -> float:
    """One finite number, else NaN."""
    x = _floats(value)
    return float(x) if x.ndim == 0 and np.isfinite(x) else np.nan


def _relaxation(relaxation, n_l):
    """The rate matrix of d p/dt from rates [to, from]."""
    if relaxation is None:
        return np.zeros((n_l, n_l))
    w = _floats(relaxation)
    if w.shape != (n_l, n_l) or not (np.isfinite(w).all() and w.min() >= 0) or w.diagonal().any():
        raise ValueError(f"relaxation is a {n_l} x {n_l} table of rates [to, from] in 1/s, none "
                         "negative and zero on the diagonal")
    return w - np.diag(w.sum(axis=0))


def _weights(weights, n_l):
    if weights is None:
        return np.full(n_l, 1 / n_l)
    w = _floats(weights)
    if w.shape != (n_l,) or not (np.isfinite(w).all() and w.min() >= 0 and w.sum() > 0):
        raise ValueError(f"weights are the {n_l} populations of the lower levels, none negative")
    return w / w.sum()


def _exp_rates(q):
    """exp(q) of a rate matrix (nothing negative off the diagonal, columns summing to zero), for
    rates of any size. :func:`scipy.linalg.expm` loses the slow rates beside fast ones (about
    1e-16 times the largest rate), so: the series of a small step, with no term negative, then
    squared up with the columns kept at sum 1."""
    if not np.isfinite(q).all():
        raise ValueError("the dose or the rates are too large for floating point numbers")
    largest = max(-q.diagonal().min(), 1.0)
    squarings = int(np.ceil(np.log2(largest)))
    step = np.ldexp(q, -squarings)
    fastest = -step.diagonal().min()
    positive = step + fastest * np.eye(len(q))
    term = total = np.eye(len(q))
    for order in range(1, 22):                     # fastest <= 1: the next term is below 1e-19
        term = term @ positive / order
        total = total + term
    total = total / total.sum(axis=0)
    for _ in range(squarings):
        total = total @ total
        total = total / total.sum(axis=0)
    return total


def _transfer(pump, decay, photons, time, lifetime, kinetic):
    """Matrix from the lower populations before a step to those after it. ``pump`` [upper, lower]
    is the strength of each line times the number of burns on it."""
    n_u, n_l = pump.shape
    relax = 0.0 if time is None else kinetic * time
    if lifetime is None:                       # an absorbed photon moves the ion at once
        matrix = photons * (decay.T @ pump - np.diag(pump.sum(axis=0))) + relax
        out = _exp_rates(matrix)
    else:
        gone = time / lifetime
        matrix = np.block([
            [relax - photons * np.diag(pump.sum(axis=0)), photons * pump.T + gone * decay.T],
            [photons * pump, -np.diag(photons * pump.sum(axis=1) + gone)]])
        full = _exp_rates(matrix)
        out = full[:n_l, :n_l] + decay.T @ full[n_l:, :n_l]      # the excited ions decay
    return out / out.sum(axis=0)                                 # ions are kept: rounding only
