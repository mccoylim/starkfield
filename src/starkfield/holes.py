# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Spectral hole burning and optical pumping between the hyperfine levels of two crystal-field
levels.

Ions differ by their shift s: the line u <- l (upper level u, lower level l) of an ion lies at
s + E_u - E_l. So at one burn frequency every pair (i, j) is resonant for one class of ions, and
:func:`hole_positions` lists where their lines then show as holes and antiholes. :func:`burn`
solves the rate equations of every class by matrix exponentials. The inhomogeneous line (the
distribution of s) is taken as much broader than everything else, unless ``line`` is given.

What :func:`burn` rests on: no coherence (pulses long against T2, or incoherent light); no
spectral diffusion; one rate for all ions of a class at one depth (one orientation, polarisation
and intensity); every excited ion decays to the lower levels given, by their branching ratios.

Without ``depth`` the light is the same everywhere in the sample. With ``depth`` it is followed
into the crystal, where it is absorbed by the ions that it pumps: a plane wave in one direction,
uniform across the beam, without focusing; light that is emitted again is lost; pulse areas,
dispersion and every other coherent effect on the burning light are left out.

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
from scipy.special import erf, voigt_profile

from ._thick import _difference, _distinct, _exp_rates, _pieces, _through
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
         relaxation=None, weights=None, line=None, depth: float | None = None,
         slices: int | None = None, resolution: float | None = None,
         tolerance: float | None = None, pol="isotropic", k=None, n: float = 1.0) -> Burnt:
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
        ``lifetime`` or ``relaxation``. ``photons`` = 0 with a time is a wait. With ``depth``,
        ``photons`` and I are those of the light that enters the crystal.
    width : GHz, the full width around a single frequency within which lines are pumped, all alike
        (laser, power broadening). Needed for single frequencies, not used for pairs.
    lifetime : of the upper levels in s. With it the excited state is in the equations, and with it
        stimulated emission and saturation. Without it an absorbed photon moves the ion at once,
        right for photons/time much below 1/lifetime. Excited ions stay excited from one step to
        the next and decay with this lifetime (a pause is a step with 0 photons); those left
        after the last step have decayed, by the branching, before the spectrum is read.
    relaxation : rates in 1/s between the lower levels, [to, from], diagonal zero.
    weights : populations of the lower levels before burning (default equal), of every class.
    line : the inhomogeneous line, (centre, full width at half maximum) in GHz, with "gaussian"
        (default) or "lorentzian" as a third entry: the distribution of the shifts s. None: much
        broader than everything else. It changes the spectrum, and with ``depth`` the light.
    depth : optical depth (of the intensity, alpha L) that the unburnt crystal would have at the
        centre of the line, for this light and these ``weights``, if all splittings were zero:
        :func:`~starkfield.memory.optical_depth` of the whole transition. With splittings that
        the line does not hide, the unburnt depth at x is depth x sum S w G(x - E_u + E_l) /
        sum S w, G the line over its height at its centre, S ``Burnt.strength`` and w the
        weights. So from a depth D measured at x: depth = D / burn(lines, [(x, 0)], width=1e-3,
        line=line, depth=1).absorption(x)[0], with the same weights and light. With it the light
        of each step is followed into the crystal, which it bleaches as it goes. None: a thin
        sample, the light the same everywhere.

    For a crystal with ``depth`` only:

    slices : number of equal slices along the light (default 20). The error falls about as
        1/slices^2; ``Burnt.error`` tells what halving them changes.
    resolution : GHz, the largest width of a frequency piece that is attenuated as one. The burn
        ranges are cut at all their ends, and where an end reappears on another line of an ion
        (up to 10000 over lines x steps such places, at least 200), and every stretch into equal
        pieces no wider than this. Default: half the smallest distance of two lines of an ion, at
        least 1/50 of what is lit near the line, and at most 1/25 of the line (but not below 1/200
        of what is lit). ``Burnt.note`` says when the pieces may be too wide: wider than 1/25 of
        the line, or, with more places to cut at than that, than half the narrowest burn or gap
        between burns.
    tolerance : of one time step (default 1e-3), for populations and for the transmitted
        fraction of the light. Smaller steps are taken where the light changes.

    Ions relax only during the steps.

    Through a crystal the time grows as classes x slices x levels^3. On one core of a desktop
    processor a comb of 20 teeth in 8 x 8 levels takes about 15 s, 40 s with ``lifetime``, and
    6 teeth in 16 x 16 levels about 80 s; a few levels take well under a second.

    >>> table = [[0.7, 0.3], [0.3, 0.7]]
    >>> hole = burn(([0, 0.010], [0, 0.003], table), [(0.0, 100.0)], width=1e-4)
    >>> round(float(hole.spectrum(0.0)), 3)          # all of the absorption there is gone
    -1.0

    The same light empties only part of a crystal of optical depth 30:

    >>> thick = burn(([0, 0.010], [0, 0.003], table), [(0.0, 100.0)], width=1e-4, depth=30)
    >>> [round(float(d), 1) for d in thick.absorption(0.0)]          # before, after
    [30.0, 9.0]
    """
    lower, upper, strength, decay = _lines(lines, pol, k, n)
    n_l = len(lower)
    if lifetime is not None and not _number(lifetime) > 0:
        raise ValueError(f"the lifetime is a positive number of seconds, not {lifetime}")
    steps = _steps(steps, width, timed=lifetime is not None or relaxation is not None)
    kinetic = _relaxation(relaxation, n_l)
    start = _weights(weights, n_l)
    line = _line(line)
    nu = upper[:, None] - lower[None, :]

    background = start                             # of the ions that no burn meets
    for _, _, time in steps:
        if time is not None:
            background = _exp_rates(kinetic * time) @ background

    if depth is None:
        if (slices, resolution, tolerance) != (None, None, None):
            raise ValueError("slices, resolution and tolerance are for a crystal that absorbs the "
                             "burning light: give its depth too")
        ends = [end for intervals, _, _ in steps for pair in intervals for end in pair]
        shifts, hits = _classes(nu, strength, steps, ends)
        # the solver of a crystal at no depth: one slice, the light unweakened, one time step
        (populations,), _ = _through(shifts, hits, np.array([[-np.inf, np.inf]]), nu, strength, decay,
                                     0.0, np.zeros(len(shifts)), steps, start, lifetime, kinetic,
                                     1, 1e-3)
        return Burnt(shifts, populations, background, start, lower, upper, strength, line)

    depth, slices, resolution, tolerance = _crystal(depth, slices, resolution, tolerance)
    norm = strength.sum(axis=0) @ start
    if not norm > 0:
        raise ValueError("this crystal does not absorb before burning: the weights put every ion "
                         "on lower levels that have no line for this light")
    coarse, fine, note = _pieces(steps, resolution, nu[strength > 0], line, depth)

    def through(pieces, count, tolerance):
        shifts, hits = _classes(nu, strength, steps, pieces.ravel())
        by_slice, light = _through(shifts, hits, pieces, nu, strength, decay, depth / norm / count,
                                   _area(shifts[:, 0], shifts[:, 1], line), steps, start,
                                   lifetime, kinetic, count, tolerance)
        return shifts, by_slice, light

    shifts, by_slice, light = through(fine, slices, tolerance)
    populations = by_slice.mean(axis=0)
    error = None
    if slices > 1:
        half_shifts, half, _ = through(coarse, slices // 2, 4 * tolerance)
        error = _difference(shifts, populations, half_shifts, half.mean(axis=0))
    return Burnt(shifts, populations, background, start, lower, upper,
                 strength, line, depth, by_slice, light, error, note)


@dataclass(eq=False)
class Burnt:
    """The result of :func:`burn`. Positions of holes and antiholes are exact for the levels
    given. Depths are only as good as the branching ratios, rates and widths given, and hold under
    the assumptions of the module docstring.

    shifts : (classes, 2), GHz: class c is the ions with ``shifts[c, 0] < s < shifts[c, 1]``,
        whose line u <- l lies at s + E_u - E_l. Only classes that some burn meets are listed.
    populations : (classes, lower levels), each row summing to 1. Through a crystal: the mean
        over its length, which is what the absorption of the whole depends on.
    background : populations of all other ions: ``weights`` unless ``relaxation`` moved them.
    weights : populations before burning.
    lower_energies, upper_energies : GHz. strength : [upper, lower] in the unit of ``photons``:
        summed over the upper states it is 1 on average over the lower. As a table again, that of
        a polarised LinesAtField decays by the polarised strengths, so it is not the same.
    line, depth : as given to :func:`burn`.

    Through a crystal (``depth`` given), else None:

    by_slice : (slices, classes, lower levels), the first slice where the light enters.
    transmission : for every step an array with the rows (low, high, fraction): of the photons of
        this step between low and high (GHz) this fraction came out of the other face.
    error : the largest difference between a number in ``populations`` and the same from half as
        many slices, about half as many frequency pieces cut elsewhere, and time steps four times
        as tolerant. An estimate of the error, not a bound: a feature much narrower than the
        pieces, as the overlapping edges of several burns can leave, escapes it. None with one
        slice.
    note : words when the frequency pieces are too wide for ``error`` to be trusted, else None.
    """

    shifts: np.ndarray
    populations: np.ndarray
    background: np.ndarray
    weights: np.ndarray
    lower_energies: np.ndarray
    upper_energies: np.ndarray
    strength: np.ndarray
    line: tuple | None = None
    depth: float | None = None
    by_slice: np.ndarray | None = None
    transmission: list | None = None
    error: float | None = None
    note: str | None = None

    def population(self, upper: int, lower: int, frequency: float) -> np.ndarray:
        """Populations of the lower levels in the ions whose line upper <- lower lies at
        ``frequency`` (GHz). Through a crystal: the mean over its length."""
        s = frequency - (self.upper_energies[upper] - self.lower_energies[lower])
        inside = np.flatnonzero((self.shifts[:, 0] <= s) & (s < self.shifts[:, 1]))
        return (self.populations[inside[0]] if len(inside) else self.background).copy()

    def spectrum(self, offsets, width: float = 0.0, shape: str = "gaussian") -> np.ndarray:
        """Change of the absorption at ``offsets`` (GHz, the frequency axis of the burns), in
        units of the absorption that all lines together would have at the centre of the line
        before burning if their splittings were zero (the unit
        of ``strength`` drops out): 0 is unchanged, -1 transparent if the line is broad, positive
        an antihole.

        width : full width at half maximum in GHz of the line shape of one ion as the probe sees
            it, "gaussian" or "lorentzian"; 0 for none, which leaves the widths of the burns.

        Area. The integral over all offsets is sum_l S_l (change of the number of ions in level
        l) / sum_l S_l w_l, with S_l the sum of the strengths of the lines from level l, w the
        weights, and the ions counted over all shifts s, burnt or not, each s as the line at s
        over the line at its centre. Burning and relaxation only move ions between the levels,
        so the area is zero if every level absorbs equally strongly in total.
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
        if self.line is not None and width > 0:
            low, high, of = _by_the_line(low, high, self.line)
            delta = delta[of] * (_area(low, high, self.line) / (high - low))[:, None]
        change = np.zeros(x.size)
        for u, l_ in np.argwhere(self.strength > 0):
            at = x.reshape(-1) - (self.upper_energies[u] - self.lower_energies[l_])
            seen = _seen(at, self.line, width, shape)
            burnt = np.concatenate([(below(y - low) - below(y - high)) @ delta[:, l_] for y in
                                    np.array_split(at[:, None], 1 + at.size * len(low) // 10**6)])
            if self.line is not None and width == 0:    # the line at exactly this shift
                burnt = burnt * seen
            resting = (self.background[l_] - self.weights[l_]) * seen
            change += self.strength[u, l_] * (burnt + resting)
        change /= before
        return change.reshape(x.shape)[()]

    def absorption(self, offsets, width: float = 0.0, shape: str = "gaussian"):
        """(before, after): the optical depth (alpha L) of the whole crystal at ``offsets``, for
        light weak enough to change nothing. It is the integral of the absorption over the
        length; the transmission is exp(-after). Needs ``burn(..., depth=)``; ``width`` and
        ``shape`` as in :meth:`spectrum`.
        """
        if self.depth is None:
            raise ValueError("optical depths need that of the unburnt crystal: give depth to burn")
        change = self.spectrum(offsets, width, shape)
        x = np.asarray(offsets, float)
        before = sum(self.strength[u, l_] * self.weights[l_] * _seen(
            x - (self.upper_energies[u] - self.lower_energies[l_]), self.line, width, shape)
            for u, l_ in np.argwhere(self.strength > 0))
        before = self.depth * before / (self.strength.sum(0) @ self.weights)
        return before[()], (before + self.depth * change)[()]

    def __repr__(self) -> str:
        crystal = ""
        if self.depth is not None:
            crystal = (f"; through a crystal of optical depth {self.depth:g} in "
                       f"{len(self.by_slice)} slices")
            if self.error is not None:
                crystal += (f"; half as many slices and frequency pieces change a population by "
                            f"up to {self.error:.1g}, {self.error * self.depth:.1g} in optical depth "
                            "(features much narrower than the pieces can "
                            "escape that)")
            if self.note is not None:
                crystal += "; " + self.note
        return (f"Burnt({len(self.shifts)} classes of ions, strength [upper, lower] = "
                f"{self.strength.shape}; positions are exact for the levels "
                f"given, depths only as good as the branching ratios, rates and widths{crystal})")


def _classes(nu, strength, steps, ends):
    """The classes of ions that some burn meets: (shifts [class, 2], how many burns of each step
    meet each line [class, step, upper, lower]). ``ends``: every frequency at which a burn may
    change. Between two neighbouring edges of s the same lines meet the same burns."""
    edges = _distinct(np.asarray(ends)[:, None] - nu[strength > 0][None, :])
    shifts = np.stack([edges[:-1], edges[1:]], axis=1)
    at = shifts.mean(axis=1)[:, None, None] + nu                 # [class, upper, lower]
    hits = np.stack([sum(((at >= low) & (at <= high)) & (strength > 0) for low, high in intervals)
                     for intervals, _, _ in steps], axis=1)
    met = hits.any(axis=(1, 2, 3))
    return shifts[met], hits[met]


def _area(low, high, line):
    """The ions of the shifts from low to high: the integral of the line over its height at the
    centre, in GHz."""
    if line is None:
        return high - low
    centre, fwhm, shape = line
    if shape == "gaussian":
        scale = 2 * np.sqrt(np.log(2)) / fwhm
        return np.sqrt(np.pi) / (2 * scale) * (erf(scale * (high - centre))
                                              - erf(scale * (low - centre)))
    return fwhm / 2 * (np.arctan(2 * (high - centre) / fwhm) - np.arctan(2 * (low - centre) / fwhm))


def _by_the_line(low, high, line):
    """The classes cut into parts that are narrow against the line where they are, so that its
    ions lie evenly within each: (low, high, class of each part). The cuts are steps of 1/300 of
    the width within 2 widths of the centre and grow by 1/600 of the distance beyond: up to 5
    widths for a Gaussian, which has no ions further out, and as far as the classes reach for a
    Lorentzian."""
    centre, fwhm, shape = line
    far = 5.0 if shape == "gaussian" else max(2.0, np.abs(np.r_[low, high] - centre).max() / fwhm)
    tail = 2 * (1 + 1 / 600) ** np.arange(1, np.log(far / 2) * 600 + 1)
    grid = centre + fwhm * np.r_[-tail[::-1], np.linspace(-2, 2, 1201), tail]
    cuts = _distinct(np.r_[low, high, grid[(grid > low.min()) & (grid < high.max())]])
    middle = (cuts[:-1] + cuts[1:]) / 2
    of = np.clip(np.searchsorted(low, middle) - 1, 0, None)        # classes: sorted, apart
    inside = (middle > low[of]) & (middle < high[of])
    return cuts[:-1][inside], cuts[1:][inside], of[inside]


def _seen(at, line, width, shape):
    """The line of the crystal at the shifts ``at`` as a probe with the line ``width`` sees it,
    in units of its height at the centre (a Voigt profile)."""
    if line is None:
        return np.ones_like(at)
    centre, fwhm, own = line

    def parts(fwhm, shape):                      # (Gaussian sigma, Lorentzian half width)
        if shape == "gaussian":
            return fwhm / np.sqrt(8 * np.log(2)), 0.0
        return 0.0, fwhm / 2

    (sigma, gamma), (probe_sigma, probe_gamma) = parts(fwhm, own), parts(width, shape)
    return (voigt_profile(at - centre, np.hypot(sigma, probe_sigma), gamma + probe_gamma)
            / voigt_profile(0.0, sigma, gamma))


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


def _crystal(depth, slices, resolution, tolerance):
    slices = 20 if slices is None else slices
    tolerance = 1e-3 if tolerance is None else tolerance
    if not _number(depth) >= 0:
        raise ValueError(f"the depth is an optical depth, 0 or more, not {depth}")
    if not (_number(slices) >= 1 and _number(slices) == int(_number(slices))):
        raise ValueError(f"slices is a whole number, 1 or more, not {slices}")
    if resolution is not None and not _number(resolution) > 0:
        raise ValueError(f"the resolution is a positive number of GHz, not {resolution}")
    if not 0 < _number(tolerance) <= 0.1:
        raise ValueError(f"the tolerance of a time step lies above 0 and at most 0.1, "
                         f"not {tolerance}")
    return float(depth), int(slices), resolution, float(tolerance)


def _line(line):
    if line is None:
        return None
    wrong = ValueError("line is (centre, full width at half maximum) in GHz, and optionally "
                       f"'gaussian' or 'lorentzian', not {line!r}")
    if not isinstance(line, (tuple, list)) or len(line) not in (2, 3):
        raise wrong
    centre, fwhm, shape = (*line, "gaussian")[:3]
    if not (np.isfinite(_number(centre)) and _number(fwhm) > 0
            and shape in ("gaussian", "lorentzian")):
        raise wrong
    return float(centre), float(fwhm), shape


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
