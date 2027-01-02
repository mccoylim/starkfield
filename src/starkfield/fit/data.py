# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
r"""One fit of the Hamiltonian parameters to measured data of every kind.

    chi2 = sum over data sets and points ((calculated - observed)/sigma)^2 + priors

**Linear terms** (scales, backgrounds, line strengths, a lattice heat capacity) are solved for
inside every evaluation, with their bounds (variable projection). The Jacobian is that of the
calculated values with every change that the linear terms can imitate projected out (L. Kaufman,
BIT 15, 49 (1975)), so (J^T J)^-1 is the block of the Hamiltonian parameters in the covariance of
the joint fit of all of them, and J^T r is the exact gradient.

**Relative weights** of the data sets are their sigmas and nothing else: a set with 2000 points and
a sigma that is too small decides the fit. Where no sigma is given it is estimated from the
residuals of that set, sigma^2 = tau sum d^2 / (points - parameters that the set absorbs), and the
fit is repeated until the estimates stay the same (within 1 %; from the twelfth round in half steps,
and a note says so if 30 rounds are not enough). tau >= 1 counts the correlation of neighbouring
residuals along the axis (:mod:`._claims`; 1 for data without one), so a finely sampled curve that
the model misses smoothly does not count every point as independent. A curve starts at 5 % of the
spread of its values and comes down: a smooth set started at its point-to-point scatter would
outweigh all others and hold the fit where the model misses it least. Where the other sets miss by
far more than their sigma, the weight of an estimated one is uncertain and a warning asks for its
sigma. A set that is absorbed (fewer than 3 points to spare) is refused: give its sigma. chi2 of a
set with an estimated sigma tests nothing. The estimates are those of the best solution; another one
can come closer under its own.

**What the data determine.** A result is in one state (``result.state``; :mod:`._claims`):
"failed", no acceptable fit (no converged minimum, or the model does not describe a set), with no
error bar anywhere; "unfinished", a minimum that the time limit left untested, with none either;
"open", parameters that the data do not determine get no error bar and the
result names the combinations (so does a parameter whose linear error is larger than half of its
allowed range); "several", another solution is close to the best, and the errors hold only around
the one shown; "local", one solution, but nobody looked for others to the end ("lm", "de" and other
methods than "multistart", one start, a time limit); "single", the
search found one solution. ``result.information`` gives the error of each parameter
with all data and without each set, by the same rules; the columns without a set are linearised
estimates. Errors are those of normal statistics: with an estimated sigma from fewer than some 20
points of a set they are a little small (Student t).

**A model that misses data** by more than their errors, or with residuals that are correlated
along the axis, is named in ``result.misfit`` (set: factor), and the error bars are scaled for
that (:mod:`._claims`); ``determined`` is True only for "single" without a misfit and without a doubted sigma. The scaled
errors do not contain the error of the model itself.

**Where the search starts.** With level energies, at the solutions of these. With spectra only, at
the solutions of their peak positions read as levels (in an absorption spectrum from the
differences of peaks that recur) and at spectra broadened and then sharpened. Then other
solutions are looked for: solutions of powder data mostly have the same levels and other
wavefunctions, so parameter sets with the levels of the best ones are tried on all data, unless six
solutions are within 4 of the best in chi2 already. A powder spectrum with bulk data and no start
values takes 1 to 6 minutes on one core. ``workers`` spreads the first part of the search over
processes, ``max_seconds`` limits it.

**No search is certain.** In simulations without start values it sometimes missed the best solution,
mostly with a misfit as the sign of it; docs/data_fit_checks.md has the numbers. Give ``start`` or
level energies where you have them.

>>> from starkfield import Hamiltonian, Ion
>>> import numpy as np
>>> from starkfield.fit.datasets import Levels, Susceptibility
>>> yb = Hamiltonian(Ion("Yb3+", basis="multiplet"), "D3d")
>>> T = np.linspace(2.0, 300.0, 40)
>>> chi = 2.57 / T                                              # a Curie law, not a fit target
>>> levels = Levels([0, 620, 660, 940], sigma=5.0)
>>> fit = DataFit(yb, [levels, Susceptibility(T, chi, sigma=0.05)])
>>> fit.names[:3]
['B20', 'B40', 'B43']
"""
from __future__ import annotations

import copy
import itertools
import logging
import math
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, fields, replace

import numpy as np
from scipy.optimize import least_squares, minimize_scalar, nnls
from scipy.stats import chi2 as chi2_law
from scipy.stats import qmc

from ..constants import MEV
from .. import check
from .._question import Question, WrongArguments, offer
from ..field import _find_rotation, equivalent_solutions, rotate, strength
from ..hamiltonian import Hamiltonian
from ..symmetry import PointGroup, rotation_matrix
from . import _claims, _rivals
from ._core import (Problem, Search, _again, _attempt, _collect, _distinct, central_difference,
                    check_time, refine, search)
from ._model import Model
from .datasets import (DataSet, EPRSpectrum, GValues, Levels, Lines, NeutronSpectrum,
                       OpticalSpectrum, _Spectrum)
from .hyperfine_sets import (HyperfineTransitions, SpinTensors, TooClose, opposite_signs,
                             with_priors)
from .levels import Level, LevelFit, _default_bounds, _LevelProblem, _moves_basis
from .result import (FitResult, _plain, analyse, covariance_matrix, first_order, scaled_svd,
                     _shown)

log = logging.getLogger(__name__)

__all__ = ["DataFit", "DataResult"]

_SPARE = 3.0                  # fewest points to spare for an estimated sigma
_SAME = 0.1                   # residuals that differ by less (in sigma) are the same data
_MOST = 4000                  # points of a spectrum above which the search uses bins
_PATTERNS = 6                 # level patterns of free-line solutions that are followed with A
_LARGE = 3.0                  # chi2 per spare point above which a set may be the wrong one
_MISFIT = 0.05                # first guess of an unknown sigma of a curve: this part of its spread
_DENSE = 0.2                    # Lines.crowding from which on a result warns
_NEXT = 2e-4                  # how far the second derivatives step, relative to max(|x|, 1)
_RESTARTS = 100                 # restarts by random steps for lines without assignment
_TRIES = 16                     # points looked at for each; the best one is refined
_BASES = 4                      # the best solutions that restarts start from
_HITS = 5                        # runs that must end in a solution for it to be called the only one
_SEARCH = 0.8                    # part of max_seconds for the search; the rest refines the best
_RECENT = 20                     # evaluations whose times are kept
_LAST = 1.0                      # seconds that this last refinement gets at least
_OVER = 0.1                      # the errors are begun if they seem to end this far past the limit
_ROOM = 1.25                     # margin of the limit advised for the errors
_WIDER = (3, 8)                 # times n_starts, n_screen: the further screen for such lines


@dataclass
class _Solved:
    """One data set at one x. residual, design and basis: its data rows, then its prior rows.

    coefficients : the linear terms c. design : weighted columns. basis : orthonormal basis of the
    columns that are not held at a bound.
    """

    curve: object
    sigma: np.ndarray
    coefficients: np.ndarray
    residual: np.ndarray
    design: np.ndarray
    basis: np.ndarray
    active: np.ndarray


def _bounded_lstsq(a: np.ndarray, b: np.ndarray, lower: np.ndarray):
    """(c, mask of the columns not at a bound) of least squares with c >= 0 where lower is 0."""
    m = a.shape[1]
    if not m:
        return np.zeros(0), np.zeros(0, bool)
    norm = np.linalg.norm(a, axis=0)
    norm = np.where(norm > 0, norm, 1.0)
    scaled = a / norm
    free = np.isneginf(lower)
    c = np.zeros(m)
    if not free.all():
        rest, target = scaled[:, ~free], b
        if free.any():                          # remove what the free columns can imitate
            q = _orthonormal(scaled[:, free])
            rest, target = rest - q @ (q.T @ rest), b - q @ (q.T @ b)
        c[~free] = nnls(rest, target, maxiter=50 * m)[0]
    if free.any():
        c[free] = np.linalg.lstsq(scaled[:, free], b - scaled[:, ~free] @ c[~free], rcond=1e-10)[0]
    return c / norm, free | (c > 0)


def _orthonormal(a: np.ndarray) -> np.ndarray:
    """Orthonormal basis of the columns of ``a``."""
    if not a.shape[1]:
        return a
    u, s, _ = np.linalg.svd(a, full_matrices=False)
    return u[:, s > 1e-8 * max(s[0], 1e-300)]


class _DataProblem(Problem):
    """chi2 of all data sets as a function of x = (Hamiltonian parameters, own parameters of the
    sets)."""

    # evaluations of data sets cost milliseconds, and data that leave a valley open would be
    # followed along it for thousands of steps
    tolerances = ((1e-9, 60, 3), (1e-6, 8, 10))
    rival_warnings = False              # the state of a DataResult says it
    estimates = ()                      # Problem.point_charges: said by the claim if held

    @property
    def unstable(self) -> str:
        if self.level_problems:
            return Problem.unstable
        return ("The fit did not converge: the search stopped before the lowest chi2 near this "
                "point was reached.")

    #: max_seconds of the fit, and whether its search runs
    limit: float | None = None
    searching = False

    def __init__(self, hamiltonian, sets, names, constant, tied, k):
        self._start_clock()
        self.hamiltonian, self.data, self.k = hamiltonian, sets, k
        self.ham_names = names
        self.own = list(dict.fromkeys(n for s in sets for n in s.parameters))    # some are shared
        self.names = [*names, *self.own]
        # value of the parameters that vary = base + matrix @ x, as in the level fit
        self.constant = {n: v for n, v in constant.items() if n not in tied}
        self.vary = [*names, *(n for n, (_, row) in tied.items() if np.any(row))]
        self.base = np.array([0.0] * len(names) + [tied[n][0] for n in self.vary[len(names):]])
        self.matrix = np.vstack([np.eye(len(names)), *(tied[n][1] for n in self.vary[len(names):])])
        self.constant |= {n: b for n, (b, row) in tied.items() if not np.any(row)}
        self._tied = tied
        self.moves = np.flatnonzero(_moves_basis(hamiltonian, self.vary, self.matrix))
        self.scales = {s.name: 1.0 if s.known else _first_sigma(s) for s in sets}
        self.smooth: dict = {}
        self.n_offsets = 0
        self.level_problems: dict = {}
        self._clear()
        self._build_levels()

    # ------------------------------------------------------------ bookkeeping
    @contextmanager
    def rough(self):
        """The powder grids with a larger tolerance. Results of earlier fits share the data sets, so
        an interruption must leave them exact."""
        sets = _powder_sets(self)
        try:
            self._set_rough(sets, True)
            yield bool(sets)
        finally:
            self._set_rough(sets, False)

    def _set_rough(self, sets: list, on: bool) -> None:
        for s in sets:
            s.rough, s._grid = on, None
        if sets:
            self._clear()

    def _clear(self) -> None:
        self._cache: dict = {}
        self._rows = None

    def __getstate__(self):
        return dict(self.__dict__, _cache={}, _rows=None)

    def _copy(self):
        new = object.__new__(type(self))
        new.__dict__ = dict(self.__dict__, scales=dict(self.scales), smooth=dict(self.smooth),
                            level_problems={n: p._copy()
                                            for n, p in self.level_problems.items()})
        new._clear()
        return new

    def _build_levels(self) -> None:
        """One level problem per set of levels, with its sigma."""
        for s in self.data:
            if not isinstance(s, Levels):
                continue
            sigma = (s.sigma if s.known else self.scales[s.name]) * s.unit_factor
            lp = _LevelProblem(self.hamiltonian, s.levels, s.offset, self.ham_names,
                               self.constant, self._tied, sigma, self.k)
            lp.lo, lp.hi = self.lo[:len(self.ham_names)], self.hi[:len(self.ham_names)]
            self.level_problems[s.name] = lp

    lo = hi = np.zeros(0)
    stop_at = math.inf       # of time.monotonic(): later an evaluation raises TimeoutError

    def set_bounds(self, lo, hi) -> None:
        self.lo, self.hi = np.asarray(lo, float), np.asarray(hi, float)
        for lp in self.level_problems.values():
            lp.lo, lp.hi = self.lo[:len(self.ham_names)], self.hi[:len(self.ham_names)]

    def set_scales(self, scales: dict) -> None:
        self.scales.update(scales)
        lo, hi = self.lo, self.hi
        self._build_levels()
        self.set_bounds(lo, hi)
        self._clear()

    def rows_of(self) -> list[tuple[DataSet, int, int]]:
        """(set, data rows, prior rows) in the order of the residual."""
        if self._rows is None:
            self._rows = []
            for s in self.data:
                if s.name in self.level_problems:
                    lp = self.level_problems[s.name]
                    self._rows.append((s, len(lp.units) - len(lp.idle_rows), 0))
                else:
                    self._rows.append((s, len(s), len(s.priors)))
        return self._rows

    def slices(self) -> dict[str, slice]:
        ends = np.cumsum([0, *(n + p for _, n, p in self.rows_of())])
        return {s.name: slice(int(a), int(b))
                for (s, _, _), a, b in zip(self.rows_of(), ends, ends[1:])}

    def sigma_of(self, s: DataSet) -> np.ndarray:
        return s.shape * self.scales[s.name]

    def _level_rows(self, name: str) -> np.ndarray:
        """Places of the residual of a level problem that are data."""
        lp = self.level_problems[name]
        return np.delete(np.arange(len(lp.units)), lp.idle_rows).astype(int)

    @property
    def idle_rows(self) -> list[int]:
        """Rows of the residual that are no data of their own: of a printed tensor, the zeros of its
        form and the second place of a number that stands there twice."""
        out = []
        for s, part in zip(self.data, self.slices().values()):
            if isinstance(s, SpinTensors):
                out += (part.start + np.setdiff1d(np.arange(len(s)), s.first())).tolist()
        return out

    @property
    def idle(self) -> int:
        return len(self.idle_rows)

    def of_numbers(self, r) -> np.ndarray:
        """The residual with that of a printed number, in units of its error, at its first place."""
        r = np.array(r, float)
        for s, part in zip(self.data, self.slices().values()):
            if isinstance(s, SpinTensors):
                r[part.start + s.first()] = s.printed().T @ r[part][:len(s)]
        return r

    @property
    def units(self) -> np.ndarray:
        parts = []
        for s, _, _ in self.rows_of():
            if s.name in self.level_problems:
                parts.append(self.level_problems[s.name].units[self._level_rows(s.name)])
            else:
                parts.append(np.r_[self.sigma_of(s), [v[1] for v in s.priors.values()]])
        return np.concatenate(parts)

    @property
    def labels(self) -> list[str]:
        out = []
        for s, _, _ in self.rows_of():
            if s.name in self.level_problems:
                lp = self.level_problems[s.name]
                out += [f"{s.name}: {lp.labels[i]}" for i in self._level_rows(s.name)]
            else:
                out += [f"{s.name}[{i}]" for i in range(len(s))]
                out += [f"prior {s.name}.{t}" for t in s.priors]
        return out

    # ------------------------------------------------------------ parameters and model
    def params(self, x: np.ndarray) -> dict[str, float]:
        """Independent parameters of the Hamiltonian at x."""
        h = np.asarray(x, float)[:len(self.ham_names)]
        return self.constant | dict(zip(self.vary, (self.base + self.matrix @ h).tolist()))

    def own_values(self, x) -> dict[str, float]:
        return dict(zip(self.own, map(float, x[len(self.ham_names):])))

    def all_params(self, x):
        out = self.params(x)
        group = self.hamiltonian.group
        if group is not None:
            for name, tie in group.constraints(2 * self.hamiltonian.ion.l).items():
                if any(free in out for free in tie):
                    out[name] = float(sum(c * out.get(free, 0.0) for free, c in tie.items()))
        return out | self.own_values(x)

    def model(self, x) -> Model:
        """The Hamiltonian solved at x; the last one is kept."""
        key = np.asarray(x, float)[:len(self.ham_names)].tobytes()
        if self._cache.get("model", (None,))[0] != key:
            self._cache["model"] = key, Model(self.hamiltonian, self.params(x), self.vary, self.k)
        return self._cache["model"][1]

    def _level_problem(self, name: str, x) -> tuple[_LevelProblem, np.ndarray]:
        """The level problem with the scheme of the model, so that H is solved once."""
        lp = self.level_problems[name]
        h = np.asarray(x, float)[:len(self.ham_names)]
        lp._cached = h.tobytes(), self.model(x).scheme
        return lp, h

    _held = None                        # (x, choice of every set there), see holding

    @contextmanager
    def holding(self, x):
        """At the points next to x, those of the numerical second derivatives of the test for a
        minimum, every set keeps the choice between calculated lines that it makes at x: the
        derivatives must be those of one smooth function, and with a free choice a step can
        cross to another one. Further away the choice is made anew, since there the same places
        in the order of the energies need not be the same states. A set whose model ends near x
        (``beyond``) gives numbers there too."""
        self._clear()
        self.residual(x)
        self._held = np.array(x, float), {s.name: copy.copy(s.last) for s in self.data}
        for s in self.data:
            s.beyond = True
        self._clear()
        try:
            yield
        finally:
            self._held = None
            for s in self.data:
                s.held = None
                s.beyond = False
            self._clear()

    # ------------------------------------------------------------ residual
    def match(self, x):
        if not self.level_problems:
            return None
        out = []
        for name in self.level_problems:
            lp, h = self._level_problem(name, x)
            out.append(lp.match(h))
        return tuple(out)

    def solved(self, x, s: DataSet) -> _Solved:
        """The linear terms of one set at x."""
        key = np.asarray(x, float).tobytes()
        if self._cache.get(s.name, (None,))[0] != key:
            self._cache[s.name] = key, self._solve(x, s)
        return self._cache[s.name][1]

    def _solve(self, x, s: DataSet, without: int | None = None) -> _Solved:
        check_time()
        if self._held is not None:
            at, choices = self._held
            near = np.all(np.abs(np.asarray(x, float) - at) <= _NEXT * np.maximum(np.abs(at), 1.0))
            s.held = choices[s.name] if near else None
        curve = s.curve(self.model(x), self.own_values(x))
        if unknown := set(s.priors) - set(curve.terms):
            raise ValueError(f"{s.name}: priors for unknown terms {', '.join(sorted(unknown))}; "
                             f"there are {', '.join(curve.terms) or 'none'}")
        sigma = self.sigma_of(s)
        columns, target = curve.columns, s.y - curve.offset
        if s.name in self.smooth:
            columns, target = self.smooth[s.name] @ columns, self.smooth[s.name] @ target
        a, b = columns / sigma[:, None], target / sigma
        if s.priors:
            rows = np.zeros((len(s.priors), len(curve.terms)))
            for i, (term, (value, width)) in enumerate(s.priors.items()):
                rows[i, curve.terms.index(term)] = 1 / width
            a = np.vstack([a, rows])
            b = np.r_[b, [value / width for value, width in s.priors.values()]]
        used = np.ones(len(b))
        if without is not None:
            used[without] = 0.0
        c, active = _bounded_lstsq(a * used[:, None], b * used, curve.lower)
        norm = np.linalg.norm(a[:, active], axis=0)
        basis = _orthonormal(a[:, active] / np.where(norm > 0, norm, 1.0))
        return _Solved(curve, sigma, c, a @ c - b, a, basis, active)

    def residual(self, x, match=None):
        check_time()
        if time.monotonic() > self.stop_at:
            raise TimeoutError
        begin = time.perf_counter()
        if self.level_problems and match is None:
            match = self.match(x)
        parts, level = [], 0
        for s in self.data:
            if s.name in self.level_problems:
                lp, h = self._level_problem(s.name, x)
                parts.append(lp.residual(h, match[level])[self._level_rows(s.name)])
                level += 1
            else:
                parts.append(self.solved(x, s).residual)
        out = np.concatenate(parts)
        if not np.all(np.isfinite(out)):
            raise ValueError(f"the calculation is not finite at {self.all_params(x)}")
        self._took("residual", time.perf_counter() - begin)
        return out

    # ------------------------------------------------------------ the time limit
    def _start_clock(self) -> None:
        # shared with copies; "kept": what the errors took off the search, where that ended it;
        # "first": set while the first refinement runs in this process
        self.times = {"residual": [], "jacobian": [], "said": [], "kept": [], "first": []}

    def _took(self, kind: str, seconds: float) -> None:
        self.times[kind].append(seconds)
        del self.times[kind][:-_RECENT]
        if self.limit is not None and not self.times["said"] and self.typical() > self.limit:
            self.times["said"].append(True)
            log.warning("one evaluation of this fit takes %.0f s, longer than max_seconds=%g: the "
                        "fit cannot keep that limit. Take fewer points of the data or a larger "
                        "limit", seconds, self.limit)

    def typical(self, kind: str = "residual") -> float:
        """Seconds of an evaluation: the median of the recent ones that worked something out,
        so that a single stall does not count; 0 if there is none. A jacobian worked something
        out if it took a twentieth of a residual: most only look their slopes up."""
        recent = sorted(self.times[kind])
        if not recent:
            return 0.0
        floor = 0.05 * (recent[round(0.9 * (len(recent) - 1))] if kind == "residual"
                        else self.typical())
        work = [t for t in recent if t >= floor]
        return float(np.median(work)) if work else 0.0

    def _errors_take(self) -> float:
        """Seconds that the errors take: the test for a minimum takes the jacobian twice for
        every parameter, each time at new values, so with an evaluation of its own."""
        one = self.typical()
        return (2 * len(self.names) + 3) * (one + (self.typical("jacobian") or one))

    def _needed(self) -> float:
        """Seconds that the errors and the last step before them take; 0 where that is little."""
        cost = self._errors_take()
        return cost + 2 * self.typical() if cost > _LEAST_CHECK else 0.0

    def _reserve(self) -> float:
        """Seconds of the limit to keep for the errors: what they need, but nothing where that is
        more than half of it, which would leave too little to reach a minimum. Once the search
        has ended for them, the time stays kept."""
        if self.limit is None:
            return 0.0
        if self.times["kept"]:
            return self.times["kept"][0]
        keep = self._needed()
        return keep if keep <= 0.5 * self.limit else 0.0

    def late(self) -> bool:
        """While the search runs, it ends after its part of what the errors leave of the limit.
        The first refinement is not ended for them: what follows would only begin it again."""
        if self.deadline is None or not self.searching or self.times["first"]:
            return super().late()
        keep, now = self._reserve(), time.time()
        late = now >= self.deadline - _SEARCH * keep
        if late and now < self.deadline:
            self.times["kept"][:] = [keep]
        return late

    # ------------------------------------------------------------ derivatives
    def gradient(self, x, s: DataSet) -> np.ndarray:
        """d(calculated)/dx at fixed linear terms, divided by sigma; data and prior rows."""
        solved = self.solved(x, s)
        curve, c = solved.curve, solved.coefficients
        n_h = len(self.ham_names)
        dham, own = curve.derivative(c) if curve.derivative else (None, {})
        out = np.zeros((len(solved.residual), len(self.names)))

        def calculated(y):
            new = s.curve(self.model(y), self.own_values(y))
            return new.offset + new.columns @ c

        def numerical(j):
            def along(t):
                y = np.array(x, float)
                y[j] = t[0]
                return calculated(y)
            return central_difference(along, x[j:j + 1], self.lo[j:j + 1], self.hi[j:j + 1])[:, 0]

        for j in range(n_h) if dham is None else ():
            out[:len(s), j] = numerical(j)
        if dham is not None:
            out[:len(s), :n_h] = dham @ self.matrix
            if len(self.moves):
                out[:len(s), self.moves] = self._moved_slopes(x, s, curve, c, solved.sigma)
        for name in s.parameters:
            j = self.names.index(name)
            out[:len(s), j] = own[name] if name in own else numerical(j)
        if s.name in self.smooth:
            out[:len(s)] = self.smooth[s.name] @ out[:len(s)]
        out[:len(s)] /= solved.sigma[:, None]
        return out

    def _moved_slopes(self, x, s: DataSet, curve, c, sigma) -> np.ndarray:
        """d(calculated)/dx for the parameters ``moves``, which the slopes of ``curve`` miss (see
        ``_moves_basis``): differences, at the linear terms c and the choices between calculated
        lines that the set makes at x."""
        own, held = self.own_values(x), s.held
        if held is None:
            s.curve(self.model(x), own)
            s.held = s.last
        term = dict(zip(curve.terms, c))
        # central_difference wants values in units of about their errors; where the signal lies
        # far below sigma its step would grow until it jumps over lines
        largest = np.abs(curve.offset + curve.columns @ c).max()
        unit = np.minimum(sigma, 1e-3 * largest) if largest else sigma

        def along(t):
            y = np.array(x, float)
            y[self.moves] = t
            new = s.curve(self.model(y), own)
            # a line with a strength of its own may enter or leave at the edge of the window
            used = np.array([term.get(name, 0.0) for name in new.terms])
            return (new.offset + new.columns @ used) / unit

        try:
            return central_difference(along, x[self.moves], self.lo[self.moves],
                                      self.hi[self.moves]) * np.reshape(unit, (-1, 1))
        finally:
            s.held = held

    def jacobian(self, x, match=None):
        # the model at x is not timed as part of the slopes: _errors_take counts the two apart
        for s in self.data:
            if s.name not in self.level_problems:
                self.solved(x, s)
        begin = time.perf_counter()
        if self.level_problems and match is None:
            match = self.match(x)
        parts, level = [], 0
        for s in self.data:
            if s.name in self.level_problems:
                lp, h = self._level_problem(s.name, x)
                j = lp.jacobian(h, match[level])
                rows = self._level_rows(s.name)
                block = np.zeros((len(rows), len(self.names)))
                block[:, :len(h)] = j[rows]
                level += 1
            else:
                gradient = self.gradient(x, s)
                basis = self.solved(x, s).basis
                block = gradient - basis @ (basis.T @ gradient)
            parts.append(block)
        out = np.vstack(parts)
        self._took("jacobian", time.perf_counter() - begin)
        return out

    # ------------------------------------------------------------ sigmas and counts
    def leverage(self, x, match) -> np.ndarray:
        """For every residual row, the part of a parameter that it absorbs (diagonal of the hat
        matrix of the joint linear fit)."""
        jacobian = self.jacobian(x, match)
        length = np.linalg.norm(jacobian, axis=0)
        jacobian = jacobian / np.where(length > 0, length, 1.0)
        orthonormal = _orthonormal(jacobian)
        out = np.sum(orthonormal ** 2, axis=1)
        for s, part in zip(self.data, self.slices().values()):
            if s.name in self.level_problems:
                lp = self.level_problems[s.name]
                weight = np.zeros(len(lp.units))
                for group in lp.groups:
                    weight[group] = lp.sigma[group] ** -2 / np.sum(lp.sigma[group] ** -2)
                out[part] += weight[self._level_rows(s.name)]
            else:
                basis = self.solved(x, s).basis
                if isinstance(s, SpinTensors):          # of the errors that the printed numbers have
                    n = s.printed()
                    taken = np.column_stack([basis, orthonormal[part]])
                    out[part] = (1 - np.sum(n**2, axis=1)
                                 + np.sum((n @ (n.T @ taken)) ** 2, axis=1))
                else:
                    out[part] += np.sum(basis ** 2, axis=1)
        return out

    def _spare_rows(self, x, match):
        """(set, its residuals, spare points) of every set: points minus what the parameters have
        taken of it, without the rounding error of that sum: it is compared with whole numbers."""
        r = self.residual(x, match)
        # near the limit of a slow fit a jacobian would take seconds: the parameters are counted,
        # which for many points is the same sum to a hundredth of the points
        if self.late() and self.typical() > _LAST and len(r) > 100 * len(x):
            h = np.full(len(r), len(x) / len(r))
        else:
            h = self.leverage(x, match)
        for (s, n, _), part in zip(self.rows_of(), self.slices().values()):
            yield s, r[part][:n], round(float(n - h[part][:n].sum()), 9)

    def _tau(self, s, residual) -> float:
        """Correlation of neighbouring residuals of a set; 1 for data without an axis."""
        if s.name in self.level_problems:
            return 1.0
        return _claims.correlation_time(s.curves(), residual)

    def estimate(self, x, match) -> dict:
        """{set: sigma} from the residuals at x, for the sets without a given sigma:
        sigma^2 = tau sum d^2 / (spare points)."""
        if all(s.known for s in self.data):
            return {}
        scales = {}
        for s, residual, spare in self._spare_rows(x, match):
            if s.known:
                continue
            if spare < _SPARE:
                asked = Question(
                    f"sigma of '{s.name}' cannot be estimated: {len(residual)} points, and only "
                    f"{spare:.1f} are left to show the scatter after the parameters have taken the "
                    "rest. Give the error of the data (sigma = ... on the data line, or a column "
                    "of errors)", offer("sigma", {None: "the error of the data of this set, in "
                                                   "their units"}))
                asked.dataset = s.name
                raise asked
            square = float(residual @ residual) * self._tau(s, residual)
            scatter = self.scales[s.name] * math.sqrt(square / spare)
            data = np.abs(s.to_data(s.y))
            floor = 1e-6 * float(np.sqrt(np.mean(data**2)) or 1.0)
            scales[s.name] = max(scatter, floor)
        return scales

    def row_factors(self, misfit: dict) -> np.ndarray:
        """The misfit factor of each row of the residual; 1 for priors."""
        out = np.ones(len(self.units))
        for (s, n, _), part in zip(self.rows_of(), self.slices().values()):
            out[part.start:part.start + n] = misfit.get(s.name, 1.0)
        return out

    # ------------------------------------------------------------ does the model describe them
    def misfit(self, x, match) -> dict[str, float]:
        """{set: factor} of the sets that the model misses by more than their errors (see
        :mod:`._claims`). An estimated sigma contains tau already: its set is named where tau
        alone is more than noise gives, with the factor that is left, about 1."""
        out = {}
        for s, residual, spare in self._spare_rows(x, match):
            # exact data have correlated residuals too: an estimated sigma must reach 1e-4 of the
            # spread of the data
            if spare < 1 or not (s.known or self.scales[s.name] > 1e-4 * np.std(s.to_data(s.y))):
                continue
            tau = self._tau(s, residual)
            factor = float(residual @ residual) / spare * tau
            if (factor if s.known else tau) > 1 + _claims.SIGNIFICANT * math.sqrt(3 / spare):
                out[s.name] = max(factor, 1.0)
        return out

    def explained(self, x, match) -> dict[str, float]:
        """{set: part} for the sets that miss their noise: of the sum of squares that a fit
        without the crystal field leaves above the noise, the part that the crystal field removes.
        The noise is the given sigma; for an estimated one it is the scatter from point to point
        (for data without an axis, the sigma that a search starts from). Of a neutron spectrum with
        a fitted elastic line only the points outside that line count."""
        out = {}
        for s, residual, spare in self._spare_rows(x, match):
            if spare < 1:
                continue
            noise = 1.0
            if not s.known:
                point = _point_noise(s) if s.curves() else s.noise()
                noise = min((point / self.scales[s.name]) ** 2, 1.0)
            if getattr(s, "elastic", "") == "fit":      # its elastic line says nothing about the field
                beyond = s.beyond_elastic(self.own_values(x))
                residual, spare = residual[beyond], spare * beyond.mean()
                if spare < 1:
                    continue
            chi2 = float(residual @ residual)
            if chi2 <= spare * noise * (1 + _claims.SIGNIFICANT * math.sqrt(2 / spare)):
                continue
            bare = self.bare_chi2(x, s)
            if isinstance(s, (GValues, SpinTensors)) or bare <= _claims.STRUCTURE * spare * noise:
                continue                        # nothing there that a crystal field explains
            out[s.name] = 1 - (chi2 - spare * noise) / (bare - spare * noise)
        return out

    def bare_chi2(self, x, s: DataSet) -> float:
        """chi2 of the best fit of a set without the crystal field: a constant and its own
        backgrounds, elastic line, chi0 or lattice terms; for levels, one energy per multiplet."""
        if s.name in self.level_problems:
            given = None if s.known else self.scales[s.name] * s.unit_factor
            out = 0.0
            for multiplet in {v.multiplet for v in s.levels}:
                group = [v for v in s.levels if v.multiplet == multiplet]
                energy = np.array([v.energy for v in group])
                weight = np.array([v.sigma or given or s.sigma * s.unit_factor
                                   for v in group]) ** -2.0
                out += float(weight @ (energy - weight @ energy / weight.sum()) ** 2)
            return out
        solved = self.solved(x, s)
        curve, sigma = solved.curve, solved.sigma
        own = [i for i, t in enumerate(curve.terms) if t != "scale" and not t.startswith("line ")]
        columns = np.column_stack([curve.columns[:, own], np.ones(len(s))]) / sigma[:, None]
        target = s.y / sigma
        if getattr(s, "elastic", "") == "fit":
            beyond = s.beyond_elastic(self.own_values(x))
            columns, target = columns[beyond], target[beyond]
        c, _ = _bounded_lstsq(columns, target, np.r_[curve.lower[own], -np.inf])
        return float(np.sum((columns @ c - target) ** 2))

    def only_of(self, s: DataSet) -> set[str]:
        """The own parameters of a set that it shares with no other."""
        return set(s.parameters).difference(*(t.parameters for t in self.data if t is not s))

    def linear_count(self, x) -> int:
        """Linear terms and shifts that reduce the degrees of freedom, with the rows ``idle``. The
        turns of a tensor reduce them by what they absorb of the errors of its printed numbers, which
        need not be a whole number: the sum is rounded."""
        out = 0
        for s in self.data:
            if s.name in self.level_problems:
                lp = self.level_problems[s.name]
                out += lp.n_offsets - lp.idle
            else:
                a = self.solved(x, s).design
                norm = np.linalg.norm(a, axis=0)
                basis = _orthonormal(a[:, norm > 1e-8 * norm.max(initial=0.0)]
                                     / norm[norm > 1e-8 * norm.max(initial=0.0)])
                if isinstance(s, SpinTensors):
                    n = s.printed()
                    out += len(s) - n.shape[1] + float(np.sum((n.T @ basis) ** 2))
                else:
                    out += basis.shape[1]
        return round(out)

    # ------------------------------------------------------------ other data
    def _replaced(self, sets) -> _DataProblem:
        new = self._copy()
        new.data = sets
        return new

    def _with_values(self, s: DataSet, y: np.ndarray, priors: dict) -> DataSet:
        new = copy.copy(s)
        new.y, new.priors = y, priors
        return new

    def shifted(self, delta):
        sets, levels = [], {}
        for s, part in zip(self.data, self.slices().values()):
            d = delta[part]
            if s.name in self.level_problems:
                lp = self.level_problems[s.name]
                full = np.zeros(len(lp.units))
                full[self._level_rows(s.name)] = d
                levels[s.name] = lp.shifted(full)
                sets.append(s)
            else:
                y = s.y - d[:len(s)] * self.sigma_of(s)
                priors = {t: (v - e * w, w)
                          for (t, (v, w)), e in zip(s.priors.items(), d[len(s):])}
                sets.append(self._with_values(s, y, priors))
        new = self._replaced(sets)
        new.level_problems.update(levels)
        return new

    def simulated(self, x, match, noise) -> _DataProblem:
        """The problem with data = calculated values at x + noise (in units of sigma)."""
        sets, levels, level = [], {}, 0
        for s, part in zip(self.data, self.slices().values()):
            e = noise[part]
            if s.name in self.level_problems:
                lp, h = self._level_problem(s.name, x)
                delta = -lp.residual(h, match[level])
                delta[self._level_rows(s.name)] -= e
                levels[s.name] = lp.shifted(delta)
                level += 1
                sets.append(s)
            else:
                solved = self.solved(x, s)
                curve, c = solved.curve, solved.coefficients
                if isinstance(s, SpinTensors):                  # one error for each printed number
                    e = s.printed() @ e[s.first()]
                y = curve.offset + curve.columns @ c + e[:len(s)] * solved.sigma
                priors = {t: (float(c[curve.terms.index(t)] + noise_t * w), w)
                          for (t, (_, w)), noise_t in zip(s.priors.items(), e[len(s):])}
                sets.append(self._with_values(s, y, priors))
        new = self._replaced(sets)
        new.level_problems.update(levels)
        return new

    def _locate(self, i: int) -> tuple[int, DataSet, int]:
        for k, (s, part) in enumerate(zip(self.data, self.slices().values())):
            if part.start <= i < part.stop:
                return k, s, i - part.start
        raise IndexError(i)

    def without(self, i):
        k, s, j = self._locate(i)
        sets = list(self.data)
        if s.name in self.level_problems:
            new = self._replaced(sets)
            new.level_problems[s.name] = self.level_problems[s.name].without(
                int(self._level_rows(s.name)[j]))
            return new
        if j < len(s):
            sets[k] = s.subset(np.arange(len(s)) != j)
        else:
            gone = list(s.priors)[j - len(s)]
            sets[k] = self._with_values(s, s.y, {t: v for t, v in s.priors.items() if t != gone})
        return self._replaced(sets)

    def prediction_error(self, i, x, match=None):
        _, s, j = self._locate(i)
        if s.name in self.level_problems:
            level = list(self.level_problems).index(s.name)
            lp, h = self._level_problem(s.name, x)
            match = self.match(x) if match is None else match
            return lp.prediction_error(int(self._level_rows(s.name)[j]), h, match[level])
        return float(self._solve(x, s, without=j).residual[j])

    # ------------------------------------------------------------ solutions
    def _fields(self, x) -> dict[str, float]:
        """The crystal-field part of the parameters."""
        other = {*self.hamiltonian.ion.configuration.scalar_names, *self.hamiltonian._extra,
                 *self.own}
        return {n: v for n, v in self.all_params(x).items() if n not in other}

    def _same_data(self, x, y) -> bool:
        seen = self._cache.setdefault("residuals", {})
        for z in (x, y):
            if z.tobytes() not in seen:
                try:
                    seen[z.tobytes()] = self.residual(z)
                except ValueError:                          # the model has no value there
                    return False
        difference = np.abs(seen[x.tobytes()] - seen[y.tobytes()])
        return bool(np.max(difference, initial=0.0) < _SAME)

    def same(self, x, y):
        """One solution, remembered: the search compares the same pairs again and again."""
        key = tuple(sorted((x.tobytes(), y.tobytes())))
        seen = self._cache.setdefault("same", {})
        if key not in seen:
            seen[key] = self._same(x, y)
        return seen[key]

    def _parts(self, x) -> tuple[dict, dict, dict]:
        """(crystal field, other parameters, size of each rank) at x, remembered."""
        seen = self._cache.setdefault("parts", {})
        if (key := x.tobytes()) not in seen:
            a = self._fields(x)
            seen[key] = (a, {n: v for n, v in self.all_params(x).items() if n not in a},
                         {int(n[1:]): v for n, v in strength(a).items() if n[1:].isdigit()})
        return seen[key]

    def _same(self, x, y):
        """One solution: equal parameters, or fields that a rotation of the axes turns into each
        other and that give the same calculated values for every datum."""
        if super().same(x, y):
            return True
        (a, rest, size), (b, other, size_b) = self._parts(x), self._parts(y)
        if any(abs(v - other[n]) > 1e-2 * max(abs(v), abs(other[n])) + 1e-6
               for n, v in rest.items()):
            return False
        if any(abs(v - size_b.get(k, 0.0)) > 1e-2 * max(v, size_b.get(k, 0.0)) + 1e-6
               for k, v in size.items()):
            return False                        # a rotation keeps the size of every rank
        if not self._same_data(x, y):
            return False
        errors = {k: 1 + 1e-3 * v for k, v in size.items()}
        return _find_rotation(a, b, errors) is not None

    @property
    def relation(self) -> str:
        return "no turn of the axes was found that makes them copies of each other"

    def equivalents(self, x):
        cf = {n: v for n, v in self._fields(x).items() if v}
        if not cf or set(self.vary) & set(self.hamiltonian._extra):
            return []
        out = []
        for turned, _ in equivalent_solutions(cf, self.hamiltonian.group)[1:]:
            y = np.array(x, float)
            for j, name in enumerate(self.ham_names):
                if name in turned or name in cf:
                    y[j] = turned.get(name, 0.0)
            new = self._fields(y)
            if all(abs(new.get(n, 0.0) - turned.get(n, 0.0)) < 1e-6 * (1 + abs(turned.get(n, 0.0)))
                   for n in {*new, *turned}) and self._same_data(x, y):
                out.append(self.all_params(y))
        size = max(map(abs, cf.values()))
        for y in _flipped(self, x):
            new = self.all_params(y)
            if all(any(abs(new[n] - other[n]) > 1e-3 * size for n in cf)
                   for other in (self.all_params(x), *out)):
                out.append(new)
        return out

    # ------------------------------------------------------------ reporting
    def spread(self, r, dof):
        return np.nan, np.nan

    def sets(self, r):
        idle = np.array(self.idle_rows, int)
        return {s.name: (float(r[p] @ r[p]),
                         p.stop - p.start - int(np.sum((idle >= p.start) & (idle < p.stop))))
                for s, p in zip(self.data, self.slices().values())}

    def advice(self, x, directions, match=None):
        named = ", ".join(n for n, used in zip(self.names, np.any(directions != 0, axis=0)) if used)
        return ("Data of another kind can settle this (levels with irreps, g values, single-crystal "
                "data along other directions, spectra at other temperatures). Powder data and level "
                "energies do not fix the x and y axes; there, setting one imaginary parameter to "
                f"zero is only a choice of axes. Fixing or tying one of {named} otherwise only "
                "chooses one of the equally good fits.")

    def contradiction(self, x, match) -> str:
        out = []
        for i, name in enumerate(self.level_problems):
            lp, h = self._level_problem(name, x)
            out.append(lp.contradiction(h, match[i]))
        return " ".join(t for t in out if t)

    def rows(self, x, match=None):
        match = self.match(x) if match is None else match
        out, level = [], 0
        for s in self.data:
            if s.name in self.level_problems:
                lp, h = self._level_problem(s.name, x)
                out += [row | {"label": f"{s.name}: {row['label']}"}
                        for row in lp.rows(h, match[level])]
                level += 1
                continue
            calculated, observed = self.calculated(x, s), s.to_data(s.y)
            if s.axis is None:
                out += [{"label": f"{s.name}[{i}]", "observed": float(o), "calculated": float(c),
                         "difference": float(c - o), "irrep": None}
                        for i, (o, c) in enumerate(zip(observed, calculated))]
            else:
                out.append({"label": f"{s.name}: rms of {len(s)}", "observed": None,
                            "calculated": None, "irrep": None,
                            "difference": float(np.sqrt(np.mean((calculated - observed) ** 2)))})
        return out

    def calculated(self, x, s: DataSet) -> np.ndarray:
        """The calculated values of a set, in the units of the data."""
        solved = self.solved(x, s)
        return s.to_data(solved.curve.offset + solved.curve.columns @ solved.coefficients)

    def warnings(self, x, match=None):
        match = self.match(x) if match is None else match
        r = self.residual(x, match)
        out, level = [], 0
        for (s, n, _), (name, part) in zip(self.rows_of(), self.slices().items()):
            residual = r[part][:n]
            if s.name in self.level_problems:
                lp, h = self._level_problem(s.name, x)
                out += [f"{name}: {t}" for t in lp.warnings(h, match[level])]
                level += 1
            else:
                out += _overlaps(s, self.solved(x, s))
            total = float(residual @ residual)
            if isinstance(s, SpinTensors):
                n = s.printed().shape[1]
            if s.known and len(self.data) > 1 and n >= 5 and total > 2 * n:
                out.append(f"{name}: chi2 = {total:.3g} for {n} points; its sigma is too small or "
                           "the model misses something.")
        return out


def _overlaps(s: DataSet, solved: _Solved) -> list[str]:
    """A sentence if linear terms of a set cannot be told apart, e.g. two lines at one energy."""
    if s.kind == "spin-tensors":         # its terms are what no data can show
        return []
    a = solved.design
    norm = np.linalg.norm(a, axis=0)
    present = np.flatnonzero(norm > 1e-6 * norm.max(initial=0.0))
    if len(present) < 2:
        return []
    unit = a[:, present] / norm[present]
    close = np.triu(np.abs(unit.T @ unit), 1) > 0.99
    used = solved.coefficients[present] != 0
    pairs = [(present[i], present[j]) for i, j in np.argwhere(close) if used[i] or used[j]]
    if not pairs:
        return []
    terms, lines = solved.curve.terms, solved.curve.lines

    def label(i):
        at = f" at {lines[i][0]:.6g}" if i < len(lines) and terms[i].startswith("line") else ""
        return terms[i] + at

    i, j = pairs[0]
    return [f"{s.name}: {len(pairs)} pair(s) of linear terms overlap, e.g. {label(i)} and "
            f"{label(j)}: only their sum is determined."]


# ------------------------------------------------------------------------------ the result

@dataclass(eq=False)
class DataResult(FitResult):
    """A :class:`~starkfield.fit.result.FitResult` of a :class:`DataFit`, with more:

    state : what the result claims, "failed", "unfinished", "open", "several", "local" or "single"
    (see :mod:`._claims`): no acceptable fit, a minimum that the time limit left untested,
    parameters left open, another solution fits as well, others not looked for, one solution
    found. "failed" and "unfinished" have no error bar anywhere. state_text :
    the same in words. misfit : {set:
    factor} of the sets that the model misses by more than their errors; then ``errors`` and
    ``covariance`` are scaled for that, and ``unscaled_errors`` are those of the sigmas alone.
    sigma_doubted : bulk sets given without errors for which the data do not support the one size that
    was assumed: it is far above the scatter from point to point, or other errors give other values (:func:`starkfield.check.claims`).
    ``determined`` : state "single", no misfit, nothing held at an estimate and no such set.
    explained : {set: part} for the sets that miss
    their noise, the part of what a fit without the crystal field leaves over that the crystal
    field removes. solutions : the distinct solutions close to the best, this one first, each
    {"params", "chi2", "x", "levels", "g", "distance", "z", "misses"} (the last three: chi2 above the
    best one divided by the misfit factors, the same in units of its scatter, and the sets that it
    misses and the best one describes);
    :meth:`solution` gives the full result of one.
    next_solution : with a misfit, the closest other minimum that does not count, or None.
    information : {parameter: {"all": error, "<set>": error without that set}}; inf where there is
    no error bar ("all" is inf exactly where ``errors`` is nan, and then so are the others).
    sigmas : {set: (sigma in the units of its data, True if estimated)}; 1.0 and False where sigma
    was given. linear : {set: {term: (value, error)}} in internal units (spectra: cm^-1 or meV;
    susceptibility: emu/mol). weak : parameters without error bar because their linear error
    exceeds half of their range. notes : what was assumed; warnings : what needs attention.
    advice : what looks wrong in the input (:func:`starkfield.check.advice`), suggestions only.
    edge : the search stopped where a level comes too close to that of hyperfine data for second
    order, and chi2 falls beyond: what to do, else "".
    stopped : the time limit alone ended the fit before a minimum: its point says nothing about the
    model, and the fit has to be finished first.
    """

    advice: list = None
    stopped: bool = False
    edge: str = ""
    check_seconds: float | None = None    # limit of the check of the angle of x, after max_seconds
    information: dict = None
    sigmas: dict = None
    linear: dict = None
    weak: list = None
    notes: list = None
    state: str = ""
    state_text: str = ""
    solutions: list = None
    next_solution: dict = None
    misfit: dict = None
    explained: dict = None
    unscaled_covariance: np.ndarray = field(default=None, repr=False)
    context: tuple = field(default=None, repr=False)
    estimates: list = None               # held at point-charge values of the problem, not fitted
    local_because: str = ""              # state "local": a key of _claims._LOCAL, or "doubt"
    sigma_doubted: list = None           # sets whose assumed sigma is in doubt

    @property
    def determined(self) -> bool:
        return (_claims.determined(self.state, self.misfit) and not self.estimates
                and not self.sigma_doubted)

    @property
    def aic(self) -> float:
        """nan if a sigma is estimated: chi2 then follows from the number of points."""
        return super().aic if all(s.known for s in self.problem.data) else math.nan

    @property
    def bic(self) -> float:
        """nan if a sigma is estimated, see ``aic``."""
        return super().bic if all(s.known for s in self.problem.data) else math.nan

    @property
    def unscaled_errors(self) -> dict[str, float]:
        """Errors from the sigmas alone, as if the model missed nothing; nan where ``errors``
        are."""
        return {n: float(e) if np.isfinite(whole) else math.nan for n, e, whole in zip(
            self.free, np.sqrt(np.diag(self.unscaled_covariance)), self.errors.values())}

    @property
    def scaled_errors(self) -> dict[str, float]:
        """``unscaled_errors`` times sqrt(chi2/dof), for sigmas that are known only up to a
        common factor."""
        if not self.misfit:
            return super().scaled_errors
        factor = math.sqrt(self.chi2 / self.dof) if self.dof > 0 else math.nan
        return {n: e * factor for n, e in self.unscaled_errors.items()}

    def _second_column(self):
        if not self.misfit:
            return super()._second_column()
        return ("unscaled", self.unscaled_errors, "(error: scaled for the misfit of "
                f"{', '.join(self.misfit)}; unscaled: from the sigmas alone)")

    def _parameters(self) -> str:
        return self.state_text or self._open_text()

    def _open_text(self) -> str:
        """The sentence about the parameters as far as this one solution goes."""
        if self.weak and self.dof >= 0 and not self.identifiability.undetermined:
            return (f"not determined: {', '.join(self.weak)}; the linear error is larger than half "
                    "of the allowed range, so no error bar is given. The other errors are those "
                    "of the linearised fit.")
        return super()._parameters()

    def solution(self, i: int) -> DataResult:
        """The full result of ``solutions[i]``, with the errors around it (0: this result). Its
        ``distance`` and ``z`` stay those from the best solution."""
        found, searched, rivals, best = self.context
        i = range(len(rivals))[i]
        order = [rivals[i], *rivals[:i], *rivals[i + 1:]]
        out = _result(self.problem._copy(), replace(found, best=rivals[i]), searched, order, best)
        out.check_seconds = self.check_seconds
        return out

    def scheme(self):
        """The calculated level scheme."""
        return self.problem.hamiltonian.solve(self.problem.params(self.x), k=self.problem.k)

    def curves(self) -> dict[str, dict]:
        """For every set but levels: axis (or None), observed, calculated, sigma (all in the units
        of the data; an energy axis in cm^-1 for optical and meV for neutron spectra), terms
        {name: value} and, for spectra, lines [(energy, initial level, final level)]."""
        p, out = self.problem, {}
        for s in p.data:
            if s.name in p.level_problems:
                continue
            solved = p.solved(self.x, s)
            out[s.name] = {
                "axis": s.axis, "observed": s.to_data(s.y), "calculated": p.calculated(self.x, s),
                "sigma": p.sigma_of(s) / s.factor,
                "terms": dict(zip(solved.curve.terms, map(float, solved.coefficients))),
                "lines": solved.curve.lines}
        return out

    def curve(self, name: str, axis, series: int = 0) -> np.ndarray:
        """The calculated values of the set ``name`` on any abscissa, with the widths, scale,
        backgrounds and line strengths as fitted: for drawing a smooth curve.

        axis : in the unit of ``curves()[name]["axis"]`` (energy in cm^-1 for optical and meV for
        neutron spectra, B in T, T in K); for M(T) at one field, temperatures. series : which of
        several curves of the set (the temperatures of M(B)), in ascending order. The values are
        in the units of the data.
        """
        p = self.problem
        s = next((s for s in p.data if s.name == name), None)
        if s is None:
            raise ValueError(f"no data set {name!r}; there are {', '.join(d.name for d in p.data)}")
        if s.axis is None or name in p.level_problems:
            raise ValueError(f"'{name}' is not a curve against an abscissa")
        grid = np.asarray(axis, float)
        if grid.ndim != 1 or not len(grid) or not np.isfinite(grid).all():
            raise ValueError("axis must be a list of numbers")
        if series not in s.series:
            raise ValueError(f"'{name}' has no curve number {series}")
        if getattr(s, "Ei", None) is not None and not grid.max() < s.Ei:
            raise ValueError(f"{name}: energy transfers must be below Ei")
        solved = p.solved(self.x, s)
        strength = dict(zip(solved.curve.terms, solved.coefficients))
        # the data first, then the grid: the lines near the data keep their strengths
        rows = np.flatnonzero(s.series == series)
        along = "axis"
        if s.kind == "magnetization" and np.ptp(s.B) == 0 and np.ptp(s.T) > 0:
            along, rows = "T", np.arange(len(s))        # each temperature is a series of its own
        abscissa = getattr(s, along)
        new = copy.copy(s)
        for attribute in s._per_datum:
            value = getattr(s, attribute)
            if attribute == along or np.array_equal(value, abscissa):
                extra = grid
            else:
                extra = np.repeat(value[rows[:1]], len(grid), axis=0)
            setattr(new, attribute, np.concatenate([value, extra]))
        calculated = new.curve(p.model(self.x), p.own_values(self.x))
        c = np.array([strength.get(t, 0.0) for t in calculated.terms])
        values = calculated.offset + calculated.columns @ c
        if "slope" in strength:             # the slope is about the middle of the data
            old, x = (getattr(one, "x", one.axis) for one in (s, new))      # EPR: the field
            values = values + strength["slope"] * (x.max() + x.min() - old.max() - old.min()) / 2
        return new.to_data(values)[len(s):]

    def summary(self) -> str:
        text = super().summary()
        if self.state in (*_claims.NO_ERRORS, "several"):   # this comes first
            head = f"Parameters: {self.state_text}"
            text = "\n".join([head, *_claims.solution_lines(self), "",
                              text.replace(head + "\n", "")])
        lines = [*(["Check the input (suggestions; nothing was changed):",
                   *(f"  - {t}" for t in self.advice), ""] if self.advice else []), text]
        for name, (sigma, estimated) in self.sigmas.items():
            if estimated:
                lines.append(f"{name}: sigma = {sigma:.4g} (units of the data), estimated from "
                             "its residuals; its chi2 tests nothing.")
        for name, terms in self.linear.items():
            shown = [f"{t} = {v:.5g}" + (f" +- {e:.2g}" if np.isfinite(e) else "")
                     for t, (v, e) in terms.items()]
            if len(shown) > 8:
                shown = [*shown[:8], f"... ({len(terms)} terms, see .linear)"]
            lines.append(f"{name}: " + ", ".join(shown))
        if self.information:
            lines.append("error of each parameter without one data set:")
        for name, errors in self.information.items():
            lines.append(f"  {name:<16s} " + ", ".join(
                f"{'all data' if k == 'all' else 'without ' + k}: "
                f"{_shown(e) if np.isfinite(e) else 'not determined'}"
                for k, e in errors.items()))
        lines += [f"Note: {t}" for t in self.notes]
        return "\n".join(lines)

    def to_latex(self) -> str:
        """LaTeX tabular of the parameters; one column per solution if several fit."""
        if self.state == "several":
            return _claims.latex(self)
        text = super().to_latex()
        note = None
        if self.state == "failed":
            note = "No acceptable fit was found: no errors are given."
        elif self.state == "unfinished":
            note = "The time limit left no time for the errors: none are given."
        elif self.state == "local" and not self.misfit:
            note = "The errors hold around this solution; others were not looked for."
        elif self.misfit:
            names = ", ".join(n.replace("_", r"\_") for n in self.misfit)
            note = f"Errors scaled: the model misses {names} by more than their errors."
            if self.state == "local":
                note += " Other solutions were not looked for."
        if note:
            text = text.replace("\\hline\n",
                                f"\\hline\n\\multicolumn{{3}}{{l}}{{{note}}} \\\\\n", 1)
        return text

    def to_dict(self) -> dict:
        return super().to_dict() | _plain({
            "state": self.state, "state_text": self.state_text, "stopped": self.stopped,
            "solutions": self.solutions,
            "next_solution": self.next_solution,
            "advice": self.advice, "notes": self.notes, "information": self.information,
            "linear": self.linear,
            "weak": self.weak, "misfit": self.misfit, "explained": self.explained,
            "unscaled_errors": self.unscaled_errors,
            "sigmas": {n: {"sigma": s, "estimated": e} for n, (s, e) in self.sigmas.items()},
            "band": _band_data(self)} | ({"estimates": self.estimates} if self.estimates else {})
            | ({"local_because": self.local_because} if self.local_because else {})
            | ({"sigma_doubted": self.sigma_doubted} if self.sigma_doubted else {}))


# ------------------------------------------------------------------- what a prediction needs

def _open_turns(group: PointGroup | None) -> tuple[np.ndarray | None, int] | None:
    """The rotations of the axes that the point group leaves open: None if a two-fold axis or a
    vertical mirror fixes x, else (axis, order), the turns by 2 pi / order about ``axis`` being
    operations of the site; axis None: no axis is fixed at all (C1, Ci, no group)."""
    if group is None or group.name in ("C1", "Ci"):
        return None, 1
    if group.name in ("C2", "Cs", "C2h"):
        return np.eye(3)[1 if group.setting == "y" else 2], 2
    order = {"C3": 3, "C3i": 3, "C4": 4, "S4": 4, "C4h": 4, "C6": 6, "C3h": 6, "C6h": 6}
    return (np.eye(3)[2], order[group.name]) if group.name in order else None


def _turned(problem: _DataProblem, x: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """x with the crystal field turned (or mirrored) by ``rotation``, as far as the free
    parameters can follow."""
    h = problem.hamiltonian
    scalars = set(h.ion.configuration.scalar_names) | set(h._extra)
    values = problem.params(x)
    crystal = {m: v for m, v in values.items() if m not in scalars and v}
    values |= dict.fromkeys(crystal, 0.0) | rotate(crystal, rotation)    # zeros are left out
    target = np.array([values.get(m, 0.0) for m in problem.vary]) - problem.base
    n = len(problem.ham_names)
    return np.r_[np.linalg.lstsq(problem.matrix, target, rcond=None)[0], x[n:]]


def _turnable(problem: _DataProblem, one_axis: bool) -> set[str]:
    """Names of the sets that a turn of the axes can change: not powder averages and, for a turn
    about one axis, not spectra in isotropic light, nor in pi light where the axis is three-fold
    or higher. (A turn about a two-fold axis moves the magnetic field of pi light, or its
    electric field where that axis is y.)"""
    powder = {s.name for s in _powder_sets(problem)}
    powder |= {s.name for s in problem.data
               if isinstance(s, (NeutronSpectrum, EPRSpectrum)) and s.direction is None}
    free = _open_turns(problem.hamiltonian.group)
    blind = ("isotropic",) if free and free[1] == 2 else ("isotropic", "pi")
    return {s.name for s in problem.data if s.name not in powder
            and not (one_axis and isinstance(s, OpticalSpectrum) and s.geometry[0] in blind)}


def _flip(axis: np.ndarray) -> np.ndarray:
    """Half a turn about an axis perpendicular to ``axis``."""
    normal = np.roll(axis, 1)
    return 2 * np.outer(normal, normal) - np.eye(3)


def _flipped(problem: _DataProblem, x: np.ndarray) -> list[np.ndarray]:
    """Where the point group leaves one axis open: x with the crystal field turned upside down
    and then about that axis, at every angle where all calculated values stay the same (to
    ``_SAME`` sigma). Such a field has the same levels, but other signs of its parameters, and it
    can match data along two directions as well as x does, at an angle that is no simple fraction
    of a turn. Empty where the free parameters cannot follow or no set depends on the angle."""
    free = _open_turns(problem.hamiltonian.group)
    if (free is None or free[0] is None or any(problem.constant.get(n)
                                               for n in problem.hamiltonian._extra)
            or not _turnable(problem, True) - set(problem.level_problems)):
        return []
    axis, order = free
    match, field = problem.match(x), {n: v for n, v in problem._fields(x).items() if v}
    wanted, size = problem.residual(x, match), max(map(abs, field.values()))

    def turned(degrees):
        return _turned(problem, x, rotation_matrix(axis, math.radians(degrees)) @ _flip(axis))

    def away(degrees):
        return float(np.sum((problem.residual(turned(degrees), match) - wanted) ** 2))

    out = []
    try:
        image, unit = turned(0.0), np.ones(len(wanted))
        for low in _scan(problem, image, axis, True, match, unit,
                         np.arange(0.0, 360 / order, 0.5), wanted):
            best = minimize_scalar(away, bounds=(low - 0.5, low + 0.5), method="bounded",
                                   options={"xatol": 1e-6}).x
            y = turned(best)
            exact = rotate(field, rotation_matrix(axis, math.radians(best)) @ _flip(axis))
            got = problem._fields(y)
            if (all(abs(got.get(n, 0.0) - exact.get(n, 0.0)) < 1e-6 * size
                    for n in {*got, *exact}) and problem._same_data(x, y)):
                out.append(y)
    except ValueError:                                      # the model has no value there
        log.debug("search for a flipped field failed", exc_info=True)
    return out


def _scan(problem: _DataProblem, x: np.ndarray, about: np.ndarray, one_axis: bool, match,
          factors: np.ndarray, angles: np.ndarray, wanted: np.ndarray | None = None) -> np.ndarray:
    """The ``angles`` (degrees, a full period) at which chi2 has a local minimum when the crystal
    field of x is turned about ``about`` and nothing is fitted; with ``wanted`` (residuals), the
    distance from those instead. Only the sets that a turn can change are calculated: the others
    add a constant."""
    names = _turnable(problem, one_axis) | set(problem.level_problems)
    part = problem._replaced([s for s in problem.data if s.name in names])
    keep = np.concatenate([np.full(n + p, s.name in names) for s, n, p in problem.rows_of()])
    chi2 = []
    for degrees in angles:
        r = part.residual(_turned(problem, x, rotation_matrix(about, math.radians(degrees))), match)
        r = r if wanted is None else r - wanted[keep]
        chi2.append(float(np.sum((r / factors[keep]) ** 2)))
    chi2 = np.round(chi2, 6)                                     # rounding noise makes no minima
    return angles[np.flatnonzero((chi2 <= np.roll(chi2, 1)) & (chi2 < np.roll(chi2, -1)))]


_PROFILE_SECONDS = 120.0      # for the refits at turned angles; a check not finished does not pass
_LEAST_CHECK = 5.0            # what that check gets when max_seconds has less than this left
# A fit at a turned angle that ends this far below the solutions found has found a better one: a
# tenth of the step of one standard error, far above what the optimiser and the powder grid leave.
_BETTER = 0.1


def _x_profile(result: DataResult, solutions: list, points: list, spreads: list | None,
               parts: list | None = None) -> str:
    """The covariance says that x is fixed. It is linear, and too small near an extremum of the
    data against the angle, so two checks follow, in chi2 in the units of the covariance (misfit
    factors and chi2/dof scale). "" if both pass, else what was found.

    1. The crystal field of each solution is turned by +-10 degrees, the angle is held (the
       parameters that gave the angle stay orthogonal to the direction in which a turn moves
       them) and all other free parameters are fitted again: chi2 must rise by more than 1. If
       the angle was read off one rank and it does not, the same is tried with the angle held by
       the whole field, where that gives it to better than 10 degrees too (another rank can
       absorb the turn that the first was held against), within the same time limit; if both
       fail, what the first one found is told.
    2. No second minimum: the whole period is scanned in steps of 0.5 degrees with the turned
       field alone, and a free fit starts from every local minimum of the scan and every 10
       degrees. One that ends no worse than 1 above the solution and is not a listed solution
       means x is not fixed. (M along one direction takes its value at a second angle too, in a
       minimum a few degrees wide.)

    A fit of either kind that ends more than ``_BETTER`` below every listed solution says that
    the search missed a better one. That is judged in the chi2 that the fits minimise: with the
    misfit factors a solution is not the minimum, and a fit can end below it for that alone.

    For C1 and no group the three turns are about the principal axes of the covariance of the
    angles, and a second minimum is missed if it takes a turn about several of them at once, if it
    shows only once the other parameters have changed, or if it is narrower than the step.
    points : (x, match, misfit) of each solution. parts : of each solution (the parameters that
    the angle can be read off, the covariance of the angles that goes with them), best first;
    without it all parameters, with the covariances in spreads."""
    problem, h = result.problem, result.problem.hamiltonian
    axis, order = _open_turns(h.group)
    n = len(problem.ham_names)
    work = problem._copy()
    work.tolerances = ((1e-12, 200, 6), problem.tolerances[1])     # narrow minima
    work.data = [copy.copy(s) for s in problem.data]     # their grids stay as they are
    for s in work.data:
        s.notes = list(s.notes)
    known = [(x[:n], one["covariance"]) for (x, _, _), one in zip(points, solutions)]
    known += [(np.array([other[m] for m in problem.ham_names]), one["covariance"])
              for one in solutions for other in one["equivalents"]]
    limit = min(_PROFILE_SECONDS, getattr(result, "check_seconds", None) or _PROFILE_SECONDS)
    work.stop_at = time.monotonic() + limit                   # holds inside every fit
    period = 360 / order
    angles = np.arange(0.0, period if axis is not None else 360.0, 0.5)

    def turned(x, about, degrees):
        return _turned(problem, x, rotation_matrix(about, math.radians(degrees)))

    def refitted(x, hold):
        """(x, match, converged) of a fit from x with hold.T @ (x - start) = 0."""
        free = np.linalg.svd(hold[None, :])[2][1:].T                 # (n, n - 1)
        own = len(x) - n
        move = np.zeros((len(x), n - 1 + own))
        move[:n, :n - 1], move[n:, n - 1:] = free, np.eye(own)
        low = np.r_[np.full(n - 1, -np.inf), problem.lo[n:]]
        high = np.r_[np.full(n - 1, np.inf), problem.hi[n:]]
        y = np.r_[np.zeros(n - 1), np.clip(x[n:], problem.lo[n:], problem.hi[n:])]
        start = np.r_[x[:n], np.zeros(own)]
        match, converged = work.match(start + move @ y), True
        for _ in range(6):                          # until the matching of levels settles
            if len(y):
                found = least_squares(lambda y: work.residual(start + move @ y, match), y,
                                      lambda y: work.jacobian(start + move @ y, match) @ move,
                                      bounds=(low, high), x_scale="jac", ftol=1e-10,
                                      xtol=1e-10, gtol=1e-10, max_nfev=2000)
                y, converged = found.x, found.status > 0
            new = work.match(start + move @ y)
            if new == match:
                break
            match = new
        return start + move @ y, match, converged

    def chi2(x, match, factors):
        return float(np.sum((work.residual(x, match) / factors) ** 2))

    def better(turn, where, fall):
        return (f"a better fit than any listed was found at a turned angle ({turn:+.3g} "
                f"degrees{where}, chi2 lower by {fall:.2g}): the search missed it, so fit again "
                "with more starts")

    where = "" if axis is not None else " about one axis"

    def held_fits(x, turns, part, factors, best, scale, lowest) -> str:
        """Check 1 with the angle held by part: what it found, "" if nothing."""
        for about, degrees in itertools.product(turns, (10, -10)):
            move = turned(x, about, degrees + 0.01) - turned(x, about, degrees - 0.01)
            if not np.any(move):
                continue                                    # a turn about this axis does nothing
            hold = np.where(part, move[:n], 0.0)
            y, matched, converged = refitted(turned(x, about, degrees), hold)
            value = chi2(y, matched, factors)
            raw = chi2(y, matched, scale)
            if raw < lowest - _BETTER:
                return better(degrees, where, lowest - raw)
            if value - best <= 1:
                return (f"with the crystal field turned by {degrees:+d} degrees{where} and the "
                        f"other parameters fitted again the data are matched as well (chi2 "
                        f"rises by {max(value - best, 0.0):.2g}, less than 1)")
            if not converged:
                return "a fit at a turned angle did not converge"
        return ""

    try:
        for i, ((x, match, misfit), one) in enumerate(zip(points, solutions)):
            factors = np.sqrt(problem.row_factors(misfit)) * one["scale"]    # of a residual
            best = chi2(x, match, factors)
            scale = one["scale"]                  # without the misfit factors: see above
            lowest = min(chi2(y, m, scale) for y, m, _ in points)
            first = ""                            # what was found with the best part
            try:
                for part, spread in parts[i] if parts else [(True, spreads[i])]:
                    turns = [axis] if axis is not None else list(np.linalg.eigh(spread)[1].T)
                    found = held_fits(x, turns, part, factors, best, scale, lowest)
                    if not found or found.startswith("a better fit"):
                        break
                    first = first or found
                else:
                    return first
            except (TimeoutError, ValueError, np.linalg.LinAlgError):
                if not first:
                    raise
                return first
            if found:
                return found
            for about in turns:
                lows = _scan(work, x, about, axis is not None, match, factors, angles)
                grid = range(20, math.ceil(period - 1e-9) - 10, 10) if axis is not None else ()
                for degrees in (*lows, *grid):
                    end = refine(work, turned(x, about, degrees))
                    value = chi2(end.x, end.match, factors)
                    raw = chi2(end.x, end.match, scale)
                    missed = raw < lowest - _BETTER
                    if not missed and (value - best > 1 or any(
                            np.all(np.abs(end.x[:n] - other)
                                   <= np.sqrt(np.abs(np.diag(c))) + 1e-3 * np.abs(other).max())
                            for other, c in known)):
                        continue
                    far = [np.linalg.norm(turned(x, about, a)[:n] - end.x[:n]) for a in angles]
                    turn = float(angles[int(np.argmin(far))])     # the turn nearest the end
                    span = 0.5 * len(angles)
                    turn -= span if turn > span / 2 else 0
                    if missed:
                        return better(turn, where, lowest - raw)
                    return (f"the data are matched as well with the crystal field turned by "
                            f"{turn:+.3g} degrees{where} (chi2 rises by "
                            f"{max(value - best, 0.0):.2g}, less than 1)")
    except TimeoutError:
        return "it took too long"
    except (ValueError, np.linalg.LinAlgError):
        log.debug("profile over the angle of x failed", exc_info=True)
        return "a fit at a turned angle failed"
    return ""


def _x_axis(result: DataResult, solutions: list, points: list) -> tuple[bool, str]:
    """Did the fit determine where x lies, where the group does not say? (fixed, why not).

    It did if the free parameters can follow a turn of the axes, the covariance gives the angle
    of every solution to better than 10 degrees (68 %), read off the whole crystal field or off
    one of its ranks, and a profile over the angle confirms it
    (:func:`_x_profile`); its error is then in the band like any
    other. Held imaginary parameters (a fixed field, values taken from a published set) keep the
    frame they are written in.
    """
    problem, h = result.problem, result.problem.hamiltonian
    free = _open_turns(h.group)
    if free is None or any(problem.constant.get(n) for n in h._extra):
        return True, ""
    axes = [free[0]] if free[0] is not None else list(np.eye(3))
    scalars = set(h.ion.configuration.scalar_names) | set(h._extra)
    x, match = result.x, result.match
    values = problem.params(x)
    crystal = {n: v for n, v in values.items() if n not in scalars and v}
    rest = {n: v for n, v in values.items() if n not in crystal}
    size = max(map(abs, crystal.values()), default=0.0)

    def turned(params, rotation):
        return rotate(params, rotation) if params else {}

    # can the free parameters follow a turn? if not, what stands in the way
    held: dict = {}
    for axis in axes:
        new = turned(crystal, rotation_matrix(axis, 0.1))
        fitted = np.array([new.get(n, 0.0) for n in problem.vary]) - problem.base
        left = fitted - problem.matrix @ np.linalg.lstsq(problem.matrix, fitted, rcond=None)[0]
        broken = [n for n, v in zip(problem.vary, left) if abs(v) > 1e-6 * size]
        broken += [n for n in {*new, *crystal} - set(problem.vary)
                   if abs(new.get(n, 0.0) - problem.constant.get(n, 0.0)) > 1e-6 * size]
        held |= dict.fromkeys(sorted(broken))
    if any(n.endswith("i") and problem.constant.get(n) for n in held):
        return True, ""

    # does anything in the data depend on the angle?
    turnable = _turnable(problem, free[0] is not None)
    rows = [part for s, part in zip(problem.data, problem.slices().values())
            if s.name in turnable]

    before = problem.residual(x, match) if rows else None

    def depends(rotation) -> bool:
        test = problem._copy()
        test.data = [copy.copy(s) for s in problem.data]     # their grids stay as they are
        for s in test.data:
            s.notes = list(s.notes)
        key = np.asarray(x, float)[:len(problem.ham_names)].tobytes()
        model = Model(h, rest | turned(crystal, rotation), problem.vary, problem.k)
        test._cache["model"] = key, model
        change = test.residual(x, match) - before
        return any(np.abs(change[part]).max(initial=0.0) > 1e-6 for part in rows)

    unknown = "the angle between x and your a axis is unknown: "
    if not (rows and any(depends(rotation_matrix(a, 0.7)) for a in axes)):
        return False, unknown + "nothing in the data depends on it"
    if held:
        imaginary = [n for n in held if n.endswith("i")]
        named = ", ".join(sorted(imaginary or held))
        how = (f"assuming x to be the axis for which {named} "
               f"{'is' if len(imaginary) == 1 else 'are'} zero" if imaginary
               else f"by holding {named}, which turn with x")
        missed = ""
        if result.misfit:
            field_of = f"{named} = 0" if imaginary else f"{named} as held"
            missed = (f". The range holds for a field with {field_of}, and the misfit of "
                      f"{', '.join(result.misfit)} may come from exactly that")
        return False, (unknown + f"the fit held it, {how}; free "
                       f"{'it' if len(held) == 1 else 'them'} to let the data decide" + missed)

    # the angle and its error: the part of the parameters that a turn moves. A turn moves every
    # rank of the field (B2q, B4q, B6q) by the same angle, so the angle is read off all of them
    # together or off one rank that feels every turn, whichever gives it best: a rank that the
    # data hardly fix does not spoil what another one says
    worst, parts = 0.0, []
    n = len(problem.ham_names)
    ranks = np.array([m[:2] for m in problem.vary[:n]])
    for one in solutions:
        p = problem.constant | dict(zip(problem.vary, problem.base + problem.matrix @ one["x"]))
        at = {m: v for m, v in p.items() if m not in scalars and v}
        steps = [[turned(at, rotation_matrix(a, t)) for t in (1e-4, -1e-4)] for a in axes]
        v = np.array([[(up.get(m, 0.0) - down.get(m, 0.0)) / 2e-4 for up, down in steps]
                      for m in problem.vary[:n]])
        moved = np.any(np.abs(v) > 1e-9 * np.abs(v).max(initial=0.0), axis=1)
        read = []                                       # (error, parameters, covariance)
        if moved.any() and np.isfinite(one["covariance"][np.ix_(moved, moved)]).all():
            turns = np.linalg.matrix_rank(v[moved])
            for part in (moved, *(moved & (ranks == k) for k in np.unique(ranks[moved]))):
                if np.linalg.matrix_rank(v[part]) < turns:
                    continue
                inverse = np.linalg.pinv(v[part])
                covariance = inverse @ one["covariance"][np.ix_(part, part)] @ inverse.T
                error = math.degrees(math.sqrt(max(np.linalg.eigvalsh(covariance).max(), 0.0)))
                read.append((error, part, covariance))
        best = min(read, key=lambda r: r[0], default=(math.inf,))
        worst = max(worst, best[0])
        # the check holds the angle with the best of them and, if that fails, with the whole field
        # (read first). Not with further ranks: in simulations one of them passed for a fit that sat
        # at a wrong angle
        whole = read[0] if read else best
        parts.append([r[1:] for r in ([best] if best is whole else [best, whole]) if r[0] < 10])
    unsure = "the angle between x and your a axis is not known: "
    if worst >= 10:
        return False, unsure + (
            f"the data give it only to +-{worst:.2g} degrees (more than 10)" if worst < 180
            else "the data do not determine it")
    found = getattr(result, "_profile", None)           # once for a result: it takes refits
    if found is None:
        found = result._profile = _x_profile(result, solutions, points, None, parts)
    if not found:
        return True, ""
    if found.startswith(("with", "the data are matched", "a better fit")):
        return False, unsure + f"the errors of the fit give it to +-{worst:.2g} degrees, but {found}"
    todo = ("fewer points in the measured curves make the check faster"
            if found == "it took too long" else "fit again with more starts")
    return False, (f"the angle between x and your a axis is treated as unknown, because the check "
                   f"of it could not be finished ({found}). This does not say that the data leave "
                   f"it open: the errors of the fit give it to +-{worst:.2g} degrees. To settle it, "
                   f"{todo}")


def _band_data(result: DataResult) -> dict:
    """What :func:`~starkfield.predict.predict` needs of a result beyond its parameters; kept in the
    result file, so that the file and the result in memory predict the same.

    params of x (the free parameters of the Hamiltonian) = constant | dict(zip(vary,
    base + matrix x)). solutions : of each solution that fits ("several": all of them) x, the
    covariance for a band (the errors of that solution, times chi2/dof if the fit warns that the
    sigmas are too small: ``scale`` is that square root), the parameters held at a bound, and the
    equivalent parameter sets.
    """
    problem = result.problem
    n = len(problem.ham_names)
    solutions, points = [], []
    for i in range(len(result.solutions) if result.state == "several" else 1):
        r = result.solution(i) if i else result
        covariance = np.array(r.covariance[:n, :n], float)
        held = [p for p in problem.ham_names if p in r.optimality.active]
        if held and r.state not in ("open", *_claims.NO_ERRORS):
            # at a bound a result has errors for fixed values only; draws need all of them
            x, match = r.x, r.match
            jacobian = first_order(problem, x, match, problem.residual(x, match),
                                   problem.jacobian(x, match))
            own = np.array([p in r.optimality.active and p not in held for p in problem.names])
            full = covariance_matrix(jacobian, r.dof, own)
            covariance = _claims.sandwich(jacobian, full, problem.row_factors(r.misfit))[:n, :n]
        warned = any(w.startswith("chi2/dof = ") for w in r.warnings)
        scale = math.sqrt(r.chi2 / r.dof) if warned else 1.0
        points.append((r.x, r.match, r.misfit))
        solutions.append({"x": r.x[:n], "covariance": covariance * scale**2, "scale": scale,
                          "held": held, "equivalents": r.equivalents})
    fixed, why = _x_axis(result, solutions, points)
    return {"names": problem.ham_names, "vary": problem.vary, "base": problem.base,
            "matrix": problem.matrix, "constant": problem.constant, "lo": problem.lo[:n],
            "hi": problem.hi[:n], "x_fixed": fixed, "x_why": why, "solutions": solutions,
            "free_centres": any(s.kind == "levels" and s.offset == "multiplet"
                                for s in problem.data)}


# ------------------------------------------------------------------------------ the public class

class DataFit:
    """Fit of a crystal-field Hamiltonian to any data sets of :mod:`.datasets`.

    Parameters
    ----------
    hamiltonian : a :class:`~starkfield.hamiltonian.Hamiltonian` (ion, point group, truncation).
        Give ``truncate`` for large bases if the data need only low states.
    data : a data set or a list of them; their names must differ.
    params : values of the parameters that are not free (free-ion set, fixed field), and start
        values of free ones: a dict, ``CrystalField``, or a sequence of these.
    free : names, or "auto": every crystal-field parameter that the group allows. Free-ion
        parameters stay at the values of ``params``.
    ties, bounds : as in :class:`~starkfield.fit.levels.LevelFit`; bounds may also be given for the
        own parameters of the sets ("neutron.fwhm"). Without level energies the default bounds of
        the crystal field are wide; with neutron spectra they follow from the range of transfers.
    k : orbital reduction factor of the moment -mu_B (k L + g_s S), in all data sets: magnetic
        data, g values, neutron and magnetic-dipole optical intensities. Fixed, not fitted.
    """

    def __init__(self, hamiltonian: Hamiltonian, data, params=None, *,
                 free: Sequence[str] | str = "auto",
                 ties: Mapping[str, Mapping[str, float]] | None = None,
                 bounds: Mapping[str, tuple[float, float]] | None = None, k: float = 1.0):
        h = self.hamiltonian = hamiltonian
        sets = [data] if isinstance(data, DataSet) else list(data)
        if not sets or not all(isinstance(s, DataSet) for s in sets):
            raise ValueError("data must be one data set or a list of them")
        sets = with_priors(sets, hamiltonian.ion)
        if len({s.name for s in sets}) < len(sets):
            raise ValueError("give each data set a name of its own (name=)")
        if not (np.isfinite(k) and k > 0):
            raise ValueError("k must be positive")
        values = h.resolve(params or {})
        ties = dict(ties or {})
        if isinstance(free, str):
            if free != "auto":
                raise ValueError("free must be a list of names or 'auto'")
            group = h.group or PointGroup("C1")
            free = [n for n in group.free_parameters(2 * h.ion.l) if n not in ties]
        names = list(free)
        constant = {n: v for n, v in values.items() if n not in names}
        tied = LevelFit._check(self, names, None, constant, ties)
        if h.ion.n in (0, 4 * h.ion.l + 2):
            raise ValueError(f"{h.ion.name} has an empty or a full shell: a crystal field does "
                             "not split it, so there is nothing to fit. Is the charge right?")
        scalars = h.ion.configuration.scalar_names
        if h.ion.basis != "multiplet" and not any(
                n in scalars and n != "E0" for n in [*constant, *names]):
            raise ValueError("give the free-ion parameters in params, e.g. free_ion('Er3+')")
        for s in sets:          # no sigma can be estimated from a curve without any change
            if s.known or s.axis is None or len(s) < 2:
                continue
            given = s.to_data(s.y)
            if np.ptp(given) <= 1e-12 * np.abs(given).max():
                raise ValueError(
                    f"'{s.name}': all {len(s)} values to be fitted are equal ({given[0]:.6g}), so "
                    "there is nothing to fit. Check which column of the file was read; if the "
                    "signal really is flat, give its measurement error (sigma).")
        self.data = sets
        self._start_values = {n: values[n] for n in names if n in values}
        problem = self.problem = _DataProblem(h, sets, names, constant, tied, float(k))
        self.names = problem.names
        self._bounds(dict(bounds or {}))
        problem.made = {"params": values, "free": names, "ties": ties,        # for check.explain
                        "bounds": dict(bounds or {}), "k": float(k)}
        try:                    # suggestions only: a fault in them must not stop a fit
            # values that the fit will change say nothing about the input
            fitted = set(names) - set(scalars)
            problem.checked = check.advice(
                h, sets, {n: v for n, v in values.items() if not fitted or n in scalars})
        except Exception as error:
            log.warning("the input could not be checked: %s", error)
            problem.checked = []

    def _bounds(self, user: dict) -> None:
        p, h = self.problem, self.hamiltonian
        if unknown := set(user) - set(p.names):
            raise ValueError(f"bounds for parameters that are not free: {sorted(unknown)}")
        observed = [lev for s in self.data if isinstance(s, Levels) for lev in s.levels]
        neutron = [np.abs(s.x).max() for s in self.data if isinstance(s, NeutronSpectrum)]
        if not observed and neutron:        # the splitting is at least about the largest transfer
            ground = h.ion.levels[0] if h.ion.basis == "multiplet" else h.ion.ground
            count = (h.group.stark_count(ground.J) if h.group
                     else int(math.ceil(ground.J + 0.5)))
            label = None if h.ion.basis == "multiplet" else ground.label
            observed = [Level(0.0, multiplet=label)] * max(count - 1, 1) + [
                Level(1.5 * max(neutron) * MEV, multiplet=label)]
        own = {n: v for s in self.data for n, v in s.parameters.items()}
        box = []
        for name in p.names:
            if name in user:
                lo, hi = user[name]
            elif name in own:
                _, lo, hi = own[name]
            else:
                value = self._start_values.get(name)
                lo, hi = _default_bounds(h, observed, name, value)
                if np.isnan(lo):
                    raise ValueError(f"no default bounds for {name}: give its bounds or a start "
                                     "value")
                if value is not None:
                    lo, hi = min(lo, value - 0.1 * abs(value)), max(hi, value + 0.1 * abs(value))
            if not lo < hi:
                short = (". The spectrum has too few points or too short a range to fit a line "
                         "width: give the width, or more points") if name in own and name.endswith(
                             "fwhm") else ""
                raise ValueError(f"bounds of {name} need lo < hi{short}")
            box.append((float(lo), float(hi)))
        p.set_bounds(*np.array(box).T)

    # ------------------------------------------------------------ fitting
    def fit(self, method: str = "multistart", start: Mapping[str, float] | None = None,
            seed: int = 0, n_starts: int = 20, callback: Callable | None = None,
            max_seconds: float | None = None, workers: int = 1, n_screen: int = 512,
            **options) -> DataResult:
        """Fit and return a :class:`DataResult`.

        method : "multistart", "lm" (from ``start`` or ``params``), "de", "basinhopping",
            "annealing", as for :meth:`~starkfield.fit.levels.LevelFit.fit`. "multistart" takes its
            starts from the solutions of the level energies where there are any; else from the
            peaks of the spectra read as levels, and from the spectra broadened first and
            sharpened in steps; else, and where the levels leave the parameters open, from the best
            of ``n_screen`` points in the bounds. ``n_starts`` sets how many of each are kept.
        start : start values by name, added to the starts; needed in full for "lm".
        seed, callback, workers : as in ``LevelFit.fit``.
        max_seconds : for "multistart". The search, the start values included, stops after 80 %
            of it, wherever it then is (a refinement stops at its lowest point). The best point
            found is then refined until max_seconds, and for at least 1 s. Then the errors are
            calculated, which takes a few seconds for a whole basis (Er3+ in the whole basis with
            magnetisation data returned 2 to 5 s after limits of 1 to 20 s). Where they take
            more than 5 s but at most half of the limit, that time is kept free of the search;
            where they would take more than 5 s and end more than a tenth of the limit past it,
            they are left out, and the result names a limit that leaves room for them. One
            evaluation of the model is never cut short: where
            one takes more than a second nothing is begun after the limit, and where one alone is
            longer than the limit a warning is logged after the first. The result says what the
            limit cut short; a point that is no minimum gets no error bars. The check of the angle about z, which
            ``to_dict()`` and ``predict`` make where the site group leaves x open, gets what is
            then left of max_seconds, at least 5 s (without max_seconds 120 s); if that is not
            enough, the angle is treated as unknown and the result says that the check was not
            finished.
        """
        begin = time.perf_counter()
        if method == "multistart":
            if options:
                raise WrongArguments(f"unknown options for 'multistart': {', '.join(options)}")
            if n_starts < 1 or n_screen < 1 or workers != int(workers) or workers < 1:
                raise WrongArguments("n_starts, n_screen and workers must be positive integers")
            if max_seconds is not None and not max_seconds > 0:
                raise WrongArguments("max_seconds must be positive")
        elif max_seconds is not None or workers != 1:
            raise WrongArguments("max_seconds and workers are for 'multistart'")
        for s in self.data:                 # grids of an earlier fit
            if hasattr(s, "floor"):
                s._grid, s.floor, s.rough = None, (0, 0), False
        problem = self.problem._copy()
        if max_seconds is not None and method == "multistart":
            end = time.time() + max_seconds
            problem.deadline = end - (1 - _SEARCH) * max_seconds
            problem.limit, problem.searching = max_seconds, True
            problem._start_clock()
        given = self._start_values | dict(start or {})
        if unknown := set(given) - set(problem.names) - set(problem.all_params(
                np.zeros(len(problem.names)))):
            raise ValueError(f"start values for unknown parameters: {', '.join(sorted(unknown))}")
        x0 = None
        if set(given) & set(problem.names):
            defaults = {n: v[0] for s in self.data for n, v in s.parameters.items()}
            x0 = np.array([given.get(n, defaults.get(n, (a + b) / 2)) for n, a, b in
                           zip(problem.names, problem.lo, problem.hi)], float)
            if out := [n for n, v, a, b in zip(problem.names, x0, problem.lo, problem.hi)
                       if not a <= v <= b]:
                raise ValueError(f"start outside the bounds: {', '.join(out)}")
        searched = "one" if method == "lm" else method
        if method == "lm":
            if missing := [n for n in problem.ham_names if n not in given]:
                raise WrongArguments(f"method='lm' needs start values for {', '.join(missing)}")
            try:                # the sigmas of the start: others could lead away from it
                problem.set_scales(problem.estimate(x0, problem.match(x0)))
            except ValueError as error:
                log.info("first sigmas not from the start: %s", error)
            found = search(problem, "lm", x0, seed, n_starts, callback, **options)
            found = self._reweight(problem, found)
        else:
            # very finely sampled spectra are searched in bins, then refined on all points
            work = _reduced_problem(problem) if method == "multistart" else problem
            if method == "multistart":
                points = self._starts(work, x0, seed, n_starts, n_screen)
                ended = callback
                if max_seconds is not None and min(int(workers), len(points)) == 1:
                    problem.times["first"].append(True)

                    def ended(*progress):
                        problem.times["first"].clear()
                        if callback is not None:
                            callback(*progress)

                found = _collect(work, points, method, ended, begin, max_seconds, int(workers))
                problem.times["first"].clear()
            else:
                found = search(work, method, x0, seed, n_starts, callback, **options)
            found = self._reweight(work, found)
            if method == "multistart":
                searched = "few"
                in_time = lambda: not work.late()  # noqa: E731
                if len(work.ham_names) and self._spare(work, found):
                    found = _rivals.rivals(work, found, _level_starts, seed, n_screen, in_time)
                    found = self._reweight(work, found)
                    searched = ("one" if n_starts == 1
                                else "none" if x0 is None else "start")
                if any(isinstance(s, Lines) for s in work.data) and in_time():
                    found = self._reweight(work, _reversed(work, found))
                if _unassigned(work.data) and self._spare(work, found) and in_time():
                    found = self._reweight(
                        work, _further(work, found, seed, n_starts, n_screen, in_time, begin=begin,
                                       max_seconds=max_seconds, workers=int(workers)))
            if work is not problem:
                found = self._reweight(problem, _on_all_points(problem, work, found))
        cut = problem.late()
        # where one evaluation is long, nothing is begun after the limit; where the errors take
        # long, their time is kept free of a refinement that has reached its minimum
        slow = problem.deadline is not None and problem.typical() > _LAST
        keep = problem._reserve() if problem.deadline is not None else 0.0
        if problem.deadline is not None:
            problem.searching = False
            problem.deadline = (end - keep if keep and found.best.stable else
                                end if slow else max(end, time.time() + _LAST))
        if not ((slow or keep) and problem.late()):
            polished = _polish(problem, found)
            # cut by the clock, a gain that says nothing does not undo a converged point
            if not (problem.late() and found.best.stable and not polished.best.stable
                    and found.best.chi2 - polished.best.chi2 <= 0.1):
                found = polished
        if cut:
            found = self._reweight_best(problem, found)
        short = problem.late()
        if cut or short and not found.best.stable:
            searched = "time"
        # errors that take seconds and would end far past the limit are not worked out; where
        # time was kept for them, they are not taken to need more than that
        cost = problem._errors_take()
        if keep:
            cost = min(cost, keep)
        advised = None                  # the limit that leaves room for them
        if (problem.deadline is not None and cost > _LEAST_CHECK
                and time.time() + cost > end + _OVER * max_seconds):
            searched = "time"
            # at that limit they are kept free of the search (at most half of it is), and the
            # time to the minimum, as measured here, ends before them
            spent, need = time.time() - (end - max_seconds), problem._needed()
            advised = math.ceil(_ROOM * max(2 * need, spent + need))
            found.notes.append(
                f"The error bars were not worked out: they take about {cost:.0f} s, more than was "
                f"left of max_seconds={max_seconds:g}. Give "
                + (f"max_seconds={advised} or more." if found.best.stable else
                   f"a larger max_seconds, at least {advised}."))
        if problem.times["kept"] and advised is None:   # else the refinement took that time
            found.notes.append(f"The search was shortened to keep {problem.times['kept'][0]:.0f} s "
                               f"of max_seconds={max_seconds:g} for the error bars.")
        if problem.typical() > (max_seconds or math.inf):
            found.notes.append(f"One evaluation of this fit takes {problem.typical():.0f} s, "
                               f"longer than max_seconds={max_seconds:g}.")
        problem.deadline = None
        if short:
            found.notes.append(f"The time limit of {max_seconds:g} s ended the fit before the best "
                               "point was refined to the end: give a larger max_seconds.")
        elif cut and not any("time limit" in note for note in found.notes):
            found.notes.append(f"The time limit of {max_seconds:g} s ended the search early.")
        out = _result(problem, found, searched, refits=not (cut or short), advised=advised)
        if max_seconds is not None:             # the check in to_dict() and predict gets the rest
            out.check_seconds = max(_LEAST_CHECK, max_seconds - (time.perf_counter() - begin))
        return out

    def _reweight_best(self, problem: _DataProblem, found: Search) -> Search:
        """:meth:`_reweight` for the best solution alone; the others, which a time limit left as
        they are, get their chi2 under its sigmas. Those cut short are dropped, and a note says
        how many of them fit as well as the best one."""
        others = found.minima[1:]
        found = self._reweight(problem, replace(found, minima=found.minima[:1]))
        others = [(replace(s, chi2=problem.chi2(s.x, s.match)), n) for s, n in others]
        minima = _distinct(problem, [*found.minima, *(o for o in others if o[0].stable)])
        best = minima[0][0]
        factors = problem.row_factors(problem.misfit(best.x, best.match))
        lost = sum(_claims.distance(problem, s, best, factors) <= _claims.WITHIN
                   and not any(problem.same(s.x, t.x) for t, _ in minima)
                   for s, _ in others if not s.stable)
        if lost:
            found.notes.append(
                f"The time limit also left {lost} other point{'s' * (lost > 1)} that "
                f"fit{'s' * (lost == 1)} as well as the best one (chi2 within "
                f"{_claims.WITHIN:g}) but {'was' if lost == 1 else 'were'} not refined to the end: "
                f"{'it is' if lost == 1 else 'they are'} not listed and may or may not be "
                f"{'a solution of its own' if lost == 1 else 'solutions of their own'}. Give a "
                "larger max_seconds.")
        return replace(found, best=best, minima=minima)

    def _spare(self, problem, found) -> bool:
        """More data than unknowns: only then can solutions be told apart."""
        return len(problem.residual(found.best.x)) > (len(problem.names)
                                                      + problem.linear_count(found.best.x))

    def _starts(self, problem, x0, seed, n_starts, n_screen) -> np.ndarray:
        """Points for the refinement on all data.

        With level energies: the best solutions of the levels alone. Spectra: the solutions of
        their peak positions taken as levels (the energies leave many parameter sets open, the
        intensities then choose), and the spectra broadened first and sharpened in steps. Without
        enough of both, the best points of a screen of the bounds.
        """
        n_h = len(problem.ham_names)
        own = list({n: v[0] for s in problem.data for n, v in s.parameters.items()}.values())
        points = [] if x0 is None else [x0]
        levels = [s for s in problem.data if s.name in problem.level_problems]
        spectra = [s for s in problem.data if isinstance(s, _Spectrum)]
        enough = False
        if levels:
            found, only = _level_starts(problem, levels, seed, n_starts, n_screen)
            points += [np.r_[x, own] for x in found]
            count = sum(n for _, n, _ in only.rows_of())
            enough = bool(found) and count - only.linear_count(found[0]) > n_h
        if spectra and not enough:
            if not levels:
                for s in spectra:
                    guesses = _peak_levels(problem, s)
                    for i, peaks in enumerate(guesses):
                        if points and problem.late():
                            break
                        keep = max(4 * n_starts // len(guesses), n_starts // 4, 1)
                        found, _ = _level_starts(problem, [peaks], seed + i, keep, n_screen,
                                                 _box(problem, peaks))
                        points += [np.r_[x, own] for x in found]
            points += self._broadened(problem, spectra, seed, n_starts, n_screen)
            points += self._free_lines(problem, x0, seed, n_starts, n_screen)
            enough = True
        if not enough:
            points += _screen(problem, seed, n_starts, n_screen)
        if not points:
            raise ValueError("no start with a finite chi2 inside the bounds")
        return np.array(points)

    def _free_lines(self, problem, x0, seed, n_starts, n_screen) -> list[np.ndarray]:
        """Starts for optical spectra with intensity parameters ``A``. With A the lines that are
        weak or forbidden leave no peak to start from, so the same spectra are first searched with
        a free strength for every line, where only the positions count. Positions say little about
        the wavefunctions: many parameter sets with the levels found that way are then tried with
        the intensities."""
        if not any(isinstance(s, OpticalSpectrum) and s.A is not None for s in problem.data):
            return []
        free = problem._replaced([_lines_free(s) for s in problem.data])
        points = self._starts(free, x0, seed, n_starts, n_screen)
        found = _coarse(free, points)
        out, patterns = found[:n_starts], []
        for x in found:
            levels = _rivals.levels_at(problem, x)
            energies = np.array([v.energy for v in levels.levels]) if levels else np.zeros(0)
            near = 0.02 * np.ptp(energies) if len(energies) else 0.0
            if not any(len(energies) == len(p) and np.all(np.abs(energies - p) <= near)
                       for p in patterns):
                patterns.append(energies)
                out += _rivals.candidates(problem, x, _level_starts, seed, n_screen)
            if len(patterns) == _PATTERNS:
                break
        return out

    def _broadened(self, problem, spectra, seed, n_starts, n_screen) -> list[np.ndarray]:
        """Starts from spectra smoothed first, then sharpened in steps."""
        span = max(s._range for s in spectra)
        stages = []
        for width in (span / 12, span / 36):
            stage = problem._copy()
            stage.smooth = {s.name: s.smoother(width) for s in spectra}
            stages.append(stage)
        points = _screen(stages[0], seed, n_starts, n_screen)
        for stage in stages:
            points = _coarse(stage, points)
        return points

    def _reweight(self, problem: _DataProblem, found: Search) -> Search:
        """Estimate the unknown sigmas and refit until they stay the same: first the best minimum,
        then the others under the final sigmas."""
        for _ in range(3):                      # again if another minimum turns out to be better
            changed = False
            for round_ in range(30):
                scales = problem.estimate(found.best.x, found.best.match)
                if not scales:
                    return found
                if max(abs(v / problem.scales[n] - 1) for n, v in scales.items()) < 0.01:
                    break
                if round_ > 10:         # half steps in the logarithm, against oscillation
                    scales = {n: math.sqrt(v * problem.scales[n]) for n, v in scales.items()}
                if problem.late():                  # no more refits before the last one
                    return found
                problem.set_scales(scales)
                best = refine(problem, found.best.x)
                found = replace(found, best=best, minima=[(best, found.minima[0][1]),
                                                          *found.minima[1:]])
                changed = True
            else:
                found.notes.append("The estimated sigmas did not settle; the errors are uncertain.")
            if not changed:
                break
            previous = found.best
            minima = _distinct(problem, [found.minima[0], *((refine(problem, s.x), n)
                                                            for s, n in found.minima[1:])])
            found = replace(found, best=minima[0][0], minima=minima)
            if problem.same(previous.x, found.best.x):
                break
        return found


def _reversed(problem: _DataProblem, found: Search) -> Search:
    """``found`` with what its best solutions lead to with the crystal field reversed (the
    signs of all its parameters; the other parameters are kept). Line positions are
    differences of levels: with one multiplet the reversed field has the same differences, the
    ladder of levels turned upside down, and fits equally wherever the lines that it needs are
    populated. Changing single signs does not lead there."""
    new = []
    for s, _ in found.minima[:_rivals._FROM]:
        if problem.late():
            break
        field = problem._fields(s.x)
        sign = [-1.0 if n in field else 1.0 for n in problem.ham_names]
        outcome = _attempt(problem, s.x * np.r_[sign, np.ones(len(problem.own))], False)
        if not isinstance(outcome, ValueError):
            new.append((outcome, 0))
    minima = _distinct(problem, [*found.minima, *new])
    return replace(found, best=minima[0][0], minima=minima)


def _unassigned(sets) -> bool:
    return any(isinstance(s, Lines) and np.any(s.assigned[:, 0] < 0) for s in sets)


def _step_sizes(problem: _DataProblem, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(smallest, largest) random step of every parameter from the solution x: its linear error;
    and 20 % of the parameter or of the typical size of those of its rank."""
    jacobian = problem.jacobian(x, problem.match(x))
    error = np.sqrt(np.clip(np.diag(np.linalg.pinv(jacobian.T @ jacobian)), 0.0, None))
    ranks: dict = {}
    for name, value in zip(problem.names, x):
        ranks.setdefault(name[:2], []).append(value ** 2)
    large = 0.2 * np.array([max(abs(v), math.sqrt(np.mean(ranks[n[:2]])))
                            for n, v in zip(problem.names, x)])
    large = np.maximum(large, 2e-3 * (problem.hi - problem.lo))
    return np.where((error > 0) & (error < large), error, large / 100), large


def _refined_from(problem: _DataProblem, minima: list, x: np.ndarray) -> list:
    """``minima`` with what a refinement from x leads to, counted if it is one of them; points
    that stay far above the best one are not followed."""
    outcome = _attempt(problem, x, True)
    if isinstance(outcome, ValueError) or outcome.chi2 > 1.3 * minima[0][0].chi2 + 30:
        return minima
    return _distinct(problem, [*minima, (_again(problem, outcome), 1)])


def _restarts(problem: _DataProblem, found: Search, seed: int, in_time: Callable) -> Search:
    """``found`` after restarts by random steps from its best solutions (iterated local search):
    of ``_TRIES`` points around one of them the best is refined. The count of the best solution
    grows with every restart that ends there."""
    rng = np.random.default_rng(seed)
    minima, sizes = list(found.minima), {}
    for i in range(_RESTARTS):
        if not in_time():
            break
        base = minima[0 if i % 2 == 0 else rng.integers(min(_BASES, len(minima)))][0]
        key = base.x.tobytes()
        if key not in sizes:
            sizes[key] = _step_sizes(problem, base.x)
        small, large = sizes[key]
        t = rng.random((_TRIES, 1))
        points = np.clip(base.x + small ** (1 - t) * large ** t
                         * rng.standard_normal((_TRIES, len(base.x))), problem.lo, problem.hi)
        chi2 = np.full(_TRIES, np.inf)
        with problem.rough():
            for j, x in enumerate(points):
                try:
                    chi2[j] = problem.chi2(x)
                except ValueError:                  # the model has no value there
                    pass
        minima = _refined_from(problem, minima, points[np.argmin(chi2)])
    return replace(found, best=minima[0][0], minima=minima)


def _further(problem: _DataProblem, found: Search, seed: int, n_starts: int, n_screen: int,
             in_time: Callable, **limits) -> Search:
    """What lines without assignment need on top of the usual search, since they give chi2 many
    narrow minima side by side: the same search once more from the best points of a wider
    screen (the usual starts are among them, but lead on to other solutions in other company),
    then restarts by random steps, and the reversed field of where these lead. Nothing of
    ``found`` is given up. limits : the time limit and workers of the starts."""
    minima = found.minima
    if in_time():
        wide = _screen(problem, seed, _WIDER[0] * n_starts, _WIDER[1] * n_screen)
        other = _collect(problem, np.array(wide), "multistart", None, **limits)
        other = _rivals.rivals(problem, other, _level_starts, seed, n_screen, in_time)
        if in_time():
            other = _reversed(problem, other)
        # the usual starts are counted once, as part of the wider ones
        minima = _distinct(problem, [*((s, 0) for s, _ in minima), *other.minima])
    found = _restarts(problem, replace(found, best=minima[0][0], minima=minima), seed, in_time)
    found = _reversed(problem, found) if in_time() else found
    # every restart counts as a start, so that "reached from m of n starts" has m <= n
    return replace(found, refined=max(found.refined, sum(n for _, n in found.minima)))


def _lines_free(s: DataSet) -> DataSet:
    """The same spectrum with one free strength per line in place of the intensity parameters."""
    if not isinstance(s, OpticalSpectrum) or s.A is None:
        return s
    new = copy.copy(s)
    new.A, new.scale = None, False
    new.priors = {t: v for t, v in s.priors.items() if t != "scale"}
    return new


def _reduced(s: DataSet) -> DataSet:
    """A spectrum of more than ``_MOST`` points averaged in bins of neighbouring points (each
    with the weights of its points), about half that many; bins stay below a fifth of a fixed line
    width. The search runs on this, the fit ends on all points."""
    if not isinstance(s, _Spectrum) or len(s) <= _MOST:
        return s
    bin_ = math.ceil(2 * len(s) / _MOST)
    width = s._fixed.get("fwhm", 0.0) + s._fixed.get("gamma", 0.0)
    if width:
        bin_ = max(1, min(bin_, int(width / (5 * s._step))))
    if bin_ == 1:
        return s
    order = np.lexsort((s.axis, s.series))
    place = np.arange(len(s))
    first = np.flatnonzero(np.diff(s.series[order], prepend=-1))
    place -= np.repeat(first, np.diff(np.append(first, len(s))))    # position in its curve
    starts = np.flatnonzero(place % bin_ == 0)
    count = np.diff(np.append(starts, len(s)))
    weight = s.shape[order] ** -2.0
    total = np.add.reduceat(weight, starts)
    new = copy.copy(s)
    for name in s._per_datum:
        value = getattr(s, name)[order]
        if name == "y":
            value = np.add.reduceat(value * weight, starts) / total
        elif name == "shape":
            value = total ** -0.5
        elif name == "series":
            value = value[starts]
        else:
            value = np.add.reduceat(value, starts) / count
        setattr(new, name, value)
    new._step = s._step * bin_
    return new


def _reduced_problem(problem: _DataProblem) -> _DataProblem:
    """``problem`` with its large spectra in bins; itself if it has none."""
    sets = [_reduced(s) for s in problem.data]
    return problem if all(a is b for a, b in zip(sets, problem.data)) else problem._replaced(sets)


def _on_all_points(problem: _DataProblem, work: _DataProblem, found: Search) -> Search:
    """The best solutions of the reduced problem, refined on all points."""
    problem.set_scales(dict(work.scales))
    close = [(s, n) for s, n in found.minima if s.chi2 <= 1.3 * found.best.chi2 + 30][:12]
    minima = _distinct(problem, [(refine(problem, s.x), n) for s, n in close or found.minima[:1]])
    return replace(found, best=minima[0][0], minima=minima)


def _coarse(problem: _DataProblem, points) -> list[np.ndarray]:
    """Where a loose refinement leads from each point: distinct places, best first."""
    found = []
    for x in points:
        if found and problem.late():
            break
        try:
            found.append(refine(problem, x, coarse=True))
        except ValueError as error:
            log.info("start failed: %s", error)
    out: list = []
    for s in sorted(found, key=lambda s: s.chi2):
        if not any(np.all(np.abs(s.x - x) < 1e-2 * (np.abs(x) + 1)) for x in out):
            out.append(s.x)
    return out


def _level_starts(problem: _DataProblem, levels: list, seed: int, keep: int,
                  n_screen: int, box: np.ndarray | None = None
                  ) -> tuple[list[np.ndarray], _DataProblem]:
    """(up to ``keep`` solutions of the level energies ``levels`` alone, best first; their
    problem)."""
    n_h = len(problem.ham_names)
    only = problem._replaced(levels)
    only.own, only.names, only.level_problems = [], problem.ham_names, {}
    only.scales = {s.name: 1.0 if s.known else s.noise() for s in levels}
    only.lo, only.hi = problem.lo[:n_h], problem.hi[:n_h]
    if box is not None:                     # a narrower box for guessed levels
        only.lo, only.hi = np.maximum(only.lo, -box), np.minimum(only.hi, box)
    only._build_levels()
    only.set_bounds(only.lo, only.hi)
    return _coarse(only, _screen(only, seed, 2 * keep, n_screen))[:keep], only


def _count(hamiltonian: Hamiltonian, J: float) -> int:
    """Number of Stark levels of a multiplet."""
    return hamiltonian.group.stark_count(J) if hamiltonian.group else int(math.ceil(J + 0.5))


def _target(problem: _DataProblem, s: _Spectrum):
    """(ground multiplet, multiplet into which s absorbs), from the free ion alone; None for
    emission, for a single multiplet and for transfers inside the ground multiplet."""
    h = problem.hamiltonian
    if isinstance(s, NeutronSpectrum) or s.emission or h.ion.basis == "multiplet":
        return None
    ground, *others = h.solve(problem.params(np.zeros(len(problem.ham_names)))).multiplets()
    near = [m for m in others
            if s.x.min() - s._range <= m.barycentre - ground.barycentre <= s.x.max() + s._range]
    if not near:
        return None
    centre = (s.x.min() + s.x.max()) / 2
    return ground, min(near, key=lambda m: abs(m.barycentre - ground.barycentre - centre))


def _combination_levels(hamiltonian: Hamiltonian, ground, target, found: list,
                        s: _Spectrum) -> list[Levels]:
    """Level sets read from the peaks of an absorption spectrum (``found``: (prominence, energy),
    the most prominent first). Some peaks are the levels of the upper multiplet, seen from the
    ground state; a hot band lies below such a line by the energy of an excited ground level, and
    the same difference recurs for several upper levels (the combination principle). The sets
    with the most recurring differences are returned."""
    upper, lower = _count(hamiltonian, target.J), _count(hamiltonian, ground.J)
    peaks = found[:upper + 4]
    if not peaks:
        return []
    upper = min(upper, len(peaks))
    near = max(2 * s._step, 0.012 * s._range)
    guesses = []
    for chosen in itertools.combinations(range(len(peaks)), upper):
        levels = sorted(peaks[i][1] for i in chosen)
        rest = [k for k in range(len(peaks)) if k not in chosen]
        steps = sorted((e - peaks[k][1], f, k) for k in rest for f, e in enumerate(levels)
                       if e - peaks[k][1] > near)
        clusters: list[list] = []
        for step in steps:
            if clusters and step[0] - clusters[-1][0][0] <= near:
                clusters[-1].append(step)
            else:
                clusters.append([step])
        clusters.sort(key=lambda c: -len({f for _, f, _ in c}))
        grounds, used, votes = [], set(), 0
        for c in clusters:
            lines = {k for _, _, k in c} - used
            seen = len({f for _, f, k in c if k in lines})
            if seen >= 2 and len(grounds) < lower - 1:
                grounds.append(float(np.mean([d for d, _, k in c if k in lines])))
                used |= lines
                votes += seen
        strength = sum(peaks[i][0] for i in (*chosen, *used))
        guesses.append(((votes, strength), levels, sorted(grounds)))
    out = []
    span = s._range
    for _, levels, grounds in sorted(guesses, key=lambda g: g[0], reverse=True)[:8]:
        observed = [Level(0.0, multiplet=ground.label),
                    *(Level(e, sigma=0.01 * span, multiplet=ground.label) for e in grounds),
                    *(Level(float(e), sigma=0.01 * span, multiplet=target.label)
                      for e in levels)]
        out.append(Levels(observed, sigma=0.01 * span, offset="ground", name=f"{s.name} peaks"))
    return out


def _box(problem: _DataProblem, levels: Levels) -> np.ndarray | None:
    """Where to screen for guessed levels: twice the default bounds that they would give; None
    for levels of one multiplet in the multiplet basis, whose bounds are wide anyway."""
    if problem.hamiltonian.ion.basis == "multiplet":
        return None
    out = [_default_bounds(problem.hamiltonian, levels.levels, n, None)[1]
           for n in problem.ham_names]
    return 2 * np.where(np.isfinite(out), out, np.inf)

def _peak_levels(problem: _DataProblem, s: _Spectrum) -> list[Levels]:
    """The energies of the most prominent maxima of a spectrum, read as level energies: transfers
    or absorption lines above the ground state, emission lines below the highest one. A level
    whose line is weak or hidden under the elastic line leaves no maximum, so where there are
    fewer maxima than levels, further sets have one guessed level with a wide sigma. Used only to
    choose where to start.

    Absorption into a higher multiplet (full basis) is read by :func:`_combination_levels`."""
    hamiltonian = problem.hamiltonian
    ion = hamiltonian.ion
    J = (ion.levels[0] if ion.basis == "multiplet" else ion.ground).J
    count = hamiltonian.group.stark_count(J) if hamiltonian.group else int(math.ceil(J + 0.5))
    order = np.argsort(s.x, kind="stable")
    x = s.x[order]
    y = (s.smoother(3 * s._step) @ s.y)[order]
    noise = np.median(np.abs(np.diff(s.y[order], 2))) / (0.6745 * math.sqrt(6))
    found = []
    for i in np.flatnonzero((y[1:-1] >= y[:-2]) & (y[1:-1] > y[2:])) + 1:
        higher = np.flatnonzero(y > y[i])
        left, right = higher[higher < i], higher[higher > i]
        base = max(y[left[-1] if len(left) else 0:i + 1].min(),
                   y[i:(right[0] if len(right) else len(y) - 1) + 1].min())
        found.append((y[i] - base, x[i]))
    found = sorted(((p, e) for p, e in found if p > 3 * noise), reverse=True)
    target = _target(problem, s)
    if target is not None:
        return _combination_levels(hamiltonian, *target, found, s)
    neutron = isinstance(s, NeutronSpectrum)
    unit = MEV if neutron else 1.0
    if neutron:
        energies = [e for _, e in found if e > 0][:count - 1]
    else:
        energies = [e for _, e in found][:count]
        if s.emission and energies:
            energies = [max(energies) - e for e in energies]
    energies = sorted(float(e * unit) for e in energies if e > 0)
    if not energies:
        return []
    span = s._range * unit
    seen = [Level(0.0), *(Level(e, sigma=0.01 * span) for e in energies)]
    sets = [seen]
    if len(seen) < count:
        top = 1.2 * max(energies)
        guesses = [0.04 * top, 0.25 * top, 0.5 * top, 0.75 * top, top]
        sets += [[*seen, Level(g, sigma=0.1 * top)] for g in guesses]
    return [Levels(v, sigma=0.01 * span, offset="ground", name=f"{s.name} peaks") for v in sets]


def _screen(problem: _DataProblem, seed: int, keep: int, n_screen: int) -> list[np.ndarray]:
    """The ``keep`` best of ``n_screen`` Sobol points in the bounds of the Hamiltonian
    parameters; the own parameters of the sets at their start values."""
    n_h = len(problem.ham_names)
    own = list({n: v[0] for s in problem.data for n, v in s.parameters.items()}.values())
    unit = qmc.Sobol(n_h, scramble=True, seed=seed).random_base2(
        int(np.ceil(np.log2(max(n_screen, keep)))))
    lo, hi = problem.lo[:n_h], problem.hi[:n_h]
    points = np.hstack([lo + unit * (hi - lo), np.tile(own, (len(unit), 1))])
    chi2 = np.full(len(points), np.inf)
    failure = None
    with problem.rough():
        for i, x in enumerate(points):
            if problem.late() and np.isfinite(chi2[:i]).any():
                break
            try:
                chi2[i] = problem.chi2(x)
            except ValueError as error:
                failure = error
    if failure is not None and not np.isfinite(chi2).any():
        raise failure
    best = np.argsort(chi2, kind="stable")[:keep]
    return list(points[best[np.isfinite(chi2[best])]])


def _polish(problem: _DataProblem, found: Search) -> Search:
    """The best solution followed further: the refinement of the search stops
    after a few hundred evaluations, which in a narrow valley is not the lowest point."""
    tight = problem._copy()
    tight.tolerances = ((1e-12, 200, 3), problem.tolerances[1])
    best = _again(tight, found.best)
    if not best.chi2 <= found.best.chi2 * (1 + 1e-12) + 1e-12:
        return found
    minima = [(best, found.minima[0][1]), *found.minima[1:]]
    return replace(found, best=best, minima=_distinct(problem, minima))


def _point_noise(s: DataSet) -> float:
    """The scatter from point to point of the curves of a set, in the units of its data: from the
    second, third and fourth differences, the smallest (a smooth curve remains least in one)."""
    data = s.to_data(s.y)
    out = math.inf
    for order in (2, 3, 4):
        steps = [np.diff(data[rows], order) for rows in s.curves() if len(rows) > order + 3]
        if steps:
            out = min(out, float(np.median(np.abs(np.concatenate(steps))))
                      / (0.6745 * math.sqrt(math.comb(2 * order, order))))
    return max(out, 1e-4 * float(np.std(data)))


def _powder_sets(problem: _DataProblem) -> list:
    """The sets that average over a powder on a grid of their own choice."""
    return [s for s in problem.data if hasattr(s, "floor") and s.directions is None
            and s.quadrature is None]


def _common_grid(problem: _DataProblem, points: list) -> None:
    """Check the powder grids afresh at every point, then hold the finest one for all of them, so
    that their chi2 are comparable."""
    sets = _powder_sets(problem)
    finest = {s.name: (0, 0) for s in sets}
    for x in points:
        for s in sets:
            s._grid, s.floor = None, (0, 0)
        problem._clear()
        problem.residual(x)
        for s in sets:
            if s._grid:
                finest[s.name] = tuple(map(max, finest[s.name], s._grid[2]))
    for s in sets:
        s._grid, s.floor = None, finest[s.name]
    problem._clear()


def _settle(problem: _DataProblem, found: Search) -> Search:
    """The best solution and those near it on one converged powder grid, checked literally where
    they ended: where the values move by more than the tolerance of the grid, 0.05 sigma, the fit
    goes on from there."""
    if not _powder_sets(problem):
        return found
    misfit = problem.misfit(found.best.x, found.best.match)
    factors = problem.row_factors(misfit)
    near, far = [(found.best, found.minima[0][1])], []
    for s, n in found.minima[1:]:
        close = (_claims.distance(problem, s, found.best, factors) <= 2 * _claims.WITHIN
                 or misfit and _claims.vuong(problem, s, found.best, factors) < 1.5 * _claims.Z)
        (near if close else far).append((s, n))
    for _ in range(3):
        before = [problem.residual(s.x) for s, _ in near]
        _common_grid(problem, [s.x for s, _ in near])
        if max(np.max(np.abs(problem.residual(s.x) - r), initial=0.0)
               for (s, _), r in zip(near, before)) <= 0.05:
            break
        near = [(refine(problem, s.x), n) for s, n in near]
    else:
        found.notes.append("The powder grid and the parameters did not settle together; the "
                           "errors are uncertain.")
    near = [(replace(s, chi2=problem.chi2(s.x)), n) for s, n in near]
    minima = _distinct(problem, [*near, *far])
    return replace(found, best=minima[0][0], minima=minima)


_WARNED = ("powder average not converged", "level", "parameters at an exact degeneracy",
           "no state in the window", "the sign of A", "close levels",
           "the quadrupole coupling holds", "several curves?",
           "sigma in percent")                                   # notes of a set that need attention


def _said(problem: _DataProblem, x: np.ndarray) -> tuple[list[str], list[str]]:
    """(notes, warnings) of the data sets, as they stand after an evaluation at x."""
    for s in problem.data:
        s._say("parameters at an exact degeneracy", None)
    problem._clear()
    problem.residual(x)
    notes, warnings = [], []
    for s in problem.data:
        for text in s.notes:
            about = text.removeprefix(f"{s.name}: ")
            if about.startswith("parameters at an exact degeneracy"):
                continue                        # said once below, also for levels alone
            attention = about.startswith(_WARNED) or " has changed since " in about     # a file
            (warnings if attention else notes).append(text)
        notes += [f"Prior used: {s.name}.{t} = {v:g} +- {w:g}."
                  for t, (v, w) in s.priors.items()]
    warnings += opposite_signs(problem.data)
    if problem.model(x).moved:
        warnings.append("Parameters at an exact degeneracy (e.g. a start at zero or at a cubic "
                        "point) have no derivatives; the calculation was made a tiny step away.")
    return list(dict.fromkeys(notes)), list(dict.fromkeys(warnings))


def _result(problem: _DataProblem, found: Search, searched: str,
            rivals: list | None = None, best=None, refits: bool = True,
            advised: int | None = None) -> DataResult:
    """The result at found.best. ``searched``: a key of ``_SEARCHED`` or ``_LOCAL`` in
    :mod:`._claims`. ``rivals``: the solutions
    to list, found.best first, and ``best`` the best one; None to choose them from the minima.
    refits : False after a time limit: no refits to name a set that disagrees. advised : there
    is no time for the errors, so nothing is done that takes further evaluations; the limit that
    leaves room for them."""
    quick = advised is not None
    if rivals is None and not quick:    # else: another solution of a result, its grid settled
        found = _settle(problem, found)
    x, match = found.best.x, found.best.match
    notes, warnings = _said(problem, x)
    problem.n_offsets = problem.linear_count(x)
    crowded = [_crowded_text(s.name, c) for s in problem.data if isinstance(s, Lines)
               and (c := s.crowding(problem.sigma_of(s))) >= _DENSE]
    with problem.holding(x):
        result = analyse(problem, found, quick)
    # a point that the clock left without errors: nothing is judged there
    timed = quick or _claims.stopped(result, found, searched)
    unfinished = quick and found.best.stable            # a minimum, but not tested
    values = {f.name: getattr(result, f.name) for f in fields(FitResult)}
    out = DataResult(
        **values, information={}, linear={}, weak=[], notes=notes, sigma_doubted=[],
        sigmas={s.name: (float(problem.scales[s.name]), not s.known) for s in problem.data},
        misfit={} if timed else problem.misfit(x, match),
        explained={} if timed else problem.explained(x, match),
        unscaled_covariance=result.covariance, stopped=timed and not unfinished)
    if timed:                           # those of analyse judge the point as if it were a solution
        out.warnings = list(found.notes)
    out.warnings += warnings
    for s in problem.data:
        if s.name in out.misfit:
            out.warnings += s.after_fit(problem.own_values(x))
    for s in problem.data:
        if timed or s.known or len(s) < 8 or not s.curves():
            continue
        ratio = problem.scales[s.name] / _point_noise(s)
        if ratio > 3:
            if isinstance(s, check._BULK):        # the values rest on that sigma: not "determined"
                out.sigma_doubted.append(s.name)
            out.warnings.append(
                f"{s.name}: sigma is {ratio:.0f} times its scatter from point to point: the model "
                "does not describe this set (or its points are not independent), and it has "
                "little weight.")
    estimated = [s.name for s in problem.data if not s.known and s.curves()]
    far = [n for n, (chi2, count) in out.sets.items()
           if n not in estimated and count >= 5 and chi2 > 4 * count]
    if estimated and far and not timed:
        out.warnings.append(
            f"The sigma of {', '.join(estimated)} was estimated from the residuals, while "
            f"{', '.join(far)} lie far outside the sigma given for them: how much each set "
            f"counts against the others is uncertain. Give sigma= for {', '.join(estimated)}.")
    if not timed and (out.misfit or not out.optimality.is_minimum()):
        out.edge = _edge(problem, x, match)
    factors = problem.row_factors(out.misfit)
    r = problem.residual(x, match)
    if quick:                           # the errors are nan and nothing below needs a jacobian
        jacobian = None
    else:
        jacobian = first_order(problem, x, match, r, problem.jacobian(x, match))
        out.covariance = _claims.sandwich(jacobian, out.covariance, factors)
    if not timed:
        _weak(out)
    errors = np.sqrt(np.diag(out.covariance))
    if best is None:
        best = found.best
    # the comparison of solutions is that of the best one, whichever is shown
    missed = out.misfit if best is found.best else problem.misfit(best.x, best.match)
    compare = problem.row_factors(missed)
    if rivals is None:
        rivals = _claims.solutions(problem, found, errors, factors, out.misfit)
    beyond = (_claims.nearest(problem, best, found.minima, rivals, errors, compare)
              if out.misfit else None)

    def described(s):
        return _claims.describe(problem, s) | {
            "distance": _claims.distance(problem, s, best, compare),
            "z": _claims.vuong(problem, s, best, compare),
            "misses": [] if quick else _claims.misses(problem, s, missed)}

    out.solutions = [described(s) for s in rivals]
    out.next_solution = None if beyond is None else described(beyond)
    for s in problem.data:
        if not s.known and s.name in out.misfit:
            tau = problem._tau(s, r[problem.slices()[s.name]][:len(s)])
            out.warnings.append(
                f"{s.name}: neighbouring residuals go together; the estimated sigma is "
                f"{math.sqrt(tau):.2g} times their scatter to allow for that.")
    out.context = (found, searched, rivals, best)
    if unfinished:
        out.state = "unfinished"
        out.state_text = ("a minimum was reached, but the time limit left no time to test it and "
                          "to work out the error bars, so none are given and the model is not "
                          f"judged. Give max_seconds={advised} or more.")
    else:
        out.state = _claims.state_of(out)
        out.state_text = _claims.state_text(out, searched, out._open_text())
    doubts = list(crowded)
    if _unassigned(problem.data) and found.minima[0][1] < _HITS:
        doubts.append(_rarely_text(found.minima[0][1]))
    demoted = bool(doubts) and out.state == "single"
    if demoted:                         # the search cannot vouch for what it found
        out.state = "local"
        out.state_text = " ".join(filter(None, [
            _claims.misfit_text(out) if out.misfit else "",
            "Fixed by the data near this solution only.", *doubts]))
    else:
        out.warnings += crowded
    if out.state == "several" and any(isinstance(s, Lines) for s in problem.data) \
            and _upside_down(problem, out.solutions):
        out.state_text += " " + _LADDER
    for s in problem.data:
        if not timed and isinstance(s, EPRSpectrum) \
                and (out.state == "failed" or s.name in out.misfit) \
                and problem.solved(x, s).coefficients[0] <= 0:   # the scale, at its limit
            out.state_text += (f" Is the phase of '{s.name}' inverted? The first lobe of a "
                               "derivative, at the lowest field, is positive (an absorption "
                               "spectrum points up); multiply the signal by -1 if not.")
    if out.state == "local":
        out.local_because = "doubt" if demoted else searched
    out.estimates = [n for n in problem.estimates if n not in out.free]
    if out.estimates:                               # the claim says it, wherever it goes
        if not out.state_text.endswith((".", "?")):
            out.state_text += "."
        out.state_text += " " + _claims.estimates_text(out.estimates)
    if best is not found.best:
        out.state_text = f"{_claims.not_best_text(out, best.chi2)} {out.state_text}"
    if out.state in _claims.NO_ERRORS:
        out.covariance = np.full_like(out.covariance, np.nan)
    if out.misfit or out.state == "failed":         # said by the state
        out.warnings = [w for w in out.warnings if not w.startswith("chi2/dof = ")]
    out.information = {} if timed else _information(problem, out, jacobian, factors)
    out.linear = _linear(problem, out)
    out.advice = list(getattr(problem, "checked", []))
    if not timed:
        out.warnings += _disagreement(problem, out, match, refits)
        warnings, notes = check.claims(problem, out, jacobian)
        out.warnings += warnings
        out.notes = [*out.notes, *notes]
        if out.state in _claims.NO_ERRORS:      # nothing there to quote, whatever sigma is
            out.sigma_doubted = []
        if out.sigma_doubted:
            out.state_text = _claims.sigma_doubted_text(out.state_text, out.sigma_doubted)
    if demoted or out.misfit or out.state in (*_claims.NO_ERRORS, "several"):
        out.warnings.insert(0, out.state_text[0].upper() + out.state_text[1:])
    return out


def _edge(problem: _DataProblem, x: np.ndarray, match) -> str:
    """The reason if a small step downhill from x is one that second order in hyperfine data
    forbids, else ""."""
    if not any(isinstance(s, (HyperfineTransitions, SpinTensors)) for s in problem.data):
        return ""
    r, jacobian = problem.residual(x, match), problem.jacobian(x, match)
    length = np.linalg.norm(jacobian, axis=0)
    length = np.where(length > 0, length, np.inf)
    downhill = (-np.linalg.lstsq(jacobian / length, r, rcond=1e-8)[0] / length,
                -(jacobian / length).T @ r / length)
    size = np.maximum(np.abs(x), 1e-2 * np.abs(x).max(initial=1e-12))
    try:
        for step in downhill:
            step = step / max(1.0, np.max(np.abs(step) / size))
            for part in (1e-4, 1e-3, 1e-2):
                problem.residual(np.clip(x + part * step, problem.lo, problem.hi))
    except ValueError as error:                         # another one: the model has no value there
        return str(error) if isinstance(error, TooClose) else ""
    finally:
        problem.residual(x, match)                      # the notes of the sets are those at x
    return ""


def _rarely_text(hits: int) -> str:
    return (f"The search reached this solution {hits} time{'s' if hits != 1 else ''} only, "
            "too rarely to rule out that it has missed a better one (lines without assignment "
            "give many narrow minima). Assign the lines that you know, give start values, or "
            "fit again with another seed and compare.")


def _crowded_text(name: str, crowding: float) -> str:
    return (f"{name}: the calculated lines lie close together: on average {crowding:.2f} of them "
            "lie within one sigma either side of an observed line, counted by their density "
            f"around it; an assigned line counts none (a warning from {_DENSE:g} on). The search "
            "cannot tell which line is which, and another field may fit as well or better. Assign "
            "the lines that you know, measure at a lower temperature (fewer levels are "
            "populated), or give a smaller sigma if the positions are known better.")


_LADDER = ("Among them are crystal fields of opposite sign, with the ladder of levels turned "
           "upside down: line positions give differences of levels, not which end is the "
           "bottom. A line list at a second, lower temperature, one assigned line or g values "
           "of the ground level decide it.")


def _upside_down(problem: _DataProblem, solutions: list) -> bool:
    """Whether a listed solution has the crystal field of the first one reversed: parameters
    mostly of the opposite sign, and its levels turned upside down (within 5 % of the span:
    exact for one multiplet, approximate with more)."""
    first, levels = problem._fields(solutions[0]["x"]), np.array(solutions[0]["levels"])
    turned = np.sort(levels.max() - levels)
    for other in solutions[1:]:
        field = problem._fields(other["x"])
        theirs = np.array(other["levels"])
        if (len(theirs) == len(turned)           # else another pattern of degeneracies
                and sum(first[n] * field[n] for n in first) < 0
                and np.abs(theirs - turned).max() <= 0.05 * levels.max()):
            return True
    return False


def _weak(result: DataResult) -> None:
    """Remove error bars that are larger than half of the range of their parameter."""
    errors = np.sqrt(np.diag(result.covariance))
    half = (result.problem.hi - result.problem.lo) / 2
    with np.errstate(invalid="ignore"):
        weak = np.flatnonzero(errors > half)
    if len(weak):
        result.weak = [result.problem.names[i] for i in weak]
        result.covariance = result.covariance.copy()
        result.covariance[weak] = result.covariance[:, weak] = np.nan
        result.warnings.append(f"{', '.join(result.weak)}: the linear error is larger than half "
                               "of the allowed range; the data do not determine them.")


def _information(problem: _DataProblem, result: DataResult, jacobian: np.ndarray,
                 factors: np.ndarray) -> dict:
    """Error of each parameter with all data and without each set, from the Jacobian; inf where
    there is none. One rule for the table and the result: the "all" column is ``result.errors``
    (nan there is inf here), and a column without a set is what the result of that fit would say:
    no errors at all if any combination is open, none for a parameter whose error is larger than
    half of its range. A parameter without an error from all data has none from a part of them.
    The own parameters of the removed set (its width ...) have nothing left to act on and are held.
    The misfit factors of the remaining sets apply. The columns without a set are estimates,
    linearised at the solution with all data: a refit can differ by some ten per cent."""
    names = problem.names
    errors = np.sqrt(np.diag(result.covariance))
    out = {n: {"all": float(e) if np.isfinite(e) else math.inf} for n, e in zip(names, errors)}
    if len(problem.data) < 2:
        return out
    active = np.array([n in result.optimality.active for n in names], bool)
    half = (problem.hi - problem.lo) / 2
    for s, (case, part) in zip(problem.data, problem.slices().items()):
        rows = np.ones(len(jacobian), bool)
        rows[part] = False
        own = np.array([n in problem.only_of(s) for n in names], bool)
        covariance = covariance_matrix(jacobian[rows], int(rows.sum() - (~own).sum()),
                                       active | own)
        covariance = _claims.sandwich(jacobian[rows], covariance, factors[rows])
        rest = np.sqrt(np.diag(covariance))
        for n, e, whole, limit in zip(names, rest, errors, half):
            out[n][case] = float(e) if np.isfinite(whole) and e <= limit else math.inf
    return out


def _linear(problem: _DataProblem, result: DataResult) -> dict:
    """{set: {term: (value, error)}}: the error of a linear term contains its own noise (scaled by
    the misfit of its set) and what the uncertainty of the parameters does to it."""
    x = result.x
    held = np.array([n in result.optimality.active for n in problem.names], bool)
    covariance = result.covariance.copy()
    covariance[held] = 0.0
    covariance[:, held] = 0.0
    out = {}
    for s in problem.data:
        if s.name in problem.level_problems:
            continue
        solved = problem.solved(x, s)
        terms, c, active = solved.curve.terms, solved.coefficients, solved.active
        if not terms:
            continue
        errors = np.full(len(terms), np.nan)
        columns = np.flatnonzero(active & (np.linalg.norm(solved.design, axis=0) > 0))
        a = solved.design[:, columns]
        norm = np.linalg.norm(a, axis=0)
        # a result without errors needs no gradient, which for many points takes seconds
        if (result.state not in _claims.NO_ERRORS and len(columns)
                and _orthonormal(a / norm).shape[1] == len(columns)):
            inverse = np.linalg.pinv(a / norm) / norm[:, None]
            gradient = problem.gradient(x, s)
            k = inverse @ gradient
            open_ = ~np.isfinite(np.diag(covariance))
            matters = np.abs(k * np.linalg.norm(gradient, axis=0)
                             )[:, open_].max(axis=1, initial=0.0) > 0
            finite = np.nan_to_num(covariance)
            variance = (result.misfit.get(s.name, 1.0) * np.sum(inverse**2, axis=1)
                        + np.einsum("ij,jk,ik->i", k, finite, k))
            errors[columns] = np.where(matters, np.nan, np.sqrt(variance))
        out[s.name] = {t: (float(v), float(e)) for t, v, e in zip(terms, c, errors)}
    return out


def _disagreement(problem: _DataProblem, result: DataResult, match, refits: bool) -> list[str]:
    """What to say if the sets do not agree with one model. A linear test finds that; it cannot say
    which set is wrong, because the others give way to it. :func:`_culprit` does. A set with a chi2
    of more than ``_LARGE`` per spare point can hide the disagreement from the test, so the refits
    are made then too, and only such a set that they name is reported. ``refits``: False leaves
    them out, and no set is named."""
    if len(problem.data) < 2 or result.state == "open":     # the linear test needs both
        return []
    apart = _sets_apart(problem, result, match)
    large = [s.name for s, r, spare in problem._spare_rows(result.x, match)
             if r @ r > _LARGE * max(spare, 1.0)]
    if not (apart or large):
        return []
    name = _culprit(problem, result) if refits else None
    if name and (apart or name in large):
        return [f"'{name}' disagrees with the other data: without it the model describes the "
                "others best. Check its sigma, its units and whether the model covers it."]
    if apart:
        return ["The data sets do not agree with one model, and it is not clear which one is "
                "wrong. Check the sigmas and the units of all of them."]
    return []


def _culprit(problem: _DataProblem, result: DataResult) -> str | None:
    """The set without which the others, refitted from this solution, have the lowest chi2 per
    spare point; None if another set comes close or the others leave parameters open."""
    found, open_ = [], set()
    for s in problem.data:
        rest = problem._replaced([t for t in problem.data if t is not s])
        rest.level_problems.pop(s.name, None)
        try:
            local = refine(rest, result.x)
        except ValueError as error:
            log.info("no refit without %s: %s", s.name, error)
            return None
        spare = max(sum(n for _, _, n in rest._spare_rows(local.x, local.match)), 1.0)
        found.append((local.chi2 / spare, spare, s.name))
        alone = problem.only_of(s)
        kept = [n not in alone and n not in result.optimality.active for n in rest.names]
        jacobian = rest.jacobian(local.x, local.match)[:, kept]
        if any(kept) and len(scaled_svd(jacobian)[3]):
            open_.add(s.name)
    (best, _, name), (second, spare, _) = sorted(found)[:2]
    if name in open_:
        return None
    return name if second > best * (1 + _claims.SIGNIFICANT * math.sqrt(3 / spare)) else None


def _sets_apart(problem: _DataProblem, result: DataResult, match) -> bool:
    """Does a set pull the parameters away from where the others put them? The linearised shift of
    the parameters when the set is left out, against the spread that this shift should have
    (J. A. Hausman, Econometrica 46, 1251 (1978); with equal weights cov(without) - cov(all)). For
    that spread the variance of the other sets counts c times, that of the set itself tau times
    (:mod:`._claims`): its own chi2 is part of the question and must not excuse it. A shift counts
    if it is a Hamiltonian parameter (not a width or scale of a set) that moves by more than its
    error."""
    x = result.x
    jacobian, r = problem.jacobian(x, match), problem.residual(x, match)
    inside = np.array([i for i, n in enumerate(problem.names)
                       if n not in result.optimality.active], int)
    jacobian = jacobian[:, inside]
    length = np.linalg.norm(jacobian, axis=0)
    length = np.where(length > 0, length, 1.0)
    jacobian = jacobian / length
    full = np.linalg.pinv(jacobian.T @ jacobian, rcond=1e-12, hermitian=True)
    own, others = {}, {}
    for s, residual, spare in problem._spare_rows(x, match):
        tau = problem._tau(s, residual)
        own[s.name] = tau if s.known else 1.0               # an estimated sigma contains tau
        others[s.name] = max(float(residual @ residual) / max(spare, 1.0) * tau, 1.0)
    for name, part in problem.slices().items():
        rest = np.ones(len(r), bool)
        rest[part] = False
        d, q = np.linalg.eigh(jacobian[rest].T @ jacobian[rest])
        keep = d > 1e-10 * d.max(initial=0.0)
        if not keep.any():
            continue
        u = q[:, keep]
        shift = (u.T @ (jacobian[part].T @ r[part])) / d[keep]
        weights = problem.row_factors(others | {name: own[name]})
        # the shift as a linear function of the noise of every row
        pull = full @ jacobian.T
        pull[:, rest] -= u @ (u / d[keep]).T @ jacobian[rest].T
        pull = pull * np.sqrt(weights)
        spread = (u.T @ pull) @ (u.T @ pull).T
        w, v = np.linalg.eigh(spread)
        good = w > 1e-8 * (1 / d[keep]).max()
        if not good.any():
            continue
        statistic = float(np.sum((v[:, good].T @ shift) ** 2 / w[good]))
        if chi2_law.sf(statistic, int(good.sum())) >= 1e-3:
            continue
        moved = u @ shift / length
        error = np.linalg.norm(full @ jacobian.T * np.sqrt(weights), axis=1) / length
        if ((np.abs(moved) > error) & (inside < len(problem.ham_names))).any():
            return True
    return False


def _first_sigma(s: DataSet) -> float:
    """The sigma that a fit starts from where none is given, in the units of the data. The
    scatter from point to point of a smooth curve is far below what a model misses, and a set
    that starts with such a sigma outweighs all others: the fit leaves the good minimum and the
    estimate from its own residuals, which it then fits, does not bring it back. So a curve starts
    at no less than ``_MISFIT`` of the spread of its values and comes down from there."""
    if s.axis is None:
        return s.noise()
    return max(s.noise(), _MISFIT * float(np.std(s.to_data(s.y))))
