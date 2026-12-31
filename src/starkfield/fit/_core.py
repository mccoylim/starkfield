# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Shared machinery of all fits: the problem interface, local refinement and global searches.

Everything minimises chi2(x) = |r(x)|^2, where r = (calculated - observed)/sigma. A *match* says
which calculated quantity belongs to which datum (level assignments; ``None`` where there is
nothing to choose). At a fixed match r is a smooth function of x.
"""
from __future__ import annotations

import logging
import os
import pickle
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from multiprocessing import get_context
from time import monotonic

import numpy as np
from scipy.optimize import (OptimizeResult, basinhopping, differential_evolution, dual_annealing,
                            least_squares)

log = logging.getLogger(__name__)

METHODS = ("lm", "multistart", "de", "basinhopping", "annealing", "stages")
#: Two fits within this much in chi2 (plus the same fraction of chi2) count as equally good.
CHI2_TOL = 1e-4


class OutOfTime(BaseException):
    """A time limit of :func:`time_limit` ran out. Not an Exception, so that no search takes it
    for a failed start."""


_END = [float("inf")]           # the time.perf_counter() at which the work must stop


@contextmanager
def time_limit(seconds: float):
    """Within this block, :func:`check_time` raises :class:`OutOfTime` after ``seconds``."""
    before = _END[0]
    _END[0] = min(before, time.perf_counter() + seconds)
    try:
        yield
    finally:
        _END[0] = before


def check_time() -> None:
    """Asked for wherever a search spends its time."""
    if time.perf_counter() > _END[0]:
        raise OutOfTime


class Problem:
    """What a fit needs to know. Subclasses give ``residual``; the rest has working defaults.

    names, lo, hi : free parameters and their bounds. n_data : independent data. n_offsets : shifts
    that are eliminated analytically inside ``residual``. idle : data that are alone with such a
    shift, so that they always agree; a result counts neither. idle_rows : their places in the
    residual. units : sigma of each datum, so that
    ``units * residual`` is a difference in the units of the datum. labels : one name per datum.
    """

    names: list[str]
    lo: np.ndarray
    hi: np.ndarray
    n_offsets: int = 0
    idle: int = 0
    idle_rows: Sequence[int] = ()
    #: (tolerance, evaluations per match, rounds) of :func:`refine`: in full, and coarse.
    tolerances: tuple = ((1e-13, 200, 30), (1e-6, 6, 60))
    #: What a result says if :func:`refine` ended without converging (``Local.stable`` False).
    unstable: str = ("The assignment of the levels did not settle: the solution lies where two "
                     "assignments meet.")
    #: False if the result of this problem says itself that other solutions fit as well.
    rival_warnings: bool = True
    units: np.ndarray
    labels: list[str]
    #: time.time() at which a search stops; None: no limit.
    deadline: float | None = None

    def late(self) -> bool:
        """Is the time of the search up?"""
        return self.deadline is not None and time.time() >= self.deadline

    @property
    def n_data(self) -> int:
        return len(self.units)

    def residual(self, x: np.ndarray, match=None) -> np.ndarray:
        raise NotImplementedError

    def match(self, x: np.ndarray):
        """Best match at x (hashable)."""
        return None

    def jacobian(self, x: np.ndarray, match=None) -> np.ndarray:
        return central_difference(lambda y: self.residual(y, match), x, self.lo, self.hi)

    @contextmanager
    def rough(self):
        """Within this context the model is calculated faster and less exactly. Yields False if there
        is no difference."""
        yield False

    def chi2(self, x: np.ndarray, match=None) -> float:
        r = self.residual(x, match)
        return float(r @ r)

    def batch_chi2(self, points: np.ndarray, match=None) -> np.ndarray:
        """chi2 of every row at a fixed match."""
        return np.array([self.chi2(x, match) for x in points])

    def screen(self, points: np.ndarray) -> np.ndarray:
        """Cheap chi2 of every row, used only to choose where to start."""
        return self.batch_chi2(points)

    def same(self, x: np.ndarray, y: np.ndarray) -> bool:
        """Do two solutions with equal chi2 describe the same minimum?"""
        return bool(np.all(np.abs(x - y) <= 1e-3 * np.maximum(np.abs(x), np.abs(y)) + 1e-12))

    @property
    def relation(self) -> str:
        """What :meth:`same` says about solutions that are listed separately."""
        return "they differ in more than rounding"

    def shifted(self, delta: np.ndarray) -> Problem:
        """The same problem with other data, such that the residual becomes r + delta."""
        raise NotImplementedError

    def without(self, i: int) -> Problem:
        """The same problem without datum i."""
        raise NotImplementedError

    def prediction_error(self, i: int, x: np.ndarray, match=None) -> float:
        """Weighted residual of datum i at x when i itself played no part in any shift."""
        return float(self.residual(x, match)[i])

    # ---- reporting
    def all_params(self, x: np.ndarray) -> dict[str, float]:
        return dict(zip(self.names, map(float, x)))

    def rows(self, x: np.ndarray, match=None) -> list[dict]:
        r = self.residual(x, match)
        return [{"label": lab, "observed": None, "calculated": None, "difference": float(d),
                 "irrep": None} for lab, d in zip(self.labels, r * self.units)]

    def spread(self, r: np.ndarray, dof: int) -> tuple[float, float]:
        """(rms, sigma) = sqrt(sum r^2/n), sqrt(sum r^2/dof), here of the weighted residuals."""
        total = float(r @ r)
        return np.sqrt(total / len(r)), np.sqrt(total / dof) if dof > 0 else np.nan

    def advice(self, x: np.ndarray, directions: np.ndarray, match=None) -> str:
        """What would determine the given directions (rows, in parameter units)."""
        named = ", ".join(n for n, used in zip(self.names, np.any(directions != 0, axis=0)) if used)
        return (f"Data of another kind can settle this. Fixing or tying one of {named} instead "
                "only chooses one of the equally good fits.")

    def equivalents(self, x: np.ndarray) -> list[dict[str, float]]:
        return []

    def warnings(self, x: np.ndarray, match=None) -> list[str]:
        return []

    def sets(self, r: np.ndarray) -> dict[str, tuple[float, int]]:
        """Data set -> (chi2, number of data)."""
        return {}


class Held(Problem):
    """``problem`` with some parameters held at the values they have in ``x``."""

    def __init__(self, problem: Problem, x: np.ndarray, held: np.ndarray):
        self.problem, self.x, self.free = problem, np.array(x, float), np.flatnonzero(~held)
        self.names = [problem.names[i] for i in self.free]
        self.lo, self.hi = problem.lo[self.free], problem.hi[self.free]
        self.units, self.labels, self.n_offsets = problem.units, problem.labels, problem.n_offsets

    def embed(self, z: np.ndarray) -> np.ndarray:
        """Full parameter vector(s) for the reduced one(s)."""
        z = np.asarray(z, float)
        out = np.broadcast_to(self.x, (*z.shape[:-1], len(self.x))).copy()
        out[..., self.free] = z
        return out

    def residual(self, x, match=None):
        return self.problem.residual(self.embed(x), match)

    def match(self, x):
        return self.problem.match(self.embed(x))

    def jacobian(self, x, match=None):
        return self.problem.jacobian(self.embed(x), match)[:, self.free]

    def screen(self, points):
        return self.problem.screen(self.embed(points))

    def same(self, x, y):
        return self.problem.same(self.embed(x), self.embed(y))


def central_difference(fun: Callable, x: np.ndarray, lo, hi) -> np.ndarray:
    """dF/dx by central differences, one-sided at a bound; F in units of its standard deviation.

    The step is 6e-6 of the parameter. Near zero that says nothing about the scale on which F
    changes, so a step that changes F by less than 1e-6 grows until it does, up to 1 % of the
    bounds or of max(|x|, 1).
    """
    x = np.asarray(x, float)
    columns = []
    for j in range(len(x)):
        width = min(hi[j] - lo[j], max(abs(x[j]), 1.0))
        h = 6e-6 * abs(x[j]) if abs(x[j]) > 1e-15 * width else 1e-20 * width
        up, down = x.copy(), x.copy()
        while True:
            up[j], down[j] = min(x[j] + h, hi[j]), max(x[j] - h, lo[j])
            above, below = np.asarray(fun(up)), np.asarray(fun(down))
            change = np.max(np.abs(above - below), initial=0.0)
            enough = 1e-6 + 1e-10 * np.max(np.abs(above), initial=0.0)
            if not change < enough or h >= 1e-2 * width:
                break
            h = min(100 * h, 1e-2 * width)
        columns.append((above - below) / (up[j] - down[j]))
    return np.array(columns).T


# ------------------------------------------------------------------------------ local refinement

@dataclass
class Local:
    """A local solution. ``stable``: the match is the best one at x."""

    x: np.ndarray
    chi2: float
    match: object
    stable: bool


def refine(problem: Problem, x: np.ndarray, coarse: bool = False) -> Local:
    """Least squares at a fixed match, then the best match there, until the match stays the same.

    Each half-step lowers chi2 when the match is a free choice. It can rise when the choice is
    restricted by properties of the levels that change with x (which level is the ground state,
    which multiplet it belongs to), so a repeated match ends the loop. ``coarse``: loose tolerance
    and a new match after every few steps, to find out cheaply where a start leads.
    """
    if not coarse:
        return _refine(problem, x, coarse)
    with problem.rough() as rough:
        found = _refine(problem, x, coarse)
    return replace(found, chi2=problem.chi2(found.x, found.match)) if rough else found


class _Late(Exception):
    """The deadline of the search passed inside a refinement."""


def _defined(problem: Problem, reached: list):
    """``problem.residual`` and ``problem.jacobian`` for one run of least_squares. A trial point
    without a value (the model raises ValueError there) is a failed step: its residual is
    infinite, and the step is shortened. At the first point, the start of the run, the error is
    raised as it is. With a deadline, ``reached`` is filled with (chi2, x, match) of the lowest
    point, and after the deadline every evaluation but the first raises ``_Late``."""
    size = None

    def stop_if_late():
        if size is not None and problem.late():
            raise _Late

    def residual(x, match):
        nonlocal size
        stop_if_late()
        try:
            out = problem.residual(x, match)
        except ValueError:
            if size is None:
                raise
            return np.full(size, np.inf)
        size = len(out)
        if problem.deadline is not None and (not reached or out @ out < reached[0]):
            reached[:] = float(out @ out), np.array(x), match
        return out

    def jacobian(x, match):
        stop_if_late()
        return problem.jacobian(x, match)

    return residual, jacobian


def _cut(problem: Problem, best: Local | None, start: tuple, lowest: np.ndarray) -> Local:
    """The point of a refinement that the deadline cut short, not converged. The match of the run
    was that of its ``start`` = (x, match); at ``lowest``, the lowest point under it, another
    one may be valid. Every candidate is compared with the chi2 of its own match."""
    x, match = start
    found = [best] if best else []
    found.append(Local(x, problem.chi2(x, match), match, False))
    try:
        new = problem.match(lowest)
        found.append(Local(lowest, problem.chi2(lowest, new), new, False))
    except ValueError as error:                 # no valid match there
        log.info("the lowest point of a cut refinement was dropped: %s", error)
    return min(found, key=lambda s: s.chi2)


def _refine(problem: Problem, x: np.ndarray, coarse: bool) -> Local:
    if not len(problem.names):
        match = problem.match(x)
        return Local(np.array(x, float), problem.chi2(x, match), match, True)
    x = np.clip(np.asarray(x, float), problem.lo, problem.hi)
    tol, steps, rounds = problem.tolerances[1 if coarse else 0]
    match, seen, best = problem.match(x), set(), None
    for _ in range(rounds):
        reached = []                                # of this match only
        residual, jacobian = _defined(problem, reached)
        try:
            solution = least_squares(residual, x, jacobian, args=(match,),
                                     bounds=(problem.lo, problem.hi), x_scale="jac", method="trf",
                                     ftol=tol, xtol=tol, gtol=tol, max_nfev=steps)
        except _Late:
            return _cut(problem, best, (x, match), reached[1])
        x, chi2 = solution.x, 2 * float(solution.cost)
        new = problem.match(x)
        value = chi2 if new == match else problem.chi2(x, new)
        settled = new == match or abs(value - chi2) <= 1e-9 * (1 + chi2)
        if best is None or value < best.chi2:
            best = Local(x, value, new, False)
        if solution.status > 0:                             # converged at this match
            if settled:
                return Local(x, chi2, match, True)
            seen.add(match)
            if new in seen:
                break
        match = new
    return best


# ------------------------------------------------------------------------------ global searches

@dataclass
class Minimum:
    """A local minimum and how many of the refined starts ended in it."""

    params: dict[str, float]
    chi2: float
    found: int = 1


@dataclass
class Search:
    """Outcome of a search: the best solution, distinct minima (ascending) and number of
    refinements."""

    best: Local
    minima: list[tuple[Local, int]]
    refined: int
    method: str
    notes: list[str] = field(default_factory=list)


def search(problem: Problem, method: str, start: np.ndarray | None, seed: int, n_starts: int,
           callback: Callable | None = None, stage: np.ndarray | None = None, *,
           max_seconds: float | None = None, workers: int = 1, **options) -> Search:
    """Run one of ``METHODS``; every method ends in :func:`refine`.

    ``stage``: for "stages", True for the parameters that are fitted first. ``callback`` is called
    as callback(name of the step, done, total, lowest chi2). ``options`` go to the scipy optimiser;
    "multistart" and "stages" know ``n_screen`` (number of Sobol points), ``max_seconds`` (no new
    start after this time) and ``workers`` (processes that share the starts).
    """
    begin = time.perf_counter()
    if method not in METHODS:
        raise ValueError(f"method must be one of {', '.join(METHODS)}, not {method!r}")
    if n_starts < 1:
        raise ValueError("n_starts must be at least 1")
    if workers != int(workers) or workers < 1:
        raise ValueError("workers must be a positive integer")
    if max_seconds is not None and not max_seconds > 0:
        raise ValueError("max_seconds must be positive")
    if (workers > 1 or max_seconds is not None) and method not in ("multistart", "stages"):
        raise ValueError("max_seconds and workers are for 'multistart' and 'stages'")
    if method == "lm":
        if options:
            raise ValueError(f"unknown options for 'lm': {', '.join(options)}")
        if start is None:
            raise ValueError("method='lm' needs start values for all free parameters")
        return _collect(problem, [start], method, callback)
    if not np.all(np.isfinite([problem.lo, problem.hi])):
        raise ValueError(f"method={method!r} searches a box: give finite bounds for "
                         "every free parameter")
    if method == "stages":
        return _stages(problem, start, stage, seed, n_starts, callback, max_seconds=max_seconds,
                       workers=workers, **options)
    if method == "multistart":
        end = np.inf if max_seconds is None else monotonic() + max_seconds
        points, done, total = _screened(problem, seed, n_starts, end=end, **options)
        if start is not None:
            points = np.vstack([start, points])
        found = _collect(problem, points, method, callback, begin, max_seconds, int(workers))
        if done < total:
            found.notes.append(f"The time limit of {max_seconds:g} s ended the screening of the "
                               f"start points after {done} of {total}.")
        return found
    if method == "basinhopping":
        return _hop(problem, start, seed, n_starts, callback, **options)

    box = list(zip(problem.lo, problem.hi))
    screen = _Screen(problem)
    if method == "de":
        # slow but thorough: scipy's faster defaults often end in a side minimum of level fits
        settings = {"strategy": "rand1bin", "popsize": 40, "maxiter": 300, "tol": 1e-6,
                    "init": "sobol"} | options
        found = differential_evolution(lambda z: screen(z.T) if z.ndim == 2
                                       else screen(z[None])[0], box, seed=seed, x0=start,
                                       polish=False, vectorized=True, updating="deferred",
                                       **settings)
    else:
        settings = {"maxiter": 500} | options
        try:
            found = dual_annealing(lambda z: float(screen(z[None])[0]), box, seed=seed,
                                   x0=start, no_local_search=True, **settings)
        except ValueError:                                  # scipy gives up if all values are inf
            screen.check()
            raise
    screen.check()
    points = [found.x] if start is None else [start, found.x]
    return _collect(problem, points, method, callback)


class _Screen:
    """``problem.screen`` with chi2 = inf where the model has no value (it raises ValueError)."""

    def __init__(self, problem: Problem):
        self.problem, self.failure, self.worked = problem, None, False

    def __call__(self, points: np.ndarray) -> np.ndarray:
        try:
            out = self.problem.screen(points)
        except ValueError as error:
            self.failure = error
            if len(points) == 1:
                return np.array([np.inf])
            return np.concatenate([self(p[None]) for p in points])
        self.worked = True
        return out

    def check(self) -> None:
        """Raise the error of the model if no point at all had a value."""
        if not self.worked and self.failure is not None:
            raise ValueError("the model has no value at any point tried inside the bounds: "
                             f"{self.failure}") from self.failure


def _screened(problem: Problem, seed: int, n_starts: int, n_screen: int = 1024,
              end: float = np.inf) -> tuple[np.ndarray, int, int]:
    """(the best ``n_starts`` of the Sobol points, points looked at, points in all). After ``end``
    (time.monotonic()) no further points are looked at, once one has a value."""
    from scipy.stats import qmc

    power = int(np.ceil(np.log2(max(n_screen, n_starts))))
    unit = qmc.Sobol(len(problem.names), scramble=True, seed=seed).random_base2(power)
    points = problem.lo + unit * (problem.hi - problem.lo)
    screen = _Screen(problem)
    part = len(points) if end == np.inf else 16       # in parts, to look at the clock
    chi2, done = np.full(len(points), np.inf), 0
    while done < len(points):
        chi2[done:done + part] = screen(points[done:done + part])
        done = min(done + part, len(points))
        if monotonic() > end and np.isfinite(chi2[:done]).any():
            break
    screen.check()
    best = np.argsort(chi2, kind="stable")[:n_starts]
    return points[best[chi2[best] != np.inf]], done, len(points)


def _collect(problem: Problem, points, method: str, callback, begin: float = 0.0,
             max_seconds: float | None = None, workers: int = 1) -> Search:
    """Refine every point, first coarsely if there are many, and sort them into distinct minima.

    No start begins later than ``max_seconds`` after ``begin``, except the first one.
    """
    found, failure, done, lowest = {}, None, 0, np.inf
    in_time = lambda: not problem.late() and (max_seconds is None  # noqa: E731
                                              or time.perf_counter() - begin < max_seconds)
    run = _in_turn if min(workers, len(points)) == 1 else _in_parallel
    for i, outcome in run(problem, points, len(points) > 2, in_time, workers):
        done += 1
        if isinstance(outcome, ValueError):             # e.g. no valid assignment at this start
            failure = outcome
            log.info("start %d failed: %s", i, outcome)
            continue
        found[i], lowest = outcome, min(lowest, outcome.chi2)
        log.info("%s: start %d of %d, chi2 %.6g, lowest %.6g", method, done, len(points),
                 outcome.chi2, lowest)
        if callback is not None:
            callback(method, done, len(points), lowest)
    if not found:
        raise failure
    result = _sorted(problem, [found[i] for i in sorted(found)], method)
    if done < len(points):
        result.notes.append(f"The time limit of {max_seconds:g} s ended the search after {done} of "
                            f"{len(points)} starts.")
    return result


def _attempt(problem: Problem, point: np.ndarray, coarse: bool) -> Local | ValueError:
    try:
        return refine(problem, point, coarse)
    except ValueError as error:
        return error


def _in_turn(problem, points, coarse, in_time, workers) -> Iterator[tuple[int, Local | ValueError]]:
    for i, point in enumerate(points):
        if i and not in_time():
            return
        yield i, _attempt(problem, point, coarse)


def _in_parallel(problem, points, coarse, in_time, workers):
    """The same in ``workers`` new processes, in the order in which the starts finish."""
    try:
        data = pickle.dumps(problem)
    except (pickle.PicklingError, AttributeError, TypeError) as error:
        raise ValueError("workers > 1 needs a model that can be pickled: define the residual at "
                         f"the top level of a module, not inside a function ({error})") from error
    started, running = 0, {}
    with _one_thread_each(), ProcessPoolExecutor(
            min(workers, len(points)), get_context("spawn"), _receive, (data,)) as pool:
        try:
            while True:
                while (len(running) < workers and started < len(points)
                       and (started == 0 or in_time())):
                    running[pool.submit(_attempt_received, points[started], coarse)] = started
                    started += 1
                if not running:
                    return
                for future in wait(running, return_when=FIRST_COMPLETED).done:
                    yield running.pop(future), future.result()
        except BrokenProcessPool as error:
            raise RuntimeError("the worker processes could not start. The residual must be defined "
                               "in a module or script file, and a script must call the fit under "
                               "'if __name__ == \"__main__\":'") from error


_received: Problem | None = None                        # the problem, in a worker process


def _receive(data: bytes) -> None:
    global _received
    _received = pickle.loads(data)


def _attempt_received(point: np.ndarray, coarse: bool) -> Local | ValueError:
    return _attempt(_received, point, coarse)


@contextmanager
def _one_thread_each():
    """New processes read these when they load numpy; this one has done so already."""
    names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    before = {n: os.environ.get(n) for n in names}
    os.environ.update(dict.fromkeys(names, "1"))
    try:
        yield
    finally:
        for n, value in before.items():
            os.environ.pop(n) if value is None else os.environ.update({n: value})


def _again(problem: Problem, solution: Local) -> Local:
    """:func:`refine` from a solution; the solution itself where that fails."""
    outcome = _attempt(problem, solution.x, False)
    if isinstance(outcome, ValueError):
        log.info("a solution was not refined further: %s", outcome)
        return solution
    return outcome


def _sorted(problem: Problem, solutions: list[Local], method: str) -> Search:
    """Distinct minima, the ones close to the best chi2 refined to full accuracy."""
    lowest = min(s.chi2 for s in solutions)
    minima = _distinct(problem, [(s, 1) for s in solutions])
    minima = _distinct(problem, [(_again(problem, s) if s.chi2 <= 1.1 * lowest + 10 else s, n)
                                 for s, n in minima])
    return Search(minima[0][0], minima, len(solutions), method)


def _distinct(problem: Problem, solutions: list[tuple[Local, int]]) -> list[tuple[Local, int]]:
    minima: list[list] = []
    for s, n in sorted(solutions, key=lambda entry: entry[0].chi2):
        for entry in minima:
            close = s.chi2 - entry[0].chi2 <= CHI2_TOL * (1 + entry[0].chi2)
            if close and problem.same(s.x, entry[0].x):
                entry[1] += n
                break
        else:
            minima.append([s, n])
    return [tuple(m) for m in minima]


def _hop(problem: Problem, start, seed, n_starts, callback, **options) -> Search:
    """scipy's basin hopping in the unit cube, with :func:`refine` as the local minimiser."""
    width = problem.hi - problem.lo
    solutions: list[Local] = []
    failures: list[ValueError] = []

    def local(fun, z0, args=(), **_):
        try:
            s = refine(problem, problem.lo + np.clip(z0, 0, 1) * width, coarse=True)
        except ValueError as error:                 # no value there: a hop that fails
            failures.append(error)
            log.info("hop failed: %s", error)
            return OptimizeResult(x=z0, fun=np.inf, success=False)
        solutions.append(s)
        if callback is not None:
            callback("basinhopping", len(solutions), n_starts, min(t.chi2 for t in solutions))
        return OptimizeResult(x=(s.x - problem.lo) / width, fun=s.chi2, success=True)

    z0 = np.full(len(width), 0.5) if start is None else (start - problem.lo) / width
    settings = {"stepsize": 0.2, "T": 1.0} | options
    basinhopping(lambda z: 0.0, z0, niter=max(n_starts - 1, 0), seed=seed,
                 minimizer_kwargs={"method": local}, **settings)
    if not solutions:
        raise failures[0]
    return _sorted(problem, solutions, "basinhopping")


def _stages(problem: Problem, start, stage, seed, n_starts, callback, **options) -> Search:
    """First group (free ion) from its start, second group by multistart, then all together."""
    if stage is None or stage.all() or not stage.any():
        raise ValueError("method='stages' needs free parameters of both kinds, free-ion and "
                         "crystal-field; use 'multistart'")
    x = (problem.lo + problem.hi) / 2 if start is None else np.array(start, float)
    first = Held(problem, x, ~stage)
    x = first.embed(refine(first, x[stage]).x)
    second = Held(problem, x, stage)
    begin = None if start is None else x[~stage]
    inner = search(second, "multistart", begin, seed, n_starts, callback, **options)
    points = [second.embed(s.x) for s, _ in inner.minima[:max(3, n_starts // 4)]]
    result = _collect(problem, points, "stages", callback)
    result.notes += inner.notes
    return result
