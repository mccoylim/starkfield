# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Uncertainties beyond the covariance matrix. Each function takes a ``FitResult`` of any fit.

``profile``: intervals without the linear approximation. ``bootstrap``: scatter of refits to
resampled data. ``leave_one_out``: how well each datum is predicted by the others. ``mcmc``:
samples of the likelihood inside the bounds. ``coverage``: do the reported intervals contain the
truth as often as they claim? All refits start at the best fit, so none of them explores other
minima.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq
from scipy.stats import chi2 as chi2_law
from scipy.stats import norm

from ._core import CHI2_TOL, Held, Problem, refine
from .result import FitResult, _at_bound, covariance_matrix, scaled_svd

__all__ = ["Profile", "Samples", "LeaveOneOut", "Chain", "Coverage", "profile", "bootstrap",
           "leave_one_out", "mcmc", "coverage"]

log = logging.getLogger(__name__)


def _around(fit: FitResult) -> bool:
    """Are the parameters fixed near this solution, whether or not others were looked for? A doubt
    about an assumed sigma (``sigma_doubted``) is said by the fit and stops nothing here."""
    doubted = getattr(fit, "sigma_doubted", None)
    return (fit.determined or getattr(fit, "state", "") == "local" and not fit.misfit
            or bool(doubted) and fit.state == "single" and not fit.misfit and not fit.estimates)


def _need_determined(fit: FitResult, what: str) -> None:
    if getattr(fit, "misfit", None) and fit.state in ("single", "local"):
        raise ValueError(f"{what} needs a model that describes the data within their sigmas; here "
                         f"it misses {', '.join(fit.misfit)}")
    if not _around(fit):
        raise ValueError(f"{what} needs a fit whose parameters are determined; here they are "
                         f"{fit.statements()['parameters']}")


# ------------------------------------------------------------------------------ profile likelihood

@dataclass
class Profile:
    """Profile likelihood of one parameter.

    ``lower``, ``upper`` : where min chi2 over the other parameters is chi2_min + ``delta``; None
    if that is not reached inside the bounds. ``grid``, ``chi2`` : the points that were calculated.
    """

    name: str
    value: float
    level: float
    delta: float
    lower: float | None
    upper: float | None
    grid: np.ndarray
    chi2: np.ndarray
    warnings: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        def side(limit, word):
            return f"not bounded {word}" if limit is None else f"{limit:.6g}"

        text = (f"{self.name} = {self.value:.6g}, {100 * self.level:.4g} % interval: "
                f"{side(self.lower, 'below')} to {side(self.upper, 'above')}")
        return " ".join([text + ".", *self.warnings])


def profile(fit: FitResult, name: str, level: float = 0.68) -> Profile:
    """Interval of one parameter from the profile likelihood.

    The parameter is moved away from the best fit, all others are refitted, and the limit is where
    chi2 has risen by the ``level`` quantile of the chi2 distribution with one degree of freedom
    (0.99 for 68 %). It uses the given sigmas, and stays valid when chi2 is not a parabola. A side
    on which the bound of the parameter is reached first has no limit: the data do not bound it
    there.
    """
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")
    if name not in fit.free:
        raise ValueError(f"{name} is not a free parameter")
    if getattr(fit, "state", "") in ("failed", "unfinished"):
        raise ValueError(f"profile needs an acceptable fit: {fit.statements()['parameters']}")
    j = fit.free.index(name)
    delta = float(chi2_law.ppf(level, 1))
    notes = []
    if getattr(fit, "misfit", None):            # as wide as the errors, which the misfit scales
        factor = (fit.errors[name] / fit.unscaled_errors[name]) ** 2
        if math.isfinite(factor):
            delta *= factor
            notes.append(f"The model misses its data: the rise of chi2 that gives the interval "
                         f"is multiplied by {factor:.3g}, as the error bar is.")
    known = {float(fit.x[j]): (fit.chi2, fit.x)}
    held = np.arange(len(fit.x)) == j

    def excess(value: float) -> float:
        if value not in known:
            near = known[min(known, key=lambda v: abs(v - value))][1].copy()
            near[j] = value
            rest = Held(fit.problem, near, held)
            local = refine(rest, near[~held])
            known[value] = local.chi2, rest.embed(local.x)
        return known[value][0] - fit.chi2 - delta

    limits = [_limit(fit, j, side, excess) for side in (-1, 1)]
    grid = np.array(sorted(known))
    chi2 = np.array([known[v][0] for v in grid])
    if chi2.min() < fit.chi2 - CHI2_TOL * (1 + fit.chi2):
        notes.append(f"A better fit was found on the way (chi2 = {chi2.min():.6g} at {name} = "
                     f"{grid[chi2.argmin()]:.6g}): repeat the fit from there, the "
                     "interval is not valid.")
    return Profile(name, float(fit.x[j]), level, delta, *limits, grid, chi2, notes)


def _limit(fit: FitResult, j: int, side: int, excess) -> float | None:
    """Step outwards until chi2 has risen enough, then find the crossing."""
    problem, best = fit.problem, float(fit.x[j])
    end = float(problem.hi[j] if side > 0 else problem.lo[j])
    step = float(np.sqrt(fit.covariance[j, j]))
    if not np.isfinite(step) or step <= 0:
        width = problem.hi[j] - problem.lo[j]
        step = 0.02 * width if np.isfinite(width) else 0.02 * (abs(best) or 1.0)
    inside = best
    for _ in range(60):
        outside = inside + side * step
        if (outside - end) * side >= 0:
            outside = end
        if outside == inside or not np.isfinite(outside):
            return None
        if excess(outside) > 0:
            return float(brentq(excess, inside, outside, xtol=1e-4 * abs(outside - best),
                                rtol=1e-12))
        if outside == end:
            return None
        inside, step = outside, 1.5 * step
    return None


# ------------------------------------------------------------------------------ simulated data

@dataclass
class Samples:
    """Parameters of refits to resampled data, one row of ``values`` per successful refit."""

    names: list[str]
    values: np.ndarray
    failed: int

    @property
    def errors(self) -> dict[str, float]:
        """Standard deviation of each parameter."""
        return dict(zip(self.names, np.std(self.values, axis=0, ddof=1).tolist()))

    @property
    def covariance(self) -> np.ndarray:
        return np.atleast_2d(np.cov(self.values.T))

    def interval(self, name: str, level: float = 0.68) -> tuple[float, float]:
        """Central interval from the quantiles."""
        column = self.values[:, self.names.index(name)]
        lo, hi = np.quantile(column, [(1 - level) / 2, (1 + level) / 2])
        return float(lo), float(hi)


def _refits(fit: FitResult, noise) -> tuple[list, int]:
    """Refit data = best fit + noise (in units of sigma) for every row; (problem, solution)
    pairs."""
    r = fit.problem.residual(fit.x, fit.match)
    done, failed = [], 0
    for row in noise:
        if hasattr(fit.problem, "simulated"):           # knows where the noise enters
            problem = fit.problem.simulated(fit.x, fit.match, row)
        else:
            problem = fit.problem.shifted(-r - row)     # r + delta = -noise at the best fit
        try:
            done.append((problem, refine(problem, fit.x)))
        except ValueError as error:
            failed += 1
            log.info("refit failed: %s", error)
    if len(done) < 2:
        raise ValueError("fewer than two refits succeeded")
    return done, failed


def bootstrap(fit: FitResult, n: int = 200, kind: str = "parametric", seed: int = 0) -> Samples:
    """Scatter of the parameters over ``n`` refits to artificial data.

    ``"parametric"``: best fit plus Gaussian noise with the given sigmas. ``"residual"``: best fit
    plus weighted residuals drawn with replacement, centred and multiplied by sqrt(n/dof) to make
    up for the fitted parameters; this uses the actual scatter, so the sigmas matter only as
    relative weights, and it needs dof > 0 and enough data to be useful. A level that is alone with
    its fitted shift has no residual: none is drawn from it or for it.
    """
    _need_determined(fit, "bootstrap")
    rng = np.random.default_rng(seed)
    if kind == "parametric":
        noise = rng.normal(size=(n, fit.problem.n_data))
    elif kind == "residual":
        if fit.dof <= 0:
            raise ValueError("the residual bootstrap needs dof > 0: a perfect fit has no residuals")
        kept = np.delete(np.arange(fit.problem.n_data), fit.problem.idle_rows)
        r = fit.problem.residual(fit.x, fit.match)
        if hasattr(fit.problem, "of_numbers"):      # one residual for a number at several places
            r = fit.problem.of_numbers(r)
        r = r[kept]
        pool = (r - r.mean()) * math.sqrt(fit.n_data / fit.dof)
        noise = np.zeros((n, fit.problem.n_data))
        noise[:, kept] = rng.choice(pool, size=(n, len(kept)))
    else:
        raise ValueError("kind must be 'parametric' or 'residual'")
    done, failed = _refits(fit, noise)
    return Samples(fit.free, np.array([local.x for _, local in done]), failed)


@dataclass
class LeaveOneOut:
    """``errors[i]`` : calculated - observed for datum i when it is left out of the fit, in its own
    units; nan if the others do not determine it. ``rms`` over the energies (level fit) or all data.
    ``values`` : parameters of each reduced fit."""

    labels: list[str]
    errors: np.ndarray
    rms: float
    values: np.ndarray
    warnings: list[str]


def leave_one_out(fit: FitResult) -> LeaveOneOut:
    """Refit without each datum in turn and predict it.

    Refused if the reduced problem has fewer data than unknowns; a data fit with one solution is
    accepted also where its model misses data. A datum without which the
    parameters are undetermined gets nan and a warning, because its prediction is arbitrary.
    A level is left out together with its g values.
    """
    if getattr(fit, "state", "") not in ("single", "local"):  # also where the model misses data
        _need_determined(fit, "leave_one_out")
    if fit.dof < 1:
        raise ValueError("leave_one_out needs dof >= 1: without one datum the fit is "
                         "under-determined")
    problem = fit.problem
    errors, values, notes = [], [], []
    for i, label in enumerate(problem.labels):
        reduced = problem.without(i)
        local = refine(reduced, fit.x)
        values.append(local.x)
        jacobian = reduced.jacobian(local.x, local.match)
        spare = reduced.n_data - reduced.n_offsets - len(fit.x)
        if spare < 0 or len(scaled_svd(jacobian)[3]):
            errors.append(np.nan)
            notes.append(f"Without {label} the parameters are not determined.")
            continue
        errors.append(problem.prediction_error(i, local.x, fit.match) * problem.units[i])
    errors = np.array(errors)
    if hasattr(problem, "energies"):
        used = errors[:len(problem.energies)]
    else:                                           # without the zeros that a form sets
        used = np.delete(errors, getattr(problem, "idle_rows", []))
    used = used[np.isfinite(used)]
    rms = float(np.sqrt(np.mean(used**2))) if len(used) else np.nan
    return LeaveOneOut(list(problem.labels), errors, rms, np.array(values), notes)


@dataclass
class Coverage:
    """Result of :func:`coverage`; arrays in the order of ``names``.

    ``fraction`` : how often value +- z error contained the truth. ``binomial`` : its standard
    error if the true coverage is ``level``. ``scatter_ratio`` : standard deviation of the refitted
    values divided by the Cramer-Rao bound. ``n`` : number of refits that count.
    """

    names: list[str]
    level: float
    fraction: np.ndarray
    binomial: float
    scatter_ratio: np.ndarray
    n: int
    failed: int


def coverage(fit: FitResult, n: int = 300, level: float = 0.68, seed: int = 0) -> Coverage:
    """Test the error bars: simulate data at the best fit with the given sigmas, refit, count.

    Each refit reports its own covariance, as a real fit would, and no error (a miss) for a
    parameter that ends at a bound. Errors that the sigmas do not describe are not simulated, such
    as that of a measured ground level with ``offset="ground"``. A fraction near ``level`` and a
    scatter ratio near 1 mean that the linear error bars are right for this problem and that the
    fit uses all the information in the data (Cramer-Rao bound, manual section "How good the
    uncertainties can be").
    """
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")
    _need_determined(fit, "coverage")
    if not np.all(np.isfinite(fit.covariance)):
        raise ValueError("coverage needs a fit without parameters at their bounds")
    rng = np.random.default_rng(seed)
    done, failed = _refits(fit, rng.normal(size=(n, fit.problem.n_data)))
    values = np.array([local.x for _, local in done])
    errors = np.array([np.sqrt(np.diag(_covariance(p, s, fit.dof))) for p, s in done])
    # no error bar (nan) counts as a miss
    hit = np.abs(values - fit.x) <= norm.ppf((1 + level) / 2) * np.nan_to_num(errors, nan=-1.0)
    bound = np.sqrt(np.diag(fit.covariance))
    return Coverage(fit.free, level, hit.mean(axis=0), math.sqrt(level * (1 - level) / len(done)),
                    values.std(axis=0, ddof=1) / bound, len(done), failed)


def _covariance(problem: Problem, local, dof: int) -> np.ndarray:
    jacobian = problem.jacobian(local.x, local.match)
    r = problem.residual(local.x, local.match)
    return covariance_matrix(jacobian, dof, _at_bound(problem, local.x, jacobian, r))


# ------------------------------------------------------------------------------ MCMC

@dataclass
class Chain:
    """Samples of :func:`mcmc` after burn-in, shape (steps, walkers, parameters).

    ``rhat`` : split R-hat between the walkers per parameter (optimistic, see :func:`mcmc`);
    ``autocorrelation`` : integrated autocorrelation time in
        steps;
    ``converged`` : rhat < 1.05 and more than 50 autocorrelation times for every parameter.
    """

    names: list[str]
    samples: np.ndarray
    chi2: np.ndarray
    acceptance: float
    rhat: np.ndarray
    autocorrelation: np.ndarray
    warnings: list[str]

    @property
    def flat(self) -> np.ndarray:
        """All samples, shape (steps * walkers, parameters)."""
        return self.samples.reshape(-1, self.samples.shape[2])

    @property
    def errors(self) -> dict[str, float]:
        return dict(zip(self.names, self.flat.std(axis=0).tolist()))

    @property
    def covariance(self) -> np.ndarray:
        return np.atleast_2d(np.cov(self.flat.T))

    @property
    def converged(self) -> bool:
        return bool(np.all(self.rhat < 1.05)
                    and np.all(len(self.samples) > 50 * self.autocorrelation))

    def interval(self, name: str, level: float = 0.68) -> tuple[float, float]:
        """Central credible interval."""
        column = self.flat[:, self.names.index(name)]
        lo, hi = np.quantile(column, [(1 - level) / 2, (1 + level) / 2])
        return float(lo), float(hi)


def mcmc(fit: FitResult, steps: int = 2000, walkers: int | None = None, burn: int | None = None,
         seed: int = 0) -> Chain:
    """Sample exp(-chi2/2) inside the bounds (flat prior) with the affine-invariant ensemble
    sampler.

    J. Goodman and J. Weare, Commun. Appl. Math. Comput. Sci. 5, 65 (2010),
    10.2140/camcos.2010.5.65: stretch moves with density 1/sqrt(z) on [1/2, 2], the two halves of
    the ensemble in turn. The level assignment is that of the best fit. ``walkers``: default
    max(4 p, 16); ``burn``: steps discarded first, default steps // 4 (in addition to ``steps``).

    The walkers of one ensemble move by each other's positions, so they are not independent chains
    and R-hat between them is optimistic; for a real test compare runs with different ``seed``. All
    walkers start around the best fit: other minima are not sampled.
    """
    p = len(fit.x)
    walkers = max(4 * p, 16) if walkers is None else walkers
    if walkers < 2 * p or walkers < 4 or walkers % 2:
        raise ValueError("walkers must be even, at least 4 and at least twice the "
                         "number of parameters")
    if steps < 8:
        raise ValueError("steps must be at least 8")
    burn = steps // 4 if burn is None else burn
    rng = np.random.default_rng(seed)
    problem = fit.problem

    def chi2_of(points):
        out = np.full(len(points), np.inf)
        ok = np.all((points >= problem.lo) & (points <= problem.hi), axis=1)
        if ok.any():
            out[ok] = problem.batch_chi2(points[ok], fit.match)
        return out

    x = _first_walkers(fit, walkers, rng)
    chi2 = chi2_of(x)
    kept, kept_chi2, accepted = np.empty((steps, walkers, p)), np.empty((steps, walkers)), 0
    half = walkers // 2
    halves = np.arange(half), np.arange(half, walkers)
    for step in range(-burn, steps):
        for mine, others in (halves, halves[::-1]):
            z = (1 + rng.random(half)) ** 2 / 2             # density ~ 1/sqrt(z) on [1/2, 2]
            partner = x[rng.choice(others, half)]
            trial = partner + z[:, None] * (x[mine] - partner)
            value = chi2_of(trial)
            log_ratio = (p - 1) * np.log(z) - (value - chi2[mine]) / 2
            take = np.log(rng.random(half)) < log_ratio
            x[mine[take]], chi2[mine[take]] = trial[take], value[take]
            accepted += int(take.sum()) if step >= 0 else 0
        if step >= 0:
            kept[step], kept_chi2[step] = x, chi2
    chain = Chain(fit.free, kept, kept_chi2, accepted / (steps * walkers), _split_rhat(kept),
                  _autocorrelation(kept), [])
    if not chain.converged:
        chain.warnings.append(
            f"The chain has not converged (R-hat up to {chain.rhat.max():.3f}, {steps} steps for "
            f"an autocorrelation time of {chain.autocorrelation.max():.0f}): run more steps.")
    if getattr(fit, "misfit", None):
        chain.warnings.append("The model misses its data: the samples are those of the plain chi2, "
                              "so their spread is not enlarged for that as the error bars are.")
    if (fit.state in ("open", "failed", "unfinished") if getattr(fit, "state", "")
            else not fit.determined):
        chain.warnings.append("The data do not determine all parameters: the spread along the open "
                              "combinations is set by the bounds, not by the data.")
    for text in chain.warnings:
        log.warning(text)
    return chain


def _first_walkers(fit: FitResult, walkers: int, rng) -> np.ndarray:
    """Walkers around the best fit, spread like the covariance where it exists."""
    problem, p = fit.problem, len(fit.x)
    if np.all(np.isfinite(fit.covariance)):
        cloud = rng.multivariate_normal(np.zeros(p), fit.covariance, walkers, method="eigh")
    else:
        width = problem.hi - problem.lo
        size = np.where(np.isfinite(width), 1e-3 * width, 1e-3 * np.maximum(np.abs(fit.x), 1.0))
        cloud = rng.normal(size=(walkers, p)) * size
    x = fit.x + cloud
    # reflect at the bounds, then clip what is still outside
    x = np.where(x < problem.lo, 2 * problem.lo - x, x)
    x = np.where(x > problem.hi, 2 * problem.hi - x, x)
    return np.clip(x, problem.lo, problem.hi)


def _split_rhat(samples: np.ndarray) -> np.ndarray:
    """Gelman-Rubin R-hat with every walker cut into two chains."""
    n = len(samples) // 2
    chains = np.concatenate([samples[:n], samples[-n:]], axis=1)      # (n, 2 walkers, p)
    within = chains.var(axis=0, ddof=1).mean(axis=0)
    between = n * chains.mean(axis=0).var(axis=0, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(within > 0, np.sqrt((n - 1) / n + between / (n * within)), np.inf)


def _autocorrelation(samples: np.ndarray, window: float = 5.0) -> np.ndarray:
    """Integrated autocorrelation time tau = 1 + 2 sum_t rho(t), averaged over the walkers.

    The sum stops at the first t >= ``window`` * tau(t) (A. Sokal, in *Functional Integration*,
    1997, 10.1007/978-1-4899-0319-8_6).
    """
    n = len(samples)
    x = samples - samples.mean(axis=0)
    f = np.fft.rfft(x, 2 * n, axis=0)
    acf = np.fft.irfft(np.abs(f) ** 2, axis=0)[:n].mean(axis=1)       # (n, p)
    out = []
    for column in acf.T:
        if column[0] <= 0:
            out.append(np.inf)
            continue
        tau = 2 * np.cumsum(column / column[0]) - 1
        stop = np.flatnonzero(np.arange(n) >= window * tau)
        out.append(float(tau[stop[0] if len(stop) else -1]))
    return np.array(out)
