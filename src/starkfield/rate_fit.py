# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""A measured rate (or width) against temperature as a sum of named processes, :func:`fit_rates`.
"""
from __future__ import annotations

import itertools
import logging

import numpy as np
from scipy.optimize import brentq, minimize_scalar, nnls
from scipy.stats import chi2 as chi2_law

from .constants import C_SI, H_SI, K_B

__all__ = ["fit_rates", "RateFit"]

log = logging.getLogger(__name__)

_HC = H_SI * 100 * C_SI                                          # joule per cm^-1


# ---------------------------------------------------------------- measured rates

def _process(spec) -> tuple[str, str, float | None]:
    """(kind, name, its number) of one entry of ``processes``."""
    kind, value = (spec, None) if isinstance(spec, str) else spec
    if kind in ("constant", "linear") and value is None:
        return kind, kind, None
    if kind == "orbach" and value is None:
        return kind, "orbach", None
    if kind in ("direct", "power", "orbach") and value is not None and 0 < value < np.inf:
        name = {"direct": f"direct {value:g} GHz", "power": f"T^{value:g}",
                "orbach": f"orbach {value:g} cm^-1"}[kind]
        return kind, name, float(value)
    raise ValueError(f"unknown process {spec!r}; use 'constant', 'linear', ('direct', GHz), "
                     "('power', n), ('orbach', cm^-1) or 'orbach'")


def _shape(kind: str, value, T: np.ndarray, gap: float | None) -> np.ndarray:
    if kind == "constant":
        return np.ones_like(T)
    if kind == "linear":
        return T.copy()
    if kind == "power":
        return T**value
    with np.errstate(over="ignore", divide="ignore"):
        if kind == "direct":
            return 1 / np.tanh(H_SI * value * 1e9 / (2 * K_B * _HC) / T)
        return 1 / np.expm1((gap if value is None else value) / (K_B * T))


class RateFit:
    """A measured rate against temperature as a sum of processes (:func:`fit_rates`).

    amplitudes : {process: value}, in the unit of the rate (per K for "linear", per K^n for
    "T^n"; for "direct" and "orbach" the amplitude times coth or 1/(exp - 1)). errors :
    standard errors of the processes that the data show. limits : 95 % upper limits of those
    they do not show. gap, gap_error : the fitted Orbach energy, cm^-1. chi2, dof.

    A process counts as shown if noise alone would be taken for it in 5 % of cases at most. One
    that is absent and passes has errors that cover 0 less often than they say (it passed because
    it came out large), and for a process weak against the noise the linearised errors are too
    small. With a fitted energy the error of the Orbach amplitude holds for its logarithm, as
    error/amplitude: as plus and minus on the amplitude itself it covers 93 to 94 % of 95.
    """

    def __init__(self, T, rate, error, processes):
        T, rate, error = (np.asarray(x, float) for x in (T, rate, error))
        if not (T.ndim == 1 and T.shape == rate.shape == error.shape):
            raise ValueError("T, rate and error must be lists of the same length")
        if not (np.isfinite(T).all() and np.isfinite(rate).all() and (T > 0).all()):
            raise ValueError("T (K, above 0) and rate must be finite numbers")
        if not (np.isfinite(error).all() and (error > 0).all()):
            raise ValueError("every rate needs its error, above 0")
        self._processes = [_process(p) for p in processes]
        names = [name for _, name, _ in self._processes]
        if not names or len(set(names)) != len(names):
            raise ValueError("name each process once")
        self._fitted = "orbach" in names
        n_par = len(names) + self._fitted
        if len(T) < n_par:
            raise ValueError(f"{len(T)} points do not fix {n_par} parameters")
        self._T, self._y = T, rate / error
        self._error = error
        self.dof = len(T) - n_par
        self._gaps = (np.geomspace(0.5 * K_B * T.min(), 40 * K_B * T.max(), 200)
                      if self._fitted else None)
        everything = np.arange(len(names))
        self.gap, self.chi2 = self._best(everything, self._y)
        M = self._matrix(self.gap)
        a = _solve(M, self._y)[0]
        self.amplitudes = dict(zip(names, a.tolist()))
        errors, self.gap_error = self._covariance(M, a)
        self.errors, self.limits = {}, {}
        for i, name in enumerate(names):
            without = self._best(np.delete(everything, i), self._y)[1] if len(names) > 1 else \
                float(self._y @ self._y)
            searched = self._fitted and name == "orbach"
            step = self._searched_step(i) if searched else chi2_law.ppf(0.90, 1)
            if without - self.chi2 > step:                        # one-sided 95 %
                self.errors[name] = errors[i]
            else:
                self.limits[name] = self._limit(i, a[i])
        if self.gap_error is not None and "orbach" in self.limits:
            self.gap_error = np.inf
        if self.dof > 0 and chi2_law.sf(self.chi2, self.dof) < 0.01:
            log.warning("these processes do not describe the data (chi2 = %.3g for %d degrees "
                        "of freedom): the errors and limits mean little", self.chi2, self.dof)

    def _matrix(self, gap) -> np.ndarray:
        if gap is None and self._fitted:                 # the Orbach column is not used
            gap = float(self._gaps[0])
        columns = [_shape(kind, value, self._T, gap) for kind, _, value in self._processes]
        return np.array(columns).T / self._error[:, None]

    def _best(self, keep: np.ndarray, y: np.ndarray) -> tuple[float | None, float]:
        """(gap, chi2) of the best fit of y with the processes ``keep``."""
        def chi2(gap):
            return _solve(self._matrix(gap)[:, keep], y)[1]

        if not self._fitted or not any(self._processes[i][1] == "orbach" for i in keep):
            return None, chi2(None)
        values = [chi2(g) for g in self._gaps]
        i = int(np.argmin(values))
        ends = self._gaps[max(i - 1, 0)], self._gaps[min(i + 1, len(self._gaps) - 1)]
        found = minimize_scalar(chi2, bounds=ends, method="bounded",
                                options={"xatol": 1e-8 * ends[1]})
        if found.fun < values[i]:
            return float(found.x), float(found.fun)
        return float(self._gaps[i]), float(values[i])

    def _searched_step(self, i: int) -> float:
        """The rise of chi2 that noise alone beats in 5 % of cases, for the process i whose energy
        is searched: it may take whichever of many shapes suits the noise best, so the step for
        one fixed shape (2.71) lets through about one false process in four. Drawn: the largest
        of max(0, noise . shape)^2 over the energies, each shape taken free of the other
        processes (their amplitudes away from 0) and of unit length; the draws are the same at
        every call."""
        columns = np.array([self._matrix(g)[:, i] for g in self._gaps]).T
        U, s = np.linalg.svd(np.delete(self._matrix(None), i, axis=1), full_matrices=False)[:2]
        U = U[:, s > 1e-10 * s.max(initial=0)]
        columns = columns[:, np.linalg.norm(columns, axis=0) > 0]
        columns = columns / np.linalg.norm(columns, axis=0)
        rest = columns - U @ (U.T @ columns)
        length = np.linalg.norm(rest, axis=0)
        rest = rest[:, length > 1e-6] / length[length > 1e-6]
        noise = np.random.default_rng(0).standard_normal((10000, len(self._T)))
        return float(np.quantile(np.max(noise @ rest, axis=1, initial=0.0) ** 2, 0.95))

    def _covariance(self, M, a) -> tuple[np.ndarray, float | None]:
        """Standard errors (linearised) of the amplitudes above 0 and of the fitted gap."""
        active = np.flatnonzero(a > 0)
        J = M[:, active]
        names = [name for _, name, _ in self._processes]
        gap_column = self._fitted and names.index("orbach") in active
        if gap_column:
            i = names.index("orbach")
            h = 1e-6 * self.gap
            slope = (self._matrix(self.gap + h)[:, i] - self._matrix(self.gap - h)[:, i]) / (2 * h)
            J = np.column_stack([J, a[i] * slope])
        errors = np.full(len(a), np.inf)
        norm = np.linalg.norm(J, axis=0)
        gap_error = np.inf if self._fitted else None
        if len(norm) and (norm > 0).all():
            s, vt = np.linalg.svd(J / norm, full_matrices=False)[1:]
            if s[-1] > 1e-10 * s[0]:
                sigma = np.sqrt(np.sum((vt.T / s) ** 2, axis=1)) / norm
                errors[active] = sigma[:len(active)]
                if gap_column:
                    gap_error = float(sigma[-1])
        return errors, gap_error

    def _limit(self, i: int, start: float) -> float:
        """Amplitude of process i at which the best chi2 has risen by the 95 % step."""
        if self._processes[i][1] == "orbach" and self._fitted:
            return np.inf                                   # nothing says where its step is
        column = self._matrix(self.gap)[:, i]
        norm = np.linalg.norm(column)
        if norm == 0:
            return np.inf
        keep = np.delete(np.arange(len(self._processes)), i)

        def excess(v):
            y = self._y - v * column
            rest = self._best(keep, y)[1] if len(keep) else float(y @ y)
            return rest - self.chi2 - chi2_law.ppf(0.90, 1)

        return _crossing(excess, start, 1 / norm)

    def _ends(self, shapes: np.ndarray, gap, limit: float) -> tuple[np.ndarray, np.ndarray]:
        """Lowest and highest shapes @ a (one row per temperature) over a >= 0, chi2 <= limit.

        A linear function over this set has its extremes where some amplitudes are 0 and the
        others, a set with independent columns, are free but for chi2; there it has a closed
        form. All sets are tried (there are few processes).
        """
        M = self._matrix(gap)
        norm = np.linalg.norm(M, axis=0)
        seen = norm > 0
        unseen = ~seen & (shapes > 0).any(axis=0)           # no point says anything of it
        M, phi = M[:, seen] / norm[seen], shapes[:, seen] / norm[seen]
        high = np.where((shapes[:, unseen] > 0).any(axis=1), np.inf, -np.inf)
        low = np.full(len(shapes), np.inf)
        for size in range(M.shape[1] + 1):
            for support in map(list, itertools.combinations(range(M.shape[1]), size)):
                U, s, Vt = np.linalg.svd(M[:, support], full_matrices=False)
                if size and s[-1] <= 1e-10 * s[0]:
                    continue
                along = U.T @ self._y
                room = limit - np.sum((self._y - U @ along) ** 2)
                if room < 0:
                    continue
                best = Vt.T @ (along / s)
                w = phi[:, support] @ Vt.T / s
                spread = np.linalg.norm(w, axis=1)
                move = (w / np.where(spread > 0, spread, 1)[:, None] / s) @ Vt * np.sqrt(room)
                for sign in (-1, 1):
                    a = best + sign * move
                    value = phi[:, support] @ best + sign * np.sqrt(room) * spread
                    valid = (a >= -1e-9 * np.abs(a).max(initial=0)).all(axis=1)
                    low = np.where(valid, np.minimum(low, value), low)
                    high = np.where(valid, np.maximum(high, value), high)
        return low, high

    def _gap_range(self, limit: float) -> np.ndarray:
        """Orbach energies from end to end of where chi2 is below ``limit``: good data fix the
        energy much more finely than the grid of trial energies, which only finds the region."""
        def excess(gap):
            return _solve(self._matrix(gap), self._y)[1] - limit

        inside = [self.gap] + [float(g) for g in self._gaps if excess(g) <= 0]
        ends = []
        for gap, sign, last in ((min(inside), -1, self._gaps[0]), (max(inside), 1, self._gaps[-1])):
            step = 1e-4 * gap
            while sign * (last - gap) > 0:
                beyond = gap + sign * min(step, sign * (last - gap))
                if excess(beyond) > 0:
                    gap = brentq(excess, gap, beyond, xtol=1e-10 * gap)
                    break
                gap, step = beyond, 2 * step
            ends.append(gap)
        # fine steps, since below the data the rate goes as exp(-energy / kT); even and logarithmic
        # ones, since a poorly fixed energy goes down to a small part of its value
        return np.r_[np.linspace(*ends, 200), np.geomspace(*ends, 200), self.gap]

    def predict(self, T):
        """(value, low, high) of the rate at T (K). The band holds every sum of the processes
        with amplitudes in the joint 95 % region, so that it holds the truth in at least 95 % of
        cases and a process the data do not show widens it where it could act. It cannot hold
        processes that were not named. An Orbach process with a fitted energy that the data do not
        show leaves no upper end above the data."""
        T = np.asarray(T, float)
        if not (np.isfinite(T).all() and (T > 0).all()):
            raise ValueError("T must be above 0 K")
        t = T.ravel()
        if T.max(initial=0) > self._T.max():
            named = {value for kind, _, value in self._processes if kind == "power"}
            missing = [f"T^{n}" for n in (5, 7, 9) if n not in named]
            if missing:
                log.warning("above %g K, the highest temperature of the data, processes that "
                            "were not named may act (Raman %s for a spin); the band does not "
                            "hold them", self._T.max(), ", ".join(missing))

        def shapes(gap):
            return np.array([_shape(k, v, t, gap) for k, _, v in self._processes]).T

        limit = self.chi2 + chi2_law.ppf(0.95, len(self._processes) + self._fitted)
        gaps = self._gap_range(limit) if self._fitted else [self.gap]
        value = shapes(self.gap) @ np.array(list(self.amplitudes.values()))
        low, high = value.copy(), value.copy()
        for gap in gaps:
            ends = self._ends(shapes(gap), gap, limit)
            low, high = np.minimum(low, ends[0]), np.maximum(high, ends[1])
        if self._fitted and "orbach" in self.limits:
            high[t > self._T.max()] = np.inf
        value, low, high = (x.reshape(T.shape) for x in (value, low, high))
        return value[()], low[()], high[()]

    def __str__(self) -> str:
        lines = []
        for name, value in self.amplitudes.items():
            if name in self.limits:
                lines.append(f"{name:<22s} not shown, below {self.limits[name]:.3g} (95 %)")
            else:
                lines.append(f"{name:<22s} {value:.4g} +- {self.errors[name]:.2g}")
        if self.gap is not None and "orbach" not in self.limits:
            lines.append(f"{'orbach energy':<22s} {self.gap:.4g} +- {self.gap_error:.2g} cm^-1")
        lines.append(f"chi2 = {self.chi2:.3g} for {self.dof} degrees of freedom")
        return "\n".join(lines)


def _solve(M: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """(a >= 0 that minimise |M a - y|^2, that minimum); the columns may differ in size."""
    norm = np.linalg.norm(M, axis=0)
    norm[norm == 0] = 1.0
    z = nnls(M / norm, y, maxiter=1000)[0]
    return z / norm, float(np.sum((M / norm @ z - y) ** 2))


def _crossing(excess, start: float, step: float) -> float:
    """The v above ``start`` where the rising ``excess`` crosses 0; inf if it does not."""
    low, high = start, start + step
    for _ in range(100):
        if excess(high) > 0:
            return float(brentq(excess, low, high, xtol=1e-10 * step, rtol=1e-10))
        low, high, step = high, high + 2 * step, 2 * step
    return np.inf


def fit_rates(T, rate, error, processes) -> RateFit:
    """Weighted fit of a rate (1/s), or of a width in any unit, as a sum of processes with
    amplitudes that are not negative.

    T : temperatures, K. rate, error : the measured values and their standard errors.
    processes : any of "constant", "linear" (in T), ("direct", nu in GHz) for coth(h nu / 2kT),
    ("power", n) for T^n, ("orbach", D in cm^-1) for 1/(exp(D/kT) - 1), or "orbach" with D
    fitted.

    >>> T = np.linspace(2, 10, 9)
    >>> fit = fit_rates(T, 3 + 0.5 * T, 0.1 * np.ones(9), ["constant", "linear", ("power", 9)])
    >>> round(fit.amplitudes["linear"], 6), list(fit.limits)
    (0.5, ['T^9'])
    """
    return RateFit(T, rate, error, processes)
