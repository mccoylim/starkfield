# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Least-squares fit of any model: susceptibility, spectra, g values, point charges, joint data
sets.

>>> import numpy as np
>>> t = np.array([0.0, 1.0, 2.0, 3.0])
>>> y = np.array([5.0, 3.1, 1.8, 1.1])
>>> def decay(p):
...     return (p["A"] * np.exp(-t / p["tau"]) - y) / 0.1
>>> result = fit(decay, ["A", "tau"], start={"A": 4.0, "tau": 1.0}, bounds={"tau": (0.1, 50.0)})
>>> result.dof, round(result.values["tau"], 1)
(2, 2.0)
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np

from ..hyperfine import _say_once
from ._core import Problem, search
from .result import FitResult, analyse

__all__ = ["fit", "joint", "FitResult"]

Residual = Callable[[dict], np.ndarray]


class _GeneralProblem(Problem):
    """r(x) = residual(params) + delta, restricted to the data in ``keep``."""

    def __init__(self, residual: Residual, names, lo, hi, jac, n_offsets: int, n_total: int):
        self.function, self.names, self.lo, self.hi, self.jac = residual, names, lo, hi, jac
        self.n_offsets = n_offsets
        self.delta, self.keep = np.zeros(n_total), np.arange(n_total)
        self._describe()

    def _describe(self) -> None:
        self.units = np.ones(len(self.keep))
        self.labels = [f"datum {i}" for i in self.keep]

    def residual(self, x, match=None):
        r = np.asarray(self.function(self.all_params(x)), float)
        if r.shape != self.delta.shape:
            raise ValueError(f"the residual must keep its shape {self.delta.shape}, got {r.shape}")
        if not np.all(np.isfinite(r)):
            raise ValueError(f"the residual is not finite at {self.all_params(x)}")
        return (r + self.delta)[self.keep]

    def jacobian(self, x, match=None):
        if self.jac is None:
            return super().jacobian(x)
        j = np.asarray(self.jac(self.all_params(x)), float)
        if j.shape != (len(self.delta), len(x)):
            raise ValueError(f"jac must return shape {(len(self.delta), len(x))}, got {j.shape}")
        return j[self.keep]

    def shifted(self, delta):
        new = self._copy()
        new.delta = self.delta.copy()
        new.delta[self.keep] += delta
        return new

    def without(self, i):
        new = self._copy()
        new.keep = np.delete(self.keep, i)
        new._describe()
        return new

    def _copy(self):
        new = object.__new__(type(self))
        new.__dict__ = dict(self.__dict__)
        return new

    def prediction_error(self, i, x, match=None):
        if self.n_offsets:
            raise ValueError("leave-one-out needs the shifts as explicit parameters")
        return super().prediction_error(i, x, match)

    def sets(self, r):
        slices = getattr(self.function, "slices", None)
        if slices is None:
            return {}
        full = np.zeros(len(self.delta))
        full[self.keep] = r**2
        present = np.isin(np.arange(len(full)), self.keep)
        return {n: (float(full[s].sum()), int(present[s].sum())) for n, s in slices.items()}


class _Joint:
    """Several residual functions of the same parameters, one after the other."""

    def __init__(self, parts: dict[str, Residual]):
        self.parts = parts
        self.n_offsets = sum(getattr(p, "n_offsets", 0) for p in parts.values())
        self.slices: dict[str, slice] = {}

    def __call__(self, params: dict) -> np.ndarray:
        values = [np.ravel(np.asarray(p(params), float)) for p in self.parts.values()]
        ends = np.cumsum([0, *map(len, values)])
        self.slices = {n: slice(int(a), int(b)) for n, a, b in zip(self.parts, ends, ends[1:])}
        return np.concatenate(values)


def joint(*residuals: Residual, **named: Residual) -> Residual:
    """One residual function from several data sets that share parameters.

    ``joint(levels=level_fit, chi=chi_residual)``; the chi2 of each set is in ``result.sets``. A
    :class:`~starkfield.fit.levels.LevelFit` can be used directly. Each residual must already be
    divided by its sigma, which sets the relative weight of the data sets.
    """
    parts = {f"set {i + 1}": r for i, r in enumerate(residuals)} | named
    if not parts:
        raise ValueError("no residual function given")
    return _Joint(parts)


@_say_once()
def fit(residual: Residual, names: Sequence[str], start: Mapping[str, float],
        bounds: Mapping[str, tuple[float, float]] | None = None, method: str = "lm",
        jac: Callable[[dict], np.ndarray] | None = None, seed: int = 0, n_starts: int = 50,
        n_offsets: int | None = None, callback: Callable | None = None,
        max_seconds: float | None = None, workers: int = 1, **options) -> FitResult:
    """Minimise sum r^2 for a weighted residual r = residual(params) = (calculated -
    observed)/sigma.

    names : parameters to fit; ``params`` is a dict with these names. start : start value of each.
    bounds : name -> (lo, hi); missing ones are unbounded, which only "lm" allows.
    method, seed, n_starts, callback, max_seconds, workers, options : as in
        :meth:`starkfield.fit.levels.LevelFit.fit`, without "stages". With ``workers`` > 1 the
        residual must be a function (or object of a class) at the top level of a module.
    jac : function returning d r_i / d parameter_j, shape (n, p); default: central differences.
    n_offsets : number of parameters that ``residual`` eliminates internally (scale factors,
        backgrounds). They reduce dof. Default: the attribute ``residual.n_offsets``, or 0.
    """
    names = list(names)
    if not names or len(set(names)) < len(names):
        raise ValueError("names must be a list of different parameter names")
    if set(start) != set(names):
        raise ValueError("start must give a value for each of: " + ", ".join(names))
    bounds = dict(bounds or {})
    if unknown := set(bounds) - set(names):
        raise ValueError(f"bounds for unknown parameters: {', '.join(sorted(unknown))}")
    if method == "stages":
        raise ValueError("method='stages' is for level fits")
    lo, hi = np.array([bounds.get(n, (-np.inf, np.inf)) for n in names], float).T
    x0 = np.array([start[n] for n in names], float)
    if not np.all(lo < hi) or not np.all((lo <= x0) & (x0 <= hi)):
        raise ValueError("bounds need lo < hi with the start inside")
    first = np.asarray(residual(dict(zip(names, map(float, x0)))), float)
    if first.ndim != 1 or not len(first):
        raise ValueError("the residual must be a one-dimensional, non-empty array")
    if n_offsets is None:
        n_offsets = getattr(residual, "n_offsets", 0)
    problem = _GeneralProblem(residual, names, lo, hi, jac, n_offsets, len(first))
    return analyse(problem, search(problem, method, x0, seed, n_starts, callback,
                                   max_seconds=max_seconds, workers=workers, **options))
