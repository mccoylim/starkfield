# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
r"""The result of a fit and its statistics (manual, section "How good the uncertainties can be").

With J = dr/dx of the weighted residuals r = (calculated - observed)/sigma at the solution,

    covariance = (J^T J)^-1,    dof = data - free parameters - fitted shifts.

The covariance rests on the sigmas that were given and is never scaled. If dof < 0 or J^T J is
singular there are no error bars; the result then names the combinations of parameters that the
data leave open.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ._core import CHI2_TOL, Local, Minimum, Problem, Search

__all__ = ["FitResult", "Identifiability", "Optimality"]

#: Relative singular value of the column-scaled Jacobian below which a direction is undetermined.
RANK_TOL = 1e-6
MORE_STARTS = "more starts (n_starts) may find a better one."
_ZERO = {"ground": "from the lowest calculated level", "common": "one fitted shift",
         "multiplet": "one fitted shift per multiplet", None: "absolute energies"}


@dataclass
class Identifiability:
    """Which parameters the data determine, to first order at the solution.

    ``singular_values`` : of J with columns scaled to length 1, divided by the largest one.
    ``undetermined`` : combinations {parameter: relative change} that change no datum to first
    order.
    ``acts`` : for each of them, whether a larger step does change the data (as at B44 = 0 when the
    levels depend on B44^2).
    ``advice`` : what would determine them ("" if nothing is missing).
    ``nonlinear`` : parameters that do have a slope, with an error within their range, but whose
    effect over that error is far from what the slope predicts.
    """

    singular_values: np.ndarray
    undetermined: list[dict[str, float]]
    acts: list[bool] = field(default_factory=list)
    advice: str = ""
    nonlinear: list[str] = field(default_factory=list)

    def sentences(self) -> list[str]:
        """The undetermined combinations in words."""
        out = []
        for combination, acts in zip(self.undetermined, self.acts):
            if len(combination) == 1:
                name = next(iter(combination))
                if acts and name in self.nonlinear:
                    out.append(f"The errors of {name} are not linear over their own size (the data "
                               "change over one error far from what the slope predicts), so no "
                               "error bar is given; a likelihood profile gives its limits.")
                    continue
                out.append(f"{name} has no first-order effect here, but a larger change does "
                           "alter the data; a likelihood profile gives its limits." if acts else
                           f"{name} has no effect on the data.")
            else:
                ratios = " : ".join(f"{v:.3g}" for v in combination.values())
                out.append(f"Changing {', '.join(combination)} together in the ratio {ratios} "
                           f"leaves all data unchanged{' to first order' if acts else ''}.")
        return out


@dataclass
class Optimality:
    """Local conditions for a minimum of chi2, in parameters scaled so that each |dr/dx_j| = 1.

    ``gradient`` : norm of the projected gradient (components that push against a bound removed).
    ``curvature`` : smallest eigenvalue of the second-derivative matrix over the parameters that are
    not at a bound; it is 2 for a single, perfectly linear parameter. ``active`` : parameters at a
    bound. ``decrease`` : the fall of chi2 that one more Gauss-Newton step would give; below 0.001
    every parameter is within 0.03 of its error of the lowest point.
    """

    gradient: float
    curvature: float
    active: list[str]
    decrease: float = math.inf

    def is_minimum(self) -> bool:
        """A minimum within the errors: no direction curves down, and the gradient vanishes or one
        more step would not lower chi2 by 0.001."""
        return self.curvature > -1e-5 and (self.gradient < 1e-3 or self.decrease < 1e-3)


@dataclass(eq=False)
class FitResult:
    """Outcome of a fit.

    Attributes
    ----------
    free, x : names and values of the free parameters. params : all parameters, tied ones included.
    covariance, errors, correlations : from the given sigmas, see the module docstring; nan where
        the data do not determine the parameters and for parameters at a bound.
    chi2 : sum of ((calculated - observed)/sigma)^2.
    dof : independent data - free parameters - fitted shifts. n_data, n_offsets : its parts,
        without data that are alone with a fitted shift (they always agree).
    rms : sqrt(sum d^2 / n), d = calculated - observed. For a level fit d and n are those of the
        energies (cm^-1); for a general fit d is the weighted residual.
    sigma : sqrt(sum d^2 / dof), the "standard deviation" of the crystal-field literature; nan if
        dof <= 0, and for a level fit that also uses g values.
    aic, bic : chi2 + 2 k and chi2 + k ln(n), k = free parameters + shifts (constants dropped; for
        known sigmas). They compare only fits to the same data with the same ``offset``: the level
        at zero is a datum with "common" and not with "ground".
    optimality, identifiability : see these classes.
    minima : the local minima that were found, with chi2 and the number of starts that led there.
        In a level fit, solutions that differ only by a rotation of the axes are one entry; other
        parameter sets are entries of their own, also if they give the same levels.
    equivalents : other parameter sets with the same levels (re-labelled axes).
    sets : chi2 and number of data of each data set. bounds : the box used, name -> (lo, hi).
    certificate : set by ``LevelFit.certify``. warnings : plain sentences.
    offset : the zero of energy used for the levels, "auto" resolved (see ``LevelFit``); None for
        absolute energies, field maps without levels and fits of :mod:`~starkfield.fit.general`.
    """

    problem: Problem = field(repr=False)
    match: object = field(repr=False)
    method: str
    x: np.ndarray
    params: dict[str, float]
    covariance: np.ndarray
    chi2: float
    n_data: int
    n_offsets: int
    rms: float
    sigma: float
    optimality: Optimality
    identifiability: Identifiability
    minima: list[Minimum]
    refined: int
    equivalents: list[dict[str, float]]
    sets: dict[str, tuple[float, int]]
    warnings: list[str]
    certificate: object = None

    @property
    def free(self) -> list[str]:
        return list(self.problem.names)

    @property
    def bounds(self) -> dict[str, tuple[float, float]]:
        return {n: (float(a), float(b)) for n, a, b in
                zip(self.free, self.problem.lo, self.problem.hi)}

    @property
    def values(self) -> dict[str, float]:
        """Free parameters."""
        return dict(zip(self.free, map(float, self.x)))

    @property
    def errors(self) -> dict[str, float]:
        """One standard deviation of each free parameter, from the given sigmas."""
        return dict(zip(self.free, map(float, np.sqrt(np.diag(self.covariance)))))

    @property
    def scaled_errors(self) -> dict[str, float]:
        """``errors`` times sqrt(chi2/dof): for sigmas known only up to a common factor.

        nan if dof <= 0, where the factor cannot be estimated.
        """
        factor = math.sqrt(self.chi2 / self.dof) if self.dof > 0 else np.nan
        return {n: e * factor for n, e in self.errors.items()}

    def _second_column(self) -> tuple[str, dict, str]:
        """(title, values, key) of the second column of errors in summary()."""
        return ("scaled", self.scaled_errors,
                "(error: from the given sigmas; scaled: times sqrt(chi2/dof))")

    @property
    def correlations(self) -> np.ndarray:
        s = np.sqrt(np.diag(self.covariance))
        return self.covariance / np.outer(s, s)

    @property
    def offset(self) -> str | None:
        return getattr(self.problem, "offset", None)

    @property
    def dof(self) -> int:
        return self.n_data - len(self.x) - self.n_offsets

    @property
    def aic(self) -> float:
        return self.chi2 + 2 * (len(self.x) + self.n_offsets)

    @property
    def bic(self) -> float:
        return self.chi2 + (len(self.x) + self.n_offsets) * math.log(self.n_data)

    @property
    def determined(self) -> bool:
        """Do the data determine all free parameters (dof >= 0 and no undetermined combination)?"""
        return self.dof >= 0 and not self.identifiability.undetermined

    @property
    def certified(self) -> bool:
        """Has a finished certificate shown that no parameters give a lower chi2?"""
        cert = self.certificate
        if cert is None or not cert.finished:
            return False
        tolerance = max(cert.rel_tol * self.chi2, cert.abs_tol) + CHI2_TOL * (1 + self.chi2)
        return bool(self.chi2 - cert.lower_bound <= tolerance)

    def table(self) -> list[dict]:
        """One dict per datum: label, observed, calculated, difference (calc. - obs.), irrep."""
        return self.problem.rows(self.x, self.match)

    def scheme(self):
        """The calculated :class:`~starkfield.levels.LevelScheme` (level fits only)."""
        if not hasattr(self.problem, "hamiltonian"):
            raise ValueError("only a level fit has a level scheme")
        return self.problem.hamiltonian.solve(self.params, k=getattr(self.problem, "k", 1.0))

    # ------------------------------------------------------------------ text
    def statements(self) -> dict[str, str]:
        """Three separate claims: ``best_fit``, ``global_minimum``, ``parameters``."""
        return {"best_fit": self._best_fit(), "global_minimum": self._global_minimum(),
                "parameters": self._parameters()}

    def _best_fit(self) -> str:
        wrong = getattr(self.problem, "contradiction", lambda *_: "")(self.x, self.match)
        text = f"{wrong} " if wrong else ""
        text += f"chi2 = {chi2_text(self.chi2)}, {self.n_data} data, dof = {self.dof}"
        if np.isfinite(self.rms):
            text += f", rms = {self.rms:.4g}"
        if np.isfinite(self.sigma):
            text += f", sigma = {self.sigma:.4g}"
        text += f"; method '{self.method}'"
        if self.refined > 1 and self.minima:
            text += (f", reached from {self.minima[0].found} of {self.refined} starts, "
                     f"{len(self.minima)} distinct minima")
        if math.isnan(self.optimality.gradient):
            text += ". The test for a minimum was not made"
        elif not self.optimality.is_minimum():
            text += (". The conditions for a minimum are not fulfilled (gradient "
                     f"{self.optimality.gradient:.2g}, curvature {self.optimality.curvature:.2g})")
        return text + "."

    def _global_minimum(self) -> str:
        if self.certificate is not None:
            cert = self.certificate
            if cert.covers_all:
                where = "for all parameter values"
            else:
                where = "inside the box " + ", ".join(
                    f"{a:.6g} <= {n} <= {b:.6g}" for n, a, b in zip(self.free, cert.lo, cert.hi))
            gap = self.chi2 - cert.lower_bound
            if self.certified:
                text = (f"certified {where}: for this assignment no parameters give chi2 below "
                        f"{cert.lower_bound:.6g}.")
            else:
                text = ("not certified: " + ("" if cert.finished else
                                             "the search stopped at its limit; ")
                        + f"{where} chi2 is at least {cert.lower_bound:.6g}, and this fit is "
                        f"{gap:.3g} above that, so a better one is not excluded.")
            return " ".join([text, *cert.conditions()])
        if self.method == "lm":
            return ("not known. This is only a local minimum, reached from one start; "
                    "another start may give a better one.")
        return ("not certified. This is the best of the minima found, which proves nothing "
                "about others.")

    def _parameters(self) -> str:
        if math.isnan(self.optimality.gradient):            # a time limit: nothing was looked at
            return "not examined, no error bars."
        if self.dof >= 0 and not self.identifiability.undetermined:
            held = self.optimality.active
            text = f"{', '.join(held)}: at a bound, no error bar. " if held else ""
            if self.dof == 0:
                text += "As many data as unknowns: the fit cannot test the model"
                return text + (", and the errors rest on the given sigmas alone."
                               if len(held) < len(self.x) else ".")
            if not held:
                return "all determined to first order by the data."
            if len(held) < len(self.x):
                text += ("The others are determined to first order by the data for these fixed "
                         "values.")
            return text.rstrip()
        ident = self.identifiability
        open_ = max(len(ident.undetermined), -self.dof)        # a held one needs data too
        count = (f"{self.n_data} independent data for {len(self.x) + self.n_offsets} unknowns. "
                 if self.dof < 0 else "")
        if self.dof >= 0 and all(ident.acts):               # more data are not what is missing
            return f"no error bars. {' '.join(ident.sentences())}"
        said = "".join(f"{s} " for s in ident.sentences())
        return (f"not determined, no error bars. {count}{said}"
                f"At least {open_} more independent {'datum is' if open_ == 1 else 'data are'} "
                "needed. "
                f"{ident.advice}")

    def summary(self) -> str:
        """Plain-text report: three separate statements, parameters, data and warnings."""
        said = self.statements()
        lines = [f"Best fit found: {said['best_fit']}", f"Global minimum: {said['global_minimum']}",
                 f"Parameters: {said['parameters']}"]
        if hasattr(self.problem, "offset"):                 # fits with levels
            lines.append(f"Zero of energy: offset={self.offset!r} ({_ZERO[self.offset]}).")
        title, scaled, key = self._second_column()
        lines += ["", f"{'parameter':<10s} {'value':>12s} {'error':>10s} {title:>10s}"
                      f"  {'bounds':>22s}"]
        errors = self.errors
        for name, value in self.values.items():
            lo, hi = self.bounds[name]
            at = "  at bound" if name in self.optimality.active else ""
            lines.append(f"{name:<10s} {_shown(value):>12s} {_shown(errors[name]):>10s} "
                         f"{_shown(scaled[name]):>10s}  {f'[{lo:.5g}, {hi:.5g}]':>22s}{at}")
        lines += [key, "",
                  f"{'datum':<24s} {'observed':>12s} {'calculated':>12s} {'calc-obs':>10s}  irrep"]
        for row in self.table():
            size = row["difference"] if row["observed"] is None else row["observed"]
            few = bool(size) and abs(size) < 5e-4              # three decimals would show 0.000
            values = [f"{v:.3g}" if few and v is not None else _number(v, 3)
                      for v in (row["observed"], row["calculated"], row["difference"])]
            lines.append(f"{row['label']:<24s} {values[0]:>12s} {values[1]:>12s} "
                         f"{values[2]:>10s}  {row['irrep'] or ''}".rstrip())
        for name, (chi2, n) in self.sets.items():
            lines.append(f"{name}: chi2 = {chi2:.4g} for {n} data")
        if self.equivalents:
            lines.append(f"{len(self.equivalents)} other parameter set(s) give the same levels "
                         "(re-labelled axes, see .equivalents).")
        lines += [f"Warning: {w}" for w in self.warnings]
        return "\n".join(lines)

    def to_latex(self) -> str:
        """LaTeX tabular of the free parameters, their errors and the quality of the fit."""
        lines = [r"\begin{tabular}{lrr}", r"\hline", r"Parameter & Value & Error \\", r"\hline"]
        errors = self.errors
        for name, value in self.values.items():
            error = errors[name]
            digits = 1                                      # two significant digits of the error
            if np.isfinite(error) and error > 0:
                digits = max(1 - int(f"{error:.1e}".split("e")[1]), 0)
            shown = _number(error, digits) if np.isfinite(error) else "--"
            number = f"{value:.{digits}f}" if np.isfinite(error) else f"{value:.4g}"
            lines.append(rf"{name.replace('_', chr(92) + '_')} & {number} & {shown} \\")
        lines += [r"\hline", rf"$\chi^2$ / dof & {self.chi2:.3g} / {self.dof} & \\",
                  *([rf"rms & {self.rms:.3g} & \\"] if np.isfinite(self.rms) else []),
                  r"\hline", r"\end{tabular}"]
        return "\n".join(lines)

    def to_dict(self) -> dict:
        """JSON-safe dict; numbers that do not exist are None."""
        cert = self.certificate
        return _plain({
            "method": self.method, "params": self.params, "free": self.free, "values": self.values,
            "errors": self.errors, "scaled_errors": self.scaled_errors, "bounds": self.bounds,
            "covariance": self.covariance, "correlations": self.correlations, "chi2": self.chi2,
            "n_data": self.n_data, "n_offsets": self.n_offsets, "dof": self.dof, "rms": self.rms,
            "sigma": self.sigma, "aic": self.aic, "bic": self.bic,
            "optimality": vars(self.optimality), "identifiability": vars(self.identifiability),
            "minima": [vars(m) for m in self.minima], "equivalents": self.equivalents,
            "sets": {n: {"chi2": c, "n": k} for n, (c, k) in self.sets.items()},
            **({"offset": self.offset} if hasattr(self.problem, "offset") else {}),
            "certificate": None if cert is None else {
                "lower_bound": cert.lower_bound, "chi2": cert.chi2, "finished": cert.finished,
                "covers_all": cert.covers_all},
            "statements": self.statements(), "table": self.table(), "warnings": self.warnings})


def chi2_text(value: float, digits: int = 6) -> str:
    """chi2 as text; what rounding leaves of a perfect fit is 0."""
    return f"{value if abs(value) > 1e-12 else 0.0:.{digits}g}"


def _number(value, digits: int = 4) -> str:
    return "-" if value is None or not np.isfinite(value) else f"{value:.{digits}f}"


def _shown(value, digits: int = 4) -> str:
    """:func:`_number` in a printed report, with three significant digits for a value of which
    ``digits`` decimals would leave fewer than two (0.000012 is not 0.0000)."""
    if value is not None and np.isfinite(value) and 0 < abs(value) < 10.0 ** (1 - digits):
        return f"{value:.3g}"
    return _number(value, digits)


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


# ------------------------------------------------------------------------------ statistics

def scaled_svd(jacobian: np.ndarray):
    """SVD of J with unit columns: (column lengths, relative singular values, V^T, null space)."""
    p = jacobian.shape[1]
    length = np.linalg.norm(jacobian, axis=0)
    empty = length <= 1e-12 * length.max(initial=0.0)        # no effect beyond rounding
    length = np.where(empty, 1.0, length)
    scaled = np.where(empty, 0.0, jacobian / length)
    # the full V^T is needed; the full U (data x data) never, and it would not fit in memory
    _, s, vt = np.linalg.svd(scaled, full_matrices=len(scaled) < p)
    s = np.concatenate([s, np.zeros(p - len(s))])
    relative = s / s[0] if s[0] > 0 else s
    return length, s, vt, vt[relative <= RANK_TOL]


def covariance_matrix(jacobian: np.ndarray, dof: int, active: np.ndarray) -> np.ndarray:
    """(J^T J)^-1 with parameters at a bound held there; all nan if it does not exist."""
    p = jacobian.shape[1]
    out = np.full((p, p), np.nan)
    inside = np.flatnonzero(~active)
    if dof < 0 or not len(inside):
        return out
    length, s, vt, null = scaled_svd(jacobian[:, inside])
    if len(null):
        return out
    inverse = (vt.T / s**2) @ vt
    out[np.ix_(inside, inside)] = inverse / np.outer(length, length)
    return out


def _echelon(rows: np.ndarray) -> np.ndarray:
    """Reduced echelon form with full pivoting: each combination has a parameter of its own."""
    rows = rows.copy()
    done: list[int] = []
    for i in range(len(rows)):
        rest = np.abs(rows[i:])
        k, j = np.unravel_index(rest.argmax(), rest.shape)
        rows[[i, i + k]] = rows[[i + k, i]]
        rows[i] /= rows[i, j]
        for other in range(len(rows)):
            if other != i:
                rows[other] -= rows[other, j] * rows[i]
        done.append(j)
    rows[np.abs(rows) < 1e-5] = 0.0
    return rows


def first_order(problem: Problem, x: np.ndarray, match, r: np.ndarray, jacobian: np.ndarray
                ) -> np.ndarray:
    """The Jacobian, with zeros for parameters whose first-order effect means nothing.

    Near B44 = 0 the levels change with B44^2; the slope is then not exactly zero, and its inverse
    is an absurd error bar. So go along the stated error of each parameter (others readjusted), or
    as far as the bounds allow. If the residuals change there by more than 10 times what J
    predicts, the slope of that parameter is set to zero.
    """
    jacobian = jacobian.copy()
    for _ in x:
        length, s, vt, null = scaled_svd(jacobian)
        if len(null):
            keep = np.linalg.norm(jacobian, axis=0) > 0
            if len(null) > np.sum(~keep):                   # other combinations are open anyway
                break
        else:
            keep = np.ones(len(x), bool)
        if not keep.any():
            break
        length, s, vt, _ = scaled_svd(jacobian[:, keep])
        covariance = np.zeros((len(x), len(x)))
        covariance[np.ix_(keep, keep)] = (vt.T / s**2) @ vt / np.outer(length, length)
        excess = [_curvature(problem, x, match, r, jacobian, covariance[:, j]
                             / math.sqrt(covariance[j, j])) if keep[j] else 0.0
                  for j in range(len(x))]
        worst = int(np.argmax(excess))
        if excess[worst] <= 10:
            break
        jacobian[:, worst] = 0.0
    return jacobian


def _curvature(problem: Problem, x, match, r, jacobian, d) -> float:
    """(Change of r - linear prediction) / linear prediction for the step d, |J d| = 1, shortened
    to stay inside the bounds; the longer of the two sides."""
    room = [np.min(np.where(side * d > 0, problem.hi - x, x - problem.lo)[d != 0]
                   / np.abs(d[d != 0])) for side in (1, -1)]
    side = 1 if room[0] >= room[1] else -1
    t = side * min(1.0, float(max(room)))
    try:
        change = np.linalg.norm(problem.residual(x + t * d, match) - r - t * (jacobian @ d))
    except ValueError:                                      # a function without a value there
        return 0.0
    return float(change / abs(t)) if t and change > 1e-3 else 0.0


def identify(problem: Problem, x: np.ndarray, match, jacobian: np.ndarray, active: np.ndarray
             ) -> Identifiability:
    """What the data determine, with the parameters at a bound held there."""
    inside = np.flatnonzero(~active)
    if not len(inside):
        return Identifiability(np.zeros(0), [])
    length, s, _, null = scaled_svd(jacobian[:, inside])
    relative = s / s[0] if s[0] > 0 else s
    if not len(null):
        return Identifiability(relative, [])
    directions = np.zeros((len(null), len(x)))
    directions[:, inside] = _echelon(null) / length
    directions /= np.abs(directions).max(axis=1, keepdims=True)
    named = [{n: float(v) for n, v in zip(problem.names, d) if v} for d in directions]
    acts = [_acts(problem, x, match, jacobian, d) for d in directions]
    return Identifiability(relative, named, acts, problem.advice(x, directions, match))


def _acts(problem: Problem, x: np.ndarray, match, jacobian: np.ndarray, d: np.ndarray) -> bool:
    """Does a finite step along ``d``, which has no first-order effect, change the data?

    The steps go both ways, up to a quarter of the bounds. The residuals are compared with their
    linear prediction, so what the rank tolerance lets through does not count. A step to a point
    where the model has no value (ValueError) is shortened, not counted as without effect.
    """
    width = problem.hi - problem.lo
    reach = np.where(np.isfinite(width), width / 4, np.maximum(np.abs(x), 1.0))
    used = d != 0
    step = float(np.min(reach[used] / np.abs(d[used])))
    r = problem.residual(x, match)
    # change of r along the most effective parameter for the same step
    size = step * float(np.linalg.norm(jacobian, axis=0).max()) or 1.0
    for side in (step, -step):
        room = np.where(side * d > 0, problem.hi - x, x - problem.lo)[used] / np.abs(side * d[used])
        t = side * min(1.0, float(room.min()))
        for _ in range(4):
            try:
                there = problem.residual(x + t * d, match)
                break
            except ValueError:                              # as for a line without width at a
                t /= 2                                      # bound: go half as far
        else:
            continue
        change = there - r - t * (jacobian @ d)
        if not np.abs(change).max() <= 1e-6 * size:         # nan counts as an effect
            return True
    return False


def _at_bound(problem: Problem, x: np.ndarray, jacobian: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Parameters at a bound that chi2 would like to cross.

    "At" is measured by the data, not by the width of the box: the distance is below 1e-6 of the
    standard deviation, or of the step beyond the bound that would minimise chi2.
    """
    length = np.linalg.norm(jacobian, axis=0)
    seen = length > 1e-12 * length.max(initial=0.0)
    size = np.where(seen, length, 1.0)
    slope = np.where(seen, jacobian.T @ r / size, 0.0)
    near = np.where(seen, 1e-6 * np.maximum(1.0, np.abs(slope)) / size, 0.0)
    near = np.minimum(near, 1e-6 * (problem.hi - problem.lo))
    # or within 0.03 of its error: a search that stopped just short of the bound
    _, s, vt = np.linalg.svd(jacobian / size, full_matrices=False)
    keep = s > 1e-8 * s.max(initial=0.0)
    error = np.where(seen, np.sqrt(np.sum((vt[keep].T / s[keep]) ** 2, axis=1)) / size, 0.0)
    near = np.maximum(near, np.minimum(0.03 * error, 1e-5 * (problem.hi - problem.lo)))
    low, high = x - problem.lo <= near, problem.hi - x <= near
    return (low & (slope >= 0)) | (high & (slope <= 0))


def optimality(problem: Problem, x: np.ndarray, match, r: np.ndarray, jacobian: np.ndarray
               ) -> tuple[Optimality, np.ndarray]:
    """First- and second-order conditions, and the mask of parameters at a bound."""
    length = np.linalg.norm(jacobian, axis=0)
    length = np.where(length > 1e-12 * length.max(initial=0.0), length, 1.0)
    gradient = 2 * jacobian.T @ r / length
    active = _at_bound(problem, x, jacobian, r)
    inside = np.flatnonzero(~active)
    names = [problem.names[i] for i in np.flatnonzero(active)]
    if not len(inside):
        return Optimality(0.0, np.inf, names, 0.0), active

    def slope(j, value):
        """(value, slopes of chi2 there with x_j = value), or those at x where the model has no
        value: the difference is then one-sided."""
        y = x.copy()
        for y[j] in (value, x[j]):
            try:
                return y[j], 2 * (problem.jacobian(y, match).T @ problem.residual(y, match))[inside]
            except ValueError:
                if y[j] == x[j]:
                    raise

    hessian = np.empty((len(inside), len(inside)))
    for column, j in enumerate(inside):
        h = 1e-4 * max(abs(x[j]), min(1.0, 1 / length[j]))
        up, above = slope(j, min(x[j] + h, problem.hi[j]))
        down, below = slope(j, max(x[j] - h, problem.lo[j]))
        hessian[:, column] = ((above - below) / (up - down) if up != down
                              else 2 * jacobian[:, inside].T @ jacobian[:, j])
    hessian = (hessian + hessian.T) / 2 / np.outer(length[inside], length[inside])
    u, s, _ = np.linalg.svd(jacobian[:, inside] / length[inside], full_matrices=False)
    decrease = float(np.sum((u[:, s > 1e-6 * s.max(initial=0.0)].T @ r) ** 2))
    return (Optimality(float(np.linalg.norm(gradient[inside])),
                       float(np.linalg.eigvalsh(hessian)[0]), names, decrease), active)


def analyse(problem: Problem, found: Search, quick: bool = False) -> FitResult:
    """Statistics of the best solution of a search. quick: nothing that takes further evaluations
    of the model, so no test for a minimum, no errors and nothing on what the data determine."""
    best: Local = found.best
    x, match = best.x, best.match
    r = problem.residual(x, match)
    chi2 = float(r @ r)
    dof = len(r) - len(x) - problem.n_offsets
    if quick:
        local = Optimality(math.nan, math.nan, [])
        ident = Identifiability(np.zeros(0), [])
        covariance = np.full((len(x), len(x)), np.nan)
    else:
        raw = problem.jacobian(x, match)
        jacobian = first_order(problem, x, match, r, raw)
        local, active = optimality(problem, x, match, r, jacobian)
        ident = identify(problem, x, match, jacobian, active)
        ident.nonlinear = _nonlinear(problem, raw, jacobian)
        covariance = covariance_matrix(jacobian, dof, active)
    rms, sigma = problem.spread(r, dof)
    minima = [Minimum(problem.all_params(s.x), s.chi2, n) for s, n in found.minima]
    warnings = _warnings(best, chi2, dof, local, ident, covariance, minima, problem)
    if found.refined >= 10 and sum(m.found for m in minima if not is_better(chi2, m.chi2)) == 1:
        warnings.append(f"Only one of {found.refined} starts reached this minimum; {MORE_STARTS}")
    warnings += found.notes + problem.warnings(x, match)
    return FitResult(problem, match, found.method, x, problem.all_params(x), covariance, chi2,
                     len(r) - problem.idle, problem.n_offsets - problem.idle, float(rms),
                     float(sigma), local, ident, minima, found.refined,
                     [] if quick else problem.equivalents(x), problem.sets(r), warnings)


def _nonlinear(problem: Problem, raw: np.ndarray, jacobian: np.ndarray) -> list[str]:
    """Parameters whose slope :func:`first_order` set to zero although the error that follows from
    it lies within their bounded range (a slope that is zero by symmetry gives an error far beyond
    it)."""
    zeroed = np.flatnonzero(np.any(raw != jacobian, axis=0))
    if not len(zeroed):
        return []
    length = np.linalg.norm(raw, axis=0)
    seen = length > 1e-12 * length.max(initial=0.0)         # no effect: no part in any error
    error = np.full(raw.shape[1], np.inf)
    with np.errstate(all="ignore"):
        length, s, vt, _ = scaled_svd(raw[:, seen])
        parts = np.where(np.abs(vt.T) > 1e-8, vt.T**2 / s**2, 0.0)     # not 0/0 for the others
        error[seen] = np.sqrt(parts.sum(axis=1)) / length
    half = (problem.hi - problem.lo) / 2
    return [problem.names[j] for j in zeroed if np.isfinite(half[j]) and error[j] <= half[j]]


def _warnings(best, chi2, dof, local, ident, covariance, minima, problem) -> list[str]:
    names = problem.names
    out = []
    if dof < 0:
        out.append(f"The fit is under-determined (dof = {dof}); a small chi2 means nothing here.")
    elif ident.undetermined:
        out.append("The data do not determine all parameters to first order although dof >= 0.")
    if dof > 0 and chi2 / dof > 2:
        out.append(f"chi2/dof = {chi2 / dof:.3g}: the sigmas are too small or the model is "
                   "incomplete; the errors from the sigmas are then too small.")
    if not ident.undetermined and np.min(ident.singular_values, initial=1.0) < 1e-3:
        out.append("One combination of parameters is determined only very weakly; the linear error "
                   "bars may be poor, use the profile likelihood.")
    if local.active:
        out.append(f"At a bound: {', '.join(local.active)}. No error is given for them, and "
                   "the other errors hold for these fixed values.")
    if not best.stable:
        out.append(problem.unstable)
    equal = [m for m in minima if not is_better(chi2, m.chi2)]
    if len(equal) > 1 and problem.rival_warnings:
        out.append(f"{len(equal)} different parameter sets fit equally well, and "
                   f"{problem.relation}: the data do not decide between them; see .minima.")
    rivals = [m for m in minima[len(equal):] if m.chi2 - chi2 <= 4]
    if rivals and dof >= 0 and not ident.undetermined and problem.rival_warnings:
        out.append(f"{len(rivals)} other minimum/minima lie within 4 of the best chi2, so the "
                   "data do not choose between them; see .minima.")
    s = np.sqrt(np.diag(covariance))
    c = np.triu(np.abs(covariance / np.outer(s, s)), 1)
    out += [f"{names[i]} and {names[j]} are strongly correlated ({c[i, j]:.3f})."
            for i, j in np.argwhere(np.nan_to_num(c) > 0.98)]
    return out


def is_better(chi2: float, than: float) -> bool:
    """Lower chi2 by more than the tolerance for equally good fits."""
    return chi2 < than - CHI2_TOL * (1 + than)
