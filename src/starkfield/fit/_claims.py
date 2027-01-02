# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""What a :class:`~starkfield.fit.data.DataResult` claims about its parameters, decided in one place.

A result is in one of six states, tried in this order (except "unfinished", which the fit sets
where its clock left no time for the errors of a minimum):

"failed"  no acceptable fit: the point is not a minimum of chi2, or the model does not describe a
          data set: the set misses its noise, and the crystal field removes less than ``REMOVED``
          of what a fit of the set without it leaves above the noise. No error bars. A fit that only
          the time limit stopped before a minimum says that and judges nothing about the model.
"unfinished" a minimum was reached, but the time limit left no time to test it and to work out
          the error bars: no error bars, and nothing said about the model.
"open"    the data leave a parameter or a combination of parameters open.
"several" another solution is close to the best: the errors hold only around the one shown.
"local"   one solution, and nobody looked for others to the end: one start, a method that keeps one
          minimum, a time limit, or too few data to compare solutions.
"single"  a multistart that ended in time and followed the levels of its solutions to others found
          one solution. Only this state counts as determined, and only without a
          misfit, a parameter held at an estimate or a doubted sigma.

A set is judged for "failed" only if the fit without the crystal field misses it by more than
``STRUCTURE`` times its spare points (in units of its noise): a weak signal has no structure to
remove. Values of g are never judged. Wrong and right models overlap here: in simulations 209 of 429
fits with a wrong ion, point group or minimum and a misfit failed, and 106 of 652 with the right one
and an error of the model. So a result with a misfit may still have the wrong ion or group. A sigma
that is given too small has the same effect: from a factor of about 1.7 to 2 on, a good fit of a weak
signal can fail. Points of a neutron spectrum on the elastic line are not judged.

**Misfit** is a separate matter, ``result.misfit`` = {set: factor c}: the model misses the set by
more than its errors, without being useless. c = max(1, (chi2 / spare points) tau), where
tau = 1 + 2 sum_{k<=L} (1 - k/(L+1)) rho_k counts the correlation of neighbouring residuals along
the axis (Bartlett weights, W. K. Newey and K. D. West, Econometrica 55, 703 (1987)), with the
bandwidth L = 1.1447 (4 rho_1^2 n / (1 - rho_1^2)^2)^(1/3) of D. W. K. Andrews, Econometrica 59,
817 (1991), at most n/3. A set is named where c is more than noise alone gives:
c > 1 + 3 sqrt(3 / spare points); white noise is still named in 1 to 2 % of the sets. For residuals
that stay correlated over a fifth of the curve, tau comes out about 2.6 times too small. The
covariance then is H^-1 (sum_s c_s J_s^T J_s) H^-1. An estimated sigma contains tau already,
sigma^2 = tau (scatter)^2: such a set is named where tau alone is that large, and its c is about 1.
The errors so scaled still do not contain the error of the model itself.

**Another solution** counts if the chi2 differences to the best, set by set divided by c, add to at
most ``WITHIN``. With a misfit it also counts if z < ``Z`` and it misses no set that the best
solution describes, by the same factor, threshold and sigmas as in ``result.misfit``. Here z
is that sum in units of its standard deviation. With d_i the difference of the squared residuals of
point i divided by the c of its set, z = sum d_i / sqrt(V), and V is the sum over the curves of n
times the long-run variance of d, taken about its mean with the weights and the bandwidth of tau.
Levels, priors, data without an axis and curves of fewer than 8 points are independent points; fewer
than 8 of these together are taken about zero. The closest minimum that does not count is
``result.next_solution``. Q. H. Vuong's working paper 605 (Caltech, 1986) has the statistic for
independent points and two models that may both be wrong; correlated points
and two minima of one model are our extension.

What these rules did in simulations is in docs/data_fit_checks.md: with a misfit the minimum next to
the true parameters is nearly always in the list, the list is often long, and the enlarged errors
are mostly right but too small for some kinds of data.
"""
from __future__ import annotations

import math

import numpy as np

from .result import _number, chi2_text

NO_ERRORS = ("failed", "unfinished")        # states without an error bar anywhere
WITHIN = 4.0                # chi2 above the best within which another solution counts
REMOVED = 0.5               # a set that misses is not described if the crystal field removes less
Z = 2.0                     # Vuong z of a solution below which it counts, if a set is missed
STRUCTURE = 4.0             # a set is judged if its chi2 without the crystal field is this x points
SIGNIFICANT = 3.0           # standard deviations above its noise at which a set counts as missed
_SHOWN = 6                  # solutions that summary() and to_latex() write out

_SEARCHED = {
    "none": "This is the best solution that the search found from no start; others may exist "
            "that it missed.",
    "start": "This is the best solution that the search found with these start values; others "
             "may exist.",
}
_ADVICE = "give start values or level energies, or use more starts"
# why nobody looked for other solutions, or not to the end: such a fit is "local"
_LOCAL = {
    "one": "this fit looked from one start only",
    "de": "this method keeps one minimum",
    "annealing": "this method keeps one minimum",
    "basinhopping": "this method does not follow the levels of a solution to others",
    "time": "the time limit ended the search for others",
    "few": "there are too few data to compare it with others",
}


def estimates_text(names) -> str:
    """The sentence about parameters that a fit held at point-charge estimates."""
    one = len(names) == 1
    return (f"{', '.join(names)} {'was' if one else 'were'} not fitted but held at "
            f"{'a point-charge estimate' if one else 'point-charge estimates'} of a structure: "
            "the fitted values depend on that, and their error bars do not contain its error.")


def sigma_doubted_text(state_text: str, names) -> str:
    """``state_text`` of a fit with sets whose assumed sigma is in doubt: nothing in it calls
    the parameters determined, and it says why."""
    text = state_text.replace("all determined to first order by the data.",
                              "the data fix all parameters near this solution.").replace(
        "The others are determined to first order by the data for",
        "Near this solution the data fix the others for")
    if not text.endswith((".", "?")):
        text += "."
    whose = "it" if len(names) == 1 else "them"
    sets = " and ".join(f"'{n}'" for n in names)
    return (f"{text} The errors of {sets} were not given, and the one size that was assumed for "
            f"{whose} is in doubt (see the warnings). Do not quote these values: they may be wrong "
            "by several of their error bars. Give sigma and fit again; if nobody knows it, take a "
            "part of each value (sigma=0.5%) and say that this was assumed.")


def determined(state: str, misfit) -> bool:
    """One solution, searched for, of a model that describes the data: the values hold."""
    return state == "single" and not misfit


def correlation_time(curves: list, residual: np.ndarray) -> float:
    """tau >= 1 of the residuals (``curves``: the rows of each curve, in the order of its axis).
    The bandwidth is not rounded, so that tau has no jumps."""
    n = sum(len(rows) for rows in curves)
    square = sum(float(residual[rows] @ residual[rows]) for rows in curves)
    if n < 8 or not square:
        return 1.0

    def rho(k):
        return sum(float(residual[rows][k:] @ residual[rows][:-k]) for rows in curves) / square

    first = min(max(rho(1), 0.0), 0.97)
    band = min(1.1447 * (4 * first**2 / (1 - first**2) ** 2 * n) ** (1 / 3), n / 3)
    return max(1.0 + 2 * sum((1 - k / (band + 1)) * rho(k) for k in range(1, math.ceil(band) + 1)),
               1.0)


def sandwich(jacobian: np.ndarray, covariance: np.ndarray, factors: np.ndarray) -> np.ndarray:
    """H^-1 (J^T diag(factors) J) H^-1 where ``covariance`` = H^-1 = (J^T J)^-1 exists (its nan
    entries stay); ``factors``: one per row of J."""
    inside = np.flatnonzero(np.isfinite(np.diag(covariance)))
    if not len(inside) or np.all(factors == 1.0):
        return covariance
    length = np.linalg.norm(jacobian[:, inside], axis=0)
    length = np.where(length > 0, length, 1.0)
    u, s, vt = np.linalg.svd(jacobian[:, inside] / length, full_matrices=False)
    inverse = (vt.T / s) @ u.T / length[:, None]            # H^-1 J^T
    out = covariance.copy()
    out[np.ix_(inside, inside)] = (inverse * factors) @ inverse.T
    return out


def misfit_text(result) -> str:
    """The first sentence of a result whose model misses data."""
    names = " and ".join(f"'{n}'" for n in result.misfit)
    whose = "its" if len(result.misfit) == 1 else "their"
    text = f"The model misses {names} by more than {whose} errors"
    if result.state == "open" and (result.dof < 0 or result.identifiability.undetermined):
        return f"{text}."                           # there are no error bars
    return (f"{text}; the error bars are enlarged for that, but do not contain the error of the "
            "model itself.")


def _elastic_text(result) -> str:
    """What to do if the misfit of a spectrum lies at its elastic line."""
    text, problem = [], result.problem
    for s, part in zip(problem.data, problem.slices().values()):
        if s.name not in result.misfit or getattr(s, "elastic", "") != "fit":
            continue
        r = problem.residual(result.x, result.context[0].best.match)[part][:len(s)]
        near = ~s.beyond_elastic(problem.own_values(result.x))
        if r[near] @ r[near] > 0.5 * (r @ r):
            text.append(f"Most of the misfit of '{s.name}' lies at its elastic line: let the "
                        "position of the line vary (shift or elastic_shift).")
    return " ".join(text)


def not_described(result) -> list[tuple[str, float]]:
    """(name, part removed) of the sets that the model does not describe."""
    return [(n, part) for n, part in result.explained.items() if part < REMOVED]


def stopped(result, found, searched: str) -> bool:
    """Did the time limit stop the fit before a minimum? Its point then says nothing about the
    model, nor about what the data determine: parameters can be without effect far from a
    minimum and be fixed at it. With fewer data than parameters no time would help."""
    return bool(searched == "time" and not found.best.stable and not result.optimality.is_minimum()
                and result.dof >= 0)


def state_of(result) -> str:
    if result.stopped:
        return "failed"
    open_ = bool(result.weak or result.dof < 0 or result.identifiability.undetermined)
    if not_described(result) or not (open_ or result.optimality.is_minimum()):
        return "failed"
    if open_:
        return "open"
    if len(result.solutions) > 1:
        return "several"
    return "single" if result.context[1] in _SEARCHED else "local"


def _basis_text(result) -> str:
    """What a misfit may come from in the basis of one J multiplet."""
    if result.problem.hamiltonian.ion.basis != "multiplet":
        return ""
    return ("The basis is one J multiplet, without its mixing with the others: try the full basis, "
            "with free-ion parameters.")


def _edge_text(result) -> str:
    if not getattr(result, "edge", ""):
        return ""
    return ("The search stopped at the edge of the region where second order holds, and chi2 still "
            f"falls towards it: {result.edge}.")


def state_text(result, searched: str, otherwise: str) -> str:
    """The claim in words, for readers who do not see any code. ``otherwise``: the sentence of a
    fit with one solution or open ones."""
    if result.state == "failed":
        if result.stopped:
            return ("the time limit ended the fit before a minimum was reached, so no error bars "
                    "are given. Give a larger max_seconds.")
        why = [f"the crystal field removes only {max(part, 0.0):.0%} of what a fit of '{name}' "
               f"without it leaves above the noise (at least {REMOVED:.0%} is needed)"
               for name, part in not_described(result)]
        if not result.optimality.is_minimum():
            why.append("the point that was reached is not a minimum of chi2")
        text = f"no acceptable fit was found, so no error bars are given: {'; '.join(why)}. "
        if edge := _edge_text(result):
            text += (f"{edge} If no level is expected so close, check the assignment of the lines, the "
                     f"ion, the point group and the units of the data; or {_ADVICE}.")
        else:
            text += f"Check the ion, the point group and the units of the data; or {_ADVICE}."
        return " ".join(filter(None, [text, _basis_text(result), _next_text(result)]))
    if result.misfit:                       # nothing is "determined" by a model that misses data
        otherwise = otherwise.replace("The others are determined to first order by the data for",
                                      "Near this solution the data fix the others for")
    if result.state == "open":
        text = otherwise
    elif result.state == "single":
        if result.misfit and otherwise.startswith("all determined"):
            otherwise = "the data fix all parameters near this solution."
        text = f"{otherwise} {_SEARCHED[searched]}"
        if result.misfit:
            text += f" A better one may have been missed: {_ADVICE}."
    elif result.state == "local":
        text = (f"Fixed by the data near this solution; {_LOCAL[searched]}, so others may fit as "
                "well. A full search without a time limit looks for them.")
        if not otherwise.startswith("all determined"):          # a bound, or nothing to spare
            text += f" {otherwise}"
    else:
        chi2 = ", ".join(chi2_text(s['chi2']) for s in result.solutions[:_SHOWN])
        chi2 += ", ..." if len(result.solutions) > _SHOWN else ""
        text = f"not determined: {len(result.solutions)} different solutions "
        if result.misfit:
            text += (f"cannot be told apart safely (chi2: {chi2}). The error bars hold only around "
                     f"the one shown, and a better one may have been missed: {_ADVICE}.")
        else:
            text += (f"fit equally well (chi2 within {WITHIN:g} of the best: {chi2}). The error "
                     "bars hold only around the one shown.")
    if searched == "time" and result.state in ("open", "several"):
        text += " The time limit ended the search, so a better solution may have been missed."
    if not result.misfit:
        return text
    text = text[0].upper() + text[1:]
    return " ".join(filter(None, [misfit_text(result), _edge_text(result), text, _basis_text(result),
                                 _elastic_text(result), _next_text(result)]))


def _against(solution: dict) -> str:
    """How much worse (or better) than the best one a solution fits, in words."""
    way = "worse" if solution["distance"] >= 0 else "better"
    return (f"fits {way} by {abs(solution['distance']):.3g} in chi2 (divided by the misfit "
            f"factors), {abs(solution['z']):.2g} times the scatter of that difference")


def _next_text(result) -> str:
    """The sentence about the closest minimum that does not count as a solution."""
    s = result.next_solution
    if s is None:
        return ""
    params = ", ".join(f"{n} = {s['params'][n]:.4g}" for n in result.free[:3])
    more = ", ..." if len(result.free) > 3 else ""
    missed = " and ".join(f"'{n}'" for n in s["misses"])
    also = f", and misses {missed}, which the best one describes" if missed else ""
    return f"The next solution, {params}{more}, {_against(s)}{also}."


def not_best_text(result, best_chi2: float) -> str:
    """The first sentence of a result that is not the best solution of its fit."""
    s = result.solutions[0]
    return (f"This is not the best solution of the fit, whose chi2 is {chi2_text(best_chi2)} "
            f"(here {chi2_text(s['chi2'])}): this one {_against(s)}.")


def alike(problem, x: np.ndarray, y: np.ndarray, errors: np.ndarray) -> bool:
    """One solution: the same minimum, or closer than one error in every parameter of the crystal
    field: a width or a shift of a data set does not make another solution."""
    n = len(problem.ham_names) or len(x)
    with np.errstate(invalid="ignore"):
        return bool(np.all(np.abs(x - y)[:n] <= errors[:n])) or problem.same(x, y)


def distance(problem, local, best, factors: np.ndarray) -> float:
    """chi2 of ``local`` above ``best``, each residual row divided by its misfit factor."""
    return float(np.sum(_differences(problem, local, best, factors)))


def _differences(problem, local, best, factors: np.ndarray) -> np.ndarray:
    r, r0 = problem.residual(local.x, local.match), problem.residual(best.x, best.match)
    return (r**2 - r0**2) / factors


def vuong(problem, local, best, factors: np.ndarray) -> float:
    """z of ``local`` against ``best``: their :func:`distance` in units of its standard deviation,
    estimated from how the difference is spread over the points (see the module text)."""
    d = _differences(problem, local, best, factors)
    alone, variance = np.ones(len(d), bool), 0.0
    for (s, _, _), part in zip(problem.rows_of(), problem.slices().values()):
        for rows in ([] if s.name in problem.level_problems else s.curves()):
            if len(rows) < 8:                   # no correlation to be seen: independent points
                continue
            alone[part.start + rows] = False
            own = d[part.start + rows] - d[part.start + rows].mean()
            variance += float(own @ own) * correlation_time([np.arange(len(own))], own)
    rest = d[alone]
    if len(rest) >= 8:                          # fewer do not show their own mean
        rest = rest - rest.mean()
    variance += float(rest @ rest)
    total = float(d.sum())
    if variance > 0:
        return total / math.sqrt(variance)
    return math.inf if total > 0 else 0.0


def misses(problem, local, misfit: dict) -> list[str]:
    """The sets that ``local`` misses and the best solution, with ``misfit``, describes."""
    return [n for n in problem.misfit(local.x, local.match) if n not in misfit]


def solutions(problem, found, errors: np.ndarray, factors: np.ndarray, misfit: dict) -> list:
    """The distinct local solutions that count beside the best, the best one first."""
    out = [found.best]
    for s, _ in found.minima:
        if any(alike(problem, s.x, t.x, errors) for t in out):
            continue
        if distance(problem, s, found.best, factors) <= WITHIN or (
                misfit and vuong(problem, s, found.best, factors) < Z
                and not misses(problem, s, misfit)):
            out.append(s)
    return out


def nearest(problem, best, minima: list, listed: list, errors, factors: np.ndarray):
    """The one of ``minima`` closest to the best among those not ``listed``; None without one."""
    rest = [s for s, _ in minima if not any(alike(problem, s.x, t.x, errors) for t in listed)]
    return min(rest, key=lambda s: distance(problem, s, best, factors), default=None)


def describe(problem, local) -> dict:
    """One solution: params, chi2, x, the level energies of the ground multiplet (cm^-1 above the
    ground state) and |g| of the ground doublet along x, y, z (None without one)."""
    scheme = problem.model(local.x).scheme
    index = scheme.multiplets()[0].indices
    levels = scheme.energies[index] - scheme.energies[0]
    g = None
    if scheme.degeneracy[0] == 2:
        try:
            tensor = scheme.g_tensor(0)
            g = [tensor.along(n) for n in np.eye(3)]
        except ValueError:                  # a doublet that coincides with another level
            pass
    return {"params": problem.all_params(local.x), "chi2": float(local.chi2),
            "x": np.array(local.x, float), "levels": [float(e) for e in levels], "g": g}


def _levels(solution: dict) -> str:
    return ", ".join(f"{e:.1f}" for e in solution["levels"])


def _g(solution: dict) -> str:
    return "-" if solution["g"] is None else ", ".join(f"{v:.3f}" for v in solution["g"])


def solution_lines(result) -> list[str]:
    """The solutions in words, for the summary."""
    if result.state != "several":
        return []
    out = []
    for i, s in enumerate(result.solutions[:_SHOWN]):
        params = ", ".join(f"{n} = {s['params'][n]:.5g}" for n in result.free)
        out.append(f"  solution {i}: chi2 = {chi2_text(s['chi2'])}; {params}; levels (cm^-1) "
                   f"{_levels(s)}; ground |g| (x, y, z) {_g(s)}")
    if len(result.solutions) > _SHOWN:
        out.append(f"  and {len(result.solutions) - _SHOWN} more in result.solutions")
    return [*out, "  result.solution(i) gives the full result of solution i."]


def latex(result) -> str:
    """One column per solution; the errors belong to the first."""
    shown = result.solutions[:_SHOWN]
    columns = len(shown) + 2
    errors = result.errors

    def row(*cells):
        return " & ".join(cells) + r" \\"

    close = (f"$\\chi^2$ differences, divided by the misfit factors, at most {WITHIN:g}, or "
             f"$z < {Z:g}$ and no further set missed"
             if result.misfit else f"$\\chi^2$ within {WITHIN:g}")
    claim = "cannot be told apart safely" if result.misfit else "fit equally well"
    head = (f"{len(result.solutions)} different solutions {claim} ({close}); the errors "
            "hold only around solution 0.")
    lines = [r"\begin{tabular}{l" + "r" * (columns - 1) + "}", r"\hline",
             rf"\multicolumn{{{columns}}}{{l}}{{{head}}} \\",
             row("Parameter", "Solution 0", "Error",
                 *(f"Solution {i}" for i in range(1, len(shown)))), r"\hline"]
    for name in result.free:
        error = errors[name]
        digits = 1
        if math.isfinite(error) and error > 0:
            digits = max(1 - int(f"{error:.1e}".split("e")[1]), 0)
        lines.append(row(name.replace("_", r"\_"), f"{shown[0]['params'][name]:.{digits}f}",
                         _number(error, digits) if math.isfinite(error) else "--",
                         *(f"{s['params'][name]:.{digits}f}" for s in shown[1:])))
    for label, cell in ((r"$\chi^2$", lambda s: chi2_text(s['chi2'], 4)),
                        (r"Levels (cm$^{-1}$)", _levels), (r"Ground $|g_{x,y,z}|$", _g)):
        lines.append(row(label, cell(shown[0]), "", *(cell(s) for s in shown[1:])))
    return "\n".join([*lines, r"\hline", r"\end{tabular}"])
