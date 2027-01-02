# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""What ``--json`` of the command line promises a program, in one place.

Every command that gives a result writes one JSON document to the standard output and nothing
else there. It begins with "format" (a name) and "version" (a number), then "claim": what the
result may be used for, before any value.

===========  =====================================================================================
claim        value
===========  =====================================================================================
state        of a fit: "single", "local", "several", "open", "unfinished", "failed", "level_fit";
             else "calculated", "start_values", "estimate", "start", "read" or "exact"
state_text   the claim in words
determined   true: a fit whose values hold with their errors; false: a fit that does not say so;
             null: nothing was fitted to data, or the fit does not judge its model
misfit       {data set: factor} of the sets that the model misses by more than their errors
grade        what the numbers, and error bars if any, rest on
at_bound     free parameters that ended at a bound of the fit
estimates    parameters that the fit held at point-charge estimates (then "determined" is false)
local_because  of the state "local": "one", "de", "annealing", "basinhopping", "time", "few" or
             "doubt" (the search cannot vouch for it); else null
sigma_doubted  data sets given without errors for which the one size assumed for them is in doubt
             (then "determined" is false and the exit code 1, also of a local fit)
===========  =====================================================================================

Exit codes with ``--json``: 0 result, 1 result whose "determined" is false (not a local fit that was
asked for as local, describes the data, has no crystal-field or free-ion parameter at a bound,
holds no point-charge values and has no set in "sigma_doubted"), 2 error, 3 question (and ``recipe new`` with a column left to
choose).
An error is a document too: {"format": "starkfield-error", "version": 1, "error": {"kind",
"message", "where", "options"}}, kind one of :data:`KINDS`. A question asks for an input that
nothing states; "options" lists {"name", "answer", "means", "give"}, answer null for a value.
Without ``--json`` the command line behaves as before: text, and the exit codes 0, 1, 2.
A reader that closes the pipe before the end gets no message: exit code 2, without ``--json`` 1.
"""
from __future__ import annotations

import logging
import math
import warnings
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path

from . import __version__
from ._citation import MARKED
from ._question import WrongArguments, question_in, quoted

__all__ = ["KINDS", "VERSION", "CLAIM", "claim", "fit_claim", "record_claim",
           "calculated_claim", "document", "error_document", "listening", "Usage", "guide"]

VERSION = 1
KINDS = ("usage", "file", "question", "data", "fit", "internal")
#: the keys of "claim", in the order written, with their JSON types
CLAIM = {"state": "string", "state_text": "string", "determined": ["boolean", "null"],
         "misfit": "object", "grade": "string", "at_bound": "array", "estimates": "array",
         "local_because": ["string", "null"], "sigma_doubted": "array"}


#: pages of the guide, in data/guide/
TOPICS = ("start", "json", "files", "conventions", "python")


def guide(topic: str = "start") -> str:
    """A page of the guide to the package (also ``starkfield guide TOPIC``), as text: "start" (order
    of work, conventions, what a result allows one to say), "json" (documents and exit codes of the
    command line), "files" (projects, data, recipes), "conventions" (of the parameters), "python"
    (an example for each calculation from Python)."""
    if topic not in TOPICS:
        raise ValueError(f"no page {topic!r} in the guide; there are {', '.join(TOPICS)}")
    return (Path(__file__).parent / "data" / "guide" / f"{topic}.md").read_text(encoding="utf-8")


class Usage(WrongArguments):
    """Wrong use of the command line."""

    def __init__(self, message: str, where: str = ""):
        super().__init__(message)
        self.where = where


def exit_code(claim: Mapping | None) -> int:
    """1 for a result that is not to be quoted as determined, else 0. A local fit (one start, as
    asked) is "determined": false and still 0, unless its model misses the data, a parameter is at
    a bound, point-charge values were held, an assumed sigma is in doubt, the search for others was cut short or the search
    cannot vouch for its answer."""
    if not claim or claim["determined"] is not False:
        return 0
    if claim["state"] != "local" or claim["misfit"] or claim.get("estimates") \
            or claim.get("sigma_doubted") or any("." not in n for n in claim["at_bound"]):
        return 1
    return int(claim.get("local_because") in ("time", "few", "doubt"))


def _known(error) -> bool:
    return isinstance(error, int | float) and math.isfinite(error)


def claim(state: str, state_text: str, grade: str, determined: bool | None = None,
          misfit: Mapping | None = None, at_bound=(), errors: Mapping | None = None,
          estimates=(), local_because: str | None = None, sigma_doubted=()) -> dict:
    """The claim. at_bound: free parameters that ended at a bound; errors: of the parameters, by
    name, to see which of them have none (then the values are not "determined"). estimates:
    parameters held at point-charge estimates (then they are not "determined" either).
    sigma_doubted: sets whose assumed sigma is in doubt (nor then)."""
    at_bound, estimates = list(dict.fromkeys(at_bound)), list(estimates)
    sigma_doubted = list(sigma_doubted)
    if at_bound:
        grade += f"; {', '.join(at_bound)} at a bound"
        without = [n for n in at_bound if "." not in n     # of the crystal field or the free ion
                   and not _known((errors or {}).get(n))]
        if without:
            determined = False
            grade += (" and" if without == at_bound else f", of them {', '.join(without)}")
            grade += " without an error bar: the other errors are for the value held there"
    if estimates:
        determined = False
        grade += f"; {', '.join(estimates)} held at point-charge estimates"
    if sigma_doubted:
        determined = False
        grade += f"; the one sigma assumed for {', '.join(sigma_doubted)} is in doubt"
    return dict(zip(CLAIM, (state, state_text, determined, dict(misfit or {}), grade, at_bound,
                            estimates, local_because, sigma_doubted)))


def _fit_grade(state: str, misfit) -> str:
    if state in ("failed", "unfinished"):
        return "no error bars: the values are not a result to use"
    if misfit:
        return ("error bars enlarged for the misfit; they do not contain the error of the model "
                "itself")
    if state == "single":
        return ("error bars from the data and their sigmas; not the error of the model or of "
                "parameters held fixed")
    if state == "open":
        return "parameters without an error bar are not fixed by the data"
    return "error bars hold only around the solution shown"


def fit_claim(result, level_text: str = "", estimates=()) -> dict:
    """The claim of a fit, for ``fit``, ``report`` and (:func:`record_claim`) ``predict``.
    level_text: the sentence of a level fit (``LevelFit``), which does not ask whether its model
    describes the data; estimates: what a level fit held at point-charge estimates (the result of a
    data fit says it itself)."""
    errors = getattr(result, "errors", None) or {}
    free = getattr(result, "free", ())
    held = getattr(getattr(result, "optimality", None), "active", ()) or ()
    at_bound = [n for n in held if n in free]
    if level_text:
        said = getattr(result, "identifiability", None)
        open_ = bool(said and (said.undetermined or result.dof < 0))
        if estimates:
            from .fit._claims import estimates_text
            level_text += " " + estimates_text(estimates)
        grade = "error bars from the level energies alone; the model was not tested"
        found = getattr(result, "optimality", None)
        short = found is not None and not found.is_minimum()
        if short:
            grade += "; no minimum of chi2 was reached: the values are not a result to use"
        return claim("level_fit", level_text, grade, False if open_ or short else None,
                     at_bound=at_bound, errors=errors, estimates=estimates)
    state, misfit = getattr(result, "state", ""), getattr(result, "misfit", None)
    return claim(state, getattr(result, "state_text", ""), _fit_grade(state, misfit),
                 getattr(result, "determined", None), misfit, at_bound, errors,
                 getattr(result, "estimates", None) or (),
                 getattr(result, "local_because", "") or None,
                 getattr(result, "sigma_doubted", None) or ())


def record_claim(result: Mapping) -> dict:
    """The claim of the "result" of a ``fit --json`` document."""
    from .fit._claims import _LOCAL, determined
    state, misfit = result["state"], result.get("misfit")
    free = result.get("free") or ()
    held = (result.get("optimality") or {}).get("active") or ()
    text, why = result.get("state_text", ""), result.get("local_because")
    if state == "local" and not why:                    # a file of 1.6 says it in words only
        why = next((key for key, said in _LOCAL.items() if said in text), None)
    return claim(state, text, _fit_grade(state, misfit), determined(state, misfit), misfit,
                 [n for n in held if n in free], result.get("errors"),
                 result.get("estimates") or (), why, result.get("sigma_doubted") or ())


def calculated_claim(free: list[str], errors: bool = False, basis: str = "full",
                     spectra: bool = False, point_charges: list = ()) -> dict:
    """The claim of numbers calculated from a problem file. free: its parameters marked free."""
    if point_charges:
        return claim("estimate", "Calculated from point-charge estimates of a structure "
                     f"({len(point_charges)} parameters, the key point_charges of the project): "
                     "good for signs and orders of magnitude, not for values. Nothing was fitted.",
                     "an estimate: point charges at the positions of the host's ligands")
    grade = "exact for the parameters given"
    left = [*{"multiplet": ["mixing with other J multiplets"],
              "term": ["mixing with other terms"]}.get(basis, []),
            *(["phonons and vibronic sidebands, background and interactions between ions"]
              if spectra else [])]
    if left:
        grade += f" within the model; left out: {'; '.join(left)}"
    if errors:
        grade += "; bands from the errors that were stated"
    if free:
        return claim("start_values", f"Calculated from the file, not fitted here. {len(free)} "
                     f"parameters are marked free ({', '.join(free)}): their values are start "
                     "values, not results of a fit to data.", grade)
    return claim("calculated", "Calculated from the parameters of the file. Nothing was fitted "
                 "to data here, so nothing says how well they describe a crystal.", grade)


def document(name: str, content: Mapping, said: list[str], claim: Mapping | None = None) -> dict:
    """``content`` of a command behind what a program reads first. said: the warnings that were
    printed while it was made. A key "format" of the content (the reader of ``data``) keeps its
    meaning; the name of the document is then under "document"."""
    key = "document" if "format" in content else "format"
    head = {key: f"starkfield-{name}", "version": VERSION, "starkfield": __version__}
    if claim:
        head["claim"] = dict(claim)
    head["warnings"] = list(dict.fromkeys([*content.get("warnings", ()), *said]))
    head["notes"] = list(content.get("notes", ()))
    return head | {k: v for k, v in content.items() if k not in head and k != "made_with"} | MARKED


def error_document(kind: str, message: str, where: str = "", options: list = ()) -> dict:
    return {"format": "starkfield-error", "version": VERSION, "starkfield": __version__,
            "error": {"kind": kind, "message": message, "where": where, "options": list(options)}}


def asked(error: BaseException, command: str, recipe: bool) -> list[dict]:
    """The options of the question in ``error``, each with how to give it to ``command``."""
    question = question_in(error)
    out = []
    for option in question.options:
        name, answer = option["name"], option["answer"]
        value = "VALUE" if answer is None else str(answer)
        give = option.get("give")
        if give is None:
            if command in ("fit", "report"):
                dataset = f"{question.dataset}." if question.dataset else ""
                give = f"--set {quoted(f'{dataset}{name}={value}')}"
            elif command == "recipe" or (command == "data" and recipe):
                give = f"--set {quoted(f'{name}={value}')}"
            else:
                word = quoted(f"{name}={value}")
                give = f"{word} after the recipe in the [data] line of the project"
        elif answer is not None:
            give = give.replace("VALUE", quoted(value))
        out.append({"name": name, "answer": answer, "means": option["means"], "give": give})
    return out


@contextmanager
def listening():
    """Yields a list that gets every warning (logging and :mod:`warnings`) of the block, which
    is also printed as usual."""
    said: list[str] = []

    class Collect(logging.Handler):
        def emit(self, record):
            said.append(record.getMessage())

    handler = Collect(logging.WARNING)
    logging.getLogger().addHandler(handler)
    try:
        with warnings.catch_warnings():
            show = warnings.showwarning

            def also(message, *args, **kwargs):
                said.append(str(message))
                show(message, *args, **kwargs)

            warnings.showwarning = also
            yield said
    finally:
        logging.getLogger().removeHandler(handler)
