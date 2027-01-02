# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""JSON Schema (draft 2020-12) of the project file, of a recipe and of ``fit --json``.

The project and recipe schemas are made from what their readers check: the fields of
:class:`~starkfield.io.Problem` and :class:`~starkfield.recipe.Recipe`, the tables of types in
:mod:`starkfield.io` and the signatures of the recipe steps. The keys of a result are listed here
and held to what is written by a test. A schema says which keys and types there are; what a
reader also checks (that the numbers make sense together) is not in it.

>>> sorted(schema("project")["required"])
['ion']
"""
from __future__ import annotations

import inspect
from dataclasses import fields

from . import headless
from . import io as files

__all__ = ["schema", "SCHEMAS"]

SCHEMAS = ("project", "recipe", "result")
_DRAFT = "https://json-schema.org/draft/2020-12/schema"
_NUMBER, _TEXT = {"type": "number"}, {"type": "string"}
_OBJECT = {"type": "object"}
_TEXTS = {"type": "array", "items": _TEXT}


def _of(properties: dict, required: list | None = None, closed: bool = True) -> dict:
    out = {"type": "object", "properties": properties}
    if required:
        out["required"] = required
    if closed:
        out["additionalProperties"] = False
    return out


def _map(values: dict) -> dict:
    return {"type": "object", "additionalProperties": values}


def _project() -> dict:
    from .field import _CONVENTIONS, _UNITS
    from .fit.levels import OFFSETS
    level = {"anyOf": [{"type": ["number", "null"]}, _of(files._LEVEL_KEYS)]}
    levels = {"type": "array", "items": level}
    shapes = {
        "parameters": _map({"type": ["number", "null"]}),
        "ties": _map(_map(_NUMBER)),
        "bounds": _map({"type": "array", "items": _NUMBER, "minItems": 2, "maxItems": 2}),
        "levels": {"anyOf": [levels, _map(levels)]},
        "data": {"type": "array",
                 "items": _of(files._ENTRY_KEYS, ["name", "file", "recipe"])},
        "search": _of({name: said for name, (_, said) in files._SEARCH.items()}),
    }
    typed = {key: said for keys, _, _, said in files._TYPES for key in keys}
    properties = {"format": {"const": files.PROBLEM},
                  "version": {"enum": [files.VERSION, files.DATA_VERSION, files.POINT_VERSION]},
                  "unit": {"enum": list(_UNITS)}}
    for f in fields(files.Problem):             # a new field without a shape fails here
        properties[f.name] = shapes[f.name] if f.name in shapes else typed[f.name]
    properties["convention"] = {"enum": [n for n in _CONVENTIONS if n != "a"]}
    properties["basis"] = {"enum": ["full", "term", "multiplet"]}
    properties["offset"] = {"enum": list(OFFSETS)}
    return {"title": "starkfield project (problem) file", **_of(properties, ["ion"])}


def _recipe() -> dict:
    from . import recipe
    from ._steps import steps
    every = [_of({"step": {"const": name},
                  **{p: {} for p in list(inspect.signature(run).parameters)[1:]}}, ["step"])
             for name, run in steps().items()]
    shapes = {
        "kind": {"enum": list(recipe.kinds())},
        "columns": _map({"anyOf": [_TEXT, _TEXTS]}),
        "format": {"type": ["string", "null"]},
        "reader": _OBJECT, "units": _OBJECT, "options": _OBJECT, "match": _OBJECT,
        "part": {"type": ["integer", "string", "null"]},
        "steps": {"type": "array", "items": {"anyOf": every}},
        "title": _TEXT, "description": _TEXT,
    }
    properties = {"recipe": {"const": recipe.VERSION}}
    properties |= {f.name: shapes[f.name] for f in fields(recipe.Recipe)}
    return {"title": "starkfield recipe", **_of(properties, ["kind"])}


_MAYBE = {"type": ["number", "null"]}
_LIST, _ANY = {"type": "array"}, {}
#: the keys of "result" of every fit, and those that only a fit of data writes
_FIT = {"method": _TEXT, "params": _OBJECT, "free": _TEXTS, "values": _OBJECT, "errors": _OBJECT,
        "scaled_errors": _OBJECT, "bounds": _OBJECT, "covariance": _LIST, "correlations": _LIST,
        "chi2": _MAYBE, "n_data": _NUMBER, "n_offsets": _NUMBER, "dof": _NUMBER, "rms": _MAYBE,
        "sigma": _MAYBE, "aic": _MAYBE, "bic": _MAYBE, "optimality": _OBJECT,
        "identifiability": _OBJECT, "minima": _LIST, "equivalents": _LIST, "sets": _OBJECT,
        "offset": {"type": ["string", "null"]}, "certificate": {"type": ["object", "null"]},
        "statements": _OBJECT, "table": _LIST, "warnings": _TEXTS}
_DATA = {"state": {"enum": ["single", "local", "several", "open", "unfinished", "failed"]},
         "estimates": _TEXTS, "local_because": _TEXT, "sigma_doubted": _TEXTS,
         "state_text": _TEXT, "stopped": {"type": "boolean"}, "solutions": _LIST,
         "next_solution": {"type": ["object", "null"]}, "advice": {"type": ["array", "null"]},
         "notes": {"type": ["array", "null"]}, "information": _ANY, "linear": _ANY,
         "weak": _ANY, "misfit": _OBJECT, "explained": _ANY, "unscaled_errors": _ANY,
         "sigmas": _OBJECT, "band": _ANY}


def _result() -> dict:
    claim = {key: {"type": kind} for key, kind in headless.CLAIM.items()}
    properties = {
        "format": {"const": files.RESULT}, "version": {"const": files.VERSION},
        "starkfield": _TEXT, "made_with": _TEXT,
        "claim": _of(claim, list(claim)), "warnings": _TEXTS, "notes": _TEXTS,
        "problem": {k: v for k, v in _project().items() if k != "title"},
        "assumed": _map(_LIST), "fitted_by": _TEXT, "levels": _OBJECT, "units": _map(_TEXT),
        "definitions": _map(_TEXT),
        "possible_causes": _TEXTS,
        "result": _of(_FIT | _DATA, ["params", "chi2"]),
    }
    return {"title": "starkfield result of 'fit --json'",
            **_of(properties, ["format", "version", "result"], closed=False)}


def schema(name: str = "project") -> dict:
    """The JSON Schema of "project", "recipe" or "result"."""
    make = {"project": _project, "recipe": _recipe, "result": _result}
    if name not in make:
        raise ValueError(f"there is no schema {name!r}; there are: {', '.join(SCHEMAS)}")
    return {"$schema": _DRAFT, **make[name]()}
