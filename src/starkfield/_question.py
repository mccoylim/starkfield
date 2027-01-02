# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""A :class:`Question`: an input that nothing states and that is never assumed.

It is a ``ValueError`` whose message asks, so that a caller that knows nothing of it behaves as
before; ``options`` lists the answers for a program that reads them.
"""
from __future__ import annotations

import re
import shlex

__all__ = ["Question", "WrongArguments", "offer", "question_in", "quoted"]


class WrongArguments(ValueError):
    """Arguments that cannot be used as given: not a fault of the data or of a calculation."""


def quoted(word: str) -> str:
    """``word`` as one argument of a command line or one word of a [data] line."""
    if re.fullmatch(r"[\w@%+=:,./^-]+", word):
        return word
    return f'"{word}"' if not re.search(r'["$`\\]', word) else shlex.quote(word)


class Question(ValueError):
    """options : [{"name", "answer", "means"}]; answer None: a value that the user has to give.
    An entry may say in "give" how it is given where ``--set name=answer`` is not the way."""

    def __init__(self, message: str, options: list[dict]):
        super().__init__(message)
        self.options = options
        self.dataset = ""                   # of a project: whose value is missing


def offer(name: str, answers: dict, give: str | None = None) -> list[dict]:
    """The options of one name; ``answers``: {answer: what it means}."""
    extra = {} if give is None else {"give": give}
    return [{"name": name, "answer": a, "means": m, **extra} for a, m in answers.items()]


def question_in(error: BaseException | None) -> Question | None:
    """The question that ``error`` asks: itself, or one that it repeats in its message (the
    layers above a question put a file or a data set before it)."""
    message, inner = str(error), error
    while inner is not None:
        if isinstance(inner, Question) and str(inner) in message:
            return inner
        inner = inner.__cause__ or inner.__context__
    return None
