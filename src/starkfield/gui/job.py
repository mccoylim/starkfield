# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""Long work in a process of its own, so that the window stays alive and the work can be stopped:
a fit, a prediction, the search for the cause of a misfit.

The process calls the function that the command line calls (:func:`starkfield.io.run_fit`,
:func:`starkfield.predict.predict`, :func:`starkfield.check.explain`): the same result. What the
package logs as a warning is sent back with it. No Qt here.
"""
from __future__ import annotations

import logging
import multiprocessing
import time
from contextlib import contextmanager

from ..io import parse_problem, run_fit

__all__ = ["Job", "FitJob", "warnings_of_package"]

#: what the work is called in the sentences on its failure
_WHAT = {"fit": "the fit", "predict": "the prediction", "explain": "the search for a cause"}


class _Collect(logging.Handler):
    """Hand every warning of the package to ``take``, those of this thread only."""

    def __init__(self, take, thread: int | None = None):
        super().__init__(logging.WARNING)
        self._take, self._thread = take, thread

    def emit(self, record: logging.LogRecord) -> None:
        if self._thread is None or record.thread == self._thread:
            self._take(record.getMessage())


@contextmanager
def warnings_of_package(take):
    """While inside, every warning that the package logs in this thread goes to ``take``."""
    import threading
    log = logging.getLogger("starkfield")
    handler = _Collect(take, threading.get_ident())
    log.addHandler(handler)
    try:
        yield
    finally:
        log.removeHandler(handler)


def _predict(source, quantity: str, arguments: dict):
    """``source``: a fit result, or (text of a problem file, folder)."""
    from ..predict import predict
    if isinstance(source, tuple):
        source = parse_problem(*source)
    return predict(source, [quantity], **arguments)


def _explain(result, seconds: float):
    from ..check import explain
    return explain(result, max_seconds=seconds)


def _serve(connection, kind: str, work) -> None:
    """Run ``work()`` in the process of the job and send what comes of it."""
    what = _WHAT[kind]
    log = logging.getLogger("starkfield")
    handler = _Collect(lambda text: connection.send(("log", text)))
    log.addHandler(handler)
    try:
        connection.send(("done", work()))
    except (ValueError, KeyError, RuntimeError, ImportError, OSError) as error:
        connection.send(("error", str(error.args[0] if isinstance(error, KeyError) else error)))
    except MemoryError:
        connection.send(("error", f"{what} ran out of memory: use a smaller basis (\"multiplet\" "
                                  "or \"term\"), or set truncate to leave high states out"))
    except Exception as error:                  # a fault of the program: say which, do not hang
        connection.send(("error", f"{what} failed with {type(error).__name__}: {error}"))
    finally:
        log.removeHandler(handler)
        connection.close()


def _child(connection, text: str, folder: str | None, options: dict) -> None:
    """The process of a fit."""
    def progress(step, done, total, lowest):
        connection.send(("progress", (done, total, float(lowest))))

    _serve(connection, "fit",
           lambda: run_fit(parse_problem(text, folder), options, progress)[1])


def _other(connection, kind: str, args: tuple) -> None:
    """The process of a prediction or of the search for a cause."""
    _serve(connection, kind, lambda: {"predict": _predict, "explain": _explain}[kind](*args))


_GOES_ON = ("progress", "log")


class Job:
    """One piece of work in a new process. ``poll`` returns what happened since the last call:
    ("progress", (starts done, starts in all, lowest chi2)), ("log", warning of the package),
    ("done", what it returned) or ("error", sentence); the last two end the job."""

    def __init__(self, kind: str, *args):
        context = multiprocessing.get_context("spawn")
        self.kind = kind
        self._connection, child = context.Pipe(duplex=False)
        target, given = (_child, (child, *args)) if kind == "fit" else (_other, (child, kind, args))
        self._process = context.Process(target=target, args=given, daemon=True)
        self._child = child
        self.over = False
        self.started = self.ended = None

    def start(self) -> None:
        self.started = time.monotonic()
        self._process.start()
        self._child.close()                     # so that the end of the process is seen

    @property
    def elapsed(self) -> float:
        """Seconds since the start, up to the end."""
        if self.started is None:
            return 0.0
        return (self.ended or time.monotonic()) - self.started

    def poll(self) -> list[tuple]:
        events: list[tuple] = []
        if self.over:
            return events
        alive = self._process.is_alive()        # before reading: nothing can come after that
        try:
            while self._connection.poll():
                events.append(self._connection.recv())
                if events[-1][0] not in _GOES_ON:
                    break
        except (EOFError, OSError):
            alive = False
        except Exception as error:              # a result that cannot be read back
            events.append(("error", f"the result of {_WHAT[self.kind]} could not be read: "
                                    f"{error}"))
        if events and events[-1][0] not in _GOES_ON:
            self._end()
        elif not alive and not events:
            self._process.join(1)
            hint = (" Run 'starkfield fit' on the saved project to see the full message."
                    if self.kind == "fit" else "")
            events.append(("error", f"the process of {_WHAT[self.kind]} ended without a result "
                                    f"(exit code {self._process.exitcode}).{hint}"))
            self._end()
        return events

    def stop(self) -> None:
        """End the process now."""
        if not self.over:
            self._process.terminate()
            self._end()

    def _end(self) -> None:
        self.over, self.ended = True, time.monotonic()
        self._process.join(1)
        if self._process.is_alive():
            self._process.kill()
            self._process.join(1)
        self._connection.close()


class FitJob(Job):
    """A fit of the problem file ``text``, whose relative file names start at ``folder``."""

    def __init__(self, text: str, folder: str | None, options: dict):
        super().__init__("fit", text, folder, options)
