"""A fit in a process of its own, so that the window stays alive and the fit can be stopped.

The process gets the project as the text of a problem file and calls the function that
``starkfield fit`` calls (:func:`starkfield.io.run_fit`): the same result. No Qt here.
"""
from __future__ import annotations

import multiprocessing
import time

from ..io import parse_problem, run_fit

__all__ = ["FitJob"]


def _child(connection, text: str, folder: str | None, options: dict) -> None:
    def progress(step, done, total, lowest):
        connection.send(("progress", (done, total, float(lowest))))

    try:
        connection.send(("done", run_fit(parse_problem(text, folder), options, progress)[1]))
    except (ValueError, KeyError, RuntimeError, ImportError, OSError) as error:
        connection.send(("error", str(error.args[0] if isinstance(error, KeyError) else error)))
    except MemoryError:
        connection.send(("error", "the fit ran out of memory: use a smaller basis (\"multiplet\" "
                                  "or \"term\"), or set truncate to leave high states out"))
    except Exception as error:                  # a fault of the program: say which, do not hang
        connection.send(("error", f"the fit failed with {type(error).__name__}: {error}"))
    finally:
        connection.close()


class FitJob:
    """One fit in a new process. ``poll`` returns what happened since the last call:
    ("progress", (starts done, starts in all, lowest chi2)), ("done", result) or
    ("error", sentence); the last two end the job."""

    def __init__(self, text: str, folder: str | None, options: dict):
        context = multiprocessing.get_context("spawn")
        self._connection, child = context.Pipe(duplex=False)
        self._process = context.Process(target=_child, args=(child, text, folder, options),
                                        daemon=True)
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
                if events[-1][0] != "progress":
                    break
        except (EOFError, OSError):
            alive = False
        except Exception as error:              # a result that cannot be read back
            events.append(("error", f"the result of the fit could not be read: {error}"))
        if events and events[-1][0] != "progress":
            self._end()
        elif not alive and not events:
            self._process.join(1)
            events.append(("error", "the fit process ended without a result (exit code "
                                    f"{self._process.exitcode}). Run 'starkfield fit' on the saved "
                                    "project to see the full message."))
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
