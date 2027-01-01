"""Failures of the grow ops in plain words: every step of an op runs inside `step(what)`, so whatever goes wrong reaches the app
as one sentence that names what could not be done, never a Python message.

The engine's own refusals (`ValueError`s whose message is a sentence) pass through with the step named before them; anything
else becomes the step and a plain reason.
"""

from __future__ import annotations

from contextlib import contextmanager

from anatomy.job import Cancelled


class GrowError(ValueError):
    """A grow op's failure, already in words."""


def _sentence(message: str) -> bool:
    return bool(message) and message[0].isupper() and message.rstrip().endswith((".", "?", ")"))


@contextmanager
def step(what: str):
    """Runs a step; a failure inside becomes `GrowError("<what>: <reason>")`."""
    try:
        yield
    except (GrowError, Cancelled):
        raise
    except ValueError as error:
        reason = str(error)
        if _sentence(reason):
            raise GrowError(f"{what}: {reason}") from error
        raise GrowError(f"{what}: a measurement the rules need came out empty, so this shape could not be read as a "
                        "standing biped in a T or A pose.") from error
    except MemoryError as error:
        raise GrowError(f"{what}: the worker ran out of memory.") from error
    except Exception as error:  # noqa: BLE001 - every other failure is reported in words too
        raise GrowError(f"{what}: the computation failed unexpectedly ({type(error).__name__}); the run's log has the details.") from error
