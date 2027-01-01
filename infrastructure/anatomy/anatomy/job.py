"""One anatomy job as an op sees it: its params, its scratch folder, progress and cancellation.

An op is a module `anatomy/ops/<name>.py` that defines `OP = '<name>'` and `run(job: Job) -> dict`. It reads its inputs with
`job.input(name)`, writes every output file through `job.output(name)` (only those are listed back), reports progress with
`job.progress(stage, value, maximum)` (which also raises `Cancelled` once the job was cancelled), may show what it works out
as it goes with `job.watch(data)` (a camera tried and the overlap it gave: the app draws it live) and returns its JSON answer.
A failure is an exception whose message says what went wrong in words; the service records it on the job.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
# The fastest a job shows its work: ten states a second is smooth to watch and costs the op nothing.
WATCH_S = 0.1


class Cancelled(Exception):
    """The job was cancelled; raised from `Job.check()` and `Job.progress()`."""


def _checked(name: str) -> str:
    if not _NAME.match(name) or ".." in name:
        raise ValueError(f"{name!r} is not a scratch file name.")
    return name


@dataclass
class Job:
    id: str
    op: str
    params: dict[str, Any]
    inputs: list[str]
    folder: Path
    report: Callable[[str, float, float], None] = lambda stage, value, maximum: None
    cancelled: Callable[[], bool] = lambda: False
    outputs: list[str] = field(default_factory=list)
    publish: Callable[[dict[str, Any]], None] = lambda data: None
    _watched: float = field(default=0.0, repr=False)

    def input(self, name: str) -> Path:
        """The path of an input the job was posted with."""
        if name not in self.inputs:
            raise ValueError(f"The job has no input named {name!r}.")
        path = self.folder / _checked(name)
        if not path.is_file():
            raise ValueError(f"The input {name!r} was not uploaded.")
        return path

    def output(self, name: str) -> Path:
        """The path to write an output to; the file is listed in the job's outputs once the op returns."""
        path = self.folder / _checked(name)
        if name not in self.outputs:
            self.outputs.append(name)
        return path

    def check(self) -> None:
        if self.cancelled():
            raise Cancelled()

    def progress(self, stage: str, value: float, maximum: float) -> None:
        self.report(stage, value, maximum)
        self.check()

    def watch(self, data: dict[str, Any], force: bool = False) -> None:
        """Shows what the op works out now (JSON) to whoever follows the job, at most every `WATCH_S` unless `force`; checks cancellation."""
        moment = time.monotonic()
        if force or moment - self._watched >= WATCH_S:
            self._watched = moment
            self.publish(data)
        self.check()
