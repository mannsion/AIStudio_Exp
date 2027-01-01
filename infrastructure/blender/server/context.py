"""Bounded filesystem and cooperative cancellation for a single Blender job."""

from contextlib import contextmanager
from pathlib import Path
import os
import uuid


class JobCancelled(Exception):
    pass


class JobContext:
    def __init__(self, workspace, job, store):
        self.workspace = Path(workspace).resolve()
        self.job_id = job.id
        self._job = job
        self._store = store
        self._inputs = set()

    def _resolve(self, value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("A non-empty file path is required")
        candidate = Path(value).expanduser()
        path = (candidate if candidate.is_absolute() else self.workspace / candidate).resolve()
        if not path.is_relative_to(self.workspace):
            raise ValueError("File paths must stay inside the job workspace")
        return path

    def resolve_input(self, value, extensions=None):
        path = self._resolve(value)
        if not path.is_file():
            raise ValueError(f"Input file does not exist: {path}")
        if extensions and path.suffix.lower() not in extensions:
            raise ValueError(f"Input extension must be one of: {', '.join(sorted(extensions))}")
        self._inputs.add(path)
        return path

    def resolve_output(self, value, extensions=None):
        path = self._resolve(value)
        if path in self._inputs:
            raise ValueError("An output cannot replace the source input")
        if extensions and path.suffix.lower() not in extensions:
            raise ValueError(f"Output extension must be one of: {', '.join(sorted(extensions))}")
        if path.exists() and not path.is_file():
            raise ValueError("An output must be a file")
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def progress(self, fraction, message=""):
        self.check_cancelled()
        self._store.progress(self.job_id, fraction, message)

    def check_cancelled(self):
        if self._job.cancel_event.is_set():
            raise JobCancelled("Cancellation requested")

    @contextmanager
    def atomic_output(self, value, extensions=None):
        destination = self.resolve_output(str(value), extensions)
        temporary = destination.with_name(f".{destination.stem}.{uuid.uuid4().hex}{destination.suffix}")
        try:
            yield temporary
            self.check_cancelled()
            if not temporary.is_file() or temporary.stat().st_size == 0:
                raise RuntimeError("The operation did not produce a non-empty output")
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)

