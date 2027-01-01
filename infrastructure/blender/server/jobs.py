"""Thread-safe job state. This module never imports or accesses bpy."""

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from threading import Event, RLock
import uuid


TERMINAL_STATES = frozenset({"succeeded", "failed", "cancelled"})


def now():
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Job:
    tool: str
    arguments: dict
    workspace: str
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    state: str = "queued"
    progress: float = 0.0
    message: str = "Queued"
    created_at: str = field(default_factory=now)
    started_at: str | None = None
    finished_at: str | None = None
    result: object = None
    error: dict | None = None
    cancel_event: Event = field(default_factory=Event)

    def snapshot(self):
        return {
            "id": self.id,
            "tool": self.tool,
            "state": self.state,
            "progress": self.progress,
            "message": self.message,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "cancellation_requested": self.cancel_event.is_set(),
            "result": self.result,
            "error": self.error,
        }


class JobStore:
    def __init__(self, queue_limit=8, history_limit=128):
        self._jobs = {}
        self._queue = deque()
        self._lock = RLock()
        self._queue_limit = queue_limit
        self._history_limit = history_limit
        self.shutdown_requested = Event()
        self.active_jobs = set()

    def submit(self, tool, arguments, workspace):
        with self._lock:
            if self.shutdown_requested.is_set():
                raise RuntimeError("The server is shutting down")
            self._queue = deque(key for key in self._queue if key in self._jobs and self._jobs[key].state == "queued")
            queued = sum(job.state == "queued" for job in self._jobs.values())
            if queued >= self._queue_limit:
                raise RuntimeError("The job queue is full")
            terminal = [key for key, job in self._jobs.items() if job.state in TERMINAL_STATES]
            while len(self._jobs) >= self._history_limit and terminal:
                del self._jobs[terminal.pop(0)]
            job = Job(tool, arguments, str(workspace))
            self._jobs[job.id] = job
            self._queue.append(job.id)
            return job.snapshot()

    def next_job(self):
        with self._lock:
            while self._queue:
                job = self._jobs.get(self._queue.popleft())
                if job is not None and job.state == "queued":
                    job.state = "running"
                    job.message = "Starting"
                    job.started_at = now()
                    self.active_jobs.add(job.id)
                    return job
            return None

    def get(self, job_id):
        with self._lock:
            job = self._jobs.get(job_id)
            return job.snapshot() if job else None

    def progress(self, job_id, fraction, message):
        with self._lock:
            job = self._jobs[job_id]
            job.progress = max(job.progress, min(1.0, max(0.0, float(fraction))))
            job.message = str(message)[:512]

    def finish(self, job_id, state, result=None, error=None):
        with self._lock:
            job = self._jobs[job_id]
            job.state = state
            job.finished_at = now()
            job.result = result
            job.error = error
            job.message = {"succeeded": "Complete", "failed": "Failed", "cancelled": "Cancelled"}[state]
            if state == "succeeded":
                job.progress = 1.0
            self.active_jobs.discard(job_id)

    def cancel(self, job_id):
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.state not in TERMINAL_STATES:
                job.cancel_event.set()
                if job.state == "queued":
                    self.finish(job_id, "cancelled")
            return job.snapshot()

    def shutdown(self):
        with self._lock:
            self.shutdown_requested.set()
            for job in self._jobs.values():
                self.cancel(job.id)

    def health(self):
        with self._lock:
            return {
                "status": "stopping" if self.shutdown_requested.is_set() else "ready",
                "active_job": next(iter(self.active_jobs), None),
                "active_jobs": len(self.active_jobs),
                "queued_jobs": sum(job.state == "queued" for job in self._jobs.values()),
                "retained_jobs": len(self._jobs),
            }
