"""HTTP surface (contracts/api.ts): scratch files per job, jobs run one at a time in the engine process, SSE status, /health.

The media service's shape: PUT/GET/DELETE /files (GET also /files/:job/:folder/:name, a file in a sub-folder the op writes,
such as live/ while it runs), POST /jobs (idempotent by id), GET /jobs/:id, its events and cancel. Every error
body is `{ "error": message }`. Ops are the modules of `anatomy.ops` (discovered on first use, so importing this stays cheap).

The ops run in one engine process (`Engine`) beside this one, which keeps its memory (the build cache) between jobs. A cancel
flags the running op, which ends at its next progress or check; one that has not ended GRACE_S later is killed with the engine
process (a hard stop: nothing it does can hold it), and the next job starts a fresh engine.
"""
from __future__ import annotations

import asyncio
import atexit
import importlib
import json
import multiprocessing
import os
import platform
import queue
import shutil
import threading
import time
import traceback
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any, Callable

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.routing import Route

from .job import Cancelled, Job, _checked

TERMINAL = ("succeeded", "failed", "cancelled")
# A running op still going this long after its cancel is killed with the engine process.
GRACE_S = 2.0
# How often the job thread looks at the engine's messages and the cancel flag.
POLL_S = 0.1
RETENTION_S = 24 * 60 * 60
HEARTBEAT_S = 15.0
# The libraries /health reports, by distribution name (open3d-cpu on x86-64, open3d elsewhere).
LIBRARIES = ("numpy", "scipy", "trimesh", "open3d-cpu", "open3d", "libigl", "wildmeshing", "tetgen", "manifold3d", "pymeshlab",
             "xatlas", "networkx", "potpourri3d", "scikit-image", "pillow", "starlette", "pygltflib")
MIME = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp", "json": "application/json",
        "glb": "model/gltf-binary", "gltf": "model/gltf+json", "obj": "model/obj", "stl": "model/stl", "ply": "application/x-ply",
        "txt": "text/plain", "csv": "text/csv", "npy": "application/octet-stream", "npz": "application/octet-stream"}


def mime_for(name: str) -> str:
    return MIME.get(name.rsplit(".", 1)[-1].lower(), "application/octet-stream") if "." in name else "application/octet-stream"


def fail(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


def now_ms() -> int:
    return int(time.time() * 1000)


def plain(value: Any) -> Any:
    """`value` as a job status may carry it: a number that is not finite (NaN, an infinity) becomes None, numpy scalars and
    arrays become plain numbers and lists, tuples lists. An op's answer or watch state must never make its status unreadable:
    JSON has no NaN, and a status that cannot be written reads to Conductor as an unreachable worker."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, bool) or value is None or isinstance(value, (str, int)):
        return value
    if isinstance(value, float):
        return value if value == value and value not in (float("inf"), float("-inf")) else None
    tolist = getattr(value, "tolist", None)  # numpy scalars and arrays
    if callable(tolist):
        return plain(tolist())
    return value


def library_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for dist in LIBRARIES:
        try:
            versions[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            pass
    return versions


def _load(engine: str) -> Callable[[], dict[str, Callable]]:
    """The function an engine spec names (`module:function`), which answers the ops by name."""
    module, _, name = engine.partition(":")
    return getattr(importlib.import_module(module), name or "discover")


def _engine_main(conn, engine: str) -> None:
    """The engine process: runs the ops one at a time as the HTTP process hands them over (`run`), sending each one's progress
    (`report`), its shown state (`show`) and its end (`done`: state, error, result, outputs); a `cancel` flags a running op."""
    ops = _load(engine)()
    cancelled: set[str] = set()
    runs: queue.Queue = queue.Queue()
    sending = threading.Lock()

    def send(*message: Any) -> None:
        with sending:
            conn.send(message)

    def read() -> None:
        while True:
            try:
                message = conn.recv()
            except (EOFError, OSError):
                os._exit(0)  # the HTTP process is gone
            if message[0] == "cancel":
                cancelled.add(message[1])
            else:
                runs.put(message)

    threading.Thread(target=read, name="engine-reader", daemon=True).start()
    while True:
        _, job_id, op, params, inputs, folder = runs.get()
        folder = Path(folder)
        job = Job(id=job_id, op=op, params=params, inputs=inputs, folder=folder,
                  report=lambda stage, value, maximum: send("report", str(stage), float(value), float(maximum)),
                  cancelled=lambda job_id=job_id: job_id in cancelled, publish=lambda data: send("show", data))
        state, error, result, outputs = _run_op(ops, job, inputs, folder)
        send("done", state, error, result, outputs)


def _run_op(ops: dict[str, Callable], job: Job, inputs: list[str], folder: Path):
    """Runs one op: (state, error, result, outputs); outputs are listed on success and removed on failure or cancellation."""
    state, error, result, outputs = "failed", None, None, None
    try:
        folder.mkdir(parents=True, exist_ok=True)
        missing = [n for n in inputs if not (folder / n).is_file()]
        if missing:
            raise ValueError(f"Not uploaded: {', '.join(missing)}.")
        answer = ops[job.op](job)
        job.check()
        if answer is not None and not isinstance(answer, dict):
            raise TypeError(f"The op {job.op!r} answered {type(answer).__name__}, not a JSON object.")
        result = answer or {}
        outputs = [{"name": n, "mime": mime_for(n), "size": (folder / n).stat().st_size}
                   for n in job.outputs if (folder / n).is_file()]
        state = "succeeded"
    except Cancelled:
        state = "cancelled"
    except Exception as e:
        traceback.print_exc()
        error = str(e) or e.__class__.__name__
    if state != "succeeded":
        for name in job.outputs:
            if name not in inputs:
                (folder / name).unlink(missing_ok=True)
    try:
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    return state, error, result, outputs


class Engine:
    """The process the ops run in (`engine` names the function answering them), started with the first job and kept, with its
    memory, for the next. `run` hands it one job and relays what it says until the job ends; a cancelled job that has not ended
    GRACE_S after its cancel is killed with the process."""

    def __init__(self, engine: str):
        self.engine = engine
        self.context = multiprocessing.get_context("spawn")
        self.process = None
        self.conn = None
        atexit.register(self.kill)

    def _start(self) -> None:
        parent, child = self.context.Pipe()
        self.process = self.context.Process(target=_engine_main, args=(child, self.engine), name="anatomy-engine", daemon=False)
        self.process.start()
        child.close()
        self.conn = parent

    def kill(self) -> None:
        """Ends the engine process at once (SIGKILL); the next job starts a new one."""
        if self.process is not None:
            self.process.kill()
            self.process.join(5)
        if self.conn is not None:
            self.conn.close()
        self.process = self.conn = None

    def run(self, entry: "Entry", folder: Path, report: Callable[[str, float, float], None], show: Callable[[dict], None]):
        if self.process is None or not self.process.is_alive():
            self.kill()
            self._start()
        self.conn.send(("run", entry.id, entry.op, entry.params, entry.inputs, str(folder)))
        asked: float | None = None
        while True:
            if entry.cancel.is_set():
                if asked is None:
                    asked = time.monotonic()
                    try:
                        self.conn.send(("cancel", entry.id))
                    except OSError:
                        pass
                elif time.monotonic() - asked > GRACE_S:
                    self.kill()
                    return "cancelled", None, None, None
            try:
                ready = self.conn.poll(POLL_S)
            except (EOFError, OSError):
                ready = False
            if not ready:
                if not self.process.is_alive():
                    code = self.process.exitcode
                    self.kill()
                    return "failed", f"The anatomy engine stopped (exit code {code}).", None, None
                continue
            try:
                message = self.conn.recv()
            except (EOFError, OSError):
                continue  # the next round sees the process gone
            if message[0] == "report":
                report(*message[1:])
            elif message[0] == "show":
                show(message[1])
            elif message[0] == "done":
                return message[1], message[2], message[3], message[4]


@dataclass
class Entry:
    id: str
    op: str
    params: dict[str, Any]
    inputs: list[str]
    status: dict[str, Any]
    cancel: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)
    listeners: set = field(default_factory=set)


class Jobs:
    """The job table and its one worker thread. Every status change is copied to the job's SSE listeners."""

    def __init__(self, data: Path, ops: Callable[[], dict[str, Callable]], engine: Engine | None = None):
        self.data = data
        self.ops = ops
        self.engine = engine
        self.lock = threading.Lock()
        self.entries: dict[str, Entry] = {}
        self.pending: queue.Queue[str] = queue.Queue()
        self.worker: threading.Thread | None = None

    def folder(self, job_id: str) -> Path:
        return self.data / _checked(job_id)

    def snapshot(self, entry: Entry) -> dict[str, Any]:
        s = dict(entry.status)
        s["progress"] = dict(s["progress"])
        if "outputs" in s:
            s["outputs"] = [dict(o) for o in s["outputs"]]
        return s

    def emit(self, entry: Entry) -> None:
        """Hands the current status to every listener (each is an asyncio queue on its own loop). Call with the lock held."""
        status = self.snapshot(entry)
        for loop, q in list(entry.listeners):
            try:
                loop.call_soon_threadsafe(q.put_nowait, status)
            except RuntimeError:  # the listener's loop is gone
                entry.listeners.discard((loop, q))

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self.lock:
            entry = self.entries.get(job_id)
            return self.snapshot(entry) if entry else None

    def submit(self, body: Any) -> dict[str, Any]:
        """Queues a job, or returns the existing one with that id. Raises ValueError for a bad request."""
        if not isinstance(body, dict):
            raise ValueError("Expected a JSON job request.")
        job_id = body.get("id")
        if not isinstance(job_id, str):
            raise ValueError("The job needs an id.")
        _checked(job_id)
        with self.lock:
            self.forget_expired()
            if job_id in self.entries:
                return self.snapshot(self.entries[job_id])
        op, params, inputs = body.get("op"), body.get("params", {}), body.get("inputs", [])
        if not isinstance(op, str) or op not in self.ops():
            raise ValueError(f"Unknown op {op!r}; this worker has {', '.join(sorted(self.ops())) or 'none'}.")
        if not isinstance(params, dict):
            raise ValueError("params must be a JSON object.")
        if not isinstance(inputs, list) or not all(isinstance(n, str) for n in inputs):
            raise ValueError("inputs must be a list of scratch file names.")
        for name in inputs:
            _checked(name)
        with self.lock:
            if job_id in self.entries:  # posted twice at once
                return self.snapshot(self.entries[job_id])
            entry = Entry(job_id, op, params, list(inputs), {
                "id": job_id, "op": op, "state": "queued", "progress": {"stage": "queued", "value": 0, "max": 1}, "error": None})
            self.entries[job_id] = entry
            if self.worker is None or not self.worker.is_alive():
                self.worker = threading.Thread(target=self.loop, name="anatomy-job", daemon=True)
                self.worker.start()
            self.pending.put(job_id)
            return self.snapshot(entry)

    def cancel(self, job_id: str) -> dict[str, Any] | None:
        """A queued job is cancelled at once; a running one is flagged and ends at its op's next progress/check, or is killed
        with the engine process GRACE_S later."""
        with self.lock:
            entry = self.entries.get(job_id)
            if entry is None:
                return None
            if entry.status["state"] not in TERMINAL:
                entry.cancel.set()
                if entry.status["state"] == "queued":
                    self.finish(entry, "cancelled")
            return self.snapshot(entry)

    def subscribe(self, job_id: str, loop: asyncio.AbstractEventLoop) -> tuple[asyncio.Queue, dict[str, Any]] | None:
        with self.lock:
            entry = self.entries.get(job_id)
            if entry is None:
                return None
            q: asyncio.Queue = asyncio.Queue()
            entry.listeners.add((loop, q))
            return q, self.snapshot(entry)

    def unsubscribe(self, job_id: str, q: asyncio.Queue) -> None:
        with self.lock:
            entry = self.entries.get(job_id)
            if entry:
                entry.listeners = {(l, x) for l, x in entry.listeners if x is not q}

    def delete_files(self, job_id: str) -> int:
        """Cancels the job (waiting for a running op to stop), forgets it and removes its scratch folder; the files removed."""
        folder = self.folder(job_id)
        with self.lock:
            entry = self.entries.get(job_id)
        if entry is not None:
            self.cancel(job_id)
            entry.done.wait(60)  # a queued job is already done; a running one stops at its op's next check
            with self.lock:
                self.entries.pop(job_id, None)
        if not folder.is_dir():
            return 0
        deleted = sum(1 for p in folder.iterdir())
        shutil.rmtree(folder, ignore_errors=True)
        return deleted

    def forget_expired(self) -> None:
        cutoff = now_ms() - RETENTION_S * 1000
        for job_id in [k for k, e in self.entries.items() if e.status.get("endedAt", now_ms()) < cutoff]:
            del self.entries[job_id]

    def finish(self, entry: Entry, state: str, error: str | None = None) -> None:
        """Ends a job (lock held): its state, end time and error, then a last status to its listeners."""
        entry.status["state"] = state
        entry.status["endedAt"] = now_ms()
        if error:
            entry.status["error"] = {"message": error}
        entry.done.set()
        self.emit(entry)

    def report(self, entry: Entry, stage: str, value: float, maximum: float) -> None:
        with self.lock:
            # progress is numbers by contract: a value that is not finite reads as none done
            progress = {"stage": str(stage), "value": plain(float(value)) or 0.0, "max": plain(float(maximum)) or 0.0}
            if progress != entry.status["progress"]:
                entry.status["progress"] = progress
                self.emit(entry)

    def show(self, entry: Entry, data: dict[str, Any]) -> None:
        """The op's latest `watch` state goes on its status (replacing the last) and to its listeners."""
        with self.lock:
            entry.status["watch"] = plain(data)
            self.emit(entry)

    def loop(self) -> None:
        while True:
            job_id = self.pending.get()
            with self.lock:
                entry = self.entries.get(job_id)
                if entry is None or entry.status["state"] != "queued":
                    continue
                entry.status["state"] = "running"
                entry.status["startedAt"] = now_ms()
                entry.status["progress"] = {"stage": "starting", "value": 0, "max": 1}
                self.emit(entry)
            self.run(entry)

    def run(self, entry: Entry) -> None:
        """Runs one op, in the engine process (or, without one, on this thread), and ends the job with its outcome."""
        folder = self.folder(entry.id)
        report = lambda stage, value, maximum: self.report(entry, stage, value, maximum)  # noqa: E731
        show = lambda data: self.show(entry, data)  # noqa: E731
        if self.engine is not None:
            try:
                folder.mkdir(parents=True, exist_ok=True)
                state, error, result, outputs = self.engine.run(entry, folder, report, show)
            except Exception as e:
                traceback.print_exc()
                self.engine.kill()
                state, error, result, outputs = "failed", str(e) or e.__class__.__name__, None, None
        else:
            job = Job(id=entry.id, op=entry.op, params=entry.params, inputs=entry.inputs, folder=folder, report=report,
                      cancelled=entry.cancel.is_set, publish=show)
            state, error, result, outputs = _run_op(self.ops(), job, entry.inputs, folder)
        with self.lock:
            if state == "succeeded":
                entry.status["result"] = plain(result)
                entry.status["outputs"] = outputs
                entry.status["progress"] = {"stage": "done", "value": 1, "max": 1}
            self.finish(entry, state, error)


def create_app(ops: dict[str, Callable] | None = None, data: str | Path | None = None, engine: str | None = None) -> Starlette:
    """The app. `ops` replaces discovery and runs them on the job thread (tests); `engine` names the function the engine process
    answers the ops with (default `anatomy.ops:discover`); `data` replaces ANATOMY_DATA."""
    table: dict[str, dict[str, Callable]] = {}
    spec = None if ops is not None else engine or "anatomy.ops:discover"

    def get_ops() -> dict[str, Callable]:
        if "ops" not in table:
            table["ops"] = dict(ops) if ops is not None else _load(spec)()
        return table["ops"]

    jobs = Jobs(Path(data or os.environ.get("ANATOMY_DATA", "/data")), get_ops, Engine(spec) if spec else None)

    def checked(*names: str) -> str | None:
        for name in names:
            try:
                _checked(name)
            except ValueError as e:
                return str(e)
        return None

    async def health(request: Request):
        return JSONResponse({"ok": True, "ops": sorted(get_ops()), "versions": library_versions()})

    async def put_file(request: Request):
        job_id, name = request.path_params["job"], request.path_params["name"]
        if bad := checked(job_id, name):
            return fail(400, bad)
        folder = jobs.folder(job_id)
        folder.mkdir(parents=True, exist_ok=True)
        part, target = folder / f"{name}.part", folder / name
        try:
            with part.open("wb") as f:
                async for chunk in request.stream():
                    f.write(chunk)
            part.replace(target)
        except BaseException:
            part.unlink(missing_ok=True)
            raise
        return JSONResponse({"name": name, "size": target.stat().st_size})

    async def get_file(request: Request):
        job_id, name = request.path_params["job"], request.path_params["name"]
        if bad := checked(job_id, name):
            return fail(400, bad)
        path = jobs.folder(job_id) / name
        if not path.is_file():
            return fail(404, "Not found.")
        return FileResponse(path, media_type=mime_for(name))

    async def get_nested_file(request: Request):
        job_id, sub, name = request.path_params["job"], request.path_params["folder"], request.path_params["name"]
        if bad := checked(job_id, sub, name):
            return fail(400, bad)
        root = jobs.folder(job_id).resolve()
        path = (root / sub / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            return fail(404, "Not found.")
        return FileResponse(path, media_type=mime_for(name))

    async def delete_files(request: Request):
        job_id = request.path_params["job"]
        if bad := checked(job_id):
            return fail(400, bad)
        return JSONResponse({"deleted": await asyncio.to_thread(jobs.delete_files, job_id)})

    async def post_job(request: Request):
        try:
            body = await request.json()
        except Exception:
            return fail(400, "Expected a JSON job request.")
        try:
            return JSONResponse(jobs.submit(body))
        except ValueError as e:
            return fail(400, str(e))

    async def get_job(request: Request):
        job_id = request.path_params["id"]
        if bad := checked(job_id):
            return fail(400, bad)
        status = jobs.get(job_id)
        return JSONResponse(status) if status else fail(404, "Unknown job.")

    async def cancel_job(request: Request):
        job_id = request.path_params["id"]
        if bad := checked(job_id):
            return fail(400, bad)
        status = jobs.cancel(job_id)
        return JSONResponse(status) if status else fail(404, "Unknown job.")

    async def job_events(request: Request):
        job_id = request.path_params["id"]
        if bad := checked(job_id):
            return fail(400, bad)
        subscribed = jobs.subscribe(job_id, asyncio.get_running_loop())
        if subscribed is None:
            return fail(404, "Unknown job.")
        q, current = subscribed

        async def stream():
            try:
                status = current
                while True:
                    yield f"event: status\ndata: {json.dumps(status)}\n\n"
                    if status["state"] in TERMINAL:
                        return
                    while True:
                        try:
                            status = await asyncio.wait_for(q.get(), HEARTBEAT_S)
                            break
                        except asyncio.TimeoutError:
                            yield ": keep-alive\n\n"
            finally:
                jobs.unsubscribe(job_id, q)

        return StreamingResponse(stream(), media_type="text/event-stream", headers={"cache-control": "no-cache"})

    app = Starlette(routes=[
        Route("/health", health),
        Route("/files/{job}/{name}", put_file, methods=["PUT"]),
        Route("/files/{job}/{name}", get_file, methods=["GET", "HEAD"]),
        Route("/files/{job}/{folder}/{name}", get_nested_file, methods=["GET", "HEAD"]),
        Route("/files/{job}", delete_files, methods=["DELETE"]),
        Route("/jobs", post_job, methods=["POST"]),
        Route("/jobs/{id}", get_job),
        Route("/jobs/{id}/events", job_events),
        Route("/jobs/{id}/cancel", cancel_job, methods=["POST"]),
    ])
    app.state.jobs = jobs
    return app


app = create_app()
