"""Blender worker pool: pure supervision, no bpy. Workers are `blender -b --factory-startup --python worker.py` processes;
a job travels over a Unix socket (stdlib `multiprocessing.connection`: Blender's Python has no zmq) and big arrays travel in
`multiprocessing.shared_memory` (name, shape and dtype in the message; the creator unlinks)."""

from multiprocessing import shared_memory
from multiprocessing.connection import Listener
from pathlib import Path
from threading import Thread
import os
import secrets
import shutil
import subprocess
import tempfile
import time
import traceback

DEFAULT_MAX_JOBS = 25
DEFAULT_MAX_RSS_MB = 4096
SHM_KEY = "__shm__"


def default_worker_count(env=None, cpus=None):
    """BLENDER_WORKERS, else 1 on GPU (BLENDER_DEVICE/BLENDER_GPU/CUDA_VISIBLE_DEVICES), else max(1, cpu_count // 8)."""
    environ = env if env is not None else os.environ
    value = environ.get("BLENDER_WORKERS", "").strip()
    if value:
        try:
            return max(1, min(64, int(value)))
        except ValueError:
            pass
    for key in ("BLENDER_DEVICE", "BLENDER_GPU", "CUDA_VISIBLE_DEVICES"):
        dev = environ.get(key, "").strip()
        if dev and dev.lower() not in ("cpu", "void"):
            return 1
    return max(1, (cpus if cpus is not None else os.cpu_count() or 1) // 8)


def read_rss_bytes():
    """This process's resident set (Linux /proc); 0 where it cannot be read, which never triggers a recycle."""
    try:
        with open("/proc/self/statm") as handle:
            return int(handle.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError, AttributeError):
        return 0


class RecyclePolicy:
    """A worker is replaced after `max_jobs` jobs or when its RSS passes `max_rss_bytes` (0 disables a limit)."""

    def __init__(self, max_jobs=DEFAULT_MAX_JOBS, max_rss_bytes=DEFAULT_MAX_RSS_MB * 1024 * 1024):
        self.max_jobs = max_jobs
        self.max_rss_bytes = max_rss_bytes
        self.jobs = 0
        self.rss = 0

    @classmethod
    def from_env(cls, env=None):
        env = env if env is not None else os.environ
        def number(name, fallback):
            try:
                return max(0, int(env.get(name, fallback)))
            except ValueError:
                return fallback
        return cls(number("BLENDER_WORKER_MAX_JOBS", DEFAULT_MAX_JOBS), number("BLENDER_WORKER_MAX_RSS_MB", DEFAULT_MAX_RSS_MB) * 1024 * 1024)

    def record(self, rss):
        self.jobs += 1
        self.rss = rss

    def should_recycle(self):
        return (self.max_jobs > 0 and self.jobs >= self.max_jobs) or (self.max_rss_bytes > 0 and self.rss > self.max_rss_bytes)

    def reset(self):
        self.jobs = 0
        self.rss = 0


def pack(value, created):
    """Replace every numpy array in a message with a shared-memory descriptor; `created` collects the blocks to unlink."""
    if hasattr(value, "dtype") and hasattr(value, "shape") and hasattr(value, "tobytes"):
        block = shared_memory.SharedMemory(create=True, size=max(1, value.nbytes))
        created.append(block)
        block.buf[:value.nbytes] = value.tobytes()
        return {SHM_KEY: block.name, "shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, dict):
        return {key: pack(item, created) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [pack(item, created) for item in value]
    return value


def unpack(value):
    """The inverse of `pack`: arrays are copied out of the block, which the receiver only closes (the creator unlinks)."""
    if isinstance(value, dict):
        if SHM_KEY in value:
            import numpy
            block = shared_memory.SharedMemory(name=value[SHM_KEY])
            try:
                dtype = numpy.dtype(value["dtype"])
                count = 1
                for size in value["shape"]:
                    count *= size
                return numpy.frombuffer(block.buf, dtype=dtype, count=count).reshape(value["shape"]).copy()
            finally:
                block.close()
        return {key: unpack(item) for key, item in value.items()}
    if isinstance(value, list):
        return [unpack(item) for item in value]
    return value


def release(created):
    for block in created:
        try:
            block.close()
            block.unlink()
        except (FileNotFoundError, OSError):
            pass
    created.clear()


class WorkerProcess:
    """One Blender process and its socket. `spawn` blocks until the worker has connected."""

    def __init__(self, command, directory, index):
        self.command = command
        self.directory = directory
        self.index = index
        self.process = None
        self.connection = None
        self.policy = None

    def spawn(self, timeout=120):
        address = str(Path(self.directory) / f"w{self.index}-{secrets.token_hex(4)}.sock")
        key = secrets.token_bytes(16)
        listener = Listener(address, family="AF_UNIX", authkey=key)
        try:
            env = {**os.environ, "BLENDER_WORKER_SOCKET": address, "BLENDER_WORKER_KEY": key.hex()}
            self.process = subprocess.Popen(self.command, env=env, stdout=None, stderr=None, stdin=subprocess.DEVNULL)
            holder = {}
            def accept():
                try:
                    holder["connection"] = listener.accept()
                except Exception as error:
                    holder["error"] = error
            thread = Thread(target=accept, daemon=True)
            thread.start()
            deadline = time.monotonic() + timeout
            while thread.is_alive():
                if self.process.poll() is not None:
                    raise RuntimeError(f"Blender worker {self.index} exited with {self.process.returncode} before it connected")
                if time.monotonic() > deadline:
                    raise RuntimeError(f"Blender worker {self.index} did not connect in {timeout}s")
                thread.join(0.1)
            if "connection" not in holder:
                raise RuntimeError(f"Blender worker {self.index} did not connect: {holder.get('error')}")
            self.connection = holder["connection"]
            ready = self.connection.recv()
            if ready.get("op") != "ready":
                raise RuntimeError("Blender worker sent an unexpected first message")
        except BaseException:
            self.kill()
            raise
        finally:
            listener.close()
            try:
                os.unlink(address)
            except OSError:
                pass
        self.policy = RecyclePolicy.from_env()

    @property
    def alive(self):
        return self.process is not None and self.process.poll() is None

    def kill(self):
        if self.connection is not None:
            try:
                self.connection.close()
            except OSError:
                pass
            self.connection = None
        if self.process is not None:
            if self.process.poll() is None:
                self.process.kill()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            self.process = None

    def stop(self):
        """Ask the worker to leave, then kill what has not."""
        if self.alive and self.connection is not None:
            try:
                self.connection.send({"op": "exit"})
                self.process.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass
        self.kill()


def run_on_worker(worker, job, store):
    """Send one job and follow it. Returns ('succeeded', result, None) | ('failed', None, error) | ('cancelled', None, None).
    A dead worker fails only this job; a cancelled job kills its worker. Either way the caller replaces the worker."""
    created = []
    try:
        worker.connection.send({"op": "run", "id": job.id, "tool": job.tool, "arguments": pack(job.arguments, created), "workspace": job.workspace})
        while True:
            if job.cancel_event.is_set():
                worker.kill()
                return "cancelled", None, None
            try:
                if not worker.connection.poll(0.1):
                    if not worker.alive:
                        return "failed", None, {"type": "WorkerCrashed", "message": f"The Blender worker died (exit {worker.process.returncode if worker.process else '?'})"}
                    continue
                message = worker.connection.recv()
            except (EOFError, OSError):
                worker.kill()
                return "failed", None, {"type": "WorkerCrashed", "message": "The Blender worker died"}
            op = message.get("op")
            if op == "progress":
                store.progress(job.id, message["fraction"], message["message"])
            elif op == "done":
                worker.policy.record(int(message.get("rss", 0)))
                return "succeeded", unpack(message.get("result")), None
            elif op == "error":
                worker.policy.record(int(message.get("rss", 0)))
                return "failed", None, {"type": message["type"], "message": str(message["message"])[:2048]}
            elif op == "cancelled":
                worker.policy.record(int(message.get("rss", 0)))
                return "cancelled", None, None
    finally:
        release(created)


class WorkerPool:
    """N slots, each a thread owning one worker. A slot takes the next queued job when its worker is ready."""

    def __init__(self, store, count, command, directory=None):
        self.store = store
        self.count = count
        self.command = command
        self.directory = directory or tempfile.mkdtemp(prefix="aistudio-blender-")
        os.makedirs(self.directory, exist_ok=True)
        os.chmod(self.directory, 0o700)
        self.slots = [WorkerProcess(command, self.directory, index) for index in range(count)]
        self._threads = []

    def up(self):
        return sum(slot.alive for slot in self.slots)

    def start(self):
        for slot in self.slots:
            thread = Thread(target=self._loop, args=(slot,), name=f"BlenderSlot{slot.index}", daemon=True)
            thread.start()
            self._threads.append(thread)

    def _loop(self, slot):
        store = self.store
        while not store.shutdown_requested.is_set():
            if not slot.alive:
                slot.kill()
                try:
                    slot.spawn()
                except Exception:
                    traceback.print_exc()
                    time.sleep(2)
                    continue
            job = store.next_job()
            if job is None:
                time.sleep(0.05)
                continue
            try:
                state, result, error = run_on_worker(slot, job, store)
            except Exception as failure:
                traceback.print_exc()
                slot.kill()
                state, result, error = "failed", None, {"type": type(failure).__name__, "message": str(failure)[:2048]}
            store.finish(job.id, state, result=result, error=error)
            if slot.alive and slot.policy.should_recycle():
                slot.stop()

    def stop(self):
        for slot in self.slots:
            slot.stop()
        for thread in self._threads:
            thread.join(timeout=5)
        shutil.rmtree(self.directory, ignore_errors=True)
