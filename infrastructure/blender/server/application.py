"""Worker-pool supervisor plus a loopback HTTP listener. This process never imports bpy: Blender runs in the pool workers."""

from pathlib import Path
import os
import shutil
import time
from threading import Thread

from .http_api import ApiServer
from .jobs import JobStore
from .registry import build_registry
from .workers import WorkerPool, default_worker_count


def worker_command():
    executable = os.environ.get("BLENDER_EXECUTABLE") or shutil.which("blender")
    if not executable:
        raise RuntimeError("Blender was not found: put it on PATH or set BLENDER_EXECUTABLE")
    return [executable, "-b", "--factory-startup", "--python", str(Path(__file__).resolve().parent / "worker.py")]


def run(workspace, port, host="127.0.0.1", allowed_hosts=None):
    registry = build_registry()
    store = JobStore()
    count = default_worker_count()
    pool = WorkerPool(store, count, worker_command())
    metadata = {"service": "aistudio-blender", "api_version": 1, "pid": os.getpid(), "workers": count, "workers_up": pool.up}
    server = ApiServer((host, port), workspace, store, registry, metadata, allowed_hosts=allowed_hosts)
    listener = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, name="BlenderHttp", daemon=True)
    listener.start()
    pool.start()
    print(f"Blender tools: http://{host}:{port} ({count} worker{'s' if count != 1 else ''})", flush=True)
    try:
        while not store.shutdown_requested.is_set():
            time.sleep(0.2)
    except KeyboardInterrupt:
        store.shutdown()
    finally:
        pool.stop()
        server.shutdown()
        server.server_close()
        listener.join(timeout=5)
        print("Blender tools stopped", flush=True)
