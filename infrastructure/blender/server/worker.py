"""Blender --python entry point of one pool worker: connects to the supervisor's Unix socket and runs one job at a time on
Blender's main thread. The scene is reset before every job and orphans are purged after it."""

from multiprocessing.connection import Client
from pathlib import Path
from threading import Event
import json
import os
import sys
import traceback
import bpy

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from server.context import JobCancelled, JobContext
from server.registry import build_registry
from server.workers import read_rss_bytes, unpack


class JobShim:
    """What JobContext reads from a job. Cancellation kills this process, so the event is never set."""

    def __init__(self, job_id):
        self.id = job_id
        self.cancel_event = Event()


class ProgressRelay:
    def __init__(self, connection):
        self._connection = connection

    def progress(self, job_id, fraction, message):
        self._connection.send({"op": "progress", "fraction": float(fraction), "message": str(message)[:512]})


def main():
    connection = Client(os.environ["BLENDER_WORKER_SOCKET"], family="AF_UNIX", authkey=bytes.fromhex(os.environ["BLENDER_WORKER_KEY"]))
    registry = build_registry()
    connection.send({"op": "ready", "pid": os.getpid()})
    relay = ProgressRelay(connection)
    while True:
        try:
            message = connection.recv()
        except EOFError:
            return
        if message.get("op") != "run":
            return
        try:
            context = JobContext(message["workspace"], JobShim(message["id"]), relay)
            result = registry.run(message["tool"], context, unpack(message["arguments"]))
            json.dumps(result, allow_nan=False)
            reply = {"op": "done", "result": result}
        except JobCancelled:
            reply = {"op": "cancelled"}
        except Exception as error:
            if not isinstance(error, ValueError):
                traceback.print_exc()
            reply = {"op": "error", "type": type(error).__name__, "message": str(error)[:2048]}
        finally:
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.data.orphans_purge(do_recursive=True)
        reply["rss"] = read_rss_bytes()
        connection.send(reply)


main()
