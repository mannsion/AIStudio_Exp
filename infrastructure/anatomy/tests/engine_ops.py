"""Ops the engine-process tests run (an engine imports its ops by module path, so they live in a module of their own)."""
import time

from anatomy.job import Job


def echo(job: Job) -> dict:
    job.progress("echo", 1, 1)
    job.output("out.txt").write_text(str(job.params.get("text", "")))
    return {"text": job.params.get("text"), "seen": seen()}


def stuck(job: Job) -> dict:
    """Never looks at its cancel flag: only killing its process stops it."""
    job.output("partial.bin").write_bytes(b"x")
    job.progress("stuck", 0, 1)
    while True:
        time.sleep(0.05)


def remember(job: Job) -> dict:
    """Keeps a value in the engine's memory, as the build cache keeps a body."""
    MEMORY.append(job.params.get("value"))
    return {"seen": seen()}


MEMORY: list = []


def seen() -> list:
    return list(MEMORY)


def ops() -> dict:
    return {"echo": echo, "stuck": stuck, "remember": remember}
