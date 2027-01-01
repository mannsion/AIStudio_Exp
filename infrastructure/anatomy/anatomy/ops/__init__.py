"""The ops: every module in this package that defines `OP` and `run(job)` (anatomy/job.py). No central list; a new module is a new op."""
import importlib
import pkgutil
import traceback
from typing import Any, Callable

Run = Callable[[Any], dict]


def discover() -> dict[str, Run]:
    """OP → run for every op module here. A module that fails to import is reported and left out (health lists what loaded)."""
    found: dict[str, Run] = {}
    for info in sorted(pkgutil.iter_modules(__path__), key=lambda m: m.name):
        if info.name.startswith("_"):
            continue
        try:
            module = importlib.import_module(f"{__name__}.{info.name}")
        except Exception:
            print(f"anatomy: op module {info.name!r} failed to import", flush=True)
            traceback.print_exc()
            continue
        op, run = getattr(module, "OP", None), getattr(module, "run", None)
        if not isinstance(op, str) or not callable(run):
            continue
        if op in found:
            raise RuntimeError(f"The op {op!r} is defined twice (module {info.name!r}).")
        found[op] = run
    return found
