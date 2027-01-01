"""Runs one op on a folder: `python -m anatomy.grow.cli <op> --in <dir> --out <dir> --params '<json>'`.

Every file of `--in` is an input (copied into `--out`, the job's folder, unless they are the same folder); progress and the live
feed's log go to stderr; the op's JSON answer is printed on stdout. For tests and fixtures; the service runs ops as jobs.
"""

from __future__ import annotations

import argparse
import importlib
import json
import shutil
import sys
import time
from pathlib import Path

from anatomy.job import Job


def run(op: str, src: Path, out: Path, params: dict, quiet: bool = False) -> dict:
    module = importlib.import_module(f"anatomy.ops.{op}")
    out.mkdir(parents=True, exist_ok=True)
    inputs: list[str] = []
    for f in sorted(src.iterdir()) if src.is_dir() else []:
        if not f.is_file():
            continue
        inputs.append(f.name)
        if src.resolve() != out.resolve():
            shutil.copyfile(f, out / f.name)
    start = time.monotonic()
    last = {"stage": None}

    def report(stage: str, value: float, maximum: float) -> None:
        if quiet:
            return
        if stage != last["stage"] or value == maximum:
            print(f"[{time.monotonic() - start:7.1f}s] {stage} {value:g}/{maximum:g}", file=sys.stderr)
            last["stage"] = stage

    seen = {"lines": 0}

    def publish(data: dict) -> None:
        if quiet:
            return
        lines = data.get("log") or []
        for line in lines[seen["lines"]:]:
            print(f"[{time.monotonic() - start:7.1f}s]   {line.get('text')}", file=sys.stderr)
        seen["lines"] = len(lines)

    job = Job(id=f"cli-{op}", op=op, params=params, inputs=inputs, folder=out, report=report, publish=publish)
    result = module.run(job)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m anatomy.grow.cli")
    parser.add_argument("op")
    parser.add_argument("--in", dest="src", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--params", default="{}")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    result = run(args.op, Path(args.src), Path(args.out), json.loads(args.params), args.quiet)
    print(json.dumps(result, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
