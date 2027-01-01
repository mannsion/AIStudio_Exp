"""`human_build`: the human engine's stage graph, run up to a stage (docs/peak-human.md section 7).

Params: `humanId` (the body this job edits; the worker keeps it between jobs), `dials` (dial name → value; each stage hashes only the
dials it reads), `seed` (int, default 0) and `upTo` (a stage id; default the last). Stages come from `anatomy.human.stages.graph()`.
A stage whose key is unchanged is not run (its cached output is used, and its meshes shown again); a failed gate stops the build after
its stage. Streams the current stage and its progress, the log and every mesh a stage shows (anatomy/live.py). Outputs `report.json`
and returns the same: {revision, humanId, stages: [{stage, label, state, seconds, cached, key, hash, numbers, gates, diagnostics}],
blocked: [failed gates, each with its stage], numbers: {"<stage>.<name>": value}}.
"""
from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from anatomy.human import session
from anatomy.human.graph import Context
from anatomy.job import Job
from anatomy.live import LAYERS, Feed

OP = "human_build"
REPORT = "report.json"
LIVE_FACES = 150000


def data_root() -> Path:
    return Path(os.environ.get("ANATOMY_DATA", "/data"))


def report_json(sess: "session.Session") -> dict[str, Any]:
    """The last run as the answer: the records of the stages reached, the failed gates and every number."""
    stages = [sess.records[s.id].to_json() for s in sess.graph.stages if s.id in sess.records]
    blocked = [{**g, "stage": r["stage"]} for r in stages for g in r["gates"] if not g["passed"]]
    numbers = {f"{r['stage']}.{k}": v for r in stages for k, v in r["numbers"].items()}
    return {"revision": sess.revision, "humanId": sess.human_id, "stages": stages, "blocked": blocked, "numbers": numbers}


def _params(job: Job) -> tuple[str, dict[str, Any], int, str | None]:
    p = job.params or {}
    human_id = p.get("humanId")
    if not isinstance(human_id, str) or not human_id:
        raise ValueError("humanId must be the id of the human to build.")
    dials = p.get("dials") or {}
    if not isinstance(dials, dict):
        raise ValueError("dials must be an object of dial name to value.")
    seed = p.get("seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer.")
    up_to = p.get("upTo")
    if up_to is not None and not isinstance(up_to, str):
        raise ValueError("upTo must be a stage id.")
    return human_id, dials, seed, up_to


def run(job: Job) -> dict[str, Any]:
    human_id, dials, seed, up_to = _params(job)
    stages_module = importlib.import_module("anatomy.human.stages")
    sess = session.store(human_id, data_root(), stages_module.graph())
    feed = Feed(job)
    labels = {s.id: s.label for s in sess.graph.stages}
    order = [s.id for s in sess.graph.needed(up_to)]

    def show(layer: str, name: str, V_mm: Any, F: Any, replaces: str | None = None) -> None:
        feed.part(layer, name, V_mm, F, max_faces=LIVE_FACES, replaces=replaces)

    def step(name: str, done: float, total: float) -> None:
        job.progress(name, done, total)
        feed.step(name, name, done, total)

    def on_stage(stage: str, state: str, seconds: float, cached: bool) -> None:
        at = order.index(stage) if stage in order else 0
        label = labels.get(stage, stage)
        if state == "running":
            job.progress(stage, at, len(order))
            feed.step(stage, label, at, len(order))
            return
        feed.step(stage, label, at + 1, len(order))
        if cached:
            # a stage that was not run cannot show its meshes; they are shown again from its cached output
            for key, V in sess.graph.outputs[stage].arrays.items():
                layer = key[:-len(".vertices")] if key.endswith(".vertices") else None
                F = sess.graph.outputs[stage].arrays.get(f"{layer}.faces") if layer else None
                if layer in LAYERS and F is not None:
                    feed.part(layer, f"{layer}:{stage}", np.asarray(V, np.float64), F, max_faces=LIVE_FACES)
        what = "cached" if cached else f"{seconds:.2f} s"
        feed.log(f"{label}: {state}, {what}")

    context = Context(show=show, log=feed.log, step=step, check=job.check)
    sess.dials, sess.seed = dict(dials), seed
    try:
        sess.records = sess.graph.run(dials, seed, up_to, context, on_stage, job.check)
    finally:
        feed.flush()
    sess.revision += 1
    report = report_json(sess)
    job.output(REPORT).write_text(json.dumps(report), encoding="utf-8")
    return report
