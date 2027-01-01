"""`human_measure`: every number, gate and diagnostic of the last `human_build` of a human.

Params: `humanId`. Returns {revision, humanId, stages: [{stage, label, numbers, gates, diagnostics}], blocked, numbers} (the shape of
human_build's report, without timings), read from the worker's held session; it computes nothing new.
"""
from __future__ import annotations

from typing import Any

from anatomy.human import session
from anatomy.job import Job
from anatomy.ops.human_build import report_json

OP = "human_measure"


def run(job: Job) -> dict[str, Any]:
    human_id = (job.params or {}).get("humanId")
    if not isinstance(human_id, str) or not human_id:
        raise ValueError("humanId must be the id of the human to measure.")
    sess = session.STORE.peek(human_id)
    if sess is None or not sess.records:
        raise ValueError(f"No build of {human_id!r} is held; run human_build first.")
    report = report_json(sess)
    report["stages"] = [{k: s[k] for k in ("stage", "label", "numbers", "gates", "diagnostics")} for s in report["stages"]]
    return report
