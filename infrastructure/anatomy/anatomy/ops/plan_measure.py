"""Measurements and the flexibility card of a body grown from a plan and dials (docs/design.md §8, §11).

Params: `plan` (a plan name under anatomy/plans, default "human"), `dials` {id: value} (validated by the plan), `seed`
(integer, the individual variation draw), `pose` (optional: a plan pose id or {joint: {dof: value}}; the skeleton is
measured in it, the ranges always from the reference position). Builds the skeleton and every bone, measures the skeleton
(anatomy/plan/measure.py) and derives the flexibility card (anatomy/plan/rom.py). Writes `measurements.json`
(`aistudio.body-measurements/1`: skeleton rows and the card). Result: { sex, statureMm, rows, warnings, class, dofs,
tests {id: passed} }.
"""

from __future__ import annotations

import json
import re
from typing import Any

from anatomy.job import Job

OP = "plan_measure"
OUT = "measurements.json"
_PLAN = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")


def body(params: dict[str, Any]):
    """(plan, resolved, reference skeleton, bones) from the job's plan, dials and seed."""
    from anatomy.plan.bones import make_bones
    from anatomy.plan.resolve import resolve
    from anatomy.plan.schema import load_plan
    from anatomy.plan.skeleton import build_skeleton

    name = params.get("plan", "human")
    if not isinstance(name, str) or not _PLAN.match(name):
        raise ValueError("plan must be the name of a plan folder under anatomy/plans.")
    dials = params.get("dials") or {}
    if not isinstance(dials, dict):
        raise ValueError("dials must be {id: value}.")
    seed = params.get("seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer.")
    plan = load_plan(name)
    res = resolve(plan, dials, seed)
    skel = build_skeleton(plan, res)
    return plan, res, skel, make_bones(plan, res, skel)


def run(job: Job) -> dict:
    from anatomy.plan.measure import measure_skeleton
    from anatomy.plan.pose import pose_joints, posed_skeleton
    from anatomy.plan.rom import flexibility_card

    params = job.params or {}
    job.progress("build", 0, 1)
    plan, res, skel, bones = body(params)
    pose = params.get("pose")
    measured = posed_skeleton(plan, res, skel, pose_joints(plan, pose)) if pose else skel
    doc = measure_skeleton(plan, res, measured, bones)
    card = flexibility_card(plan, res, skel, bones, progress=job.progress)
    doc.update(plan=plan.name, dials=res.dials, seed=res.seed, pose=pose, flexibility=card)
    job.output(OUT).write_text(json.dumps(doc, indent=1, default=str))
    rows = doc["skeleton"]["rows"]
    stature = next((r["value_mm"] for r in rows if r["id"] == "stature"), None)
    return {"sex": res.sex, "statureMm": stature, "rows": len(rows), "warnings": doc["skeleton"]["warnings"],
            "class": card["class"], "dofs": len(card["dofs"]), "tests": {t["id"]: t["passed"] for t in card["tests"]}}
