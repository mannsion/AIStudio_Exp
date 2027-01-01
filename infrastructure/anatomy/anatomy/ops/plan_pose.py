"""A pose or a flexibility question solved under a body's derived ranges (docs/design.md §8, §11).

Params: `plan`, `dials`, `seed` (as `plan_measure`), and `question` (a question id of anatomy/plan/pose.py: middle_split,
front_split_left/right, touch_toes, arm_overhead_left/right, backbend, sit_cross_legged) or `target` (a plan pose id or
{joint: {dof: value}}). Writes `pose.json` (`aistudio.body-pose/1`: the solved pose, the reached angles, the limiter, the
angle, skipped coupling rules and every joint centre of the posed skeleton in mm). Result: { reached, limiter, angleDeg }.
"""

from __future__ import annotations

import json

from anatomy.job import Job
from anatomy.ops.plan_measure import body

OP = "plan_pose"
OUT = "pose.json"


def run(job: Job) -> dict:
    from anatomy.plan.pose import QUESTIONS, posed_skeleton, solve_pose

    params = job.params or {}
    question, target = params.get("question"), params.get("target")
    if (question is None) == (target is None):
        raise ValueError("Give either a question or a target pose.")
    if question is not None and question not in QUESTIONS:
        raise ValueError(f"question must be one of {', '.join(QUESTIONS)}.")
    job.progress("build", 0, 1)
    plan, res, skel, bones = body(params)
    job.progress("solve", 0, 1)
    got = solve_pose(plan, res, question if question is not None else target, skel=skel, bones=bones)
    posed = posed_skeleton(plan, res, skel, got["pose"])
    joints = {j: [float(x) for x in M[:3, 3]] for j, M in posed.joints.items()}
    doc = {"schema": "aistudio.body-pose/1", "plan": plan.name, "dials": res.dials, "seed": res.seed, **got, "joints": joints}
    job.output(OUT).write_text(json.dumps(doc, indent=1, default=str))
    return {"reached": got["reached"], "limiter": got["limiter"], "angleDeg": got["angleDeg"]}
