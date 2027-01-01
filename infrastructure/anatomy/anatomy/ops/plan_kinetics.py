"""Kinetics of a clip (anatomy/plan/kinetics.py, docs/design.md §10): the torques, powers, ground reaction, pressure points, contacts,
muscle activations and fatigue its motion asks of a body.

Inputs: `clip.json` (a `aistudio.body-clip/1` from plan_motion), `skeleton.json` (the lengths), optionally `muscles.json` (the strands
whose moment arms give the activations; without it none are made) and `measurements.json` (its flexibility card gives the limits
for the passive torques). Params: `sex` (male, female), `massKg` (20 to 250). Writes `kinetics.json` (`aistudio.body-kinetics/1`: per
frame torques, passive, powers, grf, grfTotal, cop, copFoot, contacts, activations [per `muscles` id] and fatigue per joint) and
returns { frames, fps, joints, muscles, peakTorqueNm, grfBodyWeight {peak, mean}, peakActivation, fatigueEnd, fatigueProfile } where
fatigueProfile is the gains (`gait.Fatigue`) plan_motion takes as a clip's `fatigueProfile`.
"""

from __future__ import annotations

import json

from anatomy.job import Job
from anatomy.ops.plan_motion import body_of
from anatomy.plan import gait, kinetics

OP = "plan_kinetics"
OUTPUT = "kinetics.json"


def run(job: Job) -> dict:
    params = job.params or {}
    sex, mass = params.get("sex"), params.get("massKg")
    if sex not in kinetics.SEGMENTS:
        raise ValueError("sex must be male or female.")
    if isinstance(mass, bool) or not isinstance(mass, (int, float)) or not 20.0 <= mass <= 250.0:
        raise ValueError("massKg must be a number from 20 to 250.")
    clip = json.loads(job.input("clip.json").read_text())
    if clip.get("schema") != gait.SCHEMA:
        raise ValueError(f"clip.json must be a {gait.SCHEMA} clip.")
    skeleton = json.loads(job.input("skeleton.json").read_text())
    body = body_of(skeleton)
    body.mass_kg = float(mass)
    muscles = json.loads(job.input("muscles.json").read_text()) if "muscles.json" in job.inputs else None
    rng = None
    if "measurements.json" in job.inputs:
        rows = (json.loads(job.input("measurements.json").read_text()).get("flexibility") or {}).get("dofs")
        rng = gait.ranges(rows) if rows else None
    job.progress("kinetics", 0, 1)
    got = kinetics.analyse(clip, body, sex, skeleton, muscles, rng)
    job.output(OUTPUT).write_text(json.dumps(got["doc"], separators=(",", ":")))
    job.progress("kinetics", 1, 1)
    doc = got["doc"]
    return {"frames": doc["frameCount"], "fps": doc["fps"], "joints": doc["joints"], "muscles": len(doc["muscles"]),
            **kinetics.summary(got, body)}
