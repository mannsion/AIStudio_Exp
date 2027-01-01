"""`anatomy_fit`: the body plan's anatomy fitted inside a shell (3d-plan.md §1 stage 5).

Params (contracts/api.ts `AnatomyFitParams`): `plan` (default "human"), `dials`, `seed`, `quality` ("preview", "full" or "max"),
`part` ("skeleton" or "tissue"), `shell` (the GLB input: `shell_prepare`'s shell, character frame, metres), `landmarks` (the JSON
input: `aistudio.landmarks/1`) and `proportions` ("population": ANSUR II clamps; "free": the landmarks as they are).

Part `skeleton` (anatomy/plan/fit_shell.py): the length and breadth dials from the landmarks, the skeleton grown and every bone
kept inside the skin with cover; outputs layers.glb, skeleton.json, measurements.json, landmarks.json, report.json. Part `tissue`
(anatomy/plan/fit_tissue.py): the muscles grown on that skeleton with their bulk fitted so the fascia sits at the skin less the fat
prior. Both stream live (anatomy/live.py). Result: contracts/api.ts `AnatomyFitResult`.
"""
from __future__ import annotations

from typing import Any

from anatomy.job import Job
from anatomy.live import Feed

OP = "anatomy_fit"
PARTS = ("skeleton", "tissue")
PROPORTIONS = ("population", "free")
QUALITIES = ("preview", "full", "max")


def _name(p: dict[str, Any], key: str, what: str) -> str:
    v = p.get(key)
    if not isinstance(v, str) or not v:
        raise ValueError(f"{key} must be the name of the {what} input.")
    return v


def _params(job: Job) -> dict[str, Any]:
    p = job.params or {}
    plan = p.get("plan", "human")
    if not isinstance(plan, str) or not plan:
        raise ValueError("plan must be the name of a body plan, such as \"human\".")
    dials = p.get("dials") or {}
    if not isinstance(dials, dict):
        raise ValueError("dials must be an object of dial id to value.")
    seed = p.get("seed", 0)
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be a whole number.")
    quality = p.get("quality", "preview")
    if quality not in QUALITIES:
        raise ValueError("quality must be \"preview\", \"full\" or \"max\".")
    part = p.get("part")
    if part not in PARTS:
        raise ValueError("part must be \"skeleton\" or \"tissue\".")
    proportions = p.get("proportions", "population")
    if proportions not in PROPORTIONS:
        raise ValueError("proportions must be \"population\" or \"free\".")
    return {"plan": plan, "dials": dict(dials), "seed": seed, "quality": quality, "part": part, "proportions": proportions,
            "shell": _name(p, "shell", "shell GLB"), "landmarks": _name(p, "landmarks", "landmarks JSON")}


def run(job: Job) -> dict[str, Any]:
    p = _params(job)
    feed = Feed(job)
    if p["part"] == "skeleton":
        from anatomy.plan.fit_shell import fit_shell

        out = fit_shell(job, p, feed)
    else:
        from anatomy.plan.fit_tissue import fit_tissue

        out = fit_tissue(job, p, feed)
    feed.flush()
    return out
