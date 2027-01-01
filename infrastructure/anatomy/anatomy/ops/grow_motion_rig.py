"""grow_motion_rig: the rig the motion models move, made from this character (anatomy/grow/motion.py, docs/grow.md, Rig).

Input `character.glb` (the rig stage's). Outputs `rig.glb` (the 52 `mixamorig:*` joints at the character's own joint centres in its
bind pose, every node's rotation the identity, the character's skin on them: all the engines read of a rig, motion.py's docstring),
`rig.json` (the joint map: which carrier joint each Mixamo joint is, how a carrier joint with no partner takes its turn, which joints
are the hair's) and `engine-rig.metrics.json`. Result {joints, vertices, sizeMb, seconds}.
"""
from __future__ import annotations

import json
import time
from typing import Any


from anatomy.job import Job
from anatomy.live import Feed

OP = "grow_motion_rig"
MAX_MB = 20.0
PLACE_MM = 0.5   # the engines' rig against the character: every joint at its partner's head (float32 storage)


def run(job: Job) -> dict[str, Any]:
    from anatomy.grow import motion as M, rig_glb as G

    started = time.monotonic()
    feed = Feed(job)
    if job.params:
        raise ValueError(f"grow_motion_rig has no params, not {', '.join(sorted(job.params))}.")
    job.progress("Reading the character", 0, 1)
    loaded = G.read(job.input("character.glb"))
    body = M.body_of(loaded)
    feed.log(f"The character: {len(body.joints.names)} joints ({body.carrier} the carrier's, {len(body.hair_joints)} the hair's), "
             f"{len(body.positions):,} skin vertices, the floor at {1000 * body.floor:.1f} mm.")
    job.progress("Reading the character", 1, 1)
    job.progress("Making the engines' rig", 0, 1)
    info = M.write_engine_rig(job.output("rig.glb"), body)
    job.output("rig.json").write_text(json.dumps(info, indent=1))
    size = info["sizeBytes"]
    feed.log(f"rig.glb: the 52 Mixamo joints at the character's joint centres in its bind pose (nodes unrotated), its skin on them "
             f"({size / 1e6:.1f} MB); {len(info['unmapped'])} carrier joints have no partner and no share.")
    job.progress("Making the engines' rig", 1, 1)
    job.progress("Checking the rig", 0, 1)
    M.check_engine_rig(job.output("rig.glb"), body, PLACE_MM / 1000)
    from anatomy.gltf_rig import load_gltf

    gltf, _ = load_gltf(job.output("rig.glb"))
    names = [n.name for n in gltf.nodes]
    ok = all(M.PREFIX + m in names for m in M.ORDER) and len(set(names)) == len(names)
    metrics = [{"id": "engineJoints", "label": "Joints of the engines' rig", "value": 52, "unit": "", "group": "rig"},
               {"id": "engineVertices", "label": "Skin vertices on it", "value": info["vertices"], "unit": "", "group": "rig"},
               {"id": "unmapped", "label": "Carrier joints with no partner and no share", "value": len(info["unmapped"]), "unit": "", "group": "rig"}]
    gates = [{"id": "engineRig", "label": "The engines' rig has the 52 Mixamo joints, named once each", "ok": bool(ok), "value": float(sum(
        1 for m in M.ORDER if M.PREFIX + m in names)), "limit": 52, "unit": "joints", "comparison": ">=",
        "hint": "Kimodo and FlowHMR refuse a rig without all 52 mixamorig joints."},
        {"id": "engineRigSize", "label": "File size", "ok": size / 1e6 <= MAX_MB, "value": round(size / 1e6, 3), "limit": MAX_MB, "unit": "MB",
         "comparison": "<=", "hint": "The engine job's input."}]
    job.output("engine-rig.metrics.json").write_text(json.dumps({"metrics": metrics, "gates": gates}, indent=1))
    job.progress("Checking the rig", 1, 1)
    feed.flush()
    return {"joints": 52, "vertices": info["vertices"], "sizeMb": round(size / 1e6, 2), "seconds": round(time.monotonic() - started, 1)}
