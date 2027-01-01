"""`human_look`: one labelled sheet of a layer of the last `human_build`, from a fixed camera and light.

Params: `humanId`, `layer` (a mesh of the last run: a stage output's `<layer>.vertices` and `<layer>.faces`), `rig` (a light rig of
anatomy.human.looks.RIGS, default "portrait"), `azimuths` (degrees, default [0, 90, 180]), `center` (mm, [x, y, z]), `spanMm` (the
height the picture frames) and `size` (pixels per tile, default 620). The same params always give the same camera and exposure.
Outputs `look.png`; returns {file, cameraFacts: {distanceM, fovDeg, spanMm, center, azimuths, rig, size}, seconds}.
"""
from __future__ import annotations

import math
import time
from typing import Any

from anatomy.human import session
from anatomy.job import Job
from anatomy.ops.human_build import data_root

OP = "human_look"
FILE = "look.png"
DISTANCE_M = 3.0  # looks.sheet's lens distance


def _params(job: Job) -> dict[str, Any]:
    p = job.params or {}
    for key in ("humanId", "layer"):
        if not isinstance(p.get(key), str) or not p[key]:
            raise ValueError(f"{key} must be a string.")
    azimuths = p.get("azimuths", [0.0, 90.0, 180.0])
    if not isinstance(azimuths, list) or not azimuths or not all(isinstance(a, (int, float)) for a in azimuths):
        raise ValueError("azimuths must be a list of degrees.")
    center = p.get("center")
    if not isinstance(center, list) or len(center) != 3 or not all(isinstance(c, (int, float)) for c in center):
        raise ValueError("center must be [x, y, z] in millimetres.")
    span = p.get("spanMm")
    if not isinstance(span, (int, float)) or isinstance(span, bool) or span <= 0:
        raise ValueError("spanMm must be a positive number of millimetres.")
    size = p.get("size", 620)
    if isinstance(size, bool) or not isinstance(size, int) or not 64 <= size <= 4096:
        raise ValueError("size must be an integer from 64 to 4096.")
    return {"human": p["humanId"], "layer": p["layer"], "rig": p.get("rig", "portrait"), "azimuths": [float(a) for a in azimuths],
            "center": [float(c) for c in center], "span": float(span), "size": size}


def run(job: Job) -> dict[str, Any]:
    from anatomy.human import looks

    p = _params(job)
    if p["rig"] not in looks.RIGS:
        raise ValueError(f"There is no light rig {p['rig']!r}; rigs are {', '.join(looks.RIGS)}.")
    sess = session.STORE.peek(p["human"])
    if sess is None:
        raise ValueError(f"No build of {p['human']!r} is held; run human_build first.")
    mesh = sess.mesh(p["layer"])
    if mesh is None:
        raise ValueError(f"The last build of {p['human']!r} has no mesh for layer {p['layer']!r} "
                         f"(a stage output named '{p['layer']}.vertices' and '{p['layer']}.faces').")
    started = time.monotonic()
    job.progress("look", 0, 1)
    image = looks.sheet(mesh[0], mesh[1], center=p["center"], span_mm=p["span"], rigs=(p["rig"],), azimuths=p["azimuths"],
                        size=p["size"], label=p["layer"])
    image.save(job.output(FILE))
    job.progress("look", 1, 1)
    facts = {"distanceM": DISTANCE_M, "fovDeg": 2.0 * math.degrees(math.atan(0.5 * p["span"] * 0.001 / DISTANCE_M)),
             "spanMm": p["span"], "center": p["center"], "azimuths": p["azimuths"], "rig": p["rig"], "size": p["size"]}
    return {"file": FILE, "cameraFacts": facts, "seconds": time.monotonic() - started}
