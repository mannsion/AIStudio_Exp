"""grow_motion_picture: the character as the video model is shown it (anatomy/grow/motion.py `reference_picture`, docs/grow.md, Rig), on the CPU.

Input `character.glb` (the rig stage's). Params: `width` and `height` (the picture's size in pixels, H3's canvas for a standing figure: the
stage sends 704 × 1216). Outputs `reference.png` (the character from the front, whole, in the rig's own idle pose, on plain mid-grey, WITHOUT HAIR (the bare head, face fully visible, so the motion reader does not take bangs over the face for a head hung down), the
feet and the head inside the frame with a margin), `reference.json` (the pose, the margins, that she is drawn without hair so the motion reader sees the face) and `reference.metrics.json`. Result {width, height,
pose, margin}.
"""
from __future__ import annotations

import json
import time
from typing import Any

from anatomy.job import Job
from anatomy.live import Feed

OP = "grow_motion_picture"
PARAMS = ("width", "height")
MIN_MARGIN = 0.03   # the figure keeps at least this share of the picture clear on every side: a model that sees a cut-off foot draws a cut-off person


def params(raw: dict[str, Any]) -> dict[str, int]:
    unknown = sorted(set(raw) - set(PARAMS))
    if unknown:
        raise ValueError(f"grow_motion_picture has no param {', '.join(unknown)}; its params are {', '.join(PARAMS)}.")
    out = {}
    for name, default in (("width", 704), ("height", 1216)):
        value = raw.get(name, default)
        if isinstance(value, bool) or not isinstance(value, int) or not 256 <= value <= 2048:
            raise ValueError(f"{name} must be a whole number of pixels from 256 to 2048.")
        out[name] = value
    if out["width"] > out["height"]:
        raise ValueError("The picture is drawn for a standing figure: its width is at most its height.")
    return out


def run(job: Job) -> dict[str, Any]:
    from anatomy.grow import motion as M, rig_glb as G

    started = time.monotonic()
    feed = Feed(job)
    p = params(job.params)
    job.progress("Reading the character", 0, 1)
    loaded = G.read(job.input("character.glb"))
    job.progress("Reading the character", 1, 1)
    job.progress("Drawing the character", 0, 1)
    facts = M.reference_picture(job.output("reference.png"), loaded, p["width"], p["height"])
    job.progress("Drawing the character", 1, 1)
    least = min(facts["margins"].values())
    feed.log("Drawn without hair so the motion reader sees the face: it is the only thing the film is for, and the hair is simulated onto the motion afterwards.")
    feed.log(f"The character from the front in its {facts['pose'] or 'bind'} pose, {p['width']}×{p['height']} px on mid-grey; the figure leaves "
             + ", ".join(f"{100 * share:.1f}% {side}" for side, share in facts["margins"].items()) + ".")
    job.output("reference.json").write_text(json.dumps(facts, indent=1))
    metrics = [{"id": f"margin_{side}", "label": f"Clear space {side} of the figure", "value": round(share, 4), "unit": "share of the picture", "group": "reference"}
               for side, share in facts["margins"].items()]
    gates = [{"id": "referenceInFrame", "label": "The whole figure is inside the picture with a margin", "ok": least >= MIN_MARGIN, "value": round(least, 4), "limit": MIN_MARGIN,
              "unit": "share of the picture", "comparison": ">=", "hint": "The least clear space on any side: a figure that touches an edge is cut off for the video model."}]
    job.output("reference.metrics.json").write_text(json.dumps({"metrics": metrics, "gates": gates}, indent=1))
    feed.flush()
    return {"width": p["width"], "height": p["height"], "pose": facts["pose"], "margin": least, "seconds": round(time.monotonic() - started, 1)}
