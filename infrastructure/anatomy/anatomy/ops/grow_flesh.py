"""`grow_flesh` (CPU): bones, muscle and fat inside the solved skin (`docs/grow.md`, Flesh; `anatomy.grow.flesh`). The skin is never
moved: the plan's bones are placed from the carrier's fitted joints, its muscles carried onto them and grown to fill the skin less
a fat prior, and the fat is what is left.

Inputs: `body.npz` (`grow_body`'s: vertices on the carrier's topology, metres; a `skin.npz` is read the same, when there is no `body.npz`), `fit.json`, `skeleton.json` (the fitted joints; when it lacks
the carrier's bones the fit's own pose is used), (`landmarks.json` is not read: the fitted joints carry what the flesh needs). Params:
`bodyFat` (0–1, default 0.5), `muscle` (0–1, default 0.5). Outputs: `bones.glb`, `muscles.glb`, `fat.glb` (the fat's inner
boundary), `layers.glb` (nodes `bones`, `muscles`, `fat`, `skin`, decimated for the viewer), `flesh.metrics.json`, `look.png`
(peeled: bones; bones and muscle; with fat; skin). Live: bones as they are placed, then each muscle, then the fat.
"""

from __future__ import annotations

import json
import time

from anatomy.grow import flesh as FL
from anatomy.grow import flesh_canon
from anatomy.job import Job
from anatomy.live import Feed

OP = "grow_flesh"
LIVE_FACES = {"bone": 4000, "muscle": 3000, "fat": 60000}
STEPS = ("reference", "place", "bones", "room", "carry", "grow", "muscles", "fat", "measure", "write")


def run(job: Job) -> dict:
    t0 = time.monotonic()
    p = FL.params_of(job.params)
    feed = Feed(job)
    total = len(STEPS)
    labels = {"reference": "Reading the reference anatomy"}

    def say(step: str, label: str, done: float, steps: float) -> None:
        k = STEPS.index(step) if step in STEPS else 0
        frac = (done / steps) if steps else 0.0
        feed.step(step, label, k + frac, total)
        job.progress(label, k + frac, total)

    say("reference", labels["reference"], 0, 1)
    canon, how = flesh_canon.load(lambda stage, v, m: say("reference", f"Growing the reference anatomy once: {stage}", v, m))
    feed.log(f"reference anatomy {'found' if how['hit'] else 'grown'} ({how['seconds']:g} s): {len(canon.bone_names)} bones, "
             f"{len(canon.muscle_names)} muscles")
    skeleton = job.input("skeleton.json") if "skeleton.json" in job.inputs else None
    skin, fit, skel = FL.read_inputs(job.input("body.npz" if "body.npz" in job.inputs else "skin.npz"), job.input("fit.json"), skeleton)

    def show(layer: str, name: str, V, F, replaces) -> None:
        feed.part(layer, name, V, F, max_faces=LIVE_FACES[layer], replaces=replaces)

    layers = FL.flesh(canon, skin, fit, skel, p, say, show)
    say("write", "Writing the layers", 0, 1)
    names = {"bones": job.output("bones.glb"), "muscles": job.output("muscles.glb"), "fat": job.output("fat.glb"),
             "layers": job.output("layers.glb"), "look": job.output("look.png")}
    sizes = FL.write(layers, job.output("layers.glb").parent, names)
    mb = sizes["layers"] / 1e6
    layers.metrics.append(FL.metric("layersMb", "Layers file", mb, "MB", "files"))
    layers.gates.append(FL.gate("layersSize", "Layers file size", mb, FL.MAX_LAYERS_MB, "MB", "<=",
                                "The layers are too large for the viewer."))
    job.output("flesh.metrics.json").write_text(json.dumps({"metrics": layers.metrics, "gates": layers.gates}))
    feed.step("write", "Done", total, total)
    feed.flush()
    failed = [g["id"] for g in layers.gates if not g["ok"]]
    return {"bones": len(layers.bones), "muscles": len(layers.muscles), "failedGates": failed,
            "reference": how, "report": layers.report, "seconds": round(time.monotonic() - t0, 2)}
