"""`human_maps`: the last build's joined skin and its appearance maps as the files Blender's `render_human` reads.

Params: `humanId`. Outputs `mesh.npz` (`vertices` (n, 3) mm, `faces` (f, 3), `uv` (f, 3, 2) with the tile added to u, `tile` (f,)) and `<map>_<tile>.npy` (float16); returns
{files: [names], tiles, faces}.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from anatomy.human import appearance, session
from anatomy.job import Job

OP = "human_maps"


def run(job: Job) -> dict[str, Any]:
    p = job.params or {}
    human = p.get("humanId")
    if not isinstance(human, str) or not human:
        raise ValueError("humanId must be a string.")
    sess = session.STORE.peek(human)
    if sess is None:
        raise ValueError(f"No build of {human!r} is held; run human_build first.")
    skin, maps = sess.graph.outputs.get("join"), sess.graph.outputs.get("appearance")
    if skin is None or maps is None:
        raise ValueError("This human has no skin maps yet: build it through the appearance stage.")
    job.progress("writing the skin's files", 0, 2)
    names = ["mesh.npz"]
    np.savez(job.output("mesh.npz"), vertices=skin.arrays["skin.vertices"].astype(np.float32), faces=skin.arrays["skin.faces"].astype(np.int32),
             uv=maps.arrays["uv"].astype(np.float32), tile=maps.arrays["tile"].astype(np.int16))
    for name, values in appearance.files_of(maps.arrays).items():
        with open(job.output(f"{name}.npy"), "wb") as stream:
            np.save(stream, values.astype(np.float16))
        names.append(f"{name}.npy")
    hair = sess.graph.outputs.get("hair")
    eye = None
    if hair is not None:
        np.savez(job.output("hair.npz"), **{k[len("hair."):]: v for k, v in hair.arrays.items() if k.startswith("hair.")})
        names.append("hair.npz")
        eye = [float(x) for x in hair.arrays["eyes.center"]]
    job.progress("writing the skin's files", 2, 2)
    return {"files": names, "tiles": int(maps.numbers["tiles"]), "faces": int(len(skin.arrays["skin.faces"])), "eye": eye}
