"""`surface_fit` (GPU, 3d-plan.md stage 4): fine surface detail, the delit albedo and each view's light solved from the views by
differentiable rendering (anatomy/gpu/fit.py says how).

Params (contracts/api.ts `SurfaceFitParams`): `{ mesh, views: FitView[], iterations, liveEvery, albedoSize }`; each view's
`picture` (RGB), `mask` (8-bit, 255 the body) and optional `normal` ((n + 1) / 2, OpenGL camera space) are PNG inputs.
Live: each step (load, remesh, atlas, views, albedo, fit, write); the fitted mesh as the part `detail` on layer `detail` every
`liveEvery` steps (each replacing the last); every COMPARE_EVERY steps and at the end one picture per view, the drawing beside the
fit's render (`compare-<camera>.png`, kind `compare`), with the view's `photometric`, `normalDeg` and `iou` measured; the albedo
(`albedo.png`, kind `tile`) at the end. Outputs detail.glb (metres, character frame), albedo.png, lights.json.
Result `SurfaceFitResult`: `{ iterations, views: [{ camera, photometric, normalDeg, iou }], faces, seconds }`.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

import numpy as np

from anatomy.job import Job
from anatomy.live import Feed
from anatomy.mesh import load_mesh

OP = "surface_fit"
COMPARE_EVERY = 250
LIVE_FACES = 150_000
ALBEDO_SIZES = (256, 512, 1024, 2048, 4096, 8192)
_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def _rgb(path) -> np.ndarray:
    from PIL import Image
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), np.uint8)


def _gray(path) -> np.ndarray:
    from PIL import Image
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), np.uint8)


def compare_name(camera: str) -> str:
    return f"compare-{_SAFE.sub('_', camera)[:100]}.png"


def checked(params: dict[str, Any]) -> dict[str, Any]:
    """The params read and checked, in words when one is wrong."""
    views = params.get("views") or []
    if not params.get("mesh"):
        raise ValueError("surface_fit needs the shell (`mesh`).")
    if not views:
        raise ValueError("surface_fit needs at least one view.")
    iterations = int(params.get("iterations") or 0)
    if iterations < 1:
        raise ValueError("surface_fit needs `iterations` of 1 or more.")
    live_every = int(params.get("liveEvery") or 0)
    if live_every < 1:
        raise ValueError("surface_fit needs `liveEvery` of 1 or more.")
    size = int(params.get("albedoSize") or 0)
    if size not in ALBEDO_SIZES:
        raise ValueError(f"`albedoSize` must be one of {', '.join(map(str, ALBEDO_SIZES))}.")
    ids = [str((v.get("camera") or {}).get("id")) for v in views]
    if len(set(ids)) != len(ids):
        raise ValueError("Every view needs its own camera id.")
    return {"mesh": params["mesh"], "views": views, "iterations": iterations, "liveEvery": live_every, "albedoSize": size}


def run(job: Job) -> dict:
    started = time.monotonic()
    p = checked(job.params or {})
    from anatomy.gpu import device as devices
    from anatomy.gpu import fit as surface

    if not devices.has_cuda() or not devices.has_nvdiffrast():
        raise ValueError("surface_fit draws with nvdiffrast on a CUDA GPU; this worker has none (or nvdiffrast does not load).")
    device = devices.device()
    feed = Feed(job)
    views = p["views"]
    weights = surface.view_weights(views)

    feed.step("load", "Reading the shell", 0, 1)
    vertices, faces = load_mesh(job.input(p["mesh"]))
    feed.log(f"shell: {len(vertices)} vertices, {len(faces)} faces")

    feed.step("remesh", "Remeshing to the fit's resolution", 0, 1)
    vertices, faces = surface.remesh(vertices, faces, surface.FIT_FACES)
    job.check()
    feed.part("detail", "detail", vertices * 1000.0, faces, max_faces=LIVE_FACES, replaces="detail")

    feed.step("atlas", "Unwrapping the albedo atlas", 0, 1)
    mapping = surface.atlas(vertices, faces, p["albedoSize"])
    feed.log(f"atlas: {len(mapping.uv)} UV vertices at {p['albedoSize']} px")
    job.check()

    fit_views = []
    for index, view in enumerate(views):
        feed.step("views", "Reading the views", index, len(views))
        normal = _rgb(job.input(view["normal"])) if view.get("normal") else None
        fit_views.append(surface.make_view(view["camera"], _rgb(job.input(view["picture"])), _gray(job.input(view["mask"])),
                                           normal, float(weights[index]), device))
        job.check()

    feed.step("albedo", "Baking the first albedo", 0, 1)
    fitter = surface.SurfaceFit(vertices, mapping, fit_views, iterations=p["iterations"], albedo_size=p["albedoSize"], device=device)
    job.check()

    def show(done: int) -> list[dict[str, Any]]:
        rows = fitter.measure()
        numbers = []
        for row, view in zip(rows, fit_views):
            name = compare_name(row["camera"])
            job.output(name).write_bytes(surface.png_bytes(surface.compare_image(view.drawing, row["render"])))
            feed.picture(name, "compare", row["camera"])
            numbers += [{"id": "photometric", "on": row["camera"], "value": row["photometric"]},
                        {"id": "iou", "on": row["camera"], "value": row["iou"]}]
            if row["normalDeg"] is not None:
                numbers.append({"id": "normalDeg", "on": row["camera"], "value": row["normalDeg"]})
        feed.measured(numbers)
        feed.log(f"step {done}: photometric {np.mean([r['photometric'] for r in rows]):.4f}, "
                 f"IoU {np.mean([r['iou'] for r in rows]):.4f}")
        return rows

    total = p["iterations"]
    rows: list[dict[str, Any]] = []
    for step in range(total):
        job.check()
        fitter.step()
        done = step + 1
        feed.step("fit", f"Fitting the surface (loss {fitter.last['loss']:.4f})", done, total)
        if done % p["liveEvery"] == 0 or done == total:
            feed.part("detail", "detail", fitter.vertices() * 1000.0, mapping.faces, max_faces=LIVE_FACES, replaces="detail")
        if done % COMPARE_EVERY == 0 or done == total:
            rows = show(done)

    feed.step("write", "Writing detail.glb, albedo.png and lights.json", 0, 3)
    albedo = fitter.albedo_u8()
    job.output("albedo.png").write_bytes(surface.png_bytes(albedo))
    feed.picture("albedo.png", "tile", None)
    feed.step("write", "Writing detail.glb, albedo.png and lights.json", 1, 3)
    job.output("detail.glb").write_bytes(surface.detail_glb(fitter.vertices(), mapping, albedo))
    feed.step("write", "Writing detail.glb, albedo.png and lights.json", 2, 3)
    job.output("lights.json").write_text(json.dumps(fitter.lights()))
    feed.step("write", "Writing detail.glb, albedo.png and lights.json", 3, 3)
    feed.flush()
    return {
        "iterations": total,
        "views": [{"camera": r["camera"], "photometric": r["photometric"], "normalDeg": r["normalDeg"], "iou": r["iou"]} for r in rows],
        "faces": int(len(mapping.faces)),
        "seconds": time.monotonic() - started,
    }
