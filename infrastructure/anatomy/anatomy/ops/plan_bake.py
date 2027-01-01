"""Simulation bakes of a body for a state list (docs/design.md §9 and §11, spec/simulation.md §3), the CPU tissue path of the
body-plan generator (`anatomy/plan/sim`).

Inputs: `body.glb` (a skinned body: the canonical mesh or any skinned mesh; its mesh, in its own bind space, is what gets
baked), optional `tets.npz` (the grown layers' tet mesh, `anatomy/plan/sim/tets.py`; the GLB's vertices are re-embedded when its
embedding does not match them). Without tets the GLB's mesh is tetrahedralized as one flesh layer (label `fat`), pinned to
bones made from its skin joints (`bake.rig_bones`).

Also `regions.npz` (`labels` int16 per body.glb vertex, `names`: the body regions of `anatomy.plan.regions`): each tet takes the
region of its nearest vertex and its stiffness, damping, mass and gravity come from the `flesh` dials of that region
(`anatomy/plan/sim/flesh.py`).

Params: `plan` (the plan, default `human`), `dials` (dial values for `anatomy.plan.resolve.resolve`; the `flesh` group and
`tone` are read), `states` (state ids from `plans/human/states/` or inline state records; at least one), `fps` (30), `seconds` (every
state's length; default each state's own), `quality` (`preview`: coarse tets and few substeps; `full`), `dofs` ({ joint key:
{ dof: axis } } naming the body's joint axes for pose keyframes), `fluidSplatMm` (a voxel for the last fluid frame's density
grid; 0 = none).

Outputs: `bake.npz` (`bake.save_bake`), `baked.glb` (the body with the bake's morph targets and one weights animation per
state) and `report.json` (`aistudio.plan-bake/1`: per state its volume drift, deepest collider penetration, energy curve,
largest edge stretch and anything it named that the body lacks; the PCA's size, explained variance and reconstruction
error; the solve's seconds; per state `regions`: each soft region's peak displacement from rest in mm and, once the motion has
ended, the seconds until it stays within 1 mm of where it ends up), `softness.bin` (little-endian float32, one per body.glb
vertex in its order: the jiggle softness 0..1 the viewer's live preview uses, region softness × `jiggle`, smoothed) and, when
a state `bounce` is baked, `preview.png` (frames of it side by side, soft regions coloured by displacement). No model judges anything; every number is measured.
"""
from __future__ import annotations

import json
from typing import Any

import numpy as np

from anatomy.job import Job
from anatomy.plan.sim import bake, flesh
from anatomy.plan.sim import tets as simtets

OP = "plan_bake"

QUALITY: dict[str, dict[str, Any]] = {
    "preview": {"targetTets": 8000, "substeps": 8, "iterations": 1, "settle": 0.5, "fluidSpacing": 1.5e-3},
    "full": {"targetTets": 40000, "substeps": 24, "iterations": 2, "settle": 1.0, "fluidSpacing": 0.8e-3},
}


def run(job: Job) -> dict[str, Any]:
    params = job.params or {}
    quality = params.get("quality", "preview")
    if quality not in QUALITY:
        raise ValueError(f"quality must be {' or '.join(QUALITY)}, not {quality!r}.")
    settings = QUALITY[quality]
    fps = float(params.get("fps", 30))
    seconds = params.get("seconds")
    seconds = None if seconds is None else float(seconds)
    splat_mm = float(params.get("fluidSplatMm", 0.0))
    if not fps > 0 or (seconds is not None and not seconds > 0) or splat_mm < 0:
        raise ValueError("fps and seconds must be positive and fluidSplatMm at least 0.")
    states = bake.resolve_states(params.get("states") or [], params.get("plan", "human"))
    from anatomy.plan.resolve import resolve
    from anatomy.plan.schema import load_plan

    dials = flesh.read_dials(resolve(load_plan(params.get("plan", "human")), params.get("dials")))

    job.progress("reading", 0, 1)
    positions, faces, rig = bake.glb_mesh(job.input("body.glb"))
    embedding: dict[str, Any] = {}
    if "tets.npz" in job.inputs:
        mesh = simtets.load(job.input("tets.npz"))
        if len(mesh.embed_tet) != len(positions):
            embedding = simtets.embed_render(mesh, positions)
    else:
        if rig is None:
            raise ValueError("Without tets.npz the body must be skinned: its joints are the bones the flesh hangs on.")
        job.progress("tetrahedralizing", 0, 1)
        mesh = simtets.tetrahedralize_layers([{"label": "fat", "vertices": positions, "faces": faces}],
                                             target_tets=settings["targetTets"], bones=bake.rig_bones(rig))
        embedding = simtets.embed_render(mesh, positions)

    with np.load(job.input("regions.npz"), allow_pickle=False) as data:
        labels, names = data["labels"].astype(np.int64), [str(n) for n in data["names"]]
    if len(labels) != len(positions):
        raise ValueError(f"regions.npz has {len(labels)} labels but the body has {len(positions)} vertices.")
    tissue = flesh.tissue(mesh, positions, labels, names, dials)

    result = bake.simulate(mesh, states, fps=fps, seconds=seconds, substeps=settings["substeps"],
                           iterations=settings["iterations"], settle=settings["settle"], faces=faces,
                           fluid_spacing=settings["fluidSpacing"], splat_voxel=splat_mm / 1000.0, dofs=params.get("dofs"),
                           tissue=tissue, stretch=flesh.stretch(dials), tone=dials["tone"], regions=(names, labels),
                           jiggle=float(dials["jiggle"]), progress=job.progress)

    job.progress("compressing", 0, 1)
    basis = bake.pca(result["frames"] - positions[None])
    data = {"mean": basis["mean"], "basis": basis["basis"], "weights": basis["weights"], "fps": fps,
            "names": result["names"], "starts": result["starts"], "counts": result["counts"], "fluid": result["fluid"],
            "density": result["density"], "voxel": splat_mm / 1000.0}
    bake.save_bake(job.output("bake.npz"), data)
    written = bake.add_bake_to_glb(job.input("body.glb"), job.output("baked.glb"), data)

    job.output("softness.bin").write_bytes(flesh.vertex_softness(labels, names, faces, dials).tobytes())
    previewed = _preview(job, result, faces)

    report = {
        "schema": "aistudio.plan-bake/1",
        "quality": quality,
        "fps": fps,
        "vertices": int(len(positions)),
        "tets": int(len(mesh.tets)),
        "pinned": int((mesh.pinned >= 0).sum()),
        "embedding": embedding,
        "states": result["states"],
        "volumeDrift": max(s["volumeDrift"] for s in result["states"]),
        "maxPenetrationMm": max(s["maxPenetrationMm"] for s in result["states"]),
        "maxStretch": max(s["maxStretch"] for s in result["states"]),
        "pca": {"k": int(len(basis["basis"])), "explained": basis["explained"], "errorMm": basis["error"] * 1000.0},
        "morphTargets": written["targets"],
        "animations": written["animations"],
        "dials": dials,
        "preview": previewed,
        "seconds": result["seconds"],
    }
    job.output("report.json").write_text(json.dumps(report, allow_nan=False, default=_number))
    job.progress("done", 1, 1)
    return {k: v for k, v in report.items() if k != "states"} | {
        "states": [{k: v for k, v in s.items() if k != "energy"} for s in result["states"]]}


def _number(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"{type(value).__name__} is not JSON.")


PREVIEW_STATE = "bounce"
PREVIEW_FRAMES = 4
PREVIEW_SIZE = (256, 384)
PREVIEW_BUCKETS = 8
GREY, HOT = np.array([0.72, 0.72, 0.72]), np.array([0.9, 0.12, 0.08])


def _preview(job: Job, result: dict[str, Any], faces: np.ndarray) -> bool:
    """`preview.png`: PREVIEW_FRAMES frames of the `bounce` state, soft regions coloured grey to red by displacement."""
    from anatomy.plan import preview

    if PREVIEW_STATE not in result["names"] or result["soft"] is None:
        return False
    k = result["names"].index(PREVIEW_STATE)
    start, count = int(result["starts"][k]), int(result["counts"][k])
    disp = result["soft"]["disp"][k]
    if not len(result["soft"]["index"]):
        return False
    picks = np.unique(np.linspace(0, count - 1, PREVIEW_FRAMES + 2).astype(int)[1:-1])
    magnitude = np.linalg.norm(disp[picks], axis=2)
    top = max(float(magnitude.max()), 1e-3)
    everything = result["frames"][start:start + count] * 1000.0
    cameras = [c for c in preview.standard_cameras(everything.min(axis=(0, 1)), everything.max(axis=(0, 1)), PREVIEW_SIZE)
               if c["label"] == "left"]
    images = []
    for row, f in enumerate(picks):
        vertex = np.zeros(len(everything[f]))
        vertex[result["soft"]["index"]] = magnitude[row] / top
        bucket = np.minimum((vertex[faces].mean(axis=1) * PREVIEW_BUCKETS).astype(int), PREVIEW_BUCKETS - 1)
        meshes = []
        for b in np.unique(bucket):
            share = (b + 0.5) / PREVIEW_BUCKETS
            meshes.append((everything[f], faces[bucket == b], GREY + (HOT - GREY) * share if b else GREY))
        images.append(preview.render(meshes, cameras, PREVIEW_SIZE)[0])
    labels = [f"{f / result['fps']:.2f} s" for f in picks]
    preview.sheet(images, labels, columns=len(images)).save(job.output("preview.png"))
    return True
