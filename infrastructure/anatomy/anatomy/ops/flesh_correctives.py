"""`flesh_correctives` (3d-plan.md stage 9, GPU): the skin simulated over sampled range-of-motion poses, the deltas against plain
skinning fitted as sparse per-joint corrective shapes, the states baked, and the ML Deformer training data written
(`anatomy/plan/correctives.py` holds the sampling, skinning and fit).

Params (contracts/api.ts `FleshCorrectivesParams`): `body` (body.glb, skinned; its scene extras' `aistudioBody.limits` give the
ranges), `skeleton` (skeleton.json: the joints' frames and DOFs), `muscles`, `layers` (what the skin slides over), `poses` (how
many to simulate), `engine` (`xpbd` | `uipc`, the skin solver), `mlDeformer`, `states` (state ids or records for the
flesh bake, `anatomy/plan/sim/bake.py`; none to skip), `seed`.

Per pose the skeleton is turned (angles from the bind pose), the body skinned by linear blend skinning from body.glb's weights,
and simulated by `anatomy.plan.sim.gpu_skin.simulate(body, skeleton, layers, pose, engine, device=...)` (the input paths and
{joint: {dof: degrees}}; it answers the simulated vertices (n, 3) metres in body.glb's vertex order and its metrics); the
simulated skin is taken back to rest space by inverse skinning. Then the correctives are fitted.

Outputs: `baked.glb` (body.glb with the bake's morph targets and state animations when `states` is not empty, then the correctives
as morph targets `<joint>.<dof>@<degrees>`, which the Blender rig drives), `correctives.npz` (`correctives.save`) and, with
`mlDeformer`, Unreal's training data in the form Blender's `export_body` reads: `ml_poses.json` (`aistudio.ml-poses/1`: `tracks`,
each `<joint>.<dof>` the frames' angles in degrees from the bind pose, as the clips' tracks; the rig's axis map turns them onto its
bones) and `ml_deformer.npz` (`positions` (frames, vertices, 3) the simulated skin in metres, body.glb's frame and vertex order;
`poses` (frames, joints, 4) each skin joint's local rotation x, y, z, w; `joints` the skin joints' names; `rest` (vertices, 3);
`faces`; `angles` (frames, D) and `dofs` the `<joint>.<dof>` they turn).

Live: each simulated pose is the part `flesh:pose:<k>` on layer `flesh` (replacing the one before), each baked state's last frame
`flesh:state:<id>`; a step per pose; the fit's RMS residual is the number `correctiveErrorMm` on `flesh`. Result: { poses,
correctives, errorMm, states, seconds }. No model judges anything; every number is measured.
"""
from __future__ import annotations

import json
import time
from typing import Any

import numpy as np

from anatomy import gltf_rig
from anatomy.job import Job
from anatomy.live import Feed
from anatomy.plan import correctives as corr

OP = "flesh_correctives"

ENGINES = ("xpbd", "uipc")
BAKED, CORRECTIVES, ML_DEFORMER, ML_POSES = "baked.glb", "correctives.npz", "ml_deformer.npz", "ml_poses.json"
LIVE_FACES = 80_000
MAX_POSES = 5000


def simulator():
    """The skin simulation (builder B2.13's GPU skin); a function so a test can stand in for it."""
    from anatomy.plan.sim import gpu_skin

    return gpu_skin.simulate


def _limits(rig: gltf_rig.Rig) -> dict[str, Any]:
    gltf = rig.gltf
    if gltf is None or not gltf.scenes:
        return {}
    extras = gltf.scenes[gltf.scene or 0].extras or {}
    body = extras.get("aistudioBody") if isinstance(extras, dict) else None
    limits = body.get("limits") if isinstance(body, dict) else None
    return limits if isinstance(limits, dict) else {}


def _namespace(skeleton: dict[str, Any]):
    """A lazy resolver of the plan's namespace for expression axes (the plan, dials and seed skeleton.json was grown from)."""
    def ns():
        from anatomy.plan.resolve import resolve
        from anatomy.plan.schema import load_plan

        return resolve(load_plan(skeleton.get("plan") or "human"), skeleton.get("dials") or {}, int(skeleton.get("seed") or 0)).ns
    return ns


def _params(params: dict[str, Any]) -> dict[str, Any]:
    out = dict(params)
    for key in ("body", "skeleton", "muscles", "layers"):
        if not isinstance(out.get(key), str) or not out[key]:
            raise ValueError(f"{key} must name an input file.")
    poses = out.get("poses")
    if isinstance(poses, bool) or not isinstance(poses, int) or not 1 <= poses <= MAX_POSES:
        raise ValueError(f"poses must be a whole number from 1 to {MAX_POSES}.")
    if out.get("engine") not in ENGINES:
        raise ValueError(f"engine must be {', '.join(ENGINES)}, not {out.get('engine')!r}.")
    if not isinstance(out.get("mlDeformer"), bool):
        raise ValueError("mlDeformer must be true or false.")
    if not isinstance(out.get("states"), list):
        raise ValueError("states must be a list of state ids.")
    seed = out.get("seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be a whole number.")
    return out


def run(job: Job) -> dict[str, Any]:
    started = time.monotonic()
    params = _params(job.params or {})
    feed = Feed(job)
    body_path, skeleton_path = job.input(params["body"]), job.input(params["skeleton"])
    layers_path = job.input(params["layers"])
    job.input(params["muscles"])  # the simulation reads the muscles through the layers; the upload must be there
    count = int(params["poses"])
    steps = count + 4

    feed.step("read", "Reading the body and skeleton", 0, steps)
    rig = gltf_rig.read_rig(body_path)
    skeleton = json.loads(skeleton_path.read_text())
    dofs = corr.joint_dofs(rig, skeleton, _limits(rig), _namespace(skeleton))
    feed.log(f"{rig.vertex_count:,} vertices, {len(rig.names)} skin joints, {len(dofs)} joint DOFs with a range")

    feed.step("sample", "Sampling range-of-motion poses", 1, steps)
    angles = corr.sample_poses(dofs, count, int(params["seed"]))
    mask = corr.masks(rig, dofs)
    feed.log(f"{count} poses, seed {params['seed']}")

    simulate = simulator()
    from anatomy.gpu.device import device

    dev = device()
    n = rig.vertex_count
    deltas = np.zeros((count, n, 3), np.float32)
    cache = np.zeros((count, n, 3), np.float32) if params["mlDeformer"] else None
    rotations = np.zeros((count, len(rig.names), 4), np.float32) if params["mlDeformer"] else None
    for p in range(count):
        job.check()
        pose = corr.pose_of(dofs, angles[p])
        label = ", ".join(f"{j}.{d} {a:.0f}°" for j, ds in pose.items() for d, a in ds.items())
        feed.step("simulate", f"Simulating pose {p + 1} of {count}", 2 + p, steps)
        t0 = time.monotonic()
        G = corr.transforms(rig, dofs, angles[p])
        skinned, blend = corr.skin(rig, G)
        vertices, metrics = simulate(body_path, skeleton_path, layers_path, pose, params["engine"], device=dev)
        vertices = np.asarray(vertices, np.float64).reshape(-1, 3)
        if len(vertices) != n or not np.isfinite(vertices).all():
            raise ValueError(f"The skin simulation of pose {p + 1} gave {len(vertices)} vertices (finite: "
                             f"{bool(np.isfinite(vertices).all())}); the body has {n}.")
        deltas[p] = corr.to_rest(blend, vertices, skinned)
        if cache is not None:
            cache[p] = vertices
            rotations[p] = corr.local_rotations(rig, G)
        feed.part("flesh", f"flesh:pose:{p}", vertices * 1000.0, rig.faces, max_faces=LIVE_FACES, replaces="flesh:pose",
                  seconds=time.monotonic() - t0)
        shown = ", ".join(f"{k} {float(v):.3g}" for k, v in (metrics or {}).items() if isinstance(v, (int, float)))
        feed.log(f"pose {p + 1}: {label or 'rest'}{'; ' + shown if shown else ''}")

    feed.step("fit", "Fitting the corrective shapes", 2 + count, steps)
    result = corr.fit(angles, deltas, dofs, mask)
    feed.measured([{"id": "correctiveErrorMm", "on": "flesh", "value": result.error_mm}])
    feed.log(f"{len(result.names)} corrective shapes ({result.dropped} under {corr.MIN_SHAPE_MM} mm dropped), "
             f"RMS residual {result.error_mm:.2f} mm")
    corr.save(job.output(CORRECTIVES), result, dofs, angles)
    if cache is not None:
        tracks = {f"{d.joint}.{d.dof}": [round(float(a), 4) for a in angles[:, i]] for i, d in enumerate(dofs)}
        job.output(ML_POSES).write_text(json.dumps({"schema": "aistudio.ml-poses/1", "frames": count, "tracks": tracks}), encoding="utf-8")
        np.savez_compressed(job.output(ML_DEFORMER), positions=cache, poses=rotations, joints=np.array(rig.names, dtype=str),
                            rest=rig.positions.astype(np.float32), faces=rig.faces.astype(np.int32),
                            angles=angles.astype(np.float32), dofs=np.array([f"{d.joint}.{d.dof}" for d in dofs], dtype=str))
        feed.log(f"ML Deformer data: {count} frames of {n:,} vertices")

    feed.step("write", "Baking the states and writing baked.glb", 3 + count, steps)
    states: list[str] = []
    source = body_path
    staged = job.folder / "states.glb.tmp"
    if params["states"]:
        states = _bake_states(job, feed, rig, dofs, skeleton, params["states"], body_path, staged)
        source = staged
    try:
        corr.add_to_glb(source, job.output(BAKED), result.names, result.index, result.deltas)
    finally:
        staged.unlink(missing_ok=True)
    feed.step("done", "Correctives ready", steps, steps)
    feed.flush()
    return {"poses": count, "correctives": len(result.names), "errorMm": result.error_mm, "states": states,
            "seconds": time.monotonic() - started}


def _bake_states(job: Job, feed: Feed, rig: gltf_rig.Rig, dofs: list[corr.Dof], skeleton: dict[str, Any], requested: list,
                 body_path, staged) -> list[str]:
    """The states through the flesh bake (plan_bake's preview quality, the body tetrahedralized as one flesh layer on its skin
    joints); the bake's morph targets and animations written to `staged`."""
    from anatomy.ops.plan_bake import QUALITY
    from anatomy.plan.sim import bake
    from anatomy.plan.sim import tets as simtets

    settings = QUALITY["preview"]
    resolved = bake.resolve_states(requested, skeleton.get("plan") or "human")
    feed.log(f"baking states {', '.join(s['id'] for s in resolved)}")
    mesh = simtets.tetrahedralize_layers([{"label": "fat", "vertices": rig.positions, "faces": rig.faces}],
                                         target_tets=settings["targetTets"], bones=bake.rig_bones(rig))
    simtets.embed_render(mesh, rig.positions)
    axes: dict[str, dict[str, list[float]]] = {}
    for d in dofs:
        axes.setdefault(d.joint, {})[d.dof] = d.world_axis()
    result = bake.simulate(mesh, resolved, substeps=settings["substeps"], iterations=settings["iterations"],
                           settle=settings["settle"], faces=rig.faces, dofs=axes, progress=job.progress)
    for name, start, n in zip(result["names"], result["starts"], result["counts"]):
        feed.part("flesh", f"flesh:state:{name}", result["frames"][int(start) + int(n) - 1] * 1000.0, rig.faces,
                  max_faces=LIVE_FACES, replaces=f"flesh:state:{name}")
    basis = bake.pca(result["frames"] - rig.positions[None])
    bake.add_bake_to_glb(body_path, staged, {"mean": basis["mean"], "basis": basis["basis"], "weights": basis["weights"],
                                             "fps": result["fps"], "names": result["names"], "starts": result["starts"],
                                             "counts": result["counts"]})
    for s in result["states"]:
        feed.log(f"state {s['id']}: {s['frames']} frames, volume drift {s['volumeDrift'] * 100:.2f} %, "
                 f"deepest penetration {s['maxPenetrationMm']:.2f} mm")
    return list(result["names"])
