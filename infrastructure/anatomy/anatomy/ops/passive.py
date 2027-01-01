"""The passive flesh solve over a pose battery (3d-implementation.md §S10 flesh-fit, §13.4 with activation 0): the cage's pinned
vertices follow their bone rigidly per pose (forward kinematics, rotations local about each bone's head), the soft volume settles
under Stable Neo-Hookean elasticity and gravity (`anatomy.flesh`), and the embedded surface is read back by barycentric
embedding. One factorisation serves every pose. Writes `passive.f32`: poses × embedded vertices × 3, float32 little-endian.

Input `cage.npz` (the cage op): vertices (n, 3), tets (m, 4), tetRegion (m,) 0 fat / 1 muscle / 2 deep, pinnedBone (n,) the
index into `bones` a vertex follows (−1 free), embedTet (k,), embedBary (k, 4).
Params: `bones` ({ id, parent, head, tail, radius }[], the order pinnedBone indexes), `poses` ({ id, rotations: { bone:
[w, x, y, z] } }[]), `materials` ({ region, youngPa, density }[], overriding the defaults), `poisson` (0.49), `gravity` (true:
−9.81 m/s² along −Y), `iterations` (L-BFGS cap per pose, 200). Result: { poses: [{ id, iterations, gradNorm, volumeRatio:
{ min, max } }], factorMs, solveMs }.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from anatomy import flesh
from anatomy.job import Job

OP = "passive"

INPUT = "cage.npz"
OUTPUT = "passive.f32"


def load_cage(path: Any) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        missing = [k for k in ("vertices", "tets", "tetRegion", "pinnedBone", "embedTet", "embedBary") if k not in data.files]
        if missing:
            raise ValueError(f"The cage is missing {', '.join(missing)}.")
        cage = {k: np.asarray(data[k]) for k in ("vertices", "tets", "tetRegion", "pinnedBone", "embedTet", "embedBary")}
    if len(cage["pinnedBone"]) != len(cage["vertices"]) or len(cage["tetRegion"]) != len(cage["tets"]):
        raise ValueError("The cage's per-vertex and per-tet arrays do not match its vertices and tets.")
    if len(cage["embedTet"]) != len(cage["embedBary"]) or cage["embedBary"].ndim != 2 or cage["embedBary"].shape[1] != 4:
        raise ValueError("The cage's embedding needs a tet and four barycentric weights per surface vertex.")
    if len(cage["embedTet"]) and (cage["embedTet"].min() < 0 or cage["embedTet"].max() >= len(cage["tets"])):
        raise ValueError("The cage embeds a vertex in a tet that does not exist.")
    return cage


def poses_of(params: dict[str, Any]) -> list[dict[str, Any]]:
    poses = params.get("poses") or []
    if not poses:
        raise ValueError("The battery has no poses.")
    for pose in poses:
        if not isinstance(pose.get("id"), str) or not isinstance(pose.get("rotations", {}), dict):
            raise ValueError("Every pose needs an id and its rotations by bone.")
    return poses


def run(job: Job) -> dict[str, Any]:
    params = job.params
    bones = params.get("bones") or []
    if not bones:
        raise ValueError("The solve needs the bones.")
    poses = poses_of(params)
    cage = load_cage(job.input(INPUT))
    pinned_bone = cage["pinnedBone"].astype(np.int64)
    if pinned_bone.max(initial=-1) >= len(bones) or pinned_bone.min(initial=0) < -1:
        raise ValueError("The cage pins a vertex to a bone that is not in the bone list.")
    young, density = flesh.tet_materials(cage["tetRegion"], params.get("materials"))
    iterations = int(params.get("iterations", 200))
    if iterations < 1:
        raise ValueError("iterations must be at least 1.")

    job.progress("factor", 0, len(poses) + 1)
    solver = flesh.FleshSolver(cage["vertices"], cage["tets"], pinned_bone >= 0, young, density,
                               poisson=float(params.get("poisson", flesh.POISSON)),
                               gravity=flesh.GRAVITY if params.get("gravity", True) else None)
    rest_pins = solver.rest[solver.fixed]
    pin_bone = pinned_bone[solver.fixed]
    out = np.empty((len(poses), len(cage["embedTet"]), 3), np.float32)
    report = []
    started = time.perf_counter()
    for p, pose in enumerate(poses):
        job.progress("solve", p + 1, len(poses) + 1)
        world = flesh.pose_transforms(bones, pose.get("rotations", {}))
        target = np.einsum("pab,pb->pa", world[pin_bone, :3, :3], rest_pins) + world[pin_bone, :3, 3]
        solution = solver.solve(target, iterations=iterations)
        out[p] = flesh.embed(solution.positions, solver.tets, cage["embedTet"], cage["embedBary"])
        report.append({
            "id": pose["id"], "iterations": solution.iterations, "gradNorm": solution.grad_norm,
            "volumeRatio": {"min": float(solution.volume_ratio.min()), "max": float(solution.volume_ratio.max())},
        })
    solve_ms = (time.perf_counter() - started) * 1000
    out.astype("<f4").tofile(job.output(OUTPUT))
    job.progress("done", len(poses) + 1, len(poses) + 1)
    return {"poses": report, "factorMs": solver.factor_ms, "solveMs": solve_ms}
