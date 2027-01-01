"""Bounded biharmonic weights (Jacobson et al. 2011) on the tet cage, one of S10's five weight fields (3d-implementation.md
§11 S10): igl `bbw` over the cage's tets with the bone handles as boundary conditions (every cage vertex the cage op pinned to
a bone is 1 for that bone and 0 for the rest), normalised per cage vertex, carried to the surface by the cage's barycentric
embedding, the top `slots` kept and renormalised. Writes `bbw.joint.u16` and `bbw.weight.f32` (anatomy/tets.py).

Inputs: `surface.glb`, `cage.npz` (the `cage` op's, built for the same bones). Params: `bones`, `slots` (default 4).
Result: { slots, maxInfluences, partitionError, joints, weights }.
"""

from __future__ import annotations

import numpy as np

from anatomy.job import Job
from anatomy.mesh import load_mesh
from anatomy.tets import bones_of, keep_top, load_cage, write_weights

OP = "bbw"

NAME = "bbw"
SLOTS = 4


def _bbw_worker(vertices: np.ndarray, tets: np.ndarray, handles: np.ndarray, bc: np.ndarray, queue) -> None:
    try:
        import igl

        w = igl.bbw(np.ascontiguousarray(vertices, np.float64), np.ascontiguousarray(tets, np.int64),
                    np.ascontiguousarray(handles, np.int64), np.ascontiguousarray(bc, np.float64))
        queue.put(("ok", np.asarray(w, np.float64)))
    except Exception as exc:
        queue.put(("err", str(exc) or exc.__class__.__name__))


def cage_weights(vertices: np.ndarray, tets: np.ndarray, pinned: np.ndarray, bones: int) -> np.ndarray:
    """Weights (n, bones) per cage vertex, rows summing to 1, from igl `bbw` with the pinned vertices as handles."""
    if bones == 1:
        return np.ones((len(vertices), 1))
    handles = np.flatnonzero(pinned >= 0)
    missing = sorted(set(range(bones)) - set(pinned[handles].tolist()))
    if missing:
        raise ValueError(f"The cage pins no vertex to bone {missing[0]}; rebuild it.")
    import multiprocessing

    bc = np.zeros((len(handles), bones))
    bc[np.arange(len(handles)), pinned[handles]] = 1.0
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    proc = ctx.Process(target=_bbw_worker, args=(vertices, tets, handles, bc, queue), daemon=True)
    proc.start()
    result = queue.get()
    proc.join()
    if result[0] == "err":
        raise RuntimeError(result[1])
    w = np.clip(result[1], 0.0, None)
    sums = w.sum(axis=1, keepdims=True)
    return np.where(sums > 0, w / np.maximum(sums, 1e-30), 1.0 / bones)


def run(job: Job) -> dict:
    params = job.params or {}
    ids, _, _, _ = bones_of(params)
    slots = int(params.get("slots", SLOTS))
    if slots < 1:
        raise ValueError("slots must be at least 1.")
    job.progress("reading", 0, 3)
    surface, _ = load_mesh(job.input("surface.glb"))
    cage = load_cage(job.input("cage.npz"))
    if [str(x) for x in cage["boneIds"].tolist()] != ids:
        raise ValueError("cage.npz was built for other bones; rebuild it with these.")
    if len(cage["embedTet"]) != len(surface):
        raise ValueError(f"cage.npz embeds {len(cage['embedTet'])} vertices, but surface.glb has {len(surface)}.")

    job.progress("solving", 1, 3)
    w = cage_weights(cage["vertices"], cage["tets"], cage["pinnedBone"], len(ids))

    job.progress("writing", 2, 3)
    corners = cage["tets"][cage["embedTet"]]
    on_surface = np.einsum("nk,nkb->nb", cage["embedBary"], w[corners])
    joints, weights = keep_top(on_surface, slots)
    result = write_weights(job, NAME, joints, weights)
    job.progress("done", 3, 3)
    return result
