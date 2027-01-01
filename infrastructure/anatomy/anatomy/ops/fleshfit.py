"""Flesh-fit skin weights (3d-implementation.md §S10): per surface vertex, the linear-blend-skinning weights that best reproduce
the passive solve's positions over every pose of the battery (SSDR-style, Le & Deng 2012): non-negative, at most `slots`
influences, summing to 1. Per vertex a constrained least squares: NNLS over the nearest candidate bones with a stiff
sum-to-one row, the largest `slots` kept and refitted, then projected onto the simplex. What LBS cannot reach is the residual
(simulated − LBS) per pose: the pose corrective set before PCA.

Inputs `surface.glb` (the rest surface, the vertices the cage embeds, in order) and `passive.f32` (poses × vertices × 3, the
passive op). Params: `bones` and `poses` exactly as the passive op got them, `slots` (4). Writes `flesh.joint.u16` (vertices ×
slots, indices into `bones`), `flesh.weight.f32` (vertices × slots, unused slots 0) and `flesh.residual.f32` (poses ×
vertices × 3). Result: { rms (residual, m), maxInfluences, partitionError (largest |Σw − 1|) }.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from anatomy import flesh
from anatomy.job import Job
from anatomy.mesh import load_mesh
from anatomy.ops.passive import poses_of

OP = "fleshfit"

SURFACE = "surface.glb"
PASSIVE = "passive.f32"
JOINT = "flesh.joint.u16"
WEIGHT = "flesh.weight.f32"
RESIDUAL = "flesh.residual.f32"
SLOTS = 4
CANDIDATES = 8  # nearest bones tried per vertex (at least `slots`)
CHUNK = 2048


def project_simplex(w: np.ndarray) -> np.ndarray:
    """The Euclidean projection of `w` onto { w ≥ 0, Σw = 1 } (Duchi et al. 2008)."""
    u = np.sort(w)[::-1]
    cumulative = np.cumsum(u) - 1
    k = np.arange(1, len(w) + 1)
    rho = np.flatnonzero(u - cumulative / k > 0)[-1]
    return np.maximum(w - cumulative[rho] / (rho + 1), 0)


def segment_distances(points: np.ndarray, heads: np.ndarray, tails: np.ndarray) -> np.ndarray:
    """(n, B) distance from each point to each bone's head–tail segment."""
    axis = tails - heads
    length2 = np.maximum(np.einsum("ba,ba->b", axis, axis), 1e-300)
    rel = points[:, None, :] - heads[None, :, :]
    t = np.clip(np.einsum("nba,ba->nb", rel, axis) / length2, 0, 1)
    return np.linalg.norm(rel - t[:, :, None] * axis[None, :, :], axis=2)


def _nnls_simplex(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    from scipy.optimize import nnls

    weight = 10 * float(np.linalg.norm(a)) / np.sqrt(a.shape[1]) + 1e-12
    w, _ = nnls(np.vstack([a, np.full((1, a.shape[1]), weight)]), np.append(b, weight))
    return w


def fit_weights(rest: np.ndarray, simulated: np.ndarray, transforms: np.ndarray, candidates: np.ndarray, slots: int,
                progress: Any = None) -> tuple[np.ndarray, np.ndarray]:
    """Per vertex joint indices (n, slots) and weights (n, slots) fitting `simulated` (P, n, 3) as Σ_b w_b T_pb · rest, the
    bones tried being each vertex's `candidates` (n, K), nearest first."""
    n = len(rest)
    poses = len(transforms)
    joints = np.zeros((n, slots), np.int64)
    weights = np.zeros((n, slots), np.float64)
    for begin in range(0, n, CHUNK):
        end = min(begin + CHUNK, n)
        c = candidates[begin:end]
        # (chunk, K, P, 3): every candidate bone's transform of the rest vertex in every pose.
        t = transforms[:, c]  # (P, chunk, K, 4, 4)
        moved = np.einsum("pnkab,nb->nkpa", t[..., :3, :3], rest[begin:end]) + t[..., :3, 3].transpose(1, 2, 0, 3)
        for i in range(end - begin):
            a = moved[i].reshape(len(c[i]), poses * 3).T
            b = simulated[:, begin + i].reshape(-1)
            w = _nnls_simplex(a, b)
            keep = np.argsort(-w, kind="stable")[:slots]
            keep = keep[w[keep] > 0]
            if len(keep) == 0:
                keep = np.array([0])  # nothing explains it: the nearest bone alone
                w_keep = np.ones(1)
            else:
                w_keep = project_simplex(_nnls_simplex(a[:, keep], b))
            joints[begin + i, :len(keep)] = c[i][keep]
            weights[begin + i, :len(keep)] = w_keep
        if progress is not None:
            progress(end, n)
    return joints, weights


def blend(rest: np.ndarray, transforms: np.ndarray, joints: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Linear blend skinning (P, n, 3) of the rest vertices."""
    t = transforms[:, joints]  # (P, n, slots, 4, 4)
    moved = np.einsum("pnsab,nb->pnsa", t[..., :3, :3], rest) + t[..., :3, 3]
    return np.einsum("ns,pnsa->pna", weights, moved)


def run(job: Job) -> dict[str, Any]:
    params = job.params
    bones = params.get("bones") or []
    if not bones:
        raise ValueError("The fit needs the bones.")
    poses = poses_of(params)
    slots = int(params.get("slots", SLOTS))
    if not 1 <= slots <= 16:
        raise ValueError("slots must be between 1 and 16.")
    if len(bones) > 65535:
        raise ValueError("More bones than a u16 joint index holds.")
    rest, _ = load_mesh(job.input(SURFACE))
    data = np.fromfile(job.input(PASSIVE), dtype="<f4")
    if data.size != len(poses) * len(rest) * 3:
        raise ValueError(f"passive.f32 holds {data.size} values; {len(poses)} poses of {len(rest)} vertices need "
                         f"{len(poses) * len(rest) * 3}.")
    simulated = data.reshape(len(poses), len(rest), 3).astype(np.float64)
    transforms = np.stack([flesh.pose_transforms(bones, pose.get("rotations", {})) for pose in poses])

    heads = np.array([b["head"] for b in bones], np.float64)
    tails = np.array([b["tail"] for b in bones], np.float64)
    count = min(len(bones), max(CANDIDATES, slots))
    candidates = np.argsort(segment_distances(rest, heads, tails), axis=1, kind="stable")[:, :count]

    job.progress("fit", 0, len(rest))
    joints, weights = fit_weights(rest, simulated, transforms, candidates, slots,
                                  progress=lambda done, total: job.progress("fit", done, total))
    residual = np.empty_like(simulated)
    for begin in range(0, len(rest), CHUNK):
        end = min(begin + CHUNK, len(rest))
        residual[:, begin:end] = simulated[:, begin:end] - blend(rest[begin:end], transforms, joints[begin:end], weights[begin:end])

    joints.astype("<u2").tofile(job.output(JOINT))
    weights.astype("<f4").tofile(job.output(WEIGHT))
    residual.astype("<f4").tofile(job.output(RESIDUAL))
    job.progress("done", len(rest), len(rest))
    return {
        "rms": float(np.sqrt(np.mean(residual ** 2))) if residual.size else 0.0,
        "maxInfluences": int((weights > 0).sum(axis=1).max(initial=0)),
        "partitionError": float(np.abs(weights.sum(axis=1) - 1).max(initial=0)),
    }
