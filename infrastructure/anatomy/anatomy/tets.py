"""The tet cage and the skinning weights shared by the weight and tissue ops (3d-implementation.md §11 S10, §13.2).

- Bones arrive as params `bones: { id, parent, head, tail, radius }[]` (metres, canonical frame); `bones_of` checks and splits
  them, `segment_distance` measures points against their segments.
- `cage.npz` (written by the `cage` op, read by `bbw` and S12) holds plain arrays, no pickles:
  `vertices` f64 (n, 3); `tets` i64 (m, 4), positively oriented; `tetBone` i32 (m,) nearest bone; `tetRegion` u8 (m,) an index
  into `REGIONS`; `pinnedBone` i32 (n,) the bone a vertex is held to (Dirichlet), -1 for a free vertex; `embedTet` i64 (s,) and
  `embedBary` f64 (s, 4) the surface's vertices in the cage; `boneCapsules` f64 (b, 7) head xyz, tail xyz and the capsule radius
  `r_b`; `boneIds` the bones' ids in order.
- Weights are written as `<name>.joint.u16` and `<name>.weight.f32` (raw little-endian, `slots` per vertex, joints index the
  bones, rows sorted by weight, zero-padded with joint 0 and weight 0).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from anatomy.job import Job

REGIONS = ("fat", "muscle", "deep")
CAGE_KEYS = ("vertices", "tets", "tetBone", "tetRegion", "pinnedBone", "embedTet", "embedBary", "boneCapsules", "boneIds")
CHUNK = 8192


def bones_of(params: dict[str, Any]) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """The bones' ids, heads (b, 3), tails (b, 3) and radii (b,) from `params['bones']`."""
    bones = params.get("bones")
    if not isinstance(bones, list) or not bones:
        raise ValueError("The op needs bones: { id, parent, head, tail, radius }[].")
    ids, heads, tails, radii = [], [], [], []
    for bone in bones:
        if not isinstance(bone, dict) or not isinstance(bone.get("id"), str) or not bone["id"]:
            raise ValueError("Every bone needs a string id.")
        head, tail = np.asarray(bone.get("head"), np.float64), np.asarray(bone.get("tail"), np.float64)
        if head.shape != (3,) or tail.shape != (3,) or not (np.isfinite(head).all() and np.isfinite(tail).all()):
            raise ValueError(f"The bone {bone['id']!r} needs a head and a tail of three numbers.")
        radius = float(bone.get("radius", 0))
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError(f"The bone {bone['id']!r} needs a positive radius.")
        ids.append(bone["id"])
        heads.append(head)
        tails.append(tail)
        radii.append(radius)
    if len(set(ids)) != len(ids):
        raise ValueError("Two bones share an id.")
    known = set(ids)
    for bone in bones:
        parent = bone.get("parent")
        if parent is not None and parent not in known:
            raise ValueError(f"The bone {bone['id']!r} names a parent {parent!r} that is not a bone.")
    return ids, np.asarray(heads), np.asarray(tails), np.asarray(radii)


def segment_distance(points: np.ndarray, heads: np.ndarray, tails: np.ndarray) -> np.ndarray:
    """Distance (n, b) from every point to every bone's segment."""
    points = np.asarray(points, np.float64)
    out = np.empty((len(points), len(heads)))
    axis = tails - heads
    length2 = np.maximum(np.einsum("ij,ij->i", axis, axis), 1e-30)
    for start in range(0, len(points), CHUNK):
        p = points[start:start + CHUNK, None, :] - heads[None]
        t = np.clip(np.einsum("nbk,bk->nb", p, axis) / length2, 0.0, 1.0)
        out[start:start + CHUNK] = np.linalg.norm(p - t[..., None] * axis[None], axis=2)
    return out


def signed_volumes(vertices: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Signed volume per tet; positive when (v1 - v0, v2 - v0, v3 - v0) is right-handed."""
    v = vertices[tets]
    return np.einsum("ij,ij->i", v[:, 1] - v[:, 0], np.cross(v[:, 2] - v[:, 0], v[:, 3] - v[:, 0])) / 6


def min_dihedral(vertices: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """The smallest interior dihedral angle per tet, in degrees (0 for a flat tet)."""
    v = vertices[tets]
    normals = []
    for i in range(4):
        j, k, l = [x for x in range(4) if x != i]
        n = np.cross(v[:, k] - v[:, j], v[:, l] - v[:, j])
        away = np.einsum("ij,ij->i", n, v[:, i] - v[:, j]) > 0
        n[away] *= -1  # outward: away from the opposite vertex
        normals.append(n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30))
    angles = []
    for a in range(4):
        for b in range(a + 1, 4):
            cos = np.clip(np.einsum("ij,ij->i", normals[a], normals[b]), -1.0, 1.0)
            angles.append(np.pi - np.arccos(cos))
    return np.degrees(np.min(angles, axis=0))


def barycentric(points: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Barycentric coordinates (n, 4) of each point in its tet's corners (n, 4, 3); NaN for a flat tet."""
    edges = np.stack([corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 0]], axis=2)
    det = np.linalg.det(edges)
    flat = np.abs(det) < 1e-18
    edges[flat] = np.eye(3)
    rest = np.linalg.solve(edges, (points - corners[:, 0])[..., None])[..., 0]
    bary = np.concatenate([1 - rest.sum(axis=1, keepdims=True), rest], axis=1)
    bary[flat] = np.nan
    return bary


def embed(points: np.ndarray, vertices: np.ndarray, tets: np.ndarray, candidates: int = 32,
          tolerance: float = 1e-6) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Each point's tet and barycentric weights. A point inside no candidate tet (its smallest weight below -tolerance) is
    snapped into the candidate it is least outside of: negative weights dropped, the rest renormalised. Returns the tet ids
    (n,), weights (n, 4), whether each point was snapped (n,) and how far it moved (n,)."""
    from scipy.spatial import cKDTree

    points = np.asarray(points, np.float64)
    centroids = vertices[tets].mean(axis=1)
    k = min(candidates, len(tets))
    _, near = cKDTree(centroids).query(points, k=k)
    near = near.reshape(len(points), k)
    tet = np.empty(len(points), np.int64)
    bary = np.empty((len(points), 4))
    for start in range(0, len(points), CHUNK // 4):
        p = points[start:start + CHUNK // 4]
        ids = near[start:start + CHUNK // 4]
        b = barycentric(np.repeat(p, k, axis=0), vertices[tets[ids.reshape(-1)]]).reshape(len(p), k, 4)
        score = np.nan_to_num(b.min(axis=2), nan=-np.inf)
        best = score.argmax(axis=1)
        tet[start:start + len(p)] = ids[np.arange(len(p)), best]
        bary[start:start + len(p)] = b[np.arange(len(p)), best]
    snapped = ~(bary.min(axis=1) >= -tolerance)
    clamped = np.clip(np.nan_to_num(bary[snapped], nan=0.0), 0.0, None)
    sums = clamped.sum(axis=1, keepdims=True)
    clamped = np.where(sums > 0, clamped / np.maximum(sums, 1e-30), 0.25)
    bary[snapped] = clamped
    moved = np.linalg.norm(np.einsum("nk,nkd->nd", bary, vertices[tets[tet]]) - points, axis=1)
    return tet, bary, snapped, moved


def save_cage(path: str | Path, cage: dict[str, Any]) -> None:
    missing = [key for key in CAGE_KEYS if key not in cage]
    if missing:
        raise ValueError(f"The cage is missing {', '.join(missing)}.")
    with open(path, "wb") as handle:
        np.savez_compressed(handle, **{key: np.asarray(cage[key]) for key in CAGE_KEYS})


def load_cage(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        missing = [key for key in CAGE_KEYS if key not in data.files]
        if missing:
            raise ValueError(f"{Path(path).name} is not a cage: it has no {', '.join(missing)}.")
        return {key: data[key] for key in CAGE_KEYS}


def keep_top(weights: np.ndarray, slots: int) -> tuple[np.ndarray, np.ndarray]:
    """The `slots` largest non-negative weights per row, sorted down, renormalised to sum to 1: joints u16 (n, slots) and
    weights f32 (n, slots), zero-padded. A row with no positive weight goes wholly to its largest entry."""
    w = np.nan_to_num(np.asarray(weights, np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    n, b = w.shape
    if slots < 1:
        raise ValueError("slots must be at least 1.")
    order = np.argsort(-w, axis=1, kind="stable")[:, :min(slots, b)]
    top = np.clip(np.take_along_axis(w, order, axis=1), 0.0, None)
    sums = top.sum(axis=1)
    empty = sums <= 0
    top[empty] = 0.0
    top[empty, 0] = 1.0
    top /= top.sum(axis=1, keepdims=True)
    joints = np.zeros((n, slots), np.uint16)
    out = np.zeros((n, slots), np.float32)
    joints[:, :order.shape[1]] = order
    out[:, :order.shape[1]] = top
    joints[out == 0] = 0
    return joints, out


def write_weights(job: Job, name: str, joints: np.ndarray, weights: np.ndarray) -> dict[str, Any]:
    """Writes `<name>.joint.u16` and `<name>.weight.f32` and returns the weight result: { slots, maxInfluences,
    partitionError, joints, weights } with the two files as BinaryArrays."""
    n, slots = weights.shape
    joint_file, weight_file = f"{name}.joint.u16", f"{name}.weight.f32"
    job.output(joint_file).write_bytes(np.ascontiguousarray(joints, "<u2").tobytes())
    job.output(weight_file).write_bytes(np.ascontiguousarray(weights, "<f4").tobytes())
    return {
        "slots": int(slots),
        "maxInfluences": int((weights > 0).sum(axis=1).max()) if n else 0,
        "partitionError": float(np.abs(weights.astype(np.float64).sum(axis=1) - 1).max()) if n else 0.0,
        "joints": {"file": joint_file, "dtype": "u16", "shape": [int(n), int(slots)]},
        "weights": {"file": weight_file, "dtype": "f32", "shape": [int(n), int(slots)]},
    }
