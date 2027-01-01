"""The quick two-bone binding S9's geometric tests share (3d-implementation.md §S9): one joint, the bone into it (proximal) and
the bone out of it (distal), and per vertex the weight of the distal bone.

Inputs: `surface.glb` and `segments.u8`, one byte per vertex of the surface in load order: 0 elsewhere, 1 the proximal segment,
2 the distal segment, 3 the joint band. Params: `joint`, `proximal` (the parent joint) and `distal` (the child joint or the
segment's end), each a Vec3.

The weights: 0 elsewhere and on the proximal segment, 1 on the distal segment, and across the band a harmonic field (bone heat
without the heat term: the uniform graph Laplacian solved with the band's neighbours in the two segments as fixed values),
pulled weakly toward a smoothstep of the inverse-distance ratio to the two bone segments so a band piece touching neither segment
still gets weights. Linear blend skinning with those weights is the bend.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from anatomy.job import Job
from anatomy.mesh import load_mesh

SURFACE = "surface.glb"
SEGMENTS = "segments.u8"

ELSEWHERE, PROXIMAL, DISTAL, BAND = 0, 1, 2, 3
# How strongly the band's harmonic field is pulled toward the inverse-distance ratio (against a vertex degree of about 6).
PULL = 1e-3


def unit(v: Any) -> np.ndarray:
    a = np.asarray(v, np.float64)
    length = float(np.linalg.norm(a))
    if a.shape != (3,) or not np.isfinite(length) or length < 1e-12:
        raise ValueError(f"{v!r} is not a direction.")
    return a / length


def point(params: dict[str, Any], name: str) -> np.ndarray:
    value = params.get(name)
    a = np.asarray(value, np.float64) if value is not None else None
    if a is None or a.shape != (3,) or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be a point [x, y, z].")
    return a


def points(params: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """joint, proximal and distal from the params; the two bones must have length."""
    joint, proximal, distal = point(params, "joint"), point(params, "proximal"), point(params, "distal")
    if np.linalg.norm(joint - proximal) < 1e-9 or np.linalg.norm(distal - joint) < 1e-9:
        raise ValueError("The proximal and distal points must lie away from the joint.")
    return joint, proximal, distal


def load(job: Job) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The surface's vertices and faces and its per-vertex segment labels."""
    vertices, faces = load_mesh(job.input(SURFACE))
    labels = np.fromfile(job.input(SEGMENTS), dtype=np.uint8)
    if len(labels) != len(vertices):
        raise ValueError(f"{SEGMENTS} has {len(labels)} labels for {len(vertices)} vertices.")
    if labels.max(initial=0) > BAND:
        raise ValueError(f"{SEGMENTS} has a label above {BAND}.")
    if not np.any(labels == DISTAL) and not np.any(labels == BAND):
        raise ValueError(f"{SEGMENTS} marks no distal segment.")
    return vertices, faces, labels


def joint_normal(joint: np.ndarray, proximal: np.ndarray, distal: np.ndarray) -> np.ndarray:
    """The joint plane's normal, pointing to the distal side: the bisector of the two bone directions."""
    u, d = unit(joint - proximal), unit(distal - joint)
    n = u + d
    return unit(n) if np.linalg.norm(n) > 1e-6 else d


def edges(faces: np.ndarray) -> np.ndarray:
    """Each undirected edge once, (k, 2) sorted per row."""
    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    return np.unique(e, axis=0)


def segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance of each point (n, 3) to the segment a–b."""
    ab = b - a
    t = np.clip((p - a) @ ab / max(float(ab @ ab), 1e-24), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)


def smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def weights(vertices: np.ndarray, faces: np.ndarray, labels: np.ndarray, joint: np.ndarray, proximal: np.ndarray,
            distal: np.ndarray) -> np.ndarray:
    """The distal bone's weight per vertex (the proximal bone has 1 − w)."""
    from scipy.sparse import coo_matrix, identity
    from scipy.sparse.linalg import spsolve

    w = (labels == DISTAL).astype(np.float64)
    band = np.flatnonzero(labels == BAND)
    if len(band) == 0:
        return w
    dp = segment_distance(vertices[band], proximal, joint)
    dd = segment_distance(vertices[band], joint, distal)
    ratio = smoothstep(dp / np.maximum(dp + dd, 1e-12))
    n = len(vertices)
    e = edges(faces)
    rows = np.concatenate([e[:, 0], e[:, 1]])
    cols = np.concatenate([e[:, 1], e[:, 0]])
    adjacency = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)).tocsr()
    adjacency.data[:] = 1.0  # a duplicated edge counts once
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    inside = np.zeros(n, bool)
    inside[band] = True
    a_bb = adjacency[band][:, band]
    a_bk = adjacency[band][:, ~inside]
    system = (coo_matrix((degree[band], (np.arange(len(band)), np.arange(len(band)))), shape=(len(band), len(band))) - a_bb
              + PULL * identity(len(band))).tocsc()
    rhs = a_bk @ w[~inside] + PULL * ratio
    w[band] = np.clip(np.atleast_1d(spsolve(system, rhs)), 0.0, 1.0)
    if not np.any(w >= 0.5):
        w[band] = ratio
        if not np.any(w >= 0.5):
            normal = joint_normal(joint, proximal, distal)
            ahead = ((vertices[band] - joint) @ normal) >= 0.0
            if np.any(ahead):
                w[band[ahead]] = np.maximum(w[band[ahead]], 0.5)
            else:
                w[band[int(np.argmin(dd))]] = 1.0
    return w


def rotation(axis: Any, degrees: float) -> np.ndarray:
    """The 3×3 right-handed rotation about `axis` by `degrees` (Rodrigues)."""
    k = unit(axis)
    t = np.radians(degrees)
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(t) * kx + (1 - np.cos(t)) * (kx @ kx)


def skin(vertices: np.ndarray, w: np.ndarray, joint: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Linear blend skinning: the distal bone rotated by `r` about the joint, the proximal bone still."""
    moved = (vertices - joint) @ r.T + joint
    return vertices + w[:, None] * (moved - vertices)


def circle_axes(direction: Any, count: int = 24, reference: Any = None) -> np.ndarray:
    """`count` unit axes evenly round the circle perpendicular to `direction`, the first along `reference` (projected) when
    one is given."""
    d = unit(direction)
    if reference is not None:
        e1 = np.asarray(reference, np.float64) - (np.asarray(reference, np.float64) @ d) * d
    else:
        e1 = np.cross(d, [1.0, 0.0, 0.0] if abs(d[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 = unit(e1)
    e2 = np.cross(d, e1)
    t = np.radians(np.arange(count) * 360.0 / count)
    return np.cos(t)[:, None] * e1 + np.sin(t)[:, None] * e2
