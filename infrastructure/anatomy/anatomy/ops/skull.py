"""The skull under the face and the jaw's hinge (3d-implementation.md §S11).

The surface is welded by position (UV seams do not open it). The face region is the welded vertices within 1.25 times the
landmarks' reach of their centroid, in pieces that hold a landmark. The soft-tissue depth at each depth landmark's nearest
vertex is a constraint; between them it is harmonic (a cotangent Laplacian, weights clamped at zero so the maximum principle
holds), and the skull is the skin moved inward along its area-weighted normals by that depth.

The jaw's skin weight is harmonic too: 1 at the moving anchors (chin, lower lip, jaw angles), 0 at the still ones (eyes,
ears, nose, brows, upper lip). Two proposers name the jaw's hinge, both about the ear line's direction:
- the condyle pair: each ear point moved forward, down and in toward the midline by the given offsets;
- the rigid-jaw test: over a grid of pivots in the sagittal plane, the jaw is turned so the chin drops `dropM`, and the
  pivot whose transition band (0.15 < weight < 0.85) moves least, weighted by its jaw weight, wins.
Their disagreement is the condyle pivot's distance from the rigid axis.

Params: `mesh` (input, default the first), `landmarks` {name: [x, y, z]}, `depths` {name: metres} (each a landmark),
`ears` {l, r}, `condyle` {forwardM, downM, medialM}, `jaw` {chin, moving[], still[], dropM}, `search` {y: [lo, hi],
z: [lo, hi], stepM}. Writes `skull.f32` (n, 3) and `jaw.f32` (n, 4: the skin point and its jaw weight), row i the same
face vertex. Result: { skull, jawWeight, vertices, condyles {l, r}, rigidAxis {pivot, axis}, condyleAxis {pivot, axis},
disagreementM, landmarkDepths }.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from anatomy.job import Job
from anatomy.mesh import load_mesh

OP = "skull"

SKULL = "skull.f32"
JAW = "jaw.f32"
REGION_REACH = 1.25
BAND = (0.15, 0.85)
MAX_DEPTH_M = 0.05
MAX_GRID = 40000


def _vec(value: Any, name: str) -> np.ndarray:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{name} must be three numbers.")
    out = np.asarray(value, np.float64)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must be finite.")
    return out


def _number(value: Any, name: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be a number between {low} and {high}.")
    return float(value)


def weld(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One vertex per distinct position; faces re-indexed, those collapsed by the weld dropped."""
    _, first, inverse = np.unique(np.ascontiguousarray(vertices), axis=0, return_index=True, return_inverse=True)
    f = inverse.reshape(-1)[faces]
    keep = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
    return vertices[first], f[keep]


def vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted unit normals per vertex."""
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    n = np.cross(b - a, c - a)
    out = np.zeros_like(vertices)
    for k in range(3):
        np.add.at(out, faces[:, k], n)
    length = np.linalg.norm(out, axis=1, keepdims=True)
    return np.where(length > 1e-20, out / np.maximum(length, 1e-20), 0.0)


def cotangent_laplacian(vertices: np.ndarray, faces: np.ndarray):
    """L = D - W with W_ij = (cot a + cot b) / 2, each cotangent clamped at 0 (positive semidefinite, an M-matrix)."""
    from scipy.sparse import coo_matrix, diags

    n = len(vertices)
    rows, cols, vals = [], [], []
    for k in range(3):
        o, i, j = faces[:, k], faces[:, (k + 1) % 3], faces[:, (k + 2) % 3]
        u, w = vertices[i] - vertices[o], vertices[j] - vertices[o]
        cot = np.einsum("ij,ij->i", u, w) / np.maximum(np.linalg.norm(np.cross(u, w), axis=1), 1e-20)
        half = np.maximum(cot, 0.0) / 2
        rows += [i, j]
        cols += [j, i]
        vals += [half, half]
    W = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
    return diags(np.asarray(W.sum(axis=1)).ravel()) - W


def harmonic(L, fixed: dict[int, float], n: int) -> np.ndarray:
    """x minimising x^T L x with x[i] = fixed[i]: L_ff x_f = -L_fc x_c. Free vertices form pieces that each touch a constraint."""
    from scipy.sparse.linalg import spsolve

    x = np.zeros(n)
    known = np.array(sorted(fixed), np.int64)
    x[known] = [fixed[i] for i in known]
    free = np.setdiff1d(np.arange(n), known)
    if len(free):
        L = L.tocsr()
        rhs = -(L[free][:, known] @ x[known])
        x[free] = np.atleast_1d(spsolve(L[free][:, free].tocsc(), rhs))
    return x


def face_region(vertices: np.ndarray, faces: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The region's vertex indices (sorted) and its faces re-indexed into them: vertices near the landmarks, in the pieces
    that hold the landmarks' nearest vertices."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    centre = points.mean(axis=0)
    reach = REGION_REACH * float(np.max(np.linalg.norm(points - centre, axis=1)))
    inside = np.linalg.norm(vertices - centre, axis=1) <= reach
    kept = faces[inside[faces].all(axis=1)]
    index = np.flatnonzero(inside)
    local = np.full(len(vertices), -1, np.int64)
    local[index] = np.arange(len(index))
    f = local[kept]
    m = len(index)
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(m, m))
    _, labels = connected_components(graph, directed=False)
    nearest = np.array([int(np.argmin(np.linalg.norm(vertices[index] - p, axis=1))) for p in points])
    keep = np.isin(labels, np.unique(labels[nearest]))
    region = index[keep]
    local = np.full(len(vertices), -1, np.int64)
    local[region] = np.arange(len(region))
    rf = local[kept]
    return region, rf[(rf >= 0).all(axis=1)]


def condyles(ear_l: np.ndarray, ear_r: np.ndarray, forward: float, down: float, medial: float) -> tuple[np.ndarray, np.ndarray]:
    """Each condyle: its ear point moved forward (+Z), down (-Y) and toward the other ear."""
    across = ear_r - ear_l
    inward = across / max(float(np.linalg.norm(across)), 1e-12)
    step = np.array([0.0, -down, forward])
    return ear_l + step + inward * medial, ear_r + step - inward * medial


def lateral(ear_l: np.ndarray, ear_r: np.ndarray) -> np.ndarray:
    """The ear line as a unit axis pointing to the subject's left (+X): turning about it by a positive angle drops the chin."""
    axis = ear_l - ear_r
    axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
    return axis if axis[0] >= 0 else -axis


def line_distance(points: np.ndarray, pivot: np.ndarray, axis: np.ndarray) -> np.ndarray:
    q = np.atleast_2d(points) - pivot
    return np.sqrt(np.maximum(np.einsum("ij,ij->i", q, q) - (q @ axis) ** 2, 0.0))


def rigid_pivot(skin: np.ndarray, weight: np.ndarray, chin: np.ndarray, axis: np.ndarray, x: float,
                ys: np.ndarray, zs: np.ndarray, drop: float) -> tuple[np.ndarray, float]:
    """The grid pivot whose band moves least when the jaw turns about `axis` far enough to drop the chin `drop`. A band vertex
    moves weight * angle * its distance from the axis, the angle drop / the chin's distance; the cost is the mean of their squares."""
    band = (weight > BAND[0]) & (weight < BAND[1])
    if not band.any():
        raise ValueError("The jaw weight has no transition band: the moving and still anchors may coincide.")
    points, w = skin[band], weight[band]
    best, best_cost = None, math.inf
    for y in ys:
        for z in zs:
            pivot = np.array([x, y, z])
            reach = float(line_distance(chin, pivot, axis)[0])
            if reach < 1e-6:
                continue
            angle = drop / reach
            cost = float(np.mean((w * angle * line_distance(points, pivot, axis)) ** 2))
            if cost < best_cost:
                best, best_cost = pivot, cost
    if best is None:
        raise ValueError("The pivot search found no pivot apart from the chin.")
    return best, best_cost


def _grid(span: Any, step: float, name: str) -> np.ndarray:
    if not isinstance(span, (list, tuple)) or len(span) != 2:
        raise ValueError(f"search.{name} must be [low, high].")
    low, high = sorted(_number(v, f"search.{name}", -100, 100) for v in span)
    return np.arange(low, high + step / 2, step)


def run(job: Job) -> dict:
    params = job.params or {}
    name = params.get("mesh") or (job.inputs[0] if job.inputs else None)
    if not name:
        raise ValueError("The skull needs a surface mesh input.")
    raw = params.get("landmarks")
    if not isinstance(raw, dict) or not raw:
        raise ValueError("landmarks must name points.")
    landmarks = {str(k): _vec(v, f"landmarks.{k}") for k, v in raw.items()}
    depths_raw = params.get("depths")
    if not isinstance(depths_raw, dict) or not depths_raw:
        raise ValueError("depths must give a depth for at least one landmark.")
    depths = {}
    for k, v in depths_raw.items():
        if k not in landmarks:
            raise ValueError(f"depths names {k!r}, which is not a landmark.")
        depths[k] = _number(v, f"depths.{k}", 0.0, MAX_DEPTH_M)
    ears = params.get("ears")
    if not isinstance(ears, dict):
        raise ValueError("ears must give l and r.")
    ear_l, ear_r = _vec(ears.get("l"), "ears.l"), _vec(ears.get("r"), "ears.r")
    offsets = params.get("condyle") or {}
    forward = _number(offsets.get("forwardM", 0.012), "condyle.forwardM", 0, 0.05)
    down = _number(offsets.get("downM", 0.004), "condyle.downM", -0.05, 0.05)
    medial = _number(offsets.get("medialM", 0.015), "condyle.medialM", 0, 0.05)
    jaw = params.get("jaw")
    if not isinstance(jaw, dict) or jaw.get("chin") not in landmarks:
        raise ValueError("jaw.chin must name a landmark.")
    moving = [n for n in jaw.get("moving", []) if n in landmarks]
    still = [n for n in jaw.get("still", []) if n in landmarks]
    if jaw["chin"] not in moving:
        moving.append(jaw["chin"])
    if not still:
        raise ValueError("jaw.still must name at least one landmark.")
    drop = _number(jaw.get("dropM", 0.02), "jaw.dropM", 0.001, 0.1)
    search = params.get("search")
    if not isinstance(search, dict):
        raise ValueError("search must give the pivot grid.")
    step = _number(search.get("stepM"), "search.stepM", 0.0005, 0.05)
    ys, zs = _grid(search.get("y"), step, "y"), _grid(search.get("z"), step, "z")
    if len(ys) * len(zs) > MAX_GRID:
        raise ValueError(f"The pivot grid has {len(ys) * len(zs)} points, more than {MAX_GRID}.")

    job.progress("reading", 0, 4)
    vertices, faces = weld(*load_mesh(job.input(name)))
    names = list(landmarks)
    points = np.array([landmarks[n] for n in names])
    region, rf = face_region(vertices, faces, points)
    skin = vertices[region]
    n = len(region)
    nearest = {k: int(np.argmin(np.linalg.norm(skin - landmarks[k], axis=1))) for k in names}

    job.progress("tissue", 1, 4)
    L = cotangent_laplacian(skin, rf)
    fixed: dict[int, list[float]] = {}
    for k, d in depths.items():
        fixed.setdefault(nearest[k], []).append(d)
    depth = harmonic(L, {i: float(np.mean(v)) for i, v in fixed.items()}, n)
    normals = vertex_normals(skin, rf)
    skull = skin - normals * depth[:, None]

    job.progress("jaw", 2, 4)
    anchors: dict[int, list[float]] = {}
    for k in moving:
        anchors.setdefault(nearest[k], []).append(1.0)
    for k in still:
        anchors.setdefault(nearest[k], []).append(0.0)
    weight = np.clip(harmonic(L, {i: float(np.mean(v)) for i, v in anchors.items()}, n), 0.0, 1.0)

    job.progress("hinge", 3, 4)
    axis = lateral(ear_l, ear_r)
    c_l, c_r = condyles(ear_l, ear_r, forward, down, medial)
    condyle_pivot = (c_l + c_r) / 2
    chin = skin[nearest[jaw["chin"]]]
    rigid, cost = rigid_pivot(skin, weight, chin, axis, float(condyle_pivot[0]), ys, zs, drop)
    disagreement = float(line_distance(condyle_pivot, rigid, axis)[0])

    job.output(SKULL).write_bytes(np.ascontiguousarray(skull, "<f4").tobytes())
    job.output(JAW).write_bytes(np.ascontiguousarray(np.column_stack([skin, weight]), "<f4").tobytes())
    job.progress("done", 4, 4)
    return {
        "skull": {"file": SKULL, "dtype": "f32", "shape": [n, 3]},
        "jawWeight": {"file": JAW, "dtype": "f32", "shape": [n, 4]},
        "vertices": n,
        "condyles": {"l": c_l.tolist(), "r": c_r.tolist()},
        "rigidAxis": {"pivot": rigid.tolist(), "axis": axis.tolist(), "cost": cost},
        "condyleAxis": {"pivot": condyle_pivot.tolist(), "axis": axis.tolist()},
        "disagreementM": disagreement,
        "landmarkDepths": {k: float(depth[nearest[k]]) for k in depths},
    }
