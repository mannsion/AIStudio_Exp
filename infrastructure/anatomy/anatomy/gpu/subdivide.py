"""One midpoint subdivision of a triangle mesh that keeps everything the fit needs on the finer mesh.

Every triangle (a, b, c) becomes four through its edge midpoints ab, bc, ca: (a, ab, ca), (ab, b, bc),
(ca, bc, c), (ab, bc, ca). Midpoint (not Loop) subdivision keeps every new vertex a fixed linear blend of two
parents, so the finer mesh follows the coarse one exactly through any change of shape or pose: the
`parents`/`blend` map is applied to the coarse vertices each time they change (`Subdivision.apply`), and the
detail the coarse mesh lacks lives in the displacement the surface fit optimizes on the finer mesh.

UVs are split the same way in UV space. A geometric edge on a UV seam has two UV edges, so its midpoint vertex gets
one UV entry per side; `corner_uv` indexes the new UV table per triangle corner (a glTF-style corner UV table).
Skin weights are carried as (vertex, joint, weight) triplets: a midpoint's weights are the mean of its two
parents', so they still sum to one. Pure numpy; `apply` also takes torch tensors.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Subdivision:
    faces: np.ndarray       # (F', 3) int64
    corner_uv: np.ndarray   # (F', 3) int64 into uv
    uv: np.ndarray          # (U', 2) float32
    parents: np.ndarray     # (V', 2) int64 coarse vertex indices
    blend: np.ndarray       # (V', 2) float32 weights of the two parents (1, 0 for a kept vertex)
    coarse_vertices: int

    @property
    def vertices(self) -> int:
        return int(self.parents.shape[0])

    def apply(self, values):
        """Coarse per-vertex values (..., V, C) → fine (..., V', C); numpy array or torch tensor."""
        p0, p1 = self.parents[:, 0], self.parents[:, 1]
        w0, w1 = self.blend[:, 0:1], self.blend[:, 1:2]
        if not isinstance(values, np.ndarray):
            import torch
            p0 = torch.as_tensor(p0, device=values.device)
            p1 = torch.as_tensor(p1, device=values.device)
            w0 = torch.as_tensor(w0, device=values.device, dtype=values.dtype)
            w1 = torch.as_tensor(w1, device=values.device, dtype=values.dtype)
            return values.index_select(-2, p0) * w0 + values.index_select(-2, p1) * w1
        return values[..., p0, :] * w0 + values[..., p1, :] * w1


def _edge_table(a: np.ndarray, b: np.ndarray):
    """Unique undirected edges of the pairs (a[i], b[i]) and, per pair, its edge index."""
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    keys = lo.astype(np.int64) * (int(max(a.max(initial=0), b.max(initial=0))) + 1) + hi
    unique, inverse = np.unique(keys, return_inverse=True)
    first = np.zeros(unique.shape[0], dtype=np.int64)
    first[inverse[::-1]] = np.arange(keys.shape[0])[::-1]
    return lo[first], hi[first], inverse


def _split(faces: np.ndarray, count: int):
    """Midpoint split of one index table: new indices = count + edge index; returns children, edge ends."""
    a, b, c = faces[:, 0], faces[:, 1], faces[:, 2]
    pairs_a = np.concatenate([a, b, c])
    pairs_b = np.concatenate([b, c, a])
    lo, hi, inverse = _edge_table(pairs_a, pairs_b)
    n = faces.shape[0]
    ab, bc, ca = (count + inverse[:n], count + inverse[n:2 * n], count + inverse[2 * n:])
    children = np.stack([
        np.stack([a, ab, ca], 1),
        np.stack([ab, b, bc], 1),
        np.stack([ca, bc, c], 1),
        np.stack([ab, bc, ca], 1),
    ], 1).reshape(-1, 3)
    return children.astype(np.int64), lo, hi


def subdivide(faces, corner_uv, uv) -> Subdivision:
    """One midpoint subdivision of `faces` (F, 3) with its UV layout (`corner_uv` (F, 3) into `uv` (U, 2))."""
    faces = np.asarray(faces, dtype=np.int64)
    corner_uv = np.asarray(corner_uv, dtype=np.int64)
    uv = np.asarray(uv, dtype=np.float32)
    count = int(faces.max()) + 1
    new_faces, lo, hi = _split(faces, count)
    new_corner_uv, ulo, uhi = _split(corner_uv, uv.shape[0])
    keep = np.arange(count, dtype=np.int64)
    parents = np.concatenate([np.stack([keep, keep], 1), np.stack([lo, hi], 1)])
    blend = np.concatenate([
        np.tile(np.array([[1.0, 0.0]], np.float32), (count, 1)),
        np.full((lo.shape[0], 2), 0.5, np.float32),
    ])
    new_uv = np.concatenate([uv, 0.5 * (uv[ulo] + uv[uhi])]).astype(np.float32)
    return Subdivision(new_faces, new_corner_uv, new_uv, parents.astype(np.int64), blend, count)


def identity(faces, corner_uv, uv) -> Subdivision:
    """The mesh as it is, in the same shape as a subdivision (the fit's `subdivide` switch off)."""
    faces = np.asarray(faces, dtype=np.int64)
    count = int(faces.max()) + 1
    keep = np.arange(count, dtype=np.int64)
    return Subdivision(
        faces, np.asarray(corner_uv, dtype=np.int64), np.asarray(uv, dtype=np.float32),
        np.stack([keep, keep], 1), np.tile(np.array([[1.0, 0.0]], np.float32), (count, 1)), count,
    )


def carry_skin(sub: Subdivision, vertex: np.ndarray, joint: np.ndarray, weight: np.ndarray):
    """Skin triplets of the coarse mesh → triplets of the fine one (a midpoint takes the mean of its parents),
    merged so each (vertex, joint) pair appears once. Returns (vertex, joint, weight)."""
    vertex = np.asarray(vertex, dtype=np.int64)
    joint = np.asarray(joint, dtype=np.int64)
    weight = np.asarray(weight, dtype=np.float64)
    order = np.argsort(vertex, kind="stable")
    vertex, joint, weight = vertex[order], joint[order], weight[order]
    starts = np.searchsorted(vertex, np.arange(sub.coarse_vertices + 1))
    out_v, out_j, out_w = [], [], []
    for side in (0, 1):
        parent = sub.parents[:, side]
        share = sub.blend[:, side].astype(np.float64)
        counts = starts[parent + 1] - starts[parent]
        fine = np.repeat(np.arange(sub.vertices), counts)
        offsets = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
        rows = np.repeat(starts[parent], counts) + offsets
        out_v.append(fine)
        out_j.append(joint[rows])
        out_w.append(weight[rows] * np.repeat(share, counts))
    v = np.concatenate(out_v)
    j = np.concatenate(out_j)
    w = np.concatenate(out_w)
    key = v * (int(j.max(initial=0)) + 1) + j
    unique, inverse = np.unique(key, return_inverse=True)
    merged = np.zeros(unique.shape[0])
    np.add.at(merged, inverse, w)
    keep = merged > 0
    stride = int(j.max(initial=0)) + 1
    return (unique // stride)[keep], (unique % stride)[keep], merged[keep].astype(np.float32)


def vertex_of_uv(faces: np.ndarray, corner_uv: np.ndarray, uv_count: int) -> np.ndarray:
    """The geometric vertex each UV entry belongs to (an entry used by no corner gets -1)."""
    out = np.full(uv_count, -1, dtype=np.int64)
    out[np.asarray(corner_uv).reshape(-1)] = np.asarray(faces).reshape(-1)
    return out
