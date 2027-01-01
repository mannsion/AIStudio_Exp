"""Silhouettes on a camera's pixel grid and the measures between two of them (docs/design.md §7.2, spec/molding.md §5).

`rasterize(uv, faces, width, height)` fills every triangle of a mesh projected to pixel coordinates (`rig.project`) exactly: a
pixel is set when its centre (i + ½, j + ½) lies inside a projected triangle (edge functions, the same convention as the rig), so
the mask of a closed mesh is its orthographic silhouette. Triangles are batched by the size of their pixel box. `runs` /
`intervals` read a row's filled stretches, `iou`, `contour_distance` and `keypoint_distance_pct` are the per-view measures the
mold's thresholds judge (IoU, mean symmetric contour distance in pixels, keypoint distance in % of the image height).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy import ndimage

EPS = 1e-9
BUCKETS = (4, 8, 16, 32, 64)
CELLS = 1_500_000  # pixel tests per batch
MIN_RUN = 3  # px: a narrower stretch of a row is noise, not a body part


def _fill(mask: np.ndarray, a, b, c, sign, i0, j0, i1, j1, K: int) -> None:
    g = np.arange(K)
    ii = i0[:, None, None] + g[None, None, :]
    jj = j0[:, None, None] + g[None, :, None]
    px, py = ii + 0.5, jj + 0.5

    def edge(p, q):
        return sign[:, None, None] * ((q[:, 0] - p[:, 0])[:, None, None] * (py - p[:, 1][:, None, None])
                                      - (q[:, 1] - p[:, 1])[:, None, None] * (px - p[:, 0][:, None, None]))

    inside = (edge(a, b) >= -EPS) & (edge(b, c) >= -EPS) & (edge(c, a) >= -EPS) & (ii <= i1[:, None, None]) & (jj <= j1[:, None, None])
    jj_full, ii_full = np.broadcast_arrays(jj, ii)
    mask[jj_full[inside], ii_full[inside]] = True


def rasterize(uv, faces, width: int, height: int) -> np.ndarray:
    """(height, width) bool mask of the triangles `faces` (m, 3) over pixel coordinates `uv` (n, 2)."""
    uv = np.asarray(uv, np.float64)
    faces = np.asarray(faces, np.int64).reshape(-1, 3)
    mask = np.zeros((height, width), bool)
    if len(faces) == 0:
        return mask
    a, b, c = uv[faces[:, 0]], uv[faces[:, 1]], uv[faces[:, 2]]
    xs = np.stack([a[:, 0], b[:, 0], c[:, 0]], 1)
    ys = np.stack([a[:, 1], b[:, 1], c[:, 1]], 1)
    i0 = np.maximum(np.ceil(xs.min(1) - 0.5).astype(np.int64), 0)
    i1 = np.minimum(np.floor(xs.max(1) - 0.5).astype(np.int64), width - 1)
    j0 = np.maximum(np.ceil(ys.min(1) - 0.5).astype(np.int64), 0)
    j1 = np.minimum(np.floor(ys.max(1) - 0.5).astype(np.int64), height - 1)
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    keep = (i1 >= i0) & (j1 >= j0) & (np.abs(area) > 1e-12)
    a, b, c, i0, i1, j0, j1 = a[keep], b[keep], c[keep], i0[keep], i1[keep], j0[keep], j1[keep]
    sign = np.sign(area[keep])
    size = np.maximum(i1 - i0, j1 - j0) + 1
    lower = 0
    for K in BUCKETS:
        idx = np.flatnonzero((size > lower) & (size <= K))
        lower = K
        step = max(1, CELLS // (K * K))
        for s in range(0, len(idx), step):
            t = idx[s:s + step]
            _fill(mask, a[t], b[t], c[t], sign[t], i0[t], j0[t], i1[t], j1[t], K)
    for t in np.flatnonzero(size > lower):
        sl = slice(t, t + 1)
        _fill(mask, a[sl], b[sl], c[sl], sign[sl], i0[sl], j0[sl], i1[sl], j1[sl], int(size[t]))
    return mask


def runs(row: np.ndarray, min_run: int = MIN_RUN) -> list[tuple[int, int]]:
    """The filled stretches of a row as [start, end) pixel columns, those narrower than `min_run` dropped."""
    d = np.diff(np.concatenate(([0], np.asarray(row, bool).astype(np.int8), [0])))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return [(int(s), int(e)) for s, e in zip(starts, ends) if e - s >= min_run]


def contour(mask: np.ndarray) -> np.ndarray:
    """The one-pixel boundary of a mask (the image border counts as background)."""
    mask = np.asarray(mask, bool)
    return mask & ~ndimage.binary_erosion(mask, border_value=0)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    union = int(np.count_nonzero(a | b))
    return float(np.count_nonzero(a & b)) / union if union else 0.0


def contour_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Mean symmetric contour distance (px): the mean distance of each mask's contour pixels to the other's contour, averaged;
    infinite when either mask is empty."""
    ca, cb = contour(a), contour(b)
    if not ca.any() or not cb.any():
        return float("inf")
    to_b = ndimage.distance_transform_edt(~cb)
    to_a = ndimage.distance_transform_edt(~ca)
    return 0.5 * (float(to_b[ca].mean()) + float(to_a[cb].mean()))


def keypoint_distance_pct(drawn: Sequence[Sequence[float]] | None, ours: Sequence[Sequence[float]] | None, indices, height: int,
                          min_score: float = 0.3) -> float | None:
    """Mean distance between the drawing's keypoints and ours at `indices` (those with a score ≥ min_score in both), in % of the
    image height; None when nothing is shared."""
    if not drawn or not ours:
        return None
    d = []
    for k in indices:
        if k < len(drawn) and k < len(ours) and drawn[k][2] >= min_score and ours[k][2] >= min_score:
            d.append(float(np.hypot(drawn[k][0] - ours[k][0], drawn[k][1] - ours[k][1])))
    return 100.0 * float(np.mean(d)) / float(height) if d else None
