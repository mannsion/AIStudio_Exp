"""Plane sections of a closed triangle mesh: the loops a plane cuts, each with its area, centroid, perimeter and extent.

Every triangle that straddles the plane gives one segment, oriented by the triangle's normal (cross(face normal, plane normal)),
so on an outward-wound closed surface each loop runs counter-clockwise in the plane's (u, w) coordinates and its signed area is
positive (a hole inside a loop counts negative). Loops are the connected pieces of the segments (they share crossing edges).
Plane coordinates: `u` is world x (or z when the normal is along x) made perpendicular to the normal, `w = u x normal`; for a
horizontal plane (normal +y) that is (x, z).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Loop:
    area: float
    perimeter: float
    centroid: np.ndarray  # (3,) world
    lo: np.ndarray  # (2,) min (u, w)
    hi: np.ndarray  # (2,) max (u, w)
    segments: np.ndarray  # (k, 2, 2) the loop's segments in (u, w)

    @property
    def width(self) -> float:
        """The largest extent across the loop (the diameter of its bounding box's longer side)."""
        return float(np.max(self.hi - self.lo))

    def contains(self, p: np.ndarray) -> bool:
        """Whether the plane point p (u, w) is inside the loop (crossing count)."""
        a, b = self.segments[:, 0], self.segments[:, 1]
        straddle = (a[:, 1] > p[1]) != (b[:, 1] > p[1])
        with np.errstate(divide="ignore", invalid="ignore"):
            at = a[:, 0] + (p[1] - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
        return int(np.count_nonzero(straddle & (at > p[0]))) % 2 == 1


def basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = np.asarray(normal, np.float64)
    n = n / np.linalg.norm(n)
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    u = ref - (ref @ n) * n
    u /= np.linalg.norm(u)
    w = np.cross(u, n)
    return n, u, w


class Slicer:
    """Cuts one mesh by many planes; horizontal cuts use a height index of the faces."""

    def __init__(self, V: np.ndarray, F: np.ndarray):
        self.V = np.asarray(V, np.float64)
        self.F = np.asarray(F, np.int64)
        tri = self.V[self.F]
        fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        self.fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-30)
        self.ymin = tri[:, :, 1].min(axis=1)
        self.ymax = tri[:, :, 1].max(axis=1)
        self.order = np.argsort(self.ymin)
        self.sorted_ymin = self.ymin[self.order]

    def horizontal(self, y: float) -> list[Loop]:
        upto = np.searchsorted(self.sorted_ymin, y, side="right")
        cand = self.order[:upto]
        cand = cand[self.ymax[cand] > y]
        return self.cut(np.array([0.0, y, 0.0]), np.array([0.0, 1.0, 0.0]), cand)

    def cut(self, origin: np.ndarray, normal: np.ndarray, candidates: np.ndarray | None = None) -> list[Loop]:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        n, u, w = basis(normal)
        origin = np.asarray(origin, np.float64)
        F = self.F if candidates is None else self.F[candidates]
        fn = self.fn if candidates is None else self.fn[candidates]
        if not len(F):
            return []
        d_all = (self.V[F] - origin) @ n  # (m, 3)
        d_all = np.where(np.abs(d_all) < 1e-12, 1e-12, d_all)
        above = d_all > 0
        cut = above.any(axis=1) & ~above.all(axis=1)
        if not cut.any():
            return []
        F, fn, d, above = F[cut], fn[cut], d_all[cut], above[cut]
        edges = np.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=1)
        de = np.stack([d[:, [0, 1]], d[:, [1, 2]], d[:, [2, 0]]], axis=1)
        crossing = above[:, [0, 1, 2]] != above[:, [1, 2, 0]]
        pick = np.argsort(~crossing, axis=1, kind="stable")[:, :2]
        rows = np.arange(len(F))[:, None]
        e = edges[rows, pick]  # (k, 2, 2)
        dd = de[rows, pick]
        t = dd[..., 0] / (dd[..., 0] - dd[..., 1])
        pa, pb = self.V[e[..., 0]], self.V[e[..., 1]]
        p = pa + t[..., None] * (pb - pa)  # (k, 2, 3)
        direction = np.cross(fn, n)
        swap = np.einsum("ij,ij->i", p[:, 1] - p[:, 0], direction) < 0
        p[swap] = p[swap][:, ::-1]
        e[swap] = e[swap][:, ::-1]
        key = np.minimum(e[..., 0], e[..., 1]) * len(self.V) + np.maximum(e[..., 0], e[..., 1])
        unique, inverse = np.unique(key, return_inverse=True)
        inverse = inverse.reshape(key.shape)
        graph = coo_matrix((np.ones(len(p)), (inverse[:, 0], inverse[:, 1])), shape=(len(unique), len(unique)))
        _, label = connected_components(graph, directed=False)
        seg_label = label[inverse[:, 0]]
        rel = p - origin
        uv = np.stack([rel @ u, rel @ w], axis=-1)  # (k, 2, 2)
        loops = []
        for k in np.unique(seg_label):
            s = uv[seg_label == k]
            a, b = s[:, 0], s[:, 1]
            cross = a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1]
            area = 0.5 * float(cross.sum())
            if abs(area) > 1e-14:
                cu = float(((a[:, 0] + b[:, 0]) * cross).sum()) / (6.0 * area)
                cw = float(((a[:, 1] + b[:, 1]) * cross).sum()) / (6.0 * area)
            else:
                cu, cw = (float(x) for x in s.reshape(-1, 2).mean(axis=0))
            pts = s.reshape(-1, 2)
            loops.append(Loop(area=area, perimeter=float(np.linalg.norm(b - a, axis=1).sum()),
                              centroid=origin + cu * u + cw * w, lo=pts.min(axis=0), hi=pts.max(axis=0), segments=s))
        return loops

    def plane_point(self, origin: np.ndarray, normal: np.ndarray, p: np.ndarray) -> np.ndarray:
        n, u, w = basis(normal)
        rel = np.asarray(p, np.float64) - np.asarray(origin, np.float64)
        return np.array([rel @ u, rel @ w])
