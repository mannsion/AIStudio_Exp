"""Silhouettes of a mesh seen by a calibrated pinhole camera, compared with a mask.

Camera: intrinsics K (3×3), rotation R and translation t with x_cam = R·x + t (z forward); pixel centres are at integer
coordinates (x = column, y = row). `occluding_edges` are the edges between a front- and a back-facing face.
"""
import numpy as np
import torch
from scipy import ndimage


def project(points, K, R, t):
    """Pixel coordinates (n, 2) and depths (n,) of world points."""
    p = np.asarray(points, np.float64) @ np.asarray(R, np.float64).T + np.asarray(t, np.float64)
    uvw = p @ np.asarray(K, np.float64).T
    return uvw[:, :2] / uvw[:, 2:3], p[:, 2]


def occluding_edges(V, F, eye):
    """Vertex-index pairs (m, 2) of edges shared by one front-facing and one back-facing face seen from `eye`."""
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    front = np.einsum("ij,ij->i", fn, np.asarray(eye, np.float64) - V[F[:, 0]]) > 0
    he = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    face = np.tile(np.arange(len(F)), 3)
    key = np.sort(he, axis=1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    key, face = key[order], face[order]
    same = np.all(key[1:] == key[:-1], axis=1)
    i = np.nonzero(same)[0]
    sel = front[face[i]] != front[face[i + 1]]
    return key[i[sel]]


def contour_polygon(V, F, eye, K, R, t):
    """The projected occluding contour chained into closed loops: a list of (k, 2) pixel polygons, longest first."""
    edges = occluding_edges(V, F, eye)
    uv, _ = project(V, K, R, t)
    adj = {}
    for a, b in edges:
        adj.setdefault(int(a), []).append(int(b))
        adj.setdefault(int(b), []).append(int(a))
    seen, loops = set(), []
    for start in list(adj):
        if start in seen:
            continue
        loop, cur, prev = [start], start, None
        seen.add(start)
        while True:
            nxt = [x for x in adj[cur] if x != prev and x not in seen]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            seen.add(cur)
            loop.append(cur)
        if len(loop) >= 3:
            loops.append(uv[loop])
    loops.sort(key=len, reverse=True)
    return loops


def rasterise(polygon, shape):
    """Even-odd fill of a polygon (k, 2) or a list of polygons into a bool mask of `shape` (rows, cols)."""
    polys = polygon if isinstance(polygon, (list, tuple)) else [polygon]
    h, w = shape
    cross = np.zeros((h, w + 1), np.int32)
    for poly in polys:
        p = np.asarray(poly, np.float64)
        q = np.roll(p, -1, axis=0)
        for (x1, y1), (x2, y2) in zip(p, q):
            if y1 == y2:
                continue
            r0, r1 = int(np.ceil(min(y1, y2))), int(np.ceil(max(y1, y2)))
            rows = np.arange(max(r0, 0), min(r1, h))
            if len(rows) == 0:
                continue
            xc = x1 + (rows - y1) * (x2 - x1) / (y2 - y1)
            cols = np.clip(np.ceil(xc), 0, w).astype(np.int64)
            np.add.at(cross, (rows, cols), 1)
    return (np.cumsum(cross, axis=1)[:, :w] % 2) == 1


def symmetric_difference(mask, polygon):
    """Area in pixels of the symmetric difference between a bool mask and a polygon (or polygons) rasterised to its size."""
    mask = np.asarray(mask, bool)
    return int(np.count_nonzero(mask ^ rasterise(polygon, mask.shape)))


def boundary_distance(mask):
    """Distance in pixels to the mask's boundary (float64 image)."""
    mask = np.asarray(mask, bool)
    boundary = mask & ~ndimage.binary_erosion(mask, border_value=0)
    return ndimage.distance_transform_edt(~boundary)


def edge_chamfer(points2d, mask):
    """Mean distance (pixels) of projected contour points to the mask boundary; torch, differentiable in the points.

    The distance image is sampled bilinearly (points outside the image are clamped to its border).
    """
    pts = torch.as_tensor(points2d, dtype=torch.float64) if not torch.is_tensor(points2d) else points2d
    dist = torch.as_tensor(boundary_distance(mask), dtype=pts.dtype, device=pts.device)
    h, w = dist.shape
    x = pts[:, 0].clamp(0, w - 1)
    y = pts[:, 1].clamp(0, h - 1)
    x0 = x.detach().floor().long().clamp(max=max(w - 2, 0))
    y0 = y.detach().floor().long().clamp(max=max(h - 2, 0))
    x1, y1 = (x0 + 1).clamp(max=w - 1), (y0 + 1).clamp(max=h - 1)
    fx, fy = x - x0, y - y0
    v = (dist[y0, x0] * (1 - fx) * (1 - fy) + dist[y0, x1] * fx * (1 - fy)
         + dist[y1, x0] * (1 - fx) * fy + dist[y1, x1] * fx * fy)
    return v.mean()
