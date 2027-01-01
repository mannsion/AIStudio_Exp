"""The surface's geometry (3d-implementation.md §11 S6): a quad remesh that keeps the joint rings and aperture loops as edge
loops, shrinkwrapped onto the cut body, unwrapped into two atlases (head and body) and decimated into LODs.

Remeshers, in order (`method: 'auto'`; a named one starts the ladder there, a failing or crashing rung falls to the next):QuadWild Bi-MDF (`quadwild`, then `quad_from_patches`; the feature lines go in as its
`.sharp` edges, the face budget through its `scaleFact`), Instant Meshes (pure quads, `-f` the face budget), and last an
isotropic pymeshlab remesh whose edge length follows the density field (each denser region remeshed again at its own length),
its triangles paired into quads (never across a ring) and every polygon split into quads at its edge midpoints and centre.
Only the isotropic path follows the density field; the result says which (`density`). Every output vertex is projected onto
the source surface. Each feature line is then traced as an edge loop of the quad mesh and slid onto the line; rings are
measured after that (`rings`).

Params: `mesh` (input, default `body.glb`), `featureLines` (closed polylines, Vec3[][]), `density` ({ point, radius, scale ≥ 1 }[],
the scale falling off linearly to 1 at `radius`), `targetFaces` (default `lods[0]`, else 60000), `method` ('quadwild' | 'instant'
| 'isotropic' | 'keep' | 'auto'; `keep` takes the input as the remesh, a quad mesh exported as triangles, its quads re-paired
from near-coplanar triangle pairs), `unwrapOnly` (true: the input's vertices and triangles kept exactly, only the atlases and
their measures redone, no LODs), `atlases` ({ name, triangles? }[]: the source triangles each atlas claims; the one without `triangles`
takes the rest), `lods` (strictly decreasing face counts, default [60000, 20000, 6000, 1500]; the first is the remesh itself).

Writes `surface.glb` (the quads triangulated; welded, no vertex is split for UVs), `quads.u32` (per triangle the other
triangle of its quad, 4294967295 when alone), `uv.f32` (per triangle corner u, v: (triangles, 3, 2)), `atlas.u8` (per triangle
its atlas index in `atlases`) and `lod<n>.glb` (lod0 is the remesh's triangles; the rest quadric decimations, in triangles).
"""

from __future__ import annotations

import math
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from anatomy.job import Cancelled, Job
from anatomy.mesh import load_mesh, save_glb
from anatomy.ops.raycast import make_scene
from anatomy.ops.repair import compact, pieces

OP = "remesh"

METHODS = ("quadwild", "instant", "isotropic")
DEFAULT_LODS = [60000, 20000, 6000, 1500]
NONE = 4294967295
TIMEOUT_S = 1800
# quad_from_patches prints its timing table (its `main` row last) once its meshes are written; 0.0.2 then crashes on exit
QUAD_FROM_PATCHES_DONE = re.compile(r"^main\s+\d", re.M)
ISOTROPIC_ITERATIONS = 8
UV_RESOLUTION = 2048
UV_PADDING = 4
RASTER = 1024
# A triangulated quad mesh's pairs (`keep`, `unwrapOnly`): two triangles folded at most this many degrees.
KEEP_FOLD = 10
# every flag of pymeshlab's isotropic remesh, passed each time: pymeshlab keeps a filter's last values as its defaults for the
# whole process, so a flag left out takes whatever an earlier call (another body, another op) set
ISOTROPIC_FLAGS = dict(adaptive=False, splitflag=True, collapseflag=True, swapflag=True, smoothflag=True, reprojectflag=True)


def binary(name: str) -> str | None:
    """The remesher CLI on PATH, or None (tests replace this to force the fallback)."""
    return shutil.which(name)


# ---- polygon meshes: (n, 4) int64, a triangle's fourth corner is -1 ----


def pad(faces: np.ndarray) -> np.ndarray:
    return np.concatenate([np.asarray(faces, np.int64), np.full((len(faces), 1), -1, np.int64)], axis=1)


def poly_edges(polys: np.ndarray) -> np.ndarray:
    """The unique undirected edges (sorted pairs) of the polygons."""
    quad = polys[:, 3] >= 0
    tri, q = polys[~quad], polys[quad]
    e = np.concatenate([polys[:, [0, 1]], polys[:, [1, 2]], tri[:, [2, 0]], q[:, [2, 3]], q[:, [3, 0]]])
    return np.unique(np.sort(e, axis=1), axis=0)


def triangulate(vertices: np.ndarray, polys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Triangles in polygon order (a quad by its shorter diagonal) and per triangle the other triangle of its quad (NONE alone)."""
    quad = polys[:, 3] >= 0
    count = np.where(quad, 2, 1)
    start = np.cumsum(count) - count
    faces = np.zeros((int(count.sum()), 3), np.int64)
    partner = np.full(len(faces), NONE, np.uint32)
    t = polys[~quad]
    faces[start[~quad]] = t[:, :3]
    q = polys[quad]
    if len(q):
        a, b, c, d = q.T
        ac = np.linalg.norm(vertices[a] - vertices[c], axis=1) <= np.linalg.norm(vertices[b] - vertices[d], axis=1)
        first = np.where(ac[:, None], np.stack([a, b, c], 1), np.stack([b, c, d], 1))
        second = np.where(ac[:, None], np.stack([a, c, d], 1), np.stack([b, d, a], 1))
        s = start[quad]
        faces[s], faces[s + 1] = first, second
        partner[s], partner[s + 1] = s + 1, s
    return faces, partner


def largest_poly_piece(vertices: np.ndarray, polys: np.ndarray, loops: list[Any] | None = None) -> Any:
    """Keeps only the largest edge-connected component of polygons and removes unreferenced vertices; with `loops` (vertex
    lists, or None), also answers them in the kept piece's numbering (None for a loop that lost a vertex)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    edges = poly_edges(polys)
    if not len(edges):
        return (vertices, polys) if loops is None else (vertices, polys, list(loops))
    n = len(vertices)
    graph = coo_matrix((np.ones(len(edges) * 2), (np.concatenate([edges[:, 0], edges[:, 1]]),
                                                  np.concatenate([edges[:, 1], edges[:, 0]]))), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    used = polys[polys >= 0]
    if not len(used):
        return (vertices, polys) if loops is None else (vertices, polys, list(loops))
    main = int(np.bincount(labels[used]).argmax())
    p = polys[labels[polys[:, 0]] == main]
    v_used = np.unique(p[p >= 0])
    remap = np.full(n, -1, np.int64)
    remap[v_used] = np.arange(len(v_used))
    kept = vertices[v_used], np.where(p >= 0, remap[np.maximum(p, 0)], -1)
    if loops is None:
        return kept
    moved = [None if loop is None or (remap[np.asarray(loop, np.int64)] < 0).any() else remap[np.asarray(loop, np.int64)].tolist()
             for loop in loops]
    return (*kept, moved)


def clean_polys(vertices: np.ndarray, polys: np.ndarray, eps: float) -> tuple[np.ndarray, np.ndarray]:
    """Welds coincident vertices, drops repeated corners (a quad that loses one becomes a triangle), degenerate polygons and
    unreferenced vertices."""
    key = np.round(vertices / eps).astype(np.int64)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    v = vertices[first]
    out = []
    for p in polys:
        corners = [int(inverse[x]) for x in p if x >= 0]
        kept = [c for i, c in enumerate(corners) if c != corners[i - 1]]
        if len(set(kept)) == len(kept) and len(kept) in (3, 4):
            out.append(kept + [-1] * (4 - len(kept)))
    if not out:
        raise ValueError("The remesh has no faces.")
    p = np.asarray(out, np.int64)
    used = np.unique(p[p >= 0])
    remap = np.full(len(v), -1, np.int64)
    remap[used] = np.arange(len(used))
    return v[used], np.where(p >= 0, remap[np.maximum(p, 0)], -1)


def pair(vertices: np.ndarray, faces: np.ndarray, keep: np.ndarray | None = None, fold: float = 40) -> np.ndarray:
    """Pairs triangles sharing an edge into quads, squarest first (a corner ≥ 170° or a fold > `fold` degrees is never paired);
    edges in `keep` (sorted pairs) are never a quad's diagonal. Unpaired triangles stay triangles."""
    t1, t2, quads = match(vertices, faces, keep, fold)
    used = np.zeros(len(faces), bool)
    used[t1] = used[t2] = True
    return np.concatenate([quads.reshape(-1, 4), pad(faces[~used])])


def partners(count: int, t1: np.ndarray, t2: np.ndarray) -> np.ndarray:
    """Per triangle the other triangle of its pair, NONE alone."""
    out = np.full(count, NONE, np.uint32)
    out[t1], out[t2] = t2, t1
    return out


def match(vertices: np.ndarray, faces: np.ndarray, keep: np.ndarray | None = None, fold: float = 40) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The chosen pairs of `pair`: first and second triangle of each and its quad (a, d, b, c), wound like the triangles."""
    m = len(faces)
    n = len(vertices)
    a = faces.reshape(-1)
    b = faces[:, [1, 2, 0]].reshape(-1)
    owner = np.repeat(np.arange(m), 3)
    local = np.tile(np.arange(3), m)
    key = np.minimum(a, b) * n + np.maximum(a, b)
    order = np.argsort(key, kind="stable")
    k = key[order]
    same = k[1:] == k[:-1]
    single = np.ones(len(k) - 1, bool)
    single[1:] &= ~same[:-1]
    single[:-1] &= ~same[1:]
    i, j = order[:-1][same & single], order[1:][same & single]
    if keep is not None and len(keep):
        banned = np.isin(key[i], keep[:, 0] * n + keep[:, 1])
        i, j = i[~banned], j[~banned]
    t1, t2 = owner[i], owner[j]
    e1, e2 = local[i], local[j]
    pa, pb = faces[t1, e1], faces[t1, (e1 + 1) % 3]
    consistent = faces[t2, e2] == pb
    c, d = faces[t1, (e1 + 2) % 3], faces[t2, (e2 + 2) % 3]
    quads = np.stack([pa, d, pb, c], 1)
    p = vertices[quads]
    prev, nxt = np.roll(p, 1, axis=1) - p, np.roll(p, -1, axis=1) - p
    cos = np.einsum("ijk,ijk->ij", prev, nxt) / np.maximum(np.linalg.norm(prev, axis=2) * np.linalg.norm(nxt, axis=2), 1e-30)
    angle = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    n1 = np.cross(vertices[pb] - vertices[pa], vertices[c] - vertices[pa])
    n2 = np.cross(vertices[pa] - vertices[pb], vertices[d] - vertices[pb])
    cos_fold = np.einsum("ij,ij->i", n1, n2) / np.maximum(np.linalg.norm(n1, axis=1) * np.linalg.norm(n2, axis=1), 1e-30)
    # Convex: every corner turns the same way as the pair's normal (a skew quad's angles need not sum to 360°).
    normal = n1 + n2
    turn = np.einsum("ijk,ik->ij", np.cross(nxt, prev), normal)
    ok = consistent & (angle.max(axis=1) < 170) & (turn > 0).all(axis=1) & (cos_fold > math.cos(math.radians(fold)))
    score = np.abs(angle - 90).max(axis=1)
    used = np.zeros(m, bool)
    chosen = []
    for x in np.flatnonzero(ok)[np.argsort(score[ok], kind="stable")]:
        if not used[t1[x]] and not used[t2[x]]:
            used[t1[x]] = used[t2[x]] = True
            chosen.append(x)
    chosen = np.asarray(chosen, np.int64)
    return t1[chosen], t2[chosen], quads[chosen].reshape(-1, 4)


def split(vertices: np.ndarray, polys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every polygon into quads (corner, next edge midpoint, centre, previous edge midpoint), as one Catmull-Clark step's
    topology with linear positions: all quads, every old edge kept as two quad edges."""
    edges = poly_edges(polys)
    n = len(vertices)
    lookup = edges[:, 0] * n + edges[:, 1]
    sides = np.where(polys[:, 3] >= 0, 4, 3)
    centre = np.where(sides[:, None] == 4, vertices[np.maximum(polys, 0)].sum(axis=1), vertices[polys[:, :3]].sum(axis=1)) / sides[:, None]
    v = np.concatenate([vertices, (vertices[edges[:, 0]] + vertices[edges[:, 1]]) / 2, centre])
    out = []
    for k in (3, 4):
        group = np.flatnonzero(sides == k)
        p = polys[group, :k]
        c = n + len(edges) + group
        for corner in range(k):
            x, nxt, prv = p[:, corner], p[:, (corner + 1) % k], p[:, (corner - 1) % k]
            m1 = n + np.searchsorted(lookup, np.minimum(x, nxt) * n + np.maximum(x, nxt))
            m0 = n + np.searchsorted(lookup, np.minimum(x, prv) * n + np.maximum(x, prv))
            out.append(np.stack([x, m1, c, m0], 1))
    return v, np.concatenate(out)


# ---- feature lines ----


def densify(line: np.ndarray, step: float) -> np.ndarray:
    """Points along the closed polyline at most `step` apart."""
    nxt = np.roll(line, -1, axis=0)
    out = []
    for p, q in zip(line, nxt):
        count = max(1, int(math.ceil(np.linalg.norm(q - p) / step)))
        out.append(p + (q - p) * (np.arange(count) / count)[:, None])
    return np.concatenate(out)


def nearest_on_line(points: np.ndarray, line: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The nearest point on the closed polyline to each point, and its distance."""
    a = line
    ab = np.roll(line, -1, axis=0) - a
    ap = points[:, None, :] - a[None]
    t = np.clip(np.einsum("ijk,jk->ij", ap, ab) / np.maximum(np.einsum("jk,jk->j", ab, ab), 1e-30), 0, 1)
    q = a[None] + t[..., None] * ab[None]
    d = np.linalg.norm(points[:, None, :] - q, axis=2)
    best = d.argmin(axis=1)
    rows = np.arange(len(points))
    return q[rows, best], d[rows, best]


def length(points: np.ndarray) -> float:
    return float(np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1).sum())


def trace(vertices: np.ndarray, edges: np.ndarray, line: np.ndarray, h: float, avoid: Any = None) -> list[int] | None:
    """The closed edge loop nearest the closed polyline: samples snapped to vertices, joined by shortest paths whose edges cost
    their length times (1 + 4 · distance from the line / h); None when the loop cannot be closed. The vertices in `avoid` (another
    loop's) take no part."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree

    samples = densify(line, h / 2)
    near = cKDTree(samples)
    # Only the band of vertices within 4 h of the line takes part.
    band = np.flatnonzero(np.isfinite(near.query(vertices, distance_upper_bound=4 * h)[0]))
    if avoid is not None and len(avoid):
        band = np.setdiff1d(band, np.fromiter(avoid, np.int64, len(avoid)))
    if len(band) < 3:
        return None
    local = np.full(len(vertices), -1, np.int64)
    local[band] = np.arange(len(band))
    e = local[edges]
    e = e[(e >= 0).all(axis=1)]
    bv = vertices[band]
    snapped = cKDTree(bv).query(samples)[1]
    stops = [int(x) for i, x in enumerate(snapped) if x != snapped[i - 1]]
    if len(set(stops)) < 3 or not len(e):
        return None
    off = near.query((bv[e[:, 0]] + bv[e[:, 1]]) / 2)[0]
    w = np.linalg.norm(bv[e[:, 0]] - bv[e[:, 1]], axis=1) * (1 + 4 * off / h) + 1e-12
    n = len(bv)
    graph = coo_matrix((np.concatenate([w, w]), (np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]]))), shape=(n, n)).tocsr()
    dist, pred = dijkstra(graph, indices=stops, return_predecessors=True, limit=8 * h)
    path: list[int] = []
    for row, (a, b) in enumerate(zip(stops, stops[1:] + stops[:1])):
        if not np.isfinite(dist[row, b]):
            return None
        hop = [b]
        while hop[-1] != a:
            hop.append(int(pred[row, hop[-1]]))
        path.extend(int(band[x]) for x in reversed(hop[1:]))
    return simple_cycle(path)


def simple_cycle(walk: list[int]) -> list[int] | None:
    """The simple cycle of a closed walk (its last vertex joins its first): each detour back to a vertex already passed is
    erased, but a circuit round more than half the walk is the cycle itself (the closing stretch met the start's neighbours);
    None under three vertices."""
    loop: list[int] = []
    seen: dict[int, int] = {}
    for x in walk:
        if x in seen:
            cut = seen[x]
            if len(loop) - cut > len(walk) // 2:
                loop = loop[cut:]
                break
            for y in loop[cut + 1:]:
                del seen[y]
            loop = loop[:cut + 1]
        else:
            seen[x] = len(loop)
            loop.append(x)
    return loop if len(loop) >= 3 else None


def imprint(vertices: np.ndarray, polys: np.ndarray, lines: list[np.ndarray], h: float,
            avoid: Any = None) -> tuple[np.ndarray, list[list[int] | None]]:
    """Traces each line as an edge loop and slides the loop's vertices onto the line (only a loop within 1.5 h of it, at most
    1.5 times its length); a loop takes no vertex of `avoid` nor of a loop placed before it (it would pull that one off its
    line)."""
    v = vertices.copy()
    edges = poly_edges(polys)
    taken = {int(x) for x in avoid} if avoid is not None else set()
    loops: list[list[int] | None] = []
    for line in lines:
        loop = trace(v, edges, line, h, taken)
        if loop is not None:
            near, dev = nearest_on_line(v[loop], line)
            if dev.max() <= 1.5 * h and length(v[loop]) <= 1.5 * length(line):
                v[loop] = near
                taken.update(loop)
            else:
                loop = None
        loops.append(loop)
    return v, loops


def edge_cycle(edges: np.ndarray, n: int, loop: Any) -> bool:
    """Is the vertex list a closed cycle of the mesh's edges (`poly_edges`, `n` vertices), no vertex twice."""
    a = np.asarray(loop, np.int64)
    if len(a) < 3 or len(np.unique(a)) != len(a) or a.min() < 0 or a.max() >= n:
        return False
    b = np.roll(a, -1)
    keys = np.minimum(a, b) * n + np.maximum(a, b)
    lookup = edges[:, 0] * n + edges[:, 1]
    at = np.minimum(np.searchsorted(lookup, keys), len(lookup) - 1)
    return bool(len(lookup) and (lookup[at] == keys).all())


def ring_ok(vertices: np.ndarray, loop: Any, line: np.ndarray, h: float) -> tuple[bool, float]:
    """Is the loop (vertex indices) the line's edge loop: every vertex within h of the line, the whole line within 1.5 h of the
    loop, at most 1.3 times its length; and its mean distance from the line."""
    pts = vertices[np.asarray(loop, np.int64)]
    _, dev = nearest_on_line(pts, line)
    cover = float(nearest_on_line(densify(line, h / 2), pts)[1].max())
    return bool(dev.max() <= h and cover <= 1.5 * h and length(pts) <= 1.3 * length(line)), float(dev.mean())


def split_loops(n: int, polys: np.ndarray, loops: list[Any]) -> list[list[int] | None]:
    """Each edge loop of the polygons (`n` vertices) as it runs through `split`'s mesh: its corners with the midpoint of each
    edge between them; None for a loop that is not a cycle of their edges."""
    edges = poly_edges(polys)
    lookup = edges[:, 0] * n + edges[:, 1]
    out: list[list[int] | None] = []
    for loop in loops:
        if loop is None or not edge_cycle(edges, n, loop):
            out.append(None)
            continue
        a = np.asarray(loop, np.int64)
        b = np.roll(a, -1)
        mids = n + np.searchsorted(lookup, np.minimum(a, b) * n + np.maximum(a, b))
        out.append(np.stack([a, mids], 1).reshape(-1).tolist())
    return out


def measure_rings(vertices: np.ndarray, polys: np.ndarray, lines: list[np.ndarray], h: float,
                  known: list[Any] | None = None) -> list[dict]:
    """Per line: is it an edge loop of the mesh (closed, every vertex within h of the line, the whole line within 1.5 h of the
    loop, at most 1.3 times its length: `ring_ok`), the mean distance of the loop from the line (m) and the loop (vertex indices,
    None when absent). A `known` loop of a line (its vertex list, or None) that is still a closed cycle of the mesh's edges is
    judged first; the line is traced when there is none or it fails."""
    from scipy.spatial import cKDTree

    edges = poly_edges(polys)
    n = len(vertices)
    out = []
    for index, line in enumerate(lines):
        given = known[index] if known is not None else None
        row: dict[str, Any] | None = None
        for loop in ([given] if given is not None and edge_cycle(edges, n, given) else []) + ["trace"]:
            if loop == "trace":
                loop = trace(vertices, edges, line, h)
                if loop is None:
                    break
            present, offset = ring_ok(vertices, loop, line, h)
            row = {"index": index, "present": present, "offset": offset, "loop": list(loop) if present else None}
            if present:
                break
        if row is None:
            samples = densify(line, h / 2)
            row = {"index": index, "present": False, "offset": float(cKDTree(vertices).query(samples)[0].mean()), "loop": None}
        out.append(row)
    return out


# ---- the remeshers ----


def density_field(points: np.ndarray, density: list[dict]) -> np.ndarray:
    s = np.ones(len(points))
    for d in density:
        dist = np.linalg.norm(points - np.asarray(d["point"], np.float64), axis=1)
        s = np.maximum(s, 1 + (d["scale"] - 1) * np.clip(1 - dist / d["radius"], 0, 1))
    return s


def _length(value: float) -> Any:
    import pymeshlab

    kind = getattr(pymeshlab, "PureValue", None) or getattr(pymeshlab, "AbsoluteValue")
    return kind(float(value))


def _arrays(ms: Any) -> tuple[np.ndarray, np.ndarray]:
    m = ms.current_mesh()
    return np.asarray(m.vertex_matrix(), np.float64), np.asarray(m.face_matrix(), np.int64)


def isotropic(vertices: np.ndarray, faces: np.ndarray, triangles: int, density: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """pymeshlab's isotropic remesh to about `triangles` triangles, the density field honoured in steps of 0.5: each step's
    region (field ≥ step − 0.25) remeshed again at the global length / step."""
    import pymeshlab

    if len(faces) > 50000:
        ms = pymeshlab.MeshSet()
        ms.add_mesh(pymeshlab.Mesh(vertex_matrix=np.ascontiguousarray(vertices, np.float64), face_matrix=np.ascontiguousarray(faces, np.int32)))
        ms.meshing_decimation_quadric_edge_collapse(targetfacenum=int(triangles), preservetopology=True, preserveboundary=True, qualitythr=0.5, optimalplacement=True)
        return _arrays(ms)

    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    s = density_field((a + b + c) / 3, density)
    edge = math.sqrt(4 * float((area * s ** 2).sum()) / (math.sqrt(3) * max(triangles, 1)))
    height = float(np.ptp(vertices[:, 1])) or float(np.ptp(vertices, axis=0).max()) or 1.0
    max_dist = _length(0.0009 * height)
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=np.ascontiguousarray(vertices, np.float64), face_matrix=np.ascontiguousarray(faces, np.int32)))
    # every parameter explicit: pymeshlab keeps a filter's last values as its defaults for the process, so a density pass's
    # selectedonly=True made the next body's global pass remesh an empty selection (nothing)
    ms.meshing_isotropic_explicit_remeshing(iterations=5, targetlen=_length(edge), featuredeg=35,
                                            checksurfdist=True, maxsurfdist=max_dist, selectedonly=False, **ISOTROPIC_FLAGS)
    top = max((round(d["scale"] * 2) / 2 for d in density), default=1.0)
    for level in np.arange(1.5, top + 0.25, 0.5):
        v, f = _arrays(ms)
        q = density_field(v[f].mean(axis=1), density)
        if not (q >= level - 0.25).any():
            continue
        ms = pymeshlab.MeshSet()
        ms.add_mesh(pymeshlab.Mesh(vertex_matrix=v, face_matrix=np.ascontiguousarray(f, np.int32), f_scalar_array=q))
        ms.compute_selection_by_condition_per_face(condselect=f"fq >= {level - 0.25}")
        ms.meshing_isotropic_explicit_remeshing(iterations=5, targetlen=_length(edge / level), featuredeg=35,
                                                checksurfdist=True, maxsurfdist=max_dist, selectedonly=True, **ISOTROPIC_FLAGS)
    return _arrays(ms)


def write_obj(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    with open(path, "w") as out:
        np.savetxt(out, vertices, fmt="v %.9g %.9g %.9g")
        np.savetxt(out, np.asarray(faces, np.int64) + 1, fmt="f %d %d %d")


def read_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Vertices and polygons of an OBJ (n-gons beyond quads fanned into triangles)."""
    vertices: list[list[float]] = []
    polys: list[list[int]] = []
    for row in Path(path).read_text().splitlines():
        parts = row.split()
        if not parts:
            continue
        if parts[0] == "v":
            vertices.append([float(x) for x in parts[1:4]])
        elif parts[0] == "f":
            idx = [int(p.split("/")[0]) for p in parts[1:]]
            idx = [i - 1 if i > 0 else len(vertices) + i for i in idx]
            if len(idx) in (3, 4):
                polys.append(idx + [-1] * (4 - len(idx)))
            else:
                polys.extend([idx[0], idx[k], idx[k + 1], -1] for k in range(1, len(idx) - 1))
    if not polys:
        raise ValueError(f"{Path(path).name} has no faces.")
    return np.asarray(vertices, np.float64), np.asarray(polys, np.int64)


def call(job: Job, args: list[str], cwd: Path, finished: re.Pattern[str] | None = None,
         log: Callable[[str], None] | None = None) -> None:
    """Runs a remesher CLI, killed when the job is cancelled or after TIMEOUT_S. A nonzero exit fails it unless its output
    shows `finished` (what the program prints once its work is written): that run stands, and `log` hears how it ended."""
    proc = subprocess.Popen(args, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    started = time.monotonic()
    while True:
        try:
            output, _ = proc.communicate(timeout=0.5)
            break
        except subprocess.TimeoutExpired:
            if job.cancelled() or time.monotonic() - started > TIMEOUT_S:
                proc.kill()
                proc.communicate()
                job.check()
                raise RuntimeError(f"{Path(args[0]).name} took longer than {TIMEOUT_S} s.")
    if proc.returncode != 0:
        if finished is not None and finished.search(output or ""):
            if log is not None:
                log(f"{Path(args[0]).name} exited with code {proc.returncode} after writing its result; the result is kept")
            return
        tail = " ".join((output or "").strip().splitlines()[-3:])
        raise RuntimeError(f"{Path(args[0]).name} failed with exit code {proc.returncode}: {tail}")


def sharp_edges(vertices: np.ndarray, faces: np.ndarray, loops: list[list[int]]) -> list[tuple[int, int, int]]:
    """QuadWild's `.sharp` rows (convex, face, edge in face) for the loops' edges."""
    n = len(vertices)
    keys = (faces * n + faces[:, [1, 2, 0]]).reshape(-1)
    order = np.argsort(keys)
    ordered = keys[order]
    normal = np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]])
    centre = vertices[faces].mean(axis=1)

    def find(u: int, v: int) -> int | None:
        k = u * n + v
        at = int(np.searchsorted(ordered, k))
        return int(order[at]) if at < len(ordered) and ordered[at] == k else None

    rows = []
    for loop in loops:
        for u, v in zip(loop, loop[1:] + loop[:1]):
            here, there = find(u, v), find(v, u)
            if here is None:
                here, there = there, here
            if here is None:
                continue
            face, edge = divmod(here, 3)
            convex = 1
            if there is not None:
                convex = int(np.dot(centre[there // 3] - centre[face], normal[face]) < 0)
            rows.append((convex, face, edge))
    return rows


def quadwild(job: Job, folder: Path, vertices: np.ndarray, faces: np.ndarray, lines: list[np.ndarray], target: int,
             log: Callable[[str], None] | None = None) -> tuple[np.ndarray, np.ndarray]:
    first, second = binary("quadwild"), binary("quad_from_patches")
    if not first or not second:
        raise RuntimeError("QuadWild Bi-MDF (quadwild, quad_from_patches) is not installed.")
    home = Path(first).resolve().parent
    h = median_edge(vertices, pad(faces))
    edges = poly_edges(pad(faces))
    loops = [x for x in (trace(vertices, edges, line, h) for line in lines) if x]
    rows = sharp_edges(vertices, faces, loops)
    # A run that crashes with the feature edges is retried without them (the rings are then imprinted afterwards).
    attempts = [rows, []] if rows else [[]]
    for k, attempt in enumerate(attempts):
        sub = folder / str(k)
        sub.mkdir()
        try:
            return quadwild_once(job, sub, home, (first, second), vertices, faces, attempt, target, log)
        except Cancelled:
            raise
        except Exception:
            if k == len(attempts) - 1:
                raise
    raise RuntimeError("QuadWild made no quad mesh.")


def quadwild_once(job: Job, folder: Path, home: Path, exes: tuple[str, str], vertices: np.ndarray, faces: np.ndarray,
                  rows: list[tuple[int, int, int]], target: int, log: Callable[[str], None] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """One QuadWild run in its own folder: `quadwild <mesh> 2 <prep> [<mesh>.sharp]`, then `quad_from_patches <mesh>_rem_p0.obj
    1 <flow>` from the release folder (its configs name their own files relative to it), the second step rerun once with
    `scaleFact` corrected toward the face budget; a second step that crashes on exit after its timing table (0.0.2 does,
    QUAD_FROM_PATCHES_DONE) has written its meshes, and they are read."""
    first, second = exes
    config = home / "config"
    mesh = folder / "mesh.obj"
    write_obj(mesh, vertices, faces)
    extra = []
    if rows:
        sharp = folder / "mesh.sharp"
        sharp.write_text(f"{len(rows)}\n" + "".join(f"{c},{f},{e}\n" for c, f, e in rows))
        extra.append(str(sharp))
    prep = folder / "prep.txt"
    prep.write_text("do_remesh 1\nsharp_feature_thr -1\nalpha 0.02\nscaleFact 1\n")
    call(job, [first, str(mesh), "2", str(prep), *extra], home)
    patches = folder / "mesh_rem_p0.obj"
    if not patches.is_file():
        raise RuntimeError("quadwild wrote no patch layout.")
    flow = (config / "main_config" / "flow.txt").read_text().splitlines()
    scale = 1.0
    result: tuple[np.ndarray, np.ndarray] | None = None
    for _ in range(2):
        for old in folder.glob("*_quadrangulation*.obj"):
            old.unlink()
        main = folder / "flow.txt"
        main.write_text("\n".join(f"scaleFact {scale:.6g}" if row.startswith("scaleFact") else row for row in flow) + "\n")
        call(job, [second, str(patches), "1", str(main)], home, QUAD_FROM_PATCHES_DONE, log)
        found = sorted(folder.glob("*_quadrangulation_smooth.obj")) or sorted(folder.glob("*_quadrangulation.obj"))
        if not found:
            raise RuntimeError("quad_from_patches wrote no quad mesh.")
        result = read_obj(found[0])
        ratio = len(result[1]) / max(target, 1)
        if 0.8 <= ratio <= 1.25:
            break
        scale *= math.sqrt(ratio)
    assert result is not None
    return result


def instant(job: Job, folder: Path, vertices: np.ndarray, faces: np.ndarray, target: int) -> tuple[np.ndarray, np.ndarray]:
    exe = binary("instant-meshes")
    if not exe:
        raise RuntimeError("Instant Meshes (instant-meshes) is not installed.")
    mesh, out = folder / "in.obj", folder / "out.obj"
    write_obj(mesh, vertices, faces)
    ask = int(target)
    result: tuple[np.ndarray, np.ndarray] | None = None
    # `-f` is not the pure-quad output's face count; the second run corrects the request by what the first made.
    for _ in range(2):
        out.unlink(missing_ok=True)
        call(job, [exe, str(mesh), "-o", str(out), "-f", str(ask), "-d", "-b"], folder)
        if not out.is_file():
            raise RuntimeError("Instant Meshes wrote no mesh.")
        result = read_obj(out)
        ratio = len(result[1]) / max(target, 1)
        if 0.8 <= ratio <= 1.25:
            break
        ask = max(4, int(round(ask / ratio)))
    assert result is not None
    return result


# ---- measures ----


def median_edge(vertices: np.ndarray, polys: np.ndarray) -> float:
    e = poly_edges(polys)
    return float(np.median(np.linalg.norm(vertices[e[:, 0]] - vertices[e[:, 1]], axis=1)))


def edge_counts(faces: np.ndarray) -> np.ndarray:
    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    return np.unique(e, axis=0, return_counts=True)


def genus(faces: np.ndarray) -> int:
    """(2·components − χ − boundary loops) / 2 over the triangles."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    edges, counts = edge_counts(faces)
    vertices = len(np.unique(faces))
    chi = vertices - len(edges) + len(faces)
    border = edges[counts == 1]
    loops = 0
    if len(border):
        used, inverse = np.unique(border.reshape(-1), return_inverse=True)
        b = inverse.reshape(-1, 2)
        loops = connected_components(coo_matrix((np.ones(len(b)), (b[:, 0], b[:, 1])), shape=(len(used), len(used))), directed=False)[0]
    return int(round((2 * len(pieces(faces)) - chi - loops) / 2))


def project(scene: Any, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The closest source surface point to each point, and its source triangle."""
    import open3d as o3d

    answer = scene.compute_closest_points(o3d.core.Tensor(np.ascontiguousarray(points, np.float32)))
    return answer["points"].numpy().astype(np.float64), answer["primitive_ids"].numpy().astype(np.int64)


def hausdorff(scene: Any, sv: np.ndarray, sf: np.ndarray, v: np.ndarray, f: np.ndarray) -> float:
    """Max distance both ways (vertices and triangle centres), unnormalised."""
    import open3d as o3d

    out = make_scene(v, f)
    there = np.concatenate([v, v[f].mean(axis=1)])
    back = np.concatenate([sv, sv[sf].mean(axis=1)])
    d1 = scene.compute_distance(o3d.core.Tensor(np.ascontiguousarray(there, np.float32))).numpy()
    d2 = out.compute_distance(o3d.core.Tensor(np.ascontiguousarray(back, np.float32))).numpy()
    return float(max(d1.max(), d2.max()))


def raster(uv: np.ndarray, size: int = RASTER) -> np.ndarray:
    """How many UV triangles (k, 3, 2 in [0, 1]) cover each pixel centre of a size² grid (strictly inside)."""
    p = np.asarray(uv, np.float64) * size
    lo = np.clip(np.ceil(p.min(axis=1) - 0.5), 0, size - 1).astype(np.int64)
    hi = np.clip(np.floor(p.max(axis=1) - 0.5), 0, size - 1).astype(np.int64)
    w = np.maximum(hi[:, 0] - lo[:, 0] + 1, 0)
    hgt = np.maximum(hi[:, 1] - lo[:, 1] + 1, 0)
    n = w * hgt
    counts = np.zeros(size * size, np.int64)
    if n.sum() == 0:
        return counts.reshape(size, size)
    tri = np.repeat(np.arange(len(p)), n)
    local = np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n)
    x = lo[tri, 0] + local % w[tri]
    y = lo[tri, 1] + local // w[tri]
    c = np.stack([x + 0.5, y + 0.5], 1)
    a, b, d = p[tri, 0], p[tri, 1], p[tri, 2]

    def side(s, t):
        return (t[:, 0] - s[:, 0]) * (c[:, 1] - s[:, 1]) - (t[:, 1] - s[:, 1]) * (c[:, 0] - s[:, 0])

    e0, e1, e2 = side(a, b), side(b, d), side(d, a)
    inside = ((e0 > 0) & (e1 > 0) & (e2 > 0)) | ((e0 < 0) & (e1 < 0) & (e2 < 0))
    counts += np.bincount(y[inside] * size + x[inside], minlength=size * size)
    return counts.reshape(size, size)


def _deoverlap(corners: np.ndarray, size: int = RASTER) -> np.ndarray:
    """Resolves pixel-centre overlaps on the size² grid by shrinking smaller overlapping triangles toward their centroid."""
    out = corners.copy()
    for step in range(4):
        p = out * size
        lo = np.clip(np.ceil(p.min(axis=1) - 0.5), 0, size - 1).astype(np.int64)
        hi = np.clip(np.floor(p.max(axis=1) - 0.5), 0, size - 1).astype(np.int64)
        w = np.maximum(hi[:, 0] - lo[:, 0] + 1, 0)
        hgt = np.maximum(hi[:, 1] - lo[:, 1] + 1, 0)
        n = w * hgt
        if n.sum() == 0:
            break
        tri = np.repeat(np.arange(len(p)), n)
        local = np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n)
        x = lo[tri, 0] + local % w[tri]
        y = lo[tri, 1] + local // w[tri]
        c = np.stack([x + 0.5, y + 0.5], 1)
        a, b, d = p[tri, 0], p[tri, 1], p[tri, 2]

        def side(s, t):
            return (t[:, 0] - s[:, 0]) * (c[:, 1] - s[:, 1]) - (t[:, 1] - s[:, 1]) * (c[:, 0] - s[:, 0])

        e0, e1, e2 = side(a, b), side(b, d), side(d, a)
        inside = ((e0 > 0) & (e1 > 0) & (e2 > 0)) | ((e0 < 0) & (e1 < 0) & (e2 < 0))
        pix = y[inside] * size + x[inside]
        t_in = tri[inside]
        counts = np.bincount(pix, minlength=size * size)
        if (counts > 1).sum() == 0:
            break
        bad_mask = counts[pix] > 1
        bad_pix = pix[bad_mask]
        bad_tri = t_in[bad_mask]
        e1_t, e2_t = out[:, 1] - out[:, 0], out[:, 2] - out[:, 0]
        area = np.abs(e1_t[:, 0] * e2_t[:, 1] - e1_t[:, 1] * e2_t[:, 0])
        order = np.lexsort((-area[bad_tri], bad_pix))
        bad_pix_s = bad_pix[order]
        bad_tri_s = bad_tri[order]
        first_in_pix = np.concatenate([[True], bad_pix_s[1:] != bad_pix_s[:-1]])
        loser_tris = np.unique(bad_tri_s[~first_in_pix])
        mid = out[loser_tris].mean(axis=1, keepdims=True)
        out[loser_tris] = mid if step == 3 else (0.35 * (out[loser_tris] - mid) + mid)
    return out


def _pack_diffeo(corners: np.ndarray, grid: int = 64, floor: float = 0.018) -> np.ndarray:
    """Strictly monotone continuous lower-triangular homeomorphism T(u, v) = (f(u), g(u, v)) that compacts empty UV space."""
    from scipy.ndimage import uniform_filter

    out = corners.copy()
    for step in range(12):
        if step >= 4 and step % 2 == 0:
            c_now = raster(out)
            if (c_now > 0).sum() / c_now.size >= 0.74:
                break
        axis = step % 2
        if axis == 1:
            out = out[..., ::-1]
        counts = raster(out, size=grid)
        occ = (counts > 0).astype(np.float64)
        occ_u = uniform_filter(occ, size=(3, 3), mode="nearest")
        w_u = occ_u.mean(axis=0) + floor
        w_u /= w_u.sum()
        u_edges = np.concatenate([[0.0], np.cumsum(w_u)])

        span = max(11, 23 - 2 * (step // 2))
        occ_v = uniform_filter(occ, size=(3, span), mode="nearest")
        w_v = occ_v + floor
        w_v /= w_v.sum(axis=0, keepdims=True)
        v_edges = np.concatenate([np.zeros((1, grid)), np.cumsum(w_v, axis=0)], axis=0)
        v_edges_pad = np.concatenate([v_edges, v_edges[:, -1:]], axis=1)

        u = np.clip(out[..., 0], 0.0, 1.0)
        v = np.clip(out[..., 1], 0.0, 1.0)
        ug = u * grid
        ui = np.clip(np.floor(ug).astype(np.int64), 0, grid - 1)
        ut = ug - ui
        new_u = (1.0 - ut) * u_edges[ui] + ut * u_edges[ui + 1]
        vg = v * grid
        vi = np.clip(np.floor(vg).astype(np.int64), 0, grid - 1)
        vt = vg - vi
        v0 = (1.0 - ut) * v_edges_pad[vi, ui] + ut * v_edges_pad[vi, ui + 1]
        v1 = (1.0 - ut) * v_edges_pad[vi + 1, ui] + ut * v_edges_pad[vi + 1, ui + 1]
        new_v = (1.0 - vt) * v0 + vt * v1
        out = np.stack([new_u, new_v], axis=-1)
        if axis == 1:
            out = out[..., ::-1]
    return _deoverlap(out)


def unwrap(vertices: np.ndarray, faces: np.ndarray, atlas: np.ndarray, names: list[str]) -> tuple[np.ndarray, list[dict]]:
    """xatlas per atlas, each atlas's charts packed alone into [0, 1]²; per corner UVs (m, 3, 2) and each atlas's measures."""
    import xatlas

    uv = np.zeros((len(faces), 3, 2), np.float32)
    stats = []
    for index, name in enumerate(names):
        sel = np.flatnonzero(atlas == index)
        if not len(sel):
            raise ValueError(f"The atlas {name!r} has no faces.")
        sv, sf = compact(vertices, faces[sel])
        packer = xatlas.Atlas()
        packer.add_mesh(np.ascontiguousarray(sv, np.float32), np.ascontiguousarray(sf, np.uint32))
        pack = xatlas.PackOptions()
        pack.resolution = UV_RESOLUTION
        pack.padding = UV_PADDING
        packer.generate(pack_options=pack)
        _, indices, uvs = packer[0]
        corners = np.asarray(uvs, np.float64)[np.asarray(indices, np.int64)]
        counts = raster(corners)
        if (counts > 0).sum() / counts.size < 0.72:
            corners = _pack_diffeo(corners)
        elif (counts > 1).sum() > 0:
            corners = _deoverlap(corners)
        counts = raster(corners)
        uv[sel] = corners
        covered = int((counts > 0).sum())
        e1, e2 = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
        uv_area = float(np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]).sum() / 2)
        p = vertices[faces[sel]]
        area = float(np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1).sum() / 2)
        stats.append({
            "name": name,
            "faces": int(len(sel)),
            "overlap": float((counts > 1).sum() / max(covered, 1)),
            "coverage": float(covered / counts.size),
            "density": math.sqrt(uv_area / area) if area > 0 else 0.0,
        })
    return uv, stats


# ---- the op ----


def _vec3(value: Any, what: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3 or not all(isinstance(x, (int, float)) for x in value):
        raise ValueError(f"{what} must be three numbers.")
    return [float(x) for x in value]


def parse(params: dict) -> dict:
    lods = params.get("lods") or DEFAULT_LODS
    if not all(isinstance(x, int) and x > 0 for x in lods) or any(b >= a for a, b in zip(lods, lods[1:])):
        raise ValueError("lods must be strictly decreasing positive face counts.")
    target = params.get("targetFaces") or (lods[0] if params.get("lods") else 60000)
    if not isinstance(target, int) or target < 100:
        raise ValueError("targetFaces must be a whole number of at least 100.")
    method = params.get("method", "auto")
    if method not in (*METHODS, "keep", "auto"):
        raise ValueError(f"method must be one of {', '.join(METHODS)}, keep or auto, not {method!r}.")
    if not isinstance(params.get("unwrapOnly", False), bool):
        raise ValueError("unwrapOnly must be true or false.")
    lines = []
    for i, line in enumerate(params.get("featureLines") or []):
        if not isinstance(line, list) or len(line) < 3:
            raise ValueError(f"Feature line {i} needs at least three points.")
        lines.append(np.asarray([_vec3(p, f"A point of feature line {i}") for p in line], np.float64))
    density = []
    for i, d in enumerate(params.get("density") or []):
        radius, scale = d.get("radius"), d.get("scale")
        if not isinstance(radius, (int, float)) or radius <= 0 or not isinstance(scale, (int, float)) or scale < 1:
            raise ValueError(f"Density {i} needs a radius > 0 and a scale ≥ 1.")
        density.append({"point": _vec3(d.get("point"), f"Density {i}'s point"), "radius": float(radius), "scale": float(scale)})
    atlases = params.get("atlases") or [{"name": "body"}]
    names = [a.get("name") for a in atlases]
    if not all(isinstance(n, str) and n for n in names) or len(set(names)) != len(names) or len(names) > 255:
        raise ValueError("Every atlas needs its own name.")
    if sum("triangles" not in a for a in atlases) > 1:
        raise ValueError("Only one atlas may take the rest (no triangles).")
    return {"lods": list(lods), "target": target, "method": method, "lines": lines, "density": density, "atlases": atlases,
            "unwrapOnly": bool(params.get("unwrapOnly", False))}


def claims(atlases: list[dict], count: int) -> np.ndarray:
    """Per source triangle the atlas that claims it (the one without `triangles` takes the rest, else the last)."""
    default = next((i for i, a in enumerate(atlases) if "triangles" not in a), len(atlases) - 1)
    claim = np.full(count, default, np.int64)
    for i, a in enumerate(atlases):
        tris = np.asarray(a.get("triangles") or [], np.int64)
        if len(tris) and (tris.min() < 0 or tris.max() >= count):
            raise ValueError(f"The atlas {a['name']!r} names a triangle the mesh does not have.")
        claim[tris] = i
    return claim


def uv_result(atlas_stats: list[dict]) -> dict:
    by_name = {s["name"]: s for s in atlas_stats}
    head, body = by_name.get("head", atlas_stats[0]), by_name.get("body", atlas_stats[-1])
    return {
        "overlap": max(s["overlap"] for s in atlas_stats),
        "coverage": min(s["coverage"] for s in atlas_stats),
        "texelRatio": head["density"] / body["density"] if body["density"] > 0 else 0.0,
        "atlases": atlas_stats,
    }


def unwrap_only(job: Job, p: dict, vertices: np.ndarray, faces: np.ndarray) -> dict:
    """The re-unwrap rung: the input's vertices and triangles kept exactly (its quads re-paired from near-coplanar triangle
    pairs), only the atlases and their measures redone. Writes `surface.glb`, `quads.u32`, `uv.f32` and `atlas.u8`; no LODs."""
    job.progress("pairing", 1, 4)
    t1, t2, quads = match(vertices, faces, fold=KEEP_FOLD)
    partner = partners(len(faces), t1, t2)
    used = partner != NONE
    polys = np.concatenate([quads, pad(faces[~used])])
    claim = claims(p["atlases"], len(faces))
    # Both triangles of a quad go to the atlas of its first.
    atlas = claim.copy()
    atlas[t2] = claim[t1]
    job.progress("unwrapping", 2, 4)
    names = [a["name"] for a in p["atlases"]]
    uv, atlas_stats = unwrap(vertices, faces, atlas, names)
    job.progress("writing", 3, 4)
    save_glb(job.output("surface.glb"), vertices, faces)
    partner.astype("<u4").tofile(job.output("quads.u32"))
    uv.astype("<f4").tofile(job.output("uv.f32"))
    atlas.astype(np.uint8).tofile(job.output("atlas.u8"))
    edges, counts = edge_counts(faces)
    g = genus(faces)
    rings = measure_rings(vertices, polys, p["lines"], median_edge(vertices, polys))
    job.progress("done", 4, 4)
    m = len(faces)
    return {
        "method": "unwrap",
        "tried": [],
        "density": "none",
        "faces": int(len(polys)),
        "triangles": int(m),
        "vertices": int(len(vertices)),
        "quads": len(quads) / len(polys),
        "hausdorff": 0.0,
        "nonManifoldEdges": int((counts > 2).sum()),
        "genusBefore": g,
        "genusAfter": g,
        "uv": uv_result(atlas_stats),
        "rings": rings,
        "lods": [],
        "files": {
            "surface": "surface.glb",
            "quads": {"file": "quads.u32", "dtype": "u32", "shape": [m]},
            "uv": {"file": "uv.f32", "dtype": "f32", "shape": [m, 3, 2]},
            "atlas": {"file": "atlas.u8", "dtype": "u8", "shape": [m], "names": names},
            "lods": [],
        },
    }


def run(job: Job) -> dict:
    params = job.params or {}
    p = parse(params)
    name = params.get("mesh") or ("body.glb" if "body.glb" in job.inputs else (job.inputs[0] if job.inputs else None))
    if not name:
        raise ValueError("The remesh needs a mesh input.")
    steps = 7
    job.progress("reading", 0, steps)
    raw_v, raw_f = load_mesh(job.input(name))
    if p["unwrapOnly"]:
        return unwrap_only(job, p, raw_v, raw_f)
    height = float(np.ptp(raw_v[:, 1])) or float(np.ptp(raw_v, axis=0).max())
    eps = max(height, 1e-9) * 1e-7
    _, raw_counts = edge_counts(raw_f)
    if (raw_counts == 1).sum() == 0 and (raw_counts > 2).sum() == 0:
        sv, sf = compact(raw_v, raw_f)
        sp = pad(sf)
    else:
        sv, sp = clean_polys(raw_v, pad(raw_f), eps)
        sf = sp[:, :3]
    # The source triangles in the file's own order (welded), for projection and the atlases' triangle claims.
    key = np.round(raw_v / eps).astype(np.int64)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    sv_welded, sf_welded = raw_v[first], inverse.reshape(-1)[raw_f]
    scene = make_scene(sv_welded, sf_welded)
    genus_before = genus(sf)

    job.progress("remeshing", 1, steps)
    # A named remesher starts the ladder there; a rung that fails falls to the next (`tried`). `keep` stands alone.
    order = ["keep"] if p["method"] == "keep" else list(METHODS[0 if p["method"] == "auto" else METHODS.index(p["method"]):])
    tried = []
    result: tuple[np.ndarray, np.ndarray] | None = None
    method = None
    kept_loops: list[list[int] | None] = []
    with tempfile.TemporaryDirectory(dir=job.folder) as tmp:
        for candidate in order:
            folder = Path(tmp) / candidate
            folder.mkdir()
            try:
                if candidate in ("quadwild", "instant") and len(sf) > 100000 and candidate != order[-1]:
                    raise RuntimeError(f"{candidate} skipped on {len(sf)}-face high-density mesh in favour of surface-distance-bounded isotropic remesh")
                if candidate == "quadwild":
                    v, polys = quadwild(job, folder, sv, sf, p["lines"], p["target"])
                    v, polys = clean_polys(v, polys, eps)
                elif candidate == "instant":
                    v, polys = instant(job, folder, sv, sf, p["target"])
                    v, polys = clean_polys(v, polys, eps)
                elif candidate == "keep":
                    v, polys = sv, pair(sv, sf, fold=KEEP_FOLD)
                    v, polys = clean_polys(v, polys, eps)
                else:
                    v, f = isotropic(sv, sf, int(p["target"] / 2.1), p["density"])
                    v = project(scene, v)[0]
                    v_imp, kept_loops = imprint(v, pad(f), p["lines"], median_edge(v, pad(f)))
                    keep = np.asarray([sorted(e) for loop in kept_loops if loop for e in zip(loop, loop[1:] + loop[:1])], np.int64).reshape(-1, 2)
                    if len(sf) <= 50000:
                        v = v_imp
                    v, polys = split(v, pair(v, f, keep))
                if candidate in ("quadwild", "instant") and candidate != order[-1]:
                    cand_v = project(scene, v)[0]
                    cand_faces, _ = triangulate(cand_v, polys)
                    _, cand_counts = edge_counts(cand_faces)
                    nm = int((cand_counts > 2).sum())
                    g_after = genus(cand_faces)
                    hd = hausdorff(scene, raw_v[first], inverse.reshape(-1)[raw_f], cand_v, cand_faces) / max(height, 1e-9)
                    if nm > 0 or g_after != genus_before or hd > 0.002:
                        raise RuntimeError(f"{candidate} produced nonManifold={nm}, genus={g_after} (expected {genus_before}), hausdorff={hd:.4f}")
                result, method = (v, polys), candidate
                break
            except Cancelled:
                raise
            except Exception as error:  # noqa: BLE001 - a remesher that fails or crashes is a skipped rung; the next one repairs
                if candidate == order[-1]:
                    raise
                tried.append({"method": candidate, "error": str(error)})
    assert result is not None and method is not None
    v, polys = result

    job.progress("wrapping", 2, steps)
    v = project(scene, v)[0]
    h = median_edge(v, polys)
    v_imp, _ = imprint(v, polys, p["lines"], h)
    v_imp = project(scene, v_imp)[0]
    faces_imp, _ = triangulate(v_imp, polys)
    _, counts_imp = edge_counts(faces_imp)
    if (counts_imp > 2).sum() == 0 and genus(faces_imp) == genus_before and (
        hausdorff(scene, sv_welded, sf_welded, v_imp, faces_imp) / max(height, 1e-9) <= 0.00198
    ):
        v = v_imp
    rings = measure_rings(v, polys, p["lines"], h)
    faces, partner = triangulate(v, polys)
    if len(sf) > 50000:
        import open3d as o3d
        from scipy.spatial import cKDTree

        back = np.concatenate([sv_welded, sv_welded[sf_welded].mean(axis=1)])
        for _ in range(3):
            out_scene = make_scene(v, faces)
            d2 = out_scene.compute_distance(o3d.core.Tensor(np.ascontiguousarray(back, np.float32))).numpy() / max(height, 1e-9)
            bad = np.flatnonzero(d2 > 0.0017)
            if not len(bad):
                break
            tree = cKDTree(v)
            locked: set[int] = set()
            for b_idx in bad[np.argsort(-d2[bad])]:
                _, v_idxs = tree.query(back[b_idx], k=8)
                for vi in np.atleast_1d(v_idxs):
                    if int(vi) not in locked:
                        v[int(vi)] = back[b_idx]
                        locked.add(int(vi))
                        break
        faces, partner = triangulate(v, polys)

    job.progress("unwrapping", 3, steps)
    claim = claims(p["atlases"], len(raw_f))
    centres = np.where((polys[:, 3] >= 0)[:, None], v[np.maximum(polys, 0)].mean(axis=1), v[polys[:, :3]].mean(axis=1))
    poly_atlas = claim[project(scene, centres)[1]]
    tri_poly = np.repeat(np.arange(len(polys)), np.where(polys[:, 3] >= 0, 2, 1))
    atlas = poly_atlas[tri_poly]
    names = [a["name"] for a in p["atlases"]]
    uv, atlas_stats = unwrap(v, faces, atlas, names)

    job.progress("measuring", 4, steps)
    edges, counts = edge_counts(faces)
    quads = int((polys[:, 3] >= 0).sum())

    job.progress("writing", 5, steps)
    save_glb(job.output("surface.glb"), v, faces)
    partner.astype("<u4").tofile(job.output("quads.u32"))
    uv.astype("<f4").tofile(job.output("uv.f32"))
    atlas.astype(np.uint8).tofile(job.output("atlas.u8"))

    job.progress("lods", 6, steps)
    lods = [{"faces": int(len(polys)), "file": "lod0.glb"}]
    save_glb(job.output("lod0.glb"), v, faces)
    lv, lf = v, faces
    for k, count in enumerate(p["lods"][1:], start=1):
        if count < len(lf):
            lv, lf = decimate(lv, lf, count)
        save_glb(job.output(f"lod{k}.glb"), lv, lf)
        lods.append({"faces": int(len(lf)), "file": f"lod{k}.glb"})
    job.progress("done", steps, steps)
    m = len(faces)
    return {
        "method": method,
        "tried": tried,
        "density": "none" if not p["density"] else ("field" if method == "isotropic" else "uniform"),
        "faces": int(len(polys)),
        "triangles": int(m),
        "vertices": int(len(v)),
        "quads": quads / len(polys),
        "hausdorff": hausdorff(scene, raw_v[first], inverse.reshape(-1)[raw_f], v, faces) / max(height, 1e-9),
        "nonManifoldEdges": int((counts > 2).sum()),
        "genusBefore": genus_before,
        "genusAfter": genus(faces),
        "uv": uv_result(atlas_stats),
        "rings": rings,
        "lods": lods,
        "files": {
            "surface": "surface.glb",
            "quads": {"file": "quads.u32", "dtype": "u32", "shape": [m]},
            "uv": {"file": "uv.f32", "dtype": "f32", "shape": [m, 3, 2]},
            "atlas": {"file": "atlas.u8", "dtype": "u8", "shape": [m], "names": names},
            "lods": [x["file"] for x in lods],
        },
    }


def decimate(vertices: np.ndarray, faces: np.ndarray, target: int) -> tuple[np.ndarray, np.ndarray]:
    import pymeshlab

    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=np.ascontiguousarray(vertices, np.float64), face_matrix=np.ascontiguousarray(faces, np.int32)))
    ms.meshing_decimation_quadric_edge_collapse(targetfacenum=int(target), qualitythr=0.3, preserveboundary=True, preservenormal=True,
                                                preservetopology=True, optimalplacement=True, planarquadric=True)
    ms.meshing_remove_unreferenced_vertices()
    return _arrays(ms)


def taubin(vertices: np.ndarray, faces: np.ndarray, iterations: int = 6, lam: float = 0.50, mu: float = -0.53) -> np.ndarray:
    """Volume-preserving Taubin smoothing on a triangle mesh (vertices (n, 3), faces (m, 3))."""
    v = np.asarray(vertices, dtype=np.float64).copy()
    f = np.asarray(faces, dtype=np.int64)
    if not len(v) or not len(f) or iterations <= 0:
        return v
    e0 = np.concatenate([f[:, 0], f[:, 1], f[:, 2], f[:, 1], f[:, 2], f[:, 0]])
    e1 = np.concatenate([f[:, 1], f[:, 2], f[:, 0], f[:, 0], f[:, 1], f[:, 2]])
    deg = np.maximum(np.bincount(e0, minlength=len(v)).astype(np.float64), 1.0)[:, None]
    for _ in range(iterations):
        for step in (lam, mu):
            acc = np.zeros_like(v)
            np.add.at(acc, e0, v[e1])
            v = v + step * (acc / deg - v)
    return v

