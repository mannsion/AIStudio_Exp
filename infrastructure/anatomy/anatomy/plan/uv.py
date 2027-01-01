"""UVs of the species canonical mesh: plan-defined seams, islands, and a fixed UDIM layout (docs/design.md §6 step 9,
spec/geometry.md §5).

Seams are plan records (kind `seams`, `aistudio.bodyplan.seams/1`): `{id, sides?, path: [point, …]}`. A point is
- `{"joint": id}`: the skin vertex nearest the joint's centre;
- `{"landmark": "bone.name"}`: the skin vertex nearest a bone landmark or anchor;
- `{"segment": [jointA, jointB], "t": 0..1, "around": degrees}`: the point A + t (B − A) on the segment between two joint
  centres, then the skin straight out from it at `around` degrees about the segment's axis: 0 anterior, 90 lateral, 180
  posterior, 270 medial. Anterior is world +Z across the axis (world +Y, superior, when the axis runs within 60° of ±Z);
  lateral is the side's +X (−X for a right-side record) across both; when the axis runs along X, 90 is anterior × axis.
  Without `around` the point is the vertex nearest the segment point.
A sided record's joint and bone names are base ids, taken on the record's side; an instance id (`hip_L`) is taken as given.
A seam whose point cannot be found on this plan (a region not built yet) is skipped and reported. Consecutive points are joined
by the shortest edge path of the mesh.

Tiles (the seams files' top-level `tiles`: { tile, groups (fnmatch over deform joint base ids), facing? 'front' | 'back' (face
normal z), near? { point, radius mm } }[], first match wins; `default_tile` for the rest). A face's group is its nearest deform
handle (anatomy/plan/rig.py segments). Seams and tile borders cut the mesh into islands; each tile's islands are unwrapped by
xatlas and packed alone into [0, 1]² (anatomy/ops/remesh.py `unwrap`: overlaps resolved on its raster). UVs are glTF UDIM:
u + (tile − 1001), v in [0, 1].
"""
from __future__ import annotations

import fnmatch
import math
from typing import Any

import numpy as np

from .schema import Plan, PlanError
from .skeleton import Skeleton, bone_instance

FIRST_TILE = 1001
CONE_DEG = 15.0  # a skin vertex counts as straight out from a segment point within this angle


def _joint(plan: Plan, jid: str, side: str | None) -> str | None:
    if jid in plan.joints:
        return jid
    if side and f"{jid}_{side}" in plan.joints:
        return f"{jid}_{side}"
    return None


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-12)


def around_direction(u: np.ndarray, deg: float, side: str | None) -> np.ndarray:
    """The unit direction `deg` degrees about the axis `u` (the convention of the module docstring)."""
    Z, Y = np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])
    a = Z - (Z @ u) * u
    if np.linalg.norm(a) < 0.5:
        a = Y - (Y @ u) * u
    a = _unit(a)
    x = np.array([-1.0 if side == "R" else 1.0, 0.0, 0.0])
    lat = x - (x @ u) * u - (x @ a) * a
    lat = _unit(np.cross(a, u)) if np.linalg.norm(lat) < 1e-3 else _unit(lat)
    t = math.radians(float(deg))
    return math.cos(t) * a + math.sin(t) * lat


def centre(plan: Plan, skel: Skeleton, point: dict[str, Any], side: str | None) -> tuple[np.ndarray, np.ndarray | None] | None:
    """A point's position (mm, world, posed) and its outward direction (None unless `around` is given); None when it names
    something this plan does not have."""
    if "joint" in point:
        jid = _joint(plan, point["joint"], side)
        return None if jid is None else (skel.joints[jid][:3, 3].detach().cpu().numpy(), None)
    if "landmark" in point:
        bone, _, name = str(point["landmark"]).partition(".")
        try:
            inst = bone if bone in plan.bones else bone_instance(plan, bone, side)
            return skel.landmark(f"{inst}.{name}").detach().cpu().numpy(), None
        except PlanError:
            return None
    if "segment" in point:
        ja, jb = (_joint(plan, j, side) for j in point["segment"])
        if ja is None or jb is None:
            return None
        A = skel.joints[ja][:3, 3].detach().cpu().numpy()
        B = skel.joints[jb][:3, 3].detach().cpu().numpy()
        p = A + float(point.get("t", 0.0)) * (B - A)
        if "around" not in point:
            return p, None
        u = _unit(B - A) if np.linalg.norm(B - A) > 1e-6 else np.array([0.0, 1.0, 0.0])
        return p, around_direction(u, float(point["around"]), side)
    raise PlanError(f"A seam point is {{joint}}, {{landmark}} or {{segment, t, around}}, not {point}.")


def surface_vertex(V: np.ndarray, p: np.ndarray, d: np.ndarray | None) -> int:
    """The skin vertex for a located point: the nearest one, or (with a direction) the nearest of the vertices within
    CONE_DEG of the ray from p along d (the first skin it meets), else the one best aligned with it."""
    w = V - p[None]
    dist = np.linalg.norm(w, axis=1)
    if d is None:
        return int(dist.argmin())
    cos = (w @ d) / np.maximum(dist, 1e-12)
    cone = np.flatnonzero(cos >= math.cos(math.radians(CONE_DEG)))
    if len(cone):
        return int(cone[dist[cone].argmin()])
    return int(cos.argmax())


def locate(plan: Plan, skel: Skeleton, point: dict[str, Any], side: str | None, V: np.ndarray) -> int | None:
    found = centre(plan, skel, point, side)
    if found is None:
        return None
    return surface_vertex(V, found[0], found[1])


def position(plan: Plan, skel: Skeleton, point: dict[str, Any], side: str | None, V: np.ndarray) -> np.ndarray | None:
    """A point as a position: a joint, landmark or bare segment point itself; with `around`, its skin vertex."""
    found = centre(plan, skel, point, side)
    if found is None:
        return None
    if found[1] is None:
        return found[0]
    return V[surface_vertex(V, found[0], found[1])]


# ---------------------------------------------------------------------------------------------------------------- cutting


def edges_of(F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unique sorted edges (e, 2) and, per face corner edge (m, 3), the index of its edge."""
    e = np.sort(np.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1), axis=2)
    uniq, inverse = np.unique(e.reshape(-1, 2), axis=0, return_inverse=True)
    return uniq, inverse.reshape(-1, 3)


def seam_edges(V: np.ndarray, F: np.ndarray, plan: Plan, skel: Skeleton) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """A mask over `edges_of(F)` marking the seams' shortest paths, and per seam instance {id, cut: edges, missing}."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    edges, _ = edges_of(F)
    n = len(V)
    length = np.linalg.norm(V[edges[:, 0]] - V[edges[:, 1]], axis=1) + 1e-9
    graph = coo_matrix((np.concatenate([length, length]), (np.concatenate([edges[:, 0], edges[:, 1]]),
                                                           np.concatenate([edges[:, 1], edges[:, 0]]))), shape=(n, n)).tocsr()
    key = edges[:, 0] * n + edges[:, 1]
    cut = np.zeros(len(edges), bool)
    report = []
    for sid, rec in sorted(plan.kind("seams").items()):
        stops = [locate(plan, skel, pt, rec.get("side"), V) for pt in rec.get("path", [])]
        if len(stops) < 2 or any(s is None for s in stops):
            report.append({"id": sid, "cut": 0, "missing": True})
            continue
        count = 0
        for a, b in zip(stops, stops[1:]):
            if a == b:
                continue
            _, pred = dijkstra(graph, indices=[a], return_predecessors=True)
            if pred[0, b] < 0:
                raise PlanError(f"Seam {sid!r}: its points lie on separate pieces of the mesh.")
            x = b
            while x != a:
                y = int(pred[0, x])
                at = np.searchsorted(key, min(x, y) * n + max(x, y))
                cut[at] = True
                count += 1
                x = y
        report.append({"id": sid, "cut": count, "missing": False})
    return cut, report


def face_tiles(V: np.ndarray, F: np.ndarray, plan: Plan, skel: Skeleton, bases: list[str], heads: np.ndarray,
               tails: np.ndarray) -> np.ndarray:
    """Per face its UDIM tile from the seams files' `tiles` (first match wins) by its nearest deform group."""
    from anatomy.tets import segment_distance

    meta = plan.meta.get("seams", {})
    specs = meta.get("tiles") or []
    default = int(meta.get("default_tile", FIRST_TILE))
    c = V[F].mean(axis=1)
    normal = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    group = segment_distance(c, heads, tails).argmin(axis=1)
    tile = np.full(len(F), default, np.int64)
    done = np.zeros(len(F), bool)
    for spec in specs:
        pats = spec.get("groups", ["*"])
        hit = np.array([any(fnmatch.fnmatchcase(b, p) for p in pats) for b in bases])
        sel = ~done & hit[group]
        facing = spec.get("facing")
        if facing == "front":
            sel &= normal[:, 2] >= 0
        elif facing == "back":
            sel &= normal[:, 2] < 0
        near = spec.get("near")
        if near:
            p = position(plan, skel, near["point"], None, V)
            if p is None:
                continue
            sel &= np.linalg.norm(c - p[None], axis=1) <= float(near["radius"])
        tile[sel] = int(spec["tile"])
        done |= sel
    if tile.min() < FIRST_TILE or tile.max() > FIRST_TILE + 9:
        raise PlanError("UDIM tiles run from 1001 to 1010 in one row.")
    return tile


def islands(F: np.ndarray, cut: np.ndarray, tile: np.ndarray) -> np.ndarray:
    """Per face its island: faces joined across every edge that is no seam and no tile border."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    _, corner_edge = edges_of(F)
    owner = np.repeat(np.arange(len(F)), 3)
    e = corner_edge.reshape(-1)
    order = np.argsort(e, kind="stable")
    es, fs = e[order], owner[order]
    pair = np.flatnonzero(es[1:] == es[:-1])
    a, b = fs[pair], fs[pair + 1]
    ok = ~cut[es[pair]] & (tile[a] == tile[b])
    graph = coo_matrix((np.ones(int(ok.sum())), (a[ok], b[ok])), shape=(len(F), len(F)))
    return connected_components(graph, directed=False)[1]


def unwrap(V: np.ndarray, F: np.ndarray, plan: Plan, skel: Skeleton, bases: list[str], heads: np.ndarray,
           tails: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """UDIM UVs per corner (m, 3, 2) float32, the tile per face (m,) int16 and a report {seams, islands, tiles: [{tile,
    faces, overlap, coverage, density}]}."""
    from anatomy.ops.remesh import unwrap as atlas_unwrap

    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    cut, seams = seam_edges(V, F, plan, skel)
    tile = face_tiles(V, F, plan, skel, bases, heads, tails)
    island = islands(F, cut, tile)
    # Split the vertices per island so no chart crosses a seam or a tile border.
    keys = island[np.repeat(np.arange(len(F)), 3)] * len(V) + F.reshape(-1)
    used, inverse = np.unique(keys, return_inverse=True)
    Vcut = V[used % len(V)]
    Fcut = inverse.reshape(-1, 3).astype(np.int64)
    present = sorted(set(tile.tolist()))
    atlas = np.searchsorted(present, tile)
    corners, stats = atlas_unwrap(Vcut, Fcut, atlas, [str(t) for t in present])
    uv = corners.astype(np.float64)
    uv[..., 0] += (tile - FIRST_TILE)[:, None]
    for s in stats:
        s["tile"] = int(s.pop("name"))
    return uv.astype(np.float32), tile.astype(np.int16), {"seams": seams, "islands": int(island.max()) + 1, "tiles": stats}
