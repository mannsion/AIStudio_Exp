"""Digit separation (3d-implementation.md §S4 step 1). Per hand: the hand region is a geodesic ball from the wrist (Dijkstra on
the edge graph); its extremities are the maxima of geodesic distance by superlevel-set persistence (union-find from the top
down, elder rule), and a digit stands free when its persistence is at least `freeFraction` of its own distance. Where fewer
digits stand free than `expected` and exactly `expected` tips are found (persistent bumps plus the Eye's fingertips), each
fused neighbour pair is cut with a thin slab (a manifold3d difference) laid along the valley of maximal concavity: at
several heights between the web and the tips, the thinnest point across the palm between the two fingers, and a line fitted
through those points. The cut is kept only when every new cross-section is convex and round and the free digits then number
`expected`; otherwise the hand stays fused and reports what it has (no invented fingers).

Params: `hands: [{ side: 'l' | 'r', wrist, tips: Vec3[], expected }]`, `mesh` (input name, default 'body.glb'), and the
optional numbers `reachM`, `freeFraction`, `webFraction`, `tipPersistenceM`, `minRoundness`, `minConvexity`. Writes
`body.digits.glb` (the input's own vertices and faces when nothing was cut). Result: { hands: [{ side, found, expected, cut,
roundness, convexity, tips, reason }], watertight, manifold, vertices, faces }.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from anatomy.job import Job
from anatomy.mesh import load_mesh, save_glb
from anatomy.ops.repair import as_manifold

OP = "digits"

INPUT = "body.glb"
OUTPUT = "body.digits.glb"
REACH_M = 0.25  # the hand region's geodesic radius when no fingertip was read [I]
REACH_SCALE = 1.5  # … else this times the farthest fingertip's straight distance from the wrist [I]
FREE_FRACTION = 0.2  # persistence over distance that makes a digit free of its neighbours [I]
WEB_FRACTION = 0.55  # where the web lies, as a fraction of the shorter finger's reach from the wrist [I]
TIP_PERSISTENCE_M = 0.004  # a bump that counts as a tip [I]
SEPARATION_M = 0.008  # tips closer than this (under a finger width) are one tip [I]
BUMP_SHARE = 0.05  # a bump counts as a tip when it stands this share of the farthest extremity's distance [I]
NEAR_WRIST = 0.4  # maxima nearer the wrist than this share of the farthest are not digits [I]
MIN_ROUNDNESS = 0.6  # 4πA/P² of a new cross-section (a half disc is 0.75) [I]
MIN_CONVEXITY = 0.9  # area over convex hull area of a new cross-section [I]
BOUNDARY = 0.95  # maxima this close to the region's edge are the arm, not a digit
SECTIONS = (0.3, 0.6, 0.9)  # where each cut finger is sectioned, from its web to its tip
VALLEY_LEVELS = 5
VALLEY_BINS = 10


@dataclass
class Options:
    reach: float | None
    free: float
    web: float
    tip: float
    roundness: float
    convexity: float

    @staticmethod
    def of(params: dict[str, Any]) -> "Options":
        reach = params.get("reachM")
        return Options(
            reach=float(reach) if reach else None,
            free=float(params.get("freeFraction", FREE_FRACTION)),
            web=float(params.get("webFraction", WEB_FRACTION)),
            tip=float(params.get("tipPersistenceM", TIP_PERSISTENCE_M)),
            roundness=float(params.get("minRoundness", MIN_ROUNDNESS)),
            convexity=float(params.get("minConvexity", MIN_CONVEXITY)),
        )


@dataclass
class Hand:
    """One hand read on one mesh: the finger direction, the geodesic distances, the free digits and the tips."""
    wrist: np.ndarray
    direction: np.ndarray
    reach: float
    distance: np.ndarray
    region: np.ndarray
    free: list[int]
    tips: list[int]


def unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v * 0


def edge_graph(vertices: np.ndarray, faces: np.ndarray):
    """The symmetric edge-length graph (CSR); a zero-length edge still connects."""
    from scipy.sparse import coo_matrix

    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    e = e[e[:, 0] != e[:, 1]]
    w = np.linalg.norm(vertices[e[:, 0]] - vertices[e[:, 1]], axis=1) + 1e-12
    n = len(vertices)
    rows = np.concatenate([e[:, 0], e[:, 1]])
    cols = np.concatenate([e[:, 1], e[:, 0]])
    return coo_matrix((np.concatenate([w, w]), (rows, cols)), shape=(n, n)).tocsr()


def extremities(graph, distance: np.ndarray, region: np.ndarray) -> list[tuple[int, float, int]]:
    """The maxima of `distance` over `region` by superlevel-set persistence: (vertex, persistence, saddle vertex), farthest
    first. When two pieces meet, the one with the lower peak dies there (elder rule); a piece that never dies keeps its own
    height as persistence and saddle -1."""
    indptr, indices = graph.indptr, graph.indices
    order = region[np.argsort(-distance[region], kind="stable")]
    parent = np.full(len(distance), -1, np.int64)
    peak: dict[int, int] = {}
    out: list[tuple[int, float, int]] = []

    def find(x: int) -> int:
        root = x
        while parent[root] != root:
            root = int(parent[root])
        while parent[x] != root:
            parent[x], x = root, int(parent[x])
        return root

    for v in order:
        v = int(v)
        roots = {find(int(u)) for u in indices[indptr[v]:indptr[v + 1]] if parent[u] >= 0}
        parent[v] = v
        if not roots:
            peak[v] = v
            continue
        ranked = sorted(roots, key=lambda r: distance[peak[r]], reverse=True)
        keep = ranked[0]
        for r in ranked[1:]:
            out.append((peak[r], float(distance[peak[r]] - distance[v]), v))
            parent[r] = keep
        parent[v] = keep
    for r in {find(int(v)) for v in order}:
        out.append((peak[r], float(distance[peak[r]]), -1))
    out.sort(key=lambda e: distance[e[0]], reverse=True)
    return out


def read_hand(vertices: np.ndarray, graph, hand: dict[str, Any], o: Options, reach: float | None = None) -> Hand | None:
    """The hand on this mesh, or None when no finger direction can be told (no fingertip and no arm leaving the region)."""
    from scipy.sparse.csgraph import dijkstra

    wrist = np.asarray(hand["wrist"], np.float64)
    tips = [np.asarray(t, np.float64) for t in hand.get("tips") or []]
    if reach is None:
        reach = o.reach or (REACH_SCALE * max(float(np.linalg.norm(t - wrist)) for t in tips) if tips else REACH_M)
    source = int(np.argmin(np.linalg.norm(vertices - wrist, axis=1)))
    distance = dijkstra(graph, directed=False, indices=source, limit=float(reach))
    inside = np.isfinite(distance)
    region = np.flatnonzero(inside)
    if tips:
        direction = unit(np.mean(tips, axis=0) - wrist)
    else:
        rows = np.repeat(np.arange(len(vertices)), np.diff(graph.indptr))
        edge = inside[rows] & ~inside[graph.indices]
        boundary = np.unique(rows[edge])
        direction = unit(wrist - vertices[boundary].mean(axis=0)) if len(boundary) else np.zeros(3)
    if not np.any(direction):
        return None
    found = [
        (v, p) for v, p, _ in extremities(graph, distance, region)
        if distance[v] < BOUNDARY * reach and float((vertices[v] - wrist) @ direction) > 0
    ]
    far = max((distance[v] for v, _ in found), default=0.0)
    # Maxima in the inner part of the ball are the palm's edge or the wrist's rim, never a digit.
    found = [(v, p) for v, p in found if distance[v] >= NEAR_WRIST * far]
    free = [v for v, p in found if p >= o.free * distance[v]]
    # The Eye's fingertips first; only when it read fewer than expected, bumps standing at least a share of the hand's reach (the
    # edge-graph distance peaks off a fused tip, so a bump beside a fingertip the Eye read would count that finger twice).
    chosen: list[int] = []
    candidates = [int(region[np.argmin(np.linalg.norm(vertices[region] - tip, axis=1))]) for tip in tips]
    if len(tips) < int(hand.get("expected", 5)):
        candidates += [v for v, p in found if p >= max(o.tip, BUMP_SHARE * far)]
    for v in candidates:
        if all(np.linalg.norm(vertices[v] - vertices[c]) > SEPARATION_M for c in chosen):
            chosen.append(v)
    return Hand(wrist, direction, float(reach), distance, region, free, chosen)


def lateral_order(vertices: np.ndarray, hand: Hand) -> list[int]:
    """The tips from one side of the hand to the other: along the first principal axis of their spread across the fingers."""
    q = vertices[hand.tips] - hand.wrist
    q = q - np.outer(q @ hand.direction, hand.direction)
    centred = q - q.mean(axis=0)
    axis = np.linalg.svd(centred, full_matrices=False)[2][0] if len(q) > 1 else np.zeros(3)
    return [hand.tips[k] for k in np.argsort(centred @ axis, kind="stable")]


def fused(graph, hand: Hand, a: int, b: int, web: float) -> bool:
    """Whether two tips are one piece above the web: connected within the region where the distance reaches `web` of the
    farther tip's."""
    from scipy.sparse.csgraph import connected_components

    level = web * max(hand.distance[a], hand.distance[b])
    keep = hand.region[hand.distance[hand.region] >= level]
    if a not in set(keep.tolist()) or b not in set(keep.tolist()):
        return False
    sub = graph[keep][:, keep]
    _, labels = connected_components(sub, directed=False)
    where = {int(v): k for k, v in enumerate(keep)}
    return bool(labels[where[a]] == labels[where[b]])


def pair_axis(region: np.ndarray, wrist: np.ndarray, direction: np.ndarray, pa: np.ndarray, pb: np.ndarray, web: float) -> np.ndarray:
    """The two fingers' own direction: the principal axis of the surface within a pair's width of their midline, between the web
    and the tips (refined twice from the hand's direction, which a splayed thumb tilts)."""
    mid = (pa + pb) / 2
    width = max(float(np.linalg.norm(pa - pb)), 1e-3)
    g = direction
    for _ in range(2):
        tip = float((mid - wrist) @ g)
        rel = region - mid
        along = rel @ g
        off = np.linalg.norm(rel - np.outer(along, g), axis=1)
        near = (along >= (web - 1) * tip) & (along <= width) & (off <= width)
        if near.sum() < 10:
            break
        axis = np.linalg.svd(region[near] - region[near].mean(axis=0), full_matrices=False)[2][0]
        g = unit(axis if axis @ direction >= 0 else -axis)
    return g


def valley_slab(vertices: np.ndarray, hand: Hand, a: int, b: int, web: float) -> dict[str, Any] | None:
    """The slab that cuts two fused fingers apart: its centre, its axes (across, along, through the palm) and extents. The
    valley point at each height is the bin across the pair where the hand is thinnest through the palm."""
    wrist = hand.wrist
    pa, pb = vertices[a], vertices[b]
    f = pair_axis(vertices[hand.region], wrist, hand.direction, pa, pb, web)
    across = unit((pa - pb) - ((pa - pb) @ f) * f)
    if not np.any(across):
        return None
    through = np.cross(across, f)
    mid = (pa + pb) / 2
    la, lb = float((pa - wrist) @ f), float((pb - wrist) @ f)
    low, high = web * min(la, lb), min(la, lb)
    half = float((pa - mid) @ across)
    if high <= low or half <= 0:
        return None
    region = vertices[hand.region]
    along = (region - wrist) @ f
    side = (region - mid) @ across
    depth = region @ through
    edges = np.linspace(-half, half, VALLEY_BINS + 1)
    points: list[np.ndarray] = []
    thickest = 0.0
    for k in range(VALLEY_LEVELS):
        lo = low + (high - low) * k / VALLEY_LEVELS
        hi = low + (high - low) * (k + 1) / VALLEY_LEVELS
        band = (along >= lo) & (along < hi) & (side >= -half) & (side <= half)
        if band.sum() < 3:
            continue
        which = np.clip(np.digitize(side[band], edges) - 1, 0, VALLEY_BINS - 1)
        thickness = np.full(VALLEY_BINS, np.nan)
        for bin_ in range(VALLEY_BINS):
            d = depth[band][which == bin_]
            if len(d):
                thickness[bin_] = float(d.max() - d.min())
        thickest = max(thickest, float(np.nanmax(thickness)))
        inner = thickness[1:-1]
        if np.all(np.isnan(inner)):
            continue
        best = 1 + int(np.nanargmin(inner))
        offset = (edges[best] + edges[best + 1]) / 2
        points.append(wrist + f * ((lo + hi) / 2) + across * (float((mid - wrist) @ across) + offset) + through * float((mid - wrist) @ through))
    if len(points) >= 2:
        p = np.asarray(points)
        centre = p.mean(axis=0)
        line = np.linalg.svd(p - centre, full_matrices=False)[2][0]
        line = unit(line if line @ f >= 0 else -line)
    else:
        centre = wrist + f * ((low + high) / 2) + across * float((mid - wrist) @ across) + through * float((mid - wrist) @ through)
        line = f
    if float(line @ f) < 0.5:
        return None
    x = unit(across - (across @ line) * line)
    z = np.cross(x, line)
    start = float((centre - wrist) @ f)
    t0 = (low - start) / float(line @ f)
    t1 = (max(la, lb) + 0.02 - start) / float(line @ f)
    return {
        "centre": centre + line * ((t0 + t1) / 2), "axes": (x, line, z),
        "size": (max(0.001, 0.12 * 2 * half), t1 - t0, max(0.02, 3 * thickest)),
    }


def slab_manifold(slab: dict[str, Any]):
    import manifold3d

    x, y, z = slab["axes"]
    m = np.zeros((3, 4))
    m[:, 0], m[:, 1], m[:, 2], m[:, 3] = x, y, z, slab["centre"]
    return manifold3d.Manifold.cube(list(map(float, slab["size"])), True).transform(m)


def section(vertices: np.ndarray, faces: np.ndarray, origin: np.ndarray, normal: np.ndarray) -> list[np.ndarray]:
    """The closed loops where the plane cuts the mesh, each as ordered points. A crossing point is named by the edge it lies
    on, so neighbouring faces share it exactly; an open chain (a hole in the mesh) is dropped."""
    s = (vertices - origin) @ normal
    s = np.where(s == 0, 1e-15, s)
    above = s[faces] > 0
    crossing = np.flatnonzero(above.any(axis=1) & ~above.all(axis=1))
    links: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for t in crossing:
        tri = faces[t]
        cut = [tuple(sorted((int(tri[i]), int(tri[(i + 1) % 3])))) for i in range(3) if above[t, i] != above[t, (i + 1) % 3]]
        if len(cut) != 2:
            continue
        a, b = cut
        links.setdefault(a, []).append(b)
        links.setdefault(b, []).append(a)

    def point(edge: tuple[int, int]) -> np.ndarray:
        i, j = edge
        w = s[i] / (s[i] - s[j])
        return vertices[i] + w * (vertices[j] - vertices[i])

    loops: list[np.ndarray] = []
    seen: set[tuple[int, int]] = set()
    for start in links:
        if start in seen:
            continue
        chain, previous, current, closed = [start], None, start, False
        seen.add(start)
        while len(links[current]) == 2:
            nxt = links[current][0] if links[current][0] != previous else links[current][1]
            if nxt == start:
                closed = True
                break
            if nxt in seen:
                break
            chain.append(nxt)
            seen.add(nxt)
            previous, current = current, nxt
        if closed and len(chain) >= 3:
            loops.append(np.asarray([point(e) for e in chain]))
    return loops


def shape_of(loop: np.ndarray, normal: np.ndarray) -> tuple[float, float]:
    """(roundness 4πA/P², convexity A / hull area) of one planar loop."""
    from scipy.spatial import ConvexHull

    a = unit(np.cross(normal, [1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.cross(normal, [0.0, 1.0, 0.0]))
    b = np.cross(normal, a)
    p = np.stack([loop @ a, loop @ b], axis=1)
    q = np.roll(p, -1, axis=0)
    area = abs(float(np.sum(p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]))) / 2
    perimeter = float(np.linalg.norm(q - p, axis=1).sum())
    if area <= 0 or perimeter <= 0:
        return 0.0, 0.0
    try:
        hull = float(ConvexHull(p).volume)
    except Exception:
        return 0.0, 0.0
    return 4 * np.pi * area / perimeter ** 2, area / hull if hull > 0 else 0.0


def watertight(faces: np.ndarray) -> bool:
    """Every edge shared by exactly two faces."""
    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    return bool(len(counts) and np.all(counts == 2))


def separate(vertices: np.ndarray, faces: np.ndarray, hand: dict[str, Any], o: Options) -> tuple[dict[str, Any], tuple[np.ndarray, np.ndarray] | None]:
    """One hand: its report, and the cut mesh when the cut was kept."""
    expected = int(hand.get("expected", 5))
    report: dict[str, Any] = {"side": hand["side"], "found": 0, "expected": expected, "cut": False, "roundness": [], "convexity": [], "tips": 0, "reason": None}
    graph = edge_graph(vertices, faces)
    read = read_hand(vertices, graph, hand, o)
    if read is None:
        report["reason"] = "no finger direction"
        return report, None
    report["found"], report["tips"] = len(read.free), len(read.tips)
    if len(read.free) >= expected:
        return report, None
    if len(read.tips) != expected:
        report["reason"] = f"{len(read.tips)} tips found, {expected} expected"
        return report, None
    order = lateral_order(vertices, read)
    pairs = [(a, b) for a, b in zip(order, order[1:]) if fused(graph, read, a, b, o.web)]
    if not pairs:
        report["reason"] = "no fused pair"
        return report, None
    body = as_manifold(vertices, faces)
    if body is None:
        report["reason"] = "not a manifold"
        return report, None
    slabs = [valley_slab(vertices, read, a, b, o.web) for a, b in pairs]
    if any(s is None for s in slabs):
        report["reason"] = "no valley"
        return report, None
    cutter = slab_manifold(slabs[0])
    for s in slabs[1:]:
        cutter = cutter + slab_manifold(s)
    out = (body - cutter).to_mesh()
    v = np.asarray(out.vert_properties, np.float64)[:, :3]
    f = np.asarray(out.tri_verts, np.int64)

    roundness: list[float] = []
    convexity: list[float] = []
    spacing = max(float(np.linalg.norm(vertices[a] - vertices[b])) for a, b in pairs)
    for finger in sorted({x for pair in pairs for x in pair}):
        lines = [s["axes"][1] for s, pair in zip(slabs, pairs) if finger in pair]
        h = unit(np.mean(lines, axis=0))
        tip = vertices[finger]
        length = (float((tip - read.wrist) @ read.direction) * (1 - o.web)) / max(float(h @ read.direction), 1e-6)
        for t in SECTIONS:
            origin = tip - h * length * (1 - t)
            loops = section(v, f, origin, h)
            near = min(loops, key=lambda loop: float(np.linalg.norm(loop.mean(axis=0) - origin)), default=None)
            if near is None or np.linalg.norm(near.mean(axis=0) - origin) > spacing:
                roundness.append(0.0)
                convexity.append(0.0)
                continue
            r, c = shape_of(near, h)
            roundness.append(round(r, 4))
            convexity.append(round(c, 4))
    report["roundness"], report["convexity"] = roundness, convexity

    after = read_hand(v, edge_graph(v, f), hand, o, read.reach)
    count = len(after.free) if after else 0
    if count != expected:
        report["reason"] = f"{count} digits after the cut, {expected} expected"
    elif not watertight(f):
        report["reason"] = "the cut is not watertight"
    elif any(r < o.roundness for r in roundness) or any(c < o.convexity for c in convexity):
        report["reason"] = "a new cross-section is not convex and round"
    else:
        report["found"], report["cut"] = count, True
        return report, (v, f)
    return report, None


def run(job: Job) -> dict:
    params = job.params or {}
    hands = params.get("hands")
    if not isinstance(hands, list):
        raise ValueError("The digits op needs `hands`.")
    for hand in hands:
        if hand.get("side") not in ("l", "r"):
            raise ValueError(f"A hand's side must be 'l' or 'r', not {hand.get('side')!r}.")
        if not isinstance(hand.get("wrist"), list) or len(hand["wrist"]) != 3:
            raise ValueError(f"The {hand['side']} hand has no wrist point.")
    name = params.get("mesh") or (INPUT if INPUT in job.inputs else (job.inputs[0] if job.inputs else None))
    if not name:
        raise ValueError("The digits op needs a body mesh.")
    o = Options.of(params)
    total = len(hands) + 1
    job.progress("reading", 0, total)
    vertices, faces = load_mesh(job.input(name))
    reports = []
    for k, hand in enumerate(hands):
        job.progress(f"hand {hand['side']}", k, total)
        report, cut = separate(vertices, faces, hand, o)
        if cut is not None:
            vertices, faces = cut
        reports.append(report)
    job.progress("checking", len(hands), total)
    closed = watertight(faces)
    manifold = closed and as_manifold(vertices, faces) is not None
    save_glb(job.output(OUTPUT), vertices, faces)
    job.progress("done", total, total)
    return {
        "hands": reports,
        "watertight": closed,
        "manifold": bool(manifold),
        "vertices": int(len(vertices)),
        "faces": int(len(faces)),
        "mesh": OUTPUT,
    }
