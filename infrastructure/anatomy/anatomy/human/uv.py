"""The per-body UV atlas of the peak human engine (docs/peak-human.md Stage 6; no canonical mesh, nothing shared between bodies).

A body's skin is cut into charts from its own geometry: `landmarks` finds the five extremities (head, two hands, two feet) by farthest-point
sampling over the surface and measures each limb from the ring profile around the extremity (the perimeter of the level set of the
geodesic distance: a tube stays flat, the trunk is where it grows), `regions` names the parts of the body from those (limb segments,
trunk, head, with the sides, the inner and outer faces and the sites that matter to skin: elbow, knee, knuckles, sole), `atlas` cuts
each chart into a disc along the seam the region prefers (inner limbs, midline back; a dual minimum spanning tree over the edge cost
leaves the cut where the cost is low, then dangling branches are pruned), flattens it by least-squares conformal maps, splits it
again while its distortion is over the limit, sets every chart to its region's texel density and packs the charts into UDIM tiles.

`atlas_for` keeps the atlas while the faces (the topology) are the same, so a dial edit that only moves vertices keeps its UVs.
`unwrapped` gives the mesh split along the seams for the renderer; `Texels` rasterizes the atlas into per-texel face and barycentrics
(the maps' common input). The numbers are measured: conformal and area distortion by region, texel density by region, seam length.
Y up, +Z the person's front, +X their left, millimetres.
"""
from __future__ import annotations

import hashlib
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, dijkstra, minimum_spanning_tree

import igl

BAND_MM = 10.0
SITES = (
    "scalp", "face", "neck", "chest", "abdomen", "groin", "back_upper", "back_lower", "buttock", "flank",
    "upper_arm", "elbow", "forearm", "hand", "palm", "fingers", "knuckles",
    "thigh", "knee", "shin", "calf", "foot", "sole", "toes", "stray",
)
SITE_ID = {name: i for i, name in enumerate(SITES)}
# texel density weights by site (1 is the base; the face and hands are drawn finer)
DENSITY = {"face": 1.5, "hand": 1.3, "palm": 1.3, "fingers": 1.5, "knuckles": 1.5, "foot": 1.1, "toes": 1.3}


# ---------------------------------------------------------------------------------------------------------------- mesh topology

@dataclass
class Topo:
    edges: np.ndarray        # (E, 2) sorted vertex pairs
    face_edges: np.ndarray   # (F, 3) edge of side k (vertex k to k+1)
    edge_faces: np.ndarray   # (E, 2) the faces either side, -1 for none

    @staticmethod
    def of(faces: np.ndarray) -> "Topo":
        F = faces.astype(np.int64)
        pairs = np.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=1).reshape(-1, 2)
        s = np.sort(pairs, axis=1)
        key = s[:, 0] * (int(F.max()) + 1) + s[:, 1]
        uniq, inverse = np.unique(key, return_inverse=True)
        E = len(uniq)
        edges = np.empty((E, 2), np.int64)
        edges[inverse] = s
        owner = np.repeat(np.arange(len(F)), 3)
        edge_faces = np.full((E, 2), -1, np.int64)
        order = np.argsort(inverse, kind="stable")
        sorted_edge = inverse[order]
        first = np.r_[True, sorted_edge[1:] != sorted_edge[:-1]]
        edge_faces[sorted_edge[first], 0] = owner[order][first]
        second = ~first
        edge_faces[sorted_edge[second], 1] = owner[order][second]  # a non-manifold third face is ignored
        return Topo(edges, inverse.reshape(-1, 3), edge_faces)


def vertex_graph(V: np.ndarray, topo: Topo, n: int | None = None) -> sp.csr_matrix:
    n = len(V) if n is None else n
    e = topo.edges
    L = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1) + 1e-9
    return sp.coo_matrix((np.r_[L, L], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()


def vertex_areas(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    a = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    out = np.zeros(len(V))
    for k in range(3):
        np.add.at(out, F[:, k], a / 3.0)
    return out


def vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    out = np.zeros_like(V)
    for k in range(3):
        np.add.at(out, F[:, k], fn)
    return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-12)


def topology_hash(F: np.ndarray) -> str:
    return hashlib.blake2b(np.ascontiguousarray(F, dtype="<i4").tobytes(), digest_size=12).hexdigest()


# -------------------------------------------------------------------------------------------------------------------- landmarks

@dataclass
class Limb:
    name: str                # head, hand_L, hand_R, foot_L, foot_R
    tip: int                 # the extremity's vertex
    geodesic: np.ndarray     # distance from the tip over the surface (inf off the main component)
    profile: np.ndarray      # ring perimeter (mm) per BAND_MM band from the tip
    end: float               # the limb's reach from the tip (where the trunk begins), mm
    joint: float             # the wrist, the ankle, or the neck's lowest ring, mm from the tip
    centre: np.ndarray       # (bands, 3) ring centroids along the limb (nan past the end)


@dataclass
class Landmarks:
    main: np.ndarray                       # bool per vertex, the largest connected component
    limbs: dict[str, Limb]
    crotch_y: float
    neck_y: float
    stature: float
    numbers: dict[str, float] = field(default_factory=dict)


def _smooth(x: np.ndarray, k: int = 2) -> np.ndarray:
    return np.convolve(np.pad(x, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), mode="valid")


def _first_growth(p: np.ndarray, start: int, factor: float, lo: int = 4, hi: int = 12) -> int | None:
    """The first band from `start` whose ring is `factor` times the largest ring of the bands `hi`..`lo` before it."""
    for i in range(max(start, hi), len(p)):
        if p[i] > factor * p[i - hi:i - lo + 1].max():
            return i
    return None


def landmarks(V: np.ndarray, F: np.ndarray, topo: Topo | None = None) -> Landmarks:
    topo = topo or Topo.of(F)
    n = len(V)
    A = vertex_graph(V, topo)
    count, comp = connected_components(A, directed=False)
    main = comp == np.argmax(np.bincount(comp))
    area = vertex_areas(V, F)
    inside = np.flatnonzero(main)
    root = int(inside[np.argmin(np.linalg.norm(V[inside] - V[inside].mean(axis=0), axis=1))])
    g_root = dijkstra(A, indices=root)
    g_root[~main] = -1.0
    tips: list[int] = []
    nearest = np.full(n, np.inf)
    for k in range(5):
        pick = int(np.argmax(np.where(main, g_root if k == 0 else nearest, -1.0)))
        tips.append(pick)
        nearest = np.minimum(nearest, dijkstra(A, indices=pick))
    order = sorted(tips, key=lambda t: V[t, 1])
    feet, rest = order[:2], order[2:]
    head = max(rest, key=lambda t: V[t, 1])
    hands = [t for t in rest if t != head]
    named = {"head": head}
    for pair, kind in ((hands, "hand"), (feet, "foot")):
        left = max(pair, key=lambda t: V[t, 0])
        named[f"{kind}_L"] = left
        named[f"{kind}_R"] = next(t for t in pair if t != left)
    limbs: dict[str, Limb] = {}
    top = float(V[main, 1].max())
    bottom = float(V[main, 1].min())
    stature = top - bottom
    for name, tip in named.items():
        gd = dijkstra(A, indices=tip)
        gd[~main] = np.inf
        bands = np.minimum((gd // BAND_MM).astype(np.int64), 400)
        bands[~main] = 401
        per = np.bincount(bands, weights=area, minlength=402)[:401] / BAND_MM
        p = _smooth(per)
        if name == "head":
            i = int(np.argmin(p[22:45])) + 22  # the neck: the ring's lowest after the skull
            end = joint = i * BAND_MM
            neck_end = _first_growth(p, i + 1, 1.0, lo=1, hi=3)
            j = next((k for k in range(i + 1, len(p)) if p[k] > 1.6 * p[i]), i + 8)
            end = j * BAND_MM
        elif name.startswith("hand"):
            i = _first_growth(p, 30, 1.25, 4, 12) or int(0.45 * stature / BAND_MM)
            joint = (int(np.argmin(p[12:28])) + 12) * BAND_MM
            end = i * BAND_MM
        else:
            i = _first_growth(p, 55, 1.22, 4, 12) or int(0.55 * stature / BAND_MM)
            joint = (int(np.argmin(p[18:42])) + 18) * BAND_MM
            end = i * BAND_MM
        centre = np.full((len(p), 3), np.nan)
        for b in range(int(end / BAND_MM) + 1):
            sel = bands == b
            if sel.sum() >= 3:
                centre[b] = V[sel].mean(axis=0)
        limbs[name] = Limb(name, int(tip), gd, p, float(end), float(joint), centre)
    leg_ends = [limbs[k].geodesic < limbs[k].end for k in ("foot_L", "foot_R")]
    crotch_y = float(np.mean([V[m, 1].max() for m in leg_ends]))
    h = limbs["head"]
    neck_y = float(V[(h.geodesic >= h.joint) & (h.geodesic < h.end)][:, 1].min()) if np.any((h.geodesic >= h.joint) & (h.geodesic < h.end)) else crotch_y + 0.3 * stature
    numbers = {"stature_mm": stature, "crotch_y_mm": crotch_y, "neck_y_mm": neck_y}
    for k, limb in limbs.items():
        numbers[f"{k}_reach_mm"] = limb.end
        numbers[f"{k}_joint_mm"] = limb.joint
    return Landmarks(main, limbs, crotch_y, neck_y, stature, numbers)


# ---------------------------------------------------------------------------------------------------------------------- regions

def _centre_at(limb: Limb, s: np.ndarray) -> np.ndarray:
    bands = np.arange(len(limb.centre))
    ok = ~np.isnan(limb.centre[:, 0])
    pos = s / BAND_MM
    return np.stack([np.interp(pos, bands[ok], limb.centre[ok, k]) for k in range(3)], axis=1)


@dataclass
class Regions:
    site: np.ndarray        # (V,) site id (SITES)
    side: np.ndarray        # (V,) +1 the person's left, -1 right, 0 midline
    part: np.ndarray        # (V,) chart family id (PARTS)
    inner: np.ndarray       # (V,) +1 faces the body's midline (the limb's inner side), -1 outer, 0 neither
    radial: np.ndarray      # (V, 3) unit vector from the limb's centreline to the vertex (zero off limbs)
    axial: np.ndarray       # (V,) mm along the limb from the extremity (nan off limbs)
    limb: np.ndarray        # (V,) index into LIMBS, -1 trunk
    tangent: np.ndarray     # (V, 3) unit direction of the limb's centreline toward the trunk (zero off limbs)
    reach: np.ndarray       # (V,) the vertex's limb's reach in mm (nan off limbs)
    radius: np.ndarray      # (V,) distance from the limb's centreline in mm (0 off limbs)


LIMBS = ("head", "hand_L", "hand_R", "foot_L", "foot_R")
PARTS = ("trunk", "head", "neck", "hand", "forearm", "upper_arm", "foot", "shin", "thigh", "stray")
PART_ID = {n: i for i, n in enumerate(PARTS)}


def inner_direction(tangent: np.ndarray, side: int | np.ndarray) -> np.ndarray:
    """Per limb vertex the unit vector, in the plane across the limb, that points most toward the body's midline (-X for the left limb)."""
    v = np.zeros_like(tangent)
    v[:, 0] = -np.asarray(side, float)
    e = v - (tangent * v).sum(axis=1, keepdims=True) * tangent
    return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)


def regions(V: np.ndarray, F: np.ndarray, lm: Landmarks) -> Regions:
    n = len(V)
    nrm = vertex_normals(V, F)
    site = np.full(n, SITE_ID["stray"])
    side = np.zeros(n, np.int8)
    part = np.full(n, PART_ID["stray"])
    inner = np.zeros(n, np.int8)
    radial = np.zeros((n, 3))
    axial = np.full(n, np.nan)
    limb = np.full(n, -1)
    tangent = np.zeros((n, 3))
    reach = np.full(n, np.nan)
    radius = np.zeros(n)
    main = lm.main
    site[main], part[main] = SITE_ID["abdomen"], PART_ID["trunk"]
    side[main] = np.where(V[main, 0] > 0, 1, -1)
    # trunk first (everything on the main component), then the limbs take their vertices
    u = (V[:, 1] - lm.crotch_y) / max(lm.neck_y - lm.crotch_y, 1.0)
    front = nrm[:, 2] > 0
    flank = np.abs(nrm[:, 2]) < 0.35
    t = np.where(front, np.where(u > 0.62, SITE_ID["chest"], np.where(u > 0.12, SITE_ID["abdomen"], SITE_ID["groin"])),
                 np.where(u > 0.55, SITE_ID["back_upper"], np.where(u > 0.25, SITE_ID["back_lower"], SITE_ID["buttock"])))
    t = np.where(flank & (u > 0.1) & (u < 0.8), SITE_ID["flank"], t)
    site[main] = t[main]
    for name in ("hand_L", "hand_R", "foot_L", "foot_R"):
        L = lm.limbs[name]
        sel = main & (L.geodesic < L.end)
        kind = name.split("_")[0]
        sd = 1 if name.endswith("_L") else -1
        s = L.geodesic[sel]
        mid = L.end - 0.0
        # segments: tip..joint hand/foot, joint..half upper/lower, half..end (the proximal)
        half = L.joint + 0.5 * (L.end - L.joint)
        seg = np.where(s < L.joint, 0, np.where(s < half, 1, 2))
        pname = {"hand": ("hand", "forearm", "upper_arm"), "foot": ("foot", "shin", "thigh")}[kind]
        part[sel] = np.array([PART_ID[x] for x in pname])[seg]
        side[sel] = sd
        limb[sel] = LIMBS.index(name)
        axial[sel] = s
        c = _centre_at(L, s)
        r = V[sel] - c
        radius[sel] = np.linalg.norm(r, axis=1)
        r /= np.linalg.norm(r, axis=1, keepdims=True) + 1e-9
        radial[sel] = r
        t = _centre_at(L, np.minimum(s + 15.0, L.end)) - _centre_at(L, np.maximum(s - 15.0, 0.0))
        tangent[sel] = t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-9)
        reach[sel] = L.end
        medial = (r * inner_direction(tangent[sel], sd)).sum(axis=1)  # +X the person's left, so the left limb's inner side faces -X
        ins = np.where(medial > 0.5, 1, np.where(medial < -0.5, -1, 0))
        inner[sel] = ins
        out = np.empty(len(s), np.int64)
        if kind == "hand":
            tipl = L.joint  # the hand's length
            dorsal = ins <= 0
            out[:] = np.where(s < 0.30 * tipl, SITE_ID["fingers"], np.where((s < 0.5 * tipl) & dorsal & (r[:, 1] > -0.2), SITE_ID["knuckles"], np.where(ins > 0, SITE_ID["palm"], SITE_ID["hand"])))
            out[s >= tipl] = np.where(np.abs(s[s >= tipl] - (half + 0.0 - 0.5 * (half - L.joint))) < 0, SITE_ID["forearm"], SITE_ID["forearm"])
            elbow = np.abs(s - half) < 28.0
            out[(s >= tipl) & (s >= half)] = SITE_ID["upper_arm"]
            out[(s >= tipl) & (s < half)] = SITE_ID["forearm"]
            out[elbow & (r[:, 2] < 0.0)] = SITE_ID["elbow"]
        else:
            out[:] = np.where(s < 0.28 * L.joint, SITE_ID["toes"], np.where(r[:, 1] < -0.55, SITE_ID["sole"], SITE_ID["foot"]))
            above = s >= L.joint
            knee = (np.abs(s - half) < 38.0) & (r[:, 2] > 0.2)
            out[above & (s < half)] = np.where(r[above & (s < half), 2] < -0.2, SITE_ID["calf"], SITE_ID["shin"])
            out[above & (s >= half)] = SITE_ID["thigh"]
            out[knee & above] = SITE_ID["knee"]
        site[sel] = out
    h = lm.limbs["head"]
    s = h.geodesic
    in_head = main & (s < h.joint) & (part == PART_ID["trunk"])
    in_neck = main & (s >= h.joint) & (s < h.end) & (part == PART_ID["trunk"])
    part[in_head], part[in_neck] = PART_ID["head"], PART_ID["neck"]
    limb[in_head | in_neck] = 0
    axial[in_head | in_neck] = s[in_head | in_neck]
    c = _centre_at(h, np.minimum(s[in_head | in_neck], h.end))
    r = V[in_head | in_neck] - c
    radius[in_head | in_neck] = np.linalg.norm(r, axis=1)
    radial[in_head | in_neck] = r / (np.linalg.norm(r, axis=1, keepdims=True) + 1e-9)
    site[in_head] = np.where(nrm[in_head, 2] > 0.15, SITE_ID["face"], SITE_ID["scalp"])
    site[in_neck] = SITE_ID["neck"]
    side[in_head | in_neck] = 0
    tangent[in_head | in_neck] = np.array([0.0, 1.0, 0.0])
    reach[in_head | in_neck] = h.end
    return Regions(site, side, part, inner, radial, axial, limb, tangent, reach, radius)


# --------------------------------------------------------------------------------------------------------------------- charts

@dataclass
class Chart:
    faces: np.ndarray        # (f,) face indices of the body mesh
    part: int
    site: int
    side: int
    uv: np.ndarray | None = None       # (f, 3, 2) in mm of the chart's own plane, then in tile units
    tile: int = 0
    stretch: float = 1.0


def _components_of_faces(faces: np.ndarray, topo: Topo, mask_faces: np.ndarray) -> list[np.ndarray]:
    ef = topo.edge_faces
    ok = (ef[:, 0] >= 0) & (ef[:, 1] >= 0) & mask_faces[ef[:, 0]] & mask_faces[ef[:, 1]]
    nf = len(faces)
    G = sp.coo_matrix((np.ones(ok.sum()), (ef[ok, 0], ef[ok, 1])), shape=(nf, nf))
    k, lab = connected_components(G, directed=False)
    idx = np.flatnonzero(mask_faces)
    out = []
    for c in np.unique(lab[idx]):
        out.append(idx[lab[idx] == c])
    return out


def _seam_preference(V: np.ndarray, nrm: np.ndarray, R: Regions, part: int, vertices: np.ndarray, side: int) -> np.ndarray:
    """0..1 per vertex: how much a seam wants to run here (the inner side of a limb, the midline of the back)."""
    if PARTS[part] in ("hand", "forearm", "upper_arm", "foot", "shin", "thigh"):
        medial = (R.radial[vertices] * inner_direction(R.tangent[vertices], side)).sum(axis=1)
        ang = np.arccos(np.clip(medial, -1.0, 1.0))
        return np.exp(-0.5 * (ang / 0.45) ** 2)
    x = V[vertices, 0]
    back = np.clip(-nrm[vertices, 2], 0.0, 1.0)
    return np.exp(-0.5 * (x / 14.0) ** 2) * back ** 0.5


def _cut_edges(V: np.ndarray, F: np.ndarray, pref: np.ndarray) -> np.ndarray:
    """The chart's cut graph as a bool per local edge (True = cut): boundary edges plus the connecting seams and handle loops, found as
    the complement of a dual minimum spanning tree whose edge cost is high where a seam is wanted, then pruned of dangling branches."""
    topo = Topo.of(F)
    nf = len(F)
    ef = topo.edge_faces
    interior = (ef[:, 0] >= 0) & (ef[:, 1] >= 0)
    e = topo.edges
    length = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)
    cost = (1.0 + 30.0 * 0.5 * (pref[e[:, 0]] + pref[e[:, 1]])) * (length + 1e-6)
    ii = np.flatnonzero(interior)
    G = sp.coo_matrix((cost[ii], (ef[ii, 0], ef[ii, 1])), shape=(nf, nf)).tocsr()
    T = minimum_spanning_tree(G).tocoo()
    crossed = np.zeros(len(e), bool)
    lookup = {}
    # map the tree's face pairs back to edges
    a, b = np.minimum(T.row, T.col), np.maximum(T.row, T.col)
    key = a.astype(np.int64) * nf + b
    fa, fb = np.minimum(ef[ii, 0], ef[ii, 1]), np.maximum(ef[ii, 0], ef[ii, 1])
    ekey = fa.astype(np.int64) * nf + fb
    order = np.argsort(ekey)
    pos = np.searchsorted(ekey[order], key)
    crossed[ii[order[pos]]] = True
    cut = ~crossed
    # prune: cut edges whose vertex has no other cut edge and is not on a boundary
    boundary_vertex = np.zeros(len(V), bool)
    be = np.flatnonzero(~interior)
    boundary_vertex[e[be].ravel()] = True
    deg = np.bincount(e[cut].ravel(), minlength=len(V))
    adj: dict[int, list[int]] = {}
    ci = np.flatnonzero(cut)
    for k in ci:
        adj.setdefault(int(e[k, 0]), []).append(int(k))
        adj.setdefault(int(e[k, 1]), []).append(int(k))
    alive = cut.copy()
    queue = deque(int(v) for v in np.flatnonzero((deg == 1) & ~boundary_vertex))
    while queue:
        v = queue.popleft()
        if boundary_vertex[v] or deg[v] != 1:
            continue
        for k in adj.get(v, ()):
            if alive[k]:
                alive[k] = False
                u = int(e[k, 0] if e[k, 1] == v else e[k, 1])
                deg[v] -= 1
                deg[u] -= 1
                if deg[u] == 1 and not boundary_vertex[u]:
                    queue.append(u)
                break
    return alive | ~interior


def _open_up(F: np.ndarray, topo: Topo, cut: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The mesh cut along `cut`: (faces over the new vertices, origin vertex of each new vertex)."""
    nf = len(F)
    corner = np.arange(nf * 3).reshape(nf, 3)
    ef = topo.edge_faces
    keep = np.flatnonzero(~cut & (ef[:, 0] >= 0) & (ef[:, 1] >= 0))
    rows, cols = [], []
    for k in keep:
        pass
    e = topo.edges
    f0, f1 = ef[keep, 0], ef[keep, 1]
    for vi in (0, 1):
        v = e[keep, vi]
        c0 = np.empty(len(keep), np.int64)
        c1 = np.empty(len(keep), np.int64)
        for f, c in ((f0, c0), (f1, c1)):
            m = F[f] == v[:, None]
            c[:] = corner[f, np.argmax(m, axis=1)]
        rows.append(c0)
        cols.append(c1)
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    G = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(nf * 3, nf * 3))
    k, lab = connected_components(G, directed=False)
    nv = lab.reshape(nf, 3)
    origin = np.empty(k, np.int64)
    origin[lab] = F.ravel()
    return nv, origin


def _flatten(V: np.ndarray, F: np.ndarray) -> np.ndarray | None:
    """Least-squares conformal map of a disc (mm). None when the chart is not a single disc."""
    loops = igl.boundary_loop_all(F)
    if len(loops) != 1:
        return None
    loop = np.asarray(loops[0])
    P = V[loop]
    a = int(np.argmax(np.linalg.norm(P - P[0], axis=1)))
    b = int(np.argmax(np.linalg.norm(P - P[a], axis=1)))
    a = int(np.argmax(np.linalg.norm(P - P[b], axis=1)))
    pa, pb = loop[a], loop[b]
    d = float(np.linalg.norm(V[pa] - V[pb]))
    if d < 1e-6:
        return None
    uv, _ = igl.lscm(V, F.astype(np.int64), np.array([pa, pb]), np.array([[0.0, 0.0], [d, 0.0]]))
    return uv if np.all(np.isfinite(uv)) else None


def distortion(P3: np.ndarray, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per triangle (3D corners (f,3,3), plane corners (f,3,2)): area ratio uv/3D, conformal ratio sigma1/sigma2, signed (+1 kept orientation)."""
    e1, e2 = P3[:, 1] - P3[:, 0], P3[:, 2] - P3[:, 0]
    l1 = np.linalg.norm(e1, axis=1) + 1e-12
    x = e1 / l1[:, None]
    n = np.cross(e1, e2)
    area3 = 0.5 * np.linalg.norm(n, axis=1) + 1e-12
    y = np.cross(n / (2 * area3)[:, None], x)
    q = np.stack([np.einsum("ij,ij->i", e1, x), np.einsum("ij,ij->i", e2, x)], axis=1), np.stack([np.zeros(len(e1)), np.einsum("ij,ij->i", e2, y)], axis=1)
    # reference triangle (0,0), (l1, 0), (q20, q21); uv triangle u0,u1,u2
    q20, q21 = q[0][:, 1], q[1][:, 1]
    d1, d2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    # Jacobian J maps reference edges to uv edges: [d1 d2] = J [[l1, q20],[0, q21]]
    inv = np.zeros((len(e1), 2, 2))
    q21 = np.where(np.abs(q21) < 1e-9, 1e-9, q21)
    inv[:, 0, 0] = 1.0 / l1
    inv[:, 0, 1] = -q20 / (l1 * q21)
    inv[:, 1, 1] = 1.0 / q21
    D = np.stack([d1, d2], axis=2)  # (f, 2, 2) columns
    J = D @ inv
    a, b, c, d = J[:, 0, 0], J[:, 0, 1], J[:, 1, 0], J[:, 1, 1]
    det = a * d - b * c
    E, G, Fm = a * a + c * c, b * b + d * d, a * b + c * d
    mean = 0.5 * (E + G)
    diff = np.sqrt(np.maximum(0.25 * (E - G) ** 2 + Fm ** 2, 0.0))
    s1, s2 = np.sqrt(np.maximum(mean + diff, 1e-24)), np.sqrt(np.maximum(mean - diff, 1e-24))
    return np.abs(det), s1 / s2, np.sign(det)


def _chart_stats(P3, uv):
    area_ratio, conf, sign = distortion(P3, uv)
    return area_ratio, conf, sign


def _rotate_min_box(uv: np.ndarray, weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotates chart points to the smallest bounding box (angle search 0..90 degrees); returns the rotated points (origin at the box corner)."""
    flat = uv.reshape(-1, 2)
    best, best_a = None, 0.0
    for deg in np.arange(0.0, 90.0, 3.0):
        a = math.radians(deg)
        R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        r = flat @ R.T
        ext = r.max(axis=0) - r.min(axis=0)
        if best is None or ext[0] * ext[1] < best:
            best, best_a = ext[0] * ext[1], a
    R = np.array([[math.cos(best_a), -math.sin(best_a)], [math.sin(best_a), math.cos(best_a)]])
    r = flat @ R.T
    r = r - r.min(axis=0)
    if r[:, 0].max() < r[:, 1].max():
        r = np.stack([r[:, 1], r[:, 0].max() - r[:, 0]], axis=1)  # a quarter turn, not a mirror
    return r.reshape(uv.shape), r.max(axis=0)


@dataclass
class Atlas:
    topology: str
    uv: np.ndarray                  # (F, 3, 2) tile-offset UV: u = tile index + u in 0..1 (UDIM 1001 + tile), v 0..1
    face_tile: np.ndarray           # (F,)
    face_chart: np.ndarray          # (F,) chart index (-1 never)
    face_site: np.ndarray           # (F,) SITES index
    face_side: np.ndarray           # (F,)
    chart_part: list[str]
    tiles: int
    tile_mm: float
    numbers: dict[str, float] = field(default_factory=dict)
    by_site: dict[str, dict[str, float]] = field(default_factory=dict)
    seam_edges: np.ndarray | None = None   # (k, 2) vertex pairs of the seams

    def udim(self, tile: int) -> int:
        return 1001 + tile


def _split(P: np.ndarray, faces_idx: np.ndarray, F: np.ndarray, V: np.ndarray, nrm: np.ndarray) -> list[np.ndarray]:
    cen = V[F[faces_idx]].mean(axis=1)
    c0 = cen.mean(axis=0)
    w, vec = np.linalg.eigh(np.cov((cen - c0).T))
    axis = vec[:, -1] if w[-1] > 2.2 * w[-2] else np.array([0.0, 0.0, 1.0]) if w[-2] > 0 and abs(vec[2, -1]) < 0.9 else vec[:, -1]
    side = (cen - c0) @ axis > 0
    return [faces_idx[side], faces_idx[~side]]


def _smooth_labels(topo: Topo, key: np.ndarray, rounds: int = 6) -> np.ndarray:
    """A face whose neighbours across at least two edges agree on another label takes it (the label boundaries of a noisy surface lose their teeth)."""
    key = key.copy()
    nf = len(key)
    nb = np.full((nf, 3), -1, np.int64)
    ef = topo.edge_faces
    for k in range(3):
        e = topo.face_edges[:, k]
        a, b = ef[e, 0], ef[e, 1]
        me = np.arange(nf)
        nb[:, k] = np.where(a == me, b, a)
    for _ in range(rounds):
        n = np.where(nb >= 0, key[np.maximum(nb, 0)], -1)
        same01, same02, same12 = n[:, 0] == n[:, 1], n[:, 0] == n[:, 2], n[:, 1] == n[:, 2]
        vote = np.where(same01 | same02, n[:, 0], np.where(same12, n[:, 1], -1))
        change = (vote >= 0) & (vote != key)
        if not change.any():
            break
        key = np.where(change, vote, key)
    return key


def _absorb_islands(topo: Topo, key: np.ndarray, size: int, rounds: int = 4) -> np.ndarray:
    """Connected groups of faces under `size` take the label of the neighbour they share the most edges with."""
    key = key.copy()
    ef = topo.edge_faces
    inner = (ef[:, 0] >= 0) & (ef[:, 1] >= 0)
    for _ in range(rounds):
        a, b = ef[inner, 0], ef[inner, 1]
        same = key[a] == key[b]
        nf = len(key)
        G = sp.coo_matrix((np.ones(same.sum()), (a[same], b[same])), shape=(nf, nf))
        k, comp = connected_components(G, directed=False)
        sizes = np.bincount(comp)
        small = sizes[comp] < size
        if not small.any():
            break
        cross = ~same & (small[a] | small[b])
        # for each small face the label across each crossing edge; vote per component
        votes: dict[int, dict[int, int]] = {}
        for x, y in zip(a[cross], b[cross]):
            for me, other in ((x, y), (y, x)):
                if small[me] and key[other] != key[me]:
                    d = votes.setdefault(int(comp[me]), {})
                    d[int(key[other])] = d.get(int(key[other]), 0) + 1
        for c, d in votes.items():
            key[comp == c] = max(d, key=d.get)
    return key


def build_atlas(V: np.ndarray, F: np.ndarray, *, tile_mm: float = 1000.0, tile_px: int = 4096, margin_px: int = 16, conformal_max: float = 1.6, area_max: float = 3.0,
                min_faces: int = 800, max_depth: int = 4, island_faces: int = 300, density: Mapping[str, float] | None = None) -> tuple[Atlas, Regions, Landmarks]:
    """The atlas of one body. `tile_mm` is how many millimetres a unit of UV is across at density 1 (the maps' resolution comes from
    the bake: a 4096 map of a 1000 mm tile is 0.24 mm a texel); `conformal_max` and `area_max` are the distortion limits a chart is
    split above (p95 of sigma1/sigma2, and of the area ratio's spread around its median)."""
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    topo = Topo.of(F)
    lm = landmarks(V, F, topo)
    R = regions(V, F, lm)
    nrm = vertex_normals(V, F)
    dens = {**DENSITY, **(density or {})}
    nf = len(F)
    face_part = np.empty(nf, np.int64)
    face_site = np.empty(nf, np.int64)
    face_side = np.empty(nf, np.int8)
    for src, dst in ((R.part, face_part), (R.site, face_site), (R.side, face_side)):
        a, b, c = src[F[:, 0]], src[F[:, 1]], src[F[:, 2]]
        dst[:] = np.where(a == b, a, np.where(a == c, a, np.where(b == c, b, a)))
    queue: list[tuple[np.ndarray, int]] = []
    face_side = np.where(np.isin(face_part, [PART_ID["trunk"], PART_ID["head"], PART_ID["neck"]]), 0, face_side)
    key = face_part * 3 + (face_side + 1)
    key = _absorb_islands(topo, _smooth_labels(topo, key), island_faces)
    for kv in np.unique(key):
        for comp in _components_of_faces(F, topo, key == kv):
            queue.append((comp, 0))
    charts: list[Chart] = []
    seams: list[np.ndarray] = []
    while queue:
        fi, depth = queue.pop()
        part, side = int(key[fi[0]]) // 3, int(key[fi[0]]) % 3 - 1
        sub = F[fi]
        used, local = np.unique(sub, return_inverse=True)
        lf = local.reshape(-1, 3)
        lv = V[used]
        ltopo = Topo.of(lf)
        closed = not np.any((ltopo.edge_faces < 0).any(axis=1))
        tiny = len(fi) < 8
        result = None
        if not closed and not tiny:
            pref = _seam_preference(V, nrm, R, part, used, side)
            cut = _cut_edges(lv, lf, pref)
            nf2, origin = _open_up(lf, ltopo, cut)
            uvv = _flatten(lv[origin], nf2)
            if uvv is not None:
                uvf = uvv[nf2]
                area_ratio, conf, sign = _chart_stats(lv[lf], uvf)
                if (sign < 0).mean() > 0.5:
                    uvf = uvf * np.array([1.0, -1.0])
                    sign = -sign
                flips = float((sign < 0).mean())
                spread = area_ratio / (np.median(area_ratio) + 1e-12)
                p95c = float(np.percentile(conf, 95))
                p95a = float(np.percentile(np.maximum(spread, 1.0 / np.maximum(spread, 1e-9)), 95))
                site_now = int(np.bincount(face_site[fi]).argmax())
                P3 = lv[lf]
                a3 = 0.5 * np.linalg.norm(np.cross(P3[:, 1] - P3[:, 0], P3[:, 2] - P3[:, 0]), axis=1)
                d = 0.5 * np.abs((uvf[:, 1, 0] - uvf[:, 0, 0]) * (uvf[:, 2, 1] - uvf[:, 0, 1]) - (uvf[:, 1, 1] - uvf[:, 0, 1]) * (uvf[:, 2, 0] - uvf[:, 0, 0]))
                grown = uvf * math.sqrt(a3.sum() / max(d.sum(), 1e-12)) * dens.get(SITES[site_now], 1.0) / tile_mm
                too_big = float(_rotate_min_box(grown, a3)[1].max()) + 2.0 * margin_px / tile_px > 0.98
                if too_big:
                    p95c = max(p95c, 1e9)
                result = (uvf, p95c, p95a, flips, ltopo, cut, used)
        bad = result is None or result[1] > conformal_max or result[2] > area_max or result[3] > 0.002
        if bad and depth < max_depth and len(fi) >= 2 * min_faces or (result is None and len(fi) >= 16 and depth < max_depth + 3):
            parts = _split(V, fi, F, V, nrm)
            for half in parts:
                if len(half) == 0:
                    continue
                m = np.zeros(nf, bool)
                m[half] = True
                for comp in _components_of_faces(F, topo, m):
                    queue.append((comp, depth + 1))
            continue
        if result is None:
            uvf = np.zeros((len(fi), 3, 2))  # a tiny or hopeless chart: planar projection onto its best plane
            P = V[sub] - V[sub].reshape(-1, 3).mean(axis=0)
            w, vec = np.linalg.eigh(np.cov(P.reshape(-1, 3).T))
            uvf = P @ vec[:, 1:][:, ::-1]
        else:
            uvf = result[0]
            seam_e = ltopo.edges[result[5] & (ltopo.edge_faces[:, 1] >= 0)]
            seams.append(used[seam_e])
        site = int(np.bincount(face_site[fi]).argmax())
        charts.append(Chart(fi, part, site, side, uvf))
    # texel density, rotation and packing
    tile_units = 1.0
    margin = margin_px / tile_px
    rects = []
    for ci, ch in enumerate(charts):
        P3 = V[F[ch.faces]]
        a3 = 0.5 * np.linalg.norm(np.cross(P3[:, 1] - P3[:, 0], P3[:, 2] - P3[:, 0]), axis=1)
        e1, e2 = ch.uv[:, 1] - ch.uv[:, 0], ch.uv[:, 2] - ch.uv[:, 0]
        d = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) * 0.5
        scale = math.sqrt(a3.sum() / max(d.sum(), 1e-12))  # uv in mm -> area-true
        w = dens.get(SITES[ch.site], 1.0)
        ch.uv = ch.uv * scale * w / tile_mm
        rot, ext = _rotate_min_box(ch.uv, a3)
        ch.uv = rot
        rects.append(ext)
    order = sorted(range(len(charts)), key=lambda i: -rects[i][1])
    tiles: list[list[float]] = []  # per tile the shelves [y0, height, x_used]
    place = {}
    for i in order:
        w, h = rects[i][0] + 2 * margin, rects[i][1] + 2 * margin
        if w > tile_units or h > tile_units:
            raise ValueError(f"A chart of {SITES[charts[i].site]} ({PARTS[charts[i].part]}) is {w:.2f} x {h:.2f} tiles: raise tile_mm or split it")
        done = False
        for t, shelves in enumerate(tiles):
            for sh in shelves:
                if sh[1] >= h and sh[2] + w <= tile_units:
                    place[i] = (t, sh[2] + margin, sh[0] + margin)
                    sh[2] += w
                    done = True
                    break
            if done:
                break
            top = shelves[-1][0] + shelves[-1][1] if shelves else 0.0
            if top + h <= tile_units:
                shelves.append([top, h, w])
                place[i] = (t, margin, top + margin)
                done = True
                break
        if not done:
            tiles.append([[0.0, h, w]])
            place[i] = (len(tiles) - 1, margin, margin)
    uv = np.zeros((nf, 3, 2), np.float64)
    face_tile = np.zeros(nf, np.int32)
    face_chart = np.full(nf, -1, np.int32)
    for i, ch in enumerate(charts):
        t, ox, oy = place[i]
        ch.tile = t
        uv[ch.faces] = ch.uv + np.array([ox, oy]) + np.array([t, 0.0])
        face_tile[ch.faces] = t
        face_chart[ch.faces] = i
    atlas = Atlas(topology_hash(F), uv.astype(np.float32), face_tile, face_chart, face_site, face_side, [PARTS[c.part] for c in charts], len(tiles), tile_mm)
    measure(atlas, V, F, tile_px)
    seam = np.concatenate(seams) if seams else np.zeros((0, 2), np.int64)
    atlas.seam_edges = seam
    atlas.numbers["seam_mm"] = float(np.linalg.norm(V[seam[:, 0]] - V[seam[:, 1]], axis=1).sum()) if len(seam) else 0.0
    return atlas, R, lm


def measure(atlas: Atlas, V: np.ndarray, F: np.ndarray, tile_px: int = 4096) -> None:
    """Fills `numbers` and `by_site`: per site the conformal ratio, the area-ratio spread and the texel density (texels per mm at tile_px)."""
    P3 = V[F]
    uv_mm = (atlas.uv - np.array([atlas.face_tile, np.zeros(len(F))]).T[:, None, :]) * atlas.tile_mm
    area_ratio, conf, sign = distortion(P3, uv_mm.astype(np.float64))
    a3 = 0.5 * np.linalg.norm(np.cross(P3[:, 1] - P3[:, 0], P3[:, 2] - P3[:, 0]), axis=1)
    degenerate = a3 < 1e-4  # slivers of the marching-cubes surface: no area to measure
    conf = np.clip(np.where(degenerate, 1.0, conf), 1.0, 1e3)
    area_ratio = np.where(degenerate, np.median(area_ratio), area_ratio)
    sign = np.where(degenerate, 1.0, sign)
    a3 = np.maximum(a3, 1e-9)
    texels_per_mm = np.sqrt(area_ratio) * tile_px / atlas.tile_mm
    weight = a3 / a3.sum()
    atlas.numbers.update({
        "charts": float(len(atlas.chart_part)), "degenerate_faces": float(degenerate.sum()), "tiles": float(atlas.tiles),
        "conformal_mean": float((conf * weight).sum()), "conformal_p95": float(np.percentile(conf, 95)), "conformal_p99": float(np.percentile(conf, 99)), "stretched_share": float((conf > 2.0).mean()),
        "flipped_share": float((sign < 0).mean()),
        "texels_per_mm_mean": float((texels_per_mm * weight).sum()),
        "coverage": float(((a3 * texels_per_mm ** 2).sum() / tile_px ** 2) / max(atlas.tiles, 1) * 0 + (np.sqrt(area_ratio) ** 2 * a3).sum() / (atlas.tiles * atlas.tile_mm ** 2)),
    })
    for sid in np.unique(atlas.face_site):
        m = atlas.face_site == sid
        w = a3[m] / a3[m].sum()
        atlas.by_site[SITES[sid]] = {
            "area_mm2": float(a3[m].sum()), "conformal_mean": float((conf[m] * w).sum()), "conformal_p95": float(np.percentile(conf[m], 95)),
            "texels_per_mm": float((texels_per_mm[m] * w).sum()), "texels_per_mm_p5": float(np.percentile(texels_per_mm[m], 5)),
            "texels_per_mm_p95": float(np.percentile(texels_per_mm[m], 95)),
        }


def atlas_for(V: np.ndarray, F: np.ndarray, previous: Atlas | None = None, **kw) -> Atlas:
    """The atlas for this mesh: `previous` when the faces are the same (a dial edit that only moved vertices), else a new one."""
    if previous is not None and previous.topology == topology_hash(F):
        return previous
    return build_atlas(V, F, **kw)[0]


def unwrapped(V: np.ndarray, F: np.ndarray, atlas: Atlas) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The mesh split along the seams: (vertices, faces, uv per vertex in UDIM-offset units, origin vertex of each new vertex)."""
    uv = atlas.uv.reshape(-1, 2).astype(np.float64)
    corner_v = F.reshape(-1)
    key = np.stack([corner_v.astype(np.float64), np.round(uv[:, 0] * 2 ** 20), np.round(uv[:, 1] * 2 ** 20)], axis=1)
    uniq, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    return V[corner_v[first]], inverse.reshape(-1, 3).astype(np.int64), uv[first], corner_v[first]


# --------------------------------------------------------------------------------------------------------------------- texels

@dataclass
class Texels:
    """The atlas rasterized to `size` pixels a tile: for each texel of each tile the face (-1 empty) and its barycentrics."""
    size: int
    face: np.ndarray        # (tiles, size, size) int32
    bary: np.ndarray        # (tiles, size, size, 3) float32

    def attribute(self, values: np.ndarray, faces: np.ndarray) -> np.ndarray:
        """Interpolates per-vertex `values` (V, k) over the texels; empty texels are zero."""
        out = np.zeros(self.face.shape + (values.shape[1],), np.float32)
        ok = self.face >= 0
        f = self.face[ok]
        corner = values[faces[f]]
        out[ok] = np.einsum("nc,nck->nk", self.bary[ok], corner)
        return out


def rasterize(atlas: Atlas, size: int = 1024, window: tuple[int, float, float, float, float] | None = None) -> Texels:
    """Texel centres to faces by the triangles' bounding boxes (the UV charts do not overlap, so no depth test). `window` = (tile, u0, v0,
    u1, v1) in tile units rasterizes only that part of one tile, `size` texels across its u extent (a patch at a finer density than the
    tile's: the window is one `tile` entry, `h` follows from its aspect)."""
    F = len(atlas.uv)
    uv = atlas.uv.astype(np.float64)
    offset = np.stack([atlas.face_tile.astype(np.float64), np.zeros(F)], axis=1)[:, None, :]
    if window is None:
        tiles, w_px, h_px, scale, origin = atlas.tiles, size, size, float(size), np.zeros(2)
        keep = np.arange(F)
    else:
        tile, u0, v0, u1, v1 = window
        tiles, w_px, scale, origin = 1, size, size / (u1 - u0), np.array([u0, v0])
        h_px = int(round((v1 - v0) * scale))
        local = uv - offset
        inside = (atlas.face_tile == tile) & (local[:, :, 0].max(axis=1) >= u0) & (local[:, :, 0].min(axis=1) <= u1) & (local[:, :, 1].max(axis=1) >= v0) & (local[:, :, 1].min(axis=1) <= v1)
        keep = np.flatnonzero(inside)
    face = np.full((tiles, h_px, w_px), -1, np.int32)
    bary = np.zeros((tiles, h_px, w_px, 3), np.float32)
    px_all = np.zeros((F, 3, 2))
    px_all[keep] = ((uv - offset)[keep] - origin) * scale
    px = px_all
    tile_of = atlas.face_tile if window is None else np.zeros(F, np.int32)
    lo = np.floor(px.min(axis=1) - 0.5).astype(np.int64)
    hi = np.ceil(px.max(axis=1) + 0.5).astype(np.int64)
    ext = hi - lo + 1
    def fill(idx: np.ndarray) -> None:
        order = idx[np.argsort(ext[idx].max(axis=1), kind="stable")]
        i = 0
        while i < len(order):
            ex0 = int(ext[order[i]].max())
            j = i + 1
            while j < len(order) and (j - i + 1) * max(int(ext[order[j]].max()), 1) ** 2 <= 3_000_000:
                j += 1
            sel = order[i:j]
            i = j
            e = int(ext[sel].max())
            g = np.arange(e)
            x = lo[sel, 0][:, None, None] + g[None, None, :]
            y = lo[sel, 1][:, None, None] + g[None, :, None]
            cx, cy = x + 0.5, y + 0.5
            a, b, d = px[sel, 0], px[sel, 1], px[sel, 2]
            den = (b[:, 1] - d[:, 1]) * (a[:, 0] - d[:, 0]) + (d[:, 0] - b[:, 0]) * (a[:, 1] - d[:, 1])
            den_ = den[:, None, None] + 1e-18
            l0 = ((b[:, 1] - d[:, 1])[:, None, None] * (cx - d[:, 0][:, None, None]) + (d[:, 0] - b[:, 0])[:, None, None] * (cy - d[:, 1][:, None, None])) / den_
            l1 = ((d[:, 1] - a[:, 1])[:, None, None] * (cx - d[:, 0][:, None, None]) + (a[:, 0] - d[:, 0])[:, None, None] * (cy - d[:, 1][:, None, None])) / den_
            l2 = 1.0 - l0 - l1
            ok = (l0 >= -1e-9) & (l1 >= -1e-9) & (l2 >= -1e-9) & (x >= 0) & (x < w_px) & (y >= 0) & (y < h_px) & (np.abs(den)[:, None, None] > 1e-12)
            t = np.broadcast_to(tile_of[sel][:, None, None], ok.shape)[ok]
            xs, ys = np.broadcast_to(x, ok.shape)[ok], np.broadcast_to(y, ok.shape)[ok]
            face[t, ys, xs] = np.broadcast_to(sel[:, None, None], ok.shape)[ok]
            bary[t, ys, xs] = np.stack([l0[ok], l1[ok], l2[ok]], axis=1)
    fill(keep)
    return Texels(size, face, bary)
