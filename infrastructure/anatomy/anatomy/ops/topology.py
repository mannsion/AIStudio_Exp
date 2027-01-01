"""The animation mesh of a detailed surface (3d-plan.md B2.8, contracts/api.ts `TopologyParams` / `TopologyResult`): loops
designed from the anatomy, a quad remesh that keeps them, UVs cut along anatomical seams into UDIM tiles by region, LODs.

1. design: the remesh density boosts and the loops (anatomy/plan/loops.py) from `landmarks` (metres, `aistudio.landmarks/1`) and
   the joints of `skeleton` (its `joints` ids decide which finger and toe joints get a loop). The local edge the loops are
   spaced by is the quad side the target gives there: sqrt(Σ area · density² / targetFaces) / density. The loops are designed
   on the surface itself (decimated to LOOP_SOURCE faces when larger).
2. remesh: the remesh op's ladder (anatomy/ops/remesh.py: QuadWild Bi-MDF with the loops as `.sharp` edges, Instant Meshes, the
   isotropic remesh with the density field, the loops imprinted and every polygon split into quads), as canonical.remesh_skin
   runs it: QuadWild and Instant Meshes must stay manifold, keep the genus, lie within SURFACE_TOLERANCE of the height and hold
   the density (their quads are one size: an edge past DENSITY_SLACK times the design's at a density boost's centre fails,
   `too_coarse`), else the next rung runs. The isotropic triangles are twice the quads' side (the split halves them), so a loop
   is imprinted on them only SPACING of their local edges from every loop imprinted before it (`imprint_apart`) and carried
   through the split as its corners and their edges' midpoints (remesh `split_loops`); the others are imprinted by the wrap.
   The loops are then resolved again (loops.resolve) at the mesh's own edges where they are longer than the design's: a loop
   the mesh cannot hold apart from its neighbours is shrunk or dropped, logged.
3. wrap: every vertex onto the surface, each loop made an edge loop at its own local edge (`wrap_loops`: the loops the mesh
   already has, carried or traced, slid onto their lines, then the rest imprinted, none taking another loop's vertices) and
   wrapped again (kept when it stays manifold, keeps the genus and the tolerance); the residual is the two-way Hausdorff
   distance (mm).
4. measure: each designed loop judged as an edge loop of the quad mesh (remesh `measure_rings` at the local edge, the wrap's
   loop first): closed or not, and its length (the edge loop's when closed, else the designed line's).
5. unwrap: each polygon's region is its nearest body segment between the landmarks' joints (head, torso, arms, hands, legs,
   feet; the genitals within GENITAL_REACH of the hips' breadth of their landmarks), seams cut down the back of the head, along
   the torso's sides (front from back), down the inner arms and the inner legs; hands, feet and genitals are islands of their
   own. Vertices are split along the seams and region borders, each region's tile unwrapped by xatlas (remesh `unwrap`) into
   [0, 1]² and laid out as glTF UDIM: u + (tile − 1001), v inside (0, 1] (the tile is 1001 + floor(u) + 10 · floor(1 − v)).
6. LODs: lod0 is the remesh, the rest quadric decimations (remesh `decimate`) to `lods[1:]` triangles.

Live (anatomy/live.py): each set of loops as thin tubes on layer `loops` while they are designed ("loops:draft:<set>"), the kept
ones once resolved ("loops:<set>"); each rung's mesh on layer `topology` ("topology:rung:<n>"), the wrapped mesh as "topology";
uv.png as a `uv` picture; numbers quadShare, wrapResidualMm, loopsClosed, loopsDesigned and per loop loopClosed (on its id).

Writes body.glb (metres, the character frame, not skinned: POSITION, NORMAL, TEXCOORD_0, one primitive per tile with material
`skin.<tile>`; scene extras `aistudioTopology` {tiles, regions}), loops.json (`aistudio.loops/1`), uv.png (the atlas drawn: each
tile's islands filled by region, the quads' edges) and lod<n>.glb (metres). For the rig's hair (Blender `hair_body`): regions.npz
(`labels` per vertex of body.glb in its order, `names` skin, scalp, face, pubic; `hair_regions`: the scalp above a hairline set
by the face's thirds and the ears, the face below it, the mons over the pubic symphysis) and keypoints.json (the landmarks'
COCO-WholeBody points in order, each {"mm": [x, y, z]} or {} when not placed; the canonical frame).
"""
from __future__ import annotations

import json
import math
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from anatomy.job import Cancelled, Job
from anatomy.live import Feed
from anatomy.mesh import load_mesh, save_glb
from anatomy.ops import remesh as R
from anatomy.ops.raycast import make_scene
from anatomy.plan import loops as L

OP = "topology"

STEPS = 7
MM = 1000.0
LIVE_FACES = 150000
LOOP_FACES = 6000
LOOP_SOURCE = 400000  # the loops are designed on at most this many faces of the surface
QUAD_SOURCE = 200000  # QuadWild and Instant Meshes get at most this many
ISOTROPIC_SOURCE = 50000  # the isotropic remesher's input limit (as canonical.ISOTROPIC_SOURCE)
SURFACE_TOLERANCE = 0.002  # share of the height a remesh may lie off the surface
TUBE_MM = 0.8
TUBE_SIDES = 6
LOCAL_EDGES = 8  # a loop's local edge length: the median of this many edges nearest each of its points
DENSITY_SLACK = 1.5  # a one-size remesher's edge at a density boost's centre past this many times the design's fails its rung
GENITAL_REACH = 0.24  # share of the hips' breadth
UV_TILE_PX = 1024
FIRST_TILE = 1001
REGION_TILES = {"head": 1001, "torso": 1002, "arm": 1003, "hand": 1004, "leg": 1005, "foot": 1006, "genitals": 1007}
REGION_COLOURS = {"head": (232, 190, 160), "torso": (200, 170, 140), "arm": (170, 190, 220), "hand": (150, 210, 170),
                  "leg": (210, 170, 200), "foot": (220, 210, 140), "genitals": (230, 140, 140)}
X, Y, Z = np.eye(3)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-12)


def parse(params: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in ("mesh", "landmarks", "skeleton"):
        value = params.get(key)
        if not isinstance(value, str) or not value:
            raise ValueError(f"{key} must name an input file.")
        out[key] = value
    target = params.get("targetFaces")
    if not isinstance(target, int) or target < 100:
        raise ValueError("targetFaces must be a whole number of at least 100.")
    lods = params.get("lods") or [target]
    if not all(isinstance(x, int) and x > 0 for x in lods) or any(b >= a for a, b in zip(lods, lods[1:])):
        raise ValueError("lods must be strictly decreasing positive face counts.")
    out["target"], out["lods"] = target, list(lods)
    return out


def read_landmarks(path: Path) -> dict[str, np.ndarray]:
    doc = json.loads(path.read_text())
    points = doc.get("points") if isinstance(doc, dict) else None
    if not isinstance(points, dict):
        raise ValueError("landmarks.json has no points.")
    out = {}
    for key, value in points.items():
        if isinstance(value, (list, tuple)) and len(value) == 3 and all(isinstance(x, (int, float)) for x in value):
            out[str(key)] = np.asarray(value, np.float64) * MM
    return out


# ---- live ----


def tube(points: np.ndarray, radius: float = TUBE_MM, sides: int = TUBE_SIDES) -> tuple[np.ndarray, np.ndarray]:
    """A thin closed tube along the closed polyline (mm)."""
    p = np.asarray(points, np.float64)
    n = len(p)
    t = np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    normal = np.linalg.svd(p - p.mean(axis=0))[2][2]
    b1 = np.cross(t, normal)
    weak = np.linalg.norm(b1, axis=1) < 1e-6
    b1[weak] = np.cross(t[weak], X if abs(normal[0]) < 0.9 else Y)
    b1 /= np.maximum(np.linalg.norm(b1, axis=1, keepdims=True), 1e-12)
    b2 = np.cross(t, b1)
    angle = 2 * np.pi * np.arange(sides) / sides
    ring = p[:, None] + radius * (np.cos(angle)[None, :, None] * b1[:, None] + np.sin(angle)[None, :, None] * b2[:, None])
    i, j = np.arange(n)[:, None], np.arange(sides)[None]
    a, b = i * sides + j, ((i + 1) % n) * sides + j
    c, d = ((i + 1) % n) * sides + (j + 1) % sides, i * sides + (j + 1) % sides
    F = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
    return ring.reshape(-1, 3), F


def tubes(loops: list[L.Loop]) -> tuple[np.ndarray, np.ndarray]:
    Vs, Fs, offset = [], [], 0
    for loop in loops:
        v, f = tube(loop.points)
        Vs.append(v)
        Fs.append(f + offset)
        offset += len(v)
    return np.concatenate(Vs), np.concatenate(Fs)


def show_sets(feed: Feed, loops: list[L.Loop], prefix: str, first_replaces: str | None = None) -> None:
    groups: dict[str, list[L.Loop]] = {}
    for loop in loops:
        groups.setdefault(loop.group, []).append(loop)
    for k, (group, members) in enumerate(groups.items()):
        V, F = tubes(members)
        feed.part("loops", f"{prefix}{group}", V, F, max_faces=LOOP_FACES, replaces=first_replaces if k == 0 else None)


# ---- loops on the quad mesh ----


class LocalEdges:
    """Each place's edge length on a polygon mesh: the median of the LOCAL_EDGES edges nearest it."""

    def __init__(self, v: np.ndarray, polys: np.ndarray):
        from scipy.spatial import cKDTree

        e = R.poly_edges(polys)
        self.lengths = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
        self.tree = cKDTree((v[e[:, 0]] + v[e[:, 1]]) / 2)

    def at(self, line: np.ndarray) -> float:
        k = min(LOCAL_EDGES, len(self.lengths))
        _, index = self.tree.query(line, k=k)
        return float(np.median(self.lengths[np.asarray(index).reshape(-1)]))


def imprint_apart(v: np.ndarray, polys: np.ndarray, lines: list[np.ndarray]) -> tuple[np.ndarray, list[list[int] | None]]:
    """remesh `imprint` on a mesh coarser than the loops' spacing, each line at its own local edge: a line is imprinted only when
    it lies loops.SPACING of its local edges from every line imprinted before it (closer, the two would compete for vertices);
    no loop takes another's vertices; the lines skipped answer None."""
    from scipy.spatial import cKDTree

    edges = LocalEdges(v, polys)
    out: list[list[int] | None] = []
    placed: list[Any] = []
    taken: set[int] = set()
    for line in lines:
        h = edges.at(line)
        reach = L.SPACING * h
        samples = R.densify(line, h / 4)
        if any(float(tree.query(samples, distance_upper_bound=reach)[0].min()) < reach for tree in placed):
            out.append(None)
            continue
        v, got = R.imprint(v, polys, [line], h, taken)
        out.append(got[0])
        if got[0] is not None:
            placed.append(cKDTree(samples))
            taken.update(got[0])
    return v, out


def wrap_loops(v: np.ndarray, polys: np.ndarray, lines: list[np.ndarray],
               known: list[list[int] | None]) -> tuple[np.ndarray, list[list[int] | None]]:
    """Every line made an edge loop of the mesh at its own local edge: first each loop the mesh already has (its `known` loop, else
    traced: remesh `measure_rings`) slid onto its line, then the rest imprinted; no loop takes another's vertices. Answers the
    vertices and each line's loop (None where none could be made)."""
    local = LocalEdges(v, polys)
    hs = [local.at(line) for line in lines]
    v = v.copy()
    placed: list[list[int] | None] = [None] * len(lines)
    taken: set[int] = set()
    for i, line in enumerate(lines):
        loop = R.measure_rings(v, polys, [line], hs[i], [known[i]])[0]["loop"]
        if loop is not None and not taken.intersection(loop):
            v[loop] = R.nearest_on_line(v[loop], line)[0]
            placed[i] = loop
            taken.update(loop)
    for i, line in enumerate(lines):
        if placed[i] is None:
            v, got = R.imprint(v, polys, [line], hs[i], taken)
            if got[0] is not None:
                placed[i] = got[0]
                taken.update(got[0])
    return v, placed


def too_coarse(v: np.ndarray, polys: np.ndarray, density: list[dict[str, Any]], edge_at: Any) -> str | None:
    """Why a mesh cannot hold the design's density: its edge at a density boost's centre past DENSITY_SLACK times the edge the
    design asks there; None when it holds every boost."""
    local = LocalEdges(v, polys)
    for d in density:
        at = np.asarray(d["point"], np.float64)
        have, want = local.at(at[None]), float(edge_at(at))
        if have > DENSITY_SLACK * want:
            return f"{have:.1f} mm edges where the {d['scale']:g}x density asks {want:.1f} mm"
    return None


def surface_ok(scene: Any, sv: np.ndarray, sf: np.ndarray, v: np.ndarray, polys: np.ndarray, genus0: int, height: float) -> str | None:
    """None when the polygon mesh is manifold, keeps the genus and lies within SURFACE_TOLERANCE of the height, else why not."""
    tri, _ = R.triangulate(v, polys)
    _, counts = R.edge_counts(tri)
    nm, g = int((counts > 2).sum()), R.genus(tri)
    off = R.hausdorff(scene, sv, sf, v, tri) / max(height, 1e-9)
    if nm or g != genus0 or off > SURFACE_TOLERANCE:
        return f"nonManifold={nm}, genus={g} (expected {genus0}), surface offset={off:.4f} of the height"
    return None


# ---- regions and seams ----


def regions(points: dict[str, np.ndarray], centres: np.ndarray) -> tuple[list[str], np.ndarray, dict[int, tuple]]:
    """Per centre its region index into the names (head, torso, arm_L…), and per region its seam (origin, inner direction or
    None for all round, the plane's normal)."""
    from anatomy.tets import segment_distance

    P = points.get
    segs: list[tuple[str, np.ndarray, np.ndarray]] = []
    seams: dict[str, tuple] = {}
    ears = [P("ear_L"), P("ear_R")]
    head = (ears[0] + ears[1]) / 2 if all(e is not None for e in ears) else P("nose")
    breadth = float(np.linalg.norm(ears[0] - ears[1])) if all(e is not None for e in ears) else 150.0
    neck = P("joint:c4_c5")
    hips = [P("joint:hip_L"), P("joint:hip_R")]
    shoulders = [P("joint:glenohumeral_L"), P("joint:glenohumeral_R")]
    pelvis = (hips[0] + hips[1]) / 2 if all(h is not None for h in hips) else P("joint:lumbosacral")
    chest = (shoulders[0] + shoulders[1]) / 2 if all(s is not None for s in shoulders) else P("joint:c7_t1")
    trunk = (pelvis + chest) / 2 if pelvis is not None and chest is not None else None
    if head is not None:
        segs.append(("head", head, head + Y * 0.5 * breadth))
        if neck is not None:
            segs.append(("head", neck, head))
        seams["head"] = (head, -Z, X)
    if trunk is not None:
        segs.append(("torso", pelvis, chest))
        seams["torso"] = (trunk, None, Z)

    def inner(origin: np.ndarray, axis: np.ndarray, toward: np.ndarray) -> np.ndarray:
        w = toward - origin
        w = w - (w @ axis) * axis
        return _unit(w) if np.linalg.norm(w) > 1e-6 else -X * np.sign(origin[0] or 1.0)

    for k, side in enumerate("LR"):
        g, e, w = (P(f"joint:{j}_{side}") for j in ("glenohumeral", "humeroulnar", "wrist"))
        h, kn, a = (P(f"joint:{j}_{side}") for j in ("hip", "knee", "ankle"))
        if chest is not None and g is not None:
            segs.append(("torso", chest, g))
        if pelvis is not None and h is not None:
            segs.append(("torso", pelvis, h))
        if g is not None and e is not None:
            segs.append((f"arm_{side}", g, e))
            if w is not None:
                segs.append((f"arm_{side}", e, w))
            u = _unit((w if w is not None else e) - g)
            d = inner(g, u, trunk if trunk is not None else np.array([0.0, g[1], 0.0]))
            seams[f"arm_{side}"] = (g, d, np.cross(u, d))
        if w is not None:
            knuckle = P(f"joint:mcp3_{side}")
            end = knuckle + 0.8 * (knuckle - w) if knuckle is not None else (w + 0.5 * (w - e) if e is not None else None)
            if end is not None:
                segs.append((f"hand_{side}", w, end))
        if h is not None and kn is not None:
            segs.append((f"leg_{side}", h, kn))
            if a is not None:
                segs.append((f"leg_{side}", kn, a))
            u = _unit((a if a is not None else kn) - h)
            d = inner(h, u, pelvis if pelvis is not None else np.array([0.0, h[1], 0.0]))
            seams[f"leg_{side}"] = (h, d, np.cross(u, d))
        if a is not None:
            toe = P(f"joint:mtp2_{side}")
            if toe is not None:
                end = toe + 0.4 * (toe - a)
            elif kn is not None:
                end = a + Z * 0.4 * float(np.linalg.norm(kn - a))
                end[1] = 0.4 * a[1]
            else:
                end = None
            if end is not None:
                segs.append((f"foot_{side}", a, end))
    if not segs:
        return ["torso"], np.zeros(len(centres), np.int64), {}
    names = list(dict.fromkeys(name for name, _, _ in segs))
    heads = np.stack([s[1] for s in segs])
    tails = np.stack([s[2] for s in segs])
    owner = np.asarray([names.index(s[0]) for s in segs])
    region = owner[segment_distance(centres, heads, tails).argmin(axis=1)]
    genital = [P(i) for i in ("clitoris", "urethra", "introitus", "penis_base", "glans_tip", "scrotum") if P(i) is not None]
    if genital and all(x is not None for x in hips):
        reach = GENITAL_REACH * float(np.linalg.norm(hips[0] - hips[1]))
        g = np.stack(genital)
        heads, tails = (g, g) if len(g) == 1 else (g[:-1], g[1:])
        near = segment_distance(centres, heads, tails).min(axis=1) <= reach
        if near.any():
            names.append("genitals")
            region[near] = len(names) - 1
    return names, region, {names.index(k): v for k, v in seams.items() if k in names}


def split_seams(V: np.ndarray, F: np.ndarray, region: np.ndarray, centres: np.ndarray,
                seams: dict[int, tuple]) -> tuple[np.ndarray, np.ndarray, int]:
    """The mesh with its vertices split along region borders and seams: corners stay one vertex only across an edge that is
    neither. Answers the cut vertices, faces and the number of seam edges cut inside regions."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    m, n = len(F), len(V)
    a, b = F.reshape(-1), F[:, [1, 2, 0]].reshape(-1)
    key = np.minimum(a, b) * n + np.maximum(a, b)
    order = np.argsort(key, kind="stable")
    k = key[order]
    same = k[1:] == k[:-1]
    i, j = order[:-1][same], order[1:][same]
    fi, fj, ei, ej = i // 3, j // 3, i % 3, j % 3
    cut = region[fi] != region[fj]
    seam = np.zeros(len(fi), bool)
    ci, cj = centres[fi], centres[fj]
    for r, (origin, inward, normal) in seams.items():
        mask = (region[fi] == r) & (region[fj] == r)
        si, sj = (ci - origin) @ normal, (cj - origin) @ normal
        hit = mask & (np.sign(si) != np.sign(sj))
        if inward is not None:
            hit &= ((ci - origin) @ inward > 0) & ((cj - origin) @ inward > 0)
        seam |= hit
    keep = ~(cut | seam)
    va = F[fi, ei]
    flip = F[fj, ej] == va
    cja = np.where(flip, fj * 3 + ej, fj * 3 + (ej + 1) % 3)
    cjb = np.where(flip, fj * 3 + (ej + 1) % 3, fj * 3 + ej)
    rows = np.concatenate([(fi * 3 + ei)[keep], (fi * 3 + (ei + 1) % 3)[keep]])
    cols = np.concatenate([cja[keep], cjb[keep]])
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(3 * m, 3 * m))
    comps = connected_components(graph, directed=False)[1]
    _, first, inverse = np.unique(comps, return_index=True, return_inverse=True)
    return V[F.reshape(-1)[first]], inverse.reshape(m, 3).astype(np.int64), int(seam.sum())


# ---- files ----


def write_body(path: Path, V_m: np.ndarray, faces: np.ndarray, uv: np.ndarray, tiles: np.ndarray, extras: dict[str, Any]) -> np.ndarray:
    """The unskinned GLB (as plan/body_glb.py lays a body out: one vertex buffer split where a corner's UV differs, one primitive
    per tile). Answers, for each vertex of its buffer in order, the vertex of `V_m` it is a copy of."""
    from pygltflib import (GLTF2, Accessor, Asset, Attributes, Buffer, BufferView, Material, Mesh, Node, PbrMetallicRoughness,
                           Primitive, Scene)

    from anatomy.gltf_rig import _with_extras

    FLOAT, U32, ARRAY, ELEMENTS = 5126, 5125, 34962, 34963
    a, b, c = V_m[faces[:, 0]], V_m[faces[:, 1]], V_m[faces[:, 2]]
    fn = np.cross(b - a, c - a)
    N = np.zeros_like(V_m)
    for k in range(3):
        np.add.at(N, faces[:, k], fn)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-30)
    corner = faces.reshape(-1)
    q = np.round(uv.reshape(-1, 2) * (1 << 20)).astype(np.int64)
    _, first, inverse = np.unique(np.stack([corner, q[:, 0], q[:, 1]], 1), axis=0, return_index=True, return_inverse=True)
    out_faces = inverse.reshape(-1, 3)
    pos = V_m[corner[first]].astype("<f4")
    nrm = N[corner[first]].astype("<f4")
    tex = uv.reshape(-1, 2)[first].astype("<f4")
    gltf = GLTF2(asset=Asset(version="2.0", generator="aistudio anatomy topology"))
    blob = bytearray()

    def add(values: np.ndarray, kind: str, component: int, target: int, bounds: bool = False) -> int:
        nonlocal blob
        blob += b"\0" * (-len(blob) % 4)
        data = np.ascontiguousarray(values)
        gltf.bufferViews.append(BufferView(buffer=0, byteOffset=len(blob), byteLength=data.nbytes, target=target))
        blob += data.tobytes()
        acc = Accessor(bufferView=len(gltf.bufferViews) - 1, componentType=component, count=int(len(data)), type=kind)
        if bounds:
            flat = data.reshape(len(data), -1)
            acc.min, acc.max = [float(x) for x in flat.min(axis=0)], [float(x) for x in flat.max(axis=0)]
        gltf.accessors.append(acc)
        return len(gltf.accessors) - 1

    attrs = Attributes(POSITION=add(pos, "VEC3", FLOAT, ARRAY, bounds=True), NORMAL=add(nrm, "VEC3", FLOAT, ARRAY),
                       TEXCOORD_0=add(tex, "VEC2", FLOAT, ARRAY))
    primitives = []
    for tile in sorted(set(tiles.tolist())):
        idx = out_faces[tiles == tile].reshape(-1).astype("<u4")
        gltf.materials.append(Material(name=f"skin.{tile}", extras={"udim": int(tile)},
                                       pbrMetallicRoughness=PbrMetallicRoughness(baseColorFactor=[0.8, 0.8, 0.8, 1.0],
                                                                                 metallicFactor=0.0, roughnessFactor=0.6)))
        primitives.append(Primitive(attributes=attrs, indices=add(idx, "SCALAR", U32, ELEMENTS), material=len(gltf.materials) - 1, mode=4))
    gltf.meshes.append(Mesh(name="body", primitives=primitives))
    gltf.nodes.append(Node(name="body", mesh=0))
    gltf.scenes.append(Scene(nodes=[0]))
    gltf.scene = 0
    blob += b"\0" * (-len(blob) % 4)
    gltf.buffers.append(Buffer(byteLength=len(blob)))
    gltf.set_binary_blob(bytes(blob))
    path.write_bytes(_with_extras(b"".join(gltf.save_to_bytes()), 0, {"aistudioTopology": extras}))
    return corner[first]


# ---- hair regions and keypoints ----

HAIR_REGIONS = ("skin", "scalp", "face", "pubic")
FOREHEAD_THIRDS = 1.0  # the hairline above the brows by this many brow-to-nose-base distances (the face's thirds)
EAR_TOP_MM = 35.0  # the hairline over the ear, above its landmark
NAPE_MM = 45.0  # the hairline at the nape, below the ears' level
EAR_CLEAR_MM = 28.0  # no scalp or face hair this close to an ear's landmark
EYE_CLEAR_MM = 15.0
LIP_CLEAR_MM = 12.0
MONS_UP_MM, MONS_DOWN_MM = 55.0, 15.0  # the mons above and below the pubic symphysis
MONS_HALF_MM = (25.0, 75.0)  # its half-width at its bottom and its top


def _mean(points: dict[str, np.ndarray], names: tuple[str, ...]) -> np.ndarray | None:
    found = [points[n] for n in names if n in points]
    return np.mean(found, axis=0) if found else None


def _smooth(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def hair_regions(v: np.ndarray, points: dict[str, np.ndarray]) -> np.ndarray:
    """Each vertex's hair region (an index into HAIR_REGIONS; mm, the character frame: +Y up, +Z the front). The scalp is the
    head above a hairline: in front the brows plus FOREHEAD_THIRDS times the brow-to-nose-base distance, over the ears EAR_TOP_MM
    above them, at the nape NAPE_MM below them, eased between by how far forward a point is; the face is the head in front of
    the ears below that line down to the chin, clear of the eyes and lips; the ears are neither. The pubic region is the mons, a
    triangle on the front from MONS_DOWN_MM below to MONS_UP_MM above the pubic symphysis. A region its landmarks cannot place
    is left empty."""
    labels = np.zeros(len(v), np.int16)
    ears = [x for x in (_mean(points, ("ear_L", "left_ear")), _mean(points, ("ear_R", "right_ear"))) if x is not None]
    brows = _mean(points, tuple(f"face_{k}" for k in range(17, 27)))
    eyes = _mean(points, ("eye_inner_L", "eye_inner_R", "eye_outer_L", "eye_outer_R", "left_eye", "right_eye"))
    if brows is None and eyes is not None:
        brows = eyes + np.array([0.0, 25.0, 0.0])
    base = _mean(points, ("face_33",)) if "face_33" in points else _mean(points, ("nostril_L", "nostril_R"))
    chin = points.get("face_8")
    if chin is None and "lip_lower" in points:
        chin = points["lip_lower"] - np.array([0.0, 45.0, 0.0])
    if len(ears) == 2 and brows is not None and base is not None and chin is not None:
        ear = (ears[0] + ears[1]) / 2
        breadth = float(np.linalg.norm(ears[0] - ears[1]))
        neck = points.get("joint:c4_c5")
        floor = min(float(chin[1]), float(neck[1]) if neck is not None else float(chin[1])) - 15.0
        radial = np.linalg.norm((v - ear)[:, [0, 2]], axis=1)
        head = (v[:, 1] > floor) & (radial < 0.9 * breadth)
        if head.any():
            z_front, z_back = float(v[head, 2].max()), float(v[head, 2].min())
            front = float(brows[1]) + FOREHEAD_THIRDS * max(float(brows[1] - base[1]), 20.0)
            side, nape = float(ear[1]) + EAR_TOP_MM, float(ear[1]) - NAPE_MM
            z = v[:, 2]
            ahead = _smooth((z - ear[2]) / max(z_front - float(ear[2]), 1.0))
            behind = _smooth((ear[2] - z) / max(float(ear[2]) - z_back, 1.0))
            line = np.where(z >= ear[2], side + (front - side) * ahead, side + (nape - side) * behind)
            clear = np.min([np.linalg.norm(v - e, axis=1) for e in ears], axis=0) > EAR_CLEAR_MM
            labels[head & clear & (v[:, 1] > line)] = HAIR_REGIONS.index("scalp")
            near = np.zeros(len(v), bool)
            for name, reach in (("eye_inner_L", EYE_CLEAR_MM), ("eye_inner_R", EYE_CLEAR_MM), ("eye_outer_L", EYE_CLEAR_MM),
                                ("eye_outer_R", EYE_CLEAR_MM), ("lip_upper", LIP_CLEAR_MM), ("lip_lower", LIP_CLEAR_MM),
                                ("mouth_corner_L", LIP_CLEAR_MM), ("mouth_corner_R", LIP_CLEAR_MM)):
                if name in points:
                    near |= np.linalg.norm(v - points[name], axis=1) < reach
            face = head & clear & ~near & (v[:, 1] <= line) & (v[:, 1] >= float(chin[1]) - 15.0) & (z > float(ear[2]) - 10.0)
            labels[face] = HAIR_REGIONS.index("face")
    pubis = points.get("pubic_symphysis")
    if pubis is not None:
        up = (v[:, 1] - pubis[1] + MONS_DOWN_MM) / (MONS_UP_MM + MONS_DOWN_MM)
        half = MONS_HALF_MM[0] + (MONS_HALF_MM[1] - MONS_HALF_MM[0]) * np.clip(up, 0.0, 1.0)
        mons = (up >= 0.0) & (up <= 1.0) & (np.abs(v[:, 0] - pubis[0]) < half) & (v[:, 2] > pubis[2])
        labels[mons & (labels == 0)] = HAIR_REGIONS.index("pubic")
    return labels


def keypoints_doc(points: dict[str, np.ndarray]) -> dict[str, Any]:
    """keypoints.json: the 133 COCO-WholeBody points in order (mm), each {"mm": [x, y, z]} or {} when the landmarks lack it."""
    from anatomy.plan.fit_shell import coco_name

    out = []
    for k in range(133):
        p = points.get(coco_name(k))
        out.append({"mm": [round(float(x), 3) for x in p]} if p is not None else {})
    return {"schema": "aistudio.keypoints/1", "points": out}


def draw_atlas(path: Path, uv: np.ndarray, tiles: np.ndarray, partner: np.ndarray, tile_regions: dict[int, str]) -> None:
    """uv.png: one UV_TILE_PX square per tile from 1001 to the last, each triangle filled by its region, the quads' edges drawn
    (a quad's diagonal left out). glTF UVs: the image's top row is v = 0."""
    from PIL import Image, ImageDraw

    span = int(tiles.max()) - FIRST_TILE + 1
    size = UV_TILE_PX
    image = Image.new("RGB", (span * size, size), (24, 24, 28))
    draw = ImageDraw.Draw(image)
    px = np.stack([uv[..., 0] * size, uv[..., 1] * size], -1)
    for t in range(len(px)):
        colour = REGION_COLOURS.get(tile_regions.get(int(tiles[t]), ""), (180, 180, 180))
        draw.polygon([tuple(p) for p in px[t]], fill=colour)
    m = len(px)
    skip = np.where(partner == R.NONE, -1, np.where(partner.astype(np.int64) > np.arange(m), 2, 0))
    for t in range(m):
        for e in range(3):
            if e != skip[t]:
                draw.line([tuple(px[t, e]), tuple(px[t, (e + 1) % 3])], fill=(40, 40, 48), width=1)
    image.save(path)


# ---- the op ----


def run(job: Job) -> dict[str, Any]:
    t0 = time.monotonic()
    feed = Feed(job)
    p = parse(job.params or {})

    def step(k: int, name: str, label: str) -> None:
        feed.step(name, label, k, STEPS)
        job.progress(name, k, STEPS)

    step(0, "read", "Reading the surface and the anatomy")
    raw_v, raw_f = load_mesh(job.input(p["mesh"]))
    raw_v = raw_v * MM
    points = read_landmarks(job.input(p["landmarks"]))
    skeleton = json.loads(job.input(p["skeleton"]).read_text())
    joints = set((skeleton.get("joints") or {}).keys()) if isinstance(skeleton, dict) else set()
    height = float(np.ptp(raw_v[:, 1])) or float(np.ptp(raw_v, axis=0).max()) or 1.0
    eps = height * 1e-7
    sv, sp = R.clean_polys(raw_v, R.pad(raw_f), eps)
    sf = sp[:, :3]
    scene = make_scene(sv, sf)
    genus0 = R.genus(sf)
    feed.log(f"{p['mesh']}: {len(sv):,} vertices, {len(sf):,} faces, genus {genus0}; {len(points)} landmarks, {len(joints)} joints")

    step(1, "design", "Designing the loops from the anatomy")
    density = L.density(points, feed.log)
    for d in density:
        feed.log(f"density ×{d['scale']:g} within {d['radius']:.0f} mm of ({', '.join(f'{x:.0f}' for x in d['point'])})")
    a, b, c = sv[sf[:, 0]], sv[sf[:, 1]], sv[sf[:, 2]]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    s = R.density_field((a + b + c) / 3, density)
    edge0 = math.sqrt(float((area * s ** 2).sum()) / p["target"])

    def edge_at(point: np.ndarray) -> float:
        return edge0 / float(R.density_field(np.atleast_2d(point), density)[0])

    feed.log(f"quad side {edge0:.1f} mm at density 1 for {p['target']:,} faces")
    dv, df = (sv, sf) if len(sf) <= LOOP_SOURCE else R.decimate(sv, sf, LOOP_SOURCE)
    designer = L.Designer(L.Surface(dv, df), points, joints, edge_at, feed.log)
    parts = (designer.eyes, designer.mouth, designer.nostrils, designer.ears, designer.breasts, designer.navel, designer.genitals,
             designer.anus, designer.bands, designer.digits)
    for k, part in enumerate(parts):
        before = len(designer.loops)
        part()
        feed.step("design", f"Designing the loops: {part.__name__}", 1 + k / len(parts), STEPS)
        if len(designer.loops) > before:
            show_sets(feed, designer.loops[before:], "loops:draft:")
    designed = L.resolve(designer.loops, edge_at, feed.log, L.GAP)
    if designed:
        show_sets(feed, designed, "loops:", first_replaces="loops:draft:")
    feed.log(f"{len(designed)} loops designed ({len(designer.loops) - len(designed)} dropped)")
    lines = [x.points for x in designed]

    step(2, "remesh", "Quad remeshing")
    tried: list[dict[str, str]] = []
    result: tuple[np.ndarray, np.ndarray, list[list[int] | None]] | None = None
    method = None
    quad_source: tuple[np.ndarray, np.ndarray] | None = None
    with tempfile.TemporaryDirectory(dir=job.folder) as tmp:
        for k, candidate in enumerate(R.METHODS):
            feed.step("remesh", f"Quad remeshing: {candidate}", 2 + k / len(R.METHODS), STEPS)
            started = time.monotonic()
            try:
                folder = Path(tmp) / candidate
                folder.mkdir()
                carried: list[list[int] | None] = [None] * len(lines)
                if candidate in ("quadwild", "instant"):
                    if quad_source is None:
                        quad_source = (sv, sf) if len(sf) <= QUAD_SOURCE else R.decimate(sv, sf, QUAD_SOURCE)
                    qv, qf = quad_source
                    if candidate == "quadwild":
                        v, polys = R.quadwild(job, folder, qv, qf, lines, p["target"], feed.log)
                    else:
                        v, polys = R.instant(job, folder, qv, qf, p["target"])
                    v, polys = R.clean_polys(v, polys, eps)
                else:
                    iv, iff = (sv, sf) if len(sf) <= ISOTROPIC_SOURCE else R.decimate(sv, sf, ISOTROPIC_SOURCE)
                    v, f = R.isotropic(iv, iff, int(p["target"] / 2.1), density)
                    v = R.project(scene, v)[0]
                    v, imprinted = imprint_apart(v, R.pad(f), lines)
                    keep = np.asarray([sorted(e) for loop in imprinted if loop for e in zip(loop, loop[1:] + loop[:1])],
                                      np.int64).reshape(-1, 2)
                    paired = R.pair(v, f, keep)
                    carried = R.split_loops(len(v), paired, imprinted)
                    v, polys = R.split(v, paired)
                v, polys, carried = R.largest_poly_piece(v, polys, carried)
                tri, _ = R.triangulate(v, polys)
                feed.part("topology", f"topology:rung:{k}", v, tri, max_faces=LIVE_FACES, replaces="topology:rung:",
                          seconds=time.monotonic() - started)
                if candidate != "isotropic":
                    on = R.project(scene, v)[0]
                    why = surface_ok(scene, sv, sf, on, polys, genus0, height) or too_coarse(on, polys, density, edge_at)
                    if why:
                        raise RuntimeError(why)
                result, method = (v, polys, carried), candidate
                break
            except Cancelled:
                raise
            except Exception as error:  # noqa: BLE001 - a remesher that fails or is missing is a skipped rung, reported
                if candidate == R.METHODS[-1]:
                    raise
                tried.append({"method": candidate, "error": str(error) or error.__class__.__name__})
                feed.log(f"{candidate}: {tried[-1]['error']}; next rung")
    assert result is not None and method is not None
    v, polys, carried = result
    feed.log(f"remeshed by {method}: {len(polys):,} faces")
    # the loops again at the mesh's own edges where they are longer than the design's: those it cannot hold apart give way
    mesh_edges = LocalEdges(R.project(scene, v)[0], polys)
    shrinks = {x.id: x.shrinks for x in designed}
    known = {x.id: c for x, c in zip(designed, carried)}
    designed = L.resolve(designed, lambda q: max(edge_at(q), mesh_edges.at(np.atleast_2d(q))),
                         lambda text: feed.log(f"on the {method} mesh: {text}"))
    if len(designed) != len(known) or any(x.shrinks != shrinks[x.id] for x in designed):
        show_sets(feed, designed, "loops:", first_replaces="loops:")
    carried = [known[x.id] if x.shrinks == shrinks[x.id] else None for x in designed]
    lines = [x.points for x in designed]

    step(3, "wrap", "Wrapping onto the surface")
    v = R.project(scene, v)[0]
    v_imp, placed = wrap_loops(v, polys, lines, carried)
    v_imp = R.project(scene, v_imp)[0]
    why = surface_ok(scene, sv, sf, v_imp, polys, genus0, height)
    if why is None:
        v = v_imp
    else:
        feed.log(f"loops imprinted again would leave {why}; kept the remesh as wrapped")
    faces, partner = R.triangulate(v, polys)
    residual = R.hausdorff(scene, sv, sf, v, faces)
    quads = int((polys[:, 3] >= 0).sum())
    quad_share = quads / max(len(polys), 1)
    feed.part("topology", "topology", v, faces, max_faces=LIVE_FACES, replaces="topology")
    feed.measured([{"id": "quadShare", "on": None, "value": quad_share}, {"id": "wrapResidualMm", "on": None, "value": residual}])

    step(4, "measure", "Measuring the loops")
    local = LocalEdges(v, polys)
    measured = []
    for index, loop in enumerate(designed):
        h = local.at(loop.points)
        ring = R.measure_rings(v, polys, [loop.points], h, [placed[index]])[0]
        closed = bool(ring["present"])
        length = R.length(v[ring["loop"]]) if closed else loop.length
        measured.append({"id": loop.id, "region": loop.region, "closed": closed, "lengthMm": float(length),
                         "designedLengthMm": float(loop.length), "offsetMm": float(ring["offset"])})
        if not closed:
            feed.log(f"{loop.id}: not an edge loop of the quad mesh")
        feed.step("measure", f"Measuring the loops: {loop.id}", 4 + (index + 1) / max(len(designed), 1), STEPS)
    closed_count = sum(m["closed"] for m in measured)
    feed.measured([{"id": "loopClosed", "on": m["id"], "value": 1.0 if m["closed"] else 0.0} for m in measured]
                  + [{"id": "loopsClosed", "on": None, "value": closed_count}, {"id": "loopsDesigned", "on": None, "value": len(measured)}])
    feed.log(f"{closed_count} of {len(measured)} designed loops are closed edge loops")

    step(5, "unwrap", "Unwrapping along the seams")
    centres = np.where((polys[:, 3] >= 0)[:, None], v[np.maximum(polys, 0)].mean(axis=1), v[polys[:, :3]].mean(axis=1))
    names, poly_region, seams = regions(points, centres)
    tri_poly = np.repeat(np.arange(len(polys)), np.where(polys[:, 3] >= 0, 2, 1))
    region = poly_region[tri_poly]
    vcut, fcut, seam_edges = split_seams(v, faces, region, centres[tri_poly], seams)
    region_tile = np.asarray([REGION_TILES.get(n.split("_")[0], FIRST_TILE) for n in names], np.int64)
    tiles = region_tile[region]
    present = sorted(set(tiles.tolist()))
    atlas = np.searchsorted(present, tiles)
    corners, stats = R.unwrap(vcut, fcut, atlas, [str(t) for t in present])
    uv = corners.astype(np.float64)
    # glTF UDIM: the tile is 1001 + floor(u) + 10 · floor(1 − v), so u stays below its tile's right edge and v above 0.
    uv[..., 0] = np.clip(uv[..., 0], 0.0, 1.0 - 1e-5) + (tiles - FIRST_TILE)[:, None]
    uv[..., 1] = np.clip(uv[..., 1], 1e-5, 1.0)
    tile_regions = {int(region_tile[i]): n.split("_")[0] for i, n in enumerate(names)}
    feed.log(f"{len(names)} regions in {len(present)} tiles ({', '.join(map(str, present))}); {seam_edges} seam edges cut")
    for st, tile in zip(stats, present):
        feed.measured([{"id": "uvCoverage", "on": str(tile), "value": st["coverage"]}, {"id": "uvOverlap", "on": str(tile), "value": st["overlap"]}])

    step(6, "write", "Writing the mesh, the atlas and the LODs")
    regions_by_tile = {str(t): sorted({n.split("_")[0] for n, rt in zip(names, region_tile) if rt == t}) for t in present}
    source = write_body(job.output("body.glb"), v / MM, faces, uv, tiles, {"tiles": present, "regions": regions_by_tile})
    feed.log(f"body.glb: {len(source):,} vertices once split along the UV seams")
    hair = hair_regions(v, points)
    np.savez_compressed(job.output("regions.npz"), labels=hair[source], names=np.array(HAIR_REGIONS))
    feed.log("hair regions: " + ", ".join(f"{name} {int((hair == k).sum()):,}" for k, name in enumerate(HAIR_REGIONS) if k))
    job.output("keypoints.json").write_text(json.dumps(keypoints_doc(points)))
    draw_atlas(job.output("uv.png"), uv, tiles, partner, tile_regions)
    feed.picture("uv.png", "uv")
    job.output("loops.json").write_text(json.dumps({
        "schema": "aistudio.loops/1",
        "loops": [{**m, "group": loop.group, "kind": loop.kind, "points": (loop.points / MM).round(6).tolist()}
                  for m, loop in zip(measured, designed)],
        "dropped": sorted({x.id for x in designer.loops} - {x.id for x in designed}),
        "density": density,
        "method": method,
        "tried": tried,
    }))
    lods = [int(len(polys))]
    save_glb(job.output("lod0.glb"), v / MM, faces)
    lv, lf = v, faces
    for k, count in enumerate(p["lods"][1:], start=1):
        if count < len(lf):
            lv, lf = R.decimate(lv, lf, count)
        save_glb(job.output(f"lod{k}.glb"), lv / MM, lf)
        lods.append(int(len(lf)))
        feed.log(f"lod{k}: {len(lf):,} triangles")
    seconds = time.monotonic() - t0
    feed.step("done", "Topology ready", STEPS, STEPS)
    job.progress("done", STEPS, STEPS)
    feed.flush()
    return {
        "vertices": int(len(v)),
        "faces": int(len(polys)),
        "quadShare": float(quad_share),
        "loops": [{k: m[k] for k in ("id", "region", "closed", "lengthMm")} for m in measured],
        "tiles": present,
        "lods": lods,
        "seconds": float(seconds),
    }
