"""Ligament candidates and the named-muscle experiment (3d-implementation.md §11 S13, §13.5): for each joint, the two segments
it joins are posed over the joint's range by rigid skinning (the distal bone and everything below it turn about the joint, a
smoothstep across a band at the joint plane, as `binding` blends), the cage posed the same way and the surface read back
through its embedding, so skin and shell move together.

1. Bands: rings of surface vertices on each side of the joint (`patches` angle bins, a quarter of the shorter bone away),
   each proximal bin paired with the distal bins beside it; the band is the geodesic between the two (Dijkstra on the
   surface's edge graph, posed edge lengths) and its length curve over the range. The app keeps those whose length changes
   less than 3%.
2. Pairs: attachment patches on each bone's head end (a lattice of two stations × `patches`/2 angles on its capsule,
   snapped to the nearest shell vertex), from the proximal bone's to the distal bone's; the path is the geodesic in the
   shell (the cage's tet edges between vertices outside the deep band), its length curve, its moment arm −dL/dθ (m/rad),
   whether every vertex and edge midpoint stays inside the posed skin at every angle, and a belly: a spindle round the rest
   path (radius `BELLY_RATIO` × length at its middle) whose `fill` is the share of its samples inside the skin and outside
   every bone capsule.

Inputs: `surface.glb`, `cage.npz` (the cage op). Params: `bones` ({ id, parent, head, tail, radius }[]; a joint's id is its
distal bone's, the joint sits at that bone's head), `joints` ({ id, kind: 'hinge' | 'ball', axis?, range: [lo, hi] }[],
degrees from the rest pose; a ball without an axis swings about the axis across its bone), `patches` (8–16, even; 12),
`samples` (angles over the range, ≥ 3; 7). Result: { joints: [{ id, angles }], bands: [{ joint, from, to, vertices, lengths,
lengthChange }], pairs: [{ joint, from, to, lengths, momentArm, volume, fill, inside, path }], patches: [{ id, bone,
position }], unreached }. Lengths in metres at `angles`; `vertices` and `path` at the rest pose.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from anatomy import binding, flesh
from anatomy.job import Job
from anatomy.mesh import load_mesh
from anatomy.ops.raycast import make_scene
from anatomy.tets import load_cage, segment_distance

OP = "ligaments"

SURFACE = "surface.glb"
CAGE = "cage.npz"
PATCHES = 12
PATCH_RANGE = (8, 16)
SAMPLES = 7
# Ring distance from the joint, fraction of the shorter bone [I].
BAND_STATION = 0.25
# The blend band at the joint plane, times the larger of the two bones' radii [I].
BLEND_SCALE = 1.5
# The lattice's stations along a bone from its head, fractions of its length [I].
PATCH_STATIONS = (0.15, 0.3)
# A belly's mid radius over its path's length [I], and its samples (stations × angles).
BELLY_RATIO = 0.1
BELLY_STATIONS = 8
BELLY_ANGLES = 6
PATH_POINTS = 16
# How far outside the skin a path point may lie, fraction of the body's diagonal (fTetWild's envelope, as the cage op).
SKIN_TOLERANCE = 1e-3


def graph(vertices: np.ndarray, edges: np.ndarray) -> Any:
    """The symmetric sparse graph of `edges` weighted by their lengths in `vertices`."""
    from scipy.sparse import coo_matrix

    n = len(vertices)
    w = np.maximum(np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1), 1e-12)
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    return coo_matrix((np.concatenate([w, w]), (rows, cols)), shape=(n, n)).tocsr()


def shortest(vertices: np.ndarray, edges: np.ndarray, sources: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Distances (k, n) and predecessors (k, n) from each source."""
    from scipy.sparse.csgraph import dijkstra

    d, p = dijkstra(graph(vertices, edges), directed=False, indices=sources, return_predecessors=True)
    return np.atleast_2d(d), np.atleast_2d(p)


def walk(predecessors: np.ndarray, target: int) -> list[int]:
    """The path from the row's source to `target` (empty when unreachable)."""
    path = [int(target)]
    while predecessors[path[-1]] >= 0:
        path.append(int(predecessors[path[-1]]))
    return path[::-1]


def tet_edges(tets: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Each undirected tet edge once, both ends kept."""
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    e = np.sort(np.concatenate([tets[:, list(p)] for p in pairs]), axis=1)
    e = np.unique(e, axis=0)
    return e[keep[e[:, 0]] & keep[e[:, 1]]]


def subtree(index: int, parents: list[int]) -> set[int]:
    """A bone and every bone below it."""
    out = {index}
    grew = True
    while grew:
        grew = False
        for b, p in enumerate(parents):
            if p in out and b not in out:
                out.add(b)
                grew = True
    return out


def basis(direction: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit axes across `direction`, the first along `reference` projected (else a world axis)."""
    for r in (reference, np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0])):
        x = r - (r @ direction) * direction
        if np.linalg.norm(x) > 1e-6:
            x = x / np.linalg.norm(x)
            return x, np.cross(direction, x)
    raise ValueError("A bone has no direction.")


def angle_of(points: np.ndarray, centre: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Angle in [0, 2π) of each point about an axis through `centre` with cross axes x, y."""
    p = points - centre
    return np.mod(np.arctan2(p @ y, p @ x), 2 * np.pi)


def ring(points: np.ndarray, owned: np.ndarray, centre: np.ndarray, direction: np.ndarray, station: float,
         x: np.ndarray, y: np.ndarray, bins: int) -> dict[int, int]:
    """Per angle bin the owned point nearest the station along `direction` from `centre` (within a quarter of it)."""
    idx = np.flatnonzero(owned)
    if len(idx) == 0:
        return {}
    d = (points[idx] - centre) @ direction
    off = np.abs(d - station)
    near = off < 0.25 * station
    idx, off = idx[near], off[near]
    out: dict[int, int] = {}
    if len(idx) == 0:
        return out
    b = np.minimum((angle_of(points[idx], centre, x, y) / (2 * np.pi) * bins).astype(np.int64), bins - 1)
    for i in np.argsort(off, kind="stable"):
        out.setdefault(int(b[i]), int(idx[i]))
    return out


def blend(points: np.ndarray, owner: np.ndarray, moving: set[int], proximal: int, centre: np.ndarray, normal: np.ndarray,
          band: float) -> np.ndarray:
    """The distal side's weight per point: 1 on the turning bones, 0 elsewhere, a smoothstep across the joint plane."""
    w = np.isin(owner, list(moving)).astype(np.float64)
    near = np.isin(owner, list(moving | {proximal})) & (np.linalg.norm(points - centre, axis=1) < band)
    s = (points[near] - centre) @ normal
    w[near] = binding.smoothstep(0.5 + s / (2 * band))
    return w


def posed(points: np.ndarray, w: np.ndarray, centre: np.ndarray, axis: np.ndarray, degrees: float) -> np.ndarray:
    return binding.skin(points, w, centre, binding.rotation(axis, degrees))


def decimate(points: np.ndarray, count: int) -> list[list[float]]:
    keep = np.unique(np.round(np.linspace(0, len(points) - 1, min(count, len(points)))).astype(np.int64))
    return points[keep].round(6).tolist()


def joints_of(params: dict[str, Any], ids: list[str]) -> list[dict[str, Any]]:
    joints = params.get("joints")
    if not isinstance(joints, list) or not joints:
        raise ValueError("The op needs joints: { id, kind, axis?, range }[].")
    out = []
    for joint in joints:
        jid = joint.get("id") if isinstance(joint, dict) else None
        if jid not in ids:
            raise ValueError(f"The joint {jid!r} is not a bone.")
        kind = joint.get("kind")
        if kind not in ("hinge", "ball"):
            raise ValueError(f"The joint {jid!r} needs a kind, hinge or ball.")
        lo, hi = (float(v) for v in joint.get("range", [0, 0]))
        if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
            raise ValueError(f"The joint {jid!r} needs a range [lo, hi] in degrees, lo below hi.")
        axis = joint.get("axis")
        if kind == "hinge" and axis is None:
            raise ValueError(f"The hinge {jid!r} needs its axis.")
        out.append({"id": jid, "kind": kind, "axis": None if axis is None else binding.unit(axis), "range": (lo, hi)})
    return out


def run(job: Job) -> dict[str, Any]:
    import open3d as o3d

    params = job.params or {}
    bones = params.get("bones")
    if not isinstance(bones, list) or not bones:
        raise ValueError("The op needs bones: { id, parent, head, tail, radius }[].")
    ids = [b.get("id") for b in bones]
    if len(set(ids)) != len(ids):
        raise ValueError("Two bones share an id.")
    parents = [ids.index(b["parent"]) if b.get("parent") in ids else -1 for b in bones]
    heads = np.asarray([b["head"] for b in bones], np.float64)
    tails = np.asarray([b["tail"] for b in bones], np.float64)
    radii = np.asarray([float(b.get("radius", 0)) for b in bones])
    if heads.shape != (len(bones), 3) or tails.shape != (len(bones), 3) or not (radii > 0).all():
        raise ValueError("Every bone needs a head, a tail and a positive radius.")
    joints = joints_of(params, ids)
    patches = int(params.get("patches", PATCHES))
    if not PATCH_RANGE[0] <= patches <= PATCH_RANGE[1] or patches % 2:
        raise ValueError(f"patches must be even and lie in [{PATCH_RANGE[0]}, {PATCH_RANGE[1]}], not {patches}.")
    samples = int(params.get("samples", SAMPLES))
    if samples < 3:
        raise ValueError("samples must be at least 3.")

    skin_v, skin_f = load_mesh(job.input(SURFACE))
    cage = load_cage(job.input(CAGE))
    if len(cage["embedTet"]) != len(skin_v):
        raise ValueError(f"The cage embeds {len(cage['embedTet'])} vertices, the surface has {len(skin_v)}.")
    cage_ids = [str(b) for b in cage["boneIds"].tolist()]
    if cage_ids != ids:
        raise ValueError("The cage was made for other bones.")
    capsules = cage["boneCapsules"]
    cage_v, tets = cage["vertices"], cage["tets"]
    free = cage["pinnedBone"] < 0
    shell = tet_edges(tets, free)
    free_ids = np.flatnonzero(free)
    if len(free_ids) == 0:
        raise ValueError("The cage has no shell outside its deep band.")
    from scipy.spatial import cKDTree

    free_tree = cKDTree(cage_v[free_ids])
    skin_edges = binding.edges(skin_f)
    skin_owner = segment_distance(skin_v, heads, tails).argmin(axis=1)
    cage_owner = segment_distance(cage_v, heads, tails).argmin(axis=1)
    rest_skin = flesh.embed(cage_v, tets, cage["embedTet"], cage["embedBary"])
    tolerance = SKIN_TOLERANCE * float(np.linalg.norm(skin_v.max(axis=0) - skin_v.min(axis=0)))

    # The lattice on each bone's head end, snapped to the shell.
    lattice: dict[int, list[tuple[str, int]]] = {}
    patch_out: list[dict[str, Any]] = []
    for b in range(len(ids)):
        direction = tails[b] - heads[b]
        length = float(np.linalg.norm(direction))
        if length < 1e-9:
            continue
        direction /= length
        x, y = basis(direction, np.array([0.0, 0.0, 1.0]))
        r_b = float(capsules[b, 6])
        lattice[b] = []
        for s, t in enumerate(PATCH_STATIONS):
            for a in range(patches // 2):
                phi = 2 * np.pi * a / (patches // 2)
                p = heads[b] + t * length * direction + r_b * (np.cos(phi) * x + np.sin(phi) * y)
                vertex = int(free_ids[free_tree.query(p)[1]])
                pid = f"{ids[b]}:{s}:{a}"
                lattice[b].append((pid, vertex))
                patch_out.append({"id": pid, "bone": ids[b], "position": cage_v[vertex].round(6).tolist()})

    joint_out, bands_out, pairs_out = [], [], []
    unreached = 0
    for j, joint in enumerate(joints):
        job.progress("joints", j, len(joints))
        d = ids.index(joint["id"])
        p = parents[d]
        if p < 0:
            raise ValueError(f"The joint {joint['id']!r} has no parent bone to turn against.")
        centre = heads[d]
        dir_p, dir_d = tails[p] - heads[p], tails[d] - heads[d]
        len_p, len_d = float(np.linalg.norm(dir_p)), float(np.linalg.norm(dir_d))
        dir_p, dir_d = dir_p / len_p, dir_d / len_d
        axis = joint["axis"]
        if axis is None:
            across = np.cross(dir_d, [0.0, 0.0, 1.0])
            axis = binding.unit(across if np.linalg.norm(across) > 1e-6 else np.cross(dir_d, [1.0, 0.0, 0.0]))
        normal = binding.joint_normal(centre, heads[p], tails[d])
        band = BLEND_SCALE * float(max(radii[p], radii[d]))
        moving = subtree(d, parents)
        w_cage = blend(cage_v, cage_owner, moving, p, centre, normal, band)
        angles = np.linspace(joint["range"][0], joint["range"][1], samples)
        joint_out.append({"id": joint["id"], "angles": angles.round(4).tolist()})
        poses = [posed(cage_v, w_cage, centre, axis, float(a)) for a in angles]
        skins = [flesh.embed(v, tets, cage["embedTet"], cage["embedBary"]) for v in poses]

        # 1. Bands across the joint on the skin.
        station = BAND_STATION * min(len_p, len_d)
        xp, yp = basis(dir_p, axis)
        xd, yd = basis(dir_d, axis)
        before = ring(rest_skin, skin_owner == p, centre, -dir_p, station, xp, yp, patches)
        after = ring(rest_skin, np.isin(skin_owner, list(moving)), centre, dir_d, station, xd, yd, patches)
        if before and after:
            sources = sorted(before)
            starts = [before[k] for k in sources]
            rest_d, rest_pred = shortest(rest_skin, skin_edges, starts)
            curves = [shortest(v, skin_edges, starts)[0] for v in skins]
            for row, i in enumerate(sources):
                for k in (i - 1, i, i + 1):
                    target = after.get(k % patches)
                    if target is None or not np.isfinite(rest_d[row, target]):
                        continue
                    lengths = np.array([c[row, target] for c in curves])
                    if not np.isfinite(lengths).all():
                        unreached += 1
                        continue
                    bands_out.append({
                        "joint": joint["id"], "from": int(before[i]), "to": int(target), "vertices": walk(rest_pred[row], target),
                        "lengths": lengths.round(6).tolist(), "lengthChange": float((lengths.max() - lengths.min()) / max(lengths.min(), 1e-12)),
                    })

        # 2. Pairs: proximal head-end patches to distal head-end patches, through the shell.
        origins, inserts = lattice.get(p, []), lattice.get(d, [])
        if not origins or not inserts:
            continue
        starts = [vertex for _, vertex in origins]
        rest_d, rest_pred = shortest(cage_v, shell, starts)
        solved = [shortest(v, shell, starts) for v in poses]
        scenes = [make_scene(s, skin_f) for s in skins]
        rest_scene = make_scene(rest_skin, skin_f)
        theta = np.radians(angles)
        for row, (from_id, _) in enumerate(origins):
            for to_id, target in inserts:
                lengths = np.array([dist[row, target] for dist, _ in solved])
                if not np.isfinite(rest_d[row, target]) or not np.isfinite(lengths).all():
                    unreached += 1
                    continue
                inside = True
                for (_, pred), v, scene in zip(solved, poses, scenes):
                    path = walk(pred[row], target)
                    pts = np.concatenate([v[path], (v[path][1:] + v[path][:-1]) / 2])
                    sd = scene.compute_signed_distance(o3d.core.Tensor(np.ascontiguousarray(pts, np.float32))).numpy()
                    if (sd > tolerance).any():
                        inside = False
                        break
                rest_path = cage_v[walk(rest_pred[row], target)]
                length = float(rest_d[row, target])
                fill = belly_fill(rest_path, length, rest_scene, heads, tails, capsules[:, 6], o3d)
                radius = BELLY_RATIO * length
                pairs_out.append({
                    "joint": joint["id"], "from": from_id, "to": to_id, "lengths": lengths.round(6).tolist(),
                    "momentArm": (-np.gradient(lengths, theta)).round(6).tolist(), "volume": float(np.pi * radius * radius * length / 2),
                    "fill": fill, "inside": inside, "path": decimate(rest_path, PATH_POINTS),
                })
    job.progress("joints", len(joints), len(joints))
    return {"joints": joint_out, "bands": bands_out, "pairs": pairs_out, "patches": patch_out, "unreached": unreached}


def spindle(path: np.ndarray, length: float) -> np.ndarray:
    """Sample points of a belly round a polyline: radius BELLY_RATIO × length × sin(πs) at arc fraction s, the axis too."""
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    total = max(float(arc[-1]), 1e-12)
    out = []
    for k in range(1, BELLY_STATIONS + 1):
        s = k / (BELLY_STATIONS + 1)
        at = s * total
        i = int(min(np.searchsorted(arc, at, side="right") - 1, len(seg) - 1))
        if i < 0 or seg[i] <= 0:
            continue
        direction = (path[i + 1] - path[i]) / seg[i]
        centre = path[i] + (at - arc[i]) * direction
        x, y = basis(direction, np.array([0.0, 0.0, 1.0]))
        r = BELLY_RATIO * length * np.sin(np.pi * s)
        out.append(centre)
        for a in range(BELLY_ANGLES):
            phi = 2 * np.pi * a / BELLY_ANGLES
            out.append(centre + r * (np.cos(phi) * x + np.sin(phi) * y))
    return np.asarray(out).reshape(-1, 3)


def belly_fill(path: np.ndarray, length: float, scene: Any, heads: np.ndarray, tails: np.ndarray, r_b: np.ndarray, o3d: Any) -> float:
    """The share of the belly's samples inside the skin and outside every bone capsule."""
    if len(path) < 2:
        return 0.0
    pts = spindle(path, length)
    if len(pts) == 0:
        return 0.0
    sd = scene.compute_signed_distance(o3d.core.Tensor(np.ascontiguousarray(pts, np.float32))).numpy()
    outside_bone = (segment_distance(pts, heads, tails) > r_b[None]).all(axis=1)
    return float(((sd <= 0) & outside_bone).mean())
