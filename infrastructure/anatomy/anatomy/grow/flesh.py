"""The flesh inside a solved skin: the plan's real bones placed from the carrier's fitted joints, the plan's muscles carried onto
them and grown to fill the skin less a fat prior, and fat as what is left (`docs/grow.md`, Flesh). The skin is never moved.

1. Reference: the plan's skeleton and muscle routing, grown once and kept (`flesh_canon`).
2. Bones: each plan bone carried by its group's similarity (`flesh_place`): length from the joints, girth from the skin. A bone
   with a vertex less than its cover inside the skin is thinned about its long axis, its length kept (SHRINK steps down to
   SHRINK_FLOOR), and the vertices still short of cover are moved in to it; both are counted. The cover is COVER_MM, or where a
   bone runs just under the skin (skull, brow, cheek, nose, jaw, collarbone, iliac crest, kneecap, shin, elbow, knuckles) its
   family's least soft tissue (TISSUE_MM, the skull's scaled with the head): the bone is fitted to the skin offset inward by it
   (a skull plate's outer face, never thinned), so no head shape, a bald one included, puts bone on the skin. The least tissue
   over each family is measured and gated (TISSUE_SHARE of its floor). The skull, face bones and jaw
   fit the head whatever its shape: shifted, scaled and nodded until each part lies under the soft tissue its region needs
   (HEAD_TISSUE_MM: thin over the vault and the face, more under the lips), out of the eyeballs the skin solve left (their
   orbits' centres drawn to the eyeballs').
3. Muscles: every routed fibre carried by its nearby bones' maps, its section scaled by their soft girth; the muscle's room
   is the skin's inside less the fat prior (never less than the cover and half a cell, where a cell's surface may reach), the
   ears, the bones and the thoracic cavity; each cell of the room takes the muscle of its
   nearest fibre surface within reach (`flesh_fill.grow`). Each muscle becomes a surface (red belly, pale tendon), pushed
   COVER_MM inside the skin where smoothing left it short (counted).
4. Fat: its inner boundary is the surface of the muscle and bone cells together, kept out of the eyeballs; its thickness is
   each skin vertex's distance to the nearest tissue (that boundary, every bone and every muscle surface).
Every bone and muscle is kept clear (`flesh_fill.keep_clear`): at least its cover from every skin vertex (a crease of the skin
can reach between a mesh's vertices; it presses them in under it) and out of the eyeballs, so the least fat is the cover by
construction wherever the part is thicker than twice it. The fat's boundary is not pressed: its cells already lie the cover
and half a cell under the skin, and pressing a shell under both sides of a crease (an ear's root, the lips) stretches its
triangles across the crease onto the skin.

Params: `bodyFat` (0–1, default 0.5: the fat prior's scale, `flesh_fill.fat_share`), `muscle` (0–1, default 0.5: how much of
each fibre's section seeds it and how far it grows, `flesh_fill.SEED_SHARE` and `REACH_MM`).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from anatomy.grow import carrier as C
from anatomy.grow import flesh_fill as FF
from anatomy.grow import flesh_place as FP
from anatomy.grow.flesh_canon import Canon

VOXEL_MM = 3.0
COVERAGE_REGIONS = ("torso", "armpit_l", "armpit_r", "arm_l", "arm_r", "leg_l", "leg_r")
BARE_OK = ("clavicle", "patella", "tibia", "fibula", "ulna", "radius", "hip_bone", "sacrum", "coccyx", "skull", "frontal", "parietal",
           "occipital", "temporal", "sphenoid", "ethmoid", "mandible", "maxilla", "zygomatic", "nasal", "metacarpal", "finger", "carpal",
           "scaphoid", "lunate", "triquetrum", "pisiform", "trapezium", "trapezoid", "capitate", "hamate", "toe", "metatarsal", "tarsal",
           "talus", "calcaneus", "navicular", "cuboid", "cuneiform", "hyoid", "malleus", "incus", "stapes")  # bone a body shows under the
# skin: the collarbones, the kneecaps, the shin's front edge, the forearm bones' edges, the hip's crest, the sacrum, the head, the
# hands and the feet (the sternum's midline strip and the spine's tips by their place, `windows`)
FAT_DEPTH_SHARE = 0.35  # the most of the depth from the skin to the bone under it the fat prior may take
COVER_NEAR_MM = 15.0  # a room cell no muscle reached, this near a bone a body covers, is covered by the nearest muscle
COVER_REACH_MM = 45.0  # within this of its fibre
JOINT_END = 0.12  # the share of a femur's or humerus' length at each end that lies under the skin at its joint
STERNUM_STRIP_MM = 12.0  # the sternum shows this far either side of the midline
SPINE_STRIP_MM = 8.0  # the spine's tips this far
WINDOWS_LIMIT = 0.02  # the share of the coverage regions' skin with a bone a body covers nearer than any muscle
PAIR_LIMIT = 0.35  # one muscle's left/right difference, share of their mean
PAIR_ABS_CM3 = 3.0  # a pair that differs by less is not compared
PAIR_MIN_CM3 = 4.0
COVER_MM = 2.0  # nothing of bone or muscle closer to the skin than this
THIN_TOLERANCE_MM = 0.1  # a vertex this close to the deepest point of its part is in the part's middle
SHRINK = 0.96
SHRINK_FLOOR = 0.7
MAX_LAYERS_MB = 30.0
LR_LIMIT = 0.08  # left/right volume difference, share of the mean
FAT_FLOOR_MM = 0.5  # the least fat any gated region may have
UNGATED = ("ear", "fingers", "toes", "lips")  # finer than the 3 mm cells resolve: measured, not gated
GROWN_SHARE = 0.85  # the share of the plan's muscles that must get room
BUDGET = {"bones": 240_000, "muscles": 420_000, "fat": 110_000}
BONE_COLOR = (0.93, 0.9, 0.82)
MUSCLE_COLOR = (0.66, 0.14, 0.13)
TENDON_COLOR = (0.9, 0.86, 0.78)
FAT_COLOR = (0.98, 0.9, 0.55)
SKIN_COLOR = (0.82, 0.76, 0.72)
LUMBAR = {"l1": 1.0, "l2": 1.0, "l3": 1.0, "l4": 1.0, "l5": 0.5}  # the share of the back's curve each lumbar vertebra follows
TURNING = {"pelvis": (1,), "head": (0,)}  # frame axes a group may turn about as it settles: the pelvis tilts about
# the hips' line, the head nods
HEAD_TISSUE_MM = {"head": 5.0, "scalp": 5.0, "face": 6.0, "lid": 4.0, "lips": 10.0, "ear": 5.0, "neck": 6.0}
# soft tissue over the skull, face bones and jaw (thin over the forehead, cheekbones, nose bridge and chin; the lips over the
# teeth); the cover is the floor everywhere
TISSUE_MM = {  # the least soft tissue (skin, fat, muscle) over a bone where it runs just under the skin: the low end of adult
    # tissue-depth tables, the skull's scaled with the head (HEAD_SCALE_RANGE); every bone of a family is fitted to the skin
    # offset inward by it, so no head or limb shape puts bone on or outside the skin
    "cranium": 4.0, "brow": 4.0, "cheek": 3.5, "nose": 2.5, "jaw": 3.5, "collarbone": 3.5, "hip": 3.0, "knee": 3.5,
    "shin": 3.0, "elbow": 3.0, "knuckles": 2.5,
}  # the skull's at a head the carrier's size (its box without the ears against the default fit's)
SKULL = ("cranium", "brow", "cheek", "nose", "jaw")
FAMILY = {"frontal": "brow", "parietal": "cranium", "occipital": "cranium", "temporal": "cranium", "sphenoid": "cranium",
          "zygomatic": "cheek", "nasal": "nose", "mandible": "jaw", "clavicle": "collarbone", "hip_bone": "hip",
          "patella": "knee", "tibia": "shin", "ulna": "elbow"}
HEAD_SCALE_RANGE = (0.75, 1.5)
TISSUE_SHARE = 0.95  # the least tissue a family may end with, as a share of its floor (the gate)
EYE_RADIUS_MM = (4.0, 25.0)  # an eyeball outside this is not trusted as one
INNER_SURFACES = ("mouth", "eye_socket_l", "eye_socket_r")  # skin that lines a cavity: no fat is measured there

Say = Callable[[str, str, float, float], None]


def metric(id: str, label: str, value: float, unit: str, group: str) -> dict:
    return {"id": id, "label": label, "value": float(value), "unit": unit, "group": group}


def gate(id: str, label: str, value: float, limit: float, unit: str, comparison: str, hint: str) -> dict:
    ok = value <= limit if comparison == "<=" else value >= limit
    return {"id": id, "label": label, "ok": bool(ok), "value": float(value), "limit": float(limit), "unit": unit,
            "comparison": comparison, "hint": hint}


def params_of(p: dict | None) -> dict[str, float]:
    """The op's params checked: bodyFat and muscle, each 0–1 (default 0.5)."""
    p = dict(p or {})
    out = {}
    for key in ("bodyFat", "muscle"):
        v = p.pop(key, 0.5)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.0 <= float(v) <= 1.0:
            raise ValueError(f"{key} must be a number from 0 to 1, not {v!r}.")
        out[key] = float(v)
    if p:
        raise ValueError(f"Unknown params: {', '.join(sorted(p))}; the flesh stage takes bodyFat and muscle.")
    return out


def skeleton_heads(doc: dict | None, bones: tuple[str, ...]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]] | None:
    """skeleton.json's bone heads and tails (metres) by carrier bone name: {"bones": [{name, head, tail}, ...]} or {"bones":
    {name: {head, tail}}}; None when it has none of the carrier's bones."""
    if not doc:
        return None
    rows = doc.get("bones")
    if isinstance(rows, dict):
        rows = [{"name": k, **v} for k, v in rows.items()]
    if not isinstance(rows, list):
        return None
    heads, tails = {}, {}
    for r in rows:
        if isinstance(r, dict) and r.get("name") in bones and r.get("head") is not None and r.get("tail") is not None:
            heads[r["name"]] = np.asarray(r["head"], np.float64)
            tails[r["name"]] = np.asarray(r["tail"], np.float64)
    return (heads, tails) if heads else None


@dataclass
class Layers:
    bones: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)  # plan bone → (V mm, F)
    muscles: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = field(default_factory=dict)  # → (V, F, tendon share)
    fat: tuple[np.ndarray, np.ndarray] | None = None
    skin: tuple[np.ndarray, np.ndarray] | None = None
    thickness: np.ndarray | None = None
    metrics: list[dict] = field(default_factory=list)
    gates: list[dict] = field(default_factory=list)
    report: dict[str, Any] = field(default_factory=dict)


def family(bone: str) -> str | None:
    """The bone's family in TISSUE_MM (a bone that runs just under the skin somewhere), or None."""
    base = bone[:-2] if bone.endswith(("_L", "_R")) else bone
    return "knuckles" if base.startswith("metacarpal") else FAMILY.get(base)


def tissue_floors(head_scale: float) -> dict[str, float]:
    """Each family's least soft tissue (mm): TISSUE_MM, the skull's scaled with the head (held to HEAD_SCALE_RANGE), never less
    than the cover."""
    k = float(np.clip(head_scale, *HEAD_SCALE_RANGE))
    return {f: max(COVER_MM, v * (k if f in SKULL else 1.0)) for f, v in TISSUE_MM.items()}


def bone_tissue(points: np.ndarray, bones: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict[str, float]:
    """The least distance (mm) from the skin's points to each family's bones: the soft tissue over them where it is thinnest."""
    import open3d as o3d

    groups: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for b, (V, F) in bones.items():
        f = family(b)
        if f is not None and len(F):
            groups.setdefault(f, []).append((V, F))
    out = {}
    q = o3d.core.Tensor(np.ascontiguousarray(points, np.float32))
    for f, items in sorted(groups.items()):
        scene = o3d.t.geometry.RaycastingScene()
        for V, F in items:
            scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(V, np.float32)), o3d.core.Tensor(np.ascontiguousarray(F, np.uint32)))
        out[f] = float(scene.compute_distance(q).numpy().min())
    return out


def _shrink_inside(V: np.ndarray, skin: FF.Surface, cover: float = COVER_MM, thin: bool = True) -> tuple[np.ndarray, bool, int]:
    """A bone thinned about its long axis (its length kept; with `thin`) until `cover` inside the skin (to SHRINK_FLOOR), then
    its vertices still short of cover moved in (`flesh_fill.Surface.push`: the bone fitted to the skin offset inward by the
    cover), and any a normal cannot bring in to the deepest point on its way to the bone's axis; (vertices, thinned, vertices
    moved in). A skull plate is never thinned: its outer face is fitted to the offset skin where it is short."""
    if (skin.sd(V) <= -cover).all():
        return V, False, 0
    c = V.mean(axis=0)
    _, _, vt = np.linalg.svd(V - c, full_matrices=False)
    axis = vt[0]
    rel = V - c
    along = np.outer(rel @ axis, axis)
    s = 1.0
    out = V
    while thin and s > SHRINK_FLOOR:
        s *= SHRINK
        out = c + along + (rel - along) * s
        if (skin.sd(out) <= -cover).all():
            return out, True, 0
    out, moved = skin.push(out, cover)
    short = np.nonzero(skin.sd(out) > -cover + 0.02)[0]
    if len(short):  # where no normal brings them in: the deepest point on the way to the bone's own axis
        t = np.clip((out[short] - c) @ axis, ((V - c) @ axis).min(), ((V - c) @ axis).max())
        out[short] = skin.toward(out[short], c + np.outer(t, axis))
    short = np.nonzero(skin.sd(out) > -cover + 0.02)[0]
    if len(short):  # still short: the deepest place within NEAR_MM
        out[short] = skin.deepest_near(out[short])
    return out, True, moved


def closed_skin(skin_m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(the skin in mm, the same with the mouth and the eye sockets closed: the volume the flesh fills, the skin piece's faces)."""
    car = C.load()
    faces = car.faces.astype(np.int64)
    skin_faces = faces[np.all(np.isin(faces, car.regions["skin"]), axis=1)]
    raw = np.asarray(skin_m, np.float64) * 1000.0
    return raw, FF.closed(raw, faces, car.regions), skin_faces


def eyeballs(raw: np.ndarray, skin: FF.Surface) -> list[tuple[np.ndarray, float]]:
    """The carrier's eyeballs as the skin solve left them (centre, radius mm; left then right), each kept when it is a
    plausible ball inside the head."""
    car = C.load()
    out = []
    for name in ("eyeball_l", "eyeball_r"):
        ids = car.regions.get(name)
        if ids is None or len(ids) < 8:
            continue
        c = raw[ids].mean(axis=0)
        r = float(np.linalg.norm(raw[ids] - c, axis=1).mean())
        if EYE_RADIUS_MM[0] <= r <= EYE_RADIUS_MM[1] and skin.sd(c[None])[0] < 0:
            out.append((c, r))
    return out


def head_depth(SV: np.ndarray) -> tuple[cKDTree, np.ndarray]:
    """The soft tissue each head skin vertex needs over bone (mm, HEAD_TISSUE_MM by region) and a tree of those vertices."""
    car = C.load()
    names = FF.region_of(len(SV), car.regions)
    for k in ("eye_l", "eye_r"):
        names[car.regions[k]] = "lid"
    ids = np.concatenate([car.regions[k] for k in ("head", "neck") if k in car.regions])
    depth = np.array([HEAD_TISSUE_MM.get(str(n), HEAD_TISSUE_MM["head"]) for n in names[ids]])
    return cKDTree(SV[ids]), depth


def place_bones(canon: Canon, SV: np.ndarray, skin: FF.Surface, fit: dict, skeleton: dict | None, out: Layers, say: Say,
                show: Callable[..., None] = lambda *a: None, clear: FF.Clearance | None = None) -> dict[str, Any]:
    """Steps 1–2 of the module docstring on the closed skin (SV mm, `skin` its surface): the maps (`flesh_place.place`, the
    trunk's depth and width fitted, every group settled inside; the skull with the soft tissue each part of the head needs,
    HEAD_TISSUE_MM, and out of the eyeballs) and every bone placed into `out.bones`, kept clear of the skin by `clear`; the
    report into `out.report`."""
    car = C.load()
    say("place", "Placing the bones from the fitted joints", 0, 1)
    posed = C.pose(fit)
    char = FP.body_of(posed, car.bones)
    given = skeleton_heads(skeleton, car.bones)
    if given is not None:
        for name, h in given[0].items():
            char.heads[name] = h * 1000.0
            char.tails[name] = given[1][name] * 1000.0
    char.vertices = SV
    ref_pose = fit.get("pose") if fit.get("pose") in C.POSES else "t"
    ref = FP.body_of(C.pose(C.default_fit(1.62, ref_pose)), car.bones)
    boxes = {}
    for i, b in enumerate(canon.bone_names):
        v = canon.bone_V[canon.bone_of_vertex == i]
        if len(v):
            boxes[b] = (v.min(axis=0).astype(np.float64), v.max(axis=0).astype(np.float64))
    maps = FP.place(canon.joints, boxes, char, ref, car.bones, car.weights, car.regions)
    out.report["girth"] = maps["girth"]
    members: dict[str, list[int]] = {}
    for i, b in enumerate(canon.bone_names):
        if b in maps["bone"] and b not in maps["neck"] and b not in LUMBAR:  # the lumbar spine follows the back (below)
            members.setdefault(maps["bone"][b], []).append(i)
    torso = SV[np.setdiff1d(car.regions["torso"], np.concatenate([car.regions[k] for k in ("breast_l", "breast_r")]))]
    for gid in ("pelvis", "thorax"):
        bm, sm = maps["groups"][gid]
        P = bm(canon.bone_V[np.isin(canon.bone_of_vertex, members.get(gid, []))].astype(np.float64))
        sc, sh, rep = FP.trunk_fit(P, torso, width=gid == "thorax")
        maps["groups"][gid] = (bm.then(np.zeros(3), sc, sh, world=True), sm.then(np.zeros(3), sc, sh, world=True))
        out.report.setdefault("trunk", {})[gid] = rep
    settled = {}
    height = float(np.ptp(SV[:, 1]))
    for k, (gid, idx) in enumerate(sorted(members.items())):
        say("place", "Settling each bone group inside the skin", k, len(members))
        bm, sm = maps["groups"][gid]
        P = bm(canon.bone_V[np.isin(canon.bone_of_vertex, idx)].astype(np.float64))
        locks = {"head": ((0,), ()), "pelvis": ((0, 1), (0,)), "thorax": ((0, 1), (0,))}.get(gid, ((0,), (0,)))
        pivot = bm(0.5 * (canon.joints["hip_L"] + canon.joints["hip_R"])) if gid == "pelvis" else None
        depth, balls, anchors = None, [], []
        if gid == "head":
            tree, need = head_depth(SV)
            depth = need[tree.query(P)[1]]
            balls = clear.spheres if clear is not None else []
            if clear is not None and len(clear.eyes) == 2:  # the orbits' centres to the eyeballs' (left, right)
                orbits = [canon.landmarks.get(f"orbit_center_{s}") for s in ("L", "R")]
                if all(o is not None for o in orbits):
                    anchors = [(bm(o), e) for o, (e, _) in zip(orbits, clear.eyes)]
        c, sc, sh, rot, rep = FP.settle(P, skin, COVER_MM, bm.frame, *locks, turn=TURNING.get(gid, ()), pivot=pivot,
                                        depth=depth, spheres=balls, anchors=anchors, reach=FP.reach_of(P, bm.frame, height))
        maps["groups"][gid] = (bm.then(c, sc, sh, turn=rot), sm.then(c, sc, sh, turn=rot))
        if rep["before"] > 0 or gid == "head":
            settled[gid] = {**rep, "shiftMm": [round(float(x), 1) for x in sh], "scale": [round(float(x), 3) for x in sc]}
    out.report["settled"] = settled
    # the lumbar vertebrae follow the back's own curve (a sway back or a flat one): each spinous process BACK_MM under the
    # midline skin at its height, half of it at L5 (held by the sacrum)
    back = torso[np.abs(torso[:, 0]) < FP.MIDLINE_MM]
    follow = {}
    for b, share in LUMBAR.items():
        i = canon.bone_names.index(b) if b in canon.bone_names else -1
        if i < 0 or not len(back):
            continue
        bm, sm = maps["groups"][maps["bone"][b]]
        V = bm(canon.bone_V[canon.bone_of_vertex == i].astype(np.float64))
        band = back[(back[:, 1] >= V[:, 1].min()) & (back[:, 1] <= V[:, 1].max())]
        if len(band) < 3:
            continue
        dz = share * (float(band[:, 2].min()) + FP.BACK_MM - float(V[:, 2].min()))
        gid = f"spine_{b}"
        shift = np.array([0.0, 0.0, dz])
        maps["groups"][gid] = (bm.then(np.zeros(3), np.ones(3), shift, world=True),
                               sm.then(np.zeros(3), np.ones(3), shift, world=True))
        maps["bone"][b] = gid
        follow[b] = round(dz, 1)
    out.report["lumbarShiftMm"] = follow

    # the head's size against the carrier's as designed (its box without the ears, per axis, geometric mean)
    ears = np.concatenate([car.regions[k] for k in ("ear_l", "ear_r") if k in car.regions])
    hid = np.setdiff1d(car.regions["head"], ears)
    ratio = np.ptp(SV[hid], axis=0) / np.maximum(np.ptp(ref.vertices[hid], axis=0), 1e-6)
    head_scale = float(np.exp(np.mean(np.log(np.maximum(ratio, 1e-6)))))
    floors = tissue_floors(head_scale)
    out.report["tissueFloorMm"] = {k: round(v, 2) for k, v in floors.items()}
    out.report["headScale"] = round(head_scale, 3)
    shrunk, moved = [], 0
    n = len(canon.bone_names)
    first = True
    for i, b in enumerate(canon.bone_names):
        say("bones", "Bones inside the skin", i, n)
        V, F = canon.bone_mesh(i)
        if not len(F) or b not in maps["bone"] and b not in maps["neck"]:
            continue
        V = FP.bone_map(maps, b, V)
        fam = family(b)
        cover = floors.get(fam, COVER_MM) if fam is not None else COVER_MM
        V, was, k = _shrink_inside(V, skin, cover, thin=fam not in SKULL)
        if clear is not None:
            V, kc = FF.keep_clear(V, F, skin, clear, cover)
            k += kc
            was = was or kc > 0
        if was:
            shrunk.append(b)
        moved += k
        out.bones[b] = (V, F)
        show("bone", b, V, F, "bone" if first else None)
        first = False
    out.report["bonesShrunk"] = shrunk
    out.report["boneVerticesMoved"] = moved

    return maps


def flesh(canon: Canon, skin_m: np.ndarray, fit: dict, skeleton: dict | None, p: dict[str, float], say: Say,
          show: Callable[[str, str, np.ndarray, np.ndarray, str | None], None] = lambda *a: None) -> Layers:
    """Bones, muscles and fat inside the skin (vertices in metres on the carrier's topology). `say(step, label, done, total)`
    reports progress; `show(layer, name, V mm, F, replaces)` sees each part as it is made."""
    out = Layers()
    t_all = time.monotonic()
    seconds: dict[str, float] = {}
    car = C.load()
    skin_ids = car.regions["skin"]
    faces = car.faces.astype(np.int64)
    raw, SV, skin_faces = closed_skin(skin_m)
    out.skin = (raw, skin_faces)
    skin = FF.Surface(SV, skin_faces)
    spheres = eyeballs(raw, skin)
    inward = -skin.sign * FF.vertex_normals(SV, skin_faces)[skin_ids]
    clear = FF.Clearance(SV[skin_ids], spheres, COVER_MM, inward, skin)
    out.report["eyeballs"] = [{"centre": [round(float(x), 1) for x in c], "radiusMm": round(r, 1)} for c, r in spheres]

    t0 = time.monotonic()
    maps = place_bones(canon, SV, skin, fit, skeleton, out, say, show, clear)
    seconds["place+bones"] = time.monotonic() - t0

    # ------------------------------------------------------------------ the room
    t0 = time.monotonic()
    say("room", "Measuring the room inside the skin", 0, 3)
    grid = FF.Grid.around(SV[skin_ids], VOXEL_MM, mirror=True)
    inner = FF.inside(grid, SV, skin_faces)
    bone_mask = np.zeros(grid.shape, bool)
    rib_mask = np.zeros(grid.shape, bool)
    for b, (V, F) in out.bones.items():
        FF.mark(grid, bone_mask, V, F)
        base = b.rsplit("_", 1)[0] if b.endswith(("_L", "_R")) else b
        if base.startswith("rib") or base in ("sternum",) or (base.startswith("t") and base[1:].isdigit()):
            FF.mark(grid, rib_mask, V, F)
    say("room", "Measuring the room inside the skin", 1, 3)
    prior = FF.fat_prior(SV, faces, car.regions, p["bodyFat"])
    cells = np.argwhere(inner)
    P = grid.centres(cells)
    depth = ndimage.distance_transform_edt(inner, sampling=grid.h)[inner]
    near = depth < float(prior.max()) + 2.0 * grid.h
    tree = cKDTree(SV[skin_ids])
    exact = depth.copy()
    if near.any():
        exact[near] = FF.thickness(P[near], SV, skin_faces)
    _, nv = tree.query(P)
    # a cell's surface lies up to half a cell past its centre: the room starts the cover and half a cell under the skin even
    # where the fat prior is thinner (a lean body's scalp), and the ears (skin over cartilage) hold no muscle
    ears = np.isin(skin_ids[nv], np.concatenate([car.regions[k] for k in ("ear_l", "ear_r") if k in car.regions]))
    # the fat prior is never more than FAT_DEPTH_SHARE of the depth from the skin to the bone under it (a lean flank keeps its
    # muscle over the ribs), never less than the cover
    d_bone = ndimage.distance_transform_edt(~bone_mask, sampling=grid.h)[tuple(cells.T)]
    fat_here = np.minimum(prior[skin_ids][nv], FAT_DEPTH_SHARE * (exact + d_bone))
    room_cells = (exact > np.maximum(fat_here, COVER_MM + 0.5 * grid.h)) & ~ears
    room = np.zeros(grid.shape, bool)
    rc = cells[room_cells]
    room[rc[:, 0], rc[:, 1], rc[:, 2]] = True
    cavity = FF.thoracic_cavity(rib_mask)
    room &= ~bone_mask & ~cavity
    for c, r in clear.spheres:  # the eyeballs and the room around them
        i0 = np.maximum(grid.index(c - r - 2 * grid.h), 0)
        i1 = np.minimum(grid.index(c + r + 2 * grid.h) + 1, np.array(grid.shape))
        box = np.stack(np.meshgrid(*[np.arange(a, b) for a, b in zip(i0, i1)], indexing="ij"), -1).reshape(-1, 3)
        box = box[np.linalg.norm(grid.centres(box) - c, axis=1) < r + grid.h]
        room[tuple(box.T)] = False
    room &= room[::-1]  # a muscle has the room both sides have: the two sides of a body grow alike
    say("room", "Measuring the room inside the skin", 3, 3)
    seconds["room"] = time.monotonic() - t0

    # ------------------------------------------------------------------ muscles
    t0 = time.monotonic()
    say("carry", "Carrying the muscles onto the bones", 0, 1)
    btree = cKDTree(canon.bone_V.astype(np.float64))
    fP, soft = FP.blend(maps, btree, canon.bone_of_vertex, canon.bone_names, canon.fibre_points)
    S = len(canon.fibre_muscle)
    counts = np.diff(canon.fibre_start)
    fibre_of = np.repeat(np.arange(S), counts)
    s_arc = np.concatenate([np.linspace(0.0, 1.0, c) if c > 1 else np.zeros(c) for c in counts])
    span = canon.fibre_span[fibre_of]
    belly = (s_arc >= span[:, 0] - 1e-6) & (s_arc <= span[:, 1] + 1e-6)
    radius = 0.5 * (canon.fibre_rx + canon.fibre_ry).astype(np.float64) * soft
    fib = FF.Fibres(fP, radius, canon.fibre_muscle[fibre_of].astype(np.int64), s_arc, belly, fibre_of)
    seconds["carry"] = time.monotonic() - t0
    t0 = time.monotonic()
    say("grow", "Growing the muscles to fill the skin", 0, 1)
    side = np.array([1 if m.endswith("_L") else -1 if m.endswith("_R") else 0 for m in canon.muscle_names])
    labels, tendon = FF.grow(grid, room, fib, p["muscle"], side)
    # the cells over a bone a body covers that no muscle reached (a tendon's thin reach at its origin, a gap between fans) are
    # covered by the nearest muscle within COVER_REACH_MM of it, whatever its belly: the layer over a bone is never bare
    cov = np.zeros(grid.shape, bool)
    for b, (V, F) in out.bones.items():
        base = b[:-2] if b.endswith(("_L", "_R")) else b
        if base.startswith(BARE_OK):
            continue
        if len(base) > 1 and base[0] in "ctl" and base[1:].isdigit():  # a vertebra: its laminae are covered, its tips may show
            keep = np.all(np.abs(V[F][:, :, 0]) > SPINE_STRIP_MM, axis=1)
            if keep.any():
                FF.mark(grid, cov, V, F[keep])
            continue
        if base == "sternum":
            V = V[np.abs(V[:, 0]) > STERNUM_STRIP_MM]
            if not len(V):
                continue
            keep = np.all(np.isin(F, np.nonzero(np.isin(np.arange(len(out.bones[b][0])), np.nonzero(np.abs(out.bones[b][0][:, 0]) > STERNUM_STRIP_MM)[0]))[0]), axis=1)
            V, F = out.bones[b][0], out.bones[b][1][keep]
            if not len(F):
                continue
        FF.mark(grid, cov, V, F)
    near_cov = (ndimage.distance_transform_edt(~cov, sampling=grid.h) <= COVER_NEAR_MM) & (labels < 0) & room
    extra, extra_tendon = FF.grow(grid, room, fib, p["muscle"], side, only=near_cov, reach_all=COVER_REACH_MM)
    take = near_cov & (extra >= 0)
    labels = np.where(take, extra, labels)
    tendon = np.where(take, extra_tendon, tendon)
    out.report["coverCells"] = int(take.sum())
    twin = np.array([list(canon.muscle_names).index(n[:-2] + ("_R" if n.endswith("_L") else "_L")) if n.endswith(("_L", "_R")) and
                     n[:-2] + ("_R" if n.endswith("_L") else "_L") in canon.muscle_names else k for k, n in enumerate(canon.muscle_names)])
    labels, tendon = FF.alike(labels, tendon, twin)  # the left's labels mirrored onto the right
    seconds["grow"] = time.monotonic() - t0

    t0 = time.monotonic()
    names = canon.muscle_names
    have = np.bincount(labels[labels >= 0], minlength=len(names))
    order = np.argsort([canon.muscle_layer[k] for k in range(len(names))], kind="stable")
    muscle_moved = 0
    first = True
    boxes_k = ndimage.find_objects(labels + 1, max_label=len(names))
    pad = 4
    for c, k in enumerate(order):
        say("muscles", "Shaping each muscle", c, len(order))
        if have[k] < 2 or boxes_k[k] is None:
            continue
        lo = np.array([max(sl.start - pad, 0) for sl in boxes_k[k]])
        hi = np.array([min(sl.stop + pad, n_) for sl, n_ in zip(boxes_k[k], grid.shape)])
        crop = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
        sub = FF.Grid(grid.lo + lo * grid.h, grid.h, tuple(int(x) for x in hi - lo))  # type: ignore[arg-type]
        mine = labels[crop] == k
        V, F = FF.mesh_mask(sub, mine, room=room[crop])
        if not len(F):
            continue
        V, m = FF.keep_clear(V, F, skin, clear, COVER_MM)
        short = np.nonzero(skin.sd(V) > -COVER_MM + 0.02)[0]
        if len(short):  # where no normal brings them in: the deepest point on the way to the muscle's middle
            V[short] = skin.toward(V[short], np.tile(V.mean(axis=0), (len(short), 1)))
        muscle_moved += m
        idx = ((V - sub.lo) / sub.h).T
        share = ndimage.map_coordinates(ndimage.gaussian_filter((tendon[crop] & mine).astype(np.float32), 1.0), idx, order=1,
                                        mode="nearest")
        own = ndimage.map_coordinates(ndimage.gaussian_filter(mine.astype(np.float32), 1.0), idx, order=1, mode="nearest")
        out.muscles[names[k]] = (V, F, np.clip(share / np.maximum(own, 1e-3), 0.0, 1.0))
        show("muscle", names[k], V, F, "muscle" if first else None)
        first = False
    out.report["muscleVerticesMoved"] = muscle_moved
    seconds["muscles"] = time.monotonic() - t0

    # ------------------------------------------------------------------ fat
    t0 = time.monotonic()
    say("fat", "Fat: what is left under the skin", 0, 1)
    V, F = FF.mesh_mask(grid, (labels >= 0) | bone_mask, iso=0.5, blur=1.0)
    V, fat_moved = clear.out_of_spheres(V)
    out.fat = (V, F)
    show("fat", "fat", V, F, "fat")
    tissue = [(V, F)] + list(out.bones.values()) + [(m[0], m[1]) for m in out.muscles.values()]
    base = np.cumsum([0] + [len(t[0]) for t in tissue])[:-1]
    out.thickness = FF.thickness(SV, np.concatenate([t[0] for t in tissue]),
                                 np.concatenate([t[1] + b for t, b in zip(tissue, base)]))
    out.report["fatVerticesMoved"] = fat_moved
    seconds["fat"] = time.monotonic() - t0

    # ------------------------------------------------------------------ measures
    say("measure", "Measuring", 0, 1)
    h3 = grid.h ** 3 / 1000.0  # cm3 per cell
    side = lambda name: name[-1] if name.endswith(("_L", "_R")) else None  # noqa: E731
    vol = {"L": 0.0, "R": 0.0}
    for k, name in enumerate(names):
        s = side(name)
        if s:
            vol[s] += float(have[k]) * h3
    bone_vol = {"L": 0.0, "R": 0.0}
    for b, (V, F) in out.bones.items():
        s = side(b)
        if s:
            bone_vol[s] += FF.mesh_volume(V, F) / 1000.0
    region = FF.region_of(len(SV), car.regions)
    outer = np.setdiff1d(skin_ids, np.concatenate([car.regions[k] for k in INNER_SURFACES if k in car.regions]))
    least = FF.region_minimum(out.thickness, region, outer)
    def short_of(V: np.ndarray) -> tuple[int, int]:
        """(vertices short of the cover, of them those already at the deepest place within NEAR_MM: the part is thinner than
        twice the cover there)."""
        sd = skin.sd(V)
        bad = np.nonzero(sd > -COVER_MM + 0.02)[0]
        if not len(bad):
            return 0, 0
        middle = skin.sd(skin.deepest_near(V[bad])) >= sd[bad] - THIN_TOLERANCE_MM
        return int(len(bad) - middle.sum()), int(middle.sum())

    rows = {b: short_of(V) for b, (V, _) in out.bones.items()}
    bone_out = sum(r[0] for r in rows.values())
    bone_thin = sum(r[1] for r in rows.values())
    out.report["bonesShort"] = {b: r for b, r in rows.items() if r[0] or r[1]}
    rows_m = [short_of(V) for V, _, _ in out.muscles.values()]
    muscle_out = sum(r[0] for r in rows_m)
    muscle_thin = sum(r[1] for r in rows_m)
    grown = int((have > 0).sum())
    trunk = np.intersect1d(np.concatenate([car.regions[k] for k in COVERAGE_REGIONS if k in car.regions]), outer)
    open_, owner = windows(raw[trunk], out.bones, out.muscles)
    win_share = float(open_.mean()) if len(open_) else 0.0
    win_by: dict[str, int] = {}
    for n in np.array(owner, dtype=object)[open_] if len(open_) else []:
        win_by[str(n)] = win_by.get(str(n), 0) + 1
    out.report["windows"] = {"sharePct": round(100 * win_share, 2), "byBone": dict(sorted(win_by.items(), key=lambda kv: -kv[1])[:10])}
    pairs = pair_balance({names[k]: float(have[k]) * h3 for k in range(len(names))})
    out.report["musclePairs"] = [[n, round(a, 1), round(b, 1), round(100 * e, 1)] for n, a, b, e in pairs[:12]]
    tissue = bone_tissue(SV[outer], out.bones)
    floors = {k: v for k, v in tissue_floors(out.report.get("headScale", 1.0)).items() if k in tissue}
    out.report["seconds"] = {k: round(v, 2) for k, v in seconds.items()}
    out.report["leastFatMm"] = {k: round(v, 2) for k, v in least.items()}
    out.report["boneTissueMm"] = {k: round(v, 2) for k, v in tissue.items()}
    out.report["muscleCm3"] = {k: round(v, 1) for k, v in vol.items()}
    out.report["missingMuscles"] = [names[k] for k in range(len(names)) if have[k] == 0]

    mm = out.metrics
    mm.append(metric("bones", "Bones placed", len(out.bones), "", "bones"))
    mm.append(metric("bonesShrunk", "Bones thinned to fit", len(out.report["bonesShrunk"]), "", "bones"))
    mm.append(metric("boneVerticesMoved", "Bone vertices moved inside", out.report["boneVerticesMoved"], "", "bones"))
    mm.append(metric("boneThin", "Bone vertices in the middle of a part thinner than 4 mm", bone_thin, "", "bones"))
    mm.append(metric("muscles", "Muscles grown", grown, "", "muscle"))
    mm.append(metric("muscleL", "Muscle volume, left", vol["L"], "cm³", "muscle"))
    mm.append(metric("muscleR", "Muscle volume, right", vol["R"], "cm³", "muscle"))
    mm.append(metric("muscleTotal", "Muscle volume", float(have.sum()) * h3, "cm³", "muscle"))
    mm.append(metric("muscleVerticesMoved", "Muscle vertices moved inside", muscle_moved, "", "muscle"))
    mm.append(metric("muscleThin", "Muscle vertices in the middle of a part thinner than 4 mm", muscle_thin, "", "muscle"))
    mm.append(metric("fatMean", "Fat thickness, mean", float(out.thickness[outer].mean()), "mm", "fat"))
    for k, v in sorted(least.items()):
        mm.append(metric(f"fatLeast_{k}", f"Least fat, {k}", v, "mm", "fat"))
    for k, v in sorted(tissue.items()):
        mm.append(metric(f"boneTissue_{k}", f"Least soft tissue over bone, {k} (at least {floors[k]:.1f})", v, "mm", "bones"))
    gated = {k: v for k, v in least.items() if k not in UNGATED}
    worst = min(gated, key=gated.get) if gated else "none"
    lr_m = FF.lr_difference(vol["L"], vol["R"])
    lr_b = FF.lr_difference(bone_vol["L"], bone_vol["R"])
    g = out.gates
    g.append(gate("bonesInside", "Bone vertices closer than 2 mm to the skin", bone_out, 0, "", "<=",
                  "A bone still reaches the skin: its group's girth or the joints put it outside the body. (A vertex in "
                  "the middle of a part thinner than 4 mm, a slim finger or toe, is counted apart: no depth is deeper.)"))
    g.append(gate("musclesInside", "Muscle vertices closer than 2 mm to the skin", muscle_out, 0, "", "<=",
                  "A muscle surface reaches the skin (vertices in the middle of a part thinner than 4 mm are counted apart)."))
    share = {k: tissue[k] / floors[k] for k in tissue}
    thinnest = min(share, key=share.get) if share else "none"
    g.append(gate("boneTissue", f"Soft tissue over bone, share of its least (worst: {thinnest}, "
                  f"{tissue.get(thinnest, 0.0):.1f} of {floors.get(thinnest, 0.0):.1f} mm)", 100.0 * share.get(thinnest, 1.0),
                  100.0 * TISSUE_SHARE, "%", ">=",
                  "A bone lies closer to the skin than the soft tissue over it can be (skull, jaw, shin, elbow, knuckles, "
                  "collarbone): the skin there is thinner than twice that tissue, or its bone could not be fitted under it."))
    g.append(gate("fatLeast", f"Least fat (worst: {worst})", gated.get(worst, 0.0), FAT_FLOOR_MM, "mm", ">=",
                  "Muscle or bone lies almost on the skin there."))
    g.append(gate("muscleSymmetry", "Left and right muscle volume differ by", 100 * lr_m, 100 * LR_LIMIT, "%", "<=",
                  "The two sides grew differently: the skin or the joints are lopsided."))
    top = pairs[0] if pairs else ("none", 0.0, 0.0, 0.0)
    g.append(gate("musclePairs", f"Left and right of one muscle differ (worst: {top[0]}, {top[1]:.1f} and {top[2]:.1f} cm³; pairs "
                  f"differing by under {PAIR_ABS_CM3:g} cm³ are not compared)", 100.0 * top[3], 100.0 * PAIR_LIMIT, "%", "<=",
                  "One side of a muscle grew where the same room on the other side went to its neighbour."))
    g.append(gate("windows", "Skin over a bone a body covers with no muscle between (the sternum's strip, the spine's tips, collarbones, "
                  "kneecaps, shins, the hip's crest and the forearm bones excepted)", 100.0 * win_share, 100.0 * WINDOWS_LIMIT, "%", "<=",
                  "The muscle layer has windows over bone: " + ", ".join(list(win_by)[:4]) + "."))
    g.append(gate("boneSymmetry", "Left and right bone volume differ by", 100 * lr_b, 100 * LR_LIMIT, "%", "<=",
                  "The two sides' bones were sized differently."))
    g.append(gate("musclesGrown", "Muscles that found room", 100.0 * grown / max(len(names), 1), 100 * GROWN_SHARE, "%",
                  ">=", "Some muscles had no room: the limbs are thinner than the fat prior leaves room for."))
    out.report["seconds"]["total"] = round(time.monotonic() - t_all, 2)
    return out


# ---------------------------------------------------------------------------------------------------------------- files


def pair_balance(cm3: dict[str, float]) -> list[tuple[str, float, float, float]]:
    """Every left/right pair of muscles of at least PAIR_MIN_CM3 (their mean): (name, left, right cm³, the difference as a share of their
    mean, none when it is under PAIR_ABS_CM3). Worst first."""
    rows = []
    for n, a in cm3.items():
        if n.endswith("_L") and n[:-2] + "_R" in cm3:
            b = cm3[n[:-2] + "_R"]
            if 0.5 * (a + b) >= PAIR_MIN_CM3:
                rows.append((n[:-2], a, b, abs(a - b) / (0.5 * (a + b)) if abs(a - b) >= PAIR_ABS_CM3 else 0.0))
    return sorted(rows, key=lambda r: -r[3])


def windows(points: np.ndarray, bones: dict[str, tuple[np.ndarray, np.ndarray]],
            muscles: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]) -> tuple[np.ndarray, list[str]]:
    """Which skin points (mm) have a bone a body covers (every bone but BARE_OK, the sternum beyond STERNUM_STRIP_MM of the midline,
    the spine beyond SPINE_STRIP_MM) nearer than any muscle, and nearer than any bone it may show: a window in the muscle layer.
    Returns (the mask, the nearest covered bone's name per point)."""
    import open3d as o3d

    def scene_of(names):
        sc = o3d.t.geometry.RaycastingScene()
        for n in names:
            V, F = bones[n][0], bones[n][1]
            if len(F):
                sc.add_triangles(o3d.core.Tensor(np.ascontiguousarray(V, np.float32)), o3d.core.Tensor(np.ascontiguousarray(F, np.uint32)))
        return sc

    def kind(name):
        base = name[:-2] if name.endswith(("_L", "_R")) else name
        if base == "sternum":
            return "strip", STERNUM_STRIP_MM
        if len(base) > 1 and base[0] in "ctl" and base[1:].isdigit():
            return "strip", SPINE_STRIP_MM
        return ("free", 0.0) if base.startswith(BARE_OK) else ("covered", 0.0)

    kinds = {n: kind(n) for n in bones}
    covered = [n for n in bones if kinds[n][0] != "free"]
    free = [n for n in bones if kinds[n][0] == "free"]
    if not covered or not muscles or not len(points):
        return np.zeros(len(points), bool), []
    q = o3d.core.Tensor(np.ascontiguousarray(points, np.float32))
    sm = o3d.t.geometry.RaycastingScene()
    for V, F, _ in muscles.values():
        if len(F):
            sm.add_triangles(o3d.core.Tensor(np.ascontiguousarray(V, np.float32)), o3d.core.Tensor(np.ascontiguousarray(F, np.uint32)))
    dm = sm.compute_distance(q).numpy()
    sc = scene_of(covered)
    close = sc.compute_closest_points(q)
    db = np.linalg.norm(close["points"].numpy() - points, axis=1)
    owner = np.array(covered, dtype=object)[np.clip(close["geometry_ids"].numpy().astype(np.int64), 0, len(covered) - 1)]
    df = scene_of(free).compute_distance(q).numpy() if free else np.full(len(points), np.inf)
    strip = np.array([kinds[n][0] == "strip" for n in owner])
    width = np.array([kinds[n][1] for n in owner])
    shown = strip & (np.abs(points[:, 0]) <= width)  # the sternum's strip and the spine's tips may show
    bare = (db < dm) & (db <= df) & ~shown
    if bare.any():  # and the articular ends of a femur and a humerus, under the skin at their joints
        allv = np.concatenate([bones[n][0] for n in covered])
        end = []
        for n in covered:
            P = bones[n][0]
            if n.startswith(("femur", "humerus")):
                t = (P - P.mean(axis=0)) @ np.linalg.svd(P - P.mean(axis=0), full_matrices=False)[2][0]
                t = (t - t.min()) / max(float(np.ptp(t)), 1e-9)
                end.append((t < JOINT_END) | (t > 1.0 - JOINT_END))
            else:
                end.append(np.zeros(len(P), bool))
        end = np.concatenate(end)
        near = end[cKDTree(allv).query(close["points"].numpy()[bare])[1]]
        bare[np.nonzero(bare)[0][near]] = False
    return bare, [str(n) for n in owner]


def _merge(items: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    Vs, Fs, Cs, base = [], [], [], 0
    for V, F, Col in items:
        Vs.append(V)
        Fs.append(F + base)
        Cs.append(Col)
        base += len(V)
    return np.concatenate(Vs), np.concatenate(Fs), np.concatenate(Cs)


def _decimate(V: np.ndarray, F: np.ndarray, Col: np.ndarray, target: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(F) <= target:
        return V, F, Col
    import open3d as o3d

    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F.astype(np.int32)))
    m.vertex_colors = o3d.utility.Vector3dVector(np.clip(Col[:, :3], 0, 1))
    m = m.simplify_quadric_decimation(int(max(target, 4)))
    m.remove_unreferenced_vertices()
    return np.asarray(m.vertices), np.asarray(m.triangles, np.int64), np.asarray(m.vertex_colors)


def colored(layers: Layers) -> dict[str, list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]]:
    """Each layer's parts as (name, V mm, F, colours (n, 3))."""
    out: dict[str, list] = {"bones": [], "muscles": [], "fat": [], "skin": []}
    for b, (V, F) in layers.bones.items():
        out["bones"].append((b, V, F, np.tile(BONE_COLOR, (len(V), 1))))
    red, pale = np.array(MUSCLE_COLOR), np.array(TENDON_COLOR)
    for m, (V, F, t) in layers.muscles.items():
        w = np.clip((t - 0.35) / 0.3, 0.0, 1.0)[:, None]
        out["muscles"].append((m, V, F, red * (1 - w) + pale * w))
    if layers.fat is not None:
        V, F = layers.fat
        out["fat"].append(("fat", V, F, np.tile(FAT_COLOR, (len(V), 1))))
    if layers.skin is not None:
        V, F = layers.skin
        used = np.unique(F)
        remap = np.full(len(V), -1, np.int64)
        remap[used] = np.arange(len(used))
        out["skin"].append(("skin", V[used], remap[F], np.tile(SKIN_COLOR, (len(used), 1))))
    return out


def write(layers: Layers, folder: Path, names: dict[str, str]) -> dict[str, Any]:
    """bones.glb, muscles.glb, fat.glb (a node per part, metres), layers.glb (one node per layer, decimated to BUDGET) and the
    look sheet. `names` maps "bones", "muscles", "fat", "layers", "look" to output paths. Returns {file: bytes}."""
    from anatomy.grow import look
    from anatomy.grow.meshio import Part, write_glb

    parts = colored(layers)
    sizes = {}
    for key in ("bones", "muscles", "fat"):
        items = [Part(name=n, vertices=V / 1000.0, faces=F, colors=Col) for n, V, F, Col in parts[key]]
        if items:
            write_glb(names[key], items)
            sizes[key] = Path(names[key]).stat().st_size
    merged: dict[str, Part] = {}
    for key in ("bones", "muscles", "fat", "skin"):
        if not parts[key]:
            continue
        V, F, Col = _merge([(V, F, Col) for _, V, F, Col in parts[key]])
        if key in BUDGET:
            V, F, Col = _decimate(V, F, Col, BUDGET[key])
        merged[key] = Part(name=key, vertices=V / 1000.0, faces=F, colors=Col)
    write_glb(names["layers"], list(merged.values()))
    sizes["layers"] = Path(names["layers"]).stat().st_size

    styles = {"skin": look.Style(opacity=1.0)}
    views = ["front", "back", "side"]
    sheets = []
    tmp = Path(names["look"]).parent
    stacks = [("Bones", ["bones"]), ("Bones and muscle", ["bones", "muscles"]), ("With fat", ["bones", "muscles", "fat"]),
              ("Skin", ["skin"])]
    for k, (title, keys) in enumerate(stacks):
        ps = [merged[x] for x in keys if x in merged]
        if not ps:
            continue
        path = tmp / f".look-{k}.png"
        look.contact_sheet(ps, path, views=views, size=340, mode="color", styles=styles, title=title, columns=3)
        sheets.append(path)
    _stack(sheets, Path(names["look"]))
    for s in sheets:
        s.unlink(missing_ok=True)
    return sizes


def _stack(paths: list[Path], dst: Path) -> None:
    from PIL import Image

    images = [Image.open(p).convert("RGB") for p in paths]
    w = max(i.width for i in images)
    sheet = Image.new("RGB", (w * 2, sum(i.height for i in images[::2])), (237, 237, 240))
    y = 0
    for r in range(0, len(images), 2):
        row = images[r:r + 2]
        for c, im in enumerate(row):
            sheet.paste(im, (c * w, y))
        y += max(i.height for i in row)
    sheet.save(dst)


def read_inputs(skin_path: Path, fit_path: Path, skeleton_path: Path | None) -> tuple[np.ndarray, dict, dict | None]:
    with np.load(skin_path, allow_pickle=False) as d:
        if "vertices" not in d:
            raise ValueError(f"{Path(skin_path).name} has no vertices.")
        V = np.asarray(d["vertices"], np.float64)
    fit = json.loads(Path(fit_path).read_text())
    skel = json.loads(Path(skeleton_path).read_text()) if skeleton_path is not None else None
    car = C.load()
    if V.shape != (len(car.weights), 3):
        raise ValueError(f"{Path(skin_path).name} has {V.shape[0]} vertices; the carrier has {len(car.weights)}.")
    return V, fit, skel
