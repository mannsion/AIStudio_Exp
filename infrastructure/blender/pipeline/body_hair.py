"""Grow hair on a rigged body: scalp, brows and lashes as hair curves on `human.blend` (anatomy docs/design.md §5, §10, §11).

The scalp is the `scalp` region of regions.npz (labels per vertex of body.glb in GLB order, matched to the blend's mesh by position);
brows and lashes follow the face keypoints (keypoints.json, DWPose 133 whole-body: the face block of 68 iBUG points starts at 23, brows
17-26, eyes 36-47). Frame: the blend is Blender's (Z up, the face toward -Y, metres); body.glb and keypoints.json are the canonical
frame (+Y up, +Z toward the front), the glTF importer's conversion (x, y, z) -> (x, -z, y) places them.

Optional groups: `pubic` (the `pubic` region of regions.npz, parented to the pelvis bone, a per-strand curl distribution) and `vellus`
(the `face` region, short fine hair that grows up over the forehead and down over the cheeks, lip and chin, away from the midline).
The scalp's comb field swirls round a whorl at the crown vertex. Each group gets Geometry Nodes modifiers from Blender's bundled
procedural hair assets (Clump, Curl, Frizz and Hair Curves Noise), appended into the blend so it carries them. The hair shader is
the Principled Hair BSDF (Chiang) with the cuticle tilt `Offset` at 2.5 degrees.

Strands are marched step by step in numpy (stiffness, comb flow, gravity, noise), pushed out of the body by a BVH tree at every step,
clumped toward guide strands, curled as a helix, and cut at the jaw line for a bob. Everything is seeded by `spec.seed`: no host state
beyond the job directory. Each hair object is parented to the head bone, so it follows the rig.
"""

import json
import math
import re
import struct
import tempfile
import time
from pathlib import Path

import bpy
import numpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from .body_common import Body, from_blender, place_view, render_png, studio, to_blender, set_node_input


FILE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
STYLES = ("bald", "buzz", "short", "bob", "shoulder", "long")
PARTINGS = ("none", "left", "right", "centre")
MAX_STRANDS = 60000
FACE_OFFSET = 23  # iBUG point k is DWPose keypoint 23 + k in the 133-point layout
BROW_POINTS = (tuple(range(17, 22)), tuple(range(22, 27)))
# per eye: the upper lid arc corner to corner, the lower lid arc corner to corner
EYE_ARCS = (((36, 37, 38, 39), (39, 40, 41, 36)), ((42, 43, 44, 45), (45, 46, 47, 42)))
CLEARANCE = 0.0004  # m, how far a strand point stays off the skin
ROOT_RADIUS = 0.00004  # m (0.04 mm)
TIP_RADIUS = 0.000015
VIEWS = ("face", "back")
VIEW_WIDTH, VIEW_HEIGHT, VIEW_SAMPLES = 768, 576, 16
HEAD_BONES = ("head", "skull", "c_head", "head.x", "head_x")
NOT_HEAD = ("eye", "jaw", "hand", "end", "ik", "track", "tip", "top")
PELVIS_BONES = ("pelvis", "hips", "hip", "c_pelvis", "pelvis.x", "pelvis_x")
NOT_PELVIS = ("ik", "track", "tip", "end", "twist", "ctrl", "control")
CUTICLE_TILT_DEG = 2.5  # the Chiang model's Offset: 2-3 degrees
WHORL_RADIUS = 0.05  # m, how far the crown whorl reaches
WHORL_SIGN = -1.0  # clockwise seen from above
HAIR_ASSETS = "assets/nodes/procedural_hair_node_assets.blend"
HAIR_NODE_GROUPS = ("Clump Hair Curves", "Curl Hair Curves", "Frizz Hair Curves", "Hair Curves Noise")

# per style: (steps, flow weight per step, gravity weight per step, initial lift off the skin)
STYLE_DYNAMICS = {
    "short": (8, 0.30, 0.30, 0.35),
    "bob": (12, 0.06, 0.85, 0.30),
    "shoulder": (14, 0.05, 0.95, 0.25),
    "long": (18, 0.04, 1.00, 0.22),
}


# ---- validation -----------------------------------------------------------------------------------------------------------------

def _number(value, name, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if value < low or value > high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return float(value)


def _file(value, name):
    if not isinstance(value, str) or not FILE_NAME.match(value):
        raise ValueError(f"{name} must be a plain file name")
    return value


def _group(value, name):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return {"density": _number(value.get("density"), f"{name}.density", 0, 5000), "lengthMm": _number(value.get("lengthMm"), f"{name}.lengthMm", 0.5, 60)}


def _optional(value, name, fields):
    """An optional group: None stays None; else every field in `fields` {key: (low, high)} is a number in its range."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return {key: _number(value.get(key), f"{name}.{key}", low, high) for key, (low, high) in fields.items()}


def _parse(arguments):
    uploads = arguments.get("uploads")
    spec = arguments.get("spec")
    if not isinstance(uploads, str) or not FILE_NAME.match(uploads):
        raise ValueError("uploads must name the job's upload folder")
    if not isinstance(spec, dict):
        raise ValueError("spec must be an object")
    hair = spec.get("hair")
    if not isinstance(hair, dict):
        raise ValueError("spec.hair must be an object")
    style, parting = hair.get("style"), hair.get("parting")
    if style not in STYLES:
        raise ValueError(f"spec.hair.style must be one of {', '.join(STYLES)}")
    if parting not in PARTINGS:
        raise ValueError(f"spec.hair.parting must be one of {', '.join(PARTINGS)}")
    return {
        "uploads": uploads,
        "blend": _file(spec.get("blend"), "spec.blend"), "body": _file(spec.get("body"), "spec.body"),
        "regions": _file(spec.get("regions"), "spec.regions"), "keypoints": _file(spec.get("keypoints"), "spec.keypoints"),
        "seed": int(_number(spec.get("seed"), "spec.seed", 0, 2 ** 31 - 1)),
        "style": style, "parting": parting,
        "lengthMm": _number(hair.get("lengthMm"), "spec.hair.lengthMm", 1, 1500),
        "density": _number(hair.get("density"), "spec.hair.density", 0, 600),
        "curl": _number(hair.get("curl"), "spec.hair.curl", 0, 1),
        "eumelanin": _number(hair.get("eumelanin"), "spec.hair.eumelanin", 0, 1),
        "pheomelanin": _number(hair.get("pheomelanin"), "spec.hair.pheomelanin", 0, 1),
        "grey": _number(hair.get("grey"), "spec.hair.grey", 0, 1),
        "brows": _group(hair.get("brows"), "spec.hair.brows"), "lashes": _group(hair.get("lashes"), "spec.hair.lashes"),
        "pubic": _optional(hair.get("pubic"), "spec.hair.pubic", {"density": (0, 400), "curl": (0, 1), "lengthMm": (1, 120)}),
        "vellus": _optional(hair.get("vellus"), "spec.hair.vellus", {"density": (0, 400), "lengthMm": (0.3, 6)}),
    }


# ---- inputs ---------------------------------------------------------------------------------------------------------------------

def _glb_positions(path):
    """POSITION of every primitive of the first mesh of a GLB, concatenated in file order, as Blender-frame metres (N, 3)."""
    data = Path(path).read_bytes()
    if len(data) < 20 or struct.unpack_from("<I", data, 0)[0] != 0x46546C67:
        raise ValueError("body is not a GLB")
    document, blob, offset = None, b"", 12
    while offset + 8 <= len(data):
        size, kind = struct.unpack_from("<II", data, offset)
        chunk = data[offset + 8:offset + 8 + size]
        if kind == 0x4E4F534A:
            document = json.loads(chunk.decode("utf-8"))
        elif kind == 0x004E4942:
            blob = chunk
        offset += 8 + size
    if document is None or not document.get("meshes"):
        raise ValueError("body.glb holds no mesh")
    parts, seen = [], set()
    for primitive in document["meshes"][0]["primitives"]:
        key = primitive["attributes"]["POSITION"]
        if key in seen:
            continue
        seen.add(key)
        accessor = document["accessors"][key]
        if accessor.get("componentType") != 5126 or accessor.get("type") != "VEC3":
            raise ValueError("body.glb POSITION must be float VEC3")
        view = document["bufferViews"][accessor["bufferView"]]
        stride = view.get("byteStride", 12)
        start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        count = accessor["count"]
        if stride == 12:
            values = numpy.frombuffer(blob, dtype="<f4", count=count * 3, offset=start).reshape(count, 3)
        else:
            values = numpy.stack([numpy.frombuffer(blob, dtype="<f4", count=3, offset=start + i * stride) for i in range(count)])
        parts.append(values.astype(numpy.float64))
    canonical = numpy.concatenate(parts)
    return numpy.stack([canonical[:, 0], -canonical[:, 2], canonical[:, 1]], axis=1)


def _region_masks(regions_path, count, wanted):
    """{region: boolean mask over body.glb's vertices} for the regions asked; one that regions.npz lacks is an error."""
    with numpy.load(regions_path, allow_pickle=False) as regions:
        labels, names = regions["labels"], [str(item) for item in regions["names"]]
    missing = [name for name in wanted if name not in names]
    if missing:
        raise ValueError(f"regions.npz has no {', '.join(missing)} region")
    if len(labels) != count:
        raise ValueError(f"regions.npz labels {len(labels)} vertices but body.glb has {count}")
    return {name: labels == names.index(name) for name in wanted}


def _keypoints(path):
    """The face keypoints as {iBUG index: Blender-frame point (m)}; a point the file does not place is absent."""
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    points = document.get("points")
    if not isinstance(points, list):
        raise ValueError("keypoints.json has no points")
    offset = FACE_OFFSET if len(points) >= 133 else 0
    wanted = set(range(17, 27)) | set(range(36, 48))
    found = {}
    for k in wanted:
        if offset + k >= len(points):
            continue
        mm = points[offset + k].get("mm")
        if mm is not None:
            found[k] = Vector(to_blender(mm))
    return found


# ---- the body -------------------------------------------------------------------------------------------------------------------

def _find_body(armature_object=None):
    """The skinned body mesh (an Armature modifier, most vertices) and its armature object."""
    best = None
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        for modifier in obj.modifiers:
            if modifier.type == "ARMATURE" and modifier.object is not None:
                if best is None or len(obj.data.vertices) > len(best[0].data.vertices):
                    best = (obj, modifier.object)
    if best is None:
        raise ValueError("human.blend holds no skinned body mesh")
    return best


def _head_bone(armature):
    names = [bone.name for bone in armature.data.bones]
    lowered = {name: name.lower() for name in names}
    for name in names:
        if lowered[name] in HEAD_BONES:
            return name
    for name in names:
        low = lowered[name]
        if "head" in low and not any(word in low for word in NOT_HEAD):
            return name
    for name in names:
        if "skull" in lowered[name] or "atlanto" in lowered[name]:
            return name
    raise ValueError("the armature has no head bone")


def _pelvis_bone(armature):
    names = [bone.name for bone in armature.data.bones]
    for name in names:
        if name.lower() in PELVIS_BONES:
            return name
    for name in names:
        low = name.lower()
        if ("pelvis" in low or "hips" in low) and not any(word in low for word in NOT_PELVIS):
            return name
    raise ValueError("the armature has no pelvis bone")


def _surface(obj):
    """The body's rest geometry in the world: vertices (V, 3) and triangles-or-polygons for the BVH."""
    matrix = obj.matrix_world
    vertices = numpy.array([tuple(matrix @ v.co) for v in obj.data.vertices], dtype=numpy.float64)
    polygons = [tuple(p.vertices) for p in obj.data.polygons]
    return vertices, polygons


def _nearest_vertices(vertices, glb):
    """For each vertex of the blend's body the index of the nearest body.glb vertex; refused when they differ by over 5 mm."""
    tree = KDTree(len(glb))
    for i, point in enumerate(glb):
        tree.insert(Vector(point), i)
    tree.balance()
    nearest = numpy.zeros(len(vertices), dtype=int)
    gaps = numpy.zeros(len(vertices))
    for i, point in enumerate(vertices):
        _, nearest[i], gaps[i] = tree.find(Vector(point))
    if float(numpy.percentile(gaps, 95)) > 0.005:
        raise ValueError("human.blend's body does not match body.glb (vertices differ by more than 5 mm)")
    return nearest


def _region_polygons(polygons, nearest, mask):
    """Polygon indices in a region: most of their vertices carry the region label of the nearest body.glb vertex."""
    label = mask[nearest]
    return [i for i, polygon in enumerate(polygons) if label[list(polygon)].mean() > 0.5]


def _normalize(rows):
    length = numpy.linalg.norm(rows, axis=-1, keepdims=True)
    return rows / numpy.maximum(length, 1e-12)


class Skin:
    """Nearest-surface queries on the body: push a point out to at least CLEARANCE above the skin."""

    def __init__(self, vertices, polygons):
        self.tree = BVHTree.FromPolygons([tuple(v) for v in vertices], polygons, all_triangles=False, epsilon=0.0)

    def push(self, points):
        out = points.copy()
        for i, point in enumerate(points):
            hit = self.tree.find_nearest(Vector(point))
            if hit[0] is None:
                continue
            location, normal = hit[0], hit[1]
            if (Vector(point) - location).dot(normal) < CLEARANCE:
                out[i] = tuple(location + normal * CLEARANCE)
        return out

    def snap(self, point):
        hit = self.tree.find_nearest(Vector(point))
        return numpy.array(hit[0] + hit[1] * CLEARANCE), numpy.array(hit[1])


# ---- strands --------------------------------------------------------------------------------------------------------------------

def _sample_roots(vertices, polygons, chosen, strands, rng):
    """Area-weighted roots on the chosen polygons (fan-triangulated): (roots, normals, polygon index)."""
    triangles, areas = [], []
    for index in chosen:
        polygon = polygons[index]
        for k in range(1, len(polygon) - 1):
            a, b, c = vertices[polygon[0]], vertices[polygon[k]], vertices[polygon[k + 1]]
            area = 0.5 * numpy.linalg.norm(numpy.cross(b - a, c - a))
            if area > 0:
                triangles.append((a, b, c))
                areas.append(area)
    areas = numpy.array(areas)
    picked = rng.choice(len(areas), size=strands, p=areas / areas.sum())
    tri = numpy.array(triangles)[picked]
    u, v = rng.random(strands), rng.random(strands)
    fold = u + v > 1
    u, v = numpy.where(fold, 1 - u, u), numpy.where(fold, 1 - v, v)
    roots = tri[:, 0] + (tri[:, 1] - tri[:, 0]) * u[:, None] + (tri[:, 2] - tri[:, 0]) * v[:, None]
    normals = _normalize(numpy.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))
    return roots, normals


def _outward(normals, roots, centre):
    """Face normals pointing away from the head: flip any that point toward its centre."""
    flip = ((roots - centre) * normals).sum(axis=1) < 0
    return numpy.where(flip[:, None], -normals, normals)


def _outward_axis(normals, roots, axis_xy):
    """Face normals pointing away from the body's vertical axis (for regions that are not round about a centre)."""
    radial = roots.copy()
    radial[:, 0] -= axis_xy[0]
    radial[:, 1] -= axis_xy[1]
    radial[:, 2] = 0.0
    flip = (radial * normals).sum(axis=1) < 0
    return numpy.where(flip[:, None], -normals, normals)


def _whorl(vertices, polygons, chosen, normals_at):
    """The crown whorl: the scalp vertex highest toward the back of the head (the face looks to -Y, so back is +Y), with the scalp's
    outward normal there. Returns (point, axis)."""
    used = numpy.unique([v for i in chosen for v in polygons[i]])
    points = vertices[used]
    middle = points.mean(axis=0)
    score = points[:, 2] + 0.6 * (points[:, 1] - middle[1])
    point = points[int(numpy.argmax(score))]
    axis = normals_at(point[None, :], middle)[0]
    return point, axis


def _flow(roots, normals, front, params, whorl=None):
    """The comb direction at each root: away from the front hairline along the scalp, split along the parting, swirling round the
    whorl near the crown."""
    away = _normalize(roots - front)
    if params["parting"] != "none":
        half = max(float(numpy.ptp(roots[:, 0])) * 0.5, 1e-4)
        centre = float(roots[:, 0].mean())
        line = centre + {"left": 0.3 * half, "right": -0.3 * half, "centre": 0.0}[params["parting"]]
        top = numpy.clip(normals[:, 2] * 1.6, 0.0, 1.0)
        away = away.copy()
        away[:, 0] += 0.9 * numpy.tanh((roots[:, 0] - line) / 0.012) * top
    if whorl is not None:
        point, axis = whorl
        radial = roots - point
        weight = numpy.exp(-(numpy.linalg.norm(radial, axis=1, keepdims=True) / WHORL_RADIUS) ** 2)
        swirl = _normalize(WHORL_SIGN * numpy.cross(axis, radial))
        away = _normalize(away) * (1.0 - weight) + swirl * weight
    tangent = away - (away * normals).sum(axis=1, keepdims=True) * normals
    return _normalize(tangent)


def _march(skin, roots, normals, flow, steps, step_length, follow, gravity, lift, rng):
    """Strand points (N, steps+1, 3): stiffness, comb flow, gravity and noise per step, pushed out of the body."""
    count = len(roots)
    down = numpy.array([0.0, 0.0, -1.0])
    points = numpy.zeros((count, steps + 1, 3))
    points[:, 0] = skin.push(roots + normals * CLEARANCE)
    direction = _normalize(normals * lift + flow * (1.0 - lift))
    for s in range(1, steps + 1):
        progress = s / steps
        noise = rng.normal(0.0, 0.07, size=(count, 3))
        direction = _normalize(direction + flow * follow + down * gravity * progress * 0.55 + noise)
        points[:, s] = skin.push(points[:, s - 1] + direction * step_length[:, None])
    return points


def _clump(points, roots, rng, strength):
    """Pull strands toward the guide strand of their clump along their length."""
    count, n, _ = points.shape
    guides = max(count // 14, 1)
    guide_index = rng.choice(count, size=guides, replace=False)
    tree = KDTree(guides)
    for g, i in enumerate(guide_index):
        tree.insert(Vector(roots[i]), g)
    tree.balance()
    ramp = (numpy.arange(n) / max(n - 1, 1)) ** 1.2
    out = points.copy()
    for i in range(count):
        _, g, gap = tree.find(Vector(roots[i]))
        if gap > 0.008:
            continue
        guide = points[guide_index[g]]
        out[i] += (guide - points[i]) * strength * ramp[:, None] * (rng.random() * 0.6 + 0.4)
    return out


def _pitch(curl):
    """The helix pitch in metres: 60 mm for a wave down to 6 mm for a tight coil."""
    return 0.060 + (0.006 - 0.060) * curl


def _curl(points, curl, rng):
    """Wind each strand into a helix about its own path, growing from the root (parallel-transport frame)."""
    count, n, _ = points.shape
    tangent = _normalize(numpy.diff(points, axis=1, prepend=points[:, :1] - (points[:, 1:2] - points[:, :1])))
    reference = numpy.where(numpy.abs(tangent[..., 2:3]) < 0.9, numpy.array([0.0, 0.0, 1.0]), numpy.array([1.0, 0.0, 0.0]))
    side = _normalize(numpy.cross(tangent, reference))
    up = numpy.cross(tangent, side)
    length = numpy.linalg.norm(numpy.diff(points, axis=1), axis=2).sum(axis=1)
    along = numpy.concatenate([numpy.zeros((count, 1)), numpy.cumsum(numpy.linalg.norm(numpy.diff(points, axis=1), axis=2), axis=1)], axis=1)
    curl = numpy.broadcast_to(numpy.asarray(curl, dtype=numpy.float64), (count,))[:, None]  # one value, or one per strand
    pitch = _pitch(curl)
    radius = 0.0015 + 0.0030 * curl
    phase = rng.random(count) * 2 * math.pi
    angle = 2 * math.pi * along / pitch + phase[:, None]
    ramp = numpy.clip(along / numpy.maximum(length[:, None], 1e-9) * 3.0, 0.0, 1.0)
    offset = (side * numpy.cos(angle)[..., None] + up * numpy.sin(angle)[..., None]) * (radius * ramp)[..., None]
    return points + offset


def _cut_below(points, plane):
    """Cut each strand where it first drops below the z plane; returns a list of (k, 3) arrays."""
    out = []
    for strand in points:
        below = numpy.nonzero(strand[:, 2] < plane)[0]
        below = below[below > 0]
        if len(below) == 0:
            out.append(strand)
            continue
        k = int(below[0])
        a, b = strand[k - 1], strand[k]
        t = (a[2] - plane) / max(a[2] - b[2], 1e-9)
        out.append(numpy.vstack([strand[:k], a + (b - a) * t]))
    return out


def _scalp_strands(skin, vertices, polygons, chosen, params, jaw_z, rng):
    """(strands, whorl point)."""
    area_cm2 = sum(_polygon_area(vertices, polygons[i]) for i in chosen) * 1e4
    strands = int(min(max(round(area_cm2 * params["density"]), 1), MAX_STRANDS))
    roots, normals = _sample_roots(vertices, polygons, chosen, strands, rng)
    centre = numpy.array(vertices[numpy.unique([v for i in chosen for v in polygons[i]])].mean(axis=0))
    normals = _outward(normals, roots, centre)
    front_pick = numpy.argsort(roots[:, 1])[: max(strands // 20, 1)]
    front = roots[front_pick].mean(axis=0)
    def outward(points, middle):
        return _outward(skin_normals(skin, points), points, middle)

    whorl = _whorl(vertices, polygons, chosen, outward)
    flow = _flow(roots, normals, front, params, whorl)
    style = params["style"]
    length = params["lengthMm"] * 0.001
    if style == "buzz":
        length = min(max(length, 0.001), 0.006)
        steps = 3
        factor = rng.uniform(0.8, 1.1, strands)
        points = _march(skin, roots, normals, flow, steps, length / steps * factor, 0.05, 0.0, 0.92, rng)
        return [row for row in points], whorl[0]
    steps, follow, gravity, lift = STYLE_DYNAMICS[style]
    # curls need a point per fraction of a turn
    pitch = _pitch(params["curl"])
    if params["curl"] > 0.02:
        steps = int(min(max(steps, math.ceil(length / pitch * 8)), 64))
    factor = rng.uniform(0.85, 1.08, strands)
    points = _march(skin, roots, normals, flow, steps, length / steps * factor, follow, gravity, lift, rng)
    points = _clump(points, roots, rng, 0.35)
    if params["curl"] > 0.02:
        points = _curl(points, params["curl"], rng)
    flat = points.reshape(-1, 3)
    points = skin.push(flat).reshape(points.shape)
    if style == "bob":
        return _cut_below(points, jaw_z), whorl[0]
    return [row for row in points], whorl[0]


def skin_normals(skin, points):
    """The body surface's normals nearest the given points (N, 3)."""
    out = numpy.zeros((len(points), 3))
    for i, point in enumerate(points):
        out[i] = skin.tree.find_nearest(Vector(point))[1]
    return out


def _region_strands(skin, vertices, polygons, chosen, density, length, flow_of, dynamics, curl, rng):
    """Strands over a region: roots by area at `density` per cm^2, a comb field `flow_of(roots, normals)`, a march with `dynamics`
    (steps, follow, gravity, lift) and a helix per strand when `curl` (a value per strand, or None) asks for one."""
    area_cm2 = sum(_polygon_area(vertices, polygons[i]) for i in chosen) * 1e4
    count = int(min(max(round(area_cm2 * density), 1), MAX_STRANDS))
    roots, normals = _sample_roots(vertices, polygons, chosen, count, rng)
    normals = _outward_axis(normals, roots, vertices.mean(axis=0)[:2])
    steps, follow, gravity, lift = dynamics
    if curl is not None:
        curl = numpy.clip(curl * rng.uniform(0.6, 1.25, count), 0.0, 1.0)
        steps = int(min(max(steps, math.ceil(length / _pitch(float(curl.max())) * 8)), 64))
    factor = rng.uniform(0.7, 1.1, count)
    points = _march(skin, roots, normals, flow_of(roots, normals), steps, length / steps * factor, follow, gravity, lift, rng)
    if curl is not None:
        points = skin.push(_curl(points, curl, rng).reshape(-1, 3)).reshape(points.shape)
    return [row for row in points]


def _pubic_flow(roots, normals):
    """Down and out from the midline, along the skin."""
    side = numpy.clip((roots[:, 0] - roots[:, 0].mean()) / 0.04, -1.0, 1.0)
    wanted = numpy.stack([0.45 * side, numpy.zeros(len(roots)), -numpy.ones(len(roots))], axis=1)
    return _normalize(wanted - (wanted * normals).sum(axis=1, keepdims=True) * normals)


def _vellus_flow(eye_z, middle_x):
    """Up over the forehead (above the brows), down over the cheeks, lip and chin, and out from the midline."""
    def flow(roots, normals):
        side = numpy.clip((roots[:, 0] - middle_x) / 0.05, -1.0, 1.0)
        vertical = numpy.where(roots[:, 2] > eye_z + 0.015, 1.0, -1.0)
        wanted = numpy.stack([0.35 * side, numpy.zeros(len(roots)), vertical], axis=1)
        return _normalize(wanted - (wanted * normals).sum(axis=1, keepdims=True) * normals)
    return flow


def _polygon_area(vertices, polygon):
    a = vertices[polygon[0]]
    total = 0.0
    for k in range(1, len(polygon) - 1):
        total += 0.5 * numpy.linalg.norm(numpy.cross(vertices[polygon[k]] - a, vertices[polygon[k + 1]] - a))
    return total


def _polyline(points, samples):
    """`samples` evenly spaced points along a polyline plus the parameter 0-1 of each."""
    pts = numpy.array(points)
    seg = numpy.linalg.norm(numpy.diff(pts, axis=0), axis=1)
    cum = numpy.concatenate([[0.0], numpy.cumsum(seg)])
    t = numpy.linspace(0.0, 1.0, samples)
    d = t * cum[-1]
    out = numpy.stack([numpy.interp(d, cum, pts[:, c]) for c in range(3)], axis=1)
    tangent = _normalize(numpy.gradient(out, axis=0))
    return out, tangent, t, float(cum[-1])


def _brow_strands(skin, keypoints, group, rng):
    mid = numpy.mean([numpy.array(p) for p in keypoints.values()], axis=0)[0]
    strands = []
    up = numpy.array([0.0, 0.0, 1.0])
    for indices in BROW_POINTS:
        pts = [keypoints[k] for k in indices if k in keypoints]
        if len(pts) < 3:
            raise ValueError("keypoints.json lacks the brow points")
        centre_x = float(numpy.mean([p[0] for p in pts]))
        # inner end first: the end of the polyline nearest the face's midline
        if abs(pts[0][0] - mid) > abs(pts[-1][0] - mid):
            pts = pts[::-1]
        line, tangent, t, length = _polyline(pts, 40)
        band = 0.008
        count = max(int(round(group["density"] * length * 100 * band * 100)), 3)
        along = rng.random(count)
        across = rng.uniform(-0.5, 0.5, count) * band
        idx = numpy.clip((along * 39).astype(int), 0, 38)
        base = line[idx] + (line[idx + 1] - line[idx]) * (along * 39 - idx)[:, None]
        tan = _normalize(tangent[idx])
        for i in range(count):
            root, normal = skin.snap(base[i])
            lateral = numpy.cross(normal, tan[i])
            root = root + lateral * across[i]
            root, normal = skin.snap(root)
            d = _normalize(tan[i] * 0.8 + normal * 0.3 + up * 0.25 * (1.0 - along[i]))
            n = 4
            step = group["lengthMm"] * 0.001 * rng.uniform(0.7, 1.1) / n
            row = [root]
            for _ in range(n):
                d = _normalize(d + rng.normal(0, 0.06, 3) - normal * 0.05)
                row.append(row[-1] + d * step)
            strands.append(skin.push(numpy.array(row)))
    return strands


def _lash_strands(skin, keypoints, group, rng):
    strands = []
    up = numpy.array([0.0, 0.0, 1.0])
    for upper, lower in EYE_ARCS:
        if any(k not in keypoints for k in upper + lower):
            raise ValueError("keypoints.json lacks the eye points")
        eye_centre = numpy.mean([numpy.array(keypoints[k]) for k in set(upper + lower)], axis=0)
        for arc, scale, lift, bend, density in ((upper, 1.0, 0.5, 0.35, group["density"]), (lower, 0.6, -0.5, -0.1, group["density"] * 0.3)):
            line, _, t, length = _polyline([keypoints[k] for k in arc], 24)
            count = max(int(round(density * length * 100 * 0.12)), 3)
            along = rng.random(count)
            fall = numpy.sin(numpy.pi * np_clip(along)) ** 0.5  # shorter toward the corners
            idx = numpy.clip((along * 23).astype(int), 0, 22)
            base = line[idx] + (line[idx + 1] - line[idx]) * (along * 23 - idx)[:, None]
            for i in range(count):
                root, normal = skin.snap(base[i])
                out = _normalize(root - eye_centre)
                d = _normalize(normal * 0.6 + up * lift + out * 0.2)
                n = 5
                step = group["lengthMm"] * 0.001 * scale * (0.4 + 0.6 * fall[i]) * rng.uniform(0.75, 1.1) / n
                row = [root]
                for _ in range(n):
                    d = _normalize(d + up * bend * 0.5 + rng.normal(0, 0.05, 3))
                    row.append(row[-1] + d * step)
                strands.append(skin.push(numpy.array(row)))
    return strands


def np_clip(values):
    return numpy.clip(values, 0.0, 1.0)


# ---- Blender objects ------------------------------------------------------------------------------------------------------------

def _clear_old():
    for obj in [o for o in bpy.data.objects if o.name.startswith("Hair.")]:
        data = obj.data
        bpy.data.objects.remove(obj)
        if data is not None and data.users == 0:
            bpy.data.hair_curves.remove(data)
    for material in [m for m in bpy.data.materials if m.name.startswith("Hair.")]:
        bpy.data.materials.remove(material)


def _material(name, melanin, redness):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    hair = tree.nodes.new("ShaderNodeBsdfHairPrincipled")
    hair.model = "CHIANG"
    hair.parametrization = "MELANIN"
    hair.inputs["Melanin"].default_value = melanin
    hair.inputs["Melanin Redness"].default_value = redness
    hair.inputs["Tint"].default_value = (1.0, 1.0, 1.0, 1.0)
    hair.inputs["Random Color"].default_value = 0.1
    hair.inputs["Roughness"].default_value = 0.3
    hair.inputs["Radial Roughness"].default_value = 0.3
    hair.inputs["Coat"].default_value = 0.05
    hair.inputs["Random Roughness"].default_value = 0.1
    hair.inputs["IOR"].default_value = 1.55
    hair.inputs["Offset"].default_value = math.radians(CUTICLE_TILT_DEG)  # the cuticle tilt, radians
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(hair.outputs[0], out.inputs["Surface"])
    return material


def _hair_object(name, strands, material, body, armature, bone_name, collection, radii=(ROOT_RADIUS, TIP_RADIUS)):
    """A hair-curves object of `strands` (list of (k, 3) world points), parented to a bone at rest; `radii` root and tip."""
    root_radius, tip_radius = radii
    sizes = [len(s) for s in strands]
    data = bpy.data.hair_curves.new(name)
    data.add_curves(sizes)
    flat = numpy.concatenate(strands).astype(numpy.float32)
    data.points.foreach_set("position", flat.reshape(-1))
    radius = numpy.concatenate([tip_radius + (root_radius - tip_radius) * (1.0 - numpy.arange(k) / max(k - 1, 1)) for k in sizes]).astype(numpy.float32)
    if "radius" not in data.attributes:
        data.attributes.new("radius", "FLOAT", "POINT")
    data.attributes["radius"].data.foreach_set("value", radius)
    data.materials.append(material)
    data.surface = body
    obj = bpy.data.objects.new(name, data)
    collection.objects.link(obj)
    bone = armature.data.bones[bone_name]
    obj.parent = armature
    obj.parent_type = "BONE"
    obj.parent_bone = bone_name
    rest = armature.matrix_world @ bone.matrix_local @ Matrix.Translation((0.0, bone.length, 0.0))
    obj.matrix_parent_inverse = rest.inverted()
    return obj


def _asset_path():
    """Blender's bundled procedural hair node assets: its own DATAFILES folder first (the image installs Blender under its own
    prefix), then the system install."""
    candidates = [Path(bpy.utils.system_resource("DATAFILES")) / HAIR_ASSETS, Path("/usr/share/blender") / bpy.app.version_string[:3] / "datafiles" / HAIR_ASSETS]
    for path in candidates:
        if path.is_file():
            return path
    raise RuntimeError("Blender's procedural hair node assets are missing: " + ", ".join(str(path) for path in candidates))


def _hair_node_groups():
    """The Clump, Curl, Frizz and Noise node groups, appended into this blend (not linked: the blend travels to other containers)."""
    found = {}
    wanted = []
    path = _asset_path()
    with bpy.data.libraries.load(str(path), link=False, assets_only=True) as (source, target):
        for base in HAIR_NODE_GROUPS:
            existing = bpy.data.node_groups.get(base)
            if existing is not None:
                found[base] = existing
                continue
            name = next((item for item in source.node_groups if item == base), None) or next((item for item in source.node_groups if item.startswith(base)), None)
            if name is None:
                raise RuntimeError(f"{path.name} has no node group {base!r}")
            wanted.append((base, name))
        target.node_groups = [name for _, name in wanted]
    for (base, _), group in zip(wanted, target.node_groups):
        found[base] = group
    return found


def _add_modifiers(obj, groups, stack, seed):
    """Geometry Nodes modifiers from the hair assets on a hair object: `stack` is [(group, {input: value})]; returns their names."""
    names = []
    for base, values in stack:
        modifier = obj.modifiers.new(base, "NODES")
        modifier.node_group = groups[base]
        set_node_input(modifier, "Seed", seed + len(names))
        for name, value in values.items():
            set_node_input(modifier, name, value)
        names.append(base)
    return names


def _stitch(paths, destination):
    """The rendered views side by side in one PNG."""
    images = [bpy.data.images.load(str(p)) for p in paths]
    try:
        width, height = images[0].size
        rows = [numpy.array(i.pixels[:], dtype=numpy.float32).reshape(height, width, 4) for i in images]
        joined = numpy.concatenate(rows, axis=1)
        sheet = bpy.data.images.new("hair_sheet", width * len(images), height, alpha=True)
        try:
            sheet.pixels.foreach_set(joined.reshape(-1))
            sheet.filepath_raw = str(destination)
            sheet.file_format = "PNG"
            sheet.save()
        finally:
            bpy.data.images.remove(sheet)
    finally:
        for image in images:
            bpy.data.images.remove(image)


# ---- the tool -------------------------------------------------------------------------------------------------------------------

def hair_body(context, arguments):
    started = time.monotonic()
    params = _parse(arguments)
    whorl_mm = None
    base = f"uploads/{params['uploads']}"
    blend_path = context.resolve_input(f"{base}/{params['blend']}", {".blend"})
    body_path = context.resolve_input(f"{base}/{params['body']}", {".glb"})
    regions_path = context.resolve_input(f"{base}/{params['regions']}", {".npz"})
    keypoints_path = context.resolve_input(f"{base}/{params['keypoints']}", {".json"})
    rng = numpy.random.default_rng(params["seed"])

    context.progress(0.02, "Opening human.blend")
    bpy.ops.wm.open_mainfile(filepath=str(blend_path), load_ui=False)
    _clear_old()
    body, armature = _find_body()
    bone_name = _head_bone(armature)
    vertices, polygons = _surface(body)
    skin = Skin(vertices, polygons)
    collection = body.users_collection[0] if body.users_collection else bpy.context.scene.collection
    context.check_cancelled()

    keypoints = _keypoints(keypoints_path)
    glb = _glb_positions(body_path)
    wanted = ["scalp"] + (["pubic"] if params["pubic"] else []) + (["face"] if params["vellus"] else [])
    masks = _region_masks(regions_path, len(glb), wanted)
    nearest = _nearest_vertices(vertices, glb)
    regions = {name: _region_polygons(polygons, nearest, mask) for name, mask in masks.items()}
    chosen = regions["scalp"]
    if params["style"] != "bald" and not chosen:
        raise ValueError("the scalp region holds no faces of the body")
    for name in wanted[1:]:
        if not regions[name]:
            raise ValueError(f"the {name} region holds no faces of the body")
    groups = _hair_node_groups()
    context.progress(0.15, "Scalp located")

    pitch_total = params["eumelanin"] + params["pheomelanin"]
    melanin = min(pitch_total, 1.0)
    redness = min(params["pheomelanin"] / pitch_total, 1.0) if pitch_total > 1e-6 else 0.0
    keep = 1.0 - params["grey"]
    materials = {
        "scalp": _material("Hair.Scalp", melanin * keep, redness * keep),
        "brows": _material("Hair.Brows", min(melanin * 1.2 + 0.05, 1.0) * keep, redness * keep),
        "lashes": _material("Hair.Lashes", min(melanin * 1.4 + 0.1, 1.0) * keep, redness * keep),
        "pubic": _material("Hair.Pubic", min(melanin * 1.1, 1.0) * keep, redness * keep),
        "vellus": _material("Hair.Vellus", melanin * 0.5 * keep, redness * keep),
    }
    counts = {"scalp": 0, "brows": 0, "lashes": 0, "pubic": 0, "vellus": 0}
    modifiers = {}
    seed = params["seed"]
    scalp_scale = min(1.0, params["lengthMm"] / 40.0)  # a short crop takes small offsets

    if params["style"] != "bald":
        context.progress(0.2, "Growing the scalp")
        jaw = keypoints.get(8)
        jaw_z = jaw[2] if jaw is not None else float(vertices[:, 2].max()) - 0.25
        strands, whorl = _scalp_strands(skin, vertices, polygons, chosen, params, jaw_z, rng)
        scalp = _hair_object("Hair.Scalp", strands, materials["scalp"], body, armature, bone_name, collection)
        counts["scalp"] = len(strands)
        whorl_mm = from_blender(whorl)
        modifiers["scalp"] = _add_modifiers(scalp, groups, [
            ("Clump Hair Curves", {"Factor": 0.25}),
            ("Frizz Hair Curves", {"Factor": 0.3, "Distance": 0.0008 * scalp_scale}),
            ("Hair Curves Noise", {"Factor": 0.2, "Distance": 0.002 * scalp_scale}),
        ], seed)
    context.progress(0.5, "Growing the brows")
    brows = _brow_strands(skin, keypoints, params["brows"], rng)
    brow_object = _hair_object("Hair.Brows", brows, materials["brows"], body, armature, bone_name, collection)
    counts["brows"] = len(brows)
    modifiers["brows"] = _add_modifiers(brow_object, groups, [("Frizz Hair Curves", {"Factor": 0.2, "Distance": 0.0003})], seed + 10)
    context.progress(0.55, "Growing the lashes")
    lashes = _lash_strands(skin, keypoints, params["lashes"], rng)
    _hair_object("Hair.Lashes", lashes, materials["lashes"], body, armature, bone_name, collection)
    counts["lashes"] = len(lashes)
    if params["vellus"]:
        context.progress(0.6, "Growing the facial vellus")
        eyes = [keypoints[k] for k in range(36, 48)]
        flow = _vellus_flow(float(numpy.mean([p[2] for p in eyes])), float(numpy.mean([p[0] for p in eyes])))
        strands = _region_strands(skin, vertices, polygons, regions["face"], params["vellus"]["density"], params["vellus"]["lengthMm"] * 0.001, flow, (3, 0.2, 0.0, 0.55), None, rng)
        vellus = _hair_object("Hair.Vellus", strands, materials["vellus"], body, armature, bone_name, collection, (0.000018, 0.000008))
        counts["vellus"] = len(strands)
        modifiers["vellus"] = _add_modifiers(vellus, groups, [("Hair Curves Noise", {"Factor": 0.3, "Distance": 0.0003})], seed + 20)
    if params["pubic"]:
        context.progress(0.65, "Growing the pubic hair")
        group = params["pubic"]
        strands = _region_strands(skin, vertices, polygons, regions["pubic"], group["density"], group["lengthMm"] * 0.001, _pubic_flow, (8, 0.25, 0.12, 0.45), group["curl"] if group["curl"] > 0.02 else None, rng)
        pubic = _hair_object("Hair.Pubic", strands, materials["pubic"], body, armature, _pelvis_bone(armature), collection)
        counts["pubic"] = len(strands)
        modifiers["pubic"] = _add_modifiers(pubic, groups, [
            ("Clump Hair Curves", {"Factor": 0.3}),
            ("Curl Hair Curves", {"Factor": 0.4 * group["curl"], "Random Offset": 1.0}),
            ("Frizz Hair Curves", {"Factor": 0.4, "Distance": 0.0005}),
            ("Hair Curves Noise", {"Factor": 0.2, "Distance": 0.001}),
        ], seed + 30)

    job_dir = f"jobs/{context.job_id}"
    context.progress(0.72, "Saving human.blend")
    with context.atomic_output(f"{job_dir}/human.blend", {".blend"}) as temporary:
        bpy.ops.wm.save_as_mainfile(filepath=str(temporary), compress=True, relative_remap=True, copy=True)

    context.progress(0.8, "Rendering the face and back views")
    scene = bpy.context.scene
    corners = [body.matrix_world @ Vector(c) for c in body.bound_box]
    low = Vector((min(c[i] for c in corners) for i in range(3)))
    high = Vector((max(c[i] for c in corners) for i in range(3)))
    height_m = high[2] - low[2]
    studio(scene, height_m)
    subject = Body(mesh=body, armature=armature, extras={}, height_m=height_m, bounds=(low, high))
    with tempfile.TemporaryDirectory(prefix="aistudio-hair-") as scratch:
        views = []
        for number, view in enumerate(VIEWS):
            context.check_cancelled()
            place_view(scene, view, subject, None)
            path = Path(scratch) / f"{view}.png"
            render_png(scene, str(path), VIEW_WIDTH, VIEW_HEIGHT, VIEW_SAMPLES)
            views.append(path)
            context.progress(0.8 + 0.15 * (number + 1) / len(VIEWS), f"Rendered the {view} view")
        with context.atomic_output(f"{job_dir}/hair.png", {".png"}) as temporary:
            _stitch(views, temporary)

    result = {
        "strands": counts, "whorlMm": whorl_mm, "modifiers": modifiers, "seconds": round(time.monotonic() - started, 2),
        "files": [f"{job_dir}/human.blend", f"{job_dir}/hair.json", f"{job_dir}/hair.png"],
    }
    with context.atomic_output(f"{job_dir}/hair.json", {".json"}) as temporary:
        temporary.write_text(json.dumps(result, indent=2), encoding="utf-8")
    context.progress(1.0, "Hair done")
    return result
