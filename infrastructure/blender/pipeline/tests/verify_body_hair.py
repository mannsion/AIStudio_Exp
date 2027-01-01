"""The hair test for body_hair; driven by Verify-BodyHair.ps1.

A synthetic head (a sphere of radius 0.1 m, centre y 1.65, on a neck cylinder, face toward +Z canonical) with a `head` bone, its
body.glb, a regions.npz with the upper half labelled scalp, a keypoints.json with brow and eye points on the face and a human.blend
made here. `hair_body` runs with style `short` and then `bald`:

- scalp strands > 0 then 0; brows and lashes > 0 both times; `pubic` (the neck's front, parented to a `pelvis` bone) and `vellus`
  (the face region) when asked, and a region the regions.npz lacks refused;
- every hair object is parented to its bone;
- no strand point lies inside the sphere;
- the scalp strands round the crown whorl turn one way about it, and the whorl is high and behind;
- pubic strands are coiled, with a spread of coil tightness; vellus above the eyes grows up and below them down;
- each hair object carries its Geometry Nodes modifiers from the bundled assets, and every hair material is a Chiang Principled
  Hair BSDF with the cuticle Offset at 2.5 degrees;
- hair.png exists (two views side by side) and hair.json matches the result.
"""

import json
import math
from pathlib import Path
import struct
import sys
import threading

import bpy
import numpy
from mathutils import Vector

SERVICE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SERVICE_ROOT))

from server.context import JobContext  # noqa: E402
from pipeline.body_common import to_blender  # noqa: E402


UPLOADS = "hair"
RADIUS = 0.1
CENTRE_Y = 1.65
RINGS, SEGMENTS = 24, 48


class _FakeJob:
    def __init__(self, job_id):
        self.id = job_id
        self.cancel_event = threading.Event()


class _FakeStore:
    def progress(self, job_id, fraction, message):
        print(f"[{fraction:.2f}] {message}", flush=True)


def head_mesh():
    """Canonical (Y up, +Z front) positions in metres and triangles: a UV sphere, then a neck cylinder."""
    positions, triangles = [], []
    positions.append((0.0, CENTRE_Y + RADIUS, 0.0))
    for r in range(1, RINGS):
        theta = math.pi * r / RINGS
        for s in range(SEGMENTS):
            phi = 2 * math.pi * s / SEGMENTS
            positions.append((RADIUS * math.sin(theta) * math.sin(phi), CENTRE_Y + RADIUS * math.cos(theta), RADIUS * math.sin(theta) * math.cos(phi)))
    positions.append((0.0, CENTRE_Y - RADIUS, 0.0))
    south = len(positions) - 1
    for s in range(SEGMENTS):
        triangles.append((0, 1 + (s + 1) % SEGMENTS, 1 + s))
    for r in range(RINGS - 2):
        for s in range(SEGMENTS):
            a, b = 1 + r * SEGMENTS + s, 1 + r * SEGMENTS + (s + 1) % SEGMENTS
            triangles += [(a, b, a + SEGMENTS), (b, b + SEGMENTS, a + SEGMENTS)]
    last = 1 + (RINGS - 2) * SEGMENTS
    for s in range(SEGMENTS):
        triangles.append((south, last + s, last + (s + 1) % SEGMENTS))
    neck = len(positions)
    for r in range(8):
        for s in range(SEGMENTS):
            phi = 2 * math.pi * s / SEGMENTS
            positions.append((0.05 * math.sin(phi), CENTRE_Y - 0.09 - r * 0.05, 0.05 * math.cos(phi)))
    for r in range(7):
        for s in range(SEGMENTS):
            a, b = neck + r * SEGMENTS + s, neck + r * SEGMENTS + (s + 1) % SEGMENTS
            triangles += [(a, a + SEGMENTS, b), (b, a + SEGMENTS, b + SEGMENTS)]
    return numpy.array(positions, dtype="<f4"), numpy.array(triangles, dtype="<u4")


def write_glb(path, positions, triangles):
    blob = positions.tobytes() + triangles.reshape(-1).tobytes()
    document = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "buffers": [{"byteLength": len(blob)}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": positions.nbytes}, {"buffer": 0, "byteOffset": positions.nbytes, "byteLength": triangles.nbytes}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(positions), "type": "VEC3"},
            {"bufferView": 1, "componentType": 5125, "count": triangles.size, "type": "SCALAR"},
        ],
    }
    text = json.dumps(document).encode("utf-8")
    text += b" " * (-len(text) % 4)
    blob += b"\0" * (-len(blob) % 4)
    total = 12 + 8 + len(text) + 8 + len(blob)
    path.write_bytes(struct.pack("<III", 0x46546C67, 2, total) + struct.pack("<II", len(text), 0x4E4F534A) + text + struct.pack("<II", len(blob), 0x004E4942) + blob)


def face_point(x_mm, dy_mm):
    """A point on the sphere's front (canonical mm): x across, dy above the centre."""
    z = math.sqrt(max((RADIUS * 1000) ** 2 - x_mm ** 2 - dy_mm ** 2, 0.0))
    return [x_mm, CENTRE_Y * 1000 + dy_mm, z]


def keypoints_document():
    points = [{"i": n, "name": f"kp{n}", "mm": None, "weight": 1.0} for n in range(133)]

    def put(k, mm):
        points[23 + k]["mm"] = mm

    for sign, ids in ((-1, range(17, 22)), (1, range(26, 21, -1))):
        for n, k in enumerate(ids):  # outer end to inner end, 17..21 on -x, 26..22 on +x
            x = sign * (55 - n * 10)
            put(k, face_point(x, 36 + 6 * math.sin(math.pi * n / 4)))
    for sign, first in ((-1, 36), (1, 42)):
        centre = sign * 32
        corners = (centre - 14, centre + 14) if sign < 0 else (centre + 14, centre - 14)
        outer, inner = corners if sign < 0 else (corners[1], corners[0])
        a, b = (outer, inner) if first == 36 else (inner, outer)
        upper = [face_point(a, 15), face_point(a + (b - a) / 3, 20), face_point(a + 2 * (b - a) / 3, 20), face_point(b, 15)]
        lower = [face_point(b + (a - b) / 3, 11), face_point(b + 2 * (a - b) / 3, 11)]
        for offset, mm in zip((0, 1, 2, 3), upper):
            put(first + offset, mm)
        put(first + 4, lower[0])
        put(first + 5, lower[1])
        # the chin lowest point is point 8 of the jaw
    put(8, face_point(0, -95))
    return {"schema": "aistudio.body-keypoints/1", "set": "dwpose", "plan": "test", "count": 133, "points": points}


def make_blend(path, positions, triangles):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    blender = [(float(x), -float(z), float(y)) for x, y, z in positions]
    mesh = bpy.data.meshes.new("Body")
    mesh.from_pydata(blender, [], [tuple(int(i) for i in t) for t in triangles])
    mesh.update()
    body = bpy.data.objects.new("Body", mesh)
    bpy.context.scene.collection.objects.link(body)
    armature_data = bpy.data.armatures.new("Rig")
    armature = bpy.data.objects.new("Rig", armature_data)
    bpy.context.scene.collection.objects.link(armature)
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="EDIT")
    root = armature_data.edit_bones.new("root")
    root.head, root.tail = (0, 0, 0), (0, 0, 1.4)
    head = armature_data.edit_bones.new("head")
    head.head, head.tail = (0, 0, CENTRE_Y - 0.1), (0, 0, CENTRE_Y + 0.1)
    head.parent = root
    pelvis = armature_data.edit_bones.new("pelvis")
    pelvis.head, pelvis.tail = (0, 0, 0.85), (0, 0, 1.0)
    pelvis.parent = root
    bpy.ops.object.mode_set(mode="OBJECT")
    group = body.vertex_groups.new(name="head")
    group.add(list(range(len(blender))), 1.0, "REPLACE")
    modifier = body.modifiers.new("Armature", "ARMATURE")
    modifier.object = armature
    bpy.ops.wm.save_as_mainfile(filepath=str(path))


def run(workspace, style, job_id, extra=None):
    from pipeline.body_hair import hair_body

    spec = {
        "blend": "human.blend", "body": "body.glb", "regions": "regions.npz", "keypoints": "keypoints.json", "seed": 7,
        "hair": {
            "style": style, "lengthMm": 45, "density": 6, "curl": 0.3, "parting": "left",
            "eumelanin": 0.6, "pheomelanin": 0.2, "grey": 0.1,
            "brows": {"density": 120, "lengthMm": 7}, "lashes": {"density": 300, "lengthMm": 9},
            **(extra or {}),
        },
    }
    context = JobContext(workspace, _FakeJob(job_id), _FakeStore())
    result = hair_body(context, {"spec": spec, "uploads": UPLOADS})
    json.dumps(result, allow_nan=False)
    return result, Path(workspace) / "jobs" / job_id


def curves(obj):
    """Per curve its world points (k, 3) in Blender's frame."""
    points = numpy.zeros(len(obj.data.points) * 3, dtype=numpy.float32)
    obj.data.points.foreach_get("position", points)
    world = numpy.array([tuple(obj.matrix_world @ Vector(p)) for p in points.reshape(-1, 3)])
    return [world[c.first_point_index:c.first_point_index + c.points_length] for c in obj.data.curves]


def check_whorl(result):
    """Scalp strands within 3 cm of the whorl rotate one way about its axis; the whorl is above the equator and behind (anatomy frame)."""
    whorl_mm = result["whorlMm"]
    assert whorl_mm[1] > CENTRE_Y * 1000 + 20 and whorl_mm[2] < 0, whorl_mm
    point = Vector(to_blender(whorl_mm))
    centre = Vector((0.0, 0.0, CENTRE_Y))
    axis = (point - centre).normalized()
    signs = []
    for strand in curves(bpy.data.objects["Hair.Scalp"]):
        root = Vector(strand[0])
        if (root - point).length < 0.03 and (root - point).length > 0.004:
            turn = (root - point).cross(Vector(strand[1]) - root).dot(axis)
            signs.append(1.0 if turn > 0 else -1.0)
    assert len(signs) >= 20, f"only {len(signs)} strands near the whorl"
    assert abs(sum(signs) / len(signs)) > 0.5, f"the strands do not swirl one way: {sum(signs) / len(signs):.2f}"
    assert sum(signs) < 0, "the whorl turns clockwise"


def tortuosity(strand):
    chord = float(numpy.linalg.norm(strand[-1] - strand[0]))
    return float(numpy.linalg.norm(numpy.diff(strand, axis=0), axis=1).sum() / max(chord, 1e-9))


def check_pubic_and_vellus(result):
    pubic = curves(bpy.data.objects["Hair.Pubic"])
    coil = numpy.array([tortuosity(strand) for strand in pubic])
    assert numpy.median(coil) > 1.3 and coil.std() > 0.05, (float(numpy.median(coil)), float(coil.std()))
    eye_z = CENTRE_Y + 0.015
    up_above, down_below, above, below = 0, 0, 0, 0
    for strand in curves(bpy.data.objects["Hair.Vellus"]):
        rise = strand[-1][2] - strand[0][2]
        if strand[0][2] > eye_z + 0.015:
            above, up_above = above + 1, up_above + (rise > 0)
        elif strand[0][2] < eye_z:
            below, down_below = below + 1, down_below + (rise < 0)
    assert below > 0 and down_below / below > 0.8, (down_below, below)
    assert above == 0 or up_above / above > 0.8, (up_above, above)


def check_materials_and_modifiers(result, expected):
    from pipeline.body_hair import HAIR_NODE_GROUPS

    for name in expected:
        obj = bpy.data.objects[name]
        group = name.split(".")[1].lower()
        names = [m.name for m in obj.modifiers if m.type == "NODES"]
        assert names == result["modifiers"].get(group, []), (name, names, result["modifiers"])
        assert all(m.node_group is not None and m.node_group.library is None and m.name in HAIR_NODE_GROUPS for m in obj.modifiers), name
        hair = next(n for n in obj.data.materials[0].node_tree.nodes if n.bl_idname == "ShaderNodeBsdfHairPrincipled")
        assert hair.model == "CHIANG" and hair.parametrization == "MELANIN", name
        assert abs(hair.inputs["Offset"].default_value - math.radians(2.5)) < 1e-6, hair.inputs["Offset"].default_value
    assert result["modifiers"]["brows"] == ["Frizz Hair Curves"], result["modifiers"]


def check_objects(result, style, extra=()):
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    hair = {o.name: o for o in bpy.data.objects if o.name.startswith("Hair.")}
    expected = {"Hair.Brows", "Hair.Lashes"} | (set() if style == "bald" else {"Hair.Scalp"}) | set(extra)
    assert set(hair) == expected, set(hair)
    # inside the head mesh itself (Blender's frame: canonical (x, y, z) is (x, -z, y)), not the sphere it approximates: brows lie
    # on the skin, and a face of the mesh sits up to its sagitta inside the sphere
    positions, triangles = head_mesh()
    tree = BVHTree.FromPolygons([(x, -z, y) for x, y, z in positions], [tuple(f) for f in triangles])
    for name, obj in hair.items():
        assert obj.parent is not None and obj.parent.type == "ARMATURE", name
        assert obj.parent_type == "BONE" and obj.parent_bone == ("pelvis" if name == "Hair.Pubic" else "head"), name
        points = numpy.zeros(len(obj.data.points) * 3, dtype=numpy.float32)
        obj.data.points.foreach_get("position", points)
        points = points.reshape(-1, 3)
        world = numpy.array([tuple(obj.matrix_world @ __import__("mathutils").Vector(p)) for p in points])
        inside = 0
        for point in world:
            location, normal, _, _ = tree.find_nearest(Vector(point))
            inside += location is not None and (Vector(point) - location).dot(normal) < -1e-6
        assert not inside, f"{name}: {inside} points inside the head"
        assert len(obj.data.curves) == result["strands"][name.split(".")[1].lower()], name


def verify_body_hair(workspace):
    workspace = Path(workspace).resolve()
    uploads = workspace / "uploads" / UPLOADS
    uploads.mkdir(parents=True, exist_ok=True)
    positions, triangles = head_mesh()
    write_glb(uploads / "body.glb", positions, triangles)
    # scalp: the upper cap; face: the front band below it; pubic: the neck's front (every vertex past the sphere's)
    labels = numpy.zeros(len(positions), dtype="<i2")
    sphere = 2 + (RINGS - 1) * SEGMENTS
    labels[(positions[:, 1] > CENTRE_Y + 0.04)] = 1
    labels[(positions[:, 2] > 0.03) & (numpy.abs(positions[:, 1] - CENTRE_Y) <= 0.07) & (positions[:, 1] <= CENTRE_Y + 0.04)] = 2
    labels[sphere:][positions[sphere:, 2] > 0] = 4
    names = numpy.array(["skin", "scalp", "face", "eyelid", "pubic"])
    numpy.savez(uploads / "regions.npz", labels=labels, names=names)
    (uploads / "keypoints.json").write_text(json.dumps(keypoints_document()), encoding="utf-8")
    make_blend(uploads / "human.blend", positions, triangles)

    extra = {"pubic": {"density": 40, "curl": 0.9, "lengthMm": 30}, "vellus": {"density": 60, "lengthMm": 2}}
    # a region the regions.npz lacks is refused
    numpy.savez(uploads / "regions-bare.npz", labels=labels, names=numpy.array(["skin", "scalp", "face", "eyelid", "other"]))
    try:
        from pipeline.body_hair import hair_body

        bare = {"blend": "human.blend", "body": "body.glb", "regions": "regions-bare.npz", "keypoints": "keypoints.json", "seed": 7, "hair": {
            "style": "short", "lengthMm": 45, "density": 6, "curl": 0.3, "parting": "left", "eumelanin": 0.6, "pheomelanin": 0.2, "grey": 0.1,
            "brows": {"density": 120, "lengthMm": 7}, "lashes": {"density": 300, "lengthMm": 9}, "pubic": extra["pubic"]}}
        hair_body(JobContext(workspace, _FakeJob("verify-bare"), _FakeStore()), {"spec": bare, "uploads": UPLOADS})
    except ValueError:
        pass
    else:
        raise AssertionError("a pubic group without a pubic region must be refused")

    for style, job_id, groups in (("short", "verify-short", extra), ("bald", "verify-bald", {})):
        make_blend(uploads / "human.blend", positions, triangles)
        result, job_dir = run(workspace, style, job_id, groups)
        strands = result["strands"]
        assert strands["brows"] > 0 and strands["lashes"] > 0, strands
        assert (strands["scalp"] > 0) == (style != "bald"), strands
        assert (strands["pubic"] > 0 and strands["vellus"] > 0) == bool(groups), strands
        assert (result["whorlMm"] is not None) == (style != "bald"), result["whorlMm"]
        assert (job_dir / "human.blend").stat().st_size > 0
        assert (job_dir / "hair.png").stat().st_size > 0
        assert json.loads((job_dir / "hair.json").read_text(encoding="utf-8"))["strands"] == strands
        image = bpy.data.images.load(str(job_dir / "hair.png"))
        assert tuple(image.size) == (1536, 576), tuple(image.size)
        bpy.data.images.remove(image)
        check_objects(result, style, [f"Hair.{name.title()}" for name in groups])
        material_names = [f"Hair.{name.title()}" for name in ("brows", "lashes", *groups)] + ([] if style == "bald" else ["Hair.Scalp"])
        check_materials_and_modifiers(result, [n for n in material_names if n != "Hair.Lashes"])
        if style != "bald":
            check_whorl(result)
        if groups:
            check_pubic_and_vellus(result)
        print(f"{style}: {strands}", flush=True)
    print("body hair: ok", flush=True)


if __name__ == "__main__":
    verify_body_hair(sys.argv[sys.argv.index("--") + 1])
