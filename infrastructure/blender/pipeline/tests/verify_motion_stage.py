"""The clip export test for motion_stage (3d-implementation.md §11 S16); driven by Verify-MotionStage.ps1.

A closed cylinder along canonical +Y (0.6 m tall) is rigged by rig_stage's export with two bones, `upper` (y 0.6 -> 0.3) and
`lower` (y 0.3 -> 0), given one shape key `tissue.0`, and exported as the character. A ten-frame clip turns `upper` about canonical
+Z and `lower` about canonical +X, moves the root along +Z and drives the shape key. The handler runs directly through the server's
JobContext:

- broken specs are refused (wrong array sizes, an escaping file name);
- a clip naming a joint the armature lacks is answered with it missing and no file;
- the clip's GLB holds exactly one animation with rotation, translation and morph-weight channels;
- the probe (the posed bone heads at frame 5 against forward kinematics in the canonical frame) is within 0.1 mm, and the
  re-imported animation puts `lower`'s tail where forward kinematics puts it, so the rotation convention survives glTF;
- a shape no mesh has is reported as missing.
"""

import json
import math
from pathlib import Path
import struct
import sys
import threading

import bpy
import numpy
from mathutils import Quaternion, Vector

SERVICE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SERVICE_ROOT))

from server.context import JobContext  # noqa: E402


UPLOADS = "motion"
RADIUS = 0.05
SIDES = 16
RINGS = 61
BONES = [
    {"id": "upper", "parent": None, "head": [0, 0.6, 0], "tail": [0, 0.3, 0], "radius": RADIUS, "frame": [1, 0, 0, 0, -1, 0, 0, 0, -1]},
    {"id": "lower", "parent": "upper", "head": [0, 0.3, 0], "tail": [0, 0, 0], "radius": RADIUS, "frame": [1, 0, 0, 0, -1, 0, 0, 0, -1]},
]
FRAMES = 10
FPS = 30


class _FakeJob:
    def __init__(self, job_id):
        self.id = job_id
        self.cancel_event = threading.Event()


class _FakeStore:
    def progress(self, job_id, fraction, message):
        print(f"[{fraction:.2f}] {message}", flush=True)


def cylinder():
    positions, indices = [], []
    for r in range(RINGS):
        for s in range(SIDES):
            a = 2 * math.pi * s / SIDES
            positions.append((RADIUS * math.cos(a), r * 0.01, RADIUS * math.sin(a)))
    bottom = len(positions)
    positions += [(0, 0, 0), (0, 0.6, 0)]
    for r in range(RINGS - 1):
        for s in range(SIDES):
            a, b = r * SIDES + s, r * SIDES + (s + 1) % SIDES
            indices += [(a, a + SIDES, b), (b, a + SIDES, b + SIDES)]
    for s in range(SIDES):
        indices.append((bottom, s, (s + 1) % SIDES))
        indices.append((bottom + 1, (RINGS - 1) * SIDES + (s + 1) % SIDES, (RINGS - 1) * SIDES + s))
    return numpy.array(positions, dtype="<f4"), numpy.array(indices, dtype="<u4")


def read_glb_json(path):
    data = Path(path).read_bytes()
    assert struct.unpack_from("<I", data, 0)[0] == 0x46546C67, "not a GLB"
    length = struct.unpack_from("<I", data, 12)[0]
    return json.loads(data[20:20 + length].decode("utf-8"))


# ---- the clip, in the canonical frame (pose.ts's convention) --------------------------------------------------------------------

def turn(axis, degrees):
    return Quaternion(Vector(axis), math.radians(degrees))


def clip_at(f):
    upper = turn((0, 0, 1), 3 * f)
    lower = turn((1, 0, 0), 8 * f)
    root = Vector((0, 0, 0.01 * f))
    return upper, lower, root


def forward(f):
    """Canonical heads of upper and lower and lower's tail at frame f."""
    upper, lower, root = clip_at(f)
    upper_head = Vector(BONES[0]["head"]) + root
    lower_head = upper_head + upper @ Vector((0, -0.3, 0))
    lower_tail = lower_head + (upper @ lower) @ Vector((0, -0.3, 0))
    return upper_head, lower_head, lower_tail


def write_clip(uploads):
    rotations = numpy.zeros((FRAMES, 2, 4), dtype="<f4")
    translation = numpy.zeros((FRAMES, 3), dtype="<f4")
    for f in range(FRAMES):
        upper, lower, root = clip_at(f)
        rotations[f, 0] = tuple(upper)
        rotations[f, 1] = tuple(lower)
        translation[f] = tuple(root)
    rotations.tofile(uploads / "clip.rot.f32")
    translation.tofile(uploads / "clip.root.f32")
    morphs = numpy.array([[f / (FRAMES - 1), 0.5] for f in range(FRAMES)], dtype="<f4")
    morphs.tofile(uploads / "clip.morph.f32")


def canonical(vector):
    return Vector((vector.x, vector.z, -vector.y))


def verify_motion_stage(workspace):
    workspace = Path(workspace).resolve()
    uploads = workspace / "uploads" / UPLOADS
    uploads.mkdir(parents=True, exist_ok=True)
    positions, indices = cylinder()
    positions.tofile(uploads / "positions.f32")
    indices.tofile(uploads / "indices.u32")
    vertices = len(positions)
    joints = numpy.where(positions[:, 1] >= 0.3, 0, 1).astype("<u2").reshape(vertices, 1)
    weights = numpy.ones((vertices, 1), dtype="<f4")
    joints.tofile(uploads / "weights.joint.u16")
    weights.tofile(uploads / "weights.weight.f32")

    from pipeline.rig_stage import export_rigged
    from pipeline.motion_stage import export_clips

    # ---- the character: the rigged cylinder with one shape key
    context = JobContext(workspace, _FakeJob("verify-rigged"), _FakeStore())
    export_rigged(context, {"spec": {"positions": "positions.f32", "indices": "indices.u32", "bones": BONES, "joint": "weights.joint.u16", "weight": "weights.weight.f32", "slots": 1}, "uploads": UPLOADS})
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(workspace / "jobs" / "verify-rigged" / "body.rigged.glb"))
    body = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"][0]
    body.shape_key_add(name="Basis", from_mix=False)
    key = body.shape_key_add(name="tissue.0", from_mix=False)
    for point in key.data:
        point.co.x += 0.01
    bpy.ops.export_scene.gltf(filepath=str(uploads / "character.glb"), export_format="GLB", use_selection=False, export_skins=True, export_morph=True, export_animations=False)
    write_clip(uploads)

    clip = {
        "id": "clip-1", "fps": FPS, "frames": FRAMES, "joints": ["upper", "lower"], "root": "upper",
        "rotations": "clip.rot.f32", "translation": "clip.root.f32",
        "morphs": {"file": "clip.morph.f32", "shapes": ["tissue.0", "absent"]},
        "probe": {"frame": 5, "heads": {"upper": list(forward(5)[0]), "lower": list(forward(5)[1])}},
    }
    spec = {"character": "character.glb", "clips": [clip]}
    context = JobContext(workspace, _FakeJob("verify-clips"), _FakeStore())
    for broken in (
        {**spec, "clips": [{**clip, "frames": FRAMES + 1}]},
        {**spec, "character": "../escape.glb"},
        {**spec, "clips": [clip, clip]},
    ):
        try:
            export_clips(context, {"spec": broken, "uploads": UPLOADS})
        except ValueError:
            pass
        else:
            raise AssertionError("a broken spec must be refused")

    lacking = {**clip, "id": "clip-x", "joints": ["upper", "nobody"], "probe": None}
    lacking_rot = numpy.zeros((FRAMES, 2, 4), dtype="<f4")
    lacking_rot[:, :, 0] = 1
    lacking_rot.tofile(uploads / "lacking.rot.f32")
    lacking["rotations"] = "lacking.rot.f32"
    result = export_clips(context, {"spec": {**spec, "clips": [clip, lacking]}, "uploads": UPLOADS})
    json.dumps(result, allow_nan=False)
    answers = {item["id"]: item for item in result["clips"]}
    assert answers["clip-x"]["missing"] == ["nobody"] and answers["clip-x"]["file"] == "", answers["clip-x"]
    one = answers["clip-1"]
    assert one["frames"] == FRAMES and one["bones"] == 2 and one["matched"] == 2 and one["missing"] == [], one
    assert one["missingShapes"] == ["absent"], one
    assert one["probeErrorM"] < 1e-4, f"probe {one['probeErrorM']}"
    assert {Path(item["name"]).name for item in result["files"]} == {"clip-1.glb"}, result["files"]

    path = workspace / one["file"]
    gltf = read_glb_json(path)
    animations = gltf.get("animations", [])
    assert len(animations) == 1, f"{len(animations)} animations"
    paths = {channel["target"]["path"] for channel in animations[0]["channels"]}
    assert {"rotation", "translation", "weights"} <= paths, paths

    # ---- the round trip: the re-imported animation puts lower's tail where forward kinematics does
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.render.fps = FPS
    bpy.ops.import_scene.gltf(filepath=str(path))
    rig = [obj for obj in bpy.context.scene.objects if obj.type == "ARMATURE"][0]
    tails = []
    for frame in range(0, FRAMES + 3):
        bpy.context.scene.frame_set(frame)
        bpy.context.view_layer.update()
        tails.append(canonical(rig.matrix_world @ rig.pose.bones["lower"].tail))
    for f in (5, FRAMES - 1):
        expected = forward(f)[2]
        best = min((tail - expected).length for tail in tails)
        assert best < 1e-3, f"frame {f}: lower's tail is {best:.5f} m off"

    return {"status": "passed", "probeErrorM": one["probeErrorM"], "glbBytes": path.stat().st_size}


if __name__ == "__main__":
    arguments = sys.argv[sys.argv.index("--") + 1:]
    try:
        print(json.dumps(verify_motion_stage(arguments[0]), indent=2))
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
