"""The bone-heat and rigged-export test for rig_stage (3d-implementation.md §11 S10); driven by Verify-RigStage.ps1.

A closed cylinder along canonical +Y (radius 0.05 m, 0.6 m tall, rings every 1 cm) is uploaded as raw f32 positions and u32
indices with two bones, `upper` (y 0.6 -> 0.3) and `lower` (y 0.3 -> 0). The handlers run directly through the server's JobContext:

- bone heat returns one row per vertex in our order, every weighted row sums to 1, nothing is left unweighted, the top ring is
  `upper`'s and the bottom ring `lower`'s;
- the rigged export writes a GLB with one skin of both bones, one morph target per corrective mode and the corrective table in the
  mesh's extras, and a .blend; turning `lower` 90 degrees about its local x drives the corrective's shape key to its coefficient,
  and the dual-quaternion joint gets its blended armature modifier.
"""

import json
import math
from pathlib import Path
import struct
import sys
import threading

import bpy
import numpy

SERVICE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SERVICE_ROOT))

from server.context import JobContext  # noqa: E402


UPLOADS = "rig"
RADIUS = 0.05
SIDES = 16
RINGS = 61
BONES = [
    {"id": "upper", "parent": None, "head": [0, 0.6, 0], "tail": [0, 0.3, 0], "radius": RADIUS, "frame": [1, 0, 0, 0, -1, 0, 0, 0, -1]},
    {"id": "lower", "parent": "upper", "head": [0, 0.3, 0], "tail": [0, 0, 0], "radius": RADIUS, "frame": [1, 0, 0, 0, -1, 0, 0, 0, -1]},
]
COEFFICIENT = 0.8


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


def verify_rig_stage(workspace):
    workspace = Path(workspace).resolve()
    uploads = workspace / "uploads" / UPLOADS
    uploads.mkdir(parents=True, exist_ok=True)
    positions, indices = cylinder()
    positions.tofile(uploads / "positions.f32")
    indices.tofile(uploads / "indices.u32")
    vertices = len(positions)
    report = {}

    from pipeline.rig_stage import bone_heat, export_rigged

    # ---- bone heat
    context = JobContext(workspace, _FakeJob("verify-heat"), _FakeStore())
    spec = {"positions": "positions.f32", "indices": "indices.u32", "bones": BONES, "slots": 4}
    for broken in ({**spec, "bones": [{**BONES[1], "parent": "nobody"}]}, {**spec, "positions": "../escape.f32"}):
        try:
            bone_heat(context, {"spec": broken, "uploads": UPLOADS})
        except ValueError:
            pass
        else:
            raise AssertionError("a broken spec must be refused")
    result = bone_heat(context, {"spec": spec, "uploads": UPLOADS})
    json.dumps(result, allow_nan=False)
    job_dir = workspace / "jobs" / "verify-heat"
    assert {Path(item["name"]).name for item in result["files"]} == {"heat.joint.u16", "heat.weight.f32"}
    joints = numpy.fromfile(job_dir / "heat.joint.u16", dtype="<u2").reshape(vertices, 4)
    weights = numpy.fromfile(job_dir / "heat.weight.f32", dtype="<f4").reshape(vertices, 4)
    assert result["vertices"] == vertices and result["unweighted"] == 0, result
    assert result["emptyBones"] == [], result
    assert numpy.all(numpy.abs(weights.sum(axis=1) - 1) < 1e-5), "weights must sum to 1"

    def dominant(vertex):
        return int(joints[vertex, int(numpy.argmax(weights[vertex]))])

    top, bottom = (RINGS - 1) * SIDES, 0
    assert all(dominant(top + s) == 0 for s in range(SIDES)), "the top ring is upper's"
    assert all(dominant(bottom + s) == 1 for s in range(SIDES)), "the bottom ring is lower's"
    report["heat"] = {"vertices": vertices}

    # ---- the rigged export
    joints.tofile(uploads / "weights.joint.u16")
    weights.tofile(uploads / "weights.weight.f32")
    basis = numpy.zeros((1, vertices, 3), dtype="<f4")
    basis[0, :, 0] = 0.01
    basis.tofile(uploads / "lower.basis.f32")
    corrective = {
        "joint": "lower", "kind": "analytic", "modes": 1, "basis": "lower.basis.f32",
        "poses": [{"id": "lower.hinge.max", "axis": [1, 0, 0], "degrees": 90, "coefficients": [COEFFICIENT]}],
    }
    context = JobContext(workspace, _FakeJob("verify-export"), _FakeStore())
    export = {**spec, "joint": "weights.joint.u16", "weight": "weights.weight.f32", "slots": 4, "correctives": [corrective], "dq": ["lower"]}
    result = export_rigged(context, {"spec": export, "uploads": UPLOADS})
    json.dumps(result, allow_nan=False)
    job_dir = workspace / "jobs" / "verify-export"
    assert {Path(item["name"]).name for item in result["files"]} == {"body.rigged.glb", "body.rigged.blend"}
    assert result["shapeKeys"] == ["corrective.lower.0"], result
    gltf = read_glb_json(job_dir / "body.rigged.glb")
    skins = gltf.get("skins", [])
    assert len(skins) == 1 and len(skins[0]["joints"]) == 2, skins
    assert {gltf["nodes"][j]["name"] for j in skins[0]["joints"]} == {"upper", "lower"}
    primitives = [p for mesh in gltf["meshes"] for p in mesh["primitives"]]
    assert all(len(p.get("targets", [])) == 1 for p in primitives), "one morph target per corrective mode"
    extras = [node.get("extras", {}) for node in gltf["nodes"]] + [mesh.get("extras", {}) for mesh in gltf["meshes"]]
    tables = [json.loads(item["aistudio_correctives"]) for item in extras if "aistudio_correctives" in item]
    assert tables and tables[0][0]["joint"] == "lower", extras
    assert (job_dir / "body.rigged.blend").stat().st_size > 0

    # the scene the export left: the corrective's driver follows the joint, dual quaternions blend on the flagged joint
    body, rig = bpy.data.objects["Body"], bpy.data.objects["Rig"]
    dual = [m for m in body.modifiers if m.type == "ARMATURE" and m.use_deform_preserve_volume]
    assert len(dual) == 1 and dual[0].use_multi_modifier and dual[0].vertex_group == "dq_blend"
    key = body.data.shape_keys.key_blocks["corrective.lower.0"]
    pose = rig.pose.bones["lower"]
    pose.rotation_mode = "QUATERNION"
    pose.rotation_quaternion = (math.cos(math.pi / 4), math.sin(math.pi / 4), 0, 0)
    bpy.context.scene.frame_set(bpy.context.scene.frame_current)
    bpy.context.view_layer.update()
    assert abs(key.value - COEFFICIENT) < 0.05, f"driven to {key.value}"
    pose.rotation_quaternion = (1, 0, 0, 0)
    bpy.context.scene.frame_set(bpy.context.scene.frame_current)
    bpy.context.view_layer.update()
    assert abs(key.value) < 1e-6, f"at rest {key.value}"
    report["export"] = {"glbBytes": (job_dir / "body.rigged.glb").stat().st_size}

    return {"status": "passed", **report}


if __name__ == "__main__":
    arguments = sys.argv[sys.argv.index("--") + 1:]
    try:
        print(json.dumps(verify_rig_stage(arguments[0]), indent=2))
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
