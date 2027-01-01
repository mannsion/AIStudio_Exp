"""The tissue stage's Blender export (3d-implementation.md §S12, §13.4); driven by Verify-TissueStage.ps1.

A 1 m tube (canonical y from 0 to 1) skinned to two bones ('upper' below, 'elbow' above, the hinge about canonical +X) saved as a
.blend, its vertices written as `rest.f32` in reversed order (the export must match by position), and one joint's basis: mode 0 a
radial swell of the upper half driven by compartment 0, mode 1 a sideways shift following the angle. Checked:

- a bad spec is refused (state count, an unknown bone, a file name);
- the mean and both modes are shape keys, the activations rig properties, the GLB a glTF with the morph targets and the jiggle in
  its extras, and the .blend written;
- at 0° the mode-0 key reads 0 relaxed, 0.5 at half activation and 1 at full, and the evaluated surface swells by the mode;
- at 40° and 50° the mode-1 key reads the table there and halfway between its angles;
- the same body as a GLB (split and reordered by the importer) carries the same keys.
"""

import json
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


UPLOADS = "tissue"
ANGLES = [-60.0, -40.0, -20.0, 0.0, 20.0, 40.0, 60.0]
COMPARTMENTS = 2
PER_ANGLE = 1 + COMPARTMENTS * 2
K = 2


class _FakeJob:
    def __init__(self, job_id):
        self.id = job_id
        self.cancel_event = threading.Event()


class _FakeStore:
    def progress(self, job_id, fraction, message):
        print(f"[{fraction:.2f}] {message}", flush=True)


# ---- the fixture ----------------------------------------------------------------------------------------------------------------

def build_fixture(folder):
    folder.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    # an open tube: 11 rings of 24 vertices, radius 0.1, Blender z from 0 to 1
    points, faces = [], []
    for ring in range(11):
        for i in range(24):
            t = 2 * numpy.pi * i / 24
            points.append((0.1 * numpy.cos(t), 0.1 * numpy.sin(t), ring / 10))
    for ring in range(10):
        for i in range(24):
            a, b = ring * 24 + i, ring * 24 + (i + 1) % 24
            faces.append((a, b, b + 24, a + 24))
    mesh = bpy.data.meshes.new("Body")
    mesh.from_pydata(points, [], faces)
    mesh.validate()
    tube = bpy.data.objects.new("Body", mesh)
    bpy.context.scene.collection.objects.link(tube)

    data = bpy.data.armatures.new("Rig")
    rig = bpy.data.objects.new("Rig", data)
    bpy.context.scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    upper = data.edit_bones.new("upper")
    upper.head, upper.tail = (0, 0, 0), (0, 0, 0.5)
    elbow = data.edit_bones.new("elbow")
    elbow.head, elbow.tail = (0, 0, 0.5), (0, 0, 1.0)
    elbow.parent = upper
    bpy.ops.object.mode_set(mode="OBJECT")
    groups = {name: tube.vertex_groups.new(name=name) for name in ("upper", "elbow")}
    for vertex in tube.data.vertices:
        groups["elbow" if vertex.co.z > 0.5 else "upper"].add([vertex.index], 1.0, "REPLACE")
    tube.parent = rig
    modifier = tube.modifiers.new("Skin", "ARMATURE")
    modifier.object = rig
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "body.blend"), check_existing=False)

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.export_scene.gltf(filepath=str(folder / "body.glb"), export_format="GLB", use_selection=True, export_skins=True)

    blender = numpy.array([tuple(v.co) for v in tube.data.vertices])
    canonical = numpy.stack([blender[:, 0], blender[:, 2], -blender[:, 1]], axis=1)[::-1].copy()
    canonical.astype("<f4").tofile(folder / "rest.f32")
    n = len(canonical)

    # mode 0: the upper half swells outward 1 cm; mode 1: everything shifts 1 cm along canonical +Z
    radial = canonical.copy()
    radial[:, 1] = 0
    length = numpy.linalg.norm(radial, axis=1, keepdims=True)
    swell = numpy.where(canonical[:, 1:2] > 0.5, 0.01 * radial / numpy.maximum(length, 1e-9), 0)
    shift = numpy.tile([0.0, 0.0, 0.01], (n, 1))
    numpy.stack([swell, shift]).astype("<f4").tofile(folder / "elbow.modes.f32")
    numpy.zeros((n, 3)).astype("<f4").tofile(folder / "elbow.mean.f32")
    coeff = numpy.zeros((len(ANGLES), PER_ANGLE, K))
    for i in range(len(ANGLES)):
        coeff[i, :, 1] = i / 6
        coeff[i, 1, 0], coeff[i, 2, 0] = 0.5, 1.0   # compartment 0 at 0.5 and 1
        coeff[i, 3, 0], coeff[i, 4, 0] = 0.1, 0.2   # compartment 1
    coeff.reshape(-1, K).astype("<f4").tofile(folder / "elbow.coeff.f32")
    return n


def _spec(body):
    return {
        "body": body, "rest": "rest.f32", "fibre": "axis",
        "joints": [{"id": "elbow", "axis": [1, 0, 0], "angles": ANGLES, "compartments": COMPARTMENTS, "k": K, "states": len(ANGLES) * PER_ANGLE,
                    "modes": "elbow.modes.f32", "mean": "elbow.mean.f32", "coeff": "elbow.coeff.f32"}],
        "jiggle": [{"region": "arms", "modes": [{"hz": 4.0, "damping": 0.2, "amplitude": 0.05}]}],
    }


# ---- reading back ---------------------------------------------------------------------------------------------------------------

def glb_json(path):
    data = path.read_bytes()
    assert data[:4] == b"glTF"
    length, kind = struct.unpack("<II", data[12:20])
    assert kind == 0x4E4F534A
    return json.loads(data[20:20 + length])


def key_value(name):
    body = bpy.data.objects["Body"] if "Body" in bpy.data.objects else max((o for o in bpy.data.objects if o.type == "MESH"), key=lambda o: len(o.data.vertices))
    bpy.context.scene.frame_set(bpy.context.scene.frame_current)
    bpy.context.view_layer.update()
    return body, body.data.shape_keys.key_blocks[name].value


def pose(rig, degrees, activation):
    """The elbow turned about world +X (canonical +X), whatever its rest roll."""
    bone = rig.pose.bones["elbow"]
    local = (bone.bone.matrix_local.to_3x3().inverted() @ Vector((1, 0, 0))).normalized()
    bone.rotation_mode = "AXIS_ANGLE"
    bone.rotation_axis_angle = (numpy.radians(degrees), local.x, local.y, local.z)
    rig["tissue.elbow.0"] = activation
    rig.update_tag()


# ---- the test -------------------------------------------------------------------------------------------------------------------

def verify_tissue_stage(workspace):
    workspace = Path(workspace).resolve()
    vertices = build_fixture(workspace / "uploads" / UPLOADS)
    from pipeline.tissue_stage import export_tissue

    context = JobContext(workspace, _FakeJob("verify-bad"), _FakeStore())
    good = _spec("body.blend")
    for bad in ({**good, "joints": [{**good["joints"][0], "states": 34}]}, {**good, "joints": [{**good["joints"][0], "id": "knee"}]},
                {**good, "rest": "../rest.f32"}, {**good, "body": "body.obj"}):
        try:
            export_tissue(context, {"spec": bad, "uploads": UPLOADS})
        except ValueError:
            pass
        else:
            raise AssertionError(f"a bad spec was exported: {bad}")

    context = JobContext(workspace, _FakeJob("verify-blend"), _FakeStore())
    result = export_tissue(context, {"spec": good, "uploads": UPLOADS})
    json.dumps(result, allow_nan=False)
    assert result["mapped"] == result["vertices"] == vertices, result
    assert result["shapeKeys"] == ["tissue.elbow.mean", "tissue.elbow.0", "tissue.elbow.1"], result
    assert result["activations"] == ["tissue.elbow.0", "tissue.elbow.1"], result
    job_dir = workspace / "jobs" / "verify-blend"
    assert {Path(item["name"]).name for item in result["files"]} == {"body.tissue.glb", "body.tissue.blend"}
    assert (job_dir / "body.tissue.blend").stat().st_size > 0
    gltf = glb_json(job_dir / "body.tissue.glb")
    targets = max(len(p.get("targets", [])) for m in gltf["meshes"] for p in m["primitives"])
    assert targets == 3, targets
    extras = [node.get("extras", {}) for node in gltf["nodes"]] + [mesh.get("extras", {}) for mesh in gltf["meshes"]]
    jiggle = next(json.loads(e["aistudio_jiggle"]) for e in extras if "aistudio_jiggle" in e)
    assert jiggle[0]["region"] == "arms" and jiggle[0]["modes"][0]["hz"] == 4.0, jiggle
    report = {"targets": targets}

    rig = bpy.data.objects["Rig"]
    readings = {}
    for activation, expected in ((0.0, 0.0), (0.5, 0.5), (1.0, 1.0)):
        pose(rig, 0, activation)
        _body, value = key_value("tissue.elbow.0")
        assert abs(value - expected) < 1e-4, f"activation {activation}: mode 0 reads {value}"
        readings[f"a{activation}"] = value
    body, _ = key_value("tissue.elbow.0")
    evaluated = body.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    top = max(range(len(body.data.vertices)), key=lambda i: body.data.vertices[i].co.z * 10 + body.data.vertices[i].co.x)
    moved = (evaluated.vertices[top].co - body.data.shape_keys.reference_key.data[top].co).length
    body.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh_clear()
    assert moved > 0.005, f"full activation moved the top {moved:.4f} m"
    for degrees, expected in ((40, 5 / 6), (50, 11 / 12)):
        pose(rig, degrees, 0.0)
        _body, value = key_value("tissue.elbow.1")
        assert abs(value - expected) < 1e-3, f"{degrees} deg: mode 1 reads {value}"
        readings[f"deg{degrees}"] = value
    report["readings"] = readings

    context = JobContext(workspace, _FakeJob("verify-glb"), _FakeStore())
    from_glb = export_tissue(context, {"spec": _spec("body.glb"), "uploads": UPLOADS})
    assert from_glb["shapeKeys"] == result["shapeKeys"], from_glb
    assert from_glb["mapped"] == from_glb["vertices"], from_glb
    report["glb"] = {"vertices": from_glb["vertices"], "mapped": from_glb["mapped"]}
    return {"status": "passed", **report}


if __name__ == "__main__":
    arguments = sys.argv[sys.argv.index("--") + 1:]
    try:
        print(json.dumps(verify_tissue_stage(arguments[0]), indent=2))
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
