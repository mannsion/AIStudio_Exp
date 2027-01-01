"""The rig_body test for the engine's face shapes and extra joints; driven by Verify-BodyRigEngine.ps1.

verify_body_rig's synthetic body (a humanoid armature of cylinders, anatomy frame, mm) is written as body.glb; face.npz holds two
expressions as deltas on body.glb's vertices in GLB order (`jawOpen` lowers everything above 1.56 m by 10 mm, `eyeBlinkLeft` moves the
head's left half 2 mm to the side) and extra.json two jiggle joints (`breast_L` on the lumbar bone with spring settings, `breast_L_tip`
on it with a roll). rig_body runs through the server's JobContext with only those layers:

- both expressions are shape keys of the body, counted in `shapeKeys`; each value is driven by the custom property of its name on the
  non-deforming `face` control bone (0 to 1), and setting `jawOpen` to 1 lowers the head's vertices by 10 mm;
- both extra joints are deform bones of the "extra" collection, parented as given, placed where given, with `spring_stiffness`,
  `spring_damping` and `spring_gravity` on the bone and its pose bone (none on the tip, which has no spring);
- every check of the result is ok; a parent that is no bone, a broken joint and a broken shape file are refused;
- export_body writes the rig as GLB and FBX: the GLB's skin holds both extra joints (not the face control), their nodes carry the
  spring settings as extras and the body's morph targets are named for the expressions; the FBX carries `spring_stiffness`.
"""

import json
import math
from pathlib import Path
import shutil
import sys

import bpy
import numpy
from mathutils import Vector

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS))

from verify_body_rig import LIMITS, _FakeJob, _FakeStore, blender, build_body, export, fresh, skeleton_json  # noqa: E402
from server.context import JobContext  # noqa: E402


UPLOADS = "bodyrigengine"
EXPORT = "bodyrigengine-export"
SPRING = {"stiffness": 0.4, "damping": 0.2, "gravity": 0.1}
EXTRA = [
    {"id": "breast_L", "parent": "lumbosacral", "head": [100, 1300, 80], "tail": [100, 1300, 140], "spring": SPRING},
    {"id": "breast_L_tip", "parent": "breast_L", "head": [100, 1300, 140], "tail": [100, 1300, 180], "roll": 10},
]
SHAPES = ("jawOpen", "eyeBlinkLeft")


def read_glb_json(path):
    data = Path(path).read_bytes()
    length = int.from_bytes(data[12:16], "little")
    return json.loads(data[20:20 + length].decode("utf-8"))


def refused(rig_body, context, spec, what):
    try:
        rig_body(context, {"spec": spec, "uploads": UPLOADS})
    except ValueError:
        return
    raise AssertionError(f"{what} must be refused")


def evaluated_points(obj):
    bpy.context.view_layer.update()
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    try:
        return numpy.array([tuple(v.co) for v in mesh.vertices], dtype=numpy.float64)
    finally:
        evaluated.to_mesh_clear()


def verify_body_rig_engine(workspace):
    workspace = Path(workspace).resolve()
    uploads = workspace / "uploads" / UPLOADS
    uploads.mkdir(parents=True, exist_ok=True)

    fresh()
    build_body()
    bpy.context.scene["aistudioBody"] = {"plan": "test", "limits": LIMITS}
    export(uploads / "body.glb", export_skins=True, export_morph=False)
    (uploads / "skeleton.json").write_text(json.dumps(skeleton_json()), encoding="utf-8")
    (uploads / "extra.json").write_text(json.dumps(EXTRA), encoding="utf-8")
    (uploads / "ghost.json").write_text(json.dumps([{**EXTRA[0], "parent": "ghost"}]), encoding="utf-8")
    (uploads / "short.json").write_text(json.dumps([{**EXTRA[0], "tail": EXTRA[0]["head"]}]), encoding="utf-8")

    from pipeline import body_rig as module
    from pipeline.body_rig import rig_body
    from pipeline.body_export import export_body

    # face.npz: deltas in body.glb's frame (Y-up, metres) on its vertices in GLB order
    glb = module._glb_positions(uploads / "body.glb")
    head = glb[:, 2] > 1.56
    jaw = numpy.zeros((len(glb), 3))
    jaw[head, 1] = -0.01
    blink = numpy.zeros((len(glb), 3))
    blink[(glb[:, 2] > 1.55) & (glb[:, 0] > 0), 0] = 0.002
    assert head.any(), "the fixture has no vertex above 1.56 m"
    numpy.savez(uploads / "face.npz", jawOpen=jaw, eyeBlinkLeft=blink)
    numpy.savez(uploads / "face_bad.npz", jawOpen=jaw[:, :2])

    spec = {"body": "body.glb", "skeleton": "skeleton.json", "faceShapes": "face.npz", "extraJoints": "extra.json",
            "limits": False, "ik": False, "muscleRig": False, "correctives": False, "face": {"eyes": False, "jaw": False},
            "itasc": False, "splineIk": False, "ligaments": False, "fascia": False, "cage": False, "membrane": False}
    context = JobContext(workspace, _FakeJob("verify-rig-engine"), _FakeStore())
    refused(rig_body, context, {**spec, "faceShapes": "face.glb"}, "a face file that is no .npz")
    refused(rig_body, context, {**spec, "extraJoints": "ghost.json"}, "an extra joint whose parent is no bone")
    refused(rig_body, context, {**spec, "extraJoints": "short.json"}, "an extra joint with no length")
    refused(rig_body, context, {**spec, "faceShapes": "face_bad.npz"}, "face deltas that are not (N, 3)")

    result = rig_body(context, {"spec": spec, "uploads": UPLOADS})
    json.dumps(result, allow_nan=False)
    failed = [c for c in result["checks"] if not c["ok"]]
    assert not failed, failed
    assert result["shapeKeys"] == len(SHAPES), result["shapeKeys"]
    assert {c["name"] for c in result["checks"]} >= {"face.shapes", "extra_joints.deform"}, result["checks"]

    rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    body = next(o for o in bpy.data.objects if o.type == "MESH" and o.data.shape_keys)

    # the face shapes and their drivers
    face = rig.data.bones[module.FACE_CONTROL]
    assert not face.use_deform and face.name in rig.data.collections["controls"].bones, "the face control must be a non-deforming control"
    blocks = body.data.shape_keys.key_blocks
    assert set(SHAPES) <= set(blocks.keys()), list(blocks.keys())
    drivers = {d.data_path: d.driver for d in body.data.shape_keys.animation_data.drivers}
    control = rig.pose.bones[module.FACE_CONTROL]
    for name in SHAPES:
        driver = drivers.get(f'key_blocks["{name}"].value')
        assert driver is not None, f"{name} has no driver"
        variable = driver.variables[0]
        assert variable.targets[0].id == rig and variable.targets[0].data_path == f'pose.bones["face"]["{name}"]', variable.targets[0].data_path
        assert control[name] == 0.0 and control.id_properties_ui(name).as_dict()["max"] == 1.0, name
        assert blocks[name].slider_min == 0.0 and blocks[name].slider_max == 1.0, name
    at_rest = evaluated_points(body)
    control["jawOpen"] = 1.0
    rig.update_tag()
    moved = evaluated_points(body) - at_rest
    assert abs(float(moved[:, 2].min()) + 0.01) < 1e-4, float(moved[:, 2].min())
    assert float(numpy.abs(moved[:, :2]).max()) < 1e-6, "jawOpen must move the head straight down"
    control["jawOpen"] = 0.0
    rig.update_tag()

    # the extra joints
    for joint in EXTRA:
        bone = rig.data.bones[joint["id"]]
        assert bone.use_deform and bone.parent is not None and bone.parent.name == joint["parent"], joint["id"]
        assert bone.name in rig.data.collections["extra"].bones, joint["id"]
        assert (bone.head_local - blender(joint["head"])).length < 1e-5 and (bone.tail_local - blender(joint["tail"])).length < 1e-5, joint["id"]
        pose = rig.pose.bones[joint["id"]]
        for key in ("stiffness", "damping", "gravity"):
            if joint.get("spring"):
                assert math.isclose(bone[f"spring_{key}"], SPRING[key]) and math.isclose(pose[f"spring_{key}"], SPRING[key]), (joint["id"], key)
            else:
                assert f"spring_{key}" not in bone.keys() and f"spring_{key}" not in pose.keys(), (joint["id"], key)
    assert any("no vertex group" in w for w in result["warnings"]), result["warnings"]

    # the extra joints and face shapes export with the GLB and the FBX
    target = workspace / "uploads" / EXPORT
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy(workspace / "jobs" / "verify-rig-engine" / "human.blend", target / "human.blend")
    exported = export_body(JobContext(workspace, _FakeJob("verify-rig-engine-export"), _FakeStore()),
                           {"spec": {"blend": "human.blend", "formats": ["glb", "fbx"], "turntable": None}, "uploads": EXPORT})
    folder = workspace / "jobs" / "verify-rig-engine-export"
    assert {"human.glb", "human.fbx"} <= set(exported["files"]), exported["files"]
    gltf = read_glb_json(folder / "human.glb")
    nodes = gltf["nodes"]
    joints = {nodes[i]["name"]: nodes[i] for skin in gltf.get("skins", []) for i in skin["joints"]}
    assert {"breast_L", "breast_L_tip"} <= set(joints), sorted(joints)
    assert module.FACE_CONTROL not in joints, "the face control must stay out of the skin"
    extras = joints["breast_L"].get("extras") or {}
    assert all(math.isclose(extras.get(f"spring_{k}", -1.0), v) for k, v in SPRING.items()), extras
    targets = [n for mesh in gltf["meshes"] for n in (mesh.get("extras") or {}).get("targetNames", [])]
    assert set(SHAPES) <= set(targets), targets
    assert b"spring_stiffness" in (folder / "human.fbx").read_bytes(), "the FBX carries no spring settings"
    return {"status": "passed", "shapeKeys": result["shapeKeys"], "bones": result["bones"], "warnings": result["warnings"]}


if __name__ == "__main__":
    arguments = sys.argv[sys.argv.index("--") + 1:]
    try:
        print(json.dumps(verify_body_rig_engine(arguments[0]), indent=2))
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
