"""The body export test for body_export (anatomy design.md §11); driven by Verify-BodyExport.ps1.

A rigged cube is built here: an armature of two bones, vertex groups on both, a shape key driven by a custom property, a material
whose image `albedo_1001.png` sits beside the saved `human.blend` and is referenced relatively. `export_body` runs directly
through the server's JobContext with glb, fbx and usdc and a turntable of 8 frames at 64x64 and 2 samples:

- every file listed exists, is not empty and its size matches export.json;
- the GLB holds one skin and one morph target and embeds its image; the FBX and the USD carry their magic bytes;
- turntable.mp4 is an MP4 file and turntable.png a PNG;
- the blend's action `walk` is listed in the result's `animations` and in the GLB's animations;
- Alembic: `human.walk.abc` is an Ogawa file that carries `.velocities`, the result lists it with the clip's frames, and the
  Geometry Nodes velocity equals the evaluated position difference x frame rate on a moving frame pair (and is not zero);
- the SDF blend `human.sdf.blend` opens and its body carries the Mesh to SDF Grid / Store Named Grid modifier; the temporary
  modifiers and node groups are gone from the source blend after the export;
- ML Deformer: four poses of the lower bone and a four-frame cache (the body rising 10 mm a frame) become ml_deformer.fbx and
  ml_deformer.abc with `frames` 4; the FBX imports back with a four-frame action on its armature, the Alembic sets a four-frame range
  and plays the cache's positions; the temporary action and copy are gone; a cache of another frame count is refused;
- a missing map and a broken spec are refused.
"""

import json
from pathlib import Path
import struct
import sys
import threading

import bpy
import numpy

SERVICE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SERVICE_ROOT))

from server.context import JobContext  # noqa: E402


UPLOADS = "export"


class _FakeJob:
    def __init__(self, job_id):
        self.id = job_id
        self.cancel_event = threading.Event()


class _FakeStore:
    def progress(self, job_id, fraction, message):
        print(f"[{fraction:.2f}] {message}", flush=True)


def read_glb_json(path):
    data = Path(path).read_bytes()
    assert struct.unpack_from("<I", data, 0)[0] == 0x46546C67, "not a GLB"
    length = struct.unpack_from("<I", data, 12)[0]
    return json.loads(data[20:20 + length].decode("utf-8"))


def build_character(uploads):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    # the armature: two bones along +Z
    armature_data = bpy.data.armatures.new("Rig")
    armature = bpy.data.objects.new("Rig", armature_data)
    scene.collection.objects.link(armature)
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="EDIT")
    upper = armature_data.edit_bones.new("upper")
    upper.head, upper.tail = (0, 0, 1.0), (0, 0, 1.5)
    lower = armature_data.edit_bones.new("lower")
    lower.head, lower.tail, lower.parent = (0, 0, 1.0), (0, 0, 0.5), upper
    bpy.ops.object.mode_set(mode="OBJECT")
    armature["amount"] = 0.0

    # the skinned cube, 1 m wide and 1.5 m tall
    mesh = bpy.data.meshes.new("Body")
    mesh.from_pydata(
        [(x, y, z) for z in (0.0, 0.75, 1.5) for x in (-0.5, 0.5) for y in (-0.5, 0.5)],
        [], [(0, 1, 3, 2), (4, 5, 7, 6), (8, 9, 11, 10), (0, 1, 5, 4), (4, 5, 9, 8), (2, 3, 7, 6), (6, 7, 11, 10),
             (0, 2, 6, 4), (4, 6, 10, 8), (1, 3, 7, 5), (5, 7, 11, 9)],
    )
    mesh.update()
    body = bpy.data.objects.new("Body", mesh)
    scene.collection.objects.link(body)
    body.vertex_groups.new(name="upper")
    body.vertex_groups.new(name="lower")
    for vertex in mesh.vertices:
        (body.vertex_groups["upper"] if vertex.co.z >= 0.75 else body.vertex_groups["lower"]).add([vertex.index], 1.0, "REPLACE")
    modifier = body.modifiers.new("Armature", "ARMATURE")
    modifier.object = armature
    body.parent = armature

    # a shape key driven by the armature's property
    body.shape_key_add(name="Basis")
    smile = body.shape_key_add(name="Smile")
    smile.data[0].co.x += 0.1
    driver = smile.driver_add("value").driver
    driver.type = "AVERAGE"
    variable = driver.variables.new()
    variable.name = "amount"
    variable.targets[0].id = armature
    variable.targets[0].data_path = '["amount"]'

    # a material with a tiny image beside the blend, referenced relatively
    image = bpy.data.images.new("albedo_1001.png", 4, 4)
    image.filepath_raw = str(uploads / "albedo_1001.png")
    image.file_format = "PNG"
    image.save()
    material = bpy.data.materials.new("Skin")
    material.use_nodes = True
    texture = material.node_tree.nodes.new("ShaderNodeTexImage")
    texture.image = image
    shader = material.node_tree.nodes["Principled BSDF"]
    material.node_tree.links.new(texture.outputs["Color"], shader.inputs["Base Color"])
    mesh.materials.append(material)
    mesh.uv_layers.new(name="UVMap")

    # one action on the armature: the root bone slides forward over three frames
    action = bpy.data.actions.new("walk")
    action.use_fake_user = True
    slot = action.slots.new(id_type="OBJECT", name=armature.name)
    armature.animation_data_create()
    armature.animation_data.action, armature.animation_data.action_slot = action, slot
    for frame in (1, 3):
        armature.pose.bones["upper"].location.y = 0.1 * frame
        armature.pose.bones["upper"].keyframe_insert("location", frame=frame)
    armature.animation_data.action = None

    blend = uploads / "human.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), relative_remap=True)
    assert image.filepath_raw.startswith("//"), image.filepath_raw
    return blend


def verify_body_export(workspace):
    workspace = Path(workspace).resolve()
    uploads = workspace / "uploads" / UPLOADS
    uploads.mkdir(parents=True, exist_ok=True)
    blend = build_character(uploads)

    # the ML Deformer pair: the lower bone bends 10 degrees a frame, the cached body rises 10 mm a frame (Y-up, metres)
    rest = numpy.array([tuple(v.co) for v in bpy.data.objects["Body"].data.vertices], dtype=numpy.float64)
    frames = 4
    (uploads / "poses.json").write_text(json.dumps([{"lower": [10.0 * i, 0.0, 0.0]} for i in range(frames)]), encoding="utf-8")
    rest_yup = numpy.stack([rest[:, 0], rest[:, 2], -rest[:, 1]], axis=1)
    cache = numpy.stack([rest_yup + numpy.array([0.0, 0.01 * i, 0.0]) for i in range(frames)]).astype(numpy.float32)
    numpy.savez(uploads / "ml_deformer.npz", positions=cache)
    numpy.savez(uploads / "ml_short.npz", positions=cache[:3])

    from pipeline import body_export as module
    from pipeline.body_export import export_body

    # the velocity nodes against the evaluated frames: the body slides 0.1 m a frame, so 2.4 m/s at 24 fps
    scene, body = bpy.context.scene, bpy.data.objects["Body"]
    group = module._velocity_group()
    modifier = body.modifiers.new("Velocity", "NODES")
    modifier.node_group = group
    module.set_node_input(modifier, "Frame Rate", 24.0)
    with module._playing(bpy.data.actions["walk"]):
        scene.frame_start, scene.frame_end = 1, 3
        module._check_velocity(body, scene, 1, 24.0)
        velocity = module._positions(body)[1]
        assert velocity is not None and float(abs(velocity).max()) > 1.0, "the velocity is zero on a moving pair"
    body.modifiers.remove(modifier)
    bpy.data.node_groups.remove(group)

    spec = {
        "blend": "human.blend", "formats": ["glb", "fbx", "usdc", "abc", "blend"],
        "turntable": {"frames": 8, "width": 64, "height": 64, "samples": 2},
        "mlDeformer": {"poses": "poses.json", "cache": "ml_deformer.npz"},
    }
    for broken in (
        {**spec, "blend": "../human.blend"}, {**spec, "formats": ["obj"]}, {**spec, "formats": [], "turntable": None, "mlDeformer": None},
        {**spec, "turntable": {**spec["turntable"], "frames": 0}}, {**spec, "mlDeformer": {"poses": "poses.json", "cache": "../x.npz"}},
        {**spec, "mlDeformer": {"poses": "poses.json"}},
    ):
        try:
            export_body(JobContext(workspace, _FakeJob("verify-broken"), _FakeStore()), {"spec": broken, "uploads": UPLOADS})
        except ValueError:
            pass
        else:
            raise AssertionError("a broken spec must be refused")

    # a map that does not resolve fails before anything is written
    (uploads / "albedo_1001.png").rename(uploads / "moved.png")
    try:
        export_body(JobContext(workspace, _FakeJob("verify-missing"), _FakeStore()), {"spec": spec, "uploads": UPLOADS})
    except ValueError:
        pass
    else:
        raise AssertionError("a missing map must be refused")
    (uploads / "moved.png").rename(uploads / "albedo_1001.png")
    assert not (workspace / "jobs" / "verify-missing" / "human.glb").exists()

    # the anatomy's DOF tracks turn onto the rig's bones through the axis map rig_body keeps on the armature; slides are left out
    axes = {"lower": {"flexion": {"kind": "rotation", "axis": 0, "sign": -1.0, "share": 1.0},
                      "slide": {"kind": "location", "axis": 1, "sign": 1.0, "share": 1.0}}}
    mapped = {"aistudio_axes": json.dumps(axes)}
    turned = module._ml_tracks("poses.json", {"lower.flexion": [0.0, 10.0, 20.0], "lower.slide": [1.0, 2.0, 3.0]}, mapped)
    assert turned == [{"lower": (0.0, 0.0, 0.0)}, {"lower": (-10.0, 0.0, 0.0)}, {"lower": (-20.0, 0.0, 0.0)}], turned
    for bad, rig in (({"lower.twist": [0.0]}, mapped), ({"lower.flexion": [0.0, 1.0], "lower.slide": [0.0]}, mapped), ({"lower.flexion": [0.0]}, {})):
        try:
            module._ml_tracks("poses.json", bad, rig)
        except ValueError:
            pass
        else:
            raise AssertionError(f"tracks {bad} on a rig {'with' if rig else 'without'} its axis map must be refused")

    # poses and cache of different frame counts fail before anything is written
    short = {"blend": "human.blend", "formats": [], "turntable": None, "mlDeformer": {"poses": "poses.json", "cache": "ml_short.npz"}}
    try:
        export_body(JobContext(workspace, _FakeJob("verify-short"), _FakeStore()), {"spec": short, "uploads": UPLOADS})
    except ValueError as error:
        assert "frames" in str(error), error
    else:
        raise AssertionError("poses and a cache of different frame counts must be refused")
    assert not (workspace / "jobs" / "verify-short" / "ml_deformer.fbx").exists()

    result = export_body(JobContext(workspace, _FakeJob("verify-export"), _FakeStore()), {"spec": spec, "uploads": UPLOADS})
    json.dumps(result, allow_nan=False)
    folder = workspace / "jobs" / "verify-export"
    for name in ("human.glb", "human.fbx", "human.usdc", "human.walk.abc", "human.sdf.blend", "turntable.mp4", "turntable.png",
                 "ml_deformer.fbx", "ml_deformer.abc"):
        assert name in result["files"], (name, result["files"])
    for name in result["files"]:
        path = folder / name
        assert path.is_file() and path.stat().st_size > 0, f"{name} is missing or empty"
        assert result["sizes"][name] == path.stat().st_size, name
    exported = json.loads((folder / "export.json").read_text(encoding="utf-8"))
    assert exported["files"] == result["files"] and exported["sizes"] == result["sizes"]

    gltf = read_glb_json(folder / "human.glb")
    assert len(gltf.get("skins", [])) == 1, gltf.get("skins")
    primitives = [p for mesh in gltf["meshes"] for p in mesh["primitives"]]
    assert len(primitives) == 1 and len(primitives[0].get("targets", [])) == 1, "one morph target"
    assert [a.get("name") for a in gltf.get("animations", [])] == result["animations"] and len(result["animations"]) >= 1, result["animations"]
    assert all(name.startswith("walk") for name in result["animations"]), result["animations"]
    assert gltf.get("images") and "bufferView" in gltf["images"][0], "the image is embedded"

    assert (folder / "human.fbx").read_bytes()[:18] == b"Kaydara FBX Binary", "not a binary FBX"
    assert (folder / "human.usdc").read_bytes()[:8] == b"PXR-USDC", "not a USD crate"
    assert (folder / "turntable.mp4").read_bytes()[4:8] == b"ftyp", "turntable.mp4 is not an MP4"
    assert (folder / "turntable.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", "turntable.png is not a PNG"
    assert result["alembic"] == [{"file": "human.walk.abc", "clip": "walk", "start": 1, "end": 3}], result["alembic"]
    assert (folder / "human.walk.abc").read_bytes()[:5] == b"Ogawa", "not an Alembic Ogawa file"
    assert module.ABC_VELOCITIES in (folder / "human.walk.abc").read_bytes(), "the Alembic carries no .velocities"
    assert result["sdf"] == ["Body"], result["sdf"]
    assert result["mlDeformer"] == {"fbx": "ml_deformer.fbx", "abc": "ml_deformer.abc", "frames": frames}, result["mlDeformer"]
    assert (folder / "ml_deformer.fbx").read_bytes()[:18] == b"Kaydara FBX Binary", "ml_deformer.fbx is not a binary FBX"
    assert (folder / "ml_deformer.abc").read_bytes()[:5] == b"Ogawa", "ml_deformer.abc is not an Alembic Ogawa file"
    assert "ml_deformer" not in bpy.data.actions and "ml_deformer" not in bpy.data.objects, "the ML Deformer helpers stay in the blend"

    # the temporary modifiers and groups are gone from the source blend
    assert not [m for obj in bpy.data.objects for m in obj.modifiers if m.name in ("Velocity", "Tissue SDF")]
    assert not [g for g in bpy.data.node_groups if g.name.startswith("AIStudio")], [g.name for g in bpy.data.node_groups]
    bpy.ops.wm.open_mainfile(filepath=str(folder / "human.sdf.blend"))
    modifiers = [m for m in bpy.data.objects["Body"].modifiers if m.name == "Tissue SDF"]
    assert len(modifiers) == 1 and modifiers[0].node_group is not None, "the SDF blend's body has no SDF modifier"
    kinds = {node.bl_idname for node in modifiers[0].node_group.nodes}
    assert {"GeometryNodeMeshToSDFGrid", "GeometryNodeStoreNamedGrid"} <= kinds, kinds

    # the ML Deformer pair round-trips its frame count: the FBX's armature action and the Alembic's range, the cache's positions
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=str(folder / "ml_deformer.fbx"))
    rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    assert rig.animation_data and rig.animation_data.action, "ml_deformer.fbx imports with no armature animation"
    first, last = rig.animation_data.action.frame_range
    assert int(round(last - first)) + 1 == frames, (first, last)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.alembic_import(filepath=str(folder / "ml_deformer.abc"), set_frame_range=True)
    scene = bpy.context.scene
    assert scene.frame_end - scene.frame_start + 1 == frames, (scene.frame_start, scene.frame_end)
    played = next(o for o in bpy.data.objects if o.type == "MESH")
    scene.frame_set(scene.frame_start + 2)
    evaluated = played.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    points = numpy.array([tuple(evaluated.matrix_world @ v.co) for v in mesh.vertices], dtype=numpy.float64)
    evaluated.to_mesh_clear()
    expected = rest + numpy.array([0.0, 0.0, 0.02])
    assert points.shape == expected.shape and float(numpy.abs(points - expected).max()) < 1e-4, float(numpy.abs(points - expected).max())
    print("body export verified:", result["files"], flush=True)


if __name__ == "__main__":
    try:
        verify_body_export(sys.argv[sys.argv.index("--") + 1])
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
