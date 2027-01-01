"""The finish stage's Blender tools (3d-implementation.md §S18); driven by Verify-FinishStage.ps1.

A 1.8 m skinned cylinder in the canonical frame (three bones, two shape keys, one 'body' material, UVs) exported as the body,
two clips on the same rig (`walk`: the spine bends; `wave`: the head turns and 'smile' rises), a base-colour texture and one
LOD, uploaded and run through the server's JobContext:

- a bad spec is refused;
- the export reads back with 3 bones, 2 morph targets and 2 animations named walk and wave, and says so;
- the colliders are in a node's extras, the texture is applied and the .blend is written;
- the turntable renders the matched shot and its frames at their sizes, the character covering part of the frame.
"""

import json
import math
from pathlib import Path
import struct
import sys
import threading
import zlib

import bpy

SERVICE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SERVICE_ROOT))

from server.context import JobContext  # noqa: E402


UPLOADS = "finish"
SIZE = 64


class _FakeJob:
    def __init__(self, job_id):
        self.id = job_id
        self.cancel_event = threading.Event()


class _FakeStore:
    def progress(self, job_id, fraction, message):
        print(f"[{fraction:.2f}] {message}", flush=True)


# ---- the fixture ----------------------------------------------------------------------------------------------------------------

def _export(path, animations=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(path), export_format="GLB", use_selection=False, export_skins=True, export_morph=True,
        export_animations=animations, export_animation_mode="ACTIVE_ACTIONS", export_yup=True,
    )


def _png(path, width, height, rgb):
    raw = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))

    def chunk(tag, body):
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def build_fixture(folder):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    # canonical y in [0, 1.8] is Blender z in [0, 1.8]
    bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.2, depth=1.8, location=(0, 0, 0.9))
    body = bpy.context.active_object
    body.name = "Body"
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.subdivide(number_cuts=8)
    bpy.ops.object.mode_set(mode="OBJECT")
    material = bpy.data.materials.new("body")
    material.use_nodes = True
    body.data.materials.append(material)

    groups = {name: body.vertex_groups.new(name=name) for name in ("hips", "spine", "head")}
    for vertex in body.data.vertices:
        z = (body.matrix_world @ vertex.co).z
        groups["hips" if z < 0.6 else "spine" if z < 1.2 else "head"].add([vertex.index], 1.0, "REPLACE")
    body.shape_key_add(name="Basis")
    for name, push in (("smile", 0.05), ("blink", -0.03)):
        key = body.shape_key_add(name=name)
        for index, vertex in enumerate(body.data.vertices):
            if vertex.co.z > 0.6:
                key.data[index].co.x += push

    armature = bpy.data.armatures.new("Rig")
    rig = bpy.data.objects.new("Rig", armature)
    bpy.context.scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    parent = None
    for name, low, high in (("hips", 0.0, 0.6), ("spine", 0.6, 1.2), ("head", 1.2, 1.8)):
        bone = armature.edit_bones.new(name)
        bone.head, bone.tail = (0, 0, low), (0, 0, high)
        if parent is not None:
            bone.parent = parent
            bone.use_connect = True
        parent = bone
    bpy.ops.object.mode_set(mode="OBJECT")
    body.parent = rig
    body.modifiers.new("Armature", "ARMATURE").object = rig
    _export(folder / "body.glb")

    rig.animation_data_create()
    keys = body.data.shape_keys
    for clip, bone_name in (("walk", "spine"), ("wave", "head")):
        rig.animation_data.action = bpy.data.actions.new(clip)
        bone = rig.pose.bones[bone_name]
        bone.rotation_mode = "QUATERNION"
        bone.rotation_quaternion = (1, 0, 0, 0)
        bone.keyframe_insert("rotation_quaternion", frame=1)
        bone.rotation_quaternion = (math.cos(0.3), math.sin(0.3), 0, 0)
        bone.keyframe_insert("rotation_quaternion", frame=12)
        if clip == "wave":
            keys.animation_data_create()
            keys.animation_data.action = bpy.data.actions.new("wave-smile")
            smile = keys.key_blocks["smile"]
            smile.value = 0.0
            smile.keyframe_insert("value", frame=1)
            smile.value = 1.0
            smile.keyframe_insert("value", frame=12)
        _export(folder / f"clip-{clip}.glb", animations=True)
        bone.rotation_quaternion = (1, 0, 0, 0)
        rig.animation_data.action = None
        if keys.animation_data:
            keys.animation_data.action = None

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.2, depth=1.8, location=(0, 0, 0.9))
    _export(folder / "lod1.glb")
    _png(folder / "baseColor.body.png", 16, 16, (200, 60, 40))
    _png(folder / "sheet-front.png", 32, 32, (180, 120, 90))

    # surface.glb + uv.f32 + atlas.u8 for preview-tier sheet baking
    import numpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    from io_scene_gltf2.io.imp.gltf2_io_gltf import glTFImporter
    bpy.ops.import_scene.gltf(filepath=str(folder / "body.glb"))
    surf_meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    surf_mesh = surf_meshes[0].data
    surf_mesh.calc_loop_triangles()
    n_polys = len(surf_mesh.polygons)
    uv_arr = numpy.zeros((n_polys, 3, 2), dtype=numpy.float32)
    uv_arr[:, 0] = [0.1, 0.1]
    uv_arr[:, 1] = [0.9, 0.1]
    uv_arr[:, 2] = [0.1, 0.9]
    atlas_arr = numpy.zeros(n_polys, dtype=numpy.uint8)
    atlas_arr[n_polys // 2:] = 1
    (folder / "uv.f32").write_bytes(uv_arr.tobytes())
    (folder / "atlas.u8").write_bytes(atlas_arr.tobytes())
    (folder / "surface.glb").write_bytes((folder / "body.glb").read_bytes())
    (folder / "detail.glb").write_bytes((folder / "body.glb").read_bytes())


def _glb_json(path):
    data = path.read_bytes()
    size, = struct.unpack("<I", data[12:16])
    return json.loads(data[20:20 + size])


def _shot(shot_id, degrees):
    t = math.radians(degrees)
    return {
        "id": shot_id, "pass": "beauty", "width": SIZE, "height": SIZE, "eye": [4 * math.sin(t), 0.9, 4 * math.cos(t)],
        "target": [0, 0.9, 0], "up": [0, 1, 0], "lensMm": 50, "sensorMm": 36, "nearM": 0.5, "farM": 10,
    }


def _coverage(path):
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        assert tuple(image.size) == (SIZE, SIZE), tuple(image.size)
        alpha = list(image.pixels)[3::4]
    finally:
        bpy.data.images.remove(image)
    return sum(1 for a in alpha if a > 0.5) / len(alpha)


# ---- the test -------------------------------------------------------------------------------------------------------------------

def verify_finish_stage(workspace):
    workspace = Path(workspace).resolve()
    build_fixture(workspace / "uploads" / UPLOADS)
    from pipeline.finish_stage import export_character, render_turntable

    spec = {
        "body": "body.glb", "textures": [{"file": "baseColor.body.png", "map": "baseColor", "atlas": "body"}],
        "clips": [{"id": "walk", "file": "clip-walk.glb"}, {"id": "wave", "file": "clip-wave.glb"}],
        "lods": [{"level": 1, "file": "lod1.glb"}], "extras": {"colliders": {"capsules": [{"bone": "spine", "radius": 0.2}]}},
    }
    context = JobContext(workspace, _FakeJob("verify-export"), _FakeStore())
    for bad in ({**spec, "textures": [{"file": "baseColor.body.png", "map": "albedo", "atlas": "body"}]},
                {**spec, "clips": [{"id": "bad id", "file": "clip-walk.glb"}]},
                {**spec, "clips": [{"id": "walk", "file": "clip-walk.glb"}, {"id": "walk", "file": "clip-wave.glb"}]},
                {**spec, "lods": [{"level": 1, "file": "lod1.glb"}, {"level": 1, "file": "lod1.glb"}]},
                {**spec, "extras": {"bad key": 1}},
                {**spec, "body": "lod1.glb"}):
        try:
            export_character(context, {"spec": bad, "uploads": UPLOADS})
        except ValueError:
            pass
        else:
            raise AssertionError(f"a bad spec was exported: {bad}")

    result = export_character(context, {"spec": spec, "uploads": UPLOADS})
    json.dumps(result, allow_nan=False)
    trip = result["roundTrip"]
    assert trip["ok"], trip
    assert trip["found"] == {"bones": 3, "morphs": 2, "animations": 2}, trip
    assert result["animations"] == ["walk", "wave"], result["animations"]
    assert result["textures"] == {"applied": ["body"], "unmatched": []}, result["textures"]
    assert result["lods"] == 1
    job_dir = workspace / "jobs" / "verify-export"
    assert {Path(item["name"]).name for item in result["files"]} == {"character.glb", "character.blend"}
    assert (job_dir / "character.blend").stat().st_size > 0
    gltf = _glb_json(job_dir / "character.glb")
    colliders = [node["extras"]["aistudio_colliders"] for node in gltf["nodes"] if "aistudio_colliders" in node.get("extras", {})]
    assert colliders and json.loads(colliders[0]) == spec["extras"]["colliders"], colliders
    assert gltf.get("images"), "the texture was not exported"
    assert len(gltf["meshes"]) == 1, "a LOD leaked into the GLB"
    wave = next(a for a in gltf["animations"] if a["name"] == "wave")
    assert any(channel["target"]["path"] == "weights" for channel in wave["channels"]), "the wave clip lost its morph track"

    # preview-tier fallback: surface UVs + detail face restore + sheet texture baking
    preview_spec = {
        "body": "body.glb", "textures": [],
        "surface": "surface.glb", "uv": "uv.f32", "atlas": "atlas.u8", "detail": "detail.glb",
        "sheetViews": [{"view": "front", "file": "sheet-front.png", "shot": _shot("front", 0)}],
        "clips": [{"id": "walk", "file": "clip-walk.glb"}],
        "lods": [], "extras": {},
    }
    preview_ctx = JobContext(workspace, _FakeJob("verify-preview-export"), _FakeStore())
    preview_res = export_character(preview_ctx, {"spec": preview_spec, "uploads": UPLOADS})
    assert preview_res["roundTrip"]["ok"], preview_res["roundTrip"]
    assert preview_res["textures"]["applied"] == ["body", "head"], preview_res["textures"]
    preview_gltf = _glb_json(workspace / "jobs" / "verify-preview-export" / "character.glb")
    assert preview_gltf.get("images"), "the sheet-baked texture was not exported in preview mode"

    uploads = workspace / "uploads" / "turntable"
    uploads.mkdir(parents=True)
    (uploads / "character.glb").write_bytes((job_dir / "character.glb").read_bytes())
    context = JobContext(workspace, _FakeJob("verify-turntable"), _FakeStore())
    shots = [_shot("matched", 0)] + [_shot(f"turn-{k:02d}", k * 90) for k in range(4)]
    turntable = {"character": "character.glb", "heightM": 1.8, "shots": shots, "samples": 4}
    for bad in ({**turntable, "shots": [{**shots[0], "pass": "clay"}]}, {**turntable, "heightM": 1.0}):
        try:
            render_turntable(context, {"spec": bad, "uploads": "turntable"})
        except ValueError:
            pass
        else:
            raise AssertionError(f"a bad turntable was rendered: {bad}")
    rendered = render_turntable(context, {"spec": turntable, "uploads": "turntable"})
    json.dumps(rendered, allow_nan=False)
    assert [shot["id"] for shot in rendered["shots"]] == [shot["id"] for shot in shots]
    coverage = {}
    for shot in rendered["shots"]:
        coverage[shot["id"]] = _coverage(workspace / "jobs" / "verify-turntable" / shot["png"])
        assert 0.02 < coverage[shot["id"]] < 0.6, (shot["id"], coverage[shot["id"]])

    return {"status": "passed", "roundTrip": trip, "coverage": coverage}


if __name__ == "__main__":
    arguments = sys.argv[sys.argv.index("--") + 1:]
    try:
        print(json.dumps(verify_finish_stage(arguments[0]), indent=2))
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
