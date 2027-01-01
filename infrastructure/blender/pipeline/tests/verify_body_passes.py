"""The render_body_passes test (infrastructure/anatomy/docs/design.md §11); driven by Verify-BodyPasses.ps1.

A rigged ellipsoid 1.7 m tall (three bones along Y-up's height, weights by height, an action of 4 frames that bends the middle bone)
is saved as `human.blend` in the upload folder. render_body_passes runs directly through the server's JobContext at 64 x 96 px and
2 samples: once posed (one camera; beauty, normal, depth and cryptomatte) and once over the clip (frames 1 to 3 by 2, with the motion
pass). Every EXR is a multilayer OpenEXR whose channels hold the passes asked, every shot has its PNG, its camera record in the
anatomy frame and the right frame suffix, and passes.json repeats the result. Broken specs are refused.

The body carries the real skin material of body_common (three-layer scattering radius, procedural micro relief): its node structure is
checked. A bone cube (tissue property) and a muscle cube (name) sit inside it: the cryptomatte manifest in the result names every
object with its own id, `tissues` hides the skin so the bone and the muscle show and are listed per tissue, and `subdivision` adds
the modifier and turns the skin's bump into true displacement.
"""

import json
import math
from pathlib import Path
import sys
import threading

import bmesh
import bpy

SERVICE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SERVICE_ROOT))

from server.context import JobContext  # noqa: E402
from pipeline.body_common import SKIN_LAYERS, skin_material, skin_scattering  # noqa: E402
from pipeline.body_passes import _exr_channels, render_body_passes  # noqa: E402


UPLOADS = "passes"
WIDTH, HEIGHT, SAMPLES = 64, 96, 2
HEIGHT_M = 1.7


class _FakeJob:
    def __init__(self, job_id):
        self.id = job_id
        self.cancel_event = threading.Event()


class _FakeStore:
    def progress(self, job_id, fraction, message):
        print(f"[{fraction:.2f}] {message}", flush=True)


def build_body(uploads):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    # a bone chain up the body: hips, spine, head
    data = bpy.data.armatures.new("Rig")
    armature = bpy.data.objects.new("Rig", data)
    scene.collection.objects.link(armature)
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="EDIT")
    parent = None
    for name, low, high in (("hips", 0.0, 0.6), ("spine", 0.6, 1.2), ("head", 1.2, 1.7)):
        bone = data.edit_bones.new(name)
        bone.head, bone.tail, bone.parent = (0, 0, low), (0, 0, high), parent
        parent = bone
    bpy.ops.object.mode_set(mode="OBJECT")

    mesh = bpy.data.meshes.new("Body")
    cage = bmesh.new()
    bmesh.ops.create_uvsphere(cage, u_segments=24, v_segments=16, radius=1.0)
    for vertex in cage.verts:
        vertex.co = (vertex.co.x * 0.22, vertex.co.y * 0.14, HEIGHT_M / 2 + vertex.co.z * HEIGHT_M / 2)
    cage.to_mesh(mesh)
    cage.free()
    material = skin_material({}, 1.0)
    mesh.materials.append(material)
    body = bpy.data.objects.new("Body", mesh)
    scene.collection.objects.link(body)
    # a femur (a tissue property) and a biceps (by name) inside the body, 10 cm cubes
    for name, tissue, z in (("Femur", "bone", 0.4), ("Muscle_biceps", None, 1.0)):
        inner = bpy.data.meshes.new(name)
        cube = bmesh.new()
        bmesh.ops.create_cube(cube, size=0.1)
        cube.to_mesh(inner)
        cube.free()
        piece = bpy.data.objects.new(name, inner)
        piece.location = (0.0, 0.0, z)
        if tissue:
            piece["tissue"] = tissue
        scene.collection.objects.link(piece)
    groups = {name: body.vertex_groups.new(name=name) for name in ("hips", "spine", "head")}
    for vertex in mesh.vertices:
        groups["hips" if vertex.co.z < 0.6 else "spine" if vertex.co.z < 1.2 else "head"].add([vertex.index], 1.0, "REPLACE")
    modifier = body.modifiers.new("Armature", "ARMATURE")
    modifier.object = armature
    body.parent = armature

    # an action of 4 frames: the spine bends forward more each frame
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="POSE")
    spine = armature.pose.bones["spine"]
    spine.rotation_mode = "XYZ"
    for frame in range(1, 5):
        spine.rotation_euler = (math.radians(15.0 * frame), 0.0, 0.0)
        spine.keyframe_insert("rotation_euler", frame=frame)
    bpy.ops.object.mode_set(mode="OBJECT")
    armature.animation_data.action.name = "Bend"
    spine.rotation_euler = (0.0, 0.0, 0.0)
    scene.frame_start, scene.frame_end = 1, 4

    blend = uploads / "human.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), relative_remap=True)
    return blend


def check_skin_material():
    radius, scale = skin_scattering()
    assert radius[0] == 1.0 and radius[0] > radius[1] > radius[2] > 0.0, radius
    assert 0.002 < scale < 0.005, scale
    assert set(SKIN_LAYERS) == {"epidermis", "dermis", "hypodermis"}
    material = bpy.data.materials["Skin"]
    tree = material.node_tree
    bsdf = tree.nodes["Principled BSDF"]
    assert bsdf.subsurface_method == "RANDOM_WALK_SKIN", bsdf.subsurface_method
    assert tuple(round(c, 6) for c in bsdf.inputs["Subsurface Radius"].default_value) == tuple(round(c, 6) for c in radius)
    assert abs(bsdf.inputs["Subsurface Scale"].default_value - scale) < 1e-9
    assert material.displacement_method == "BUMP"
    bump = tree.nodes["Skin Bump"]
    assert bump.inputs["Height"].links and bsdf.inputs["Normal"].links[0].from_node == bump
    kinds = {(node.bl_idname, getattr(node, "feature", None)) for node in tree.nodes}
    assert ("ShaderNodeTexVoronoi", "DISTANCE_TO_EDGE") in kinds and ("ShaderNodeTexNoise", None) in kinds, kinds
    assert not tree.nodes["Material Output"].inputs["Displacement"].links


def check_cryptomatte(result, names):
    manifest = result["cryptomatte"]["objects"]
    assert set(names) <= set(manifest), (names, list(manifest))
    assert len({manifest[name] for name in names}) == len(names), "objects share an id"


def run(workspace, job_id, spec):
    return render_body_passes(JobContext(workspace, _FakeJob(job_id), _FakeStore()), {"spec": spec, "uploads": UPLOADS})


def check_files(workspace, job_id, result):
    folder = workspace / "jobs" / job_id
    json.dumps(result, allow_nan=False)
    for record in result["files"]:
        path = workspace / record["name"]
        assert path.is_file() and path.stat().st_size == record["size"] > 0, record
    for shot in result["shots"]:
        exr, png = folder / shot["exr"], folder / shot["png"]
        assert exr.read_bytes()[:4] == bytes.fromhex("762f3101"), f"{exr.name} is not an OpenEXR"
        assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", f"{png.name} is not a PNG"
        camera = shot["camera"]
        assert (camera["width"], camera["height"]) == (WIDTH, HEIGHT), camera
        assert len(camera["position"]) == 3 and len(camera["target"]) == 3 and camera["fovDeg"] > 0 and camera["lensMm"] > 0, camera
        assert camera["sensorMm"] == 24.0, camera
    saved = json.loads((folder / "passes.json").read_text(encoding="utf-8"))
    assert saved["shots"] == result["shots"] and saved["layers"] == result["layers"], "passes.json differs from the result"
    return folder


def channels_of(folder, shot):
    """Per pass name, the channel suffixes the EXR holds ('ViewLayer.Normal.X' -> Normal: X)."""
    found = {}
    for channel in _exr_channels(folder / shot["exr"]):
        parts = channel.split(".")
        pass_name, suffix = parts[-2], parts[-1]
        found.setdefault(pass_name, []).append(suffix)
    return found


def verify_body_passes(workspace):
    workspace = Path(workspace).resolve()
    uploads = workspace / "uploads" / UPLOADS
    uploads.mkdir(parents=True, exist_ok=True)
    build_body(uploads)
    check_skin_material()

    base = {
        "blend": "human.blend", "cameras": [{"id": "front", "azimuthDeg": 0, "elevationDeg": 0}], "width": WIDTH, "height": HEIGHT,
        "samples": SAMPLES, "passes": ["beauty", "normal", "depth", "cryptomatte"],
    }
    for broken in (
        {**base, "blend": "../human.blend"}, {**base, "cameras": []}, {**base, "passes": ["bogus"]}, {**base, "passes": ["motion"]},
        {**base, "cameras": [base["cameras"][0], base["cameras"][0]]}, {**base, "width": 4},
        {**base, "clip": {"action": "Bend", "start": 3, "end": 1, "step": 1}}, {**base, "pose": {"head": [0, 0]}},
        {**base, "tissues": ["bogus"]}, {**base, "tissues": []}, {**base, "passes": ["beauty"], "tissues": ["bone"]}, {**base, "subdivision": 3},
    ):
        try:
            run(workspace, "verify-broken", broken)
        except ValueError:
            pass
        else:
            raise AssertionError(f"a broken spec must be refused: {broken}")
    try:
        run(workspace, "verify-bone", {**base, "pose": {"tail": [0, 0, 0]}})
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown bone must be refused")

    # posed: one camera, no frame suffix
    result = run(workspace, "verify-posed", {**base, "pose": {"spine": [30, 0, 0], "head": [0, 20, 0]}})
    folder = check_files(workspace, "verify-posed", result)
    assert [(s["id"], s["frame"], s["exr"], s["png"]) for s in result["shots"]] == [("front", None, "front.exr", "front.png")], result["shots"]
    for name in ("Combined", "Normal", "Depth"):
        assert name in result["layers"], (name, result["layers"])
    assert any(name.startswith("CryptoObject") for name in result["layers"]), result["layers"]
    assert any(name.startswith("CryptoMaterial") for name in result["layers"]), result["layers"]
    assert "Vector" not in result["layers"] and "Ambient Occlusion" not in result["layers"], result["layers"]
    found = channels_of(folder, result["shots"][0])
    assert sorted(found["Normal"]) == ["X", "Y", "Z"] and found["Depth"] == ["Z"], found
    # the camera looks at the body from its front: +Z of the anatomy frame, at body height
    position, target = result["shots"][0]["camera"]["position"], result["shots"][0]["camera"]["target"]
    assert position[2] > target[2] and abs(position[0] - target[0]) < 1.0, (position, target)
    # the box of the posed body: the spine bent 30° forward lowers its top to about 0.6 + 1.1·cos 30° m and moves it forward
    assert 740.0 < target[1] < 820.0 and target[2] > 0.0, target

    check_cryptomatte(result, ["Body", "Femur", "Muscle_biceps"])
    assert result["cryptomatte"]["tissues"] is None

    # the tissues: the skin hidden, the bone and the muscle shown, listed by tissue
    result = run(workspace, "verify-tissues", {**base, "pose": {}, "tissues": ["bone", "muscle"]})
    check_files(workspace, "verify-tissues", result)
    assert result["cryptomatte"]["tissues"] == {"skin": [], "muscle": ["Muscle_biceps"], "bone": ["Femur"]}, result["cryptomatte"]["tissues"]
    check_cryptomatte(result, ["Femur", "Muscle_biceps"])
    result = run(workspace, "verify-skin-only", {**base, "tissues": ["skin"]})
    assert result["cryptomatte"]["tissues"] == {"skin": ["Body"], "muscle": [], "bone": []}, result["cryptomatte"]["tissues"]

    # subdivision: the modifier and true displacement
    result = run(workspace, "verify-subdivided", {**base, "passes": ["beauty"], "subdivision": 1})
    check_files(workspace, "verify-subdivided", result)
    material = bpy.data.materials["Skin"]
    assert material.displacement_method == "DISPLACEMENT" and "Skin Bump" not in material.node_tree.nodes
    assert material.node_tree.nodes["Material Output"].inputs["Displacement"].links
    assert [m.name for m in bpy.data.objects["Body"].modifiers if m.type == "SUBSURF"] == ["Skin subdivision"]

    # the clip: frames 1 and 3, the motion pass, two cameras
    clip = {**base, "passes": ["beauty", "motion", "ao", "albedo"], "clip": {"action": "Bend", "start": 1, "end": 3, "step": 2},
            "cameras": [{"id": "front", "azimuthDeg": 0}, {"id": "side", "azimuthDeg": 90, "elevationDeg": 10, "fovDeg": 20}]}
    result = run(workspace, "verify-clip", clip)
    folder = check_files(workspace, "verify-clip", result)
    assert [(s["id"], s["frame"], s["exr"], s["png"]) for s in result["shots"]] == [
        ("front", 1, "front.1.exr", "front.1.png"), ("front", 3, "front.3.exr", "front.3.png"),
        ("side", 1, "side.1.exr", "side.1.png"), ("side", 3, "side.3.exr", "side.3.png"),
    ], result["shots"]
    for name in ("Combined", "Vector", "Ambient Occlusion", "Diffuse Color"):
        assert name in result["layers"], (name, result["layers"])
    assert "Normal" not in result["layers"] and "Depth" not in result["layers"], result["layers"]
    found = channels_of(folder, result["shots"][0])
    assert len(found["Vector"]) == 4, found
    side = result["shots"][2]["camera"]
    assert abs(side["fovDeg"] - 20.0) < 1e-6 and side["position"][0] > side["target"][0], side
    print("body passes verified:", result["layers"], flush=True)


if __name__ == "__main__":
    try:
        verify_body_passes(sys.argv[sys.argv.index("--") + 1])
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
