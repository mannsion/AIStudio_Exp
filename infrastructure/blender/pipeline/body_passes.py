"""render_body_passes: a built human at given cameras as a conditioning package for video and image models (anatomy design.md §11).

The blend is the rig stage's `human.blend` (maps beside it, referenced relatively). It is opened as it is; the body is its largest
mesh and its armature is the one the mesh's armature modifier names. The pose is `spec.pose` (deform bone -> local XYZ Euler
degrees over the rest pose), or with `spec.clip` the action of that name played over the frames start..end by step. A blend with no
light gets the studio rig of `body_common`; one with lights is rendered as it is.

Per camera and frame, Cycles on the CPU writes `<camera id>[.<frame>].exr`, one multilayer OpenEXR (32-bit float, linear) with the
passes asked, and `<camera id>[.<frame>].png`, the beauty with the AgX view transform. The combined pass is always rendered, since
the PNG is made from it; `beauty` only adds it to the EXR's name list. Passes (Blender's names): Combined, Normal (world), Depth
(Z, metres), Ambient Occlusion, CryptoObject00.. and CryptoMaterial00.. (cryptomatte), Vector (motion: previous and next position in
pixels; the motion blur data are on and the blur is off), Diffuse Color (albedo); Blender 5 adds the denoiser's Noisy Image. `layers`
is read back from the first EXR's headers (a part per pass). Cryptomatte keys the objects of the blend: `spec.tissues` (a subset of skin,
muscle, bone) renders only those tissue objects (an object is a tissue by its `tissue` custom property, else by a word in its name;
the skin is also the armature's largest mesh), so bones and each muscle show through where the skin is left out; the result's
`cryptomatte` lists, for the objects in the shot, the manifest of the first EXR (object name -> id hash) and the objects of each
tissue. `spec.subdivision` (1-2) puts a simple subdivision modifier of that many levels on the body and turns its skin material's bump
into true displacement. The camera of each
shot is in the anatomy frame (mm, Y-up). Cameras are placed once, at the first frame's bounds, so a clip keeps its framing.
"""

import json
import math
import re
import struct
import time

import bpy

from .body_common import Body, bounds_of, place_camera, studio, use_true_displacement


UPLOAD_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
CAMERA_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
PASSES = ("beauty", "normal", "depth", "ao", "cryptomatte", "motion", "albedo")
MAX_EDGE = 4096
MAX_SAMPLES = 4096
MAX_SHOTS = 512
TISSUES = ("skin", "muscle", "bone")
TISSUE_WORDS = {"bone": ("bone", "skeleton", "skull", "femur", "tibia", "humerus", "rib", "vertebra"), "muscle": ("muscle",), "skin": ("skin",)}
EXR_MAGIC = 0x01312F76
EXR_MULTIPART = 0x1000  # the version field's multi-part bit


def _integer(value, least, most, label):
    if isinstance(value, bool) or not isinstance(value, int) or not least <= value <= most:
        raise ValueError(f"{label} must be an integer from {least} to {most}")
    return value


def _spec(arguments):
    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be an object")
    uploads, spec = arguments.get("uploads"), arguments.get("spec")
    if not isinstance(uploads, str) or not UPLOAD_NAME.match(uploads):
        raise ValueError("uploads must name an upload folder")
    if not isinstance(spec, dict):
        raise ValueError("spec must be an object")
    blend = spec.get("blend")
    if not isinstance(blend, str) or not UPLOAD_NAME.match(blend) or not blend.lower().endswith(".blend"):
        raise ValueError("spec.blend must name a .blend file in the upload folder")
    pose, clip = spec.get("pose"), spec.get("clip")
    if pose is not None:
        if not isinstance(pose, dict):
            raise ValueError("spec.pose must be an object of bone -> [x, y, z] degrees")
        for bone, angles in pose.items():
            if (not isinstance(angles, list) or len(angles) != 3
                    or any(isinstance(a, bool) or not isinstance(a, (int, float)) or not math.isfinite(a) for a in angles)):
                raise ValueError(f"spec.pose[{bone!r}] must be [x, y, z] degrees")
    if clip is not None:
        if not isinstance(clip, dict) or not isinstance(clip.get("action"), str) or not clip["action"]:
            raise ValueError("spec.clip must name an action")
        _integer(clip.get("start"), 0, 1_000_000, "spec.clip.start")
        _integer(clip.get("end"), 0, 1_000_000, "spec.clip.end")
        _integer(clip.get("step"), 1, 1_000_000, "spec.clip.step")
        if clip["end"] < clip["start"]:
            raise ValueError("spec.clip.end must not be before start")
    if pose is not None and clip is not None:
        raise ValueError("Ask for a pose or a clip, not both")
    cameras = spec.get("cameras")
    if not isinstance(cameras, list) or not cameras:
        raise ValueError("spec.cameras must list at least one camera")
    seen = set()
    for camera in cameras:
        if not isinstance(camera, dict) or not isinstance(camera.get("id"), str) or not CAMERA_ID.match(camera["id"]):
            raise ValueError("Every camera needs an id of letters, digits, - and _")
        if camera["id"] in seen:
            raise ValueError(f"Camera id {camera['id']!r} is used twice")
        seen.add(camera["id"])
        if isinstance(camera.get("azimuthDeg"), bool) or not isinstance(camera.get("azimuthDeg"), (int, float)):
            raise ValueError(f"Camera {camera['id']!r} needs azimuthDeg")
    width = _integer(spec.get("width"), 16, MAX_EDGE, "spec.width")
    height = _integer(spec.get("height"), 16, MAX_EDGE, "spec.height")
    samples = _integer(spec.get("samples"), 1, MAX_SAMPLES, "spec.samples")
    passes = spec.get("passes")
    if not isinstance(passes, list) or not passes or any(item not in PASSES for item in passes) or len(set(passes)) != len(passes):
        raise ValueError(f"spec.passes must be a list of distinct names from {', '.join(PASSES)}")
    if "motion" in passes and clip is None:
        raise ValueError("The motion pass needs a clip")
    tissues, subdivision = spec.get("tissues"), spec.get("subdivision", 0)
    if tissues is not None and (not isinstance(tissues, list) or not tissues or any(item not in TISSUES for item in tissues) or len(set(tissues)) != len(tissues)):
        raise ValueError(f"spec.tissues must be a list of distinct names from {', '.join(TISSUES)}")
    _integer(subdivision, 0, 2, "spec.subdivision")
    if tissues is not None and "cryptomatte" not in passes:
        raise ValueError("spec.tissues is read through the cryptomatte pass: ask for it")
    frames = [None] if clip is None else list(range(clip["start"], clip["end"] + 1, clip["step"]))
    if len(frames) * len(cameras) > MAX_SHOTS:
        raise ValueError(f"At most {MAX_SHOTS} shots in one job")
    return {
        "blend": blend, "pose": pose, "clip": clip, "cameras": cameras, "width": width, "height": height, "samples": samples,
        "passes": passes, "frames": frames, "uploads": uploads, "tissues": tissues, "subdivision": subdivision,
    }


def _body():
    """The largest mesh of the blend and the armature its modifier names, as a `Body` (the bounds are the evaluated ones now)."""
    meshes = [obj for obj in bpy.context.view_layer.objects if obj.type == "MESH" and obj.visible_get() and not obj.hide_render]
    if not meshes:
        raise ValueError("The blend holds no visible mesh")
    mesh = max(meshes, key=lambda obj: len(obj.data.vertices))
    armature = next((mod.object for mod in mesh.modifiers if mod.type == "ARMATURE" and mod.object is not None), None)
    if armature is None:
        armature = next((obj for obj in bpy.context.view_layer.objects if obj.type == "ARMATURE"), None)
    low, high = bounds_of(meshes)
    if not high[2] - low[2] > 0:
        raise ValueError("The body has no height")
    return Body(mesh, armature, {}, float(high[2] - low[2]), (low, high))


def _tissue_of(obj, body):
    """The tissue an object is: its `tissue` custom property, else a word in its name; the body mesh is the skin."""
    kind = obj.get("tissue")
    if kind in TISSUES:
        return kind
    low = obj.name.lower()
    for tissue, words in TISSUE_WORDS.items():
        if any(word in low for word in words):
            return tissue
    return "skin" if obj == body.mesh else None


def _show_tissues(body, wanted):
    """Renders only the tissue objects asked among the tissue objects (others of that kind are hidden); returns {tissue: [names]}."""
    shown = {tissue: [] for tissue in TISSUES}
    for obj in bpy.context.view_layer.objects:
        if obj.type != "MESH":
            continue
        tissue = _tissue_of(obj, body)
        if tissue is None:
            continue
        keep = tissue in wanted
        obj.hide_render, obj.hide_viewport = not keep, not keep
        obj.hide_set(not keep)
        if keep:
            shown[tissue].append(obj.name)
    return shown


def _subdivide(body, levels):
    """A simple subdivision modifier after the armature's, and true displacement on the skin materials."""
    modifier = body.mesh.modifiers.new("Skin subdivision", "SUBSURF")
    modifier.subdivision_type = "SIMPLE"
    modifier.levels = modifier.render_levels = levels
    return sum(1 for slot in body.mesh.material_slots if slot.material is not None and use_true_displacement(slot.material))


def _apply_pose(armature, pose):
    """Every pose bone back to rest, then the asked bones' local XYZ Euler rotations in degrees."""
    unknown = sorted(name for name in pose if name not in armature.pose.bones)
    if unknown:
        raise ValueError("The armature has no bone " + ", ".join(repr(name) for name in unknown[:8]))
    armature.data.pose_position = "POSE"
    for bone in armature.pose.bones:
        bone.location = (0.0, 0.0, 0.0)
        bone.rotation_mode = "XYZ"
        bone.rotation_euler = (0.0, 0.0, 0.0)
        bone.scale = (1.0, 1.0, 1.0)
    for name, angles in pose.items():
        armature.pose.bones[name].rotation_euler = [math.radians(a) for a in angles]


def _play(armature, action_name):
    """Binds the action (and its slot for the armature) so frames evaluate it."""
    action = bpy.data.actions.get(action_name)
    if action is None:
        raise ValueError(f"The blend has no action {action_name!r}")
    armature.data.pose_position = "POSE"
    animation = armature.animation_data or armature.animation_data_create()
    animation.action = action
    if animation.action_slot is None:
        slots = [slot for slot in action.slots if slot.target_id_type in ("OBJECT", "UNSPECIFIED")]
        if not slots:
            raise ValueError(f"The action {action_name!r} has no slot for an object")
        animation.action_slot = next((slot for slot in slots if slot.name_display == armature.name), slots[0])


def _passes(scene, passes):
    """The view layer's passes. Combined stays on for the PNG. Motion vectors need the blur off (Cycles) and are not blurred."""
    layer = bpy.context.view_layer
    layer.use_pass_combined = True
    layer.use_pass_normal = "normal" in passes
    layer.use_pass_z = "depth" in passes
    layer.use_pass_ambient_occlusion = "ao" in passes
    layer.use_pass_cryptomatte_object = layer.use_pass_cryptomatte_material = "cryptomatte" in passes
    layer.use_pass_vector = "motion" in passes
    layer.use_pass_diffuse_color = "albedo" in passes
    scene.render.use_motion_blur = False


def _exr_channels(path):
    """The channel names in an OpenEXR file's headers, in file order: every part's of a multi-part file (Blender 5 writes a
    multilayer file with a part per pass)."""
    with open(path, "rb") as stream:
        head = stream.read(1 << 20)
    if len(head) < 8 or struct.unpack_from("<I", head, 0)[0] != EXR_MAGIC:
        raise RuntimeError("The pass file is not an OpenEXR")
    multipart = bool(struct.unpack_from("<I", head, 4)[0] & EXR_MULTIPART)
    names, found, at = [], False, 8
    while at < len(head) and head[at] != 0:  # an empty header ends a multi-part file's list
        while at < len(head) and head[at] != 0:
            name_end = head.index(b"\0", at)
            kind_end = head.index(b"\0", name_end + 1)
            size = struct.unpack_from("<i", head, kind_end + 1)[0]
            data = kind_end + 5
            if head[at:name_end] == b"channels":
                cursor = data
                while head[cursor] != 0:
                    end_name = head.index(b"\0", cursor)
                    names.append(head[cursor:end_name].decode("utf-8"))
                    cursor = end_name + 1 + 16
                found = True
            at = data + size
        at += 1  # the header's closing null
        if not multipart:
            break
    if not found:
        raise RuntimeError("The pass file has no channel list")
    return names


def _cryptomatte_manifest(path):
    """The object manifest of an EXR's cryptomatte layer (`<view layer>.CryptoObject`): {object name: id hash}. Attributes are read
    from the headers (string type): `cryptomatte/<key>/name` names the layer and `.../manifest` is its JSON."""
    with open(path, "rb") as stream:
        head = stream.read(1 << 22)
    multipart = len(head) >= 8 and bool(struct.unpack_from("<I", head, 4)[0] & EXR_MULTIPART)
    strings, at = {}, 8
    while at < len(head) and head[at] != 0:
        while at < len(head) and head[at] != 0:
            name_end = head.index(b"\0", at)
            kind_end = head.index(b"\0", name_end + 1)
            size = struct.unpack_from("<i", head, kind_end + 1)[0]
            data = kind_end + 5
            name = head[at:name_end].decode("utf-8", "replace")
            if name.startswith("cryptomatte/") and head[name_end + 1:kind_end] == b"string":
                strings[name] = head[data:data + size].decode("utf-8", "replace")
            at = data + size
        at += 1
        if not multipart:
            break
    for name, value in strings.items():
        if name.endswith("/name") and value.endswith("CryptoObject"):
            manifest = strings.get(name[:-len("name")] + "manifest")
            if manifest is not None:
                return json.loads(manifest)
    raise RuntimeError("The pass file has no cryptomatte object manifest")


def _layer_names(channels, view_layer_name):
    """The pass names of a multilayer file's channels ('ViewLayer.Normal.X' -> 'Normal'), once each, in order."""
    found = []
    prefix = view_layer_name + "."
    for channel in channels:
        name = channel[len(prefix):] if channel.startswith(prefix) else channel
        name = name.rsplit(".", 1)[0] if "." in name else name
        if name not in found:
            found.append(name)
    return found


def _render_shot(context, scene, exr, png):
    """Renders once: the multilayer EXR through the render's own write, the PNG saved from the same result with the view transform."""
    settings = scene.render.image_settings
    settings.media_type = "MULTI_LAYER_IMAGE"
    settings.file_format = "OPEN_EXR_MULTILAYER"
    settings.color_depth = "32"
    settings.exr_codec = "ZIP"
    scene.render.use_file_extension = True
    scene.render.filepath = str(exr)
    bpy.ops.render.render(write_still=True)
    context.check_cancelled()
    settings.media_type = "IMAGE"
    settings.file_format = "PNG"
    settings.color_mode = "RGB"
    settings.color_depth = "8"
    bpy.data.images["Render Result"].save_render(str(png))


def render_body_passes(context, arguments):
    spec = _spec(arguments)
    started = time.perf_counter()
    path = context.resolve_input(f"uploads/{spec['uploads']}/{spec['blend']}", {".blend"})
    job_dir = f"jobs/{context.job_id}"
    folder = context.workspace / job_dir

    context.progress(0.02, "Opening human.blend")
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
    scene = bpy.context.scene
    scene.frame_set(scene.frame_start)
    armature = _body().armature
    if spec["clip"] is not None:
        if armature is None:
            raise ValueError("The blend has no armature to play a clip on")
        _play(armature, spec["clip"]["action"])
        scene.frame_set(spec["clip"]["start"])
    elif spec["pose"]:
        if armature is None:
            raise ValueError("The blend has no armature to pose")
        _apply_pose(armature, spec["pose"])
    bpy.context.view_layer.update()
    body = _body()
    tissues = None
    if spec["subdivision"]:
        if not _subdivide(body, spec["subdivision"]):
            raise ValueError("The body has no skin material to displace")
    if spec["tissues"] is not None:
        tissues = _show_tissues(body, spec["tissues"])
        if not any(tissues[tissue] for tissue in spec["tissues"]):
            raise ValueError("The blend holds no object of the tissues asked: " + ", ".join(spec["tissues"]))

    from .body_common import configure_cycles_device
    render = scene.render
    configure_cycles_device(scene)
    scene.cycles.samples = spec["samples"]
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.seed = 0
    render.resolution_x, render.resolution_y, render.resolution_percentage = spec["width"], spec["height"], 100
    render.film_transparent = False
    scene.view_settings.view_transform = "AgX"
    _passes(scene, spec["passes"])
    if not any(obj.type == "LIGHT" for obj in scene.objects):
        studio(scene, body.height_m)

    total = len(spec["cameras"]) * len(spec["frames"])
    shots, names, done = [], [], 0
    for camera in spec["cameras"]:
        record = place_camera(scene, camera, body)
        data = scene.camera.data
        for frame in spec["frames"]:
            context.check_cancelled()
            label = camera["id"] if frame is None else f"{camera['id']}.{frame}"
            context.progress(0.05 + 0.9 * done / total, f"Rendering {label}")
            if frame is not None:
                scene.frame_set(frame)
            with context.atomic_output(f"{job_dir}/{label}.exr", {".exr"}) as exr_temporary:
                with context.atomic_output(f"{job_dir}/{label}.png", {".png"}) as png_temporary:
                    _render_shot(context, scene, exr_temporary, png_temporary)
            shots.append({
                "id": camera["id"], "frame": frame, "exr": f"{label}.exr", "png": f"{label}.png",
                "camera": {
                    "position": record["position"], "target": record["target"], "fovDeg": record["fovDeg"],
                    "sensorMm": float(data.sensor_height), "lensMm": float(data.lens), "width": spec["width"], "height": spec["height"],
                },
            })
            names += [f"{label}.exr", f"{label}.png"]
            done += 1

    layers = _layer_names(_exr_channels(folder / shots[0]["exr"]), bpy.context.view_layer.name)
    result = {"shots": shots, "layers": layers, "files": [], "seconds": round(time.perf_counter() - started, 3)}
    if "cryptomatte" in spec["passes"]:
        manifest = _cryptomatte_manifest(folder / shots[0]["exr"])
        result["cryptomatte"] = {"objects": manifest, "tissues": tissues}
    with context.atomic_output(f"{job_dir}/passes.json", {".json"}) as temporary:
        temporary.write_text(json.dumps({**result, "files": []}, allow_nan=False), encoding="utf-8")
    names.append("passes.json")
    mimes = {".exr": "image/x-exr", ".png": "image/png", ".json": "application/json"}
    result["files"] = [
        {"name": f"{job_dir}/{name}", "mime": mimes[name[name.rindex("."):]], "size": (folder / name).stat().st_size} for name in names
    ]
    context.progress(1.0, "Passes rendered")
    return result
