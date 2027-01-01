"""The clips of the motion stage (3d-implementation.md §11 S16).

`export_clips` imports the uploaded rigged character (a skinned GLB in the canonical frame, as the weights, face or tissue stage
wrote it) once per clip and keys that clip on it: every frame's local joint rotations (raw little-endian f32, frames x joints x 4,
[w, x, y, z]: each joint's rotation relative to the rest pose, expressed in the canonical frame's axes, as the app's
`domain/measure/pose.ts` reads a clip) and the root joint's translation from its rest position (frames x 3), plus, when given,
morph-weight tracks (frames x shapes f32) on the shape keys of those names. A canonical rotation L of a bone whose rest matrix in
armature space is B becomes the pose bone's quaternion B^-1 C L C^-1 B, C turning the canonical frame (+Y up) into armature space
through Blender's Z-up world; whatever bone orientation the importer chose, the posed joints land where the clip puts them. Each
clip is written as its own GLB with one glTF animation (the active armature and shape-key actions merged). The answer per clip:
its frame count, the armature's bone count, the clip's joints matched and missing, the shape keys not found and the probe: the
largest distance, in metres, between the posed bone heads at one frame and the joint positions the app computed for it.
"""

import json
import math
from pathlib import Path
import struct

import bpy
import numpy
from mathutils import Quaternion, Vector

from .rig_stage import BONE_ID, FILE_NAME, _file, _listed, _number, _read, _whole
from .shot_stage import _bake


MAX_CLIPS = 16
MAX_FRAMES = 4000
MAX_JOINTS = 512
MAX_SHAPES = 1024
CLIP_ID = BONE_ID
# canonical (x, y, z) is Blender (x, -z, y): a quarter turn about +X
CANONICAL = Quaternion((1.0, 0.0, 0.0), math.pi / 2)


# ---- validation -----------------------------------------------------------------------------------------------------------------

def _names(value, name, pattern, limit):
    if not isinstance(value, list) or not 1 <= len(value) <= limit or any(not isinstance(item, str) or not pattern.match(item) for item in value):
        raise ValueError(f"{name} must list 1 to {limit} names")
    if len(set(value)) != len(value):
        raise ValueError(f"{name} names something twice")
    return list(value)


def _clip(value, index):
    name = f"spec.clips[{index}]"
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    clip_id = value.get("id")
    if not isinstance(clip_id, str) or not CLIP_ID.match(clip_id):
        raise ValueError(f"{name}.id must be 1-64 letters, digits, '_', '.', ':' or '-'")
    joints = _names(value.get("joints"), f"{name}.joints", BONE_ID, MAX_JOINTS)
    root = value.get("root")
    if root not in joints:
        raise ValueError(f"{name}.root must be one of its joints")
    clean = {
        "id": clip_id, "fps": _whole(value.get("fps"), f"{name}.fps", 1, 240), "frames": _whole(value.get("frames"), f"{name}.frames", 1, MAX_FRAMES),
        "joints": joints, "root": root,
        "rotations": _file(value.get("rotations"), f"{name}.rotations", ".f32"), "translation": _file(value.get("translation"), f"{name}.translation", ".f32"),
        "morphs": None, "probe": None,
    }
    morphs = value.get("morphs")
    if morphs is not None:
        if not isinstance(morphs, dict):
            raise ValueError(f"{name}.morphs must be an object")
        shapes = morphs.get("shapes")
        if not isinstance(shapes, list) or not 1 <= len(shapes) <= MAX_SHAPES or any(not isinstance(s, str) or not 0 < len(s) <= 64 for s in shapes):
            raise ValueError(f"{name}.morphs.shapes must list 1 to {MAX_SHAPES} shape key names")
        clean["morphs"] = {"file": _file(morphs.get("file"), f"{name}.morphs.file", ".f32"), "shapes": list(shapes)}
    probe = value.get("probe")
    if probe is not None:
        if not isinstance(probe, dict) or not isinstance(probe.get("heads"), dict):
            raise ValueError(f"{name}.probe must hold a frame and the joints' heads")
        frame = _whole(probe.get("frame"), f"{name}.probe.frame", 0, clean["frames"] - 1)
        heads = {}
        for joint, head in probe["heads"].items():
            if joint not in joints or not isinstance(head, list) or len(head) != 3:
                raise ValueError(f"{name}.probe.heads must map the clip's joints to three numbers")
            heads[joint] = [_number(item, f"{name}.probe.heads.{joint}") for item in head]
        clean["probe"] = {"frame": frame, "heads": heads}
    return clean


def _spec(arguments):
    spec = arguments.get("spec")
    if not isinstance(spec, dict):
        raise ValueError("spec must be an object")
    uploads = arguments.get("uploads")
    if not isinstance(uploads, str) or not FILE_NAME.match(uploads):
        raise ValueError("uploads must name the job's upload folder")
    clips = spec.get("clips")
    if not isinstance(clips, list) or not 1 <= len(clips) <= MAX_CLIPS:
        raise ValueError(f"spec.clips must hold 1 to {MAX_CLIPS} clips")
    clean = [_clip(clip, index) for index, clip in enumerate(clips)]
    if len({clip["id"] for clip in clean}) != len(clean):
        raise ValueError("spec.clips names a clip twice")
    return uploads, _file(spec.get("character"), "spec.character", ".glb"), clean


# ---- the scene ------------------------------------------------------------------------------------------------------------------

def _load(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(path))
    for obj in list(bpy.context.scene.objects):
        if obj.type in {"CAMERA", "LIGHT"}:
            bpy.data.objects.remove(obj, do_unlink=True)
    rigs = [obj for obj in bpy.context.scene.objects if obj.type == "ARMATURE"]
    if len(rigs) != 1:
        raise ValueError(f"spec.character must hold one armature, not {len(rigs)}")
    return rigs[0], [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]


def _arrays(context, uploads, clip):
    frames, joints = clip["frames"], len(clip["joints"])
    rotations = _read(context, uploads, clip["rotations"], "<f4", ".f32")
    translation = _read(context, uploads, clip["translation"], "<f4", ".f32")
    if rotations.size != frames * joints * 4:
        raise ValueError(f"{clip['id']}'s rotations must hold {frames} frames x {joints} joints x 4")
    if translation.size != frames * 3:
        raise ValueError(f"{clip['id']}'s translation must hold {frames} frames x 3")
    if not (numpy.all(numpy.isfinite(rotations)) and numpy.all(numpy.isfinite(translation))):
        raise ValueError(f"{clip['id']} holds a non-finite number")
    morphs = None
    if clip["morphs"]:
        morphs = _read(context, uploads, clip["morphs"]["file"], "<f4", ".f32")
        if morphs.size != frames * len(clip["morphs"]["shapes"]) or not numpy.all(numpy.isfinite(morphs)):
            raise ValueError(f"{clip['id']}'s morph weights must hold {frames} frames x {len(clip['morphs']['shapes'])} finite weights")
        morphs = morphs.reshape(frames, -1)
    return rotations.reshape(frames, joints, 4).astype(numpy.float64), translation.reshape(frames, 3).astype(numpy.float64), morphs


def _key_bones(rig, clip, rotations, translation):
    """Each joint's pose quaternion on every frame (sign-continuous), the root's location; frames 1..n."""
    to_armature = rig.matrix_world.to_quaternion().inverted() @ CANONICAL
    world_to_armature = rig.matrix_world.inverted().to_3x3()
    rig.animation_data_create()
    for j, name in enumerate(clip["joints"]):
        pose = rig.pose.bones[name]
        pose.rotation_mode = "QUATERNION"
        k = pose.bone.matrix_local.to_quaternion().inverted() @ to_armature
        k_inverse = k.inverted()
        values = [[], [], [], []]
        previous = None
        for f in range(clip["frames"]):
            w, x, y, z = rotations[f, j]
            q = k @ Quaternion((w, x, y, z)).normalized() @ k_inverse
            if previous is not None and q.dot(previous) < 0:
                q.negate()
            previous = q
            for i in range(4):
                values[i].append(float(q[i]))
        path = f'pose.bones["{name}"].rotation_quaternion'
        for i in range(4):
            _bake(rig, path, i, values[i])
    root = rig.pose.bones[clip["root"]]
    rest = root.bone.matrix_local.to_3x3().inverted()
    values = [[], [], []]
    for f in range(clip["frames"]):
        moved = rest @ (world_to_armature @ (CANONICAL @ Vector(translation[f])))
        for i in range(3):
            values[i].append(float(moved[i]))
    for i in range(3):
        _bake(rig, f'pose.bones["{clip["root"]}"].location', i, values[i])
    rig.animation_data.action.name = clip["id"]


def _key_shapes(meshes, clip, morphs):
    """Each named shape key's value on every frame, on every mesh that has it; the names no mesh has."""
    found = set()
    for obj in meshes:
        keys = obj.data.shape_keys
        if keys is None:
            continue
        keyed = False
        for s, shape in enumerate(clip["morphs"]["shapes"]):
            block = keys.key_blocks.get(shape)
            if block is None:
                continue
            block.slider_min = min(block.slider_min, float(morphs[:, s].min()))
            block.slider_max = max(block.slider_max, float(morphs[:, s].max()))
            keys.animation_data_create()
            _bake(keys, f'key_blocks["{shape}"].value', 0, [float(v) for v in morphs[:, s]])
            found.add(shape)
            keyed = True
        if keyed:
            keys.animation_data.action.name = f"{clip['id']}.morphs"
    return [shape for shape in clip["morphs"]["shapes"] if shape not in found]


def _probe(rig, clip):
    """The largest distance (m) between a posed bone head and the app's joint position at the probe frame."""
    if not clip["probe"]:
        return 0.0
    bpy.context.scene.frame_set(clip["probe"]["frame"] + 1)
    bpy.context.view_layer.update()
    worst = 0.0
    for name, expected in clip["probe"]["heads"].items():
        head = rig.matrix_world @ rig.pose.bones[name].head
        canonical = (head.x, head.z, -head.y)
        worst = max(worst, math.dist(canonical, expected))
    return worst


def _animations(path):
    data = Path(path).read_bytes()
    length = struct.unpack_from("<I", data, 12)[0]
    return len(json.loads(data[20:20 + length].decode("utf-8")).get("animations", []))


def export_clips(context, arguments):
    uploads, character, clips = _spec(arguments)
    job_dir = f"jobs/{context.job_id}"
    source = context.resolve_input(f"uploads/{uploads}/{character}", {".glb"})
    answers, names = [], []
    for index, clip in enumerate(clips):
        context.progress(0.05 + 0.9 * index / len(clips), f"Keying {clip['id']}")
        rotations, translation, morphs = _arrays(context, uploads, clip)
        rig, meshes = _load(source)
        bones = len(rig.data.bones)
        missing = [name for name in clip["joints"] if name not in rig.data.bones]
        answer = {"id": clip["id"], "file": "", "frames": clip["frames"], "bones": bones, "matched": len(clip["joints"]) - len(missing), "missing": missing, "probeErrorM": 0.0, "missingShapes": []}
        answers.append(answer)
        if missing:
            continue
        scene = bpy.context.scene
        scene.render.fps = clip["fps"]
        scene.render.fps_base = 1.0
        scene.frame_start, scene.frame_end = 1, clip["frames"]
        _key_bones(rig, clip, rotations, translation)
        if morphs is not None:
            answer["missingShapes"] = _key_shapes(meshes, clip, morphs)
        context.check_cancelled()
        answer["probeErrorM"] = _probe(rig, clip)
        scene.frame_set(1)
        name = f"{clip['id']}.glb"
        with context.atomic_output(f"{job_dir}/{name}", {".glb"}) as temporary:
            bpy.ops.export_scene.gltf(
                filepath=str(temporary), export_format="GLB", use_selection=False, export_skins=True, export_morph=True, export_extras=True,
                export_animations=True, export_animation_mode="ACTIVE_ACTIONS", export_frame_range=True, export_force_sampling=True,
                export_apply=False, export_yup=True,
            )
        count = _animations(context.workspace / job_dir / name)
        if count != 1:
            raise RuntimeError(f"{clip['id']} was exported with {count} animations, not one")
        answer["file"] = f"{job_dir}/{name}"
        names.append(name)
        context.check_cancelled()
    context.progress(1.0, "Clips exported")
    return {"clips": answers, "files": _listed(context, job_dir, names, "model/gltf-binary")}
