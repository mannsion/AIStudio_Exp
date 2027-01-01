"""`rig_body`: the production rig of an anatomy build as `human.blend` (docs/design.md §6 step 9, §9 and §11).

Inputs, all files in the job's upload folder: `body` (body.glb: the skinned canonical mesh; its skin joints are nodes named by joint
id, so the glTF importer gives the armature with one bone per deform joint and the weights as vertex groups; the scene extras
`aistudioBody.limits` hold {joint: {dof: [lo, hi]}} in degrees), `skeleton` (skeleton.json, `aistudio.body-skeleton/1`: the joints'
frames and DOFs), and optionally `layers` (layers.glb: the eyes are taken from its volume nodes), `muscles` (muscles.json,
`aistudio.body-muscles/1`), `baked` (baked.glb: the flesh stage's morph targets) and UDIM `maps`.

Frames. The anatomy frame is Y-up in millimetres, Blender's Z-up in metres: (x, y, z) -> (x, -z, y). A DOF turns the child by
sign x theta about its own axis (X, Y, Z or a vector of the joint's frame; TX, TY, TZ slide it, mm). Each bone is turned to point
from its joint to the mean of its children's joints (the end bones of the IK chains to the joint they reach: the ulna to the
wrist, the tibia to the ankle) and rolled to its joint frame's Z, so the DOF axes land on the bone's local axes within a few
degrees; a DOF's axis is the bone-local axis it is most parallel to, and the Limit Rotation constraint and the IK limits use that
axis. Oblique axes (the ankle's, the elbow's carrying angle) are approximated this way and reported when more than ~30 degrees off.
Expressions in a DOF axis (`cos(ulna.carrying_angle)`) are evaluated in degrees with every named quantity taken as 0.

Controls. `ik_hand_<s>`, `ik_foot_<s>` and their poles `pole_elbow_<s>`, `pole_knee_<s>`, `gaze`, `jaw` are non-deforming bones of the
"controls" collection, children of the root bone (the jaw's of the head bone). Every strand of `muscles.json` is a bone of the
"muscles" collection from its origin point on the origin joint's bone with Stretch To (volume preserved) to a helper bone at the
insertion point on the insertion joint's bone; its routed length is the custom property `aistudio_rest_length_mm`.

Correctives. A baked morph target becomes a shape key (vertices matched by position). A target named `<joint>.<dof>@<degrees>`
(`humeroulnar_L.flexion@90`) is the corrective of that joint pose: its driver is 0 at rest and 1 at the baked angle, clamped.
The flesh stage's PCA targets (`bake_mean`, `bake_pc<n>`) name no pose: they stay undriven and are listed in the warnings.

Check pose: arms raised 45 degrees (glenohumeral abduction), elbows bent 30, hips flexed 20, knees bent 30. The end positions the
joint angles give are applied to the IK controls; every chain's end must reach its control within 1 cm, no joint may leave its
limits and no evaluated vertex may be NaN. `rig.png` shows the body in that pose, front, clay.

Rig layers, each a spec flag (on by default except the membrane). `itasc`: the IK constraints run on the iTaSC solver (simulation mode,
SDLS) as COPY_POSE chains; a joint's `type` (hinge, pivot, ball) sets its IK stiffness and locks the axes a hinge or pivot has no DOF
on. `splineIk`: spine and neck (the path from the root to the head bone, split at the shoulders) follow an order-4 NURBS curve through
their bone heads (Spline IK, volume-preserving XZ scale); the curves are the objects `spine_curve` and `neck_curve`. `ligaments`:
every record of skeleton.json's `ligaments` (from/to, each a point, a `{joint, point}` or a landmark reference) is a bone of the
"ligaments" collection from its first anchor to a helper at its second with a Limit Distance (inside) at the rest length plus slack.
Muscle bones are B-bones (8 to 16 segments by length, relative handles on the origin bone and the insertion helper) whose Stretch To
keeps their volume (X and Z scale 1/sqrt of the stretch); the armature's custom property `activation.<bone>` (0 to 1) drives a bulge
of 1 + 0.35 a on the X and Z of `bbone_scalein`/`bbone_scaleout` (on the armature, not the bone: a bone driving itself is a
dependency cycle). `fascia`: `fascia` is a copy of the body shrinkwrapped (target-normal project, on the surface) onto `fascia_proxy`, the body
pushed in `fasciaMm` along its normals. `cage`: `cage` is the body decimated to `cageRatio`, skinned by the armature, and `skin_sim`
(a copy of the body) follows it through Surface Deform; `membrane` adds a Cloth modifier with pressure volume to `skin_sim`. These
helper objects are in the collection "simulation", tagged `aistudio_aux`, hidden and not rendered. `dualQuaternion`: the Armature
modifiers preserve volume (dual quaternions).

Clips. `clips` lists motion files (`aistudio.body-clip/1`, from the anatomy worker's `plan_motion`: per-frame DOF tracks in degrees, the
root's translation (mm, from the rest mid-hip point) and yaw, the planted feet's ankle pins in anatomy mm). Each becomes an action named
by its motion (`walk`, then `walk.2`) with a fake user, keyed at `1 + i * scene fps / clip fps` with linear interpolation, written through
the action's channelbag. DOF tracks are keyed like the check pose; the root bone carries the body's translation and yaw about the rest
mid-hip. With IK the controls are keyed from the FK pose of each frame (IK muted): a planted foot's control sits at its pin, the others
at the FK ankle or wrist, each pole 0.3 m out from its FK knee or elbow. `footSlideMm`, the largest distance of a planted ankle from its
pin with IK on (FK only without it), is a check per clip (at most 5 mm). The armature is left at rest with no active action.

Face shapes. `faceShapes` (the face stage's face.npz: expression name -> (N, 3) deltas in metres on body.glb's N vertices in GLB order,
body.glb's frame, Y-up) become shape keys of those names on the body; each blend vertex takes the delta of the body.glb vertex at its
position. `face` is a non-deforming bone of the "controls" collection (a child of the head bone) carrying one custom property per
shape, of the same name, 0 to 1; each shape key's value is driven by its property, clamped, so an engine or an Audio2Face-style
solver sets the face by name. They count in the result's `shapeKeys`.

Extra joints. `extraJoints` (JSON `[{id, parent, head, tail, roll?, spring?: {stiffness, damping, gravity}}]`, the anatomy frame in mm,
roll in degrees) become deform bones of the "extra" collection, each parented to a bone of the rig or an earlier extra joint; the
body's vertex group of the same name, when there is one, is its weight. The spring settings are custom properties `spring_stiffness`,
`spring_damping` and `spring_gravity` on the bone (glTF node extras) and its pose bone (FBX custom properties) for engines' spring bones.
A joint already in body.glb keeps its bone and takes the spring settings.
"""

import ast
import bmesh
import json
import math
import re
import struct
import time

import bpy
import numpy
from bpy_extras import anim_utils
from mathutils import Euler, Matrix, Vector, kdtree

from .body_common import (
    clay_material, eye_materials, from_blender, import_body, import_layers, place_view, render_png, reset, skin_material, studio,
    to_blender, udim_maps,
)


FOLDER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
FILE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
MAP_FILE = re.compile(r"^[A-Za-z]+_\d{4}\.png$")
TILED = re.compile(r"^(?P<map>.+?)_(?:\d{4}|<UDIM>)\.png$")
EYE = re.compile(r"^eye(?:[_.-]?[LR])?(?:\.\d{3})?$", re.IGNORECASE)
CORRECTIVE = re.compile(r"^(?P<joint>[A-Za-z0-9_.:-]+)\.(?P<dof>[a-z_]+)@(?P<degrees>-?[0-9]+(?:\.[0-9]+)?)$")
MAX_STRANDS = 5000
MAX_LIGAMENTS = 1024
SEGMENTS = (8, 16)
SEGMENT_MM = 25.0
BULGE = 0.35
SPLINE_DRIFT_M = 0.015
LIGAMENTS = "ligaments"
SIMULATION = "simulation"
FASCIA_MM = 8.0
CAGE_RATIO = 0.1
SHEAR_RATIO = 0.34
MIN_BONE_M = 0.004
LEAF_M = 0.02
CONTROL_M = 0.04
POLE_M = 0.30
GAZE_M = 0.60
MATCH_M = 1e-5
REACH_M = 0.01
LIMIT_TOLERANCE_DEG = 0.5
OBLIQUE = 0.85  # a DOF axis less than this share along its bone-local axis is reported
FRACTION_UNMATCHED = 0.01
SIDES = ("L", "R")
CLIP_SCHEMA = "aistudio.body-clip/1"
CLIP_MOTIONS = ("walk", "run", "idle", "turn")
MAX_CLIPS = 16
MAX_CLIP_FRAMES = 4000
SLIDE_MM = 5.0
# The check pose: per chain the upper joint and the lower joint, each with its DOF and degrees; the joint the chain reaches; the
# side the middle joint points to (-1 front, +1 back in Blender's frame: the knee forward, the elbow back).
CHAINS = (
    {"name": "arm", "control": "ik_hand", "pole": "pole_elbow", "upper": "glenohumeral", "lower": "humeroulnar", "end": "wrist",
     "pose": (("glenohumeral", "abduction", 45.0), ("humeroulnar", "flexion", 30.0)), "bend": 1.0},
    {"name": "leg", "control": "ik_foot", "pole": "pole_knee", "upper": "hip", "lower": "knee", "end": "ankle",
     "pose": (("hip", "flexion", 20.0), ("knee", "flexion", 30.0)), "bend": -1.0},
)
HEAD_BONES = ("atlanto_occipital", "skull", "head")
JAW_BONE = "tmj"
GAZE = "gaze"
JAW_CONTROL = "jaw"
CONTROLS = "controls"
MUSCLES = "muscles"
FACE_CONTROL = "face"
EXTRA = "extra"
SHAPE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,59}$")
JOINT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,59}$")
MAX_FACE_SHAPES = 1024
MAX_EXTRA_JOINTS = 256
FACE_MATCH_M = 1e-4
FACE_OFFSET_M = 0.15
SPRING = ("stiffness", "damping", "gravity")
FUNCTIONS = {
    "sin": lambda x: math.sin(math.radians(x)), "cos": lambda x: math.cos(math.radians(x)), "tan": lambda x: math.tan(math.radians(x)),
    "sqrt": math.sqrt, "abs": abs,
}
AXIS_UNIT = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}
# The anatomy frame (Y-up) to Blender's (Z-up).
FRAME = Matrix(((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)))


# ---- the request -----------------------------------------------------------------------------------------------------------------

def _file(value, name, suffix, required=False):
    if value is None and not required:
        return None
    if not isinstance(value, str) or not FILE_NAME.match(value) or not value.lower().endswith(suffix):
        raise ValueError(f"{name} must be a {suffix} file name")
    return value


def _names(value):
    if value is None:
        return []
    if not isinstance(value, list) or len(value) > MAX_CLIPS:
        raise ValueError(f"spec.clips must list at most {MAX_CLIPS} .json file names")
    return [_file(item, "spec.clips", ".json", True) for item in value]


def _flag(spec, name):
    if not isinstance(spec.get(name), bool):
        raise ValueError(f"spec.{name} must be true or false")
    return spec[name]


def _option(spec, name, default):
    value = spec.get(name, default)
    if not isinstance(value, bool):
        raise ValueError(f"spec.{name} must be true or false")
    return value


def _amount(spec, name, default, lo, hi):
    value = spec.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not lo <= value <= hi:
        raise ValueError(f"spec.{name} must be a number from {lo} to {hi}")
    return float(value)


def _validate(arguments):
    spec, uploads = arguments.get("spec"), arguments.get("uploads")
    if not isinstance(spec, dict):
        raise ValueError("spec must be an object")
    if not isinstance(uploads, str) or not FOLDER.match(uploads):
        raise ValueError("uploads must name an upload folder")
    clean = {
        "body": _file(spec.get("body"), "spec.body", ".glb", True),
        "skeleton": _file(spec.get("skeleton"), "spec.skeleton", ".json", True),
        "layers": _file(spec.get("layers"), "spec.layers", ".glb"),
        "muscles": _file(spec.get("muscles"), "spec.muscles", ".json"),
        "baked": _file(spec.get("baked"), "spec.baked", ".glb"),
        "clips": _names(spec.get("clips")),
        "faceShapes": _file(spec.get("faceShapes"), "spec.faceShapes", ".npz"),
        "extraJoints": _file(spec.get("extraJoints"), "spec.extraJoints", ".json"),
        "limits": _flag(spec, "limits"), "ik": _flag(spec, "ik"), "muscleRig": _flag(spec, "muscleRig"), "correctives": _flag(spec, "correctives"),
        "itasc": _option(spec, "itasc", True), "splineIk": _option(spec, "splineIk", True), "ligaments": _option(spec, "ligaments", True),
        "fascia": _option(spec, "fascia", True), "cage": _option(spec, "cage", True), "membrane": _option(spec, "membrane", False),
        "dualQuaternion": _option(spec, "dualQuaternion", True),
        "fasciaMm": _amount(spec, "fasciaMm", FASCIA_MM, 0.0, 60.0), "cageRatio": _amount(spec, "cageRatio", CAGE_RATIO, 0.01, 1.0),
    }
    face = spec.get("face")
    if not isinstance(face, dict) or not isinstance(face.get("eyes"), bool) or not isinstance(face.get("jaw"), bool):
        raise ValueError("spec.face must be {eyes, jaw} flags")
    clean["face"] = {"eyes": face["eyes"], "jaw": face["jaw"]}
    maps = spec.get("maps")
    clean["maps"] = None
    if maps is not None:
        files = maps.get("files") if isinstance(maps, dict) else None
        if not isinstance(files, list) or not files or len(files) > 256 or any(not isinstance(f, str) or not MAP_FILE.match(f) for f in files):
            raise ValueError("spec.maps.files must list <map>_<tile>.png names")
        scale = maps.get("displacementScaleMm", 0.0)
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not 0 <= scale <= 100:
            raise ValueError("spec.maps.displacementScaleMm must be a number from 0 to 100")
        clean["maps"] = {"files": files, "displacementScaleMm": float(scale)}
    return clean, uploads


def _input(context, uploads, name, suffixes):
    return context.resolve_input(f"uploads/{uploads}/{name}", suffixes)


def _json(path, schema):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != schema:
        raise ValueError(f"{path.name} is not a {schema} file")
    return data


def _mode(obj, mode):
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    if obj.mode != mode:
        bpy.ops.object.mode_set(mode=mode)


def _evaluated(obj):
    bpy.context.view_layer.update()
    return obj.evaluated_get(bpy.context.evaluated_depsgraph_get())


# ---- frames and axes -------------------------------------------------------------------------------------------------------------

def _frames(skeleton):
    """Each joint's (or the root bone's) frame as a 3x3 in Blender's axes: the columns are the frame's X, Y, Z."""
    out = {}
    for group in ("bones", "joints"):
        for name, record in (skeleton.get(group) or {}).items():
            rows = record.get("frame") if isinstance(record, dict) else None
            if isinstance(rows, list) and len(rows) >= 3 and all(isinstance(r, list) and len(r) >= 3 for r in rows[:3]):
                out[name] = FRAME @ Matrix([[float(rows[r][c]) for c in range(3)] for r in range(3)])
    return out


def _expression(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _expression(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp):
        a, b = _expression(node.left), _expression(node.right)
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.Div):
            return a / b if b else 0.0
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS and len(node.args) == 1:
        return float(FUNCTIONS[node.func.id](_expression(node.args[0])))
    return 0.0  # a named quantity (ulna.carrying_angle): not known here


def _axis_vector(axis):
    """A DOF's axis in its joint frame, unit length, or None for a translation."""
    if isinstance(axis, str):
        if axis in AXIS_UNIT:
            return Vector(AXIS_UNIT[axis])
        if axis in ("TX", "TY", "TZ"):
            return Vector(AXIS_UNIT[axis[1]])
        return None
    parts = [_expression(ast.parse(str(p), mode="eval").body) if isinstance(p, str) else float(p) for p in axis]
    vector = Vector(parts[:3])
    return vector.normalized() if vector.length > 1e-9 else None


def _axis_map(arm, skeleton, frames):
    """{joint: {dof: {kind, axis, sign, share}}}: the bone-local axis (0 X, 1 Y, 2 Z) a DOF turns or slides along, and the sign that
    makes the Euler value (radians, or metres) equal sign x the DOF's value; `share` how parallel the DOF's axis is to it."""
    out = {}
    to_armature = arm.matrix_world.inverted().to_3x3()
    for name, record in (skeleton.get("joints") or {}).items():
        bone = arm.data.bones.get(name)
        if bone is None or not isinstance(record, dict):
            continue
        rest = bone.matrix_local.to_3x3()
        frame = frames.get(name)
        for dof in record.get("dofs") or []:
            vector = _axis_vector(dof.get("axis", "X"))
            if vector is None:
                continue
            world = (to_armature @ frame @ vector) if frame is not None else vector
            local = rest.inverted() @ world
            axis = max(range(3), key=lambda i: abs(local[i]))
            sign = float(dof.get("sign", 1)) * (1.0 if local[axis] >= 0 else -1.0)
            kind = "location" if isinstance(dof.get("axis"), str) and dof["axis"].startswith("T") else "rotation"
            out.setdefault(name, {})[dof["name"]] = {"kind": kind, "axis": axis, "sign": sign, "share": abs(local[axis]) / max(local.length, 1e-9)}
    return out


def _limit_table(extras):
    table = extras
    if isinstance(table, dict) and isinstance(table.get("aistudioBody"), dict):
        table = table["aistudioBody"]
    if isinstance(table, dict) and isinstance(table.get("limits"), dict):
        table = table["limits"]
    out = {}
    if isinstance(table, dict):
        for joint, dofs in table.items():
            if isinstance(dofs, dict):
                pairs = {d: (float(p[0]), float(p[1])) for d, p in dofs.items() if isinstance(p, (list, tuple)) and len(p) == 2}
                if pairs:
                    out[str(joint)] = pairs
    return out


# ---- the armature ----------------------------------------------------------------------------------------------------------------

def _orient(arm, frames, ends):
    """Point every bone from its joint to its children's mean (or to the joint `ends` names) and roll it to its joint frame."""
    _mode(arm, "EDIT")
    edit = arm.data.edit_bones
    heads = {b.name: b.head.copy() for b in edit}
    kids = {}
    for b in edit:
        if b.parent is not None:
            kids.setdefault(b.parent.name, []).append(b.name)
        b.use_connect = False
    for b in edit:
        head = heads[b.name]
        frame = frames.get(b.name)
        tail = None
        if ends.get(b.name) in heads:
            tail = heads[ends[b.name]].copy()
        elif kids.get(b.name):
            tail = sum((heads[k] for k in kids[b.name]), Vector()) / len(kids[b.name])
        if tail is None or (tail - head).length < MIN_BONE_M:
            direction = frame.col[1].copy() if frame is not None else (b.tail - b.head)
            if direction.length < 1e-9:
                direction = Vector((0.0, 0.0, 1.0))
            if b.parent is not None and direction.dot(head - heads[b.parent.name]) < 0:
                direction = -direction
            tail = head + direction.normalized() * LEAF_M
        b.tail = tail
        if frame is not None:
            reference = frame.col[2]
            if abs(reference.dot((tail - head).normalized())) > 0.9:
                reference = frame.col[0]
            b.align_roll(reference)
    bpy.ops.object.mode_set(mode="OBJECT")


def _install_limits(pb, ranges, entries, locks, warnings, joint):
    """Limit Rotation (local) and the IK limits of one bone; returns {axis: (lo, hi)} of the rotation limits and the count."""
    rotation, location = {}, {}
    for dof, (lo, hi) in ranges.items():
        entry = entries.get(dof)
        if entry is None:
            warnings.append(f"{joint}.{dof}: the skeleton gives no axis, no limit installed")
            continue
        if entry["share"] < OBLIQUE:
            warnings.append(f"{joint}.{dof}: the axis is {math.degrees(math.acos(min(1.0, entry['share']))):.0f} degrees off the bone's local axis")
        scale = math.radians(1.0) if entry["kind"] == "rotation" else 0.001
        a, b = sorted((entry["sign"] * lo * scale, entry["sign"] * hi * scale))
        target = rotation if entry["kind"] == "rotation" else location
        if entry["axis"] in target:
            warnings.append(f"{joint}.{dof}: shares a local axis with another DOF, not limited")
            continue
        target[entry["axis"]] = (min(a, 0.0), max(b, 0.0))
    if rotation or locks:
        constraint = pb.constraints.new("LIMIT_ROTATION")
        constraint.name = "Limits"
        constraint.owner_space = "LOCAL"
        for axis, (lo, hi) in {**{k: (0.0, 0.0) for k in locks}, **rotation}.items():
            letter = "xyz"[axis]
            setattr(constraint, f"use_limit_{letter}", True)
            setattr(constraint, f"min_{letter}", lo)
            setattr(constraint, f"max_{letter}", hi)
        for axis, (lo, hi) in rotation.items():
            letter = "xyz"[axis]
            setattr(pb, f"use_ik_limit_{letter}", True)
            setattr(pb, f"ik_min_{letter}", max(lo, -math.pi))
            setattr(pb, f"ik_max_{letter}", min(hi, math.pi))
        for axis in locks:
            setattr(pb, f"lock_ik_{'xyz'[axis]}", True)
    if location:
        constraint = pb.constraints.new("LIMIT_LOCATION")
        constraint.name = "Limits Location"
        constraint.owner_space = "LOCAL"
        for axis, (lo, hi) in location.items():
            letter = "xyz"[axis]
            for flag, name, value in (("min", f"min_{letter}", lo), ("max", f"max_{letter}", hi)):
                setattr(constraint, f"use_{flag}_{letter}", True)
                setattr(constraint, name, value)
    return rotation, len(rotation) + len(location)


def _limits(arm, table, axes, warnings):
    """Limit constraints on every bone the body's extras limit; {joint: {axis: (lo, hi)}} of the rotation limits and the count."""
    limited, installed = {}, 0
    for joint, ranges in table.items():
        pb = arm.pose.bones.get(joint)
        if pb is None:
            warnings.append(f"{joint}: limited by the body but not a bone")
            continue
        entries = axes.get(joint, {})
        declared = {e["axis"] for e in entries.values() if e["kind"] == "rotation"}
        locks = set(range(3)) - declared if declared else set()
        rotation, count = _install_limits(pb, ranges, entries, locks, warnings, joint)
        installed += count
        if rotation:
            limited[joint] = rotation
    return limited, installed


def _joint_types(arm, skeleton, axes):
    """IK stiffness by joint type: a hinge or pivot is stiff (0.99) on the rotation axes it has no DOF on, a ball free. Returns the count."""
    count = 0
    for name, record in (skeleton.get("joints") or {}).items():
        pb = arm.pose.bones.get(name)
        kind = str(record.get("type", "")).lower() if isinstance(record, dict) else ""
        if pb is None or not kind:
            continue
        declared = {e["axis"] for e in axes.get(name, {}).values() if e["kind"] == "rotation"}
        stiff = set(range(3)) - declared if ("hinge" in kind or "pivot" in kind) and declared else set()
        for axis in range(3):
            setattr(pb, f"ik_stiffness_{'xyz'[axis]}", 0.99 if axis in stiff else 0.0)
        count += 1
    return count


def _new_bones(arm, requests):
    """One edit session: bones from requests {name, head, tail, parent, collection, like?}, all non-deforming, then their collections."""
    _mode(arm, "EDIT")
    edit = arm.data.edit_bones
    for request in requests:
        bone = edit.new(request["name"])
        if request.get("like"):
            source = edit[request["like"]]
            bone.head, bone.tail, bone.roll = source.head.copy(), source.tail.copy(), source.roll
        else:
            bone.head, bone.tail = request["head"], request["tail"]
        bone.use_deform = False
        bone.use_connect = False
        if request.get("parent") in edit:
            bone.parent = edit[request["parent"]]
    for request in requests:
        smooth = request.get("bbone")
        if smooth:
            bone = edit[request["name"]]
            bone.bbone_segments = smooth["segments"]
            bone.bbone_handle_type_start = bone.bbone_handle_type_end = "RELATIVE"
            bone.bbone_custom_handle_start, bone.bbone_custom_handle_end = edit[smooth["start"]], edit[smooth["end"]]
    bpy.ops.object.mode_set(mode="OBJECT")
    collections = {}
    for request in requests:
        name = request["collection"]
        if name not in collections:
            collections[name] = arm.data.collections.get(name) or arm.data.collections.new(name)
        collections[name].assign(arm.data.bones[request["name"]])


def _chains(arm, warnings):
    """The arm and leg chains the deform skeleton has: both joints present, per side."""
    found = []
    for side in SIDES:
        for chain in CHAINS:
            names = {role: f"{chain[role]}_{side}" for role in ("upper", "lower", "end")}
            if names["upper"] not in arm.data.bones or names["lower"] not in arm.data.bones:
                warnings.append(f"{chain['name']}_{side}: no {names['upper']} / {names['lower']} bones, no chain")
                continue
            found.append({**chain, **{f"{role}_bone": n for role, n in names.items()}, "id": f"{chain['name']}_{side}", "side": side,
                          "control_bone": f"{chain['control']}_{side}", "pole_bone": f"{chain['pole']}_{side}"})
    return found


def _ik(arm, chains, axes, root, requests, warnings):
    """Queue the control bones of the chains (a head position each) in `requests`."""
    for chain in chains:
        lower = arm.data.bones[chain["lower_bone"]]
        end = lower.tail_local.copy()
        pole = lower.head_local + Vector((0.0, POLE_M * chain["bend"], 0.0))
        requests.append({"name": chain["control_bone"], "head": end, "tail": end + Vector((0.0, 0.0, CONTROL_M)), "parent": root, "collection": CONTROLS})
        requests.append({"name": chain["pole_bone"], "head": pole, "tail": pole + Vector((0.0, 0.0, CONTROL_M)), "parent": root, "collection": CONTROLS})


def _solve_chain(arm, chain):
    """The IK constraint of a chain; its pole angle is the one that leaves the rest pose where it was."""
    pb = arm.pose.bones[chain["lower_bone"]]
    constraint = pb.constraints.new("IK")
    constraint.name = "IK"
    constraint.ik_type = "COPY_POSE"
    constraint.target, constraint.subtarget = arm, chain["control_bone"]
    constraint.pole_target, constraint.pole_subtarget = arm, chain["pole_bone"]
    constraint.chain_count = 2
    constraint.use_tail = True
    constraint.use_stretch = False
    for name in (chain["upper_bone"], chain["lower_bone"]):
        arm.pose.bones[name].ik_stretch = 0.0
    rest = arm.data.bones[chain["lower_bone"]].head_local
    best = None
    for angle in (0.0, 0.5 * math.pi, math.pi, -0.5 * math.pi):
        constraint.pole_angle = angle
        evaluated = _evaluated(arm).pose.bones[chain["lower_bone"]].head
        drift = (evaluated - rest).length
        if best is None or drift < best[0] - 1e-9:
            best = (drift, angle)
    constraint.pole_angle = best[1]
    chain["constraint"] = constraint
    return constraint


# ---- ligaments and spine ---------------------------------------------------------------------------------------------------------

def _anchor(skeleton, arm, end):
    """(bone, point in mm) of a ligament end: a `{joint|bone, point}`, or a landmark reference `bone.name` of skeleton.json; or None."""
    bone, point = None, None
    if isinstance(end, dict):
        bone, point = end.get("joint") or end.get("bone"), end.get("point")
    elif isinstance(end, str):
        point = (skeleton.get("landmarks") or {}).get(end)
        prefix = end.split(".")[0]
        record = (skeleton.get("bones") or {}).get(prefix)
        bone = (record.get("joint") if isinstance(record, dict) else None) or prefix
    if bone not in arm.data.bones or not isinstance(point, (list, tuple)) or len(point) < 3:
        return None
    return bone, Vector(to_blender([float(v) for v in point[:3]]))


def _ligaments(arm, skeleton, warnings):
    """Bone requests per ligament record: the bone from its first anchor to a helper at the second, in the "ligaments" collection."""
    records = skeleton.get("ligaments") or []
    if isinstance(records, dict):
        records = [{"id": k, **v} for k, v in records.items() if isinstance(v, dict)]
    requests, items, skipped = [], [], 0
    taken = set(b.name for b in arm.data.bones)
    to_armature = arm.matrix_world.inverted()
    for index, record in enumerate(records[:MAX_LIGAMENTS]):
        if not isinstance(record, dict):
            skipped += 1
            continue
        a = _anchor(skeleton, arm, record.get("from", record.get("origin", record.get("a"))))
        b = _anchor(skeleton, arm, record.get("to", record.get("insertion", record.get("b"))))
        if a is None or b is None or (a[1] - b[1]).length < 0.001:
            skipped += 1
            continue
        base = "lig." + str(record.get("id", index))[:44]
        name, n = base, 1
        while name in taken or f"{name}.end" in taken:
            n += 1
            name = f"{base}~{n}"
        taken.update((name, f"{name}.end"))
        head, tail = to_armature @ a[1], to_armature @ b[1]
        requests.append({"name": name, "head": head, "tail": tail, "parent": a[0], "collection": LIGAMENTS})
        requests.append({"name": f"{name}.end", "head": tail, "tail": tail + Vector((0.0, 0.0, 0.01)), "parent": b[0], "collection": LIGAMENTS})
        slack = float(record.get("slackMm", record.get("slack", 0.0)) or 0.0) / 1000.0
        items.append({"name": name, "end": f"{name}.end", "distance": (tail - head).length * 1.0005 + max(slack, 0.0)})
    if skipped or len(records) > MAX_LIGAMENTS:
        warnings.append(f"{skipped + max(0, len(records) - MAX_LIGAMENTS)} ligament records have no usable anchors and are skipped")
    return requests, items


def _tether(arm, items):
    for item in items:
        pb = arm.pose.bones[item["name"]]
        constraint = pb.constraints.new("LIMIT_DISTANCE")
        constraint.name = "Ligament"
        constraint.target, constraint.subtarget = arm, item["end"]
        constraint.limit_mode = "LIMITDIST_INSIDE"
        constraint.distance = item["distance"]
        pb["aistudio_ligament"] = item["name"]


def _resample(points, count):
    """`count` points evenly along the polyline `points` by length."""
    lengths = [0.0]
    for a, b in zip(points, points[1:]):
        lengths.append(lengths[-1] + (b - a).length)
    out = []
    for i in range(count):
        at = lengths[-1] * i / (count - 1)
        k = max(j for j in range(len(points) - 1) if lengths[j] <= at + 1e-12)
        span = lengths[k + 1] - lengths[k]
        out.append(points[k].lerp(points[k + 1], (at - lengths[k]) / span if span > 0 else 0.0))
    return out


def _spine_groups(arm):
    """{spine, neck}: the bone names from the root to the head bone, root excluded, split where the shoulders are (neck above)."""
    head = next((n for n in HEAD_BONES if n in arm.data.bones), None)
    if head is None:
        return {}
    path, bone = [], arm.data.bones[head]
    while bone is not None and bone.parent is not None:
        path.append(bone)
        bone = bone.parent
    path.reverse()
    shoulders = [arm.data.bones[f"glenohumeral_{s}"].head_local.z for s in SIDES if f"glenohumeral_{s}" in arm.data.bones]
    level = sum(shoulders) / len(shoulders) if shoulders else None
    neck = [b.name for b in path if level is not None and b.head_local.z >= level - 1e-4]
    spine = [b.name for b in path if b.name not in neck]
    return {k: v for k, v in (("spine", spine), ("neck", neck)) if v}


def _spline_ik(arm, scene, collection, warnings):
    """Spline IK of the spine and neck on order-4 NURBS curves through their bone heads; returns the group names made."""
    made = []
    for group, names in _spine_groups(arm).items():
        bones = [arm.data.bones[n] for n in names]
        points = [b.head_local.copy() for b in bones] + [bones[-1].tail_local.copy()]
        points = points if len(points) >= 4 else _resample(points, 4)
        curve = bpy.data.curves.new(f"{group}_curve", "CURVE")
        curve.dimensions = "3D"
        spline = curve.splines.new("NURBS")
        spline.points.add(len(points) - 1)
        for point, co in zip(spline.points, points):
            point.co = (co.x, co.y, co.z, 1.0)
        spline.order_u = 4
        spline.use_endpoint_u = True
        obj = bpy.data.objects.new(f"{group}_curve", curve)
        obj.matrix_world = arm.matrix_world
        obj.hide_render = True
        obj["aistudio_aux"] = True
        collection.objects.link(obj)
        constraint = arm.pose.bones[names[-1]].constraints.new("SPLINE_IK")
        constraint.name = "Spline IK"
        constraint.target = obj
        constraint.chain_count = len(names)
        constraint.xz_scale_mode = "VOLUME_PRESERVE"
        constraint.y_scale_mode = "BONE_ORIGINAL"
        made.append(group)
    return made


def _spline_drift(arm, groups):
    """The largest distance (m) a spine or neck bone head strays from its rest position."""
    evaluated = _evaluated(arm).pose.bones
    names = [n for g in groups for n in _spine_groups(arm).get(g, [])]
    return max([(evaluated[n].head - arm.data.bones[n].head_local).length for n in names] or [0.0])


# ---- the soft layers -------------------------------------------------------------------------------------------------------------

def _copy(source, name, collection):
    """A copy of a mesh object (own mesh, modifiers and weights, no shape keys), in the collection, hidden from renders."""
    data = source.data.copy()
    data.name = name
    obj = source.copy()
    obj.data, obj.name = data, name
    if data.shape_keys:
        obj.shape_key_clear()
    obj.hide_render = True
    obj["aistudio_aux"] = True
    collection.objects.link(obj)
    return obj


def _coordinates(mesh):
    out = numpy.empty(len(mesh.vertices) * 3, dtype=numpy.float64)
    mesh.vertices.foreach_get("co", out)
    return out.reshape(-1, 3)


def _push_in(obj, depth):
    """Move every vertex of the object's mesh `depth` metres against its normal."""
    mesh = obj.data
    normals = numpy.empty(len(mesh.vertices) * 3, dtype=numpy.float64)
    mesh.vertex_normals.foreach_get("vector", normals)
    mesh.vertices.foreach_set("co", (_coordinates(mesh) - normals.reshape(-1, 3) * depth).reshape(-1))
    mesh.update()


def _fascia(mesh, collection, depth, checks):
    """`fascia_proxy` (the body pushed in by `depth`) and `fascia` (the body shrinkwrapped onto it, 1 mm outside); returns both objects."""
    proxy = _copy(mesh, "fascia_proxy", collection)
    _push_in(proxy, depth)
    fascia = _copy(mesh, "fascia", collection)
    wrap = fascia.modifiers.new("Fascia", "SHRINKWRAP")
    wrap.target = proxy
    wrap.wrap_method, wrap.wrap_mode = "TARGET_PROJECT", "ON_SURFACE"  # OUTSIDE would move only the points inside the proxy: none
    wrap.use_negative_direction, wrap.use_positive_direction = True, False
    wrap.offset = 0.001
    moved = numpy.linalg.norm(_coordinates(_evaluated(fascia).data) - _coordinates(mesh.data), axis=1)
    mean = float(moved.mean() * 1000.0) if len(moved) else 0.0
    wanted = depth * 1000.0
    checks.append({"name": "fascia.depth_mm", "ok": 0.4 * wanted <= mean <= 1.15 * wanted + 0.5, "value": mean, "limit": wanted})
    return [proxy, fascia]


def _cage(arm, mesh, collection, ratio, membrane, warnings):
    """`cage` (the body decimated to `ratio`, skinned by the armature) and `skin_sim` (a body copy bound to it by Surface Deform, with a
    Cloth membrane when asked); returns (objects, vertices, bound)."""
    cage = _copy(mesh, "cage", collection)
    cage.modifiers.clear()
    decimate = cage.modifiers.new("Decimate", "DECIMATE")
    decimate.ratio = ratio
    cage.data = bpy.data.meshes.new_from_object(_evaluated(cage))
    cage.modifiers.clear()
    skin = cage.modifiers.new("Armature", "ARMATURE")
    skin.object, skin.use_deform_preserve_volume = arm, True
    sim = _copy(mesh, "skin_sim", collection)
    sim.modifiers.clear()
    deform = sim.modifiers.new("Cage", "SURFACE_DEFORM")
    deform.target = cage
    bpy.context.view_layer.update()
    try:
        with bpy.context.temp_override(object=sim, active_object=sim):
            bpy.ops.object.surfacedeform_bind(modifier=deform.name)
    except RuntimeError as error:
        warnings.append(f"cage: Surface Deform did not bind ({str(error).strip()[:120]})")
    bound = bool(deform.is_bound)
    if not bound:
        sim.modifiers.remove(deform)
    elif membrane:
        cloth = sim.modifiers.new("Membrane", "CLOTH")
        settings = cloth.settings
        settings.tension_stiffness = settings.compression_stiffness = 15.0
        settings.shear_stiffness = SHEAR_RATIO * settings.tension_stiffness
        settings.bending_stiffness = 0.5
        settings.use_pressure, settings.use_pressure_volume = True, True
        built = bmesh.new()
        built.from_mesh(sim.data)
        settings.target_volume = abs(built.calc_volume())
        built.free()
    if membrane and not bound:
        warnings.append("membrane: skipped, the skin is not bound to the cage")
    return [cage, sim], len(cage.data.vertices), bound


# ---- the face --------------------------------------------------------------------------------------------------------------------

def _eyes(arm, layers_path, head, warnings):
    """The eyeball volumes of layers.glb, origin at their centre, parented to the head bone; their centres in armature space."""
    layers = import_layers(layers_path)
    eyes = [o for o in layers.get("volume", []) if EYE.match(o.name)]
    for objects in layers.values():
        for obj in objects:
            if obj not in eyes:
                data = obj.data
                bpy.data.objects.remove(obj, do_unlink=True)
                if data is not None and data.users == 0:
                    bpy.data.meshes.remove(data)
    if not eyes:
        warnings.append("layers.glb has no eye volume")
        return []
    materials = eye_materials()
    materials = list(materials.values()) if isinstance(materials, dict) else list(materials) if isinstance(materials, (list, tuple)) else [materials]
    centres = []
    bpy.context.view_layer.update()
    for obj in eyes:
        points = numpy.empty(len(obj.data.vertices) * 3, dtype=numpy.float64)
        obj.data.vertices.foreach_get("co", points)
        points = points.reshape(-1, 3)
        local = Vector(((points.min(axis=0) + points.max(axis=0)) / 2).tolist())
        world = obj.matrix_world.copy()
        obj.data.transform(Matrix.Translation(-local))
        obj.matrix_world = world @ Matrix.Translation(local)
        obj.data.materials.clear()
        for material in materials:
            obj.data.materials.append(material)
        before = obj.matrix_world.translation.copy()
        placed = obj.matrix_world.copy()
        obj.parent, obj.parent_type, obj.parent_bone = arm, "BONE", head
        bpy.context.view_layer.update()
        obj.matrix_world = placed
        obj["aistudio_eye_shift_m"] = (obj.matrix_world.translation - before).length
        centres.append((obj, arm.matrix_world.inverted() @ before))
    return centres


def _gaze(arm, eyes):
    """A Damped Track on every eye toward the gaze control (the eye looks along its -Y, Blender's front)."""
    for obj, _ in eyes:
        constraint = obj.constraints.new("DAMPED_TRACK")
        constraint.name = "Gaze"
        constraint.target, constraint.subtarget = arm, GAZE
        constraint.track_axis = "TRACK_NEGATIVE_Y"


# ---- the muscles -----------------------------------------------------------------------------------------------------------------

def _strands(arm, muscles, warnings):
    """Bone requests per strand: the muscle bone from its origin to its insertion and the helper at the insertion."""
    requests, strands = [], []
    to_armature = arm.matrix_world.inverted()
    skipped = set()
    taken = set(b.name for b in arm.data.bones)
    count = 0
    for muscle in muscles.get("muscles") or []:
        for index, strand in enumerate(muscle.get("strands") or []):
            count += 1
            if count > MAX_STRANDS:
                raise ValueError(f"muscles.json has more than {MAX_STRANDS} strands")
            points = strand.get("points") or []
            origin, insertion = (strand.get("origin") or {}).get("joint"), (strand.get("insertion") or {}).get("joint")
            if len(points) < 2 or origin not in taken or insertion not in taken:
                skipped.add(muscle.get("id", "?"))
                continue
            head = to_armature @ Vector(to_blender(points[0]))
            tail = to_armature @ Vector(to_blender(points[-1]))
            if (tail - head).length < 0.002:
                skipped.add(muscle.get("id", "?"))
                continue
            base = str(muscle.get("id", "muscle"))[:44] + (f".{index}" if len(muscle.get("strands")) > 1 else "")
            name, n = base, 1
            while name in taken or f"{name}.end" in taken:
                n += 1
                name = f"{base}~{n}"
            taken.update((name, f"{name}.end"))
            segments = max(SEGMENTS[0], min(SEGMENTS[1], round((tail - head).length * 1000.0 / SEGMENT_MM)))
            requests.append({"name": name, "head": head, "tail": tail, "parent": origin, "collection": MUSCLES,
                             "bbone": {"segments": segments, "start": origin, "end": f"{name}.end"}})
            requests.append({"name": f"{name}.end", "head": tail, "tail": tail + Vector((0.0, 0.0, 0.01)), "parent": insertion, "collection": MUSCLES})
            strands.append({"name": name, "end": f"{name}.end", "muscle": muscle, "strand": strand, "chord": (tail - head).length})
    if skipped:
        warnings.append(f"{len(skipped)} muscles have a strand without a usable origin or insertion bone: {', '.join(sorted(skipped)[:8])}")
    return requests, strands


def _variable(driver, arm, name, path, expression):
    """A scripted driver of one property of the armature."""
    driver.type = "SCRIPTED"
    variable = driver.variables.new()
    variable.name = name
    variable.type = "SINGLE_PROP"
    variable.targets[0].id = arm
    variable.targets[0].data_path = path
    driver.expression = expression


def activation_key(bone):
    """The armature's custom property holding a muscle bone's activation (0 to 1)."""
    return f"activation.{bone}"


def _stretch(arm, strands):
    for item in strands:
        pb = arm.pose.bones[item["name"]]
        constraint = pb.constraints.new("STRETCH_TO")
        constraint.name = "Stretch"
        constraint.target, constraint.subtarget = arm, item["end"]
        constraint.volume = "VOLUME_XZX"
        constraint.bulge = 1.0
        constraint.rest_length = item["chord"]
        muscle, strand = item["muscle"], item["strand"]
        pb["aistudio_muscle"] = str(muscle.get("id", ""))
        pb["aistudio_group"] = str(muscle.get("group", ""))
        pb["aistudio_rest_length_mm"] = float(strand.get("restLengthMm", item["chord"] * 1000.0))
        radii = [float(r) for r in strand.get("radiusMm") or []]
        pb["aistudio_radius_mm"] = max(radii) if radii else 0.0
        key = activation_key(item["name"])
        arm[key] = 0.0
        arm.id_properties_ui(key).update(min=0.0, max=1.0, default=0.0)
        for axis in (0, 2):
            for prop in ("bbone_scalein", "bbone_scaleout"):
                _variable(pb.driver_add(prop, axis).driver, arm, "a", f'["{bpy.utils.escape_identifier(key)}"]', f"1+{BULGE}*a")


# ---- the correctives -------------------------------------------------------------------------------------------------------------

def _glb(path):
    data = path.read_bytes()
    if len(data) < 20 or struct.unpack_from("<I", data, 0)[0] != 0x46546C67:
        raise ValueError(f"{path.name} is not a GLB")
    offset, gltf, blob = 12, None, b""
    while offset + 8 <= len(data):
        length, kind = struct.unpack_from("<II", data, offset)
        chunk = data[offset + 8:offset + 8 + length]
        if kind == 0x4E4F534A:
            gltf = json.loads(chunk.decode("utf-8"))
        elif kind == 0x004E4942 and not blob:
            blob = chunk
        offset += 8 + length
    if gltf is None:
        raise ValueError(f"{path.name} has no JSON chunk")
    return gltf, blob


def _accessor(gltf, blob, index):
    accessor = gltf["accessors"][index]
    if accessor.get("sparse") or accessor.get("componentType") != 5126 or "bufferView" not in accessor:
        raise ValueError("GLB positions and morph targets must be dense float accessors")
    components = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[accessor["type"]]
    view = gltf["bufferViews"][accessor["bufferView"]]
    offset = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    stride = view.get("byteStride") or components * 4
    count = accessor["count"]
    rows = numpy.ndarray((count, components), dtype="<f4", buffer=blob, offset=offset, strides=(stride, 4))
    return rows.astype(numpy.float64)


def _baked_targets(path):
    """(positions, [(name, deltas)]) of baked.glb's morph-target mesh in Blender's frame (metres, Z-up)."""
    gltf, blob = _glb(path)
    convert = lambda a: numpy.stack([a[:, 0], -a[:, 2], a[:, 1]], axis=1)
    positions, deltas, names, seen = [], None, [], set()
    for mesh in gltf.get("meshes", []):
        listed = (mesh.get("extras") or {}).get("targetNames")
        for primitive in mesh.get("primitives", []):
            targets = primitive.get("targets") or []
            key = primitive["attributes"]["POSITION"]
            if not targets or key in seen:
                continue
            seen.add(key)
            if deltas is None:
                deltas = [[] for _ in targets]
                names = list(listed or (primitive.get("extras") or {}).get("targetNames") or [f"target{i}" for i in range(len(targets))])
            if len(targets) != len(deltas):
                raise ValueError("baked.glb: the primitives carry different numbers of morph targets")
            positions.append(convert(_accessor(gltf, blob, key)))
            for i, target in enumerate(targets):
                deltas[i].append(convert(_accessor(gltf, blob, target["POSITION"])))
    if not deltas:
        raise ValueError("baked.glb has no morph targets")
    return numpy.concatenate(positions), [(names[i] if i < len(names) else f"target{i}", numpy.concatenate(d)) for i, d in enumerate(deltas)]


def _drive(key, arm, joint, entry, degrees):
    driver = key.driver_add("value").driver
    driver.type = "SCRIPTED"
    variable = driver.variables.new()
    variable.name = "turn"
    variable.type = "TRANSFORMS"
    target = variable.targets[0]
    target.id = arm
    target.bone_target = joint
    target.transform_type = f"ROT_{'XYZ'[entry['axis']]}"
    target.rotation_mode = "XYZ"
    target.transform_space = "LOCAL_SPACE"
    full = entry["sign"] * math.radians(degrees)
    driver.expression = f"max(0.0, min(1.0, turn / {full:.9g}))"


def _correctives(context, mesh, arm, path, axes, warnings):
    """Shape keys on the body from baked.glb's morph targets; returns (shape keys, driven)."""
    positions, targets = _baked_targets(path)
    vertices = mesh.data.vertices
    rest = numpy.empty(len(vertices) * 3, dtype=numpy.float64)
    vertices.foreach_get("co", rest)
    rest = rest.reshape(-1, 3)
    tree = kdtree.KDTree(len(rest))
    for i, co in enumerate(rest):
        tree.insert(Vector(co.tolist()), i)
    tree.balance()
    source, destination, lost = [], [], 0
    for i, co in enumerate(positions):
        if i % 20000 == 0:
            context.check_cancelled()
        hits = tree.find_range(Vector(co.tolist()), MATCH_M)
        if not hits:
            lost += 1
        for _, v, _ in hits:
            source.append(i)
            destination.append(v)
    source, destination = numpy.array(source, dtype=numpy.int64), numpy.array(destination, dtype=numpy.int64)
    covered = len(set(destination.tolist()))
    if len(positions) and lost > FRACTION_UNMATCHED * len(positions):
        raise ValueError(f"baked.glb: {lost} of its {len(positions)} vertices match no vertex of the body: it is not this body's bake")
    if covered < len(rest):
        warnings.append(f"{len(rest) - covered} body vertices have no baked vertex, their shape keys do not move")
    mesh.shape_key_add(name="Basis", from_mix=False)
    keys, driven, undriven = 0, 0, []
    for name, delta in targets:
        context.check_cancelled()
        moved = rest.copy()
        moved[destination] += delta[source]
        key = mesh.shape_key_add(name=name[:60], from_mix=False)
        key.data.foreach_set("co", moved.astype(numpy.float32).reshape(-1))
        key.slider_min, key.slider_max = -10.0, 10.0
        keys += 1
        match = CORRECTIVE.match(name)
        entry = axes.get(match["joint"], {}).get(match["dof"]) if match else None
        if match and entry and entry["kind"] == "rotation" and match["joint"] in arm.pose.bones and float(match["degrees"]) != 0:
            _drive(key, arm, match["joint"], entry, float(match["degrees"]))
            driven += 1
        else:
            undriven.append(name)
    if undriven:
        warnings.append(f"{len(undriven)} of {keys} shape keys name no joint pose and stay undriven: {', '.join(undriven[:6])}{' ...' if len(undriven) > 6 else ''}")
    return keys, driven


# ---- the face shapes and the extra joints -----------------------------------------------------------------------------------------

def _glb_positions(path):
    """The POSITION rows of the GLB's largest mesh, its primitives concatenated in file order, in Blender's frame (metres, Z-up)."""
    gltf, blob = _glb(path)
    best = None
    for mesh in gltf.get("meshes", []):
        keys = list(dict.fromkeys(p["attributes"]["POSITION"] for p in mesh.get("primitives", []) if "POSITION" in p.get("attributes", {})))
        count = sum(gltf["accessors"][k]["count"] for k in keys)
        if keys and (best is None or count > best[0]):
            best = (count, keys)
    if best is None:
        raise ValueError(f"{path.name} holds no mesh")
    rows = numpy.concatenate([_accessor(gltf, blob, k)[:, :3] for k in best[1]])
    return numpy.stack([rows[:, 0], -rows[:, 2], rows[:, 1]], axis=1)


def _face_file(path):
    """face.npz as [(name, deltas (N, 3) in body.glb's frame, metres)]."""
    shapes = []
    with numpy.load(path, allow_pickle=False) as data:
        names = list(data.files)
        if not names or len(names) > MAX_FACE_SHAPES:
            raise ValueError(f"{path.name} must hold 1 to {MAX_FACE_SHAPES} shapes")
        for name in names:
            if not SHAPE_NAME.match(name):
                raise ValueError(f"{path.name}: {name!r} is not a shape name (letters, digits, _ . : -, at most 60)")
            delta = numpy.asarray(data[name], dtype=numpy.float64)
            if delta.ndim != 2 or delta.shape[1] != 3 or not numpy.isfinite(delta).all():
                raise ValueError(f"{path.name}: {name} must be finite (N, 3) deltas")
            shapes.append((name, delta))
    return shapes


def _extra_file(path):
    """extraJoints JSON as [{id, parent, head, tail (Blender metres), roll (radians), spring | None}]."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or len(data) > MAX_EXTRA_JOINTS:
        raise ValueError(f"{path.name} must list at most {MAX_EXTRA_JOINTS} joints")
    joints, seen = [], set()
    for item in data:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not JOINT_ID.match(item["id"]):
            raise ValueError(f"{path.name}: every joint needs an id (letters, digits, _ . : -, at most 60)")
        joint = item["id"]
        if joint in seen:
            raise ValueError(f"{path.name}: {joint} is listed twice")
        seen.add(joint)
        if not isinstance(item.get("parent"), str) or not item["parent"]:
            raise ValueError(f"{path.name}: {joint} needs a parent bone")
        head, tail = to_blender(_triple(item.get("head"), f"{joint}.head")), to_blender(_triple(item.get("tail"), f"{joint}.tail"))
        if (Vector(tail) - Vector(head)).length < MIN_BONE_M:
            raise ValueError(f"{path.name}: {joint} is shorter than {MIN_BONE_M * 1000:.0f} mm")
        roll = _number(item.get("roll", 0.0), f"{joint}.roll")
        spring = item.get("spring")
        if spring is not None:
            if not isinstance(spring, dict):
                raise ValueError(f"{path.name}: {joint}.spring must be {{stiffness, damping, gravity}}")
            spring = {k: _number(spring.get(k), f"{joint}.spring.{k}") for k in SPRING}
            if spring["stiffness"] < 0 or spring["damping"] < 0:
                raise ValueError(f"{path.name}: {joint}.spring stiffness and damping must not be negative")
        joints.append({"id": joint, "parent": item["parent"], "head": Vector(head), "tail": Vector(tail), "roll": math.radians(roll), "spring": spring})
    return joints


def _extra_joints(arm, mesh, joints, warnings):
    """The extra joints as deform bones of the "extra" collection with their spring properties; returns the bones made."""
    _mode(arm, "EDIT")
    edit = arm.data.edit_bones
    made, kept = [], []
    try:
        for joint in joints:
            if joint["id"] in edit:
                kept.append(joint["id"])
                continue
            parent = edit.get(joint["parent"])
            if parent is None:
                raise ValueError(f"extraJoints: {joint['id']} names the parent {joint['parent']!r}, no bone of the rig or earlier joint")
            bone = edit.new(joint["id"])
            bone.head, bone.tail, bone.roll = joint["head"], joint["tail"], joint["roll"]
            bone.parent, bone.use_connect, bone.use_deform = parent, False, True
            made.append(joint["id"])
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")
    collection = arm.data.collections.get(EXTRA) or arm.data.collections.new(EXTRA)
    for joint in joints:
        bone, pb = arm.data.bones[joint["id"]], arm.pose.bones[joint["id"]]
        pb.rotation_mode = "XYZ"
        if joint["id"] in made:
            collection.assign(bone)
        for key in SPRING if joint["spring"] else ():
            bone[f"spring_{key}"] = pb[f"spring_{key}"] = joint["spring"][key]
    if kept:
        warnings.append(f"{len(kept)} extra joints are already bones of body.glb and keep them: {', '.join(kept[:8])}")
    unweighted = [n for n in made if n not in mesh.vertex_groups]
    if unweighted:
        warnings.append(f"{len(unweighted)} extra joints have no vertex group on the body and move no skin: {', '.join(unweighted[:8])}")
    return made


def _face_shapes(context, mesh, arm, glb, shapes, warnings):
    """Shape keys from face.npz, each driven 0 to 1 by the `face` bone's property of its name; returns the shape keys made."""
    vertices = mesh.data.vertices
    rest = numpy.empty(len(vertices) * 3, dtype=numpy.float64)
    vertices.foreach_get("co", rest)
    rest = rest.reshape(-1, 3)
    tree = kdtree.KDTree(len(glb))
    for i, co in enumerate(glb):
        tree.insert(Vector(co.tolist()), i)
    tree.balance()
    nearest = numpy.zeros(len(rest), dtype=numpy.int64)
    gap = 0.0
    for i, co in enumerate(rest):
        if i % 20000 == 0:
            context.check_cancelled()
        _, nearest[i], distance = tree.find(Vector(co.tolist()))
        gap = max(gap, distance)
    if gap > FACE_MATCH_M:
        raise ValueError(f"faceShapes: the body differs from body.glb by {gap * 1000:.2f} mm at a vertex")
    if mesh.data.shape_keys is None:
        mesh.shape_key_add(name="Basis", from_mix=False)
    taken = set(mesh.data.shape_keys.key_blocks.keys())
    pb = arm.pose.bones[FACE_CONTROL]
    made = 0
    for name, delta in shapes:
        context.check_cancelled()
        if len(delta) != len(glb):
            raise ValueError(f"faceShapes: {name} has {len(delta)} deltas, body.glb {len(glb)} vertices")
        if name in taken:
            warnings.append(f"faceShapes: {name} is already a shape key, skipped")
            continue
        moved = rest + numpy.stack([delta[:, 0], -delta[:, 2], delta[:, 1]], axis=1)[nearest]
        key = mesh.shape_key_add(name=name, from_mix=False)
        key.data.foreach_set("co", moved.astype(numpy.float32).reshape(-1))
        key.slider_min, key.slider_max = 0.0, 1.0
        pb[name] = 0.0
        pb.id_properties_ui(name).update(min=0.0, max=1.0, default=0.0)
        path = f'pose.bones["{FACE_CONTROL}"]["{bpy.utils.escape_identifier(name)}"]'
        _variable(key.driver_add("value").driver, arm, "v", path, "max(0.0, min(1.0, v))")
        made += 1
    return made


# ---- the check pose --------------------------------------------------------------------------------------------------------------

def _entry(axes, joint, dof, warnings):
    entry = axes.get(joint, {}).get(dof)
    if entry is None or entry["kind"] != "rotation":
        warnings.append(f"{joint}.{dof}: no axis in the skeleton, the check pose turns local X")
        return {"axis": 0, "sign": 1.0}
    return entry


def _rotate(arm, chain, axes, warnings):
    for joint, dof, degrees in chain["pose"]:
        bone = f"{joint}_{chain['side']}"
        entry = _entry(axes, bone, dof, warnings)
        arm.pose.bones[bone].rotation_euler[entry["axis"]] = entry["sign"] * math.radians(degrees)


def _joint_angles(evaluated, name):
    """A bone's pose basis (rotation in its rest axes) from the evaluated pose matrices."""
    bone = evaluated.data.bones[name]
    pb = evaluated.pose.bones[name]
    if bone.parent is None:
        basis = bone.matrix_local.inverted() @ pb.matrix
    else:
        parent = evaluated.pose.bones[bone.parent.name]
        basis = (bone.parent.matrix_local.inverted() @ bone.matrix_local).inverted() @ parent.matrix.inverted() @ pb.matrix
    return basis.to_euler("XYZ")


def _check_pose(arm, chains, axes, limited, use_ik, warnings):
    """Pose the chains; with IK the end positions the joint angles give go to the controls. Returns the reach per chain."""
    targets = {}
    for chain in chains:
        if "constraint" in chain:
            chain["constraint"].influence = 0.0
        _rotate(arm, chain, axes, warnings)
    evaluated = _evaluated(arm)
    for chain in chains:
        targets[chain["id"]] = {"end": evaluated.pose.bones[chain["lower_bone"]].tail.copy(), "middle": evaluated.pose.bones[chain["lower_bone"]].head.copy()}
        for bone in (chain["upper_bone"], chain["lower_bone"]):
            if use_ik:
                arm.pose.bones[bone].rotation_euler = (0.0, 0.0, 0.0)
    reach = {}
    if use_ik:
        for chain in chains:
            chain["constraint"].influence = 1.0
            data = arm.data.bones
            for control, rest, now in ((chain["control_bone"], data[chain["lower_bone"]].tail_local, targets[chain["id"]]["end"]),
                                       (chain["pole_bone"], data[chain["lower_bone"]].head_local + Vector((0.0, POLE_M * chain["bend"], 0.0)),
                                        targets[chain["id"]]["middle"] + Vector((0.0, POLE_M * chain["bend"], 0.0)))):
                bone = data[control]
                delta = bone.matrix_local.to_3x3().inverted() @ (now - rest)
                arm.pose.bones[control].location = delta
        evaluated = _evaluated(arm)
        for chain in chains:
            reach[chain["id"]] = (evaluated.pose.bones[chain["lower_bone"]].tail - evaluated.pose.bones[chain["control_bone"]].head).length
    violation = 0.0
    for joint, axes_limited in limited.items():
        angles = _joint_angles(evaluated, joint)
        for axis, (lo, hi) in axes_limited.items():
            value = angles[axis]
            violation = max(violation, math.degrees(max(lo - value, value - hi, 0.0)))
    return reach, violation


def _clear_pose(arm):
    for pb in arm.pose.bones:
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.location = (0.0, 0.0, 0.0)


def _nan_vertices(mesh):
    evaluated = _evaluated(mesh)
    data = evaluated.to_mesh()
    try:
        co = numpy.empty(len(data.vertices) * 3, dtype=numpy.float64)
        data.vertices.foreach_get("co", co)
    finally:
        evaluated.to_mesh_clear()
    return int((~numpy.isfinite(co)).sum())


# ---- the clips -------------------------------------------------------------------------------------------------------------------

def _number(value, what):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{what} must be a finite number")
    return float(value)


def _triple(value, what):
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{what} must be three numbers")
    return [_number(v, what) for v in value]


def _clip(path):
    """A validated `aistudio.body-clip/1`: the DOF tracks as arrays, the root's translation (mm) and yaw (degrees), the planted pins."""
    data = _json(path, CLIP_SCHEMA)
    name = path.name
    if data.get("motion") not in CLIP_MOTIONS:
        raise ValueError(f"{name}: motion must be one of {', '.join(CLIP_MOTIONS)}")
    fps, count = _number(data.get("fps"), f"{name}: fps"), data.get("frameCount")
    if fps <= 0:
        raise ValueError(f"{name}: fps must be positive")
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= MAX_CLIP_FRAMES:
        raise ValueError(f"{name}: frameCount must be an integer from 1 to {MAX_CLIP_FRAMES}")
    tracks = data.get("tracks")
    if not isinstance(tracks, dict):
        raise ValueError(f"{name}: tracks must be an object")
    arrays = {}
    for key, values in tracks.items():
        if not isinstance(values, list) or len(values) != count:
            raise ValueError(f"{name}: track {key} must hold {count} numbers")
        arrays[str(key)] = numpy.array([_number(v, f"{name}: track {key}") for v in values], dtype=numpy.float64)
    frames = data.get("frames")
    if not isinstance(frames, list) or len(frames) != count:
        raise ValueError(f"{name}: frames must hold {count} entries")
    translation, yaw, planted = numpy.zeros((count, 3)), numpy.zeros(count), []
    for i, frame in enumerate(frames):
        root = frame.get("root") if isinstance(frame, dict) else None
        support = frame.get("support") if isinstance(frame, dict) else None
        if not isinstance(root, dict) or not isinstance(support, dict):
            raise ValueError(f"{name}: frame {i} needs root and support")
        translation[i] = _triple(root.get("translation"), f"{name}: frame {i} root.translation")
        yaw[i] = _triple(root.get("rotation"), f"{name}: frame {i} root.rotation")[1]
        feet, pins = support.get("feet") or [], support.get("pins") or {}
        if not isinstance(feet, list) or not isinstance(pins, dict):
            raise ValueError(f"{name}: frame {i} support is malformed")
        planted.append({s: Vector(to_blender(_triple(pins[s], f"{name}: frame {i} pin {s}"))) for s in SIDES if s in feet and pins.get(s) is not None})
    return {"motion": data["motion"], "fps": fps, "count": count, "tracks": arrays, "translation": translation, "yaw": yaw, "planted": planted}


def _curve(bag, bone, prop, index, frames, values):
    curve = bag.fcurves.new(f'pose.bones["{bpy.utils.escape_identifier(bone)}"].{prop}', index=index, group_name=bone)
    points = curve.keyframe_points
    points.add(len(frames))
    points.foreach_set("co", numpy.ascontiguousarray(numpy.stack([frames, values], axis=1), dtype=numpy.float32).reshape(-1))
    for point in points:
        point.interpolation = "LINEAR"
    curve.update()


def _set_frame(scene, frame):
    whole = math.floor(frame)
    scene.frame_set(whole, subframe=frame - whole)


def _end(pose, end, lower):
    """The head of the end joint's bone (the ankle, the wrist), else the tail of the bone above it; None when neither exists."""
    if end in pose.bones:
        return pose.bones[end].head.copy()
    return pose.bones[lower].tail.copy() if lower in pose.bones else None


def _root_basis(arm, root, clip):
    """The root bone's pose basis per frame (4x4): rest^-1 . D . rest, D the armature-space delta of the clip's translation and yaw."""
    world, bone = arm.matrix_world, arm.data.bones[root]
    hips = [arm.data.bones[f"hip_{s}"].head_local for s in SIDES if f"hip_{s}" in arm.data.bones]
    middle = world @ (sum(hips, Vector()) / len(hips) if hips else Vector())
    rest, back = bone.matrix_local, world.inverted()
    out = []
    for i in range(clip["count"]):
        move = Matrix.Translation(to_blender(clip["translation"][i]))
        turn = Matrix.Translation(middle) @ Matrix.Rotation(math.radians(clip["yaw"][i]), 4, "Z") @ Matrix.Translation(-middle)
        out.append(rest.inverted() @ back @ move @ turn @ world @ rest)
    return out


def _foot_slide(scene, arm, frames, pins, context):
    """The largest distance (mm) between a planted ankle's evaluated head and its pin over the planted frames."""
    world, slide = arm.matrix_world, 0.0
    for i, frame in enumerate(frames):
        if not pins[i]:
            continue
        if i % 25 == 0:
            context.check_cancelled()
        _set_frame(scene, frame)
        pose = _evaluated(arm).pose
        for side, pin in pins[i].items():
            foot = _end(pose, f"ankle_{side}", f"knee_{side}")
            if foot is not None:
                slide = max(slide, (world @ foot - pin).length * 1000.0)
    return slide


def _key_clip(context, scene, arm, clip, name, axes, chains, root, checks):
    """One action from a clip; returns its result row."""
    count = clip["count"]
    action = bpy.data.actions.new(name)
    action.use_fake_user = True
    slot = action.slots.new(id_type="OBJECT", name=arm.name)
    animation = arm.animation_data or arm.animation_data_create()
    animation.action, animation.action_slot = action, slot
    bag = anim_utils.action_ensure_channelbag_for_slot(action, slot)
    frames = 1.0 + numpy.arange(count) * (scene.render.fps / clip["fps"])
    action.use_frame_range = True
    action.frame_start, action.frame_end = float(frames[0]), float(frames[-1])

    rotation, location, missing = {}, {}, []
    for key, values in clip["tracks"].items():
        joint, _, dof = key.rpartition(".")
        entry = axes.get(joint, {}).get(dof)
        if entry is None or joint not in arm.pose.bones:
            missing.append(key)
            continue
        scale = math.radians(1.0) if entry["kind"] == "rotation" else 0.001
        target = (rotation if entry["kind"] == "rotation" else location).setdefault(joint, {})
        target[entry["axis"]] = target.get(entry["axis"], 0.0) + entry["sign"] * scale * values
    keyed = {root}

    # the root bone: the clip's translation and yaw, then its own DOF tracks (if the root joint has any) in its local axes
    moved, previous, zeros = numpy.zeros((count, 6)), Euler((0.0, 0.0, 0.0), "XYZ"), numpy.zeros(count)
    for i, matrix in enumerate(_root_basis(arm, root, clip)):
        shift = Matrix.Translation([float(location.get(root, {}).get(a, zeros)[i]) for a in range(3)])
        turn = Euler([float(rotation.get(root, {}).get(a, zeros)[i]) for a in range(3)], "XYZ").to_matrix().to_4x4()
        total = matrix @ shift @ turn
        previous = total.to_euler("XYZ", previous)
        moved[i] = (*total.to_translation(), *previous)
    for axis in range(3):
        _curve(bag, root, "location", axis, frames, moved[:, axis])
        _curve(bag, root, "rotation_euler", axis, frames, moved[:, 3 + axis])
    for prop, tracks in (("rotation_euler", rotation), ("location", location)):
        for joint, series in tracks.items():
            if joint != root:
                for axis, values in series.items():
                    _curve(bag, joint, prop, axis, frames, values)
                keyed.add(joint)

    # IK: the controls follow the FK pose of each frame (IK muted); a planted foot's control sits at its pin
    solved = [c for c in chains if "constraint" in c]
    pins = clip["planted"]
    slide = 0.0
    if solved or any(pins):
        world, back = arm.matrix_world, arm.matrix_world.inverted()
        for chain in solved:
            chain["constraint"].mute = True
        controls = {c[key]: [] for c in solved for key in ("control_bone", "pole_bone")}
        for i, frame in enumerate(frames):
            if i % 25 == 0:
                context.check_cancelled()
            _set_frame(scene, frame)
            pose = _evaluated(arm).pose
            for side, pin in pins[i].items():
                foot = _end(pose, f"ankle_{side}", f"knee_{side}")
                if foot is not None:
                    slide = max(slide, (world @ foot - pin).length * 1000.0)
            for chain in solved:
                end = _end(pose, chain["end_bone"], chain["lower_bone"])
                middle, upper = pose.bones[chain["lower_bone"]].head.copy(), pose.bones[chain["upper_bone"]].head.copy()
                pin = pins[i].get(chain["side"]) if chain["name"] == "leg" else None
                push = middle - (upper + end) / 2
                direction = push.normalized() if push.length > 1e-6 else Vector((0.0, chain["bend"], 0.0))
                for bone_name, point in ((chain["control_bone"], back @ pin if pin is not None else end), (chain["pole_bone"], middle + direction * POLE_M)):
                    bone = arm.data.bones[bone_name]
                    placed = pose.bones[bone.parent.name].matrix @ (bone.parent.matrix_local.inverted() @ bone.matrix_local)
                    controls[bone_name].append(placed.inverted() @ point)
        for chain in solved:
            chain["constraint"].mute = False
        for bone_name, points in controls.items():
            for axis in range(3):
                _curve(bag, bone_name, "location", axis, frames, numpy.array([p[axis] for p in points]))
            keyed.add(bone_name)
        if solved:
            slide = _foot_slide(scene, arm, frames, pins, context)
            checks.append({"name": f"clip {action.name} foot slide", "ok": slide <= SLIDE_MM, "value": slide, "limit": SLIDE_MM})
    return {"name": action.name, "motion": clip["motion"], "frames": count, "fps": clip["fps"], "keyed": len(keyed), "missing": sorted(missing), "footSlideMm": slide}


def _key_clips(context, scene, arm, mesh, clips, axes, chains, root, checks):
    """Every clip as an action on the rig; the armature ends at rest with no active action. Returns the result rows."""
    scene.render.fps, scene.render.fps_base = max(1, round(clips[0]["fps"])), 1.0
    rows, seen = [], {}
    mesh.hide_viewport = True  # the pose is all the IK pass reads: the skin need not be evaluated per frame
    try:
        for clip in clips:
            seen[clip["motion"]] = seen.get(clip["motion"], 0) + 1
            name = clip["motion"] if seen[clip["motion"]] == 1 else f"{clip['motion']}.{seen[clip['motion']]}"
            rows.append(_key_clip(context, scene, arm, clip, name, axes, chains, root, checks))
    finally:
        mesh.hide_viewport = False
        for chain in chains:
            if "constraint" in chain:
                chain["constraint"].mute = False
        if arm.animation_data is not None:
            arm.animation_data.action = None
        _clear_pose(arm)
    return rows


# ---- the files -------------------------------------------------------------------------------------------------------------------

def _relative_maps():
    """Point every UDIM image at `//<map>_<UDIM>.png` beside the blend: the app uploads the maps there when it opens it again."""
    for image in bpy.data.images:
        if image.packed_file:
            image.unpack(method="USE_ORIGINAL")
        match = TILED.match(bpy.path.basename(image.filepath)) if image.source == "TILED" else None
        if match:
            image.filepath = f"//{match['map']}_<UDIM>.png"
        elif image.source == "FILE" and image.filepath:
            image.filepath = f"//{bpy.path.basename(image.filepath)}"


def _listed(context, job_dir, name, mime):
    return {"name": f"{job_dir}/{name}", "mime": mime, "size": (context.workspace / job_dir / name).stat().st_size}


def rig_body(context, arguments):
    started = time.perf_counter()
    spec, uploads = _validate(arguments)
    job_dir = f"jobs/{context.job_id}"
    body_path = _input(context, uploads, spec["body"], {".glb"})
    skeleton = _json(_input(context, uploads, spec["skeleton"], {".json"}), "aistudio.body-skeleton/1")
    layers_path = _input(context, uploads, spec["layers"], {".glb"}) if spec["layers"] else None
    muscles = _json(_input(context, uploads, spec["muscles"], {".json"}), "aistudio.body-muscles/1") if spec["muscles"] else None
    baked_path = _input(context, uploads, spec["baked"], {".glb"}) if spec["baked"] else None
    clips = [_clip(_input(context, uploads, n, {".json"})) for n in spec["clips"]]
    map_paths = [_input(context, uploads, f, {".png"}) for f in spec["maps"]["files"]] if spec["maps"] else []
    shapes = _face_file(_input(context, uploads, spec["faceShapes"], {".npz"})) if spec["faceShapes"] else []
    extra = _extra_file(_input(context, uploads, spec["extraJoints"], {".json"})) if spec["extraJoints"] else []
    warnings = []
    for wanted, given, label in ((spec["face"]["eyes"], layers_path, "face.eyes needs layers.glb"), (spec["muscleRig"], muscles, "muscleRig needs muscles.json"),
                                 (spec["correctives"], baked_path, "correctives needs baked.glb")):
        if wanted and given is None:
            warnings.append(f"{label}: skipped")

    context.progress(0.02, "Importing the body")
    reset()
    body = import_body(body_path)
    mesh, arm = body.mesh, body.armature
    scene = bpy.context.scene
    deform = [b.name for b in arm.data.bones]
    roots = [b.name for b in arm.data.bones if b.parent is None]
    if not roots:
        raise ValueError("The body has no bone")
    root = roots[0]
    table = _limit_table(body.extras)
    frames = _frames(skeleton)
    if spec["maps"]:
        material = skin_material(udim_maps(map_paths[0].parent, spec["maps"]["files"]), spec["maps"]["displacementScaleMm"])
        if not mesh.material_slots:
            mesh.data.materials.append(material)
        for slot in mesh.material_slots:
            slot.material = material
    context.check_cancelled()

    context.progress(0.1, "Orienting the bones")
    chains = _chains(arm, warnings) if (spec["ik"] or spec["limits"]) else []
    ends = {c["lower_bone"]: c["end_bone"] for c in chains if c["end_bone"] in arm.data.bones}
    _orient(arm, frames, ends)
    axes = _axis_map(arm, skeleton, frames)
    # export_body keys DOF tracks (the ML Deformer's poses) through the same map
    arm["aistudio_axes"] = json.dumps(axes)
    for pb in arm.pose.bones:
        pb.rotation_mode = "XYZ"
    if spec["ik"] and spec["itasc"]:
        arm.pose.ik_solver = "ITASC"
        arm.pose.ik_param.mode = "SIMULATION"
        arm.pose.ik_param.solver = "SDLS"
    if spec["dualQuaternion"]:
        for modifier in mesh.modifiers:
            if modifier.type == "ARMATURE":
                modifier.use_deform_preserve_volume = True
    context.check_cancelled()

    limited, installed, typed = {}, 0, 0
    if spec["limits"]:
        context.progress(0.2, "Installing the joint limits")
        limited, installed = _limits(arm, table, axes, warnings)
        typed = _joint_types(arm, skeleton, axes)
        if not table:
            warnings.append("The body's extras carry no joint limits")
    context.check_cancelled()

    eyes, requests, strands = [], [], []
    head = next((n for n in HEAD_BONES if n in arm.data.bones), None)
    if spec["face"]["eyes"] and layers_path is not None:
        context.progress(0.3, "Placing the eyes")
        if head is None:
            warnings.append("The skeleton has no head bone, no eyes placed")
        else:
            eyes = _eyes(arm, layers_path, head, warnings)
    jaw = spec["face"]["jaw"] and JAW_BONE in arm.data.bones
    if spec["face"]["jaw"] and not jaw:
        warnings.append(f"The deform skeleton has no {JAW_BONE} (jaw) bone, no jaw control")
    if eyes:
        centre = sum((c for _, c in eyes), Vector()) / len(eyes) + Vector((0.0, -GAZE_M, 0.0))
        requests.append({"name": GAZE, "head": centre, "tail": centre + Vector((0.0, 0.0, CONTROL_M)), "parent": root, "collection": CONTROLS})
    if jaw:
        requests.append({"name": JAW_CONTROL, "like": JAW_BONE, "parent": head or root, "collection": CONTROLS})
    if shapes:
        if FACE_CONTROL in arm.data.bones:
            raise ValueError(f"The body already has a bone named {FACE_CONTROL}, the face control's name")
        anchor = arm.data.bones[head or root].tail_local + Vector((0.0, -FACE_OFFSET_M, 0.0))
        requests.append({"name": FACE_CONTROL, "head": anchor, "tail": anchor + Vector((0.0, 0.0, CONTROL_M)), "parent": head or root, "collection": CONTROLS})
    if spec["ik"]:
        _ik(arm, chains, axes, root, requests, warnings)
    if spec["muscleRig"] and muscles is not None:
        made, strands = _strands(arm, muscles, warnings)
        requests += made
    ties = []
    if spec["ligaments"]:
        made, ties = _ligaments(arm, skeleton, warnings)
        requests += made
    context.check_cancelled()

    context.progress(0.4, "Building the controls and muscle bones")
    if requests:
        _new_bones(arm, requests)
    extra_made = []
    if extra:
        context.progress(0.42, "Adding the extra joints")
        extra_made = _extra_joints(arm, mesh, extra, warnings)
    if eyes:
        _gaze(arm, eyes)
    if jaw:
        copy = arm.pose.bones[JAW_BONE].constraints.new("COPY_ROTATION")
        copy.name = "Jaw control"
        copy.target, copy.subtarget = arm, JAW_CONTROL
        copy.owner_space = copy.target_space = "LOCAL"
        arm.pose.bones[JAW_BONE].constraints.move(len(arm.pose.bones[JAW_BONE].constraints) - 1, 0)
        arm.pose.bones[JAW_CONTROL].rotation_mode = "XYZ"
        ranges = table.get(JAW_BONE) if spec["limits"] else None
        if ranges:
            entries = {d: e for d, e in axes.get(JAW_BONE, {}).items() if e["kind"] == "rotation"}
            declared = {e["axis"] for e in entries.values()}
            _install_limits(arm.pose.bones[JAW_CONTROL], {d: r for d, r in ranges.items() if d in entries}, entries, set(range(3)) - declared, warnings, JAW_CONTROL)
        else:
            warnings.append("The jaw control has no limit: the body gives none for the jaw joint")
    _stretch(arm, strands)
    _tether(arm, ties)
    simulation = bpy.data.collections.new(SIMULATION)
    scene.collection.children.link(simulation)
    spline = _spline_ik(arm, scene, simulation, warnings) if spec["splineIk"] else []
    chain_ids = []
    if spec["ik"]:
        for chain in chains:
            _solve_chain(arm, chain)
            chain_ids.append(chain["id"])
    context.check_cancelled()

    aux, cage_row = [], None
    checks = []
    if spec["fascia"]:
        context.progress(0.5, "Building the fascia")
        aux += _fascia(mesh, simulation, spec["fasciaMm"] / 1000.0, checks)
    if spec["cage"]:
        context.progress(0.52, "Binding the skin to its cage")
        made, count, bound = _cage(arm, mesh, simulation, spec["cageRatio"], spec["membrane"], warnings)
        aux += made
        cage_row = {"vertices": count, "bound": bound}
        checks.append({"name": "cage.bound", "ok": bound, "value": float(bound), "limit": 1.0})
    for obj in aux:
        obj.hide_set(True)
    context.check_cancelled()

    keys, driven = 0, 0
    if spec["correctives"] and baked_path is not None:
        context.progress(0.55, "Installing the correctives")
        keys, driven = _correctives(context, mesh, arm, baked_path, axes, warnings)
    context.check_cancelled()
    face_keys = 0
    if shapes:
        context.progress(0.62, "Installing the face shapes")
        face_keys = _face_shapes(context, mesh, arm, _glb_positions(body_path), shapes, warnings)
        checks.append({"name": "face.shapes", "ok": face_keys == len(shapes), "value": float(face_keys), "limit": float(len(shapes))})
        keys += face_keys
    if extra:
        checks.append({"name": "extra_joints.deform", "ok": all(arm.data.bones[j["id"]].use_deform for j in extra), "value": float(len(extra_made)), "limit": float(len(extra))})
    context.check_cancelled()

    context.progress(0.7, "Checking the rig in its pose")
    missing = [n for n in deform if n not in mesh.vertex_groups]
    checks.append({"name": "weights.vertex_groups", "ok": not missing, "value": float(len(missing)), "limit": 0.0})
    if spec["limits"]:
        checks.append({"name": "limits.installed", "ok": installed > 0, "value": float(installed), "limit": 1.0})
    reach, violation = _check_pose(arm, chains, axes, limited, spec["ik"], warnings)
    for chain_id, distance in reach.items():
        checks.append({"name": f"ik.{chain_id}.reach", "ok": distance <= REACH_M, "value": float(distance), "limit": REACH_M})
    if spec["limits"]:
        checks.append({"name": "limits.respected", "ok": violation <= LIMIT_TOLERANCE_DEG, "value": float(violation), "limit": LIMIT_TOLERANCE_DEG})
    if spline:
        drift = _spline_drift(arm, spline)
        checks.append({"name": "spline_ik.rest_drift", "ok": drift <= SPLINE_DRIFT_M, "value": float(drift), "limit": SPLINE_DRIFT_M})
    if eyes:
        shift = max(float(obj["aistudio_eye_shift_m"]) for obj, _ in eyes)
        checks.append({"name": "eyes.in_place", "ok": shift <= 1e-3, "value": shift, "limit": 1e-3})
    nan = _nan_vertices(mesh)
    checks.append({"name": "mesh.finite", "ok": nan == 0, "value": float(nan), "limit": 0.0})
    context.check_cancelled()

    context.progress(0.8, "Rendering the check pose")
    before = set(bpy.data.objects)
    studio(scene, body.height_m)
    place_view(scene, "front", body, skeleton)
    layer = bpy.context.view_layer
    layer.material_override = clay_material()
    try:
        with context.atomic_output(f"{job_dir}/rig.png", {".png"}) as temporary:
            render_png(scene, str(temporary), 512, 768, 16)
    finally:
        layer.material_override = None
    for obj in set(bpy.data.objects) - before:
        bpy.data.objects.remove(obj, do_unlink=True)
    _clear_pose(arm)
    context.check_cancelled()

    rows = []
    if clips:
        context.progress(0.86, "Keying the clips")
        rows = _key_clips(context, scene, arm, mesh, clips, axes, chains, root, checks)
        context.check_cancelled()

    context.progress(0.92, "Saving human.blend")
    _relative_maps()
    with context.atomic_output(f"{job_dir}/human.blend", {".blend"}) as temporary:
        bpy.ops.wm.save_as_mainfile(filepath=str(temporary), compress=True, relative_remap=False, copy=True, check_existing=False)

    result = {
        "bones": len(arm.data.bones), "limits": installed, "ikChains": chain_ids, "muscles": len(strands), "correctives": driven,
        "shapeKeys": keys, "splineIk": spline, "ligaments": len(ties), "solver": arm.pose.ik_solver, "jointTypes": typed,
        "fascia": spec["fascia"], "cage": cage_row, "membrane": bool(cage_row and cage_row["bound"] and spec["membrane"]),
        "dualQuaternion": spec["dualQuaternion"], "clips": rows, "checks": checks, "warnings": warnings, "files": [], "seconds": 0.0,
    }
    files = [_listed(context, job_dir, "human.blend", "application/x-blender"), _listed(context, job_dir, "rig.png", "image/png"),
             {"name": f"{job_dir}/rig.json", "mime": "application/json", "size": 0}]
    result["files"], result["seconds"] = files, round(time.perf_counter() - started, 3)
    text = json.dumps(result, allow_nan=False, indent=2)
    files[2]["size"] = len(text.encode("utf-8"))
    text = json.dumps(result, allow_nan=False, indent=2)
    with context.atomic_output(f"{job_dir}/rig.json", {".json"}) as temporary:
        temporary.write_text(text, encoding="utf-8")
    files[2]["size"] = (context.workspace / job_dir / "rig.json").stat().st_size
    context.progress(1.0, "Rig saved")
    return result
