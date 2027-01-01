"""Bone heat and the rigged export of the weights stage (3d-implementation.md §11 S10).

`bone_heat` builds the surface from its raw arrays (canonical frame, metres: little-endian f32 positions and u32 triangle indices,
uploaded as files so the vertex order is ours, never an importer's), an armature from the joints' bones and binds them with
Blender's automatic weights (ARMATURE_AUTO, bone heat). It returns the `slots` largest weights of every vertex, normalised, as
`heat.joint.u16` (bone index in the spec's order) and `heat.weight.f32`; a vertex bone heat left unweighted keeps zeros and is
counted.

`export_rigged` builds the same surface and armature (bones rolled to their rest frames), assigns the given skin weights, adds the
pose correctives as shape keys driven by the joint's swing and twist (each mode's value is the sum over the joint's battery poses
of its coefficient times how far the joint has turned toward that pose, 0 to 1), blends dual-quaternion skinning on the joints
flagged for it, and writes `body.rigged.glb` (skin and morph targets; the corrective table and the dual-quaternion joints in the
mesh's extras, since glTF carries no drivers) and `body.rigged.blend`. The canonical frame is +Y up; Blender's is +Z up:
canonical (x, y, z) is Blender (x, -z, y), as the glTF importer and exporter convert it.
"""

import json
import math
import re

import bpy
import numpy
from mathutils import Matrix, Vector, kdtree


MAX_VERTICES = 2_000_000
MAX_BONES = 512
MAX_SLOTS = 8
MAX_MODES = 64
HEAT_SCALE = 100.0
FILE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
BONE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}$")
DQ_GROUP = "dq_blend"


# ---- validation -----------------------------------------------------------------------------------------------------------------

def _number(value, name, low=-10000, high=10000):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if value < low or value > high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return float(value)


def _whole(value, name, low, high):
    number = _number(value, name, low, high)
    if number != int(number):
        raise ValueError(f"{name} must be a whole number")
    return int(number)


def _vec(value, name):
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{name} must be three numbers")
    return [_number(item, name) for item in value]


def _file(value, name, extension):
    if not isinstance(value, str) or not FILE_NAME.match(value) or not value.lower().endswith(extension):
        raise ValueError(f"{name} must name an uploaded {extension} file")
    return value


def _bones(value):
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_BONES:
        raise ValueError(f"spec.bones must be a list of 1 to {MAX_BONES} bones")
    bones, seen = [], set()
    for index, bone in enumerate(value):
        name = f"spec.bones[{index}]"
        if not isinstance(bone, dict):
            raise ValueError(f"{name} must be an object")
        bone_id = bone.get("id")
        if not isinstance(bone_id, str) or not BONE_ID.match(bone_id) or bone_id == DQ_GROUP:
            raise ValueError(f"{name}.id must be 1-64 letters, digits, '_', '.', ':' or '-'")
        if bone_id in seen:
            raise ValueError(f"{name}.id {bone_id} is not unique")
        seen.add(bone_id)
        parent = bone.get("parent")
        if parent is not None and not isinstance(parent, str):
            raise ValueError(f"{name}.parent must be a bone id or null")
        head, tail = _vec(bone.get("head"), f"{name}.head"), _vec(bone.get("tail"), f"{name}.tail")
        if math.dist(head, tail) < 1e-6:
            raise ValueError(f"{name} has no length")
        frame = bone.get("frame")
        if frame is not None and (not isinstance(frame, list) or len(frame) != 9):
            raise ValueError(f"{name}.frame must be nine numbers (3x3 row-major)")
        bones.append({
            "id": bone_id, "parent": parent, "head": head, "tail": tail,
            "radius": _number(bone.get("radius", 0), f"{name}.radius", 0, 10),
            "frame": [_number(item, f"{name}.frame") for item in frame] if frame is not None else None,
        })
    for bone in bones:
        if bone["parent"] is not None and bone["parent"] not in seen:
            raise ValueError(f"spec.bones: {bone['id']}'s parent {bone['parent']} is not a bone")
    return bones


def _surface_spec(arguments):
    spec = arguments.get("spec")
    if not isinstance(spec, dict):
        raise ValueError("spec must be an object")
    uploads = arguments.get("uploads")
    if not isinstance(uploads, str) or not FILE_NAME.match(uploads):
        raise ValueError("uploads must name the job's upload folder")
    return spec, uploads, {
        "positions": _file(spec.get("positions"), "spec.positions", ".f32"),
        "indices": _file(spec.get("indices"), "spec.indices", ".u32"),
        "bones": _bones(spec.get("bones")),
    }


# ---- the scene ------------------------------------------------------------------------------------------------------------------

def _blender(vector):
    # canonical (Y up) -> Blender (Z up)
    return Vector((vector[0], -vector[2], vector[1]))


def _read(context, uploads, name, dtype, extension):
    path = context.resolve_input(f"uploads/{uploads}/{name}", {extension})
    return numpy.fromfile(path, dtype=dtype)


def _surface(context, uploads, spec, scale=1.0):
    positions = _read(context, uploads, spec["positions"], "<f4", ".f32")
    indices = _read(context, uploads, spec["indices"], "<u4", ".u32")
    if positions.size % 3 or not 3 <= positions.size // 3 <= MAX_VERTICES:
        raise ValueError("spec.positions must hold xyz triples of a mesh")
    if indices.size % 3 or indices.size == 0:
        raise ValueError("spec.indices must hold triangles")
    vertices = positions.size // 3
    if not numpy.all(numpy.isfinite(positions)):
        raise ValueError("spec.positions holds a non-finite number")
    if int(indices.max()) >= vertices:
        raise ValueError("spec.indices refers past the last vertex")
    canonical = positions.reshape(-1, 3).astype(numpy.float64) * float(scale)
    blender = numpy.stack([canonical[:, 0], -canonical[:, 2], canonical[:, 1]], axis=1)
    mesh = bpy.data.meshes.new("Body")
    mesh.from_pydata(blender.tolist(), [], indices.reshape(-1, 3).tolist())
    mesh.validate(clean_customdata=False)
    if len(mesh.vertices) != vertices:
        raise RuntimeError("Blender changed the surface's vertex count")
    body = bpy.data.objects.new("Body", mesh)
    bpy.context.scene.collection.objects.link(body)
    return body, vertices


def _armature(bones, scale=1.0):
    data = bpy.data.armatures.new("Rig")
    rig = bpy.data.objects.new("Rig", data)
    bpy.context.scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    made = {}
    for bone in bones:
        edit = data.edit_bones.new(bone["id"])
        edit.head = _blender(bone["head"]) * float(scale)
        edit.tail = _blender(bone["tail"]) * float(scale)
        edit.use_deform = True
        if bone["frame"] is not None:
            # the frame's z column (row-major 3x3, columns x, y along the bone, z) sets the roll
            f = bone["frame"]
            edit.align_roll(_blender([f[2], f[5], f[8]]))
        made[bone["id"]] = edit
    for bone in bones:
        if bone["parent"] is not None:
            made[bone["id"]].parent = made[bone["parent"]]
            made[bone["id"]].use_connect = False
    bpy.ops.object.mode_set(mode="OBJECT")
    return rig


def _write(context, job_dir, name, array, extension):
    with context.atomic_output(f"{job_dir}/{name}", {extension}) as temporary:
        array.tofile(temporary)
    return name


def _listed(context, job_dir, names, mime):
    return [{"name": f"{job_dir}/{name}", "mime": mime, "size": (context.workspace / job_dir / name).stat().st_size} for name in names]


# ---- bone heat ------------------------------------------------------------------------------------------------------------------

def _heat_weights(body, bones, slots):
    """The `slots` largest weights of each vertex over the bones' groups, normalised; bone indices in the spec's order."""
    index_of = {bone["id"]: i for i, bone in enumerate(bones)}
    group_bone = {group.index: index_of[group.name] for group in body.vertex_groups if group.name in index_of}
    count = len(body.data.vertices)
    joints = numpy.zeros((count, slots), dtype="<u2")
    weights = numpy.zeros((count, slots), dtype="<f4")
    missing = []
    weighted = []
    for vertex in body.data.vertices:
        pairs = sorted(((g.weight, group_bone[g.group]) for g in vertex.groups if g.group in group_bone and g.weight > 0), key=lambda p: (-p[0], p[1]))[:slots]
        total = sum(weight for weight, _bone in pairs)
        if total <= 0:
            missing.append(vertex.index)
            continue
        weighted.append(vertex.index)
        for slot, (weight, bone) in enumerate(pairs):
            joints[vertex.index, slot] = bone
            weights[vertex.index, slot] = weight / total
    if missing and weighted:
        neighbors = [[] for _ in range(count)]
        for edge in body.data.edges:
            a, b = edge.vertices[0], edge.vertices[1]
            neighbors[a].append(b)
            neighbors[b].append(a)
        unweighted = set(missing)
        while unweighted:
            filled = {}
            for v in unweighted:
                sources = [n for n in neighbors[v] if n not in unweighted]
                if not sources:
                    continue
                accum = {}
                for n in sources:
                    for slot in range(slots):
                        w = float(weights[n, slot])
                        if w > 0:
                            b = int(joints[n, slot])
                            accum[b] = accum.get(b, 0.0) + w
                pairs = sorted(((w, b) for b, w in accum.items() if w > 0), key=lambda p: (-p[0], p[1]))[:slots]
                total = sum(w for w, _b in pairs)
                if total > 0:
                    filled[v] = [(b, w / total) for w, b in pairs]
            if not filled:
                break
            for v, pairs in filled.items():
                for slot, (b, w) in enumerate(pairs):
                    joints[v, slot] = b
                    weights[v, slot] = w
                unweighted.remove(v)
        if unweighted:
            tree = kdtree.KDTree(len(weighted))
            for i, v in enumerate(weighted):
                tree.insert(body.data.vertices[v].co, v)
            tree.balance()
            for v in unweighted:
                _co, nearest, _dist = tree.find(body.data.vertices[v].co)
                joints[v] = joints[nearest]
                weights[v] = weights[nearest]
        missing = []
    return joints, weights, len(missing)


def bone_heat(context, arguments):
    spec, uploads, clean = _surface_spec(arguments)
    slots = _whole(spec.get("slots", 4), "spec.slots", 1, MAX_SLOTS)
    job_dir = f"jobs/{context.job_id}"

    context.progress(0.05, "Building the surface and the armature")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    body, vertices = _surface(context, uploads, clean, scale=HEAT_SCALE)
    rig = _armature(clean["bones"], scale=HEAT_SCALE)

    context.progress(0.2, "Bone heat")
    bpy.ops.object.select_all(action="DESELECT")
    body.select_set(True)
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    context.check_cancelled()

    context.progress(0.85, "Reading the weights")
    joints, weights, unweighted = _heat_weights(body, clean["bones"], slots)
    empty = [bone["id"] for i, bone in enumerate(clean["bones"]) if not numpy.any((joints == i) & (weights > 0))]
    names = [_write(context, job_dir, "heat.joint.u16", joints, ".u16"), _write(context, job_dir, "heat.weight.f32", weights, ".f32")]
    context.progress(1.0, "Bone heat done")
    return {
        "vertices": vertices, "slots": slots, "unweighted": unweighted, "emptyBones": empty,
        "joint": {"file": names[0], "dtype": "u16", "shape": [vertices, slots]},
        "weight": {"file": names[1], "dtype": "f32", "shape": [vertices, slots]},
        "files": _listed(context, job_dir, names, "application/octet-stream"),
    }


# ---- the rigged export ----------------------------------------------------------------------------------------------------------

def _correctives(spec, bones, vertices):
    value = spec.get("correctives", [])
    if not isinstance(value, list):
        raise ValueError("spec.correctives must be a list")
    ids = {bone["id"] for bone in bones}
    out = []
    for index, item in enumerate(value):
        name = f"spec.correctives[{index}]"
        if not isinstance(item, dict) or item.get("joint") not in ids:
            raise ValueError(f"{name}.joint must be a bone id")
        modes = _whole(item.get("modes"), f"{name}.modes", 1, MAX_MODES)
        poses = item.get("poses")
        if not isinstance(poses, list) or not poses:
            raise ValueError(f"{name}.poses must be a non-empty list")
        clean_poses = []
        for p, pose in enumerate(poses):
            label = f"{name}.poses[{p}]"
            if not isinstance(pose, dict):
                raise ValueError(f"{label} must be an object")
            coefficients = pose.get("coefficients")
            if not isinstance(coefficients, list) or len(coefficients) != modes:
                raise ValueError(f"{label}.coefficients must hold {modes} numbers")
            degrees = _number(pose.get("degrees"), f"{label}.degrees", -360, 360)
            if abs(degrees) < 1e-6:
                raise ValueError(f"{label}.degrees must not be zero")
            clean_poses.append({
                "id": str(pose.get("id", p)), "axis": _vec(pose.get("axis"), f"{label}.axis"), "degrees": degrees,
                "coefficients": [_number(c, f"{label}.coefficients", -1e6, 1e6) for c in coefficients],
            })
        out.append({"joint": item["joint"], "kind": str(item.get("kind", "")), "modes": modes, "basis": _file(item.get("basis"), f"{name}.basis", ".f32"), "poses": clean_poses})
    return out


def _assign(body, bones, joints, weights):
    groups = [body.vertex_groups.new(name=bone["id"]) for bone in bones]
    slots = joints.shape[1]
    for v in range(joints.shape[0]):
        for s in range(slots):
            weight = float(weights[v, s])
            if weight > 0:
                bone = int(joints[v, s])
                if bone >= len(groups):
                    raise ValueError(f"The weights name bone {bone}, past the last bone")
                groups[bone].add([v], weight, "REPLACE")


def _dq_blend(body, bones, joints, weights, dq):
    """A vertex group with each vertex's weight on the flagged joints and their parents: where dual quaternions take over."""
    flagged = {i for i, bone in enumerate(bones) if bone["id"] in dq}
    flagged |= {i for i, bone in enumerate(bones) for j in list(flagged) if bones[j]["parent"] == bone["id"]}
    group = body.vertex_groups.new(name=DQ_GROUP)
    for v in range(joints.shape[0]):
        share = sum(float(weights[v, s]) for s in range(joints.shape[1]) if int(joints[v, s]) in flagged)
        if share > 0:
            group.add([v], min(1.0, share), "REPLACE")


def _shape_keys(context, uploads, body, rig, correctives, vertices):
    body.shape_key_add(name="Basis", from_mix=False)
    rest = numpy.empty(vertices * 3, dtype=numpy.float32)
    body.data.vertices.foreach_get("co", rest)
    names = []
    for item in correctives:
        basis = _read(context, uploads, item["basis"], "<f4", ".f32")
        if basis.size != item["modes"] * vertices * 3:
            raise ValueError(f"The corrective basis of {item['joint']} holds {basis.size} values, not {item['modes']} modes x {vertices} vertices x 3")
        basis = basis.reshape(item["modes"], vertices, 3).astype(numpy.float64)
        for m in range(item["modes"]):
            mode = basis[m]
            moved = rest.reshape(-1, 3) + numpy.stack([mode[:, 0], -mode[:, 2], mode[:, 1]], axis=1)
            key = body.shape_key_add(name=f"corrective.{item['joint']}.{m}", from_mix=False)
            key.data.foreach_set("co", moved.astype(numpy.float32).reshape(-1))
            key.slider_min, key.slider_max = -10.0, 10.0
            _drive(key, rig, item, m)
            names.append(key.name)
    return names


def _drive(key, rig, item, mode):
    """value = sum over the joint's poses of coefficient x clamp(turn toward the pose / the pose's angle, 0, 1)."""
    driver = key.driver_add("value").driver
    driver.type = "SCRIPTED"
    for axis, channel in (("x", "ROT_X"), ("y", "ROT_Y"), ("z", "ROT_Z")):
        variable = driver.variables.new()
        variable.name = axis
        variable.type = "TRANSFORMS"
        target = variable.targets[0]
        target.id = rig
        target.bone_target = item["joint"]
        target.transform_type = channel
        target.rotation_mode = "SWING_TWIST_Y"
        target.transform_space = "LOCAL_SPACE"
    terms = []
    for pose in item["poses"]:
        a = pose["axis"]
        theta = math.radians(pose["degrees"])
        # a pose's local axis and signed angle; turning past it saturates at 1
        terms.append(f"{pose['coefficients'][mode]:.9g}*max(0,min(1,({a[0]:.9g}*x+{a[1]:.9g}*y+{a[2]:.9g}*z)/{theta:.9g}))")
    driver.expression = "+".join(terms) or "0"


def export_rigged(context, arguments):
    spec, uploads, clean = _surface_spec(arguments)
    job_dir = f"jobs/{context.job_id}"
    joint_file = _file(spec.get("joint"), "spec.joint", ".u16")
    weight_file = _file(spec.get("weight"), "spec.weight", ".f32")
    slots = _whole(spec.get("slots"), "spec.slots", 1, MAX_SLOTS)
    dq = spec.get("dq", [])
    if not isinstance(dq, list) or any(item not in {bone["id"] for bone in clean["bones"]} for item in dq):
        raise ValueError("spec.dq must list bone ids")

    context.progress(0.05, "Building the surface and the armature")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    body, vertices = _surface(context, uploads, clean)
    correctives = _correctives(spec, clean["bones"], vertices)
    joints = _read(context, uploads, joint_file, "<u2", ".u16")
    weights = _read(context, uploads, weight_file, "<f4", ".f32")
    if joints.size != vertices * slots or weights.size != vertices * slots:
        raise ValueError(f"The skin weights must hold {vertices} vertices x {slots} slots")
    joints, weights = joints.reshape(vertices, slots), weights.reshape(vertices, slots)
    if not numpy.all(numpy.isfinite(weights)) or numpy.any(weights < 0):
        raise ValueError("The skin weights must be finite and not negative")
    rig = _armature(clean["bones"])

    context.progress(0.3, "Skinning")
    _assign(body, clean["bones"], joints, weights)
    body.parent = rig
    linear = body.modifiers.new("Skin", "ARMATURE")
    linear.object = rig
    linear.use_vertex_groups = True
    if dq:
        _dq_blend(body, clean["bones"], joints, weights, set(dq))
        dual = body.modifiers.new("Skin DQ", "ARMATURE")
        dual.object = rig
        dual.use_vertex_groups = True
        dual.use_deform_preserve_volume = True
        dual.use_multi_modifier = True
        dual.vertex_group = DQ_GROUP
    context.check_cancelled()

    context.progress(0.5, "Pose correctives")
    keys = _shape_keys(context, uploads, body, rig, correctives, vertices) if correctives else []
    table = [{"joint": c["joint"], "kind": c["kind"], "modes": c["modes"], "poses": c["poses"]} for c in correctives]
    body["aistudio_correctives"] = json.dumps(table, separators=(",", ":"))
    body["aistudio_dq"] = json.dumps(list(dq))
    bpy.context.view_layer.update()
    context.check_cancelled()

    context.progress(0.7, "Exporting")
    with context.atomic_output(f"{job_dir}/body.rigged.glb", {".glb"}) as temporary:
        bpy.ops.export_scene.gltf(
            filepath=str(temporary), export_format="GLB", use_selection=False, export_skins=True, export_morph=True,
            export_extras=True, export_animations=False, export_apply=False, export_yup=True,
        )
    with context.atomic_output(f"{job_dir}/body.rigged.blend", {".blend"}) as temporary:
        bpy.ops.wm.save_as_mainfile(filepath=str(temporary), copy=True, check_existing=False)
    context.progress(1.0, "Rigged character exported")
    files = _listed(context, job_dir, ["body.rigged.glb"], "model/gltf-binary") + _listed(context, job_dir, ["body.rigged.blend"], "application/x-blender")
    return {"vertices": vertices, "bones": len(clean["bones"]), "shapeKeys": keys, "dq": list(dq), "files": files}
