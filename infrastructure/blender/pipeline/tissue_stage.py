"""The active-tissue export of the tissue stage (3d-implementation.md §11 S12, §13.4).

`export_tissue` opens the rigged body (`body.rigged.blend` from the weights stage, or the face body as .blend or .glb) and puts the
tissue stage's per-joint bases on it. Each joint's basis is three raw little-endian f32 files over the surface's vertices in the
canonical frame: `<joint>.modes.f32` (k, V, 3), an optional `<joint>.mean.f32` (V, 3) and `<joint>.coeff.f32` (states, k), its states
angle-major over `angles` (degrees about the joint's world `axis`) and, within an angle, rest then each compartment alone at 0.5
and at 1. `rest.f32` is the surface the modes index; every body vertex takes the displacement of its nearest rest vertex (within
`MAP_TOLERANCE`), so a body whose importer split or reordered vertices still carries them, and one too unlike the surface is refused.

Each mode becomes a shape key (`tissue.<joint>.<m>`, the mode times its largest coefficient, so the key runs within ±1) and a
mean one more key held at 1. The tissue stage sends bind-pose offsets (added under the armature), PCA'd without a mean. A key's value is the coefficient table read at the joint's angle and its compartments' activations:
per angle the rest coefficient r and, per compartment, a quadratic l·a + q·a² through the 0.5 and 1 samples; r, l and q are custom
properties of the armature's data, each driven by the bone's turn about the axis through a linear F-curve over the angles, and
the key's own driver is `r + Σ a_c·(l_c + a_c·q_c)` with `a_c` the rig's custom property `tissue.<joint>.<c>` (0 to 1; clips
animate it). glTF carries no drivers, so the morph targets travel with the table (`aistudio_tissue`) and the jiggle (each soft
region's lowest modes: frequency, damping ratio, amplitude; `aistudio_jiggle`) in the body's extras; the .blend keeps the drivers.
The canonical frame is +Y up; Blender's is +Z up: canonical (x, y, z) is Blender (x, -z, y).
"""

import json
import math
import re

import bpy
import numpy
from mathutils import Vector
from mathutils.kdtree import KDTree


MAX_JOINTS = 128
MAX_MODES = 64
MAX_ANGLES = 64
MAX_REGIONS = 64
ACTIVATIONS = (0.5, 1.0)
# A body vertex farther than this from every rest vertex carries no tissue; fewer than MIN_MAPPED of them mapped is refused.
MAP_TOLERANCE = 0.001
MIN_MAPPED = 0.99
FILE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
BONE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}$")
REGION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


# ---- validation -----------------------------------------------------------------------------------------------------------------

def _number(value, name, low=-1e6, high=1e6):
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


def _file(value, name, extensions):
    if not isinstance(value, str) or not FILE_NAME.match(value) or not value.lower().endswith(extensions):
        raise ValueError(f"{name} must name an uploaded {' or '.join(extensions)} file")
    return value


def _vec(value, name):
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{name} must be three numbers")
    vector = [_number(item, name) for item in value]
    if math.hypot(*vector) < 1e-9:
        raise ValueError(f"{name} must not be zero")
    return vector


def _joint(value, index):
    name = f"spec.joints[{index}]"
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    joint_id = value.get("id")
    if not isinstance(joint_id, str) or not BONE_ID.match(joint_id):
        raise ValueError(f"{name}.id must be a bone id")
    angles = value.get("angles")
    if not isinstance(angles, list) or not 2 <= len(angles) <= MAX_ANGLES:
        raise ValueError(f"{name}.angles must be 2 to {MAX_ANGLES} degrees")
    angles = [_number(a, f"{name}.angles", -360, 360) for a in angles]
    if any(b <= a for a, b in zip(angles, angles[1:])):
        raise ValueError(f"{name}.angles must rise")
    compartments = value.get("compartments")
    if compartments not in (2, 4):
        raise ValueError(f"{name}.compartments must be 2 or 4")
    states = _whole(value.get("states"), f"{name}.states", 1, 100000)
    if states != len(angles) * (1 + compartments * len(ACTIVATIONS)):
        raise ValueError(f"{name}.states must be {len(angles)} angles x {1 + compartments * len(ACTIVATIONS)} activation states")
    return {
        "id": joint_id, "axis": _vec(value.get("axis"), f"{name}.axis"), "angles": angles, "compartments": compartments,
        "k": _whole(value.get("k"), f"{name}.k", 1, MAX_MODES), "states": states,
        "modes": _file(value.get("modes"), f"{name}.modes", (".f32",)),
        "mean": _file(value["mean"], f"{name}.mean", (".f32",)) if value.get("mean") is not None else None,
        "coeff": _file(value.get("coeff"), f"{name}.coeff", (".f32",)),
    }


def _jiggle(value):
    if not isinstance(value, list) or len(value) > MAX_REGIONS:
        raise ValueError(f"spec.jiggle must be a list of at most {MAX_REGIONS} regions")
    out = []
    for index, region in enumerate(value):
        name = f"spec.jiggle[{index}]"
        if not isinstance(region, dict) or not isinstance(region.get("region"), str) or not REGION.match(region["region"]):
            raise ValueError(f"{name}.region must be a region name")
        modes = region.get("modes")
        if not isinstance(modes, list) or len(modes) > MAX_MODES:
            raise ValueError(f"{name}.modes must be a list")
        clean = []
        for m, mode in enumerate(modes):
            label = f"{name}.modes[{m}]"
            if not isinstance(mode, dict):
                raise ValueError(f"{label} must be an object")
            clean.append({
                "hz": _number(mode.get("hz"), f"{label}.hz", 1e-6, 1000), "damping": _number(mode.get("damping"), f"{label}.damping", 1e-9, 100),
                "amplitude": _number(mode.get("amplitude"), f"{label}.amplitude", 0, 100),
            })
        out.append({"region": region["region"], "modes": clean})
    return out


def _validate(arguments):
    spec = arguments.get("spec")
    if not isinstance(spec, dict):
        raise ValueError("spec must be an object")
    uploads = arguments.get("uploads")
    if not isinstance(uploads, str) or not FILE_NAME.match(uploads):
        raise ValueError("uploads must name the job's upload folder")
    joints = spec.get("joints")
    if not isinstance(joints, list) or not 1 <= len(joints) <= MAX_JOINTS:
        raise ValueError(f"spec.joints must be a list of 1 to {MAX_JOINTS} joints")
    clean = [_joint(joint, index) for index, joint in enumerate(joints)]
    if len({joint["id"] for joint in clean}) != len(clean):
        raise ValueError("spec.joints ids must be unique")
    fibre = spec.get("fibre", "axis")
    if fibre not in ("axis", "geodesic"):
        raise ValueError("spec.fibre must be 'axis' or 'geodesic'")
    return {
        "uploads": uploads, "body": _file(spec.get("body"), "spec.body", (".blend", ".glb")), "rest": _file(spec.get("rest"), "spec.rest", (".f32",)),
        "joints": clean, "jiggle": _jiggle(spec.get("jiggle", [])), "fibre": fibre,
    }


# ---- the scene ------------------------------------------------------------------------------------------------------------------

def _blender(vector):
    # canonical (Y up) -> Blender (Z up)
    return Vector((vector[0], -vector[2], vector[1]))


def _to_blender(array):
    return numpy.stack([array[..., 0], -array[..., 2], array[..., 1]], axis=-1)


def _read(context, uploads, name, size=None):
    values = numpy.fromfile(context.resolve_input(f"uploads/{uploads}/{name}", {".f32"}), dtype="<f4")
    if size is not None and values.size != size:
        raise ValueError(f"{name} holds {values.size} values, not {size}")
    if not numpy.all(numpy.isfinite(values)):
        raise ValueError(f"{name} holds a non-finite number")
    return values.astype(numpy.float64)


def _load(path):
    if path.suffix.lower() == ".blend":
        bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=str(path))
    rigs = [obj for obj in bpy.context.scene.objects if obj.type == "ARMATURE"]
    if not rigs:
        raise ValueError("spec.body holds no armature")
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not meshes:
        raise ValueError("spec.body holds no mesh")
    named = [obj for obj in meshes if obj.name == "Body"]
    body = named[0] if named else max(meshes, key=lambda obj: len(obj.data.vertices))
    rig = next((m.object for m in body.modifiers if m.type == "ARMATURE" and m.object), None) or rigs[0]
    return body, rig


def _mapping(body, rest_blender):
    """Each body vertex's nearest rest vertex (-1 beyond MAP_TOLERANCE), from the body's rest positions in world space."""
    tree = KDTree(len(rest_blender))
    for index, point in enumerate(rest_blender):
        tree.insert(point, index)
    tree.balance()
    matrix = body.matrix_world
    out = numpy.full(len(body.data.vertices), -1, dtype=numpy.int64)
    for vertex in body.data.vertices:
        _co, index, dist = tree.find(matrix @ vertex.co)
        if index is not None and dist <= MAP_TOLERANCE:
            out[vertex.index] = index
    return out


def _bone_axis(rig, bone_name, axis):
    """The joint's world axis in the bone's rest frame (what its SWING_TWIST_Y channels turn about)."""
    bone = rig.data.bones.get(bone_name)
    if bone is None:
        raise ValueError(f"The body has no bone {bone_name}")
    rest = rig.matrix_world.to_3x3() @ bone.matrix_local.to_3x3()
    local = rest.inverted() @ _blender(axis)
    return local.normalized()


def _activation(rig, joint, compartment):
    name = f"tissue.{joint}.{compartment}"
    rig[name] = 0.0
    rig.id_properties_ui(name).update(min=0.0, max=1.0, soft_min=0.0, soft_max=1.0, description="Muscle activation of this compartment")
    return name


def _angle_curve(host, rig, joint, axis, name, angles, values):
    """host[name] driven by the bone's turn about `axis`, read through a linear F-curve over the angles (radians)."""
    host[name] = float(values[0])
    curve = host.driver_add(f'["{name}"]')
    for modifier in list(curve.modifiers):
        curve.modifiers.remove(modifier)
    driver = curve.driver
    driver.type = "SCRIPTED"
    for letter, channel in (("x", "ROT_X"), ("y", "ROT_Y"), ("z", "ROT_Z")):
        variable = driver.variables.new()
        variable.name = letter
        variable.type = "TRANSFORMS"
        target = variable.targets[0]
        target.id = rig
        target.bone_target = joint
        target.transform_type = channel
        target.rotation_mode = "SWING_TWIST_Y"
        target.transform_space = "LOCAL_SPACE"
    driver.expression = f"{axis[0]:.9g}*x+{axis[1]:.9g}*y+{axis[2]:.9g}*z"
    curve.keyframe_points.add(len(angles))
    for point, angle, value in zip(curve.keyframe_points, angles, values):
        point.co = (math.radians(angle), float(value))
        point.interpolation = "LINEAR"
    curve.extrapolation = "CONSTANT"
    curve.update()


def _key_driver(key, host, rig, terms):
    """key.value = r + Σ a_c·(l_c + a_c·q_c)."""
    driver = key.driver_add("value").driver
    driver.type = "SCRIPTED"

    def prop(letter, owner, kind, name):
        variable = driver.variables.new()
        variable.name = letter
        variable.type = "SINGLE_PROP"
        target = variable.targets[0]
        target.id_type = kind
        target.id = owner
        target.data_path = f'["{name}"]'

    prop("r", host, "ARMATURE", terms["r"])
    parts = ["r"]
    for c, (activation, linear, quadratic) in enumerate(terms["compartments"]):
        prop(f"a{c}", rig, "OBJECT", activation)
        prop(f"l{c}", host, "ARMATURE", linear)
        prop(f"q{c}", host, "ARMATURE", quadratic)
        parts.append(f"a{c}*(l{c}+a{c}*q{c})")
    driver.expression = "+".join(parts)


def _tables(coeff, joint, scales):
    """Per mode, the rest coefficient and each compartment's l and q at every angle, each divided by the mode's scale."""
    per_angle = 1 + joint["compartments"] * len(ACTIVATIONS)
    rows = coeff.reshape(len(joint["angles"]), per_angle, joint["k"])
    rest = rows[:, 0, :]
    out = {"r": rest / scales, "l": [], "q": []}
    for c in range(joint["compartments"]):
        half = rows[:, 1 + c * 2, :] - rest
        full = rows[:, 2 + c * 2, :] - rest
        out["l"].append((4 * half - full) / scales)
        out["q"].append((2 * full - 4 * half) / scales)
    return out


def export_tissue(context, arguments):
    spec = _validate(arguments)
    job_dir = f"jobs/{context.job_id}"
    uploads = spec["uploads"]

    context.progress(0.03, "Loading the rigged body")
    body_path = context.resolve_input(f"uploads/{uploads}/{spec['body']}", {".blend", ".glb"})
    rest = _read(context, uploads, spec["rest"])
    if rest.size % 3 or rest.size == 0:
        raise ValueError("spec.rest must hold xyz triples")
    rest_vertices = rest.size // 3
    rest_blender = _to_blender(rest.reshape(-1, 3))
    body, rig = _load(body_path)
    for joint in spec["joints"]:
        if rig.data.bones.get(joint["id"]) is None:
            raise ValueError(f"The body has no bone {joint['id']}")

    context.progress(0.1, "Matching the body to the surface")
    mapping = _mapping(body, rest_blender)
    mapped = int(numpy.count_nonzero(mapping >= 0))
    vertices = len(body.data.vertices)
    if mapped < MIN_MAPPED * vertices:
        raise ValueError(f"Only {mapped} of the body's {vertices} vertices lie on the tissue surface")
    hit = mapping >= 0
    inverse = numpy.array(body.matrix_world.to_3x3().inverted(), dtype=numpy.float64)

    if body.data.shape_keys is None:
        body.shape_key_add(name="Basis", from_mix=False)
    keys = body.data.shape_keys
    # the angle tables live on the armature's data: a driver reading properties of its own shape-key datablock is left invalid
    host = rig.data
    basis = numpy.empty(vertices * 3, dtype=numpy.float32)
    keys.reference_key.data.foreach_get("co", basis)
    basis = basis.reshape(-1, 3).astype(numpy.float64)

    def displacement(field):
        """A (V_rest, 3) canonical field on the body's vertices, in its object space."""
        moved = numpy.zeros((vertices, 3))
        moved[hit] = _to_blender(field[mapping[hit]])
        return moved @ inverse.T

    def add_key(name, field):
        key = body.shape_key_add(name=name, from_mix=False)
        key.data.foreach_set("co", (basis + displacement(field)).astype(numpy.float32).reshape(-1))
        key.slider_min, key.slider_max = -10.0, 10.0
        return key

    names, table, activations = [], [], []
    for index, joint in enumerate(spec["joints"]):
        context.progress(0.15 + 0.6 * index / len(spec["joints"]), f"Tissue of {joint['id']}")
        k, n = joint["k"], rest_vertices
        modes = _read(context, uploads, joint["modes"], k * n * 3).reshape(k, n, 3)
        mean = _read(context, uploads, joint["mean"], n * 3).reshape(n, 3) if joint["mean"] else None
        coeff = _read(context, uploads, joint["coeff"], joint["states"] * k)
        scales = numpy.maximum(numpy.abs(coeff.reshape(joint["states"], k)).max(axis=0), 1e-9)
        tables = _tables(coeff, joint, scales)
        axis = _bone_axis(rig, joint["id"], joint["axis"])
        props = [_activation(rig, joint["id"], c) for c in range(joint["compartments"])]
        activations.extend(props)

        mean_key = add_key(f"tissue.{joint['id']}.mean", mean) if mean is not None else None
        if mean_key is not None:
            mean_key.value = 1.0
            names.append(mean_key.name)
        for m in range(k):
            key = add_key(f"tissue.{joint['id']}.{m}", modes[m] * scales[m])
            base = f"tissue.{joint['id']}.{m}"
            _angle_curve(host, rig, joint["id"], axis, f"{base}.r", joint["angles"], tables["r"][:, m])
            compartments = []
            for c in range(joint["compartments"]):
                _angle_curve(host, rig, joint["id"], axis, f"{base}.l{c}", joint["angles"], tables["l"][c][:, m])
                _angle_curve(host, rig, joint["id"], axis, f"{base}.q{c}", joint["angles"], tables["q"][c][:, m])
                compartments.append((props[c], f"{base}.l{c}", f"{base}.q{c}"))
            _key_driver(key, host, rig, {"r": f"{base}.r", "compartments": compartments})
            names.append(key.name)
        table.append({
            "joint": joint["id"], "axis": joint["axis"], "angles": joint["angles"], "compartments": joint["compartments"],
            "activations": list(ACTIVATIONS), "k": k, "scales": [float(s) for s in scales], "mean": mean_key.name if mean_key else None,
            "modes": [f"tissue.{joint['id']}.{m}" for m in range(k)], "activation": props,
            "coefficients": [[float(v) for v in row] for row in coeff.reshape(joint["states"], k)],
        })
        context.check_cancelled()

    body["aistudio_tissue"] = json.dumps({"fibre": spec["fibre"], "joints": table}, separators=(",", ":"))
    body["aistudio_jiggle"] = json.dumps(spec["jiggle"], separators=(",", ":"))

    context.progress(0.8, "Exporting")
    with context.atomic_output(f"{job_dir}/body.tissue.glb", {".glb"}) as temporary:
        bpy.ops.export_scene.gltf(
            filepath=str(temporary), export_format="GLB", use_selection=False, export_skins=True, export_morph=True,
            export_extras=True, export_animations=False, export_apply=False, export_yup=True,
        )
    with context.atomic_output(f"{job_dir}/body.tissue.blend", {".blend"}) as temporary:
        bpy.ops.wm.save_as_mainfile(filepath=str(temporary), copy=True, check_existing=False)
    context.progress(1.0, "Tissue exported")
    files = [
        {"name": f"{job_dir}/{name}", "mime": mime, "size": (context.workspace / job_dir / name).stat().st_size}
        for name, mime in (("body.tissue.glb", "model/gltf-binary"), ("body.tissue.blend", "application/x-blender"))
    ]
    return {"vertices": vertices, "mapped": mapped, "shapeKeys": names, "activations": activations, "regions": len(spec["jiggle"]), "files": files}
