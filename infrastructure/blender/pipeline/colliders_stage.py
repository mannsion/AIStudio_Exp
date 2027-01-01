"""The ragdoll of the colliders stage (3d-implementation.md §11 S15).

`build_ragdoll` reads the stage's spec (`ragdoll.json`, uploaded: `RagdollSpec` in the app's domain/build/colliders.ts), builds one
capsule rigid body per body (the bone's head to tail, caps inside, at the bone's radius and mass), one generic Bullet constraint per
joint at the child bone's head with its stored limit, contact filters for bodies that touch at rest with no joint between them, and
a passive ground just under the lowest capsule. It then drops the ragdoll from standing and measures every frame: whether every
transform stayed finite, the fastest body centre, the deepest capsule below the ground and when the last body came to rest. It
returns those numbers and saves the scene as `ragdoll.blend` (the stored limits on each joint as custom properties).

Limits: the spec gives each joint its Blender box (`toEulerBox`: bone-local x the reference side, y along the bone, z = x × y).
Bullet's generic constraint reads its relative rotation as Euler XYZ with the middle angle within ±90°, and a twist may reach 90°;
so the constraint frame is (x, z, -y): Bullet X takes the box's x, Y the box's z (clamped to ±89°, the joint reported), Z the
twist about -y. As in physics/ragdoll.py, Bullet measures the negative of the child-relative-to-parent rotation, so each range is
negated and reversed. The canonical frame is +Y up; Blender's is +Z up: canonical (x, y, z) is Blender (x, -z, y).
"""

import json
import math
import re

import bpy
from mathutils import Matrix, Vector


MAX_BODIES = 256
FILE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
BODY_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}$")
MIDDLE_LIMIT = 89.0
TEST_BOUNDS = {
    "seconds": (1, 20), "fps": (24, 240), "substeps": (1, 200), "iterations": (1, 1000), "settleSpeed": (0.001, 10),
    "clearance": (0, 1), "friction": (0, 10), "restitution": (0, 1), "linearDamping": (0, 1), "angularDamping": (0, 1), "margin": (0, 0.1),
}


# ---- validation -----------------------------------------------------------------------------------------------------------------

def _number(value, name, low=-10000, high=10000):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if value < low or value > high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return float(value)


def _vec(value, name):
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{name} must be three numbers")
    return [_number(item, name) for item in value]


def _id(value, name):
    if not isinstance(value, str) or not BODY_ID.match(value):
        raise ValueError(f"{name} must be 1-64 letters, digits, '_', '.', ':' or '-'")
    return value


def _range(value, name, low=-180, high=180):
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{name} must be two numbers")
    lo, hi = (_number(item, name, low, high) for item in value)
    if lo > hi:
        raise ValueError(f"{name} must run from low to high")
    return lo, hi


def _spec(context, arguments):
    spec = arguments.get("spec")
    if not isinstance(spec, dict):
        raise ValueError("spec must be an object")
    uploads = arguments.get("uploads")
    if not isinstance(uploads, str) or not FILE_NAME.match(uploads):
        raise ValueError("uploads must name the job's upload folder")
    name = spec.get("ragdoll")
    if not isinstance(name, str) or not FILE_NAME.match(name) or not name.lower().endswith(".json"):
        raise ValueError("spec.ragdoll must name an uploaded .json file")
    path = context.resolve_input(f"uploads/{uploads}/{name}", {".json"})
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("The ragdoll spec must be an object")

    height = _number(data.get("heightM"), "heightM", 0.05, 100)
    raw = data.get("bodies")
    if not isinstance(raw, list) or not 1 <= len(raw) <= MAX_BODIES:
        raise ValueError(f"bodies must be a list of 1 to {MAX_BODIES} bodies")
    bodies = {}
    for index, body in enumerate(raw):
        label = f"bodies[{index}]"
        if not isinstance(body, dict):
            raise ValueError(f"{label} must be an object")
        body_id = _id(body.get("id"), f"{label}.id")
        if body_id in bodies:
            raise ValueError(f"{label}.id {body_id} is not unique")
        head, tail = _vec(body.get("head"), f"{label}.head"), _vec(body.get("tail"), f"{label}.tail")
        length = math.dist(head, tail)
        if length < 1e-4:
            raise ValueError(f"{label} has no length")
        radius = _number(body.get("radius"), f"{label}.radius", 1e-4, 10)
        if radius > length / 2 + 1e-9:
            raise ValueError(f"{label}.radius must be at most half its length")
        bodies[body_id] = {"id": body_id, "head": head, "tail": tail, "radius": radius, "mass": _number(body.get("mass"), f"{label}.mass", 1e-6, 10000)}

    raw = data.get("joints")
    if not isinstance(raw, list) or len(raw) > MAX_BODIES:
        raise ValueError("joints must be a list")
    joints = []
    for index, joint in enumerate(raw):
        label = f"joints[{index}]"
        if not isinstance(joint, dict):
            raise ValueError(f"{label} must be an object")
        parent, child = _id(joint.get("parent"), f"{label}.parent"), _id(joint.get("child"), f"{label}.child")
        if parent not in bodies or child not in bodies or parent == child:
            raise ValueError(f"{label} must join two different bodies")
        frame = joint.get("frame")
        if not isinstance(frame, list) or len(frame) != 9:
            raise ValueError(f"{label}.frame must be nine numbers (3x3 row-major)")
        box = joint.get("box")
        if not isinstance(box, dict):
            raise ValueError(f"{label}.box must be an object")
        limit = joint.get("limit")
        if not isinstance(limit, dict) or limit.get("type") not in {"hinge", "swing-twist", "fixed"}:
            raise ValueError(f"{label}.limit must be a stored limit")
        joints.append({
            "id": _id(joint.get("id"), f"{label}.id"), "parent": parent, "child": child,
            "anchor": _vec(joint.get("anchor"), f"{label}.anchor"),
            "frame": [_number(item, f"{label}.frame", -2, 2) for item in frame],
            "box": {axis: _range(box.get(axis), f"{label}.box.{axis}") for axis in "xyz"},
            "limit": limit,
        })

    filters = data.get("filters", [])
    if not isinstance(filters, list) or any(not isinstance(pair, list) or len(pair) != 2 or any(item not in bodies for item in pair) for pair in filters):
        raise ValueError("filters must be pairs of body ids")
    test = data.get("test")
    if not isinstance(test, dict):
        raise ValueError("test must be an object")
    settings = {key: _number(test.get(key), f"test.{key}", low, high) for key, (low, high) in TEST_BOUNDS.items()}
    for key in ("fps", "substeps", "iterations"):
        if settings[key] != int(settings[key]):
            raise ValueError(f"test.{key} must be a whole number")
        settings[key] = int(settings[key])
    return {"heightM": height, "bodies": bodies, "joints": joints, "filters": filters, "test": settings}


# ---- the scene ------------------------------------------------------------------------------------------------------------------

def _blender(vector):
    # canonical (Y up) -> Blender (Z up)
    return Vector((vector[0], -vector[2], vector[1]))


def _activate(obj):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def _capsule_mesh(name, length, radius, sides=16, cap_steps=4):
    # along local Z, caps inside the length: Blender's CAPSULE shape reads radius and height from these bounds
    vertices, faces = [], []
    half = max(length / 2 - radius, 0)
    for hemisphere in (-1, 1):
        for step in range(cap_steps + 1):
            if hemisphere < 0:
                step = cap_steps - step
            theta = step / cap_steps * math.pi / 2
            z = hemisphere * (half + radius * math.sin(theta))
            ring = max(radius * math.cos(theta), radius * 0.015)
            for side in range(sides):
                angle = side / sides * math.tau
                vertices.append((ring * math.cos(angle), ring * math.sin(angle), z))
    rings = len(vertices) // sides
    for r in range(rings - 1):
        for s in range(sides):
            n = (s + 1) % sides
            faces.append((r * sides + s, r * sides + n, (r + 1) * sides + n, (r + 1) * sides + s))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    return mesh


def _body(collection, body, test):
    head, tail = _blender(body["head"]), _blender(body["tail"])
    axis = (tail - head).normalized()
    length = (tail - head).length
    obj = bpy.data.objects.new("Body." + body["id"], _capsule_mesh("Body." + body["id"], length, body["radius"]))
    collection.objects.link(obj)
    transform = Vector((0, 0, 1)).rotation_difference(axis).to_matrix().to_4x4()
    transform.translation = (head + tail) / 2
    obj.matrix_world = transform
    obj.display_type = "WIRE"
    _activate(obj)
    bpy.ops.rigidbody.object_add()
    rigid = obj.rigid_body
    rigid.type = "ACTIVE"
    rigid.collision_shape = "CAPSULE"
    rigid.mass = body["mass"]
    rigid.use_margin = True
    rigid.collision_margin = min(test["margin"], body["radius"] * 0.05)
    rigid.friction = test["friction"]
    rigid.restitution = test["restitution"]
    rigid.linear_damping = test["linearDamping"]
    rigid.angular_damping = test["angularDamping"]
    rigid.use_deactivation = False
    obj["aistudio_body"] = body["id"]
    obj["aistudio_radius"] = body["radius"]
    obj["aistudio_half_inner"] = max(length / 2 - body["radius"], 0)
    return obj


def _bullet_limits(box):
    """The box on Bullet's axes (X = box x, Y = box z clamped, Z = twist about -y), negated and reversed for Bullet's sign."""
    clamp = lambda value: max(-MIDDLE_LIMIT, min(MIDDLE_LIMIT, value))
    middle = (clamp(box["z"][0]), clamp(box["z"][1]))
    clamped = middle != tuple(box["z"])
    axes = {"x": box["x"], "y": middle, "z": (-box["y"][1], -box["y"][0])}
    return {axis: (-hi, -lo) for axis, (lo, hi) in axes.items()}, clamped


def _constraint(collection, joint, parent, child):
    f = joint["frame"]
    x, z = _blender([f[0], f[3], f[6]]).normalized(), _blender([f[2], f[5], f[8]]).normalized()
    rotation = Matrix((x, z, x.cross(z).normalized())).transposed().to_4x4()
    rotation.translation = _blender(joint["anchor"])
    obj = bpy.data.objects.new("Joint." + joint["id"], None)
    collection.objects.link(obj)
    obj.matrix_world = rotation
    obj.empty_display_type = "ARROWS"
    obj.empty_display_size = 0.025
    _activate(obj)
    bpy.ops.rigidbody.constraint_add()
    constraint = obj.rigid_body_constraint
    constraint.type = "GENERIC"
    constraint.enabled = True
    constraint.object1 = parent
    constraint.object2 = child
    constraint.disable_collisions = True
    constraint.use_breaking = False
    limits, clamped = _bullet_limits(joint["box"])
    for axis in "xyz":
        setattr(constraint, f"use_limit_lin_{axis}", True)
        setattr(constraint, f"limit_lin_{axis}_lower", 0)
        setattr(constraint, f"limit_lin_{axis}_upper", 0)
        setattr(constraint, f"use_limit_ang_{axis}", True)
        setattr(constraint, f"limit_ang_{axis}_lower", math.radians(limits[axis][0]))
        setattr(constraint, f"limit_ang_{axis}_upper", math.radians(limits[axis][1]))
    obj["aistudio_limit"] = json.dumps(joint["limit"], separators=(",", ":"))
    obj["aistudio_box_degrees"] = json.dumps({axis: list(joint["box"][axis]) for axis in "xyz"})
    obj["aistudio_bullet_degrees"] = json.dumps({axis: list(limits[axis]) for axis in "xyz"})
    obj["aistudio_axes"] = "bullet x = bone x (reference side), y = bone z, z = -bone y (twist)"
    return clamped


def _filter(collection, a, b):
    # a free generic constraint between two bodies only to switch their contacts off (physics/ragdoll.py `_exclude_overlap`)
    obj = bpy.data.objects.new(f"ContactFilter.{a['aistudio_body']}.{b['aistudio_body']}", None)
    collection.objects.link(obj)
    obj.matrix_world = a.matrix_world
    _activate(obj)
    bpy.ops.rigidbody.constraint_add()
    constraint = obj.rigid_body_constraint
    constraint.type = "GENERIC"
    constraint.object1 = a
    constraint.object2 = b
    constraint.disable_collisions = True
    for axis in "xyz":
        setattr(constraint, f"use_limit_lin_{axis}", False)
        setattr(constraint, f"use_limit_ang_{axis}", False)
    obj["collision_exclusion"] = True


def _lowest(obj, matrix):
    axis = matrix.to_3x3() @ Vector((0, 0, 1))
    centre = matrix.translation
    half = obj["aistudio_half_inner"]
    return min((centre + axis * half).z, (centre - axis * half).z) - obj["aistudio_radius"]


def _finite(matrix):
    return all(math.isfinite(value) for row in matrix for value in row)


def _json_number(value):
    return value if math.isfinite(value) else None


# ---- the tool -------------------------------------------------------------------------------------------------------------------

def build_ragdoll(context, arguments):
    clean = _spec(context, arguments)
    test = clean["test"]
    job_dir = f"jobs/{context.job_id}"
    if not bpy.app.build_options.bullet:
        raise RuntimeError("Blender must include Bullet rigid-body physics")

    context.progress(0.05, "Building the ragdoll")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps, scene.render.fps_base = test["fps"], 1.0
    bpy.ops.rigidbody.world_add()
    world = scene.rigidbody_world
    world.substeps_per_frame = test["substeps"]
    world.solver_iterations = test["iterations"]
    world.time_scale = 1.0
    frames = int(round(test["seconds"] * test["fps"]))
    scene.frame_start, scene.frame_end = 1, 1 + frames
    world.point_cache.frame_start, world.point_cache.frame_end = 1, 1 + frames
    collection = bpy.data.collections.new("Ragdoll")
    scene.collection.children.link(collection)

    bodies = {body_id: _body(collection, body, test) for body_id, body in clean["bodies"].items()}
    clamped = [joint["id"] for joint in clean["joints"] if _constraint(collection, joint, bodies[joint["parent"]], bodies[joint["child"]])]
    for a, b in clean["filters"]:
        _filter(collection, bodies[a], bodies[b])
    bpy.context.view_layer.update()
    ground_z = min(_lowest(obj, obj.matrix_world) for obj in bodies.values()) - test["clearance"]
    size = max(clean["heightM"] * 4, 2.0)
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, ground_z - 0.05))
    ground = bpy.context.object
    ground.name = "Ragdoll.Ground"
    ground.scale = (size, size, 0.1)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    for old in list(ground.users_collection):
        old.objects.unlink(ground)
    collection.objects.link(ground)
    _activate(ground)
    bpy.ops.rigidbody.object_add()
    ground.rigid_body.type = "PASSIVE"
    ground.rigid_body.collision_shape = "BOX"
    ground.rigid_body.friction = test["friction"]
    ground.display_type = "WIRE"
    context.check_cancelled()

    context.progress(0.15, "Dropping the ragdoll from standing")
    scene.frame_set(1)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    previous = {name: obj.evaluated_get(depsgraph).matrix_world.translation.copy() for name, obj in bodies.items()}
    finite, max_speed, max_depth, last_moving = True, 0.0, 0.0, 0
    for frame in range(2, frames + 2):
        context.check_cancelled()
        scene.frame_set(frame)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        fastest = 0.0
        for name, obj in bodies.items():
            matrix = obj.evaluated_get(depsgraph).matrix_world
            if not _finite(matrix):
                finite = False
                continue
            centre = matrix.translation.copy()
            fastest = max(fastest, (centre - previous[name]).length * test["fps"])
            previous[name] = centre
            max_depth = max(max_depth, ground_z - _lowest(obj, matrix))
        max_speed = max(max_speed, fastest)
        if fastest > test["settleSpeed"] or not finite:
            last_moving = frame - 1
        if not finite:
            break
        if frame % 30 == 0:
            context.progress(0.15 + 0.75 * (frame - 1) / frames, f"Simulating frame {frame - 1}/{frames}")
    settled = finite and last_moving < frames
    settle_s = last_moving / test["fps"] if settled else test["seconds"]

    context.progress(0.92, "Saving the ragdoll")
    scene.frame_set(1)
    with context.atomic_output(f"{job_dir}/ragdoll.blend", {".blend"}) as temporary:
        bpy.ops.wm.save_as_mainfile(filepath=str(temporary), copy=True, check_existing=False)
    context.progress(1.0, "Ragdoll built and dropped")
    blend = f"{job_dir}/ragdoll.blend"
    return {
        "bodies": len(bodies), "joints": len(clean["joints"]), "filters": len(clean["filters"]),
        "frames": frames, "fps": test["fps"], "finite": finite,
        "maxSpeed": _json_number(max_speed), "maxPenetration": _json_number(max(max_depth, 0.0)),
        "settleS": settle_s, "settled": settled, "clamped": clamped,
        "massKg": sum(body["mass"] for body in clean["bodies"].values()),
        "blend": blend,
        "files": [{"name": blend, "mime": "application/x-blender", "size": (context.workspace / job_dir / "ragdoll.blend").stat().st_size}],
    }
