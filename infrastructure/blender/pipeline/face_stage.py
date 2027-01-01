"""Rig a character's face (3d-implementation.md §S11): eyeballs, lids, gaze, the jaw and the face bones, measured.

The app works everything out and this tool builds and measures it. Every position in the spec is canonical (+Y up, +Z toward
the front, the subject's left at +X, metres); the GLB importer turns that into Blender's Z-up world as (x, y, z) -> (x, -z, y),
and so does every point placed here. Per-vertex data arrives as rows of little-endian float32 keyed by position, not index
(the importer may split or merge vertices), and is matched to every surface vertex at that position:

- `lids` (k, 9): x, y, z, target x, y, z, side (0 l, 1 r), lid (0 upper, 1 lower), fraction: the closed lid, made in the app
  by sliding the rim over the eyeball sphere; it becomes the shape key `blink.<side>` and the lid bones' weights;
- `jaw` (n, 4): x, y, z, weight: the jaw's skin weight from the skull op.

Built: the eyeballs (UV spheres in the sockets, pupil, iris and sclera slots, the iris colour given), one armature rooted at
the body's `head` bone with the face bones under it, the skin weights (jaw, lids, a Gaussian round each lip, brow and cheek
bone, the rest on `head`) and the interior (teeth and tongue: below the mouth on the jaw, the rest on the head).

Measured, never judged: each eye's blink gap (rays toward the eye through the iris disc: the longest uncovered run at full
blink), lid-eye intersections (lid triangles reaching inside the eyeball over the blink), the jaw's opening (turned about its
axis in steps until the head's skin meets itself more than at rest), cheek over chin displacement at the probe angle. Renders
each closed eye for the judge. `mode: 'jaw-preview'` renders the jaw opened about each candidate axis instead and exports
nothing. CPU only, no randomness.
"""

import math
import re

import bpy
import bmesh
import numpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import closest_point_on_tri
from mathutils.kdtree import KDTree


FILE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
BONE_ID = re.compile(r"^[a-z][a-z0-9_.]{0,63}$")
BINDS = ("jaw", "eye", "lid", "falloff")
MATCH_M = 1e-5
NEAR_M = 1e-4
FALLOFF_CUT = 0.05
BLINK_SAMPLES = (0.0, 0.25, 0.5, 0.75, 1.0)
IRIS_DISC = 0.6
PUPIL_DEG = 12.0
IRIS_DEG = 30.0
HEAD_REACH_M = 0.18
MAX_ROWS = 2_000_000


# ---- frames -------------------------------------------------------------------------------------------------------------------

def _b(v):
    """canonical -> Blender"""
    return Vector((v[0], -v[2], v[1]))


FORWARD = _b((0.0, 0.0, 1.0))
UP = _b((0.0, 1.0, 0.0))
LEFT = _b((1.0, 0.0, 0.0))


# ---- validation ---------------------------------------------------------------------------------------------------------------

def _number(value, name, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be a number between {low} and {high}")
    return float(value)


def _vec(value, name):
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{name} must be three numbers")
    return [_number(item, name, -100, 100) for item in value]


def _file(value, name, suffix):
    if not isinstance(value, str) or not FILE_NAME.match(value) or not value.lower().endswith(suffix):
        raise ValueError(f"{name} must name an uploaded {suffix} file")
    return value


def _validate(arguments):
    spec = arguments.get("spec")
    if not isinstance(spec, dict):
        raise ValueError("spec must be an object")
    uploads = arguments.get("uploads")
    if not isinstance(uploads, str) or not FILE_NAME.match(uploads):
        raise ValueError("uploads must name the job's upload folder")
    mode = spec.get("mode", "rig")
    if mode not in ("rig", "jaw-preview"):
        raise ValueError("spec.mode must be 'rig' or 'jaw-preview'")
    eyes = spec.get("eyes")
    if not isinstance(eyes, list) or not 1 <= len(eyes) <= 2:
        raise ValueError("spec.eyes must hold one or two eyes")
    clean_eyes = []
    for index, eye in enumerate(eyes):
        name = f"spec.eyes[{index}]"
        if not isinstance(eye, dict) or eye.get("side") not in ("l", "r"):
            raise ValueError(f"{name}.side must be 'l' or 'r'")
        iris = _vec(eye.get("iris"), f"{name}.iris")
        clean_eyes.append({
            "side": eye["side"], "centre": _vec(eye.get("centre"), f"{name}.centre"),
            "radius": _number(eye.get("radius"), f"{name}.radius", 0.002, 0.05), "iris": [min(max(c, 0.0), 1.0) for c in iris],
        })
    if len({eye["side"] for eye in clean_eyes}) != len(clean_eyes):
        raise ValueError("spec.eyes has the same side twice")
    head = spec.get("head")
    if not isinstance(head, dict):
        raise ValueError("spec.head must give the head bone")
    bones = spec.get("bones")
    if not isinstance(bones, list) or not bones:
        raise ValueError("spec.bones must list the face bones")
    clean_bones, seen = [], {"head"}
    for index, bone in enumerate(bones):
        name = f"spec.bones[{index}]"
        if not isinstance(bone, dict) or not isinstance(bone.get("id"), str) or not BONE_ID.match(bone["id"]):
            raise ValueError(f"{name}.id must be a bone name")
        if bone["id"] in seen:
            raise ValueError(f"{name}.id {bone['id']} is given twice")
        if bone.get("parent") not in seen:
            raise ValueError(f"{name}.parent must name an earlier bone")
        if bone.get("bind") not in BINDS:
            raise ValueError(f"{name}.bind must be one of {', '.join(BINDS)}")
        seen.add(bone["id"])
        clean_bones.append({
            "id": bone["id"], "parent": bone["parent"], "bind": bone["bind"],
            "head": _vec(bone.get("head"), f"{name}.head"), "tail": _vec(bone.get("tail"), f"{name}.tail"),
            "falloff": _number(bone.get("falloffM", 0.01), f"{name}.falloffM", 0.001, 0.1),
            "side": bone.get("side"), "lid": bone.get("lid"),
        })
    if not any(bone["id"] == "jaw" and bone["bind"] == "jaw" for bone in clean_bones):
        raise ValueError("spec.bones must hold the jaw")
    jaw = spec.get("jaw")
    if not isinstance(jaw, dict):
        raise ValueError("spec.jaw must give the jaw's axis")
    render = spec.get("render") or {}
    candidates = []
    if mode == "jaw-preview":
        for index, item in enumerate(spec.get("candidates") or []):
            if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not BONE_ID.match(item["id"]):
                raise ValueError(f"spec.candidates[{index}].id must be a short name")
            candidates.append({"id": item["id"], "pivot": _vec(item.get("pivot"), "candidate.pivot"), "axis": _vec(item.get("axis"), "candidate.axis")})
        if not candidates:
            raise ValueError("spec.candidates must hold the jaw axes to preview")
    interior = spec.get("interiorGlb")
    mouth = spec.get("mouth")
    return {
        "uploads": uploads, "mode": mode,
        "surface": _file(spec.get("surfaceGlb"), "spec.surfaceGlb", ".glb"),
        "interior": _file(interior, "spec.interiorGlb", ".glb") if interior is not None else None,
        "lids": _file(spec.get("lids"), "spec.lids", ".f32"),
        "jawWeights": _file(spec.get("jawWeights"), "spec.jawWeights", ".f32"),
        "eyes": clean_eyes, "bones": clean_bones,
        "head": {"head": _vec(head.get("head"), "spec.head.head"), "tail": _vec(head.get("tail"), "spec.head.tail")},
        "jaw": {
            "pivot": _vec(jaw.get("pivot"), "spec.jaw.pivot"), "axis": _vec(jaw.get("axis"), "spec.jaw.axis"),
            "maxDeg": _number(jaw.get("maxDeg", 40), "spec.jaw.maxDeg", 1, 90),
            "stepDeg": _number(jaw.get("stepDeg", 1), "spec.jaw.stepDeg", 0.1, 10),
            "probeDeg": _number(jaw.get("probeDeg", 20), "spec.jaw.probeDeg", 1, 90),
        },
        "chin": _vec(spec.get("chin"), "spec.chin"),
        "cheeks": [_vec(p, "spec.cheeks[]") for p in (spec.get("cheeks") or [])],
        "cheekRadius": _number(spec.get("cheekRadiusM", 0.015), "spec.cheekRadiusM", 0.001, 0.1),
        "mouth": _vec(mouth, "spec.mouth") if mouth is not None else None,
        "render": {
            "width": int(_number(render.get("width", 384), "spec.render.width", 64, 2048)),
            "height": int(_number(render.get("height", 384), "spec.render.height", 64, 2048)),
            "samples": int(_number(render.get("samples", 16), "spec.render.samples", 1, 1024)),
            "distance": _number(render.get("distanceM", 0.12), "spec.render.distanceM", 0.02, 2),
        },
        "candidates": candidates,
    }


# ---- inputs -------------------------------------------------------------------------------------------------------------------

def _rows(path, columns):
    data = numpy.fromfile(str(path), dtype="<f4")
    if data.size % columns or data.size // columns > MAX_ROWS or not numpy.all(numpy.isfinite(data)):
        raise ValueError(f"{path.name} is not finite rows of {columns} float32 values")
    return data.reshape(-1, columns).astype(numpy.float64)


def _import(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path), disable_bone_shape=True)
    made = [obj for obj in bpy.data.objects if obj not in before]
    meshes = [obj for obj in made if obj.type == "MESH"]
    for obj in meshes:
        world = obj.matrix_world.copy()
        obj.parent = None
        obj.data.transform(world)
        obj.matrix_world = Matrix.Identity(4)
        obj.modifiers.clear()
        if obj.data.shape_keys:
            obj.shape_key_clear()
        obj.vertex_groups.clear()
    for obj in made:
        if obj.type != "MESH":
            bpy.data.objects.remove(obj, do_unlink=True)
    if not meshes:
        raise ValueError(f"{path.name} holds no mesh")
    if len(meshes) > 1:
        bpy.ops.object.select_all(action="DESELECT")
        for obj in meshes:
            obj.select_set(True)
        bpy.context.view_layer.objects.active = meshes[0]
        bpy.ops.object.join()
    return meshes[0]


def _coordinates(obj):
    values = numpy.empty(len(obj.data.vertices) * 3, dtype=numpy.float64)
    obj.data.vertices.foreach_get("co", values)
    return values.reshape(-1, 3)


def _tree(points):
    tree = KDTree(len(points))
    for index, point in enumerate(points):
        tree.insert(point, index)
    tree.balance()
    return tree


def _match(tree, canonical):
    """Every vertex at this position (within MATCH_M), else the nearest within NEAR_M, else none."""
    point = _b(canonical)
    found = [index for _co, index, _d in tree.find_range(point, MATCH_M)]
    if found:
        return found
    _co, index, distance = tree.find(point)
    return [index] if index is not None and distance <= NEAR_M else []


# ---- the rig ------------------------------------------------------------------------------------------------------------------

def _material(name, rgb, roughness):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    bsdf = material.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (*rgb, 1)
        bsdf.inputs["Roughness"].default_value = roughness
    return material


def _eyeball(eye):
    mesh = bpy.data.meshes.new(f"eye.{eye['side']}")
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=eye["radius"])
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(f"eye.{eye['side']}", mesh)
    bpy.context.scene.collection.objects.link(obj)
    # the sphere's +Z pole turned to the front, then placed in the socket
    mesh.transform(Matrix.Translation(_b(eye["centre"])) @ Matrix.Rotation(math.radians(90), 4, "X"))
    for material in (_material("sclera", (0.9, 0.88, 0.85), 0.3), _material(f"iris.{eye['side']}", eye["iris"], 0.4), _material("pupil", (0.01, 0.01, 0.01), 0.2)):
        mesh.materials.append(material)
    centre = _b(eye["centre"])
    for polygon in mesh.polygons:
        cosine = (polygon.center - centre).normalized().dot(FORWARD)
        polygon.material_index = 2 if cosine > math.cos(math.radians(PUPIL_DEG)) else 1 if cosine > math.cos(math.radians(IRIS_DEG)) else 0
    group = obj.vertex_groups.new(name=f"eye.{eye['side']}")
    group.add(range(len(mesh.vertices)), 1.0, "REPLACE")
    return obj


def _armature(spec):
    data = bpy.data.armatures.new("FaceRig")
    arm = bpy.data.objects.new("FaceRig", data)
    bpy.context.scene.collection.objects.link(arm)
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    edit = data.edit_bones

    def add(name, head, tail, parent):
        bone = edit.new(name)
        bone.head, bone.tail = _b(head), _b(tail)
        if (bone.tail - bone.head).length < 1e-4:
            bone.tail = bone.head + UP * 0.01
        if parent:
            bone.parent = edit[parent]
        return bone

    add("head", spec["head"]["head"], spec["head"]["tail"], None)
    for bone in spec["bones"]:
        add(bone["id"], bone["head"], bone["tail"], bone["parent"])
    bpy.ops.object.mode_set(mode="OBJECT")
    return arm


def _bind(obj, arm, weights):
    """Vertex groups from {bone: per-vertex weights}; the head takes what the face bones leave, each vertex summing to 1."""
    n = len(obj.data.vertices)
    total = numpy.zeros(n)
    for w in weights.values():
        total += w
    scale = numpy.where(total > 1, 1 / numpy.maximum(total, 1e-12), 1.0)
    weights = {name: w * scale for name, w in weights.items()}
    weights["head"] = numpy.clip(1 - numpy.minimum(total, 1), 0, 1)
    for name, w in weights.items():
        group = obj.vertex_groups.new(name=name)
        for index in numpy.flatnonzero(w > 1e-4):
            group.add([int(index)], float(w[index]), "REPLACE")
    modifier = obj.modifiers.new("Armature", "ARMATURE")
    modifier.object = arm
    obj.parent = arm
    obj.matrix_parent_inverse = Matrix.Identity(4)


def _evaluated(obj):
    bpy.context.view_layer.update()
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    try:
        values = numpy.empty(len(mesh.vertices) * 3, dtype=numpy.float64)
        mesh.vertices.foreach_get("co", values)
    finally:
        evaluated.to_mesh_clear()
    return values.reshape(-1, 3)


def _turn_jaw(arm, pivot, axis, degrees):
    bone = arm.pose.bones["jaw"]
    p = _b(pivot)
    bone.matrix = Matrix.Translation(p) @ Matrix.Rotation(math.radians(degrees), 4, _b(axis).normalized()) @ Matrix.Translation(-p) @ arm.data.bones["jaw"].matrix_local
    bpy.context.view_layer.update()


def _rest(arm, body):
    for bone in arm.pose.bones:
        bone.matrix_basis = Matrix.Identity(4)
    if body.data.shape_keys:
        for key in body.data.shape_keys.key_blocks[1:]:
            key.value = 0.0
    bpy.context.view_layer.update()


# ---- measurements -------------------------------------------------------------------------------------------------------------

def _triangles(obj):
    obj.data.calc_loop_triangles()
    return [tuple(t.vertices) for t in obj.data.loop_triangles]


def _blink_gap(points, triangles, eye):
    """The longest run of rays through the iris disc that reach the eyeball uncovered, metres (0: closed); and the share covered."""
    tree = BVHTree.FromPolygons([Vector(p) for p in points], triangles)
    centre, radius = _b(eye["centre"]), eye["radius"]
    start = 4 * radius
    column_step, row_step = radius / 10, radius / 40
    reach = IRIS_DISC * radius
    gap, covered, total = 0.0, 0, 0
    for column in numpy.arange(-reach, reach + 1e-12, column_step):
        run = longest = 0
        for row in numpy.arange(-reach, reach + 1e-12, row_step):
            r2 = column * column + row * row
            if r2 > reach * reach:
                run = 0
                continue
            total += 1
            origin = centre + FORWARD * start + LEFT * column + UP * row
            front = start - math.sqrt(max(radius * radius - r2, 0.0))
            hit, _normal, _index, distance = tree.ray_cast(origin, -FORWARD, front + 1e-6)
            if hit is not None and distance <= front + 1e-6:
                covered += 1
                run = 0
            else:
                run += 1
                longest = max(longest, run)
        gap = max(gap, longest * row_step)
    return gap, covered / max(total, 1)


def _lid_intersections(points, triangles, lid_vertices, eye):
    """Lid triangles whose closest point to the eye centre lies inside the eyeball."""
    centre, limit = _b(eye["centre"]), eye["radius"] * (1 - 1e-4)
    count = 0
    for a, b, c in triangles:
        if a in lid_vertices or b in lid_vertices or c in lid_vertices:
            point = closest_point_on_tri(centre, Vector(points[a]), Vector(points[b]), Vector(points[c]))
            if (point - centre).length < limit:
                count += 1
    return count


def _welded(points):
    """Each vertex's index among the distinct rest positions, so triangles split at seams still count as neighbours."""
    _, inverse = numpy.unique(numpy.round(points, 7), axis=0, return_inverse=True)
    return inverse.reshape(-1)


def _self_overlaps(points, triangles, region, welded):
    """Pairs of the head's triangles that cross each other and share no corner."""
    polys = [t for t in triangles if t[0] in region and t[1] in region and t[2] in region]
    corners = [{int(welded[i]) for i in t} for t in polys]
    tree = BVHTree.FromPolygons([Vector(p) for p in points], polys)
    count = 0
    for i, j in tree.overlap(tree):
        if i < j and not corners[i] & corners[j]:
            count += 1
    return count


# ---- renders ------------------------------------------------------------------------------------------------------------------

def _stage(spec):
    from .body_common import configure_cycles_device
    scene = bpy.context.scene
    configure_cycles_device(scene)
    scene.cycles.samples = spec["render"]["samples"]
    scene.cycles.use_denoising = False
    scene.cycles.seed = 0
    scene.render.resolution_x = spec["render"]["width"]
    scene.render.resolution_y = spec["render"]["height"]
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "Standard"
    world = bpy.data.worlds.new("FaceWorld")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.6
    scene.world = world
    camera = bpy.data.objects.new("FaceCamera", bpy.data.cameras.new("FaceCamera"))
    camera.data.lens = 50
    scene.collection.objects.link(camera)
    scene.camera = camera
    sun = bpy.data.objects.new("FaceSun", bpy.data.lights.new("FaceSun", "SUN"))
    sun.data.energy = 3.0
    scene.collection.objects.link(sun)
    return camera, sun


def _shoot(context, camera, sun, eye_at, target, path):
    camera.location = eye_at
    direction = target - eye_at
    camera.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    camera.data.clip_start = 0.005
    sun.rotation_euler = camera.rotation_euler
    with context.atomic_output(path, {".png"}) as temporary:
        bpy.context.scene.render.filepath = str(temporary)
        bpy.ops.render.render(write_still=True)


# ---- the tool -----------------------------------------------------------------------------------------------------------------

def face_rig(context, arguments):
    spec = _validate(arguments)
    base = f"uploads/{spec['uploads']}"
    job_dir = f"jobs/{context.job_id}"
    surface_path = context.resolve_input(f"{base}/{spec['surface']}", {".glb"})
    lid_rows = _rows(context.resolve_input(f"{base}/{spec['lids']}", {".f32"}), 9)
    jaw_rows = _rows(context.resolve_input(f"{base}/{spec['jawWeights']}", {".f32"}), 4)

    context.progress(0.02, "Loading the surface")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    body = _import(surface_path)
    body.name = "Body"
    interior = None
    if spec["interior"]:
        interior = _import(context.resolve_input(f"{base}/{spec['interior']}", {".glb"}))
        interior.name = "Interior"
    rest = _coordinates(body)
    n = len(rest)
    tree = _tree(rest)

    context.progress(0.1, "Lids")
    body.shape_key_add(name="Basis", from_mix=False)
    lid_sets = {eye["side"]: set() for eye in spec["eyes"]}
    lid_weight = {}
    unmatched = {"lids": 0, "jaw": 0}
    keys = {}
    for eye in spec["eyes"]:
        key = body.shape_key_add(name=f"blink.{eye['side']}", from_mix=False)
        key.value = 0.0
        keys[eye["side"]] = key
    for row in lid_rows:
        side = "l" if row[6] < 0.5 else "r"
        if side not in keys:
            continue
        found = _match(tree, row[:3])
        if not found:
            unmatched["lids"] += 1
            continue
        target = _b(row[3:6])
        lid = "upper" if row[7] < 0.5 else "lower"
        weights = lid_weight.setdefault(f"lid.{lid}.{side}", numpy.zeros(n))
        for index in found:
            keys[side].data[index].co = target
            lid_sets[side].add(index)
            weights[index] = row[8]
    if any(not vertices for vertices in lid_sets.values()):
        raise ValueError("An eye has no lid vertices on the surface: the socket rim was not found")

    context.progress(0.2, "Weights")
    jaw = numpy.zeros(n)
    face = numpy.zeros(n, dtype=bool)
    for row in jaw_rows:
        found = _match(tree, row[:3])
        if not found:
            unmatched["jaw"] += 1
        for index in found:
            jaw[index] = row[3]
            face[index] = True
    if unmatched["jaw"] > 0.01 * len(jaw_rows):
        raise ValueError(f"{unmatched['jaw']} of {len(jaw_rows)} jaw weights lie on no surface vertex: the skull was made from another surface")
    weights = {"jaw": jaw}
    for bone in spec["bones"]:
        if bone["bind"] == "lid":
            name = f"lid.{bone['lid']}.{bone['side']}"
            weights[bone["id"]] = lid_weight.get(name, numpy.zeros(n))
        elif bone["bind"] == "falloff":
            d2 = numpy.sum((rest - numpy.array(_b(bone["head"]))) ** 2, axis=1)
            w = numpy.exp(-d2 / (2 * bone["falloff"] ** 2))
            weights[bone["id"]] = numpy.where(face & (w >= FALLOFF_CUT), w, 0.0)

    context.progress(0.3, "Bones")
    arm = _armature(spec)
    _bind(body, arm, weights)
    eyeballs = []
    for eye in spec["eyes"]:
        ball = _eyeball(eye)
        modifier = ball.modifiers.new("Armature", "ARMATURE")
        modifier.object = arm
        ball.parent = arm
        ball.matrix_parent_inverse = Matrix.Identity(4)
        eyeballs.append(ball)
    if interior is not None:
        points = _coordinates(interior)
        below = points[:, 2] < (_b(spec["mouth"])[2] if spec["mouth"] else _b(spec["jaw"]["pivot"])[2])
        on_jaw = interior.vertex_groups.new(name="jaw")
        on_head = interior.vertex_groups.new(name="head")
        on_jaw.add([int(i) for i in numpy.flatnonzero(below)], 1.0, "REPLACE")
        on_head.add([int(i) for i in numpy.flatnonzero(~below)], 1.0, "REPLACE")
        modifier = interior.modifiers.new("Armature", "ARMATURE")
        modifier.object = arm
        interior.parent = arm
        interior.matrix_parent_inverse = Matrix.Identity(4)

    # the jaw's axis turned so a positive angle drops the chin
    chin_index = tree.find(_b(spec["chin"]))[1]
    axis = list(spec["jaw"]["axis"])
    _turn_jaw(arm, spec["jaw"]["pivot"], axis, 5)
    if _evaluated(body)[chin_index][2] > rest[chin_index][2]:
        axis = [-a for a in axis]
    _rest(arm, body)

    camera, sun = _stage(spec)
    files = []

    if spec["mode"] == "jaw-preview":
        for index, candidate in enumerate(spec["candidates"]):
            context.progress(0.4 + 0.5 * index / len(spec["candidates"]), f"Jaw about {candidate['id']}")
            turn = list(candidate["axis"])
            _turn_jaw(arm, candidate["pivot"], turn, 5)
            if _evaluated(body)[chin_index][2] > rest[chin_index][2]:
                turn = [-a for a in turn]
            _turn_jaw(arm, candidate["pivot"], turn, spec["jaw"]["probeDeg"])
            target = (_b(candidate["pivot"]) + _b(spec["chin"])) / 2
            name = f"jaw-{candidate['id']}.png"
            _shoot(context, camera, sun, target + LEFT * 0.45 + FORWARD * 0.1, target, f"{job_dir}/{name}")
            files.append(name)
            _rest(arm, body)
        context.progress(1.0, "Jaw previews rendered")
        return {"mode": "jaw-preview", "renders": files, "files": [{"name": f"{job_dir}/{name}", "mime": "image/png"} for name in files]}

    context.progress(0.4, "Measuring the blink")
    triangles = _triangles(body)
    blink = {}
    for eye in spec["eyes"]:
        side = eye["side"]
        worst = 0
        for t in BLINK_SAMPLES:
            keys[side].value = t
            worst = max(worst, _lid_intersections(_evaluated(body), triangles, lid_sets[side], eye))
        keys[side].value = 1.0
        gap, closed = _blink_gap(_evaluated(body), triangles, eye)
        keys[side].value = 0.0
        gap_open, open_covered = _blink_gap(_evaluated(body), triangles, eye)
        blink[side] = {"gapM": gap, "closedCovered": closed, "openCovered": open_covered, "openGapM": gap_open, "intersections": worst}

    context.progress(0.6, "Measuring the jaw")
    pivot = _b(spec["jaw"]["pivot"])
    region = set(int(i) for i in numpy.flatnonzero(numpy.linalg.norm(rest - numpy.array(pivot), axis=1) <= HEAD_REACH_M))
    welded = _welded(rest)
    baseline = _self_overlaps(rest, triangles, region, welded)
    open_deg, degrees = 0.0, 0.0
    while degrees + spec["jaw"]["stepDeg"] <= spec["jaw"]["maxDeg"] + 1e-9:
        degrees += spec["jaw"]["stepDeg"]
        _turn_jaw(arm, spec["jaw"]["pivot"], axis, degrees)
        if _self_overlaps(_evaluated(body), triangles, region, welded) > baseline:
            break
        open_deg = degrees
    _turn_jaw(arm, spec["jaw"]["pivot"], axis, spec["jaw"]["probeDeg"])
    probed = _evaluated(body)
    moved = numpy.linalg.norm(probed - rest, axis=1)
    chin_m = float(moved[chin_index])
    cheek = numpy.zeros(n, dtype=bool)
    for point in spec["cheeks"]:
        cheek |= numpy.linalg.norm(rest - numpy.array(_b(point)), axis=1) <= spec["cheekRadius"]
    cheek_m = float(moved[cheek].mean()) if cheek.any() else None
    _rest(arm, body)

    context.progress(0.75, "Rendering the blinks")
    for eye in spec["eyes"]:
        keys[eye["side"]].value = 1.0
        centre = _b(eye["centre"])
        name = f"blink-{eye['side']}.png"
        _shoot(context, camera, sun, centre + FORWARD * spec["render"]["distance"], centre, f"{job_dir}/{name}")
        files.append(name)
        keys[eye["side"]].value = 0.0

    context.progress(0.9, "Exporting")
    _rest(arm, body)
    bpy.ops.object.select_all(action="DESELECT")
    for obj in [body, arm, *eyeballs, *([interior] if interior is not None else [])]:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = arm
    with context.atomic_output(f"{job_dir}/body.face.glb", {".glb"}) as temporary:
        bpy.ops.export_scene.gltf(filepath=str(temporary), export_format="GLB", use_selection=True, export_morph=True, export_skins=True, export_animations=False)
    files.append("body.face.glb")

    context.progress(1.0, "Face rigged")
    bones = [{"id": "head", "parent": None, "head": spec["head"]["head"], "tail": spec["head"]["tail"]}]
    bones += [{"id": bone["id"], "parent": bone["parent"], "head": bone["head"], "tail": bone["tail"]} for bone in spec["bones"]]
    return {
        "mode": "rig",
        "blink": blink,
        "jaw": {"openDeg": open_deg, "axis": axis, "pivot": spec["jaw"]["pivot"], "overlapsAtRest": baseline},
        "cheekM": cheek_m, "chinM": chin_m, "cheekRatio": cheek_m / chin_m if cheek_m is not None and chin_m > 1e-9 else None,
        "bones": bones, "shapes": [f"blink.{eye['side']}" for eye in spec["eyes"]],
        "unmatched": unmatched, "vertices": n, "renders": [name for name in files if name.endswith(".png")],
        "files": [{"name": f"{job_dir}/{name}", "mime": "model/gltf-binary" if name.endswith(".glb") else "image/png"} for name in files],
    }
