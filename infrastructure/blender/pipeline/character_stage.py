"""Render a character GLB from CharacterShots: beauty, clay, normal, depth and mask passes (3d-implementation.md §8).

One camera contract, two renderers: every shot's camera is the canonical record of the app's `domain/measure/camera.ts`
(`cameraOf`), ported below operation for operation, and the Blender camera is placed from that record, never the other way
round. The canonical frame is +Y up, +Z from the subject toward the front camera, +X to the image's right in the front view;
the GLB importer turns it into Blender's Z-up world as (x, y, z) -> (x, -z, y), and so does every point placed here.

The data passes (normal, depth, mask) are one Cycles sample at the pixel centre (a 0.01 px box filter) of an emission override,
written to a float EXR and read back: depth from the camera-to-surface distance and this module's own ray geometry, so it is
planar along the camera's -Z whatever Cycles' Z means; millimetres in a 16-bit PNG, background 65535. Beauty and clay are
Cycles at `samples`, transparent film, a soft three-point light fixed to the camera. CPU only, no randomness (seed 0, no
denoiser), no host state beyond the job directory.
"""

import math
import re
import struct
import zlib

import bpy
import numpy
from mathutils import Matrix, Vector


MAX_SHOTS = 64
MAX_EDGE = 4096
PASSES = ("beauty", "clay", "normal", "depth", "mask")
RAYCAST_PASSES = ("position", "triangle")
SHOT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
FILE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
DEPTH_BACKGROUND = 65535
DEPTH_MAX_MM = 65534
# The mesh's measured height (canonical Y extent) must match the frame's height: a mesh in another frame or unit fails here.
HEIGHT_TOLERANCE = 0.05
# The clay light, fixed to the camera: unit directions toward each sun in the camera's frame (x right, y up, +z back toward
# the camera), its irradiance and its angular size. The ray-caster shades Lambert from the same three directions.
CLAY_LIGHTS = (
    ("Key", (-0.55, 0.55, 0.63), 3.0, 12.0),
    ("Fill", (0.7, 0.05, 0.71), 1.0, 20.0),
    ("Rim", (0.35, 0.6, -0.72), 2.0, 8.0),
)
CLAY_GRAY = 0.6
AMBIENT = 0.25


# ---- the canonical camera (camera.ts, operation for operation) -----------------------------------------------------------------

def _sub(a, b):
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _normalize(a):
    length = math.hypot(a[0], a[1], a[2])
    return [a[0] / length, a[1] / length, a[2] / length] if length > 0 else [0.0, 0.0, 0.0]


def look_at(eye, target, up):
    f = _normalize(_sub(target, eye))
    r = _normalize(_cross(f, up))
    u = _cross(r, f)
    return [r[0], r[1], r[2], -_dot(r, eye), u[0], u[1], u[2], -_dot(u, eye), -f[0], -f[1], -f[2], _dot(f, eye), 0, 0, 0, 1]


def perspective(focal, width, height, near, far):
    return [2 * focal / width, 0, 0, 0, 0, 2 * focal / height, 0, 0, 0, 0, -(far + near) / (far - near), -2 * far * near / (far - near), 0, 0, -1, 0]


def multiply(a, b):
    out = [0.0] * 16
    for r in range(4):
        for c in range(4):
            for k in range(4):
                out[r * 4 + c] += a[r * 4 + k] * b[k * 4 + c]
    return out


def focal_px(shot):
    return shot["lensMm"] / shot["sensorMm"] * max(shot["width"], shot["height"])


def _plain(values):
    # JSON has no -0; JavaScript prints it as 0, so the record does too
    return [float(value) + 0.0 for value in values]


def camera_of(shot):
    """The shot's camera record, identical to camera.ts's `cameraOf`."""
    focal = focal_px(shot)
    view = look_at(shot["eye"], shot["target"], shot["up"])
    projection = perspective(focal, shot["width"], shot["height"], shot["nearM"], shot["farM"])
    return {
        "view": _plain(view), "projection": _plain(projection), "viewProjection": _plain(multiply(projection, view)),
        "eye": list(shot["eye"]), "target": list(shot["target"]), "nearM": shot["nearM"], "farM": shot["farM"],
        "width": shot["width"], "height": shot["height"], "focalPx": focal,
    }


def _blender(vector):
    # canonical (Y up) -> Blender (Z up), the glTF importer's own conversion
    return Vector((vector[0], -vector[2], vector[1]))


def _camera_matrix(view, eye):
    """Blender's camera matrix_world from a canonical view matrix: its axes are the view's rows, its origin the eye."""
    x, y, z, origin = _blender(view[0:3]), _blender(view[4:7]), _blender(view[8:11]), _blender(eye)
    return Matrix((
        (x[0], y[0], z[0], origin[0]),
        (x[1], y[1], z[1], origin[1]),
        (x[2], y[2], z[2], origin[2]),
        (0.0, 0.0, 0.0, 1.0),
    ))


# ---- validation -----------------------------------------------------------------------------------------------------------------

def _number(value, name, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if value < low or value > high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return value


def _whole(value, name, low, high):
    number = _number(value, name, low, high)
    if number != int(number):
        raise ValueError(f"{name} must be a whole number")
    return int(number)


def _vec(value, name):
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{name} must be three numbers")
    return [_number(item, name, -10000, 10000) for item in value]


def _shot(value, index):
    name = f"spec.shots[{index}]"
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    shot_id = value.get("id")
    if not isinstance(shot_id, str) or not SHOT_ID.match(shot_id):
        raise ValueError(f"{name}.id must be 1-64 letters, digits, '_', '.' or '-'")
    kind = value.get("pass")
    if kind in RAYCAST_PASSES:
        raise ValueError(f"{name}.pass '{kind}' is the anatomy worker's ray-cast pass, not Blender's")
    if kind not in PASSES:
        raise ValueError(f"{name}.pass must be one of {', '.join(PASSES)}")
    shot = {
        "id": shot_id, "pass": kind,
        "width": _whole(value.get("width"), f"{name}.width", 16, MAX_EDGE),
        "height": _whole(value.get("height"), f"{name}.height", 16, MAX_EDGE),
        "eye": _vec(value.get("eye"), f"{name}.eye"),
        "target": _vec(value.get("target"), f"{name}.target"),
        "up": _vec(value.get("up"), f"{name}.up"),
        "lensMm": _number(value.get("lensMm"), f"{name}.lensMm", 1, 1000),
        "sensorMm": _number(value.get("sensorMm"), f"{name}.sensorMm", 1, 100),
        "nearM": _number(value.get("nearM"), f"{name}.nearM", 0.001, 1000),
        "farM": _number(value.get("farM"), f"{name}.farM", 0.01, 65.534),
    }
    if shot["farM"] <= shot["nearM"]:
        raise ValueError(f"{name}.farM must be beyond nearM")
    forward = _sub(shot["target"], shot["eye"])
    if math.hypot(*forward) < 1e-6:
        raise ValueError(f"{name}.target must differ from its eye")
    if math.hypot(*_cross(_normalize(forward), _normalize(shot["up"]))) < 1e-6:
        raise ValueError(f"{name}.up must not be parallel to the view")
    return shot


def _validate(arguments):
    spec = arguments.get("spec")
    if not isinstance(spec, dict):
        raise ValueError("spec must be an object")
    uploads = arguments.get("uploads")
    if not isinstance(uploads, str) or not FILE_NAME.match(uploads):
        raise ValueError("uploads must name the job's upload folder")
    mesh = spec.get("meshGlb")
    if not isinstance(mesh, str) or not FILE_NAME.match(mesh) or not mesh.lower().endswith(".glb"):
        raise ValueError("spec.meshGlb must name an uploaded .glb file")
    world = spec.get("world")
    if not isinstance(world, dict) or world.get("frame") != "canonical":
        raise ValueError("spec.world.frame must be 'canonical'")
    height = _number(world.get("heightM"), "spec.world.heightM", 0.01, 100)
    shots = spec.get("shots")
    if not isinstance(shots, list) or not 1 <= len(shots) <= MAX_SHOTS:
        raise ValueError(f"spec.shots must be a list of 1 to {MAX_SHOTS} shots")
    clean = [_shot(shot, index) for index, shot in enumerate(shots)]
    if len({shot["id"] for shot in clean}) != len(clean):
        raise ValueError("spec.shots ids must be unique")
    samples = _whole(spec.get("samples"), "spec.samples", 1, 4096)
    return {"uploads": uploads, "mesh": mesh, "height": height, "shots": clean, "samples": samples}


# ---- the scene ------------------------------------------------------------------------------------------------------------------

def _import(path):
    bpy.ops.import_scene.gltf(filepath=str(path), disable_bone_shape=True)
    # a GLB may carry its own cameras and lights; only the subject is rendered
    for obj in list(bpy.context.scene.objects):
        if obj.type in {"CAMERA", "LIGHT"}:
            bpy.data.objects.remove(obj, do_unlink=True)
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not meshes:
        raise ValueError("spec.meshGlb holds no mesh")
    return meshes


def _facts(meshes):
    """Vertex and triangle counts and the canonical Y extent of the evaluated meshes (Blender's Z)."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    vertices = triangles = 0
    low, high = math.inf, -math.inf
    for obj in meshes:
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        try:
            mesh.calc_loop_triangles()
            vertices += len(mesh.vertices)
            triangles += len(mesh.loop_triangles)
            matrix = evaluated.matrix_world
            for vertex in mesh.vertices:
                z = (matrix @ vertex.co).z
                low, high = min(low, z), max(high, z)
        finally:
            evaluated.to_mesh_clear()
    return {"vertices": vertices, "triangles": triangles}, (high - low if high > low else 0.0)


def _settings(scene):
    from .body_common import configure_cycles_device
    configure_cycles_device(scene)
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.seed = 0
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = 1
    scene.render.pixel_aspect_y = 1
    scene.render.use_freestyle = False
    scene.render.film_transparent = True
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0
    scene.view_settings.gamma = 1


def _world(scene):
    world = bpy.data.worlds.new("CharacterWorld")
    world.use_nodes = True
    background = world.node_tree.nodes.get("Background")
    if background:
        background.inputs["Color"].default_value = (1, 1, 1, 1)
        background.inputs["Strength"].default_value = AMBIENT
    scene.world = world
    return background


def _clay_material():
    material = bpy.data.materials.new("CharacterClay")
    material.use_nodes = True
    bsdf = material.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (CLAY_GRAY, CLAY_GRAY, CLAY_GRAY, 1)
        bsdf.inputs["Roughness"].default_value = 0.6
    return material


def _emission_material(name, build):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    emission = tree.nodes.new("ShaderNodeEmission")
    emission.inputs["Strength"].default_value = 1.0
    tree.links.new(build(tree), emission.inputs["Color"])
    tree.links.new(emission.outputs["Emission"], output.inputs["Surface"])
    return material


def _distance_material():
    # the camera-to-surface distance, in metres, in every channel
    return _emission_material("CharacterDistance", lambda tree: tree.nodes.new("ShaderNodeCameraData").outputs["View Distance"])


def _normal_material():
    # the world normal as (n + 1) / 2, so nothing negative passes through the film
    def build(tree):
        geometry = tree.nodes.new("ShaderNodeNewGeometry")
        encode = tree.nodes.new("ShaderNodeVectorMath")
        encode.operation = "MULTIPLY_ADD"
        encode.inputs[1].default_value = (0.5, 0.5, 0.5)
        encode.inputs[2].default_value = (0.5, 0.5, 0.5)
        tree.links.new(geometry.outputs["Normal"], encode.inputs[0])
        return encode.outputs["Vector"]
    return _emission_material("CharacterNormal", build)


def _lights(scene):
    suns = []
    for name, _direction, energy, angle in CLAY_LIGHTS:
        light = bpy.data.lights.new(name, "SUN")
        light.energy = energy
        light.angle = math.radians(angle)
        obj = bpy.data.objects.new(name, light)
        scene.collection.objects.link(obj)
        suns.append(obj)
    return suns


def _aim_lights(suns, view):
    right, up, back = view[0:3], view[4:7], view[8:11]
    for sun, (_name, direction, _energy, _angle) in zip(suns, CLAY_LIGHTS):
        toward = _normalize(direction)
        world = [toward[0] * right[i] + toward[1] * up[i] + toward[2] * back[i] for i in range(3)]
        # a sun shines down its own -Z: from the light toward the subject
        sun.rotation_euler = (-_blender(world)).to_track_quat("-Z", "Y").to_euler()


def _place_camera(scene, camera, shot, record):
    data = camera.data
    data.type = "PERSP"
    data.lens = shot["lensMm"]
    data.sensor_fit = "AUTO"
    data.sensor_width = shot["sensorMm"]
    data.shift_x = 0
    data.shift_y = 0
    data.clip_start = shot["nearM"]
    data.clip_end = shot["farM"]
    camera.matrix_world = _camera_matrix(record["view"], shot["eye"])
    scene.render.resolution_x = shot["width"]
    scene.render.resolution_y = shot["height"]


# ---- the passes ----------------------------------------------------------------------------------------------------------------

def _shaded(scene, layer, background, suns, samples, override):
    layer.material_override = override
    background.inputs["Strength"].default_value = AMBIENT
    for sun in suns:
        sun.hide_render = False
    scene.cycles.samples = samples
    scene.cycles.max_bounces = 12
    scene.cycles.pixel_filter_type = "BLACKMAN_HARRIS"
    scene.cycles.filter_width = 1.5
    settings = scene.render.image_settings
    settings.file_format = "PNG"
    settings.color_mode = "RGBA"
    settings.color_depth = "8"


def _data(scene, layer, background, suns, override):
    # one sample at each pixel's centre, nothing but the override's emission reaching the film
    layer.material_override = override
    background.inputs["Strength"].default_value = 0.0
    for sun in suns:
        sun.hide_render = True
    scene.cycles.samples = 1
    scene.cycles.max_bounces = 0
    scene.cycles.pixel_filter_type = "BOX"
    scene.cycles.filter_width = 0.01
    settings = scene.render.image_settings
    settings.file_format = "OPEN_EXR"
    settings.color_mode = "RGBA"
    settings.color_depth = "32"
    settings.exr_codec = "ZIP"


def _render(scene, path):
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def _read_exr(path, width, height):
    """An RGBA float EXR as an array (height, width, 4), its first row the image's top."""
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        image.colorspace_settings.name = "Non-Color"
        if tuple(image.size) != (width, height) or image.channels != 4:
            raise RuntimeError("The data pass came back at the wrong size")
        pixels = numpy.empty(width * height * 4, dtype=numpy.float32)
        image.pixels.foreach_get(pixels)
    finally:
        bpy.data.images.remove(image)
    return pixels.reshape(height, width, 4)[::-1]


def _png(path, pixels, color_type, bit_depth):
    """A PNG of the array (rows top first): gray (0) or RGBA (6), 8 or 16 bits, no filter."""
    height, width = pixels.shape[:2]
    data = numpy.ascontiguousarray(pixels.astype(">u2" if bit_depth == 16 else numpy.uint8)).reshape(height, -1)
    raw = b"".join(b"\x00" + row.tobytes() for row in data)

    def chunk(tag, body):
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", width, height, bit_depth, color_type, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def _planar_mm(distance, covered, record):
    """Millimetres along the camera's -Z from the distance to each pixel centre's surface; background 65535."""
    height, width, focal = record["height"], record["width"], record["focalPx"]
    rows, columns = numpy.mgrid[0:height, 0:width]
    across = (columns + 0.5 - width / 2) / focal
    down = (rows + 0.5 - height / 2) / focal
    planar = distance.astype(numpy.float64) / numpy.sqrt(1.0 + across * across + down * down)
    valid = covered & numpy.isfinite(planar) & (planar > 0)
    millimetres = numpy.clip(numpy.rint(numpy.where(valid, planar, 0) * 1000.0), 0, DEPTH_MAX_MM)
    return numpy.where(valid, millimetres, DEPTH_BACKGROUND).astype(numpy.uint16)


def _camera_normals(encoded, covered, view):
    """World normals encoded (n + 1) / 2 -> camera-space normals encoded (n + 1) / 2 as RGBA bytes, background clear."""
    blender = encoded[..., :3].astype(numpy.float64) * 2.0 - 1.0
    # Cycles' world is Blender's Z-up frame: Blender (x, y, z) is canonical (x, z, -y)
    normals = numpy.stack([blender[..., 0], blender[..., 2], -blender[..., 1]], axis=-1)
    rotation = numpy.array([view[0:3], view[4:7], view[8:11]], dtype=numpy.float64)
    camera = normals @ rotation.T
    length = numpy.linalg.norm(camera, axis=-1, keepdims=True)
    camera = numpy.where(length > 1e-6, camera / numpy.maximum(length, 1e-6), 0.0)
    rgba = numpy.zeros(covered.shape + (4,), dtype=numpy.uint8)
    rgba[..., :3] = numpy.rint(numpy.clip((camera + 1.0) / 2.0, 0, 1) * 255).astype(numpy.uint8)
    rgba[..., 3] = numpy.where(covered, 255, 0)
    rgba[~covered] = 0
    return rgba


def render_character(context, arguments):
    spec = _validate(arguments)
    mesh_path = context.resolve_input(f"uploads/{spec['uploads']}/{spec['mesh']}", {".glb"})
    job_dir = f"jobs/{context.job_id}"
    outputs = []
    results = []

    context.progress(0.02, "Loading the character")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    meshes = _import(mesh_path)
    stats, measured = _facts(meshes)
    if abs(measured - spec["height"]) > HEIGHT_TOLERANCE * spec["height"]:
        raise ValueError(f"The mesh is {measured:.3f} m tall, not {spec['height']:.3f} m: it is not in the canonical frame at scale")

    _settings(scene)
    background = _world(scene)
    suns = _lights(scene)
    layer = bpy.context.view_layer
    materials = {"clay": _clay_material(), "distance": _distance_material(), "normal": _normal_material()}
    camera = bpy.data.objects.new("CharacterCamera", bpy.data.cameras.new("CharacterCamera"))
    scene.collection.objects.link(camera)
    scene.camera = camera

    for index, shot in enumerate(spec["shots"]):
        context.progress(0.05 + 0.9 * index / len(spec["shots"]), f"Rendering {shot['id']} ({shot['pass']})")
        record = camera_of(shot)
        _place_camera(scene, camera, shot, record)
        _aim_lights(suns, record["view"])
        name = f"{shot['id']}.png"
        kind = shot["pass"]
        if kind in ("beauty", "clay"):
            _shaded(scene, layer, background, suns, spec["samples"], materials["clay"] if kind == "clay" else None)
            with context.atomic_output(f"{job_dir}/{name}", {".png"}) as temporary:
                _render(scene, temporary)
        else:
            _data(scene, layer, background, suns, materials["normal"] if kind == "normal" else materials["distance"])
            exr = context.resolve_output(f"{job_dir}/.{shot['id']}.exr", {".exr"})
            try:
                _render(scene, exr)
                context.check_cancelled()
                pixels = _read_exr(exr, shot["width"], shot["height"])
            finally:
                exr.unlink(missing_ok=True)
            covered = pixels[..., 3] >= 0.5
            with context.atomic_output(f"{job_dir}/{name}", {".png"}) as temporary:
                if kind == "depth":
                    _png(temporary, _planar_mm(pixels[..., 0], covered, record), 0, 16)
                elif kind == "mask":
                    _png(temporary, numpy.where(covered, 255, 0).astype(numpy.uint8), 0, 8)
                else:
                    _png(temporary, _camera_normals(pixels, covered, record["view"]), 6, 8)
        outputs.append(name)
        result = {"id": shot["id"], "pass": kind, "png": name, "camera": record, "stats": stats}
        if kind == "depth":
            result["depth"] = {"file": name, "encoding": "png16-mm", "background": DEPTH_BACKGROUND}
        results.append(result)

    layer.material_override = None
    context.progress(1.0, "Character rendered")
    files = [{"name": f"{job_dir}/{name}", "mime": "image/png", "size": (context.workspace / job_dir / name).stat().st_size} for name in outputs]
    return {"shots": results, "files": files}
