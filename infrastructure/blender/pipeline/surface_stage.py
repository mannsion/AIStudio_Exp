"""The surface stage's Blender half (3d-implementation.md §S6): bake the cut body onto its remeshed surface, and QuadriFlow.

`bake_surface` takes the high-poly cut body and the low-poly surface the anatomy worker remeshed and unwrapped (both GLBs in the
canonical frame, metres) and bakes, selected to active with a cage pushed out by a share of the body's height, one image per map
and atlas: tangent-space normal, ambient occlusion, curvature (Cycles' pointiness), position (canonical, normalised to the
body's bounds) and thickness (ambient occlusion from inside the body: white where nothing lies within reach behind the skin, so
thick; dark where the far side is near, so thin). An atlas is the surface's material of the same name; a surface with one
material or none bakes everything into the first atlas. Normal and position are 16-bit RGB PNGs, the rest 8-bit gray, written
here from the float bake (no colour management between the bake and the file). The surface with its images packed is saved as
a .blend. `remesh_quadriflow` is the stage's last remesher: Blender's QuadriFlow at a target face count, exported as a GLB.

CPU Cycles, seed 0, no denoiser, no host state beyond the job directory.
"""

import math
import re
import struct
import time
import zlib

import bpy
import numpy


FILE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
ATLAS_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,31}$")
MAPS = ("normal", "ao", "curvature", "position", "thickness")
SIXTEEN_BIT = {"normal", "position"}
MAX_ATLASES = 4
MAX_SIZE = 8192
MAX_FACES = 2_000_000
# The low mesh's height must match the frame's height: a mesh in another frame or unit fails here.
HEIGHT_TOLERANCE = 0.05
# The cage and the ray reach as shares of height: a remeshed surface lies within a few millimetres of its source [I].
CAGE_SHARE = 0.005
RAY_SHARE = 0.02
# How far ambient occlusion looks, and how far through the body thickness looks, as shares of height [I].
AO_SHARE = 0.05
THICKNESS_SHARE = 0.15
BAKE_MARGIN = 16
NORMAL_SAMPLES = 4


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


def _glb(value, name):
    if not isinstance(value, str) or not FILE_NAME.match(value) or not value.lower().endswith(".glb"):
        raise ValueError(f"{name} must name an uploaded .glb file")
    return value


def _common(arguments):
    spec = arguments.get("spec")
    if not isinstance(spec, dict):
        raise ValueError("spec must be an object")
    uploads = arguments.get("uploads")
    if not isinstance(uploads, str) or not FILE_NAME.match(uploads):
        raise ValueError("uploads must name the job's upload folder")
    return spec, uploads


def _validate_bake(arguments):
    spec, uploads = _common(arguments)
    high, low = _glb(spec.get("high"), "spec.high"), _glb(spec.get("low"), "spec.low")
    if high == low:
        raise ValueError("spec.high and spec.low must be different files")
    atlases = spec.get("atlases")
    if not isinstance(atlases, list) or not 1 <= len(atlases) <= MAX_ATLASES:
        raise ValueError(f"spec.atlases must be a list of 1 to {MAX_ATLASES} atlases")
    clean = []
    for index, atlas in enumerate(atlases):
        name = atlas.get("name") if isinstance(atlas, dict) else None
        if not isinstance(name, str) or not ATLAS_NAME.match(name):
            raise ValueError(f"spec.atlases[{index}].name must be a short name")
        clean.append({"name": name, "size": _whole(atlas.get("size"), f"spec.atlases[{index}].size", 64, MAX_SIZE)})
    if len({atlas["name"] for atlas in clean}) != len(clean):
        raise ValueError("spec.atlases names must be unique")
    maps = spec.get("maps")
    if not isinstance(maps, list) or not maps or any(item not in MAPS for item in maps) or len(set(maps)) != len(maps):
        raise ValueError(f"spec.maps must name some of {', '.join(MAPS)}, each once")
    return {
        "uploads": uploads, "high": high, "low": low, "atlases": clean, "maps": list(maps),
        "height": _number(spec.get("heightM"), "spec.heightM", 0.01, 100),
        "samples": _whole(spec.get("samples", 64), "spec.samples", 1, 4096),
    }


def _validate_quadriflow(arguments):
    spec, uploads = _common(arguments)
    return {"uploads": uploads, "mesh": _glb(spec.get("mesh"), "spec.mesh"), "faces": _whole(spec.get("targetFaces"), "spec.targetFaces", 100, MAX_FACES)}


# ---- the scene ------------------------------------------------------------------------------------------------------------------

def _import_one(path, name):
    """Every mesh of the GLB joined into one object; cameras and lights dropped."""
    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    added = [obj for obj in bpy.context.scene.objects if obj not in before]
    for obj in added:
        if obj.type in {"CAMERA", "LIGHT"}:
            bpy.data.objects.remove(obj, do_unlink=True)
    meshes = [obj for obj in added if obj.type == "MESH" and obj.name in bpy.context.scene.objects]
    if not meshes:
        raise ValueError(f"{path.name} holds no mesh")
    bpy.ops.object.select_all(action="DESELECT")
    for obj in meshes:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    # parents from the GLB's node tree are dropped, their transforms kept
    bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
    obj.name = name
    return obj


def _canonical_bounds(obj):
    """The object's world bounds in the canonical frame (Blender (x, y, z) is canonical (x, z, -y))."""
    matrix = obj.matrix_world
    points = numpy.array([tuple(matrix @ vertex.co) for vertex in obj.data.vertices], dtype=numpy.float64)
    canonical = numpy.stack([points[:, 0], points[:, 2], -points[:, 1]], axis=1)
    return canonical.min(axis=0), canonical.max(axis=0)


def _settings(scene):
    from .body_common import configure_cycles_device
    configure_cycles_device(scene)
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.seed = 0
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"


def _world(scene, distance):
    world = bpy.data.worlds.new("SurfaceWorld")
    world.use_nodes = True
    background = world.node_tree.nodes.get("Background")
    if background:
        background.inputs["Color"].default_value = (1, 1, 1, 1)
        background.inputs["Strength"].default_value = 1.0
    world.light_settings.distance = distance
    scene.world = world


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


def _curvature_material():
    return _emission_material("SurfaceCurvature", lambda tree: tree.nodes.new("ShaderNodeNewGeometry").outputs["Pointiness"])


def _position_material(low, high):
    """Canonical position mapped to [0, 1] over the body's bounds, per axis."""
    extent = numpy.maximum(high - low, 1e-6)

    def build(tree):
        geometry = tree.nodes.new("ShaderNodeNewGeometry")
        separate = tree.nodes.new("ShaderNodeSeparateXYZ")
        combine = tree.nodes.new("ShaderNodeCombineXYZ")
        flip = tree.nodes.new("ShaderNodeMath")
        flip.operation = "MULTIPLY"
        flip.inputs[1].default_value = -1.0
        tree.links.new(geometry.outputs["Position"], separate.inputs["Vector"])
        tree.links.new(separate.outputs["X"], combine.inputs["X"])
        tree.links.new(separate.outputs["Z"], combine.inputs["Y"])
        tree.links.new(separate.outputs["Y"], flip.inputs[0])
        tree.links.new(flip.outputs["Value"], combine.inputs["Z"])
        shift = tree.nodes.new("ShaderNodeVectorMath")
        shift.operation = "SUBTRACT"
        shift.inputs[1].default_value = tuple(float(value) for value in low)
        divide = tree.nodes.new("ShaderNodeVectorMath")
        divide.operation = "DIVIDE"
        divide.inputs[1].default_value = tuple(float(value) for value in extent)
        tree.links.new(combine.outputs["Vector"], shift.inputs[0])
        tree.links.new(shift.outputs["Vector"], divide.inputs[0])
        return divide.outputs["Vector"]
    return _emission_material("SurfacePosition", build)


def _thickness_material(distance, samples):
    def build(tree):
        occlusion = tree.nodes.new("ShaderNodeAmbientOcclusion")
        occlusion.inside = True
        occlusion.only_local = True
        occlusion.samples = max(1, min(128, samples))
        occlusion.inputs["Distance"].default_value = distance
        return occlusion.outputs["AO"]
    return _emission_material("SurfaceThickness", build)


def _set_material(obj, material):
    obj.data.materials.clear()
    obj.data.materials.append(material)


def _bake_targets(low, atlases):
    """Each atlas's materials on the low surface and the image-texture node in each that the bake writes into."""
    if not low.data.materials:
        low.data.materials.append(bpy.data.materials.new(atlases[0]["name"]))
    names = {atlas["name"] for atlas in atlases}
    slots = [material for material in low.data.materials if material is not None]
    matched = any(material.name.split(".")[0] in names for material in slots)
    targets = {atlas["name"]: [] for atlas in atlases}
    for material in slots:
        name = material.name.split(".")[0]
        if not matched:
            name = atlases[0]["name"]
        elif name not in names:
            raise ValueError(f"The surface's material '{material.name}' is no atlas of {', '.join(sorted(names))}")
        material.use_nodes = True
        node = material.node_tree.nodes.new("ShaderNodeTexImage")
        node.name = "SurfaceBakeTarget"
        targets[name].append((material, node))
    return {name: nodes for name, nodes in targets.items() if nodes}


def _activate(nodes, image):
    for material, node in nodes:
        node.image = image
        for other in material.node_tree.nodes:
            other.select = other == node
        material.node_tree.nodes.active = node


def _bake(kind, cage, reach, low, high):
    bpy.ops.object.select_all(action="DESELECT")
    high.select_set(True)
    low.select_set(True)
    bpy.context.view_layer.objects.active = low
    bake = bpy.context.scene.render.bake
    bake.use_selected_to_active = True
    bake.use_cage = False
    bake.cage_extrusion = cage
    bake.max_ray_distance = reach
    bake.margin = BAKE_MARGIN
    bake.target = "IMAGE_TEXTURES"
    bake.use_clear = True
    if kind == "NORMAL":
        bake.normal_space = "TANGENT"
    bpy.ops.object.bake(type=kind, use_selected_to_active=True, cage_extrusion=cage, max_ray_distance=reach, margin=BAKE_MARGIN, use_clear=True)


def _pixels(image):
    """The float image as an array (height, width, 4), its first row the image's top."""
    width, height = image.size
    pixels = numpy.empty(width * height * 4, dtype=numpy.float32)
    image.pixels.foreach_get(pixels)
    return pixels.reshape(height, width, 4)[::-1]


def _png(path, pixels, color_type, bit_depth):
    """A PNG of the array (rows top first): gray (0) or RGB (2), 8 or 16 bits, no filter."""
    height, width = pixels.shape[:2]
    data = numpy.ascontiguousarray(pixels.astype(">u2" if bit_depth == 16 else numpy.uint8)).reshape(height, -1)
    raw = b"".join(b"\x00" + row.tobytes() for row in data)

    def chunk(tag, body):
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", width, height, bit_depth, color_type, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def _write_map(path, image, sixteen):
    pixels = numpy.clip(numpy.nan_to_num(_pixels(image), nan=0.0), 0.0, 1.0)
    if sixteen:
        _png(path, numpy.rint(pixels[..., :3] * 65535), 2, 16)
    else:
        _png(path, numpy.rint(pixels[..., 0] * 255), 0, 8)


# ---- the tools ------------------------------------------------------------------------------------------------------------------

def bake_surface(context, arguments):
    spec = _validate_bake(arguments)
    high_path = context.resolve_input(f"uploads/{spec['uploads']}/{spec['high']}", {".glb"})
    low_path = context.resolve_input(f"uploads/{spec['uploads']}/{spec['low']}", {".glb"})
    job_dir = f"jobs/{context.job_id}"
    started = time.perf_counter()
    height = spec["height"]

    context.progress(0.02, "Loading the body and its surface")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    high = _import_one(high_path, "SurfaceHigh")
    low = _import_one(low_path, "SurfaceLow")
    if not low.data.uv_layers:
        uv_path = low_path.parent / "uv.f32"
        if uv_path.is_file():
            uv_data = numpy.fromfile(uv_path, dtype="<f4")
            if uv_data.size == len(low.data.loops) * 2:
                uv_layer = low.data.uv_layers.new(name="UVMap")
                uv_layer.active = True
                uv_layer.active_render = True
                uv_layer.data.foreach_set("uv", uv_data)
                atlas_path = low_path.parent / "atlas.u8"
                if atlas_path.is_file():
                    atlas_data = numpy.fromfile(atlas_path, dtype=numpy.uint8)
                    if atlas_data.size == len(low.data.polygons):
                        low.data.materials.clear()
                        for atlas in spec["atlases"]:
                            low.data.materials.append(bpy.data.materials.new(atlas["name"]))
                        low.data.polygons.foreach_set("material_index", atlas_data.astype(numpy.int32))
    if not low.data.uv_layers:
        raise ValueError("spec.low has no UVs")
    low_min, low_max = _canonical_bounds(low)
    if abs((low_max[1] - low_min[1]) - height) > HEIGHT_TOLERANCE * height:
        raise ValueError(f"The surface is {low_max[1] - low_min[1]:.3f} m tall, not {height:.3f} m: it is not in the canonical frame at scale")
    high_min, high_max = _canonical_bounds(high)

    _settings(scene)
    _world(scene, AO_SHARE * height)
    cage, reach = CAGE_SHARE * height, RAY_SHARE * height
    targets = _bake_targets(low, spec["atlases"])
    sizes = {atlas["name"]: atlas["size"] for atlas in spec["atlases"]}
    emitters = {
        "curvature": _curvature_material,
        "position": lambda: _position_material(high_min, high_max),
        "thickness": lambda: _thickness_material(THICKNESS_SHARE * height, spec["samples"]),
    }
    results, outputs = [], []
    steps = len(spec["maps"])
    for index, kind in enumerate(spec["maps"]):
        context.progress(0.05 + 0.85 * index / steps, f"Baking {kind}")
        began = time.perf_counter()
        images = {}
        for atlas, nodes in targets.items():
            image = bpy.data.images.new(f"{kind}.{atlas}", sizes[atlas], sizes[atlas], alpha=False, float_buffer=True)
            image.colorspace_settings.name = "Non-Color"
            images[atlas] = image
            _activate(nodes, image)
        if kind in emitters:
            _set_material(high, emitters[kind]())
            scene.cycles.samples = 1
            _bake("EMIT", cage, reach, low, high)
        elif kind == "ao":
            scene.cycles.samples = spec["samples"]
            _bake("AO", cage, reach, low, high)
        else:
            scene.cycles.samples = NORMAL_SAMPLES
            _bake("NORMAL", cage, reach, low, high)
        context.check_cancelled()
        elapsed = int((time.perf_counter() - began) * 1000)
        for atlas, image in images.items():
            name = f"{kind}.{atlas}.png"
            with context.atomic_output(f"{job_dir}/bakes/{name}", {".png"}) as temporary:
                _write_map(temporary, image, kind in SIXTEEN_BIT)
            outputs.append((f"{job_dir}/bakes/{name}", "image/png"))
            results.append({"map": kind, "atlas": atlas, "file": name, "bits": 16 if kind in SIXTEEN_BIT else 8, "ms": elapsed})

    context.progress(0.92, "Saving the surface")
    bpy.data.objects.remove(high, do_unlink=True)
    for image in bpy.data.images:
        if image.users and not image.packed_file:
            try:
                image.pack()
            except RuntimeError as error:
                # the PNGs are the record; a .blend without one image's pixels still holds the surface
                print(f"[surface] {image.name} not packed: {error}", flush=True)
    blend = "body.surface.blend"
    with context.atomic_output(f"{job_dir}/{blend}", {".blend"}) as temporary:
        bpy.ops.wm.save_as_mainfile(filepath=str(temporary), copy=True, compress=True)
    outputs.append((f"{job_dir}/{blend}", "application/x-blender"))

    context.progress(1.0, "Surface baked")
    files = [{"name": name, "mime": mime, "size": (context.workspace / name).stat().st_size} for name, mime in outputs]
    return {
        "maps": results, "blend": blend,
        "position": {"min": [float(value) for value in high_min], "max": [float(value) for value in high_max]},
        "timings": {"totalMs": int((time.perf_counter() - started) * 1000)}, "files": files,
    }


def remesh_quadriflow(context, arguments):
    spec = _validate_quadriflow(arguments)
    mesh_path = context.resolve_input(f"uploads/{spec['uploads']}/{spec['mesh']}", {".glb"})
    job_dir = f"jobs/{context.job_id}"

    context.progress(0.05, "Loading the body")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    body = _import_one(mesh_path, "Body")
    bpy.ops.object.select_all(action="DESELECT")
    body.select_set(True)
    bpy.context.view_layer.objects.active = body

    context.progress(0.2, f"QuadriFlow to {spec['faces']} faces")
    result = bpy.ops.object.quadriflow_remesh(
        target_faces=spec["faces"], mode="FACES", use_mesh_symmetry=False, use_preserve_sharp=False,
        use_preserve_boundary=False, preserve_attributes=False, smooth_normals=False, seed=0,
    )
    context.check_cancelled()
    polygons = body.data.polygons
    if "FINISHED" not in result or not len(polygons):
        raise RuntimeError("QuadriFlow made no surface (is the body manifold?)")
    quads = sum(1 for polygon in polygons if polygon.loop_total == 4)

    context.progress(0.9, "Exporting the quads")
    name = "quadriflow.glb"
    with context.atomic_output(f"{job_dir}/{name}", {".glb"}) as temporary:
        bpy.ops.export_scene.gltf(filepath=str(temporary), export_format="GLB", use_selection=True, export_materials="NONE", export_yup=True)
    context.progress(1.0, "Remeshed")
    size = (context.workspace / job_dir / name).stat().st_size
    return {
        "faces": len(polygons), "quads": quads, "vertices": len(body.data.vertices), "file": name,
        "files": [{"name": f"{job_dir}/{name}", "mime": "model/gltf-binary", "size": size}],
    }
