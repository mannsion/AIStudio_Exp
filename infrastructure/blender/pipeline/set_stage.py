"""Render a metric set from a shot camera: depth, clay and outline passes.

The app stages a shot in metres and sends one spec. Geometry, the camera and the floor are real; the depth plate is a Z pass
mapped near-white to far-black, so a 1.78 m pilot and an 18 m machine keep their relative size in the picture. No model,
no randomness, no host state beyond the job directory.
"""

import json
import math

import bpy
from mathutils import Vector


MAX_BOXES = 128
MAX_EDGE = 4096


def _number(value, name, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"spec.{name} must be a finite number")
    if value < low or value > high:
        raise ValueError(f"spec.{name} must be between {low} and {high}")
    return float(value)


def _vec(value, name, limit):
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"spec.{name} must be three numbers")
    return tuple(_number(item, name, -limit, limit) for item in value)


def _validate(spec):
    if not isinstance(spec, dict):
        raise ValueError("spec must be an object")
    width = int(_number(spec.get("width"), "width", 16, MAX_EDGE))
    height = int(_number(spec.get("height"), "height", 16, MAX_EDGE))
    near = _number(spec.get("nearM"), "nearM", 0.01, 1000)
    far = _number(spec.get("farM"), "farM", near + 0.1, 5000)
    camera = spec.get("camera")
    if not isinstance(camera, dict):
        raise ValueError("spec.camera must be an object")
    position = _vec(camera.get("position"), "camera.position", 10000)
    target = _vec(camera.get("target"), "camera.target", 10000)
    if position == target:
        raise ValueError("spec.camera.target must differ from its position")
    lens = _number(camera.get("lensMm"), "camera.lensMm", 4, 300)
    sensor = _number(camera.get("sensorMm"), "camera.sensorMm", 4, 100)
    floor = spec.get("floor")
    if not isinstance(floor, dict):
        raise ValueError("spec.floor must be an object")
    floor_width = _number(floor.get("widthM"), "floor.widthM", 1, 10000)
    floor_depth = _number(floor.get("depthM"), "floor.depthM", 1, 10000)
    boxes = spec.get("boxes")
    if not isinstance(boxes, list) or len(boxes) > MAX_BOXES:
        raise ValueError(f"spec.boxes must be a list of at most {MAX_BOXES}")
    clean = []
    for index, box in enumerate(boxes):
        if not isinstance(box, dict):
            raise ValueError(f"spec.boxes[{index}] must be an object")
        kind = box.get("kind")
        if kind not in ("solid", "prop"):
            raise ValueError(f"spec.boxes[{index}].kind must be solid or prop")
        size = _vec(box.get("size"), f"boxes[{index}].size", 1000)
        if min(size) <= 0:
            raise ValueError(f"spec.boxes[{index}].size must be positive")
        clean.append({
            "id": str(box.get("id", index))[:200],
            "center": _vec(box.get("center"), f"boxes[{index}].center", 10000),
            "size": size,
            "kind": kind,
        })
    render = spec.get("render") if isinstance(spec.get("render"), dict) else {}
    return {
        "width": width, "height": height, "near": near, "far": far,
        "position": position, "target": target, "lens": lens, "sensor": sensor,
        "floor_width": floor_width, "floor_depth": floor_depth, "boxes": clean,
        "depth": bool(render.get("depth", True)), "clay": bool(render.get("clay", True)),
        "lineart": bool(render.get("lineart", True)), "samples": int(_number(render.get("samples", 8), "render.samples", 1, 256)),
    }


def _blender_point(point):
    # app world: y up, z into the shot. Blender: z up, y into the shot.
    x, y, z = point
    return (x, z, y)


def _aim(obj, target):
    obj.rotation_euler = (target - obj.location).to_track_quat("-Z", "Y").to_euler()


def _material(name, gray, roughness=0.7):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    bsdf = material.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (gray, gray, gray, 1)
        bsdf.inputs["Roughness"].default_value = roughness
    return material


def _build(scene, spec):
    from .body_common import configure_cycles_device
    configure_cycles_device(scene)
    scene.cycles.samples = max(1, spec["samples"])
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.seed = 0
    scene.render.resolution_x = spec["width"]
    scene.render.resolution_y = spec["height"]
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0
    scene.view_settings.gamma = 1
    scene.render.line_thickness_mode = "ABSOLUTE"
    scene.render.line_thickness = 1.2

    world = bpy.data.worlds.new("SetWorld")
    world.use_nodes = True
    background = world.node_tree.nodes.get("Background")
    if background:
        background.inputs["Color"].default_value = (0.08, 0.09, 0.11, 1)
        background.inputs["Strength"].default_value = 0.35
    scene.world = world

    bpy.ops.mesh.primitive_plane_add(size=1, location=(0, 0, 0))
    floor = bpy.context.active_object
    floor.name = "Floor"
    floor.scale = (max(200.0, spec["floor_width"] * 4), max(200.0, spec["floor_depth"] * 4), 1)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    floor.data.materials.append(_material("FloorClay", 0.24, 0.9))

    solid_material = _material("SolidClay", 0.38, 0.75)
    prop_material = _material("PropClay", 0.5, 0.7)
    for box in spec["boxes"]:
        center = _blender_point(box["center"])
        size = box["size"]
        bpy.ops.mesh.primitive_cube_add(size=1, location=(center[0], center[1], center[2]))
        cube = bpy.context.active_object
        cube.name = box["id"][:63] or "Solid"
        cube.dimensions = (size[0], size[2], size[1])
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        cube.data.materials.append(solid_material if box["kind"] == "solid" else prop_material)

    sun = bpy.data.lights.new("Sun", "SUN")
    sun.energy = 3.5
    sun.angle = math.radians(3)
    sun_object = bpy.data.objects.new("Sun", sun)
    scene.collection.objects.link(sun_object)
    sun_object.rotation_euler = (math.radians(55), 0, math.radians(35))

    fill = bpy.data.lights.new("Fill", "AREA")
    fill.energy = 900
    fill.size = max(4.0, min(spec["floor_width"], spec["floor_depth"]) / 3)
    fill_object = bpy.data.objects.new("Fill", fill)
    scene.collection.objects.link(fill_object)
    fill_object.location = (spec["floor_width"] / 3, -spec["floor_depth"] / 3, max(4.0, spec["floor_width"] / 4))
    _aim(fill_object, Vector((0, 0, 0)))

    camera_data = bpy.data.cameras.new("SetCamera")
    camera_data.lens = spec["lens"]
    camera_data.sensor_width = spec["sensor"]
    camera_data.clip_start = 0.05
    camera_data.clip_end = 500
    camera = bpy.data.objects.new("SetCamera", camera_data)
    scene.collection.objects.link(camera)
    camera.location = _blender_point(spec["position"])
    _aim(camera, Vector(_blender_point(spec["target"])))
    scene.camera = camera
    return camera


def _depth_material(near, far):
    material = bpy.data.materials.new("SetDepth")
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    emission = tree.nodes.new("ShaderNodeEmission")
    emission.inputs["Strength"].default_value = 1.0
    mapped = tree.nodes.new("ShaderNodeMapRange")
    mapped.clamp = True
    mapped.inputs["From Min"].default_value = near
    mapped.inputs["From Max"].default_value = far
    mapped.inputs["To Min"].default_value = 1.0
    mapped.inputs["To Max"].default_value = 0.0
    camera = tree.nodes.new("ShaderNodeCameraData")
    tree.links.new(camera.outputs["View Z Depth"], mapped.inputs["Value"])
    tree.links.new(mapped.outputs["Result"], emission.inputs["Color"])
    tree.links.new(emission.outputs["Emission"], output.inputs["Surface"])
    return material


def _assign_depth(near, far):
    depth = _depth_material(near, far)
    saved = []
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH":
            continue
        saved.append((obj, list(obj.data.materials)))
        if obj.data.materials:
            for index in range(len(obj.data.materials)):
                obj.data.materials[index] = depth
        else:
            obj.data.materials.append(depth)
    return saved


def _restore(saved):
    for obj, materials in saved:
        obj.data.materials.clear()
        for material in materials:
            obj.data.materials.append(material)


def _render(scene, path):
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def render_set(context, arguments):
    spec = _validate(arguments.get("spec"))
    job_dir = f"jobs/{context.job_id}"
    outputs = []

    context.progress(0.05, "Building the set")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    _build(scene, spec)

    if spec["depth"]:
        context.progress(0.2, "Rendering the depth plate")
        saved = _assign_depth(spec["near"], spec["far"])
        scene.render.image_settings.color_mode = "BW"
        scene.render.use_freestyle = False
        depth_path = context.resolve_output(f"{job_dir}/depth.png", {".png"})
        _render(scene, depth_path)
        _restore(saved)
        outputs.append(("depth.png", "image/png"))

    if spec["clay"]:
        context.progress(0.55, "Rendering the clay pass")
        scene.render.image_settings.color_mode = "RGB"
        scene.render.use_freestyle = False
        clay_path = context.resolve_output(f"{job_dir}/clay.png", {".png"})
        _render(scene, clay_path)
        outputs.append(("clay.png", "image/png"))

    if spec["lineart"]:
        context.progress(0.8, "Rendering the outline pass")
        scene.render.use_freestyle = True
        view_layer = scene.view_layers[0]
        settings = view_layer.freestyle_settings
        if not settings.linesets:
            settings.linesets.new("Outlines")
        line = settings.linesets[0]
        if line.linestyle is None:
            line.linestyle = bpy.data.linestyles.new("SetLines")
        line.select_silhouette = True
        line.select_border = True
        line.select_crease = True
        line.linestyle.color = (0.02, 0.02, 0.02)
        line.linestyle.thickness = 1.2
        scene.render.image_settings.color_mode = "BW"
        lineart_path = context.resolve_output(f"{job_dir}/lineart.png", {".png"})
        _render(scene, lineart_path)
        outputs.append(("lineart.png", "image/png"))

    camera = scene.camera
    matrix = [[float(value) for value in row] for row in camera.matrix_world]
    camera_path = context.resolve_output(f"{job_dir}/camera.json", {".json"})
    camera_path.write_text(json.dumps({
        "nearM": spec["near"], "farM": spec["far"], "width": spec["width"], "height": spec["height"],
        "lensMm": spec["lens"], "sensorMm": spec["sensor"], "matrixWorld": matrix,
    }), encoding="utf-8")
    outputs.append(("camera.json", "application/json"))

    context.progress(1.0, "Set rendered")
    files = [{"name": f"{job_dir}/{name}", "mime": mime, "size": (context.workspace / job_dir / name).stat().st_size} for name, mime in outputs]
    return {"files": files, "nearM": spec["near"], "farM": spec["far"], "width": spec["width"], "height": spec["height"]}
