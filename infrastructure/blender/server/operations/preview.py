"""Deterministic studio preview for an imported character or other scene."""

import math
import bpy
from mathutils import Vector

from .assets import load_asset


def aim_at(obj, target):
    obj.rotation_euler = (target - obj.location).to_track_quat("-Z", "Y").to_euler()


def render_preview(context, arguments):
    context.progress(0.05, "Importing source")
    source = load_asset(context, arguments["input_path"])
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not meshes:
        raise ValueError("The source contains no mesh to render")
    points = [obj.matrix_world @ Vector(corner) for obj in meshes for corner in obj.bound_box]
    low = Vector(tuple(min(point[axis] for point in points) for axis in range(3)))
    high = Vector(tuple(max(point[axis] for point in points) for axis in range(3)))
    center = (low + high) * 0.5
    span = max((high - low).length, 0.001)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = arguments.get("samples", 32)
    scene.cycles.use_denoising = True
    scene.render.resolution_x = arguments.get("width", 768)
    scene.render.resolution_y = arguments.get("height", 1024)
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = arguments.get("transparent", False)
    scene.world = bpy.data.worlds.new("PreviewWorld")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.11, 0.13, 0.18, 1)
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.35
    angle = math.radians(arguments.get("yaw_degrees", 0))
    direction = Vector((math.sin(angle), -math.cos(angle), 0.08)).normalized()
    camera_data = bpy.data.cameras.new("PreviewCamera")
    camera = bpy.data.objects.new("PreviewCamera", camera_data)
    scene.collection.objects.link(camera)
    camera.location = center + direction * span * 1.7
    camera_data.type = "ORTHO"
    aspect = scene.render.resolution_x / scene.render.resolution_y
    camera_data.ortho_scale = max(high.z - low.z, (high.x - low.x) / aspect, span * 0.65) * 1.15
    aim_at(camera, center)
    scene.camera = camera
    for name, offset, energy, color in [
        ("Key", (-0.8, -1.2, 1.1), 600, (1.0, 0.87, 0.76)),
        ("Fill", (0.9, -0.6, 0.5), 300, (0.76, 0.86, 1.0)),
        ("Rim", (0.3, 0.8, 1.0), 700, (1.0, 1.0, 1.0)),
    ]:
        data = bpy.data.lights.new(f"Preview{name}", "AREA")
        data.energy = energy * span * span
        data.color = color
        data.shape = "DISK"
        data.size = span * 0.75
        light = bpy.data.objects.new(f"Preview{name}", data)
        scene.collection.objects.link(light)
        light.location = center + Vector(offset) * span
        aim_at(light, center)
    context.progress(0.35, "Rendering studio preview")
    destination = context.resolve_output(arguments["output_path"], {".png"})
    with context.atomic_output(destination, {".png"}) as temporary:
        scene.render.filepath = str(temporary)
        bpy.ops.render.render(write_still=True)
    return {"source": str(source), "path": str(destination), "bytes": destination.stat().st_size, "width": scene.render.resolution_x, "height": scene.render.resolution_y}

