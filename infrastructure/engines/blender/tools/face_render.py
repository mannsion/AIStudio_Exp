"""Inside Blender: a front view of the head for the face landmarks, and how each pixel maps back onto the surface (position per pixel from a ray cast)."""
import bpy
import json
import math
import mathutils
import numpy as np
import sys

args = json.load(open(sys.argv[sys.argv.index('--') + 1]))
OUT = args['out']
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=args['mesh'])
meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH']
points = [o.matrix_world @ mathutils.Vector(c) for o in meshes for c in o.bound_box]
low = mathutils.Vector(tuple(min(p[i] for p in points) for i in range(3)))
high = mathutils.Vector(tuple(max(p[i] for p in points) for i in range(3)))
height = (high - low)[2]
head = float(args.get('head', 0.24)) * height
cx, cz = (low.x + high.x) / 2, high.z - head / 2
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.samples = 16
scene.cycles.use_denoising = True
scene.cycles.device = 'CPU'
scene.render.resolution_x = scene.render.resolution_y = 1024
scene.render.image_settings.file_format = 'PNG'
world = bpy.data.worlds.new('w')
world.use_nodes = True
world.node_tree.nodes['Background'].inputs[0].default_value = (0.7, 0.7, 0.7, 1)
scene.world = world
sun = bpy.data.objects.new('sun', bpy.data.lights.new('sun', 'SUN'))
sun.data.energy = 2
sun.rotation_euler = (math.radians(70), 0, math.radians(15))
scene.collection.objects.link(sun)
if not any(n.type == 'TEX_IMAGE' for m in bpy.data.materials if m.use_nodes for n in m.node_tree.nodes):
    clay = bpy.data.materials.new('clay')
    clay.use_nodes = True
    clay.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.75, 0.6, 0.52, 1)
    for obj in meshes:
        obj.data.materials.clear()
        obj.data.materials.append(clay)
camera = bpy.data.objects.new('c', bpy.data.cameras.new('c'))
camera.data.type = 'ORTHO'
camera.data.ortho_scale = head
camera.data.clip_end = height * 10
camera.location = (cx, low.y - height, cz)
camera.rotation_euler = (math.pi / 2, 0, 0)
scene.collection.objects.link(camera)
scene.camera = camera
scene.render.filepath = f'{OUT}/face.png'
bpy.ops.render.render(write_still=True)
json.dump({'cx': cx, 'cz': cz, 'head': head, 'startY': low.y - height, 'length': height * 3}, open(f'{OUT}/face.json', 'w'))
# ray cast the landmarks when run.py has them
import os
if os.path.exists(f'{OUT}/face_pixels.json'):
    pixels = json.load(open(f'{OUT}/face_pixels.json'))
    depsgraph = bpy.context.evaluated_depsgraph_get()
    contours = []
    for contour in pixels['contours']:
        hits = []
        for x, y in contour:
            origin = mathutils.Vector((cx + (x - 0.5) * head, low.y - height, cz - (y - 0.5) * head))
            hit, location, *_ = scene.ray_cast(depsgraph, origin, mathutils.Vector((0, 1, 0)), distance=height * 3)
            if hit:
                hits.append(list(location))
        if len(hits) >= 4:
            contours.append(hits)
    json.dump({'contours': contours}, open(f'{OUT}/face_landmarks.json', 'w'))
