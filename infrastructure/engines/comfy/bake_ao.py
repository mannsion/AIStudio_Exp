"""Inside Blender: ambient occlusion on the low-poly's UVs, from the low-poly itself. Baking it selected-to-active from the high-poly (Bake Forger's way) leaves the low-poly in the scene, and its shell, a
hair outside the high-poly, stops every ray: a black map that takes all ambient light away in every engine but Blender's. The fine creases are the normal map's job.
usage: blender -b -P bake_ao.py -- <job.json>   job: mesh, out, size, samples, reach (of the figure's height)"""
import json
import sys

import bpy

job = json.load(open(sys.argv[sys.argv.index('--') + 1]))
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=job['mesh'])
scene = bpy.context.scene
target = next(item for item in scene.objects if item.type == 'MESH')

scene.render.engine = 'CYCLES'
preferences = bpy.context.preferences.addons['cycles'].preferences
found = False
for backend in (() if job.get('cpu') else ('OPTIX', 'CUDA')):
    try:
        preferences.compute_device_type = backend
    except TypeError:
        continue
    preferences.refresh_devices()
    if any(device.type == backend for device in preferences.devices):
        for device in preferences.devices:
            device.use = device.type == backend
        found = True
        break
scene.cycles.device = 'GPU' if found else 'CPU'
scene.cycles.samples = int(job.get('samples', 128))
scene.cycles.use_denoising = False

scene.world = bpy.data.worlds.new('world')
height = max(target.dimensions)
# how far a ray still counts as blocked: an arm's width, not the whole body
scene.world.light_settings.distance = float(job.get('reach', 0.12)) * height

size = int(job.get('size', 4096))
image = bpy.data.images.new('occlusion', size, size, alpha=False)
image.colorspace_settings.name = 'Non-Color'
image.generated_color = (1.0, 1.0, 1.0, 1.0)
for material in target.data.materials:
    material.use_nodes = True
    node = material.node_tree.nodes.new('ShaderNodeTexImage')
    node.image = image
    node.select = True
    material.node_tree.nodes.active = node

bpy.ops.object.select_all(action='DESELECT')
target.select_set(True)
bpy.context.view_layer.objects.active = target
bpy.ops.object.bake(type='AO', use_clear=False, margin=16, margin_type='EXTEND')
image.filepath_raw = job['out']
image.file_format = 'PNG'
image.save()
print(f'Occlusion baked at {size} on {scene.cycles.device}', flush=True)
