"""Inside Blender: what the refined detail will look like on the retopo mesh. A quick unwrap of the mesh, a tangent normal bake of the high mesh onto it (a tight cage, as the Texture step bakes),
the wild texels flattened as Texture does, and the mesh exported with a clay skin carrying that normal map.
usage: blender -b -P detail_preview.py -- <job.json>   job: mesh, high, out (a folder), size, samples, margin"""
import bpy
import json
import math
import numpy as np
import os
import sys

args = json.load(open(sys.argv[sys.argv.index('--') + 1]))
OUT = args['out']
SIZE = int(args.get('size', 2048))


def say(stage, value=0, maximum=1):
    print('@@' + json.dumps({'stage': stage, 'value': value, 'max': maximum}), flush=True)


def load(path):
    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=path, disable_bone_shape=True)
    return [o for o in bpy.context.scene.objects if o not in before and o.type == 'MESH']


def join(objects):
    bpy.ops.object.select_all(action='DESELECT')
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    if len(objects) > 1:
        bpy.ops.object.join()
    return bpy.context.view_layer.objects.active


bpy.ops.wm.read_factory_settings(use_empty=True)
say('Opening the meshes', 0, 5)
lows = load(args['mesh'])
highs = load(args['high'])
if not lows or not highs:
    raise SystemExit('Both files need a mesh.')
low = join(lows)
high = join(highs)
low.name = 'low'
for obj in (low, high):
    obj.data.materials.clear()
bpy.context.view_layer.update()
height = max(low.dimensions) or 1.0

# smooth shading, whatever normals the file came with: the bake and the page both read the surface, not its facets
bpy.ops.object.select_all(action='DESELECT')
low.select_set(True)
bpy.context.view_layer.objects.active = low
try:
    bpy.ops.mesh.customdata_custom_splitnormals_clear()
except RuntimeError:
    pass
low.data.shade_smooth()

say('Unwrapping', 1, 5)
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=float(args.get('margin', 0.003)), area_weight=0.0, correct_aspect=True, scale_to_bounds=False)
bpy.ops.object.mode_set(mode='OBJECT')
uv_name = low.data.uv_layers.active.name

# the clay skin: its normal map is the image the bake fills
image = bpy.data.images.new('detail', SIZE, SIZE, alpha=False)
image.colorspace_settings.name = 'Non-Color'
image.generated_color = (0.5, 0.5, 1.0, 1.0)
material = bpy.data.materials.new('clay')
material.use_nodes = True
tree = material.node_tree
shader = next(node for node in tree.nodes if node.type == 'BSDF_PRINCIPLED')
shader.inputs['Base Color'].default_value = (0.62, 0.52, 0.45, 1.0)
shader.inputs['Roughness'].default_value = 0.6
shader.inputs['Metallic'].default_value = 0.0
texture = tree.nodes.new('ShaderNodeTexImage')
texture.image = image
texture.interpolation = 'Linear'
mapping = tree.nodes.new('ShaderNodeNormalMap')
mapping.space = 'TANGENT'
mapping.uv_map = uv_name
tree.links.new(texture.outputs['Color'], mapping.inputs['Color'])
tree.links.new(mapping.outputs['Normal'], shader.inputs['Normal'])
low.data.materials.append(material)
tree.nodes.active = texture
texture.select = True

scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.device = 'CPU'
scene.cycles.samples = int(args.get('samples', 4))
scene.cycles.use_denoising = False
scene.render.threads_mode = 'AUTO'

say('Baking the detail', 2, 5)
bpy.ops.object.select_all(action='DESELECT')
high.select_set(True)
low.select_set(True)
bpy.context.view_layer.objects.active = low
# as tight as the Texture step's cage (0.0019 of the figure): a ray that must travel further hit the other arm, not this surface
bpy.ops.object.bake(type='NORMAL', normal_space='TANGENT', use_selected_to_active=True, cage_extrusion=0.0019 * height, max_ray_distance=0.0045 * height,
                    margin=16, margin_type='EXTEND', use_clear=True, normal_r='POS_X', normal_g='POS_Y', normal_b='POS_Z')

say('Flattening the wild texels', 3, 5)
pixels = np.empty(SIZE * SIZE * 4, dtype=np.float32)
image.pixels.foreach_get(pixels)
pixels = pixels.reshape(SIZE, SIZE, 4)
rgb = pixels[..., :3].copy()
wild = ((rgb[..., 2] * 2 - 1) < 0.34).astype(np.float32)


def shifted(a, shift, axis):
    out = np.roll(a, shift, axis=axis)
    edge = [slice(None)] * 2
    edge[axis] = slice(0, shift) if shift > 0 else slice(shift, None)
    out[tuple(edge)] = a[tuple(edge)]
    return out


# a texel tilted past 70 degrees read the inside of a fold: flat there, with a margin of 2 texels and a soft edge
grown = wild
for axis in (0, 1):
    grown = np.maximum.reduce([shifted(grown, s, axis) for s in range(-2, 3)])
kernel = np.exp(-0.5 * (np.arange(-4, 5) / 1.5) ** 2)
kernel /= kernel.sum()
for axis in (0, 1):
    grown = sum(w * shifted(grown, s, axis) for s, w in zip(range(-4, 5), kernel))
print(f'The preview bake: {float(wild.mean()) * 100:.3f}% of the map was wild and went flat', flush=True)
rgb = rgb * (1 - grown[..., None]) + np.array([0.5, 0.5, 1.0], dtype=np.float32) * grown[..., None]
pixels[..., :3] = rgb
pixels[..., 3] = 1.0
image.pixels.foreach_set(pixels.reshape(-1))
detail_path = f'{OUT}/detail.png'
image.filepath_raw = detail_path
image.file_format = 'PNG'
image.save()
image.pack()

say('Exporting', 4, 5)
bpy.data.objects.remove(high, do_unlink=True)
bpy.ops.object.select_all(action='DESELECT')
low.select_set(True)
bpy.ops.export_scene.gltf(filepath=f'{OUT}/detail.glb', export_format='GLB', use_selection=True, export_tangents=True, export_normals=True, export_texcoords=True, export_image_format='AUTO', export_apply=False)
say('Done', 5, 5)
