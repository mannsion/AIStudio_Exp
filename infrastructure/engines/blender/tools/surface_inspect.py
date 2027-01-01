"""Render the same textured surface under controlled diagnostic shading modes."""
import json
import math
import os
import sys

import bpy
import mathutils
import numpy as np

sys.path.insert(0, '/engine')
sys.path.insert(0, '/engine/tools')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anatomy_bounds import extremity_bounds
from cycles_device import configure
from gltf_import import import_connected

args = json.load(open(sys.argv[sys.argv.index('--') + 1]))
out = args['out']
size = int(args.get('size', 768))
bpy.ops.wm.read_factory_settings(use_empty=True)
import_connected(args['mesh'])
meshes = [item for item in bpy.context.scene.objects if item.type == 'MESH']
if not meshes:
    raise ValueError('The selected texture has no mesh.')
bpy.context.view_layer.update()
parts = []
for item in meshes:
    coordinates = np.empty(len(item.data.vertices) * 3, dtype=np.float64)
    item.data.vertices.foreach_get('co', coordinates)
    transform = np.asarray(item.matrix_world, dtype=np.float64)
    parts.append(coordinates.reshape(-1, 3) @ transform[:3, :3].T + transform[:3, 3])
points = np.concatenate(parts)
low, high = points.min(axis=0), points.max(axis=0)
height = float(high[2] - low[2])
if height <= 0:
    raise ValueError('The selected mesh has no height.')
center = (low + high) / 2
reach = float(np.max(high - low))
bounds = extremity_bounds(points)
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.samples = int(args.get('samples', 8))
scene.cycles.use_denoising = True
scene.render.use_persistent_data = True
scene.render.resolution_x = scene.render.resolution_y = size
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.view_settings.view_transform = 'Standard'
device = configure(scene)
world = bpy.data.worlds.new('diagnostic world')
world.use_nodes = True
world.node_tree.nodes['Background'].inputs[0].default_value = (.32, .32, .34, 1)
world.node_tree.nodes['Background'].inputs[1].default_value = 1
scene.world = world
for rotation, energy in (((math.radians(50), 0, math.radians(30)), 3.), ((math.radians(70), 0, math.radians(200)), 1.2)):
    light = bpy.data.objects.new('diagnostic sun', bpy.data.lights.new('diagnostic sun', 'SUN'))
    light.data.energy = energy
    light.rotation_euler = rotation
    scene.collection.objects.link(light)
camera = bpy.data.objects.new('diagnostic camera', bpy.data.cameras.new('diagnostic camera'))
camera.data.type = 'ORTHO'
scene.collection.objects.link(camera)
scene.camera = camera
clay = bpy.data.materials.new('diagnostic clay')
clay.diffuse_color = (.6, .58, .55, 1)
clay.use_nodes = True
clay.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (.6, .58, .55, 1)
clay.node_tree.nodes['Principled BSDF'].inputs['Roughness'].default_value = .6
materials = {material for item in meshes for material in item.data.materials if material and material.use_nodes}
normal_links = []
for material in materials:
    tree = material.node_tree
    for shader in [node for node in tree.nodes if node.type == 'BSDF_PRINCIPLED']:
        socket = shader.inputs['Normal']
        for link in list(socket.links):
            normal_links.append((tree, link.from_socket, socket))


def use_normals(enabled):
    for tree, source, target in normal_links:
        for link in list(target.links):
            tree.links.remove(link)
        if enabled:
            tree.links.new(source, target)


def switch_albedo(enabled):
    changed = []
    if not enabled:
        return changed
    for material in materials:
        tree = material.node_tree
        output = next((node for node in tree.nodes if node.type == 'OUTPUT_MATERIAL' and node.is_active_output), None)
        shader = next((node for node in tree.nodes if node.type == 'BSDF_PRINCIPLED'), None)
        if not output or not shader:
            continue
        surface = output.inputs['Surface']
        previous = surface.links[0].from_socket if surface.is_linked else None
        emission = tree.nodes.new('ShaderNodeEmission')
        base = shader.inputs['Base Color']
        if base.is_linked:
            tree.links.new(base.links[0].from_socket, emission.inputs['Color'])
        else:
            emission.inputs['Color'].default_value = base.default_value
        tree.links.new(emission.outputs['Emission'], surface)
        changed.append((tree, output, emission, previous))
    if not changed:
        raise ValueError('Albedo inspection requires a Principled material.')
    return changed


def restore_albedo(changed):
    for tree, output, emission, previous in changed:
        tree.nodes.remove(emission)
        if previous:
            tree.links.new(previous, output.inputs['Surface'])


def camera_for(direction, target, scale):
    direction = mathutils.Vector(direction).normalized()
    camera.location = mathutils.Vector(target) + direction * reach * 3
    camera.rotation_euler = (-direction).to_track_quat('-Z', 'Y').to_euler()
    camera.data.ortho_scale = scale
    camera.data.clip_end = reach * 10


regions = {
    'surfaceHeadFront': ((0, -1, 0), (center[0], center[1], high[2] - .09 * height), .24 * height),
    'surfaceHeadProfile': ((1, 0, 0), (center[0], center[1], high[2] - .09 * height), .24 * height),
    'surfaceHeadQuarter': ((.7, -1, .1), (center[0], center[1], high[2] - .09 * height), .20 * height),
    'surfaceChest': ((0, -1, .12), (center[0], center[1], high[2] - .29 * height), .46 * height),
    'surfaceChestDetail': ((0, -1, .12), (center[0], center[1], high[2] - .29 * height), .30 * height),
}
for name, role in (('footLeft', 'surfaceFootLeft'), ('footRight', 'surfaceFootRight')):
    if not bounds.get(name):
        raise ValueError(f'{name} could not be isolated for comparison.')
    lower, upper = np.asarray(bounds[name]['low']), np.asarray(bounds[name]['high'])
    regions[role] = ((0, -1, .35), (lower + upper) / 2, float(np.max(upper - lower) * 1.5))

modes = ('pbr', 'normalOff', 'albedoOnly', 'metallicZero', 'roughnessHigh', 'smoothNormalOff', 'smoothClay')
files = {name: [] for name in regions}
file_modes = {name: [] for name in regions}
for mode_index, mode in enumerate(modes):
    use_normals(mode in ('pbr', 'metallicZero', 'roughnessHigh'))
    modified = []
    parameter = {'metallicZero': ('Metallic', 0.), 'roughnessHigh': ('Roughness', .8)}.get(mode)
    if parameter:
        for material in materials:
            for shader in [node for node in material.node_tree.nodes if node.type == 'BSDF_PRINCIPLED']:
                socket = shader.inputs[parameter[0]]
                links = [(link.from_socket, link.to_socket) for link in socket.links]
                for link in list(socket.links):
                    material.node_tree.links.remove(link)
                modified.append((material.node_tree, socket, socket.default_value, links))
                socket.default_value = parameter[1]
    emission = switch_albedo(mode == 'albedoOnly')
    if mode == 'smoothNormalOff':
        bpy.ops.object.select_all(action='DESELECT')
        for item in meshes:
            item.select_set(True)
            bpy.context.view_layer.objects.active = item
            if item.data.has_custom_normals:
                bpy.ops.mesh.customdata_custom_splitnormals_clear()
            item.data.shade_smooth()
            item.data.update()
            item.select_set(False)
    bpy.context.view_layer.material_override = clay if mode == 'smoothClay' else None
    for name, (direction, target, scale) in regions.items():
        if parameter and not name.startswith('surfaceFoot'):
            continue
        camera_for(direction, target, scale)
        path = os.path.join(out, f'{name}-{mode}.png')
        scene.render.filepath = path
        print('@@' + json.dumps({'stage': f'{name}: {mode}', 'value': mode_index, 'max': len(modes)}), flush=True)
        bpy.ops.render.render(write_still=True)
        files[name].append(path)
        file_modes[name].append(mode)
    restore_albedo(emission)
    for tree, socket, previous, links in modified:
        socket.default_value = previous
        for source, target in links:
            tree.links.new(source, target)
camera_for((0, 1, 0), (center[0], center[1], high[2] - .32 * height), .30 * height)
use_normals(False)
scene.view_layers[0].material_override = None
emission = switch_albedo(True)
back_albedo = os.path.join(out, 'garment-back-albedo.png')
scene.render.filepath = back_albedo
bpy.ops.render.render(write_still=True)
restore_albedo(emission)
uv_material = bpy.data.materials.new('diagnostic UV coordinates')
uv_material.use_nodes = True
tree = uv_material.node_tree
tree.nodes.clear()
output = tree.nodes.new('ShaderNodeOutputMaterial')
shader = tree.nodes.new('ShaderNodeEmission')
coordinates = tree.nodes.new('ShaderNodeUVMap')
tree.links.new(coordinates.outputs['UV'], shader.inputs['Color'])
tree.links.new(shader.outputs['Emission'], output.inputs['Surface'])
scene.view_layers[0].material_override = uv_material
scene.view_settings.view_transform = 'Raw'
scene.render.image_settings.color_depth = '16'
back_uv = os.path.join(out, 'garment-back-uv.png')
scene.render.filepath = back_uv
bpy.ops.render.render(write_still=True)
with open(os.path.join(out, 'surface-inspection.json'), 'w') as target:
    json.dump({'modes': list(modes), 'fileModes': file_modes, 'files': files, 'backTrace': {'garmentBackAlbedo': back_albedo, 'garmentBackUv': back_uv}, 'renderDevice': device, 'normalInputLinks': len(normal_links),
               'note': 'Same-camera diagnostic images; source mesh is not modified.'}, target, indent=2)
