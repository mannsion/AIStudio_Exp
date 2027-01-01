"""CPU fixture: render a synthetic MPFB head and full figure in one camera frame."""
import importlib
import json
import math
import os
import sys

import bpy
from mathutils import Vector

out = sys.argv[sys.argv.index('--') + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)
repo = bpy.context.preferences.extensions.repos.new(name='Fixture', module='test_mpfb', custom_directory='/opt/mpfb', source='USER')
repo.enabled = True
bpy.ops.preferences.addon_enable(module='bl_ext.test_mpfb.mpfb')
services = importlib.import_module('bl_ext.test_mpfb.mpfb.services')
human = services.HumanService.create_human()
services.TargetService.bake_targets(human)
rig = services.HumanService.add_builtin_rig(human, 'mixamo')
sys.path.insert(0, '/engine/tools')
from anatomy.rig_pose import pose_arms_to_target
pose_arms_to_target(human, rig, {'Left': (1, 0, 0), 'Right': (-1, 0, 0)})
bpy.ops.object.select_all(action='DESELECT')
human.select_set(True)
rig.select_set(True)
bpy.ops.export_scene.gltf(filepath=f'{out}/source.glb', export_format='GLB', use_selection=True, export_apply=True, export_animations=False)
# Head-only render: skin material and simple eyeballs give the detector visible eyes.
skin = bpy.data.materials.new('fixture skin')
skin.diffuse_color = (.65, .42, .31, 1)
skin.use_nodes = True
skin.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = skin.diffuse_color
human.data.materials.clear()
human.data.materials.append(skin)
coords = [v.co.copy() for v in human.data.vertices if any(g.group == human.vertex_groups['body'].index and g.weight > 0 for g in v.groups)]
low = Vector(tuple(min(p[i] for p in coords) for i in range(3)))
high = Vector(tuple(max(p[i] for p in coords) for i in range(3)))
height = high.z - low.z
white = bpy.data.materials.new('eye white')
white.diffuse_color = (.9, .9, .85, 1)
white.use_nodes = True
white.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = white.diffuse_color
dark = bpy.data.materials.new('eye dark')
dark.diffuse_color = (.035, .025, .02, 1)
dark.use_nodes = True
dark.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = dark.diffuse_color
for side in ('r', 'l'):
    index = human.vertex_groups[f'joint-{side}-eye'].index
    points = [v.co for v in human.data.vertices if any(g.group == index and g.weight > 0 for g in v.groups)]
    centre = sum(points, Vector()) / len(points)
    around = [p.y for p in coords if abs(p.x - centre.x) < height * .012 and abs(p.z - centre.z) < height * .012]
    if around:
        centre.y = min(around) + height * .014
    for radius, depth, material in ((.007, 0, white), (.003, -.006, dark)):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=12, radius=height * radius, location=(centre.x, centre.y + height * depth, centre.z))
        bpy.context.object.data.materials.append(material)
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.device = 'CPU'
scene.cycles.samples = 8
scene.render.resolution_x = scene.render.resolution_y = 1024
scene.render.image_settings.file_format = 'PNG'
scene.render.film_transparent = False
scene.view_settings.view_transform = 'Standard'
scene.view_settings.look = 'None'
world = bpy.data.worlds.new('white')
world.use_nodes = True
world.node_tree.nodes['Background'].inputs[0].default_value = (1, 1, 1, 1)
world.node_tree.nodes['Background'].inputs[1].default_value = 1
scene.world = world
light = bpy.data.objects.new('light', bpy.data.lights.new('light', 'AREA'))
light.location = (0, low.y - height, high.z)
light.data.energy = 600
light.data.size = height
light.rotation_euler = (Vector((0, 0, high.z - .1 * height)) - light.location).to_track_quat('-Z', 'Y').to_euler()
scene.collection.objects.link(light)
camera = bpy.data.objects.new('camera', bpy.data.cameras.new('camera'))
camera.data.type = 'ORTHO'
camera.location = ((low.x + high.x) / 2, low.y - height * 2, (low.z + high.z) / 2)
camera.rotation_euler = (math.pi / 2, 0, 0)
scene.collection.objects.link(camera)
scene.camera = camera
full_scale = max(high.z - low.z, high.x - low.x) * 1.1
camera.data.ortho_scale = full_scale
scene.render.filepath = f'{out}/reference.png'
bpy.ops.render.render(write_still=True)
head_scale = height * .24
head_z = high.z - head_scale / 2
camera.location.z = head_z
camera.data.ortho_scale = head_scale
scene.render.filepath = f'{out}/portrait.png'
bpy.ops.render.render(write_still=True)
full_center_z = (low.z + high.z) / 2
box_size = 1024 * head_scale / full_scale
center_y = 512 - (head_z - full_center_z) / full_scale * 1024
box = [512 - box_size / 2, center_y - box_size / 2, 512 + box_size / 2, center_y + box_size / 2]
with open(f'{out}/portrait.json', 'w') as file:
    json.dump({'box': box, 'hero': [1024, 1024], 'aligned': True}, file)
