"""Inside Blender: the same character before and after an edit, from the same cameras. Args: before, after (glb paths), out, views [{azimuth, centre [x,y,z] in the glTF's frame, scale}], size, samples.
Writes before<N>.jpg and after<N>.jpg for each view."""
import json
import math
import os
import sys

import bpy
import mathutils

sys.path.insert(0, '/engine')
from cycles_device import configure

args = json.load(open(sys.argv[sys.argv.index('--') + 1]))
bpy.ops.wm.read_factory_settings(use_empty=True)


def load(path):
    known = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path, disable_bone_shape=True)
    fresh = [o for o in bpy.data.objects if o not in known]
    for obj in fresh:
        if obj.animation_data:
            obj.animation_data_clear()
        keys = getattr(obj.data, 'shape_keys', None) if obj.type == 'MESH' else None
        if keys:
            for block in keys.key_blocks:
                block.value = 0.0
    return fresh


before, after = load(args['before']), load(args['after'])
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.samples = int(args.get('samples', 24))
scene.cycles.use_denoising = True
scene.render.resolution_x = scene.render.resolution_y = int(args.get('size', 512))
scene.render.image_settings.file_format = 'JPEG'
scene.render.image_settings.quality = 90
scene.view_settings.view_transform = 'Standard'
configure(scene)
world = bpy.data.worlds.new('world')
world.use_nodes = True
world.node_tree.nodes['Background'].inputs[0].default_value = (0.32, 0.32, 0.34, 1)
scene.world = world
for rotation, energy in (((math.radians(50), 0, math.radians(30)), 3.0), ((math.radians(70), 0, math.radians(200)), 1.2)):
    sun = bpy.data.objects.new('sun', bpy.data.lights.new('sun', 'SUN'))
    sun.data.energy = energy
    sun.rotation_euler = rotation
    scene.collection.objects.link(sun)
camera = bpy.data.objects.new('camera', bpy.data.cameras.new('camera'))
camera.data.type = 'ORTHO'
scene.collection.objects.link(camera)
scene.camera = camera


def show(objects, on):
    for obj in objects:
        obj.hide_render = not on


def pose(objects, shapes, bones):
    for obj in objects:
        keys = obj.data.shape_keys if obj.type == 'MESH' else None
        if keys:
            for block in keys.key_blocks:
                block.value = shapes.get(block.name, 0.0)
        if obj.type == 'ARMATURE':
            for bone in obj.pose.bones:
                bone.rotation_mode = 'XYZ'
                bone.rotation_euler = tuple(math.radians(v) for v in bones.get(bone.name, bones.get(bone.name.split(':')[-1], (0, 0, 0))))
    bpy.context.view_layer.update()


for index, view in enumerate(args['views']):
    # a view may pose both: face shapes and bone turns in degrees (a blink, a jaw opening, a bent arm), to see that the edit kept them working
    for objects in (before, after):
        pose(objects, view.get('shapes', {}), view.get('bones', {}))
    # the glTF's frame to Blender's: (x, y, z) -> (x, -z, y); azimuth 0 looks at the front (+Z of the glTF)
    x, y, z = view['centre']
    target = mathutils.Vector((x, -z, y))
    angle = math.radians(view['azimuth'])
    direction = mathutils.Vector((math.sin(angle), -math.cos(angle), 0))
    camera.location = target + direction * 6
    camera.rotation_euler = (-direction).to_track_quat('-Z', 'Y').to_euler()
    camera.data.ortho_scale = view['scale']
    camera.data.clip_end = 30
    for name, objects, other in (('before', before, after), ('after', after, before)):
        show(objects, True)
        show(other, False)
        scene.render.filepath = os.path.join(args['out'], f'{name}{index}.jpg')
        bpy.ops.render.render(write_still=True)
