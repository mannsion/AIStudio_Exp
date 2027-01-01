"""Development proof for the base: poses the finished GLB through hard poses and a face test and renders each (Cycles, the card when one is there).
usage: blender -b -P posetest.py -- args.json   args: mesh (the GLB), out (folder), size, samples, only (names), faces (true: the face shapes at full strength)
Poses are given as rotations about each bone's head in the armature's own axes (x = the character's left, -y = forward, z = up), composed down the chain."""
import json
import math
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

sys.path.insert(0, '/engine')
from cycles_device import configure

args = json.load(open(sys.argv[sys.argv.index('--') + 1]))
OUT, SIZE, SAMPLES = args['out'], int(args.get('size', 560)), int(args.get('samples', 24))
P = 'mixamorig:'
os.makedirs(OUT, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=args['mesh'], disable_bone_shape=True)
scene = bpy.context.scene
rig = next(o for o in scene.objects if o.type == 'ARMATURE')
meshes = [o for o in scene.objects if o.type == 'MESH']
for o in meshes:
    if o.name in (args.get('hide') or []):
        o.hide_render = True
for o in meshes:
    for m in o.data.materials:
        pass
sys.path.insert(0, '/engine/tools')
from base.posing import X, Y, Z, POSES, FINGERS, pose as _pose, turn, sym, mirror


def pose(spec):
    _pose(rig, spec)


FIST = {}
for side in ('Left', 'Right'):
    sign = 1 if side == 'Left' else -1
    for finger in FINGERS[1:]:
        for n, curl in ((1, 80), (2, 100), (3, 70)):
            FIST[f'{side}Hand{finger}{n}'] = [('curl', curl)]
    for n, curl in ((1, 30), (2, 50), (3, 50)):
        FIST[f'{side}HandThumb{n}'] = [('curl', curl)]

# a face test: shape values at full strength, one picture each
FACE_TESTS = args.get('shapes') or ['jawOpen', 'eyeBlinkLeft', 'blink', 'mouthSmileLeft', 'mouthFunnel', 'viseme_aa', 'viseme_PP', 'eyeLookUpLeft', 'eyeLookOutLeft', 'mouthPucker', 'browInnerUp', 'tongueOut', 'cheekPuff', 'eyeWideLeft', 'mouthRollLower', 'viseme_FF']

# the scene: flat light, grey world, an orthographic camera
scene.render.engine = 'CYCLES'
scene.cycles.samples = SAMPLES
scene.cycles.use_denoising = False
scene.render.resolution_x = scene.render.resolution_y = SIZE
scene.render.image_settings.file_format = 'JPEG'
scene.render.image_settings.quality = 90
device = configure(scene)
world = bpy.data.worlds.new('w')
world.use_nodes = True
world.node_tree.nodes['Background'].inputs['Color'].default_value = (0.5, 0.5, 0.52, 1)
world.node_tree.nodes['Background'].inputs['Strength'].default_value = 1.0
scene.world = world
camera = bpy.data.objects.new('cam', bpy.data.cameras.new('cam'))
camera.data.type = 'ORTHO'
scene.collection.objects.link(camera)
scene.camera = camera
for name, (location, energy) in {'key': ((-3, -4, 4), 400), 'fill': ((4, -3, 2), 200), 'rim': ((0, 4, 3), 200)}.items():
    light = bpy.data.objects.new(name, bpy.data.lights.new(name, 'AREA'))
    light.data.energy, light.data.size = energy, 3
    light.location = location
    light.rotation_euler = (-Vector(location)).to_track_quat('-Z', 'Y').to_euler()
    scene.collection.objects.link(light)


def bounds():
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    low, high = Vector((1e9,) * 3), Vector((-1e9,) * 3)
    for o in meshes:
        e = o.evaluated_get(depsgraph)
        for v in e.to_mesh().vertices:
            p = e.matrix_world @ v.co
            low = Vector(map(min, low, p))
            high = Vector(map(max, high, p))
        e.to_mesh_clear()
    return low, high


def shoot(path, target, scale, azimuth=0):
    a = math.radians(azimuth)
    direction = Vector((math.sin(a), -math.cos(a), 0))
    camera.location = target + direction * 8
    camera.rotation_euler = (-direction).to_track_quat('-Z', 'Y').to_euler()
    camera.data.ortho_scale = scale
    camera.data.clip_end = 40
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)


def fist_pose():
    """Fingers curled about each bone's own x axis, whichever way closes the hand (the sign is read from the fingertip's travel)."""
    for pb in rig.pose.bones:
        pb.rotation_mode = 'QUATERNION'
        pb.rotation_quaternion = (1, 0, 0, 0)
    for name, turns in FIST.items():
        pb = rig.pose.bones[P + name]
        pb.rotation_mode = 'XYZ'
        pb.rotation_euler = (math.radians(turns[0][1]) * args.get('curlSign', 1), 0, 0)
    for side in ('Left', 'Right'):
        pb = rig.pose.bones[P + side + 'Arm']
        pb.rotation_mode = 'QUATERNION'
    bpy.context.view_layer.update()


def xray(on):
    """The skin half see-through, to read what is inside the head."""
    for o in meshes:
        if o.name != 'Body':
            continue
        for m in o.data.materials:
            tree = m.node_tree
            if on and 'xray_mix' not in tree.nodes:
                out = next(n for n in tree.nodes if n.type == 'OUTPUT_MATERIAL')
                bsdf = next(n for n in tree.nodes if n.type == 'BSDF_PRINCIPLED')
                clear = tree.nodes.new('ShaderNodeBsdfTransparent')
                mix = tree.nodes.new('ShaderNodeMixShader')
                mix.name = 'xray_mix'
                mix.inputs['Fac'].default_value = 0.72
                tree.links.new(bsdf.outputs['BSDF'], mix.inputs[1])
                tree.links.new(clear.outputs['BSDF'], mix.inputs[2])
                tree.links.new(mix.outputs['Shader'], out.inputs['Surface'])
            elif not on and 'xray_mix' in tree.nodes:
                out = next(n for n in tree.nodes if n.type == 'OUTPUT_MATERIAL')
                bsdf = next(n for n in tree.nodes if n.type == 'BSDF_PRINCIPLED')
                tree.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
                tree.nodes.remove(tree.nodes['xray_mix'])


done = []
only = args.get('only')
low, high = bounds()
height = high.z - low.z
centre = Vector(((low.x + high.x) / 2, (low.y + high.y) / 2, (low.z + high.z) / 2))
started = time.time()
for name, spec in POSES.items():
    if only and name not in only:
        continue
    if name == 'fist':
        pose(spec)
        fist_pose()
        pose_hold = True
        # a hand close-up: the left hand, at its place
        hand = rig.matrix_world @ rig.pose.bones[P + 'LeftHand'].head
        shoot(f'{OUT}/{name}_hand.jpg', hand, 0.45, 0)
        shoot(f'{OUT}/{name}_handside.jpg', hand, 0.45, 90)
        done.append(f'{name}_hand')
        continue
    pose(spec)
    low2, high2 = bounds()
    c = Vector(((low2.x + high2.x) / 2, (low2.y + high2.y) / 2, (low2.z + high2.z) / 2))
    scale = max(high2.z - low2.z, high2.x - low2.x) * 1.12
    shoot(f'{OUT}/{name}_front.jpg', c, scale, 0)
    shoot(f'{OUT}/{name}_side.jpg', c, scale, 90)
    done.append(name)
    if name in ('rest', 'arms down', 'arms up', 'bend forward'):
        # the bust and the shoulders close
        chest = rig.matrix_world @ rig.pose.bones[P + 'Spine2'].head
        shoot(f'{OUT}/{name}_chest.jpg', chest + Vector((0, 0, 0.05)), 0.62, 0)
        shoot(f'{OUT}/{name}_chest45.jpg', chest + Vector((0, 0, 0.05)), 0.62, 40)
        done.append(name + '_chest')
        if args.get('xray'):
            xray(True)
            shoot(f'{OUT}/{name}_chestxray.jpg', chest + Vector((0, 0, 0.05)), 0.62, 0)
            shoot(f'{OUT}/{name}_chestxray45.jpg', chest + Vector((0, 0, 0.05)), 0.62, 60)
            xray(False)
        if name == 'rest':
            hips = rig.matrix_world @ rig.pose.bones[P + 'Hips'].head
            shoot(f'{OUT}/rest_hips.jpg', hips, 0.55, 0)
            shoot(f'{OUT}/rest_hips45.jpg', hips, 0.55, 40)
            shoot(f'{OUT}/rest_hipsback.jpg', hips, 0.55, 180)
            shoot(f'{OUT}/rest_chestback.jpg', chest + Vector((0, 0, 0.05)), 0.62, 180)
            shoot(f'{OUT}/rest_chestside.jpg', chest + Vector((0, 0, 0.0)), 0.62, 90)
            shoot(f'{OUT}/rest_hipsside.jpg', hips, 0.55, 90)
if args.get('faces'):
    pose({})
    head = rig.matrix_world @ rig.pose.bones[P + 'Head'].head + Vector((0, 0, 0.09))
    for shape in FACE_TESTS:
        for o in meshes:
            keys = o.data.shape_keys
            if keys:
                for k in keys.key_blocks:
                    k.value = 0.0
                if shape in keys.key_blocks:
                    keys.key_blocks[shape].value = 1.0
        shoot(f'{OUT}/face_{shape}.jpg', head, 0.26, 0)
        if shape in ('jawOpen', 'viseme_aa', 'blink', 'mouthFunnel'):
            shoot(f'{OUT}/face_{shape}_side.jpg', head, 0.26, 70)
        if shape in ('jawOpen', 'viseme_aa', 'tongueOut', 'viseme_FF', 'viseme_TH'):
            xray(True)
            shoot(f'{OUT}/face_{shape}_xray.jpg', head - Vector((0, 0.07, 0.03)), 0.2, 90)
            xray(False)
        done.append('face_' + shape)
json.dump({'done': done, 'device': device, 'seconds': round(time.time() - started, 1)}, open(f'{OUT}/posetest.json', 'w'))
