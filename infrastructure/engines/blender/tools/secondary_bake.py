"""Bake secondary motion (a damped spring) into the aistudio:*Breast bones of a clip, keeping mesh, skin, shape keys and materials."""
import json
import math
import shutil
import sys

import bpy
import numpy as np
from mathutils import Matrix, Quaternion

sys.path.insert(0, '/engine')
from secondary import PARAMS as BASE_PARAMS, max_degrees, simulate_clip

args = json.load(open(sys.argv[sys.argv.index('--') + 1]))
# the person's own chest settings go over the defaults
PARAMS = {**BASE_PARAMS, **{key: float(value) for key, value in (args.get('params') or {}).items() if key in BASE_PARAMS and isinstance(value, (int, float)) and not isinstance(value, bool)}}
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = int(args.get('fps', 30))
bpy.ops.import_scene.gltf(filepath=args['clip'], disable_bone_shape=True)
rigs = [obj for obj in scene.objects if obj.type == 'ARMATURE']
meshes = [obj for obj in scene.objects if obj.type == 'MESH']


def plain(name):
    return name.split(':')[-1].replace('mixamorig', '')


def write(metrics):
    with open(args['metrics'], 'w') as handle:
        json.dump(metrics, handle)


breasts = {}
if len(rigs) == 1:
    for bone in rigs[0].data.bones:
        name = plain(bone.name)
        if bone.name.startswith('aistudio:') and name in ('LeftBreast', 'RightBreast'):
            breasts['left' if name == 'LeftBreast' else 'right'] = bone
if not breasts:
    shutil.copy2(args['clip'], args['out'])
    write({'secondary': None})
    sys.exit(0)

arm = rigs[0]
bones = arm.data.bones
hips = next((b for b in bones if plain(b.name) == 'Hips'), None)
tips = {}
for side, bone in breasts.items():
    tip = next((c for c in bone.children if plain(c.name) == plain(bone.name) + "Tip"), None)
    if tip is None or bone.parent is None:
        raise RuntimeError(f'Breast bone {bone.name} needs a parent and a Tip leaf')
    tips[side] = tip
parents = {bone.parent.name for bone in breasts.values()}
if hips is None or len(parents) != 1 or not arm.animation_data or not arm.animation_data.action:
    raise RuntimeError('Secondary motion needs Hips, one shared breast parent and an animated clip')
parent = bones[parents.pop()]
action = arm.animation_data.action
first, last = (int(round(v)) for v in action.frame_range)
fps = scene.render.fps / scene.render.fps_base
frames = list(range(first, last + 1))
parent_mats, hips_mats = [], []
for frame in frames:
    scene.frame_set(frame)
    parent_mats.append(np.array(arm.pose.bones[parent.name].matrix))
    hips_mats.append(np.array(arm.pose.bones[hips.name].matrix))
parent_inverse = parent.matrix_local.inverted()
sides, rests = {}, {}
for side, bone in breasts.items():
    sides[side] = (np.array(parent_inverse @ bone.head_local), np.array(parent_inverse @ tips[side].head_local))
    rests[side] = (parent_inverse @ bone.matrix_local).to_3x3()  # the bone's rest orientation in the parent's
times = [(frame - first) / fps for frame in frames]
quats = simulate_clip(times, np.array(parent_mats), np.array(hips_mats), sides, PARAMS, up=(0, 0, 1),
                      parent_rest=np.array(parent.matrix_local), hips_rest=np.array(hips.matrix_local))
for side, bone in breasts.items():
    pose = arm.pose.bones[bone.name]
    pose.rotation_mode = 'QUATERNION'
    rest = rests[side]
    for frame, (x, y, z, w) in zip(frames, quats[side]):
        local = Quaternion((w, x, y, z)).to_matrix()  # in the parent's frame -> the bone's own frame
        pose.rotation_quaternion = (rest.inverted() @ local @ rest).to_quaternion()
        pose.keyframe_insert('rotation_quaternion', frame=frame)
# the exporter writes NLA tracks: the rig's action and any shape-key action of the same clip go on as one track each, under the clip's name, so they stay one animation
take = action.name
for obj in meshes:
    keys = obj.data.shape_keys
    if keys and keys.animation_data and keys.animation_data.action:
        key_action = keys.animation_data.action
        keys.animation_data.action = None
        for track in list(keys.animation_data.nla_tracks):
            keys.animation_data.nla_tracks.remove(track)
        track = keys.animation_data.nla_tracks.new()
        track.name = take
        track.strips.new(take, first, key_action).extrapolation = 'NOTHING'
arm.animation_data.action = None
for track in list(arm.animation_data.nla_tracks):
    arm.animation_data.nla_tracks.remove(track)
track = arm.animation_data.nla_tracks.new()
track.name = take
track.strips.new(take, first, action).extrapolation = 'NOTHING'
scene.frame_set(first - 1)
bpy.ops.object.select_all(action='DESELECT')
for obj in [arm] + meshes:
    obj.select_set(True)
bpy.context.view_layer.objects.active = arm
bpy.ops.export_scene.gltf(filepath=args['out'], export_format='GLB', export_yup=True, use_selection=True,
                          export_animations=True, export_animation_mode='NLA_TRACKS', export_nla_strips=True,
                          export_morph=True, export_morph_normal=True, export_skins=True,
                          export_all_influences=False, export_extras=True)
write({'secondary': {'bones': [bone.name for bone in breasts.values()], 'frames': len(frames),
                     'maxDegrees': {side: max_degrees(quats[side]) for side in breasts}, 'params': PARAMS}})
