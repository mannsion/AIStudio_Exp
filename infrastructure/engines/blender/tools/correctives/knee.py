"""Bake a clip-specific, portable knee-volume correction into an LBS GLB."""
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

args = json.load(open(sys.argv[sys.argv.index('--') + 1]))
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = 30
bpy.ops.import_scene.gltf(filepath=args['clip'], disable_bone_shape=True)
rigs = [obj for obj in scene.objects if obj.type == 'ARMATURE']
meshes = [obj for obj in scene.objects if obj.type == 'MESH']
if len(rigs) != 1 or not meshes:
    raise RuntimeError('Knee correction needs one animated rig and body mesh')
arm = rigs[0]
body = max(meshes, key=lambda obj: len(obj.data.vertices))
mods = [mod for mod in body.modifiers if mod.type == 'ARMATURE' and mod.object == arm]
if len(mods) != 1 or not arm.animation_data or not arm.animation_data.action:
    raise RuntimeError('Knee correction needs one body skin and an active motion')
modifier = mods[0]
action = arm.animation_data.action
first, last = (int(round(value)) for value in action.frame_range)
if last <= first:
    raise RuntimeError('Knee correction needs a multi-frame motion')
if not body.data.shape_keys:
    body.shape_key_add(name='Basis', from_mix=False)
for key in body.data.shape_keys.key_blocks:
    if key.name != 'Basis':
        key.value = 0
base = np.array([vertex.co[:] for vertex in body.data.vertices], dtype=np.float64)
height = float(max(body.dimensions))
if height <= 1e-9:
    raise RuntimeError('Knee correction needs a nonzero body size')
bone_names = {group.index: group.name for group in body.vertex_groups if group.name in arm.data.bones}
world_to_body = body.matrix_world.inverted()
front = world_to_body.to_3x3() @ Vector((0, -1, 0))
front.normalize()
front = np.asarray(front)
knees = {side: np.asarray(world_to_body @ (arm.matrix_world @ arm.data.bones[f'mixamorig:{side}Leg'].head_local))
         for side in ('Left', 'Right')}
indices, weights, blend = [], [], []
for vertex in body.data.vertices:
    influence = {bone_names[group.group]: float(group.weight) for group in vertex.groups if group.group in bone_names and group.weight > 0}
    best = 0.0
    for side in ('Left', 'Right'):
        strength = min(influence.get(f'mixamorig:{side}UpLeg', 0), influence.get(f'mixamorig:{side}Leg', 0))
        t = np.clip((strength - .005) / .045, 0, 1)
        facing = np.dot(base[vertex.index] - knees[side], front) / height
        f = np.clip((facing + .01) / .025, 0, 1)
        best = max(best, t * t * (3 - 2 * t) * f * f * (3 - 2 * f))
    if best > 1e-6:
        total = sum(influence.values())
        indices.append(vertex.index)
        weights.append({name: value / total for name, value in influence.items()})
        blend.append(best)
indices = np.asarray(indices, dtype=np.int64)
blend = np.asarray(blend, dtype=np.float64)
if not len(indices):
    raise RuntimeError('No front-of-knee vertices have shared thigh/shin weights')


def evaluated(preserve):
    modifier.use_deform_preserve_volume = preserve
    bpy.context.view_layer.update()
    obj = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = obj.to_mesh()
    try:
        if len(mesh.vertices) != len(base):
            raise RuntimeError('Knee correction cannot use a topology-changing body modifier')
        points = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get('co', points)
        return points.reshape(-1, 3).astype(np.float64)[indices]
    finally:
        obj.to_mesh_clear()


def jacobians():
    a = np.asarray(body.matrix_world, dtype=np.float64)
    b = np.asarray(arm.matrix_world, dtype=np.float64)
    transforms = {name: (np.linalg.inv(a) @ b @ np.asarray(arm.pose.bones[name].matrix) @
                         np.linalg.inv(np.asarray(arm.data.bones[name].matrix_local)) @ np.linalg.inv(b) @ a)[:3, :3]
                  for name in {name for group in weights for name in group}}
    return np.asarray([sum(value * transforms[name] for name, value in group.items()) for group in weights])


step = max(1, int(args.get('sampleStep', 6)))
frames = list(range(first, last + 1, step))
if frames[-1] != last:
    frames.append(last)
token_value = args.get('token')
if not isinstance(token_value, str):
    raise ValueError('Knee correction requires a source clip token')
token = ''.join(c for c in token_value if c.isalnum())[:32]
if not token:
    raise ValueError('Knee correction requires a clip token')
keys, maximum_condition = [], 0.0
for frame in frames:
    scene.frame_set(frame)
    lbs = evaluated(False)
    desired = (evaluated(True) - lbs) * blend[:, None]
    matrix = jacobians()
    singular = np.linalg.svd(matrix, compute_uv=False)
    condition = singular[:, 0] / np.maximum(singular[:, -1], 1e-20)
    maximum_condition = max(maximum_condition, float(condition.max()))
    if np.any(condition > 100):
        raise RuntimeError('Knee correction has an ill-conditioned skin transform')
    delta = np.linalg.solve(matrix, desired[..., None])[..., 0]
    key = body.shape_key_add(name=f'__knee_{token}_{frame:04d}', from_mix=False)
    points = base.copy()
    points[indices] += delta
    key.data.foreach_set('co', points.astype(np.float32).ravel())
    key.value = 0
    keys.append(key)
modifier.use_deform_preserve_volume = False
for index, key in enumerate(keys):
    samples = [(frames[index], 1)]
    if index:
        samples.insert(0, (frames[index - 1], 0))
    if index + 1 < len(frames):
        samples.append((frames[index + 1], 0))
    for frame, value in samples:
        key.value = value
        key.keyframe_insert(data_path='value', frame=frame)
key_action = body.data.shape_keys.animation_data.action
for layer in key_action.layers:
    for strip in layer.strips:
        for bag in strip.channelbags:
            for curve in bag.fcurves:
                for point in curve.keyframe_points:
                    point.interpolation = 'LINEAR'
body.data.shape_keys.animation_data.action = None
track = body.data.shape_keys.animation_data.nla_tracks.new()
track.name = action.name
track.strips.new(action.name, first, key_action).extrapolation = 'NOTHING'
shape_track = track
arm.animation_data.action = None
for existing in list(arm.animation_data.nla_tracks):
    arm.animation_data.nla_tracks.remove(existing)
track = arm.animation_data.nla_tracks.new()
track.name = action.name
track.strips.new(action.name, first, action).extrapolation = 'NOTHING'
before_errors, after_errors = [], []
for frame in range(first, last + 1):
    shape_track.mute = True
    for key in keys:
        key.value = 0
    scene.frame_set(frame)
    uncorrected = evaluated(False)
    reference = evaluated(True)
    target = (reference - uncorrected) * blend[:, None]
    modifier.use_deform_preserve_volume = False
    shape_track.mute = False
    scene.frame_set(frame)
    corrected = evaluated(False)
    before_errors.append(np.linalg.norm(target, axis=1))
    after_errors.append(np.linalg.norm((corrected - uncorrected) - target, axis=1))
before_errors = np.concatenate(before_errors)
after_errors = np.concatenate(after_errors)
for key in keys:
    key.value = 0
scene.frame_set(first - 1)
bpy.ops.object.select_all(action='DESELECT')
for obj in [arm] + meshes:
    obj.select_set(True)
bpy.context.view_layer.objects.active = arm
bpy.ops.export_scene.gltf(filepath=args['out'], export_format='GLB', export_yup=True, use_selection=True,
                          export_animations=True, export_animation_mode='NLA_TRACKS', export_nla_strips=True,
                          export_morph=True, export_morph_normal=True, export_skins=True,
                          export_all_influences=False, export_extras=True)
with open(args['metrics'], 'w') as handle:
    json.dump({'sampleFrames': frames, 'correctiveKeys': len(keys), 'correctedVertices': len(indices),
               'maxSkinCondition': maximum_condition,
               'posedErrorBeforeMeanHeight': float(before_errors.mean() / height),
               'posedErrorAfterMeanHeight': float(after_errors.mean() / height),
               'posedErrorAfterP95Height': float(np.quantile(after_errors, .95) / height),
               'posedErrorAfterMaxHeight': float(after_errors.max() / height),
               'measuredFrames': last - first + 1}, handle)
