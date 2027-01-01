"""Bake bounded, synchronized shoulder-volume morphs for one motion clip."""
import json
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, '/engine')
from gltf_import import import_connected
from shoulder_recipe import ACTIVE_PREFIX, RECIPE_ID, RECIPE_PROPERTY, frame as shoulder_frame, weights as shoulder_weights


args = json.load(open(sys.argv[sys.argv.index('--') + 1]))
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = 30
import_connected(args['clip'], required=True)
rigs = [obj for obj in scene.objects if obj.type == 'ARMATURE']
meshes = [obj for obj in scene.objects if obj.type == 'MESH']
if len(rigs) != 1 or not meshes:
    raise ValueError('Shoulder correction requires one rig and skinned meshes')
rig = rigs[0]
if rig.get(RECIPE_PROPERTY) not in (None, RECIPE_ID):
    raise ValueError('Clip declares an unsupported shoulder recipe')
if not rig.animation_data or not rig.animation_data.action:
    raise ValueError('Shoulder correction requires one active body motion')
action = rig.animation_data.action
first, last = (int(round(value)) for value in action.frame_range)
if last <= first:
    raise ValueError('Shoulder correction requires a multi-frame motion')
token_value = args.get('token')
if not isinstance(token_value, str):
    raise ValueError('Shoulder correction requires a source clip token')
token = ''.join(character for character in token_value if character.isalnum())[:32]
if not token:
    raise ValueError('Shoulder correction requires a source clip token')

body = max(meshes, key=lambda obj: len(obj.data.vertices))
arm_world = np.asarray(rig.matrix_world, dtype=np.float64)
geometry = shoulder_frame(rig, body)
height = geometry['height']


parts = []
for obj in meshes:
    modifiers = [modifier for modifier in obj.modifiers if modifier.type == 'ARMATURE' and modifier.object == rig]
    if not modifiers:
        continue
    if len(modifiers) != 1 or any(modifier.show_viewport and modifier.type != 'ARMATURE' for modifier in obj.modifiers):
        raise ValueError(f'{obj.name} has unsupported modifiers for a shoulder corrective')
    if obj.data.shape_keys:
        keys = obj.data.shape_keys
        if keys.animation_data or any(abs(key.value) > 1e-8 for key in keys.key_blocks if key.name != 'Basis'):
            raise ValueError('Compose facial animation after shoulder correction')
    base = np.asarray([vertex.co[:] for vertex in obj.data.vertices], dtype=np.float64)
    matrix = np.asarray(obj.matrix_world, dtype=np.float64)
    world = base @ matrix[:3, :3].T + matrix[:3, 3]
    blend = shoulder_weights(world, geometry)
    selected = np.flatnonzero(blend > 1e-7)
    if not len(selected):
        continue
    names = {group.index: group.name for group in obj.vertex_groups if group.name in rig.data.bones}
    weights = []
    for index in selected:
        influences = {names[group.group]: float(group.weight) for group in obj.data.vertices[index].groups
                      if group.group in names and group.weight > 0}
        total = sum(influences.values())
        if total <= 1e-12 or len(influences) > 4:
            raise ValueError(f'{obj.name} contains invalid deform weights')
        weights.append({name: value / total for name, value in influences.items()})
    if not obj.data.shape_keys:
        obj.shape_key_add(name='Basis', from_mix=False)
    parts.append({'object': obj, 'modifier': modifiers[0], 'base': base, 'indices': selected,
                  'blend': blend[selected], 'weights': weights, 'keys': []})
if not parts or not any(part['object'] == body for part in parts):
    raise ValueError('Shoulder correction found no weighted body surface')


def evaluated(part, preserve):
    part['modifier'].use_deform_preserve_volume = preserve
    bpy.context.view_layer.update()
    obj = part['object'].evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = obj.to_mesh()
    try:
        if len(mesh.vertices) != len(part['base']):
            raise ValueError('Shoulder corrective cannot change topology')
        points = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get('co', points)
        return points.reshape(-1, 3).astype(np.float64)[part['indices']]
    finally:
        obj.to_mesh_clear()


def jacobians(part):
    obj_matrix = np.asarray(part['object'].matrix_world, dtype=np.float64)
    inverse_obj = np.linalg.inv(obj_matrix)
    inverse_arm = np.linalg.inv(arm_world)
    names = {name for group in part['weights'] for name in group}
    transforms = {name: (inverse_obj @ arm_world @ np.asarray(rig.pose.bones[name].matrix) @
                         np.linalg.inv(np.asarray(rig.data.bones[name].matrix_local)) @ inverse_arm @ obj_matrix)[:3, :3]
                  for name in names}
    return np.asarray([sum(value * transforms[name] for name, value in group.items()) for group in part['weights']])


step = max(1, int(args.get('sampleStep', 6)))
frames = list(range(first, last + 1, step))
if frames[-1] != last:
    frames.append(last)
maximum_condition, maximum_delta = 0., 0.
for frame in frames:
    scene.frame_set(frame)
    for number, part in enumerate(parts):
        linear = evaluated(part, False)
        desired = (evaluated(part, True) - linear) * part['blend'][:, None]
        matrix = jacobians(part)
        singular = np.linalg.svd(matrix, compute_uv=False)
        condition = singular[:, 0] / np.maximum(singular[:, -1], 1e-20)
        maximum_condition = max(maximum_condition, float(condition.max()))
        if np.any(condition > 100):
            raise ValueError('Shoulder corrective has an ill-conditioned skin transform')
        movement_world = desired @ np.asarray(part['object'].matrix_world, dtype=np.float64)[:3, :3].T
        maximum_delta = max(maximum_delta, float(np.linalg.norm(movement_world, axis=1).max() / height))
        if maximum_delta > .03:
            raise ValueError('Shoulder corrective exceeds its displacement bound')
        delta = np.linalg.solve(matrix, desired[..., None])[..., 0]
        key = part['object'].shape_key_add(name=f'__shoulder_{token}_{number}_{frame:04d}', from_mix=False)
        points = part['base'].copy()
        points[part['indices']] += delta
        key.data.foreach_set('co', points.astype(np.float32).ravel())
        key.value = 0
        part['keys'].append(key)
for part_index, part in enumerate(parts):
    part['modifier'].use_deform_preserve_volume = False
    for index, key in enumerate(part['keys']):
        samples = [(frames[index], 1)]
        if index:
            samples.insert(0, (frames[index - 1], 0))
        if index + 1 < len(frames):
            samples.append((frames[index + 1], 0))
        for frame, value in samples:
            key.value = value
            key.keyframe_insert(data_path='value', frame=frame)
    marker = part['object'].shape_key_add(name=f'{ACTIVE_PREFIX}{token}_{part_index}', from_mix=False)
    part['marker'] = marker.name
    for frame in (first, last):
        marker.value = 1
        marker.keyframe_insert(data_path='value', frame=frame)
    part['keys'].append(marker)
    key_data = part['object'].data.shape_keys
    key_action = key_data.animation_data.action
    for layer in key_action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                for curve in bag.fcurves:
                    for point in curve.keyframe_points:
                        point.interpolation = 'LINEAR'
    key_data.animation_data.action = None
    track = key_data.animation_data.nla_tracks.new()
    track.name = action.name
    track.strips.new(action.name, first, key_action).extrapolation = 'NOTHING'
    part['track'] = track
rig.animation_data.action = None
for track in list(rig.animation_data.nla_tracks):
    rig.animation_data.nla_tracks.remove(track)
track = rig.animation_data.nla_tracks.new()
track.name = action.name
track.strips.new(action.name, first, action).extrapolation = 'NOTHING'
before_errors, after_errors = [], []
for frame in range(first, last + 1):
    for part in parts:
        part['track'].mute = True
        for key in part['keys']:
            key.value = 0
        scene.frame_set(frame)
        linear = evaluated(part, False)
        target = (evaluated(part, True) - linear) * part['blend'][:, None]
        part['modifier'].use_deform_preserve_volume = False
        part['track'].mute = False
        scene.frame_set(frame)
        corrected = evaluated(part, False)
        transform = np.asarray(part['object'].matrix_world, dtype=np.float64)[:3, :3].T
        before_errors.append(np.linalg.norm(target @ transform, axis=1) / height)
        after_errors.append(np.linalg.norm((corrected - linear - target) @ transform, axis=1) / height)
before_errors = np.concatenate(before_errors)
after_errors = np.concatenate(after_errors)
if float(np.max(after_errors)) > .005:
    raise ValueError('Shoulder corrective interpolation exceeds its displacement error bound')
for part in parts:
    for key in part['keys']:
        key.value = 0
scene.frame_set(first - 1)
bpy.ops.object.select_all(action='DESELECT')
for obj in [rig] + meshes:
    obj.select_set(True)
bpy.context.view_layer.objects.active = rig
bpy.ops.export_scene.gltf(filepath=args['out'], export_format='GLB', export_yup=True, use_selection=True,
                          export_animations=True, export_animation_mode='NLA_TRACKS', export_nla_strips=True,
                          export_morph=True, export_morph_normal=True, export_skins=True,
                          export_all_influences=False, export_extras=True)
with open(args['metrics'], 'w') as handle:
    json.dump({'recipeId': RECIPE_ID, 'sampleFrames': frames, 'meshes': {part['object'].name: len(part['indices']) for part in parts},
               'activationMarkers': {part['object'].name: part['marker'] for part in parts},
               'correctiveKeysPerMesh': len(frames), 'maxSkinCondition': maximum_condition,
               'maxMovementHeight': maximum_delta, 'measuredFrames': last - first + 1,
               'targetMovementMeanHeight': float(before_errors.mean()),
               'interpolationErrorP95Height': float(np.quantile(after_errors, .95)),
               'interpolationErrorMaxHeight': float(after_errors.max())}, handle)
