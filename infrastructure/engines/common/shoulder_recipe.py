"""Shared bounded shoulder blend for preview, authoring and motion baking."""
import json

import bpy
import numpy as np


RECIPE_ID = 'aistudio-shoulder-blend-v1'
RECIPE_PROPERTY = 'aistudio_shoulder_recipe'
GROUP_NAME = '__aistudio_shoulder_blend'
MODIFIER_NAME = '__aistudio_shoulder_volume'
ACTIVE_PREFIX = '__shoulder_active_'
CORRECTIVE_PREFIX = '__shoulder_'


def smooth(value):
    value = np.clip(value, 0, 1)
    return value * value * (3 - 2 * value)


def frame(rig, body):
    point = lambda name: np.asarray(rig.matrix_world @ rig.data.bones['mixamorig:' + name].head_local)
    up = point('Head') - point('Hips')
    up_length = np.linalg.norm(up)
    if up_length <= 1e-12:
        raise ValueError('Shoulder recipe requires a body up direction')
    up /= up_length
    left = point('LeftUpLeg') - point('RightUpLeg')
    left -= up * np.dot(left, up)
    left_length = np.linalg.norm(left)
    if left_length <= 1e-12:
        raise ValueError('Shoulder recipe requires a body left direction')
    left /= left_length
    points = np.asarray([tuple(body.matrix_world @ vertex.co) for vertex in body.data.vertices])
    height = float(np.ptp(points @ up))
    if height <= 1e-9:
        raise ValueError('Shoulder recipe requires a nonzero body height')
    return {'height': height, 'left': left, 'neck': point('Neck'),
            'shoulders': {side: point(side + 'Arm') for side in ('Left', 'Right')}}


def weights(world, geometry):
    world = np.asarray(world, dtype=np.float64)
    height, left, neck = geometry['height'], geometry['left'], geometry['neck']
    blend = np.zeros(len(world), dtype=np.float64)
    for side, direction in (('Left', left), ('Right', -left)):
        distance = np.linalg.norm(world - geometry['shoulders'][side], axis=1) / height
        lateral = (world - neck) @ direction / height
        blend = np.maximum(blend, .55 * smooth((.14 - distance) / .07) * smooth((lateral - .06) / .08))
    return blend


NEUTRAL_TRACK = '__aistudio_shoulder_neutral'


def ensure_neutral_track(keys, names):
    """Place a data-only zero baseline below shoulder performance tracks."""
    names = [name for name in names if name.startswith(CORRECTIVE_PREFIX)]
    if not names:
        return
    data = keys.animation_data_create()
    track = data.nla_tracks.get(NEUTRAL_TRACK)
    if track is None:
        track = data.nla_tracks.new()
        track.name = NEUTRAL_TRACK
        action = bpy.data.actions.new(NEUTRAL_TRACK)
        strip = track.strips.new(NEUTRAL_TRACK, 0, action)
        strip.extrapolation = 'HOLD'
    else:
        if len(track.strips) != 1 or track.strips[0].action is None:
            raise ValueError('Shoulder neutral baseline is invalid')
        action = track.strips[0].action
    old_action, old_slot = data.action, data.action_slot
    data.action = action
    for name in names:
        path = f'key_blocks[{json.dumps(name)}].value'
        curve = action.fcurve_ensure_for_datablock(keys, path)
        if not curve.keyframe_points:
            curve.keyframe_points.insert(0, 0.)
            curve.keyframe_points.insert(1, 0.)
            for point in curve.keyframe_points:
                point.interpolation = 'CONSTANT'
            curve.update()
    slot = data.action_slot
    data.action = old_action
    if old_action and old_slot:
        data.action_slot = old_slot
    track.strips[0].action_slot = slot


def install_live(rig, meshes):
    """Install a self-contained Blender blend; baked takes disable it by marker."""
    if rig.get(RECIPE_PROPERTY) != RECIPE_ID:
        return {}
    if not meshes:
        raise ValueError('Shoulder recipe requires skinned meshes')
    geometry = frame(rig, max(meshes, key=lambda obj: len(obj.data.vertices)))
    installed = {}
    for obj in meshes:
        existing = obj.modifiers.get(MODIFIER_NAME)
        if existing:
            raise ValueError(f'{obj.name} already has a shoulder recipe modifier')
        armatures = [modifier for modifier in obj.modifiers if modifier.type == 'ARMATURE' and modifier.object == rig]
        if not armatures:
            continue
        if len(armatures) != 1:
            raise ValueError(f'{obj.name} has multiple base armature modifiers')
        world = np.asarray([tuple(obj.matrix_world @ vertex.co) for vertex in obj.data.vertices])
        blend = weights(world, geometry)
        selected = np.flatnonzero(blend > 1e-7)
        if not len(selected):
            continue
        group = obj.vertex_groups.get(GROUP_NAME) or obj.vertex_groups.new(name=GROUP_NAME)
        for index in selected:
            group.add([int(index)], float(blend[index]), 'REPLACE')
        armatures[0].use_deform_preserve_volume = False
        modifier = obj.modifiers.new(MODIFIER_NAME, 'ARMATURE')
        modifier.object = rig
        modifier.use_deform_preserve_volume = True
        modifier.use_multi_modifier = True
        modifier.vertex_group = group.name
        keys = obj.data.shape_keys
        correctives = [key for key in keys.key_blocks if key.name.startswith(CORRECTIVE_PREFIX)] if keys else []
        markers = [key.name for key in correctives if key.name.startswith(ACTIVE_PREFIX)]
        if markers:
            if not keys.animation_data or not keys.animation_data.nla_tracks.get(NEUTRAL_TRACK):
                raise ValueError('Shoulder correctives require an authoring neutral baseline')
            for channel in ('show_viewport', 'show_render'):
                driver = modifier.driver_add(channel).driver
                driver.type = 'SCRIPTED'
                terms = []
                for index, name in enumerate(markers):
                    variable = driver.variables.new()
                    variable.name = f'm{index}'
                    variable.type = 'SINGLE_PROP'
                    variable.targets[0].id_type = 'KEY'
                    variable.targets[0].id = keys
                    variable.targets[0].data_path = f'key_blocks["{name}"].value'
                    terms.append(variable.name)
                driver.expression = '1.0 if (' + '+'.join(terms) + ') < 0.5 else 0.0'
        installed[obj.name] = len(selected)
    return installed


def remove_live(meshes):
    for obj in meshes:
        modifier = obj.modifiers.get(MODIFIER_NAME)
        if modifier:
            obj.modifiers.remove(modifier)
        keys = obj.data.shape_keys
        if keys:
            if keys.animation_data:
                track = keys.animation_data.nla_tracks.get(NEUTRAL_TRACK)
                if track:
                    keys.animation_data.nla_tracks.remove(track)
            for key in keys.key_blocks:
                if key.name.startswith(CORRECTIVE_PREFIX):
                    try:
                        key.driver_remove('mute')
                    except (TypeError, RuntimeError):
                        pass
                    key.mute = False
