"""Validate a composed speech line against its exact native Face GLB."""
import hashlib
import json
import os
import sys

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, '/engine')
from anatomy.face.tongue import TONGUE_NAMES
from anatomy.face.eye_gaze import gaze_weights
from export.correctives import map_surface
from soma import validate_deform_skeleton


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def check_composition(names, frames, available):
    if 'jawOpen' not in names:
        raise ValueError('Speech composition requires jawOpen')
    jaw = frames[:, names.index('jawOpen')]
    for center in (.25, .5, .75):
        corrective = f'__dentalJaw_{round(center * 100):02d}'
        if corrective in available:
            if corrective not in names:
                raise ValueError(f'Speech composition is missing {corrective}')
            expected = np.maximum(0., 1. - np.abs(jaw - center) / .25)
            if not np.allclose(frames[:, names.index(corrective)], expected, atol=1e-5, rtol=0):
                raise ValueError(f'Speech composition has incorrect {corrective}')
    if any(name.startswith(('__eyeArc_', '__eyeCross_')) for name in available):
        expected_names = set(gaze_weights({}))
        if not expected_names.issubset(available) or not expected_names.issubset(names):
            raise ValueError('Speech composition lacks the complete rigid-gaze targets')
        positions = {name: index for index, name in enumerate(names)}
        for frame in frames:
            values = {name: float(frame[index]) for name, index in positions.items() if name.startswith('eyeLook')}
            if any(not 0. <= value <= 1. for value in values.values()):
                raise ValueError('Speech gaze coefficients are outside the supported range')
            for side in ('Left', 'Right'):
                for first, second in (('In', 'Out'), ('Up', 'Down')):
                    if values.get(f'eyeLook{first}{side}', 0.) > 1e-7 and values.get(f'eyeLook{second}{side}', 0.) > 1e-7:
                        raise ValueError('Speech has opposing eye gaze controls')
            for name, expected in gaze_weights(values).items():
                if abs(float(frame[positions[name]]) - expected) > 1e-5:
                    raise ValueError(f'Speech composition has incorrect {name}')
    for name in (*TONGUE_NAMES, 'tongueOut'):
        if name not in names:
            continue
        channel = frames[:, names.index(name)]
        for center in (.25, .5, .75, 1.):
            corrective = f'__tongueJaw_{name}_{round(center * 100):03d}'
            if corrective not in names:
                raise ValueError(f'Speech composition is missing {corrective}')
            expected = channel * np.maximum(0., 1. - np.abs(jaw - center) / .25)
            if not np.allclose(frames[:, names.index(corrective)], expected, atol=1e-5, rtol=0):
                raise ValueError(f'Speech composition has incorrect {corrective}')


def crown_faces(teeth):
    """Keep disconnected crowns; omit the connected mucosal shell."""
    positions = np.asarray([vertex.co[:] for vertex in teeth.data.vertices])
    span = float(np.max(np.ptp(positions, axis=0)))
    if span <= 0:
        raise ValueError('Dental surface has no extent')
    parent = list(range(len(positions)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def join(a, b):
        a, b = root(a), root(b)
        if a != b:
            parent[b] = a

    positions_seen = {}
    for index, position in enumerate(positions):
        key = tuple(np.round(position / (span * 1e-6)).astype(np.int64))
        if key in positions_seen:
            join(index, positions_seen[key])
        else:
            positions_seen[key] = index
    for edge in teeth.data.edges:
        join(*edge.vertices)
    components = {}
    for index in range(len(positions)):
        components.setdefault(root(index), []).append(index)
    components = sorted(components.values(), key=len, reverse=True)
    if len(components) < 3 or len(components[0]) <= len(components[1]):
        raise ValueError('Cannot distinguish native oral shell from crowns')
    crowns = {index for component in components[1:] for index in component}
    faces = [tuple(poly.vertices) for poly in teeth.data.polygons
             if all(index in crowns for index in poly.vertices)]
    if not faces:
        raise ValueError('Native dental crown faces are unavailable')
    return faces


def match_mesh(source, target, names):
    """Match re-split vertices by position and UV, then verify every morph."""
    source_keys, target_keys = source.data.shape_keys.key_blocks, target.data.shape_keys.key_blocks
    source_points = np.asarray([source.matrix_world @ vertex.co for vertex in source_keys['Basis'].data])
    tolerance = max(float(np.max(np.ptp(source_points, axis=0))) * 8e-6, 1e-9)
    candidates = map_surface(target, source)
    relevant = ['Basis'] + [name for name in names if name in source_keys or name in target_keys]
    for name in relevant:
        if name not in source_keys or name not in target_keys:
            raise ValueError(f'Linked body oral target differs from Face: {target.name} {name}')
        a = np.asarray([source.matrix_world @ vertex.co for vertex in source_keys[name].data])
        b = np.asarray([target.matrix_world @ vertex.co for vertex in target_keys[name].data])
        for index, matches in enumerate(candidates):
            if any(np.max(np.abs(a[match] - b[index])) > tolerance for match in matches):
                raise ValueError(f'Linked body oral morph differs from Face: {target.name} {name} {index}')
    return np.asarray([matches[0] for matches in candidates], dtype=np.int64), tolerance


def validate(mesh_path, curves_path, body_path):
    with open(curves_path, encoding='utf-8') as handle:
        curves = json.load(handle)
    names, frames = curves.get('names'), curves.get('frames')
    if not isinstance(names, list) or not names or len(set(names)) != len(names):
        raise ValueError('Speech curves need distinct channel names')
    frames = np.asarray(frames, dtype=np.float64)
    if frames.ndim != 2 or frames.shape[0] < 2 or frames.shape[1] != len(names) or not np.isfinite(frames).all():
        raise ValueError('Speech curves need finite frames matching channel names')
    fps = float(curves.get('fps', 0))
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('Speech curves need a positive frame rate')
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    bpy.ops.import_scene.gltf(filepath=mesh_path, disable_bone_shape=True)
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH']
    teeth = [obj for obj in meshes if obj.name.split('.')[0] == 'NativeTeeth']
    tongue = [obj for obj in meshes if obj.name.split('.')[0] == 'NativeTongue']
    eyes = [obj for obj in meshes if obj.name.split('.')[0] == 'NativeEyes']
    if len(teeth) != 1 or len(tongue) != 1 or len(eyes) != 1:
        raise ValueError('Speech validation requires one native teeth, tongue and eye mesh')
    teeth, tongue, eyes = teeth[0], tongue[0], eyes[0]
    candidates = [obj for obj in meshes if obj not in (teeth, tongue, eyes) and obj.data.shape_keys]
    if not candidates:
        raise ValueError('Speech validation requires a facial body mesh')
    body = max(candidates, key=lambda obj: len(obj.data.vertices))
    objects = (body, teeth, tongue, eyes)
    if any(not obj.data.shape_keys for obj in objects):
        raise ValueError('Speech validation requires facial shape keys')
    available = {key.name for obj in objects for key in obj.data.shape_keys.key_blocks}
    missing = [name for name in names if name not in available]
    if missing:
        raise ValueError('Speech curves have missing Face targets: ' + ', '.join(missing))
    check_composition(names, frames, available)
    face_objects = objects
    face_rig = body.find_armature()
    if not face_rig or any(obj.find_armature() != face_rig for obj in (teeth, tongue, eyes)):
        raise ValueError('Face oral and eye meshes must share one armature')
    bpy.context.scene.render.fps = 60
    bpy.context.scene.render.fps_base = 1.
    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=body_path, disable_bone_shape=True)
    loaded = [obj for obj in bpy.context.scene.objects if obj not in before]
    rigs = [obj for obj in loaded if obj.type == 'ARMATURE']
    clip_meshes = [obj for obj in loaded if obj.type == 'MESH']
    clip_teeth = [obj for obj in clip_meshes if obj.name.split('.')[0] == 'NativeTeeth']
    clip_tongue = [obj for obj in clip_meshes if obj.name.split('.')[0] == 'NativeTongue']
    clip_eyes = [obj for obj in clip_meshes if obj.name.split('.')[0] == 'NativeEyes']
    candidates = [obj for obj in clip_meshes if obj not in clip_teeth + clip_tongue + clip_eyes and obj.data.shape_keys]
    if len(rigs) != 1 or len(clip_teeth) != 1 or len(clip_tongue) != 1 or len(clip_eyes) != 1 or not candidates:
        raise ValueError('Linked body clip must contain the facial body, teeth, tongue, eyes and one armature')
    rig = rigs[0]
    for current in (face_rig, rig):
        bones = current.data.bones
        validate_deform_skeleton([bone.name for bone in bones],
                                 {bone.name: bone.parent.name if bone.parent else None for bone in bones})
    if set(face_rig.data.bones.keys()) != set(rig.data.bones.keys()):
        raise ValueError('Linked body clip does not have the same declared skeleton')
    for name, bone in face_rig.data.bones.items():
        source = np.asarray(face_rig.matrix_world @ bone.matrix_local)
        target = np.asarray(rig.matrix_world @ rig.data.bones[name].matrix_local)
        if (not np.allclose(source[:3, 3], target[:3, 3], atol=2e-6, rtol=0)
                or (bone.parent.name if bone.parent else None) !=
                   (rig.data.bones[name].parent.name if rig.data.bones[name].parent else None)):
            raise ValueError(f'Linked body clip has a different rest skeleton at {name}')
    body = max(candidates, key=lambda obj: len(obj.data.vertices))
    teeth, tongue, eyes = clip_teeth[0], clip_tongue[0], clip_eyes[0]
    objects = (body, teeth, tongue, eyes)
    if any(obj.find_armature() != rig or not obj.data.shape_keys for obj in objects):
        raise ValueError('Linked body oral and eye meshes must share its armature and retain Face targets')
    mappings = [match_mesh(source, target, names) for source, target in zip(face_objects, objects)]
    animation = rig.animation_data
    action = animation.action if animation else None
    if action:
        first, last = map(float, action.frame_range)
    else:
        strips = [strip for track in animation.nla_tracks for strip in track.strips if strip.action] if animation else []
        if len(strips) != 1:
            raise ValueError('Linked body clip must contain one unambiguous animation')
        first, last = float(strips[0].frame_start), float(strips[0].frame_end)
    if last <= first:
        raise ValueError('Linked body clip animation has no duration')
    old_action = animation.action
    old_mutes = [track.mute for track in animation.nla_tracks]
    animation.action = None
    for track in animation.nla_tracks:
        track.mute = True
    for bone in rig.pose.bones:
        bone.matrix_basis.identity()
    shape_animations = []
    for obj in (*face_objects, *objects):
        animation_data = obj.data.shape_keys.animation_data
        if animation_data:
            shape_animations.append((animation_data, animation_data.action, animation_data.action_slot,
                                     [(track, track.mute) for track in animation_data.nla_tracks]))
            animation_data.action = None
            for track in animation_data.nla_tracks:
                track.mute = True
        for key in obj.data.shape_keys.key_blocks:
            if key.name != 'Basis':
                key.value = 0.
    bpy.context.view_layer.update()
    neutral_graph = bpy.context.evaluated_depsgraph_get()
    for source, target, (mapping, tolerance) in zip(face_objects, objects, mappings):
        evaluated_source, evaluated_target = source.evaluated_get(neutral_graph), target.evaluated_get(neutral_graph)
        source_mesh, target_mesh = evaluated_source.to_mesh(), evaluated_target.to_mesh()
        a = np.asarray([evaluated_source.matrix_world @ vertex.co for vertex in source_mesh.vertices])
        b = np.asarray([evaluated_target.matrix_world @ vertex.co for vertex in target_mesh.vertices])
        evaluated_source.to_mesh_clear()
        evaluated_target.to_mesh_clear()
        if len(a) != len(source.data.vertices) or len(b) != len(target.data.vertices):
            raise ValueError(f'Linked body inverse-bind changes vertex correspondence: {target.name}')
        difference = float(np.max(np.abs(a[mapping] - b)))
        world_roundoff = 4 * np.finfo(np.float32).eps * max(1., float(np.max(np.abs(a))), float(np.max(np.abs(b))))
        neutral_tolerance = max(tolerance, world_roundoff)
        if difference > neutral_tolerance:
            raise ValueError(f'Linked body inverse-bind/neutral geometry differs from Face: {target.name} '
                             f'(max {difference}, tolerance {neutral_tolerance})')
    animation.action = old_action
    for track, mute in zip(animation.nla_tracks, old_mutes):
        track.mute = mute
    for data, action, slot, tracks in shape_animations:
        data.action = action
        if action is not None and slot is not None:
            data.action_slot = slot
        for track, mute in tracks:
            track.mute = mute
    faces = crown_faces(teeth)
    graph = bpy.context.evaluated_depsgraph_get()

    def evaluated(obj):
        obj_eval = obj.evaluated_get(graph)
        mesh = obj_eval.to_mesh()
        points = [obj_eval.matrix_world @ vertex.co for vertex in mesh.vertices]
        polygons = [tuple(poly.vertices) for poly in mesh.polygons]
        obj_eval.to_mesh_clear()
        return points, polygons

    body_hits, crown_hits = [], []
    bounds = []
    oral_indices = set()
    head_bone = rig.pose.bones.get('mixamorig:Head')
    if head_bone is None:
        raise ValueError('Linked body clip has no Head pose bone')
    first_head_rotation = None
    max_head_rotation = 0.
    for sample in range((len(frames) - 1) * 2 + 1):
        index, half = divmod(sample, 2)
        seconds = sample / (fps * 2.)
        frame = first + (seconds * 60.) % (last - first)
        whole = int(np.floor(frame))
        bpy.context.scene.frame_set(whole, subframe=frame - whole)
        values = frames[index] if not half else (frames[index] + frames[index + 1]) * .5
        by_name = dict(zip(names, values))
        for obj in objects:
            for key in obj.data.shape_keys.key_blocks:
                if key.name in by_name:
                    value = float(by_name[key.name])
                    key.slider_min = min(key.slider_min, value)
                    key.slider_max = max(key.slider_max, value)
                    key.value = value
                    if abs(key.value - value) > 1e-6:
                        raise ValueError(f'Blender could not represent speech coefficient {key.name}')
        bpy.context.view_layer.update()
        head_rotation = (rig.matrix_world @ head_bone.matrix).to_quaternion()
        if first_head_rotation is None:
            first_head_rotation = head_rotation.copy()
        max_head_rotation = max(max_head_rotation, first_head_rotation.rotation_difference(head_rotation).angle)
        skin_points, skin_faces = evaluated(body)
        teeth_points, _ = evaluated(teeth)
        tongue_points, tongue_faces = evaluated(tongue)
        surface = BVHTree.FromPolygons(tongue_points, tongue_faces)
        body_hits.append(len(surface.overlap(BVHTree.FromPolygons(skin_points, skin_faces))))
        crown_hits.append(len(surface.overlap(BVHTree.FromPolygons(teeth_points, faces))))
        xyz = np.asarray(tongue_points)
        if not np.isfinite(xyz).all():
            raise ValueError('Speech produces non-finite tongue positions')
        bounds.append((xyz.min(axis=0), xyz.max(axis=0)))
        if len(skin_points) != len(body.data.vertices):
            raise ValueError('Speech body evaluation changed vertex correspondence')
        low, high = bounds[-1]
        padding = (high - low) * .5
        skin_xyz = np.asarray(skin_points)
        oral_indices.update(np.flatnonzero(np.all(skin_xyz >= low - padding, axis=1) &
                                           np.all(skin_xyz <= high + padding, axis=1)).tolist())
    findings = []
    if any(body_hits):
        findings.append('Tongue intersects the body surface in sampled speech poses')
    if any(crown_hits):
        findings.append('Tongue intersects dental crowns in sampled speech poses')
    tongue_low = np.min([item[0] for item in bounds], axis=0)
    tongue_high = np.max([item[1] for item in bounds], axis=0)
    if not oral_indices:
        raise ValueError('No body vertices cover the sampled oral region')
    return {'quality': {'accepted': not findings, 'findings': findings},
            'compositionContract': 'native-tongue-jaw-v1', 'meshSha256': sha256(mesh_path),
            'curvesSha256': sha256(curves_path), 'bodyClipSha256': sha256(body_path),
            'coverage': 'sampled intraoral geometry on the linked body animation',
            'matchedEyeVertices': len(eyes.data.vertices),
            'oralBodyVertices': len(oral_indices), 'frames': len(frames), 'samples': len(body_hits),
            'headMotionRadians': max_head_rotation,
            'fps': fps, 'bodyHitSamples': sum(hit > 0 for hit in body_hits),
            'bodyMaxPairs': max(body_hits), 'crownHitSamples': sum(hit > 0 for hit in crown_hits),
            'crownMaxPairs': max(crown_hits),
            'tongueBounds': {'min': tongue_low.tolist(), 'max': tongue_high.tolist()}}


if __name__ == '__main__':
    args = json.load(open(sys.argv[sys.argv.index('--') + 1], encoding='utf-8'))
    result = validate(args['mesh'], args['curves'], args['body'])
    with open(args['result'], 'w', encoding='utf-8') as handle:
        json.dump(result, handle)
