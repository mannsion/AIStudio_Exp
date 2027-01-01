"""Transfer clip-specific morphs only across the same neutral UV surface."""
from collections import defaultdict
import hashlib
import json

import bpy
import numpy as np
from mathutils.kdtree import KDTree
from shoulder_recipe import ensure_neutral_track


PREFIX = ('__knee_', '__shoulder_')


def _uv_sets(mesh):
    if not mesh.uv_layers.active:
        raise ValueError('Corrective surface has no UV coordinates')
    result = [set() for _ in mesh.vertices]
    uv = mesh.uv_layers.active.data
    for loop in mesh.loops:
        result[loop.vertex_index].add(tuple(float(x) for x in uv[loop.index].uv))
    return result


def _basis(obj):
    keys = obj.data.shape_keys
    data = keys.key_blocks['Basis'].data if keys else obj.data.vertices
    points = np.empty(len(data) * 3, dtype=np.float64)
    data.foreach_get('co', points)
    return points.reshape(-1, 3)


def _world(obj, points):
    matrix = np.asarray(obj.matrix_world, dtype=np.float64)
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def map_surface(source, target):
    """Map every clip vertex to an exactly corresponding target UV surface."""
    source_mesh, target_mesh = source.data, target.data
    if len(source_mesh.polygons) != len(target_mesh.polygons):
        raise ValueError('Corrective surface has a different face count')
    if any(len(face.vertices) != 3 for face in source_mesh.polygons) or any(len(face.vertices) != 3 for face in target_mesh.polygons):
        raise ValueError('Corrective matching requires triangulated surfaces')
    source_points, target_points = _world(source, _basis(source)), _world(target, _basis(target))
    if not np.isfinite(source_points).all() or not np.isfinite(target_points).all():
        raise ValueError('Corrective surface has non-finite positions')
    extent = max(float(np.ptp(target_points, axis=0).max()), 1e-9)
    tolerance, uv_tolerance = extent * 8e-6, 2e-6
    source_uv, target_uv = _uv_sets(source_mesh), _uv_sets(target_mesh)
    tree = KDTree(len(target_points))
    for index, point in enumerate(target_points):
        tree.insert(point, index)
    tree.balance()
    candidates_of = []
    parent = np.arange(len(target_points), dtype=np.int64)

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return int(index)

    for index, point in enumerate(source_points):
        if not source_uv[index]:
            raise ValueError(f'Corrective vertex {index} has no UV coordinate')
        candidates = []
        for _, target_index, distance in tree.find_range(point, tolerance):
            if all(any(abs(u - x) <= uv_tolerance and abs(v - y) <= uv_tolerance
                       for x, y in target_uv[target_index]) for u, v in source_uv[index]):
                candidates.append((distance, target_index))
        if not candidates:
            raise ValueError(f'Corrective vertex {index} has no matching position and UV')
        candidates.sort()
        # Render-normal splits can have exactly the same position and UV.
        # Treat those as one surface point, but later require identical deltas.
        selected = [target_index for distance, target_index in candidates if distance - candidates[0][0] <= extent * 1e-8]
        if any(np.linalg.norm(target_points[target_index] - target_points[selected[0]]) > extent * 2e-6
               for target_index in selected[1:]):
            raise ValueError(f'Corrective vertex {index} has geometrically distinct ambiguous matches')
        candidates_of.append(selected)
        first = root(selected[0])
        for target_index in selected[1:]:
            parent[root(target_index)] = first
    mapped = [root(candidates[0]) for candidates in candidates_of]
    def chart_faces(mesh, canonical):
        groups = defaultdict(list)
        uv = mesh.uv_layers.active.data
        for face in mesh.polygons:
            corners = sorted((canonical(int(vertex)), *map(float, uv[loop].uv))
                             for vertex, loop in zip(face.vertices, face.loop_indices))
            groups[tuple(corner[0] for corner in corners)].append(corners)
        return groups

    source_faces = chart_faces(source_mesh, lambda index: mapped[index])
    target_faces = chart_faces(target_mesh, root)
    if source_faces.keys() != target_faces.keys():
        raise ValueError('Corrective triangles do not exactly match the target surface')
    for signature, faces in source_faces.items():
        remaining = target_faces[signature]
        if len(faces) != len(remaining):
            raise ValueError('Corrective triangle multiplicity differs from the target surface')
        for face in faces:
            match = next((index for index, candidate in enumerate(remaining)
                          if all(abs(a[1] - b[1]) <= uv_tolerance and abs(a[2] - b[2]) <= uv_tolerance
                                 for a, b in zip(face, candidate))), None)
            if match is None:
                raise ValueError('Corrective triangle UV corners do not match the target surface')
            remaining.pop(match)
    members = {}
    for index in range(len(target_points)):
        members.setdefault(root(index), []).append(index)
    return [members[index] for index in mapped]


def transfer(source, targets):
    """Copy corrective deltas, retaining all existing target shape keys."""
    keys = source.data.shape_keys
    names = [key.name for key in keys.key_blocks if key.name.startswith(PREFIX)] if keys else []
    if not names:
        return None
    matches, reasons = [], []
    for target in targets:
        try:
            matches.append((target, map_surface(source, target)))
        except ValueError as error:
            reasons.append(str(error))
    if len(matches) != 1:
        raise ValueError(f'Corrective must match exactly one body surface; found {len(matches)}: {reasons}')
    target, mapped = matches[0]
    if not target.data.shape_keys:
        target.shape_key_add(name='Basis', from_mix=False)
    if any(name in target.data.shape_keys.key_blocks for name in names):
        raise ValueError('Corrective morph names must be unique across clips')
    source_basis, target_basis = _basis(source), _basis(target)
    transform = np.asarray(target.matrix_world.inverted().to_3x3() @ source.matrix_world.to_3x3(), dtype=np.float64)
    for name in names:
        data = np.empty(len(source_basis) * 3, dtype=np.float64)
        keys.key_blocks[name].data.foreach_get('co', data)
        delta = (data.reshape(-1, 3) - source_basis) @ transform.T
        output = np.zeros_like(target_basis)
        assigned = np.zeros(len(target_basis), dtype=bool)
        for source_index, target_indices in enumerate(mapped):
            for target_index in target_indices:
                if assigned[target_index] and np.linalg.norm(output[target_index] - delta[source_index]) > 1e-7:
                    raise ValueError(f'Corrective {name} has conflicting deltas at a merged vertex')
                output[target_index] = delta[source_index]
                assigned[target_index] = True
        key = target.shape_key_add(name=name, from_mix=False)
        key.value = 0.0
        key.data.foreach_set('co', (target_basis + output).ravel())
    return target, names


def copy_action(source_keys, target_keys, action, slot, names, clip_name):
    """Copy only corrective curves without changing their keyframe times."""
    ensure_neutral_track(target_keys, names)
    allowed = {f'key_blocks[{json.dumps(name)}].value' for name in names}
    curves = [curve for layer in action.layers for strip in layer.strips for bag in strip.channelbags
              if bag.slot == slot for curve in bag.fcurves if curve.data_path in allowed]
    if {curve.data_path for curve in curves} != allowed:
        raise ValueError('Corrective clip is missing one or more weight curves')
    result = bpy.data.actions.new(clip_name + '_correctives')
    result.use_fake_user = True
    target_keys.animation_data_create()
    target_keys.animation_data.action = result
    for old in curves:
        new = result.fcurve_ensure_for_datablock(target_keys, old.data_path, index=old.array_index)
        _copy_curve(old, new)
    target_keys.animation_data.action = None
    track = target_keys.animation_data.nla_tracks.new()
    track.name = clip_name
    track.strips.new(clip_name, int(result.frame_range[0]), result).extrapolation = 'NOTHING'
    return result


def _copy_curve(old, new):
    new.keyframe_points.add(len(old.keyframe_points))
    for source_point, target_point in zip(old.keyframe_points, new.keyframe_points):
        target_point.co = source_point.co
        target_point.interpolation = source_point.interpolation
        target_point.handle_left_type = source_point.handle_left_type
        target_point.handle_right_type = source_point.handle_right_type
        target_point.handle_left = source_point.handle_left
        target_point.handle_right = source_point.handle_right
    new.extrapolation = old.extrapolation
    new.update()


def add_fbx_drivers(armature, obj, clip_action, clip_slot, source, names):
    """Let the FBX exporter sample skeleton and corrective in the same strip.

    Blender's FBX writer samples object NLA strips independently, so separate
    body and Key strips with the same name do not form one combined take.
    """
    if clip_slot is None:
        raise ValueError('Corrective FBX export requires the armature action slot')
    curves = {curve.data_path: curve for layer in source.layers for strip in layer.strips
              for bag in strip.channelbags for curve in bag.fcurves}
    armature.animation_data.action = clip_action
    armature.animation_data.action_slot = clip_slot
    for name in names:
        old = curves[f'key_blocks[{json.dumps(name)}].value']
        digest = hashlib.sha256((obj.name + '\0' + name).encode()).hexdigest()[:24]
        prop = 'aistudio_corrective_' + digest
        armature[prop] = 0.0
        new = clip_action.fcurve_ensure_for_datablock(armature, f'[{json.dumps(prop)}]')
        _copy_curve(old, new)
        driver = obj.data.shape_keys.key_blocks[name].driver_add('value').driver
        driver.type = 'SCRIPTED'
        while driver.variables:
            driver.variables.remove(driver.variables[0])
        variable = driver.variables.new()
        variable.name = 'weight'
        variable.targets[0].id = armature
        variable.targets[0].data_path = f'[{json.dumps(prop)}]'
        driver.expression = 'weight'
    armature.animation_data.action = None
