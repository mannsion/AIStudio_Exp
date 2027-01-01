"""Reproducible bilateral articulation for inspection of a skinned arm."""
import math

import bpy
import numpy as np
from mathutils import Matrix, Quaternion

from soma import FOREARM_TWIST_HELPERS, bone_key, forearm_twist_tracks
from anatomy.arm_evidence import hand_surface_directions, landmarks


CASES = (('elbow', 'elbow flex 90'), ('forearm_positive', 'forearm axial +90'),
         ('forearm_negative', 'forearm axial -90'), ('hand_positive', 'hand axial +90'),
         ('hand_negative', 'hand axial -90'), ('wrist', 'wrist flex 45'))


def elbow_reference(body, side):
    """Select elbow transition triangles by their authored skin influences."""
    names = {group.index: group.name for group in body.vertex_groups}
    upper = f'mixamorig:{side}Arm'
    forearm = f'mixamorig:{side}ForeArm'
    helper = f'aistudio:{side}ForeArmTwist'
    selected = set()
    for vertex in body.data.vertices:
        weights = [(names.get(group.group, ''), group.weight) for group in vertex.groups]
        if sum(weight for name, weight in weights if name == upper) > .05 and sum(weight for name, weight in weights if name == forearm or name.startswith(helper)) > .05:
            selected.add(vertex.index)
    body.data.calc_loop_triangles()
    faces = np.asarray([tuple(face.vertices) for face in body.data.loop_triangles if all(index in selected for index in face.vertices)], dtype=np.int64)
    if not len(faces):
        return None
    points = np.asarray([tuple(body.matrix_world @ vertex.co) for vertex in body.data.vertices])
    triangles = points[faces]
    areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
    valid = areas > 1e-12
    return faces[valid], areas[valid]


def elbow_area(body, reference):
    if reference is None or not len(reference[0]):
        return None
    evaluated = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    try:
        if len(mesh.vertices) != len(body.data.vertices):
            raise ValueError('Arm inspection cannot compare topology-changing modifiers')
        points = np.asarray([tuple(body.matrix_world @ vertex.co) for vertex in mesh.vertices])
    finally:
        evaluated.to_mesh_clear()
    triangles = points[reference[0]]
    areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
    ratios = areas / reference[1]
    return {'faces': len(ratios), 'areaRatioP05': float(np.quantile(ratios, .05)),
            'areaRatioMedian': float(np.median(ratios))}


def apply(rig, side, case):
    """Pose one control and evaluate helper frames; leave all mesh data intact."""
    for bone in rig.pose.bones:
        bone.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()
    forearm = rig.pose.bones[f'mixamorig:{side}ForeArm']
    hand = rig.pose.bones[f'mixamorig:{side}Hand']
    forearm.rotation_mode = hand.rotation_mode = 'QUATERNION'
    if case == 'elbow':
        head = rig.data.bones['mixamorig:Head'].head_local
        hips = rig.data.bones['mixamorig:Hips'].head_local
        up = (head - hips).normalized()
        left = (rig.data.bones['mixamorig:LeftUpLeg'].head_local - rig.data.bones['mixamorig:RightUpLeg'].head_local).normalized()
        forward = left.cross(up).normalized()
        direction = (forearm.tail - forearm.head).normalized()
        turn = direction.rotation_difference(forward).to_matrix().to_4x4()
        pivot = forearm.head.copy()
        forearm.matrix = Matrix.Translation(pivot) @ turn @ Matrix.Translation(-pivot) @ forearm.matrix
    elif case.startswith('forearm_'):
        forearm.rotation_quaternion = Quaternion((0, 1, 0), math.radians(90 if case.endswith('positive') else -90))
    elif case.startswith('hand_'):
        hand.rotation_quaternion = Quaternion((0, 1, 0), math.radians(90 if case.endswith('positive') else -90))
    elif case == 'wrist':
        points = landmarks(rig, side)
        direction = (points['middle'] - points['wrist']).normalized()
        palm, _ = hand_surface_directions(rig, side)
        axis = direction.cross(palm).normalized()
        local_axis = hand.bone.matrix_local.to_3x3().inverted() @ rig.matrix_world.to_3x3().inverted() @ axis
        local_axis.y = 0
        if local_axis.length < 1e-10:
            raise ValueError(f'Cannot determine {side} wrist flexion axis')
        hand.rotation_quaternion = Quaternion(local_axis.normalized(), math.radians(45))
    else:
        raise ValueError(f'Unknown arm inspection pose {case}')
    bpy.context.view_layer.update()
    names = [bone.name for bone in rig.pose.bones]
    if any(name in FOREARM_TWIST_HELPERS for name in names):
        bones = {bone_key(name): index for index, name in enumerate(names)}
        tracks = {}
        for index, name in enumerate(names):
            q = rig.pose.bones[name].matrix_basis.to_quaternion()
            tracks[index] = np.array([[q.x, q.y, q.z, q.w]])
        changed = forearm_twist_tracks(bones, tracks, lambda _index: np.array([0., 0., 0., 1.]), 1)
        for index in changed:
            x, y, z, w = tracks[index][0]
            rig.pose.bones[names[index]].matrix_basis = Quaternion((w, x, y, z)).to_matrix().to_4x4()
    bpy.context.view_layer.update()
