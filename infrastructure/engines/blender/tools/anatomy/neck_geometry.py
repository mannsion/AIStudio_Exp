"""Bounded art direction for the authored neck and attached head."""
import numpy as np


def settings(args):
    values = {'neckShorten': float(args.get('neckShorten', 0)),
              'neckWidthReduction': float(args.get('neckWidthReduction', 0)),
              'neckDepthReduction': float(args.get('neckDepthReduction', 0))}
    if not all(np.isfinite(value) and 0 <= value <= limit for value, limit in zip(values.values(), (.2, .15, .15))):
        raise ValueError('Neck art direction exceeds supported bounds')
    return values


def _smooth(value):
    t = np.clip(value, 0., 1.)
    return t * t * (3. - 2. * t)


def translate_face_targets(targets, neck_base, head_shift):
    """Keep reference controls in the translated head's calibration frame."""
    targets = np.asarray(targets, dtype=np.float64).copy()
    targets[:, 2] -= head_shift
    return targets, float(neck_base) - head_shift


def deform(points, neck_base, head_base, height, *, shorten=0., width=0., depth=0.):
    """Shorten the neck and narrow its depth while translating the head rigidly.

    Parameters are explicit art direction, not inferred reference dimensions.
    Points and anchors use one common world coordinate system.
    """
    points = np.asarray(points, dtype=np.float64)
    neck_base = np.asarray(neck_base, dtype=np.float64)
    head_base = np.asarray(head_base, dtype=np.float64)
    span = float(head_base[2] - neck_base[2])
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all() or not .01 * height < span < .15 * height:
        raise ValueError('Neck geometry needs finite points and a valid neck span')
    if not 0 <= shorten <= .2 or not 0 <= width <= .15 or not 0 <= depth <= .15:
        raise ValueError('Neck art direction exceeds supported bounds')
    t = np.clip((points[:, 2] - neck_base[2]) / span, 0., 1.)
    # Restrict the head translation to the central silhouette; raised hands and
    # arms at the same height remain fixed. The head itself is within the core.
    lateral = 1. - _smooth((np.abs(points[:, 0] - neck_base[0]) / height - .12) / .06)
    rise = _smooth(t) * lateral
    neck = 4. * t * (1. - t) * lateral
    result = points.copy()
    result[:, 2] -= span * shorten * rise
    result[:, 0] -= (points[:, 0] - neck_base[0]) * width * neck
    axis_y = neck_base[1] + (head_base[1] - neck_base[1]) * t
    result[:, 1] -= (points[:, 1] - axis_y) * depth * neck
    return result


def apply(human, rig, height, shorten=0., width=0., depth=0.):
    """Apply once before facial calibration, so its saved controls follow the fit."""
    from mathutils import Vector
    import bpy
    from anatomy.face_field import prevent_inversion

    neck = rig.data.bones['mixamorig:Neck']
    head = rig.data.bones['mixamorig:Head']
    neck_base = np.asarray(rig.matrix_world @ neck.head_local)
    head_base = np.asarray(rig.matrix_world @ head.head_local)
    transform = human.matrix_world
    inverse = transform.inverted()
    points = np.array([transform @ v.co for v in human.data.vertices])
    fitted = deform(points, neck_base, head_base, height, shorten=shorten, width=width, depth=depth)
    human.data.calc_loop_triangles()
    triangles = np.array([triangle.vertices[:] for triangle in human.data.loop_triangles], dtype=np.int64)
    _, safe = prevent_inversion(points, fitted, triangles, height)
    if safe < 1.:
        raise ValueError('Neck art direction would invert template triangles')
    for vertex, point in zip(human.data.vertices, fitted):
        vertex.co = inverse @ Vector(point)
    human.data.update()
    # The same field maps both endpoints of every rest bone. Distant joints
    # remain fixed; neck and head move with their surrounding tissue.
    bpy.ops.object.mode_set(mode='OBJECT') if bpy.context.object and bpy.context.object.mode != 'OBJECT' else None
    bpy.ops.object.select_all(action='DESELECT')
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode='EDIT')
    world, inverse = rig.matrix_world, rig.matrix_world.inverted()
    bones = list(rig.data.edit_bones)
    endpoints = np.array([world @ point for bone in bones for point in (bone.head, bone.tail)])
    mapped = deform(endpoints, neck_base, head_base, height, shorten=shorten, width=width, depth=depth)
    connected = {bone.name: bone.use_connect for bone in bones}
    for bone in bones:
        bone.use_connect = False
    for i, bone in enumerate(bones):
        bone.head = inverse @ Vector(mapped[2 * i])
        bone.tail = inverse @ Vector(mapped[2 * i + 1])
    for bone in bones:
        bone.use_connect = connected[bone.name]
    bpy.ops.object.mode_set(mode='OBJECT')
    return {'kind': 'artDirection', 'neckShorten': shorten, 'neckWidthReduction': width, 'neckDepthReduction': depth,
            'originalJointSpan': float(head_base[2] - neck_base[2])}
