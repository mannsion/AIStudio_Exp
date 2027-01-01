"""Constrained, bilateral head alignment for a fixed-topology template."""
import numpy as np


def portrait_to_hero(anchors, box, hero_size):
    """Map normalized pixels through the registered portrait crop into the hero."""
    points = np.asarray(anchors, dtype=np.float64)
    x0, y0, x1, y1 = (float(value) for value in box)
    width, height = (float(value) for value in hero_size)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all() or x1 <= x0 or y1 <= y0 or min(width, height) <= 0:
        raise ValueError('Invalid portrait registration')
    return (points * np.array([x1 - x0, y1 - y0]) + [x0, y0]) / [width, height]


def deform(points, anchors, targets, height, neck, front):
    """Fit eye span and eye-to-chin height with positive scales and a smooth neck transition."""
    points = np.asarray(points, dtype=np.float64)
    anchors = np.asarray(anchors, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if anchors.shape != (5, 3) or targets.shape != (5, 3) or not np.isfinite(anchors).all() or not np.isfinite(targets).all() or height <= 0:
        raise ValueError('Five finite facial correspondences and a positive height are required')
    eye_span = anchors[1, 0] - anchors[0, 0]
    target_span = targets[1, 0] - targets[0, 0]
    eye = (anchors[0] + anchors[1]) / 2
    wanted = (targets[0] + targets[1]) / 2
    chin_gap = eye[2] - anchors[4, 2]
    target_gap = wanted[2] - targets[4, 2]
    if min(eye_span, target_span, chin_gap, target_gap) <= height * .001:
        raise ValueError('Facial landmarks have inconsistent eye or chin ordering')
    sx = np.clip(target_span / eye_span, .90, 1.10)
    sz = np.clip(target_gap / chin_gap, .90, 1.10)
    shift = np.clip(wanted[[0, 2]] - eye[[0, 2]], -height * .008, height * .008)
    result = points.copy()
    desired_x = eye[0] + (points[:, 0] - eye[0]) * sx + shift[0]
    desired_z = eye[2] + (points[:, 2] - eye[2]) * sz + shift[1]
    blend = np.clip((points[:, 2] - neck) / (height * .06), 0, 1)
    blend = blend * blend * (3 - 2 * blend)
    result[:, 0] += (desired_x - points[:, 0]) * blend
    result[:, 2] += (desired_z - points[:, 2]) * blend
    # Only a small smooth depth adjustment is taken from the sculpt's nose.
    nose = anchors[2]
    radius = height * .025
    distance = np.linalg.norm(points[:, [0, 2]] - nose[[0, 2]], axis=1)
    near_nose = np.exp(-(distance / radius) ** 2)
    forward = np.clip((front + height * .06 - points[:, 1]) / (height * .025), 0, 1)
    result[:, 1] += np.clip(targets[2, 1] - nose[1], -height * .002, height * .002) * near_nose * forward * blend
    return result


def prevent_inversion(before, after, triangles, scale, attempts=12):
    """Backtrack one deformation until no nondegenerate input triangle reverses."""
    before = np.asarray(before, dtype=np.float64)
    after = np.asarray(after, dtype=np.float64)
    triangles = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    original = before[triangles]
    normals = np.cross(original[:, 1] - original[:, 0], original[:, 2] - original[:, 0])
    active = np.linalg.norm(normals, axis=1) > scale * scale * 1e-12
    amount = 1.0
    for _ in range(attempts):
        result = before + (after - before) * amount
        changed = result[triangles]
        new_normals = np.cross(changed[:, 1] - changed[:, 0], changed[:, 2] - changed[:, 0])
        if not np.any((normals * new_normals).sum(axis=1)[active] <= 0):
            return result, amount
        amount *= .5
    raise ValueError('The deformation cannot preserve visible template triangles')
