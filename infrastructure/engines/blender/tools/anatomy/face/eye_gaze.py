"""Rigid eye endpoints and bounded morph corrections for fractional gaze."""
import math

import numpy as np


KNOTS = (.25, .5, .75, 1.)
EYES = ('Left', 'Right')


def gaze_weights(values):
    result = {}
    def hat(value, knot):
        return max(0., 1. - abs(float(value) - knot) / .25)
    for side in EYES:
        for direction in ('In', 'Out', 'Up', 'Down'):
            name = f'eyeLook{direction}{side}'
            for knot in KNOTS[:-1]:
                result[f'__eyeArc_{name}_{round(knot * 100):03d}'] = hat(values.get(name, 0.), knot)
        for horizontal in ('In', 'Out'):
            h = f'eyeLook{horizontal}{side}'
            for vertical in ('Up', 'Down'):
                v = f'eyeLook{vertical}{side}'
                for kh in KNOTS:
                    for kv in KNOTS:
                        result[f'__eyeCross_{h}_{v}_{round(kh * 100):03d}_{round(kv * 100):03d}'] = hat(values.get(h, 0.), kh) * hat(values.get(v, 0.), kv)
    return result


def neutral_similarity(source, fitted):
    source, fitted = np.asarray(source, dtype=np.float64), np.asarray(fitted, dtype=np.float64)
    if source.shape != fitted.shape or source.ndim != 2 or source.shape[1] != 3 or not np.isfinite(source).all() or not np.isfinite(fitted).all():
        raise ValueError('Neutral eye correspondence is invalid')
    if np.any(source[:, 0] == 0):
        raise ValueError('Neutral eye source has ambiguous side membership')
    result = np.empty_like(fitted)
    reports = []
    for sign in (-1, 1):
        mask = source[:, 0] * sign > 0
        if mask.sum() < 8:
            raise ValueError('Neutral eye source halves are invalid')
        a, b = source[mask], fitted[mask]
        ac, bc = a.mean(axis=0), b.mean(axis=0)
        aa, bb = a - ac, b - bc
        u, singular, vt = np.linalg.svd(aa.T @ bb)
        correction = np.eye(3)
        correction[2, 2] = np.linalg.det(u @ vt)
        rotation = u @ correction @ vt
        denominator = float(np.sum(aa * aa))
        if denominator <= 1e-20:
            raise ValueError('Neutral eye source has no spatial extent')
        scale = float(np.sum(singular * np.diag(correction)) / denominator)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError('Neutral eye similarity scale is invalid')
        predicted = scale * aa @ rotation + bc
        error = np.linalg.norm(predicted - b, axis=1)
        radius = float(np.sqrt(np.mean(np.sum(bb * bb, axis=1))))
        if radius <= 1e-10 or np.sqrt(np.mean(error * error)) > radius * .15 or error.max() > radius * .3:
            raise ValueError('Neutral eye correspondence does not support a bounded similarity fit')
        result[mask] = predicted
        reports.append({'relativeRms': float(np.sqrt(np.mean(error * error)) / radius),
                        'maxDisplacement': float(error.max()), 'scale': scale})
    return result, reports


def fit_rigid(source, target):
    source, target = np.asarray(source, dtype=np.float64), np.asarray(target, dtype=np.float64)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3 or len(source) < 8:
        raise ValueError('Eye rigid-fit correspondence is invalid')
    a, b = source.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((source - a).T @ (target - b))
    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(vt.T @ u.T)
    rotation = vt.T @ correction @ u.T
    translation = b - rotation @ a
    return rotation, translation


def fractional(rotation, translation, weight):
    cosine = np.clip((np.trace(rotation) - 1.) / 2., -1., 1.)
    angle = math.acos(float(cosine))
    if angle < 1e-8:
        return np.eye(3), translation * weight
    axis = np.array([rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0], rotation[1, 0] - rotation[0, 1]]) / (2 * math.sin(angle))
    skew = np.array([[0., -axis[2], axis[1]], [axis[2], 0., -axis[0]], [-axis[1], axis[0], 0.]])
    part = np.eye(3) + math.sin(angle * weight) * skew + (1. - math.cos(angle * weight)) * (skew @ skew)
    center = np.linalg.lstsq(np.eye(3) - rotation, translation, rcond=None)[0]
    axial = translation - (np.eye(3) - rotation) @ center
    return part, (np.eye(3) - part) @ center + weight * axial


def transformed(points, transform):
    rotation, translation = transform
    return points @ rotation.T + translation


def rigid_gaze(basis, targets):
    basis = np.asarray(basis, dtype=np.float64)
    if basis.ndim != 2 or basis.shape[1] != 3 or not np.isfinite(basis).all():
        raise ValueError('Eye basis is invalid')
    split = (basis[:, 0].min() + basis[:, 0].max()) * .5
    halves = (basis[:, 0] < split, basis[:, 0] > split)
    if any(mask.sum() < 8 for mask in halves) or not (halves[0] | halves[1]).all():
        raise ValueError('Eye halves cannot be separated')
    endpoints, arcs, crosses, fit, angles = {}, {}, {}, {}, {}
    transforms, masks = {}, {}
    for side in EYES:
        for direction in ('In', 'Out', 'Up', 'Down'):
            name = f'eyeLook{direction}{side}'
            target = np.asarray(targets[name], dtype=np.float64)
            if target.shape != basis.shape or not np.isfinite(target).all():
                raise ValueError(f'Invalid eye target {name}')
            motion = [float(np.linalg.norm(target[mask] - basis[mask], axis=1).mean()) for mask in halves]
            chosen = int(np.argmax(motion))
            if motion[chosen] <= 1e-9 or motion[1 - chosen] > .25 * motion[chosen]:
                raise ValueError(f'Eye target {name} does not identify one eye')
            mask = halves[chosen]
            if side in masks and not np.array_equal(masks[side], mask):
                raise ValueError(f'Eye targets disagree on the {side} eye')
            masks[side] = mask
            transform = fit_rigid(basis[mask], target[mask])
            transforms[name] = transform
            rotation = transform[0]
            angle = math.acos(float(np.clip((np.trace(rotation) - 1.) / 2., -1., 1.)))
            if angle < 1e-8 or abs(math.sin(angle)) < 1e-8:
                raise ValueError(f'Eye target {name} has no measurable rotation')
            vector = np.array([rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0], rotation[1, 0] - rotation[0, 1]]) * (math.degrees(angle) / (2 * math.sin(angle)))
            axis = 'yaw' if direction in ('In', 'Out') else 'pitch'
            component = float(vector[2] if axis == 'yaw' else vector[0])
            expected = (1 if (side == 'Left') == (direction == 'Out') else -1) if axis == 'yaw' else (1 if direction == 'Down' else -1)
            if component * expected < 1. or abs(component) < np.linalg.norm(vector) * .8:
                raise ValueError(f'Eye target {name} has an invalid direction or axis')
            angles[name] = {'axis': axis, 'degrees': component}
            endpoint = basis.copy()
            endpoint[mask] = transformed(basis[mask], transform)
            endpoints[name] = endpoint
            fit[name] = float(np.sqrt(np.mean(np.sum((endpoint[mask] - target[mask]) ** 2, axis=1))))
            for knot in KNOTS[:-1]:
                delta = np.zeros_like(basis)
                delta[mask] = transformed(basis[mask], fractional(*transform, knot)) - basis[mask] - knot * (endpoint[mask] - basis[mask])
                arcs[f'__eyeArc_{name}_{round(knot * 100):03d}'] = delta
    if np.any(masks['Left'] & masks['Right']):
        raise ValueError('Eye targets map both sides to the same globe')
    for side in EYES:
        mask = masks[side]
        points = basis[mask]
        for horizontal in ('In', 'Out'):
            h = f'eyeLook{horizontal}{side}'
            for vertical in ('Up', 'Down'):
                v = f'eyeLook{vertical}{side}'
                for kh in KNOTS:
                    ht = fractional(*transforms[h], kh)
                    hpoints = transformed(points, ht)
                    for kv in KNOTS:
                        vt = fractional(*transforms[v], kv)
                        delta = np.zeros_like(basis)
                        delta[mask] = transformed(hpoints, vt) - hpoints - transformed(points, vt) + points
                        crosses[f'__eyeCross_{h}_{v}_{round(kh * 100):03d}_{round(kv * 100):03d}'] = delta
    return endpoints, arcs, crosses, fit, angles
