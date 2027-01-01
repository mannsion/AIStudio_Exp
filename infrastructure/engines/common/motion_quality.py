"""What a retargeted clip does to this body, measured on the clip as it is written: the final local rotations are run forward through the rig's skeleton and the skin, and the numbers a viewer would see are taken off that.
Lengths are given for a person 170 cm tall (the rig's own height scales to that), so that a body made in any units reads in centimetres and millimetres."""
import math

import numpy as np

from soma import runs_of

PERSON_CM = 170.0


def world_matrices(nodes, parent, rest_local, quats, translation, hips, frames):
    """Every node's world matrix per frame, [T, 4, 4]: `quats` maps a node to its [T, 4] XYZW local rotation, `translation` is the hips' local translation. Nodes without a track stay at rest."""
    from scipy.spatial.transform import Rotation
    world = {}

    def of(i):
        if i in world:
            return world[i]
        local = np.tile(rest_local(i), (frames, 1, 1))
        if i in quats:
            size = np.linalg.norm(local[0, :3, :3], axis=0)
            local[:, :3, :3] = Rotation.from_quat(quats[i]).as_matrix() * size
        if i == hips:
            local[:, :3, 3] = translation
        world[i] = np.einsum('tij,tjk->tik', of(parent[i]), local) if i in parent else local
        return world[i]

    for i in range(len(nodes)):
        of(i)
    return world


def _skin(points, links, weights, joints, world, rest_world, rows):
    """Linear blend skinning of the chosen vertices: [T, N, 3]."""
    frames = next(iter(world.values())).shape[0]
    out = np.zeros((frames, len(rows), 3))
    homogeneous = np.c_[points[rows], np.ones(len(rows))]
    for k in range(4):
        slots, share = links[rows, k], weights[rows, k]
        for slot in np.unique(slots[share > 0]):
            node = joints[slot]
            matrix = np.einsum('tij,jk->tik', world[node], np.linalg.inv(rest_world(node)))
            pick = (slots == slot) & (share > 0)
            out[:, pick] += share[pick][None, :, None] * np.einsum('tij,nj->tni', matrix, homogeneous[pick])[:, :, :3]
    return out


def _extent(points):
    return float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))


def _angle(a, b):
    """Angle between rotation matrices [T, 3, 3], degrees."""
    trace = np.einsum('tij,tij->t', a, b)
    return np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1)))


def settled(flag, cyclic=False, edge=2):
    """A contact flag with its first and last frames taken off each stretch: the model calls a foot down a little before and after it stands still."""
    out = np.zeros_like(flag)
    for span in runs_of(flag, cyclic):
        if len(span) > 2 * edge:
            out[span[edge:len(span) - edge]] = True
    return out


def treadmill_drift(treadmill, cyclic):
    """One cycle's travel, to add to a stretch of frames that wraps round the cycle's end."""
    return (treadmill[-1] - treadmill[0])[None] if cyclic else np.zeros((1, 3))


def foot_quality(arrays, bones, soles, world, rest_world, contacts, floor, unit, treadmill, cyclic=False):
    """Slide of the planted feet, how far a sole goes through the floor, and how high the heel stands in a flat step. `unit`: the rig's height per 170 cm; `treadmill`: [T, 3], the travel an in-place cycle had taken off."""
    points, links, weights, joints = arrays
    frames = treadmill.shape[0]
    slide = penetration = heel = ball = 0.0
    for side, (heel_at, toe_at) in (('Left', (0, 1)), ('Right', (3, 4))):
        sole = soles[side]
        slots = {joints.index(bones[f'{side}{name}']) for name in ('Foot', 'ToeBase')}
        mass = sum(((links == slot) * weights).sum(axis=1) for slot in slots)
        rows = np.nonzero(mass >= 0.5)[0]
        skinned = _skin(points, links, weights, joints, world, rest_world, rows) + treadmill[:, None, :]
        penetration = max(penetration, float(max(floor - skinned[:, :, 1].min(), 0.0)))
        foot, toe = world[bones[f'{side}Foot']], world[bones[f'{side}ToeBase']]
        patch = sole.points(foot[:, :3, :3], foot[:, :3, 3], toe[:, :3, :3], toe[:, :3, 3]) + treadmill[:, None, :]
        patch = patch[:len(contacts)]
        down_heel, down_toe = settled(contacts[:, heel_at] > 0.5, cyclic), settled(contacts[:, toe_at] > 0.5, cyclic)
        flat = down_heel & down_toe
        if flat.any():
            heel = max(heel, float(patch[flat][:, sole.heel, 1].min(axis=1).max() - floor))
            ball = max(ball, float(patch[flat][:, sole.front, 1].min(axis=1).max() - floor))
        # a foot is planted by its ball and toes while they are down, by its heel while only that is: one planted part at a time
        for part, mask in (('front', down_toe), ('heel', down_heel & ~down_toe)):
            group = sole.front if part == 'front' else sole.heel
            for span in runs_of(mask, cyclic):
                if len(span) >= 3:
                    after = np.cumsum(np.diff(span, prepend=span[0]) < 0)[:, None] * treadmill_drift(treadmill, cyclic)
                    slide = max(slide, _extent(patch[span][:, group][:, :, [0, 2]].mean(axis=1) + after[:, [0, 2]]))
    k = PERSON_CM / unit
    return {'maxSlideCm': round(slide * k, 2), 'maxPenetrationMm': round(penetration * k * 10, 1), 'stanceHeelHeightMm': round(max(heel, ball) * k * 10, 1)}


def knee_flexion(hip, knee, ankle, pelvis):
    """How far each knee is bent, degrees per frame [T]: 0 straight, positive bent the way a knee bends (the shin going back), negative backwards. Seen from the pelvis' side, so that turning about does not count."""
    side = np.einsum('tji,tj->ti', pelvis, knee - hip)
    low = np.einsum('tji,tj->ti', pelvis, ankle - knee)
    swing = lambda v: np.arctan2(v[:, 2], -v[:, 1])
    return np.degrees(swing(side) - swing(low))


def trunk_pitch(hips, neck):
    """Forward lean of the line from the hips to the base of the neck, degrees (the person faces +Z), [T]."""
    line = neck - hips
    return np.degrees(np.arctan2(line[:, 2], line[:, 1]))


def loop_seam(bones, quats, frames):
    """How a cycle meets itself: the largest rotation any body bone jumps where the last frame wraps to the first, and the largest jump in its speed, degrees."""
    from scipy.spatial.transform import Rotation
    pose = speed = 0.0
    for key, i in bones.items():
        if i not in quats or 'Hand' in key and any(f in key for f in ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky')):
            continue
        r = Rotation.from_quat(quats[i])
        pose = max(pose, float(np.degrees((r[-1] * r[0].inv()).magnitude())))
        start, end = (r[1] * r[0].inv()).magnitude(), (r[-1] * r[-2].inv()).magnitude()
        speed = max(speed, float(np.degrees(abs(start - end))))
    return round(pose, 3), round(speed, 3)


def clip_quality(gltf, bones, quats, translation, rest_world, rest_local, parent, soles, arrays, grids, soma_joints, contacts, loop, floor, unit, clear_arms, SOMA, MIXAMO):
    """The measured-quality block of one clip, per the numbers a person would check: maxSlideCm (planted feet), maxPenetrationMm (soles through the floor), stanceHeelHeightMm (heel or ball off the floor in a flat step), trunkPitchDifferenceDegrees (mean lean against the source's),
    armBodyPenetrationMm (arms through the trunk, hips and thighs), loopSeamDegrees (+ loopSeamSpeedDegrees). `soma_joints` and `contacts` are the source's frames of this clip, cut to the cycle when it is one."""
    frames = translation.shape[0]
    hips = bones['Hips']
    world = world_matrices(gltf.nodes, parent, rest_local, quats, translation, hips, frames)
    treadmill = np.zeros((frames, 3))
    if loop and loop.get('drift'):
        treadmill = np.asarray(loop['drift'], dtype=np.float64)[None] * (np.arange(frames) / max(frames - 1, 1))[:, None]
    out = {}
    cyclic = bool(loop and loop.get('inPlace'))
    if soles and contacts is not None:
        out.update(foot_quality(arrays, bones, soles, world, rest_world, contacts[:frames - 1] if cyclic else contacts, floor, unit, treadmill, cyclic))
    place = lambda key: world[bones[key]][:, :3, 3]
    source = soma_joints[:, SOMA.index('Neck1')] - soma_joints[:, SOMA.index('Hips')]
    pitch = trunk_pitch(place('Hips'), place('Neck'))
    out['trunkPitchDifferenceDegrees'] = round(float(np.abs(pitch - np.degrees(np.arctan2(source[:, 2], source[:, 1]))).mean()), 2)
    flexion = []
    for side in ('Left', 'Right'):
        flexion.append(knee_flexion(place(f'{side}UpLeg'), place(f'{side}Leg'), place(f'{side}Foot'), world[hips][:, :3, :3]))
    flexion = np.stack(flexion)
    out['kneeMinFlexionDegrees'] = round(float(flexion.min()), 1)
    out['kneeMaxSpeedDegreesPerFrame'] = round(float(np.abs(np.diff(flexion, axis=1)).max()), 1)
    if grids:
        target = {i: world[i][:, :3, :3] for i in bones.values()}
        depth = clear_arms(gltf, bones, target, place('Hips'), rest_world, parent, grids=grids, lift_arms=False)['armInside']
        out['armBodyPenetrationMm'] = round(depth * PERSON_CM / unit * 10, 1)
    else:
        out['armBodyPenetrationMm'] = 0.0
    if loop:
        out['loopSeamDegrees'], out['loopSeamSpeedDegrees'] = loop_seam(bones, quats, frames)
    return out
