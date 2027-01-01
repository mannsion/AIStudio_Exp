"""SOMA 77 joints and what the SOMA engines (Kimodo, ProtoMotions, MotionBricks) share to carry a SOMA pose onto the Mixamo 52-joint rig: the joint list, the name map, the rest pose and the rest match."""
import math

import numpy as np

# SOMA 77 joints in Kimodo's order (kimodo/skeleton/definitions.py, SOMASkeleton77).
SOMA = ['Hips', 'Spine1', 'Spine2', 'Chest', 'Neck1', 'Neck2', 'Head', 'HeadEnd', 'Jaw', 'LeftEye', 'RightEye']
for _side in ('Left', 'Right'):
    SOMA += [f'{_side}Shoulder', f'{_side}Arm', f'{_side}ForeArm', f'{_side}Hand']
    SOMA += [f'{_side}HandThumb{n}' for n in ('1', '2', '3', 'End')]
    for _finger in ('Index', 'Middle', 'Ring', 'Pinky'):
        SOMA += [f'{_side}Hand{_finger}{n}' for n in ('1', '2', '3', '4', 'End')]
SOMA += ['LeftLeg', 'LeftShin', 'LeftFoot', 'LeftToeBase', 'LeftToeEnd', 'RightLeg', 'RightShin', 'RightFoot', 'RightToeBase', 'RightToeEnd']
assert len(SOMA) == 77, len(SOMA)

# Mixamo bone (without the mixamorig prefix) -> SOMA joint. SOMA's Leg is the thigh and Shin the shin; Spine1 is its lowest spine bone.
BODY = {'Hips': 'Hips', 'Spine': 'Spine1', 'Spine1': 'Spine2', 'Spine2': 'Chest', 'Neck': 'Neck1', 'Head': 'Head'}
MIXAMO = dict(BODY)
for _side in ('Left', 'Right'):
    for _bone in ('Shoulder', 'Arm', 'ForeArm', 'Hand'):
        MIXAMO[f'{_side}{_bone}'] = f'{_side}{_bone}'
    MIXAMO[f'{_side}UpLeg'] = f'{_side}Leg'
    MIXAMO[f'{_side}Leg'] = f'{_side}Shin'
    MIXAMO[f'{_side}Foot'] = f'{_side}Foot'
    MIXAMO[f'{_side}ToeBase'] = f'{_side}ToeBase'
    # SOMA's fingers start at the metacarpal: its second joint is the knuckle, where Mixamo's first is. The thumb has no extra joint
    for _n in ('1', '2', '3'):
        MIXAMO[f'{_side}HandThumb{_n}'] = f'{_side}HandThumb{_n}'
    for _finger in ('Index', 'Middle', 'Ring', 'Pinky'):
        for _n in (1, 2, 3):
            MIXAMO[f'{_side}Hand{_finger}{_n}'] = f'{_side}Hand{_finger}{_n + 1}'
assert len(MIXAMO) == 52, len(MIXAMO)

MIXAMO_PARENTS = {'Hips': None, 'Spine': 'Hips', 'Spine1': 'Spine', 'Spine2': 'Spine1', 'Neck': 'Spine2', 'Head': 'Neck'}
for _side in ('Left', 'Right'):
    for _child, _parent in (('Shoulder', 'Spine2'), ('Arm', _side + 'Shoulder'), ('ForeArm', _side + 'Arm'),
                             ('Hand', _side + 'ForeArm'), ('UpLeg', 'Hips'), ('Leg', _side + 'UpLeg'),
                             ('Foot', _side + 'Leg'), ('ToeBase', _side + 'Foot')):
        MIXAMO_PARENTS[_side + _child] = _parent
    for _finger in ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky'):
        for _number in (1, 2, 3):
            MIXAMO_PARENTS[f'{_side}Hand{_finger}{_number}'] = _side + 'Hand' if _number == 1 else f'{_side}Hand{_finger}{_number - 1}'
assert set(MIXAMO_PARENTS) == set(MIXAMO)

# Auxiliary deform frames are siblings of the hand under the forearm control.
# The suffix orders fractions of combined forearm/hand axial rotation.
FOREARM_TWIST_HELPERS = {f'aistudio:{side}ForeArmTwist{number}': f'{side}ForeArm'
                         for side in ('Left', 'Right') for number in range(4)}


BREAST_HELPERS = {'aistudio:LeftBreast': 'Spine2', 'aistudio:LeftBreastTip': 'aistudio:LeftBreast',
                  'aistudio:RightBreast': 'Spine2', 'aistudio:RightBreastTip': 'aistudio:RightBreast'}


def validate_deform_skeleton(names, parents):
    """Require the 52 core joints, plus all or none of the forearm helpers and all or none of the breast helpers."""
    known = set(FOREARM_TWIST_HELPERS) | set(BREAST_HELPERS)
    canonical = {}
    for name in names:
        key = name if name in known else bone_key(name)
        if key in canonical:
            raise ValueError(f'Duplicate skeleton joint {key}')
        canonical[key] = name
    actual = set(canonical)
    core, twist, breasts = set(MIXAMO), set(FOREARM_TWIST_HELPERS), set(BREAST_HELPERS)
    extra = actual - core
    if not core <= actual or (extra & twist not in (set(), twist)) or (extra & breasts not in (set(), breasts)) or extra - twist - breasts:
        raise ValueError('Skeleton must contain all 52 core joints, and either all eight declared forearm helpers or none, and either all four declared breast helpers or none')
    for table in (FOREARM_TWIST_HELPERS, BREAST_HELPERS):
        for name, parent in table.items():
            if name in actual:
                actual_parent = parents.get(canonical[name])
                wanted = canonical.get(parent, parent)
                if actual_parent != wanted and bone_key(actual_parent) != parent:
                    raise ValueError(f'{name} must be parented to {parent}')
    return {'core': len(core), 'helpers': len(actual & twist), 'breasts': len(actual & breasts)}


def _quat_product(a, b):
    xyz = a[..., 3:4] * b[..., :3] + b[..., 3:4] * a[..., :3] + np.cross(a[..., :3], b[..., :3])
    return np.concatenate((xyz, a[..., 3:4] * b[..., 3:4] - np.sum(a[..., :3] * b[..., :3], axis=-1, keepdims=True)), axis=-1)


def forearm_twist_tracks(bones, tracks, rest_local, frames):
    """Bake declared helper rotations from the forearm and hand control tracks."""
    present = set(FOREARM_TWIST_HELPERS) & set(bones)
    if not present:
        return []
    if present != set(FOREARM_TWIST_HELPERS):
        raise ValueError('Forearm twist helpers must be present as a complete set')

    def axial(key):
        index = bones[key]
        rest = np.asarray(rest_local(index), dtype=np.float64)
        rest = rest / max(np.linalg.norm(rest), 1e-12)
        inverse = rest * np.array([-1., -1., -1., 1.])
        current = np.asarray(tracks.get(index, np.broadcast_to(rest, (frames, 4))), dtype=np.float64)
        current = current / np.maximum(np.linalg.norm(current, axis=1, keepdims=True), 1e-12)
        relative = _quat_product(np.broadcast_to(inverse, current.shape), current)
        if relative[0, 3] < 0:
            relative = -relative
        continuity = np.sum(relative[1:] * relative[:-1], axis=1)
        relative[1:] *= np.cumprod(np.where(continuity < 0, -1., 1.))[:, None]
        return np.unwrap(2 * np.arctan2(relative[:, 1], relative[:, 3]))

    changed = []
    for side in ('Left', 'Right'):
        forearm, hand = axial(side + 'ForeArm'), axial(side + 'Hand')
        for number in range(4):
            name = f'aistudio:{side}ForeArmTwist{number}'
            index = bones[name]
            angle = (number / 3 * (forearm + hand) - forearm) / 2
            correction = np.stack((np.zeros(frames), np.sin(angle), np.zeros(frames), np.cos(angle)), axis=1)
            rest = np.asarray(rest_local(index), dtype=np.float64)
            rest = rest / max(np.linalg.norm(rest), 1e-12)
            tracks[index] = _quat_product(np.broadcast_to(rest, correction.shape), correction)
            changed.append(index)
    return changed

# Each joint's parent in SOMA's skeleton, to read its rest pose out of a frame.
SOMA_PARENT = {'Spine1': 'Hips', 'Spine2': 'Spine1', 'Chest': 'Spine2', 'Neck1': 'Chest', 'Neck2': 'Neck1', 'Head': 'Neck2', 'HeadEnd': 'Head', 'Jaw': 'Head', 'LeftEye': 'Head', 'RightEye': 'Head'}
for _side in ('Left', 'Right'):
    SOMA_PARENT.update({f'{_side}Shoulder': 'Chest', f'{_side}Arm': f'{_side}Shoulder', f'{_side}ForeArm': f'{_side}Arm', f'{_side}Hand': f'{_side}ForeArm'})
    SOMA_PARENT.update({f'{_side}HandThumb1': f'{_side}Hand', f'{_side}HandThumb2': f'{_side}HandThumb1', f'{_side}HandThumb3': f'{_side}HandThumb2', f'{_side}HandThumbEnd': f'{_side}HandThumb3'})
    for _finger in ('Index', 'Middle', 'Ring', 'Pinky'):
        SOMA_PARENT[f'{_side}Hand{_finger}1'] = f'{_side}Hand'
        for _n, _before in (('2', '1'), ('3', '2'), ('4', '3'), ('End', '4')):
            SOMA_PARENT[f'{_side}Hand{_finger}{_n}'] = f'{_side}Hand{_finger}{_before}'
    SOMA_PARENT.update({f'{_side}Leg': 'Hips', f'{_side}Shin': f'{_side}Leg', f'{_side}Foot': f'{_side}Shin', f'{_side}ToeBase': f'{_side}Foot', f'{_side}ToeEnd': f'{_side}ToeBase'})

# The next bone along each chain: a bone's rest is matched by where it points. A foot stands flat on the floor in both rests whatever its bones say, a head has nothing further, and the hand is matched as a whole.
NEXT = {'Spine': 'Spine1', 'Spine1': 'Spine2', 'Spine2': 'Neck', 'Neck': 'Head'}
for _side in ('Left', 'Right'):
    NEXT.update({f'{_side}Shoulder': f'{_side}Arm', f'{_side}Arm': f'{_side}ForeArm', f'{_side}ForeArm': f'{_side}Hand', f'{_side}UpLeg': f'{_side}Leg', f'{_side}Leg': f'{_side}Foot'})
    for _finger in ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky'):
        NEXT.update({f'{_side}Hand{_finger}1': f'{_side}Hand{_finger}2', f'{_side}Hand{_finger}2': f'{_side}Hand{_finger}3'})

# SOMA's rest holds its head tipped forward, so level is a turn back from there: its walks and stands average this far, and a head that copied them would look at the ceiling.
HEAD_TIP = math.radians(13)


def bone_key(name):
    """'mixamorig:LeftArm', 'mixamorig_LeftArm' and 'LeftArm' are the same bone."""
    key = name or ''
    for prefix in ('mixamorig:', 'mixamorig_', 'mixamorig'):
        if key.startswith(prefix):
            key = key[len(prefix):]
            break
    return key


def soma_rest(soma_global, soma_joints):
    """Where SOMA's joints stand at rest: its rest rotations are identity, so a frame's joints turned back by their parents give the bones as they were."""
    place = {'Hips': np.zeros(3)}
    def of(name):
        if name not in place:
            up = SOMA_PARENT[name]
            place[name] = of(up) + soma_global[0, SOMA.index(up)].T @ (soma_joints[0, SOMA.index(name)] - soma_joints[0, SOMA.index(up)])
        return place[name]
    for name in SOMA:
        of(name)
    return place


def swing(start, end):
    """The shortest rotation from one direction to another."""
    start_length, end_length = np.linalg.norm(start), np.linalg.norm(end)
    if start_length < 1e-12 or end_length < 1e-12:
        raise ValueError('Cannot rotate a zero-length direction')
    a, b = start / start_length, end / end_length
    axis = np.cross(a, b)
    size = np.linalg.norm(axis)
    if size < 1e-8:
        if a @ b >= 0:
            return np.eye(3)
        # Choose the coordinate axis least aligned with a for a stable half-turn.
        basis = np.eye(3)[np.argmin(np.abs(a))]
        axis = np.cross(a, basis)
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    cross = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + cross + cross @ cross * ((1 - float(a @ b)) / (size * size))


def rest_match(bones, rest_world, soma):
    """For each bone, what turns the rig's rest onto SOMA's. A pose moves from its own rest, so on two rests that differ (arms that droop, feet apart, fingers fanned, a different hand) the same rotations make another pose: this is what the rig must do first."""
    place = {key: rest_world(i)[:3, 3] for key, i in bones.items()}
    soma_of = lambda key: soma[MIXAMO[key]]
    # a SOMA skeleton may be a cut-down one: a bone it has no joint for stays as it is
    has = lambda key: MIXAMO[key] in soma
    match = {key: np.eye(3) for key in bones}
    match['Head'] = np.array([[1, 0, 0], [0, math.cos(HEAD_TIP), -math.sin(HEAD_TIP)], [0, math.sin(HEAD_TIP), math.cos(HEAD_TIP)]])
    for key in bones:
        if key in NEXT and 'Hand' not in key.replace('ForeArm', '') and has(key) and has(NEXT[key]):
            match[key] = swing(place[NEXT[key]] - place[key], soma_of(NEXT[key]) - soma_of(key))
    for side in ('Left', 'Right'):
        if not all(has(f'{side}Hand{part}') for part in ('', 'Middle1', 'Index1', 'Pinky1')):
            continue
        # the hand as a whole: along the middle finger, and across from the little finger to the index
        def frame(at):
            along = at(f'{side}HandMiddle1') - at(f'{side}Hand')
            along = along / np.linalg.norm(along)
            across = at(f'{side}HandIndex1') - at(f'{side}HandPinky1')
            across = across - along * (across @ along)
            across = across / np.linalg.norm(across)
            return np.stack([along, across, np.cross(along, across)], axis=1)
        hand = frame(soma_of) @ frame(lambda key: place[key]).T
        match[f'{side}Hand'] = hand
        for finger in ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky'):
            before = hand
            for n in (1, 2, 3):
                key = f'{side}Hand{finger}{n}'
                if not has(key) or (n < 3 and not has(f'{side}Hand{finger}{n + 1}')):
                    break
                if n < 3:
                    following = f'{side}Hand{finger}{n + 1}'
                    before = swing(before @ (place[following] - place[key]), soma_of(following) - soma_of(key)) @ before
                match[key] = before
    return match


def hand_surface_frame(side, wrist, index, pinky):
    """Return anatomical palm/dorsal normals from mirrored hand landmarks."""
    if side not in ('Left', 'Right'):
        raise ValueError('Hand side must be Left or Right')
    wrist, index, pinky = (np.asarray(point, dtype=np.float64) for point in (wrist, index, pinky))
    if any(point.shape != (3,) or not np.isfinite(point).all() for point in (wrist, index, pinky)):
        raise ValueError(f'Invalid {side} hand landmarks')
    dorsal = np.cross(index - wrist, pinky - wrist)
    length = np.linalg.norm(dorsal)
    if length < 1e-10:
        raise ValueError(f'Cannot determine the {side} hand surface frame')
    dorsal *= (1 if side == 'Left' else -1) / length
    return -dorsal, dorsal


def hand_poses(bones, rest_world, tracks, rest_local, frames, fps, cues):
    """Apply explicit timed hand poses to local XYZW tracks, preserving all others."""
    if not isinstance(cues, list):
        raise ValueError('handPoses must be a list of timed hand cues')
    duration = frames / fps
    by_side = {'Left': [], 'Right': []}
    for cue in cues:
        if not isinstance(cue, dict) or set(cue) - {'side', 'pose', 'start', 'end', 'blend', 'overwriteAnimated'}:
            raise ValueError('Invalid hand pose cue')
        side = str(cue.get('side', '')).capitalize()
        pose = cue.get('pose')
        if side not in by_side or pose not in ('open', 'relaxed', 'fist'):
            raise ValueError('Hand cue needs a left/right side and open/relaxed/fist pose')
        start, end, blend = (float(cue.get(key, default)) for key, default in (('start', -1), ('end', -1), ('blend', .2)))
        if not all(math.isfinite(value) for value in (start, end, blend)) or start < 0 or end <= start or end > duration + 1e-6 or blend < 0:
            raise ValueError('Hand cue times must fit the clip, with a nonnegative blend')
        overwrite = cue.get('overwriteAnimated', False)
        if not isinstance(overwrite, bool):
            raise ValueError('overwriteAnimated must be boolean')
        by_side[side].append((start, end, blend, pose, overwrite))
    for side_cues in by_side.values():
        side_cues.sort()
        if any(a[1] > b[0] for a, b in zip(side_cues, side_cues[1:])):
            raise ValueError('Hand cues on the same side cannot overlap')
    changed = []
    times = np.arange(frames) / fps
    for side in ('Left', 'Right'):
        side_cues = by_side[side]
        if not side_cues:
            continue
        fingers = [f'{side}Hand{finger}{number}' for finger in ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky') for number in (1, 2, 3)]
        needed = [f'{side}Hand', *fingers]
        if any(key not in bones for key in needed):
            raise ValueError(f'Relaxed hands require a complete {side} hand')
        existing = [tracks[bones[key]] for key in fingers if bones[key] in tracks]
        animated = any(np.any(np.abs(np.sum((values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)) *
                                    (values[0] / max(np.linalg.norm(values[0]), 1e-12)), axis=1)) < math.cos(math.radians(.5) / 2))
                       for values in existing)
        if animated and any(not cue[4] for cue in side_cues):
            raise ValueError(f'{side} fingers contain animation; set overwriteAnimated explicitly to replace it')
        point = lambda key: rest_world(bones[key])[:3, 3]
        palm, _ = hand_surface_frame(side, point(f'{side}Hand'), point(f'{side}HandIndex1'), point(f'{side}HandPinky1'))
        for finger in ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky'):
            for number in (1, 2, 3):
                key = f'{side}Hand{finger}{number}'
                prior = f'{side}Hand{finger}{max(1, number - 1)}'
                following = f'{side}Hand{finger}{min(3, number + 1)}'
                direction = point(following) - point(key) if number < 3 else point(key) - point(prior)
                axis = np.cross(direction, palm)
                length = np.linalg.norm(axis)
                if length < 1e-10:
                    raise ValueError(f'Cannot determine a curl axis for {key}')
                axis /= length
                rotation = rest_world(bones[key])[:3, :3]
                rotation = rotation / np.maximum(np.linalg.norm(rotation, axis=0, keepdims=True), 1e-12)
                axis = rotation.T @ axis
                index = bones[key]
                source = np.asarray(tracks.get(index, np.broadcast_to(rest_local(index), (frames, 4))), dtype=np.float64)
                source = source / np.maximum(np.linalg.norm(source, axis=1, keepdims=True), 1e-12)
                output = source.copy()
                rest = np.asarray(rest_local(index), dtype=np.float64).copy()
                rest /= np.linalg.norm(rest)
                # the rest holds the fingers fanned wide for the T-pose: a hand that hangs has them together, the thumb beside the index
                closing = np.array([0.0, 0.0, 0.0, 1.0])
                if number == 1:
                    plane = lambda v: v - palm * (v @ palm)
                    along = plane(point(f'{side}HandMiddle2') - point(f'{side}HandMiddle1'))
                    along /= np.linalg.norm(along)
                    sideways = np.cross(palm, along)
                    if finger == 'Thumb':
                        reference = plane(point(f'{side}HandIndex2') - point(f'{side}HandIndex1'))
                        reference /= np.linalg.norm(reference)
                        lateral = (point(key) - point(f'{side}HandIndex1')) @ sideways
                        aim_angle = math.radians(32) * (1 if lateral >= 0 else -1)
                        goal = reference * math.cos(aim_angle) + np.cross(palm, reference) * math.sin(aim_angle)
                    else:
                        lateral = (point(key) - point(f'{side}HandMiddle1')) @ sideways
                        aim_angle = math.radians({'Index': 2, 'Middle': 0, 'Ring': 2, 'Pinky': 6}[finger]) * (1 if lateral >= 0 else -1)
                        goal = along * math.cos(aim_angle) + np.cross(palm, along) * math.sin(aim_angle)
                    now = plane(direction)
                    turn = math.atan2(float(np.cross(now, goal) @ palm), float(now @ goal))
                    local_palm = rotation.T @ palm
                    closing = np.r_[local_palm * math.sin(turn / 2), math.cos(turn / 2)]
                for start, end, blend, pose, _ in side_cues:
                    degrees = 0 if pose == 'open' else ((12, 16, 12)[number - 1] if finger == 'Thumb' else (18, 24, 16)[number - 1]) if pose == 'relaxed' else (70 if finger == 'Thumb' else (80, 90, 60)[number - 1])
                    angle = math.radians(degrees) / 2
                    delta = np.r_[axis * math.sin(angle), math.cos(angle)]
                    mine = np.r_[closing[:3] * (0 if pose == 'open' else 1), 1.0 if pose == 'open' else closing[3]]
                    mine /= np.linalg.norm(mine)
                    turned = _quat_product(rest, mine)
                    target = _quat_product(turned, delta)
                    amount = ((times >= start) & (times < end)).astype(np.float64)
                    if blend > 0:
                        if start > 0:
                            amount *= np.clip((times - start) / blend, 0, 1)
                        if end < duration - 1e-6:
                            amount *= np.clip((end - times) / blend, 0, 1)
                    amount = amount * amount * (3 - 2 * amount)
                    dot = source @ target
                    signed = np.where(dot[:, None] < 0, -target, target)
                    mix = source * (1 - amount[:, None]) + signed * amount[:, None]
                    output = np.where(amount[:, None] > 0, mix / np.maximum(np.linalg.norm(mix, axis=1, keepdims=True), 1e-12), output)
                tracks[index] = output
        changed.append(side)
    return {'hands': changed, 'cues': len(cues)}


GAZE_LIMIT = math.radians(10)


def level_gaze(bones, target, rest_world):
    """Heads that look where they go. A motion model learned from people in a capture room, who watch the floor: walking and running, its head hangs 15 to 50 degrees down. What is past the limit is taken back about the axis across the face, the neck taking a share so that nothing kinks; a deep bow keeps its own head, as a face has no level to come back to there. Returns the most it took back, in degrees."""
    head, neck = bones.get('Head'), bones.get('Neck')
    if head is None or neck is None:
        return 0.0
    rest = rest_world(head)[:3, :3]
    forward = np.einsum('tij,jk,k->ti', target[head], rest.T, np.array([0.0, 0.0, 1.0]))
    pitch = np.arcsin(np.clip(-forward[:, 1], -1, 1))
    over = pitch - GAZE_LIMIT
    # the limit eased in, so a head passing it does not catch
    soft = math.radians(4)
    amount = (np.sqrt(over * over + soft * soft) + over) / 2
    amount = np.minimum(amount, math.radians(45)) * np.clip((math.radians(80) - pitch) / math.radians(20), 0, 1)
    axis = np.cross(forward, np.array([0.0, 1.0, 0.0]))
    axis = axis / np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-6)

    def turned(angle):
        k = np.zeros((len(angle), 3, 3))
        k[:, 0, 1], k[:, 0, 2], k[:, 1, 0], k[:, 1, 2], k[:, 2, 0], k[:, 2, 1] = -axis[:, 2], axis[:, 1], axis[:, 2], -axis[:, 0], -axis[:, 1], axis[:, 0]
        s, c = np.sin(angle)[:, None, None], np.cos(angle)[:, None, None]
        return np.eye(3) + s * k + (1 - c) * (k @ k)

    target[neck] = turned(amount * 0.4) @ target[neck]
    target[head] = turned(amount) @ target[head]
    return math.degrees(float(amount.max()))


def two_bone(root, joint, goal, first, second, bend, reach=0.999):
    """Where a two-bone limb's middle joint goes so that its end reaches `goal`: root and joint positions [3], bone lengths, `bend` the direction the joint should lean towards when the limb is not straight. Returns (new joint, clamped goal)."""
    across = goal - root
    far = float(np.linalg.norm(across))
    if far < 1e-9:
        across = joint - root
        far = float(np.linalg.norm(across))
    nearest = abs(first - second) + 1e-6 * (first + second)
    distance = float(np.clip(far, nearest, reach * (first + second)))
    goal = root + across * distance / far
    along = (goal - root) / distance
    a = (first * first - second * second + distance * distance) / (2 * distance)
    pole = (joint - root) - ((joint - root) @ along) * along
    size = float(np.linalg.norm(pole))
    lean = bend - (bend @ along) * along
    lean_size = float(np.linalg.norm(lean))
    # a joint that was straight or just past it has no reliable side to bend to: it bends towards `bend`, never the other way
    if size < 1e-6 or (lean_size > 1e-3 and float(pole @ lean) < 0 and size < 0.15 * min(first, second)):
        pole, size = lean, lean_size
    pole = pole / max(size, 1e-9)
    return root + along * a + pole * math.sqrt(max(first * first - a * a, 0.0)), goal


def runs_of(flag, cyclic=False):
    """The stretches where `flag` holds, each as the frame numbers in order. A cycle's last frame is followed by its first, so a stretch may wrap round."""
    n = len(flag)
    if not flag.any():
        return []
    start = int(np.nonzero(~flag)[0][0]) if cyclic and not flag.all() else 0
    found, current = [], []
    for f in (start + np.arange(n)) % n if cyclic else range(n):
        if flag[f]:
            current.append(f)
        elif current:
            found.append(np.array(current))
            current = []
    if current:
        found.append(np.array(current))
    return found


def plant_feet(bones, target, hips, rest_world, parent, contacts, fps=30, soles=None, floor=0.0, reach=0.999, cyclic=False, drift=None):
    """Feet that stay where they were put, and on the floor. A motion model's feet are planted on its own legs; on a body of other proportions they drift, sink and float. Where the model says a foot is down, the ankle is moved back to its place and the leg solved
    by two-bone IK, the foot keeping its rotation in the world. While the toes are down they hold still and the heel may lift; while only the heel is down, it does. Eased in and out, so the leg never snaps.
    With `soles` (common/sole.py, one per side) the soles are also put on the floor: a foot the model says is flat is tipped until its heel and ball are level, the ankle is lifted or lowered until the planted part of the sole touches `floor`,
    nothing is let through it, and the pelvis (`hips`, changed in place) is lowered where a leg would otherwise have to stretch past `reach` of its length: a body with shorter legs than the model's bends them instead of floating.
    `target`: each bone's world rotations, changed in place. `hips`: its world positions. `contacts`: SOMA's six flags per frame, heel, toe base and toe end of the left foot, then the right.
    Returns how far the planted feet slid, before and after, and how far the pelvis was lowered at most."""
    from scipy import ndimage
    frames = hips.shape[0]
    def offset(child):
        up = parent[child]
        return rest_world(up)[:3, :3].T @ (rest_world(child)[:3, 3] - rest_world(up)[:3, 3])
    root = bones['Hips']
    up_axis = np.array([0.0, 1.0, 0.0])
    moved = {'before': 0.0, 'after': 0.0}
    normalized_before = normalized_after = 0.0
    contact_steps = 0
    legs = []
    for side, heel_at, toe_at in (('Left', 0, 1), ('Right', 3, 4)):
        up, leg, foot, toe = (bones[f'{side}{name}'] for name in ('UpLeg', 'Leg', 'Foot', 'ToeBase'))
        v_up, v_leg, v_foot, v_toe = offset(up), offset(leg), offset(foot), offset(toe)
        first, second = float(np.linalg.norm(v_leg)), float(np.linalg.norm(v_foot))
        if min(first, second) < 1e-9:
            raise ValueError(f'{side} leg has a zero-length bone')
        hip = hips + np.einsum('tij,j->ti', target[root], v_up)
        knee = hip + np.einsum('tij,j->ti', target[up], v_leg)
        ankle = knee + np.einsum('tij,j->ti', target[leg], v_foot)
        toes = ankle + np.einsum('tij,j->ti', target[foot], v_toe)
        heel_down, toe_down = contacts[:, heel_at] > 0.5, contacts[:, toe_at] > 0.5
        down = heel_down | toe_down
        goal = ankle.copy()
        ankle_before, toes_before = ankle.copy(), toes.copy()
        share = np.zeros(frames)
        spans = [span for span in runs_of(down, cyclic) if len(span) >= 3]
        for span in spans:
            count = len(span)
            ramp = max(1, min(2, count // 3))
            for j, f in enumerate(span):
                s = 1.0 if count == frames else min(1.0, min(j + 1, count - j) / (ramp + 1))
                share[f] = s * s * (3 - 2 * s)
        sole = soles.get(side) if soles else None
        planted = share > 0
        both = planted & heel_down & toe_down
        heel_only, front_only = planted & heel_down & ~toe_down, planted & toe_down & ~heel_down
        if sole is not None and both.any():
            # a flat foot is flat: heel and ball level, whatever the model's ankle did. Done first, so that the toes are planted where the foot will really be
            points = sole.points(target[foot], ankle, target[toe], toes)
            low_heel, low_front = points[:, sole.heel, 1].min(axis=1), points[:, sole.front, 1].min(axis=1)
            tilt = np.clip(np.arctan2(low_front - low_heel, 0.6 * sole.length), -math.radians(12), math.radians(12)) * share * both
            forward = np.einsum('tij,j->ti', target[foot], sole.forward)
            lateral = np.cross(up_axis, forward)
            lateral /= np.maximum(np.linalg.norm(lateral, axis=1, keepdims=True), 1e-9)
            k = np.zeros((frames, 3, 3))
            k[:, 0, 1], k[:, 0, 2], k[:, 1, 0], k[:, 1, 2], k[:, 2, 0], k[:, 2, 1] = -lateral[:, 2], lateral[:, 1], lateral[:, 2], -lateral[:, 0], -lateral[:, 1], lateral[:, 0]
            turn = np.eye(3) + np.sin(tilt)[:, None, None] * k + (1 - np.cos(tilt))[:, None, None] * (k @ k)
            target[foot][:] = turn @ target[foot]
            toes = ankle + np.einsum('tij,j->ti', target[foot], v_toe)
        for span in spans:
            count = len(span)
            toe_part, heel_part = np.nonzero(toe_down[span])[0], np.nonzero(heel_down[span] & ~toe_down[span])[0]
            # a stretch that wraps round the end of a cycle goes on from where the body has travelled to
            lap = np.cumsum(np.diff(span, prepend=span[0]) < 0)[:, None] * (np.zeros(3) if drift is None else np.asarray(drift))[None]
            ankle_at, toes_at = ankle[span] + lap, toes[span] + lap
            wanted = np.zeros((count, 3))
            if len(toe_part):
                wanted[np.ix_(toe_part, [0, 2])] = np.median(toes_at[toe_part][:, [0, 2]], axis=0) - toes_at[toe_part][:, [0, 2]]
            if len(heel_part):
                wanted[np.ix_(heel_part, [0, 2])] = np.median(ankle_at[heel_part][:, [0, 2]], axis=0) - ankle_at[heel_part][:, [0, 2]]
            goal[span] = ankle[span] + wanted * share[span][:, None]
        if sole is not None:
            toe_place = goal + np.einsum('tij,j->ti', target[foot], v_toe)
            heights = sole.points(target[foot], goal, target[toe], toe_place)[:, :, 1]
            low_all = heights.min(axis=1)
            low_heel, low_front = heights[:, sole.heel].min(axis=1), heights[:, sole.front].min(axis=1)
            seat = np.where(both, np.minimum(low_heel, low_front), np.where(heel_only, low_heel, np.where(front_only, low_front, low_all)))
            # planted: on the floor; in the air: only never through it
            free = np.maximum(floor - low_all, 0.0)
            goal[:, 1] += share * np.where(planted, floor - seat, 0.0) + (1 - share) * free
        legs.append(dict(side=side, up=up, leg=leg, foot=foot, toe=toe, v_up=v_up, v_leg=v_leg, v_foot=v_foot, v_toe=v_toe, first=first, second=second,
                         hip=hip, knee=knee, ankle=ankle, toes=toes, goal=goal, toe_down=toe_down, heel_down=heel_down, ankle_before=ankle_before, toes_before=toes_before))
    lowered = 0.0
    if soles:
        # a leg is never asked to stretch: the pelvis goes down instead, eased so that it does not bob
        need = np.zeros(frames)
        for leg in legs:
            length = reach * (leg['first'] + leg['second'])
            across = leg['hip'] - leg['goal']
            flat = np.linalg.norm(across[:, [0, 2]], axis=1)
            room = np.sqrt(np.maximum(length * length - flat * flat, 0.0))
            need = np.maximum(need, across[:, 1] - room)
        need = np.maximum(need, 0.0)
        edge = 'wrap' if cyclic else 'nearest'
        drop = np.maximum(ndimage.gaussian_filter1d(ndimage.maximum_filter1d(need, 9, mode=edge), 2.0, mode=edge), need)
        hips[:, 1] -= drop
        lowered = float(drop.max())
        for leg in legs:
            for key in ('hip', 'knee', 'ankle', 'toes'):
                leg[key] = leg[key] - np.array([0.0, 1.0, 0.0]) * drop[:, None]
    for leg in legs:
        up, leg_i, foot, toe = leg['up'], leg['leg'], leg['foot'], leg['toe']
        hip, knee, ankle, goal = leg['hip'], leg['knee'], leg['ankle'], leg['goal']
        first, second, v_foot = leg['first'], leg['second'], leg['v_foot']
        for f in np.nonzero(np.linalg.norm(goal - ankle, axis=1) > 1e-7)[0]:
            bend = target[root][f] @ np.array([0.0, 0.0, 1.0])
            new_knee, aim = two_bone(hip[f], knee[f], goal[f], first, second, bend, reach)
            turn_up = swing(knee[f] - hip[f], new_knee - hip[f])
            target[up][f] = turn_up @ target[up][f]
            leg_now = turn_up @ target[leg_i][f]
            target[leg_i][f] = swing(leg_now @ v_foot, aim - new_knee) @ leg_now
        hip2 = hips + np.einsum('tij,j->ti', target[root], leg['v_up'])
        knee2 = hip2 + np.einsum('tij,j->ti', target[up], leg['v_leg'])
        ankle2 = knee2 + np.einsum('tij,j->ti', target[leg_i], v_foot)
        toes2 = ankle2 + np.einsum('tij,j->ti', target[foot], leg['v_toe'])
        # Measure the same support point used by the solver, including heel-only
        # contact. Count transitions only while the support point stays the same.
        heel_down, toe_down = leg['heel_down'], leg['toe_down']
        toe_steps = toe_down[1:] & toe_down[:-1]
        heel_only = heel_down & ~toe_down
        heel_steps = heel_only[1:] & heel_only[:-1]
        before = (np.linalg.norm(np.diff(leg['toes_before'][:, [0, 2]], axis=0)[toe_steps], axis=1).sum()
                  + np.linalg.norm(np.diff(leg['ankle_before'][:, [0, 2]], axis=0)[heel_steps], axis=1).sum())
        after = (np.linalg.norm(np.diff(toes2[:, [0, 2]], axis=0)[toe_steps], axis=1).sum()
                 + np.linalg.norm(np.diff(ankle2[:, [0, 2]], axis=0)[heel_steps], axis=1).sum())
        moved['before'] += float(before)
        moved['after'] += float(after)
        normalized_before += float(before) / (first + second)
        normalized_after += float(after) / (first + second)
        contact_steps += int(toe_steps.sum() + heel_steps.sum())
    moved['contactSteps'] = contact_steps
    moved['speedBefore'] = normalized_before * fps / contact_steps if contact_steps else None
    moved['speedAfter'] = normalized_after * fps / contact_steps if contact_steps else None
    moved['pelvisLowered'] = lowered
    return moved


def arm_clearance(bones, target, hips, rest_world, parent, grids, side, margin):
    """How far, in radians, a hanging arm can turn in towards the trunk before a part of it touches the person's own body: per frame, the least over the elbow, forearm, wrist and palm of (its depth in the clear + `margin`)/(its distance from the shoulder)."""
    from scipy import ndimage
    frames = hips.shape[0]
    position = {}

    def offset(child):
        up = parent[child]
        return rest_world(up)[:3, :3].T @ (rest_world(child)[:3, 3] - rest_world(up)[:3, 3])

    def place_of(index):
        if index not in position:
            position[index] = hips if index == bones['Hips'] else place_of(parent[index]) + np.einsum('tij,j->ti', target[parent[index]], offset(index))
        return position[index]
    arm, fore, hand = bones[f'{side}Arm'], bones[f'{side}ForeArm'], bones[f'{side}Hand']
    shoulder = place_of(arm)
    elbow = shoulder + np.einsum('tij,j->ti', target[arm], offset(fore))
    wrist = elbow + np.einsum('tij,j->ti', target[fore], offset(hand))
    palm = wrist + np.einsum('tij,j->ti', target[hand], offset(bones[f'{side}HandMiddle1']))
    allowed = np.full(frames, np.inf)
    for name, grid in grids.items():
        bone = bones[name]
        turn = np.einsum('tij,jk->tik', target[bone], grid['rest'][:3, :3])
        origin = place_of(bone)
        for point in (elbow, elbow * 0.5 + wrist * 0.5, wrist, wrist * 0.5 + palm * 0.5, palm):
            local = np.einsum('tji,tj->ti', turn, point - origin)
            coords = ((local - grid['low']) / grid['cell']).T
            inside = np.all((coords >= 0) & (coords.T < np.array(grid['field'].shape) - 1).T, axis=0)
            if not inside.any():
                continue
            depth = ndimage.map_coordinates(grid['field'], coords, order=1, mode='nearest')
            reach = np.maximum(np.linalg.norm(point - shoulder, axis=1), 1e-6)
            allowed = np.where(inside, np.minimum(allowed, np.maximum(depth - margin, 0.0) / reach), allowed)
    return allowed


def tuck_arms(bones, target, hips, rest_world, parent, grids=None, strength=0.55):
    """Arms that hang, hang close. A motion model's arms stand a hand's width off the hips as it walks, and on a narrow body that reads as elbows stuck out. An arm that is hanging (within about 40 degrees of straight down) has the sideways part of its angle reduced, by up to `strength`,
    smoothly: the more it is out, the less it is touched, and never in further than the body leaves room for, and an arm that is raised or swung out keeps all of its own. The turn is about the body's front axis, the whole arm and hand together, so the swing forward and back and the bend of the elbow stay as they were. Returns the most it took off, in degrees."""
    spine = bones['Spine2']
    frames = target[spine].shape[0]
    frame = target[spine] @ rotation_inverse(rest_world(spine)[:3, :3])
    lateral, up, front = frame[:, :, 0], frame[:, :, 1], frame[:, :, 2]
    children = {}
    for child, mother in parent.items():
        children.setdefault(mother, []).append(child)
    least = 0.0
    unit = abs(rest_world(bones['Head'])[1, 3] - rest_world(bones['LeftFoot'])[1, 3])
    for side, outward in (('Left', 1.0), ('Right', -1.0)):
        arm, fore = bones[f'{side}Arm'], bones[f'{side}ForeArm']
        # the side the arm is on is where it stands in the rest
        outward = 1.0 if rest_world(arm)[0, 3] >= rest_world(spine)[0, 3] else -1.0
        along = rest_world(arm)[:3, :3].T @ (rest_world(fore)[:3, 3] - rest_world(arm)[:3, 3])
        direction = np.einsum('tij,j->ti', target[arm], along)
        direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-9)
        side_way, down = outward * np.einsum('ti,ti->t', direction, lateral), -np.einsum('ti,ti->t', direction, up)
        angle = np.arctan2(side_way, down)
        smooth = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
        hanging = smooth((down - 0.70) / 0.18)
        kept = 1 - strength * (1 - smooth((angle - math.radians(14)) / math.radians(26)))
        turn = np.where(angle > 0, angle * (kept - 1) * hanging, 0.0)
        if grids:
            # no further in than the person's own body allows, with a finger's width to spare
            room = arm_clearance(bones, target, hips, rest_world, parent, grids, side, unit * 0.012)
            turn = -np.minimum(-turn, 0.8 * room)
        turn = turn * outward
        least = max(least, float(np.degrees(np.abs(turn)).max()))
        k = np.zeros((frames, 3, 3))
        axis = front
        k[:, 0, 1], k[:, 0, 2], k[:, 1, 0], k[:, 1, 2], k[:, 2, 0], k[:, 2, 1] = -axis[:, 2], axis[:, 1], axis[:, 2], -axis[:, 0], -axis[:, 1], axis[:, 0]
        rotation = np.eye(3) + np.sin(turn)[:, None, None] * k + (1 - np.cos(turn))[:, None, None] * (k @ k)
        stack = [arm]
        while stack:
            bone = stack.pop()
            if bone in target.keys():
                target[bone][:] = rotation @ target[bone]
            stack.extend(children.get(bone, []))
    return least


def rotation_inverse(matrix):
    return (matrix / np.maximum(np.linalg.norm(matrix, axis=0, keepdims=True), 1e-12)).T


def body_grids(gltf, bones, rest_world, cell):
    """The trunk of this very person as solids to keep arms out of: the chest and the hips, each a signed distance grid in its own bone's frame, so that each moves as its bone moves."""
    import struct
    from scipy import ndimage
    blob = gltf.binary_blob()
    primitive = next(item for mesh in gltf.meshes for item in mesh.primitives if item.attributes.JOINTS_0 is not None)
    def read(index, kind, size):
        accessor = gltf.accessors[index]
        view = gltf.bufferViews[accessor.bufferView]
        offset = (view.byteOffset or 0) + (accessor.byteOffset or 0)
        step = view.byteStride or np.dtype(kind).itemsize * size
        return np.ndarray((accessor.count, size), np.dtype(kind), blob, offset, (step, np.dtype(kind).itemsize)).copy()
    points = read(primitive.attributes.POSITION, np.float32, 3).astype(np.float64)
    links = read(primitive.attributes.JOINTS_0, {5121: np.uint8, 5123: np.uint16}[gltf.accessors[primitive.attributes.JOINTS_0].componentType], 4)
    weights = read(primitive.attributes.WEIGHTS_0, np.float32, 4)
    joints = next(skin for skin in gltf.skins).joints
    grids = {}
    for name, members in (('Spine2', ('Spine1', 'Spine2')), ('Hips', ('Hips', 'Spine')), ('LeftUpLeg', ('LeftUpLeg',)), ('RightUpLeg', ('RightUpLeg',))):
        wanted = {joints.index(bones[key]) for key in members if bones[key] in joints}
        share = (np.isin(links, list(wanted)) * weights).sum(axis=1)
        mine = points[share > 0.5]
        if len(mine) < 200:
            continue
        rest = rest_world(bones[name])
        local = (mine - rest[:3, 3]) @ rest[:3, :3]
        low = local.min(axis=0) - cell * 6
        shape = np.ceil((local.max(axis=0) + cell * 6 - low) / cell).astype(int) + 1
        solid = np.zeros(shape, dtype=bool)
        at = ((local - low) / cell).astype(int)
        solid[at[:, 0], at[:, 1], at[:, 2]] = True
        solid = ndimage.binary_closing(solid, iterations=2)
        # filled front to back: a trunk has nothing hollow in it
        first, last = solid.argmax(axis=2), shape[2] - 1 - solid[:, :, ::-1].argmax(axis=2)
        columns = solid.any(axis=2)
        depth = np.arange(shape[2])
        solid = columns[..., None] & (depth >= first[..., None]) & (depth <= last[..., None])
        outside = ndimage.distance_transform_edt(~solid) * cell
        inside = ndimage.distance_transform_edt(solid) * cell
        field = outside - inside
        grids[name] = {'low': low, 'cell': cell, 'field': field, 'gradient': np.stack(np.gradient(ndimage.gaussian_filter(field, 1.0), cell), axis=-1), 'rest': rest}
    return grids


def clear_arms(gltf, bones, target, hips, rest_world, parent, fps=30, grids=None, lift_arms=True, cyclic=False):
    """Arms that go round a body instead of through it. A motion is made for a slim skeleton, and on a fuller body the same rotations put the forearm inside the chest and the hand inside the hip. Each frame the arm is tested against the person's own trunk; what goes in lifts the wrist clear by two-bone IK,
    the hand keeping its rotation in the world, and over time the lift rises and falls smoothly so that it never pops. Returns how many frames had an arm inside, and how far at most, in the rig's units."""
    from scipy import ndimage
    frames = hips.shape[0]
    unit = abs(rest_world(bones['Head'])[1, 3] - rest_world(bones['LeftFoot'])[1, 3])
    grids = grids or body_grids(gltf, bones, rest_world, unit / 110)
    if not grids:
        return {'armFrames': 0, 'armDepth': 0.0, 'armInside': 0.0}
    margin = unit * 0.008
    def offset(child):
        up = parent[child]
        return rest_world(up)[:3, :3].T @ (rest_world(child)[:3, 3] - rest_world(up)[:3, 3])
    # every bone from the hips up to the arm, to know where things are each frame
    position, rotation = {}, {}
    def place_of(index):
        if index in position:
            return position[index]
        if index == bones['Hips']:
            position[index] = hips
        else:
            up = parent[index]
            position[index] = place_of(up) + np.einsum('tij,j->ti', target[up], offset(index))
        return position[index]
    worst = inside = 0.0
    touched = np.zeros(frames, dtype=bool)
    for side in ('Left', 'Right'):
        arm, fore, hand = bones[f'{side}Arm'], bones[f'{side}ForeArm'], bones[f'{side}Hand']
        middle_finger = bones[f'{side}HandMiddle1']
        shoulder_at = place_of(arm)
        v_fore, v_hand, v_finger = offset(fore), offset(hand), offset(middle_finger)
        first, second = float(np.linalg.norm(v_fore)), float(np.linalg.norm(v_hand))
        elbow = shoulder_at + np.einsum('tij,j->ti', target[arm], v_fore)
        wrist = elbow + np.einsum('tij,j->ti', target[fore], v_hand)
        palm = wrist + np.einsum('tij,j->ti', target[hand], v_finger)
        samples = [(elbow, 0.45), (elbow * 0.6 + wrist * 0.4, 0.7), (elbow * 0.25 + wrist * 0.75, 0.9), (wrist, 1.0), (wrist * 0.5 + palm * 0.5, 1.0), (palm, 1.0)]
        lift = np.zeros((frames, 3))
        for name, grid in grids.items():
            bone = bones[name]
            turn = np.einsum('tij,jk->tik', target[bone], grid['rest'][:3, :3])
            origin = place_of(bone)
            for point, reach in samples:
                local = np.einsum('tji,tj->ti', turn, point - origin)
                coords = ((local - grid['low']) / grid['cell']).T
                inside_grid = np.all((coords >= 0) & (coords.T < np.array(grid['field'].shape) - 1).T, axis=0)
                if not inside_grid.any():
                    continue
                depth = ndimage.map_coordinates(grid['field'], coords, order=1, mode='nearest')
                pressed = inside_grid & (depth < margin)
                if not pressed.any():
                    continue
                normal = np.stack([ndimage.map_coordinates(grid['gradient'][..., k], coords, order=1, mode='nearest') for k in range(3)], axis=1)
                normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
                # a point near the elbow moves less than the wrist does, so it asks for more
                push = np.einsum('tij,tj->ti', turn, normal) * ((margin - depth) / reach)[:, None]
                bigger = pressed & (np.linalg.norm(push, axis=1) > np.linalg.norm(lift, axis=1))
                lift[bigger] = push[bigger]
                touched |= pressed
                worst = max(worst, float((margin - depth[pressed]).max()))
                inside = max(inside, float(-depth[pressed].min()))
        if not np.any(lift) or not lift_arms:
            continue
        # risen a little before it is needed and let down after: an arm that dodges at the last moment looks hit
        edge = 'wrap' if cyclic else 'nearest'
        size = ndimage.maximum_filter1d(np.linalg.norm(lift, axis=1), 7, mode=edge)
        direction = ndimage.gaussian_filter1d(lift, 3.0, axis=0, mode=edge)
        direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-9)
        amount = ndimage.gaussian_filter1d(size, 2.5, mode=edge)
        for f in np.nonzero(amount > 1e-5)[0]:
            goal = wrist[f] + direction[f] * amount[f]
            across = goal - shoulder_at[f]
            far = float(np.linalg.norm(across))
            reach = 0.999 * (first + second)
            if far > reach:
                goal = shoulder_at[f] + across * reach / far
                across, far = goal - shoulder_at[f], reach
            along = across / max(far, 1e-9)
            a = (first * first - second * second + far * far) / (2 * far)
            pole = (elbow[f] - shoulder_at[f]) - ((elbow[f] - shoulder_at[f]) @ along) * along
            size_now = float(np.linalg.norm(pole))
            pole = pole / size_now if size_now > 1e-6 else np.array([0.0, -1.0, 0.0])
            new_elbow = shoulder_at[f] + along * a + pole * math.sqrt(max(first * first - a * a, 0.0))
            turn_up = swing(elbow[f] - shoulder_at[f], new_elbow - shoulder_at[f])
            target[arm][f] = turn_up @ target[arm][f]
            fore_now = turn_up @ target[fore][f]
            target[fore][f] = swing(fore_now @ v_hand, goal - new_elbow) @ fore_now
    return {'armFrames': int(touched.sum()), 'armDepth': round(worst, 4), 'armInside': max(inside, 0.0)}
