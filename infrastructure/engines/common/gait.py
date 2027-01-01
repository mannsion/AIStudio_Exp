"""What kind of motion a SOMA take is, in numbers, and how well it is what its words asked for.
A motion model is asked for "a person walks" and sometimes gives a jog: a flight phase between steps, a heel kicked up to the pelvis, a speed of a runner. A walk has a foot on the floor at every moment, a low swing foot,
a cadence of about 1.6 to 2.1 steps a second and a knee bent about 60 degrees at most; a run has a flight phase and goes 3 m/s or more; an idle keeps both feet down. These are measured on the source take (its own joints and foot contacts),
so that of several takes of one prompt the one that really is a walk is kept."""
import re

import numpy as np

from soma import SOMA

LEG = 0.92  # SOMA's leg, hips to ankle, in metres: what swing heights are given against
# the model's start from a standstill and its slowing down at the end are not the gait: what is measured is the middle
LEAD, TAIL = 1.3, 0.4
JOINT = {name: SOMA.index(name) for name in ('Hips', 'LeftLeg', 'LeftShin', 'LeftFoot', 'RightLeg', 'RightShin', 'RightFoot')}

# per class: what a good take looks like (low, high); a score is the distance outside these, weighted
TARGETS = {
    'walk': {'speed': (1.0, 1.5), 'cadence': (1.6, 2.1), 'kneeMaxFlexion': (0, 65), 'swingPeakOverLeg': (0, 0.16), 'flight': (0, 0.0), 'steadiness': (0, 0.10), 'straightness': (0, 0.03)},
    'run': {'speed': (2.8, 4.5), 'cadence': (2.4, 3.2), 'kneeMaxFlexion': (80, 120), 'swingPeakOverLeg': (0.2, 0.6), 'flight': (0.12, 0.8), 'steadiness': (0, 0.12), 'straightness': (0, 0.04)},
    'idle': {'speed': (0, 0.05), 'cadence': (0, 0.0), 'kneeMaxFlexion': (0, 40), 'swingPeakOverLeg': (0, 0.06), 'flight': (0, 0.0), 'steadiness': (0, 9), 'straightness': (0, 9)},
}
WEIGHT = {'speed': 4.0, 'cadence': 4.0, 'kneeMaxFlexion': 0.1, 'swingPeakOverLeg': 40.0, 'flight': 40.0, 'steadiness': 20.0, 'straightness': 20.0}


def gait_class(prompt, loop):
    """'walk', 'run' or 'idle' for a cycle that says so in its words, else None: those are the ones that are measured and chosen between."""
    if not loop:
        return None
    text = (prompt or '').lower()
    if re.search(r'\b(runs?|running|sprints?|sprinting|jogs?|jogging)\b', text):
        return 'run'
    if re.search(r'\b(walks?|walking|strolls?|strolling|marches|marching)\b', text):
        return 'walk'
    if re.search(r'\b(stands?|standing|idles?|idling|breath\w*)\b', text) and not re.search(r'\b(up|from|then|dances?|jumps?|waves?|steps?)\b', text):
        return 'idle'
    return None


def _angle(a, b):
    cos = (a * b).sum(axis=1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def gait_numbers(joints, contacts, fps=30, steady=True):
    """The numbers of a take's gait: joints [T, 77, 3] and foot contacts [T, 6] (heel, toe base, toe end of the left foot, then the right). Over its middle when `steady`."""
    joints, contacts = np.asarray(joints, dtype=np.float64), np.asarray(contacts) > 0.5
    frames = len(joints)
    first, last = (int(LEAD * fps), frames - int(TAIL * fps)) if steady else (0, frames)
    if last - first < 2 * fps:
        first, last = 0, frames
    joints, contacts = joints[first:last], contacts[first:last]
    count = len(joints)
    seconds = count / fps
    hips = joints[:, JOINT['Hips']][:, [0, 2]]
    travel = hips[-1] - hips[0]
    length = float(np.linalg.norm(travel))
    speed = np.linalg.norm(np.diff(hips, axis=0), axis=1) * fps
    kernel = max(int(0.5 * fps), 1)
    smooth = np.convolve(speed, np.ones(kernel) / kernel, mode='valid') if len(speed) > kernel else speed
    out = {'seconds': round(seconds, 2), 'speed': round(length / seconds, 2),
           'steadiness': round(float(smooth.std() / max(smooth.mean(), 0.3)), 3) if len(smooth) else 0.0}
    # how far the path strays from the straight line from where it began to where it ended
    if length > 0.3:
        along = travel / length
        across = np.abs((hips - hips[0]) @ np.array([-along[1], along[0]]))
        out['straightness'] = round(float(across.max() / length), 3)
    else:
        out['straightness'] = 0.0
    down = [contacts[:, 0] | contacts[:, 1], contacts[:, 3] | contacts[:, 4]]
    out['flight'] = round(float((~(down[0] | down[1])).mean()), 3)
    out['doubleSupport'] = round(float((down[0] & down[1]).mean()), 3)
    steps = sum(int(((~d[:-1]) & d[1:]).sum()) for d in down)
    out['cadence'] = round(steps / seconds, 2)
    peak = [0.0]
    flexion = [0.0]
    for side, d in (('Left', down[0]), ('Right', down[1])):
        ankle = joints[:, JOINT[side + 'Foot'], 1]
        if (~d).any():
            peak.append(float((ankle[~d].max() - ankle.min()) / LEG))
        knee, hip, foot = joints[:, JOINT[side + 'Shin']], joints[:, JOINT[side + 'Leg']], joints[:, JOINT[side + 'Foot']]
        flexion.append(float((180 - _angle(hip - knee, foot - knee)).max()))
    out['swingPeakOverLeg'] = round(max(peak), 3)
    out['kneeMaxFlexion'] = round(max(flexion), 0)
    return out


def gait_score(kind, numbers):
    """How far a take is from a good one of its class: 0 is a textbook walk (or run, or idle), more is worse."""
    total = 0.0
    for key, (low, high) in TARGETS[kind].items():
        value = numbers.get(key)
        if value is None:
            continue
        total += WEIGHT[key] * (max(low - value, 0.0) + max(value - high, 0.0))
    return round(total, 3)
