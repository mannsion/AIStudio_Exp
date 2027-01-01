"""A pose track (OpenPose poses keyed at frames) to one POSE_KEYPOINT frame per video frame.

The JSON is {width, height, frames, keys: [{frame, pose: OpenPose JSON}]}. Every key's pose is scaled onto the output canvas
like AIStudioPoseFromJSON does. Between two keys each joint moves in a straight line from one key to the next; a joint that is
hidden (score 0) at either key stays hidden in between. People are matched by their order in the pose. Before the first key
and after the last key the pose is held.
"""

import json

from .pose import PARTS, _frame

FRAMES_MAX = 100000


def _keys(data, width, height):
    if not isinstance(data, dict) or not isinstance(data.get("keys"), list) or not data["keys"]:
        raise ValueError("pose_track_json must be an object with a non-empty keys list.")
    by_frame = {}
    for key in data["keys"]:
        if not isinstance(key, dict) or isinstance(key.get("frame"), bool) or not isinstance(key.get("frame"), (int, float)):
            raise ValueError("Every key needs a numeric frame and a pose.")
        if key["frame"] < 0:
            raise ValueError("A key's frame cannot be negative.")
        pose = key.get("pose")
        by_frame[int(round(key["frame"]))] = _frame(pose if isinstance(pose, dict) else {"people": pose}, width, height)
    return sorted(by_frame.items())


def _between(a, b, t):
    """One person's parts moved fraction t from person a to person b (either may be None: absent, so hidden)."""
    person = {}
    for name, count in PARTS.items():
        left = a[name] if a else [0.0] * (3 * count)
        right = b[name] if b else [0.0] * (3 * count)
        out = []
        for i in range(0, 3 * count, 3):
            if left[i + 2] > 0 and right[i + 2] > 0:
                out.extend([left[i] + (right[i] - left[i]) * t, left[i + 1] + (right[i + 1] - left[i + 1]) * t, left[i + 2] + (right[i + 2] - left[i + 2]) * t])
            else:
                out.extend([0.0, 0.0, 0.0])
        person[name] = out
    return person


def _visible(person):
    return any(person[name][i + 2] > 0 for name in PARTS for i in range(0, len(person[name]), 3))


def frames_from_track(text, width, height):
    """Parse a pose track onto a width x height canvas: one frame object per video frame (the track's `frames`, else through its last key)."""
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive.")
    try:
        data = json.loads(text) if isinstance(text, str) else text
    except json.JSONDecodeError as error:
        raise ValueError(f"pose_track_json is not valid JSON: {error}") from error
    keys = _keys(data, width, height)
    count = data.get("frames")
    if isinstance(count, bool) or not isinstance(count, (int, float)) or count < 1:
        count = keys[-1][0] + 1
    count = int(count)
    if count > FRAMES_MAX:
        raise ValueError(f"A pose track holds at most {FRAMES_MAX} frames.")
    frames = []
    after = 0  # index of the first key past the current frame
    for index in range(count):
        while after < len(keys) and keys[after][0] <= index:
            after += 1
        previous = keys[after - 1] if after > 0 else None
        following = keys[after] if after < len(keys) else None
        if previous is None or following is None or previous[0] == index:
            held = (previous or following)[1]["people"]
            people = held
        else:
            t = (index - previous[0]) / (following[0] - previous[0])
            pa, pb = previous[1]["people"], following[1]["people"]
            people = [p for p in (_between(pa[i] if i < len(pa) else None, pb[i] if i < len(pb) else None, t) for i in range(max(len(pa), len(pb)))) if _visible(p)]
        frames.append({"canvas_width": width, "canvas_height": height, "people": people})
    return frames
