"""OpenPose JSON to the frame list ComfyUI's SDPose nodes pass around (POSE_KEYPOINT).

A frame is {canvas_width, canvas_height, people: [{pose_keypoints_2d (18 COCO points), foot_keypoints_2d (6),
face_keypoints_2d (70), hand_right_keypoints_2d (21), hand_left_keypoints_2d (21)}]}, every list flat x, y, score
triplets in canvas pixels. SDPoseDrawKeypoints reshapes the body, face and hand lists unconditionally, so a part the
JSON lacks is filled with score 0 (hidden) instead of being omitted.
"""

import json

PARTS = {
    "pose_keypoints_2d": 18,
    "foot_keypoints_2d": 6,
    "face_keypoints_2d": 70,
    "hand_right_keypoints_2d": 21,
    "hand_left_keypoints_2d": 21,
}

# OpenPose BODY_25 starts with the COCO-18 points but has MidHip at 8; COCO-18 skips it and the toes.
BODY_25_TO_COCO_18 = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]
BODY_25_FEET = [19, 20, 21, 22, 23, 24]


def _triplets(values, name):
    if not isinstance(values, list) or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
        raise ValueError(f"{name} must be a flat list of numbers.")
    if len(values) % 3:
        raise ValueError(f"{name} must hold x, y, score triplets.")
    return [values[i : i + 3] for i in range(0, len(values), 3)]


def _part(points, count, sx, sy):
    out = []
    for x, y, score in points[:count]:
        out.extend([float(x * sx), float(y * sy), float(score)])
    out.extend([0.0] * (3 * (count - min(len(points), count))))
    return out


def _person(data, sx, sy):
    if not isinstance(data, dict):
        raise ValueError("Every entry of people must be an object.")
    body = _triplets(data.get("pose_keypoints_2d") or [], "pose_keypoints_2d")
    feet = _triplets(data.get("foot_keypoints_2d") or [], "foot_keypoints_2d")
    if len(body) == 25:
        feet = feet or [body[i] for i in BODY_25_FEET]
        body = [body[i] for i in BODY_25_TO_COCO_18]
    person = {"pose_keypoints_2d": _part(body, PARTS["pose_keypoints_2d"], sx, sy)}
    person["foot_keypoints_2d"] = _part(feet, PARTS["foot_keypoints_2d"], sx, sy)
    for name in ("face_keypoints_2d", "hand_right_keypoints_2d", "hand_left_keypoints_2d"):
        person[name] = _part(_triplets(data.get(name) or [], name), PARTS[name], sx, sy)
    return person


def _coordinates(people):
    for data in people:
        if not isinstance(data, dict):
            continue
        for name in PARTS:
            for x, y, _ in _triplets(data.get(name) or [], name):
                yield x
                yield y


def _frame(data, width, height):
    if not isinstance(data, dict):
        raise ValueError("A pose frame must be an object with a people list.")
    people = data.get("people", [])
    if not isinstance(people, list):
        raise ValueError("people must be a list.")
    canvas_width, canvas_height = data.get("canvas_width"), data.get("canvas_height")
    normalized = False
    if canvas_width is None or canvas_height is None:
        # no canvas: coordinates in 0..1 are fractions of the target, anything larger is already target pixels
        coordinates = list(_coordinates(people))
        normalized = bool(coordinates) and max(coordinates) <= 1.0
        canvas_width, canvas_height = (1.0, 1.0) if normalized else (width, height)
    if canvas_width <= 0 or canvas_height <= 0:
        raise ValueError("canvas_width and canvas_height must be positive.")
    sx, sy = width / canvas_width, height / canvas_height
    return {
        "canvas_width": width,
        "canvas_height": height,
        "people": [_person(person, sx, sy) for person in people],
    }


def frames_from_json(text, width, height):
    """Parse OpenPose JSON (one frame object, a list of frames, or a bare list of people) onto a width x height canvas."""
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive.")
    try:
        data = json.loads(text) if isinstance(text, str) else text
    except json.JSONDecodeError as error:
        raise ValueError(f"pose_json is not valid JSON: {error}") from error
    if isinstance(data, dict):
        frames = [data]
    elif isinstance(data, list) and data and all(isinstance(item, dict) and "people" in item for item in data):
        frames = data
    elif isinstance(data, list):
        frames = [{"people": data}]
    else:
        raise ValueError("pose_json must be an OpenPose frame object, a list of frames or a list of people.")
    return [_frame(frame, width, height) for frame in frames]
