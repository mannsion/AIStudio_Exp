"""A layout track (a colour box per entity, keyed at frames) to the RGB frames of a layout control video.

The JSON is {width, height, frames, entities: [{name, color: [r, g, b], keys: [{frame, box: {x, y, w, h}}]}]}. Colours are 0-255.
Boxes are thousandths of the frame (0-1000, origin top-left). Every frame is white, and each entity's box is filled with its colour:
between two keys the box moves linearly, before the first key and after the last it is held. Entities are drawn in order, so a later
one covers an earlier one where they overlap. This is the layout control of the Wan2.1 VACE recipe (colour boxes on white) that
MiniMaxH3FunControlNetApply reads as a control video (h3-research 5.1).
"""

import json
import math

import numpy as np

FRAMES_MAX = 3600
SIDE_MAX = 4096
# Frame pixels a layout video may hold (frames x height x width), so a long clip at a large canvas is refused, not run out of memory.
PIXELS_MAX = 400_000_000
SCALE = 1000.0


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a number.")
    return float(value)


def _count(value, name, low, high):
    number = _number(value, name)
    if number != int(number) or not low <= number <= high:
        raise ValueError(f"{name} must be a whole number from {low} to {high}.")
    return int(number)


def _box(value):
    if not isinstance(value, dict):
        raise ValueError("Every key needs a box with x, y, w and h.")
    x, y, w, h = (_number(value.get(name), f"box {name}") for name in ("x", "y", "w", "h"))
    return tuple(min(max(part, 0.0), SCALE) for part in (x, y, w, h))


def _entities(data):
    if not isinstance(data.get("entities"), list):
        raise ValueError("The layout track needs an entities list.")
    entities = []
    for entity in data["entities"]:
        color = entity.get("color") if isinstance(entity, dict) else None
        if not isinstance(color, list) or len(color) != 3 or not all(isinstance(c, (int, float)) and not isinstance(c, bool) and 0 <= c <= 255 for c in color):
            raise ValueError("Every entity needs a colour: three numbers from 0 to 255.")
        keys = entity.get("keys")
        if not isinstance(keys, list) or not keys:
            raise ValueError("Every entity needs a non-empty keys list.")
        timeline = []
        for key in keys:
            if not isinstance(key, dict):
                raise ValueError("Every key needs a frame and a box.")
            timeline.append((_number(key.get("frame"), "A key's frame"), _box(key.get("box"))))
        timeline.sort(key=lambda item: item[0])
        entities.append((np.asarray(color, dtype=np.float32) / 255.0, timeline))
    return entities


def _box_at(timeline, frame):
    if frame <= timeline[0][0]:
        return timeline[0][1]
    if frame >= timeline[-1][0]:
        return timeline[-1][1]
    for (start, before), (end, after) in zip(timeline, timeline[1:]):
        if start <= frame <= end:
            share = 0.0 if end == start else (frame - start) / (end - start)
            return tuple(a + (b - a) * share for a, b in zip(before, after))
    return timeline[-1][1]


def _pixels(box, width, height):
    x, y, w, h = box
    left = min(max(round(x / SCALE * width), 0), width)
    top = min(max(round(y / SCALE * height), 0), height)
    right = min(max(round((x + w) / SCALE * width), 0), width)
    bottom = min(max(round((y + h) / SCALE * height), 0), height)
    return left, top, right, bottom


def layout_frames(text):
    """Parse a layout track and draw it: a float32 array [frames, height, width, 3] with values 0-1, white except the boxes."""
    try:
        data = json.loads(text) if isinstance(text, str) else text
    except json.JSONDecodeError as error:
        raise ValueError(f"track_json is not valid JSON: {error}") from error
    if not isinstance(data, dict):
        raise ValueError("track_json must be a layout track object.")
    width = _count(data.get("width"), "width", 1, SIDE_MAX)
    height = _count(data.get("height"), "height", 1, SIDE_MAX)
    count = _count(data.get("frames"), "frames", 1, FRAMES_MAX)
    if count * width * height > PIXELS_MAX:
        raise ValueError(f"A layout video holds at most {PIXELS_MAX} pixels across its frames; {count} frames at {width}x{height} is more.")
    entities = _entities(data)
    frames = np.ones((count, height, width, 3), dtype=np.float32)
    for index in range(count):
        for color, timeline in entities:
            left, top, right, bottom = _pixels(_box_at(timeline, index), width, height)
            if right > left and bottom > top:
                frames[index, top:bottom, left:right] = color
    return frames
