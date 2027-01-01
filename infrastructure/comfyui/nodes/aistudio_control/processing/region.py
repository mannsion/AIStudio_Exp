"""A body region from DWPose's keypoints, as the mask a detailer redraws, and a reference drawing placed in it.

The keypoints are DWPreprocessor's POSE_KEYPOINT (OpenPose's 18 body points: neck 1, shoulders 2 and 5, hips 8 and 11; each
x, y, confidence, a missing point all zero), normalized to 0-1 or in pixels of its canvas. A region is a rectangle that follows
the torso (neck to hips), so a leaning or lying body gets a tilted one:

- hips: from the waist (0.42 of the torso's length above the hip joints) down to the upper thighs (0.32 below them), 2.2 times
  as wide as the hip joints are apart, within 0.55 to 1.2 of the torso's length (a body seen from the side): a belt, briefs, a
  chastity belt.
- chest: from just under the collarbones down to under the bust, 1.15 times as wide as the shoulders: a bra, a harness.

`people` picks the largest person's region ("largest") or every person's ("all"). A person without the points a region needs
(the neck or a shoulder, and a hip) has none, so a picture with nobody found gives an empty mask, which a detailer leaves as it is.

A reference (white lines on black: the lineart map of a front view of the object alone) is cut to its drawn part and placed in
each region: scaled so its width is the region's, its top at the region's top, centred, and turned with the torso. The mask then
covers the placed drawing too, so the detailer redraws all of it.
"""

import numpy as np
from PIL import Image, ImageDraw

NECK, R_SHOULDER, L_SHOULDER, R_HIP, L_HIP = 1, 2, 5, 8, 11
REGIONS = ("hips", "chest")
PEOPLE = ("largest", "all")
# what counts as drawn in a reference map (0-1 brightness)
INK = 0.2


def _frame_of(pose):
    """The first frame of a POSE_KEYPOINT (a list with one dict per picture, or one dict)."""
    if isinstance(pose, list):
        return pose[0] if pose and isinstance(pose[0], dict) else {}
    return pose if isinstance(pose, dict) else {}


def _scale(frame, width, height):
    """What turns the frame's coordinates into pixels of a width x height picture: normalized ones its size, pixel ones its canvas's."""
    values = [value for person in frame.get("people") or [] for index, value in enumerate(person.get("pose_keypoints_2d") or []) if index % 3 != 2]
    if not values or max(values) <= 1.0:
        return float(width), float(height)
    return width / float(frame.get("canvas_width") or width), height / float(frame.get("canvas_height") or height)


def _points(person, scale_x, scale_y):
    values = person.get("pose_keypoints_2d") or []
    points = {}
    for index in range(len(values) // 3):
        x, y, confidence = values[index * 3:index * 3 + 3]
        if confidence > 0:
            points[index] = np.array([x * scale_x, y * scale_y], dtype=np.float64)
    return points


def _mean(points, indices):
    found = [points[index] for index in indices if index in points]
    return sum(found) / len(found) if found else None


def region_frame(points, region, grow=1.0):
    """The region of one person: its top centre, the torso's direction (`down`) and across it (`right`), its width and height in
    pixels; None when the person lacks the points it needs."""
    neck = points.get(NECK)
    if neck is None:
        neck = _mean(points, (R_SHOULDER, L_SHOULDER))
    hips = _mean(points, (R_HIP, L_HIP))
    if neck is None or hips is None:
        return None
    axis = hips - neck
    torso = float(np.hypot(*axis))
    if torso < 1.0:
        return None
    down = axis / torso
    right = np.array([down[1], -down[0]])

    def across(a, b):
        return abs(float(np.dot(points[a] - points[b], right))) if a in points and b in points else 0.0

    if region == "hips":
        width = min(max(2.2 * across(R_HIP, L_HIP), 0.55 * torso), 1.2 * torso)
        top = hips - down * 0.42 * torso
        height = 0.74 * torso
    elif region == "chest":
        width = min(max(1.15 * across(R_SHOULDER, L_SHOULDER), 0.6 * torso), 1.3 * torso)
        top = neck + down * 0.08 * torso
        height = 0.52 * torso
    else:
        raise ValueError(f"Unknown region {region!r}: one of {', '.join(REGIONS)}.")
    centre = top + down * height / 2
    width, height = width * grow, height * grow
    return {"top": centre - down * height / 2, "down": down, "right": right, "width": width, "height": height}


def body_regions(pose, width, height, region, people="largest", grow=1.0):
    """Every region found in the picture's pose, or only the largest person's."""
    frame = _frame_of(pose)
    scale_x, scale_y = _scale(frame, width, height)
    found = [found for found in (region_frame(_points(person, scale_x, scale_y), region, grow) for person in frame.get("people") or []) if found]
    if people == "largest" and found:
        found = [max(found, key=lambda item: item["width"] * item["height"])]
    return found


def corners(frame, height=None):
    """The four corners of a region (or of a placement `height` tall from its top), clockwise from the top left."""
    top, down, half = frame["top"], frame["down"], frame["right"] * frame["width"] / 2
    bottom = top + down * (frame["height"] if height is None else height)
    return [tuple(top - half), tuple(top + half), tuple(bottom + half), tuple(bottom - half)]


def draw_mask(width, height, polygons):
    image = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(image)
    for polygon in polygons:
        draw.polygon([(float(x), float(y)) for x, y in polygon], fill=255)
    return np.asarray(image, dtype=np.float32) / 255.0


def drawn_part(reference):
    """A reference map's drawn part (the box around its lines), grey 0-1; None when nothing is drawn."""
    grey = reference.mean(axis=2) if reference.ndim == 3 else reference
    rows, columns = np.nonzero(grey > INK)
    if not len(columns):
        return None
    return grey[rows.min():rows.max() + 1, columns.min():columns.max() + 1]


def place(width, height, frames, part):
    """The drawn part placed in every region on a black width x height map, and each placement's corners."""
    canvas = np.zeros((height, width), dtype=np.float32)
    outlines = []
    part_height, part_width = part.shape
    source = Image.fromarray((np.clip(part, 0.0, 1.0) * 255).astype(np.uint8), "L")
    for frame in frames:
        scale = frame["width"] / part_width
        top, down, right = frame["top"], frame["down"], frame["right"]
        # each pixel p of the map reads the part at u = (p - top)·right / scale + width / 2, v = (p - top)·down / scale
        coefficients = (
            right[0] / scale, right[1] / scale, -float(np.dot(top, right)) / scale + part_width / 2,
            down[0] / scale, down[1] / scale, -float(np.dot(top, down)) / scale,
        )
        placed = source.transform((width, height), Image.Transform.AFFINE, coefficients, resample=Image.Resampling.BILINEAR, fillcolor=0)
        canvas = np.maximum(canvas, np.asarray(placed, dtype=np.float32) / 255.0)
        outlines.append(corners(frame, height=part_height * scale))
    return canvas, outlines


def region_maps(pose, width, height, region, people="largest", grow=1.0, reference=None):
    """The mask of the regions (the placed reference included) and the placed reference map (black without one), both H x W, 0-1."""
    frames = body_regions(pose, width, height, region, people, grow)
    polygons = [corners(frame) for frame in frames]
    placed = np.zeros((height, width), dtype=np.float32)
    if reference is not None and frames:
        part = drawn_part(reference)
        if part is not None:
            placed, outlines = place(width, height, frames, part)
            polygons += outlines
    return draw_mask(width, height, polygons), placed, len(frames)
