"""Calibrate portrait color using registered skin-only facial regions."""
import numpy as np


def skin_support(portrait_xy, portrait_color, landmarks, *, anchors=(151, 50, 205, 280, 425), minimum=64):
    portrait_xy = np.asarray(portrait_xy, dtype=np.float64)
    portrait_color = np.asarray(portrait_color, dtype=np.float32)
    landmarks = np.asarray(landmarks, dtype=np.float64)
    if landmarks.ndim != 2 or landmarks.shape[0] < 426 or landmarks.shape[1] < 2:
        raise ValueError('Registered facial skin calibration needs complete landmarks')
    span = float(np.linalg.norm(landmarks[33, :2] - landmarks[263, :2]))
    if not np.isfinite(span) or span <= 1:
        raise ValueError('Registered facial skin calibration has invalid eye span')
    selected = np.zeros(len(portrait_xy), dtype=bool)
    for index in anchors:
        selected |= np.sum((portrait_xy - landmarks[index, :2]) ** 2, axis=1) <= (.055 * span) ** 2
    selected &= ~feature_exclusion(portrait_xy, landmarks)
    selected &= np.isfinite(portrait_color).all(axis=1)
    candidates = np.flatnonzero(selected)
    if len(candidates) < minimum:
        raise ValueError('Insufficient registered forehead and cheek skin for color calibration')
    skin = portrait_color[candidates]
    center = np.median(skin, axis=0)
    keep = (skin.mean(axis=1) > max(.08, float(center.mean()) - .15)) & (np.max(np.abs(skin - center), axis=1) < .20)
    candidates = candidates[keep]
    if len(candidates) < minimum:
        raise ValueError('Insufficient unshadowed registered skin for color calibration')
    return candidates


def feature_exclusion(portrait_xy, landmarks):
    """Exclude feature neighborhoods from low-frequency skin estimation only."""
    xy = np.asarray(portrait_xy, dtype=np.float64)
    landmarks = np.asarray(landmarks, dtype=np.float64)
    span = float(np.linalg.norm(landmarks[33, :2] - landmarks[263, :2]))
    groups = ((33, 133, 160, 158, 153, 144, 70, 63, 105, 66, 107),
              (362, 263, 385, 387, 373, 380, 336, 296, 334, 293, 300),
              (61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91),
              (1, 2, 98, 327))
    excluded = np.zeros(len(xy), dtype=bool)
    for group in groups:
        values = landmarks[list(group), :2]
        low, high = values.min(axis=0) - .035 * span, values.max(axis=0) + .035 * span
        excluded |= np.all((xy >= low) & (xy <= high), axis=1)
    return excluded


def local_skin_offsets(position, portrait_xy, portrait_color, existing, landmarks, head_height):
    position = np.asarray(position, dtype=np.float64)
    portrait_color = np.asarray(portrait_color, dtype=np.float32)
    existing = np.asarray(existing, dtype=np.float32)
    if head_height <= 0 or not np.isfinite(existing).all():
        raise ValueError('Invalid facial skin calibration input')
    centers, offsets, counts = [], [], []
    for anchor in (151, 50, 205, 280, 425):
        candidates = skin_support(portrait_xy, portrait_color, landmarks, anchors=(anchor,), minimum=16)
        centers.append(np.median(position[candidates], axis=0))
        offsets.append(np.median(existing[candidates] - portrait_color[candidates], axis=0))
        counts.append(int(len(candidates)))
    centers, offsets = np.asarray(centers), np.asarray(offsets)
    radius = .12 * head_height
    weighted = np.zeros((len(position), 3), dtype=np.float64)
    total = np.zeros(len(position), dtype=np.float64)
    for center, offset in zip(centers, offsets):
        distance2 = np.sum((position - center) ** 2, axis=1)
        weight = 1 / (1 + distance2 / (radius * radius)) ** 2
        weighted += weight[:, None] * offset
        total += weight
    local = weighted / np.maximum(total[:, None], 1e-20)
    return local.astype(np.float32), {'skinSamples': sum(counts), 'roiSamples': counts, 'roiOffsets': offsets.tolist(), 'blendRadius': radius}
