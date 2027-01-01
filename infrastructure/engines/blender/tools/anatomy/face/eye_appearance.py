"""Calibrate the native eye atlas from registered portrait iris samples."""
import json
import math

import numpy as np
from PIL import Image
from scipy import ndimage


def portrait_iris(portrait, landmarks):
    image = np.asarray(portrait.convert('RGB'), dtype=np.float32) / 255.
    marks = np.asarray(landmarks, dtype=np.float64)
    if marks.ndim != 2 or marks.shape[0] < 478 or marks.shape[1] < 2 or not np.isfinite(marks[468:478, :2]).all():
        raise ValueError('Portrait iris landmarks are unavailable')
    colors = []
    for indices in ((468, 469, 470, 471, 472), (473, 474, 475, 476, 477)):
        center = marks[indices[0], :2]
        radius = float(np.median(np.linalg.norm(marks[list(indices[1:]), :2] - center, axis=1)))
        if not 4 <= radius <= min(image.shape[:2]) * .08:
            raise ValueError('Portrait iris landmarks have implausible size')
        x0, x1 = max(0, int(center[0] - radius)), min(image.shape[1], int(math.ceil(center[0] + radius + 1)))
        y0, y1 = max(0, int(center[1] - radius)), min(image.shape[0], int(math.ceil(center[1] + radius + 1)))
        y, x = np.mgrid[y0:y1, x0:x1]
        distance = np.hypot(x - center[0], y - center[1]) / radius
        pixels = image[y0:y1, x0:x1]
        brightness = pixels.mean(axis=2)
        valid = (distance >= .48) & (distance <= .83) & (brightness >= .12) & (brightness <= .8) & (pixels.max(axis=2) < .93)
        if np.count_nonzero(valid) < 16:
            raise ValueError('Portrait iris has insufficient visible color samples')
        colors.append(np.median(pixels[valid], axis=0))
    if np.max(np.abs(colors[0] - colors[1])) > .25:
        raise ValueError('Portrait iris color samples disagree')
    return np.median(colors, axis=0)


def calibrate_atlas(atlas, target):
    alpha = np.asarray(atlas.convert('RGBA'), dtype=np.uint8)[..., 3].copy()
    pixels = np.asarray(atlas.convert('RGB'), dtype=np.float32) / 255.
    labels, count = ndimage.label(pixels.max(axis=2) < .1)
    sizes = np.bincount(labels.ravel())
    candidates = sorted(range(1, count + 1), key=lambda label: sizes[label], reverse=True)[:2]
    if len(candidates) != 2 or min(sizes[label] for label in candidates) < pixels.shape[0] * pixels.shape[1] * .0005:
        raise ValueError('Native eye atlas pupil regions could not be identified')
    yy, xx = np.indices(pixels.shape[:2])
    weights = np.zeros(pixels.shape[:2], dtype=np.float32)
    for label in candidates:
        y, x = ndimage.center_of_mass(labels == label)
        radius = math.sqrt(float(sizes[label]) / math.pi)
        distance = np.hypot(xx - x, yy - y) / radius
        inner = np.clip((distance - 1.05) / .25, 0., 1.)
        outer = np.clip((3.15 - distance) / .25, 0., 1.)
        weights = np.maximum(weights, (inner * outer).astype(np.float32))
    weights[np.isin(labels, candidates)] = 0.
    source = np.median(pixels[weights > .95], axis=0)
    luminance = np.einsum('...c,c->...', pixels, np.array([.2126, .7152, .0722], dtype=np.float32))
    source_luminance = float(np.median(luminance[weights > .95]))
    if source_luminance < .01 or not np.isfinite(target).all():
        raise ValueError('Native or portrait iris color is invalid')
    mix = weights[..., None]
    detail = np.clip(luminance / source_luminance, .25, 1.75)
    calibrated = np.clip(detail[..., None] * target, 0., 1.)
    result = pixels * (1. - mix) + calibrated * mix
    rgb = np.rint(result * 255).astype(np.uint8)
    return Image.fromarray(np.dstack((rgb, alpha)), 'RGBA'), {'sourceRgb': source.tolist(), 'portraitRgb': target.tolist(),
        'method': 'portrait-chroma-native-luminance-v1', 'pupils': len(candidates)}


def prepare_eye_atlas(portrait_path, marks_path, source_path, output_path):
    with open(marks_path, encoding='utf-8') as handle:
        landmarks = json.load(handle).get('portrait')
    with Image.open(portrait_path) as portrait, Image.open(source_path) as atlas:
        result, metrics = calibrate_atlas(atlas, portrait_iris(portrait, landmarks))
    result.save(output_path)
    return metrics
