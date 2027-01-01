"""Global positioning of authored topology before armature-driven posing."""
import numpy as np


def uniform_alignment(points, target_bounds, template_bounds):
    """Apply one positive uniform scale and translation to body and helpers."""
    target_low, target_high = (np.asarray(value, dtype=np.float64) for value in target_bounds)
    low, high = (np.asarray(value, dtype=np.float64) for value in template_bounds)
    height = high[2] - low[2]
    target_height = target_high[2] - target_low[2]
    if not np.isfinite(height) or not np.isfinite(target_height) or min(height, target_height) <= 1e-9:
        raise ValueError('Template and sculpt must have positive finite height')
    scale = target_height / height
    centre = (low[:2] + high[:2]) / 2
    target_centre = (target_low[:2] + target_high[:2]) / 2
    return (np.asarray(points, dtype=np.float64) - np.r_[centre, low[2]]) * scale + np.r_[target_centre, target_low[2]]


def smooth_displacements(raw, edges, mobility, rounds=12):
    """Diffuse offsets on topology while honoring smoothly weighted protected regions."""
    raw = np.asarray(raw, dtype=np.float64)
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    mobility = np.clip(np.asarray(mobility, dtype=np.float64), 0, 1)
    field = raw.copy()
    if len(edges):
        count = np.bincount(edges.ravel(), minlength=len(raw)).astype(np.float64)
        for _ in range(rounds):
            neighbours = np.zeros_like(field)
            np.add.at(neighbours, edges[:, 0], field[edges[:, 1]])
            np.add.at(neighbours, edges[:, 1], field[edges[:, 0]])
            field = (.35 * raw + .65 * neighbours / np.maximum(count[:, None], 1)) * mobility[:, None]
    return field
