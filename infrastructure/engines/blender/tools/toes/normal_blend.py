"""Hemisphere-safe local normal blending for a graft boundary."""
import numpy as np


def choose_normal(geometric, smooth, donors, weight):
    face = np.array(geometric, dtype=float, copy=True)
    length = np.linalg.norm(face)
    if length == 0:
        raise ValueError('Cannot shade a zero-area face.')
    face /= length
    base = np.array(smooth, dtype=float, copy=True)
    base_length = np.linalg.norm(base)
    base = base / base_length if base_length and np.dot(base, face) > 0 else face.copy()
    eligible = []
    for normal, distance in donors:
        value = np.array(normal, dtype=float, copy=True)
        size = np.linalg.norm(value)
        if size:
            value /= size
            if np.dot(value, face) > .1:
                eligible.append((np.dot(value, face) - distance, value))
    donor = max(eligible, key=lambda item: item[0])[1] if eligible else face
    result = base * (1 - weight) + donor * weight
    size = np.linalg.norm(result)
    if not size:
        return face
    result /= size
    return result if np.dot(result, face) > .1 else face
