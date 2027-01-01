"""Measure retained performance peaks in the actor's torso frame."""
import numpy as np


def angle(first, second):
    first, second = np.asarray(first, dtype=np.float64), np.asarray(second, dtype=np.float64)
    lengths = np.linalg.norm(first, axis=-1) * np.linalg.norm(second, axis=-1)
    if np.any(lengths <= 1e-10) or not np.isfinite(lengths).all():
        raise ValueError('Performance contains a degenerate arm segment')
    cosine = np.sum(first * second, axis=-1) / lengths
    return np.degrees(np.arccos(np.clip(cosine, -1., 1.)))


def select_peaks(rest_upper, upper, forearm, torso_rotation):
    """Return elbow flexion and torso-relative shoulder excursion peak frames."""
    rest_upper = np.asarray(rest_upper, dtype=np.float64)
    upper, forearm = np.asarray(upper, dtype=np.float64), np.asarray(forearm, dtype=np.float64)
    torso_rotation = np.asarray(torso_rotation, dtype=np.float64)
    if (rest_upper.shape != (3,) or upper.ndim != 2 or upper.shape[1] != 3 or
            forearm.shape != upper.shape or torso_rotation.shape != (len(upper), 3, 3) or not len(upper) or
            not np.isfinite(rest_upper).all() or not np.isfinite(upper).all() or
            not np.isfinite(forearm).all() or not np.isfinite(torso_rotation).all()):
        raise ValueError('Performance arm samples are invalid')
    flexion = angle(upper, forearm)
    relative = np.einsum('tji,tj->ti', torso_rotation, upper)
    excursion = angle(relative, np.broadcast_to(rest_upper, relative.shape))
    elbow = int(np.argmax(flexion))
    shoulder = int(np.argmax(excursion))
    return {'elbow': {'sourceFrame': elbow, 'angleDegrees': float(flexion[elbow])},
            'shoulder': {'sourceFrame': shoulder, 'angleDegrees': float(excursion[shoulder])}}
