"""Select and summarize retained contact samples without assuming a floor."""
import numpy as np


def sample_indices(count, contacts=None, limit=8):
    if count < 2 or limit < 2:
        raise ValueError('Foot inspection requires at least two motion samples')
    if contacts is None:
        return sorted(set(np.linspace(0, count - 1, min(limit, count)).round().astype(int).tolist()))
    flags = np.asarray(contacts)
    if flags.shape != (count, 6) or not np.isfinite(flags).all():
        raise ValueError('Foot contacts must contain six finite flags per frame')
    down = flags > .5
    changes = np.flatnonzero(np.any(down[1:] != down[:-1], axis=1)) + 1
    candidates = sorted(set([0, count - 1] + changes.tolist()))
    if len(candidates) <= limit:
        return candidates
    return [candidates[i] for i in np.linspace(0, len(candidates) - 1, limit).round().astype(int)]


def contact_summary(positions, contacts, floor):
    """Summarize sole-marker displacement; floor is an inferred reference."""
    points = np.asarray(positions, dtype=np.float64)
    if points.ndim != 3 or points.shape[1:] != (4, 3) or not np.isfinite(points).all():
        raise ValueError('Sole trajectories must have shape frames × four markers × three coordinates')
    if contacts is None:
        return None
    flags = np.asarray(contacts)
    if flags.shape != (len(points), 6) or not np.isfinite(flags).all():
        raise ValueError('Foot contacts do not match the sampled clip')
    result = {}
    for marker, channel, name in ((0, 0, 'leftHeel'), (1, 1, 'leftToe'), (2, 3, 'rightHeel'), (3, 4, 'rightToe')):
        active = flags[:, channel] > .5
        steps = active[:-1] & active[1:]
        horizontal = np.linalg.norm(np.diff(points[:, marker, :2], axis=0), axis=1)[steps]
        above = points[active, marker, 2] - floor
        result[name] = {'contactFrames': int(active.sum()), 'consecutivePairs': int(steps.sum()),
                        'horizontalStepP95': float(np.quantile(horizontal, .95)) if len(horizontal) else None,
                        'horizontalStepMax': float(horizontal.max()) if len(horizontal) else None,
                        'heightP95AboveInferredFloor': float(np.quantile(above, .95)) if len(above) else None}
    return result
