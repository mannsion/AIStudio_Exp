"""Bounds for viewing extremities on upright, forward-facing person meshes."""
import numpy as np


def extremity_bounds(points):
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        return {name: None for name in ('footLeft', 'footRight', 'handDetailLeft', 'handDetailRight')}
    low, high = points.min(axis=0), points.max(axis=0)
    height = high[2] - low[2]
    midpoint = (low[0] + high[0]) / 2
    if height <= 0:
        return {name: None for name in ('footLeft', 'footRight', 'handDetailLeft', 'handDetailRight')}
    result = {}
    for side, sign in (('Left', 1), ('Right', -1)):
        side_points = points[(points[:, 0] - midpoint) * sign > 0]
        foot = side_points[side_points[:, 2] <= low[2] + height * .14]
        reach = (high[0] - midpoint) if sign > 0 else (midpoint - low[0])
        hand = side_points[(side_points[:, 0] - midpoint) * sign >= reach * .82]
        for name, selected in ((f'foot{side}', foot), (f'handDetail{side}', hand)):
            if len(selected) < 4:
                result[name] = None
                continue
            lower, upper = selected.min(axis=0), selected.max(axis=0)
            if np.max(upper - lower) <= height * 1e-6:
                result[name] = None
                continue
            result[name] = {'low': lower.tolist(), 'high': upper.tolist(), 'vertices': len(selected)}
    return result
