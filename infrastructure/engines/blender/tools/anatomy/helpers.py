"""Transport authored MPFB helper vertices with the fitted body displacement."""
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree


def transport_tights(before, after, body_indices, helper_indices, height, neighbors=4):
    """Carry the existing body displacement to nearby tights helpers, without new fitting."""
    before = np.asarray(before, dtype=np.float64)
    after = np.asarray(after, dtype=np.float64)
    body_indices = np.asarray(body_indices, dtype=np.int64)
    helper_indices = np.asarray(helper_indices, dtype=np.int64)
    if not len(body_indices) or not len(helper_indices) or before.shape != after.shape:
        raise ValueError('Body and helper vertices are required for displacement transport')
    tree = KDTree(len(body_indices))
    for index in body_indices:
        tree.insert(Vector(before[index]), int(index))
    tree.balance()
    delta = after - before
    result = after.copy()
    floor = max(float(height) * 1e-5, 1e-12)
    for index in helper_indices:
        nearby = tree.find_n(Vector(before[index]), min(neighbors, len(body_indices)))
        weights = np.asarray([1 / max(item[2], floor) ** 2 for item in nearby])
        offsets = np.asarray([delta[item[1]] for item in nearby])
        result[index] += np.average(offsets, axis=0, weights=weights)
    return result
