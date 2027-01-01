"""Extend jaw morphs across a graft and adjacent retained skin."""
import numpy as np
from scipy.spatial import cKDTree


def _smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def extend_jaw(source, fields, query, mouth_y, neck_y, height):
    """Sample fitted facial jaw fields with a bounded lower-head falloff."""
    source = np.asarray(source, dtype=np.float64)
    query = np.asarray(query, dtype=np.float64)
    fields = np.asarray(fields, dtype=np.float64)
    if height <= 0 or len(source) < 4 or fields.shape[1:] != source.shape:
        raise ValueError('Jaw extension requires a fitted face and positive head height')
    if len(query) == 0:
        return np.zeros((len(fields), 0, 3), dtype=np.float64)
    distance, nearest = cKDTree(source).query(query, k=min(16, len(source)))
    # A finite support scale avoids unstable jumps as a query crosses a source
    # vertex; jaw motion is a broad field rather than a point interpolation.
    weights = 1 / (distance ** 2 + (height * .03) ** 2)
    weights /= weights.sum(axis=1, keepdims=True)
    sample = np.einsum('qk,sqkc->sqc', weights, fields[:, nearest])
    near = 1 - _smooth(height * .08, height * .30, distance[:, 0])
    below = 1 - _smooth(mouth_y, mouth_y + height * .20, query[:, 1])
    above = _smooth(neck_y - height * .20, neck_y + height * .02, query[:, 1])
    return sample * (near * below * above)[None, :, None]


def relax_jaw(points, faces, fields, free, tolerance, rounds=100):
    """Diffuse jaw motion over welded surface adjacency with fixed anchors."""
    points = np.asarray(points, dtype=np.float64)
    fields = np.asarray(fields, dtype=np.float64)
    free = np.asarray(free, dtype=bool)
    if tolerance <= 0 or fields.shape[1:] != points.shape or free.shape != (len(points),):
        raise ValueError('Jaw relaxation needs matching positions, fields and anchors')
    _, group = np.unique(np.rint(points / tolerance).astype(np.int64), axis=0, return_inverse=True)
    count = np.bincount(group)
    movable = np.bincount(group, weights=free.astype(float)) == count
    grouped = np.zeros((len(fields), len(count), 3), dtype=np.float64)
    for index in range(len(fields)):
        for axis in range(3):
            grouped[index, :, axis] = np.bincount(group, weights=fields[index, :, axis], minlength=len(count)) / count
    edges = np.sort(np.vstack([group[faces[:, [0, 1]]], group[faces[:, [1, 2]]], group[faces[:, [2, 0]]]]), axis=1)
    edges = np.unique(edges[edges[:, 0] != edges[:, 1]], axis=0)
    edges = edges[movable[edges].any(axis=1)]
    degree = np.bincount(edges.ravel(), minlength=len(count))
    for _ in range(rounds):
        for index in range(len(fields)):
            for axis in range(3):
                values = grouped[index, :, axis]
                total = np.bincount(edges[:, 0], weights=values[edges[:, 1]], minlength=len(count))
                total += np.bincount(edges[:, 1], weights=values[edges[:, 0]], minlength=len(count))
                values[movable] = .35 * values[movable] + .65 * total[movable] / np.maximum(degree[movable], 1)
    return grouped[:, group]
