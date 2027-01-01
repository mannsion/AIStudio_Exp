"""Transport authored vertex normals with facial surface deformation."""
import numpy as np


def normal_deltas(neutral, posed, triangles, base_normals):
    """Return glTF normal deltas in the common coordinate space of the inputs.

    Area-weighted geometric normals determine the shortest rotation; applying
    that rotation to the authored normals preserves their neutral shading.
    Vertices with undefined geometric normals retain their authored normal.
    """
    neutral = np.asarray(neutral, dtype=np.float64)
    posed = np.asarray(posed, dtype=np.float64)
    base = np.asarray(base_normals, dtype=np.float64)
    faces = np.asarray(triangles, dtype=np.int64)
    if neutral.ndim != 2 or neutral.shape[1] != 3 or posed.shape != neutral.shape or base.shape != neutral.shape:
        raise ValueError('Positions and normals must have matching Nx3 shapes')
    if faces.ndim != 2 or faces.shape[1] != 3 or (faces.size and (faces.min() < 0 or faces.max() >= len(neutral))):
        raise ValueError('Triangles must contain valid vertex indices')
    if not all(np.isfinite(value).all() for value in (neutral, posed, base)):
        raise ValueError('Positions and normals must be finite')

    def geometric(points):
        result = np.zeros_like(points)
        cross = np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])
        for corner in range(3):
            np.add.at(result, faces[:, corner], cross)
        length = np.linalg.norm(result, axis=1)
        valid = length > 1e-20
        result[valid] /= length[valid, None]
        return result, valid

    start, start_valid = geometric(neutral)
    end, end_valid = geometric(posed)
    valid = start_valid & end_valid
    axis = np.cross(start, end)
    cosine = np.clip(np.einsum('ij,ij->i', start, end), -1, 1)
    delta = np.zeros_like(base)
    ordinary = valid & (cosine > -1 + 1e-10)
    first = np.cross(axis[ordinary], base[ordinary])
    delta[ordinary] = first + np.cross(axis[ordinary], first) / (1 + cosine[ordinary, None])
    opposite = valid & ~ordinary
    if opposite.any():
        start_opposite = start[opposite]
        basis = np.eye(3)[np.argmin(np.abs(start_opposite), axis=1)]
        turn_axis = np.cross(start_opposite, basis)
        turn_axis /= np.linalg.norm(turn_axis, axis=1, keepdims=True)
        rotated = 2 * np.einsum('ij,ij->i', turn_axis, base[opposite])[:, None] * turn_axis - base[opposite]
        delta[opposite] = rotated - base[opposite]
    return delta
