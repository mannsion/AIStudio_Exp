"""Area-weighted normals shared across UV-split copies of a surface."""
import numpy as np


def welded_normals(mesh):
    points = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    if not len(points) or not len(faces):
        raise ValueError('A nondegenerate mesh is required for smooth normals.')
    span = np.ptp(points, axis=0).max()
    if not np.isfinite(span) or span <= 0:
        raise ValueError('A nondegenerate mesh is required for smooth normals.')
    _, same = np.unique(np.round(points / (span * 1e-6)).astype(np.int64), axis=0, return_inverse=True)
    same = same.ravel()
    corners = points[faces]
    weighted = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    total = np.zeros((same.max() + 1, 3))
    for k in range(3):
        np.add.at(total, same[faces[:, k]], weighted)
    return (total / np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-20))[same]
