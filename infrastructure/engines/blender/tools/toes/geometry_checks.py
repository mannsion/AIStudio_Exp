"""Local triangle crossing comparison for toe geometry."""
import numpy as np
from mathutils.bvhtree import BVHTree
from intersections import strict_triangle_cross


def local_crossings(points, faces, changed, region, adjacency_points=None):
    """Return transverse interior crossings touching changed faces in a region."""
    local_ids = np.flatnonzero(region[faces].any(axis=1))
    changed_ids = np.flatnonzero(changed[faces].any(axis=1))
    if not len(changed_ids):
        return set()
    used = np.unique(faces[local_ids].reshape(-1))
    vertices = points[used].tolist()
    local_triangles = np.searchsorted(used, faces[local_ids])
    changed_triangles = np.searchsorted(used, faces[changed_ids])
    local = BVHTree.FromPolygons(vertices, local_triangles.tolist(), all_triangles=True)
    edited = BVHTree.FromPolygons(vertices, changed_triangles.tolist(), all_triangles=True)
    adjacency_points = points if adjacency_points is None else adjacency_points
    found = set()
    for changed_index, local_index in edited.overlap(local):
        first, second = int(changed_ids[changed_index]), int(local_ids[local_index])
        if first == second or np.intersect1d(faces[first], faces[second]).size:
            continue
        if any(np.array_equal(left, right) for left in adjacency_points[faces[first]] for right in adjacency_points[faces[second]]):
            continue
        if strict_triangle_cross(points[faces[first]], points[faces[second]]):
            found.add(tuple(sorted((first, second))))
    return found
