"""Strict transverse triangle crossings, excluding boundary contacts."""
import numpy as np


def _segment_crosses_triangle(start, end, triangle, tolerance=1e-7):
    direction = end - start
    first = triangle[1] - triangle[0]
    second = triangle[2] - triangle[0]
    p = np.cross(direction, second)
    determinant = float(np.dot(first, p))
    scale = np.linalg.norm(direction) * np.linalg.norm(first) * np.linalg.norm(second)
    if scale == 0 or abs(determinant) <= scale * tolerance:
        return False
    inverse = 1.0 / determinant
    offset = start - triangle[0]
    u = float(np.dot(offset, p)) * inverse
    q = np.cross(offset, first)
    v = float(np.dot(direction, q)) * inverse
    t = float(np.dot(second, q)) * inverse
    return tolerance < u and tolerance < v and u + v < 1 - tolerance and tolerance < t < 1 - tolerance


def strict_triangle_cross(first, second):
    """Detect transverse interior intersections, not coplanar or touching faces."""
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    return any(_segment_crosses_triangle(first[i], first[(i + 1) % 3], second) for i in range(3)) or any(
        _segment_crosses_triangle(second[i], second[(i + 1) % 3], first) for i in range(3))
