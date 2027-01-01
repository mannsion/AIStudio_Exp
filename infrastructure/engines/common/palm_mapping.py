"""Non-reflective, per-hand landmark mapping used by palm texture projection."""
import numpy as np
from scipy.spatial import Delaunay, QhullError


def signed(a, b, c):
    return (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])


def camera_frame(camera):
    """Return an orthonormal camera frame using the legacy front convention."""
    center = np.asarray(camera.get('center'), dtype=np.float64)
    right = np.asarray(camera.get('right'), dtype=np.float64)
    up = np.asarray(camera.get('up'), dtype=np.float64)
    scale = float(camera.get('scale', 0))
    if any(value.shape != (3,) or not np.isfinite(value).all() for value in (center, right, up)) or not np.isfinite(scale) or scale <= 0:
        raise ValueError('Invalid target hand camera')
    if abs(np.linalg.norm(right) - 1) > 1e-4 or abs(np.linalg.norm(up) - 1) > 1e-4 or abs(right @ up) > 1e-4:
        raise ValueError('Target hand camera axes are not orthonormal')
    away = -np.cross(right, up)
    return center, np.column_stack((right, away, up)), scale


def target_landmarks_in_world(points, camera):
    points = np.asarray(points, dtype=np.float64)
    if points.shape != (21, 2) or not np.isfinite(points).all():
        raise ValueError('Target hand needs 21 finite image landmarks')
    center, basis, scale = camera_frame(camera)
    right, up = basis[:, 0], basis[:, 2]
    return center + (points[:, :1] - .5) * scale * right + (.5 - points[:, 1:2]) * scale * up


class PalmMapping:
    def __init__(self, mesh_points, image_points):
        src = np.asarray(mesh_points, dtype=np.float64)
        dst = np.asarray(image_points, dtype=np.float64)
        if src.shape != (21, 2) or dst.shape != (21, 2) or not np.isfinite(src).all() or not np.isfinite(dst).all():
            raise ValueError('Each hand needs 21 finite 2D landmarks')
        # The wrist, index MCP and pinky MCP establish anatomical handedness.
        source_side = float(signed(src[0], src[5], src[17]))
        target_side = float(signed(dst[0], dst[5], dst[17]))
        if abs(source_side) < 1e-10 or abs(target_side) < 1e-10 or source_side * target_side <= 0:
            raise ValueError('Hand landmark chirality is degenerate or reflected')
        try:
            self.triangulation = Delaunay(src)
        except QhullError as error:
            raise ValueError('Hand landmarks cannot define a 2D surface') from error
        self.src, self.dst = src, dst
        triangles = self.triangulation.simplices
        original = signed(src[triangles[:, 0]], src[triangles[:, 1]], src[triangles[:, 2]])
        mapped = signed(dst[triangles[:, 0]], dst[triangles[:, 1]], dst[triangles[:, 2]])
        # A local fold is never painted. The original authored pixel remains.
        self.valid = original * mapped > 1e-12
        self.folded = int((~self.valid).sum())

    def project(self, positions):
        positions = np.asarray(positions, dtype=np.float64)
        simplex = self.triangulation.find_simplex(positions)
        legal = simplex >= 0
        index = np.nonzero(legal)[0]
        legal[index] &= self.valid[simplex[index]]
        index = np.nonzero(legal)[0]
        result = np.zeros((len(positions), 2), dtype=np.float64)
        if len(index):
            cells = simplex[index]
            transform = self.triangulation.transform[cells]
            first = np.einsum('nij,nj->ni', transform[:, :2], positions[index] - transform[:, 2])
            bary = np.column_stack((first, 1 - first.sum(axis=1)))
            result[index] = np.einsum('ni,nij->nj', bary, self.dst[self.triangulation.simplices[cells]])
        return result, legal
