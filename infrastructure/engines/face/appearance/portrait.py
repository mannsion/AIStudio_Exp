"""Project an existing registered portrait onto the final graft's skin UVs."""
import numpy as np
from scipy import ndimage
from scipy.spatial import Delaunay, QhullError


def _signed(points):
    a, b, c = points[:, 0], points[:, 1], points[:, 2]
    return (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])


def project_portrait(atlas, portrait, positions, uv, faces, face_landmarks, portrait_landmarks):
    """Return an atlas with a feathered, landmark-registered graft projection.

    Positions and landmarks use face-space x/right, y/up. Portrait landmarks
    use normalized image x/right, y/down. UVs follow glTF image coordinates.
    """
    atlas = np.asarray(atlas)
    portrait = np.asarray(portrait)
    positions = np.asarray(positions, dtype=np.float64)
    uv = np.asarray(uv, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    source = np.asarray(face_landmarks, dtype=np.float64)
    target = np.asarray(portrait_landmarks, dtype=np.float64).copy()
    if atlas.ndim != 3 or atlas.shape[2] != 3 or atlas.dtype != np.uint8 or portrait.ndim != 3 or portrait.shape[2] != 3:
        raise ValueError('Portrait projection needs RGB atlas and portrait images')
    if positions.ndim != 2 or positions.shape[1] != 3 or uv.shape != (len(positions), 2) or faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError('Portrait projection needs indexed face positions and UV triangles')
    if source.ndim != 2 or source.shape[1] != 2 or target.shape != source.shape or len(source) < 3:
        raise ValueError('Portrait projection needs matching 2D facial landmarks')
    if not all(np.isfinite(value).all() for value in (positions, uv, source, target)) or (faces < 0).any() or (faces >= len(positions)).any():
        raise ValueError('Portrait projection received invalid geometry or landmarks')
    target[:, 1] = 1 - target[:, 1]
    try:
        mapping = Delaunay(source)
    except QhullError as error:
        raise ValueError('Portrait landmarks do not form a usable face map') from error
    cells = mapping.simplices
    original = _signed(source[cells])
    mapped = _signed(target[cells])
    valid_cells = original * mapped > 1e-14
    if not valid_cells.any():
        raise ValueError('Portrait landmarks produce no non-folded face map')

    xyz = positions[faces]
    normal = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    lengths = np.linalg.norm(normal, axis=1)
    # Only front-facing triangles on a compact chart can receive the portrait.
    tri_uv = uv[faces]
    edges = np.linalg.norm(tri_uv - np.roll(tri_uv, 1, axis=1), axis=2).max(axis=1)
    keep = (lengths > 1e-14) & (normal[:, 2] > lengths * .1) & (edges < .12)
    keep &= ((tri_uv >= 0) & (tri_uv <= 1)).all(axis=(1, 2))
    indices = np.flatnonzero(keep)
    if not len(indices):
        raise ValueError('Portrait projection found no front-facing compact UV triangles')
    h, w = atlas.shape[:2]
    lo = np.maximum(np.floor(tri_uv[indices].min(axis=(0, 1)) * [w, h]).astype(int) - 1, 0)
    hi = np.minimum(np.ceil(tri_uv[indices].max(axis=(0, 1)) * [w, h]).astype(int) + 1, [w, h])
    if np.any(hi <= lo):
        raise ValueError('Portrait projection UV bounds are empty')
    width, height = (hi - lo).tolist()
    depth = np.full((height, width), -np.inf, dtype=np.float32)
    image_xy = np.zeros((height, width, 2), dtype=np.float32)
    for index in indices:
        pixel = tri_uv[index] * [w, h] - lo
        lower = np.maximum(np.floor(pixel.min(axis=0) - .5).astype(int), 0)
        upper = np.minimum(np.ceil(pixel.max(axis=0) + .5).astype(int), [width, height])
        if np.any(upper <= lower):
            continue
        a, b, c = pixel
        determinant = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(determinant) < 1e-12:
            continue
        xx, yy = np.meshgrid(np.arange(lower[0], upper[0]) + .5, np.arange(lower[1], upper[1]) + .5)
        first = ((b[1] - c[1]) * (xx - c[0]) + (c[0] - b[0]) * (yy - c[1])) / determinant
        second = ((c[1] - a[1]) * (xx - c[0]) + (a[0] - c[0]) * (yy - c[1])) / determinant
        third = 1 - first - second
        inside = (first >= 0) & (second >= 0) & (third >= 0)
        if not inside.any():
            continue
        bary = np.stack((first[inside], second[inside], third[inside]), axis=1)
        world = bary @ xyz[index]
        simplex = mapping.find_simplex(world[:, :2])
        legal = simplex >= 0
        legal[legal] &= valid_cells[simplex[legal]]
        rows, cols = np.nonzero(inside)
        rows, cols, world, simplex = rows[legal] + lower[1], cols[legal] + lower[0], world[legal], simplex[legal]
        if not len(rows):
            continue
        first_two = np.einsum('nij,nj->ni', mapping.transform[simplex, :2], world[:, :2] - mapping.transform[simplex, 2])
        landmark_bary = np.column_stack((first_two, 1 - first_two.sum(axis=1)))
        projected = np.einsum('ni,nij->nj', landmark_bary, target[cells[simplex]])
        newer = world[:, 2] > depth[rows, cols]
        rows, cols = rows[newer], cols[newer]
        depth[rows, cols] = world[newer, 2]
        image_xy[rows, cols] = projected[newer]
    painted = np.isfinite(depth)
    if not painted.any():
        raise ValueError('Portrait projection has no visible face texels')
    py, px = np.nonzero(painted)
    image_points = image_xy[py, px]
    ph, pw = portrait.shape[:2]
    sample_x = image_points[:, 0] * (pw - 1)
    sample_y = (1 - image_points[:, 1]) * (ph - 1)
    legal = (sample_x >= 0) & (sample_x <= pw - 1) & (sample_y >= 0) & (sample_y <= ph - 1)
    painted[py[~legal], px[~legal]] = False
    py, px, sample_x, sample_y = py[legal], px[legal], sample_x[legal], sample_y[legal]
    if not len(py):
        raise ValueError('Portrait projection landed outside the image')
    projected = np.stack([ndimage.map_coordinates(portrait[:, :, channel], [sample_y, sample_x], order=1, mode='nearest')
                          for channel in range(3)], axis=1).astype(np.float32)
    # Match only a robust low-frequency color offset at the feathered boundary.
    distance = ndimage.distance_transform_edt(painted)
    feather = max(3., min(width, height) * .04)
    weight = np.clip(distance[py, px] / feather, 0, 1)
    weight = weight * weight * (3 - 2 * weight)
    existing = atlas[py + lo[1], px + lo[0]].astype(np.float32)
    ring = (weight > .15) & (weight < .85)
    offset = np.median(existing[ring] - projected[ring], axis=0) if ring.sum() >= 32 else np.zeros(3)
    offset = np.clip(offset, -30, 30)
    result = atlas.copy()
    result[py + lo[1], px + lo[0]] = np.clip(existing * (1 - weight[:, None]) + (projected + offset) * weight[:, None], 0, 255).astype(np.uint8)
    return result, {'paintedPixels': int(len(py)), 'foldedLandmarkCells': int((~valid_cells).sum()),
                    'uvBounds': [int(lo[0]), int(lo[1]), int(hi[0]), int(hi[1])],
                    'colorOffset': [round(float(value), 2) for value in offset]}
