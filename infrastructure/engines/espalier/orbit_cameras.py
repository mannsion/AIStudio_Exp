"""Convert estimated orbit cameras to Pixal3D's c2w convention for diagnostics."""
import math

import numpy as np


# DA3/OpenCV camera axes are right, down, forward; Pixal uses right, up, back.
CV_TO_PIXAL = np.diag([1.0, -1.0, -1.0, 1.0])


def convert(views, width, height, max_disagreement=20.0):
    """Fit a common target from foreground-center rays and normalize to a unit-height object.

    Each view supplies cameraToWorld, intrinsics in width/height coordinates and a
    foreground bbox (left, top, right, bottom) in the same coordinates. These are
    estimates: this does not establish consistency of the generated orbit.
    """
    if width <= 0 or height <= 0 or width != height:
        raise ValueError('Pixal diagnostic cameras require square, uncropped frames.')
    kept = [v for v in views if v.get('selected') and v.get('headDisagreementDegrees', 0) <= max_disagreement]
    if len(kept) < 3 or kept[0]['frame'] != 0:
        raise ValueError('At least three reliable views, including front frame 0, are required.')
    centers, rays, matrices = [], [], []
    for view in kept:
        camera = np.asarray(view['cameraToWorld'], dtype=float)
        intrinsics = np.asarray(view['intrinsics'], dtype=float)
        box = np.asarray(view['bbox'], dtype=float)
        if camera.shape != (4, 4) or intrinsics.shape != (3, 3) or box.shape != (4,) or not np.isfinite(camera).all() or not np.isfinite(intrinsics).all() or not np.isfinite(box).all():
            raise ValueError('Invalid camera, intrinsics or foreground bbox.')
        if not np.allclose(camera[3], [0, 0, 0, 1], atol=1e-6):
            raise ValueError('Camera transform must be homogeneous.')
        rotation = camera[:3, :3]
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3) or not np.isclose(np.linalg.det(rotation), 1, atol=1e-3):
            raise ValueError('Camera rotation is not orthonormal.')
        if intrinsics[0, 0] <= 0 or intrinsics[1, 1] <= 0 or not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
            raise ValueError('Invalid focal length or foreground bounds.')
        if abs(intrinsics[0, 2] - width / 2) > width * 0.01 or abs(intrinsics[1, 2] - height / 2) > height * 0.01:
            raise ValueError('Pixal3D cannot represent an off-center principal point.')
        if abs(intrinsics[0, 1]) > 1e-6 or abs(intrinsics[1, 0]) > 1e-6:
            raise ValueError('Pixal3D cannot represent skewed intrinsics.')
        pixel = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2, 1.0])
        ray = rotation @ np.linalg.solve(intrinsics, pixel)
        ray /= np.linalg.norm(ray)
        centers.append(camera[:3, 3]); rays.append(ray); matrices.append(camera)
    centers, rays = np.asarray(centers), np.asarray(rays)
    rejection = np.eye(3)[None] - rays[:, :, None] * rays[:, None, :]
    system = rejection.sum(axis=0)
    if np.linalg.cond(system) > 1e6:
        raise ValueError('Camera rays do not determine a common target.')
    target = np.linalg.solve(system, np.einsum('nij,nj->i', rejection, centers))
    toward = target - centers
    if np.any(np.einsum('ni,ni->n', toward, rays) <= 0):
        raise ValueError('Estimated target lies behind a camera.')
    # At unit object height, projected front height sets the approximate camera
    # distance. This assumes little depth variation and is a diagnostic estimate.
    front = kept[0]
    focal_x = float(front['intrinsics'][0][0])
    height_fraction = (front['bbox'][3] - front['bbox'][1]) / height
    desired_distance = focal_x / width / height_fraction
    radius = np.linalg.norm(toward[0])
    if radius < 1e-8:
        raise ValueError('Front camera and estimated target coincide.')
    scale = desired_distance / radius
    frames = []
    for view, camera in zip(kept, matrices):
        transformed = camera.copy()
        transformed[:3, 3] = (transformed[:3, 3] - target) * scale
        transformed = transformed @ CV_TO_PIXAL
        fov = 2 * math.atan(width / (2 * float(view['intrinsics'][0][0])))
        frames.append({'file_path': view['file_path'], 'name': f"frame{view['frame']:03d}", 'camera_angle_x': fov, 'transform_matrix': transformed.tolist()})
    misses = np.linalg.norm(np.einsum('nij,nj->ni', rejection, toward), axis=1)
    up = -np.mean([camera[:3, 1] for camera in matrices], axis=0)
    up /= np.linalg.norm(up)
    radial = centers - target
    radial -= np.outer(radial @ up, up)
    lengths = np.linalg.norm(radial, axis=1)
    if np.any(lengths < 1e-8):
        raise ValueError('A camera is directly above the estimated target.')
    radial /= lengths[:, None]
    front_axis = radial[0]
    angles = np.mod(np.arctan2(radial @ np.cross(up, front_axis), radial @ front_axis), 2 * math.pi)
    ordered = np.sort(angles)
    gaps = np.diff(np.r_[ordered, ordered[0] + 2 * math.pi])
    return {'mesh_scale': 1.0, 'frames': frames}, {'target': target.tolist(), 'scale': float(scale), 'frontDistance': float(desired_distance), 'rayMiss': misses.tolist(), 'frameIds': [v['frame'] for v in kept], 'maxAzimuthGapDegrees': float(np.degrees(gaps.max())), 'focalAspectRatios': [float(v['intrinsics'][0][0] / v['intrinsics'][1][1]) for v in kept], 'geometryConsistencyVerified': False}
