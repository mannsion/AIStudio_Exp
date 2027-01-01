"""The engine's cameras on the worker's side (3d-plan.md §5b), shared by every GPU op.

A `CameraSpec` (contracts/api.ts) is a camera in the character frame: metres, +Y up, +Z the subject's front, +X the subject's
left; `toWorld` is camera to world, 4×4 row-major; the camera looks down its own -Z (OpenGL); `fovX` is the horizontal field
of view in radians; image origin top-left, pixel (i, j) centred at (i + 1/2, j + 1/2).

raster.py draws in a pinhole camera space with +x right, +y down, +z away from the camera and the principal point at the image
centre, so a world point p goes to raster space as R (p - eye) with OpenGL camera axes, then (x, y, z) -> (x, -y, -z); its pixel
is (W/2 + f x / z, H/2 + f y / z) with f = (W / 2) / tan(fovX / 2). Everything here takes numpy arrays or torch tensors
(differentiable in the points).
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np


def to_world(camera: Mapping[str, Any]) -> np.ndarray:
    """The camera's 4×4 camera-to-world matrix (float64)."""
    matrix = np.asarray(camera["toWorld"], dtype=np.float64).reshape(4, 4)
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"Camera {camera.get('id')!r} has a matrix that is not finite.")
    return matrix


def to_camera(camera: Mapping[str, Any]) -> np.ndarray:
    """The camera's 4×4 world-to-camera matrix (OpenGL camera space)."""
    return np.linalg.inv(to_world(camera))


def focal_px(camera: Mapping[str, Any]) -> float:
    """The focal length in pixels from the horizontal field of view and the image width."""
    fov = float(camera["fovX"])
    if not 0.0 < fov < math.pi:
        raise ValueError(f"Camera {camera.get('id')!r} has a field of view outside (0, pi) radians.")
    return 0.5 * float(camera["width"]) / math.tan(0.5 * fov)


def raster_points(camera: Mapping[str, Any], points):
    """World points (..., 3), metres, to raster.py's camera space (+x right, +y down, +z away)."""
    view = to_camera(camera)
    if hasattr(points, "detach"):
        import torch
        m = torch.as_tensor(view, dtype=points.dtype, device=points.device)
        cam = points @ m[:3, :3].T + m[:3, 3]
        return torch.stack([cam[..., 0], -cam[..., 1], -cam[..., 2]], dim=-1)
    pts = np.asarray(points, dtype=np.float64)
    cam = pts @ view[:3, :3].T + view[:3, 3]
    return np.stack([cam[..., 0], -cam[..., 1], -cam[..., 2]], axis=-1)


def raster_directions(camera: Mapping[str, Any], directions):
    """World directions (..., 3) (normals) to raster.py's camera space: rotation only."""
    rotation = to_camera(camera)[:3, :3]
    if hasattr(directions, "detach"):
        import torch
        m = torch.as_tensor(rotation, dtype=directions.dtype, device=directions.device)
        cam = directions @ m.T
        return torch.stack([cam[..., 0], -cam[..., 1], -cam[..., 2]], dim=-1)
    d = np.asarray(directions, dtype=np.float64) @ rotation.T
    return np.stack([d[..., 0], -d[..., 1], -d[..., 2]], axis=-1)


def project(camera: Mapping[str, Any], points):
    """World points (..., 3) to pixel coordinates (..., 2) (continuous; pixel centres at half-integers) and their depth along
    the view (..., ) in metres; a point behind the camera has depth <= 0 and a meaningless pixel."""
    raster = raster_points(camera, points)
    f = focal_px(camera)
    w, h = float(camera["width"]), float(camera["height"])
    z = raster[..., 2]
    if hasattr(raster, "detach"):
        import torch
        safe = torch.where(z.abs() > 1e-9, z, torch.full_like(z, 1e-9))
        return torch.stack([0.5 * w + f * raster[..., 0] / safe, 0.5 * h + f * raster[..., 1] / safe], dim=-1), z
    safe = np.where(np.abs(z) > 1e-9, z, 1e-9)
    return np.stack([0.5 * w + f * raster[..., 0] / safe, 0.5 * h + f * raster[..., 1] / safe], axis=-1), z


def look_at(eye: Sequence[float], target: Sequence[float], up: Sequence[float] = (0.0, 1.0, 0.0)) -> list[float]:
    """A camera-to-world matrix (row-major, 16 floats) for a camera at `eye` looking at `target` (OpenGL: it looks down its -Z,
    +Y as near `up` as the view allows)."""
    eye_v = np.asarray(eye, dtype=np.float64)
    forward = np.asarray(target, dtype=np.float64) - eye_v
    norm = np.linalg.norm(forward)
    if norm < 1e-12:
        raise ValueError("A camera cannot look at its own position.")
    forward /= norm
    right = np.cross(forward, np.asarray(up, dtype=np.float64))
    if np.linalg.norm(right) < 1e-9:
        right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    true_up = np.cross(right, forward)
    matrix = np.eye(4)
    matrix[:3, 0], matrix[:3, 1], matrix[:3, 2], matrix[:3, 3] = right, true_up, -forward, eye_v
    return [float(x) for x in matrix.reshape(-1)]
