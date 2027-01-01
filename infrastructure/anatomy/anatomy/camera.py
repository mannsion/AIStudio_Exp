"""The one camera every renderer and every measurement agrees on (3d-implementation.md §8), in numpy.

It mirrors `apps/desktop/src/plugins/modeling/domain/measure/camera.ts` term for term: the canonical frame (+Y up, +Z toward the
front camera, +X to the image's right in the front view), a camera looking down its own -Z, OpenGL clip space, the sensor spanning
the image's larger side (focal px = lensMm / sensorMm × max(width, height)), image origin at the top-left corner with v down (pixel
(i, j)'s centre is (i + 0.5, j + 0.5)). Matrices are 4×4 row-major. Depth is planar: the distance along the camera's -Z.
`camera_of` computes in plain Python floats in camera.ts's order so its record is the same numbers the app computes.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

Vec3 = Sequence[float]


def _sub(a: Vec3, b: Vec3) -> list[float]:
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vec3, b: Vec3) -> list[float]:
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _normalize(a: Vec3) -> list[float]:
    length = math.hypot(a[0], a[1], a[2])
    return [a[0] / length, a[1] / length, a[2] / length] if length > 0 else [0.0, 0.0, 0.0]


def focal_px(shot: dict[str, Any]) -> float:
    return shot["lensMm"] / shot["sensorMm"] * max(shot["width"], shot["height"])


def look_at(eye: Vec3, target: Vec3, up: Vec3) -> list[float]:
    f = _normalize(_sub(target, eye))
    r = _normalize(_cross(f, up))
    u = _cross(r, f)
    return [r[0], r[1], r[2], -_dot(r, eye), u[0], u[1], u[2], -_dot(u, eye), -f[0], -f[1], -f[2], _dot(f, eye), 0, 0, 0, 1]


def perspective(focal: float, width: int, height: int, near: float, far: float) -> list[float]:
    return [2 * focal / width, 0, 0, 0, 0, 2 * focal / height, 0, 0, 0, 0, -(far + near) / (far - near), -2 * far * near / (far - near), 0, 0, -1, 0]


def multiply(a: Sequence[float], b: Sequence[float]) -> list[float]:
    out = [0.0] * 16
    for r in range(4):
        for c in range(4):
            for k in range(4):
                out[r * 4 + c] += a[r * 4 + k] * b[k * 4 + c]
    return out


def camera_of(shot: dict[str, Any]) -> dict[str, Any]:
    """The CharacterCamera record of a CharacterShot, the same numbers as camera.ts's `cameraOf`."""
    focal = focal_px(shot)
    eye = [float(x) for x in shot["eye"]]
    target = [float(x) for x in shot["target"]]
    view = look_at(eye, target, [float(x) for x in shot["up"]])
    projection = perspective(focal, shot["width"], shot["height"], shot["nearM"], shot["farM"])
    return {
        "view": view, "projection": projection, "viewProjection": multiply(projection, view), "eye": eye, "target": target,
        "nearM": shot["nearM"], "farM": shot["farM"], "width": shot["width"], "height": shot["height"], "focalPx": focal,
    }


def _rotation(camera: dict[str, Any]) -> np.ndarray:
    """The view's 3×3 rotation (world → camera); its transpose takes camera directions to world."""
    return np.asarray(camera["view"], np.float64).reshape(4, 4)[:3, :3]


def _translation(camera: dict[str, Any]) -> np.ndarray:
    return np.asarray(camera["view"], np.float64).reshape(4, 4)[:3, 3]


def camera_directions(camera: dict[str, Any]) -> np.ndarray:
    """The camera-space direction through every pixel centre, (height × width, 3) row-major, z = -1 (not normalised)."""
    w, h, f = camera["width"], camera["height"], camera["focalPx"]
    u = np.arange(w, dtype=np.float64) + 0.5
    v = np.arange(h, dtype=np.float64) + 0.5
    uu, vv = np.meshgrid(u, v)
    d = np.empty((h * w, 3), np.float64)
    d[:, 0] = ((uu - w / 2) / f).ravel()
    d[:, 1] = (-(vv - h / 2) / f).ravel()
    d[:, 2] = -1.0
    return d


def pixel_rays(camera: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """One ray per pixel centre, row-major (height × width, 3): origins at the eye, unit world directions."""
    d = camera_directions(camera) @ _rotation(camera)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    origins = np.broadcast_to(np.asarray(camera["eye"], np.float64), d.shape).copy()
    return origins, d


def project(camera: dict[str, Any], points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """World points (n, 3) to continuous pixel coordinates u, v and planar depth (negative: behind the camera)."""
    c = np.asarray(points, np.float64).reshape(-1, 3) @ _rotation(camera).T + _translation(camera)
    depth = -c[:, 2]
    f = camera["focalPx"]
    return camera["width"] / 2 + f * c[:, 0] / depth, camera["height"] / 2 - f * c[:, 1] / depth, depth


def unproject(camera: dict[str, Any], u: np.ndarray, v: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """Continuous pixel coordinates at planar depths back to world points (n, 3)."""
    u, v, depth = (np.asarray(x, np.float64).ravel() for x in (u, v, depth))
    f = camera["focalPx"]
    c = np.stack([(u - camera["width"] / 2) * depth / f, -(v - camera["height"] / 2) * depth / f, -depth], axis=1)
    return (c - _translation(camera)) @ _rotation(camera)
