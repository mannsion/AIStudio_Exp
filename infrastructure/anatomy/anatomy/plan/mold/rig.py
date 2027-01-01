"""The mold rig (docs/design.md §7.1): orthographic, level cameras framed from the grown body.

Eight body cameras every 45° (azimuth 0 faces the subject's front, 90 their left side) at 1536 × 2048 px share one mm per pixel
and one centre, so the whole A-pose body (arms included) fits every view with a 6 % margin on each side; three head cameras (face,
face_left, face_right) at 1024 × 1024 frame the head and neck. A camera is the contract's `MoldCamera` (api.ts), a dict:
`forward` = −(sin a, 0, cos a), `right` = normalize(forward × Y), `up` = right × forward, and a world point p (mm, +Y up, +Z the
front, +X the subject's left) lands at pixel u = width/2 + (p − center)·right / mmPerPx, v = height/2 − (p − center)·up / mmPerPx
(continuous, (0, 0) the top-left corner of the image, pixel (i, j) centred at (i + ½, j + ½)).
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

BODY_VIEWS = (("front", 0), ("front_left", 45), ("left", 90), ("back_left", 135), ("back", 180), ("back_right", 225),
              ("right", 270), ("front_right", 315))
HEAD_VIEWS = (("face", 0), ("face_left", 90), ("face_right", 270))
BODY_SIZE = (1536, 2048)
HEAD_SIZE = (1024, 1024)
MARGIN = 0.06  # of the image on each side
UP = np.array([0.0, 1.0, 0.0])


def basis(azimuth_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(forward, right, up) unit vectors of the camera at an azimuth."""
    a = math.radians(azimuth_deg)
    forward = np.array([-math.sin(a), 0.0, -math.cos(a)])
    right = np.cross(forward, UP)
    right = right / np.linalg.norm(right)
    up = np.cross(right, forward)
    return tuple(np.round(v, 12) + 0.0 for v in (forward, right, up))  # type: ignore[return-value]


def make_camera(cid: str, azimuth_deg: float, centre: Sequence[float], mm_per_px: float, size: tuple[int, int]) -> dict[str, Any]:
    forward, right, up = basis(azimuth_deg)
    return {"id": cid, "azimuthDeg": float(azimuth_deg), "center": [float(x) for x in centre], "right": right.tolist(),
            "up": up.tolist(), "forward": forward.tolist(), "mmPerPx": float(mm_per_px), "width": int(size[0]), "height": int(size[1])}


def vec(cam: Mapping[str, Any], key: str) -> np.ndarray:
    return np.asarray(cam[key], np.float64)


def project(cam: Mapping[str, Any], P) -> np.ndarray:
    """(n, 2) pixel coordinates (u right, v down) of world points (n, 3) mm."""
    d = np.asarray(P, np.float64).reshape(-1, 3) - vec(cam, "center")
    mm = float(cam["mmPerPx"])
    u = cam["width"] / 2.0 + d @ vec(cam, "right") / mm
    v = cam["height"] / 2.0 - d @ vec(cam, "up") / mm
    return np.stack([u, v], -1)


def project_keypoints(cam: Mapping[str, Any], P, present=None, score: float = 1.0) -> list[list[float]]:
    """Keypoints [[u, v, score], …] of world points (n, 3); a point whose `present` is false gets score 0."""
    uv = project(cam, P)
    keep = np.ones(len(uv), bool) if present is None else np.asarray(present, bool)
    return [[float(u), float(v), float(score if k else 0.0)] for (u, v), k in zip(uv, keep)]


def ray_origin(cam: Mapping[str, Any], u: float, v: float) -> np.ndarray:
    """The world point on the camera's centre plane that lands at pixel (u, v)."""
    mm = float(cam["mmPerPx"])
    return vec(cam, "center") + (u - cam["width"] / 2.0) * mm * vec(cam, "right") - (v - cam["height"] / 2.0) * mm * vec(cam, "up")


def body_cameras(V) -> list[dict[str, Any]]:
    """The eight body cameras framing the skin vertices V (n, 3) mm: one shared centre (the box's middle) and mm per pixel (the
    largest the height and every view's width ask for, rounded up to 1e-4), the body filling 1 − 2·MARGIN of the image."""
    V = np.asarray(V, np.float64)
    lo, hi = V.min(0), V.max(0)
    centre = (lo + hi) / 2.0
    w, h = BODY_SIZE
    usable = 1.0 - 2.0 * MARGIN
    mm = float(hi[1] - lo[1]) / (h * usable)
    for _, az in BODY_VIEWS:
        right = basis(az)[1]
        mm = max(mm, 2.0 * float(np.abs((V - centre) @ right).max()) / (w * usable))
    mm = math.ceil(mm * 1e4) / 1e4
    return [make_camera(cid, az, centre, mm, BODY_SIZE) for cid, az in BODY_VIEWS]


def head_cameras(V, neck_y: float) -> list[dict[str, Any]]:
    """The three head cameras framing the skin above `neck_y` (the neck's base): the box's middle, the larger of its height and
    its width in the view with the MARGIN on each side."""
    V = np.asarray(V, np.float64)
    H = V[V[:, 1] >= neck_y]
    if len(H) == 0:
        raise ValueError("The skin has nothing above the neck to frame the head cameras on.")
    lo, hi = H.min(0), H.max(0)
    centre = (lo + hi) / 2.0
    w, h = HEAD_SIZE
    usable = 1.0 - 2.0 * MARGIN
    mm = float(hi[1] - lo[1]) / (h * usable)
    for _, az in HEAD_VIEWS:
        right = basis(az)[1]
        mm = max(mm, 2.0 * float(np.abs((H - centre) @ right).max()) / (w * usable))
    mm = math.ceil(mm * 1e4) / 1e4
    return [make_camera(cid, az, centre, mm, HEAD_SIZE) for cid, az in HEAD_VIEWS]
