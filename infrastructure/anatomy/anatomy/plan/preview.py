"""Clay previews of extracted layers: primary rays through Open3D's `RaycastingScene` (Embree, CPU), as `ops/raycast.py` casts.

`render(meshes, cameras)` draws every mesh (V mm, F, rgb 0–1) from each camera: `eye`, `target`, `up` (mm) and either
`fov_deg` (vertical, perspective) or `ortho_height` (mm, orthographic). Shading is two-sided Lambert from a headlight (along
the ray) and a soft key light from the camera's upper left, over an ambient term, times the mesh's colour; each image is
rendered at twice its size and box-filtered down (2× supersampling). `standard_cameras(lo, hi, size)` frames a box from the
front, left, back, right and three-quarter (front-left, 10° above) in the canonical frame (+Y up; the front camera on +Z
looking toward −Z, so the subject's left, +X, is on the image's right), orthographic, the subject filling about 85% of the
image height. `sheet(images, labels, columns)` tiles labelled views into one image.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

AMBIENT = 0.16
HEADLIGHT = 0.58
KEY = 0.36
KEY_DIR = (-0.5, 0.7, 0.5)  # toward the key light in camera space (right, up, toward the camera)
BACKGROUND = (34, 34, 38)
FILL = 0.85
RAYS_PER_CAST = 1 << 20


def _unit(v) -> np.ndarray:
    v = np.asarray(v, np.float64)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def _basis(cam: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    eye = np.asarray(cam["eye"], np.float64)
    f = _unit(np.asarray(cam["target"], np.float64) - eye)
    r = np.cross(f, np.asarray(cam.get("up", (0, 1, 0)), np.float64))
    if np.linalg.norm(r) < 1e-9:
        raise ValueError("A preview camera's up direction is parallel to its view direction.")
    r = _unit(r)
    return eye, f, r, np.cross(r, f)


def _rays(cam: dict[str, Any], w: int, h: int) -> np.ndarray:
    eye, f, r, u = _basis(cam)
    xs = (np.arange(w) + 0.5) / w * 2 - 1
    ys = 1 - (np.arange(h) + 0.5) / h * 2
    X, Y = np.meshgrid(xs, ys)
    X, Y = X.reshape(-1, 1), Y.reshape(-1, 1)
    aspect = w / h
    if cam.get("ortho_height") is not None:
        hh = float(cam["ortho_height"]) / 2
        origins = eye[None] + X * hh * aspect * r[None] + Y * hh * u[None]
        dirs = np.broadcast_to(f[None], origins.shape)
    else:
        t = math.tan(math.radians(float(cam.get("fov_deg", 40.0))) / 2)
        dirs = f[None] + X * t * aspect * r[None] + Y * t * u[None]
        dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
        origins = np.broadcast_to(eye[None], dirs.shape)
    return np.concatenate([origins, dirs], 1).astype(np.float32)


def render(meshes: Sequence[tuple[np.ndarray, np.ndarray, Sequence[float]]], cameras: Sequence[dict[str, Any]],
           size: tuple[int, int] = (512, 768), background: Sequence[int] = BACKGROUND) -> list:
    """One RGB `PIL.Image` per camera of the meshes [(V (n, 3) mm, F (m, 3), rgb 0–1)]."""
    import open3d as o3d
    from PIL import Image

    w, h = int(size[0]), int(size[1])
    if w < 1 or h < 1:
        raise ValueError("A preview needs a positive image size.")
    scene = o3d.t.geometry.RaycastingScene()
    colours: dict[int, np.ndarray] = {}
    for V, F_, rgb in meshes:
        if len(F_) == 0:
            continue
        gid = scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(V, np.float32)),
                                  o3d.core.Tensor(np.ascontiguousarray(F_, np.uint32)))
        colours[int(gid)] = np.asarray(rgb, np.float64)[:3]
    lut = np.zeros((max(colours, default=-1) + 2, 3))
    for gid, rgb in colours.items():
        lut[gid] = rgb
    bg = np.asarray(background, np.float64)[:3] / 255.0
    W, H = 2 * w, 2 * h
    out = []
    for cam in cameras:
        _, f, r, u = _basis(cam)
        key = _unit(KEY_DIR[0] * r + KEY_DIR[1] * u - KEY_DIR[2] * f)
        rays = _rays(cam, W, H)
        image = np.empty((len(rays), 3))
        for s in range(0, len(rays), RAYS_PER_CAST):
            chunk = rays[s:s + RAYS_PER_CAST]
            if not colours:
                image[s:s + len(chunk)] = bg
                continue
            hit = scene.cast_rays(o3d.core.Tensor(chunk))
            t = hit["t_hit"].numpy()
            gid = hit["geometry_ids"].numpy().astype(np.int64)
            n = hit["primitive_normals"].numpy().astype(np.float64)
            d = chunk[:, 3:].astype(np.float64)
            ok = np.isfinite(t) & (gid != o3d.t.geometry.RaycastingScene.INVALID_ID)
            n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            facing = np.where((np.einsum("ij,ij->i", n, d) > 0)[:, None], -n, n)
            light = AMBIENT + HEADLIGHT * np.clip(-np.einsum("ij,ij->i", facing, d), 0, None) \
                + KEY * np.clip(facing @ key, 0, None)
            rgb = lut[np.where(ok, gid, len(lut) - 1)] * light[:, None]
            image[s:s + len(chunk)] = np.where(ok[:, None], np.clip(rgb, 0, 1), bg[None])
        small = image.reshape(h, 2, w, 2, 3).mean((1, 3))
        out.append(Image.fromarray(np.clip(np.round(small * 255), 0, 255).astype(np.uint8), "RGB"))
    return out


def sheet(images: Sequence, labels: Sequence[str] | None = None, columns: int = 4, background: Sequence[int] = BACKGROUND):
    """The images tiled `columns` wide (rows as needed), each labelled in its upper left corner."""
    from PIL import Image, ImageDraw, ImageFont

    if not images:
        raise ValueError("A sheet needs at least one image.")
    columns = max(1, min(int(columns), len(images)))
    rows = math.ceil(len(images) / columns)
    tw = max(im.width for im in images)
    th = max(im.height for im in images)
    out = Image.new("RGB", (tw * columns, th * rows), tuple(int(c) for c in background[:3]))
    draw = ImageDraw.Draw(out)
    try:
        font = ImageFont.load_default(size=max(12, th // 40))
    except TypeError:
        font = ImageFont.load_default()
    for i, im in enumerate(images):
        x, y = (i % columns) * tw, (i // columns) * th
        out.paste(im.convert("RGB"), (x, y))
        if labels and i < len(labels) and labels[i]:
            draw.text((x + max(6, tw // 60), y + max(4, th // 80)), str(labels[i]), fill=(225, 225, 225), font=font)
    return out


VIEWS = (
    ("front", (0.0, 0.0, 1.0)),
    ("left", (1.0, 0.0, 0.0)),  # the subject's left (+X)
    ("back", (0.0, 0.0, -1.0)),
    ("right", (-1.0, 0.0, 0.0)),
    ("three_quarter", (math.sin(math.radians(45)) * math.cos(math.radians(10)), math.sin(math.radians(10)),
                       math.cos(math.radians(45)) * math.cos(math.radians(10)))),
)


def standard_cameras(lo, hi, size: tuple[int, int]) -> list[dict[str, Any]]:
    """Orthographic cameras framing the box [lo, hi] (mm) for an image of `size` (w, h): front, left, back, right and
    three_quarter, each a camera dict with its `label`."""
    lo = np.asarray(getattr(lo, "tolist", lambda: lo)(), np.float64).reshape(3)
    hi = np.asarray(getattr(hi, "tolist", lambda: hi)(), np.float64).reshape(3)
    centre, half = (lo + hi) / 2, np.maximum((hi - lo) / 2, 1e-3)
    aspect = float(size[0]) / float(size[1])
    distance = 2.0 * float(np.linalg.norm(half)) + 100.0
    cams = []
    for label, d in VIEWS:
        d = _unit(d)
        r = _unit(np.cross(-d, (0.0, 1.0, 0.0)))
        u = np.cross(r, -d)
        hr = float(np.abs(r) @ half)
        hu = float(np.abs(u) @ half)
        height = max(2 * hu, 2 * hr / aspect) / FILL
        cams.append({"label": label, "eye": (centre + d * distance).tolist(), "target": centre.tolist(),
                     "up": [0.0, 1.0, 0.0], "ortho_height": height})
    return cams
