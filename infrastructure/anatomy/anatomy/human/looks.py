"""Plain looks at a mesh on the GPU: the three lights every surface is judged under, read as numbers and pictures."""
from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw

from anatomy.gpu.render import Frame, Renderer

# Light directions in camera space (x right, y up, z toward the camera). `grazing` is 12 degrees off the surface facing the camera.
RIGS: dict[str, Sequence[tuple[tuple[float, float, float], float]]] = {
    "flat": (((0.0, 0.0, 1.0), 0.85),),
    "portrait": (((-0.65, 0.45, 0.62), 0.8), ((0.75, 0.1, 0.65), 0.18)),
    "grazing": (((-math.cos(math.radians(12)), 0.05, math.sin(math.radians(12))), 1.1),),
}


def look_at(eye: Sequence[float], target: Sequence[float], width: int, height: int, fov_deg: float, up=(0.0, 1.0, 0.0)) -> dict:
    eye_, tgt, up_ = np.asarray(eye, float), np.asarray(target, float), np.asarray(up, float)
    z = eye_ - tgt
    z /= np.linalg.norm(z)
    x = np.cross(up_, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, y, z, eye_
    return {"id": "look", "toWorld": m.reshape(-1).tolist(), "fovX": math.radians(fov_deg), "width": width, "height": height}


def shaded(frame: Frame, rig: str, base: float = 0.72, ambient: float = 0.10) -> np.ndarray:
    n = frame.normal
    value = np.full(n.shape[:2], ambient)
    for direction, power in RIGS[rig]:
        d = np.asarray(direction) / np.linalg.norm(direction)
        value += power * np.clip(np.einsum("hwc,c->hw", n, d), 0.0, None)
    image = np.where(frame.hit, base * value, 0.16)
    return (np.clip(image, 0.0, 1.0) ** (1.0 / 2.2) * 255.0).astype(np.uint8)


def sheet(vertices_mm: np.ndarray, faces: np.ndarray, *, center: Sequence[float], span_mm: float, rigs: Sequence[str] = ("portrait", "grazing"),
          azimuths: Sequence[float] = (0.0, 90.0, 180.0), size: int = 620, label: str = "") -> Image.Image:
    """One labelled sheet: a row per light, a column per camera azimuth (0: front, 90: the subject's left). A long lens at 3 m."""
    renderer = Renderer(vertices_mm * 0.001, faces)
    c = np.asarray(center, float) * 0.001
    distance = 3.0
    fov = 2.0 * math.degrees(math.atan(0.5 * span_mm * 0.001 / distance))
    rows: list[Image.Image] = []
    for rig in rigs:
        tiles = []
        for az in azimuths:
            a = math.radians(az)
            eye = c + distance * np.array([math.sin(a), 0.0, math.cos(a)])
            frame = renderer.draw(look_at(eye, c, size, size, fov))
            tile = Image.fromarray(shaded(frame, rig))
            ImageDraw.Draw(tile).text((6, 4), f"{label} {rig} {az:.0f}", fill=255)
            tiles.append(tile)
        row = Image.new("L", (size * len(tiles), size))
        for k, tile in enumerate(tiles):
            row.paste(tile, (k * size, 0))
        rows.append(row)
    out = Image.new("L", (rows[0].width, size * len(rows)))
    for k, row in enumerate(rows):
        out.paste(row, (0, k * size))
    return out
