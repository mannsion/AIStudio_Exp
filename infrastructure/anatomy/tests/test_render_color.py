"""The `color` pass: the body painted from the pictures it was seen in, each pixel from the picture that sees it most squarely."""

from __future__ import annotations

import io
import math

import numpy as np
import pytest

pytest.importorskip("open3d")
PIL = pytest.importorskip("PIL")

from PIL import Image  # noqa: E402

from anatomy.gpu import camera as cam  # noqa: E402
from anatomy.gpu.render import Renderer, Source, painted  # noqa: E402
from anatomy.job import Job  # noqa: E402
from anatomy.mesh import save_glb  # noqa: E402
from anatomy.ops import render_views  # noqa: E402

FOV = math.radians(30.0)
SIZE = 96


def sphere(radius=0.5, rings=40, sides=60):
    """A closed UV sphere about the origin, wound outward."""
    vertices = [[0.0, radius, 0.0]]
    for r in range(1, rings):
        phi = math.pi * r / rings
        for s in range(sides):
            theta = 2 * math.pi * s / sides
            vertices.append([radius * math.sin(phi) * math.cos(theta), radius * math.cos(phi), radius * math.sin(phi) * math.sin(theta)])
    vertices.append([0.0, -radius, 0.0])
    faces = []
    for s in range(sides):
        faces.append([0, 1 + (s + 1) % sides, 1 + s])
    for r in range(rings - 2):
        for s in range(sides):
            a, b = 1 + r * sides + s, 1 + r * sides + (s + 1) % sides
            c, d = a + sides, b + sides
            faces += [[a, b, d], [a, d, c]]
    last = len(vertices) - 1
    base = 1 + (rings - 2) * sides
    for s in range(sides):
        faces.append([last, base + s, base + (s + 1) % sides])
    return np.asarray(vertices, np.float64), np.asarray(faces, np.int64)


def camera_at(azimuth_deg: float, cid: str = "c"):
    a = math.radians(azimuth_deg)
    eye = (3.0 * math.sin(a), 0.0, 3.0 * math.cos(a))
    return {"id": cid, "toWorld": cam.look_at(eye, (0.0, 0.0, 0.0)), "fovX": FOV, "width": SIZE, "height": SIZE}


def split_picture():
    """A picture from the front camera: red on the picture's left half, blue on its right."""
    image = np.zeros((SIZE, SIZE, 3), np.uint8)
    image[:, : SIZE // 2] = (220, 30, 30)
    image[:, SIZE // 2:] = (30, 30, 220)
    return image


def test_a_turned_camera_keeps_each_half_its_colour():
    vertices, faces = sphere()
    renderer = Renderer(vertices, faces, backend="cpu")
    front = camera_at(0.0, "front")
    source = Source(front, split_picture(), renderer.draw(front).depth)
    frame = renderer.draw(camera_at(20.0, "turned"))
    out = painted(frame, [source])
    hit = frame.hit
    red = (out[..., 0] > 150) & (out[..., 2] < 90) & hit
    blue = (out[..., 2] > 150) & (out[..., 0] < 90) & hit
    assert red.sum() > 0.2 * hit.sum() and blue.sum() > 0.2 * hit.sum()
    # the picture's left (red) is the body's right (-x), which lies left of the turned camera's centre too
    cols = np.nonzero(hit)[1]
    middle = cols.mean()
    assert np.nonzero(red)[1].mean() < middle < np.nonzero(blue)[1].mean()
    # off the body stays the clay's mid grey
    assert (out[~hit] == 128).all()


def test_no_picture_falls_back_to_clay_and_render_views_paints_from_uploads(tmp_path):
    vertices, faces = sphere()
    renderer = Renderer(vertices, faces, backend="cpu")
    frame = renderer.draw(camera_at(0.0))
    grey = painted(frame, [])
    assert (grey[..., 0] == grey[..., 1]).all() and (grey[..., 1] == grey[..., 2]).all()

    save_glb(tmp_path / "ball.glb", vertices, faces)
    buffer = io.BytesIO()
    Image.fromarray(split_picture()).save(buffer, format="PNG")
    (tmp_path / "front.png").write_bytes(buffer.getvalue())
    params = {"mesh": "ball.glb", "cameras": [camera_at(10.0, "view")], "passes": ["color", "mask"],
              "paint": {"images": [{"name": "front.png", "camera": camera_at(0.0, "front")}], "top": 2}}
    result = render_views.run(Job("j", "render_views", params, ["ball.glb", "front.png"], tmp_path))
    assert result["shots"][0]["files"]["color"] == "view.color.png"
    image = np.asarray(Image.open(tmp_path / "view.color.png").convert("RGB"))
    assert ((image[..., 0] > 150) & (image[..., 2] < 90)).sum() > 100
    with pytest.raises(ValueError, match="paint"):
        render_views.run(Job("j", "render_views", {**params, "paint": None}, ["ball.glb"], tmp_path))
    with pytest.raises(ValueError, match="was not uploaded"):
        render_views.run(Job("j", "render_views", {**params, "paint": {"images": [{"name": "nope.png", "camera": camera_at(0.0)}]}}, ["ball.glb"], tmp_path))
