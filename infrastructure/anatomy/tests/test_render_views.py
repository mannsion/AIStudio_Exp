"""`render_views` and anatomy/gpu/render.py against analytic shapes: a sphere and a box seen from look_at cameras. The mask's area
matches the perspective projection within 1 %, the centre pixel's planar depth is the distance to the nearest surface,
control_depth falls as the depth grows, every pass has its encoding and background, the op writes and announces every
`<camera>.<pass>.png`, and the CUDA path agrees with the CPU ray caster (skipped without CUDA)."""

import math
import struct
import zlib

import numpy as np
import pytest

pytest.importorskip("open3d")

from anatomy.gpu import camera as cam  # noqa: E402
from anatomy.gpu import render  # noqa: E402
from anatomy.job import Job  # noqa: E402
from anatomy.mesh import save_glb  # noqa: E402
from anatomy.ops import render_views  # noqa: E402

SIZE = 256
FOV = math.radians(30.0)


def sphere(radius=0.5, centre=(0.0, 1.0, 0.0), rings=96, segments=192):
    theta = np.linspace(0.0, math.pi, rings + 1)
    phi = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
    t, p = np.meshgrid(theta, phi, indexing="ij")
    V = np.stack([np.sin(t) * np.cos(p), np.cos(t), np.sin(t) * np.sin(p)], -1).reshape(-1, 3) * radius + np.asarray(centre)
    faces = []
    for r in range(rings):
        for s in range(segments):
            a, b = r * segments + s, r * segments + (s + 1) % segments
            c, d = a + segments, b + segments
            faces += [(a, b, d), (a, d, c)]
    return V, np.asarray(faces, np.int64)


def box(size=0.6, centre=(0.0, 1.0, 0.0)):
    """A cube with each face its own four vertices (hard edges), wound outward."""
    sides = (((1, 0, 0), (0, 1, 0), (0, 0, 1)), ((-1, 0, 0), (0, -1, 0), (0, 0, 1)), ((0, 1, 0), (0, 0, 1), (1, 0, 0)),
             ((0, -1, 0), (0, 0, -1), (1, 0, 0)), ((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (-1, 0, 0), (0, 1, 0)))
    V, F = [], []
    for n, t1, t2 in sides:
        n, t1, t2 = (np.asarray(x, np.float64) for x in (n, t1, t2))
        base = len(V)
        V += [np.asarray(centre) + (n + a * t1 + b * t2) * size / 2 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        F += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
    return np.asarray(V), np.asarray(F, np.int64)


def camera(cid="front", distance=3.0, target=(0.0, 1.0, 0.0), width=SIZE, height=SIZE, fov=FOV):
    eye = np.asarray(target) + np.array([0.0, 0.0, distance])
    return {"id": cid, "toWorld": cam.look_at(eye, target), "fovX": fov, "width": width, "height": height}


def sphere_area(c, radius, distance):
    rho = cam.focal_px(c) * radius / math.sqrt(distance ** 2 - radius ** 2)
    return math.pi * rho ** 2


def centre(image):
    h, w = image.shape[:2]
    return image[h // 2, w // 2]


def png_header(data):
    width, height, bits, color = struct.unpack(">IIBB", data[16:26])
    return width, height, bits, color


def png_grey8(data):
    width, height, bits, color = png_header(data)
    assert bits == 8 and color == 0
    raw = np.frombuffer(zlib.decompress(data[41:-16]), np.uint8).reshape(height, width + 1)
    return raw[:, 1:]


def test_sphere_mask_area_matches_its_projection():
    V, F = sphere()
    c = camera()
    frame = render.Renderer(V, F, backend="cpu").draw(c)
    area = int((render.mask(frame) == 255).sum())
    assert area == pytest.approx(sphere_area(c, 0.5, 3.0), rel=0.01)


def test_box_mask_area_and_centre_depth():
    V, F = box(0.6)
    c = camera(distance=3.0)
    frame = render.Renderer(V, F, backend="cpu").draw(c)
    side = 2.0 * cam.focal_px(c) * 0.3 / (3.0 - 0.3)
    assert int(frame.hit.sum()) == pytest.approx(side * side, rel=0.01)
    # the front face is 2.7 m away along the view axis everywhere on it (planar depth)
    assert int(centre(render.depth_mm(frame))) == 2700
    assert np.allclose(frame.depth[frame.hit], 2.7, atol=1e-4)
    # the front face's normal points at the camera, +z in OpenGL camera space
    assert centre(frame.normal) == pytest.approx([0.0, 0.0, 1.0], abs=1e-6)


def test_sphere_centre_depth_and_control_depth_falls_with_distance():
    V, F = sphere(radius=0.5)
    c = camera(distance=3.0)
    frame = render.Renderer(V, F, backend="cpu").draw(c)
    assert int(centre(render.depth_mm(frame))) == pytest.approx(2500, abs=1)
    control = render.control_depth(frame)
    covered = frame.hit
    order = np.argsort(frame.depth[covered], kind="stable")
    values = control[covered][order].astype(np.int64)
    assert np.all(np.diff(values) <= 0)
    assert values[0] > values[-1]
    assert control[~covered].max() == 0 and control[covered].min() >= 1
    # the centre is the nearest point: near white
    assert int(centre(control)) >= 240


def test_pass_encodings_and_backgrounds():
    V, F = sphere()
    frame = render.Renderer(V, F, backend="cpu").draw(camera())
    clay, normal, lines = render.clay(frame), render.normal_rgb(frame), render.lines(frame)
    assert clay.shape == (SIZE, SIZE, 3) and clay.dtype == np.uint8
    assert tuple(clay[0, 0]) == (128, 128, 128)
    assert clay[frame.hit].mean() > 128           # a light grey body on mid grey
    assert tuple(normal[0, 0]) == (128, 128, 255)
    depth = render.depth_mm(frame)
    assert depth.dtype == np.uint16 and depth[0, 0] == 65535
    # black lines on white: the outline is dark, the open background and the smooth middle stay white
    assert lines[0, 0] == 255 and centre(lines) == 255
    row = lines[SIZE // 2]
    assert row.min() < 100
    # the hard box edges are creases inside the silhouette when seen from a corner
    Vb, Fb = box()
    eye = np.array([1.6, 2.4, 1.6])
    corner = {"id": "corner", "toWorld": cam.look_at(eye, [0.0, 1.0, 0.0]), "fovX": FOV, "width": SIZE, "height": SIZE}
    boxed = render.Renderer(Vb, Fb, backend="cpu").draw(corner)
    inner = boxed.hit.copy()
    for axis in (0, 1):
        for shift in (-3, 3):
            inner &= np.roll(boxed.hit, shift, axis=axis)
    assert (render.lines(boxed)[inner] < 128).any()


def test_op_writes_and_announces_every_pass(tmp_path):
    V, F = sphere(rings=32, segments=64)
    folder = tmp_path / "job"
    folder.mkdir()
    save_glb(folder / "mesh.glb", V, F)
    cameras = [camera("front", width=96, height=128), camera("near", distance=2.0, width=96, height=128)]
    states = []
    job = Job("j", "render_views", {"mesh": "mesh.glb", "cameras": cameras, "passes": list(render.PASSES)}, ["mesh.glb"], folder,
              publish=states.append)
    result = render_views.run(job)
    assert [s["camera"] for s in result["shots"]] == ["front", "near"]
    names = [f"{c}.{p}.png" for c in ("front", "near") for p in render.PASSES]
    assert sorted(job.outputs) == sorted(names)
    for shot in result["shots"]:
        assert shot["files"] == {p: f"{shot['camera']}.{p}.png" for p in render.PASSES}
    pictures = states[-1]["pictures"]
    assert sorted(p["name"] for p in pictures) == sorted(names)
    assert all(p["kind"] == "guide" and p["name"].startswith(p["camera"] + ".") for p in pictures)
    assert png_header((folder / "front.depth.png").read_bytes()) == (96, 128, 16, 0)
    assert png_header((folder / "front.clay.png").read_bytes()) == (96, 128, 8, 2)
    near = (png_grey8((folder / "near.mask.png").read_bytes()) == 255).sum()
    far = (png_grey8((folder / "front.mask.png").read_bytes()) == 255).sum()
    assert near > far
    assert result["seconds"] >= 0


def test_op_refuses_bad_params(tmp_path):
    folder = tmp_path / "job"
    folder.mkdir()
    bad = [
        {"mesh": "mesh.glb", "cameras": [camera()], "passes": ["beauty"]},
        {"mesh": "mesh.glb", "cameras": [camera(), camera()], "passes": ["mask"]},
        {"mesh": "mesh.glb", "cameras": [camera(fov=0.0)], "passes": ["mask"]},
        {"mesh": "mesh.glb", "cameras": [], "passes": ["mask"]},
    ]
    for params in bad:
        with pytest.raises(ValueError):
            render_views.run(Job("j", "render_views", params, ["mesh.glb"], folder))


@pytest.mark.skipif(not render.gpu_available(), reason="needs CUDA and nvdiffrast")
def test_cuda_agrees_with_the_cpu_ray_caster():
    for V, F in (sphere(), box()):
        for c in (camera(), camera("tall", distance=2.2, width=200, height=320),
                  {"id": "corner", "toWorld": cam.look_at([1.6, 2.4, 1.6], [0.0, 1.0, 0.0]), "fovX": FOV, "width": SIZE,
                   "height": SIZE}):
            cpu = render.Renderer(V, F, backend="cpu").draw(c)
            gpu = render.Renderer(V, F, backend="cuda").draw(c)
            iou = (cpu.hit & gpu.hit).sum() / (cpu.hit | gpu.hit).sum()
            assert iou > 0.995
            both = cpu.hit & gpu.hit
            assert np.median(np.abs(cpu.depth[both] - gpu.depth[both])) < 1e-3
            dots = np.einsum("ij,ij->i", cpu.normal[both], gpu.normal[both])
            assert np.median(dots) > 0.999
