"""`orbit_cameras` against a figure filmed round in a known orbit: boxes for a body with the nose and the feet pointing to the
front, cast at known angles and painted on a plain backdrop. The fit finds every frame's angle, which way round the camera went
(either way), and refuses frames with nobody on them. `render_views`' named points: a lifted pixel's far side is the back of the
body, and each camera sees only the side facing it."""

import math

import numpy as np
import pytest

pytest.importorskip("open3d")
pytest.importorskip("skimage")

from anatomy.gpu import camera as cam  # noqa: E402
from anatomy.job import Job  # noqa: E402
from anatomy.mesh import save_glb  # noqa: E402
from anatomy.ops import orbit_cameras, render_views  # noqa: E402
from anatomy.ops.raycast import make_scene, png_bytes  # noqa: E402

FOV = math.radians(20.0)
SIZE = 160


def box(lo, hi):
    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return corners, np.asarray(faces, np.int64)


def figure():
    parts = [
        box((-0.2, 0.9, -0.12), (0.2, 1.5, 0.12)),      # torso
        box((-0.1, 1.55, -0.1), (0.1, 1.8, 0.1)),        # head
        box((-0.03, 1.62, 0.1), (0.03, 1.68, 0.16)),     # nose, to the front
        box((-0.18, 0.0, -0.07), (-0.04, 0.9, 0.07)),    # right leg
        box((0.04, 0.0, -0.07), (0.18, 0.9, 0.07)),      # left leg
        box((-0.18, 0.0, 0.07), (-0.04, 0.06, 0.28)),    # right foot, to the front
        box((0.04, 0.0, 0.07), (0.18, 0.06, 0.28)),      # left foot
        box((0.2, 0.95, -0.05), (0.55, 1.45, 0.05)),     # the left arm out (the figure is not mirror-symmetric)
    ]
    vertices, faces, offset = [], [], 0
    for v, f in parts:
        vertices.append(v)
        faces.append(f + offset)
        offset += len(v)
    return np.concatenate(vertices), np.concatenate(faces)


def hero(width=SIZE, height=SIZE):
    return {"id": "hero", "toWorld": cam.look_at((0.0, 0.9, 6.0), (0.0, 0.9, 0.0)), "fovX": FOV, "width": width, "height": height}


def film(folder, angles, size=SIZE):
    """Frames of the figure at `angles`: skin on a mid-grey backdrop."""
    vertices, faces = figure()
    scene = make_scene(vertices, faces)
    # the orbit turns about the body's vertical axis, which the fit takes as the middle of the shell's footprint
    pivot = np.array([0.5 * (vertices[:, 0].min() + vertices[:, 0].max()), 0.0, 0.5 * (vertices[:, 2].min() + vertices[:, 2].max())])
    names = []
    for index, angle in enumerate(angles):
        mask = orbit_cameras.silhouette(scene, orbit_cameras.turned(hero(), float(angle), pivot, size, size))
        rgb = np.full((size, size, 3), 128, np.uint8)
        rgb[mask] = (214, 168, 140)
        name = f"frame-{index:02d}.png"
        (folder / name).write_bytes(png_bytes(rgb))
        names.append(name)
    return names


def run(tmp_path, angles, **extra):
    folder = tmp_path / "job"
    folder.mkdir()
    vertices, faces = figure()
    save_glb(folder / "shell.glb", vertices, faces)
    names = film(folder, angles)
    params = {"mesh": "shell.glb", "camera": hero(1024, 1024), "frames": names, **extra}
    return orbit_cameras.run(Job("j", "orbit_cameras", params, ["shell.glb", *names], folder)), folder


def angular(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


@pytest.mark.parametrize("direction", [1, -1])
def test_every_frame_finds_its_angle_and_the_way_round(tmp_path, direction):
    count = 37
    truth = [(direction * 360.0 * i / (count - 1)) % 360.0 for i in range(count)]
    result, folder = run(tmp_path, truth)
    assert result["direction"] == direction
    assert result["margin"] > 0.0
    found = [frame["azimuthDeg"] for frame in result["frames"]]
    assert max(angular(a, b) for a, b in zip(found, truth)) <= 5.0
    assert result["meanIou"] > 0.9
    assert (folder / "orbit.sheet.png").is_file()


def test_an_uneven_orbit_is_followed_within_its_window(tmp_path):
    count = 25
    # slow at the start, quick in the middle: up to 20 degrees off an even orbit
    truth = [(360.0 * (i / (count - 1) - 0.055 * math.sin(2 * math.pi * i / (count - 1)))) % 360.0 for i in range(count)]
    result, _ = run(tmp_path, truth)
    found = [frame["azimuthDeg"] for frame in result["frames"]]
    assert max(angular(a, b) for a, b in zip(found, truth)) <= 5.0


def test_a_frame_with_nobody_is_refused(tmp_path):
    folder = tmp_path / "job"
    folder.mkdir()
    vertices, faces = figure()
    save_glb(folder / "shell.glb", vertices, faces)
    names = film(folder, [i * 40.0 for i in range(9)])
    (folder / names[3]).write_bytes(png_bytes(np.full((SIZE, SIZE, 3), 128, np.uint8)))
    with pytest.raises(ValueError, match="No person"):
        orbit_cameras.run(Job("j", "orbit_cameras", {"mesh": "shell.glb", "camera": hero(), "frames": names}, ["shell.glb", *names], folder))


def test_named_points_are_seen_only_from_the_side_they_face(tmp_path):
    folder = tmp_path / "job"
    folder.mkdir()
    vertices, faces = figure()
    save_glb(folder / "shell.glb", vertices, faces)
    front = {"id": "front", "toWorld": cam.look_at((0.0, 1.2, 4.0), (0.0, 1.2, 0.0)), "fovX": FOV, "width": 64, "height": 64}
    back = {"id": "back", "toWorld": cam.look_at((0.0, 1.2, -4.0), (0.0, 1.2, 0.0)), "fovX": FOV, "width": 64, "height": 64}
    params = {
        "mesh": "shell.glb", "cameras": [front, back], "passes": ["mask"],
        "points": {"chest": [0.0, 1.2, 0.2]},
        "lift": {"back": {"camera": "front", "u": 32.0, "v": 32.0, "side": "far"}, "front": {"camera": "front", "u": 32.0, "v": 32.0}},
    }
    result = render_views.run(Job("j", "render_views", params, ["shell.glb"], folder))
    points = result["points"]
    assert points["chest"]["at"] == pytest.approx([0.0, 1.2, 0.12], abs=1e-5)
    assert points["back"]["at"][2] == pytest.approx(-0.12, abs=1e-4)
    assert points["back"]["normal"][2] == pytest.approx(-1.0, abs=1e-6)
    assert points["front"]["normal"][2] == pytest.approx(1.0, abs=1e-6)
    seen = {shot["camera"]: shot["points"] for shot in result["shots"]}
    assert seen["front"]["chest"]["visible"] and seen["front"]["chest"]["facing"] > 0.99
    assert not seen["front"]["back"]["visible"] and seen["front"]["back"]["facing"] < -0.99
    assert seen["back"]["back"]["visible"] and not seen["back"]["chest"]["visible"]
    assert seen["front"]["chest"]["u"] == pytest.approx(32.0, abs=0.5)


def test_bad_point_params_are_refused(tmp_path):
    folder = tmp_path / "job"
    folder.mkdir()
    front = {"id": "front", "toWorld": cam.look_at((0.0, 1.2, 4.0), (0.0, 1.2, 0.0)), "fovX": FOV, "width": 64, "height": 64}
    for extra in ({"points": {"a": [0, 1]}}, {"lift": {"a": {"camera": "nowhere", "u": 1, "v": 1}}}, {"lift": {"a": {"camera": "front", "u": 1, "v": 1, "side": "middle"}}}):
        with pytest.raises(ValueError):
            render_views.run(Job("j", "render_views", {"mesh": "shell.glb", "cameras": [front], "passes": ["mask"], **extra}, ["shell.glb"], folder))


def test_the_matte_leaves_a_floor_and_its_shadow_out():
    """A frame with a darker floor across its lower part and a grey shadow at the feet: only the person is matted."""
    vertices, faces = figure()
    scene = make_scene(vertices, faces)
    mask = orbit_cameras.silhouette(scene, orbit_cameras.turned(hero(), 30.0, np.zeros(3), SIZE, SIZE))
    rgb = np.full((SIZE, SIZE, 3), 128, np.uint8)
    rgb[int(SIZE * 0.8):] = 104                                  # the floor, darker, wall to wall
    feet = np.flatnonzero(mask.any(axis=1)).max()
    rgb[feet - 2:feet + 3, SIZE // 4:3 * SIZE // 4] = 88         # a shadow under the feet: only darker
    rgb[mask] = (150, 105, 80)                                   # skin in the shade, still coloured
    matted = orbit_cameras.matte(rgb)
    assert (matted & ~mask).sum() <= 0.01 * mask.sum()
    assert (mask & ~matted).sum() <= 0.03 * mask.sum()


def plane(size=0.6, z=0.1, cells=60):
    """A finely divided square facing +z (a front surface made of small triangles, as a real shell is)."""
    xs = np.linspace(-size / 2, size / 2, cells + 1)
    ys = np.linspace(0.2, 0.2 + size, cells + 1)
    gx, gy = np.meshgrid(xs, ys)
    vertices = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, z)], axis=1)
    faces = []
    for r in range(cells):
        for c in range(cells):
            a = r * (cells + 1) + c
            faces += [(a, a + 1, a + cells + 2), (a, a + cells + 2, a + cells + 1)]
    return vertices, np.asarray(faces, np.int64)


def test_a_named_point_faces_the_way_its_region_does():
    """A point on the side of a nose-like ridge on a flat front: its own triangle faces sideways, its region faces forward."""
    front = plane()
    ridge = box((-0.01, 0.48, 0.1), (0.01, 0.52, 0.14))
    vertices = np.concatenate([front[0], ridge[0]])
    faces = np.concatenate([front[1], ridge[1] + len(front[0])])
    scene = make_scene(vertices, faces)
    side = render_views.resolve_points(scene, vertices, {"nose": [0.011, 0.5, 0.12]}, {}, {}, faces)["nose"]
    plain = render_views.resolve_points(scene, vertices, {"nose": [0.011, 0.5, 0.12]}, {}, {})["nose"]
    assert plain["normal"][0] == pytest.approx(1.0, abs=1e-6), "its own triangle faces sideways"
    assert side["normal"][2] > 0.9, "its region faces forward"
