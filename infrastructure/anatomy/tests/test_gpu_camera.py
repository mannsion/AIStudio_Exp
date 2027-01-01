"""The engine's camera conversions (anatomy/gpu/camera.py): OpenGL cameras in the character frame to raster space and pixels."""

import math

import numpy as np
import pytest

from anatomy.gpu import camera as cam


def front_camera(width=200, height=400, fov_deg=20.0):
    return {"id": "front", "toWorld": cam.look_at([0.0, 1.0, 3.0], [0.0, 1.0, 0.0]), "fovX": math.radians(fov_deg),
            "width": width, "height": height}


def test_target_lands_at_the_image_centre_at_its_distance():
    c = front_camera()
    pixel, depth = cam.project(c, np.array([[0.0, 1.0, 0.0]]))
    assert pixel[0] == pytest.approx([100.0, 200.0])
    assert depth[0] == pytest.approx(3.0)


def test_the_subjects_left_is_the_images_right_and_up_is_up_in_the_front_view():
    c = front_camera()
    pixel, _ = cam.project(c, np.array([[0.1, 1.0, 0.0], [0.0, 1.2, 0.0]]))
    assert pixel[0, 0] > 100.0          # +X (the subject's left) to the image's right
    assert pixel[1, 1] < 200.0          # +Y up to the image's top (v runs down)


def test_focal_matches_the_field_of_view():
    c = front_camera(width=1000, fov_deg=20.0)
    f = cam.focal_px(c)
    assert f == pytest.approx(500.0 / math.tan(math.radians(10.0)))
    # a point at the edge of the horizontal field lands on the image's edge
    half = 3.0 * math.tan(math.radians(10.0))
    pixel, _ = cam.project(c, np.array([[half, 1.0, 0.0]]))
    assert pixel[0, 0] == pytest.approx(1000.0, abs=1e-6)


def test_torch_matches_numpy_and_is_differentiable():
    torch = pytest.importorskip("torch")
    c = front_camera()
    pts = np.array([[0.05, 1.1, 0.2], [-0.2, 0.7, -0.1]])
    expected, depth = cam.project(c, pts)
    t = torch.tensor(pts, requires_grad=True)
    got, got_depth = cam.project(c, t)
    assert np.allclose(got.detach().numpy(), expected)
    assert np.allclose(got_depth.detach().numpy(), depth)
    got.sum().backward()
    assert t.grad is not None and torch.isfinite(t.grad).all()


def test_directions_rotate_only():
    c = front_camera()
    n = cam.raster_directions(c, np.array([[0.0, 0.0, 1.0]]))   # the subject's front faces the camera
    assert n[0] == pytest.approx([0.0, 0.0, -1.0])              # toward the camera is -z in raster space


def test_a_camera_looking_straight_down_still_gets_a_frame():
    m = np.asarray(cam.look_at([0.0, 3.0, 0.0], [0.0, 0.0, 0.0])).reshape(4, 4)
    assert np.allclose(m[:3, :3] @ m[:3, :3].T, np.eye(3), atol=1e-9)
