"""The TotalSegmentator derivation's measurements (tools/totalseg/measure.py) on voxelized shapes of known size: a
cylinder (length, breadths, axis), a ball (head sphere fit) and a socket around it, a box vertebra with a canal and
posterior arch, a rib-like arc (arc length and chord), two stacked bodies (disc height) and the boundary check."""

import math

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("skimage")

from tools.totalseg import measure as M  # noqa: E402


def grid(shape, sp):
    i, j, k = np.indices(shape).astype(float)
    return i * sp[0], j * sp[1], k * sp[2]


def test_cylinder_length_breadths_and_axis():
    sp = (1.0, 1.0, 1.5)
    x, y, z = grid((40, 40, 140), sp)
    m = ((x - 20) ** 2 + (y - 20) ** 2 <= 8 ** 2) & (z >= 15) & (z < 15 + 150)
    out = M.long_bone(m, sp)
    assert abs(out["axis"][2]) == pytest.approx(1.0, abs=1e-6)
    assert out["max_length"] == pytest.approx(150.0, abs=1.6)
    for f in (20, 50, 80):
        assert out[f"ap_{f}"] == pytest.approx(17.0, abs=1.01)
        assert out[f"ml_{f}"] == pytest.approx(17.0, abs=1.01)
    assert out["distal_breadth"] == pytest.approx(17.0, abs=1.01)


def test_tilted_cylinder_length():
    sp = (1.0, 1.0, 1.0)
    x, y, z = grid((90, 40, 110), sp)
    d = np.array([math.sin(0.4), 0.0, math.cos(0.4)])
    c = np.array([45.0, 20.0, 55.0])
    r = np.stack([x - c[0], y - c[1], z - c[2]], axis=-1)
    t = r @ d
    radial = np.linalg.norm(r - t[..., None] * d, axis=-1)
    m = (np.abs(t) <= 45) & (radial <= 6)
    out = M.long_bone(m, sp)
    assert out["max_length"] == pytest.approx(90.0, abs=2.5)
    assert out["axis"] @ d == pytest.approx(1.0, abs=1e-3)


def test_ball_head_and_socket_spheres():
    sp = (1.5, 1.5, 1.5)
    x, y, z = grid((60, 60, 60), sp)
    rr = np.sqrt((x - 45) ** 2 + (y - 45) ** 2 + (z - 45) ** 2)
    ball = rr <= 23.0
    shaft = ((x - 45) ** 2 + (y - 45) ** 2 <= 10 ** 2) & (z < 45)
    head = M.articular_head(ball | shaft, sp, depth=40.0)
    assert head["diameter"] == pytest.approx(46.0, abs=1.0)
    assert M.chord(head["center"], (45, 45, 45)) < 0.75
    cup = (rr >= 25.5) & (rr <= 32.0) & (z > 45)
    sock = M.socket(cup, sp, head["center"], head["diameter"] / 2)
    assert sock["diameter"] == pytest.approx(51.0, abs=1.0)


def box_vertebra(sp=(1.0, 1.0, 1.0)):
    """Body 44 wide (ML) × 32 deep (AP) × 26 high; a 16 mm canal behind it, then a 6 mm arch joined by 4 mm pedicles."""
    x, y, z = grid((80, 100, 50), sp)
    body = (x >= 18) & (x < 62) & (y >= 60) & (y < 92) & (z >= 12) & (z < 38)
    arch = (np.abs(x - 40) < 14) & (y >= 38) & (y < 44) & (z >= 16) & (z < 34)
    pedicles = (np.abs(np.abs(x - 40) - 12) < 2) & (y >= 44) & (y < 60) & (z >= 18) & (z < 32)
    return body | arch | pedicles


def test_box_vertebra_body_sizes():
    out = M.vertebral_body(box_vertebra(), (1.0, 1.0, 1.0))
    assert out["anterior_height"] == pytest.approx(26.0, abs=0.01)
    assert out["posterior_height"] == pytest.approx(26.0, abs=0.01)
    assert out["body_depth"] == pytest.approx(32.0, abs=0.01)
    for end in ("upper", "lower"):
        assert out[f"{end}_endplate_width"] == pytest.approx(44.0, abs=0.01)
        assert out[f"{end}_endplate_depth"] == pytest.approx(32.0, abs=0.01)
    assert out["total_depth"] == pytest.approx(54.0, abs=0.01)
    assert out["body_centroid"][1] == pytest.approx(75.5, abs=0.01)


def test_disc_height_between_bodies():
    sp = (1.0, 1.0, 1.0)
    x, y, z = grid((50, 50, 80), sp)
    plate = (np.abs(x - 25) < 15) & (np.abs(y - 25) < 12)
    lower = M.points(plate & (z >= 5) & (z < 30), sp)
    upper = M.points(plate & (z >= 39) & (z < 65), sp)
    assert M.disc_height(upper, lower, sp) == pytest.approx(9.0, abs=0.01)


def test_arc_length_and_chord_of_a_rib():
    sp = (1.0, 1.0, 1.0)
    x, y, z = grid((150, 150, 20), sp)
    rho = np.hypot(x - 75, y - 75)
    phi = np.arctan2(y - 75, x - 75)
    m = (np.hypot(rho - 60, z - 10) <= 4) & (np.abs(phi) <= math.pi / 3)
    out = M.curve_arc(m, sp)
    assert out["arc_length"] == pytest.approx(60 * 2 * math.pi / 3, rel=0.04)
    assert out["chord"] == pytest.approx(2 * 60 * math.sin(math.pi / 3), rel=0.04)
    assert out["component_fraction"] == 1.0


def test_boundary_and_principal_extents():
    m = np.zeros((30, 30, 30), bool)
    m[5:25, 10:20, 12:16] = True
    assert not M.touches_boundary(m)
    assert M.touches_boundary(m, margin=5) and not M.touches_boundary(m, margin=4)
    pe = M.principal_extents(m, (2.0, 1.0, 1.0))
    assert (pe["length"], pe["breadth"], pe["thickness"]) == pytest.approx((40.0, 10.0, 4.0))
    m[0, 15, 14] = True
    assert M.touches_boundary(m)


def test_affine_footprint_and_hip_breadth():
    aff = np.diag([-1.5, 1.5, 2.0, 1.0])
    aff[:3, 3] = (10, -5, 3)
    assert M.footprint((0, 0, 1), aff) == pytest.approx(2.0)
    assert M.spacing(aff) == pytest.approx([1.5, 1.5, 2.0])
    m = np.zeros((20, 40, 80), bool)
    m[5:15, 5:35, 5:75] = True
    hb = M.hip_bone(m, (1.0, 1.0, 1.0))
    assert hb["height"] == pytest.approx(70.0)
    assert hb["iliac_breadth"] == pytest.approx(math.sqrt(9 ** 2 + 29 ** 2 + 34.5 ** 2), abs=1.0)
