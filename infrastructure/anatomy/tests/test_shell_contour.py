"""Shell contours: perimeters against closed forms, fits that meet breadth, depth and tape girth, hull girth, the radial
distance estimate and its gradients."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from anatomy.plan.shell import contour as ct  # noqa: E402


def ramanujan2(a, b):
    h = ((a - b) / (a + b)) ** 2
    return math.pi * (a + b) * (1 + 3 * h / (10 + math.sqrt(4 - 3 * h)))


def test_circle_perimeter():
    assert ct.perimeter(ct.Contour(50, 50, 50)) == pytest.approx(2 * math.pi * 50, rel=1e-5)


def test_ellipse_perimeter_matches_ramanujan():
    assert ct.perimeter(ct.Contour(100, 50, 50)) == pytest.approx(ramanujan2(100, 50), rel=1e-5)


def test_squarish_perimeter_matches_fine_polyline():
    c = ct.Contour(150, 100, 90, nf=6, nb=6, cx=10)
    assert ct.perimeter(c) == pytest.approx(ct._polyline_length(ct.points(c, 400000)), rel=1e-4)


def test_points_are_closed_counter_clockwise_from_plus_u():
    c = ct.Contour(80, 40, 60, cx=5)
    p = ct.points(c, 64)
    assert p.shape == (64, 2)
    assert p[0] == pytest.approx([85.0, 0.0])
    area = 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
    assert area > 0


TARGETS = [
    # breadth, depth, girth source exponent, front share, ratio
    (340, 230, 2.4, 0.5, 1.0), (300, 200, 3.0, 0.45, 1.0), (380, 250, 4.0, 0.55, 1.0),
    (110, 105, 2.2, 0.5, 1.0), (90, 85, 2.8, 0.5, 1.0), (60, 55, 2.0, 0.5, 1.0),
    (320, 240, 2.6, 0.4, 1.3), (250, 190, 3.2, 0.6, 0.8),
]


@pytest.mark.parametrize("breadth,depth,s,share,ratio", TARGETS)
def test_fit_meets_breadth_depth_and_girth(breadth, depth, s, share, ratio):
    src = ct.Contour(breadth / 2, depth * share, depth * (1 - share), nf=max(s, 1.5), nb=max(s * ratio, 1.5))
    girth = ct.perimeter(src)
    c, residual = ct.fit(breadth, depth, girth, share, ratio)
    assert residual == 0.0
    assert abs(ct.perimeter(c) - girth) < 0.1
    assert c.a * 2 == pytest.approx(breadth)
    assert c.df + c.db == pytest.approx(depth)
    assert c.df == pytest.approx(depth * share)


def test_fit_out_of_reach_reports_residual():
    c, r = ct.fit(300, 200, 5000.0)
    assert r > 0 and r == pytest.approx(5000.0 - ct.perimeter(c), abs=1e-3)
    assert c.nf == 6.0
    c, r = ct.fit(300, 200, 100.0)
    assert r > 0 and c.nf == pytest.approx(1.6)


def test_hull_perimeter_of_concave_star_is_its_hulls():
    k = 5
    pts = []
    for i in range(2 * k):
        rad = 100.0 if i % 2 == 0 else 40.0
        ang = math.pi * i / k
        pts.append((rad * math.cos(ang), rad * math.sin(ang)))
    tips = [pts[i] for i in range(0, 2 * k, 2)]
    expect = 5 * math.dist(tips[0], tips[1])
    assert ct.hull_perimeter(np.array(pts)) == pytest.approx(expect, rel=1e-9)


def test_hull_perimeter_square_with_interior_points():
    p = np.array([[0, 0], [10, 0], [10, 10], [0, 10], [5, 5], [5, 0], [2, 3]], dtype=float)
    assert ct.hull_perimeter(p) == pytest.approx(40.0)


def test_lerp_midpoint():
    m = ct.lerp(ct.Contour(10, 4, 6, 2, 3, 0), ct.Contour(20, 8, 10, 4, 5, 2), 0.5)
    assert (m.a, m.df, m.db, m.nf, m.nb, m.cx) == (15, 6, 8, 3, 4, 1)


def test_radial_sdf_signs_and_zero_on_contour():
    c = ct.Contour(100, 50, 50, cx=7)
    p = torch.as_tensor(ct.points(c, 64))
    assert ct.radial_sdf(c, p[:, 0], p[:, 1]).abs().max() < 1e-6
    assert ct.radial_sdf(c, torch.tensor([7.0, 7.0]), torch.tensor([0.0, 0.0]))[0] < 0
    assert ct.radial_sdf(c, torch.tensor([300.0]), torch.tensor([0.0]))[0] > 0


def test_radial_sdf_near_the_contour_is_close_to_true_distance():
    c = ct.Contour(100, 50, 50)
    line = ct.points(c, 20000)
    g = torch.Generator().manual_seed(3)
    for _ in range(200):
        theta = float(torch.rand(1, generator=g)) * 2 * math.pi
        r = float(ct.radius(c, torch.tensor([theta], dtype=torch.float64))[0])
        rho = r + (float(torch.rand(1, generator=g)) * 20 - 10) * 0.9
        u, v = rho * math.cos(theta), rho * math.sin(theta)
        true = np.linalg.norm(line - np.array([u, v]), axis=1).min()
        est = float(ct.radial_sdf(c, torch.tensor([u], dtype=torch.float64), torch.tensor([v], dtype=torch.float64))[0])
        assert abs(abs(est) - true) <= 0.03 * true + 0.05


def test_torch_radius_matches_numpy_points():
    c = ct.Contour(120, 70, 55, nf=3.0, nb=2.5, cx=12)
    theta = torch.linspace(0, 2 * math.pi, 97, dtype=torch.float64)[:-1]
    r = ct.radius(c, theta).numpy()
    p = np.stack([c.cx + r * np.cos(theta.numpy()), r * np.sin(theta.numpy())], axis=1)
    ref = ct.points(c, 96)
    assert np.abs(p - ref).max() < 1e-9


def test_radius_batch_gradcheck():
    theta = torch.tensor([0.3, 1.2, 2.5, 3.9, 5.1], dtype=torch.float64)
    mk = lambda x: torch.full_like(theta, x).requires_grad_(True)
    inputs = (mk(80.0), mk(40.0), mk(50.0), mk(2.5), mk(3.0))
    fn = lambda a, df, db, nf, nb: ct.radius_batch(a, df, db, nf, nb, torch.zeros_like(theta), theta)
    assert torch.autograd.gradcheck(fn, inputs, eps=1e-6, atol=1e-5)
