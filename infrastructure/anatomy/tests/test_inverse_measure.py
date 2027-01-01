"""Differentiable section measures (anatomy/plan/inverse/measure.py) on analytic fields, and the Levenberg-Marquardt / L-BFGS
solvers (anatomy/math/lm.py)."""

import math

import pytest

torch = pytest.importorskip("torch")

from anatomy.math.lm import lbfgs, levenberg_marquardt  # noqa: E402
from anatomy.plan import field as F  # noqa: E402
from anatomy.plan.inverse import measure as M  # noqa: E402

D = torch.float64
Z = torch.tensor([0.0, 0.0, 1.0], dtype=D)
X = torch.tensor([1.0, 0.0, 0.0], dtype=D)
O = torch.zeros(3, dtype=D)


class Ellipse(F.Node):
    """An elliptic cylinder along z with semi-axes a, b (tensors): a scaled implicit field with the right zero set."""

    def __init__(self, a, b):
        self.a, self.b = a, b

    def sdf(self, p, band=F.FAR):
        return 50.0 * (torch.sqrt((p[:, 0] / self.a) ** 2 + (p[:, 1] / self.b) ** 2 + 1e-18) - 1.0)

    def bounds(self):
        return -torch.tensor([300.0] * 3), torch.tensor([300.0] * 3)


class Star(F.Node):
    def sdf(self, p, band=F.FAR):
        th = torch.atan2(p[:, 1], p[:, 0])
        return torch.sqrt(p[:, 0] ** 2 + p[:, 1] ** 2 + 1e-18) - 80.0 * (1.0 + 0.4 * torch.cos(5.0 * th))

    def bounds(self):
        return -torch.tensor([300.0] * 3), torch.tensor([300.0] * 3)


def section(node):
    d = M.section_directions(Z, X)
    return M.polar_section(node, O, Z, X), d


def test_sphere_girth_is_two_pi_r():
    r = torch.tensor(100.0, dtype=D)
    radii, d = section(F.Sphere(O, r))
    assert float(M.girth(radii, d)) == pytest.approx(2 * math.pi * 100.0, rel=0.005)
    assert float(radii.max() - radii.min()) < 1e-3


def test_ellipse_girth_matches_ramanujan():
    a, b = 140.0, 90.0
    radii, d = section(Ellipse(torch.tensor(a, dtype=D), torch.tensor(b, dtype=D)))
    ram = math.pi * (3 * (a + b) - math.sqrt((3 * a + b) * (a + 3 * b)))
    assert float(M.girth(radii, d)) == pytest.approx(ram, rel=0.005)
    assert float(M.extent(radii, d, X)) == pytest.approx(2 * a, rel=1e-3)
    assert float(M.extent(radii, d, torch.tensor([0.0, 1.0, 0.0], dtype=D))) == pytest.approx(2 * b, rel=1e-3)
    assert float(M.section_area(radii, d, Z)) == pytest.approx(math.pi * a * b, rel=0.005)


def test_girth_gradient_matches_finite_difference_and_two_pi():
    r = torch.tensor(100.0, dtype=D, requires_grad=True)
    radii, d = section(F.Sphere(O, r))
    g = M.girth(radii, d)
    g.backward()
    assert float(r.grad) == pytest.approx(2 * math.pi, rel=0.01)

    def at(v):
        rr, dd = section(F.Sphere(O, torch.tensor(v, dtype=D)))
        return float(M.girth(rr, dd))

    fd = (at(100.01) - at(99.99)) / 0.02
    assert float(r.grad) == pytest.approx(fd, rel=0.01)


def test_ellipse_gradients_reach_both_axes():
    a = torch.tensor(140.0, dtype=D, requires_grad=True)
    b = torch.tensor(90.0, dtype=D, requires_grad=True)
    radii, d = section(Ellipse(a, b))
    M.girth(radii, d).backward()
    assert float(a.grad) > 0.5 and float(b.grad) > 0.5


def test_centre_gradient_flows():
    c = torch.zeros(3, dtype=D, requires_grad=True)
    radii = M.polar_section(F.Sphere(O, torch.tensor(100.0, dtype=D)), c, Z, X, rays=36)
    radii[0].backward()  # the +x ray gets shorter as the centre moves toward +x
    assert float(c.grad[0]) == pytest.approx(-1.0, abs=1e-3)


def test_star_girth_is_the_hull_perimeter():
    radii, d = section(Star())
    spatial = M.girth(radii, d)
    scipy_spatial = pytest.importorskip("scipy.spatial")
    pts = (radii[:, None] * d)[:, :2].numpy()
    hull = scipy_spatial.ConvexHull(pts)
    assert float(spatial) == pytest.approx(hull.area, rel=1e-9)
    boundary = float(torch.linalg.norm(torch.roll(radii[:, None] * d, -1, 0) - radii[:, None] * d, dim=-1).sum())
    assert float(spatial) < boundary - 1.0  # the notches are bridged


def test_lm_fits_exponential():
    t = torch.linspace(0, 2, 30, dtype=D)
    true = torch.tensor([2.0, -1.3, 0.5], dtype=D)
    y = true[0] * torch.exp(true[1] * t) + true[2]
    x, rep = levenberg_marquardt(lambda p: p[0] * torch.exp(p[1] * t) + p[2] - y, torch.tensor([1.0, -0.5, 0.0], dtype=D), max_iter=100)
    assert torch.allclose(x, true, atol=1e-8)
    assert rep["converged"] and rep["cost"][-1] < rep["cost"][0]


def test_lm_solves_rosenbrock():
    res = lambda p: torch.stack([10.0 * (p[1] - p[0] ** 2), 1.0 - p[0]])
    x, rep = levenberg_marquardt(res, torch.tensor([-1.2, 1.0], dtype=D), max_iter=200)
    assert torch.allclose(x, torch.ones(2, dtype=D), atol=1e-8)


def test_lm_respects_bounds():
    res = lambda p: torch.stack([10.0 * (p[1] - p[0] ** 2), 1.0 - p[0]])
    x, _ = levenberg_marquardt(res, torch.tensor([-1.2, 0.2], dtype=D), lower=[-2.0, -2.0], upper=[0.5, 2.0], max_iter=200)
    assert float(x[0]) <= 0.5 + 1e-12 and float(x[0]) == pytest.approx(0.5, abs=1e-6)
    assert float(x[1]) == pytest.approx(0.25, abs=1e-6)


def test_lbfgs_minimises_quadratic():
    target = torch.tensor([1.0, -2.0, 3.0], dtype=D)
    x, rep = lbfgs(lambda p: ((p - target) ** 2).sum(), torch.zeros(3, dtype=D), max_iter=100)
    assert torch.allclose(x, target, atol=1e-6)
