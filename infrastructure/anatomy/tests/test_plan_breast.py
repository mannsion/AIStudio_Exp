"""The breast's mound (anatomy/plan/volumes/breast.py `Mound`) on a made-up chest wall: the apex stands the projection in
front of the wall, the footprint reaches as far as it says with the lower pole fuller than the upper, the volume in front of
the wall is the integral of the height field whatever the wall's curve, and nothing of it stands off the wall beyond the
footprint."""

import math

import pytest

torch = pytest.importorskip("torch")

from anatomy.plan import field as F  # noqa: E402
from anatomy.plan.volumes.breast import Mound  # noqa: E402

D = torch.float64
P, RB = 50.0, 60.0
REACH = torch.tensor([1.0, 0.9, 0.9, 1.1], dtype=D) * RB  # lateral, medial, upper, lower
UPPER, LOWER = torch.tensor([1.6, 1.3], dtype=D), torch.tensor([2.0, 0.5], dtype=D)


def wall(fn, span=120.0, n=49):
    u = torch.linspace(-span, span, n, dtype=D)
    X, Y = torch.meshgrid(u, u, indexing="ij")
    return torch.stack([u[0], u[0]]), float(u[1] - u[0]), fn(X, Y)


def mound(wall_fn):
    return Mound(torch.zeros(3, dtype=D), torch.eye(3, dtype=D), P, REACH, UPPER, LOWER, 0.0, 1.0, wall(wall_fn), 20.0)


def front_ml(node, wall_fn, h=2.0):
    lo, hi = node.bounds()
    pts, _ = F.grid_points(lo, hi, h, dtype=D)
    inside = F.evaluate(node, pts, h) < 0
    ahead = pts[:, 2] > wall_fn(pts[:, 0], pts[:, 1])
    return float((inside & ahead).sum()) * h ** 3 / 1000.0


def height_ml(m, h=1.0):
    u = torch.arange(-130.0, 130.0, h, dtype=D)
    X, Y = torch.meshgrid(u, u, indexing="ij")
    return float(torch.clamp(m.height(X.reshape(-1), Y.reshape(-1)), min=0.0).sum()) * h * h / 1000.0


def flat(x, y):
    return torch.zeros_like(x)


def curved(x, y):
    return -(x * x + y * y) / 400.0  # a chest curving back 9 mm at 60 mm from the apex


def test_the_apex_stands_the_projection_in_front_of_the_wall():
    for fn in (flat, curved):
        m = mound(fn)
        ray = torch.tensor([[0.0, 0.0, z] for z in (P - 0.6, P + 0.6)], dtype=D)
        got = F.evaluate(m, ray)
        assert float(got[0]) < 0 < float(got[1])


def test_the_footprint_reaches_and_the_lower_pole_is_the_fuller():
    m = mound(flat)
    up, down = REACH[2], REACH[3]
    assert float(m.height(torch.tensor([0.0], dtype=D), torch.tensor([float(up) + 1], dtype=D))) < 0
    assert float(m.height(torch.tensor([0.0], dtype=D), torch.tensor([-float(down) + 1], dtype=D))) > 0
    # halfway to the rim the lower pole stands out further than the upper (a round dome against a straight slope)
    hu = float(m.height(torch.tensor([0.0], dtype=D), torch.tensor([0.5 * float(up)], dtype=D)))
    hl = float(m.height(torch.tensor([0.0], dtype=D), torch.tensor([-0.5 * float(down)], dtype=D)))
    assert hl > hu > 0


def test_the_volume_in_front_of_the_wall_is_the_heights_integral_whatever_its_curve():
    want = height_ml(mound(flat))
    for fn in (flat, curved):
        assert front_ml(mound(fn), fn) == pytest.approx(want, rel=0.05)


def test_beyond_the_footprint_nothing_stands_off_the_wall():
    m = mound(curved)
    x = torch.tensor([float(REACH[0]) * 1.3, -float(REACH[1]) * 1.3, 0.0, 0.0], dtype=D)
    y = torch.tensor([0.0, 0.0, float(REACH[2]) * 1.3, -float(REACH[3]) * 1.3], dtype=D)
    z = curved(x, y) + 1.0  # a millimetre in front of the wall
    assert bool((F.evaluate(m, torch.stack([x, y, z], 1)) > 0).all())
    assert math.isfinite(float(F.evaluate(m, torch.tensor([[0.0, 0.0, -200.0]], dtype=D))))
