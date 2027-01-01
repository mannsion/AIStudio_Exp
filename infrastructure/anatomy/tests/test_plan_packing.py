"""Muscle packing (anatomy/plan/packing.py) on synthetic parts: capsule seeds in a cylinder domain around a bone cylinder -
the packed union fills the compartment, no muscle enters the bone, neighbours meet on their bisector plane, a seed outside the
domain adds nothing, `max_grow` limits growth, and the same inputs give the same arrays."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")

from anatomy.plan import field as F  # noqa: E402
from anatomy.plan.packing import pack_muscles  # noqa: E402

H = 1.0
DOMAIN = F.Cylinder([0, 0, 0], [0, 0, 60], 30.0)
BONE = F.Cylinder([0, 0, -10], [0, 0, 70], 8.0)


def muscle(a, b, r):
    return SimpleNamespace(node=F.Capsule(a, b, r))


def two():
    return {"left": muscle([-12, 0, 10], [-12, 0, 50], 4.0), "right": muscle([12, 0, 10], [12, 0, 50], 4.0)}


def test_the_packed_union_fills_the_compartment():
    p = pack_muscles(two(), DOMAIN, [BONE], voxel=H, max_grow=100.0)
    compartment = math.pi * (30.0 ** 2 - 8.0 ** 2) * 60.0
    total = sum(p.volumes_mm3.values())
    assert total == pytest.approx(compartment, rel=0.03)
    assert all(p.volumes_mm3[k] > p.seeds_mm3[k] for k in p.order)


def test_no_packed_muscle_enters_the_bone():
    p = pack_muscles(two(), DOMAIN, [BONE], voxel=H, max_grow=100.0)
    labels, lo, h = p.grid
    ax = [lo[i] + np.arange(labels.shape[i]) * h for i in range(3)]
    X, Y, Z = np.meshgrid(*ax, indexing="ij")
    in_bone = (np.hypot(X, Y) < 7.0) & (Z > 0) & (Z < 60)
    assert (labels[in_bone] == -1).all()
    pts = torch.tensor([[0.0, 0, 30], [3.0, 0, 20], [0, 4.0, 40]])
    for node in p.nodes.values():
        assert float(node.sdf(pts).min()) > 0.0


def test_neighbours_meet_on_their_bisector_plane():
    p = pack_muscles(two(), DOMAIN, [BONE], voxel=H, max_grow=100.0)
    labels, lo, h = p.grid
    x = lo[0] + np.arange(labels.shape[0]) * h
    left, right = p.order.index("left"), p.order.index("right")
    for i, xi in enumerate(x):
        if abs(xi) <= h:
            continue
        got = labels[i][labels[i] >= 0]
        assert (got == (left if xi < 0 else right)).all()


def test_a_seed_outside_the_domain_contributes_nothing():
    m = two()
    m["far"] = muscle([200, 0, 10], [200, 0, 50], 4.0)
    p = pack_muscles(m, DOMAIN, [BONE], voxel=H, max_grow=100.0)
    assert "far" not in p.nodes
    assert p.volumes_mm3["far"] == 0.0


def test_max_grow_limits_growth():
    m = {"one": muscle([-15, 0, 30], [-15, 0, 30.5], 3.0)}
    p = pack_muscles(m, DOMAIN, [BONE], voxel=H, max_grow=5.0)
    labels, lo, h = p.grid
    idx = np.argwhere(labels == 0)
    pts = lo + idx * h
    d = np.linalg.norm(pts - np.array([-15, 0, 30.25]), axis=1)
    assert d.max() <= 3.0 + 5.0 + 1.5
    assert p.volumes_mm3["one"] < 0.1 * math.pi * 22.0 ** 2 * 60.0


def test_packing_is_deterministic():
    a = pack_muscles(two(), DOMAIN, [BONE], voxel=2.0, max_grow=40.0)
    b = pack_muscles(two(), DOMAIN, [BONE], voxel=2.0, max_grow=40.0)
    assert np.array_equal(a.grid[0], b.grid[0])
    for k in a.nodes:
        assert np.array_equal(a.nodes[k].values.numpy(), b.nodes[k].values.numpy())


def test_regions_pack_as_one_grid():
    one = pack_muscles(two(), DOMAIN, [BONE], voxel=2.0, max_grow=40.0)
    halves = [([-100, -100, -100], [100, 100, 30]), ([-100, -100, 30], [100, 100, 100])]
    split = pack_muscles(two(), DOMAIN, [BONE], voxel=2.0, max_grow=40.0, regions=halves)
    assert isinstance(split.grid, list) and len(split.grid) == 2
    for k in one.nodes:
        assert split.volumes_mm3[k] == one.volumes_mm3[k]
        assert split.seeds_mm3[k] == one.seeds_mm3[k]
        assert np.array_equal(split.nodes[k].values.numpy(), one.nodes[k].values.numpy())
        # the cut runs through both muscles: the assembled field is solid across it
        x = -21.0 if k == "left" else 21.0
        assert float(split.nodes[k].sdf(torch.tensor([[x, 0.0, 30.0]]))[0]) < -2.0
    narrow = pack_muscles(two(), DOMAIN, [BONE], voxel=2.0, max_grow=40.0, regions=halves, overlap=6.0)
    for k in one.nodes:
        assert narrow.volumes_mm3[k] == pytest.approx(one.volumes_mm3[k], rel=0.01)
