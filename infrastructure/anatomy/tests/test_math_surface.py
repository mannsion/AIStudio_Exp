import numpy as np
import pytest
import torch
import trimesh

from anatomy.math import barrier, chamfer, clothoid, silhouette, willmore


def sphere(sub=4):
    m = trimesh.creation.icosphere(subdivisions=sub, radius=1.0)
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64)


def test_sphere_curvature_energy():
    V, F = sphere()
    H, K, area = willmore.curvatures(V, F)
    assert np.sum(H ** 2 * area) == pytest.approx(4 * np.pi, rel=0.03)
    assert abs(willmore.energy(V, F)[0]) < 0.03 * 4 * np.pi
    assert np.sum(K * area) == pytest.approx(4 * np.pi, rel=0.01)


def test_fair_lowers_energy_with_boundary_fixed():
    n = 21
    g = np.linspace(-1, 1, n)
    X, Y = np.meshgrid(g, g)
    rng = np.random.default_rng(0)
    Z = 0.02 * rng.standard_normal(X.shape)
    V = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    idx = np.arange(n * n).reshape(n, n)
    F = np.concatenate([
        np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1]], -1).reshape(-1, 3),
        np.stack([idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], -1).reshape(-1, 3)])
    free = np.ones(n * n, bool)
    free[idx[0]] = free[idx[-1]] = free[idx[:, 0]] = free[idx[:, -1]] = False
    V2 = willmore.fair(V, F, free)
    assert np.allclose(V2[~free], V[~free])
    assert willmore.energy(V2, F)[0] < willmore.energy(V, F)[0]


def test_clothoid_circle_and_ellipse():
    t = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    circle = np.stack([np.cos(t), np.sin(t)], 1)
    assert clothoid.regularity(circle) < 1e-9
    assert clothoid.inflections(circle) == 0
    ell = np.stack([2 * np.cos(t), np.sin(t)], 1)
    assert clothoid.inflections(ell) == 0
    assert clothoid.monotone_score(ell) > 0.98
    assert clothoid.g2_jump(ell) < 0.1


def test_clothoid_smooth_keeps_circle_closed():
    t = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    circle = np.stack([np.cos(t), np.sin(t)], 1)
    s = clothoid.smooth(circle, 0.5)
    assert s.shape == circle.shape
    assert np.abs(np.linalg.norm(s, axis=1) - 1).max() < 0.05


def test_chamfer_self_is_zero():
    V, F = sphere(2)
    n = willmore.vertex_normals(V, F)
    mean, mx = chamfer.point_to_plane(V, n, V, n)
    assert mean == 0.0 and mx == 0.0
    d = chamfer.signed_distance(np.array([[0, 0, 0.0], [0, 0, 2.0]]), V, F)
    assert d[0] < 0 < d[1]


def disc(shape=(100, 100), c=(50, 50), r=30):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    return (xx - c[0]) ** 2 + (yy - c[1]) ** 2 <= r * r


def circle_poly(c, r, n=360):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([c[0] + r * np.cos(t), c[1] + r * np.sin(t)], 1)


def test_symmetric_difference_grows_with_offset():
    mask = disc()
    same = silhouette.symmetric_difference(mask, circle_poly((50, 50), 30))
    off = silhouette.symmetric_difference(mask, circle_poly((58, 50), 30))
    assert same < 0.02 * mask.sum()
    assert off > 10 * max(same, 1)


def test_edge_chamfer_differentiable():
    mask = disc()
    pts = torch.tensor(circle_poly((50, 50), 30, 60), dtype=torch.float64, requires_grad=True)
    on = silhouette.edge_chamfer(pts, mask)
    assert float(on) < 1.0
    off = silhouette.edge_chamfer(pts + 5.0, mask)
    assert float(off) > float(on)
    off.backward()
    assert pts.grad is not None and torch.isfinite(pts.grad).all()


def test_occluding_edges_of_sphere_form_a_loop():
    V, F = sphere(3)
    edges = silhouette.occluding_edges(V, F, np.array([0.0, 0.0, 10.0]))
    assert len(edges) > 10
    assert np.abs(V[edges][:, :, 2]).max() < 0.2


def test_barrier():
    d_hat = 0.01
    assert float(barrier.barrier(torch.tensor(0.01), d_hat)) == 0.0
    assert float(barrier.barrier(torch.tensor(0.5), d_hat)) == 0.0
    b = [float(barrier.barrier(torch.tensor(d), d_hat)) for d in (5e-3, 1e-3, 1e-6, 1e-9)]
    assert b == sorted(b) and b[0] > 0
    d = torch.tensor(4e-3, dtype=torch.float64, requires_grad=True)
    barrier.barrier(d, d_hat).backward()
    assert float(d.grad) == pytest.approx(float(barrier.barrier_derivative(d.detach(), d_hat)), rel=1e-6)
    pts = torch.tensor([[0.0, 0.0, 0.0105]], dtype=torch.float64)
    plane = lambda p: p[:, 2]
    assert float(barrier.sdf_barrier(pts, plane, d_hat, 0.0)) == 0.0
    assert float(barrier.sdf_barrier(pts, plane, d_hat, 0.005)) > 0.0
