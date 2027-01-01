import numpy as np
from scipy.spatial import cKDTree

from anatomy.math import arap, cpd, laplacian, procrustes


def rotation(axis, angle):
    axis = np.asarray(axis, np.float64)
    axis = axis / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def grid(n=12):
    xs, ys = np.meshgrid(np.arange(n, dtype=np.float64), np.arange(n, dtype=np.float64), indexing="ij")
    V = np.stack([xs.ravel(), ys.ravel(), np.zeros(n * n)], axis=1)
    F = []
    for a in range(n - 1):
        for b in range(n - 1):
            i = a * n + b
            F += [[i, i + n, i + 1], [i + 1, i + n, i + n + 1]]
    return V, np.array(F, np.int64)


def chamfer(a, b):
    return 0.5 * (cKDTree(b).query(a)[0].mean() + cKDTree(a).query(b)[0].mean())


def test_umeyama_recovers_a_known_similarity_and_never_reflects():
    rng = np.random.default_rng(1)
    src = rng.normal(size=(40, 3))
    R = rotation([1, 2, 3], 0.9)
    dst = 1.7 * src @ R.T + [0.3, -2.0, 5.0]
    s, r, t = procrustes.umeyama(src, dst)
    assert abs(s - 1.7) < 1e-9
    np.testing.assert_allclose(r, R, atol=1e-9)
    np.testing.assert_allclose(procrustes.apply(src, s, r, t), dst, atol=1e-9)
    assert np.linalg.det(r) > 0
    s1, r1, _ = procrustes.umeyama(src, dst, weights=rng.uniform(0.5, 2, 40), scale=False)
    assert s1 == 1.0 and np.linalg.det(r1) > 0


def test_cpd_rigid_recovers_a_rotation():
    rng = np.random.default_rng(2)
    Y = rng.normal(size=(300, 3)) * [3.0, 1.5, 0.7]
    R = rotation([0, 0, 1], 0.4)
    X = Y @ R.T + [0.2, -0.1, 0.3]
    (s, r, t), report = cpd.rigid(X, Y)
    assert abs(s - 1.0) < 0.02
    np.testing.assert_allclose(r, R, atol=0.03)
    assert report["meanDistance"] < 0.05


def test_cpd_nonrigid_lowers_chamfer_on_a_bent_cylinder_more_than_five_fold():
    rng = np.random.default_rng(3)
    z = rng.uniform(0, 4, 700)
    a = rng.uniform(0, 2 * np.pi, 700)
    Y = np.stack([0.5 * np.cos(a), 0.5 * np.sin(a), z], axis=1)
    X = Y.copy()
    X[:, 0] += 0.12 * z ** 2 / 2  # bend toward +x
    before = chamfer(X, Y)
    warp, report = cpd.nonrigid(X, Y, beta=0.3, lam=2.0, w=0.1, max_iter=100, rank=100)
    after = chamfer(X, warp(Y))
    assert after < before / 5
    assert report["iterations"] >= 1
    assert warp(Y[:7]).shape == (7, 3)


def _edge_ratio(V, P, F):
    e = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
    return np.linalg.norm(P[e[:, 0]] - P[e[:, 1]], axis=1) / np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)


def test_arap_reproduces_a_rigid_motion_and_bends_with_less_distortion_than_laplacian_editing():
    V, F = grid()
    left = np.where(V[:, 0] == 0)[0]
    right = np.where(V[:, 0] == V[:, 0].max())[0]
    handles = np.concatenate([left, right])
    # both ends moved by one rigid motion: the whole sheet follows it, every edge kept
    R = rotation([0.3, 1.0, 0.2], 0.7)
    moved = V @ R.T + [0.5, -2.0, 1.0]
    P = arap.deform(V, F, handles, moved[handles], iters=20)
    assert np.abs(_edge_ratio(V, P, F) - 1).max() < 1e-4  # 20 local-global iterations
    # one end turned in the plane: no isometry exists; ARAP stretches less than the linear Laplacian edit does
    R = rotation([0, 0, 1], 0.3)
    c = V[right].mean(axis=0)
    targets = np.concatenate([V[left], (V[right] - c) @ R.T + c + [0.0, 1.0, 0.0]])
    P = arap.deform(V, F, handles, targets, iters=20)
    np.testing.assert_allclose(P[handles], targets, atol=1e-9)
    L = laplacian.edit(V, F, handles, targets, weight=1e4)
    assert np.abs(_edge_ratio(V, P, F) - 1).mean() < np.abs(_edge_ratio(V, L, F) - 1).mean()


def test_laplacian_edit_moves_anchors_and_keeps_far_differential_coordinates():
    V, F = grid(14)
    V = V.copy()
    V[:, 2] = 0.2 * np.sin(V[:, 0] / 2.0) * np.cos(V[:, 1] / 2.0)  # some relief
    L = laplacian.cotan(V, F)
    assert abs(L.sum(axis=1)).max() < 1e-9 and (laplacian.mass(V, F).diagonal() > 0).all()
    anchors = np.where((V[:, 0] <= 1) | (V[:, 0] >= 12))[0]
    targets = V[anchors].copy()
    right = V[anchors, 0] >= 12
    targets[right, 2] += 1.0
    delta = laplacian.differential(V, F)
    P = laplacian.edit(V, F, anchors, targets, weight=10.0)
    assert np.abs(P[anchors] - targets).max() < 0.1
    # one anchor moved: the whole surface translates, so every Δ far from it stays
    P2 = laplacian.edit(V, F, np.array([0]), V[:1] + [0, 0, 0.5], weight=10.0)  # one anchor: the rest follows rigidly
    assert np.abs(laplacian.cotan(P2, F) @ P2 - delta).max() < 0.3
