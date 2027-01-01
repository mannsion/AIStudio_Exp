"""Fairing of the designed form (anatomy.plan.fair.py): a ring bump on a cylinder and a dip on an ellipsoid fair away
inside their free bands and leave the rest alone, a bone barrier keeps the cover distance, the weights and the curvature jump
behave, and two runs agree to the bit."""

import numpy as np

from anatomy.plan.fair import curvature_jump, fair, keep_weights


def _cylinder(radius=50.0, length=400.0, nt=96, nz=128):
    z = np.linspace(-length / 2, length / 2, nz)
    th = np.linspace(0, 2 * np.pi, nt, endpoint=False)
    T, Z = np.meshgrid(th, z)
    V = np.column_stack([radius * np.cos(T).ravel(), radius * np.sin(T).ravel(), Z.ravel()])
    idx = np.arange(nt * nz).reshape(nz, nt)
    a, b = idx[:-1], idx[1:]
    a2, b2 = np.roll(a, -1, axis=1), np.roll(b, -1, axis=1)
    F = np.concatenate([np.stack([a, a2, b], -1).reshape(-1, 3), np.stack([a2, b2, b], -1).reshape(-1, 3)])
    return V, F


def _ellipsoid(axes=(120.0, 80.0, 200.0), nt=96, nz=128):
    """A lat-long ellipsoid, poles as single vertices."""
    ph = np.linspace(0, np.pi, nz + 2)[1:-1]
    th = np.linspace(0, 2 * np.pi, nt, endpoint=False)
    P, T = np.meshgrid(ph, th, indexing="ij")
    ring = np.column_stack([axes[0] * (np.sin(P) * np.cos(T)).ravel(), axes[1] * (np.sin(P) * np.sin(T)).ravel(),
                            axes[2] * np.cos(P).ravel()])
    V = np.vstack([ring, [[0, 0, axes[2]]], [[0, 0, -axes[2]]]])
    idx = np.arange(nt * nz).reshape(nz, nt)
    a, b = idx[:-1], idx[1:]
    a2, b2 = np.roll(a, -1, axis=1), np.roll(b, -1, axis=1)
    F = [np.stack([a, a2, b], -1).reshape(-1, 3), np.stack([a2, b2, b], -1).reshape(-1, 3)]
    top, bot = nt * nz, nt * nz + 1
    F.append(np.stack([np.full(nt, top), np.roll(idx[0], -1), idx[0]], -1))
    F.append(np.stack([np.full(nt, bot), idx[-1], np.roll(idx[-1], -1)], -1))
    return V, np.concatenate(F)


def _icosphere(radius, centre=(0.0, 0.0, 0.0), levels=3):
    t = (1 + 5 ** 0.5) / 2
    V = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                  [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], dtype=float)
    F = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6],
                  [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10],
                  [8, 6, 7], [9, 8, 1]])
    for _ in range(levels):
        V = list(V)
        cache = {}

        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in cache:
                V.append((V[a] + V[b]) / 2)
                cache[k] = len(V) - 1
            return cache[k]

        new = []
        for a, b, c in F:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            new += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        V, F = np.array(V), np.array(new)
    V = V / np.linalg.norm(V, axis=1, keepdims=True)
    return V * radius + np.asarray(centre), F


def test_ring_bump_on_cylinder_fairs_away():
    V, F = _cylinder()
    r0 = np.hypot(V[:, 0], V[:, 1])
    bump = 6.0 * np.exp(-0.5 * (V[:, 2] / 4.25) ** 2)           # 10 mm wide (FWHM ≈ 10)
    Vb = V.copy()
    Vb[:, :2] *= ((r0 + bump) / r0)[:, None]
    band = np.abs(V[:, 2]) < 20.0
    keep = keep_weights(len(V), free=band)
    X, rep = fair(Vb, F, keep, bands={"ring": band})
    height = np.hypot(X[:, 0], X[:, 1]) - 50.0
    assert np.abs(height[np.abs(V[:, 2]) < 2.0]).max() < 0.6
    far = np.abs(V[:, 2]) > 60.0
    assert np.linalg.norm(X - Vb, axis=1)[far].max() < 0.1
    assert rep.energy_after < rep.energy_before
    before, after = rep.jumps["ring"]
    assert after < 0.2 * before


def test_dip_on_ellipsoid_fairs_away():
    V, F = _ellipsoid()
    n = V / np.array([120.0, 80.0, 200.0]) ** 2
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    centre = np.array([0.0, 80.0, 0.0])
    d = np.linalg.norm(V - centre, axis=1)
    dip = -5.0 * np.exp(-0.5 * (d / 12.0) ** 2)
    Vd = V + n * dip[:, None]
    band = d < 45.0
    keep = keep_weights(len(V), free=band)
    X, rep = fair(Vd, F, keep, bands={"belly": band})
    err_before = np.linalg.norm(Vd - V, axis=1)[d < 10.0].max()
    err_after = np.linalg.norm(X - V, axis=1)[d < 10.0].max()
    assert err_before > 4.0 and err_after < 0.5 * err_before
    far = d > 110.0
    assert np.linalg.norm(X - Vd, axis=1)[far].max() < 0.1
    assert rep.jumps["belly"][1] < rep.jumps["belly"][0]


def test_barrier_keeps_cover_distance():
    skin, F = _icosphere(40.0, centre=(0.0, 0.0, 0.0))
    bone_c = np.array([-8.0, 0.0, 0.0])                         # bone radius 30 → 1 mm from the skin at +x … 9 mm at −x
    bone_r = 31.0

    def barrier(P):
        v = P - bone_c
        r = np.linalg.norm(v, axis=1)
        return r - bone_r, v / r[:, None]

    d0, _ = barrier(skin)
    assert d0.min() < 2.0
    keep = np.full(len(skin), 0.5)
    X, rep = fair(skin, F, keep, barrier=barrier, cover_mm=3.0)
    d, _ = barrier(X)
    assert d.min() >= 2.9
    assert rep.pushed >= 0 and rep.rounds >= 1


def test_keep_weights():
    held = np.array([0, 0, 1, 0, 0], bool)
    free = np.array([0, 1, 1, 0, 0], bool)
    k = keep_weights(5, held=held, free=free)
    assert list(k) == [1, 0, 1, 1, 1]
    dist = np.linspace(0, 30, 31)
    r = keep_weights(31, falloff=dist)
    assert r[0] == 0 and r[-1] == 1 and np.all(np.diff(r) >= 0)
    assert np.all(r[15:] == 1.0)
    assert keep_weights(31, falloff=dist, held=dist < 1)[0] == 1.0


def test_curvature_jump_sphere_vs_ridge():
    S, FS = _icosphere(50.0)
    assert curvature_jump(S, FS, np.ones(len(S), bool)) < 0.02 * (1 / 50.0)
    x, y = np.meshgrid(np.linspace(-20, 20, 21), np.linspace(-20, 20, 21))
    V = np.column_stack([x.ravel(), y.ravel(), -0.5 * np.abs(x).ravel()])
    idx = np.arange(21 * 21).reshape(21, 21)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    F = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([b, d, c], -1).reshape(-1, 3)])
    mask = (np.abs(V[:, 0]) < 1e-9) & (np.abs(V[:, 1]) < 10)
    assert curvature_jump(V, F, mask) > 0.05


def test_deterministic_and_degenerate_safe():
    V, F = _cylinder(nt=32, nz=40)
    V = V.copy()
    V[:, 2] += 0.3 * np.sin(V[:, 2])
    F = np.vstack([F, [[0, 0, 1]]])                              # a zero-area triangle
    keep = keep_weights(len(V), free=np.abs(V[:, 2]) < 30)
    a, ra = fair(V, F, keep)
    b, rb = fair(V, F, keep)
    assert np.isfinite(a).all() and np.array_equal(a, b)
    assert ra.energy_after == rb.energy_after
