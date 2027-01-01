"""`repair.solidify` on a soup of a sphere (two overlapping halves, an inner layer and a floater): one closed surface comes back,
and it lies on the sphere between the grid points, with no voxel steps (the winding number's own level set was off by up to half a
voxel in steps, and the guides showed them as contour lines)."""

import math

import numpy as np
import pytest

pytest.importorskip("igl")
pytest.importorskip("open3d")

from anatomy.ops import repair  # noqa: E402


def sphere(radius, centre=(0.0, 0.0, 0.0), rings=48, segments=96):
    theta = np.linspace(0.0, math.pi, rings + 1)
    phi = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
    t, p = np.meshgrid(theta, phi, indexing="ij")
    V = np.stack([np.sin(t) * np.cos(p), np.cos(t), np.sin(t) * np.sin(p)], -1).reshape(-1, 3) * radius + np.asarray(centre)
    F = []
    for r in range(rings):
        for s in range(segments):
            a, b = r * segments + s, r * segments + (s + 1) % segments
            F += [(a, d, b) for d in [a + segments]] + [(b, a + segments, b + segments)]
    return V, np.asarray(F, np.int64)


def test_a_soup_comes_back_one_smooth_closed_surface():
    outer_v, outer_f = sphere(0.5)
    inner_v, inner_f = sphere(0.3, rings=16, segments=32)
    speck_v, speck_f = sphere(0.02, centre=(0.9, 0.0, 0.0), rings=6, segments=8)
    # the outer sphere's faces in two overlapping halves, the inner layer flipped: a soup
    half = len(outer_f) // 2
    V = np.concatenate([outer_v, inner_v, speck_v])
    F = np.concatenate([outer_f[: half + 200], outer_f[half - 200:], inner_f[:, ::-1] + len(outer_v), speck_f + len(outer_v) + len(inner_v)])
    voxel = 0.02
    sv, sf = repair.solidify(V, F, voxel)
    radius = np.linalg.norm(sv, axis=1)
    assert radius.min() > 0.4, "one surface: the inner layer and the floater are gone"
    assert abs(float(radius.mean()) - 0.5) < 0.1 * voxel
    assert float(radius.std()) < 0.06 * voxel, f"steps of {radius.std() / voxel:.3f} voxel"
    edges = np.sort(np.concatenate([sf[:, [0, 1]], sf[:, [1, 2]], sf[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    assert (counts == 2).all(), "closed and manifold"
