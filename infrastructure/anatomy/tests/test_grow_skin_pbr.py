"""Unit tests for anatomy.grow.skin_pbr (ray-traced cavity AO, anatomical roughness ORM, micro-detail normals)."""
from __future__ import annotations

import numpy as np
import pytest

from anatomy.grow import skin_pbr


def _patch_grid(n: int = 9, bowl: float = 0.015) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A concave dish mesh (n×n vertices, metres) with matching UVs in [0.05, 0.95]."""
    u = np.linspace(-0.04, 0.04, n)
    gx, gy = np.meshgrid(u, u)
    r2 = (gx / 0.04) ** 2 + (gy / 0.04) ** 2
    gz = -bowl * (1.0 - np.clip(r2, 0.0, 1.0))  # center depressed into a cavity
    V = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    uv = np.stack([np.linspace(0.05, 0.95, n)[None].repeat(n, 0).ravel(),
                   np.linspace(0.05, 0.95, n)[:, None].repeat(n, 1).ravel()], axis=1)
    faces = []
    for i in range(n - 1):
        for j in range(n - 1):
            a = i * n + j
            faces.append([a, a + 1, a + n + 1])
            faces.append([a, a + n + 1, a + n])
    return V, np.array(faces, np.int64), uv


def test_cavity_ao_darkens_concave_center_more_than_rim():
    pytest.importorskip("open3d")
    V, F, _ = _patch_grid(11, bowl=0.025)
    ao = skin_pbr.cavity_ao(V, F, rays=32, reach=0.08)
    assert ao.shape == (len(V),)
    assert ao.min() >= skin_pbr.AO_FLOOR - 1e-6 and ao.max() <= 1.0 + 1e-6
    center = 5 * 11 + 5
    rim = 0
    assert ao[center] < ao[rim] - 0.05


def test_anatomical_roughness_distinguishes_lips_tzone_face_and_hands():
    V, F, _ = _patch_grid(9, bowl=0.0)
    regions = {
        "face": np.arange(0, 45),
        "lips": np.arange(18, 27),
        "mouth": np.zeros(0, np.int64),
        "hand_l": np.arange(60, 81),
    }
    feats = {"eye_opening_L": np.array([10, 11])}
    r = skin_pbr.anatomical_roughness(V, F, regions, feats)
    assert r.shape == (len(V),)
    assert r[regions["lips"]].mean() < r[regions["face"]].mean() < r[regions["hand_l"]].mean()
    assert r[feats["eye_opening_L"]].mean() < r[regions["face"]].mean()


def test_bake_orm_and_enhance_normal_map_produce_valid_maps():
    pytest.importorskip("open3d")
    V, F, uv = _patch_grid(9, bowl=0.015)
    regions = {
        "face": np.arange(0, 45),
        "lips": np.arange(18, 24),
        "eye_socket_l": np.array([4, 5]),
        "mouth": np.zeros(0, np.int64),
        "hand_l": np.arange(60, 81),
    }
    albedo = np.full((128, 128, 3), 180, np.uint8)
    albedo[40:50, 40:50] = 140
    orm, info = skin_pbr.bake_orm(V, F, uv, F, regions, albedo=albedo, size=128)
    assert orm.shape == (128, 128, 3) and orm.dtype == np.uint8
    assert orm[..., 2].max() == 0  # metallic strictly 0
    assert 0.35 <= info["aoMin"] <= info["aoMean"] <= 1.0
    assert 0.15 <= info["roughMin"] < info["roughMax"] <= 0.85

    enhanced = skin_pbr.enhance_normal_map(None, V, F, uv, F, regions, albedo=albedo, size=128)
    assert enhanced.shape == (128, 128, 3) and enhanced.dtype == np.uint8
    n = enhanced.astype(np.float64) / 255.0 * 2.0 - 1.0
    assert (n[..., 2] > 0.7).all()  # all normals forward-facing tangent space
    # Face pixels must carry real micro-detail variation (not flat 128,128,255)
    assert np.std(n[16:112, 16:112, 0]) > 0.005
