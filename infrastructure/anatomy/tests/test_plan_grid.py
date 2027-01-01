"""Extraction, previews and layer export of the body-plan generator: closed manifolds of the right genus and volume from
narrow-band block marching cubes (welded across blocks), per-part extraction on its own bounds, a lit clay render with the
canonical camera frame, and a GLB round trip in metres."""

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("skimage")

from anatomy.plan import field as F, grid  # noqa: E402


def closed(stats):
    return stats["boundary_edges"] == 0 and stats["nonmanifold_edges"] == 0


def test_a_sphere_is_a_closed_genus_0_surface_of_the_right_volume():
    r = 20.0
    V, faces = grid.extract(F.Sphere([1.0, -2.0, 3.0], r), [-22, -25, -20], [24, 21, 26], 1.0)
    s = grid.mesh_stats(V, faces)
    assert closed(s) and s["components"] == 1 and s["genus"] == 0 and s["euler"] == 2
    assert s["volume_mm3"] == pytest.approx(4 / 3 * math.pi * r ** 3, rel=0.015)
    assert np.allclose(V.mean(0), [1.0, -2.0, 3.0], atol=0.2)
    radii = np.linalg.norm(V - [1.0, -2.0, 3.0], axis=1)
    assert np.abs(radii - r).max() < 0.1


def test_a_torus_has_genus_1():
    V, faces = grid.extract(F.Torus([0, 0, 0], 15.0, 5.0), [-22, -8, -22], [22, 8, 22], 1.0)
    s = grid.mesh_stats(V, faces)
    assert closed(s) and s["components"] == 1 and s["genus"] == 1 and s["euler"] == 0


def test_two_overlapping_spheres_make_one_closed_body():
    r, d = 10.0, 8.0
    union = F.Union([F.Sphere([-d / 2, 0, 0], r), F.Sphere([d / 2, 0, 0], r)])
    V, faces = grid.extract(union, [-17, -13, -13], [17, 13, 13], 0.5)
    s = grid.mesh_stats(V, faces)
    assert closed(s) and s["components"] == 1 and s["genus"] == 0
    lens = math.pi * (4 * r + d) * (2 * r - d) ** 2 / 12
    assert s["volume_mm3"] == pytest.approx(2 * 4 / 3 * math.pi * r ** 3 - lens, rel=0.015)


def test_a_surface_across_many_blocks_welds_without_seams():
    seen = []
    V, faces = grid.extract(F.Sphere([0.3, 0.1, -0.2], 20.0), [-30, -30, -30], [30, 30, 30], 1.0, block=4,
                            progress=lambda done, total: seen.append((done, total)))
    total = seen[-1][1]
    assert total > 100 and seen[-1][0] == total  # the sphere crossed many blocks and progress reached the end
    assert total < 0.8 * 15 ** 3  # the deep inside and the far corners were skipped
    s = grid.mesh_stats(V, faces)
    assert s["boundary_edges"] == 0 and s["nonmanifold_edges"] == 0 and s["genus"] == 0
    # nothing is welded twice: no two vertices at the same place
    assert len(np.unique(np.round(V, 6), axis=0)) == len(V)


def test_parts_are_extracted_on_their_own_bounds():
    parts = {"a": F.Sphere([0, 0, 0], 5.0), "b": F.Transform(F.Box([0, 0, 0], [4, 6, 3]), torch.eye(4, dtype=torch.float64) +
                                                                  torch.tensor([[0, 0, 0, 100.0], [0, 0, 0, 50], [0, 0, 0, 0],
                                                                                [0, 0, 0, 0]], dtype=torch.float64))}
    out = grid.extract_parts(parts, 0.5)
    assert set(out) == {"a", "b"}
    for name, (V, faces) in out.items():
        assert closed(grid.mesh_stats(V, faces)), name
    assert np.allclose(out["a"][0].mean(0), 0, atol=0.1)
    Vb = out["b"][0]
    assert np.allclose(Vb.min(0), [96, 44, -3], atol=0.3) and np.allclose(Vb.max(0), [104, 56, 3], atol=0.3)
    assert grid.mesh_stats(*out["b"])["volume_mm3"] == pytest.approx(8 * 12 * 6, rel=0.04)  # marching cubes bevels the box edges
    with pytest.raises(ValueError):
        grid.extract_parts({"plane": F.HalfSpace([0, 1, 0], 0.0)}, 1.0)


def test_a_sphere_preview_is_lit_in_the_middle_and_background_at_the_corners():
    pytest.importorskip("open3d")
    from anatomy.plan import preview

    V, faces = grid.extract(F.Sphere([0, 0, 0], 20.0), [-22] * 3, [22] * 3, 1.0)
    cams = preview.standard_cameras(V.min(0), V.max(0), (64, 64))
    assert [c["label"] for c in cams] == ["front", "left", "back", "right", "three_quarter"]
    bg = (10, 20, 30)
    images = preview.render([(V, faces, (0.9, 0.5, 0.2))], cams[:2], size=(64, 64), background=bg)
    im = np.asarray(images[0]).astype(int)
    assert im.shape == (64, 64, 3)
    centre = im[32, 32]
    assert centre[0] > 150 and centre[0] > centre[1] > centre[2]  # lit, in the mesh's colour
    for y, x in ((0, 0), (0, 63), (63, 0), (63, 63)):
        assert tuple(im[y, x]) == bg
    # the subject fills about 85% of the image height
    rows = np.where((np.abs(im - bg).sum(-1) > 0).any(1))[0]
    assert (rows.max() - rows.min() + 1) / 64 == pytest.approx(0.85, abs=0.06)
    sheet = preview.sheet(images, ["front", "left"], columns=2)
    assert sheet.size == (128, 64)


def test_the_front_camera_puts_the_subjects_left_on_the_images_right():
    pytest.importorskip("open3d")
    from anatomy.plan import preview

    # a big sphere and a small one on +X (the subject's left)
    body = F.Union([F.Sphere([0, 0, 0], 10.0), F.Sphere([18, 0, 0], 4.0)])
    V, faces = grid.extract(body, [-12, -12, -12], [24, 12, 12], 1.0)
    front = preview.standard_cameras(V.min(0), V.max(0), (96, 64))[0]
    im = np.asarray(preview.render([(V, faces, (1, 1, 1))], [front], size=(96, 64), background=(0, 0, 0))[0]).astype(int)
    lit = np.where(im[32].sum(-1) > 0)[0]
    gaps = np.where(np.diff(lit) > 1)[0]
    assert len(gaps) == 1  # two separate blobs on the centre row
    big, small = lit[: gaps[0] + 1], lit[gaps[0] + 1:]
    assert len(small) < len(big)  # the small sphere (+X) is to the right


def test_layer_glb_round_trip_in_metres():
    pytest.importorskip("pygltflib")
    import tempfile
    from pathlib import Path

    from anatomy.plan import export

    a = grid.extract(F.Sphere([0, 1000, 0], 10.0), [-12, 988, -12], [12, 1012, 12], 1.0)
    b = grid.extract(F.Box([50, 0, 0], [5, 5, 5]), [43, -7, -7], [57, 7, 7], 1.0)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "layers.glb"
        export.write_glb(path, [
            {"name": "femur_L", "vertices_mm": a[0], "faces": a[1], "layer": "bone", "extras": {"bone": "femur_L"}},
            {"name": "blob", "vertices_mm": b[0], "faces": b[1], "layer": "volume"}], extras={"aistudioBody": {"n": 2}})
        back = export.read_glb_meshes(path)
        from anatomy.gltf_rig import load_gltf

        gltf, _ = load_gltf(path)
    assert [m["name"] for m in back] == ["femur_L", "blob"]
    assert len(back[0]["vertices_m"]) == len(a[0]) and len(back[1]["faces"]) == len(b[1])
    assert np.allclose(back[0]["vertices_m"], a[0] * 0.001, atol=1e-6)
    assert np.array_equal(back[0]["faces"], a[1])
    assert back[0]["extras"]["layer"] == "bone" and back[0]["extras"]["bone"] == "femur_L"
    assert len(gltf.materials) == 2
    assert gltf.scenes[0].extras["aistudioBody"] == {"n": 2}
    with pytest.raises(ValueError):
        export.write_glb(Path(tempfile.gettempdir()) / "never.glb", [{"name": "x", "vertices_mm": a[0], "faces": a[1], "layer": "nope"}])
