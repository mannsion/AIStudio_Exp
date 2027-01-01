"""The warp op on a sphere: the cap round +X moved along X as handles, the far half fixed. The handles land where they were sent,
the fixed half stays, the band between moves part of the way and smoothly, and the faces and vertex order are written back
unchanged with nothing inverted."""

import numpy as np
import pytest

pytest.importorskip("igl")
pytest.importorskip("scipy")
trimesh = pytest.importorskip("trimesh")

from anatomy.job import Job  # noqa: E402
from anatomy.mesh import load_mesh, save_glb  # noqa: E402
from anatomy.ops import warp  # noqa: E402

RADIUS = 0.1
SHIFT = 0.01


def sphere():
    mesh = trimesh.creation.icosphere(subdivisions=4, radius=RADIUS)
    return np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.int64)


def test_moves_the_handles_keeps_the_fixed_and_the_mesh(tmp_path):
    vertices, faces = sphere()
    save_glb(tmp_path / "surface.glb", vertices, faces)
    x = vertices[:, 0]
    cap = np.flatnonzero(x > 0.08)
    far = np.flatnonzero(x < 0.0)
    handles = [{"vertex": int(i), "to": (vertices[i] + [SHIFT, 0, 0]).tolist()} for i in cap]
    job = Job("w", "warp", {"handles": handles, "fixed": far.tolist()}, ["surface.glb"], tmp_path)
    result = warp.run(job)
    assert job.outputs == ["warped.glb"]

    warped, warped_faces = load_mesh(tmp_path / "warped.glb")
    np.testing.assert_array_equal(warped_faces, faces)
    assert warped.shape == vertices.shape
    d = warped - vertices
    np.testing.assert_allclose(d[cap], np.tile([SHIFT, 0, 0], (len(cap), 1)), atol=1e-6)
    np.testing.assert_allclose(d[far], 0.0, atol=1e-7)
    band = np.flatnonzero((x > 0.02) & (x < 0.06))
    assert (d[band, 0] > 0).all() and (d[band, 0] < SHIFT).all()
    # Nearer the cap, further moved.
    assert d[(x > 0.05) & (x < 0.06), 0].mean() > d[(x > 0.02) & (x < 0.03), 0].mean()
    assert result["flipped"] == 0
    assert result["maxDisplacementM"] == pytest.approx(SHIFT, abs=1e-6)
    assert len(cap) < result["moved"] <= len(vertices) - len(far)


def test_a_piece_without_handles_or_fixed_vertices_stays(tmp_path):
    vertices, faces = sphere()
    other = vertices + [1.0, 0, 0]
    all_vertices = np.concatenate([vertices, other])
    all_faces = np.concatenate([faces, faces + len(vertices)])
    save_glb(tmp_path / "surface.glb", all_vertices, all_faces)
    top = int(np.argmax(vertices[:, 1]))
    job = Job("w", "warp", {"handles": [{"vertex": top, "to": (vertices[top] + [0, SHIFT, 0]).tolist()}], "fixed": []}, ["surface.glb"], tmp_path)
    warp.run(job)
    warped, _ = load_mesh(tmp_path / "warped.glb")
    np.testing.assert_allclose(warped[len(vertices):], other, atol=1e-9)
    assert warped[top, 1] == pytest.approx(vertices[top, 1] + SHIFT)


def test_rejects_a_vertex_both_handle_and_fixed(tmp_path):
    vertices, faces = sphere()
    save_glb(tmp_path / "surface.glb", vertices, faces)
    params = {"handles": [{"vertex": 0, "to": vertices[0].tolist()}], "fixed": [0, 1]}
    with pytest.raises(ValueError, match="both a handle and fixed"):
        warp.run(Job("w", "warp", params, ["surface.glb"], tmp_path))
    with pytest.raises(ValueError, match="at least one handle"):
        warp.run(Job("w", "warp", {"fixed": [1]}, ["surface.glb"], tmp_path))
