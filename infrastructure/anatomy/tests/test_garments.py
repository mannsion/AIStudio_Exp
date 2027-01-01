import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

pytest.importorskip("pymeshlab")
pytest.importorskip("open3d")
trimesh = pytest.importorskip("trimesh")

from anatomy.job import Job  # noqa: E402
from anatomy.mesh import load_mesh, save_glb  # noqa: E402
from anatomy.ops import garments  # noqa: E402

"""The garments op on a sphere body and a dressed sphere a little smaller (so every dressed vertex starts inside): the upper half
votes 'shirt', nothing votes 'hat'. The shirt comes out a closed, thickened sheet wholly outside the body; the hat has no shell."""

RADIUS = 0.5


def test_owners_take_the_leading_vote_above_the_floor():
    votes = np.array([[0.7, 0.2], [0.3, 0.4], [0.1, 0.9], [0.0, 0.0]])
    assert garments.owners(votes).tolist() == [0, -1, 1, -1]


def test_boundary_counts_and_trim_drop_debris():
    strip = np.array([[0, 1, 2], [2, 1, 3]])
    assert garments.boundary_counts(strip).tolist() == [2, 2]
    sphere = trimesh.creation.icosphere(subdivisions=2)
    big = np.asarray(sphere.faces)
    stray = np.array([[1000, 1001, 1002]])
    kept = garments.trim(np.concatenate([big, stray]))
    assert len(kept) == len(big) and 1000 not in kept


def test_thicken_closes_an_open_shell():
    sphere = trimesh.creation.icosphere(subdivisions=2)
    v, f = np.asarray(sphere.vertices), np.asarray(sphere.faces)
    half = f[v[f].mean(axis=1)[:, 1] > 0]
    used, inverse = np.unique(half.reshape(-1), return_inverse=True)
    tv, tf = garments.thicken(v[used], inverse.reshape(-1, 3), 0.01)
    closed = trimesh.Trimesh(tv, tf, process=False)
    assert closed.is_watertight and closed.is_winding_consistent and closed.volume > 0


def test_rejects_missing_garments(tmp_path):
    job = Job("j", "garments", {"garments": []}, ["dressed.glb", "body.glb", "votes.f32"], tmp_path)
    with pytest.raises(ValueError, match="garments"):
        garments.run(job)


def test_shells_end_outside_the_body(tmp_path):
    pytest.importorskip("xatlas")
    body = trimesh.creation.icosphere(subdivisions=4, radius=RADIUS)
    dressed = trimesh.creation.icosphere(subdivisions=3, radius=RADIUS * 0.98)
    save_glb(tmp_path / "body.glb", np.asarray(body.vertices), np.asarray(body.faces))
    dv, df = np.asarray(dressed.vertices), np.asarray(dressed.faces)
    save_glb(tmp_path / "dressed.glb", dv, df)
    upper = dv[df].mean(axis=1)[:, 1] > 0.1
    votes = np.zeros((len(df), 2), np.float32)
    votes[upper, 0] = 1
    votes.astype("<f4").tofile(tmp_path / "votes.f32")
    job = Job("j", "garments", {"garments": ["shirt", "hat"], "offsetM": 0.004}, ["dressed.glb", "body.glb", "votes.f32"], tmp_path)
    result = garments.run(job)
    shirt, hat = result["garments"]
    assert shirt["noun"] == "shirt" and shirt["faces"] > 0 and shirt["inside"] > 0 and shirt["remaining"] == 0
    assert hat["file"] is None and hat["faces"] == 0
    assert set(job.outputs) == {"garment-0.glb", "garment-0.uv.f32"}
    v, f = load_mesh(tmp_path / "garment-0.glb")
    assert len(f) == shirt["faces"] and len(v) == shirt["vertices"]
    assert np.linalg.norm(v, axis=1).min() >= RADIUS - 1e-3
    assert v[:, 1].min() > 0
    uv = np.fromfile(tmp_path / "garment-0.uv.f32", dtype="<f4")
    assert uv.size == len(f) * 6
