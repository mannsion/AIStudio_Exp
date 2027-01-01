"""The labels op on two capsules joined at a neck crease: a big capsule seeded only at its far end, a slim one seeded almost to
the crease. With creases weighted the cut lies on the crease and each label is one region; with creaseWeight 0 the plain walk
cuts through the middle of the big capsule instead."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

measure = pytest.importorskip("skimage.measure")

from anatomy.job import Job  # noqa: E402
from anatomy.mesh import load_mesh, save_glb  # noqa: E402
from anatomy.ops import labels  # noqa: E402

CREASE_X = -0.04  # where the slim capsule (r 0.15) leaves the big one's end cap (centre x -0.3, r 0.3)


def capsule(p, a, b, r):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    pa, ba = p - a, b - a
    h = np.clip((pa @ ba) / (ba @ ba), 0.0, 1.0)
    return np.linalg.norm(pa - h[..., None] * ba, axis=-1) - r


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1 - h) + a * h - k * h * (1 - h)


def joined_capsules(step=0.025):
    lo, hi = np.array([-1.3, -0.4, -0.4]), np.array([0.85, 0.4, 0.4])
    axes = [np.arange(lo[i], hi[i] + step, step) for i in range(3)]
    p = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    sdf = smin(capsule(p, (-0.9, 0, 0), (-0.3, 0, 0), 0.3), capsule(p, (-0.1, 0, 0), (0.6, 0, 0), 0.15), 0.04)
    vertices, faces, _, _ = measure.marching_cubes(sdf, 0.0, spacing=(step, step, step))
    return vertices + lo, faces.astype(np.int64)


def run_on(tmp_path, **params):
    vertices, faces = joined_capsules()
    save_glb(tmp_path / "body.glb", vertices, faces)
    v, f = load_mesh(tmp_path / "body.glb")
    x = v[f].mean(axis=1)[:, 0]
    votes = np.full((len(f), 2), 0.5, np.float32)
    votes[x < -1.0] = (1.0, 0.0)
    votes[x > 0.02] = (0.0, 1.0)
    votes.astype("<f4").tofile(tmp_path / "votes.f32")
    job = Job("j", "labels", {"labels": ["big", "slim"], **params}, ["body.glb", "votes.f32"], tmp_path)
    result = labels.run(job)
    label = np.fromfile(tmp_path / "labels.u16", dtype="<u2")
    confidence = np.fromfile(tmp_path / "confidence.f32", dtype="<f4")
    pairs, _ = labels.face_adjacency(f)
    cut = label[pairs[:, 0]] != label[pairs[:, 1]]
    border = np.concatenate([x[pairs[cut, 0]], x[pairs[cut, 1]]])
    return result, job, label, confidence, border, x


def test_the_cut_lies_on_the_crease(tmp_path):
    result, job, label, confidence, border, x = run_on(tmp_path)
    assert job.outputs == ["labels.u16", "confidence.f32"]
    assert result["labels"] == {"file": "labels.u16", "dtype": "u16", "shape": [len(label)]}
    assert result["confidence"]["shape"] == [len(confidence)]
    assert result["components"] == [1, 1]
    assert sum(result["counts"]) == len(label) and min(result["counts"]) > 0
    assert len(border) and abs(float(np.median(border)) - CREASE_X) < 0.06
    assert border.min() > CREASE_X - 0.15 and border.max() < 0.06
    assert np.all(label[x < -1.0] == 0) and np.all(label[x > 0.02] == 1)
    assert np.all(confidence[x < -1.0] == 1.0) and np.all((confidence > 0) & (confidence <= 1))


def test_without_creases_the_walk_cuts_elsewhere(tmp_path):
    _, _, _, _, border, _ = run_on(tmp_path, creaseWeight=0)
    assert len(border) and float(np.median(border)) < -0.3


def test_votes_must_match_the_triangles(tmp_path):
    vertices, faces = joined_capsules(step=0.05)
    save_glb(tmp_path / "body.glb", vertices, faces)
    np.zeros(7, "<f4").tofile(tmp_path / "votes.f32")
    with pytest.raises(ValueError):
        labels.run(Job("j", "labels", {"labels": ["a", "b"]}, ["body.glb", "votes.f32"], tmp_path))
