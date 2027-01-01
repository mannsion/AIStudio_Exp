"""Bounded biharmonic weights on a two-bone arm's cage (a capsule along Z, upper bone below z = 0, forearm above): the weights
partition unity in at most `slots` influences, each end belongs to its own bone and they cross over at the joint."""

import numpy as np
import pytest

pytest.importorskip("wildmeshing")
pytest.importorskip("igl")
pytest.importorskip("open3d")
trimesh = pytest.importorskip("trimesh")

from anatomy.job import Job  # noqa: E402
from anatomy.mesh import save_glb  # noqa: E402
from anatomy.ops import bbw, cage  # noqa: E402

RADIUS = 0.05
BONES = [
    {"id": "upper", "parent": None, "head": [0, 0, -0.3], "tail": [0, 0, 0], "radius": RADIUS},
    {"id": "fore", "parent": "upper", "head": [0, 0, 0], "tail": [0, 0, 0.3], "radius": RADIUS},
]


def arm():
    mesh = trimesh.creation.capsule(height=0.6, radius=RADIUS, count=[24, 24])
    v, f = trimesh.remesh.subdivide_to_size(mesh.vertices, mesh.faces, max_edge=0.01)
    return np.asarray(v, np.float64), np.asarray(f, np.int64)


def dense(folder, name, n, slots, bones):
    joints = np.fromfile(folder / f"{name}.joint.u16", "<u2").reshape(n, slots)
    weights = np.fromfile(folder / f"{name}.weight.f32", "<f4").reshape(n, slots)
    out = np.zeros((n, bones))
    np.add.at(out, (np.repeat(np.arange(n), slots), joints.reshape(-1)), weights.reshape(-1))
    return out, weights


def test_bbw_partitions_unity_and_crosses_over_at_the_joint(tmp_path):
    vertices, faces = arm()
    save_glb(tmp_path / "surface.glb", vertices, faces)
    cage.run(Job("c", "cage", {"bones": BONES, "targetTets": 3000}, ["surface.glb"], tmp_path))
    job = Job("w", "bbw", {"bones": BONES, "slots": 4}, ["surface.glb", "cage.npz"], tmp_path)
    result = bbw.run(job)
    assert job.outputs == ["bbw.joint.u16", "bbw.weight.f32"]
    assert result["slots"] == 4 and result["maxInfluences"] <= 2 and result["partitionError"] < 1e-5
    assert result["joints"] == {"file": "bbw.joint.u16", "dtype": "u16", "shape": [len(vertices), 4]}

    w, raw = dense(tmp_path, "bbw", len(vertices), 4, 2)
    np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1e-5)
    assert (np.diff(raw, axis=1) <= 0).all()  # rows sorted by weight
    z = vertices[:, 2]
    assert (w[z > 0.25, 1] > 0.9).all() and (w[z < -0.25, 0] > 0.9).all()
    assert w[(z > -0.15) & (z < -0.05), 1].mean() < 0.5 < w[(z > 0.05) & (z < 0.15), 1].mean()
    joint = np.abs(z) < 0.02
    assert 0.2 < w[joint, 1].mean() < 0.8


def test_rejects_a_cage_built_for_other_bones(tmp_path):
    vertices, faces = arm()
    save_glb(tmp_path / "surface.glb", vertices, faces)
    cage.run(Job("c", "cage", {"bones": BONES, "targetTets": 3000}, ["surface.glb"], tmp_path))
    renamed = [dict(BONES[0], id="humerus"), dict(BONES[1], parent="humerus")]
    with pytest.raises(ValueError, match="other bones"):
        bbw.run(Job("w", "bbw", {"bones": renamed}, ["surface.glb", "cage.npz"], tmp_path))
