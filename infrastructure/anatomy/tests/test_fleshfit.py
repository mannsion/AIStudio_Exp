import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

pytest.importorskip("scipy")
pytest.importorskip("trimesh")

from anatomy import flesh  # noqa: E402
from anatomy.job import Job  # noqa: E402
from anatomy.mesh import save_glb  # noqa: E402
from anatomy.ops import fleshfit  # noqa: E402

"""Flesh-fit on synthetic linear-blend-skinning data: a three-bone chain, random poses and known sparse weights. The fit gives
back the generating weights (non-negative, summing to 1, within the slot cap) and a residual of nothing."""

BONES = [
    {"id": "a", "parent": "", "head": [0, 0, 0], "tail": [1, 0, 0], "radius": 0.1},
    {"id": "b", "parent": "a", "head": [1, 0, 0], "tail": [2, 0, 0], "radius": 0.1},
    {"id": "c", "parent": "b", "head": [2, 0, 0], "tail": [3, 0, 0], "radius": 0.1},
]


def random_quaternion(rng, max_angle):
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    angle = rng.uniform(-max_angle, max_angle)
    return [float(np.cos(angle / 2)), *(float(x) for x in np.sin(angle / 2) * axis)]


def synthetic(seed=0, vertices=60, poses=8):
    rng = np.random.default_rng(seed)
    rest = np.column_stack([rng.uniform(0, 3, vertices), rng.normal(scale=0.2, size=(vertices, 2))])
    dense = np.zeros((vertices, len(BONES)))
    for i in range(vertices):
        chosen = rng.choice(len(BONES), size=rng.integers(1, len(BONES) + 1), replace=False)
        dense[i, chosen] = rng.dirichlet(np.ones(len(chosen)))
    battery = [{"id": f"p{p}", "rotations": {b["id"]: random_quaternion(rng, np.radians(60)) for b in BONES}}
               for p in range(poses)]
    transforms = np.stack([flesh.pose_transforms(BONES, pose["rotations"]) for pose in battery])
    joints = np.tile(np.arange(len(BONES)), (vertices, 1))
    simulated = fleshfit.blend(rest, transforms, joints, dense)
    return rest, dense, battery, transforms, simulated


def densify(joints, weights, bones):
    dense = np.zeros((len(joints), bones))
    np.add.at(dense, (np.repeat(np.arange(len(joints)), joints.shape[1]), joints.ravel()), weights.ravel())
    return dense


def test_project_simplex():
    np.testing.assert_allclose(fleshfit.project_simplex(np.array([0.2, 0.3, 0.5])), [0.2, 0.3, 0.5])
    np.testing.assert_allclose(fleshfit.project_simplex(np.array([2.0, 0.0, -1.0])), [1.0, 0.0, 0.0])
    w = fleshfit.project_simplex(np.array([0.6, 0.6, -0.2]))
    np.testing.assert_allclose(w, [0.5, 0.5, 0.0])


def test_fit_recovers_the_generating_weights():
    rest, dense, _, transforms, simulated = synthetic()
    candidates = np.tile(np.arange(len(BONES)), (len(rest), 1))
    joints, weights = fleshfit.fit_weights(rest, simulated, transforms, candidates, slots=4)
    assert (weights >= 0).all()
    np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-9)
    np.testing.assert_allclose(densify(joints, weights, len(BONES)), dense, atol=1e-4)


def test_slot_cap_keeps_the_largest_influences():
    rest, _, _, transforms, _ = synthetic(seed=3, vertices=20)
    dense = np.tile([0.7, 0.25, 0.05], (len(rest), 1))
    simulated = fleshfit.blend(rest, transforms, np.tile(np.arange(3), (len(rest), 1)), dense)
    candidates = np.tile(np.arange(3), (len(rest), 1))
    joints, weights = fleshfit.fit_weights(rest, simulated, transforms, candidates, slots=2)
    assert ((weights > 0).sum(axis=1) <= 2).all()
    np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-9)
    assert (joints[:, 0] == 0).all() and (joints[:, 1] == 1).all()
    assert (weights[:, 0] > weights[:, 1]).all()


def test_op_writes_weights_and_residual(tmp_path):
    rest, dense, battery, _, simulated = synthetic(seed=7, vertices=45)
    faces = np.arange(len(rest)).reshape(-1, 3)
    save_glb(tmp_path / "surface.glb", rest, faces)
    simulated.astype("<f4").tofile(tmp_path / "passive.f32")
    progress = []
    job = Job("j", "fleshfit", {"bones": BONES, "poses": battery}, ["surface.glb", "passive.f32"], tmp_path,
              report=lambda stage, value, maximum: progress.append(stage))
    result = fleshfit.run(job)
    assert job.outputs == ["flesh.joint.u16", "flesh.weight.f32", "flesh.residual.f32"] and progress[-1] == "done"
    joints = np.fromfile(tmp_path / "flesh.joint.u16", dtype="<u2").reshape(len(rest), 4).astype(np.int64)
    weights = np.fromfile(tmp_path / "flesh.weight.f32", dtype="<f4").reshape(len(rest), 4)
    residual = np.fromfile(tmp_path / "flesh.residual.f32", dtype="<f4").reshape(len(battery), len(rest), 3)
    np.testing.assert_allclose(densify(joints, weights, len(BONES)), dense, atol=1e-3)
    assert result["rms"] < 1e-4 and np.abs(residual).max() < 1e-3
    assert result["maxInfluences"] <= 3 and result["partitionError"] < 1e-6


def test_op_rejects_a_passive_file_of_the_wrong_size(tmp_path):
    rest, _, battery, _, _ = synthetic(vertices=9)
    save_glb(tmp_path / "surface.glb", rest, np.arange(9).reshape(-1, 3))
    np.zeros(10, "<f4").tofile(tmp_path / "passive.f32")
    job = Job("j", "fleshfit", {"bones": BONES, "poses": battery}, ["surface.glb", "passive.f32"], tmp_path)
    with pytest.raises(ValueError, match="passive.f32 holds 10 values"):
        fleshfit.run(job)
