"""Pose correctives (anatomy/plan/correctives.py, the `flesh_correctives` op): a two-bone cylinder bent at its knee, simulated by a
stub that adds a known rest-space corrective driven to 1 at 90° flexion, is recovered within 1 mm; the pose sampler stays in its
ranges and is seeded; inverse skinning round-trips; the op writes baked.glb with the rig's corrective names, correctives.npz and
the ML Deformer data. Temporary folders only."""

import json

import numpy as np
import pytest

from anatomy import gltf_rig
from anatomy.plan import correctives as corr

KNEE_Y = 0.2
LIMITS = {"knee": {"flexion": [0.0, 135.0]}}


def cylinder(rings=41, segments=24, radius=0.04, length=0.4):
    """A tube along Y (y from 0 to `length`, metres): vertices and triangles."""
    y = np.linspace(0.0, length, rings)
    a = np.linspace(0.0, 2 * np.pi, segments, endpoint=False)
    V = np.stack([np.repeat(np.cos(a)[None] * radius, rings, 0), np.repeat(y[:, None], segments, 1),
                  np.repeat(np.sin(a)[None] * radius, rings, 0)], -1).reshape(-1, 3)
    F = []
    for r in range(rings - 1):
        for s in range(segments):
            i, j = r * segments + s, r * segments + (s + 1) % segments
            F += [[i, j, i + segments], [j, j + segments, i + segments]]
    return V, np.asarray(F, np.int64)


def knee_weights(V):
    """The knee's share: 0 above the joint's band, 1 below it, linear across ±3 cm."""
    return np.clip((KNEE_Y + 0.03 - V[:, 1]) / 0.06, 0.0, 1.0)


def bind_frames():
    hip, knee = np.eye(4), np.eye(4)
    hip[:3, 3] = [0.0, 0.4, 0.0]
    knee[:3, 3] = [0.0, KNEE_Y, 0.0]
    return np.stack([hip, knee])


def make_rig():
    V, F = cylinder()
    t = knee_weights(V)
    joints = np.zeros((len(V), 8), np.int64)
    weights = np.zeros((len(V), 8))
    joints[:, 1] = 1
    weights[:, 0], weights[:, 1] = 1 - t, t
    bind = bind_frames()
    return gltf_rig.Rig(positions=V, normals=None, uvs=None, faces=F, joints=joints, weights=weights, names=["hip", "knee"],
                        parents=np.array([-1, 0]), nodes=[0, 1], translation=np.array([[0, 0.4, 0], [0, KNEE_Y - 0.4, 0]]),
                        rotation=np.array([[0, 0, 0, 1.0], [0, 0, 0, 1.0]]), scale=np.ones((2, 3)),
                        inverse_bind=np.linalg.inv(bind), bind=bind[:, :3, 3], images=[])


def skeleton_json():
    frame = np.eye(4)
    frame[:3, 3] = [0.0, KNEE_Y * 1000.0, 0.0]
    return {"schema": "aistudio.body-skeleton/1", "sex": "F", "joints": {
        "knee": {"frame": frame.tolist(), "type": "hinge", "parent": "thigh", "child": "shin",
                 "dofs": [{"name": "flexion", "axis": "Z", "sign": 1, "norm": {"both": [0, 135]}}]}}}


def known_shape(V):
    """4 mm pushed out radially around the knee, fading over 6 cm (rest space, metres)."""
    radial = V * np.array([1.0, 0.0, 1.0])
    radial /= np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-12)
    fall = np.clip(1.0 - np.abs(V[:, 1] - KNEE_Y) / 0.06, 0.0, 1.0)
    return 0.004 * fall[:, None] * radial


def stub_simulate(rig, dofs, shape):
    """Plain skinning plus the known corrective at clamp(θ / 90, 0, 1), skinned with the pose."""
    def simulate(body, skeleton, layers, pose, engine, *, device=None):
        theta = float(pose.get("knee", {}).get("flexion", 0.0))
        G = corr.transforms(rig, dofs, np.array([theta]))
        skinned, blend = corr.skin(rig, G)
        c = np.clip(theta / 90.0, 0.0, 1.0) * shape
        return skinned + np.einsum("nij,nj->ni", blend, c), {"penetrationMm": 0.0}
    return simulate


def test_anchors_split_the_range():
    assert corr.anchors(0, 135) == [135, 90, 45]
    assert corr.anchors(-30, 145) == [145, 95, 50, -30, -20, -10]
    assert corr.anchors(-2, 3) == []


def test_dofs_read_skeleton_frames_and_limits():
    rig = make_rig()
    dofs = corr.joint_dofs(rig, skeleton_json(), LIMITS)
    assert [(d.joint, d.dof, d.lo, d.hi) for d in dofs] == [("knee", "flexion", 0.0, 135.0)]
    M = dofs[0].turn(90.0)
    pivot = np.array([0.0, KNEE_Y, 0.0])
    assert np.allclose(M[:3, :3] @ pivot + M[:3, 3], pivot)
    assert np.allclose(M[:3, :3] @ [0.0, -1.0, 0.0], [1.0, 0.0, 0.0])  # the shin swings about +Z


def test_poses_are_seeded_stratified_and_in_range():
    rig = make_rig()
    dofs = corr.joint_dofs(rig, skeleton_json(), LIMITS)
    a = corr.sample_poses(dofs, 12, seed=7)
    assert a.shape == (12, 1)
    assert np.array_equal(a, corr.sample_poses(dofs, 12, seed=7))
    assert not np.array_equal(a, corr.sample_poses(dofs, 12, seed=8))
    assert {135.0, 90.0, 45.0} <= set(a[:3, 0].tolist())
    assert (a >= 0).all() and (a <= 135).all()


def test_inverse_skinning_round_trips():
    rig = make_rig()
    dofs = corr.joint_dofs(rig, skeleton_json(), LIMITS)
    G = corr.transforms(rig, dofs, np.array([70.0]))
    skinned, blend = corr.skin(rig, G)
    c = np.random.default_rng(0).normal(0, 0.002, rig.positions.shape)
    target = corr.skin(rig, G)[0] + np.einsum("nij,nj->ni", blend, c)
    assert np.allclose(corr.to_rest(blend, target, skinned), c, atol=1e-9)


def test_known_corrective_at_90_is_recovered_within_1mm():
    rig = make_rig()
    dofs = corr.joint_dofs(rig, skeleton_json(), LIMITS)
    shape = known_shape(rig.positions)
    simulate = stub_simulate(rig, dofs, shape)
    angles = corr.sample_poses(dofs, 10, seed=3)
    deltas = np.zeros((len(angles), rig.vertex_count, 3), np.float32)
    for p, row in enumerate(angles):
        G = corr.transforms(rig, dofs, row)
        skinned, blend = corr.skin(rig, G)
        vertices, _ = simulate("body.glb", "skeleton.json", "layers.glb", corr.pose_of(dofs, row), "xpbd")
        deltas[p] = corr.to_rest(blend, vertices, skinned)
    result = corr.fit(angles, deltas, dofs, corr.masks(rig, dofs))
    assert "knee.flexion@90" in result.names
    k = result.names.index("knee.flexion@90")
    recovered = np.zeros_like(shape)
    recovered[result.index[k]] = result.deltas[k]
    assert np.linalg.norm(recovered - shape, axis=1).max() * 1000.0 < 1.0
    for other, values in zip(result.names, result.deltas):
        if other != "knee.flexion@90":
            assert np.linalg.norm(values, axis=1).max() * 1000.0 < 1.0
    assert result.error_mm < 1.0
    for theta in (30.0, 90.0, 120.0):
        played = corr.play(result, np.array([theta]), rig.vertex_count)
        assert np.linalg.norm(played - min(theta / 90.0, 1.0) * shape, axis=1).max() * 1000.0 < 1.0


def test_op_writes_baked_glb_correctives_and_ml_deformer(tmp_path, monkeypatch):
    pytest.importorskip("pygltflib")
    pytest.importorskip("torch")
    from anatomy.job import Job
    from anatomy.ops import flesh_correctives
    from anatomy.plan.body_glb import write_body_glb

    monkeypatch.setenv("ANATOMY_DATA", str(tmp_path / "data"))
    V, F = cylinder()
    t = knee_weights(V)
    bind = bind_frames()
    bind[:, :3, 3] *= 1000.0
    write_body_glb(tmp_path / "body.glb", V * 1000.0, F, np.zeros((len(F), 3, 2)), np.full(len(F), 1001), ["hip", "knee"],
                   [-1, 0], bind, np.stack([1 - t, t], 1), np.tile([0, 1], (len(V), 1)), {"limits": LIMITS})
    (tmp_path / "skeleton.json").write_text(json.dumps(skeleton_json()))
    (tmp_path / "muscles.json").write_text("{}")
    (tmp_path / "layers.glb").write_bytes(b"")
    rig = gltf_rig.read_rig(tmp_path / "body.glb")
    dofs = corr.joint_dofs(rig, skeleton_json(), LIMITS)
    monkeypatch.setattr(flesh_correctives, "simulator", lambda: stub_simulate(rig, dofs, known_shape(rig.positions)))

    params = {"body": "body.glb", "skeleton": "skeleton.json", "muscles": "muscles.json", "layers": "layers.glb", "poses": 8,
              "engine": "xpbd", "mlDeformer": True, "states": [], "seed": 1}
    shown = []
    job = Job("j", "flesh_correctives", params, ["body.glb", "skeleton.json", "muscles.json", "layers.glb"], tmp_path,
              publish=shown.append)
    result = flesh_correctives.run(job)
    assert result["poses"] == 8 and result["correctives"] >= 1 and result["errorMm"] < 1.0 and result["states"] == []
    assert {"baked.glb", "correctives.npz", "ml_deformer.npz", "ml_poses.json"} <= set(job.outputs)

    gltf, _ = gltf_rig.load_gltf(tmp_path / "baked.glb")
    names = gltf.meshes[0].extras["targetNames"]
    assert "knee.flexion@90" in names
    assert all(len(p.targets) == len(names) for p in gltf.meshes[0].primitives)

    with np.load(tmp_path / "correctives.npz") as data:
        assert "knee.flexion@90" in [str(n) for n in data["names"]]
        assert data["offsets"][-1] == len(data["index"]) == len(data["deltas"])
    with np.load(tmp_path / "ml_deformer.npz") as data:
        assert data["poses"].shape == (8, 2, 4) and data["positions"].shape == (8, len(V), 3)
        angles = data["angles"][:, 0]
        p = int(np.flatnonzero(np.isclose(angles, 90.0))[0])
        assert np.allclose(np.abs(data["poses"][p, 1]), [0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4)], atol=1e-5)

    poses = json.loads((tmp_path / "ml_poses.json").read_text())
    assert poses["schema"] == "aistudio.ml-poses/1" and poses["frames"] == 8
    assert all(len(track) == 8 for track in poses["tracks"].values()) and any(k.startswith("knee.") for k in poses["tracks"])

    live = [s for s in shown if "live" in s]
    assert live[-1]["live"]["parts"] == 8
    assert any(n["id"] == "correctiveErrorMm" and n["on"] == "flesh" for n in live[-1]["numbers"])
