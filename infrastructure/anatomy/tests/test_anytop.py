"""AnyTop on our skeleton: a humanoid's joints go into AnyTop's BVH-order arrays and come back where they were (order, placement,
the rest pose recovered from its own motion features); the topology matrices match AnyTop's; finger chains are left out first
when a skeleton is too big, and a skeleton still too big is refused before any model loads. The model test runs only where the
weights, AnyTop's code and torch are present."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from anatomy import skeletons  # noqa: E402
from anatomy.job import Job  # noqa: E402
from anatomy.ops import anytop  # noqa: E402

DIGITS = ["thumb", "index", "middle", "ring", "pinky"]


def joint(id_, parent, head):
    return {"id": id_, "parent": parent, "position": list(head), "bone": {"head": list(head), "tail": list(head), "radius": 0.03}}


def humanoid(fingers=True, facing=0.0):
    """A standing humanoid in metres, +Y up, facing +Z turned by `facing` radians about +Y; listed children first."""
    body = [
        ("hips", None, (0, 0.95, 0)), ("spine.1", "hips", (0, 1.05, 0)), ("spine.2", "spine.1", (0, 1.18, 0)),
        ("spine.3", "spine.2", (0, 1.32, 0)), ("neck", "spine.3", (0, 1.48, 0)), ("head", "neck", (0, 1.58, 0.01)),
        ("jaw", "head", (0, 1.55, 0.06)),
    ]
    for s, x in (("l", 1.0), ("r", -1.0)):
        body += [
            (f"clavicle.{s}", "spine.3", (0.03 * x, 1.42, 0.02)), (f"shoulder.{s}", f"clavicle.{s}", (0.18 * x, 1.42, 0)),
            (f"elbow.{s}", f"shoulder.{s}", (0.45 * x, 1.42, 0)), (f"wrist.{s}", f"elbow.{s}", (0.70 * x, 1.42, 0)),
            (f"hip.{s}", "hips", (0.1 * x, 0.92, 0)), (f"knee.{s}", f"hip.{s}", (0.1 * x, 0.5, 0.01)),
            (f"ankle.{s}", f"knee.{s}", (0.1 * x, 0.08, 0)), (f"toes.{s}", f"ankle.{s}", (0.1 * x, 0.02, 0.13)),
        ]
        if fingers:
            for d, name in enumerate(DIGITS):
                for k in range(1, 4):
                    parent = f"wrist.{s}" if k == 1 else f"{name}.{k - 1}.{s}"
                    body.append((f"{name}.{k}.{s}", parent, ((0.72 + 0.03 * k) * x, 1.42, 0.04 - 0.02 * d)))
    c, s_ = np.cos(facing), np.sin(facing)
    turn = np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]])
    joints = [joint(i, p, turn @ np.asarray(h, float) + np.array([0.4, 0.0, -0.2])) for i, p, h in body]
    return {"version": 1, "mesh": "body.glb", "joints": list(reversed(joints)), "flags": []}


def heads(data):
    return {j["id"]: np.asarray(j["bone"]["head"], float) for j in data["joints"]}


def test_round_trip_ours_to_anytop_and_back():
    data = humanoid(facing=0.7)
    skeleton = skeletons.from_rig(data)
    assert len(skeleton.ids) == len(data["joints"]) == 53 and skeleton.dropped == []
    assert skeleton.ids[0] == "hips" and skeleton.parents[0] == -1
    assert all(skeleton.parents[k] < k for k in range(1, len(skeleton.ids)))
    assert skeleton.names[skeleton.ids.index("elbow.l")] == "Left Forearm"
    assert skeleton.names[skeleton.ids.index("index.2.r")] == "Right Index Finger"
    assert skeleton.names[skeleton.ids.index("spine.2")] == "Spine"
    assert {skeleton.ids[k] for k in skeleton.feet} == {"ankle.l", "ankle.r", "toes.l", "toes.r"}
    # AnyTop's frame: facing +Z (the toes ahead of the ankles), the root over the origin, on the ground, mean bone = HML's.
    rest = skeleton.rest
    assert rest[skeleton.ids.index("toes.l"), 2] > rest[skeleton.ids.index("ankle.l"), 2] + 0.05
    assert rest[skeleton.ids.index("hip.r"), 0] < 0 < rest[skeleton.ids.index("hip.l"), 0]
    assert np.allclose(rest[0, [0, 2]], 0) and abs(rest[:, 1].min()) < 1e-12
    bones = np.linalg.norm(skeleton.offsets[1:], axis=1)
    assert abs(bones.mean() - skeletons.HML_AVG_BONELEN) < 1e-9
    # Back: the rest features recover the rest pose, which maps onto our heads exactly.
    features = np.repeat(skeletons.rest_features(skeleton)[None], 5, axis=0)
    recovered = skeletons.recover_positions(features)
    assert recovered.shape == (5, 53, 3) and np.allclose(recovered, rest[None], atol=1e-9)
    ours = skeletons.to_ours(skeleton, recovered[0])
    original = heads(data)
    assert np.allclose(ours, np.stack([original[j] for j in skeleton.ids]), atol=1e-9)
    assert np.allclose(skeletons.to_anytop(skeleton, ours), rest, atol=1e-9)
    # Features: 6D identity, a foot on the ground in contact, nothing moving.
    assert np.allclose(features[0, :, 3:9], [1, 0, 0, 0, 1, 0]) and np.all(features[0, :, 9:12] == 0)
    assert features[0, skeleton.ids.index("toes.l"), 12] == 1 and features[0, skeleton.ids.index("hips"), 12] == 0


def test_recovery_walks_the_root_with_its_velocity():
    skeleton = skeletons.from_rig(humanoid(fingers=False))
    features = np.repeat(skeletons.rest_features(skeleton)[None], 4, axis=0)
    features[:, 0, 9:12] = [0.0, 0.0, 0.1]  # forward 0.1 per frame in the root's frame
    positions = skeletons.recover_positions(features)
    assert np.allclose(positions[:, 0, 2], [0.0, 0.1, 0.2, 0.3])
    assert np.allclose(positions[3] - positions[0], [0, 0, 0.3])


def test_relations_match_anytop():
    parents = np.array([-1, 0, 1, 0, 3, 3])
    edge, dist = skeletons.relations(parents)
    assert edge[0, 1] == 2 and edge[1, 0] == 1 and edge[1, 3] == 3 and edge[4, 5] == 3 and edge[2, 4] == 4
    assert edge[2, 2] == 5 and edge[0, 0] == 0 and edge[3, 3] == 0
    assert dist[2, 4] == 4 and dist[4, 5] == 2 and dist[0, 2] == 2 and np.allclose(dist, dist.T)
    chain = np.arange(9) - 1
    assert skeletons.relations(chain)[1][0, 8] == skeletons.MAX_PATH_LEN


def test_finger_chains_go_first_when_too_many_joints():
    data = humanoid()
    skeleton = skeletons.from_rig(data, max_joints=40)
    assert len(skeleton.ids) == 23 and len(skeleton.dropped) == 30
    assert all(skeletons.is_digit(j) for j in skeleton.dropped) and not any(skeletons.is_digit(j) for j in skeleton.ids)
    with pytest.raises(ValueError, match="53 joints \\(23 without the finger chains\\); AnyTop takes at most 20"):
        skeletons.from_rig(data, max_joints=20)


def test_the_op_refuses_a_skeleton_anytop_cannot_take(tmp_path):
    chain = [joint("root", None, (0, 1.0, 0))] + [joint(f"tail.{k}", "root" if k == 1 else f"tail.{k - 1}", (0, 1.0, -0.01 * k))
                                                   for k in range(1, 150)]
    (tmp_path / "joints.json").write_text(json.dumps({"version": 1, "mesh": "body.glb", "joints": chain, "flags": []}))
    job = Job("j", "anytop", {"seed": 1}, ["joints.json"], tmp_path)
    with pytest.raises(ValueError, match="150 joints; AnyTop takes at most 143"):
        anytop.run(job)
    with pytest.raises(ValueError, match="frames"):
        anytop.run(Job("j", "anytop", {"seed": 1, "frames": 241}, ["joints.json"], tmp_path))
    with pytest.raises(ValueError, match="seed"):
        anytop.run(Job("j", "anytop", {}, ["joints.json"], tmp_path))


def test_normalisation_pools_the_family():
    def entry(scale):
        std = np.full((6, 13), scale)
        std[:, 12] = 1.0
        std[4:, 12] = 0.4 * scale
        mean = np.zeros((6, 13))
        mean[4:, 12] = 0.5
        mean[0, 11] = 0.02 * scale
        return {"std": std, "mean": mean}

    pooled = anytop.pool({"Ostrich": entry(1.0), "Chicken": entry(2.0), "Trex": entry(3.0), "Cat": entry(100.0)},
                         anytop.FAMILIES["bipeds"].members)
    assert pooled.position == 2.0 and pooled.foot == pytest.approx(0.8) and pooled.foot_mean == 0.5
    assert pooled.root_velocity_mean == (0.0, 0.0, pytest.approx(0.04))
    skeleton = skeletons.from_rig(humanoid(fingers=False))
    mean, std = anytop.normalisation(skeleton, pooled)
    toe, hips = skeleton.ids.index("toes.l"), 0
    assert std[toe, 12] == pytest.approx(0.8) and std[hips, 12] == 1.0 and mean[toe, 12] == 0.5
    assert np.allclose(mean[:, 0:3], skeletons.rest_features(skeleton)[:, 0:3]) and mean[0, 11] == pytest.approx(0.04)
    with pytest.raises(ValueError, match="none of the family"):
        anytop.pool({"Cat": entry(1.0)}, anytop.FAMILIES["bipeds"].members)


def _ready():
    family = anytop.FAMILIES["bipeds"]
    need = [Path(anytop.MODELS) / p for p in (family.path, anytop.COND, anytop.T5)] + [Path(anytop.CODE) / "model" / "anytop.py"]
    return all(p.exists() for p in need)


@pytest.mark.skipif(not _ready(), reason="AnyTop's weights, cond.npy, t5-base or code are not here")
def test_anytop_samples_motion_on_our_skeleton(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    data = humanoid()
    results = []
    for run in range(2):
        folder = tmp_path / f"run{run}"
        folder.mkdir()
        (folder / "joints.json").write_text(json.dumps(data))
        job = Job("j", "anytop", {"seed": 7, "frames": 20, "samples": 2}, ["joints.json"], folder)
        result = anytop.run(job)
        assert result["fps"] == 20 and result["frames"] == 20 and result["samples"] == 2 and len(result["joints"]) == 53
        assert result["files"] == ["motion-1.f32", "motion-2.f32"] and job.outputs == result["files"]
        motion = np.fromfile(folder / "motion-1.f32", dtype="<f4").reshape(20, 53, 3)
        assert np.all(np.isfinite(motion))
        results.append(motion)
    assert np.array_equal(results[0], results[1])  # the seed decides the sample
