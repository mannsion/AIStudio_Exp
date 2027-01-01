"""The plan_kinetics op (anatomy/ops/plan_kinetics.py): a clip from plan_motion, a skeleton and a strand of muscles.json make
kinetics.json and its summary; the fatigue profile it returns is a profile plan_motion takes; bad params are refused."""

import json

import numpy as np
import pytest

pytest.importorskip("scipy")

from anatomy.job import Job  # noqa: E402
from anatomy.ops import plan_kinetics, plan_motion  # noqa: E402
from test_plan_motion_op import WALK, card, skeleton  # noqa: E402


def muscles() -> dict:
    """A strand down the front of the left thigh, across the hip and the knee."""
    sk = skeleton()["joints"]
    hip, knee = np.array(sk["hip_L"]["center"]), np.array(sk["knee_L"]["center"])
    pts = [hip + (knee - hip) * u + np.array([0.0, 0.0, 40.0]) for u in np.linspace(-0.3, 1.3, 9)]
    return {"schema": "aistudio.body-muscles/1", "muscles": [{"id": "rectus", "side": "L", "strands": [
        {"head": "a", "points": np.round(pts, 2).tolist(), "radiusMm": [18.0] * 9, "restLengthMm": 500.0}]}]}


def made(tmp_path) -> Job:
    (tmp_path / "skeleton.json").write_text(json.dumps(skeleton()))
    (tmp_path / "measurements.json").write_text(json.dumps(card()))
    mj = Job("m", "plan_motion", {"plan": "human", "dials": {}, "seed": 0, "clips": [{**WALK, "seconds": 2.0}]}, ["skeleton.json", "measurements.json"], tmp_path)
    plan_motion.run(mj)
    (tmp_path / "clip.json").write_text((tmp_path / "clip.walk.json").read_text())
    (tmp_path / "muscles.json").write_text(json.dumps(muscles()))
    return Job("k", "plan_kinetics", {"sex": "female", "massKg": 62.0}, ["clip.json", "skeleton.json", "muscles.json", "measurements.json"], tmp_path)


def test_a_clip_makes_kinetics_and_a_summary(tmp_path):
    j = made(tmp_path)
    out = plan_kinetics.run(j)
    doc = json.loads((tmp_path / "kinetics.json").read_text())
    assert doc["schema"] == "aistudio.body-kinetics/1" and doc["frameCount"] == out["frames"] == 60 and doc["sex"] == "female"
    assert doc["muscles"] == ["rectus.a#0"] and out["muscles"] == 1
    f = doc["frames"][30]
    assert set(f["torques"]) == set(doc["joints"]) == set(f["powers"]) and len(f["activations"]) == 1
    assert 0.0 <= min(x["activations"][0] for x in doc["frames"]) and max(x["activations"][0] for x in doc["frames"]) <= 1.0
    assert out["grfBodyWeight"]["peak"] > 0.9 and out["peakTorqueNm"]["knee_L"] > 0.0
    assert all(0.0 <= v <= 1.0 for v in out["fatigueEnd"].values())
    assert j.outputs == ["kinetics.json"]
    # the profile is one plan_motion takes
    got = plan_motion.run(Job("m2", "plan_motion", {"plan": "human", "dials": {}, "seed": 0, "clips": [{**WALK, "fatigueProfile": out["fatigueProfile"]}]},
                              ["skeleton.json", "measurements.json"], tmp_path))
    assert got["clips"][0]["strideTimeS"] >= 1.0


def test_muscles_are_optional(tmp_path):
    j = made(tmp_path)
    j.inputs.remove("muscles.json")
    out = plan_kinetics.run(j)
    assert out["muscles"] == 0 and out["peakActivation"] is None


@pytest.mark.parametrize("params, words", [
    ({"sex": "other", "massKg": 60}, "sex must be"),
    ({"sex": "male", "massKg": 5}, "massKg must be"),
    ({"sex": "male"}, "massKg must be"),
])
def test_bad_params_are_refused(tmp_path, params, words):
    j = made(tmp_path)
    j.params = params
    with pytest.raises(ValueError, match=words):
        plan_kinetics.run(j)
