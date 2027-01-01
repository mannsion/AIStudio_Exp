"""The plan_motion op (anatomy/ops/plan_motion.py): one job makes a clip per motion from a build's skeleton.json with the ranges
of its flexibility card, each clip a balanced `aistudio.body-clip/1` with its tracks inside the card's ranges, and the report;
bad clip lists are refused. A synthetic skeleton; no plan is grown."""

import json

import numpy as np
import pytest

pytest.importorskip("scipy")

from anatomy.job import Job  # noqa: E402
from anatomy.ops import plan_motion  # noqa: E402
from anatomy.plan import gait  # noqa: E402

H = 1700.0


def skeleton() -> dict:
    """Joint centres (mm, the anatomy frame) at Winter's proportions and the DOFs gait.AXES gives, both sides mirrored."""
    hip_y, knee_y, ankle_y, shoulder_y = 0.53 * H, 0.285 * H, 0.039 * H, 0.818 * H
    joints = {}
    for side, sx in (("L", 1.0), ("R", -1.0)):
        for base, centre in (("hip", (0.054 * H, hip_y, 0.0)), ("knee", (0.054 * H, knee_y, 0.0)), ("ankle", (0.054 * H, ankle_y, 0.0)),
                             ("glenohumeral", (0.1295 * H, shoulder_y, 0.0)), ("humeroulnar", (0.1295 * H, shoulder_y - 0.186 * H, 0.0)),
                             ("wrist", (0.1295 * H, shoulder_y - 0.332 * H, 0.0))):
            dofs = [{"name": d, "axis": axis, "sign": sign} for d, axis, sign in gait.AXES.get(base, [])]
            joints[f"{base}_{side}"] = {"center": [sx * centre[0], centre[1], centre[2]], "dofs": dofs}
    return {"plan": "human", "statureMm": H, "joints": joints}


def card() -> dict:
    rows = []
    for key in gait.joint_keys([]):
        joint, dof = key.rsplit(".", 1)
        lo, hi = {"knee": (0.0, 140.0), "ankle": (-45.0, 25.0), "humeroulnar": (0.0, 145.0)}.get(joint.rsplit("_", 1)[0], (-30.0, 120.0))
        if dof in ("abduction", "rotation"):
            lo, hi = -40.0, 40.0
        rows.append({"joint": joint, "dof": dof, "lo": lo, "hi": hi, "unit": "deg"})
    return {"flexibility": {"dofs": rows}}


def job(tmp_path, clips) -> Job:
    (tmp_path / "skeleton.json").write_text(json.dumps(skeleton()))
    (tmp_path / "measurements.json").write_text(json.dumps(card()))
    return Job("m", "plan_motion", {"plan": "human", "dials": {}, "seed": 0, "clips": clips}, ["skeleton.json", "measurements.json"], tmp_path)


WALK = {"motion": "walk", "frequency": 1.0, "amplitude": 0.78, "seconds": 2.0, "fps": 30.0}
IDLE = {"motion": "idle", "frequency": 0.25, "amplitude": 2.0, "seconds": 2.0, "fps": 30.0}


def test_one_job_makes_a_balanced_clip_per_motion(tmp_path):
    j = job(tmp_path, [WALK, IDLE])
    out = plan_motion.run(j)
    assert [c["motion"] for c in out["clips"]] == ["walk", "idle"]
    for c in out["clips"]:
        assert c["frames"] == 60 and c["fps"] == 30.0 and c["balanced"] and c["minMarginMm"] > 0.0
        doc = json.loads((tmp_path / plan_motion.clip_name(c["motion"])).read_text())
        assert doc["schema"] == gait.SCHEMA and doc["frameCount"] == 60 and doc["plan"] == "human"
        rng = gait.ranges(card()["flexibility"]["dofs"])
        for key, values in doc["tracks"].items():
            lo, hi = rng[key]
            assert len(values) == 60 and min(values) >= lo - 1e-6 and max(values) <= hi + 1e-6
        planted = [f for f in doc["frames"] if f["support"]["feet"]]
        assert planted and all(set(f["support"]["pins"]) == set(f["support"]["feet"]) for f in planted)
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["ranges"] == "flexibility card" and [r["motion"] for r in report["clips"]] == ["walk", "idle"]
    assert set(j.outputs) == {"clip.walk.json", "clip.idle.json", "report.json"}


def test_the_skeleton_sets_the_lengths():
    body = plan_motion.body_of(skeleton())
    assert body.stature == H
    assert abs(body.thigh - (0.53 - 0.285) * H) < 1e-6 and abs(body.hip_half - 0.054 * H) < 1e-6
    assert np.allclose(body.origin, (0.0, 0.53 * H, 0.0))


@pytest.mark.parametrize("clips, words", [
    ([], "1 to 8"),
    ([WALK, WALK], "Each motion once"),
    ([{**WALK, "motion": "dance"}], "motion must be one of"),
    ([{**WALK, "amplitude": 0.05}], "amplitude must be from 0.1"),
    ([{**WALK, "fps": 0}], "fps must be a number"),
])
def test_bad_clip_lists_are_refused(tmp_path, clips, words):
    with pytest.raises(ValueError, match=words):
        plan_motion.run(job(tmp_path, clips))


def test_blends_make_a_clip_from_one_motion_to_another(tmp_path):
    j = job(tmp_path, [WALK, IDLE])
    j.params["blends"] = [{"from": "walk", "to": "idle", "seconds": 2.0}]
    out = plan_motion.run(j)
    assert out["blends"][0]["from"] == "walk" and out["blends"][0]["frames"] == 60
    doc = json.loads((tmp_path / plan_motion.blend_name("walk", "idle")).read_text())
    assert doc["motion"] == "walk_to_idle" and doc["blend"] == {"from": "walk", "to": "idle"} and doc["plan"] == "human"
    assert "clip.walk_to_idle.json" in j.outputs


@pytest.mark.parametrize("blends, words", [
    ([{"from": "walk", "to": "run", "seconds": 2.0}], "from one motion of the job's clips"),
    ([{"from": "walk", "to": "walk", "seconds": 2.0}], "from one motion of the job's clips"),
    ([{"from": "walk", "to": "idle", "seconds": 0.0}], "seconds must be a number"),
    ([{"from": "walk", "to": "idle", "seconds": 1.0}] * 2, "Each blend once"),
])
def test_bad_blends_are_refused(tmp_path, blends, words):
    j = job(tmp_path, [WALK, IDLE])
    j.params["blends"] = blends
    with pytest.raises(ValueError, match=words):
        plan_motion.run(j)


def test_fatigue_and_a_push_are_read(tmp_path):
    clips = [{**WALK, "seconds": 4.0, "fatigue": 1.0, "push": {"frame": 60, "impulse": 300.0}}]
    out = plan_motion.run(job(tmp_path, clips))["clips"][0]
    assert out["strideTimeS"] > 1.1 and out["push"]["stepRequired"] and out["push"]["frame"] == 60
    tired = gait.fatigue_gains(1.0).as_dict()
    again = plan_motion.run(job(tmp_path, [{**WALK, "fatigueProfile": tired}]))["clips"][0]
    assert abs(again["strideTimeS"] - out["strideTimeS"]) < 1e-9


@pytest.mark.parametrize("extra, words", [
    ({"fatigue": 0.5, "fatigueProfile": {}}, "not both"),
    ({"fatigue": 2.0}, "fatigue must be a number"),
    ({"fatigueProfile": {"wobble": 1.0}}, "no wobble"),
    ({"push": {"frame": 5000, "impulse": 10.0}}, "whole frame"),
    ({"push": {"frame": 3, "impulse": 900.0}}, "impulse must be a number"),
])
def test_bad_fatigue_and_pushes_are_refused(tmp_path, extra, words):
    with pytest.raises(ValueError, match=words):
        plan_motion.run(job(tmp_path, [{**WALK, **extra}]))
