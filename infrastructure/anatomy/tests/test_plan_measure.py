"""Skeleton measurements: heights above the floor from landmarks and joint centres, norms and z, and warning rows for the
landmarks a plan does not have, on a pelvis-and-legs plan written to a temporary folder."""

import json

import pytest

torch = pytest.importorskip("torch")

from anatomy.plan import bones, field as F  # noqa: E402
from anatomy.plan.measure import NORMS, measure_skeleton  # noqa: E402
from anatomy.plan.resolve import resolve  # noqa: E402
from anatomy.plan.schema import load_plan  # noqa: E402
from anatomy.plan.skeleton import build_skeleton  # noqa: E402

D = torch.float64


@bones.generator("measure_test_rod")
def _rod(ctx):
    L = ctx.dim("max_length")
    tip = torch.stack([torch.zeros((), dtype=ctx.dtype), -L, torch.zeros((), dtype=ctx.dtype)])
    marks = {k: ctx.vec(*v) for k, v in (ctx.record.get("shape") or {}).get("landmarks", {}).items()}
    return bones.BoneShape(F.Capsule(torch.zeros(3, dtype=ctx.dtype), tip, 10.0), landmarks=marks)


def legs_plan(tmp_path):
    (tmp_path / "plan.json").write_text(json.dumps({
        "schema": "aistudio.bodyplan/1", "id": "legs", "sexes": ["F", "M"],
        "size": {"stature_mm": {"F": [1628.5, 64.2], "M": [1756.2, 68.6]}, "mass_kg": {"F": [67.8, 11], "M": [85.5, 14]}},
        "root": {"floor": 10, "top": "pelvis.vertex", "scalp": 5}, "closure": {"stature": True}}))
    (tmp_path / "bones.json").write_text(json.dumps({"records": [
        {"id": "pelvis", "class": "segment", "frame": "root",
         "anchors": {"acetabulum": {"pos": [85, 0, 0]}, "vertex": {"pos": [0, "760*closure.stature", 0]}}},
        {"id": "femur", "sides": ["L", "R"], "class": "long", "generator": "measure_test_rod", "frame": {"joint": "hip"},
         "dims": {"max_length": {"F": [420, 20], "M": [450, 20], "src": "test", "scale": "L"}},
         "shape": {"landmarks": {"greater_trochanter": [40, 15, 0], "lateral_epicondyle": [38, "-femur.max_length + 20", 0]}},
         "anchors": {"knee": {"pos": [0, "-femur.max_length", 0]}}},
        {"id": "tibia", "sides": ["L", "R"], "class": "long", "generator": "measure_test_rod", "frame": {"joint": "knee"},
         "dims": {"max_length": {"F": [380, 20], "M": [410, 20], "src": "test", "scale": "L"}},
         "shape": {"landmarks": {"tibiale": [-30, -8, 0]}},
         "anchors": {"heel": {"pos": [0, "-tibia.max_length", 0], "contact": True}}}]}))
    (tmp_path / "joints.json").write_text(json.dumps({"records": [
        {"id": "hip", "sides": ["L", "R"], "type": "ball", "parent": "pelvis", "child": "femur", "at": "acetabulum",
         "dofs": [{"name": "flexion", "axis": "X", "sign": -1}]},
        {"id": "knee", "sides": ["L", "R"], "type": "hinge", "parent": "femur", "child": "tibia", "at": "knee",
         "dofs": [{"name": "flexion", "axis": "X", "sign": 1}]}]}))
    return load_plan(tmp_path)


def test_heights_above_the_floor_with_norms_and_warning_rows(tmp_path):
    plan = legs_plan(tmp_path)
    res = resolve(plan, {"sex": "F", "stature": 1700})
    skel = build_skeleton(plan, res)
    made = bones.make_bones(plan, res, skel, dtype=D)
    doc = measure_skeleton(plan, res, skel, made)
    assert doc["schema"] == "aistudio.body-measurements/1" and doc["sex"] == "F"
    rows = {r["id"]: r for r in doc["skeleton"]["rows"]}
    tibia, femur = res.f("tibia.max_length"), res.f("femur.max_length")
    knee = 10 + tibia  # the heel contact sits on the 10 mm floor pad
    hip = knee + femur
    assert rows["stature"]["value_mm"] == pytest.approx(1700.0, abs=1e-6)
    assert rows["hip_centre_height"]["value_mm"] == pytest.approx(hip)
    assert rows["knee_centre_height"]["value_mm"] == pytest.approx(knee)
    assert rows["trochanterion_height"]["value_mm"] == pytest.approx(hip + 15)
    assert rows["lateral_femoral_epicondyle_height"]["value_mm"] == pytest.approx(knee + 20)
    assert rows["tibial_height"]["value_mm"] == pytest.approx(knee - 8)
    mean, sd = NORMS["trochanterion_height"][0]
    assert rows["trochanterion_height"]["z"] == pytest.approx((hip + 15 - mean) / sd)
    assert rows["stature"]["z"] == pytest.approx((1700 - 1628.5) / 64.2)
    # Winter rows: a fraction of this body's stature, no z
    assert rows["hip_centre_height"]["norm"]["mean"] == pytest.approx(0.530 * 1700) and rows["hip_centre_height"]["z"] is None
    assert rows["thigh_length"]["value_mm"] == pytest.approx(femur)
    assert rows["femur_length"]["value_mm"] == pytest.approx(femur)
    assert rows["hip_joint_width"]["value_mm"] == pytest.approx(170.0)
    # what the plan lacks is a warning row, not a failure
    for rid in ("acromial_height", "ankle_centre_height", "biacromial_breadth", "head_length", "humerus_length"):
        assert rows[rid]["value_mm"] is None and rows[rid]["warning"].startswith("missing")
    assert doc["skeleton"]["warnings"] == sum(1 for r in rows.values() if "warning" in r)


def test_heights_follow_the_pose(tmp_path):
    plan = legs_plan(tmp_path)
    res = resolve(plan, {"sex": "M"})
    skel = build_skeleton(plan, res)
    made = bones.make_bones(plan, res, skel, dtype=D)
    posed = build_skeleton(plan, res, pose={"hip_L": {"flexion": 90}})
    rows = {r["id"]: r for r in measure_skeleton(plan, res, posed, made)["skeleton"]["rows"]}
    hip = 10 + res.f("tibia.max_length") + res.f("femur.max_length")
    assert rows["knee_centre_height"]["value_mm"] == pytest.approx(hip)  # the thigh is horizontal
    assert rows["hip_joint_width"]["norm"] is None
