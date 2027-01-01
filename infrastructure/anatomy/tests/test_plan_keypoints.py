"""Keypoint sets as body points (anatomy/plan/keypoints.py) on a temporary plan: a pelvis segment with two sided thigh rods and
a capsule skin around them. Joint centres, generator landmarks and anchors, sides (a sided instance, an unsided anchor mirrored),
mid points, offsets carried onto the skin, masking of what the plan lacks, gradients through a dial; and the human plan's DWPose
mapping is complete (133 points in order, left and right mirrored)."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from anatomy.plan import bones, field as F, frames, keypoints  # noqa: E402
from anatomy.plan.resolve import resolve  # noqa: E402
from anatomy.plan.schema import load_plan  # noqa: E402
from anatomy.plan.skeleton import build_skeleton  # noqa: E402

D = torch.float64
SKIN_R = 20.0
DWPOSE = Path(__file__).resolve().parent.parent / "anatomy" / "plans" / "human" / "keypoints" / "dwpose.json"


@bones.generator("test_kp_rod")
def _rod(ctx):
    L, r = ctx.dim("length"), ctx.dim("radius")
    z = torch.zeros((), dtype=ctx.dtype)
    return bones.BoneShape(F.Capsule(torch.stack([z, z, z]), torch.stack([z, -L, z]), r),
                           landmarks={"middle": torch.stack([z, -L / 2, z])})


def measure(v):
    return {"both": [v, 0], "src": "test"}


def write_plan(folder):
    (folder / "plan.json").write_text(json.dumps({
        "schema": "aistudio.bodyplan/1", "id": "mini_kp", "sexes": ["F", "M"],
        "size": {"stature_mm": {"F": [1600, 60], "M": [1750, 70]}, "mass_kg": {"F": [60, 10], "M": [80, 12]}},
        "root": {"floor": 0, "pos": [0, 500, 0]}}))
    (folder / "bones.json").write_text(json.dumps({"records": [
        {"id": "pelvis", "class": "segment", "frame": "root",
         "anchors": {"hip": {"pos": [60, -10, 0]}, "front": {"pos": [30, 0, 40]}}},
        {"id": "thigh", "sides": ["L", "R"], "class": "long", "generator": "test_kp_rod", "frame": {"joint": "hip"},
         "dims": {"length": measure(300), "radius": measure(10)}, "landmarks": {"middle": {"skin_visible": False}},
         "anchors": {"knee": {"pos": [0, "-thigh.length", 0]}}},
        {"id": "shank", "sides": ["L", "R"], "class": "long", "generator": "test_kp_rod", "frame": {"joint": "knee"},
         "dims": {"length": measure(280), "radius": measure(8)}, "landmarks": {"middle": {"skin_visible": False}}}]}))
    (folder / "joints.json").write_text(json.dumps({"records": [
        {"id": "hip", "sides": ["L", "R"], "type": "ball", "parent": "pelvis", "child": "thigh", "at": "hip",
         "dofs": [{"name": "flexion", "axis": "X", "sign": -1, "norm": {"both": [-20, 120]}, "src": "test"}]},
        {"id": "knee", "sides": ["L", "R"], "type": "hinge", "parent": "thigh", "child": "shank", "at": "knee",
         "dofs": [{"name": "flexion", "axis": "X", "sign": 1, "norm": {"both": [0, 140]}, "src": "test"}]}]}))
    (folder / "dials.json").write_text(json.dumps({"records": [
        {"id": "sex", "kind": "choice", "options": ["F", "M"], "default": "F"},
        {"id": "legs", "kind": "number", "min": 0.8, "max": 1.2, "default": 1.0, "applies": [{"multiply": ["thigh.length"]}]}]}))
    (folder / "keypoints.json").write_text(json.dumps({"records": [{"id": "tiny", "count": 7, "points": [
        {"i": 0, "name": "left_hip", "at": {"joint": "hip", "side": "L"}, "weight": 1},
        {"i": 1, "name": "right_hip", "at": {"joint": "hip", "side": "R"}, "weight": 1},
        {"i": 2, "name": "left_thigh_front", "at": {"landmark": "thigh.middle", "side": "L", "offset": [0, 0, 5], "skin": True},
         "weight": 0.5},
        {"i": 3, "name": "right_front", "at": {"landmark": "pelvis.front", "side": "R"}, "weight": 1},
        {"i": 4, "name": "between_knees", "at": {"mid": [{"joint": "knee", "side": "L"}, {"joint": "knee", "side": "R"}]},
         "weight": 1},
        {"i": 5, "name": "nowhere", "at": {"landmark": "nope.thing"}, "weight": 1},
        {"i": 6, "name": "unmapped", "at": None, "weight": 1}]}]}))


def make_body(folder, **dials):
    plan = load_plan(folder)
    res = resolve(plan, dials)
    sk = build_skeleton(plan, res)
    made = bones.make_bones(plan, res, sk, dtype=D)
    z = torch.zeros((), dtype=D)
    caps = []
    for b in ("thigh_L", "thigh_R", "shank_L", "shank_R"):
        M = sk.bones[b]
        tip = frames.apply(M, torch.stack([z, -res[f"{b[:-2]}.length"], z]))
        caps.append(F.Capsule(M[:3, 3], tip, SKIN_R))
    return SimpleNamespace(plan=plan, res=res, skel=sk, bones=made, skin=F.Union(caps, k=4.0))


@pytest.fixture()
def folder(tmp_path):
    write_plan(tmp_path)
    return tmp_path


def test_points_follow_joints_landmarks_sides_and_mid_points(folder):
    body = make_body(folder)
    sk = body.skel
    P, mask = keypoints.keypoints3d(sk, "tiny")
    assert P.shape == (7, 3) and mask.tolist() == [True, True, True, True, True, False, False]
    hip_l = sk.joints["hip_L"][:3, 3]
    assert torch.allclose(P[0], hip_l) and torch.allclose(P[0], torch.tensor([60.0, 490, 0], dtype=D))
    assert torch.allclose(P[1], frames.mirror_point(P[0]))
    # an unsided bone's left-authored anchor, mirrored for the right
    assert torch.allclose(P[3], torch.tensor([-30.0, 500, 40], dtype=D))
    # midway between the knees: on the midline, one thigh below the hips
    assert float(P[4][0]) == pytest.approx(0.0, abs=1e-9) and float(P[4][1]) == pytest.approx(190.0, abs=1e-9)
    # without a skin the offset alone moves the landmark
    assert torch.allclose(P[2], torch.tensor([60.0, 340, 5], dtype=D))
    w = keypoints.weights(body.plan, "tiny")
    assert w.tolist() == [1, 1, 0.5, 1, 1, 1, 0]
    assert [r["i"] for r in keypoints.missing(sk, "tiny")] == [5]


def test_skin_points_land_on_the_skin_along_their_offset(folder):
    body = make_body(folder)
    P, mask = keypoints.keypoints3d(body, "tiny")
    with torch.no_grad():
        d = F.evaluate(body.skin, P[2:3].detach())
    assert abs(float(d[0])) < 0.05
    assert torch.allclose(P[2], torch.tensor([60.0, 340, SKIN_R], dtype=D), atol=0.05)
    doc = keypoints.keypoints_json(body, "tiny")
    assert doc["schema"] == keypoints.SCHEMA and doc["count"] == 7
    assert doc["points"][5]["mm"] is None and doc["points"][2]["mm"][2] == pytest.approx(SKIN_R, abs=0.05)


def test_points_are_differentiable_in_the_dials(folder):
    legs = torch.tensor(1.1, dtype=D, requires_grad=True)
    body = make_body(folder, legs=legs)
    P, _ = keypoints.keypoints3d(body, "tiny")
    assert float(P[4][1]) == pytest.approx(500 - 10 - 330, abs=1e-6)
    P[4][1].backward()
    assert float(legs.grad) == pytest.approx(-300.0, abs=1e-6)


def test_the_human_dwpose_mapping_is_complete_and_mirrored():
    doc = json.loads(DWPOSE.read_text())
    assert doc["schema"] == "aistudio.bodyplan.keypoints/1"
    (rec,) = doc["records"]
    pts = rec["points"]
    assert rec["id"] == "dwpose" and rec["count"] == 133 and len(pts) == 133
    assert [p["i"] for p in pts] == list(range(133))
    names = [p["name"] for p in pts]
    assert len(set(names)) == 133
    assert all(p["at"] and p["weight"] > 0 for p in pts)
    by = {p["name"]: p for p in pts}
    # COCO-WholeBody anchors: body joints by joint, the hands by their own joints
    for name, joint in (("shoulder", "glenohumeral"), ("elbow", "humeroulnar"), ("wrist", "wrist"), ("hip", "hip"),
                        ("knee", "knee"), ("ankle", "ankle")):
        assert by[f"left_{name}"]["at"] == {"joint": joint, "side": "L"}
        assert by[f"right_{name}"]["at"] == {"joint": joint, "side": "R"}
    assert pts[91]["name"] == "left_hand_wrist" and pts[112]["name"] == "right_hand_wrist"

    def flip(at):
        if isinstance(at, dict):
            return {k: ({"L": "R", "R": "L"}[v] if k == "side" else flip(v)) for k, v in at.items()}
        if isinstance(at, list):
            return [flip(x) for x in at]
        return at

    for name, p in by.items():
        if name.startswith("left_"):
            other = by["right_" + name[5:]]
            assert other["at"] == flip(p["at"]) and other["weight"] == p["weight"]
    # face pairs (iBUG 300-W): the jaw contour 1..8 mirrors 17..10
    for k in range(1, 9):
        assert pts[22 + k]["at"] == {**pts[22 + 18 - k]["at"], "side": "R"}
