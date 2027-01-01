"""Joint types and the skeleton's dials (anatomy/plan/skeleton.py, rom.py, bones/__init__.py; docs/design.md §4.2): a hinge's
locked axes and hyperextension lock, a pivot's total turn, a ball joint's swing cone and twist range, the limiter the range of
motion names, the type and ligament records the rig reads, the spine's cubic and its three dials, the femoral neck angles and
the cortical thickness of the long bones."""

import json
import math
import shutil
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from anatomy.plan import bones, frames  # noqa: E402
from anatomy.plan.resolve import resolve  # noqa: E402
from anatomy.plan.rom import Rom, rig_limits  # noqa: E402
from anatomy.plan.schema import load_plan  # noqa: E402
from anatomy.plan.skeleton import build_skeleton, curve_shares, dof_transform, joint_limits, limited  # noqa: E402
from test_plan_leg import FLIP, HUMAN, angle, local, unit  # noqa: E402
from test_plan_rom import hinge_plan  # noqa: E402
from test_plan_spine import spine_plan, tilt  # noqa: E402

D = torch.float64

KNEE = {"id": "knee", "type": "hinge", "limits": {"dofs": {"flexion": [0, 145]}},
        "dofs": [{"name": "flexion", "axis": "X", "sign": 1}, {"name": "rotation", "axis": "Y", "sign": 1}]}
FOREARM = {"id": "radioulnar", "type": "pivot", "limits": {"dofs": {"pronation": [-80, 80]}},
           "dofs": [{"name": "pronation", "axis": "Y", "sign": 1}]}
HIP = {"id": "hip", "type": "ball", "limits": {"swing_cone": 100, "twist": {"dof": "rotation", "range": [-40, 30]}},
       "dofs": [{"name": "flexion", "axis": "X", "sign": -1}, {"name": "abduction", "axis": "Z", "sign": 1},
                {"name": "rotation", "axis": "Y", "sign": -1}]}


def turn(axis, deg):
    return frames.make(frames.rot(axis, deg))


def same(a, b):
    return torch.allclose(a, b, atol=1e-9)


def test_a_hinge_cannot_rotate_about_a_locked_axis_or_hyperextend():
    assert same(dof_transform(KNEE, {"rotation": 25.0}), torch.eye(4, dtype=D))
    assert same(dof_transform(KNEE, {"flexion": 90.0, "rotation": 25.0}), turn("X", 90.0))
    assert same(dof_transform(KNEE, {"flexion": -8.0}), torch.eye(4, dtype=D))  # the hyperextension lock
    assert same(dof_transform(KNEE, {"flexion": 170.0}), turn("X", 145.0))
    assert same(dof_transform(KNEE, {"flexion": 170.0}, enforce=False), turn("X", 170.0))
    assert limited(KNEE, {"rotation": 5.0}) and limited(KNEE, {"flexion": 150.0}) and not limited(KNEE, {"flexion": 90.0})


def test_a_pivot_turns_through_its_total_range_only():
    assert same(dof_transform(FOREARM, {"pronation": 120.0}), turn("Y", 80.0))
    assert same(dof_transform(FOREARM, {"pronation": -120.0}), turn("Y", -80.0))
    lim = joint_limits(FOREARM)
    assert lim["dofs"]["pronation"][1] - lim["dofs"]["pronation"][0] == 160.0 and lim["locked"] == []


def test_a_ball_joint_holds_its_twist_range_and_swing_cone():
    assert same(dof_transform(HIP, {"rotation": 60.0}), turn("Y", -30.0))  # sign -1: the twist value 60 is clamped to 30
    assert same(dof_transform(HIP, {"rotation": -70.0}), turn("Y", 40.0))
    assert same(dof_transform(HIP, {"flexion": 60.0}), turn("X", -60.0))  # inside the cone: untouched
    assert same(dof_transform(HIP, {"flexion": 150.0}), turn("X", -100.0))  # the swing is held at the cone
    assert same(dof_transform(HIP, {"flexion": 40.0, "abduction": 30.0}, enforce=False),
                dof_transform(HIP, {"flexion": 40.0, "abduction": 30.0}))
    swung = dof_transform(HIP, {"flexion": 90.0, "abduction": 90.0})[:3, :3]
    assert float(frames.rotation_angle(swung)) <= 100.0 + 1e-6
    assert limited(HIP, {"rotation": 60.0}) and not limited(HIP, {"rotation": 20.0})
    lim = joint_limits(HIP)
    assert lim["swing_cone"] == 100.0 and lim["twist"]["range"] == [-40.0, 30.0] and lim["swing_dofs"] == ["flexion", "abduction"]


def test_the_range_of_motion_ends_at_the_type_and_names_it(tmp_path):
    plan, res, skel, made = hinge_plan(tmp_path)
    plan.joints["hinge"]["limits"] = {"dofs": {"flexion": [0, 50]}}
    r = Rom(plan, res, skel, made).dof_range("hinge", "flexion")
    assert r["hi"] == 50.0 and r["limiter_hi"] == "type:hinge" and r["lo"] == 0.0 and r["limiter_lo"] == "type:hinge"
    locked = Rom(plan, res, skel, made).dof_range("hinge", "rotation")
    assert locked["lo"] == 0.0 and locked["hi"] == 0.0
    posed = build_skeleton(plan, res, pose={"hinge": {"rotation": 20.0}})
    assert torch.allclose(posed.bones["lower"], posed.rest["lower"], atol=1e-9)  # the locked axis does not turn the child


def test_skeleton_json_records_carry_joint_types_and_ligaments(tmp_path):
    plan, res, skel, made = hinge_plan(tmp_path, ligament=True)
    plan.joints["hinge"]["limits"] = {"dofs": {"flexion": [0, 145]}}
    rig = rig_limits(plan, res, skel)
    hinge = rig["joints"]["hinge"]
    assert hinge["type"] == "hinge" and hinge["limits"] == {"kind": "hinge", "dofs": {"flexion": [0.0, 145.0]}, "locked": ["rotation"]}
    assert rig["joints"]["cap_fix"] == {"type": "fixed", "limits": None}
    (lig,) = rig["ligaments"]
    assert lig["id"] == "test_lig" and lig["joint"] == "hinge" and lig["path"] == ["upper.lig_from", "lower.lig_to"]
    assert [a["bone"] for a in lig["attachments"]] == ["upper", "lower"]
    assert lig["rest_mm"] == pytest.approx(math.sqrt(20.0 ** 2 + 40.0 ** 2))
    assert lig["slack_mm"] == pytest.approx(math.sqrt(2000.0) * 1.05)  # rest length × (1 + strain_limit × slack)
    json.dumps(rig)  # plain data


def test_the_spinal_cubic_shares_each_region_over_its_joints():
    for slopes, n in (([2.4, 0.0], 5), ([0.35, 0.9], 8), ([0.7, 1.3], 5)):
        shares = curve_shares(slopes, n)
        assert sum(shares) == pytest.approx(1.0) and all(s > 0 for s in shares) and len(shares) == n
    lumbar = curve_shares([2.4, 0.0], 5)
    assert lumbar[0] + lumbar[1] > 0.6 and lumbar == sorted(lumbar, reverse=True)  # most of the lordosis at L4–S1


@pytest.mark.parametrize("dial,low,high", [("lordosis_lumbar", 30.0, 50.0), ("kyphosis_thoracic", 20.0, 45.0),
                                           ("lordosis_cervical", 20.0, 40.0)])
def test_a_curvature_dial_bends_the_region_by_the_asked_angle(tmp_path, dial, low, high):
    plan = spine_plan(tmp_path)
    got = {}
    for value in (low, high):
        res = resolve(plan, {"sex": "F", dial: value})
        sk = build_skeleton(plan, res)
        if dial == "lordosis_lumbar":
            got[value] = tilt(sk.anchor("sacrum", "s1_superior", posed=False)) - tilt(sk.rest["l1"], res.f("l1.wedge"))
        elif dial == "kyphosis_thoracic":
            got[value] = tilt(sk.rest["t4"], res.f("t4.wedge")) - tilt(sk.rest["t12"])
        else:
            got[value] = tilt(sk.rest["c7"]) - tilt(sk.rest["c2"])
        assert got[value] == pytest.approx(value, abs=2.0)
    assert got[high] - got[low] == pytest.approx(high - low, abs=2.0)


def femur_plan(folder: Path):
    species = json.loads((HUMAN / "plan.json").read_text())
    species["closure"] = {"stature": False}
    (folder / "plan.json").write_text(json.dumps(species))
    (folder / "dials").mkdir()
    for name in ("identity", "skeleton"):
        shutil.copy(HUMAN / "dials" / f"{name}.json", folder / "dials" / f"{name}.json")
    for kind in ("bones", "joints"):
        (folder / kind).mkdir()
        shutil.copy(HUMAN / kind / "leg.json", folder / kind / "leg.json")
    (folder / "bones" / "a_pelvis.json").write_text(json.dumps({"schema": "aistudio.bodyplan.bones/1", "records": [
        {"id": "pelvis", "class": "segment", "frame": "root", "anchors": {"acetabulum": {"pos": [90, 950, 0]}}}]}))
    return load_plan(folder)


def build_leg(folder: Path, dials):
    plan = femur_plan(folder)
    res = resolve(plan, dials)
    sk = build_skeleton(plan, res)
    return plan, res, sk, bones.make_bones(plan, res, sk, dtype=D, only=["femur"])


@pytest.mark.parametrize("neck,ante", [(125.0, 15.0), (118.0, 24.0)])
def test_the_femoral_angles_read_back_from_the_built_femur(tmp_path, neck, ante):
    plan, res, sk, made = build_leg(tmp_path, {"sex": "F", "neck_shaft_angle": neck, "femoral_anteversion": ante})
    lm = {n: local(sk, "femur_L", sk.landmark(f"femur_L.{n}", posed=False))
          for n in ("head_center", "neck_base", "shaft_axis_distal", "medial_condyle_posterior", "lateral_condyle_posterior")}
    n_axis, shaft = lm["head_center"] - lm["neck_base"], lm["shaft_axis_distal"] - lm["neck_base"]
    assert angle(n_axis, shaft) == pytest.approx(neck, abs=1.0)
    ax = unit(shaft)
    flat = lambda w: w - (w @ ax) * ax  # noqa: E731
    fn, medial = flat(n_axis), flat(lm["medial_condyle_posterior"] - lm["lateral_condyle_posterior"])
    assert angle(fn, medial) * (1 if float(fn[2]) > 0 else -1) == pytest.approx(ante, abs=1.0)


def test_the_cortical_thickness_carves_the_canal_and_keeps_the_outside(tmp_path):
    inside = {}
    for thickness in (0.0, 5.0):
        folder = tmp_path / f"t{int(thickness)}"
        folder.mkdir()
        plan, res, sk, made = build_leg(folder, {"sex": "F", "cortical_thickness": thickness})
        node = made["femur_L"].shape.node
        J, K = made["femur_L"].shape.landmarks["neck_base"], made["femur_L"].shape.landmarks["shaft_axis_distal"]
        y = 0.5 * (float(J[1]) + 0.3 * res.f("femur.head_r") + float(K[1]))
        axis_mid = torch.tensor([float(J[0]), y, float(J[2]) + res.f("femur.sagittal_bow")], dtype=D)
        wall = axis_mid + torch.tensor([0.0, 0.0, 0.5 * res.f("femur.midshaft_ap") - 1.0], dtype=D)
        inside[thickness] = (float(node.sdf(axis_mid[None])[0]), float(node.sdf(wall[None])[0]))
    assert inside[0.0][0] < 0 < inside[5.0][0]  # the canal is empty
    assert inside[5.0][1] < 0  # the cortex remains under the surface
