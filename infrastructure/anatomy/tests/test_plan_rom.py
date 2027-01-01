"""Derived range of motion (ligament strain, bony contact, muscle length, coupling rules on the joint's own DOFs), a DOF's glide,
the flexibility card, pose solving under the derived ranges and the human poses file, on a two-bone hinge plan written to a
temporary folder."""

import json
import math
import re
import shutil
import sys
import types

import pytest

torch = pytest.importorskip("torch")

from anatomy.plan import bones, field as F  # noqa: E402
from anatomy.plan.pose import solve_pose  # noqa: E402
from anatomy.plan.resolve import resolve  # noqa: E402
from anatomy.plan.rom import Rom, flexibility_card  # noqa: E402
from anatomy.plan.schema import PLANS, load_plan  # noqa: E402
from anatomy.plan.skeleton import build_skeleton  # noqa: E402

D = torch.float64


@bones.generator("rom_test_upper")
def _upper(ctx):
    # a stop bar across the front, 100 mm below the hinge (or, without the stop, a knob far above it)
    if ctx.record["shape"]["stop"]:
        return bones.BoneShape(F.Capsule(ctx.vec(-20, -100, 50), ctx.vec(20, -100, 50), 10.0))
    return bones.BoneShape(F.Sphere(ctx.vec(0, 100, 0), 5.0))


@bones.generator("rom_test_rod")
def _rod(ctx):
    return bones.BoneShape(F.Capsule(ctx.vec(0, -10, 0), ctx.vec(0, -200, 0), 5.0))


@bones.generator("rom_test_cap")
def _cap(ctx):
    return bones.BoneShape(F.Sphere(ctx.vec(0, -5, 0), 3.0))


def hinge_plan(tmp_path, stop=False, ligament=False, muscle=False, couple=False, glide=None, keeps=None):
    """`ligament` True: a bundle to a point on the rotation axis; "side": to a point off it. `couple`: the hinge's rotation
    follows its flexion one for one (a rule on its own DOF). `glide`: the flexion's glide vector."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "plan.json").write_text(json.dumps({
        "schema": "aistudio.bodyplan/1", "id": "hinge", "sexes": ["F", "M"],
        "size": {"stature_mm": {"F": [1600, 60], "M": [1750, 70]}, "mass_kg": {"F": [60, 10], "M": [80, 12]}},
        "flexibility": {"average": {"slack": 1.0, "muscle": 1.0}}}))
    (tmp_path / "bones.json").write_text(json.dumps({"records": [
        {"id": "upper", "class": "long", "generator": "rom_test_upper", "frame": "root", "shape": {"stop": stop},
         "anchors": {"lig_from": {"pos": [0, 0, -20]}, "m_from": {"pos": [0, 0, -50]}}},
        {"id": "lower", "class": "long", "generator": "rom_test_rod", "frame": {"joint": "hinge"},
         "anchors": {"lig_to": {"pos": [0, -40, 0]}, "lig_side": {"pos": [30, -40, 0]}, "m_to": {"pos": [0, -100, 0]},
                     "tip": {"pos": [0, -200, 0]}}},
        {"id": "cap", "class": "short", "generator": "rom_test_cap", "frame": {"joint": "cap_fix"}}]}))
    (tmp_path / "joints.json").write_text(json.dumps({"records": [
        {"id": "hinge", "type": "hinge", "parent": "upper", "child": "lower", "at": "origin", "contact_reach": 150,
         "dofs": [{"name": "flexion", "axis": "X", "sign": -1, "norm": {"both": [-30, 120]}, "trained": {"both": [-40, 150]},
                   "src": "test", **({"glide": glide} if glide else {}), **({"keeps": keeps} if keeps else {})},
                  {"name": "rotation", "axis": "Y", "sign": 1, "norm": {"F": [-20, 20], "M": [-15, 15]}, "src": "test"}],
         "ligaments": [],
         **({"coupling": [{"joint": "hinge", "dof": "rotation", "from": "flexion", "ratio": 1.0}]} if couple else {})},
        {"id": "cap_fix", "type": "fixed", "parent": "lower", "child": "cap", "at": "tip", "dofs": []}]}))
    if ligament:
        (tmp_path / "ligaments.json").write_text(json.dumps({"records": [
            {"id": "test_lig", "joint": "hinge", "bundles": [
                {"from": "upper.lig_from", "to": "lower.lig_side" if ligament == "side" else "lower.lig_to", "strain_rest": 0.0,
                 "strain_limit": 0.05, "stiffness": 1.0}]}]}))
    if muscle:
        (tmp_path / "muscles.json").write_text(json.dumps({"records": [
            {"id": "test_muscle", "limits": {"max_length_factor": 1.2}}]}))
    plan = load_plan(tmp_path)
    res = resolve(plan, {})
    skel = build_skeleton(plan, res)
    return plan, res, skel, bones.make_bones(plan, res, skel, dtype=D)


@pytest.fixture(autouse=True)
def no_muscles(monkeypatch):
    """Only the stub muscles module of the muscle test takes part (None in sys.modules makes the import fail)."""
    monkeypatch.setitem(sys.modules, "anatomy.plan.muscles", None)


def test_a_ligament_stops_the_hinge_at_the_hand_computed_angle(tmp_path):
    plan, res, skel, made = hinge_plan(tmp_path, ligament=True)
    r = Rom(plan, res, skel, made).dof_range("hinge", "flexion")
    # L(θ)² = 20² + 40² + 2·20·40·sin θ; limit L0·1.05 with L0 = √2000 → sin θ = 205/1600 → θ = 7.36°
    theta = math.degrees(math.asin(205 / 1600))
    assert r["hi"] == math.floor(theta) and r["limiter_hi"] == "ligament:test_lig"
    # the bundle slackens in extension: the sweep runs to 1.6 × the bound, the trained one where it reaches further (-40)
    assert r["lo"] == pytest.approx(-64.0) and r["limiter_lo"] == "cap"
    assert r["norm"] == [-30.0, 120.0] and r["trained"] == [-40.0, 150.0] and r["unit"] == "deg"


def test_two_capsule_bones_stop_the_hinge_at_contact(tmp_path):
    plan, res, skel, made = hinge_plan(tmp_path, stop=True)
    r = Rom(plan, res, skel, made).dof_range("hinge", "flexion")
    # rod axis to bar axis: 50 cos θ − 100 sin θ; radii 5 + 10 less the 1.5 mm allowance → θ = 19.6°
    theta = math.degrees(math.acos(13.5 / math.hypot(50, 100))) - math.degrees(math.atan2(100, 50))
    assert theta == pytest.approx(19.6, abs=0.1)
    assert 19 <= r["hi"] <= 20 and r["limiter_hi"] == "contact:lower|upper"
    assert r["limiter_lo"] == "cap"


def test_a_muscle_limits_the_hinge_by_its_length(tmp_path, monkeypatch):
    plan, res, skel, made = hinge_plan(tmp_path, muscle=True)
    stub = types.ModuleType("anatomy.plan.muscles")
    stub.muscle_lengths = lambda plan, res, sk: {
        "test_muscle": float(torch.linalg.norm(sk.landmark("lower.m_to") - sk.landmark("upper.m_from")))}
    stub.crossing = lambda plan, joint: ["test_muscle"] if joint == "hinge" else []
    monkeypatch.setitem(sys.modules, "anatomy.plan.muscles", stub)
    r = Rom(plan, res, skel, made).dof_range("hinge", "flexion")
    # L(θ)² = 12500 + 10000 sin θ; limit 1.2 · √12500 → sin θ = 0.55
    assert r["hi"] == math.floor(math.degrees(math.asin(0.55))) and r["limiter_hi"] == "muscle:test_muscle"


def test_a_rule_on_the_joints_own_dof_turns_with_the_sweep(tmp_path):
    plan, res, skel, made = hinge_plan(tmp_path, ligament="side", couple=True)
    rom = Rom(plan, res, skel, made)
    r = rom.dof_range("hinge", "flexion")
    # the bundle to the off-axis point, measured with the rotation following the flexion degree for degree
    (_, refs, limit), = rom.ligaments("hinge")
    hit = next(t for t in range(1, 200) if rom._path(rom.moved(skel, "hinge", {"flexion": t, "rotation": t}), refs, True) >= limit)
    assert r["hi"] == hit - 1 and r["limiter_hi"] == "ligament:test_lig"
    alone = Rom(*hinge_plan(tmp_path / "alone", ligament="side")).dof_range("hinge", "flexion")
    assert alone["hi"] != r["hi"]  # without the rule the rotation stays put and the bundle ends the sweep elsewhere


def test_a_glide_slides_the_child_along_its_turned_frame(tmp_path):
    plan, res, skel, made = hinge_plan(tmp_path, glide=[0, 0, 0.1])
    bent = build_skeleton(plan, res, pose={"hinge": {"flexion": 90}})
    plain = build_skeleton(*hinge_plan(tmp_path / "plain")[:2], pose={"hinge": {"flexion": 90}})
    # the sign turns 90° of flexion into -90 about X, and the child slides 0.1 mm per degree along its own (turned) Z
    shift = bent.bones["lower"][:3, 3] - plain.bones["lower"][:3, 3]
    assert torch.allclose(shift, bent.bones["lower"][:3, 2] * -9.0, atol=1e-9)
    assert torch.allclose(bent.bones["lower"][:3, :3], plain.bones["lower"][:3, :3], atol=1e-12)
    assert torch.allclose(skel.bones["lower"], build_skeleton(*hinge_plan(tmp_path / "rest")[:2]).bones["lower"], atol=1e-12)


def test_a_dof_keeps_its_share_past_a_threshold_and_rules_count_from_it(tmp_path):
    from anatomy.plan.skeleton import coupled_part, own_angle

    dof = {"name": "flexion", "keeps": {"past": 75, "share": 0.6}}
    assert float(own_angle(dof, torch.tensor(134.0, dtype=D))) == pytest.approx(75 + 0.6 * 59)
    assert float(own_angle(dof, torch.tensor(50.0, dtype=D))) == pytest.approx(50.0)
    assert float(own_angle({"name": "x"}, torch.tensor(134.0, dtype=D))) == pytest.approx(134.0)
    rule = {"joint": "l", "dof": "flexion", "from": "flexion", "ratio": 0.4, "past": 75}
    assert coupled_part(rule, 134.0) == pytest.approx(0.4 * 59) and coupled_part(rule, 50.0) == 0.0
    assert coupled_part({"ratio": 0.5}, 10.0) == pytest.approx(5.0) and coupled_part({"rhythm": 4.0}, 10.0) == pytest.approx(2.5)
    # the joint turns its own part: 134 of the hinge's flexion turns it as 110.4 would without the share
    plan, res = hinge_plan(tmp_path / "kept", keeps={"past": 75, "share": 0.6})[:2]
    kept = build_skeleton(plan, res, pose={"hinge": {"flexion": 134}}).bones["lower"][:3, :3]
    plan, res = hinge_plan(tmp_path / "plain")[:2]
    plain = build_skeleton(plan, res, pose={"hinge": {"flexion": 75 + 0.6 * 59}}).bones["lower"][:3, :3]
    assert torch.allclose(kept, plain, atol=1e-12)


def test_the_card_lists_every_dof_and_its_tests(tmp_path):
    plan, res, skel, made = hinge_plan(tmp_path, ligament=True)
    card = flexibility_card(plan, res, skel, made)
    assert {(r["joint"], r["dof"]) for r in card["dofs"]} == {("hinge", "flexion"), ("hinge", "rotation")}
    rot = next(r for r in card["dofs"] if r["dof"] == "rotation")
    assert rot["norm"] == [-20.0, 20.0] and rot["lo"] == -32.0 and rot["hi"] == 32.0  # the female norm, capped at 1.6×
    assert card["class"] == "average"
    tests = {t["id"]: t for t in card["tests"]}
    assert set(tests) == {"middle_split", "front_split", "straight_leg_raise", "toe_touch", "shoulder_overhead", "backbend",
                          "turnout"}
    assert all(t["passed"] is None and t["missing"] for t in tests.values())  # the hinge plan has no hips, arms or spine


def test_solve_pose_clamps_and_names_the_limiter(tmp_path):
    plan, res, skel, made = hinge_plan(tmp_path, ligament=True)
    got = solve_pose(plan, res, {"hinge": {"flexion": 60}}, skel=skel, bones=made)
    assert got["reached"] == {"hinge": {"flexion": 7.0}}
    assert got["limiter"]["name"] == "ligament:test_lig" and got["limiter"]["joint"] == "hinge"
    assert got["shortDeg"] == pytest.approx(53.0)
    card = flexibility_card(plan, res, skel, made)
    free = solve_pose(plan, res, {"hinge": {"flexion": -10, "rotation": 5}}, card)
    assert free["reached"] == {"hinge": {"flexion": -10.0, "rotation": 5.0}} and free["limiter"] is None


# base joint id → DOF names (docs: the regions brief's tables)
JOINT_DOFS = {
    "hip": {"flexion", "abduction", "rotation"}, "glenohumeral": {"flexion", "abduction", "rotation"},
    "knee": {"flexion", "rotation"}, "patellofemoral": {"track"}, "ankle": {"dorsiflexion"}, "subtalar": {"inversion"},
    "talonavicular": {"inversion"}, "calcaneocuboid": {"inversion"},
    **{f"mtp{i}": {"flexion", "abduction"} for i in range(1, 6)}, **{f"mcp{i}": {"flexion", "abduction"} for i in range(1, 6)},
    "ip1": {"flexion"}, "ip_toe1": {"flexion"}, **{f"{p}{i}": {"flexion"} for p in ("pip", "dip", "pip_toe", "dip_toe") for i in range(2, 6)},
    "cmc1": {"flexion", "abduction", "rotation"}, "wrist": {"flexion", "deviation"}, "humeroulnar": {"flexion"},
    "radioulnar": {"pronation"}, "sternoclavicular": {"elevation", "protraction", "rotation"},
    "acromioclavicular": {"upward_rotation", "tilt"}, "atlanto_occipital": {"flexion", "lateral"}, "atlantoaxial": {"rotation"},
    "tmj": {"opening", "protrusion", "lateral"},
    **{j: {"flexion", "lateral", "rotation"} for j in ["lumbosacral", "l4_l5", "l3_l4", "l2_l3", "l1_l2", "t12_l1", "c7_t1",
                                                     "c2_c3", *[f"t{i}_t{i + 1}" for i in range(1, 12)],
                                                     *[f"c{i}_c{i + 1}" for i in range(3, 7)]]},
}


def test_the_human_poses_load_and_use_only_known_joints(tmp_path):
    shutil.copy(PLANS / "human" / "plan.json", tmp_path / "plan.json")
    shutil.copytree(PLANS / "human" / "poses", tmp_path / "poses")
    poses = load_plan(tmp_path).kind("poses")
    assert {"reference", "A", "T", "sitting", "squat", "split_middle", "split_front_left", "arms_up"} <= set(poses)
    assert poses["reference"]["joints"] == {}
    for pid, rec in poses.items():
        for jid, dofs in rec["joints"].items():
            base = re.sub(r"_[LR]$", "", jid)
            assert base in JOINT_DOFS, f"{pid}: unknown joint {jid}"
            assert set(dofs) <= JOINT_DOFS[base], f"{pid}: {jid} has unknown DOFs {set(dofs) - JOINT_DOFS[base]}"
            assert all(isinstance(v, (int, float)) for v in dofs.values())
    a = poses["A"]["joints"]
    assert a["glenohumeral_L"] == a["glenohumeral_R"] == {"flexion": 5, "abduction": 45}
    assert a["radioulnar_L"]["pronation"] == 75 and a["mcp3_L"]["abduction"] == 0
    assert all(6 <= a[f"mcp{i}_L"]["abduction"] <= 10 for i in (2, 4, 5))
