"""The hand region of the human plan: 27 bones a hand, the hand length against ANSUR, the palm, cartilage gaps at the joints,
digits clear of each other in the reference position, left/right mirror symmetry, the digit ratio by sex and the DOF signs,
on a temporary plan holding the hand fragments and a stand-in forearm (a tilted `radius` segment providing `wrist`)."""

import json
import math
import shutil

import pytest

torch = pytest.importorskip("torch")

from anatomy.plan import bones, field as F  # noqa: E402
from anatomy.plan.resolve import resolve  # noqa: E402
from anatomy.plan.schema import PLANS, load_plan, measure_issues  # noqa: E402
from anatomy.plan.skeleton import build_skeleton  # noqa: E402

D = torch.float64
HUMAN = PLANS / "human"
ANSUR = {"F": 181.1, "M": 193.3}  # hand length, mm (spec/skeleton.md §4.1)
CARPALS = ["scaphoid", "lunate", "triquetrum", "pisiform", "trapezium", "trapezoid", "capitate", "hamate"]
DIGITS = {1: ["metacarpal1", "finger1_proximal", "finger1_distal"],
          **{d: [f"metacarpal{d}", f"finger{d}_proximal", f"finger{d}_middle", f"finger{d}_distal"] for d in range(2, 6)}}
HAND = CARPALS + [b for d in DIGITS.values() for b in d]


@pytest.fixture(scope="module")
def plan(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("hand_plan")
    species = json.loads((HUMAN / "plan.json").read_text())
    species["closure"] = {"stature": False}  # no spine or skull in this plan
    (tmp / "plan.json").write_text(json.dumps(species))
    for kind in ("dials", "bones", "joints"):
        (tmp / kind).mkdir()
    shutil.copy(HUMAN / "dials" / "identity.json", tmp / "dials" / "identity.json")
    shutil.copy(HUMAN / "bones" / "hand.json", tmp / "bones" / "hand.json")
    shutil.copy(HUMAN / "joints" / "hand.json", tmp / "joints" / "hand.json")
    (tmp / "bones" / "standin.json").write_text(json.dumps({"records": [
        {"id": "torso", "class": "segment", "frame": "root", "anchors": {"shoulder": {"pos": [180, 1400, 0]}}},
        {"id": "radius", "sides": ["L", "R"], "class": "segment", "frame": {"joint": "standin_arm"},
         "anchors": {"wrist": {"pos": [0, -560, 0]}}}]}))
    (tmp / "joints" / "standin.json").write_text(json.dumps({"records": [
        {"id": "standin_arm", "sides": ["L", "R"], "type": "fixed", "parent": "torso", "child": "radius", "at": "shoulder",
         "rest": [0, 0, 10], "dofs": []}]}))
    return load_plan(tmp)


def build(plan, pose=None, **dials):
    res = resolve(plan, dials)
    sk = build_skeleton(plan, res)
    made = bones.make_bones(plan, res, sk, dtype=D)
    posed = build_skeleton(plan, res, pose=pose) if pose else None
    return res, sk, made, posed


@pytest.fixture(scope="module")
def female(plan):
    return build(plan, sex="F")


def gap(a, b, band=8.0):
    """The width of the empty space where two fields come closest: twice the smallest max(dA, dB) (negative = overlap)."""
    la, ha = a.bounds()
    lb, hb = b.bounds()
    lo, hi = torch.maximum(la, lb) - 3.0, torch.minimum(ha, hb) + 3.0
    if bool((lo >= hi).any()):
        return math.inf

    def worst(p):
        return torch.maximum(F.evaluate(a, p, band), F.evaluate(b, p, band))

    p, _ = F.grid_points(lo, hi, 1.5, dtype=D)
    v = worst(p)
    m = float(v.min())
    if m > 5.0:
        return 2 * m
    near = p[v < m + 1.4]
    lo2, hi2 = near.min(0).values - 1.5, near.max(0).values + 1.5
    voxel = 0.25
    while float(torch.prod((hi2 - lo2) / voxel)) > 3e5:
        voxel *= 1.5
    q, _ = F.grid_points(lo2, hi2, voxel, dtype=D)
    return 2 * float(worst(q).min())


def test_a_hand_is_27_bones_with_their_landmarks(plan, female):
    res, sk, made, _ = female
    for side in "LR":
        mine = sorted(b[:-2] for b in made if b.endswith(f"_{side}"))
        assert mine == sorted(HAND) and len(mine) == 27
    for b in HAND:
        rec = plan.get("bones", f"{b}_L")
        assert set(made[f"{b}_L"].shape.landmarks) == set(rec["landmarks"]), b
        assert all(isinstance(v.get("skin_visible"), bool) for v in rec["landmarks"].values())
    # the hand frame is world-aligned whatever the forearm does (rest_world)
    assert torch.allclose(sk.rest["hand_L"][:3, :3], torch.eye(3, dtype=D), atol=1e-12)
    assert torch.allclose(sk.rest["hand_R"][:3, :3], torch.eye(3, dtype=D), atol=1e-12)


def test_measures_are_well_formed(plan):
    for kind in ("bones", "joints"):
        for base, rec in plan.bases(kind).items():
            for name, v in (rec.get("dims") or {}).items():
                assert measure_issues(v, f"{base}.{name}") == []
                assert v.get("src") or v.get("note")
            for d in rec.get("dofs", []):
                assert d.get("src") or (d.get("unverified") and d.get("note")), f"{base}.{d['name']}"


@pytest.mark.parametrize("sex", ["F", "M"])
def test_hand_length_and_palm_match_ansur(plan, sex):
    res, sk, made, _ = build(plan, sex=sex)
    assert 30.0 < res.f("hand.carpus_height") < 50.0
    for side in "LR":
        wrist = sk.center(f"wrist_{side}", posed=False)
        tip = sk.landmark(f"finger3_distal_{side}.tip", posed=False)
        length = float(torch.linalg.norm(tip - wrist)) + res.f("hand.pulp")
        assert length == pytest.approx(ANSUR[sex], rel=0.03)
        assert abs(float(made[f"finger3_distal_{side}"].world.sdf(tip[None], 5.0))) < 0.5  # the bone reaches its tip
        # palm length (wrist crease to the proximal digital crease) ends distal of the MCP centre and proximal of the PIP
        mcp = float(torch.linalg.norm(sk.center(f"mcp3_{side}", posed=False) - wrist))
        pip = float(torch.linalg.norm(sk.center(f"pip3_{side}", posed=False) - wrist))
        palm = res.f("hand.palm_length")
        assert palm == pytest.approx(res.f("hand.length") * res.f("hand.palm_ratio"))
        assert 5.0 < palm - mcp < 22.0 and pip > palm
        # finger axes ~16-20 mm apart at the MCPs
        for d in (2, 3, 4):
            a, b = sk.center(f"mcp{d}_{side}", posed=False), sk.center(f"mcp{d + 1}_{side}", posed=False)
            assert 15.0 < float(torch.linalg.norm(a - b)) < 22.0
    big, bsk, bmade, _ = build(plan, sex=sex, hands=1.1)
    tip = bsk.landmark("finger3_distal_L.tip", posed=False)
    length = float(torch.linalg.norm(tip - bsk.center("wrist_L", posed=False))) + big.f("hand.pulp")
    assert length == pytest.approx(1.1 * ANSUR[sex], rel=0.03)


JOINT_PAIRS = [("trapezium", "metacarpal1"), ("trapezoid", "metacarpal2"), ("capitate", "metacarpal3"),
               ("hamate", "metacarpal4"), ("hamate", "metacarpal5")] + [
    (chain[i], chain[i + 1]) for chain in DIGITS.values() for i in range(len(chain) - 1)]
CARPAL_PAIRS = [("capitate", "lunate"), ("capitate", "scaphoid"), ("capitate", "hamate"), ("capitate", "trapezoid"),
                ("lunate", "scaphoid"), ("lunate", "triquetrum"), ("triquetrum", "hamate"), ("triquetrum", "pisiform"),
                ("trapezium", "trapezoid"), ("scaphoid", "trapezium")]


@pytest.mark.parametrize("a,b", JOINT_PAIRS + CARPAL_PAIRS)
def test_articulating_bones_keep_a_cartilage_gap(female, a, b):
    _, _, made, _ = female
    g = gap(made[f"{a}_L"].world, made[f"{b}_L"].world)
    assert 1.0 <= g <= 3.0, f"{a}-{b}: {g:.2f} mm"


def test_no_two_carpals_intersect(female):
    _, _, made, _ = female
    for i, a in enumerate(CARPALS):
        for b in CARPALS[i + 1:]:
            assert gap(made[f"{a}_L"].world, made[f"{b}_L"].world) > 0.5, f"{a}-{b}"


def test_digits_do_not_intersect_in_the_reference_position(female):
    _, _, made, _ = female
    for d in range(1, 5):
        for a in DIGITS[d]:
            for b in DIGITS[d + 1]:
                assert gap(made[f"{a}_L"].world, made[f"{b}_L"].world) > 0.5, f"{a}-{b}"


def test_left_and_right_hands_mirror(female):
    _, sk, made, _ = female
    flip = torch.tensor([-1.0, 1.0, 1.0], dtype=D)
    for b in HAND:
        for name in made[f"{b}_L"].shape.landmarks:
            pl, pr = sk.landmark(f"{b}_L.{name}", posed=False), sk.landmark(f"{b}_R.{name}", posed=False)
            assert torch.allclose(pl * flip, pr, atol=1e-6), f"{b}.{name}"
    torch.manual_seed(0)
    for b in ("capitate", "hamate", "metacarpal1", "metacarpal3", "finger1_distal", "finger3_middle"):
        lo, hi = made[f"{b}_L"].world.bounds()
        p = lo + torch.rand(600, 3, dtype=D) * (hi - lo)
        dl = made[f"{b}_L"].world.sdf(p, 5.0)
        dr = made[f"{b}_R"].world.sdf(p * flip, 5.0)
        near = dl < 4.0
        assert bool(near.any()) and torch.allclose(dl[near], dr[near], atol=1e-6), b


@pytest.mark.parametrize("sex,ratio", [("F", 1.0), ("M", 0.96)])
def test_digit_ratio_by_sex(plan, sex, ratio):
    res = resolve(plan, {"sex": sex})
    chain = lambda d: sum(res.f(f"finger{d}_{p}.length") for p in ("proximal", "middle", "distal"))
    assert chain(2) / chain(4) == pytest.approx(ratio, abs=0.01)


def test_dofs_move_the_named_way_on_both_sides(plan):
    pose = {f"{j}_{s}": v for s in "LR" for j, v in {
        "pip3": {"flexion": 60}, "wrist": {"deviation": 20}, "cmc1": {"abduction": 20}}.items()}
    res, sk, _, posed = build(plan, pose=pose, sex="F")
    for s, lateral in (("L", 1.0), ("R", -1.0)):
        rest_dip, dip = sk.joints[f"dip3_{s}"][:3, 3], posed.joints[f"dip3_{s}"][:3, 3]
        assert float(dip[2] - rest_dip[2]) > 5.0  # PIP flexion swings the finger palmar
        mcp, rest_mcp = posed.joints[f"mcp3_{s}"][:3, 3], sk.joints[f"mcp3_{s}"][:3, 3]
        assert float(mcp[0] - rest_mcp[0]) * lateral < -5.0  # ulnar deviation: toward the little finger
        m1, rest_m1 = posed.joints[f"mcp1_{s}"][:3, 3], sk.joints[f"mcp1_{s}"][:3, 3]
        assert float(m1[2] - rest_m1[2]) > 3.0  # thumb abduction: away from the palm (anterior)
    names = {j: {d["name"] for d in plan.get("joints", f"{j}_L")["dofs"]} for j in ("wrist", "cmc1", "mcp2", "pip2", "dip2", "ip1")}
    assert names == {"wrist": {"flexion", "deviation"}, "cmc1": {"flexion", "abduction", "rotation"},
                     "mcp2": {"flexion", "abduction"}, "pip2": {"flexion"}, "dip2": {"flexion"}, "ip1": {"flexion"}}
