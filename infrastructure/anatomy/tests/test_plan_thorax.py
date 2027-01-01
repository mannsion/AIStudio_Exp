"""The thorax region: 24 ribs and the sternum on a temporary plan (the human plan's root and dials, the thorax fragments, and
stand-in t1-t12 segments on a straight stack providing the `costal` anchors). True ribs' cartilages end at their costal
notches; the cage's breadth and depth at the 4th-5th rib level are ANSUR's chest dims less the soft-tissue allowance; the cage
is symmetric, widest around ribs 7-9, indented by the spine; neighbouring ribs keep clear of each other."""

import json
import math
import shutil
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from anatomy.plan import bones, field as F, frames  # noqa: E402
from anatomy.plan.resolve import resolve  # noqa: E402
from anatomy.plan.schema import PlanError, ledger, load_plan, measure_issues  # noqa: E402
from anatomy.plan.skeleton import build_skeleton  # noqa: E402

D = torch.float64
HUMAN = Path(__file__).resolve().parents[1] / "anatomy" / "plans" / "human"
X = torch.tensor([-1.0, 1.0, 1.0], dtype=D)
LANDMARKS = {"head", "tubercle", "angle", "lateral_most", "anterior_end", "cartilage_end"}


def cage_plan(folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    species = json.loads((HUMAN / "plan.json").read_text())
    species["closure"] = {"stature": False}  # no skull in the stand-in plan
    (folder / "plan.json").write_text(json.dumps(species))
    (folder / "dials").mkdir()
    shutil.copy(HUMAN / "dials" / "identity.json", folder / "dials" / "identity.json")
    for kind in ("bones", "joints"):
        (folder / kind).mkdir()
        shutil.copy(HUMAN / kind / "thorax.json", folder / kind / "thorax.json")
    stand = [{"id": "trunk", "class": "segment", "frame": "root"}]
    joints = []
    for n in range(1, 13):
        stand.append({"id": f"t{n}", "class": "segment", "frame": {"joint": f"standin_t{n}"},
                      "anchors": {"superior": {"pos": [0, "24*stature_ratio", 0]}, "costal": {"pos": [18, 10, -10]}}})
        parent = "trunk" if n == 12 else f"t{n + 1}"
        joints.append({"id": f"standin_t{n}", "type": "fixed", "parent": parent, "child": f"t{n}",
                       "at": "origin" if n == 12 else "superior", "dofs": []})
    (folder / "bones" / "standin.json").write_text(json.dumps({"records": stand}))
    (folder / "joints" / "standin.json").write_text(json.dumps({"records": joints}))
    return load_plan(folder)


def build(tmp_path, sex="F"):
    plan = cage_plan(tmp_path / sex)
    res = resolve(plan, {"sex": sex})
    sk = build_skeleton(plan, res)
    made = bones.make_bones(plan, res, sk, dtype=D)
    return plan, res, sk, made


def lm(sk, ref):
    return sk.landmark(ref, posed=False)


def bony(made, sk, bone, part="bony"):
    node = made[bone].shape.meta[part]
    if bone.endswith("_R"):
        node = F.Mirror(node)
    return F.Transform(node, sk.rest[bone])


def test_the_cage_has_24_ribs_a_sternum_and_every_landmark(tmp_path):
    plan, res, sk, made = build(tmp_path)
    ribs = sorted(b for b, r in plan.bones.items() if r.get("class") == "rib")
    assert len(ribs) == 24
    assert set(ribs) == {f"rib{n}_{s}" for n in range(1, 13) for s in "LR"}
    for bone in ribs + ["sternum"]:
        assert set(made[bone].shape.landmarks) == set(plan.get("bones", bone)["landmarks"])
    assert set(made["rib4_L"].shape.landmarks) == LANDMARKS
    assert "thorax" not in made  # a measures record has no geometry
    for kind, base in (("bones", "thorax"), ("bones", "sternum"), ("bones", "rib4")):
        for name, m in plan.bases(kind)[base].get("dims", {}).items():
            assert measure_issues(m, f"{base}.{name}") == []
    rows = {(r["id"], r["field"]) for r in ledger(plan)}
    assert ("thorax", "dims.tissue_lateral") in rows and ("sternum", "dims.length") in rows
    assert ("thorax", "dims.chest_breadth") not in rows  # ANSUR, sourced


@pytest.mark.parametrize("sex", ["F", "M"])
def test_true_ribs_end_at_their_costal_notches(tmp_path, sex):
    plan, res, sk, made = build(tmp_path, sex)
    for n in range(1, 8):
        notch = sk.anchor("sternum", f"costal{n}", posed=False)[:3, 3]
        for side, p in (("L", notch), ("R", notch * X)):
            end = lm(sk, f"rib{n}_{side}.cartilage_end")
            assert float(torch.linalg.norm(end - p)) < 1.0, (n, side)
            assert float(made[f"rib{n}_{side}"].world.sdf(p[None])) < 0.0  # the cartilage reaches into the notch


@pytest.mark.parametrize("sex", ["F", "M"])
def test_cage_breadth_and_depth_at_the_nipple_level_are_the_chest_less_the_allowance(tmp_path, sex):
    plan, res, sk, made = build(tmp_path, sex)
    breadth_target = res.f("thorax.chest_breadth") - 2 * res.f("thorax.tissue_lateral")
    depth_target = res.f("thorax.chest_depth") - res.f("thorax.tissue_anterior") - res.f("thorax.tissue_posterior")
    assert res.f("thorax.cage_breadth") == pytest.approx(breadth_target)
    assert res.f("thorax.cage_depth") == pytest.approx(depth_target)
    front_dir = sk.rest["sternum"][2, 2]
    breadths, depths = [], []
    for n in (4, 5):
        left, right = lm(sk, f"rib{n}_L.lateral_most"), lm(sk, f"rib{n}_R.lateral_most")
        breadths.append(float(left[0] - right[0]))
        notch = sk.anchor("sternum", f"costal{n}", posed=False)[:3, 3]
        front = float(notch[2]) + res.f("sternum.body_half") * float(front_dir)
        depths.append(front - float(lm(sk, f"rib{n}_L.angle")[2]))
        for ref in ("lateral_most", "angle"):  # the landmarks lie on the rib's surface
            p = lm(sk, f"rib{n}_L.{ref}")
            assert abs(float(bony(made, sk, f"rib{n}_L").sdf(p[None]))) < 1.0, (n, ref)
    assert sum(breadths) / 2 == pytest.approx(breadth_target, abs=1.5)
    assert sum(depths) / 2 == pytest.approx(depth_target, abs=1.5)


def test_the_cage_is_widest_around_ribs_7_to_9_and_indented_by_the_spine(tmp_path):
    plan, res, sk, made = build(tmp_path)
    width = {n: 2 * float(lm(sk, f"rib{n}_L.lateral_most")[0]) for n in range(1, 13)}
    widest = max(width, key=width.get)
    assert widest in (7, 8, 9)
    assert width[1] < width[2] < width[3] < width[4] < width[5]
    assert width[widest] > width[11] > width[12]
    for n in range(1, 13):
        head = sk.anchor(f"t{n}", "costal", posed=False)[:3, 3]
        angle = lm(sk, f"rib{n}_L.angle")
        assert float(angle[2]) < float(head[2]) - 3  # the angle lies behind the head: the cage's kidney shape
        assert float(angle[0]) > float(head[0])
        # every rib descends forward from its head
        assert float(lm(sk, f"rib{n}_L.anterior_end")[1]) < float(head[1]) - 10


def test_left_and_right_ribs_mirror(tmp_path):
    plan, res, sk, made = build(tmp_path)
    for n in range(1, 13):
        for name in LANDMARKS:
            left, right = lm(sk, f"rib{n}_L.{name}"), lm(sk, f"rib{n}_R.{name}")
            assert torch.allclose(right, left * X, atol=1e-6), (n, name)
        p = lm(sk, f"rib{n}_L.lateral_most") + torch.tensor([-2.0, 0, 0], dtype=D)
        dl = float(made[f"rib{n}_L"].world.sdf(p[None]))
        dr = float(made[f"rib{n}_R"].world.sdf((p * X)[None]))
        assert dl == pytest.approx(dr, abs=1e-6) and dl < 0
    for name in ("jugular_notch", "sternal_angle", "xiphoid_tip"):
        assert abs(float(lm(sk, f"sternum.{name}")[0])) < 1e-9


def test_neighbouring_ribs_do_not_intersect(tmp_path):
    plan, res, sk, made = build(tmp_path)
    for n in range(1, 12):
        a, b = f"rib{n}_L", f"rib{n + 1}_L"
        for part, curve, radius, last in (("bony", "centerline", "radius", 11), ("cartilage", "cartilage", "cartilage_radius", 6)):
            if n > last:  # cartilages 8-10 join the one above by design
                continue
            pts = sk.point(a, made[a].shape.curves[curve], posed=False)
            gap = bony(made, sk, b, part).sdf(pts)
            assert float(gap.min()) > made[a].shape.meta[radius], (n, part)
            back = sk.point(b, made[b].shape.curves[curve], posed=False)
            assert float(bony(made, sk, a, part).sdf(back).min()) > made[b].shape.meta[radius], (n, part)


def test_false_ribs_join_the_cartilage_above(tmp_path):
    plan, res, sk, made = build(tmp_path)
    for n in (8, 9, 10):
        end = lm(sk, f"rib{n}_L.cartilage_end")
        assert float(bony(made, sk, f"rib{n - 1}_L", "cartilage").sdf(end[None])) < 0.0, n
    for n in (11, 12):
        tip = lm(sk, f"rib{n}_L.cartilage_end")
        assert float(torch.linalg.norm(tip - lm(sk, f"rib{n}_L.anterior_end"))) < 15.0  # a short free tip


@pytest.mark.parametrize("sex", ["F", "M"])
def test_the_sternum_hangs_at_t2_inclined_with_its_notches(tmp_path, sex):
    plan, res, sk, made = build(tmp_path, sex)
    jug = lm(sk, "sternum.jugular_notch")
    expected = frames.apply(sk.rest["t2"], torch.tensor([0.0, 0.0, res.f("thorax.jugular_z")], dtype=D))
    assert torch.allclose(jug, expected, atol=1e-9)
    down = -sk.rest["sternum"][:3, 1]
    tilt = math.degrees(math.acos(float(-down[1])))
    assert tilt == pytest.approx(res.f("sternum.inclination"), abs=1e-6) and float(down[2]) > 0  # lower end forward
    st = made["sternum"].world
    for name in ("jugular_notch", "sternal_angle"):
        assert abs(float(st.sdf(lm(sk, f"sternum.{name}")[None]))) < 1.5, name
    ys = [float(sk.anchor("sternum", f"costal{n}", posed=False)[1, 3]) for n in range(1, 8)]
    assert ys == sorted(ys, reverse=True)
    assert float(lm(sk, "sternum.xiphoid_tip")[1]) < ys[-1]
    # the sternoclavicular joint center sits in the clavicular notch: inside the carve, at the manubrium's corner
    cn = sk.anchor("sternum", "clavicular_notch", posed=False)[:3, 3]
    assert float(st.sdf(cn[None])) > 0.0
    below = cn - 0.07 * res.f("sternum.length") * sk.rest["sternum"][:3, 1]
    assert float(st.sdf(below[None])) < 0.0  # the manubrium goes on just below the notch


def test_the_tenth_rib_stands_near_ansurs_tenth_rib_height():
    try:
        plan = load_plan("human")
        res = resolve(plan, {"sex": "F"})
        sk = build_skeleton(plan, res)
    except PlanError as e:
        pytest.skip(f"the full human plan is not complete yet: {e}")
    made = bones.make_bones(plan, res, sk, dtype=D, only=["rib7", "rib8", "rib9", "rib10"])
    rib = made["rib10_L"].shape
    pts = torch.cat([rib.curves["centerline"], rib.curves["cartilage"]])
    low = float(sk.point("rib10_L", pts, posed=False)[:, 1].min()) - rib.meta["radius"]
    assert low == pytest.approx(res.f("thorax.tenth_rib_height"), abs=60.0)
