"""The foot region of the human body plan: 26 bones per foot, foot length and breadth against ANSUR II and its derived ratios,
heel and forefoot contacts on one floor plane, the medial arch above the lateral, toes side by side without touching, joint
signs and left/right symmetry. Built from a temporary plan: plan.json (stature closure off: no skull here), the identity dials,
the foot fragments and a stand-in tibia segment hanging from a root that provides `ankle`."""

import json
import math
import shutil
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from anatomy.plan import bones, field as F, frames  # noqa: E402
from anatomy.plan.resolve import resolve  # noqa: E402
from anatomy.plan.schema import load_plan  # noqa: E402
from anatomy.plan.skeleton import build_skeleton  # noqa: E402

D = torch.float64
HUMAN = Path(__file__).resolve().parent.parent / "anatomy" / "plans" / "human"
FOOT = ["talus", "calcaneus", "navicular", "cuboid", "cuneiform_medial", "cuneiform_intermediate", "cuneiform_lateral",
        *[f"metatarsal{i}" for i in range(1, 6)], "toe1_proximal", "toe1_distal",
        *[f"toe{i}_{p}" for i in range(2, 6) for p in ("proximal", "middle", "distal")]]
ANSUR_LENGTH = {"F": 246.3, "M": 271.2}


def toe_bones(n):
    return [f"toe{n}_{p}" for p in (("proximal", "distal") if n == 1 else ("proximal", "middle", "distal"))]


def foot_plan(folder: Path):
    species = json.loads((HUMAN / "plan.json").read_text())
    species["closure"] = {"stature": False}
    (folder / "plan.json").write_text(json.dumps(species))
    for kind in ("bones", "joints", "dials"):
        (folder / kind).mkdir()
    shutil.copy(HUMAN / "dials" / "identity.json", folder / "dials" / "identity.json")
    shutil.copy(HUMAN / "bones" / "foot.json", folder / "bones" / "foot.json")
    shutil.copy(HUMAN / "joints" / "foot.json", folder / "joints" / "foot.json")
    (folder / "bones" / "standin.json").write_text(json.dumps({"records": [
        {"id": "pelvis", "class": "segment", "frame": "root", "anchors": {"knee": {"pos": [90, 480, 0]}}},
        {"id": "tibia", "sides": ["L", "R"], "class": "segment", "frame": {"joint": "standin_knee"},
         "anchors": {"ankle": {"pos": [0, -400, 0]}}}]}))
    (folder / "joints" / "standin.json").write_text(json.dumps({"records": [
        {"id": "standin_knee", "sides": ["L", "R"], "type": "fixed", "parent": "pelvis", "child": "tibia", "at": "knee",
         "dofs": []}]}))
    return load_plan(folder)


_cache = {}


@pytest.fixture
def build(tmp_path_factory):
    def make(dials=None):
        key = json.dumps(dials or {}, sort_keys=True)
        if key not in _cache:
            plan = foot_plan(tmp_path_factory.mktemp("foot_plan"))
            res = resolve(plan, dials or {})
            skel = build_skeleton(plan, res)
            made = bones.make_bones(plan, res, skel, dtype=D)
            _cache[key] = (plan, res, skel, made)
        return _cache[key]
    return make


def local(skel, side, p):
    """A world point in the left-authored talus frame of a side (+X lateral, +Z toward the toes)."""
    q = frames.apply(frames.inverse(skel.rest[f"talus_{side}"]), p)
    return q * torch.tensor([-1.0, 1.0, 1.0], dtype=D) if side == "R" else q


def surface(made, bone, p):
    return float(made[bone].world.sdf(p[None].to(D))[0])


def test_26_bones_per_foot_with_every_landmark_declared(build):
    plan, res, skel, made = build()
    for side in ("L", "R"):
        ids = {r["base"] for r in plan.bones.values() if r.get("side") == side and r["base"] in FOOT and r["class"] != "measures"}
        assert ids == set(FOOT) and len(ids) == 26
        for b in FOOT:
            inst = f"{b}_{side}"
            assert inst in made
            declared = plan.get("bones", inst)["landmarks"]
            assert set(skel.landmarks[inst]) == set(declared), inst
            assert all(isinstance(v.get("skin_visible"), bool) for v in declared.values())


@pytest.mark.parametrize("sex", ["F", "M"])
def test_foot_length_matches_ansur(build, sex):
    plan, res, skel, made = build({"sex": sex})
    for side in ("L", "R"):
        heel = skel.landmark(f"calcaneus_{side}.heel_posterior", posed=False)
        tips = {n: skel.landmark(f"toe{n}_distal_{side}.toe{n}_tip", posed=False) for n in range(1, 6)}
        assert abs(surface(made, f"calcaneus_{side}", heel)) < 1.0
        for n, t in tips.items():
            assert abs(surface(made, f"toe{n}_distal_{side}", t)) < 1.0
        z = {n: float(local(skel, side, t)[2]) for n, t in tips.items()}
        assert max(z, key=z.get) == 1  # the hallux is the longest toe
        assert z[1] > z[2] > z[3] > z[4] > z[5]
        length = z[1] - float(local(skel, side, heel)[2]) + res.f("foot.heel_soft_tissue") + res.f("foot.toe_pulp")
        assert length == pytest.approx(ANSUR_LENGTH[sex], rel=0.03)


def test_breadth_across_the_metatarsal_heads_follows_the_ratio(build):
    plan, res, skel, made = build()
    for side in ("L", "R"):
        m1 = skel.landmark(f"metatarsal1_{side}.mt1_head", posed=False)
        m5 = skel.landmark(f"metatarsal5_{side}.mt5_head", posed=False)
        assert abs(surface(made, f"metatarsal1_{side}", m1)) < 1.0
        assert abs(surface(made, f"metatarsal5_{side}", m5)) < 1.0
        width = float(local(skel, side, m5)[0] - local(skel, side, m1)[0]) + 2 * res.f("foot.forefoot_soft_tissue")
        assert width == pytest.approx(0.376 * ANSUR_LENGTH["F"], rel=0.03)
        # the heads fan out medial to lateral with a gap between neighbours
        xs = [float(local(skel, side, skel.rest[f"toe{n}_proximal_{side}"][:3, 3])[0]) for n in range(1, 6)]
        assert xs == sorted(xs)


@pytest.mark.parametrize("dials", [{}, {"sex": "M", "feet": 1.08}, {"stature": 1500, "robusticity": 0.9}])
def test_heel_and_forefoot_contacts_lie_on_one_plane(build, dials):
    plan, res, skel, made = build(dials)
    for side in ("L", "R"):
        heights = []
        for b in FOOT:
            inst = f"{b}_{side}"
            for name, spec in (plan.get("bones", inst).get("anchors") or {}).items():
                if "contact" not in spec:
                    continue
                p = skel.anchor(inst, name, posed=False)[:3, 3]
                heights.append(float(p[1]) - float(spec["contact"]))
                assert abs(surface(made, inst, p)) < 1.5, (inst, name)
        assert len(heights) == 4  # heel, 1st and 5th metatarsal heads, hallux pulp
        assert max(heights) - min(heights) < 2.0
        assert min(heights) == pytest.approx(0.0, abs=1e-6)  # grounded: the lowest skin sits on the floor


def test_the_medial_arch_stands_above_the_lateral(build):
    plan, res, skel, made = build()
    for side in ("L", "R"):
        nt = skel.landmark(f"navicular_{side}.tuberosity", posed=False)
        assert abs(surface(made, f"navicular_{side}", nt)) < 1.0
        h = float(nt[1])
        assert h == pytest.approx(res.f("foot.arch_height"), abs=0.5)
        assert 33.0 < h < 47.0
        assert float(skel.landmark(f"cuboid_{side}.lateral", posed=False)[1]) < h - 10
        assert float(skel.landmark(f"talus_{side}.head", posed=False)[1]) > h
        base = local(skel, side, skel.rest[f"metatarsal1_{side}"][:3, 3])
        head = local(skel, side, skel.rest[f"toe1_proximal_{side}"][:3, 3])
        dv = head - base
        declination = math.degrees(math.atan2(-float(dv[1]), math.hypot(float(dv[0]), float(dv[2]))))
        assert 15.0 < declination < 25.0
        # the second metatarsal is the longest
        lengths = [float(made[f"metatarsal{i}_{side}"].shape.meta["length"]) for i in range(1, 6)]
        assert max(range(5), key=lambda i: lengths[i]) == 1


def test_toes_lie_side_by_side_without_touching(build):
    plan, res, skel, made = build()
    toes = {n: F.Union([made[f"{b}_L"].world for b in toe_bones(n)]) for n in range(1, 6)}
    for n in range(1, 5):
        a, b = toes[n], toes[n + 1]
        (alo, ahi), (blo, bhi) = a.bounds(), b.bounds()
        lo, hi = torch.maximum(alo, blo) - 3.0, torch.minimum(ahi, bhi) + 3.0
        assert bool((hi > lo).all()), f"toes {n} and {n + 1} are not side by side"
        p, _ = F.grid_points(lo, hi, 0.6, dtype=D)
        both = torch.maximum(a.sdf(p, 5.0), b.sdf(p, 5.0))
        closest = float(both.min())
        assert closest > 0.75, f"toes {n} and {n + 1} come within {2 * closest:.1f} mm"
        assert closest < 4.0, f"toes {n} and {n + 1} are {2 * closest:.1f} mm apart"


def test_joint_signs_move_the_foot_as_named(build):
    plan, res, skel, made = build()
    tip = {s: skel.landmark(f"toe1_distal_{s}.toe1_tip", posed=False) for s in ("L", "R")}
    up = build_skeleton(plan, res, pose={"ankle_L": {"dorsiflexion": 15}, "ankle_R": {"dorsiflexion": 15}})
    up.landmarks = skel.landmarks
    flex = build_skeleton(plan, res, pose={"mtp1_L": {"flexion": 30}, "mtp1_R": {"flexion": 30}})
    flex.landmarks = skel.landmarks
    inv = build_skeleton(plan, res, pose={"subtalar_L": {"inversion": 20}, "subtalar_R": {"inversion": 20}})
    for s, medial in (("L", -1.0), ("R", 1.0)):
        assert float(up.landmark(f"toe1_distal_{s}.toe1_tip")[1]) > float(tip[s][1]) + 20
        assert float(flex.landmark(f"toe1_distal_{s}.toe1_tip")[1]) < float(tip[s][1]) - 5
        sole = inv.bones[f"calcaneus_{s}"][:3, :3] @ torch.tensor([0.0, -1.0, 0.0], dtype=D)
        assert medial * float(sole[0]) > 0.15  # the sole turns toward the midline
    # the ankle and subtalar ranges are well formed and put the named motion positive
    for jid in ("ankle_L", "subtalar_L", "mtp1_L"):
        for dof in plan.get("joints", jid)["dofs"]:
            for lo, hi in dof["norm"].values():
                assert lo < 0 < hi


def test_left_and_right_feet_mirror_and_toe_out(build):
    plan, res, skel, made = build()
    flip = torch.tensor([-1.0, 1.0, 1.0], dtype=D)
    for b in FOOT:
        for name in skel.landmarks[f"{b}_L"]:
            pl = skel.landmark(f"{b}_L.{name}", posed=False)
            pr = skel.landmark(f"{b}_R.{name}", posed=False)
            assert torch.allclose(pl * flip, pr, atol=1e-6), (b, name)
        p = skel.landmark(f"{b}_L.{next(iter(skel.landmarks[f'{b}_L']))}", posed=False)
        assert surface(made, f"{b}_R", p * flip) == pytest.approx(surface(made, f"{b}_L", p), abs=1e-6)
    toe_out = res.f("foot.toe_out_deg")
    zl = skel.rest["talus_L"][:3, 2]
    zr = skel.rest["talus_R"][:3, 2]
    assert float(zl[0]) == pytest.approx(math.sin(math.radians(toe_out)), abs=1e-9)  # the left foot points out to the left
    assert float(zr[0]) == pytest.approx(-math.sin(math.radians(toe_out)), abs=1e-9)
