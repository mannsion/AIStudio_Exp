"""The spine region of the human plan (bones/spine.json, joints/spine.json, plan/bones/vertebra.py): per-level body heights
against the tables, regional curvature from the frames, the C7 plumb line over the sacrum, neighbours that meet only through
their discs and facet gaps, the costal anchors and the stature closure, on a temporary plan holding the spine fragments plus
stand-ins for the pelvis (with the floor contact), the sacrum (`s1_superior`) and the skull (`vertex`)."""

import json
import math
import shutil

import pytest

torch = pytest.importorskip("torch")

from anatomy.plan import bones, field as F, frames  # noqa: E402
from anatomy.plan.resolve import resolve  # noqa: E402
from anatomy.plan.schema import PLANS, load_plan  # noqa: E402
from anatomy.plan.skeleton import anchor_local, build_skeleton  # noqa: E402

D = torch.float64
HUMAN = PLANS / "human"
LEVELS = ["c1", "c2"] + [f"c{i}" for i in range(3, 8)] + [f"t{i}" for i in range(1, 13)] + [f"l{i}" for i in range(1, 6)]
SACRAL_SLOPE = 38.1  # spec/skeleton.md §6.3
S1_DEPTH = 35.0

# anterior / posterior body heights, mm: Busscher 2010 C3–T12 (spec/skeleton.md §6.1, male), pooled lumbar table L1–L5 with
# the male L5 anterior height (§6.2)
TABLE_M = {"c3": (14.2, 15.1), "c4": (14.5, 14.6), "c5": (13.4, 14.2), "c6": (14.0, 13.9), "c7": (15.7, 15.9),
           "t1": (17.3, 18.8), "t2": (17.9, 19.1), "t3": (19.3, 19.6), "t4": (19.9, 20.6), "t5": (19.1, 21.0), "t6": (19.1, 21.7),
           "t7": (19.8, 22.4), "t8": (20.1, 22.7), "t9": (21.4, 23.7), "t10": (23.3, 25.3), "t11": (24.2, 27.1),
           "t12": (25.6, 28.5), "l1": (24.5, 26.6), "l2": (25.8, 27.0), "l3": (26.8, 26.7), "l4": (26.9, 25.8), "l5": (28.5, 24.1)}
CURVES = {"F": (59.0, 30.0, 19.6), "M": (52.5, 30.0, 15.8)}  # lumbar lordosis, thoracic kyphosis, C2–C7 lordosis (§6.3; the auto dials unset)


def spine_plan(tmp_path):
    for rel in ("plan.json", "dials/identity.json", "dials/skeleton.json", "bones/spine.json", "joints/spine.json"):
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(HUMAN / rel, dst)
    (tmp_path / "bones" / "standin.json").write_text(json.dumps({"records": [
        {"id": "pelvis", "class": "segment", "frame": "root",
         "anchors": {"sacrum": {"pos": [0, "0.045*stature", -35]},
                     "floor": {"pos": [0, "-0.52*stature", 0], "contact": True}}},
        {"id": "sacrum", "class": "segment", "frame": {"joint": "sacrum_fix"},
         "anchors": {"s1_superior": {"pos": [0, 0, 0], "rot": [SACRAL_SLOPE, 0, 0]}}},
        {"id": "skull", "class": "segment", "frame": {"joint": "atlanto_occipital"},
         "anchors": {"vertex": {"pos": [0, "0.075*stature", 10]}}}]}))
    (tmp_path / "joints" / "standin.json").write_text(json.dumps({"records": [
        {"id": "sacrum_fix", "type": "fixed", "parent": "pelvis", "child": "sacrum", "at": "sacrum", "dofs": []},
        {"id": "atlanto_occipital", "type": "fixed", "parent": "c1", "child": "skull", "at": "occiput",
         "rest_world": [0, 0, 0], "dofs": []}]}))
    return load_plan(tmp_path)


def tilt(M, beta=0.0):
    """Forward tilt (degrees) of a frame's +Y, or of its superior endplate normal when `beta` is the level's wedge."""
    b = math.radians(beta)
    v = M[:3, :3].to(D) @ torch.tensor([0.0, math.cos(b), math.sin(b)], dtype=D)
    return math.degrees(math.atan2(float(v[2]), float(v[1])))


def height_at(node, z):
    """The body's height along the vertical line x = 0 at depth z (local frame), from inside samples."""
    step = 0.05
    y = torch.arange(-15.0, 60.0, step, dtype=D)
    p = torch.stack([torch.zeros_like(y), y, torch.full_like(y, z)], 1)
    return float((node.sdf(p) < 0).sum()) * step


def test_body_heights_at_the_mean_dials_match_the_tables(tmp_path):
    plan = spine_plan(tmp_path)
    res = resolve(plan, {"sex": "M"})
    sk = build_skeleton(plan, res)
    c = res.f("closure.stature")
    assert 0.85 < c < 1.15
    made = bones.make_bones(plan, res, sk, dtype=D, only=list(TABLE_M))
    for lvl, (ha, hp) in TABLE_M.items():
        node = made[lvl].shape.node
        half = 0.5 * min(res.f(f"{lvl}.depth_superior"), res.f(f"{lvl}.depth_inferior")) - 3.0
        assert height_at(node, half) == pytest.approx(ha * c, rel=0.10), (lvl, "anterior")
        assert height_at(node, -half) == pytest.approx(hp * c, rel=0.10), (lvl, "posterior")


def test_the_dials_reach_the_heights(tmp_path):
    plan = spine_plan(tmp_path)
    base = resolve(plan, {"sex": "F"})
    torso = resolve(plan, {"sex": "F", "torso": 1.1})
    neck = resolve(plan, {"sex": "F", "neck": 1.1})
    assert torso.f("l3.ha") / base.f("l3.ha") == pytest.approx(1.1)
    assert torso.f("t6.disc_above") / base.f("t6.disc_above") == pytest.approx(1.1)
    assert torso.f("c5.ha") == pytest.approx(base.f("c5.ha"))
    assert neck.f("c5.hp") / base.f("c5.hp") == pytest.approx(1.1)
    assert neck.f("c1.hl") / base.f("c1.hl") == pytest.approx(1.1)
    assert neck.f("l3.ha") == pytest.approx(base.f("l3.ha"))


@pytest.mark.parametrize("sex", ["F", "M"])
def test_regional_curvature_from_the_frames_matches_the_records(tmp_path, sex):
    plan = spine_plan(tmp_path)
    res = resolve(plan, {"sex": sex})
    sk = build_skeleton(plan, res)
    ll, tk, cl = CURVES[sex]
    assert (res.f("spine.lumbar_lordosis"), res.f("spine.thoracic_kyphosis"), res.f("spine.cervical_lordosis")) == (ll, tk, cl)
    s1 = tilt(sk.anchor("sacrum", "s1_superior", posed=False))
    assert s1 - tilt(sk.rest["l1"], res.f("l1.wedge")) == pytest.approx(ll, abs=1e-6)
    assert tilt(sk.rest["t4"], res.f("t4.wedge")) - tilt(sk.rest["t12"]) == pytest.approx(tk, abs=1e-6)
    assert tilt(sk.rest["c7"]) - tilt(sk.rest["c2"]) == pytest.approx(cl, abs=1e-6)
    assert s1 - tilt(sk.rest["l4"], res.f("l4.wedge")) > 0.6 * ll  # most of the lordosis sits at L4–S1


@pytest.mark.parametrize("sex", ["F", "M"])
def test_the_c7_plumb_line_falls_over_the_sacrum(tmp_path, sex):
    plan = spine_plan(tmp_path)
    res = resolve(plan, {"sex": sex})
    sk = build_skeleton(plan, res)
    c7 = frames.apply(sk.rest["c7"], torch.tensor([0.0, 0.5 * res.f("c7.hc"), 0.0], dtype=D))
    corner = frames.apply(sk.anchor("sacrum", "s1_superior", posed=False), torch.tensor([0.0, 0.0, -0.5 * S1_DEPTH], dtype=D))
    assert abs(float(c7[2] - corner[2])) <= 30.0
    assert float(c7[1]) > float(corner[1]) + 300.0


@pytest.mark.parametrize("sex", ["F", "M"])
def test_neighbours_touch_only_through_discs_and_facet_gaps(tmp_path, sex):
    plan = spine_plan(tmp_path)
    res = resolve(plan, {"sex": sex})
    sk = build_skeleton(plan, res)
    made = bones.make_bones(plan, res, sk, dtype=torch.float32, only=LEVELS)
    assert set(made) == set(LEVELS)
    for b in LEVELS:
        assert set(made[b].shape.landmarks) == set(plan.get("bones", b)["landmarks"]), b
    for upper, lower in zip(LEVELS[:-1], LEVELS[1:]):
        a, b = made[upper].world, made[lower].world
        (la, ha), (lb, hb) = a.bounds(), b.bounds()
        lo, hi = torch.maximum(la, lb), torch.minimum(ha, hb)
        if bool((hi <= lo).any()):
            continue
        p, _ = F.grid_points(lo, hi, 1.5)
        inside = F.evaluate(a, p, band=2.0) < 0
        if not bool(inside.any()):
            continue
        both = F.evaluate(b, p[inside], band=2.0) < -0.3
        assert int(both.sum()) == 0, (upper, lower, int(both.sum()))


def test_every_thoracic_vertebra_has_a_costal_anchor_clear_of_bone(tmp_path):
    plan = spine_plan(tmp_path)
    res = resolve(plan, {"sex": "F"})
    sk = build_skeleton(plan, res)
    names = [f"t{n}" for n in range(1, 13)]
    made = bones.make_bones(plan, res, sk, dtype=D, only=names)
    for n, t in enumerate(names, 1):
        A = anchor_local(plan, res, t, "costal")
        assert torch.allclose(A[:3, :3], torch.eye(3, dtype=D))
        x, y, z = (float(v) for v in A[:3, 3])
        assert x > 0.3 * res.f(f"{t}.width_superior") and z < 0
        if 2 <= n <= 9:  # the demifacet at the upper posterolateral corner
            assert y == pytest.approx(res.f(f"{t}.hc") - z * math.tan(math.radians(res.f(f"{t}.wedge"))), abs=1e-6)
        else:
            assert 0 < y < res.f(f"{t}.hp")
        d = float(made[t].shape.node.sdf(A[None, :3, 3]))
        assert 5.0 <= d <= 9.0, (t, d)  # a rib head of radius 5 fits, and the facet is on this body
        assert sk.anchor(t, "costal", posed=False).shape == (4, 4)
    for name in ("c1.occiput", "c3.hyoid_level"):
        bone, _, anchor = name.partition(".")
        assert sk.anchor(bone, anchor, posed=False).shape == (4, 4)


def test_the_stature_closure_scales_the_column(tmp_path):
    plan = spine_plan(tmp_path)
    out = {}
    for st in (1550.0, 1720.0):
        res = resolve(plan, {"sex": "F", "stature": st})
        sk = build_skeleton(plan, res)
        top = sk.anchor("skull", "vertex", posed=False)[1, 3] + plan.species["root"]["scalp"]
        assert float(top) == pytest.approx(st, abs=0.05)
        column = float(torch.linalg.norm(sk.anchor("c2", "superior", posed=False)[:3, 3] - sk.rest["l5"][:3, 3]))
        out[st] = (res.f("closure.stature"), res.f("stature_ratio"), column, res.f("l3.ha"))
    (c1, r1, col1, h1), (c2, r2, col2, h2) = out[1550.0], out[1720.0]
    assert h2 / h1 == pytest.approx(c2 * r2 / (c1 * r1), rel=1e-9)  # every height carries closure × stature
    assert col2 / col1 == pytest.approx(c2 * r2 / (c1 * r1), rel=0.02)
    assert col2 > col1
