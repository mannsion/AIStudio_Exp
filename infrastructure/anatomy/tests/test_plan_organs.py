"""The organs of the human plan (anatomy/plan/volumes/organs.py, plans/human/volumes/organs.json): each organ's counted volume
against its record's target, the lungs' volume and apex, the lungs and the heart inside the ribcage, no organ inside a bone, the heart left of the midline, the total
visceral volume, the bowel following the visceral fat, and the build being deterministic; on the human plan's skeleton and
bones, the mean female and the mean male."""

import pytest

torch = pytest.importorskip("torch")

from anatomy.plan import body, field as F  # noqa: E402
from anatomy.plan.resolve import resolve  # noqa: E402
from anatomy.plan.schema import load_plan  # noqa: E402
from anatomy.plan.volumes import VolumeContext, discover  # noqa: E402
from anatomy.plan.volumes.organs import bone_layer, counted_ml  # noqa: E402

D = torch.float64
PLAN = load_plan("human")
BASES = ("liver", "spleen", "stomach", "pancreas", "heart", "kidney", "bladder", "lung", "viscera")
TOL = 0.15
_cache: dict = {}


def organs(sex="F", **dials):
    key = (sex, tuple(sorted(dials.items())))
    if key not in _cache:
        res = resolve(PLAN, {"sex": sex, **dials}, 0)
        build = body.grow(PLAN, res, {}, "skeleton", parts=("bone",), dtype=D)
        inner = F.Union([q.node for q in build.tissue])
        gens = discover()
        made = {}
        for rid, rec in PLAN.kind("volumes").items():
            if rec.get("base") in BASES:
                for v in gens[rec["generator"]](VolumeContext(PLAN, res, build.skel, inner, rec, D)):
                    made[v.id] = v
        _cache[key] = (res, build, inner, made)
    return _cache[key]


def target(res, vid):
    if vid.startswith("lung"):
        return float(res["lung.scaled_ml"]) * (0.45 if vid.endswith("L") else 0.55)
    if vid == "viscera":
        return float(res["viscera.scaled_bowel"]) + float(res["viscera.visceral_ml"])
    return float(res[f"{vid.split('_')[0]}.scaled_ml"])


def inner_organs(made):
    return {k: v for k, v in made.items() if "perirenal" not in k}


@pytest.mark.parametrize("sex", ["F", "M"])
def test_each_organ_holds_its_record_volume(sex):
    res, _, _, made = organs(sex)
    assert {"liver", "spleen", "stomach", "pancreas", "heart", "bladder", "viscera", "lung_L", "lung_R", "kidney_L",
            "kidney_R"} <= set(made)
    for vid, v in inner_organs(made).items():
        assert v.meta["organ"] is True and v.meta["density"] > 0 and not ({"carve", "surface", "bare", "nail"} & set(v.tags))
        ml = counted_ml(v.node, 3.0)
        assert ml == pytest.approx(target(res, vid), rel=TOL), vid


@pytest.mark.parametrize("sex", ["F", "M"])
def test_the_lungs_hold_a_resting_volume_and_reach_above_the_clavicle(sex):
    res, build, _, made = organs(sex)
    total = sum(counted_ml(made[f"lung_{s}"].node, 3.0) for s in "LR")
    lo = float(res["lung.volume_ml"]) - 2.0 * 350.0
    hi = float(res["lung.volume_ml"]) + 2.0 * 350.0
    assert lo * float(res["stature_ratio"]) ** 3 <= total <= hi * float(res["stature_ratio"]) ** 3
    for s in "LR":
        sc_y = float(build.skel.joints[f"sternoclavicular_{s}"][1, 3])
        top = float(made[f"lung_{s}"].node.bounds()[1][1])
        assert sc_y - 10.0 <= top <= sc_y + 60.0
    assert counted_ml(made["lung_R"].node, 3.0) > counted_ml(made["lung_L"].node, 3.0)


@pytest.mark.parametrize("sex", ["F", "M"])
def test_the_lungs_and_the_heart_stay_inside_the_ribcage(sex):
    from anatomy.plan.volumes.organs import ribcage

    res, build, inner, made = organs(sex)
    rec = PLAN.kind("volumes")["heart"]
    hull = ribcage(VolumeContext(PLAN, res, build.skel, inner, rec, D))
    assert hull is not None
    for vid in ("lung_L", "lung_R", "heart"):
        inset = float(PLAN.kind("volumes")["lung_L" if vid.startswith("lung") else vid]["shape"]["ribcage_inset_mm"])
        lo, hi = made[vid].node.bounds()
        P, _ = F.grid_points(lo, hi, 4.0, dtype=D)
        P = P[F.evaluate(made[vid].node, P, 4.0) < 0]
        # nothing of it bulges out of the ribcage: every point at least the chest wall's depth inside its hull
        assert float(F.evaluate(hull, P).max()) <= -inset + 1.0, vid


@pytest.mark.parametrize("sex", ["F", "M"])
def test_no_organ_lies_inside_a_bone(sex):
    _, _, inner, made = organs(sex)
    bones = bone_layer(inner)
    assert bones is not None
    for vid, v in made.items():
        lo, hi = v.node.bounds()
        pts, _ = F.grid_points(lo, hi, 5.0, dtype=D)
        inside = pts[F.evaluate(v.node, pts) < 0]
        assert inside.shape[0] > 0, vid
        assert float(F.evaluate(bones, inside).min()) >= -0.5, vid


@pytest.mark.parametrize("sex", ["F", "M"])
def test_the_heart_is_left_of_the_midline(sex):
    _, _, _, made = organs(sex)
    lo, hi = made["heart"].node.bounds()
    pts, _ = F.grid_points(lo, hi, 4.0, dtype=D)
    inside = pts[F.evaluate(made["heart"].node, pts) < 0]
    assert float(inside[:, 0].mean()) > 5.0  # +x is the left of the body
    liver = made["liver"].node.bounds()
    assert float(sum(liver[i][0] for i in (0, 1))) < float(sum(made["heart"].node.bounds()[i][0] for i in (0, 1)))


@pytest.mark.parametrize("sex", ["F", "M"])
def test_the_visceral_organs_sum_to_a_plausible_volume(sex):
    res, _, _, made = organs(sex)
    names = ("liver", "spleen", "stomach", "pancreas", "viscera", "kidney_L", "kidney_R")
    expect = sum(target(res, n) for n in names)
    total = sum(counted_ml(made[n].node, 3.0) for n in names)
    assert total == pytest.approx(expect, rel=TOL)
    assert 3500.0 < total < 8500.0


def test_the_bowel_deepens_with_the_visceral_fat_dial():
    res, _, _, made = organs("F")
    more_res, _, _, more = organs("F", visceral=2.0)
    assert float(more_res["viscera.visceral_ml"]) == pytest.approx(2.0 * float(res["viscera.visceral_ml"]))
    assert counted_ml(more["viscera"].node, 3.0) > counted_ml(made["viscera"].node, 3.0)


def test_the_build_is_deterministic():
    _, build, inner, made = organs("F")
    res = resolve(PLAN, {"sex": "F"}, 0)
    rec = PLAN.kind("volumes")["liver"]
    again = discover()[rec["generator"]](VolumeContext(PLAN, res, build.skel, inner, rec, D))[0]
    pts = torch.tensor([[0.0, 1100.0, 20.0], [-60.0, 1150.0, 40.0], [30.0, 1000.0, 10.0]], dtype=D)
    assert torch.equal(F.evaluate(again.node, pts), F.evaluate(made["liver"].node, pts))
    assert again.meta["measured_ml"] == made["liver"].meta["measured_ml"]
