"""The trunk and neck muscle recipes (plans/human/muscles/trunk.json): their groups and layers, the volumes summed per hypertrophy
group against the trunk totals at the mean dials (and the women's upper-body share of spec/muscles.md §4), and, on the full human
plan once the bones they attach to exist, record validation, every attachment resolving to a finite path, and left/right mirror
symmetry of the attachment points."""

import json
import shutil
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from anatomy.plan import bones, muscles as Mu  # noqa: E402
from anatomy.plan.resolve import resolve  # noqa: E402
from anatomy.plan.schema import PlanError, load_plan  # noqa: E402
from anatomy.plan.skeleton import build_skeleton  # noqa: E402

HUMAN = Path(__file__).resolve().parents[1] / "anatomy" / "plans" / "human"
FILE = HUMAN / "muscles" / "trunk.json"
RECORDS = json.loads(FILE.read_text())["records"]
IDS = {r["id"] for r in RECORDS}

GROUP = {
    "neck": {"sternocleidomastoid", "splenius", "scalenes", "platysma", "trapezius_upper"},
    "back": {"trapezius_middle", "trapezius_lower", "rhomboid_major", "rhomboid_minor", "levator_scapulae", "iliocostalis",
             "longissimus", "spinalis", "multifidus", "rotatores", "quadratus_lumborum"},
    "core": {"rectus_abdominis", "external_oblique", "internal_oblique", "transversus_abdominis"},
    "chest": {"intercostales_externi", "intercostales_interni"},
}
# Per-side muscle mass (g) of each trunk group at the mean body: the recalled MRI/cadaver literature totals the recipes are held
# to (UNVERIFIED, spec/muscles.md §9: trunk volumes are still open); women from the upper-body share of spec/muscles.md §4.
TOTAL_G = {"M": {"neck": 257, "back": 980, "core": 680}, "F": {"neck": 164, "back": 638, "core": 437}}
FLIP = torch.tensor([-1.0, 1.0, 1.0], dtype=torch.float64)


def _small_plan(folder):
    (folder / "dials").mkdir(parents=True)
    (folder / "muscles").mkdir()
    shutil.copy(HUMAN / "plan.json", folder / "plan.json")
    shutil.copy(HUMAN / "dials" / "identity.json", folder / "dials" / "identity.json")
    shutil.copy(FILE, folder / "muscles" / "trunk.json")
    return load_plan(folder)


def _attachments(head):
    yield head["origin"]
    yield from head.get("via") or []
    yield head["insertion"]


def _bones_needed(plan):
    out = set()
    for base in IDS:
        for head in plan.bases("muscles")[base]["heads"]:
            for att in _attachments(head):
                out |= Mu._att_bones(plan, att)
    return out


def _full():
    try:
        plan = load_plan("human")
    except PlanError as e:
        pytest.skip(f"the full human plan does not load yet: {e}")
    missing = sorted(_bones_needed(plan) - set(plan.bases("bones")))
    if missing:
        pytest.skip(f"bones the trunk muscles attach to are not in the plan yet: {', '.join(missing)}")
    return plan


def test_every_trunk_muscle_is_paired_in_its_group_with_its_limits():
    assert IDS == set().union(*GROUP.values())
    for r in RECORDS:
        assert r["sides"] == ["L", "R"], r["id"]
        assert r["group"] in GROUP and r["id"] in GROUP[r["group"]], r["id"]
        assert 1.2 <= r["limits"]["max_length_factor"] <= 1.4, r["id"]
        assert isinstance(r["homology"], str) and r["homology"], r["id"]
        for h in r["heads"]:
            assert ("tendon_mm" in h) != ("length_frac" in h["belly"]), (r["id"], h["id"])
            if r["type"] in ("fan", "sheet"):
                assert h["section"]["aspect"] >= 3, (r["id"], h["id"])  # flat muscles are flat


def test_layers_put_the_deep_muscles_under_the_superficial_ones():
    layer = {r["id"]: r["layer"] for r in RECORDS}
    for deep, over in (("multifidus", "longissimus"), ("scalenes", "sternocleidomastoid"), ("splenius", "trapezius_upper"),
                       ("levator_scapulae", "trapezius_upper"), ("rhomboid_major", "trapezius_middle"),
                       ("transversus_abdominis", "internal_oblique"), ("internal_oblique", "external_oblique"),
                       ("sternocleidomastoid", "platysma"), ("quadratus_lumborum", "iliocostalis")):
        assert layer[deep] < layer[over], (deep, over)
    assert layer["platysma"] == layer["trapezius_upper"] == 4


def test_the_rectus_has_four_segments_between_three_intersections():
    rec = next(r for r in RECORDS if r["id"] == "rectus_abdominis")
    heads = rec["heads"]
    assert len(heads) == 4
    for lower, upper in zip(heads, heads[1:]):
        assert lower["insertion"] == upper["origin"]  # each intersection ends one block and starts the next
    assert heads[0]["origin"]["line"][-1] == "hip_bone.pubic_crest"
    assert heads[-1]["insertion"]["line"] == ["rib5.anterior_end", "rib6.anterior_end", "rib7.cartilage_end"]


def test_the_fans_spread_several_strands_along_their_lines():
    for r in RECORDS:
        if r["type"] == "fan":
            spread = [h for h in r["heads"] if h.get("strands", 1) >= 2 and ("line" in h["origin"] or "line" in h["insertion"])]
            assert spread, r["id"]
    upper = next(r for r in RECORDS if r["id"] == "trapezius_upper")["heads"][0]
    assert upper["origin"]["line"][0] == "skull.inion" and upper["insertion"]["line"][-1] == "scapula.acromion_tip"


@pytest.mark.parametrize("sex", ["F", "M"])
def test_group_volumes_add_up_to_the_trunk_totals_at_the_mean(tmp_path, sex):
    plan = _small_plan(tmp_path / "plan")
    res = resolve(plan, {"sex": sex})
    sums = {g: 0.0 for g in GROUP}
    for base, rec in plan.bases("muscles").items():
        sums[rec["group"]] += float(Mu._target_volume(rec, res))
    for g, grams in TOTAL_G[sex].items():
        assert sums[g] == pytest.approx(grams / Mu.DENSITY * 1000.0, rel=0.15), g


def test_women_carry_the_upper_body_share_of_mens_trunk_muscle(tmp_path):
    plan = _small_plan(tmp_path / "plan")
    f, m = resolve(plan, {"sex": "F"}), resolve(plan, {"sex": "M"})
    for base, rec in plan.bases("muscles").items():
        ratio = float(Mu._target_volume(rec, f)) / float(Mu._target_volume(rec, m))
        assert 0.6 <= ratio <= 0.7, base  # women ≈ 60–70 % of male upper-body muscle mass (spec/muscles.md §4)


def test_every_trunk_recipe_validates_on_the_human_plan():
    plan = _full()
    mine = [i for i in Mu.validate_records(plan) if i.split(":")[0].split(" head")[0].split(".")[0].removeprefix("muscles ") in IDS]
    assert mine == []


def test_every_attachment_resolves_and_left_and_right_mirror():
    plan = _full()
    try:
        res = resolve(plan, {"sex": "M"})
        sk = build_skeleton(plan, res)
    except PlanError as e:
        pytest.skip(f"the human skeleton does not build yet: {e}")
    bones.make_bones(plan, res, sk, dtype=torch.float64, only=sorted(_bones_needed(plan)))
    for base in sorted(IDS):
        left, right = plan.get("muscles", f"{base}_L"), plan.get("muscles", f"{base}_R")
        lengths = Mu._rest_paths(plan, res, sk, left, posed=False)
        assert bool(torch.isfinite(lengths).all()) and float(lengths.min()) > 20.0, base
        assert torch.allclose(Mu._rest_paths(plan, res, sk, right, posed=False), lengths, rtol=1e-6), base
        for hl, hr in zip(left["heads"], right["heads"]):
            n = int(hl.get("strands", 1))
            pl = Mu._controls(plan, res, sk, hl, "L", n, False)
            pr = Mu._controls(plan, res, sk, hr, "R", n, False)
            for (a, _), (b, _) in zip(pl, pr):
                assert torch.allclose(b.to(torch.float64), a.to(torch.float64) * FLIP, atol=1e-3), (base, hl["id"])
                assert bool((a[:, 0] > -1e-6).all()), (base, hl["id"])  # left muscles stay on the left (or the midline)
