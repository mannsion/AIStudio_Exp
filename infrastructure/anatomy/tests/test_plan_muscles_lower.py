"""The hip, thigh and leg muscle recipes of the human plan (plans/human/muscles/lower.json): every record well formed, every
attachment on a declared landmark, the masses adding up to Ward 2009 per hypertrophy group by sex (spec/muscles.md §3, §4), left
and right paths mirrored, and the hip's muscle limiters ending the straight-leg raise, abduction and extension in the average
ranges of spec/joints.md §4. Checks that need bones of regions not written yet skip."""

import json
import re

import pytest

torch = pytest.importorskip("torch")

from anatomy.plan import bones, muscles as Mu  # noqa: E402
from anatomy.plan.resolve import resolve  # noqa: E402
from anatomy.plan.schema import PLANS, load_plan  # noqa: E402
from anatomy.plan.skeleton import build_skeleton  # noqa: E402

FILE = PLANS / "human" / "muscles" / "lower.json"
RECORDS = json.loads(FILE.read_text())["records"]
IDS = [r["id"] for r in RECORDS]

# Ward 2009 pooled masses, g (spec/muscles.md §3), by the record that carries them and its group.
WARD = {
    "glutes": {"gluteus_maximus": 547.2, "gluteus_medius": 273.5},
    "thighs": {"psoas_major": 97.7, "iliacus": 113.7, "sartorius": 78.5, "rectus_femoris": 110.6, "vastus_lateralis": 375.9,
               "vastus_intermedius": 171.9, "vastus_medialis": 239.4, "gracilis": 52.5, "adductor_longus": 74.7,
               "adductor_brevis": 54.6, "adductor_magnus": 324.7, "biceps_femoris_long": 113.4, "biceps_femoris_short": 59.8,
               "semitendinosus": 99.7, "semimembranosus": 134.3},
    "calves": {"tibialis_anterior": 80.1, "extensor_hallucis_longus": 20.9, "extensor_digitorum_longus": 41.0,
               "peroneus_longus": 57.7, "peroneus_brevis": 24.2, "gastrocnemius": 113.5 + 62.2, "soleus": 275.8,
               "deep_posterior_leg": 58.4 + 20.3 + 38.9},
}
SEX_FACTOR = {"F": 0.875, "M": 7 / 6}  # 12 F / 9 M pooled, F = 0.75 M (spec/muscles.md §4)
HAMSTRINGS = ("biceps_femoris_long", "semitendinosus", "semimembranosus")
ADDUCTORS = ("adductor_longus", "adductor_brevis", "adductor_magnus", "pectineus", "gracilis")


def _refs(att):
    a = {"landmark": att} if isinstance(att, str) else att
    if "landmark" in a:
        return [a["landmark"].partition(".")[0]]
    if "line" in a:
        return [r.partition(".")[0] for r in a["line"]]
    return [a["point"]["bone"]]


NEEDED = sorted({b for r in RECORDS for h in r["heads"] for att in [h["origin"], h["insertion"], *h.get("via", [])]
                 for b in _refs(att)})


@pytest.fixture(scope="module")
def plan():
    return load_plan("human")


def _missing(plan):
    have = set(plan.bases("bones"))
    return [b for b in NEEDED if b not in have]


def _mine(issues):
    pat = re.compile(r"^muscles (%s)[:. ]" % "|".join(map(re.escape, IDS)))
    return [i for i in issues if pat.match(i)]


def _full_body(plan):
    missing = _missing(plan)
    if missing:
        pytest.skip(f"bones not in the plan yet: {', '.join(missing)}")
    res = resolve(plan, {})
    sk = build_skeleton(plan, res)
    bones.make_bones(plan, res, sk)
    return res, sk


def test_the_records_are_well_formed(plan):
    assert len(IDS) == len(set(IDS)) == 31
    have = set(plan.bases("bones")) | set(plan.bones)
    no_bone = re.compile(r"no bone '([^']+)'")
    issues = [i for i in _mine(Mu.validate_records(plan)) if not (no_bone.search(i) and no_bone.search(i).group(1) not in have)]
    assert issues == []
    groups = {r["id"]: r["group"] for r in RECORDS}
    assert set(groups.values()) == {"glutes", "thighs", "calves"}
    for rec in RECORDS:
        assert rec["sides"] == ["L", "R"]
        assert 1.0 <= rec["limits"]["max_length_factor"] <= 1.7


def test_every_attachment_resolves_on_the_bones(plan):
    missing = _missing(plan)
    if missing:
        pytest.skip(f"bones not in the plan yet: {', '.join(missing)}")
    assert _mine(Mu.validate_records(plan)) == []


@pytest.mark.parametrize("sex", ["F", "M"])
def test_the_volumes_add_up_to_ward_per_group(plan, sex):
    res = resolve(plan, {"sex": sex})
    recs = plan.bases("muscles")
    for group, ward in WARD.items():
        got = sum(float(Mu._target_volume(recs[m], res)) for m in ward)
        want = sum(ward.values()) * SEX_FACTOR[sex] / Mu.DENSITY * 1000.0
        assert got == pytest.approx(want, rel=0.15), group
        everything = sum(float(Mu._target_volume(recs[r["id"]], res)) for r in RECORDS if r["group"] == group)
        assert (everything - got) / everything < 0.35, group  # the estimated muscles stay a minor share


def test_left_and_right_paths_mirror(plan):
    res, sk = _full_body(plan)
    lengths = Mu.muscle_lengths(plan, res, sk)
    for m in IDS:
        left, right = lengths[f"{m}_L"], lengths[f"{m}_R"]
        assert bool(torch.isfinite(left).all()) and bool((left > 20.0).all()), m
        assert torch.allclose(left, right, rtol=1e-5, atol=1e-3), m


def _limit(plan, res, rest, ids, dof, sign, top):
    """The first angle (2° steps) at which any head of any of `ids` reaches its maximal length moving the left hip."""
    rec = plan.bases("muscles")
    ref = Mu.muscle_lengths(plan, res, rest)
    for a in range(2, top + 1, 2):
        sk = build_skeleton(plan, res, pose={"hip_L": {dof: sign * a}})
        sk.landmarks = rest.landmarks
        now = Mu.muscle_lengths(plan, res, sk)
        for m in ids:
            if bool((now[f"{m}_L"] >= ref[f"{m}_L"] * rec[m]["limits"]["max_length_factor"]).any()):
                return a
    return None


def test_the_hip_limiters_end_the_average_ranges(plan):
    res, sk = _full_body(plan)
    if "hip_L" not in plan.joints:
        pytest.skip("no hip joint in the plan yet")
    slr = _limit(plan, res, sk, HAMSTRINGS, "flexion", 1, 120)
    assert slr is not None and 65 <= slr <= 95  # straight-leg raise 70-90° (spec/joints.md §4)
    abd = _limit(plan, res, sk, ADDUCTORS, "abduction", 1, 70)
    assert abd is not None and 40 <= abd <= 55  # middle split 80-100° total
    ext = _limit(plan, res, sk, ("iliacus",), "flexion", -1, 50)
    assert ext is not None and 10 <= ext <= 35  # hip extension, the rear leg of a front split
