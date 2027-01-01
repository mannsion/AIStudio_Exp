"""The human shoulder, chest, arm and forearm muscle recipes (plans/human/muscles/upper.json; spec/muscles.md §2–§4): the
inventory and its hypertrophy groups, the recipe format, every attachment resolving on the human plan's bones, the group masses
at the mean dials against the reference totals, women's shares of men's masses, and left/right mirror symmetry of the paths.
Tests that need the real bones skip while the regions they attach to are still being written."""

import json
import re

import pytest

torch = pytest.importorskip("torch")

from anatomy.plan import bones, muscles as Mu  # noqa: E402
from anatomy.plan.resolve import resolve  # noqa: E402
from anatomy.plan.schema import PLANS, PlanError, is_measure, load_plan  # noqa: E402
from anatomy.plan.skeleton import build_skeleton  # noqa: E402

FILE = PLANS / "human" / "muscles" / "upper.json"
RECORDS = json.loads(FILE.read_text())["records"]
IDS = {r["id"] for r in RECORDS}

GROUPS = {
    "shoulders": {"deltoid", "supraspinatus", "infraspinatus", "teres_minor", "subscapularis"},
    "chest": {"pectoralis_major", "pectoralis_minor", "serratus_anterior"},
    "back": {"latissimus_dorsi", "teres_major"},
    "arms": {"coracobrachialis", "biceps_brachii", "brachialis", "triceps_brachii", "anconeus"},
    "forearms": {"brachioradialis", "pronator_teres", "flexor_carpi_radialis", "palmaris_longus", "flexor_carpi_ulnaris",
                 "flexor_digitorum_superficialis", "flexor_digitorum_profundus", "extensor_carpi_radialis_longus",
                 "extensor_carpi_radialis_brevis", "extensor_digitorum", "extensor_digiti_minimi", "extensor_carpi_ulnaris",
                 "supinator", "abductor_pollicis_longus", "extensor_pollicis_brevis", "extensor_pollicis_longus"},
}
# Reference group masses in grams at the mean body: young-adult MRI volumes × 1.056 g/cm³, recalled from Holzbaur 2007 shares
# (UNVERIFIED; spec/muscles.md has no upper-limb group totals yet); women ≈ 0.6 × men (spec/muscles.md §4).
TOTALS = {"shoulders": {"M": 1000, "F": 600}, "chest": {"M": 720, "F": 420}, "back": {"M": 450, "F": 260},
          "arms": {"M": 880, "F": 520}, "forearms": {"M": 700, "F": 420}}
FANS = {"deltoid", "pectoralis_major", "latissimus_dorsi", "serratus_anterior"}


def _atts(head):
    yield head["origin"]
    yield head["insertion"]
    yield from head.get("via") or []


def _bones(att):
    a = {"landmark": att} if isinstance(att, str) else att
    refs = [a["landmark"]] if "landmark" in a else list(a.get("line") or [])
    return {r.split(".")[0] for r in refs} | ({a["point"]["bone"]} if "point" in a else set())


NEEDED = {b for r in RECORDS for h in r["heads"] for a in _atts(h) for b in _bones(a)}


@pytest.fixture(scope="module")
def plan():
    try:
        p = load_plan("human")
    except PlanError as e:
        pytest.skip(f"the human plan does not load while its regions are written: {e}")
    missing = sorted(b for b in NEEDED if b not in p.bases("bones"))
    if missing:
        pytest.skip(f"bones not written yet: {', '.join(missing)}")
    return p


@pytest.fixture(scope="module")
def body(plan):
    res = resolve(plan, {})
    sk = build_skeleton(plan, res)
    bones.make_bones(plan, res, sk)
    return res, sk


def test_inventory_and_groups():
    assert IDS == set().union(*GROUPS.values())
    assert len(RECORDS) == len(IDS)
    for r in RECORDS:
        assert r["id"] in GROUPS[r["group"]], r["id"]
        assert r["sides"] == ["L", "R"], r["id"]
        assert isinstance(r["homology"], str) and r["homology"], r["id"]
        assert 1.05 <= r["limits"]["max_length_factor"] <= 1.8, r["id"]


def test_heads_follow_the_recipe_rules():
    for r in RECORDS:
        for h in r["heads"]:
            assert ("tendon_mm" in h) != ("length_frac" in h["belly"]), (r["id"], h["id"])
            assert "k" in h["belly"] or 0 < h["belly"]["max_pos"] < 1  # the Argon law (`k`) has its own symmetric peak
        if r["id"] in FANS:  # fanned sheets: several strands along an origin line, flat sections
            assert sum(h.get("strands", 1) for h in r["heads"]) >= 6, r["id"]
            assert all("line" in h["origin"] and 3 <= h["section"]["aspect"] <= 8 for h in r["heads"]), r["id"]
    biceps = next(r for r in RECORDS if r["id"] == "biceps_brachii")
    long = next(h for h in biceps["heads"] if h["id"] == "long")
    assert long["origin"]["landmark"] == "scapula.supraglenoid_tubercle"
    assert long["via"][0]["landmark"] == "humerus.bicipital_groove"
    assert {h["insertion"]["landmark"] for h in biceps["heads"]} == {"radius.radial_tuberosity"}


def test_every_estimate_is_marked():
    def walk(v):
        if is_measure(v):
            yield v
        elif isinstance(v, dict):
            for x in v.values():
                yield from walk(x)
        elif isinstance(v, list):
            for x in v:
                yield from walk(x)

    for r in RECORDS:
        for m in walk(r):
            assert m.get("src") or (m.get("unverified") is True and m.get("note")), r["id"]


def test_women_carry_sixty_percent_of_male_mass():
    for r in RECORDS:
        m = r["volume"]["mass"]
        assert 0.55 <= m["F"][0] / m["M"][0] <= 0.7, r["id"]


def test_recipes_validate_on_the_human_plan(plan):
    ours = [i for i in Mu.validate_records(plan) if (m := re.match(r"muscles (\w+)", i)) and m.group(1) in IDS]
    assert ours == []


def test_group_masses_match_the_reference_totals(plan):
    recs = {b: r for b, r in plan.bases("muscles").items() if b in IDS}
    for sex in ("F", "M"):
        res = resolve(plan, {"sex": sex})
        for group, want in TOTALS.items():
            got = sum(float(Mu.measure(res, recs[b]["volume"]["mass"], (b, "volume.mass"))) for b in GROUPS[group])
            hyp = float(res.get(f"dial.hyp_{group}", torch.ones(())))
            assert got * hyp == pytest.approx(want[sex], rel=0.15), (sex, group)


def test_paths_resolve_and_mirror(plan, body):
    res, sk = body
    lengths = Mu.muscle_lengths(plan, res, sk)
    for b in IDS:
        left, right = lengths[f"{b}_L"], lengths[f"{b}_R"]
        assert bool(torch.isfinite(left).all()) and bool((left > 5).all()), b
        assert torch.allclose(left, right, rtol=1e-6, atol=1e-6), b
