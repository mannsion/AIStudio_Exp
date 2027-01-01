"""The human hand and foot soft tissue (plans/human/muscles/hands_feet.json, plans/human/volumes/hands_feet.json; spec/muscles.md
§2–§4, spec/soft-tissue.md, spec/geometry.md §1): the intrinsic muscle inventory and its groups, the recipe format, every
attachment resolving on the hand and foot bones, the group masses against the reference totals, women's shares, mirror
symmetry and the joints the muscles cross; the pulps on the palmar/plantar face and the nails on the dorsal face of their own
distal phalanx, every digit's volumes clear of the neighbouring digit, the nail's free edge past the tip, and the heel,
forefoot and toe pads meeting the floor where the skin under them must. Built on a temporary plan holding the hand and foot
fragments, these two files and stand-in limbs (a `radius` segment providing `wrist`, a `tibia` segment providing `ankle`)."""

import json
import re
import shutil

import pytest

torch = pytest.importorskip("torch")

from anatomy.plan import bones, field as F, frames, muscles as Mu, volumes as V  # noqa: E402
from anatomy.plan.resolve import resolve  # noqa: E402
from anatomy.plan.schema import PLANS, is_measure, load_plan  # noqa: E402
from anatomy.plan.skeleton import build_skeleton  # noqa: E402

D = torch.float64
HUMAN = PLANS / "human"
MUSCLES = HUMAN / "muscles" / "hands_feet.json"
VOLUMES = HUMAN / "volumes" / "hands_feet.json"
NEEDED = [HUMAN / "bones" / "hand.json", HUMAN / "joints" / "hand.json", HUMAN / "bones" / "foot.json",
          HUMAN / "joints" / "foot.json"]
MREC = json.loads(MUSCLES.read_text())["records"]
VREC = json.loads(VOLUMES.read_text())["records"]
MIDS = {r["id"] for r in MREC}
VIDS = {r["id"] for r in VREC}

GROUPS = {
    "hands": {"abductor_pollicis_brevis", "flexor_pollicis_brevis", "opponens_pollicis", "adductor_pollicis",
              "abductor_digiti_minimi", "flexor_digiti_minimi_brevis", "opponens_digiti_minimi", "dorsal_interossei",
              "palmar_interossei", "lumbricals"},
    "feet": {"abductor_hallucis", "flexor_digitorum_brevis", "abductor_digiti_minimi_pedis", "quadratus_plantae",
             "extensor_digitorum_brevis"},
}
# Reference intrinsic masses in grams at the mean body, recalled from Jacobson 1992 (hand) and Kura 1997 (foot) cadaver
# dissections (UNVERIFIED; spec/muscles.md has no intrinsic totals yet); women ≈ 0.65 × (upper) and 0.75 × (lower) men.
TOTALS = {"hands": {"M": 39, "F": 25.5}, "feet": {"M": 53, "F": 40}}
SHARE = {"hands": (0.6, 0.7), "feet": (0.7, 0.8)}
SKIN_SOLE = 3.0  # skin/regions.json `sole`
HAND_DIGITS = {1: ("ip1", ["finger1_proximal", "finger1_distal"]),
               **{n: (f"dip{n}", [f"finger{n}_proximal", f"finger{n}_middle", f"finger{n}_distal"]) for n in range(2, 6)}}
FOOT_DIGITS = {1: ("ip_toe1", ["toe1_proximal", "toe1_distal"]),
               **{n: (f"dip_toe{n}", [f"toe{n}_proximal", f"toe{n}_middle", f"toe{n}_distal"]) for n in range(2, 6)}}


def _walk(v):
    if is_measure(v):
        yield v
    elif isinstance(v, dict):
        for x in v.values():
            yield from _walk(x)
    elif isinstance(v, list):
        for x in v:
            yield from _walk(x)


@pytest.fixture(scope="module")
def plan(tmp_path_factory):
    missing = [p.name for p in NEEDED if not p.is_file()]
    if missing:
        pytest.skip(f"hand or foot fragments not written yet: {', '.join(str(p) for p in missing)}")
    tmp = tmp_path_factory.mktemp("hands_feet_soft")
    species = json.loads((HUMAN / "plan.json").read_text())
    species["closure"] = {"stature": False}  # no spine or skull here
    (tmp / "plan.json").write_text(json.dumps(species))
    for kind in ("dials", "bones", "joints", "muscles", "volumes"):
        (tmp / kind).mkdir()
    shutil.copy(HUMAN / "dials" / "identity.json", tmp / "dials" / "identity.json")
    for region in ("hand", "foot"):
        shutil.copy(HUMAN / "bones" / f"{region}.json", tmp / "bones" / f"{region}.json")
        shutil.copy(HUMAN / "joints" / f"{region}.json", tmp / "joints" / f"{region}.json")
    shutil.copy(MUSCLES, tmp / "muscles" / "hands_feet.json")
    shutil.copy(VOLUMES, tmp / "volumes" / "hands_feet.json")
    (tmp / "bones" / "standin.json").write_text(json.dumps({"records": [
        {"id": "torso", "class": "segment", "frame": "root",
         "anchors": {"shoulder": {"pos": [180, 1400, 0]}, "knee": {"pos": [90, 480, 0]}}},
        {"id": "radius", "sides": ["L", "R"], "class": "segment", "frame": {"joint": "standin_arm"},
         "anchors": {"wrist": {"pos": [0, -560, 0]}}},
        {"id": "tibia", "sides": ["L", "R"], "class": "segment", "frame": {"joint": "standin_knee"},
         "anchors": {"ankle": {"pos": [0, -400, 0]}}}]}))
    (tmp / "joints" / "standin.json").write_text(json.dumps({"records": [
        {"id": "standin_arm", "sides": ["L", "R"], "type": "fixed", "parent": "torso", "child": "radius", "at": "shoulder",
         "rest": [0, 0, 10], "dofs": []},
        {"id": "standin_knee", "sides": ["L", "R"], "type": "fixed", "parent": "torso", "child": "tibia", "at": "knee",
         "dofs": []}]}))
    return load_plan(tmp)


_cache = {}


def body(plan, sex):
    if sex not in _cache:
        res = resolve(plan, {"sex": sex})
        sk = build_skeleton(plan, res)
        made = bones.make_bones(plan, res, sk, dtype=D)
        inner = F.Union([b.world for b in made.values()])
        gens = V.discover()
        vols = {}
        for vid, rec in plan.kind("volumes").items():
            for v in gens[rec["generator"]](V.VolumeContext(plan, res, sk, inner, rec, D)):
                vols[v.id] = v
        _cache[sex] = (res, sk, made, vols)
    return _cache[sex]


def inside(node, voxel=0.4):
    lo, hi = node.bounds()
    p, _ = F.grid_points(lo - 1.0, hi + 1.0, voxel, dtype=D)
    p = p[F.evaluate(node, p, 4.0) <= 0]
    assert p.shape[0] > 0
    return p


# ---------------------------------------------------------------------------------------------------------------- muscles


def test_inventory_and_groups():
    assert MIDS == set().union(*GROUPS.values())
    assert len(MREC) == len(MIDS)
    for r in MREC:
        assert r["id"] in GROUPS[r["group"]], r["id"]
        assert r["sides"] == ["L", "R"], r["id"]
        assert isinstance(r["homology"], str) and r["homology"], r["id"]
        assert 1.2 <= r["limits"]["max_length_factor"] <= 1.4, r["id"]
        for h in r["heads"]:
            assert ("tendon_mm" in h) != ("length_frac" in h["belly"]), (r["id"], h["id"])
    heads = {r["id"]: {h["id"] for h in r["heads"]} for r in MREC}
    assert len(heads["dorsal_interossei"]) == 4 and len(heads["palmar_interossei"]) == 3 and len(heads["lumbricals"]) == 4
    assert heads["flexor_digitorum_brevis"] == {"toe2", "toe3", "toe4", "toe5"}
    assert heads["extensor_digitorum_brevis"] == {"toe1", "toe2", "toe3", "toe4"}


def test_every_estimate_is_marked():
    for r in MREC + VREC:
        for m in _walk(r):
            assert m.get("src") or (m.get("unverified") is True and m.get("note")), r["id"]


def test_women_carry_their_share_of_male_mass():
    for r in MREC:
        m = r["volume"]["mass"]
        lo, hi = SHARE[r["group"]]
        assert lo <= m["F"][0] / m["M"][0] <= hi, r["id"]


def test_recipes_validate_on_the_hand_and_foot_bones(plan):
    ours = [i for i in Mu.validate_records(plan) if (m := re.match(r"muscles (\w+)", i)) and m.group(1) in MIDS]
    assert ours == []


def test_group_masses_match_the_reference_totals(plan):
    recs = plan.bases("muscles")
    for sex in ("F", "M"):
        res = resolve(plan, {"sex": sex})
        for group, want in TOTALS.items():
            got = sum(float(Mu.measure(res, recs[b]["volume"]["mass"], (b, "volume.mass"))) for b in GROUPS[group])
            assert got == pytest.approx(want[sex], rel=0.15), (sex, group)


def test_paths_resolve_and_mirror(plan):
    res, sk, _, _ = body(plan, "F")
    lengths = Mu.muscle_lengths(plan, res, sk)
    for b in MIDS:
        left, right = lengths[f"{b}_L"], lengths[f"{b}_R"]
        assert bool(torch.isfinite(left).all()) and bool((left > 5).all()), b
        assert torch.allclose(left, right, rtol=1e-6, atol=1e-6), b


@pytest.mark.parametrize("joint, movers", [
    ("mcp1", {"abductor_pollicis_brevis", "flexor_pollicis_brevis", "adductor_pollicis"}),
    ("mcp2", {"dorsal_interossei", "palmar_interossei", "lumbricals"}),
    ("mcp5", {"abductor_digiti_minimi", "flexor_digiti_minimi_brevis", "palmar_interossei", "lumbricals"}),
    ("mtp1", {"abductor_hallucis", "extensor_digitorum_brevis"}),
    ("pip_toe3", {"flexor_digitorum_brevis"}),
    ("mtp5", {"abductor_digiti_minimi_pedis", "flexor_digitorum_brevis"}),
])
def test_intrinsics_cross_the_joints_they_move(plan, joint, movers):
    assert movers <= set(Mu.crossing(plan, joint))
    assert "opponens_pollicis" not in Mu.crossing(plan, "mcp1")  # it stops on the first metacarpal


# ---------------------------------------------------------------------------------------------------------------- volumes


def test_volume_records_validate(plan):
    ours = [i for i in V.validate_records(plan) if (m := re.match(r"volumes (\w+)", i)) and m.group(1) in VIDS]
    assert ours == []
    tags = {r["id"]: r["tags"] for r in VREC}
    assert {k for k, t in tags.items() if t == ["nail"]} == {f"nail_finger{n}" for n in range(1, 6)} | {
        f"nail_toe{n}" for n in range(1, 6)}
    assert {k for k, t in tags.items() if t == ["pulp"]} == {f"pulp_finger{n}" for n in range(1, 6)} | {
        f"pulp_toe{n}" for n in range(1, 6)}
    assert {k for k, t in tags.items() if t == ["pad"]} == {"pad_thenar", "pad_hypothenar", "pad_palm_distal", "pad_heel",
                                                           "pad_forefoot"}


@pytest.mark.parametrize("sex", ["F", "M"])
def test_left_and_right_volumes_mirror(plan, sex):
    _, _, _, vols = body(plan, sex)
    assert {f"{b}_{s}" for b in VIDS for s in "LR"} == set(vols)
    for b in VIDS:
        left, right = inside(vols[f"{b}_L"].node).mean(0), inside(vols[f"{b}_R"].node).mean(0)
        assert torch.allclose(frames.mirror_point(left), right, atol=0.5), b


@pytest.mark.parametrize("sex", ["F", "M"])
@pytest.mark.parametrize("side", ["L", "R"])
def test_pulps_sit_palmar_and_nails_dorsal_on_their_own_phalanx(plan, sex, side):
    _, sk, _, vols = body(plan, sex)
    digits = [(f"finger{n}", j, f"finger{n}_distal", "tip") for n, (j, _) in HAND_DIGITS.items()] + \
             [(f"toe{n}", j, f"toe{n}_distal", f"toe{n}_tip") for n, (j, _) in FOOT_DIGITS.items()]
    for digit, joint, distal, tip in digits:
        a = sk.joints[f"{joint}_{side}"][:3, 3]
        axis = sk.landmark(f"{distal}_{side}.{tip}") - a
        length = torch.linalg.norm(axis)
        u = axis / length
        bed = sk.landmark(f"{distal}_{side}.nail_bed") - a
        dorsal = bed - (bed @ u) * u
        dorsal = dorsal / torch.linalg.norm(dorsal)
        for kind, sign in (("pulp", -1.0), ("nail", 1.0)):
            p = inside(vols[f"{kind}_{digit}_{side}"].node) - a
            c = p.mean(0)
            assert float(sign * (c @ dorsal)) > 1.0, (kind, digit, side)
            along = p @ u
            assert float(along.min()) > 0.0 and float(c @ u) < float(length), (kind, digit, side)
            if kind == "nail":  # the free edge just past the bone's tip, not past the fingertip pad
                assert 0.3 < float(along.max() - length) < 4.0, (digit, side)
                assert 0.4 * float(length) < float(along.max() - along.min()) < 1.1 * float(length), (digit, side)


@pytest.mark.parametrize("sex", ["F", "M"])
def test_every_digits_volumes_stay_off_its_neighbours(plan, sex):
    _, _, made, vols = body(plan, sex)
    for prefix, digits in (("finger", HAND_DIGITS), ("toe", FOOT_DIGITS)):
        for side in ("L", "R"):
            for n in range(1, 5):
                for here, there in ((n, n + 1), (n + 1, n)):
                    others = [made[f"{b}_{side}"].world for b in digits[there][1]] + \
                             [vols[f"{k}_{prefix}{there}_{side}"].node for k in ("pulp", "nail")]
                    neighbour = F.Union(others)
                    for k in ("pulp", "nail"):
                        p = inside(vols[f"{k}_{prefix}{here}_{side}"].node)
                        clear = float(F.evaluate(neighbour, p, 8.0).min())
                        assert clear > 0.5, (k, f"{prefix}{here}", f"{prefix}{there}", side, clear)


@pytest.mark.parametrize("sex", ["F", "M"])
def test_sole_pads_meet_the_floor_where_the_skin_must(plan, sex):
    _, sk, _, vols = body(plan, sex)
    for side in ("L", "R"):
        heel = float(sk.landmark(f"calcaneus_{side}.contact_heel")[1])
        assert heel == pytest.approx(plan.species["root"]["floor"], abs=1e-6)
        low = float(inside(vols[f"pad_heel_{side}"].node, 0.25)[:, 1].min())
        assert low == pytest.approx(SKIN_SOLE, abs=0.5), side
        low = float(inside(vols[f"pad_forefoot_{side}"].node, 0.25)[:, 1].min())
        assert low == pytest.approx(SKIN_SOLE, abs=0.5), side
        for n in range(1, 6):
            low = float(inside(vols[f"pulp_toe{n}_{side}"].node, 0.25)[:, 1].min())
            assert SKIN_SOLE - 0.5 < low < SKIN_SOLE + 3.0, (n, side)


@pytest.mark.parametrize("sex", ["F", "M"])
def test_palm_pads_lie_on_the_palm(plan, sex):
    _, sk, _, vols = body(plan, sex)
    for side in ("L", "R"):
        mcp3 = sk.joints[f"mcp3_{side}"][:3, 3]
        dorsal = sk.landmark(f"metacarpal3_{side}.knuckle") - mcp3
        dorsal = dorsal / torch.linalg.norm(dorsal)
        centre = {pad: inside(vols[f"{pad}_{side}"].node).mean(0) for pad in ("pad_thenar", "pad_hypothenar", "pad_palm_distal")}
        for pad, c in centre.items():
            assert float((c - mcp3) @ dorsal) < -3.0, (pad, side)  # on the palmar side of the hand
        thumb = 0.5 * (sk.joints[f"cmc1_{side}"][:3, 3] + sk.joints[f"mcp1_{side}"][:3, 3])
        little = 0.5 * (sk.joints[f"cmc5_{side}"][:3, 3] + sk.joints[f"mcp5_{side}"][:3, 3])
        assert torch.linalg.norm(centre["pad_thenar"] - thumb) < torch.linalg.norm(centre["pad_thenar"] - little), side
        assert torch.linalg.norm(centre["pad_hypothenar"] - little) < torch.linalg.norm(centre["pad_hypothenar"] - thumb), side
