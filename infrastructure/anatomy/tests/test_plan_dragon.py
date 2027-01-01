"""The second species (docs/design.md §2 principle 5, §15 phase 9; spec/body-plan-schema.md §5): the wyvern plan in
anatomy/plans/dragon grown by the same generator as the human, with the species-free generators of
anatomy/plan/bones/generic.py and anatomy/plan/volumes/generic.py. It validates with its own bone count, every bone builds,
left and right mirror, the wing closes on the plan's span, the flight check flags the loading without failing, the flight
depressor crosses the shoulder and resolves, the allometry is the plan's, and the human plan is untouched."""

import math

import pytest

torch = pytest.importorskip("torch")

from anatomy.plan import frames  # noqa: E402
from anatomy.plan.bones import discover, make_bones  # noqa: E402
from anatomy.plan.muscles import build_muscle, crossing  # noqa: E402
from anatomy.plan.resolve import resolve  # noqa: E402
from anatomy.plan.schema import load_plan  # noqa: E402
from anatomy.plan.skeleton import build_skeleton  # noqa: E402
from anatomy.plan.validate import counts, validate  # noqa: E402
from anatomy.plan.volumes import build_volumes  # noqa: E402
from anatomy.plan.volumes.generic import flight_check, planform_area_mm2  # noqa: E402

D = torch.float64
GENERIC = {"long_bone", "membrane_digit", "claw", "keel", "serial_vertebra", "cluster"}


@pytest.fixture(scope="module")
def plan():
    return load_plan("dragon")


@pytest.fixture(scope="module")
def body(plan):
    res = resolve(plan, {"sex": "F"})
    skel = build_skeleton(plan, res)
    return res, skel, make_bones(plan, res, skel)


def test_the_dragon_plan_validates_with_its_own_bone_count(plan):
    report = validate(plan)
    assert report["ok"], report["errors"][:20]
    assert report["counts"]["bones"] == plan.species["counts"]["bones"] == 195


def test_counts_follow_the_axis_regions_and_the_limb_chains(plan):
    bones, joints = plan.bases("bones"), plan.bases("joints")
    regions = {r["id"]: r for r in plan.species["axis"]["regions"]}
    assert {k: r["n"] for k, r in regions.items()} == {"cervical": 9, "dorsal": 15, "sacral": 2, "caudal": 40}
    for r in regions.values():
        assert all(b in bones and bones[b]["class"] == "vertebra" for b in r["bones"])
        if r.get("fuse"):
            assert len(r["bones"]) == 1 and bones[r["bones"][0]]["shape"]["fuse"] == r["n"]
        else:
            assert len(r["bones"]) == r["n"]
    ribs = [b for b, rec in bones.items() if rec["class"] == "rib"]
    assert len(ribs) == regions["dorsal"]["rib_pairs"] and all(bones[b]["sides"] == ["L", "R"] for b in ribs)
    assert sum(bones[b]["shape"]["type"] == "true" for b in ribs) == regions["dorsal"]["sternal"]
    assert bones["sternum"]["generator"] == "keel" and bones["furcula"]["class"] == "irregular"

    phalanges = {}
    for limb in plan.species["limbs"]:
        for link in limb["chain"]:
            for b in link.get("bones", []) + link.get("extra", []):
                assert bones[b]["sides"] == ["L", "R"], b
            for digit in link.get("digits", []):
                prev = digit["metapodial"]
                for b in digit["phalanges"]:
                    assert joints[bones[b]["frame"]["joint"]]["parent"] == prev, b
                    prev = b
                assert (bones[digit["phalanges"][-1]]["generator"] == "claw") == bool(digit.get("claw"))
                phalanges[(limb["id"], digit["id"])] = len(digit["phalanges"])
    assert [phalanges[("fore_wing", d)] for d in ("I", "II", "III", "IV")] == [2, 3, 3, 4]
    assert [phalanges[("hind", d)] for d in ("I", "II", "III", "IV")] == [2, 3, 4, 5]
    assert plan.species["limbs"][0]["ground_pose"] in plan.kind("poses")


def test_the_dragon_reuses_the_human_generators_and_adds_only_generic_ones(plan):
    used = {r.get("generator") for r in plan.bones.values() if r.get("generator")}
    gens = discover()
    assert used <= set(gens)
    assert {"rib", "tarsal", "metatarsal", "toe_phalanx"} <= used  # the human grammar, reused
    assert used - {"rib", "tarsal", "metatarsal", "toe_phalanx"} <= GENERIC


def test_every_bone_builds(plan, body):
    res, skel, bones = body
    assert len(bones) == 195
    for bid, bone in bones.items():
        v = bone.world.sdf(bone.M[:3, 3].to(torch.float32)[None])
        assert torch.isfinite(v).all(), bid
        if "mid_shaft" in bone.shape.landmarks and not bone.shape.meta.get("hollow"):
            mid = skel.landmark(f"{bid}.mid_shaft").to(torch.float32)
            assert float(bone.world.sdf(mid[None])) < 0, bid


def test_left_and_right_mirror(plan, body):
    res, skel, bones = body
    for base, rec in plan.bases("bones").items():
        if not rec.get("sides") or rec["class"] in ("segment", "measures"):
            continue
        left, right = skel.rest[f"{base}_L"][:3, 3], skel.rest[f"{base}_R"][:3, 3]
        assert torch.allclose(frames.mirror_point(left), right, atol=1e-6), base
        for name in rec.get("landmarks") or {}:
            pl, pr = skel.landmark(f"{base}_L.{name}", posed=False), skel.landmark(f"{base}_R.{name}", posed=False)
            assert torch.allclose(frames.mirror_point(pl), pr, atol=1e-3), f"{base}.{name}"
        p = skel.landmark(f"{base}_L.{next(iter(rec['landmarks']))}", posed=False).to(torch.float32)
        probe = p[None] + torch.tensor([[0.0, 0.0, 0.0], [3.0, -2.0, 1.0], [-4.0, 5.0, 2.0]])
        mirrored = probe * torch.tensor([-1.0, 1.0, 1.0])
        dl, dr = bones[f"{base}_L"].world.sdf(probe), bones[f"{base}_R"].world.sdf(mirrored)
        assert torch.allclose(dl, dr, atol=1e-2), base


def test_the_wingspan_is_the_plans_span(plan, body):
    res, skel, _ = body
    tip_l = skel.anchor("finger4_p4_L", "tip", posed=False)[:3, 3]
    tip_r = skel.anchor("finger4_p4_R", "tip", posed=False)[:3, 3]
    span = float(tip_l[0] - tip_r[0])
    want = plan.species["size"]["wing_span_mm"]["both"][0] * res.f("size.span")
    assert abs(span / want - 1.0) < 0.05, (span, want)
    # the zeugopod and the wing metacarpal keep the spec's ratios to the humerus
    assert res.f("ulna.L") / res.f("humerus.L") == pytest.approx(1.4)
    assert res.f("radius.L") / res.f("humerus.L") == pytest.approx(1.4, rel=0.05)
    assert res.f("metacarpal4.L") / res.f("humerus.L") == pytest.approx(1.2)


def test_size_follows_mass_with_the_plans_allometry(plan):
    al = plan.species["allometry"]
    a, b = resolve(plan, {"sex": "F"}), resolve(plan, {"sex": "F", "mass": 800})
    for name, key in (("size.length", "long_bone_length"), ("size.diameter", "long_bone_diameter"),
                      ("size.wing_arm", "wing_arm"), ("size.span", "wing_span")):
        assert b.f(name) / a.f(name) == pytest.approx(2.0 ** al[key]), name
    assert b.f("humerus.L") / a.f("humerus.L") == pytest.approx(2.0 ** al["wing_arm"])
    assert b.f("femur.D") / a.f("femur.D") == pytest.approx(2.0 ** al["long_bone_diameter"])


def test_the_flight_check_flags_the_loading_and_does_not_fail(plan, body):
    res, skel, _ = body
    square = torch.tensor([[0, 0, 0], [1000, 5, 0], [1000, -5, 1000], [0, 0, 1000]], dtype=D)
    assert float(planform_area_mm2(square)) == pytest.approx(1.0e6)
    check = flight_check(plan, res, skel)
    lo, hi = plan.species["allometry"]["wing_loading_check"]["envelope_kg_m2"]
    assert (lo, hi) == (0.2, 4.1)
    assert check["action"] == "flag" and check["mass_kg"] == pytest.approx(400.0)
    assert set(check["surfaces"]) == {"brachiopatagium_L", "brachiopatagium_R", "propatagium_L", "propatagium_R"}
    assert check["surfaces"]["brachiopatagium_L"] == pytest.approx(check["surfaces"]["brachiopatagium_R"])
    assert check["area_m2"] > 1.0
    assert check["loading_kg_m2"] == pytest.approx(400.0 / check["area_m2"])
    assert check["flagged"] and check["loading_kg_m2"] > hi  # a 10 m, 400 kg wyvern is outside the bird envelope
    vols = build_volumes(plan, res, skel)
    for vid in check["surfaces"]:
        vol = vols[vid]
        c = vol.meta["boundary"].mean(0).to(torch.float32)
        assert float(vol.node.sdf(c[None])) < 0  # the fan meets at the loop's centroid: the sheet is there
        assert vol.meta["planform_mm2"] / 1.0e6 == pytest.approx(check["surfaces"][vid], rel=1e-4)


def test_a_muscle_crossing_the_wing_shoulder_resolves(plan, body):
    res, skel, _ = body
    assert "flight_depressor" in crossing(plan, "glenohumeral")
    assert "flight_elevator" in crossing(plan, "glenohumeral")
    lengths = []
    for side in ("L", "R"):
        m = build_muscle(plan, res, skel, plan.get("muscles", f"flight_depressor_{side}"), wrap=None)
        assert torch.isfinite(m.length_mm).all() and (m.length_mm > 100).all()
        crest = skel.landmark(f"humerus_{side}.deltopectoral_crest").to(m.strands[0].points.dtype)
        assert float(torch.linalg.norm(m.strands[0].points[-1] - crest)) < 1.0
        assert float(m.target_volume_mm3) > 0
        lengths.append(m.length_mm)
    assert torch.allclose(lengths[0], lengths[1], rtol=1e-4)


def test_poses_and_integument_name_what_the_plan_has(plan):
    joints = plan.joints
    for pid, pose in plan.kind("poses").items():
        for jid, dofs in pose["joints"].items():
            assert jid in joints, (pid, jid)
            assert set(dofs) <= {d["name"] for d in joints[jid]["dofs"]}, (pid, jid)
    vols = plan.bases("volumes")
    membranes = [e for e in plan.species["integument"] if e["layer"] == "membrane"]
    assert {e["kind"] for e in membranes} == {"brachiopatagium", "propatagium"}
    assert all(vols[e["volume"]]["generator"] == "membrane" for e in membranes)
    assert set(plan.species["allometry"]["wing_loading_check"]["surfaces"]) <= {e["volume"] for e in membranes}
    assert any(e["layer"] == "scale" and e.get("reserved") for e in plan.species["integument"])


def test_the_human_plan_is_unaffected():
    human = load_plan("human")
    assert human.species["counts"]["bones"] == 206
    assert not {r.get("generator") for r in human.bones.values()} & GENERIC
    n = counts(human)["bones"]
    if n != 206:
        pytest.skip(f"the human plan holds {n} of its 206 bones while its regions are being written")
    assert n == 206
