"""The pelvis region of the human plan: hip joint centers from the inter-ASIS regression, the CT pelvic diameters and subpubic
angle by sex measured on the built landmarks, the acetabulum on the hip joint center, the S1 end plate's sacral slope and
pelvic incidence, and the declared landmarks, on a temporary plan of the pelvis fragments plus a stand-in femur."""

import json
import math
import shutil
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from anatomy.plan import bones, frames  # noqa: E402
from anatomy.plan.resolve import resolve  # noqa: E402
from anatomy.plan.schema import iter_measures, load_plan, measure_issues  # noqa: E402
from anatomy.plan.skeleton import build_skeleton  # noqa: E402

HUMAN = Path(__file__).resolve().parent.parent / "anatomy" / "plans" / "human"
D = torch.float64
FLIP = torch.tensor([-1.0, 1.0, 1.0], dtype=D)
MINE = {"pelvis", "hip_bone", "sacrum", "coccyx"}
# CT pelvimetry, living adults, PMC5768563 (spec/pelvis-genitalia.md §1): mean, sd
CT = {"F": {"inlet_transverse": (135.0, 8.5), "bispinous": (112.2, 9.2), "bituberous": (123.9, 10.4), "subpubic_angle": (132.0, 12.0)},
      "M": {"inlet_transverse": (126.8, 7.0), "bispinous": (93.6, 8.4), "bituberous": (103.5, 9.3), "subpubic_angle": (94.0, 12.0)}}
FEMUR = {"id": "femur", "class": "measures",
         "dims": {"head_diameter": {"F": [42.9, 3.1], "M": [48.9, 3.4], "src": "PMC5470124 (stand-in)", "scale": "B"}}}


def pelvis_plan(folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    species = json.loads((HUMAN / "plan.json").read_text())
    species["closure"] = {"stature": False}  # no spine or skull here to close the stature on
    (folder / "plan.json").write_text(json.dumps(species))
    for kind in ("bones", "joints", "dials"):
        (folder / kind).mkdir(exist_ok=True)
    shutil.copy(HUMAN / "bones" / "pelvis.json", folder / "bones" / "pelvis.json")
    shutil.copy(HUMAN / "joints" / "pelvis.json", folder / "joints" / "pelvis.json")
    shutil.copy(HUMAN / "dials" / "identity.json", folder / "dials" / "identity.json")
    (folder / "bones" / "zz_standin.json").write_text(json.dumps({"records": [FEMUR]}))
    return load_plan(folder)


def build(folder, make=True, **dials):
    plan = pelvis_plan(folder)
    res = resolve(plan, dials)
    sk = build_skeleton(plan, res)
    made = bones.make_bones(plan, res, sk, dtype=D) if make else {}
    return plan, res, sk, made


def world_curve(sk, made, bone, name):
    local = made[bone].shape.curves[name].to(D)
    if bone.endswith("_R"):
        local = local * FLIP
    return frames.apply(sk.rest[bone], local)


def angle(u, v):
    c = float((u @ v) / (torch.linalg.norm(u) * torch.linalg.norm(v)))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def test_the_pelvis_measures_are_well_formed(tmp_path):
    plan = pelvis_plan(tmp_path)
    issues = [i for kind, base, name, v in iter_measures(plan) if base in MINE for i in measure_issues(v, f"{base}.{name}")]
    assert issues == []
    assert {"hip_bone_L", "hip_bone_R", "sacrum", "coccyx", "pelvis"} <= set(plan.bones)


@pytest.mark.parametrize("sex", ["F", "M"])
def test_hip_joint_centres_follow_the_inter_asis_regression(tmp_path, sex):
    for hips in (1.0, 1.08):
        _, res, sk, _ = build(tmp_path / f"h{hips}", make=False, sex=sex, hips=hips)
        ia = res.f("pelvis.asis_width") * hips
        left, right = sk.rest["hip_bone_L"][:3, 3], sk.rest["hip_bone_R"][:3, 3]
        assert float(torch.linalg.norm(left - right)) == pytest.approx(2 * (10 + 0.329 * ia), abs=1e-6)
        assert torch.allclose(right, left * FLIP, atol=1e-9)
        assert torch.allclose(0.5 * (left + right), sk.rest["pelvis"][:3, 3], atol=1e-9)  # origin midway
        asis = sk.anchor("pelvis", "asis", posed=False)[:3, 3]
        mid_asis = 0.5 * (asis + asis * FLIP)
        # mm from mid-ASIS: Y lateral, Z superior, X anterior (spec/joints.md §1)
        expect = torch.tensor([10 + 0.329 * ia, -15 - 0.280 * ia, -4 - 0.178 * ia], dtype=D)
        assert torch.allclose(left - mid_asis, expect, atol=1e-6)


@pytest.mark.parametrize("sex", ["F", "M"])
def test_pelvic_diameters_match_the_ct_means(tmp_path, sex):
    _, res, sk, made = build(tmp_path, sex=sex)
    lm = lambda ref: sk.landmark(ref, posed=False)
    got = {
        "inlet_transverse": float(world_curve(sk, made, "hip_bone_L", "arcuate_line")[:, 0].max()
                                  - world_curve(sk, made, "hip_bone_R", "arcuate_line")[:, 0].min()),
        "bispinous": float(torch.linalg.norm(lm("hip_bone_L.ischial_spine") - lm("hip_bone_R.ischial_spine"))),
        "bituberous": float(torch.linalg.norm(lm("hip_bone_L.ischial_tuberosity") - lm("hip_bone_R.ischial_tuberosity"))),
    }
    rl = world_curve(sk, made, "hip_bone_L", "ischiopubic_ramus")
    rr = world_curve(sk, made, "hip_bone_R", "ischiopubic_ramus")
    got["subpubic_angle"] = angle(rl[1] - rl[0], rr[1] - rr[0])
    for name, value in got.items():
        mean, sd = CT[sex][name]
        assert abs(value - mean) <= sd, (name, value)
        assert value == pytest.approx(res.f(f"pelvis.{name}"), abs=1e-4), name
    # the inlet's AP diameter: symphysis top (inner edge) to the promontory
    s = frames.apply(sk.rest["pelvis"], torch.stack([torch.zeros((), dtype=D), res["pelvis.symph_top_y"], res["pelvis.inlet_z"]]))
    assert float(torch.linalg.norm(lm("sacrum.promontory") - s)) == pytest.approx(res.f("pelvis.inlet_ap"), abs=1e-6)
    # the outlet is wider in a woman; the inlet too
    assert (sex == "F") == (got["bituberous"] > 115)


def test_breadths_follow_the_hips_dial(tmp_path):
    _, _, sk1, _ = build(tmp_path / "a", sex="F", hips=1.0)
    _, _, sk2, _ = build(tmp_path / "b", sex="F", hips=1.1)
    for name in ("ischial_spine", "ischial_tuberosity", "asis"):
        w1 = 2 * float(sk1.landmark(f"hip_bone_L.{name}", posed=False)[0])
        w2 = 2 * float(sk2.landmark(f"hip_bone_L.{name}", posed=False)[0])
        assert w2 == pytest.approx(1.1 * w1, rel=1e-6), name


@pytest.mark.parametrize("sex", ["F", "M"])
def test_bicristal_breadth_of_the_bone_is_ansur_within_the_palpation_tissue(tmp_path, sex):
    # ANSUR palpates the crests, so the bone sits within a few mm of its reading (spec/skeleton.md §4.1: 273.3 F, 275.4 M)
    _, _, sk, _ = build(tmp_path, sex=sex)
    breadth = 2 * float(sk.landmark("hip_bone_L.iliac_tubercle", posed=False)[0])
    assert breadth == pytest.approx({"F": 273.3, "M": 275.4}[sex], abs=8.0)


@pytest.mark.parametrize("sex", ["F", "M"])
def test_acetabulum_sits_on_the_hip_centre_and_s1_has_the_sacral_slope(tmp_path, sex):
    _, res, sk, made = build(tmp_path, sex=sex)
    hl, hr = sk.rest["hip_bone_L"][:3, 3], sk.rest["hip_bone_R"][:3, 3]
    assert torch.allclose(sk.landmark("hip_bone_L.acetabulum_center", posed=False), hl, atol=1e-9)
    assert torch.allclose(sk.landmark("hip_bone_R.acetabulum_center", posed=False), hr, atol=1e-9)
    assert torch.allclose(sk.anchor("pelvis", "acetabulum", posed=False)[:3, 3], hl, atol=1e-9)
    r = res.f("femur.head_diameter") / 2 + res.f("hip_bone.cartilage_gap")
    assert float(made["hip_bone_L"].shape.meta["acetabulum_radius"]) == pytest.approx(r)
    assert float(made["hip_bone_L"].world.sdf(hl[None])) > 0  # the socket is open at the center

    M = sk.anchor("sacrum", "s1_superior", posed=False)
    n = M[:3, 1]
    assert math.degrees(math.acos(float(n[1]))) == pytest.approx(res.f("pelvis.sacral_slope"), abs=1e-6)
    assert float(n[2]) > 0  # the end plate faces up and forward
    u = M[:3, 3] - 0.5 * (hl + hr)
    incidence = angle(n, u)
    assert incidence == pytest.approx(res.f("pelvis.incidence"), abs=1e-6)
    assert abs(incidence - 51.0) <= 11.7
    assert math.degrees(math.atan2(-float(u[2]), float(u[1]))) == pytest.approx(res.f("pelvis.tilt"), abs=1e-6)
    assert torch.allclose(sk.landmark("sacrum.s1_center", posed=False), M[:3, 3], atol=1e-9)
    apex = sk.anchor("sacrum", "apex", posed=False)[:3, 3]
    assert torch.allclose(sk.landmark("sacrum.apex", posed=False), apex, atol=1e-6)
    assert torch.allclose(sk.rest["coccyx"][:3, 3], apex, atol=1e-9)
    assert float(sk.landmark("coccyx.tip", posed=False)[1]) < float(apex[1])


def test_declared_landmarks_are_exactly_those_generated_and_mirror(tmp_path):
    plan, _, sk, made = build(tmp_path, sex="F")
    assert set(made) == {"hip_bone_L", "hip_bone_R", "sacrum", "coccyx"}
    for bid, bone in made.items():
        rec = plan.get("bones", bid)
        assert set(bone.shape.landmarks) == set(rec["landmarks"]), bid
        assert set(bone.shape.curves) == set(rec.get("curves") or {}), bid
        for name, v in [*bone.shape.landmarks.items(), *bone.shape.curves.items()]:
            assert bool(torch.isfinite(v).all()), (bid, name)
    for name in plan.get("bones", "hip_bone_L")["landmarks"]:
        left = sk.landmark(f"hip_bone_L.{name}", posed=False)
        assert torch.allclose(sk.landmark(f"hip_bone_R.{name}", posed=False), left * FLIP, atol=1e-6), name
    for name in ("asis", "psis", "pubic_tubercle", "ischial_tuberosity", "ischial_spine"):
        assert torch.allclose(sk.landmark(f"hip_bone_L.{name}", posed=False), sk.anchor("pelvis", name, posed=False)[:3, 3],
                              atol=1e-6), name
    assert abs(float(sk.landmark("sacrum.promontory", posed=False)[0])) < 1e-9  # midline
