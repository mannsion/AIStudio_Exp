"""The facial bones on a temporary plan: the human plan.json and dials, the face fragments, and stand-ins for the cranium
(a `skull` segment whose anchors are computed from the Thai craniometric means), C1 (`occiput`) and C3 (`hyoid_level`).
Checks the upper facial, nasal and orbital heights and breadths, the bizygomatic breadth, the mandible's bigonial breadth,
ramus height, gonial angle and condyles, the jaw's opening at the incisors, left/right symmetry and the sutural contacts."""

import json
import math
import shutil
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from anatomy.plan import bones, frames  # noqa: E402
from anatomy.plan.resolve import resolve  # noqa: E402
from anatomy.plan.schema import load_plan  # noqa: E402
from anatomy.plan.skeleton import build_skeleton  # noqa: E402

D = torch.float64
HUMAN = Path(__file__).resolve().parent.parent / "anatomy" / "plans" / "human"
FLIP = torch.tensor([-1.0, 1.0, 1.0], dtype=D)
SIDED = ["nasal", "maxilla", "lacrimal", "zygomatic", "palatine", "inferior_concha"]


def m(f, mm, sd=3.0):
    return {"F": [f, sd], "M": [mm, sd], "src": "test stand-in (head.md §1.2 Thai means)", "scale": "A"}


SKULL = {
    "id": "skull", "class": "segment", "frame": {"joint": "atlanto_occipital"},
    "dims": {
        "ZYB": m(124.7, 133.8), "BNL": m(93.1, 99.6), "NLH": m(48.8, 53.5), "NLB": m(25.6, 27.0), "OBB": m(38.2, 40.5),
        "OBH": m(33.6, 34.7), "EKB": m(92.8, 98.5), "DKB": m(19.5, 20.1), "NPH": m(64.0, 69.0),
        "bigonial": m(94.0, 101.0), "bicondylar": m(112.0, 118.0), "ramus_height": m(47.7, 49.4),
        "gonial_angle": m(126.3, 127.3),
    },
    "derived": {"oc_y": "28 + skull.OBH/2", "oc_x": "(skull.EKB/2 + skull.DKB/2)/2", "condyle_x": "skull.bicondylar/2 - 9.5"},
    "anchors": {
        "vertex": {"pos": [0, 140, 0]},
        "nasion": {"pos": [0, 50, "10 + sqrt(skull.BNL**2 - 45**2)"]},
        "dacryon": {"pos": ["skull.DKB/2", "skull.oc_y + 2.2", 85]},
        "orbit_center": {"pos": ["skull.oc_x", "skull.oc_y", 80]},
        "orbitale": {"pos": ["skull.oc_x + 2", "skull.oc_y - skull.OBH/2", 82]},
        "ectoconchion": {"pos": ["skull.EKB/2", "skull.oc_y",
                                 "85 - sqrt(skull.OBB**2 - (skull.EKB/2 - skull.DKB/2)**2 - 2.2**2)"]},
        "frontomalare": {"pos": ["skull.EKB/2 + 4", "skull.oc_y + 12", 72]},
        "zygomaticotemporal": {"pos": ["skull.ZYB/2 - 2", 20, 46]},
        "tmj_axis": {"pos": [0, 18, 4]},
        "sella": {"pos": [0, 42, 30]},
    },
}


def face_plan(tmp_path):
    plan = json.loads((HUMAN / "plan.json").read_text())
    plan["closure"] = {"stature": False}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    (tmp_path / "dials").mkdir()
    shutil.copy(HUMAN / "dials" / "identity.json", tmp_path / "dials" / "identity.json")
    for kind in ("bones", "joints"):
        (tmp_path / kind).mkdir()
        shutil.copy(HUMAN / kind / "face.json", tmp_path / kind / "face.json")
    (tmp_path / "bones" / "standin.json").write_text(json.dumps({"records": [
        {"id": "c3", "class": "segment", "frame": "root",
         "anchors": {"superior": {"pos": [0, 20, 0]}, "hyoid_level": {"pos": [0, 0, 35]}}},
        {"id": "c1", "class": "segment", "frame": {"joint": "atlas_standin"}, "anchors": {"occiput": {"pos": [0, 15, 0]}}},
        SKULL]}))
    (tmp_path / "joints" / "standin.json").write_text(json.dumps({"records": [
        {"id": "atlas_standin", "type": "fixed", "parent": "c3", "child": "c1", "at": "superior", "dofs": []},
        {"id": "atlanto_occipital", "type": "fixed", "parent": "c1", "child": "skull", "at": "occiput",
         "rest_world": [0, 0, 0], "dofs": []}]}))
    return load_plan(tmp_path)


def build(tmp_path, sex="F"):
    plan = face_plan(tmp_path)
    res = resolve(plan, {"sex": sex})
    sk = build_skeleton(plan, res)
    made = bones.make_bones(plan, res, sk, dtype=D)
    return plan, res, sk, made


def lm(sk, ref):
    return sk.landmark(ref, posed=False)


def anchor(sk, name):
    return sk.anchor("skull", name, posed=False)[:3, 3]


def test_every_facial_bone_is_made_with_its_declared_landmarks(tmp_path):
    plan, res, sk, made = build(tmp_path)
    want = {f"{b}_{s}" for b in SIDED for s in "LR"} | {"vomer", "mandible", "hyoid"}
    assert set(made) == want
    for bone, b in made.items():
        declared = set(plan.get("bones", bone)["landmarks"])
        assert set(b.shape.landmarks) == declared, bone
    assert made["maxilla_L"].shape.meta["upper_crest"].shape == (7, 3)
    assert made["mandible"].shape.meta["lower_crest"].shape == (7, 3)


@pytest.mark.parametrize("sex", ["F", "M"])
def test_upper_face_heights_and_breadths_match_the_skull_dims(tmp_path, sex):
    plan, res, sk, made = build(tmp_path, sex)
    n = anchor(sk, "nasion")
    close = lambda got, dim: abs(float(got) - res.f(f"skull.{dim}")) <= 0.03 * res.f(f"skull.{dim}")  # noqa: E731
    assert close(torch.linalg.norm(lm(sk, "maxilla_L.prosthion") - n), "NPH")
    assert close(torch.linalg.norm(lm(sk, "maxilla_L.nasospinale") - n), "NLH")
    assert close(torch.linalg.norm(lm(sk, "maxilla_L.alare") - lm(sk, "maxilla_R.alare")), "NLB")
    assert close(torch.linalg.norm(lm(sk, "lacrimal_L.dacryon_bone") - lm(sk, "zygomatic_L.ectoconchion_bone")), "OBB")
    assert close(2 * (anchor(sk, "orbit_center")[1] - lm(sk, "zygomatic_L.mid_infraorbital")[1]), "OBH")
    assert close(torch.linalg.norm(lm(sk, "zygomatic_L.zygion_bone") - lm(sk, "zygomatic_R.zygion_bone")), "ZYB")
    # the prosthion sits below the aperture, the aperture below the nasion
    assert float(lm(sk, "maxilla_L.prosthion")[1]) < float(lm(sk, "maxilla_L.nasospinale")[1]) < float(n[1])


@pytest.mark.parametrize("sex", ["F", "M"])
def test_mandible_matches_its_measures(tmp_path, sex):
    plan, res, sk, made = build(tmp_path, sex)
    mid_x = float(anchor(sk, "tmj_axis")[0])
    go, cdl, me = lm(sk, "mandible.gonion"), lm(sk, "mandible.condylion"), lm(sk, "mandible.menton")
    bigonial = 2 * (float(go[0]) - mid_x)
    assert bigonial == pytest.approx(res.f("skull.bigonial"), rel=0.03)
    assert float(torch.linalg.norm(cdl - go)) == pytest.approx(res.f("skull.ramus_height"), rel=0.03)
    a, b = (cdl - go)[1:], (me - go)[1:]  # sagittal projection, as an orthopantomogram reads it
    angle = math.degrees(math.acos(float((a @ b) / (torch.linalg.norm(a) * torch.linalg.norm(b)))))
    assert angle == pytest.approx(res.f("skull.gonial_angle"), abs=1.5)
    T = sk.anchor("skull", "tmj_axis", posed=False)
    want = T[:3, 3] + T[:3, 0] * res.f("skull.condyle_x")
    assert torch.allclose(lm(sk, "mandible.condyle"), want, atol=1e-3)
    assert float(made["mandible"].world.sdf(want[None])) < 0  # the condyle is solid there
    assert float(made["mandible"].world.sdf((want * FLIP + 2 * mid_x * torch.tensor([1.0, 0, 0], dtype=D))[None])) < 0
    assert float(go[1]) < float(cdl[1]) and float(me[1]) < float(go[1])


@pytest.mark.parametrize("sex", ["F", "M"])
def test_jaw_opening_25_degrees_opens_the_incisors_40_to_50_mm(tmp_path, sex):
    plan, res, sk, made = build(tmp_path, sex)
    local = made["mandible"].shape.landmarks["infradentale"].to(D)
    rest = frames.apply(sk.bones["mandible"], local)
    opened = build_skeleton(plan, res, pose={"tmj": {"opening": 25}})
    moved = frames.apply(opened.bones["mandible"], local)
    gap = float(torch.linalg.norm(moved - rest))
    assert 40.0 <= gap <= 50.0
    assert float(moved[1]) < float(rest[1]) - 30  # the chin drops
    forward = build_skeleton(plan, res, pose={"tmj": {"protrusion": 5}})
    assert float(frames.apply(forward.bones["mandible"], local)[2] - rest[2]) == pytest.approx(5.0, abs=1e-6)


def test_left_and_right_are_mirror_images(tmp_path):
    plan, res, sk, made = build(tmp_path)
    torch.manual_seed(0)
    lo, hi = torch.tensor([-80.0, -80.0, -20.0], dtype=D), torch.tensor([80.0, 100.0, 130.0], dtype=D)
    p = lo + torch.rand(20000, 3, dtype=D) * (hi - lo)
    for base in SIDED:
        for name in made[f"{base}_L"].shape.landmarks:
            assert torch.allclose(lm(sk, f"{base}_L.{name}") * FLIP, lm(sk, f"{base}_R.{name}"), atol=1e-6), (base, name)
        dl = made[f"{base}_L"].world.sdf(p, 5.0)
        dr = made[f"{base}_R"].world.sdf(p * FLIP, 5.0)
        near = dl < 5.0
        assert bool(near.any()) and bool(torch.isfinite(dl).all()), base
        assert torch.allclose(dl[near], dr[near], atol=1e-5), base
    for base in ("mandible", "vomer", "hyoid"):
        d0 = made[base].world.sdf(p, 5.0)
        d1 = made[base].world.sdf(p * FLIP, 5.0)
        near = d0 < 5.0
        assert torch.allclose(d0[near], d1[near], atol=1e-4), base


def test_facial_bones_meet_the_cranium_at_the_sutures(tmp_path):
    plan, res, sk, made = build(tmp_path)
    for name in ("nasion", "dacryon", "frontomalare", "zygomaticotemporal"):
        q = anchor(sk, name)[None]
        d = min(float(b.world.sdf(q)) for b in made.values())
        assert abs(d) <= 1.5, (name, d)
    # the zygomatic owns frontomalare and zygomaticotemporal; the nasal bone nasion; the lacrimal dacryon
    for bone, name in (("zygomatic_L", "frontomalare"), ("zygomatic_L", "zygomaticotemporal"), ("nasal_L", "nasion"),
                       ("lacrimal_L", "dacryon")):
        assert abs(float(made[bone].world.sdf(anchor(sk, name)[None]))) <= 1.5, (bone, name)


def test_the_hyoid_hangs_at_c3_level(tmp_path):
    plan, res, sk, made = build(tmp_path)
    c = lm(sk, "hyoid.body_center")
    want = sk.anchor("c3", "hyoid_level", posed=False)[:3, 3]
    assert torch.allclose(c, want, atol=1e-6)
    assert float(made["hyoid"].world.sdf(c[None])) < 0
    tip = lm(sk, "hyoid.greater_horn_tip")
    assert float(tip[2]) < float(c[2]) - 15 and float(tip[0]) > float(c[0]) + 20
