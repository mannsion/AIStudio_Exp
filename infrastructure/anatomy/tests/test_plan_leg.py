"""The leg region of the human plan: femur, patella, tibia and fibula records, the hip, knee, patellofemoral and tibiofibular
joints, and their generators, on a temporary plan holding plan.json, the identity dials, the leg fragments and a stand-in
pelvis segment with the `acetabulum` anchor. Lengths against the data, the neck-shaft angle and anteversion measured from
landmarks, femoral obliquity, tibial torsion, the patella in its groove, the knee's cartilage gap, Trotter & Gleser and
left/right symmetry."""

import json
import math
import shutil
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from anatomy.plan import bones, frames  # noqa: E402
from anatomy.plan.resolve import resolve  # noqa: E402
from anatomy.plan.schema import load_plan  # noqa: E402
from anatomy.plan.skeleton import anchor_local, build_skeleton  # noqa: E402

D = torch.float64
HUMAN = Path(__file__).resolve().parent.parent / "anatomy" / "plans" / "human"
FLIP = torch.tensor([-1.0, 1.0, 1.0], dtype=D)


def leg_plan(folder: Path):
    species = json.loads((HUMAN / "plan.json").read_text())
    species["closure"] = {"stature": False}  # no spine or skull here: the stature closure is not under test
    (folder / "plan.json").write_text(json.dumps(species))
    (folder / "dials").mkdir()
    shutil.copy(HUMAN / "dials" / "identity.json", folder / "dials" / "identity.json")
    for kind in ("bones", "joints"):
        (folder / kind).mkdir()
        shutil.copy(HUMAN / kind / "leg.json", folder / kind / "leg.json")
    (folder / "bones" / "a_pelvis.json").write_text(json.dumps({"schema": "aistudio.bodyplan.bones/1", "records": [
        {"id": "pelvis", "class": "segment", "frame": "root", "anchors": {"acetabulum": {"pos": [90, 950, 0]}}}]}))
    return load_plan(folder)


def build(folder: Path, sex: str, pose=None):
    plan = leg_plan(folder)
    res = resolve(plan, {"sex": sex})
    sk = build_skeleton(plan, res, pose=pose)
    return plan, res, sk, bones.make_bones(plan, res, sk, dtype=D)


@pytest.fixture(scope="module")
def bodies(tmp_path_factory):
    return {sex: build(tmp_path_factory.mktemp(f"leg_{sex}"), sex) for sex in ("F", "M")}


def unit(v):
    return v / torch.linalg.norm(v)


def angle(a, b):
    return math.degrees(math.acos(max(-1.0, min(1.0, float(unit(a) @ unit(b))))))


def local(sk, bone, p):
    """A world point in a bone's left-authored rest frame."""
    q = frames.apply(frames.inverse(sk.rest[bone]), p)
    return q * FLIP if bone.endswith("_R") else q


def extent(node, centre, axis, u, v, half, lo, hi, step=1.0):
    """How far along `axis` from `centre` the solid reaches: the last offset whose plane (spanned by u, v, ±half) still meets
    it, by bisection on the field's minimum over a grid of that plane."""
    g = torch.arange(-half, half + step / 2, step, dtype=D)
    a, b = torch.meshgrid(g, g, indexing="ij")
    grid = a.reshape(-1, 1) * u + b.reshape(-1, 1) * v

    def meets(s):
        return float(node.sdf(centre + s * axis + grid).min()) <= 0

    assert meets(lo) and not meets(hi)
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if meets(mid) else (lo, mid)
    return lo


def crossing(node, origin, direction, t1, step=0.25):
    """The first distance along a ray where the field changes sign (scan, then bisection)."""
    ts = torch.arange(0.0, t1 + step, step, dtype=D)
    vals = node.sdf(origin[None] + ts[:, None] * direction[None])
    change = (torch.sign(vals[1:]) != torch.sign(vals[:-1])).nonzero()
    assert change.numel(), "the ray never crosses the surface"
    i = int(change[0])
    a, b, fa = float(ts[i]), float(ts[i + 1]), float(vals[i])
    for _ in range(40):
        m = (a + b) / 2
        fm = float(node.sdf((origin + m * direction)[None])[0])
        a, b, fa = (m, b, fm) if (fm > 0) == (fa > 0) else (a, m, fa)
    return (a + b) / 2


def femur_length(plan, res, made, bone="femur_L"):
    """Martin 1 measured on the field: head top to the lowest condyle, perpendicular to the infracondylar plane."""
    node = made[bone].shape.node
    Mk = anchor_local(plan, res, "femur_L", "knee")
    u, y, v, K = Mk[:3, 0], Mk[:3, 1], Mk[:3, 2], Mk[:3, 3]
    top = extent(node, torch.zeros(3, dtype=D), y, u, v, 30, 0.0, 45.0)
    bottom = extent(node, K, -y, u, v, 55, 0.0, 45.0)
    return top - (float(K @ y) - bottom)


def test_every_landmark_is_declared_and_the_records_validate(bodies):
    plan, res, sk, made = bodies["F"]
    for b in made.values():
        rec = plan.get("bones", b.id)
        declared = set(rec["landmarks"]) | set(rec.get("curves") or {})
        assert declared == set(b.shape.landmarks) | set(b.shape.curves), b.id
    assert set(made) == {f"{n}_{s}" for n in ("femur", "patella", "tibia", "fibula") for s in "LR"}
    for kind in ("bones", "joints"):
        for rec in plan.bases(kind).values():
            for v in (rec.get("dims") or {}).values():
                assert v.get("src") or v.get("unverified") is True
            for dof in rec.get("dofs", []):
                assert dof.get("src") or dof.get("unverified") is True


@pytest.mark.parametrize("sex", ["F", "M"])
def test_lengths_and_sizes_match_the_data(bodies, sex):
    plan, res, sk, made = bodies[sex]
    assert femur_length(plan, res, made) == pytest.approx(res.f("femur.max_length"), abs=1.5)
    head = made["femur_L"].shape.node
    o = torch.zeros(3, dtype=D)
    for direction in ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0]):
        r = crossing(head, o, torch.tensor(direction, dtype=D), 40.0)
        assert r == pytest.approx(res.f("femur.head_diameter") / 2, abs=0.4)
    # tibia: medial plateau to the ankle centre is ANSUR tibial height minus lateral malleolus height (derived)
    plateau = sk.landmark("tibia_L.medial_condyle", posed=False)
    ankle = sk.anchor("tibia_L", "ankle", posed=False)[:3, 3]
    want = res.f("tibia.tibial_height") - res.f("tibia.lateral_malleolus_height")
    assert float(plateau[1] - ankle[1]) == pytest.approx(want, abs=1e-6)
    assert abs(float(made["tibia_L"].world.sdf(plateau[None])[0])) < 0.5
    # trochanterion to lateral femoral epicondyle against ANSUR's heights (cm), within one combined SD
    ansur = {"F": (84.54, 4.47, 46.59, 2.71), "M": (90.09, 4.92, 49.17, 2.66)}[sex]
    drop = float(sk.landmark("femur_L.trochanterion", posed=False)[1] - sk.landmark("femur_L.lateral_epicondyle", posed=False)[1])
    assert abs(drop - 10 * (ansur[0] - ansur[2])) < 10 * math.hypot(ansur[1], ansur[3])
    # patella plate: height, width, thickness
    pat = made["patella_L"].shape
    C = pat.landmarks["center"]
    ex = torch.tensor([1.0, 0, 0], dtype=D)
    ey = unit(pat.landmarks["base"] - pat.landmarks["apex"])
    d = torch.linalg.cross(ex, ey)
    size = lambda a, b, c: extent(pat.node, C, a, b, c, 35, 0.0, 40.0) + extent(pat.node, C, -a, b, c, 35, 0.0, 40.0)
    assert size(ex, ey, d) == pytest.approx(res.f("patella.width"), abs=1.5)
    assert size(ey, ex, d) == pytest.approx(res.f("patella.height"), abs=1.5)
    assert size(d, ex, ey) == pytest.approx(res.f("patella.thickness"), abs=1.5)
    # fibula: head apex to the malleolus tip is its derived max length
    fib = made["fibula_L"].shape.node
    yv = torch.tensor([0.0, 1.0, 0], dtype=D)
    span = extent(fib, torch.zeros(3, dtype=D), yv, ex, torch.tensor([0, 0, 1.0], dtype=D), 60, 0.0, 40.0) + \
        extent(fib, torch.zeros(3, dtype=D), -yv, ex, torch.tensor([0, 0, 1.0], dtype=D), 60, 300.0, 480.0)
    assert span == pytest.approx(res.f("fibula.max_length"), abs=2.0)


@pytest.mark.parametrize("sex", ["F", "M"])
@pytest.mark.parametrize("side", ["L", "R"])
def test_neck_shaft_angle_and_anteversion_from_landmarks(bodies, sex, side):
    plan, res, sk, made = bodies[sex]
    bone = f"femur_{side}"
    lm = {n: local(sk, bone, sk.landmark(f"{bone}.{n}", posed=False))
          for n in ("head_center", "neck_base", "shaft_axis_distal", "medial_condyle_posterior", "lateral_condyle_posterior")}
    neck = lm["head_center"] - lm["neck_base"]
    shaft = lm["shaft_axis_distal"] - lm["neck_base"]
    assert angle(neck, shaft) == pytest.approx(res.f("femur.neck_shaft"), abs=0.05)
    ax = unit(shaft)
    flat = lambda w: w - (w @ ax) * ax
    n, medial = flat(neck), flat(lm["medial_condyle_posterior"] - lm["lateral_condyle_posterior"])
    ante = angle(n, medial) * (1 if float(n[2]) > 0 else -1)  # the head turned forward of the condylar axis
    assert ante == pytest.approx(res.f("femur.anteversion"), abs=0.05)


@pytest.mark.parametrize("sex", ["F", "M"])
def test_the_knee_centre_lies_medial_of_the_hip_centre_by_the_obliquity(bodies, sex):
    plan, res, sk, made = bodies[sex]
    beta = math.radians(res.f("femur.bicondylar_angle"))
    for side, s in (("L", 1.0), ("R", -1.0)):
        hjc, knee = sk.rest[f"femur_{side}"][:3, 3], sk.rest[f"tibia_{side}"][:3, 3]
        medial = s * float(hjc[0] - knee[0])
        want = res.f("femur.knee_drop") * math.sin(beta) - res.f("femur.neck_x") * math.cos(beta)
        assert medial == pytest.approx(want, abs=1e-6) and medial > 10
        # the shaft leans by the bicondylar angle; the tibia stands level (knee rest_world)
        shaft = frames.apply_dir(sk.rest[f"femur_{side}"], torch.tensor([0.0, -1.0, 0.0], dtype=D))
        assert angle(shaft, torch.tensor([0.0, -1.0, 0.0], dtype=D)) == pytest.approx(math.degrees(beta), abs=1e-6)
        assert s * float(shaft[0]) < 0
        assert torch.allclose(sk.rest[f"tibia_{side}"][:3, :3], torch.eye(3, dtype=D), atol=1e-9)


@pytest.mark.parametrize("sex", ["F", "M"])
def test_tibial_torsion_between_the_plateau_and_malleolar_axes(bodies, sex):
    plan, res, sk, made = bodies[sex]
    for side, s in (("L", 1.0), ("R", -1.0)):
        p = lambda ref: sk.landmark(ref.format(side), posed=False) * torch.tensor([s, 1.0, 1.0], dtype=D)
        plateau = p("tibia_{}.lateral_condyle") - p("tibia_{}.medial_condyle")
        mall = p("fibula_{}.lateral_malleolus") - p("tibia_{}.medial_malleolus")
        turn = lambda v: math.degrees(math.atan2(-float(v[2]), float(v[0])))  # lateral end turned backward
        assert turn(mall) - turn(plateau) == pytest.approx(res.f("tibia.tibial_torsion"), abs=0.05)
        lat, med = p("fibula_{}.lateral_malleolus"), p("tibia_{}.medial_malleolus")
        assert float(lat[1]) < float(med[1]) and float(lat[2]) < float(med[2])  # lower and more posterior
        ankle = sk.anchor(f"tibia_{side}", "ankle", posed=False)[:3, 3] * torch.tensor([s, 1.0, 1.0], dtype=D)
        mid = (lat + med) / 2
        assert float(torch.linalg.norm((mid - ankle)[[0, 2]])) < 0.5
        assert float(torch.linalg.norm(lat - med)) == pytest.approx(res.f("tibia.bimalleolar_breadth"), rel=0.02)


def test_trotter_gleser_stature_from_the_male_femur(bodies):
    plan, res, sk, made = bodies["M"]
    L = femur_length(plan, res, made)
    estimate = 10 * (2.38 * L / 10 + 61.41)  # spec/skeleton.md §4.4, cm → mm
    assert abs(estimate - res.f("stature")) < 40


def groove_gap(sk, made, ridge):
    """Along the ray from the trochlear centre through the patella's ridge: the femur's groove floor and the patella's back."""
    T = sk.joints["patellofemoral_L"][:3, 3]
    u = unit(ridge - T)
    out = crossing(made["femur_L"].world, T, u, 60.0)
    back = crossing(made["patella_L"].world, T, u, 80.0)
    return T, u, out, back


@pytest.mark.parametrize("sex", ["F", "M"])
def test_the_patella_sits_in_the_groove_and_tracks_along_it(bodies, tmp_path, sex):
    plan, res, sk, made = bodies[sex]
    ridge = sk.landmark("patella_L.articular_ridge", posed=False)
    T, u, out, back = groove_gap(sk, made, ridge)
    assert 1.5 < back - out < 5.0
    groove = sk.landmark("femur_L.patellar_groove", posed=False)
    assert float(torch.linalg.norm(T + out * u - groove)) < 0.5
    for dx in (-10.0, 10.0):  # the groove floor is deeper than its flanks
        side = T + torch.tensor([dx, 0.0, 0.0], dtype=D)
        assert crossing(made["femur_L"].world, side, u, 60.0) > out + 1.0
    centre = sk.landmark("patella_L.center", posed=False)
    assert float(made["femur_L"].world.sdf(centre[None])[0]) > 0
    joint_line = sk.landmark("tibia_L.medial_condyle", posed=False)
    assert float(sk.landmark("patella_L.apex", posed=False)[1]) > float(joint_line[1]) + 10
    # track: the patella glides distally along the groove, keeping its cartilage gap
    plan2, res2, sk2, made2 = build(tmp_path, sex, pose={"patellofemoral_L": {"track": 40}})
    ridge2 = sk2.landmark("patella_L.articular_ridge")
    T2, u2, out2, back2 = groove_gap(sk2, made2, ridge2)
    assert 1.5 < back2 - out2 < 5.0
    assert float(ridge2[1]) < float(ridge[1]) - 10


@pytest.mark.parametrize("sex", ["F", "M"])
def test_the_knee_cartilage_gap(bodies, sex):
    plan, res, sk, made = bodies[sex]
    for side in "LR":
        for name in ("medial_condyle", "lateral_condyle"):
            p = sk.landmark(f"tibia_{side}.{name}", posed=False)
            assert 3.0 <= float(made[f"femur_{side}"].world.sdf(p[None])[0]) <= 6.0, (side, name)


def test_skin_visible_landmarks_lie_on_their_bones(bodies):
    plan, res, sk, made = bodies["M"]
    for bid, b in made.items():
        for name, spec in plan.get("bones", bid)["landmarks"].items():
            if spec.get("skin_visible") and name in b.shape.landmarks:
                p = sk.landmark(f"{bid}.{name}", posed=False)
                assert abs(float(b.world.sdf(p[None])[0])) < 2.0, (bid, name)


def test_left_and_right_are_mirror_images(bodies):
    plan, res, sk, made = bodies["F"]
    torch.manual_seed(0)
    for base in ("femur", "patella", "tibia", "fibula"):
        L, R = made[f"{base}_L"], made[f"{base}_R"]
        for name in L.shape.landmarks:
            pl = sk.landmark(f"{base}_L.{name}", posed=False)
            pr = sk.landmark(f"{base}_R.{name}", posed=False)
            assert torch.allclose(pl * FLIP, pr, atol=1e-6), (base, name)
        lo, hi = L.world.bounds()
        p = lo + (hi - lo) * torch.rand(2000, 3, dtype=D)
        assert torch.allclose(L.world.sdf(p), R.world.sdf(p * FLIP), atol=1e-6), base
