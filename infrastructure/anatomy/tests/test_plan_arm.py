"""The arm region of the human plan: clavicle, scapula, humerus, ulna and radius records, generators and joints, on a
temporary plan holding the arm fragments plus stand-ins for the sternum (its clavicular notch) and the T2/T7/T8 frames.
Lengths against the data, the humeral head in the glenoid, the bony biacromial breadth, the carrying angle, pronation about
the radial-head-to-ulnar-head axis, DOF signs and left/right symmetry."""

import json
import math
import shutil

import pytest

torch = pytest.importorskip("torch")

from anatomy.plan import bones, field as F, frames  # noqa: E402
from anatomy.plan.resolve import resolve  # noqa: E402
from anatomy.plan.schema import PLANS, ledger, load_plan  # noqa: E402
from anatomy.plan.skeleton import build_skeleton  # noqa: E402

D = torch.float64
HUMAN = PLANS / "human"
ARM = ("clavicle", "scapula", "humerus", "ulna", "radius")
LEVEL = "0.0138*stature"  # stand-in thoracic level spacing (body + disc)


def write_plan(folder):
    species = json.loads((HUMAN / "plan.json").read_text())
    species["root"] = {"pos": [0, 0, 0], "floor": 0}
    species["closure"] = {"stature": False}
    (folder / "plan.json").write_text(json.dumps(species))
    for sub in ("dials", "bones", "joints"):
        (folder / sub).mkdir()
    shutil.copy(HUMAN / "dials" / "identity.json", folder / "dials" / "identity.json")
    shutil.copy(HUMAN / "bones" / "arm.json", folder / "bones" / "arm.json")
    shutil.copy(HUMAN / "joints" / "arm.json", folder / "joints" / "arm.json")
    # stand-ins: the sternum (jugular notch at the origin, notch as the thorax writes it) and three thoracic frames behind it
    (folder / "bones" / "zz_standin.json").write_text(json.dumps({"records": [
        {"id": "sternum", "class": "segment", "frame": "root",
         "dims": {"length": {"F": [150, 0], "M": [170, 0], "src": "test stand-in", "scale": "L"}},
         "anchors": {"clavicular_notch": {"pos": ["0.15*sternum.length", 0, 0]},
                     "t2": {"pos": [0, 0, -80]},
                     "t7": {"pos": [0, f"-5*{LEVEL}", -80]},
                     "t8": {"pos": [0, f"-6*{LEVEL}", -80]}}},
        {"id": "t2", "class": "segment", "frame": {"joint": "t2_fix"}},
        {"id": "t7", "class": "segment", "frame": {"joint": "t7_fix"}},
        {"id": "t8", "class": "segment", "frame": {"joint": "t8_fix"}}]}))
    (folder / "joints" / "zz_standin.json").write_text(json.dumps({"records": [
        {"id": f"{t}_fix", "type": "fixed", "parent": "sternum", "child": t, "at": t, "dofs": []} for t in ("t2", "t7", "t8")]}))
    return load_plan(folder)


@pytest.fixture(scope="module")
def plan(tmp_path_factory):
    return write_plan(tmp_path_factory.mktemp("arm"))


@pytest.fixture(scope="module")
def bodies(plan):
    out = {}
    for sex in ("F", "M"):
        res = resolve(plan, {"sex": sex})
        sk = build_skeleton(plan, res)
        out[sex] = (res, sk, bones.make_bones(plan, res, sk, dtype=D))
    return out


def extent(node, axis, voxel=1.0, window=30.0):
    """The lowest and highest coordinate along `axis` of points inside the field (a grid in windows at the box ends)."""
    lo, hi = node.bounds()
    lo, hi = lo.clamp(-3000, 3000), hi.clamp(-3000, 3000)
    ends = []
    for top in (False, True):
        a, b = lo.clone(), hi.clone()
        if top:
            a[axis] = hi[axis] - window
        else:
            b[axis] = lo[axis] + window
        p, _ = F.grid_points(a, b, voxel, dtype=D)
        inside = p[F.evaluate(node, p, band=2.0) < 0]
        assert inside.shape[0] > 0
        ends.append(float(inside[:, axis].max() if top else inside[:, axis].min()))
    return ends


def mirror(p):
    return p * torch.tensor([-1.0, 1, 1], dtype=D)


def test_records_generators_and_landmarks(plan, bodies):
    for b in ARM:
        assert {f"{b}_L", f"{b}_R"} <= set(plan.bones)
    assert {"sternoclavicular_L", "acromioclavicular_R", "glenohumeral_L", "humeroulnar_R", "radioulnar_L"} <= set(plan.joints)
    expected = {
        "clavicle": {"sternal_end", "acromial_end", "conoid_tubercle", "mid_shaft"},
        "scapula": {"acromion_tip", "acromial_angle", "coracoid_tip", "superior_angle", "inferior_angle",
                    "medial_border_spine_root", "glenoid_center", "infraglenoid_tubercle", "supraglenoid_tubercle", "spine_mid",
                    "infraspinous_fossa_center", "supraspinous_fossa_center", "subscapular_fossa_center"},
        "humerus": {"head_center", "greater_tubercle", "lesser_tubercle", "bicipital_groove", "deltoid_tuberosity",
                    "medial_epicondyle", "lateral_epicondyle", "capitulum", "trochlea"},
        "ulna": {"olecranon_tip", "coronoid", "ulnar_head", "ulnar_styloid", "ulnar_tuberosity"},
        "radius": {"radial_head", "radial_tuberosity", "radial_styloid", "listers_tubercle"},
    }
    _, _, made = bodies["F"]
    for b, names in expected.items():
        rec = plan.get("bones", f"{b}_L")
        assert set(rec["landmarks"]) == names
        assert set(made[f"{b}_L"].shape.landmarks) == names
        assert all(isinstance(v.get("skin_visible"), bool) for v in rec["landmarks"].values())
    fields = {(r["id"], r["field"]) for r in ledger(plan)}
    assert ("humerus", "dims.max_length") in fields and ("radius", "dims.max_length") in fields
    assert ("ulna", "dims.max_length") not in fields and ("clavicle", "dims.max_length") not in fields
    gh = plan.get("joints", "glenohumeral_L")
    rhythm = gh["coupling_model"][0]
    assert rhythm["rule"] == "scapulohumeral_rhythm" and 2.2 <= rhythm["ratio"]["both"][0] <= 2.7
    # the readable rules give the scapula the rest of the whole-arm elevation the joint does not turn itself
    k = {(r["from"], r["dof"]): r["ratio"] for r in gh["coupling"] if r["joint"] == "acromioclavicular"}
    share = next(d for d in gh["dofs"] if d["name"] == "flexion")["share"]
    assert k[("flexion", "upward_rotation")] == pytest.approx(1 - eval(share), abs=1e-3)


@pytest.mark.parametrize("sex", ["F", "M"])
def test_lengths_match_the_data(bodies, sex):
    res, sk, made = bodies[sex]
    lo, hi = extent(made["clavicle_L"].shape.node, 0)
    assert hi - lo == pytest.approx(res.f("clavicle.max_length"), abs=4.0)
    for b in ("humerus", "ulna", "radius"):
        lo, hi = extent(made[f"{b}_L"].shape.node, 1)
        assert hi - lo == pytest.approx(res.f(f"{b}.max_length"), abs=3.5), b
    lm = made["scapula_L"].shape.landmarks
    assert float(torch.linalg.norm(lm["superior_angle"] - lm["inferior_angle"])) == pytest.approx(res.f("scapula.height"), abs=0.1)
    assert 2 * float(made["humerus_L"].shape.meta["head_radius"]) == pytest.approx(res.f("humerus.head_diameter"))
    # the data: ulna and clavicle are the measured means, humerus/radius their derivations
    assert res.f("ulna.max_length") == pytest.approx({"F": 250.2, "M": 272.2}[sex])
    assert res.f("clavicle.max_length") == pytest.approx({"F": 139.0, "M": 154.0}[sex])
    assert res.f("scapula.height") == pytest.approx({"F": 138.0, "M": 159.8}[sex])


@pytest.mark.parametrize("sex", ["F", "M"])
def test_the_humeral_head_sits_in_the_glenoid(bodies, sex):
    res, sk, made = bodies[sex]
    for s in ("L", "R"):
        gh = sk.anchor(f"scapula_{s}", "glenoid", posed=False)[:3, 3]
        assert torch.allclose(sk.rest[f"humerus_{s}"][:3, 3], gh, atol=1e-9)
        gc = sk.landmark(f"scapula_{s}.glenoid_center", posed=False)
        gap = float(torch.linalg.norm(gc - gh)) - res.f("humerus.head_radius")
        assert 1.0 <= gap <= 4.0
        assert 1.0 <= float(made[f"humerus_{s}"].world.sdf(gc[None])) <= 4.0  # the head's surface, measured on its field
        assert abs(float(made[f"scapula_{s}"].world.sdf(gc[None]))) < 0.3  # the landmark is on the cup


@pytest.mark.parametrize("sex", ["F", "M"])
def test_bony_biacromial_breadth_is_ansur_less_the_skin(bodies, sex):
    res, sk, made = bodies[sex]
    tl = sk.landmark("scapula_L.acromion_tip", posed=False)
    tr = sk.landmark("scapula_R.acromion_tip", posed=False)
    breadth = float(tl[0] - tr[0])
    ansur = {"F": 365.3, "M": 415.7}[sex]
    assert breadth == pytest.approx(ansur - 2 * 3.5, abs=0.5)
    assert abs(breadth - ansur) <= 8.0  # the bone is within the SD-scale tolerance of the living breadth
    reach = float(made["scapula_L"].shape.meta["acromion_reach"])
    assert 8.0 < reach < 40.0  # closed by the acromion, not by the clamp
    # the acromion tip lies lateral of the AC joint and of the clavicle's acromial end
    assert float(tl[0]) > float(sk.rest["scapula_L"][0, 3]) + 8.0


def test_the_shoulders_dial_widens_the_bony_breadth(plan):
    res = resolve(plan, {"sex": "F", "shoulders": 1.08})
    sk = build_skeleton(plan, res)
    bones.make_bones(plan, res, sk, dtype=D, only=["scapula"])
    breadth = float(sk.landmark("scapula_L.acromion_tip", posed=False)[0] - sk.landmark("scapula_R.acromion_tip", posed=False)[0])
    assert breadth == pytest.approx(365.3 * 1.08 - 7.0, abs=0.5)


def test_scapula_placement_on_the_back(bodies):
    res, sk, made = bodies["F"]
    t2 = sk.rest["t2"][1, 3]
    t7, t8 = float(sk.rest["t7"][1, 3]), float(sk.rest["t8"][1, 3])
    sa = sk.landmark("scapula_L.superior_angle", posed=False)
    ia = sk.landmark("scapula_L.inferior_angle", posed=False)
    mb = sk.landmark("scapula_L.medial_border_spine_root", posed=False)
    assert float(sa[1] - t2) == pytest.approx(10.0, abs=1e-6)
    assert t8 - 15.0 < float(ia[1]) < t7 + 25.0
    assert float(mb[0]) == pytest.approx(60.0, abs=1e-6)  # medial border from the midline (spinous processes)
    # the blade lies in a plane plane_angle anterior of frontal: medial border far behind the glenoid
    gc = sk.landmark("scapula_L.glenoid_center", posed=False)
    angle = math.degrees(math.atan2(float(gc[2] - mb[2]), float(gc[0] - mb[0])))
    assert angle == pytest.approx(res.f("scapula.plane_angle"), abs=1.5)
    # the clavicle points lateral, backward and up from the sternoclavicular joint
    ax = sk.rest["clavicle_L"][:3, 0]
    assert math.degrees(math.atan2(-float(ax[2]), float(ax[0]))) == pytest.approx(20.0, abs=1e-6)
    assert math.degrees(math.asin(float(ax[1]))) == pytest.approx(7.5, abs=1e-6)


@pytest.mark.parametrize("sex", ["F", "M"])
def test_the_carrying_angle(bodies, sex):
    res, sk, _ = bodies[sex]
    down = torch.tensor([0.0, -1.0, 0.0], dtype=D)
    for s, lateral in (("L", 1.0), ("R", -1.0)):
        hu = sk.rest[f"humerus_{s}"][:3, :3] @ down
        ul = sk.rest[f"ulna_{s}"][:3, :3] @ down
        angle = math.degrees(math.acos(float((hu * ul).sum())))
        assert angle == pytest.approx(res.f("ulna.carrying_angle"), abs=1e-6)
        assert lateral * float(ul[0]) > 0.15  # the forearm angles away from the body
        assert abs(float(ul[2])) < 1e-9  # in the frontal plane in the anatomical position
    # elbow flexion folds the forearm forward (and the carrying angle stays a rest offset)
    posed = build_skeleton(sk.plan, res, pose={"humeroulnar_L": {"flexion": 90}, "humeroulnar_R": {"flexion": 90}})
    for s in ("L", "R"):
        w0 = sk.anchor(f"radius_{s}", "wrist", posed=False)[:3, 3]
        w1 = posed.anchor(f"radius_{s}", "wrist")[:3, 3]
        assert float(w1[2] - w0[2]) > 150.0
    assert float(posed.anchor("radius_L", "wrist")[0, 3]) == pytest.approx(-float(posed.anchor("radius_R", "wrist")[0, 3]), abs=1e-6)


@pytest.mark.parametrize("side", ["L", "R"])
def test_pronation_carries_the_radial_styloid_around_the_ulnar_head(plan, bodies, side):
    res, sk, _ = bodies["F"]
    posed = build_skeleton(plan, res, pose={f"radioulnar_{side}": {"pronation": 80}})
    bones.make_bones(plan, res, posed, dtype=D, only=["radius", "ulna"])
    s0 = sk.landmark(f"radius_{side}.radial_styloid", posed=False)
    s1 = posed.landmark(f"radius_{side}.radial_styloid")
    uh = sk.landmark(f"ulna_{side}.ulnar_head", posed=False)
    rh = sk.landmark(f"radius_{side}.radial_head", posed=False)
    assert torch.allclose(posed.landmark(f"ulna_{side}.ulnar_head"), uh, atol=1e-9)
    assert torch.allclose(posed.landmark(f"radius_{side}.radial_head"), rh, atol=1e-9)
    assert float(torch.linalg.norm(s1 - uh)) == pytest.approx(float(torch.linalg.norm(s0 - uh)), abs=1e-6)
    axis = (uh - rh) / torch.linalg.norm(uh - rh)
    a = (s0 - uh) - ((s0 - uh) @ axis) * axis
    b = (s1 - uh) - ((s1 - uh) @ axis) * axis
    turned = math.degrees(math.acos(float((a @ b) / (torch.linalg.norm(a) * torch.linalg.norm(b)))))
    assert turned == pytest.approx(80.0, abs=1e-4)
    lateral = 1.0 if side == "L" else -1.0
    assert float(a @ torch.tensor([lateral, 0, 0], dtype=D)) > 10.0  # supinated: the radial styloid is lateral of the ulna
    assert float(s1[2] - s0[2]) > 10.0  # pronation swings it forward and medially over the ulnar head
    assert lateral * float(s1[0] - s0[0]) < -5.0


def test_shoulder_dof_signs(plan, bodies):
    res, sk, _ = bodies["F"]
    e0 = {s: sk.anchor(f"humerus_{s}", "elbow", posed=False)[:3, 3] for s in "LR"}
    flex = build_skeleton(plan, res, pose={"glenohumeral_L": {"flexion": 90}, "glenohumeral_R": {"flexion": 90}})
    abd = build_skeleton(plan, res, pose={"glenohumeral_L": {"abduction": 90}, "glenohumeral_R": {"abduction": 90}})
    rot = build_skeleton(plan, res, pose={"humeroulnar_L": {"flexion": 90}, "glenohumeral_L": {"rotation": 45}})
    bent = build_skeleton(plan, res, pose={"humeroulnar_L": {"flexion": 90}})
    for s, lat in (("L", 1.0), ("R", -1.0)):
        assert float(flex.anchor(f"humerus_{s}", "elbow")[2, 3] - e0[s][2]) > 200.0
        assert lat * float(abd.anchor(f"humerus_{s}", "elbow")[0, 3] - e0[s][0]) > 200.0
    # internal rotation swings the bent forearm's hand toward the trunk
    assert float(rot.anchor("radius_L", "wrist")[0, 3]) < float(bent.anchor("radius_L", "wrist")[0, 3]) - 50.0
    # scapular upward rotation lifts the glenoid and swings the inferior angle laterally
    up = build_skeleton(plan, res, pose={"acromioclavicular_L": {"upward_rotation": 30}})
    assert float(up.anchor("scapula_L", "glenoid")[1, 3]) > float(sk.anchor("scapula_L", "glenoid", posed=False)[1, 3])
    sternal = build_skeleton(plan, res, pose={"sternoclavicular_L": {"elevation": 20}})
    assert float(sternal.rest["scapula_L"][1, 3]) == pytest.approx(float(sk.rest["scapula_L"][1, 3]))
    assert float(sternal.bones["scapula_L"][1, 3]) > float(sk.rest["scapula_L"][1, 3]) + 30.0


def test_left_and_right_are_mirror_images(bodies):
    res, sk, made = bodies["M"]
    torch.manual_seed(3)
    for b in ARM:
        for name in made[f"{b}_L"].shape.landmarks:
            pl = sk.landmark(f"{b}_L.{name}", posed=False)
            pr = sk.landmark(f"{b}_R.{name}", posed=False)
            assert torch.allclose(mirror(pr), pl, atol=1e-6), (b, name)
        lm = torch.stack(list(sk.landmarks[f"{b}_L"].values()))
        local = lm[torch.randint(0, lm.shape[0], (64,))] + torch.randn(64, 3, dtype=D) * 6.0
        world = frames.apply(sk.rest[f"{b}_L"], local)
        dl = made[f"{b}_L"].world.sdf(world, 10.0)
        dr = made[f"{b}_R"].world.sdf(mirror(world), 10.0)
        near = dl < 10.0
        assert int(near.sum()) > 10
        assert torch.allclose(dl[near], dr[near], atol=1e-6), b
