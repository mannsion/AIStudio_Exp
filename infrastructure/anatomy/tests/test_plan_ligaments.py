"""The human ligaments (plans/human/ligaments/*.json) and the ranges of motion they derive with bony contact and muscle length
(anatomy/plan/rom.py; spec/joints.md §3-§5, §8): every record well formed and bound to a joint, every attachment on a point the
bones generate, at the mean dials the major ranges inside the norms ± 15° with the limiter the spec names (§4's limiter
column, §5's ligament table), and the trained class reaching the trained column where muscles set the range. Checks that need
the whole skeleton skip while a region is missing."""

import json
import math
import re

import pytest

torch = pytest.importorskip("torch")

from anatomy.plan import bones, frames  # noqa: E402
from anatomy.plan.pose import posed_skeleton  # noqa: E402
from anatomy.plan.resolve import resolve  # noqa: E402
from anatomy.plan.rom import CAP, Rom, pair  # noqa: E402
from anatomy.plan.schema import PLANS, load_plan  # noqa: E402
from anatomy.plan.skeleton import build_skeleton  # noqa: E402
from anatomy.plan.validate import _check_references  # noqa: E402

FILES = sorted((PLANS / "human" / "ligaments").glob("*.json"))
RECORDS = [r for f in FILES for r in json.loads(f.read_text())["records"]]
REF = re.compile(r"^[A-Za-z][A-Za-z0-9_]*\.[A-Za-z][A-Za-z0-9_]*$")
TOL = 15.0  # degrees around the norm bound (the brief: CDC/AAOS norms ± 15°)
TRAINED_TOL = 5.0
LUMBAR = ("lumbosacral", "l4_l5", "l3_l4", "l2_l3", "l1_l2")  # the joints whose child is l1..l5 (pose.py _lumbar)
CERVICAL = ("atlantoaxial", "c2_c3", "c3_c4", "c4_c5", "c5_c6", "c6_c7", "c7_t1")

# label, base pose, joint, dof, end, limiter prefixes the spec allows (None: the spec names none)
HIP_FLEXED = {"hip_L": {"flexion": 90.0}}
KNEE_FLEXED = {"knee_L": {"flexion": 90.0}}
AVERAGE = [
    # passive hip flexion is measured with the knee bent (CDC); the knee is flexed so the hamstrings are slack
    ("hip flexion", KNEE_FLEXED, "hip_L", "flexion", "hi", ("muscle:", "contact:", "ligament:ischiofemoral")),
    ("hip extension", None, "hip_L", "flexion", "lo",
     ("muscle:iliacus", "muscle:psoas_major", "muscle:rectus_femoris", "ligament:iliofemoral", "ligament:pubofemoral")),
    ("hip abduction", None, "hip_L", "abduction", "hi",
     ("muscle:adductor", "muscle:pectineus", "muscle:gracilis", "ligament:pubofemoral", "ligament:ischiofemoral", "contact:")),
    ("hip internal rotation", None, "hip_L", "rotation", "hi", ("ligament:ischiofemoral",)),
    ("hip external rotation", None, "hip_L", "rotation", "lo", ("ligament:iliofemoral",)),
    # knee flexion is measured with the hip flexed, so rectus femoris does not end it first
    ("knee flexion", HIP_FLEXED, "knee_L", "flexion", "hi", ("muscle:", "contact:")),
    ("knee hyperextension", None, "knee_L", "flexion", "lo", ("type:hinge", "ligament:posterior_capsule")),
    ("ankle dorsiflexion", None, "ankle_L", "dorsiflexion", "hi", ("muscle:gastrocnemius", "muscle:soleus")),
    ("ankle plantarflexion", None, "ankle_L", "dorsiflexion", "lo", None),
    ("shoulder flexion", None, "glenohumeral_L", "flexion", "hi",
     ("muscle:pectoralis_major", "muscle:latissimus_dorsi", "muscle:teres_major", "ligament:glenohumeral_ligaments")),
    ("shoulder abduction", None, "glenohumeral_L", "abduction", "hi", None),
    ("shoulder external rotation", None, "glenohumeral_L", "rotation", "lo",
     ("ligament:glenohumeral_ligaments", "ligament:coracohumeral", "muscle:subscapularis")),
    ("shoulder internal rotation", None, "glenohumeral_L", "rotation", "hi",
     ("ligament:glenohumeral_ligaments", "muscle:infraspinatus", "muscle:teres_minor")),
    ("elbow flexion", None, "humeroulnar_L", "flexion", "hi", None),
    ("wrist flexion", None, "wrist_L", "flexion", "hi", None),
    ("wrist extension", None, "wrist_L", "flexion", "lo", None),
    ("wrist ulnar deviation", None, "wrist_L", "deviation", "hi", None),
    ("wrist radial deviation", None, "wrist_L", "deviation", "lo", None),
]
# the trained column where muscles set the range (spec/joints.md §4: training changes ligament and capsule little, so the
# ligament-limited rotations of the hip and shoulder keep their average range; whole-arm elevation past 180° needs the scapula)
TRAINED = [
    ("hip flexion", KNEE_FLEXED, "hip_L", "flexion", "hi"),
    ("hip extension", None, "hip_L", "flexion", "lo"),
    ("hip abduction", None, "hip_L", "abduction", "hi"),
    ("knee flexion", HIP_FLEXED, "knee_L", "flexion", "hi"),
    ("ankle dorsiflexion", None, "ankle_L", "dorsiflexion", "hi"),
    ("ankle plantarflexion", None, "ankle_L", "dorsiflexion", "lo"),
]
SPINE_FLEXION = ("ligament:supraspinous", "ligament:ligamentum_flavum", "ligament:capsular", "ligament:posterior_longitudinal",
                 "ligament:iliolumbar", "muscle:")
SPINE_EXTENSION = ("contact:", "ligament:anterior_longitudinal", "muscle:rectus_abdominis")


def _refs(rec):
    return [r for b in rec["bundles"] for r in [b["from"], *(b.get("via") or []), b["to"]]]


NEEDED = sorted({r.partition(".")[0] for rec in RECORDS for r in _refs(rec)})


@pytest.fixture(scope="module")
def plan():
    return load_plan("human")


def _base(plan, bone):
    rec = plan.bones.get(bone)
    return rec["base"] if rec else bone


def _missing(plan):
    have = set(plan.bases("bones")) | set(plan.bones)
    return [b for b in NEEDED if b not in have]


def test_the_records_are_well_formed(plan):
    ids = [r["id"] for r in RECORDS]
    assert len(ids) == len(set(ids))
    assert {f.stem for f in FILES} == {"pelvis", "spine", "leg", "foot", "arm", "hand", "cranium", "face"}
    have_joints = set(plan.bases("joints")) | set(plan.joints)
    for rec in RECORDS:
        assert rec.get("sides") in (None, ["L", "R"]), rec["id"]
        assert rec["joint"] in have_joints, f"{rec['id']}: no joint {rec['joint']!r}"
        assert rec.get("unverified") is True and rec.get("note"), rec["id"]
        names = [b.get("name") for b in rec["bundles"]]
        assert rec["bundles"] and all(names) and len(names) == len(set(names)), rec["id"]
        for b in rec["bundles"]:
            assert set(b) <= {"name", "from", "via", "to", "strain_rest", "strain_limit"}, rec["id"]
            assert all(REF.match(r) for r in [b["from"], *(b.get("via") or []), b["to"]]), rec["id"]
            assert 0.0 < b["strain_limit"] <= 0.06, rec["id"]  # spec/joints.md §5: ε_limit ≈ 4-6 %
            # the limit length lies past the reference length, so no bundle stops a joint where the sweep starts
            assert (1.0 + b["strain_rest"]) * (1.0 + b["strain_limit"]) > 1.0, rec["id"]
    # every ligament a joint names exists (the hip's labrum is a contact rim, not a line element)
    names = {r["id"] for r in RECORDS}
    for jid, j in plan.bases("joints").items():
        for lid in j.get("ligaments") or []:
            assert lid in names or lid == "labrum", f"joint {jid} names ligament {lid!r}, which no record defines"


def test_every_ligament_crosses_its_joint(plan):
    """One end in the moving subtree and one outside, unless the record says the bundle keeps its length."""
    if _missing(plan):
        pytest.skip(f"bones not in the plan yet: {', '.join(_missing(plan))}")
    joints = plan.bases("joints")
    kids: dict[str, list[str]] = {}
    for j in joints.values():
        kids.setdefault(j["parent"], []).append(j["child"])
    for rec in RECORDS:
        j = plan.joints.get(rec["joint"]) or joints[rec["joint"]]
        sub, todo = set(), [j["child"]]
        while todo:
            b = todo.pop()
            if b not in sub:
                sub.add(b)
                todo += kids.get(b, [])
        for b in rec["bundles"]:
            ends = {_base(plan, b["from"].partition(".")[0]) in sub, _base(plan, b["to"].partition(".")[0]) in sub}
            constant = b["strain_rest"] == 0.0 and ("never" in rec["note"] or "keeps its length" in rec["note"])
            assert ends == {True, False} or constant or j.get("type") == "fixed", f"{rec['id']}/{b['name']}"


@pytest.fixture(scope="module")
def body(plan):
    missing = _missing(plan)
    if missing:
        pytest.skip(f"bones not in the plan yet: {', '.join(missing)}")
    res = resolve(plan, {})
    sk = build_skeleton(plan, res)
    made = bones.make_bones(plan, res, sk)
    return res, sk, made


def test_every_attachment_resolves_on_the_bones(plan, body):
    res, sk, made = body
    errors: list[str] = []
    _check_references(plan, errors)
    assert [e for e in errors if e.startswith("ligaments ")] == []
    rom = Rom(plan, res, sk, made)
    for lid, rec in plan.kind("ligaments").items():
        for b in rec["bundles"]:
            for ref in [b["from"], *(b.get("via") or []), b["to"]]:
                p = sk.landmark(rom._ref(ref, rec.get("side")), posed=False)
                assert bool(torch.isfinite(p).all()), f"{lid}: {ref}"
        jid = rec["joint"] if rec["joint"] in plan.joints else f"{rec['joint']}_{rec['side']}"
        if plan.joints[jid].get("type") != "fixed":
            # rom.py binds every bundle to the joint it names
            bound = {name for name, _, _ in rom.ligaments(jid)}
            assert {f"ligament:{lid}/{b['name']}" for b in rec["bundles"]} <= bound, lid
    assert not [w for w in rom.warnings if w.startswith("ligament:")]


def _roms(plan, res, sk, made):
    cache = {}

    def get(pose):
        key = json.dumps(pose, sort_keys=True)
        if key not in cache:
            cache[key] = Rom(plan, res, posed_skeleton(plan, res, sk, pose) if pose else sk, made)
        return cache[key]

    return get


def _bound(plan, res, joint, dof, end, column="norm"):
    d = next(x for x in plan.joints[joint]["dofs"] if x["name"] == dof)
    p = pair(d.get(column), res.sex)
    return None if p is None else p[0 if end == "lo" else 1]


def _ok(limiter, allowed):
    return allowed is None or any(limiter.startswith(a) for a in allowed)


def test_average_ranges_land_in_the_norms(plan, body):
    res, sk, made = body
    rom = _roms(plan, res, sk, made)
    misses = []
    for label, pose, joint, dof, end, allowed in AVERAGE:
        if joint not in plan.joints:
            misses.append(f"{label}: no joint {joint}")
            continue
        r = rom(pose).dof_range(joint, dof)
        bound, got, why = _bound(plan, res, joint, dof, end), r[end], r[f"limiter_{end}"]
        if abs(got - bound) > TOL:
            misses.append(f"{label}: {got:.0f}° vs norm {bound:.1f}° ({why})")
        elif not _ok(why, allowed):
            misses.append(f"{label}: {got:.0f}° ended by {why}, the spec names {', '.join(allowed)}")
    assert misses == []


def test_the_plafond_is_carved_concentric_with_the_talar_dome(plan, body):
    """The talar dome turns in a congruent mortise (bones/leg.py `_plafond`): across the dome's width and the plafond's arc the
    middle of the joint space, half the space past the dome, lies in neither bone, so plantarflexion meets no bone until the
    talus' processes reach the tibia's lips."""
    from anatomy.plan.bones.leg import ANKLE_SPACE, TALAR_DOME

    res, sk, made = body
    for side in "LR":
        J = sk.joints[f"ankle_{side}"]
        r = TALAR_DOME[0] * float(res.get("foot.scale")) + ANKLE_SPACE / 2
        pts = torch.stack([torch.tensor([x, r * math.cos(math.radians(a)), r * math.sin(math.radians(a))], dtype=torch.float64)
                           for x in (-8.0, 0.0, 8.0) for a in range(-45, 46, 5)])
        world = frames.apply(J, pts)
        for bone in (f"tibia_{side}", f"talus_{side}"):
            assert float(made[bone].world.sdf(world).min()) > 0.0, (bone, float(made[bone].world.sdf(world).min()))


def test_the_lumbar_and_cervical_spine_sum_to_their_norms(plan, body):
    res, sk, made = body
    rom = Rom(plan, res, sk, made)
    misses = []
    for label, joints, dof, end, allowed in (("lumbar flexion", LUMBAR, "flexion", "hi", SPINE_FLEXION),
                                             ("lumbar extension", LUMBAR, "flexion", "lo", SPINE_EXTENSION),
                                             ("cervical rotation to the left", CERVICAL, "rotation", "hi", None)):
        rows = [rom.dof_range(j, dof) for j in joints]
        got = sum(r[end] for r in rows)
        want = sum(_bound(plan, res, j, dof, end) for j in joints)
        if abs(got - want) > TOL:
            misses.append(f"{label}: {got:.0f}° vs norm {want:.1f}° "
                          f"({', '.join(f'{j} {r[end]:.0f} {r[f'limiter_{end}']}' for j, r in zip(joints, rows))})")
        for j, r in zip(joints, rows):
            if not _ok(r[f"limiter_{end}"], allowed):
                misses.append(f"{label}: {j} ended by {r[f'limiter_{end}']}")
    # spec/joints.md §5: the alar ligaments end the C1-C2 rotation
    aa = rom.dof_range("atlantoaxial", "rotation")
    if not aa["limiter_hi"].startswith("ligament:alar"):
        misses.append(f"atlantoaxial rotation ended by {aa['limiter_hi']}, the spec names the alar ligaments")
    assert misses == []


def test_the_trained_class_reaches_the_trained_column(plan, body):
    _, sk, made = body
    res = resolve(plan, {"flexibility": "trained"})
    assert float(res.get("flex.slack")) == pytest.approx(1.05)
    rom = _roms(plan, res, sk, made)
    misses = []
    for label, pose, joint, dof, end in TRAINED:
        trained, norm = _bound(plan, res, joint, dof, end, "trained"), _bound(plan, res, joint, dof, end)
        # the sweep stops at 1.6 × the norm bound, so the trained bound is reachable only up to there
        target = max(trained, CAP * norm) if end == "lo" else min(trained, CAP * norm)
        got = rom(pose).dof_range(joint, dof)
        value = got[end]
        short = (value - target) if end == "lo" else (target - value)
        if short > TRAINED_TOL:
            misses.append(f"{label}: {value:.0f}° vs trained {trained:.1f}° (reachable {target:.1f}°, {got[f'limiter_{end}']})")
    assert misses == []
