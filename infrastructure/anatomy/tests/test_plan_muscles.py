"""The muscle library on a three-bone plan in a temporary folder: wrapping around an obstacle, the volume solve (measured on the
field), activation at constant volume, fans, range-of-motion lengths, mirror symmetry, joint crossing, record validation, and
vias that wrap a joint (the cylinder wrap's lift-off, long way round and rise; a hamstring lifting off the knee); the Argon
belly law and its volume, the volume-group scales (differentiable), volume preservation when posed, and the fascia grooves."""

import json
import math

import pytest

torch = pytest.importorskip("torch")

from anatomy.plan import bones, field as F, muscles as Mu  # noqa: E402
from anatomy.plan.resolve import resolve  # noqa: E402
from anatomy.plan.schema import load_plan  # noqa: E402
from anatomy.plan.skeleton import build_skeleton  # noqa: E402

D = torch.float64
LANDMARKS = {n: {"skin_visible": False, "note": "test"} for n in ("prox", "mid", "dist", "back")}


@bones.generator("test_muscle_rod")
def _rod(ctx):
    L = ctx.dim("max_length")
    r = ctx.dim("radius")
    z = torch.zeros((), dtype=ctx.dtype)
    a = torch.zeros(3, dtype=ctx.dtype)
    b = torch.stack([z, -L, z])
    marks = {"prox": torch.stack([z, -0.15 * L, r]), "mid": torch.stack([z, -0.5 * L, r]),
             "dist": torch.stack([z, -0.85 * L, r]), "back": torch.stack([z, -0.1 * L, -r])}
    return bones.BoneShape(F.Capsule(a, b, r), landmarks=marks)


def _mass(g):
    return {"both": [g, 0], "src": "test", "scale": "A"}


def muscle_records(bad=False, wrap=None):
    """The test muscles; `wrap` (a list of vias) routes the hamstring `biartus` through them."""
    hamstring_via = {"via": wrap} if wrap else {}
    return [
        {"id": "testus", "sides": ["L", "R"], "homology": "test_knee_spanner", "group": "thighs", "layer": 2,
         "type": "fusiform",
         "heads": [{"id": "main", "origin": {"landmark": "femur.mid"},
                    "insertion": {"landmark": "tibia.nowhere" if bad else "tibia.mid"},
                    "belly": {"max_pos": 0.5, "taper": [1.5, 1.5]}, "tendon_mm": {"prox": 0, "dist": 0},
                    "section": {"aspect": 1.0, "up": "normal"}, "strands": 1}],
         "volume": {"mass": _mass(120)}, "activation": {"rest": 0.0}, "limits": {"max_length_factor": 1.25}},
        {"id": "fanus", "sides": ["L", "R"], "homology": "test_hip_fan", "group": "glutes", "layer": 3, "type": "fan",
         "heads": [{"id": "main", "origin": {"line": ["pelvis.crest_front", "pelvis.crest_back"]},
                    "insertion": "femur.prox", "belly": {"max_pos": 0.4, "taper": [1.2, 1.5], "length_frac": 0.8},
                    "section": {"aspect": 4.0, "up": "normal"}, "strands": 5}],
         "volume": {"mass": _mass(200)}, "activation": {"rest": 0.03}, "limits": {"max_length_factor": 1.2}},
        {"id": "biartus", "sides": ["L", "R"], "homology": "test_hamstring", "group": "thighs", "layer": 2,
         "type": "fusiform",
         "heads": [{"id": "main", "origin": {"landmark": "pelvis.ischium"}, **hamstring_via, "insertion": {"landmark": "tibia.back"},
                    "belly": {"max_pos": 0.45, "taper": [1.5, 1.2]},
                    "tendon_mm": {"prox": 20, "dist": {"both": [30, 0], "src": "test", "scale": "L"}}}],
         "architecture": {"mass_g": _mass(100), "pennation_deg": {"both": [12, 0], "src": "test", "scale": "A"}},
         "activation": {"rest": 0.03}, "limits": {"max_length_factor": 1.3}},
    ]


def mini_plan(folder, bad=False, wrap=None):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "plan.json").write_text(json.dumps({
        "schema": "aistudio.bodyplan/1", "id": "mini", "sexes": ["F", "M"],
        "size": {"stature_mm": {"F": [1600, 60], "M": [1750, 70]}, "mass_kg": {"F": [60, 10], "M": [80, 12]}},
        "root": {"floor": 10, "top": "pelvis.top", "scalp": 5},
        "closure": {"stature": True}}))
    (folder / "bones.json").write_text(json.dumps({"records": [
        {"id": "pelvis", "class": "segment", "frame": "root",
         "dims": {"width": {"F": [180, 10], "M": [170, 10], "src": "test", "scale": "A"}},
         "anchors": {"acetabulum": {"pos": ["pelvis.width/2", 0, 0]},
                     "top": {"pos": [0, "700*closure.stature", 0]},
                     "ischium": {"pos": ["pelvis.width/2 - 30", -40, -50]},
                     "crest_front": {"pos": ["pelvis.width/2 + 40", 80, 40]},
                     "crest_back": {"pos": ["pelvis.width/2 + 30", 90, -60]}}},
        {"id": "femur", "sides": ["L", "R"], "class": "long", "generator": "test_muscle_rod", "frame": {"joint": "hip"},
         "dims": {"max_length": {"F": [400, 20], "M": [440, 20], "src": "test", "scale": "L"},
                  "radius": {"both": [12, 1], "src": "test"}},
         "anchors": {"knee": {"pos": [0, "-femur.max_length", 0]}}, "landmarks": LANDMARKS},
        {"id": "tibia", "sides": ["L", "R"], "class": "long", "generator": "test_muscle_rod", "frame": {"joint": "knee"},
         "dims": {"max_length": {"F": [380, 20], "M": [410, 20], "src": "test", "scale": "L"},
                  "radius": {"both": [10, 1], "src": "test"}},
         "anchors": {"heel": {"pos": [0, "-tibia.max_length", 0], "contact": True}}, "landmarks": LANDMARKS}]}))
    (folder / "joints.json").write_text(json.dumps({"records": [
        {"id": "hip", "sides": ["L", "R"], "type": "ball", "parent": "pelvis", "child": "femur", "at": "acetabulum",
         "rest": [0, 0, -5],
         "dofs": [{"name": "flexion", "axis": "X", "sign": -1}, {"name": "abduction", "axis": "Z", "sign": 1}]},
        {"id": "knee", "sides": ["L", "R"], "type": "hinge", "parent": "femur", "child": "tibia", "at": "knee",
         "rest_world": [0, 0, 0], "dofs": [{"name": "flexion", "axis": "X", "sign": 1}]}]}))
    (folder / "dials.json").write_text(json.dumps({"records": [
        {"id": "sex", "kind": "choice", "options": ["F", "M"], "default": "F"},
        {"id": "stature", "kind": "number", "min": 1000, "max": 2200, "default": "mean", "mean_of": "stature_mm"},
        {"id": "mass", "kind": "number", "min": 30, "max": 200, "default": "mean", "mean_of": "mass_kg"}]}))
    (folder / "muscles").mkdir(exist_ok=True)
    (folder / "muscles" / "test.json").write_text(json.dumps({"schema": "aistudio.bodyplan.muscles/1",
                                                               "records": muscle_records(bad, wrap)}))
    return load_plan(folder)


def body(tmp_path, pose=None):
    plan = mini_plan(tmp_path / "plan")
    res = resolve(plan, {})
    sk = build_skeleton(plan, res, pose=pose)
    made = bones.make_bones(plan, res, sk)
    return plan, res, sk, made


def test_a_fusiform_muscle_wraps_a_sphere_and_holds_its_volume(tmp_path):
    plan, res, sk, _ = body(tmp_path)
    a, b = sk.landmark("femur_L.mid"), sk.landmark("tibia_L.mid")
    mid = (0.5 * (a + b)).to(torch.float32)
    center = mid - torch.tensor([0.0, 0.0, 8.0])
    R = 25.0
    sphere = F.Sphere(center, R)
    m = Mu.build_muscles(plan, res, sk, sphere, ids=["testus_L"])["testus_L"]
    s = m.strands[0]
    dist = torch.linalg.norm(s.points - center, dim=1)
    assert bool((dist >= R + s.ry - 0.25).all())
    assert float(s.points[:, 2].max()) > float(mid[2]) + 20  # routed in front of the obstacle
    target = 120 / Mu.DENSITY * 1000
    assert float(m.target_volume_mm3) == pytest.approx(target, rel=1e-5)
    assert float(m.volume_mm3) == pytest.approx(target, rel=0.03)
    # the field itself holds that volume
    lo, hi = m.node.bounds()
    vox = 1.5
    g, _ = F.grid_points(lo, hi, vox)
    inside = int((F.evaluate(m.node, g, band=3.0) < 0).sum())
    assert inside * vox ** 3 == pytest.approx(target, rel=0.03)


def test_activation_shortens_the_belly_at_constant_volume(tmp_path):
    plan, res, sk, _ = body(tmp_path)
    rest = Mu.build_muscles(plan, res, sk, None, ids=["testus_L"], activation=0.0)["testus_L"]
    act = Mu.build_muscles(plan, res, sk, None, ids=["testus_L"], activation={"thighs": 0.5})["testus_L"]
    assert float(act.activation) == pytest.approx(0.5)
    assert float(act.volume_mm3) == pytest.approx(float(rest.volume_mm3), rel=0.03)
    widen = float(act.strands[0].rx.max()) / float(rest.strands[0].rx.max())
    assert widen == pytest.approx(1 / math.sqrt(1 - 0.15), rel=0.03)


def test_a_fan_spreads_its_origins_along_the_line_and_converges(tmp_path):
    plan, res, sk, made = body(tmp_path)
    wrap = F.Union([b.world for b in made.values()])
    m = Mu.build_muscles(plan, res, sk, wrap, ids=["fanus"])
    fan = m["fanus_L"]
    assert len(fan.strands) == 5
    front = sk.landmark("pelvis.crest_front").to(torch.float32)
    back = sk.landmark("pelvis.crest_back").to(torch.float32)
    ins = sk.landmark("femur_L.prox").to(torch.float32)
    assert torch.allclose(fan.strands[0].points[0], front, atol=1e-2)
    assert torch.allclose(fan.strands[-1].points[0], back, atol=1e-2)
    for s in fan.strands:
        assert torch.allclose(s.points[-1], ins, atol=1e-2)
    starts = torch.stack([s.points[0] for s in fan.strands])
    assert float(torch.linalg.norm(starts[1:] - starts[:-1], dim=1).min()) > 5.0
    assert float(fan.volume_mm3) == pytest.approx(float(fan.target_volume_mm3), rel=0.03)
    # the right fan uses the mirror of the left-authored pelvis line
    assert float(m["fanus_R"].strands[0].points[0][0]) == pytest.approx(-float(front[0]), abs=1e-2)


def test_left_and_right_muscles_mirror(tmp_path):
    plan, res, sk, made = body(tmp_path)
    wrap = F.Union([b.world for b in made.values()])
    m = Mu.build_muscles(plan, res, sk, wrap, ids=["testus"])
    flip = torch.tensor([-1.0, 1.0, 1.0])
    left, right = m["testus_L"].strands[0], m["testus_R"].strands[0]
    assert torch.allclose(right.points, left.points * flip, atol=5e-2)
    assert torch.allclose(right.rx, left.rx, rtol=1e-3, atol=1e-3)
    assert float(m["testus_R"].volume_mm3) == pytest.approx(float(m["testus_L"].volume_mm3), rel=1e-3)


def test_lengths_follow_the_pose_and_crossing_reads_the_tree(tmp_path):
    plan, res, sk, _ = body(tmp_path)
    rest = Mu.muscle_lengths(plan, res, sk)
    sk2 = build_skeleton(plan, res, pose={"knee_L": {"flexion": 60}})
    bones.make_bones(plan, res, sk2)
    bent = Mu.muscle_lengths(plan, res, sk2)
    assert float(bent["biartus_L"][0]) < float(rest["biartus_L"][0]) - 10  # knee flexion slackens the hamstring
    assert float(bent["biartus_R"][0]) == pytest.approx(float(rest["biartus_R"][0]), abs=1e-6)
    assert float(bent["fanus_L"][0]) == pytest.approx(float(rest["fanus_L"][0]), abs=1e-6)
    assert Mu.crossing(plan, "knee") == ["biartus", "testus"]
    assert Mu.crossing(plan, "hip_L") == ["biartus", "fanus"]
    m = Mu.build_muscles(plan, res, sk, None, ids=["biartus_L"], activation=0.0)["biartus_L"]
    assert float(m.max_length_mm[0]) == pytest.approx(float(rest["biartus_L"][0]) * 1.3, rel=1e-6)
    tendons = {t.end: float(t.length_mm) for t in m.tendons}
    assert tendons["prox"] == pytest.approx(20.0, rel=1e-3)
    assert tendons["dist"] == pytest.approx(30.0 * res.f("stature_ratio"), rel=1e-3)
    # 12° pennation tilts the fibers off the centerline
    T = Mu._tangents(m.strands[0].points)
    cos = (m.fibers[0] * T).sum(-1)
    assert torch.allclose(cos, torch.full_like(cos, math.cos(math.radians(12))), atol=1e-3)


def test_validate_records_accepts_the_plan_and_names_a_missing_landmark(tmp_path):
    assert Mu.validate_records(mini_plan(tmp_path / "good")) == []
    issues = Mu.validate_records(mini_plan(tmp_path / "bad", bad=True))
    assert len(issues) == 1 and "nowhere" in issues[0] and "testus" in issues[0]


# ------------------------------------------------------------------------------------------------- vias that wrap a joint

KNEE_VIA = {"point": {"bone": "femur", "local": [0, "-femur.max_length", -20]}, "around": "knee"}


def _cylinder(sense=1.0, rest=None, P=None, Q=None):
    """A wrap of radius 10 about Z through the origin, wound from P to Q the way `sense` says (its rest winding from them)."""
    z = torch.tensor([0.0, 0.0, 1.0], dtype=D)
    w = Mu.Wrap(torch.zeros(3, dtype=D), z, torch.tensor(10.0, dtype=D), sense, 0.0)
    if rest is None:
        rest = sense * float(Mu._signed(P, Q, z))
    return Mu.Wrap(w.center, w.axis, w.radius, sense, rest)


def test_a_cylinder_wrap_lifts_off_continuously_and_winds_the_long_way():
    P = torch.tensor([-40.0, -4.0, 0.0], dtype=D)
    Q0 = torch.tensor([40.0, -4.0, 0.0], dtype=D)
    w = _cylinder(1.0, P=P, Q=Q0)  # wound counterclockwise about +Z under the axis: from -X through -Y to +X
    assert w.rest == pytest.approx(math.pi - math.atan2(320.0, 1584.0), abs=1e-9)
    L, touches = Mu.wrapped(P, Q0, w)
    lp = math.hypot(40.0, 4.0)
    tangent, bend = math.sqrt(lp * lp - 100.0), math.atan2(math.sqrt(lp * lp - 100.0), 10.0)
    assert touches and float(L) == pytest.approx(2 * tangent + 10.0 * (w.rest - 2 * bend), abs=1e-9)

    def turned(deg, rise=0.0):
        a = math.radians(deg)
        Rz = torch.tensor([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]], dtype=D)
        return Rz @ Q0 + torch.tensor([0.0, 0.0, rise], dtype=D)

    # winding on past half a turn the path goes the long way round, growing by the radius per radian, with no jump
    lengths = [float(Mu.wrapped(P, turned(d), w)[0]) for d in range(0, 91)]
    steps = [b - a for a, b in zip(lengths, lengths[1:])]
    assert all(10.0 * math.radians(1) * 0.95 < s_ < 10.0 * math.radians(1) * 1.05 for s_ in steps)
    # unwinding (turning Q back) it lifts off where its line clears the circle, the winding equal to the two tangent bends,
    # and runs straight from there
    lift = math.degrees(2 * bend - w.rest)
    still, off = turned(math.ceil(lift)), turned(math.floor(lift))
    assert Mu.wrapped(P, still, w)[1] and not Mu.wrapped(P, off, w)[1]
    assert float(Mu.wrapped(P, off, w)[0]) == pytest.approx(float(torch.linalg.norm(off - P)), abs=1e-9)
    near = [float(Mu.wrapped(P, turned(lift + d), w)[0]) for d in (-0.01, 0.01)]
    assert abs(near[1] - near[0]) < 0.01  # no jump at lift-off
    # along the axis the rise is spread over the path (a helix); a smaller radius shortens the arc
    up = Mu.wrapped(P, turned(0, rise=30.0), w)[0]
    assert float(up) == pytest.approx(math.hypot(float(L), 30.0), abs=1e-9)
    assert float(Mu.wrapped(P, Q0, w, torch.tensor(5.0, dtype=D))[0]) < float(L)
    # an end inside the circle shrinks it to that end: still finite and continuous
    inside = [float(Mu.wrapped(torch.tensor([-r, -1.0, 0.0], dtype=D), Q0, w)[0]) for r in (10.5, 9.5)]
    assert all(math.isfinite(x) for x in inside) and abs(inside[0] - inside[1]) < 2.0


def test_a_via_wrapped_round_the_knee_lifts_off_as_it_bends(tmp_path):
    plan = mini_plan(tmp_path / "plan", wrap=[KNEE_VIA])
    assert Mu.validate_records(plan) == []
    res = resolve(plan, {})
    lengths = []
    for knee in range(0, 121, 10):
        sk = build_skeleton(plan, res, pose={"knee_L": {"flexion": knee}})
        bones.make_bones(plan, res, sk)
        lengths.append(float(Mu.muscle_lengths(plan, res, sk)["biartus_L"][0]))
    steps = [b - a for a, b in zip(lengths, lengths[1:])]
    assert all(s_ < 0 for s_ in steps)  # knee flexion slackens the hamstring all the way
    # wrapped at rest, the first ten degrees unwind it from the condyle: the via's 20 mm lever
    assert -steps[0] == pytest.approx(20.0 * math.radians(10), rel=0.15)
    # the strand rides over the via while it wraps and leaves it once the knee is bent
    via = lambda sk: sk.point("femur_L", torch.tensor([0.0, -float(res.get("femur.max_length")), -20.0], dtype=D), True)

    def gap(points, x):
        """The point's distance from the polyline (its segments, not only its samples)."""
        a, b = points[:-1], points[1:]
        t = (((x - a) * (b - a)).sum(-1) / ((b - a) ** 2).sum(-1).clamp(min=1e-12)).clamp(0.0, 1.0)
        return float(torch.linalg.norm(a + t[:, None] * (b - a) - x, dim=-1).min())

    for knee, near in ((0, True), (90, False)):
        sk = build_skeleton(plan, res, pose={"knee_L": {"flexion": knee}})
        bones.make_bones(plan, res, sk)
        m = Mu.build_muscles(plan, res, sk, None, ids=["biartus_L"], activation=0.0)["biartus_L"]
        g = gap(m.strands[0].points.to(D), via(sk))
        assert (g < 1.0) if near else (g > 5.0), (knee, g)


def test_validate_records_checks_the_wrapping_vias(tmp_path):
    bad_joint = {**KNEE_VIA, "around": "nowhere"}
    bad_dof = {**KNEE_VIA, "about": "rotation"}  # the test knee only flexes
    for i, (vias, word) in enumerate((([bad_joint], "around"), ([bad_dof], "about"), ([KNEE_VIA, KNEE_VIA], "in a row"))):
        issues = Mu.validate_records(mini_plan(tmp_path / f"bad{i}", wrap=vias))
        assert len(issues) == 1 and word in issues[0] and "biartus" in issues[0], issues


def test_the_argon_belly_integrates_to_the_muscles_volume():
    K = Mu.K
    P = torch.stack([torch.zeros(K, dtype=D), torch.linspace(0.0, 300.0, K, dtype=D), torch.zeros(K, dtype=D)], dim=1)
    volume = torch.tensor(250000.0, dtype=D)
    zero = torch.zeros((), dtype=D)
    for k in (2.0, 2.5, 3.0):
        prof = Mu.solve_profile(P, torch.tensor(23 / 31, dtype=D), torch.tensor(0.5, dtype=D), (zero, zero), volume, Mu.R_TENDON,
                                zero, torch.tensor(k, dtype=D))
        sigma = torch.linspace(0.0, 1.0, K, dtype=D)
        beta = Mu.belly_shape((sigma - prof.s0) / (prof.s1 - prof.s0), k)
        i = int(torch.argmax(beta))
        c = (prof.r[i] - Mu.R_TENDON) / beta[i]
        u = torch.linspace(0.0, 1.0, 20001, dtype=D)
        r = Mu.R_TENDON + c * Mu.belly_shape(u, k)
        belly = float(torch.trapezoid(math.pi * r * r, u)) * float(prof.s1 - prof.s0) * 300.0
        assert belly == pytest.approx(float(volume), rel=0.02), k  # the belly sits on samples 4–27 of 32
        assert float(prof.volume) == pytest.approx(float(volume), rel=1e-6)
        # a taper of 0.2·r_max where the belly meets the tendon, and the thickest section in the middle
        edge = float(Mu.belly_shape(torch.tensor(0.15, dtype=D), k))
        assert 0.2 <= edge <= 1.0 and float(Mu.belly_shape(torch.tensor(0.5, dtype=D), k)) == pytest.approx(1.0)
        assert float(Mu.belly_shape(torch.tensor(0.0, dtype=D), k)) == 0.0


def test_pcsa_radius_follows_volume_fibre_length_and_pennation():
    v, lf = torch.tensor(300000.0, dtype=D), torch.tensor(100.0, dtype=D)
    assert float(Mu.pcsa_mm2(v, lf, torch.zeros((), dtype=D))) == pytest.approx(3000.0)
    pen = torch.tensor(math.radians(30.0), dtype=D)
    assert float(Mu.pcsa_mm2(v, lf, pen)) == pytest.approx(3000.0 * math.cos(math.radians(30.0)))
    assert float(Mu.r_max_pcsa(v, lf, torch.zeros((), dtype=D))) == pytest.approx(math.sqrt(3000.0 / math.pi))


def test_a_group_scale_grows_the_group_volume_and_is_differentiable(tmp_path):
    plan, res, sk, _ = body(tmp_path)
    groups = Mu.muscle_groups(plan)
    assert groups["thighs"] == ["biartus_L", "biartus_R", "testus_L", "testus_R"] and groups["glutes"] == ["fanus_L", "fanus_R"]
    base = Mu.build_muscles(plan, res, sk, None, ids=["testus_L", "fanus_L"])
    s = torch.tensor(1.2, dtype=D, requires_grad=True)
    grown = Mu.build_muscles(plan, res, sk, None, ids=["testus_L", "fanus_L"], group_scale={"thighs": s})
    assert float(grown["testus_L"].volume_mm3) == pytest.approx(1.2 * float(base["testus_L"].volume_mm3), rel=1e-4)
    assert float(grown["testus_L"].target_volume_mm3) == pytest.approx(1.2 * float(base["testus_L"].target_volume_mm3), rel=1e-5)
    assert float(grown["fanus_L"].volume_mm3) == pytest.approx(float(base["fanus_L"].volume_mm3), rel=1e-6)  # another group
    grown["testus_L"].volume_mm3.backward()
    assert s.grad is not None and float(s.grad) == pytest.approx(float(base["testus_L"].volume_mm3), rel=1e-3)


def test_a_posed_muscle_keeps_its_volume_when_it_shortens():
    r0, l0 = torch.tensor(30.0, dtype=D), torch.tensor(200.0, dtype=D)
    short = Mu.preserved_radius(r0, l0, 0.8 * l0)
    assert float(short) == pytest.approx(30.0 * math.sqrt(1.25))
    assert float(short ** 2 * 0.8 * l0) == pytest.approx(float(r0 ** 2 * l0))  # A·L, the volume, is unchanged
    assert float(Mu.preserved_radius(r0, l0, 1.21 * l0)) == pytest.approx(30.0 / 1.1)


def _strand(x, y0, y1, rx=10.0, ry=6.0):
    K = Mu.K
    P = torch.stack([torch.full((K,), float(x)), torch.linspace(float(y0), float(y1), K), torch.zeros(K)], dim=1)
    return Mu.Strand(points=P, rx=torch.full((K,), rx), ry=torch.full((K,), ry),
                     up=torch.tensor([0.0, 0.0, 1.0]).expand(K, 3).clone())


def _fill(mid, base, side, layer, heads):
    """A built-muscle stand-in: `heads` is {head id: Strand}."""
    z = torch.zeros(())
    strands = []
    for h, st in heads.items():
        st.head = h
        strands.append(st)
    return Mu.Muscle(id=mid, base=base, side=side, group="core", layer=layer, node=None, strands=strands, tendons=[],
                     volume_mm3=z, target_volume_mm3=z, length_mm=z, fibers=[], heads=list(heads))


def test_grooves_mark_the_linea_alba_the_inscriptions_and_the_deltoid_septa(tmp_path):
    plan, res, sk, _ = body(tmp_path)
    sc = float(res.ns["stature_ratio"])
    segs = (("s1", 0, 100), ("s2", 100, 200), ("s3", 200, 300))
    made = {
        "rectus_abdominis_L": _fill("rectus_abdominis_L", "rectus_abdominis", "L", 3,
                                    {h: _strand(+15, a, b, 12.0, 8.0) for h, a, b in segs}),
        "rectus_abdominis_R": _fill("rectus_abdominis_R", "rectus_abdominis", "R", 3,
                                    {h: _strand(-15, a, b, 12.0, 8.0) for h, a, b in segs}),
        "deltoid_L": _fill("deltoid_L", "deltoid", "L", 4, {"clavicular": _strand(300, 0, 100, 8.0, 6.0),
                                                            "acromial": _strand(314, 0, 100, 8.0, 6.0),
                                                            "spinal": _strand(328, 0, 100, 8.0, 6.0)}),
    }
    out = {g["id"]: g for g in Mu.grooves(plan, res, sk, made)}
    for g in out.values():
        assert g["points"].ndim == 2 and g["points"].shape[1] == 3 and g["points"].shape[0] >= 3
        assert bool(torch.isfinite(g["points"]).all()) and g["width_mm"] > 0 and g["depth_mm"] > 0
    assert {"deltoid_L.septum_clavicular_acromial", "deltoid_L.septum_acromial_spinal"} <= set(out)
    septum = out["deltoid_L.septum_clavicular_acromial"]
    assert float(septum["points"][:, 0].mean()) == pytest.approx(307.0, abs=0.5)  # between the two heads
    assert float(septum["points"][:, 2].mean()) > 0.0  # on the front face
    linea = out["linea_alba"]
    assert 10.0 * sc <= linea["width_mm"] <= 20.0 * sc
    assert float(linea["points"][:, 0].abs().max()) < 1e-4 and bool((linea["points"][1:, 1] >= linea["points"][:-1, 1]).all())
    for side, x in (("L", 15.0), ("R", -15.0)):
        for a, b, y in (("s1", "s2", 100.0), ("s2", "s3", 200.0)):
            ins = out[f"rectus_abdominis_{side}.inscription_{a}_{b}"]
            assert float(ins["points"][:, 1].sub(y).abs().max()) < 1e-3  # a transverse line at the segment boundary
            assert float(ins["points"][:, 0].min()) == pytest.approx(x - 12.0, abs=1e-3)
            assert float(ins["points"][:, 0].max()) == pytest.approx(x + 12.0, abs=1e-3)
            assert 2.0 * sc <= ins["depth_mm"] <= 4.0 * sc


def test_centripetal_catmull_rom_never_overshoots_on_unequal_chords():
    # A 200 mm forearm segment meeting a 12 mm carpal tunnel segment and a 60 mm palmar segment with a 30 deg bend
    C = torch.tensor([
        [0.0, 200.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, -12.0, 2.0],
        [10.0, -70.0, 8.0],
        [15.0, -90.0, 10.0],
    ], dtype=D)
    P = Mu.catmull_rom(C, k=32)
    assert P.shape == (32, 3)
    # In uniform Catmull-Rom, the 200 mm chord tangent overshoots the 12 mm segment by >25 mm;
    # chord-normalized Hermite interpolation stays tightly bounded within the control polygon envelope.
    assert float(P[:, 0].min()) >= -1.0 and float(P[:, 0].max()) <= 16.0
    assert float(P[:, 1].min()) >= -91.0 and float(P[:, 1].max()) <= 201.0
    assert float(P[:, 2].min()) >= -1.0 and float(P[:, 2].max()) <= 11.0
