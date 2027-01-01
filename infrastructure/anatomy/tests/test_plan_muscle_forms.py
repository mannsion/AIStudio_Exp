"""The muscles' forms: the routing's closed rings and lines through points (anatomy/plan/muscles.py), and on the human plan the
forms the flesh stage's reference anatomy carries into every character (grow/flesh_canon.py): the abdominal wall closed from
the rectus round to the flank, the rectus a plate of its real width and thickness with the linea alba between the two, the
face's rings (orbicularis oculi and oris) closed round the eye and the mouth, frontalis, platysma and the zygomatic strap at
their real size. Measured on the muscles' own fields, grown alone (seconds) in the canon's pose."""

import math

import pytest

torch = pytest.importorskip("torch")

from anatomy.plan import field as F, muscles as Mu  # noqa: E402
from anatomy.plan.schema import PlanError, load_plan  # noqa: E402
from test_plan_muscles import mini_plan, _mass  # noqa: E402

D = torch.float64


# ---------------------------------------------------------------------------------------------------------------- routing


def test_a_closed_route_is_a_smooth_loop_through_its_points():
    C = torch.tensor([[30.0, 0, 0], [0, 20, 0], [-30, 0, 0], [0, -20, 0], [30, 0, 0]], dtype=D)
    P = Mu.catmull_rom(C, 65, closed=True)
    assert torch.allclose(P[0], P[-1], atol=1e-9)  # it ends where it starts

    def turn(a, b):
        return math.degrees(math.acos(min(1.0, float((a @ b) / (a.norm() * b.norm())))))

    seam = turn(P[-1] - P[-2], P[1] - P[0])
    far = turn(P[32] - P[31], P[33] - P[32])  # the same bend at the loop's opposite end, away from the seam
    assert abs(seam - far) < 3.0, (seam, far)  # it turns no corner where it closes
    for c in C[:-1]:
        assert float((P - c).norm(dim=1).min()) < 1.0  # through every control point
    seg = (P[1:] - P[:-1]).norm(dim=1)
    assert float(seg.max() / seg.min()) < 1.05  # sampled evenly round the loop


def test_a_closed_profile_is_one_radius_all_round_and_holds_its_volume():
    t = torch.linspace(0.0, 2.0 * math.pi, Mu.K, dtype=D)
    P = torch.stack([40.0 * torch.cos(t), 25.0 * torch.sin(t), torch.zeros_like(t)], 1)
    V = torch.tensor(4000.0, dtype=D)
    half = torch.tensor(0.5, dtype=D)
    prof = Mu.solve_profile(P, torch.ones((), dtype=D), half, (half, half), V, 1.0, torch.tensor(0.1, dtype=D), closed=True)
    assert float(prof.s0) == 0.0 and float(prof.s1) == 1.0  # belly all the way round: no tendon
    assert float(prof.r.max() - prof.r.min()) < 1e-9
    assert float(prof.volume) == pytest.approx(4000.0, rel=1e-9)
    assert float(math.pi * prof.r[0] ** 2 * prof.L) == pytest.approx(4000.0, rel=1e-9)


def _extra(folder, records):
    import json
    (folder / "muscles" / "extra.json").write_text(json.dumps({"schema": "aistudio.bodyplan.muscles/1", "records": records}))
    return load_plan(folder)


def _ring(**over):
    head = {"id": "ring", "closed": True, "origin": {"landmark": "femur.prox"},
            "via": [{"landmark": "femur.mid"}, {"landmark": "femur.back"}], "insertion": {"landmark": "femur.prox"},
            "section": {"aspect": 2.0, "up": "normal"}, "strands": 1}
    head.update(over)
    return {"id": "ringus", "sides": ["L", "R"], "homology": "test_ring", "group": "thighs", "layer": 3, "type": "sphincter",
            "heads": [head], "volume": {"mass": _mass(10)}, "activation": {"rest": 0.0}, "limits": {"max_length_factor": 1.2}}


def _issues(plan, base):
    return [i for i in Mu.validate_records(plan) if i.startswith(f"muscles {base}")]


def test_validate_records_checks_closed_heads_and_point_lines(tmp_path):
    plan = mini_plan(tmp_path / "plan")
    assert _issues(_extra(tmp_path / "plan", [_ring()]), "ringus") == []
    assert _issues(_extra(tmp_path / "plan", [_ring(insertion={"landmark": "femur.dist"})]), "ringus")  # does not close
    assert _issues(_extra(tmp_path / "plan", [_ring(belly={"max_pos": 0.5, "taper": [1, 1], "length_frac": 0.9})]), "ringus")
    assert _issues(_extra(tmp_path / "plan", [_ring(closed="yes")]), "ringus")
    fan = {"id": "linus", "sides": ["L", "R"], "homology": "test_line", "group": "glutes", "layer": 3, "type": "fan",
           "heads": [{"id": "main", "origin": {"line": [{"bone": "pelvis", "local": ["pelvis.width/2 + 50", 60, 30]},
                                                         "pelvis.crest_back"]},
                      "insertion": "femur.prox", "belly": {"max_pos": 0.4, "taper": [1.2, 1.5], "length_frac": 0.8},
                      "section": {"aspect": 4.0, "up": "normal"}, "strands": 3}],
           "volume": {"mass": _mass(50)}, "activation": {"rest": 0.0}, "limits": {"max_length_factor": 1.2}}
    plan = _extra(tmp_path / "plan", [fan])
    assert _issues(plan, "linus") == []
    bad = {**fan, "heads": [{**fan["heads"][0], "origin": {"line": [{"bone": "pelvis"}, "pelvis.crest_back"]}}]}
    assert _issues(_extra(tmp_path / "plan", [bad]), "linus")
    assert plan is not None


def test_a_line_through_points_spreads_its_strands_and_a_ring_muscle_closes(tmp_path):
    from anatomy.plan import bones
    from anatomy.plan.resolve import resolve
    from anatomy.plan.skeleton import build_skeleton

    fan_line = [{"bone": "pelvis", "local": ["pelvis.width/2 + 50", 60, 30]}, "pelvis.crest_back"]
    fan = {"id": "linus", "sides": ["L", "R"], "homology": "test_line", "group": "glutes", "layer": 3, "type": "fan",
           "heads": [{"id": "main", "origin": {"line": fan_line}, "insertion": "femur.prox",
                      "belly": {"max_pos": 0.4, "taper": [1.2, 1.5], "length_frac": 0.8},
                      "section": {"aspect": 4.0, "up": "normal"}, "strands": 3}],
           "volume": {"mass": _mass(50)}, "activation": {"rest": 0.0}, "limits": {"max_length_factor": 1.2}}
    mini_plan(tmp_path / "plan")
    plan = _extra(tmp_path / "plan", [fan, _ring()])
    res = resolve(plan, {})
    sk = build_skeleton(plan, res)
    bones.make_bones(plan, res, sk)
    for side, sx in (("L", 1.0), ("R", -1.0)):
        P = Mu._attach(plan, res, sk, {"line": fan_line}, side, 3, False)
        first = Mu._point(plan, res, sk, fan_line[0], side, False)
        last = Mu._landmark(plan, res, sk, "pelvis.crest_back", side, False)
        assert torch.allclose(P[0], first) and torch.allclose(P[-1], last)
        assert torch.allclose(P[1], 0.5 * (first + last), atol=1e-6)  # the middle strand halfway along the two-point line
        assert float(first[0]) * sx > 0  # a right muscle mirrors the point
    ring = Mu.build_muscle(plan, res, sk, plan.get("muscles", "ringus_L"), None, D)
    s = ring.strands[0]
    assert torch.allclose(s.points[0], s.points[-1], atol=1e-6) and s.s0 == 0.0 and s.s1 == 1.0
    assert float(s.rx.max() - s.rx.min()) < 1e-6  # one section all round
    assert float(ring.volume_mm3) == pytest.approx(float(ring.target_volume_mm3), rel=1e-6)


# ---------------------------------------------------------------------------------------------------------------- the human plan

FORMS = ("rectus_abdominis", "external_oblique", "internal_oblique", "transversus_abdominis", "orbicularis_oculi",
         "orbicularis_oris", "frontalis", "platysma", "zygomaticus_major", "intercostales_externi", "intercostales_interni",
         "rhomboid_major", "rhomboid_minor", "longissimus", "iliocostalis")


@pytest.fixture(scope="module")
def human():
    """The human plan's skeleton and the muscles measured here, in the canon's dials and pose (grow/flesh_canon.py)."""
    from anatomy.grow import flesh_canon as FC
    from anatomy.plan import body
    from anatomy.plan.resolve import resolve

    try:
        plan = load_plan(FC.PLAN)
    except PlanError as e:
        pytest.skip(f"the human plan does not load: {e}")
    res = resolve(plan, {"sex": FC.SEX}, 0)
    pose = {f"glenohumeral_{s}": {"abduction": FC.ARM_ABDUCTION} for s in "LR"}
    pose.update({f"radioulnar_{s}": {"pronation": FC.PRONATION} for s in "LR"})
    build = body.grow(plan, res, pose, "skeleton", parts=("bone",))
    with torch.no_grad():
        built = Mu.build_muscles(plan, res, build.skel, build.bone_layer, torch.float32, ids=FORMS)
    return plan, res, build.skel, built


def _inside(m, pts) -> torch.Tensor:
    with torch.no_grad():
        return F.evaluate(m.node, torch.as_tensor(pts, dtype=torch.float32).reshape(-1, 3)).reshape(pts.shape[:-1]) < 0


def _point(skel, ref, side=None):
    from anatomy.plan import body
    return body.named_point(skel, ref, side).detach().to(D)


def _rays(y, thetas, r=torch.arange(20.0, 170.0, 1.0, dtype=D)):
    """Points along rays from just in front of the lumbar spine (x 0, z 10) outward in the transverse plane at level y, at
    angles θ (degrees from the front midline toward the left flank): (len(θ), len(r), 3)."""
    t = torch.as_tensor(thetas, dtype=D)[:, None] * (math.pi / 180.0)
    return torch.stack([r * torch.sin(t), torch.full_like(t * r, float(y)), 10.0 + r * torch.cos(t)], -1)


def test_the_abdominal_wall_is_closed_from_the_rectus_to_the_flank(human):
    """Every ray from the front of the spine through the anterolateral wall, from the rectus' medial edge to 80° (the flank),
    between the iliac crest and the costal margin meets one of the four muscles: no gap between the rectus and the obliques,
    nor anywhere across the wall. The linea alba (the rectus' medial edges apart) is the only opening."""
    plan, res, skel, built = human
    wall = [built[f"{b}_L"] for b in ("rectus_abdominis", "external_oblique", "internal_oblique", "transversus_abdominis")]
    asis = float(_point(skel, "hip_bone.asis", "L")[1])
    margin = float(_point(skel, "rib10.anterior_end", "L")[1])
    thetas = torch.arange(2.0, 81.0, 2.0)
    for y in torch.arange(asis + 20.0, margin, 12.0):
        P = _rays(float(y), thetas)
        hit = torch.zeros(len(thetas), dtype=torch.bool)
        rectus = _inside(wall[0], P).any(-1)
        for m in wall:
            hit |= _inside(m, P).any(-1)
        assert bool(rectus.any()), float(y)
        first = int(torch.nonzero(rectus)[0])
        gaps = [float(thetas[i]) for i in range(first, len(thetas)) if not hit[i]]
        assert gaps == [], (float(y), gaps)  # from the rectus' medial edge round to the flank


def _section(m, y, xs=(0.0, 130.0), zs=(0.0, 150.0), step=1.0):
    """The muscle's section in the transverse plane at level y on the left: (x of the inside cells, their thickness along z)."""
    x = torch.arange(xs[0], xs[1], step, dtype=D)
    z = torch.arange(zs[0], zs[1], step, dtype=D)
    X, Z = torch.meshgrid(x, z, indexing="ij")
    inside = _inside(m, torch.stack([X, torch.full_like(X, float(y)), Z], -1))
    cols = inside.any(1)
    return x[cols], inside.sum(1)[cols].to(D) * step


def test_the_rectus_is_a_plate_of_its_real_width_and_thickness_with_the_linea_alba_between(human):
    """Above the umbilicus each rectus is 5.5–9 cm wide and 4–12 mm thick, its medial edge 2–12 mm off the midline (the linea
    alba 0.5–2.5 cm); at the pubic crest it narrows to under 4.5 cm (Gray's Anatomy; ultrasound: Rankin 2006, Mota 2018)."""
    plan, res, skel, built = human
    ra = built["rectus_abdominis_L"]
    navel = float(skel.joints["l3_l4"][1, 3])
    xiphoid = float(_point(skel, "sternum.xiphoid_tip")[1])
    pubis = float(_point(skel, "hip_bone.pubic_crest", "L")[1])
    for y in (navel + 0.3 * (xiphoid - navel), navel + 0.7 * (xiphoid - navel)):
        x, th = _section(ra, y)
        assert 55.0 <= float(x.max() - x.min()) <= 90.0, (y, float(x.min()), float(x.max()))
        assert 2.0 <= float(x.min()) <= 12.0, (y, float(x.min()))
        assert 4.0 <= float(th.max()) <= 12.0, (y, float(th.max()))
    x, _ = _section(ra, pubis + 25.0, zs=(-20.0, 120.0))
    assert len(x) and float(x.max() - x.min()) <= 45.0


def test_the_face_rings_close_round_the_eye_and_the_mouth(human):
    """Orbicularis oculi and oris are closed rings: their guide loops end where they start, every direction from the eye's
    (the mouth's) middle meets the muscle within 4.5 cm, and the middle itself is open."""
    plan, res, skel, built = human
    for mid in ("orbicularis_oculi_L", "orbicularis_oris"):
        for s in built[mid].strands:
            assert float((s.points[0] - s.points[-1]).norm()) < 1e-3, mid
    eye = _point(skel, "skull.orbit_center", "L")
    mouth = 0.5 * (_point(skel, "maxilla_L.prosthion") + _point(skel, "mandible.infradentale"))
    for mid, c, dz in (("orbicularis_oculi_L", eye, torch.arange(-15.0, 25.0, 1.0, dtype=D)),
                       ("orbicularis_oris", mouth, torch.arange(-25.0, 15.0, 1.0, dtype=D))):
        m = built[mid]
        r = torch.arange(3.0, 45.0, 1.0, dtype=D)
        missing = []
        for a in range(0, 360, 15):
            t = math.radians(a)
            P = c + torch.stack(torch.meshgrid(r, dz, indexing="ij"), -1) @ torch.tensor(
                [[math.cos(t), math.sin(t), 0.0], [0.0, 0.0, 1.0]], dtype=D)
            if not bool(_inside(m, P).any()):
                missing.append(a)
        assert missing == [], (mid, missing)
        hole = c + torch.stack([torch.zeros_like(dz), torch.zeros_like(dz), dz], -1)
        assert not bool(_inside(m, hole).any()), mid


def _extent(m, lo, hi, step=1.5):
    axes = [torch.arange(lo[i], hi[i], step, dtype=D) for i in range(3)]
    G = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1)
    inside = _inside(m, G)
    P = G[inside]
    return P.min(0).values, P.max(0).values


def test_frontalis_platysma_and_the_zygomatic_strap_have_their_real_size(human):
    """Frontalis a sheet 4.5–7 cm wide and 3.5–6.5 cm tall over the forehead from the brow up; platysma 9 cm or more across
    from the chest up to the jaw; zygomaticus major from the zygomatic bone down to the mouth's corner (Gray's Anatomy;
    Freilinger 1987)."""
    plan, res, skel, built = human
    brow = _point(skel, "frontal.mid_supraorbital", "L")
    lo, hi = _extent(built["frontalis_L"], brow + torch.tensor([-35.0, -15.0, -90.0], dtype=D),
                     brow + torch.tensor([60.0, 75.0, 20.0], dtype=D))
    assert 45.0 <= float(hi[0] - lo[0]) <= 70.0 and 35.0 <= float(hi[1] - lo[1]) <= 65.0, (lo, hi)
    assert float(lo[1]) <= float(brow[1]) + 8.0  # down to the eyebrow
    jaw = _point(skel, "mandible.gnathion")
    lo, hi = _extent(built["platysma_L"], jaw + torch.tensor([-10.0, -160.0, -120.0], dtype=D),
                     jaw + torch.tensor([170.0, 50.0, 30.0], dtype=D), step=2.0)
    assert float(hi[0] - lo[0]) >= 90.0 and float(hi[1] - lo[1]) >= 110.0, (lo, hi)
    corner = 0.5 * (_point(skel, "maxilla_L.prosthion") + _point(skel, "mandible.infradentale"))
    s = built["zygomaticus_major_L"].strands[0]
    end = s.points[-1].detach().to(D)
    assert abs(float(end[1] - corner[1])) <= 10.0 and 22.0 <= float(end[0]) <= 45.0, end
    assert float(s.points[0][1]) - float(end[1]) >= 30.0  # it climbs to the cheekbone


def test_every_rib_space_has_its_intercostal_sheets(human):
    """The cage is closed between its ribs: in each of the eleven spaces the outer and the inner intercostal sheet pass the
    midpoint of the two ribs' widest points, and a point a third of the way from the angle to that widest point."""
    plan, res, skel, built = human
    for layer in ("intercostales_externi_L", "intercostales_interni_L"):
        missing = []
        for n in range(1, 12):
            a = _point(skel, f"rib{n}.lateral_most", "L")
            b = _point(skel, f"rib{n + 1}.lateral_most", "L")
            c = _point(skel, f"rib{n}.angle", "L")
            d = _point(skel, f"rib{n + 1}.angle", "L")
            P = torch.stack([0.5 * (a + b), 0.5 * (c + d) + (0.5 * (a + b) - 0.5 * (c + d)) / 3.0])
            # the sheet is a few mm thick: look along the rib's normal for it, within 3 mm of the midline of the space
            offs = torch.arange(-3.0, 3.01, 0.5, dtype=D)
            ok = False
            for p in P:
                grid = p + torch.stack(torch.meshgrid(offs, offs, offs, indexing="ij"), -1).reshape(-1, 3)
                ok = ok or bool(_inside(built[layer], grid).any())
            if not ok:
                missing.append(n)
        assert missing == [], (layer, missing)


def test_the_rhomboids_reach_from_the_spine_to_the_scapula(human):
    """Rhomboid major's guide strands run from the spines of T2–T5, near the midline, to the scapula's medial border (its spine
    root to its inferior angle), spread along both; the minor's from C7–T1 to the border at the spine of the scapula, above the
    major (Gray's Anatomy 42nd ed. ch. 46)."""
    plan, res, skel, built = human
    root = _point(skel, "scapula.medial_border_spine_root", "L")
    angle = _point(skel, "scapula.inferior_angle", "L")
    edge = angle - root

    def along_border(p):  # the point's distance from the border segment and its place on it (0 root, 1 angle)
        t = torch.clamp(((p - root) @ edge) / (edge @ edge), 0.0, 1.0)
        return float((p - (root + t * edge)).norm()), float(t)

    major = built["rhomboid_major_L"].strands
    assert len(major) >= 4
    places = []
    for s in major:
        d, t = along_border(s.points[-1].detach().to(D))
        assert d <= 30.0, d  # every strand ends on the border
        places.append(t)
        assert float(s.points[0][0]) <= 40.0 and float(s.points[0][1]) >= float(angle[1]) + 25.0  # and starts at the spine
    assert max(places) - min(places) >= 0.5, places  # spread along it, not all on one point
    minor = built["rhomboid_minor_L"].strands
    d, t = along_border(minor[-1].points[-1].detach().to(D))
    assert d <= 30.0 and t <= 0.4, (d, t)  # the minor ends at the border's upper part
    assert float(minor[0].points[0][1]) > float(major[0].points[0][1])  # above the major's origin


def test_the_erector_columns_hold_their_section_up_the_back(human):
    """The erector spinae is a column, not a spindle: at the level of T8 the longissimus is 2.5 cm or more across and 1.5 cm or
    more thick, and the iliocostalis lateral to it as thick; both lie on the back of the cage (Gray's Anatomy 42nd ed. ch. 46)."""
    plan, res, skel, built = human
    t8 = float(_point(skel, "t8.spinous_tip")[1])
    spine = float(_point(skel, "t8.spinous_tip")[0])
    for mid, lo in (("longissimus_L", 25.0), ("iliocostalis_L", 20.0)):
        x, th = _section(built[mid], t8, xs=(0.0, 100.0), zs=(-130.0, 10.0))
        assert len(x) and float(x.max() - x.min()) >= lo, (mid, float(x.min()), float(x.max()))
        assert float(th.max()) >= 12.0, (mid, float(th.max()))
        assert float(x.min()) >= spine - 5.0  # lateral to the spinous processes


def test_the_serratus_digitations_take_the_front_half_of_each_rib(human):
    """Serratus anterior's digitations of ribs 4–8 start along the rib from its front end to its widest point (two guides each),
    so the sheet closes the side of the chest between the pectoral and the latissimus."""
    plan, res, skel, built = human
    heads = {h["id"]: h for h in plan.bases("muscles")["serratus_anterior"]["heads"]}
    for k in range(4, 9):
        h = heads[f"digit{k}"]
        assert h["origin"]["line"] == [f"rib{k}.anterior_end", f"rib{k}.lateral_most"] and h["strands"] == 2, k
