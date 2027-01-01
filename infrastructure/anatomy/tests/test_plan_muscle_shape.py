"""The muscle shapes (design §5 v4: no tubes, no lumps): the Argon belly law and its tendon neck (C1, curvature bounded, no
sausage), sheets as slabs (one continuous thickness across the fibres, volume held, deterministic), sheets on what lies under them,
and the per-muscle measures (profile curvature, section aspect, peak mean curvature, volume) on a built mini body."""

import json
import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from anatomy.plan import field as F, muscles as Mu  # noqa: E402
from anatomy.plan.resolve import resolve  # noqa: E402
from anatomy.plan.schema import load_plan  # noqa: E402
from anatomy.plan.skeleton import build_skeleton  # noqa: E402
from anatomy.plan import bones  # noqa: E402
from test_plan_muscles import mini_plan, _mass  # noqa: E402

D = torch.float64
CURVATURE_MAX = 60.0  # |r''|·L²/r_max over a belly's interior: the Argon law peaks near 15–25 at k 2–3 and a belly of 0.6 of the path
SAUSAGE = (0.8, 0.97)  # the belly law's radius a quarter in, of r_max: a sausage is ≈ 1, a spindle well below
RIPPLE_MAX = 0.2  # a sheet's thickness against its own moving average over one fibre spacing, of its thickest point
GAP_MIN = 0.2  # a sheet's thinnest sample across its fibres, of its thickest


def _peak_h_max(aspect: float) -> float:
    """The section's own peak mean curvature × r_max: a flat ellipse of aspect a bends hardest at its edges, ½·a^1.5."""
    return 1.0 * aspect ** 1.5 + 2.0


def test_the_argon_belly_is_smooth_from_tendon_to_middle_and_not_a_sausage():
    zero = torch.zeros((), dtype=D)
    for k in (2.0, 2.5, 3.0):
        assert 1.0 < Mu.belly_curvature(k) <= 25.0, k  # a bend, but no bulb
        quarter = float(Mu.belly_shape(torch.tensor(0.25, dtype=D), k))
        assert SAUSAGE[0] <= quarter <= SAUSAGE[1], (k, quarter)
        assert float(Mu.belly_shape(torch.tensor(0.5, dtype=D), k)) == pytest.approx(1.0)
        # no kink where the tendon neck meets the law, nor anywhere: the slope is continuous across the whole belly
        u = torch.linspace(0.002, 0.998, 4000, dtype=D)
        b = Mu.belly_shape(u, k)
        slope = (b[1:] - b[:-1]) / (u[1] - u[0])
        assert float((slope[1:] - slope[:-1]).abs().max()) < 0.6, k
        # the neck holds the floor where the belly meets the tendon and closes to nothing at the very end, symmetric
        assert float(Mu.belly_shape(torch.tensor(0.001, dtype=D), k)) < 0.01
        assert float(Mu.belly_shape(torch.tensor(0.3, dtype=D), k)) == pytest.approx(float(Mu.belly_shape(torch.tensor(0.7, dtype=D), k)))
        neck = float(Mu.belly_shape(torch.tensor(0.05, dtype=D), k))
        assert 0.0 < neck < Mu.BELLY_FLOOR + 0.3, (k, neck)
    assert float(Mu.profile_curvature(torch.full((32,), 5.0, dtype=D))) == 0.0  # a sausage has no curvature at all


def test_a_sheets_thickness_law_across_the_fibres_is_thickest_in_the_middle_and_held_at_the_edges():
    c = (torch.arange(11, dtype=D) + 0.5) / 11
    w = Mu.across_weight(c)
    assert float(w.max()) == pytest.approx(float(w[5]))
    assert float(w.min()) >= Mu.SHEET_EDGE and torch.allclose(w, w.flip(0))


def _guides(width=120.0, length=200.0, g=3, thick=0.0):
    K = Mu.K
    y = torch.linspace(0.0, length, K, dtype=torch.float32)
    x = torch.linspace(-width / 2, width / 2, g, dtype=torch.float32)
    P = torch.stack([torch.stack([torch.full((K,), float(xi)), y, torch.full((K,), thick)], dim=1) for xi in x])
    U = torch.tensor([0.0, 0.0, 1.0]).expand(g, K, 3).clone()
    return P, U


def _sheet(volume=150000.0, n=11):
    P, U = _guides()
    z = torch.zeros((), dtype=torch.float32)
    return Mu.build_sheet(P, U, "main", n, torch.tensor(volume), torch.tensor(0.85), torch.tensor(0.5), (torch.tensor(0.5),) * 2,
                          1.0, z, torch.tensor(2.5))


def test_a_sheet_is_one_slab_with_its_volume_and_no_ridges_or_gaps_between_fibres():
    volume = 150000.0
    sh = _sheet(volume)
    assert sh.points.shape[0] == 11 and float(sh.volume_mm3) == pytest.approx(volume)
    # the field holds the volume, and it is one piece when meshed (a union of thin fibre tubes came out in slivers)
    lo, hi = sh.node.bounds()
    vox = 1.0
    g, _ = F.grid_points(lo, hi, vox)
    inside = int((F.evaluate(sh.node, g, band=4.0) < 0).sum())
    assert inside * vox ** 3 == pytest.approx(volume, rel=0.08)
    import trimesh
    from anatomy.plan import grid
    V, Fc = grid.extract_parts({"sheet": sh.node}, 2.0)["sheet"]
    assert len(trimesh.Trimesh(V, Fc, process=False).split(only_watertight=False)) == 1
    # the thickness across the sheet at its middle: no gap, no fibre ridge
    _, T = Mu.sheet_thickness(sh, 0.5)
    top = float(T.max())
    assert top > 0.0 and float(T.min()) >= GAP_MIN * top, (float(T.min()), top)
    win = 11  # one fibre spacing in samples (120 mm across 120 samples ≈ 11 fibres)
    ker = torch.ones(1, 1, win, dtype=T.dtype) / win
    avg = torch.nn.functional.conv1d(torch.nn.functional.pad(T[None, None], (win // 2, win // 2), mode="replicate"), ker)[0, 0]
    assert float((T - avg)[win:-win].abs().max()) <= RIPPLE_MAX * top  # inside the edges, where the law itself bends


def test_a_sheet_is_deterministic():
    a, b = _sheet(), _sheet()
    assert torch.equal(a.rx, b.rx) and torch.equal(a.ry, b.ry) and torch.equal(a.points, b.points)
    p = torch.rand(400, 3) * torch.tensor([140.0, 220.0, 20.0]) - torch.tensor([70.0, 10.0, 10.0])
    assert torch.equal(F.evaluate(a.node, p), F.evaluate(b.node, p))


def _plan_with(tmp_path, records):
    mini_plan(tmp_path / "plan")
    (tmp_path / "plan" / "muscles" / "test.json").write_text(json.dumps({"schema": "aistudio.bodyplan.muscles/1", "records": records}))
    plan = load_plan(tmp_path / "plan")
    res = resolve(plan, {})
    sk = build_skeleton(plan, res)
    return plan, res, sk, bones.make_bones(plan, res, sk)


SLAB = {"id": "slabus", "sides": ["L", "R"], "homology": "test_hip_slab", "group": "glutes", "layer": 3, "type": "fan",
        "sheet": {"fibres": 9},
        "heads": [{"id": "main", "origin": {"line": ["pelvis.crest_front", "pelvis.crest_back"]}, "insertion": "femur.prox",
                   "belly": {"k": 2.5, "length_frac": 0.8}, "section": {"aspect": 4.0, "up": "normal"}, "strands": 3}],
        "volume": {"mass": _mass(300)}, "activation": {"rest": 0.03}, "limits": {"max_length_factor": 1.2}}
TUBE = {"id": "tubus", "sides": ["L", "R"], "homology": "test_knee_spanner", "group": "thighs", "layer": 2, "type": "fusiform",
        "heads": [{"id": "main", "origin": {"landmark": "femur.mid"}, "insertion": {"landmark": "tibia.mid"},
                   "belly": {"k": 2.5, "length_frac": 0.7}, "section": {"aspect": 1.5, "up": "normal"}, "strands": 1}],
        "volume": {"mass": _mass(150)}, "activation": {"rest": 0.0}, "limits": {"max_length_factor": 1.25}}


def test_a_sheet_muscle_is_a_slab_over_its_guides_with_the_target_volume(tmp_path):
    plan, res, sk, made = _plan_with(tmp_path, [SLAB])
    assert Mu.validate_records(plan) == []
    wrap = F.Union([b.world for b in made.values()])
    m = Mu.build_muscles(plan, res, sk, wrap, ids=["slabus_L"])["slabus_L"]
    assert len(m.sheets) == 1 and m.sheets[0].points.shape[0] == 9
    assert len(m.strands) == 3 and all(s.guide for s in m.strands)  # the routed strands stay, as the sheet's guides
    assert float(m.volume_mm3) == pytest.approx(float(m.target_volume_mm3), rel=0.02)
    meas = Mu.shape_measures(m)
    assert meas["curvature"] <= CURVATURE_MAX and meas["volume_error"] <= 0.02
    _, T = Mu.sheet_thickness(m.sheets[0], 0.5)
    assert float(T.min()) >= GAP_MIN * float(T.max())  # one continuous slab across the fibres
    again = Mu.build_muscles(plan, res, sk, wrap, ids=["slabus_L"])["slabus_L"]  # same dials, same geometry
    assert torch.equal(m.sheets[0].ry, again.sheets[0].ry) and torch.equal(m.sheets[0].points, again.sheets[0].points)
    # the right side mirrors the left
    r = Mu.build_muscles(plan, res, sk, wrap, ids=["slabus_R"])["slabus_R"]
    assert float(r.sheets[0].points[0, 0, 0]) == pytest.approx(-float(m.sheets[0].points[0, 0, 0]), abs=1e-2)


def test_a_tube_muscle_has_the_argon_profile_a_flat_section_and_no_bulb(tmp_path):
    plan, res, sk, _ = _plan_with(tmp_path, [TUBE])
    m = Mu.build_muscles(plan, res, sk, None, ids=["tubus_L"])["tubus_L"]
    s = m.strands[0]
    meas = Mu.shape_measures(m)
    assert 0.0 < meas["curvature"] <= CURVATURE_MAX
    assert meas["aspect_max"] == pytest.approx(1.5, rel=1e-3) and meas["volume_error"] <= 0.02
    assert Mu.peak_mean_curvature(m.node, s) <= _peak_h_max(1.5)
    # the thickest section is mid-belly, the tendons are thin, the quarter point is a spindle's, not a sausage's
    r = torch.sqrt(s.rx * s.ry)
    ell = s.s1 - s.s0
    quarter = int(round((s.s0 + 0.25 * ell) * (Mu.K - 1)))
    assert float(r[quarter]) < 0.97 * float(r.max()) and float(r[0]) < 0.5 * float(r.max())


def test_validate_rejects_a_bad_sheet_block(tmp_path):
    cases = [({"fibres": 1}, "fibres"), ({"fibres": 9, "across_k": 9}, "across_k"), ({"fibres": 9, "blend": 5}, "sheet"), ({"fibres": 9, "hug": 1}, "hug"),
             ({"fibres": 9, "extra": 1}, "sheet")]
    for i, (sheet, word) in enumerate(cases):
        bad = {**SLAB, "sheet": sheet}
        mini_plan(tmp_path / f"p{i}")
        (tmp_path / f"p{i}" / "muscles" / "test.json").write_text(json.dumps({"schema": "aistudio.bodyplan.muscles/1", "records": [bad]}))
        issues = Mu.validate_records(load_plan(tmp_path / f"p{i}"))
        assert any(word in x for x in issues), (sheet, issues)

def test_a_sheet_lies_on_what_is_under_it_and_bridges_only_near_its_insertion():
    # guides 60 mm above a floor (the surface under the sheet: z <= 0); the hugged fibres sit their half-thickness above it
    P, U = _guides(thick=60.0)
    floor = F.HalfSpace(torch.tensor([0.0, 0.0, 1.0]), 0.0)
    z = torch.zeros((), dtype=torch.float32)
    sh = Mu.build_sheet(P, U, "main", 11, torch.tensor(60000.0), torch.tensor(0.85), torch.tensor(0.5), (torch.tensor(0.5),) * 2,
                        1.0, z, torch.tensor(2.5), wrap=floor)
    K = sh.points.shape[1]
    mid = sh.points[:, K // 4: K // 2, 2]  # the belly's first half: hugged
    lift = sh.ry[:, K // 4: K // 2] + Mu.HUG_GAP
    assert float((mid - lift).abs().max()) < 3.0
    assert float(sh.points[:, 0, 2].min()) == pytest.approx(60.0)  # the attachments stay
    assert float(sh.points[:, -1, 2].min()) == pytest.approx(60.0)



def test_a_multi_head_sheet_is_one_slab_across_its_heads(tmp_path):
    # two heads whose origin lines meet (the second one written the other way round): one slab through all their guides,
    # chained without folding back, carrying the whole volume; the heads stay apart for the routes
    two = {**SLAB, "id": "duo", "sheet": {"fibres": 11, "across_heads": True}, "heads": [
        {"id": "front", "origin": {"line": ["pelvis.crest_front", "pelvis.crest_back"]}, "insertion": "femur.prox",
         "belly": {"k": 2.5, "length_frac": 0.8}, "section": {"aspect": 4.0, "up": "normal"}, "strands": 2, "share": 0.5},
        {"id": "back", "origin": {"line": ["pelvis.crest_back", "pelvis.crest_front"]}, "insertion": "femur.prox",
         "belly": {"k": 2.5, "length_frac": 0.8}, "section": {"aspect": 4.0, "up": "normal"}, "strands": 2, "share": 0.5}]}
    plan, res, sk, made = _plan_with(tmp_path, [two])
    assert Mu.validate_records(plan) == []
    wrap = F.Union([b.world for b in made.values()])
    m = Mu.build_muscles(plan, res, sk, wrap, ids=["duo_L"])["duo_L"]
    assert len(m.sheets) == 1 and m.sheets[0].points.shape[0] == 11 and len(m.heads) == 2
    assert all(s.guide for s in m.strands) and len(m.strands) == 4
    assert float(m.volume_mm3) == pytest.approx(float(m.target_volume_mm3), rel=1e-3)
    ends = [g.points[0] for g in Mu._chained([[s for s in m.strands if s.head == h] for h in ("front", "back")])]
    steps = [float(torch.linalg.norm(ends[i + 1] - ends[i])) for i in range(len(ends) - 1)]
    assert max(steps) < 2.5 * min(s for s in steps if s > 1e-6) + 1.0  # no jump back across the origin
