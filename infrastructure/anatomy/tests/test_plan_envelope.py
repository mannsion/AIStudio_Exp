"""The soft-tissue envelope: the grid field (trilinear, bounded outside the grid, carrying a parameter's derivatives inside
`differentiable()`), the closing per segment (a hollow fills, two segments never bridge, a split segment keeps its midline
groove), the sub-voxel depth field (a gentle slope does not terrace), the smooth minimum, every segment of the human plan
claiming its bones, and the envelope over the stand-in body of test_plan_body (layers nest, a cylinder-like thigh measures
its fat, the thighs stay apart)."""

import json
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")
pytest.importorskip("skimage")

from anatomy.plan import envelope as EV, fascia as FA, fat as FT, field as F, skin as SK  # noqa: E402
from anatomy.plan.body import circumferences  # noqa: E402
from anatomy.plan.resolve import resolve  # noqa: E402
from anatomy.plan.schema import load_plan  # noqa: E402
from anatomy.plan.skeleton import build_skeleton  # noqa: E402
from test_plan_body import build, nest_check, stand_in  # noqa: E402

D = torch.float64


def sphere_grid(r: float, h: float = 1.0, half: float = 30.0):
    lo = np.full(3, -half)
    ax = -half + np.arange(int(2 * half / h) + 1) * h
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    return np.sqrt(X ** 2 + Y ** 2 + Z ** 2) - r, lo


def test_the_grid_interpolates_a_field_and_bounds_it_outside():
    vals, lo = sphere_grid(20.0)
    g = F.Grid(torch.tensor(vals, dtype=torch.float32), torch.tensor(lo), 1.0)
    p = torch.tensor(np.random.default_rng(0).uniform(-25, 25, (500, 3)), dtype=D)
    assert float((g.sdf(p) - (torch.linalg.norm(p, dim=1) - 20.0)).abs().max()) < 0.05
    # beyond the grid: the edge's value (30 − 20) plus the distance to the grid (50)
    assert float(g.sdf(torch.tensor([[80.0, 0.0, 0.0]], dtype=D))) == pytest.approx(60.0, abs=1e-4)
    lo_b, hi_b = g.bounds()
    assert torch.allclose(lo_b, torch.full((3,), -30.0, dtype=D)) and torch.allclose(hi_b, torch.full((3,), 30.0, dtype=D))


def test_the_grid_carries_its_carriers_derivatives():
    vals, lo = sphere_grid(20.0)
    r = torch.tensor(20.0, dtype=D, requires_grad=True)
    g = F.Grid(torch.tensor(vals, dtype=torch.float32), torch.tensor(lo), 1.0, carrier=F.Sphere(torch.zeros(3, dtype=D), r))
    p = torch.tensor([[25.0, 0.0, 0.0]], dtype=D)
    with F.differentiable():
        v = g.sdf(p)
        (dv,) = torch.autograd.grad(v.sum(), r)
    assert float(v.detach()) == pytest.approx(5.0, abs=0.01)  # the grid's value
    assert float(dv) == pytest.approx(-1.0)  # the carrier's: a larger sphere moves the surface out
    assert not g.sdf(p).requires_grad  # outside differentiable() the carrier is not evaluated


def _segments(*specs):
    return [EV.Segment(sid, sid, None, closing, 1.0, 1.0, split) for sid, closing, split in specs]


def test_closing_fills_a_hollow_within_a_segment_but_never_bridges_two():
    n, lo = (60, 40, 40), np.array([-30.0, 0.0, 0.0])
    inside = np.zeros(n, bool)
    inside[10:25, 10:30, 10:30] = True
    inside[31:46, 10:30, 10:30] = True  # 6 mm apart
    gap = (slice(26, 30), slice(15, 25), slice(15, 25))
    one = EV.close_segments(inside, np.zeros(n, np.int16), _segments(("a", 8.0, False)), lo, 1.0)
    assert one[gap].all()
    labels = np.broadcast_to((np.arange(n[0]) >= 28)[:, None, None], n).astype(np.int16)
    two = EV.close_segments(inside, labels, _segments(("a", 8.0, False), ("b", 8.0, False)), lo, 1.0)
    assert not two[gap].any() and (two >= inside).all()


def test_a_split_segment_keeps_its_midline_groove():
    n, lo = (60, 60, 50), np.array([-30.0, 0.0, 0.0])  # voxel i lies at x = i − 30
    inside = np.zeros(n, bool)
    inside[10:50, 15:25, 15:35] = True  # a base across the midline
    inside[10:27, 25:45, 15:35] = True  # a prong on each side, 6 mm apart across x = 0
    inside[33:50, 25:45, 15:35] = True
    groove = (slice(28, 32), slice(36, 43), slice(20, 30))  # above the fillets the base's corners take
    labels = np.zeros(n, np.int16)
    assert EV.close_segments(inside, labels, _segments(("t", 8.0, False)), lo, 1.0)[groove].all()
    assert not EV.close_segments(inside, labels, _segments(("t", 8.0, True)), lo, 1.0)[groove].any()


def test_the_depth_field_is_sub_voxel_on_a_gentle_slope():
    # a slab tilted 3° off the grid: a voxel distance terraces every h / tan 3° (about 48 mm at 2.5 mm voxels)
    h = 2.5
    a = math.radians(3.0)
    R = torch.tensor([[1.0, 0.0, 0.0], [0.0, math.cos(a), -math.sin(a)], [0.0, math.sin(a), math.cos(a)]], dtype=D)
    node = F.Box(torch.zeros(3, dtype=D), torch.tensor([80.0, 80.0, 20.0], dtype=D), R=R)
    lo = np.full(3, -110.0)
    n = np.full(3, int(220 / h) + 1)
    inside, Dv = EV.sample(node, lo, n, h)
    E = EV.depth_field(inside.copy(), inside, Dv, lo, h)
    idx = np.argwhere(np.abs(E) < 25.0)
    pts = lo + idx * h
    keep = (np.abs(pts[:, 0]) < 50) & (np.abs(pts[:, 1]) < 50)  # over the slab's top and bottom, away from its edges
    exact = node.sdf(torch.tensor(pts[keep], dtype=D)).numpy()
    got = E[tuple(idx[keep].T)]
    assert np.abs(got - exact).max() < 0.25  # the voxel distance alone is off by up to half a voxel


def test_the_smooth_minimum_lies_below_both_by_at_most_k_ln_2():
    a = np.linspace(-5, 5, 101, dtype=np.float32)
    b = np.zeros_like(a)
    m = EV.smooth_min(a, b, 2.0)
    assert (m <= np.minimum(a, b) + 1e-6).all() and (m >= np.minimum(a, b) - 2.0 * math.log(2.0) - 1e-5).all()


def test_every_segment_of_the_human_plan_claims_its_bones():
    plan = load_plan("human")
    assert EV.validate_spec(plan) == []
    skel = build_skeleton(plan, resolve(plan, {"sex": "F"}), {})
    segs, bone_seg, owned = EV.segments(plan, skel)
    claimed = {segs[i].id for i in bone_seg.values()}
    assert claimed == {s.id for s in segs if not s.reach and s.base != "breast"} and not owned  # volume segments need volumes
    assert segs[bone_seg["femur_L"]].id == "thigh_L" and segs[bone_seg["patella_R"]].id == "thigh_R"
    assert segs[bone_seg["finger2_distal_L"]].id == "finger2_L" and segs[bone_seg["skull"]].id == "head"
    assert segs[bone_seg["c3"]].id == "neck" and segs[bone_seg["scapula_L"]].id == "trunk"


def test_a_volume_segment_claims_the_cells_near_its_volumes():
    labels = np.zeros((20, 20, 20), np.int16)
    segs = [EV.Segment("trunk", "trunk", None, 0.0, 1.0, 1.0, False), EV.Segment("breast_L", "breast", "L", 0.0, 1.0, 1.0, False,
                                                                                    reach=4.0)]
    blob = F.Sphere(torch.tensor([20.0, 20.0, 20.0], dtype=D), 6.0)
    out = EV.claim_volumes(labels, {1: [blob]}, segs, np.zeros(3), 1.0)  # label cells are 2 mm
    c = np.argwhere(out == 1) * 2.0
    d = np.linalg.norm(c - 20.0, axis=1)
    assert len(c) and d.max() <= 6.0 + 4.0 + 1e-6 and (labels == 0).all()


def test_a_segments_cover_keeps_soft_tissue_where_fat_is_thin():
    t = np.array([0.0, 1.0, 3.0, 8.0], np.float32)
    got = EV.smooth_max(t, np.full_like(t, 3.5), EV.COVER_K)
    assert (got >= np.maximum(t, 3.5) - 1e-5).all() and (got <= np.maximum(t, 3.5) + EV.COVER_K * math.log(2.0) + 1e-5).all()


ENVELOPE = {
    "voxel_mm": 4.0, "blend_mm": 10, "min_cover_mm": 1.0, "default": "trunk",
    "segments": [
        {"id": "trunk", "closing_mm": 20, "smooth_mm": 6, "split": True},
        {"id": "neck", "roots": ["c7_t1"], "closing_mm": 15, "smooth_mm": 5, "split": True},
        {"id": "head", "roots": ["atlanto_occipital"], "closing_mm": 0, "smooth_mm": 2},
        {"id": "upper_arm", "roots": ["glenohumeral"], "closing_mm": 15, "smooth_mm": 4},
        {"id": "forearm", "roots": ["humeroulnar"], "closing_mm": 12, "smooth_mm": 4},
        {"id": "hand", "roots": ["wrist"], "closing_mm": 6, "smooth_mm": 2},
        {"id": "fingers", "roots": ["mcp3"], "closing_mm": 3, "smooth_mm": 2},
        {"id": "thigh", "roots": ["hip"], "closing_mm": 25, "smooth_mm": 4},
        {"id": "shank", "roots": ["knee"], "closing_mm": 15, "smooth_mm": 4},
        {"id": "foot", "roots": ["ankle"], "closing_mm": 8, "smooth_mm": 3},
        {"id": "toes", "roots": ["mtp2"], "closing_mm": 3, "smooth_mm": 2}],
}


@pytest.fixture(scope="module")
def enveloped(tmp_path_factory):
    folder = tmp_path_factory.mktemp("enveloped")
    stand_in(folder, "own")
    fat = json.loads((folder / "fat" / "test.json").read_text())
    fat["envelope"] = ENVELOPE
    (folder / "fat" / "test.json").write_text(json.dumps(fat))
    plan = load_plan(folder)
    return plan, build(plan)


def test_the_envelopes_layers_nest(enveloped):
    _, body = enveloped
    assert body.envelope is not None and isinstance(body.envelope.node, F.Grid)
    nest_check(body, body.fat_thickness.anchors.detach())


def test_a_cylinder_like_thigh_measures_its_fat_over_the_envelope(enveloped):
    _, body = enveloped
    got = circumferences(body, ["thigh"])["thigh"]["mm"]
    r = 55.0 + 18.0 + 1.6  # muscle capsule + the thigh's fat at 30 % body fat + skin: a cylinder closes and smooths to itself
    assert got == pytest.approx(2 * math.pi * r, rel=0.015)


def test_the_thighs_stay_apart(enveloped):
    _, body = enveloped
    hip, knee = (body.skel.joints[j][:3, 3].detach() for j in ("hip_L", "knee_L"))
    mid = 0.5 * (hip + knee)
    between = torch.stack([torch.tensor(0.0, dtype=D), mid[1], mid[2]])[None]
    assert float(F.evaluate(body.skin, between)) > 5.0


def _depot(amplitude, floors=None):
    z = lambda *v: torch.tensor(v, dtype=D)
    kw = {}
    if floors:
        kw = {"floor_pts": z(*floors[0]).reshape(1, 3), "floor_mm": z(floors[1]), "floor_radius": z(floors[2])}
    return FT.DepotField(["a"], torch.tensor([0]), z(0.0, 0.0, 0.0).reshape(1, 3), z(20.0), torch.tensor([0]),
                         z(0.0, 0.0, -100.0).reshape(1, 3), z(0.0, 0.0, 100.0).reshape(1, 3), z(50.0), 8.0, {"a": amplitude}, **kw)


def test_a_depot_is_differentiable_in_its_amplitude():
    amp = torch.tensor(10.0, dtype=D, requires_grad=True)
    field = _depot(amp)
    p = torch.tensor([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]], dtype=D)
    v = field.value(p)
    assert float(v[0]) == pytest.approx(10.0) and float(v[1]) == pytest.approx(10.0 * math.exp(-0.5))
    (g,) = torch.autograd.grad(v.sum(), amp)
    assert float(g) == pytest.approx(1.0 + math.exp(-0.5))  # the weights
    far = torch.tensor([[0.0, 300.0, 0.0]], dtype=D)
    assert float(field.value(far)) == pytest.approx(0.0, abs=1e-6)  # beyond the depot's reach nothing is added


def test_a_floor_raises_the_depot_to_its_least_thickness():
    field = _depot(torch.tensor(0.0, dtype=D), floors=((60.0, 0.0, 0.0), 3.0, 30.0))
    got = field.value(torch.tensor([[60.0, 0.0, 0.0], [200.0, 0.0, 0.0]], dtype=D))
    assert float(got[0]) == pytest.approx(3.0) and float(got[1]) == pytest.approx(0.0)


def test_the_human_plans_depots_follow_the_sex_and_the_bmi():
    plan = load_plan("human")
    spec = FT.depot_spec(plan)
    ids = {it["id"] for it in spec["items"]}
    assert {"buccal", "malar", "submental", "pectoral", "breast", "abdominal_sub", "abdominal_supra", "gluteal", "trochanteric",
            "inner_thigh", "infrapatellar", "mons_pubis", "labia_majora"} <= ids and "abdomen" not in ids and "buttock" not in ids
    assert {f["id"] for f in spec["floors"]} >= {"hand_dorsum", "foot_dorsum"}

    def amps(sex, **dials):
        return FT.depot_amplitudes(plan, resolve(plan, {"sex": sex, **dials}))

    lo, hi = amps("F", bodyfat=22), amps("F", bodyfat=28)
    assert float(lo["abdominal_sub"]) == pytest.approx(15.0) and float(hi["abdominal_sub"]) == pytest.approx(30.0)
    assert float(lo["gluteal"]) == pytest.approx(25.0) and float(hi["gluteal"]) == pytest.approx(40.0)
    assert float(lo["trochanteric"]) == pytest.approx(15.0) and float(hi["trochanteric"]) == pytest.approx(30.0)
    lean_m = amps("M", bodyfat=12)
    assert float(lean_m["abdominal_sub"]) == pytest.approx(8.0, abs=0.5) and "breast" not in lean_m and "labia_majora" not in lean_m
    thin, heavy = amps("F", stature=1650, mass=49.0), amps("F", stature=1650, mass=87.2)
    assert 5.0 <= float(thin["mons_pubis"]) <= 10.0 and float(heavy["mons_pubis"]) == pytest.approx(25.0)


def _skin_groove_depth(t_mm: float) -> float:
    """How much shallower a cleft cut in a cylinder's fascia (radius 40 mm) lies on the fat surface than the same cylinder's
    smooth side, with `t_mm` of fat over it."""
    h, half, r = 2.0, 96.0, 40.0
    ax = -half + np.arange(int(2 * half / h) + 1) * h
    X_, Y_, _ = np.meshgrid(ax, ax, ax, indexing="ij")
    E = (np.sqrt(X_ ** 2 + Y_ ** 2) - r).astype(np.float32)
    lo = np.full(3, -half)
    band = np.nonzero(np.abs(E) < 60.0)
    groove = FA.grooves_of([{"id": "cleft", "points": [[r, 0, z] for z in (-80.0, -40.0, 0.0, 40.0, 80.0)], "width_mm": 8.0,
                             "depth_mm": 3.0}])
    fascia = FA.sliding_plane(E, band, lo, h, groove, offset=0.0)
    G = SK.fat_surface(fascia, band, np.full(len(band[0]), t_mm, np.float32), h)

    def crossing(direction):
        rr = np.arange(r - 5.0, r + t_mm + 15.0, 0.05)
        pts = (np.array(direction)[None] * rr[:, None] - lo) / h
        v = ndimage_map(G, pts)
        k = int(np.argmax(v > 0))
        return rr[k - 1] + (rr[k] - rr[k - 1]) * (-v[k - 1]) / (v[k] - v[k - 1])

    return crossing((0.0, 1.0, 0.0)) - crossing((1.0, 0.0, 0.0))


def ndimage_map(G, pts):
    from scipy import ndimage
    return ndimage.map_coordinates(G, np.stack([pts[:, 0], pts[:, 1], pts[:, 2] + 0.0]), order=1)


def test_a_lean_thigh_shows_its_groove_and_thick_fat_smooths_it_away():
    lean, thick = _skin_groove_depth(3.0), _skin_groove_depth(25.0)
    assert lean > 1.2  # about half the 3 mm cleft shows through 3 mm of fat: definition, rounded (skin.SIGMA_SHARE, DETAIL_SIGMA_MM)
    assert thick < 0.5 and lean > 2.5 * thick  # 25 mm of fat rounds it off



def test_a_narrow_bump_of_fat_thickness_never_shows_as_a_peg():
    # a 4 mm peg of extra fat (a bony-prominence floor) under thin fat on a flat fascia: rounded away, while a fascia cleft
    # of the same size still shows (the relief kept is the fascia's own)
    h, half = 2.0, 60.0
    ax = -half + np.arange(int(2 * half / h) + 1) * h
    X_, Y_, Z_ = np.meshgrid(ax, ax, ax, indexing="ij")
    E = Z_.astype(np.float32)  # the fascia is the plane z = 0
    band = np.nonzero(np.abs(E) < 30.0)
    pts = np.stack([X_[band], Y_[band]], 1)
    t = (2.0 + 3.0 * np.exp(-((pts ** 2).sum(1)) / (2 * 2.0 ** 2))).astype(np.float32)  # 2 mm of fat, a 3 mm peg 4 mm across
    G = SK.fat_surface(E, band, t, h, np.full(len(band[0]), 16.0, np.float32))
    col = lambda x, y: G[int((x + half) / h), int((y + half) / h), :]  # noqa: E731
    z = lambda v: float(np.interp(0.0, v, ax))  # noqa: E731  # where the column crosses zero (v rises with z)
    assert abs(z(col(0.0, 0.0)) - z(col(40.0, 0.0))) < 0.3
