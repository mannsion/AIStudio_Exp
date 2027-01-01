"""The body-plan core: the torch field vocabulary (exactness, culling, operators, hulls, proxies, projection, gradients), plan expressions,
the plan loader with side expansion, dial resolution, skeleton placement (mirror symmetry, grounding, stature closure,
rest_world, poses) and the bone generator registry, on a three-bone plan written to a temporary folder."""

import json
import math

import pytest

torch = pytest.importorskip("torch")

from anatomy.plan import bones, expr, field as F, frames  # noqa: E402
from anatomy.plan.resolve import resolve  # noqa: E402
from anatomy.plan.schema import PlanError, ledger, load_plan  # noqa: E402
from anatomy.plan.skeleton import build_skeleton, joint_local  # noqa: E402

D = torch.float64


def pts(*rows):
    return torch.tensor(rows, dtype=D)


def test_primitives_are_exact_where_they_should_be():
    p = pts([3, 0, 0], [0, 0, 0], [0, 5, 0])
    assert torch.allclose(F.Sphere([0, 0, 0], 2.0).sdf(p), torch.tensor([1.0, -2.0, 3.0], dtype=D), atol=1e-6)
    cap = F.Capsule([0, 0, 0], [0, 10, 0], 1.0)
    assert torch.allclose(cap.sdf(pts([3, 5, 0], [0, 12, 0], [0, 5, 0])), torch.tensor([2.0, 1.0, -1.0], dtype=D), atol=1e-6)
    cone = F.RoundCone([0, 0, 0], [0, 10, 0], 2.0, 1.0)
    assert float(cone.sdf(pts([0, -3, 0]))) == pytest.approx(1.0, abs=1e-6)
    assert float(cone.sdf(pts([0, 13, 0]))) == pytest.approx(2.0, abs=1e-6)
    box = F.Box([0, 0, 0], [1, 2, 3])
    assert torch.allclose(box.sdf(pts([2, 0, 0], [0, 0, 0])), torch.tensor([1.0, -1.0], dtype=D), atol=1e-6)
    slab = F.Slab([0, 0, 0], [1, 0, 0], [0, 1, 0], [[-1, -1], [1, -1], [1, 1], [-1, 1]], 0.5)
    assert torch.allclose(slab.sdf(pts([0, 0, 2], [3, 0, 0], [0, 0, 0])), torch.tensor([1.5, 2.0, -0.5], dtype=D), atol=1e-6)
    cyl = F.Cylinder([0, 0, 0], [0, 4, 0], 1.0)
    assert torch.allclose(cyl.sdf(pts([3, 2, 0], [0, 6, 0])), torch.tensor([2.0, 2.0], dtype=D), atol=1e-6)


def test_a_round_tube_is_a_capsule_chain_and_an_ellipse_scales():
    line = torch.tensor([[0, 0, 0], [0, 5, 0], [0, 10, 0]], dtype=D)
    tube = F.Tube(line, torch.tensor([1.0, 1.0, 1.0], dtype=D))
    q = pts([2, 5, 0], [0, 3, 1.5], [0, 12, 0])
    assert torch.allclose(tube.sdf(q), F.Capsule([0, 0, 0], [0, 10, 0], 1.0).sdf(q), atol=1e-5)
    flat = F.Tube(line, torch.full((3,), 2.0, dtype=D), torch.full((3,), 0.5, dtype=D), up=[1.0, 0, 0])
    # the wide axis follows `up` (x), the thin one is z
    assert float(flat.sdf(pts([2, 5, 0]))) == pytest.approx(0.0, abs=1e-5)
    assert float(flat.sdf(pts([0, 5, 0.5]))) == pytest.approx(0.0, abs=1e-5)
    assert float(flat.sdf(pts([0, 5, 0]))) < 0


def test_unions_cull_without_changing_values_inside_the_band():
    torch.manual_seed(0)
    centers = torch.rand(40, 3, dtype=D) * 100
    spheres = [F.Sphere(c, 3.0) for c in centers]
    p = torch.rand(4000, 3, dtype=D) * 100
    brute = torch.stack([s.sdf(p) for s in spheres]).min(0).values
    band = 5.0
    got = F.Union(spheres).sdf(p, band)
    near = brute < band
    assert torch.allclose(got[near], brute[near], atol=1e-9)
    assert bool((got[~near] >= band - 1e-9).all())
    k = 2.0
    smooth = F.Union(spheres, k=k).sdf(p, band)
    exact = -k * torch.logsumexp(-torch.stack([s.sdf(p) for s in spheres]) / k, 0)
    near = exact < band
    assert torch.allclose(smooth[near], exact[near], atol=1e-2)  # culled children beyond 6k contribute < e^-6 each
    assert bool((smooth[near] <= brute[near] + 1e-9).all())


def test_operators_and_placement():
    s = F.Sphere([0, 0, 0], 2.0)
    M = frames.make(frames.rot("Z", 90), [10, 0, 0])
    moved = F.Transform(F.Sphere([5, 0, 0], 1.0), M)
    assert float(moved.sdf(pts([10, 5, 0]))) == pytest.approx(-1.0, abs=1e-6)  # (5,0,0) rotated 90° about z is (0,5,0)
    mir = F.Mirror(F.Sphere([5, 0, 0], 1.0))
    assert float(mir.sdf(pts([-5, 0, 0]))) == pytest.approx(-1.0, abs=1e-6)
    assert float(F.Offset(s, 1.0).sdf(pts([3, 0, 0]))) == pytest.approx(0.0, abs=1e-6)
    hole = F.Subtract(F.Box([0, 0, 0], [5, 5, 5]), F.Sphere([0, 0, 0], 2.0))
    assert float(hole.sdf(pts([0, 0, 0]))) == pytest.approx(2.0, abs=1e-6)
    lo, hi = moved.bounds()
    assert float(lo[1]) == pytest.approx(4.0, abs=1e-6) and float(hi[1]) == pytest.approx(6.0, abs=1e-6)
    which, d = F.Union([F.Sphere([0, 0, 0], 1.0), F.Sphere([10, 0, 0], 1.0)]).nearest(pts([9, 0, 0], [0.5, 0, 0]))
    assert which.tolist() == [1, 0]


def test_projection_gradient_and_parameter_gradients():
    r = torch.tensor(5.0, dtype=D, requires_grad=True)
    s = F.Sphere(torch.zeros(3, dtype=D), r)
    p = torch.tensor([[9.0, 1, 0], [0, -2, 1]], dtype=D)
    on = F.project(s, p, iterations=6)
    assert torch.allclose(torch.linalg.norm(on, dim=1), torch.full((2,), 5.0, dtype=D), atol=1e-6)
    g = F.gradient(s, p)
    assert torch.allclose(torch.linalg.norm(g, dim=1), torch.ones(2, dtype=D), atol=2e-2)  # O(h²/r²) stencil error
    on.norm(dim=1).sum().backward()
    assert float(r.grad) == pytest.approx(2.0, abs=1e-4)  # each projected point moves out with the radius


def test_autograd_gradients_match_central_differences_and_mirror():
    node = F.Union([F.Sphere([10.0, 0, 0], 4.0), F.Capsule([-10.0, -5, 0], [-10.0, 5, 0], 3.0)], k=1.5)
    p = pts([16, 1, 2], [-16, 1, 2], [3, 4, -1])
    exact = F.gradient(node, p)
    fd = F.gradient(node, p, h=1e-3)
    assert torch.allclose(exact, fd, atol=1e-5)
    f, g = F.value_and_gradient(node, p)
    assert torch.allclose(f, F.evaluate(node, p)) and torch.allclose(g, exact)
    lone = F.gradient(F.Sphere([0, 0, 0], 1.0), pts([0, 0, 5]))
    assert torch.allclose(lone, pts([0, 0, 1]), atol=1e-9)


def test_density_weighting_lets_a_narrow_site_lead_near_it():
    a = pts([0, 0, 0], [60, 0, 0])
    v = torch.tensor([1.0, 9.0], dtype=D)
    s = torch.tensor([10.0, 80.0], dtype=D)
    plain, dense = F.RBF(a, v, s), F.RBF(a, v, s, density=True)
    q = pts([12, 0, 0])
    assert float(plain.value(q)) > 5.0  # the wide site floods past the narrow one
    assert float(dense.value(q)) < 3.0  # the narrow site keeps its neighbourhood
    assert float(dense.value(pts([60, 0, 0]))) == pytest.approx(9.0, abs=1e-3)


def test_cached_boxes_follow_a_part_moved_in_place_after_clear_bounds():
    c = torch.tensor([0.0, 0.0, 0.0], dtype=D)
    u = F.Union([F.Sphere(c, 1.0), F.Sphere([50.0, 0, 0], 1.0)])
    q = pts([20, 0, 0])
    assert float(F.evaluate(u, q, band=2.0)) > 2.0
    c.add_(torch.tensor([20.0, 0, 0], dtype=D))
    F.clear_bounds(u)
    assert float(F.evaluate(u, q, band=2.0)) == pytest.approx(-1.0, abs=1e-6)


def test_a_hull_is_the_largest_face_distance_and_a_proxy_follows_its_new_child():
    # the unit cube [-1, 1]³ as six faces
    N = torch.tensor([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=D)
    hull = F.Hull(N, torch.ones(6, dtype=D), -torch.ones(3, dtype=D), torch.ones(3, dtype=D))
    got = hull.sdf(pts([0, 0, 0], [0.5, 0, 0], [3, 0, 0], [0, 0, -2]))
    assert torch.allclose(got, torch.tensor([-1.0, -0.5, 2.0, 1.0], dtype=D))
    a, b = F.Sphere([0, 0, 0], 1.0), F.Sphere([10.0, 0, 0], 2.0)
    proxy = F.Proxy(a)
    u = F.Union([proxy, F.Sphere([-50.0, 0, 0], 1.0)])
    q = pts([10, 0, 0])
    assert float(F.evaluate(u, q, band=2.0)) > 2.0
    proxy.child = b
    F.clear_bounds(u)  # the union's cached boxes walk into the proxy's new child
    assert float(F.evaluate(u, q, band=2.0)) == pytest.approx(-2.0, abs=1e-6)


def test_a_tube_with_a_repeated_point_stays_closed():
    tube = F.Tube(pts([0, 0, 0], [0, 0, 0], [0, 10, 0]), torch.tensor([2.0, 2.0, 2.0], dtype=D))
    far = pts([0, -200, 300], [100, 5, 0])
    assert bool((tube.sdf(far) > 50).all())  # a zero-length piece once made an unbounded slab
    assert float(tube.sdf(pts([0, 5, 0]))) == pytest.approx(-2.0, abs=1e-6)


def test_expressions_read_names_take_degrees_and_refuse_code():
    ns = {"femur.max_length": torch.tensor(400.0, dtype=D), "dial.legs": torch.tensor(1.1, dtype=D)}
    assert float(expr.value("2.38*femur.max_length/10 + 61.41", ns)) == pytest.approx(156.61)
    assert float(expr.value("sin(30) + cos(60)", ns)) == pytest.approx(1.0)
    assert float(expr.value("clamp(dial.legs, 0, 1)", ns)) == pytest.approx(1.0)
    assert float(expr.value("1 if dial.legs > 1 else 0", ns)) == 1.0
    assert expr.names_in(["femur.max_length*2", 3, "dial.legs"]) == {"femur.max_length", "dial.legs"}
    for bad in ["__import__('os')", "femur.max_length.__class__()", "[1][0]", "lambda: 1"]:
        with pytest.raises(expr.ExprError):
            expr.value(bad, ns)
    with pytest.raises(expr.ExprError):
        expr.value("tibia.max_length", ns)


def mini_plan(tmp_path):
    (tmp_path / "plan.json").write_text(json.dumps({
        "schema": "aistudio.bodyplan/1", "id": "mini", "sexes": ["F", "M"],
        "size": {"stature_mm": {"F": [1600, 60], "M": [1750, 70]}, "mass_kg": {"F": [60, 10], "M": [80, 12]}},
        "root": {"floor": 10, "top": "pelvis.top", "scalp": 5},
        "closure": {"stature": True}}))
    (tmp_path / "bones").mkdir()
    (tmp_path / "bones" / "a.json").write_text(json.dumps({"records": [
        {"id": "pelvis", "class": "segment", "frame": "root",
         "dims": {"width": {"F": [180, 10], "M": [170, 10], "src": "test", "scale": "A"}},
         "anchors": {"acetabulum": {"pos": ["pelvis.width/2", 0, 0]},
                     "top": {"pos": [0, "700*closure.stature", 0]}}},
        {"id": "femur", "sides": ["L", "R"], "class": "long", "generator": "test_rod", "frame": {"joint": "hip"},
         "dims": {"max_length": {"F": [400, 20], "M": [440, 20], "src": "test", "scale": "L"},
                  "radius": {"both": [12, 1], "unverified": True, "note": "guess"}},
         "derived": {"half": "femur.max_length/2"},
         "anchors": {"knee": {"pos": [0, "-femur.max_length", 0]}}}]}))
    (tmp_path / "bones" / "b.json").write_text(json.dumps({"records": [
        {"id": "tibia", "sides": ["L", "R"], "class": "long", "generator": "test_rod", "frame": {"joint": "knee"},
         "dims": {"max_length": {"F": [380, 20], "M": [410, 20], "src": "test", "scale": "L"},
                  "radius": {"both": [10, 1], "src": "test"}},
         "anchors": {"heel": {"pos": [0, "-tibia.max_length", 0], "contact": True}}}]}))
    (tmp_path / "joints.json").write_text(json.dumps({"records": [
        {"id": "hip", "sides": ["L", "R"], "type": "ball", "parent": "pelvis", "child": "femur", "at": "acetabulum",
         "rest": [0, 0, -5],
         "dofs": [{"name": "flexion", "axis": "X", "sign": -1}, {"name": "abduction", "axis": "Z", "sign": 1}]},
        {"id": "knee", "sides": ["L", "R"], "type": "hinge", "parent": "femur", "child": "tibia", "at": "knee",
         "rest_world": [0, 0, 0], "dofs": [{"name": "flexion", "axis": "X", "sign": 1}]}]}))
    (tmp_path / "dials.json").write_text(json.dumps({"records": [
        {"id": "sex", "kind": "choice", "options": ["F", "M"], "default": "F"},
        {"id": "stature", "kind": "number", "min": 1000, "max": 2200, "default": "mean", "mean_of": "stature_mm"},
        {"id": "mass", "kind": "number", "min": 30, "max": 200, "default": "mean", "mean_of": "mass_kg"},
        {"id": "legs", "kind": "number", "min": 0.8, "max": 1.2, "default": 1.0,
         "applies": [{"multiply": ["femur.max_length", "tibia.max_length"]}]}]}))
    return load_plan(tmp_path)


@bones.generator("test_rod")
def _rod(ctx):
    L = ctx.dim("max_length")
    r = ctx.dim("radius")
    a = torch.zeros(3, dtype=ctx.dtype)
    b = torch.stack([torch.zeros((), dtype=ctx.dtype), -L, torch.zeros((), dtype=ctx.dtype)])
    # an off-axis bump on the lateral (+x) side tells the mirror apart
    bump = F.Sphere(torch.stack([r, -L / 2, torch.zeros((), dtype=ctx.dtype)]), r * 0.6)
    return bones.BoneShape(F.Union([F.Capsule(a, b, r), bump]), landmarks={"lateral_bump": bump.c})


def test_plans_load_with_sides_measures_and_a_ledger(tmp_path):
    plan = mini_plan(tmp_path)
    assert set(plan.bones) == {"pelvis", "femur_L", "femur_R", "tibia_L", "tibia_R"}
    assert plan.get("bones", "femur_R")["base"] == "femur" and plan.get("bones", "femur_R")["side"] == "R"
    assert [r["field"] for r in ledger(plan)] == ["dims.radius"]
    res = resolve(plan, {"sex": "M", "stature": 1925, "legs": 1.05})
    assert res.f("stature_ratio") == pytest.approx(1.1)
    assert res.f("femur.max_length") == pytest.approx(440 * 1.1 * 1.05)
    assert res.f("femur.half") == pytest.approx(440 * 1.1 * 1.05 / 2)
    with pytest.raises(PlanError):
        resolve(plan, {"legs": 2.0})
    with pytest.raises(PlanError):
        resolve(plan, {"unknown": 1})


def test_the_skeleton_is_mirrored_grounded_and_closed_to_stature(tmp_path):
    plan = mini_plan(tmp_path)
    res = resolve(plan, {"sex": "F", "stature": 1700})
    sk = build_skeleton(plan, res)
    fl, fr = sk.rest["femur_L"][:3, 3], sk.rest["femur_R"][:3, 3]
    assert float(fl[0]) == pytest.approx(90.0) and float(fr[0]) == pytest.approx(-90.0)
    assert torch.allclose(sk.rest["tibia_L"][:3, 3] * torch.tensor([-1.0, 1, 1], dtype=D), sk.rest["tibia_R"][:3, 3])
    # the femur is tilted 5° about z (rest), the tibia is world-aligned again (rest_world)
    assert torch.allclose(sk.rest["tibia_L"][:3, :3], torch.eye(3, dtype=D), atol=1e-12)
    heel = sk.anchor("tibia_L", "heel", posed=False)[1, 3]
    assert float(heel) == pytest.approx(10.0)  # the contact sits on the floor pad
    top = sk.anchor("pelvis", "top", posed=False)[1, 3] + 5
    assert float(top) == pytest.approx(1700.0, abs=1e-6)
    # hip flexion swings the knee forward on both sides alike
    posed = build_skeleton(plan, res, pose={"hip_L": {"flexion": 90}, "hip_R": {"flexion": 90}})
    kl, kr = posed.rest["tibia_L"][:3, 3], posed.bones["tibia_L"][:3, 3]
    assert float(kr[2]) > float(kl[2]) + 300
    assert float(posed.bones["tibia_R"][2, 3]) == pytest.approx(float(posed.bones["tibia_L"][2, 3]), abs=1e-6)
    # abduction spreads the legs symmetrically
    spread = build_skeleton(plan, res, pose={"hip_L": {"abduction": 30}, "hip_R": {"abduction": 30}})
    assert float(spread.bones["tibia_L"][0, 3]) > float(sk.bones["tibia_L"][0, 3]) + 100
    assert float(spread.bones["tibia_R"][0, 3]) == pytest.approx(-float(spread.bones["tibia_L"][0, 3]), abs=1e-6)
    knee = joint_local(sk, "femur_R", "knee_R")
    assert torch.allclose(knee, joint_local(sk, "femur_L", "knee_L"), atol=1e-9)


def test_generated_bones_are_placed_and_mirrored(tmp_path):
    plan = mini_plan(tmp_path)
    res = resolve(plan, {})
    sk = build_skeleton(plan, res)
    made = bones.make_bones(plan, res, sk, dtype=D)
    assert set(made) == {"femur_L", "femur_R", "tibia_L", "tibia_R"}
    bl = sk.landmark("femur_L.lateral_bump", posed=False)
    br = sk.landmark("femur_R.lateral_bump", posed=False)
    half = torch.tensor([0.0, -res.f("femur.max_length") / 2, 0.0], dtype=D)
    axis_l = frames.apply(sk.rest["femur_L"], half)
    axis_r = frames.apply(sk.rest["femur_R"], half)
    assert float(bl[0]) > float(axis_l[0]) + 5 and float(br[0]) < float(axis_r[0]) - 5  # lateral on both sides
    assert float(made["femur_L"].world.sdf(bl[None])) < 0 and float(made["femur_R"].world.sdf(br[None])) < 0
    assert float(made["femur_R"].world.sdf(bl[None] * torch.tensor([1.0, 1, 1], dtype=D))) > 50
