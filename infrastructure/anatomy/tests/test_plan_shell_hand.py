"""The outside-in hand of the v3 shell: on the human plan's female skeleton in the A pose, every hand bone is enclosed with the
design's margin, the breadth and length meet the ANSUR II targets, relaxed fingers stay apart, the right hand mirrors the left
and the build is deterministic."""

import pytest

torch = pytest.importorskip("torch")

from anatomy.plan import bones, field as F  # noqa: E402
from anatomy.plan.pose import pose_joints  # noqa: E402
from anatomy.plan.resolve import resolve  # noqa: E402
from anatomy.plan.schema import load_plan  # noqa: E402
from anatomy.plan.shell import hand as H  # noqa: E402
from anatomy.plan.skeleton import build_skeleton  # noqa: E402

GENERATORS = ("carpal", "metacarpal", "phalanx")


@pytest.fixture(scope="module")
def body():
    plan = load_plan("human")
    res = resolve(plan, {"sex": "F"})
    skel = build_skeleton(plan, res, pose_joints(plan, "A"))
    only = [b for b, r in plan.bones.items() if r.get("generator") in GENERATORS]
    made = bones.make_bones(plan, res, skel, only=only)
    spec = H.design(plan)
    return plan, skel, made, spec, {s: H.hand(skel, s, spec) for s in ("L", "R")}


def surface_samples(node, voxel=1.0, half=0.2, limit=4000):
    lo, hi = node.bounds()
    p, _ = F.grid_points(lo, hi, voxel)
    d = F.evaluate(node, p, 3.0)
    p = p[d.abs() <= half]
    return p[:: max(1, p.shape[0] // limit)]


def test_the_design_is_in_the_plan(body):
    _, _, _, spec, _ = body
    assert spec["target"]["breadth"] == pytest.approx(77.8)
    assert spec["target"]["length"] == pytest.approx(180.3)


@pytest.mark.parametrize("side", ["L", "R"])
def test_every_hand_bone_is_inside_the_skin(body, side):
    _, _, made, _, skins = body
    for name, bone in made.items():
        if not name.endswith(f"_{side}"):
            continue
        p = surface_samples(bone.world)
        assert p.shape[0] > 0, name
        inside = -F.evaluate(skins[side], p, 10.0)
        # the samples lie within 0.2 mm of the bone surface: 1.5 mm of skin leaves at least 1.3 mm at a sample
        assert float(inside.min()) >= 1.3, (name, float(inside.min()))


def test_breadth_and_length_meet_the_targets(body):
    _, skel, _, spec, skins = body
    got = H.measure(skins["L"], skel, "L")
    assert got["breadth"] == pytest.approx(spec["target"]["breadth"], rel=0.03)
    assert got["length"] == pytest.approx(spec["target"]["length"], rel=0.03)
    assert got["circumference"] > got["breadth"] * 2
    assert all(got[f"girth{n}"] > 30.0 for n in (2, 3, 4, 5))


def test_the_fingertip_pulp_is_in_range(body):
    _, skel, _, spec, skins = body
    g = H._Geo(skel, "L")
    c = g.chain[3]
    axis = H._unit(c[3] - c[2])
    t = float(H._march(skins["L"], c[3][None], axis[None], 20.0)[0])
    lo, hi = spec["pulp"]
    assert lo - 0.3 <= t <= hi + 0.3


def test_adjacent_fingers_are_apart(body):
    _, skel, _, _, skins = body
    g = H._Geo(skel, "L")
    mids = {n: 0.5 * (g.chain[n][1] + g.chain[n][2]) for n in (2, 3, 4, 5)}
    for a, b in ((2, 3), (3, 4), (4, 5)):
        p = torch.as_tensor(0.5 * (mids[a] + mids[b]), dtype=torch.float32)[None]
        assert float(skins["L"].sdf(p, 10.0)) > 0.0, (a, b)


def test_the_right_hand_mirrors_the_left(body):
    _, _, _, _, skins = body
    lo, hi = skins["L"].bounds()
    p, _ = F.grid_points(lo, hi, 4.0)
    p = p[::7]
    q = p * torch.tensor([-1.0, 1.0, 1.0])
    near = (F.evaluate(skins["L"], p, 6.0).abs() < 6.0)
    a, b = F.evaluate(skins["L"], p, 6.0)[near], F.evaluate(skins["R"], q, 6.0)[near]
    assert a.numel() > 100
    assert float((a - b).abs().max()) < 0.05


def test_the_build_is_deterministic(body):
    _, skel, _, spec, skins = body
    again = H.hand(skel, "L", spec)
    lo, hi = skins["L"].bounds()
    p, _ = F.grid_points(lo, hi, 6.0)
    assert torch.equal(F.evaluate(skins["L"], p, 6.0), F.evaluate(again, p, 6.0))


def test_the_dials_act(body):
    _, skel, _, spec, _ = body
    wide = H.hand(skel, "L", spec, {"hand_size": 1.06})
    slim = H.hand(skel, "L", spec, {"finger_slimness": 0.9})
    base = H.measure(body[4]["L"], skel, "L")
    assert H.measure(wide, skel, "L")["breadth"] == pytest.approx(base["breadth"] * 1.06, rel=0.03)
    assert H.measure(slim, skel, "L")["girth3"] < base["girth3"]
