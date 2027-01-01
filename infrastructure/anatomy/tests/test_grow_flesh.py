"""Flesh (anatomy/grow/flesh*.py): the joint table, the maps, the voxel room, the growth, the gates' arithmetic, and the plan's
bones placed inside the default carrier's skin and inside a long-legged, thin-armed, big-headed one.

The bones come from the plan grown here at a coarse voxel with no muscles (seconds, `flesh_canon.grow(muscles=False)`); the full
reference anatomy (minutes) is not needed by any of these tests.
"""
from __future__ import annotations

import numpy as np
import pytest

from anatomy.grow import carrier as C
from anatomy.grow import flesh as FL
from anatomy.grow import flesh_fill as FF
from anatomy.grow import flesh_place as FP

MIRROR = np.array([-1.0, 1.0, 1.0])


@pytest.fixture(scope="module")
def plan_joints():
    from anatomy.plan import body
    from anatomy.plan.resolve import resolve
    from anatomy.plan.schema import load_plan

    from anatomy.grow import flesh_canon

    plan = load_plan(flesh_canon.PLAN)
    res = resolve(plan, {"sex": flesh_canon.SEX}, 0)
    pose = {f"glenohumeral_{s}": {"abduction": flesh_canon.ARM_ABDUCTION} for s in "LR"}
    pose.update({f"radioulnar_{s}": {"pronation": flesh_canon.PRONATION} for s in "LR"})
    skel = body.grow(plan, res, pose, "skeleton", parts=("bone",)).skel
    return plan, {k: v[:3, 3].detach().double().numpy() for k, v in skel.joints.items()}


@pytest.fixture(scope="module")
def bones_canon():
    from anatomy.grow import flesh_canon

    return flesh_canon.grow(muscles=False, voxel=2.0, bone_faces=80_000)


def _toon_fit():
    fit = C.default_fit(1.62, "t")
    for name, e in fit["bones"].items():
        base = name.split(".")[0]
        if base in ("upperleg01", "upperleg02", "lowerleg01", "lowerleg02"):
            e["length"], e["girth"] = 1.2, 0.85
        if base in ("upperarm01", "upperarm02", "lowerarm01", "lowerarm02"):
            e["girth"] = 0.75
        if base == "head":
            e["length"], e["girth"] = 1.3, 1.3
    return C.place(fit)


def _goblin_fit():
    """A lanky body under a small bald head (the skull must fit inside the scalp itself, no hair to hide in; a head's length
    and girth go together, as the fit sets them: its length alone stretches it toward its first child, the left eye)."""
    fit = C.default_fit(1.62, "t")
    for name, e in fit["bones"].items():
        base = name.split(".")[0]
        if base in ("upperarm01", "upperarm02", "lowerarm01", "lowerarm02", "lowerleg01", "lowerleg02"):
            e["length"], e["girth"] = 1.15, 0.7
        if base in ("head", "eye"):
            e["length"], e["girth"] = 0.9, 0.9
    return C.place(fit)


# ---------------------------------------------------------------------------------------------------------------- the table


def test_every_group_names_real_joints_and_carrier_bones(plan_joints):
    _, joints = plan_joints
    bones = set(C.load().bones)

    def plan_points(spec):
        return [s for x in (spec if isinstance(spec, list) else [spec]) for s in [x]]

    def car_points(spec):
        return [x[5:] if x.startswith("tail:") else x for x in (spec if isinstance(spec, list) else [spec])]

    for g in FP.groups():
        for k in ("a", "b", "c", "c2"):
            if k in g:
                for j in plan_points(g[k]):
                    assert j in joints, (g["id"], j)
        for k in ("A", "B", "C", "C2"):
            if k in g:
                for b in car_points(g[k]):
                    assert b in bones, (g["id"], b)
        for b in g["girth"]:
            assert b in bones, (g["id"], b)


def test_every_plan_bone_has_a_map(plan_joints):
    plan, _ = plan_joints
    grouped = {b for g in FP.groups() for b in g["bones"]}
    for b in plan.kind("bones"):
        assert b in grouped or FP.head_bone(b) or b in FP.NECK, b


def test_groups_are_mirrored():
    ids = {g["id"]: g for g in FP.groups()}
    for gid, g in ids.items():
        if gid.endswith("_L"):
            r = ids[gid[:-2] + "_R"]
            assert [b[:-2] for b in g["bones"]] == [b[:-2] for b in r["bones"]]


# ---------------------------------------------------------------------------------------------------------------- the maps


def _bodies(fit):
    car = C.load()
    char = FP.body_of(C.pose(fit), car.bones)
    ref = FP.body_of(C.pose(C.default_fit(1.62, "t")), car.bones)
    return car, char, ref


def test_maps_send_each_plan_joint_to_its_carrier_joint(plan_joints):
    _, joints = plan_joints
    car, char, ref = _bodies(_toon_fit())
    maps = FP.place(joints, {"skull": (np.zeros(3), np.ones(3) * 100.0)}, char, ref, car.bones, car.weights, car.regions)
    for g in FP.groups():
        m = maps["groups"][g["id"]][0]
        a = FP._plan_point(joints, g["a"])
        assert np.allclose(m(a), FP._car_point(char, g["A"]), atol=1e-6), g["id"]
        if "b" in g:  # the segment's far end lands on the far joint (length from the joints)
            assert np.allclose(m(FP._plan_point(joints, g["b"])), FP._car_point(char, g["B"]), atol=1e-6), g["id"]


def test_girths_are_one_on_the_reference_and_follow_a_thinner_limb(plan_joints):
    _, joints = plan_joints
    car, char, ref = _bodies(C.default_fit(1.62, "t"))
    same = FP.place(joints, {"skull": (np.zeros(3), np.ones(3) * 100.0)}, char, ref, car.bones, car.weights, car.regions)
    for gid, g in same["girth"].items():
        if gid != "head":
            assert np.allclose(g, 1.0, atol=1e-6), gid
    car, char, ref = _bodies(_toon_fit())
    toon = FP.place(joints, {"skull": (np.zeros(3), np.ones(3) * 100.0)}, char, ref, car.bones, car.weights, car.regions)
    assert max(toon["girth"]["upperarm_L"]) < 0.9
    assert max(toon["girth"]["forearm_R"]) < 0.9
    assert FP.bone_scale(0.8) == 0.8 and abs(FP.bone_scale(1.6) - (1 + 0.6 / 3)) < 1e-12


def test_maps_are_symmetric(plan_joints):
    _, joints = plan_joints
    car, char, ref = _bodies(_toon_fit())
    maps = FP.place(joints, {"skull": (np.zeros(3), np.ones(3) * 100.0)}, char, ref, car.bones, car.weights, car.regions)
    rng = np.random.default_rng(1)
    for g in FP.groups():
        if not g["id"].endswith("_L"):
            continue
        left, right = maps["groups"][g["id"]][0], maps["groups"][g["id"][:-2] + "_R"][0]
        a = FP._plan_point(joints, g["a"])
        p = a + rng.normal(0, 15.0, (20, 3))
        assert np.abs(left(p) * MIRROR - right(p * MIRROR)).max() < 1.0, g["id"]


# ---------------------------------------------------------------------------------------------------------------- the fill


def _box(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    V = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4],
                  [1, 5, 7], [1, 7, 3]])
    return V, F


def test_inside_counts_a_box():
    V, F = _box([0.3, 0.2, 0.1], [40.3, 20.2, 10.1])
    grid = FF.Grid.around(V, 1.0)
    cells = FF.inside(grid, V, F)
    assert abs(int(cells.sum()) - 40 * 20 * 10) <= 0.03 * 8000
    s = FF.Surface(V, F)
    assert s.sd(np.array([[20.0, 10.0, 5.0]]))[0] < 0 < s.sd(np.array([[50.0, 10.0, 5.0]]))[0]
    moved, n = s.push(np.array([[20.0, 10.0, 9.5], [20.0, 10.0, 5.0]]), 2.0)
    assert n == 1 and s.sd(moved[:1])[0] <= -2.0 + 1e-6 and np.allclose(moved[1], [20.0, 10.0, 5.0])


def test_grow_splits_room_between_fibres_and_marks_tendon():
    grid = FF.Grid(np.zeros(3), 1.0, (40, 30, 10))
    room = np.ones(grid.shape, bool)
    s = np.linspace(0, 1, 30)
    a = np.stack([np.full(30, 10.0), s * 29, np.full(30, 5.0)], 1)
    b = np.stack([np.full(30, 30.0), s * 29, np.full(30, 5.0)], 1)
    fib = FF.Fibres(np.concatenate([a, b]), np.full(60, 2.0), np.repeat([0, 1], 30), np.concatenate([s, s]),
                    np.concatenate([s < 0.8, np.ones(30, bool)]), np.repeat([0, 1], 30))
    labels, tendon = FF.grow(grid, room, fib, 1.0)
    assert (labels[:19, 5:20] == 0).all() and (labels[21:, 5:20] == 1).all()
    assert tendon[10, 27, 5] and not tendon[10, 5, 5] and not tendon[30, 27, 5]
    # the midline tie goes to the cell's own side
    fib2 = FF.Fibres(np.array([[15.0, 10, 5], [25.0, 10, 5]]), np.array([1.0, 1.0]), np.array([0, 1]), np.zeros(2),
                     np.ones(2, bool), np.array([0, 1]))
    lab2, _ = FF.grow(grid, room, fib2, 1.0, np.array([-1, 1]), midline=20.0)
    assert lab2[19, 10, 5] == 0 and lab2[21, 10, 5] == 1


def test_clearance_keeps_a_mesh_off_skin_points_and_out_of_spheres():
    import open3d as o3d

    m = o3d.geometry.TriangleMesh.create_sphere(radius=20.0, resolution=40)
    V, F = np.asarray(m.vertices), np.asarray(m.triangles)
    skin = FF.Surface(*_box([-30.0, -30.0, -30.0], [30.0, 30.0, 30.0]))
    # skin points 1 mm off the tissue (a crease reaching in), pressing in along their inward normals; a ball over one side
    pts = np.array([[0.0, 0.0, 21.0], [21.0, 0.0, 0.0], [0.0, -21.0, 0.0]])
    inward = -pts / np.linalg.norm(pts, axis=1, keepdims=True)
    clear = FF.Clearance(pts, [(np.array([0.0, 22.0, 0.0]), 6.0)], 2.0, inward, skin)
    V2, moved = clear.apply(V, F)
    assert moved > 0
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(V2.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    d = scene.compute_distance(o3d.core.Tensor(pts.astype(np.float32))).numpy()
    assert (d >= 2.0 - 1e-3).all()
    assert (np.linalg.norm(V2 - [0.0, 22.0, 0.0], axis=1) >= 6.0 + FF.EYE_CLEAR_MM - 1e-6).all()
    assert (skin.sd(V2) <= -2.0 + 1e-3).all()
    # the eyeballs alone: only the vertices inside the ball move, onto its surface
    V3, k = clear.out_of_spheres(V)
    inside = np.linalg.norm(V - [0.0, 22.0, 0.0], axis=1) < 6.0 + FF.EYE_CLEAR_MM
    assert k == int(inside.sum()) > 0 and np.allclose(V3[~inside], V[~inside])
    assert (np.linalg.norm(V3 - [0.0, 22.0, 0.0], axis=1) >= 6.0 + FF.EYE_CLEAR_MM - 1e-9).all()


def test_settle_honours_depth_spheres_and_anchors():
    V, F = _box([-50.0, -50.0, -50.0], [50.0, 50.0, 50.0])
    skin = FF.Surface(V, F)
    rng = np.random.default_rng(3)
    P = rng.uniform(-44.0, 44.0, (400, 3))
    depth = np.where(P[:, 2] > 0, 9.0, 2.0)  # the front needs more
    ball = (np.array([0.0, 0.0, 30.0]), 6.0)
    c, sc, sh, rot, rep = FP.settle(P, skin, 2.0, np.eye(3), lock_shift=(), lock_scale=(), depth=depth, spheres=[ball],
                                    anchors=[(np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, -3.0]))])
    Q = c + ((P - c) * sc) @ rot.T + sh
    assert (skin.sd(Q) + depth).max() <= 0.05
    assert rep["spheres"] <= 0.5 and rep["anchorsMm"][0] < 3.0


def _rod(centre, radius: float, half: float, n: int = 900, seed: int = 5) -> np.ndarray:
    """Points on a rod along x about `centre`: a limb's bone."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(0.0, 2.0 * np.pi, n)
    x = rng.uniform(-half, half, n)
    return np.asarray(centre, np.float64) + np.stack([x, radius * np.cos(a), radius * np.sin(a)], axis=1)


def test_settle_moves_a_bone_into_place_before_it_makes_it_smaller():
    # a limb 60 mm across and a bone 44 mm across lying 12 mm off its middle: it fits where it belongs, at its own size
    skin = FF.Surface(*_box([-200.0, -30.0, -30.0], [200.0, 30.0, 30.0]))
    P = _rod([0.0, 12.0, 0.0], 22.0, 150.0)
    c, sc, sh, rot, rep = FP.settle(P, skin, 2.0, np.eye(3), reach=20.0)
    assert rep["before"] > 5.0 and rep["after"] <= 0.05
    assert sc[1] > 0.95 and sc[2] > 0.95, "the bone was shrunk where a shift was enough"
    assert -14.0 < sh[1] < -6.0 and abs(sh[0]) < 1.0


def test_settle_sizes_both_sides_of_a_body_alike():
    # the same thin limb and bone on each side, mirrored: one size for both (a stuck solve once left one femur a spike)
    out = {}
    for side, x in (("L", 1.0), ("R", -1.0)):
        skin = FF.Surface(*_box([-200.0, -24.0 + 9.0 * x, -24.0], [200.0, 24.0 + 9.0 * x, 24.0]))
        P = _rod([0.0, 0.0, 0.0], 25.0, 150.0, seed=5 if side == "L" else 11)
        c, sc, sh, rot, rep = FP.settle(P, skin, 2.0, np.eye(3), reach=20.0)
        out[side] = (sc, sh, rep)
        assert rep["after"] <= 0.3
    assert np.allclose(out["L"][0], out["R"][0], atol=0.03)
    assert abs(out["L"][1][1] + out["R"][1][1]) < 1.5 and out["L"][1][1] * out["R"][1][1] < 0


def test_settle_never_moves_a_group_past_its_reach():
    # a group far too large for its place, with room 60 mm away: it is made smaller where it is, never moved there
    skin = FF.Surface(*_box([-200.0, -20.0, -20.0], [200.0, 200.0, 20.0]))
    P = _rod([0.0, 0.0, 0.0], 30.0, 150.0)
    c, sc, sh, rot, rep = FP.settle(P, skin, 2.0, np.eye(3), reach=10.0)
    assert np.linalg.norm(sh) <= 10.0 + 1e-6
    assert sc[2] < 0.75
    free = FP.settle(P, skin, 2.0, np.eye(3))[2]
    assert np.linalg.norm(free) > 10.0, "the case no longer tempts the solve to move away"


def test_reach_is_a_share_of_the_body_and_never_more_than_the_groups_own_width():
    thigh = _rod([0.0, 0.0, 0.0], 40.0, 200.0)
    finger = _rod([0.0, 0.0, 0.0], 5.0, 20.0)
    assert FP.reach_of(thigh, np.eye(3), 1750.0) == pytest.approx(FP.SETTLE_REACH * 1750.0)
    assert FP.reach_of(finger, np.eye(3), 1750.0) == pytest.approx(FP.SETTLE_REACH_OWN * 10.0, rel=0.05)


def test_densify_never_joins_two_fibres():
    P = np.array([[0.0, 0, 0], [10, 0, 0], [100, 0, 0], [110, 0, 0]])
    fib = FF.Fibres(P, np.ones(4), np.zeros(4, np.int64), np.array([0, 1, 0, 1.0]), np.ones(4, bool), np.array([0, 0, 1, 1]))
    d = FF.densify(fib, 2.0)
    assert not ((d.points[:, 0] > 12) & (d.points[:, 0] < 98)).any()


# ---------------------------------------------------------------------------------------------------------------- arithmetic


def test_gate_and_measure_arithmetic():
    assert FL.gate("x", "x", 3.0, 3.0, "", "<=", "")["ok"] and not FL.gate("x", "x", 3.1, 3.0, "", "<=", "")["ok"]
    assert FL.gate("x", "x", 0.5, 0.5, "mm", ">=", "")["ok"] and not FL.gate("x", "x", 0.4, 0.5, "mm", ">=", "")["ok"]
    assert FF.lr_difference(0.0, 0.0) == 0.0 and abs(FF.lr_difference(110.0, 90.0) - 0.2) < 1e-12
    assert abs(FF.fat_share(0.0) - FF.FAT_LOW) < 1e-12 and FF.fat_share(0.5) == 1.0 and abs(FF.fat_share(1.0) - FF.FAT_HIGH) < 1e-12
    names = np.array(["leg", "leg", "arm", "arm"], dtype=object)
    assert FF.region_minimum(np.array([3.0, 1.0, 5.0, 4.0]), names) == {"leg": 1.0, "arm": 4.0}
    V, F = _box([0, 0, 0], [10, 20, 30])
    assert abs(FF.mesh_volume(V, F) - 6000.0) < 1e-6
    with pytest.raises(ValueError):
        FL.params_of({"bodyFat": 1.5})
    with pytest.raises(ValueError):
        FL.params_of({"thickness": 1})
    assert FL.params_of({}) == {"bodyFat": 0.5, "muscle": 0.5}


def test_fat_prior_follows_the_dial_and_is_thin_on_the_fingers():
    car = C.load()
    V = C.pose(C.default_fit(1.62, "t")).vertices * 1000.0
    lean = FF.fat_prior(V, car.faces.astype(np.int64), car.regions, 0.0)
    soft = FF.fat_prior(V, car.faces.astype(np.int64), car.regions, 1.0)
    torso, fingers = car.regions["torso"], car.regions["fingers_l"]
    assert soft[torso].mean() > 2.5 * lean[torso].mean()
    assert np.median(soft[fingers]) < 0.3 * np.median(soft[torso])
    assert np.median(soft[car.regions["breast_l"]]) > np.median(soft[torso])


def test_tissue_floors_families_and_measure():
    assert FL.family("parietal_L") == "cranium" and FL.family("frontal") == "brow" and FL.family("metacarpal3_R") == "knuckles"
    assert FL.family("tibia_L") == "shin" and FL.family("femur_L") is None and FL.family("finger2_distal_L") is None
    small, big = FL.tissue_floors(0.5), FL.tissue_floors(1.3)
    assert small["cranium"] == FL.TISSUE_MM["cranium"] * FL.HEAD_SCALE_RANGE[0]  # held to the range
    assert abs(big["cranium"] - 1.3 * FL.TISSUE_MM["cranium"]) < 1e-12 and big["shin"] == small["shin"] == FL.TISSUE_MM["shin"]
    assert min(FL.tissue_floors(0.1).values()) >= FL.COVER_MM
    V, F = _box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0])
    got = FL.bone_tissue(np.array([[5.0, 5.0, 14.0], [5.0, 5.0, 30.0]]), {"tibia_L": (V, F), "femur_L": (V + 100.0, F)})
    assert set(got) == {"shin"} and abs(got["shin"] - 4.0) < 1e-4


def test_a_bone_short_of_its_tissue_is_fitted_to_the_offset_skin():
    skin = FF.Surface(*_box([-50.0, -50.0, -50.0], [50.0, 50.0, 50.0]))
    plate = np.array([[x, y, 48.0] for x in np.linspace(-30, 30, 7) for y in np.linspace(-30, 30, 7)]
                     + [[x, y, 40.0] for x in np.linspace(-30, 30, 7) for y in np.linspace(-30, 30, 7)])
    out, _, moved = FL._shrink_inside(plate, skin, 4.0, thin=False)
    assert moved == 49 and (skin.sd(out) <= -4.0 + 0.02).all()
    assert np.allclose(out[49:], plate[49:]) and np.allclose(out[:49, :2], plate[:49, :2], atol=1e-4)  # inner face, outline kept


# ---------------------------------------------------------------------------------------------------------------- bones inside


@pytest.mark.parametrize("fit", [C.default_fit(1.62, "t"), _toon_fit(), _goblin_fit()], ids=["default", "toon", "goblin"])
def test_plan_bones_land_inside_the_skin(bones_canon, fit):
    car = C.load()
    skin_m = C.pose(fit).vertices
    raw, SV, skin_faces = FL.closed_skin(skin_m)
    skin = FF.Surface(SV, skin_faces)
    out = FL.Layers()
    eyes = FL.eyeballs(raw, skin)
    assert len(eyes) == 2
    clear = FF.Clearance(SV[car.regions["skin"]], eyes, FL.COVER_MM)
    FL.place_bones(bones_canon, SV, skin, fit, None, out, lambda *a: None, clear=clear)
    assert len(out.bones) >= 190  # the ear ossicles are below a 2 mm voxel
    # nothing in an eyeball, the orbits' centres near the eyeballs'
    for e, r in eyes:
        assert min(float(np.linalg.norm(V - e, axis=1).min()) for V, _ in out.bones.values()) >= r + FF.EYE_CLEAR_MM - 0.05
    assert max(out.report["settled"]["head"]["anchorsMm"]) < 8.0
    worst = max(float(skin.sd(V).max()) for V, _ in out.bones.values())
    assert worst <= -FL.COVER_MM + 0.05
    # every bone that runs just under the skin has its soft tissue over it, the skull's scaled with the head
    outer = np.setdiff1d(car.regions["skin"], np.concatenate([car.regions[k] for k in FL.INNER_SURFACES]))
    tissue = FL.bone_tissue(SV[outer], out.bones)
    floors = FL.tissue_floors(out.report["headScale"])
    assert {"cranium", "brow", "jaw", "shin", "elbow", "knuckles", "collarbone"} <= set(tissue)
    for k, v in tissue.items():
        assert v >= FL.TISSUE_SHARE * floors[k], (k, v, floors[k])
    # the skull is in the head, the hands' bones in the hands, the feet's on the floor and the pelvis between the hips
    head = SV[car.regions["head"]]
    skull = out.bones["skull"][0] if "skull" in out.bones else out.bones["frontal"][0]
    assert skull[:, 1].min() > head[:, 1].min() - 30.0 and skull[:, 1].max() < head[:, 1].max()
    for s, hand in (("L", "hand_l"), ("R", "hand_r")):
        h = SV[car.regions[hand]]
        mc = out.bones[f"metacarpal3_{s}"][0].mean(axis=0)
        assert np.all(mc > h.min(axis=0)) and np.all(mc < h.max(axis=0))
        calc = out.bones[f"calcaneus_{s}"][0]
        assert 0.0 < calc[:, 1].min() < 35.0  # the heel pad
    # left and right bones mirror each other (their boxes; vertex means depend on how each side was decimated), those thinned
    # or pushed vertex by vertex aside (few: the slim fingers and toes, and the bones fitted under their least tissue)
    thinned = set(out.report["bonesShrunk"])
    assert len(thinned) < 0.3 * len(out.bones)
    for b, (V, _) in out.bones.items():
        if b.endswith("_L") and b[:-2] + "_R" in out.bones and not {b, b[:-2] + "_R"} & thinned:
            R = out.bones[b[:-2] + "_R"][0] * MIRROR
            assert np.abs(V.min(axis=0) - R.min(axis=0)).max() < 4.0 and np.abs(V.max(axis=0) - R.max(axis=0)).max() < 4.0, b


# ---------------------------------------------------------------------------------------------------------------- coverage and alike


def test_grow_covers_the_cells_near_a_bone_with_the_nearest_muscle_beyond_a_tendons_reach():
    grid = FF.Grid(np.zeros(3), 1.0, (40, 30, 10))
    room = np.ones(grid.shape, bool)
    s = np.linspace(0, 1, 30)
    a = np.stack([np.full(30, 10.0), s * 15, np.full(30, 5.0)], 1)
    fib = FF.Fibres(a, np.full(30, 2.0), np.zeros(30, np.int64), s, s < 0.5, np.zeros(30, np.int64))
    labels, tendon = FF.grow(grid, room, fib, 0.5)
    assert labels[10, 29, 5] == -1  # 14 mm past the fibre's end: beyond a tendon's short reach, no muscle
    near = np.zeros(grid.shape, bool)
    near[5:15, 22:30, :] = True
    extra, extra_tendon = FF.grow(grid, room, fib, 0.5, only=near, reach_all=45.0)
    assert (extra[5:15, 22:30, :] == 0).all() and (extra[:5] == -1).all() and (extra[:, :22] == -1).all()  # only the cells asked, all taken
    assert extra_tendon[10, 29, 5]


def test_alike_mirrors_the_left_onto_the_right_as_the_twin():
    grid = FF.Grid.around(np.array([[-30.0, 0, 0], [30.0, 0, 0]]), 3.0, mirror=True)
    assert grid.shape[0] % 2 == 0 and abs(grid.lo[0] + (grid.shape[0] - 1) * grid.h + grid.lo[0]) < 1e-9  # the cells pair across x = 0
    labels = np.full(grid.shape, -1, np.int32)
    tendon = np.zeros(grid.shape, bool)
    labels[grid.shape[0] // 2 + 2, 3, 3] = 0  # a cell of muscle 0 (a left muscle) at x > 0
    labels[grid.shape[0] // 2 - 4, 3, 3] = 1  # a stray cell of the right twin on the right: gone
    labels[grid.shape[0] // 2 + 1, 4, 4] = 2  # a midline muscle: its own twin
    tendon[grid.shape[0] // 2 + 2, 3, 3] = True
    out, ten = FF.alike(labels, tendon, np.array([1, 0, 2]))
    n = grid.shape[0]
    assert out[n // 2 - 3, 3, 3] == 1 and ten[n // 2 - 3, 3, 3]  # the mirror cell holds the twin
    assert out[n // 2 - 4, 3, 3] == -1  # the right's own labels are replaced
    assert out[n // 2 + 2, 3, 3] == 0 and out[n // 2 - 2, 4, 4] == 2 and out[n // 2 + 1, 4, 4] == 2


def test_a_muscle_in_a_room_two_cells_thick_is_meshed_whole():
    grid = FF.Grid(np.zeros(3), 3.0, (30, 30, 12))
    room = np.zeros(grid.shape, bool)
    room[5:25, 5:25, 5:7] = True  # a layer two cells thick between skin and bone
    mask = room.copy()
    V0, F0 = FF.mesh_mask(grid, mask)  # blurred as a free mask it is thin and ragged or gone
    V, F = FF.mesh_mask(grid, mask, room=room)
    assert len(F) and np.ptp(V[:, 0]) > 50.0 and np.ptp(V[:, 1]) > 50.0  # its whole breadth
    assert len(F) >= len(F0) * 0.8 or len(F0) == 0
    one = np.zeros(grid.shape, bool)
    one[5:25, 5:25, 5] = True  # one cell thick
    Vo, Fo = FF.mesh_mask(grid, one, room=one)
    assert len(Fo) and np.ptp(Vo[:, 0]) > 50.0  # still there
    assert not len(FF.mesh_mask(grid, one)[1])  # as a free mask it would vanish


def test_windows_find_a_rib_with_no_muscle_over_it_and_leave_the_strips_and_free_bones():
    def box(lo, hi):
        V, F = _box(lo, hi)
        return V, F

    bones = {"rib5_L": box([40, 0, 0], [80, 6, 6]), "sternum": box([-20, 0, 0], [20, 6, 6]), "clavicle_L": box([100, 0, 0], [140, 6, 6]),
             "l3": box([-4, 0, 0], [4, 6, 6])}
    over = box([55, -4, 8], [90, 10, 14])  # a muscle over the rib only
    muscles = {"m": (over[0], over[1], np.zeros(len(over[0])))}
    pts = np.array([[60.0, 3.0, 20.0],  # over the rib and the muscle: covered
                    [60.0, 3.0, -20.0],  # under the rib's other side: no muscle there, the rib is nearest
                    [0.0, 3.0, 20.0],  # over the sternum's midline strip: shows
                    [18.0, 3.0, 20.0],  # over the sternum beyond the strip: a window
                    [120.0, 3.0, 20.0],  # over a collarbone: shows
                    [0.0, 3.0, -20.0]])  # over the spine's tip: shows
    bare, owner = FL.windows(pts, bones, muscles)
    assert bare.tolist() == [False, True, False, True, False, False]
    assert owner[3] == "sternum"


def test_pair_balance_ignores_small_pairs_and_names_the_worst():
    rows = FL.pair_balance({"a_L": 4.7, "a_R": 6.8, "b_L": 20.0, "b_R": 30.0, "c_L": 1.0, "c_R": 3.5, "d_L": 50.0, "d_R": 50.0, "e_L": 9.0})
    assert [r[0] for r in rows][0] == "b" and rows[0][3] == pytest.approx(0.4)
    got = {r[0]: r[3] for r in rows}
    assert got["a"] == 0.0 and got["d"] == 0.0 and "c" not in got and "e" not in got  # under 3 cm³, alike, too small, unpaired
