"""The mold (anatomy/plan/mold/, anatomy/ops/plan_mold.py): the rig's pixel mapping, exact triangulation, the silhouette fill, interval
matching and support offsets on synthetic cylinders, the support-to-girth estimate on an ellipse, and (slow, `ANATOMY_SLOW=1`) a
recovery of known dials from a body rasterized with the rig."""
import math
import os
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("scipy")

from anatomy.plan.mold import dials as D, raster, rig, shell as SH, supports as S, triangulate as T  # noqa: E402


def cylinder(r, y0=0.0, y1=1000.0, n=96, rings=11):
    ys = np.linspace(y0, y1, rings)
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    V = np.array([[r * math.cos(t), y, r * math.sin(t)] for y in ys for t in a])
    F = []
    for i in range(rings - 1):
        for j in range(n):
            p, q = i * n + j, i * n + (j + 1) % n
            F += [[p, q, p + n], [q, q + n, p + n]]
    return V, np.array(F)


def cams():
    return rig.body_cameras(np.array([[-400.0, 0, -100], [400, 1700, 100]]))


def test_projection_round_trip_and_pixel_convention():
    for cam in cams():
        P = np.array([[10.0, 800, -30], [-120, 300, 55]])
        for p, (u, v) in zip(P, rig.project(cam, P)):
            o = rig.ray_origin(cam, u, v)
            assert abs((o - p) @ rig.vec(cam, "right")) < 1e-9 and abs((o - p) @ rig.vec(cam, "up")) < 1e-9
    front, left = cams()[0], cams()[2]
    assert rig.vec(front, "right") == pytest.approx([1, 0, 0]) and rig.vec(left, "right") == pytest.approx([0, 0, -1])
    assert rig.project(front, [front["center"]])[0] == pytest.approx([front["width"] / 2, front["height"] / 2])


def test_triangulation_is_exact_without_noise_and_refuses_parallel_views():
    cs = cams()
    P = np.array([37.0, 912.0, -48.0])
    uv = [rig.project(c, [P])[0] for c in cs]
    assert T.triangulate(cs, uv) == pytest.approx(P, abs=1e-6)
    assert T.triangulate([cs[0], cs[4]], [uv[0], uv[4]]) is None  # front and back share their right axis
    assert T.triangulate([cs[0], cs[2]], [uv[0], uv[2]]) == pytest.approx(P, abs=1e-6)


def test_lift_pairs_uses_the_same_visible_views_for_both_sets():
    cs = [cams()[0], cams()[2], cams()[6]]  # front, left, right
    P = np.array([60.0, 1000.0, 20.0])  # keypoint 5: the left shoulder
    ds = []
    for c in cs:
        k = [[0.0, 0.0, 0.0] for _ in range(133)]
        u, v = rig.project(c, [P])[0]
        k[5] = [u, v, 0.9]
        ds.append(k)
    td, to, used = T.lift_pairs(cs, ds, ds, [5])
    assert used[5] == ["front", "left"]  # the right view cannot see a left point
    assert td[5] == pytest.approx(P, abs=1e-6)


def test_orient_keypoints_unswaps_left_and_right_on_rear_and_front_views():
    back = cams()[4]  # azimuth 180, right_x = -1: anatomical L (+X) projects to smaller u than R (-X)
    kp = [[0.0, 0.0, 0.0] for _ in range(133)]
    kp[5], kp[6] = [900.0, 500.0, 0.9], [600.0, 500.0, 0.9]  # detector swapped L/R shoulders on rear silhouette
    kp[9], kp[10] = [1000.0, 800.0, 0.9], [500.0, 800.0, 0.9]
    kp[91], kp[112] = [1010.0, 820.0, 0.8], [490.0, 820.0, 0.8]
    fixed = T.orient_keypoints(kp, back)
    assert fixed[5][0] == 600.0 and fixed[6][0] == 900.0
    assert fixed[9][0] == 500.0 and fixed[10][0] == 1000.0
    assert fixed[91][0] == 490.0 and fixed[112][0] == 1010.0
    # Already-oriented points stay untouched
    assert T.orient_keypoints(fixed, back) == fixed
    # Hands flipped while wrists are already oriented still get unswapped, and usable rejects a hand on the wrong wrist
    hands_only = [list(pt) for pt in fixed]
    hands_only[91], hands_only[112] = list(fixed[112]), list(fixed[91])
    assert T.orient_keypoints(hands_only, back)[91][0] == 490.0
    assert T.usable(fixed, 91, 180.0) and not T.usable(hands_only, 91, 180.0)


def test_face_ratios_measure_frontal_xy_and_profile_nose_midline():
    F = T.FACE
    ours = {
        F + 8: np.array([0.0, 1480.0, 66.0]),
        F + 27: np.array([0.0, 1570.0, 68.0]),
        F + 30: np.array([0.0, 1545.0, 88.0]),
        F + 31: np.array([-16.0, 1538.0, 74.0]),
        F + 33: np.array([0.0, 1536.0, 76.0]),
        F + 35: np.array([16.0, 1538.0, 74.0]),
        F + 36: np.array([-44.0, 1572.0, 56.0]),
        F + 39: np.array([-16.0, 1570.0, 62.0]),
        F + 42: np.array([16.0, 1570.0, 62.0]),
        F + 45: np.array([44.0, 1572.0, 56.0]),
    }
    # Drawn has identical frontal (X, Y) eye/nose geometry and nasal profile, but inner eye corners shifted -16 mm in Z on side views
    drawn = {k: v.copy() for k, v in ours.items()}
    drawn[F + 39][2] -= 16.0
    drawn[F + 42][2] -= 16.0
    ratios = T.face_ratios(drawn, ours)
    assert ratios["eye_size"]["ratio"] == pytest.approx(1.0, abs=1e-6)
    assert ratios["nose_projection"]["ratio"] == pytest.approx(1.0, abs=1e-6)


def test_rasterize_fills_pixel_centres_exactly():
    uv = np.array([[2.0, 2.0], [6.0, 2.0], [6.0, 5.0], [2.0, 5.0]])
    m = raster.rasterize(uv, np.array([[0, 1, 2], [0, 2, 3]]), 10, 8)
    assert m.sum() == 12 and m[2:5, 2:6].all()
    big = raster.rasterize(np.array([[0.2, 0.2], [99.8, 0.2], [0.2, 99.8]]), np.array([[0, 1, 2]]), 100, 100)
    assert abs(int(big.sum()) - 100 * 100 / 2) < 150
    assert raster.iou(m, m) == 1.0 and raster.contour_distance(m, m) == 0.0


def test_intervals_and_groups():
    row = np.zeros(20, bool)
    row[3:8] = True
    row[12:13] = True  # too narrow
    row[14:19] = True
    assert raster.runs(row) == [(3, 8), (14, 19)]
    g = S.groups([(0, 10), (20, 30)], [(2, 12), (21, 28), (40, 50)])
    assert [(len(x["o"]), len(x["d"])) for x in g] == [(1, 1), (1, 1), (0, 1)]
    assert g[0]["hi"] == 12


def view_of(r_ours, r_drawn, name="front"):
    cam = next(c for c in cams() if c["id"] == name)
    masks = []
    for r in (r_drawn, r_ours):
        V, F = cylinder(r)
        masks.append(raster.rasterize(rig.project(cam, V), F, cam["width"], cam["height"]))
    return S.View(name, cam, masks[0], masks[1])


def test_edges_carry_the_drawn_minus_ours_offset_of_the_loop_that_forms_them():
    view = view_of(100.0, 110.0)
    V, F = cylinder(100.0)
    loops = S.Slicer(V, F).at(500.0)
    assert len(loops) == 1 and loops[0].contains(0.0, 0.0) and not loops[0].contains(200.0, 0.0)
    edges = S.row_edges(view, 500.0, loops)
    assert sorted(round(e.dx) for e in edges) == [-1, 1]
    for e in edges:
        assert e.h == pytest.approx(100.0, abs=0.5) and e.delta == pytest.approx(10.0, abs=2.5)
    assert {e.k for e in edges} == {0, 4}


def test_supports_come_from_loops_holding_only_support_parts():
    view = view_of(100.0, 108.0)
    V, F = cylinder(100.0)
    joints = {}
    for n, y, x in (("hip", 900, 90), ("knee", 500, 90), ("ankle", 100, 90), ("glenohumeral", 900, 400), ("humeroulnar", 600, 400), ("wrist", 300, 400)):
        joints[f"{n}_L"], joints[f"{n}_R"] = np.array([x, y, 0.0]), np.array([-x, y, 0.0])
    joints["c7_t1"] = np.array([0.0, 950.0, 0.0])
    axes = S.Axes(joints, {"crotch": 800.0}, lambda y: -90.0)
    rows = S.build_rows(S.Slicer(V, F), axes, [view], 300.0, 400.0)
    sup = S.make_supports(rows, axes, lambda **k: SimpleNamespace(**k))
    assert sup and {s.segment for s in sup} == {"shank_L", "shank_R"}
    assert all(abs(s.target_mm - 108.0) < 3.0 for s in sup)
    joints["glenohumeral_L"], joints["humeroulnar_L"], joints["wrist_L"] = (np.array([0.0, y, 0.0]) for y in (900.0, 500.0, 100.0))  # an arm inside the loop blocks it
    blocked = S.Axes(joints, {"crotch": 800.0}, lambda y: -90.0)
    rows = S.build_rows(S.Slicer(V, F), blocked, [view], 300.0, 400.0)
    assert S.make_supports(rows, blocked, lambda **k: SimpleNamespace(**k)) == []


def test_girth_from_support_offsets_on_an_ellipse():
    a, b, d = 150.0, 100.0, 8.0
    t = np.linspace(0, 2 * math.pi, 720, endpoint=False)
    ours = np.stack([a * np.cos(t), b * np.sin(t)], 1)
    ph = np.arange(8) * math.pi / 4
    h = lambda a_, b_: np.sqrt((a_ * np.cos(ph)) ** 2 + (b_ * np.sin(ph)) ** 2)
    ramanujan = lambda a_, b_: math.pi * (3 * (a_ + b_) - math.sqrt((3 * a_ + b_) * (a_ + 3 * b_)))
    assert D.girth_estimate(ours, {k: d for k in range(8)}) == pytest.approx(ramanujan(a, b) + 2 * math.pi * d, rel=0.01)
    grown = h(a + d, b + d) - h(a, b)  # both axes grown
    deltas = {k: float(grown[k]) for k in range(8)}
    assert D.girth_estimate(ours, deltas) == pytest.approx(ramanujan(a + d, b + d), rel=0.01)
    assert D.width_gain(D.delta_curve(deltas), 0) == pytest.approx(2 * d, rel=0.05)
    assert D.delta_curve({0: 1.0, 1: 1.0}) is None
    # A pure horizontal stance shift with unpaired oblique directions (1, 7) cancels out when antipodal pairs (0, 2, 4, 6) exist
    shifted = {k: float(12.0 * math.cos(ph[k]) + 5.0 * math.sin(ph[k])) for k in (0, 1, 2, 4, 6, 7)}
    assert D.perimeter_gain(D.delta_curve(shifted)) == pytest.approx(0.0, abs=1e-6)


def test_bounds_breast_and_bulk_rules():
    assert D.bound({"min": 0.88, "max": 1.12}, "thigh", 1.5) <= 1.0 + 2 * D.SD_FALLBACK + 1e-9
    assert D.bound({"min": 0.8, "max": 1.6}, "hyp_arms", 2.0) == 1.6
    assert D.breast_volume(400.0, 1000.0, 1000.0) == pytest.approx(400.0)
    assert D.breast_volume(400.0, 1000.0, 2000.0) == pytest.approx(400.0 * 2 ** 1.5)
    assert D.breast_volume(400.0, 50.0, 100.0) is None
    assert D.muscle_radius_change(-3.0, 20.0) == 0.0 and D.muscle_radius_change(-3.0, 6.0) == -3.0
    assert D.muscle_radius_change(-10.0, 12.0) == pytest.approx(-6.0)
    assert D.hyp_change(1.0, 40.0) == pytest.approx(0.05)


def test_protrusion_area_is_the_bulge_in_front_of_the_chest_line():
    ys = np.arange(0.0, 300.0, 10.0)
    z = np.full(len(ys), 100.0)
    z[10:20] += 30.0
    assert S.protrusion_area(ys, z, 0.0, 290.0) == pytest.approx(30.0 * 10 * 10, rel=0.05)
    # A deltoid/shoulder cap bulge at the top endpoint y_hi does not tilt the chest-wall chord forward
    z_deltoid = z.copy()
    z_deltoid[-2:] += 12.0
    assert S.protrusion_area(ys, z_deltoid, 0.0, 290.0) == pytest.approx(S.protrusion_area(ys, z, 0.0, 290.0), rel=0.02)
    assert S.protrusion_area(ys, np.full(len(ys), np.nan), 0.0, 290.0) is None


def test_shell_alignment_and_loose_mold_support_blending(tmp_path):
    pytest.importorskip("trimesh")
    import trimesh

    V_ours, F_ours = cylinder(100.0, y0=0.0, y1=1600.0, n=64, rings=33)
    # Create a shell mesh with radius 112 mm (12 mm wider), scaled by 0.001 (meters) and shifted
    V_shell_raw, F_shell = cylinder(112.0, y0=0.0, y1=1600.0, n=64, rings=33)
    V_shell_m = V_shell_raw * 0.001 + np.array([0.2, -0.5, 0.1])
    glb_path = tmp_path / "shell.glb"
    trimesh.Trimesh(vertices=V_shell_m, faces=F_shell, process=False).export(str(glb_path))

    loaded = SH.load_shell_glb(glb_path)
    assert loaded is not None
    V_loaded, F_loaded = loaded
    V_aligned, s_scale = SH.align_shell(V_loaded, V_ours)
    assert len(V_aligned) == len(V_ours)
    assert 950.0 <= s_scale <= 1050.0

    # Build a row at y=350 mm with only a front 2D view (giving k=0 and k=4 edges with delta=+20 mm)
    view = view_of(100.0, 120.0, "front")
    joints = {}
    for n, y, x in (("hip", 900, 0), ("knee", 500, 0), ("ankle", 100, 0), ("glenohumeral", 1350, 400), ("humeroulnar", 1050, 400), ("wrist", 800, 400)):
        joints[f"{n}_L"], joints[f"{n}_R"] = np.array([x, y, 0.0]), np.array([-x, y, 0.0])
    joints["c7_t1"] = np.array([0.0, 1400.0, 0.0])
    axes = S.Axes(joints, {"crotch": 750.0}, lambda y: -90.0)
    our_slicer = S.Slicer(V_ours, F_ours)
    rows = S.build_rows(our_slicer, axes, [view], 350.0, 355.0)
    row = next(iter(rows.values()))
    assert len(rows) == 1 and len(row.edges) == 2

    stats = SH.apply_shell_supports(V_aligned, F_loaded, our_slicer, axes, rows)
    assert stats["matchedLoops"] == 1
    assert stats["blendedEdges"] == 2
    assert stats["occludedEdges"] == 6  # directions k=1,2,3,5,6,7 filled by 3D shell!
    by_k = {e.k: e for e in row.edges}
    assert set(by_k.keys()) == set(range(8))
    # Blended edge at k=0 should be between +12 mm (shell) and +20 mm (2D view)
    assert 13.0 <= by_k[0].delta <= 19.5
    # Occluded edge at k=2 (front-back depth, unseen by front silhouette) comes from the 3D shell (SHELL_OCCLUDED_WEIGHT * ~12 mm)
    assert by_k[2].view == "shell" and 4.0 <= by_k[2].delta <= 12.0


@pytest.mark.skipif(not os.environ.get("ANATOMY_SLOW"), reason="grows whole bodies (minutes); set ANATOMY_SLOW=1")
def test_recovery_of_known_dials_from_a_body_rasterized_with_the_rig(tmp_path):
    pytest.importorskip("torch")
    from PIL import Image

    from anatomy.job import Job
    from anatomy.ops import plan_mold
    from anatomy.plan.keypoints import keypoints3d

    truth = {"sex": "F", "thigh": 1.05, "shank": 1.04, "breast_volume_L": 700, "breast_volume_R": 700}
    base = {"plan": "human", "seed": 0, "pose": "A", "quality": "preview"}

    def grown(name, dials):
        folder = tmp_path / name
        folder.mkdir(exist_ok=True)
        j = Job(name, "plan_mold", {"phase": "body", "dials": dials, **base}, [], folder)
        result = plan_mold.run(j)
        b = plan_mold._grow(j, plan_mold._params(j), plan_mold.Feed(j))
        return result, b, plan_mold.skin_mesh(b)

    r_truth, b_truth, (Vt, Ft) = grown("truth", truth)
    cams_ = r_truth["cameras"]
    dials = {"sex": "F"}
    for rnd in range(2):
        _, b_ours, _ = grown(f"ours{rnd}", dials)
        folder = tmp_path / f"solve{rnd}"
        folder.mkdir(exist_ok=True)
        views, inputs = [], []
        for cam in cams_[:8]:
            mask = raster.rasterize(rig.project(cam, Vt), Ft, cam["width"], cam["height"])
            for prefix in ("mask", "pic"):
                Image.fromarray((mask * 255).astype(np.uint8)).save(folder / f"{prefix}.{cam['id']}.png")
            kp = lambda b: rig.project_keypoints(cam, keypoints3d(b.body)[0].numpy(), keypoints3d(b.body)[1].numpy())
            views.append({"id": cam["id"], "mask": f"mask.{cam['id']}.png", "picture": f"pic.{cam['id']}.png", "drawn": kp(b_truth), "ours": kp(b_ours)})
            inputs += [f"mask.{cam['id']}.png", f"pic.{cam['id']}.png"]
        out = plan_mold.run(Job(f"solve{rnd}", "plan_mold", {"phase": "solve", "dials": dials, "round": rnd, "cameras": cams_, "views": views,
                                                           "pinned": [], **base}, inputs, folder))
        dials = out["dials"]
    assert abs(dials.get("thigh", 1.0) - truth["thigh"]) <= 0.04 and abs(dials.get("shank", 1.0) - truth["shank"]) <= 0.04
    assert abs(dials.get("breast_volume_L", 450) - 700) <= 50
