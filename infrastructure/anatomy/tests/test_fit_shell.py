"""The skeleton fitted inside a shell (anatomy/plan/fit_shell.py, anatomy/ops/anatomy_fit.py): COCO names, the ray exit, the barrier
nudge that keeps a bone inside with cover, a squeezed bone, the proportion solve's ranges and measures, a closed spine it splits
without drifting, the left-right mismatch, and (slow, `ANATOMY_SLOW=1`) a grown skeleton's dials given back by the solve and a body
grown at known dials whose skin and keypoints are the shell, fitted from default dials, giving back its joints within 5 mm."""
import json
import os

import numpy as np
import pytest

pytest.importorskip("igl")
pytest.importorskip("torch")
trimesh = pytest.importorskip("trimesh")

from anatomy.plan import fit_shell as FS  # noqa: E402


def sphere(r, center=(0.0, 0.0, 0.0)):
    m = trimesh.creation.icosphere(subdivisions=4, radius=r)
    return np.asarray(m.vertices) + np.asarray(center), np.asarray(m.faces)


def box(size):
    m = trimesh.creation.box(extents=(size, size, size))
    return FS.Shell(m.vertices, m.faces)


def test_coco_names_round_trip():
    assert FS.coco_name(0) == "nose" and FS.coco_name(16) == "right_ankle" and FS.coco_name(22) == "right_heel"
    assert FS.coco_name(23) == "face_0" and FS.coco_name(90) == "face_67"
    assert FS.coco_name(91) == "left_hand_0" and FS.coco_name(132) == "right_hand_20"
    assert all(FS.COCO_INDEX[FS.coco_name(k)] == k for k in range(133))


def test_ray_exit_leaves_a_sphere_at_its_radius():
    shell = FS.Shell(*sphere(100.0))
    hit = FS.ray_exit(shell, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0])
    assert hit is not None and np.linalg.norm(hit) == pytest.approx(100.0, abs=1.0)
    assert FS.ray_exit(shell, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], reach=50.0) is None


def test_nudge_moves_a_bone_inside_with_cover():
    shell = box(200.0)
    V, _ = sphere(10.0, (88.0, 0.0, 0.0))  # 2 mm from the +X wall
    row = FS.nudge(shell, V)
    assert row["before"] == pytest.approx(2.0, abs=0.3)
    assert row["cover"] >= FS.COVER_MM - 0.05 and not row["squeezed"]
    assert row["t"][0] < -1.5 and abs(row["t"][1]) < 0.5 and abs(row["t"][2]) < 0.5
    assert row["lateral"] > 0.9
    inside = FS.nudge(shell, sphere(10.0)[0])
    assert np.allclose(inside["t"], 0.0) and inside["cover"] > 80.0


def test_a_bone_squeezed_from_both_sides_is_not_nudged():
    shell = FS.Shell(*sphere(100.0))
    row = FS.nudge(shell, sphere(98.0)[0])
    assert row["squeezed"] and np.linalg.norm(row["t"]) < 1.0 and row["cover"] < FS.COVER_MM


def _limbs(scale):
    ours = {5: [170.0, 1400, 0], 6: [-170.0, 1400, 0], 7: [200.0, 1100, 0], 8: [-200.0, 1100, 0], 9: [220.0, 850, 0],
            10: [-220.0, 850, 0], 11: [90.0, 900, 0], 12: [-90.0, 900, 0], 13: [95.0, 480, 0], 14: [-95.0, 480, 0],
            15: [95.0, 80, 0], 16: [-95.0, 80, 0]}
    ours = {k: np.asarray(v) for k, v in ours.items()}
    return {k: v * scale for k, v in ours.items()}, ours


def test_bounds_are_the_dials_ranges_and_with_population_the_priors():
    spec = {"min": 0.88, "max": 1.12}
    assert FS.bounds(spec, "thigh", None, "free") == (0.88, 1.12)
    assert FS.bounds(spec, "thigh", None, "population") == pytest.approx((0.9, 1.1))  # the fallback sd of 5 %: ±2 sd
    assert FS.bounds({"min": 1400, "max": 2100}, "stature", None, "population") == (1400.0, 2100.0)


def test_measures_pair_each_length_on_both_sides():
    td, to = _limbs(1.05)
    got = FS.measures(td, to)
    assert got["thigh left_hip-left_knee"][0] == "thigh" and got["hips left_hip-right_hip"][0] == "hips"
    assert got["torso"][0] == "torso" and "neck" not in got and "head_size" not in got  # no ears, no face
    assert all(s / o == pytest.approx(1.05) for _, s, o in got.values())


def _toy(d):
    """A skeleton closed like the plan's (its top is the stature; the spine takes what the legs and head leave) whose torso and
    neck dials only split the spine: (keypoints by index, top, no skin keypoints)."""
    stature = float(d.get("stature", 1700.0))
    thigh, upper_arm, forearm = (float(d.get(k, 1.0)) for k in ("thigh", "upper_arm", "forearm"))
    t, n = float(d.get("torso", 1.0)), float(d.get("neck", 1.0))
    hip = 480.0 + 420.0 * thigh
    spine = stature - 220.0 - hip
    trunk = spine * 0.8 * t / (0.8 * t + 0.2 * n)
    pts = {}
    for s, (sh, el, wr, hp, kn, an, ear) in ((1.0, (5, 7, 9, 11, 13, 15, 3)), (-1.0, (6, 8, 10, 12, 14, 16, 4))):
        pts[an] = np.array([95.0 * s, 80.0, 0.0])
        pts[kn] = np.array([95.0 * s, 480.0, 0.0])
        pts[hp] = np.array([90.0 * s, hip, 0.0])
        pts[sh] = np.array([170.0 * s, hip + trunk, 0.0])
        pts[el] = pts[sh] + np.array([40.0 * s, -300.0 * upper_arm, 0.0])
        pts[wr] = pts[el] + np.array([30.0 * s, -250.0 * forearm, 0.0])
        pts[ear] = np.array([70.0 * s, hip + spine + 60.0, 0.0])
    return pts, stature, set()


def test_the_solve_splits_a_closed_spine_without_drifting_and_finds_the_rest():
    truth = {"thigh": 1.05, "upper_arm": 0.97, "forearm": 1.03, "torso": 1.0, "neck": 1.1, "stature": 1700.0}
    shell_pts, top, _ = _toy(truth)
    m = trimesh.creation.box(extents=(1200.0, top + 50.0, 600.0))
    shell = FS.Shell(np.asarray(m.vertices) + [0.0, (top - 50.0) / 2.0, 0.0], m.faces)  # its top at the truth's
    specs = {d: {"min": 0.88, "max": 1.12} for d in ("thigh", "upper_arm", "forearm")}
    specs.update(torso={"min": 0.9, "max": 1.1}, neck={"min": 0.85, "max": 1.15}, stature={"min": 1400, "max": 2100})
    seen = []
    out = FS.solve_proportions(shell, shell_pts, _toy, {}, {"stature": 1650.0}, specs, None, "free",
                               lambda n, mm: seen.append(n))
    got = out["dials"]
    assert out["status"] != "out of evaluations" and seen == list(range(1, out["evaluations"] + 1))
    for dial in ("thigh", "upper_arm", "forearm"):
        assert got[dial] == pytest.approx(truth[dial], abs=0.002)
    assert got["stature"] == pytest.approx(1700.0, abs=0.5)
    # the measures see only the split; the common scale stays where it started (nearest to 1, 1), inside both ranges
    assert got["neck"] / got["torso"] == pytest.approx(1.1, abs=0.003)
    assert got["torso"] == pytest.approx(2.1 / 2.21, abs=0.01) and 0.9 < got["torso"] < 1.1 and 0.85 < got["neck"] < 1.15
    assert {c["dial"] for c in out["changes"]} == {"thigh", "upper_arm", "forearm", "torso", "neck"}


def test_joints_on_the_shell_surface_go_to_its_closest_point_and_skin_points_stay():
    shell = FS.Shell(*sphere(100.0))
    surface = {1, 2}  # on the sphere; 3 is a joint centre inside it
    shell_pts = {1: np.array([100.0, 0, 0]), 2: np.array([0.0, 100, 0]), 3: np.zeros(3)}
    ours = {1: np.array([90.0, 0, 0]), 2: np.array([0.0, 108, 0]), 3: np.array([1.0, 0, 0])}
    _, to = FS.compare(shell, shell_pts, ours, np.zeros(3), surface, skin={2})
    assert np.linalg.norm(to[1]) == pytest.approx(100.0, abs=0.6) and to[1][0] > 99.0  # a joint: its closest shell point
    assert to[2] == pytest.approx([0.0, 108, 0])  # a skin point keeps its offset, so a length along its step stays ours
    assert to[3] == pytest.approx([1.0, 0, 0])  # the shell's point is inside: nothing moves


def test_symmetry_reports_the_worst_pair():
    joints = {"knee_L": [100.0, 500, 0], "knee_R": [-103.0, 500, 0], "hip_L": [90.0, 900, 0], "hip_R": [-90.0, 900, 0]}
    worst, on = FS.symmetry(joints, {}, 0.0)
    assert worst == pytest.approx(3.0) and on == "knee"
    worst, on = FS.symmetry(joints, {"rib1_L": [-2.0, 0, 0]}, 0.0)
    assert worst == pytest.approx(3.0)
    worst, on = FS.symmetry(joints, {"rib1_L": [0.0, 4.0, 0]}, 0.0)
    assert worst == pytest.approx(4.0) and on == "rib1"


@pytest.mark.skipif(not os.environ.get("ANATOMY_SLOW"), reason="grows about a hundred skeletons (minutes); set ANATOMY_SLOW=1")
def test_the_solve_gives_back_a_grown_skeletons_dials(tmp_path):
    from anatomy.job import Job
    from anatomy.live import Feed
    from anatomy.plan.mold import dials as D
    from anatomy.plan.resolve import dial_specs

    truth = {"sex": "F", "stature": 1700.0, "thigh": 1.04, "shank": 0.97, "upper_arm": 1.03, "forearm": 0.98, "shoulders": 1.03,
             "neck": 1.06, "hands": 0.97}
    p = {"plan": "human", "quality": "preview", "seed": 0}
    job = Job("solve", "anatomy_fit", dict(p), [], tmp_path)
    b = FS._grow(job, p, {"sex": "F"}, Feed(job))
    grow = FS._grower(b, 0)
    shell_pts, top, _ = grow(truth)
    m = trimesh.creation.box(extents=(2000.0, top + 50.0, 1000.0))
    shell = FS.Shell(np.asarray(m.vertices) + [0.0, (top - 50.0) / 2.0, 0.0], m.faces)  # every point inside, its top at the truth's
    current = {d: FS._num(b.res.dials.get(d), 1.0) for d in D.MULTIPLIERS}
    current["stature"] = FS._num(b.res.dials.get("stature"), b.res.f("stature"))
    out = FS.solve_proportions(shell, shell_pts, grow, {"sex": "F"}, current, dial_specs(b.plan), None, "free")
    assert out["status"] != "out of evaluations"
    want = {d: float(truth.get(d, 1.0)) for d in D.MULTIPLIERS}
    errors = {d: abs(v - want[d]) for d, v in out["dials"].items() if d in want}
    # torso and neck only split the spine (the stature's closure): their ratio is what the measures see
    split = abs(out["dials"]["neck"] / out["dials"]["torso"] - want["neck"] / want["torso"])
    errors.pop("torso"), errors.pop("neck")
    worst = max(errors, key=errors.get)
    assert errors[worst] <= 0.003 and split <= 0.004, (out["dials"], worst)
    assert out["dials"]["stature"] == pytest.approx(1700.0, abs=1.0)
    got, _, _ = grow({"sex": "F", **out["dials"]})
    off = max(float(np.linalg.norm(got[k] - shell_pts[k])) for k in shell_pts)
    assert off <= 2.0, f"a keypoint is {off:.1f} mm off (dials {out['dials']})"


@pytest.mark.skipif(not os.environ.get("ANATOMY_SLOW"), reason="grows whole bodies (minutes); set ANATOMY_SLOW=1")
def test_a_grown_body_as_its_own_shell_gives_back_its_joints(tmp_path):
    from anatomy.job import Job
    from anatomy.live import Feed
    from anatomy.ops import anatomy_fit, plan_mold
    from anatomy.plan import export
    from anatomy.plan.keypoints import keypoints3d

    truth = {"sex": "F", "stature": 1700.0, "thigh": 1.04, "shank": 0.97, "upper_arm": 1.03, "forearm": 0.98, "shoulders": 1.03}
    folder = tmp_path / "truth"
    folder.mkdir()
    j = Job("truth", "plan_mold", {"phase": "body", "plan": "human", "dials": truth, "seed": 0, "pose": "A", "quality": "preview"}, [], folder)
    b = plan_mold._grow(j, plan_mold._params(j), Feed(j))
    V, F_ = plan_mold.skin_mesh(b)
    P, mask = keypoints3d(b.body)
    P, mask = P.detach().double().numpy(), mask.numpy()
    fit = tmp_path / "fit"
    fit.mkdir()
    export.write_glb(fit / "shell.glb", [{"name": "shell", "vertices_mm": V, "faces": F_, "layer": "skin"}])
    points = {FS.coco_name(k): [float(x) / 1000.0 for x in P[k]] for k in range(len(P)) if mask[k]}
    (fit / "landmarks.json").write_text(json.dumps({"schema": FS.SCHEMA, "points": points}))
    params = {"plan": "human", "dials": {"sex": "F"}, "seed": 0, "quality": "preview", "part": "skeleton", "shell": "shell.glb",
              "landmarks": "landmarks.json", "proportions": "free"}
    out = anatomy_fit.run(Job("fit", "anatomy_fit", params, ["shell.glb", "landmarks.json"], fit))
    assert out["part"] == "skeleton" and out["bones"] > 0
    skeleton = json.loads((fit / "skeleton.json").read_text())
    errors = {jid: float(np.linalg.norm(np.asarray(j_["center"]) - b.skel.joints[jid][:3, 3].detach().double().numpy()))
              for jid, j_ in skeleton["joints"].items() if j_["center"] is not None and jid in b.skel.joints}
    worst = max(errors, key=errors.get)
    assert errors[worst] <= 5.0, f"{worst} is {errors[worst]:.1f} mm off (dials {out['dials']})"
    landmarks = json.loads((fit / "landmarks.json").read_text())["points"]
    assert "left_shoulder" in landmarks and "joint:knee_L" in landmarks and "eye_inner_L" in landmarks
