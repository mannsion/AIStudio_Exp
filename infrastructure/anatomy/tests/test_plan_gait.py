"""Procedural gait (anatomy/plan/gait.py): oscillator phases, angles inside the ranges, clamped joints listed, the support polygon,
the zero-moment point and the pelvis offset that keeps it inside the polygon, the Euler conversion and determinism. No plan files."""

import numpy as np

from anatomy.plan import gait

BODY = gait.Body.standard(1750.0)
WIDE = {k: (-170.0, 170.0) for k in gait.joint_keys()}


def sim(motion="walk", freq=1.0, amp=0.78, seconds=4.0, fps=30.0, rng=WIDE):
    return gait.simulate(BODY, motion, freq, amp, seconds, fps, rng)


def test_walk_legs_in_antiphase_and_arms_opposite():
    a = gait.clamp(gait.oscillators("walk", 1.0, 0.78, 4.0, 30.0, BODY.leg)["angles"], WIDE)[0]
    hl, hr = a["hip_L.flexion"], a["hip_R.flexion"]
    assert np.corrcoef(hl, hr)[0, 1] < -0.9
    assert np.corrcoef(a["glenohumeral_L.flexion"], hr)[0, 1] > 0.9
    assert np.corrcoef(a["glenohumeral_L.flexion"], hl)[0, 1] < -0.9
    assert np.corrcoef(a["glenohumeral_R.flexion"], hl)[0, 1] > 0.9


def test_walk_knee_peaks_in_swing():
    o = gait.oscillators("walk", 1.0, 0.78, 1.0, 100.0, BODY.leg)
    knee = o["angles"]["knee_L.flexion"]
    p = o["phase"]
    assert 0.6 < p[int(np.argmax(knee))] < 0.85
    assert knee.max() > 45.0


def test_run_has_flight_and_more_knee_than_walk():
    o = gait.oscillators("run", 1.4, 1.4, 4.0, 30.0, BODY.leg)
    assert o["flight"].any()
    w = gait.oscillators("walk", 1.0, 0.78, 4.0, 30.0, BODY.leg)
    assert o["angles"]["knee_L.flexion"].max() > w["angles"]["knee_L.flexion"].max()
    assert not w["flight"].any()


def test_angles_stay_inside_ranges_and_clamped_joints_are_listed():
    rng = dict(WIDE)
    rng["knee_L.flexion"] = (0.0, 30.0)
    got = sim(rng=rng)
    assert got["limited"] == ["knee_L.flexion"]
    for key, a in got["angles"].items():
        lo, hi = rng[key]
        assert a.min() >= lo - 1e-9 and a.max() <= hi + 1e-9
    assert got["angles"]["knee_L.flexion"].max() == 30.0
    assert sim()["limited"] == []


def test_a_dof_without_a_range_is_not_moved():
    rng = {k: v for k, v in WIDE.items() if k != "ankle_L.dorsiflexion"}
    assert "ankle_L.dorsiflexion" not in sim(rng=rng)["angles"]


def test_standing_body_is_balanced_with_positive_margin():
    got = sim("idle", 0.3, 0.0)
    assert np.all(got["balance"]["margin"] > 30.0)
    assert got["clip"]["balanced"]
    assert np.allclose(got["balance"]["offset"], 0.0, atol=1.0)


def test_standing_com_inside_two_foot_polygon():
    a = {}
    o = gait.oscillators("idle", 0.3, 0.0, 1.0, 10.0, BODY.leg)
    kin = gait.kinematics(BODY, a, o["yaw"], o["trunkYaw"])
    origin = np.tile(BODY.origin, (len(o["yaw"]), 1))
    poly = gait.hull(np.concatenate([kin["feet"]["L"]["corners"][0], kin["feet"]["R"]["corners"][0]]))
    assert gait.margin(poly, (origin[0] + kin["com"][0])[[0, 2]][None, :])[0] > 30.0
    assert abs(kin["massShare"] - 1.0) < 1e-6


def test_walk_at_normal_cadence_is_balanced_at_every_frame():
    got = sim("walk", 1.0, 0.78)
    m = got["balance"]["margin"]
    assert not np.isnan(m).any()
    assert m.min() >= 0.0
    assert got["clip"]["balanced"]


def test_walk_balances_with_a_natural_sway():
    # dynamic balance: the centre of mass leaves the stance foot, the zero-moment point does not, and the pelvis moves a few cm
    got = sim("walk", 1.0, 0.78)
    off = np.abs(got["balance"]["offset"])
    assert off[:, 0].max() < 40.0 and off[:, 1].max() < gait.SWAY_Z * BODY.stature
    st = got["sim"]["stance"]
    single = st["L"] ^ st["R"]
    com = got["balance"]["com"][:, [0, 2]]
    outside = [gait.margin(got["balance"]["polygons"][i], com[i][None, :])[0] < 0 for i in np.flatnonzero(single)]
    assert np.mean(outside) > 0.5
    assert (got["balance"]["margin"][single] > 5.0).all()


def test_zmp_of_a_swaying_mass():
    # a mass swaying x = A sin(ωt) at a constant height y: p = x (1 + ω² y / g)
    fps, y, A, w = 240.0, 900.0, 20.0, 2 * np.pi
    t = np.arange(480) / fps
    com = np.stack([A * np.sin(w * t), np.full_like(t, y), np.zeros_like(t)], axis=1)
    p = gait.zmp(com, fps)
    want = A * np.sin(w * t) * (1 + w * w * y / gait.G)
    assert np.abs(p[1:-1, 0] - want[1:-1]).max() < 0.05 and np.abs(p[:, 1]).max() == 0.0


def test_planted_foot_is_held_and_root_travels_forward_smoothly():
    got = sim("walk", 1.0, 0.78)
    root, kin, st = got["root"], got["kin"], got["sim"]["stance"]
    held = got["balance"]["feet"]
    for s in "LR":
        for a, b in gait._runs(st[s]):
            assert np.ptp(held[s]["ankle"][a:b, 0]) == 0.0 and np.ptp(held[s]["ankle"][a:b, 2]) == 0.0
            fk = root[a:b] + kin["feet"][s]["ankle"][a:b]
            assert np.abs(fk[:, [0, 2]] - held[s]["ankle"][a:b][:, [0, 2]]).max() < 60.0  # what the IK takes up
    pinned = [f["support"]["pins"] for f in got["clip"]["frames"]]
    assert all(set(p) == set(f["support"]["feet"]) for p, f in zip(pinned, got["clip"]["frames"]))
    assert root[-1, 2] - root[0, 2] > 2000.0
    assert root[:, 1].min() > 0.0
    # a body's accelerations: under half a g up or down, under 3 m/s² forward
    com = root + kin["com"]
    acc = gait._second_difference(len(com), 30.0) @ com
    assert np.abs(acc[:, 1]).max() < 0.5 * gait.G and np.abs(acc[:, 2]).max() < 3000.0


def test_run_and_turn_are_balanced_too():
    for motion, f, a in (("run", 1.4, 1.4), ("turn", 0.75, 0.78)):
        got = sim(motion, f, a)
        m = got["balance"]["margin"]
        assert np.nanmin(m) > 0.0, motion
        assert np.abs(got["balance"]["offset"]).max() <= gait.SWAY_Z * BODY.stature + 1e-6, motion


def test_flight_frames_have_no_support():
    got = sim("run", 1.4, 1.4)
    flight = got["sim"]["flight"]
    assert flight.any()
    assert np.isnan(got["balance"]["margin"][flight]).all()
    assert all(f["margin"] is None and f["zmp"] is None and f["support"]["feet"] == [] for f, fl in zip(got["clip"]["frames"], flight) if fl)


def test_clip_schema():
    doc = sim("walk", 1.0, 0.78, 1.0, 10.0)["clip"]
    assert doc["schema"] == "aistudio.body-clip/1" and doc["fps"] == 10.0 and doc["frameCount"] == len(doc["frames"]) == 10
    f = doc["frames"][0]
    assert len(f["root"]["translation"]) == 3 and len(f["root"]["rotation"]) == 3 and len(f["com"]) == 3
    assert len(f["joints"]["hip_L"]) == 3 and set(f["support"]) == {"feet", "polygon", "pins"}


def test_euler_roundtrip_and_mirror():
    rot = gait.local_rotation([("flexion", "X", 1.0), ("rotation", "Y", 1.0)], {"knee_L.flexion": np.array([30.0]), "knee_L.rotation": np.array([10.0])},
                              "knee_L", 1)
    assert np.allclose(rot[0], [30.0, 10.0, 0.0], atol=1e-6)
    right = gait.local_rotation([("flexion", "X", 1.0), ("rotation", "Y", 1.0)], {"knee_R.flexion": np.array([30.0]), "knee_R.rotation": np.array([10.0])},
                                "knee_R", 1)
    assert np.allclose(right[0], [30.0, -10.0, 0.0], atol=1e-6)


def test_deterministic():
    a, b = sim("walk"), sim("walk")
    assert a["clip"] == b["clip"]


def test_blend_walk_to_run_has_no_joint_jump():
    clips = [{"motion": "walk", "frequency": 1.0, "amplitude": 0.78}, {"motion": "run", "frequency": 1.4, "amplitude": 1.4}]
    fps = 600.0
    got = gait.blend_oscillators(clips, gait.crossfade(1200), fps, BODY.leg)
    for key, a in got["angles"].items():
        assert np.abs(np.diff(a)).max() < 2.0, key
    assert np.abs(np.diff(got["yaw"])).max() < 2.0
    # a ramp that ends in the second clip reads that clip's phase-registered pose (heel strike at p = 0 in both)
    assert got["phase"][0] == 0.0 and got["travel"]


def test_blend_with_all_weight_on_one_clip_is_that_clip():
    clips = [{"motion": "walk", "frequency": 1.0, "amplitude": 0.78}, {"motion": "run", "frequency": 1.4, "amplitude": 1.4}]
    w = np.tile([1.0, 0.0], (120, 1))
    got = gait.blend_oscillators(clips, w, 60.0, BODY.leg)
    ref = gait.oscillators("walk", 1.0, 0.78, 2.0, 60.0, BODY.leg)
    for key in ("hip_L.flexion", "knee_R.flexion", "hip_L.abduction", "glenohumeral_L.flexion"):
        assert np.allclose(got["angles"][key], ref["angles"][key], atol=1e-6), key
    assert np.array_equal(got["stance"]["L"], ref["stance"]["L"])


def test_blend_clip_is_a_balanced_clip_named_from_to():
    clips = [{"motion": "idle", "frequency": 0.25, "amplitude": 2.0}, {"motion": "turn", "frequency": 0.5, "amplitude": 0.78}]
    got = gait.simulate_blend(BODY, clips, 3.0, 30.0, WIDE)
    assert got["clip"]["motion"] == "idle_to_turn" and got["clip"]["blend"] == {"from": "idle", "to": "turn"}
    assert got["clip"]["frameCount"] == 90 and got["clip"]["balanced"]


def test_fatigue_lengthens_the_stride_and_lowers_the_toe():
    rested = gait.simulate(BODY, "walk", 1.0, 0.78, 6.0, 60.0, WIDE)["clip"]
    tired = gait.simulate(BODY, "walk", 1.0, 0.78, 6.0, 60.0, WIDE, fatigue=gait.fatigue_gains(1.0))["clip"]
    assert tired["strideTimeS"] > rested["strideTimeS"] * 1.05
    assert tired["toeClearanceMm"] < rested["toeClearanceMm"] - 5.0
    assert tired["fatigue"]["lumbarFlexionDeg"] > 0.0 and "fatigue" not in rested
    assert gait.fatigue_gains(0.0) == gait.Fatigue() and gait.fatigue_gains(1.0) == gait.FATIGUE_FULL


def test_fatigue_adds_lumbar_flexion_and_takes_hip_adduction_away():
    a = gait.simulate(BODY, "walk", 1.0, 0.78, 4.0, 30.0, WIDE)["angles"]
    b = gait.simulate(BODY, "walk", 1.0, 0.78, 4.0, 30.0, WIDE, fatigue=gait.fatigue_gains(1.0))["angles"]
    assert b["l4_l5.flexion"].mean() > a.get("l4_l5.flexion", np.zeros(1)).mean() + 0.1
    assert b["hip_L.abduction"].min() > a["hip_L.abduction"].min()


def test_a_push_inside_the_base_of_support_needs_no_step():
    got = gait.simulate(BODY, "idle", 0.3, 0.0, 3.0, 30.0, WIDE, push={"frame": 30, "impulse": 5.0})["clip"]["push"]
    assert not got["stepRequired"] and got["recovered"] and got["marginMm"] > 0.0


def test_an_idle_body_pushed_hard_needs_a_step_it_cannot_take():
    got = gait.simulate(BODY, "idle", 0.3, 0.0, 3.0, 30.0, WIDE, push={"frame": 30, "impulse": 200.0})["clip"]["push"]
    assert got["stepRequired"] and not got["recovered"] and got["marginMm"] < 0.0 and "idle" in got["reason"]


def test_a_walker_pushed_hard_slows_and_steps_further():
    got = gait.simulate(BODY, "walk", 1.0, 0.78, 6.0, 60.0, WIDE, push={"frame": 150, "impulse": 400.0, "direction": 0.0})["clip"]["push"]
    assert got["stepRequired"] and got["stepScale"] >= gait.MIN_STEP_SCALE and got["slow"] < 1.0
    assert got["reachClamped"] and got["landingFrame"] > 150 and got["recoveryS"] > 0.0
    base = gait.simulate(BODY, "walk", 1.0, 0.78, 6.0, 60.0, WIDE)
    pushed = gait.simulate(BODY, "walk", 1.0, 0.78, 6.0, 60.0, WIDE, push={"frame": 150, "impulse": 400.0})
    assert np.abs(pushed["root"][:120] - base["root"][:120]).max() < 1e-3  # nothing before the push changes
    assert np.abs(pushed["root"][-1, 2] - base["root"][-1, 2]) > 1.0
