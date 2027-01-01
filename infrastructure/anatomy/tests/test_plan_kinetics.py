"""Kinetics (anatomy/plan/kinetics.py): a standing body's ground reaction is its weight with the pressure point under the feet, the
Newton-Euler chain gives a pendulum's analytic torque, static optimisation meets a torque inside [0, 1], the activation dynamics
rise with the 12 ms constant, the fatigue compartments conserve and fill, the passive torque stays out of the middle of the range.
Synthetic bodies and strands; no plan files."""

import numpy as np

from anatomy.plan import gait, kinetics

BODY = gait.Body.standard(1750.0)
WIDE = {k: (-170.0, 170.0) for k in gait.joint_keys()}


def test_a_standing_body_loads_the_floor_with_its_weight_under_its_feet():
    clip = gait.simulate(BODY, "idle", 0.3, 0.0, 2.0, 60.0, WIDE)["clip"]
    got = kinetics.analyse(clip, BODY, "male")
    weight = BODY.mass_kg * kinetics.G
    fy = got["grf"]["force"][3:-3, 1]
    assert np.abs(fy / weight - 1.0).max() < 0.015  # the idle sway's vertical bob
    for i in range(3, len(clip["frames"]) - 3):
        poly = np.array(clip["frames"][i]["support"]["polygon"])
        assert gait.margin(poly, got["grf"]["cop"][i][None, :] * 1000.0)[0] > 0.0
    assert all(f["contacts"] == {"L": True, "R": True} for f in got["doc"]["frames"])
    assert np.allclose(got["grf"]["weights"][3:-3], 0.5)
    both = kinetics.analyse(clip, BODY, "female")["grf"]["force"][3:-3, 1]
    assert np.abs(both / weight - 1.0).max() < 0.015


def test_a_walk_loads_each_foot_in_turn_and_unloads_in_flight_of_a_run():
    got = kinetics.analyse(gait.simulate(BODY, "walk", 1.0, 0.78, 4.0, 60.0, WIDE)["clip"], BODY, "male")
    s = kinetics.summary(got, BODY)
    assert 0.9 < s["grfBodyWeight"]["peak"] < 3.0 and set(s["peakTorqueNm"]) >= {"hip_L", "knee_R", "ankle_L", "lumbar"}
    w = got["grf"]["weights"]
    assert np.allclose(w.sum(axis=1), 1.0) and (w[:, 0] > 0.99).any() and (w[:, 1] > 0.99).any()
    run = gait.simulate(BODY, "run", 1.4, 1.4, 3.0, 60.0, WIDE)
    flight = run["sim"]["flight"]
    r = kinetics.analyse(run["clip"], BODY, "male")
    inside = np.zeros_like(flight)
    for a, b in gait._runs(flight):
        inside[a + 1:b - 1] = True  # the frames whose central differences straddle take-off or landing are left out
    assert inside.any() and (r["grf"]["force"][inside, 1] < 0.15 * BODY.mass_kg * kinetics.G).all()  # free fall (the smoothing leaks a little)


def test_the_chain_gives_a_pendulums_torque():
    fps, m, length, c = 400.0, 2.0, 1.0, 0.5
    t = np.arange(800) / fps
    th = 0.6 * np.sin(2 * np.pi * 1.5 * t)
    ddth = -0.6 * (2 * np.pi * 1.5) ** 2 * np.sin(2 * np.pi * 1.5 * t)
    rod = np.stack([np.sin(th), -np.cos(th), np.zeros_like(th)], axis=1)
    seg = kinetics.Segment("rod", "pivot", m, np.zeros_like(rod), length * rod, c * length * rod, 0.3)
    _, M = kinetics.newton_euler(seg, fps)
    inertia_pivot = m * (0.3 * length) ** 2 + m * (c * length) ** 2
    want = inertia_pivot * ddth + m * kinetics.G * c * length * np.sin(th)
    assert np.abs(M[5:-5, 2] - want[5:-5]).max() < 0.01 * np.abs(want).max()
    assert np.abs(M[5:-5, :2]).max() < 1e-6


def test_static_optimisation_meets_the_torque_with_activations_in_range():
    A = np.array([[40.0, -30.0, 20.0], [5.0, 10.0, -8.0]])
    b = A @ np.array([0.5, 0.2, 0.7])
    a, res = kinetics.static_optimisation(A, b)
    assert a.min() >= 0.0 and a.max() <= 1.0 and np.abs(res).max() < 1e-3
    assert a @ a <= np.array([0.5, 0.2, 0.7]) @ np.array([0.5, 0.2, 0.7]) + 1e-3  # the least Σa² of the ways to do it
    a, res = kinetics.static_optimisation(A, np.array([1000.0, 0.0]))  # beyond what the muscles hold: saturated, not wrong
    assert a.max() <= 1.0 + 1e-9 and res[0] < -100.0


def test_a_strand_in_front_of_the_knee_extends_it():
    P = np.stack([np.zeros(7), np.linspace(800.0, 200.0, 7), np.full(7, 30.0)], axis=1)
    doc = {"muscles": [{"id": "quad", "strands": [{"head": "h", "points": P.tolist(), "radiusMm": [10.0] * 7, "restLengthMm": 600.0}]}]}
    sk = {"joints": {"knee_L": {"center": [0.0, 500.0, 0.0]}}}
    model = kinetics.muscle_model(doc, sk, ["knee_L"])
    assert model["ids"] == ["quad.h#0"] and abs(model["arm"][0, 0] + 30.0) < 1e-6
    assert abs(model["fmax"][0] - np.pi * 35.0) < 1e-6
    far = kinetics.muscle_model(doc, {"joints": {"knee_L": {"center": [0.0, 500.0, 200.0]}}}, ["knee_L"])
    assert far["ids"] == []


def test_thelen_curves():
    assert abs(float(kinetics.force_length(1.0)) - 1.0) < 1e-12 and kinetics.force_length(1.5) < 0.6
    assert abs(float(kinetics.force_velocity(0.0)) - 1.0) < 0.02
    assert kinetics.force_velocity(-0.5) < kinetics.force_velocity(0.0) < kinetics.force_velocity(0.5)


def test_activation_rises_in_12_ms_and_falls_slower():
    up = kinetics.activation_dynamics(np.ones((40, 1)), 1000.0)
    assert abs(up[11, 0] - (1.0 - np.exp(-1.0))) < 0.01
    down = kinetics.activation_dynamics(np.zeros((40, 1)), 1000.0, a0=1.0)
    assert abs(down[11, 0] - np.exp(-12.0 / 50.0)) < 0.01 and down[11, 0] > 1.0 - up[11, 0] + 0.1


def test_fatigue_compartments_conserve_and_fill_with_load():
    hard = kinetics.fatigue_state(np.full(1800, 0.8), 30.0)
    easy = kinetics.fatigue_state(np.full(1800, 0.05), 30.0)
    assert np.allclose(hard.sum(axis=1), 1.0, atol=1e-9) and np.allclose(easy.sum(axis=1), 1.0, atol=1e-9)
    assert hard[-1, 1] > 0.2 and easy[-1, 1] < 0.5 * hard[-1, 1]
    rest = kinetics.fatigue_state(np.concatenate([np.full(900, 0.8), np.zeros(900)]), 30.0)
    assert rest[-1, 1] < rest[899, 1]  # the fatigued pool recovers at rest
    tau, w = np.array([10.0, 10.0, -10.0]), np.array([1.0, -1.0, 1.0])
    assert kinetics.work(tau, w, 1.0)[-1] == 10.0


def test_passive_torque_acts_only_near_the_limits():
    th = np.array([-50.0, 0.0, 50.0, 110.0, 120.0])
    tq = kinetics.passive_torque(th, -60.0, 120.0)
    assert tq[1] == 0.0 and tq[2] == 0.0 and tq[0] > 0.0 and tq[3] < 0.0 and tq[4] < tq[3]


def test_the_fatigue_profile_carries_to_any_clip():
    assert kinetics.fatigue_profile({}) == gait.Fatigue()
    full = {j: 1.0 for j in ("lumbar", "hip_L", "hip_R", "knee_L", "knee_R", "ankle_L", "ankle_R")}
    assert kinetics.fatigue_profile(full) == gait.FATIGUE_FULL
    tired = gait.simulate(BODY, "walk", 1.0, 0.78, 4.0, 30.0, WIDE, fatigue=kinetics.fatigue_profile(full))["clip"]
    assert tired["strideTimeS"] > 1.0
