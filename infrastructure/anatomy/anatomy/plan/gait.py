"""Procedural motion of a body plan: coupled oscillators per joint DOF inside the derived ranges, the pelvis placed so the body is
dynamically balanced over its planted feet (docs/design.md §8).

Frames: millimetres in the character frame of anatomy/plan/frames.py (+Y up, +Z front, +X the subject's left), angles in degrees
as the plan's DOFs read them (hip flexion positive forward, knee flexion positive backward, ankle dorsiflexion positive toes up,
spine rotation positive toward the left). A joint key is "<joint instance id>.<dof>" ("hip_L.flexion").

- `ranges` and `clamp`: the [lo, hi] per joint DOF (the flexibility card's rows) and every angle forced into them; the DOFs that
  had to be clamped are listed. A DOF without a range is not moved.
- `oscillators`: per frame and DOF θ(t) = A·sin(ωt + φ) + θ₀ for the gaits (walk, run, in-place turn) as short harmonic series of
  the gait cycle phase, the left leg at phase p and the right at p + ½, the arms opposite to the legs, and for the idle sway and
  breathing; the turn steps on the spot, each leg lifted through its swing and still through its stance. The cycle shapes are two-harmonic fits to the textbook joint-angle curves (Winter, Biomechanics and Motor Control of
  Human Movement, 4th ed., ch. 7; Perry and Burnfield, Gait Analysis, 2nd ed.): stance from heel strike at p = 0, 60 % of the cycle
  in walking and 35 % in running (both feet in the air between, the flight phase), the knee flexing a first time in loading and a
  second, larger time in swing. The fitted numbers and every gain below are tuned: UNVERIFIED.
- `kinematics`: the points of the posed body (hips, knees, ankles, foot corners, the centre of each segment) from the angles, in
  the heading frame, relative to the mid-hip point; segment masses and centres from Winter's table (Table 4.1).
- `root_path`: the mid-hip point over time: it travels at the speed the carrying foot (the planted one; in double support the one
  that stays) moves back under it, the planted feet's lowest sole point sits on the floor, a flight phase is a ballistic arc
  between take-off and landing, and the whole path is smoothed (ROOT_SMOOTH_S) so its accelerations are a body's, not the
  kinks of a sole or a foot changing over. `pins`: each planted foot held where it landed (its ankle's mean x, z over the
  stance; the ankle rises as the heel lifts), so the support is fixed ground and the rig's IK holds the feet there.
- `zmp`, `reference` and `balance`: the zero-moment point of the centre of mass (the cart-table model: where the floor's reaction
  must act for the body's acceleration, so it must lie inside the support polygon, the convex hull of the planted feet; a walk's
  centre of mass leaves that polygon in every single support and is still balanced), where it should be (rolling from heel to toe
  over a single support, carried from foot to foot over a double support) and the pelvis's horizontal offset that puts it there,
  a least-squares solve; the margin per frame (mm, positive inside).
- `clip`: the frames as `aistudio.body-clip/1`.
- `blend_oscillators` and `simulate_blend`: phase-space blending of clips under weights over time (`crossfade`: smoothstep): one
  phase advancing at Σwᵢfᵢ, contact events registered (every cycle starts at heel strike), each joint's rotation slerped at equal
  phase, the foot locks the dominant clip's, the root's velocity following from the blended feet. The numbers are tuned: UNVERIFIED.
- `Fatigue` and `fatigue_gains`: the gains of a tired body (more lumbar flexion, less stance hip adduction and swing knee flexion, a
  longer stride time, a lower toe clearance) that `oscillators` and `simulate` take; `anatomy/plan/kinetics.py` derives them from
  the joints' fatigue state. `toe_clearance` measures the lowest sole point at mid-swing.
- `push_response`: the capture point ξ = x + ẋ/ω₀ (ω₀ = √(g/z₀)) after an impulse; outside the support polygon the swing foot is sent
  to ξ within reach, the phase slows and the step lengthens (`simulate`'s `push`), and the clip reports the recovery.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

import numpy as np

SCHEMA = "aistudio.body-clip/1"
MOTIONS = ("walk", "run", "idle", "turn")
G = 9810.0  # mm/s²

# Winter Table 4.1: mass share of the body, centre of mass as a share of the segment from its proximal joint
MASS = {"trunk": 0.497, "head": 0.081, "upper_arm": 0.028, "forearm": 0.016, "hand": 0.006, "thigh": 0.100, "shank": 0.0465, "foot": 0.0145}
COM = {"trunk": 0.5, "head": 0.5, "upper_arm": 0.436, "forearm": 0.430, "hand": 0.506, "thigh": 0.433, "shank": 0.433, "foot": 0.5}
SPINE = ["lumbosacral", "l4_l5", "l3_l4", "l2_l3", "l1_l2", "t12_l1", "t11_t12", "t10_t11", "t9_t10", "t8_t9", "t7_t8", "t6_t7",
         "t5_t6", "t4_t5", "t3_t4", "t2_t3", "t1_t2"]

# Cycle shapes in degrees: a0 + Σ c_h·cos(2πh·p) + s_h·sin(2πh·p), h = 1, 2; p the cycle phase of the leg (0 at heel strike).
# Least-squares fits (largest miss 2 to 10°) to textbook points; UNVERIFIED.
HIP = {"walk": [12.53, 18.82, -0.83, -1.62, -2.3], "run": [20.2, 16.28, -22.37, -2.6, 4.89]}  # flexion
KNEE = {"walk": [23.47, -3.53, -19.86, -13.49, 7.87], "run": [55.07, -25.18, -23.84, -5.55, 15.59]}  # flexion
ANKLE = {"walk": [3.21, -1.52, 7.86, -5.51, -8.92], "run": [1.72, 9.74, 2.6, -2.97, 9.81]}  # dorsiflexion
STEP_REF = {"walk": 0.78, "run": 1.4}  # step length / leg length the curves belong to (Winter: 0.7 m step, 0.9 m leg; running ~1.3 m)
DUTY = {"walk": 0.6, "run": 0.35}  # stance share of the cycle (Perry: 60 %; running 30 to 40 %)
MARCH = (25.0, 50.0, 10.0)  # the turn's step on the spot: hip, knee and ankle lift (degrees) per step share; UNVERIFIED
ADDUCTION_DEG = 3.0  # the stance hip's adduction through the loading, per unit of step scale; UNVERIFIED
DRAG_DEG = 20.0  # the ankle's drop at the middle of a swing at toe_clearance_scale 0 (the toe drags); UNVERIFIED
CAPTURE_REACH = 0.9  # the longest step a push may call for, as a share of leg length from the swing hip; UNVERIFIED
MIN_STEP_SCALE, MAX_STEP_SCALE, PUSH_SLOW = 1.1, 1.6, 0.4  # a recovery step is 1.1 to 1.6 times the planned one; the phase slows by up to 40 %; UNVERIFIED


@dataclass(frozen=True)
class Fatigue:
    """The gains a tired body moves with (the neutral values are a rested one): lumbar flexion added (degrees), the stance hip
    adduction and the swing knee flexion as shares of the rested ones, the stride time as a multiple, the toe's clearance as a
    share (`DRAG_DEG` of ankle drop at 0)."""

    lumbar_flexion_deg: float = 0.0
    hip_adduction_scale: float = 1.0
    swing_knee_scale: float = 1.0
    stride_time_scale: float = 1.0
    toe_clearance_scale: float = 1.0

    def as_dict(self) -> dict[str, float]:
        return {"lumbarFlexionDeg": self.lumbar_flexion_deg, "hipAdductionScale": self.hip_adduction_scale,
                "swingKneeScale": self.swing_knee_scale, "strideTimeScale": self.stride_time_scale,
                "toeClearanceScale": self.toe_clearance_scale}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Fatigue":
        neutral = cls().as_dict()
        unknown = sorted(set(d) - set(neutral))
        if unknown:
            raise ValueError(f"The fatigue profile has no {', '.join(unknown)}.")
        v = {**neutral, **{k: float(x) for k, x in d.items()}}
        return cls(v["lumbarFlexionDeg"], v["hipAdductionScale"], v["swingKneeScale"], v["strideTimeScale"], v["toeClearanceScale"])


FATIGUE_FULL = Fatigue(8.0, 0.6, 0.85, 1.12, 0.7)  # completely fatigued (level 1); UNVERIFIED round values


def fatigue_gains(level: float | Mapping[str, float]) -> Fatigue:
    """The gains at a fatigue level from 0 (rested) to 1; a mapping gives each gain its own level (keys as `Fatigue.as_dict`)."""
    full, rested = FATIGUE_FULL.as_dict(), Fatigue().as_dict()
    out = {}
    for k in rested:
        lv = float(level.get(k, 0.0)) if isinstance(level, Mapping) else float(level)
        out[k] = rested[k] + (full[k] - rested[k]) * min(1.0, max(0.0, lv))
    return Fatigue.from_dict(out)

# Balance (UNVERIFIED round values): the pelvis's offset bound as a share of stature (a solve past it is made again with its
# offset costing four times more, up to BOUND_ROUNDS times: the bound is soft, a clipped offset would be a kink no body makes);
# the centre of pressure's roll along the planted foot over a single support, heel to toe as shares of the foot's length (Perry:
# heel strike to the forefoot); how hard the reference holds in double support (two feet make a wide polygon); the offset's own
# costs (per mm², (mm/s)², (mm/s²)²); the margin (mm) a frame is pulled harder below, for a few rounds; the root path's smoothing
# (s, a Gaussian's sigma)
SWAY_X, SWAY_Z, BOUND_ROUNDS = 0.06, 0.06, 3
ROLL = (0.3, 0.7)
ROLL_ON_THE_SPOT = (0.45, 0.55)  # a step on the spot barely rolls
DOUBLE_WEIGHT = 0.05
OFFSET_WEIGHT, SPEED_WEIGHT, ACCEL_WEIGHT = 0.05, 1e-5, 1e-6
MARGIN_MM, ROUNDS = 15.0, 4
ROOT_SMOOTH_S = 0.08

# The DOF axes of the human plan (anatomy/plans/human/joints/*.json), per joint base id, in the plan's order: (dof, axis, sign).
# `simulate` takes the real ones from skeleton.json when given.
AXES = {
    "hip": [("flexion", "X", -1.0), ("abduction", "Z", 1.0), ("rotation", "Y", -1.0)],
    "knee": [("flexion", "X", 1.0), ("rotation", "Y", -1.0)],
    "ankle": [("dorsiflexion", "X", -1.0)],
    "glenohumeral": [("flexion", "X", -1.0), ("abduction", "Z", 1.0), ("rotation", "Y", -1.0)],
    "humeroulnar": [("flexion", "X", -1.0)],
}
SPINE_AXES = [("flexion", "X", 1.0), ("lateral", "Z", -1.0), ("rotation", "Y", 1.0)]


@dataclass
class Body:
    """The lengths gait needs (mm) and the rest position of the mid-hip point in the character frame."""

    stature: float
    mass_kg: float
    hip_half: float  # mid-hip to a hip centre
    thigh: float
    shank: float
    ankle_h: float  # ankle centre above the sole
    foot_len: float
    foot_w: float
    trunk: float  # mid-hip to the neck base
    shoulder_half: float
    upper_arm: float
    forearm: float
    hand: float
    head: float  # neck base to the vertex
    origin: tuple[float, float, float]  # rest mid-hip point

    @property
    def leg(self) -> float:
        return self.thigh + self.shank

    @classmethod
    def standard(cls, stature_mm: float = 1750.0, mass_kg: float | None = None) -> "Body":
        """Winter's proportions of stature H (Fig. 4.1): thigh .245, shank .246, foot .152 long and .055 wide, ankle .039 high, upper
        arm .186, forearm .146, hand .108, hip centre height .530, shoulder .818; the head and neck .130; the hip centres 0.054 H
        apart each way and the shoulders 0.1295 H (half the biacromial breadth), both UNVERIFIED round values."""
        H = float(stature_mm)
        mass = float(mass_kg) if mass_kg else 22.0 * (H / 1000.0) ** 2
        return cls(H, mass, 0.054 * H, 0.245 * H, 0.246 * H, 0.039 * H, 0.152 * H, 0.055 * H, 0.288 * H, 0.1295 * H, 0.186 * H,
                   0.146 * H, 0.108 * H, 0.130 * H, (0.0, 0.530 * H, 0.0))


def joint_keys(spine: Iterable[str] = SPINE) -> list[str]:
    """Every joint key `oscillators` can drive."""
    keys = []
    for side in "LR":
        for base, dofs in AXES.items():
            keys += [f"{base}_{side}.{d[0]}" for d in dofs]
    for j in spine:
        keys += [f"{j}.{d[0]}" for d in SPINE_AXES]
    return keys


def ranges(rows: Iterable[Mapping[str, Any]]) -> dict[str, tuple[float, float]]:
    """{joint key: (lo, hi)} from flexibility-card rows ({joint, dof, lo, hi, unit}); translations and rows without bounds are skipped."""
    out: dict[str, tuple[float, float]] = {}
    for r in rows:
        if r.get("unit", "deg") != "deg" or r.get("lo") is None or r.get("hi") is None:
            continue
        out[f"{r['joint']}.{r['dof']}"] = (float(r["lo"]), float(r["hi"]))
    return out


def clamp(angles: Mapping[str, np.ndarray], rng: Mapping[str, tuple[float, float]]) -> tuple[dict[str, np.ndarray], list[str]]:
    """Every angle inside its range; the keys that had to be clamped (sorted). A key without a range is dropped."""
    out: dict[str, np.ndarray] = {}
    limited = []
    for key, a in angles.items():
        if key not in rng:
            continue
        lo, hi = rng[key]
        c = np.clip(a, lo, hi)
        if float(np.max(np.abs(c - a))) > 1e-9:
            limited.append(key)
        out[key] = c
    return out, sorted(limited)


def _series(c: list[float], p: np.ndarray) -> np.ndarray:
    w = 2.0 * np.pi * p
    return c[0] + c[1] * np.cos(w) + c[2] * np.sin(w) + c[3] * np.cos(2 * w) + c[4] * np.sin(2 * w)


def _split(total: np.ndarray, joints: list[str], dof: str, out: dict[str, np.ndarray]) -> None:
    for j in joints:
        out[f"{j}.{dof}"] = total / max(1, len(joints))


def _add(total: np.ndarray, joints: list[str], dof: str, out: dict[str, np.ndarray]) -> None:
    for j in joints:
        key = f"{j}.{dof}"
        out[key] = out.get(key, 0.0) + total / max(1, len(joints))


def oscillators(motion: str, frequency: float, amplitude: float | np.ndarray, seconds: float, fps: float, leg_mm: float,
                spine: list[str] | None = None, phase: np.ndarray | None = None, fatigue: "Fatigue | None" = None) -> dict[str, Any]:
    """The angle of every driven DOF per frame, before clamping.

    `frequency` is the cycle rate in Hz (walk and run: one cycle is two steps; idle: the weight-shift rate); `amplitude` is the step
    length as a share of `leg_mm` for the gaits (the curves scale by amplitude / STEP_REF) and the sway in degrees for idle; a
    number or one value per frame. `phase` (n,) is the unwrapped cycle phase per frame when the caller owns the clock (blends,
    a push's slowed step); else it is frequency·t. `fatigue` (`Fatigue`) modulates the cycle: the stride time, the swing knee and
    the toe's lift, the stance hip adduction, the lumbar flexion.
    Returns { t, phase, angles {key: (n,)}, yaw (pelvis, degrees), trunkYaw (degrees, of the trunk in the heading frame), heading
    (degrees), stance {L, R}, flight, travel }. The step length is `amplitude * leg_mm`; `leg_mm` only enters through the turn's
    stepping speed, so the curves themselves are shape-only."""
    if motion not in MOTIONS:
        raise ValueError(f"motion must be one of {', '.join(MOTIONS)}.")
    spine = list(SPINE if spine is None else spine)
    fat = fatigue or Fatigue()
    n = max(2, int(round(seconds * fps)))
    t = np.arange(n) / float(fps)
    cycle = frequency if motion == "idle" else frequency / fat.stride_time_scale
    phi = cycle * t if phase is None else np.asarray(phase, dtype=float)
    amp = np.broadcast_to(np.asarray(amplitude, dtype=float), (n,))
    pL = phi % 1.0
    pR = (pL + 0.5) % 1.0
    a: dict[str, np.ndarray] = {}
    zeros = np.zeros(n)
    yaw, trunk_yaw, heading = zeros.copy(), zeros.copy(), zeros.copy()
    stance = {"L": np.ones(n, bool), "R": np.ones(n, bool)}
    flight = np.zeros(n, bool)
    if motion in ("walk", "run", "turn"):
        kind = "run" if motion == "run" else "walk"
        # a turn steps on the spot (its legs below; the arms and pelvis as a walk at a third of the stride), the body heading
        # round at 60° per cycle (UNVERIFIED)
        s = amp / STEP_REF[kind] * (0.33 if motion == "turn" else 1.0)
        sk = np.clip(s, 0.6, 1.6)
        duty = DUTY[kind]
        for side, p in (("L", pL), ("R", pR)):
            if motion == "turn":
                # stepping on the spot: each leg stands still through its stance and lifts through its swing (a hip lift of
                # MARCH[0]° per step share, the knee MARCH[1]°, the ankle MARCH[2]° up for clearance; UNVERIFIED)
                lift = np.sin(np.pi * np.clip((p - duty) / (1.0 - duty), 0.0, 1.0)) ** 2
                share = amp / STEP_REF["walk"]
                a[f"hip_{side}.flexion"] = 4.0 + MARCH[0] * share * lift
                a[f"knee_{side}.flexion"] = 6.0 + MARCH[1] * share * lift
                a[f"ankle_{side}.dorsiflexion"] = MARCH[2] * share * lift
            else:
                hip = _series(HIP[kind], p)
                a[f"hip_{side}.flexion"] = HIP[kind][0] + s * (hip - HIP[kind][0])
                swing = np.where(p >= duty, np.sin(np.pi * np.clip((p - duty) / (1.0 - duty), 0.0, 1.0)), 0.0)
                a[f"knee_{side}.flexion"] = sk * _series(KNEE[kind], p) * (1.0 - (1.0 - fat.swing_knee_scale) * swing)
                a[f"ankle_{side}.dorsiflexion"] = sk * _series(ANKLE[kind], p) - (1.0 - fat.toe_clearance_scale) * DRAG_DEG * swing
                # the pelvis drops over the stance leg: the hip adducts through the loading (Perry; UNVERIFIED)
                a[f"hip_{side}.abduction"] = -ADDUCTION_DEG * sk * fat.hip_adduction_scale * np.where(p < duty, np.sin(np.pi * p / duty), 0.0)
            stance[side] = p < duty
        flight = ~(stance["L"] | stance["R"])
        # arms swing opposite to the legs: the left arm with the right leg (Perry: reciprocal arm swing); elbows flex as the arm rises
        swing_arm = np.cos(2.0 * np.pi * (pL + 0.5))
        arm_a0, arm_amp, el_a0, el_amp = (2.0, 17.0, 25.0, 8.0) if kind == "walk" else (5.0, 35.0, 85.0, 15.0)
        for side, sign in (("L", 1.0), ("R", -1.0)):
            a[f"glenohumeral_{side}.flexion"] = arm_a0 + s * arm_amp * sign * swing_arm
            a[f"humeroulnar_{side}.flexion"] = el_a0 + s * el_amp * sign * swing_arm
        # pelvic rotation (Perry: 4° each way, the pelvis forward on the side of the leg in front) and the trunk counter-rotating
        # (about 3.5° each way); the spine takes the difference
        yaw = -4.0 * s * np.cos(2.0 * np.pi * pL)
        trunk_yaw = 3.5 * s * np.cos(2.0 * np.pi * pL)
        _split(trunk_yaw - yaw, spine, "rotation", a)
        if motion == "run":
            _split(np.full(n, 8.0), spine, "flexion", a)  # forward lean of the trunk, UNVERIFIED
        if motion == "turn":
            heading = 60.0 * phi
    else:
        w = 2.0 * np.pi * phi
        sway = amp * np.sin(w)
        _split(sway, spine, "lateral", a)  # the weight shifts from foot to foot
        a["hip_L.abduction"], a["hip_R.abduction"] = -0.3 * sway, 0.3 * sway
        a["knee_L.flexion"], a["knee_R.flexion"] = 3.0 - 2.0 * np.sin(w), 3.0 + 2.0 * np.sin(w)  # the unloaded leg soft
        _split(0.8 * np.sin(2.0 * np.pi * 0.25 * t), spine, "flexion", a)  # breathing, 15 per minute
        for side in "LR":
            a[f"glenohumeral_{side}.flexion"] = np.full(n, 3.0)
            a[f"humeroulnar_{side}.flexion"] = np.full(n, 12.0)
    if fat.lumbar_flexion_deg:
        _add(np.full(n, fat.lumbar_flexion_deg), spine, "flexion", a)
    return {"t": t, "phase": pL, "angles": a, "yaw": yaw, "trunkYaw": trunk_yaw, "heading": heading, "stance": stance,
            "flight": flight, "travel": motion in ("walk", "run")}


def _rad(deg: np.ndarray | float) -> np.ndarray:
    return np.asarray(deg, dtype=float) * (math.pi / 180.0)


def _yaw(v: np.ndarray, deg: np.ndarray) -> np.ndarray:
    """Vectors (n, 3) turned about +Y by `deg` per frame (the front toward +X for positive angles, as frames.rot('Y'))."""
    c, s = np.cos(_rad(deg)), np.sin(_rad(deg))
    return np.stack([v[:, 0] * c + v[:, 2] * s, v[:, 1], -v[:, 0] * s + v[:, 2] * c], axis=1)


def _down(pitch: np.ndarray, roll: np.ndarray, side: float) -> np.ndarray:
    """Unit vectors (n, 3) of a limb segment hanging from its joint: swung forward by `pitch`, out to its side by `roll`."""
    p, r = _rad(pitch), _rad(roll)
    return np.stack([side * np.sin(r), -np.cos(r) * np.cos(p), np.cos(r) * np.sin(p)], axis=1)


def kinematics(body: Body, angles: Mapping[str, np.ndarray], yaw: np.ndarray, trunk_yaw: np.ndarray,
               spine: list[str] | None = None) -> dict[str, Any]:
    """The posed body relative to the mid-hip point, in the heading frame: per side the hip, knee, ankle, foot pitch (degrees,
    toes up positive), the four foot corners (n, 4, 2) as (x, z) and the lowest sole point; the neck base; and the centre of mass
    (n, 3); the joint points of the arms and the head's top for the segments of anatomy/plan/kinetics.py. An angle missing from `angles`
    is zero."""
    spine = list(SPINE if spine is None else spine)
    n = len(yaw)
    z = np.zeros(n)

    def ang(key: str) -> np.ndarray:
        return np.asarray(angles[key], dtype=float) if key in angles else z

    out: dict[str, Any] = {"feet": {}}
    seg: dict[str, tuple[float, np.ndarray]] = {}  # name → (mass share, centre (n, 3)); summed with side suffixes
    mass: dict[str, float] = {}

    def add(name: str, share: float, centre: np.ndarray) -> None:
        seg[name] = (share, centre)

    for side, sx in (("L", 1.0), ("R", -1.0)):
        hip = _yaw(np.tile([sx * body.hip_half, 0.0, 0.0], (n, 1)), yaw)
        flex, abd, knee, dors = ang(f"hip_{side}.flexion"), ang(f"hip_{side}.abduction"), ang(f"knee_{side}.flexion"), ang(f"ankle_{side}.dorsiflexion")
        kn = hip + body.thigh * _yaw(_down(flex, abd, sx), yaw)
        an = kn + body.shank * _yaw(_down(flex - knee, abd, sx), yaw)
        psi = flex - knee + dors  # foot pitch against the floor
        sp, cp = np.sin(_rad(psi)), np.cos(_rad(psi))
        # sole points in the foot's frame (forward z0 from the ankle, down by the ankle height), pitched about X
        heel0, toe0 = -0.29 * body.foot_len, 0.71 * body.foot_len  # the ankle is 0.29 of the foot's length from the heel (Winter)
        heel = np.stack([z, -body.ankle_h * cp + heel0 * sp, body.ankle_h * sp + heel0 * cp], axis=1)
        toe = np.stack([z, -body.ankle_h * cp + toe0 * sp, body.ankle_h * sp + toe0 * cp], axis=1)
        heel, toe = _yaw(heel, yaw) + an, _yaw(toe, yaw) + an
        hw = 0.5 * body.foot_w
        side_v = _yaw(np.tile([hw, 0.0, 0.0], (n, 1)), yaw)
        corners = np.stack([(heel + side_v)[:, [0, 2]], (heel - side_v)[:, [0, 2]], (toe - side_v)[:, [0, 2]], (toe + side_v)[:, [0, 2]]], axis=1)
        out["feet"][side] = {"hip": hip, "knee": kn, "ankle": an, "pitch": psi, "corners": corners,
                             "sole": np.minimum(heel[:, 1], toe[:, 1]), "heel": heel, "toe": toe}
        add(f"thigh_{side}", MASS["thigh"], hip + COM["thigh"] * (kn - hip))
        add(f"shank_{side}", MASS["shank"], kn + COM["shank"] * (an - kn))
        add(f"foot_{side}", MASS["foot"], an + 0.5 * (toe - an) + np.array([0.0, -0.5 * body.ankle_h, 0.0]))

    lean, bend = sum((ang(f"{j}.lateral") for j in spine), z), sum((ang(f"{j}.flexion") for j in spine), z)
    axis = np.stack([np.sin(_rad(lean)) * np.cos(_rad(bend)), np.cos(_rad(lean)) * np.cos(_rad(bend)), np.sin(_rad(bend))], axis=1)
    top = body.trunk * axis
    out["neck"] = top
    out["headTop"] = top + body.head * axis
    out["arms"] = {}
    add("trunk", MASS["trunk"], COM["trunk"] * top)
    add("head", MASS["head"], top + COM["head"] * body.head * axis)
    for side, sx in (("L", 1.0), ("R", -1.0)):
        sh = top + _yaw(np.tile([sx * body.shoulder_half, 0.0, 0.0], (n, 1)), trunk_yaw)
        f, b = ang(f"glenohumeral_{side}.flexion"), ang(f"glenohumeral_{side}.abduction")
        e = ang(f"humeroulnar_{side}.flexion")
        el = sh + body.upper_arm * _yaw(_down(f, b, sx), trunk_yaw)
        wr = el + body.forearm * _yaw(_down(f + e, b, sx), trunk_yaw)
        hd = wr + body.hand * _yaw(_down(f + e, b, sx), trunk_yaw)
        out["arms"][side] = {"shoulder": sh, "elbow": el, "wrist": wr, "hand": hd}
        add(f"upper_arm_{side}", MASS["upper_arm"], sh + COM["upper_arm"] * (el - sh))
        add(f"forearm_{side}", MASS["forearm"], el + COM["forearm"] * (wr - el))
        add(f"hand_{side}", MASS["hand"], wr + COM["hand"] * (hd - wr))
    total = sum(m for m, _ in seg.values())
    out["com"] = sum(m * c for m, c in seg.values()) / total
    out["massShare"] = total
    return out


def _smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    """x (n, ...) smoothed along its first axis by a Gaussian of `sigma` samples, the ends mirrored."""
    if sigma <= 0.0 or len(x) < 3:
        return np.asarray(x, dtype=float).copy()
    r = int(min(np.ceil(3.0 * sigma), len(x) - 1))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.pad(np.asarray(x, dtype=float), ((r, r),) + ((0, 0),) * (np.ndim(x) - 1), mode="reflect")
    return np.apply_along_axis(lambda c: np.convolve(c, k, mode="valid"), 0, pad)


def carrier(stance: Mapping[str, np.ndarray]) -> list[str]:
    """Per frame the foot that carries the body: the planted one in single support, in double support the one that stays planted
    after it ("L" when both stay to the clip's end), "" in flight."""
    n = len(stance["L"])
    out = [""] * n
    for a, b in _runs(stance["L"] & stance["R"]):
        stays = [s for s in "LR" if b < n and stance[s][b]]
        out[a:b] = [stays[0] if len(stays) == 1 else "L"] * (b - a)
    for s, other in (("L", "R"), ("R", "L")):
        for a, b in _runs(stance[s] & ~stance[other]):
            out[a:b] = [s] * (b - a)
    return out


def root_path(body: Body, kin: Mapping[str, Any], stance: Mapping[str, np.ndarray], flight: np.ndarray, fps: float,
              travel: bool) -> np.ndarray:
    """The mid-hip point (n, 3) in world mm before any balance offset. Travelling gaits move it forward at the speed the carrying
    foot (`carrier`) moves back under it (across a flight phase, the clip's mean); the planted feet's lowest sole point sits on
    the floor, smoothed over ROOT_SMOOTH_S; in a flight phase the centre of mass (the limbs' `kin["com"]` above the root) flies
    the ballistic arc g·t²/8 of its length t over the line from take-off to landing, never smoothed."""
    n = len(flight)
    dt = 1.0 / fps
    out = np.zeros((n, 3))
    out[:, 0], out[:, 2] = body.origin[0], body.origin[2]
    if travel:
        carry = carrier(stance)
        back = {s: -np.gradient(kin["feet"][s]["ankle"][:, 2], dt) for s in "LR"}
        planted = np.array([bool(c) for c in carry])
        v = np.array([back[c][i] if c else 0.0 for i, c in enumerate(carry)])
        v = np.where(planted, v, v[planted].mean() if planted.any() else 0.0)
        v = _smooth(v, ROOT_SMOOTH_S * fps)
        out[:, 2] = body.origin[2] + np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * dt)])
    sole = np.stack([np.where(stance[s], kin["feet"][s]["sole"], np.inf) for s in "LR"], axis=1).min(axis=1)
    height = np.where(np.isfinite(sole), -sole, np.nan)
    rel = kin["com"][:, 1]  # the centre of mass above the root, from the limbs
    flights = _runs(np.isnan(height))

    def ballistic(h: np.ndarray) -> np.ndarray:
        """Every flight phase's root heights set so the centre of mass flies the arc of g between take-off and landing."""
        h = h.copy()
        for i, j in flights:
            a = i - 1 if i > 0 else (j if j < n else None)
            b = j if j < n else a
            if a is None:
                h[i:j] = 0.0
                continue
            take, land = h[a] + rel[a], h[b] + rel[b]
            tf = (j - i + 1) / fps
            u = (np.arange(i, j) - i + 1.0) / (j - i + 1.0)
            h[i:j] = take + (land - take) * u + G * tf * tf / 8.0 * 4.0 * u * (1.0 - u) - rel[i:j]
        return h

    # the stance heights smoothed with the flights filled in, then the flights laid again over the smoothed take-offs and
    # landings: smoothing never rounds a free fall
    out[:, 1] = ballistic(_smooth(ballistic(height), ROOT_SMOOTH_S * fps))
    return out


def pins(kin: Mapping[str, Any], root: np.ndarray, stance: Mapping[str, np.ndarray]) -> dict[str, dict[str, np.ndarray]]:
    """Per foot { ankle (n, 3): its world position, x and z held at their mean over each stance (the y as the leg lifts the heel),
    corners (n, 4, 2): its footprint's world x, z, carried with the held ankle }."""
    out = {}
    for s in "LR":
        ankle = root + kin["feet"][s]["ankle"]
        held = ankle.copy()
        for a, b in _runs(stance[s]):
            held[a:b, 0], held[a:b, 2] = ankle[a:b, 0].mean(), ankle[a:b, 2].mean()
        shift = held[:, [0, 2]] - ankle[:, [0, 2]]
        out[s] = {"ankle": held, "corners": kin["feet"][s]["corners"] + root[:, None, :][:, :, [0, 2]] + shift[:, None, :]}
    return out


def hull(points: np.ndarray) -> np.ndarray:
    """Convex hull of (m, 2) points, counter-clockwise (monotone chain)."""
    pts = sorted({(round(float(x), 6), round(float(y), 6)) for x, y in points})
    if len(pts) <= 2:
        return np.array(pts, dtype=float).reshape(-1, 2)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1], dtype=float)


def margin(poly: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Distance (mm) of each point (k, 2) inside the counter-clockwise polygon (m, 2) to its nearest edge, negative outside."""
    a, b = poly, np.roll(poly, -1, axis=0)
    e = b - a
    length = np.maximum(np.linalg.norm(e, axis=1), 1e-12)
    inward = np.stack([-e[:, 1], e[:, 0]], axis=1) / length[:, None]
    d = (points[:, None, :] - a[None, :, :]) * inward[None, :, :]
    return d.sum(axis=2).min(axis=1)


def _second_difference(n: int, fps: float):
    """(n, n) sparse: the second derivative (per s²) of a path sampled at fps, the central stencil inside, the neighbour's row at
    either end."""
    import scipy.sparse as sp

    if n < 3:
        return sp.csr_matrix((n, n))
    centre = np.clip(np.arange(n), 1, n - 2)
    cols = (centre[:, None] + np.array([-1, 0, 1])[None, :]).ravel()
    vals = np.tile([1.0, -2.0, 1.0], n) * (fps * fps)
    return sp.csr_matrix((vals, (np.repeat(np.arange(n), 3), cols)), shape=(n, n))


def _lever(com: np.ndarray, acc: np.ndarray) -> np.ndarray:
    """c_y / (g + c̈_y) per frame (s²), the vertical acceleration held above -0.8 g (a flight frame has no support to read)."""
    return com[:, 1] / np.maximum(G + acc[:, 1], 0.2 * G)


def zmp(com: np.ndarray, fps: float) -> np.ndarray:
    """The zero-moment point (n, 2: x, z) on the floor y = 0 of a centre-of-mass path (n, 3) sampled at fps, the cart-table model
    p = c − c_y / (g + c̈_y) · c̈ (the angular momentum about the centre of mass left out)."""
    acc = _second_difference(len(com), fps) @ com
    return com[:, [0, 2]] - _lever(com, acc)[:, None] * acc[:, [0, 2]]


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """The maximal runs [a, b) of True in a boolean array."""
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))


def reference(feet: Mapping[str, Mapping[str, np.ndarray]], stance: Mapping[str, np.ndarray],
              roll: tuple[float, float] = ROLL) -> tuple[np.ndarray, np.ndarray]:
    """Where the zero-moment point should be per frame (n, 2: world x, z) and how hard it is held there (n,). In single support
    it rolls along the planted foot's midline from roll[0] to roll[1] of the way from heel to toe; in double support it is carried
    from the foot about to lift (at roll[1]) to the foot that stays (at roll[0]), held by DOUBLE_WEIGHT (both feet down throughout:
    their middle, not held); in flight there is none (weight 0). `feet` are the held feet (`pins`)."""
    n = len(stance["L"])
    heel = {s: feet[s]["corners"][:, :2].mean(axis=1) for s in "LR"}
    toe = {s: feet[s]["corners"][:, 2:].mean(axis=1) for s in "LR"}

    def along(s: str, u: np.ndarray | float, i: np.ndarray) -> np.ndarray:
        return heel[s][i] + np.reshape(u, (-1, 1)) * (toe[s][i] - heel[s][i])

    ref, weight = np.zeros((n, 2)), np.zeros(n)
    for s, other in (("L", "R"), ("R", "L")):
        for a, b in _runs(stance[s] & ~stance[other]):
            i = np.arange(a, b)
            ref[i] = along(s, roll[0] + (roll[1] - roll[0]) * (i - a + 0.5) / (b - a), i)
            weight[i] = 1.0
    for a, b in _runs(stance["L"] & stance["R"]):
        i = np.arange(a, b)
        lifts = [s for s in "LR" if b < n and not stance[s][b]]
        lands = [s for s in "LR" if a > 0 and not stance[s][a - 1]]
        trailing = lifts[0] if lifts else ("R" if lands[0] == "L" else "L") if lands else None
        if trailing is None:  # standing: the two feet hold it wherever it is, the margin rounds pull it in if it nears an edge
            ref[i] = 0.5 * (along("L", 0.5, i) + along("R", 0.5, i))
            continue
        w = ((i - a + 0.5) / (b - a))[:, None]
        ref[i] = (1.0 - w) * along(trailing, roll[1], i) + w * along("R" if trailing == "L" else "L", roll[0], i)
        weight[i] = DOUBLE_WEIGHT
    return ref, weight


def balance(body: Body, kin: Mapping[str, Any], origin: np.ndarray, stance: Mapping[str, np.ndarray], fps: float,
            sway: tuple[float, float] | None = None, roll: tuple[float, float] = ROLL) -> dict[str, Any]:
    """Support and dynamic balance per frame. The support polygon is the hull of the planted feet's footprints where they are held
    (`pins`; flat; a foot is planted while its stance flag is set; none in a flight phase). The offset (n, 2: x, z) is the pelvis's
    horizontal shift that puts the zero-moment point (`zmp`) on `reference`: per axis one sparse least-squares solve, the
    zero-moment point linear in the offset (p = c₀ + o − k·(c̈₀ + D₂o), k from the unshifted heights), the offset, its speed and its
    acceleration costed (OFFSET_WEIGHT, SPEED_WEIGHT, ACCEL_WEIGHT); frames still closer than MARGIN_MM to an edge of their polygon
    are held four times harder, for up to ROUNDS solves; an offset past the sway limits makes the offset cost four times more and
    the solve run again, up to BOUND_ROUNDS times. `margin` (n,) is the zero-moment point's distance inside its polygon (mm, negative
    outside, NaN in flight). Returns { offset, margin, com (n, 3 world, offset included), zmp (n, 2), polygons, planted, feet (the
    held feet) }."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve

    n = len(origin)
    lim = np.asarray(sway or (SWAY_X * body.stature, SWAY_Z * body.stature), dtype=float)
    feet = pins(kin, origin, stance)
    polys: list[np.ndarray | None] = []
    planted: list[list[str]] = []
    for i in range(n):
        down = [s for s in "LR" if stance[s][i]]
        planted.append(down)
        polys.append(hull(np.concatenate([feet[s]["corners"][i] for s in down])) if down else None)
    held = np.array([p is not None for p in polys])
    com0 = origin + kin["com"]
    D2 = _second_difference(n, fps)
    k = _lever(com0, D2 @ com0)
    p0 = zmp(com0, fps)
    ref, weight = reference(feet, stance, roll)
    eye = sp.identity(n, format="csr")
    A = (eye - sp.diags(k) @ D2).tocsr()
    D1 = sp.diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n)) * fps
    smooth = SPEED_WEIGHT * (D1.T @ D1) + ACCEL_WEIGHT * (D2.T @ D2)

    def margins(p: np.ndarray) -> np.ndarray:
        out = np.full(n, np.nan)
        for i in np.flatnonzero(held):
            out[i] = margin(polys[i], p[i][None, :])[0]
        return out

    def solve(cost: float) -> np.ndarray:
        boost = np.ones(n)
        off = np.zeros((n, 2))
        for _ in range(ROUNDS):
            W = sp.diags(weight * boost)
            M = (A.T @ W @ A + cost * eye + smooth).tocsc()
            off = np.stack([spsolve(M, A.T @ (W @ (ref[:, c] - p0[:, c]))) for c in range(2)], axis=1)
            tight = held & (margins(p0 + A @ off) < MARGIN_MM)
            if not tight.any():
                break
            boost[tight] *= 4.0
        return off

    cost = OFFSET_WEIGHT
    off = solve(cost)
    for _ in range(BOUND_ROUNDS):
        if (np.abs(off) <= lim).all():
            break
        cost *= 4.0
        off = solve(cost)
    com = com0 + np.stack([off[:, 0], np.zeros(n), off[:, 1]], axis=1)
    p = zmp(com, fps)
    return {"offset": off, "margin": margins(p), "com": com, "zmp": p, "polygons": polys, "planted": planted, "feet": feet}


def _axis_angle(axis: Any, deg: np.ndarray) -> np.ndarray:
    """Rotation matrices (n, 3, 3) about a local axis ('X', 'Y', 'Z' or a vector) by `deg` per frame, right-handed."""
    u = np.array([1.0, 0, 0] if axis == "X" else [0, 1.0, 0] if axis == "Y" else [0, 0, 1.0] if axis == "Z" else axis, dtype=float)
    u = u / np.linalg.norm(u)
    a = _rad(deg)
    c, s = np.cos(a)[:, None, None], np.sin(a)[:, None, None]
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return c * np.eye(3) + s * K + (1.0 - c) * np.outer(u, u)


def euler_xyz(R: np.ndarray) -> np.ndarray:
    """Degrees (n, 3) of rotation matrices (n, 3, 3) as intrinsic X then Y then Z (R = Rx·Ry·Rz, anatomy/plan/frames.py)."""
    y = np.arcsin(np.clip(R[:, 0, 2], -1.0, 1.0))
    x = np.arctan2(-R[:, 1, 2], R[:, 2, 2])
    z = np.arctan2(-R[:, 0, 1], R[:, 0, 0])
    return np.degrees(np.stack([x, y, z], axis=1))


def local_rotation(dofs: list[tuple[str, Any, float]], angles: Mapping[str, np.ndarray], joint: str, n: int) -> np.ndarray | None:
    """The joint's local rotation per frame (n, 3) in degrees XYZ from its DOFs [(name, axis, sign)] in the plan's order; a right
    joint (`_R`) is the mirror of the left-authored one. None when none of its DOFs is driven."""
    R = np.tile(np.eye(3), (n, 1, 1))
    used = False
    for name, axis, sign in dofs:
        key = f"{joint}.{name}"
        if key in angles:
            R = R @ _axis_angle(axis, sign * np.asarray(angles[key], dtype=float))
            used = True
    if not used:
        return None
    if joint.endswith("_R"):
        S = np.diag([-1.0, 1.0, 1.0])
        R = S @ R @ S
    return euler_xyz(R)


def _joint_dofs(joints: Iterable[str], axes: Mapping[str, list] | None) -> dict[str, list[tuple[str, Any, float]]]:
    out = {}
    for j in joints:
        base = j[:-2] if j.endswith(("_L", "_R")) else j
        if axes and j in axes:
            out[j] = [tuple(d) for d in axes[j]]
        elif base in AXES:
            out[j] = AXES[base]
        else:
            out[j] = SPINE_AXES
    return out


def clip(motion: str, fps: float, sim: Mapping[str, Any], angles: Mapping[str, np.ndarray], root: np.ndarray, bal: Mapping[str, Any],
         kin: Mapping[str, Any], body: Body, axes: Mapping[str, list] | None = None) -> dict[str, Any]:
    """The clip as `aistudio.body-clip/1`: { schema, motion, fps, frames, seconds, joints [id], balanced, minMarginMm, tracks {"<joint
    id>.<dof>": [degrees per frame], the DOF values after clamping, as the skeleton's DOFs read them}, frames [ ... ] }.
    Per frame: `t`; `root` { translation [x, y, z] mm from the rest position of the mid-hip point (bal's pelvis offset included),
    rotation [x, y, z] degrees: the heading and the pelvic yaw }; `joints` {id: [rx, ry, rz] local rotation, degrees XYZ};
    `support` { feet [L/R planted], polygon [[x, z]] hull in the heading frame, world mm, pins {foot: [x, y, z] the planted ankle's
    world position (`pins`: held where it landed; before the pelvis offset), turned by the heading about the root, for the rig's
    IK} }; `com` [x, y, z]; `zmp` [x, z] (the zero-moment point, null in
    flight); `margin` mm (of the zero-moment point inside the polygon) or null in flight."""
    n = len(root)
    joint_ids = sorted({k.rsplit(".", 1)[0] for k in angles})
    dofs = _joint_dofs(joint_ids, axes)
    eul = {j: local_rotation(dofs[j], angles, j, n) for j in joint_ids}
    eul = {j: e for j, e in eul.items() if e is not None}
    off = np.concatenate([bal["offset"][:, :1], np.zeros((n, 1)), bal["offset"][:, 1:]], axis=1)
    trans = root + off - np.array(body.origin)
    yaw = np.asarray(sim["heading"]) + np.asarray(sim["yaw"])
    heading = np.asarray(sim["heading"], dtype=float)
    frames = []
    for i in range(n):
        poly = bal["polygons"][i]
        pinned = {s: [round(float(x), 1) for x in root[i] + _yaw((bal["feet"][s]["ankle"][i] - root[i])[None, :], heading[i:i + 1])[0]]
                  for s in bal["planted"][i]}
        m = bal["margin"][i]
        frames.append({
            "t": round(float(sim["t"][i]), 5),
            "root": {"translation": [round(float(x), 2) for x in trans[i]], "rotation": [0.0, round(float(yaw[i]), 3), 0.0]},
            "joints": {j: [round(float(x), 3) for x in e[i]] for j, e in eul.items()},
            "support": {"feet": list(bal["planted"][i]), "polygon": [] if poly is None else [[round(float(x), 1) for x in p] for p in poly],
                        "pins": pinned},
            "com": [round(float(x), 2) for x in bal["com"][i]],
            "zmp": None if math.isnan(float(m)) else [round(float(x), 2) for x in bal["zmp"][i]],
            "margin": None if math.isnan(float(m)) else round(float(m), 2),
        })
    marg = bal["margin"][~np.isnan(bal["margin"])]
    return {"schema": SCHEMA, "motion": motion, "fps": float(fps), "frameCount": n, "seconds": n / float(fps),
            "units": "mm and degrees, the anatomy frame (+Y up, +Z front, +X left); joint rotations are local XYZ Euler",
            "joints": sorted(eul), "balanced": bool(marg.size == 0 or marg.min() >= -1e-6),
            "tracks": {k: [round(float(x), 3) for x in np.asarray(v, dtype=float)] for k, v in sorted(angles.items())},
            "minMarginMm": None if marg.size == 0 else round(float(marg.min()), 2), "frames": frames}


def toe_clearance(kin: Mapping[str, Any], root: np.ndarray, stance: Mapping[str, np.ndarray]) -> float | None:
    """The lowest sole point (mm above the floor) of a swinging foot over the middle 40 % of its swing, the lowest of every swing
    long enough to read; None when no foot swings."""
    best = None
    for s in "LR":
        h = root[:, 1] + kin["feet"][s]["sole"]
        for a, b in _runs(~stance[s]):
            if b - a < 5:
                continue
            m = float(h[a + int(0.3 * (b - a)):a + int(0.7 * (b - a)) + 1].min())
            best = m if best is None else min(best, m)
    return best


def _run(body: Body, motion: str, sim: Mapping[str, Any], fps: float, rng: Mapping[str, tuple[float, float]],
         axes: Mapping[str, list] | None, spine: list[str]) -> dict[str, Any]:
    angles, limited = clamp(sim["angles"], rng)
    kin = kinematics(body, angles, sim["yaw"], sim["trunkYaw"], spine)
    root = root_path(body, kin, sim["stance"], sim["flight"], fps, sim["travel"])
    bal = balance(body, kin, root[:, [0, 1, 2]], sim["stance"], fps, roll=ROLL if sim["travel"] else ROLL_ON_THE_SPOT)
    doc = clip(motion, fps, sim, angles, root, bal, kin, body, axes)
    clear = toe_clearance(kin, root, sim["stance"])
    doc["toeClearanceMm"] = None if clear is None else round(clear, 2)
    return {"clip": doc, "limited": limited, "angles": angles, "balance": bal, "kin": kin, "root": root, "sim": sim}


def smoothstep(x: np.ndarray | float) -> np.ndarray:
    u = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def crossfade(n: int) -> np.ndarray:
    """Weights (n, 2) from the first clip to the second over n frames, smoothstep (flat at both ends)."""
    u = smoothstep(np.arange(n) / max(1, n - 1))
    return np.stack([1.0 - u, u], axis=1)


def _blend_joint(dofs: list[tuple[str, Any, float]], present: list[str], series: list[dict[str, np.ndarray]], w: np.ndarray) -> dict[str, np.ndarray]:
    """One joint's DOF angles blended at equal phase: weighted sums for a single DOF (slerp of a rotation about one axis is that),
    else the rotations of the DOFs (the plan's order, as `local_rotation`) slerped one clip after the next and read back as the
    same DOFs."""
    k = w.shape[1]
    lin = {nm: sum(w[:, i] * series[i][nm] for i in range(k)) for nm in present}
    axes = [d[1] for d in dofs]
    if len(present) < 2 or len(dofs) != 3 or any(a not in ("X", "Y", "Z") for a in axes) or len(set(axes)) != 3:
        return lin
    from scipy.spatial.transform import Rotation as Rot

    seq, signs = "".join(axes), [d[2] for d in dofs]

    def rot(s: Mapping[str, np.ndarray]):
        return Rot.from_euler(seq, np.stack([signs[q] * s[d[0]] for q, d in enumerate(dofs)], axis=1), degrees=True)

    q, acc = rot(series[0]), w[:, 0].copy()
    for i in range(1, k):
        acc = acc + w[:, i]
        t = np.where(acc > 1e-12, w[:, i] / np.maximum(acc, 1e-12), 0.0)
        q = Rot.from_rotvec((rot(series[i]) * q.inv()).as_rotvec() * t[:, None]) * q
    e = q.as_euler(seq, degrees=True)
    return {d[0]: signs[idx] * e[:, idx] for idx, d in enumerate(dofs) if d[0] in present}


def blend_oscillators(clips: list[Mapping[str, Any]], weights: np.ndarray, fps: float, leg_mm: float, spine: list[str] | None = None,
                      axes: Mapping[str, list] | None = None) -> dict[str, Any]:
    """Phase-space blend of clips ({motion, frequency, amplitude}) under `weights` (n, k; each row normalised): the contact
    events are registered (every cycle starts at heel strike, p = 0), one phase advances at Σwᵢfᵢ, every clip is read at that
    phase and each joint's rotation is slerped at equal phase (`_blend_joint`); pelvis and trunk yaw blend by weight, the heading
    by the weighted turning rate, and the foot locks (stance, flight) are the dominant clip's. The root's velocity follows from the
    blended feet (`root_path`). Same result as `oscillators`."""
    spine = list(SPINE if spine is None else spine)
    w = np.asarray(weights, dtype=float)
    n, k = w.shape
    if n < 2 or k != len(clips):
        raise ValueError("A blend needs one weight per clip and frame, at least two frames.")
    w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    f = np.array([c["frequency"] for c in clips], dtype=float)
    rate = w @ f
    phi = np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1])) / fps])
    sims = [oscillators(c["motion"], c["frequency"], c["amplitude"], n / fps, fps, leg_mm, spine, phase=phi) for c in clips]
    keys = sorted(set().union(*[s["angles"] for s in sims]))
    joints = sorted({key.rsplit(".", 1)[0] for key in keys})
    dofs = _joint_dofs(joints, axes)
    zero = np.zeros(n)
    angles: dict[str, np.ndarray] = {}
    for j in joints:
        present = [d[0] for d in dofs[j] if f"{j}.{d[0]}" in keys]
        series = [{d[0]: s["angles"].get(f"{j}.{d[0]}", zero) for d in dofs[j]} for s in sims]
        angles.update({f"{j}.{nm}": v for nm, v in _blend_joint(dofs[j], present, series, w).items()})
    top = np.argmax(w, axis=1)
    stance = {s: np.choose(top, [sim["stance"][s] for sim in sims]) for s in "LR"}
    turning = np.array([60.0 * c["frequency"] if c["motion"] == "turn" else 0.0 for c in clips])
    spin = w @ turning
    heading = np.concatenate([[0.0], np.cumsum(0.5 * (spin[1:] + spin[:-1])) / fps])
    return {"t": np.arange(n) / float(fps), "phase": phi % 1.0, "angles": angles,
            "yaw": sum(w[:, i] * s["yaw"] for i, s in enumerate(sims)), "trunkYaw": sum(w[:, i] * s["trunkYaw"] for i, s in enumerate(sims)),
            "heading": heading, "stance": stance, "flight": ~(stance["L"] | stance["R"]), "travel": any(s["travel"] for s in sims)}


def simulate_blend(body: Body, clips: list[Mapping[str, Any]], seconds: float, fps: float, rng: Mapping[str, tuple[float, float]],
                   axes: Mapping[str, list] | None = None, spine: list[str] | None = None) -> dict[str, Any]:
    """Two clips cross-faded over `seconds` (smoothstep): `blend_oscillators` → the rest of `simulate`. The clip's motion is
    "<from>_to_<to>" and it carries `blend` { from, to }."""
    spine = list(SPINE if spine is None else spine)
    if len(clips) != 2:
        raise ValueError("A blend is from one clip to another.")
    sim = blend_oscillators(clips, crossfade(max(2, int(round(seconds * fps)))), fps, body.leg, spine, axes)
    got = _run(body, f"{clips[0]['motion']}_to_{clips[1]['motion']}", sim, fps, rng, axes, spine)
    got["clip"]["blend"] = {"from": clips[0]["motion"], "to": clips[1]["motion"]}
    return got


def push_response(body: Body, got: Mapping[str, Any], push: Mapping[str, Any], fps: float, amplitude: float) -> dict[str, Any]:
    """What a push does to the clip `got` (a `simulate` result): the impulse (`push`: frame, impulse N·s, direction degrees, 0 =
    forward, 90 = to the subject's left) adds impulse / mass to the centre of mass's velocity; the capture point ξ = x + ẋ / ω₀
    (ω₀ = √(g / z₀), z₀ the centre of mass's height) says where the body must step. Inside the support polygon nothing is needed
    (`stepRequired` false). Outside, the swing foot (the one the carrying foot leaves) is sent to ξ, clamped to CAPTURE_REACH leg
    lengths of its hip; `scale` is that step against the planned one (amplitude · leg), MIN_STEP_SCALE to MAX_STEP_SCALE. Returns the report
    ({ frame, impulseNs, directionDeg, captureMm, marginMm, stepRequired, ... }) with `scale`, `swing`, `target` for the re-run."""
    i = min(max(int(push["frame"]), 0), len(got["root"]) - 1)
    th = math.radians(float(push.get("direction", 0.0)))
    dv = float(push["impulse"]) / body.mass_kg * 1000.0 * np.array([math.sin(th), math.cos(th)])  # mm/s
    com = got["balance"]["com"]
    xz = com[:, [0, 2]]
    xi = xz[i] + (np.gradient(xz, 1.0 / fps, axis=0)[i] + dv) / math.sqrt(G / max(float(com[i, 1]), 1.0))
    out: dict[str, Any] = {"frame": i, "impulseNs": float(push["impulse"]), "directionDeg": float(push.get("direction", 0.0)),
                           "captureMm": [round(float(x), 1) for x in xi], "stepRequired": False, "recovered": False}
    poly = got["balance"]["polygons"][i]
    if poly is None:
        out["reason"] = "airborne"
        return out
    m = float(margin(poly, xi[None, :])[0])
    out["marginMm"] = round(m, 1)
    if m >= 0.0:
        out.update(recovered=True, reason="the capture point stays inside the support polygon")
        return out
    carry = carrier(got["sim"]["stance"])[i]
    swing = "R" if carry == "L" else "L"
    hip = (got["root"][i] + got["kin"]["feet"][swing]["hip"][i])[[0, 2]]
    reach = CAPTURE_REACH * body.leg
    off = xi - hip
    clamped = float(np.linalg.norm(off)) > reach
    target = hip + off * (reach / np.linalg.norm(off)) if clamped else xi
    step = float(np.linalg.norm(target - got["balance"]["feet"][carry]["ankle"][i][[0, 2]]))
    out.update(stepRequired=True, swing=swing, target=target, reachClamped=bool(clamped),
               targetMm=[round(float(x), 1) for x in target],
               scale=float(np.clip(step / max(float(amplitude) * body.leg, 1.0), MIN_STEP_SCALE, MAX_STEP_SCALE)))
    return out


def simulate(body: Body, motion: str, frequency: float, amplitude: float, seconds: float, fps: float,
             rng: Mapping[str, tuple[float, float]], axes: Mapping[str, list] | None = None,
             spine: list[str] | None = None, fatigue: Fatigue | None = None, push: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The whole pipeline: oscillators → clamp into `rng` → kinematics → root path → balance → clip.
    Returns { clip, limited, angles, balance, kin, root, sim }. The clip also reports `strideTimeS` (a gait's cycle),
    `toeClearanceMm` and, with `fatigue`, its gains (`fatigue`).

    A `push` (frame, impulse N·s, direction degrees) is answered by `push_response`: when the capture point leaves the support
    polygon of a walk, run or turn, the clip is made again with the phase slowed (by up to PUSH_SLOW) and the step lengthened over
    the half cycle after the push (a sin² window), and the clip's `push` reports { ..., stepScale, slow, landingFrame, landingErrorMm,
    recovered (the capture point inside the support polygon of the landing), recoveryS }. An idle clip has no step to take: it
    reports the need and `recovered` false."""
    spine = list(SPINE if spine is None else spine)
    sim = oscillators(motion, frequency, amplitude, seconds, fps, body.leg, spine, fatigue=fatigue)
    got = _run(body, motion, sim, fps, rng, axes, spine)
    fat = fatigue or Fatigue()
    if push is not None:
        rep = push_response(body, got, push, fps, amplitude)
        if rep["stepRequired"] and motion != "idle":
            f_eff = frequency / fat.stride_time_scale
            i = rep["frame"]
            t = np.arange(len(got["root"])) / float(fps)
            u = (t - i / float(fps)) * f_eff / 0.5  # half a cycle: one step
            b = np.where((u >= 0.0) & (u <= 1.0), np.sin(np.pi * np.clip(u, 0.0, 1.0)) ** 2, 0.0)
            sigma = min(1.0, (rep["scale"] - 1.0) / (MAX_STEP_SCALE - 1.0))
            rate = f_eff * (1.0 - PUSH_SLOW * sigma * b)
            phi = np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1])) / fps])
            sim = oscillators(motion, frequency, amplitude * (1.0 + (rep["scale"] - 1.0) * b), seconds, fps, body.leg, spine,
                              phase=phi, fatigue=fatigue)
            got = _run(body, motion, sim, fps, rng, axes, spine)
            swing, target = rep["swing"], rep["target"]
            lands = [a for a, _ in _runs(sim["stance"][swing]) if a > i]
            rep["slow"] = round(float((rate / f_eff).min()), 3)
            rep["stepScale"] = round(rep["scale"], 3)
            if lands:
                a = lands[0]
                err = float(np.linalg.norm(got["balance"]["feet"][swing]["ankle"][a][[0, 2]] - target))
                poly = got["balance"]["polygons"][a]
                rep.update(landingFrame=a, landingErrorMm=round(err, 1), recoveryS=round((a - i) / float(fps), 3),
                           recovered=bool(poly is not None and margin(poly, np.array(rep["captureMm"])[None, :])[0] >= 0.0))
            else:
                rep["reason"] = "the clip ends before the swing foot lands"
        elif rep["stepRequired"]:
            rep["reason"] = "an idle clip has no step to take"
        for k in ("scale", "swing", "target"):
            rep.pop(k, None)
        got["clip"]["push"] = rep
    if motion != "idle":
        got["clip"]["strideTimeS"] = round(fat.stride_time_scale / frequency, 4)
    if fatigue is not None:
        got["clip"]["fatigue"] = fatigue.as_dict()
    return got
