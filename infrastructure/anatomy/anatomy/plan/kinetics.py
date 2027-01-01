"""Kinetics of a clip: what the body's forces must be for the motion `gait.py` made (docs/design.md §10). Newtons, newton-metres and
watts; the kinematics in metres.

- `SEGMENTS`: the segment inertial parameters by sex from de Leva (1996, J Biomech 29: the mass shares and centres of mass; the
  radii of gyration as shares of the segment length): UNVERIFIED, recalled values; the trunk is one segment (mid-hip to neck, centre
  at half, as Winter's), the foot's centre is measured from the heel.
- `pose` and `inverse_dynamics`: the clip's tracks give the posed segments (`gait.kinematics`), smoothed (SMOOTH_S); the Newton-Euler
  chain `newton_euler` (a segment's force and moment at its proximal joint from its acceleration, its angular acceleration about its
  long axis's normal, the loads of its children and the ground) runs from the feet and hands up: joint torques along each joint's
  sagittal DOF (flexion positive as the plan's DOFs read) and the powers τ·ω. The trunk's lumbar torque is the moment the pelvis
  puts on the upper body at the mid-hip point.
- `ground_reaction`: the force Σmᵢ(aᵢ + g) and its centre of pressure from the moments about the floor point (px = M_z / F_y, pz =
  −M_x / F_y); split between the feet by a smoothstep over each double support (`contact_weights`), each foot's pressure point the
  total's nearest point in its footprint. Under a flight phase there is none.
- `passive_torque`: the joint's elastic resistance near its limits, τ = ±k·(exp(c·x) − 1) from PASSIVE_ZONE degrees inside a limit
  (the double-exponential form of Riener and Edrich 1999, one side at a time): UNVERIFIED k, c.
- `muscle_model`, `static_optimisation`, `activation_dynamics`: the muscles of muscles.json as torque generators about the
  sagittal DOFs (moment arm from the centreline's nearest interior point to the joint centre, F_max = PCSA × 35 N/cm² with the PCSA
  taken as the peak cross-section π·r²: UNVERIFIED, force-length and force-velocity of Thelen 2003, whose constants are recalled:
  UNVERIFIED); per frame the activations of least Σa² that give the torque the passive part leaves (bounded least squares); then
  the activation dynamics (first order, 12 ms up, 50 ms down).
- `fatigue`: per joint the three-compartment model (Xia and Frey-Law 2008: active M_A, fatigued M_F, resting M_R, the controller
  C(t) taking the load from rest first) driven by |τ| / the joint's maximum torque, and the work integral ∫max(0, τ·ω)dt;
  `fatigue_profile` turns the end state into the gains `gait.Fatigue` takes, so any clip can be made tired the same way.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

from anatomy.plan import gait

G = 9.81  # m/s²
SMOOTH_S = 0.008  # the kinematics' Gaussian smoothing (s, sigma) before they are differentiated: the clips are rounded to 0.01 mm and 0.001°, so it only tames that; a wider one smears a 0.1 s flight into the stances around it
FLIGHT_N = 0.02  # a vertical force under this share of body weight is no contact
F_MAX_N_CM2 = 35.0  # muscle stress (N/cm²)
THELEN_GAMMA, V_MAX = 0.45, 10.0  # the force-length width; the shortening speed, optimal lengths a second; UNVERIFIED
TAU_ACT, TAU_DEACT = 0.012, 0.050  # s
ARM_NEAR_MM = 80.0  # a strand crosses a joint when its centerline passes this close to the centre; UNVERIFIED
ARM_MIN_MM = 2.0
PASSIVE_K, PASSIVE_C, PASSIVE_ZONE = 2.0, 0.2, 15.0  # N·m; per degree; degrees; UNVERIFIED

# (mass share, centre from the proximal joint as a share of the length, radius of gyration about a transverse axis through the
# centre as a share of the length) by sex; de Leva 1996, UNVERIFIED
SEGMENTS = {
    "male": {"head": (0.0694, 0.4024, 0.315), "trunk": (0.4346, 0.50, 0.40), "upper_arm": (0.0271, 0.5772, 0.285),
             "forearm": (0.0162, 0.4574, 0.276), "hand": (0.0061, 0.79, 0.35), "thigh": (0.1416, 0.4095, 0.329),
             "shank": (0.0433, 0.4459, 0.255), "foot": (0.0137, 0.4415, 0.257)},
    "female": {"head": (0.0668, 0.4106, 0.271), "trunk": (0.4257, 0.50, 0.40), "upper_arm": (0.0255, 0.5754, 0.278),
               "forearm": (0.0138, 0.4559, 0.263), "hand": (0.0056, 0.7474, 0.35), "thigh": (0.1478, 0.3612, 0.369),
               "shank": (0.0481, 0.4416, 0.271), "foot": (0.0129, 0.4014, 0.299)},
}
# the sagittal DOF of every joint the kinetics report: key → (joint instance, dof name, axis sign); the lumbar joint is the sum of
# the spine's flexions
JOINTS = ["hip", "knee", "ankle", "glenohumeral", "humeroulnar"]
# the largest torque a joint holds (N·m) for a 70 kg man; a woman 0.7 of it; scaled by mass; UNVERIFIED round values
TORQUE_MAX = {"hip": 160.0, "knee": 170.0, "ankle": 110.0, "glenohumeral": 80.0, "humeroulnar": 70.0, "lumbar": 250.0}
# Xia and Frey-Law: fatigue rate F and recovery rate R (per s), the controller gain L_D = L_R; UNVERIFIED
FATIGUE_F, FATIGUE_R, FATIGUE_L = 0.0146, 0.0047, 10.0


def smoothing_samples(fps: float) -> float:
    return SMOOTH_S * fps


def derivative(x: np.ndarray, fps: float) -> np.ndarray:
    """dx/dt along the first axis (central differences, one-sided at the ends)."""
    return np.gradient(np.asarray(x, dtype=float), 1.0 / fps, axis=0)


class Segment:
    """One rigid segment: mass (kg), proximal and distal joint points and centre (n, 3) in metres, radius of gyration (share of the
    length) and the joint it hangs from."""

    def __init__(self, name: str, joint: str, mass: float, prox: np.ndarray, dist: np.ndarray, com: np.ndarray, rg: float) -> None:
        self.name, self.joint, self.mass, self.prox, self.dist, self.com, self.rg = name, joint, mass, prox, dist, com, rg


def kinematic_terms(seg: Segment, fps: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(centre acceleration, angular acceleration, inertia about the centre): the angular acceleration u × ü of the long axis u (the
    spin about it left out), the inertia m (r·L)² about a transverse axis."""
    a = derivative(derivative(seg.com, fps), fps)
    d = seg.dist - seg.prox
    length = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
    u = d / length[:, None]
    alpha = np.cross(u, derivative(derivative(u, fps), fps))
    return a, alpha, seg.mass * (seg.rg * length) ** 2


def newton_euler(seg: Segment, fps: float, children: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
                 ground: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The force (n, 3) and moment (n, 3) the parent puts on the segment at its proximal joint. `children`: (force, moment, joint
    point) each child segment received at its own proximal joint; `ground`: (force, point) the floor puts on it. Gravity is −y.
    F_p = m(a + g ŷ) + ΣF_c − F_g; M_p = Iα − (r_p − r_c) × F_p + Σ[(r_j − r_c) × F_c + M_c] − (r_g − r_c) × F_g."""
    a, alpha, inertia = kinematic_terms(seg, fps)
    F = seg.mass * (a + np.array([0.0, G, 0.0]))
    M = inertia[:, None] * alpha
    for fc, mc, rj in children or []:
        F = F + fc
        M = M + np.cross(rj - seg.com, fc) + mc
    if ground is not None:
        fg, rg_ = ground
        F = F - fg
        M = M - np.cross(rg_ - seg.com, fg)
    M = M - np.cross(seg.prox - seg.com, F)
    return F, M


def smoothstep_split(stance_l: np.ndarray, stance_r: np.ndarray) -> np.ndarray:
    """The share of the ground reaction each foot carries (n, 2): 1 and 0 in single support, a smoothstep over every double support
    (the foot about to lift 1 → 0, the landed one 0 → 1; both feet down all along: ½ each), 0 and 0 in flight."""
    n = len(stance_l)
    w = np.zeros((n, 2))
    w[stance_l & ~stance_r, 0] = 1.0
    w[stance_r & ~stance_l, 1] = 1.0
    st = {"L": stance_l, "R": stance_r}
    for a, b in gait._runs(stance_l & stance_r):
        lifts = [s for s in "LR" if b < n and not st[s][b]]
        lands = [s for s in "LR" if a > 0 and not st[s][a - 1]]
        trailing = lifts[0] if lifts else ("R" if lands[0] == "L" else "L") if lands else None
        if trailing is None:
            w[a:b] = 0.5
            continue
        u = gait.smoothstep((np.arange(a, b) - a + 0.5) / (b - a))
        t, other = (0, 1) if trailing == "L" else (1, 0)
        w[a:b, t], w[a:b, other] = 1.0 - u, u
    return w


def _nearest_in(poly: np.ndarray, p: np.ndarray) -> np.ndarray:
    """The point of the convex polygon (m, 2) nearest to p (2,)."""
    if float(gait.margin(poly, p[None, :])[0]) >= 0.0:
        return p
    best, at = math.inf, p
    for k in range(len(poly)):
        a, b = poly[k], poly[(k + 1) % len(poly)]
        e = b - a
        q = a + e * float(np.clip((p - a) @ e / max(float(e @ e), 1e-12), 0.0, 1.0))
        d = float(np.linalg.norm(p - q))
        if d < best:
            best, at = d, q
    return at


def passive_torque(theta_deg: np.ndarray, lo: float, hi: float, k: float = PASSIVE_K, c: float = PASSIVE_C,
                   zone: float = PASSIVE_ZONE) -> np.ndarray:
    """τ = −k(exp(c·x) − 1) with x the degrees past hi − zone (resisting flexion), + k(exp(c·x) − 1) past lo + zone."""
    th = np.asarray(theta_deg, dtype=float)
    return -k * np.expm1(c * np.maximum(th - (hi - zone), 0.0)) + k * np.expm1(c * np.maximum((lo + zone) - th, 0.0))


def pose(clip: Mapping[str, Any], body: gait.Body) -> dict[str, Any]:
    """The clip's posed body in metres: { n, fps, angles (the tracks, degrees), yaw, kin (gait.kinematics), root (n, 3 world mid-hip),
    stance {L, R}, spine [joint ids], foot corners {L, R: (n, 4, 2) world} }."""
    n, fps = int(clip["frameCount"]), float(clip["fps"])
    angles = {k: np.asarray(v, dtype=float) for k, v in clip["tracks"].items()}
    joints = sorted({k.rsplit(".", 1)[0] for k in angles})
    spine = [j for j in joints if (j[:-2] if j.endswith(("_L", "_R")) else j) not in gait.AXES]
    yaw = np.array([f["root"]["rotation"][1] for f in clip["frames"]], dtype=float)
    spin = sum((angles[f"{j}.rotation"] for j in spine if f"{j}.rotation" in angles), np.zeros(n))
    kin = gait.kinematics(body, angles, yaw, yaw + spin, spine)
    root = np.array([f["root"]["translation"] for f in clip["frames"]], dtype=float) + np.array(body.origin)
    stance = {s: np.array([s in f["support"]["feet"] for f in clip["frames"]]) for s in "LR"}
    corners = {s: kin["feet"][s]["corners"] + root[:, None, [0, 2]] for s in "LR"}
    return {"n": n, "fps": fps, "angles": angles, "yaw": yaw, "kin": kin, "root": root, "stance": stance, "spine": spine, "corners": corners}


def segments(p: Mapping[str, Any], body: gait.Body, sex: str) -> dict[str, Segment]:
    """The 15 segments of a posed body (`pose`) in metres, smoothed, by `SEGMENTS[sex]` for the body's mass."""
    if sex not in SEGMENTS:
        raise ValueError("sex must be male or female.")
    table, kin, root, mass = SEGMENTS[sex], p["kin"], p["root"], body.mass_kg
    sig = smoothing_samples(p["fps"])

    def m(x: np.ndarray) -> np.ndarray:  # world metres, smoothed
        return gait._smooth((x + root) / 1000.0, sig)

    out: dict[str, Segment] = {}

    def add(name: str, joint: str, key: str, prox: np.ndarray, dist: np.ndarray, com: np.ndarray | None = None) -> None:
        share, c, rg = table[key]
        P, D = m(prox), m(dist)
        out[name] = Segment(name, joint, share * mass, P, D, P + c * (D - P) if com is None else m(com), rg)

    for s in "LR":
        f = kin["feet"][s]
        add(f"thigh_{s}", f"hip_{s}", "thigh", f["hip"], f["knee"])
        add(f"shank_{s}", f"knee_{s}", "shank", f["knee"], f["ankle"])
        foot_c = f["heel"] + table["foot"][1] * (f["toe"] - f["heel"]) + np.array([0.0, 0.5 * body.ankle_h, 0.0])
        add(f"foot_{s}", f"ankle_{s}", "foot", f["ankle"], f["toe"], foot_c)
        a = kin["arms"][s]
        add(f"upper_arm_{s}", f"glenohumeral_{s}", "upper_arm", a["shoulder"], a["elbow"])
        add(f"forearm_{s}", f"humeroulnar_{s}", "forearm", a["elbow"], a["wrist"])
        add(f"hand_{s}", f"wrist_{s}", "hand", a["wrist"], a["hand"])
    zero = np.zeros_like(kin["neck"])
    add("trunk", "lumbar", "trunk", zero, kin["neck"])
    add("head", "neck", "head", kin["neck"], kin["headTop"])
    return out


def ground_reaction(segs: Mapping[str, Segment], p: Mapping[str, Any], fps: float, body_weight: float) -> dict[str, Any]:
    """The floor's force and pressure point from the whole body: F = Σmᵢ(aᵢ + g ŷ), the moment about the world origin
    Σ[cᵢ × mᵢ(aᵢ + g ŷ) + Iᵢαᵢ]; the pressure point (px, pz) = (M_z, −M_x) / F_y on the floor (y = 0). Returns { force (n, 3), cop (n, 2,
    NaN in flight), weights (n, 2: L, R), foot {L, R: force (n, 3)}, copFoot {L, R: (n, 2) NaN when the foot carries nothing}, contact
    (n,) }."""
    n = p["n"]
    F, M = np.zeros((n, 3)), np.zeros((n, 3))
    for seg in segs.values():
        a, alpha, inertia = kinematic_terms(seg, fps)
        f = seg.mass * (a + np.array([0.0, G, 0.0]))
        F += f
        M += np.cross(seg.com, f) + inertia[:, None] * alpha
    contact = F[:, 1] > FLIGHT_N * body_weight
    fy = np.where(contact, F[:, 1], 1.0)
    cop = np.where(contact[:, None], np.stack([M[:, 2] / fy, -M[:, 0] / fy], axis=1), np.nan)
    w = smoothstep_split(p["stance"]["L"], p["stance"]["R"]) * contact[:, None]
    out: dict[str, Any] = {"force": np.where(contact[:, None], F, 0.0), "cop": cop, "weights": w, "contact": contact, "foot": {}, "copFoot": {}}
    for k, s in enumerate("LR"):
        out["foot"][s] = w[:, k:k + 1] * out["force"]
        pts = np.full((n, 2), np.nan)
        for i in np.flatnonzero(w[:, k] > 0):
            pts[i] = _nearest_in(gait.hull(p["corners"][s][i]) / 1000.0, cop[i]) if p["stance"][s][i] else cop[i]
        out["copFoot"][s] = pts
    return out


def inverse_dynamics(p: Mapping[str, Any], segs: Mapping[str, Segment], grf: Mapping[str, Any], fps: float) -> dict[str, np.ndarray]:
    """The torque (n,) along each reported joint's sagittal DOF, N·m, in the heading frame: "<hip|knee|ankle|glenohumeral|humeroulnar>_<L|R>"
    and "lumbar". The legs run from the foot (ground load at the foot's pressure point, floor level) up; the arms from the hand; the
    trunk takes the head and the arms."""
    n, yaw = p["n"], p["yaw"]
    floor = np.zeros((n, 3))
    out: dict[str, np.ndarray] = {}
    wrench: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def sagittal(joint: str, M: np.ndarray, sign: float) -> None:
        out[joint] = sign * gait._yaw(M, -yaw)[:, 0]

    for s in "LR":
        cop = grf["copFoot"][s]
        pt = np.nan_to_num(np.stack([cop[:, 0], floor[:, 1], cop[:, 1]], axis=1))
        wrench[f"foot_{s}"] = newton_euler(segs[f"foot_{s}"], fps, None, (grf["foot"][s], pt))
        wrench[f"shank_{s}"] = newton_euler(segs[f"shank_{s}"], fps, [(*wrench[f"foot_{s}"], segs[f"foot_{s}"].prox)])
        wrench[f"thigh_{s}"] = newton_euler(segs[f"thigh_{s}"], fps, [(*wrench[f"shank_{s}"], segs[f"shank_{s}"].prox)])
        wrench[f"hand_{s}"] = newton_euler(segs[f"hand_{s}"], fps)
        wrench[f"forearm_{s}"] = newton_euler(segs[f"forearm_{s}"], fps, [(*wrench[f"hand_{s}"], segs[f"hand_{s}"].prox)])
        wrench[f"upper_arm_{s}"] = newton_euler(segs[f"upper_arm_{s}"], fps, [(*wrench[f"forearm_{s}"], segs[f"forearm_{s}"].prox)])
        for seg_name, base in (("thigh", "hip"), ("shank", "knee"), ("foot", "ankle"), ("upper_arm", "glenohumeral"), ("forearm", "humeroulnar")):
            sagittal(f"{base}_{s}", wrench[f"{seg_name}_{s}"][1], gait.AXES[base][0][2])
    wrench["head"] = newton_euler(segs["head"], fps)
    kids = [(*wrench["head"], segs["head"].prox)] + [(*wrench[f"upper_arm_{s}"], segs[f"upper_arm_{s}"].prox) for s in "LR"]
    sagittal("lumbar", newton_euler(segs["trunk"], fps, kids)[1], gait.SPINE_AXES[0][2])
    return out


def joint_motion(p: Mapping[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """(angle degrees, angular speed rad/s) of every reported joint's sagittal DOF; the lumbar joint is the spine's flexions summed (rest while the clip holds the spine only still or turning)."""
    ang: dict[str, np.ndarray] = {}
    for s in "LR":
        for base in JOINTS:
            key = f"{base}_{s}.{gait.AXES[base][0][0]}"
            if key in p["angles"]:
                ang[f"{base}_{s}"] = p["angles"][key]
    if p["spine"]:
        ang["lumbar"] = sum((p["angles"][f"{j}.flexion"] for j in p["spine"] if f"{j}.flexion" in p["angles"]), np.zeros(p["n"]))
    sig = smoothing_samples(p["fps"])
    spd = {j: derivative(gait._smooth(np.radians(a), sig), p["fps"]) for j, a in ang.items()}
    return ang, spd


def muscle_model(doc: Mapping[str, Any], skeleton: Mapping[str, Any], joints: list[str]) -> dict[str, Any]:
    """The strands of muscles.json that cross the sagittal joints `joints` as torque generators: { ids ["<muscle>.<head>#<strand>"],
    fmax (m,) N, rest (m,) mm, arm (J, m) mm: moment arm about each joint's sagittal DOF direction (positive = the strand flexes
    it) }. A strand crosses a joint when its centerline's nearest interior point is within ARM_NEAR_MM of the joint centre; the arm
    is −û·((p − c) × t̂) with t̂ the strand's direction there pointing away from the body's root (down for the limbs, up for the trunk)
    and û the DOF direction; a strand with no arm over ARM_MIN_MM anywhere is left out."""
    centres, dirs, down = {}, {}, {}
    for j in joints:
        base = j[:-2] if j.endswith(("_L", "_R")) else j
        c = (skeleton["joints"].get(j) or skeleton["joints"].get("lumbosacral" if j == "lumbar" else j) or {}).get("center")
        if c is None and j == "lumbar":
            hips = [skeleton["joints"][h]["center"] for h in ("hip_L", "hip_R") if h in skeleton["joints"]]
            c = np.mean(hips, axis=0) if hips else None
        if c is None:
            continue
        sign = gait.SPINE_AXES[0][2] if j == "lumbar" else gait.AXES[base][0][2]
        centres[j], dirs[j], down[j] = np.array(c, dtype=float), np.array([sign, 0.0, 0.0]), -1.0 if j != "lumbar" else 1.0
    ids, fmax, rest, arms = [], [], [], []
    for m in doc.get("muscles", []):
        for k, s in enumerate(m.get("strands", [])):
            P = np.array(s["points"], dtype=float)
            if len(P) < 3:
                continue
            row = np.zeros(len(joints))
            for q, j in enumerate(joints):
                if j not in centres:
                    continue
                d = np.linalg.norm(P - centres[j], axis=1)
                i = int(np.argmin(d[1:-1])) + 1
                if d[i] > ARM_NEAR_MM:
                    continue
                t = P[i + 1] - P[i - 1]
                t = t / max(float(np.linalg.norm(t)), 1e-9)
                if t[1] * down[j] < 0.0:
                    t = -t
                r = -float(dirs[j] @ np.cross(P[i] - centres[j], t))
                row[q] = r if abs(r) >= ARM_MIN_MM else 0.0
            if not row.any():
                continue
            area_cm2 = math.pi * (max(s["radiusMm"]) / 10.0) ** 2
            ids.append(f"{m['id']}.{s.get('head', '')}#{k}")
            fmax.append(area_cm2 * F_MAX_N_CM2)
            rest.append(float(s.get("restLengthMm") or np.linalg.norm(np.diff(P, axis=0), axis=1).sum()))
            arms.append(row)
    return {"ids": ids, "fmax": np.array(fmax), "rest": np.array(rest), "arm": np.array(arms).reshape(len(ids), len(joints)).T}


def force_length(l_norm: np.ndarray) -> np.ndarray:
    """Thelen 2003 active force-length: exp(−(l − 1)² / γ)."""
    return np.exp(-((np.asarray(l_norm, dtype=float) - 1.0) ** 2) / THELEN_GAMMA)


def force_velocity(v_norm: np.ndarray) -> np.ndarray:
    """Thelen 2003 force-velocity of the normalised fibre speed (negative shortening): 0.1433 / (0.1074 + exp(−1.409 sinh(3.2v + 1.6)))."""
    v = np.clip(np.asarray(v_norm, dtype=float), -1.0, 1.0)
    return 0.1433 / (0.1074 + np.exp(-1.409 * np.sinh(3.2 * v + 1.6)))


def capacity(model: Mapping[str, Any], theta_rad: np.ndarray, fps: float) -> np.ndarray:
    """The torque per unit activation (J, m, n) each muscle gives about each joint per frame: arm × F_max × f_L × f_V, the length l
    = (rest − Σ arm·θ) / rest and its rate from the joint angles `theta_rad` (J, n)."""
    arm, rest, fmax = model["arm"], model["rest"], model["fmax"]
    length = (rest[:, None] - arm.T @ theta_rad) / rest[:, None]  # (m, n)
    speed = derivative(length.T, fps).T / V_MAX
    gain = fmax[:, None] * force_length(np.clip(length, 0.3, 1.8)) * force_velocity(speed)  # (m, n)
    return (arm / 1000.0)[:, :, None] * gain[None, :, :]


def static_optimisation(A: np.ndarray, b: np.ndarray, weight: float = 1.0e3) -> tuple[np.ndarray, np.ndarray]:
    """The activations a in [0, 1] of least Σa² with A a = b (A: (J, m) N·m per unit activation, b: (J,) N·m): bounded least
    squares of [weight·A; I] a = [weight·b; 0]. Returns (a, residual A a − b)."""
    from scipy.optimize import lsq_linear

    m = A.shape[1]
    if m == 0:
        return np.zeros(0), -np.asarray(b, dtype=float)
    res = lsq_linear(np.vstack([weight * A, np.eye(m)]), np.concatenate([weight * np.asarray(b, dtype=float), np.zeros(m)]),
                     bounds=(0.0, 1.0), method="bvls")
    return res.x, A @ res.x - b


def activation_dynamics(u: np.ndarray, fps: float, a0: np.ndarray | float = 0.0, step: float = 0.001) -> np.ndarray:
    """The activation (n, m) that excitations `u` (n, m, held over each frame) produce: da/dt = (u − a) / τ with τ = TAU_ACT rising,
    TAU_DEACT falling, integrated exactly in steps of `step` seconds."""
    u = np.asarray(u, dtype=float)
    a = np.broadcast_to(np.asarray(a0, dtype=float), u.shape[1:]).copy()
    out = np.zeros_like(u)
    sub = max(1, int(round(1.0 / fps / step)))
    h = 1.0 / fps / sub
    for i in range(len(u)):
        for _ in range(sub):
            tau = np.where(u[i] > a, TAU_ACT, TAU_DEACT)
            a = a + (u[i] - a) * (1.0 - np.exp(-h / tau))
        out[i] = a
    return out


def fatigue_state(load: np.ndarray, fps: float, f: float = FATIGUE_F, r: float = FATIGUE_R, ld: float = FATIGUE_L) -> np.ndarray:
    """Xia and Frey-Law's compartments (n, 3: M_A, M_F, M_R; shares of the joint's maximum, starting rested [0, 0, 1]) under the
    target load TL = `load` (n,) in [0, 1]. dM_R/dt = −C + R M_F, dM_A/dt = C − F M_A, dM_F/dt = F M_A − R M_F, the controller C
    = L_D (TL − M_A) when M_A < TL and the resting pool covers it (M_R > TL − M_A), L_D M_R when it does not, and L_R (TL − M_A) when M_A > TL
    (the active pool lets go)."""
    n = len(load)
    out = np.zeros((n, 3))
    ma, mf, mr = 0.0, 0.0, 1.0
    sub = 4
    h = 1.0 / fps / sub
    for i in range(n):
        tl = float(np.clip(load[i], 0.0, 1.0))
        for _ in range(sub):
            gap = tl - ma
            c = ld * gap if gap < 0.0 else (ld * gap if mr > gap else ld * mr)
            ma, mf, mr = ma + h * (c - f * ma), mf + h * (f * ma - r * mf), mr + h * (-c + r * mf)
        out[i] = (ma, mf, mr)
    return out


def work(torque: np.ndarray, speed: np.ndarray, fps: float) -> np.ndarray:
    """The cumulative positive work ∫max(0, τ·ω)dt (J)."""
    return np.cumsum(np.maximum(torque * speed, 0.0)) / fps


def torque_max(joint: str, mass_kg: float, sex: str) -> float:
    base = joint[:-2] if joint.endswith(("_L", "_R")) else joint
    return TORQUE_MAX[base] * (mass_kg / 70.0) * (0.7 if sex == "female" else 1.0)


def fatigue_profile(end: Mapping[str, float]) -> gait.Fatigue:
    """The gains of a clip's fatigue at its end (`end`: fatigued share M_F per joint): each gain follows the joints that cause it
    (the lumbar flexion the lumbar joint, the hip adduction the hips, the swing knee the knees, the toe's lift the ankles and hips,
    the stride time the legs' mean); the result is a `gait.Fatigue` any clip takes."""
    def lv(*names: str) -> float:
        vals = [end[j] for j in names if j in end]
        return float(np.mean(vals)) if vals else 0.0

    legs = lv("hip_L", "hip_R", "knee_L", "knee_R", "ankle_L", "ankle_R")
    return gait.fatigue_gains({"lumbarFlexionDeg": lv("lumbar"), "hipAdductionScale": lv("hip_L", "hip_R"),
                               "swingKneeScale": lv("knee_L", "knee_R"), "strideTimeScale": legs,
                               "toeClearanceScale": lv("ankle_L", "ankle_R", "hip_L", "hip_R")})


def analyse(clip: Mapping[str, Any], body: gait.Body, sex: str, skeleton: Mapping[str, Any] | None = None,
            muscles: Mapping[str, Any] | None = None, rng: Mapping[str, tuple[float, float]] | None = None) -> dict[str, Any]:
    """Everything: the per-frame kinetics of a clip as arrays and, as `doc`, `aistudio.body-kinetics/1`. `muscles` (muscles.json) with
    `skeleton` adds the muscle activations; `rng` ({joint key: (lo, hi)}) the passive torques."""
    p = pose(clip, body)
    n, fps = p["n"], p["fps"]
    weight = body.mass_kg * G
    segs = segments(p, body, sex)
    grf = ground_reaction(segs, p, fps, weight)
    tau = inverse_dynamics(p, segs, grf, fps)
    ang, spd = joint_motion(p)
    names = [j for j in tau if j in ang]
    power = {j: tau[j] * spd[j] for j in names}
    passive = {}
    for j in names:
        key = f"{j}.{gait.AXES[j[:-2]][0][0]}" if j != "lumbar" else None
        lim = (rng or {}).get(key) if key else None
        passive[j] = passive_torque(ang[j], *lim) if lim else np.zeros(n)
    acts, ids = None, []
    if muscles is not None and skeleton is not None:
        model = muscle_model(muscles, skeleton, names)
        ids = model["ids"]
        if ids:
            cap = capacity(model, np.array([np.radians(ang[j]) for j in names]), fps)  # (J, m, n)
            u = np.zeros((n, len(ids)))
            for i in range(n):
                u[i], _ = static_optimisation(cap[:, :, i], np.array([tau[j][i] - passive[j][i] for j in names]))
            acts = activation_dynamics(u, fps)
    fat = {}
    for j in names:
        top = torque_max(j, body.mass_kg, sex)
        fat[j] = {"state": fatigue_state(np.abs(tau[j]) / top, fps), "work": work(tau[j], spd[j], fps)}
    end = {j: float(v["state"][-1, 1]) for j, v in fat.items()}
    frames = []
    for i in range(n):
        frames.append({
            "t": clip["frames"][i]["t"],
            "torques": {j: round(float(tau[j][i]), 3) for j in names},
            "passive": {j: round(float(passive[j][i]), 3) for j in names},
            "powers": {j: round(float(power[j][i]), 3) for j in names},
            "grf": {s: [round(float(x), 2) for x in grf["foot"][s][i]] for s in "LR"},
            "grfTotal": [round(float(x), 2) for x in grf["force"][i]],
            "cop": None if not grf["contact"][i] else [round(float(x) * 1000.0, 1) for x in grf["cop"][i]],
            "copFoot": {s: None if math.isnan(grf["copFoot"][s][i][0]) else [round(float(x) * 1000.0, 1) for x in grf["copFoot"][s][i]] for s in "LR"},
            "contacts": {s: bool(grf["weights"][i, k] > 0) for k, s in enumerate("LR")},
            "activations": [] if acts is None else [round(float(x), 4) for x in acts[i]],
            "fatigue": {j: {"active": round(float(fat[j]["state"][i, 0]), 5), "fatigued": round(float(fat[j]["state"][i, 1]), 5),
                            "resting": round(float(fat[j]["state"][i, 2]), 5), "workJ": round(float(fat[j]["work"][i]), 3)} for j in names},
        })
    profile = fatigue_profile(end)
    doc = {"schema": "aistudio.body-kinetics/1", "fps": fps, "frameCount": n, "motion": clip.get("motion"), "sex": sex, "massKg": body.mass_kg,
           "units": "N, N·m, W, J; the pressure points in mm (the anatomy frame, x and z); torques along the sagittal DOF, flexion positive",
           "joints": names, "muscles": ids, "fatigueProfile": profile.as_dict(), "frames": frames}
    return {"doc": doc, "torque": tau, "power": power, "grf": grf, "passive": passive, "activations": acts, "fatigueEnd": end,
            "fatigueProfile": profile, "pose": p, "segments": segs}


def summary(a: Mapping[str, Any], body: gait.Body) -> dict[str, Any]:
    """Peak torques per joint (N·m, absolute), the vertical ground reaction over body weight (peak and mean over the contact
    frames), the muscles' peak activation, the fatigued share per joint at the end and the profile it gives."""
    weight = body.mass_kg * G
    fy = a["grf"]["force"][:, 1][a["grf"]["contact"]] / weight
    return {"peakTorqueNm": {j: round(float(np.abs(t).max()), 2) for j, t in a["torque"].items() if j in a["power"]},
            "grfBodyWeight": {"peak": round(float(fy.max()), 3) if fy.size else 0.0, "mean": round(float(fy.mean()), 3) if fy.size else 0.0},
            "peakActivation": None if a["activations"] is None or a["activations"].size == 0 else round(float(a["activations"].max()), 3),
            "fatigueEnd": {j: round(v, 5) for j, v in a["fatigueEnd"].items()},
            "fatigueProfile": a["fatigueProfile"].as_dict()}
