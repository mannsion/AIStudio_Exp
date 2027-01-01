"""Procedural clips of a body inside its derived ranges, dynamically balanced over its planted feet (docs/design.md §8).

Inputs: `skeleton.json` (the build's joint centres and DOFs) and optionally `measurements.json` (its flexibility card gives the
ranges; without it they are derived once, like `plan_pose` does). Params: `plan`, `dials`, `seed` (as `plan_measure`) and `clips`
(1 to 8, one per motion): each { `motion` (walk, run, idle, turn), `frequency` (cycles a second, 0.2 to 3), `amplitude` (walk, run,
turn: step length as a share of leg length, 0.1 to 2; idle: sway in degrees, 0 to 10), `seconds` (0.5 to 120), `fps` (1 to 120) }
and optionally `fatigue` (0 to 1: the gains of `gait.fatigue_gains`) or `fatigueProfile` (the gains themselves, as plan_kinetics
returns them; one of the two), `push` { frame, impulse (N·s, 0 to 500), direction (degrees, 0 forward, 90 left) } (the capture-point
response of `gait.simulate`). `massKg` (20 to 250) sets the body's mass for a push. `blends` (0 to 8): [{ from, to, seconds }], the
motions of two clips of the job, made into one clip that cross-fades from the first to the second in phase space (`gait.simulate_blend`).
Writes `clip.<motion>.json` per clip and `clip.<from>_to_<to>.json` per blend (`aistudio.body-clip/1`, anatomy/plan/gait.py) and
`report.json`. Result: { clips: [{ motion, frames, fps, balanced, minMarginMm, limited, seconds, strideTimeS, toeClearanceMm, push? }],
blends: [{ from, to, frames, fps, balanced, minMarginMm, limited, seconds }] }.
"""

from __future__ import annotations

import json

import numpy as np

from anatomy.job import Job
from anatomy.plan import gait

OP = "plan_motion"
REPORT = "report.json"
MAX_CLIPS = 8


def clip_name(motion: str) -> str:
    return f"clip.{motion}.json"


def blend_name(a: str, b: str) -> str:
    return f"clip.{a}_to_{b}.json"


def _number(params: dict, name: str, lo: float, hi: float) -> float:
    v = params.get(name)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
        raise ValueError(f"{name} must be a number from {lo} to {hi}.")
    return float(v)


def body_of(doc: dict) -> gait.Body:
    """The gait lengths from a build's skeleton.json (joint centres, mm); proportions the skeleton does not hold (foot, hand, head)
    come from Winter's table at the body's stature."""
    c = {j: np.array(v["center"], dtype=float) for j, v in doc["joints"].items() if v.get("center")}
    need = [f"{b}_{s}" for b in ("hip", "knee", "ankle", "glenohumeral", "humeroulnar", "wrist") for s in "LR"]
    missing = [j for j in need if j not in c]
    if missing:
        raise ValueError(f"skeleton.json lacks the joints {', '.join(missing)}.")
    out = gait.Body.standard(float(doc.get("statureMm") or 1750.0))
    mid = 0.5 * (c["hip_L"] + c["hip_R"])
    out.hip_half = abs(c["hip_L"][0] - c["hip_R"][0]) / 2.0
    out.thigh = float(np.linalg.norm(c["knee_L"] - c["hip_L"]))
    out.shank = float(np.linalg.norm(c["ankle_L"] - c["knee_L"]))
    out.ankle_h = float(max(c["ankle_L"][1], 1.0))
    sh = 0.5 * (c["glenohumeral_L"] + c["glenohumeral_R"])
    out.trunk = float(sh[1] - mid[1])
    out.shoulder_half = abs(c["glenohumeral_L"][0] - c["glenohumeral_R"][0]) / 2.0
    out.upper_arm = float(np.linalg.norm(c["humeroulnar_L"] - c["glenohumeral_L"]))
    out.forearm = float(np.linalg.norm(c["wrist_L"] - c["humeroulnar_L"]))
    out.origin = (float(mid[0]), float(mid[1]), float(mid[2]))
    return out


class _AxisEnv:
    def __init__(self, resolved: object = None):
        self._resolved = resolved

    def __getitem__(self, key: str) -> float:
        if self._resolved is not None:
            try:
                return float(self._resolved[key])
            except Exception:
                pass
        return 0.0


def axes_of(doc: dict, joints: list[str], resolved: object = None) -> dict[str, list]:
    """{joint id: [(dof, axis, sign)]} from the skeleton's DOF records; vector axes (expressions) evaluated to numbers."""
    from anatomy.plan import expr

    env = _AxisEnv(resolved)
    out = {}
    for j in joints:
        dofs = []
        for d in doc["joints"][j].get("dofs") or []:
            axis = d["axis"]
            if isinstance(axis, list):
                axis = [float(x) for x in expr.value(axis, env)]
            elif axis not in ("X", "Y", "Z"):
                continue
            dofs.append((d["name"], axis, float(d.get("sign", 1))))
        out[j] = dofs
    return out


def _clip_params(raw: object) -> dict:
    if not isinstance(raw, dict):
        raise ValueError("Each clip is an object of motion, frequency, amplitude, seconds and fps.")
    motion = raw.get("motion")
    if motion not in gait.MOTIONS:
        raise ValueError(f"motion must be one of {', '.join(gait.MOTIONS)}.")
    amp = _number(raw, "amplitude", 0.0, 10.0 if motion == "idle" else 2.0)
    if motion != "idle" and amp < 0.1:
        raise ValueError("amplitude must be from 0.1 to 2 for a gait.")
    out = {"motion": motion, "frequency": _number(raw, "frequency", 0.2, 3.0), "amplitude": amp,
           "seconds": _number(raw, "seconds", 0.5, 120.0), "fps": _number(raw, "fps", 1.0, 120.0)}
    if "fatigue" in raw and "fatigueProfile" in raw:
        raise ValueError("fatigue or fatigueProfile, not both.")
    if "fatigue" in raw:
        out["fatigueGains"] = gait.fatigue_gains(_number(raw, "fatigue", 0.0, 1.0))
    if "fatigueProfile" in raw:
        if not isinstance(raw["fatigueProfile"], dict):
            raise ValueError("fatigueProfile is an object of gains.")
        out["fatigueGains"] = gait.Fatigue.from_dict(raw["fatigueProfile"])
    if "push" in raw:
        pu = raw["push"]
        if not isinstance(pu, dict):
            raise ValueError("push is an object of frame, impulse and direction.")
        frame = _number(pu, "frame", 0.0, 1.0e6)
        if frame != int(frame) or frame >= out["seconds"] * out["fps"]:
            raise ValueError("push frame must be a whole frame of the clip.")
        out["push"] = {"frame": int(frame), "impulse": _number(pu, "impulse", 0.0, 500.0),
                       "direction": _number(pu, "direction", -360.0, 360.0) if "direction" in pu else 0.0}
    return out


def _blend_params(raw: object, motions: set[str]) -> dict:
    if not isinstance(raw, dict):
        raise ValueError("Each blend is an object of from, to and seconds.")
    if raw.get("from") not in motions or raw.get("to") not in motions or raw["from"] == raw["to"]:
        raise ValueError("A blend goes from one motion of the job's clips to another.")
    return {"from": raw["from"], "to": raw["to"], "seconds": _number(raw, "seconds", 0.5, 120.0)}


def run(job: Job) -> dict:
    params = job.params or {}
    raw = params.get("clips")
    if not isinstance(raw, list) or not 1 <= len(raw) <= MAX_CLIPS:
        raise ValueError(f"clips must list 1 to {MAX_CLIPS} clips.")
    clips = [_clip_params(c) for c in raw]
    if len({c["motion"] for c in clips}) != len(clips):
        raise ValueError("Each motion once.")
    raw_blends = params.get("blends", [])
    if not isinstance(raw_blends, list) or len(raw_blends) > MAX_CLIPS:
        raise ValueError(f"blends must list 0 to {MAX_CLIPS} blends.")
    blends = [_blend_params(b, {c["motion"] for c in clips}) for b in raw_blends]
    if len({(b["from"], b["to"]) for b in blends}) != len(blends):
        raise ValueError("Each blend once.")
    mass = _number(params, "massKg", 20.0, 250.0) if "massKg" in params else None
    skeleton = json.loads(job.input("skeleton.json").read_text())
    joints = skeleton["joints"]
    spine = [j for j in gait.SPINE if j in joints and joints[j].get("dofs")]
    wanted = [k for k in gait.joint_keys(spine) if k.rsplit(".", 1)[0] in joints]
    job.progress("ranges", 0, 1)
    card = None
    res = None
    if "measurements.json" in job.inputs:
        flex = json.loads(job.input("measurements.json").read_text()).get("flexibility") or {}
        card = flex.get("dofs") or flex.get("joints")
    from anatomy.plan.resolve import resolve
    from anatomy.plan.schema import load_plan

    plan = load_plan(params.get("plan", "human"))
    res = resolve(plan, params.get("dials"), seed=int(params.get("seed", 0)))
    if card:
        rng = gait.ranges(card)
    else:
        sex = getattr(res, "sex", skeleton.get("sex", "F"))
        cls = (getattr(res, "dials", None) or {}).get("flexibility", "average")
        norm_rows = []
        for k in wanted:
            jid, dname = k.rsplit(".", 1)
            jrec = joints.get(jid) or plan.joints.get(jid) or {}
            for dof in jrec.get("dofs") or []:
                if dof.get("name") != dname:
                    continue
                table = dof.get("trained") if cls != "average" and dof.get("trained") else dof.get("norm")
                pair = (table.get(sex) or table.get("both")) if isinstance(table, dict) else dof.get("range")
                if pair and len(pair) == 2:
                    norm_rows.append({"joint": jid, "dof": dname, "lo": float(pair[0]), "hi": float(pair[1])})
        if len(norm_rows) == len(wanted):
            rng = gait.ranges(norm_rows)
        else:
            from anatomy.ops.plan_measure import body as grow
            from anatomy.plan.pose import _Ranges

            plan, res, skel, bones = grow(params)
            derive = _Ranges(plan, res, skel, None, bones)
            rng = gait.ranges(derive(*k.rsplit(".", 1)) for k in wanted)
    rng = {k: v for k, v in rng.items() if k in wanted}
    body = body_of(skeleton)
    if mass is not None:
        body.mass_kg = mass
    used = sorted({k.rsplit(".", 1)[0] for k in rng})
    axes = axes_of(skeleton, used, res)
    rows, answers = [], []
    for i, c in enumerate(clips):
        job.progress(f"simulate {c['motion']}", i, len(clips))
        got = gait.simulate(body, c["motion"], c["frequency"], c["amplitude"], c["seconds"], c["fps"], rng, axes, spine,
                            c.get("fatigueGains"), c.get("push"))
        doc = got["clip"]
        doc["plan"] = skeleton.get("plan")
        job.output(clip_name(c["motion"])).write_text(json.dumps(doc, separators=(",", ":")))
        margins = [f["margin"] for f in doc["frames"] if f["margin"] is not None]
        rows.append({**{k: v for k, v in c.items() if k != "fatigueGains"}, "frames": doc["frameCount"], "balanced": doc["balanced"], "minMarginMm": doc["minMarginMm"],
                     "flightFrames": int(got["sim"]["flight"].sum()), "limited": got["limited"],
                     "maxPelvisOffsetMm": [round(float(np.abs(got["balance"]["offset"][:, k]).max()), 1) for k in (0, 1)],
                     "marginFrames": len(margins)})
        answers.append({"motion": c["motion"], "frames": doc["frameCount"], "fps": c["fps"], "balanced": doc["balanced"],
                        "minMarginMm": doc["minMarginMm"] or 0.0, "limited": got["limited"], "seconds": doc["seconds"],
                        **{k: doc[k] for k in ("strideTimeS", "toeClearanceMm", "push") if doc.get(k) is not None}})
    mixed = []
    by_motion = {c["motion"]: c for c in clips}
    for i, b in enumerate(blends):
        job.progress(f"blend {b['from']} to {b['to']}", i, len(blends))
        a, z = by_motion[b["from"]], by_motion[b["to"]]
        got = gait.simulate_blend(body, [a, z], b["seconds"], a["fps"], rng, axes, spine)
        doc = got["clip"]
        doc["plan"] = skeleton.get("plan")
        job.output(blend_name(b["from"], b["to"])).write_text(json.dumps(doc, separators=(",", ":")))
        mixed.append({"from": b["from"], "to": b["to"], "frames": doc["frameCount"], "fps": a["fps"], "balanced": doc["balanced"],
                      "minMarginMm": doc["minMarginMm"] or 0.0, "limited": got["limited"], "seconds": doc["seconds"]})
    job.output(REPORT).write_text(json.dumps({"clips": rows, "blends": mixed, "ranges": "flexibility card" if card else "derived",
                                              "unrangedKeys": sorted(set(wanted) - set(rng))}, indent=1))
    return {"clips": answers, "blends": mixed}
