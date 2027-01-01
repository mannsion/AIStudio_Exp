"""Poses solved under a body's derived ranges, the flexibility questions, and the card's standard tests (docs/design.md §8,
spec/joints.md §4, §6, §8).

`solve_pose(plan, res, target, card=None)` takes a pose (an object {joint instance: {dof: value}}, a record {"joints": …} or
the id of a plan `poses` record) or a question id, and projects it onto the box of derived ranges (anatomy/plan/rom.py):
each targeted DOF is clamped to [lo, hi] of its range, so the reached pose is the nearest reachable one in ‖q − q_target‖².
The binding limiter is the clamped DOF that fell furthest short, named by the structure that ended its range; a question
whose goal is met (a 180° split, fingertips on the floor) has none. Ranges come from the card's rows when one is given,
else they are derived on demand.

Coupling rules in joint records (`coupling`: [{"joint": <base id>, "dof": <name>, "from": <this joint's DOF>, "ratio": r}
or "rhythm": k for driven = driver / k, and "past": a counting only the driver's degrees past a], the scapulohumeral and
lumbo-pelvic rhythms) are applied to the solved pose for DOFs the target does
not set, clamped to their ranges; any other rule is not interpreted and is listed under `skipped`.

Questions (the human plan's joint ids): `middle_split` (both hips abduct toward 90°: total), `front_split_left`/`_right`
(front hip flexes toward 180°, the rear extends by what is left: angle between the legs), `touch_toes` (both hips and every
lumbar joint flex to their limit, knees straight, arms hanging: trunk flexion and the fingertip-to-floor distance with the
legs re-planted upright), `arm_overhead_left`/`_right` (glenohumeral flexion toward 180°: the humerus' elevation measured in
the posed skeleton), `backbend` (every lumbar joint extends to its limit: the sum), `sit_cross_legged` (hips flexed 90,
abducted 40, externally rotated 50, knees flexed 140).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Callable

import torch

from . import frames
from .resolve import Resolved
from .rom import Rom
from .schema import Plan, PlanError
from .skeleton import Skeleton, build_skeleton, coupled_part

Tensor = torch.Tensor
LUMBAR = ("l1", "l2", "l3", "l4", "l5")
TIPS = re.compile(r"finger[2-5]_distal")


def pose_joints(plan: Plan, target: Any) -> dict[str, dict[str, float]]:
    """A target as {joint instance: {dof: value}}: a plan pose id, a pose record or the mapping itself."""
    if isinstance(target, str):
        rec = plan.kind("poses").get(target)
        if rec is None:
            raise PlanError(f"No pose or question {target!r}.")
        target = rec
    if not isinstance(target, dict):
        raise PlanError("A pose is {joint: {dof: value}} or a pose record with `joints`.")
    joints = target.get("joints", target) if "joints" in target and isinstance(target.get("joints"), dict) else target
    out: dict[str, dict[str, float]] = {}
    for jid, dofs in joints.items():
        if not isinstance(dofs, dict):
            raise PlanError(f"Pose joint {jid!r}: give {{dof: value}}.")
        out[jid] = {k: float(v) for k, v in dofs.items()}
    return out


def posed_skeleton(plan: Plan, res: Resolved, skel: Skeleton, pose: dict[str, dict[str, float]]) -> Skeleton:
    """The body rebuilt in a pose, with the reference skeleton's generated landmarks."""
    posed = build_skeleton(plan, res, pose)
    posed.landmarks = skel.landmarks
    return posed


def _child(skel: Skeleton, joint: str) -> str:
    for b, j in skel.parent_joint.items():
        if j == joint:
            return b
    raise PlanError(f"No joint instance {joint!r}.")


def fingertip_floor(plan: Plan, posed: Skeleton) -> float:
    """Height (mm) of the lowest fingertip point above the floor with the left leg turned back upright (the body pivots
    about the planted legs, as in a standing toe touch). Points: every landmark of the finger 2–5 distal phalanges and
    their origins."""
    tips = [b for b, r in plan.bones.items() if TIPS.fullmatch(r["base"]) and b in posed.bones]
    if not tips:
        raise PlanError("touch_toes needs the distal finger phalanges (finger2..5_distal).")
    femur = _child(posed, "hip_L")
    G = posed.rest[femur] @ frames.inverse(posed.bones[femur])
    pts = []
    for b in tips:
        pts.append(posed.bones[b][:3, 3])
        pts += [posed.landmark(f"{b}.{n}") for n in posed.landmarks.get(b, {})]
    return float(frames.apply(G, torch.stack(pts))[:, 1].min())


def arm_elevation(posed: Skeleton, joint: str) -> float:
    """The humerus' elevation in the sagittal plane (degrees: 0 hanging, 90 forward, 180 overhead, past 180 behind)."""
    v = -posed.bones[_child(posed, joint)][:3, 1]
    e = math.degrees(math.atan2(float(v[2]), float(-v[1])))
    return e + 360.0 if e < -90.0 else e


class _Ranges:
    """DOF ranges from a card's rows, derived on demand (rom.Rom) for any the card lacks."""

    def __init__(self, plan: Plan, res: Resolved, skel: Skeleton, card: dict[str, Any] | None, bones):
        self.plan, self.res, self.skel, self.bones = plan, res, skel, bones
        self.rows = {(r["joint"], r["dof"]): r for r in (card or {}).get("dofs", [])}
        self.rom: Rom | None = None

    def __call__(self, joint: str, dof: str) -> dict[str, Any]:
        if (joint, dof) in self.rows:
            return self.rows[(joint, dof)]
        if joint not in self.plan.joints or dof not in {d["name"] for d in self.plan.joints[joint].get("dofs") or []}:
            raise PlanError(f"The plan has no joint {joint!r} with DOF {dof!r}.")
        if self.rom is None:
            if self.bones is None:
                from .bones import make_bones

                self.bones = make_bones(self.plan, self.res, self.skel)
            self.rom = Rom(self.plan, self.res, self.skel, self.bones)
        self.rows[(joint, dof)] = self.rom.dof_range(joint, dof)
        return self.rows[(joint, dof)]

    def warnings(self) -> list[str]:
        return self.rom.warnings if self.rom else []


@dataclass
class Question:
    targets: Callable[[Plan, _Ranges], dict[str, dict[str, float]]]
    measure: Callable[[dict[str, dict[str, float]], Callable[[], Skeleton]], tuple[float | None, dict[str, Any]]]
    done: Callable[[float | None, dict[str, Any]], bool] = lambda angle, extra: False
    follow: Callable[[dict[str, dict[str, float]]], dict[str, dict[str, float]]] | None = None


def _lumbar(plan: Plan) -> list[str]:
    out = sorted(j for j, r in plan.joints.items() if r.get("child") in LUMBAR and r.get("dofs"))
    if not out:
        raise PlanError("The plan has no lumbar joints (children l1..l5).")
    return out


def _front(front: str, rear: str) -> Question:
    def targets(plan, rng):
        f = min(rng(front, "flexion")["hi"], 180.0)
        return {front: {"flexion": 180.0}, rear: {"flexion": -(180.0 - f)}}

    return Question(targets, lambda r, posed: (r[front]["flexion"] - r[rear]["flexion"], {}),
                    done=lambda a, x: a >= 180.0 - 1e-6)


def _overhead(joint: str) -> Question:
    return Question(lambda plan, rng: {joint: {"flexion": 180.0}},
                    lambda r, posed: (arm_elevation(posed(), joint), {}))


def _trunk(r: dict[str, dict[str, float]]) -> float:
    return r["hip_L"]["flexion"] + sum(v["flexion"] for j, v in r.items() if not j.startswith("hip_"))


def _touch_targets(plan, rng):
    t = {"hip_L": {"flexion": 180.0}, "hip_R": {"flexion": 180.0}}
    for j in _lumbar(plan):
        t[j] = {"flexion": 90.0}
    return t


QUESTIONS: dict[str, Question] = {
    "middle_split": Question(lambda plan, rng: {"hip_L": {"abduction": 90.0}, "hip_R": {"abduction": 90.0}},
                             lambda r, posed: (r["hip_L"]["abduction"] + r["hip_R"]["abduction"], {}),
                             done=lambda a, x: a >= 180.0 - 1e-6),
    "front_split_left": _front("hip_L", "hip_R"),
    "front_split_right": _front("hip_R", "hip_L"),
    "touch_toes": Question(_touch_targets, lambda r, posed: (_trunk(r), {"fingertip_floor_mm": fingertip_floor(posed().plan, posed())}),
                           done=lambda a, x: x.get("fingertip_floor_mm") is not None and x["fingertip_floor_mm"] <= 0.0,
                           follow=lambda r: {g: {"flexion": _trunk(r)} for g in ("glenohumeral_L", "glenohumeral_R")}),
    "arm_overhead_left": _overhead("glenohumeral_L"),
    "arm_overhead_right": _overhead("glenohumeral_R"),
    "backbend": Question(lambda plan, rng: {j: {"flexion": -90.0} for j in _lumbar(plan)},
                         lambda r, posed: (-sum(v["flexion"] for v in r.values()), {})),
    "sit_cross_legged": Question(lambda plan, rng: {**{h: {"flexion": 90.0, "abduction": 40.0, "rotation": -50.0} for h in ("hip_L", "hip_R")},
                                                    **{k: {"flexion": 140.0} for k in ("knee_L", "knee_R")}},
                                 lambda r, posed: (None, {})),
}


def _couple(plan: Plan, rng: _Ranges, pose: dict[str, dict[str, float]], explicit: dict[str, dict[str, float]]) -> list[dict]:
    """Applies the interpretable coupling rules of the posed joints; returns the rules left out."""
    skipped = []
    summed: dict[tuple[str, str], float] = {}  # a driven DOF several drivers turn takes the sum of their parts
    for jid in list(pose):
        j = plan.joints.get(jid) or {}
        for rule in j.get("coupling") or []:
            ok = isinstance(rule, dict) and {"joint", "dof", "from"} <= set(rule) and ("ratio" in rule or "rhythm" in rule)
            side = j.get("side")
            inst = (f"{rule['joint']}_{side}" if side and f"{rule['joint']}_{side}" in plan.joints else rule["joint"]) if ok else None
            if not ok or inst not in plan.joints:
                skipped.append({"joint": jid, "rule": rule})
                continue
            if rule["dof"] in explicit.get(inst, {}):
                continue
            v = coupled_part(rule, float(pose[jid].get(rule["from"], 0.0)))
            key = (inst, rule["dof"])
            summed[key] = summed.get(key, 0.0) + v
            row = rng(inst, rule["dof"])
            pose.setdefault(inst, {})[rule["dof"]] = min(max(summed[key], row["lo"]), row["hi"])
    return skipped


def solve_pose(plan: Plan, res: Resolved, target: Any, card: dict[str, Any] | None = None, *,
               skel: Skeleton | None = None, bones: dict[str, Any] | None = None) -> dict[str, Any]:
    """{pose, reached, limiter, angleDeg, skipped, …}: the reachable pose nearest a target pose or a question's goal."""
    skel = skel or build_skeleton(plan, res)
    rng = _Ranges(plan, res, skel, card, bones)
    question = QUESTIONS.get(target) if isinstance(target, str) else None
    targets = question.targets(plan, rng) if question else pose_joints(plan, target)
    reached: dict[str, dict[str, float]] = {}
    clamps = []
    for jid, dofs in targets.items():
        for dof, v in dofs.items():
            row = rng(jid, dof)
            r = min(max(v, row["lo"]), row["hi"])
            reached.setdefault(jid, {})[dof] = r
            if r != v:
                clamps.append({"joint": jid, "dof": dof, "name": row["limiter_hi" if v > row["hi"] else "limiter_lo"],
                               "targetDeg": v, "reachedDeg": r})
    pose = {j: dict(d) for j, d in reached.items()}
    if question and question.follow:
        for jid, dofs in question.follow(reached).items():
            for dof, v in dofs.items():
                if jid in plan.joints:
                    row = rng(jid, dof)
                    pose.setdefault(jid, {})[dof] = min(max(v, row["lo"]), row["hi"])
    skipped = _couple(plan, rng, pose, targets)
    cache: dict[str, Skeleton] = {}

    def posed() -> Skeleton:
        if "s" not in cache:
            missing = [b for b, r in plan.bones.items() if TIPS.fullmatch(r["base"]) and b not in skel.landmarks]
            if missing and question is QUESTIONS["touch_toes"]:
                from .bones import make_bones

                make_bones(plan, res, skel, only=missing)
            cache["s"] = posed_skeleton(plan, res, skel, pose)
        return cache["s"]

    angle, extra = question.measure(reached, posed) if question else (None, {})
    limiter = None
    if clamps and not (question and question.done(angle, extra)):
        limiter = max(clamps, key=lambda c: abs(c["targetDeg"] - c["reachedDeg"]))
    out = {"target": target if isinstance(target, str) else "pose", "pose": pose, "reached": reached, "limiter": limiter,
           "angleDeg": angle, "skipped": skipped, **extra}
    if not question:
        out["shortDeg"] = abs(limiter["targetDeg"] - limiter["reachedDeg"]) if limiter else 0.0
    if rng.warnings():
        out["warnings"] = rng.warnings()
    return out


SRC = "spec/joints.md §4 (recalled, awaiting verification)"
TESTS = (
    # id, label, question or (joint, dof, end), target, unit, average
    ("middle_split", "Middle split", "middle_split", 180.0, "deg", "80–100° total abduction"),
    ("front_split", "Front split", "front_split_left", 180.0, "deg", "front flexion ≈ 90°, rear extension 10–15°"),
    ("straight_leg_raise", "Straight-leg raise", ("hip_L", "flexion", "hi"), 120.0, "deg", "70–90°"),
    ("toe_touch", "Toe touch", "touch_toes", 0.0, "mm", "fingertips near the toes"),
    ("shoulder_overhead", "Overhead shoulder flexion", "arm_overhead_left", 200.0, "deg", "170–180°"),
    ("backbend", "Backbend (lumbar extension)", "backbend", 60.0, "deg", "25–35°"),
    ("turnout", "Hip external rotation (turnout)", ("hip_L", "rotation", "lo"), 70.0, "deg", "45–50°"),
)


def standard_tests(plan: Plan, res: Resolved, card: dict[str, Any], skel: Skeleton) -> list[dict[str, Any]]:
    """The flexibility card's tests against the trained targets of spec/joints.md §4, each with its limiter."""
    rows = {(r["joint"], r["dof"]): r for r in card.get("dofs", [])}
    out = []
    for tid, label, how, target, unit, average in TESTS:
        row: dict[str, Any] = {"id": tid, "label": label, "target": target, "unit": unit, "average": average, "src": SRC}
        try:
            if isinstance(how, tuple):
                joint, dof, end = how
                r = rows.get((joint, dof))
                if r is None:
                    raise PlanError(f"no range for {joint}.{dof}")
                value = r[end] if end == "hi" else -r[end]
                row.update(value=value, passed=value >= target, limiter=r[f"limiter_{end}"])
            else:
                got = solve_pose(plan, res, how, card, skel=skel)
                value = got["fingertip_floor_mm"] if tid == "toe_touch" else got["angleDeg"]
                passed = value <= target if tid == "toe_touch" else value >= target
                row.update(value=value, passed=passed, limiter=(got["limiter"] or {}).get("name"))
                if tid == "toe_touch":
                    row["trunkDeg"] = got["angleDeg"]
        except PlanError as e:
            row.update(value=None, passed=None, limiter=None, missing=str(e))
        out.append(row)
    return out
