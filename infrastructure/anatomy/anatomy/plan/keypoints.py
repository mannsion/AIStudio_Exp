"""2D-keypoint sets as body points: where each keypoint a pose model reports sits on a grown body (docs/design.md §7,
spec/molding.md §2, §4). The mold reprojects these points into its cameras, and the app projects the same points (written by
plan_build as keypoints.json) to score a view, so the plan's mapping is the one definition of both.

Data: a `keypoints` record (`keypoints/<set>.json`, kind `aistudio.bodyplan.keypoints/1`), e.g. `dwpose`: `count` and `points`, one
entry per keypoint index `{"i", "name", "at", "weight"}` with `at` null for a keypoint with no body point, else one of
- `{"joint": "<joint base id>"}`: the joint's centre (its child frame's origin, posed);
- `{"landmark": "<bone base id>.<name>"}`: a generator landmark or an anchor of that bone;
- `{"mid": [at, at], "t": 0.5}`: the point a share `t` of the way from the first to the second;
and optionally `"side": "L" | "R"` (a sided joint or bone is taken on that side; an unsided bone's left-authored landmark is
mirrored in its own frame for "R"; with no side a sided record's left instance is used), `"offset": [x, y, z]` (mm in the frame
of the bone or joint the point is read from, authored for the LEFT side and mirrored for the right, like every plan value) and
`"skin": true` (from the base point, the point is carried along the offset's direction onto the body's skin: a few Newton steps
on the skin field; without a skin, the offset alone). A point whose joint, bone or landmark the plan lacks is masked out, never
an error: plans grow region by region.

`keypoints3d(body_or_skel, plan_set="dwpose")` → (points (count, 3) float64 mm, mask (count,) bool), differentiable in the
dials through the skeleton (and the skin field when a body is given); `keypoint_rays` gives the points before the skin step with
the step's direction, so another surface (a fitted shell) can take them the same way. `weights` gives the per-point weights, `missing` the
references that do not resolve (the authoring check) and `keypoints_json` the file plan_build writes.
"""
from __future__ import annotations

from typing import Any

import torch

from . import field as F, frames
from .schema import Plan, PlanError
from .skeleton import Skeleton, anchor_local

Tensor = torch.Tensor
SCHEMA = "aistudio.body-keypoints/1"
SKIN_STEPS = 6
SKIN_BAND = 60.0
SKIN_STEP_MM = 25.0


def record(plan: Plan, plan_set: str = "dwpose") -> dict[str, Any]:
    recs = plan.kind("keypoints")
    if plan_set not in recs:
        raise PlanError(f"The plan {plan.name!r} has no keypoint set {plan_set!r} (keypoints/{plan_set}.json).")
    rec = recs[plan_set]
    points = rec.get("points")
    count = int(rec.get("count", len(points or [])))
    if not isinstance(points, list) or len(points) != count:
        raise PlanError(f"Keypoint set {plan_set!r} needs `points`: one entry per index ({count}).")
    for n, p in enumerate(points):
        if not isinstance(p, dict) or p.get("i") != n:
            raise PlanError(f"Keypoint set {plan_set!r}: entry {n} must be {{\"i\": {n}, \"name\", \"at\", \"weight\"}}.")
    return rec


def weights(plan: Plan, plan_set: str = "dwpose") -> Tensor:
    """Per keypoint its weight (0 where it has no body point)."""
    return torch.tensor([float(p.get("weight", 1.0)) if p.get("at") else 0.0 for p in record(plan, plan_set)["points"]],
                        dtype=frames.DTYPE)


def names(plan: Plan, plan_set: str = "dwpose") -> list[str]:
    return [str(p.get("name", p["i"])) for p in record(plan, plan_set)["points"]]


# ---------------------------------------------------------------------------------------------------------------- resolution


def _instance(plan: Plan, kind: str, base: str, side: str | None) -> tuple[str, bool]:
    """(instance id, mirror) for a base id on a side: the sided instance, or the unsided record mirrored for "R"."""
    recs = plan.kind(kind)
    if side and f"{base}_{side}" in recs:
        return f"{base}_{side}", False
    if base in recs:
        return base, side == "R" and recs[base].get("side") is None
    if not side and f"{base}_L" in recs:
        return f"{base}_L", False
    raise PlanError(f"No {kind[:-1]} {base!r}{' on side ' + side if side else ''}.")


def _local_landmark(skel: Skeleton, bone: str, name: str) -> Tensor:
    local = skel.landmarks.get(bone, {}).get(name)
    if local is None:
        local = anchor_local(skel.plan, skel.res, bone, name)[:3, 3]
    return local.to(frames.DTYPE)


def _offset(at: dict[str, Any], skel: Skeleton, right: bool) -> Tensor | None:
    off = at.get("offset")
    if off is None:
        return None
    v = skel.res.value(off).to(frames.DTYPE)
    return frames.mirror_point(v) if right else v


def _frame_point(at: dict[str, Any], skel: Skeleton, side: str | None) -> tuple[Tensor, Tensor, Tensor | None]:
    """(world 4×4 of the frame the point is read in, the point in that frame, the offset in that frame or None)."""
    plan = skel.plan
    right = side == "R"
    if "joint" in at:
        jid, _ = _instance(plan, "joints", str(at["joint"]), side)
        if jid not in skel.joints:
            raise PlanError(f"Joint {jid!r} is not placed.")
        return skel.joints[jid], torch.zeros(3, dtype=frames.DTYPE), _offset(at, skel, right)
    if "landmark" in at:
        base, _, name = str(at["landmark"]).partition(".")
        if not name:
            raise PlanError(f"Landmark {at['landmark']!r} must be bone.name.")
        bone, mirror = _instance(plan, "bones", base, side)
        if bone not in skel.bones:
            raise PlanError(f"Bone {bone!r} is not placed.")
        local = _local_landmark(skel, bone, name)
        if mirror:
            local = frames.mirror_point(local)
        return skel.bones[bone], local, _offset(at, skel, right)
    raise PlanError(f"A keypoint is a joint, a landmark or a mid point, not {sorted(at)}.")


def _point(at: dict[str, Any], skel: Skeleton, side: str | None) -> tuple[Tensor, Tensor | None]:
    """(world point before the skin step, world direction of the skin step or None)."""
    side = at.get("side", side)
    if "mid" in at:
        a, b = at["mid"]
        pa, _ = _point(a, skel, side)
        pb, _ = _point(b, skel, side)
        t = float(at.get("t", 0.5))
        base = pa + (pb - pa) * t
        off = at.get("offset")
        if off is None:
            return base, None
        # the offset is read in the frame of the first point's bone or joint
        M, _, _ = _frame_point(a if "mid" not in a else a["mid"][0], skel, a.get("side", side))
        v = _offset(at, skel, side == "R")
        d = frames.apply_dir(M, v)
        return base + d, d
    M, local, off = _frame_point(at, skel, side)
    if off is None:
        return frames.apply(M, local), None
    return frames.apply(M, local + off), frames.apply_dir(M, off)


def _onto_skin(skin: F.Node, p: Tensor, d: Tensor) -> Tensor:
    """Each point carried along its direction until the skin field is zero (Newton on the ray, steps clamped)."""
    u = d / torch.sqrt(torch.clamp((d * d).sum(-1, keepdim=True), min=1e-12))
    for _ in range(SKIN_STEPS):
        s = F.evaluate(skin, p, SKIN_BAND)
        g = F.gradient(skin, p, band=SKIN_BAND)
        slope = (g * u).sum(-1)
        slope = torch.where(slope.abs() < 0.2, torch.where(slope < 0, -0.2 * torch.ones_like(slope), 0.2 * torch.ones_like(slope)), slope)
        step = torch.clamp(-s / slope, -SKIN_STEP_MM, SKIN_STEP_MM)
        p = p + step[:, None] * u
    return p


def keypoint_rays(skel: Skeleton, plan_set: str = "dwpose") -> tuple[Tensor, Tensor, Tensor]:
    """The keypoint set's points before the skin step (count, 3) mm in world (posed), which of them the plan places, and each skin
    point's step direction (count, 3; zero for a point with no skin step): the line `keypoints3d` carries it along onto the skin."""
    points = record(skel.plan, plan_set)["points"]
    out: list[Tensor] = []
    dirs: list[Tensor] = []
    mask: list[bool] = []
    zero = torch.zeros(3, dtype=frames.DTYPE)
    for entry in points:
        at = entry.get("at")
        p = d = None
        if at:
            try:
                p, d = _point(at, skel, None)
            except (PlanError, KeyError, ValueError):
                p = None
        mask.append(p is not None)
        out.append(zero if p is None else p.to(frames.DTYPE))
        dirs.append(d.to(frames.DTYPE) if p is not None and at.get("skin") and d is not None else zero)
    return torch.stack(out), torch.tensor(mask, dtype=torch.bool), torch.stack(dirs)


def keypoints3d(body_or_skel: Any, plan_set: str = "dwpose") -> tuple[Tensor, Tensor]:
    """The keypoint set's body points (count, 3) mm in world (posed) and which of them the plan places."""
    skel: Skeleton = getattr(body_or_skel, "skel", body_or_skel)
    skin = getattr(body_or_skel, "skin", None)
    P, mask, D = keypoint_rays(skel, plan_set)
    idx = torch.nonzero(D.detach().abs().sum(-1) > 0).flatten()
    if skin is not None and len(idx):
        dev = P.device
        moved = _onto_skin(skin, P[idx], D[idx].to(dev))
        P = P.index_put((idx.to(dev),), moved.to(P.dtype))
    return P, mask


def missing(body_or_skel: Any, plan_set: str = "dwpose") -> list[dict[str, Any]]:
    """Every mapped keypoint the body does not place, with the reason: the list to align the mapping with the plan."""
    skel: Skeleton = getattr(body_or_skel, "skel", body_or_skel)
    rows = []
    for entry in record(skel.plan, plan_set)["points"]:
        at = entry.get("at")
        if not at:
            continue
        try:
            _point(at, skel, None)
        except (PlanError, KeyError, ValueError) as error:
            rows.append({"i": entry["i"], "name": entry.get("name"), "error": str(error)})
    return rows


def keypoints_json(body_or_skel: Any, plan_set: str = "dwpose") -> dict[str, Any]:
    """keypoints.json (`aistudio.body-keypoints/1`): per index its name, world point in mm (null when unplaced) and weight."""
    skel: Skeleton = getattr(body_or_skel, "skel", body_or_skel)
    with torch.no_grad():
        P, mask = keypoints3d(body_or_skel, plan_set)
    w = weights(skel.plan, plan_set)
    return {"schema": SCHEMA, "set": plan_set, "plan": skel.plan.name, "count": int(len(P)),
            "points": [{"i": n, "name": name, "mm": P[n].tolist() if bool(mask[n]) else None, "weight": float(w[n])}
                       for n, name in enumerate(names(skel.plan, plan_set))]}
