"""The skeleton: bones placed along the joint tree from the plan's anchors and joints, posed by forward kinematics.

Data (all expressions over the resolved namespace, authored for the LEFT side, frames.py conventions):

- a bone record names its frame: `"frame": {"joint": "<joint id>"}` (the bone's origin and axes are that joint's child frame;
  for a sided joint the bone of the same side) or `"frame": "root"` (the root segment, placed in world by plan.json `root`);
  `anchors`: `{name: {"pos": [x, y, z], "rot": [rx, ry, rz]}}` in the bone's local frame (rot in degrees, XYZ, default 0).
  `class: "segment"` marks a frame with no geometry (the pelvis, the skull): it is not counted among the 206 bones.
- a joint record: `parent` and `child` (bone base ids; a sided joint joins bones of its own side, an unsided parent is
  shared), `at` (a parent anchor: the joint's center and base axes; `origin` is the parent's own frame), `offset` (optional
  [x, y, z] in the anchor's frame added to it: a disc height, a gap), `rest` (XYZ degrees of the child frame against the
  anchor in the reference position), `dofs` [{name, axis X|Y|Z, sign ±1, norm/trained ranges...}] (a pose angle θ for the
  DOF rotates the child by sign·θ about that local axis, DOFs applied in list order), `type` (ball, hinge, fixed, …);
  `rest_world` (XYZ degrees) instead of `rest` orients the child in WORLD in the reference position whatever its parents do
  (the upright skull, the hand, the foot), so one region's tilt never leaks into the next.

Placement: world(child) = world(parent) · anchor · rest · pose. A right-side joint uses the mirrored anchor and rest
(S·M·S); its pose angles mean the same motion as the left's (mirrored too), so "abduction 30" spreads both legs. The root
is placed at plan.json `root.pos` (default the origin); then the whole skeleton is lifted so its lowest `contact` anchor
(bone anchors flagged `"contact": true`, e.g. heel and metatarsal heads) sits at plan.json `root.floor` mm (heel pad), and
`closure.stature` is solved (a secant on the spine's height) so the anchor named by plan.json `root.top` plus `root.scalp`
stands at `stature` when the plan says `"closure": {"stature": true}`.

Joint types (docs/design.md §4.2) are enforced on top of the derived ranges when a joint record carries `limits`: a hinge or
pivot gets `{"dofs": {name: [lo, hi]}}` (a DOF it does not list is locked at 0, so a knee cannot turn about a locked axis, and
a lower bound of 0 is the hyperextension lock); a ball joint gets `{"swing_cone": degrees, "twist": {"dof": name, "range":
[lo, hi]}}` (the rotation of its DOFs is split into swing and twist about the twist DOF's axis; the swing angle is held inside
the cone, the twist inside the range). `dof_transform` applies them, `limited` says whether a pose reached one (range of motion
ends the sweep there: limiter `type:<type>`), `joint_limits` is the readable record skeleton.json carries for the rig.

A spinal joint with `"curve": "<region>"` takes its segmental angle from the cubic of that region (the spine record's
`sagittal`, `curve_shares`): the regional angle (a dial) split over the region's joints by a cubic Hermite profile of the
cumulative tangent angle, so the column bends smoothly and every dial change bends it by exactly the asked angle.

`build_skeleton(plan, res, pose=None)` returns a `Skeleton` with every bone's and joint's world transform (rest and posed),
landmark lookup, and the parent chain. All tensors are float64 and differentiable in the namespace.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import math

import torch

from . import expr, frames
from .resolve import Resolved
from .schema import Plan, PlanError

Tensor = torch.Tensor
AXES = ("X", "Y", "Z")


@dataclass
class Skeleton:
    plan: Plan
    res: Resolved
    root: str
    bones: dict[str, Tensor]  # instance id → world 4×4 (posed)
    rest: dict[str, Tensor]  # instance id → world 4×4 (reference position)
    joints: dict[str, Tensor]  # joint instance id → world 4×4 of its frame (child side, posed)
    parent_joint: dict[str, str]  # bone instance → joint instance that carries it
    children: dict[str, list[str]]  # bone instance → child bone instances
    pose: dict[str, dict[str, float]] = field(default_factory=dict)
    landmarks: dict[str, dict[str, Tensor]] = field(default_factory=dict)  # bone instance → name → LOCAL position (generators fill)
    lift: Tensor | None = None  # the grounding translation applied to every frame (mm, world y)

    def anchor(self, bone: str, name: str, posed: bool = True) -> Tensor:
        """World 4×4 of a bone's anchor."""
        return (self.bones if posed else self.rest)[bone] @ anchor_local(self.plan, self.res, bone, name)

    def point(self, bone: str, local: Tensor, posed: bool = True) -> Tensor:
        return frames.apply((self.bones if posed else self.rest)[bone], local)

    def landmark(self, ref: str, posed: bool = True) -> Tensor:
        """World position of `bone.landmark` (a generator landmark, else an anchor of that name)."""
        bone, _, name = ref.partition(".")
        if bone not in self.bones:
            raise PlanError(f"Landmark {ref!r}: no bone instance {bone!r}.")
        local = self.landmarks.get(bone, {}).get(name)
        if local is None:
            return self.anchor(bone, name, posed)[:3, 3]
        return self.point(bone, local, posed)

    def center(self, joint: str, posed: bool = True) -> Tensor:
        if posed:
            return self.joints[joint][:3, 3]
        return self.rest[self.child_of(joint)][:3, 3]

    def child_of(self, joint: str) -> str:
        for bone, j in self.parent_joint.items():
            if j == joint:
                return bone
        raise PlanError(f"No bone hangs on joint {joint!r}.")


def _side_of(inst: dict[str, Any]) -> str | None:
    return inst.get("side")


def bone_instance(plan: Plan, base: str, side: str | None) -> str:
    """The instance id of a bone base for a side (the base itself when the bone is unsided)."""
    bones = plan.bones
    if side and f"{base}_{side}" in bones:
        return f"{base}_{side}"
    if base in bones:
        return base
    raise PlanError(f"No bone {base!r}{' on side ' + side if side else ''}.")


def anchor_local(plan: Plan, res: Resolved, bone: str, name: str) -> Tensor:
    """A bone's anchor as a 4×4 in the bone's local frame (mirrored for a right-side bone). `origin` is every bone's own
    frame (identity)."""
    rec = plan.get("bones", bone)
    if name == "origin":
        return torch.eye(4, dtype=frames.DTYPE)
    spec = (rec.get("anchors") or {}).get(name)
    if spec is None:
        raise PlanError(f"Bone {bone!r} has no anchor {name!r}.")
    pos = expr.value(spec.get("pos", [0, 0, 0]), res.ns)
    R = frames.euler(expr.value(spec.get("rot", [0, 0, 0]), res.ns))
    M = frames.make(R, pos)
    return frames.mirror(M) if rec.get("side") == "R" else M


def dof_transform(joint: dict[str, Any], angles: Mapping[str, Any] | None, ns: Mapping[str, Any] | None = None,
                  enforce: bool = True) -> Tensor:
    """4×4 pose transform of a (left-authored) joint from DOF values (missing DOFs are 0), applied in DOF order. A DOF's
    `axis` is "X" | "Y" | "Z" (rotation about that local axis, degrees), a vector [x, y, z] of numbers or expressions (an
    oblique hinge: the talocrural and subtalar axes), or "TX" | "TY" | "TZ" (translation along a local axis, millimetres:
    the jaw's protrusion). The value is multiplied by the DOF's `sign` and by its `share` (a number or expression, default 1):
    the part of the value this joint turns itself, the rest left to its coupling rules (the glenohumeral DOFs are whole-arm
    elevation; the scapula turns the rest). `keeps` {past, share} turns only `share` of each degree past `past` (the hip:
    past 75° of thigh flexion the pelvis tilts back, its coupling rule with the same `past` taking the rest). A rotation DOF
    may add `glide` [x, y, z] (mm per degree, numbers or expressions): the child slides along that vector of its own turned
    frame as it turns (the femur rolling back on the tibia as the knee bends)."""
    M = torch.eye(4, dtype=frames.DTYPE)
    if not angles:
        return M
    names = {d["name"] for d in joint.get("dofs", [])}
    unknown = sorted(set(angles) - names)
    if unknown:
        raise PlanError(f"Joint {joint['id']!r} has no DOF {', '.join(unknown)}.")
    for dof in joint.get("dofs", []):
        if dof["name"] not in angles:
            continue
        raw = frames._f(angles[dof["name"]])
        bound = dof_bounds(joint, dof["name"]) if enforce else None
        if bound is not None:
            raw = torch.clamp(raw, bound[0], bound[1])
        v = own_angle(dof, raw, ns)
        v = float(dof.get("sign", 1)) * v
        if "share" in dof:
            v = v * expr.value(dof["share"], ns or {})
        axis = dof["axis"]
        if isinstance(axis, list):
            R = frames.axis_angle(expr.value(axis, ns or {}), v)
            M = M @ frames.make(R)
            if "glide" in dof:
                M = M @ frames.translate(expr.value(dof["glide"], ns or {}) * v)
        elif axis in ("TX", "TY", "TZ"):
            t = [torch.zeros((), dtype=frames.DTYPE)] * 3
            t["XYZ".index(axis[1])] = v
            M = M @ frames.translate(torch.stack(t))
        elif axis in AXES:
            M = M @ frames.make(frames.rot(axis, v))
            if "glide" in dof:
                M = M @ frames.translate(expr.value(dof["glide"], ns or {}) * v)
        else:
            raise PlanError(f"Joint {joint['id']!r} DOF {dof['name']!r}: axis must be X, Y, Z, TX, TY, TZ or a vector.")
    if enforce and joint.get("type") == "ball" and (joint.get("limits") or {}).get("swing_cone") is not None:
        M = torch.cat([torch.cat([_hold_ball(joint, M[:3, :3], ns or {}), M[:3, 3:]], 1), M[3:]], 0)
    return M


# ----------------------------------------------------------------------------------------------------------- joint types


def dof_bounds(joint: Mapping[str, Any], name: str) -> tuple[float, float] | None:
    """The bounds of a DOF's value under its joint's type: a hinge or pivot with `limits.dofs` bounds the DOFs it lists and
    locks the others at (0, 0); a ball joint bounds its twist DOF by the twist range. None when nothing bounds it."""
    limits = joint.get("limits")
    if not limits:
        return None
    if joint.get("type") in ("hinge", "pivot"):
        rng = (limits.get("dofs") or {}).get(name)
        return (0.0, 0.0) if rng is None else (float(rng[0]), float(rng[1]))
    twist = limits.get("twist")
    if joint.get("type") == "ball" and twist and twist["dof"] == name:
        return float(twist["range"][0]), float(twist["range"][1])
    return None


def _quat(R: Tensor) -> Tensor:
    """Unit quaternion (w, x, y, z), w >= 0, of a rotation matrix."""
    t = float((R[0, 0] + R[1, 1] + R[2, 2]).detach())
    if t > 0.0:
        s = 2.0 * torch.sqrt(1.0 + R[0, 0] + R[1, 1] + R[2, 2])
        q = torch.stack([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    else:
        i = int(torch.argmax(torch.stack([R[0, 0], R[1, 1], R[2, 2]]).detach()))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * torch.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k])
        v = [None, None, None]
        v[i] = 0.25 * s
        v[j] = (R[j, i] + R[i, j]) / s
        v[k] = (R[k, i] + R[i, k]) / s
        q = torch.stack([(R[k, j] - R[j, k]) / s, v[0], v[1], v[2]])
    return -q if float(q[0].detach()) < 0.0 else q


def _qmul(a: Tensor, b: Tensor) -> Tensor:
    return torch.stack([a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
                        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
                        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
                        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]])


def _qmatrix(q: Tensor) -> Tensor:
    w, x, y, z = q
    return torch.stack([torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)]),
                        torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)]),
                        torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)])])


def _twist_axis(joint: Mapping[str, Any], ns: Mapping[str, Any]) -> tuple[Tensor, float]:
    dof = dof_of_joint(joint, joint["limits"]["twist"]["dof"])
    axis = dof["axis"]
    if isinstance(axis, list):
        a = expr.value(axis, ns).to(frames.DTYPE)
    elif axis in AXES:
        a = torch.eye(3, dtype=frames.DTYPE)[AXES.index(axis)]
    else:
        raise PlanError(f"Joint {joint['id']!r}: the twist DOF needs a rotation axis.")
    return a / torch.linalg.norm(a), float(dof.get("sign", 1))


def dof_of_joint(joint: Mapping[str, Any], name: str) -> dict[str, Any]:
    for d in joint.get("dofs") or []:
        if d["name"] == name:
            return d
    raise PlanError(f"Joint {joint.get('id')!r} has no DOF {name!r}.")


def _hold_ball(joint: Mapping[str, Any], R: Tensor, ns: Mapping[str, Any]) -> Tensor:
    """A ball joint's rotation held to its swing cone and twist range: R = swing · twist about the twist DOF's axis (swing-twist
    on quaternions); the swing angle is limited to `swing_cone`, the twist value (sign × angle about the axis) to `range`."""
    limits = joint["limits"]
    a, sign = _twist_axis(joint, ns)
    q = _quat(R)
    proj = (q[1:] * a).sum()
    t = torch.cat([q[:1], a * proj])
    t = t / torch.sqrt((t * t).sum() + 1e-30)
    if float(t[0].detach()) < 0.0:
        t = -t
    angle = 2.0 * torch.atan2((t[1:] * a).sum(), t[0])  # signed twist about a (radians)
    lo, hi = limits["twist"]["range"]
    value = torch.clamp(sign * torch.rad2deg(angle), float(lo), float(hi))
    s = _qmul(q, torch.cat([t[:1], -t[1:]]))
    half = 0.5 * torch.deg2rad(sign * value)
    t = torch.cat([torch.cos(half)[None], a * torch.sin(half)])
    s = -s if float(s[0].detach()) < 0.0 else s
    vn = torch.sqrt((s[1:] * s[1:]).sum() + 1e-30)
    swing = 2.0 * torch.atan2(vn, s[0])
    cone = math.radians(float(limits["swing_cone"]))
    if float(swing.detach()) > cone:
        s = torch.cat([torch.full_like(s[:1], math.cos(0.5 * cone)), s[1:] / vn * math.sin(0.5 * cone)])
    return _qmatrix(_qmul(s, t))


def limited(joint: Mapping[str, Any], angles: Mapping[str, Any], ns: Mapping[str, Any] | None = None) -> bool:
    """Whether the joint's type holds a pose back: a DOF value outside its bounds, or a ball rotation outside its cone."""
    if not joint.get("limits"):
        return False
    return not torch.allclose(dof_transform(joint, angles, ns, enforce=True), dof_transform(joint, angles, ns, enforce=False),
                              atol=1e-9)


def joint_limits(joint: Mapping[str, Any], ns: Mapping[str, Any] | None = None) -> dict[str, Any] | None:
    """The limits of a joint's type as plain data for the rig (skeleton.json): a hinge or pivot's bounds per DOF with the locked
    DOFs named, a ball joint's swing cone and its twist DOF (axis in the child's frame, sign, range). None without `limits`."""
    limits = joint.get("limits")
    if not limits:
        return None
    kind = joint.get("type")
    names = [d["name"] for d in joint.get("dofs") or []]
    if kind in ("hinge", "pivot"):
        dofs = {k: [float(v[0]), float(v[1])] for k, v in (limits.get("dofs") or {}).items()}
        unknown = sorted(set(dofs) - set(names))
        if unknown:
            raise PlanError(f"Joint {joint['id']!r}: limits name unknown DOFs {', '.join(unknown)}.")
        return {"kind": kind, "dofs": dofs, "locked": [n for n in names if n not in dofs]}
    if kind == "ball":
        a, sign = _twist_axis(joint, ns or {})
        return {"kind": "ball", "swing_cone": float(limits["swing_cone"]), "swing_dofs": [n for n in names if n != limits["twist"]["dof"]],
                "twist": {"dof": limits["twist"]["dof"], "axis": [float(x) for x in a], "sign": sign,
                          "range": [float(v) for v in limits["twist"]["range"]]}}
    raise PlanError(f"Joint {joint['id']!r}: limits are defined for hinge, pivot and ball joints, not {kind!r}.")


# --------------------------------------------------------------------------------------------------------- spinal curve


def curve_shares(slopes: list[float], n: int) -> list[float]:
    """How `n` joints, bottom to top, share one region's angle: the increments of the cubic Hermite profile C(u) of the cumulative
    tangent angle over the region (C(0) = 0, C(1) = 1, C'(0) = slopes[0], C'(1) = slopes[1]; u = k / n). The shares sum to 1; the
    curvature is linear along the region, so the column bends without kinks."""
    m0, m1 = float(slopes[0]), float(slopes[1])

    def C(u: float) -> float:
        return m0 * u + (3.0 - 2.0 * m0 - m1) * u * u + (m0 + m1 - 2.0) * u ** 3

    return [C((k + 1) / n) - C(k / n) for k in range(n)]


def curve_angle(plan: Plan, res: Resolved, joint: Mapping[str, Any]) -> Tensor:
    """A spinal joint's share (degrees) of its region's angle: the share of the cubic times the region's `total` expression."""
    region = joint["curve"]
    spec = ((plan.get("bones", "spine").get("sagittal") or {})).get(region)
    if spec is None:
        raise PlanError(f"Joint {joint['id']!r}: the spine record has no sagittal region {region!r}.")
    if joint["id"] not in spec["joints"]:
        raise PlanError(f"Joint {joint['id']!r} is not one of the joints of the {region!r} curve.")
    shares = curve_shares(spec["slopes"], len(spec["joints"]))
    return shares[spec["joints"].index(joint["id"])] * expr.value(spec["total"], res.ns)


def own_angle(dof: Mapping[str, Any], value: Tensor, ns: Mapping[str, Any] | None = None) -> Tensor:
    """The part of a DOF's value its joint turns itself before `sign` and `share`: all of it, or with `keeps` {past, share}
    `past` plus `share` of every degree beyond it (the rest is left to the coupling rules that count past the same angle)."""
    keep = dof.get("keeps")
    if not keep:
        return value
    past = expr.value(keep["past"], ns or {}).to(value.dtype)
    share = expr.value(keep["share"], ns or {}).to(value.dtype)
    return torch.where(value > past, past + share * (value - past), value)


def coupled_part(rule: Mapping[str, Any], drive: float) -> float:
    """What one readable coupling rule drives from its driver's value: ratio × driver (or driver / rhythm), counting only the
    degrees past `past` when the rule names it (the pelvis tilting back past 75° of hip flexion)."""
    k = float(rule["ratio"]) if "ratio" in rule else 1.0 / float(rule["rhythm"])
    if "past" in rule:
        drive = max(0.0, drive - float(rule["past"]))
    return k * drive


def dof_rotation(joint: dict[str, Any], angles: Mapping[str, Any] | None) -> Tensor:
    """The 3×3 rotation part of `dof_transform` (rotation DOFs only)."""
    return dof_transform(joint, angles)[:3, :3]


def tree_bones(plan: Plan) -> dict[str, dict[str, Any]]:
    """Bone records that are frames in the tree (bones and segments; `class: "measures"` records only hold dims)."""
    return {b: r for b, r in plan.bones.items() if r.get("class") != "measures"}


def _place(plan: Plan, res: Resolved, pose: Mapping[str, Mapping[str, Any]]):
    bones = tree_bones(plan)
    roots = [b for b, r in bones.items() if r.get("frame") == "root"]
    if len(roots) != 1:
        raise PlanError(f"A plan has exactly one root bone (frame 'root'); found {roots}.")
    root = roots[0]
    rootspec = plan.species.get("root", {})
    world_rest: dict[str, Tensor] = {root: frames.make(frames.euler(expr.value(rootspec.get("rot", [0, 0, 0]), res.ns)),
                                                       expr.value(rootspec.get("pos", [0, 0, 0]), res.ns))}
    world: dict[str, Tensor] = {root: world_rest[root].clone()}
    jframe: dict[str, Tensor] = {}
    parent_joint: dict[str, str] = {}
    children: dict[str, list[str]] = {b: [] for b in bones}
    # joints keyed by the child bone instance they carry
    carried: dict[str, dict[str, Any]] = {}
    for jid, j in plan.joints.items():
        side = _side_of(j)
        child = bone_instance(plan, j["child"], side)
        parent = bone_instance(plan, j["parent"], side)
        if child in carried:
            raise PlanError(f"Bone {child!r} hangs on two joints ({carried[child]['id']!r}, {jid!r}).")
        carried[child] = {**j, "_parent": parent}
    for bone, rec in bones.items():
        if bone == root:
            continue
        f = rec.get("frame")
        if not isinstance(f, dict) or "joint" not in f:
            raise PlanError(f"Bone {bone!r} needs `frame: {{joint: …}}` (or is the root).")
        j = carried.get(bone)
        if j is None or j["base"] != f["joint"]:
            raise PlanError(f"Bone {bone!r} names frame joint {f['joint']!r}, but {'no joint' if j is None else repr(j['base'])} carries it.")

    order: list[str] = []
    seen = {root}
    frontier = [root]
    while frontier:
        nxt = []
        for parent in frontier:
            for child, j in sorted(carried.items()):
                if j["_parent"] == parent and child not in seen:
                    seen.add(child)
                    order.append(child)
                    nxt.append(child)
        frontier = nxt
    missing = sorted(set(bones) - seen)
    if missing:
        raise PlanError(f"Bones not connected to the root: {', '.join(missing)}.")

    for child in order:
        j = carried[child]
        parent = j["_parent"]
        anchor = anchor_local(plan, res, parent, j["at"])
        if "offset" in j:
            off = frames.translate(expr.value(j["offset"], res.ns))
            anchor = anchor @ (frames.mirror(off) if plan.get("bones", parent).get("side") == "R" else off)
        rest_deg = expr.value(j.get("rest", [0, 0, 0]), res.ns)
        if "curve" in j:
            zero = torch.zeros((), dtype=rest_deg.dtype)
            rest_deg = rest_deg + torch.stack([curve_angle(plan, res, j).to(rest_deg.dtype), zero, zero])
        rest = frames.make(frames.euler(rest_deg))
        P = dof_transform(j, pose.get(j["id"]), res.ns)
        if j.get("side") == "R":
            # the anchor of a right parent is already mirrored; an unsided parent's left-authored anchor is mirrored here
            if plan.get("bones", parent).get("side") != "R":
                anchor = frames.mirror(anchor)
            rest, P = frames.mirror(rest), frames.mirror(P)
        if "rest_world" in j:
            # orient the child in world (reference position) regardless of its parents: the upright skull, the hand, the foot
            E = frames.make(frames.euler(expr.value(j["rest_world"], res.ns)))
            if j.get("side") == "R":
                E = frames.mirror(E)
            base = world_rest[parent] @ anchor
            rest = frames.make((base[:3, :3].T @ E[:3, :3]))
        world_rest[child] = world_rest[parent] @ anchor @ rest
        world[child] = world[parent] @ anchor @ rest @ P
        jframe[j["id"]] = world[child]
        parent_joint[child] = j["id"]
        children[parent].append(child)
    return root, world_rest, world, jframe, parent_joint, children


def _contacts(plan: Plan, res: Resolved, world: dict[str, Tensor]) -> list[Tensor]:
    """Heights of the skin under every contact anchor: the anchor's y minus its pad (`contact: <mm>`, or plan.json
    root.floor for `contact: true`)."""
    out = []
    floor = plan.species.get("root", {}).get("floor", 0.0)
    for bone, rec in tree_bones(plan).items():
        for name, spec in (rec.get("anchors") or {}).items():
            c = spec.get("contact")
            if c is None or c is False:
                continue
            pad = expr.value(floor if c is True else c, res.ns)
            out.append((world[bone] @ anchor_local(plan, res, bone, name))[1, 3] - pad)
    return out


def coupled(plan: Plan, pose: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """The pose with the joints' readable coupling rules applied (`{joint, dof, from, ratio | rhythm, past?}` on a posed joint):
    each driven DOF the pose leaves out takes the sum of ratio × driver over the rules that drive it (the scapula turning
    with whole-arm elevation). A DOF the pose names stays as given. No clamping: pose.solve_pose clamps to ranges."""
    out = {k: dict(v) for k, v in pose.items()}
    given = {(k, d) for k, v in pose.items() for d in v}
    for jid, angles in pose.items():
        j = plan.joints.get(jid) or {}
        side = j.get("side")
        for rule in j.get("coupling") or []:
            if not (isinstance(rule, dict) and {"joint", "dof", "from"} <= set(rule) and ("ratio" in rule or "rhythm" in rule)):
                continue
            if rule["from"] not in angles:
                continue
            inst = f"{rule['joint']}_{side}" if side and f"{rule['joint']}_{side}" in plan.joints else rule["joint"]
            if inst not in plan.joints or (inst, rule["dof"]) in given:
                continue
            row = out.setdefault(inst, {})
            row[rule["dof"]] = row.get(rule["dof"], 0.0) + coupled_part(rule, float(frames._f(angles[rule["from"]])))
    return out


def build_skeleton(plan: Plan, res: Resolved, pose: Mapping[str, Mapping[str, Any]] | None = None,
                   ground: bool = True) -> Skeleton:
    """The skeleton of a resolved body, in a pose (joint instance id → {dof: degrees}, coupling rules applied: `coupled`);
    grounded and stature-closed at rest."""
    pose = coupled(plan, {k: dict(v) for k, v in (pose or {}).items()})
    rootspec = plan.species.get("root", {})
    closure = bool(plan.species.get("closure", {}).get("stature"))

    def lift_of(world_rest) -> Tensor:
        ys = _contacts(plan, res, world_rest)
        if not ys or not ground:
            return torch.zeros((), dtype=frames.DTYPE)
        return -torch.stack(ys).min()

    def top_of(world_rest, lift) -> Tensor:
        top = rootspec.get("top")
        if not top:
            raise PlanError("plan.json root.top names the landmark anchor (bone.anchor) stature is measured to.")
        bone, _, name = top.partition(".")
        y = (world_rest[bone] @ anchor_local(plan, res, bone, name))[1, 3]
        return y + lift + expr.value(rootspec.get("scalp", 0.0), res.ns)

    if closure:
        target = res["stature"]
        c0 = torch.ones((), dtype=frames.DTYPE)
        res.ns["closure.stature"] = c0
        res.rederive()
        _, wr0, *_ = _place(plan, res, {})
        h0 = top_of(wr0, lift_of(wr0))
        c1 = c0 * 1.05
        res.ns["closure.stature"] = c1
        res.rederive()
        _, wr1, *_ = _place(plan, res, {})
        h1 = top_of(wr1, lift_of(wr1))
        slope = (h1 - h0) / (c1 - c0)
        if float(slope.detach().abs()) < 1e-6:
            raise PlanError("closure.stature does not change the body's height: the spine's expressions must multiply by it.")
        res.ns["closure.stature"] = c0 + (target - h0) / slope
        res.rederive()

    root, world_rest, world, jframe, parent_joint, children = _place(plan, res, pose)
    zero = torch.zeros((), dtype=frames.DTYPE)
    lift = frames.translate(torch.stack([zero, lift_of(world_rest), zero])) if ground else torch.eye(4, dtype=frames.DTYPE)
    world_rest = {b: lift @ M for b, M in world_rest.items()}
    world = {b: lift @ M for b, M in world.items()}
    jframe = {j: lift @ M for j, M in jframe.items()}
    return Skeleton(plan=plan, res=res, root=root, bones=world, rest=world_rest, joints=jframe, parent_joint=parent_joint,
                    children=children, pose=pose, lift=lift[1, 3])


def joint_local(skel: Skeleton, of_bone: str, joint: str, posed: bool = False) -> Tensor:
    """A joint's frame expressed in a bone's local frame (rest by default): where a generator builds a socket or a condyle.
    For a right-side bone the result is in its LEFT-authored local frame (mirrored back), as its generator expects."""
    src = skel.joints if posed else {skel.parent_joint[b]: skel.rest[b] for b in skel.parent_joint}
    if joint not in src:
        raise PlanError(f"No joint instance {joint!r}.")
    base = skel.bones[of_bone] if posed else skel.rest[of_bone]
    M = frames.inverse(base) @ src[joint]
    return frames.mirror(M) if skel.plan.get("bones", of_bone).get("side") == "R" else M


def bone_local(skel: Skeleton, of_bone: str, other: str, posed: bool = False) -> Tensor:
    """Another bone's frame in a bone's local (left-authored) frame."""
    src = skel.bones if posed else skel.rest
    M = frames.inverse(src[of_bone]) @ src[other]
    return frames.mirror(M) if skel.plan.get("bones", of_bone).get("side") == "R" else M
