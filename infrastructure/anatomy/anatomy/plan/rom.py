"""Range of motion derived from a body's own structures, and the flexibility card (docs/design.md §8, spec/joints.md §4, §5, §8).

Per joint degree of freedom the range is swept from 0 in both directions in 1° (or 1 mm) steps, every other DOF held at the
skeleton's pose, until a limiter triggers or 1.6 × the sex's norm bound (or the trained bound where it reaches
further) passes (limiter `cap`). The child's subtree moves
rigidly about the joint (world'(b) = W·P0⁻¹·P1·W⁻¹ · world(b), W the child's world frame), so a step costs a few matrix
products and the limiter tests, never a skeleton rebuild. Limiters, each named in the result as `<kind>:<id>`:

- ligaments (kind "ligaments": `{id, joint, sides?, bundles: [{from, to, via?, strain_rest, strain_limit, stiffness}]}`,
  attachments `bone.landmark` by base id on the ligament's side): the bundle's path through straight segments from → via… → to
  is L; L0 = its length in the reference pose × (1 + strain_rest); the bundle stops the range at L ≥ L0 · (1 + strain_limit ·
  flex.slack). A joint's ligaments are those whose `joint` is its base id, plus the ids its `ligaments` list names.
- bony contact: surface points of the joint's parent and child bones (and its `contact_bones`, base ids) within
  `contact_reach` mm (default 60) of the joint center are sampled once, in the reference pose, by projecting a deterministic
  lattice (`spacing` mm) onto each bone's field (field.project), and kept in the bone's local frame. In a pose they move with
  their bones and are evaluated in every other listed bone's field on the other side of the joint; a penetration deeper than
  the cartilage allowance (`cartilage_mm`, default 1.5) ends the range. Points already deeper than the allowance where the
  sweep starts (articular surfaces that overlap at rest) are left out.
- muscles: when `anatomy.plan.muscles` provides `muscle_lengths(plan, res, skel) -> {id: mm}` and `crossing(plan, joint
  instance) -> [ids]`, a crossing muscle stops the range at L ≥ L_reference · limits.max_length_factor · flex.muscle ·
  flex.<group> (its record's `group`, when the flexibility class has that key).
- the joint's type (`limits` on the joint record: a hinge's locked axes and hyperextension lock, a pivot's total turn, a ball
  joint's swing cone and twist range; skeleton.py): a step the type holds back ends the range (limiter `type:<type>`).

`flexibility_card` lists every non-fixed DOF as {joint, dof, unit, lo, hi, limiter_lo, limiter_hi, norm, trained} beside the
flexibility class, and the standard tests of spec/joints.md §4 (anatomy/plan/pose.py `standard_tests`) with pass or fail and
the limiter. Everything is measured on the body's own fields and landmarks; no model judges anything.
"""
from __future__ import annotations

import dataclasses
import importlib
import math
from typing import Any, Callable

import torch

from . import field as F, frames
from .resolve import Resolved
from .schema import Plan, PlanError, is_measure, mean_sd
from .skeleton import Skeleton, bone_instance, coupled_part, dof_transform, joint_limits, limited

Tensor = torch.Tensor
STEP = 1.0  # degrees (millimetres for a translation DOF)
CAP = 1.6  # the sweep stops this far past the norm bound
STRETCH_EPS = 0.05  # mm: a ligament or muscle longer than where the sweep started by more than this is being stretched
CARTILAGE_MM = 1.5
ARTICULAR_GAP = 4.0  # mm: a sample this close to its partner bone where the sweep starts (or inside it) is joint surface
CONTACT_REACH = 60.0  # mm around the joint center that bony contact samples
SPACING = 3.0  # mm between contact lattice nodes
MAX_LATTICE = 200_000
FREE = 180.0  # sweep bound of a DOF that has no norm


def number(v: Any, res: Resolved) -> float | None:
    """A plan value as a float: a number, an expression, or a Measure (its mean for the body's sex)."""
    if v is None:
        return None
    if is_measure(v):
        return mean_sd(v, res.sex)[0]
    return float(res.value(v))


def pair(spec: Any, sex: str) -> list[float] | None:
    """A DOF's `norm` / `trained` range for a sex: {"F": [lo, hi], "M": [lo, hi]} or {"both": [lo, hi]}."""
    if not isinstance(spec, dict):
        return None
    p = spec.get(sex, spec.get("both"))
    if not isinstance(p, (list, tuple)) or len(p) != 2:
        return None
    return [float(p[0]), float(p[1])]


def dof_of(joint: dict[str, Any], name: str) -> dict[str, Any]:
    for d in joint.get("dofs") or []:
        if d["name"] == name:
            return d
    raise PlanError(f"Joint {joint['id']!r} has no DOF {name!r}.")


def local_pose(res: Resolved, joint: dict[str, Any], angles) -> Tensor:
    """The joint's pose transform for DOF values (mirrored for a right-side joint), as skeleton.py applies it."""
    P = dof_transform(joint, angles, res.ns)
    return frames.mirror(P) if joint.get("side") == "R" else P


def rest_skeleton(skel: Skeleton) -> Skeleton:
    """The same skeleton in the reference pose."""
    return dataclasses.replace(skel, bones=dict(skel.rest), joints={j: skel.rest[b] for b, j in skel.parent_joint.items()},
                               pose={})


def _muscles():
    """The muscles module when it provides `muscle_lengths` and `crossing`, else None."""
    try:
        mod = importlib.import_module(f"{__package__}.muscles")
    except ImportError:
        return None
    if callable(getattr(mod, "muscle_lengths", None)) and callable(getattr(mod, "crossing", None)):
        return mod
    return None


class Rom:
    """Derived ranges of one body: the limiters of each joint, prepared once and cached; `dof_range` sweeps one DOF."""

    def __init__(self, plan: Plan, res: Resolved, skel: Skeleton, bones: dict[str, Any] | None = None,
                 spacing: float = SPACING):
        self.plan, self.res, self.skel, self.spacing = plan, res, skel, spacing
        self.bones = dict(bones or {})
        self.child = {j: b for b, j in skel.parent_joint.items()}
        self.warnings: list[str] = []
        self.muscles = _muscles()
        self._lig: dict[str, list] = {}
        self._contact: dict[str, tuple] = {}
        self._mus: dict[str, list] | None = None
        self._mus_ref: dict[str, float] | None = None
        self._samples: dict[tuple[str, str], Tensor] = {}
        self.ranges: dict[tuple[str, str], dict[str, Any]] = {}

    def warn(self, text: str) -> None:
        if text not in self.warnings:
            self.warnings.append(text)

    # ------------------------------------------------------------------------------------------------------------ posing

    def subtree(self, bone: str) -> list[str]:
        out, stack = [], [bone]
        while stack:
            b = stack.pop()
            out.append(b)
            stack.extend(self.skel.children.get(b, []))
        return out

    def moved(self, base: Skeleton, joint: str, angles: dict[str, float]) -> Skeleton:
        """`base` with one joint set to `angles`: the child's subtree turned rigidly about the joint."""
        j = self.plan.joints[joint]
        child = self.child[joint]
        W = base.bones[child]
        D = W @ frames.inverse(local_pose(self.res, j, base.pose.get(joint))) @ local_pose(self.res, j, angles) @ frames.inverse(W)
        bones, joints = dict(base.bones), dict(base.joints)
        for b in self.subtree(child):
            bones[b] = D @ base.bones[b]
            jb = base.parent_joint[b]
            joints[jb] = D @ base.joints[jb]
        pose = {k: dict(v) for k, v in base.pose.items()}
        pose[joint] = dict(angles)
        return dataclasses.replace(base, bones=bones, joints=joints, pose=pose)

    # -------------------------------------------------------------------------------------------------------- ligaments

    def _ref(self, ref: str, side: str | None) -> str:
        bone, _, name = ref.partition(".")
        inst = bone if bone in self.plan.bones else bone_instance(self.plan, bone, side)
        return f"{inst}.{name}"

    @staticmethod
    def _path(skel: Skeleton, refs: list[str], posed: bool) -> float:
        pts = [skel.landmark(r, posed) for r in refs]
        return float(sum(torch.linalg.norm(b - a) for a, b in zip(pts, pts[1:])))

    def ligaments(self, joint: str) -> list[tuple[str, list[str], float]]:
        """(limiter name, attachment refs, limit length) for every bundle that bounds the joint."""
        if joint in self._lig:
            return self._lig[joint]
        j = self.plan.joints[joint]
        side, named = j.get("side"), set(j.get("ligaments") or [])
        out = []
        for lid, rec in self.plan.kind("ligaments").items():
            if rec.get("side") not in (None, side):
                continue
            if rec.get("joint") not in (j["base"], joint) and rec["base"] not in named:
                continue
            for k, b in enumerate(rec.get("bundles") or []):
                name = f"ligament:{lid}" + (f"/{b['name']}" if b.get("name") else (f"/{k}" if len(rec["bundles"]) > 1 else ""))
                limit = number(b.get("strain_limit"), self.res)
                if limit is None or not b.get("from") or not b.get("to"):
                    self.warn(f"{name}: a bundle needs from, to and strain_limit; skipped.")
                    continue
                try:
                    refs = [self._ref(r, rec.get("side") or side) for r in [b["from"], *(b.get("via") or []), b["to"]]]
                    rest = self._path(self.skel, refs, posed=False)
                except PlanError as e:
                    self.warn(f"{name}: {e} Skipped.")
                    continue
                L0 = rest * (1.0 + (number(b.get("strain_rest"), self.res) or 0.0))
                slack = float(self.res.get("flex.slack", 1.0))
                out.append((name, refs, L0 * (1.0 + limit * slack)))
        self._lig[joint] = out
        return out

    # ---------------------------------------------------------------------------------------------------------- muscles

    def muscle_limits(self, joint: str) -> list[tuple[str, str, float]]:
        """(limiter name, muscle id, maximal length) of the muscles crossing the joint."""
        if self.muscles is None:
            return []
        if self._mus_ref is None:
            # per head (H,): a multi-head muscle limits when any of its heads reaches its own maximal length
            self._mus_ref = {k: torch.as_tensor(v).detach().to(torch.float64).reshape(-1)
                             for k, v in self.muscles.muscle_lengths(self.plan, self.res, rest_skeleton(self.skel)).items()}
            self._mus = {}
        if joint in self._mus:
            return self._mus[joint]
        records = self.plan.kind("muscles")
        bases = self.plan.bases("muscles")
        side = self.plan.joints.get(joint, {}).get("side")
        out = []
        for base in self.muscles.crossing(self.plan, joint) or []:
            # `crossing` names bases; the lengths are per instance: a sided joint's own side, a midline joint every side
            insts = [k for k, r in records.items() if r.get("base", k) == base and (side is None or r.get("side") in (None, side))]
            for mid in insts or [base]:
                rec = records.get(mid) or bases.get(base)
                factor = number(((rec or {}).get("limits") or {}).get("max_length_factor"), self.res)
                if factor is None or mid not in self._mus_ref:
                    self.warn(f"muscle:{mid}: no reference length or limits.max_length_factor; skipped.")
                    continue
                m = factor * float(self.res.get("flex.muscle", 1.0))
                # the flexibility class's per-group multipliers are keyed by role (homology: hamstrings, adductors,
                # iliopsoas), falling back to the record's hypertrophy group
                for key in (rec.get("homology"), rec.get("group")):
                    if key and f"flex.{key}" in self.res.ns:
                        m *= float(self.res.ns[f"flex.{key}"])
                        break
                out.append((f"muscle:{mid}", mid, self._mus_ref[mid] * m))
        self._mus[joint] = out
        return out

    # ----------------------------------------------------------------------------------------------------- bony contact

    def samples(self, bone: str, joint: str, reach: float) -> Tensor:
        """Surface points of a bone (its local frame) within `reach` of the joint center, from a projected lattice."""
        key = (bone, joint)
        if key in self._samples:
            return self._samples[key]
        b = self.bones[bone]
        node = b.world.child
        dtype = b.M.dtype
        c = frames.apply(frames.inverse(self.skel.rest[bone]), self.skel.rest[self.child[joint]][:3, 3])
        lo, hi = node.bounds()
        lo = torch.maximum(lo.clamp(-F.FAR, F.FAR), c.detach().cpu().to(torch.float64) - reach)
        hi = torch.minimum(hi.clamp(-F.FAR, F.FAR), c.detach().cpu().to(torch.float64) + reach)
        if bool((hi <= lo).any()):
            self._samples[key] = torch.zeros((0, 3), dtype=dtype)
            return self._samples[key]
        h = self.spacing
        while math.prod(int(math.ceil(float(hi[i] - lo[i]) / h)) + 1 for i in range(3)) > MAX_LATTICE:
            h *= 1.25
        grid, _ = F.grid_points(lo, hi, h, dtype=dtype)
        with torch.no_grad():
            d = F.evaluate(node, grid, band=2 * h)
            near = grid[d.abs() < h]
            if near.shape[0] == 0:
                pts = near
            else:
                pts = F.project(node, near, iterations=8, band=4 * h, step_limit=h)
                ok = (F.evaluate(node, pts, band=h).abs() < 0.3) & ((pts - c.to(dtype)).abs().max(-1).values <= reach)
                pts = pts[ok]
        self._samples[key] = pts
        return pts

    def contact(self, joint: str) -> tuple[list[tuple[str, str]], float, float]:
        """(moving, static) bone pairs, the cartilage allowance and the sampling reach of a joint."""
        if joint in self._contact:
            return self._contact[joint]
        j = self.plan.joints[joint]
        names, insts = [j["parent"], j["child"], *(j.get("contact_bones") or [])], []
        for base in names:
            try:
                inst = base if base in self.plan.bones else bone_instance(self.plan, base, j.get("side"))
            except PlanError as e:
                self.warn(f"{joint}: {e}")
                continue
            if inst in self.bones and inst not in insts:
                insts.append(inst)
        sub = set(self.subtree(self.child[joint]))
        pairs = [(m, s) for m in insts if m in sub for s in insts if s not in sub]
        allow = number(j.get("cartilage_mm"), self.res)
        reach = number(j.get("contact_reach"), self.res)
        self._contact[joint] = (pairs, CARTILAGE_MM if allow is None else allow, CONTACT_REACH if reach is None else reach)
        return self._contact[joint]

    def _depths(self, skel: Skeleton, joint: str, a: str, b: str) -> Tensor:
        """Penetration depth (mm, positive inside) of bone `a`'s samples in bone `b`'s field, in the skeleton's pose."""
        _, allow, reach = self.contact(joint)
        pts = self.samples(a, joint, reach)
        if pts.shape[0] == 0:
            return pts.new_zeros(0)
        M = (frames.inverse(skel.bones[b]) @ skel.bones[a]).to(pts.dtype)
        node = self.bones[b].world.child
        return -F.evaluate(node, frames.apply(M, pts), band=max(allow, ARTICULAR_GAP) + 1.0)  # exact out past the gap

    # ------------------------------------------------------------------------------------------------------------ sweep

    def dof_range(self, joint: str, dof: str) -> dict[str, Any]:
        """The derived range of one DOF from the skeleton's pose: {joint, dof, unit, lo, hi, limiter_lo, limiter_hi, norm,
        trained}."""
        key = (joint, dof)
        if key in self.ranges:
            return self.ranges[key]
        if joint not in self.plan.joints:
            raise PlanError(f"No joint instance {joint!r}.")
        j = self.plan.joints[joint]
        d = dof_of(j, dof)
        norm, trained = pair(d.get("norm"), self.res.sex), pair(d.get("trained"), self.res.sex)
        ligs, muscles = self.ligaments(joint), self.muscle_limits(joint)
        pairs, allow, _ = self.contact(joint)
        base = self.skel
        held = dict(base.pose.get(joint, {}))
        start = float(held.get(dof, 0.0))
        out: dict[str, Any] = {"joint": joint, "dof": dof, "unit": "mm" if d.get("axis") in ("TX", "TY", "TZ") else "deg",
                               "norm": norm, "trained": trained}
        with torch.no_grad():
            # contact is impingement: a sample within ARTICULAR_GAP of its partner where the sweep starts (or inside it) is
            # joint surface, which slides on its partner (the generated surfaces are not congruent, so their overlap
            # changes as the joint turns); a sample clear of it at the start ends the sweep once it sinks past the cartilage
            # allowance (a neck on a rim, the coronoid in its fossa)
            masks = [(a, b, self._depths(base, joint, a, b) < -ARTICULAR_GAP, f"contact:{m}|{s}")
                     for m, s in pairs for a, b in ((m, s), (s, m))]
            # a ligament or muscle ends the sweep only while the motion stretches it: one already past its limit where the
            # sweep starts (the hamstrings with the hip flexed) does not stop a motion that slackens it
            lig_start = {name: self._path(base, refs, posed=True) for name, refs, _ in ligs}
            mus_start = {}
            if muscles:
                l0 = self.muscles.muscle_lengths(self.plan, self.res, base)
                mus_start = {mid: torch.as_tensor(l0[mid]).detach().to(torch.float64).reshape(-1) for _, mid, _ in muscles if mid in l0}

            def limiter(sk: Skeleton) -> str | None:
                for name, refs, Lmax in ligs:
                    length = self._path(sk, refs, posed=True)
                    if length >= Lmax and length > lig_start[name] + STRETCH_EPS:
                        return name
                for a, b, clear, name in masks:
                    depth = self._depths(sk, joint, a, b)
                    if depth.numel() and bool((depth[clear] > allow).any()):
                        return name
                if muscles:
                    lengths = self.muscles.muscle_lengths(self.plan, self.res, sk)
                    for name, mid, Lmax in muscles:
                        if mid not in lengths:
                            continue
                        now = torch.as_tensor(lengths[mid]).detach().to(torch.float64).reshape(-1)
                        if bool(((now >= Lmax) & (now > mus_start.get(mid, now) + STRETCH_EPS)).any()):
                            return name
                return None

            # the joints this DOF drives (its readable coupling rules: the scapula turning with arm elevation) follow it
            side = j.get("side")
            couples = []
            for rule in j.get("coupling") or []:
                if (isinstance(rule, dict) and rule.get("from") == dof and {"joint", "dof"} <= set(rule)
                        and ("ratio" in rule or "rhythm" in rule)):
                    inst = f"{rule['joint']}_{side}" if side and f"{rule['joint']}_{side}" in self.plan.joints else rule["joint"]
                    if inst in self.plan.joints:
                        couples.append((inst, rule["dof"], rule))

            def posed(theta: float) -> Skeleton:
                sk, own = base, {}
                for inst, cdof, rule in couples:
                    value = float(base.pose.get(inst, {}).get(cdof, 0.0)) + coupled_part(rule, theta) - coupled_part(rule, start)
                    if inst == joint:
                        own[cdof] = value  # a rule on the joint's own DOFs: the humerus turning out as the arm rises
                        continue
                    angles = dict(sk.pose.get(inst, {}))
                    angles[cdof] = value
                    sk = self.moved(sk, inst, angles)
                return self.moved(sk, joint, {**held, **own, dof: theta})

            def held_back(sk: Skeleton) -> bool:
                return limited(j, sk.pose[joint], self.res.ns)

            for sign, end in ((1, "hi"), (-1, "lo")):
                bound = (norm[1] if sign > 0 else norm[0]) if norm else sign * FREE
                if trained:
                    # a trained body may pass the norm: the sweep runs past whichever reaches further
                    t = trained[1] if sign > 0 else trained[0]
                    bound = t if sign * t > sign * bound else bound
                cap = CAP * bound
                reached, why = start, "cap"
                k = 1
                while sign * (start + sign * k * STEP) <= sign * cap + 1e-9 and k * STEP <= 360.0:
                    theta = start + sign * k * STEP
                    step = posed(theta)
                    hit = f"type:{j['type']}" if held_back(step) else limiter(step)
                    if hit:
                        why = hit
                        break
                    reached = theta
                    k += 1
                out[end], out[f"limiter_{end}"] = reached, why
        self.ranges[key] = out
        return out


def rig_limits(plan: Plan, res: Resolved, skel: Skeleton) -> dict[str, Any]:
    """What the Blender rig reads beyond the frames (skeleton.json `joints[id].type` / `limits` and `ligaments`): per joint the type
    and `joint_limits` (hinge and pivot bounds with the locked DOFs, a ball joint's swing cone and twist), and per ligament bundle
    the attachment points (posed world mm, `bone.landmark` and the point) with its resting path length and its slack length (the
    longest path the bundle allows: rest length × (1 + strain_rest) × (1 + strain_limit × flex.slack)), for Limit Distance
    constraints. The same bundles `Rom` stops a sweep with."""
    rom = Rom(plan, res, skel)
    joints = {jid: {"type": j.get("type"), "limits": joint_limits(j, res.ns)} for jid, j in plan.joints.items()}
    out: list[dict[str, Any]] = []
    for jid in plan.joints:
        for name, refs, longest in rom.ligaments(jid):
            pts = [skel.landmark(r) for r in refs]
            out.append({"id": name.removeprefix("ligament:"), "joint": jid, "path": refs, "slack_mm": longest,
                        "rest_mm": rom._path(skel, refs, posed=False),
                        "attachments": [{"ref": r, "bone": r.partition(".")[0], "pos": [float(x) for x in p.detach()]}
                                        for r, p in zip(refs, pts)]})
    return {"joints": joints, "ligaments": out, "warnings": rom.warnings}


def flexibility_card(plan: Plan, res: Resolved, skel: Skeleton, bones: dict[str, Any] | None,
                     progress: Callable[[str, float, float], None] | None = None) -> dict[str, Any]:
    """Every non-fixed DOF's derived range beside its norm, the flexibility class, and the standard tests."""
    rom = Rom(plan, res, skel, bones)
    todo = [(jid, d["name"]) for jid, j in plan.joints.items() if j.get("type") != "fixed" for d in j.get("dofs") or []]
    rows = []
    for i, (jid, dof) in enumerate(todo):
        if progress:
            progress("ranges", i, len(todo))
        rows.append(rom.dof_range(jid, dof))
    card: dict[str, Any] = {"class": res.dials.get("flexibility", "average"), "dofs": rows}
    from .pose import standard_tests  # pose solving reads the card; imported here to keep the modules acyclic at load

    card["tests"] = standard_tests(plan, res, card, skel)
    card["warnings"] = rom.warnings
    return card
