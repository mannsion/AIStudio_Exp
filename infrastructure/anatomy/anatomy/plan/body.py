"""A body grown from a plan: bones, muscles, shaping volumes, fat and skin as nested fields, the segment coordinates the
soft-tissue data is placed with, and the body's measurements (docs/design.md §6 steps 3–7 and 11, spec/geometry.md §1,
spec/soft-tissue.md).

Layers nest by construction: `inner` is the hard union of every bone, muscle and volume; `fat` is, when the plan has an
envelope (the fat kind's meta `envelope`), the soft-tissue envelope's fat surface (anatomy/plan/envelope.py: the tissue
closed per segment, offset by the fat thickness and smoothed, on a grid) with the exact groups (the face's envelope, the
breasts) blended in over their own analytic fat; without one, that tissue smooth-unioned (the blend radius grows with the fat
thickness) and offset by the fat thickness field (anatomy/plan/fat.py). `skin` is the fat offset by the skin thickness
field, with creases carved into both (anatomy/plan/skin.py), on the skin itself. So bone ⊂ inner ⊂ fat ⊂ skin.
The fat thickness is the depot field (anatomy/plan/fat.py) when the plan names depots. Everywhere but the hands and feet the
skin is built inside-out; the designed hands and feet (anatomy/plan/shell) replace it across the wrists and ankles
(`Extremities`). `reskin` lays a new fat surface on a finished build.

Segment coordinates say where soft-tissue data lies without landmarks. A point spec is one of:

- `[x, y, z]`: a world point authored for the left side (x-negated on the right);
- `{"joint": id}` (a joint centre; a base id takes the record's side), `{"landmark": "bone.name"}`;
- `{"segment": [a, b], "t": t, "around": deg, "offset": [x, y, z], "from": "axis" | "outside", "reach": mm}`: `a`, `b` are
  joints (instance ids, or base ids taking the side), bones (their origin), `bone.landmark` names or explicit points; the
  axis point is lerp(a, b, t) (t may lie outside 0..1) plus `offset` (world, left-authored). Without `around` the spec is the
  axis point. With it, the direction lies in the plane perpendicular to the axis: 0° anterior (+Z projected; +Y when the
  axis runs along Z, so a foot's "anterior" is its dorsum), 90° lateral (+X on the left and on the midline, −X on the
  right), 180° posterior, 270° medial; the point is where a ray in that direction meets the inner surface. `"from": "axis"`
  (default) marches out from the axis to the first exit followed by `CLEAR` mm of open space (limbs and solid regions);
  `"outside"` marches in from `reach` mm to the first entry after open space (the trunk and the head, whose cavities are
  hollow). The crossing is bisected and projected onto the surface (field.project), so the point is differentiable in the
  tissue's parameters and the skeleton's dials.

`body_measurements(body)` slices the skin at the ANSUR levels (chest, waist, buttock, mid-thigh, calf maximum, mid upper arm,
neck) on a 0.5 mm grid and measures the closed contour around the level's axis (skimage find_contours), with parts of other
limbs masked by their nearest tissue part; and counts tissue volumes per layer at 2 mm (hierarchically: 8 mm cells that no
layer surface crosses count whole) for masses against the mass dial.
"""
from __future__ import annotations

import copy
import importlib
import importlib.util
import inspect
import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

import torch

from . import field as F, frames
from .bones import Bone, make_bones
from .resolve import Resolved
from .schema import Plan, PlanError
from .skeleton import Skeleton, bone_instance, build_skeleton

if TYPE_CHECKING:  # pragma: no cover
    from .fat import DepotField, Thickness
    from .volumes import Volume

Tensor = torch.Tensor
DT = frames.DTYPE
PARTS = ("bone", "muscle", "volume", "fat", "skin")
STEP = 2.0  # mm between ray samples
CLEAR = 10.0  # mm of open space after an exit that makes it the surface ("from": "axis")
REACH = 400.0  # mm a ray looks along by default
ARM_JOINTS = ("glenohumeral",)  # bones below these joints are the arm / the leg (measurement masks)
LEG_JOINTS = ("hip",)
Progress = Callable[[str, int, int], None]
ARM_GROUPS = ("arms", "forearms")  # muscle groups of the free limbs
LEG_GROUPS = ("thighs", "calves")
EXTREMITY_GROUPS = ("hands", "feet")  # muscle groups under the designed hands and feet (anatomy/plan/shell)
EXTREMITY_TAGS = frozenset({"pulp", "pad"})  # volumes under them


# ---------------------------------------------------------------------------------------------------------------- points


def _value(skel: Skeleton, v) -> Tensor:
    return v.to(DT) if isinstance(v, Tensor) else skel.res.value(v).to(DT)


def _explicit(skel: Skeleton, v, side: str | None) -> Tensor:
    p = _value(skel, v)
    return frames.mirror_point(p) if side == "R" else p


def named_point(skel: Skeleton, name: str, side: str | None = None) -> Tensor:
    """A joint centre (instance id, or base id + side; posed), a bone origin, or `bone.landmark` (world, mm)."""
    for j in (name, f"{name}_{side}" if side else None):
        if j and j in skel.joints:
            return skel.joints[j][:3, 3]
    if "." in name:
        bone, _, lm = name.partition(".")
        inst = bone_instance(skel.plan, bone, side)
        if side == "R" and skel.plan.get("bones", inst).get("side") is None:
            # a midline bone's landmarks are authored for the left: the right side's is its mirror in the bone's frame
            local = skel.landmarks.get(inst, {}).get(lm)
            if local is None:
                from .skeleton import anchor_local
                local = anchor_local(skel.plan, skel.res, inst, lm)[:3, 3]
            return frames.apply(skel.bones[inst], frames.mirror_point(local))
        return skel.landmark(f"{inst}.{lm}")
    for b in (name, f"{name}_{side}" if side else None):
        if b and b in skel.bones:
            return skel.bones[b][:3, 3]
    raise PlanError(f"{name!r} is neither a joint, a bone nor a landmark of this body{' (side ' + side + ')' if side else ''}.")


def _item(skel: Skeleton, item, side: str | None) -> Tensor:
    if isinstance(item, str):
        return named_point(skel, item, side)
    if isinstance(item, (list, tuple)) and len(item) == 3:
        return _explicit(skel, item, side)
    raise PlanError(f"A segment end is a joint, bone or landmark name or an [x, y, z] point, not {item!r}.")


def segment_axis(skel: Skeleton, seg, t, side: str | None = None, offset=None) -> tuple[Tensor, Tensor, Tensor]:
    """The axis point lerp(a, b, t) (+ offset) of a segment and its two ends."""
    if not isinstance(seg, (list, tuple)) or len(seg) != 2:
        raise PlanError(f"A segment is [a, b], not {seg!r}.")
    a, b = _item(skel, seg[0], side), _item(skel, seg[1], side)
    p = a + _value(skel, t) * (b - a)
    if offset is not None:
        p = p + _explicit(skel, offset, side)
    return p, a, b


def segment_frame(a: Tensor, b: Tensor, side: str | None = None) -> tuple[Tensor, Tensor, Tensor]:
    """Unit axis (a → b), anterior and lateral directions of a segment (see the module docstring)."""
    axis = b - a
    axis = axis / torch.sqrt(torch.clamp((axis * axis).sum(), min=1e-18))
    ex, ey, ez = (torch.eye(3, dtype=axis.dtype)[i] for i in range(3))
    ant = ez - (ez @ axis) * axis
    alt = ey - (ey @ axis) * axis
    weak = torch.sqrt((ant * ant).sum()) < 0.2
    ant = torch.where(weak, alt, ant)
    ant = ant / torch.sqrt(torch.clamp((ant * ant).sum(), min=1e-18))
    lat = torch.linalg.cross(axis, ant)
    sgn = -1.0 if side == "R" else 1.0
    lat = lat * torch.where((lat @ ex) * sgn < 0, -1.0, 1.0)
    return axis, ant, lat


def surface_on_rays(node: F.Node, origins: Tensor, dirs: Tensor, reach=REACH, inward=False, *, step: float = STEP,
                    clear: float = CLEAR, project: bool = True) -> Tensor:
    """Where rays `origins + r·dirs` (r in [0, reach]) meet a field's surface: the first exit followed by `clear` mm outside
    (outward), or, with `inward` (per ray or for all), the first entry after open space marching in from `reach`. A ray with
    no crossing keeps its sample nearest the surface (or `reach` when it is inside throughout). The crossing is bisected, then
    projected onto the surface so the result is differentiable in the origins, directions and the field's parameters."""
    o, d = origins.to(DT), dirs.to(DT)
    n = o.shape[0]
    if n == 0:
        return o
    R = torch.as_tensor(reach, dtype=DT).detach().expand(n)
    inw = torch.as_tensor(inward, dtype=torch.bool).expand(n)
    rows = torch.arange(n)
    with torch.no_grad():
        o0, d0 = o.detach(), d.detach()
        S = int(math.ceil(float(R.max()) / step)) + 1
        s = torch.arange(S, dtype=DT) * step
        r = torch.where(inw[:, None], R[:, None] - s[None], s[None].expand(n, S))
        valid = (r >= -1e-9) & (r <= R[:, None] + 1e-9)
        r = torch.minimum(torch.clamp(r, min=0.0), R[:, None])
        f = F.evaluate(node, (o0[:, None, :] + r[..., None] * d0[:, None, :]).reshape(-1, 3), 4 * step).reshape(n, S)
        inside = (f <= 0) & valid
        outside = (~inside) & valid
        # outward: inside at i and free for the next m samples (past the reach counts as free)
        m = max(1, int(math.ceil(clear / step)))
        free = torch.cat([(~inside).to(torch.int64), torch.ones(n, m, dtype=torch.int64)], 1)
        cs = torch.cat([torch.zeros(n, 1, dtype=torch.int64), free.cumsum(1)], 1)
        run = cs[:, m + 1:m + 1 + S] - cs[:, 1:1 + S]
        exits = inside & (run == m) & (torch.arange(S) < S - 1)[None]
        # inward: inside at j with an outside sample before it
        seen = (outside.to(torch.int64).cumsum(1) - outside.to(torch.int64)) > 0
        entries = inside & seen
        cand = torch.where(inw[:, None], entries, exits)
        has = cand.any(1)
        first = torch.where(has, cand.to(torch.int64).argmax(1), torch.zeros(n, dtype=torch.int64))
        other = torch.clamp(torch.where(inw, first - 1, first + 1), 0, S - 1)
        lo, hi = r[rows, first], r[rows, other]  # inside, outside
        nearest = torch.where(valid, f.abs(), torch.full_like(f, float("inf"))).argmin(1)
        fallback = torch.where(outside.any(1), r[rows, nearest], R)
        t_sub1 = torch.linspace(0.0, 1.0, 17, dtype=DT)[1:-1]
        r_sub1 = lo[:, None] + t_sub1[None, :] * (hi - lo)[:, None]
        f_sub1 = F.evaluate(node, (o0[:, None, :] + r_sub1[..., None] * d0[:, None, :]).reshape(-1, 3), 4 * step).reshape(n, 15)
        r17 = torch.cat([lo[:, None], r_sub1, hi[:, None]], dim=1)
        ins17 = torch.cat([torch.ones(n, 1, dtype=torch.bool), f_sub1 <= 0, torch.zeros(n, 1, dtype=torch.bool)], dim=1)
        cross1 = ins17[:, :-1] & ~ins17[:, 1:]
        k1 = torch.where(cross1.any(1), cross1.to(torch.int64).argmax(1), torch.full((n,), 7, dtype=torch.int64))
        lo, hi = r17[rows, k1], r17[rows, k1 + 1]

        t_sub2 = torch.linspace(0.0, 1.0, 17, dtype=DT)
        r17_2 = lo[:, None] + t_sub2[None, :] * (hi - lo)[:, None]
        f17_2 = F.evaluate(node, (o0[:, None, :] + r17_2[..., None] * d0[:, None, :]).reshape(-1, 3), 4 * step).reshape(n, 17)
        ins17_2 = f17_2 <= 0
        cross2 = ins17_2[:, :-1] & ~ins17_2[:, 1:]
        k2 = torch.where(cross2.any(1), cross2.to(torch.int64).argmax(1), torch.full((n,), 8, dtype=torch.int64))
        r_a, r_b = r17_2[rows, k2], r17_2[rows, k2 + 1]
        f_a, f_b = f17_2[rows, k2], f17_2[rows, k2 + 1]
        denom = f_b - f_a
        alpha = torch.where(denom.abs() > 1e-12, torch.clamp(-f_a / torch.where(denom.abs() > 1e-12, denom, torch.ones_like(denom)), 0.0, 1.0),
                            torch.full_like(denom, 0.5))
        r_root = r_a + alpha * (r_b - r_a)
        rr = torch.where(has, r_root, fallback)
    p = o + rr[:, None] * d
    if not project:
        return p
    all_hit = bool(has.all())
    if not torch.is_grad_enabled() and all_hit:
        return p
    return F.project(node, p, iterations=1 if all_hit else 3, band=4 * step + 10.0, step_limit=2 * step)


def points_at(skel: Skeleton, inner: F.Node | None, items: Sequence[tuple[Any, str | None]]) -> Tensor:
    """World points (N, 3) of point specs (see the module docstring), each with its side; rays are marched together."""
    out: list[Tensor | None] = [None] * len(items)
    rays: list[tuple[int, Tensor, Tensor, float, bool]] = []
    for i, (spec, side) in enumerate(items):
        if isinstance(spec, (list, tuple)):
            out[i] = _explicit(skel, spec, side)
        elif isinstance(spec, Mapping) and "joint" in spec:
            out[i] = named_point(skel, spec["joint"], side)
        elif isinstance(spec, Mapping) and "landmark" in spec:
            if "." not in spec["landmark"]:
                raise PlanError(f"A landmark is `bone.name`, not {spec['landmark']!r}.")
            out[i] = named_point(skel, spec["landmark"], side)
        elif isinstance(spec, Mapping) and "segment" in spec:
            p, a, b = segment_axis(skel, spec["segment"], spec.get("t", 0.5), side, spec.get("offset"))
            if spec.get("around") is None:
                out[i] = p
                continue
            if inner is None:
                raise PlanError(f"The point {spec!r} lies on the inner tissue, which is not built.")
            mode = spec.get("from", "axis")
            if mode not in ("axis", "outside"):
                raise PlanError(f"`from` is 'axis' or 'outside', not {mode!r}.")
            _, ant, lat = segment_frame(a, b, side)
            th = _value(skel, spec["around"]) * (math.pi / 180.0)
            d = torch.cos(th) * ant + torch.sin(th) * lat
            rays.append((i, p, d, float(_value(skel, spec.get("reach", REACH))), mode == "outside"))
        else:
            raise PlanError(f"Unknown point spec {spec!r}: a point, joint, landmark or segment.")
    if rays:
        pts = surface_on_rays(inner, torch.stack([r[1] for r in rays]), torch.stack([r[2] for r in rays]),
                              torch.tensor([r[3] for r in rays], dtype=DT), torch.tensor([r[4] for r in rays]))
        for k, ray in enumerate(rays):
            out[ray[0]] = pts[k]
    return torch.stack(out) if out else torch.zeros(0, 3, dtype=DT)


def point_spec_issues(spec, where: str) -> list[str]:
    """What is wrong with a point spec's shape, in words (names are checked when the body is built)."""
    if isinstance(spec, (list, tuple)):
        return [] if len(spec) == 3 else [f"{where}: a point is [x, y, z]."]
    if not isinstance(spec, Mapping):
        return [f"{where}: a point spec is [x, y, z], {{joint}}, {{landmark}} or {{segment, t, around}}."]
    if "joint" in spec or "landmark" in spec:
        return []
    if "segment" not in spec:
        return [f"{where}: a point spec is [x, y, z], {{joint}}, {{landmark}} or {{segment, t, around}}."]
    issues = []
    seg = spec["segment"]
    if not isinstance(seg, (list, tuple)) or len(seg) != 2:
        issues.append(f"{where}: `segment` is [a, b].")
    if spec.get("from", "axis") not in ("axis", "outside"):
        issues.append(f"{where}: `from` is 'axis' or 'outside'.")
    return issues


def point_at(skel: Skeleton, inner: F.Node | None, spec, side: str | None = None) -> Tensor:
    return points_at(skel, inner, [(spec, side)])[0]


def segment_point(skel: Skeleton, inner: F.Node, seg, t, around_deg, side: str | None = None, *, offset=None,
                  mode: str = "axis", reach: float = REACH) -> Tensor:
    """The world point on the inner surface at segment coordinates (seg, t, around) (see the module docstring)."""
    spec = {"segment": seg, "t": t, "around": around_deg, "from": mode, "reach": reach}
    if offset is not None:
        spec["offset"] = offset
    return point_at(skel, inner, spec, side)


def frame_at(skel: Skeleton, spec, side: str | None = None) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """(point, axis, anterior, lateral) of a spec: a segment's axis point and frame, else the point with world axes."""
    if isinstance(spec, Mapping) and "segment" in spec:
        p, a, b = segment_axis(skel, spec["segment"], spec.get("t", 0.5), side, spec.get("offset"))
        return (p, *segment_frame(a, b, side))
    p = point_at(skel, None, spec, side)
    e = torch.eye(3, dtype=DT)
    return p, e[1], e[2], e[0] * (-1.0 if side == "R" else 1.0)


# ---------------------------------------------------------------------------------------------------------------- the body


@dataclass
class Part:
    """One tissue child of the body: what the layers union and the labels name."""
    id: str
    node: F.Node
    layer: str  # bone | muscle | volume
    region: str  # trunk | arm | leg
    side: str | None


@dataclass
class Body:
    plan: Plan
    res: Resolved
    skel: Skeleton
    bones: dict[str, Bone]
    muscles: dict[str, Any]
    volumes: dict[str, "Volume"]
    layers: dict[str, F.Node]  # bone, muscle, volume, inner, fat, skin (the parts built)
    skin: F.Node | None
    fat_thickness: "Thickness | DepotField | None"
    skin_thickness: "Thickness | None" = None
    creases: F.Node | None = None
    parts: list[Part] = field(default_factory=list)
    envelope: Any = None  # anatomy/plan/envelope.py Envelope when the plan has one

    @property
    def outer(self) -> F.Node:
        for name in ("skin", "fat", "inner"):
            if name in self.layers:
                return self.layers[name]
        raise PlanError("The body has no layers.")

    def labels(self, points: Tensor, band: float = 60.0) -> dict[str, list[str | None]]:
        """For each point the nearest part per layer (`bone`, `muscle`, `volume`, `tissue`: any of them; None where nothing is
        within `band`) and the nearest fat and skin region (`fat_region`, `skin_region`: the closest thickness anchor)."""
        p = points.to(DT)
        out: dict[str, list[str | None]] = {}
        with torch.no_grad():
            groups = {name: [q for q in self.parts if q.layer == name] for name in ("bone", "muscle", "volume")}
            groups["tissue"] = self.parts
            for name, parts in groups.items():
                if not parts:
                    out[name] = [None] * p.shape[0]
                    continue
                which, _ = F.Union([q.node for q in parts]).nearest(p, band)
                out[name] = [parts[i].id if i >= 0 else None for i in which.tolist()]
            for name, t in (("fat_region", self.fat_thickness), ("skin_region", self.skin_thickness)):
                # a depot field names its anchors by depot (`names[inst_of[i]]`), a thickness field by region (`ids`)
                ids = getattr(t, "ids", None) or ([t.names[i] for i in t.inst_of.tolist()] if hasattr(t, "inst_of") else None)
                if t is None or not ids:
                    continue
                d = torch.cdist(p, t.anchors.detach().to(DT))
                out[name] = [ids[i] for i in d.argmin(1).tolist()]
        return out


def _muscle_builder() -> Callable | None:
    """`anatomy.plan.muscles.build_muscles(plan, res, skel, wrap, dtype)` when that module exists (an error inside it
    propagates; a missing module is None)."""
    if importlib.util.find_spec(f"{__package__}.muscles") is None:
        return None
    return importlib.import_module(f"{__package__}.muscles").build_muscles


def _bone_region(skel: Skeleton, bone: str) -> str:
    parent_of = {c: p for p, cs in skel.children.items() for c in cs}
    b = bone
    while b in skel.parent_joint:
        base = skel.plan.get("joints", skel.parent_joint[b])["base"]
        if base in ARM_JOINTS:
            return "arm"
        if base in LEG_JOINTS:
            return "leg"
        b = parent_of.get(b)
        if b is None:
            break
    return "trunk"


def _muscle_side(mid: str, m: Any) -> str | None:
    side = getattr(m, "side", None)
    if side in ("L", "R"):
        return side
    return mid[-1] if mid[-2:] in ("_L", "_R") else None


SURFACE_TAGS = frozenset({"surface", "bare", "nail"})
CARVE_K = 0.5  # mm: how a carved opening rounds into the skin when its volume names no `carve_k`


def _carve_k(carves) -> float:
    return max(float(v.meta.get("carve_k", CARVE_K)) for v in carves)


def join_surfaces(skin: F.Node, surfaces) -> F.Node:
    """The skin with the parts authored at their outer surface: those that name a `blend` (mm: the nose, the ears) blend in
    with that radius, the rest (genital surfaces, globes, teeth) join as they are, kept apart by construction."""
    blended = [v for v in surfaces if v.meta.get("blend")]
    exact = [v.node for v in surfaces if not v.meta.get("blend")]
    if blended:
        skin = F.Union([skin, *[v.node for v in blended]], k=max(float(v.meta["blend"]) for v in blended))
    return F.Union([skin, *exact]) if exact else skin


def soft_of(skin: F.Node, surfaces) -> F.Node:
    """What a depth is measured to: the joined skin (`join_surfaces`) without its `bare` parts (globes, teeth, gums, tongue,
    cartilage), which lie under or inside it. The nodes are shared, so it reads every calibrated part as it is."""
    bare = {id(v.node) for v in surfaces if "bare" in v.tags}
    if not bare or not isinstance(skin, F.Union):
        return skin
    kids = [c for c in skin.children if id(c) not in bare]
    return F.Union(kids, k=skin.k) if len(kids) != len(skin.children) else skin


CALIBRATION_ROUNDS = 4
CALIBRATION_TOLERANCE = 0.3  # mm


def calibrate_volumes(volumes, soft: F.Node, rounds: int = CALIBRATION_ROUNDS, tol: float = CALIBRATION_TOLERANCE) -> float | None:
    """Let every volume that targets measured skin depths (`Volume.calibrate`, the face's soft envelope) re-tune itself
    against the composed soft tissue until its largest error is under `tol` mm or `rounds` pass; the composed fields read
    the tuned values in place. Returns the last largest error (None when no volume calibrates)."""
    hooks = [v.calibrate for v in volumes if getattr(v, "calibrate", None) is not None]
    worst = None
    for _ in range(rounds if hooks else 0):
        worst = max(h(soft) for h in hooks)
        F.clear_bounds(soft)
        if worst < tol:
            break
    return worst


def finalize_volumes(volumes, composed: F.Node) -> None:
    """Let every volume refined after its calibration (`Volume.finalize`, the face's faired envelope) replace its field in
    place; `composed` (the skin over them) forgets the bounds it cached."""
    hooks = [v.finalize for v in volumes if getattr(v, "finalize", None) is not None]
    for h in hooks:
        h()
    if hooks:
        F.clear_bounds(composed)


STEPS = ("skeleton", "muscles", "soft")  # the resumable steps of a body, in order


@dataclass
class BodyBuild:
    """What the steps of a body made so far (`grow`): the skeleton and bones; then the muscles; then the shaping volumes, the
    fat envelope, the skin and the layers. `done` names the finished steps. A step returns a new build and leaves the one it
    resumed untouched, so a cached build can be resumed again."""
    plan: Plan
    res: Resolved
    skel: Skeleton
    bones: dict[str, Bone]
    tissue: list[Part]
    bone_layer: F.Node
    muscles: dict[str, Any] = field(default_factory=dict)
    volumes: dict[str, Any] = field(default_factory=dict)
    surfaces: list[Any] = field(default_factory=list)
    layers: dict[str, F.Node] = field(default_factory=dict)  # the layers the soft step composed
    skin: F.Node | None = None
    fat_thickness: "Thickness | None" = None
    skin_thickness: "Thickness | None" = None
    creases: F.Node | None = None
    envelope: Any = None
    extremities: Any = None  # the designed hands and feet (`Extremities`) when the plan designs them
    fit_report: Any = None  # the inverse fit report when `step_fit` has fitted this build
    done: tuple[str, ...] = ()


def _grow_skeleton(plan: Plan, res: Resolved, pose, dtype: torch.dtype, step: Callable[[str], None]) -> BodyBuild:
    step("skeleton")
    skel = build_skeleton(plan, res, pose)
    step("bones")
    bones = make_bones(plan, res, skel, dtype)
    tissue: list[Part] = [Part(b, bone.world, "bone", _bone_region(skel, b), plan.get("bones", b).get("side"))
                          for b, bone in bones.items()]
    bone_layer = F.Union([q.node for q in tissue]).named("bone", layer="bone")
    return BodyBuild(plan, res, skel, bones, tissue, bone_layer, done=("skeleton",))


def _current(base: BodyBuild, res: Resolved) -> BodyBuild:
    """A resumed build read with this run's resolved dials: the steps before kept what they made (their dials are the same
    by the cache's keys), the steps after read every dial as it is now."""
    return base if base.res is res else replace(base, res=res, skel=replace(base.skel, res=res))


def _grow_muscles(base: BodyBuild, res: Resolved, parts: Sequence[str], dtype: torch.dtype, progress: Progress | None,
                  step: Callable[[str], None]) -> BodyBuild:
    base = _current(base, res)
    plan = base.plan
    muscles: dict[str, Any] = {}
    if "muscle" in parts and plan.kind("muscles"):
        step("muscles")
        builder = _muscle_builder()
        if builder is None:
            raise PlanError("The plan has muscle records but anatomy/plan/muscles.py (build_muscles) does not exist.")
        takes = "progress" in inspect.signature(builder).parameters
        muscles = dict(builder(plan, res, base.skel, base.bone_layer, dtype, progress=progress) if takes
                       else builder(plan, res, base.skel, base.bone_layer, dtype))
    tissue = list(base.tissue)
    for mid, m in muscles.items():
        group = getattr(m, "group", None)
        region = "arm" if group in ARM_GROUPS else "leg" if group in LEG_GROUPS else "trunk"
        tissue.append(Part(mid, m.node, "muscle", region, _muscle_side(mid, m)))
    return replace(base, tissue=tissue, muscles=muscles, done=(*base.done, "muscles"))


@dataclass
class Extremities:
    """The designed hands and feet (anatomy/plan/shell/hand.py, foot.py) that replace the inside-out skin at the wrists and
    ankles: `node` is their union, `weight` the share of them at a point (anatomy/plan/shell/join.py `Ends`)."""
    node: F.Node
    weight: F.Scalar


def _extremities(plan: Plan, res: Resolved, skel: Skeleton) -> Extremities | None:
    """The hands and the feet when the plan designs them, sized by the proportions' hands and feet dials (None otherwise)."""
    from .shell import foot as FO, hand as HA
    from .shell.join import Ends

    hs, fs = HA.design(plan), FO.design(plan)
    if not (hs or fs):
        return None
    dial = lambda name: float(res.get(f"dial.{name}") or 1.0)
    h_dials: dict[str, float] = {"hand_size": dial("hands")}
    f_dials: dict[str, float] = {"foot_size": dial("feet")}
    if (plan.folder / "derived" / "ansur.json").is_file():
        from .targets import targets as body_targets
        tg = body_targets(plan, res)
        if "wrist" in tg:
            h_dials["wrist_girth"] = float(tg["wrist"].value)
        if "ankle" in tg:
            f_dials["ankle_girth"] = float(tg["ankle"].value)
    hands = [HA.hand(skel, side, hs, h_dials) for side in ("L", "R")] if hs else []
    feet = [FO.foot(skel, side, fs, f_dials) for side in ("L", "R")] if fs else []
    return Extremities(F.Union(hands + feet), Ends(skel, hands, feet))


def _fat_field(plan: Plan, res: Resolved, skel: Skeleton, inner: F.Node, depots: Mapping[str, Tensor] | None):
    """The fat thickness field: the depots (anatomy/plan/fat.py `depot_field`, with `depots` as its amplitudes in mm) when the
    plan names them, else the regional thickness field (a plan without depots has no amplitudes to override)."""
    from .fat import depot_field, thickness_field

    sat = (plan.meta.get("fat") or {}).get("sat")
    if isinstance(sat, dict) and (sat.get("depots") or {}).get("items"):
        return depot_field(plan, res, skel, amplitudes=None if depots is None else dict(depots))
    if depots is not None:
        raise PlanError("Depot amplitudes were given but the plan's fat meta has no `sat.depots`.")
    return thickness_field(plan, res, skel, inner)


def _compose(plan: Plan, res: Resolved, skel: Skeleton, inner: F.Node, fat: F.Node, fat_t, skin_t, volumes: Mapping[str, Any],
             surfaces: Sequence[Any], ext: Extremities | None, enveloped: bool, has_fat: bool, step: Callable[[str], None],
             creases: Any = False, calibrate: bool = True) -> tuple[F.Node | None, F.Node | None, F.Node | None]:
    """(fat layer, skin, creases) over the soft fat surface `fat` (what `_grow_soft` and `reskin` share): the skin is the fat
    offset by the skin thickness with the creases carved in (built on the new surface unless `creases` is a node to reuse),
    the designed hands and feet replace both across the wrists and ankles (`ext`), carves are cut out of both, surfaces join
    the skin, and the volumes that calibrate tune themselves against the composed soft tissue. No `skin_t`: no skin."""
    from .skin import CREASE_K, build_creases, skin_node

    carves = [v for v in volumes.values() if "carve" in v.tags]
    skin = None
    if skin_t is not None:
        raw_skin = skin_node(fat, skin_t)
        if ext is not None:
            from .shell.join import Lerp
            raw_skin = Lerp(raw_skin, ext.node, ext.weight)
        if carves:
            raw_skin = F.Subtract(raw_skin, F.Union([v.node for v in carves]), k=_carve_k(carves))
        raw_skin = join_surfaces(raw_skin, surfaces)
        if creases is False and calibrate:
            step("calibration")
            calibrate_volumes(volumes.values(), soft_of(raw_skin, surfaces))
            finalize_volumes(volumes.values(), raw_skin)
            F.clear_bounds(inner)
            F.clear_bounds(fat)
        step("skin")
        if creases is False:
            # over the envelope a filled hollow puts the skin further out than the layers' thickness: creases sit on the skin
            surface = skin_node(fat, skin_t) if enveloped else None
            creases = build_creases(plan, res, skel, inner, fat_t, skin_t, volumes, surface)
        skin = skin_node(fat, skin_t, creases)
    else:
        creases = None if creases is False else creases
    fat_layer = None
    if has_fat:
        # the creases fold the fat with the skin, so fat ⊂ skin holds in a crease too
        fat_layer = F.Subtract(fat, creases, k=CREASE_K) if creases is not None else fat
        if ext is not None and skin_t is not None:
            from .shell.join import Inset, Lerp
            fat_layer = Lerp(fat_layer, Inset(ext.node, [skin_t]), ext.weight)
        if carves:
            fat_layer = F.Subtract(fat_layer, F.Union([v.node for v in carves]), k=_carve_k(carves))
        fat_layer = fat_layer.named("fat", layer="fat")
    if skin is not None:
        if ext is not None:
            from .shell.join import Lerp
            skin = Lerp(skin, ext.node, ext.weight)
        if carves:
            skin = F.Subtract(skin, F.Union([v.node for v in carves]), k=_carve_k(carves))
        skin = join_surfaces(skin, surfaces)
        if fat_layer is not None:
            F.clear_bounds(fat_layer)
        skin = skin.named("skin", layer="skin")
    return fat_layer, skin, creases


# the live view's draft of the soft step's geometry: a volume and the skin preview are extracted this coarse (mm)
SHOW_VOLUME_MM, SHOW_SKIN_MM = 3.0, 6.0


def show_node(show: Callable[..., None] | None, layer: str, name: str, node: F.Node, voxel: float, replaces: str | None = None) -> None:
    """A field drawn on the live view: its zero surface extracted at `voxel` mm, sent as one part."""
    if show is None or node is None:
        return
    from . import grid

    V, F_ = grid.extract_parts({name: node}, voxel)[name]
    if len(F_):
        show(layer, name, V, F_, replaces=replaces)


def _grow_soft(base: BodyBuild, res: Resolved, parts: Sequence[str], dtype: torch.dtype, progress: Progress | None,
               envelope_voxel: float | None, step: Callable[[str], None], depots: Mapping[str, Tensor] | None = None,
               show: Callable[..., None] | None = None) -> BodyBuild:
    from .envelope import envelope_spec
    from .fat import fat_node
    from .shell.join import Inset
    from .skin import skin_thickness
    from .volumes import build_volumes

    base = _current(base, res)
    plan, skel, bones = base.plan, base.skel, base.bones
    # the envelope clips muscles in place: the build resumed keeps its own muscles and parts
    tissue = [copy.copy(q) for q in base.tissue]
    muscles = {mid: copy.copy(m) for mid, m in base.muscles.items()}
    volumes: dict[str, Any] = {}
    if "volume" in parts and plan.kind("volumes"):
        step("volumes")
        volumes = build_volumes(plan, res, skel, F.Union([q.node for q in tissue]), dtype,
                                made=(lambda vol: show_node(show, "volume", vol.id, vol.node, SHOW_VOLUME_MM)) if show is not None else None)
    # how a volume composes (its tags): `carve` cuts a cavity out of the fat and the skin (lumens, meati, the oral fissure,
    # the nostrils, the eyes' clearance); `surface`/`bare` joins the skin as it is, after the fat and skin offsets (genital
    # surfaces, the eye globes, teeth, gums, tongue); every other volume is inner tissue under the fat
    surfaces = [v for v in volumes.values() if set(v.tags) & SURFACE_TAGS and "carve" not in v.tags]
    for vid, v in volumes.items():
        if "carve" in v.tags or set(v.tags) & SURFACE_TAGS:
            continue
        tissue.append(Part(vid, v.node, "volume", "trunk", v.side))

    if envelope_spec(plan) is not None:
        _clip_under(plan, tissue, muscles, volumes)
    skin_t = ext = None
    if "skin" in parts:
        skin_t = skin_thickness(plan, res, skel, F.Union([q.node for q in tissue]))
        ext = _extremities(plan, res, skel)
    if ext is not None:
        # the designed hands and feet are the skin there: the hand and foot muscles and pads stay under it, and the
        # anatomical nails (the designed ones are in their surface) are left out
        under = Inset(ext.node, [skin_t])
        for q in tissue:
            hands_feet = (q.layer == "muscle" and getattr(muscles.get(q.id), "group", None) in EXTREMITY_GROUPS) or (
                q.layer == "volume" and set(volumes[q.id].tags) & EXTREMITY_TAGS)
            if hands_feet:
                q.node = F.Intersect([q.node, under]).named(q.id, layer=q.layer)
                if q.layer == "muscle":
                    muscles[q.id].node = q.node
        surfaces = [v for v in surfaces if "nail" not in v.tags]
    nodes = [q.node for q in tissue]
    inner = F.Union(nodes).named("inner", layer="inner")
    # a bone a volume wraps whole (the face's soft envelope, the scalp: `meta.encloses`) is under that volume everywhere, so
    # it stays out of the fat layer's blend, where it would only swell the skin above it by the blend's k·ln n
    enclosed = {b for v in volumes.values() for b in v.meta.get("encloses", ())}
    covered = [q.node for q in tissue if not (q.layer == "bone" and q.id in enclosed)]
    layers: dict[str, F.Node] = {
        "bone": base.bone_layer,
        "muscle": F.Union([q.node for q in tissue if q.layer == "muscle"]).named("muscle", layer="muscle"),
        "volume": F.Union([q.node for q in tissue if q.layer == "volume"] + [v.node for v in surfaces]).named("volume", layer="volume"),
        "inner": inner,
    }
    fat_t = None
    fat = inner
    envelope = None
    if "fat" in parts:
        step("fat thickness")
        fat_t = _fat_field(plan, res, skel, inner, depots)
        if envelope_spec(plan) is None:
            fat = fat_node(covered, fat_t)
        else:
            fat, envelope = _enveloped(plan, res, skel, tissue, volumes, muscles, enclosed, bones, fat_t, progress, envelope_voxel, show,
                                       skin_t=skin_t)
    fat_layer, skin, creases = _compose(plan, res, skel, inner, fat, fat_t, skin_t, volumes, surfaces, ext, envelope is not None,
                                        "fat" in parts, step)
    if skin is not None:
        show_node(show, "skin", "skin:preview", skin, SHOW_SKIN_MM, replaces="skin:preview")
    if fat_layer is not None:
        layers["fat"] = fat_layer
    if skin is not None:
        layers["skin"] = skin
    return replace(base, tissue=tissue, muscles=muscles, volumes=volumes, surfaces=surfaces, layers=layers, skin=skin,
                   fat_thickness=fat_t, skin_thickness=skin_t, creases=creases, envelope=envelope, extremities=ext,
                   done=(*base.done, "soft"))


def reskin(build: BodyBuild, fat: F.Node, res: Resolved, *, creases: bool = False, thickness: F.Scalar | None = None,
           step: Callable[[str], None] | None = None) -> BodyBuild:
    """A new build whose fat layer is `fat` (a fat surface grid from `build.envelope.refat(thickness)`; any grid is blended
    with the exact groups' analytic fat as `grow` does, over `thickness`, default the build's own) and whose skin, layers and
    calibrations are composed from it exactly as the soft step composes them: the skin offset, the carves, the surfaces and
    the designed hands and feet. The bones, muscles, volumes and the envelope are the build's own objects, not rebuilt.

    By default the build's creases node and skin thickness are reused (the skin step is then seconds, not minutes, which
    matters when a fit calls it again and again); `creases=True` builds the creases on the new fat surface (once, at the end).
    The volumes that calibrate (the face's envelope) re-tune themselves in place against the new skin, so the build resumed
    from shares that tuning."""
    build = _current(build, res)
    if "soft" not in build.done or build.envelope is None or "inner" not in build.layers:
        raise PlanError("reskin needs a build whose soft step ran over a soft-tissue envelope.")
    plan, skel = build.plan, build.skel
    tissue, volumes = build.tissue, build.volumes
    t = thickness if thickness is not None else build.fat_thickness
    has_skin = build.skin is not None
    skin_t = build.skin_thickness if has_skin else None
    soft = _blend_exact(plan, fat, tissue, volumes, t, skin_t) if isinstance(fat, F.Grid) else fat
    fat_layer, skin, made = _compose(plan, res, skel, build.layers["inner"], soft, t, skin_t,
                                     volumes, build.surfaces, build.extremities, True, True, step or (lambda name: None),
                                     creases=False if creases else build.creases, calibrate=bool(creases))
    layers = dict(build.layers)
    layers["fat"] = fat_layer
    if skin is not None:
        layers["skin"] = skin
    return replace(build, layers=layers, skin=skin, creases=made, fat_thickness=t)


def grow(plan: Plan, res: Resolved, pose: Mapping[str, Mapping[str, Any]] | None, upto: str, *,
         parts: Sequence[str] = PARTS, dtype: torch.dtype = torch.float32, progress: Progress | None = None,
         resume: BodyBuild | None = None, envelope_voxel: float | None = None,
         depots: Mapping[str, Tensor] | None = None, show: Callable[..., None] | None = None) -> BodyBuild:
    """The body's steps (`skeleton`: skeleton and bones; `muscles`; `soft`: volumes, fat, skin) up to and including `upto`.
    A `resume` (the build of the same plan, dials, pose, parts and dtype) keeps the steps it finished and the rest run on
    top of it. `parts` limits what is built as in `build_body`; `envelope_voxel` sets the soft-tissue envelope's grid (mm)
    instead of the plan's. `depots` (depot id → thickness amplitude in mm, every depot of the sex named) replaces the
    amplitudes the dials give (anatomy/plan/fat.py `depot_field`); the plan must name depots. `show(layer, name, V mm, F,
    replaces=None)` sees the soft step's geometry as it is made: each volume as it is built, the envelope's steps
    (anatomy/plan/envelope.py `build_envelope`) and the composed skin (`skin:preview`)."""
    if upto not in STEPS:
        raise PlanError(f"Unknown body step {upto!r}; choose from {', '.join(STEPS)}.")
    unknown = sorted(set(parts) - set(PARTS))
    if unknown:
        raise PlanError(f"Unknown body parts {unknown}; choose from {', '.join(PARTS)}.")

    def step(name: str) -> None:
        if progress is not None:
            progress(f"body: {name}", 0, 1)

    build = resume
    for name in STEPS[:STEPS.index(upto) + 1]:
        if build is not None and name in build.done:
            continue
        if name == "skeleton":
            build = _grow_skeleton(plan, res, pose, dtype, step)
        elif name == "muscles":
            build = _grow_muscles(build, res, parts, dtype, progress, step)
        else:
            build = _grow_soft(build, res, parts, dtype, progress, envelope_voxel, step, depots, show)
    return _current(build, res)


def body_of(build: BodyBuild) -> Body:
    """The `Body` of a build: the layers of the soft step when it ran, else the bones, muscles (no volumes yet) and an inner
    union of what was grown."""
    if "soft" in build.done:
        layers = build.layers
    else:
        layers = {"bone": build.bone_layer}
        muscle = [q.node for q in build.tissue if q.layer == "muscle"]
        if muscle:
            layers["muscle"] = F.Union(muscle).named("muscle", layer="muscle")
        layers["inner"] = F.Union([q.node for q in build.tissue]).named("inner", layer="inner")
    return Body(plan=build.plan, res=build.res, skel=build.skel, bones=build.bones, muscles=build.muscles,
                volumes=build.volumes, layers=layers, skin=build.skin, fat_thickness=build.fat_thickness,
                skin_thickness=build.skin_thickness, creases=build.creases, parts=build.tissue, envelope=build.envelope)


def build_body(plan: Plan, res: Resolved, pose: Mapping[str, Mapping[str, Any]] | None = None, *,
               parts: Sequence[str] = PARTS, dtype: torch.dtype = torch.float32, progress: Progress | None = None,
               envelope_voxel: float | None = None, depots: Mapping[str, Tensor] | None = None) -> Body:
    """The layered body of a resolved plan in a pose (joint instance → {dof: degrees}). `parts` limits what is built:
    without "muscle" or "volume" those layers are empty, without "fat" the skin lies on the inner tissue, without "skin"
    there is no skin layer. Bones are always built (they carry the skeleton's landmarks). `progress(stage, done, total)`
    hears every step (the envelope's passes with their share done); `depots` as in `grow`."""
    return body_of(grow(plan, res, pose, "soft", parts=parts, dtype=dtype, progress=progress, envelope_voxel=envelope_voxel,
                        depots=depots))


def _clip_under(plan: Plan, tissue: list[Part], muscles: Mapping[str, Any], volumes: Mapping[str, Any]) -> None:
    """The muscles of the envelope's under groups and the volumes of its under `volume_tags` clipped `cover_mm` inside the
    volumes they lie in (the face's envelope: its measured depths hold the facial muscles and the buccal fat pad too, so they
    shape its inside, never the skin), in place in the muscles, the volumes and the tissue parts."""
    from .envelope import under_groups, under_volume_tags

    groups, tags, cover = under_groups(plan)
    vtags = under_volume_tags(plan)
    within = [v.node for v in volumes.values() if set(v.tags) & tags and "carve" not in v.tags]
    if not (groups or vtags) or not within:
        return
    room = F.Offset(F.Union(within), -cover) if cover > 0 else F.Union(within)
    clipped = {}
    for mid, m in muscles.items():
        if getattr(m, "group", None) in groups:
            m.node = F.Intersect([m.node, room]).named(mid, layer="muscle")
            clipped[mid] = m.node
    for vid, v in volumes.items():
        if set(v.tags) & vtags and not set(v.tags) & tags:
            v.node = F.Intersect([v.node, room]).named(vid, layer="volume")
            clipped[vid] = v.node
    for q in tissue:
        if q.layer in ("muscle", "volume") and q.id in clipped:
            q.node = clipped[q.id]


def _exact_owned(plan: Plan, volumes: Mapping[str, Any]) -> tuple[list[tuple[set[str], float]], list[set[str]]]:
    """The exact groups of the envelope spec and, per group, the ids of the volumes that carry its tags."""
    from .envelope import exact_groups

    groups = exact_groups(plan)
    owned: list[set[str]] = [set() for _ in groups]
    for vid, v in volumes.items():
        for i, (tags, _) in enumerate(groups):
            if set(v.tags) & tags:
                owned[i].add(vid)
                break
    return groups, owned


def _blend_exact(plan: Plan, fat: F.Node, tissue: Sequence[Part], volumes: Mapping[str, Any], fat_t: F.Scalar,
                 skin_t: F.Scalar | None = None) -> F.Node:
    """The envelope's fat surface with each exact group's analytic fat blended into it by the group's radius."""
    from .fat import fat_node

    groups, owned = _exact_owned(plan, volumes)
    for (_, blend), ids in zip(groups, owned):
        skin_nodes = [volumes[i].meta["skin"] for i in ids if i in volumes and "skin" in volumes[i].meta]
        if skin_nodes and skin_t is not None:
            exact_skin = F.Union(skin_nodes, k=0.35)
            exact_fat = F.Offset(exact_skin, F.Fn(lambda p: -skin_t.value(p), 0.0))
            fat = F.Union([fat, exact_fat], k=blend)
            continue
        mound_ids = {i for i in ids if i in volumes and not ({"areola", "nipple"} & set(volumes[i].tags))}
        nodes = [q.node for q in tissue if q.layer == "volume" and q.id in mound_ids]
        if nodes:
            group_fat = fat_node(nodes, fat_t)
            tips = []
            for i in sorted(ids - mound_ids):
                v = volumes.get(i)
                if v is None:
                    continue
                tips.append(v.node)
                if "axis" in v.meta and "center" in v.meta and "radius" in v.meta:
                    c = v.meta["center"].to(dtype=torch.float64)
                    dn = v.meta["axis"].to(dtype=torch.float64)
                    r = float(v.meta["radius"])
                    t_c = fat_t.value(c[None])[0]
                    if "nipple" in v.tags:
                        h = float(v.meta.get("height", 3.0))
                        tips.append(F.RoundCone(c - dn * r, c + dn * (t_c + h), r * 0.85, r * 0.65))
                    elif getattr(v.node, "R", None) is not None:
                        tips.append(F.Ellipsoid(c + dn * (t_c - 4.4), torch.tensor([r, r, 5.0], dtype=torch.float64), R=v.node.R))
            if tips:
                group_fat = F.Union([group_fat, *tips], k=1.2)
            fat = F.Union([fat, group_fat], k=blend)
    return fat


def _enveloped(plan: Plan, res: Resolved, skel: Skeleton, tissue: Sequence[Part], volumes: Mapping[str, Any],
               muscles: Mapping[str, Any], enclosed: set[str], bones: Mapping[str, Bone], fat_t: F.Scalar,
               progress: Progress | None, voxel: float | None = None, show: Callable[..., None] | None = None,
               skin_t: F.Scalar | None = None) -> tuple[F.Node, Any]:
    """The fat layer over the soft-tissue envelope (anatomy/plan/envelope.py): the tissue less what the envelope leaves out
    (the bones a volume encloses, the muscles and volumes under the face's envelope, and the exact groups' volumes), its fat
    surface a grid with the fascia's grooves (anatomy/plan/muscles.py `grooves`) cut in, and each exact group's analytic fat
    blended into it."""
    from .envelope import build_envelope, under_groups, under_volume_tags
    from .fat import fat_node
    from .muscles import grooves

    under, _, _ = under_groups(plan)
    under_vtags = under_volume_tags(plan)
    under_vols = {
        vid for vid, v in volumes.items()
        if (set(v.tags) & under_vtags) or ("organ" in v.tags and "neck" not in v.tags)
    }
    _, owned = _exact_owned(plan, volumes)
    taken = set().union(*owned) | under_vols
    grid_parts = [q.node for q in tissue
                  if not (q.layer == "bone" and q.id in enclosed)
                  and not (q.layer == "muscle" and getattr(muscles.get(q.id), "group", None) in under)
                  and not (q.layer == "volume" and q.id in taken)]
    if bones and "atlanto_occipital" in skel.joints and "c7_t1" in skel.joints:
        ao = skel.joints["atlanto_occipital"][:3, 3].to(torch.float64)
        c7 = skel.joints["c7_t1"][:3, 3].to(torch.float64)
        grid_parts.append(F.Capsule(ao + torch.tensor([0.0, 6.0, -8.0], dtype=torch.float64),
                                    c7 + torch.tensor([0.0, 10.0, -8.0], dtype=torch.float64), 22.0))
        grid_parts.append(F.Capsule(ao + torch.tensor([0.0, -28.0, 26.0], dtype=torch.float64),
                                    0.5 * (ao + c7) + torch.tensor([0.0, -8.0, 14.0], dtype=torch.float64), 20.0))
    if bones and "c7_t1" in skel.joints and "sternoclavicular_L" in skel.joints and "sternoclavicular_R" in skel.joints:
        c7 = skel.joints["c7_t1"][:3, 3].to(torch.float64)
        sc = 0.5 * (skel.joints["sternoclavicular_L"][:3, 3] + skel.joints["sternoclavicular_R"][:3, 3]).to(torch.float64)
        grid_parts.append(F.Capsule(c7 + torch.tensor([0.0, 20.0, 12.0], dtype=torch.float64),
                                    sc + torch.tensor([0.0, -5.0, -18.0], dtype=torch.float64), 18.0))
        grid_parts.append(F.Capsule(sc + torch.tensor([0.0, -5.0, -18.0], dtype=torch.float64),
                                    sc + torch.tensor([0.0, -145.0, 4.0], dtype=torch.float64), 24.0))
        grid_parts.append(F.Capsule(c7 + torch.tensor([0.0, -15.0, -28.0], dtype=torch.float64),
                                    c7 + torch.tensor([0.0, -195.0, -42.0], dtype=torch.float64), 26.0))
    if bones and "t12_l1" in skel.joints and "lumbosacral" in skel.joints:
        t12 = skel.joints["t12_l1"][:3, 3].to(torch.float64)
        ls = skel.joints["lumbosacral"][:3, 3].to(torch.float64)
        grid_parts.append(F.Capsule(t12 + torch.tensor([0.0, 42.0, 18.0], dtype=torch.float64),
                                    ls + torch.tensor([0.0, 15.0, 20.0], dtype=torch.float64), 38.0))
    tissue_u: F.Node = F.Union(grid_parts)
    raw_grooves = grooves(plan, res, skel, muscles) if muscles else None
    if raw_grooves:
        tone = float((res.dials or {}).get("tone", 0.5))
        g_scale = max(0.08, 0.30 * tone)
        raw_grooves = [{**g, "depth_mm": float(g["depth_mm"]) * g_scale} for g in raw_grooves]
    env = build_envelope(plan, skel, tissue_u, {b: bone.world for b, bone in bones.items()}, fat_t,
                         carrier=lambda t: F.Offset(F.Constant(0.0), t), progress=progress, voxel=voxel, volumes=volumes,
                         grooves=raw_grooves, show=show)
    return _blend_exact(plan, env.node, tissue, volumes, fat_t, skin_t), env


# ---------------------------------------------------------------------------------------------------------------- measurements

ANSUR = "ANSUR II 2012 means (SD), NATICK/TR-15/007 (spec/skeleton.md §4.1)"
NORMS_MM = {  # circumference means (SD), mm
    "chest": {"F": (946.9, 82.7), "M": (1058.7, 87.4)},
    "waist": {"F": (860.9, 99.9), "M": (940.6, 111.7)},
    "hips": {"F": (1021.2, 75.9), "M": (1019.5, 76.7)},  # buttock circumference
    "upper_arm": {"F": (305.6, 30.8), "M": (358.1, 34.6)},  # biceps circumference FLEXED; the built arm is relaxed
}
HEIGHT_FRACTION = {  # level heights as fractions of stature
    "chest": {"F": 0.719, "M": 0.735},  # chest height
    "waist": {"F": 0.602, "M": 0.602},  # waist height (omphalion)
}
DENSITY = {  # g/cm³
    "bone": 1.3,  # UNVERIFIED: whole bone with marrow; a measured cortical/trabecular mix would verify
    "muscle": 1.056,  # spec/soft-tissue.md §5 gives 1.06
    "volume": 1.04,  # UNVERIFIED: soft organ default where a volume gives no density
    "fat": 0.92,  # spec/soft-tissue.md §5
    "skin": 1.1,  # spec/soft-tissue.md §5
}
LAYER_ORDER = ("bone", "muscle", "volume", "fat", "skin")


def _plane_axes(normal: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    n = normal.to(DT) / torch.sqrt(torch.clamp((normal.to(DT) ** 2).sum(), min=1e-18))
    e = torch.eye(3, dtype=DT)
    ref = e[2] if float(n[2].abs()) < 0.9 else e[0]
    u = ref - (ref @ n) * n
    u = u / torch.sqrt((u * u).sum())
    return n, u, torch.linalg.cross(n, u)


def _keeper(body: Body, allow: Callable[[Part], bool] | None, band: float) -> Callable[[Tensor], Tensor] | None:
    """A mask over points: True where the nearest tissue part is allowed (or none is within `band`)."""
    if allow is None or not body.parts:
        return None
    yes_parts = [q.node for q in body.parts if allow(q)]
    no_parts = [q.node for q in body.parts if not allow(q)]
    if not no_parts:
        return None
    no_u = F.Union(no_parts)
    if not yes_parts:
        return lambda p: F.evaluate(no_u, p, band) >= band
    yes_u = F.Union(yes_parts)

    def keep(p: Tensor) -> Tensor:
        orig_dev = p.device
        dev = F.default_device()
        q = p.to(device=dev, dtype=torch.float32) if dev.type == "cuda" else p
        d_no = no_u.sdf(q, band)
        hit = (d_no < band).nonzero().squeeze(1)
        out = torch.ones(p.shape[0], dtype=torch.bool, device=q.device)
        if hit.numel():
            d_yes = yes_u.sdf(q[hit], band)
            out[hit] = d_yes <= d_no[hit]
        return out.to(orig_dev) if out.device != orig_dev else out
    keep._gpu_ready = True  # type: ignore[attr-defined]
    return keep


def slice_perimeter(node: F.Node, centre: Tensor, normal: Tensor, half: float, *, voxel: float = 0.5, coarse: float = 2.0,
                    keep: Callable[[Tensor], Tensor] | None = None) -> dict[str, float] | None:
    """The perimeter (mm) and area (mm²) of the closed contour of a field's zero set in the plane through `centre` ⟂
    `normal` that encloses the centre (the largest one when several do), on a `voxel` grid over ±`half` mm. The plane is
    sampled at `coarse` mm, then re-evaluated at `voxel` within 1.5 coarse cells of the surface. Points `keep` rejects count
    as outside. None when no closed contour encloses the centre."""
    import numpy as np
    from skimage import measure

    dev = F.default_device()
    eval_dt = torch.float32 if dev.type == "cuda" else DT
    n, u, v = _plane_axes(normal)
    c = centre.detach().to(device=dev, dtype=eval_dt)
    u_d, v_d = u.to(device=dev, dtype=eval_dt), v.to(device=dev, dtype=eval_dt)
    nc = int(math.ceil(2 * half / coarse)) + 1
    g = torch.arange(nc, dtype=eval_dt, device=dev) * coarse - half
    band = 3 * coarse
    gpu_keep = getattr(keep, "_gpu_ready", False)

    def sample(a: Tensor, b: Tensor) -> Tensor:
        P = c[None] + a[:, None] * u_d[None] + b[:, None] * v_d[None]
        f = F.evaluate(node, P, band).to(eval_dt)
        if keep is not None:
            near = (f < coarse).nonzero().squeeze(1)
            if near.numel():
                q_near = P[near] if gpu_keep else P[near].to(device=centre.device, dtype=DT)
                drop = ~keep(q_near).to(device=dev)
                f = f.index_put((near[drop],), torch.full((int(drop.sum()),), coarse, dtype=eval_dt, device=dev))
        return f

    with torch.no_grad():
        A, B = torch.meshgrid(g, g, indexing="ij")
        f = sample(A.reshape(-1), B.reshape(-1)).reshape(nc, nc)
        r = max(1, int(round(coarse / voxel)))
        h = coarse / r
        nf = (nc - 1) * r + 1
        fine = torch.nn.functional.interpolate(f[None, None], size=(nf, nf), mode="bilinear", align_corners=True)[0, 0]
        if r > 1:
            ij = (fine.abs() < 1.5 * coarse).nonzero()
            gf = torch.arange(nf, dtype=eval_dt, device=dev) * h - half
            for k in range(0, ij.shape[0], F.CHUNK):
                blk = ij[k:k + F.CHUNK]
                fine[blk[:, 0], blk[:, 1]] = sample(gf[blk[:, 0]], gf[blk[:, 1]])
    arr = fine.cpu().numpy()
    ci = half / h
    best = None
    for cont in measure.find_contours(arr, 0.0):
        if cont.shape[0] < 4 or np.abs(cont[0] - cont[-1]).max() > 1e-6:
            continue
        if not measure.points_in_poly(np.array([[ci, ci]]), cont)[0]:
            continue
        x, y = cont[:, 0], cont[:, 1]
        area = 0.5 * abs(float(np.dot(x[:-1], y[1:]) - np.dot(x[1:], y[:-1])))
        if best is None or area > best[1]:
            best = (cont, area)
    if best is None:
        return None
    per = float(np.linalg.norm(np.diff(best[0], axis=0), axis=1).sum()) * h
    return {"mm": per, "area_mm2": best[1] * h * h}


def _spine_point(body: Body, y: float) -> Tensor:
    """The point at height `y` on the polyline through the spine's joint centres (a point inside the trunk)."""
    skel = body.skel
    names = [j for j in ("lumbosacral", "t12_l1", "c7_t1", "atlanto_occipital") if j in skel.joints]
    if len(names) < 2:
        p = skel.bones[skel.root][:3, 3].detach().clone()
        return torch.stack([p[0], torch.tensor(y, dtype=DT), p[2]])
    pts = torch.stack([skel.joints[j][:3, 3].detach() for j in names])
    pts = pts[pts[:, 1].argsort()]
    i = 0
    while i < pts.shape[0] - 2 and float(pts[i + 1, 1]) < y:
        i += 1
    a, b = pts[i], pts[i + 1]
    t = (y - float(a[1])) / max(float(b[1] - a[1]), 1e-6)
    p = a + t * (b - a)
    return torch.stack([p[0], torch.tensor(y, dtype=DT), p[2]])


def _joints(body: Body, *names: str) -> list[Tensor] | None:
    if not all(n in body.skel.joints for n in names):
        return None
    return [body.skel.joints[n][:3, 3].detach() for n in names]


def circumferences(body: Body, levels: Sequence[str] | None = None, *, voxel: float = 0.5) -> dict[str, dict[str, Any]]:
    """Skin circumferences (mm) at the standard levels, each with its ANSUR norm and z where one exists. A level whose
    joints the plan lacks is left out; a level with no closed contour reports mm None."""
    node = body.outer
    sex = body.res.sex
    stature = body.res.f("stature")
    ft = body.fat_thickness.max() if body.fat_thickness is not None else 0.0
    st = body.skin_thickness.max() if body.skin_thickness is not None else 0.0
    band = ft + st + 10.0
    not_arm = _keeper(body, lambda q: q.region != "arm", band)
    up = torch.tensor([0.0, 1.0, 0.0], dtype=DT)
    want = set(levels) if levels is not None else None
    out: dict[str, dict[str, Any]] = {}

    def run(name: str, centre: Tensor, normal: Tensor, half: float, keep, **extra) -> None:
        got = slice_perimeter(node, centre, normal, half, voxel=voxel, keep=keep)
        row: dict[str, Any] = {"mm": None if got is None else got["mm"], "height_mm": float(centre[1]), **extra}
        norm = NORMS_MM.get(name)
        if norm is not None:
            mean, sd = norm[sex]
            row["norm_mm"] = [mean, sd]
            row["norm_src"] = ANSUR
            if got is not None:
                row["z"] = (got["mm"] - mean) / sd
        out[name] = row

    def wanted(name: str) -> bool:
        return want is None or name in want

    def limb(name, a_name, b_name, region, t, half):
        ends = _joints(body, a_name, b_name)
        if ends is None:
            return None
        a, b = ends
        keep = _keeper(body, lambda q: q.region == region and q.side == "L", band)
        return a + t * (b - a), b - a, keep, half

    if wanted("chest"):
        nipples = [v.meta["nipple"] for v in body.volumes.values() if "nipple" in v.meta]
        y = float(torch.stack([p.detach() for p in nipples])[:, 1].mean()) if nipples else HEIGHT_FRACTION["chest"][sex] * stature
        run("chest", _spine_point(body, y), up, 350.0, not_arm, at="bust point" if nipples else "chest height")
    if wanted("waist"):
        run("waist", _spine_point(body, HEIGHT_FRACTION["waist"][sex] * stature), up, 350.0, not_arm, at="omphalion height")
    if wanted("hips"):
        hips = _joints(body, "hip_L", "hip_R")
        if hips is not None:
            mid = 0.5 * (hips[0] + hips[1])
            ys = torch.arange(-160.0, 61.0, 5.0, dtype=DT) + mid[1]
            x = mid[0] + 0.8 * (hips[0][0] - mid[0])
            o = torch.stack([x.expand_as(ys), ys, mid[2].expand_as(ys)], 1)
            back = torch.tensor([0.0, 0.0, -1.0], dtype=DT).expand_as(o)
            with torch.no_grad():
                z = surface_on_rays(node, o, back, 400.0, True, project=False)[:, 2]
            y = float(ys[int(z.argmin())])
            run("hips", torch.stack([mid[0], torch.tensor(y, dtype=DT), mid[2]]), up, 350.0, not_arm,
                at="buttock maximum (posterior protrusion)")
    if wanted("thigh"):
        got = limb("thigh", "hip_L", "knee_L", "leg", 0.5, 200.0)
        if got is not None:
            run("thigh", got[0], got[1], got[3], got[2], at="mid-thigh, left")
    if wanted("calf"):
        got = limb("calf", "knee_L", "ankle_L", "leg", 0.0, 150.0)
        if got is not None:
            a, axis, keep, half = got
            best_t, best = 0.3, -1.0
            for t in torch.arange(0.15, 0.501, 0.05).tolist():
                coarse = slice_perimeter(node, a + t * axis, axis, half, voxel=2.0, keep=keep)
                if coarse is not None and coarse["mm"] > best:
                    best_t, best = t, coarse["mm"]
            run("calf", a + best_t * axis, axis, half, keep, at=f"calf maximum, left (t {best_t:.2f})")
    if wanted("upper_arm"):
        got = limb("upper_arm", "glenohumeral_L", "humeroulnar_L", "arm", 0.5, 150.0)
        if got is not None:
            run("upper_arm", got[0], got[1], got[3], got[2], at="mid upper arm, left, relaxed")
    if wanted("neck"):
        ends = _joints(body, "c7_t1", "atlanto_occipital")
        if ends is not None:
            a, b = ends
            run("neck", a + 0.5 * (b - a), b - a, 150.0, not_arm, at="mid-neck")
    return out


def tissue_masses(body: Body, voxel: float = 2.0, coarse: int = 4, chunk: int = 1 << 16) -> dict[str, Any]:
    """Tissue volume (cm³) and mass (kg) per layer by voxel counting at `voxel` mm, each voxel taking the innermost layer
    it lies in (bone, muscle, volume, fat, skin); volumes by their own `density` meta. Cells of `coarse`³ voxels that no
    layer surface crosses count whole. The residual is the mass dial minus the tissue mass: what the layers leave out."""
    dev = F.default_device()
    eval_dt = torch.float32 if dev.type == "cuda" else DT
    fields = [(name, body.layers[name]) for name in LAYER_ORDER if name in body.layers]
    outer = body.outer
    lo, hi = (b.detach().clamp(-F.FAR, F.FAR).to(DT) for b in outer.bounds())
    C = voxel * coarse
    hcell = 0.5 * C * math.sqrt(3.0)
    band = hcell + voxel
    centres, _ = F.grid_points(lo + C / 2, hi, C, dtype=eval_dt)
    centres = centres.to(device=dev, dtype=eval_dt)
    k = (torch.arange(coarse, dtype=eval_dt, device=dev) + 0.5) * voxel - C / 2
    sub = torch.stack(torch.meshgrid(k, k, k, indexing="ij"), -1).reshape(-1, 3)
    vol_list = list(body.volumes.values())
    vol_union = F.Union([v.node for v in vol_list]) if vol_list else None
    counts = torch.zeros(len(LAYER_ORDER) + 1, dtype=DT, device=dev)  # mm³ per class (0: outside)
    vcounts = torch.zeros(max(1, len(vol_list)), dtype=DT, device=dev)

    fascia = getattr(body.envelope, "fascia", None) if body.envelope is not None else None

    def classify(P: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        vals = {name: F.evaluate(node, P, band) for name, node in fields}
        if fascia is not None and "fat" in vals:
            vf = F.evaluate(fascia, P, band)
            vals["_fascia"] = vf
        else:
            vf = None
        cls = torch.zeros(P.shape[0], dtype=torch.int64, device=P.device)
        for code, name in enumerate(LAYER_ORDER, 1):
            if name in vals:
                inside = vals[name] < 0
                if name == "fat" and vf is not None:
                    inside = inside & (vf >= 0)
                cls = torch.where(inside & (cls == 0), code, cls)
        return cls, vals

    def add(P: Tensor, cls: Tensor, cell: float) -> None:
        nonlocal counts, vcounts
        if P.shape[0] == 0:
            return
        counts = counts + torch.bincount(cls, minlength=len(counts)).to(DT) * cell
        if vol_union is not None:
            sel = (cls == 3).nonzero().squeeze(1)
            if sel.numel():
                which, _ = vol_union.nearest(P[sel], band)
                which = which[which >= 0]
                if which.numel():
                    vcounts = vcounts + torch.bincount(which, minlength=len(vcounts)).to(DT) * cell

    with torch.no_grad():
        for i in range(0, centres.shape[0], chunk):
            P = centres[i:i + chunk]
            P = P[F.evaluate(outer, P, band) < hcell]
            if P.shape[0] == 0:
                continue
            cls, vals = classify(P)
            uniform = torch.ones(P.shape[0], dtype=torch.bool, device=dev)
            for v in vals.values():
                uniform = uniform & (v.abs() > hcell)
            add(P[uniform], cls[uniform], C ** 3)
            Q = (P[~uniform][:, None, :] + sub[None]).reshape(-1, 3)
            for j in range(0, Q.shape[0], chunk * 4):
                q = Q[j:j + chunk * 4]
                add(q, classify(q)[0], voxel ** 3)
    counts = counts.cpu()
    vcounts = vcounts.cpu()
    layers: dict[str, dict[str, float]] = {}
    total = 0.0
    for code, name in enumerate(LAYER_ORDER, 1):
        if name not in body.layers:
            continue
        cm3 = float(counts[code]) / 1000.0
        if name == "volume" and vol_list:
            grams = 0.0
            for v, mm3 in zip(vol_list, vcounts.tolist()):
                rho = float(v.meta.get("density") or DENSITY["volume"])
                grams += mm3 / 1000.0 * rho
            rho = grams / cm3 if cm3 > 0 else DENSITY["volume"]
        else:
            rho = DENSITY[name]
            grams = cm3 * rho
        layers[name] = {"volume_cm3": cm3, "density": rho, "mass_kg": grams / 1000.0}
        total += grams / 1000.0
    volumes = {}
    for v, mm3 in zip(vol_list, vcounts.tolist()):
        rho = float(v.meta.get("density") or DENSITY["volume"])
        volumes[v.id] = {"volume_cm3": mm3 / 1000.0, "density": rho, "mass_kg": mm3 / 1e6 * rho}
    dial = body.res.f("mass")
    return {"voxel_mm": voxel, "layers": layers, "volumes": volumes, "tissue_kg": total, "mass_kg": dial,
            "residual_kg": dial - total,
            "note": "the residual is what no layer models (air, blood, organs not built as volumes); bone 1.3 and the "
                    "volume default 1.04 g/cm³ are UNVERIFIED"}


def body_measurements(body: Body, *, voxel: float = 2.0, slice_voxel: float = 0.5, rings: bool = True) -> dict[str, Any]:
    """Circumferences against ANSUR (unless `rings` is off: the build measures tape girths with anatomy/plan/measure.py),
    tissue volumes and masses against the mass dial, fat thickness per region with the regions thin enough to show muscle
    definition, and the breasts' placement."""
    from .fat import definition, region_thickness

    out: dict[str, Any] = {"tissue": tissue_masses(body, voxel)}
    if rings:
        out["circumferences"] = circumferences(body, voxel=slice_voxel)
    if body.fat_thickness is not None:
        out["fat"] = {"regions_mm": {k: float(v) for k, v in region_thickness(body.plan, body.res).items()},
                      **definition(body.plan, body.res)}
    breasts = {vid: v for vid, v in body.volumes.items() if "nipple" in v.meta}
    if breasts:
        rows = {vid: {"volume_ml": float(v.meta["volume_ml"]), "measured_ml": float(v.meta["measured_ml"]),
                      "sternal_notch_to_nipple_mm": float(v.meta["sn_mm"]), "ptosis": float(v.meta["ptosis"])}
                for vid, v in breasts.items()}
        nip = [v.meta["nipple"].detach() for v in breasts.values()]
        if len(nip) == 2:
            rows["inter_nipple_mm"] = float(torch.linalg.norm(nip[0] - nip[1]))
        out["breasts"] = rows
    return out
