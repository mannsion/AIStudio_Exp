"""The muscle library: muscle recipes (`muscles` records) grown into routed, volume-solved fields over the bones (docs/design.md
§5, §6 step 4, §8; spec/muscles.md; spec/geometry.md §1).

A muscle is one or more heads; a head is one or more strands (a fan or a sheet spreads its strands along an attachment line).
Each strand is a centerline routed from its origin through its via points to its insertion (Catmull-Rom, `K` samples), pushed
out of the wrap surface (the bones' union and every deeper muscle), given a belly profile whose scale is solved so the belly
volume equals the muscle's mass / 1.056 g/cm³ × its group's hypertrophy dial, widened by activation at constant volume, and
swept as a `field.Tube`. A muscle's field is the smooth union (k 1.5 mm) of its strands and sheets, packed against what lies
under it. Everything is torch (field.py rules) and differentiable in the dials.

Shape (design §5 v4: no tubes, no lumps). The section is an ellipse flattened against what lies under it (`section.aspect`,
the flat face on the wrap surface's normal), never a tube of revolution. A fusiform belly follows the Argon law
r(s) = r_max·(1 − |2s − 1|^k)^½ and meets its tendon through a cubic Hermite neck (value `BELLY_FLOOR`, slope 0 at the tendon
end, the law's own value and slope at `BELLY_RAMP`), so the profile is C1 from tendon to tendon (`belly_shape`, UNVERIFIED law).
A fan or sheet muscle with a `sheet` block is a slab (`build_sheet`): its routed strands are guides, `fibres` lines are
interpolated between them (the origin and insertion patches sampled evenly, each fibre routed as the guides are, through the
record's vias and wraps), the fibres lie on what is under them (`_hug`), the thickness follows the belly law along every
fibre and a flatter law across them (`across_k`), and the slab is the distance to the mid-surface through the fibres less that
half-thickness (`F.ThickSurface`): one continuous piece, its volume exactly the muscle's target. A muscle is its own field: a fillet
joining it to what lies under (a smooth union cut back to the outside of the bones and deeper muscles) laid a film up to k/4
thick over everything within k of the muscle, which meshed into thousands of shards (the upper trapezius in 7 159 pieces) and
made every evaluation of the tissue read the layers under it. Measures (`profile_curvature`, `section_aspect`,
`peak_mean_curvature`, `sheet_thickness`, `shape_measures`) are the numbers the tests bound.

Record format (kind `muscles`, `{"schema": "aistudio.bodyplan.muscles/1", "records": [...]}`, authored for the LEFT side):

- `id`; `sides` (["L", "R"] for paired muscles; an unsided muscle is a midline one); `homology` (the functional name joints'
  `muscles_limiting` use); `group`, one of GROUPS (its hypertrophy dial is `dial.hyp_<group>`, 1 when the plan has none);
  `layer` 1 (deepest) … 4 (superficial): a muscle wraps over the bones and every muscle of a lower layer; `type`, one of TYPES
  (`multi_head` needs two or more heads, `fan` and `sheet` a `line` attachment and two or more strands, `sphincter` two or
  more vias, `pennate` an `architecture.pennation_deg`).
- `heads`: [{
    `id`;
    `origin`, `insertion`: attachments; `via`: [attachments] (optional) the centerline passes through in order;
    `belly`: {`max_pos` (0–1: where the cross-section peaks along the belly), `taper`: [a, b] (exponents of the rise and the
    fall; larger is more spindle-shaped), `length_frac` (optional, see below), `k` (optional, 1–6: the Argon belly law
    r(s) = r_max·(1 − |2s − 1|^k)^½ over the belly, symmetric about its middle, tapering into the tendon to 0.2·r_max over its
    last 15 %; `max_pos` and `taper` are then unused, UNVERIFIED shape law)};
    the tendons, EXACTLY ONE of: `tendon_mm`: {`prox`, `dist`} free tendon lengths in mm (numbers, expressions or Measures,
    scale "L"; they keep their length when the path changes, the belly takes the change; together capped at 80 % of the path)
    or `belly.length_frac` (the belly's share of the path at every pose, the rest split equally into the two tendons);
    `section`: {`aspect` width / thickness (default 1; superficial muscles are flattened against the muscle or bone
    under them), `up`: what the muscle's flat face looks toward: "normal" (the
    wrap surface under it, default), a landmark "bone.name", or a direction [x, y, z] (world, left side)};
    `strands`: n (default 1); `share`: this head's share of the muscle's volume (default 1; shares are normalized);
    `closed` (optional, true: a ring, the orbicularis oculi and oris): origin and insertion are the same attachment and the
    route through the vias is a loop, smooth through its start, and belly all the way round at one section (no `tendon_mm`,
    no `belly`); a sheet's closed head is a band between its guide rings
  }];
- attachment: {"landmark": "bone.name"} (a generator landmark or a bone anchor; the string "bone.name" is the same) |
  {"line": ["bone.a", "bone.b", …]} (a polyline of landmarks: strand i of n sits at arc fraction i/(n-1), a single strand at
  its middle; an item may be a point {"bone", "local"} where the line crosses no landmark: a sheet's edge, a tendinous
  intersection) | {"point": {"bone": "femur", "local": [x, y, z]}} (expressions in the bone's local frame, left-authored);
  each may add `"offset_mm"` (pushed along the wrap surface's normal there). A via may add `"around": "<joint>"` (and
  `"about": "<dof>"`, else the joint's first DOF): the path wraps a cylinder about that DOF's axis through the joint's
  center, of the via's distance from the axis at rest, carried by the via's bone, winding the way the route turns through
  the via at rest (the long way round once a bend carries it past half a turn, as a retinaculum or the bone holds a tendon
  on the outside of the bend), and lifts off where its line across the axis clears the circle (the hamstrings leave the femoral condyles as the knee bends, the infraspinatus rides over the back
  of the humeral head); its neighbours are not wrapping vias. `bone` is a bone base id (the muscle's own side
  for a sided bone) or, in an unsided muscle, an instance id (`rib5_L`). A right-side muscle on an unsided bone uses the
  mirror of the left-authored point.
- `sheet` (optional, the record): {`fibres` (whole number, at least the heads' `strands`: fibre lines per head), `across_k`
  (1–6, default `SHEET_ACROSS_K`: the exponent of the thickness law across the fibres), `hug` (default false: the fibres are
  drawn onto the bones and deeper muscles under them, `_hug`; for a sheet lying on the broad trunk wall, never for one wrapped
  round a convex bone, whose area the hug would shrink into a shell), `across_heads` (default false: one slab through every
  head's guides, chained round the origin, carrying the whole volume; the heads stay apart for routes, lengths and kinetics.
  Without it each head is its own slab, and the narrow heads of a fan come out as thick fins)}: every head with two or more
  `strands` on a `line` attachment is a slab through `fibres` fibre lines between its routed strands (the guides) instead of a
  few tubes; the other heads stay strands.
- `architecture`: Measures {`mass_g`, `fiber_length_cm`, `pennation_deg`, `pcsa_cm2`} by sex (Ward 2009, Rajagopal 2016;
  spec/muscles.md §3), each with its `scale`; resolved into `Muscle.architecture`; the pennation tilts `Muscle.fibers`.
- `volume`: {`mass`: Measure in grams, scale "V"} (else `architecture.mass_g` is the mass).
- `volume_group` (optional string): the finer group the inverse fit scales (`muscle_groups`); else `VOLUME_GROUPS` names it by
  the base id, else the record's `group`.
- `activation`: {`rest`: 0–1} (the resting tone when neither the call nor `dial.tone` gives one).
- `limits`: {`max_length_factor`}: a head's maximal musculotendon length = its rest path × this × `flex.muscle`.

Worked example (biceps brachii, two heads; numbers illustrative):

    {"id": "biceps_brachii", "sides": ["L", "R"], "homology": "elbow_flexor_biarticular", "group": "arms", "layer": 3,
     "type": "multi_head",
     "heads": [
       {"id": "long", "origin": {"landmark": "scapula.supraglenoid_tubercle"},
        "insertion": {"landmark": "radius.radial_tuberosity", "offset_mm": 2},
        "via": [{"landmark": "humerus.bicipital_groove", "offset_mm": 4}, "humerus.biceps_belly"],
        "belly": {"max_pos": 0.55, "taper": [1.5, 1.2]},
        "tendon_mm": {"prox": {"both": [90, 10], "unverified": true, "note": "long-head tendon, verify (Holzbaur 2007)",
                               "scale": "L"},
                      "dist": {"both": [70, 8], "unverified": true, "note": "distal tendon, verify", "scale": "L"}},
        "section": {"aspect": 1.4, "up": "normal"}, "strands": 1, "share": 0.55},
       {"id": "short", "origin": {"landmark": "scapula.coracoid_tip"},
        "insertion": {"landmark": "radius.radial_tuberosity", "offset_mm": 2},
        "via": ["humerus.biceps_belly"],
        "belly": {"max_pos": 0.5, "taper": [1.4, 1.2], "length_frac": 0.7},
        "section": {"aspect": 1.4, "up": "normal"}, "strands": 1, "share": 0.45}],
     "architecture": {"mass_g": {"F": [110, 30], "M": [160, 40], "unverified": true, "note": "Holzbaur 2007 volumes",
                                 "scale": "V"},
                      "pennation_deg": {"both": [0, 0], "unverified": true, "note": "parallel fibers", "scale": "A"}},
     "activation": {"rest": 0.03},
     "limits": {"max_length_factor": 1.25}}

API: `build_muscles` (the fields; `group_scale` grows or shrinks whole volume groups, differentiably), `muscle_groups`,
`muscle_lengths` (the cheap path for range of motion: straight polylines through the attachments and vias, no fields, no
offsets), `crossing` (muscles that cross a joint), `grooves` (the fascia's tension lines between the built muscles),
`preserved_radius` (R(t) = R₀·√(L₀/L(t))), `belly_shape`, `pcsa_mm2`, `r_max_pcsa`, `build_sheet`, the shape measures
and `validate_records`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

import torch

from . import expr, field as F, frames
from .resolve import Resolved, _z
from .schema import Plan, PlanError, is_measure, mean_sd, measure_issues
from .skeleton import Skeleton, anchor_local, bone_instance

Tensor = torch.Tensor

GROUPS = ("neck", "shoulders", "chest", "back", "arms", "forearms", "core", "glutes", "thighs", "calves", "hands", "feet", "face",
          "pelvic_floor")
TYPES = ("fusiform", "pennate", "multi_head", "fan", "sheet", "sphincter")
ARCHITECTURE = ("mass_g", "fiber_length_cm", "pennation_deg", "pcsa_cm2")
DENSITY = 1.056  # g/cm³ (spec/muscles.md §3)
K = 32  # centerline samples per strand
WRAP_ITERATIONS = 8
MARGIN = 1.0  # mm clearance over the wrap surface
R_TENDON = 3.0  # mm tendon radius of a one-strand head (a fan's strands share it: R_TENDON / √n)
SHORTENING = 0.3  # belly shortening at full activation
UNION_K = 1.5  # mm smooth union of a muscle's strands
SMOOTH = 0.5  # Laplacian step of the wrap iteration
BELLY_FLOOR = 0.2  # the Argon belly's radius where it meets the tendon, of r_max (UNVERIFIED)
BELLY_RAMP = 0.15  # share of the belly over which it tapers into the tendon (spec 10–20 %)
BELLY_TIP = 0.03  # share of the belly over which the neck closes onto the tendon's radius (zero slope at the very end)
SHEET_FIBRES = 11  # fibre lines of a sheet head when the record gives no count
SHEET_ACROSS_K = 2.5  # exponent of the thickness law across a sheet's fibres (UNVERIFIED)
SHEET_EDGE = 0.35  # a sheet's thickness at its edges, of its middle (the fascia edge, UNVERIFIED)
SHEET_OVERLAP = 2.0  # a fibre is this many half-spacings wide: it reaches its neighbours' centrelines
SHEET_FILL = 0.609  # a sheet's volume over its fibres' ellipse volumes at overlap 2: 2·∫√(1 − t²)dt (|t| ≤ ½) / π
SHEET_SPACING_MM = 1.0  # a sheet's mid-surface is sampled this finely (the slab's error near its surface stays under 0.1 mm)
SHEET_MIN_HALF_MM = 1.25  # the thinnest a sheet gets (its aponeurotic edges and ends): 2.5 mm, so it meshes whole
HUG_ROUNDS = 3  # rounds of drawing a sheet's fibres onto the surface under them
HUG_BAND = 250.0  # how far (mm) from the surface under it a fibre sample is still drawn onto it
HUG_GAP = 1.0  # a hugged fibre's centreline sits its half-thickness plus this (mm) above the surface
HUG_FREE = (0.85, 1.0)  # the share of the path near the insertion where the hug fades out: the sheet bridges to its limb bone
SUPERFICIAL = 3  # layers from here on are the ones whose clefts show on the surface
WRAP_SETTLED = 0.02  # mm: a wrap round that moves no centerline point further than this ends the wrapping


@dataclass
class Strand:
    points: Tensor  # (K, 3) world centerline
    rx: Tensor  # (K,) width radius
    ry: Tensor  # (K,) thickness radius (along `up`)
    up: Tensor  # (K, 3) unit normal of the strand's flat face (the surface it lies on)
    head: str = ""
    s0: float = 0.0  # belly start (arc fraction)
    s1: float = 1.0  # belly end
    guide: bool = False  # a sheet's routing strand: its radii stand for the sheet's, the shape is in `Muscle.sheets`


@dataclass
class Sheet:
    """A sheet head: `n` fibre lines between the routed guides and the slab through them (`F.ThickSurface` over their
    mid-surface)."""
    head: str
    points: Tensor  # (n, K, 3) fibre centrelines
    rx: Tensor  # (n, K) each fibre's share of the width (half its gap to the neighbours, at least its radius)
    ry: Tensor  # (n, K) the slab's half-thickness at the fibres (the belly law, the volume held)
    up: Tensor  # (n, K, 3)
    volume_mm3: Tensor  # the slab's volume: the head's share of the target
    node: F.Node  # the slab
    s0: float
    s1: float


@dataclass
class Tendon:
    head: str
    strand: int  # index into Muscle.strands
    end: str  # "prox" | "dist"
    points: Tensor  # (6, 3) along the strand's centerline
    length_mm: Tensor


@dataclass
class Muscle:
    id: str
    base: str
    side: str | None
    group: str
    layer: int
    node: F.Node  # world field
    strands: list[Strand]
    tendons: list[Tendon]
    volume_mm3: Tensor  # belly volume of all strands
    target_volume_mm3: Tensor
    length_mm: Tensor  # (H,) musculotendon path per head (mean over its strands)
    fibers: list[Tensor]  # per strand (K, 3) unit fiber directions (tangent tilted by the pennation toward `up`)
    heads: list[str] = field(default_factory=list)
    activation: Tensor | None = None
    max_length_mm: Tensor | None = None  # (H,) maximal musculotendon length per head
    architecture: dict[str, Tensor] = field(default_factory=dict)
    sheets: list[Sheet] = field(default_factory=list)  # the sheet heads (their guides are in `strands`)
    raw: F.Node | None = None  # the field before packing: what the layers above wrap over


# ---------------------------------------------------------------------------------------------------------------- values


def measure(res: Resolved, v: Any, key: tuple[str, ...]) -> Tensor:
    """A record number: a Measure (mean for the sex × its scale's identity factor, plus sd × z × variation as resolve.py does
    for `dims`) or a number / expression. Float64."""
    if not is_measure(v):
        return res.value(v)
    mean, sd = mean_sd(v, res.sex)
    ns = res.ns
    sr, mr, rb = ns["stature_ratio"], ns["mass_ratio"], ns["robusticity"]
    factor = {"L": sr, "B": sr ** 0.5 * mr ** 0.25 * rb, "M": mr, "V": sr * mr, "A": torch.ones((), dtype=sr.dtype)}
    out = mean * factor[v.get("scale", "A")]
    if sd > 0:
        out = out + sd * _z(res.seed, "muscles", *key) * ns["variation"]
    return out


def _att(a: Any) -> dict[str, Any]:
    return {"landmark": a} if isinstance(a, str) else a


def _split(ref: str) -> tuple[str, str]:
    bone, _, name = ref.partition(".")
    return bone, name


def _landmark(plan: Plan, res: Resolved, skel: Skeleton, ref: str, side: str | None, posed: bool) -> Tensor:
    """World position (float64) of `bone.name` for a muscle of `side`."""
    bone, name = _split(ref)
    inst = bone_instance(plan, bone, side)
    local = skel.landmarks.get(inst, {}).get(name)
    if local is None:
        local = anchor_local(plan, res, inst, name)[:3, 3]
    if side == "R" and plan.get("bones", inst).get("side") is None:
        local = frames.mirror_point(local)
    return skel.point(inst, local.to(frames.DTYPE), posed)


def _along(P: Tensor, t: Tensor) -> Tensor:
    """Points at arc fractions `t` (n,) of a polyline (M, 3); differentiable in both."""
    seg = P[1:] - P[:-1]
    ln = torch.sqrt((seg * seg).sum(-1) + 1e-18)
    cum = torch.cat([torch.zeros(1, dtype=P.dtype, device=P.device), torch.cumsum(ln, 0)])
    s = t.to(P.dtype) * cum[-1]
    idx = torch.clamp(torch.searchsorted(cum.detach()[1:-1].contiguous(), s.detach().contiguous()), 0, P.shape[0] - 2)
    w = torch.clamp((s - cum[idx]) / ln[idx], 0.0, 1.0)
    return P[idx] + w[:, None] * seg[idx]


def _fractions(n: int) -> Tensor:
    if n == 1:
        return torch.tensor([0.5], dtype=frames.DTYPE)
    return torch.linspace(0.0, 1.0, n, dtype=frames.DTYPE)


def _point(plan: Plan, res: Resolved, skel: Skeleton, spec: dict[str, Any], side: str | None, posed: bool) -> Tensor:
    """World position (float64) of a `point` spec {bone, local} for a muscle of `side` (a right side mirrors the local)."""
    inst = bone_instance(plan, spec["bone"], side)
    local = res.value(spec["local"])
    if side == "R":
        local = frames.mirror_point(local)
    return skel.point(inst, local, posed)


def _line_point(plan: Plan, res: Resolved, skel: Skeleton, item: Any, side: str | None, posed: bool) -> Tensor:
    """A line's point: a landmark "bone.name", or a {bone, local} point where the line runs over no landmark (a sheet's edge,
    a tendinous intersection, the rim of a ring)."""
    return _point(plan, res, skel, item, side, posed) if isinstance(item, dict) else _landmark(plan, res, skel, item, side, posed)


def _attach(plan: Plan, res: Resolved, skel: Skeleton, att: Any, side: str | None, n: int, posed: bool) -> Tensor:
    """The attachment's world points for `n` strands (n, 3), float64, without offsets."""
    a = _att(att)
    if "landmark" in a:
        return _landmark(plan, res, skel, a["landmark"], side, posed)[None].expand(n, 3)
    if "line" in a:
        P = torch.stack([_line_point(plan, res, skel, r, side, posed) for r in a["line"]])
        return _along(P, _fractions(n))
    if "point" in a:
        return _point(plan, res, skel, a["point"], side, posed)[None].expand(n, 3)
    raise PlanError(f"Attachment {att!r}: give `landmark`, `line` or `point`.")


def _controls(plan, res, skel, head, side, n, posed) -> list[tuple[Tensor, Any]]:
    """(points (n, 3), attachment) for origin, vias, insertion."""
    atts = [head["origin"], *(head.get("via") or []), head["insertion"]]
    return [(_attach(plan, res, skel, a, side, n, posed), _att(a)) for a in atts]


def _att_bone(plan: Plan, a: dict[str, Any], side: str | None) -> str:
    """The bone instance an attachment sits on (a line's first landmark's)."""
    if "point" in a:
        return bone_instance(plan, a["point"]["bone"], side)
    ref = a["landmark"] if "landmark" in a else a["line"][0]
    return bone_instance(plan, ref["bone"] if isinstance(ref, dict) else _split(ref)[0], side)


@dataclass(frozen=True)
class Wrap:
    """A wrapping via's cylinder: about `axis` (unit) through `center`, of `radius` (the via's distance from the axis at rest);
    the route winds about the axis the way `sense` (±1) says, `rest` radians at rest."""
    center: Tensor
    axis: Tensor
    radius: Tensor
    sense: float
    rest: float


def _dof_axis(plan: Plan, res: Resolved, joint: dict[str, Any], about: str | None) -> Tensor:
    """The local axis (unit) of a joint's rotation DOF: `about`, else its first."""
    dofs = joint.get("dofs") or []
    dof = next((d for d in dofs if d.get("name") == about), None) if about else (dofs[0] if dofs else None)
    if dof is None:
        raise PlanError(f"Joint {joint['id']!r} has no DOF {about!r} to wrap about.")
    axis = dof.get("axis")
    if isinstance(axis, list):
        v = expr.value(axis, res.ns).to(frames.DTYPE)
    elif axis in ("X", "Y", "Z"):
        v = torch.zeros(3, dtype=frames.DTYPE)
        v["XYZ".index(axis)] = 1.0
    else:
        raise PlanError(f"Joint {joint['id']!r} DOF {dof.get('name')!r} is no rotation to wrap about.")
    return v / _norm(v)


def _signed(u: Tensor, w: Tensor, axis: Tensor) -> Tensor:
    """The angle from u to w about `axis` (both perpendicular to it), in (-π, π]."""
    return torch.atan2((torch.cross(u, w, dim=-1) * axis).sum(-1), (u * w).sum(-1))


def _wraps(plan: Plan, res: Resolved, skel: Skeleton, atts: list[Any], side: str | None, posed: bool) -> list[Wrap | None]:
    """Per attachment of a route (origin, vias, insertion): a wrapping via's cylinder, else None. The cylinder is about the
    `around` joint's DOF axis (`about`, else its first DOF) through its center, of the via's distance from that axis at rest,
    carried by the via's bone; the route winds about it the way it turns at rest, from the point before the via through it
    to the point after."""
    out: list[Wrap | None] = [None] * len(atts)
    rest: list[Tensor] | None = None
    for k, att in enumerate(atts):
        a = _att(att)
        joint = a.get("around") if isinstance(a, dict) else None
        if not joint or not 0 < k < len(atts) - 1:
            continue
        inst = joint if joint in plan.joints else f"{joint}_{side}"
        child = next((bone for bone, j in skel.parent_joint.items() if j == inst), None)
        if child is None:
            raise PlanError(f"Attachment {att!r}: no joint {inst!r} to wrap around.")
        if rest is None:
            rest = [_attach(plan, res, skel, x, side, 1, False)[0] for x in atts]
        R0 = skel.rest[child]
        center = R0[:3, 3]
        axis = R0[:3, :3] @ _dof_axis(plan, res, plan.joints[inst], a.get("about"))
        flat = [x - center - ((x - center) * axis).sum(-1) * axis for x in (rest[k - 1], rest[k], rest[k + 1])]
        turn = ((torch.cross(flat[0], flat[1], dim=-1) + torch.cross(flat[1], flat[2], dim=-1)) * axis).sum(-1)
        sense = 1.0 if float(turn) >= 0.0 else -1.0
        wound = sense * float(_signed(flat[0], flat[2], axis))
        if posed:
            bone = _att_bone(plan, a, side)
            M = skel.bones[bone] @ frames.inverse(skel.rest[bone])
            center, axis = frames.apply(M, center), M[:3, :3] @ axis
        out[k] = Wrap(center, axis, _norm(flat[1]), sense, wound if wound > 0.0 else wound + 2.0 * math.pi)
    return out


def wrapped(P: Tensor, Q: Tensor, w: Wrap, radius: Tensor | None = None) -> tuple[Tensor, bool]:
    """(length, touches) of the path from P to Q around the cylinder `w` (`radius` in place of its own: a via pushed off the
    bone): across the axis it is tangent, arc, tangent, winding the way the route wound at rest, along the axis the rise is
    spread evenly (a helix). The winding is followed from its rest value, so past half a turn the path goes the long way
    round (a tendon held on the outside of a bend: the wrist extensors in flexion, the infraspinatus in internal rotation),
    and unwound below zero it wraps the other side; it lifts off where its line across the axis clears the circle. An end
    inside the circle shrinks it to pass through that end. Continuous within half a turn of rest."""
    p, q = P - w.center, Q - w.center
    hp, hq = (p * w.axis).sum(-1), (q * w.axis).sum(-1)
    pp, qq = p - hp * w.axis, q - hq * w.axis
    lp, lq = _norm(pp), _norm(qq)
    r = torch.minimum(w.radius if radius is None else radius, torch.minimum(lp, lq))
    rise = hq - hp
    if float(r) <= 1e-6:
        return _norm(Q - P), False
    turn = w.sense * _signed(pp, qq, w.axis)
    turn = w.rest + torch.remainder(turn - w.rest + math.pi, 2.0 * math.pi) - math.pi  # the winding nearest the rest one
    tp, tq = torch.sqrt(torch.clamp(lp * lp - r * r, min=0.0)), torch.sqrt(torch.clamp(lq * lq - r * r, min=0.0))
    arc = torch.abs(turn) - torch.atan2(tp, r) - torch.atan2(tq, r)
    if float(arc) <= 0.0:
        return _norm(Q - P), False
    across = tp + tq + r * arc
    return torch.sqrt(across * across + rise * rise), True


def _off_axis(x: Tensor, w: Wrap) -> Tensor:
    """A point's distance from a wrap's axis."""
    d = x - w.center
    return _norm(d - (d * w.axis).sum(-1) * w.axis)


def _route_length(points: list[Tensor], wraps: list[Wrap | None]) -> Tensor:
    """Length of a route through `points`, a wrapping via replaced by the wrap between its neighbours."""
    total = torch.zeros((), dtype=points[0].dtype)
    for k in range(len(points) - 1):
        if wraps[k] is not None:
            continue  # counted with the segment that reaches it
        if wraps[k + 1] is not None:
            total = total + wrapped(points[k], points[k + 2], wraps[k + 1])[0]
        else:
            total = total + _norm(points[k + 1] - points[k])
    return total


# ---------------------------------------------------------------------------------------------------------------- geometry


def _norm(v: Tensor) -> Tensor:
    return torch.sqrt((v * v).sum(-1) + 1e-18)


def catmull_rom(C: Tensor, k: int = K, per: int = 16, closed: bool = False) -> Tensor:
    """A chord-normalized Catmull-Rom curve through control points C (M, 3), resampled to `k` points evenly by arc length.
    `closed`: C's last point is its first again and the curve is a loop, smooth through that point too (a ring's route)."""
    if closed:
        Q = C[:-1]
        d = torch.roll(Q, -1, 0) - Q
        L = _norm(d)[:, None]
        u = d / torch.clamp(L, min=1e-9)
        tau = 0.5 * (torch.roll(u, 1, 0) + u)
        L_joint = torch.minimum(torch.roll(L, 1, 0), L)
        t = torch.linspace(0.0, 1.0, per + 1, dtype=C.dtype, device=C.device)[:-1, None]
        t2, t3 = t * t, t * t * t
        dense = []
        for i in range(Q.shape[0]):
            j = (i + 1) % Q.shape[0]
            dense.append((2.0 * t3 - 3.0 * t2 + 1.0) * Q[i] + (t3 - 2.0 * t2 + t) * tau[i] * L_joint[i]
                         + (-2.0 * t3 + 3.0 * t2) * Q[j] + (t3 - t2) * tau[j] * L_joint[j])
        dense.append(Q[:1])
        return _along(torch.cat(dense), torch.linspace(0.0, 1.0, k, dtype=C.dtype, device=C.device))
    if C.shape[0] == 2:
        t = torch.linspace(0.0, 1.0, k, dtype=C.dtype, device=C.device)[:, None]
        return C[0] + t * (C[1] - C[0])
    d = C[1:] - C[:-1]
    L = _norm(d)[:, None]
    u = d / torch.clamp(L, min=1e-9)
    tau = 0.5 * (u[:-1] + u[1:])
    tau = torch.cat([u[:1], tau, u[-1:]], dim=0)
    L_joint = torch.cat([L[:1], torch.minimum(L[:-1], L[1:]), L[-1:]], dim=0)
    t = torch.linspace(0.0, 1.0, per + 1, dtype=C.dtype, device=C.device)[:-1, None]
    t2, t3 = t * t, t * t * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2
    dense = []
    for i in range(C.shape[0] - 1):
        p0, p1 = C[i], C[i + 1]
        m0, m1 = tau[i] * L_joint[i], tau[i + 1] * L_joint[i + 1]
        dense.append(h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1)
    dense.append(C[-1:])
    D = torch.cat(dense)
    return _along(D, torch.linspace(0.0, 1.0, k, dtype=C.dtype, device=C.device))


def _smooth(P: Tensor) -> Tensor:
    mid = P[1:-1] + SMOOTH * (0.5 * (P[:-2] + P[2:]) - P[1:-1])
    return torch.cat([P[:1], mid, P[-1:]])


def _local_wrap(wrap: F.Node | None, pts: Tensor, pad: float) -> F.Node | None:
    """Sub-union of `wrap`'s children whose bounds overlap `pts`'s bounding box padded by `pad` mm."""
    if wrap is None:
        return None
    if isinstance(wrap, F.Union) and float(F._vec(wrap.k)) == 0.0 and len(wrap.children) > 1:
        lo, hi = wrap.boxes()
        q = pts.detach().reshape(-1, 3)
        plo, phi = q.min(0).values.to(lo), q.max(0).values.to(hi)
        hit = ((phi + pad >= lo) & (plo - pad <= hi)).all(-1).nonzero().squeeze(1).tolist()
        if not hit:
            return None
        if len(hit) == 1:
            return wrap.children[hit[0]]
        if len(hit) < len(wrap.children):
            return F.Union([wrap.children[i] for i in hit])
    return wrap


def _push(P: Tensor, wrap: F.Node, clear: Tensor) -> Tensor:
    """Interior points closer to the wrap surface than `clear` (K,) moved out along its gradient by the deficit."""
    inner = P[1:-1]
    band = float(clear.detach().max()) + 5.0
    f, g = F.value_and_gradient(wrap, inner, band)
    gl = _norm(g)
    deficit = torch.clamp(clear[1:-1] - f, min=0.0)
    deficit = torch.where(gl > 1e-6, deficit, torch.zeros_like(deficit))
    moved = inner + (deficit / torch.clamp(gl, min=1e-6))[:, None] * g
    return torch.cat([P[:1], moved, P[-1:]])


def _push_batch(P_list: list[Tensor], active: list[int], wrap: F.Node, clears: list[Tensor]) -> list[Tensor]:
    """Batched `_push` across active strands `(len(active), K-2, 3)` in a single `F.value_and_gradient` call."""
    inners = [P_list[si][1:-1] for si in active]
    inner_cat = torch.cat(inners, dim=0)
    clear_cat = torch.cat([c[1:-1] for c in clears], dim=0)
    band = float(clear_cat.detach().max()) + 5.0
    f, g = F.value_and_gradient(wrap, inner_cat, band)
    gl = _norm(g)
    deficit = torch.clamp(clear_cat - f, min=0.0)
    deficit = torch.where(gl > 1e-6, deficit, torch.zeros_like(deficit))
    moved_cat = inner_cat + (deficit / torch.clamp(gl, min=1e-6))[:, None] * g
    out = list(P_list)
    at = 0
    for si, inner in zip(active, inners):
        m_len = inner.shape[0]
        P = P_list[si]
        out[si] = torch.cat([P[:1], moved_cat[at:at + m_len], P[-1:]])
        at += m_len
    return out


def _normals(wrap: F.Node | None, P: Tensor) -> Tensor:
    """Unit outward normals of the wrap surface at the points (anterior +Z where there is none)."""
    fallback = torch.tensor([0.0, 0.0, 1.0], dtype=P.dtype, device=P.device).expand_as(P)
    if wrap is None:
        return fallback
    g = F.gradient(wrap, P, band=35.0)
    gl = _norm(g)
    return torch.where((gl > 0.5)[:, None], g / torch.clamp(gl, min=1e-6)[:, None], fallback)


def _tangents(P: Tensor) -> Tensor:
    d = torch.cat([P[1:2] - P[:1], P[2:] - P[:-2], P[-1:] - P[-2:-1]])
    return d / _norm(d)[:, None]


def _arc(P: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Total length, arc fraction per point (K,) and trapezoid length weights (K,) summing to the length."""
    seg = _norm(P[1:] - P[:-1])
    z = torch.zeros(1, dtype=P.dtype, device=P.device)
    cum = torch.cat([z, torch.cumsum(seg, 0)])
    L = cum[-1]
    ds = 0.5 * (torch.cat([z, seg]) + torch.cat([seg, z]))
    return L, cum / L, ds


def bump(u: Tensor, m: Tensor, a: Tensor, b: Tensor) -> Tensor:
    """The belly shape over u ∈ [0, 1]: 0 at the ends, 1 at `m`, rise sin^a and fall sin^b (C1 at the peak); 0 outside."""
    up = torch.clamp(u / m, 0.0, 1.0)
    dn = torch.clamp((1.0 - u) / (1.0 - m), 0.0, 1.0)
    rise = torch.clamp(torch.sin(0.5 * math.pi * up), min=1e-12) ** a
    fall = torch.clamp(torch.sin(0.5 * math.pi * dn), min=1e-12) ** b
    inside = (u > 0) & (u < 1)
    return torch.where(inside, torch.where(u < m, rise, fall), torch.zeros_like(u))


def _smoothstep(t: Tensor) -> Tensor:
    t = torch.clamp(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def belly_shape(u: Tensor, k: Tensor | float) -> Tensor:
    """The Argon belly law over u ∈ [0, 1]: (1 − |2u − 1|^k)^½, 1 in the middle (UNVERIFIED law). Over the last `BELLY_RAMP`
    at either end it is a cubic Hermite neck from `BELLY_FLOOR` (0.2·r_max where the belly meets the tendon, slope 0) to the
    law's own value and slope at the ramp, so the profile is C1 from the tendon to the middle (no kink at the junction); over
    the last `BELLY_TIP` it closes to 0 with zero slope (the tendon's own radius takes over); 0 outside."""
    up = torch.clamp(torch.minimum(u, 1.0 - u), 0.0, 0.5)  # the distance from the nearer end
    x = torch.clamp(1.0 - 2.0 * up, min=1e-9)
    core = torch.sqrt(torch.clamp(1.0 - x ** k, min=1e-12))
    xr = torch.as_tensor(1.0 - 2.0 * BELLY_RAMP, dtype=u.dtype, device=u.device)
    cr = torch.sqrt(torch.clamp(1.0 - xr ** k, min=1e-12))
    sr = k * xr ** (k - 1.0) / cr  # dβ/du of the law at the ramp
    t = torch.clamp(up / BELLY_RAMP, 0.0, 1.0)
    neck = (2.0 * t ** 3 - 3.0 * t ** 2 + 1.0) * BELLY_FLOOR + (-2.0 * t ** 3 + 3.0 * t ** 2) * cr \
        + (t ** 3 - t ** 2) * BELLY_RAMP * sr
    shaped = torch.where(up < BELLY_RAMP, neck, core) * _smoothstep(up / BELLY_TIP)
    inside = (u > 0) & (u < 1)
    return torch.where(inside, shaped, torch.zeros_like(u))


def pcsa_mm2(volume_mm3: Tensor, fiber_mm: Tensor, pennation: Tensor) -> Tensor:
    """Physiological cross-section PCSA = V·cos θ / L_fibre (mm²; pennation in radians)."""
    return volume_mm3 * torch.cos(pennation) / fiber_mm


def r_max_pcsa(volume_mm3: Tensor, fiber_mm: Tensor, pennation: Tensor) -> Tensor:
    """The radius (mm) of a circle of the muscle's PCSA; an elliptic section of any aspect has the same √(rx·ry)."""
    return torch.sqrt(pcsa_mm2(volume_mm3, fiber_mm, pennation) / math.pi)


def preserved_radius(r0: Tensor, l0: Tensor, length: Tensor) -> Tensor:
    """Volume preservation (design §5.1): A(t) = V/L(t), so R(t) = R₀·√(L₀/L(t))."""
    return r0 * torch.sqrt(l0 / length)


@dataclass
class _Profile:
    r: Tensor  # (K,) equivalent radius √(rx·ry)
    volume: Tensor  # belly volume
    s0: Tensor  # belly start (arc fraction)
    s1: Tensor  # belly end
    L: Tensor


def _belly_bounds(L: Tensor, span: tuple[Tensor, Tensor] | Tensor) -> tuple[Tensor, Tensor]:
    if isinstance(span, tuple):
        prox, dist = span
        tot = torch.clamp(prox + dist, min=1e-9)
        sc = torch.clamp(0.8 * L / tot, max=1.0)
        return prox * sc / L, 1.0 - dist * sc / L
    s0 = 0.5 * (1.0 - span)
    return s0, 1.0 - s0


def solve_profile(P: Tensor, span: tuple[Tensor, Tensor] | Tensor, m: Tensor, taper: tuple[Tensor, Tensor], volume: Tensor,
                  r_tendon: float, shortening: Tensor, k: Tensor | None = None, closed: bool = False) -> _Profile:
    """The radius profile r(s) = r_t + c·bump along the centerline P whose belly volume Σ π r² Δs − π r_t² × (tendon length)
    equals `volume` (c solved in closed form). `span` is (prox mm, dist mm) free tendon lengths, or a belly length fraction
    (a 0-d tensor). The belly shortens by `shortening` toward its peak (activation), widening at constant volume. With `k`
    the belly follows `belly_shape` (the Argon law) instead of the `m`/`taper` bump. `closed` (a ring) is belly all the way
    round at one radius, no tendon and no shortening along it."""
    L, sigma, ds = _arc(P)
    if closed:
        s0, s1 = torch.zeros((), dtype=P.dtype), torch.ones((), dtype=P.dtype)
        ell, beta = s1, torch.ones_like(sigma)
    else:
        s0, s1 = _belly_bounds(L, span)
        ell0 = s1 - s0
        c = s0 + m * ell0
        ell = ell0 * (1.0 - shortening)
        s0, s1 = c - m * ell, c + (1.0 - m) * ell
        u = (sigma - s0) / ell
        beta = bump(u, m, taper[0], taper[1]) if k is None else belly_shape(u, k)
    A = torch.clamp(math.pi * (beta * beta * ds).sum(), min=1e-9)
    B = 2.0 * math.pi * r_tendon * (beta * ds).sum()
    C = math.pi * r_tendon ** 2 * L * ell
    disc = torch.clamp(B * B - 4.0 * A * (C - volume), min=0.0)
    cc = torch.clamp((-B + torch.sqrt(disc + 1e-18)) / (2.0 * A), min=0.0)
    r = r_tendon + cc * beta
    return _Profile(r=r, volume=A * cc * cc + B * cc + C, s0=s0, s1=s1, L=L)


# ---------------------------------------------------------------------------------------------------------------- sheets


def sheet_fibres(guides: Tensor, ups: Tensor, n: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """`n` fibre lines between routed guides (g, K, 3) with flat-face normals `ups` (g, K, 3): the fibre at across fraction
    c = (i + ½)/n is the linear blend of the two guides around c·(g − 1) (the guides stand at i/(g − 1), the patch edges),
    sample by sample. Returns (points (n, K, 3), normals (n, K, 3), width (n, K) the fibre's share of the slab's width = the
    mean gap to its neighbours, c (n,))."""
    g = guides.shape[0]
    c = (torch.arange(n, dtype=guides.dtype, device=guides.device) + 0.5) / n
    pos = c * (g - 1)
    j = torch.clamp(pos.floor().long(), 0, g - 2)
    w = (pos - j.to(guides.dtype))[:, None, None]
    P = guides[j] * (1.0 - w) + guides[j + 1] * w
    U = ups[j] * (1.0 - w) + ups[j + 1] * w
    U = U / torch.clamp(_norm(U), min=1e-9)[..., None]
    gap = _norm(P[1:] - P[:-1])  # (n - 1, K)
    width = torch.cat([gap[:1], 0.5 * (gap[:-1] + gap[1:]), gap[-1:]])
    return P, U, width, c


def across_weight(c: Tensor, k: Tensor | float = SHEET_ACROSS_K) -> Tensor:
    """The sheet's thickness across its fibres at across fractions c ∈ (0, 1): the belly law (1 − |2c − 1|^k)^½, held at
    `SHEET_EDGE` of the middle's thickness at the edges (UNVERIFIED)."""
    x = torch.clamp(torch.abs(2.0 * c - 1.0), 1e-9, 1.0)
    return torch.clamp(torch.sqrt(torch.clamp(1.0 - x ** k, min=1e-12)), min=SHEET_EDGE)


def _chained(groups: list[list["Strand"]]) -> list["Strand"]:
    """The heads' guide strands in one order round the muscle's origin: each head's strands in their line's order, reversed where
    that puts its first origin next to the previous head's last (the first head turned to meet the second), so the slab through
    them never folds back on itself (the pectoral's clavicular line runs medial to lateral, the sternum top to bottom)."""
    out = [list(g) for g in groups if g]
    o = lambda strand: strand.points[0].detach()  # noqa: E731
    if len(out) >= 2:
        a, b = out[0], out[1]
        near_first = min(float(_norm(o(a[0]) - o(b[0]))), float(_norm(o(a[0]) - o(b[-1]))))
        near_last = min(float(_norm(o(a[-1]) - o(b[0]))), float(_norm(o(a[-1]) - o(b[-1]))))
        if near_first < near_last:
            out[0] = a[::-1]
        for i in range(1, len(out)):
            last = o(out[i - 1][-1])
            if float(_norm(o(out[i][-1]) - last)) < float(_norm(o(out[i][0]) - last)):
                out[i] = out[i][::-1]
    return [strand for g in out for strand in g]


def _hug(P: Tensor, wrap: F.Node, lift: Tensor) -> Tensor:
    """Sheet fibres (n, K, 3) drawn onto the surface under them, as a broad muscle lies on its deep fascia: a sample farther from
    the wrap surface (the bones and the deeper muscles) than its `lift` (n, K: its half-thickness and `HUG_GAP`) moves down the
    surface's gradient by the excess, in `HUG_ROUNDS` rounds; the hug fades out over `HUG_FREE` of the path toward the insertion,
    where a trunk-to-limb sheet bridges to its bone, and the attachments stay. Without it the fibres between the routed guides
    run straight through the air (the latissimus 9 cm off the waist, the gluteals off the hips in the A-pose). The move is a
    constant offset of the fibres, so the gradients to the dials still flow through P."""
    local_w = _local_wrap(wrap, P, HUG_BAND + 20.0)
    if local_w is None:
        return P
    n, K_, _ = P.shape
    s = torch.linspace(0.0, 1.0, K_, dtype=P.dtype)
    a, b = HUG_FREE
    fade = 1.0 - _smoothstep((s - a) / max(b - a, 1e-6))
    fade[0] = 0.0
    fade[-1] = 0.0
    flat = P.detach().reshape(-1, 3).clone()
    lf = lift.detach().reshape(-1).to(flat.dtype)
    w = fade.repeat(n).to(flat.dtype)
    for _ in range(HUG_ROUNDS):
        f, g = F.value_and_gradient(local_w, flat.to(torch.float32), HUG_BAND)
        f, g = f.to(flat.dtype), g.to(flat.dtype)
        gl = _norm(g)
        excess = torch.where(gl > 1e-6, torch.clamp(f - lf, min=0.0), torch.zeros_like(f)) * w
        if float(excess.max()) < WRAP_SETTLED:
            break
        flat = flat - (excess / torch.clamp(gl, min=1e-6))[:, None] * g
    hugged = flat.reshape(n, K_, 3)
    for _ in range(2):
        hugged = torch.stack([_smooth(hugged[i]) for i in range(n)])
    return P + (hugged - P.detach())


def _sheet_widths(P: Tensor) -> Tensor:
    """Each fibre's share of the slab's width (n, K): the mean gap to its neighbours."""
    gap = _norm(P[1:] - P[:-1])
    return torch.cat([gap[:1], 0.5 * (gap[:-1] + gap[1:]), gap[-1:]])


def _slab(P: Tensor, ry: Tensor, volume: Tensor, name: str) -> tuple[F.Node, Tensor]:
    """A sheet as one slab: its fibres (n, K, 3) extended half a gap past the outer two (the patch's edges), resampled into a
    mid-surface every `SHEET_SPACING_MM`, each sample's half-thickness the fibres' `ry` interpolated there (the edge rows take
    their fibre's), floored at `SHEET_MIN_HALF_MM` and scaled so the slab's volume (2·h over the mid-surface's area) is
    `volume`. Returns the `F.ThickSurface` and the scaled half-thickness at the fibres (n, K)."""
    n, K_, _ = P.shape
    G = P.detach().to(torch.float64)
    H = ry.detach().to(torch.float64)
    G = torch.cat([G[:1] - 0.5 * (G[1:2] - G[:1]), G, G[-1:] + 0.5 * (G[-1:] - G[-2:-1])])
    H = torch.cat([H[:1], H, H[-1:]])
    across = float(_norm(G[1:] - G[:-1]).sum(0).max())
    along = float(_norm(G[:, 1:] - G[:, :-1]).sum(1).max())
    nu = max(2, int(math.ceil(across / SHEET_SPACING_MM)) + 1)
    nv = max(2, int(math.ceil(along / SHEET_SPACING_MM)) + 1)

    def resample(X: Tensor) -> Tensor:  # bilinear over the (n + 2, K) grid of rows (across) and samples (along)
        u = torch.linspace(0.0, X.shape[0] - 1.0, nu, dtype=torch.float64)
        v = torch.linspace(0.0, X.shape[1] - 1.0, nv, dtype=torch.float64)
        i0 = torch.clamp(u.floor().long(), 0, X.shape[0] - 2)
        j0 = torch.clamp(v.floor().long(), 0, X.shape[1] - 2)
        a = (u - i0)[:, None]
        b = (v - j0)[None, :]
        if X.dim() == 3:
            a, b = a[..., None], b[..., None]
        x00, x10 = X[i0][:, j0], X[i0 + 1][:, j0]
        x01, x11 = X[i0][:, j0 + 1], X[i0 + 1][:, j0 + 1]
        return (1 - a) * (1 - b) * x00 + a * (1 - b) * x10 + (1 - a) * b * x01 + a * b * x11

    S = resample(G)  # (nu, nv, 3)
    h0 = resample(H)  # (nu, nv)
    du, dv = S[1:, :-1] - S[:-1, :-1], S[:-1, 1:] - S[:-1, :-1]
    area = _norm(torch.cross(du, dv, dim=-1))  # (nu - 1, nv - 1) cell areas
    cell = lambda h: 0.25 * (h[:-1, :-1] + h[1:, :-1] + h[:-1, 1:] + h[1:, 1:])  # noqa: E731
    target = float(volume.detach())
    scale = 1.0
    for _ in range(4):  # the floor holds part of the slab: scale the rest until the volume is the target
        h = torch.clamp(h0 * scale, min=SHEET_MIN_HALF_MM)
        got = float((2.0 * cell(h) * area).sum())
        if got <= 0.0 or abs(got / target - 1.0) < 1e-3:
            break
        scale *= target / got
    h = torch.clamp(h0 * scale, min=SHEET_MIN_HALF_MM)
    at_fibres = torch.clamp(ry * scale, min=SHEET_MIN_HALF_MM)
    return F.ThickSurface(S.reshape(-1, 3), h.reshape(-1), name=name), at_fibres


def build_sheet(guides: Tensor, ups: Tensor, head: str, n: int, volume: Tensor, span: tuple[Tensor, Tensor] | Tensor,
                m: Tensor, taper: tuple[Tensor, Tensor], r_tendon: float, shortening: Tensor, belly_k: Tensor | None,
                across_k: float = SHEET_ACROSS_K, wrap: F.Node | None = None, closed: bool = False) -> Sheet:
    """A sheet head of `n` fibre lines between the routed `guides`, drawn onto the `wrap` surface under it (`_hug`) when one is
    given (the thickness solved first, the fibres hugged by it, then solved again on their new paths). Every fibre gets a share
    of `volume` by the thickness law across the sheet, its length and its width; its radius profile along the path is
    `solve_profile` (the belly law with the tendon neck; a `closed` band, one thickness all the way round), its half-thickness
    the section's area over its width (ry = r²/rx, rx `SHEET_OVERLAP` half-spacings and at least r). The slab through the fibres (`_slab`) is the head's field: one continuous
    piece, its volume exactly `volume`. (A union of the fibres as thin tubes came out in thousands of slivers where they
    thinned, and its smooth union inflated thin slabs.)"""
    P, U, width, c = sheet_fibres(guides, ups, n)
    wa = across_weight(c, across_k).to(P.dtype)

    def solved(P: Tensor, width: Tensor):
        lengths = torch.stack([_arc(P[i])[0] for i in range(n)])
        share = wa * lengths * width.mean(-1)
        v_slab = volume * share / share.sum()
        rx_l, ry_l, s0, s1 = [], [], 0.0, 1.0
        for i in range(n):
            prof = solve_profile(P[i], span, m, taper, v_slab[i] / SHEET_FILL, r_tendon, shortening, belly_k, closed)
            w_mean = torch.clamp(width[i].mean(), min=1e-3)
            r_peak = torch.clamp(prof.r.max(), min=1e-6)
            rx_peak = torch.maximum(SHEET_OVERLAP * 0.5 * w_mean, r_peak)
            rx_l.append(prof.r * (rx_peak / r_peak))
            ry_l.append(prof.r * (r_peak / rx_peak))
            s0, s1 = float(prof.s0.detach()), float(prof.s1.detach())
        return torch.stack(rx_l), torch.stack(ry_l), s0, s1

    rx, ry, s0, s1 = solved(P, width)
    if wrap is not None:
        P = _hug(P, wrap, ry + HUG_GAP)
        width = _sheet_widths(P)
        rx, ry, s0, s1 = solved(P, width)
    node, ry = _slab(P, ry, volume, head)
    return Sheet(head=head, points=P, rx=rx, ry=ry, up=U, volume_mm3=volume, node=node, s0=s0, s1=s1)


# ---------------------------------------------------------------------------------------------------------------- measures


def profile_curvature(r: Tensor, s0: float = 0.0, s1: float = 1.0, margin: float = 1.25 * BELLY_RAMP) -> Tensor:
    """The profile curvature |r''|·L²/r_max of a radius profile r (K,) sampled evenly along a path: the largest second
    difference (in units of the path length) over the belly's interior, `margin` of the belly in from each end (past its tendon
    necks, which are the junction, not the belly), over the largest radius. A bulb or a pinch breaks the bound, a sausage (a constant
    radius) has none."""
    K_ = r.shape[0]
    sigma = torch.linspace(0.0, 1.0, K_, dtype=r.dtype, device=r.device)[1:-1]
    d2 = (r[:-2] - 2.0 * r[1:-1] + r[2:]) * float(K_ - 1) ** 2
    lo, hi = s0 + margin * (s1 - s0), s1 - margin * (s1 - s0)
    pick = (sigma >= lo) & (sigma <= hi)
    if not bool(pick.any()):
        return torch.zeros((), dtype=r.dtype)
    return d2[pick].abs().max() / r.max()


def belly_curvature(k: float, margin: float = 1.25 * BELLY_RAMP, n: int = 401) -> float:
    """`profile_curvature` of the belly law itself (r_max 1, the belly the whole path) for the exponent k."""
    u = torch.linspace(0.0, 1.0, n, dtype=torch.float64)
    return float(profile_curvature(belly_shape(u, k), 0.0, 1.0, margin))


def section_aspect(s: Strand) -> float:
    """The width / thickness of a strand's section at its thickest sample."""
    r = s.rx * s.ry
    i = int(torch.argmax(r.detach()))
    return float(s.rx.detach()[i] / s.ry.detach()[i])


def peak_mean_curvature(node: F.Node, s: Strand, stations: int = 5, angles: int = 8, h: float = 1.0) -> float:
    """The largest |mean curvature| × r_max of a strand's surface on `node`, at `stations` samples across the belly's middle
    half, `angles` points round each section projected onto the surface: ½∇²f/|∇f| from central differences of the field
    (exact for a signed distance, a fair estimate for the tube's bound-like field). A round tube of radius r gives ½; a flat
    section of aspect a gives up to ½·a^1.5 at its edges; a bulb, a pinch or a kink gives more."""
    r = torch.sqrt(s.rx.detach() * s.ry.detach())
    K_ = r.shape[0]
    idx = sorted({int(round((s.s0 + (0.25 + 0.5 * q / max(stations - 1, 1)) * (s.s1 - s.s0)) * (K_ - 1))) for q in range(stations)})
    P = s.points.detach().to(torch.float64)
    T = _tangents(P)
    pts = []
    for i in idx:
        u = s.up[i].detach().to(torch.float64)
        w = torch.cross(T[i], u, dim=-1)
        w = w / torch.clamp(_norm(w), min=1e-9)
        for a in range(angles):
            th = 2.0 * math.pi * a / angles
            pts.append(P[i] + math.cos(th) * float(s.rx[i]) * w + math.sin(th) * float(s.ry[i]) * u)
    p = F.project(node, torch.stack(pts).to(torch.float32)).to(torch.float64)
    e = torch.eye(3, dtype=torch.float64) * h
    f0 = F.evaluate(node, p).to(torch.float64)
    fp = torch.stack([F.evaluate(node, p + e[j]).to(torch.float64) for j in range(3)])
    fm = torch.stack([F.evaluate(node, p - e[j]).to(torch.float64) for j in range(3)])
    lap = (fp + fm - 2.0 * f0[None]).sum(0) / (h * h)
    grad = ((fp - fm) / (2.0 * h)).norm(dim=0)
    return float((0.5 * lap / torch.clamp(grad, min=1e-6)).abs().max() * r.max())


def sheet_thickness(sheet: Sheet, station: float = 0.5, samples: int = 120, step: float = 0.25) -> tuple[Tensor, Tensor]:
    """The sheet's thickness across it at an arc fraction `station`: (lateral position (samples,) along the fibre line from
    the first to the last fibre's centre, thickness (samples,) of the field's inside along the flat face's normal, found by
    marching the node at `step` mm). A gap between fibres reads as 0, a fibre ridge as a bump."""
    i0 = int(round(station * (sheet.points.shape[1] - 1)))
    C = sheet.points[:, i0].detach().to(torch.float64)
    U = sheet.up[:, i0].detach().to(torch.float64)
    t = torch.linspace(0.0, 1.0, samples, dtype=torch.float64)
    lateral = _along(C, t)
    normal = U[0] + (U[-1] - U[0]) * t[:, None]
    normal = normal / torch.clamp(_norm(normal), min=1e-9)[:, None]
    reach = 3.0 * float(sheet.ry.detach().max()) + 2.0
    z = torch.arange(-reach, reach + 1e-9, step, dtype=torch.float64)
    p = lateral[:, None, :] + z[None, :, None] * normal[:, None, :]
    d = F.evaluate(sheet.node, p.reshape(-1, 3).to(torch.float32)).reshape(samples, -1)
    return t.to(torch.float64), (d < 0).sum(1).to(torch.float64) * step


def shape_measures(m: Muscle) -> dict[str, float]:
    """Per muscle: `curvature` the worst profile curvature of its strands and fibres, `aspect_max` / `aspect_min` the section
    aspects of its strands (its tubes; a sheet's fibres are wide by construction), `volume_error` |built − target| / target.
    Peak mean curvature needs the field and a strand (`peak_mean_curvature`)."""
    curv, asp = [], []
    for s in m.strands:
        if not s.guide:
            curv.append(float(profile_curvature(torch.sqrt(s.rx.detach() * s.ry.detach()), s.s0, s.s1)))
            asp.append(section_aspect(s))
    for sh in m.sheets:
        for i in range(sh.points.shape[0]):
            curv.append(float(profile_curvature(torch.sqrt(sh.rx[i].detach() * sh.ry[i].detach()), sh.s0, sh.s1)))
    target = float(m.target_volume_mm3)
    return {"curvature": max(curv, default=0.0), "aspect_max": max(asp, default=1.0), "aspect_min": min(asp, default=1.0),
            "volume_error": abs(float(m.volume_mm3) - target) / max(target, 1e-9)}


# ---------------------------------------------------------------------------------------------------------------- building


def _activation(rec: dict[str, Any], res: Resolved, activation) -> Tensor:
    a = None
    if isinstance(activation, Mapping):
        for key in (rec["id"], rec["base"], rec.get("group")):
            if key in activation:
                a = activation[key]
                break
    elif activation is not None:
        a = activation
    if a is None:
        a = res.get("dial.tone")
    if a is None:
        a = (rec.get("activation") or {}).get("rest", 0.0)
    a = a if isinstance(a, Tensor) else torch.as_tensor(float(a), dtype=frames.DTYPE)
    return torch.clamp(a.to(frames.DTYPE), 0.0, 1.0)


# The build dials each muscle group's hypertrophy reads (plans/<plan>/dials: hyp_<group>, 0.8–1.6; 1 when a plan has none).
HYPERTROPHY_DIALS = {
    "neck": "dial.hyp_neck", "shoulders": "dial.hyp_shoulders", "chest": "dial.hyp_chest", "back": "dial.hyp_back",
    "arms": "dial.hyp_arms", "forearms": "dial.hyp_forearms", "core": "dial.hyp_core", "glutes": "dial.hyp_glutes",
    "thighs": "dial.hyp_thighs", "calves": "dial.hyp_calves",
}


# The finer volume groups the inverse fit grows and shrinks (a record's `volume_group` overrides; a muscle named nowhere here
# is its own `group`). Heads of one muscle share its group.
VOLUME_GROUPS: dict[str, tuple[str, ...]] = {
    "deltoid": ("deltoid",),
    "pectoral": ("pectoralis_major", "pectoralis_minor"),
    "scapular": ("supraspinatus", "infraspinatus", "teres_minor", "subscapularis", "teres_major"),
    "arm_flexors": ("biceps_brachii", "brachialis", "coracobrachialis"),
    "arm_extensors": ("triceps_brachii", "anconeus"),
    "forearm": ("brachioradialis", "pronator_teres", "flexor_carpi_radialis", "palmaris_longus", "flexor_carpi_ulnaris",
                "flexor_digitorum_superficialis", "flexor_digitorum_profundus", "extensor_carpi_radialis_longus",
                "extensor_carpi_radialis_brevis", "extensor_digitorum", "extensor_digiti_minimi", "extensor_carpi_ulnaris",
                "supinator", "abductor_pollicis_longus", "extensor_pollicis_brevis", "extensor_pollicis_longus"),
    "back": ("trapezius_middle", "trapezius_lower", "rhomboid_minor", "rhomboid_major", "latissimus_dorsi", "levator_scapulae",
             "iliocostalis", "longissimus", "spinalis", "multifidus", "rotatores", "quadratus_lumborum"),
    "neck": ("trapezius_upper", "sternocleidomastoid", "splenius", "scalenes", "platysma"),
    "abdominal_wall": ("rectus_abdominis", "external_oblique", "internal_oblique", "transversus_abdominis"),
    "thoracic_wall": ("serratus_anterior", "intercostales_externi", "intercostales_interni"),
    "gluteal": ("gluteus_maximus", "gluteus_medius", "gluteus_minimus", "tensor_fasciae_latae", "deep_hip_rotators"),
    "hip_flexors": ("iliacus", "psoas_major", "sartorius"),
    "quadriceps": ("rectus_femoris", "vastus_lateralis", "vastus_medialis", "vastus_intermedius"),
    "hamstrings": ("biceps_femoris_long", "biceps_femoris_short", "semitendinosus", "semimembranosus"),
    "adductors": ("adductor_longus", "adductor_brevis", "adductor_magnus", "pectineus", "gracilis"),
    "calf": ("gastrocnemius", "soleus", "plantaris", "popliteus", "deep_posterior_leg"),
    "shin": ("tibialis_anterior", "extensor_digitorum_longus", "extensor_hallucis_longus", "peroneus_longus", "peroneus_brevis"),
}
_VOLUME_GROUP_OF = {base: g for g, bases in VOLUME_GROUPS.items() for base in bases}


def volume_group(rec: dict[str, Any]) -> str:
    """The volume group of a muscle record."""
    return rec.get("volume_group") or _VOLUME_GROUP_OF.get(rec["base"]) or rec["group"]


def muscle_groups(plan: Plan) -> dict[str, list[str]]:
    """Volume group -> the ids of its muscle instances, sorted. The keys are what `group_scale` takes."""
    out: dict[str, list[str]] = {}
    for mid, rec in plan.kind("muscles").items():
        out.setdefault(volume_group(rec), []).append(mid)
    return {g: sorted(ids) for g, ids in sorted(out.items())}


def _scale(group_scale: Mapping[str, Any] | None, rec: dict[str, Any]) -> Any:
    """The product of the scales a muscle's volume group and its coarse group have in `group_scale`; 1 if none."""
    if not group_scale:
        return 1.0
    out = 1.0
    for key in dict.fromkeys((volume_group(rec), rec.get("group"))):
        if key in group_scale:
            out = out * group_scale[key]
    return out


def _target_volume(rec: dict[str, Any], res: Resolved, group_scale: Mapping[str, Any] | None = None) -> Tensor:
    """mm³: mass / density × the group's hypertrophy dial × its volume group's `group_scale`."""
    base = rec["base"]
    vol = rec.get("volume") or {}
    if "mass" in vol:
        mass = measure(res, vol["mass"], (base, "volume.mass"))
    else:
        mass = measure(res, (rec.get("architecture") or {})["mass_g"], (base, "architecture.mass_g"))
    hyp = res.get(HYPERTROPHY_DIALS.get(rec.get("group"), ""))
    hyp = torch.ones((), dtype=frames.DTYPE) if hyp is None else hyp
    return mass / DENSITY * 1000.0 * hyp * torch.as_tensor(_scale(group_scale, rec), dtype=mass.dtype)


def _architecture(rec: dict[str, Any], res: Resolved) -> dict[str, Tensor]:
    arch = rec.get("architecture") or {}
    return {k: measure(res, arch[k], (rec["base"], f"architecture.{k}")) for k in ARCHITECTURE if k in arch}


def _head_span(head: dict[str, Any], res: Resolved, base: str, dtype):
    if "tendon_mm" in head:
        t = head["tendon_mm"]
        return tuple(measure(res, t.get(e, 0.0), (base, head["id"], f"tendon_mm.{e}")).to(dtype) for e in ("prox", "dist"))
    return res.value(head["belly"]["length_frac"]).to(dtype)


def _offset(P: Tensor, att: dict[str, Any], wrap: F.Node | None, res: Resolved) -> Tensor:
    if "offset_mm" not in att or wrap is None:
        return P
    return P + res.value(att["offset_mm"]).to(P.dtype) * _normals(wrap, P)


def _face(head: dict[str, Any], plan, res, skel, side, P: Tensor, wrap: F.Node | None) -> Tensor:
    """Unit normals (K, 3) of the strand's flat face."""
    up = (head.get("section") or {}).get("up", "normal")
    if up == "normal":
        return _normals(wrap, P)
    if isinstance(up, str):
        target = _landmark(plan, res, skel, up, side, True).to(P.dtype)
        d = target[None] - P
    else:
        v = res.value(up).to(P.dtype)
        if side == "R":
            v = v * torch.tensor([-1.0, 1.0, 1.0], dtype=P.dtype)
        d = v[None].expand_as(P)
    return d / torch.clamp(_norm(d), min=1e-9)[:, None]


def _rest_paths(plan: Plan, res: Resolved, skel: Skeleton, rec: dict[str, Any], posed: bool) -> Tensor:
    side = rec.get("side")
    out = []
    for head in rec["heads"]:
        ctrl = _controls(plan, res, skel, head, side, 1, posed)
        out.append(_route_length([p[0] for p, _ in ctrl], _wraps(plan, res, skel, [att for _, att in ctrl], side, posed)))
    return torch.stack(out)


def build_muscle(plan: Plan, res: Resolved, skel: Skeleton, rec: dict[str, Any], wrap: F.Node | None, dtype=torch.float32,
                 activation=None, group_scale: Mapping[str, Any] | None = None) -> Muscle:
    """One muscle instance routed over `wrap` (the bones and the deeper muscles); `group_scale` as in `build_muscles`."""
    side, base = rec.get("side"), rec["base"]
    a = _activation(rec, res, activation)
    shortening = (SHORTENING * a).to(dtype)
    target = _target_volume(rec, res, group_scale)
    heads = rec["heads"]
    shares = torch.stack([res.value(h.get("share", 1.0)) for h in heads])
    shares = shares / shares.sum()
    arch = _architecture(rec, res)
    penn = arch.get("pennation_deg", torch.zeros((), dtype=frames.DTYPE)).to(dtype) * (math.pi / 180.0)
    strands, tendons, fibers, lengths, sheets = [], [], [], [], []
    volume = torch.zeros((), dtype=dtype)
    sheet_spec = rec.get("sheet")
    across = bool(sheet_spec and sheet_spec.get("across_heads"))
    belly_of: list[tuple] = []  # each head's (span, m, taper, k): the across-heads sheet takes the middle head's
    for hi, head in enumerate(heads):
        n = int(head.get("strands", 1))
        first = len(strands)
        head_volume = torch.zeros((), dtype=dtype)
        distal_heads = len(heads) if rec.get("group") in ("forearms", "calves", "hands", "feet") else 1
        rt = R_TENDON / math.sqrt(n * distal_heads)
        sec = head.get("section") or {}
        root = torch.sqrt(res.value(sec.get("aspect", 1.0)).to(dtype))
        closed = bool(head.get("closed"))
        belly = head.get("belly") or {}
        k = res.value(belly["k"]).to(dtype) if "k" in belly else None
        m = torch.full((), 0.5, dtype=dtype) if k is not None or closed else res.value(belly["max_pos"]).to(dtype)
        taper = (m, m) if k is not None or closed else tuple(res.value(x).to(dtype) for x in belly["taper"])
        span = torch.ones((), dtype=dtype) if closed else _head_span(head, res, base, dtype)
        v_head = (target * shares[hi]).to(dtype)
        ctrl = _controls(plan, res, skel, head, side, n, True)
        wraps = _wraps(plan, res, skel, [att for _, att in ctrl], side, True)
        head_len = []
        raw_P = []
        belly_lens = []
        ctrl_pts = [_offset(p.to(dtype), att, _local_wrap(wrap, p, 45.0), res) for p, att in ctrl]
        for si in range(n):
            C = [cp[si] for cp in ctrl_pts]
            # a wrapping via the route has lifted off (its straight line clears the sphere through the via) is left out,
            # except at the wrist retinaculum/carpal tunnel where forearm pronation rotates the radius frame
            C = torch.stack([c for k_, c in enumerate(C) if wraps[k_] is None or ctrl[k_][1].get("around") == "wrist" or wrapped(
                C[k_ - 1].to(frames.DTYPE), C[k_ + 1].to(frames.DTYPE), wraps[k_], _off_axis(c.to(frames.DTYPE), wraps[k_]))[1]])
            P = catmull_rom(C, closed=closed)
            L0 = _norm(P[1:] - P[:-1]).sum()
            s0_0, s1_0 = _belly_bounds(L0, span)
            raw_P.append(P)
            belly_lens.append(torch.clamp((s1_0 - s0_0) * L0, min=1.0))
        belly_weights = torch.stack(belly_lens)
        belly_weights = belly_weights / torch.clamp(belly_weights.sum(), min=1e-9)
        P_list = list(raw_P)
        head_wrap = _local_wrap(wrap, torch.stack(P_list), 55.0)
        if head_wrap is not None:
            active = list(range(n))
            for it in range(WRAP_ITERATIONS):
                if not active:
                    break
                clears = []
                befores = {}
                for si in active:
                    P = P_list[si]
                    v_strand = v_head * belly_weights[si]
                    prof = solve_profile(P, span, m, taper, v_strand, rt, shortening, k, closed)
                    befores[si] = P
                    if it:
                        P_list[si] = _smooth(P)
                    clears.append(prof.r / root + MARGIN)
                P_list = _push_batch(P_list, active, head_wrap, clears)
                # settled: a strand that clears everything (or has stopped moving) needs no further rounds
                active = [si for si in active if float(_norm(P_list[si] - befores[si]).max()) >= WRAP_SETTLED]
        up_mode = (head.get("section") or {}).get("up", "normal")
        if up_mode == "normal":
            ups_all = _normals(head_wrap, torch.cat(P_list, dim=0))
            ups_list = list(ups_all.split([p.shape[0] for p in P_list], dim=0))
        else:
            ups_list = [_face(head, plan, res, skel, side, P_list[si], head_wrap) for si in range(n)]
        for si in range(n):
            P = P_list[si]
            v_strand = v_head * belly_weights[si]
            prof = solve_profile(P, span, m, taper, v_strand, rt, shortening, k, closed)
            up = ups_list[si]
            T = _tangents(P)
            n_perp = up - (up * T).sum(-1, keepdim=True) * T
            n_perp = n_perp / torch.clamp(_norm(n_perp), min=1e-9)[:, None]
            strands.append(Strand(points=P, rx=prof.r * root, ry=prof.r / root, up=up, head=head["id"],
                                  s0=float(prof.s0.detach()), s1=float(prof.s1.detach())))
            fibers.append(torch.cos(penn) * T + torch.sin(penn) * n_perp)
            t6 = torch.linspace(0.0, 1.0, 6, dtype=dtype)
            for end, lo, hi_ in (("prox", torch.zeros((), dtype=dtype), prof.s0), ("dist", prof.s1, torch.ones((), dtype=dtype))):
                tendons.append(Tendon(head=head["id"], strand=len(strands) - 1, end=end, points=_along(P, lo + (hi_ - lo) * t6),
                                      length_mm=(hi_ - lo) * prof.L))
            head_volume = head_volume + prof.volume
            head_len.append(prof.L)
        lengths.append(torch.stack(head_len).mean())
        belly_of.append((span, m, taper, k, closed))
        if across:
            continue
        if sheet_spec and n >= 2:
            # the routed strands are the sheet's guides: the fibres between them carry the head's whole volume
            guides = strands[first:]
            sh = build_sheet(torch.stack([g.points for g in guides]), torch.stack([g.up for g in guides]), head["id"],
                             int(sheet_spec.get("fibres", SHEET_FIBRES)), (target * shares[hi]).to(dtype), span, m, taper,
                             R_TENDON / math.sqrt(int(sheet_spec.get("fibres", SHEET_FIBRES))), shortening, k,
                             float(sheet_spec.get("across_k", SHEET_ACROSS_K)), wrap=head_wrap if sheet_spec.get("hug") else None,
                             closed=closed)
            sheets.append(sh)
            for gi, g in enumerate(guides):  # a guide stands for the fibre nearest it: its width share and its thickness
                fi = min(max(int(round(gi / (n - 1) * sh.points.shape[0] - 0.5)), 0), sh.points.shape[0] - 1)
                g.guide = True
                g.rx = sh.rx[fi] * (sh.points.shape[0] / (2.0 * (n - 1)))
                g.ry = sh.ry[fi]
            volume = volume + sh.volume_mm3
        else:
            volume = volume + head_volume
    if across:
        # one slab across every head (the deltoid's cap, the pectoral and latissimus fans, the gluteal sheet): the heads stay apart
        # for the routes, lengths and kinetics, their guides chained in one order round the origin
        guides = _chained([[g for g in strands if g.head == h["id"]] for h in heads])
        nf = int(sheet_spec.get("fibres", SHEET_FIBRES))
        span, m, taper, k, closed = belly_of[len(belly_of) // 2]
        g_pts = torch.stack([g.points for g in guides])
        sh = build_sheet(g_pts, torch.stack([g.up for g in guides]), rec["id"], nf, target.to(dtype),
                         span, m, taper, R_TENDON / math.sqrt(nf), shortening, k, float(sheet_spec.get("across_k", SHEET_ACROSS_K)),
                         wrap=_local_wrap(wrap, g_pts, HUG_BAND + 25.0) if sheet_spec.get("hug") else None, closed=closed)
        sheets.append(sh)
        for gi, g in enumerate(guides):
            fi = min(max(int(round(gi / max(len(guides) - 1, 1) * sh.points.shape[0] - 0.5)), 0), sh.points.shape[0] - 1)
            g.guide = True
            g.rx = sh.rx[fi] * (sh.points.shape[0] / (2.0 * max(len(guides) - 1, 1)))
            g.ry = sh.ry[fi]
        volume = sh.volume_mm3
    solid = [s for s in strands if not s.guide]
    tubes = [F.Tube(s.points, s.rx, s.ry, up=torch.cross(_tangents(s.points), s.up, dim=-1), name=f"{rec['id']}.{s.head}")
             for s in solid]
    raw = F.Union(tubes + [sh.node for sh in sheets], k=UNION_K)
    node = raw.named(rec["id"], layer="muscle", muscle=rec["id"], group=rec.get("group"))
    factor = res.value((rec.get("limits") or {}).get("max_length_factor", 1.0))
    flex = res.get("flex.muscle")
    flex = torch.ones((), dtype=frames.DTYPE) if flex is None else flex
    max_len = _rest_paths(plan, res, skel, rec, posed=False) * factor * flex
    if "fiber_length_cm" in arch and "pcsa_cm2" not in arch:  # PCSA = V·cos θ / L_fibre
        arch["pcsa_cm2"] = pcsa_mm2(target, arch["fiber_length_cm"] * 10.0, arch.get("pennation_deg", torch.zeros(
            (), dtype=frames.DTYPE)) * (math.pi / 180.0)) / 100.0
    return Muscle(id=rec["id"], base=base, side=side, group=rec.get("group"), layer=int(rec.get("layer", 4)), node=node,
                  strands=strands, tendons=tendons, volume_mm3=volume, target_volume_mm3=target.to(dtype),
                  length_mm=torch.stack(lengths), fibers=fibers, heads=[h["id"] for h in heads], activation=a,
                  max_length_mm=max_len, architecture=arch, sheets=sheets, raw=raw)


def build_muscles(plan: Plan, res: Resolved, skel: Skeleton, wrap: F.Node | None, dtype=torch.float32, ids=None,
                  activation=None, progress: Callable[[str, int, int], None] | None = None,
                  group_scale: Mapping[str, Any] | None = None) -> dict[str, Muscle]:
    """Every muscle instance (or those named in `ids`, instance or base ids), layer by layer from the deepest: each layer
    wraps over `wrap` (the bones' union) and every muscle built before it. `activation`: one value for all, or a mapping of
    instance id, base id or group to 0–1 (else `dial.tone`, else each record's `activation.rest`). The skeleton's landmarks
    must be filled (bones.make_bones). `progress(stage, done, total)` hears every muscle built. `group_scale`: volume group (or
    coarse group) -> a scalar (a torch tensor keeps the gradient) multiplying the target volume of its muscles, so the inverse
    fit can grow and shrink whole groups; see `muscle_groups`."""
    recs = [r for r in plan.kind("muscles").values() if ids is None or r["id"] in ids or r["base"] in ids]
    recs.sort(key=lambda r: (int(r.get("layer", 4)), r["id"]))
    out: dict[str, Muscle] = {}
    use_gpu_grid = (
        wrap is not None
        and len(recs) >= 16
        and group_scale is None
        and not (F._GRAPH.get() and torch.is_grad_enabled())
        and F.default_device().type == "cuda"
    )
    if use_gpu_grid:
        voxel = 3.0
        band = 55.0
        lo, hi = (F._vec(x) for x in wrap.bounds())
        lo = (lo - band).to(torch.float64)
        hi = (hi + band).to(torch.float64)
        dev = F.default_device()
        coarse = voxel * 3.0
        shape = [int(math.ceil(float(hi[i] - lo[i]) / voxel)) + 1 for i in range(3)]
        c_shape = [int(math.ceil(float(hi[i] - lo[i]) / coarse)) + 1 for i in range(3)]
        with torch.no_grad():
            c_axes = [torch.arange(c_shape[i], device=dev, dtype=torch.float32) * coarse + float(lo[i]) for i in range(3)]
            cX, cY, cZ = torch.meshgrid(*c_axes, indexing="ij")
            c_pts = torch.stack([cX, cY, cZ], -1).reshape(-1, 3)
            c_sdf = F.evaluate(wrap, c_pts, band=band + coarse * 2.0).reshape(c_shape)
            up = torch.nn.functional.interpolate(
                c_sdf[None, None], size=shape, mode="trilinear", align_corners=True
            )[0, 0]
            active = (up.abs() <= band).nonzero(as_tuple=False)
            lo_dev = lo.to(device=dev, dtype=torch.float32)
            if active.numel() > 0:
                f_pts = lo_dev + active.to(torch.float32) * voxel
                up[active[:, 0], active[:, 1], active[:, 2]] = F.evaluate(wrap, f_pts, band=band + voxel * 2.0)
        prev_layer_muscles: list[F.Node] = []
        shape_t = torch.tensor(shape, dtype=torch.long)
        for layer in sorted({int(r.get("layer", 4)) for r in recs}):
            if prev_layer_muscles:
                with torch.no_grad():
                    m_union = F.Union(prev_layer_muscles)
                    mlo, mhi = (F._vec(x) for x in m_union.bounds())
                    i0 = torch.clamp(torch.floor((mlo - band - lo) / voxel).to(torch.long), min=0)
                    i1 = torch.minimum(torch.ceil((mhi + band - lo) / voxel).to(torch.long) + 1, shape_t)
                    sub = up[i0[0]:i1[0], i0[1]:i1[1], i0[2]:i1[2]]
                    act = (sub > -band).nonzero(as_tuple=False)
                    if act.numel() > 0:
                        idx = act + i0.to(device=dev)
                        pts = lo_dev + idx.to(torch.float32) * voxel
                        m_sdf = F.evaluate(m_union, pts, band=band)
                        up[idx[:, 0], idx[:, 1], idx[:, 2]] = torch.minimum(up[idx[:, 0], idx[:, 1], idx[:, 2]], m_sdf)
            grid_under = F.Grid(up.cpu(), lo, voxel)
            prev_layer_muscles = []
            for rec in recs:
                if int(rec.get("layer", 4)) == layer:
                    if progress is not None:
                        progress("body: muscles", len(out), len(recs))
                    m = build_muscle(plan, res, skel, rec, grid_under, dtype, activation, group_scale)
                    out[rec["id"]] = m
                    prev_layer_muscles.append(m.raw if m.raw is not None else m.node)
        return out
    base_parts = list(wrap.children) if isinstance(wrap, F.Union) and float(F._vec(wrap.k)) == 0.0 else ([wrap] if wrap is not None else [])
    for layer in sorted({int(r.get("layer", 4)) for r in recs}):
        below = [m.raw if m.raw is not None else m.node for m in out.values()]
        parts = base_parts + below
        under = None if not parts else parts[0] if len(parts) == 1 else F.Union(parts)
        for rec in recs:
            if int(rec.get("layer", 4)) == layer:
                if progress is not None:
                    progress("body: muscles", len(out), len(recs))
                out[rec["id"]] = build_muscle(plan, res, skel, rec, under, dtype, activation, group_scale)
    return out


def muscle_lengths(plan: Plan, res: Resolved, skel: Skeleton) -> dict[str, Tensor]:
    """Musculotendon length per head (H,) of every muscle instance in the skeleton's pose: straight polylines through the
    attachments and vias (a line attachment at its middle), no fields. Float64."""
    return {mid: _rest_paths(plan, res, skel, rec, posed=True) for mid, rec in plan.kind("muscles").items()}


# ---------------------------------------------------------------------------------------------------------------- the tree


def _att_bones(plan: Plan, att: Any) -> set[str]:
    a = _att(att)
    refs = [a["landmark"]] if "landmark" in a else list(a.get("line") or [])
    names = [r["bone"] if isinstance(r, dict) else _split(r)[0] for r in refs] + ([a["point"]["bone"]] if "point" in a else [])
    return {plan.bones[b]["base"] if b in plan.bones else b for b in names}


def crossing(plan: Plan, joint_id: str) -> list[str]:
    """Base ids of the muscles crossing a joint (base or instance id): some head's origin and insertion bones lie on
    different sides of the joint in the bone tree."""
    jbase = plan.joints[joint_id]["base"] if joint_id in plan.joints else joint_id
    joints = plan.bases("joints")
    if jbase not in joints:
        raise PlanError(f"No joint {joint_id!r}.")
    kids: dict[str, list[str]] = {}
    for j in joints.values():
        kids.setdefault(j["parent"], []).append(j["child"])
    sub, todo = set(), [joints[jbase]["child"]]
    while todo:
        b = todo.pop()
        if b not in sub:
            sub.add(b)
            todo += kids.get(b, [])
    out = []
    for base, rec in plan.bases("muscles").items():
        for head in rec.get("heads") or []:
            o, i = _att_bones(plan, head["origin"]), _att_bones(plan, head["insertion"])
            if any((x in sub) != (y in sub) for x in o for y in i):
                out.append(base)
                break
    return sorted(out)


# ---------------------------------------------------------------------------------------------------------------- grooves

CLEFT_WIDTH = 3.0  # mm: an intermuscular cleft's width at the surface (UNVERIFIED)
CLEFT_DEPTH = 3.0  # mm (spec 3–8, UNVERIFIED)
CLEFT_GAP = 4.0  # mm: strands whose surfaces come this close have a cleft between them
SEPTUM_WIDTH, SEPTUM_DEPTH = 3.0, 4.0  # deltoid septa (UNVERIFIED)
LINEA_WIDTH = (10.0, 20.0)  # mm (spec §5.2)
LINEA_DEPTH = 3.0
INSCRIPTION_WIDTH, INSCRIPTION_DEPTH = 4.0, 3.0  # the rectus' tendinous dips, 2–4 mm (UNVERIFIED)
FASCIA_EDGE_WIDTH, FASCIA_EDGE_DEPTH = 6.0, 5.0  # thoracolumbar fascia edge, 3–8 mm (UNVERIFIED)


def _skin_side(s: Strand) -> Tensor:
    """The strand's points on its flat face (the centerline pushed out along `up` by the thickness radius)."""
    return (s.points + s.up * s.ry[:, None]).detach().to(frames.DTYPE)


def _cleft(a: list[Strand], b: list[Strand]) -> Tensor | None:
    """The line between the closest pair of strands of two muscles (or heads), on their flat faces, where their surfaces are
    within `CLEFT_GAP` of each other: face points of strand A, moved toward B's by A's share of the gap. None where they never come
    that close or fewer than three samples do."""
    best, pick = 2, None
    for sa in a:
        pa = sa.points.detach().to(frames.DTYPE)
        fa = _skin_side(sa)
        ra = torch.sqrt(sa.rx.detach() * sa.ry.detach()).to(frames.DTYPE)
        for sb in b:
            pb = sb.points.detach().to(frames.DTYPE)
            fb = _skin_side(sb)
            rb = torch.sqrt(sb.rx.detach() * sb.ry.detach()).to(frames.DTYPE)
            d = torch.cdist(pa, pb)
            gap = d - ra[:, None] - rb[None, :]
            j = torch.argmin(d, dim=1)
            g = gap[torch.arange(pa.shape[0]), j]
            close = g < CLEFT_GAP
            n = int(close.sum())
            if n > best:
                w = ra / torch.clamp(ra + rb[j], min=1e-9)
                mid = fa + (fb[j] - fa) * w[:, None]
                best, pick = n, mid[close]
    return pick


def _across(s: Strand, i: int) -> Tensor:
    """Unit direction across the strand at sample i, in its flat face."""
    T = _tangents(s.points.detach().to(frames.DTYPE))[i]
    w = torch.cross(T, s.up[i].detach().to(frames.DTYPE), dim=-1)
    return w / torch.clamp(_norm(w), min=1e-9)


def _heads(m: Muscle, head: str) -> list[Strand]:
    return [s for s in m.strands if s.head == head]


def _groove(gid: str, points: Tensor, width: float, depth: float, scale: float) -> dict[str, Any]:
    return {"id": gid, "points": points.detach().to(frames.DTYPE), "width_mm": width * scale, "depth_mm": depth * scale}


def grooves(plan: Plan, res: Resolved, skel: Skeleton, muscles: Mapping[str, Muscle]) -> list[dict[str, Any]]:
    """The fascia's tension lines on the muscles' surfaces, each `{id, points (n, 3) world mm, width_mm, depth_mm}` (all depths
    and the cleft and septum widths scale with the stature ratio):

    - clefts between neighbouring same-side muscles of layer `SUPERFICIAL` or above, where their surfaces lie within
      `CLEFT_GAP` (`<a>|<b>`);
    - the deltoid septa between its anterior (`clavicular`), lateral (`acromial`) and posterior (`spinal`) heads;
    - the linea alba between the two recti, its width the gap between them clamped to 10–20 mm;
    - the rectus' tendinous inscriptions: a transverse dip across the belly where one segment ends and the next begins;
    - the thoracolumbar fascia edge: the lateral border of iliocostalis, where the fascia meets the erector spinae.

    Depths and widths marked UNVERIFIED are design estimates (spec/muscles.md §5.2). `plan` and `skel` are the call shape of
    the plan's other stages; the geometry is entirely in the built `muscles`."""
    sc = float(res.ns["stature_ratio"])
    out: list[dict[str, Any]] = []
    muscles = {k: m for k, m in muscles.items() if isinstance(m, Muscle)}  # a stand-in tissue carries no strands to read
    sup = sorted((m for m in muscles.values() if m.layer >= SUPERFICIAL and m.strands), key=lambda m: m.id)
    boxes = {}
    for m in sup:
        P = torch.cat([s.points for s in m.strands]).detach()
        pad = float(torch.cat([torch.maximum(s.rx, s.ry) for s in m.strands]).detach().max()) + CLEFT_GAP
        boxes[m.id] = (P.min(0).values - pad, P.max(0).values + pad)
    for i, a in enumerate(sup):
        for b in sup[i + 1:]:
            if a.side != b.side or a.base == b.base:
                continue
            (alo, ahi), (blo, bhi) = boxes[a.id], boxes[b.id]
            if bool((alo > bhi).any() or (blo > ahi).any()):
                continue
            line = _cleft(a.strands, b.strands)
            if line is not None and line.shape[0] >= 3:
                out.append(_groove(f"{a.id}|{b.id}", line, CLEFT_WIDTH, CLEFT_DEPTH, sc))
    for m in muscles.values():
        if m.base == "deltoid":
            for (ha, hb) in (("clavicular", "acromial"), ("acromial", "spinal")):
                line = _cleft(_heads(m, ha), _heads(m, hb))
                if line is not None and line.shape[0] >= 3:
                    out.append(_groove(f"{m.id}.septum_{ha}_{hb}", line, SEPTUM_WIDTH, SEPTUM_DEPTH, sc))
        elif m.base == "iliocostalis" and m.side:
            s = m.strands[0]
            edge = _skin_side(s)
            across = torch.stack([_across(s, i) for i in range(edge.shape[0])])
            outward = 1.0 if float(edge[:, 0].mean()) >= 0.0 else -1.0
            flip = 1.0 if float((across[:, 0] * outward).mean()) >= 0.0 else -1.0
            line = edge + flip * across * s.rx.detach().to(frames.DTYPE)[:, None]
            out.append(_groove(f"{m.id}.fascia_edge", line, FASCIA_EDGE_WIDTH, FASCIA_EDGE_DEPTH, sc))
    rec = {m.side: m for m in muscles.values() if m.base == "rectus_abdominis"}
    if "L" in rec and "R" in rec:
        pts, widths = [], []
        for head in rec["L"].heads:
            for sl, sr in zip(_heads(rec["L"], head), _heads(rec["R"], head)):
                a, b = _skin_side(sl), _skin_side(sr)
                pts.append(0.5 * (a + b))
                widths.append(_norm(sl.points.detach().to(frames.DTYPE) - sr.points.detach().to(frames.DTYPE))
                              - sl.rx.detach().to(frames.DTYPE) - sr.rx.detach().to(frames.DTYPE))
        if pts:
            P, W = torch.cat(pts), torch.cat(widths)
            order = torch.argsort(P[:, 1])
            width = float(torch.clamp(torch.median(W), LINEA_WIDTH[0] * sc, LINEA_WIDTH[1] * sc))
            out.append({"id": "linea_alba", "points": P[order], "width_mm": width, "depth_mm": LINEA_DEPTH * sc})
    for m in muscles.values():
        if m.base != "rectus_abdominis" or not m.side:
            continue
        for h0, h1 in zip(m.heads, m.heads[1:]):
            lo, up = _heads(m, h0), _heads(m, h1)
            if not lo or not up:
                continue
            a, b = lo[0], up[0]
            ends = [(i, j) for i in (0, -1) for j in (0, -1)]
            i, j = min(ends, key=lambda e: float(_norm(a.points[e[0]] - b.points[e[1]])))
            c = 0.5 * (a.points[i] + b.points[j]).detach().to(frames.DTYPE)
            ry = 0.5 * float(a.ry.max() + b.ry.max())
            rx = max(float(a.rx.max()), float(b.rx.max()))
            u = 0.5 * (a.up[i] + b.up[j]).detach().to(frames.DTYPE)
            u = u / torch.clamp(_norm(u), min=1e-9)
            w = 0.5 * (_across(a, i) + _across(b, j))
            w = w / torch.clamp(_norm(w), min=1e-9)
            t = torch.linspace(-1.0, 1.0, 7, dtype=frames.DTYPE)[:, None]
            out.append(_groove(f"{m.id}.inscription_{h0}_{h1}", c + u * ry + t * w * rx, INSCRIPTION_WIDTH, INSCRIPTION_DEPTH, sc))
    return out


# ---------------------------------------------------------------------------------------------------------------- validation


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _value_issues(v: Any, where: str) -> list[str]:
    """A number, an expression or a Measure."""
    if _num(v) or isinstance(v, str):
        return []
    if isinstance(v, dict):
        return measure_issues(v, where)
    return [f"{where}: a number, an expression or a Measure."]


def _ref_issues(plan: Plan, ref: Any, sided: bool, where: str) -> list[str]:
    if not isinstance(ref, str) or "." not in ref:
        return [f"{where}: a landmark is 'bone.name', not {ref!r}."]
    bone, name = _split(ref)
    rec = plan.bases("bones").get(bone)
    if rec is None:
        rec = plan.bones.get(bone)
        if rec is None:
            return [f"{where}: no bone {bone!r} for landmark {ref!r}."]
        if sided:
            return [f"{where}: a sided muscle names bones by base id ({rec['base']!r}), not {bone!r}."]
    elif not sided and rec.get("sides"):
        return [f"{where}: {bone!r} is sided; an unsided muscle names the instance ({bone}_L or {bone}_R)."]
    names = set(rec.get("landmarks") or {}) | set(rec.get("anchors") or {}) | {"origin"}
    if name not in names:
        return [f"{where}: bone {bone!r} has no landmark or anchor {name!r} ({ref!r})."]
    return []


def _point_issues(plan: Plan, p: Any, sided: bool, where: str) -> list[str]:
    if not isinstance(p, dict) or not isinstance(p.get("local"), list) or len(p["local"]) != 3:
        return [f"{where}: {{bone, local: [x, y, z]}}."]
    return _ref_issues(plan, f"{p.get('bone')}.origin", sided, where)


def _attachment_issues(plan: Plan, att: Any, sided: bool, where: str) -> list[str]:
    a = _att(att)
    if not isinstance(a, dict):
        return [f"{where}: an attachment is {{landmark}}, {{line}} or {{point}}."]
    kinds = [k for k in ("landmark", "line", "point") if k in a]
    if len(kinds) != 1:
        return [f"{where}: give exactly one of landmark, line, point."]
    issues = []
    if "landmark" in a:
        issues += _ref_issues(plan, a["landmark"], sided, where)
    elif "line" in a:
        line = a["line"]
        if not isinstance(line, list) or len(line) < 2:
            issues.append(f"{where}.line: two or more landmarks.")
        else:
            for i, r in enumerate(line):
                issues += (_point_issues(plan, r, sided, f"{where}.line[{i}]") if isinstance(r, dict)
                           else _ref_issues(plan, r, sided, f"{where}.line[{i}]"))
    else:
        issues += _point_issues(plan, a["point"], sided, f"{where}.point")
    if "offset_mm" in a and not (_num(a["offset_mm"]) or isinstance(a["offset_mm"], str)):
        issues.append(f"{where}.offset_mm: a number or expression.")
    if "around" in a and not (".via[" in where and a["around"] in plan.bases("joints")):
        issues.append(f"{where}.around: a via wraps around a joint of the plan (a joint id).")
    elif "about" in a and not ("around" in a and any(d.get("name") == a["about"] and d.get("axis") not in ("TX", "TY", "TZ")
                                                 for d in plan.bases("joints")[a["around"]].get("dofs") or [])):
        issues.append(f"{where}.about: a rotation DOF of the joint it wraps around.")
    return issues


def validate_records(plan: Plan) -> list[str]:
    """Format errors of every muscle record, in words (empty when all are well formed)."""
    issues: list[str] = []
    for base, rec in plan.bases("muscles").items():
        w = f"muscles {base}"
        sided = bool(rec.get("sides"))
        if not isinstance(rec.get("homology"), str) or not rec["homology"]:
            issues.append(f"{w}: `homology` names the muscle's function.")
        if rec.get("group") not in GROUPS:
            issues.append(f"{w}: group must be one of {', '.join(GROUPS)}.")
        if "volume_group" in rec and not (isinstance(rec["volume_group"], str) and rec["volume_group"]):
            issues.append(f"{w}: `volume_group` is a group name.")
        if rec.get("layer") not in (1, 2, 3, 4):
            issues.append(f"{w}: layer is 1 (deepest) to 4 (superficial).")
        mtype = rec.get("type")
        if mtype not in TYPES:
            issues.append(f"{w}: type must be one of {', '.join(TYPES)}.")
        heads = rec.get("heads")
        if not isinstance(heads, list) or not heads:
            issues.append(f"{w}: `heads` is a list of one or more heads.")
            continue
        seen = set()
        has_line, max_strands, max_vias = False, 0, 0
        for i, h in enumerate(heads):
            hw = f"{w} head {h.get('id', i) if isinstance(h, dict) else i}"
            if not isinstance(h, dict) or not isinstance(h.get("id"), str):
                issues.append(f"{hw}: every head has a string id.")
                continue
            if h["id"] in seen:
                issues.append(f"{hw}: duplicate head id.")
            seen.add(h["id"])
            for key in ("origin", "insertion"):
                if key not in h:
                    issues.append(f"{hw}: no {key}.")
                else:
                    issues += _attachment_issues(plan, h[key], sided, f"{hw}.{key}")
                    has_line |= isinstance(h[key], dict) and "line" in h[key]
            via = h.get("via", [])
            if not isinstance(via, list):
                issues.append(f"{hw}.via: a list of attachments.")
                via = []
            for j, v in enumerate(via):
                issues += _attachment_issues(plan, v, sided, f"{hw}.via[{j}]")
                if j and isinstance(v, dict) and "around" in v and isinstance(via[j - 1], dict) and "around" in via[j - 1]:
                    issues.append(f"{hw}.via[{j}]: two wrapping vias in a row; put a plain via between them.")
            max_vias = max(max_vias, len(via))
            closed = h.get("closed", False)
            if not isinstance(closed, bool):
                issues.append(f"{hw}.closed: true or false (a ring: the route a loop, belly all the way round).")
            elif closed:
                if h.get("origin") != h.get("insertion") or len(via) < 2:
                    issues.append(f"{hw}: a closed head starts and ends on one attachment and runs round two or more vias.")
                if "tendon_mm" in h or "belly" in h:
                    issues.append(f"{hw}: a closed head is belly all the way round: no `tendon_mm` or `belly`.")
            if closed is not True:
                belly = h.get("belly")
                if not isinstance(belly, dict):
                    issues.append(f"{hw}: `belly` {{max_pos, taper}}.")
                    belly = {}
                bk = belly.get("k")
                if "k" in belly and not (isinstance(bk, str) or (_num(bk) and 1 <= bk <= 6)):
                    issues.append(f"{hw}.belly.k: the Argon belly exponent between 1 and 6.")
                mp = belly.get("max_pos")
                if "k" not in belly and not (isinstance(mp, str) or (_num(mp) and 0 < mp < 1)):
                    issues.append(f"{hw}.belly.max_pos: a fraction strictly between 0 and 1.")
                taper = belly.get("taper")
                if "k" not in belly and not (isinstance(taper, list) and len(taper) == 2 and all(
                        isinstance(t, str) or (_num(t) and t > 0) for t in taper)):
                    issues.append(f"{hw}.belly.taper: two positive exponents [rise, fall].")
                has_t, has_f = "tendon_mm" in h, "length_frac" in belly
                if has_t == has_f:
                    issues.append(f"{hw}: give exactly one of `tendon_mm` or `belly.length_frac`.")
                if has_f and not (isinstance(belly["length_frac"], str) or (_num(belly["length_frac"]) and 0 < belly["length_frac"] <= 1)):
                    issues.append(f"{hw}.belly.length_frac: a fraction in (0, 1].")
                if has_t:
                    t = h["tendon_mm"]
                    if not isinstance(t, dict) or not set(t) <= {"prox", "dist"}:
                        issues.append(f"{hw}.tendon_mm: {{prox, dist}}.")
                    else:
                        for e, v in t.items():
                            issues += _value_issues(v, f"{hw}.tendon_mm.{e}")
            sec = h.get("section", {})
            if not isinstance(sec, dict):
                issues.append(f"{hw}.section: {{aspect, up}}.")
                sec = {}
            asp = sec.get("aspect", 1.0)
            if not (isinstance(asp, str) or (_num(asp) and 0.2 <= asp <= 50)):
                issues.append(f"{hw}.section.aspect: width / thickness between 0.2 and 50.")
            up = sec.get("up", "normal")
            if isinstance(up, str):
                if up != "normal":
                    issues += _ref_issues(plan, up, sided, f"{hw}.section.up")
            elif not (isinstance(up, list) and len(up) == 3):
                issues.append(f"{hw}.section.up: 'normal', a landmark or [x, y, z].")
            n = h.get("strands", 1)
            if not isinstance(n, int) or isinstance(n, bool) or n < 1:
                issues.append(f"{hw}.strands: a whole number ≥ 1.")
                n = 1
            max_strands = max(max_strands, n)
            share = h.get("share", 1.0)
            if not (isinstance(share, str) or (_num(share) and share > 0)):
                issues.append(f"{hw}.share: a positive number.")
        if mtype == "multi_head" and len(heads) < 2:
            issues.append(f"{w}: a multi_head muscle has two or more heads.")
        if mtype in ("fan", "sheet") and not (has_line and max_strands >= 2):
            issues.append(f"{w}: a {mtype} spreads two or more strands along a `line` attachment.")
        if mtype == "sphincter" and max_vias < 2:
            issues.append(f"{w}: a sphincter is routed around two or more vias.")
        sheet = rec.get("sheet")
        if sheet is not None:
            if not isinstance(sheet, dict) or not set(sheet) <= {"fibres", "across_k", "hug", "across_heads"}:
                issues.append(f"{w}.sheet: {{fibres, across_k, hug, across_heads}}.")
            elif not isinstance(sheet.get("hug", False), bool):
                issues.append(f"{w}.sheet.hug: true or false (whether the fibres are drawn onto what lies under them).")
            elif not isinstance(sheet.get("across_heads", False), bool):
                issues.append(f"{w}.sheet.across_heads: true or false (one slab across every head, or one per head).")
            else:
                nf = sheet.get("fibres", SHEET_FIBRES)
                if not (isinstance(nf, int) and not isinstance(nf, bool) and nf >= max(2, max_strands)):
                    issues.append(f"{w}.sheet.fibres: a whole number, at least the heads' strands ({max_strands}).")
                ak = sheet.get("across_k", SHEET_ACROSS_K)
                if not (_num(ak) and 1 <= ak <= 6):
                    issues.append(f"{w}.sheet.across_k: the exponent of the thickness law across the fibres, 1 to 6.")
            if not (has_line and max_strands >= 2):
                issues.append(f"{w}: a sheet spreads two or more strands along a `line` attachment.")
        arch = rec.get("architecture", {})
        if not isinstance(arch, dict):
            issues.append(f"{w}.architecture: Measures {', '.join(ARCHITECTURE)}.")
            arch = {}
        for k, v in arch.items():
            if k not in ARCHITECTURE:
                issues.append(f"{w}.architecture: unknown key {k!r} (have {', '.join(ARCHITECTURE)}).")
            else:
                issues += measure_issues(v, f"{w}.architecture.{k}")
        if mtype == "pennate" and "pennation_deg" not in arch:
            issues.append(f"{w}: a pennate muscle gives architecture.pennation_deg.")
        vol = rec.get("volume", {})
        if not isinstance(vol, dict) or not set(vol) <= {"mass"}:
            issues.append(f"{w}.volume: {{mass: Measure}}.")
            vol = {}
        if "mass" in vol:
            issues += measure_issues(vol["mass"], f"{w}.volume.mass")
        elif "mass_g" not in arch:
            issues.append(f"{w}: give volume.mass or architecture.mass_g.")
        act = rec.get("activation", {})
        rest = act.get("rest", 0.0) if isinstance(act, dict) else None
        if not (_num(rest) and 0 <= rest <= 1):
            issues.append(f"{w}.activation.rest: a number in [0, 1].")
        lim = rec.get("limits", {})
        mlf = lim.get("max_length_factor", 1.0) if isinstance(lim, dict) else None
        if not (isinstance(mlf, str) or (_num(mlf) and mlf >= 1)):
            issues.append(f"{w}.limits.max_length_factor: a number ≥ 1.")
    return issues
