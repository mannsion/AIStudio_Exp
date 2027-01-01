"""Foot bones: the seven tarsals from per-bone shape tables, the five metatarsals and the fourteen toe phalanges (docs/design.md
§4 irregular and digit-chain classes; spec/skeleton.md §4.1, §7).

Every foot bone frame is world-aligned with the talus (the ankle's `rest_world` carries the toe-out; every other foot joint
rests at 0), so the foot is authored in one coordinate system: the talus frame at the talocrural centre, +X lateral, +Y up,
+Z toward the toes. The `foot` measures record resolves the ANSUR foot length, the derived breadth, ball-of-foot and arch
ratios and every joint centre as `foot.*` derived values; a bone's anchors are its children's joint centres minus its own, so
a generator reads where its articular ends go from `ctx.anchor`. Shape-table numbers are millimetres at the reference foot
(246.3 mm, the ANSUR female mean) scaled by `foot.scale`; a string is an absolute plan expression. The metatarsal heads and
the calcaneal medial process reach exactly the points the contact anchors name (the floor plus their pads), so the
skeleton's grounding sets heel and forefoot on one plane.

- `tarsal`: a smooth union of parts placed on the bone's origin or its anchors (`ellipsoid`, `cone`, `cylinder`, `box`,
  `span`: a squared tube between two placed points, `intersect`), minus optional `cuts` (the navicular's socket for the talar
  head); `points` are its landmarks.
- `metatarsal`: base block, dorsally bowed shaft and head along the line from the TMT centre to the `mtp` anchor (the head
  centre); landmarks `mt<n>_head` (the medial, lateral or dorsal prominence), `mt<n>_base`, `mt<n>_tuberosity` (5th).
- `toe_phalanx`: a waisted tube from just beyond its joint (`start`: the parent's head radius plus a cartilage gap) to the
  next joint centre, or to the `tip` anchor (the front of the tuft) for a distal phalanx; landmarks `base`, `head`, or
  `toe<n>_tip` and `nail_bed`.
"""
from __future__ import annotations

import torch

from . import BoneShape, generator
from .. import field as F
from ..schema import PlanError

Tensor = torch.Tensor


def _mm(ctx, v) -> Tensor:
    """A shape value: numbers are millimetres at the reference foot (× foot.scale), strings absolute expressions."""
    if isinstance(v, (list, tuple)):
        return torch.stack([_mm(ctx, x) for x in v])
    if isinstance(v, str):
        return ctx.value(v)
    return ctx.value(v) * ctx.get("foot.scale")


def _at(ctx, name) -> Tensor:
    if name in (None, "origin"):
        return torch.zeros(3, dtype=ctx.dtype)
    return ctx.anchor(name)[:3, 3]


def _point(ctx, spec: dict) -> Tensor:
    return _at(ctx, spec.get("at")) + _mm(ctx, spec.get("c", [0, 0, 0]))


def _unit(v: Tensor) -> Tensor:
    return v / torch.sqrt((v * v).sum() + 1e-12)


def _axes(d: Tensor) -> tuple[Tensor, Tensor]:
    """Lateral and dorsal unit axes across a bone's long axis `d` (the foot frame is world-aligned: up is +Y)."""
    up = torch.tensor([0.0, 1.0, 0.0], dtype=d.dtype)
    u = _unit(torch.cross(up, d, dim=-1))
    return u, torch.cross(d, u, dim=-1)


def _part(ctx, spec: dict) -> F.Node:
    kind = spec.get("type")
    if kind == "ellipsoid":
        return F.Ellipsoid(_point(ctx, spec), _mm(ctx, spec["r"]))
    if kind == "cone":
        b = _point(ctx, {"at": spec.get("to"), "c": spec.get("c2", [0, 0, 0])})
        return F.RoundCone(_point(ctx, spec), b, _mm(ctx, spec["r"]), _mm(ctx, spec["r2"]))
    if kind == "cylinder":
        b = _point(ctx, {"at": spec.get("at"), "c": spec["c2"]})
        return F.Cylinder(_point(ctx, spec), b, _mm(ctx, spec["r"]), round=_mm(ctx, spec.get("round", 0)))
    if kind == "box":
        return F.Box(_point(ctx, spec), _mm(ctx, spec["half"]), round=_mm(ctx, spec.get("round", 0)))
    if kind == "span":
        A = _point(ctx, spec)
        B = _point(ctx, {"at": spec.get("to"), "c": spec.get("c2", [0, 0, 0])})
        d = _unit(B - A)
        u, _ = _axes(d)
        rx, ry = _mm(ctx, spec["rx"]), _mm(ctx, spec["ry"])
        cap = float(spec.get("cap", 0.4))
        inset = cap * 0.5 * (rx + ry) + _mm(ctx, spec.get("gap", 0.8))
        pts = torch.stack([A + d * inset, B - d * inset])
        return F.Tube(pts, torch.stack([rx, rx]), torch.stack([ry, ry]), up=u, power=float(spec.get("power", 3.0)), cap=cap)
    if kind == "intersect":
        return F.Intersect([_part(ctx, p) for p in spec["parts"]], k=float(spec.get("k", 0.0)))
    raise PlanError(f"Bone {ctx.bone!r}: unknown tarsal part type {kind!r}.")


@generator("tarsal")
def tarsal(ctx) -> BoneShape:
    shape = ctx.record.get("shape") or {}
    parts = [_part(ctx, p) for p in shape.get("parts", [])]
    if not parts:
        raise PlanError(f"Bone {ctx.bone!r}: a tarsal needs shape.parts.")
    node: F.Node = F.Union(parts, k=float(shape.get("blend", 2.0)))
    cuts = [_part(ctx, p) for p in shape.get("cuts", [])]
    if cuts:
        node = F.Subtract(node, F.Union(cuts), k=float(shape.get("cut_blend", 1.0)))
    landmarks = {name: _point(ctx, spec) for name, spec in (shape.get("points") or {}).items()}
    return BoneShape(node, landmarks=landmarks, meta={"parts": len(parts)})


@generator("metatarsal")
def metatarsal(ctx) -> BoneShape:
    sh = ctx.record["shape"]
    ray = int(sh["ray"])
    head = ctx.anchor("mtp")[:3, 3]
    L = torch.sqrt((head * head).sum())
    d = head / L
    u, v = _axes(d)
    R = torch.stack([u, v, d], dim=1)
    brx, bry = _mm(ctx, sh["base"])
    blen = _mm(ctx, sh["base_len"])
    srx, sry = _mm(ctx, sh["shaft"])
    hrx, hry, hrz = _mm(ctx, sh["head"])
    gap = _mm(ctx, sh.get("gap", 0.8))
    base_c = d * (blen + gap)
    parts: list[F.Node] = [F.Ellipsoid(base_c, torch.stack([brx, bry, blen]), R)]
    # the shaft is dorsally convex: its middle rises by `bow` above the base-to-head line
    mid = d * (0.5 * (2 * blen + gap + L - hrz)) + v * _mm(ctx, sh.get("bow", 1.5))
    line = torch.stack([d * (1.5 * blen + gap), mid, head - d * (0.5 * hrz)])
    parts.append(F.Tube(line, torch.stack([1.2 * srx, srx, 1.1 * srx]), torch.stack([1.15 * sry, sry, 1.2 * sry]), up=u))
    # the head is authored in the foot frame so its plantar point meets the contact anchor and its sides set the breadth
    parts.append(F.Ellipsoid(head, torch.stack([hrx, hry, hrz])))
    zero = hrx * 0
    side = sh.get("head_side", "dorsal")
    prominence = {"medial": torch.stack([-hrx, zero, zero]), "lateral": torch.stack([hrx, zero, zero]),
                  "dorsal": torch.stack([zero, hry, zero])}[side]
    landmarks = {f"mt{ray}_head": head + prominence, f"mt{ray}_base": base_c + v * bry}
    tub = sh.get("tuberosity")
    if tub:
        c, r = _mm(ctx, tub["c"]), _mm(ctx, tub["r"])
        parts.append(F.Ellipsoid(c, r))
        landmarks[f"mt{ray}_tuberosity"] = c + torch.stack([r[0], zero, zero])
    node = F.Union(parts, k=float(sh.get("blend", 2.0)))
    return BoneShape(node, landmarks=landmarks, meta={"length": L + hrz, "head_radius": hry})


@generator("toe_phalanx")
def toe_phalanx(ctx) -> BoneShape:
    sh = ctx.record["shape"]
    n = int(sh["digit"])
    tip = bool(sh.get("tip", False))
    end = ctx.anchor(sh["end"])[:3, 3]
    L = torch.sqrt((end * end).sum())
    d = end / L
    u, v = _axes(d)
    brx, bry = _mm(ctx, sh["base"])
    hrx, hry = _mm(ctx, sh["head"])
    rb, rh = 0.5 * (brx + bry), 0.5 * (hrx + hry)
    # a distal phalanx ends at the front of its tuft (the `tip` anchor); the others at the next joint's centre
    b_at = L - rh if tip else L
    a_at = torch.minimum(_mm(ctx, sh["start"]) + rb, b_at - 0.5)
    a, b = d * a_at, d * b_at
    if tip:
        node = F.Tube(torch.stack([a, b]), torch.stack([brx, hrx]), torch.stack([bry, hry]), up=u)
    else:
        w = float(sh.get("waist", 0.78))
        node = F.Tube(torch.stack([a, 0.5 * (a + b), b]), torch.stack([brx, w * 0.5 * (brx + hrx), hrx]),
                      torch.stack([bry, w * 0.5 * (bry + hry), hry]), up=u)
    landmarks = {"base": a + v * bry}
    if tip:
        landmarks[f"toe{n}_tip"] = d * L
        landmarks["nail_bed"] = 0.5 * (a + b) + v * (0.5 * (bry + hry))
    else:
        landmarks["head"] = b + v * hry
    return BoneShape(node, landmarks=landmarks, meta={"length": b_at + rh - a_at + rb})
