"""Hand bones: the eight carpals, five metacarpals and fourteen phalanges of one hand, grown from the ANSUR hand length and
breadth (spec/skeleton.md §4.1) and the digit proportions of the human plan (plans/human/bones/hand.json; the per-bone ratios
and every shape value here are unverified, spec/skeleton.md §7).

Every bone is built in its own frame (plans/human/joints/hand.json: carpals fixed on the `hand` segment, whose origin is the
radiocarpal joint centre, metacarpals on `cmc1`…`cmc5`, phalanges on `mcp`/`pip`/`dip`/`ip`), authored for the left hand in
the anatomical position: +X toward the thumb, +Y proximal, +Z palmar. Articular surfaces are carved, not drawn: a bone
subtracts its partners' raw shapes grown by the cartilage gap `hand.gap`, so facing surfaces stay exactly one gap apart and
take each other's form (the capitate head in the lunate's concavity, a proximal phalanx's cup on the metacarpal head, the
median ridge of a middle phalanx in the pulley of the proximal one). A carpal carves the carpals before it in `PRIORITY`; a
metacarpal carves every carpal and the metacarpal on its radial side; a phalanx carves its parent. Bones that never touch
are therefore never closer than one gap either.

- `carpal`: a cluster of ellipsoids per bone from `CARPALS` (reference millimetres for a carpus 55 mm wide and 40 mm high,
  x and z scaled by `hand.scale_x`, y by `hand.scale_y`); the distal row's facets for the metacarpal bases (`snap` parts)
  end half a gap proximal of the metacarpal's frame origin, along its axis, so the CMC joint centre sits mid-gap.
- `metacarpal`: base, dorsally bowed shaft, condyle-sphere head centred on its `mcp` anchor (the MCP joint centre), palmar
  condyle and collateral tubercles; a record with `shape.styloid` (the third) gets its styloid process.
- `phalanx`: concave base on the parent's head, shaft bowed dorsally, bicondylar pulley head centred on its one distal anchor;
  without a distal anchor (a distal phalanx) the shaft ends in a flattened tuft carrying `tip` and `nail_bed`.
"""
from __future__ import annotations

import math

import torch

from .. import field as F, frames
from ..schema import PlanError
from ..skeleton import anchor_local
from . import BoneShape, GenContext, generator

Tensor = torch.Tensor

K_CARPAL = 1.5  # mm: smooth union inside one carpal
K_METACARPAL = 1.2
K_PHALANX = 0.8

# Reference carpus (left hand, hand frame, mm): 55 mm wide (x), 40 mm from the radiocarpal centre to the CMC3 joint (y).
# Parts: ("e", centre, radii) an axis-aligned ellipsoid; ("snap", metacarpal, radii) an ellipsoid in that metacarpal's frame
# whose distal pole ends half a gap proximal of the metacarpal's origin (its base facet). Landmarks are reference points.
CARPALS: dict[str, dict] = {
    "capitate": {
        "parts": [("e", (-1.0, -20.5, -1.0), (6.5, 6.5, 7.0)), ("snap", "metacarpal3", (7.5, 9.1, 8.5))],
        "landmarks": {"center": (-1.0, -27.0, -1.5)},
    },
    "hamate": {
        "parts": [("e", (-13.5, -29.0, 0.0), (7.5, 8.5, 8.0)), ("e", (-15.5, -31.0, 4.5), (3.0, 4.0, 4.0)),
                  ("e", (-17.5, -33.5, 10.5), (2.5, 4.5, 4.5)),
                  ("snap", "metacarpal4", (5.0, 3.0, 6.0)), ("snap", "metacarpal5", (5.0, 3.0, 6.0))],
        "landmarks": {"center": (-13.5, -29.0, 0.0), "hook": (-17.5, -33.5, 15.0)},
    },
    "lunate": {
        "parts": [("e", (-3.0, -10.0, -0.5), (7.5, 8.0, 8.0)), ("e", (-3.0, -11.0, 5.5), (6.0, 6.5, 5.0))],
        "landmarks": {"center": (-3.0, -10.0, 0.0)},
    },
    "scaphoid": {
        "parts": [("e", (9.0, -9.0, -1.0), (6.5, 7.0, 7.0)), ("e", (9.5, -16.5, 1.0), (6.5, 6.0, 6.5)),
                  ("e", (17.0, -21.0, 7.0), (5.0, 5.0, 5.5))],
        "landmarks": {"center": (11.0, -14.0, 1.5), "tubercle": (17.0, -21.0, 12.5)},
    },
    "trapezoid": {
        "parts": [("e", (9.5, -28.0, -2.0), (5.5, 7.0, 7.0)), ("snap", "metacarpal2", (5.0, 3.5, 6.0))],
        "landmarks": {"center": (9.5, -29.0, -2.0)},
    },
    "trapezium": {
        "parts": [("e", (19.5, -29.0, 3.0), (6.5, 7.0, 7.0)), ("e", (19.0, -30.0, 10.0), (3.5, 5.0, 3.0)),
                  ("snap", "metacarpal1", (5.5, 3.0, 5.5))],
        "landmarks": {"center": (19.5, -29.0, 3.0), "tubercle": (19.0, -30.0, 13.0)},
    },
    "triquetrum": {
        "parts": [("e", (-14.0, -15.5, -1.5), (6.5, 7.0, 6.0))],
        "landmarks": {"center": (-14.0, -15.5, -1.5)},
    },
    "pisiform": {
        "parts": [("e", (-15.0, -16.0, 7.0), (4.5, 5.0, 4.0))],
        "landmarks": {"center": (-15.0, -16.0, 7.0), "apex": (-15.0, -16.0, 11.0)},
    },
}
PRIORITY = ("capitate", "hamate", "lunate", "scaphoid", "trapezoid", "trapezium", "triquetrum", "pisiform")


# ---------------------------------------------------------------------------------------------------------------- helpers


def _inst(ctx: GenContext, base: str) -> str:
    return f"{base}_{ctx.side}" if ctx.side else base


def _rec(ctx: GenContext, base: str) -> dict:
    return ctx.plan.get("bones", _inst(ctx, base))


def _shape(ctx: GenContext, base: str, name: str) -> Tensor:
    """A design value from another bone record's `shape` block, evaluated."""
    spec = (_rec(ctx, base).get("shape") or {}).get(name)
    if spec is None:
        raise PlanError(f"Bone {base!r} has no shape parameter {name!r}.")
    return ctx.value(spec)


def _anchor(ctx: GenContext, base: str, name: str) -> Tensor:
    """Another bone's anchor in that bone's own left-authored frame."""
    M = anchor_local(ctx.plan, ctx.res, _inst(ctx, base), name)
    return (frames.mirror(M) if ctx.side == "R" else M).to(ctx.dtype)


def _frame(ctx: GenContext, base: str) -> Tensor:
    """Another bone of this hand: its frame in this bone's left-authored local frame (rest)."""
    return ctx.other(_inst(ctx, base))


def _inv(M: Tensor) -> Tensor:
    R, t = M[:3, :3], M[:3, 3]
    return torch.cat([torch.cat([R.T, (-(R.T @ t))[:, None]], 1), M[3:]], 0)


def _apply(M: Tensor, p: Tensor) -> Tensor:
    return M[:3, :3] @ p + M[:3, 3]


def _ref(xyz, sx: Tensor, sy: Tensor) -> Tensor:
    return torch.stack([xyz[0] * sx, xyz[1] * sy, xyz[2] * sx])


def _parent(ctx: GenContext, base: str) -> tuple[str, str]:
    """(frame joint base id, parent bone base id) of a digit bone."""
    j = _rec(ctx, base)["frame"]["joint"]
    jrec = ctx.plan.get("joints", f"{j}_{ctx.side}" if ctx.side else j)
    return j, jrec["parent"]


def _profile(a: Tensor, b: Tensor, bow: Tensor, rx: list, ry: list, dtype) -> F.Tube:
    """A shaft from `a` to `b` bowed dorsally (−z) by `bow` at mid-length; radii knots evenly along it (x wide, z deep)."""
    n = len(rx)
    t = torch.linspace(0.0, 1.0, n, dtype=dtype)
    ez = torch.tensor([0.0, 0.0, 1.0], dtype=dtype)
    pts = a[None] + t[:, None] * (b - a)[None] + (-bow * torch.sin(math.pi * t))[:, None] * ez[None]
    return F.Tube(pts, torch.stack(rx), torch.stack(ry), up=[1.0, 0.0, 0.0])


# ---------------------------------------------------------------------------------------------------------------- carpals


def _carpal_raw(ctx: GenContext, base: str) -> F.Node:
    """A carpal's uncarved ellipsoid cluster in HAND-frame coordinates (left-authored)."""
    sx, sy, g = ctx.get("hand.scale_x"), ctx.get("hand.scale_y"), ctx.get("hand.gap")
    to_hand = _inv(_frame(ctx, "hand"))
    parts = []
    for kind, a, r in CARPALS[base]["parts"]:
        radii = torch.stack([r[0] * sx, r[1] * sy, r[2] * sx])
        if kind == "e":
            parts.append(F.Ellipsoid(_ref(a, sx, sy), radii))
        else:
            M = to_hand @ _frame(ctx, a)  # the metacarpal's frame in hand coordinates
            R = M[:3, :3]
            parts.append(F.Ellipsoid(M[:3, 3] + R[:, 1] * (g / 2 + radii[1]), radii, R))
    return F.Union(parts, k=K_CARPAL)


@generator("carpal")
def carpal(ctx: GenContext) -> BoneShape:
    base = ctx.base
    if base not in CARPALS:
        raise PlanError(f"Bone {ctx.bone!r}: the carpal generator has no shape for {base!r}.")
    g = ctx.get("hand.gap")
    node = _carpal_raw(ctx, base)
    above = PRIORITY[:PRIORITY.index(base)]
    if above:
        node = F.Subtract(node, F.Offset(F.Union([_carpal_raw(ctx, b) for b in above]), g))
    hand = _frame(ctx, "hand")
    sx, sy = ctx.get("hand.scale_x"), ctx.get("hand.scale_y")
    landmarks = {k: _apply(hand, _ref(p, sx, sy)) for k, p in CARPALS[base]["landmarks"].items()}
    return BoneShape(F.Transform(node, hand), landmarks=landmarks, meta={"gap": g, "carved_by": list(above)})


# ---------------------------------------------------------------------------------------------------------------- metacarpals


def _metacarpal_raw(ctx: GenContext, base: str) -> F.Node:
    """A metacarpal's uncarved shape in its own frame: origin at the CMC joint centre, head centred on its `mcp` anchor."""
    g = ctx.get("hand.gap")
    rh = ctx.get(f"{base}.head_r")
    head = _anchor(ctx, base, "mcp")[:3, 3]
    bw, bd, bl = _shape(ctx, base, "base_w"), _shape(ctx, base, "base_d"), _shape(ctx, base, "base_len")
    sw, sd, bow = _shape(ctx, base, "shaft_w"), _shape(ctx, base, "shaft_d"), _shape(ctx, base, "bow")
    base_c = ctx.vec(0.0, g - bl, 0.0)  # the raw base reaches one gap past the joint centre; the carve trims it
    parts = [F.Ellipsoid(base_c, torch.stack([bw, bl, bd]))]
    if "styloid" in (_rec(ctx, base).get("shape") or {}):
        parts.append(F.Sphere(ctx.vec(0.45 * bw, g - 0.6 * bl, -0.8 * bd), _shape(ctx, base, "styloid")))
    parts.append(_profile(base_c, head, bow, [0.8 * bw, 1.15 * sw, sw, sw, 1.05 * sw, 1.2 * sw, 0.75 * rh],
                          [0.8 * bd, 1.1 * sd, sd, sd, sd, 1.1 * sd, 0.75 * rh], ctx.dtype))
    parts.append(F.Sphere(head, rh))  # the articular condyle: its centre is the MCP joint centre
    parts.append(F.Ellipsoid(head + ctx.vec(0.0, 0.2 * rh, 0.25 * rh), torch.stack([0.9 * rh, 0.9 * rh, 1.0 * rh])))
    for sgn in (1.0, -1.0):  # collateral ligament tubercles, dorsolateral on the head
        parts.append(F.Sphere(head + ctx.vec(sgn * 0.75 * rh, 0.5 * rh, -0.35 * rh), 0.3 * rh))
    return F.Union(parts, k=K_METACARPAL)


@generator("metacarpal")
def metacarpal(ctx: GenContext) -> BoneShape:
    n = int(ctx.base[-1])
    g = ctx.get("hand.gap")
    cut = [F.Transform(F.Union([_carpal_raw(ctx, b) for b in PRIORITY]), _frame(ctx, "hand"))]
    if n > 1:
        radial = f"metacarpal{n - 1}"
        cut.append(F.Transform(_metacarpal_raw(ctx, radial), _frame(ctx, radial)))
    node = F.Subtract(_metacarpal_raw(ctx, ctx.base), F.Offset(F.Union(cut), g))
    rh = ctx.dim("head_r")
    head = ctx.anchor("mcp")[:3, 3]
    landmarks = {"cmc": ctx.vec(0.0, 0.0, 0.0), "mcp": head, "knuckle": head + ctx.vec(0.0, 0.0, -rh)}
    if "styloid" in (ctx.record.get("shape") or {}):
        bw, bd, bl = ctx.param("base_w"), ctx.param("base_d"), ctx.param("base_len")
        landmarks["styloid"] = ctx.vec(0.45 * bw, g - 0.6 * bl, -0.8 * bd - ctx.param("styloid"))
    return BoneShape(node, landmarks=landmarks, meta={"gap": g, "head_r": rh})


# ---------------------------------------------------------------------------------------------------------------- phalanges


def _phalanx_raw(ctx: GenContext, base: str) -> F.Node:
    """A phalanx's uncarved shape in its own frame (origin at its proximal joint centre, shaft along −y)."""
    rec = _rec(ctx, base)
    _, parent = _parent(ctx, base)
    g = ctx.get("hand.gap")
    pr = ctx.get(f"{parent}.head_r")
    pc = ctx.get(f"{parent}.head_c") if _rec(ctx, parent).get("generator") == "phalanx" else torch.zeros((), dtype=ctx.dtype)
    s = pr + g  # the base's deepest point: the parent's head pole plus one gap
    L = ctx.get(f"{base}.length")
    bw = 1.05 * (pc + pr)
    bd, bl = 0.85 * bw, 0.5 * bw
    sw, sd, bow = _shape(ctx, base, "shaft_w"), _shape(ctx, base, "shaft_d"), _shape(ctx, base, "bow")
    base_c = ctx.vec(0.0, -s - 0.6 * bl, 0.0)  # its rim rises past the head pole; the carve hollows the cup
    parts = [F.Ellipsoid(base_c, torch.stack([bw, bl, bd]))]
    anchors = rec.get("anchors") or {}
    if anchors:
        head = _anchor(ctx, base, next(iter(anchors)))[:3, 3]
        r, c = ctx.get(f"{base}.head_r"), ctx.get(f"{base}.head_c")
        parts += [F.Sphere(head + ctx.vec(c, 0.0, 0.1 * r), r), F.Sphere(head + ctx.vec(-c, 0.0, 0.1 * r), r),
                  F.Ellipsoid(head + ctx.vec(0.0, 0.3 * r, 0.0), torch.stack([c + 0.6 * r, 0.9 * r, 0.95 * r]))]
        end, rx_end, ry_end = head, 0.8 * (c + r), 0.8 * r
    else:
        tr, tl = _shape(ctx, base, "tuft_r"), _shape(ctx, base, "tuft_len")
        end = ctx.vec(0.0, -s - L + tl, 0.0)
        parts.append(F.Ellipsoid(end, torch.stack([tr, tl, 0.55 * tr])))  # the ungual tuft: broad, flat, its pole the tip
        rx_end, ry_end = 0.7 * tr, 0.45 * tr
    parts.append(_profile(base_c, end, bow, [0.75 * bw, 1.1 * sw, sw, 1.05 * sw, rx_end],
                          [0.75 * bd, 1.1 * sd, sd, 1.05 * sd, ry_end], ctx.dtype))
    return F.Union(parts, k=K_PHALANX)


def _raw(ctx: GenContext, base: str) -> F.Node:
    return _metacarpal_raw(ctx, base) if _rec(ctx, base).get("generator") == "metacarpal" else _phalanx_raw(ctx, base)


def _joint_name(j: str) -> str:
    return j.rstrip("0123456789")


@generator("phalanx")
def phalanx(ctx: GenContext) -> BoneShape:
    j, parent = _parent(ctx, ctx.base)
    g = ctx.get("hand.gap")
    node = F.Subtract(_phalanx_raw(ctx, ctx.base), F.Offset(F.Transform(_raw(ctx, parent), _frame(ctx, parent)), g))
    landmarks = {_joint_name(j): ctx.vec(0.0, 0.0, 0.0)}
    anchors = ctx.record.get("anchors") or {}
    if anchors:
        name = next(iter(anchors))
        head = ctx.anchor(name)[:3, 3]
        r = ctx.dim("head_r")
        landmarks[name] = head
        landmarks["knuckle"] = head + ctx.vec(0.0, 0.3 * r, -0.95 * r)
        meta = {"gap": g, "head_r": r, "head_c": ctx.dim("head_c")}
    else:
        s = ctx.get(f"{parent}.head_r") + g
        tip_y = -s - ctx.dim("length")
        tr, tl = ctx.param("tuft_r"), ctx.param("tuft_len")
        landmarks["tip"] = ctx.vec(0.0, tip_y, 0.0)
        landmarks["nail_bed"] = ctx.vec(0.0, tip_y + tl, -0.55 * tr)
        meta = {"gap": g}
    return BoneShape(node, landmarks=landmarks, meta=meta)
