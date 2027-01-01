"""Species-free bone generators: the grammar classes a second body plan needs (spec/body-plan-schema.md §2, docs/design.md §2
principle 5, §4) where the human generators name human bones or human millimetres. Nothing here knows a species: a plan
lists instances and these grow them from the record alone.

Sizes: every generator except `cluster` reads two resolved values of its record, `<id>.L` (length) and `<id>.D` (shaft
diameter or depth) — a plan folds its allometry into them with `derived` expressions (length ∝ M^a, diameter ∝ M^b) — and
`shape` design values that are RATIOS of L or D, so a bone keeps its form at any size. `cluster` takes millimetres × its
`shape.unit` expression. Direction vectors are in the bone's left-authored local frame (frames.py); the bone's axis runs from
its origin (its frame joint's centre) to the anchor named by `shape.end` (the next joint's centre, or a `tip`).

- `long_bone`: the stylopod, zeugopod and metapodial grammar. A proximal end (`proximal`: ellipsoid radii [across, across ×
  v, along] × D, centred `c` × D along the axis from the origin: c 0 is a ball head on the joint centre), an optional neck
  (`neck` [x, y, z] × D: the shaft starts there, joined to the head by a round cone of `neck_r` × D), a shaft tube (D at mid,
  `flare` at the ends, `aspect` ry/rx, `bow` × L toward `bow_dir`), a distal end (`condyles` {r, w, axis}: two spheres of
  radius r × D, w × D apart along `axis` — a hinge — or `distal` like `proximal` about the end anchor), `crests` (flanges
  [{name, from, to, dir, height, thick}]: a deltopectoral or cnemial crest, a fourth trochanter; the apex is a landmark),
  `wall` (a pneumatic bone: the mid-shaft hollowed to 1 − wall of its radius) and `points` (named landmarks {t, dir, out,
  along}). Landmarks `proximal_joint`, `distal_joint`, `mid_shaft`, the crest names and the point names.
- `membrane_digit`: a long bone that carries a flight membrane on its trailing edge (`trailing` direction): the section is
  flattened in the membrane's plane and a low ridge runs along the trailing side; landmark `membrane_edge` besides the long
  bone's. The wing metacarpal and the wing phalanges of a pterosaur-type wing, the digits of a bat.
- `claw`: an ungual: a laterally compressed cone curving `curve` degrees toward `ventral` over L from an articular cotyle one
  `gap` × D beyond the joint centre, with a flexor tubercle; landmarks `base`, `tip`, `flexor_tubercle`.
- `keel`: a sternal plate (two halves rising `dihedral` degrees from the midline, outline fractions of W and L) with a
  midline carina of depth K, deepest cranially, in a frame with +Y cranial and +Z ventral (the origin is the rostrum).
  Resolved `L`, `W`, `T` (plate thickness), `K`, `dihedral`; landmarks `rostrum`, `keel_apex`, `keel_ventral`, `keel_caudal`,
  `plate_caudal`, `plate_lateral`.
- `serial_vertebra`: one vertebra of a serial region in a frame whose origin is the centre of the endplate facing the
  plan's root, +Y away from the root along the body axis, +Z ventral: a spool centrum (L, W, H; `waist`), the neural arch
  around a canal (`canal` diameter, `wall` × H), neural spines (`spine` {h × H, lean degrees toward +Y, w × W, len × L}),
  transverse processes (`transverse` {span × W from the midline, rise degrees dorsal, r × H}), zygapophyses at both ends
  (`zyg` × H), an optional haemal arch (`chevron` {h × H, lean}), `fuse` n segments in one bone (a sacrum, a synsacrum:
  the fuse operator), and a rib facet carved round a `costal` anchor (`costal_clear` × H). Landmarks `body_center`,
  `body_anterior` (ventral), `spinous_tip`, `transverse_tip`, `facet_superior` (the end away from the root),
  `facet_inferior`, and `chevron_tip` with a chevron.
- `cluster`: an irregular bone as a smooth union of primitives placed on its origin or its anchors (`ellipsoid`, `cone`,
  `box`, `span`, `slab`; `mirror` adds the reflection across the bone's x = 0 plane), minus `cuts`, with named `points`; the
  generic form of the human `tarsal` table (which scales by `foot.scale`).
"""
from __future__ import annotations

import math

import torch

from .. import field as F, frames
from ..schema import PlanError
from . import BoneShape, GenContext, generator

Tensor = torch.Tensor


def _s(ctx: GenContext, x) -> Tensor:
    return x.to(ctx.dtype) if isinstance(x, Tensor) else torch.as_tensor(float(x), dtype=ctx.dtype)


def _v(ctx: GenContext, x, y, z) -> Tensor:
    return torch.stack([_s(ctx, x), _s(ctx, y), _s(ctx, z)])


def _list(ctx: GenContext, xyz) -> Tensor:
    return _v(ctx, *xyz)


def _unit(v: Tensor) -> Tensor:
    return v / torch.sqrt((v * v).sum() + 1e-12)


def _shape(ctx: GenContext) -> dict:
    return ctx.record.get("shape") or {}


def _num(ctx: GenContext, name: str, default: float) -> float:
    """A scalar design ratio of the record's `shape` (a plain number)."""
    return float(_shape(ctx).get(name, default))


def _across(ctx: GenContext, d: Tensor, hint) -> Tensor:
    """A unit vector perpendicular to the unit axis `d`, toward `hint` (then x, then z when the hint is parallel to it)."""
    out = None
    for c in reversed([hint, (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)]):
        h = _list(ctx, c) if not isinstance(c, Tensor) else c.to(ctx.dtype)
        w = h - (h * d).sum() * d
        n = torch.sqrt((w * w).sum() + 1e-12)
        out = w / n if out is None else torch.where(n > 0.1, w / n, out)
    return out


def _end(ctx: GenContext) -> Tensor:
    name = _shape(ctx).get("end")
    if not name:
        raise PlanError(f"Bone {ctx.bone!r}: shape.end names the anchor its axis runs to.")
    return ctx.anchor(name)[:3, 3]


def _end_cap(ctx: GenContext, spec: dict, centre: Tensor, d: Tensor, u: Tensor, v: Tensor, D: Tensor) -> F.Node:
    r = spec.get("r", [0.6, 0.6, 0.6])
    c = centre + d * (float(spec.get("c", 0.0)) * D)
    return F.Ellipsoid(c, torch.stack([float(r[0]) * D, float(r[1]) * D, float(r[2]) * D]), torch.stack([u, v, d], 1))


# ---------------------------------------------------------------------------------------------------------------- long bones


def _long(ctx: GenContext, membrane: bool = False) -> BoneShape:
    sh = _shape(ctx)
    L, D = ctx.dim("L"), ctx.dim("D")
    end = _end(ctx)
    zero = _v(ctx, 0, 0, 0)
    start = _list(ctx, sh["neck"]) * D if "neck" in sh else zero
    axis = end - start
    length = torch.sqrt((axis * axis).sum() + 1e-12)
    d = axis / length
    u = _across(ctx, d, sh.get("up", [0.0, 0.0, 1.0]))
    v = torch.linalg.cross(d, u)
    flare, aspect = _num(ctx, "flare", 1.5), _num(ctx, "aspect", 1.0)
    bow = _num(ctx, "bow", 0.0) * L
    bow_dir = _across(ctx, d, sh.get("bow_dir", [0.0, 0.0, 1.0]))
    blend = _num(ctx, "blend", 0.08) * D

    def line(t: float) -> Tensor:
        return start + axis * t

    def at(t: float) -> Tensor:
        return line(t) + bow_dir * (bow * math.sin(math.pi * t))

    ts = (0.0, 0.25, 0.5, 0.75, 1.0)
    f = [1.0 + (flare - 1.0) * (2.0 * t - 1.0) ** 2 for t in ts]
    P = torch.stack([at(t) for t in ts])
    rx = torch.stack([0.5 * D * k for k in f])
    ry = rx * aspect
    parts: list[F.Node] = [F.Tube(P, rx, ry, up=u)]
    parts.append(_end_cap(ctx, sh.get("proximal", {}), zero, d, u, v, D))
    if "neck" in sh:
        parts.append(F.RoundCone(zero, start, _num(ctx, "neck_r", 0.45) * D, 0.5 * D * f[0]))
    if "condyles" in sh:
        cs = sh["condyles"]
        a = _unit(_list(ctx, cs["axis"])) if "axis" in cs else u
        r, w = float(cs.get("r", 0.4)) * D, float(cs.get("w", 0.8)) * D
        parts += [F.Sphere(end + a * (0.5 * w), r), F.Sphere(end - a * (0.5 * w), r),
                  F.Capsule(end + a * (0.5 * w), end - a * (0.5 * w), 0.85 * r)]
    else:
        parts.append(_end_cap(ctx, sh.get("distal", {"r": [0.6, 0.55, 0.5]}), end, d, u, v, D))

    marks: dict[str, Tensor] = {"proximal_joint": zero, "distal_joint": end, "mid_shaft": at(0.5)}
    for crest in sh.get("crests", []):
        t0, t1 = float(crest["from"]), float(crest["to"])
        e = _across(ctx, d, crest["dir"])
        s1 = (t1 - t0) * length
        H = float(crest["height"]) * D
        half = 0.5 * float(crest.get("thick", 0.25)) * D
        z = 0.0 * s1
        poly = torch.stack([torch.stack([z, z]), torch.stack([s1, z]), torch.stack([0.6 * s1, H]),
                            torch.stack([0.25 * s1, 0.85 * H])])
        parts.append(F.Slab(line(t0), d, e, poly, half, round=0.3 * half))
        marks[crest["name"]] = line(t0) + d * (0.6 * s1) + e * H
    if membrane:
        e = _across(ctx, d, sh.get("trailing", [0.0, 0.0, -1.0]))
        ridge = torch.stack([at(0.08) + e * (0.4 * D * f[1]), at(0.5) + e * (0.45 * D), at(0.92) + e * (0.4 * D * f[3])])
        parts.append(F.Tube(ridge, 0.12 * D, 0.12 * D, up=e))
        marks["membrane_edge"] = at(0.5) + e * (0.57 * D)
    for name, p in (sh.get("points") or {}).items():
        t = float(p.get("t", 0.5))
        e = _across(ctx, d, p.get("dir", [0.0, 0.0, 1.0]))
        marks[name] = start + d * (t * length + float(p.get("along", 0.0)) * D) + e * (float(p.get("out", 0.5)) * D)

    node: F.Node = F.Union(parts, k=blend)
    if "wall" in sh:
        keep = 1.0 - float(sh["wall"])
        inner = F.Tube(torch.stack([at(0.2), at(0.5), at(0.8)]), torch.stack([rx[1], rx[2], rx[3]]) * keep,
                       torch.stack([ry[1], ry[2], ry[3]]) * keep, up=u, cap=0.5)
        node = F.Subtract(node, inner, k=0.5 * blend)
    return BoneShape(node, landmarks=marks, curves={"shaft_axis": P},
                     meta={"length": length, "diameter": D, "hollow": "wall" in sh})


@generator("long_bone")
def long_bone(ctx: GenContext) -> BoneShape:
    """A long bone from its frame joint to `shape.end` (see the module docstring)."""
    return _long(ctx)


@generator("membrane_digit")
def membrane_digit(ctx: GenContext) -> BoneShape:
    """A long bone carrying a membrane along its `trailing` edge."""
    return _long(ctx, membrane=True)


# ---------------------------------------------------------------------------------------------------------------- claw


@generator("claw")
def claw(ctx: GenContext) -> BoneShape:
    """An ungual phalanx: cotyle, curved compressed cone, flexor tubercle."""
    sh = _shape(ctx)
    L, D = ctx.dim("L"), ctx.dim("D")
    d = _unit(_list(ctx, sh.get("dir", [0.0, 0.0, 1.0])))
    w = _across(ctx, d, sh.get("ventral", [0.0, -1.0, 0.0]))
    lat = torch.linalg.cross(d, w)
    curve = _num(ctx, "curve", 60.0)
    width = _num(ctx, "width", 0.6)
    gap = _num(ctx, "gap", 0.15) * D
    n = 7
    p = d * (gap + 0.3 * D)
    base = p
    pts = [p]
    for j in range(n - 1):
        a = math.radians(curve * (j + 0.5) / (n - 1))
        p = p + (d * math.cos(a) + w * math.sin(a)) * (L / (n - 1))
        pts.append(p)
    P = torch.stack(pts)
    rh = torch.stack([0.5 * D * (1.0 - 0.9 * (i / (n - 1))) for i in range(n)])
    R = torch.stack([lat, w, d], 1)
    cotyle = F.Ellipsoid(d * (gap + 0.35 * D), torch.stack([0.45 * D, 0.5 * D, 0.35 * D]), R)
    tub_c = base + w * (0.45 * D) + d * (0.1 * D)
    tubercle = F.Ellipsoid(tub_c, torch.stack([0.25 * D, 0.25 * D, 0.3 * D]), R)
    sheath = F.Tube(P, rh * width, rh, up=lat, cap=0.6)
    node = F.Union([cotyle, sheath, tubercle], k=0.08 * D)
    marks = {"base": _v(ctx, 0, 0, 0), "tip": P[-1], "flexor_tubercle": tub_c + w * (0.25 * D)}
    return BoneShape(node, landmarks=marks, curves={"axis": P}, meta={"length": L, "curve_deg": curve})


# ---------------------------------------------------------------------------------------------------------------- keel


@generator("keel")
def keel(ctx: GenContext) -> BoneShape:
    """A sternal plate with a ventral midline carina (frame: +Y cranial, +Z ventral, origin at the rostrum)."""
    L, W, T, K = ctx.dim("L"), ctx.dim("W"), ctx.dim("T"), ctx.dim("K")
    a = ctx.dim("dihedral") * (math.pi / 180.0)
    ca, sa = torch.cos(a), torch.sin(a)
    zero = 0.0 * L
    xp = torch.stack([ca, zero, -sa])  # the left half's lateral axis, rising dorsally
    ey, ez = _v(ctx, 0, 1, 0), _v(ctx, 0, 0, 1)

    def uv(x, y):
        return torch.stack([_s(ctx, x), _s(ctx, y)])

    half_poly = torch.stack([uv(zero, zero), uv(0.32 * W, -0.03 * L), uv(0.5 * W, -0.25 * L), uv(0.47 * W, -0.8 * L),
                             uv(0.25 * W, -L), uv(zero, -L)])
    half = 0.5 * T
    plate = F.Slab(_v(ctx, 0, 0, 0), xp, ey, half_poly, half, round=0.3 * half)
    kh = _num(ctx, "keel_half", 0.6) * T
    keel_poly = torch.stack([uv(zero, zero), uv(-0.92 * L, zero), uv(-0.7 * L, 0.45 * K), uv(-0.2 * L, K), uv(0.02 * L, 0.85 * K)])
    carina = F.Slab(_v(ctx, 0, 0, 0), ey, ez, keel_poly, kh, round=0.3 * kh)
    node = F.Union([plate, F.Mirror(plate), carina], k=0.3 * T)
    marks = {
        "rostrum": _v(ctx, 0, 0, 0),
        "keel_apex": torch.stack([zero, 0.02 * L, 0.85 * K]),
        "keel_ventral": torch.stack([zero, -0.2 * L, K]),
        "keel_caudal": torch.stack([zero, -0.7 * L, 0.45 * K]),
        "plate_caudal": torch.stack([zero, -L, zero]),
        "plate_lateral": xp * (0.5 * W) + ey * (-0.25 * L),
    }
    return BoneShape(node, landmarks=marks, meta={"body_half": half, "keel_depth": K})


# ---------------------------------------------------------------------------------------------------------------- vertebra


@generator("serial_vertebra")
def serial_vertebra(ctx: GenContext) -> BoneShape:
    """One vertebra (or a fused block) of a serial region (see the module docstring)."""
    sh = _shape(ctx)
    L, W, H, canal = ctx.dim("L"), ctx.dim("W"), ctx.dim("H"), ctx.dim("canal")
    zero = 0.0 * L
    ex = _v(ctx, 1, 0, 0)
    waist = _num(ctx, "waist", 0.85)
    wall = _num(ctx, "wall", 0.14) * H
    n = int(sh.get("fuse", 1))
    zc = -(0.45 * H + 0.5 * canal)  # canal centre: the canal bites into the top of the centrum
    ra = 0.5 * canal + wall

    pts = torch.stack([_v(ctx, 0, 0, 0), torch.stack([zero, 0.5 * L, zero]), torch.stack([zero, L, zero])])
    spool = F.Tube(pts, torch.stack([0.5 * W, 0.5 * W * waist, 0.5 * W]), torch.stack([0.5 * H, 0.5 * H * waist, 0.5 * H]),
                   up=ex, cap=0.4)
    centrum = F.Intersect([spool, F.HalfSpace(_v(ctx, 0, -1, 0), zero), F.HalfSpace(_v(ctx, 0, 1, 0), L)], k=0.02 * H)
    arch = F.Tube(torch.stack([torch.stack([zero, 0.08 * L, zc]), torch.stack([zero, 0.92 * L, zc])]), ra, ra, up=ex, cap=0.4)
    mid: list[F.Node] = [centrum, arch]
    left: list[F.Node] = []
    marks: dict[str, Tensor] = {}

    sp = sh.get("spine") or {}
    h = float(sp.get("h", 0.0))
    top = torch.stack([zero, 0.5 * L, zc - ra])
    marks["spinous_tip"] = top
    if h > 0:
        lean = math.radians(float(sp.get("lean", 0.0)))
        sw, sl = float(sp.get("w", 0.15)) * W, float(sp.get("len", 0.7)) * L / n
        for i in range(n):
            root = torch.stack([zero, (i + 0.5) * L / n, zc - 0.5 * canal - 0.5 * wall])
            tip = root + (h * H) * _v(ctx, 0, math.sin(lean), -math.cos(lean))
            mid.append(F.Tube(torch.stack([root, tip]), torch.stack([0.5 * sw, 0.35 * sw]), torch.stack([0.5 * sl, 0.35 * sl]),
                              up=ex, cap=0.5))
            if i == 0:
                marks["spinous_tip"] = tip + (0.35 * sw) * _v(ctx, 0, math.sin(lean), -math.cos(lean))

    tr = sh.get("transverse") or {}
    span = float(tr.get("span", 0.0)) * W
    marks["transverse_tip"] = torch.stack([0.5 * W, 0.5 * L, zero])
    if float(tr.get("span", 0.0)) > 0:
        rise = math.radians(float(tr.get("rise", 0.0)))
        r = float(tr.get("r", 0.12)) * H
        root = torch.stack([ra, 0.5 * L, zc + 0.3 * canal])
        tip = torch.stack([span, 0.5 * L, root[2] - (span - ra) * math.tan(rise)])
        left.append(F.RoundCone(root, tip, r, 0.6 * r))
        marks["transverse_tip"] = tip + (0.6 * r) * _unit(tip - root)

    zr = _num(ctx, "zyg", 0.18) * H
    zx, zz = 0.5 * canal + 0.6 * wall, zc - 0.2 * canal
    pre = torch.stack([zx, L - zr, zz])
    post = torch.stack([zx, zr, zz])
    left += [F.Ellipsoid(pre, torch.stack([zr, zr, 0.6 * zr])), F.Ellipsoid(post, torch.stack([zr, zr, 0.6 * zr]))]
    marks["facet_superior"] = pre + torch.stack([zero, zr, zero])
    marks["facet_inferior"] = post - torch.stack([zero, zr, zero])

    if "chevron" in sh:
        ch = sh["chevron"]
        lean = math.radians(float(ch.get("lean", 30.0)))
        root = torch.stack([zero, 0.12 * L, 0.4 * H])
        tip = root + (float(ch["h"]) * H) * _v(ctx, 0, math.sin(lean), math.cos(lean))
        mid.append(F.Tube(torch.stack([root, tip]), torch.stack([0.12 * W, 0.06 * W]), torch.stack([0.15 * L, 0.08 * L]),
                          up=ex, cap=0.5))
        marks["chevron_tip"] = tip

    k = _num(ctx, "blend", 0.05) * H
    lu = F.Union(left, k=k)
    node: F.Node = F.Union(mid + [lu, F.Mirror(lu)], k=k)
    carves: list[F.Node] = [F.Tube(torch.stack([torch.stack([zero, -0.5 * L, zc]), torch.stack([zero, 1.5 * L, zc])]),
                                   0.5 * canal, 0.5 * canal, up=ex, cap=0.2)]
    if "costal" in (ctx.record.get("anchors") or {}):
        cc = F.Sphere(ctx.anchor("costal")[:3, 3], _num(ctx, "costal_clear", 0.12) * H)
        carves += [cc, F.Mirror(cc)]
    node = F.Subtract(node, F.Union(carves), k=0.3 * k)
    marks["body_center"] = torch.stack([zero, 0.5 * L, zero])
    marks["body_anterior"] = torch.stack([zero, 0.5 * L, 0.5 * H * waist])
    return BoneShape(node, landmarks=marks, meta={"fused": n, "canal_centre": zc})


# ---------------------------------------------------------------------------------------------------------------- cluster


def _mm(ctx: GenContext, v, unit: Tensor) -> Tensor:
    """A cluster value: numbers are millimetres × the record's unit, strings absolute expressions, lists stacked."""
    if isinstance(v, (list, tuple)):
        return torch.stack([_mm(ctx, x, unit) for x in v])
    if isinstance(v, str):
        return ctx.value(v)
    return ctx.value(v) * unit


def _at(ctx: GenContext, spec: dict, unit: Tensor, at_key: str = "at", c_key: str = "c") -> Tensor:
    name = spec.get(at_key)
    base = torch.zeros(3, dtype=ctx.dtype) if name in (None, "origin") else ctx.anchor(name)[:3, 3]
    return base + _mm(ctx, spec.get(c_key, [0, 0, 0]), unit)


def _rot(ctx: GenContext, spec: dict):
    return frames.euler(spec["rot"]).to(ctx.dtype) if "rot" in spec else None


def _cluster_part(ctx: GenContext, spec: dict, unit: Tensor) -> F.Node:
    kind = spec.get("type")
    if kind == "ellipsoid":
        node = F.Ellipsoid(_at(ctx, spec, unit), _mm(ctx, spec["r"], unit), _rot(ctx, spec))
    elif kind == "cone":
        node = F.RoundCone(_at(ctx, spec, unit), _at(ctx, spec, unit, "to", "c2"), _mm(ctx, spec["r"], unit),
                           _mm(ctx, spec["r2"], unit))
    elif kind == "box":
        node = F.Box(_at(ctx, spec, unit), _mm(ctx, spec["half"], unit), _rot(ctx, spec), round=_mm(ctx, spec.get("round", 0), unit))
    elif kind == "span":
        a, b = _at(ctx, spec, unit), _at(ctx, spec, unit, "to", "c2")
        rx, ry = _mm(ctx, spec["rx"], unit), _mm(ctx, spec["ry"], unit)
        rb = float(spec.get("taper", 1.0))
        node = F.Tube(torch.stack([a, 0.5 * (a + b), b]), torch.stack([rx, rx * (0.5 + 0.5 * rb), rx * rb]),
                      torch.stack([ry, ry * (0.5 + 0.5 * rb), ry * rb]), up=_list(ctx, spec.get("up", [0.0, 1.0, 0.0])),
                      power=float(spec.get("power", 2.0)), cap=float(spec.get("cap", 0.6)))
    elif kind == "slab":
        poly = _mm(ctx, spec["poly"], unit)
        half = _mm(ctx, spec["half"], unit)
        node = F.Slab(_at(ctx, spec, unit), _list(ctx, spec["x"]), _list(ctx, spec["y"]), poly, half, round=0.4 * half)
    else:
        raise PlanError(f"Bone {ctx.bone!r}: unknown cluster part type {kind!r}.")
    return F.Union([node, F.Mirror(node)]) if spec.get("mirror") else node


@generator("cluster")
def cluster(ctx: GenContext) -> BoneShape:
    """An irregular bone: a smooth union of placed primitives minus cuts (see the module docstring)."""
    sh = _shape(ctx)
    unit = ctx.value(sh.get("unit", 1.0))
    parts = [_cluster_part(ctx, p, unit) for p in sh.get("parts", [])]
    if not parts:
        raise PlanError(f"Bone {ctx.bone!r}: a cluster needs shape.parts.")
    node: F.Node = F.Union(parts, k=float(sh.get("blend", 3.0)) * unit)
    cuts = [_cluster_part(ctx, p, unit) for p in sh.get("cuts", [])]
    if cuts:
        node = F.Subtract(node, F.Union(cuts), k=float(sh.get("cut_blend", 1.0)) * unit)
    marks = {name: _at(ctx, spec, unit) for name, spec in (sh.get("points") or {}).items()}
    return BoneShape(node, landmarks=marks, meta={"parts": len(parts)})
