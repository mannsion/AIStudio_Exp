"""The organs that fill the body cavities (plans/human/volumes/organs.json): the lungs, heart, liver, spleen, stomach, pancreas,
kidneys (inside their perirenal fat), the bowel mass and the bladder, each an inner volume (no `carve`/`surface` tag) with
`meta.organ` and its `meta.density` (g/cm³) so the packing leaves them alone and the tissue masses can sum them.

Placement is by skeleton landmarks: the record's `at` is a segment of spine joints (its frame: axis up the spine, anterior,
lateral; on a sided record lateral points outward) or a bone landmark, `shift` moves the organ's centre in that frame
(lateral, axis, anterior; design mm at the reference stature, scaled by `stature_ratio`), `roll_deg` tips its long axis toward
the lateral side and `pitch_deg` toward the front. Size is by volume: `dims.scaled_ml` (the measured mL times
`stature_ratio`³) fixes an ellipsoid of the record's `aspect` proportions, and each organ is then clipped by the bones
(`clearance` mm off every bone of `ctx.inner`; the muscles are repacked around the organs later), by the neighbours it
shares a cavity with (`exclude`: [{base, gap}], built before it) and, for a thoracic organ, by the ribcage (`ribcage_inset_mm`:
the convex hull of the ribs and the sternum moved in by that much, the chest wall's depth, so a lung or the heart never bulges
out between the ribs), and its scale is fitted by grid counting until what is left holds the target volume within `TOLERANCE`.

Generators: `organ` (an ellipsoid organ by the above), `kidney` (the same, plus the perirenal fat that surrounds it),
`lung` (placed from the dome of the diaphragm at a vertebral level to the clavicle's apex, filling the ribcage lateral to the
mediastinum; sized by its share of the lungs' volume), `bowel` (the small and large intestine with contents and the visceral
fat among the loops, from the pelvic brim to the stomach, in front of the spine and behind the abdominal wall; the visceral
fat dial deepens it forward).
"""
from __future__ import annotations

import math

import torch

from .. import field as F
from ..schema import PlanError
from . import Volume, VolumeContext, discover, generator

Tensor = torch.Tensor
DT = torch.float64
TOLERANCE = 0.01  # the fit stops within 1 % of the target volume
ROUNDS = 6  # fitting iterations
MAX_VOXEL = 4.0  # mm; small organs count on a finer grid
BAKE_MM = 2.0  # mm: the grid an organ's final field is sampled on
VOXEL_DIVISIONS = 12  # grid nodes across a sphere of the target volume at least
RIBCAGE = ("sternum",) + tuple(f"rib{i}" for i in range(1, 13))  # the bone bases whose hull is the thoracic cavity
HULL_VOXEL = 4.0  # mm: the grid the ribcage's bones are sampled on for their hull
HULL_OPEN_UP = 0.95  # a hull face whose outward normal rises more than this is left out: the lungs' apices rise above the
# first ribs into the root of the neck


def _unit(v: Tensor) -> Tensor:
    return v / torch.sqrt(torch.clamp((v * v).sum(), min=1e-18))


def bone_layer(inner: F.Node | None) -> F.Node | None:
    """The bones of the inner tissue (bone ∪ muscle), or None when there are none."""
    if inner is None:
        return None
    kids = getattr(inner, "children", None) or [inner]
    bones = [c for c in kids if (getattr(c, "tags", None) or {}).get("layer") == "bone"]
    return F.Union(bones) if bones else None


def counted_ml(node: F.Node, voxel: float) -> float:
    """Volume (mL) inside a field by counting grid nodes at `voxel` mm."""
    lo, hi = node.bounds()
    pts, _ = F.grid_points(lo, hi, voxel, dtype=DT)
    n = 0
    with torch.no_grad():
        for i in range(0, pts.shape[0], F.CHUNK):
            n += int((F.evaluate(node, pts[i:i + F.CHUNK], voxel) < 0).sum())
    return n * voxel ** 3 / 1000.0


def _group(ctx: VolumeContext, base: str) -> list[Volume]:
    """Every volume of a record base (all its sides), built once per body."""
    cache = ctx.skel.__dict__.setdefault("_organ_groups", {})
    key = (base, id(ctx.inner), id(ctx.res))
    if key not in cache:
        gens = discover()
        made: list[Volume] = []
        for rec in ctx.plan.kind("volumes").values():
            if rec.get("base") == base:
                made += gens[rec["generator"]](VolumeContext(ctx.plan, ctx.res, ctx.skel, ctx.inner, rec, ctx.dtype)) or []
        cache[key] = (ctx.inner, ctx.res, made)  # holds inner and res so their ids stay unique
    return cache[key][2]


def ribcage(ctx: VolumeContext) -> F.Hull | None:
    """The convex hull of the ribcage (the ribs and the sternum of `ctx.inner`, sampled on a HULL_VOXEL grid) without its upward
    faces (HULL_OPEN_UP: open above, so a lung's apex is not cut at the first ribs), once per body; None when the inner tissue
    has no ribs."""
    cache = ctx.skel.__dict__.setdefault("_organ_groups", {})
    key = ("ribcage", id(ctx.inner))
    if key not in cache:
        from scipy.spatial import ConvexHull

        bones = ctx.plan.kind("bones")
        kids = [c for c in getattr(ctx.inner, "children", None) or [] if bones.get(c.name or "", {}).get("base") in RIBCAGE]
        hull = None
        if kids:
            node = F.Union(kids)
            lo, hi = node.bounds()
            pts, _ = F.grid_points(lo, hi, HULL_VOXEL, dtype=DT)
            inside = []
            with torch.no_grad():
                for i in range(0, pts.shape[0], F.CHUNK):
                    q = pts[i:i + F.CHUNK]
                    inside.append(q[F.evaluate(node, q, HULL_VOXEL) < 0])
            P = torch.cat(inside).numpy()
            if len(P) >= 4:
                eq = ConvexHull(P).equations  # n·p + c ≤ 0 inside, n unit and outward
                eq = eq[eq[:, 1] <= HULL_OPEN_UP]
                hi = P.max(0)
                hi[1] += F.FAR / 10.0
                hull = F.Hull(torch.from_numpy(eq[:, :3]).to(DT), torch.from_numpy(-eq[:, 3]).to(DT),
                              torch.from_numpy(P.min(0)).to(DT), torch.from_numpy(hi).to(DT))
        cache[key] = (ctx.inner, hull)  # holds inner so its id stays unique
    return cache[key][1]


def _clip(ctx: VolumeContext, node: F.Node) -> F.Node:
    """The node inside the ribcage (`ribcage_inset_mm`, when given) minus the bones (with `clearance` mm) and the neighbours of
    the record's `exclude` (each with its `gap`)."""
    shape = ctx.record.get("shape") or {}
    inset = ctx.option("ribcage_inset_mm")
    hull = ribcage(ctx) if inset is not None else None
    if hull is not None:
        node = F.Intersect([node, F.Offset(hull, -float(inset))])
    bones = bone_layer(ctx.inner)
    if bones is not None:
        node = F.Subtract(node, F.Offset(bones, float(ctx.param("clearance", 3.0))))
    for ex in shape.get("exclude") or []:
        parts = [v.node for v in _group(ctx, ex["base"])]
        if parts:
            node = F.Subtract(node, F.Offset(F.Union(parts), float(ex.get("gap", 2.0))))
    return node


def _fit(target: float, build, power: float) -> tuple[F.Node, float, float]:
    """(node, scale, counted mL): `build(s)` scaled until its counted volume hits `target` (volume ∝ scale^(1/power))."""
    voxel = min(MAX_VOXEL, (target * 1000.0) ** (1.0 / 3.0) / VOXEL_DIVISIONS)
    s = 1.0
    node = build(s)
    ml = counted_ml(node, voxel)
    for _ in range(ROUNDS):
        if ml > 0 and abs(target / ml - 1.0) < TOLERANCE:
            break
        s *= (target / ml) ** power if ml > 0 else 1.5
        node = build(s)
        ml = counted_ml(node, voxel)
    return bake(node), s, ml


def bake(node: F.Node, h: float = BAKE_MM) -> F.Node:
    """The node sampled once on a grid of `h` mm (signed distance, trilinear between nodes): an organ is clipped by every
    bone and by its neighbours, so evaluating it live would evaluate all of those again at every point of every later step."""
    lo, hi = (F._vec(x) for x in node.bounds())
    lo, hi = lo - 3.0 * h, hi + 3.0 * h
    n = torch.ceil((hi - lo) / h).long() + 1
    axes = [lo[i] + torch.arange(int(n[i]), dtype=torch.float64) * h for i in range(3)]
    X, Y, Z = torch.meshgrid(*axes, indexing="ij")
    pts = torch.stack([X, Y, Z], -1).reshape(-1, 3).to(DT)
    vals = torch.empty(pts.shape[0], dtype=DT)
    with torch.no_grad():
        for i in range(0, pts.shape[0], F.CHUNK):
            vals[i:i + F.CHUNK] = F.evaluate(node, pts[i:i + F.CHUNK], 4.0 * h)
    grid = F.Grid(vals.reshape(int(n[0]), int(n[1]), int(n[2])), lo, h, name=getattr(node, "name", None))
    grid.tags = getattr(node, "tags", None)
    return grid


def _deg(ctx: VolumeContext, name: str) -> float:
    v = ctx.option(name)
    return 0.0 if v is None else float(v)


def _axes(ctx: VolumeContext, p: Tensor, axis: Tensor, ant: Tensor, lat: Tensor) -> tuple[Tensor, Tensor]:
    """(centre, R): the record's shift applied in its frame and the roll and pitch turned into the axes [lat, axis, ant]."""
    sr = ctx.get("stature_ratio").to(DT)
    shift = ctx.param("shift", [0, 0, 0]).to(DT) * sr
    c = p + lat * shift[0] + axis * shift[1] + ant * shift[2]
    roll, pitch = math.radians(_deg(ctx, "roll_deg")), math.radians(_deg(ctx, "pitch_deg"))
    ax = math.cos(roll) * axis + math.sin(roll) * lat
    la = math.cos(roll) * lat - math.sin(roll) * axis
    an = ant
    ax2 = math.cos(pitch) * ax + math.sin(pitch) * an
    an2 = math.cos(pitch) * an - math.sin(pitch) * ax
    return c, torch.stack([_unit(la), _unit(ax2), _unit(an2)], 1)


def _radii(ctx: VolumeContext, target: float) -> Tensor:
    """The ellipsoid of `aspect` proportions (lateral, axis, anterior) and `target` mL."""
    a = ctx.param("aspect").to(DT)
    r0 = (3.0 * target * 1000.0 / (4.0 * math.pi)) ** (1.0 / 3.0)
    return a / torch.exp(torch.log(a).mean()) * r0


def _meta(ctx: VolumeContext, target: float, ml: float, s: float, **extra) -> dict:
    return {"organ": True, "density": float(ctx.param("density")), "volume_ml": target, "measured_ml": ml, "scale": s, **extra}


def _build_organ(ctx: VolumeContext, target: float):
    p, axis, ant, lat = ctx.frame()
    c, R = _axes(ctx, p, axis, ant, lat)
    base = _radii(ctx, target)
    node, s, ml = _fit(target, lambda k: _clip(ctx, F.Ellipsoid(c, base * k, R=R)), 1.0 / 3.0)
    return node, s, ml, F.Ellipsoid(c, base * s, R=R)


@generator("organ")
def organ(ctx: VolumeContext) -> list[Volume]:
    """An ellipsoid organ of `dims.scaled_ml` mL (liver, spleen, stomach, pancreas, heart, bladder); shape: `aspect`, `shift`,
    `roll_deg`, `pitch_deg`, `clearance`, `exclude`, `density`."""
    target = float(ctx.dim("scaled_ml"))
    node, s, ml, _ = _build_organ(ctx, target)
    return [ctx.make(node, **_meta(ctx, target, ml, s))]


@generator("kidney")
def kidney(ctx: VolumeContext) -> list[Volume]:
    """A kidney and its perirenal fat (`perirenal_mm` thick around it, clipped by the bones and the neighbours; fat density
    `fat_density`)."""
    target = float(ctx.dim("scaled_ml"))
    node, s, ml, core = _build_organ(ctx, target)
    fat = _clip(ctx, F.Subtract(F.Offset(core, float(ctx.param("perirenal_mm"))), node))
    fat_ml = counted_ml(fat, 3.0)
    return [ctx.make(node, **_meta(ctx, target, ml, s)),
            ctx.make(fat, "perirenal", organ=True, fat=True, density=float(ctx.param("fat_density")), measured_ml=fat_ml,
                     volume_ml=fat_ml)]


@generator("lung")
def lung(ctx: VolumeContext) -> list[Volume]:
    """A lung: from the diaphragm's dome at `base_joint` to `apex_above_mm` above the sternoclavicular joint; its lateral and
    anterior radii are set by the lung's volume (`dims.scaled_ml` × `share`) in the proportions of `aspect`; its centre sits
    `lateral_frac` × the chest breadth off the midline and `ant_mm` in front of the spine axis, with the heart's pericardium,
    the liver, stomach and spleen cut away (`exclude`)."""
    target = float(ctx.dim("scaled_ml") * ctx.param("share"))
    p, axis, ant, lat = ctx.frame()
    sr = ctx.get("stature_ratio").to(DT)
    base = ctx.point({"joint": ctx.raw("base_joint")}).to(DT)
    top = ctx.point({"joint": "sternoclavicular"}).to(DT) + axis * (ctx.param("apex_above_mm").to(DT) * sr)
    ry = 0.5 * ((top - base) @ axis)
    c = base + axis * ry + lat * (ctx.param("lateral_frac") * ctx.get("thorax.chest_breadth")).to(DT) \
        + ant * (ctx.param("ant_mm").to(DT) * sr)
    R = torch.stack([lat, axis, ant], 1)
    a = ctx.param("aspect").to(DT)
    q = 3.0 * target * 1000.0 / (4.0 * math.pi * ry)  # rx·rz at scale 1
    ratio = a[0] / a[2]
    r0 = torch.stack([torch.sqrt(q * ratio), ry, torch.sqrt(q / ratio)])

    def build(k: float) -> F.Node:
        return _clip(ctx, F.Ellipsoid(c, torch.stack([r0[0] * k, r0[1], r0[2] * k]), R=R))

    node, s, ml = _fit(target, build, 0.5)
    return [ctx.make(node, **_meta(ctx, target, ml, s, apex=top, base=base))]


@generator("bowel")
def bowel(ctx: VolumeContext) -> list[Volume]:
    """The bowel mass: the intestines with contents (`dims.bowel_ml` × stature³) and the visceral fat among the loops
    (`dims.visceral_ml`, which the visceral dial multiplies), one ellipsoid from `drop_mm` below the lumbosacral joint to the
    top joint of the record's segment, `dims.width_mm` across, its back `back_mm` in front of the spine axis; the fat deepens
    it forward. Clipped by the bones and the neighbours it shares the abdomen with."""
    bowel_ml = float(ctx.dim("scaled_bowel"))
    fat_ml = max(float(ctx.dim("visceral_ml")), 0.0)
    target = bowel_ml + fat_ml
    p, axis, ant, lat = ctx.frame()
    sr = ctx.get("stature_ratio").to(DT)
    seg = ctx.record["at"]["segment"]
    low = ctx.point({"joint": seg[0]}).to(DT) - axis * (ctx.param("drop_mm").to(DT) * sr)
    high = ctx.point({"joint": seg[1]}).to(DT) + axis * (35.0 * sr)
    ry0 = 0.5 * ((high - low) @ axis)
    rx0 = 0.5 * ctx.dim("width_mm").to(DT)
    back = ctx.param("back_mm").to(DT) * sr
    R = torch.stack([lat, axis, ant], 1)
    rz0 = 3.0 * target * 1000.0 / (4.0 * math.pi * rx0 * ry0)

    def build(k: float) -> F.Node:
        rx = rx0 * (k ** 0.15)
        ry = ry0 * (k ** 0.35)
        rz = rz0 * (k ** 0.5)
        return _clip(ctx, F.Ellipsoid(low + axis * ry0 + ant * (back + rz), torch.stack([rx, ry, rz]), R=R))

    node, s, ml = _fit(target, build, 1.0)
    return [ctx.make(node, **_meta(ctx, target, ml, s, bowel_ml=bowel_ml, visceral_ml=fat_ml))]
