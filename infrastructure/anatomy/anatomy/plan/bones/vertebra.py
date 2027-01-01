"""Vertebrae C1–L5: the per-level parametric `vertebra` (C3–L5), the `atlas` (C1) and the `axis` (C2), grown from the spine
records (plans/human/bones/spine.json).

Frame of every vertebra: origin at the centre of the inferior endplate, +Y the body axis (superior), +Z anterior, +X left (the
atlas: the midpoint of its inferior facets on the dens axis). Sizes: per-level anterior and posterior body heights (Busscher
2010, the pooled lumbar table, the L5 sex difference), endplate widths and depths, canal width and depth, pedicle width and
height (spec/skeleton.md §6) as resolved measures; the heights already carry `closure.stature` and the torso or neck dial
(the records' `derived`). Process lengths and angles, lamina sizes and facet orientation are the records' `shape` design
values, lengths scaled by `spine.size` (stature against the mean man).

Parts: the body (an elliptic cylinder with a concave waist cut by the inferior endplate plane and the superior one, tilted by
the level's wedge), uncinate processes C3–C7, pedicles, laminae and the vertebral foramen (subtracted, so no bone lies inside
the canal), the spinous process (bifid C2–C6, the long C7 prominens, steep thoracic, square horizontal lumbar), transverse
processes (cervical with anterior and posterior tubercles and the foramen transversarium C1–C6, thoracic with the
costotransverse facet T1–T10, flat lumbar), the superior and inferior articular processes (C3–C7 joined in an articular
pillar), costal facets T1–T12 carved around the `costal` anchors (and the matching inferior demifacet on the vertebra above),
the atlas ring (anterior and posterior arches, lateral masses with dished superior facets, no body) and the axis' dens with
its superior atlantoaxial facets.

Facet joints are shared: the joint between a vertebra and the one above it is computed once from both levels' values
(`_facet_joint`, in the lower vertebra's frame, oriented by the upper's `facet_incline`/`facet_turn`), centred between the
lower's lamina top and the upper's pedicle floor, and each vertebra builds its articular surface `GAP`/2 from that point. So
neighbours meet through a 4 mm facet gap whatever the curvature, and their processes stay clear of each other's arch.
"""
from __future__ import annotations

import math

import torch

from .. import field as F, frames
from . import BoneShape, GenContext, generator

Tensor = torch.Tensor
LEVELS = ("c1", "c2", "c3", "c4", "c5", "c6", "c7", "t1", "t2", "t3", "t4", "t5", "t6", "t7", "t8", "t9", "t10", "t11", "t12",
          "l1", "l2", "l3", "l4", "l5")
GAP = 4.0  # mm between facing articular surfaces (cartilage and joint space)
HALF = 1.5  # mm: half thickness of an articular disc
COSTAL_CLEAR = 6.5  # mm (× spine.size) of bone cleared around a rib-head centre
SACRAL_LAMINA = -8.0  # mm: the S1 lamina top below the S1 endplate, the floor of the L5–S1 facet joint
BLEND = {"cervical": 1.0, "thoracic": 1.5, "lumbar": 2.0}  # smooth-union radius between parts of one vertebra


def _s(x, dt) -> Tensor:
    return x.to(dt) if isinstance(x, Tensor) else torch.tensor(float(x), dtype=dt)


def _v(dt, *xs) -> Tensor:
    return torch.stack([_s(x, dt) for x in xs])


def _rad(deg):
    return deg * (math.pi / 180.0)


def _unit(v: Tensor) -> Tensor:
    return v / torch.sqrt((v * v).sum())


def _neighbours(bid: str) -> tuple[str | None, str]:
    """The vertebra above and the bone below (the sacrum under L5)."""
    i = LEVELS.index(bid)
    return (LEVELS[i - 1] if i > 0 else None), (LEVELS[i + 1] if i + 1 < len(LEVELS) else "sacrum")


def _lamina(L: dict, phi: float):
    """A point of the left lamina's centreline at `phi` degrees round the canal (0 at the pedicle, -90 at the midline) and
    the lamina's half height there."""
    f = -phi / 90.0
    c, s = math.cos(math.radians(phi)), math.sin(math.radians(phi))
    x = (0.5 * L["cw"] + 0.5 * L["t"]) * c
    z = L["zc"] + (0.5 * L["cd"] + 0.5 * L["t"]) * s
    y = L["yp"] - L["drop"] * f
    r = 0.5 * L["ph"] + (0.5 * L["lam_h"] - 0.5 * L["ph"]) * f
    return x, y, z, r


def _level(ctx: GenContext, bid: str) -> dict:
    """A level's resolved sizes and design values (any vertebra C2–L5, not only the one being built), in its own frame."""
    rec = ctx.plan.get("bones", bid)
    sh = rec.get("shape") or {}
    size = ctx.get("spine.size")

    def g(name):
        return ctx.get(f"{bid}.{name}")

    def p(name):
        return ctx.value(sh[name])

    L = {"id": bid, "region": sh.get("region", "thoracic"), "shape": sh, "size": size}
    L["ha"], L["hp"], L["hc"], L["wedge"] = g("ha"), g("hp"), g("hc"), g("wedge")
    L["vs"] = L["hp"] / g("height_posterior") * size  # vertical design scale: size × closure × torso/neck dial
    L["Ws"], L["Wi"], L["Ds"], L["Di"] = g("width_superior"), g("width_inferior"), g("depth_superior"), g("depth_inferior")
    L["Dm"] = 0.5 * (L["Ds"] + L["Di"])
    L["cw"], L["cd"], L["pw"], L["ph"] = g("canal_width"), g("canal_depth"), g("pedicle_width"), g("pedicle_height")
    L["disc"] = g("disc_above")
    L["zc"] = -0.5 * L["Dm"] - 0.5 * L["cd"] + 1.5  # canal centre: the canal bites 1.5 mm into the posterior body wall
    L["xp"] = 0.5 * L["cw"] + 0.5 * L["pw"]
    L["yp"] = p("pedicle_y") * L["hp"]
    L["t"] = p("lamina_thickness") * size
    L["lam_h"] = p("lamina_height") * L["vs"]
    L["drop"] = p("lamina_drop") * L["vs"]
    L["waist"] = p("waist")
    L["sp_len"], L["sp_ang"] = p("spinous_length") * size, p("spinous_angle")
    L["sp_h"], L["sp_w"], L["sp_tip"] = p("spinous_height") * L["vs"], p("spinous_width") * size, p("spinous_tip") * size
    L["tp_span"], L["tp_back"], L["tp_up"] = p("transverse_span") * size, p("transverse_back"), p("transverse_up")
    L["tp_r"], L["foramen"] = p("transverse_radius") * size, p("foramen_transversarium") * size
    L["incline"], L["turn"] = p("facet_incline"), p("facet_turn")
    L["fsize"], L["fx"], L["fz"] = p("facet_size") * size, p("facet_x") * size, p("facet_z")
    _, y, _, r = _lamina(L, -40.0)
    L["lam_top"] = torch.maximum(L["yp"] + 0.5 * L["ph"], y + r)
    if "aa_x" in sh:
        L["aa_x"], L["aa_incline"], L["aa_size"] = p("aa_x"), p("aa_incline"), p("aa_size") * size
        L["dens_z"], L["dens_r"], L["dh"] = g("dens_z"), 0.5 * g("dens_diameter"), g("dh")
    return L


def _facet_joint(lo: dict, up: dict, M: Tensor):
    """The left facet joint between `lo` and the vertebra above it, in lo's frame: its centre J, the unit normal n pointing
    from lo's articular surface to up's, and the articular radius s. `M` is up's frame in lo's frame. J sits midway between
    lo's lamina top and up's pedicle floor, and s keeps both processes 3 mm clear of them."""
    i, t = _rad(up["incline"]), _rad(up["turn"])
    n = torch.stack([-torch.sin(i) * torch.sin(t), torch.cos(i), -torch.sin(i) * torch.cos(t)])
    floor = frames.apply(M, torch.stack([up["xp"], up["yp"] - 0.5 * up["ph"], up["zc"]]))[1]
    room = floor - lo["lam_top"]
    ve = torch.sqrt(torch.clamp(1.0 - n[1] * n[1], min=1e-6))
    s = torch.clamp(torch.minimum(up["fsize"], (0.5 * room - 3.0) / ve), min=2.5)
    J = torch.stack([lo["xp"] + lo["fx"], lo["lam_top"] + 0.5 * room, lo["zc"] - lo["fz"] * 0.5 * lo["cd"]])
    return J, n, s


def _aa_joint(c2: dict):
    """The left lateral atlantoaxial joint in C2's frame: centre, normal (up and lateral), radius and gap."""
    i = _rad(c2["aa_incline"])
    n = torch.stack([torch.sin(i), torch.cos(i), 0.0 * i])
    J = torch.stack([c2["aa_x"], c2["hc"] + 0.5 * c2["disc"], c2["dens_z"]])
    return J, n, c2["aa_size"], c2["disc"]


def _facet(c: Tensor, n: Tensor, s: Tensor) -> F.Node:
    """An articular disc of radius s and half thickness HALF centred at c, facing ±n."""
    up = torch.stack([0.0 * n[0], 1.0 + 0.0 * n[0], 0.0 * n[0]])
    e1 = _unit(torch.linalg.cross(up, n))
    e2 = torch.linalg.cross(n, e1)
    return F.Ellipsoid(c, torch.stack([s, s, 0.0 * s + HALF]), torch.stack([e1, e2, n], 1))


def _articular(root: Tensor, J: Tensor, n: Tensor, s: Tensor, gap, side: float):
    """An articular process from `root` to its surface `gap`/2 from the joint centre J on the `side` (±1) of n: the parts,
    the surface centre (landmark) and the process end behind the facet."""
    r = torch.clamp(0.55 * s, min=2.0)
    c = J + side * (0.5 * gap + HALF) * n
    e = c + side * (r - HALF + 0.8) * n
    return [_facet(c, n, s), F.RoundCone(root, e, 1.1 * r, r)], J + side * 0.5 * gap * n, e


def _body(L: dict, dt) -> F.Node:
    h = torch.maximum(L["ha"], L["hp"])
    zero = 0.0 * h
    pts, rx, rz = [], [], []
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        w = 1.0 - (1.0 - L["waist"]) * 4.0 * t * (1.0 - t)
        pts.append(torch.stack([zero, -1.0 + (h + 2.0) * t, zero]))
        rx.append((0.5 * L["Wi"] + 0.5 * (L["Ws"] - L["Wi"]) * t) * w)
        rz.append((0.5 * L["Di"] + 0.5 * (L["Ds"] - L["Di"]) * t) * w)
    tube = F.Tube(torch.stack(pts), torch.stack(rx), torch.stack(rz), up=_v(dt, 1, 0, 0))
    b = _rad(L["wedge"])
    bottom = F.HalfSpace(_v(dt, 0, -1, 0), 0.0)
    top = F.HalfSpace(torch.stack([zero, torch.cos(b), torch.sin(b)]), L["hc"] * torch.cos(b))
    return F.Intersect([tube, bottom, top], k=0.6)


def _vertical(dt, x, z, y0, y1, rx, rz) -> F.Node:
    """A vertical elliptic cylinder (the canal, a foramen transversarium) from y0 to y1."""
    return F.Tube(torch.stack([_v(dt, x, y0, z), _v(dt, x, y1, z)]), rx, rz, up=_v(dt, 1, 0, 0), cap=0.2)


def _spinous(L: dict, dt):
    """The spinous process (midline parts, left-only parts, tip landmark)."""
    zero = 0.0 * L["hc"]
    root = torch.stack([zero, L["yp"] - L["drop"], L["zc"] - 0.5 * L["cd"] - 0.5 * L["t"]])
    a = _rad(L["sp_ang"])
    d = torch.stack([zero, -torch.sin(a), -torch.cos(a)])
    end = root + L["sp_len"] * d
    rx = torch.stack([0.45 * L["lam_h"], 0.225 * L["lam_h"] + 0.25 * L["sp_h"], 0.5 * L["sp_h"]])
    ry = torch.stack([0.5 * L["t"], 0.25 * L["t"] + 0.25 * L["sp_w"], 0.5 * L["sp_w"]])
    power = 3.0 if L["region"] == "lumbar" else 2.0
    mid = [F.Tube(torch.stack([root, root + 0.5 * L["sp_len"] * d, end]), rx, ry, up=_v(dt, 0, 1, 0), power=power)]
    left = []
    reach = 0.5 * (rx[-1] + ry[-1])
    sh = L["shape"]
    if sh.get("bifid"):
        left.append(F.Sphere(end + torch.stack([0.5 * L["sp_w"] + 0.3 * L["sp_tip"], zero, zero]), L["sp_tip"]))
    elif float(sh.get("spinous_tip", 0)) > 0:
        mid.append(F.Sphere(end, L["sp_tip"]))
        reach = torch.maximum(reach, L["sp_tip"])
    return mid, left, end + reach * d


def _transverse(L: dict, dt):
    """The left transverse process: parts, carves and the tip landmark."""
    zero = 0.0 * L["hc"]
    size, region = L["size"], L["region"]
    span, back, up, r = L["tp_span"], _rad(L["tp_back"]), _rad(L["tp_up"]), L["tp_r"]
    parts, carves = [], []
    if region == "cervical":
        x0 = 0.25 * (L["Ws"] + L["Wi"]) - 1.0
        zt = -0.5 * L["Dm"] + 5.0 * size
        rap = 6.5 * size
        root = torch.stack([x0, L["yp"], zt])
        length = span - x0
        tip = torch.stack([span - 3.0 * size, L["yp"] + length * torch.tan(up), zt - length * torch.tan(back)])
        parts.append(F.Tube(torch.stack([root, tip]), rap, r, up=_v(dt, 0, 0, 1)))
        for sz in (0.55, -0.55):  # anterior and posterior tubercles
            parts.append(F.Sphere(tip + torch.stack([zero, zero, sz * rap]), r))
        if float(L["shape"].get("foramen_transversarium", 0)) > 0:
            xf = 0.25 * (L["Ws"] + L["Wi"]) + L["foramen"] + 1.5
            carves.append(_vertical(dt, xf, zt, L["yp"] - 4.0 * L["vs"], L["yp"] + 3.0 * L["vs"], L["foramen"], L["foramen"]))
        reach = 0.5 * (rap + r)
    elif region == "thoracic":
        root = torch.stack([L["xp"], L["yp"] + 0.25 * L["ph"], L["zc"] - 1.0])
        length = span - L["xp"]
        tip = torch.stack([span, root[1] + length * torch.tan(up), root[2] - length * torch.tan(back)])
        club = 1.2 * r
        parts += [F.RoundCone(root, tip, r, 0.85 * r), F.Sphere(tip, club)]
        if L["shape"].get("costotransverse"):  # the rib tubercle's facet on the front of the tip
            n_ct = _unit(_v(dt, 0.25, 0, 0.97))
            carves.append(F.Sphere(tip + (club + 2.0) * n_ct, 3.2 * size))
        reach = club
    else:
        root = torch.stack([L["xp"], L["yp"], 0.5 * (-0.5 * L["Dm"] + L["zc"])])
        length = span - L["xp"]
        tip = torch.stack([span - 0.5 * r, L["yp"] + length * torch.tan(up), root[2] - length * torch.tan(back)])
        parts.append(F.Tube(torch.stack([root, tip]), r, 0.45 * r, up=_v(dt, 0, 1, 0)))
        reach = 0.725 * r
    return parts, carves, tip + reach * _unit(tip - root)


def _build(ctx: GenContext, kind: str) -> BoneShape:
    dt = ctx.dtype
    L = _level(ctx, ctx.base)
    sh, size, region = L["shape"], L["size"], L["region"]
    upper, lower = _neighbours(ctx.base)
    zero = 0.0 * L["hc"]
    mid, left, carve_mid, carve_left = [_body(L, dt)], [], [], []
    marks: dict[str, Tensor] = {}

    if sh.get("uncinate"):
        zu = -0.25 * L["Ds"]
        yu = L["hc"] - zu * torch.tan(_rad(L["wedge"]))
        left.append(F.Ellipsoid(torch.stack([0.433 * L["Ws"] - 0.8, yu, zu]),
                                torch.stack([1.6 * size, 0.45 * L["disc"], 0.28 * L["Ds"]])))

    pa = torch.stack([L["xp"], L["yp"], -0.5 * L["Dm"] + 3.0])
    pb = torch.stack([L["xp"], L["yp"], L["zc"]])
    left.append(F.Tube(torch.stack([pa, pb]), 0.5 * L["pw"], 0.5 * L["ph"], up=_v(dt, 1, 0, 0)))
    marks["pedicle"] = 0.5 * (pa + pb)

    pts, rl = [], []
    for phi in (0.0, -22.5, -45.0, -67.5, -90.0):
        x, y, z, r = _lamina(L, phi)
        pts.append(torch.stack([x, y, z]))
        rl.append(r)
    left.append(F.Tube(torch.stack(pts), torch.stack(rl), 0.5 * L["t"], up=_v(dt, 0, 1, 0), cap=0.5))
    x, y, z, _ = _lamina(L, -50.0)
    marks["lamina"] = torch.stack([x, y, z])
    carve_mid.append(_vertical(dt, zero, L["zc"], -40.0 * size, L["hc"] + 60.0 * size, 0.5 * L["cw"], 0.5 * L["cd"]))

    sp_mid, sp_left, marks["spinous_tip"] = _spinous(L, dt)
    mid += sp_mid
    left += sp_left
    tp, tp_carve, marks["transverse_tip"] = _transverse(L, dt)
    left += tp
    carve_left += tp_carve

    sap_end = None
    if kind == "vertebra" and upper is not None and upper in ctx.plan.bones:
        U = _level(ctx, upper)
        J, n, s = _facet_joint(L, U, ctx.other(upper))
        root = torch.stack([L["xp"] + 0.25 * L["pw"], L["yp"] + 0.25 * L["ph"], L["zc"] + 0.5])
        parts, marks["facet_superior"], sap_end = _articular(root, J, n, s, GAP, -1.0)
        left += parts

    if lower in ctx.plan.bones:
        if lower == "sacrum":
            M = ctx.anchor_of("sacrum", "s1_superior")
            lo = {"xp": L["xp"], "fx": L["fx"], "zc": L["zc"], "fz": L["fz"], "cd": L["cd"], "lam_top": zero + SACRAL_LAMINA}
        else:
            M = ctx.other(lower)
            lo = _level(ctx, lower)
        Jl, nl, s = _facet_joint(lo, L, frames.inverse(M).to(dt))
        J, n = frames.apply(M, Jl), frames.apply_dir(M, nl)
        x, y, z, r = _lamina(L, -30.0)
        parts, marks["facet_inferior"], iap_end = _articular(torch.stack([x, y - 0.6 * r, z]), J, n, s, GAP, 1.0)
        left += parts
        if sh.get("pillar") and sap_end is not None:
            left.append(F.Capsule(iap_end, sap_end, torch.clamp(0.5 * s, min=2.0)))

    anchors = ctx.record.get("anchors") or {}
    if "costal" in anchors:
        carve_left.append(F.Sphere(ctx.anchor("costal")[:3, 3], COSTAL_CLEAR * size))
    if lower in ctx.plan.bones and ((ctx.plan.get("bones", lower).get("shape") or {}).get("costal") == "demi"):
        carve_left.append(F.Sphere(ctx.anchor_of(lower, "costal")[:3, 3], COSTAL_CLEAR * size))  # the inferior demifacet

    if kind == "axis":
        J, n, s, gap = _aa_joint(L)
        left.append(F.Ellipsoid(torch.stack([L["aa_x"], L["hc"] - 4.0 * L["vs"], L["dens_z"]]),
                                torch.stack([7.0 * size, 4.0 * L["vs"], 8.0 * size])))
        left.append(_facet(J - (0.5 * gap + HALF) * n, n, s))
        marks["facet_superior"] = J - 0.5 * gap * n
        rt = 0.7 * L["dens_r"]
        mid.append(F.RoundCone(torch.stack([zero, L["hc"] - 3.0, L["dens_z"]]),
                               torch.stack([zero, L["hc"] + L["dh"] - rt, L["dens_z"]]), L["dens_r"], rt))
        marks["dens_tip"] = torch.stack([zero, L["hc"] + L["dh"], L["dens_z"]])

    k = BLEND[region]
    lu = F.Union(left, k=k)
    node = F.Union(mid + [lu, F.Mirror(lu)], k=k)
    carves = list(carve_mid)
    if carve_left:
        cu = F.Union(carve_left)
        carves += [cu, F.Mirror(cu)]
    node = F.Subtract(node, F.Union(carves), k=0.5)

    marks["body_center"] = torch.stack([zero, 0.5 * L["hc"], zero])
    marks["body_anterior"] = torch.stack([zero, 0.5 * L["hc"], 0.25 * (L["Ds"] + L["Di"]) * L["waist"]])
    return BoneShape(node, landmarks=marks, meta={"region": region, "facet_gap": GAP})


@generator("vertebra")
def vertebra(ctx: GenContext) -> BoneShape:
    """C3–L5: body, arch, processes and facets from the level's record."""
    return _build(ctx, "vertebra")


@generator("axis")
def axis(ctx: GenContext) -> BoneShape:
    """C2: a cervical vertebra without superior articular processes, with the dens and the superior atlantoaxial facets."""
    return _build(ctx, "axis")


@generator("atlas")
def atlas(ctx: GenContext) -> BoneShape:
    """C1: the ring (anterior arch and tubercle, posterior arch and tubercle), the lateral masses with their dished superior
    facets and the inferior facets that face C2's across the atlantoaxial gap, transverse processes with foramina; no body."""
    dt = ctx.dtype
    size = ctx.get("spine.size")
    hl = ctx.dim("hl")
    lift = hl / ctx.dim("lateral_mass_height")  # closure × neck dial
    zero = 0.0 * hl
    c2 = _level(ctx, "c2")
    J2, n2, s, gap = _aa_joint(c2)
    M = ctx.other("c2")
    J, n = frames.apply(M, J2), frames.apply_dir(M, n2)
    xl = J[0] + 1.0 * size
    rd = 0.5 * ctx.get("c2.dens_diameter")
    cd, cw = ctx.dim("canal_depth"), ctx.dim("canal_width")
    za_in = rd + 2.0 * size  # the anterior arch's posterior surface: 2 mm atlantodental interval
    ra, rp = 3.0 * size, 4.0 * size
    za = za_in + ra
    zp = za_in - cd - rp
    ya, yq = 0.45 * hl, 0.4 * hl
    dish = 2.0 * lift
    marks: dict[str, Tensor] = {}

    left = [F.Ellipsoid(torch.stack([xl, 0.5 * hl, zero]), torch.stack([6.5 * size, 0.5 * hl, 10.0 * size])),
            _facet(J + (0.5 * gap + HALF) * n, n, s)]
    marks["facet_inferior"] = J + 0.5 * gap * n
    arch = torch.stack([torch.stack([xl - 2.0 * size, ya, 6.0 * size]), torch.stack([0.5 * xl, ya, za - 0.5 * size]),
                        torch.stack([zero, ya, za])])
    left.append(F.Tube(arch, 0.3 * hl, ra, up=_v(dt, 0, 1, 0), cap=0.5))
    pts = [torch.stack([xl - 1.0 * size, yq, -7.0 * size]), torch.stack([xl - 1.5 * size, yq, 0.5 * (zp - 7.0 * size)]),
           torch.stack([0.5 * xl, yq, 0.9 * zp]), torch.stack([zero, yq, zp])]
    left.append(F.Tube(torch.stack(pts), 0.28 * hl, rp, up=_v(dt, 0, 1, 0), cap=0.5))
    marks["pedicle"], marks["lamina"] = pts[0], pts[2]
    tr = torch.stack([xl, 0.45 * hl, -1.0 * size])
    tt = torch.stack([0.5 * ctx.dim("ring_width") - 5.0 * size, 0.4 * hl, -3.0 * size])
    left += [F.Tube(torch.stack([tr, tt]), 6.0 * size, 4.0 * size, up=_v(dt, 0, 0, 1)), F.Sphere(tt, 5.0 * size)]
    marks["transverse_tip"] = tt + 5.0 * size * _unit(tt - tr)
    mid = [F.Sphere(torch.stack([zero, ya, za + 0.6 * ra]), ra), F.Sphere(torch.stack([zero, yq, zp - 0.5 * rp]), 1.1 * rp)]
    marks["anterior_tubercle"] = torch.stack([zero, ya, za + 1.6 * ra])
    marks["posterior_tubercle"] = torch.stack([zero, yq, zp - 1.6 * rp])

    R = 14.0 * size
    carve_left = [_vertical(dt, xl + 9.0 * size, -1.5 * size, 0.45 * hl - 6.0 * lift, 0.45 * hl + 6.0 * lift, 3.0 * size, 3.0 * size),
                  F.Sphere(torch.stack([xl, hl - dish + R, zero]), R)]  # foramen transversarium; the superior facet's dish
    marks["facet_superior"] = torch.stack([xl, hl - dish, zero])
    lu = F.Union(left, k=1.2)
    node = F.Union(mid + [lu, F.Mirror(lu)], k=1.2)
    cu = F.Union(carve_left)
    canal = _vertical(dt, zero, za_in - 0.5 * cd, -30.0 * size, hl + 30.0 * size, 0.5 * cw, 0.5 * cd)
    node = F.Subtract(node, F.Union([canal, cu, F.Mirror(cu)]), k=0.5)

    marks["body_center"] = torch.stack([zero, 0.5 * hl, za_in - 0.5 * cd])
    marks["body_anterior"] = marks["anterior_tubercle"]
    marks["spinous_tip"] = marks["posterior_tubercle"]
    return BoneShape(node, landmarks=marks, meta={"region": "cervical", "facet_gap": float(GAP)})
