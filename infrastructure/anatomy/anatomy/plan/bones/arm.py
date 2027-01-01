"""The arm: clavicle, scapula, humerus, ulna and radius, each a field in its bone's local LEFT-side frame (frames.py).

Sizes come from the records in `plans/human/bones/arm.json` (spec/skeleton.md §4-§5, spec/joints.md §2, §6, §7):
- `clavicle`: an S-curved shaft (medial two thirds convex forward, lateral third concave) along local +X from the bulbous
  sternal end at the sternoclavicular joint (origin) to the flattened acromial end at `clavicle.max_length`, with the conoid
  tubercle and trapezoid line underneath. The joint's rest_world turns the chord backward and up.
- `scapula`: origin at the acromioclavicular joint, axes world-aligned. A thin triangular blade in the plane of the scapula
  (`plane_angle` anterior of frontal) with a thick lateral border, the spine as a ridge, the acromion as a flat process cut
  along the clavicle's acromial facet, the coracoid hook and a shallow pear-shaped glenoid whose cup is carved by a sphere
  about the humeral head (`cartilage_gap` from it). The superior angle sits at the T2 body (the `t2` frame), the inferior
  angle one `height` below, the medial border `medial_border_offset` from the midline, and the acromion reaches laterally
  until the bony biacromial breadth (ANSUR less the skin allowance, times the shoulders dial) closes.
- `humerus`: head sphere (`head_diameter`) at the origin, cut at the anatomical neck and facing medially, upward (neck-shaft
  angle) and backward (retrotorsion); tubercles, bicipital groove, deltoid tuberosity, shaft, supracondylar ridges,
  epicondyles, trochlea and capitulum about the elbow axis, olecranon and coronoid fossae.
- `ulna`: origin at the elbow axis centre, turned by the carrying angle; olecranon and coronoid around a trochlear notch
  carved by the trochlea's cylinder, the radial notch carved by the radial head, a tapering shaft, head and styloid.
- `radius`: origin at the radial head centre (the pronation pivot); a disc head with its fovea carved by the capitulum, neck,
  tuberosity, a laterally bowed shaft, the broad distal end with styloid, Lister's tubercle and the ulnar notch carved by the
  ulnar head.
Every layout position the joints also read (elbow, radial head, pivot, wrist) is a `derived` value of the records, so the
generators and the skeleton agree by construction.
"""
from __future__ import annotations

import math

import torch

from .. import field as F
from . import BoneShape, GenContext, generator, hollow_diaphysis

Tensor = torch.Tensor
D2R = math.pi / 180.0


def _s(ctx: GenContext, x) -> Tensor:
    return x.to(ctx.dtype) if isinstance(x, Tensor) else torch.as_tensor(float(x), dtype=ctx.dtype)


def _v(ctx: GenContext, x, y, z) -> Tensor:
    return torch.stack([_s(ctx, x), _s(ctx, y), _s(ctx, z)])


def _r(ctx: GenContext, *radii) -> Tensor:
    return torch.stack([_s(ctx, r) for r in radii])


def _unit(v: Tensor) -> Tensor:
    return v / torch.sqrt((v * v).sum())


def _cos(ctx: GenContext, deg) -> Tensor:
    return torch.cos(_s(ctx, deg) * D2R)


def _sin(ctx: GenContext, deg) -> Tensor:
    return torch.sin(_s(ctx, deg) * D2R)


def _smooth(t: float) -> float:
    s = min(max(t, 0.0), 1.0)
    return s * s * (3 - 2 * s)


def _instance(ctx: GenContext, base: str) -> str:
    """The instance id of another bone on this bone's side (the base itself when that bone is unsided)."""
    sided = f"{base}_{ctx.side}" if ctx.side else base
    return sided if sided in ctx.plan.bones else base


# ---------------------------------------------------------------------------------------------------------------- clavicle


@generator("clavicle")
def clavicle(ctx: GenContext) -> BoneShape:
    L = ctx.dim("max_length")
    rs = ctx.param("sternal_radius")
    am = ctx.param("medial_bow")
    al = ctx.param("lateral_bow")
    sr = ctx.param("shaft_radius")
    aw = ctx.param("acromial_width")

    def z_at(t: float):
        # medial two thirds convex anteriorly (+Z), lateral third concave (curving back)
        if t <= 0.62:
            return am * math.sin(math.pi * t / 0.62)
        return -al * math.sin(math.pi * (t - 0.62) / 0.38)

    def vert(t: float):
        return sr * (1.15 - 0.5 * t)  # superoinferior radius: round medially, flat laterally

    def ap(t: float):
        return sr * (1.05 + 0.6 * _smooth((t - 0.5) / 0.5))  # anteroposterior radius widens toward the acromion

    ts = [0.06, 0.16, 0.28, 0.4, 0.52, 0.62, 0.72, 0.82, 0.93]
    line = torch.stack([_v(ctx, t * L, 0.0, z_at(t)) for t in ts])
    shaft = F.Tube(line, torch.stack([vert(t) for t in ts]), torch.stack([ap(t) for t in ts]), up=_v(ctx, 0, 1, 0))
    sternal = F.Ellipsoid(_v(ctx, 0.9 * rs, 0, 0), _v(ctx, rs, 1.15 * rs, 0.95 * rs))
    acromial = F.Ellipsoid(_v(ctx, L - 0.55 * aw, 0, 0), _v(ctx, 0.55 * aw, 0.62 * sr, aw))
    tc = 0.72
    conoid_c = _v(ctx, tc * L, -0.8 * vert(tc), z_at(tc) - 0.6 * ap(tc))
    conoid = F.Sphere(conoid_c, 0.5 * sr)
    td = 0.86
    trapezoid = F.Capsule(conoid_c, _v(ctx, td * L, -0.85 * vert(td), z_at(td) + 0.2 * ap(td)), 0.28 * sr)
    node = F.Union([sternal, shaft, acromial, conoid, trapezoid], k=2.0)
    landmarks = {
        "sternal_end": _v(ctx, -0.1 * rs, 0, 0),
        "acromial_end": _v(ctx, L, 0, 0),
        "conoid_tubercle": conoid_c - _v(ctx, 0, 0.5 * sr, 0),
        "mid_shaft": _v(ctx, 0.5 * L, 0, z_at(0.5)),
    }
    return BoneShape(node, landmarks=landmarks, curves={"centerline": line}, meta={"acromial_facet": _v(ctx, L, 0, 0)})


# ---------------------------------------------------------------------------------------------------------------- scapula


@generator("scapula")
def scapula(ctx: GenContext) -> BoneShape:
    H = ctx.dim("height")
    a = ctx.dim("plane_angle")
    Hg, Wg = ctx.dim("glenoid_height"), ctx.dim("glenoid_width")
    rv, tilt = ctx.dim("glenoid_retroversion"), ctx.dim("glenoid_tilt")
    rh = ctx.get("humerus.head_radius")
    gap = ctx.param("cartilage_gap")
    half = ctx.param("blade_half")
    ah = ctx.param("acromion_half")
    Rc = ctx.param("glenoid_curvature")

    # where this scapula sits: AC joint distance from the midline, the T2 level, the clavicle's facet direction
    side = -1.0 if ctx.side == "R" else 1.0
    ac_x = ctx.skel.rest[ctx.bone][0, 3].to(ctx.dtype) * side
    t2_y = ctx.other(_instance(ctx, "t2"))[1, 3]
    c_ax = _unit(ctx.other(_instance(ctx, "clavicle"))[:3, 0])
    reach = torch.clamp(ctx.dim("bony_breadth") / 2 - ac_x, min=float(ctx.param("reach_min")), max=float(ctx.param("reach_max")))

    eu = _v(ctx, _cos(ctx, a), 0, _sin(ctx, a))  # lateral, in the plane of the scapula
    ev = _v(ctx, 0, 1, 0)
    n = _v(ctx, -_sin(ctx, a), 0, _cos(ctx, a))  # costal (anterior) normal of the blade
    G = _v(ctx, ctx.dim("glenoid_x"), ctx.dim("glenoid_y"), ctx.dim("glenoid_z"))
    gn = _unit(_cos(ctx, rv) * eu - _sin(ctx, rv) * n + _sin(ctx, tilt) * ev)  # glenoid face: retroverted, tilted up
    Q = G - gn * (rh + gap)  # centre of the articular surface
    LA = Q - eu * 6.0  # lateral angle: the blade's plane passes here

    def X(u, v):
        return LA + _s(ctx, u) * eu + _s(ctx, v) * ev

    u_m = (-ac_x + ctx.dim("medial_border_offset") - LA[0]) / _cos(ctx, a)
    v_sa = t2_y + ctx.param("superior_angle_above_t2") - LA[1]
    uv = {
        "SA": (u_m + 4.0, v_sa),
        "MB": (u_m, v_sa - 0.28 * H),
        "IA": (u_m + 14.0, v_sa - torch.sqrt(H * H - 100.0)),
        "IG": (-5.0, -0.45 * Hg - 4.0),
        "N1": (-2.0, -0.3 * Hg),
        "N2": (-2.0, 0.38 * Hg),
        "CB": (-14.0, 0.5 * Hg),
        "NT": (-26.0, 0.42 * Hg),
    }
    poly = torch.stack([torch.stack([_s(ctx, u), _s(ctx, v)]) for u, v in uv.values()])
    P = {k: X(u, v) for k, (u, v) in uv.items()}
    blade = F.Slab(LA, eu, ev, poly, half, round=0.8)
    lateral = F.Tube(torch.stack([P["IG"], 0.5 * (P["IG"] + P["IA"]), P["IA"]]), _v(ctx, 4.5, 4.0, 3.0))
    medial = F.Tube(torch.stack([P["SA"], P["MB"], P["IA"]]), _v(ctx, 2.2, 2.2, 2.2))
    superior = F.Tube(torch.stack([P["SA"], P["NT"], P["CB"]]), _v(ctx, 1.8, 1.8, 3.0))
    neck = F.Tube(torch.stack([LA, Q - gn * 5.0]), _r(ctx, 8.0, 9.0))

    # glenoid: a pear-shaped block (narrow above) whose cup is carved by a sphere about the humeral head
    e_sup = _unit(ev - (ev * gn).sum() * gn)
    e_ant = _unit(torch.cross(gn, e_sup, dim=0))
    pear = []
    for k in range(16):
        th = 2 * math.pi * k / 16
        hw = 0.5 * Wg * (0.82 - 0.18 * math.sin(th))
        pear.append(torch.stack([hw * math.cos(th), 0.5 * Hg * math.sin(th) + 0.08 * Hg]))
    glenoid = F.Slab(Q - gn * 1.0, e_ant, e_sup, torch.stack(pear), 5.0, round=1.5)
    supra_c = Q + e_sup * (0.58 * Hg + 1.0) - gn * 3.0
    infra_c = Q - e_sup * (0.42 * Hg + 3.0) - gn * 4.0
    supra = F.Sphere(supra_c, 3.5)
    infra = F.Ellipsoid(infra_c, _v(ctx, 4.0, 6.0, 4.0), R=torch.stack([e_ant, e_sup, gn], dim=1))
    carve = F.Intersect([F.Sphere(Q + gn * Rc, Rc), F.Sphere(Q, 0.62 * Hg)])

    # acromion: flat process at the AC joint's level, cut along the clavicle's facet (1.5 mm of joint between them)
    z_ang = -0.2 * H
    apoly = torch.stack([torch.stack([_s(ctx, x), _s(ctx, z)]) for x, z in [
        (-14.0, 9.0), (0.55 * reach, 12.0), (reach, 3.0), (reach, -16.0), (reach - 6.0, z_ang), (reach - 26.0, z_ang - 4.0),
        (-14.0, -14.0)]])
    acromion = F.Intersect([F.Slab(_v(ctx, 0, 0, 0), _v(ctx, 1, 0, 0), _v(ctx, 0, 0, 1), apoly, ah, round=1.2),
                            F.HalfSpace(-c_ax, -1.5)])

    # spine: a ridge standing on the posterior surface from the medial border to the acromion
    s_root = P["MB"] - n * (half + 2.0)
    # its lateral end runs into the acromion at the acromion's level: hung lower it closed the subacromial space behind the
    # humeral head (≈ 8 mm, the supraspinatus' room), and the greater tuberosity met it as the arm rose
    s_lat = _v(ctx, reach - 20.0, -1.0, z_ang + 6.0)
    s_mid = 0.5 * (s_root + s_lat) - n * 7.0
    spine = F.Tube(torch.stack([s_root, s_mid, s_lat]), _v(ctx, 3.0, 8.0, 3.5), _v(ctx, 2.5, 3.5, 4.5), up=-n)

    # coracoid: up and forward from the superior border, then hooking forward and laterally under the clavicle
    c_base = P["CB"] + n * 2.0
    c_knee = c_base + _v(ctx, -2.0, 7.0, 8.0)
    c_tip = c_knee + _v(ctx, 12.0, -10.0, 16.0)
    coracoid = F.Tube(torch.stack([c_base, c_knee, c_tip]), _v(ctx, 6.5, 5.5, 4.0))

    body = F.Union([blade, lateral, medial, superior, neck, glenoid, supra, infra, spine, acromion, coracoid], k=2.0)
    node = F.Subtract(body, carve)

    def fossa(keys, front: bool):
        u = sum(_s(ctx, uv[k][0]) for k in keys) / len(keys)
        v = sum(_s(ctx, uv[k][1]) for k in keys) / len(keys)
        return X(u, v) + n * (half if front else -half)

    landmarks = {
        "acromion_tip": _v(ctx, reach, 0, -6.0),
        "acromial_angle": _v(ctx, reach - 6.0, 0, z_ang),
        "coracoid_tip": c_tip + _unit(c_tip - c_knee) * 4.0,
        "superior_angle": P["SA"],
        "inferior_angle": P["IA"],
        "medial_border_spine_root": P["MB"],
        "glenoid_center": Q,
        "infraglenoid_tubercle": infra_c - e_sup * 3.0,
        "supraglenoid_tubercle": supra_c + e_sup * 2.0,
        "spine_mid": s_mid - n * 8.0,
        "infraspinous_fossa_center": fossa(["MB", "IA", "IG"], front=False),
        "supraspinous_fossa_center": X(0.5 * (uv["SA"][0] + uv["NT"][0]), 0.5 * (uv["SA"][1] + uv["NT"][1]) - 0.08 * H) - n * half,
        "subscapular_fossa_center": fossa(["SA", "MB", "IA", "IG"], front=True),
    }
    curves = {"medial_border": torch.stack([P["SA"], P["MB"], P["IA"]]), "spine": torch.stack([s_root, s_mid, s_lat])}
    return BoneShape(node, landmarks=landmarks, curves=curves,
                     meta={"glenoid_normal": gn, "acromion_reach": reach, "glenoid_curvature": Rc})


# ---------------------------------------------------------------------------------------------------------------- humerus


@generator("humerus")
def humerus(ctx: GenContext) -> BoneShape:
    L = ctx.dim("max_length")
    r = ctx.dim("head_radius")
    sx, sz = ctx.dim("shaft_x"), ctx.dim("shaft_z")
    rt, rc = ctx.dim("trochlea_radius"), ctx.dim("capitulum_radius")
    dt, dc = ctx.dim("trochlea_offset"), ctx.dim("capitulum_offset")
    E = _v(ctx, ctx.dim("elbow_x"), ctx.dim("elbow_y"), ctx.dim("elbow_z"))
    ex, ey, ez = E[0], E[1], E[2]
    sr = ctx.param("shaft_radius")
    wt = ctx.param("trochlea_half_width")
    me = ctx.param("epicondyle_medial")
    up = 180.0 - ctx.dim("neck_shaft_deg")  # head axis from vertical
    rt_deg = ctx.dim("retrotorsion_deg")
    dh = _unit(_v(ctx, -_sin(ctx, up) * _cos(ctx, rt_deg), _cos(ctx, up), -_sin(ctx, up) * _sin(ctx, rt_deg)))

    zero = _v(ctx, 0, 0, 0)
    head = F.Intersect([F.Sphere(zero, r), F.HalfSpace(-dh, 0.3 * r)])  # the articular cap, cut at the anatomical neck
    metaphysis = F.Ellipsoid(_v(ctx, 0.8 * sx + 0.15 * r, -0.35 * r, sz), _v(ctx, 0.8 * r, r, 0.8 * r))
    gt_c = _v(ctx, sx + 0.62 * r, -0.15 * r, sz - 0.1 * r)
    lt_c = _v(ctx, sx - 0.05 * r, -0.4 * r, sz + 0.6 * r)
    greater = F.Ellipsoid(gt_c, _v(ctx, 0.38 * r, 0.55 * r, 0.5 * r))
    lesser = F.Ellipsoid(lt_c, _v(ctx, 0.28 * r, 0.4 * r, 0.28 * r))
    groove = F.Capsule(_v(ctx, sx + 0.3 * r, 0.1 * r, sz + 0.62 * r), _v(ctx, sx + 0.22 * r, -2.2 * r, sz + 0.5 * r), 0.15 * r)

    ys = [-0.6 * r, -0.25 * L, -0.45 * L, -0.62 * L, ey + 0.2 * L]
    zd = sz + 0.006 * L
    line = torch.stack([_v(ctx, sx, y, sz + (zd - sz) * i / 4) for i, y in enumerate(ys)])
    shaft_rx, shaft_ry = torch.stack([sr * f for f in (1.25, 1.05, 1.0, 1.05, 1.3)]), torch.stack([sr * f for f in (1.2, 1.0, 0.95, 0.85, 0.7)])
    shaft = F.Tube(line, shaft_rx, shaft_ry, up=_v(ctx, 1, 0, 0))
    dt_c = _v(ctx, sx + 1.0 * sr + 1.0, -0.4 * L, sz + 0.1 * sr)
    deltoid = F.Ellipsoid(dt_c, _v(ctx, 3.0, 0.05 * L, 0.45 * sr))

    # distal: the flattened condylar plate between the supracondylar ridges, epicondyles, trochlea and capitulum
    me_c = _v(ctx, ex - dt - wt - 0.018 * L, ey + 0.035 * L, ez - 0.02 * L)
    le_c = _v(ctx, ex + dc + 0.022 * L, ey + 0.03 * L, ez - 0.015 * L)
    cx = ex + 0.5 * (me_c[0] + le_c[0] - 2 * ex)
    plate = F.Tube(torch.stack([_v(ctx, ex, ey + 0.2 * L, zd), _v(ctx, ex - 0.005 * L, ey + 0.1 * L, ez - 0.02 * L),
                                _v(ctx, cx, ey + 0.03 * L, ez - 0.015 * L)]),
                   torch.stack([1.3 * sr, 0.05 * L, 0.06 * L]), torch.stack([0.7 * sr, 0.024 * L, 0.024 * L]), up=_v(ctx, 1, 0, 0))
    ridge_l = F.Tube(torch.stack([_v(ctx, ex + 1.2 * sr, ey + 0.22 * L, zd), le_c]), _r(ctx, 2.0, 3.0))
    ridge_m = F.Tube(torch.stack([_v(ctx, ex - 1.2 * sr, ey + 0.2 * L, zd), me_c]), _r(ctx, 2.0, 3.5))
    epi_m = F.Ellipsoid(me_c, torch.stack([me, 0.028 * L, 0.02 * L]))
    epi_l = F.Ellipsoid(le_c, _v(ctx, 0.014 * L, 0.022 * L, 0.016 * L))
    tro_c = E + _v(ctx, -dt, 0, 0)
    cap_c = E + _v(ctx, dc, 0, 0)
    trochlea = F.Cylinder(E + _v(ctx, -dt - wt, 0, 0), E + _v(ctx, -dt + wt, 0, 0), rt, round=2.0)
    lip = F.Ellipsoid(E + _v(ctx, -dt - wt + 2.5, 0, 0), torch.stack([_s(ctx, 3.0), rt + 1.5, rt + 1.5]))
    capitulum = F.Sphere(cap_c, rc)
    olec_fossa = F.Ellipsoid(E + _v(ctx, -0.4 * dt, rt + 0.035 * L, -0.039 * L), _v(ctx, 0.03 * L, 0.032 * L, 0.012 * L))
    cor_fossa = F.Ellipsoid(E + _v(ctx, -0.6 * dt, rt + 0.025 * L, 0.009 * L), _v(ctx, 0.022 * L, 0.02 * L, 0.009 * L))

    body = F.Union([head, metaphysis, greater, lesser, shaft, deltoid, plate, ridge_l, ridge_m, epi_m, epi_l, trochlea, lip,
                    capitulum], k=2.0)
    node = F.Subtract(F.Subtract(body, groove, k=1.0), F.Union([olec_fossa, cor_fossa]), k=1.0)
    node = hollow_diaphysis(ctx, node, line, shaft_rx, shaft_ry, up=_v(ctx, 1, 0, 0))
    landmarks = {
        "head_center": zero,
        "greater_tubercle": gt_c + _v(ctx, 0.38 * r, 0, 0),
        "lesser_tubercle": lt_c + _v(ctx, 0, 0, 0.28 * r),
        "bicipital_groove": _v(ctx, sx + 0.27 * r, -0.8 * r, sz + 0.6 * r),
        "deltoid_tuberosity": dt_c + _v(ctx, 3.0, 0, 0),
        "medial_epicondyle": me_c - torch.stack([me, _s(ctx, 0), _s(ctx, 0)]),
        "lateral_epicondyle": le_c + _v(ctx, 0.014 * L, 0, 0),
        "capitulum": cap_c,
        "trochlea": tro_c,
    }
    return BoneShape(node, landmarks=landmarks, curves={"shaft_axis": line},
                     meta={"head_radius": r, "head_direction": dh, "elbow": E})


# ---------------------------------------------------------------------------------------------------------------- ulna


@generator("ulna")
def ulna(ctx: GenContext) -> BoneShape:
    b = ctx.dim("carrying_angle")
    rt = ctx.get("humerus.trochlea_radius")
    tx, ty = ctx.dim("tro_x"), ctx.dim("tro_y")
    oy, sy = ctx.dim("olecranon_y"), ctx.dim("styloid_y")
    hx, hy, hz = ctx.dim("head_x"), ctx.dim("head_y"), ctx.dim("head_z")
    ruh = ctx.dim("head_radius")
    rh = _v(ctx, ctx.dim("rh_x"), ctx.dim("rh_y"), ctx.dim("rh_z"))
    rrh = ctx.get("radius.head_radius")
    sr = ctx.param("shaft_radius")
    gap = ctx.param("notch_gap")
    ax = _v(ctx, _cos(ctx, b), -_sin(ctx, b), 0)  # the humeral trochlea's axis in this frame
    tro = _v(ctx, tx, ty, 0)

    bridge = F.Ellipsoid(tro + _v(ctx, 0, -4.0, -6.0), torch.stack([_s(ctx, 10.0), rt + 8.0, rt + 4.0]))
    olecranon = F.Ellipsoid(_v(ctx, tx, oy - 9.0, -rt - 4.0), _v(ctx, 9.0, 9.0, 7.0))
    coronoid = F.Ellipsoid(_v(ctx, tx + 1.0, ty - rt - 4.0, 0.4 * rt), _v(ctx, 8.0, 5.0, 9.0))
    lump = F.Ellipsoid(rh + _v(ctx, -rrh - 3.0, 0, -1.0), _v(ctx, 6.0, 7.0, 7.0))
    top = _v(ctx, tx, ty - rt - 4.0, -3.0)
    bottom = _v(ctx, hx, hy + 14.0, hz - 1.0)
    line = torch.stack([top + (bottom - top) * s + _v(ctx, 0, 0, -2.0 * math.sin(math.pi * s)) for s in (0.0, 0.25, 0.5, 0.75, 1.0)])
    shaft_rx, shaft_ry = torch.stack([sr * f for f in (1.0, 0.9, 0.8, 0.7, 0.6)]), torch.stack([sr * f for f in (1.15, 1.0, 0.85, 0.72, 0.6)])
    shaft = F.Tube(line, shaft_rx, shaft_ry, up=_v(ctx, 1, 0, 0))
    tub_c = _v(ctx, tx + 1.0, ty - rt - 14.0, 1.15 * sr - 3.0 - 2.0)
    tuberosity = F.Ellipsoid(tub_c, _v(ctx, 4.0, 6.0, 3.0))
    head_c = _v(ctx, hx, hy, hz)
    head = F.Sphere(head_c, ruh)
    sty_tip = _v(ctx, hx - 3.0, sy + 1.5, hz - 4.0)
    styloid = F.RoundCone(head_c + _v(ctx, -2.0, -2.0, -3.0), sty_tip, 3.5, 1.5)
    notch = F.Cylinder(tro - ax * 12.0, tro + ax * 12.0, rt + gap)
    radial_notch = F.Cylinder(rh + _v(ctx, 0, -8.0, 0), rh + _v(ctx, 0, 8.0, 0), rrh + 1.0)

    body = F.Union([bridge, olecranon, coronoid, lump, shaft, tuberosity, head, styloid], k=2.0)
    node = F.Subtract(F.Subtract(body, notch), radial_notch)
    node = hollow_diaphysis(ctx, node, line, shaft_rx, shaft_ry, up=_v(ctx, 1, 0, 0))
    landmarks = {
        "olecranon_tip": _v(ctx, tx, oy - 3.0, -rt - 9.2),
        "coronoid": _v(ctx, tx + 1.0, ty - rt - 4.0, 0.4 * rt + 8.5),
        "ulnar_head": head_c,
        "ulnar_styloid": sty_tip,
        "ulnar_tuberosity": tub_c + _v(ctx, 0, 0, 3.0),
    }
    return BoneShape(node, landmarks=landmarks, curves={"shaft_axis": line},
                     meta={"trochlea_axis": ax, "pronation_axis": _unit(head_c - rh)})


# ---------------------------------------------------------------------------------------------------------------- radius


@generator("radius")
def radius(ctx: GenContext) -> BoneShape:
    hh, top = ctx.dim("head_half"), ctx.dim("top_y")
    rrh = ctx.dim("head_radius")
    sy = ctx.dim("styloid_y")
    dx, dz, dhw = ctx.dim("distal_x"), ctx.dim("distal_z"), ctx.dim("distal_half")
    stx = ctx.dim("styloid_x")
    pivot = _v(ctx, ctx.dim("pivot_x"), ctx.dim("pivot_y"), ctx.dim("pivot_z"))
    ruh = ctx.get("ulna.head_radius")
    rc = ctx.get("humerus.capitulum_radius")
    Lr = ctx.dim("max_length")
    sr = ctx.param("shaft_radius")
    bow = ctx.param("bow")

    head = F.Cylinder(_v(ctx, 0, -hh, 0), _v(ctx, 0, top, 0), rrh, round=1.5)
    fovea = F.Sphere(_v(ctx, 0, rc + 1.5 + hh, 0), rc + 1.5)  # the capitulum plus 1.5 mm of cartilage
    neck = F.Capsule(_v(ctx, 0, -hh + 1.0, 0), _v(ctx, 0, -hh - 10.0, 0), 0.62 * rrh)
    tub_c = _v(ctx, -0.3 * rrh, -hh - 17.0, 0.35 * rrh)
    tuberosity = F.Ellipsoid(tub_c, torch.stack([0.35 * rrh, 0.7 * rrh, 0.35 * rrh]))
    y0, y1 = -hh - 8.0, sy + 30.0
    ss = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    line = torch.stack([_v(ctx, dx * s + bow * math.sin(math.pi * s), y0 + (y1 - y0) * s, dz * s) for s in ss])
    shaft_rx, shaft_ry = torch.stack([sr * (0.75 + 0.6 * s * s) for s in ss]), torch.stack([sr * (0.75 + 0.25 * s) for s in ss])
    shaft = F.Tube(line, shaft_rx, shaft_ry, up=_v(ctx, 1, 0, 0))
    distal = F.Box(_v(ctx, dx, sy + 15.0, dz), torch.stack([dhw, _s(ctx, 11.0), 0.042 * Lr]), round=4.0)
    sty_tip = _v(ctx, stx, sy + 1.5, dz)
    styloid = F.RoundCone(_v(ctx, stx - 1.5, sy + 12.0, dz), sty_tip, 4.5, 1.5)
    lister_c = _v(ctx, dx + 2.0, sy + 20.0, dz - 0.042 * Lr - 0.5)
    lister = F.Ellipsoid(lister_c, _v(ctx, 2.5, 5.0, 2.5))
    ulnar_notch = F.Sphere(pivot, ruh + 1.0)

    body = F.Union([head, neck, tuberosity, shaft, distal, styloid, lister], k=2.0)
    node = F.Subtract(F.Subtract(body, fovea), ulnar_notch)
    node = hollow_diaphysis(ctx, node, line, shaft_rx, shaft_ry, up=_v(ctx, 1, 0, 0))
    landmarks = {
        "radial_head": _v(ctx, 0, 0, 0),
        "radial_tuberosity": tub_c + _v(ctx, -1.5, 0, 2.5),
        "radial_styloid": _v(ctx, stx, sy + 1.0, dz),
        "listers_tubercle": lister_c - _v(ctx, 0, 0, 2.5),
    }
    return BoneShape(node, landmarks=landmarks, curves={"shaft_axis": line}, meta={"pronation_axis": _unit(pivot)})
