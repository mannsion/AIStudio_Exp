"""Ribs and the sternum: the thoracic cage grown from the chest's measured breadth and depth (spec/skeleton.md §4.1, §6.3).

The bony cage is ANSUR's chest breadth and depth at nipple level (on the skin) less a soft-tissue allowance per side (the
`thorax` measures record; the allowances, like every rib cage linear dimension, are unverified). Each rib is one parametric
path in its own frame (origin at the head's articulation with t{n}, axes world-aligned by its joint's rest_world): the head,
the neck and the tubercle; the angle, the rib's most posterior point; a posterolateral and an anterolateral elliptic quarter
meeting at the lateral-most point, so the cage is kidney-shaped in section (the spine indents it between the angles); a
descent with the level's slope from the angle forward; a flattened section (height × thickness) that twists along the shaft
(rib 1's flat faces look up and down). Costal cartilage continues the anterior end: a true rib's runs on to the sternum's
costal notch (read from the sternum's anchors; it ends there exactly), a false rib's joins the cartilage of the rib above
(the costal margin), a floating rib ends in a short tip.

Placement of the shaft from the record's per-level fractions: the lateral-most surface point lies at `breadth` × the cage
breadth / 2 from the midline (the parent vertebra's origin); for a true rib the angle is set so the cage's depth at its level
(the sternum's front at its notch to the rib's posterior surface) is `depth` × the cage depth; false and floating ribs keep
the angle `posterior` × the cage depth behind the head.

The sternum is three plates (manubrium, body, xiphoid) whose outline runs through its own costal-notch anchors, with the
jugular, clavicular and costal notches carved; its origin is the jugular notch.
"""
from __future__ import annotations

import math

import torch

from .. import field as F, frames
from . import BoneShape, GenContext, generator

Tensor = torch.Tensor
RAD = math.pi / 180.0
RAMP = 20.0  # mm of path behind the angle over which the descent eases in (keeps the angle the posterior-most point)


def _raw(ctx: GenContext, name: str, default=None):
    """A non-numeric design value of the record's `shape` (rib type, notch name)."""
    return (ctx.record.get("shape") or {}).get(name, default)


def _ctx_of(ctx: GenContext, inst: str) -> GenContext:
    return GenContext(ctx.plan, ctx.res, ctx.skel, inst, ctx.plan.get("bones", inst), ctx.dtype)


def _unit(v: Tensor) -> Tensor:
    return v / torch.sqrt(torch.clamp((v * v).sum(-1, keepdim=True), min=1e-18))


def _basis(t: Tensor):
    t2, t3 = t * t, t * t * t
    return 2 * t3 - 3 * t2 + 1, t3 - 2 * t2 + t, -2 * t3 + 3 * t2, t3 - t2


def _hermite(p0, m0, p1, m1, t: Tensor) -> Tensor:
    """Cubic Hermite points (K, 3) from p0 (tangent m0) to p1 (tangent m1)."""
    h00, h10, h01, h11 = (h[:, None] for h in _basis(t))
    return h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1


def _tangents(P: Tensor) -> Tensor:
    d = torch.cat([P[1:2] - P[0:1], P[2:] - P[:-2], P[-1:] - P[-2:-1]])
    return _unit(d)


def _hints(P: Tensor, roll: Tensor) -> Tensor:
    """Section height axis hints (K, 3): world up rolled by `roll` degrees toward the cage's inside (the horizontal normal
    of the path, pointing inward for a left rib that runs posterior → lateral → anterior)."""
    T = _tangents(P)
    zero = torch.zeros_like(T[:, 0])
    inward = _unit(torch.stack([-T[:, 2], zero, T[:, 0]], -1))
    up = torch.stack([zero, torch.ones_like(zero), zero], -1)
    r = roll * RAD
    return torch.cos(r)[:, None] * up + torch.sin(r)[:, None] * inward


def _extent(P: Tensor, rx: Tensor, ry: Tensor, hint: Tensor, d: Tensor) -> Tensor:
    """How far the tube's surface reaches past each centerline vertex along the unit direction `d` (K,): the larger of the
    two sections (of the segments meeting there) in the frames the Tube itself uses."""
    _, U, V = F.frames_along(P, hint)
    du, dv = U @ d, V @ d
    left = torch.sqrt((rx * torch.cat([du[:1], du])) ** 2 + (ry * torch.cat([dv[:1], dv])) ** 2 + 1e-18)
    right = torch.sqrt((rx * torch.cat([du, du[-1:]])) ** 2 + (ry * torch.cat([dv, dv[-1:]])) ** 2 + 1e-18)
    return torch.maximum(left, right)


def _quarters(xa, xl, xs, zp, zc, zaf, u: Tensor):
    """The shaft in the horizontal plane at sweep u ∈ [0, 2]: 0 → 1 the posterolateral quarter (angle to lateral-most),
    1 → 2 the anterolateral one (lateral-most to the anterior apex). Both quarters meet at (xl, zc) with a +z tangent."""
    t1 = torch.clamp(u, 0.0, 1.0) * (math.pi / 2)
    t2 = torch.clamp(u - 1.0, 0.0, 1.0) * (math.pi / 2)
    x = xa + (xl - xa) * torch.sin(t1) + (xs + (xl - xs) * torch.cos(t2)) - xl
    z = zc - (zc - zp) * torch.cos(t1) + (zc + (zaf - zc) * torch.sin(t2)) - zc
    return x, z


def _descent(s: Tensor, slope: Tensor) -> Tensor:
    a = torch.clamp(s, 0.0, RAMP)
    b = torch.clamp(s - RAMP, min=0.0)
    return -torch.tan(slope * RAD) * (a * a / (2 * RAMP) + b)


def _rib_path(ctx: GenContext) -> dict:
    """The rib's centerlines, radii and section hints in its left-authored local frame (see the module docstring)."""
    dt = ctx.dtype
    zero = torch.zeros((), dtype=dt)
    kind = _raw(ctx, "type")
    jid = ctx.record["frame"]["joint"]
    joint = ctx.plan.get("joints", f"{jid}_{ctx.side}" if ctx.side else jid)
    xm = ctx.other(joint["parent"])[0, 3]  # the midline: the parent vertebra's origin
    B, D = ctx.get("thorax.cage_breadth"), ctx.get("thorax.cage_depth")
    a, b = ctx.param("height") / 2, ctx.param("thickness") / 2
    rn = ctx.param("neck_radius")
    na = ctx.dim("neck_angle") * RAD
    d0 = torch.stack([torch.cos(na), zero, -torch.sin(na)])
    tub = ctx.param("neck_length") * d0
    x_out = xm + ctx.param("breadth") * B / 2
    depth = ctx.param("depth") * D
    lat, angf = ctx.param("lateral"), ctx.param("angle")
    slope, roll, twist = ctx.param("slope"), ctx.param("roll"), ctx.param("twist")
    u_end = float(_raw(ctx, "end"))
    notch = None
    if kind == "true":
        N = ctx.anchor_of("sternum", _raw(ctx, "notch"))
        notch = N[:3, 3]
        front = notch[2] + ctx.get("sternum.body_half") * N[2, 2]  # the sternum's anterior surface at the notch
        z_back = front - depth
        xs, zaf = notch[0], notch[2]
    elif kind in ("false", "floating"):
        z_back = -ctx.param("posterior") * D
        xs = xm + ctx.param("apex") * (x_out - xm)
        zaf = z_back + depth
    else:
        raise ValueError(f"Rib {ctx.bone!r}: shape.type is true, false or floating, not {kind!r}.")

    if u_end > 1:
        u = torch.cat([torch.linspace(0, 1, 9, dtype=dt)[1:],
                       torch.linspace(1, u_end, max(3, round(8 * (u_end - 1)) + 1), dtype=dt)[1:]])
        i_lat = 10 + 7
    else:
        u = torch.linspace(0, u_end, max(3, round(8 * u_end) + 1), dtype=dt)[1:]
        i_lat = 10 + len(u) - 1
    i_ang = 9  # neck 0-3 (head … tubercle), tubercle → angle 4-9
    tn = torch.linspace(0, 1, 4, dtype=dt)
    tp = torch.linspace(0, 1, 7, dtype=dt)[1:]
    xhat = torch.tensor([1.0, 0.0, 0.0], dtype=dt)
    zhat = torch.tensor([0.0, 0.0, 1.0], dtype=dt)

    ex, ez = b, b
    for _ in range(2):  # the second pass places the surface (not the centerline) on the targets
        xl0 = x_out - ex
        zp = torch.minimum(torch.maximum(z_back + ez, tub[2] - 90.0), tub[2] - 4.0)
        xa = torch.maximum(xm + angf * (xl0 - xm), tub[0] + 6.0)
        xl = torch.maximum(xl0, torch.maximum(xa, xs) + 5.0)
        zc = zp + lat * (zaf - zp)
        A = torch.stack([xa, zero, zp])
        chord = torch.linalg.norm(A - tub)
        post = _hermite(tub, chord * d0, A, chord * xhat, tp)
        sx, sz = _quarters(xa, xl, xs, zp, zc, zaf, u)
        xz = torch.stack([torch.cat([A[0:1], sx]), torch.cat([A[2:3], sz])], -1)
        s = torch.cumsum(torch.linalg.norm(xz[1:] - xz[:-1], dim=-1), 0)
        shaft = torch.stack([sx, _descent(s, slope), sz], -1)
        P = torch.cat([tn[:, None] * tub[None], post, shaft])
        rx = torch.cat([rn.expand(4), rn + (a - rn) * tp, a.expand(len(u))])
        ry = torch.cat([rn.expand(4), rn + (b - rn) * tp, b.expand(len(u))])
        rollv = torch.cat([(roll - twist).expand(10), roll + twist * (2 * s / s[-1] - 1)])
        hint = _hints(P, rollv)
        ext_x = _extent(P, rx, ry, hint, xhat)
        ext_z = _extent(P, rx, ry, hint, -zhat)
        ex, ez = ext_x[i_lat], ext_z[i_ang]

    end = P[-1]
    t_end = _unit(P[-1] - P[-2])
    if kind == "true":
        u2 = torch.linspace(u_end, 2.0, 9, dtype=dt)[1:]
        cx, cz = _quarters(xa, xl, xs, zp, zc, zaf, u2)
        cxz = torch.stack([torch.cat([end[0:1], cx]), torch.cat([end[2:3], cz])], -1)
        cs = torch.cumsum(torch.linalg.norm(cxz[1:] - cxz[:-1], dim=-1), 0)
        S = cs[-1]
        m0 = -torch.tan(slope * RAD) * torch.clamp(s[-1] / RAMP, max=1.0) * S
        h00, h10, h01, _ = _basis(cs / S)
        cy = h00 * end[1] + h10 * m0 + h01 * notch[1]  # arrives level (end tangent 0)
        C = torch.cat([end[None], torch.stack([cx, cy, cz], -1)[:-1], notch[None]])
        tip = notch
    elif kind == "false":
        joins = _raw(ctx, "joins")
        up_inst = f"{joins}_{ctx.side}" if ctx.side else joins
        upper = _rib_path(_ctx_of(ctx, up_inst))
        Cu = frames.apply(ctx.other(up_inst), upper["cartilage"])
        k = Cu.shape[0]
        i = min(max(int(round(float(_raw(ctx, "join_at")) * (k - 1))), 1), k - 2)
        J, tJ = Cu[i], _unit(Cu[i + 1] - Cu[i - 1])
        L = torch.linalg.norm(J - end)
        C = _hermite(end, L * t_end, J, L * tJ, torch.linspace(0, 1, 9, dtype=dt))
        tip = J
    else:
        tip = end + ctx.param("tip") * t_end
        C = torch.stack([end, tip])
    return {"kind": kind, "P": P, "rx": rx, "ry": ry, "hint": hint, "ext_x": ext_x, "ext_z": ext_z, "i_ang": i_ang,
            "tub": tub, "rn": rn, "a": a, "b": b, "C": C, "tip": tip, "cartilage": C, "roll_end": roll + twist}


@generator("rib")
def rib(ctx: GenContext) -> BoneShape:
    dt = ctx.dtype
    g = _rib_path(ctx)
    P, rx, ry, hint, rn, a, b = g["P"], g["rx"], g["ry"], g["hint"], g["rn"], g["a"], g["b"]
    zero = torch.zeros((), dtype=dt)
    head = F.Ellipsoid(torch.stack([0.35 * rn, zero, zero]), torch.stack([rn, 1.45 * rn, 1.2 * rn]))
    tc = g["tub"] + torch.stack([zero, zero, -0.35 * rn])
    tubercle = F.Ellipsoid(tc, torch.stack([rn, 0.9 * rn, 0.8 * rn]))
    bony = F.Union([F.Tube(P, rx, ry, up=hint), head, tubercle], k=1.5).named(ctx.bone, tissue="bone")
    C = g["C"]
    ca, cb = 0.75 * a, 1.1 * b
    if g["kind"] == "floating":
        cart = F.RoundCone(C[0], C[1], b, 0.4 * b)
    else:
        n = C.shape[0]
        cart = F.Tube(C, ca.expand(n), cb.expand(n), up=_hints(C, g["roll_end"].expand(n)))
    cart = cart.named(f"{ctx.bone}_cartilage", tissue="cartilage")

    i_ang, ext_x, ext_z = g["i_ang"], g["ext_x"], g["ext_z"]
    reach = (P[:, 0] + ext_x)[i_ang:]
    i_lat = int(torch.argmax(reach)) + i_ang
    landmarks = {
        "head": torch.zeros(3, dtype=dt),
        "tubercle": tc - torch.stack([zero, zero, 0.8 * rn]),
        "angle": P[i_ang] - torch.stack([zero, zero, ext_z[i_ang]]),
        "lateral_most": P[i_lat] + torch.stack([ext_x[i_lat], zero, zero]),
        "anterior_end": P[-1],
        "cartilage_end": g["tip"],
    }
    meta = {"bony": bony, "cartilage": cart, "type": g["kind"],
            "radius": float(torch.maximum(a, 1.45 * rn).detach()),
            "cartilage_radius": float(torch.maximum(torch.maximum(ca, cb), b).detach())}
    return BoneShape(F.Union([bony, cart], k=1.0), landmarks=landmarks, curves={"centerline": P, "cartilage": C}, meta=meta)


@generator("sternum")
def sternum(ctx: GenContext) -> BoneShape:
    dt = ctx.dtype
    L = ctx.dim("length")
    mh, bh, xh = ctx.dim("manubrium_half"), ctx.dim("body_half"), ctx.dim("xiphoid_half")

    def pos(name):
        return ctx.anchor(name)[:3, 3]

    c = [pos(f"costal{n}")[:2] for n in range(1, 8)]
    cn, xt = pos("clavicular_notch"), pos("xiphoid_tip")
    top, below = ctx.param("top_corner") * L, ctx.param("below_clavicular") * L
    waist, xsj = ctx.param("manubrium_waist") * L, ctx.param("xiphisternal") * L
    flip = torch.tensor([-1.0, 1.0], dtype=dt)

    def outline(left):  # a left edge (top → bottom) closed by its mirror image
        return torch.cat([left, torch.flip(left, [0]) * flip])

    def at(x, y):
        return torch.stack([x, y])

    lap = 0.02 * L  # manubrium and body overlap across the manubriosternal joint (the sternal angle)
    manubrium = outline(torch.stack([top, below, c[0], waist, c[1], at(0.93 * c[1][0], c[1][1] - lap)]))
    body = outline(torch.stack([at(0.93 * c[1][0], c[1][1] + lap), *c[2:], xsj]))
    xiphoid = outline(torch.stack([at(0.9 * xsj[0], xsj[1] + lap), at(0.6 * xsj[0], 0.5 * (xsj[1] + xt[1])),
                                   at(0.0 * xt[0], xt[1])]))
    o = torch.zeros(3, dtype=dt)
    ax, ay = torch.tensor([1.0, 0, 0], dtype=dt), torch.tensor([0, 1.0, 0], dtype=dt)
    plate = F.Union([F.Slab(o, ax, ay, manubrium, mh, round=0.4 * mh), F.Slab(o, ax, ay, body, bh, round=0.4 * bh),
                     F.Slab(o, ax, ay, xiphoid, xh, round=0.4 * xh)], k=2.0)

    zero = torch.zeros((), dtype=dt)
    rj, rc = ctx.param("jugular_radius") * L, ctx.param("clavicular_radius") * L
    jug = pos("jugular_notch")
    yc = jug[1] + rj  # the notch's floor is the jugular notch itself
    cuts = [F.Cylinder(torch.stack([zero, yc, -2 * L]), torch.stack([zero, yc, 2 * L]), rj),
            F.Sphere(cn, rc), F.Sphere(cn * torch.tensor([-1.0, 1, 1], dtype=dt), rc)]
    rr, nd = ctx.param("notch_radius"), ctx.param("notch_depth")
    for n in range(1, 8):
        p = pos(f"costal{n}")
        for sgn in (1.0, -1.0):
            cuts.append(F.Sphere(torch.stack([sgn * (p[0] + rr - nd), p[1], p[2]]), rr))
    node = F.Subtract(plate, F.Union(cuts), k=1.0)
    landmarks = {"jugular_notch": jug, "sternal_angle": pos("sternal_angle"), "xiphoid_tip": xt}
    return BoneShape(node, landmarks=landmarks, curves={"outline": torch.cat([manubrium, body])},
                     meta={"length": float(L.detach())})
