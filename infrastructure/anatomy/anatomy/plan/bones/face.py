"""Facial bones grown from the skull's craniometric anchors and the dental arches (docs/spec/head.md §1.1–1.3): maxilla,
zygomatic, nasal, lacrimal, palatine, inferior concha and vomer (`facial_bone`, the bone chosen by its record's
`shape.bone`), the mandible (`mandible`) and the hyoid (`hyoid`).

Every facial bone but the hyoid is built in the SKULL frame (the `skull` segment: origin at the occipital condyles' joint
centre, Frankfurt horizontal level, +Z anterior, +X left) and then placed in its own frame, so it meets the cranium wherever
the cranium puts its anchors: nasion, dacryon, ectoconchion, frontomalare, zygomaticotemporal, orbitale, orbit_center,
tmj_axis and sella. Heights and breadths come from the skull's Howells dims (NPH sets prosthion, NLH nasospinale, NLB the
alare points, OBH the inferior orbital margin, ZYB the zygion) and its mandible dims (bigonial, bicondylar, ramus_height,
gonial_angle). The upper and lower alveolar ridges follow the arch dims of the maxilla and mandible records (intercanine,
intermolar at the cusp tips, arch depth) with the crowns laid along them by their mesiodistal widths and the ridge walls sized
by their buccolingual widths; the crowns themselves are volumes added later, so the ridges stop at the crest (`meta`
`upper_crest` / `lower_crest` hold the seven crown sites per side).

The mandible's gonion is solved so that the ramus (condylion to gonion) has the ramus height and the angle at the gonion
between condylion and menton, in the sagittal projection as an orthopantomogram reads it, is the gonial angle. Process ends
that meet the cranium at a suture end with their surface on the suture anchor. The hyoid is built in its own frame (origin at
the spine's `c3.hyoid_level`, the body's centre) from its record's dims.
"""
from __future__ import annotations

import math

import torch

from .. import field as F, frames
from ..schema import PlanError
from ..skeleton import anchor_local
from . import BoneShape, GenContext, generator

Tensor = torch.Tensor
UP = [0.0, 1.0, 0.0]


# ---------------------------------------------------------------------------------------------------------------- helpers


def _s(ctx: GenContext, x) -> Tensor:
    return x.to(ctx.dtype) if isinstance(x, Tensor) else torch.tensor(float(x), dtype=ctx.dtype)


def _v(ctx: GenContext, x, y, z) -> Tensor:
    return torch.stack([_s(ctx, x), _s(ctx, y), _s(ctx, z)])


def _unit(v: Tensor) -> Tensor:
    return v / torch.sqrt((v * v).sum() + 1e-12)


def _lerp(a, b, t):
    return a + (b - a) * t


def _sk(ctx: GenContext, name: str) -> Tensor:
    """A skull anchor's position in the skull frame."""
    return anchor_local(ctx.plan, ctx.res, "skull", name)[:3, 3].to(ctx.dtype)


def _sp(ctx: GenContext, base: str, name: str) -> Tensor:
    """A design value from another facial record's `shape` (the maxilla's arch values serve the palatine, the vomer...)."""
    rec = ctx.plan.bases("bones").get(base)
    if rec is None or name not in (rec.get("shape") or {}):
        raise PlanError(f"Bone {ctx.bone!r} reads {base}.shape.{name}, which the plan does not define.")
    return ctx.value(rec["shape"][name])


def _end_at(target: Tensor, before: Tensor, r) -> Tensor:
    """The last centerline point of a round-capped part (cap radius `r`) whose surface ends exactly on `target`."""
    return target - r * _unit(target - before)


def _interp(xs: Tensor, ys: Tensor, x: Tensor) -> Tensor:
    """Piecewise-linear lookup of `ys` (K, …) at `x` along increasing `xs` (K,); extrapolates past the ends."""
    i = torch.searchsorted(xs.detach().contiguous(), x.detach().reshape(1)).clamp(1, xs.shape[0] - 1)[0]
    a = (x - xs[i - 1]) / (xs[i] - xs[i - 1] + 1e-9)
    return ys[i - 1] + a * (ys[i] - ys[i - 1])


def _plate(o: Tensor, xa: Tensor, ya: Tensor, pts: list[Tensor], half, rnd) -> F.Slab:
    """A plate through `o` spanned by `xa` and `ya` (orthonormalized as Slab does) whose outline is `pts` projected onto it."""
    xa = _unit(xa)
    ya = _unit(ya - (ya @ xa) * xa)
    poly = torch.stack([torch.stack([(q - o) @ xa, (q - o) @ ya]) for q in pts])
    return F.Slab(o, xa, ya, poly, half, rnd)


def _sec(c: Tensor, out: Tensor, up: Tensor, rx, ry, deg: float) -> Tensor:
    """A point on an elliptic cross-section (vertical half axis `rx`, horizontal `ry` along `out`) at `deg` above horizontal."""
    a = math.radians(deg)
    return c + out * ry * math.cos(a) + up * rx * math.sin(a)


def _placed(ctx: GenContext, node: F.Node, marks: dict[str, Tensor], meta: dict | None = None,
            curves: dict | None = None) -> BoneShape:
    """A shape built in the skull frame moved into this bone's (left-authored) local frame."""
    S = ctx.other("skull")
    out = {k: frames.apply(S, v).to(ctx.dtype) for k, v in marks.items()}
    cv = {k: frames.apply(S, v).to(ctx.dtype) for k, v in (curves or {}).items()}
    m = {}
    for k, v in (meta or {}).items():
        m[k] = frames.apply(S, v).to(ctx.dtype) if isinstance(v, Tensor) and v.shape[-1:] == (3,) else v
    return BoneShape(F.Transform(node, S), out, cv, m)


class _Arch:
    """An alveolar ridge's centerline: half-width x = w·(dz/D)^p behind a midline front point, its height rising by
    `rise(dz)`; sampled densely and addressed by arc length from the midline."""

    def __init__(self, ctx: GenContext, front: Tensor, w: Tensor, D: Tensor, p: Tensor, rise, reach: Tensor, n: int = 96):
        k = torch.linspace(0.0, 1.0, n, dtype=ctx.dtype)
        dz = reach * k ** 3
        x = w * torch.clamp(dz / D, min=1e-9) ** p
        self.dz, self.w, self.D, self.p = dz, w, D, p
        self.pts = torch.stack([front[0] + x, front[1] + rise(dz), front[2] - dz], -1)
        seg = self.pts[1:] - self.pts[:-1]
        self.s = torch.cat([torch.zeros(1, dtype=ctx.dtype), torch.cumsum(torch.sqrt((seg * seg).sum(-1) + 1e-12), 0)])
        self.up = _v(ctx, 0, 1, 0)

    def at(self, t: Tensor) -> Tensor:
        return _interp(self.s, self.pts, t)

    def arc_at_halfwidth(self, half: Tensor) -> Tensor:
        dz = self.D * torch.clamp(half / self.w, min=1e-6) ** (1.0 / self.p)
        return _interp(self.dz, self.s, dz)

    def out(self, t: Tensor) -> Tensor:
        """The horizontal outward (labial / buccal) normal at arc `t`."""
        T = self.at(t + 0.5) - self.at(t - 0.5)
        return _unit(torch.stack([-T[2], torch.zeros_like(T[0]), T[0]]))


def _teeth(s_canine: Tensor, md: list[Tensor]) -> tuple[list[Tensor], Tensor]:
    """Crown centres by arc length (the incisors fit mesial of the canine, premolars and molars follow it by their widths)
    and the arc at the distal surface of the second molar."""
    fit = (s_canine - md[2] / 2) / (md[0] + md[1])
    s = [fit * md[0] / 2, fit * (md[0] + md[1] / 2), s_canine]
    acc = s_canine + md[2] / 2
    for w in md[3:]:
        s.append(acc + w / 2)
        acc = acc + w
    return s, acc


# ---------------------------------------------------------------------------------------------------------------- shared points


def _upper(ctx: GenContext) -> dict:
    """The midface in the skull frame: skull anchors, the nasal aperture points, the upper arch, the hard palate's plane."""
    g = lambda n: ctx.get(f"skull.{n}")  # noqa: E731
    d = lambda n: ctx.get(f"maxilla.{n}")  # noqa: E731
    m = lambda n: _sp(ctx, "maxilla", n)  # noqa: E731
    U: dict = {k: _sk(ctx, k) for k in ("nasion", "dacryon", "ectoconchion", "frontomalare", "zygomaticotemporal",
                                        "orbitale", "orbit_center")}
    n, oc, orb = U["nasion"], U["orbit_center"], U["orbitale"]
    NPH, NLH, NLB = g("NPH"), g("NLH"), g("NLB")
    a, b = m("ns_ahead"), m("pr_ahead")
    ns = n + _v(ctx, 0, -torch.sqrt(NLH ** 2 - a ** 2), a)
    pr = n + _v(ctx, 0, -torch.sqrt(NPH ** 2 - b ** 2), b)
    U["nasospinale"], U["prosthion"] = ns, pr
    U["alare"] = _v(ctx, NLB / 2, ns[1] + m("alare_rise") * NLH, ns[2] - m("alare_back"))
    U["rhinion"] = n + _v(ctx, 0, -_sp(ctx, "nasal", "length") * NLH, _sp(ctx, "nasal", "ahead"))
    U["mid_infraorbital"] = _v(ctx, oc[0], oc[1] - g("OBH") / 2, orb[2])
    U["zygomaxillare"] = _v(ctx, m("zm_breadth") * g("ZYB"), orb[1] - m("zm_drop") * NPH, orb[2] - m("zm_back"))

    rx, wall = m("ridge_height"), m("ridge_wall")
    bl1, bl3, bl6 = d("bl_U1") / 2 + wall, d("bl_U3") / 2 + wall, d("bl_U6") / 2 + wall
    front = pr + _v(ctx, 0, 0.8 * rx, -0.6 * bl1)  # prosthion on the ridge's front-lower surface
    tilt = torch.tan(m("occlusal_tilt") * (math.pi / 180.0))
    D = d("arch_depth_upper")
    arch = _Arch(ctx, front, d("intermolar_upper") / 2, D, m("arch_power"), lambda dz: dz * tilt, 2.6 * D)
    s, distal = _teeth(arch.arc_at_halfwidth(d("intercanine_upper") / 2), [d(f"md_U{i}") for i in range(1, 8)])
    U.update(arch=arch, tilt=tilt, rx=rx, teeth=s, front=front)
    U["stations"] = [torch.zeros((), dtype=ctx.dtype)] + s + [distal + m("tuberosity")]
    U["ry"] = [bl1, bl1, bl1, bl3, _lerp(bl3, bl6, 1 / 3), _lerp(bl3, bl6, 2 / 3), bl6, bl6, bl6]

    # the hard palate: a plate rising posteriorly with the occlusal plane, the palatine's horizontal plate behind the maxilla's
    y0 = pr[1] + m("palate_height")
    U["palate_y"] = lambda z: y0 + (front[2] - z) * tilt  # noqa: E731
    U["palate_plane"] = (_v(ctx, 0, y0, front[2]), _v(ctx, 1, 0, 0), torch.stack([_s(ctx, 0), -tilt, _s(ctx, 1)]))
    z_ps = arch.at(s[6])[2]
    pns_z = z_ps - _sp(ctx, "palatine", "plate_length")
    U["z_ps"], U["pns"] = z_ps, _v(ctx, 0, U["palate_y"](pns_z), pns_z)
    return U


def _rim(p: Tensor, oc: Tensor, r) -> Tensor:
    """A centerline point `r` outside an orbital margin point (radially from the orbit centre in the frontal plane), so the
    rim's inner edge passes through the margin point."""
    dv = p - oc
    dv = torch.stack([dv[0], dv[1], torch.zeros_like(dv[2])])
    return p + r * _unit(dv)


# ---------------------------------------------------------------------------------------------------------------- midface


def _maxilla(ctx: GenContext, U: dict) -> BoneShape:
    p = ctx.param
    n, dac, oc, orb = U["nasion"], U["dacryon"], U["orbit_center"], U["orbitale"]
    ns, pr, al, rh, zm, mio = U["nasospinale"], U["prosthion"], U["alare"], U["rhinion"], U["zygomaxillare"], U["mid_infraorbital"]
    arch, st, ry, rx = U["arch"], U["stations"], U["ry"], U["rx"]
    up = arch.up
    NLB = ctx.get("skull.NLB")
    rr, ph, ra = p("rim_radius"), p("process_half"), p("aperture_radius")
    ridge_pts = torch.stack([arch.at(t) for t in st])
    ridge = F.Tube(ridge_pts, rx, torch.stack(ry), up=UP)

    # the body around the sinus: medial wall at the aperture, lateral to the zygomatic, orbit floor to the ridge
    x0, x1 = NLB / 2, zm[0] - 6.0
    y0, y1 = pr[1] + 1.8 * rx - 2.0, orb[1] - 2.0
    z0, z1 = ridge_pts[-1][2] + 2.0, al[2] - 1.0
    c = _v(ctx, (x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)
    rad = _v(ctx, (x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2)
    body = F.Ellipsoid(c, rad)

    def front_of(x, y):  # the body's anterior surface point over (x, y)
        q = 1 - ((x - c[0]) / rad[0]) ** 2 - ((y - c[1]) / rad[1]) ** 2
        return _v(ctx, x, y, c[2] + rad[2] * torch.sqrt(torch.clamp(q, min=0.05)))

    ifo = front_of(oc[0] - 1.0, orb[1] - 7.0)
    fossa = front_of(c[0] - 0.3 * rad[0], c[1] - 0.35 * rad[1])

    alc = _v(ctx, dac[0] + 3.0, dac[1] - 6.0, dac[2] + 3.0)  # anterior lacrimal crest
    fp_top = _v(ctx, 0.55 * dac[0], n[1] - 3.0, n[2] - 5.0)
    ap_top = _v(ctx, 0.275 * NLB, rh[1] - 2.0, rh[2] - 9.0)
    wall_low = _v(ctx, dac[0] + 6.0, orb[1] - 8.0, al[2] + 1.0)
    frontal = _plate(fp_top, alc - fp_top, ap_top - fp_top, [fp_top, alc, wall_low, ap_top], ph, 0.75 * ph)
    infra_med = _rim(_v(ctx, _lerp(dac[0], oc[0], 0.5), mio[1] + 3.0, _lerp(dac[2], orb[2], 0.5)), oc, rr)
    rim = F.Tube(torch.stack([alc, infra_med, _rim(mio, oc, rr)]), rr)
    floor_lat = _v(ctx, 0.6 * al[0], ns[1] + 2.0, ns[2] - 5.0)
    floor_med = _v(ctx, 1.0, ns[1] + 1.5, ns[2] - 6.0)
    aperture = F.Tube(torch.stack([ap_top, al + _v(ctx, ra, 0, 0), floor_lat, floor_med]), ra)
    spine = F.RoundCone(_v(ctx, 0.5, ns[1] - 1.0, ns[2] - 12.0), ns - _v(ctx, 0, 0, 1.0), 3.0, 1.0)
    premax = F.Capsule(U["front"] + _v(ctx, 0, 0.5 * rx, 0), _v(ctx, 0.5, ns[1] - 1.5, ns[2] - 7.0), 4.0)
    eminence = F.Capsule(arch.at(st[3]) + up * rx, _v(ctx, al[0] + ra, al[1] - 6.0, al[2] - 1.0), 3.5)
    zp0 = _v(ctx, zm[0] - 10.0, zm[1] + 6.0, zm[2] + 2.0)
    zygo = F.Capsule(zp0, _end_at(zm, zp0, 5.0), 5.0)

    # the palatine process: from behind the incisors to the transverse palatine suture, inside the ridge
    o, xa, ya = U["palate_plane"]
    pal_y = U["palate_y"]

    def inner(t, k, back=0.0):
        q = arch.at(t)
        x = q[0] - ry[k] - 1.0
        z = q[2] - back
        return _v(ctx, x, pal_y(z), z)

    zf = U["front"][2] - ry[0]
    palate = _plate(o, xa, ya, [_v(ctx, 0, pal_y(zf), zf), inner(st[3], 3), inner(st[6], 6), inner(st[7], 7),
                                _v(ctx, 0, pal_y(U["z_ps"]), U["z_ps"])], p("palate_half"), 0.5 * p("palate_half"))

    node = F.Union([ridge, body, frontal, rim, aperture, spine, premax, eminence, zygo, palate], k=2.0)
    node = F.Subtract(node, F.Sphere(ifo, 1.8), k=0.5)
    node = F.Subtract(node, F.Ellipsoid(fossa + _v(ctx, 0, 0, 4.0), _v(ctx, 6.0, 6.0, 5.0)), k=2.0)

    out3, out7 = arch.out(st[3]), arch.out(st[7])
    marks = {
        "prosthion": pr, "nasospinale": ns, "alare": al, "zygomaxillare": zm, "infraorbital_foramen": ifo,
        "subspinale": _v(ctx, 0, _lerp(ns[1], pr[1], 0.45), pr[2] - 2.0),
        "ectomolare": arch.at(st[7]) + out7 * ry[7],
        "supra_canine": _sec(arch.at(st[3]), out3, up, rx, ry[3], 40.0),
        "supra_m2": _sec(arch.at(st[7]), out7, up, rx, ry[7], 40.0),
        "anterior_lacrimal_crest": alc,
    }
    crest = torch.stack([arch.at(t) - up * rx for t in U["teeth"]])
    return _placed(ctx, node, marks, meta={"upper_crest": crest})


def _zygomatic(ctx: GenContext, U: dict) -> BoneShape:
    p = ctx.param
    oc, orb, ec, fm, zt = U["orbit_center"], U["orbitale"], U["ectoconchion"], U["frontomalare"], U["zygomaticotemporal"]
    mio, zm = U["mid_infraorbital"], U["zygomaxillare"]
    rr, rp, ah, th = p("rim_radius"), p("process_radius"), p("arch_height"), p("arch_thickness")
    ZYB, OBH = ctx.get("skull.ZYB"), ctx.get("skull.OBH")
    cb = orb + _v(ctx, p("malar_lateral"), -p("malar_drop"), -p("malar_back"))
    rad = p("body_radii")
    body = F.Ellipsoid(cb, rad)
    a = math.radians(float(p("malar_direction")))
    dirm = _v(ctx, math.sin(a), 0, math.cos(a))
    malar = cb + dirm / torch.sqrt(((dirm / rad) ** 2).sum())

    ilc = _v(ctx, ec[0] - 4.0, oc[1] - 0.35 * OBH, _lerp(orb[2], ec[2], 0.6))  # inferolateral orbital corner
    rim = F.Tube(torch.stack([_rim(mio, oc, rr), _rim(orb, oc, rr), _rim(ilc, oc, rr), _rim(ec, oc, rr)]), rr)
    f0 = cb + _v(ctx, 0.6 * rad[0], 0.8 * rad[1], -0.3 * rad[2])
    f1 = _rim(ec, oc, rr)
    frontal = F.Tube(torch.stack([f0, f1, _end_at(fm, f1, rp)]), rp)
    t0 = cb + _v(ctx, 0.7 * rad[0], 0, -0.6 * rad[2])
    zyg = _v(ctx, ZYB / 2, zt[1], zt[2] + 6.0)
    t1 = zyg - _v(ctx, th, 0, 0)
    temporal = F.Tube(torch.stack([t0, t1, _end_at(zt, t1, (ah + th) / 2)]), ah, th, up=UP)
    border = F.Capsule(cb + _v(ctx, 0, -0.5 * rad[1], 0.3 * rad[2]), zm, rp)
    node = F.Union([body, rim, frontal, temporal, border], k=2.0)
    marks = {"zygion_bone": zyg, "malar_eminence": malar, "frontomalare_bone": fm, "mid_infraorbital": mio,
             "jugale": _lerp(f0, t0, 0.5) + _v(ctx, 2.0, 4.0, -5.0), "ectoconchion_bone": ec}
    return _placed(ctx, node, marks)


def _nasal(ctx: GenContext, U: dict) -> BoneShape:
    p = ctx.param
    n, rh = U["nasion"], U["rhinion"]
    a = math.radians(float(p("dorsum_slope")))
    xa = _v(ctx, math.cos(a), 0, -math.sin(a))  # the bone slopes back laterally like a roof
    y0 = _unit(rh - n)
    ya = _unit(y0 - (y0 @ xa) * xa)
    ur, vr = (rh - n) @ xa, (rh - n) @ ya
    wt, wb, half = p("top_width"), p("bottom_width"), p("half")
    q = lambda u, v: n + u * xa + v * ya  # noqa: E731
    node = _plate(n, xa, ya, [n, q(wt, 0), q(wb + ur, 0.85 * vr), q(0.75 * wb + ur, vr), rh], half, 0.6 * half)
    nout = -_unit(torch.linalg.cross(xa, ya))  # anterior-facing surface normal
    marks = {"rhinion": rh + nout * half, "mid_nasal": _lerp(n, rh, 0.5) + nout * half, "nasion_bone": n}
    return _placed(ctx, node, marks)


def _lacrimal(ctx: GenContext, U: dict) -> BoneShape:
    p = ctx.param
    d = U["dacryon"]
    h, dep, half = p("height"), p("depth"), p("half")
    down, back = _v(ctx, 0, -1, 0), _v(ctx, 0, 0, -1)
    q = lambda u, v: d + u * down + v * back  # noqa: E731
    plate = _plate(d, down, back, [d, q(0, 0.9 * dep), q(h, dep), q(1.1 * h, 0.25 * dep), q(0.85 * h, -1.5)], half, 0.5 * half)
    tip = d + _v(ctx, 0.5, -1.15 * h, 2.5)
    hamulus = F.RoundCone(d + _v(ctx, 0, -0.8 * h, 1.0), tip, 1.2, 0.6)
    node = F.Union([plate, hamulus], k=1.0)
    return _placed(ctx, node, {"dacryon_bone": d, "lacrimal_hamulus": tip, "posterior_lacrimal_crest": q(0.4 * h, 0.6 * dep)})


def _palatine(ctx: GenContext, U: dict) -> BoneShape:
    p = ctx.param
    arch, st, ry = U["arch"], U["stations"], U["ry"]
    o, xa, ya = U["palate_plane"]
    pal_y, z_ps, pns = U["palate_y"], U["z_ps"], U["pns"]
    orb = U["orbitale"]
    half = _sp(ctx, "maxilla", "palate_half")
    xin = arch.at(st[7])[0] - ry[7] - 1.0
    zb = pns[2] + 2.0
    horizontal = _plate(o, xa, ya, [_v(ctx, 0, pal_y(z_ps), z_ps), _v(ctx, xin, pal_y(z_ps), z_ps),
                                    _v(ctx, xin - 1.0, pal_y(zb), zb), pns], half, 0.5 * half)
    xw = ctx.get("skull.NLB") / 2 + p("wall_offset")  # the lateral nasal wall behind the aperture
    yl, top = pal_y(z_ps), orb[1] - 4.0
    o2 = _v(ctx, xw, yl, z_ps)
    ph = p("plate_half")
    perpendicular = _plate(o2, _v(ctx, 0, 0, 1), _v(ctx, 0, 1, 0),
                           [_v(ctx, xw, yl, z_ps - 9.0), _v(ctx, xw, yl, z_ps + 3.0), _v(ctx, xw, top, z_ps + 1.0),
                            _v(ctx, xw, top - 2.0, z_ps - 8.0)], ph, 0.5 * ph)
    pyramid = F.Sphere(_v(ctx, xin + 1.0, yl - 1.0, z_ps - 9.0), 3.0)
    node = F.Union([horizontal, perpendicular, pyramid], k=1.5)
    marks = {"posterior_nasal_spine": pns, "greater_palatine_foramen": _v(ctx, xin, yl - half, z_ps - 4.0),
             "orbital_process": _v(ctx, xw, top, z_ps - 3.0)}
    return _placed(ctx, node, marks)


def _concha(ctx: GenContext, U: dict) -> BoneShape:
    p = ctx.param
    ns, pns = U["nasospinale"], U["pns"]
    x = ctx.get("skull.NLB") / 2 - p("inset")
    a = _v(ctx, x, ns[1] + p("rise"), ns[2] - p("front_back"))
    b = _v(ctx, x - 1.0, ns[1] + p("rise") - 3.0, pns[2] + 4.0)
    mid = _lerp(a, b, 0.45) + _v(ctx, 0.5, 1.0, 0)
    h, t = p("height"), p("thickness")
    scroll = F.Tube(torch.stack([a, mid, b]), torch.stack([0.6 * h, h, 0.5 * h]), torch.stack([0.8 * t, t, 0.6 * t]),
                    up=[0.3, 1.0, 0.0])
    attach = F.Capsule(mid + _v(ctx, 0, 0.5 * h, 0), mid + _v(ctx, p("inset") + 1.0, 0.6 * h, 0), 1.2)
    node = F.Union([scroll, attach], k=1.0)
    return _placed(ctx, node, {"concha_anterior": a, "concha_posterior": b})


def _vomer(ctx: GenContext, U: dict) -> BoneShape:
    p = ctx.param
    sella, ns, pns = _sk(ctx, "sella"), U["nasospinale"], U["pns"]
    A = _v(ctx, 0, sella[1] - p("sphenoid_drop"), sella[2] + 4.0)
    B = pns + _v(ctx, 0, 2.5, 0)
    yc = U["palate_y"](ns[2] - 14.0) + 2.5
    C = _v(ctx, 0, yc, ns[2] - 14.0)
    Dp = _v(ctx, 0, yc + 10.5, ns[2] - 18.0)
    half = p("half")
    zero = _v(ctx, 0, 0, 0)
    node = _plate(zero, _v(ctx, 0, 0, 1), _v(ctx, 0, 1, 0), [A, B, C, Dp], half, 0.5 * half)
    return _placed(ctx, node, {"vomer_sphenoid": A, "vomer_pns": B, "vomer_anterior": C})


_FACIAL = {"maxilla": _maxilla, "zygomatic": _zygomatic, "nasal": _nasal, "lacrimal": _lacrimal, "palatine": _palatine,
           "inferior_concha": _concha, "vomer": _vomer}


@generator("facial_bone")
def facial_bone(ctx: GenContext) -> BoneShape:
    """One facial bone of the midface, chosen by the record's `shape.bone`."""
    which = (ctx.record.get("shape") or {}).get("bone")
    if which not in _FACIAL:
        raise PlanError(f"Bone {ctx.bone!r}: shape.bone must be one of {', '.join(sorted(_FACIAL))}, not {which!r}.")
    return _FACIAL[which](ctx, _upper(ctx))


# ---------------------------------------------------------------------------------------------------------------- mandible


@generator("mandible")
def mandible(ctx: GenContext) -> BoneShape:
    """Body along the lower arch (alveolar ridge, symphysis and chin, mental tubercles and foramina, mylohyoid line), rami
    from the solved gonion to the condyles at tmj_axis ± bicondylar/2 and the coronoid processes; both halves, the right
    mirrored across the skull's midsagittal plane."""
    p, d = ctx.param, ctx.dim
    U = _upper(ctx)
    pr = U["prosthion"]
    up = U["arch"].up
    gap_f, gap_m = p("gap_incisor"), p("gap_molar")
    idp = pr + _v(ctx, 0, -gap_f, -p("incisor_setback"))  # infradentale
    rx, wall = p("ridge_height"), p("ridge_wall")
    bl1, bl3, bl6 = d("bl_L1") / 2 + wall, d("bl_L3") / 2 + wall, d("bl_L6") / 2 + wall
    front = idp + _v(ctx, 0, -0.8 * rx, -0.6 * bl1)  # infradentale on the ridge's front-upper surface
    D, tilt = d("arch_depth_lower"), U["tilt"]
    arch = _Arch(ctx, front, d("intermolar_lower") / 2, D, p("arch_power"),
                 lambda dz: dz * tilt + (gap_f - gap_m) * torch.clamp(dz / D, 0.0, 1.0), 2.6 * D)
    s, distal = _teeth(arch.arc_at_halfwidth(d("intercanine_lower") / 2), [d(f"md_L{i}") for i in range(1, 8)])
    st = [torch.zeros((), dtype=ctx.dtype)] + s + [distal + p("retromolar")]
    ry = [bl1, bl1, bl1, bl3, _lerp(bl3, bl6, 1 / 3), _lerp(bl3, bl6, 2 / 3), bl6, bl6, bl6]
    ridge = F.Tube(torch.stack([arch.at(t) for t in st]), rx, torch.stack(ry), up=UP)

    # symphysis and chin
    H = d("symphysis_height") * ctx.get("dial.head_size")
    tsym, lean = p("symphysis_thickness"), p("symphysis_lean")
    c0 = _v(ctx, 0, idp[1] - H / 2, idp[2] + lean - tsym)
    me = _v(ctx, 0, idp[1] - H, c0[2])
    pg = _v(ctx, 0, idp[1] - 0.7 * H, idp[2] + p("chin_ahead"))
    gn = _v(ctx, 0, idp[1] - 0.93 * H, _lerp(me[2], pg[2], 0.6))
    chin = F.Ellipsoid(pg - _v(ctx, 0, 0, 6.0), _v(ctx, 11.0, 8.0, 6.0))
    tubercle = F.Sphere(_v(ctx, 9.0, me[1] + 3.5, me[2] + 4.0), 4.0)

    # condyle, coronoid and the gonion solved from ramus height and gonial angle (sagittal projection)
    T = anchor_local(ctx.plan, ctx.res, "skull", "tmj_axis").to(ctx.dtype)
    # the condyle sits in the cranium's mandibular fossa: its centre is skull.condyle_x off the midline (bicondylar is
    # measured between the condyles' lateral poles, so the centres are half a condyle width inside it)
    cc = T[:3, 3] + T[:3, 0] * ctx.get("skull.condyle_x")
    cr = p("condyle_radii")
    cdl = cc + up * cr[1]
    gx = ctx.get("skull.bigonial") / 2
    RH = ctx.get("skull.ramus_height")
    gam = ctx.get("skull.gonial_angle") * (math.pi / 180.0)
    Ls = torch.sqrt(torch.clamp(RH ** 2 - (gx - cdl[0]) ** 2, min=1.0))
    dzm, dym = me[2] - cdl[2], me[1] - cdl[1]
    dd = torch.sqrt(dzm ** 2 + dym ** 2)
    b = Ls * torch.cos(gam) + torch.sqrt(torch.clamp(dd ** 2 - (Ls * torch.sin(gam)) ** 2, min=1e-6))
    alpha = torch.asin(torch.clamp(b * torch.sin(gam) / dd, -1.0, 1.0))
    phi = torch.atan2(dym, dzm) - alpha
    gon = _v(ctx, gx, cdl[1] + Ls * torch.sin(phi), cdl[2] + Ls * torch.cos(phi))
    co = cc + _v(ctx, -p("coronoid_inset"), -p("coronoid_drop"), p("coronoid_ahead"))
    notch = _v(ctx, _lerp(cc[0], co[0], 0.5), cc[1] - p("notch_depth"), _lerp(cc[2], co[2], 0.45))
    neck = cc + _v(ctx, 0, -(cr[1] + 4.0), -1.0)
    condyle = F.Ellipsoid(cc, cr, R=frames.rot("Y", -float(p("condyle_twist"))))  # lateral pole forward
    neck_part = F.Capsule(cc - up * 3.0, neck, 4.0)

    # the body: stations under the ridge at the symphysis, canine, P2, M1, M2 and the retromolar end, then the angle
    hb, tb, flare = p("body_height_molar") / 2, p("body_thickness"), p("body_flare")
    picks = [0, 3, 5, 6, 7, 8]
    rxb = [H / 2, _lerp(H / 2, hb, 0.4), hb, hb, hb, 0.9 * hb]
    ryb = [tsym, _lerp(tsym, tb, 0.5), tb, tb, tb, tb]
    off = [0.0, 0.3, 0.7, 1.0, 1.0, 1.0]
    outs = [arch.out(st[k]) for k in picks]
    centers = [c0] + [arch.at(st[k]) - up * (rxb[i] - rx) + outs[i] * flare * off[i] for i, k in enumerate(picks) if i > 0]
    ah, at_ = p("angle_height"), p("angle_thickness")
    angle = gon + _v(ctx, -1.0, 0.8 * ah, 0.6 * ah)
    body = F.Tube(torch.stack(centers + [angle]), torch.stack(rxb + [ah]), torch.stack(ryb + [at_]), up=UP)

    foot = _v(ctx, _lerp(gon[0], centers[-1][0], 0.5), centers[-1][1], centers[-1][2])
    pb = _lerp(gon, neck, 0.5) + _v(ctx, 0, 0, -1.5)
    ab = _lerp(co, foot, 0.5) + _v(ctx, 0, 0, 1.5)
    rh_ = p("ramus_half")
    ramus = _plate(gon, neck - gon, _v(ctx, 0, 0, 1), [gon, pb, neck, notch, co, ab, foot], rh_, 0.6 * rh_)

    mylo = torch.stack([centers[i] - outs[i] * ryb[i] * 0.95 - up * rxb[i] * 0.35 for i in (4, 3, 2, 1)]
                       + [c0 - _v(ctx, 0, 0.25 * H, 0.9 * tsym)])
    mylo_ridge = F.Tube(mylo, 1.0)
    mf = centers[2] + outs[2] * ryb[2]
    half = F.Union([ridge, body, chin, tubercle, condyle, neck_part, ramus, mylo_ridge], k=2.0)
    half = F.Subtract(half, F.Sphere(mf, 1.6), k=0.5)
    node = F.Union([half, F.Mirror(half)], k=1.5)

    xa = _unit(neck - gon)
    ya = _unit(_v(ctx, 0, 0, 1) - xa[2] * xa)
    nl = _unit(torch.linalg.cross(xa, ya))
    mid = (gon + neck + co + foot) / 4
    mid = gon + ((mid - gon) @ xa) * xa + ((mid - gon) @ ya) * ya + nl * rh_
    marks = {
        "gonion": gon, "condylion": cdl, "condyle": cc, "coronion": co, "mental_foramen": mf, "mid_ramus": mid,
        "mid_mandibular_border": centers[3] - up * rxb[3],
        "infra_canine": _sec(centers[1], outs[1], up, rxb[1], ryb[1], 45.0),
        "infra_m2": _sec(centers[4], outs[4], up, rxb[4], ryb[4], 30.0),
        "gnathion": gn, "menton": me, "pogonion": pg, "infradentale": idp,
        "supramentale": _v(ctx, 0, idp[1] - 0.4 * H, idp[2] + 0.5 * lean),
    }
    crest = torch.stack([arch.at(t) + up * rx for t in s])
    return _placed(ctx, node, marks, meta={"lower_crest": crest}, curves={"mylohyoid_line": mylo})


# ---------------------------------------------------------------------------------------------------------------- hyoid


@generator("hyoid")
def hyoid(ctx: GenContext) -> BoneShape:
    """Body (a bar bowed forward), greater horns running back, out and up to their tubercles, lesser horns rising from the
    body-horn junctions; origin at the body's centre."""
    p, d = ctx.param, ctx.dim
    hb, bh, L = d("body_breadth") / 2, d("body_height") / 2, d("horn_length")
    z = torch.zeros((), dtype=ctx.dtype)
    bar = F.Tube(torch.stack([_v(ctx, 0, 0, 0), _v(ctx, 0.55 * hb, 0, -1.2), _v(ctx, hb, 0.6, -3.5)]),
                 torch.stack([bh, 0.9 * bh, 0.7 * bh]), torch.stack([2.5 + z, 2.3 + z, 2.0 + z]), up=UP)
    a = math.radians(float(p("horn_spread")))
    root = _v(ctx, hb - 0.5, 0.6, -3.5)
    tip = root + _v(ctx, L * math.sin(a), p("horn_rise"), -L * math.cos(a))
    horn = F.Tube(torch.stack([root, _lerp(root, tip, 0.5), tip]), torch.stack([2.2 + z, 1.6 + z, 1.4 + z]),
                  torch.stack([1.6 + z, 1.2 + z, 1.4 + z]), up=UP)
    knob = F.Sphere(tip, 2.0)
    lroot = _v(ctx, 0.85 * hb, 0.35 * bh * 2, -3.0)
    ltip = lroot + _v(ctx, 1.0, 5.0, -3.0)
    lesser = F.RoundCone(lroot, ltip, 1.6, 1.0)
    half = F.Union([bar, horn, knob, lesser], k=1.5)
    node = F.Union([half, F.Mirror(half)], k=1.0)
    return BoneShape(node, {"body_center": _v(ctx, 0, 0, 0), "greater_horn_tip": tip, "lesser_horn_tip": ltip})
