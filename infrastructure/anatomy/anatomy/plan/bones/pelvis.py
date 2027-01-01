"""Pelvic bones: the hip bone (ilium, ischium and pubis fused), the sacrum and the coccyx (docs/design.md §6).

Each is built in its own local frame from the pelvis segment's resolved measures (plans/human/bones/pelvis.json): the hip
joint centers from the inter-ASIS regression (spec/joints.md §1), the CT pelvic diameters and subpubic angle by sex
(spec/pelvis-genitalia.md §1), the sacral slope and pelvic incidence (spec/skeleton.md §6.3), the S1 end plate from L5's lower
end plate (§6.2), and the acetabulum from the femoral head plus the cartilage gap, with its anteversion and center-edge angle
(spec/joints.md §7). Every pelvic breadth carries `dial.hips` through the pelvis' derived values.

- `hip_bone` (left; origin the hip joint center, world-aligned axes): a hemispherical acetabulum opening anterolaterally and
  inferiorly with an inferior notch; the iliac wing as a curved triangle-strip sheet from the crest (a tube through ASIS,
  tubercle, top, PSIS) to the arcuate line, bulged laterally so the iliac fossa is concave; the ilium's body and medial wall,
  the auricular plate facing the sacrum's, the greater sciatic notch between PIIS and the ischial spine; the ischial body,
  spine and tuberosity; the pubic body at the symphysis and the superior and ischiopubic rami around the obturator foramen.
- `sacrum` (origin the center of the S1 superior end plate, +Y its normal, +Z anterior along it): five fused segments as a
  curved wedge (bodies, lateral masses, laminae) along an arc concave forward, the alae, auricular plates, anterior and
  posterior foramina, the canal, the median crest and the hiatus, the S1 superior articular processes.
- `coccyx` (origin the sacrococcygeal joint, +Y toward the sacrum): fused tapering segments continuing the sacral curve.

The inlet transverse diameter is the widest point of the arcuate lines, the bispinous and bituberous diameters are the spine
tips and the tuberosities' medial lips, and the subpubic angle is the angle between the ischiopubic rami where they leave the
symphysis: each is placed from its measure, so the built pelvis measures what the CT data says.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import torch

from .. import field as F
from . import BoneShape, GenContext, generator

DEG = math.pi / 180.0
# the auricular surface's outline in (along the sacrum, anterior) units: an ear, cranial limb up-front, caudal limb down-back
EAR = [[1.0, 0.2], [0.7, 0.9], [0.1, 1.0], [-0.6, 0.6], [-1.0, -0.1], [-0.7, -0.8], [0.0, -0.9], [0.7, -0.6]]


def _norm(v):
    return torch.sqrt(torch.clamp((v * v).sum(-1, keepdim=True), min=1e-18))


def _unit(v):
    return v / _norm(v)


def _apply(M, p):
    return p @ M[:3, :3].T + M[:3, 3]


def _turn(M, v):
    return v @ M[:3, :3].T


def _lin(a, b, n):
    return a + (b - a) * torch.linspace(0.0, 1.0, n, dtype=a.dtype)


def _lerp(a, b, t):
    return a + (b - a) * t


def _tangents(P):
    return _unit(torch.cat([P[1:2] - P[:1], P[2:] - P[:-2], P[-1:] - P[-2:-1]]))


def _spline(P, n=4):
    """Points (K, 3) → a uniform Catmull-Rom curve through them, `n` samples per span: (K-1)·n + 1 points."""
    ext = torch.cat([2 * P[:1] - P[1:2], P, 2 * P[-1:] - P[-2:-1]])
    out = []
    for i in range(P.shape[0] - 1):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        for j in range(n):
            t = j / n
            out.append(0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                              + (3 * p1 - p0 - 3 * p2 + p3) * t * t * t))
    out.append(P[-1])
    return torch.stack(out)


def _spline_r(r, n=4):
    """Radii (K,) interpolated linearly to match `_spline(points, n)`."""
    out = [r[i] + (r[i + 1] - r[i]) * (j / n) for i in range(r.shape[0] - 1) for j in range(n)]
    return torch.stack(out + [r[-1]])


def _tri(a, b, c, half):
    """A triangle a-b-c extruded ±half (rounded): one tile of a curved plate."""
    x = b - a
    lx = _norm(x)[0]
    xh = x / lx
    y = c - a
    py = y - (y @ xh) * xh
    yh = py / _norm(py)[0]
    zero = 0 * lx
    poly = torch.stack([torch.stack([zero, zero]), torch.stack([lx, zero]), torch.stack([y @ xh, y @ yh])])
    return F.Slab(a, xh, yh, poly, half, round=0.8 * half)


def _sheet(rows, half, k=0.6):
    """A curved plate through rows of points (each (K, 3), equal K): two triangles per quad, smoothly united."""
    tris = []
    for r0, r1 in zip(rows[:-1], rows[1:]):
        for i in range(r0.shape[0] - 1):
            a, b, c, d = r0[i], r0[i + 1], r1[i + 1], r1[i]
            tris += [_tri(a, b, c, half), _tri(a, c, d, half)]
    return F.Union(tris, k=k)


# ---------------------------------------------------------------------------------------------------------------- the sacrum


def _sacral(ctx: GenContext) -> SimpleNamespace:
    """The sacrum's layout in its own frame: the axis arc c(f) for f in [0, 1] (S1 top → apex), its up and anterior unit
    vectors, and the lateral-mass half width W(f). Shared by the sacrum and the hip bone (the sacroiliac contact)."""
    g = lambda n: ctx.get(f"sacrum.{n}")
    shape = ctx.plan.get("bones", "sacrum").get("shape") or {}
    s = lambda n: ctx.value(shape[n])
    th, R = g("curve") * DEG, g("radius")
    W0, taper = g("base_w"), s("taper")

    def at(f):
        phi = th * f
        z = torch.zeros_like(phi)
        c = torch.stack([z, -R * torch.sin(phi), R * (1 - torch.cos(phi))], -1)
        up = torch.stack([z, torch.cos(phi), -torch.sin(phi)], -1)
        ant = torch.stack([z, torch.sin(phi), torch.cos(phi)], -1)
        return c, up, ant

    return SimpleNamespace(s=s, Ls=g("length"), ew=g("endplate_width"), ed=g("endplate_depth"), W0=W0, taper=taper, at=at,
                           W=lambda f: W0 / 2 * (1 - taper * f))


def _auricular(ctx: GenContext, L: SimpleNamespace) -> SimpleNamespace:
    """The left sacroiliac contact plane in the sacrum's frame: center C, outward normal n (lateral, slightly posterior,
    following the wedge's taper), in-plane axes a (along the sacrum) and b (anterior), the ear outline and the joint gap."""
    s = L.s
    X = torch.tensor([1.0, 0.0, 0.0], dtype=ctx.dtype)
    f = s("auricular_level")
    c, up, ant = L.at(f)
    C = c + L.W(f) * X + s("auricular_offset") * L.ed * ant
    slope = -L.W0 / 2 * L.taper / L.Ls  # dW/ds along the axis
    a = _unit(up - slope * X)
    tilt = s("auricular_tilt") * DEG
    b = torch.cos(tilt) * ant + torch.sin(tilt) * X
    b = _unit(b - (b @ a) * a)
    n = torch.cross(a, b, dim=-1)
    poly = torch.tensor(EAR, dtype=ctx.dtype) * torch.stack([s("auricular_length") * L.Ls, s("auricular_width") * L.ed])
    return SimpleNamespace(C=C, n=n, a=a, b=b, poly=poly, gap=s("si_gap"))


@generator("sacrum")
def sacrum(ctx: GenContext) -> BoneShape:
    dt = ctx.dtype
    X, Y, Z = (torch.eye(3, dtype=dt)[i] for i in range(3))
    one = lambda v: torch.as_tensor(v, dtype=dt)
    L = _sacral(ctx)
    s, ew, ed = L.s, L.ew, L.ed
    cw, cdp, lam = s("canal_width"), s("canal_depth"), s("lamina") * ed
    bd = lambda f: ed / 2 * (1 - 0.6 * f)  # body half depth
    cd = lambda f: cdp / 2 * (1 - 0.5 * f)  # canal half depth

    f = torch.linspace(0.0, 1.0, 13, dtype=dt)
    c, _, ant = L.at(f)
    body = F.Tube(c, ew / 2 * (1 - 0.6 * f), bd(f), up=X, cap=0.2)
    md, mo = s("mass_depth"), s("mass_offset")
    fm = _lin(s("mass_start"), one(1.0), 12)
    cm, _, am = L.at(fm)
    mass = F.Tube(cm + (ed * _lerp(mo[0], mo[1], fm))[:, None] * am, L.W(fm), ed * _lerp(md[0], md[1], fm), up=X, cap=0.3)
    fl = _lin(one(0.02), one(0.8), 10)
    cl, _, al = L.at(fl)
    lamina = F.Tube(cl - (bd(fl) + 2 * cd(fl) + lam)[:, None] * al, 0.42 * ew * (1 - 0.5 * fl), 1.4 * lam, up=X, cap=0.5)
    core = F.Intersect([F.Union([body, mass, lamina], k=2.5), F.HalfSpace(Y, 0.0)])  # the flat S1 end plate

    fk = _lin(one(0.06), one(0.72), 8)
    ck, _, ak = L.at(fk)
    cr = s("crest_radius") * ed * (1 - 0.4 * fk)
    crest = F.Tube(ck - (bd(fk) + 2 * cd(fk) + 2 * lam + 0.6 * cr)[:, None] * ak, 0.7 * cr, 1.2 * cr, up=X)

    fc = _lin(one(-0.05), one(0.95), 11)
    cc, _, ac = L.at(fc)
    canal = F.Tube(cc - (bd(fc) + cd(fc))[:, None] * ac, cw / 2 * (1 - 0.6 * fc), cd(fc), up=X)
    ch, _, ah = L.at(torch.tensor([0.8, 1.05], dtype=dt))
    deep = bd(one(0.8)) + 2 * cd(one(0.8)) + lam
    hiatus = F.Capsule(ch[0] - deep * ah[0], ch[1] - deep * ah[1], cw / 2 * (1 - 0.6 * 0.8) + 1.0)

    holes = []
    for fi in s("segments"):
        cf, _, af = L.at(fi)
        bw = ew / 2 * (1 - 0.6 * fi)
        xa = bw + 0.35 * (L.W(fi) - bw)
        rf = s("foramen_radius") * ed * (1 - 0.5 * fi)
        holes.append(F.Capsule(cf + xa * X + bd(fi) * af, cf + 0.85 * xa * X - (bd(fi) + 2 * cd(fi) + 2 * lam + 4) * af, rf))

    A = _auricular(ctx, L)
    ts = s("auricular_plate") * ed
    plate = F.Slab(A.C - A.n * ts / 2, A.a, A.b, A.poly, ts / 2, round=1.0)
    art = s("articular")
    c0, _, a0 = L.at(one(0.06))
    pb = c0 + art[0] * ew * X - (bd(one(0.06)) + cd(one(0.06))) * a0
    pt = pb + s("articular_height") * ed * Y - 0.1 * ed * Z
    process = F.RoundCone(pb, pt, art[1] * ed, 0.75 * art[1] * ed)
    left = F.Union([plate, process], k=1.5)
    holes_l = F.Union(holes)
    solid = F.Union([core, crest, left, F.Mirror(left)], k=2.0)
    node = F.Subtract(solid, F.Union([canal, hiatus, holes_l, F.Mirror(holes_l)]), k=1.0)

    c1, _, _ = L.at(one(1.0))
    f3 = one(0.585)
    c3, _, a3 = L.at(f3)
    fd = _lin(one(0.06), one(0.72), 25)
    cdn, _, adn = L.at(fd)
    crd = s("crest_radius") * ed * (1 - 0.4 * fd)
    dorsal = cdn - (bd(fd) + 2 * cd(fd) + 2 * lam + 1.8 * crd)[:, None] * adn
    psis = ctx.anchor_of("pelvis", "psis")[:3, 3]
    vertical = ctx.other("pelvis")[:3, 1]
    level = dorsal[torch.argmin(((dorsal - psis) @ vertical).abs())]
    landmarks = {
        "promontory": torch.stack([0 * ed, 0 * ed, ed / 2]),
        "s1_center": torch.zeros(3, dtype=dt),
        "sacral_hiatus": ch[0] - (deep + lam) * ah[0],
        "apex": c1,
        "posterior_superior_iliac_level": level,
        "s3_lateral": c3 + L.W(f3) * X + ed * _lerp(mo[0], mo[1], f3) * a3,
    }
    meta = {"auricular": {"center": A.C, "normal": A.n}, "endplate": (ew, ed)}
    return BoneShape(node, landmarks=landmarks, meta=meta)


@generator("coccyx")
def coccyx(ctx: GenContext) -> BoneShape:
    dt = ctx.dtype
    X = torch.tensor([1.0, 0.0, 0.0], dtype=dt)
    count = int(round(float(ctx.param("segments"))))
    Lc = ctx.dim("length")
    gap = ctx.param("disc")
    w0, w1, dr = ctx.param("base_width"), ctx.param("tip_width"), ctx.param("depth_ratio")
    Rc = Lc / (ctx.param("curve_deg") * DEG)

    def at(s):
        phi = s / Rc
        z = torch.zeros_like(phi)
        return (torch.stack([z, -Rc * torch.sin(phi), Rc * (1 - torch.cos(phi))]),
                torch.stack([z, torch.cos(phi), -torch.sin(phi)]), torch.stack([z, torch.sin(phi), torch.cos(phi)]))

    weights = torch.tensor([count - i + 1.0 for i in range(count)], dtype=dt)
    edges = gap + (Lc - gap) * torch.cat([torch.zeros(1, dtype=dt), torch.cumsum(weights / weights.sum(), 0)])
    parts = []
    for i in range(count):
        mid = (edges[i] + edges[i + 1]) / 2
        c, up, ant = at(mid)
        w = _lerp(w0, w1, mid / Lc)
        parts.append(F.Ellipsoid(c, torch.stack([w / 2, 0.55 * (edges[i + 1] - edges[i]), w / 2 * dr]), torch.stack([X, up, ant], 1)))
    for sx in (1.0, -1.0):  # coccygeal cornua reaching up to the sacral cornua
        parts.append(F.RoundCone(ctx.vec(sx * 0.28 * w0, -gap - 2.0, -0.35 * w0 * dr), ctx.vec(sx * 0.28 * w0, -gap + 1.0, -0.55 * w0 * dr),
                                 2.0, 1.5))
    return BoneShape(F.Union(parts, k=1.5), landmarks={"tip": at(Lc)[0]}, meta={"segments": count})


# ---------------------------------------------------------------------------------------------------------------- the hip bone


@generator("hip_bone")
def hip_bone(ctx: GenContext) -> BoneShape:
    dt = ctx.dtype
    X, Y, Z = (torch.eye(3, dtype=dt)[i] for i in range(3))
    vec = lambda *v: torch.tensor(v, dtype=dt)
    q = ctx.param
    P = lambda n: ctx.get(f"pelvis.{n}")
    Mp = ctx.other("pelvis")
    pel = lambda x, y, z: _apply(Mp, ctx.vec(x, y, z))  # a pelvis-frame point in this bone's frame
    anchor = lambda n: ctx.anchor_of("pelvis", n)[:3, 3]
    ia = P("ia")
    H = torch.zeros(3, dtype=dt)

    # acetabulum: a hemispherical cup around the hip joint center, opening laterally, down by the center-edge angle and
    # forward by the anteversion, with the notch at its inferior rim
    r = ctx.get("femur.head_diameter") / 2 + ctx.dim("cartilage_gap")
    wall = q("acetabular_wall") * ia
    ce, av = ctx.dim("ce_angle") * DEG, ctx.dim("anteversion") * DEG
    o = torch.stack([torch.cos(ce) * torch.cos(av), -torch.sin(ce), torch.cos(ce) * torch.sin(av)])
    boss = F.Intersect([F.Sphere(H, r + wall), F.HalfSpace(o, 0.0)])
    down = _unit(-Y + (Y @ o) * o)
    notch = F.Capsule(0.75 * r * down, 1.25 * r * down + 0.5 * r * o, q("acetabular_notch") * r)
    rim_sup = (r + wall / 2) * _unit(Y - (Y @ o) * o)

    # iliac crest: ASIS → tubercle → top → PSIS (landmarks on the surface, the tube's axis inside them)
    asis, psis = anchor("asis"), anchor("psis")
    base = pel(P("crest_x"), P("asis_y"), P("asis_z"))
    tubercle = base + ia * q("iliac_tubercle")
    top = base + ia * q("crest_top")
    post = 0.5 * (top + psis) + ia * q("crest_post")
    post2 = psis + ia * q("crest_post2")
    crest_pts = torch.stack([asis, tubercle, top, post, post2, psis])
    out = torch.stack([Z, X, Y, _unit(vec(0.4, 1.0, -0.3)), _unit(vec(0.2, 1.0, -0.6)), -Z])
    cr = q("crest_radius") * ia
    centres = crest_pts - cr[:, None] * out
    crest = F.Tube(_spline(centres, 4), _spline_r(cr, 4))
    ra = q("aiis_radius") * ia
    aiis = asis + ia * q("aiis")
    aiis_c = aiis - ra * Z
    rt = q("tuberosity_block_radius") * ia
    piis = psis + ia * q("piis")
    piis_c = piis + 0.6 * rt * Z

    # pelvic brim in the inlet plane (symphysis top → promontory): half width inlet_x·sin t, a heart-shaped bulge behind
    S = pel(0.0, P("symph_top_y"), P("inlet_z"))
    e = _unit(pel(0.0, P("prom_y"), P("prom_z")) - S)
    ap, xin, heart = P("inlet_ap"), P("inlet_x"), q("brim_heart")
    pn = _unit(torch.cross(X, e, dim=-1))  # the inlet plane's normal (up and forward)

    def brim(tdeg):
        t = tdeg * DEG
        w = ap / 2 * (1 - torch.cos(t)) + heart * ap * torch.sin(t) ** 2 * (1 - torch.cos(t)) / 2
        return S + w[:, None] * e + (xin * torch.sin(t))[:, None] * X

    def brim_at(tdeg):
        b3 = brim(torch.stack([tdeg - 0.5, tdeg, tdeg + 0.5]))
        return b3[1], _unit(torch.cross(b3[2] - b3[0], pn, dim=-1))  # point and outward in-plane normal

    em, si = q("brim_eminence_deg"), q("brim_si_deg")
    t90 = torch.tensor(90.0, dtype=dt)
    arcuate = brim(torch.cat([_lin(em, t90, 5)[:-1], _lin(t90, si, 10)]))  # holds the widest point, t = 90°
    tub = anchor("pubic_tubercle")
    t_tub = torch.asin(torch.clamp(P("tubercle_x") / xin, max=0.95)) / DEG
    pectineal = torch.cat([brim(_lin(em, t_tub, 7)), tub[None]])
    edge = brim(_lin(t_tub, si, 25))
    m = _unit(torch.cross(_tangents(edge), pn.expand_as(edge), dim=-1))
    rb = q("brim_radius") * ia
    brim_tube = F.Tube(edge + rb * m, rb)
    (b0, m0), (b1, m1), (b2, m2) = brim_at(em), brim_at((em + si) / 2), brim_at(em + 0.8 * (si - em))

    # the sacroiliac contact: the sacrum's auricular plane seen from here, the ilium's plate lateral of it by the joint gap
    A = _auricular(ctx, _sacral(ctx))
    Ms = ctx.other("sacrum")
    C, n, aa, bb = _apply(Ms, A.C), _turn(Ms, A.n), _turn(Ms, A.a), _turn(Ms, A.b)
    ti = q("auricular_thickness") * ia
    mid_aur = C + n * (A.gap + ti / 2)
    aur = F.Slab(mid_aur, aa, bb, A.poly, ti / 2, round=1.5)
    corner = lambda i, lat: C + aa * A.poly[i, 0] + bb * A.poly[i, 1] + n * lat

    # iliac wing: crest → (bulged middle: concave fossa inside, convex gluteal surface outside) → brim and auricular region
    hw = q("wing_half") * ia
    bottom = torch.stack([aiis_c, b0 + hw * m0, b1 + hw * m1, b2 + hw * m2, corner(7, A.gap + ti), piis_c])
    bulge = q("fossa_depth") * ia * torch.tensor([0.0, 1.0, 1.0, 1.0, 1.0, 0.0], dtype=dt)[:, None] * X
    wing = _sheet([centres, 0.5 * (centres + bottom) + bulge, bottom], hw)

    # body of the ilium (brim → acetabular roof), the buttress up to the auricular plate, the posterior tuberosity block
    hb = q("body_half") * ia
    roof = torch.stack([(r + wall) * _unit(d) for d in q("roof_dirs")])
    body = _sheet([torch.stack([b0 + hb * m0, b1 + hb * m1, b2 + hb * m2]), roof], hb)
    buttress = F.Capsule(roof[2], mid_aur, q("buttress_radius") * ia)
    block = F.Union([F.RoundCone(mid_aur, centres[5], rt, cr[5]), F.RoundCone(mid_aur, piis_c, rt, 0.6 * rt),
                     F.RoundCone(centres[4], piis_c, cr[4], 0.6 * rt)], k=2.0)

    # greater sciatic notch: the posterior border PIIS → apex → ischial spine, the medial wall of the true pelvis in front
    N = ia * q("notch_apex")
    spine = anchor("ischial_spine")
    proj = q("spine_projection") * ia
    sb = q("spine_base")
    spine_base = pel(P("spine_x") + proj, P("spine_y") + ia * sb[0], P("spine_z") + ia * sb[1])
    notch_border = F.Tube(_spline(torch.stack([piis_c, N, spine_base]), 4), q("notch_radius") * ia)
    fill = _sheet([torch.stack([corner(3, A.gap + ti / 2), corner(5, A.gap + ti / 2)]), torch.stack([N, piis_c])], 1.5 * hw)
    hm = 1.2 * hw
    xw0 = P("hjc_x") - r - wall + hm
    xw1 = P("spine_x") + proj + hm
    wf, wm, wlf, wlm = q("wall_front"), q("wall_mid"), q("wall_low_front"), q("wall_low_mid")
    medial = _sheet([torch.stack([b0 + hm * m0, b1 + hm * m1, b2 + hm * m2]),
                     torch.stack([pel(xw0, ia * wf[0], ia * wf[1]), pel(xw0, ia * wm[0], ia * wm[1]), N]),
                     torch.stack([pel(xw1, P("spine_y") + ia * wlf[0], P("spine_z") + ia * wlf[1]),
                                  pel(xw1, P("spine_y") + ia * wlm[0], P("spine_z") + ia * wlm[1]), spine_base])], hm)

    # ischium: body, spine (its tip at the bispinous half width), tuberosity (its medial lip at the bituberous half width)
    rs = q("spine_radius") * ia
    spine_cone = F.RoundCone(spine_base, spine + rs * X, 2 * rs, rs)
    tuber = anchor("ischial_tuberosity")
    tr = q("tuberosity_radii") * ia
    tilt = q("tuberosity_tilt") * DEG
    along = torch.stack([0 * tilt, torch.cos(tilt), -torch.sin(tilt)])
    ct = tuber + 0.866 * tr[0] * X + 0.5 * tr[1] * along  # the medial lip lies on the ellipsoid
    tuberosity = F.Ellipsoid(ct, tr, torch.stack([X, along, torch.cross(X, along, dim=-1)], 1))
    i0 = (r + wall / 2) * _unit(q("ischial_dir"))
    i2 = ct + 0.6 * tr[1] * along
    ischium = F.Tube(torch.stack([i0, 0.5 * (i0 + i2), i2]), q("ischial_radius") * ia)
    lesser = F.Tube(torch.stack([spine_base, ct + 0.9 * tr[1] * along - 0.3 * tr[0] * X]), q("notch_radius") * ia)

    # pubis: the body at the symphysis (medial face half the gap from the midline), superior ramus under the pecten,
    # ischiopubic ramus leaving the symphysis at half the subpubic angle and curving to the tuberosity
    gap = P("symphysis_gap")
    top_y, bot_y, sz, depth = P("symph_top_y"), P("symph_bot_y"), P("symph_z"), P("symphysis_depth")
    bwh = q("pubic_body_half") * ia
    pc = pel(gap / 2 + bwh, (top_y + bot_y) / 2, sz)
    half = torch.stack([bwh, (top_y - bot_y) / 2, depth / 2])
    pubic_body = F.Box(pc, half, round=q("pubic_round") * depth / 2)
    sym_top, sym_bot = pel(gap / 2, top_y, sz), pel(gap / 2, bot_y, sz)
    root = 0.95 * (r + wall) * _unit(q("pubic_dir"))
    sup_line = torch.cat([(pc + 0.5 * half[1] * Y)[None], brim(_lin(t_tub, em, 6)) + ia * q("superior_ramus"), root[None]])
    sup_ramus = F.Tube(sup_line, q("superior_ramus_radius") * ia)
    TA = tuber - sym_bot
    wv = _unit(torch.stack([0 * TA[0], TA[1], TA[2]]))
    h = P("subpubic_angle") / 2 * DEG
    d = torch.sin(h) * X + torch.cos(h) * wv
    Lr = _norm(TA)[0]
    p0 = sym_bot + 0.3 * Lr * d
    cc = p0 + 0.35 * Lr * d
    t = torch.linspace(0.0, 1.0, 9, dtype=dt)[:, None]
    bez = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * cc + t ** 2 * tuber
    border = torch.cat([sym_bot[None], bez])
    pm = _unit(torch.cross(X, wv, dim=-1))  # normal of the pubic arch's plane
    n1 = _unit(torch.cross(_tangents(border), pm.expand_as(border), dim=-1))  # in-plane, away from the arch
    rr = q("ramus_radius") * ia
    inf_ramus = F.Tube(torch.cat([(pc - 0.25 * half[1] * Y)[None], border + rr[1] * n1]), rr[0], rr[1], up=pm)

    parts = [boss, crest, F.Sphere(aiis_c, ra), brim_tube, wing, body, buttress, block, aur, notch_border, fill, medial,
             spine_cone, tuberosity, ischium, lesser, pubic_body, sup_ramus, inf_ramus]
    node = F.Subtract(F.Subtract(F.Union(parts, k=2.0), F.Sphere(H, r), k=0.8), notch, k=1.0)

    # gluteal lines: drawn beside the wing and laid onto its outer surface
    lift = q("gluteal_lift") * ia * X
    a0 = _lerp(asis, tubercle, 0.7)
    n_up = _lerp(piis_c, N, 0.5)
    ant_g = _spline(torch.stack([a0, 0.5 * (a0 + n_up) - 0.08 * ia * Z, n_up]), 3)
    g0 = _lerp(post2, psis, 0.35)
    g2 = piis + ia * vec(0.03, 0.03, 0.05)
    post_g = _spline(torch.stack([g0, 0.5 * (g0 + g2) + 0.01 * ia * Z, g2]), 3)
    ant_g = F.project(node, ant_g + lift, iterations=10, band=60.0, step_limit=10.0)
    post_g = F.project(node, post_g + lift, iterations=10, band=60.0, step_limit=10.0)

    obturator = torch.stack([sup_line[sup_line.shape[0] // 2], bez[4] + rr[1] * n1[5], 0.5 * (i0 + i2), pc + bwh * X,
                             (r + wall) * _unit(vec(-0.6, -0.6, 0.3))]).mean(0)
    landmarks = {
        "asis": asis, "aiis": aiis, "psis": psis, "piis": piis, "iliac_tubercle": tubercle, "iliac_crest_top": top,
        "pubic_tubercle": tub, "pubic_crest": 0.5 * (tub + sym_top), "symphysis_top": sym_top, "symphysis_bottom": sym_bot,
        "ischial_tuberosity": tuber, "ischial_spine": spine, "acetabulum_center": H, "acetabular_rim_superior": rim_sup,
        "obturator_center": obturator,
        "arcus_tendineus_anterior": pel(gap / 2 + q("arcus_anterior") * ia, (top_y + bot_y) / 2, sz - depth / 2),
        "arcus_tendineus_posterior": spine + ia * q("arcus_posterior"),
    }
    curves = {"iliac_crest": _spline(crest_pts, 4), "anterior_gluteal_line": ant_g, "posterior_gluteal_line": post_g,
              "arcuate_line": arcuate, "pectineal_line": pectineal, "ischiopubic_ramus": border}
    meta = {"acetabulum_radius": r, "acetabulum_axis": o, "auricular": {"center": C, "normal": n}}
    return BoneShape(node, landmarks=landmarks, curves=curves, meta=meta)
