"""Pelvic soft tissue: the perineal body, the anal canal, the female external genitalia with the vaginal canal, the male
external genitalia, and the envelope that replaces them with `nsfw` off (docs/design.md §5, §6 step 5, §9;
spec/pelvis-genitalia.md §2-§5, §8; records in plans/human/volumes/pelvic.json, dials in plans/human/dials/genitalia.json).

Everything is built in the pelvis segment's frame (origin midway between the hip joint centres, frames.py axes) from the
resolved values the pelvis' landmarks are made of (`pelvis.tuber_*`: the ischial tuberosities, `pelvis.symph_*`: the
symphysis, `pelvis.asis_z`: the anterior pelvic plane) and this region's records, then placed by the posed pelvis. Paired
parts are authored on the left (+X) and mirrored. Gravity (world −Y seen in the pelvis frame) hangs a flaccid penis and
the testes.

Tags the body composes by (anatomy/plan/body.py):
- `carve`: a cavity (the vaginal and anal lumens, the vestibule, the meati, the anal verge's folds), to be subtracted from
  the skin and the fat with meta `carve_k` (the smoothing that blends an opening into the skin), never from a `surface`
  volume;
- `surface`: genital surface (labia, clitoral glans and hood, hymen, penis, glans, foreskin, scrotum, envelope) that joins
  the skin after the fat and skin offsets; its sizes are outer sizes;
- `canal_wall`: a canal's wall layer, already hollow;
- `region` in a surface volume's meta is the canonical mesh's label for the vertices it claims (plan/regions.py: genital_skin,
  genital_mucosa, anus), so the mesh keeps one continuous edge flow from the abdominal wall over the pubis and the genital
  surface into the medial thighs and the perineum (the fat pads and the envelope stay unlabelled: they are the pubis);
- the rest (perineal body, clitoral body, crura, bulbs, cervix, testes, the penile root, the fat pads) are inner volumes.

Surfaces that must stay apart are kept apart by construction, never by a smooth blend: the labial cleft (|x| ≥ gap/2),
each labium majus `cleft_gap` off its minus and off the vestibule, the hood and the minora off the clitoral glans, the
foreskin `gap` off the glans, the scrotum `penis_gap` off the penis, the canal's walls a slit (2 × `slit` mm) apart at rest.

The vulva's midline (`Midline`) runs along the perineal skin (`perineal_body.skin_y`) from behind the anal verge forward,
then up a circular arc to the clitoral glans below the symphysis (`clitoris.glans_*`); the meatus, the introitus and the
fourchette lie on it at the spec's distances from the glans (Kreklau or Lloyd by `dial.vulva_reference`), and the
perineum is what remains to the anus (meta, checked against the spread). The vaginal canal rises from the introitus at
`vagina.axis_deg` and bends back over the levator plate; its rest sections are collapsed slits (U, W, H, horizontal-linear
by station) of the measured lateral widths, whose rest radius is the perimeter's, r = P / 2π ≈ w / π. Stretched
(`dial.canal_stretch`, clamped to the strain limit) the lumen opens to a round tube of r × stretch and the wall thins at
constant volume; arousal lengthens the canal, widens its upper stations and lifts the cervix (Schultz 1999).

The shaft of the penis is two corpora cavernosa and the corpus spongiosum smooth-unioned into one tube field; its outline's
perimeter per unit radius (`section_perimeter`) turns the girth dial into the radius exactly. Erect length and girth are
the flaccid dials × the Veale ratios (13.12 / 9.16, 11.66 / 9.31), so the erect/flaccid ratios hold by construction.

With `nsfw` off only the perineal body and the envelope are built: no genital volume and no carve.
"""
from __future__ import annotations

import math
from functools import lru_cache
from types import SimpleNamespace

import torch

from .. import field as F, frames
from ..body import surface_on_rays
from ..schema import PlanError
from . import Volume, VolumeContext, generator

Tensor = torch.Tensor
DT = torch.float64
DEG = math.pi / 180.0
EX = torch.tensor([1.0, 0.0, 0.0], dtype=DT)
EY = torch.tensor([0.0, 1.0, 0.0], dtype=DT)
EZ = torch.tensor([0.0, 0.0, 1.0], dtype=DT)


# ---------------------------------------------------------------------------------------------------------------- helpers


def _t(x) -> Tensor:
    return x.to(DT) if isinstance(x, Tensor) else torch.as_tensor(float(x), dtype=DT)


def _unit(v: Tensor) -> Tensor:
    return v / torch.sqrt(torch.clamp((v * v).sum(-1, keepdim=True), min=1e-18))


def _smooth(e0, e1, x: Tensor) -> Tensor:
    s = torch.clamp((x - e0) / (e1 - e0), 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


def _piecewise(x: Tensor, xs, ys) -> Tensor:
    """Piecewise-linear interpolation of `ys` over increasing knots `xs` at `x` (a scalar or a vector), clamped at the ends."""
    xs = xs.to(DT) if isinstance(xs, Tensor) else torch.as_tensor(xs, dtype=DT)
    ys = ys.to(DT)
    out = ys[0] + 0.0 * x
    for i in range(xs.shape[0] - 1):
        w = torch.clamp((x - xs[i]) / (xs[i + 1] - xs[i]), 0.0, 1.0)
        out = out + w * (ys[i + 1] - ys[i])
    return out


def _vec(*xs) -> Tensor:
    return torch.stack([_t(x) for x in xs])


def _shown(ctx: VolumeContext) -> bool:
    """A genital record builds for this body: its `sex` (default both) matches and the anatomy is shown (`nsfw` on)."""
    return ctx.record.get("sex", "both") in ("both", ctx.res.sex) and bool(ctx.res.dials.get("nsfw", True))


def _pelvis(ctx: VolumeContext) -> Tensor:
    if "pelvis" not in ctx.skel.bones:
        raise PlanError(f"Volume {ctx.id!r} is placed in the pelvis segment's frame, which this skeleton has not got.")
    return ctx.skel.bones["pelvis"].to(DT)


def _down(M: Tensor) -> Tensor:
    """World gravity (−Y) in the pelvis frame."""
    return _unit(M[:3, :3].T @ -EY)


def _other(ctx: VolumeContext, rid: str, key: str) -> Tensor:
    """A design value from another record's `shape` (this region's records share their layout)."""
    rec = ctx.plan.kind("volumes").get(rid)
    if rec is None:
        raise PlanError(f"Volume {ctx.id!r} reads the {rid!r} record, which this plan has not got.")
    spec = (rec.get("shape") or {}).get(key)
    if spec is None:
        raise PlanError(f"Volume {rid!r} has no shape parameter {key!r}.")
    return ctx.value(spec)


def _vol(ctx: VolumeContext, M: Tensor, node: F.Node, vid: str, tags=(), side: str | None = None, **meta) -> Volume:
    """A Volume placed by the pelvis (local node → world), tagged with the record's tags and `tags`."""
    all_tags = tuple(dict.fromkeys([*(ctx.record.get("tags") or []), *tags]))
    world = F.Transform(node, M).named(vid, layer="volume", volume=vid)
    from ..regions import _volume_region  # lazy: regions imports the body, which imports the volumes
    region = _volume_region(SimpleNamespace(id=vid, tags=all_tags))
    if region is not None:  # the canonical mesh labels the vertices this volume claims with it (plan/regions.py)
        meta["region"] = region
    return Volume(vid, world, all_tags, side, meta)


def _w(M: Tensor, p: Tensor) -> Tensor:
    return frames.apply(M, p.to(DT))


def _sided(node: F.Node, side: str | None) -> F.Node:
    return F.Mirror(node) if side == "R" else node


def _clip_medial(node: F.Node, half_gap: Tensor) -> F.Node:
    """The left part kept at x ≥ half_gap (the cleft between a left part and its mirrored right stays open)."""
    return F.Intersect([node, F.HalfSpace(-EX, -half_gap)])


# ---------------------------------------------------------------------------------------------------------------- the midline


class Midline:
    """The vulva's midline in the sagittal plane (x = 0) of the pelvis frame, by arc length s from the glans (s > 0 toward
    the anus, s < 0 up the front): a horizontal line along the perineal skin at `ys` running back past the anus at `za`,
    tangent to a circular arc of radius R that rises to the glans (yg, zg) at `phi` degrees and continues to the vertical,
    then a vertical line up the front. `at(s)` returns points, outward normals and tangents (toward the anus), (K, 3)."""

    def __init__(self, ys: Tensor, za: Tensor, yg: Tensor, zg: Tensor, phi_deg: Tensor):
        self.phi = _t(phi_deg) * DEG
        h = torch.clamp(yg - ys, min=2.0)
        self.R = h / (1.0 - torch.cos(self.phi))
        self.ys, self.za = ys, za
        self.zc = zg - self.R * torch.sin(self.phi)  # where the arc meets the line
        self.yc = ys + self.R  # the arc's centre (zc, yc)
        self.arc = self.R * self.phi  # glans → the arc's bottom
        self.front = self.R * (math.pi / 2) - self.arc  # glans → the arc's top
        self.length = self.arc + torch.clamp(self.zc - za, min=0.0)  # glans → the anal verge

    def at(self, s: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        s = _t(s).reshape(-1)
        R = self.R
        th = torch.clamp(self.phi - s / R, 0.0, math.pi / 2)
        line, top = s > self.arc, s < -self.front
        o, z0 = torch.ones_like(s), torch.zeros_like(s)
        z = torch.where(line, self.zc - (s - self.arc), torch.where(top, (self.zc + R) * o, self.zc + R * torch.sin(th)))
        y = torch.where(line, self.ys * o, torch.where(top, self.yc + (-self.front - s), self.ys + R * (1 - torch.cos(th))))
        nz = torch.where(line, z0, torch.where(top, o, torch.sin(th)))
        ny = torch.where(line, -o, torch.where(top, z0, -torch.cos(th)))
        tz = torch.where(line, -o, torch.where(top, z0, -torch.cos(th)))
        ty = torch.where(line, z0, torch.where(top, -o, -torch.sin(th)))
        return torch.stack([z0, y, z], -1), torch.stack([z0, ny, nz], -1), torch.stack([z0, ty, tz], -1)


class _Floor(F.Node):
    """`flip` × (the outward signed distance from the vulvar floor − `offset`): the midline swept along x, negative on the
    tissue side (flip 1); flip −1 with offset −d is the region less than d mm under the floor and everything outside."""

    def __init__(self, mid: Midline, offset=0.0, flip: float = 1.0):
        self.m, self.offset, self.flip = mid, offset, flip

    def sdf(self, p, band=F.FAR):
        c = lambda v: _t(v).to(dtype=p.dtype, device=p.device)
        m = self.m
        zc, yc, R, ys = c(m.zc), c(m.yc), c(m.R), c(m.ys)
        z, y = p[:, 2], p[:, 1]
        arc = torch.sqrt(torch.clamp((z - zc) ** 2 + (y - yc) ** 2, min=1e-24)) - R
        d = torch.where(z < zc, ys - y, torch.where(y <= yc, arc, z - (zc + R)))
        return self.flip * (d - c(self.offset))

    def bounds(self):
        big = torch.full((3,), F.FAR, dtype=DT)
        return -big, big


# ---------------------------------------------------------------------------------------------------------------- the vulva


def _vulva(ctx: VolumeContext) -> SimpleNamespace:
    """The female layout on the midline: s of the meatus, the introitus (front, centre) and the fourchette, the introitus'
    rest radius and collapsed width, the vestibule's half width, the arousal state."""
    g = ctx.get
    mid = Midline(g("perineal_body.skin_y"), g("anus.verge_z"), g("clitoris.glans_y"), g("clitoris.glans_z"),
                  _other(ctx, "clitoris", "arc_deg"))
    s_meatus = g("clitoris.to_meatus")
    s_front = s_meatus + g("vestibule.meatus_gap")
    Li = g("vestibule.introitus_length")
    r1 = g("dial.introitus_radius")
    w1 = math.pi * r1  # collapsed width of the introitus: P = 2 w = 2π r
    gap, t = g("labia.cleft_gap"), g("labia.minora_thickness")
    clear = _other(ctx, "labia_L", "base_clearance")
    s_intro = s_front + Li / 2

    def vest_half(s: Tensor) -> Tensor:
        """Half width of the vestibule between the minora's bases: the introitus' half width around it, narrow at the
        meatus and the fourchette."""
        return gap / 2 + t / 2 + clear + (w1 / 2) * torch.exp(-((s - s_intro) / (0.6 * Li)) ** 2)

    return SimpleNamespace(mid=mid, s_meatus=s_meatus, s_front=s_front, s_intro=s_intro, s_four=s_front + Li, Li=Li, r1=r1,
                           w1=w1, vest_half=vest_half, a=g("dial.arousal"))


def _clitoris(ctx: VolumeContext, lay: SimpleNamespace) -> SimpleNamespace:
    """Glans (on the midline at s = 0), hood, body (up to the lower symphysis), the left crus along the ischiopubic ramus and
    the left vestibular bulb beside the vestibule, local and left-authored."""
    g = ctx.get
    sh = lambda k: _other(ctx, "clitoris", k)
    a, mid = lay.a, lay.mid
    Lg = g("dial.clitoral_glans") * (1 + sh("glans_engorge") * a)
    Wg = Lg * g("clitoris.glans_width") / g("clitoris.glans_length")
    P0, n0, T0 = (v[0] for v in mid.at(torch.zeros(1, dtype=DT)))
    Cg = P0 + n0 * (0.25 * Wg)
    glans = F.Ellipsoid(Cg, torch.stack([Wg / 2, Lg / 2, 0.45 * Wg]), R=torch.stack([EX, T0, n0], 1))
    gap, th = sh("gap"), sh("hood_thickness")

    # the hood: a fold from the front down over the glans, open behind it, hollowed `gap` off the glans
    s_h0, s_h1 = -(g("dial.clitoral_hood") - 0.5 * Lg), torch.zeros((), dtype=DT)
    u = torch.linspace(0.0, 1.0, 8, dtype=DT)
    Ph, nh, _ = mid.at(s_h0 + u * (s_h1 - s_h0))
    rh = Wg / 2 + gap + th
    hood = F.Subtract(F.Tube(Ph + nh * (0.25 * Wg), rh, 0.9 * rh, up=EX, cap=0.2), F.Offset(glans, gap))

    # the body rises from under the glans to the front of the lower symphysis (suspensory ligament), then the crura bend back
    eng = 1 + sh("body_engorge") * a
    rb = g("clitoris.body_width") / 2 * eng
    start = Cg - n0 * (rb + 1.0)
    knee_to = _vec(0.0, g("pelvis.symph_bot_y"), g("pelvis.asis_z") - 2.0)
    Kb = start + _unit(knee_to - start) * g("clitoris.body_length")
    body = F.Capsule(start, Kb, rb)
    sb = _vec(g("pelvis.symphysis_gap") / 2, g("pelvis.symph_bot_y"), g("pelvis.symph_z"))
    tb = _vec(g("pelvis.tuber_x"), g("pelvis.tuber_y"), g("pelvis.tuber_z"))
    crus = _crus(sb, tb, Kb, rb, g("clitoris.crura_length"), g("clitoris.crura_width") / 2 * eng)

    # the vestibular bulb: beside the vestibule under the minus' base, thicker behind
    ub = torch.linspace(0.0, 1.0, 8, dtype=DT)
    sb_ = lay.s_meatus - 6.0 + ub * g("clitoris.bulb_length")
    Pb, nb, _ = mid.at(sb_)
    rbul = g("clitoris.bulb_width") / 2 * (1 + sh("bulb_engorge") * a) * (0.55 + 0.45 * ub)
    xb = lay.vest_half(sb_) + rbul + 1.0
    bulb = F.Tube(Pb + EX * xb[:, None] - nb * (rbul + sh("bulb_depth"))[:, None], rbul)
    return SimpleNamespace(glans=glans, hood=hood, body=body, crus=crus, bulb=bulb, Cg=Cg, Lg=Lg, Wg=Wg, gap=gap)


def _crus(sb: Tensor, tb: Tensor, root: Tensor, r_root: Tensor, length: Tensor, r: Tensor) -> F.Node:
    """A crus (left) from `root` back along the ischiopubic ramus (symphysis bottom `sb` → tuberosity `tb`) on its perineal
    face, `length` mm long, tapering."""
    e = tb - sb
    span = torch.sqrt((e * e).sum())
    off = -EY * (r + 1.5) - EX * (0.4 * r)
    p0 = sb + 0.12 * e + off
    u1 = torch.clamp(0.12 + (length - torch.sqrt(((p0 - root) ** 2).sum())) / span, 0.2, 0.92)
    pts = torch.stack([root, p0, sb + (0.12 + 0.5 * (u1 - 0.12)) * e + off, sb + u1 * e + off])
    return F.Tube(pts, torch.stack([r_root, r, r, 0.6 * r]))


def _labia(ctx: VolumeContext, lay: SimpleNamespace, cl: SimpleNamespace) -> SimpleNamespace:
    """The left labium majus and minus (local), the vestibular fill between the minora, and the minus' levels along s."""
    g = ctx.get
    sh = lambda k: _other(ctx, "labia_L", k)
    a, mid = lay.a, lay.mid
    gap = g("labia.cleft_gap")
    t = g("labia.minora_thickness") * (1 + sh("minora_engorge") * a)
    full = g("dial.labia_majora_fullness")
    K = 18
    u = torch.linspace(0.0, 1.0, K, dtype=DT)

    # majora: from the anterior commissure on the mons to the posterior commissure just behind the fourchette
    Lmaj = g("labia.majora_length")
    s_pc = lay.s_four + sh("commissure_back")
    s_ac = s_pc - Lmaj

    def majus(s: Tensor):
        v = torch.clamp((s - s_ac) / Lmaj, 0.0, 1.0)
        prof = 0.2 + 0.8 * torch.clamp(torch.sin(math.pi * v), min=0.0) ** 0.7
        rx = g("labia.majora_width") * full * prof ** 0.5
        rn = g("labia.majora_height") * full * prof * (1 - sh("majora_flatten") * a)
        return rx, rn, 0.3 * rn

    s_maj = s_ac + u * Lmaj
    P, n, _ = mid.at(s_maj)
    rx, rn, nc = majus(s_maj)
    xc = gap / 2 + rx + sh("majora_part") * a
    majus_raw = F.Tube(P + EX * xc[:, None] + n * nc[:, None], rx, rn, up=EX)

    # minora: base flanking the vestibule, free edge near the midline; the protrusion class sets how far that edge reaches
    # past the majora's outer level (the base sinks into the floor when the fold is wider than that needs)
    Lm = g("dial.labia_minora_length")
    Wm = g("dial.labia_minora_width") * (1 + sh("minora_widen") * a)
    s_m0 = sh("minora_start")
    protrusion = _piecewise(g("dial.labia_minora_protrusion"), [0.0, 1.0, 2.0, 3.0], sh("protrusion_mm"))

    def minus(s: Tensor):
        v = torch.clamp((s - s_m0) / Lm, 0.0, 1.0)
        prof = 0.15 + 0.85 * torch.clamp(torch.sin(math.pi * v), min=0.0) ** 0.5
        W = Wm * prof
        xb = lay.vest_half(s)
        xf = gap / 2 + t / 2 + 0.0 * s
        _, rn_, nc_ = majus(s)
        dx = xb - xf
        h = torch.sqrt(torch.clamp(W * W - dx * dx, min=1.0))
        nb = torch.clamp(nc_ + rn_ + protrusion * prof - h, max=-0.5)
        return xb, xf, nb, nb + h

    s_min = s_m0 + u * Lm
    Pm, nm, _ = mid.at(s_min)
    xb, xf, nb, nf = minus(s_min)
    centre = Pm + EX * (0.5 * (xb + xf))[:, None] + nm * (0.5 * (nb + nf))[:, None]
    hint = EX * (xf - xb)[:, None] + nm * (nf - nb)[:, None]
    width = torch.sqrt((xf - xb) ** 2 + (nf - nb) ** 2)
    minus_raw = F.Tube(centre, width / 2, (t / 2).expand(K), up=hint, power=3.0)
    minus_node = _clip_medial(F.Subtract(minus_raw, F.Offset(cl.glans, cl.gap)), gap / 2)

    depth = g("vestibule.depth")

    def fill(s0: Tensor, s1: Tensor, k: int = 14) -> F.Node:
        """The space between the minora (and under their free edges) from s0 to s1, reaching `depth` into the floor."""
        s = s0 + torch.linspace(0.0, 1.0, k, dtype=DT) * (s1 - s0)
        Pf, nf_, _ = mid.at(s)
        xb_, _, _, top = minus(s)
        return F.Tube(Pf - nf_ * depth, xb_ + t / 2, torch.clamp(top + depth, min=1.0), up=EX, cap=0.3)

    space = fill(_t(s_m0), s_m0 + Lm)
    carve = F.Union([F.Offset(minus_node, gap), F.Offset(space, gap)])
    majus_node = _clip_medial(F.Subtract(majus_raw, carve), gap / 2)
    # the genitocrural fold lies along each majus' outer edge: from there the surface is the medial thigh
    fold_x = xc + rx
    return SimpleNamespace(majus=majus_node, minus=minus_node, fold_x=fold_x, fill=fill, gap=gap, depth=depth,
                           s_ac=s_ac, s_pc=s_pc, s_m0=s_m0, s_m1=s_m0 + Lm, protrusion=protrusion)


# ---------------------------------------------------------------------------------------------------------------- the canal


def _canal(ctx: VolumeContext, lay: SimpleNamespace) -> SimpleNamespace:
    """The vaginal lumen (the carve: the collapsed or opened tube with its horns, the cervix kept out, the external os in),
    the raw lumen the wall and the hymen follow, the wall, the cervix and the station facts (local)."""
    g = ctx.get
    sh = lambda k: _other(ctx, "vagina", k)
    a, mid = lay.a, lay.mid
    I, _, _ = (v[0] for v in mid.at(lay.s_intro.reshape(1)))
    alpha, bend = g("vagina.axis_deg"), g("vagina.bend_deg")
    post = g("dial.canal_length")
    ant = post * g("vagina.anterior_len") / g("vagina.posterior_len")
    length = 0.5 * (ant + post) + a * g("vagina.aroused_len")
    K = 26
    f = torch.linspace(0.0, 1.0, K, dtype=DT)
    elev = (alpha - bend * _smooth(0.4, 1.0, f)) * DEG
    z0 = torch.zeros_like(f)
    d = torch.stack([z0, torch.sin(elev), -torch.cos(elev)], -1)  # up and back toward the sacrum
    A = torch.stack([z0, torch.cos(elev), torch.sin(elev)], -1)  # the section's anterior
    seg = length / (K - 1)
    P = I + torch.cat([torch.zeros(1, 3, dtype=DT), torch.cumsum(0.5 * (d[1:] + d[:-1]) * seg, 0)])

    fs = sh("fractions")
    widths = torch.stack([g(f"vagina.station_{i}") for i in range(1, 6)])
    W = math.pi * lay.r1 * widths / widths[0] * (1 + a * (sh("aroused_width") - 1))  # station 1 = the introitus dial
    rest = W / math.pi
    stretch = torch.minimum(g("dial.canal_stretch"), g("vagina.stretch_limit"))
    o = _smooth(1.0, 1.25, stretch)
    slit = sh("slit")
    lat_s = W / 2 * (1 - o) + rest * stretch * o
    ap_s = slit * (1 - o) + rest * stretch * o
    horns = sh("horns")
    lat, ap = _piecewise(f, fs, lat_s), _piecewise(f, fs, ap_s)
    h_off, h_ap = _piecewise(f, fs, horns[:, 0]) * (1 - o), _piecewise(f, fs, horns[:, 1]) * (1 - o) + slit * o
    h_lat = torch.full_like(f, 1.2)

    # the opening reaches out through the floor so the carve breaks the skin there
    out = sh("open_mm")
    Pe = torch.cat([(I - d[0] * out)[None], P])
    ext = lambda v: torch.cat([v[:1], v])
    Ae = ext(A)
    centre = F.Tube(Pe, ext(lat), ext(ap), up=EX, cap=0.6)
    side = (ext(lat) - ext(h_lat))[:, None] * EX + ext(h_off)[:, None] * Ae
    horn_l = F.Tube(Pe + side, ext(h_lat), ext(h_ap), up=EX, cap=0.6)
    horn_r = F.Tube(Pe + side * torch.tensor([-1.0, 1.0, 1.0], dtype=DT), ext(h_lat), ext(h_ap), up=EX, cap=0.6)
    raw = F.Union([centre, horn_l, horn_r], k=0.4)

    # the cervix closes the vault from its anterior wall; arousal lifts it (the uterus elevates)
    rc = g("vagina.cervix_diameter") / 2
    d_end, A_end, top = d[-1], A[-1], P[-1]
    dc = _unit(-0.8 * A_end - 0.6 * d_end)
    c_in = top - d_end * (0.6 * rc) + A_end * (0.5 * rc) + d_end * (a * g("vagina.uterus_lift"))
    cervix = F.RoundCone(c_in - dc * g("vagina.cervix_length"), c_in, rc, 0.85 * rc)
    os_ = F.Sphere(c_in + dc * (0.85 * rc), 2.0)
    lumen = F.Union([F.Subtract(raw, cervix), os_])

    menopause = sh("menopause_age")
    wt = (g("vagina.wall_mm") + (g("vagina.wall_post_mm") - g("vagina.wall_mm")) * _smooth(menopause[0], menopause[1], g("age")))
    wt = wt / stretch  # the wall thins at constant volume as the lumen opens
    wall = F.Intersect([F.Subtract(F.Offset(raw, wt), raw), _Floor(mid)])
    idx = torch.round(fs * (K - 1)).long()
    return SimpleNamespace(lumen=lumen, raw=raw, wall=wall, cervix=cervix, axis=P, opening=I - d[0] * out, introitus=I,
                           d0=d[0], A0=A[0], stations=P[idx], widths=W, rest=rest, lateral=lat_s, ap=ap_s, stretch=stretch,
                           length=length, anterior=ant + a * g("vagina.aroused_len"), posterior=post, wall_mm=wt)


# ---------------------------------------------------------------------------------------------------------------- the penis


@lru_cache(maxsize=None)
def section_perimeter(cx: float, cy: float, rc: float, sy: float, rs: float, k: float) -> float:
    """The outline perimeter of the shaft's section per unit radius: corpora cavernosa (radius rc at (±cx, cy)) and the
    corpus spongiosum (rs at (0, −sy)) smooth-unioned like field.Union (−k ln Σ exp(−d/k)); boundary found by bisection
    along 720 rays from the centre."""
    c = torch.tensor([[cx, cy], [-cx, cy], [0.0, -sy]], dtype=DT)
    r = torch.tensor([rc, rc, rs], dtype=DT)
    th = torch.linspace(0.0, 2 * math.pi, 721, dtype=DT)[:-1]
    u = torch.stack([torch.cos(th), torch.sin(th)], -1)
    lo, hi = torch.zeros(720, dtype=DT), torch.full((720,), 3.0, dtype=DT)
    for _ in range(60):
        m = 0.5 * (lo + hi)
        d = torch.linalg.norm((m[:, None] * u)[:, None, :] - c[None], dim=-1) - r[None]
        inside = -k * torch.logsumexp(-d / k, dim=1) < 0
        lo, hi = torch.where(inside, m, lo), torch.where(inside, hi, m)
    pts = (0.5 * (lo + hi))[:, None] * u
    return float(torch.linalg.norm(torch.roll(pts, -1, 0) - pts, dim=1).sum())


def _girth_at(node: F.Node, P: Tensor, k: int, reach: Tensor) -> Tensor:
    """The perimeter of a tube-like field's section through centreline point P[k], perpendicular to the centreline there:
    360 rays from P[k], each boundary found by bisection."""
    t = _unit(P[k + 1] - P[k - 1])
    a = _unit(torch.linalg.cross(t, EX, dim=-1))
    b = torch.linalg.cross(t, a, dim=-1)
    th = torch.linspace(0.0, 2 * math.pi, 361, dtype=DT)[:-1]
    u = torch.cos(th)[:, None] * a + torch.sin(th)[:, None] * b
    lo, hi = torch.zeros(360, dtype=DT), torch.full((360,), float(reach), dtype=DT)
    with torch.no_grad():
        for _ in range(40):
            m = 0.5 * (lo + hi)
            inside = F.evaluate(node, P[k] + m[:, None] * u) < 0
            lo, hi = torch.where(inside, m, lo), torch.where(inside, hi, m)
    ring = P[k] + (0.5 * (lo + hi))[:, None] * u
    return torch.linalg.norm(torch.roll(ring, -1, 0) - ring, dim=1).sum()


def _shaft(ctx: VolumeContext, M: Tensor) -> SimpleNamespace:
    """The pendulous shaft (local): centreline from inside the penopubic junction to the glans base, its section frame
    (lateral, dorsal), radius, length and girth; and the deep root (crura and bulb)."""
    g = ctx.get
    sh = lambda k: _other(ctx, "penis", k)
    e = g("dial.erection")
    L = g("dial.penis_length") * (1 + (g("penis.length_ratio") - 1) * e)
    C = g("dial.penis_girth") * (1 + (g("penis.girth_ratio") - 1) * e)
    cav, spo, blend = sh("cavernosa"), sh("spongiosum"), sh("blend")
    kappa = section_perimeter(float(cav[0]), float(cav[1]), float(cav[2]), float(spo[0]), float(spo[1]), float(blend))
    R = C / kappa
    Lg = g("glans.length") * g("dial.glans_size") * (1 + g("glans.erect_growth") * e)
    Ls = L - Lg
    B = _vec(0.0, g("penis.base_y"), g("penis.base_z"))
    down = _down(M)
    fwd = _unit(EZ - (EZ @ down) * down)
    th = g("dial.erection_angle") * DEG
    d_e = torch.stack([0.0 * th, torch.sin(th), torch.cos(th)])
    d_hang = _unit(down + sh("lean") * fwd)
    bd = sh("base_dir")
    d_bf = _unit(bd[0] * fwd + bd[1] * down)
    d_base = _unit(d_bf + (d_e - d_bf) * e)
    d_tip = _unit(d_hang + (d_e - d_hang) * e)
    K = 20
    u = torch.linspace(0.0, 1.0, K, dtype=DT)
    T = _unit(d_base[None] + (d_tip - d_base)[None] * _smooth(0.0, sh("bend_end"), u)[:, None])
    P = B + torch.cat([torch.zeros(1, 3, dtype=DT), torch.cumsum(0.5 * (T[1:] + T[:-1]) * (Ls / (K - 1)), 0)])
    Pe = torch.cat([(B - d_base * sh("inset"))[None], P])
    Te = torch.cat([d_base[None], T])
    D = _unit(torch.linalg.cross(Te, EX.expand_as(Te), dim=-1))  # dorsal: forward when hanging, up when erect
    lat = _unit(torch.linalg.cross(D, Te, dim=-1))

    def corpora(r):
        tubes = [F.Tube(Pe + r * (cav[0] * lat + cav[1] * D), r * cav[2], cap=0.3),
                 F.Tube(Pe + r * (-cav[0] * lat + cav[1] * D), r * cav[2], cap=0.3),
                 F.Tube(Pe - r * spo[0] * D, r * spo[1], cap=0.3)]
        return F.Union(tubes, k=blend * r)

    # the plane section model leaves out the bend, which brings the corpora's blend closer on its inner side: the radius is
    # set once more by the girth the built shaft has at its middle, so the shaft's girth is the dial's
    shaft = corpora(R)
    R = R * C / _girth_at(shaft, P, len(P) // 2, 3.0 * R)  # the middle of the shaft's own centreline
    shaft = corpora(R)

    # the root: back from the junction under the symphysis, the crura along the rami, the bulb in front of the perineal body
    eng = 1 + sh("root_engorge") * e
    hilum = _vec(0.0, g("pelvis.symph_bot_y") - 6.0, g("pelvis.symph_z"))
    sb = _vec(g("pelvis.symphysis_gap") / 2, g("pelvis.symph_bot_y"), g("pelvis.symph_z"))
    tb = _vec(g("pelvis.tuber_x"), g("pelvis.tuber_y"), g("pelvis.tuber_z"))
    rcr = g("penis.crus_width") / 2 * eng
    crus = _crus(sb, tb, hilum, 0.8 * R, g("penis.crura_length"), rcr)
    bl, bw = g("penis.bulb_length"), g("penis.bulb_width") * eng
    bc = _vec(0.0, g("perineal_body.skin_y") + bw / 2 + 4.0, g("perineal_body.cz") + g("perineal_body.length") / 2 + bl / 2 + 2.0)
    bulb = F.Union([F.Ellipsoid(bc, torch.stack([bw / 2, 0.4 * bw, bl / 2])),
                    F.RoundCone(bc + EZ * (bl / 2), hilum, 0.3 * bw, 0.35 * R),
                    F.RoundCone(hilum, Pe[0], 0.8 * R, 0.9 * R)], k=2.0)
    return SimpleNamespace(shaft=shaft, crus=crus, root=bulb, P=P, E=P[-1], T=T[-1], D=D[-1], lat=lat[-1], R=R, L=L, C=C,
                           Lg=Lg, Ls=Ls, B=B, down=down, fwd=fwd, e=e)


def _glans(ctx: VolumeContext, S: SimpleNamespace) -> SimpleNamespace:
    """The glans on the shaft's end (local): neck, corona, domed tip, the frenulum ventrally; the meatus slit; and its radial
    profile r(u) along the axis (u from the corona)."""
    g = ctx.get
    R, Lg, E, T, D, lat = S.R, S.Lg, S.E, S.T, S.D, S.lat
    r_cor = R * (1 + (g("glans.flare") - 1) * g("dial.glans_size"))
    tip = torch.minimum(g("glans.tip_radius"), 0.4 * r_cor)
    p = float(_other(ctx, "glans", "profile_power"))

    def profile(u: Tensor) -> Tensor:
        """Glans radius at u (0 at the corona): the dome from the corona down to the tip radius at `Lg − tip`, the tip's
        round cap to Lg, the neck behind the corona."""
        v = torch.clamp(u / (Lg - tip), 0.0, 1.0)
        dome = tip + (r_cor - tip) * torch.clamp(1 - v ** p, min=1e-9) ** (1 / p)
        cap = torch.sqrt(torch.clamp(tip ** 2 - (u - (Lg - tip)) ** 2, min=0.0))
        r = torch.where(u <= Lg - tip, dome, cap)
        return torch.where(u < 0, torch.where(u < -1.0, 0.82 * R + 0.0 * u, 0.97 * r_cor + 0.0 * u), r)

    u = torch.cat([torch.tensor([-2.5, -0.8], dtype=DT), torch.linspace(0.0, 1.0, 10, dtype=DT) * (Lg - tip)])
    body = F.Tube(E + T * u[:, None], profile(u), up=lat, cap=1.0)
    rim = F.Torus(E + T * 0.4, r_cor - 0.7, 0.9, rot=torch.stack([lat, T, D], 1))
    rise = g("glans.frenulum_rise")
    uf = torch.cat([torch.linspace(-3.0, 0.0, 3, dtype=DT), torch.linspace(0.2, 0.6, 3, dtype=DT) * Lg])
    fren = F.Tube(E + T * uf[:, None] - D * (profile(uf) - 0.3)[:, None], 0.6, rise + 0.3, up=lat, cap=0.5)
    glans = F.Union([body, rim, fren], k=0.4)
    meatus = F.Ellipsoid(E + T * (Lg - 0.5), torch.stack([_t(0.6), g("glans.meatus_length") / 2, _t(2.5)]),
                         R=torch.stack([lat, D, T], 1))
    return SimpleNamespace(node=glans, meatus=meatus, profile=profile, r_cor=r_cor, tip=E + T * Lg)


def _foreskin(ctx: VolumeContext, S: SimpleNamespace, G: SimpleNamespace) -> SimpleNamespace:
    """The foreskin (local) by coverage state, erection retracting it one class per half erection: a sleeve from behind
    the sulcus to the coverage end, hollow and open beyond it, never within `gap` of the glans; retracted folds bunch in a
    ring behind the sulcus."""
    g = ctx.get
    R, Lg, E, T, lat = S.R, S.Lg, S.E, S.T, S.lat
    gap, th = g("foreskin.gap"), g("foreskin.thickness")
    cover = torch.clamp(g("dial.foreskin") - 2.0 * S.e, 0.0, 3.0)
    u_end = _piecewise(cover, [0.0, 1.0, 2.0, 3.0], torch.stack([_t(-4.0), _t(1.5), 0.5 * Lg, Lg + g("foreskin.overhang")]))
    u0 = -8.0
    us = u0 + torch.linspace(0.0, 1.0, 10, dtype=DT) * (u_end - u0)
    back = (R - 0.3) + (G.r_cor + gap - (R - 0.3)) * torch.clamp((us - u0) / 7.0, 0.0, 1.0)
    front = torch.maximum(torch.where(us < 0, G.r_cor + 0.0 * us, G.profile(us)) + gap, g("foreskin.opening_radius") + 0.0 * us)
    inner = torch.where(us <= -1.0, back, front)
    sleeve = F.Tube(E + T * us[:, None], inner + th, up=lat, cap=0.3)
    ui = torch.cat([us, (u_end + 4.0).reshape(1)])
    hollow = F.Tube(E + T * ui[:, None], torch.cat([inner, inner[-1:]]), up=lat, cap=0.3)
    bunch = F.Torus(E + T * -7.0, R + 0.4, th * (0.4 + 0.9 * (1 - torch.clamp(cover, 0.0, 1.0))), rot=torch.stack([lat, T, S.D], 1))
    node = F.Subtract(F.Union([F.Subtract(sleeve, hollow), bunch], k=0.4), F.Offset(G.node, gap))
    return SimpleNamespace(node=node, cover=cover, u_end=u_end, gap=gap)


def _male(ctx: VolumeContext, M: Tensor) -> tuple[SimpleNamespace, SimpleNamespace, SimpleNamespace]:
    S = _shaft(ctx, M)
    G = _glans(ctx, S)
    return S, G, _foreskin(ctx, S, G)


def _testis_radii(volume_ml: Tensor, axes: Tensor) -> Tensor:
    """Half axes (lateral, long, AP) of an ellipsoid of `volume_ml` with the proportions `axes` (long, lateral, AP)."""
    half = torch.stack([axes[1], axes[0], axes[2]]) / 2
    scale = (3.0 * volume_ml * 1000.0 / (4.0 * math.pi * half.prod())) ** (1.0 / 3.0)
    return half * scale


# ---------------------------------------------------------------------------------------------------------------- generators


@generator("perineal_body")
def perineal_body(ctx: VolumeContext) -> list[Volume]:
    """The perineal body: an ellipsoid of the measured length, height and width at the layout centre; its mechanics and the
    levator's go to meta for the simulation layer. Built with `nsfw` on or off."""
    if ctx.record.get("sex", "both") not in ("both", ctx.res.sex):
        return []
    M = _pelvis(ctx)
    c = _vec(0.0, ctx.dim("cy"), ctx.dim("cz"))
    node = F.Ellipsoid(c, torch.stack([ctx.dim("width") / 2, ctx.dim("height") / 2, ctx.dim("length") / 2]))
    mech = {k: float(ctx.dim(k)) for k in ("modulus_mpa", "tactile_kpa", "levator_modulus_mpa", "levator_stretch_limit",
                                           "iliococcygeus_mm")}
    return [_vol(ctx, M, node, ctx.id, centre=_w(M, c), mechanics=mech,
                 hiatus_mm={"ap": float(ctx.dim("hiatus_ap")), "transverse": float(ctx.dim("hiatus_t"))})]


@generator("anus")
def anus(ctx: VolumeContext) -> list[Volume]:
    """The anal canal: the lumen carve from the verge up and forward along the canal's length (a collapsed AP slit at rest,
    round at r × `dial.anal_stretch` clamped to the strain limit), radial folds carved at the verge that flatten as it
    opens, and the wall (internal + external sphincter thickness, thinning as it stretches) as the canal_wall layer."""
    if not _shown(ctx):
        return []
    M = _pelvis(ctx)
    tilt = ctx.dim("tilt_deg") * DEG
    V = _vec(0.0, ctx.dim("verge_y"), ctx.dim("verge_z"))
    d = torch.stack([0.0 * tilt, torch.cos(tilt), torch.sin(tilt)])
    A = torch.stack([0.0 * tilt, -torch.sin(tilt), torch.cos(tilt)])
    L, r = ctx.dim("length"), ctx.dim("rest_radius")
    stretch = torch.minimum(ctx.get("dial.anal_stretch"), ctx.dim("stretch_limit"))
    o = _smooth(1.0, 1.25, stretch)
    slit = ctx.param("slit")
    rx = slit * (1 - o) + r * stretch * o
    ry = (math.pi * r / 2) * (1 - o) + r * stretch * o
    out = ctx.param("open_mm")
    pts = torch.stack([V - d * out, V, V + d * (L / 2), V + d * L])
    lumen = F.Tube(pts, rx, ry, up=EX, cap=0.5)
    verge_flare = F.Tube(
        torch.stack([V - d * 20.0, V - d * out, V + d * 1.0]),
        torch.stack([rx + 4.5, rx + 1.5, rx]),
        torch.stack([ry + 6.0, ry + 2.0, ry]),
        up=EX, cap=0.5,
    )
    n = int(round(float(ctx.param("folds"))))
    fl, fr = ctx.param("fold_length"), ctx.param("fold_width") / 2 * (1 - o) + 0.05
    folds = []
    for i in range(n):
        ang = 2 * math.pi * i / n
        e = math.cos(ang) * EX + math.sin(ang) * A
        a0 = V + e * (torch.minimum(rx, ry) + 1.0)
        folds.append(F.RoundCone(a0, a0 + e * fl, fr, 0.4 * fr))
    carve = F.Union([lumen, verge_flare, *folds])
    wt = (ctx.dim("ias_mm") + ctx.dim("eas_mm")) / stretch
    wall = F.Intersect([F.Subtract(F.Offset(lumen, wt), lumen), F.HalfSpace(-d, -(d @ V))])
    meta = {"verge": _w(M, V), "top": _w(M, V + d * L), "length_mm": L, "rest_radius": r, "stretch": stretch,
            "stretch_limit": ctx.dim("stretch_limit"), "carve_k": float(ctx.param("carve_k")),
            "pressures_mmhg": {"rest": float(ctx.dim("rest_mmhg")), "squeeze": float(ctx.dim("squeeze_mmhg"))},
            "compliance_ml_per_mmhg": float(ctx.dim("compliance"))}
    return [_vol(ctx, M, carve, ctx.id, tags=("carve",), **meta),
            _vol(ctx, M, wall, "anal_wall", tags=("canal_wall", "sphincter"), wall_mm=wt)]


def _pad(ctx: VolumeContext, fullness) -> list[Volume]:
    """A fat pad on the front of the symphysis: a lens whose depth is `thickness` × `fullness`."""
    M = _pelvis(ctx)
    g = ctx.get
    az = g("pelvis.asis_z")
    t = ctx.dim("thickness") * fullness
    c = _vec(0.0, g("pelvis.symph_top_y") - 5.0, az)
    node = F.Intersect([F.Ellipsoid(c, torch.stack([ctx.dim("half_width"), ctx.dim("half_height"), t])),
                        F.HalfSpace(-EZ, -(az - 2.0))])
    return [_vol(ctx, M, node, ctx.id, thickness_mm=t, density=0.92)]


@generator("mons")
def mons(ctx: VolumeContext) -> list[Volume]:
    """The mons pubis: a lens of fat on the front of the symphysis, its thickness × `dial.mons_fullness` × the BMI depot
    (`mons.depot_mm` over `depot_ref`: 5-10 mm below BMI 20 to 25 mm at BMI 30 and over, UNVERIFIED). The pad lies under the
    fat layer, so the mons contour is the fat layer over it and blends into the abdominal wall above and the inguinal
    folds either side."""
    if not _shown(ctx):
        return []
    return _pad(ctx, ctx.get("dial.mons_fullness") * ctx.get("mons.depot_mm") / ctx.param("depot_ref"))


@generator("pubic_fat")
def pubic_fat(ctx: VolumeContext) -> list[Volume]:
    """The male suprapubic fat pad on the front of the symphysis."""
    if not _shown(ctx):
        return []
    return _pad(ctx, 1.0)


@generator("labia")
def labia(ctx: VolumeContext) -> list[Volume]:
    """One side's labium majus and minus (the left authored, the right mirrored); lengths, width and protrusion class from
    the dials, arousal widening the minora and parting the majora."""
    if not _shown(ctx):
        return []
    M = _pelvis(ctx)
    lay = _vulva(ctx)
    cl = _clitoris(ctx, lay)
    lb = _labia(ctx, lay, cl)
    side = ctx.side
    s = torch.linspace(0.0, 1.0, 12, dtype=DT) * (lb.s_pc - lb.s_ac) + lb.s_ac
    meta = {"cleft_gap": lb.gap, "midline": _w(M, lay.mid.at(s)[0]), "protrusion_mm": lb.protrusion,
            "genitocrural_x": lb.fold_x,
            "majora_length": ctx.dim("majora_length"), "minora_span": (float(lb.s_m0), float(lb.s_m1))}
    return [_vol(ctx, M, _sided(lb.majus, side), f"labia_majora_{side}", side=side,
                 skin=F.Transform(M, _sided(lb.majus, side)), **meta),
            _vol(ctx, M, _sided(lb.minus, side), f"labia_minora_{side}", side=side,
                 skin=F.Transform(M, _sided(lb.minus, side)), **meta)]


@generator("clitoris")
def clitoris(ctx: VolumeContext) -> list[Volume]:
    """Glans and hood (surface), body, crura and vestibular bulbs (deep); arousal engorges them."""
    if not _shown(ctx):
        return []
    M = _pelvis(ctx)
    lay = _vulva(ctx)
    cl = _clitoris(ctx, lay)
    m = lay.mid
    meta = {"glans": _w(M, cl.Cg), "glans_length": cl.Lg, "glans_width": cl.Wg, "glans_to_anus_mm": m.length,
            "glans_to_meatus_mm": lay.s_meatus, "glans_to_introitus_mm": lay.s_intro,
            "perineum_mm": m.length - ctx.get("anus.rest_radius") - lay.s_four}
    out = [_vol(ctx, M, cl.glans, "clitoral_glans", tags=("surface",), **meta),
           _vol(ctx, M, cl.hood, "clitoral_hood", tags=("surface",)),
           _vol(ctx, M, cl.body, "clitoral_body", tags=("erectile",))]
    for side in ("L", "R"):
        out.append(_vol(ctx, M, _sided(cl.crus, side), f"clitoral_crus_{side}", tags=("erectile",), side=side))
        out.append(_vol(ctx, M, _sided(cl.bulb, side), f"vestibular_bulb_{side}", tags=("erectile",), side=side))
    return out


@generator("vestibule")
def vestibule(ctx: VolumeContext) -> list[Volume]:
    """The vestibule: the space between the minora from the meatus to the fourchette, `depth` into the floor; the minora,
    the glans and the hood are never carved."""
    if not _shown(ctx):
        return []
    M = _pelvis(ctx)
    lay = _vulva(ctx)
    cl = _clitoris(ctx, lay)
    lb = _labia(ctx, lay, cl)
    s_cleft = torch.linspace(0.0, 1.0, 18, dtype=DT) * (lb.s_pc - lb.s_ac) + lb.s_ac
    Pc, nc, _ = lay.mid.at(s_cleft)
    outer_clear = 24.0
    cleft_bed = F.Tube(Pc + nc * (0.5 * outer_clear - 0.5), lb.fold_x * 0.92,
                       torch.full_like(s_cleft, 0.5 * outer_clear + 0.5), up=EX, cap=0.4)
    vest_inner = F.Intersect([lb.fill(lay.s_meatus - 4.0, lay.s_four + 1.0), _Floor(lay.mid, -lb.depth, -1.0)])
    space = F.Union([
        vest_inner,
        F.Intersect([cleft_bed, _Floor(lay.mid, 0.0, -1.0)]),
    ])
    keep = F.Union([F.Offset(lb.majus, 0.2), F.Offset(F.Mirror(lb.majus), 0.2),
                    F.Offset(lb.minus, 0.3), F.Offset(F.Mirror(lb.minus), 0.3),
                    F.Offset(cl.glans, cl.gap), F.Offset(cl.hood, cl.gap)])
    return [_vol(ctx, M, F.Subtract(space, keep), ctx.id, tags=("carve",), carve_k=float(ctx.param("carve_k")),
                 skin=F.Transform(M, F.Subtract(vest_inner, keep)))]


@generator("urethral_meatus")
def urethral_meatus(ctx: VolumeContext) -> list[Volume]:
    """The female urethral meatus: a small slit dimple on the vestibule floor at the measured distance from the glans."""
    if not _shown(ctx):
        return []
    M = _pelvis(ctx)
    lay = _vulva(ctx)
    P, n, T = (v[0] for v in lay.mid.at(lay.s_meatus.reshape(1)))
    depth = ctx.dim("depth")
    node = F.Ellipsoid(P - n * (depth / 2 - 0.6), torch.stack([ctx.dim("width") / 2, ctx.dim("slit") / 2, depth / 2]),
                       R=torch.stack([EX, T, n], 1))
    return [_vol(ctx, M, node, ctx.id, tags=("carve",), at=_w(M, P), carve_k=float(ctx.param("carve_k")))]


@generator("hymenal_ring")
def hymenal_ring(ctx: VolumeContext) -> list[Volume]:
    """The hymen: a thin fold ring just inside the introitus around the canal's axis, trimmed by the lumen (a stretched
    canal leaves only its remnants)."""
    if not _shown(ctx):
        return []
    M = _pelvis(ctx)
    lay = _vulva(ctx)
    cn = _canal(ctx, lay)
    width = ctx.dim("width")
    ring = F.Torus(cn.introitus + cn.d0 * ctx.dim("depth"), lay.r1 * ctx.dim("orifice_ratio") + width / 2,
                   ctx.dim("thickness") / 2, rot=torch.stack([EX, cn.d0, cn.A0], 1))
    return [_vol(ctx, M, F.Subtract(ring, cn.raw), ctx.id, tags=("surface",))]


@generator("canal")
def canal(ctx: VolumeContext) -> list[Volume]:
    """The vaginal canal: the lumen carve (opening through the floor at the introitus), its wall layer and the cervix; the
    station widths, rest radii, current section, stretch and lengths go to meta, with arousal as the wetness factor
    (lubrication volume and rate are [U])."""
    if not _shown(ctx):
        return []
    M = _pelvis(ctx)
    lay = _vulva(ctx)
    cn = _canal(ctx, lay)
    meta = {"stations": _w(M, cn.stations), "widths": cn.widths, "rest_radius": cn.rest, "lateral": cn.lateral, "ap": cn.ap,
            "stretch": cn.stretch, "stretch_limit": ctx.dim("stretch_limit"), "axis": _w(M, cn.axis), "axis_mm": cn.length,
            "anterior_mm": cn.anterior, "posterior_mm": cn.posterior, "opening": _w(M, cn.opening),
            "introitus": _w(M, cn.introitus), "wetness": float(lay.a), "carve_k": float(ctx.param("carve_k")),
            "mechanics": {"modulus_mpa": float(ctx.dim("modulus_mpa")), "tensile_mpa": float(ctx.dim("tensile_mpa"))}}
    return [_vol(ctx, M, cn.lumen, ctx.id, tags=("carve",), **meta),
            _vol(ctx, M, cn.wall, "vaginal_wall", tags=("canal_wall",), wall_mm=cn.wall_mm),
            _vol(ctx, M, cn.cervix, "cervix", tags=("cervix",))]


@generator("penis")
def penis(ctx: VolumeContext) -> list[Volume]:
    """The penis: the pendulous shaft (surface) flaccid or erect by `dial.erection` (length, girth, angle from the dials and
    the Veale ratios), its root, crura and bulb (deep) and the suspensory ligament to the symphysis."""
    if not _shown(ctx):
        return []
    M = _pelvis(ctx)
    S = _shaft(ctx, M)
    meta = {"base": _w(M, S.B), "centreline": _w(M, S.P), "length_mm": S.L, "shaft_mm": S.Ls, "girth_mm": S.C, "radius": S.R,
            "erection": S.e, "volume_ratio_ref": float(ctx.dim("volume_ratio")),
            "mechanics": {k: float(ctx.dim(k)) for k in ("tunica_mpa", "cavernosum_mpa")},
            "tunica_mm": ctx.dim("tunica_flaccid_mm") + (ctx.dim("tunica_erect_mm") - ctx.dim("tunica_flaccid_mm")) * S.e,
            "icp_mmhg": ctx.dim("icp_flaccid") + (ctx.dim("icp_erect") - ctx.dim("icp_flaccid")) * S.e}
    out = [_vol(ctx, M, S.shaft, ctx.id, tags=("surface", "erectile"), **meta),
           _vol(ctx, M, S.root, "penile_root", tags=("erectile",))]
    for side in ("L", "R"):
        out.append(_vol(ctx, M, _sided(S.crus, side), f"penile_crus_{side}", tags=("erectile",), side=side))
    # the suspensory ligament: a midline band from the front of the symphysis to the dorsum of the root
    g = ctx.get
    sym = _vec(0.0, g("pelvis.symph_bot_y") + ctx.param("lig_up"), g("pelvis.symph_z") + g("pelvis.symphysis_depth") / 2)
    pts = torch.stack([sym, 0.5 * (sym + S.B), S.B])
    lig = F.Tube(pts, (ctx.param("lig_width") / 2).expand(3), (ctx.param("lig_thickness") / 2).expand(3), up=EY)
    out.append(_vol(ctx, M, lig, "suspensory_ligament", tags=("ligament",), from_symphysis=_w(M, sym), to_root=_w(M, S.B)))
    return out


@generator("glans")
def glans(ctx: VolumeContext) -> list[Volume]:
    """The glans penis (surface) with the meatus slit carved."""
    if not _shown(ctx):
        return []
    M = _pelvis(ctx)
    S = _shaft(ctx, M)
    G = _glans(ctx, S)
    return [_vol(ctx, M, G.node, ctx.id, tags=("surface",), tip=_w(M, G.tip), corona_radius=G.r_cor, length_mm=S.Lg,
                 axis=_w(M, S.E) - _w(M, S.E - S.T)),
            _vol(ctx, M, G.meatus, "penile_meatus", tags=("carve",), carve_k=float(ctx.param("carve_k")))]


@generator("foreskin")
def foreskin(ctx: VolumeContext) -> list[Volume]:
    """The foreskin (surface) by `dial.foreskin` coverage, retracted by erection."""
    if not _shown(ctx):
        return []
    M = _pelvis(ctx)
    S, G, P = _male(ctx, M)
    return [_vol(ctx, M, P.node, ctx.id, tags=("surface",), coverage=P.cover, end_mm=P.u_end, gap_mm=P.gap)]


@generator("scrotum")
def scrotum(ctx: VolumeContext) -> list[Volume]:
    """The scrotum (surface) with its raphe and the two testes (ellipsoids of the dial's ultrasound volume, left and right
    in the measured proportion) hanging by gravity; `dial.retraction` (and half the erection) lifts them; the flaccid
    shaft keeps them behind it; the sac is carved `penis_gap` off the penis."""
    if not _shown(ctx):
        return []
    M = _pelvis(ctx)
    g = ctx.get
    S, G, P = _male(ctx, M)
    down = S.down
    lat = _unit(EX - (EX @ down) * down)
    fwd = _unit(torch.linalg.cross(down, lat, dim=-1))
    Rm = torch.stack([lat, -down, fwd], 1)
    lift = torch.clamp(g("dial.retraction") + ctx.param("erection_lift") * S.e, 0.0, 1.0)
    mean = 0.5 * (ctx.dim("testis_L") + ctx.dim("testis_R"))
    axes = ctx.param("testis_axes")
    jp = _vec(0.0, g("perineal_body.skin_y"), g("anus.verge_z") + ctx.dim("posterior_junction"))
    ja = S.B + down * (S.R + 2.0) - fwd * (S.R + 4.0)
    N = 0.5 * (jp + ja)
    hang = ctx.dim("hang") * (1 - ctx.param("lift") * lift)
    clear = ctx.dim("clearance") * g("dial.scrotum_volume") + ctx.dim("wall")
    gap = ctx.param("penis_gap")
    h_shaft = (S.P - S.B) @ down
    testes, envelopes, cords, volumes, centres = {}, [], [], {}, {}
    for side, sx in (("L", 1.0), ("R", -1.0)):
        V = g("dial.testis_volume") * ctx.dim(f"testis_{side}") / mean
        r = _testis_radii(V, axes)
        drop = ctx.dim("left_drop") * (1 - lift) if side == "L" else 0.0
        c = N + down * (hang + drop) + lat * (sx * (r[0] + ctx.param("septum") / 2))
        # behind the hanging shaft at the testis' level (the constraint fades with erection)
        k = torch.argmin(((c - S.B) @ down - h_shaft).abs().detach())
        f_max = (S.P[k] - S.B) @ fwd - (1.05 * S.R + gap + clear + r[2])
        c = c + fwd * (torch.clamp(f_max - (c - S.B) @ fwd, max=0.0) * (1 - S.e))
        testes[side] = F.Ellipsoid(c, r, R=Rm)
        envelopes.append(F.Ellipsoid(c, r + clear, R=Rm))
        cords.append(F.RoundCone(N, c, 0.8 * ctx.param("neck_radius"), 0.8 * r[0]))
        volumes[side] = 4.0 / 3.0 * math.pi * r.prod() / 1000.0
        centres[side] = c
    sac = F.Union([*envelopes, F.Capsule(jp, ja, ctx.param("neck_radius")), *cords], k=ctx.param("blend"))
    # the raphe: a low ridge on the sac's midline, from the posterior junction under the sac to the penis
    phi = torch.linspace(10.0, 170.0, 13, dtype=DT) * DEG
    dirs = -torch.cos(phi)[:, None] * fwd + torch.sin(phi)[:, None] * down
    origin = (N + down * (0.8 * hang)).expand(13, 3)
    rim = surface_on_rays(sac, origin, dirs, reach=160.0)
    raphe = F.Tube(rim - dirs * 0.5, 0.6, 0.9, up=lat, cap=0.5)
    penis_all = F.Union([S.shaft, G.node, P.node])
    node = F.Subtract(F.Union([sac, raphe], k=0.3), F.Offset(penis_all, gap))
    meta = {"testis_ml": {k: v for k, v in volumes.items()}, "retraction": lift, "hang_mm": hang, "raphe": _w(M, rim)}
    out = [_vol(ctx, M, node, ctx.id, tags=("surface",), **meta)]
    for side in ("L", "R"):
        out.append(_vol(ctx, M, testes[side], f"testis_{side}", tags=("testis",), side=side, volume_ml=volumes[side],
                        centre=_w(M, centres[side]), density=1.04))
    return out


@generator("envelope")
def envelope(ctx: VolumeContext) -> list[Volume]:
    """`nsfw` off: a smooth underwear-shaped fill from the mons under the crotch to behind the anus over the same pelvis; a
    man's adds a smooth front pouch sized from the genital dials. Nothing is drawn or carved with it."""
    if ctx.record.get("sex", "both") not in ("both", ctx.res.sex) or bool(ctx.res.dials.get("nsfw", True)):
        return []
    M = _pelvis(ctx)
    g = ctx.get
    q = ctx.param
    ys, cz, vz, az = g("perineal_body.skin_y"), g("perineal_body.cz"), g("anus.verge_z"), g("pelvis.asis_z")
    tf, tc = q("front_thickness"), q("crotch_thickness")
    pts = torch.stack([_vec(0.0, g("pelvis.symph_top_y") - 5.0, az + 0.5 * tf), _vec(0.0, g("pelvis.symph_bot_y") - 6.0, az + 0.3 * tf),
                       _vec(0.0, ys + 0.2 * tc, 0.5 * (cz + az)), _vec(0.0, ys + 0.2 * tc, cz), _vec(0.0, ys + 3.0, vz - 10.0)])
    chw = q("crotch_half_width")
    rx = torch.stack([q("front_half_width"), q("low_half_width"), chw[0], chw[1], chw[2]])
    ry = torch.stack([tf, tf, tc, tc, 0.6 * tc])
    parts = [F.Tube(pts, rx, ry, up=EX, power=2.5)]
    if ctx.res.sex == "M":
        length = g("dial.penis_length") / g("penis.flaccid_length")
        girth = g("dial.penis_girth") / g("penis.flaccid_circ")
        testis = g("dial.testis_volume") / (0.5 * (g("scrotum.testis_L") + g("scrotum.testis_R")))
        size = 0.5 * (length * girth * girth) ** (1.0 / 3.0) + 0.5 * testis ** (1.0 / 3.0)
        pouch = q("pouch") * size
        parts.append(F.Ellipsoid(_vec(0.0, g("pelvis.symph_bot_y") - 0.45 * pouch[1], az + 0.6 * pouch[2]), pouch))
    node = F.Union(parts, k=q("blend"))
    return [_vol(ctx, M, node, ctx.id, blend_k=float(q("blend")))]
