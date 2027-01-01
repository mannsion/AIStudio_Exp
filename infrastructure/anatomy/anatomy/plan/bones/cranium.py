"""Cranium: the vault, the cranial base and the middle-ear ossicles grown from the skull record's craniometric measures
(docs/spec/head.md §1.1–1.2; the `skull` segment's dims, derived points and anchors in plans/human/bones/cranium.json).

Every cranial bone is built in the SKULL frame (origin between the occipital condyles, Frankfurt horizontal level, +Z
anterior, +X left): each hangs on a fixed joint at the skull's origin (the ossicles on the temporal's), so its local frame is
the skull's and a right-side bone is the mirror of the left.

The vault's outer table is an ovoid: eight ellipsoid octants about one centre (C¹ where they meet), whose poles are measured
points: the glabella bulge in front and opisthocranion GOL behind it, euryon at XCB/2, the top through bregma (placed BBH from
basion and FRC from nasion), the bottom through opisthion (FOL behind basion). The shell is the ovoid's outer table thickened
inward (thicker toward the base), cut along the anterior (over the orbits) and middle cranial fossae, and partitioned by the
suture surfaces: the coronal plane through bregma and pterion, the midline, the lambdoid plane through lambda (PAC from
bregma, OCC from opisthion) and both asteria, the squamosal arch through asterion, the sphenosquamosal and sphenoparietal
borders around pterion. Each point of the shell belongs to the first region holding it (occipital, temporals, sphenoid's
greater wings, frontal, parietals), each region inset by half the suture gap, so the plates tile without overlap.

Each bone then adds its own parts from field primitives: the frontal's glabella, nasal part, supraorbital margins, brow
ridges, eminences, orbital roofs and zygomatic processes (orbits carved, left open for the face); the temporal's zygomatic
root and process, glenoid fossa and articular tubercle at `tmj_axis`, external acoustic meatus at porion, tympanic cavity,
mastoid, petrous pyramid, styloid and middle-fossa floor; the occipital's condyles at the frame origin, jugular processes,
basilar part (clivus), protuberance at inion, nuchal lines and the foramen magnum; the sphenoid's body with the sella,
dorsum, lesser wings, greater-wing floors with the foramina ovale and spinosum, and pterygoid plates; the ethmoid's
cribriform and perpendicular plates, crista galli and labyrinths (the medial orbital walls). The ossicles sit in the
tympanic cavity medial to porion.
"""
from __future__ import annotations

from types import SimpleNamespace

import torch

from .. import field as F, frames
from ..schema import PlanError
from . import BoneShape, GenContext, generator

Tensor = torch.Tensor
SKULL = "skull"


def _flip(p: Tensor) -> Tensor:
    return p * torch.tensor([-1.0, 1.0, 1.0], dtype=p.dtype, device=p.device)


class Ovoid(F.Node):
    """Eight ellipsoid octants about one centre: x radius `rx`, y radii `top` / `bottom`, z radii `front` / `back` (the
    octants share their boundary curves, so the surface is C¹). Quilez's bound approximation, exact on the surface."""

    def __init__(self, center, rx, top, bottom, front, back, name: str | None = None):
        self.c, self.rx, self.top, self.bottom, self.front, self.back, self.name = center, rx, top, bottom, front, back, name

    def sdf(self, p, band=F.FAR):
        q = p - F._t(self.c, p)
        ry = torch.where(q[:, 1] > 0, F._t(self.top, p), F._t(self.bottom, p))
        rz = torch.where(q[:, 2] > 0, F._t(self.front, p), F._t(self.back, p))
        r = torch.stack([F._t(self.rx, p).expand_as(ry), ry, rz], -1)
        k0 = F._safe_norm(q / r)
        k1 = F._safe_norm(q / (r * r))
        return k0 * (k0 - 1.0) / k1

    def bounds(self):
        c = F._vec(self.c)
        lo = c - torch.stack([F._vec(self.rx), F._vec(self.bottom), F._vec(self.back)])
        hi = c + torch.stack([F._vec(self.rx), F._vec(self.top), F._vec(self.front)])
        return lo, hi


class Clip(F.Node):
    """`child` limited by region terms: max(child, term(p) for each term), a vault plate cut out of the shell."""

    def __init__(self, child: F.Node, terms, name: str | None = None):
        self.child, self.terms, self.name = child, list(terms), name

    def sdf(self, p, band=F.FAR):
        d = self.child.sdf(p, band)
        for term in self.terms:
            d = torch.maximum(d, term(p))
        return d

    def bounds(self):
        return self.child.bounds()


class _Skull:
    """The skull record's resolved dims and derived points (`skull.<name>`) as attributes in the field dtype; `sp` reads a
    design value from the skull record's `shape` (the vault partition shared by every cranial bone)."""

    def __init__(self, ctx: GenContext):
        self._ctx = ctx

    def __getattr__(self, name: str) -> Tensor:
        if name.startswith("_"):
            raise AttributeError(name)
        return self._ctx.get(f"{SKULL}.{name}")

    def sp(self, name: str) -> Tensor:
        spec = (self._ctx.plan.get("bones", SKULL).get("shape") or {}).get(name)
        if spec is None:
            raise PlanError(f"The skull record has no shape value {name!r}.")
        return self._ctx.value(spec)


def _env_x(k: _Skull, y: Tensor, z: Tensor) -> Tensor:
    """The outer table's lateral (left) x at height y and depth z."""
    B = torch.where(y > k.env_cy, k.env_top, k.env_bottom)
    u = 1 - ((y - k.env_cy) / B) ** 2 - ((z - k.env_cz) / k.env_L) ** 2
    return k.env_A * torch.sqrt(torch.clamp(u, min=1e-4))


def _env_z(k: _Skull, x: Tensor, y: Tensor, front: bool = True) -> Tensor:
    """The outer table's z at (x, y): its front or its back."""
    B = torch.where(y > k.env_cy, k.env_top, k.env_bottom)
    u = 1 - (x / k.env_A) ** 2 - ((y - k.env_cy) / B) ** 2
    dz = k.env_L * torch.sqrt(torch.clamp(u, min=1e-4))
    return k.env_cz + dz if front else k.env_cz - dz


def _cap(ctx: GenContext, k: _Skull, P: Tensor, height: Tensor) -> tuple[F.Node, Tensor]:
    """An eminence: a broad lens `height` proud of the outer table at its point `P`, reaching only into the shell's
    thickness; returns the node and its summit."""
    B = torch.where(P[1] > k.env_cy, k.env_top, k.env_bottom)
    n = torch.stack([P[0] / k.env_A ** 2, (P[1] - k.env_cy) / B ** 2, (P[2] - k.env_cz) / k.env_L ** 2])
    n = n / torch.sqrt((n * n).sum())
    R = 40.0 * k.s
    lens = F.Intersect([F.Sphere(P - n * (R - height), R), F.HalfSpace(-n, -((P * n).sum() - 4.0 * k.s))])
    return lens, P + n * height


def _vault(ctx: GenContext, k: _Skull) -> SimpleNamespace:
    """The shell (outer table, thickness, fossa cuts) and its partition into plates."""
    s = k.s
    T = F._t
    outer = Ovoid(ctx.vec(0.0, k.env_cy, k.env_cz), k.env_A, k.env_top, k.env_bottom, k.env_L, k.env_L)
    t_top, t_base = k.sp("vault_thickness") * s, k.sp("base_thickness") * s
    y_m = k.fh_y - k.sp("middle_floor_drop") * s

    def thickness(p):
        w = torch.clamp((T(k.env_cy, p) - p[:, 1]) / T(k.env_cy - y_m, p), 0.0, 1.0)
        return -(T(t_top, p) + T(t_base - t_top, p) * w)

    shell = F.Subtract(outer, F.Offset(outer, F.Fn(thickness, -float(F._vec(t_top)))))
    H = 1000.0
    y_a = k.fh_y + k.OBH  # the orbital roofs: the anterior fossa's floor
    z_lw = k.se_z + k.sp("lesser_wing_ahead") * s  # anterior / middle fossa border (lesser wings)
    z_pf = k.ba_z + k.sp("posterior_floor_ahead") * s  # middle / posterior fossa border
    x_orb = k.ec_x - k.sp("orbit_wall_inset") * s
    floors = F.Union([F.Box(ctx.vec(0.0, y_a - H, z_lw + H), ctx.vec(x_orb, H, H)),
                      F.Box(ctx.vec(0.0, y_m - H, z_pf + H), ctx.vec(H, H, H))])
    cut = F.Subtract(shell, floors)

    h = 0.5 * k.sp("suture_gap")
    ly, lz = k.ast_z - k.lam_z, k.lam_y - k.ast_y  # lambdoid plane normal (anterior-up), through lambda and asterion
    ln = torch.sqrt(ly ** 2 + lz ** 2)
    ly, lz = ly / ln, lz / ln
    occ_x, occ_y = k.sp("occipital_base_x") * s, k.fh_y - k.sp("occipital_base_drop") * s
    drop = k.sp("squama_center_drop") * s
    sq_cy, sq_ry, sq_cz = k.fh_y - drop, k.sp("squama_top") * s + drop, k.po_z
    sq_rz = torch.abs(k.ast_z - sq_cz) / torch.sqrt(torch.clamp(1 - ((k.ast_y - sq_cy) / sq_ry) ** 2, min=0.05))
    z_ss = k.pt_z - k.sp("sphenosquamosal_back") * s
    z_gw = k.pt_z + k.sp("greater_wing_front") * s
    cy_, cz_ = k.pt_z - k.b_z, k.b_y - k.pt_y  # coronal plane normal (anterior-up), through bregma and pterion
    cn = torch.sqrt(cy_ ** 2 + cz_ ** 2)
    cy_, cz_ = cy_ / cn, cz_ / cn

    def r_occ(p):
        plane = (p[:, 1] - T(k.lam_y, p)) * T(ly, p) + (p[:, 2] - T(k.lam_z, p)) * T(lz, p)
        base = torch.maximum(torch.maximum(p[:, 0].abs() - T(occ_x, p), p[:, 1] - T(occ_y, p)), p[:, 2] - T(z_pf, p))
        return torch.minimum(plane, base)

    def e_sq(p):
        qy, qz = p[:, 1] - T(sq_cy, p), p[:, 2] - T(sq_cz, p)
        ry, rz = T(sq_ry, p), T(sq_rz, p)
        k0 = torch.sqrt((qy / ry) ** 2 + (qz / rz) ** 2 + 1e-24)
        k1 = torch.sqrt((qy / ry ** 2) ** 2 + (qz / rz ** 2) ** 2 + 1e-24)
        return k0 * (k0 - 1.0) / k1

    def r_tem(p):
        return torch.maximum(torch.maximum(-p[:, 0], e_sq(p)), p[:, 2] - T(z_ss, p))

    def r_tem_r(p):
        return r_tem(_flip(p))

    def r_gw(p):
        return torch.maximum(torch.maximum(p[:, 1] - T(k.pt_y, p), T(z_ss, p) - p[:, 2]), p[:, 2] - T(z_gw, p))

    def r_fro(p):
        return -((p[:, 1] - T(k.b_y, p)) * T(cy_, p) + (p[:, 2] - T(k.b_z, p)) * T(cz_, p))

    order = [("occipital", r_occ), ("temporal", r_tem), ("temporal_R", r_tem_r), ("sphenoid", r_gw), ("frontal", r_fro),
             ("parietal", lambda p: -p[:, 0]), ("parietal_R", lambda p: p[:, 0])]

    def piece(name: str) -> F.Node:
        i = [n for n, _ in order].index(name)
        own = order[i][1]
        terms = [lambda p, f=own: f(p) + T(h, p)] + [lambda p, f=f: T(h, p) - f(p) for _, f in order[:i]]
        return Clip(cut, terms, name=f"{name}_vault")

    return SimpleNamespace(outer=outer, shell=shell, cut=cut, piece=piece, y_a=y_a, y_m=y_m, z_lw=z_lw, z_pf=z_pf,
                           x_orb=x_orb, z_ss=z_ss, z_gw=z_gw, sq=(sq_cy, sq_ry, sq_cz, sq_rz))


def _sutures(ctx: GenContext, k: _Skull, v: SimpleNamespace, n: int = 24) -> dict[str, Tensor]:
    """The suture lines on the outer table (left half): coronal, sagittal, lambdoid, squamosal."""
    t = torch.linspace(0.0, 1.0, n, dtype=ctx.dtype)

    def side(y, z):
        return torch.stack([_env_x(k, y, z), y, z], -1)

    coronal = side(k.b_y + (k.pt_y - k.b_y) * t, k.b_z + (k.pt_z - k.b_z) * t)
    lambdoid = side(k.lam_y + (k.ast_y - k.lam_y) * t, k.lam_z + (k.ast_z - k.lam_z) * t)
    ry = k.b_y + (k.lam_y - k.b_y) * t - k.env_cy
    rz = k.b_z + (k.lam_z - k.b_z) * t - k.env_cz
    rho = torch.sqrt((ry / torch.where(ry > 0, k.env_top, k.env_bottom)) ** 2 + (rz / k.env_L) ** 2)
    sagittal = torch.stack([torch.zeros_like(ry), k.env_cy + ry / rho, k.env_cz + rz / rho], -1)
    sq_cy, sq_ry, sq_cz, sq_rz = v.sq
    a0 = torch.atan2((k.ast_y - sq_cy) / sq_ry, (k.ast_z - sq_cz) / sq_rz)
    a1 = torch.acos(torch.clamp((v.z_ss - sq_cz) / sq_rz, -1.0, 1.0))
    a = a0 + (a1 - a0) * t
    squamosal = side(sq_cy + sq_ry * torch.sin(a), sq_cz + sq_rz * torch.cos(a))
    return {"coronal": coronal, "sagittal": sagittal, "lambdoid": lambdoid, "squamosal": squamosal}


def _middle_ear(ctx: GenContext, k: _Skull) -> tuple[Tensor, Tensor]:
    """The tympanic cavity's centre (on the meatus axis, medial to porion) and the meatus radius."""
    r = k.sp("meatus_radius") * k.s
    return ctx.vec(k.po_x - k.sp("middle_ear_inset") * k.s, k.fh_y - r, k.po_z), r


def _slab_xz(ctx, y, poly, half):
    """A horizontal plate at height y, polygon in (x, z)."""
    return F.Slab(ctx.vec(0.0, y, 0.0), ctx.vec(1.0, 0.0, 0.0), ctx.vec(0.0, 0.0, 1.0), torch.stack(poly), half)


def _slab_zy(ctx, x, poly, half):
    """A sagittal plate at x, polygon in (z, y)."""
    return F.Slab(ctx.vec(x, 0.0, 0.0), ctx.vec(0.0, 0.0, 1.0), ctx.vec(0.0, 1.0, 0.0), torch.stack(poly), half)


# ---------------------------------------------------------------------------------------------------------------- the bones


def _frontal(ctx: GenContext, k: _Skull, v: SimpleNamespace) -> BoneShape:
    s, rob, P = k.s, k.robusticity, ctx.param
    blend = k.sp("blend") * s
    piece = v.piece("frontal")
    gr = P("glabella_radii") * s
    gz = k.brow + P("glabella_depth") * s
    glabella = F.Ellipsoid(ctx.vec(0.0, k.g_y, k.g_z - gz), torch.stack([gr[0], gr[1], gz]))  # front pole at glabella
    nh, nd = (P("nasal_part") * s).unbind()
    nasal = F.Intersect([F.Ellipsoid(ctx.vec(0.0, k.n_y, k.n_z - nd), torch.stack([k.DKB / 2, nh, nd])),
                         F.HalfSpace(ctx.vec(0.0, -1.0, 0.0), -(k.n_y - 0.5 * s))])  # front pole at nasion, none below it

    # left side: supraorbital margin, superciliary arch, zygomatic process, orbital roof, eminence
    rr = (P("rim_radius")[0] + P("rim_radius")[1] * rob) * s
    rim_z = k.oc_z + P("rim_ahead") * s
    m1 = ctx.vec(k.d_x + s, k.oc_y + 0.3 * k.OBH, k.d_z + s)
    m2 = ctx.vec(k.oc_x, v.y_a + 0.5 * rr, rim_z)
    zr = P("zygomatic_process_radius") * s
    m3 = ctx.vec(k.fmo_x - 0.6 * zr, k.fmo_y + 0.8 * zr, k.fmo_z)
    rim = F.Tube(torch.stack([m1, m2, m3]), rr)
    sc = P("superciliary") * s * (0.6 + 0.8 * rob)
    ridge = F.Ellipsoid(ctx.vec(0.6 * k.oc_x, v.y_a + P("superciliary_rise") * s, rim_z + 0.5 * k.brow), sc)
    top_x = k.ec_x - 2.0 * s
    zyg_top = ctx.vec(top_x, v.y_a, _env_z(k, top_x, v.y_a) - 3.0 * s)
    zyg = F.RoundCone(zyg_top, m3, 1.2 * zr, zr)  # its lower sphere's lateral-inferior point is frontomalare
    hw = P("orbital_roof_half") * s
    cw = k.sp("cribriform_half_width") * s
    roof = _slab_xz(ctx, v.y_a + hw, [ctx.vec(cw, v.z_lw + 6.0 * s), ctx.vec(v.x_orb, v.z_lw + 2.0 * s),
                                      ctx.vec(v.x_orb, k.ec_z + 4.0 * s), ctx.vec(cw, k.d_z)], hw)
    em = P("eminence")
    ex, ey = em[0] * k.env_A, k.ft_y + em[1] * s
    emin, emin_top = _cap(ctx, k, ctx.vec(ex, ey, _env_z(k, ex, ey)), em[2] * s)
    orbit = F.Ellipsoid(ctx.vec(k.oc_x, k.oc_y, 0.5 * (rim_z + 4.0 * s + v.z_lw)),
                        torch.stack([k.OBB / 2, k.OBH / 2, 0.5 * (rim_z + 4.0 * s - v.z_lw)]))
    left = F.Subtract(F.Union([rim, ridge, zyg, roof], k=blend), orbit)
    node = F.Union([piece, glabella, nasal, emin, F.Mirror(emin), left, F.Mirror(left)], k=blend)
    marks = {
        "glabella": ctx.vec(0.0, k.g_y, k.g_z),
        "nasion_point": ctx.vec(0.0, k.n_y, k.n_z),
        "supraorbital_notch": m1 + 0.6 * (m2 - m1) + ctx.vec(0.0, 0.0, rr),
        "mid_supraorbital": m2 + ctx.vec(0.0, 0.0, rr),
        "frontotemporale": ctx.vec(k.WFB / 2, k.ft_y, k.ft_z),
        "frontomalare": ctx.vec(k.fmo_x, k.fmo_y, k.fmo_z),
        "bregma_point": ctx.vec(0.0, k.b_y, k.b_z),
        "frontal_eminence": emin_top,
    }
    curves = _sutures(ctx, k, v)
    return BoneShape(node, marks, {"coronal": curves["coronal"]}, {"vault_piece": piece, "vault_shell": v.cut})


def _parietal(ctx: GenContext, k: _Skull, v: SimpleNamespace) -> BoneShape:
    s = k.s
    piece = v.piece("parietal")
    em = ctx.param("eminence")
    ey, ez = k.env_cy + em[0] * k.env_top, k.env_cz + em[1] * k.env_L
    emin, top = _cap(ctx, k, ctx.vec(_env_x(k, ey, ez), ey, ez), em[2] * s)
    node = F.Union([piece, emin], k=k.sp("blend") * s)
    marks = {
        "bregma_point": ctx.vec(0.0, k.b_y, k.b_z),
        "lambda_point": ctx.vec(0.0, k.lam_y, k.lam_z),
        "euryon": ctx.vec(k.env_A, k.env_cy, k.env_cz),
        "parietal_eminence": top,
        "pterion_point": ctx.vec(k.pt_x, k.pt_y, k.pt_z),
        "asterion_point": ctx.vec(k.ast_x, k.ast_y, k.ast_z),
    }
    curves = _sutures(ctx, k, v)
    return BoneShape(node, marks, {"sagittal": curves["sagittal"], "squamosal": curves["squamosal"]},
                     {"vault_piece": piece, "vault_shell": v.cut})


def _temporal(ctx: GenContext, k: _Skull, v: SimpleNamespace) -> BoneShape:
    s, P = k.s, ctx.param
    blend = k.sp("blend") * s
    piece = v.piece("temporal")
    rr = P("zygomatic_root") * s
    root = F.Ellipsoid(ctx.vec(k.AUB / 2 - rr[0], k.au_y, k.au_z), rr)  # lateral pole at auriculare
    zh, zt = (P("zygomatic_process") * s).unbind()
    a0 = ctx.vec(k.AUB / 2 - 4.0 * s, k.au_y - 3.0 * s, k.au_z + 6.0 * s)
    a2 = ctx.vec(k.zt_x, k.zt_y, k.zt_z)
    a1 = 0.5 * (a0 + a2) + ctx.vec(s, -s, 0.0)
    arch = F.Tube(torch.stack([a0, a1, a2]), zh, zt, up=ctx.vec(0.0, 1.0, 0.0), cap=0.3)
    cx = k.condyle_x
    glenoid = F.Ellipsoid(ctx.vec(cx, k.tmj_y + 6.0 * s, k.tmj_z + s), P("glenoid_roof") * s)
    at = P("articular_tubercle") * s
    tubercle = F.Ellipsoid(ctx.vec(cx, k.tmj_y - s + at[1], k.tmj_z + 10.0 * s), at)
    fr = P("mandibular_fossa") * s
    fossa = F.Ellipsoid(ctx.vec(cx, k.tmj_y, k.tmj_z), fr)
    mr, mt = (P("mastoid_radii") * s).unbind()
    mastoid = F.RoundCone(ctx.vec(k.ms_x, k.fh_y - 3.0 * s, k.ms_z + 2.0 * s), ctx.vec(k.ms_x, k.ms_y + mt, k.ms_z), mr, mt)
    pr0, pr1 = (P("petrous_radii") * s).unbind()
    apex = ctx.vec(P("petrous_apex_x") * s, k.fh_y - 2.0 * s, k.se_z - 10.0 * s)
    petrous = F.RoundCone(ctx.vec(k.po_x - 12.0 * s, k.fh_y - 4.0 * s, k.po_z - 4.0 * s), apex, pr0, pr1)
    sl, sr0, sr1 = P("styloid").unbind()
    sbase = ctx.vec(k.po_x - 10.0 * s, k.fh_y - 12.0 * s, k.po_z + s)
    stip = sbase + sl * s * ctx.vec(-0.25, -0.88, 0.4)
    styloid = F.RoundCone(sbase, stip, sr0 * s, sr1 * s)
    xw0 = _env_x(k, v.y_m, k.po_z - 2.0 * s) - s
    xw1 = _env_x(k, v.y_m, k.se_z - 6.0 * s) - s
    floor = _slab_xz(ctx, v.y_m + 1.5 * s, [ctx.vec(20.0 * s, k.po_z), ctx.vec(xw0, k.po_z - 2.0 * s),
                                             ctx.vec(xw1, k.se_z - 6.0 * s), ctx.vec(18.0 * s, k.se_z - 6.0 * s)], 1.5 * s)
    me, r_e = _middle_ear(ctx, k)
    meatus = F.Cylinder(ctx.vec(k.po_x + 8.0 * s, k.fh_y - r_e, k.po_z), me, r_e)  # porion is its roof at the opening
    cavity = F.Ellipsoid(me, k.sp("tympanic_cavity") * s)
    body = F.Union([piece, root, arch, glenoid, tubercle, mastoid, petrous, styloid, floor], k=blend)
    node = F.Subtract(body, F.Union([fossa, meatus, cavity]))
    marks = {
        "porion_point": ctx.vec(k.po_x, k.fh_y, k.po_z),
        "auriculare": ctx.vec(k.AUB / 2, k.au_y, k.au_z),
        "mastoid_tip": ctx.vec(k.ms_x, k.ms_y, k.ms_z),
        "articular_tubercle": ctx.vec(cx, k.tmj_y - s, k.tmj_z + 10.0 * s),
        "mandibular_fossa": ctx.vec(cx, k.tmj_y + fr[1], k.tmj_z),
        "zygomatic_process_tip": a2,
        "styloid_tip": stip,
        "petrous_apex": apex,
        "middle_ear": me,
        "asterion_point": ctx.vec(k.ast_x, k.ast_y, k.ast_z),
    }
    curves = _sutures(ctx, k, v)
    return BoneShape(node, marks, {"squamosal": curves["squamosal"]},
                     {"vault_piece": piece, "vault_shell": v.cut,
                      "mandibular_fossa": {"center": ctx.vec(cx, k.tmj_y, k.tmj_z), "radii": fr}})


def _occipital(ctx: GenContext, k: _Skull, v: SimpleNamespace) -> BoneShape:
    s, rob, P = k.s, k.robusticity, ctx.param
    blend = k.sp("blend") * s
    piece = v.piece("occipital")
    fm = F.Ellipsoid(ctx.vec(0.0, 0.5 * (k.ba_y + k.o_y), 0.5 * (k.ba_z + k.o_z)),
                     torch.stack([k.FOB / 2, 30.0 * s, 0.5 * (k.ba_z - k.o_z)]))  # poles at basion and opisthion
    cr = P("condyle_radii") * s
    cxp = k.FOB / 2 + P("condyle_lateral") * s
    condyle = F.Ellipsoid(ctx.vec(cxp, cr[1], 0.0), cr, R=frames.rot("Y", P("condyle_convergence")).to(ctx.dtype))
    jugular = F.Ellipsoid(ctx.vec(cxp + 12.0 * s, 9.0 * s, -4.0 * s), P("jugular_process") * s)
    nr = (P("nuchal")[0] + P("nuchal")[1] * rob) * s
    xs = [torch.zeros((), dtype=ctx.dtype), 0.4 * k.ast_x, 0.8 * k.ast_x]
    ys = [k.in_y, k.in_y - 3.0 * s, k.in_y - 9.0 * s]
    nuchal = F.Tube(torch.stack([ctx.vec(x, y, _env_z(k, x, y, front=False)) for x, y in zip(xs, ys)]), nr)
    left = F.Union([condyle, jugular, nuchal], k=blend)
    pw, ph = (P("protuberance") * s).unbind()
    pz = k.inion_protrusion + 2.0 * s
    eop = F.Ellipsoid(ctx.vec(0.0, k.in_y, k.in_z + pz), torch.stack([pw, ph, pz]))  # back pole at inion
    dorsum = ctx.vec(0.0, k.se_y - 2.0 * s, k.se_z - 8.0 * s)
    c0 = ctx.vec(0.0, k.ba_y + s, k.ba_z - 2.0 * s)
    c1 = c0 + P("basilar_fraction") * (dorsum - c0)
    cw, ct = (P("clivus") * s).unbind()
    clivus = F.Tube(torch.stack([c0, c1]), torch.stack([cw, 0.75 * cw]), ct, up=ctx.vec(1.0, 0.0, 0.0))
    node = F.Subtract(F.Union([piece, eop, clivus, left, F.Mirror(left)], k=blend), fm)
    marks = {
        "inion_point": ctx.vec(0.0, k.in_y, k.in_z),
        "opisthion": ctx.vec(0.0, k.o_y, k.o_z),
        "basion_point": ctx.vec(0.0, k.ba_y, k.ba_z),
        "condyle": ctx.vec(cxp, 0.0, 0.0),
        "opisthocranion_point": ctx.vec(0.0, k.op_y, k.op_z),
        "lambda_point": ctx.vec(0.0, k.lam_y, k.lam_z),
    }
    curves = _sutures(ctx, k, v)
    return BoneShape(node, marks, {"lambdoid": curves["lambdoid"]},
                     {"vault_piece": piece, "vault_shell": v.cut, "condyle": {"center": ctx.vec(cxp, cr[1], 0.0), "radii": cr}})


def _sphenoid(ctx: GenContext, k: _Skull, v: SimpleNamespace) -> BoneShape:
    s, P = k.s, ctx.param
    blend = k.sp("blend") * s
    piece = v.piece("sphenoid")
    bh = P("body_half") * s
    body = F.Box(ctx.vec(0.0, k.se_y - bh[1] - s, k.se_z + 3.0 * s), bh, round=3.0 * s)
    fossa = F.Sphere(ctx.vec(0.0, k.se_y + s, k.se_z), P("sella_radius") * s)
    dh = P("dorsum_half") * s
    dorsum = F.Box(ctx.vec(0.0, k.se_y + s, k.se_z - 6.5 * s), dh, round=s)
    lt, lw = (P("lesser_wing") * s).unbind()
    wing_tip = ctx.vec(v.x_orb - 6.0 * s, v.y_a - 3.0 * s, v.z_lw + 3.0 * s)
    lesser = F.Tube(torch.stack([ctx.vec(6.0 * s, k.se_y + 2.0 * s, k.se_z + 9.0 * s), wing_tip]), lt, lw,
                    up=ctx.vec(0.0, 1.0, 0.0))
    xw0 = _env_x(k, v.y_m, k.se_z - 6.0 * s) - s
    xw1 = _env_x(k, v.y_m, v.z_lw + 6.0 * s) - s
    floor_y = v.y_m + 1.5 * s
    floor = _slab_xz(ctx, floor_y, [ctx.vec(10.0 * s, k.se_z - 6.0 * s), ctx.vec(xw0, k.se_z - 6.0 * s),
                                    ctx.vec(xw1, v.z_lw + 6.0 * s), ctx.vec(14.0 * s, v.z_lw + 6.0 * s)], 1.5 * s)
    fo, fs = P("foramen_ovale"), P("foramen_spinosum")
    ovale_c = ctx.vec(fo[0] * s, floor_y, k.se_z + fo[1] * s)
    spin_c = ctx.vec(fs[0] * s, floor_y, k.se_z + fs[1] * s)
    up = ctx.vec(0.0, 6.0 * s, 0.0)
    holes = F.Union([F.Cylinder(ovale_c - up, ovale_c + up, fo[2] * s), F.Cylinder(spin_c - up, spin_c + up, fs[2] * s)])
    bottom = k.se_y - 2.0 * bh[1] + s
    py, pz = k.pr_y + 8.0 * s, k.pr_z - P("pterygoid_back") * s
    px = P("pterygoid_plates_x") * s

    def plate(x, back, half):
        return _slab_zy(ctx, x, [ctx.vec(k.se_z + 12.0 * s, bottom), ctx.vec(k.se_z - 2.0 * s - back, bottom),
                                 ctx.vec(pz - 6.0 * s - back, py + 6.0 * s), ctx.vec(pz + 2.0 * s, py)], half)

    plates = F.Union([plate(px[0], 0.0 * s, 0.9 * s), plate(px[1], 4.0 * s, 1.1 * s)])
    left = F.Subtract(F.Union([lesser, floor, plates], k=blend), holes)
    node = F.Subtract(F.Union([piece, body, dorsum, left, F.Mirror(left)], k=blend), fossa)
    marks = {
        "sella_point": ctx.vec(0.0, k.se_y, k.se_z),
        "dorsum_sellae": ctx.vec(0.0, k.se_y + s + dh[1], k.se_z - 6.5 * s),
        "lesser_wing_tip": wing_tip,
        "foramen_ovale": ovale_c,
        "foramen_spinosum": spin_c,
        "pterygoid_hamulus": ctx.vec(px[0], py, pz + 2.0 * s),
        "pterion_point": ctx.vec(k.pt_x, k.pt_y, k.pt_z),
    }
    return BoneShape(node, marks, {}, {"vault_piece": piece, "vault_shell": v.cut})


def _ethmoid(ctx: GenContext, k: _Skull, v: SimpleNamespace) -> BoneShape:
    s, P = k.s, ctx.param
    cw = k.sp("cribriform_half_width") * s
    y_c = v.y_a - P("cribriform_drop") * s
    zb, zf = v.z_lw + 5.0 * s, k.d_z - 4.0 * s
    crib = _slab_xz(ctx, y_c, [ctx.vec(-cw, zb), ctx.vec(cw, zb), ctx.vec(cw, zf), ctx.vec(-cw, zf)], 0.8 * s)
    ch = P("crista_height") * s
    crista = _slab_zy(ctx, 0.0, [ctx.vec(zf - 2.0 * s, y_c), ctx.vec(zf - 18.0 * s, y_c), ctx.vec(zf - 8.0 * s, y_c + ch)], 1.2 * s)
    d1, d2 = (P("perpendicular_plate") * s).unbind()
    perp = _slab_zy(ctx, 0.0, [ctx.vec(zf, y_c), ctx.vec(zb + s, y_c), ctx.vec(zb + 5.0 * s, y_c - d1),
                               ctx.vec(zf - 14.0 * s, y_c - d2), ctx.vec(zf - 2.0 * s, y_c - 0.5 * d1)], 0.8 * s)
    lab = P("labyrinth") * s
    lin, lout, lh = lab[0], k.d_x + lab[1], lab[2]
    lc = ctx.vec(0.5 * (lin + lout), y_c - lh, 0.5 * (zb + s + zf))
    lhalf = torch.stack([0.5 * (lout - lin), lh, 0.5 * (zf - zb - s)])
    cells = F.Subtract(F.Box(lc, lhalf, round=s), F.Box(lc, lhalf - 0.7 * s, round=0.3 * s))
    septa = [F.Box(lc + ctx.vec(0.0, 0.0, f * lhalf[2]), torch.stack([lhalf[0], lhalf[1], 0.35 * s])) for f in (-1 / 3, 1 / 3)]
    concha = F.Tube(torch.stack([ctx.vec(lin - 1.5 * s, lc[1] - 0.4 * lh, zf - 4.0 * s),
                                 ctx.vec(lin - 1.5 * s, lc[1] - 0.6 * lh, zb + 6.0 * s)]), 1.8 * s)
    left = F.Union([cells, *septa, concha], k=0.5 * s)
    node = F.Union([crib, crista, perp, left, F.Mirror(left)], k=k.sp("blend") * s)
    marks = {
        "crista_galli": ctx.vec(0.0, y_c + ch, zf - 8.0 * s),
        "cribriform_center": ctx.vec(0.0, y_c, 0.5 * (zb + zf)),
        "orbital_plate": ctx.vec(lout, lc[1], lc[2]),
        "perpendicular_plate_tip": ctx.vec(0.0, y_c - d2, zf - 14.0 * s),
    }
    return BoneShape(node, marks)


PARTS = {"frontal": _frontal, "parietal": _parietal, "temporal": _temporal, "occipital": _occipital,
         "sphenoid": _sphenoid, "ethmoid": _ethmoid}


@generator("cranial_bone")
def cranial_bone(ctx: GenContext) -> BoneShape:
    """A bone of the neurocranium, chosen by its record's `shape.part`."""
    part = (ctx.record.get("shape") or {}).get("part")
    if part not in PARTS:
        raise PlanError(f"Bone {ctx.bone!r}: shape.part must be one of {', '.join(PARTS)}, not {part!r}.")
    k = _Skull(ctx)
    return PARTS[part](ctx, k, _vault(ctx, k))


@generator("ossicle")
def ossicle(ctx: GenContext) -> BoneShape:
    """A middle-ear ossicle (`shape.part` malleus, incus or stapes) in the tympanic cavity; its points are offsets (mm)
    from the cavity's centre."""
    part = (ctx.record.get("shape") or {}).get("part")
    me, _ = _middle_ear(ctx, _Skull(ctx))
    P = ctx.param
    if part == "malleus":
        head, umbo = me + P("head"), me + P("umbo")
        node = F.Union([F.Sphere(head, P("head_radius")), F.Capsule(head, umbo, P("handle_radius"))])
        marks = {"head": head, "umbo": umbo}
    elif part == "incus":
        body, short, lent = me + P("body"), me + P("short_process"), me + P("lenticular_process")
        node = F.Union([F.Sphere(body, P("body_radius")), F.RoundCone(body, short, P("process_radius"), 0.6 * P("process_radius")),
                        F.Capsule(body, lent, P("process_radius"))])
        marks = {"body": body, "short_process": short, "lenticular_process": lent}
    elif part == "stapes":
        head, foot = me + P("head"), me + P("footplate")
        spread = P("crus_spread")
        cr = P("crus_radius")
        node = F.Union([F.Sphere(head, P("head_radius")), F.Ellipsoid(foot, P("footplate_radii")),
                        F.Capsule(head, foot + ctx.vec(0.3, 0.0, spread), cr), F.Capsule(head, foot + ctx.vec(0.3, 0.0, -spread), cr)])
        marks = {"head": head, "footplate": foot}
    else:
        raise PlanError(f"Bone {ctx.bone!r}: shape.part must be malleus, incus or stapes, not {part!r}.")
    return BoneShape(node, marks, meta={"middle_ear": me})
