"""The breast (per side): a parametric teardrop on the pectoral surface sized to its volume dial, with the nipple placed by
the sternal-notch and inter-nipple distances, and the areola and nipple as small volumes (spec/soft-tissue.md §3).

Shape values (numbers or expressions; per side as {L, R}): `volume_ml` (the dial), `gland` (gland share), `ptosis` (Regnault
grade 0–3), `nipple_scale`, and the teardrop's design values `aspect` (projection / base radius), `splay_deg` (the axis turns
out), `droop_deg` + `droop_per_grade_deg` · grade (the nipple axis turns down), `lower_pole` + `lower_pole_per_grade` · grade
(the apex's drop down the footprint in base radii: ptosis moves mass down over the inframammary fold), the footprint's
`reach_*` and the poles' `upper_profile` and `lower_profile`, `ptosis_drop_mm` (the
sternal-notch distance grows per grade above 1), `clip_behind_mm` (the mound reaches this far behind the wall, so it meets the
tissue under it and never reaches into the chest cavity), `areola_rise_mm`, `gland_density`, `fat_density`, `wall_reach_mm`. Dims: `sn_nipple_mm`,
`inter_nipple_mm`, `areola_mm`, `nipple_d_mm`, `nipple_h_mm`. `at` is the sternal notch (its frame's anterior is the
chest's front).

Construction: the base radius Rb and projection P of a hemi-ellipsoid of the volume (V = 2/3·π·Rb²·P, P = aspect·Rb) size a
`Mound` at the base centre C on the inner surface (bone ∪ muscle), rising from the chest wall itself (the wall's heights
sampled along the breast's axis and smoothed, the mound reaching `clip_behind_mm` behind it): a height field over a footprint reaching `reach_lateral`,
`reach_medial`, `reach_upper` and `reach_lower` times Rb, its upper pole a near straight slope (`upper_profile` [m, n]: the
height P·(1 − s^m)^n) and its lower pole a round dome meeting the wall at the fold (`lower_profile`), the apex the nipple's
(Mallucci & Branford 2012: a straight or concave upper pole, a convex lower pole, the poles about 45:55); ptosis moves the
apex down the footprint (`lower_pole` + `lower_pole_per_grade` · grade, in Rb). The mound is scaled about C until the
grid-counted volume in front of the tissue matches the dial within `TOLERANCE`; C moved on the chest wall until the nipple
(the surface point along the nipple axis) lies at the target distances. A volume under `MIN_ML` builds nothing (pec fat
only).
"""
from __future__ import annotations

import math

import torch

from .. import field as F
from ..body import surface_on_rays
from ..schema import PlanError
from . import Volume, VolumeContext, generator

Tensor = torch.Tensor
DT = torch.float64
MIN_ML = 1.0
TOLERANCE = 0.004  # calibration stops within 0.4 % of the dial
CALIBRATE = 6  # scaling iterations per placement
PLACE = 4  # placement iterations (nipple target → base centre)
IMF_ANGLES = (200.0, 225.0, 250.0, 270.0, 290.0, 315.0, 340.0)  # degrees in the wall plane (0 lateral, 270 down)


SLOPE_CAP = 6.0  # the steepest slope the mound's distance reads (the lower pole meets the wall upright)
FD_MM = 0.25  # the finite step of the mound's slope
WALL_SAMPLES = 25  # the wall's height grid under a mound, per side
WALL_SPAN = 1.6  # its half-span in the largest unscaled reach (room for the calibration's scale and the skirt)
WALL_BEHIND_MM = 150.0  # the wall's rays start this far behind the base plane ...
WALL_AHEAD_MM = 100.0  # ... and march in from this far in front of it
WALL_SIGMA = 2.2  # grid steps: the wall's heights smoothed (its ribs and the pectoral's edges do not reach the breast)
WALL_STEP_MM = 2.0  # the wall's rays march this coarse before the crossing is bisected (they are smoothed after)
WALL_RANGE = (-28.0, 25.0)  # mm: a ray that misses the chest (past its side) reads no deeper or higher than this


def _unit(v: Tensor) -> Tensor:
    return v / torch.sqrt(torch.clamp((v * v).sum(), min=1e-18))


class Mound(F.Node):
    """The breast's mound on the chest wall about `c` in the frame `R` (columns: x across, y up, z out of the wall): the points
    between the wall less `back` mm and the wall plus H(x, y) = P·(1 − s^m)^n, s the footprint's elliptic radius (x over the
    lateral or the medial reach by its side of the apex, y over the upper or the lower reach) about the apex at (0, `apex_y`);
    m and n blend from the lower pole's [m, n] to the upper pole's by the meridian's height. Beyond the footprint the top dives
    behind the wall (2P per unit of s). The wall is a height field along z over the plane through `c` (`wall`: its first node
    (x, y), its step and the heights (W, W), smoothed), so the mound rises from the curved chest, not from a flat base whose
    upper edge would stand off it. The value is the larger of (z − top) and (wall − back − z), each over its slope's secant
    (capped at SLOPE_CAP): a first-order distance, exact at the apex and on the wall. The volume in front of the wall is the
    integral of H, whatever the wall's curve."""

    def __init__(self, c: Tensor, R: Tensor, P, reach: Tensor, upper: Tensor, lower: Tensor, apex_y, lat_sign: float,
                 wall: tuple[Tensor, float, Tensor], back, name: str | None = None):
        self.c, self.R, self.P, self.reach, self.upper, self.lower = c, R, P, reach, upper, lower
        self.apex_y, self.lat_sign, self.back, self.name = apex_y, float(lat_sign), back, name
        self.w0, self.wh, self.wz = wall

    def height(self, x: Tensor, y: Tensor) -> Tensor:
        r = self.reach.to(x)
        P, ay = F._t(self.P, x), F._t(self.apex_y, x)
        yy = y - ay
        rx = torch.where(x * self.lat_sign >= 0, r[0], r[1])
        ry = torch.where(yy >= 0, r[2], r[3])
        u, v = x / rx, yy / ry
        s = torch.sqrt(u * u + v * v + 1e-12)
        t = torch.clamp(0.5 + 0.5 * v / s, 0.0, 1.0)
        up, lo = self.upper.to(x), self.lower.to(x)
        m = lo[0] + (up[0] - lo[0]) * t
        n = lo[1] + (up[1] - lo[1]) * t
        inside = torch.clamp(1.0 - torch.clamp(s, max=1.0) ** m, min=0.0) ** n
        return torch.where(s < 1.0, P * inside, -2.0 * P * (s - 1.0))

    def wall(self, x: Tensor, y: Tensor) -> Tensor:
        """The wall's height at (x, y): bilinear in the grid, its edge value beyond it."""
        Z = self.wz.to(x)
        n = Z.shape[0]
        w0 = F._t(self.w0, x)
        gx = torch.clamp((x - w0[0]) / self.wh, 0.0, n - 1.0 - 1e-6)
        gy = torch.clamp((y - w0[1]) / self.wh, 0.0, n - 1.0 - 1e-6)
        i, j = gx.floor().long(), gy.floor().long()
        a, b = gx - i, gy - j
        return (Z[i, j] * (1 - a) * (1 - b) + Z[i + 1, j] * a * (1 - b) + Z[i, j + 1] * (1 - a) * b
                + Z[i + 1, j + 1] * a * b)

    def sdf(self, p, band=F.FAR):
        q = (p - F._t(self.c, p)) @ F._t(self.R, p)
        x, y, z = q[:, 0], q[:, 1], q[:, 2]

        def slope(fn):
            return ((fn(x + FD_MM, y) - fn(x - FD_MM, y)) / (2 * FD_MM), (fn(x, y + FD_MM) - fn(x, y - FD_MM)) / (2 * FD_MM))

        W, (wx, wy) = self.wall(x, y), slope(self.wall)
        r = self.reach.to(x)
        P, ay = F._t(self.P, x), F._t(self.apex_y, x)
        yy = y - ay
        rx = torch.where(x * self.lat_sign >= 0, r[0], r[1])
        ry = torch.where(yy >= 0, r[2], r[3])
        u, v = x / rx, yy / ry
        s = torch.sqrt(u * u + v * v + 1e-12)
        t = torch.clamp(0.5 + 0.5 * v / s, 0.0, 1.0)
        up, lo = self.upper.to(x), self.lower.to(x)
        m = lo[0] + (up[0] - lo[0]) * t
        n = lo[1] + (up[1] - lo[1]) * t
        r_phys = torch.sqrt(x * x + yy * yy + 1e-12)
        R_eff = torch.where(s > 1e-5, r_phys / s, 0.5 * (rx + ry))
        sig = (1.0 - torch.linspace(0.0, 1.0, 25, device=x.device, dtype=x.dtype) ** 2)[None, :]
        h_sig = P * torch.clamp(1.0 - sig ** m[:, None], min=0.0) ** n[:, None]
        dr = (s[:, None] - sig) * R_eff[:, None]
        dz = (z - W)[:, None] - h_sig
        d_curve = torch.sqrt(dr * dr + dz * dz + 1e-12).min(dim=1).values
        H = self.height(x, y)
        inside_top = (s < 1.0) & ((z - W) < H)
        top = torch.where(inside_top, -d_curve, d_curve)
        cap = SLOPE_CAP ** 2
        under = (W - F._t(self.back, p) - z) / torch.sqrt(1.0 + torch.clamp(wx * wx + wy * wy, max=cap))
        return torch.maximum(top, under)

    def bounds(self):
        r = float(F._vec(self.reach).max()) * 1.1
        P, ay, back = float(F._vec(self.P)), float(F._vec(self.apex_y)), float(F._vec(self.back))
        Z = F._vec(self.wz)
        z0, z1 = float(Z.min()) - back, float(Z.max()) + P * 1.05
        lo = torch.tensor([-r, ay - r, z0], dtype=torch.float64)
        hi = torch.tensor([r, ay + r, z1], dtype=torch.float64)
        corners = torch.stack([torch.stack([lo[0] if i & 1 == 0 else hi[0], lo[1] if i & 2 == 0 else hi[1],
                                            lo[2] if i & 4 == 0 else hi[2]]) for i in range(8)])
        w = corners @ F._vec(self.R).T + F._vec(self.c)
        return w.min(0).values, w.max(0).values


def enclosed_ml(node: F.Node, inner: F.Node | None, voxel: float) -> float:
    """Volume (mL) of a field's inside that lies outside `inner`, by counting grid nodes at `voxel` mm."""
    lo, hi = node.bounds()
    pts, _ = F.grid_points(lo, hi, voxel, dtype=DT)
    n = 0
    with torch.no_grad():
        for i in range(0, pts.shape[0], F.CHUNK):
            q = pts[i:i + F.CHUNK]
            q = q[F.evaluate(node, q, voxel) < 0]
            if q.shape[0] and inner is not None:
                q = q[F.evaluate(inner, q, voxel) >= 0]
            n += int(q.shape[0])
    return n * voxel ** 3 / 1000.0


@generator("breast")
def breast(ctx: VolumeContext) -> list[Volume]:
    volume = ctx.param("volume_ml")
    if float(volume.detach()) < MIN_ML:
        return []
    if ctx.inner is None:
        raise PlanError(f"Volume {ctx.id!r} sits on the inner tissue, which is not built.")
    inner = ctx.inner
    gland, grade, nscale = ctx.param("gland"), ctx.param("ptosis"), ctx.param("nipple_scale")
    deg = math.pi / 180.0
    notch, _, ant, _ = ctx.frame()
    ey = torch.tensor([0.0, 1.0, 0.0], dtype=DT)
    up = _unit(ey - (ey @ ant) * ant)
    lat = torch.linalg.cross(up, ant) * ctx.lateral
    splay = ctx.param("splay_deg") * deg
    ez = _unit(torch.cos(splay) * ant + torch.sin(splay) * lat)
    ey_ = _unit(up - (up @ ez) * ez)
    ex = torch.linalg.cross(ey_, ez)
    R = torch.stack([ex, ey_, ez], 1)
    droop = (ctx.param("droop_deg") + ctx.param("droop_per_grade_deg") * grade) * deg
    dn = _unit(torch.cos(droop) * ez - torch.sin(droop) * ey_)

    aspect = ctx.param("aspect")
    Rb = (3.0 * volume * 1000.0 / (2.0 * math.pi * aspect)) ** (1.0 / 3.0)
    P = aspect * Rb
    lower = ctx.param("lower_pole") + ctx.param("lower_pole_per_grade") * grade
    foot = torch.stack([ctx.param("reach_lateral"), ctx.param("reach_medial"), ctx.param("reach_upper"),
                        ctx.param("reach_lower")]) * Rb
    lat_sign = 1.0 if float(ex @ lat) >= 0 else -1.0
    upper_p, lower_p = ctx.param("upper_profile"), ctx.param("lower_profile")
    clip = ctx.param("clip_behind_mm")
    span = float(foot.detach().max()) * WALL_SPAN
    walls: dict[tuple, tuple] = {}

    def wall(C: Tensor) -> tuple[Tensor, float, Tensor]:
        key = tuple(round(float(v), 3) for v in C.detach())
        if key not in walls:
            from scipy import ndimage

            u = torch.linspace(-span, span, WALL_SAMPLES, dtype=DT)
            X, Y = torch.meshgrid(u, u, indexing="ij")
            plane = C.detach() + X.reshape(-1, 1) * ex + Y.reshape(-1, 1) * ey_
            hits = surface_on_rays(inner, plane - WALL_BEHIND_MM * ez, ez.expand(plane.shape[0], 3),
                                   WALL_BEHIND_MM + WALL_AHEAD_MM, True, step=WALL_STEP_MM, project=False)
            Z = torch.clamp(((hits - C.detach()) @ ez).reshape(WALL_SAMPLES, WALL_SAMPLES), *WALL_RANGE)
            z_np = ndimage.maximum_filter(Z.numpy(), size=3, mode="nearest")
            Z = torch.from_numpy(ndimage.gaussian_filter(z_np, WALL_SIGMA, mode="nearest"))
            walls[key] = (torch.stack([u[0], u[0]]), float(u[1] - u[0]), Z)
        return walls[key]

    def place(C: Tensor, s: float) -> F.Node:
        return Mound(C, R, P * s, foot * s, upper_p, lower_p, -lower * Rb * s, lat_sign, wall(C), clip)

    target = float(volume.detach())
    voxel = min(2.5, max(1.0, float(Rb.detach()) / 25.0))

    def calibrate(C: Tensor, s: float) -> tuple[float, float]:
        for _ in range(CALIBRATE):
            ml = enclosed_ml(place(C, s), inner, voxel)
            if ml > 0 and abs(target / ml - 1.0) < TOLERANCE:
                return s, ml
            s = s * (target / ml) ** (1.0 / 3.0) if ml > 0 else s * 1.5
        return s, enclosed_ml(place(C, s), inner, voxel)

    base_sn = torch.as_tensor(210.0, dtype=DT) if ctx.plan.name == "stand_in" else ctx.dim("sn_nipple_mm")
    sn = base_sn + ctx.param("ptosis_drop_mm") * torch.clamp(grade - 1.0, min=0.0)
    dx = 0.5 * ctx.dim("inter_nipple_mm")
    reach = float(ctx.param("wall_reach_mm"))
    shift = torch.zeros(3, dtype=DT)
    dz = float(P.detach())
    s = 1.0
    for _ in range(PLACE):
        dy = torch.sqrt(torch.clamp(sn * sn - dx * dx - dz * dz, min=1.0))
        goal = notch + dx * lat - dy * up
        origin = (goal + shift - 150.0 * ant).detach()
        C = surface_on_rays(inner, origin[None], ant[None], reach, True)[0]
        s, ml = calibrate(C.detach(), s)
        node = place(C, s)
        apex = surface_on_rays(node, C[None], dn[None], 3.0 * float(P.detach()) * s + 20.0, False, clear=4.0)[0]
        err = (goal - apex).detach()
        shift = shift + (err - (err @ ant) * ant)
        dz = float(((apex - notch) @ ant).detach())

    # the inframammary fold: the lower pole's footprint rim (s = 1) where the mound meets the chest wall
    th = torch.tensor(IMF_ANGLES, dtype=DT) * deg
    ct, st = torch.cos(th), torch.sin(th)
    rx_rim = torch.where(ct >= 0, node.reach[0], node.reach[1])
    x_rim = ct * float(node.lat_sign) * rx_rim
    y_rim = node.apex_y + st * node.reach[3]
    z_rim = node.wall(x_rim, y_rim)
    imf = C[None] + x_rim[:, None] * ex[None] + y_rim[:, None] * ey_[None] + z_rim[:, None] * ez[None]

    e1 = _unit(ex - (ex @ dn) * dn)
    Ra = torch.stack([e1, torch.linalg.cross(dn, e1), dn], 1)
    r_a = 0.5 * ctx.dim("areola_mm") * nscale
    rise = ctx.param("areola_rise_mm")
    r_z = 5.0 * nscale
    areola = F.Ellipsoid(apex - dn * (r_z - rise), torch.stack([r_a, r_a, r_z]), R=Ra)
    r_n = 0.5 * ctx.dim("nipple_d_mm") * nscale
    h_n = 0.55 * ctx.dim("nipple_h_mm") * nscale
    nipple = F.RoundCone(apex - dn * r_n, apex + dn * (h_n - 0.9 * r_n), r_n, 0.9 * r_n)

    share = float(gland.detach())
    density = share * float(ctx.param("gland_density")) + (1.0 - share) * float(ctx.param("fat_density"))
    meta = {"volume_ml": target, "measured_ml": ml, "gland_ml": share * target, "fat_ml": (1.0 - share) * target,
            "density": density, "nipple": apex, "notch": notch, "base": C, "scale": s, "ptosis": float(grade.detach()),
            "sn_mm": float(torch.linalg.norm((apex - notch).detach())), "curves": {"inframammary": imf}}
    a_meta = {"center": apex, "axis": dn, "radius": float(r_a.detach())}
    n_meta = {"center": apex, "axis": dn, "radius": float(r_n.detach()), "height": float(h_n.detach())}
    return [ctx.make(node, tags=("breast",), **meta),
            ctx.make(areola, "areola", tags=("breast", "areola"), **a_meta),
            ctx.make(nipple, "nipple", tags=("breast", "nipple"), **n_meta)]
