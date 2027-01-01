"""Tape girths and breadths of a built body (docs/design.md §6 step 11; ANSUR II definitions, NATICK/TR-15/007).

A tape girth is the perimeter of the 2D convex hull of the body's cross-section at a level: a tape bridges the spine groove,
the cleavage and the gluteal cleft, so it is longer than the section's contour wherever the contour is concave. A breadth
or depth is the section's extent along an axis (a caliper).

`tape_section(node, centre, normal, half)` slices a field's zero set in the plane through `centre` ⟂ `normal` (marching
squares on a plane grid, sampled coarse and re-evaluated at `voxel` near the surface) and keeps the closed contour that
contains the centre (the largest one when none does). `Section.girth` is the hull's perimeter, `Section.extent(d)` the
width along a world direction. `extreme_level` finds the maximum or the minimum of a measure along a line in fixed steps
(the natural waist is the minimum horizontal girth between the 10th rib and the iliac crest, the hip girth the maximum
between the crest and the crotch).

`body_girths(body)` places the ANSUR levels on the skeleton: bust (the nipples' height), underbust (the inframammary fold),
natural waist, navel waist (the plan's navel: 0.12 of the way from the lumbosacral to the T12-L1 joint), hip (maximum
girth around both buttocks), thigh (just below the gluteal fold, 0.22 of the hip-knee line, ⟂ the femur), lower thigh,
knee (the patella), calf (maximum), ankle (minimum above the malleoli), upper arm (maximum ⟂ the humerus), forearm
(maximum), wrist (minimum near the styloids), neck (mid-neck; the thyroid's height is UNVERIFIED), the bideltoid breadth
(widest section between the acromion and 90 mm below it), the hip breadth and the chest, waist and buttock depths. Parts of
other limbs are masked by their nearest tissue part (anatomy/plan/body.py `_keeper`). A level whose joints or landmarks the
plan lacks is left out; one with no closed contour reports mm None.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch

from . import field as F, frames

Tensor = torch.Tensor
DT = frames.DTYPE
SEARCH_STEP = 2.0  # mm between the levels an extreme is searched at
SEARCH_VOXEL = 2.0  # mm: the plane grid of a search section (the level found is measured again at the caller's voxel)
SEARCH_COARSE = 4.0
TORSO_HALF = 300.0
LIMB_HALF = 200.0


def plane_axes(normal: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """(n, u, v): the unit normal and two in-plane axes, u the world x projected into the plane (z when the normal is x),
    v = u × n. For a horizontal plane u is lateral and v anterior."""
    n = normal.detach().to(DT)
    n = n / torch.sqrt(torch.clamp((n * n).sum(), min=1e-18))
    e = torch.eye(3, dtype=DT)
    ref = e[0] if float(n[0].abs()) < 0.9 else e[2]
    u = ref - (ref @ n) * n
    u = u / torch.sqrt((u * u).sum())
    return n, u, torch.linalg.cross(u, n)


def convex_hull(pts: np.ndarray) -> np.ndarray:
    """The hull of 2D points (Andrew's monotone chain), counter-clockwise, without the repeated end point."""
    P = sorted({(float(x), float(y)) for x, y in pts})
    if len(P) < 3:
        return np.array(P, dtype=float).reshape(-1, 2)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def chain(points):
        out: list[tuple[float, float]] = []
        for p in points:
            while len(out) >= 2 and cross(out[-2], out[-1], p) <= 0.0:
                out.pop()
            out.append(p)
        return out[:-1]

    return np.array(chain(P) + chain(P[::-1]), dtype=float)


def polygon_perimeter(pts: np.ndarray) -> float:
    """The closed polygon's perimeter (the last point joins the first)."""
    if pts.shape[0] < 2:
        return 0.0
    return float(np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1).sum())


@dataclass
class Section:
    """A closed cross-section: its contour in plane coordinates (mm, closed, first point repeated) about `centre`."""
    centre: np.ndarray
    u: np.ndarray
    v: np.ndarray
    pts: np.ndarray
    area_mm2: float

    @property
    def contour_mm(self) -> float:
        return float(np.linalg.norm(np.diff(self.pts, axis=0), axis=1).sum())

    @property
    def girth(self) -> float:
        """The tape girth: the convex hull's perimeter."""
        return polygon_perimeter(convex_hull(self.pts[:-1]))

    def extent(self, direction) -> float:
        """The section's width along a world direction (projected into the plane)."""
        d = np.asarray(direction, dtype=float)
        a, b = float(d @ self.u), float(d @ self.v)
        norm = math.hypot(a, b)
        if norm < 1e-9:
            return 0.0
        s = (self.pts[:, 0] * a + self.pts[:, 1] * b) / norm
        return float(s.max() - s.min())


def tape_section(node: F.Node, centre: Tensor, normal: Tensor, half: float, *, voxel: float = 0.5,
                 coarse: float = 2.0, keep: Callable[[Tensor], Tensor] | None = None) -> Section | None:
    """The closed contour of `node`'s zero set in the plane through `centre` ⟂ `normal`, on a `voxel` grid over ±`half` mm
    (sampled at `coarse` mm, re-evaluated at `voxel` within 1.5 coarse cells of the surface). Points `keep` rejects count as
    outside. The contour that contains the centre (the largest of those), else the largest one; None when there is none."""
    from skimage import measure

    dev = F.default_device()
    eval_dt = torch.float32 if dev.type == "cuda" else DT
    n, u, v = plane_axes(normal)
    c = centre.detach().to(DT)
    c_d = c.to(device=dev, dtype=eval_dt)
    u_d, v_d = u.to(device=dev, dtype=eval_dt), v.to(device=dev, dtype=eval_dt)
    nc = int(math.ceil(2 * half / coarse)) + 1
    g = torch.arange(nc, dtype=eval_dt, device=dev) * coarse - half
    band = 3 * coarse
    gpu_keep = getattr(keep, "_gpu_ready", False)

    def sample(a: Tensor, b: Tensor) -> Tensor:
        P = c_d[None] + a[:, None] * u_d[None] + b[:, None] * v_d[None]
        f = F.evaluate(node, P, band).to(eval_dt)
        if keep is not None:
            near = (f < coarse).nonzero().squeeze(1)
            if near.numel():
                q_near = P[near] if gpu_keep else P[near].to(device=centre.device, dtype=DT)
                drop = ~keep(q_near).to(device=dev)
                f = f.index_put((near[drop],), torch.full((int(drop.sum()),), coarse, dtype=eval_dt, device=dev))
        return f

    with torch.no_grad():
        A, B = torch.meshgrid(g, g, indexing="ij")
        f = sample(A.reshape(-1), B.reshape(-1)).reshape(nc, nc)
        r = max(1, int(round(coarse / voxel)))
        h = coarse / r
        nf = (nc - 1) * r + 1
        fine = torch.nn.functional.interpolate(f[None, None], size=(nf, nf), mode="bilinear", align_corners=True)[0, 0]
        if r > 1:
            ij = (fine.abs() < 1.5 * coarse).nonzero()
            gf = torch.arange(nf, dtype=eval_dt, device=dev) * h - half
            for k in range(0, ij.shape[0], F.CHUNK):
                blk = ij[k:k + F.CHUNK]
                fine[blk[:, 0], blk[:, 1]] = sample(gf[blk[:, 0]], gf[blk[:, 1]])
    arr = fine.cpu().numpy()
    ci = half / h
    inside, other = None, None
    for cont in measure.find_contours(arr, 0.0):
        if cont.shape[0] < 4 or np.abs(cont[0] - cont[-1]).max() > 1e-6:
            continue
        x, y = cont[:, 0], cont[:, 1]
        area = 0.5 * abs(float(np.dot(x[:-1], y[1:]) - np.dot(x[1:], y[:-1])))
        if measure.points_in_poly(np.array([[ci, ci]]), cont)[0]:
            if inside is None or area > inside[1]:
                inside = (cont, area)
        elif other is None or area > other[1]:
            other = (cont, area)
    best = inside or other
    if best is None:
        return None
    pts = best[0] * h - half
    return Section(c.numpy(), u.numpy(), v.numpy(), pts, best[1] * h * h)


def tape_girth(node: F.Node, centre: Tensor, normal: Tensor, half: float, voxel: float = 0.5, *,
               coarse: float = 2.0, keep: Callable[[Tensor], Tensor] | None = None) -> float | None:
    """The tape girth (mm) at a level: the convex hull's perimeter of the section; None when there is no section."""
    s = tape_section(node, centre, normal, half, voxel=voxel, coarse=coarse, keep=keep)
    return None if s is None else s.girth


def extreme_level(measure: Callable[[float], float | None], lo: float, hi: float, step: float = SEARCH_STEP, *,
                  largest: bool = True) -> tuple[float, float] | None:
    """(level, value) of the maximum (`largest`) or the minimum of `measure` over lo..hi in `step` mm (ties keep the
    lowest level; levels where the measure is None are skipped); None when it never measures."""
    if hi < lo:
        lo, hi = hi, lo
    best: tuple[float, float] | None = None
    for i in range(int(math.floor((hi - lo) / step + 1e-9)) + 1):
        y = lo + i * step
        m = measure(y)
        if m is None:
            continue
        if best is None or (m > best[1] if largest else m < best[1]):
            best = (y, float(m))
    return best


# ------------------------------------------------------------------------------------------------------------- the body


def _landmark(body, ref: str) -> Tensor | None:
    try:
        return body.skel.landmark(ref).detach().to(DT)
    except Exception:  # a plan without the landmark: the level is left to its fallback
        return None


def _origin(body, bone: str) -> Tensor | None:
    return body.skel.bones[bone][:3, 3].detach().to(DT) if bone in body.skel.bones else None


def body_girths(body, *, voxel: float = 0.5) -> dict[str, dict[str, Any]]:
    """{id: {kind: girth | breadth | depth, mm, height_mm, at}} for the levels in the module docstring, each section
    measured at `voxel` mm after its level was found on a coarser grid."""
    from .body import HEIGHT_FRACTION, _joints, _keeper, _spine_point

    node = body.outer
    sex = body.res.sex
    stature = body.res.f("stature")
    ft = body.fat_thickness.max() if body.fat_thickness is not None else 0.0
    st = body.skin_thickness.max() if body.skin_thickness is not None else 0.0
    band = ft + st + 10.0
    not_arm = _keeper(body, lambda q: q.region != "arm", band)
    leg_l = _keeper(body, lambda q: q.region == "leg" and q.side == "L", band)
    arm_l = _keeper(body, lambda q: q.region == "arm" and q.side == "L", band)
    up = torch.tensor([0.0, 1.0, 0.0], dtype=DT)
    out: dict[str, dict[str, Any]] = {}

    def put(rid: str, kind: str, mm: float | None, y: float | None, at: str) -> None:
        out[rid] = {"kind": kind, "mm": mm, "height_mm": y, "at": at}

    def torso(y: float, *, fine: bool, half: float = TORSO_HALF, keep=not_arm) -> Section | None:
        v, c = (voxel, 2.0) if fine else (SEARCH_VOXEL, SEARCH_COARSE)
        return tape_section(node, _spine_point(body, y), up, half, voxel=v, coarse=c, keep=keep)

    def torso_girth(y: float) -> float | None:
        s = torso(y, fine=False)
        return None if s is None else s.girth

    def level_girth(rid: str, y: float, at: str) -> Section | None:
        s = torso(y, fine=True)
        put(rid, "girth", None if s is None else s.girth, y, at)
        return s

    x_axis, z_axis = np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])

    # torso: bust, underbust, waists, hips, and the depths and the hip breadth read off the same sections
    breasts = [v for v in body.volumes.values() if "nipple" in v.meta]
    if breasts:
        y = float(torch.stack([v.meta["nipple"].detach() for v in breasts])[:, 1].mean())
        bust_at = "nipple height"
    else:
        y, bust_at = HEIGHT_FRACTION["chest"][sex] * stature, "chest height"
    s = level_girth("bust_girth", y, bust_at)
    if s is not None:
        put("chest_depth", "depth", s.extent(z_axis), y, bust_at)
    folds = [v.meta["curves"]["inframammary"].detach() for v in breasts if "inframammary" in (v.meta.get("curves") or {})]
    if folds:
        y_fold = float(torch.stack([f[:, 1].min() for f in folds]).mean())
        found_ub = extreme_level(torso_girth, y_fold - 24.0, y_fold, largest=False)
        y = found_ub[0] if found_ub is not None else y_fold
        level_girth("underbust_girth", y, "inframammary fold (the folds' lowest point)")

    crest = _landmark(body, "hip_bone_L.iliac_crest_top")
    rib = _origin(body, "rib10_L")
    y_crest = float(crest[1]) if crest is not None else 0.55 * stature
    y_rib = float(rib[1]) if rib is not None else 0.66 * stature
    found = extreme_level(torso_girth, y_crest, y_rib, largest=False)
    if found is not None:
        level_girth("waist_girth", found[0], "minimum girth between the iliac crest and the 10th rib")
    ls, t12 = _joints(body, "lumbosacral", "t12_l1") or (None, None)
    y_navel = float((ls + 0.12 * (t12 - ls))[1]) if ls is not None else HEIGHT_FRACTION["waist"][sex] * stature
    s = level_girth("navel_waist_girth", y_navel, "navel (0.12 from the lumbosacral to the T12-L1 joint)")
    if s is not None:
        put("waist_depth", "depth", s.extent(z_axis), y_navel, "navel")

    hips = _joints(body, "hip_L", "hip_R")
    if hips is not None:
        y_crotch = _crotch_height(body, hips, node)
        found = extreme_level(torso_girth, y_crotch, y_crest)
        if found is not None:
            s = level_girth("hip_girth", found[0], "maximum girth between the crotch and the iliac crest, both buttocks")
            if s is not None:
                put("hip_breadth", "breadth", s.extent(x_axis), found[0], "hip level")
                put("buttock_depth", "depth", s.extent(z_axis), found[0], "hip level")

    # shoulders: the widest section from the acromion to 90 mm below it
    acromion = _landmark(body, "scapula_L.acromion")
    if acromion is not None:
        y0 = float(acromion[1])

        def bideltoid(y: float) -> float | None:
            sec = torso(y, fine=False, half=350.0, keep=None)
            return None if sec is None else sec.extent(x_axis)

        found = extreme_level(bideltoid, y0 - 90.0, y0 + 10.0)
        if found is not None:
            sec = torso(found[0], fine=True, half=350.0, keep=None)
            put("shoulder_breadth", "breadth", None if sec is None else sec.extent(x_axis), found[0],
                "widest section within 90 mm below the acromion")

    # limbs: sections ⟂ the segment's axis
    def limb(a: Tensor, b: Tensor, t: float, keep, *, fine: bool, half: float = LIMB_HALF) -> Section | None:
        v, c = (voxel, 2.0) if fine else (SEARCH_VOXEL, SEARCH_COARSE)
        return tape_section(node, a + t * (b - a), b - a, half, voxel=v, coarse=c, keep=keep)

    def limb_row(rid: str, a: Tensor, b: Tensor, t: float, keep, at: str) -> None:
        s = limb(a, b, t, keep, fine=True)
        put(rid, "girth", None if s is None else s.girth, float((a + t * (b - a))[1]), at)

    def limb_extreme(rid: str, a: Tensor, b: Tensor, t0: float, t1: float, keep, largest: bool, at: str) -> None:
        length = float(torch.linalg.norm(b - a))
        if length < 1.0:
            return
        found = extreme_level(lambda t: (lambda s: None if s is None else s.girth)(limb(a, b, t, keep, fine=False)),
                              t0, t1, SEARCH_STEP / length, largest=largest)
        if found is not None:
            limb_row(rid, a, b, found[0], keep, at)

    thigh = _joints(body, "hip_L", "knee_L")
    if thigh is not None:
        a, b = thigh
        length = float(torch.linalg.norm(b - a))
        limb_row("thigh_girth", a, b, 0.22, leg_l, "just below the gluteal fold (0.22 of hip-knee), ⟂ the femur")
        limb_row("lower_thigh_girth", a, b, 1.0 - 50.0 / max(length, 1.0), leg_l,
                 "50 mm above the knee centre, ⟂ the femur (UNVERIFIED: the patella's upper edge)")
        patella = _origin(body, "patella_L")
        if patella is not None:
            t = float((patella - a) @ (b - a)) / max(length * length, 1e-9)
            limb_row("knee_girth", a, b, t, leg_l, "mid-patella, ⟂ the femur")
    shank = _joints(body, "knee_L", "ankle_L")
    if shank is not None:
        a, b = shank
        limb_extreme("calf_girth", a, b, 0.1, 0.55, leg_l, True, "maximum girth below the knee")
        mal = _landmark(body, "fibula_L.lateral_malleolus")
        length = float(torch.linalg.norm(b - a))
        y_mal = float(mal[1]) if mal is not None else float(b[1])
        t_hi = 1.0 - max(0.0, y_mal - float(b[1]) + 5.0) / max(length, 1.0)
        limb_extreme("ankle_girth", a, b, t_hi - 110.0 / max(length, 1.0), t_hi, leg_l, False,
                     "minimum girth above the malleoli")
    upper = _joints(body, "glenohumeral_L", "humeroulnar_L")
    if upper is not None:
        limb_extreme("upper_arm_girth", upper[0], upper[1], 0.2, 0.8, arm_l, True, "maximum girth, ⟂ the humerus, relaxed")
    fore = _joints(body, "humeroulnar_L", "wrist_L")
    if fore is not None:
        limb_extreme("forearm_girth", fore[0], fore[1], 0.0, 0.5, arm_l, True, "maximum girth, ⟂ the forearm")
        limb_extreme("wrist_girth", fore[0], fore[1], 0.8, 1.0, arm_l, False, "minimum girth near the styloids")
    neck = _joints(body, "c7_t1", "atlanto_occipital")
    if neck is not None:
        limb_row("neck_girth", neck[0], neck[1], 0.5, not_arm, "mid-neck (UNVERIFIED: the thyroid's height)")
    return out


def _crotch_height(body, hips: list[Tensor], node: F.Node) -> float:
    """The crotch's height: the first level below the hip joints where the midline has no tissue within the pelvis' depth
    (the thigh gap opens); 150 mm below the hip joints when the thighs touch down to there."""
    mid = 0.5 * (hips[0] + hips[1])
    ys = mid[1] - torch.arange(0.0, 301.0, 5.0, dtype=DT)
    zs = mid[2] + torch.arange(-120.0, 121.0, 10.0, dtype=DT)
    Y, Z = torch.meshgrid(ys, zs, indexing="ij")
    P = torch.stack([mid[0].expand_as(Y), Y, Z], -1).reshape(-1, 3)
    with torch.no_grad():
        inside = (F.evaluate(node, P, 20.0).to(DT) < 0).reshape(len(ys), len(zs)).any(1)
    gap = (~inside).nonzero()
    return float(ys[int(gap[0])]) if gap.numel() else float(mid[1]) - 150.0
