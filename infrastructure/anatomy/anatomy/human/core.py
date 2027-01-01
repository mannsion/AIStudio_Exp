"""S2, what lies under the fascia: the bones, the trunk's cavity and the muscles packed into the space between them.

A real cross-section has no empty space. Earlier bodies were tubes in air, so the skin read as strings or lumps however it was
smoothed. Here the muscles are one multi-label field: each muscle m has a signed distance phi_m from its own routed shape and a
growth w_m, a voxel belongs to the muscle with the lowest phi_m - w_m where that is negative, and w is solved so every muscle
holds its target volume. Neighbours meet on flat faces by construction. The cavity of the trunk is a solid that the wall muscles
wrap: the convex section of the rib cage and of the pelvis, lofted across the waist between them.

Everything runs on one dense grid on the GPU (`h` mm); the numbers are in `PackReport`.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from scipy.spatial import ConvexHull

from anatomy.plan import field as F
from anatomy.plan.fascia import edt_3d_gpu_tensors

THORAX = tuple(f"rib{i}_{s}" for i in range(1, 13) for s in "LR") + ("sternum",) + tuple(f"t{i}" for i in range(1, 13))
PELVIS = ("hip_bone_L", "hip_bone_R", "sacrum", "coccyx", "l5")
LUMBAR = ("l1", "l2", "l3", "l4", "l5")
# The bones the skin lies on directly: fat thins over these (measured in the ultrasound and landmark series), not over the ribs and
# vertebrae that muscle and fat cover in a body of ordinary build.
SUBCUTANEOUS = ("clavicle_L", "clavicle_R", "patella_L", "patella_R", "tibia_L", "tibia_R", "ulna_L", "ulna_R", "calcaneus_L", "calcaneus_R",
                "sternum")
# inside the cavity's outline but not the viscera
INTERNAL_MUSCLES = ("psoas_major", "iliacus", "quadratus_lumborum", "multifidus", "rotatores", "iliocostalis", "longissimus", "spinalis",
                    "puborectalis", "pubococcygeus", "iliococcygeus", "coccygeus", "deep_hip_rotators")
WAIST_SAG_MM = 16.0    # how far the flanks fall in between the ribs and the crest, each side (calibration)
WALL_MM = 14.0         # the abdominal wall's room between the cavity and the line from ribs to crest (calibration)
WALL_EXTRA_MAX_MM = 48.0
WALL_MUSCLES = ("rectus_abdominis", "external_oblique", "internal_oblique", "transversus_abdominis")  # a flat sheet over the cavity, not a belly
INGUINAL_SLOPE = 0.85  # rise per mm out from the midline: pubic tubercle to the anterior superior iliac spine
INGUINAL_PULL_MM = 34.0
WALL_THICK_MM = (6.0, 26.0)  # sonographic EO + IO + TrA sums run about 12-22 mm in adults; the solve stays inside a generous band of that
WALL_FADE_MM = 45.0    # how far the wall thins out at its ends, under the ribs and over the pubis
CAVITY_ROUND_MM = 8.0  # the cavity's edges are rounded by this much: nothing inside the trunk has a corner


@dataclass
class Grid:
    lo: np.ndarray
    n: tuple[int, int, int]
    h: float
    device: torch.device

    def box(self, node: F.Node, pad: float) -> tuple[slice, slice, slice] | None:
        blo, bhi = (F._vec(x).numpy() for x in node.bounds())
        i0 = np.maximum(np.floor((blo - pad - self.lo) / self.h).astype(int), 0)
        i1 = np.minimum(np.ceil((bhi + pad - self.lo) / self.h).astype(int) + 1, np.array(self.n))
        if np.any(i1 <= i0):
            return None
        return slice(i0[0], i1[0]), slice(i0[1], i1[1]), slice(i0[2], i1[2])

    def points(self, s: tuple[slice, slice, slice]) -> torch.Tensor:
        axes = [torch.arange(q.start, q.stop, dtype=torch.float32, device=self.device) * self.h + float(self.lo[k]) for k, q in enumerate(s)]
        return torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)


def sampled(grid: Grid, node: F.Node, pad: float) -> tuple[tuple[slice, slice, slice], torch.Tensor] | None:
    """The node's signed distance on its own box (padded), float32, on the GPU."""
    s = grid.box(node, pad)
    if s is None:
        return None
    shape = tuple(q.stop - q.start for q in s)
    with torch.no_grad():
        values = F.evaluate(node, grid.points(s).to(F.default_device()), band=pad + 2 * grid.h)
    return s, values.reshape(shape).to(grid.device, dtype=torch.float32)


def bone_field(grid: Grid, bones: Mapping[str, F.Node], names: Sequence[str] | None = None, pad: float = 6.0) -> torch.Tensor:
    """The nearest bone's signed distance, true within `pad` of a bone; further away the field jumps to 1000."""
    out = torch.full(grid.n, 1e3, dtype=torch.float32, device=grid.device)
    for name in names if names is not None else bones:
        got = sampled(grid, bones[name], pad)
        if got is not None:
            s, v = got
            out[s] = torch.minimum(out[s], v)
    return out


def trunk_cavity(grid: Grid, bones: Mapping[str, F.Node], target_l: float | None = None) -> tuple[torch.Tensor, dict[str, float]]:
    """The solid of the trunk: the convex hull of the rib cage and the pelvis, so the belly runs on from the costal margin to the
    pubis with no step, less the abdominal wall's room and with the flanks drawn in between the lower ribs and the crest."""
    from anatomy.plan.envelope import gaussian_filter_3d_tensor

    wanted = [n for n in (*THORAX, *PELVIS, *LUMBAR) if n in bones]
    solid = bone_field(grid, bones, wanted) < 0
    points = torch.nonzero(solid).float()
    # hull of the surface voxels is the hull of all: thin them for speed
    every = max(1, len(points) // 60000)
    keep = points[::every].cpu().numpy()
    hull = ConvexHull(keep)
    equations = torch.as_tensor(hull.equations, dtype=torch.float32, device=grid.device)
    nx, ny, nz = grid.n
    mask = torch.zeros(grid.n, dtype=torch.bool, device=grid.device)
    xs = torch.arange(nx, dtype=torch.float32, device=grid.device)
    zs = torch.arange(nz, dtype=torch.float32, device=grid.device)
    X, Z = torch.meshgrid(xs, zs, indexing="ij")
    for j in range(ny):
        value = equations[:, 0, None, None] * X + equations[:, 1, None, None] * float(j) + equations[:, 2, None, None] * Z + equations[:, 3, None, None]
        mask[:, j, :] = (value <= 0).all(dim=0)
    mask = mask | mask.flip(0)  # the thinned points are not mirror images, the trunk is
    ribs = [f"rib{i}_{s}" for i in range(1, 11) for s in "LR" if f"rib{i}_{s}" in bones]
    rib_rows = torch.nonzero((bone_field(grid, bones, ribs) < 0).any(dim=0).any(dim=1))[:, 0]
    pelvis_rows = torch.nonzero((bone_field(grid, bones, [n for n in PELVIS if n in bones]) < 0).any(dim=0).any(dim=1))[:, 0]
    y_rib, y_crest = int(rib_rows.min()), int(pelvis_rows.max())
    d = edt_3d_gpu_tensors(~mask, sampling=grid.h) - edt_3d_gpu_tensors(mask, sampling=grid.h)
    # the wall's room and the waist: a bump in height between the lower ribs and the crest, wider toward the flanks
    ys = torch.arange(ny, dtype=torch.float32, device=grid.device)
    a = ((ys - y_crest) / max(1, y_rib - y_crest)).clamp(-0.6, 1.6)
    bump = torch.cos((a - 0.5) * torch.pi / 2.2).clamp_min(0.0) ** 2
    cx = (xs * grid.h + float(grid.lo[0])).abs()
    lateral = (cx / max(1.0, float((cx * mask.any(dim=1).any(dim=1)).max()))).clamp(0.0, 1.0)
    d = d + WALL_MM * bump[None, :, None] + WAIST_SAG_MM * lateral[:, None, None] * bump[None, :, None]
    # the belly ends on the inguinal lines, running from the hip bones down to the pubis as a V, not on the flat bottom of a hull: in front of the hip joints below them there is no abdomen
    groin_bottom = float(grid.lo[1]) + grid.h * (float(pelvis_rows.min()) + 0.32 * float(pelvis_rows.max() - pelvis_rows.min()))
    line = groin_bottom + INGUINAL_SLOPE * cx[:, None] - (ys * grid.h + float(grid.lo[1]))[None, :]
    under = ((line + 30.0) / 60.0).clamp(0.0, 1.0)
    zs_mm = torch.arange(nz, dtype=torch.float32, device=grid.device) * grid.h + float(grid.lo[2])
    front = ((zs_mm + 10.0) / 40.0).clamp(0.0, 1.0)[None, None, :]
    d = d + INGUINAL_PULL_MM * (under * under * (3.0 - 2.0 * under))[:, :, None] * front
    d = gaussian_filter_3d_tensor(d, CAVITY_ROUND_MM / grid.h)
    mask = d < 0
    extra = 0.0
    if target_l is not None:
        # the budget decides the cavity: the abdomen draws in (or lets out) until the body's parts add up to its mass
        # the whole front of the abdomen draws in together, costal margin to pubis: drawn in only at the waist, the waist hollows while the lower belly stands out
        bottom = float(pelvis_rows.min()) + 0.32 * float(pelvis_rows.max() - pelvis_rows.min())
        span = ((ys - bottom) / max(1.0, float(y_rib) + 10.0 - bottom)).clamp(0.0, 1.0)
        shape = (torch.sin(torch.pi * span).clamp_min(0.0) ** 0.7)[None, :, None]
        # never so far that the belly loses what holds it out: below this the wall has nothing behind it and folds in
        low, high = -30.0, WALL_EXTRA_MAX_MM
        for _ in range(14):
            extra = 0.5 * (low + high)
            litres = float(((d + extra * shape) < 0).sum()) * grid.h ** 3 / 1e6
            if litres > target_l:
                low = extra
            else:
                high = extra
        mask = (d + extra * shape) < 0
    numbers = {"wall_extra_mm": extra, "y_rib_mm": float(grid.lo[1] + y_rib * grid.h), "y_crest_mm": float(grid.lo[1] + y_crest * grid.h),
               "cavity_l": float(mask.sum()) * grid.h ** 3 / 1e6}
    return mask, numbers


def abdominal_wall(grid: Grid, cavity: torch.Tensor, blocked: torch.Tensor, target_mm3: float, top_mm: float, bottom_mm: float) -> tuple[torch.Tensor, dict[str, float]]:
    """The abdominal wall: the even sheet of muscle lying on the cavity, between the costal margin and the pubis, as thick as its muscles'
    volume asks. The cavity is smooth, so the sheet's outside is too; the wall has no bellies to show through."""
    d = edt_3d_gpu_tensors(~cavity, sampling=grid.h)
    ys = torch.arange(grid.n[1], dtype=torch.float32, device=grid.device) * grid.h + float(grid.lo[1])
    up = ((top_mm - ys) / WALL_FADE_MM).clamp(0.0, 1.0)
    down = ((ys - bottom_mm) / WALL_FADE_MM).clamp(0.0, 1.0)
    fade = (up * up * (3.0 - 2.0 * up) * down * down * (3.0 - 2.0 * down))[None, :, None]
    free = ~cavity & ~blocked
    low, high = WALL_THICK_MM
    voxel = grid.h ** 3
    for _ in range(14):
        thick = 0.5 * (low + high)
        held = float(((d <= thick * fade) & free).sum()) * voxel
        if held > target_mm3:
            high = thick
        else:
            low = thick
    mask = (d <= thick * fade) & free & (fade > 0.0)
    return mask, {"wall_thick_mm": float(thick), "wall_held_l": float(mask.sum()) * voxel / 1e6, "wall_target_l": target_mm3 / 1e6}


@dataclass
class PackReport:
    numbers: dict[str, float] = field(default_factory=dict)
    volumes_l: dict[str, tuple[float, float]] = field(default_factory=dict)  # muscle -> (target, packed)
    islands: dict[str, int] = field(default_factory=dict)


@dataclass
class Packed:
    value: torch.Tensor       # lowest phi - w, mm: negative in muscle
    label: torch.Tensor       # muscle index, -1 elsewhere
    names: list[str]
    weights: torch.Tensor
    report: PackReport


def _ends_of(m: Any) -> torch.Tensor | None:
    """Where a muscle meets its tendons: the two ends of every routed strand and sheet fibre, world mm."""
    ends = []
    for strand in m.strands:
        ends += [strand.points[0], strand.points[-1]]
    for sheet in m.sheets:
        ends += [sheet.points[:, 0], sheet.points[:, -1]]
    if not ends:
        return None
    return torch.cat([e.reshape(-1, 3) for e in ends]).detach().to(torch.float32)


def _growth_share(grid: Grid, s: tuple[slice, slice, slice], ends: torch.Tensor | None, taper_mm: float) -> torch.Tensor:
    """How much of a muscle's growth applies at each voxel of its box: none at its bone attachments, all in its belly. A tendon does
    not swell with the belly, so a grown muscle keeps flat origins and insertions instead of round bulbs on the bone."""
    shape = tuple(q.stop - q.start for q in s)
    if ends is None:
        return torch.ones(shape, device=grid.device)
    points = grid.points(s)
    e = ends.to(points.device)
    nearest = torch.full((len(points),), 1e9, device=points.device)
    for c in range(0, len(points), 1 << 18):
        nearest[c:c + (1 << 18)] = torch.cdist(points[c:c + (1 << 18)], e).min(dim=1).values
    x = (nearest / taper_mm).clamp(0.0, 1.0)
    return (x * x * (3.0 - 2.0 * x)).reshape(shape)


def _mirror_name(name: str) -> str:
    """The name of the same part on the other side (parts end in _L or _R)."""
    if name.endswith("_L"):
        return name[:-2] + "_R"
    if name.endswith("_R"):
        return name[:-2] + "_L"
    return name


def mirror_average(grid: Grid, field: torch.Tensor) -> torch.Tensor:
    """A field the same on both sides. The grid is symmetric about x = 0, so the mirror of index i is n - 1 - i."""
    assert abs(float(grid.lo[0]) * 2 + (grid.n[0] - 1) * grid.h) < 1e-6, "the grid must be centred on the midline"
    return 0.5 * (field + field.flip(0))


def pack(grid: Grid, muscles: Mapping[str, Any], targets_mm3: Mapping[str, float], blocked: torch.Tensor, *, pad: float = 42.0, iterations: int = 48,
         taper_mm: float = 28.0, step: Callable[[str, float, float], None] = lambda name, done, total: None) -> Packed:
    """Solves the growth of every muscle so it holds its target volume in the free space (see the module docstring)."""
    names, slices, phis, shares = [], [], [], []
    for k, (mid, m) in enumerate(muscles.items()):
        got = sampled(grid, m.node, pad)
        if got is None:
            continue
        s, v = got
        names.append(mid), slices.append(s), phis.append(v), shares.append(_growth_share(grid, s, _ends_of(m), taper_mm))
        if k % 20 == 0:
            step("sampling the muscles", k, len(muscles))
    n = len(names)
    w = torch.zeros(n, device=grid.device)
    target = torch.tensor([float(targets_mm3[m]) for m in names], device=grid.device)
    # a muscle and its mirror grow alike: the update is not a contraction, so left alone small sampling differences grow into a lopsided body
    place = {name: i for i, name in enumerate(names)}
    twin = torch.tensor([place.get(_mirror_name(name), i) for i, name in enumerate(names)], device=grid.device)
    voxel = grid.h ** 3
    report = PackReport()
    best = torch.empty(grid.n, device=grid.device)
    label = torch.empty(grid.n, dtype=torch.int16, device=grid.device)
    for it in range(iterations):
        best.fill_(1e3)
        label.fill_(-1)
        for i in range(n):
            s = slices[i]
            region, lab = best[s], label[s]
            values = phis[i] - w[i] * shares[i]
            closer = values < region
            region[closer] = values[closer]
            lab[closer] = i
        free = (best < 0) & ~blocked
        held = torch.bincount(label[free].long(), minlength=n).to(torch.float32) * voxel
        rim = free & (best > -grid.h)
        area = torch.bincount(label[rim].long(), minlength=n).to(torch.float32) * grid.h ** 2
        error = target - held
        # where a muscle is still too small to have a rim, its offset area is at least a small tube's
        move = (error / area.clamp_min(0.5 * target.pow(2.0 / 3.0) + 1.0)).clamp(-1.2 * grid.h, 1.2 * grid.h)
        w = (w + 0.7 * move).clamp(-pad * 0.5, pad - 2.0 * grid.h)
        w = 0.5 * (w + w[twin])
        if it % 8 == 0 or it == iterations - 1:
            step("packing", it, iterations)
    best.masked_fill_(blocked, 1e3)
    label.masked_fill_(blocked | (best >= 0), -1)
    free = label >= 0
    held = torch.bincount(label[free].long(), minlength=n).to(torch.float32) * voxel
    report.volumes_l = {names[i]: (float(target[i]) / 1e6, float(held[i]) / 1e6) for i in range(n)}
    short = ((target - held) / target.clamp_min(1.0)).cpu().numpy()
    report.numbers = {"muscles": float(n), "target_l": float(target.sum()) / 1e6, "held_l": float(held.sum()) / 1e6,
                      "short_p50": float(np.median(short)), "short_p95": float(np.percentile(short, 95)), "growth_max_mm": float(w.max())}
    return Packed(best, label, names, w, report)


def closed_envelope(grid: Grid, inside: torch.Tensor, radius_mm: float, *, split_below_mm: float | None = None, crotch_mm: float | None = None, leg_radius_mm: float | None = None) -> torch.Tensor:
    """The tissue with hollows narrower than the radius filled (dilated, then eroded). Below `split_below_mm` each side of the
    midline closes alone, by `leg_radius_mm`: the cleft between the buttocks and the gap between the thighs stay, while the deep
    fascia of a thigh, the fascia lata, binds every muscle of that thigh into one sleeve."""
    def close(m: torch.Tensor, r: float = radius_mm) -> torch.Tensor:
        grown = edt_3d_gpu_tensors(~m, sampling=grid.h) <= r
        return edt_3d_gpu_tensors(grown, sampling=grid.h) > r

    out = close(inside)
    if split_below_mm is not None:
        j = int((split_below_mm - grid.lo[1]) / grid.h)
        mid = int(round(-grid.lo[0] / grid.h))
        crotch = j if crotch_mm is None else int((crotch_mm - grid.lo[1]) / grid.h)
        front = int(round(-grid.lo[2] / grid.h))
        left = inside.clone()
        left[:mid] = False
        right = inside.clone()
        right[mid:] = False
        leg = leg_radius_mm if leg_radius_mm is not None else radius_mm
        halves = close(left, leg) | close(right, leg)
        # the legs part below the crotch; above it only the back does, for the cleft between the buttocks: the pubis is one form
        out[:, :crotch, :] = halves[:, :crotch, :]
        out[:, crotch:j, :front] = halves[:, crotch:j, :front]
    return out | inside


def closed_sides(grid: Grid, inside: torch.Tensor, radius_mm: float) -> torch.Tensor:
    """The tissue with each side of the midline closed alone: the legs' sleeves, the cleft between the buttocks."""
    def close(m: torch.Tensor) -> torch.Tensor:
        grown = edt_3d_gpu_tensors(~m, sampling=grid.h) <= radius_mm
        return edt_3d_gpu_tensors(grown, sampling=grid.h) > radius_mm

    mid = int(round(-grid.lo[0] / grid.h))
    left = inside.clone()
    left[:mid] = False
    right = inside.clone()
    right[mid:] = False
    return close(left) | close(right) | inside


def signed_distance(grid: Grid, mask: torch.Tensor, sigma_voxels: float = 1.0) -> torch.Tensor:
    from anatomy.plan.envelope import gaussian_filter_3d_tensor

    d = edt_3d_gpu_tensors(~mask, sampling=grid.h) - edt_3d_gpu_tensors(mask, sampling=grid.h)
    d = d + torch.where(mask, 0.5 * grid.h, -0.5 * grid.h)
    return gaussian_filter_3d_tensor(d, sigma_voxels) if sigma_voxels > 0 else d
