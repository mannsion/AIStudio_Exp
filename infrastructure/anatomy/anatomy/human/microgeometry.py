"""Skin micro-geometry baked into UV maps: pores, fine wrinkle networks and the roughness and sebum they imply.

The relief is a closed network, as skin's is: a Voronoi diagram of jittered seeds in texel space is the plateaus and their walls the furrows, deep
at the primary level and fine at the secondary, stretched along the skin lines, the walls bent by a domain warp, each wall's depth following its
two cells. A furrow is a V with soft shoulders (`depth * exp(-d / width)`), the plateau a slight pillow. Pores sit where furrows meet, as the openings
of follicles and sweat ducts do: a junction is where the third-nearest seed is nearly as near as the first, and a seeded share of the junctions
opens as a pore so the density is the site's (pores per cm^2 and size, Flament 2015 for the cheek, PMC4337418: Caucasian about 60/cm^2 of 0.2 mm^2).
Where the texels are too coarse for the network (fewer than about 3 per cell, a whole-body tile) it is not drawn, and the roughness carries it.

Everything works in texel space on a `uv.Texels` (a whole tile or a window of one at a finer density), so it is seamless inside a chart and
cut at chart borders. The skin-line direction of a face is the UV direction of its limb's axis (trunk: vertical); the plateaus are rhombs with
sides at +-`angle` from the circumference, so they stretch around the limb by 1 / tan(angle). Controls per site (`controls`, same keys as `SITE_MICRO`) override the table.

Measured: only the cheek's pore density and size (Flament). Everything else here is a calibration value: pore and wrinkle depths and widths
(no profilometry by region in hand), skin-line angles, every site but the cheek's density, the roughness and sebum of every site (Weyrich
gives only the ordering: the nose is smoothest and shiniest, forehead and lids follow). Missing for body regions: pore density and
depth per region and sex, wrinkle depth and spacing per region and age, skin-line fields (Langer/Kraissl) as measurements, friction ridges
(palms, soles, fingertips: Schnakenberg reaction-diffusion is not built).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt, gaussian_filter, label

from anatomy.human import uv as U


@dataclass(frozen=True)
class SiteMicro:
    pores_cm2: float
    pore_area_mm2: float
    pore_depth_mm: float
    wrinkle_spacing_mm: float   # the primary plateaus' size; 0 for none
    wrinkle_depth_mm: float
    wrinkle_width_mm: float
    angle_deg: float            # skin-line families at +-angle from the circumference
    roughness: float            # Cycles roughness of the main lobe
    sebum: float                # 0..1 weight of the oil-film lobe
    measured: bool = False


SITE_MICRO: dict[str, SiteMicro] = {
    "face": SiteMicro(60, 0.20, 0.10, 0.50, 0.030, 0.060, 40, 0.46, 0.45, True),
    "scalp": SiteMicro(25, 0.15, 0.06, 0, 0.0, 0.1, 0, 0.55, 0.30),
    "neck": SiteMicro(30, 0.15, 0.07, 0.65, 0.060, 0.080, 15, 0.50, 0.25),
    "chest": SiteMicro(28, 0.15, 0.07, 0.70, 0.040, 0.070, 35, 0.50, 0.20),
    "abdomen": SiteMicro(22, 0.14, 0.06, 0.80, 0.040, 0.070, 35, 0.52, 0.12),
    "groin": SiteMicro(20, 0.14, 0.06, 0.70, 0.045, 0.070, 35, 0.52, 0.10),
    "back_upper": SiteMicro(35, 0.18, 0.08, 0.90, 0.040, 0.075, 35, 0.50, 0.25),
    "back_lower": SiteMicro(30, 0.16, 0.07, 0.90, 0.040, 0.075, 35, 0.50, 0.18),
    "buttock": SiteMicro(16, 0.14, 0.06, 0.95, 0.040, 0.075, 40, 0.52, 0.10),
    "flank": SiteMicro(22, 0.14, 0.06, 0.85, 0.040, 0.075, 35, 0.52, 0.12),
    "upper_arm": SiteMicro(20, 0.14, 0.06, 0.75, 0.040, 0.070, 40, 0.52, 0.12),
    "elbow": SiteMicro(18, 0.14, 0.06, 0.70, 0.090, 0.110, 10, 0.55, 0.05),
    "forearm": SiteMicro(26, 0.14, 0.06, 0.65, 0.050, 0.070, 40, 0.50, 0.15),
    "hand": SiteMicro(30, 0.14, 0.06, 0.50, 0.060, 0.060, 40, 0.50, 0.15),
    "palm": SiteMicro(0, 0.1, 0.0, 0, 0.0, 0.1, 0, 0.45, 0.02),
    "fingers": SiteMicro(25, 0.12, 0.05, 0.45, 0.060, 0.060, 20, 0.50, 0.12),
    "knuckles": SiteMicro(20, 0.12, 0.05, 0.50, 0.110, 0.100, 5, 0.55, 0.05),
    "thigh": SiteMicro(16, 0.14, 0.06, 0.90, 0.040, 0.075, 40, 0.52, 0.10),
    "knee": SiteMicro(16, 0.14, 0.06, 0.75, 0.080, 0.100, 10, 0.55, 0.05),
    "shin": SiteMicro(16, 0.14, 0.06, 0.85, 0.040, 0.075, 40, 0.50, 0.15),
    "calf": SiteMicro(16, 0.14, 0.06, 0.90, 0.040, 0.075, 40, 0.52, 0.10),
    "foot": SiteMicro(16, 0.14, 0.06, 0.75, 0.050, 0.075, 40, 0.52, 0.08),
    "sole": SiteMicro(0, 0.1, 0.0, 0, 0.0, 0.1, 0, 0.55, 0.0),
    "toes": SiteMicro(18, 0.12, 0.05, 0.50, 0.060, 0.060, 20, 0.52, 0.08),
    "stray": SiteMicro(20, 0.14, 0.06, 0.85, 0.040, 0.075, 40, 0.52, 0.10),
}
MISSING = (
    "pore density, size and depth for every body region and for men (only the cheek's density and size: Flament 2015, women)",
    "wrinkle depth, width and spacing by region and age (no profilometry by region)",
    "skin-line fields as measurements (here: two families at an angle to the circumference per site)",
    "friction ridges of palms, soles and fingertips (Schnakenberg reaction-diffusion not built)",
    "roughness and oil-film weight by site (Weyrich: only the ordering, nose smoothest and shiniest)",
    "stretch-dependent wrinkles (the Weiss simulation is not built)",
    "nose, forehead, eyelids and lips as sites (the atlas names the face once)",
)


def site_table(controls: Mapping[str, Mapping[str, float]] | None = None) -> dict[str, SiteMicro]:
    table = dict(SITE_MICRO)
    for site, over in (controls or {}).items():
        if site not in table:
            raise KeyError(f"No site {site!r}: {', '.join(table)}")
        fields = {k: v for k, v in over.items()}
        bad = set(fields) - set(SiteMicro.__dataclass_fields__)
        if bad:
            raise KeyError(f"No control {sorted(bad)} for {site!r}")
        table[site] = SiteMicro(**{**table[site].__dict__, **fields, "measured": False})
    return table


# -------------------------------------------------------------------------------------------------------------- texel geometry

def face_texel_frames(atlas: U.Atlas, V: np.ndarray, F: np.ndarray, R: U.Regions, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Per face: texels per mm (conformal mean, `scale` = texels per tile unit) and the unit UV direction of the skin's axis there (the
    limb's tangent, the trunk's vertical) as (f, 2) in texel x and y."""
    P = V[F]
    uv = (atlas.uv.astype(np.float64) - np.stack([atlas.face_tile.astype(np.float64), np.zeros(len(F))], axis=1)[:, None, :])
    e1, e2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
    d1, d2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    n = np.cross(e1, e2)
    nn = (n * n).sum(axis=1) + 1e-18
    # the map from 3D (in the face's plane) to uv: rows are the gradients of u and v
    gu = (np.cross(n, e2) * d1[:, 0:1] + np.cross(e1, n) * d2[:, 0:1]) / nn[:, None]
    gv = (np.cross(n, e2) * d1[:, 1:2] + np.cross(e1, n) * d2[:, 1:2]) / nn[:, None]
    tpm = np.sqrt(0.5 * ((gu ** 2).sum(axis=1) + (gv ** 2).sum(axis=1))) * atlas.tile_mm / atlas.tile_mm * scale
    axis3 = R.tangent[F].mean(axis=1)
    trunk = np.linalg.norm(axis3, axis=1) < 0.5
    axis3[trunk] = np.array([0.0, 1.0, 0.0])
    axis3 /= np.linalg.norm(axis3, axis=1, keepdims=True) + 1e-12
    du, dv = (gu * axis3).sum(axis=1), (gv * axis3).sum(axis=1)
    d = np.stack([du, dv], axis=1)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
    return tpm, d


# ------------------------------------------------------------------------------------------------------------------- noise

def _smooth_noise(shape: tuple[int, int], sigma_px: float, rng: np.random.Generator) -> np.ndarray:
    n = gaussian_filter(rng.standard_normal(shape).astype(np.float32), sigma_px, mode="wrap")
    return n / (n.std() + 1e-9)


# -------------------------------------------------------------------------------------------------------------- the network

def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _hash01(i: torch.Tensor, j: torch.Tensor, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Three independent 0..1 values per integer cell, the same whichever texel asks."""
    h = i * 0x27D4EB2F165667C5 + j * 0x165667B19E3779F9 + seed * 0x1F3D5B79
    h = h ^ ((h >> 29) & 0x7FFFFFFFF)
    h = h * 0x1B03738712FAD5C9
    h = h ^ ((h >> 32) & 0xFFFFFFFF)
    h = h * 0x2127599BF4325C37
    h = h ^ ((h >> 29) & 0x7FFFFFFFF)
    return (h & 0x3FFFF).float() / 262143.0, ((h >> 18) & 0x3FFFF).float() / 262143.0, ((h >> 36) & 0x3FFFF).float() / 262143.0


FURROW_CROSS = 0.35
UNRESOLVED_ROUGHNESS = 0.14  # what the furrows' slopes add to the main lobe when the map cannot draw them (calibration)
UNRESOLVED_SEBUM = 0.35


@dataclass
class Cells:
    first: torch.Tensor   # distance to the nearest seed, in texels of the stretched metric
    second: torch.Tensor
    third: torch.Tensor
    walls: torch.Tensor   # 0..1 the depth this wall has, from its two cells
    junction: torch.Tensor  # 0..1 a value shared by the texels around one junction, to choose which junctions open
    aligned: torch.Tensor   # 0..1 how nearly the wall between the two nearest cells runs along the plateaus' stretch


def _cells(shape: tuple[int, int], cell: float, axis: torch.Tensor, stretch: torch.Tensor, warp: torch.Tensor, seed: int) -> Cells:
    """The three nearest seeds of a jittered grid at every texel. `axis` (h, w, 2) is the direction plateaus stretch along, by `stretch` (h, w)."""
    device = axis.device
    h, w = shape
    y, x = torch.meshgrid(torch.arange(h, dtype=torch.float32, device=device), torch.arange(w, dtype=torch.float32, device=device), indexing="ij")
    x, y = x + warp[0], y + warp[1]
    ci, cj = torch.floor(x / cell).long(), torch.floor(y / cell).long()
    # the stretch makes a seed further than the grid's own neighbours the nearest, so the search widens with it
    reach = 2 + int(math.ceil(float(stretch.max()) - 1.0))
    best = torch.full((3, h, w), 1e9, device=device)
    amp = torch.ones((3, h, w), device=device)
    ident = torch.zeros((3, h, w), dtype=torch.long, device=device)
    towards = torch.zeros((2, 2, h, w), device=device)  # where the two nearest seeds lie from the texel
    for dj in range(-reach, reach + 1):
        for di in range(-reach, reach + 1):
            i, j = ci + di, cj + dj
            a, b, c = _hash01(i, j, seed)
            dx = (i.float() + 0.12 + 0.76 * a) * cell - x
            dy = (j.float() + 0.12 + 0.76 * b) * cell - y
            along = dx * axis[..., 0] + dy * axis[..., 1]
            across = -dx * axis[..., 1] + dy * axis[..., 0]
            d = torch.sqrt((along / stretch) ** 2 + across ** 2)
            cid = (i * 65537 + j) & 0x3FFFFFFF
            # insert into the sorted three
            for k in range(3):
                closer = d < best[k]
                old_d, old_a, old_i = best[k].clone(), amp[k].clone(), ident[k].clone()
                best[k] = torch.where(closer, d, old_d)
                amp[k] = torch.where(closer, c, old_a)
                ident[k] = torch.where(closer, cid, old_i)
                d, c, cid = torch.where(closer, old_d, d), torch.where(closer, old_a, c), torch.where(closer, old_i, cid)
                if k < 2:
                    old_x, old_y = towards[k, 0].clone(), towards[k, 1].clone()
                    towards[k, 0] = torch.where(closer, dx, old_x)
                    towards[k, 1] = torch.where(closer, dy, old_y)
                    dx, dy = torch.where(closer, old_x, dx), torch.where(closer, old_y, dy)
    junction, _, _ = _hash01(ident.sum(dim=0) & 0xFFFFF, (ident[0] ^ ident[1] ^ ident[2]) & 0xFFFFF, seed + 5)
    walls = torch.sqrt((0.45 + 0.55 * amp[0]) * (0.45 + 0.55 * amp[1]))
    # a wall runs across the line between its two seeds
    gx, gy = towards[1, 0] - towards[0, 0], towards[1, 1] - towards[0, 1]
    length = torch.sqrt(gx * gx + gy * gy).clamp_min(1e-6)
    aligned = ((-gy * axis[..., 0] + gx * axis[..., 1]) / length) ** 2
    return Cells(best[0], best[1], best[2], walls, junction, aligned)


def _pores_at_junctions(meet: np.ndarray, tp: np.ndarray, spacing_mm: float, pores_cm2: np.ndarray, area_mm2: np.ndarray, depth_mm: np.ndarray, seed: int) -> np.ndarray:
    """The pore depth (mm): the junctions are found as the blobs where a third seed is nearly as near as the first, and each opens with the chance that
    makes the site's density exact, whatever the number of junctions came out."""
    labels, count = label(meet < 0.12 * spacing_mm)
    out = np.zeros(meet.shape, np.float32)
    if not count:
        return out
    rows, cols = np.nonzero(labels)
    which = labels[rows, cols] - 1
    where = np.bincount(which, minlength=count)
    y = (np.bincount(which, rows, minlength=count) / where).astype(np.int64)
    x = (np.bincount(which, cols, minlength=count) / where).astype(np.int64)
    rng = np.random.default_rng(seed + 977)
    area_of_one = float((1.0 / tp ** 2).sum()) / count  # mm^2 of skin per junction here
    opens = rng.random(count) < (pores_cm2[y, x] / 100.0) * area_of_one
    if not opens.any():
        return out
    y, x = y[opens], x[opens]
    size = np.exp(rng.normal(0.0, 0.25, len(y)))  # pore areas vary log-normally within a site
    marks = np.ones(meet.shape, bool)
    marks[y, x] = False
    distance, (near_y, near_x) = distance_transform_edt(marks, return_indices=True)
    index = np.full(meet.shape, -1, np.int64)
    index[y, x] = np.arange(len(y))
    of = index[near_y, near_x]
    radius = np.sqrt(area_mm2 * size[of] / math.pi).clip(1e-3)
    u = (distance / tp / radius).clip(0.0, 1.0)
    return (depth_mm * size[of] ** 0.35 * (1.0 - u * u) ** 2).astype(np.float32)


def _furrows(shape: tuple[int, int], tp: torch.Tensor, axis: torch.Tensor, stretch: torch.Tensor, spacing_mm: float, depth_mm: torch.Tensor, width_mm: torch.Tensor,
             pores_cm2: torch.Tensor, pore_area_mm2: torch.Tensor, pore_depth_mm: torch.Tensor, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The relief at one plateau size: furrow depth and pore depth (mm, positive into the skin)."""
    device = tp.device
    mean_tp = float(tp.median())
    cell = spacing_mm * mean_tp
    rng = np.random.default_rng(seed)
    warp = torch.stack([torch.as_tensor(_smooth_noise(shape, 0.8 * cell, rng), device=device) for _ in range(2)]) * 0.22 * cell
    primary = _cells(shape, cell, axis, stretch, warp, seed)
    gap = (primary.second - primary.first) * 0.5 / tp  # mm from the wall
    # two tiers: walls along the skin lines are the deep furrows, the cross walls shallow (30-70 against 10-25 micrometres); even walls read as cracked mud
    tier = FURROW_CROSS + (1.0 - FURROW_CROSS) * primary.aligned
    furrow = depth_mm * primary.walls * tier * torch.exp(-gap / width_mm.clamp_min(1e-3))
    # the plateau is a slight pillow between its furrows
    furrow = furrow - 0.22 * depth_mm * (1.0 - torch.exp(-gap / (0.32 * spacing_mm)))
    fine_cell = 0.42 * cell
    fine = _cells(shape, fine_cell, axis, torch.ones_like(stretch), warp * 0.55, seed + 11)
    fine_gap = (fine.second - fine.first) * 0.5 / tp
    furrow = furrow + 0.30 * depth_mm * fine.walls * torch.exp(-fine_gap / (0.55 * width_mm.clamp_min(1e-3)))
    pores = _pores_at_junctions(((primary.third - primary.first) / tp).cpu().numpy(), tp.cpu().numpy(), spacing_mm, pores_cm2.cpu().numpy(), pore_area_mm2.cpu().numpy(), pore_depth_mm.cpu().numpy(), seed)
    pores = torch.as_tensor(pores, device=device)
    return furrow, pores


# ------------------------------------------------------------------------------------------------------------------- the bake

def bake(texels: U.Texels, atlas: U.Atlas, V: np.ndarray, F: np.ndarray, R: U.Regions, *, scale: float, seed: int = 0,
         controls: Mapping[str, Mapping[str, float]] | None = None, depth_scale: float = 1.0, roughness_wrinkle: float = 0.08) -> dict[str, np.ndarray]:
    """The micro maps of a window or tile set of `texels` (`scale` texels per UV tile unit: the `size / (u1 - u0)` of the window, or `size`).
    Returns float32 maps (tiles, h, w): `displacement` (mm, 0 at the surface, negative into it), `roughness` (Cycles roughness of the main lobe),
    `sebum` (weight of the oil-film lobe), `pores` (count mask of pore centres' cups, 0..1) and `texels_per_mm`."""
    table = site_table(controls)
    tiles, h, w = texels.face.shape
    ok = texels.face >= 0
    tpm_face, axis_uv = face_texel_frames(atlas, V, F, R, scale)
    face = np.where(ok, texels.face, 0)
    site_id = np.where(ok, atlas.face_site[face], U.SITE_ID["stray"])
    tpm = np.where(ok, tpm_face[face], 1.0).astype(np.float32)
    axis = axis_uv[face]  # (tiles, h, w, 2)
    names = list(U.SITES)
    cols = lambda attr: np.array([getattr(table[n], attr) for n in names], np.float32)
    out_disp = np.zeros((tiles, h, w), np.float32)
    out_rough = np.zeros((tiles, h, w), np.float32)
    out_sebum = np.zeros((tiles, h, w), np.float32)
    out_pores = np.zeros((tiles, h, w), np.float32)
    rough_site, sebum_site = cols("roughness"), cols("sebum")
    device = _device()
    levels = np.unique(np.round(cols("wrinkle_spacing_mm") / 0.05) * 0.05)
    levels = levels[levels > 0]
    for t in range(tiles):
        rng = np.random.default_rng(seed * 1009 + t)
        mask = ok[t]
        if not mask.any():
            continue
        sid = site_id[t]
        tp = tpm[t]
        mean_tp = float(np.median(tp[mask]))
        tp_t = torch.as_tensor(np.maximum(tp, 1e-3), device=device)
        # plateaus stretch around the limb (or across the trunk) by 1 / tan(angle), up to what skin shows at a flexure
        ax = axis[t].astype(np.float32)
        circ = torch.as_tensor(np.stack([-ax[..., 1], ax[..., 0]], axis=-1), device=device)
        stretch = torch.as_tensor(1.0 / np.tan(np.radians(np.maximum(cols("angle_deg")[sid], 5.0))), device=device).clamp(1.0, 2.6)
        depth = np.zeros((h, w), np.float32)
        pore_depth = np.zeros((h, w), np.float32)
        spacing = np.round(cols("wrinkle_spacing_mm")[sid] / 0.05) * 0.05
        as_t = lambda attr: torch.as_tensor(cols(attr)[sid], device=device)
        weight_sum = np.zeros((h, w), np.float32)
        for level, spacing_mm in enumerate(levels):
            where = (spacing == spacing_mm) & mask
            if not where.any() or spacing_mm * mean_tp < 3.0:
                continue
            furrow, pores = _furrows((h, w), tp_t, circ, stretch, float(spacing_mm), as_t("wrinkle_depth_mm") * depth_scale, as_t("wrinkle_width_mm"),
                                     as_t("pores_cm2"), as_t("pore_area_mm2"), as_t("pore_depth_mm") * depth_scale, seed * 131 + t * 17 + level)
            # blended across site borders over about a millimetre, so plateau size changes without a seam
            share = gaussian_filter(where.astype(np.float32), max(1.0, mean_tp))
            depth += share * furrow.cpu().numpy()
            pore_depth += share * pores.cpu().numpy()
            weight_sum += share
        total = np.maximum(weight_sum, 1e-3)
        depth, pore_depth = depth / total * (weight_sum > 1e-3), pore_depth / total * (weight_sum > 1e-3)
        # relief too fine for these texels is still there: its slopes widen the highlight, and the oil film sits broken in its furrows
        drawn = np.clip(weight_sum, 0.0, 1.0)
        relief = np.maximum(depth, 0.0) + pore_depth
        # a fine relief at a few microns, and a slow swell of tens of microns, seen in grazing light only
        fine = (0.003 * _smooth_noise((h, w), max(0.08 * mean_tp, 0.7), rng) + 0.004 * _smooth_noise((h, w), max(0.4 * mean_tp, 0.7), rng) + 0.012 * _smooth_noise((h, w), max(3.0 * mean_tp, 0.7), rng)) * depth_scale
        disp = -(depth + pore_depth) + fine
        disp[~mask] = 0.0
        out_disp[t] = disp
        out_pores[t] = np.clip(pore_depth / max(float(pore_depth.max()), 1e-6), 0, 1)
        sebum = sebum_site[sid] * np.clip(1.0 + 0.4 * _smooth_noise((h, w), max(6.0 * mean_tp, 0.7), rng), 0.0, 2.0) * (UNRESOLVED_SEBUM + (1.0 - UNRESOLVED_SEBUM) * drawn)
        rough = rough_site[sid] + roughness_wrinkle * np.clip(relief / max(float(relief.max()), 1e-6), 0, 1) - 0.12 * sebum + UNRESOLVED_ROUGHNESS * (1.0 - drawn)
        out_sebum[t] = np.where(mask, np.clip(sebum, 0, 1), 0.0)
        out_rough[t] = np.where(mask, np.clip(rough, 0.12, 0.9), 0.0)
    return {"displacement": out_disp, "roughness": out_rough, "sebum": out_sebum, "pores": out_pores, "texels_per_mm": tpm}


def normal_map(displacement_mm: np.ndarray, texels_per_mm: np.ndarray) -> np.ndarray:
    """Tangent-space normals (0..1 encoded; array rows grow with v) from the height in mm: the gradient per mm is the per-texel
    difference times the texels per mm (the charts are conformal, so one scale serves both axes)."""
    gy, gx = np.gradient(displacement_mm.astype(np.float32), axis=(-2, -1))
    s = np.maximum(texels_per_mm, 1e-3)
    n = np.stack([-gx * s, -gy * s, np.ones_like(gx)], axis=-1)  # rows grow with v: write the image flipped for tools that put v = 0 at the bottom
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return n * 0.5 + 0.5
