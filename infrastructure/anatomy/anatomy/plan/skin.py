"""The skin layer: thickness by region over the fat, and the creases carved into it (docs/design.md §6 step 7,
spec/soft-tissue.md §4, spec/head.md §5, spec/geometry.md §1).

Kind "skin" holds two record shapes:

- thickness regions `{id, sides, at: <point spec on the inner surface>, dims: {thickness_mm: Measure (epidermis + dermis)},
  sigma_mm}`, blended like the fat regions (anatomy/plan/fat.py `Thickness`, density-weighted RBF) with meta
  `defaults.thickness_mm` beyond every anchor's reach;
- creases `{id, sides, sex, depth_mm, width_mm, path: [point specs] | {volume, curve} | at: <point spec>}`: a narrow tube along
  the path (or, for `at`, a pocket: the navel), centred on the skin surface (the inner point lifted along the tissue normal
  by the fat and skin thickness there, then moved onto the skin itself when the body gives it: over the envelope a filled
  hollow puts the skin further out) with `width_mm` across the surface and `depth_mm` into it, the depth limited to
  `LIFT_LIMIT` of the fat and skin above the tissue so a crease never cuts into muscle. A `{volume, curve}` path is a curve a
  volume generator returned (the breast's inframammary fold); when that volume is not built the crease is not either.

`fat_surface` is the fat's outer surface from the fascia field: fascia distance less the thickness t(x), smoothed by a Gaussian
of σ = 0.3·t (fat rounds what it covers) while the residual (1 − α(t)) of the detail the smoothing took out is put back, α
the local fat fraction clamp(t / 12 mm): a lean body shows the fascia's relief (the grooves), a soft one is smooth.

`skin_node` offsets the fat layer by the thickness and subtracts the creases (smoothed by `CREASE_K`); anatomy/plan/body.py
carves the fat with the same creases, so the fat stays inside the skin in a fold.
"""
from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from . import field as F
from .body import point_spec_issues, points_at
from .fat import Thickness
from .resolve import Resolved
from .schema import Plan, PlanError
from .skeleton import Skeleton

Tensor = torch.Tensor
CREASE_K = 0.35  # mm: smooth carve of a crease
LIFT_LIMIT = 0.65  # a crease reaches at most this share of the fat + skin above the tissue
END_TAPER = 0.15  # a crease tube's depth at its two ends, as a share of its depth
SNAP_BAND = 60.0  # mm: how far from the skin a crease's lifted point may lie to be moved onto it
SNAP_STEP = 15.0  # mm: the largest move per projection step
SIGMA_SHARE = 0.8  # the fat's rounding: a Gaussian of this share of the local thickness (held to the segment's smooth_mm band)
ALPHA_MM = 5.0  # the fat fraction α = t / ALPHA_MM (at most 1): the thickness at which the fascia's relief is fully rounded off
# (0.3 and 12 mm left about half of a muscle belly's relief in the skin of a 21 % woman: a 40 mm wave under σ 7 mm keeps 55 %;
# under σ 12 mm 17 %: a fit young body reads smooth, with the relief only as soft hints)
LEVELS = 5  # blur radii the variable smoothing blends between
DETAIL_SIGMA_MM = 3.0  # the relief a thin fat layer keeps is the fascia blurred this much: muscle definition, never voxel specks


def _is_crease(rec: Mapping[str, Any]) -> bool:
    return "depth_mm" in rec


def validate_records(plan: Plan) -> list[str]:
    """What is wrong with the skin records, in words."""
    issues = []
    recs = plan.bases("skin")
    if any(not _is_crease(r) for r in recs.values()) and "thickness_mm" not in ((plan.meta.get("skin") or {}).get("defaults") or {}):
        issues.append("skin: meta `defaults.thickness_mm` is missing.")
    for base, rec in recs.items():
        where = f"skin {base}"
        if _is_crease(rec):
            if "width_mm" not in rec:
                issues.append(f"{where}: a crease needs width_mm.")
            path = rec.get("path")
            if "at" in rec:
                issues += point_spec_issues(rec["at"], f"{where}.at")
            elif isinstance(path, Mapping):
                if "volume" not in path or "curve" not in path:
                    issues.append(f"{where}: a volume path is {{volume, curve}}.")
            elif isinstance(path, list) and len(path) >= 2:
                for i, p in enumerate(path):
                    issues += point_spec_issues(p, f"{where}.path[{i}]")
            else:
                issues.append(f"{where}: a crease needs `at`, a `path` of two or more points, or a volume curve.")
        else:
            if "thickness_mm" not in (rec.get("dims") or {}) or "sigma_mm" not in rec:
                issues.append(f"{where}: a thickness region needs dims.thickness_mm and sigma_mm.")
            issues += point_spec_issues(rec.get("at"), f"{where}.at")
    return issues


def skin_thickness(plan: Plan, res: Resolved, skel: Skeleton, inner: F.Node) -> Thickness:
    """The skin thickness (epidermis + dermis, mm) over the body from the thickness regions."""
    recs = [(rid, r) for rid, r in plan.kind("skin").items() if not _is_crease(r)]
    base = ((plan.meta.get("skin") or {}).get("defaults") or {}).get("thickness_mm")
    if base is None:
        raise PlanError("The skin records need meta `defaults.thickness_mm` (the thickness beyond every region).")
    for rid, r in recs:
        if "at" not in r or "sigma_mm" not in r:
            raise PlanError(f"Skin region {rid!r} needs `at` and `sigma_mm`.")
    ids = [rid for rid, _ in recs]
    anchors = points_at(skel, inner, [(r["at"], r.get("side")) for _, r in recs])
    vals = torch.stack([res[f"{r['base']}.thickness_mm"] for _, r in recs]) if recs else torch.zeros(0, dtype=torch.float64)
    sigma = torch.stack([res.value(r["sigma_mm"]) for _, r in recs]) if recs else torch.zeros(0, dtype=torch.float64)
    return Thickness(ids, anchors, vals, sigma, float(res.value(base)))


def _normals(inner: F.Node, pts: Tensor) -> Tensor:
    g = F.gradient(inner, pts, band=SNAP_BAND)
    return g / torch.sqrt(torch.clamp((g * g).sum(-1, keepdim=True), min=1e-18))


def _pocket_frame(n: Tensor) -> Tensor:
    e = torch.eye(3, dtype=n.dtype)
    ref = torch.where(torch.abs(n[0]) < 0.9, e[0], e[2])
    e1 = ref - (ref @ n) * n
    e1 = e1 / torch.sqrt((e1 * e1).sum())
    return torch.stack([e1, torch.linalg.cross(n, e1), n], 1)


def build_creases(plan: Plan, res: Resolved, skel: Skeleton, inner: F.Node, fat_t: F.Scalar | None, skin_t: F.Scalar,
                  volumes: Mapping[str, Any], surface: F.Node | None = None, only: Sequence[str] | None = None) -> F.Node | None:
    """The union of every crease of this body's sex (None when there is none), on `surface` (the skin before its creases)
    when given; `only` keeps the creases of those ids (a sided record by its base id)."""
    nodes = []
    for cid, rec in plan.kind("skin").items():
        if not _is_crease(rec) or rec.get("sex", "both") not in ("both", res.sex) or (
                only is not None and rec.get("base", cid) not in only):
            continue
        side = rec.get("side")
        depth, width = res.value(rec["depth_mm"]), res.value(rec["width_mm"])
        pocket = "at" in rec
        is_vol_curve = False
        if pocket:
            pts = points_at(skel, inner, [(rec["at"], side)])
        else:
            path = rec.get("path")
            if isinstance(path, Mapping) and "volume" in path:
                vol = volumes.get(f"{path['volume']}_{side}" if side else path["volume"])
                if vol is None:
                    continue
                pts = (vol.meta.get("curves") or {}).get(path.get("curve"))
                if pts is None:
                    raise PlanError(f"Crease {cid!r}: volume {vol.id!r} has no curve {path.get('curve')!r}.")
                pts = pts.to(torch.float64)
                is_vol_curve = True
            elif isinstance(path, list) and len(path) >= 2:
                pts = points_at(skel, inner, [(p, side) for p in path])
            else:
                raise PlanError(f"Crease {cid!r} needs a `path` of two or more point specs, a volume curve, or `at`.")
        n = _normals(inner, pts)
        lift = skin_t.value(pts) + (0.0 if is_vol_curve else (fat_t.value(pts) if fat_t is not None else 0.0))
        on_skin = pts + n * lift[:, None]
        if not pocket and not is_vol_curve and on_skin.shape[0] >= 3:
            from .muscles import catmull_rom
            on_skin = catmull_rom(on_skin, 9)
            pts = catmull_rom(pts, 9)
            n = catmull_rom(n, 9)
            n = n / torch.sqrt(torch.clamp((n * n).sum(-1, keepdim=True), min=1e-18))
            lift = torch.sqrt(torch.clamp(((on_skin - pts) ** 2).sum(-1), min=1e-12))
        if surface is not None:
            on_skin = F.project(surface, on_skin, iterations=3 if is_vol_curve else 6, band=SNAP_BAND,
                                step_limit=2.0 if is_vol_curve else SNAP_STEP)
            if not pocket and on_skin.shape[0] >= 5:
                for _ in range(3 if is_vol_curve else 2):
                    on_skin[1:-1] = 0.25 * on_skin[:-2] + 0.5 * on_skin[1:-1] + 0.25 * on_skin[2:]
                on_skin = F.project(surface, on_skin, iterations=2 if is_vol_curve else 4, band=SNAP_BAND, step_limit=1.5)
            n = _normals(surface, on_skin)
            lift = torch.sqrt(torch.clamp(((on_skin - pts) ** 2).sum(-1), min=1e-12))
        deep = torch.minimum(depth.expand(on_skin.shape[0]), LIFT_LIMIT * lift)
        if pocket:
            r_z = torch.maximum(deep[0], torch.tensor(2.0, dtype=deep.dtype, device=deep.device))
            node = F.Ellipsoid(on_skin[0] + n[0] * (r_z - deep[0]), torch.stack([0.5 * width, 0.6 * width, r_z]), R=_pocket_frame(n[0]))
        else:
            k = on_skin.shape[0]
            if k >= 5:
                s = torch.linspace(-1.0, 1.0, k, dtype=deep.dtype)
                profile = END_TAPER + (1.0 - END_TAPER) * torch.clamp(1.0 - s ** 4, min=0.0)
            else:
                profile = torch.ones(k, dtype=deep.dtype)
                profile[0] = profile[-1] = END_TAPER
            indent = (0.85 if surface is not None else 1.0) * deep * profile
            r_n = torch.maximum(indent, torch.full_like(indent, 3.0))
            node = F.Tube(on_skin + n * (r_n - indent)[:, None], r_n, (0.5 * width).expand(k), up=n)
        nodes.append(node.named(cid, layer="crease"))
    return F.Union(nodes).named("creases", layer="crease") if nodes else None


def skin_node(fat_node: F.Node, thickness: F.Scalar, creases: F.Node | None = None) -> F.Node:
    """The skin layer: the fat offset by the skin thickness, the creases carved in."""
    s = F.Offset(fat_node, thickness)
    if creases is not None:
        s = F.Subtract(s, creases, k=CREASE_K)
    return s.named("skin", layer="skin")


def fat_surface(fascia: np.ndarray, X: tuple[np.ndarray, ...], t: np.ndarray, h: float, sigma_cap: np.ndarray | None = None,
                tick: Callable[[int, int], None] | None = None, share: float = SIGMA_SHARE, alpha_mm: float = ALPHA_MM,
                cache: dict[str, Any] | None = None) -> np.ndarray:
    """The fat surface field (signed distance, mm) on the grid of `fascia` (the fascia's signed distance, which it leaves as
    it is): S = fascia − t over the band voxels X (t (len X,) the fat thickness there), smoothed by σ = share·t held between
    half `sigma_cap` and `sigma_cap` where given (the segment's `smooth_mm`: thin fat still rounds a little, thick fat no more
    than the segment allows), plus the fascia's own relief (1 − α)·(F₃ − F_σ) with α = clamp(t / alpha_mm, 0, 1): F₃ the fascia
    blurred by `DETAIL_SIGMA_MM`, F_σ by the same σ as the fat. A lean region keeps its muscle definition and nothing else: the
    relief taken from S itself carried the thickness field's narrow bumps too (the bony-prominence floors came through thin fat as
    rows of pegs along the shins, knees, neck and spine) and the voxel specks of the fascia."""
    from .envelope import SPREAD, gaussian_filter_3d, gaussian_filter_3d_tensor, smooth_field

    t = np.asarray(t, np.float32)
    S = fascia.copy()
    S[X] = fascia[X] - t
    sigma = share * t
    if sigma_cap is not None:
        sigma = np.clip(sigma, 0.55 * sigma_cap, sigma_cap)
    top = float(sigma.max()) if sigma.size else 0.0
    if top <= 0.0:
        return S
    radii = list(np.linspace(0.0, top, LEVELS + 1)[1:])
    smooth = smooth_field(S, sigma, radii, h, X, tick)
    alpha = np.clip(t / alpha_mm, 0.0, 1.0)

    def _interp_levels(s_arr: np.ndarray, lvs: list[float], bmap: Mapping[float, np.ndarray]) -> np.ndarray:
        s_c = np.clip(s_arr.astype(np.float32), lvs[0], lvs[-1])
        acc = np.zeros(len(X[0]), np.float32)
        for k, lv in enumerate(lvs):
            w = np.zeros_like(s_c)
            if k:
                prev = lvs[k - 1]
                w = np.where((s_c > prev) & (s_c <= lv), (s_c - prev) / (lv - prev), w)
            else:
                w = np.where(s_c <= lv, 1.0, w)
            if k + 1 < len(lvs):
                nxt = lvs[k + 1]
                w = np.where((s_c >= lv) & (s_c < nxt), (nxt - s_c) / (nxt - lv), w)
            if (w > 0).any():
                acc += w * bmap[round(float(lv), 4)]
        return acc

    levels = sorted({0.0, *(float(r) for r in radii), *( [float(top * 1.4142)] if sigma_cap is not None else [] )})
    if cache is not None and cache.get("shape") == fascia.shape and len(X[0]) == cache.get("n"):
        detail_x = cache["detail"]
        blurred_map: dict[float, np.ndarray] = cache["blurred"]
        for lv in levels:
            key = round(float(lv), 4)
            if key not in blurred_map:
                blurred_map[key] = fascia[X] if lv <= 0 else gaussian_filter_3d(fascia, lv / h, truncate=SPREAD)[X]
        fascia_smooth_x = _interp_levels(sigma, levels, blurred_map)
        fascia_smooth2_x = _interp_levels(sigma * 1.4142, levels, blurred_map) if sigma_cap is not None else fascia_smooth_x
        relief = detail_x - fascia_smooth_x
    else:
        dev = F.default_device()
        if dev.type == "cuda" and fascia.size >= 4096:
            with torch.no_grad():
                f_t = torch.from_numpy(np.ascontiguousarray(fascia, np.float32)).to(dev)
                X_t = tuple(torch.from_numpy(x.astype(np.int64)).to(dev) for x in X)
                detail_x = gaussian_filter_3d_tensor(f_t, DETAIL_SIGMA_MM / h, truncate=3.0)[X_t].cpu().numpy()
                blurred_map = {}
                for lv in levels:
                    key = round(float(lv), 4)
                    blurred_map[key] = fascia[X] if lv <= 0 else gaussian_filter_3d_tensor(f_t, lv / h, truncate=SPREAD)[X_t].cpu().numpy()
                if cache is not None:
                    cache.update(shape=fascia.shape, n=len(X[0]), detail=detail_x, blurred=blurred_map)
                fascia_smooth_x = _interp_levels(sigma, levels, blurred_map)
                fascia_smooth2_x = _interp_levels(sigma * 1.4142, levels, blurred_map) if sigma_cap is not None else fascia_smooth_x
                relief = detail_x - fascia_smooth_x
                del f_t, X_t
        else:
            detail_x = gaussian_filter_3d(fascia, DETAIL_SIGMA_MM / h, truncate=3.0)[X]
            blurred_map = {}
            for lv in levels:
                key = round(float(lv), 4)
                blurred_map[key] = fascia[X] if lv <= 0 else gaussian_filter_3d(fascia, lv / h, truncate=SPREAD)[X]
            if cache is not None:
                cache.update(shape=fascia.shape, n=len(X[0]), detail=detail_x, blurred=blurred_map)
            fascia_smooth_x = _interp_levels(sigma, levels, blurred_map)
            fascia_smooth2_x = _interp_levels(sigma * 1.4142, levels, blurred_map) if sigma_cap is not None else fascia_smooth_x
            relief = detail_x - fascia_smooth_x
    detail_gain = 1.0 if sigma_cap is None else 0.25
    out = S.copy()
    out[X] = smooth[X] + detail_gain * (1.0 - alpha) * relief
    return out
