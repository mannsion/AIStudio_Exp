"""The fascia: the sliding plane under the fat (docs/design.md §6 step 1, §5.2).

Per body segment the tissue (bones, muscles, organs) is closed by the segment's deep-fascia sleeve, r_c = the larger of its
`closing` (the plan's radius: the deep fascia bridges the gaps between the muscles of a limb or the trunk, whatever fat lies on
it) and `close_share` · t_local (where the fat is thick it fills wider hollows still; `local_radii`), each half on its own
where the segment says `split` (the spine's furrow, the natal cleft, the
cleavage), then opened by the segment's `opening` (eroded and dilated by it over the whole closed tissue around the segment:
a sleeve bridges no speck, splinter or stray fibre end narrower than twice that standing off the closed tissue, and the fat is
held over the fascia, so whatever the fascia kept would show through the skin), and offset by `offset_mm` (the plane lies a
millimetre outside the tissue). The signed distance to it, with the grooves carved in, is the fascia field the fat is
subtracted from (anatomy/plan/envelope.py, anatomy/plan/skin.py).

Grooves are the tension lines the myology produces (the intermuscular clefts, the linea alba, the rectus inscriptions, the
deltoid septa): `{id, points (n, 3) world mm, width_mm, depth_mm}`. Each cuts a smooth trough into the fascia, its depth falling
as a cosine across the width (`groove_depth`); the distance across is measured along the surface, so a groove reads the same at
every depth under it. A lean body's skin shows them (little fat to round them); a thick fat layer smooths them away.

Plan data (the fascia kind's meta `sliding_plane`, plans/<species>/fascia/sliding_plane.json): `close_share`, `offset_mm`. All
UNVERIFIED modelling values.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from scipy import ndimage

from . import field as F
from .schema import Plan

def _edt_1d_cuda(f: torch.Tensor, need_idx: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact 1D parabolic envelope `min_p ((q - p)^2 + f[p, m])` on CUDA for `f` of shape `(N, M)`."""
    N, M = f.shape
    dev = f.device
    coords = torch.arange(N, device=dev, dtype=torch.float32)
    dist2 = (coords[:, None] - coords[None, :]) ** 2  # (N, N): [q, p]
    out_d = torch.empty((N, M), device=dev, dtype=torch.float32)
    idx_dtype = torch.int16 if N < 32767 else torch.int32
    out_q = torch.empty((N, M), device=dev, dtype=idx_dtype) if need_idx else None
    B = max(1, (1 << 24) // max(N * N, 1))
    for m0 in range(0, M, B):
        m1 = min(M, m0 + B)
        vals = dist2[:, :, None] + f[None, :, m0:m1]
        if need_idx:
            mn, idx = torch.min(vals, dim=1)
            out_d[:, m0:m1] = mn
            out_q[:, m0:m1] = idx.to(idx_dtype)
        else:
            out_d[:, m0:m1] = torch.amin(vals, dim=1)
        del vals
    return out_d, out_q


def edt_3d_gpu_tensors(
    mask_t: torch.Tensor,
    sampling: float = 1.0,
    return_distances: bool = True,
    return_indices: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Exact 3D Euclidean Distance Transform on CUDA via 3-pass separable parabolic envelope."""
    dev = mask_t.device
    n0, n1, n2 = mask_t.shape
    idx_dtype = torch.int16 if max(n0, n1, n2) < 32767 else torch.int32
    if not bool(mask_t.any()):
        dist = torch.zeros((n0, n1, n2), dtype=torch.float32, device=dev) if return_distances else None
        if return_indices:
            g0 = torch.arange(n0, dtype=idx_dtype, device=dev)[:, None, None].expand(n0, n1, n2)
            g1 = torch.arange(n1, dtype=idx_dtype, device=dev)[None, :, None].expand(n0, n1, n2)
            g2 = torch.arange(n2, dtype=idx_dtype, device=dev)[None, None, :].expand(n0, n1, n2)
            ind = torch.stack([g0, g1, g2], dim=0)
            return (dist, ind) if return_distances else ind
        return dist

    f0 = torch.where(mask_t, 1e20, 0.0).to(torch.float32).reshape(n0, n1 * n2)
    d0, q0 = _edt_1d_cuda(f0, return_indices)
    del f0

    f1 = d0.view(n0, n1, n2).permute(1, 0, 2).contiguous().view(n1, n0 * n2)
    del d0
    d1, q1 = _edt_1d_cuda(f1, return_indices)
    del f1

    if return_indices and q0 is not None and q1 is not None:
        idx1_after1 = q1.view(n1, n0, n2).permute(1, 0, 2).contiguous()
        del q1
        idx0_after1 = torch.empty((n0, n1, n2), dtype=idx_dtype, device=dev)
        q0_3d = q0.view(n0, n1, n2)
        for s0 in range(0, n0, 64):
            s1 = min(n0, s0 + 64)
            idx0_after1[s0:s1] = torch.gather(q0_3d[s0:s1], 1, idx1_after1[s0:s1].to(torch.int64))
        del q0, q0_3d

    f2 = d1.view(n1, n0, n2).permute(2, 1, 0).contiguous().view(n2, n0 * n1)
    del d1
    d2, q2 = _edt_1d_cuda(f2, return_indices)
    del f2

    dist_out = None
    if return_distances:
        dist_out = d2.view(n2, n0, n1).permute(1, 2, 0).contiguous()
        torch.sqrt_(dist_out)
        if sampling != 1.0:
            dist_out.mul_(float(sampling))
    del d2

    if return_indices and q2 is not None:
        ind_out = torch.empty((3, n0, n1, n2), dtype=idx_dtype, device=dev)
        ind_out[2].copy_(q2.view(n2, n0, n1).permute(1, 2, 0))
        del q2
        for s0 in range(0, n0, 64):
            s1 = min(n0, s0 + 64)
            i2 = ind_out[2, s0:s1].to(torch.int64)
            ind_out[1, s0:s1] = torch.gather(idx1_after1[s0:s1], 2, i2)
            ind_out[0, s0:s1] = torch.gather(idx0_after1[s0:s1], 2, i2)
            del i2
        del idx1_after1, idx0_after1
        return (dist_out, ind_out) if return_distances else ind_out
    return dist_out


def edt_3d_gpu(
    mask: np.ndarray,
    sampling: float = 1.0,
    return_distances: bool = True,
    return_indices: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Drop-in GPU replacement for scipy.ndimage.distance_transform_edt."""
    dev = F.default_device()
    if dev.type == "cuda" and mask.ndim == 3 and mask.size >= 4096:
        with torch.no_grad():
            mask_t = torch.from_numpy(np.ascontiguousarray(mask, dtype=bool)).to(dev)
            res = edt_3d_gpu_tensors(mask_t, sampling=sampling, return_distances=return_distances, return_indices=return_indices)
            del mask_t
            if return_distances and return_indices:
                out = res[0].cpu().numpy(), res[1].cpu().numpy()
            else:
                out = res.cpu().numpy()
            del res
            if mask.size >= (1 << 20):
                torch.cuda.empty_cache()
            return out
    return ndimage.distance_transform_edt(mask, sampling=sampling, return_distances=return_distances, return_indices=return_indices)


OFFSET_MM = 1.0  # the plane lies this far outside the tissue
CLOSE_SHARE = 0.5  # r_c = this × the local fat thickness
SAMPLES = 4096  # boundary voxels of a segment that read its local thickness
PRUNE_CHUNK = 1 << 16  # points per groove distance pass
GROOVE_BELOW = 2.0  # mm: grooves shift the field this far inside the fascia ...
GROOVE_ABOVE = 90.0  # ... and this far outside it (the fat surface lies within the thickest fat of it)


@dataclass(frozen=True)
class Groove:
    id: str
    points: np.ndarray  # (n, 3) world mm along the groove's floor line on the fascia
    width_mm: float
    depth_mm: float


def settings(plan: Plan) -> dict[str, float]:
    """The plan's sliding plane settings (`close_share`, `offset_mm`), the defaults where it gives none."""
    spec = (plan.meta.get("fascia") or {}).get("sliding_plane") or {}
    return {"close_share": float(spec.get("close_share", CLOSE_SHARE)), "offset_mm": float(spec.get("offset_mm", OFFSET_MM))}


def validate_spec(plan: Plan) -> list[str]:
    """What is wrong with the plan's sliding plane settings, in words."""
    spec = (plan.meta.get("fascia") or {}).get("sliding_plane")
    if spec is None:
        return []
    if not isinstance(spec, Mapping):
        return ["fascia sliding_plane: an object with close_share and offset_mm."]
    issues = []
    for key, lo, hi in (("close_share", 0.0, 2.0), ("offset_mm", 0.0, 5.0)):
        v = spec.get(key, lo)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
            issues.append(f"fascia sliding_plane: {key} is a number from {lo:g} to {hi:g}.")
    return issues


def grooves_of(items: Sequence[Groove | Mapping[str, Any]] | None) -> list[Groove]:
    """Grooves from records `{id, points, width_mm, depth_mm}` (or Groove objects), checked."""
    out = []
    for g in items or []:
        if isinstance(g, Groove):
            out.append(g)
            continue
        pts = np.asarray(g["points"], np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 1:
            raise ValueError(f"Groove {g.get('id')!r}: points is an (n, 3) array.")
        if not g["width_mm"] > 0 or g["depth_mm"] < 0:
            raise ValueError(f"Groove {g.get('id')!r}: width_mm is positive and depth_mm is 0 or more.")
        out.append(Groove(str(g["id"]), pts, float(g["width_mm"]), float(g["depth_mm"])))
    return out


def _polyline_distance(p: np.ndarray, pts: np.ndarray) -> np.ndarray:
    dev = F.default_device()
    if dev.type == "cuda" and len(p) >= 64:
        with torch.no_grad():
            pt = torch.from_numpy(np.ascontiguousarray(p, np.float32)).to(dev)
            gt = torch.from_numpy(np.ascontiguousarray(pts, np.float32)).to(dev)
            if len(pts) == 1:
                return torch.linalg.norm(pt - gt[0], dim=1).cpu().numpy().astype(np.float64)
            a, ab = gt[:-1], gt[1:] - gt[:-1]
            den = (ab * ab).sum(1) + 1e-12
            best = torch.empty(len(p), dtype=torch.float32, device=dev)
            step = max(1, (1 << 20) // max(len(a), 1))
            for s in range(0, len(p), step):
                q = pt[s:s + step]
                ap = q[:, None, :] - a[None]
                t = torch.clamp((ap * ab[None]).sum(-1) / den[None], 0.0, 1.0)
                d = ap - t[..., None] * ab[None]
                best[s:s + step] = torch.sqrt((d * d).sum(-1)).min(1).values
            return best.cpu().numpy().astype(np.float64)
    if len(pts) == 1:
        return np.linalg.norm(p - pts[0], axis=1)
    a, ab = pts[:-1], pts[1:] - pts[:-1]
    den = (ab * ab).sum(1) + 1e-12
    best = np.full(len(p), np.inf)
    step = max(1, PRUNE_CHUNK // len(a))
    for s in range(0, len(p), step):
        q = p[s:s + step]
        ap = q[:, None, :] - a[None]
        t = np.clip((ap * ab[None]).sum(-1) / den[None], 0.0, 1.0)
        d = ap - t[..., None] * ab[None]
        best[s:s + step] = np.sqrt((d * d).sum(-1)).min(1)
    return best


def groove_depth(p: np.ndarray, grooves: Sequence[Groove], lift: np.ndarray | None = None) -> np.ndarray:
    """How deep the grooves cut the fascia at world points p (N, 3), mm: the deepest groove's depth·½(1 + cos(π·d/(w/2))) at
    the distance d across it (0 beyond w/2). `lift` (N,) is each point's distance from the fascia surface: taken out of the
    distance (in quadrature), so d is along the surface."""
    p = np.asarray(p, np.float64)
    if not len(p) or not grooves:
        return np.zeros(len(p))
    dev = F.default_device()
    if dev.type == "cuda" and len(p) >= 256:
        with torch.no_grad():
            pt = torch.from_numpy(np.ascontiguousarray(p, np.float32)).to(dev)
            lt = torch.from_numpy(np.ascontiguousarray(lift, np.float32)).to(dev) if lift is not None else None
            lmax = float(torch.abs(lt).max().item()) if lt is not None and lt.numel() else 0.0
            out_t = torch.zeros(len(p), dtype=torch.float32, device=dev)
            for g in grooves:
                half = 0.5 * g.width_mm
                gmin = torch.from_numpy((g.points.min(0) - half - lmax).astype(np.float32)).to(dev)
                gmax = torch.from_numpy((g.points.max(0) + half + lmax).astype(np.float32)).to(dev)
                near = torch.nonzero(((pt >= gmin) & (pt <= gmax)).all(1), as_tuple=False).squeeze(1)
                if not near.numel():
                    continue
                gt = torch.from_numpy(np.ascontiguousarray(g.points, np.float32)).to(dev)
                q = pt[near]
                if len(g.points) == 1:
                    d2 = ((q - gt[0]) ** 2).sum(-1)
                else:
                    a, ab = gt[:-1], gt[1:] - gt[:-1]
                    den = (ab * ab).sum(1) + 1e-12
                    ap = q[:, None, :] - a[None]
                    t = torch.clamp((ap * ab[None]).sum(-1) / den[None], 0.0, 1.0)
                    dv = ap - t[..., None] * ab[None]
                    d2 = (dv * dv).sum(-1).min(1).values
                if lt is not None:
                    d = torch.sqrt(torch.clamp(d2 - lt[near] ** 2, min=0.0))
                else:
                    d = torch.sqrt(torch.clamp(d2, min=0.0))
                x = torch.clamp(d / half, 0.0, 1.0)
                val = float(g.depth_mm) * 0.5 * (1.0 + torch.cos(math.pi * x))
                out_t[near] = torch.maximum(out_t[near], val)
            return out_t.cpu().numpy().astype(np.float64)
    out = np.zeros(len(p))
    for g in grooves:
        half = 0.5 * g.width_mm
        near = np.nonzero(((p >= g.points.min(0) - half - (0 if lift is None else np.abs(lift).max())).all(1)
                           & (p <= g.points.max(0) + half + (0 if lift is None else np.abs(lift).max())).all(1)))[0]
        if not len(near):
            continue
        d = _polyline_distance(p[near], g.points)
        if lift is not None:
            d = np.sqrt(np.maximum(d * d - lift[near] ** 2, 0.0))
        x = np.clip(d / half, 0.0, 1.0)
        out[near] = np.maximum(out[near], g.depth_mm * 0.5 * (1.0 + np.cos(math.pi * x)))
    return out


def local_radii(segs: Sequence[Any], inside: np.ndarray, labels: np.ndarray, lo: np.ndarray, h: float,
                t_at: Callable[[np.ndarray, int], np.ndarray], share: float = CLOSE_SHARE) -> list[float]:
    """Each segment's closing radius: the segment's own `closing` (its deep-fascia sleeve), or `share` × the mean local fat
    thickness over its tissue's boundary (`t_at(points, segment index)` the thickness, mm) where that is larger; 0 where the
    segment's `closing` is 0 (a segment left open, the head)."""
    out = []
    for si, seg in enumerate(segs):
        if seg.closing <= 0:
            out.append(0.0)
            continue
        mask = inside & (labels == si)
        edge = np.argwhere(mask & ~ndimage.binary_erosion(mask))
        if not len(edge):
            out.append(0.0)
            continue
        edge = edge[np.linspace(0, len(edge) - 1, min(len(edge), SAMPLES)).astype(np.int64)]
        t = np.asarray(t_at(lo + edge * h, si), np.float64)
        out.append(float(max(share * t.mean(), seg.closing)))
    return out


CONNECTED: dict[str, tuple[str, ...]] = {
    "head": ("neck",),
    "neck": ("trunk", "head"),
    "trunk": ("neck", "thigh", "breast", "upper_arm"),
    "breast": ("trunk", "upper_arm"),
    "thigh": ("trunk", "shank"),
    "shank": ("thigh", "foot"),
    "foot": ("shank",),
    "upper_arm": ("trunk", "forearm", "breast"),
    "forearm": ("upper_arm", "hand"),
    "hand": ("forearm",),
}


def close_segments(inside: np.ndarray, labels: np.ndarray, segs: Sequence[Any], lo: np.ndarray, h: float,
                   tick: Callable[[int, int], None] | None = None, radii: Sequence[float] | None = None,
                   made: Callable[[int, np.ndarray, tuple[int, int, int]], None] | None = None) -> np.ndarray:
    """The tissue with each segment's hollows narrower than its closing radius (`radii`, else the segment's `closing`) filled
    (each half of a split segment on its own: x < 0 and x ≥ 0), then its inner cavities filled, then each segment's
    protrusions narrower than twice its `opening` cut (`open_segments`). Never smaller than the tissue where no segment
    opens. `made(segment index, closed mask of its box, the box's first voxel)` hears each half the moment it is closed."""
    n = np.array(inside.shape)
    closed = inside.copy()
    x = lo[0] + np.arange(n[0]) * h
    for si, seg in enumerate(segs):
        if tick is not None:
            tick(si, len(segs))
        r = seg.closing if radii is None else radii[si]
        if r <= 0:
            continue
        own = labels == si
        mask = inside & own
        if not mask.any():
            continue
        base = getattr(seg, "base", getattr(seg, "id", None))
        side = getattr(seg, "side", None)
        peer_bases = CONNECTED.get(base, ())
        peer_ids = [pi for pi, p in enumerate(segs)
                    if getattr(p, "base", getattr(p, "id", None)) in peer_bases
                    and (side is None or getattr(p, "side", None) in (None, side))] if peer_bases else []
        halves = [x < 0, x >= 0] if seg.split else [np.ones(n[0], bool)]
        m = int(math.ceil(r / h)) + 2
        for half in halves:
            part = mask & half[:, None, None]
            idx = np.argwhere(part.any(axis=(1, 2))), np.argwhere(part.any(axis=(0, 2))), np.argwhere(part.any(axis=(0, 1)))
            if any(len(i) == 0 for i in idx):
                continue
            a0 = np.array([max(int(i.min()) - m, 0) for i in idx])
            a1 = np.array([min(int(i.max()) + m + 1, n[a]) for a, i in enumerate(idx)])
            box = tuple(slice(a0[a], a1[a]) for a in range(3))
            # padded with open space, so the dilation never meets the box's (or the grid's) edge
            own_box = own[box]
            half_box = half[box[0]][:, None, None]
            if peer_ids:
                ctx_sub = inside[box] & np.isin(labels[box], [si, *peer_ids]) & half_box
            else:
                ctx_sub = inside[box] & own_box & half_box
            sub = np.pad(ctx_sub, m)
            grown = edt_3d_gpu(~sub, sampling=h) <= r
            shut = (edt_3d_gpu(grown, sampling=h) > r)[m:-m, m:-m, m:-m]
            shut &= own_box & half_box
            closed[box] |= shut
            if made is not None:
                made(si, shut, (int(a0[0]), int(a0[1]), int(a0[2])))
    if tick is not None:
        tick(len(segs), len(segs))
    closed = ndimage.binary_fill_holes(closed)
    return open_segments(closed, labels, segs, h)


def open_segments(closed: np.ndarray, labels: np.ndarray, segs: Sequence[Any], h: float,
                  inside: np.ndarray | None = None) -> np.ndarray:
    """`closed` with each segment's protrusions narrower than twice its `opening` (mm; none where it has none) cut away:
    eroded, then dilated by it. The opening runs over the whole closed tissue around the segment (every segment's), so no
    seam opens where two segments meet; only the segment's own voxels change."""
    out = closed
    n = np.array(closed.shape)
    for si, seg in enumerate(segs):
        r = float(getattr(seg, "opening", 0.0) or 0.0)
        if r <= 0:
            continue
        own = labels == si
        part = closed & own
        idx = [np.flatnonzero(part.any(axis=tuple(b for b in range(3) if b != a))) for a in range(3)]
        if any(len(i) == 0 for i in idx):
            continue
        m = int(math.ceil(2 * r / h)) + 2  # the opening at a voxel reads the tissue 2r around it
        box = tuple(slice(max(int(i[0]) - m, 0), min(int(i[-1]) + m + 1, int(n[a]))) for a, i in enumerate(idx))
        sub = np.pad(closed[box], m)  # open space beyond the grid's edge
        core = edt_3d_gpu(sub, sampling=h) > r
        opened = (edt_3d_gpu(~core, sampling=h) <= r)[m:-m, m:-m, m:-m]
        if inside is not None:
            opened = opened | inside[box]
        if out is closed:
            out = closed.copy()
        out[box] = np.where(own[box], opened & closed[box], out[box])
    return out


def sliding_plane(E: np.ndarray, X: tuple[np.ndarray, ...], lo: np.ndarray, h: float, grooves: Sequence[Groove] = (),
                  offset: float = OFFSET_MM) -> np.ndarray:
    """The fascia field from the closed tissue's signed distance E (mm; edited in place and returned): offset outward by
    `offset` and the grooves cut in over the band X (voxel indices)."""
    E -= np.float32(offset)
    if grooves:
        v = E[X]
        use = np.nonzero((v > -GROOVE_BELOW) & (v < GROOVE_ABOVE))[0]  # the fat surface lies outside the fascia
        at = tuple(x[use] for x in X)
        pts = lo + np.stack(at, 1).astype(np.float64) * h
        E[at] += groove_depth(pts, grooves, lift=v[use].astype(np.float64)).astype(np.float32)
    return E
