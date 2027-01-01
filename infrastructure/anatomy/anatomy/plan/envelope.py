"""The soft-tissue envelope: the fat surface as a smooth field sampled on a grid (docs/design.md §6 steps 5–6,
spec/soft-tissue.md §2, spec/geometry.md §1).

Subcutaneous fat does not lie on the muscles like paint: it fills the hollows between them and rounds what it covers, so its
outer surface is no offset of the tissue. The envelope (plan data: the fat kind's meta `envelope`) makes it in four passes over
a regular grid of `voxel_mm`:

1. the tissue (bones, muscles and volumes) is sampled: its sign everywhere, its value within `NEAR` voxels of its surface. Left
   out: the bones a volume `encloses`, the muscles of the `under.muscle_groups` (they lie under the volumes tagged
   `under.within_tags`, the face's envelope, and the body clips them `under.cover_mm` inside it: the measured depths hold
   the muscle as well), and the `exact` groups' parts: the volumes whose surface is authored to measured depths (the face's envelope, the lids,
   the lips) or whose folds must stay (the breasts). Those keep the analytic fat (`fat.fat_node`) and are blended into the
   envelope by their group's `blend_mm` (anatomy/plan/body.py);
2. every voxel takes the segment of its nearest bone. A segment (`segments`) is the bones that hang from its `roots` joints
   (a base id takes both sides, and the segment is one per side) down to another segment's root; every other bone is the
   `default` segment's. A segment may instead be volumes (`volume_tags`: one instance per volume side): the voxels within its
   `reach_mm` of those volumes are its own, whatever bone is nearest (the breasts: closed on their own, so the fold under each
   stays a fold);
3. each segment's tissue is closed (anatomy/plan/fascia.py) by its deep-fascia sleeve r_c = `closing_mm`, or ½ the local fat
   thickness where that is larger (dilated, then eroded: the hollows narrower than that fill), each half on its own where the segment says `split`, so the grooves on the
   midline stay (the spine's furrow, the natal cleft, the cleavage); the cavities left inside are filled; then each segment is
   opened by its `opening_mm` (eroded, then dilated: the specks, splinters and fibre ends standing off the closed tissue are
   cut, or the fat held over the fascia would carry every one to the skin). The signed distance to
   that envelope, offset 1 mm outward and with the myology's grooves cut in, is the fascia field E (`Envelope.fascia`), sub-voxel
   where the envelope is the tissue's own surface (a boundary voxel is projected onto the tissue along its gradient, never
   onto tissue the opening cut), so gentle slopes do not terrace, then smoothed by `FASCIA_SIGMA` voxels (the fat is held
   over it: a voxel step or a cut end left in it would reach the skin);
4. the fat surface is E less the fat thickness (anatomy/plan/fat.py) times the segment's `fat_scale`, at least the segment's
   `cover_mm` (the soft tissue every finger, toe and shin has however thin its fat; a smooth maximum), smoothed by a Gaussian of
   σ = 0.3·t held between half the segment's `smooth_mm` and all of it, keeping the share (1 − α(t)) of the fascia's own relief
   (anatomy/plan/skin.py `fat_surface`); the scale and the cover blend across segments over `blend_mm`. Smoothing shrinks a sharp ridge with little
   fat over it (the spine, the shin), so the fat keeps at least `min_cover_mm` over the envelope (a smooth minimum of
   `CONTAIN_K`): the tissue stays inside its fat.

The result is a `field.Grid` (trilinear), the fat layer, which the body offsets by the skin thickness and carves
(anatomy/plan/body.py). `Envelope.refat(thickness)` redoes step 4 alone over the same fascia (seconds, not minutes): the inverse
fit changes the depot amplitudes and re-reads the skin. Inside `field.differentiable()` the grid carries the derivatives of the analytic fat (`fat.fat_node`
with the same scales) at the same points, so the mold's Jacobian sees the dials move the surface.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from scipy import ndimage

from . import field as F
from .fascia import Groove, close_segments, edt_3d_gpu, edt_3d_gpu_tensors, grooves_of, local_radii, settings as fascia_settings, sliding_plane  # noqa: F401
from .schema import Plan, PlanError

BLOCK = 8  # voxels per side of a sampling block
REACH = 1.5  # × a block's half diagonal (+ 2 voxels): a block whose centre is farther from zero than this is all one side
BATCH_POINTS = 1 << 17  # grid nodes per field evaluation
NEAR = 2.0  # voxels: the tissue's value is kept this close to its surface (the sub-voxel distance reads it)
LABEL_COARSE = 2  # voxels per cell of the segment labels' grid
BAND = 100.0  # mm: the depth field is sub-voxel, and the fat thickness read, this close to the envelope
PAD = 15.0  # mm of grid beyond the largest fat offset and smoothing reach
SPREAD = 3.0  # how many σ a smoothing reaches
CONTAIN_K = 2.0  # mm: the smooth minimum that keeps the smoothed fat over the envelope
COVER_K = 1.0  # mm: the smooth maximum of the fat thickness and a segment's cover
DEPTH_CHUNK = 1 << 22  # band voxels per sub-voxel pass (bounded memory)
PLANE = 3.0  # voxels: within this the sub-voxel distance is across the surface point's tangent plane
REFINE = 2  # hops toward the nearest surface point (`depth_field`)
FASCIA_SIGMA = 1.0  # voxels: the fascia field's smoothing (the closing's voxel steps and the opening's cut ends rounded off)
CUT_REACH = 2  # voxels: around tissue the opening cut, the tissue's own surface is not the fascia's (`depth_field` reads voxels)
Progress = Callable[[str, int, int], None]


@dataclass(frozen=True)
class Segment:
    id: str  # instance: thigh_L
    base: str  # record: thigh
    side: str | None
    closing: float  # mm
    smooth: float  # mm (σ)
    scale: float  # fat thickness multiplier
    split: bool
    cover: float = 0.0  # mm: the least soft tissue over the envelope
    reach: float = 0.0  # mm: how far from its volumes a volume segment's voxels lie
    opening: float = 0.0  # mm: protrusions of the closed tissue narrower than twice this are cut (anatomy/plan/fascia.py)


@dataclass
class Envelope:
    node: F.Grid  # the fat surface
    lo: np.ndarray  # grid origin (mm)
    h: float  # voxel (mm)
    segments: list[Segment]
    labels: np.ndarray  # segment index per cell of the label grid (LABEL_COARSE voxels per cell)
    fascia: F.Grid | None = None  # the sliding plane: the signed distance to the fascia (grooves cut in)
    seconds: dict[str, float] = field(default_factory=dict)
    maps: dict[str, np.ndarray] = field(default_factory=dict)  # the per-cell segment scale, smooth and cover (label grid)
    min_cover: float = 0.0  # mm: the least fat over the fascia (the spec's `min_cover_mm`)
    carrier: Callable[[F.Scalar], F.Node] | None = None

    def refat(self, thickness: F.Scalar, progress: Progress | None = None) -> F.Grid:
        """Step 4 again over this fascia with another fat thickness field: the new fat surface grid (and its carrier)."""
        if self.fascia is None or not self.maps:
            raise ValueError("This envelope keeps no fascia to lay new fat on.")
        E = self.fascia.values.numpy()
        tick = None if progress is None else (lambda done, total: progress("envelope: smoothing", done, total))
        return _fat_grid(E, self.lo, self.h, thickness, self.maps, self.min_cover, self.carrier, tick)

    def segment_at(self, p: np.ndarray) -> np.ndarray:
        """The segment index at world points (N, 3) mm (the nearest bone's segment)."""
        hc = self.h * LABEL_COARSE
        i = np.clip(np.round((np.asarray(p, np.float64) - self.lo) / hc).astype(np.int64), 0, np.array(self.labels.shape) - 1)
        return self.labels[i[:, 0], i[:, 1], i[:, 2]]


# ---------------------------------------------------------------------------------------------------------------- the spec


def envelope_spec(plan: Plan) -> Mapping[str, Any] | None:
    """The plan's envelope (the fat kind's meta `envelope`), or None: the fat is then the analytic offset (fat.fat_node)."""
    spec = (plan.meta.get("fat") or {}).get("envelope")
    return spec if spec is not None else None


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def validate_spec(plan: Plan) -> list[str]:
    """What is wrong with the plan's envelope, in words (none when it has none)."""
    spec = envelope_spec(plan)
    if spec is None:
        return []
    where = "fat envelope"
    if not isinstance(spec, Mapping):
        return [f"{where}: an object with voxel_mm, blend_mm, default and segments."]
    issues = []
    if not _num(spec.get("voxel_mm")) or not 0.5 <= spec["voxel_mm"] <= 5.0:
        issues.append(f"{where}: voxel_mm is a size from 0.5 to 5 mm.")
    if not _num(spec.get("blend_mm")) or spec["blend_mm"] <= 0:
        issues.append(f"{where}: blend_mm is a positive distance (how far a segment's smoothing and scale blend).")
    if not _num(spec.get("min_cover_mm", 0.0)) or spec.get("min_cover_mm", 0.0) < 0:
        issues.append(f"{where}: min_cover_mm is a distance of 0 or more.")
    under = spec.get("under") or {}
    if not isinstance(under, Mapping):
        issues.append(f"{where}: under is an object of muscle_groups, volume_tags, within_tags and cover_mm.")
        under = {}
    for key in ("muscle_groups", "volume_tags", "within_tags"):
        v = under.get(key, [])
        if not isinstance(v, list) or not all(isinstance(g, str) for g in v):
            issues.append(f"{where}: under.{key} lists names.")
    if (under.get("muscle_groups") or under.get("volume_tags")) and not under.get("within_tags"):
        issues.append(f"{where}: under.within_tags names the volumes the under muscles lie in.")
    if not _num(under.get("cover_mm", 0.0)) or under.get("cover_mm", 0.0) < 0:
        issues.append(f"{where}: under.cover_mm is a distance of 0 or more.")
    exact = spec.get("exact", [])
    if not isinstance(exact, list):
        issues.append(f"{where}: exact lists groups of volume tags with a blend_mm.")
    else:
        for i, g in enumerate(exact):
            tags = g.get("volume_tags") if isinstance(g, Mapping) else None
            if not isinstance(tags, list) or not tags or not all(isinstance(t, str) for t in tags):
                issues.append(f"{where}: exact[{i}].volume_tags lists volume tags.")
            if not isinstance(g, Mapping) or not _num(g.get("blend_mm")) or g["blend_mm"] < 0:
                issues.append(f"{where}: exact[{i}].blend_mm is a blend radius of 0 or more.")
    segs = spec.get("segments")
    if not isinstance(segs, list) or not segs:
        return issues + [f"{where}: segments lists the body's segments."]
    ids = set()
    for i, rec in enumerate(segs):
        at = f"{where} segment {rec.get('id', i)!r}" if isinstance(rec, Mapping) else f"{where} segment {i}"
        if not isinstance(rec, Mapping) or not isinstance(rec.get("id"), str) or not rec["id"]:
            issues.append(f"{at}: needs a string id.")
            continue
        if rec["id"] in ids:
            issues.append(f"{at}: the id is used twice.")
        ids.add(rec["id"])
        roots = rec.get("roots", [])
        if not isinstance(roots, list) or not all(isinstance(r, str) for r in roots):
            issues.append(f"{at}: roots lists joint ids (a root the plan lacks claims no bone).")
        tags = rec.get("volume_tags", [])
        if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
            issues.append(f"{at}: volume_tags lists volume tags.")
        elif tags and roots:
            issues.append(f"{at}: a segment is its roots' bones or its volumes, not both.")
        for key in ("cover_mm", "reach_mm", "opening_mm"):
            if not _num(rec.get(key, 0.0)) or rec.get(key, 0.0) < 0:
                issues.append(f"{at}: {key} is a distance of 0 or more.")
        for key in ("closing_mm", "smooth_mm"):
            if not _num(rec.get(key)) or rec[key] < 0:
                issues.append(f"{at}: {key} is a distance of 0 or more.")
        if not _num(rec.get("fat_scale", 1.0)) or rec.get("fat_scale", 1.0) <= 0:
            issues.append(f"{at}: fat_scale is a positive multiplier.")
        if not isinstance(rec.get("split", False), bool):
            issues.append(f"{at}: split is true or false.")
    default = spec.get("default")
    if default not in ids:
        issues.append(f"{where}: default names one of the segments.")
    elif any(isinstance(r, Mapping) and r.get("id") == default and (r.get("roots") or r.get("volume_tags")) for r in segs):
        issues.append(f"{where}: the default segment {default!r} takes every bone no root claims; it has no roots or volumes.")
    return issues


def segments(plan: Plan, skel, volumes: Mapping[str, Any] | None = None
             ) -> tuple[list[Segment], dict[str, int], dict[int, list[F.Node]]]:
    """The segment instances, each bone instance's segment index (the segment whose root is the nearest joint above it), and
    each volume segment instance's volume fields (from `volumes`, the body's volumes by id; none without them)."""
    spec = envelope_spec(plan)
    issues = validate_spec(plan)
    if spec is None or issues:
        raise PlanError("; ".join(issues) or "The plan has no fat envelope.")
    out: list[Segment] = []
    index: dict[str, int] = {}

    def add(rec: Mapping[str, Any], side: str | None) -> int:
        sid = f"{rec['id']}_{side}" if side else rec["id"]
        if sid not in index:
            index[sid] = len(out)
            out.append(Segment(sid, rec["id"], side, float(rec["closing_mm"]), float(rec["smooth_mm"]),
                               float(rec.get("fat_scale", 1.0)), bool(rec.get("split", False)), float(rec.get("cover_mm", 0.0)),
                               float(rec.get("reach_mm", 0.0)), float(rec.get("opening_mm", 0.0))))
        return index[sid]

    root_of: dict[str, int] = {}
    by_id = {}
    for rec in spec["segments"]:
        by_id[rec["id"]] = rec
        for base in rec.get("roots", []):
            for jid, jrec in plan.kind("joints").items():
                if jrec.get("base") == base:
                    root_of[jid] = add(rec, jrec.get("side"))
    default = add(by_id[spec["default"]], None)
    owned: dict[int, list[F.Node]] = {}
    for rec in spec["segments"]:
        tags = set(rec.get("volume_tags", []))
        for vid, v in (volumes or {}).items() if tags else ():
            if set(v.tags) & tags and "carve" not in v.tags:
                owned.setdefault(add(rec, v.side), []).append(v.node)
    parent_bone = {c: p for p, cs in skel.children.items() for c in cs}
    bone_seg: dict[str, int] = {}
    for b in skel.bones:
        cur, seg = b, None
        while cur is not None and cur in skel.parent_joint:
            j = skel.parent_joint[cur]
            if j in root_of:
                seg = root_of[j]
                break
            cur = parent_bone.get(cur)
        bone_seg[b] = default if seg is None else seg
    return out, bone_seg, owned


def under_groups(plan: Plan) -> tuple[set[str], set[str], float]:
    """The muscle groups the envelope leaves out, the tags of the volumes they lie in, and how far inside those the body
    clips them (mm)."""
    under = (envelope_spec(plan) or {}).get("under") or {}
    return set(under.get("muscle_groups", [])), set(under.get("within_tags", [])), float(under.get("cover_mm", 0.0))


def under_volume_tags(plan: Plan) -> set[str]:
    """The tags of the volumes clipped inside the `within_tags` volumes like the under muscles (the buccal fat pad under the
    face's envelope: the envelope's measured depths already hold it, so it shapes the inside, never the skin)."""
    return set(((envelope_spec(plan) or {}).get("under") or {}).get("volume_tags", []))


def exact_groups(plan: Plan) -> list[tuple[set[str], float]]:
    """The groups of volumes composed analytically: (their volume tags, the blend radius into the envelope)."""
    spec = envelope_spec(plan) or {}
    return [(set(g["volume_tags"]), float(g["blend_mm"])) for g in spec.get("exact", [])]


# ---------------------------------------------------------------------------------------------------------------- sampling


def _eval(node: F.Node, pts: np.ndarray, band: float) -> np.ndarray:
    with torch.no_grad():
        p = torch.from_numpy(np.ascontiguousarray(pts, np.float32)).to(F.default_device())
        return F.evaluate(node, p, band).cpu().numpy()


def _morton(b: np.ndarray) -> np.ndarray:
    key = np.zeros(len(b), np.int64)
    for bit in range(16):
        for axis in range(3):
            key |= ((b[:, axis].astype(np.int64) >> bit) & 1) << (3 * bit + axis)
    return key


def sample(node: F.Node, lo: np.ndarray, n: np.ndarray, h: float, tick: Callable[[int, int], None] | None = None
           ) -> tuple[np.ndarray, np.ndarray]:
    """The node on the grid: inside (bool) everywhere, and its value within NEAR voxels of its surface (NaN elsewhere).
    Blocks of BLOCK³ voxels whose centre lies farther from zero than they reach are one side whole; the rest are evaluated
    node by node, nearby blocks together (Z order: each call is a compact region, so the unions cull)."""
    B = BLOCK
    nb = -(-n // B)
    bi = np.indices(nb).reshape(3, -1).T
    centres = lo + (bi * B + (B - 1) / 2.0) * h
    reach = REACH * (B - 1) / 2.0 * h * math.sqrt(3.0) + 2 * h
    dc = np.concatenate([_eval(node, centres[s:s + BATCH_POINTS], reach + h) for s in range(0, len(centres), BATCH_POINTS)])
    full = (dc < -reach).reshape(tuple(nb))
    inside = np.repeat(np.repeat(np.repeat(full, B, 0), B, 1), B, 2)[:n[0], :n[1], :n[2]].copy()
    D = np.full(tuple(n), np.nan, np.float32)
    active = bi[np.abs(dc) <= reach]
    active = active[np.argsort(_morton(active))]
    off = np.indices((B, B, B)).reshape(3, -1).T
    per = max(1, BATCH_POINTS // (B ** 3))
    near = NEAR * h
    for s in range(0, len(active), per):
        idx = (active[s:s + per, None, :] * B + off[None]).reshape(-1, 3)
        idx = idx[(idx < n).all(1)]
        v = _eval(node, lo + idx * h, near + h)
        inside[idx[:, 0], idx[:, 1], idx[:, 2]] = v < 0
        keep = np.abs(v) <= near
        k = idx[keep]
        D[k[:, 0], k[:, 1], k[:, 2]] = v[keep]
        if tick is not None:
            tick(min(s + per, len(active)), len(active))
    return inside, D


def label_grid(bones: Mapping[str, F.Node], origins: Mapping[str, np.ndarray], bone_seg: Mapping[str, int], lo: np.ndarray,
               n: np.ndarray, h: float) -> np.ndarray:
    """The segment of every cell of the label grid (LABEL_COARSE voxels per cell): the segment of its nearest bone (each bone
    sampled on that grid, its origin a seed so the smallest bones count)."""
    hc = h * LABEL_COARSE
    nc = -(-n // LABEL_COARSE)
    lab = np.full(tuple(nc), -1, np.int16)
    for b, node in bones.items():
        blo, bhi = (F._vec(x).numpy() for x in node.bounds())
        i0 = np.clip(np.floor((blo - lo) / hc).astype(int), 0, nc - 1)
        i1 = np.clip(np.ceil((bhi - lo) / hc).astype(int) + 1, 1, nc)
        if (i1 <= i0).any():
            continue
        ax = [np.arange(i0[a], i1[a]) for a in range(3)]
        I = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
        v = _eval(node, lo + I * hc, hc)
        I = I[v < 0]
        lab[I[:, 0], I[:, 1], I[:, 2]] = bone_seg[b]
        o = np.clip(np.round((origins[b] - lo) / hc).astype(int), 0, nc - 1)
        if lab[o[0], o[1], o[2]] < 0:
            lab[o[0], o[1], o[2]] = bone_seg[b]
    if (lab < 0).all():
        raise PlanError("No bone lies on the envelope's grid.")
    ind = edt_3d_gpu(lab < 0, return_distances=False, return_indices=True)
    return lab[tuple(ind)]


def claim_volumes(labels: np.ndarray, owned: Mapping[int, Sequence[F.Node]], segs: Sequence[Segment], lo: np.ndarray,
                  h: float) -> np.ndarray:
    """The label grid with every cell within a volume segment's reach of its volumes given to that segment."""
    hc = h * LABEL_COARSE
    nc = np.array(labels.shape)
    out = labels.copy()
    for si, nodes in owned.items():
        reach = segs[si].reach
        node = F.Union(list(nodes))
        blo, bhi = (F._vec(x).numpy() for x in node.bounds())
        i0 = np.clip(np.floor((blo - reach - lo) / hc).astype(int), 0, nc - 1)
        i1 = np.clip(np.ceil((bhi + reach - lo) / hc).astype(int) + 1, 1, nc)
        if (i1 <= i0).any():
            continue
        I = np.stack(np.meshgrid(*[np.arange(i0[a], i1[a]) for a in range(3)], indexing="ij"), -1).reshape(-1, 3)
        v = _eval(node, lo + I * hc, reach + hc)
        I = I[v < reach]
        out[I[:, 0], I[:, 1], I[:, 2]] = si
    return out


def fine(coarse: np.ndarray, n: np.ndarray) -> np.ndarray:
    """A label grid's values on the voxel grid (each voxel its cell's)."""
    c = LABEL_COARSE
    return np.repeat(np.repeat(np.repeat(coarse, c, 0), c, 1), c, 2)[:n[0], :n[1], :n[2]]


# ---------------------------------------------------------------------------------------------------------------- distance


def _gather(a: np.ndarray, I: np.ndarray) -> np.ndarray:
    n = np.array(a.shape)
    J = np.clip(I, 0, n[:, None] - 1)
    return a[J[0], J[1], J[2]]


def _projected(b: np.ndarray, D: np.ndarray, tissue: np.ndarray, closed: np.ndarray, lo: np.ndarray, h: float
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For boundary voxels b (3, m) of the envelope: the point on the tissue's surface nearest each (its centre moved along
    the tissue's gradient by its value), the surface's unit normal there, and whether that holds (the voxel is the tissue's
    own, not the closing's, with its value and its neighbours' known)."""
    d = _gather(D, b)
    g = np.empty((3, b.shape[1]), np.float32)
    for a in range(3):
        e = np.zeros((3, 1), np.int64)
        e[a] = 1
        g[a] = (_gather(D, b + e) - _gather(D, b - e)) / (2 * h)
    g2 = (g * g).sum(0)
    own = (_gather(tissue, b) == _gather(closed, b)) & np.isfinite(d) & np.isfinite(g2) & (g2 > 0.25) & (np.abs(d) <= 1.5 * h)
    with np.errstate(invalid="ignore", divide="ignore"):
        g = np.where(own[None], g, 0.0)
        p = lo[:, None] + b * h - (np.where(own, d / g2, 0.0))[None] * g
        nrm = g / np.sqrt(np.where(own, g2, 1.0))[None]
    return p, nrm, own


def _projected_gpu(b: torch.Tensor, D: torch.Tensor, tissue: torch.Tensor, closed: torch.Tensor,
                   lo: torch.Tensor, h: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n0, n1, n2 = D.shape
    b0 = torch.clamp(b[0], 0, n0 - 1)
    b1 = torch.clamp(b[1], 0, n1 - 1)
    b2 = torch.clamp(b[2], 0, n2 - 1)
    d = D[b0, b1, b2].to(torch.float64)
    inv2h = 1.0 / (2.0 * h)
    gx = (D[torch.clamp(b0 + 1, 0, n0 - 1), b1, b2].to(torch.float64) - D[torch.clamp(b0 - 1, 0, n0 - 1), b1, b2].to(torch.float64)) * inv2h
    gy = (D[b0, torch.clamp(b1 + 1, 0, n1 - 1), b2].to(torch.float64) - D[b0, torch.clamp(b1 - 1, 0, n1 - 1), b2].to(torch.float64)) * inv2h
    gz = (D[b0, b1, torch.clamp(b2 + 1, 0, n2 - 1)].to(torch.float64) - D[b0, b1, torch.clamp(b2 - 1, 0, n2 - 1)].to(torch.float64)) * inv2h
    g = torch.stack([gx, gy, gz], dim=0)
    g2 = (g * g).sum(0)
    own = (tissue[b0, b1, b2] == closed[b0, b1, b2]) & torch.isfinite(d) & torch.isfinite(g2) & (g2 > 0.25) & (torch.abs(d) <= 1.5 * h)
    g = torch.where(own[None], g, torch.zeros_like(g))
    safe_g2 = torch.where(own, g2, torch.ones_like(g2))
    scale = torch.where(own, d / safe_g2, torch.zeros_like(d))
    p = lo[:, None] + b.to(torch.float64) * h - scale[None] * g
    nrm = g / torch.sqrt(safe_g2)[None]
    return p, nrm, own


def depth_field(closed: np.ndarray, tissue: np.ndarray, D: np.ndarray, lo: np.ndarray, h: float, band: float = BAND
                ) -> np.ndarray:
    """The signed distance (mm) to the envelope's boundary: the voxel distance (to the nearest voxel of the other side, less
    half a voxel), and within `band` of the boundary, where the boundary is the tissue's own, the distance to the nearest
    boundary voxel's surface point (`_projected`): across that point's tangent plane within `PLANE` voxels (exact on a plane;
    the point to point distance is off by the voxel's sideways offset squared over twice the distance), point to point
    beyond `2 × PLANE`, blended between."""
    dev = F.default_device()
    if dev.type == "cuda" and closed.size >= 4096:
        with torch.no_grad():
            closed_t = torch.from_numpy(np.ascontiguousarray(closed, dtype=bool)).to(dev)
            lo_t = torch.from_numpy(np.ascontiguousarray(lo, dtype=np.float64)).to(dev)
            E_t = torch.empty(closed.shape, dtype=torch.float32, device=dev)
            top_t = torch.tensor(closed.shape, dtype=torch.int64, device=dev)[:, None] - 1
            for side in (False, True):
                region_t = closed_t if side else ~closed_t
                dist_t, ind_t = edt_3d_gpu_tensors(region_t, sampling=h, return_distances=True, return_indices=True)
                voxel_t = dist_t - (h * 0.5)
                E_t[region_t] = -voxel_t[region_t] if side else voxel_t[region_t]
                del voxel_t
                X_t = torch.nonzero(region_t & (dist_t < band), as_tuple=True)
                del dist_t, region_t
                m_pts = X_t[0].numel()
                if m_pts > 0:
                    tissue_t = torch.from_numpy(np.ascontiguousarray(tissue, dtype=bool)).to(dev)
                    D_t = torch.from_numpy(np.ascontiguousarray(D, dtype=np.float32)).to(dev)
                    for s in range(0, m_pts, DEPTH_CHUNK):
                        Xs = (X_t[0][s:s + DEPTH_CHUNK], X_t[1][s:s + DEPTH_CHUNK], X_t[2][s:s + DEPTH_CHUNK])
                        x = lo_t[:, None] + torch.stack(Xs, dim=0).to(torch.float64) * h
                        b = ind_t[:, Xs[0], Xs[1], Xs[2]].to(torch.int64)
                        p, nrm, own = _projected_gpu(b, D_t, tissue_t, closed_t, lo_t, h)
                        for _ in range(REFINE):
                            foot = x - ((x - p) * nrm).sum(0, keepdim=True) * nrm
                            at = torch.minimum(torch.clamp(torch.round((foot - lo_t[:, None]) / h).to(torch.int64), min=0), top_t)
                            b2 = ind_t[:, at[0], at[1], at[2]].to(torch.int64)
                            p2, n2, own2 = _projected_gpu(b2, D_t, tissue_t, closed_t, lo_t, h)
                            p = torch.where(own2[None], p2, p)
                            nrm = torch.where(own2[None], n2, nrm)
                            own = own | own2
                        v = x - p
                        euclid = torch.sqrt((v * v).sum(0))
                        plane = torch.abs((v * nrm).sum(0))
                        t = torch.clamp((euclid - PLANE * h) / (PLANE * h), 0.0, 1.0)
                        exact = ((1.0 - t) * plane + t * euclid).to(torch.float32)
                        cur = E_t[Xs[0], Xs[1], Xs[2]]
                        E_t[Xs[0], Xs[1], Xs[2]] = torch.where(own, -exact if side else exact, cur)
                    del D_t, tissue_t
                del ind_t, X_t
                torch.cuda.empty_cache()
            out_e = E_t.cpu().numpy()
            del E_t, closed_t, lo_t, top_t
            torch.cuda.empty_cache()
            return out_e
    E = np.empty(closed.shape, np.float32)
    for side in (False, True):  # outside voxels (their nearest inside voxel), then inside voxels
        region = closed if side else ~closed
        dist, ind = ndimage.distance_transform_edt(region, sampling=h, return_indices=True)
        voxel = (dist - h / 2).astype(np.float32)
        E[region] = -voxel[region] if side else voxel[region]
        del voxel
        X = np.nonzero(region & (dist < band))
        del dist
        top = np.array(closed.shape)[:, None] - 1
        for s in range(0, len(X[0]), DEPTH_CHUNK):
            Xs = tuple(x[s:s + DEPTH_CHUNK] for x in X)
            x = lo[:, None] + np.stack(Xs).astype(np.float64) * h
            b = ind[:, Xs[0], Xs[1], Xs[2]].astype(np.int64)
            p, nrm, own = _projected(b, D, tissue, closed, lo, h)
            for _ in range(REFINE):
                # the nearest voxel centre can lie a terrace away on a gentle slope: hop to the boundary voxel under the
                # foot of the point on that voxel's tangent plane (the voxel there, or its own nearest of the other side)
                foot = x - ((x - p) * nrm).sum(0)[None] * nrm
                at = np.clip(np.round((foot - lo[:, None]) / h).astype(np.int64), 0, top)
                b2 = ind[:, at[0], at[1], at[2]].astype(np.int64)
                p2, n2, own2 = _projected(b2, D, tissue, closed, lo, h)
                p = np.where(own2[None], p2, p)
                nrm = np.where(own2[None], n2, nrm)
                own = own | own2
            v = x - p
            euclid = np.sqrt((v * v).sum(0))
            plane = np.abs((v * nrm).sum(0))
            t = np.clip((euclid - PLANE * h) / (PLANE * h), 0.0, 1.0)
            exact = ((1.0 - t) * plane + t * euclid).astype(np.float32)
            E[Xs] = np.where(own, -exact if side else exact, E[Xs])
        del ind, X
    return E


# ---------------------------------------------------------------------------------------------------------------- smoothing


def gaussian_filter_3d_tensor(t_3d: torch.Tensor, sigma: float, truncate: float = 3.0, inplace: bool = False) -> torch.Tensor:
    """3D Gaussian filter on a (N0, N1, N2) CUDA float32 tensor using chunked 1D convolutions (minimal peak VRAM)."""
    if sigma <= 0:
        return t_3d
    dev = t_3d.device
    radius = max(1, int(truncate * float(sigma) + 0.5))
    x = torch.arange(-radius, radius + 1, device=dev, dtype=torch.float32)
    k1d = torch.exp(-0.5 * (x / float(sigma)) ** 2)
    k1d = (k1d / k1d.sum()).view(1, 1, -1)
    n0, n1, n2 = t_3d.shape
    out = t_3d if inplace else torch.empty_like(t_3d)
    step = 64
    # Pass 2: blur along axis 2 (length n2)
    for s0 in range(0, n0, step):
        s1 = min(n0, s0 + step)
        m0 = s1 - s0
        c = t_3d[s0:s1].reshape(m0 * n1, 1, n2)
        c = torch.nn.functional.pad(c, (radius, radius), mode="replicate")
        out[s0:s1] = torch.nn.functional.conv1d(c, k1d).view(m0, n1, n2)
        del c
    # Pass 1: blur along axis 1 (length n1), updating out in-place slice by slice
    for s0 in range(0, n0, step):
        s1 = min(n0, s0 + step)
        m0 = s1 - s0
        c = out[s0:s1].permute(0, 2, 1).contiguous().view(m0 * n2, 1, n1)
        c = torch.nn.functional.pad(c, (radius, radius), mode="replicate")
        out[s0:s1] = torch.nn.functional.conv1d(c, k1d).view(m0, n2, n1).permute(0, 2, 1)
        del c
    # Pass 0: blur along axis 0 (length n0), updating out in-place slice by slice along axis 1
    for s1 in range(0, n1, step):
        s2 = min(n1, s1 + step)
        m1 = s2 - s1
        c = out[:, s1:s2, :].permute(1, 2, 0).contiguous().view(m1 * n2, 1, n0)
        c = torch.nn.functional.pad(c, (radius, radius), mode="replicate")
        out[:, s1:s2, :] = torch.nn.functional.conv1d(c, k1d).view(m1, n2, n0).permute(2, 0, 1)
        del c
    return out


def gaussian_filter_3d(arr: np.ndarray, sigma: float, truncate: float = 3.0) -> np.ndarray:
    """3D Gaussian filter matching scipy.ndimage.gaussian_filter (nearest boundary), accelerated via separable 1D conv1d on CUDA."""
    if sigma <= 0:
        return arr
    dev = F.default_device()
    if dev.type == "cuda":
        with torch.no_grad():
            t = torch.from_numpy(np.ascontiguousarray(arr, np.float32)).to(dev)
            res = gaussian_filter_3d_tensor(t, sigma, truncate=truncate, inplace=True).cpu().numpy()
            del t
            return res
    return ndimage.gaussian_filter(arr, sigma, truncate=truncate)


def _segment_values(values: Sequence[float], labels: np.ndarray, sigma_cells: float) -> np.ndarray:
    m = np.asarray(values, np.float32)[labels]
    return gaussian_filter_3d(m, sigma_cells, truncate=4.0) if sigma_cells > 0 else m


_AXIAL = frozenset({"head", "neck", "trunk", "breast"})

_PEERS: dict[str, tuple[str, ...]] = {
    "head": ("neck",),
    "neck": ("trunk", "head"),
    "trunk": ("neck", "thigh", "breast", "upper_arm"),
    "breast": ("trunk", "upper_arm"),
    "thigh": ("trunk", "shank"),
    "shank": ("thigh", "foot"),
    "foot": ("shank", "toe1", "toe2", "toe3", "toe4", "toe5", "toes"),
    "upper_arm": ("trunk", "forearm", "breast"),
    "forearm": ("upper_arm", "hand"),
    "hand": ("forearm", "finger1", "finger2", "finger3", "finger4", "finger5", "fingers"),
}


def _nonconnected_seam(segs: Sequence[Segment], labels: np.ndarray) -> np.ndarray:
    """A smooth [0, 1] weight on the coarse label grid along Voronoi boundaries between non-connected body segments."""
    m = len(segs)
    conn = np.eye(m, dtype=bool)
    for i, a in enumerate(segs):
        for j, b in enumerate(segs):
            if i == j:
                continue
            if a.base in _AXIAL and b.base in _AXIAL:
                conn[i, j] = True
                continue
            same_side = a.side is None or b.side is None or a.side == b.side
            if same_side and (b.base in _PEERS.get(a.base, ()) or a.base in _PEERS.get(b.base, ())):
                conn[i, j] = True
    seam = np.zeros(labels.shape, dtype=bool)
    for axis in range(3):
        s0 = [slice(None)] * 3
        s1 = [slice(None)] * 3
        s0[axis] = slice(None, -1)
        s1[axis] = slice(1, None)
        bad = ~conn[labels[tuple(s0)], labels[tuple(s1)]]
        seam[tuple(s0)] |= bad
        seam[tuple(s1)] |= bad
    if not seam.any():
        return np.zeros(labels.shape, dtype=np.float32)
    seam = ndimage.binary_dilation(seam, iterations=1)
    return ndimage.gaussian_filter(seam.astype(np.float32), 0.8)


def _at(coarse: np.ndarray, X: tuple[np.ndarray, ...]) -> np.ndarray:
    """A label-grid map read at voxel indices X (trilinear between the cells' centres)."""
    c = float(LABEL_COARSE)
    dev = F.default_device()
    if dev.type == "cuda" and len(X[0]) >= 1024:
        with torch.no_grad():
            ct = torch.from_numpy(np.ascontiguousarray(coarse, np.float32)).to(dev)
            n0, n1, n2 = ct.shape
            u0 = torch.clamp(torch.from_numpy(X[0].astype(np.float32)).to(dev) / c, 0.0, float(n0 - 1))
            u1 = torch.clamp(torch.from_numpy(X[1].astype(np.float32)).to(dev) / c, 0.0, float(n1 - 1))
            u2 = torch.clamp(torch.from_numpy(X[2].astype(np.float32)).to(dev) / c, 0.0, float(n2 - 1))
            i0 = torch.clamp(u0.to(torch.int64), 0, max(0, n0 - 2))
            i1 = torch.clamp(u1.to(torch.int64), 0, max(0, n1 - 2))
            i2 = torch.clamp(u2.to(torch.int64), 0, max(0, n2 - 2))
            f0 = u0 - i0.to(torch.float32)
            f1 = u1 - i1.to(torch.float32)
            f2 = u2 - i2.to(torch.float32)
            i0p = torch.clamp(i0 + 1, 0, n0 - 1)
            i1p = torch.clamp(i1 + 1, 0, n1 - 1)
            i2p = torch.clamp(i2 + 1, 0, n2 - 1)
            c00 = ct[i0, i1, i2] * (1.0 - f0) + ct[i0p, i1, i2] * f0
            c01 = ct[i0, i1, i2p] * (1.0 - f0) + ct[i0p, i1, i2p] * f0
            c10 = ct[i0, i1p, i2] * (1.0 - f0) + ct[i0p, i1p, i2] * f0
            c11 = ct[i0, i1p, i2p] * (1.0 - f0) + ct[i0p, i1p, i2p] * f0
            c0 = c00 * (1.0 - f1) + c10 * f1
            c1 = c01 * (1.0 - f1) + c11 * f1
            return (c0 * (1.0 - f2) + c1 * f2).cpu().numpy()
    coords = np.stack([x.astype(np.float32) / c for x in X])
    return ndimage.map_coordinates(coarse, coords, order=1, mode="nearest").astype(np.float32)


def smooth_field(G: np.ndarray, sigma: np.ndarray, radii: Sequence[float], h: float, X: tuple[np.ndarray, ...],
                 tick: Callable[[int, int], None] | None = None) -> np.ndarray:
    """G blurred by a Gaussian whose σ (mm) varies over the voxels X: blurs at the segments' radii, blended at each voxel
    between the two radii around its own (elsewhere G as it is)."""
    levels = sorted({0.0, *(float(r) for r in radii)})
    out = G.copy()
    if len(levels) == 1:
        return out
    dev = F.default_device()
    if dev.type == "cuda" and G.size >= 4096:
        with torch.no_grad():
            G_t = torch.from_numpy(np.ascontiguousarray(G, np.float32)).to(dev)
            X_t = tuple(torch.from_numpy(x.astype(np.int64)).to(dev) for x in X)
            s_t = torch.clamp(torch.from_numpy(np.ascontiguousarray(sigma, np.float32)).to(dev), levels[0], levels[-1])
            acc_t = torch.zeros(len(X[0]), dtype=torch.float32, device=dev)
            for k, lv in enumerate(levels):
                if tick is not None:
                    tick(k, len(levels))
                w_t = torch.zeros_like(s_t)
                if k:
                    prev = levels[k - 1]
                    w_t = torch.where((s_t > prev) & (s_t <= lv), (s_t - prev) / (lv - prev), w_t)
                else:
                    w_t = torch.where(s_t <= lv, torch.ones_like(s_t), w_t)
                if k + 1 < len(levels):
                    nxt = levels[k + 1]
                    w_t = torch.where((s_t >= lv) & (s_t < nxt), (nxt - s_t) / (nxt - lv), w_t)
                if not bool((w_t > 0).any()):
                    continue
                blurred_t = G_t if lv <= 0 else gaussian_filter_3d_tensor(G_t, lv / h, truncate=SPREAD)
                acc_t += w_t * blurred_t[X_t]
                del blurred_t
            if tick is not None:
                tick(len(levels), len(levels))
            out[X] = acc_t.cpu().numpy()
            return out
    acc = np.zeros(len(X[0]), np.float32)
    s = np.clip(sigma.astype(np.float32), levels[0], levels[-1])
    for k, lv in enumerate(levels):
        if tick is not None:
            tick(k, len(levels))
        w = np.zeros_like(s)
        if k:
            prev = levels[k - 1]
            w = np.where((s > prev) & (s <= lv), (s - prev) / (lv - prev), w)
        else:
            w = np.where(s <= lv, 1.0, w)
        if k + 1 < len(levels):
            nxt = levels[k + 1]
            w = np.where((s >= lv) & (s < nxt), (nxt - s) / (nxt - lv), w)
        if not (w > 0).any():
            continue
        blurred = G if lv <= 0 else gaussian_filter_3d(G, lv / h, truncate=SPREAD)
        acc += w * blurred[X]
        del blurred
    if tick is not None:
        tick(len(levels), len(levels))
    out[X] = acc
    return out


def smooth_max(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    """A smooth maximum of two fields (at most k·ln 2 above the larger)."""
    return -smooth_min(-a, -b, k)


def smooth_min(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    """The exponential smooth minimum of two fields (k mm; at most k·ln 2 below the smaller)."""
    m = np.minimum(a, b)
    return (m - k * np.log1p(np.exp(-np.abs(a - b) / k))).astype(np.float32)


# ---------------------------------------------------------------------------------------------------------------- the envelope


def grid_mesh(values: np.ndarray, origin: np.ndarray, h: float, stride: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """The zero surface of a grid of signed values (negative inside; a bool mask counts as inside where True) as a mesh (vertices
    in world mm, triangles), every `stride`-th node read: what the live view shows of a step that works on a grid."""
    from skimage.measure import marching_cubes

    v = values[::stride, ::stride, ::stride]
    v = np.where(v, -1.0, 1.0).astype(np.float32) if v.dtype == bool else np.asarray(v, np.float32)
    if v.min() >= 0.0 or v.max() <= 0.0 or min(v.shape) < 2:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    V, F_, _, _ = marching_cubes(np.pad(v, 1, constant_values=1.0), level=0.0, method="lewiner")
    return np.asarray(origin, np.float64) + (V - 1.0) * (h * stride), F_[:, ::-1].astype(np.int64)


Show = Callable[..., None]  # show(layer, name, V mm, F, replaces=None): a step's geometry on the live view


def build_envelope(plan: Plan, skel, tissue: F.Node, bones: Mapping[str, F.Node], thickness: F.Scalar,
                   carrier: Callable[[F.Scalar], F.Node] | None = None, *, voxel: float | None = None,
                   progress: Progress | None = None, volumes: Mapping[str, Any] | None = None,
                   grooves: Sequence[Groove | Mapping[str, Any]] | None = None, show: Show | None = None) -> Envelope:
    """The fat surface over `tissue` (see the module docstring); `grooves` are cut into the fascia (anatomy/plan/fascia.py). `bones` (bone instance → world field) decide the
    segments, `volumes` (the body's volumes by id) the volume segments; `thickness` is the fat thickness field;
    `carrier(scale)`, when given, makes the analytic fat over the same tissue with a thickness scale field, which carries the
    derivatives inside `field.differentiable()`. `show(layer, name, V, F, replaces=None)` sees every step as it lands: the
    tissue sampled (`fascia:tissue`), each segment's sleeve as it closes (`fascia:<segment>`), the fascia with its grooves
    (`fascia`, replacing those), then the fat surface (`fat:preview`)."""
    spec = envelope_spec(plan)
    segs, bone_seg, owned = segments(plan, skel, volumes)
    h = float(voxel or spec["voxel_mm"])
    seconds: dict[str, float] = {}
    t0 = time.monotonic()

    def lap(name: str) -> None:
        nonlocal t0
        seconds[name] = round(time.monotonic() - t0, 2)
        t0 = time.monotonic()

    def tick(stage: str):
        if progress is None:
            return None
        return lambda done, total: progress(stage, done, total)

    smax = max(s.scale for s in segs)
    reach = (thickness.max() * smax + SPREAD * max(s.smooth for s in segs) + max(s.closing for s in segs) + PAD)
    tlo, thi = (F._vec(x).numpy() for x in tissue.bounds())
    lo = np.floor((tlo - reach) / h) * h
    n = (np.ceil((thi + reach - lo) / h) + 1).astype(np.int64)
    inside, D = sample(tissue, lo, n, h, tick("envelope: sampling the tissue"))
    lap("sample")
    if show is not None:
        show("fascia", "fascia:tissue", *grid_mesh(inside, lo, h, 2))
    if progress is not None:
        progress("envelope: segments", 0, 1)
    origins = {b: skel.bones[b][:3, 3].detach().cpu().numpy().astype(np.float64) for b in bones}
    coarse = claim_volumes(label_grid(bones, origins, bone_seg, lo, n, h), owned, segs, lo, h)
    labels = fine(coarse, n)
    lap("labels")
    fcfg = fascia_settings(plan)

    def t_at(pts: np.ndarray, si: int) -> np.ndarray:
        with torch.no_grad():
            p = torch.from_numpy(np.ascontiguousarray(pts, np.float32)).to(F.default_device())
            return thickness.value(p).cpu().numpy() * segs[si].scale

    radii = local_radii(segs, inside, labels, lo, h, t_at, fcfg["close_share"])

    def closed_one(si: int, mask: np.ndarray, start: tuple[int, int, int]) -> None:
        if show is not None:
            show("fascia", f"fascia:{segs[si].id}", *grid_mesh(mask, lo + np.asarray(start) * h, h, 1 if max(mask.shape) < 160 else 2))

    closed = close_segments(inside, labels, segs, lo, h, tick("envelope: closing the segments"), radii=radii,
                            made=closed_one if show is not None else None)
    del labels
    lap("close")
    if progress is not None:
        progress("envelope: depth field", 0, 1)
    cut = inside & ~closed
    if cut.any():
        # where the opening cut tissue away, the tissue's surface there is a speck's, not the fascia's: the sub-voxel
        # distance must not read it back
        D[ndimage.binary_dilation(cut, iterations=CUT_REACH)] = np.nan
        inside = inside & closed
    del cut
    E = gaussian_filter_3d(depth_field(closed, inside, D, lo, h), FASCIA_SIGMA, truncate=3.0)
    del closed, D
    lap("depth")
    if progress is not None:
        progress("envelope: fat", 0, 1)
    X = np.nonzero(np.abs(E) < BAND)
    blend = float(spec["blend_mm"]) / (h * LABEL_COARSE)
    scale_map = _segment_values([s.scale for s in segs], coarse, blend)
    sigma_map = _segment_values([s.smooth for s in segs], coarse, blend)
    cover_map = _segment_values([s.cover for s in segs], coarse, blend)
    E = sliding_plane(E, X, lo, h, grooves_of(grooves), fcfg["offset_mm"])
    lap("fat")
    if show is not None:
        show("fascia", "fascia", *grid_mesh(E, lo, h, 2), replaces="fascia:")
    maps = {"scale": scale_map, "sigma": sigma_map, "cover": cover_map, "seam": _nonconnected_seam(segs, coarse)}
    min_cover = float(spec.get("min_cover_mm", 0.0))
    node = _fat_grid(E, lo, h, thickness, maps, min_cover, carrier, tick("envelope: smoothing"), X)
    lap("smooth")
    if show is not None:
        show("fat", "fat:preview", *grid_mesh(node.values.numpy(), lo, h, 2), replaces="fat:preview")
    return Envelope(node=node, lo=lo, h=h, segments=segs, labels=coarse, fascia=F.Grid(torch.from_numpy(E), torch.from_numpy(lo), h),
                    seconds=seconds, maps=maps, min_cover=min_cover, carrier=carrier)


def _fat_grid(E: np.ndarray, lo: np.ndarray, h: float, thickness: F.Scalar, maps: Mapping[str, Any], min_cover: float,
              carrier: Callable[[F.Scalar], F.Node] | None, tick: Callable[[int, int], None] | None,
              X: tuple[np.ndarray, ...] | None = None) -> F.Grid:
    """Step 4: the fat surface grid over the fascia E (the segment maps of the label grid scale the thickness, floor it at the
    cover and cap the rounding), the tissue kept `min_cover` inside; the carrier (the analytic fat with the same scales) carries
    the derivatives."""
    cache = maps.setdefault("_cache", {}) if isinstance(maps, dict) else None
    if X is None:
        if cache is not None and cache.get("shape") == E.shape and "X" in cache:
            X = cache["X"]
        else:
            X = np.nonzero(np.abs(E) < BAND)
            if cache is not None:
                cache["X"] = X
    pts = lo + np.stack(X, 1).astype(np.float64) * h
    T = np.empty(len(pts), np.float32)
    with torch.no_grad():
        dev = F.default_device()
        for s in range(0, len(pts), 1 << 18):
            p = torch.from_numpy(pts[s:s + (1 << 18)].astype(np.float32)).to(dev)
            T[s:s + (1 << 18)] = thickness.value(p).cpu().numpy()
    del pts
    E_band = E[X].copy()
    if cache is not None and cache.get("band_n") == len(X[0]):
        scale_x, cover_x, sigma_x = cache["scale_x"], cache["cover_x"], cache["sigma_x"]
        seam_x = cache.get("seam_x")
    else:
        scale_x, cover_x, sigma_x = _at(maps["scale"], X), _at(maps["cover"], X), _at(maps["sigma"], X)
        seam_x = _at(maps["seam"], X) if "seam" in maps else None
        if cache is not None:
            cache.update(band_n=len(X[0]), scale_x=scale_x, cover_x=cover_x, sigma_x=sigma_x, seam_x=seam_x)
    thick = smooth_max(scale_x * T, cover_x, COVER_K)
    del T
    from .skin import fat_surface
    G = fat_surface(E, X, thick, h, sigma_x, tick, cache=cache)
    if seam_x is not None:
        w_seam = np.clip(seam_x, 0.0, 1.0) * np.clip((E_band - 4.0) / 4.0, 0.0, 1.0)
        floor_val = np.maximum(E_band - thick, 2.5)
        G[X] = np.where((E_band > 4.0) & (G[X] < floor_val), (1.0 - w_seam) * G[X] + w_seam * floor_val, G[X])
    del thick
    E_floor = cache.get("detail", E_band) if cache is not None else E_band
    G[X] = smooth_min(G[X], np.minimum(E_band, E_floor) - min_cover, CONTAIN_K)
    node = F.Grid(torch.from_numpy(G), torch.from_numpy(lo), h)
    if carrier is not None:
        scale_grid = F.Grid(torch.from_numpy(maps["scale"]), torch.from_numpy(lo), h * LABEL_COARSE)
        smax = float(np.max(maps["scale"])) if maps["scale"].size else 1.0
        node.carrier = carrier(F.Fn(lambda p: scale_grid.sample(p) * thickness.value(p), thickness.max() * smax))
    return node
