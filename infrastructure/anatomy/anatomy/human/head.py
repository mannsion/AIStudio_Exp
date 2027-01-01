"""The head zone: a lifelike adult head and face grown from the skull outward on a fine grid (docs/peak-human.md section 4.3).

`zone(build, brief, seed, h)` returns the bare head and the neck down to the box's floor as a `ZoneMesh`. No template, no scan, no
parametric head. The steps, each a field on a grid:

1. the deep layer (1 mm grid): the skull, mandible and cervical spine, the teeth and gums, the face's and neck's muscles packed to their
   volumes (`core.pack`), the fat pads (buccal, malar, orbital) and the neck's visceral core, closed into a deep envelope `E`;
2. the soft-tissue depth (`TissueDepth`): the T-Table rows of the person (mean, sex, age and the seed's offsets) are placed on the
   skull's own landmarks, the depth the deep layer already holds along each row's normal is measured, and the rest is a thickness `s(x)`
   interpolated smoothly over space (a Gaussian-process interpolant with a prior of the face's cover, not an offset of constant
   thickness): the skin is `E - s`. The interface is `TissueDepth.thickness(points)`: a skull-to-skin model trained on CT replaces it;
3. the features on the fine grid (`h`, 0.5 mm): the eyes (a globe at its Hertel protrusion, the lids as the globe's cover with the
   fissure cut through), the nose (the cartilage framework under its skin cover, nostrils carved), the lips (rolls, Cupid's bow,
   philtrum, a closed cleft), the nasolabial folds, the ears and the neck, each joined to the skin by a smooth minimum or maximum;
4. marching cubes and a light Taubin pass; the emergent measures read off the mesh (`numbers`).

Identity is a seed (`head_features.identity`). Bald: the scalp is skin on the skull.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from anatomy.human import core as C, head_features as HF
from anatomy.human.zones import ZoneMesh
from anatomy.plan import field as F

BOX_FROM_BASION = (np.array([-100.0, -127.0, -104.0]), np.array([100.0, 161.0, 132.0]))   # the zone's box about the skull's base (basion), mm
HEAD_BONES = ("frontal", "parietal_L", "parietal_R", "temporal_L", "temporal_R", "occipital", "sphenoid", "ethmoid", "nasal_L", "nasal_R", "maxilla_L", "maxilla_R",
              "lacrimal_L", "lacrimal_R", "zygomatic_L", "zygomatic_R", "palatine_L", "palatine_R", "inferior_concha_L", "inferior_concha_R", "vomer", "mandible", "hyoid",
              "c1", "c2", "c3", "c4", "c5", "c6", "c7", "t1")
NECK_CLOSE_FROM_BASION = -53.0   # below this (from basion) the deep envelope closes over the big gap between jaw and spine


@dataclass
class FaceWarp:
    """The face's height calibrated to the person: below the nasion the generator's skull is compressed by `k` down to the menton and
    shifted rigidly under it, so one ANSUR II menton-sellion length decides the face's height and every landmark, field and feature
    below the brow follows. A monotone piecewise-linear map of y."""
    y_n: float
    y_m: float
    k: float

    @property
    def y_m_out(self) -> float:
        return self.y_n - self.k * (self.y_n - self.y_m)

    def fwd(self, y):
        y = np.asarray(y, float)
        return np.where(y >= self.y_n, y, np.where(y >= self.y_m, self.y_n - self.k * (self.y_n - y), self.y_m_out - (self.y_m - y)))

    def inv(self, y):
        y = np.asarray(y, float)
        return np.where(y >= self.y_n, y, np.where(y >= self.y_m_out, self.y_n - (self.y_n - y) / self.k, self.y_m - (self.y_m_out - y)))

    def point(self, p: np.ndarray) -> np.ndarray:
        q = np.array(p, float)
        q[1] = float(self.fwd(q[1]))
        return q

    def field(self, values: torch.Tensor, grid: C.Grid) -> torch.Tensor:
        """A grid field resampled through the map (output row y takes the source at inv(y))."""
        ys = grid.lo[1] + np.arange(grid.n[1]) * grid.h
        src = (self.inv(ys) - grid.lo[1]) / grid.h
        src = np.clip(src, 0, grid.n[1] - 1)
        i0 = np.minimum(np.floor(src).astype(int), grid.n[1] - 2)
        w = torch.as_tensor((src - i0).astype(np.float32), device=values.device)[None, :, None]
        a = values.index_select(1, torch.as_tensor(i0, device=values.device))
        b = values.index_select(1, torch.as_tensor(i0 + 1, device=values.device))
        return a + (b - a) * w


@dataclass
class HeadZone(ZoneMesh):
    """A `ZoneMesh` with what the head was made of: `layers` (name -> (vertices, faces)) for the bone, the muscles and the deep
    fascia, `landmarks` the skin landmarks found on the mesh, and the person's `identity`."""
    layers: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    landmarks: dict[str, np.ndarray] = field(default_factory=dict)
    identity: Any = None


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sampler(values: torch.Tensor, grid: C.Grid):
    """Trilinear sampling of a grid field at world points (N, 3) -> (N,)."""
    lo = torch.as_tensor(grid.lo, dtype=torch.float32, device=values.device)
    top = torch.tensor(values.shape, dtype=torch.float32, device=values.device) - 1

    def at(p) -> torch.Tensor:
        u = (torch.as_tensor(p, dtype=torch.float32, device=values.device) - lo) / grid.h
        return torch.nn.functional.grid_sample(values[None, None], (u / top * 2 - 1).flip(-1)[None, None, None], align_corners=True, padding_mode="border")[0, 0, 0, 0]

    return at


def hit(at, origin, direction, t0: float, t1: float, step: float = 0.25, leaving: bool = False) -> np.ndarray | None:
    """The first zero crossing of a field along a ray (outside to inside), by marching `at`; the point, or None."""
    d = np.asarray(direction, np.float32)
    d = d / np.linalg.norm(d)
    ts = torch.arange(t0, t1, step, device=_device())
    pts = torch.as_tensor(np.asarray(origin, np.float32), device=ts.device)[None] + ts[:, None] * torch.as_tensor(d, device=ts.device)[None]
    v = at(pts)
    cross = (v[:-1] <= 0) & (v[1:] > 0) if leaving else (v[:-1] > 0) & (v[1:] <= 0)
    if not bool(cross.any()):
        return None
    i = int(torch.nonzero(cross)[0])
    f = float(-v[i] / (v[i + 1] - v[i]).clamp_min(1e-9)) if leaving else float(v[i] / (v[i] - v[i + 1]).clamp_min(1e-9))
    return (pts[i] + f * (pts[i + 1] - pts[i])).cpu().numpy().astype(np.float64)


class TissueDepth:
    """Soft-tissue depth over the skull. The T-Table rows sit on the skull; `thickness(points)` is the superficial layer beyond the deep
    envelope that makes the total depth at each row its value, interpolated by a Gaussian-process interpolant (kernel length `length`
    mm) around a prior cover. Replace this class with a learned skull-to-skin model that answers `thickness` the same way."""

    def __init__(self, rows: list[dict[str, Any]], points: np.ndarray, normals: np.ndarray, deep_at, prior: float = 3.5, length: float = 20.0, ridge: float = 1.0, floor: float = 1.5):
        self.rows, self.prior, self.length, self.floor = rows, prior, length, floor
        self.points = torch.as_tensor(points, dtype=torch.float32, device=_device())
        ts = torch.arange(0.0, 45.0, 0.25, device=self.points.device)
        m = []
        for i in range(len(points)):
            ray = self.points[i][None] + ts[:, None] * torch.as_tensor(normals[i], dtype=torch.float32, device=ts.device)[None]
            v = deep_at(ray)
            out = torch.nonzero(v > 0)
            m.append(float(ts[out[0, 0]]) if len(out) else 0.0)
        self.deep = np.asarray(m)
        self.cap_value = np.asarray([r['value'] + 1.5 for r in rows])
        want = np.asarray([r["value"] for r in rows])
        self.target = np.maximum(floor, want - self.deep)
        K = self._k(self.points, self.points) + ridge * torch.eye(len(points), device=self.points.device)
        resid = torch.as_tensor(self.target - prior, dtype=torch.float32, device=self.points.device)
        self.weights = torch.linalg.solve(K, resid)

    def cap(self, p: torch.Tensor, prior: float = 60.0, floor_weight: float = 0.02) -> torch.Tensor:
        """The most soft tissue the table allows at points: a kernel-weighted mean of the rows' values plus a millimetre and a half, none
        (a large prior) far from every row. The skin never lies farther from the bone than this, so a packed muscle cannot swell the face
        past the measured depth."""
        values = torch.as_tensor(self.cap_value, dtype=torch.float32, device=self.points.device)
        out = torch.empty(len(p), device=p.device)
        for c in range(0, len(p), 1 << 18):
            w = torch.exp(-(torch.cdist(p[c:c + (1 << 18)], self.points) ** 2) / (2.0 * 18.0 ** 2))
            out[c:c + (1 << 18)] = (w @ values + floor_weight * prior) / (w.sum(1) + floor_weight)
        return out

    def _k(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.exp(-(torch.cdist(a, b) ** 2) / (2.0 * self.length ** 2))

    def thickness(self, p: torch.Tensor, base: torch.Tensor | float | None = None) -> torch.Tensor:
        out = torch.empty(len(p), device=p.device)
        for c in range(0, len(p), 1 << 18):
            out[c:c + (1 << 18)] = self._k(p[c:c + (1 << 18)], self.points) @ self.weights
        prior = self.prior if base is None else base
        return (prior + out).clamp_min(self.floor)


def _plan_landmark(build, ref: str, side: int) -> np.ndarray:
    p = (build.skel.bones[ref][:3, 3] if ref in build.skel.bones else build.skel.landmark(ref)).detach().cpu().numpy().astype(np.float64)
    if side < 0:
        p = p * np.array([-1.0, 1.0, 1.0])
    return p


def _row_point(build, row: dict[str, Any], side: int, warp=None) -> np.ndarray:
    if "between" in row:
        a, b, t = row["between"]
        out = (1 - t) * _plan_landmark(build, a, side) + t * _plan_landmark(build, b, side)
    else:
        out = _plan_landmark(build, row["at"], side)
    return out if warp is None else warp.point(out)


def _tissue_mask(grid: C.Grid, fields: list[torch.Tensor]) -> torch.Tensor:
    out = fields[0] < 0
    for f in fields[1:]:
        out = out | (f < 0)
    return out


def zone_box(build) -> tuple[np.ndarray, np.ndarray, float]:
    """The zone's box (lo, hi) and the base's height: the head wherever the body stands, about its skull's basion."""
    ba = _plan_landmark(build, "skull.basion", 1)
    return ba + BOX_FROM_BASION[0], ba + BOX_FROM_BASION[1], float(ba[1])


def deep_layer(build, sex: str, age: float, ident, hc: float = 1.0) -> dict[str, Any]:
    """The deep layer on the coarse grid (see the module docstring, step 1): bone, packed muscle, fat pads, closed into `E`."""
    from anatomy.plan.volumes import build_volumes

    dev = _device()
    from anatomy.human.zones import local_grid
    box_lo, box_hi, base_y = zone_box(build)
    grid = local_grid(0.5 * (box_lo + box_hi), 0.5 * (box_hi - box_lo), hc)
    nodes = {q.id: q.node for q in build.tissue if q.layer == "bone"}
    names = [n for n in HEAD_BONES if n in nodes]
    bones = C.bone_field(grid, nodes, names)
    vols = build_volumes(build.plan, build.res, build.skel, F.Union([q.node for q in build.tissue]), torch.float32)
    inside = bones < 0
    extras = [v for k, v in vols.items() if k.startswith("tooth_") or k.startswith("gum_")]
    for v in extras:
        got = C.sampled(grid, v.node, 3.0)
        if got is not None:
            inside[got[0]] |= got[1] < 0
    teeth_lo = float(min(F._vec(v.node.bounds()[0])[1] for k, v in vols.items() if k.startswith("tooth_U1")))
    ms = {k: m for k, m in build.muscles.items() if m.group in ("face", "neck")}
    packed = C.pack(grid, ms, {k: float(m.target_volume_mm3) for k, m in ms.items()}, bones < 0, pad=22.0, iterations=32, taper_mm=8.0)
    inside = inside | (packed.label >= 0)
    # the fat pads and the orbit's contents (the eye's own fat: its front stays open for the globe)
    sm2 = _plan_landmark(build, "maxilla_L.supra_m2", 1)
    oc = _plan_landmark(build, "skull.orbit_center", 1)
    pts = grid.points((slice(0, grid.n[0]), slice(0, grid.n[1]), slice(0, grid.n[2])))
    for side in (1, -1):
        c = np.array([side * (sm2[0] + 7.0), sm2[1] - 1.0, sm2[2] + 6.0])
        inside |= (HF.ellipsoid(pts, c, [8.0, 13.0, 16.0]).reshape(grid.n) < 0)
    extra_sdf = []
    for side in (1, -1):
        c = np.array([side * (oc[0] + 2.0), oc[1] + 0.5, oc[2] - 5.0])
        extra_sdf.append(HF.ellipsoid(pts, c, [13.0, 13.0, 12.0]).reshape(grid.n))
    c1, c7 = _plan_landmark(build, "c1", 1), _plan_landmark(build, "c7", 1)
    core = HF.tube(pts, [[0, base_y - 39.0, c1[2] + 24.0], [0, base_y - 111.0, c7[2] + 26.0]], [22.0, 24.0]).reshape(grid.n)
    inside = inside | (core < 0) | (extra_sdf[0] < 0) | (extra_sdf[1] < 0)
    del pts
    small = C.closed_envelope(grid, inside, 6.0)
    big = C.closed_envelope(grid, inside, 16.0)
    ys = torch.arange(grid.n[1], device=grid.device, dtype=torch.float32) * grid.h + float(grid.lo[1])
    use_big = (ys < base_y + NECK_CLOSE_FROM_BASION)[None, :, None]
    closed = torch.where(use_big, big, small) | inside
    from anatomy.plan.envelope import gaussian_filter_3d_tensor
    E = C.signed_distance(grid, closed, 1.0)
    # the deep fascia is a taut sheet: its variation shorter than a few mm is screened out, the bones stay inside it
    E = torch.minimum(gaussian_filter_3d_tensor(E, 5.0 / grid.h), bones + 0.5)
    nasion_y = float(_plan_landmark(build, "skull.nasion", 1)[1])
    menton_y = float(_plan_landmark(build, "mandible.menton", 1)[1])
    target = ident.dials["face_height"]
    warp = FaceWarp(nasion_y, menton_y, float(np.clip((target - 8.0) / (nasion_y - menton_y), 0.8, 1.1)))
    E, bones = warp.field(E, grid), warp.field(bones, grid)
    packed.value = warp.field(packed.value, grid)
    packed.label = warp.field(packed.label.float(), grid).round().to(torch.int16)
    teeth_lo = float(warp.fwd(teeth_lo))
    return {"grid": grid, "bones": bones, "E": E, "packed": packed, "vols": vols, "teeth_edge_y": teeth_lo, "muscles": ms, "warp": warp, "bone_distance": C.signed_distance(grid, bones < 0, 0.0)}


def _snap(bones_at, p: np.ndarray, iterations: int = 12) -> tuple[np.ndarray, np.ndarray]:
    x = torch.as_tensor(p, dtype=torch.float32, device=_device())[None]
    g = torch.zeros(3, device=x.device)
    for _ in range(iterations):
        grad = torch.stack([(bones_at(x + e) - bones_at(x - e)) / 2.0 for e in torch.eye(3, device=x.device)], -1)[0]
        d = bones_at(x)[0]
        g = grad / grad.norm().clamp_min(1e-6)
        x = x - (d * g)[None]
    return x[0].cpu().numpy().astype(np.float64), g.cpu().numpy().astype(np.float64)


def _upsample(coarse: torch.Tensor, gc: C.Grid, gf: C.Grid, slab: int = 24) -> torch.Tensor:
    out = torch.empty(gf.n, dtype=torch.float32, device=gf.device)
    ny, nz = gf.n[1], gf.n[2]
    ys = (torch.arange(ny, device=gf.device, dtype=torch.float32) * gf.h + float(gf.lo[1]) - float(gc.lo[1])) / gc.h
    zs = (torch.arange(nz, device=gf.device, dtype=torch.float32) * gf.h + float(gf.lo[2]) - float(gc.lo[2])) / gc.h
    top = torch.tensor(coarse.shape, dtype=torch.float32, device=gf.device) - 1
    for x0 in range(0, gf.n[0], slab):
        x1 = min(gf.n[0], x0 + slab)
        xs = (torch.arange(x0, x1, device=gf.device, dtype=torch.float32) * gf.h + float(gf.lo[0]) - float(gc.lo[0])) / gc.h
        P = torch.stack(torch.meshgrid(xs, ys, zs, indexing="ij"), -1)
        out[x0:x1] = torch.nn.functional.grid_sample(coarse[None, None], (P / top * 2 - 1).flip(-1)[None], align_corners=True, padding_mode="border")[0, 0]
    return out


def _apply(S: torch.Tensor, grid: C.Grid, lo, hi, fn) -> None:
    """Replace `S` over the world box (lo, hi) by `fn(points, current)` (flat in, flat out)."""
    i0 = np.maximum(np.floor((np.asarray(lo) - grid.lo) / grid.h).astype(int), 0)
    i1 = np.minimum(np.ceil((np.asarray(hi) - grid.lo) / grid.h).astype(int) + 1, np.array(grid.n))
    if np.any(i1 <= i0):
        return
    for x0 in range(int(i0[0]), int(i1[0]), 40):
        s = (slice(x0, min(int(i1[0]), x0 + 40)), slice(int(i0[1]), int(i1[1])), slice(int(i0[2]), int(i1[2])))
        shape = tuple(q.stop - q.start for q in s)
        p = grid.points(s)
        new = fn(p, S[s].reshape(-1))
        if not bool(torch.isfinite(new).all()):
            raise ValueError(f"head feature {getattr(fn, '__name__', 'fn')} produced a non-finite field")
        S[s] = new.reshape(shape)


def _taubin(V: np.ndarray, Fc: np.ndarray, iterations: int = 6, lam: float = 0.5, mu: float = -0.53) -> np.ndarray:
    import scipy.sparse as sp

    n = len(V)
    e = np.concatenate([Fc[:, [0, 1]], Fc[:, [1, 2]], Fc[:, [2, 0]]])
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(float)
    deg = np.asarray(A.sum(1)).ravel().clip(1)
    W = sp.diags(1.0 / deg) @ A
    X = V.copy()
    for _ in range(iterations):
        X = X + lam * (W @ X - X)
        X = X + mu * (W @ X - X)
    return X


def zone(build, brief: dict[str, Any], seed: int, h: float = 0.5) -> HeadZone:
    """The bare head and neck of the person `seed` makes, for the brief's sex and age, at `h` mm."""
    sex = "F" if str(brief.get("sex", "female"))[0].lower() == "f" else "M"
    age = float(brief.get("age", 25))
    side_names = {1: "L", -1: "R"}
    ident = HF.identity(sex, age, seed)
    D = ident.dials
    dev = _device()
    box_lo, box_hi, base_y = zone_box(build)
    deep = deep_layer(build, sex, age, ident)
    warp = deep["warp"]
    gc, bones, E = deep["grid"], deep["bones"], deep["E"]
    bones_at, E_at = sampler(bones, gc), sampler(E, gc)
    rows = HF.depth_table(sex, age, ident)
    pts, nrm, used = [], [], []
    anchors: dict[str, np.ndarray] = {}
    for r in rows:
        p0 = _row_point(build, r, r["side"], warp)
        d = np.asarray(r["dir"], float) * np.array([r["side"], 1.0, 1.0])
        d = d / np.linalg.norm(d)
        p, g = _snap(bones_at, p0)
        n = g + 0.6 * d
        n = n / np.linalg.norm(n)
        pts.append(p), nrm.append(n), used.append(r)
        anchors[r["id"]] = p
    depth = TissueDepth(used, np.asarray(pts), np.asarray(nrm), E_at)
    # the neck carries more cover than the face: a prior that grows below the jaw
    pc = grid_points = None
    yy = torch.arange(gc.n[1], device=dev, dtype=torch.float32) * gc.h + float(gc.lo[1])
    S0 = torch.empty(gc.n, device=dev)
    xs = torch.arange(gc.n[0], device=dev, dtype=torch.float32) * gc.h + float(gc.lo[0])
    zs = torch.arange(gc.n[2], device=dev, dtype=torch.float32) * gc.h + float(gc.lo[2])
    for x0 in range(0, gc.n[0], 20):
        P = torch.stack(torch.meshgrid(xs[x0:x0 + 20], yy, zs, indexing="ij"), -1).reshape(-1, 3)
        prior = 3.5 + 2.0 * HF.smoothstep(-P[:, 1], -(base_y - 53.0), -(base_y - 99.0))
        s = depth.thickness(P, prior)
        skin_s = E[x0:x0 + 20].reshape(-1) - s
        trim = deep["bone_distance"][x0:x0 + 20].reshape(-1) - depth.cap(P)
        S0[x0:x0 + 20] = HF.smax(skin_s, trim, 3.0).reshape(-1, gc.n[1], gc.n[2])
    from anatomy.plan.envelope import gaussian_filter_3d_tensor as _gf
    S0 = _gf(S0, 3.5 / gc.h)
    S0_at = sampler(S0, gc)
    import os
    if os.environ.get("HEAD_DEBUG"):
        for i, r in enumerate(used):
            if r["id"] in ("euryon", "vertex", "glabella"):
                tt = torch.arange(0, 12, 2.0, device=dev)
                rr = torch.as_tensor(pts[i], dtype=torch.float32, device=dev)[None] + tt[:, None] * torch.as_tensor(nrm[i], dtype=torch.float32, device=dev)[None]
                print("DEBUG", r["id"], "S0", S0_at(rr).cpu().numpy().round(1).tolist(), "E", E_at(rr).cpu().numpy().round(1).tolist(), "s", depth.thickness(rr).cpu().numpy().round(1).tolist(), "cap", depth.cap(rr).cpu().numpy().round(1).tolist(), "target", round(float(depth.target[i]), 2), "deep", round(float(depth.deep[i]), 2), flush=True)
    achieved = []
    for i, r in enumerate(used):
        t = hit(S0_at, pts[i] - 3.0 * nrm[i], nrm[i], 0.0, 63.0, leaving=True)
        achieved.append(float(np.linalg.norm(t - pts[i])) if t is not None else float("nan"))
    achieved = np.asarray(achieved)
    wanted = np.asarray([r["value"] for r in used])

    def skin(x, y, z=None, from_front=True, dx=0.0):
        o = [x, y, 125.0] if from_front else [x, y, -140.0]
        return hit(S0_at, o, [0, 0, -1] if from_front else [0, 0, 1], 0.0, 260.0)

    teeth_y = deep["teeth_edge_y"]
    lm = lambda ref: warp.point(_plan_landmark(build, ref, 1))
    nasion, rhin = lm("skull.nasion"), lm("nasal_L.rhinion")
    ans = lm("skull.nasospinale")
    y_sto = teeth_y + 1.2
    y_sn = y_sto + D["upper_lip_height"]
    sn_s = skin(0.0, y_sn)
    radix = skin(0.0, float(nasion[1]) + 1.0)
    rhs = skin(0.0, float(rhin[1]))
    sn = np.array([0.0, y_sn, sn_s[2]])
    tip_y = y_sn + 9.5 + 0.35 * (D["tip_projection"] - 16.0)
    prn = np.array([ident.sides.get("tip_deviation", 0.0), tip_y, sn_s[2] + D["tip_projection"]])
    nose = HF.NoseSpec(radix=radix, rhinion=rhs, sn=sn, prn=prn, alare=np.array([0.5 * D["nose_width"], y_sn + 3.0, sn_s[2] + 2.0]), ans=np.array([0.0, float(ans[1]) - 1.0, float(ans[2])]),
                       width=D["nose_width"], tip_radius=3.3 * D["tip_size"], nostril=D["nostril"], flare=D["alar_flare"], deviation=ident.sides.get("tip_deviation", 0.0))
    # the mouth
    hw = 0.5 * D["mouth_width"]
    xs_f = np.linspace(hw, -hw, 17)
    fis = []
    for x in xs_f:
        ax = abs(x) / hw
        yv = y_sto + 0.55 * ax ** 2 - 1.6 * float(np.clip((abs(x) - (hw - 3.0)) / 4.0, 0, 1) ** 2 * (3 - 2 * np.clip((abs(x) - (hw - 3.0)) / 4.0, 0, 1)))
        s_ = skin(float(x), yv)
        fis.append([x, yv, s_[2] if s_ is not None else sn_s[2] - 8.0])
    y_sl = y_sto - D["lower_vermilion"] - 7.0
    fold_depth = 0.9 + 0.04 * max(0.0, age - 20.0)
    fp = []
    for x, y in ((0.5 * D["nose_width"] + 4.0, y_sn + 1.0), (hw + 6.5, y_sto + 3.0), (hw + 9.5, y_sto - 4.0), (hw + 9.0, y_sto - 13.0)):
        s_ = skin(x, y)
        fp.append([x, y, s_[2] if s_ is not None else 40.0])
    roll_pts = {}
    lips = HF.LipSpec(np.asarray(fis), y_sto, D["upper_vermilion"], D["lower_vermilion"], D["philtrum_width"], D["bow"], y_sn, y_sl, float(sn_s[2]), D["mouth_width"], fold_depth,
                      np.asarray(fp), ident.sides.get("chelion", 0.0))
    # the fine grid and its start: the coarse skin resampled
    from anatomy.human.zones import local_grid
    gf = local_grid(0.5 * (box_lo + box_hi), 0.5 * (box_hi - box_lo), h)
    S = _upsample(S0, gc, gf)
    deep_S = S.clone() if False else None
    oc = lm("skull.orbit_center")
    ec = lm("skull.ectoconchion")
    eyes = []
    for side in (1, -1):
        a = D["canthal_tilt"] + side * ident.sides.get("canthal_tilt", 0.0)
        width = D["fissure_width"]
        en = 0.5 * D["intercanthal"]
        cx = en + 0.5 * width * math.cos(math.radians(a))
        cy = float(oc[1]) + 0.5 + side * ident.sides.get("eye_y", 0.0)
        cz = float(ec[2]) + D["globe_protrusion"] - 12.3
        height = D["fissure_height"] + side * ident.sides.get("fissure_height", 0.0)
        eyes.append((side, [side * cx, cy, cz], width, height, a))
    # the neck
    c1, c7 = lm("c1"), lm("c7")
    neck_c = HF.tables()["norms"]["neck_circumference"][sex][0] * (1.0 + 0.04 * D["neck_fullness"])
    r_rms = neck_c / (2.0 * math.pi)
    # features, in order: the neck, the nose, the lips and folds, the ears, the eyes
    y_cap = float(warp.fwd(base_y - 43.0))
    _apply(S, gf, box_lo, [box_hi[0], y_cap + 24.0, box_hi[2]],
           lambda p, cur: HF.smin(cur, HF.neck_solid(p, [0.0, y_cap + 4.0, float(c1[2]) + 13.0], [0.0, base_y - 111.0, float(c7[2]) + 22.0], 0.82 * r_rms, 0.9 * r_rms, 0.9 * r_rms, 0.96 * r_rms, y_cap), 14.0))
    nose_box = ([-24, float(sn[1]) - 12, float(sn[2]) - 10], [24, float(nasion[1]) + 10, float(prn[2]) + 12])

    def f_nose(p, cur):
        solid, carve, _ = HF.nose_parts(p, nose)
        cur = HF.smin(cur, solid, 2.2)
        return HF.smax(cur, -carve, 0.7)
    _apply(S, gf, *nose_box, f_nose)
    lip_box = ([-hw - 24, y_sl - 8, float(sn[2]) - 22], [hw + 24, y_sn + 6, float(sn[2]) + 22])

    def f_lips(p, cur):
        disp, slot, rolls = HF.lip_fields(p, lips)
        cur = cur - disp * torch.exp(-((cur / 2.5) ** 2))
        cur = HF.smin(cur, rolls, 1.2)
        return HF.smax(cur, -slot, 0.25)
    _apply(S, gf, *lip_box, f_lips)
    ears = []
    por = lm("skull.porion")
    for side in (1, -1):
        s_ = hit(S0_at, [side * 125.0, float(por[1]) + 1.0, float(por[2]) - 2.0], [-side, 0, 0], 0.0, 120.0)
        meatus = s_
        ang = D["ear_protrusion"] + side * ident.sides.get("ear_protrusion", 0.0)
        tilt = math.radians(14.0)
        spec = HF.EarSpec(meatus=meatus, outward=np.array([side, 0.0, 0.0]), up=np.array([0.0, math.cos(tilt), -math.sin(tilt)]), back=np.array([0.0, -math.sin(tilt), -math.cos(tilt)]),
                          length=D["ear_length"] + side * ident.sides.get("ear_length", 0.0), width=D["ear_width"], angle=ang, lobule=D["lobule"], helix=D["helix"])
        ears.append(spec)
        lo = meatus + np.array([-45, -45, -50.0]); hi = meatus + np.array([45, 45, 25.0])

        def f_ear(p, cur, spec=spec):
            solid, canal = HF.ear_parts(p, spec)
            cur = HF.smin(cur, solid, 2.4)
            return HF.smax(cur, -canal, 0.5)
        _apply(S, gf, np.minimum(lo, hi), np.maximum(lo, hi), f_ear)
    for side, centre, width, height, a in eyes:
        lo = np.array(centre) + np.array([-24.0, -26.0, -10.0]); hi = np.array(centre) + np.array([24.0, 28.0, 20.0])
        zc = centre[2]

        def f_eye(p, cur, side=side, centre=centre, width=width, height=height, a=a, zc=zc):
            e = HF.eye_parts(p, centre, side, width=width, height=height, tilt_deg=a, crease=D["crease"], hooding=D["hooding"])
            cur = HF.smin(cur, e.lids, 3.5)
            cut = torch.maximum(e.hole, -(p[:, 2] - (zc + 3.0)))
            cur = HF.smax(cur, -cut, 0.55)
            cur = HF.smin(cur, e.globe, 0.35)
            cur = HF.smin(cur, e.caruncle, 0.8)
            return cur - e.crease
        _apply(S, gf, np.minimum(lo, hi), np.maximum(lo, hi), f_eye)
    from anatomy.plan.envelope import gaussian_filter_3d_tensor
    S = gaussian_filter_3d_tensor(S, 0.55)
    V, Fc = _mesh(S, gf)
    V = _taubin(V, Fc, 5)
    numbers = _measures(V, Fc, anchors, nose, lips, ident, sex)
    numbers["h_mm"] = h
    numbers["warp_k"] = warp.k
    numbers["bone_nasion_y"], numbers["bone_menton_y"] = float(anchors["nasion"][1]), float(anchors["menton"][1])
    numbers["face_height_target"] = float(ident.dials["face_height"])
    numbers["t_mae_mm"] = float(np.nanmean(np.abs(achieved - wanted)))
    numbers["t_bias_mm"] = float(np.nanmean(achieved - wanted))
    numbers["t_within_3mm"] = float(np.nanmean(np.abs(achieved - wanted) <= 3.0))
    numbers.update({f"t_{r['id']}": float(a) for r, a in zip(used, achieved)})
    numbers["vertices"] = float(len(V))
    layers = {}
    bv, bf = _mesh(bones, gc)
    layers["bone"] = (bv, bf)
    lv, lf = _mesh(torch.where(deep["packed"].label >= 0, deep["packed"].value.clamp(-gc.h, gc.h), torch.tensor(gc.h, device=dev)), gc)
    layers["muscle"] = (lv, lf)
    ev, ef = _mesh(E, gc)
    layers["fascia"] = (ev, ef)
    return HeadZone("head", box_lo.copy(), box_hi.copy(), V, Fc, 20.0, numbers, layers, {"nasion": nasion, "pronasale": prn, "subnasale": sn, "stomion": np.array([0.0, y_sto, fis[len(fis) // 2][2]])}, ident)


def _mesh(field_values: torch.Tensor, grid: C.Grid) -> tuple[np.ndarray, np.ndarray]:
    from anatomy.human.zones import mesh_of

    return mesh_of(field_values, grid)


def _measures(V: np.ndarray, Fc: np.ndarray, anchors: dict[str, np.ndarray], nose: HF.NoseSpec, lips: HF.LipSpec, ident, sex: str) -> dict[str, float]:
    a = {"zygion": anchors["zygion_arch"], "euryon": anchors["euryon"], "glabella": anchors["glabella"], "opisthocranion": anchors["opisthocranion"]}
    out = HF.measure(V, a)
    band = (np.abs(V[:, 1] - (nose.sn[1] + 5.0)) < 4.0) & (V[:, 2] > nose.sn[2] + 1.0) & (np.abs(V[:, 0]) < 26.0)
    out["nose_width"] = float(2.0 * np.abs(V[band, 0]).max()) if band.any() else float("nan")
    mid = (np.abs(V[:, 0]) < 1.0)
    prof = V[mid]
    out["pronasale_z"] = float(prof[(prof[:, 1] > nose.sn[1]) & (prof[:, 1] < nose.sn[1] + 25), 2].max())
    out["tip_projection"] = out["pronasale_z"] - float(nose.sn[2])
    nasion_y = float(anchors["nasion"][1])
    gn = prof[(prof[:, 1] > anchors["menton"][1] - 22.0) & (prof[:, 1] < anchors["menton"][1] + 8) & (prof[:, 2] > 40.0)]
    out["menton_y"] = float(gn[:, 1].min()) if len(gn) else float("nan")
    out["n_gn"] = nasion_y - out["menton_y"]
    out["n_sn"] = nasion_y - float(nose.sn[1])
    out["sn_gn"] = float(nose.sn[1]) - out["menton_y"]
    out["sn_sto"] = float(nose.sn[1]) - float(lips.y_sto)
    out["mouth_width_set"] = float(lips.mouth_width)
    return out
