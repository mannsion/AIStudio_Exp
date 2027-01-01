"""Form features of the shell (v2): smooth local height fields added to (or carved from) the lofted silhouette, the way a
sculptor adds the breasts, the buttocks, the clavicles and the folds onto a measured armature.

A feature lives in its own frame: a centre c on the surface, its outward normal N and an along direction V (orthogonalised to
N); U = V × N completes it (for N = +Z and V = +Y, U = +X, the person's left). A point's height h(u, v) comes from its
coordinates u = (p − c)·U, v = (p − c)·V, and fades out `depth` behind the surface so it never reaches the body's far side; the shell's surface moves out along the field's
gradient by the summed height of every feature (`Displace`: base(p) − Σ hᵢ(p), then scaled toward 1-Lipschitz). Nothing is
blended or unioned, so a feature has no seam: its height and its slope reach zero at its border.

Kinds:
- `dome`: h = A · (1 − r²)^α inside the elliptical footprint, r² = (u/ru)² + (v/rv)², with ru taken on the side of u (`ru`
  medial/lateral pair) and rv above/below (`rv` lower/upper pair) and α likewise above/below. The pairs change smoothly across
  the axes (a sigmoid over `blend` of the footprint), so a teardrop has no crease at its widest line. `shift` moves the peak
  inside the footprint (a breast's nipple below the footprint centre, ptosis). A negative A carves (a dimple, the navel).
- `groove`: a ridge or a groove along a polyline in the (u, v) plane: h = A · bell(d / w) · taper, d the distance to the
  polyline, w its half width, tapering to zero over `fade` at both ends (the gluteal cleft, the spine, the inguinal folds,
  the clavicles).

Volumes are exact enough to calibrate in closed form: a dome's volume is A·(π/4)·(ru₀+ru₁)·Σ_half rv_half/(α_half+1) (each
quadrant of the elliptical footprint with its own radii), which `dome_amplitude` inverts for a target volume.
Everything is torch, differentiable in its parameters, and deterministic.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import torch

from .. import field as F

Tensor = torch.Tensor
OUTWARD = 160.0  # mm in front of a feature's frame where it may still act (features stacked on features)


def _unit(v) -> Tensor:
    v = F._vec(v)
    return v / v.norm()


@dataclass
class Feature:
    name: str
    center: Sequence[float]
    N: Sequence[float]
    V: Sequence[float]
    A: float  # mm, the height at the peak (negative carves)
    kind: str = "dome"
    ru: tuple[float, float] = (50.0, 50.0)  # (−u side, +u side)
    rv: tuple[float, float] = (50.0, 50.0)  # (below, above)
    alpha: tuple[float, float] = (1.5, 1.5)  # (below, above)
    shift: tuple[float, float] = (0.0, 0.0)  # the peak's (u, v) inside the footprint, mm
    blend: float = 0.25  # the share of the footprint over which the side/half pairs change
    depth: float = 45.0  # mm behind the frame's surface over which the feature fades out (it never reaches the far side)
    path: Sequence[Sequence[float]] = field(default_factory=list)  # groove: (u, v) points
    width: float = 6.0  # groove half width
    fade: float = 20.0  # groove taper at both ends

    def __post_init__(self):
        self.c = F._vec(self.center)
        self.Na = _unit(self.N)
        V = F._vec(self.V)
        V = V - self.Na * (V @ self.Na)
        self.Va = V / V.norm()
        self.Ua = torch.linalg.cross(self.Va, self.Na)

    def reach(self) -> float:
        if self.kind == "groove":
            pts = torch.tensor([list(q) for q in self.path], dtype=torch.float64)
            return float(pts.abs().max()) + 3.0 * self.width
        return max(self.ru + self.rv) + max(abs(self.shift[0]), abs(self.shift[1]))

    def bounds(self) -> tuple[Tensor, Tensor]:
        """The box of the footprint (u, v within reach) from `depth` behind the frame to OUTWARD in front of it: a feature
        laid on top of another (a nipple on a breast) acts out where the surface has already moved."""
        r = self.reach() + 2.0
        corners = [self.c + self.Ua * du + self.Va * dv + self.Na * dn
                   for du in (-r, r) for dv in (-r, r) for dn in (-self.depth, OUTWARD + abs(self.A))]
        c = torch.stack(corners)
        return c.min(0).values, c.max(0).values

    def height(self, p: Tensor) -> Tensor:
        q = p - F._t(self.c, p)
        u = q @ F._t(self.Ua, p)
        v = q @ F._t(self.Va, p)
        n = q @ F._t(self.Na, p)
        # only near its own surface: full in front of the frame, fading to nothing `depth` behind it
        w = torch.clamp((n + self.depth) / self.depth, 0.0, 1.0)
        w = w * w * (3.0 - 2.0 * w)
        h = self._groove(u, v) if self.kind == "groove" else self._dome(u, v)
        return h * w

    def _dome(self, u: Tensor, v: Tensor) -> Tensor:
        u = u - self.shift[0]
        v = v - self.shift[1]
        # smooth side and half pairs: a sigmoid across each axis over `blend` of the footprint
        su = torch.sigmoid(u / (self.blend * 0.5 * (self.ru[0] + self.ru[1]) + 1e-9) * 4.0)
        sv = torch.sigmoid(v / (self.blend * 0.5 * (self.rv[0] + self.rv[1]) + 1e-9) * 4.0)
        ru = self.ru[0] + (self.ru[1] - self.ru[0]) * su
        rv = self.rv[0] + (self.rv[1] - self.rv[0]) * sv
        al = self.alpha[0] + (self.alpha[1] - self.alpha[0]) * sv
        r2 = (u / ru) ** 2 + (v / rv) ** 2
        inside = torch.clamp(1.0 - r2, min=0.0)
        return self.A * inside ** al

    def _groove(self, u: Tensor, v: Tensor) -> Tensor:
        pts = torch.tensor([list(q) for q in self.path], dtype=u.dtype, device=u.device)
        a, b = pts[:-1], pts[1:]
        ab = b - a
        seg_len = torch.sqrt((ab * ab).sum(-1)).clamp_min(1e-9)
        cum = torch.cat([torch.zeros(1, dtype=u.dtype, device=u.device), torch.cumsum(seg_len, 0)])
        total = cum[-1]
        P = torch.stack([u, v], -1)[:, None, :]
        t = (((P - a[None]) * ab[None]).sum(-1) / (seg_len[None] ** 2)).clamp(0.0, 1.0)
        near = a[None] + t[..., None] * ab[None]
        d2 = ((P - near) ** 2).sum(-1)
        best = torch.argmin(d2, dim=1)
        rows = torch.arange(u.shape[0], device=u.device)
        d = F._sqrt(d2[rows, best])
        along = cum[best] + t[rows, best] * seg_len[best]
        taper = torch.clamp(along / self.fade, 0.0, 1.0) * torch.clamp((total - along) / self.fade, 0.0, 1.0)
        taper = taper * taper * (3.0 - 2.0 * taper)
        return self.A * torch.exp(-0.5 * (d / self.width) ** 2) * taper


def dome_volume_factor(f: Feature) -> float:
    """The dome's volume per mm of amplitude (mm³/mm): (π/4)·(ru₀+ru₁)·Σ rv_half/(α_half+1)."""
    return (math.pi / 4.0) * (f.ru[0] + f.ru[1]) * (f.rv[0] / (f.alpha[0] + 1.0) + f.rv[1] / (f.alpha[1] + 1.0))


def dome_amplitude(f: Feature, volume_mm3: float) -> float:
    """The amplitude that gives a dome the volume (over a flat base)."""
    return volume_mm3 / dome_volume_factor(f)


class Heights(F.Scalar):
    """The summed height of features at a point (mm), each evaluated only inside its own bounds."""

    def __init__(self, features: Sequence[Feature]):
        self.features = list(features)

    def value(self, p: Tensor) -> Tensor:
        out = torch.zeros(p.shape[0], dtype=p.dtype, device=p.device)
        for f in self.features:
            lo, hi = f.bounds()
            sel = ((p >= F._t(lo, p)) & (p <= F._t(hi, p))).all(-1).nonzero().squeeze(1)
            if sel.numel():
                out = out.index_add(0, sel, f.height(p[sel]))
        return out

    def max(self) -> float:
        return sum(abs(f.A) for f in self.features)


class Displace(F.Node):
    """The base field moved out by the features' summed height: (base(p) − h(p))·`lip` (`lip` < 1 keeps the field near
    1-Lipschitz where a feature is steep)."""

    def __init__(self, base: F.Node, features: Sequence[Feature], lip: float = 0.85, name: str | None = None):
        self.base, self.heights, self.lip, self.name = base, Heights(features), float(lip), name
        self._bounds = None

    def sdf(self, p, band=F.FAR):
        reach = self.heights.max()
        d = self.base.sdf(p, band + reach)
        return (d - self.heights.value(p)) * self.lip

    def bounds(self):
        if self._bounds is None:
            lo, hi = self.base.bounds()
            grow = max((f.A for f in self.heights.features), default=0.0)
            self._bounds = (lo - max(grow, 0.0), hi + max(grow, 0.0))
        return self._bounds
