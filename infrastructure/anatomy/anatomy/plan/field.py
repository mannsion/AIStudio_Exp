"""Signed distance fields in torch: the one geometry vocabulary of the body-plan generator (docs/design.md §6, spec/geometry.md).

Every node maps points `p` (N, 3), millimetres, to signed distances (N,): negative inside, zero on the surface. Parameters are
floats or torch tensors (a tensor that requires grad makes the field differentiable in it; the mold runs this same code on CUDA).
Nodes never call numpy, never branch in Python on tensor values and never write in place into a tensor that needs grad.

Band-limited evaluation: `node.sdf(p, band)` must be accurate (to the node's approximation) wherever the true value is below
`band`; where the true value is `band` or more it may return any value that is also at least `band` (culled children report
`FAR`). Inside values are always evaluated. Unions cull children by their bounds padded by the band (plus the blend reach), so
a body of thousands of primitives costs only the primitives near each point. Callers pass the band they need: extraction a few
voxels, projection a few millimetres, the fat offset its maximum thickness (Offset passes it down itself).

`bounds()` is a conservative world box (lo, hi) around the node's surface. Approximate primitives (ellipsoid, tube) are bounds-
like away from their surface and exact on it, which is all extraction, projection and smooth blending need.
"""
from __future__ import annotations

import contextlib
import contextvars
import math
import os
from typing import Callable, Sequence

import numpy as np
import torch

Tensor = torch.Tensor
FAR = 1.0e4  # mm: the value a culled or unreached region reports
EPS = 1e-9
CHUNK = 1 << 17  # points per evaluation chunk (`evaluate`)


def default_device() -> torch.device:
    """CUDA whenever an NVIDIA GPU is available unless ANATOMY_DEVICE/ANATOMY_GPU/CUDA_VISIBLE_DEVICES selects CPU."""
    for key in ("ANATOMY_DEVICE", "ANATOMY_GPU", "CUDA_VISIBLE_DEVICES"):
        val = os.environ.get(key, "").strip()
        if val and val.lower() in ("cpu", "void", "-1", "none"):
            return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


_SCALAR_CACHE: dict[tuple, Tensor] = {}


def _t(x, like: Tensor) -> Tensor:
    """A parameter as a tensor on the points' device and dtype (no copy when it already is one)."""
    dev, dt = like.device, like.dtype
    if isinstance(x, Tensor):
        if x.device == dev and x.dtype == dt:
            return x
        if not x.requires_grad and not (_GRAPH.get() and torch.is_grad_enabled()):
            ver = x._version
            cache = getattr(x, "_dev_cache", None)
            key = (dev, dt, ver)
            if cache is not None and key in cache:
                return cache[key]
            out = x.to(device=dev, dtype=dt)
            if cache is None:
                x._dev_cache = {key: out}
            else:
                cache.clear()
                cache[key] = out
            return out
        return x.to(device=dev, dtype=dt)
    if isinstance(x, (int, float)):
        key = (x, dev, dt)
        out = _SCALAR_CACHE.get(key)
        if out is None:
            out = torch.tensor(x, device=dev, dtype=dt)
            if len(_SCALAR_CACHE) < 4096:
                _SCALAR_CACHE[key] = out
        return out
    return torch.as_tensor(x, device=dev, dtype=dt)


def _vec(x) -> Tensor:
    """A parameter as a float tensor for bounds arithmetic (detached: bounds never carry gradients)."""
    if isinstance(x, Tensor):
        return x.detach().to(torch.float64).cpu()
    return torch.as_tensor(x, dtype=torch.float64)


def _sqrt(x: Tensor) -> Tensor:
    """sqrt with a zero (not NaN) gradient at 0."""
    return torch.sqrt(torch.clamp(x, min=1e-24))


def _safe_norm(v: Tensor, dim: int = -1) -> Tensor:
    """|v| with a zero (not NaN) gradient at the origin."""
    return torch.sqrt(torch.clamp((v * v).sum(dim), min=1e-24))


class Node:
    """A signed distance field. Subclasses implement `sdf` and `bounds`; `name` and `tags` identify parts (layers, labels)."""

    name: str | None = None
    tags: dict | None = None

    def sdf(self, p: Tensor, band: float = FAR) -> Tensor:  # pragma: no cover - interface
        raise NotImplementedError

    def bounds(self) -> tuple[Tensor, Tensor]:  # pragma: no cover - interface
        raise NotImplementedError

    def __call__(self, p: Tensor, band: float = FAR) -> Tensor:
        return self.sdf(p, band)

    def named(self, name: str, **tags) -> "Node":
        self.name = name
        self.tags = dict(tags) if tags else self.tags
        return self


# ---------------------------------------------------------------------------------------------------------------- primitives


class Sphere(Node):
    def __init__(self, center, r, name: str | None = None):
        self.c, self.r, self.name = center, r, name

    def sdf(self, p, band=FAR):
        return _safe_norm(p - _t(self.c, p)) - _t(self.r, p)

    def bounds(self):
        c, r = _vec(self.c), float(_vec(self.r))
        return c - r, c + r


class Ellipsoid(Node):
    """Axis radii `radii` (3,) in the frame `R` (3, 3; columns are the ellipsoid's axes in world; identity when None). Quilez's
    bound approximation: exact on the surface, a good distance near it."""

    def __init__(self, center, radii, R=None, name: str | None = None):
        self.c, self.radii, self.R, self.name = center, radii, R, name

    def sdf(self, p, band=FAR):
        q = p - _t(self.c, p)
        if self.R is not None:
            q = q @ _t(self.R, p)
        r = _t(self.radii, p)
        k0 = _safe_norm(q / r)
        k1 = _safe_norm(q / (r * r))
        return k0 * (k0 - 1.0) / k1

    def bounds(self):
        c, r = _vec(self.c), _vec(self.radii)
        if self.R is None:
            return c - r, c + r
        ext = (_vec(self.R).abs() * r[None, :]).sum(1)
        return c - ext, c + ext


class Box(Node):
    """A box of half extents `half` (3,), rounded by `round`, in the frame `R` (columns = box axes in world)."""

    def __init__(self, center, half, R=None, round=0.0, name: str | None = None):
        self.c, self.half, self.R, self.round, self.name = center, half, R, round, name

    def sdf(self, p, band=FAR):
        q = p - _t(self.c, p)
        if self.R is not None:
            q = q @ _t(self.R, p)
        rr = _t(self.round, p)
        d = q.abs() - _t(self.half, p) + rr
        outside = _safe_norm(torch.clamp(d, min=0.0))
        inside = torch.clamp(d.max(dim=-1).values, max=0.0)
        return outside + inside - rr

    def bounds(self):
        c, h = _vec(self.c), _vec(self.half)
        if self.R is None:
            return c - h, c + h
        ext = (_vec(self.R).abs() * h[None, :]).sum(1)
        return c - ext, c + ext


class RoundCone(Node):
    """Sphere `ra` at `a` swept to sphere `rb` at `b` (exact; Quilez). `Capsule` is the equal-radius case."""

    def __init__(self, a, b, ra, rb, name: str | None = None):
        self.a, self.b, self.ra, self.rb, self.name = a, b, ra, rb, name

    def sdf(self, p, band=FAR):
        a, b = _t(self.a, p), _t(self.b, p)
        r1, r2 = _t(self.ra, p), _t(self.rb, p)
        ba = b - a
        l2 = (ba * ba).sum() + EPS
        rr = r1 - r2
        a2 = l2 - rr * rr
        il2 = 1.0 / l2
        pa = p - a
        y = (pa * ba).sum(-1)
        z = y - l2
        w = pa * l2 - ba * y[:, None]
        x2 = (w * w).sum(-1)
        y2 = y * y * l2
        z2 = z * z * l2
        k = torch.sign(rr) * rr * rr * x2
        d_b = _sqrt(x2 + z2) * il2 - r2
        d_a = _sqrt(x2 + y2) * il2 - r1
        d_s = (_sqrt(torch.clamp(x2 * a2 * il2, min=0.0)) + y * rr) * il2 - r1
        return torch.where(torch.sign(z) * a2 * z2 > k, d_b, torch.where(torch.sign(y) * a2 * y2 < k, d_a, d_s))

    def bounds(self):
        a, b = _vec(self.a), _vec(self.b)
        r = max(float(_vec(self.ra)), float(_vec(self.rb)))
        return torch.minimum(a, b) - r, torch.maximum(a, b) + r


def Capsule(a, b, r, name: str | None = None) -> RoundCone:
    return RoundCone(a, b, r, r, name=name)


class Torus(Node):
    """Ring of radius `R` and tube `r` around the local Y axis of the frame `M` (4, 4 rigid; identity when None)."""

    def __init__(self, center, R, r, rot=None, name: str | None = None):
        self.c, self.Rr, self.r, self.rot, self.name = center, R, r, rot, name

    def sdf(self, p, band=FAR):
        q = p - _t(self.c, p)
        if self.rot is not None:
            q = q @ _t(self.rot, p)
        ring = _sqrt(q[:, 0] ** 2 + q[:, 2] ** 2) - _t(self.Rr, p)
        return _sqrt(ring * ring + q[:, 1] ** 2) - _t(self.r, p)

    def bounds(self):
        c = _vec(self.c)
        e = float(_vec(self.Rr)) + float(_vec(self.r))
        return c - e, c + e


class Cylinder(Node):
    """Capped cylinder of radius `r` from `a` to `b`, edges rounded by `round` (exact)."""

    def __init__(self, a, b, r, round=0.0, name: str | None = None):
        self.a, self.b, self.r, self.round, self.name = a, b, r, round, name

    def sdf(self, p, band=FAR):
        a, b = _t(self.a, p), _t(self.b, p)
        rr = _t(self.round, p)
        ba = b - a
        L = _safe_norm(ba)
        axis = ba / L
        pa = p - a
        along = (pa * axis).sum(-1)
        radial = _safe_norm(pa - along[:, None] * axis)
        dx = radial - (_t(self.r, p) - rr)
        dy = (along - L / 2).abs() - (L / 2 - rr)
        outside = _sqrt(torch.clamp(dx, min=0) ** 2 + torch.clamp(dy, min=0) ** 2)
        return torch.minimum(torch.maximum(dx, dy), torch.zeros_like(dx)) + outside - rr

    def bounds(self):
        a, b = _vec(self.a), _vec(self.b)
        r = float(_vec(self.r))
        return torch.minimum(a, b) - r, torch.maximum(a, b) + r


class ThickSurface(Node):
    """A sheet of tissue of varying thickness: the points within the half-thickness `thickness` (M,) of a mid-surface sampled
    densely at `points` (M, 3) (a millimetre or so apart). The field is the distance to the nearest sample less its
    half-thickness, so the slab is one continuous piece with rounded rims however thin it gets (a union of thin tubes breaks
    into slivers wherever a fibre thins), its error near the surface a small fraction of the spacing (r²/2d for a sample r off
    the foot point at distance d). Evaluated on GPU via batched nearest-sample lookup, preserving spatial gradients in `p`."""

    def __init__(self, points, thickness, name: str | None = None):
        P = points.detach().double().cpu().numpy() if isinstance(points, Tensor) else np.asarray(points, np.float64)
        t = thickness.detach().double().cpu().numpy() if isinstance(thickness, Tensor) else np.asarray(thickness, np.float64)
        self.P, self.t = np.ascontiguousarray(P.reshape(-1, 3)), np.ascontiguousarray(t.reshape(-1))
        self.tmax = float(self.t.max()) if self.t.size else 0.0
        self._bounds_val = (torch.from_numpy(self.P.min(0) - self.tmax), torch.from_numpy(self.P.max(0) + self.tmax)) if self.P.size else (
            torch.zeros(3, dtype=torch.float64), torch.zeros(3, dtype=torch.float64))
        self._on: dict[tuple, tuple[Tensor, Tensor]] = {}
        self.name = name

    def _tensors(self, like: Tensor) -> tuple[Tensor, Tensor]:
        key = (like.device, like.dtype)
        if key not in self._on:
            self._on[key] = (
                torch.from_numpy(self.P).to(device=like.device, dtype=like.dtype),
                torch.from_numpy(self.t).to(device=like.device, dtype=like.dtype),
            )
        return self._on[key]

    def sdf(self, p, band=FAR):
        if p.shape[0] == 0 or self.P.shape[0] == 0:
            return torch.full((p.shape[0],), FAR, dtype=p.dtype, device=p.device)
        P, t = self._tensors(p)
        if band < FAR and (p.device.type == "cpu" or p.shape[0] * P.shape[0] > (1 << 20)):
            reach = float(band) + self.tmax
            plo = p.detach().min(0).values - reach
            phi = p.detach().max(0).values + reach
            keep = ((P >= plo) & (P <= phi)).all(-1)
            if not bool(keep.any()):
                return torch.full((p.shape[0],), FAR, dtype=p.dtype, device=p.device)
            if not bool(keep.all()):
                P, t = P[keep], t[keep]
        step = max(1, (1 << 22) // max(P.shape[0], 1))
        if p.shape[0] <= step:
            with torch.no_grad():
                idx = torch.cdist(p.detach(), P).argmin(dim=1)
            return _safe_norm(p - P[idx]) - t[idx]
        outs = []
        for s in range(0, p.shape[0], step):
            pc = p[s:s + step]
            with torch.no_grad():
                idx = torch.cdist(pc.detach(), P).argmin(dim=1)
            outs.append(_safe_norm(pc - P[idx]) - t[idx])
        return torch.cat(outs, dim=0)

    def bounds(self):
        return self._bounds_val


class HalfSpace(Node):
    """Points with n·p > offset are outside (n is normalized)."""

    def __init__(self, normal, offset, name: str | None = None):
        self.n, self.off, self.name = normal, offset, name

    def sdf(self, p, band=FAR):
        n = _t(self.n, p)
        n = n / _safe_norm(n)
        return p @ n - _t(self.off, p)

    def bounds(self):
        big = torch.full((3,), FAR, dtype=torch.float64)
        return -big, big


class Proxy(Node):
    """Another node by reference: `child` may be replaced once the graph over it is built (a volume refined after the body is
    composed: the face's faired envelope); `clear_bounds` walks into it like any child."""

    def __init__(self, child: Node, name: str | None = None):
        self.child, self.name = child, name

    def sdf(self, p, band=FAR):
        return self.child.sdf(p, band)

    def bounds(self):
        return self.child.bounds()


class Hull(Node):
    """A convex polytope: the points with n_i·p ≤ d_i for every face i (`normals` (k, 3) unit and outward, `offsets` (k,));
    its value is the largest n_i·p − d_i, exact inside and over a face, a bound by its edges and corners. `lo`, `hi` its box."""

    def __init__(self, normals, offsets, lo, hi, name: str | None = None):
        self.N, self.d, self.lo, self.hi, self.name = normals, offsets, lo, hi, name

    def sdf(self, p, band=FAR):
        return (p @ _t(self.N, p).T - _t(self.d, p)).max(-1).values

    def bounds(self):
        return _vec(self.lo), _vec(self.hi)


def frames_along(points: Tensor, up: Tensor | Sequence[float] | None = None) -> tuple[Tensor, Tensor, Tensor]:
    """Per-segment frames of a polyline (K, 3) → tangents T, cross-section axes U (toward `up`) and V = T × U, each (K-1, 3).
    `up` is one hint vector or one per point (K, 3, e.g. a twist profile); a hint parallel to a tangent falls back to parallel
    transport of the previous axis."""
    seg = points[1:] - points[:-1]
    ok = _safe_norm(seg) > 1e-9
    if not bool(ok.all()):
        # a zero-length segment takes the nearest real segment's tangent (the one before it, else the one after), so its
        # frame stays orthonormal and the tube's estimate around it stays a closed cap instead of an unbounded slab
        n = seg.shape[0]
        i = torch.arange(n, device=points.device)
        before = torch.cummax(torch.where(ok, i, torch.full_like(i, -1)), 0).values
        after = torch.cummin(torch.where(ok, i, torch.full_like(i, n)).flip(0), 0).values.flip(0)
        pick = torch.where(before >= 0, before, after)
        if bool((pick < n).all()):
            seg = seg[pick]
        else:
            seg = torch.tensor([0.0, 0.0, 1.0], dtype=points.dtype, device=points.device).expand_as(seg)
    T = seg / _safe_norm(seg)[:, None]
    if up is None:
        hint = torch.tensor([0.0, 0.0, 1.0], dtype=points.dtype, device=points.device).expand_as(T)
    else:
        u = _t(up, points)
        hint = u.expand_as(T) if u.dim() == 1 else 0.5 * (u[1:] + u[:-1])
    alt = torch.tensor([1.0, 0.0, 0.0], dtype=points.dtype, device=points.device).expand_as(T)
    U = hint - (hint * T).sum(-1, keepdim=True) * T
    weak = _safe_norm(U) < 1e-3
    alt = alt - (alt * T).sum(-1, keepdim=True) * T
    U = torch.where(weak[:, None], alt, U)
    U = U / _safe_norm(U)[:, None]
    V = torch.cross(T, U, dim=-1)
    return T, U, V


class Tube(Node):
    """A swept (super)ellipse along a polyline: the long-bone shaft, the muscle strand, the tendon, the canal.

    `points` (K, 3) centerline; `rx`, `ry` (K,) cross-section radii along the axes U and V of `frames_along(points, up)` (ry
    defaults to rx: a round tube); `power` 2 is an ellipse, larger values square the section toward a rounded rectangle; the
    ends are rounded by an ellipsoidal cap of radius `cap` × the end's mean radius. Each segment is an ellipsoid-like estimate
    around its closest axis point (exact on round sections, bound-like on flat ones); the tube is the minimum over segments.
    """

    def __init__(self, points, rx, ry=None, up=None, power: float = 2.0, cap: float = 1.0, name: str | None = None):
        self.points, self.rx, self.ry, self.up, self.power, self.cap, self.name = points, rx, ry, up, power, cap, name
        self._bounds = None

    def _prep(self, p):
        """The polyline, radii, frames and segments in the points' dtype; cached while no parameter needs a gradient and none
        changed in place (a tensor's version counter is part of the key)."""
        ver = lambda x: (id(x), x._version) if isinstance(x, Tensor) else x  # noqa: E731
        key = (p.dtype, p.device, ver(self.points), ver(self.rx), ver(self.ry), ver(self.up))
        if getattr(self, "_prep_key", None) == key:
            return self._prep_val
        P = _t(self.points, p)
        rx = _t(self.rx, p).expand(P.shape[0])
        ry = rx if self.ry is None else _t(self.ry, p).expand(P.shape[0])
        T, U, V = frames_along(P, None if self.up is None else _t(self.up, p))
        a, ab = P[:-1], P[1:] - P[:-1]
        len2 = (ab * ab).sum(-1) + EPS
        # each segment's reach (its larger end radius, inflated as the bounds are) for culling segments far from the points
        r = torch.maximum(rx, ry).detach() * max(1.0, float(self.cap)) * (1.5 if self.power > 2 else 1.0)
        rs = torch.maximum(r[:-1], r[1:])
        b = P[1:].detach()
        box = (torch.minimum(a.detach(), b) - rs[:, None], torch.maximum(a.detach(), b) + rs[:, None], rs)
        val = (P, rx, ry, T, U, V, a, ab, len2, box)
        grads = any(isinstance(x, Tensor) and x.requires_grad for x in (self.points, self.rx, self.ry, self.up))
        if not grads:
            self._prep_key, self._prep_val = key, val
        return val

    def sdf(self, p, band=FAR):
        P, rx, ry, T, U, V, a, ab, len2, (blo, bhi, rs) = self._prep(p)
        rx0, rx1, ry0, ry1 = rx[:-1], rx[1:], ry[:-1], ry[1:]
        if band < FAR and a.shape[0] > 2 and p.shape[0] and (p.device.type == "cpu" or p.shape[0] * a.shape[0] > (1 << 16)):
            # only the segments whose box, padded by the band and once more by their radius, holds some of the points' box:
            # a strand crossing a 2 cm block touches a few of its sixty-odd segments
            plo, phi = p.detach().min(0).values, p.detach().max(0).values
            pad = (band + rs)[:, None].to(p.dtype)
            keep = ((blo.to(p.dtype) - pad <= phi[None]) & (bhi.to(p.dtype) + pad >= plo[None])).all(-1).nonzero().squeeze(1)
            if keep.numel() == 0:
                return torch.full((p.shape[0],), FAR, dtype=p.dtype, device=p.device)
            if keep.numel() < a.shape[0]:
                a, ab, len2, T, U, V = a[keep], ab[keep], len2[keep], T[keep], U[keep], V[keep]
                rx0, rx1, ry0, ry1 = rx0[keep], rx1[keep], ry0[keep], ry1[keep]
        D0 = p[:, None, :] - a[None]  # (N, S, 3)
        t = torch.clamp((D0 * ab[None]).sum(-1) / len2[None], 0.0, 1.0)  # (N, S)
        D = D0 - t[..., None] * ab[None]
        u = (D * U[None]).sum(-1)
        v = (D * V[None]).sum(-1)
        w = (D * T[None]).sum(-1)
        sx = rx0[None] + t * (rx1 - rx0)[None]
        sy = ry0[None] + t * (ry1 - ry0)[None]
        sc = self.cap * 0.5 * (sx + sy)
        if self.power == 2.0:
            ux, vy, wc = u / sx, v / sy, w / sc
            k0 = _sqrt(ux * ux + vy * vy + wc * wc)
            k1 = _sqrt((ux / sx) ** 2 + (vy / sy) ** 2 + (wc / sc) ** 2)
            d = k0 * (k0 - 1.0) / k1
        else:
            n = self.power
            sec = (torch.abs(u / sx) + EPS) ** n + (torch.abs(v / sy) + EPS) ** n
            k0 = _sqrt(sec ** (2.0 / n) + (w / sc) ** 2)
            d = (k0 - 1.0) * torch.minimum(torch.minimum(sx, sy), sc)
        return d.min(dim=1).values

    def bounds(self):
        if self._bounds is None:
            P = _vec(self.points)
            rx = _vec(self.rx).expand(P.shape[0])
            ry = rx if self.ry is None else _vec(self.ry).expand(P.shape[0])
            r = float(torch.maximum(rx, ry).max()) * max(1.0, float(self.cap)) * (1.5 if self.power > 2 else 1.0)
            self._bounds = (P.min(0).values - r, P.max(0).values + r)
        return self._bounds


class Slab(Node):
    """A planar polygon `poly` (M, 2) in the plane through `origin` spanned by unit axes `x` and `y`, extruded ±`half` along
    their normal and rounded by `round` (exact for a simple polygon). Scapula blades, the ilium's wings, the sternum, rami."""

    def __init__(self, origin, x, y, poly, half, round=0.0, name: str | None = None):
        self.o, self.x, self.y, self.poly, self.half, self.round, self.name = origin, x, y, poly, half, round, name

    def _axes(self, like):
        x = _t(self.x, like)
        x = x / _safe_norm(x)
        y = _t(self.y, like)
        y = y - (y * x).sum() * x
        y = y / _safe_norm(y)
        return x, y, torch.cross(x, y, dim=-1)

    def sdf(self, p, band=FAR):
        x, y, z = self._axes(p)
        q = p - _t(self.o, p)
        px, py, pz = q @ x, q @ y, q @ z
        poly = _t(self.poly, p)
        a, b = poly, torch.roll(poly, -1, 0)
        e = b - a
        w = torch.stack([px, py], -1)[:, None, :] - a[None]  # (N, M, 2)
        h = torch.clamp((w * e[None]).sum(-1) / ((e * e).sum(-1)[None] + EPS), 0.0, 1.0)
        dvec = w - h[..., None] * e[None]
        dist = _sqrt((dvec * dvec).sum(-1).min(1).values)
        # crossing number: edges that straddle the point's y and pass to its right
        ya, yb = a[:, 1][None], b[:, 1][None]
        cond = (ya <= py[:, None]) != (yb <= py[:, None])
        xcross = a[:, 0][None] + (py[:, None] - ya) * e[:, 0][None] / (e[:, 1][None] + EPS)
        inside = (cond & (px[:, None] < xcross)).sum(1) % 2 == 1
        d2 = torch.where(inside, -dist, dist)
        rr = _t(self.round, p)
        dz = pz.abs() - (_t(self.half, p) - rr)
        dx = d2 + rr
        outside = _sqrt(torch.clamp(dx, min=0) ** 2 + torch.clamp(dz, min=0) ** 2)
        return torch.minimum(torch.maximum(dx, dz), torch.zeros_like(dx)) + outside - rr

    def bounds(self):
        like = torch.zeros(1, 3, dtype=torch.float64)
        x, y, z = self._axes(like)
        poly = _vec(self.poly)
        o = _vec(self.o)
        pts = o[None] + poly[:, :1] * x[None] + poly[:, 1:] * y[None]
        h = float(_vec(self.half))
        ext = z.abs() * h
        return pts.min(0).values - ext, pts.max(0).values + ext


# ---------------------------------------------------------------------------------------------------------------- scalar fields


class Scalar:
    """A scalar field over space (not a distance): fat thickness, blend radius. `value(p)` (N,) and `max()` (for band padding)."""

    def value(self, p: Tensor) -> Tensor:  # pragma: no cover - interface
        raise NotImplementedError

    def max(self) -> float:  # pragma: no cover - interface
        raise NotImplementedError


class Constant(Scalar):
    def __init__(self, v):
        self.v = v

    def value(self, p):
        return _t(self.v, p).expand(p.shape[0])

    def sdf(self, p, band=FAR):
        return self.value(p)

    def bounds(self):
        z = torch.zeros(3, dtype=torch.float64)
        return z - FAR, z + FAR

    def max(self):
        return float(_vec(self.v))


class RBF(Scalar):
    """Normalized Gaussian blend of values at anchor points: Σ wᵢ vᵢ / Σ wᵢ, wᵢ = exp(-|p - aᵢ|² / 2σᵢ²); `base` where every
    weight vanishes (beyond 4σ of every anchor). With `density` each weight is divided by σᵢ² (a site's Gaussian over the
    surface it stands for): a narrow site owns its neighbourhood and a wide one fills only where no narrow site reaches, so
    the neck's or the chest's thickness never spreads over the face beside the face's own sites."""

    def __init__(self, anchors, values, sigma, base=0.0, density: bool = False):
        self.a, self.v, self.s, self.base, self.density = anchors, values, sigma, base, density

    def value(self, p):
        a, v = _t(self.a, p), _t(self.v, p)
        s = _t(self.s, p).expand(a.shape[0])
        d2 = ((p[:, None, :] - a[None]) ** 2).sum(-1)
        w = torch.exp(-d2 / (2 * s[None] ** 2))
        total = w.sum(1)
        if self.density:
            w = w / (s[None] ** 2)
        blend = (w * v[None]).sum(1) / (w.sum(1) + 1e-30)
        floor = 1e-6
        return torch.where(total > floor, blend, _t(self.base, p).expand(p.shape[0]))

    def max(self):
        return max(float(_vec(self.v).max()), float(_vec(self.base)))


class Fn(Scalar):
    """A scalar field from a function of the points and its known maximum."""

    def __init__(self, fn: Callable[[Tensor], Tensor], maximum: float):
        self.fn, self.m = fn, maximum

    def value(self, p):
        return self.fn(p)

    def max(self):
        return self.m


# ---------------------------------------------------------------------------------------------------------------- operators


def _box_mask(p: Tensor, lo: Tensor, hi: Tensor, pad: float) -> Tensor:
    lo = lo.to(p.dtype).to(p.device) - pad
    hi = hi.to(p.dtype).to(p.device) + pad
    return ((p >= lo) & (p <= hi)).all(-1)


class Union(Node):
    """Union of children: hard minimum (`k` 0), or the exponential n-ary smooth minimum -k·ln Σ exp(-dᵢ/k) (order independent,
    C∞, inflates by at most k·ln n). `k` may be a Scalar (a blend radius that varies over space: the fat layer). Children are
    evaluated only on the points inside their padded bounds; `pad` adds reach for a parent that offsets this union."""

    def __init__(self, children: Sequence[Node], k=0.0, name: str | None = None):
        self.children = [c for c in children if c is not None]
        self.k, self.name = k, name
        self._bounds = None
        self._boxes = None
        self._boxes_on: dict[tuple, tuple[Tensor, Tensor]] = {}

    def _kmax(self) -> float:
        return self.k.max() if isinstance(self.k, Scalar) else float(_vec(self.k))

    def boxes(self) -> tuple[Tensor, Tensor]:
        """Every child's bounds stacked (C, 3), cached (`clear_bounds` forgets them)."""
        if self._boxes is None:
            self._boxes_on = {}
            if self.children:
                los, his = zip(*(c.bounds() for c in self.children))
                self._boxes = (torch.stack([_vec(x) for x in los]).clamp(-FAR, FAR),
                               torch.stack([_vec(x) for x in his]).clamp(-FAR, FAR))
            else:
                z = torch.zeros(0, 3, dtype=torch.float64)
                self._boxes = (z, z)
        return self._boxes

    def _boxes_for(self, like: Tensor) -> tuple[Tensor, Tensor]:
        lo, hi = self.boxes()
        key = (like.device, like.dtype)
        if key not in self._boxes_on:
            self._boxes_on[key] = (lo.to(device=like.device, dtype=like.dtype), hi.to(device=like.device, dtype=like.dtype))
        return self._boxes_on[key]

    def reached(self, p: Tensor, pad) -> list[tuple[int, Tensor]]:
        """(child index, point indices) of the children whose box, padded by `pad` (a number, or one per point), holds some
        of the points: the points' own box against every child at once, then the per-point test for the children it
        touches, so a union of hundreds of parts costs only the parts near the points."""
        lo, hi = self._boxes_for(p)
        C = lo.shape[0]
        N = p.shape[0]
        if C == 0 or N == 0:
            return []
        per_point = isinstance(pad, Tensor)
        pv = pad.detach()[:, None] if per_point else pad
        pd = p.detach()
        if C <= 512 and N * C <= (1 << 20):
            p_exp = pd[:, None, :]
            pv_exp = pv[:, None] if per_point else pv
            mask2d = ((p_exp >= lo[None] - pv_exp) & (p_exp <= hi[None] + pv_exp)).all(-1)
            if pd.device.type == "cuda" and C > 4:
                counts = mask2d.sum(0).tolist()
                active = [j for j, c in enumerate(counts) if c > 0]
                if not active:
                    return []
                if len(active) == 1:
                    j = active[0]
                    return [(j, mask2d[:, j].nonzero().squeeze(1))]
                pts_idx = mask2d[:, active].T.nonzero()[:, 1]
                out = []
                pos = 0
                for j in active:
                    cnt = counts[j]
                    out.append((j, pts_idx[pos:pos + cnt]))
                    pos += cnt
                return out
            has_any = mask2d.any(0).tolist()
            return [(j, mask2d[:, j].nonzero().squeeze(1)) for j, ok in enumerate(has_any) if ok]
        top = float(pad.detach().max()) if per_point else pad
        plo, phi = pd.min(0).values, pd.max(0).values
        near = ((phi[None] >= lo - top) & (plo[None] <= hi + top)).all(-1).nonzero().squeeze(1)
        if near.numel() == 0:
            return []
        near_list = near.tolist()
        if N * len(near_list) <= (1 << 20):
            lo_n, hi_n = lo[near], hi[near]
            p_exp = pd[:, None, :]
            pv_exp = pv[:, None] if per_point else pv
            mask2d = ((p_exp >= lo_n[None] - pv_exp) & (p_exp <= hi_n[None] + pv_exp)).all(-1)
            has_any = mask2d.any(0).tolist()
            return [(near_list[j], mask2d[:, j].nonzero().squeeze(1)) for j, ok in enumerate(has_any) if ok]
        out = []
        for ci in near_list:
            idx = ((pd >= lo[ci] - pv) & (pd <= hi[ci] + pv)).all(-1).nonzero().squeeze(1)
            if idx.numel():
                out.append((ci, idx))
        return out

    def sdf(self, p, band=FAR):
        n = p.shape[0]
        kmax = self._kmax()
        smooth = kmax > 0
        pad = band + (6.0 * kmax if smooth else 0.0)
        need_grad = torch.is_grad_enabled() and (p.requires_grad or _GRAPH.get())
        if smooth:
            k = self.k.value(p) if isinstance(self.k, Scalar) else _t(self.k, p).expand(n)
            m = torch.full((n,), FAR, dtype=p.dtype, device=p.device)
            s = torch.zeros((n,), dtype=p.dtype, device=p.device)
        else:
            out = torch.full((n,), FAR, dtype=p.dtype, device=p.device)
        # a blend radius that varies (the fat layer's) reaches only 6 k of its own point, not 6 × the body's largest k
        reach = band + 6.0 * k.detach() if smooth and isinstance(self.k, Scalar) else pad
        for ci, idx in self.reached(p, reach):
            child = self.children[ci]
            child_pad = pad if (isinstance(reach, Tensor) and p.device.type == "cuda") else (float(reach[idx].max()) if isinstance(reach, Tensor) else pad)
            d = child.sdf(p[idx], child_pad)
            if smooth:
                ki = k[idx]
                m_old = m[idx]
                m_new = torch.minimum(m_old, d)
                s_new = s[idx] * torch.exp(-(m_old - m_new) / ki) + torch.exp(-(d - m_new) / ki)
                if need_grad:
                    m = m.index_put((idx,), m_new)
                    s = s.index_put((idx,), s_new)
                else:
                    m[idx] = m_new
                    s[idx] = s_new
            else:
                if need_grad:
                    out = out.index_put((idx,), torch.minimum(out[idx], d))
                else:
                    out[idx] = torch.minimum(out[idx], d)
        if smooth:
            reached = s > 0
            return torch.where(reached, m - k * torch.log(torch.clamp(s, min=1e-30)), torch.full_like(m, FAR))
        return out

    def nearest(self, p: Tensor, band: float = FAR) -> tuple[Tensor, Tensor]:
        """For each point the index of the child with the smallest value (-1 where none was reached) and that value."""
        orig_device = p.device
        if orig_device.type == "cpu" and p.shape[0] >= 64 and not p.requires_grad and not (_GRAPH.get() and torch.is_grad_enabled()):
            dev = default_device()
            if dev.type == "cuda":
                p = p.to(dev)
        n = p.shape[0]
        best = torch.full((n,), FAR, dtype=p.dtype, device=p.device)
        which = torch.full((n,), -1, dtype=torch.long, device=p.device)
        for i, idx in self.reached(p, band):
            child = self.children[i]
            d = child.sdf(p[idx], band)
            better = d < best[idx]
            sel = idx[better]
            best[sel] = d[better]
            which[sel] = i
        if best.device != orig_device:
            return which.to(orig_device), best.to(orig_device)
        return which, best

    def bounds(self):
        if self._bounds is None:
            if not self.children:
                z = torch.zeros(3, dtype=torch.float64)
                self._bounds = (z + FAR, z - FAR)
            else:
                los, his = zip(*(c.bounds() for c in self.children))
                grow = self._kmax() * math.log(max(2, len(self.children)))
                self._bounds = (torch.stack(los).min(0).values - grow, torch.stack(his).max(0).values + grow)
        return self._bounds


class Intersect(Node):
    """Intersection: maximum (`k` 0) or smooth maximum k·ln Σ exp(dᵢ/k). Points outside any child's box are outside."""

    def __init__(self, children: Sequence[Node], k=0.0, name: str | None = None):
        self.children, self.k, self.name = list(children), k, name

    def sdf(self, p, band=FAR):
        k = float(_vec(self.k))
        ds = [c.sdf(p, band + 6 * k) for c in self.children]
        D = torch.stack(ds, -1)
        if k <= 0:
            return D.max(-1).values
        return k * torch.logsumexp(D / k, dim=-1)

    def bounds(self):
        los, his = zip(*(c.bounds() for c in self.children))
        return torch.stack(los).max(0).values, torch.stack(his).min(0).values


class Subtract(Node):
    """`a` minus `b`: max(a, -b), or smoothed by `k` (the carve: canals, the navel, orbits, foramina)."""

    def __init__(self, a: Node, b: Node, k=0.0, name: str | None = None):
        self.a, self.b, self.k, self.name = a, b, k, name
        self._b_boxes_on: dict[tuple, tuple[Tensor, Tensor]] = {}

    def sdf(self, p, band=FAR):
        k = float(_vec(self.k))
        da = self.a.sdf(p, band + 6 * k)
        key = (p.device, p.dtype)
        if key not in self._b_boxes_on:
            lo_b, hi_b = self.b.bounds()
            self._b_boxes_on[key] = (lo_b.to(device=p.device, dtype=p.dtype), hi_b.to(device=p.device, dtype=p.dtype))
        lo, hi = self._b_boxes_on[key]
        pad = band + 6 * k
        idx = ((p >= lo - pad) & (p <= hi + pad)).all(-1).nonzero().squeeze(1)
        if idx.numel() == 0:
            return da
        db = self.b.sdf(p[idx], band + 6 * k)
        sub = da[idx]
        if k <= 0:
            cut = torch.maximum(sub, -db)
        else:
            cut = k * torch.logsumexp(torch.stack([sub, -db], -1) / k, -1)
        return da.index_put((idx,), cut)

    def bounds(self):
        return self.a.bounds()


class Offset(Node):
    """`child` grown by `t` (a number or a Scalar): child - t. The child is evaluated with the band widened by max t."""

    def __init__(self, child: Node, t, name: str | None = None):
        self.child, self.t, self.name = child, t, name

    def _tmax(self):
        return self.t.max() if isinstance(self.t, Scalar) else float(_vec(self.t))

    def sdf(self, p, band=FAR):
        # the child's band widens by the largest t, not each point's own: a smooth union lies up to k·ln(n) below its nearest
        # part, so its parts beyond the local t still shape the offset surface where many of them blend
        tm = self._tmax()
        d = self.child.sdf(p, band + max(tm, 0.0))
        t = self.t.value(p) if isinstance(self.t, Scalar) else _t(self.t, p)
        return d - t

    def bounds(self):
        lo, hi = self.child.bounds()
        g = max(self._tmax(), 0.0)
        return lo - g, hi + g


class Shell(Node):
    """A shell of half thickness `half` around the child's surface: |child| - half."""

    def __init__(self, child: Node, half, name: str | None = None):
        self.child, self.half, self.name = child, half, name

    def sdf(self, p, band=FAR):
        h = float(_vec(self.half))
        return self.child.sdf(p, band + h).abs() - _t(self.half, p)

    def bounds(self):
        lo, hi = self.child.bounds()
        h = float(_vec(self.half))
        return lo - h, hi + h


class Transform(Node):
    """The child placed by a rigid 4×4 `M` (local → world) and a uniform `scale`: d = s · child(M⁻¹ p / s)."""

    def __init__(self, child: Node, M, scale=1.0, name: str | None = None):
        self.child, self.M, self.scale, self.name = child, M, scale, name
        self._bounds = None

    def local(self, p: Tensor) -> Tensor:
        M = _t(self.M, p)
        R, t = M[:3, :3], M[:3, 3]
        return ((p - t) @ R) / _t(self.scale, p)

    def sdf(self, p, band=FAR):
        s = _t(self.scale, p)
        return s * self.child.sdf(self.local(p), band / float(_vec(self.scale)))

    def bounds(self):
        if self._bounds is None:
            lo, hi = self.child.bounds()
            lo, hi = lo.clamp(-FAR, FAR), hi.clamp(-FAR, FAR)
            corners = torch.stack([torch.stack([lo[0] if i & 1 == 0 else hi[0], lo[1] if i & 2 == 0 else hi[1],
                                                lo[2] if i & 4 == 0 else hi[2]]) for i in range(8)])
            M = _vec(self.M)
            s = float(_vec(self.scale))
            w = corners * s @ M[:3, :3].T + M[:3, 3]
            self._bounds = (w.min(0).values, w.max(0).values)
        return self._bounds


class Mirror(Node):
    """The child reflected across the plane x = 0 of its frame (the left side's geometry instantiated on the right)."""

    def __init__(self, child: Node, axis: int = 0, name: str | None = None):
        self.child, self.axis, self.name = child, axis, name

    def sdf(self, p, band=FAR):
        flip = torch.ones(3, dtype=p.dtype, device=p.device)
        flip[self.axis] = -1.0
        return self.child.sdf(p * flip, band)

    def bounds(self):
        lo, hi = self.child.bounds()
        lo, hi = lo.clone(), hi.clone()
        a = self.axis
        lo[a], hi[a] = -hi[a], -lo[a]
        return lo, hi


class Warp(Node):
    """The child seen through a point map `fn` (world → child space) that moves points by at most `reach` mm and stretches
    distances by at most `lipschitz` (the value is divided by it, keeping a bound). Bends, bows and twists of a shape."""

    def __init__(self, child: Node, fn: Callable[[Tensor], Tensor], reach: float, lipschitz: float = 1.0, name: str | None = None):
        self.child, self.fn, self.reach, self.lip, self.name = child, fn, reach, lipschitz, name

    def sdf(self, p, band=FAR):
        return self.child.sdf(self.fn(p), band * self.lip) / self.lip

    def bounds(self):
        lo, hi = self.child.bounds()
        return lo - self.reach, hi + self.reach


class Grid(Node):
    """A field sampled on a regular grid (the soft-tissue envelope, anatomy/plan/envelope.py): `values` (nx, ny, nz) at the
    nodes lo + h·(i, j, k), trilinear between them; outside the grid its nearest boundary value plus the distance to the grid
    (a bound, since the grid's edge lies outside the body). `carrier`, when given, carries the derivatives in the plan's
    parameters inside `differentiable()`: its value at the same (detached) points is added and taken out again, so the value
    stays the grid's and the parameters see how the carrier's surface moves."""

    def __init__(self, values, lo, h: float, carrier: Node | None = None, name: str | None = None):
        self.values = torch.as_tensor(values)
        self.lo, self.h, self.carrier, self.name = _vec(lo), float(h), carrier, name
        self._shape = tuple(int(x) for x in self.values.shape)
        self._sy = self._shape[1] * self._shape[2]
        self._sz = self._shape[2]
        self._on: dict[tuple, tuple[Tensor, Tensor, Tensor, Tensor]] = {}

    def _table(self, like: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        key = (like.device, like.dtype)
        if key not in self._on:
            n_t = torch.tensor(self._shape, device=like.device, dtype=torch.long)
            top_t = (n_t - 1).to(like.dtype)
            lo_t = self.lo.to(device=like.device, dtype=like.dtype)
            tab = self.values.to(device=like.device, dtype=like.dtype).reshape(-1)
            self._on[key] = (tab, n_t, top_t, lo_t)
        return self._on[key]

    def sample(self, p: Tensor) -> Tensor:
        table, n, top, lo = self._table(p)
        q = (p - lo) / self.h
        qc = torch.minimum(torch.clamp(q, min=0.0), top)
        outside = _safe_norm(q - qc) * self.h
        i0 = torch.minimum(torch.floor(qc).to(torch.long), n - 2)
        t = qc - i0.to(p.dtype)
        sy, sz = self._sy, self._sz
        base = i0[:, 0] * sy + i0[:, 1] * sz + i0[:, 2]
        out = torch.zeros(p.shape[0], dtype=p.dtype, device=p.device)
        for dx in (0, 1):
            wx = t[:, 0] if dx else 1.0 - t[:, 0]
            for dy in (0, 1):
                wy = t[:, 1] if dy else 1.0 - t[:, 1]
                for dz in (0, 1):
                    wz = t[:, 2] if dz else 1.0 - t[:, 2]
                    out = out + wx * wy * wz * table[base + dx * sy + dy * sz + dz]
        return out + outside

    def sdf(self, p, band=FAR):
        v = self.sample(p)
        if self.carrier is not None and _GRAPH.get() and torch.is_grad_enabled():
            c = self.carrier.sdf(p.detach(), band)
            v = v + (c - c.detach())
        return v

    def bounds(self):
        n = torch.tensor(self.values.shape, dtype=torch.float64)
        return self.lo.clone(), self.lo + (n - 1) * self.h


# ---------------------------------------------------------------------------------------------------------------- evaluation


def clear_bounds(node: Node) -> None:
    """Forget the bounds every node below `node` cached (after a part was moved in place: a volume calibrated against
    the composed body), so culling sees where the parts are now."""
    seen: set[int] = set()
    stack = [node]
    while stack:
        n = stack.pop()
        if n is None or id(n) in seen:
            continue
        seen.add(id(n))
        if hasattr(n, "_bounds"):
            n._bounds = None
        if hasattr(n, "_boxes"):
            n._boxes = None
        if hasattr(n, "_boxes_on"):
            n._boxes_on = {}
        if hasattr(n, "_b_boxes_on"):
            n._b_boxes_on = {}
        stack += list(getattr(n, "children", None) or [])
        stack += [getattr(n, a, None) for a in ("child", "a", "b") if isinstance(getattr(n, a, None), Node)]


WALK_CHUNK = 1 << 16  # points per chunk once they are walked in space (`evaluate`)
WALK_CELL = 20.0  # mm: the cells the Z-order walk visits


def walk(p: Tensor) -> Tensor:
    """A permutation that visits the points cell by cell along a Z-order curve: its chunks are compact regions, so the bounds
    culling of unions and tubes keeps working in each (a mesh's own vertex order spans the body in every chunk, and every
    part's every segment was evaluated for it)."""
    q = p.detach()
    c = torch.floor((q - q.min(0).values) / WALK_CELL).to(torch.int64).clamp(0, (1 << 16) - 1)
    key = torch.zeros(q.shape[0], dtype=torch.int64, device=q.device)
    for bit in range(16):
        for axis in range(3):
            key |= ((c[:, axis] >> bit) & 1) << (3 * bit + axis)
    return torch.argsort(key)


def evaluate(node: Node, p: Tensor, band: float = FAR, chunk: int = CHUNK) -> Tensor:
    """`node.sdf` over the points, in one call up to `chunk` of them, else in chunks of nearby points (`walk`: memory stays
    bounded and each chunk is a compact region; gradients flow through every chunk)."""
    orig_device = p.device
    if orig_device.type == "cpu" and p.shape[0] >= 4096 and not p.requires_grad and not (_GRAPH.get() and torch.is_grad_enabled()):
        dev = default_device()
        if dev.type == "cuda":
            p = p.to(dev)
    if p.shape[0] <= chunk:
        out = node.sdf(p, band)
        return out.to(orig_device) if out.device != orig_device else out
    step = min(chunk, WALK_CHUNK)
    order = walk(p)
    q = p[order]
    vals = torch.cat([node.sdf(q[i:i + step], band) for i in range(0, q.shape[0], step)])
    out = vals[torch.argsort(order)]
    return out.to(orig_device) if out.device != orig_device else out


GRAD_CHUNK = 32768  # points per autograd pass (each chunk's graph is freed before the next)
_GRAPH: contextvars.ContextVar[bool] = contextvars.ContextVar("anatomy_field_graph", default=False)


@contextlib.contextmanager
def differentiable():
    """Inside it, gradients and value_and_gradient keep their graphs in the nodes' parameters (central differences: the
    mold's Jacobian runs reverse over reverse through the whole build). Outside it they come back as plain tensors from
    one autograd pass, so a build's thousands of gradients never chain one graph through every muscle."""
    token = _GRAPH.set(True)
    try:
        yield
    finally:
        _GRAPH.reset(token)


def _autograd(node: Node, p: Tensor, band: float) -> tuple[Tensor, Tensor] | None:
    """(values, gradient) as plain tensors from one forward and one backward pass, or None inside `differentiable()`
    with grad mode on, or where the field has no autograd path (central differences then)."""
    if _GRAPH.get() and torch.is_grad_enabled():
        return None
    orig_device = p.device
    if orig_device.type == "cpu" and p.shape[0] >= 4096:
        dev = default_device()
        if dev.type == "cuda":
            p = p.to(dev)
    fs, gs = [], []
    order = walk(p) if p.shape[0] > GRAD_CHUNK else None
    pts = p if order is None else p[order]
    token = _GRAPH.set(False)
    try:
        # one graph per chunk of nearby points, freed by its backward pass: a whole mesh at once kept every intermediate of
        # the composed body for every vertex (a 50 GB projection)
        for i in range(0, max(pts.shape[0], 1), GRAD_CHUNK):
            with torch.enable_grad():
                q = pts[i:i + GRAD_CHUNK].detach().requires_grad_(True)
                f = node.sdf(q, band)
                if not f.requires_grad:
                    return None
                (g,) = torch.autograd.grad(f.sum(), q, allow_unused=True)
            if g is None:
                return None
            fs.append(f.detach())
            gs.append(g.detach())
    except RuntimeError:
        return None
    finally:
        _GRAPH.reset(token)
    f, g = torch.cat(fs), torch.cat(gs)
    if order is not None:
        back = torch.argsort(order)
        f, g = f[back], g[back]
    if not bool(torch.isfinite(g).all()):
        return None
    if f.device != orig_device:
        return f.to(orig_device), g.to(orig_device)
    return f, g


def value_and_gradient(node: Node, p: Tensor, band: float = FAR) -> tuple[Tensor, Tensor]:
    """The field and its gradient at the points: one forward and one backward pass, plain tensors (inside
    `differentiable()`, or where the field has no autograd path, the evaluation and central differences with graphs)."""
    out = _autograd(node, p, band)
    if out is not None:
        return out
    return evaluate(node, p, band), gradient(node, p, h=0.25, band=band)


def gradient(node: Node, p: Tensor, h: float | None = None, band: float = FAR) -> Tensor:
    """Field gradient: exact by autograd (one backward pass, a plain tensor; mirror-symmetric, so a left and a right
    instance get mirrored gradients), or by central differences along the axes (6 evaluations; differentiable in the node's
    parameters) inside `differentiable()` or with a step `h` (mm: a macroscopic normal that reads across sutures)."""
    if h is None:
        out = _autograd(node, p, band)
        if out is not None:
            return out[1]
        h = 0.25
    eye = torch.eye(3, dtype=p.dtype, device=p.device) * h
    n = p.shape[0]
    if n > 0 and 6 * n <= CHUNK and not (_GRAPH.get() and torch.is_grad_enabled()) and not p.requires_grad:
        shifts = torch.cat([eye, -eye], dim=0)
        pts6 = (p[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
        vals = evaluate(node, pts6, band + 2 * h).reshape(2, 3, n)
        return (vals[0] - vals[1]).transpose(0, 1) / (2 * h)
    cols = [(evaluate(node, p + eye[i], band + 2 * h) - evaluate(node, p - eye[i], band + 2 * h)) / (2 * h) for i in range(3)]
    return torch.stack(cols, -1)


def _fast_val_grad(node: Node, p: Tensor, band: float, h: float = 0.12) -> tuple[Tensor, Tensor]:
    """Fast 4-point forward difference (values, gradient) in no_grad mode on spatially walked chunks."""
    orig_device = p.device
    orig_dtype = p.dtype
    dev = default_device()
    work_p = p.detach().to(device=dev, dtype=torch.float32) if (orig_device.type == "cpu" and dev.type == "cuda") else p.detach()
    n = work_p.shape[0]
    order = walk(work_p) if n > GRAD_CHUNK else None
    pts = work_p if order is None else work_p[order]
    eye = torch.eye(3, dtype=pts.dtype, device=pts.device) * h
    shifts = torch.cat([torch.zeros(1, 3, dtype=pts.dtype, device=pts.device), eye], dim=0)  # (4, 3)
    fs, gs = [], []
    step = GRAD_CHUNK
    with torch.no_grad():
        for i in range(0, max(n, 1), step):
            q = pts[i:i + step]
            m = q.shape[0]
            pts4 = (q[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
            vals = node.sdf(pts4, band + 2.0 * h).reshape(4, m)
            f0 = vals[0]
            g0 = (vals[1:] - f0[None, :]).transpose(0, 1) * (1.0 / h)
            fs.append(f0)
            gs.append(g0)
    f, g = torch.cat(fs), torch.cat(gs)
    if order is not None:
        back = torch.argsort(order)
        f, g = f[back], g[back]
    if f.device != orig_device or f.dtype != orig_dtype:
        return f.to(device=orig_device, dtype=orig_dtype), g.to(device=orig_device, dtype=orig_dtype)
    return f, g


def project(node: Node, p: Tensor, iterations: int = 8, band: float = 50.0, step_limit: float = 20.0) -> Tensor:
    """Points moved onto the zero level set along the field gradient (Newton: p ← p - f ∇f / |∇f|², each step clamped to
    `step_limit` mm). Differentiable: the conform of the canonical mesh and the mold both run through it."""
    need_grad = torch.is_grad_enabled()
    for _ in range(iterations):
        if need_grad:
            f = evaluate(node, p, band)  # differentiable in the points and the node's parameters
            if not f.requires_grad and not p.requires_grad and not _GRAPH.get():
                need_grad = False
            g = gradient(node, p, band=band)
        elif p.shape[0] >= 256 and not _GRAPH.get():
            f, g = _fast_val_grad(node, p, band)
        else:
            f, g = value_and_gradient(node, p, band)
        g2 = (g * g).sum(-1) + 1e-12
        step = (f / g2)[:, None] * g
        length = _safe_norm(step)
        scale = torch.clamp(step_limit / length, max=1.0)
        p = p - step * scale[:, None]
    return p


def grid_points(lo, hi, voxel: float, dtype=torch.float32) -> tuple[Tensor, tuple[int, int, int]]:
    """The nodes of a regular grid covering [lo, hi] at `voxel` mm (x fastest last: index (i, j, k) → i·ny·nz + j·nz + k)."""
    lo, hi = _vec(lo), _vec(hi)
    n = [int(math.ceil(float(hi[i] - lo[i]) / voxel)) + 1 for i in range(3)]
    axes = [torch.arange(n[i], dtype=torch.float64) * voxel + float(lo[i]) for i in range(3)]
    X, Y, Z = torch.meshgrid(*axes, indexing="ij")
    return torch.stack([X, Y, Z], -1).reshape(-1, 3).to(dtype), (n[0], n[1], n[2])
