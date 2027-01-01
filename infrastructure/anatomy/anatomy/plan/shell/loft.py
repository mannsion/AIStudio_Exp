"""Lofted segments of the designed hands and feet: measured cross-section contours (`contour.py`) stacked along a straight axis, each
parameter interpolated between its stations by a natural cubic spline (C2: no shading band at a station; the stations are
designed so it does not overshoot), evaluated as an approximate signed distance (the contour's radial distance estimate).

A segment has an origin, a unit axis and a section frame: u lateral and v anterior, both orthogonal to the axis. A station holds
the contour at a position s along the axis: semi-breadth a, front and back depth df/db, exponents nf/nb and the contour centre's
shift (cu, cv) in the section. Past the first and last stations the segment closes with an ellipsoidal cap of length
`cap0`/`cap1` (mm): the section shrinks by sqrt(1 − (Δs/cap)²) to a point (a cap of 0 ends flat). Everything is torch and
differentiable in the station values (the mold fits dials through it).
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Sequence

import numpy as np
import torch

from .. import field as F
from .contour import _radius_slope

Tensor = torch.Tensor
PARAMS = ("a", "df", "db", "nf", "nb", "cu", "cv")


@dataclass
class Station:
    s: float
    a: float
    df: float
    db: float
    nf: float = 2.0
    nb: float = 2.0
    cu: float = 0.0
    cv: float = 0.0


def _pchip_slopes(x: Tensor, y: Tensor) -> Tensor:
    """Fritsch–Carlson slopes (N, P) of the values y (N, P) at the knots x (N,): shape preserving, no overshoot."""
    n = x.shape[0]
    h = x[1:] - x[:-1]
    delta = (y[1:] - y[:-1]) / h[:, None]
    if n == 2:
        return torch.cat([delta, delta], 0)
    d0, d1 = delta[:-1], delta[1:]
    h0, h1 = h[:-1, None], h[1:, None]
    w1, w2 = 2.0 * h1 + h0, h1 + 2.0 * h0
    same = (d0 * d1) > 0
    safe0 = torch.where(same, d0, torch.ones_like(d0))
    safe1 = torch.where(same, d1, torch.ones_like(d1))
    inner = torch.where(same, (w1 + w2) / (w1 / safe0 + w2 / safe1), torch.zeros_like(d0))

    def end(ha, hb, da, db_):
        m = ((2.0 * ha + hb) * da - ha * db_) / (ha + hb)
        m = torch.where(torch.sign(m) != torch.sign(da), torch.zeros_like(m), m)
        return torch.where((torch.sign(da) != torch.sign(db_)) & (m.abs() > 3.0 * da.abs()), 3.0 * da, m)

    first = end(h[0], h[1], delta[0], delta[1])[None]
    last = end(h[-1], h[-2], delta[-1], delta[-2])[None]
    return torch.cat([first, inner, last], 0)


def _natural(x: Tensor, y: Tensor) -> Tensor:
    """The second derivatives (N, P) of the natural cubic spline through (x, y): C2, so the shading of a lofted surface has
    no band at its stations (a C1 interpolant jumps in curvature there)."""
    n = x.shape[0]
    if n < 3:
        return torch.zeros_like(y)
    h = x[1:] - x[:-1]
    rhs = 6.0 * ((y[2:] - y[1:-1]) / h[1:, None] - (y[1:-1] - y[:-2]) / h[:-1, None])
    A = torch.zeros(n - 2, n - 2, dtype=y.dtype, device=y.device)
    idx = torch.arange(n - 2, device=y.device)
    A = A.index_put((idx, idx), 2.0 * (h[:-1] + h[1:]))
    if n > 3:
        A = A.index_put((idx[1:], idx[:-1]), h[1:-1])
        A = A.index_put((idx[:-1], idx[1:]), h[1:-1])
    inner = torch.linalg.solve(A, rhs)
    z = torch.zeros(1, y.shape[1], dtype=y.dtype, device=y.device)
    return torch.cat([z, inner, z], 0)


def _cubic(x: Tensor, y: Tensor, M: Tensor, s: Tensor) -> Tensor:
    """The natural cubic spline with second derivatives M at s (inside [x0, xN]); (len(s), P)."""
    k = torch.clamp(torch.searchsorted(x.detach().contiguous(), s.detach().contiguous()) - 1, 0, x.shape[0] - 2)
    h = (x[k + 1] - x[k])[:, None]
    a = (x[k + 1][:, None] - s[:, None])
    b = (s[:, None] - x[k][:, None])
    return (M[k] * a ** 3 + M[k + 1] * b ** 3) / (6.0 * h) + (y[k] / h - M[k] * h / 6.0) * a + (y[k + 1] / h - M[k + 1] * h / 6.0) * b


def _hermite(x: Tensor, y: Tensor, m: Tensor, s: Tensor) -> Tensor:
    """The cubic Hermite interpolant through (x, y) with slopes m, at s (inside [x0, xN]); (len(s), P)."""
    k = torch.clamp(torch.searchsorted(x.detach().contiguous(), s.detach().contiguous()) - 1, 0, x.shape[0] - 2)
    h = (x[k + 1] - x[k])[:, None]
    t = ((s - x[k])[:, None] / h).clamp(0.0, 1.0)
    t2, t3 = t * t, t * t * t
    return ((2 * t3 - 3 * t2 + 1) * y[k] + (t3 - 2 * t2 + t) * h * m[k]
            + (-2 * t3 + 3 * t2) * y[k + 1] + (t3 - t2) * h * m[k + 1])


class Loft(F.Node):
    """A lofted segment (see the module docstring). `stations` must be sorted by s, at least two."""

    def __init__(self, origin, axis, lateral, stations: Sequence[Station], cap0: float = 0.0, cap1: float = 0.0,
                 name: str | None = None):
        if len(stations) < 2:
            raise ValueError("A loft needs at least two stations.")
        stations = sorted(stations, key=lambda st: float(st.s))
        axis = F._vec(axis)
        axis = axis / axis.norm()
        lateral = F._vec(lateral)
        lateral = lateral - axis * (lateral @ axis)
        lateral = lateral / lateral.norm()
        self.origin, self.axis, self.lateral = F._vec(origin), axis, lateral
        self.anterior = torch.linalg.cross(axis, lateral)
        # the frame is right handed with v = axis × u; flip u's sign convention never: callers give u and get v from it
        self.stations = list(stations)
        self.cap0, self.cap1 = float(cap0), float(cap1)
        self.name = name
        self._bounds = None

    def knots(self, like: Tensor) -> tuple[Tensor, Tensor]:
        """The stations as tensors: positions (N,) and parameters (N, 7) in PARAMS order, on the points' device and dtype."""
        x = torch.stack([F._t(st.s, like) for st in self.stations])
        y = torch.stack([torch.stack([F._t(getattr(st, k), like) for k in PARAMS]) for st in self.stations])
        return x, y

    def params(self, s: Tensor) -> Tensor:
        """The interpolated parameters (len(s), 7) at axial positions s (clamped to the stations' range)."""
        x, y = self.knots(s)
        return _cubic(x, y, _natural(x, y), s.clamp(x[0], x[-1]))

    def local(self, p: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        q = p - F._t(self.origin, p)
        return q @ F._t(self.axis, p), q @ F._t(self.lateral, p), q @ F._t(self.anterior, p)

    def sdf(self, p, band=F.FAR):
        s, u, v = self.local(p)
        x0, x1 = self.stations[0].s, self.stations[-1].s
        par = self.params(s)
        a, df, db, nf, nb, cu, cv = (par[:, i] for i in range(7))
        before, after = s < x0, s > x1
        ds = torch.where(before, x0 - s, torch.where(after, s - x1, torch.zeros_like(s)))
        cap = torch.where(before, torch.full_like(s, self.cap0), torch.full_like(s, self.cap1))
        reach = torch.where(cap > 0, 1.0 - (ds / torch.clamp(cap, min=1e-9)) ** 2, torch.where(ds > 0, -torch.ones_like(s), torch.ones_like(s)))
        f = F._sqrt(torch.clamp(reach, min=0.0))
        uu, vv = u - cu, v - cv
        rho = F._sqrt(uu * uu + vv * vv)
        theta = torch.atan2(vv, uu)
        r, dr = _radius_slope(a, df, db, nf, nb, theta, True)
        rf, drf = r * f, dr * f
        d2 = (rho - rf) * r / F._sqrt(r * r + dr * dr)
        # past the cap the nearest point is its tip (the contour centre at the end station)
        beyond = ds > cap
        tip = F._sqrt(rho * rho + (ds - cap) ** 2)
        del drf
        return torch.where(beyond, tip, d2)

    def bounds(self):
        if self._bounds is None:
            x = torch.tensor([st.s for st in self.stations], dtype=torch.float64)
            ext = torch.tensor([[abs(st.cu) + st.a, max(st.cv + st.df, st.db - st.cv)] for st in self.stations], dtype=torch.float64)
            reach = float(ext.max())
            s0, s1 = float(x[0]) - self.cap0, float(x[-1]) + self.cap1
            corners = []
            for s in (s0, s1):
                for du in (-reach, reach):
                    for dv in (-reach, reach):
                        corners.append(self.origin + self.axis * s + self.lateral * du + self.anterior * dv)
            c = torch.stack(corners)
            self._bounds = (c.min(0).values - 1.0, c.max(0).values + 1.0)
        return self._bounds


def station_fields() -> tuple[str, ...]:
    return tuple(f.name for f in fields(Station))


class Blend(F.Node):
    """The union of the children by the quadratic smooth minimum, folded left to right: min(a, b) − h²·k/4 with
    h = max(k − |a − b|, 0)/k. Where two parts meet the surface swells by at most k/4 (the exponential union of `field.Union`
    swells by k·ln 2 where two equal parts overlap, which rings every joint). `k` is a number or a `field.Scalar` (a blend
    radius that varies over the body: wide at the hips and shoulders, tight at the folds). Children are evaluated only near
    their bounds, as `field.Union` does."""

    def __init__(self, children: Sequence[F.Node], k=0.0, name: str | None = None):
        self.children = [c for c in children if c is not None]
        self.k, self.name = k, name
        self._index = F.Union(self.children)
        self._bounds = None

    def _kmax(self) -> float:
        return self.k.max() if isinstance(self.k, F.Scalar) else float(F._vec(self.k))

    def sdf(self, p, band=F.FAR):
        n = p.shape[0]
        k = self.k.value(p) if isinstance(self.k, F.Scalar) else F._t(self.k, p).expand(n)
        k = torch.clamp(k, min=1e-6)
        out = torch.full((n,), F.FAR, dtype=p.dtype, device=p.device)
        pad = band + self._kmax()
        for ci, idx in self._index.reached(p, pad):
            d = self.children[ci].sdf(p[idx], pad)
            a = out[idx]
            ki = k[idx]
            h = torch.clamp(ki - (a - d).abs(), min=0.0) / ki
            out = out.index_put((idx,), torch.minimum(a, d) - h * h * ki * 0.25)
        return out

    def bounds(self):
        if self._bounds is None:
            lo, hi = self._index.bounds()
            grow = self._kmax() * 0.25
            self._bounds = (lo - grow, hi + grow)
        return self._bounds
