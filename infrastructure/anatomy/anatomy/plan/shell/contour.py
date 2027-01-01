"""Cross-section contours of the shell (v2): the exact 2D math every torso and limb section uses.

A contour lives in its section's 2D frame: u lateral (+u toward the person's left on the torso, toward lateral on a limb), v
anterior (+v front). It is two half-superellipses joined at v = 0 (the widest line):

    front half (v >= 0): |u-cx|^nf/a^nf + |v|^nf/df^nf = 1;   back half (v <= 0): |u-cx|^nb/a^nb + |v|^nb/db^nb = 1

with semi-breadth `a`, front depth `df`, back depth `db`, exponents nf, nb >= 1.5 (2 is an ellipse, larger is squarer) and a
lateral shift `cx` (a limb's medial bulge). Numpy fits a contour to measured targets at build time (`fit`: breadth and depth are
met by construction, the exponent scale is bisected until the perimeter equals the tape girth); torch evaluates it inside
fields (`radius`, `radial_sdf`, and `radius_batch` for many sections at once, differentiable in every parameter).
Measured girths are tape girths: the convex hull perimeter of the slice (`hull_perimeter`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

Tensor = torch.Tensor
N_MIN = 1.5  # smallest exponent (below it the corners at the widest line turn into cusps)
_TINY = 1e-12  # keeps |x|^n and its exponent derivative finite at x = 0


@dataclass(frozen=True)
class Contour:
    a: float
    df: float
    db: float
    nf: float = 2.0
    nb: float = 2.0
    cx: float = 0.0

    def __post_init__(self):
        if not (self.a > 0 and self.df > 0 and self.db > 0):
            raise ValueError(f"contour extents must be positive: a={self.a} df={self.df} db={self.db}")
        if self.nf < N_MIN - 1e-9 or self.nb < N_MIN - 1e-9:
            raise ValueError(f"contour exponents must be >= {N_MIN}: nf={self.nf} nb={self.nb}")


def _radius_np(c: Contour, theta: np.ndarray) -> np.ndarray:
    """Distance from (cx, 0) to the contour along angle theta (numpy)."""
    co, si = np.abs(np.cos(theta)), np.abs(np.sin(theta))
    front = np.sin(theta) >= 0
    d = np.where(front, c.df, c.db)
    n = np.where(front, c.nf, c.nb)
    return (co ** n / c.a ** n + si ** n / d ** n) ** (-1.0 / n)


def points(c: Contour, n: int = 512) -> np.ndarray:
    """(n, 2) closed polyline (the first point is not repeated), counter-clockwise from +u."""
    theta = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    r = _radius_np(c, theta)
    return np.stack([c.cx + r * np.cos(theta), r * np.sin(theta)], axis=1)


def _polyline_length(p: np.ndarray) -> float:
    return float(np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1).sum())


def perimeter(c: Contour) -> float:
    """Exact to 1e-4 relative: the polyline is refined (nested, so its length only grows toward the truth) until a doubling
    changes it by less than 1e-5 relative."""
    n = 1024
    prev = _polyline_length(points(c, n))
    while n < (1 << 18):
        n *= 2
        cur = _polyline_length(points(c, n))
        done = abs(cur - prev) <= 1e-5 * cur
        prev = cur
        if done:
            break
    return prev


def _cross(a: np.ndarray, b: np.ndarray) -> float:
    """The z of the 2D cross product (numpy 2 refuses 2-vectors in np.cross)."""
    return float(a[0] * b[1] - a[1] * b[0])


def hull_perimeter(pts: np.ndarray) -> float:
    """Perimeter of the 2D convex hull of (N, 2) points: a tape bridges hollows."""
    pts = np.unique(np.asarray(pts, dtype=np.float64).reshape(-1, 2), axis=0)  # sorted by u, then v
    if len(pts) < 2:
        return 0.0

    def half(seq):
        h: list[np.ndarray] = []
        for q in seq:
            while len(h) >= 2 and _cross(h[-1] - h[-2], q - h[-2]) <= 0:
                h.pop()
            h.append(q)
        return h

    lower, upper = half(pts), half(pts[::-1])
    hull = np.array(lower[:-1] + upper[:-1])
    if len(hull) < 2:
        return 0.0
    return _polyline_length(hull)


# A girth within this of its target is met (the perimeter itself is exact to ~1e-5 relative).
MET_MM = 0.01


def fit(breadth: float, depth: float, girth: float, front_share: float = 0.5, ratio: float = 1.0,
        bounds: tuple[float, float] = (1.6, 6.0)) -> tuple[Contour, float]:
    """The contour of the given breadth and depth whose perimeter is the girth: a = breadth/2, df = depth*front_share,
    db = depth*(1-front_share); one scale s with nf = s, nb = s*ratio (never below 1.5) is bisected so the perimeter equals the
    girth (the perimeter grows with s). A girth out of reach at the bounds is clamped; the second value is the remaining
    |girth - perimeter| in mm (0 when met)."""
    lo, hi = bounds

    def make(s: float) -> Contour:
        return Contour(a=breadth / 2.0, df=depth * front_share, db=depth * (1.0 - front_share),
                       nf=max(s, N_MIN), nb=max(s * ratio, N_MIN))

    p_lo, p_hi = perimeter(make(lo)), perimeter(make(hi))
    if girth <= p_lo:
        return make(lo), abs(girth - p_lo) if girth < p_lo - 1e-4 else 0.0
    if girth >= p_hi:
        return make(hi), abs(girth - p_hi) if girth > p_hi + 1e-4 else 0.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        p = perimeter(make(mid))
        if abs(p - girth) < 1e-4:
            lo = hi = mid
            break
        if p < girth:
            lo = mid
        else:
            hi = mid
    c = make(0.5 * (lo + hi))
    left = abs(girth - perimeter(c))
    return c, left if left > MET_MM else 0.0


def lerp(a: Contour, b: Contour, t: float) -> Contour:
    """Parameter interpolation (for spline stations)."""
    m = lambda x, y: x + (y - x) * t
    return Contour(m(a.a, b.a), m(a.df, b.df), m(a.db, b.db), m(a.nf, b.nf), m(a.nb, b.nb), m(a.cx, b.cx))


def _pow(x: Tensor, n: Tensor) -> Tensor:
    return x.clamp_min(_TINY) ** n


def _radius_slope(a, df, db, nf, nb, theta: Tensor, slope: bool):
    """r(theta) and, when asked, dr/dtheta, for tensor parameters of theta's shape (the half is chosen by sign(sin theta))."""
    co, si = torch.cos(theta), torch.sin(theta)
    front = si >= 0
    d = torch.where(front, df, db)
    n = torch.where(front, nf, nb)
    ca, sa = co.abs(), si.abs()
    f = _pow(ca, n) / a ** n + _pow(sa, n) / d ** n
    r = f ** (-1.0 / n)
    if not slope:
        return r, None
    df_dt = n * _pow(ca, n - 1.0) / a ** (n - 1.0) / a * (-si * torch.sign(co)) \
        + n * _pow(sa, n - 1.0) / d ** (n - 1.0) / d * (co * torch.sign(si))
    return r, (-1.0 / n) * f ** (-1.0 / n - 1.0) * df_dt


def radius_batch(a: Tensor, df: Tensor, db: Tensor, nf: Tensor, nb: Tensor, cx: Tensor, theta: Tensor) -> Tensor:
    """Distance from (cx, 0) to each contour along angle theta; every argument is a tensor of the points' shape (or broadcasts
    to it), differentiable in all parameters. The distance is measured from the shifted centre, so cx only moves the
    contour (it is accepted to keep one signature with `lerp` and the section frames)."""
    del cx
    return _radius_slope(a, df, db, nf, nb, theta, False)[0]


def _params(c: Contour, like: Tensor):
    t = lambda x: torch.as_tensor(x, device=like.device, dtype=like.dtype)
    return t(c.a), t(c.df), t(c.db), t(c.nf), t(c.nb)


def radius(c: Contour, theta: Tensor) -> Tensor:
    """Distance from (cx, 0) to the contour along angle theta."""
    return radius_batch(*_params(c, theta), torch.as_tensor(c.cx, dtype=theta.dtype, device=theta.device), theta)


def radial_sdf(c: Contour, u: Tensor, v: Tensor) -> Tensor:
    """About the signed distance of (u, v) to the contour, negative inside: (rho - r) * r / sqrt(r^2 + r'^2), with rho and theta
    measured from (cx, 0). Exact on the contour (the distance estimate of an implicit radial function)."""
    du = u - c.cx
    rho = torch.sqrt(du * du + v * v)
    theta = torch.atan2(v, du)
    r, dr = _radius_slope(*_params(c, theta), theta, True)
    return (rho - r) * r / torch.sqrt(r * r + dr * dr)
