"""Differentiable body measurements on an SDF node (docs/design.md §7): the tape measure of the inverse fit.

`polar_section` casts rays in a slice plane from a centre and returns, per ray, the outermost surface crossing (marched inward from
`r_max` to the first sign change, then bisected to 1e-4 mm). The radius is the implicit function f(c + r·d(θ), params) = 0, so its
derivative is dr/dθ = −(∂f/∂θ)/(∂f/∂r): one Newton correction whose value is zero and whose gradient is that quotient flows to the
node's torch parameters (anything its sdf closes over that requires grad), the centre and the plane. `girth` is the perimeter of the
convex hull of the polar points (a tape measure: it bridges concavities), the hull chosen without grad, its length with grad.
"""
from __future__ import annotations

import math

import torch

from .. import field as F

Tensor = torch.Tensor

MARCH = 2.0  # mm: the step of the inward march (a feature thinner than this between two samples is missed)
BISECT = 16  # halvings of a MARCH bracket: 2 / 2^16 = 3e-5 mm (< 1e-4 mm)
MIN_SLOPE = 1e-3  # |∂f/∂r| under which a crossing is grazing and carries no gradient


def section_axes(normal: Tensor, up: Tensor) -> tuple[Tensor, Tensor]:
    """The in-plane axes (e1, e2): `up` projected into the plane, and normal × e1."""
    n = normal / torch.linalg.norm(normal)
    e1 = up - (up @ n) * n
    e1 = e1 / torch.linalg.norm(e1)
    return e1, torch.linalg.cross(n, e1)


def section_directions(normal: Tensor, up: Tensor, rays: int = 180) -> Tensor:
    """(rays, 3) unit directions around the plane, evenly in angle, starting along e1."""
    e1, e2 = section_axes(normal, up)
    a = torch.arange(rays, dtype=normal.dtype, device=normal.device) * (2.0 * math.pi / rays)
    return torch.cos(a)[:, None] * e1 + torch.sin(a)[:, None] * e2


def _field(node, p: Tensor) -> Tensor:
    return F.evaluate(node, p)


def polar_section(node, centre, normal, up, rays: int = 180, r_max: float = 600.0) -> Tensor:
    """(rays,) outermost crossing radii (mm) of the node's surface along the rays of the plane through `centre` with `normal`
    (`up` fixes the first ray). A ray that never leaves the surface's inside to outside returns 0 and no gradient."""
    centre = torch.as_tensor(centre, dtype=torch.float64)
    normal = torch.as_tensor(normal, dtype=torch.float64)
    up = torch.as_tensor(up, dtype=torch.float64)
    d = section_directions(normal, up, rays)
    dd = d.detach()
    c0 = centre.detach()
    with torch.no_grad():
        radii = torch.arange(int(r_max / MARCH), -1, -1, dtype=torch.float64) * MARCH  # r_max … 0
        pts = (c0[None, None, :] + radii[None, :, None] * dd[:, None, :]).reshape(-1, 3)
        f = _field(node, pts).reshape(rays, -1).to(torch.float64)
        inside = f <= 0.0
        # the first inside sample from the outside, preceded by an outside one
        hit = inside[:, 1:] & ~inside[:, :-1]
        found = hit.any(1)
        k = torch.argmax(hit.to(torch.int8), 1)  # index of the outside sample
        hi = radii[k]  # outside
        lo = radii[k + 1]  # inside
        for _ in range(BISECT):
            mid = 0.5 * (hi + lo)
            fm = _field(node, c0 + mid[:, None] * dd).to(torch.float64)
            out = fm > 0.0
            hi = torch.where(out, mid, hi)
            lo = torch.where(out, lo, mid)
        r = 0.5 * (hi + lo)
        r = torch.where(found, r, torch.zeros_like(r))
        # ∂f/∂r along the ray at the crossing (plain tensors)
        p = c0 + r[:, None] * dd
        _, g = F.value_and_gradient(node, p)
        slope = (g.to(torch.float64) * dd).sum(-1)
        ok = found & (slope.abs() > MIN_SLOPE)
        slope = torch.where(ok, slope, torch.ones_like(slope))
    if not torch.is_grad_enabled():
        return r
    # one implicit-function step: the value stays r, the gradient is −(∂f/∂θ)/(∂f/∂r) through f's dependence on the parameters,
    # the centre and the plane (the point moves with them); the reference slope is held fixed
    with torch.enable_grad():
        pg = centre[None, :] + r[:, None] * d
        fg = F.evaluate(node, pg).to(torch.float64)
    fg = torch.where(ok, fg, torch.zeros_like(fg))
    return r - (fg - fg.detach()) / slope


def polar_sections_batch(node, specs: list[tuple[Tensor, Tensor, Tensor, float, int]], rays: int = 180) -> list[tuple[Tensor, Tensor]]:
    """Batched `polar_section` across multiple slice planes `(centre, normal, up, r_max, side)` in a single GPU pass per step."""
    if not specs:
        return []
    P = len(specs)
    centres = [torch.as_tensor(c, dtype=torch.float64) for c, _, _, _, _ in specs]
    normals = [torch.as_tensor(n, dtype=torch.float64) for _, n, _, _, _ in specs]
    ups = [torch.as_tensor(u, dtype=torch.float64) for _, _, u, _, _ in specs]
    dirs = [section_directions(n, u, rays) for n, u in zip(normals, ups)]
    c0_all = torch.stack([c.detach() for c in centres], dim=0)  # (P, 3)
    dd_all = torch.stack([d.detach() for d in dirs], dim=0)     # (P, rays, 3)
    sides = torch.tensor([s for _, _, _, _, s in specs], dtype=torch.float64)  # (P,)

    def eval_masked(pts_3d: Tensor, side_per_pt: Tensor) -> Tensor:
        f = _field(node, pts_3d).to(torch.float64)
        return torch.where(side_per_pt * pts_3d[:, 0] >= 0.0, f, torch.clamp(f, min=1.0))

    with torch.no_grad():
        march_pts = []
        march_sides = []
        march_radii = []
        counts = []
        for idx, (_, _, _, r_max, side) in enumerate(specs):
            rad = torch.arange(int(r_max / MARCH), -1, -1, dtype=torch.float64) * MARCH
            march_radii.append(rad)
            pts = (c0_all[idx, None, None, :] + rad[None, :, None] * dd_all[idx, :, None, :]).reshape(-1, 3)
            march_pts.append(pts)
            march_sides.append(torch.full((pts.shape[0],), float(side), dtype=torch.float64))
            counts.append(pts.shape[0])
        all_f = eval_masked(torch.cat(march_pts, dim=0), torch.cat(march_sides, dim=0))
        hi_list, lo_list, found_list = [], [], []
        offset = 0
        for idx, cnt in enumerate(counts):
            rad = march_radii[idx]
            f = all_f[offset:offset + cnt].reshape(rays, -1)
            offset += cnt
            inside = f <= 0.0
            hit = inside[:, 1:] & ~inside[:, :-1]
            found_list.append(hit.any(1))
            k = torch.argmax(hit.to(torch.int8), 1)
            hi_list.append(rad[k])
            lo_list.append(rad[k + 1])
        hi = torch.stack(hi_list, dim=0)        # (P, rays)
        lo = torch.stack(lo_list, dim=0)        # (P, rays)
        found = torch.stack(found_list, dim=0)  # (P, rays)
        side_ray = sides[:, None].expand(P, rays).reshape(-1)
        for _ in range(BISECT):
            mid = 0.5 * (hi + lo)
            pts = (c0_all[:, None, :] + mid[:, :, None] * dd_all).reshape(-1, 3)
            fm = eval_masked(pts, side_ray).reshape(P, rays)
            out = fm > 0.0
            hi = torch.where(out, mid, hi)
            lo = torch.where(out, lo, mid)
        r = 0.5 * (hi + lo)
        r = torch.where(found, r, torch.zeros_like(r))
        p_cross = (c0_all[:, None, :] + r[:, :, None] * dd_all).reshape(-1, 3)
        # For _Half, points with side * x >= 0 have the exact gradient of `node`
        _, g_all = F.value_and_gradient(node, p_cross)
        g_all = g_all.to(torch.float64).reshape(P, rays, 3)
        slope = (g_all * dd_all).sum(-1)
        ok = found & (slope.abs() > MIN_SLOPE) & ((sides[:, None] * p_cross.reshape(P, rays, 3)[:, :, 0]) >= 0.0)
        slope = torch.where(ok, slope, torch.ones_like(slope))

    if not torch.is_grad_enabled():
        return [(r[i], dirs[i]) for i in range(P)]

    with torch.enable_grad():
        c_stack = torch.stack(centres, dim=0)
        d_stack = torch.stack(dirs, dim=0)
        pg = (c_stack[:, None, :] + r[:, :, None] * d_stack).reshape(-1, 3)
        fg_raw = F.evaluate(node, pg).to(torch.float64)
        fg = torch.where(side_ray * pg[:, 0] >= 0.0, fg_raw, torch.clamp(fg_raw, min=1.0)).reshape(P, rays)
    fg = torch.where(ok, fg, torch.zeros_like(fg))
    r_grad = r - (fg - fg.detach()) / slope
    return [(r_grad[i], dirs[i]) for i in range(P)]


def _hull(xy: Tensor) -> list[int]:
    """Convex hull indices (counter-clockwise, Andrew's monotone chain) of (n, 2) points; no grad."""
    pts = xy.detach().cpu().tolist()
    order = sorted(range(len(pts)), key=lambda i: (pts[i][0], pts[i][1]))

    def cross(o, a, b):
        return (pts[a][0] - pts[o][0]) * (pts[b][1] - pts[o][1]) - (pts[a][1] - pts[o][1]) * (pts[b][0] - pts[o][0])

    lower: list[int] = []
    for i in order:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], i) <= 0:
            lower.pop()
        lower.append(i)
    upper: list[int] = []
    for i in reversed(order):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], i) <= 0:
            upper.pop()
        upper.append(i)
    return lower[:-1] + upper[:-1]


def _points(radii: Tensor, directions: Tensor) -> Tensor:
    return radii[:, None] * directions


def girth(radii: Tensor, directions: Tensor) -> Tensor:
    """Perimeter (mm) of the convex hull of the polar points: indices without grad, length with grad. Rays that found no surface
    (radius 0) sit at the centre and are ignored unless they are all there."""
    pts = _points(radii, directions)
    live = (radii.detach() > 0).nonzero().flatten()
    if live.numel() < 3:
        return pts.sum() * 0.0
    pts = pts[live]
    q = pts.detach() - pts.detach().mean(0)
    _, _, vh = torch.linalg.svd(q, full_matrices=False)  # the plane's own 2-D frame for the hull
    idx = _hull(q @ vh[:2].T)
    h = pts[idx]
    return torch.linalg.norm(h - torch.roll(h, -1, 0), dim=-1).sum()


def extent(radii: Tensor, directions: Tensor, axis: Tensor) -> Tensor:
    """Largest spread (mm) of the polar points along a unit `axis` (max − min of the projection)."""
    live = radii.detach() > 0
    s = (_points(radii, directions) @ axis)[live]
    return s.max() - s.min()


def breadth(radii: Tensor, directions: Tensor, axis: Tensor) -> Tensor:
    """The section's width along its lateral in-plane `axis` (e2 of `section_axes` for a torso slice)."""
    return extent(radii, directions, axis)


def depth(radii: Tensor, directions: Tensor, axis: Tensor) -> Tensor:
    """The section's depth along its front-back in-plane `axis` (e1 of `section_axes` when `up` points front)."""
    return extent(radii, directions, axis)


def support(radii: Tensor, directions: Tensor, centre: Tensor, direction) -> Tensor | None:
    """The slice's support (mm) along a horizontal `direction` (x, z): max over the polar points p of p·(x, 0, z), the centre's
    share added. The gradient is the argmax ray's radius derivative (envelope theorem). None when no ray found the surface."""
    u = torch.as_tensor([float(direction[0]), 0.0, float(direction[1])], dtype=radii.dtype)
    u = u / torch.linalg.norm(u)
    live = radii.detach() > 0
    if not bool(live.any()):
        return None
    s = (radii * (directions @ u))[live]
    return s.max() + torch.as_tensor(centre, dtype=radii.dtype).detach() @ u


def section_area(radii: Tensor, directions: Tensor, normal: Tensor) -> Tensor:
    """Area (mm²) of the polygon through the polar points in ray order (shoelace about the centre)."""
    p = _points(radii, directions)
    n = normal / torch.linalg.norm(normal)
    cr = torch.linalg.cross(p, torch.roll(p, -1, 0))
    return 0.5 * (cr @ n).sum().abs()
