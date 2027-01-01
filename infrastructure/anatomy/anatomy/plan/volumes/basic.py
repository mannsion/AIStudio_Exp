"""Basic shaping volumes: ellipsoid, capsule, tube_stations (a canal along stations with per-station radii), fold (a
flattened tube) and viscera (the abdominal mass behind the wall, grown forward by the visceral fat volume).

Frames: a record whose `at` is a segment spec is oriented by that segment (columns lateral, axis, anterior); any other `at`
by world axes. `shift` moves a centre in that frame (mm along lateral, axis, anterior). `density` (g/cm³) is passed to the
tissue mass count (anatomy/plan/body.py) when given.
"""
from __future__ import annotations

import math

import torch

from .. import field as F
from ..body import _explicit
from ..schema import PlanError
from . import Volume, VolumeContext, generator

Tensor = torch.Tensor


def _frame(ctx: VolumeContext) -> tuple[Tensor, Tensor]:
    p, axis, ant, lat = ctx.frame()
    return p, torch.stack([lat, axis, ant], 1)


def _density(ctx: VolumeContext) -> float | None:
    d = ctx.option("density")
    return None if d is None else float(d)


@generator("ellipsoid")
def ellipsoid(ctx: VolumeContext) -> list[Volume]:
    """Shape: `radii` [lateral, axis, anterior] mm, optional `shift`."""
    p, R = _frame(ctx)
    c = p + R @ ctx.param("shift", [0, 0, 0])
    return [ctx.make(F.Ellipsoid(c, ctx.param("radii"), R=R), density=_density(ctx))]


@generator("capsule")
def capsule(ctx: VolumeContext) -> list[Volume]:
    """Shape: `to` (point spec of the other end), `r`, optional `rb` (a round cone)."""
    a = ctx.point(ctx.record["at"])
    b = ctx.point(ctx.raw("to"))
    r = ctx.param("r")
    rb = ctx.option("rb")
    return [ctx.make(F.RoundCone(a, b, r, r if rb is None else rb), density=_density(ctx))]


def _stations(ctx: VolumeContext, rx_key: str, ry_key: str, scale: float) -> tuple[Tensor, Tensor, Tensor]:
    st = ctx.raw("stations")
    if not isinstance(st, list) or len(st) < 2:
        raise PlanError(f"Volume {ctx.id!r}: `stations` is a list of two or more {{at, {rx_key}, {ry_key}}}.")
    pts = ctx.points([s["at"] for s in st])
    rx = torch.stack([ctx.value(s[rx_key]) for s in st]) * scale
    ry = torch.stack([ctx.value(s.get(ry_key, s[rx_key])) for s in st]) * scale
    return pts, rx, ry


def _up(ctx: VolumeContext):
    up = ctx._spec("up")
    return None if up is None else _explicit(ctx.skel, up, ctx.side)


@generator("tube_stations")
def tube_stations(ctx: VolumeContext) -> list[Volume]:
    """A canal or tube through stations `[{at, rx, ry}]` (ry defaults to rx; rx along the `up` hint), `power`, `cap`."""
    pts, rx, ry = _stations(ctx, "rx", "ry", 1.0)
    power = float(ctx.param("power", 2.0))
    cap = float(ctx.param("cap", 1.0))
    return [ctx.make(F.Tube(pts, rx, ry, up=_up(ctx), power=power, cap=cap), density=_density(ctx))]


@generator("fold")
def fold(ctx: VolumeContext) -> list[Volume]:
    """A flattened tube through stations `[{at, width, thickness}]`: width along the `up` hint; `power` (default 3) squares
    the section toward a rounded slab."""
    pts, rx, ry = _stations(ctx, "width", "thickness", 0.5)
    power = float(ctx.param("power", 3.0))
    return [ctx.make(F.Tube(pts, rx, ry, up=_up(ctx), power=power, cap=float(ctx.param("cap", 1.0))), density=_density(ctx))]


@generator("viscera")
def viscera(ctx: VolumeContext) -> list[Volume]:
    """The abdominal mass: an ellipsoid of `radii` [lateral, axis, anterior] whose back sits `back_mm` in front of the axis
    point; the visceral fat volume (`dims.visceral_ml`, multiplied by the visceral dial) deepens it forward from that back,
    so it pushes the abdominal wall out as a firm round belly."""
    p, R = _frame(ctx)
    ant = R[:, 2]
    radii = ctx.param("radii")
    rx, ry, rz = radii[0], radii[1], radii[2]
    organ = 4.0 / 3.0 * math.pi * rx * ry * rz
    fat = torch.clamp(ctx.dim("visceral_ml"), min=0.0) * 1000.0
    depth = 3.0 * (organ + fat) / (4.0 * math.pi * rx * ry)
    c = p + ant * (ctx.param("back_mm") + depth)
    node = F.Ellipsoid(c, torch.stack([rx, ry, depth]), R=R)
    return [ctx.make(node, density=_density(ctx), organ_ml=float(organ) / 1000.0, visceral_ml=float(fat) / 1000.0,
                     depth_mm=float(depth))]
