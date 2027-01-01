"""Species-free sheet volumes: a flight or gliding membrane (a patagium) as a thin sheet bounded by an ordered loop of
landmarks (spec/body-plan-schema.md §1, §2 `sheet`, §5 integument `membrane`), and the flight check that reads them.

`membrane`: the record's `path` is the boundary loop, a list of point specs (anatomy/plan/body.py: `{"joint": id}`,
`{"landmark": "bone.name"}`, ...), in order around the sheet. The sheet is the fan of triangles from the loop's centroid,
each a planar slab `dims.thickness_mm` thick (rounded edges), smooth-unioned; so it follows the skeleton in every pose and
pleats where the loop folds. Its `meta` carries the boundary points, the sheet area and the planform area (projected on the
horizontal plane), in mm².

`flight_check(plan, res, skel)`: wing loading = body mass / the planform area of the airfoil surfaces named by plan.json
`allometry.wing_loading_check.surfaces` (every side), against `envelope_kg_m2`. The check's `action` is "flag": a loading
outside the envelope is reported, never a failure (a 10 m, 400 kg wyvern flags as the pterosaur mass debate does).
"""
from __future__ import annotations

from typing import Any

import torch

from .. import field as F
from ..resolve import Resolved
from ..schema import Plan, PlanError
from ..skeleton import Skeleton
from . import Volume, VolumeContext, generator

Tensor = torch.Tensor


def boundary(ctx: VolumeContext) -> Tensor:
    """The membrane's boundary loop (N, 3), world, float64."""
    path = ctx.record.get("path")
    if not isinstance(path, list) or len(path) < 3:
        raise PlanError(f"Volume {ctx.id!r}: a membrane's `path` is a loop of three or more point specs.")
    return ctx.points(path)


def sheet_area_mm2(loop: Tensor) -> Tensor:
    """Area of the centroid fan over a loop (N, 3): the membrane as built."""
    c = loop.mean(0)
    a, b = loop - c, torch.roll(loop, -1, 0) - c
    x = torch.linalg.cross(a, b)
    return 0.5 * torch.sqrt((x * x).sum(-1) + 1e-18).sum()


def planform_area_mm2(loop: Tensor) -> Tensor:
    """Area of the loop projected on the horizontal (x, z) plane (shoelace): the area that carries the weight."""
    x, z = loop[:, 0], loop[:, 2]
    return 0.5 * torch.abs((x * torch.roll(z, -1) - torch.roll(x, -1) * z).sum())


@generator("membrane")
def membrane(ctx: VolumeContext) -> list[Volume]:
    """A thin sheet over the fan of its boundary loop (see the module docstring)."""
    loop = boundary(ctx).to(ctx.dtype)
    half = 0.5 * ctx.dim("thickness_mm").to(ctx.dtype)
    c = loop.mean(0)
    tris: list[F.Node] = []
    n = loop.shape[0]
    for i in range(n):
        a, b = loop[i] - c, loop[(i + 1) % n] - c
        la = torch.sqrt((a * a).sum() + 1e-12)
        ex = a / la
        w = b - (b * ex).sum() * ex
        ey = w / torch.sqrt((w * w).sum() + 1e-12)
        zero = 0.0 * la
        poly = torch.stack([torch.stack([zero, zero]), torch.stack([la, zero]), torch.stack([(b * ex).sum(), (b * ey).sum()])])
        tris.append(F.Slab(c, ex, ey, poly, half, round=0.5 * half))
    node = F.Union(tris, k=float(ctx.param("blend", 1.0)))
    loop64 = loop.to(torch.float64)
    return [ctx.make(node, boundary=loop64, area_mm2=float(sheet_area_mm2(loop64)),
                     planform_mm2=float(planform_area_mm2(loop64)))]


def flight_check(plan: Plan, res: Resolved, skel: Skeleton) -> dict[str, Any]:
    """Wing loading of a body against the plan's envelope: {mass_kg, area_m2, loading_kg_m2, envelope_kg_m2, action,
    flagged, surfaces, note}. A plan without `allometry.wing_loading_check` returns None."""
    spec = (plan.species.get("allometry") or {}).get("wing_loading_check")
    if not spec:
        return None
    names = spec.get("surfaces") or []
    surfaces: dict[str, float] = {}
    for vid, rec in plan.kind("volumes").items():
        if rec.get("base") not in names:
            continue
        if rec.get("generator") != "membrane":
            raise PlanError(f"wing_loading_check surface {rec['base']!r} is not a membrane volume.")
        surfaces[vid] = float(planform_area_mm2(boundary(VolumeContext(plan, res, skel, None, rec))))
    missing = sorted(set(names) - {plan.kind("volumes")[v]["base"] for v in surfaces})
    if missing:
        raise PlanError(f"wing_loading_check names surfaces with no membrane volume: {', '.join(missing)}.")
    lo, hi = (float(x) for x in spec["envelope_kg_m2"])
    mass = res.f("mass")
    area = sum(surfaces.values()) / 1.0e6
    loading = mass / area if area > 0 else float("inf")
    flagged = not lo <= loading <= hi
    action = spec.get("action", "flag")
    note = (f"wing loading {loading:.1f} kg/m² is outside the envelope {lo}-{hi} kg/m²" if flagged
            else f"wing loading {loading:.2f} kg/m² is inside the envelope {lo}-{hi} kg/m²")
    return {"mass_kg": mass, "area_m2": area, "loading_kg_m2": loading, "envelope_kg_m2": [lo, hi], "action": action,
            "flagged": flagged, "surfaces": {k: v / 1.0e6 for k, v in surfaces.items()}, "note": note}
