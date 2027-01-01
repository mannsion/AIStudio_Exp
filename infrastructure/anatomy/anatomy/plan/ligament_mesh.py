"""Ligaments as geometry (docs/design.md §6, spec/joints.md §5): every bundle of plans/human/ligaments/*.json as a flat band
field, so the skeleton stage can show and export them.

A bundle is a record's `bundles[]` entry; its instance id is `<ligament id>.<bundle name>` (the ligament id carries the side:
`iliofemoral_L.superior`; a bundle without a name takes its index). Its attachments `from` / `via` / `to` are `bone.landmark`
references resolved exactly as anatomy/plan/rom.py does (the bone base id on the record's side, then the landmark in the posed
skeleton). The band is an `F.Tube` along that path whose rounded section is `WIDTH_MM` wide and `THICKNESS_MM` thick, the thin
axis lying along the bones' surface normal. A midpoint is inserted in every span and pushed out along the gradient of the
bones' union until it is `CLEARANCE_MM` outside the bone, so a band that crosses a bony prominence lies over it, not through it.

A bundle takes its width from `dims.width_mm` (a number or a plan expression) on the bundle or on its record when either has
one; no ligament record declares one yet. Bundles whose landmarks are missing or not finite are left out and their ids are
appended to the caller's `missing` list: `ligament_nodes` never raises for them.
"""
from __future__ import annotations

from typing import Any

import torch

from . import field as F
from .resolve import Resolved
from .rom import number
from .schema import Plan, PlanError
from .skeleton import Skeleton, bone_instance

Tensor = torch.Tensor
# UNVERIFIED: typical ligament bands are 5-15 mm wide and 2-3 mm thick (spec/joints.md §5 gives lengths and strains, not
# sections), so the band takes 8 mm by 2.5 mm until a record declares `dims`.
WIDTH_MM = 8.0
THICKNESS_MM = 2.5
CLEARANCE_MM = 1.0  # the lifted midpoint lies this far outside the bones
LIFT_STEPS = 4
LIFT_BAND = 30.0  # mm: the bones' field is read this close to a midpoint


def _ref(plan: Plan, ref: str, side: str | None) -> str:
    """`bone.landmark` with the bone's base id turned into its instance on the ligament's side (as rom.py does)."""
    bone, _, name = ref.partition(".")
    inst = bone if bone in plan.bones else bone_instance(plan, bone, side)
    return f"{inst}.{name}"


def _width(res: Resolved, rec: dict[str, Any], bundle: dict[str, Any]) -> float:
    for src in (bundle, rec):
        w = number((src.get("dims") or {}).get("width_mm"), res)
        if w is not None and w > 0:
            return float(w)
    return WIDTH_MM


def ligament_nodes(plan: Plan, res: Resolved, skel: Skeleton, bones: dict[str, Any],
                   missing: list[str] | None = None) -> dict[str, F.Node]:
    """One world-space band field (mm) per ligament bundle instance; `bones` are the generated bones (their `world` fields).
    The ids of bundles left out for a missing landmark are appended to `missing` when given."""
    paths: list[tuple[str, list[Tensor], float]] = []
    for lid, rec in plan.kind("ligaments").items():
        side = rec.get("side")
        for k, b in enumerate(rec.get("bundles") or []):
            bid = f"{lid}.{b.get('name') or k}"
            try:
                pts = [skel.landmark(_ref(plan, r, side)).detach().to(torch.float64)
                       for r in [b["from"], *(b.get("via") or []), b["to"]]]
            except (PlanError, KeyError):
                pts = []
            if len(pts) < 2 or not all(bool(torch.isfinite(p).all()) for p in pts):
                if missing is not None:
                    missing.append(bid)
                continue
            paths.append((bid, pts, _width(res, rec, b)))
    if not paths:
        return {}

    mids = torch.stack([0.5 * (a + c) for _, pts, _ in paths for a, c in zip(pts, pts[1:])])
    solid = F.Union([b.world for b in bones.values()]) if bones else None
    normals = torch.zeros_like(mids)
    normals[:, 2] = 1.0
    if solid is not None:
        with torch.no_grad():
            for _ in range(LIFT_STEPS):
                f, g = F.value_and_gradient(solid, mids, LIFT_BAND)
                n = torch.linalg.norm(g, dim=1, keepdim=True)
                ok = (n[:, 0] > 1e-6) & (f < CLEARANCE_MM) & (f < LIFT_BAND)
                unit = g / n.clamp(min=1e-9)
                mids = torch.where(ok[:, None], mids + unit * (CLEARANCE_MM - f)[:, None], mids)
                normals = torch.where(ok[:, None], unit, normals)

    out: dict[str, F.Node] = {}
    at = 0
    for bid, pts, width in paths:
        line: list[Tensor] = []
        for i, a in enumerate(pts):
            line.append(a)
            if i + 1 < len(pts):
                line.append(mids[at])
                at += 1
        chord = pts[-1] - pts[0]
        n = normals[at - 1]
        # the section's wide axis (U) lies across the bone surface: perpendicular to the chord and to the normal
        wide = torch.linalg.cross(chord, n)
        up = wide if float(torch.linalg.norm(wide)) > 1e-6 else None
        out[bid] = F.Tube(torch.stack(line), width / 2.0, THICKNESS_MM / 2.0, up=up, name=bid)
    return out
