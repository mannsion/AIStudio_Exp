"""The objective of the soft-tissue inverse fit (docs/design.md §7): where the skin is measured, and the residuals of the fit.

`levels(plan, res, skel, targets)` places every girth, breadth and depth target on this skeleton: the torso levels are horizontal
planes at the form's heights (bust, navel, hip, shoulder: `shell.form.frame_of`), a limb level is the shell's own slice
(`shell.levels_of`: arms perpendicular to the limb axis, the legs horizontal as the shell calibrates them). `measure` reads the
skin at them by polar sections (`measure.polar_section`: differentiable radii; the girth is the tape over the convex hull, a
breadth or depth the section's extent), `residuals` scales the errors (girths 1 %, breadths and depths 2 %), adds the bio prior
on the log multipliers and the fat-mass term, and `fat_mass` weighs the subcutaneous fat from the envelope's grids.

UNVERIFIED: a torso slice's rays reach only 0.75 of its larger target extent (an arm hanging beside it is not read); the hip girth
is read at the form's hip level, not at the largest section; the thigh keeps the body's left half as the shell does.

A `Support` is a silhouette edge of a drawn picture: the farthest the segment's horizontal slice at a world height reaches along a
horizontal direction. `support_levels` places it (the slice about the segment's axis at that height, the body's left or right half
for a leg), `measure_support` reads it from the same polar sections as the girths: the support is the slice centre's projection plus
the largest r·(d·u) over the rays, so the derivative is the argmax ray's radius derivative (the envelope theorem; the radius
carries the implicit-function derivative of the crossing). A residual of a support counts SUPPORT_MM mm as one of a girth's 1 %.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import torch

from .. import field as F, targets as T
from ..shell import form
from ..shell.form import levels_of as shell_levels
from . import measure as M

Tensor = torch.Tensor
DT = torch.float64

GIRTH_PCT, EXTENT_PCT, MASS_PCT = 0.01, 0.02, 0.03  # the scale of a residual of 1: share of the target
RAYS = 120
LIMB_REACH, TORSO_REACH = 0.25, 0.75  # r_max: of a limb girth; of a torso slice's larger breadth or depth
DENSITY = 0.9e-6  # kg per mm³: adipose tissue 0.9 g/cm³
BAND_SOFT = 1.5  # mm: the width of the soft step of the fat surface (the Jacobian of the fat mass)
BAND_SAMPLES = 8192  # band voxels that carry the fat mass' derivative (the value counts them all)
FRONT = (0.0, 0.0, 1.0)
SUPPORT_MM = 2.0  # mm: the miss of a support that counts as one residual (a 1 % girth miss)
SUPPORT_REACH = {"trunk": 260.0, "thigh": 140.0, "shank": 100.0, "neck": 90.0}  # mm: r_max of the slice's rays
SUPPORT_SEGMENTS = ("trunk", "thigh_L", "thigh_R", "shank_L", "shank_R", "neck")


@dataclass(frozen=True)
class Support:
    """A drawn silhouette edge: the slice of `segment` at world Y = `height_mm` reaches `target_mm` along `direction` (a unit
    (x, z) in the horizontal plane): max over the slice's points p of p·(x, 0, z). World frame: +Y up, +Z front, +X the subject's
    left. `view` names the picture it was drawn on."""
    segment: str
    height_mm: float
    direction: tuple[float, float]
    target_mm: float
    weight: float = 1.0
    view: str = ""


def kind_of(name: str) -> str:
    """girth, breadth or depth by the target's name."""
    return "breadth" if name.endswith("breadth") else "depth" if name.endswith("depth") else "girth"


@dataclass(frozen=True)
class Level:
    """One reading: the slice plane through `centre` with `normal`; `up` fixes the section's first axis (e1: front-back, e2:
    lateral). `plane` names the section shared by the girth, breadth and depth of one slice; `side` keeps one lateral half."""
    name: str
    kind: str
    plane: str
    centre: Tensor
    normal: Tensor
    up: Tensor
    r_max: float
    side: int = 0


def _vec(v) -> Tensor:
    return torch.as_tensor(v, dtype=DT).detach().clone()


def levels(plan, res, skel, targets: Mapping[str, T.Target], volumes: Mapping[str, object] | None = None) -> dict[str, Level]:
    """The reading of every girth, breadth and depth target the skeleton has a level for (the name is the target's)."""
    fr = form.frame_of(skel, form.design(plan))
    lv = dict(fr.levels)
    if volumes:
        breasts = [v for v in volumes.values() if "nipple" in getattr(v, "meta", {})]
        if breasts:
            lv["bust"] = float(torch.stack([v.meta["nipple"].detach() for v in breasts])[:, 1].mean())
        folds = [v.meta["curves"]["inframammary"].detach() for v in breasts if "inframammary" in (v.meta.get("curves") or {})]
        if folds:
            lv["underbust"] = float(torch.stack([f[:, 1].min() for f in folds]).mean()) - 14.0
    up_front = _vec(FRONT)
    value = lambda n: float(targets[n].value)
    out: dict[str, Level] = {}

    def torso(y: float) -> Tensor:
        return _vec([0.0, y, fr.back(y) + 90.0])

    reach = {}  # slice girth -> r_max of its plane
    for g, b, d in T.SLICES:
        if all(n in targets for n in (b, d)):
            reach[g] = TORSO_REACH * max(value(b), value(d))
    height = {"bust": lv["bust"], "underbust": lv["underbust"], "navel_waist": lv["navel"], "hip": lv["hip"]}
    for g, y in height.items():
        if g in targets:
            out[g] = Level(g, "girth", g, torso(y), _vec([0.0, 1.0, 0.0]), up_front, reach.get(g, LIMB_REACH * value(g)))
    for name, (c, n, _, keep) in shell_levels(fr).items():
        if name in targets and name not in out:
            r = reach.get(name, LIMB_REACH * value(name))
            out[name] = Level(name, "girth", name, _vec(c), _vec(n), up_front, r, 1 if keep is not None else 0)
    for g, b, d in T.SLICES:
        if g in out:
            for n, k in ((b, "breadth"), (d, "depth")):
                if n in targets:
                    p = out["underbust"] if n == "chest_breadth" and "underbust" in out else out[g]
                    out[n] = Level(n, k, p.plane, p.centre, p.normal, p.up, p.r_max)
    if "shoulder_breadth" in targets:
        out["shoulder_breadth"] = Level("shoulder_breadth", "breadth", "shoulder", torso(lv["shoulder"]), _vec([0.0, 1.0, 0.0]),
                                        up_front, TORSO_REACH * value("shoulder_breadth"))
    return out


class _Half(F.Node):
    """A node seen from one lateral half: points on the other side count as outside."""

    def __init__(self, node: F.Node, side: int):
        self.node, self.side = node, side

    def sdf(self, p, band=F.FAR):
        f = self.node.sdf(p, band)
        return torch.where(self.side * p[:, 0] >= 0.0, f, torch.clamp(f, min=1.0))

    def bounds(self):
        return self.node.bounds()


def measure(skin_node: F.Node, lvls: Mapping[str, Level], rays: int = RAYS) -> dict[str, Tensor]:
    """{name: mm} read from the skin (graph kept in the node's parameters when grad is on)."""
    out: dict[str, Tensor] = {}
    unique_planes: list[str] = []
    specs: list[tuple[Tensor, Tensor, Tensor, float, int]] = []
    seen: set[str] = set()
    for lv in lvls.values():
        if lv.plane not in seen:
            seen.add(lv.plane)
            unique_planes.append(lv.plane)
            specs.append((lv.centre, lv.normal, lv.up, lv.r_max, lv.side))
    batched = M.polar_sections_batch(skin_node, specs, rays)
    sections: dict[str, tuple[Tensor, Tensor]] = dict(zip(unique_planes, batched))
    for name, lv in lvls.items():
        radii, d = sections[lv.plane]
        e1, e2 = M.section_axes(lv.normal, lv.up)
        out[name] = M.girth(radii, d) if lv.kind == "girth" else M.breadth(radii, d, e2) if lv.kind == "breadth" else M.depth(radii, d, e1)
    return out


def support_levels(plan, skel, supports: Sequence[Support]) -> list[Level | None]:
    """The slice of every support (None when its height misses the segment). The trunk spans the crotch to the shoulder level; a
    thigh the knee to the crotch; a shank the ankle to the knee; the neck the C7 to the atlanto-occipital joint. The slice centre
    is the segment's axis at that height (the torso as `levels` places it); a leg keeps its own lateral half."""
    fr = form.frame_of(skel, form.design(plan))
    up_front = _vec(FRONT)
    up = _vec([0.0, 1.0, 0.0])
    out: list[Level | None] = []
    for s in supports:
        if s.segment not in SUPPORT_SEGMENTS:
            raise ValueError(f"A support's segment is one of {', '.join(SUPPORT_SEGMENTS)}, not {s.segment!r}.")
        y, kind, side = float(s.height_mm), s.segment.split("_")[0], s.segment[-1:]
        if kind == "trunk":
            ok, c = fr.levels["crotch"] <= y <= fr.levels["shoulder"], np.array([0.0, y, fr.back(y) + 90.0])
        else:
            if kind == "neck":
                a, b = fr.joint("c7_t1"), fr.joint("atlanto_occipital")
            elif kind == "thigh":
                a, b = fr.joint(f"knee_{side}"), fr.joint(f"hip_{side}")
            else:
                a, b = fr.joint(f"ankle_{side}"), fr.joint(f"knee_{side}")
            lo, hi = (a[1], b[1]) if kind != "thigh" else (a[1], fr.levels["crotch"])
            ok = bool(lo <= y <= hi and b[1] > a[1])
            c = a + (b - a) * ((y - a[1]) / (b[1] - a[1])) if b[1] > a[1] else a
            c = np.array([c[0], y, c[2]])
        out.append(Level(s.segment, "support", s.segment, _vec(c), up, up_front, SUPPORT_REACH[kind],
                         0 if kind in ("trunk", "neck") else 1 if side == "L" else -1) if ok else None)
    return out


def measure_support(skin_node: F.Node, lv: Level | None, s: Support, rays: int = RAYS) -> Tensor | None:
    """The support (mm) of `s` read from the skin at its level (graph kept when grad is on); None when the slice finds no surface."""
    if lv is None:
        return None
    node = skin_node if lv.side == 0 else _Half(skin_node, lv.side)
    radii = M.polar_section(node, lv.centre, lv.normal, lv.up, rays, lv.r_max)
    return M.support(radii, M.section_directions(lv.normal, lv.up, rays), lv.centre, s.direction)


COUPLED_DEPOTS = (
    ("gluteal", "trochanteric"),
    ("gluteal", "thigh_back"),
    ("trochanteric", "thigh_lateral"),
    ("thigh_front", "thigh_lateral"),
    ("thigh_back", "inner_thigh"),
    ("abdominal_supra", "abdominal_sub"),
    ("abdominal_sub", "flank"),
    ("abdominal_supra", "flank"),
    ("flank", "back_lower"),
    ("back_lower", "back_upper"),
    ("pectoral", "breast"),
    ("upper_arm_front", "upper_arm_back"),
)
COUPLE_SD = 0.14


def residuals(measured: Mapping[str, Tensor], targets: Mapping[str, T.Target], x: Tensor, prior_sd: float,
              fat_mass: Tensor, fat_target: float, depots: Sequence[str] | None = None,
              supports: Sequence[tuple[Support, Tensor | None]] = (), prior_centre: Tensor | None = None) -> tuple[Tensor, list[dict]]:
    """(r, rows): the fit terms (error over 1 % of a girth, 2 % of a breadth or depth), the supports (error over SUPPORT_MM mm,
    times the support's weight; one that missed its segment adds none), the bio prior (x less `prior_centre`, default 0, over `prior_sd`, one per depot) and the
    mass term (fat mass less its target over 3 % of it). Each row is {term, name, target, value, residual}."""
    r, rows = [], []
    for name, m in measured.items():
        if name not in targets:
            continue
        t = float(targets[name].value)
        res = (m - t) / ((GIRTH_PCT if kind_of(name) == "girth" else EXTENT_PCT) * t)
        r.append(res.reshape(1))
        rows.append({"term": "fit", "name": name, "target": t, "value": float(m.detach()), "residual": float(res.detach())})
    for sup, m in supports:
        if m is None:
            continue
        res = sup.weight * (m - sup.target_mm) / SUPPORT_MM
        r.append(res.reshape(1))
        rows.append({"term": "support", "name": f"{sup.view}:{sup.segment}@{sup.height_mm:g}", "target": float(sup.target_mm),
                     "value": float(m.detach()), "residual": float(res.detach())})
    names = list(depots) if depots is not None else [f"depot{i}" for i in range(x.shape[0])]
    c0 = torch.zeros_like(x) if prior_centre is None else prior_centre.to(x)
    for i, n in enumerate(names):
        bi = (x[i] - c0[i]) / prior_sd
        r.append(bi.reshape(1))
        rows.append({"term": "bio", "name": n, "target": float(c0[i].detach()), "value": float(x[i].detach()), "residual": float(bi.detach())})
    idx = {n: i for i, n in enumerate(names)}
    for a, b in COUPLED_DEPOTS:
        if a in idx and b in idx:
            ia, ib = idx[a], idx[b]
            diff = (x[ia] - c0[ia]) - (x[ib] - c0[ib])
            ci = diff / COUPLE_SD
            r.append(ci.reshape(1))
            rows.append({"term": "bio", "name": f"{a}~{b}", "target": 0.0, "value": float(diff.detach()), "residual": float(ci.detach())})
    mass = (fat_mass - fat_target) / (MASS_PCT * fat_target)
    r.append(mass.reshape(1))
    rows.append({"term": "vol", "name": "fat_kg", "target": float(fat_target), "value": float(fat_mass.detach()), "residual": float(mass.detach())})
    return torch.cat(r), rows


def fat_mass(envelope, fat_grid: F.Grid) -> Tensor:
    """Subcutaneous fat mass (kg): the voxels outside the fascia (E > 0) and inside the fat surface (G < 0) × voxel volume × 0.9
    g/cm³ (the value counts them all). Inside `field.differentiable()` the derivative is a soft surrogate carried by the grid's
    carrier: a sigmoid step of the fat surface (BAND_SOFT mm wide) summed over a fixed random sample of the voxels within three
    steps of it, reweighted to the whole band; d(mass)/d(parameter) is then the surface's motion times its area."""
    dev = F.default_device()
    E, G, h = envelope.fascia.values.to(dev), fat_grid.values.to(dev), fat_grid.h
    mass = torch.tensor(float(((E > 0) & (G < 0)).sum().item()) * h ** 3 * DENSITY, dtype=DT)
    if fat_grid.carrier is None or not (F._GRAPH.get() and torch.is_grad_enabled()):
        return mass
    band = ((E > 0) & (G.abs() < 3.0 * BAND_SOFT)).nonzero()
    n = band.shape[0]
    if n == 0:
        return mass
    if n > BAND_SAMPLES:
        pick = torch.randperm(n, generator=torch.Generator().manual_seed(0))[:BAND_SAMPLES].to(dev)
        band = band[pick]
    p = fat_grid.lo.to(device=dev, dtype=DT) + band.to(DT) * h
    soft = (torch.sigmoid(-F.evaluate(fat_grid, p).to(DT) / BAND_SOFT).sum() * (n / band.shape[0])).cpu() * h ** 3 * DENSITY
    return mass + (soft - soft.detach())
