"""The fat layer: subcutaneous fat thickness by region, scaled by body fat, sex, age and the fat dials, pinned to zero along
fascia, and the smooth offset of the tissue union it makes (docs/design.md §6 steps 5–6, spec/soft-tissue.md §2,
spec/muscles.md §7, spec/geometry.md §1).

Regions (kind "fat"): `{id, sides, sex: F|M|both, at: <point spec on the inner surface (anatomy/plan/body.py)>, dims:
{t_ref_mm: Measure}, bf_slope: {F, M} | number | null, sigma_mm, dial: <expression> | [expressions], trunk: bool}`
(the dial expressions are the fat dials, `"dial.fat_belly"`). `t_ref_mm` is the
thickness at the reference body fat of the sex (meta `law.bf_ref`: the modelling table's F 30 % / M 20 % columns). The
thickness at a region is

    t = max(0, t_ref + bf_slope · (bf − bf_ref))            with the region's own slope (the table's rows), or
    t = t_ref · max(0, (bf − bf_floor) / (bf_ref − bf_floor))   (the law) when the region gives none,

times every `dial` expression it lists and an age term: regions marked `trunk` gain `law.age_trunk_shift` per decade above
`law.age_ref`, the others `law.age_limb_shift` per decade (the trunk shift with age). `thickness_field` blends the regions'
values at their anchors with a density-weighted Gaussian RBF (field.RBF, each region's `sigma_mm`; a weight is divided by
σ², so the narrowest region near a point leads) and multiplies it by a mask
that is `keep` within `width_mm`/2 of every fascia path (kind "fascia": `{id, sides, path: [point specs], width_mm, keep}`: the
iliotibial band, linea alba, thoracolumbar fascia, Achilles and patellar tendons; `keep` (0–1, a number or {F, M}, default 0)
is the share of the fat that stays over the fascia: the skin is tethered there, more firmly in a lean body and a man) and rises
smoothly to 1 over the next `width_mm`/2. `fat_node` offsets the smooth union of the tissue by the thickness with a blend radius 0.5 + 0.25·t mm, so lean
bodies keep their muscle separations and fat ones read smooth; `definition` lists the regions under the law's
`definition_threshold_mm`, where separations show.

The inside-out body (docs/design.md §6 step 2) takes its fat from the depots instead (`depot_field`; plans/<species>/fat/sat.json
`depots`): t(x) = Σ_d t_d(sex, body fat %, BMI)·w_d(x) / max(1, Σ_d w_d) raised to the floors, w_d a Gaussian about the depot's
anchor gated by its segment (the point lies within the segment's reach of its axis, else the weight falls off). The depots are the
`sites` of the sat block (those a depot `replaces` dropped) plus the named ones (buccal, malar and submental pads, pectoral, breast,
sub- and supra-umbilical abdomen, gluteal, trochanteric, inner thigh, infrapatellar, mons pubis, labia majora); the floors are the
bony-prominence floors and the dorsal hand and foot. A depot's amplitude is a torch scalar in `DepotField.amplitudes` (name → mm): the
field is differentiable in each, so the inverse fit can optimise them.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch

from . import field as F
from .body import named_point, point_spec_issues, points_at, segment_axis, segment_frame
from .resolve import Resolved
from .schema import Plan, PlanError
from .skeleton import Skeleton

Tensor = torch.Tensor
# The dial of each depot (plans/<species>/dials/soft.json): the fitted fat as DNA. `depot_amplitudes` reads dial.depot_<id> for every
# depot; this list names them for the dial validator (nothing else spells the ids out) and tests/test_plan_dna.py holds it to sat.json.
DEPOT_DIALS = (
    "depot_flank", "depot_back_lower", "depot_back_upper", "depot_shoulder",
    "depot_upper_arm_front", "depot_upper_arm_back", "depot_forearm", "depot_hand_dorsum",
    "depot_thigh_front", "depot_thigh_back", "depot_thigh_lateral", "depot_calf",
    "depot_shin", "depot_neck", "depot_foot_dorsum", "depot_buccal",
    "depot_malar", "depot_submental", "depot_pectoral", "depot_breast",
    "depot_abdominal_sub", "depot_abdominal_supra", "depot_gluteal", "depot_trochanteric",
    "depot_inner_thigh", "depot_infrapatellar", "depot_mons_pubis", "depot_labia_majora",
)
LAW_KEYS = ("bf_floor", "bf_ref", "definition_threshold_mm", "age_ref", "age_trunk_shift", "age_limb_shift")


def _as(x, like: Tensor) -> Tensor:
    return x.to(device=like.device, dtype=like.dtype) if isinstance(x, Tensor) else torch.as_tensor(x, device=like.device, dtype=like.dtype)


def polyline_distance(p: Tensor, pts: Tensor) -> Tensor:
    """Distance (N,) from points (N, 3) to a polyline (K, 3); one point is a point distance."""
    pts = _as(pts, p)
    if pts.shape[0] == 1:
        pts = torch.cat([pts, pts])
    a, ab = pts[:-1], pts[1:] - pts[:-1]
    ap = p[:, None, :] - a[None]
    t = torch.clamp((ap * ab[None]).sum(-1) / ((ab * ab).sum(-1)[None] + 1e-12), 0.0, 1.0)
    d = ap - t[..., None] * ab[None]
    return torch.sqrt(torch.clamp((d * d).sum(-1), min=1e-24)).min(1).values


@dataclass
class Pin:
    """A fascia path that clamps the thickness: `keep` of it within `half` mm, back to full over the next `half` mm."""
    id: str
    points: Tensor
    half: Tensor
    keep: float = 0.0


class Thickness(F.Scalar):
    """A thickness field: the regions' values blended over their anchors (density-weighted RBF: the narrowest site near a
    point leads; `base` beyond every anchor's reach), times
    the fascia mask. `ids`, `anchors` and `values` are the regions as resolved."""

    def __init__(self, ids: Sequence[str], anchors: Tensor, values: Tensor, sigma: Tensor, base=0.0,
                 pins: Sequence[Pin] = ()):
        self.ids, self.anchors, self.values, self.sigma, self.base = list(ids), anchors, values, sigma, base
        self.pins = list(pins)
        self.rbf = F.RBF(anchors, values, sigma, base, density=True) if self.ids else F.Constant(base)

    def raw(self, p: Tensor) -> Tensor:
        return self.rbf.value(p)

    def mask(self, p: Tensor) -> Tensor:
        m = torch.ones(p.shape[0], dtype=p.dtype, device=p.device)
        for pin in self.pins:
            half = _as(pin.half, p)
            x = torch.clamp((polyline_distance(p, pin.points) - half) / half, 0.0, 1.0)
            m = m * (pin.keep + (1.0 - pin.keep) * (x * x * (3.0 - 2.0 * x)))
        return m

    def value(self, p: Tensor) -> Tensor:
        return self.raw(p) * self.mask(p) if self.pins else self.raw(p)

    def max(self) -> float:
        return self.rbf.max()


def law(plan: Plan) -> dict[str, Any]:
    spec = (plan.meta.get("fat") or {}).get("law")
    missing = [k for k in LAW_KEYS if not isinstance(spec, dict) or k not in spec]
    if missing:
        raise PlanError(f"The fat regions' `law` needs {', '.join(missing)}.")
    return spec


def _sexed(v, sex: str):
    return v.get(sex, v.get("both")) if isinstance(v, dict) else v


def _dials(rec: dict[str, Any]) -> list[str]:
    d = rec.get("dial") or []
    return [d] if isinstance(d, str) else list(d)


def region_thickness(plan: Plan, res: Resolved) -> dict[str, Tensor]:
    """Fat thickness (mm) at each region instance of this body's sex (see the module docstring)."""
    regions = plan.kind("fat")
    if not regions:
        return {}
    L = law(plan)
    sex = res.sex
    bf = res["bodyfat"]
    floor = float(L["bf_floor"])
    ref = float(_sexed(L["bf_ref"], sex))
    decades = torch.clamp(res["age"] - float(L["age_ref"]), min=0.0) / 10.0
    out: dict[str, Tensor] = {}
    for rid, rec in regions.items():
        if rec.get("sex", "both") not in ("both", sex):
            continue
        t_ref = res[f"{rec['base']}.t_ref_mm"]
        slope = _sexed(rec.get("bf_slope"), sex)
        if slope is None:
            t = t_ref * torch.clamp((bf - floor) / (ref - floor), min=0.0)
        else:
            t = torch.clamp(t_ref + res.value(slope) * (bf - ref), min=0.0)
        for e in _dials(rec):
            t = t * res.value(e)
        shift = float(L["age_trunk_shift"] if rec.get("trunk") else L["age_limb_shift"])
        out[rid] = t * torch.clamp(1.0 + shift * decades, min=0.0)
    return out


def definition(plan: Plan, res: Resolved) -> dict[str, Any]:
    """The regions whose fat is under the law's definition threshold: where muscle separations show through."""
    if not plan.kind("fat"):
        return {"definition_threshold_mm": None, "defined": []}
    thr = float(law(plan)["definition_threshold_mm"])
    return {"definition_threshold_mm": thr,
            "defined": sorted(k for k, v in region_thickness(plan, res).items() if float(v) < thr)}


def validate_records(plan: Plan) -> list[str]:
    """What is wrong with the fat regions and fascia records, in words."""
    issues = []
    if plan.kind("fat"):
        try:
            law(plan)
        except PlanError as e:
            issues.append(str(e))
    for base, rec in plan.bases("fat").items():
        where = f"fat {base}"
        if rec.get("sex", "both") not in ("both", "F", "M"):
            issues.append(f"{where}: sex is F, M or both.")
        if "t_ref_mm" not in (rec.get("dims") or {}):
            issues.append(f"{where}: needs dims.t_ref_mm.")
        if "sigma_mm" not in rec:
            issues.append(f"{where}: needs sigma_mm.")
        issues += point_spec_issues(rec.get("at"), f"{where}.at")
        for e in _dials(rec):
            if not isinstance(e, str) or not e.startswith("dial."):
                issues.append(f"{where}: `dial` lists dial expressions (dial.<id>), not {e!r}.")
    for base, rec in plan.bases("fascia").items():
        where = f"fascia {base}"
        path = rec.get("path")
        if not isinstance(path, list) or not path:
            issues.append(f"{where}: needs a `path` of point specs.")
        else:
            for i, p in enumerate(path):
                issues += point_spec_issues(p, f"{where}.path[{i}]")
        if "width_mm" not in rec:
            issues.append(f"{where}: needs width_mm.")
        keep = rec.get("keep", 0.0)
        for v in (keep.values() if isinstance(keep, dict) else [keep]):
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not 0.0 <= v <= 1.0:
                issues.append(f"{where}: keep is a share from 0 to 1 (or one per sex).")
                break
    from .envelope import validate_spec
    from .fascia import validate_spec as validate_fascia
    return issues + validate_spec(plan) + validate_fascia(plan)


def fascia_pins(plan: Plan, skel: Skeleton, inner: F.Node) -> list[Pin]:
    pins = []
    for fid, rec in plan.kind("fascia").items():
        path = rec.get("path")
        if not isinstance(path, list) or not path:
            raise PlanError(f"Fascia {fid!r} needs a `path` of point specs.")
        pts = points_at(skel, inner, [(p, rec.get("side")) for p in path])
        keep = float(_sexed(rec.get("keep", 0.0), skel.res.sex))
        pins.append(Pin(fid, pts, 0.5 * skel.res.value(rec["width_mm"]), keep))
    return pins


def thickness_field(plan: Plan, res: Resolved, skel: Skeleton, inner: F.Node) -> Thickness:
    """The fat thickness over the body: the regions' values at their anchors on the inner surface, fascia-masked."""
    values = region_thickness(plan, res)
    ids = list(values)
    recs = [plan.get("fat", i) for i in ids]
    for i, r in zip(ids, recs):
        if "at" not in r or "sigma_mm" not in r:
            raise PlanError(f"Fat region {i!r} needs `at` and `sigma_mm`.")
    anchors = points_at(skel, inner, [(r["at"], r.get("side")) for r in recs])
    vals = torch.stack([values[i] for i in ids]) if ids else torch.zeros(0, dtype=torch.float64)
    sigma = torch.stack([res.value(r["sigma_mm"]) for r in recs]) if ids else torch.zeros(0, dtype=torch.float64)
    return Thickness(ids, anchors, vals, sigma, 0.0, fascia_pins(plan, skel, inner))


def fat_node(tissue_children: Sequence[F.Node], t: F.Scalar) -> F.Node:
    """The fat layer: the smooth union of the tissue (blend radius 0.5 + 0.25·t mm) offset by the thickness t."""
    k = F.Fn(lambda p: 0.5 + 0.25 * t.value(p), 0.5 + 0.25 * t.max())
    return F.Offset(F.Union(list(tissue_children), k=k), t).named("fat", layer="fat")


# ---------------------------------------------------------------------------------------------------------------- depots


def depot_spec(plan: Plan) -> dict[str, Any]:
    """The sat block's depots resolved to one list: its `sites` less those a depot replaces, then the depots; the segments of
    both; the floors of both."""
    sat = (plan.meta.get("fat") or {}).get("sat")
    dep = (sat or {}).get("depots") if isinstance(sat, dict) else None
    if not isinstance(dep, dict) or not dep.get("items"):
        raise PlanError("The fat meta needs `sat.depots` (plans/<species>/fat/sat.json).")
    replaced = {r for it in dep["items"] for r in it.get("replaces", [])}
    items = [r for r in sat.get("sites", []) if r["id"] not in replaced] + list(dep["items"])
    segs = {sg["id"]: sg for sg in [*sat.get("segments", []), *dep.get("segments", [])]}
    issues = []
    for it in items:
        where = f"fat depot {it.get('id')!r}"
        if it.get("segment") not in segs:
            issues.append(f"{where}: segment {it.get('segment')!r} is not one of the sat segments.")
        if not isinstance(it.get("at"), dict) or not ("landmark" in it["at"] or "segment" in it["at"]):
            issues.append(f"{where}: `at` is a landmark or a segment point.")
        if not isinstance(it.get("sigma_mm"), (int, float)) or it["sigma_mm"] <= 0:
            issues.append(f"{where}: sigma_mm is a positive number.")
        if "bmi" in it:
            b = it["bmi"]
            ok = isinstance(b, dict) and len(b.get("knots", [])) >= 2 and isinstance(b.get("mm"), dict) and all(
                len(v) == len(b["knots"]) for v in b["mm"].values())
            if not ok:
                issues.append(f"{where}: bmi is {{knots, mm: {{F|M: [one per knot]}}}}.")
        elif not all(isinstance(it.get(k), dict) for k in ("t_ref", "slope")):
            issues.append(f"{where}: needs t_ref and slope per sex (or bmi).")
    if issues:
        raise PlanError(" ".join(issues))
    return {"items": items, "segments": segs, "floors": [*sat.get("floors", []), *dep.get("floors", [])],
            "gate_mm": float(sat["gate_mm"]), "bf_ref": sat["bf_ref"]}


def _bmi_mm(knots: Sequence[float], mm: Sequence[float], bmi: Tensor) -> Tensor:
    """Piecewise linear mm over the BMI knots, held beyond the first and last."""
    out = torch.full_like(bmi, float(mm[0]))
    for k in range(len(knots) - 1):
        u = torch.clamp((bmi - knots[k]) / (knots[k + 1] - knots[k]), 0.0, 1.0)
        out = out + u * (float(mm[k + 1]) - float(mm[k]))
    return out


def depot_amplitudes(plan: Plan, res: Resolved) -> dict[str, Tensor]:
    """Each depot's thickness amplitude (mm) for this body: max(0, t_ref + slope·(bf − bf_ref)) (the sex's columns) or the BMI
    curve, times the depot's dials and its own dial.depot_<id>; a depot of the other sex is absent."""
    spec = depot_spec(plan)
    sex, bf = res.sex, res["bodyfat"]
    bmi = res["mass"] / (res["stature"] / 1000.0) ** 2
    ref = float(_sexed(spec["bf_ref"], sex))
    out: dict[str, Tensor] = {}
    for it in spec["items"]:
        if it.get("sex", "both") not in ("both", sex):
            continue
        if "bmi" in it:
            col = it["bmi"]["mm"].get(sex)
            if col is None:
                continue
            t = _bmi_mm(it["bmi"]["knots"], col, torch.as_tensor(bmi, dtype=torch.float64))
        else:
            t = torch.clamp(torch.as_tensor(it["t_ref"][sex] + it["slope"][sex] * (bf - ref), dtype=torch.float64), min=0.0)
        for e in _dials(it):
            t = t * res.value(e)
        own = f"dial.depot_{it['id']}"  # the depot's own dial: the multiplier the inverse fit found (`inverse.fit.depot_dna`)
        if own in res.ns:
            t = t * res.ns[own]
        out[it["id"]] = t
    return out


class DepotField(F.Scalar):
    """The depots as a thickness field (see the module docstring). `amplitudes` (name → scalar tensor, mm) are read at every
    evaluation, so a tensor that requires grad carries the derivative; `names[inst_of[i]]` is anchor i's depot."""

    def __init__(self, names: Sequence[str], inst_of: Tensor, anchors: Tensor, sigma: Tensor, seg_of: Tensor, seg_a: Tensor,
                 seg_b: Tensor, seg_scale: Tensor, gate_mm: float, amplitudes: dict[str, Tensor],
                 floor_pts: Tensor | None = None, floor_mm: Tensor | None = None, floor_radius: Tensor | None = None):
        self.names, self.inst_of, self.anchors, self.sigma, self.seg_of = list(names), inst_of, anchors, sigma, seg_of
        self.seg_a, self.seg_b, self.seg_scale, self.gate = seg_a, seg_b, seg_scale, float(gate_mm)
        self.amplitudes = amplitudes
        self.floor_pts, self.floor_mm, self.floor_radius = floor_pts, floor_mm, floor_radius

    def weights(self, p: Tensor) -> Tensor:
        """The gated Gaussian weight of every anchor at points p: (N, anchors)."""
        a = self.anchors.to(p)
        d2 = ((p[:, None, :] - a[None]) ** 2).sum(-1)
        sa, ab = self.seg_a.to(p), (self.seg_b - self.seg_a).to(p)
        ap = p[:, None, :] - sa[None]
        t = torch.clamp((ap * ab[None]).sum(-1) / ((ab * ab).sum(-1)[None] + 1e-12), 0.0, 1.0)
        dv = ap - t[..., None] * ab[None]
        dist = torch.sqrt((dv * dv).sum(-1) + 1e-12)
        excess = torch.clamp(dist - self.seg_scale.to(p)[None], min=0.0)[:, self.seg_of.to(p.device)]
        return torch.exp(-d2 / (2.0 * self.sigma.to(p)[None] ** 2) - 0.5 * (excess / self.gate) ** 2)

    def floor(self, p: Tensor) -> Tensor:
        if self.floor_pts is None or self.floor_pts.shape[0] == 0:
            return torch.zeros(p.shape[0], dtype=p.dtype, device=p.device)
        d = torch.sqrt(((p[:, None, :] - self.floor_pts.to(p)[None]) ** 2).sum(-1) + 1e-12)
        x = torch.clamp(1.0 - d / self.floor_radius.to(p)[None], 0.0, 1.0)
        return (self.floor_mm.to(p)[None] * x * x * (3.0 - 2.0 * x)).max(1).values

    def value(self, p: Tensor) -> Tensor:
        amp = torch.stack([self.amplitudes[n] for n in self.names]).to(p)[self.inst_of.to(p.device)]
        w = self.weights(p)
        w_sum = w.sum(1)
        if len(self.names) > 1:
            below_neck = torch.clamp((1350.0 - p[:, 1]) / 100.0, 0.0, 1.0)
            glute_band = torch.exp(-0.5 * ((p[:, 1] - 890.0) / 85.0) ** 2) * torch.clamp((-p[:, 2] - 20.0) / 80.0, 0.0, 1.0)
            # Smooth partition-of-unity blend where depots overlap or leave valleys, fading cleanly to 0 far away
            den_low = torch.clamp(w_sum, min=0.45) + (1.0 - 0.55 * below_neck - 0.30 * glute_band) * torch.clamp(w_sum - 1.0, min=0.0)
            fade = torch.clamp(w_sum / 0.15, 0.0, 1.0)
            fade = fade * fade * (3.0 - 2.0 * fade)
            den = fade * den_low + (1.0 - fade) * 1.0
            raw = (w * (1.0 + 0.22 * glute_band)[:, None] * amp[None]).sum(1) / den
        else:
            den = 1.0 + torch.clamp(w_sum - 1.0, min=0.0)
            raw = (w * amp[None]).sum(1) / den
        return torch.maximum(raw, self.floor(p))

    def max(self) -> float:
        top = max([float(v.detach()) for v in self.amplitudes.values()] or [0.0])
        return max(top, float(self.floor_mm.max()) if self.floor_mm is not None and self.floor_mm.numel() else 0.0)


def depot_field(plan: Plan, res: Resolved, skel: Skeleton, amplitudes: dict[str, Tensor] | None = None) -> DepotField:
    """The depot thickness of this body (see the module docstring). `amplitudes` replaces the computed ones (the fit passes its
    leaf tensors; every depot of this sex must be named)."""
    spec = depot_spec(plan)
    amps = depot_amplitudes(plan, res) if amplitudes is None else dict(amplitudes)
    segs = spec["segments"]
    seg_ids: list[str] = []
    seg_a, seg_b, seg_scale = [], [], []

    def segment_index(sid: str, side: str | None) -> int:
        sg = segs[sid]
        key = f"{sid}_{side}" if sg.get("sides") else sid
        if key not in seg_ids:
            sd = side if sg.get("sides") else None
            a, b = (named_point(skel, n, sd) for n in sg["axis"])
            seg_ids.append(key)
            seg_a.append(a), seg_b.append(b), seg_scale.append(float(sg["scale_mm"]))
        return seg_ids.index(key)

    def anchor(at: dict[str, Any], side: str | None, r_mm: float = 0.0) -> Tensor:
        if "landmark" in at:
            return named_point(skel, at["landmark"], side)
        p, a, b = segment_axis(skel, at["segment"], at.get("t", 0.5), side)
        r = float(at.get("r_mm", r_mm))
        if not r or at.get("around") is None:
            return p
        _, ant, lat = segment_frame(a, b, side)
        th = torch.tensor(float(at["around"]) * torch.pi / 180.0, dtype=p.dtype)
        return p + r * (torch.cos(th) * ant + torch.sin(th) * lat)

    names = list(amps)
    pts, sigma, seg_of, inst = [], [], [], []
    for it in spec["items"]:
        if it["id"] not in amps:
            continue
        at_list = [it["at"], *(it.get("extra_at") or [])]
        for side in it.get("sides") or [None]:
            for at_spec in at_list:
                pts.append(anchor(at_spec, side, at_spec.get("r_mm", it.get("r_mm", 0.0))))
                sigma.append(float(at_spec.get("sigma_mm", it["sigma_mm"])))
                seg_of.append(segment_index(at_spec.get("segment_id", it["segment"]), side))
                inst.append(names.index(it["id"]))
    fl_pts, fl_mm, fl_r = [], [], []
    for f in spec["floors"]:
        for side in f.get("sides") or [None]:
            fl_pts.append(anchor(f["at"], side))
            fl_mm.append(float(f["mm"]))
            fl_r.append(float(f["radius_mm"]))
    dt = pts[0].dtype
    return DepotField(names, torch.tensor(inst, dtype=torch.long), torch.stack(pts), torch.tensor(sigma, dtype=dt),
                      torch.tensor(seg_of, dtype=torch.long), torch.stack(seg_a), torch.stack(seg_b),
                      torch.tensor(seg_scale, dtype=dt), spec["gate_mm"], amps,
                      torch.stack(fl_pts) if fl_pts else None, torch.tensor(fl_mm, dtype=dt), torch.tensor(fl_r, dtype=dt))
