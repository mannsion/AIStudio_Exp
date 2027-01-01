"""`anatomy_fit` part `tissue`: the muscles and the fat fitted inside a shell (3d-plan.md stage 5, docs/design.md §7).

The skeleton part left its body in the worker's cache (anatomy/plan/build_cache.py); this part grows the muscles on it, the
volumes, the soft-tissue envelope with its fascia (anatomy/plan/envelope.py, fascia.py) and the plan's fat and skin over it,
all through `plan_build`'s own steps, so the live view shows every step (the fascia's sleeves, the fat and skin previews).

At area-sampled shell points p, each a millimetre point of the shell (shell.glb is metres, the character frame), it reads:
- the gap: E(p) − s(p), the signed distance from the fascia E less the skin thickness s: the room the shell leaves for fat;
- the prior: E(p) − fat(p), the thickness the plan's own fat layer (the depot field laid on this fascia, scaled and floored
  per segment) has at p.
The unknowns are the muscle groups' bulk dials (`hyp_<group>`) and, when the plan's fat is the depot field, the depots'
multipliers (`depot_<id>`), each bounded by its dial's range. A point whose nearest tissue part is a muscle of a bulk group
moves with that dial: the muscle's section scales by √(h/h₀) about its medial axis (its volume is the dial times the mass,
its length fixed), so its surface and the fascia over it move out by ρ·(√(h/h₀) − 1), ρ the depth of the muscle's medial
axis under p (`muscle_depths`). The prior moves with the depot amplitudes exactly as the envelope lays them (the field is
linear in the amplitudes: `depot_basis`), scaled by the segment's fat scale and floored at its cover by the same smooth
maximum. Least squares (`solve_dials`, math/lm.py's Levenberg-Marquardt with box bounds): every point's gap − prior over
SIGMA_MM, each segment weighted as one (1/√n of its points), points further off than OUTLIER_MM left out, a prior on each
bulk dial about where the job started (SD_HYP) and on each depot multiplier's log (SD_DEPOT). The body is grown again at the
solved dials and measured again, for at most ROUNDS[quality] growths or until no dial moves by DIAL_TOL.

The fat is the gap of the last growth, clipped at 0; where it is negative (the fascia outside the shell) it is reported
(share of the shell's area, the worst depth). The fat layer is the shell moved in by the skin thickness.

Placement: the skeleton part placed the body on the shell (its skeleton.json, posted with this part: `shellOffsetMm`, the
generator's frame to the shell's, and each nudged bone's `nudgeMm`). The tissue grows in the generator's frame on the cached
skeleton, so the shell is read moved back by the offset, and every part streamed and written is moved onto the shell again
(the bones by their nudges too), as skeleton.json and landmarks.json are.

Outputs: layers.glb (the bones, the ligaments, the muscles, the volumes — eyes, lids, teeth, tongue, glands, which the face
stage's eyes and mouth stand on — and the fat layer; named as plan_build names them, `<layer>:<part>`), layers.view.glb (the
page's decimated copy), muscles.json (`aistudio.body-muscles/1`, plan_build's, each attachment's joint the one its bone hangs
from), measurements.json (plan_build's muscle rows plus the fat per segment, the fit's residual and the rounds). Live: the
muscles on layer `muscle`, the volumes on `volume`, the ligaments on `ligament`, the fat on layer `fat` after every growth,
`feed.measured` muscleKg, fatKg, coverMm and the residual (per segment too).

UNVERIFIED: a muscle grown by its bulk dial keeps its length and widens evenly (the section's √ law); a muscle's neighbours
are not moved by it (the next growth measures them).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from anatomy.job import Job
from anatomy.live import Feed

from . import field as F

Tensor = torch.Tensor
DT = torch.float64

ROUNDS = {"preview": 3, "full": 3, "max": 4}  # body growths at most
SAMPLES = {"preview": 3000, "full": 6000, "max": 12000}  # shell points the fit reads
SIGMA_MM = 1.0  # a point's gap − prior is scored in units of this
OUTLIER_MM = 40.0  # a point whose gap − prior is further off is left out of the fit (hair, a drawn prop)
SD_HYP = 0.3  # the bulk dials' prior about their start (dial units)
SD_DEPOT = 0.25  # the depot multipliers' prior about their start (log)
DIAL_TOL = 0.005  # a solve that moves no dial further ends the rounds
NEAR_MM = 150.0  # how far from a shell point its nearest tissue part is looked for
RHO_MAX = 60.0  # mm: the deepest medial axis a muscle's growth is read from
RHO_STEP = 1.0  # mm between the samples along the inward ray
COVER_K = 1.0  # mm: the envelope's smooth maximum of the scaled fat and the segment's cover (envelope.COVER_K)
FAT_DENSITY = 0.92  # g/cm³ (anatomy/plan/body.py DENSITY["fat"])
LAYERS = ["bones", "muscles", "volumes", "fat", "skin"]  # what each growth builds (plan_build's skin stage)


# ---------------------------------------------------------------------------------------------------------------- the model


@dataclass
class Model:
    """The fit's linearised body at the dials of one growth (see the module docstring); every tensor float64.

    Points: `gap0`, `prior0` (N,) mm, `weight` (N,) (0: left out), `rho` (N,) mm and `var_of` (N,) the bulk variable that moves
    the point (−1: none). Variables: `hyp_now` (the bulk dials grown), `hyp_centre` (their prior's centre), `depot_now`,
    `depot_centre` (the depot multipliers), `a_now` (nd,) the depot amplitudes grown (mm), `B` (N, nd) the field per unit
    amplitude, `floor`, `scale`, `cover` (N,) and `lower`, `upper` (nh + nd,) the dials' bounds."""
    gap0: Tensor
    prior0: Tensor
    weight: Tensor
    rho: Tensor
    var_of: Tensor
    hyp_now: Tensor
    hyp_centre: Tensor
    lower: Tensor
    upper: Tensor
    depot_now: Tensor = field(default_factory=lambda: torch.zeros(0, dtype=DT))
    depot_centre: Tensor = field(default_factory=lambda: torch.zeros(0, dtype=DT))
    a_now: Tensor = field(default_factory=lambda: torch.zeros(0, dtype=DT))
    B: Tensor | None = None
    base: Tensor | None = None
    floor: Tensor | None = None
    scale: Tensor | None = None
    cover: Tensor | None = None


def smooth_max(a: Tensor, b: Tensor, k: float = COVER_K) -> Tensor:
    """envelope.smooth_max in torch: at most k·ln 2 above the larger."""
    m = torch.maximum(a, b)
    return m + k * torch.log1p(torch.exp(-torch.abs(a - b) / k))


def _thick(m: Model, amps: Tensor) -> Tensor:
    """The envelope's fat thickness at the points for these fitted amplitudes: max(B·a + base, floor) scaled, floored at the cover."""
    base = m.base if m.base is not None else torch.zeros_like(m.floor)
    return smooth_max(m.scale * torch.maximum(m.B @ amps + base, m.floor), m.cover)


def residuals(m: Model, v: Tensor) -> Tensor:
    """The rows the fit minimises at variables v (bulk dials, then depot multipliers): the weighted gap − prior of every point,
    then the priors."""
    nh = int(m.hyp_now.shape[0])
    gap = m.gap0
    rows = []
    if nh:
        h = v[:nh]
        ratio = torch.sqrt(h / m.hyp_now)
        moves = (m.var_of >= 0).to(DT)
        gap = gap - m.rho * moves * (ratio[m.var_of.clamp(min=0)] - 1.0)
    prior = m.prior0
    if m.depot_now.shape[0]:
        mult = v[nh:]
        prior = prior + _thick(m, m.a_now * mult / m.depot_now) - _thick(m, m.a_now)
    rows.append(m.weight * (gap - prior) / SIGMA_MM)
    if nh:
        rows.append((v[:nh] - m.hyp_centre) / SD_HYP)
    if m.depot_now.shape[0]:
        rows.append(torch.log(v[nh:] / m.depot_centre) / SD_DEPOT)
    return torch.cat(rows)


def solve_dials(m: Model, max_iter: int = 30) -> tuple[Tensor, dict[str, Any]]:
    """(variables, the solver's report): the bounded least squares of `residuals` from the dials grown."""
    from anatomy.math.lm import levenberg_marquardt

    x0 = torch.cat([m.hyp_now, m.depot_now]).to(DT)
    if x0.shape[0] == 0:
        return x0, {"iterations": 0, "cost": [], "converged": True, "message": "no dial to fit"}
    return levenberg_marquardt(lambda v: residuals(m, v), x0, lower=m.lower, upper=m.upper, max_iter=max_iter)


# ---------------------------------------------------------------------------------------------------------------- measuring


def muscle_depths(node: F.Node, P: Tensor) -> Tensor:
    """For each point, the depth (mm) of the muscle's medial axis under it: the point is projected onto the muscle's surface
    and the field read along the inward normal; the deepest value it reaches (−min, up to RHO_MAX) is the depth."""
    with torch.no_grad():
        Q = F.project(node, P.to(DT), iterations=12, band=NEAR_MM + 50.0)
        n = F.gradient(node, Q).to(DT)
        n = n / torch.clamp(torch.linalg.norm(n, dim=1, keepdim=True), min=1e-9)
        t = torch.arange(0.0, RHO_MAX + RHO_STEP, RHO_STEP, dtype=DT)
        S = Q[:, None, :] - t[None, :, None] * n[:, None, :]
        vals = F.evaluate(node, S.reshape(-1, 3), band=RHO_MAX + 10.0).to(DT).cpu().reshape(len(P), len(t))
    return torch.clamp(-vals.min(1).values, 0.0, RHO_MAX)


def depot_basis(fat_t: Any, P: Tensor) -> tuple[list[str], Tensor, Tensor]:
    """(depot names, B (N, nd): the depot field at P per mm of each depot's amplitude, floor (N,)): `DepotField.value` is
    max(Σ_d B_d·a_d, floor), the weights and their normaliser independent of the amplitudes."""
    import copy

    names = list(fat_t.names)
    probe = copy.copy(fat_t)
    probe.floor_pts = None
    cols = []
    with torch.no_grad():
        for n in names:
            probe.amplitudes = {k: torch.as_tensor(1.0 if k == n else 0.0, dtype=DT) for k in names}
            cols.append(probe.value(P.to(DT)).to(DT).cpu())
        floor = fat_t.floor(P.to(DT)).to(DT).cpu()
    return names, torch.stack(cols, 1) if cols else torch.zeros(len(P), 0, dtype=DT), floor


def _skin_thickness(b: Any) -> Any:
    st = getattr(b.build, "skin_thickness", None)
    if st is not None:
        return st
    from .skin import skin_thickness

    return skin_thickness(b.plan, b.res, b.skel, b.build.layers["inner"])


def gaps(b: Any, P: Tensor) -> tuple[np.ndarray, np.ndarray]:
    """(gap, prior) in mm at the points: the fascia's distance less the skin thickness, and the plan's own fat thickness there."""
    env = b.build.envelope
    with torch.no_grad():
        E = F.evaluate(env.fascia, P.to(DT)).to(DT).cpu()
        s = _skin_thickness(b).value(P.to(DT)).to(DT).cpu()
        fat = F.evaluate(b.build.layers["fat"], P.to(DT)).to(DT).cpu()
    return (E - s).numpy(), (E - fat).numpy()


def segment_maps(b: Any, P: Tensor) -> tuple[Tensor, Tensor]:
    """The envelope's per-segment fat scale and cover at the points (its label grid, trilinear)."""
    from .envelope import LABEL_COARSE

    env = b.build.envelope
    out = []
    for key in ("scale", "cover"):
        grid = F.Grid(torch.from_numpy(np.ascontiguousarray(env.maps[key], np.float64)), torch.from_numpy(np.asarray(env.lo, np.float64)),
                      env.h * LABEL_COARSE)
        with torch.no_grad():
            out.append(grid.sample(P.to(DT)).to(DT).cpu())
    return out[0], out[1]


# ---------------------------------------------------------------------------------------------------------------- the body


def grow(job: Job, feed: Feed, plan: str, dials: dict[str, Any], seed: int, quality: str) -> Any:
    """plan_build's skin-stage steps (resolve, skeleton, the body's steps) on the cached skeleton: a `plan_build.Build` whose
    `build` holds the muscles, the volumes, the envelope, the fat and the skin at these dials."""
    from anatomy.ops import plan_build as PB

    b = PB.Build(job, plan, dict(dials), int(seed), None, list(LAYERS), PB.VOXEL[0], PB.PREVIEW, stage="skin", quality=quality)
    b.feed = feed
    PB.step_resolve(b)
    PB.step_skeleton(b)
    PB.step_bones(b)
    if b.build is None or getattr(b.build, "envelope", None) is None or b.build.envelope.fascia is None:
        raise ValueError(f"The plan {b.plan.name!r} has no soft-tissue envelope (the fat kind's meta `envelope`): there is no fascia to fit "
                         "the fat over.")
    return b


@dataclass
class Point:
    """What one growth measured at the shell's sampled points."""
    gap: np.ndarray
    prior: np.ndarray
    seg: np.ndarray  # segment index (the envelope's)
    rho: Tensor
    var_of: Tensor


def _bulk_dials(b: Any, specs: dict[str, Any]) -> list[tuple[str, str]]:
    """[(group, dial id)] of the bulk dials the plan has, for the groups the body has muscles of."""
    from .muscles import HYPERTROPHY_DIALS

    have = {getattr(m, "group", None) for m in b.build.muscles.values()}
    return [(g, d.removeprefix("dial.")) for g, d in HYPERTROPHY_DIALS.items() if g in have and d.removeprefix("dial.") in specs]


def measure_points(b: Any, P: Tensor, hyp_index: dict[str, int]) -> Point:
    """The gap, prior, segment and the bulk sensitivity (nearest muscle's group and depth) at the points."""
    gap, prior = gaps(b, P)
    seg = b.build.envelope.segment_at(P.numpy())
    parts = list(b.build.tissue)
    var_of = torch.full((len(P),), -1, dtype=torch.long)
    rho = torch.zeros(len(P), dtype=DT)
    if parts and hyp_index:
        with torch.no_grad():
            which, _ = F.Union([q.node for q in parts]).nearest(P.to(DT), NEAR_MM)
        which = which.cpu()
        for i in torch.unique(which).tolist():
            if i < 0 or parts[i].layer != "muscle":
                continue
            group = getattr(b.build.muscles.get(parts[i].id), "group", None)
            if group not in hyp_index:
                continue
            at = torch.nonzero(which == i).reshape(-1)
            rho[at] = muscle_depths(parts[i].node, P[at])
            var_of[at] = hyp_index[group]
            b.job.check()
    return Point(gap, prior, seg, rho, var_of)


def _weights(pt: Point) -> tuple[Tensor, np.ndarray]:
    d = pt.gap - pt.prior
    keep = np.isfinite(d) & (np.abs(d) <= OUTLIER_MM)
    w = np.zeros(len(d))
    for s in np.unique(pt.seg[keep]):
        on = keep & (pt.seg == s)
        w[on] = 1.0 / math.sqrt(int(on.sum()))
    return torch.from_numpy(w), keep


def _seg_name(b: Any, i: int) -> str:
    segs = b.build.envelope.segments
    return segs[int(i)].id if 0 <= int(i) < len(segs) else "outside"


# ---------------------------------------------------------------------------------------------------------------- the shell


def _areas(V: np.ndarray, F_: np.ndarray) -> np.ndarray:
    a = 0.5 * np.linalg.norm(np.cross(V[F_[:, 1]] - V[F_[:, 0]], V[F_[:, 2]] - V[F_[:, 0]]), axis=1)
    out = np.zeros(len(V))
    for k in range(3):
        np.add.at(out, F_[:, k], a / 3.0)
    return out


def _inset(V: np.ndarray, F_: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """The shell moved in along its vertex normals by `depth` mm (the normals turned outward by the enclosed volume's sign)."""
    from .export import vertex_normals

    n = vertex_normals(V, F_)
    vol = float(np.einsum("ij,ij->i", V[F_[:, 0]], np.cross(V[F_[:, 1]], V[F_[:, 2]])).sum()) / 6.0
    if vol < 0:
        n = -n
    return V - n * depth[:, None]


@dataclass
class TissueFit:
    """The fit's outcome: the Build of the last growth, the dials, the fat (gap, mm, unclipped) at every shell vertex and its
    segment, the fit's rows and rounds."""
    b: Any
    dials: dict[str, Any]
    fat_mm: np.ndarray
    seg: np.ndarray
    fat_kg: float
    residual_mm: float
    cover_mm: float
    negative: dict[str, float]
    rounds: list[dict[str, Any]]
    segments: list[dict[str, Any]]
    fat_V: np.ndarray
    faces: np.ndarray


def fit(job: Job, params: dict[str, Any], feed: Feed, V: np.ndarray, F_: np.ndarray) -> TissueFit:
    """The muscles and fat of the body fitted inside the shell (V mm, F_): the rounds of the module docstring."""
    from anatomy.ops import plan_build as PB
    from anatomy.plan.resolve import dial_specs

    from .fat import DepotField

    quality = params.get("quality", "preview")
    if quality not in ROUNDS:
        raise ValueError("quality must be \"preview\", \"full\" or \"max\".")
    seed = int(params.get("seed", 0))
    plan = params.get("plan", "human")
    dials = dict(params.get("dials") or {})
    areas = _areas(V, F_)
    if not float(areas.sum()) > 0.0:
        raise ValueError("The shell has no area.")
    rng = np.random.default_rng(seed)
    count = min(SAMPLES[quality], int(np.count_nonzero(areas > 0)))
    pick = np.sort(rng.choice(len(V), size=count, replace=False, p=areas / areas.sum()))
    P = torch.from_numpy(V[pick].astype(np.float64))
    Pall = torch.from_numpy(V.astype(np.float64))
    rounds: list[dict[str, Any]] = []
    centre: dict[str, float] | None = None
    total = ROUNDS[quality]

    def at(name: str, done: float, total_: float) -> None:
        job.progress(name, done, total_)
        feed.step(name, name[:1].upper() + name[1:], done, total_)

    for r in range(total):
        at(f"tissue: growth {r + 1}/{total}", r, total)
        feed.log(f"tissue growth {r + 1}: " + (", ".join(f"{k} {v:g}" for k, v in sorted(dials.items())
                                                          if k.startswith(("hyp_", "depot_")) and isinstance(v, (int, float))) or "the dials as given"))
        b = grow(job, feed, plan, dials, seed, quality)
        specs = dial_specs(b.plan)
        bulk = _bulk_dials(b, specs)
        hyp_index = {g: i for i, (g, _) in enumerate(bulk)}
        fat_t = b.build.fat_thickness
        depots: list[str] = []
        if isinstance(fat_t, DepotField):
            depots = [n for n in fat_t.names if f"depot_{n}" in specs]
        at("tissue: measure", r, total)
        pt = measure_points(b, P, hyp_index)
        weight, keep = _weights(pt)
        d = pt.gap - pt.prior
        residual = float(np.sqrt(np.mean(d[keep] ** 2))) if keep.any() else float("nan")
        hyp_now = [float(b.res.get(f"dial.{dial}", torch.tensor(1.0))) for _, dial in bulk]
        dep_now = [float(b.res.get(f"dial.depot_{n}", torch.tensor(1.0))) for n in depots]
        if centre is None:
            centre = {**{dial: v for (_, dial), v in zip(bulk, hyp_now)}, **{f"depot_{n}": v for n, v in zip(depots, dep_now)}}
        # the fat of this growth over the whole shell, streamed
        gap_all, _ = gaps(b, Pall)
        seg_all = b.build.envelope.segment_at(V)
        fat_V = _inset(V, F_, _skin_thickness(b).value(Pall).to(DT).cpu().numpy())
        feed.part("fat", "fat", fat_V, F_, max_faces=PB.LIVE_FACES["layer"], replaces="fat")
        fat_kg = float((areas * np.clip(gap_all, 0.0, None)).sum()) * FAT_DENSITY * 1e-6
        rows = [{"id": "residualMm", "on": None, "value": residual}, {"id": "fatKg", "on": None, "value": fat_kg}]
        for s in np.unique(pt.seg[keep]):
            on = keep & (pt.seg == s)
            rows.append({"id": "residualMm", "on": _seg_name(b, s), "value": float(np.sqrt(np.mean(d[on] ** 2)))})
        feed.measured(rows)
        rounds.append({"round": r + 1, "residualMm": residual, "fatKg": fat_kg, "points": int(keep.sum()),
                       "dials": {**{dial: v for (_, dial), v in zip(bulk, hyp_now)}, **{f"depot_{n}": v for n, v in zip(depots, dep_now)}}})
        feed.log(f"tissue growth {r + 1}: residual {residual:.2f} mm over {int(keep.sum())} points, fat {fat_kg:.2f} kg")
        if r == total - 1:
            break
        at("tissue: solve", r, total)
        model_kw: dict[str, Any] = {}
        lower = [float(specs[dial].get("min", 0.0)) for _, dial in bulk]
        upper = [float(specs[dial].get("max", 10.0)) for _, dial in bulk]
        if depots:
            names, B, floor = depot_basis(fat_t, P)
            col = [names.index(n) for n in depots]
            fixed = [i for i, n in enumerate(names) if n not in depots]
            a_all = torch.stack([torch.as_tensor(fat_t.amplitudes[n]).detach().to(DT) for n in names])
            scale, cover = segment_maps(b, P)
            # the depots without a dial keep their amplitude: their share of the field is a constant
            base = B[:, fixed] @ a_all[fixed] if fixed else torch.zeros(len(P), dtype=DT)
            model_kw = {"depot_now": torch.tensor(dep_now, dtype=DT), "depot_centre": torch.tensor([centre[f"depot_{n}"] for n in depots], dtype=DT),
                        "a_now": a_all[col], "B": B[:, col], "base": base, "floor": floor, "scale": scale, "cover": cover}
            lower += [float(specs[f"depot_{n}"].get("min", 0.0)) for n in depots]
            upper += [float(specs[f"depot_{n}"].get("max", 10.0)) for n in depots]
        model = Model(gap0=torch.from_numpy(pt.gap), prior0=torch.from_numpy(pt.prior), weight=weight, rho=pt.rho, var_of=pt.var_of,
                      hyp_now=torch.tensor(hyp_now, dtype=DT), hyp_centre=torch.tensor([centre[dial] for _, dial in bulk], dtype=DT),
                      lower=torch.tensor(lower, dtype=DT), upper=torch.tensor(upper, dtype=DT), **model_kw)
        x, rep = solve_dials(model)
        now = torch.cat([model.hyp_now, model.depot_now])
        moved = float((x - now).abs().max()) if x.shape[0] else 0.0
        feed.log(f"tissue solve {r + 1}: {rep['message']} after {rep['iterations']} iterations, largest dial change {moved:.4f}")
        if moved < DIAL_TOL:
            break
        ids = [dial for _, dial in bulk] + [f"depot_{n}" for n in depots]
        dials = {**dials, **{k: round(float(v), 4) for k, v in zip(ids, x.tolist())}}

    fat_mm = gap_all
    neg = fat_mm < 0.0
    negative = {"share": float(areas[neg].sum() / areas.sum()), "worstMm": float(-fat_mm[neg].min()) if neg.any() else 0.0,
                "vertices": int(neg.sum())}
    if neg.any():
        feed.log(f"fat: the fascia lies outside the shell on {100.0 * negative['share']:.1f} % of its area (at worst "
                 f"{negative['worstMm']:.1f} mm); the fat is 0 there")
    with torch.no_grad():
        cover = float(F.evaluate(b.build.bone_layer, Pall, band=300.0).min())
    segments = []
    for s in np.unique(seg_all):
        on = seg_all == s
        a = areas[on]
        segments.append({"segment": _seg_name(b, s), "fatMm": float((a * np.clip(fat_mm[on], 0.0, None)).sum() / max(a.sum(), 1e-12)),
                         "negativeShare": float(a[fat_mm[on] < 0].sum() / max(a.sum(), 1e-12)), "areaCm2": float(a.sum() / 100.0)})
    return TissueFit(b=b, dials=dials, fat_mm=fat_mm, seg=seg_all, fat_kg=rounds[-1]["fatKg"], residual_mm=rounds[-1]["residualMm"],
                     cover_mm=cover, negative=negative, rounds=rounds, segments=segments, fat_V=fat_V, faces=F_)


# ---------------------------------------------------------------------------------------------------------------- the op part


def placement_of(job: Job) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Where the skeleton part placed the body on the shell (its skeleton.json posted with this part): the offset (mm) and each
    nudged bone's nudge (mm); none without skeleton.json."""
    import json

    try:
        doc = json.loads(job.input("skeleton.json").read_text(encoding="utf-8"))
    except ValueError:
        return np.zeros(3), {}
    offset = np.asarray(doc.get("shellOffsetMm") or [0.0, 0.0, 0.0], np.float64).reshape(3)
    nudges = {str(bid): np.asarray(bone["nudgeMm"], np.float64).reshape(3)
              for bid, bone in (doc.get("bones") or {}).items() if isinstance(bone, dict) and bone.get("nudgeMm")}
    return offset, nudges


class Placed:
    """A feed whose parts are moved by the placement (the generator's frame onto the shell); everything else is the feed's."""

    def __init__(self, feed: Feed, offset: np.ndarray):
        self._feed, self._offset = feed, np.asarray(offset, np.float64)

    def part(self, layer: str, name: str, V: Any, F: Any, **options: Any) -> Any:
        V = V.detach().cpu().numpy() if isinstance(V, torch.Tensor) else np.asarray(V)
        return self._feed.part(layer, name, V.astype(np.float64) + self._offset, F, **options)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._feed, name)


def _mm(V: Any) -> np.ndarray:
    return (V.detach().cpu().numpy() if isinstance(V, torch.Tensor) else np.asarray(V)).astype(np.float64)


def _rig_of(b: Any) -> Any:
    """plan_build.muscles_file reads the deform joints from the canonical rig; here each bone rides with the joint it hangs from."""
    owner = [(bone, joint) for bone, joint in b.skel.parent_joint.items() if joint]
    return SimpleNamespace(deform=SimpleNamespace(ids=[j for _, j in owner], members=[[bone] for bone, _ in owner]))


def fitted(job: Job, params: dict[str, Any], feed: Feed) -> tuple[dict[str, Any], TissueFit]:
    """(the part's result, the fit): the fit, then the muscles extracted and streamed, layers.glb, muscles.json and
    measurements.json written."""
    import json

    from anatomy.mesh import load_mesh
    from anatomy.live import SCALE
    from anatomy.ops import plan_build as PB

    from . import build_cache, decimate, export
    from .body import body_of
    from .fit_shell import _ligaments

    t0 = time.monotonic()
    shell = params.get("shell")
    if not isinstance(shell, str) or not shell:
        raise ValueError("shell must name the shell's mesh file (shell.glb).")
    offset, nudges = placement_of(job)
    feed = Placed(feed, offset)
    if np.any(offset):
        feed.log(f"tissue: on the skeleton's placement, {', '.join(f'{x:.1f}' for x in offset)} mm")
    Vm, F_ = load_mesh(job.input(shell))
    V = Vm / SCALE - offset  # metres (the character frame) to the generator's millimetres, moved back off the shell
    tf = fit(job, params, feed, V, F_)
    b = tf.b

    feed.step("tissue: muscles", "Tissue: muscles", 0, 1)
    job.progress("tissue: muscles", 0, 1)
    # the muscles as grown (not the envelope's clipped copies) when the cache holds that build; else the soft build's
    grown, _ = build_cache.resume(b.keys, "muscles")
    soft = b.body
    if grown is not None and "muscles" in grown.done and "soft" not in grown.done:
        b.body, b.stage = body_of(grown), "muscles"
    b.layers = ["bones", "muscles"]
    PB.step_extract(b)
    b.stage = "muscles"
    measured = PB.measurements(b) or {"schema": "aistudio.body-measurements/1", "rows": [], "warnings": []}
    muscle_kg = float(b.muscle_kg or 0.0)
    # the volumes of the soft build (eyes, lids, teeth, tongue, glands…): the face stage's eyes and mouth stand on them
    volumes: list[tuple[str, Any, Any]] = []
    vols = list((getattr(soft, "volumes", None) or {}).items()) if soft is not None else []
    for i, (vid, vol) in enumerate(vols):
        feed.step("tissue: volumes", "Tissue: volumes", i, len(vols))
        tv = time.monotonic()
        Vv, Fv = PB._extracted(b, "soft", vid, vol.node, 1.0)
        job.check()
        if len(Fv):
            volumes.append((vid, Vv, Fv))
            b.part("volume", vid, Vv, Fv, "volume", tv)
    b.layer_meshes.pop("ligament", None)
    _ligaments(b, np.zeros(3), feed)
    feed.part("fat", "fat", tf.fat_V, tf.faces, max_faces=PB.LIVE_FACES["layer"], replaces="fat")

    feed.step("tissue: write", "Tissue: write", 0, 1)
    job.progress("tissue: write", 0, 1)
    meshes = [{"name": bid, "vertices_mm": _mm(Vb) + offset + nudges.get(bid, 0.0), "faces": Fb, "layer": "bone",
               "extras": {"bone": bid, "class": b.plan.get("bones", bid).get("class")}} for bid, (Vb, Fb) in b.meshes.items()]
    meshes += [{"name": f"ligament:{lid}", "vertices_mm": _mm(Vl) + offset, "faces": Fl, "layer": "ligament", "extras": {"part": lid}}
               for lid, Vl, Fl in b.layer_meshes.get("ligament", [])]
    meshes += [{"name": f"muscle:{mid}", "vertices_mm": _mm(Vq) + offset, "faces": Fq, "layer": "muscle", "extras": {"part": mid}}
               for mid, Vq, Fq in b.layer_meshes.get("muscle", [])]
    meshes += [{"name": f"volume:{vid}", "vertices_mm": _mm(Vv) + offset, "faces": Fv, "layer": "volume", "extras": {"part": vid}}
               for vid, Vv, Fv in volumes]
    meshes.append({"name": "fat", "vertices_mm": _mm(tf.fat_V) + offset, "faces": tf.faces, "layer": "fat",
                   "extras": {"part": "fat", "fatKg": tf.fat_kg}})
    present = [layer for layer in ("bone", "ligament", "muscle", "volume", "fat") if any(m["layer"] == layer for m in meshes)]
    scene_extras = {"aistudioBody": {"schema": PB.SCHEMA, "layers": present, "statureMm": b.stature}}
    export.write_glb(job.output(PB.GLB), meshes, extras=scene_extras)
    before, after, _ = decimate.write_view_meshes(meshes, job.output(PB.GLB_VIEW), scene_extras=scene_extras)
    feed.log(f"layers.view.glb: {before:,} -> {after:,} triangles")
    b.canon = _rig_of(b)
    routed = PB.muscles_file(b)
    if routed is not None:
        for muscle in routed["muscles"]:
            for strand in muscle["strands"]:
                strand["points"] = [[round(float(q[k]) + float(offset[k]), 2) for k in range(3)] for q in strand["points"]]
        job.output(PB.MUSCLES).write_text(json.dumps(routed))
    rows = list(measured.get("rows") or [])
    for s in tf.segments:
        rows.append({"id": f"fat_{s['segment']}", "label": f"Fat, {s['segment'].replace('_', ' ')}", "group": "fat", "value": round(s["fatMm"], 3),
                     "unit": "mm"})
    rows += [{"id": "fat_mass", "label": "Subcutaneous fat mass", "group": "tissue", "value": round(tf.fat_kg, 4), "unit": "kg"},
             {"id": "tissue_residual", "label": "Fat against its prior (RMS)", "group": "tissue", "value": round(tf.residual_mm, 3), "unit": "mm"},
             {"id": "fat_negative_share", "label": "Shell inside the fascia", "group": "tissue", "value": round(tf.negative["share"], 5), "unit": ""}]
    # plan_build's skeleton rows give `warnings` as a count of the rows that carry one (the rows hold the words)
    given = measured.get("warnings")
    warnings = [str(w) for w in given] if isinstance(given, list) else []
    if tf.negative["vertices"]:
        warnings.append(f"The fascia lies outside the shell on {100.0 * tf.negative['share']:.1f} % of its area (at worst "
                        f"{tf.negative['worstMm']:.1f} mm): the fat is 0 there.")
    measured.update({"rows": rows, "warnings": warnings,
                     "tissueFit": {"rounds": tf.rounds, "segments": tf.segments, "negative": tf.negative, "dials": tf.dials}})
    job.output(PB.MEASUREMENTS).write_text(json.dumps(PB._plain(measured), indent=1))
    feed.measured([{"id": "muscleKg", "on": None, "value": muscle_kg}, {"id": "fatKg", "on": None, "value": tf.fat_kg},
                   {"id": "coverMm", "on": None, "value": tf.cover_mm}, {"id": "residualMm", "on": None, "value": tf.residual_mm}])
    feed.flush()
    b.body = soft if b.body is None else b.body
    result = {"part": "tissue", "dials": PB._plain(b.res.dials), "statureMm": b.stature,
              "muscles": len(b.body.muscles) if b.body is not None else 0, "muscleKg": muscle_kg, "fatKg": tf.fat_kg,
              "coverMm": tf.cover_mm, "residualMm": tf.residual_mm, "seconds": round(time.monotonic() - t0, 3)}
    return result, tf


def fit_tissue(job: Job, params: dict[str, Any], feed: Feed) -> dict[str, Any]:
    """`anatomy_fit` part `tissue` (AnatomyFitResult): see the module docstring."""
    return fitted(job, params, feed)[0]
