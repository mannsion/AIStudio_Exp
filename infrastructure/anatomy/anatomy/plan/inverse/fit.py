"""The soft-tissue inverse fit (docs/design.md §7): the fat depot amplitudes that make the grown skin measure what the design solve
asked for.

The unknowns are the log multipliers x of every depot amplitude of the sex (a = a0·exp(x), bounds ±1.2). One evaluation lays the
fat on the envelope's fascia (`Envelope.refat` with the depot field), re-composes the skin (`body.reskin`), reads it at the
levels (`objective.measure`) and scales the residuals (`objective.residuals`: fit, supports, bio prior on x, fat mass). The supports
are silhouette edges of the drawn pictures (`objective.Support`), read at their slices like the girths and fitted with them.
The bio prior is centred on the amplitudes the build started from (the dials' amplitudes, or those of an earlier fit), so a body
grown from depot dials is not pulled back to the law. `depot_dna` turns the fitted amplitudes back into the `depot_<id>` dials.

The Jacobian of the residuals in x is reverse autodiff, one backward pass per residual row, through the carrier of the fat grid
inside `field.differentiable()` (x a leaf tensor: the carrier's surface moves with the amplitudes, the polar sections carry the
move to the skin by the implicit function theorem; the fat mass by its soft surrogate, `objective.fat_mass`). Each outer
iteration is one damped Gauss-Newton step (Marquardt scaling, Nielsen's damping update as `math/lm.py`) accepted only when the
cost re-measured after refat falls; the damping rises on a refusal. The fit ends when every girth is within 1 % or the
iterations run out; the accepted amplitudes are then laid once more with the creases rebuilt on the new fat surface.

UNVERIFIED: the subcutaneous share of the body fat (the rest is visceral and intramuscular).
"""
from __future__ import annotations

import math
import time
from contextlib import nullcontext
from typing import Callable, Mapping, Sequence

import torch

from .. import body, fat, field as F
from . import objective

Tensor = torch.Tensor
DT = torch.float64

BOUND = 1.2  # |x|: a depot at most e^1.2 times its amplitude
FIT_BOUND = 0.72  # |x - centre| per inverse-fit solve: prevents localized depot blowups or starvation
SUBCUTANEOUS = {"F": 0.80, "M": 0.75}  # UNVERIFIED: the share of the body fat under the skin
TOLERANCE = 1.0  # %: a girth this close counts as met
TRIALS = 5  # damping raises within one iteration before the fit gives up
LAM0 = 1e-2


def _evaluate(build, res, targets, lvls, names, a0, x, prior_sd, fat_target, grad, progress, creases=False, supports=(), slv=(),
              centre=None, grid: F.Grid | None = None):
    """(r, rows, measured, fat kg, grid, build, J, supports): one lay-measure-score pass; J (rows × depots) when `grad`; the
    supports' values in mm (None: the slice missed its segment)."""
    x = x.detach().clone().requires_grad_(grad)
    with (F.differentiable() if grad else nullcontext()), torch.set_grad_enabled(grad):
        amps = {n: a0[n].detach().to(DT) * torch.exp(x[i]) for i, n in enumerate(names)}
        field = fat.depot_field(build.plan, res, build.skel, amps)
        if grid is None or not isinstance(grid, F.Grid):
            grid = build.envelope.refat(field, progress)
        elif getattr(build.envelope, "carrier", None) is not None:
            from ..envelope import LABEL_COARSE
            import numpy as np
            maps = build.envelope.maps
            scale_grid = F.Grid(torch.from_numpy(maps["scale"]), torch.from_numpy(build.envelope.lo), build.envelope.h * LABEL_COARSE)
            smax = float(np.max(maps["scale"])) if maps["scale"].size else 1.0
            grid = F.Grid(grid.values, grid.lo, grid.h,
                          carrier=build.envelope.carrier(F.Fn(lambda p: scale_grid.sample(p) * field.value(p), field.max() * smax)))
        # the exact groups (the breasts, the face) keep the analytic fat over the same depots: their amplitudes move them too
        grown = body.reskin(build, grid, res, creases=creases, thickness=field)
        measured = objective.measure(grown.skin, lvls)
        sup = [objective.measure_support(grown.skin, lv, s) for s, lv in zip(supports, slv)]
        kg = objective.fat_mass(build.envelope, grid)
        r, rows = objective.residuals(measured, targets, x, prior_sd, kg, fat_target, names, list(zip(supports, sup)), centre)
        J = None
        if grad:
            J = torch.zeros(r.shape[0], x.shape[0], dtype=DT)
            if progress is not None:
                progress("inverse fit: gradients", 0, int(r.shape[0]))
            for i in range(r.shape[0]):
                if r[i].requires_grad:
                    g = torch.autograd.grad(r[i], x, retain_graph=True, allow_unused=True)[0]
                    if g is not None:
                        J[i] = g
                if progress is not None and ((i + 1) % 4 == 0 or i + 1 == r.shape[0]):
                    progress("inverse fit: gradients", i + 1, int(r.shape[0]))
    return r.detach(), rows, {k: float(v.detach()) for k, v in measured.items()}, float(kg.detach()), grid, grown, J, [None if v is None else float(v.detach()) for v in sup]


def _terms(rows) -> dict[str, float]:
    return {t: 0.5 * sum(r["residual"] ** 2 for r in rows if r["term"] == t) for t in ("fit", "support", "bio", "vol")}


def _met(rows) -> bool:
    """Every girth within TOLERANCE and every support within SUPPORT_MM mm of its target."""
    return _worst(rows) <= TOLERANCE and all(abs(r["value"] - r["target"]) <= objective.SUPPORT_MM for r in rows if r["term"] == "support")


def _worst(rows) -> float:
    """The largest girth error, %."""
    return max([abs(r["value"] / r["target"] - 1.0) * 100.0 for r in rows
                if r["term"] == "fit" and objective.kind_of(r["name"]) == "girth"] or [0.0])


def _girth_words(rows) -> str:
    """The fitted girths against their targets, in cm: "bust 88.1/90.0, waist 66.2/65.0, …"."""
    return ", ".join(f"{r['name']} {r['value'] / 10:.1f}/{r['target'] / 10:.1f}" for r in rows
                     if r["term"] == "fit" and objective.kind_of(r["name"]) == "girth")


def measure_supports(build, res, supports: Sequence[objective.Support]) -> list[float | None]:
    """The supports of `build`'s skin in mm (None when a slice misses its segment)."""
    if not supports:
        return []
    slv = objective.support_levels(build.plan, build.skel, supports)
    with torch.no_grad():
        return [None if (v := objective.measure_support(build.skin, lv, s)) is None else float(v) for s, lv in zip(supports, slv)]


def depot_dna(build, res) -> dict[str, float]:
    """{"depot_<id>": multiplier}: the dial values that make `fat.depot_amplitudes` give the amplitudes `build` carries now (the
    dials already set times the ratio of the build's amplitude to the one those dials give), to 4 decimals. A depot the law gives
    no amplitude (zero) keeps its dial; a dial stays inside its range (e^±BOUND)."""
    a0 = fat.depot_amplitudes(build.plan, res)
    have = getattr(getattr(build, "fat_thickness", None), "amplitudes", None) or {}
    lo, hi = math.exp(-BOUND), math.exp(BOUND)
    out: dict[str, float] = {}
    for n, a in a0.items():
        cur = float(res.ns[f"dial.depot_{n}"]) if f"dial.depot_{n}" in res.ns else 1.0
        ratio = float(have[n]) / float(a) if n in have and float(a) > 0.0 else 1.0
        out[f"depot_{n}"] = round(min(max(cur * ratio, lo), hi), 4)
    return out


def fit_soft(build, res, targets, *, supports: Sequence[objective.Support] = (), iterations: int = 4, prior_sd: float = 0.25, log: Callable[[str], None] | None = None,
             progress: Callable[[str, int, int], None] | None = None, show: Callable[[object], None] | None = None):
    """(refitted build, report): the depot amplitudes fitted to the girths, breadths and depths of `targets` and the silhouette
    `supports` (see the module docstring). The report is JSON-ready: {iterations: [{cost, terms: {fit, support, bio, vol},
    damping, seconds}], rows: [{name, kind, target, before, after, errorPercent}], supports: [{view, segment, height, direction,
    target, before, after}], amplitudes: {depot: {before, after}}, fatKg: {target, before, after}, converged,
    seconds}. `log` hears every iteration with every girth against its target; `show(build)` gets the body after every accepted
    step and the final one, so the live view shows the fit as it moves."""
    t_all = time.perf_counter()
    a0 = fat.depot_amplitudes(build.plan, res)
    names = list(a0)
    lvls = objective.levels(build.plan, res, build.skel, targets, getattr(build, "volumes", None))
    slv = objective.support_levels(build.plan, build.skel, supports) if supports else []
    fat_target = SUBCUTANEOUS[res.sex] * res.f("bodyfat") / 100.0 * res.f("mass")
    with torch.no_grad():
        before = {k: float(v) for k, v in objective.measure(build.skin, lvls).items()}
        kg_before = float(objective.fat_mass(build.envelope, build.envelope.node))
    sup_before = measure_supports(build, res, supports)
    args = (build, res, targets, lvls, names, a0)
    extra = {"supports": tuple(supports), "slv": slv}
    # a build fitted before (the cache keeps the fitted one) starts where it ended; the prior stays about the dials' amplitudes
    have = getattr(getattr(build, "fat_thickness", None), "amplitudes", None) or {}
    x = torch.tensor([float(torch.log(torch.clamp(torch.as_tensor(have[n], dtype=DT) / torch.clamp(a0[n].to(DT), min=1e-6), min=1e-6)))
                      if n in have and float(a0[n]) > 0 else 0.0 for n in names], dtype=DT).clamp(-BOUND, BOUND)
    centre = x.clone()  # the bio prior's centre: where the build started
    lower = torch.tensor([max(float(centre[i]) - (0.45 if n in ("back_upper", "pectoral") else FIT_BOUND), -BOUND)
                          for i, n in enumerate(names)], dtype=DT)
    upper = torch.tensor([min(float(centre[i]) + (0.95 if n in ("gluteal", "trochanteric", "thigh_back", "thigh_lateral") else FIT_BOUND), BOUND)
                          for i, n in enumerate(names)], dtype=DT)
    extra["centre"] = centre
    history: list[dict] = []
    lam, nu = LAM0, 2.0

    init_grid = build.envelope.node if (
        isinstance(getattr(build.envelope, "node", None), F.Grid)
        and all(n in have and float(a0[n]) > 0 for n in names)
    ) else None
    r, rows, meas, kg, grid, grown, J, sup = _evaluate(*args, x, prior_sd, fat_target, True, progress, grid=init_grid, **extra)
    if log:
        log(f"inverse fit start: cost {0.5 * float(r @ r):.3f}; girths (cm, built/target) {_girth_words(rows)}")
    for it in range(1, iterations + 1):
        if _met(rows):
            break
        if progress is not None:
            progress(f"inverse fit: step {it}/{iterations}", it - 1, iterations)
        t0 = time.perf_counter()
        cost = 0.5 * float(r @ r)
        g = J.T @ r
        free = ~(((x <= lower) & (g > 0)) | ((x >= upper) & (g < 0)))
        mask = free.to(DT)
        H = J.T @ J
        d = torch.diagonal(H).clone().clamp_min(1e-12)
        accepted = None
        for _ in range(TRIALS):
            A = (H + lam * torch.diag(d)) * mask[:, None] * mask[None, :] + torch.diag(1.0 - mask)
            step = torch.linalg.solve(A, -g * mask)
            xn = torch.minimum(torch.maximum(x + step, lower), upper)
            s = xn - x
            trial = _evaluate(*args, xn, prior_sd, fat_target, False, progress, **extra)
            new = 0.5 * float(trial[0] @ trial[0])
            pred = 0.5 * float(s @ (lam * d * s - g))  # Nielsen: the damped model's predicted decrease
            rho = (cost - new) / pred if pred > 0 else -1.0
            if rho > 0 and math.isfinite(new) and new < cost:
                lam *= max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3)
                nu = 2.0
                accepted = (xn, trial)
                break
            lam, nu = lam * nu, nu * 2.0
        if accepted is None:
            if log:
                log(f"inverse fit {it}: no step lowered the cost, damping {lam:.3g}")
            break
        x = accepted[0]
        r, rows, meas, kg, grid, grown, _, sup = accepted[1]
        history.append({"cost": 0.5 * float(r @ r), "terms": _terms(rows), "damping": float(lam), "seconds": time.perf_counter() - t0})
        if log:
            log(f"inverse fit {it}: cost {history[-1]['cost']:.3f}, worst girth {_worst(rows):.2f} %, damping {lam:.3g}; {_girth_words(rows)}")
        if show is not None:
            show(grown)
        if it < iterations and not _met(rows):
            J = _evaluate(*args, x, prior_sd, fat_target, True, progress, grid=grid, **extra)[6]

    if progress is not None:
        progress("inverse fit: creases", iterations, iterations)
    final = _evaluate(*args, x, prior_sd, fat_target, False, progress, creases=True, grid=grid, **extra)  # the creases on the new fat surface
    _, rows, meas, kg, grid, grown, _, sup = final
    converged = _met(rows)
    if show is not None:
        show(grown)
    report = {
        "iterations": history,
        "rows": [{"name": n, "kind": objective.kind_of(n), "target": float(targets[n].value), "before": before.get(n),
                  "after": m, "errorPercent": (m / float(targets[n].value) - 1.0) * 100.0} for n, m in meas.items() if n in targets],
        "supports": [{"view": s.view, "segment": s.segment, "height": s.height_mm, "direction": list(s.direction), "target": s.target_mm,
                      "before": b, "after": a} for s, b, a in zip(supports, sup_before, sup)],
        "amplitudes": {n: {"before": float(a0[n]), "after": float(a0[n]) * math.exp(float(x[i]))} for i, n in enumerate(names)},
        "fatKg": {"target": float(fat_target), "before": kg_before, "after": kg},
        "converged": bool(converged),
        "seconds": time.perf_counter() - t_all,
    }
    return grown, report
