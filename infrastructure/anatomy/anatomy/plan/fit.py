"""The design solve (docs/design.md §7.1): the target measurement vector of one body, in measurement space, in milliseconds.

`design_solve(plan, res, landmarks=None)` returns the same `{name: Target}` shape `targets.targets()` gives, plus the `design`
section of fit.json. The unknowns are every measured girth, breadth and depth (and the derived underbust, waist, knee, relaxed
arm and forearm) that no form dial pins; pinned values, stature and mass, and the heights (the skeleton's `landmarks`, else the
prior's conditional mean) are known. Three terms, solved together with `scipy.optimize.least_squares` (trust-region reflective):

- bio: the ANSUR II prior of the sex conditioned on the known values, as the whitened distance of the unknowns to its mean;
  the derived measures follow their parent through the UNVERIFIED ratios of targets.py as a soft term;
- beauty: the canons (aesthetics.py) whose terms are all known or unknown here, zero cost inside their band;
- consistency: each girth of `SLICES` between the ellipse and the rectangle of its breadth and depth, heights ordered.

The start is the conditional mean, the bounds are 4 conditional sd around it, and the unknowns are scaled by those sd, so the
solve is deterministic. With no canons the solution is the conditional mean.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np
from scipy.optimize import least_squares

from .aesthetics import Canon, canons_from_dials, residual, score
from .prior import Prior, load_prior
from .resolve import Resolved
from .schema import Plan
from .targets import (FOREARM_RATIO, HEIGHTS, KNEE_RATIO, MEASURED, SLICES, UNDERBUST, UPPER_ARM_RATIO, WAIST_RATIO,
                            Target, _dial_mm, girth_limits)

SPAN = 4.0  # bounds: this many conditional sd around the conditional mean
RATIO_SD = 0.03  # a derived measure's soft term: sd as a share of the ratio times its parent
TAPE_SCALE = 0.02  # the consistency hinge, as a share of the girth
HEIGHT_SCALE = 10.0  # the height-order hinge, mm
# standing order of the heights, top to bottom (the buttock point is left out: its place against the trochanter varies)
HEIGHT_ORDER = ("axilla_height", "chest_height", "tenth_rib_height", "navel_height", "iliocristale_height", "trochanter_height",
                "crotch_height", "knee_height", "malleolus_height")


@dataclass
class DesignSolve:
    targets: dict[str, Target]
    report: dict


@dataclass(frozen=True)
class _Derived:
    name: str
    dial: str
    ratio: float
    parents: tuple[str, ...]  # measure names whose mean the ratio multiplies, or
    column: str | None  # an ANSUR column that is no variable (its conditional mean is the parent)


def _derived(sex: str) -> tuple[_Derived, ...]:
    return (_Derived("underbust", "underbust_cm", UNDERBUST[sex], ("bust",), None),
            _Derived("waist", "waist_cm", WAIST_RATIO, ("navel_waist",), None),
            _Derived("knee", "knee_cm", KNEE_RATIO, ("lower_thigh", "calf"), None),
            _Derived("upper_arm", "upper_arm_cm", UPPER_ARM_RATIO, (), "bicepscircumferenceflexed"),
            _Derived("forearm", "forearm_cm", FOREARM_RATIO, (), "forearmcircumferenceflexed"))


def design_solve(plan: Plan, res: Resolved, landmarks: Mapping[str, float] | None = None, *, prior: Prior | None = None,
                 canons: Sequence[Canon] | None = None, beauty_weight: float | None = None) -> DesignSolve:
    t0 = time.perf_counter()
    sex = res.sex
    stature, mass = res.f("stature"), res.f("mass")
    prior = prior or load_prior(plan, sex)
    if canons is None:
        canons, default_weight, _ = canons_from_dials(plan, res)
    else:
        default_weight = 1.0
    bw = default_weight if beauty_weight is None else float(beauty_weight)
    canons = [c for c in canons if c.scope != "face" and not any(t.startswith("face.") for t in c.terms)]
    landmarks = landmarks or {}
    cols = set(prior.columns)

    # pins: the form dials, exactly
    pins: dict[str, float] = {}
    dial_of: dict[str, str] = {}
    for name, (_, dial) in MEASURED.items():
        v = _dial_mm(res, dial)
        if v is not None:
            pins[name], dial_of[name] = v, dial
    derived = _derived(sex)
    for d in derived:
        v = _dial_mm(res, d.dial)
        if v is not None:
            pins[d.name], dial_of[d.name] = v, d.dial

    # the prior conditioned on everything known
    known_cols = {"stature": stature, "weightkg": mass}
    for name, v in pins.items():
        if name in MEASURED:
            known_cols[MEASURED[name][0]] = v
    for name in HEIGHTS:
        if name in landmarks:
            known_cols[MEASURED[name][0]] = float(landmarks[name])
    known_cols = {c: v for c, v in known_cols.items() if c in cols}
    cond = prior.condition(known_cols) if known_cols else prior
    ccols = set(cond.columns)

    def cmean(column: str) -> float:
        return float(cond.mean[cond.index(column)])

    # known values by target name
    known: dict[str, float] = {"stature": stature, "mass": mass}
    source: dict[str, str] = {}
    sd: dict[str, float | None] = {}
    for name, v in pins.items():
        known[name], source[name] = v, f"dial {dial_of[name]}"
        sd[name] = prior.sd(MEASURED[name][0]) if name in MEASURED and MEASURED[name][0] in cols else None
    for name in HEIGHTS:
        column = MEASURED[name][0]
        if name in landmarks:
            mean = cmean(column) if column in ccols else None
            known[name] = float(landmarks[name])
            source[name] = f"skeleton landmark ({known[name]:.0f} mm)" + (f"; ANSUR II conditional mean gives {mean:.0f} mm" if mean is not None else "")
            sd[name] = prior.sd(column) if column in cols else None
        elif column in ccols:
            known[name], source[name], sd[name] = cmean(column), "ANSUR II conditional mean (a height: known, not solved)", cond.sd(column)
    # the skeleton's other measures (head height): known, read by the canons only
    for name, v in landmarks.items():
        if name not in MEASURED and name not in known:
            known[name], source[name], sd[name] = float(v), f"skeleton ({float(v):.0f} mm)", None

    # the unknowns
    names: list[str] = []
    x0: list[float] = []
    scale: list[float] = []
    for name, (column, _) in MEASURED.items():
        if name in HEIGHTS or name in known or column not in ccols:
            continue
        names.append(name)
        x0.append(cmean(column))
        scale.append(cond.sd(column))
        sd[name] = scale[-1]
    n_base = len(names)
    base_cols = [MEASURED[n][0] for n in names]

    def parent_of(d: _Derived, m: Mapping[str, float]) -> float | None:
        if d.column is not None:
            return cmean(d.column) if d.column in ccols else None
        vals = [m.get(p) for p in d.parents]
        return None if any(v is None for v in vals) else float(sum(vals) / len(vals))

    start = dict(known)
    start.update(zip(names, x0))
    soft: list[_Derived] = []  # derived unknowns, each a soft ratio of its parent
    soft_terms: list[_Derived] = []  # derived relations where either the child or a parent is solved
    for d in derived:
        p = parent_of(d, start)
        if p is None:
            continue
        if d.name in known:
            if any(par not in known for par in d.parents):
                soft_terms.append(d)
            continue
        soft.append(d)
        soft_terms.append(d)
        names.append(d.name)
        x0.append(d.ratio * p)
        if d.column is not None:
            scale.append(d.ratio * cond.sd(d.column))
        else:
            scale.append(d.ratio * float(np.mean([sd[q] for q in d.parents if sd.get(q)] or [0.0])) or 0.03 * d.ratio * p)
        sd[d.name] = scale[-1]
        start[d.name] = x0[-1]
    for d in derived:  # a pinned derived measure has the parent's spread
        if d.name in known and sd.get(d.name) is None:
            sd[d.name] = (d.ratio * cond.sd(d.column)) if d.column in ccols else None

    x0a, sa = np.array(x0, dtype=float), np.array(scale, dtype=float)
    lo = np.where(x0a > 0, np.maximum(-SPAN, -0.99 * x0a / sa), -SPAN) if len(x0a) else x0a
    hi = np.full_like(x0a, SPAN)

    # canons the solve can use (every term known or unknown here)
    reachable = set(known) | set(names)
    active = [c for c in canons if c.terms and all(t in reachable for t in c.terms)
              and residual(c, {**start}) is not None]
    sqrt_bw = math.sqrt(max(bw, 0.0))
    slices = [s for s in SLICES if all(n in reachable for n in s)]
    order = [h for h in HEIGHT_ORDER if h in known]

    def measures(x: np.ndarray) -> dict[str, float]:
        m = dict(known)
        m.update(zip(names, (float(v) for v in x)))
        return m

    def parts(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        m = measures(x)
        bio: list[float] = []
        if n_base:
            vals = {c: m[n] for c, n in zip(base_cols, names[:n_base])}
            bio.extend(cond.whiten(vals, base_cols))
        for d in soft_terms:
            p = parent_of(d, m)
            bio.append((m[d.name] - d.ratio * p) / (RATIO_SD * d.ratio * p))
        beauty = []
        for c in active:
            r = residual(c, m)
            beauty.append(0.0 if r is None else r * sqrt_bw)
        cons: list[float] = []
        for g, b, dd in slices:
            lo_g, hi_g = girth_limits(m[b], m[dd])
            cons.append(max(0.0, lo_g - m[g]) / (TAPE_SCALE * m[g]))
            cons.append(max(0.0, m[g] - hi_g) / (TAPE_SCALE * m[g]))
        for upper, lower in zip(order, order[1:]):
            cons.append(max(0.0, m[lower] - m[upper]) / HEIGHT_SCALE)
        return np.asarray(bio, float), np.asarray(beauty, float), np.asarray(cons, float)

    def fun(u: np.ndarray) -> np.ndarray:
        return np.concatenate(parts(x0a + u * sa))

    iterations, converged, message = 0, True, "nothing to solve: every measure is known"
    u = np.zeros(len(x0a))
    if len(u):
        sol = least_squares(fun, u, bounds=(lo, hi), method="trf")
        u, iterations, converged, message = sol.x, int(sol.nfev), bool(sol.success), str(sol.message)
    x = x0a + u * sa
    m = measures(x)
    bio, beauty, cons = parts(x)

    # the targets, in the shape targets.targets() gives
    out: dict[str, Target] = {}
    moved_by = {n: [c.id for c in active if n in c.terms] for n in names}
    for i, n in enumerate(names):
        if i < n_base:
            why = "design solve: ANSUR II conditional mean"
        else:
            d = next(d for d in soft if d.name == n)
            why = f"design solve: {d.ratio} x {', '.join(d.parents) or d.column} (UNVERIFIED prior ratio)"
        if abs(x[i] - x0a[i]) > 0.5 and moved_by[n]:
            why += " moved by canons " + ", ".join(moved_by[n])
        out[n] = Target(float(x[i]), "mm", why, False, sd.get(n))
    for n in known:
        if n in ("stature", "mass"):
            continue
        out[n] = Target(known[n], "mm", source[n], n in pins, sd.get(n))
    out["stature"] = Target(stature, "mm", "dial stature", True, None)
    out["mass"] = Target(mass, "kg", "dial mass", True, None)

    # the prior's distance over every measure with an ANSUR column
    values = {"stature": stature, "weightkg": mass}
    for n, (column, _) in MEASURED.items():
        if n in m and column in cols:
            values[column] = m[n]
    d2, dims = prior.mahalanobis({c: v for c, v in values.items() if c in cols})
    report = {
        "terms": {"bio": {"value": float(np.sum(bio ** 2)), "weight": 1.0},
                  "beauty": {"value": float(np.sum((beauty / sqrt_bw) ** 2)) if sqrt_bw > 0 and len(beauty) else 0.0, "weight": bw},
                  "consistency": {"value": float(np.sum(cons ** 2)), "weight": 1.0}},
        "prior": {"d2": float(d2), "dims": int(dims), "percentile": float(prior.percentile(d2, dims))},
        "canons": score(canons, m),
        "pinned": sorted(pins),
        "solved": list(names),
        "iterations": iterations,
        "seconds": time.perf_counter() - t0,
        "converged": converged,
        "message": message,
    }
    return DesignSolve(out, report)
