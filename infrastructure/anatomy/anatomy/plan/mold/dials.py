"""The pure estimates of the coarse solve (docs/design.md §7.2 step 3) and the dial bookkeeping.

A slice's support function h(φ) = max over its points of p·(cos φ, sin φ) (φ the angle of the horizontal direction (x, z) from +X)
gives the convex hull's perimeter as ∮ h dφ (Cauchy), a width along a direction as h(φ) + h(φ + π). The drawn silhouette moves
h by the offsets drawn − ours measured in the 8 directions the views give (45° apart); interpolated periodically over φ they give
the drawn girth = our girth + ∮ Δ dφ and the drawn breadth or depth = ours + Δ(φ) + Δ(φ + π): the tape measure of the drawing.
Breast volume follows the side views' protrusion area (V ∝ A^1.5 for similar shapes, our own volume and area as the scale);
a muscle group's bulk follows the part of a limb's radial offset the thin fat cannot take (Δr = r_muscle·Δhyp/2). `bound` keeps a
wanted dial inside its range and, for the multipliers, inside the ANSUR II prior's ±2 sd; `Want` is one dial the solve asks for.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
from scipy.spatial import ConvexHull

DIRECTIONS = 8
CURVE = 360  # samples of the periodic offset curve
MIN_DIRECTIONS = 4  # offsets in fewer directions than this do not say the form
MAX_STEP = 0.15  # a girth, breadth or depth moves at most 15 % of ours in one round
SD_FALLBACK = 0.05  # UNVERIFIED sd of a segment length's multiplier where the ANSUR II prior has no column
SD_COLUMN = {"thigh": "trochanterionheight", "shank": "kneeheightmidpatella", "shoulders": "bideltoidbreadth", "hips": "hipbreadth",
             "head_size": "headlength", "torso": "chestheight"}
MULTIPLIERS = ("thigh", "shank", "upper_arm", "forearm", "torso", "neck", "head_size", "hands", "feet", "shoulders", "hips")
THIN_COVER_MM = 8.0  # ESTIMATE: fat this thin over the muscle is not what changes a limb's size
MIN_AREA_MM2 = 150.0  # a bust protrusion smaller than this does not scale a volume
BREAST_ML = (0.0, 1500.0)
STEPS = {"mult": 3, "cm": 1, "hyp": 2, "ml": 0}


def hull_perimeter(points_2d) -> float:
    """Perimeter of the convex hull of (n, 2) points (the tape)."""
    return float(ConvexHull(np.asarray(points_2d, np.float64)).area)


def support_function(points_2d, phi) -> np.ndarray:
    """max over the points of p·(cos φ, sin φ), for each φ."""
    P = np.asarray(points_2d, np.float64)
    phi = np.atleast_1d(np.asarray(phi, np.float64))
    return (P @ np.stack([np.cos(phi), np.sin(phi)])).max(0)


def delta_curve(deltas: Mapping[int, float]) -> np.ndarray | None:
    """The offsets by direction index k (φ = k·45°) as a periodic linear curve at CURVE angles from 0; None below
    MIN_DIRECTIONS directions. When at least MIN_DIRECTIONS antipodal pairs (k and k + 4) are present, unpaired single-sided
    directions are dropped so a rigid stance shift cancels out."""
    paired = {k: v for k, v in deltas.items() if (k + DIRECTIONS // 2) % DIRECTIONS in deltas}
    use = paired if len(paired) >= MIN_DIRECTIONS else deltas
    if len(use) < MIN_DIRECTIONS:
        return None
    ks = sorted(use)
    xp = np.array([k * 2.0 * math.pi / DIRECTIONS for k in ks])
    fp = np.array([use[k] for k in ks])
    phi = np.arange(CURVE) * (2.0 * math.pi / CURVE)
    return np.interp(phi, xp, fp, period=2.0 * math.pi)


def perimeter_gain(curve: np.ndarray) -> float:
    """∮ Δ dφ: how much longer the hull's perimeter becomes."""
    return float(2.0 * math.pi * np.mean(curve))


def width_gain(curve: np.ndarray, k: int) -> float:
    """Δ(φ) + Δ(φ + π) at direction index k: how much wider the slice becomes along that direction."""
    i = int(round(k * CURVE / DIRECTIONS)) % CURVE
    return float(curve[i] + curve[(i + CURVE // 2) % CURVE])


def girth_estimate(points_2d, deltas: Mapping[int, float]) -> float | None:
    """The drawn girth: the hull perimeter of our slice's points plus ∮ Δ dφ."""
    curve = delta_curve(deltas)
    return None if curve is None else hull_perimeter(points_2d) + perimeter_gain(curve)


def clamp_step(ours: float, estimate: float) -> float:
    return min(max(estimate, ours * (1.0 - MAX_STEP)), ours * (1.0 + MAX_STEP))


def breast_volume(v_ours_ml: float, area_ours: float | None, area_drawn: float | None) -> float | None:
    """Breast volume from the side view's protrusion areas, V ∝ A^1.5 (similar shapes) scaled by our own volume and area."""
    if area_ours is None or area_drawn is None or area_ours < MIN_AREA_MM2 or v_ours_ml <= 0.0:
        return None
    return float(min(max(v_ours_ml * (max(area_drawn, 0.0) / area_ours) ** 1.5, BREAST_ML[0]), BREAST_ML[1]))


def muscle_radius_change(dr_total: float, cover: float) -> float:
    """The part of a limb's radial offset dr_total (mm, drawn − ours) the muscle takes: all of it where the fat over it is thin
    (cover ≤ THIN_COVER_MM: thin fat is not what sizes a limb), else what the fat cannot take before it is that thin (a thicker
    fat layer thins to THIN_COVER_MM first; the depot fit settles the fat itself)."""
    if cover <= THIN_COVER_MM:
        return dr_total
    new = cover + dr_total
    return new - THIN_COVER_MM if new < THIN_COVER_MM else 0.0


def hyp_change(dr_muscle: float, r_muscle: float) -> float:
    """Δhyp = 2·Δr_muscle / r_muscle (volume goes as r², so Δr = r·Δhyp/2)."""
    return 2.0 * dr_muscle / r_muscle if r_muscle > 1.0 else 0.0


def prior_sd(dial: str, prior: Any | None) -> float:
    """Relative sd of a multiplier dial: the ANSUR II column's sd over its mean, else SD_FALLBACK."""
    col = SD_COLUMN.get(dial)
    if prior is not None and col is not None:
        try:
            i = prior.index(col)
            return float(math.sqrt(prior.cov[i, i]) / abs(prior.mean[i]))
        except (KeyError, ValueError, ZeroDivisionError):
            pass
    return SD_FALLBACK


def bound(spec: Mapping[str, Any] | None, dial: str, value: float, prior: Any | None = None) -> float:
    """`value` inside the dial's range and, for a multiplier, inside 1 ± 2 sd of the prior."""
    lo, hi = -math.inf, math.inf
    if spec:
        lo, hi = float(spec.get("min", lo)), float(spec.get("max", hi))
    if dial in MULTIPLIERS:
        sd = prior_sd(dial, prior)
        lo, hi = max(lo, 1.0 - 2.0 * sd), min(hi, 1.0 + 2.0 * sd)
    return min(max(value, lo), hi)


def rounded(kind: str, value: float) -> float:
    return round(float(value), STEPS[kind])


@dataclass
class Want:
    """One dial the solve asks for: its new value, the evidence, and how far it is from the dial as it stands (the measure the
    tolerance judges: relative for most, millilitres for the breasts) with that tolerance."""
    dial: str
    value: float
    evidence: str
    change: float
    tol: float

    @property
    def settled(self) -> bool:
        return abs(self.change) <= self.tol
