"""Body targets: the measures the skin shell is lofted from, for one body (v2 design, docs/design.md).

`targets(plan, res, landmarks=None)` returns `{name: Target}` in millimetres (mass in kg): girths (tape girths, the convex hull
perimeter of the slice), breadths, depths and heights from the floor. Each target is

- pinned: the form dial the user set (`dial.<id>_cm`, plans/human/dials/form.json), exactly; or
- auto: the ANSUR II young regression on stature and mass for the sex (plans/human/derived/ansur.json `fit_young`; a + b_stature
  * stature + b_weight * mass, `sd` the regression's residual sd); or
- derived: a measure ANSUR II lacks (underbust, natural waist, knee, relaxed arm), a stated prior ratio of one it has. The
  ratios are UNVERIFIED priors and the `source` says so.

Level heights come from the skeleton when `landmarks` (the skeleton's heights from the floor, by target name) has the name; the
ANSUR regression value is kept in the `source` so both are reported.

Consistency: a girth must fit its breadth and depth (>= pi * sqrt(breadth * depth) * 0.98 and <= the rectangle 2 * (breadth +
depth)). Pinned values never move: an auto girth is clamped into the limits, and an auto breadth or depth is scaled to fit a
pinned girth; the move is written in the `source`.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Mapping

from .resolve import Resolved
from .schema import Plan, PlanError

# target name -> (ANSUR column, form dial id or None); girths, breadths and depths in mm, heights from the floor in mm
MEASURED = {
    "bust": ("chestcircumference", "bust_cm"),
    "navel_waist": ("waistcircumference", "navel_waist_cm"),
    "hip": ("buttockcircumference", "hip_cm"),
    "thigh": ("thighcircumference", "thigh_cm"),
    "lower_thigh": ("lowerthighcircumference", "lower_thigh_cm"),
    "calf": ("calfcircumference", "calf_cm"),
    "ankle": ("anklecircumference", "ankle_cm"),
    "wrist": ("wristcircumference", "wrist_cm"),
    "neck": ("neckcircumference", "neck_cm"),
    "shoulder_breadth": ("bideltoidbreadth", "shoulder_breadth_cm"),
    "hip_breadth": ("hipbreadth", "hip_breadth_cm"),
    "chest_depth": ("chestdepth", "chest_depth_cm"),
    "waist_depth": ("waistdepth", "waist_depth_cm"),
    "buttock_depth": ("buttockdepth", "buttock_depth_cm"),
    "chest_breadth": ("chestbreadth", None),
    "waist_breadth": ("waistbreadth", None),
    "axilla_height": ("axillaheight", None),
    "chest_height": ("chestheight", None),
    "tenth_rib_height": ("tenthribheight", None),
    "navel_height": ("waistheightomphalion", None),
    "iliocristale_height": ("iliocristaleheight", None),
    "buttock_height": ("buttockheight", None),
    "trochanter_height": ("trochanterionheight", None),
    "crotch_height": ("crotchheight", None),
    "knee_height": ("kneeheightmidpatella", None),
    "malleolus_height": ("lateralmalleolusheight", None),
}
HEIGHTS = tuple(k for k in MEASURED if k.endswith("_height"))

# derived measures (ratios of measured ones; ANSUR II lacks them):
UNDERBUST = {"F": 0.89, "M": 0.97}  # UNVERIFIED prior: chest under the breasts / over the bust points (ANSUR II has no underbust)
WAIST_RATIO = 0.95  # UNVERIFIED prior: natural waist / waist at the navel
KNEE_RATIO = 0.95  # UNVERIFIED prior: knee girth / mean of the lower thigh and the calf
UPPER_ARM_RATIO = 0.94  # UNVERIFIED prior: relaxed / flexed biceps
FOREARM_RATIO = 0.95  # UNVERIFIED prior: relaxed / flexed forearm
TAPE_LOW = 0.98  # girth >= pi * sqrt(breadth * depth) * this


@dataclass(frozen=True)
class Target:
    value: float
    unit: str
    source: str
    pinned: bool
    sd: float | None


@lru_cache(maxsize=4)
def _ansur(path: str) -> dict:
    return json.loads(Path(path).read_text())


def load_ansur(plan: Plan) -> dict:
    path = plan.folder / "derived" / "ansur.json"
    if not path.is_file():
        raise PlanError(f"No derived/ansur.json in {plan.folder}.")
    return _ansur(str(path))


def _dial_mm(res: Resolved, dial: str | None) -> float | None:
    """A form dial in mm (the dial is in cm), None when unset."""
    if dial is None:
        return None
    v = res.get(f"dial.{dial}")
    return None if v is None else float(v.detach()) * 10.0


def predict(ansur: dict, sex: str, column: str, stature: float, mass: float) -> tuple[float, float]:
    """(value, residual sd) of the ANSUR II young regression on stature (mm) and mass (kg) for a sex."""
    fit = ansur["sexes"][sex]["measures"][column]["fit_young"]
    return fit["a"] + fit["b_stature"] * stature + fit["b_weight"] * mass, float(fit["resid_sd"])


def _regression_note(ansur: dict, sex: str) -> str:
    return f"ANSUR II {'women' if sex == 'F' else 'men'} 18-25 regression on stature and mass (n={ansur['sexes'][sex]['n_young']})"


def girth_limits(breadth: float, depth: float) -> tuple[float, float]:
    """The tape girth a slice of this breadth and depth can have: an ellipse's lower bound and the enclosing rectangle."""
    return math.pi * math.sqrt(breadth * depth) * TAPE_LOW, 2.0 * (breadth + depth)


def targets(plan: Plan, res: Resolved, landmarks: Mapping[str, float] | None = None) -> dict[str, Target]:
    ansur, sex = load_ansur(plan), res.sex
    stature, mass = res.f("stature"), res.f("mass")
    out: dict[str, Target] = {}
    for name, (column, dial) in MEASURED.items():
        pinned = _dial_mm(res, dial)
        value, sd = predict(ansur, sex, column, stature, mass)
        if pinned is not None:
            out[name] = Target(pinned, "mm", f"dial {dial}", True, sd)
        else:
            out[name] = Target(value, "mm", _regression_note(ansur, sex), False, sd)
    out["stature"] = Target(stature, "mm", "dial stature", True, None)
    out["mass"] = Target(mass, "kg", "dial mass", True, None)

    def derive(name: str, dial: str, base: float, sd: float | None, why: str) -> None:
        pinned = _dial_mm(res, dial)
        if pinned is not None:
            out[name] = Target(pinned, "mm", f"dial {dial}", True, sd)
        else:
            out[name] = Target(base, "mm", why, False, sd)

    bust, nav = out["bust"], out["navel_waist"]
    r = UNDERBUST[sex]
    derive("underbust", "underbust_cm", bust.value * r, bust.sd and bust.sd * r,
           f"derived: bust ({bust.source}) x {r} (UNVERIFIED prior: the bust's projection share of the chest girth; ANSUR II has no underbust)")
    derive("waist", "waist_cm", nav.value * WAIST_RATIO, nav.sd and nav.sd * WAIST_RATIO,
           f"derived: navel waist ({nav.source}) x {WAIST_RATIO} (UNVERIFIED prior: natural waist is narrower than the navel girth)")
    lt, calf = out["lower_thigh"], out["calf"]
    derive("knee", "knee_cm", (lt.value + calf.value) / 2 * KNEE_RATIO, lt.sd,
           f"derived: mean of lower thigh and calf x {KNEE_RATIO} (UNVERIFIED prior)")
    biceps, _ = predict(ansur, sex, "bicepscircumferenceflexed", stature, mass)
    forearm, _ = predict(ansur, sex, "forearmcircumferenceflexed", stature, mass)
    sds = {c: predict(ansur, sex, c, stature, mass)[1] for c in ("bicepscircumferenceflexed", "forearmcircumferenceflexed")}
    derive("upper_arm", "upper_arm_cm", biceps * UPPER_ARM_RATIO, sds["bicepscircumferenceflexed"] * UPPER_ARM_RATIO,
           f"derived: flexed biceps ({_regression_note(ansur, sex)}) x {UPPER_ARM_RATIO} (UNVERIFIED prior: relaxed arm)")
    derive("forearm", "forearm_cm", forearm * FOREARM_RATIO, sds["forearmcircumferenceflexed"] * FOREARM_RATIO,
           f"derived: flexed forearm ({_regression_note(ansur, sex)}) x {FOREARM_RATIO} (UNVERIFIED prior: relaxed forearm)")

    for name in HEIGHTS:
        if landmarks and name in landmarks:
            t = out[name]
            out[name] = replace(t, value=float(landmarks[name]), pinned=False,
                                source=f"skeleton landmark ({float(landmarks[name]):.0f} mm); {t.source} gives {t.value:.0f} mm")

    _fit_slices(out)
    return out


# (girth, breadth, depth) of the slices the ANSUR measures come in
SLICES = (("bust", "chest_breadth", "chest_depth"), ("navel_waist", "waist_breadth", "waist_depth"),
          ("hip", "hip_breadth", "buttock_depth"))


SLICES_FIT_NAMES = tuple(n for s in SLICES for n in s)


def _fit_slices(out: dict[str, Target]) -> None:
    """Makes each girth fit its breadth and depth. Pinned values stay; the auto ones move, and say so."""
    for g, b, d in SLICES:
        tg, tb, td = out[g], out[b], out[d]
        lo, hi = girth_limits(tb.value, td.value)
        if lo <= tg.value <= hi:
            continue
        if not tg.pinned:
            v = min(max(tg.value, lo), hi)
            out[g] = replace(tg, value=v, source=f"{tg.source}; moved from {tg.value:.0f} to {v:.0f} mm to fit {b} and {d}")
            continue
        free = [(n, t) for n, t in ((b, tb), (d, td)) if not t.pinned]
        if not free:
            continue  # all pinned: the pinned values win, nothing to move
        pinned_sum = sum(t.value for n, t in ((b, tb), (d, td)) if t.pinned)
        free_sum = sum(t.value for _, t in free)
        if tg.value > hi:
            f = (tg.value / 2.0 - pinned_sum) / free_sum
        elif len(free) == 2:
            f = tg.value / (math.pi * TAPE_LOW * math.sqrt(tb.value * td.value))
        else:
            fixed = (td if free[0][0] == b else tb).value
            f = (tg.value / (math.pi * TAPE_LOW)) ** 2 / (free[0][1].value * fixed)
        if f <= 0:
            continue
        for n, t in free:
            out[n] = replace(t, value=t.value * f, source=f"{t.source}; x{f:.2f} to fit the pinned {g}")

