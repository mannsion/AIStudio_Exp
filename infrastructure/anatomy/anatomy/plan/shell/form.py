"""The skeleton's levels the design reads (v2's frame, kept): crotch, hip, navel, waist, underbust, bust, axilla and shoulder
heights from skeleton landmarks (design values in the plan's skin meta `shell`, plans/human/skin/shell.json), the back's
distance behind the spine, the limbs' slice levels (`levels_of`), the heights the design solve conditions on (`heights`)
and the design targets (`design_targets`). `sized` is the section sizing the designed hand and foot share.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping

import numpy as np

from ..body import named_point
from .. import targets as T
from . import contour as C

SPINE = ("lumbosacral", "l5_s1", "l4_l5", "l3_l4", "l2_l3", "l1_l2", "t12_l1", "t11_t12", "t10_t11", "t9_t10", "t8_t9", "t7_t8",
         "t6_t7", "t5_t6", "t4_t5", "t3_t4", "t2_t3", "t1_t2", "c7_t1")



@dataclass
class Frame:
    """What the levels read from the skeleton."""
    joint: Callable[[str], np.ndarray]
    point: Callable[[str, str | None], np.ndarray]
    levels: dict[str, float]
    back: Callable[[float], float]


def design(plan) -> Mapping[str, Any]:
    return plan.meta.get("skin", {}).get("shell") or {}


def frame_of(skel, spec: Mapping[str, Any]) -> Frame:
    def joint(name: str) -> np.ndarray:
        return skel.center(name).detach().double().cpu().numpy()

    def point(name: str, side: str | None = "L") -> np.ndarray:
        return named_point(skel, name, side).detach().double().cpu().numpy()

    o = spec["levels"]
    lv: dict[str, float] = {}
    lv["crotch"] = float(point("hip_bone.symphysis_bottom")[1]) - o["crotch_below_symphysis"]
    lv["hip"] = float(point("femur.greater_trochanter")[1]) + o["hip_above_trochanter"]
    lv["navel"] = float(point("hip_bone.iliac_crest_top")[1]) - o["navel_below_crest"]
    lv["waist"] = lv["navel"] + o["waist_above_navel"]
    lv["underbust"] = float(point("sternum.xiphoid_tip", None)[1]) - o["underbust_below_xiphoid"]
    lv["bust"] = lv["underbust"] + o["bust_above_underbust"]
    lv["axilla"] = lv["bust"] + o["axilla_above_bust"]
    lv["shoulder"] = float(point("scapula.acromion_tip")[1]) - o["shoulder_below_acromion"]
    # the back: vertebral body centres, then the measured distance behind them
    ys, zs = [], []
    for name in SPINE:
        if name in skel.joints:
            c = joint(name)
            ys.append(c[1])
            zs.append(c[2])
    order = np.argsort(ys)
    ys, zs = np.asarray(ys)[order], np.asarray(zs)[order]
    b = spec["back"]
    span = max(lv["shoulder"] - lv["hip"], 1.0)

    def back(y: float) -> float:
        behind = float(np.interp((y - lv["hip"]) / span, b["at"], b["behind"]))
        return float(np.interp(y, ys, zs)) - behind

    return Frame(joint, point, lv, back)


def sized(girth: float, aspect: float, share: float, nf: float, nb: float) -> tuple[float, float, float]:
    """(a, df, db) of a contour with the girth, breadth/depth `aspect`, front share and exponents."""
    c = C.Contour(aspect / 2, share, 1 - share, nf, nb)
    k = girth / C.perimeter(c)
    return aspect / 2 * k, share * k, (1 - share) * k



def levels_of(fr: Frame) -> dict[str, tuple[np.ndarray, np.ndarray, float, Any]]:
    """Each calibrated girth's slice: a point inside the part it measures, the slice's normal, the half size of its window and
    which points count (None: all; the thigh keeps the body's left half, so thighs that touch are measured one at a time)."""
    lv = fr.levels
    up = np.array([0.0, 1.0, 0.0])
    knee, ankle, hip = fr.joint("knee_L"), fr.joint("ankle_L"), fr.joint("hip_L")
    sh, el, wr = fr.joint("glenohumeral_L"), fr.joint("humeroulnar_L"), fr.joint("wrist_L")

    def along(a, b, t):
        return a + (b - a) * t

    def leg_at(y):
        if y >= knee[1]:
            return along(knee, hip, (y - knee[1]) / (hip[1] - knee[1]))
        return along(ankle, knee, (y - ankle[1]) / (knee[1] - ankle[1]))

    centre = lambda y: np.array([0.0, y, fr.back(y) + 90.0])
    thigh_y = lv["crotch"] - 46.0
    left = lambda P: P[:, 0] > 0.0
    out = {
        "underbust": (centre(lv["underbust"]), up, 260.0, None), "waist": (centre(lv["waist"]), up, 260.0, None),
        "navel_waist": (centre(lv["navel"]), up, 260.0, None), "thigh": (leg_at(thigh_y) - [12.0, 0, 0], up, 140.0, left),
        "lower_thigh": (leg_at(knee[1] + 55.0), up, 110.0, None), "knee": (leg_at(knee[1]), up, 100.0, None),
        "calf": (leg_at(knee[1] - 0.28 * (knee[1] - ankle[1])), up, 100.0, None), "ankle": (leg_at(ankle[1] + 30.0), up, 80.0, None),
        "upper_arm": (along(sh, el, 0.55), (el - sh) / np.linalg.norm(el - sh), 90.0, None),
        "forearm": (along(el, wr, 0.25), (wr - el) / np.linalg.norm(wr - el), 80.0, None),
        "wrist": (along(el, wr, 0.97), (wr - el) / np.linalg.norm(wr - el), 60.0, None),
        "neck": (fr.joint("c7_t1") + np.array([0.0, 28.0, 18.0]), np.array([0.0, 1.0, 0.0]), 90.0, None),
    }
    return out


# mm of soft tissue over the vertex and under the menton (T-Table): the head's height is taken skin to skin
VERTEX_SKIN_MM, MENTON_SKIN_MM = 6.0, 7.0


def heights(fr: Frame) -> dict[str, float]:
    """The skeleton's heights the design solve and the canons read, by target name: the crotch, navel and axilla levels of
    the form, and the head's height from the vertex to the menton."""
    lv = fr.levels
    out = {"crotch_height": lv["crotch"], "navel_height": lv["navel"], "axilla_height": lv["axilla"]}
    try:
        top = float(fr.point("skull.vertex", None)[1]) + VERTEX_SKIN_MM
        chin = float(fr.point("mandible.menton", None)[1]) - MENTON_SKIN_MM
    except Exception:
        return out
    out["head_height"] = top - chin
    return out


def design_targets(plan, res, fr: Frame) -> tuple[dict[str, T.Target], dict[str, Any] | None]:
    """The design targets and the design solve's report: the solve (anatomy/plan/fit.py: the pinned form dials, the ANSUR II
    prior conditioned on them and on the skeleton's heights, the canons of the aesthetics dials) when the plan ships the prior
    (derived/ansur_cov.json), else the per-measure regressions of targets.py and no report."""
    if not (plan.folder / "derived" / "ansur_cov.json").is_file():
        return T.targets(plan, res), None
    from ..fit import design_solve
    solved = design_solve(plan, res, heights(fr))
    return solved.targets, solved.report
