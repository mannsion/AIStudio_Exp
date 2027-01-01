"""Keypoints lifted to 3D through the exact cameras, and the segment ratios drawn / ours (docs/design.md §7.2 step 1).

Keypoints are COCO-WholeBody's 133 (the vision service's DWPose): 0–16 body, 17–22 feet, 23–90 the 68 face landmarks, 91–111 the
left hand, 112–132 the right hand; a keypoint counts at a score ≥ 0.3 and only in a view that can see it (side views their near
side: `visible`). `triangulate` solves the point by linear least squares from every camera's two equations (right·p and up·p
fixed by the pixel), `None` when fewer than two views see it or their rays are nearly parallel. `lift_pairs` lifts every keypoint
the drawing and our clay render share in the same views, so the detector's bias cancels in the ratios `length_ratios`,
`torso_ratio`, `neck_ratio` and `face_ratios` return (drawn length / our length, the multiplier of the dial that sets it).
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from . import rig

MIN_SCORE = 0.3
MIN_SV = 0.25  # smallest singular value of the stacked ray equations (unit rows): views ≥ ~15° apart
RATIO_RANGE = (0.6, 1.6)  # a ratio outside is a bad detection, not a body

# subject's side of each keypoint: "L", "R" or None (centre / unknown)
_FACE_SIDE = {**{i: "R" for i in range(0, 8)}, 8: None, **{i: "L" for i in range(9, 17)}, **{i: "R" for i in range(17, 22)},
              **{i: "L" for i in range(22, 27)}, **{i: None for i in range(27, 31)}, 31: "R", 32: "R", 33: None, 34: "L", 35: "L",
              **{i: "R" for i in range(36, 42)}, **{i: "L" for i in range(42, 48)},
              48: "R", 49: "R", 50: "R", 51: None, 52: "L", 53: "L", 54: "L", 55: "L", 56: "L", 57: None, 58: "R", 59: "R",
              60: "R", 61: "R", 62: None, 63: "L", 64: "L", 65: "L", 66: None, 67: "R"}


def side_of(k: int) -> str | None:
    if k < 17:
        return None if k == 0 else ("L" if k % 2 == 1 else "R")
    if k < 23:
        return "L" if k < 20 else "R"
    if k < 91:
        return _FACE_SIDE.get(k - 23)
    return "L" if k < 112 else "R"


def visible(k: int, azimuth_deg: float) -> bool:
    """Whether a view at this azimuth can see keypoint k: a side view (90, 270) sees only the near side's points."""
    s = side_of(k)
    a = azimuth_deg % 360.0
    if s is None or not (abs(a - 90.0) < 1.0 or abs(a - 270.0) < 1.0):
        return True
    return (s == "L") == (abs(a - 90.0) < 1.0)


def usable(kp, k: int, azimuth_deg: float, min_score: float = MIN_SCORE) -> bool:
    if kp is None or k >= len(kp) or kp[k][2] < min_score or not visible(k, azimuth_deg):
        return False
    if k >= 91:
        w_own, w_opp = (9, 10) if k < 112 else (10, 9)
        if w_opp < len(kp) and kp[w_own][2] >= min_score and kp[w_opp][2] >= min_score:
            if abs(kp[k][0] - kp[w_own][0]) > abs(kp[k][0] - kp[w_opp][0]):
                return False
    return True


_LR_PAIRS = ((1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 20), (18, 21), (19, 22))


def orient_keypoints(kp: list[list[float]] | None, cam: Mapping[str, Any]) -> list[list[float]] | None:
    """In A-pose, anatomical left (+X) and right (-X) satisfy (u_L - u_R) * right_x > 0 on every non-profile view; unswap any
    left/right pair the detector flipped on a featureless silhouette."""
    rx = float(cam["right"][0])
    if kp is None or abs(rx) <= 0.3:
        return kp
    out = [list(pt) for pt in kp]
    swapped_wrists = False
    for a, b in _LR_PAIRS:
        if b < len(out) and out[a][2] >= MIN_SCORE and out[b][2] >= MIN_SCORE and (out[a][0] - out[b][0]) * rx < 0.0:
            out[a], out[b] = out[b], out[a]
            if (a, b) == (9, 10):
                swapped_wrists = True
    if len(out) >= 133:
        if out[91][2] >= MIN_SCORE and out[112][2] >= MIN_SCORE:
            if (out[91][0] - out[112][0]) * rx < 0.0:
                out[91:112], out[112:133] = out[112:133], out[91:112]
        elif swapped_wrists:
            out[91:112], out[112:133] = out[112:133], out[91:112]
    return out


def triangulate(cams: Sequence[Mapping[str, Any]], uv: Sequence[Sequence[float]]) -> np.ndarray | None:
    """The world point (mm) whose projections are the pixels `uv` in `cams`, by linear least squares."""
    if len(cams) < 2:
        return None
    rows, rhs = [], []
    for cam, (u, v) in zip(cams, uv):
        mm = float(cam["mmPerPx"])
        c, r, up = rig.vec(cam, "center"), rig.vec(cam, "right"), rig.vec(cam, "up")
        rows += [r, up]
        rhs += [(u - cam["width"] / 2.0) * mm + float(c @ r), (cam["height"] / 2.0 - v) * mm + float(c @ up)]
    A = np.asarray(rows)
    if np.linalg.svd(A, compute_uv=False)[-1] < MIN_SV:
        return None
    return np.linalg.lstsq(A, np.asarray(rhs), rcond=None)[0]


def lift_pairs(cams: Sequence[Mapping[str, Any]], drawn: Sequence, ours: Sequence, indices) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[int, list[str]]]:
    """(drawn points, our points, view ids) by keypoint index: each keypoint that two or more views see in both sets, lifted by
    the same views for both. `drawn[i]` and `ours[i]` are view i's keypoints (or None)."""
    td, to, used = {}, {}, {}
    for k in indices:
        use = [i for i, cam in enumerate(cams) if usable(drawn[i], k, cam["azimuthDeg"]) and usable(ours[i], k, cam["azimuthDeg"])]
        if len(use) < 2:
            continue
        sub = [cams[i] for i in use]
        pd = triangulate(sub, [drawn[i][k][:2] for i in use])
        po = triangulate(sub, [ours[i][k][:2] for i in use])
        if pd is not None and po is not None:
            td[k], to[k], used[k] = pd, po, [cams[i]["id"] for i in use]
    return td, to, used


# dial → keypoint pairs whose distance is the segment (both sides averaged)
LENGTHS = {
    "thigh": [(11, 13), (12, 14)],
    "shank": [(13, 15), (14, 16)],
    "upper_arm": [(5, 7), (6, 8)],
    "forearm": [(7, 9), (8, 10)],
    "hands": [(91, 103), (112, 124)],
    "feet": [(19, 17), (22, 20)],
    "shoulders": [(5, 6)],
    "hips": [(11, 12)],
}


def distance(pts: Mapping[int, np.ndarray], a: int, b: int) -> float | None:
    """Keypoint a to keypoint b, None unless both are there."""
    if a in pts and b in pts:
        return float(np.linalg.norm(pts[a] - pts[b]))
    return None


def _mid(pts: Mapping[int, np.ndarray], a: int, b: int) -> np.ndarray | None:
    return 0.5 * (pts[a] + pts[b]) if a in pts and b in pts else None


def _ratio(num: float | None, den: float | None) -> float | None:
    if num is None or den is None or den < 1e-6:
        return None
    r = num / den
    return r if RATIO_RANGE[0] <= r <= RATIO_RANGE[1] else None


def length_ratios(td: Mapping[int, np.ndarray], to: Mapping[int, np.ndarray]) -> dict[str, dict[str, Any]]:
    """{dial: {ratio, n, pairs}}: the mean over the pairs both lifted of drawn length / our length."""
    out = {}
    for dial, pairs in LENGTHS.items():
        rs, used = [], []
        for a, b in pairs:
            r = _ratio(distance(td, a, b), distance(to, a, b))
            if r is not None:
                rs.append(r)
                used.append([a, b])
        if rs:
            out[dial] = {"ratio": float(np.mean(rs)), "n": len(rs), "pairs": used}
    return out


def torso_length(p: Mapping[int, np.ndarray]) -> float | None:
    """Shoulder middle to hip middle."""
    s, h = _mid(p, 5, 6), _mid(p, 11, 12)
    return None if s is None or h is None else float(np.linalg.norm(s - h))


def neck_length(p: Mapping[int, np.ndarray]) -> float | None:
    """Shoulder middle to ear middle."""
    s, e = _mid(p, 5, 6), _mid(p, 3, 4)
    return None if s is None or e is None else float(np.linalg.norm(s - e))


def torso_ratio(td: Mapping[int, np.ndarray], to: Mapping[int, np.ndarray]) -> dict[str, Any] | None:
    """Shoulder middle to hip middle."""
    r = _ratio(torso_length(td), torso_length(to))
    return None if r is None else {"ratio": r, "n": 1, "pairs": [[5, 6, 11, 12]]}


def neck_ratio(td: Mapping[int, np.ndarray], to: Mapping[int, np.ndarray], head: float = 1.0) -> dict[str, Any] | None:
    """Shoulder middle to ear middle holds the neck and about half again as much head (ESTIMATE): neck = 2·(D drawn / D ours) − head."""
    r = _ratio(neck_length(td), neck_length(to))
    if r is None:
        return None
    n = 2.0 * r - head
    return {"ratio": n, "n": 1, "pairs": [[5, 6, 3, 4]]} if RATIO_RANGE[0] <= n <= RATIO_RANGE[1] else None


# head dials from the face landmarks (68-point indices + 23): the pair or pairs whose distance each dial scales
FACE = 23
FACE_DAMP = 0.5
FACE_PAIRS = {
    "nose_width": [(31, 35)],
    "mouth_width": [(48, 54)],
    "jaw_width": [(4, 12)],
    "eye_size": [(36, 39), (42, 45)],
    "lip_fullness": [(51, 57)],
}


def _d_xy(pts: Mapping[int, np.ndarray], a: int, b: int) -> float | None:
    if a in pts and b in pts:
        return float(np.linalg.norm(pts[a][:2] - pts[b][:2]))
    return None


def _damp_face(r: float) -> float:
    return 1.0 + FACE_DAMP * (r - 1.0)


def eye_chin(p: Mapping[int, np.ndarray]) -> float | None:
    """The eyes' inner corners' middle to the chin, frontal (X, Y): the head's size."""
    m = _mid(p, FACE + 39, FACE + 42)
    return None if m is None or FACE + 8 not in p else float(np.linalg.norm(m[:2] - p[FACE + 8][:2]))


def face_ratios(td: Mapping[int, np.ndarray], to: Mapping[int, np.ndarray]) -> dict[str, dict[str, Any]]:
    """The head dials' ratios from the head views' lifted face landmarks: the frontal (X, Y) widths above, head_size from the
    eyes' middle to the chin, nose_projection from the nose tip's depth in front of the nasal bridge/base midline."""
    out = {}
    for dial, pairs in FACE_PAIRS.items():
        rs = [r for r in (_ratio(_d_xy(td, FACE + a, FACE + b), _d_xy(to, FACE + a, FACE + b)) for a, b in pairs) if r is not None]
        if rs:
            out[dial] = {"ratio": _damp_face(float(np.mean(rs))), "n": len(rs), "pairs": [[FACE + a, FACE + b] for a, b in pairs]}

    r = _ratio(eye_chin(td), eye_chin(to))
    if r is not None:
        out["head_size"] = {"ratio": r, "n": 1, "pairs": [[FACE + 39, FACE + 42, FACE + 8]]}

    def nose(p):
        m = _mid(p, FACE + 27, FACE + 33)
        if m is None:
            m = _mid(p, FACE + 39, FACE + 42)
        return None if m is None or FACE + 30 not in p else float(p[FACE + 30][2] - m[2])

    nd, no = nose(td), nose(to)
    if nd is not None and no is not None and nd > 2.0 and no > 2.0:
        r = _ratio(nd, no)
        if r is not None:
            pts_used = [FACE + 30, FACE + 27, FACE + 33] if (FACE + 27 in td and FACE + 33 in td) else [FACE + 30, FACE + 39, FACE + 42]
            out["nose_projection"] = {"ratio": _damp_face(r), "n": 1, "pairs": [pts_used]}
    return out


def to_lists(pts: Mapping[int, np.ndarray]) -> dict[str, list[float]]:
    return {str(k): [round(float(x), 2) for x in v] for k, v in sorted(pts.items())}
