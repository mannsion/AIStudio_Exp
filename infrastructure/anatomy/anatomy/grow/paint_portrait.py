"""A portrait for the face: a head-and-shoulders close-up of the character with no known camera, fitted to the solved skin.

Inputs (both optional, together): `portrait.png` and `portrait.json`:

    {"image": {"width", "height"}, "person": <a vision person record: face.landmarks, the 68 named points jaw_0 ... jaw_16,
     right_brow_*, left_brow_*, nose_0 ... nose_8, right_eye_0 ... _5, left_eye_0 ... _5, mouth_outer_0 ... _11,
     mouth_inner_0 ... _7, each {name, x, y, score}>}

`right_*` is the subject's right (the image's left in a frontal picture), the iBUG 68 order: eye point 0 is the corner on the
image's left, 3 the one on its right; mouth_outer_0 the subject's right corner, mouth_outer_6 the left; nose_3 the tip; jaw_8
the chin.

The pairs: each picture point paired with the same feature on the solved skin (`carrier.features()`), in groups:

- `eyes`: each opening's two corners (the rim vertices farthest along the face's left-right axis) and its lids, the upper (1, 2)
  and lower (5, 4) points at a third and two thirds of the way between the corners (the rim's vertex nearest across);
- `nose`: the tip (nose_3), the bridge (nose_0 ... nose_2 on the middle line from the eyes' tops down) and the base
  (nose_4 ... nose_8: the wings, the middle and the two between);
- `mouth`: the corners, the lips' middle (the inner points' mean), and each lip's outer outline read at LIP_SHARES of the way
  from corner to corner (the picture's polyline and the skin's vermilion border, each interpolated across);
- `jaw`: the chin (jaw_8) and, after a first fit, each lower jaw point (jaw_2 ... jaw_14) paired with the nearest projected
  occluding-contour vertex of the head and neck (weight JAW_WEIGHT), a few rounds;
- `brows` are never fitted to the camera (a drawn brow is not the brow ridge, so they would bend it), but the warp carries
  them: each brow point of the picture lands on the skin's brow line (the carrier's brow vertices carried to the skin's
  front surface, `skin_features`' `brow_*` as the caller gives them), so the brow is drawn where the skin's brow ridge is,
  moves with its face shapes, and is not doubled against it.

The camera: a pinhole with free pose and focal length, principal point at the picture's centre, square pixels, fitted by
robust least squares (scipy) to every pair, starting in front of the face at the distance the eyes' spacing implies. A drawing
is not a projection of the skin, so what the camera cannot explain is taken up by a warp of the picture: a thin-plate spline
in the picture's plane (WARP_SMOOTH, scaled by the eyes' spacing) through each pair's residual, held to nothing on a ring
WARP_RING eye spacings out, so each feature of the picture lands on the same feature of the skin (the lips' colour on the lips,
the liner on the lid). `errorPct` is the RMS of the core FEATURES' residuals as a share of the eyes' spacing in the picture,
after the camera and before the warp, `errorAllPct` the same over every pair. The portrait is used when `errorAllPct` is at most
MAX_ERROR_PCT and no pair lies more than WARP_MAX_PCT from where the camera puts it (a drawn face is never the skin's shape, a
face with a big nose or heavy brows least of all, so a camera's error alone says little; a pair the warp would have to move
that far is a wrong point); otherwise `reason` says why it is not (the stage goes on with the views). Each group's residual is
reported before and after the warp.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from anatomy.gpu import camera as cam

MAX_ERROR_PCT = 10.0         # RMS error at every pair as a share of the picture's eye spacing above which the portrait is not used
BROW_MAX_PCT = 35.0          # a brow point this far (share of the eye spacing) from the skin's brow is a wrong point and does not pull the warp
WARP_MAX_PCT = 30.0          # nor when a pair is this far (share of the eye spacing) from where the camera puts it: a wrong point
JAW_WEIGHT = 0.5
JAW_ROUNDS = 4
JAW_REACH = 0.08             # a jaw point pairs with a contour vertex at most this share of the picture's face width away
CONTOUR_FACING = 0.2         # a vertex is on the occluding contour when |cos| of its normal to the view is below this
BROW_LIFT = 0.8              # how far above the brows the portrait's face reaches, in brow-to-eye heights
START_FOV_DEG = 30.0
FOCAL_PRIOR = 0.02           # a weak pull of log(focal) toward the starting lens (focal length and distance trade off)
FEATURES = ("nose_tip", "chin", "mouth", "mouth_R", "mouth_L", "eye_R_outer", "eye_R_inner", "eye_L_inner", "eye_L_outer")
JAW = tuple(f"jaw_{k}" for k in range(2, 15))
LIP_SHARES = (0.2, 0.35, 0.5, 0.65, 0.8)
WARP_SMOOTH = 0.003          # the thin-plate spline's smoothing, in eye spacings squared
WARP_RING = 2.6              # the warp fades to nothing on a ring this many eye spacings from the face's centre
WARP_RING_POINTS = 16
GROUPS = ("eyes", "nose", "mouth", "jaw", "brows")


def read(path_json: Path) -> tuple[dict[str, np.ndarray], int, int]:
    """The portrait's named face points (pixels) and its size from portrait.json."""
    data = json.loads(Path(path_json).read_text())
    try:
        width, height = int(data["image"]["width"]), int(data["image"]["height"])
        marks = data["person"]["face"]["landmarks"]
    except (KeyError, TypeError) as error:
        raise ValueError("portrait.json needs image {width, height} and person.face.landmarks.") from error
    points = {str(m["name"]): np.array([float(m["x"]), float(m["y"])]) for m in marks}
    return points, width, height


def group(name: str) -> str:
    """The pair's group (see the module docstring)."""
    if name.startswith(("eye_", "right_eye", "left_eye")):
        return "eyes"
    if name.startswith(("nose", "bridge_")):
        return "nose"
    if name.startswith(("mouth", "lip_")):
        return "mouth"
    if name.startswith("brow_"):
        return "brows"
    return "jaw"


def _polyline_at(points: np.ndarray, x: float) -> np.ndarray | None:
    """The polyline (n, d) (first coordinate across) interpolated at `x`; None outside it."""
    order = np.argsort(points[:, 0])
    p = points[order]
    if not p[0, 0] <= x <= p[-1, 0]:
        return None
    return np.array([np.interp(x, p[:, 0], p[:, k]) for k in range(p.shape[1])])


def image_features(points: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The FEATURES and every further pair the points allow (lids, nose bridge and base, the lips' outlines, the brows, the
    jaw points present), by the names `skin_features` gives the same features on the skin."""
    def mean(prefix: str, count: int) -> np.ndarray:
        return np.mean([points[f"{prefix}_{k}"] for k in range(count)], axis=0)

    need = ["nose_3", "jaw_8", "mouth_outer_0", "mouth_outer_6", "right_eye_0", "right_eye_3", "left_eye_0", "left_eye_3"] \
        + [f"mouth_inner_{k}" for k in range(8)]
    missing = [n for n in need if n not in points]
    if missing:
        raise ValueError(f"portrait.json lacks the face points {', '.join(missing[:6])}.")
    out = {"nose_tip": points["nose_3"], "chin": points["jaw_8"], "mouth": mean("mouth_inner", 8),
           "mouth_R": points["mouth_outer_0"], "mouth_L": points["mouth_outer_6"],
           "eye_R_outer": points["right_eye_0"], "eye_R_inner": points["right_eye_3"],
           "eye_L_inner": points["left_eye_0"], "eye_L_outer": points["left_eye_3"]}
    for side, label in (("R", "right"), ("L", "left")):
        for k in (1, 2, 4, 5):
            if f"{label}_eye_{k}" in points:
                out[f"eye_{side}_{k}"] = points[f"{label}_eye_{k}"]
    for k in range(3):
        if f"nose_{k}" in points:
            out[f"bridge_{k}"] = points[f"nose_{k}"]
    for k in range(4, 9):
        if f"nose_{k}" in points:
            out[f"nose_base_{k - 4}"] = points[f"nose_{k}"]
    upper = [f"mouth_outer_{k}" for k in range(7)]
    lower = [f"mouth_outer_{k}" for k in (6, 7, 8, 9, 10, 11, 0)]
    x0, x1 = float(points["mouth_outer_0"][0]), float(points["mouth_outer_6"][0])
    for name, names in (("up", upper), ("low", lower)):
        if all(n in points for n in names):
            line = np.array([points[n] for n in names])
            for k, share in enumerate(LIP_SHARES):
                p = _polyline_at(line, x0 + share * (x1 - x0))
                if p is not None:
                    out[f"lip_{name}_{k}"] = p
    for side, label in (("R", "right"), ("L", "left")):
        for k in range(5):
            if f"{label}_brow_{k}" in points:
                out[f"brow_{side}_{k}"] = points[f"{label}_brow_{k}"]
    out.update({n: points[n] for n in JAW if n in points})
    return out


def face_outline(points: dict[str, np.ndarray]) -> np.ndarray | None:
    """The face's outline in the picture: the jaw line (jaw_0 ... jaw_16) closed over the brows, raised by BROW_LIFT of the
    brow-to-eye height so the forehead's lower band is in; None when the points are not all there."""
    jaw = [f"jaw_{k}" for k in range(17)]
    brows = [f"left_brow_{k}" for k in range(4, -1, -1)] + [f"right_brow_{k}" for k in range(4, -1, -1)]
    eyes = [f"{s}_eye_{k}" for s in ("left", "right") for k in range(6)]
    if not all(n in points for n in jaw + brows + eyes):
        return None
    lift = BROW_LIFT * (np.mean([points[n][1] for n in eyes]) - np.mean([points[n][1] for n in brows]))
    top = [points[n] - np.array([0.0, max(lift, 0.0)]) for n in brows]
    return np.array([points[n] for n in jaw] + top)


def skin_features(V: np.ndarray, features: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The FEATURES and the further pairs (`image_features`' names) on the solved skin (character frame) from
    carrier.features(); a line the carrier does not give is left out."""
    V = np.asarray(V, np.float64)
    out = {"nose_tip": V[features["nose_tip"]].mean(axis=0), "chin": V[features["chin"]].mean(axis=0),
           "mouth": V[features["mouth"]].mean(axis=0)}
    corners = V[np.asarray(features["mouth_corners"], np.int64)]
    out["mouth_R"], out["mouth_L"] = corners[np.argmin(corners[:, 0])], corners[np.argmax(corners[:, 0])]
    for side in ("R", "L"):
        ids = np.asarray(features[f"eye_opening_{side}"], np.int64)
        rim = V[ids]
        a, b = int(np.argmin(rim[:, 0])), int(np.argmax(rim[:, 0]))
        low, high = rim[a], rim[b]
        # the subject's right eye lies at -x: its outer corner is the lower x; the left eye's outer corner the higher
        out[f"eye_{side}_outer"], out[f"eye_{side}_inner"] = (low, high) if side == "R" else (high, low)
        mid_y = 0.5 * (low[1] + high[1])
        upper, lower = rim[rim[:, 1] > mid_y], rim[rim[:, 1] <= mid_y]
        # points 1, 2 (upper) and 5, 4 (lower) lie at a third and two thirds from the image's left corner (lower x)
        for k, share, ring in ((1, 1 / 3, upper), (2, 2 / 3, upper), (5, 1 / 3, lower), (4, 2 / 3, lower)):
            if len(ring):
                x = low[0] + share * (high[0] - low[0])
                out[f"eye_{side}_{k}"] = ring[int(np.argmin(np.abs(ring[:, 0] - x)))]
    if "nose_bridge" in features:
        for k, v in enumerate(np.asarray(features["nose_bridge"], np.int64)[:3]):
            out[f"bridge_{k}"] = V[v]
    if "nose_base" in features:
        for k, v in enumerate(np.asarray(features["nose_base"], np.int64)[:5]):
            out[f"nose_base_{k}"] = V[v]
    x0, x1 = float(out["mouth_R"][0]), float(out["mouth_L"][0])
    for name, key in (("up", "lip_border_upper"), ("low", "lip_border_lower")):
        if key in features and len(features[key]) >= 2:
            line = np.concatenate([out["mouth_R"][None], V[np.asarray(features[key], np.int64)], out["mouth_L"][None]])
            for k, share in enumerate(LIP_SHARES):
                p = _polyline_at(line, x0 + share * (x1 - x0))
                if p is not None:
                    out[f"lip_{name}_{k}"] = p
    for side in ("R", "L"):
        if f"brow_{side}" in features:
            for k, v in enumerate(np.asarray(features[f"brow_{side}"], np.int64)[:5]):
                out[f"brow_{side}_{k}"] = V[v]
    return out


def _camera(x: np.ndarray, width: int, height: int) -> dict[str, Any]:
    from scipy.spatial.transform import Rotation

    m = np.eye(4)
    m[:3, :3] = Rotation.from_rotvec(x[:3]).as_matrix()
    m[:3, 3] = x[3:6]
    f = math.exp(x[6])
    return {"id": "portrait", "toWorld": m.reshape(-1).tolist(), "fovX": 2.0 * math.atan(0.5 * width / f), "width": width,
            "height": height}


class Warp:
    """The picture-plane warp: a picture pixel for each camera pixel, q = p + d(p), d a thin-plate spline in eye spacings."""

    def __init__(self, sources: np.ndarray, shifts: np.ndarray, scale: float):
        from scipy.interpolate import RBFInterpolator

        self.scale = float(scale)
        self.rbf = RBFInterpolator(np.asarray(sources, np.float64) / self.scale, np.asarray(shifts, np.float64) / self.scale,
                                   kernel="thin_plate_spline", smoothing=WARP_SMOOTH, degree=1)

    def __call__(self, pixels: np.ndarray) -> np.ndarray:
        p = np.asarray(pixels, np.float64)
        if not len(p):
            return p.copy()
        out = np.empty_like(p)
        for s in range(0, len(p), 400_000):
            out[s:s + 400_000] = p[s:s + 400_000] + self.rbf(p[s:s + 400_000] / self.scale) * self.scale
        return out


def _residuals_by_group(names: list[str], residual_px: np.ndarray, iod2: float) -> dict[str, float]:
    """RMS residual per group, as a share of the eyes' spacing (%)."""
    out = {}
    for g in GROUPS:
        sel = [k for k, n in enumerate(names) if group(n) == g]
        if sel:
            out[g] = float(100.0 * np.sqrt(np.mean(np.sum(residual_px[sel] ** 2, axis=1))) / iod2)
    return out


def fit(image_pts: dict[str, np.ndarray], skin_pts: dict[str, np.ndarray], width: int, height: int,
        contour: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
        jaw_pairs: tuple[np.ndarray, np.ndarray] | None = None) -> dict[str, Any]:
    """The portrait's camera and warp: {camera, warp (Warp), errorPct, errorPx, errorAllPct, groups {group: % before the warp},
    warped {group: % after it}, warpMaxPct, pairs, eyeSpacingPx, focalPx, jawPairs, used, reason (why not, "" when used)}. `contour` is the skin's (vertices,
    vertex normals, head and neck vertex ids) for the silhouette refinement; `jaw_pairs` (skin points (n, 3), picture points (n, 2)) the
    jaw's contour already paired (the skeleton's face points), which then replaces that refinement."""
    from scipy.optimize import least_squares

    core = list(FEATURES)
    names = core + sorted(n for n in image_pts if n in skin_pts and n not in core and group(n) != "brows" and n not in JAW)
    P3 = np.array([skin_pts[n] for n in names])
    P2 = np.array([image_pts[n] for n in names])
    iod2 = 0.5 * (np.linalg.norm(image_pts["eye_R_outer"] - image_pts["eye_L_outer"])
                  + np.linalg.norm(image_pts["eye_R_inner"] - image_pts["eye_L_inner"]))
    iod3 = 0.5 * (np.linalg.norm(skin_pts["eye_R_outer"] - skin_pts["eye_L_outer"])
                  + np.linalg.norm(skin_pts["eye_R_inner"] - skin_pts["eye_L_inner"]))
    if iod2 < 4.0 or iod3 <= 0:
        raise ValueError("The portrait's eyes are too close together to place a camera.")
    f0 = 0.5 * width / math.tan(math.radians(START_FOV_DEG) / 2)
    centre = P3[: len(core)].mean(axis=0)
    distance = f0 * iod3 / iod2
    start = np.asarray(cam.look_at(centre + np.array([0.0, 0.0, distance]), centre)).reshape(4, 4)
    from scipy.spatial.transform import Rotation

    x0 = np.concatenate([Rotation.from_matrix(start[:3, :3]).as_rotvec(), start[:3, 3], [math.log(f0)]])
    jaw2 = np.array([image_pts[n] for n in JAW if n in image_pts]).reshape(-1, 2)
    face_width = max(float(np.ptp(jaw2[:, 0])) if len(jaw2) else 0.0, 2.0 * iod2)

    def residuals(x, pairs3=None, pairs2=None, count=len(names)):
        c = _camera(x, width, height)
        pix, z = cam.project(c, P3[:count])
        r = [(pix - P2[:count]).ravel() / iod2, [FOCAL_PRIOR * (x[6] - math.log(f0)) * 10.0]]
        if pairs3 is not None and len(pairs3):
            q, _ = cam.project(c, pairs3)
            r.append(JAW_WEIGHT * (q - pairs2).ravel() / iod2)
        return np.concatenate([np.ravel(a) for a in r])

    # the core features first (a sound start), then every pair
    x = least_squares(residuals, x0, loss="soft_l1", f_scale=0.05, max_nfev=400, kwargs={"count": len(core)}).x
    x = least_squares(residuals, x, loss="soft_l1", f_scale=0.05, max_nfev=400).x
    pairs = 0
    jaw3 = np.zeros((0, 3))
    jaw_img = np.zeros((0, 2))
    if jaw_pairs is not None and len(jaw_pairs[0]):
        jaw3, jaw_img = np.asarray(jaw_pairs[0], np.float64), np.asarray(jaw_pairs[1], np.float64)
        pairs = len(jaw3)
        x = least_squares(residuals, x, loss="soft_l1", f_scale=0.05, max_nfev=200, kwargs={"pairs3": jaw3, "pairs2": jaw_img}).x
    elif contour is not None and len(jaw2):
        V, N, ids = contour
        for _ in range(JAW_ROUNDS):
            c = _camera(x, width, height)
            eye = cam.to_world(c)[:3, 3]
            on_ids = ids[np.abs(np.einsum("ij,ij->i", N[ids], eye - V[ids])
                                / np.maximum(np.linalg.norm(eye - V[ids], axis=1), 1e-12)) < CONTOUR_FACING]
            projected, z = cam.project(c, V[on_ids])
            on_ids, projected = on_ids[z > 0], projected[z > 0]
            if not len(on_ids):
                break
            from scipy.spatial import cKDTree

            dist, near = cKDTree(projected).query(jaw2)
            ok = dist < JAW_REACH * face_width
            pairs = int(ok.sum())
            if not pairs:
                break
            jaw3, jaw_img = V[on_ids[near[ok]]], jaw2[ok]
            x = least_squares(residuals, x, loss="soft_l1", f_scale=0.05, max_nfev=200,
                              kwargs={"pairs3": jaw3, "pairs2": jaw_img}).x
    c = _camera(x, width, height)
    pix, _ = cam.project(c, P3)
    residual = P2 - pix
    err_px = float(np.sqrt(np.mean(np.sum(residual[: len(core)] ** 2, axis=1))))
    pct = 100.0 * err_px / iod2
    all_names = list(names)
    all_res = residual
    if len(jaw3):
        jq, _ = cam.project(c, jaw3)
        all_names += [f"jaw_pair_{k}" for k in range(len(jaw3))]
        all_res = np.concatenate([residual, jaw_img - jq])
    brows = [n for n in image_pts if group(n) == "brows" and n in skin_pts]
    brow_res = np.zeros((0, 2))
    if brows:
        bq, _ = cam.project(c, np.array([skin_pts[n] for n in brows]))
        brow_res = np.array([image_pts[n] for n in brows]) - bq
    groups = _residuals_by_group(all_names + brows, np.concatenate([all_res, brow_res]), iod2)
    # the warp: every pair's residual (the core points, the further pairs, the jaw's contour pairs), nothing on the ring
    src = np.concatenate([pix, cam.project(c, jaw3)[0] if len(jaw3) else np.zeros((0, 2))])
    shift = all_res
    pair_src = src
    if brows:
        # the brows' pairs: a point further than BROW_MAX_PCT from the skin's brow is wrong and is left out
        near = np.linalg.norm(brow_res, axis=1) <= BROW_MAX_PCT * iod2 / 100.0
        src = np.concatenate([src, bq[near]])
        shift = np.concatenate([shift, brow_res[near]])
    middle = pix[: len(core)].mean(axis=0)
    ring = middle + WARP_RING * iod2 * np.stack([np.cos(np.linspace(0, 2 * np.pi, WARP_RING_POINTS, endpoint=False)),
                                                 np.sin(np.linspace(0, 2 * np.pi, WARP_RING_POINTS, endpoint=False))], 1)
    warp = Warp(np.concatenate([src, ring]), np.concatenate([shift, np.zeros_like(ring)]), iod2)
    after = np.concatenate([P2, jaw_img]) - warp(pair_src)
    warped = _residuals_by_group(all_names, after, iod2)
    if brows:
        warped["brows"] = float(100.0 * np.sqrt(np.mean(np.sum((np.array([image_pts[n] for n in brows])
                                                                - warp(bq)) ** 2, axis=1))) / iod2)
    all_pct = float(100.0 * np.sqrt(np.mean(np.sum(residual ** 2, axis=1))) / iod2)
    worst = int(np.argmax(np.linalg.norm(all_res, axis=1)))
    warp_max = float(100.0 * np.linalg.norm(all_res[worst]) / iod2)
    reasons = []
    if all_pct > MAX_ERROR_PCT:
        reasons.append(f"the camera misses the face's points by {all_pct:.1f}% of the eyes' spacing (the limit is "
                       f"{MAX_ERROR_PCT:.0f}%)")
    if warp_max > WARP_MAX_PCT:
        reasons.append(f"the point {all_names[worst]} lies {warp_max:.0f}% of the eyes' spacing from where the camera puts it "
                       f"(the limit is {WARP_MAX_PCT:.0f}%): a point is wrong")
    return {"camera": c, "warp": warp, "errorPct": pct, "errorPx": err_px, "errorAllPct": all_pct,
            "groups": groups, "warped": warped, "warpMaxPct": warp_max, "pairs": len(names), "eyeSpacingPx": float(iod2),
            "focalPx": float(math.exp(x[6])), "jawPairs": pairs, "used": not reasons, "reason": "; ".join(reasons)}
