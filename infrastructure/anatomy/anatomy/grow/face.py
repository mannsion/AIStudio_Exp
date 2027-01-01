"""The face against the pictures (`docs/grow.md`, Skin): the 68 iBUG points of the front view and of the portrait, the carrier's
vertices that answer them, the targets the skin solve holds the face to, and the measuring stick that compares a solved head
with the pictures (numbers and a picture for `look.png`).

Pictures and cameras. landmarks.json's `face` (grow_skeleton, `keypoints.face_targets`) holds the front view's camera, the head's
alignment in that picture (q = c + s (p - c) + d, c the picture's centre) and the detector's 68 `pixels`, and with a portrait its
68 points (`portrait.points`, no camera). The front view's face is about sixty pixels wide; the portrait's about a thousand. The
portrait's points are carried into the front view's pixels by the similarity that best takes its steady points (STEADY: the eyes'
corners and the nose's bridge and tip) onto the front view's, and its layout is used where it is the better measurement
(PORTRAIT_GROUPS: everything but the steady points: a sixty-pixel face's jaw, lids and lips are guesses, and the two pictures'
lenses are both long, so their outlines agree to well under the detector's error in the view).

The carrier's answers (`controls`): the eyes' rims (corners at their least and greatest x, the lids' points at a third and two
thirds between), the mouth's corners, its lip line and its lips' borders (carrier.features: `lip_line_*`, `lip_border_*`) at
the iBUG points' shares between the corners, the nose's bridge and base, the brows. The jaw (0-16) has no vertex: it is the
head's outline in the picture, measured against the skin's occluding contour (`outline`).

Errors are distances in the picture over the eyes' outer corners' spacing in the same picture, in percent, by GROUPS.

The eyes are seated as pieces (`seat_eyes`), in the openings the portrait draws (`eye_opening`), on the sculpt's own socket;
what the sculpt has inside them is not followed (`eye_faces`). The head is measured against the sculpt per part, both ways
(`surface_fit`), the eyes through their lids (`eyes_seen`) and the lower lids' shelf (`lid_shelf`).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from anatomy.gpu import camera as cam
from anatomy.grow import carrier

NAMES = tuple([f"jaw_{k}" for k in range(17)] + [f"right_brow_{k}" for k in range(5)] + [f"left_brow_{k}" for k in range(5)]
              + [f"nose_{k}" for k in range(9)] + [f"right_eye_{k}" for k in range(6)] + [f"left_eye_{k}" for k in range(6)]
              + [f"mouth_outer_{k}" for k in range(12)] + [f"mouth_inner_{k}" for k in range(8)])
GROUPS = {"jaw": ("jaw_",), "brows": ("right_brow_", "left_brow_"), "nose": ("nose_",), "eyes": ("right_eye_", "left_eye_"),
          "mouth": ("mouth_",)}
STEADY = ("right_eye_0", "right_eye_3", "left_eye_0", "left_eye_3", "nose_0", "nose_1", "nose_2", "nose_3")
PORTRAIT_GROUPS = ("jaw_", "right_brow_", "left_brow_", "right_eye_", "left_eye_", "mouth_", "nose_4", "nose_5", "nose_6", "nose_7",
                   "nose_8")


def group(name: str) -> str:
    return next(g for g, prefixes in GROUPS.items() if name.startswith(prefixes))


def spacing(pixels: dict[str, np.ndarray]) -> float:
    """The eyes' outer corners' distance in a picture (pixels)."""
    return float(np.linalg.norm(np.asarray(pixels["right_eye_0"]) - np.asarray(pixels["left_eye_3"])))


def similarity(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """The 2D similarity (scale, rotation, translation) that takes `src` (n, 2) closest to `dst` in least squares (Umeyama)."""
    ms, md = src.mean(axis=0), dst.mean(axis=0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a)
    D = np.diag([1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / max(float((a ** 2).sum()), 1e-12))
    return s, R, md - s * R @ ms


PLACED = {"brows_r": ("right_brow_",), "brows_l": ("left_brow_",), "eye_r": ("right_eye_",), "eye_l": ("left_eye_",),
          "nose_base": ("nose_4", "nose_5", "nose_6", "nose_7", "nose_8"), "mouth": ("mouth_",)}


def picture_points(face: dict, chin: np.ndarray | None = None) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """The face's 68 points in the front view's pixels. With a portrait, its layout is carried in: turned and scaled by the
    similarity that takes its steady points (STEADY) onto the front view's, then each feature (PLACED: each brow, each eye, the
    nose's base, the mouth) shifted so its middle is the front view's (the portrait is a separate drawing, often with the
    head a little bowed: its shapes are sharp, its placement is the view's, which the sculpt was made from), the jaw shifted
    as the mouth is across and, up and down, so its chin (jaw_8) is the sculpt's chin in the view (`chin`, pixels) when given,
    else as the mouth is. Returns the points and {portrait, registrationPct: the steady points' RMS misfit over the eyes'
    spacing, scale, shiftsPct: each feature's shift over the eyes' spacing}."""
    front = {k: np.asarray(v, np.float64) for k, v in (face.get("pixels") or {}).items()}
    info: dict[str, Any] = {"portrait": False}
    portrait = {k: np.asarray(v, np.float64) for k, v in ((face.get("portrait") or {}).get("points") or {}).items()}
    steady = [n for n in STEADY if n in front and n in portrait]
    if len(steady) < 4 or "right_eye_0" not in front or "left_eye_3" not in front:
        return front, info
    s, R, t = similarity(np.array([portrait[n] for n in steady]), np.array([front[n] for n in steady]))
    moved = {k: s * R @ v + t for k, v in portrait.items()}
    misfit = np.array([moved[n] - front[n] for n in steady])
    unit = spacing(front)
    info = {"portrait": True, "registrationPct": float(np.sqrt((misfit ** 2).sum(axis=1).mean()) * 100.0 / unit), "scale": s,
            "shiftsPct": {}}
    out = dict(front)
    shifts = {}
    # the eyes' openings measured on the portrait (`eye_opening`), where they were: placed as the detector's eyes are
    opening = {k: s * R @ np.asarray(v, np.float64) + t for k, v in ((face.get("portrait") or {}).get("opening") or {}).items()}
    for key, prefixes in PLACED.items():
        names = [n for n in moved if n.startswith(prefixes) and n in front]
        if not names:
            continue
        shift = np.mean([front[n] - moved[n] for n in names], axis=0)
        shifts[key] = shift
        for n in moved:
            if n.startswith(prefixes):
                out[n] = opening.get(n, moved[n]) + shift
    jaw = [n for n in moved if n.startswith("jaw_")]
    if jaw:
        shift = shifts.get("mouth", np.zeros(2)).copy()
        if chin is not None and "jaw_8" in moved:
            shift[1] = float(chin[1] - moved["jaw_8"][1])
        shifts["jaw"] = shift
        for n in jaw:
            out[n] = moved[n] + shift
    info["shiftsPct"] = {k: [float(x) * 100.0 / unit for x in v] for k, v in shifts.items()}
    return out, info


OPEN_WINDOW = (0.9, 0.6)  # the opening is looked for this many detector eye widths about the eye's middle, across and up/down
OPEN_DARK = (0.45, 0.34, 0.25, 0.18)  # an eye's dark (iris, pupil, a dark alien eye, the lash line) under these shares of the
# skin's brightness, tried in turn until the opening stops at the window's edge (a dark socket's shading is not the eye)
OPEN_WHITE = (0.9, 0.6, 0.03)  # the white: at least this share of the skin's brightness, its saturation under this share of
# the skin's plus this
OPEN_SKIN = (0.6, 0.85, 0.5)  # the skin the eye is told from: under the eye, these eye widths down and this one to each side
OPEN_LASH = 0.02  # an opening of this share of the width (the lashes' strands) is taken off its outline
OPEN_GROW = (1.0, 1.6)  # the opening measured holds the detector's six points and is at most this many times its width


def eye_opening(picture: np.ndarray, points: dict[str, np.ndarray], label: str) -> tuple[dict[str, np.ndarray] | None, dict]:
    """The eye's opening as the picture draws it (`label` "right" or "left"), in its pixels: the detector's six points trace a
    human eye about the iris (a large anime or alien eye's corners and lids lie well outside them), so the opening is
    measured: what about the six points is the eye's white (bright and unsaturated against the skin under the eye) or its dark
    (iris, pupil, a dark eye, the lash line: under OPEN_DARK of the skin's brightness, the darkest share first tried that
    leaves the window's edge untouched) and joined to the six points' outline, its lashes' strands opened away (OPEN_LASH),
    its convex outline; the corners its extremes across, the lids' points at a third and two thirds of the way between them
    on its upper and lower edge. Returns the six points ({label}_eye_0..5, None when nothing in OPEN_GROW is measured: the
    detector's are kept) and {width, height: over the detector's, dark: the share used}."""
    from scipy import ndimage
    from scipy.spatial import ConvexHull, Delaunay

    names = [f"{label}_eye_{k}" for k in range(6)]
    if not all(n in points for n in names):
        return None, {}
    P = np.array([points[n] for n in names], np.float64)
    c = P.mean(axis=0)
    w = float(np.linalg.norm(P[0] - P[3]))
    img = np.asarray(picture, np.float64)
    img = img / 255.0 if img.max() > 1.5 else img
    h_px, w_px = img.shape[:2]
    x0, x1 = int(max(c[0] - OPEN_WINDOW[0] * w, 0)), int(min(c[0] + OPEN_WINDOW[0] * w, w_px))
    y0, y1 = int(max(c[1] - OPEN_WINDOW[1] * w, 0)), int(min(c[1] + OPEN_WINDOW[1] * w, h_px))
    if w < 8 or x1 - x0 < 8 or y1 - y0 < 8:
        return None, {}
    win = img[y0:y1, x0:x1, :3]
    sy0, sy1 = int(c[1] + OPEN_SKIN[0] * w), int(c[1] + OPEN_SKIN[1] * w)
    band = img[max(sy0, 0):min(sy1, h_px), max(int(c[0] - OPEN_SKIN[2] * w), 0):min(int(c[0] + OPEN_SKIN[2] * w), w_px), :3]
    if not band.size:
        return None, {}
    skin = np.median(band.reshape(-1, 3), axis=0)
    luma = np.array([0.3, 0.59, 0.11])
    L, Ls = win @ luma, float(skin @ luma)
    sat = (win.max(axis=-1) - win.min(axis=-1)) / np.maximum(win.max(axis=-1), 1e-3)
    ss = float((skin.max() - skin.min()) / max(float(skin.max()), 1e-3))
    white = (L > OPEN_WHITE[0] * Ls) & (sat < OPEN_WHITE[1] * ss + OPEN_WHITE[2])
    yy, xx = np.mgrid[0:y1 - y0, 0:x1 - x0]
    inside = Delaunay(P - np.array([x0, y0])).find_simplex(np.stack([xx.ravel(), yy.ravel()], axis=1)).reshape(xx.shape) >= 0
    lash = max(int(round(OPEN_LASH * w)), 1)
    for dark in OPEN_DARK:
        labels, _ = ndimage.label(white | (L < dark * Ls) | inside)
        keep = np.unique(labels[inside])
        region = ndimage.binary_opening(np.isin(labels, keep[keep > 0]), iterations=lash) | inside
        edge = region[0].any() or region[-1].any() or region[:, 0].any() or region[:, -1].any()
        if not edge:
            break
    else:
        return None, {}
    ys, xs = np.nonzero(region)
    Q = np.stack([xs, ys], axis=1).astype(np.float64) + np.array([x0, y0])
    hull = Q[ConvexHull(Q).vertices]
    width = float(np.ptp(hull[:, 0]))
    if not OPEN_GROW[0] * w * 0.999 <= width <= OPEN_GROW[1] * w:
        return None, {}
    a, b = hull[int(np.argmin(hull[:, 0]))], hull[int(np.argmax(hull[:, 0]))]

    def edge_at(share: float, upper: bool) -> np.ndarray:
        x = a[0] + share * (b[0] - a[0])
        col = Q[np.abs(Q[:, 0] - x) <= 1.0]
        y = float(col[:, 1].min() if upper else col[:, 1].max()) if len(col) else float(a[1] + share * (b[1] - a[1]))
        return np.array([x, y])

    # iBUG's order: 0 the corner at the picture's left, 1 and 2 the upper lid left to right, 3 the other corner, 4 and 5 the
    # lower lid right to left
    out = {names[0]: a, names[1]: edge_at(1 / 3, True), names[2]: edge_at(2 / 3, True), names[3]: b,
           names[4]: edge_at(2 / 3, False), names[5]: edge_at(1 / 3, False)}
    height = 0.5 * (np.linalg.norm(out[names[1]] - out[names[5]]) + np.linalg.norm(out[names[2]] - out[names[4]]))
    det = 0.5 * (np.linalg.norm(P[1] - P[5]) + np.linalg.norm(P[2] - P[4]))
    return out, {"width": width / w, "height": float(height / max(det, 1e-6)), "dark": dark}


def _alignment(face: dict) -> dict[str, float]:
    return face.get("alignment") or {"dx": 0.0, "dy": 0.0, "scale": 1.0}


def project(face: dict, P: np.ndarray) -> np.ndarray:
    """World points (n, 3) to the front view picture's pixels (the head's alignment applied)."""
    camera = face["camera"]
    q, _ = cam.project(camera, np.asarray(P, np.float64).reshape(-1, 3))
    al = _alignment(face)
    c = np.array([0.5 * camera["width"], 0.5 * camera["height"]])
    return c + al["scale"] * (q - c) + np.array([al["dx"], al["dy"]])


def rays(face: dict, pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The rays (origins, unit directions) through the front view picture's pixels (n, 2), the alignment undone."""
    camera = face["camera"]
    al = _alignment(face)
    w, h = float(camera["width"]), float(camera["height"])
    c = np.array([0.5 * w, 0.5 * h])
    p = c + (np.asarray(pixels, np.float64).reshape(-1, 2) - np.array([al["dx"], al["dy"]]) - c) / al["scale"]
    f = cam.focal_px(camera)
    world = cam.to_world(camera)
    local = np.stack([(p[:, 0] - 0.5 * w) / f, -(p[:, 1] - 0.5 * h) / f, -np.ones(len(p))], axis=1)
    d = (local / np.linalg.norm(local, axis=1, keepdims=True)) @ world[:3, :3].T
    return np.broadcast_to(world[:3, 3], d.shape).copy(), d


def at_depth(face: dict, pixels: np.ndarray, z: np.ndarray) -> np.ndarray:
    """The points on the rays through `pixels` at the world depths `z` (n,)."""
    O, D = rays(face, pixels)
    t = (np.asarray(z, np.float64) - O[:, 2]) / np.where(np.abs(D[:, 2]) > 1e-9, D[:, 2], -1e-9)
    return O + t[:, None] * D


def controls(V: np.ndarray) -> dict[str, int]:
    """The carrier's vertex for each iBUG point but the jaw's, measured on the carrier's vertices `V` (a fitted prior)."""
    feats = carrier.features()
    out: dict[str, int] = {}
    for side, label in (("R", "right"), ("L", "left")):
        rim = np.asarray(feats[f"eye_opening_{side}"], np.int64)
        p = V[rim]
        a, b = int(rim[int(np.argmin(p[:, 0]))]), int(rim[int(np.argmax(p[:, 0]))])
        mid_y = 0.5 * (V[a, 1] + V[b, 1])
        upper, lower = rim[p[:, 1] > mid_y], rim[p[:, 1] <= mid_y]
        out[f"{label}_eye_0"], out[f"{label}_eye_3"] = a, b
        for k, share, ring in ((1, 1 / 3, upper), (2, 2 / 3, upper), (4, 2 / 3, lower), (5, 1 / 3, lower)):
            if len(ring):
                x = V[a, 0] + share * (V[b, 0] - V[a, 0])
                out[f"{label}_eye_{k}"] = int(ring[int(np.argmin(np.abs(V[ring, 0] - x)))])
        for k, v in enumerate(feats[f"brow_{side}"]):
            out[f"{label}_brow_{k}"] = int(v)
    corners = np.asarray(feats["mouth_corners"], np.int64)
    right, left = int(corners[int(np.argmin(V[corners, 0]))]), int(corners[int(np.argmax(V[corners, 0]))])
    x0, x1 = float(V[right, 0]), float(V[left, 0])

    def at(ids: np.ndarray, share: float) -> int:
        ids = np.asarray(ids, np.int64)
        return int(ids[int(np.argmin(np.abs(V[ids, 0] - (x0 + share * (x1 - x0)))))])

    out["mouth_outer_0"], out["mouth_outer_6"], out["mouth_inner_0"], out["mouth_inner_4"] = right, left, right, left
    for k in range(1, 6):
        out[f"mouth_outer_{k}"] = at(feats["lip_border_upper"], k / 6)
        out[f"mouth_outer_{k + 6}"] = at(feats["lip_border_lower"], 1.0 - k / 6)
    for k in range(1, 4):
        out[f"mouth_inner_{k}"] = at(feats["lip_line_upper"], k / 4)
        out[f"mouth_inner_{k + 4}"] = at(feats["lip_line_lower"], 1.0 - k / 4)
    for k, v in enumerate(feats["nose_bridge"]):
        out[f"nose_{k}"] = int(v)
    for k, v in enumerate(feats["nose_base"]):
        out[f"nose_{k + 4}"] = int(v)
    return out


JUMP = 0.005  # metres: a step in depth this large between neighbouring pixels is an outline (the jaw over the neck)
OUTLINE_PX = 0.25  # the outline is found on a grid this fine, in the picture's pixels (at most OUTLINE_SIZE across)
OUTLINE_SIZE = 900


def head_ids(c: carrier.Carrier) -> np.ndarray:
    """The head's vertices whose outline is the jaw's in a picture: the face and head without the ears, the lids, the lips and
    the mouth (their openings are steps in depth too)."""
    ids = np.union1d(c.regions["head"], c.regions["face"])
    for r in ("ear_l", "ear_r", "eye_l", "eye_r", "eye_socket_l", "eye_socket_r", "lips", "mouth"):
        ids = np.setdiff1d(ids, c.regions[r])
    return ids


def contour(V: np.ndarray, faces: np.ndarray, ids: np.ndarray, pixel_rays, box: tuple[float, float, float, float]
            ) -> tuple[np.ndarray, np.ndarray]:
    """The head's outline in a picture: the whole skin cast through `pixel_rays` over `box`, and every pixel whose first hit is a
    head vertex's triangle (`ids`) and whose neighbour is background or JUMP farther away (the jaw seen over the neck, the
    head's side). Returns its pixels (n, 2) in the picture and, for each, the hit triangle's corner nearest the hit."""
    import open3d as o3d

    x0, y0, x1, y1 = box
    size = int(min(OUTLINE_SIZE, max(64, (x1 - x0) / OUTLINE_PX)))
    gx, gy = np.meshgrid(x0 + (np.arange(size) + 0.5) * (x1 - x0) / size, y0 + (np.arange(size) + 0.5) * (y1 - y0) / size)
    pix = np.stack([gx.ravel(), gy.ravel()], axis=1)
    O, D = pixel_rays(pix)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(V, np.float32)), o3d.core.Tensor(np.asarray(faces, np.uint32)))
    hit = scene.cast_rays(o3d.core.Tensor(np.concatenate([O, D], axis=1).astype(np.float32)))
    t = hit["t_hit"].numpy().astype(np.float64)
    tri = hit["primitive_ids"].numpy().astype(np.int64)
    ok = np.isfinite(t)
    head = np.zeros(len(V), bool)
    head[ids] = True
    mine = np.zeros(len(t), bool)
    mine[ok] = head[faces[tri[ok]]].all(axis=1)
    depth = np.where(ok, t, np.inf).reshape(size, size)
    mine = mine.reshape(size, size)
    edge = np.zeros((size, size), bool)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        other = np.full((size, size), np.inf)
        ys = slice(max(dy, 0), size + min(dy, 0))
        yd = slice(max(-dy, 0), size + min(-dy, 0))
        xs = slice(max(dx, 0), size + min(dx, 0))
        xd = slice(max(-dx, 0), size + min(-dx, 0))
        other[yd, xd] = depth[ys, xs]
        edge |= mine & (other > depth + JUMP)
    k = np.where(edge.ravel())[0]
    if not len(k):
        return np.zeros((0, 2)), np.zeros(0, np.int64)
    P = O[k] + t[k, None] * D[k]
    corners = faces[tri[k]]
    near = corners[np.arange(len(k)), np.argmin(np.linalg.norm(V[corners] - P[:, None], axis=2), axis=1)]
    return pix[k], near


def jaw_pairs(V: np.ndarray, faces: np.ndarray, pixel_rays, box, pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each picture jaw point (n, 2) paired with the nearest pixel of the head's outline (`contour`, of the head in front of
    the ears: the jaw is never the back of the skull): (that pixel's vertex, distances in the picture's pixels)."""
    from scipy.spatial import cKDTree

    c = carrier.load()
    ids = head_ids(c)
    ears = float(V[np.union1d(c.regions["ear_l"], c.regions["ear_r"]), 2].mean())
    q, vid = contour(V, faces, ids[V[ids, 2] > ears], pixel_rays, box)
    if not len(q):
        return np.zeros(0, np.int64), np.full(len(pixels), np.inf)
    d, k = cKDTree(q).query(np.asarray(pixels, np.float64).reshape(-1, 2))
    return vid[k], d


def errors(V: np.ndarray, faces: np.ndarray, pixels: dict[str, np.ndarray], project_fn, pixel_rays,
           ctrl: dict[str, int]) -> dict[str, Any]:
    """The solved face's points against a picture's (`pixels`, the picture's 68 points; `project_fn` world points to the
    picture's pixels, `pixel_rays` its inverse): per point the distance in percent of the picture's eyes' spacing, the jaw's
    against the head's outline (`jaw_pairs`); {points: {name: pct}, groups: {group: {median, worst}}, median, worst: over
    the features, the jaw left out}."""
    scale = 100.0 / max(spacing(pixels), 1e-6)
    out: dict[str, float] = {}
    names = [n for n in ctrl if n in pixels]
    if names:
        q = project_fn(V[[ctrl[n] for n in names]])
        for n, p in zip(names, q):
            out[n] = float(np.linalg.norm(p - pixels[n])) * scale
    jaw = [n for n in NAMES if n.startswith("jaw_") and n in pixels]
    if jaw:
        _, d = jaw_pairs(V, faces, pixel_rays, face_box(pixels), np.array([pixels[n] for n in jaw]))
        out.update({n: float(x) * scale for n, x in zip(jaw, d)})
    groups = {}
    for g in GROUPS:
        vals = [v for n, v in out.items() if group(n) == g]
        if vals:
            groups[g] = {"median": float(np.median(vals)), "worst": float(np.max(vals))}
    allv = [v for n, v in out.items() if group(n) != "jaw"]  # the features: a jaw under hair is the hair's edge, only reported
    return {"points": out, "groups": groups, "median": float(np.median(allv)) if allv else None,
            "worst": float(np.max(allv)) if allv else None}


def portrait_camera(V: np.ndarray, points: dict[str, np.ndarray], width: int, height: int) -> dict | None:
    """The portrait's camera fitted to the solved skin's features (paint_portrait.fit), or None when it cannot be placed."""
    from anatomy.grow import paint_portrait

    try:
        got = paint_portrait.fit(paint_portrait.image_features(points), paint_portrait.skin_features(V, carrier.features()),
                                 width, height)
    except ValueError:
        return None
    return got


# ---------------------------------------------------------------------------------------------------------------- pictures


def render(parts: list[tuple[np.ndarray, np.ndarray, tuple[float, float, float]]], pixel_rays, box: tuple[float, float, float, float],
           size: int) -> np.ndarray:
    """Clay shading of meshes [(V, F, colour)] seen through a camera: `pixel_rays(pixels (n, 2)) -> (origins, directions)`
    over the picture's `box` (x0, y0, x1, y1 in its pixels) at `size` x `size` (uint8 RGB)."""
    import open3d as o3d

    x0, y0, x1, y1 = box
    gx, gy = np.meshgrid(x0 + (np.arange(size) + 0.5) * (x1 - x0) / size, y0 + (np.arange(size) + 0.5) * (y1 - y0) / size)
    O, D = pixel_rays(np.stack([gx.ravel(), gy.ravel()], axis=1))
    rays_ = np.concatenate([O, D], axis=1).astype(np.float32)
    best = np.full(len(D), np.inf)
    rgb = np.tile(np.array([0.93, 0.93, 0.94]), (len(D), 1))
    key = -D[len(D) // 2] + np.array([0.0, 0.6, 0.0]) - 0.4 * np.array([1.0, 0.0, 0.0])
    key /= np.linalg.norm(key)
    for V, F, colour in parts:
        if not len(F):
            continue
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.core.Tensor(np.asarray(V, np.float32)), o3d.core.Tensor(np.asarray(F, np.uint32)))
        hit = scene.cast_rays(o3d.core.Tensor(rays_))
        t = hit["t_hit"].numpy().astype(np.float64)
        n = hit["primitive_normals"].numpy().astype(np.float64)
        near = np.isfinite(t) & (t < best)
        best[near] = t[near]
        facing = np.einsum("ij,ij->i", n, -D)
        n = np.where(facing[:, None] < 0, -n, n)
        light = 0.25 + 0.6 * np.clip(n @ key, 0, 1) + 0.2 * np.clip(np.einsum("ij,ij->i", n, -D), 0, 1)
        shade = np.clip(np.asarray(colour)[None] * light[:, None], 0, 1)
        shade[facing < 0] = np.array([0.45, 0.05, 0.4])
        rgb[near] = shade[near]
    return (rgb.reshape(size, size, 3) * 255).astype(np.uint8)


def crop(picture: np.ndarray, box: tuple[float, float, float, float], size: int) -> np.ndarray:
    """The picture's `box` resampled to `size` x `size` (bilinear; uint8 RGB)."""
    from anatomy.grow.paint_views import bilinear

    x0, y0, x1, y1 = box
    gx, gy = np.meshgrid(x0 + (np.arange(size) + 0.5) * (x1 - x0) / size, y0 + (np.arange(size) + 0.5) * (y1 - y0) / size)
    img = picture.astype(np.float32) / (255.0 if picture.dtype == np.uint8 else 1.0)
    out = bilinear(img[..., :3], np.stack([gx.ravel(), gy.ravel()], axis=1)).reshape(size, size, 3)
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def face_box(pixels: dict[str, np.ndarray], above: float = 0.9, margin: float = 0.25) -> tuple[float, float, float, float]:
    """A square box about the face's points in a picture: the points' extent, the forehead `above` (a share of the face's
    height) over the brows, `margin` of the size around."""
    P = np.array(list(pixels.values()))
    x0, y0 = P.min(axis=0)
    x1, y1 = P.max(axis=0)
    y0 -= above * 0.5 * (y1 - y0)
    side = max(x1 - x0, y1 - y0) * (1.0 + 2.0 * margin)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    return cx - 0.5 * side, cy - 0.5 * side, cx + 0.5 * side, cy + 0.5 * side


def mark(image: np.ndarray, box, pixels: dict[str, np.ndarray], colour: tuple[int, int, int], radius: int = 2,
         lines: dict[str, np.ndarray] | None = None) -> np.ndarray:
    """Dots for picture points (in the picture's pixels) drawn on a tile of `box`; with `lines`, a line from each dot to its
    other point (the error)."""
    from PIL import Image, ImageDraw

    size = image.shape[0]
    x0, y0, x1, y1 = box
    k = size / (x1 - x0)
    im = Image.fromarray(image)
    d = ImageDraw.Draw(im)
    for name, p in pixels.items():
        u, v = (p[0] - x0) * k, (p[1] - y0) * k
        if lines is not None and name in lines:
            q = lines[name]
            d.line([(u, v), ((q[0] - x0) * k, (q[1] - y0) * k)], fill=(250, 200, 0), width=1)
        d.ellipse([u - radius, v - radius, u + radius, v + radius], fill=colour)
    return np.asarray(im)


def comparison(V: np.ndarray, faces: np.ndarray, mold: tuple[np.ndarray, np.ndarray] | None, face: dict,
               front_picture: np.ndarray | None, portrait: tuple[np.ndarray, dict[str, np.ndarray], dict] | None,
               size: int = 360) -> tuple[list[tuple[str, np.ndarray]], dict[str, Any]]:
    """The measuring stick's tiles: the front view picture's face beside the sculpt and the solved skin drawn through the same
    camera and alignment; with `portrait` (picture, its 68 points, its fitted camera) the portrait beside the skin through
    that camera. The picture's 68 points are drawn green on every tile, the skin's own points red with a yellow line to the
    picture's, the skin's outline (`contour`) blue. Returns [(title, tile)] and {front: errors, portrait: errors}."""
    numbers: dict[str, Any] = {}
    tiles: list[tuple[str, np.ndarray]] = []
    ctrl = controls(V)
    pixels, _ = picture_points(face)
    front = {k: np.asarray(v, np.float64) for k, v in (face.get("pixels") or {}).items()}
    fn = lambda P: project(face, P)  # noqa: E731
    ray_fn = lambda px: rays(face, px)  # noqa: E731
    if front:
        numbers["front"] = errors(V, faces, front, fn, ray_fn, ctrl)
        box = face_box(front)
        mine = {n: fn(V[[v]])[0] for n, v in ctrl.items()}
        if front_picture is not None:
            tiles.append(("front view (picture)", mark(crop(front_picture, box, size), box, front, (0, 170, 0))))
        if mold is not None:
            tiles.append(("sculpt, front view's camera", mark(render([(mold[0], mold[1], (0.8, 0.77, 0.72))], ray_fn, box, size),
                                                             box, front, (0, 170, 0))))
        skin = render([(V, faces, (0.82, 0.78, 0.74))], ray_fn, box, size)
        edge = contour(V, faces, head_ids(carrier.load()), ray_fn, box)[0]
        skin = mark(skin, box, {str(k): p for k, p in enumerate(edge)}, (40, 90, 230), radius=1)
        skin = mark(skin, box, front, (0, 170, 0))
        tiles.append(("skin, front view's camera", mark(skin, box, {n: p for n, p in mine.items() if n in front}, (220, 0, 0),
                                                         lines={n: front[n] for n in mine if n in front})))
    if portrait is not None:
        picture, points, camera = portrait
        pfn = lambda P: cam.project(camera, P)[0]  # noqa: E731
        pray_fn = lambda px: rays({"camera": camera, "alignment": {"dx": 0.0, "dy": 0.0, "scale": 1.0}}, px)  # noqa: E731
        numbers["portrait"] = errors(V, faces, points, pfn, pray_fn, ctrl)
        box = face_box(points)
        mine = {n: pfn(V[[v]])[0] for n, v in ctrl.items()}
        tiles.append(("portrait (picture)", mark(crop(picture, box, size), box, points, (0, 170, 0), radius=3)))
        skin = render([(V, faces, (0.82, 0.78, 0.74))], pray_fn, box, size)
        edge = contour(V, faces, head_ids(carrier.load()), pray_fn, box)[0]
        skin = mark(skin, box, {str(k): p for k, p in enumerate(edge)}, (40, 90, 230), radius=1)
        skin = mark(skin, box, points, (0, 170, 0), radius=3)
        tiles.append(("skin, portrait's fitted camera", mark(skin, box, {n: p for n, p in mine.items() if n in points}, (220, 0, 0),
                                                              radius=3, lines={n: points[n] for n in mine if n in points})))
    return tiles, numbers


# ---------------------------------------------------------------------------------------------------------------- targets

POINT_WEIGHT = 20.0  # how hard a face point (a corner, the nose's points, a brow point) holds its picture's place (x, y)
CURVE_WEIGHT = 6.0  # ... each vertex of a lid's rim, a lip's line and border
CAST_SLACK = 0.04  # metres: a nose point's ray meets the mold within this of the carrier's depth there, else it is hidden (a
# goblin's nose stands centimetres off a human one; farther is the hair or the cheek behind)


def mirror_name(name: str) -> str:
    """The iBUG point's mirror image across the face's middle (a middle point is its own)."""
    kind, k = name.rsplit("_", 1)
    k = int(k)
    if kind == "jaw":
        return f"jaw_{16 - k}"
    if kind.endswith("brow"):
        return f"{'left' if kind.startswith('right') else 'right'}_brow_{4 - k}"
    if kind.endswith("eye"):
        return f"{'left' if kind.startswith('right') else 'right'}_eye_{3 - k if k <= 3 else 9 - k}"
    if kind == "nose":
        return f"nose_{12 - k}" if k >= 4 else name
    if kind == "mouth_outer":
        return f"mouth_outer_{(6 - k) % 12}"
    return f"mouth_inner_{(4 - k) % 8}"


def layout(face: dict, symmetric: bool, chin: np.ndarray | None = None) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """The points the face is solved to, in the front view's pixels (`picture_points`), made mirror images of each other about
    the face's middle (the character frame's x = 0 seen through the camera at the nose's depth) when `symmetric`."""
    pixels, info = picture_points(face, chin)
    if not symmetric or not pixels:
        return pixels, info
    ys = np.array([p[1] for p in pixels.values()])
    z = float(np.median([p[2] for p in (face.get("points") or {}).values()])) if face.get("points") else 0.0
    probe = project(face, np.array([[0.0, 0.0, z], [0.0, 1.0, z]]))
    # the middle line through the picture (nearly vertical): x at each point's row
    slope = (probe[1, 0] - probe[0, 0]) / (probe[1, 1] - probe[0, 1])

    def mid(y: float) -> float:
        return float(probe[0, 0] + slope * (y - probe[0, 1]))

    out = {}
    for name, p in pixels.items():
        q = pixels.get(mirror_name(name))
        if q is None:
            out[name] = p
            continue
        flipped = np.array([2.0 * mid(q[1]) - q[0], q[1]])
        out[name] = 0.5 * (p + flipped)
    info["middlePx"] = mid(float(np.median(ys)))
    return out, info


def _x_share(V: np.ndarray, ids: np.ndarray, a: int, b: int) -> np.ndarray:
    return (V[ids, 0] - V[a, 0]) / (V[b, 0] - V[a, 0]) if abs(V[b, 0] - V[a, 0]) > 1e-9 else np.zeros(len(ids))


def _along(points: list[np.ndarray], share: np.ndarray, smooth: bool = False) -> np.ndarray:
    """Points on a picture outline running from its first point to its last across x, at x-shares (clamped to 0..1): the
    polyline through the points, or with `smooth` the parabola through its ends nearest the points between (a lid's arc is
    round, never a hexagon's corner)."""
    P = np.array(points)
    x = P[0, 0] + np.clip(share, 0.0, 1.0) * (P[-1, 0] - P[0, 0])
    if smooth and len(P) >= 3 and np.ptp(P[:, 0]) > 1e-9:
        # y = line through the ends + c (x - x0)(x - x1), c fitted to the middle points
        line = lambda q: P[0, 1] + (q - P[0, 0]) * (P[-1, 1] - P[0, 1]) / (P[-1, 0] - P[0, 0])  # noqa: E731
        bump = (P[1:-1, 0] - P[0, 0]) * (P[1:-1, 0] - P[-1, 0])
        c = float(np.dot(bump, P[1:-1, 1] - line(P[1:-1, 0])) / max(float(np.dot(bump, bump)), 1e-12))
        return np.stack([x, line(x) + c * (x - P[0, 0]) * (x - P[-1, 0])], axis=1)
    order = np.argsort(P[:, 0])
    return np.stack([x, np.interp(x, P[order, 0], P[order, 1])], axis=1)


def pairs(prior: np.ndarray, pixels: dict[str, np.ndarray], symmetric: bool = True) -> list[tuple[int, np.ndarray, float]]:
    """(carrier vertex, picture pixel, weight) for every face point and every vertex of the face's curves: each lid's rim along
    the eye's outline (a parabola through the corners nearest the upper lid's points 1 and 2 or the lower's 5 and 4, by the
    share across from corner to corner), the lip line and the mouth's corners on the fitted mouth (`lip_line_pairs`: the 68
    points' lip outlines are not held one by one), and the points themselves (`controls`)."""
    feats = carrier.features()
    ctrl = controls(prior)
    on_curves = {f"{s}_eye_{k}" for s in ("left", "right") for k in (1, 2, 4, 5)} | {f"mouth_inner_{k}" for k in range(8)} \
        | {f"mouth_outer_{k}" for k in range(12)}
    out: list[tuple[int, np.ndarray, float]] = [(v, pixels[n], POINT_WEIGHT) for n, v in ctrl.items()
                                                if n in pixels and n not in on_curves]

    def curve(ids: np.ndarray, a: int, b: int, names: list[str], smooth: bool = False, weight: float = CURVE_WEIGHT) -> None:
        if not all(n in pixels for n in names):
            return
        ids = np.asarray([v for v in ids if v not in (a, b)], np.int64)
        for v, p in zip(ids, _along([pixels[n] for n in names], _x_share(prior, ids, a, b), smooth)):
            out.append((int(v), p, weight))

    for side, label in (("R", "right"), ("L", "left")):
        rim = np.asarray(feats[f"eye_opening_{side}"], np.int64)
        a, b = ctrl[f"{label}_eye_0"], ctrl[f"{label}_eye_3"]
        mid_y = 0.5 * (prior[a, 1] + prior[b, 1])
        curve(rim[prior[rim, 1] > mid_y], a, b, [f"{label}_eye_{k}" for k in (0, 1, 2, 3)], smooth=True)
        curve(rim[prior[rim, 1] <= mid_y], a, b, [f"{label}_eye_{k}" for k in (0, 5, 4, 3)], smooth=True)
    out += lip_line_pairs(prior, pixels, symmetric)
    return out


def warp_pairs(prior: np.ndarray, held: list[tuple[int, np.ndarray, float]]) -> list[tuple[int, np.ndarray, float]]:
    """The pairs the warp moves the carrier by: all but the lids (rims and corners), the lips and the nose, which the warp
    would fold (a lid's crease, a lip's roll and the nose's wings double back on themselves); the solve's rows, `shape_lips`
    (the mouth, placed as one piece) and `nose_targets` take those."""
    feats = carrier.features()
    ctrl = controls(prior)
    skip = set(np.concatenate([feats["eye_opening_L"], feats["eye_opening_R"], carrier.load().regions["lips"]]).tolist())
    skip |= {v for n, v in ctrl.items() if "_eye_" in n or n.startswith("nose_")}
    return [h for h in held if h[0] not in skip]


def eye_boxes(face: dict, pixels: dict[str, np.ndarray], prior: np.ndarray) -> dict[str, dict[str, Any]]:
    """Each eye's opening as the picture outlines it, in metres at the carrier's eye depth: {L|R: {centre (x, y, z), width (the
    corners' distance), height (the lids' mean distance at the outline's middle points)}}."""
    feats = carrier.features()
    out = {}
    for side, label in (("R", "right"), ("L", "left")):
        names = [f"{label}_eye_{k}" for k in range(6)]
        if not all(n in pixels for n in names):
            continue
        z = float(prior[feats[f"eye_opening_{side}"], 2].mean())
        P = at_depth(face, np.array([pixels[n] for n in names]), np.full(6, z))
        out[side] = {"centre": 0.5 * (P[0] + P[3]), "width": float(np.linalg.norm(P[0] - P[3])),
                     "height": float(0.5 * (np.linalg.norm(P[1] - P[5]) + np.linalg.norm(P[2] - P[4])))}
    return out


EYE_SCALE = (0.6, 2.5)  # the carrier's eye is scaled across (and up and down) at most this much
EYE_REACH = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0)  # how far toward the picture's opening an eye is seated: the first that turns
# nothing over and passes nothing through the skin about it (a carrier lid stretched past what its triangles can take folds)
LID_SHARE = 0.99  # the most a lid vertex is held (only the rim and the socket are held fully)
LID_HOLD = 0.15  # eye widths from the lids' rim within which the carrier's lids are held as seated ...
LID_FADE = 0.45  # ... fading to nothing by this far (the lid's outer part, where a sculpt's brow and cheek take over)
BROW_ROOM = 0.5  # an eye opened past its picture's lids rises at most this share of the way to its brow
EYE_DEPTH = 0.015  # metres the seated eye moves in depth at most
EYE_MARGIN = 0.25  # the sculpt is not followed inside the opening grown by this share of its size about its middle (its eye)
EYE_NEAR = 0.04  # metres about the eye's middle where that is looked for


def _opening_points(face: dict, pixels: dict[str, np.ndarray], label: str, z: float) -> np.ndarray | None:
    names = [f"{label}_eye_{k}" for k in range(6)]
    if not all(n in pixels for n in names):
        return None
    return at_depth(face, np.array([pixels[n] for n in names]), np.full(6, z))


def eye_faces(face: dict, pixels: dict[str, np.ndarray], mold, prior: np.ndarray) -> np.ndarray:
    """Per mold face, whether it is the sculpt's eye (no surface to follow: a sculpt has no eyeball and no opening, its eye is
    a blob, a hole or a ring): its middle seen in the front view inside the picture's opening grown by EYE_MARGIN about its
    middle, within EYE_NEAR of the eye."""
    from scipy.spatial import Delaunay

    feats = carrier.features()
    out = np.zeros(len(mold.F), bool)
    centres = mold.V[mold.F].mean(axis=1)
    for side, label in (("R", "right"), ("L", "left")):
        names = [f"{label}_eye_{k}" for k in range(6)]
        if not all(n in pixels for n in names):
            continue
        P = np.array([pixels[n] for n in names])
        grown = P.mean(axis=0) + (1.0 + EYE_MARGIN) * (P - P.mean(axis=0))
        middle = prior[np.asarray(feats[f"eye_opening_{side}"], np.int64)].mean(axis=0)
        near = np.where(np.linalg.norm(centres - middle, axis=1) < EYE_NEAR)[0]
        if not len(near):
            continue
        out[near[Delaunay(grown).find_simplex(project(face, centres[near])) >= 0]] = True
    return out


def seat_eyes(prior: np.ndarray, face: dict, pixels: dict[str, np.ndarray], mold=None, symmetric: bool = True,
              reach: float = 1.0) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray], np.ndarray, dict[str, Any]]:
    """The carrier's eyes seated in the picture's openings, each as one piece (its lids, the socket behind them and the
    eyeball): turned and scaled in the picture's plane so its corners land on the picture's (the outline `pixels` has: the
    measured opening, `eye_opening`), each lid scaled up and down to the picture's at the lids' points (an opening at least
    EYE_OPEN_MIN of its width), in depth by the mean of the two (so the lids wrap a ball of the opening's size, as the
    carrier's wrap its own), and moved in depth onto the sculpt's socket (the lids' margins where the sculpt has its lids:
    the sculpt's surface through their places, the median; with `symmetric` both eyes take the mean). The rim lies
    on a ball of its size (`eyes.seat_on_rim`'s rule: as the rim's size across, never smaller than its farthest point needs)
    as far in front of its middle as the carrier's rim is on its own ball; the socket's walls go across as the rim does and in
    depth with the ball; each lid vertex moves as its nearest rim vertex does (the margin keeps its thickness and roll),
    fully within LID_HOLD eye widths of the rim, fading to none at LID_FADE (the outer lid is the sculpt's brow and cheek).
    With `reach` under 1 the opening is taken only that share of the way from the carrier's size to the picture's (its
    place and turn are the picture's). Returns the vertices (every id at its full move), (ids, shares: how far toward that each is taken and held), the ids
    placed fully (the warp's firm targets: the warp carries the face to them, and the shares then blend the outer lids from
    the warp's place to theirs) and per side {across, up, down, ball, turnDeg, depthMm}.
    """
    from scipy.spatial import cKDTree

    from anatomy.grow.keypoints import EYE_OPEN_MIN

    c = carrier.load()
    feats = carrier.features()
    out = prior.copy()
    ctrl = controls(prior)
    ids_all, shares_all, firm_all, info, sides = [], [], [], {}, {}
    eye = eye_faces(face, pixels, mold, prior) if mold is not None else None
    for side, label in (("R", "right"), ("L", "left")):
        rim = np.asarray(feats[f"eye_opening_{side}"], np.int64)
        P = _opening_points(face, pixels, label, float(prior[rim, 2].mean()))
        if P is None:
            continue
        s = side.lower()
        zone = np.asarray(c.regions[f"eye_{s}"], np.int64)
        inner = np.asarray(c.regions.get(f"eyeball_{s}", np.zeros(0, np.int64)), np.int64)
        a0, b0 = prior[ctrl[f"{label}_eye_0"]], prior[ctrl[f"{label}_eye_3"]]
        m0, m1 = 0.5 * (a0 + b0), 0.5 * (P[0] + P[3])
        th0 = float(np.arctan2(b0[1] - a0[1], b0[0] - a0[0]))
        th1 = float(np.arctan2(P[3, 1] - P[0, 1], P[3, 0] - P[0, 0]))

        def level(rel: np.ndarray, th: float) -> np.ndarray:  # x, y about the corners' line
            cs, sn = np.cos(-th), np.sin(-th)
            return np.stack([cs * rel[:, 0] - sn * rel[:, 1], sn * rel[:, 0] + cs * rel[:, 1]], axis=1)

        w0 = float(np.linalg.norm((b0 - a0)[:2]))
        w1 = float(np.linalg.norm((P[3] - P[0])[:2]))
        lid0 = level(prior[[ctrl[f"{label}_eye_{k}"] for k in (1, 2, 4, 5)]] - m0, th0)[:, 1]
        lid1 = level(P[[1, 2, 4, 5]] - m1, th1)[:, 1]
        up0, down0 = max(float(lid0[:2].mean()), 1e-4), max(float(-lid0[2:].mean()), 1e-4)
        up1, down1 = max(float(lid1[:2].mean()), 0.0), max(float(-lid1[2:].mean()), 0.0)
        if up1 + down1 < EYE_OPEN_MIN * w1:  # an eye drawn nearly shut still opens (the blink is the rig's): the upper lid
            # takes two thirds, but never more than BROW_ROOM of the way to the brow's points above it (a heavy brow stays)
            grow = EYE_OPEN_MIN * w1 - (up1 + down1)
            brow = [n for n in (f"{label}_brow_{k}" for k in range(5)) if n in pixels]
            room = np.inf
            if brow:
                B = at_depth(face, np.array([pixels[n] for n in brow]), np.full(len(brow), float(prior[rim, 2].mean())))
                room = max(BROW_ROOM * float(level(B - m1, th1)[:, 1].min()) - up1, 0.0)
            rise = min(2.0 * grow / 3.0, room)
            up1, down1 = up1 + rise, down1 + grow - rise
        sx, su, sd = (1.0 + reach * (float(np.clip(k, *EYE_SCALE)) - 1.0) for k in (w1 / max(w0, 1e-4), up1 / up0, down1 / down0))
        cs, sn = np.cos(th1), np.sin(th1)

        def across(points: np.ndarray) -> np.ndarray:  # the carrier's picture-plane places taken to the picture's opening
            rel = level(points[:, :2] - m0[:2], th0)
            rel[:, 0] *= sx
            rel[:, 1] *= np.where(rel[:, 1] > 0, su, sd)
            return np.stack([m1[0] + cs * rel[:, 0] - sn * rel[:, 1], m1[1] + sn * rel[:, 0] + cs * rel[:, 1]], axis=1)

        # the ball the lids wrap: the carrier's, scaled as its rim's size across (as the rig seats its eye: eyes.seat_on_rim)
        socket = np.asarray(c.regions[f"eye_socket_{s}"], np.int64)
        ball = prior[inner] if len(inner) else prior[socket]
        cb = ball.mean(axis=0)
        rb = float(np.linalg.norm(ball - cb, axis=1).mean())
        rim_xy = across(prior[rim])
        k0 = float(np.sqrt(np.mean(np.sum((prior[rim, :2] - prior[rim, :2].mean(axis=0)) ** 2, axis=1))))
        k1 = float(np.sqrt(np.mean(np.sum((rim_xy - rim_xy.mean(axis=0)) ** 2, axis=1))))
        cb1 = np.array([*across(cb[None])[0], cb[2]])
        # ... and never smaller than its farthest rim point needs, as far inside its outline as the carrier's is in its own
        reach0 = float(np.linalg.norm(prior[rim, :2] - cb[:2], axis=1).max())
        reach1 = float(np.linalg.norm(rim_xy - cb1[:2], axis=1).max())
        sb = max(k1 / max(k0, 1e-6), reach1 / max(reach0, 1e-6))

        def front(xy: np.ndarray, centre: np.ndarray, r: float) -> np.ndarray:
            return np.sqrt(np.maximum(r * r - np.sum((xy - centre[:2]) ** 2, axis=1), 0.0))

        # the rim as far in front of the ball's middle, for its place across, as the carrier's is on its own ball
        lean = (prior[rim, 2] - cb[2]) / np.maximum(front(prior[rim, :2], cb, rb), 0.2 * rb)
        rim_new = np.concatenate([rim_xy, (cb1[2] + lean * np.maximum(front(rim_xy, cb1, sb * rb), 0.2 * sb * rb))[:, None]], axis=1)
        move = rim_new - prior[rim]
        lids = np.setdiff1d(zone, np.concatenate([socket, rim]))
        d, near = cKDTree(prior[rim]).query(prior[lids])
        t = np.clip((d - LID_HOLD * w0) / ((LID_FADE - LID_HOLD) * w0), 0.0, 1.0)
        fade = 1.0 - t * t * (3.0 - 2.0 * t)
        # the lids move as their nearest rim vertex does (they keep their own thickness and roll), fading out; the socket
        # and the ball inside go with the ball
        inside = np.concatenate([socket, inner])
        ids = np.concatenate([rim, lids, inside])
        # held fully (1) are the rim and what is inside it, the opening's shape; the lids by their share under that (LID_SHARE
        # at most), so the sculpt about the eye (a brow, the nose's bridge) is not pinned to the seat through them
        share = np.concatenate([np.ones(len(rim)), LID_SHARE * fade, np.ones(len(inside))])
        # the socket's walls are taken across as the rim is (so the rim's band onto them never turns over), in depth with
        # the ball; the carrier's ball itself as a ball (the rig makes its own)
        walls = np.concatenate([across(prior[socket]), (cb1[2] + sb * (prior[socket, 2] - cb[2]))[:, None]], axis=1)
        new = np.concatenate([rim_new, prior[lids] + move[near], walls, cb1 + sb * (prior[inner] - cb)])
        # in depth onto the sculpt's own socket: the lids' margins (within LID_HOLD of the rim, in front of it) where the
        # sculpt has its lids about its eye (its surface there, seen from the front through their places, the median)
        dz = 0.0
        margin = (fade >= 1.0) & (prior[lids, 2] >= prior[rim[near], 2])
        if mold is not None and margin.sum() >= 5:
            import open3d as o3d

            seen = prior[lids[margin]] + move[near[margin]]
            O = seen + np.array([0.0, 0.0, 0.1])
            hit = mold.scene.cast_rays(o3d.core.Tensor(np.concatenate([O, np.tile([0.0, 0.0, -1.0], (len(O), 1))], axis=1)
                                                       .astype(np.float32)))
            th_ = hit["t_hit"].numpy().astype(np.float64)
            f = hit["primitive_ids"].numpy().astype(np.int64)
            ok = np.isfinite(th_)
            ok[ok] &= ~mold.hair[f[ok]]
            gap = (O[:, 2] - np.where(ok, th_, 0.0)) - seen[:, 2]
            ok &= np.abs(gap) < 2.0 * EYE_DEPTH
            if ok.sum() >= 5:
                dz = float(np.clip(np.median(gap[ok]), -EYE_DEPTH, EYE_DEPTH))
        # the rim, the lids' margins about it (within LID_HOLD: they keep their thickness and roll) and what is inside are
        # placed; the outer lids are carried to them by the warp's smooth field (`warp`, these its firm targets): an outer
        # lid moved with its rim folds where it gives way to the face
        pick = np.isin(ids, np.concatenate([rim, lids[fade >= 1.0], inside]))
        sides[side] = (ids, share, new, pick, dz)
        info[side] = {"across": sx, "up": su, "down": sd, "ball": sb, "turnDeg": float(np.degrees(th1 - th0)), "depthMm": dz * 1000.0}
    if symmetric and len(sides) == 2:  # one sculpt's two sockets differ by its noise: both eyes take their mean depth
        mean = float(np.mean([v[4] for v in sides.values()]))
        sides = {k: (*v[:4], mean) for k, v in sides.items()}
        for k in info:
            info[k]["depthMm"] = mean * 1000.0
    for ids, share, new, pick, dz in sides.values():
        out[ids] = new + np.array([0.0, 0.0, dz])
        firm_all.append(ids[pick])
        ids_all.append(ids)
        shares_all.append(share)
    if not ids_all:
        return out, (np.zeros(0, np.int64), np.zeros(0)), np.zeros(0, np.int64), info
    return out, (np.concatenate(ids_all), np.concatenate(shares_all)), np.concatenate(firm_all), info


SEEN_IN = 0.15  # the eye is looked at through the lids' rim this share of the way in toward the opening's middle ...
SEEN_BACK = 0.004  # ... from this far behind the rim (metres), along the gaze


def eyes_seen(V: np.ndarray, faces: np.ndarray, gaze=(0.0, 0.0, 1.0)) -> dict[str, float]:
    """Per eye ({L, R}), the share of its lids' rim through which the eye can be seen: from each rim vertex moved SEEN_IN of the
    way toward the opening's middle and SEEN_BACK behind it, a ray along the gaze that leaves the head without meeting the
    skin (the socket behind the eye aside). Lids closed in front of the eye, or folded over the rim, meet the ray; a rim
    the eye shows through does not."""
    import open3d as o3d

    c = carrier.load()
    feats = carrier.features()
    g = np.asarray(gaze, np.float64)
    socket = np.zeros(len(V), bool)
    socket[np.union1d(c.regions["eye_socket_l"], c.regions["eye_socket_r"])] = True
    F = np.asarray(faces, np.int64)
    F = F[~socket[F].all(axis=1)]
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(V, np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    out = {}
    for side in ("L", "R"):
        rim = np.asarray(feats[f"eye_opening_{side}"], np.int64)
        R = V[rim]
        middle = R.mean(axis=0)
        across = (middle - R) - np.outer((middle - R) @ g, g)
        O = R + SEEN_IN * across - SEEN_BACK * g
        t = scene.cast_rays(o3d.core.Tensor(np.concatenate([O, np.tile(g, (len(O), 1))], axis=1).astype(np.float32)))["t_hit"].numpy()
        out[side] = float(np.mean(~np.isfinite(t)))
    return out


SHELF_UP = 0.5  # a lower lid's face whose normal rises more than this (cos 60 degrees) faces the light as a shelf ...
SHELF_NEAR = 0.006  # ... looked for within this of the lower rim (metres)


def lid_shelf(V: np.ndarray, faces: np.ndarray) -> dict[str, float]:
    """Per eye ({L, R}), the lower lid's shelf: the mean width (metres) of the band of lower-lid skin within SHELF_NEAR of the
    lower rim that faces up (its normal rising more than SHELF_UP), the band the light catches as a pale line under the eye
    (its area over the lower rim's length)."""
    from scipy.spatial import cKDTree

    feats = carrier.features()
    c = carrier.load()
    F = np.asarray(faces, np.int64)
    out = {}
    for side in ("L", "R"):
        rim = np.asarray(feats[f"eye_opening_{side}"], np.int64)
        lids = np.zeros(len(V), bool)
        lids[np.setdiff1d(c.regions[f"eye_{side.lower()}"], c.regions[f"eye_socket_{side.lower()}"])] = True
        middle = V[rim].mean(axis=0)
        lower = rim[V[rim, 1] < middle[1]]
        lower = lower[np.argsort(V[lower, 0])]
        length = float(np.linalg.norm(np.diff(V[lower], axis=0), axis=1).sum())
        mine = F[lids[F].all(axis=1)]
        a, b, cc = V[mine[:, 0]], V[mine[:, 1]], V[mine[:, 2]]
        n = np.cross(b - a, cc - a)
        area = 0.5 * np.linalg.norm(n, axis=1)
        n /= np.maximum(2.0 * area[:, None], 1e-30)
        centre = (a + b + cc) / 3.0
        d, _ = cKDTree(V[lower]).query(centre)
        band = (d < SHELF_NEAR) & (centre[:, 1] < middle[1]) & (n[:, 1] > SHELF_UP)
        out[side] = float(area[band].sum() / max(length, 1e-6))
    return out


FIT_FAR = 0.003  # metres: a point of a part this far off the other surface (either way) is off it
FIT_HAIR = 0.01  # metres: the sculpt within this of its hair is the hair's edge (a fringe, a strand's root), never measured
FIT_REACH = 0.03  # metres: a sculpt point farther than this from the skin belongs to no part of it (an ear's blade beyond)
FIT_SAMPLES = 120_000
FIT_PARTS = ("brow", "nose", "cheeks", "jaw", "outline")  # the parts the sculpt decides (gated); "lids" and "lips" are reported


def face_parts(P: np.ndarray) -> dict[str, np.ndarray]:
    """The head's parts on the carrier's vertices `P` (the solve's start, where the features are): the face's bare skin cut by
    the features' levels into the brow (from the lids' top up one eye width), the nose (`carrier.features` nose), the
    cheeks (from the mouth to the lids' top, beside the nose), the jaw and chin (under the mouth); the lids and the lips
    (their outer skin); the head's outline (the head without the face, the scalp, the ears and the openings: the forehead
    above the brow, the temples, the sides) and the cranium (the scalp)."""
    c = carrier.load()
    feats = carrier.features()
    R = c.regions
    openings = np.concatenate([R[k] for k in ("lips", "mouth", "eye_l", "eye_r", "eye_socket_l", "eye_socket_r")])
    bare = np.setdiff1d(R["face"], openings)
    rims = np.concatenate([feats["eye_opening_L"], feats["eye_opening_R"]])
    width = 0.5 * (float(np.ptp(P[feats["eye_opening_L"], 0])) + float(np.ptp(P[feats["eye_opening_R"], 0])))
    top = float(P[rims, 1].max())
    mouth = float(P[np.asarray(feats["mouth"], np.int64), 1].mean())
    nose = np.intersect1d(np.asarray(feats["nose"], np.int64), bare)
    y = P[bare, 1]
    lids = np.setdiff1d(np.union1d(R["eye_l"], R["eye_r"]), np.union1d(R["eye_socket_l"], R["eye_socket_r"]))
    outline = np.setdiff1d(R["head"], np.concatenate([R["face"], R["scalp"], R["ear_l"], R["ear_r"], openings]))
    return {"brow": np.setdiff1d(bare[(y >= top) & (y < top + width)], nose), "nose": nose,
            "cheeks": np.setdiff1d(bare[(y >= mouth) & (y < top)], nose), "jaw": bare[y < mouth],
            "lids": lids, "lips": np.setdiff1d(R["lips"], R["mouth"]), "outline": outline, "cranium": R["scalp"]}


def surface_fit(V: np.ndarray, faces: np.ndarray, mold, P: np.ndarray, reach: float = FIT_REACH) -> dict[str, dict[str, float]]:
    """The solved head against the sculpt where the sculpt's surface is real, both ways, per part (`face_parts` on `P`):
    the skin's vertices from the sculpt (signed: inside is less) and area samples of the sculpt from the skin (each sample
    the nearest skin vertex's part's), so a form lying between sparse vertices counts. Real: not hair nor within FIT_HAIR of
    it, not the sculpt's eye (`eye_faces`), not a slab (`Mold.thin`), not a ridge. Per part {skinIn, skinOut, moldIn,
    moldOut: the shares more than FIT_FAR off, the skin inside (In) or outside (Out) the sculpt; skinP95, moldP95: the
    95th percentile distance (metres); n: the vertices measured; worst: the largest of the four shares}."""
    import open3d as o3d
    from scipy.spatial import cKDTree

    parts = face_parts(P)
    F = np.asarray(faces, np.int64)
    hair_v = np.zeros(len(mold.V), bool)
    hair_v[mold.F[mold.hair].ravel()] = True
    near_hair = np.zeros(len(mold.F), bool)
    if hair_v.any():
        d, _ = cKDTree(mold.V[hair_v]).query(mold.V[mold.F].mean(axis=1), distance_upper_bound=FIT_HAIR)
        near_hair = np.isfinite(d)
    real = ~mold.hair & ~near_hair & ~mold.eye & ~getattr(mold, "thin", np.zeros(len(mold.F), bool)) & (mold.ridge < 0.5)
    ids = np.unique(np.concatenate(list(parts.values())))
    _, fid = mold.closest(V[ids])
    sd = mold.scene.compute_signed_distance(o3d.core.Tensor(V[ids].astype(np.float32)), nsamples=3).numpy().astype(np.float64)
    skin_d = np.full(len(V), np.nan)
    skin_d[ids[real[fid]]] = sd[real[fid]]
    # the sculpt's real surface about the head, sampled by area, to the skin
    lo = float(P[ids, 1].min()) - 0.01
    pick = np.where(real & (mold.V[mold.F].mean(axis=1)[:, 1] > lo))[0]
    out: dict[str, dict[str, float]] = {}
    owner = np.full(len(V), -1)
    for k, (name, part) in enumerate(parts.items()):
        owner[part] = k
    mold_d, mold_owner = np.zeros(0), np.zeros(0, np.int64)
    if len(pick):
        rng = np.random.default_rng(11)
        area = mold.face_area[pick]
        f = pick[rng.choice(len(pick), size=min(FIT_SAMPLES, len(pick)), p=area / area.sum())]
        r1, r2 = rng.random(len(f)), rng.random(len(f))
        swap = r1 + r2 > 1
        r1[swap], r2[swap] = 1 - r1[swap], 1 - r2[swap]
        tri = mold.V[mold.F[f]]
        S = tri[:, 0] + r1[:, None] * (tri[:, 1] - tri[:, 0]) + r2[:, None] * (tri[:, 2] - tri[:, 0])
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.core.Tensor(np.asarray(V, np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
        hit = scene.compute_closest_points(o3d.core.Tensor(S.astype(np.float32)))
        q = hit["points"].numpy().astype(np.float64)
        corners = F[hit["primitive_ids"].numpy().astype(np.int64)]
        nearest = corners[np.arange(len(S)), np.argmin(np.linalg.norm(V[corners] - q[:, None], axis=2), axis=1)]
        close = np.linalg.norm(S - q, axis=1) < reach
        # the skin inside the sculpt reads less, as the skin's own distance does
        mold_d = -scene.compute_signed_distance(o3d.core.Tensor(S[close].astype(np.float32)), nsamples=3).numpy().astype(np.float64)
        mold_owner = owner[nearest[close]]
    for k, (name, part) in enumerate(parts.items()):
        a = skin_d[part]
        a = a[np.isfinite(a)]
        b = mold_d[mold_owner == k]
        if len(a) < 10 or len(b) < 10:
            continue
        row = {"skinIn": float(np.mean(a < -FIT_FAR)), "skinOut": float(np.mean(a > FIT_FAR)), "moldIn": float(np.mean(b < -FIT_FAR)),
               "moldOut": float(np.mean(b > FIT_FAR)), "skinP95": float(np.percentile(np.abs(a), 95)),
               "moldP95": float(np.percentile(np.abs(b), 95)), "n": int(len(a))}
        row["worst"] = max(row["skinIn"], row["skinOut"], row["moldIn"], row["moldOut"])
        out[name] = row
    return out


def lift(face: dict, mold, prior: np.ndarray, held: list[tuple[int, np.ndarray, float]],
         nose_tip: np.ndarray | None = None) -> dict[int, np.ndarray]:
    """3D targets for the warp: the nose's tip on the mold's (`nose_tip`, landmarks.json's, measured on the mold's profile)
    when given, the nose's other points where their picture rays meet the mold's bare skin within CAST_SLACK of the carrier's
    depth there, else at the carrier's depth; every other pair at the carrier's depth (the lids' and lips' edges lie behind
    or beside the surface a ray meets, a brow's ray grazes the brow ridge or meets the hair)."""
    import open3d as o3d

    if not held:
        return {}
    ctrl = controls(prior)
    cast = {v for n, v in ctrl.items() if n.startswith("nose_")}
    curves = [(v, p) for v, p, _ in held if v not in cast]  # the lids' and lips' edges keep the carrier's depth (they lie
    held = [h for h in held if h[0] in cast]                  # behind or beside the surface a ray meets)
    out: dict[int, np.ndarray] = {}
    if curves:
        cid = np.array([v for v, _ in curves])
        out.update({int(v): t for v, t in zip(cid, at_depth(face, np.array([p for _, p in curves]), prior[cid, 2]))})
    if not held:
        return out
    ids = np.array([v for v, _, _ in held])
    px = np.array([p for _, p, _ in held])
    O, D = rays(face, px)
    hit = mold.scene.cast_rays(o3d.core.Tensor(np.concatenate([O, D], axis=1).astype(np.float32)))
    t = hit["t_hit"].numpy().astype(np.float64)
    f = hit["primitive_ids"].numpy().astype(np.int64)
    fallback = at_depth(face, px, prior[ids, 2])
    for k, v in enumerate(ids):
        p = O[k] + t[k] * D[k] if np.isfinite(t[k]) else None
        ok = p is not None and not mold.hair[f[k]] and abs(p[2] - prior[v, 2]) < CAST_SLACK
        out[int(v)] = p if ok else fallback[k]
    if nose_tip is not None and "nose_3" in ctrl and ctrl["nose_3"] in out:
        out[ctrl["nose_3"]] = np.asarray(nose_tip, np.float64)
    return out


CHIN_BELOW = (0.15, 0.8)  # the sculpt's chin is looked for this many eyes' spacings below the mouth's middle


def mold_chin(face: dict, mold) -> np.ndarray | None:
    """The sculpt's chin in the front view (pixels): the first outline step (`contour` of the mold's bare skin) on the face's
    middle line CHIN_BELOW eyes' spacings below the mouth's middle, the chin seen over the neck; None when hair or nothing
    is there."""
    pixels = {k: np.asarray(v, np.float64) for k, v in (face.get("pixels") or {}).items()}
    mouth = [p for n, p in pixels.items() if n.startswith("mouth_")]
    if not mouth or "right_eye_0" not in pixels or "left_eye_3" not in pixels:
        return None
    centre = np.mean(mouth, axis=0)
    unit = spacing(pixels)
    bare = np.ones(len(mold.V), bool)
    bare[mold.F[mold.hair].ravel()] = False
    box = (centre[0] - 0.5 * unit, centre[1], centre[0] + 0.5 * unit, centre[1] + unit)
    q, _ = contour(mold.V, mold.F, np.where(bare)[0], lambda p: rays(face, p), box)
    near = q[(np.abs(q[:, 0] - centre[0]) < 0.04 * unit) & (q[:, 1] > centre[1] + CHIN_BELOW[0] * unit)
             & (q[:, 1] < centre[1] + CHIN_BELOW[1] * unit)]
    if not len(near):
        return None
    return np.array([centre[0], float(near[:, 1].min())])


WARP_WEIGHT = 3.0  # how hard the warp holds its targets against its smoothness
WARP_EASES = 6  # at most this many rounds easing the targets about a fold the warp made (each by WARP_EASE)
WARP_EASE = 0.3
WARP_FIRM = 100.0  # a firm target (the placed mouth) is held this many times as hard as a point of the pictures


def warp(prior: np.ndarray, targets: dict[int, np.ndarray], weight: float = WARP_WEIGHT, rings: int = 4,
         firm: dict[int, np.ndarray] | None = None) -> tuple[np.ndarray, dict]:
    """The fitted carrier's head moved so the vertices in `targets` land on them before the data solve: a displacement that is
    smooth (least bilaplacian energy over the carrier's mesh) over the head (ears, lids, lips and mouth with it, `rings` rings
    out) and zero past it, the targets held with `weight`; where a triangle turns over, the targets within three rings are
    eased (WARP_EASE, at most WARP_EASES rounds). `firm` targets (the mouth, placed as one piece) are held WARP_FIRM times as
    hard and never eased: the face about them gives way. Returns the warped vertices and {used, meanMoveMm, maxMoveMm, eased,
    folded}."""
    from scipy.sparse.linalg import spsolve
    import scipy.sparse as sp

    from anatomy.grow.skin import adjacency

    c = carrier.load()
    n = len(prior)
    firm = firm or {}
    targets = {**targets, **firm}
    if len(targets) < 6:
        return prior.copy(), {"used": len(targets), "meanMoveMm": 0.0, "maxMoveMm": 0.0, "eased": 0, "folded": 0}
    A = adjacency(n, c.faces.astype(np.int64))
    deg = np.asarray(A.sum(axis=1)).ravel()
    zone = np.zeros(n)
    for r in ("head", "face", "lips", "eye_l", "eye_r", "eye_socket_l", "eye_socket_r", "mouth", "ear_l", "ear_r"):
        zone[c.regions[r]] = 1.0
    for _ in range(rings):
        zone = np.maximum(zone, (A @ zone > 0).astype(np.float64))
    free = np.where(zone > 0)[0]
    index = np.full(n, -1, np.int64)
    index[free] = np.arange(len(free))
    L = (sp.diags(deg) - A).tocsr()
    Q = (L.T @ L).tocsr()[free][:, free]
    ids = np.array([v for v in targets if index[v] >= 0], np.int64)
    held = np.array([v in firm for v in ids], bool)
    w = np.where(held, WARP_FIRM * weight, weight)
    skin = c.faces[np.isin(c.faces, c.regions["skin"]).all(axis=1)].astype(np.int64)
    rounds = 0
    while True:
        S = sp.coo_matrix((w, (index[ids], index[ids])), shape=(len(free), len(free)))
        solve = sp.linalg.factorized((Q + S + 1e-9 * sp.identity(len(free))).tocsc())
        d = np.zeros_like(prior)
        for axis in range(3):
            rhs = np.zeros(len(free))
            np.add.at(rhs, index[ids], w * np.array([targets[v][axis] - prior[v, axis] for v in ids]))
            d[free, axis] = solve(rhs)
        bad = _folded(prior, prior + d, skin)
        if not len(bad) or rounds >= WARP_EASES:
            break
        # a target that folds the skin asks more than the mesh can give there: eased, and solved again
        near = np.zeros(n)
        near[np.unique(skin[bad])] = 1.0
        for _ in range(3):
            near = np.maximum(near, (A @ near > 0).astype(np.float64))
        w = np.where((near[ids] > 0) & ~held, w * WARP_EASE, w)
        rounds += 1
    move = np.linalg.norm(d, axis=1)
    return prior + d, {"used": int(len(ids) - held.sum()), "meanMoveMm": float(move[free].mean() * 1000), "maxMoveMm": float(move.max() * 1000),
                       "eased": rounds, "folded": int(len(bad))}


def _folded(before: np.ndarray, after: np.ndarray, faces: np.ndarray) -> np.ndarray:
    from anatomy.grow.skin import _flipped_faces

    return _flipped_faces(after, before, faces)


def rows(face: dict, held: list[tuple[int, np.ndarray, float]]):
    """The solve's face rows for the vertices `V` of a pass: each held pair as (vertex, target on the picture's ray at the
    vertex's depth, x and y, weight). The jaw's points hold nothing: under hair that hangs beside a face they trace the hair's
    edge, and held to them the head was squeezed to the strip of face the hair leaves; the head's outline is the sculpt's."""
    xy = np.array([True, True, False])

    def make(V: np.ndarray) -> list[tuple[int, np.ndarray, np.ndarray, float]]:
        if not held:
            return []
        ids = np.array([v for v, _, _ in held])
        T = at_depth(face, np.array([p for _, p, _ in held]), V[ids, 2])
        return [(int(v), t, xy, w) for (v, _, w), t in zip(held, T)]

    return make


LIP_SCALE = (0.3, 1.9)  # a lip is thinned or thickened (and the mouth narrowed or widened) at most this much
LIP_EDGE = 0.2  # the lips' height change fades out over this share of the mouth's width at each corner
LIP_SHARES = (1.0, 0.8, 0.6, 0.4, 0.2, 0.0)  # how far a lip goes to the picture's thickness: the first that turns nothing over


LINE_NOISE = 0.02  # a lip line bowing less than this share of the eyes' spacing off its corners' chord is level


def mouth_fit(pixels: dict[str, np.ndarray], symmetric: bool = True) -> dict[str, Any] | None:
    """The picture's mouth as a few numbers (pixels), not twelve points: the corners (the mean of each outer and inner corner,
    48 with 60, 54 with 64), and along the corners' chord (u from -1 at the subject's right corner to 1 at the left) the lip
    line's bow off the chord and each lip's thickness, each the least-squares fit of a parabola through the corners,
    v = k (1 - u^2), to the inner points (61-63, 65-67: the line) and to the outer points off that line (49-53 the upper lip,
    55-59 the lower). A drawn mouth's outline traces the lips' colour and shadow, so only these three numbers are taken; a bow
    under LINE_NOISE of the eyes' spacing is a level line. With `symmetric` the corners are levelled about their middle.
    Returns {right, left (corner pixels), along, up (unit vectors), half (half width), bow, upper, lower} or None."""
    need = [f"mouth_outer_{k}" for k in range(12)] + [f"mouth_inner_{k}" for k in range(8)] + ["right_eye_0", "left_eye_3"]
    if not all(n in pixels for n in need):
        return None
    right = 0.5 * (np.asarray(pixels["mouth_outer_0"]) + np.asarray(pixels["mouth_inner_0"]))
    left = 0.5 * (np.asarray(pixels["mouth_outer_6"]) + np.asarray(pixels["mouth_inner_4"]))
    if symmetric:
        mid, half_v = 0.5 * (right + left), 0.5 * float(np.linalg.norm(left - right))
        eyes = np.asarray(pixels["left_eye_3"]) - np.asarray(pixels["right_eye_0"])
        level = eyes / max(float(np.linalg.norm(eyes)), 1e-9)  # the face's own across, from the eyes
        right, left = mid - half_v * level, mid + half_v * level
    along = (left - right) / max(float(np.linalg.norm(left - right)), 1e-9)
    up = np.array([along[1], -along[0]])  # image y grows down: up is toward the nose
    centre = 0.5 * (right + left)
    half = 0.5 * float(np.linalg.norm(left - right))

    def uv(names):
        P = np.array([pixels[n] for n in names]) - centre
        return P @ along / half, P @ up

    def bump(u, v):
        w = 1.0 - np.clip(u, -1.0, 1.0) ** 2
        return float(np.dot(w, v) / max(float(np.dot(w, w)), 1e-12))

    u, v = uv([f"mouth_inner_{k}" for k in (1, 2, 3, 5, 6, 7)])
    bow = bump(u, v)
    if abs(bow) < LINE_NOISE * spacing(pixels):
        bow = 0.0
    line = lambda q: bow * (1.0 - np.clip(q, -1.0, 1.0) ** 2)  # noqa: E731
    u, v = uv([f"mouth_outer_{k}" for k in (1, 2, 3, 4, 5)])
    upper = max(bump(u, v - line(u)), 0.0)
    u, v = uv([f"mouth_outer_{k}" for k in (7, 8, 9, 10, 11)])
    lower = max(bump(u, line(u) - v), 0.0)
    return {"right": right, "left": left, "along": along, "up": up, "half": half, "bow": bow, "upper": upper, "lower": lower}


def mouth_point(fit: dict[str, Any], u: np.ndarray, lip: str | None = None) -> np.ndarray:
    """Pixels on the fitted mouth at u (-1 the subject's right corner, 1 the left): on the lip line, or on a lip's border."""
    u = np.clip(np.asarray(u, np.float64), -1.0, 1.0)
    w = 1.0 - u ** 2
    v = fit["bow"] * w + (fit["upper"] * w if lip == "upper" else -fit["lower"] * w if lip == "lower" else 0.0)
    centre = 0.5 * (fit["right"] + fit["left"])
    return centre + (u * fit["half"])[:, None] * fit["along"] + v[:, None] * fit["up"]


CAST_HITS = 6  # surfaces a ray is followed through (a nose that hangs over the mouth is two before the lip)


def cast(face: dict, mold, pixels: np.ndarray, near: np.ndarray, slack: float = CAST_SLACK) -> tuple[np.ndarray, np.ndarray]:
    """Where the front view's rays through `pixels` (n, 2) meet the mold's bare skin: the points (n, 3) and which were found.
    A ray is followed through the mold (CAST_HITS surfaces) and the deepest place it enters bare skin (facing the camera, not
    hair) within `slack` metres in depth of `near` (n,), the depth expected there, is taken: a goblin's nose hangs in front
    of its mouth, and the first surface a ray through the lip meets is the nose."""
    import open3d as o3d

    O, D = rays(face, pixels)
    near = np.asarray(near, np.float64)
    out = np.zeros_like(O)
    ok = np.zeros(len(O), bool)
    start = O.copy()
    alive = np.ones(len(O), bool)
    for _ in range(CAST_HITS):
        if not alive.any():
            break
        hit = mold.scene.cast_rays(o3d.core.Tensor(np.concatenate([start, D], axis=1).astype(np.float32)))
        t = hit["t_hit"].numpy().astype(np.float64)
        f = hit["primitive_ids"].numpy().astype(np.int64)
        alive &= np.isfinite(t)
        P = start + np.where(alive, t, 0.0)[:, None] * D
        fs = np.where(alive, f, 0)
        good = alive & (np.einsum("ij,ij->i", mold.face_normals[fs], D) < 0) & ~mold.hair[fs] & (np.abs(P[:, 2] - near) < slack)
        out[good] = P[good]
        ok |= good
        alive &= P[:, 2] > near - slack  # past the window nothing more is looked for
        start = P + 1e-4 * D
    return out, ok


MOUTH_PITCH = 0.35  # radians: the mouth is tipped at most this far onto the sculpt's profile
MOUTH_ACROSS = (-0.7, -0.35, 0.0, 0.35, 0.7)  # where across the mouth (corner to corner) its lips are compared with the sculpt's
MOUTH_SKIN = 0.8  # the profile about the mouth is read this many lips' thicknesses above the upper lip and below the lower
MOUTH_NEAR = 0.03  # metres: a ray that meets the carrier farther than this from its mouth went through the parted lips
MOUTH_SEATS = 3  # rounds of tipping and moving the mouth in depth onto the sculpt's lips


def mouth_placement(prior: np.ndarray, face: dict, fit: dict[str, Any], mold) -> dict[str, Any] | None:
    """The similarity that seats the carrier's mouth on the sculpt's: its size and its place across and up from the fitted
    picture mouth's corners and lip line, then its depth and its tip about the line across the mouth from what is seen. Rays
    through the picture are cast at the sculpt's bare skin (`cast`) and at the carrier's own face as placed: at the middle of
    each lip (MOUTH_ACROSS), where their median difference moves the mouth back or forward, and on the skin over the upper
    lip and under the lower one (MOUTH_SKIN), where the difference between the two tips it (MOUTH_PITCH at most; MOUTH_SEATS
    rounds): the mouth's place is the lips', its lean is the face's about it, a long enough line to read a lean from. A small
    mouth is a small mouth in every direction: narrowed alone it stands out as a muzzle, and left at the carrier's depth it
    stands centimetres off a flat face. With no sculpt, or too few rays meeting it, the mouth keeps the carrier's depth.
    Returns {centre (the carrier's corners' middle), scale, turn (3, 3), move (3,), found (the lips' rays that met both, of
    10), pitch}, or None when the carrier's mouth cannot be measured."""
    import open3d as o3d

    feats = carrier.features()
    c = carrier.load()
    corners = np.asarray(feats["mouth_corners"], np.int64)
    a, b = int(corners[np.argmin(prior[corners, 0])]), int(corners[np.argmax(prior[corners, 0])])
    half = 0.5 * float(prior[b, 0] - prior[a, 0])
    if half < 1e-4:
        return None
    centre = 0.5 * (prior[a] + prior[b])
    line = np.concatenate([feats["lip_line_upper"], feats["lip_line_lower"]]).astype(np.int64)
    mid = prior[line[np.abs(prior[line, 0] - centre[0]) < 0.25 * half]].mean(axis=0)
    px = np.array([fit["right"], fit["left"], mouth_point(fit, np.zeros(1))[0]])
    src = np.array([prior[a], prior[b], mid])
    dst = at_depth(face, px, src[:, 2])
    scale = float(np.clip(np.linalg.norm(dst[1, :2] - dst[0, :2]) / max(2.0 * half, 1e-4), *LIP_SCALE))
    move = (dst - (centre + scale * (src - centre))).mean(axis=0)
    move[2] = 0.0
    pitch, found = 0.0, 0
    turn = np.eye(3)
    if mold is not None:
        # the carrier's face as it can be seen: its skin without the bag behind the lips
        faces = c.faces.astype(np.int64)
        bag = np.zeros(len(prior), bool)
        bag[np.setdiff1d(c.regions["mouth"], feats["lip_seam"])] = True
        outer = faces[np.isin(faces, c.regions["skin"]).all(axis=1) & ~bag[faces].any(axis=1)]
        u = np.array(MOUTH_ACROSS)
        w = 1.0 - u ** 2
        lips = np.concatenate([mouth_point(fit, u) + (0.5 * fit["upper"] * w)[:, None] * fit["up"],
                               mouth_point(fit, u) - (0.5 * fit["lower"] * w)[:, None] * fit["up"]])
        reach = MOUTH_SKIN * (fit["upper"] + fit["lower"])
        inner = np.abs(u) < 0.5
        above = mouth_point(fit, u[inner]) + (fit["upper"] * w[inner] + reach)[:, None] * fit["up"]
        below = mouth_point(fit, u[inner]) - (fit["lower"] * w[inner] + reach)[:, None] * fit["up"]
        pix = np.concatenate([lips, above, below])
        kind = np.concatenate([np.zeros(len(lips), int), np.ones(len(above), int), np.full(len(below), 2)])
        O, D = rays(face, pix)
        for _ in range(MOUTH_SEATS):
            cos, sin = np.cos(pitch), np.sin(pitch)
            turn = np.array([[1.0, 0.0, 0.0], [0.0, cos, -sin], [0.0, sin, cos]])
            placed = centre + scale * (prior - centre) @ turn.T + move
            scene = o3d.t.geometry.RaycastingScene()
            scene.add_triangles(o3d.core.Tensor(placed.astype(np.float32)), o3d.core.Tensor(outer.astype(np.uint32)))
            t = scene.cast_rays(o3d.core.Tensor(np.concatenate([O, D], axis=1).astype(np.float32)))["t_hit"].numpy().astype(np.float64)
            mine = O + np.where(np.isfinite(t), t, 0.0)[:, None] * D
            theirs, ok = cast(face, mold, pix, mine[:, 2])
            ok &= np.isfinite(t) & (np.abs(mine[:, 2] - (centre[2] + move[2])) < MOUTH_NEAR)
            found = int((ok & (kind == 0)).sum())
            if found < 3:
                break
            gap = theirs[:, 2] - mine[:, 2]
            move[2] += float(np.median(gap[ok & (kind == 0)]))
            up_ok, down_ok = ok & (kind == 1), ok & (kind == 2)
            if up_ok.sum() >= 2 and down_ok.sum() >= 2:
                rise = float(np.median(mine[up_ok, 1]) - np.median(mine[down_ok, 1]))
                lean = float(np.median(gap[up_ok]) - np.median(gap[down_ok]))
                if abs(rise) > 1e-3:
                    pitch = float(np.clip(pitch + np.arctan2(lean, rise), -MOUTH_PITCH, MOUTH_PITCH))
        cos, sin = np.cos(pitch), np.sin(pitch)
        turn = np.array([[1.0, 0.0, 0.0], [0.0, cos, -sin], [0.0, sin, cos]])
    return {"centre": centre, "half": half, "scale": scale, "turn": turn, "move": move, "found": found, "pitch": pitch}


def seen_mouth(V: np.ndarray, face: dict, pixels: dict[str, np.ndarray], symmetric: bool = True) -> dict[str, Any] | None:
    """The carrier's own mouth on the vertices `V` as the front view would show it: its points (`controls`) through the camera,
    fitted as a picture's are (`mouth_fit`; the picture's eyes set what a level line is). A lip's thickness is compared with
    the picture's in this one measure: the fit's parabola and a lip's height at its middle differ by a third on the same lip."""
    ctrl = controls(V)
    own = {n: project(face, V[[v]])[0] for n, v in ctrl.items() if n.startswith("mouth_")}
    for n in ("right_eye_0", "left_eye_3"):
        if n in pixels:
            own[n] = np.asarray(pixels[n], np.float64)
    return mouth_fit(own, symmetric)


def mouth_ids(c: carrier.Carrier) -> np.ndarray:
    """The mouth as one piece: the lips, the mouth's bag behind them and the tongue."""
    return np.unique(np.concatenate([c.regions[r] for r in ("lips", "mouth", "tongue") if r in c.regions]))


def shape_lips(prior: np.ndarray, face: dict, pixels: dict[str, np.ndarray], symmetric: bool = True, mold=None
               ) -> tuple[np.ndarray, dict[str, float]]:
    """The carrier's mouth posed to the picture's few numbers (`mouth_fit`), as one piece: the lips, the mouth's bag behind
    them and the tongue (`mouth_ids`) take one similarity (`mouth_placement`: the picture's width, the sculpt's depth and
    profile), so nothing in them can turn over; no other vertex moves here (the warp carries the face about the mouth to it,
    smoothly, and the solve holds the mouth where this put it). Then each lip is scaled up and down about the lip line by one
    factor, the picture's thickness over the placed lip's as the picture would show it (`seen_mouth`; LIP_SCALE), its roll
    (depth off the chord from the line to the border) scaled with it: the carrier's own lip, thinner or fuller, never pulled point by point, and only as far
    toward the picture's thickness as turns none of the mouth's triangles over (LIP_SHARES). Returns the vertices and {across (the
    mouth's size over the carrier's), upper, lower, pitchDeg, backMm (the move in depth), found (the lips' rays that met the
    sculpt, of 10)}."""
    c = carrier.load()
    feats = carrier.features()
    fit = mouth_fit(pixels, symmetric)
    if fit is None:
        return prior, {}
    place = mouth_placement(prior, face, fit, mold)
    if place is None:
        return prior, {}
    corners = np.asarray(feats["mouth_corners"], np.int64)
    a, b = int(corners[np.argmin(prior[corners, 0])]), int(corners[np.argmax(prior[corners, 0])])
    piece = mouth_ids(c)
    out = prior.copy()
    out[piece] = place["centre"] + place["scale"] * (prior[piece] - place["centre"]) @ place["turn"].T + place["move"]
    prior = out.copy()
    ids = np.setdiff1d(c.regions["lips"], c.regions["mouth"])
    ids = ids[(prior[ids, 0] > prior[a, 0]) & (prior[ids, 0] < prior[b, 0])]
    share = _x_share(prior, ids, a, b)
    edge = np.clip(np.minimum(share, 1.0 - share) / LIP_EDGE, 0.0, 1.0)  # faded to none at the corners
    edge = edge * edge * (3.0 - 2.0 * edge)
    own = seen_mouth(prior, face, pixels, symmetric)  # the placed lips as the picture would show them
    scales = {"across": place["scale"], "pitchDeg": float(np.degrees(place["pitch"])), "backMm": float(-place["move"][2] * 1000.0),
              "found": float(place["found"])}
    wanted = {lip: float(np.clip(fit[lip] / max(own[lip], 1e-6), *LIP_SCALE)) if own is not None and own[lip] > 0 else 1.0
              for lip in ("upper", "lower")}
    faces = c.faces.astype(np.int64)
    piece_faces = faces[np.isin(faces, piece).all(axis=1)]

    def thickened(share: float) -> np.ndarray:
        """The placed mouth with each lip `share` of the way to the picture's thickness."""
        new_ = prior.copy()
        for lip, sign in (("upper", 1.0), ("lower", -1.0)):
            feats_line = np.asarray(feats[f"lip_line_{lip}"], np.int64)
            border_ids = np.asarray(feats[f"lip_border_{lip}"], np.int64)
            lo, bo = np.argsort(prior[feats_line, 0]), np.argsort(prior[border_ids, 0])
            line_y = np.interp(prior[ids, 0], prior[feats_line[lo], 0], prior[feats_line[lo], 1])
            border_y = np.interp(prior[ids, 0], prior[border_ids[bo], 0], prior[border_ids[bo], 1])
            line_z = np.interp(prior[ids, 0], prior[feats_line[lo], 0], prior[feats_line[lo], 2])
            border_z = np.interp(prior[ids, 0], prior[border_ids[bo], 0], prior[border_ids[bo], 2])
            h_c = np.maximum(sign * (border_y - line_y), 1e-4)
            k = 1.0 + share * (wanted[lip] - 1.0)
            d = sign * (prior[ids, 1] - line_y)
            on = d > 0
            t = d / h_c
            moved = np.where(t <= 1.0, d * k, h_c * (k + (t - 1.0) * (2.0 - k)))
            moved = np.where(t >= 2.0, d, moved)
            new_[ids, 1] += np.where(on, sign * (moved - d), 0.0) * edge
            chord = line_z + np.clip(t, 0.0, 1.0) * (border_z - line_z)
            roll = np.where(on & (t <= 1.0), (k - 1.0) * (prior[ids, 2] - chord), 0.0)
            new_[ids, 2] += roll * edge
        return new_

    # as far toward the picture's thickness as turns none of the mouth's own triangles over (a lip thinned to a line curls
    # through its own seam): the mouth stays a sound piece, whatever the picture asks
    share = 0.0
    out = prior
    for share in LIP_SHARES:
        out = thickened(share)
        if share == 0.0 or not len(_folded(prior, out, piece_faces)):
            break
    for lip in ("upper", "lower"):
        scales[lip] = 1.0 + share * (wanted[lip] - 1.0)
    return out, scales


def lip_line_pairs(prior: np.ndarray, pixels: dict[str, np.ndarray], symmetric: bool = True
                   ) -> list[tuple[int, np.ndarray, float]]:
    """The lip line held to the fitted mouth's (`mouth_fit`): both its upper and lower path on the one line (closed), each
    vertex at its share across between the corners, and the corners on the fitted corners."""
    fit = mouth_fit(pixels, symmetric)
    if fit is None:
        return []
    feats = carrier.features()
    corners = np.asarray(feats["mouth_corners"], np.int64)
    a, b = int(corners[np.argmin(prior[corners, 0])]), int(corners[np.argmax(prior[corners, 0])])
    out = [(a, fit["right"], POINT_WEIGHT), (b, fit["left"], POINT_WEIGHT)]
    for side in ("upper", "lower"):
        ids = np.asarray([v for v in feats[f"lip_line_{side}"] if v not in (a, b)], np.int64)
        u = 2.0 * _x_share(prior, ids, a, b) - 1.0
        out += [(int(v), p, CURVE_WEIGHT) for v, p in zip(ids, mouth_point(fit, u))]
    return out


NOSE_SCALE = (0.4, 3.0)  # the nose's length and width change at most this much


HOOK_STEP = 0.0005  # metres between the rays down the sculpt's middle line under its nose's tip
HOOK_JUMP = 0.006  # metres: a step back this deep between two rays is where the nose's bulb ends (the lip behind it)
HOOK_LEAST = 0.003  # metres: a bulb ending less than this below the carrier's nose base is no hook


def nose_hook(prior: np.ndarray, mold, tip: np.ndarray | None) -> tuple[dict[int, np.ndarray], dict[str, float]]:
    """The warp's target for a nose that hangs (a goblin's hooked bulb): the sculpt's middle line read from the front under
    its nose's `tip` (rays every HOOK_STEP) down to where it steps back more than HOOK_JUMP (the lip behind the bulb); when
    that bulb's lowest front point lies more than HOOK_LEAST below the carrier's nose base (the subnasale), the carrier's
    lowest front vertex of the nose's middle (the columella's front) is aimed at it, so the nose's underside is carried
    down with it (the base stays over the lip). Returns {vertex: target} and {dropMm} (empty when the nose does not hang)."""
    if tip is None or mold is None:
        return {}, {}
    import open3d as o3d

    feats = carrier.features()
    tip = np.asarray(tip, np.float64)
    base = prior[int(feats["nose_base"][2])]
    ys = np.arange(tip[1], base[1] - 0.04, -HOOK_STEP)
    O = np.stack([np.zeros_like(ys), ys, np.full_like(ys, tip[2] + 0.1)], axis=1)
    hit = mold.scene.cast_rays(o3d.core.Tensor(np.concatenate([O, np.tile([0.0, 0.0, -1.0], (len(O), 1))], axis=1).astype(np.float32)))
    z = O[:, 2] - hit["t_hit"].numpy().astype(np.float64)
    if not np.isfinite(z[0]):
        return {}, {}
    step = np.where(~np.isfinite(z[1:]) | (z[:-1] - z[1:] > HOOK_JUMP))[0]
    if not len(step):
        return {}, {}
    k = int(step[0])
    bottom = np.array([0.0, ys[k], z[k]])
    if bottom[1] > base[1] - HOOK_LEAST:
        return {}, {}
    nose = np.asarray(feats["nose"], np.int64)
    mid = nose[np.abs(prior[nose, 0]) < 0.0015]
    front = mid[prior[mid, 2] > base[2] + 0.3 * (prior[int(feats["nose_tip"][0]), 2] - base[2])]
    if not len(front):
        return {}, {}
    v = int(front[np.argmin(prior[front, 1])])
    return {v: bottom}, {"dropMm": float((base[1] - bottom[1]) * 1000.0)}


def nose_targets(prior: np.ndarray, face: dict, pixels: dict[str, np.ndarray], tip: np.ndarray | None
                 ) -> tuple[dict[int, np.ndarray], dict[str, float]]:
    """The warp's targets for the carrier's nose (its bridge, tip and base, carrier.features `nose_bridge`, `nose_base`):
    the nose scaled so its tip lands on the mold's (`tip`, landmarks.json's nose tip, measured on the mold's profile) and its
    wings span the picture's (nose_4 to nose_8): down from the bridge's top by the tips' heights below it, out from the face's
    plane at the wings by the tips' protrusions (the bridge and the tip; the base keeps its place over the lip, as a hooked
    nose's does), across about the middle by the wings' spans (toward the tip only, none at the root). A goblin's long hooked nose and an anime girl's button both start the solve where the mold has them; the warp's
    smoothness carries the rest of the nose, and the data takes its shape. Returns {vertex: target} and {down, out, across}."""
    if tip is None:
        return {}, {}
    feats = carrier.features()
    tip = np.asarray(tip, np.float64)
    root = prior[int(feats["nose_bridge"][0])]
    tip_c = prior[int(feats["nose_tip"][0])]
    wings = np.asarray(feats["nose_base"], np.int64)[[0, 4]]
    base_z = float(prior[wings, 2].mean())
    sy = float(np.clip((root[1] - tip[1]) / max(float(root[1] - tip_c[1]), 1e-4), *NOSE_SCALE))
    sz = float(np.clip((tip[2] - base_z) / max(float(tip_c[2] - base_z), 1e-4), *NOSE_SCALE))
    sx = 1.0
    if "nose_4" in pixels and "nose_8" in pixels:
        want = at_depth(face, np.array([pixels["nose_4"], pixels["nose_8"]]), np.full(2, base_z))
        sx = float(np.clip(abs(want[1, 0] - want[0, 0]) / max(abs(prior[wings[1], 0] - prior[wings[0], 0]), 1e-4), *NOSE_SCALE))
    ids = np.concatenate([feats["nose_bridge"], feats["nose_base"]]).astype(np.int64)
    P = prior[ids]
    along = np.clip((root[1] - P[:, 1]) / max(float(root[1] - tip_c[1]), 1e-4) * 2.0, 0.0, 1.0)
    along = along * along * (3.0 - 2.0 * along)
    out = P.copy()
    out[:, 0] = tip_c[0] + (1.0 + (sx - 1.0) * along) * (P[:, 0] - tip_c[0])
    bridge = np.arange(len(ids)) < len(feats["nose_bridge"])  # the bridge and the tip scale; the base stays on the lip
    out[bridge, 1] = root[1] + sy * (P[bridge, 1] - root[1])
    out[bridge, 2] = base_z + sz * (P[bridge, 2] - base_z)
    return {int(v): t for v, t in zip(ids, out)}, {"down": sy, "out": sz, "across": sx}


def measures(V: np.ndarray, face: dict, pixels: dict[str, np.ndarray], nose_tip: np.ndarray | None,
             symmetric: bool = True) -> dict[str, float]:
    """The solved face's features against the pictures' and the mold's, measured: each eye's opening width and height over the
    picture's outline's (`eye_boxes`; the rim's extent across and up and down; the height's reference at least EYE_OPEN_MIN of
    the width, the rest opening), each lip's thickness as the picture would show it over the fitted picture mouth's (`seen_mouth`), the lip
    line's tilt (degrees) and bow (millimetres) against its, the mouth's corners' spacing over the
    picture's, the nose's wings' spacing over the picture's, and the nose's tip's distance from the mold's (millimetres)."""
    from anatomy.grow.keypoints import EYE_OPEN_MIN

    feats = carrier.features()
    out: dict[str, float] = {}
    for side, box in eye_boxes(face, pixels, V).items():
        rim = V[np.asarray(feats[f"eye_opening_{side}"], np.int64)]
        out[f"eye_width_{side}"] = float(np.ptp(rim[:, 0])) / max(box["width"], 1e-6)
        # an eye drawn nearly shut still opens to EYE_OPEN_MIN of its width (the blink is the rig's): that is the reference
        out[f"eye_height_{side}"] = float(np.ptp(rim[:, 1])) / max(box["height"], EYE_OPEN_MIN * box["width"], 1e-6)
    corners = V[np.asarray(feats["mouth_corners"], np.int64)]
    for key, (a, b), ids in (("mouth_width", ("mouth_outer_0", "mouth_outer_6"), corners),
                             ("nose_width", ("nose_4", "nose_8"), V[np.asarray(feats["nose_base"], np.int64)[[0, 4]]])):
        if a in pixels and b in pixels:
            want = at_depth(face, np.array([pixels[a], pixels[b]]), np.full(2, float(ids[:, 2].mean())))
            out[key] = float(abs(ids[1, 0] - ids[0, 0])) / max(float(abs(want[1, 0] - want[0, 0])), 1e-6)
    fit = mouth_fit(pixels, symmetric)
    if fit is not None:  # each lip's thickness and the lip line's tilt, against the fitted picture mouth's
        z = float(corners[:, 2].mean())
        ends = at_depth(face, np.array([fit["right"], fit["left"]]), np.full(2, z))
        scale = float(np.linalg.norm(ends[1] - ends[0])) / max(2.0 * fit["half"], 1e-9)
        own = seen_mouth(V, face, pixels, symmetric)
        for lip in ("upper", "lower"):
            if own is not None and fit[lip] > 0:
                out[f"lip_{lip}"] = own[lip] / fit[lip]
        r, l = corners[np.argmin(corners[:, 0])], corners[np.argmax(corners[:, 0])]
        skin_tilt = np.degrees(np.arctan2(l[1] - r[1], l[0] - r[0]))
        pic_tilt = np.degrees(np.arctan2(ends[1, 1] - ends[0, 1], ends[1, 0] - ends[0, 0]))
        out["lip_tilt_deg"] = float(skin_tilt - pic_tilt)
        mid = V[np.asarray(carrier.features()["lip_line_upper"], np.int64)]
        mid_y = float(mid[np.argmin(np.abs(mid[:, 0] - 0.5 * (r[0] + l[0]))), 1])
        # the line's bow: its middle above (+) or below (-) the corners' chord, against the fitted picture's, in millimetres
        out["lip_bow_mm"] = float((mid_y - 0.5 * (r[1] + l[1])) - fit["bow"] * scale) * 1000.0
    if nose_tip is not None:
        out["nose_tip_mm"] = float(np.linalg.norm(V[int(feats["nose_tip"][0])] - np.asarray(nose_tip, np.float64))) * 1000.0
    return out


def far_targets(prior: np.ndarray, targets: dict[int, np.ndarray], limit: float) -> tuple[set[int], float, float]:
    """The targets farther than `limit` (metres) from their carrier vertex: a warp that large is a wrong measurement (a skull
    measured too small, a head placed off the mold's), never a face. Returns their vertices, their share of all targets and
    the largest distance."""
    far = {v for v, t in targets.items() if np.linalg.norm(np.asarray(t) - prior[v]) > limit}
    worst = max((float(np.linalg.norm(np.asarray(t) - prior[v])) for v, t in targets.items()), default=0.0)
    return far, len(far) / max(len(targets), 1), worst
