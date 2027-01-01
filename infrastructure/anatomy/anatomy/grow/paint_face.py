"""The portrait's face carried onto the skin through a dense correspondence (docs/grow.md, Paint).

The portrait is the truth for the face's colour. Every face texel is read from the portrait through the map the paint stage
fits (`paint_portrait.fit`: a camera, then a thin-plate warp of the picture's plane through every pair), and the pairs are what
make that map dense and exact:

- `pairs`: each eye's opening (the picture's six points drawn as a smooth closed curve, its upper arc moved in by the liner's
  thickness so the lash line and liner land on the lid, outside the rim, where the skin can carry them) against the skin's lid
  rim, arc by arc at equal shares of their length; the lips' seam and their two outlines; the nose; the chin; the jaw's 17 points
  against the skeleton's face points; each brow's five points against the skin's points over its eye at the portrait's own offsets, on the skin's front
  surface (the brow over its eye as far above it as the portrait draws it: the carrier's own brow vertices lie high in the fold behind the
  ridge, and the skeleton's face points are read off a drawn head, which can be off by a centimetre either way).
- `paint`: each texel the portrait sees (facing it, first hit of the skin from its camera, inside the face's outline and outside
  its openings) takes the portrait's pixel (bicubic, the picture lightly prefiltered to the texels' size), its light divided
  out as the views' is (`paint.unlight`), then weighted by `share`: facing, the distance inside the face's outline, and not on
  the eyeballs, the mouth's bag or the nostrils' insides. Where the share is below one the texel is the views' colour plus the
  portrait's detail: the portrait is brought to the views' level by one gain for the face (the median over the border's
  texels) and by a smooth field (a Gaussian a few millimetres wide over the border, fading out inside the face), so the face keeps
  the portrait's own tone, blush and shading while its border shows no edge at the jaw, the temples or the hairline.
"""
from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
from scipy import ndimage
from scipy.interpolate import CubicSpline

from anatomy.gpu import camera as cam
from anatomy.grow import paint_views as pv

ARC_POINTS = 6              # interior points of each eye arc that are paired
LINER_DROP = 0.055          # the upper lid's liner and lashes lie outside the opening: its arc moves in by this share of the eye's width
LINER_DROP_LOWER = 0.008    # the lower lid's, which draws little
SEAM_POINTS = 7             # interior points of the lips' seam that are paired
BROW_RAISE = 2.4            # the outline of the portrait's face reaches this many brow-to-eye heights above the brows
FEATHER_MM = 9.0            # the face's share falls to nothing over this width inside its outline
FACING = (0.0, 0.2)          # the share's ramp over the texel's cosine to the portrait's camera: full from the second (a lid's margin faces up: the liner lies on it)
LID_MARGIN_MM = 2.2         # a lid texel this far inside the picture's eye opening (the sculpt's lid hangs lower than the drawing's) takes the liner's colour
LID_PUSH_MM = 0.4           # at this far past the opening's edge
LID_FADE_MM = 0.6           # and deeper than that gives way to the views over this
TONE_SIGMA_M = 0.006        # the level field's Gaussian over the border
TONE_CELL_M = 0.001
LEVEL_OUTLIER = 0.3         # a border texel whose log difference from the median is more than this in a channel is not skin's level
TONE_LEVEL_SHARE = 0.9      # texels whose share is at least this set the face's gain
DELIGHT_SHARE = 0.5         # the portrait's light is divided out this share as strongly as the views' (a close-up in even light)
PREFILTER_PX = 0.6          # Gaussian on the picture before it is read: the portrait is a little finer than the texels
SIDES = {"R": "right", "L": "left"}


def _closed_arc(points: np.ndarray, shares: np.ndarray) -> np.ndarray:
    """A smooth curve through `points` (n, 2) (a natural cubic spline over their chord length) read at `shares` of its length."""
    chord = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    spline = CubicSpline(chord, points, bc_type="natural")
    fine = spline(np.linspace(0.0, chord[-1], 400))
    length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(fine, axis=0), axis=1))]
    return np.stack([np.interp(shares * length[-1], length, fine[:, k]) for k in range(fine.shape[1])], axis=1)


def _polyline_shares(points: np.ndarray, shares: np.ndarray) -> np.ndarray:
    """The polyline `points` (n, d), in the order given, read at `shares` of its length."""
    length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    return np.stack([np.interp(shares * length[-1], length, points[:, k]) for k in range(points.shape[1])], axis=1)


def opening_arcs(p: np.ndarray, count: int = ARC_POINTS) -> tuple[np.ndarray, np.ndarray]:
    """(upper, lower) (count, 2): an eye opening's two arcs between its corners from the picture's six eye points `p` (6, 2), `count`
    interior points each at equal shares of their length, the corners left out. The six points lie on the lashes' outer edge, so
    the upper arc is moved in (down the picture) by LINER_DROP of the eye's width and the lower by LINER_DROP_LOWER, 0 at the corners
    and the whole in the middle: the opening is what the liner frames, and the liner is then outside it."""
    width = float(np.linalg.norm(p[3] - p[0]))
    shares = np.arange(1, count + 1) / (count + 1.0)
    upper = _closed_arc(p[[0, 1, 2, 3]], shares)
    lower = _closed_arc(p[[0, 5, 4, 3]], shares)
    bell = np.sin(math.pi * shares)[:, None]
    # the arcs run from the picture's left corner to its right: moved toward the other arc
    upper = upper + np.array([0.0, 1.0]) * LINER_DROP * width * bell
    lower = lower - np.array([0.0, 1.0]) * LINER_DROP_LOWER * width * bell
    return upper, lower


def eye_arcs_image(points: dict[str, np.ndarray], side: str, count: int = ARC_POINTS) -> tuple[np.ndarray, np.ndarray] | None:
    """`opening_arcs` of one eye of the portrait's named points (`side` "R" or "L"); None when its six points are not all there."""
    names = [f"{SIDES[side]}_eye_{k}" for k in range(6)]
    if not all(n in points for n in names):
        return None
    return opening_arcs(np.array([points[n] for n in names], np.float64), count)


def eye_arcs_skin(V: np.ndarray, rim: np.ndarray, count: int = ARC_POINTS) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(upper, lower, corner_low_x, corner_high_x): the skin's lid rim (vertex ids `rim`) as two arcs between its corners (the rim's
    ends along x), `count` interior points each at equal shares of the arcs' length, in order of rising x."""
    r = np.asarray(V, np.float64)[np.asarray(rim, np.int64)]
    a, b = int(np.argmin(r[:, 0])), int(np.argmax(r[:, 0]))
    low, high = r[a], r[b]
    t = (r[:, 0] - low[0]) / max(high[0] - low[0], 1e-9)
    chord_y = low[1] + t * (high[1] - low[1])
    out = []
    for keep in (r[:, 1] > chord_y, r[:, 1] <= chord_y):
        arc = r[keep & (np.arange(len(r)) != a) & (np.arange(len(r)) != b)]
        arc = arc[np.argsort(arc[:, 0])]
        line = np.concatenate([low[None], arc, high[None]])
        out.append(_polyline_shares(line, np.arange(1, count + 1) / (count + 1.0)))
    return out[0], out[1], low, high


def seam_image(points: dict[str, np.ndarray], count: int = SEAM_POINTS) -> np.ndarray | None:
    """(count, 2) the lips' seam in the picture at equal shares of the way across: the mean of the mouth's inner points'
    upper and lower lines (`mouth_inner_0` ... `_7`: 0 and 4 the corners, 1 to 3 the upper, 5 to 7 the lower)."""
    names = [f"mouth_inner_{k}" for k in range(8)]
    if not all(n in points for n in names):
        return None
    p = np.array([points[n] for n in names], np.float64)
    corners = [points.get("mouth_outer_0"), points.get("mouth_outer_6")]
    reach = float(np.linalg.norm(corners[1] - corners[0])) if all(c is not None for c in corners) else 20.0
    if float(np.ptp(p[:, 0])) < 0.5 * reach:
        return None          # the inner points are one point repeated (a picture that gives no lip line): nothing to pair
    shares = np.arange(1, count + 1) / (count + 1.0)
    upper = _polyline_shares(p[[0, 1, 2, 3, 4]], shares)
    lower = _polyline_shares(p[[0, 7, 6, 5, 4]], shares)
    seam = 0.5 * (upper + lower)
    return seam if seam[0, 0] < seam[-1, 0] else seam[::-1]


def seam_skin(V: np.ndarray, features: dict[str, np.ndarray], count: int = SEAM_POINTS) -> np.ndarray | None:
    """(count, 3) the skin's lip line (`lip_line_upper`, corner to corner) at equal shares of its length, rising x."""
    if "lip_line_upper" not in features or len(features["lip_line_upper"]) < 3:
        return None
    line = np.asarray(V, np.float64)[np.asarray(features["lip_line_upper"], np.int64)]
    line = line[np.argsort(line[:, 0])]
    return _polyline_shares(line, np.arange(1, count + 1) / (count + 1.0))


def face_points(landmarks: dict[str, Any] | None) -> dict[str, np.ndarray]:
    """The skeleton's face points on the mold (landmarks.json `face.points`, metres, character frame) by their 68-point names."""
    points = ((landmarks or {}).get("face") or {}).get("points") or {}
    return {str(k): np.asarray(v, np.float64) for k, v in points.items() if isinstance(v, (list, tuple)) and len(v) == 3}


def _scale(image: dict[str, np.ndarray], skin: dict[str, np.ndarray]) -> float | None:
    """The picture's pixels per millimetre at the eyes: their spacing in the picture over the skin's."""
    try:
        gap = lambda d: 0.5 * (np.linalg.norm(d["eye_R_outer"] - d["eye_L_outer"]) + np.linalg.norm(d["eye_R_inner"] - d["eye_L_inner"]))  # noqa: E731
        return float(gap(image) / (1000.0 * gap(skin)))
    except KeyError:
        return None


def pairs(points: dict[str, np.ndarray], image_points: dict[str, np.ndarray], skin_points: dict[str, np.ndarray], V: np.ndarray,
          features: dict[str, np.ndarray], landmarks: dict[str, Any] | None, front: Callable[[np.ndarray], np.ndarray]) -> dict[str, Any]:
    """The picture's and the skin's matching points, by name, for `paint_portrait.fit`: the plain ones (`image_points` and
    `skin_points`: `paint_portrait.image_features` of the portrait's `points`, and `skin_features`) replaced and extended as the module says. `front` carries 3D points to
    the skin's front surface. Returns {"image", "skin" (the dicts), "jaw" ((skin (n, 3), picture (n, 2)) or None), "brows": "face
    points" | "carrier"}."""
    image, skin = dict(image_points), dict(skin_points)
    for side in SIDES:
        arcs = eye_arcs_image(points, side)
        if arcs is not None and f"eye_opening_{side}" in features:
            for k in (1, 2, 4, 5):
                image.pop(f"eye_{side}_{k}", None)
                skin.pop(f"eye_{side}_{k}", None)
            su, sl, _, _ = eye_arcs_skin(V, features[f"eye_opening_{side}"])
            for k in range(ARC_POINTS):
                image[f"eye_{side}_u{k}"], skin[f"eye_{side}_u{k}"] = arcs[0][k], su[k]
                image[f"eye_{side}_l{k}"], skin[f"eye_{side}_l{k}"] = arcs[1][k], sl[k]
    seam, seam_s = seam_image(points), seam_skin(V, features)
    if seam is not None and seam_s is not None:
        for k in range(SEAM_POINTS):
            image[f"lip_seam_{k}"], skin[f"lip_seam_{k}"] = seam[k], seam_s[k]
    # each brow point sits over its eye as the portrait has it: its offset from the eye's centre in the picture (millimetres at the
    # eyes' own scale) put on the skin's eye, then carried to the skin's front surface. Neither the carrier's brow vertices (in
    # the fold behind the ridge, or too high) nor the skeleton's face points (read off a drawn head) know how far above its eye
    # this portrait draws the brow; the picture does.
    scale = _scale(image, skin)
    for side, label in SIDES.items():
        names = [f"{label}_brow_{k}" for k in range(5)]
        rim = features.get(f"eye_opening_{side}")
        if scale is None or rim is None or not all(n in points for n in names + [f"{label}_eye_{k}" for k in range(6)]):
            continue
        eye_px = np.mean([points[f"{label}_eye_{k}"] for k in range(6)], axis=0)
        eye_skin = np.asarray(V, np.float64)[np.asarray(rim, np.int64)].mean(axis=0)
        offsets = (np.array([points[n] for n in names]) - eye_px) / scale / 1000.0           # metres: across, down the picture
        at = np.stack([eye_skin[0] + offsets[:, 0], eye_skin[1] - offsets[:, 1], np.full(5, eye_skin[2])], axis=1)
        surface = front(at)
        for k in range(5):
            skin[f"brow_{side}_{k}"] = surface[k]
    brows = "the portrait's proportions"
    jaw = None
    mold = face_points(landmarks)
    jaw_names = [f"jaw_{k}" for k in range(17)]
    if all(n in mold and n in points for n in jaw_names):
        jaw = (np.array([mold[n] for n in jaw_names]), np.array([points[n] for n in jaw_names]))
    return {"image": image, "skin": skin, "jaw": jaw, "brows": brows}


def carry(fit: dict[str, Any], points: np.ndarray) -> np.ndarray:
    """(n, 2) the picture's pixels the skin's `points` (n, 3) are read at: the fitted camera's projection, then the warp."""
    pix, _ = cam.project(fit["camera"], np.asarray(points, np.float64))
    return fit["warp"](pix)


def outline_mask(points: dict[str, np.ndarray], width: int, height: int, raise_by: float = BROW_RAISE) -> np.ndarray | None:
    """(H, W) the face inside its outline in the picture: the jaw line closed over the brows, raised by `raise_by` of the
    brow-to-eye height (`paint_portrait.face_outline` with its own raise); None when the points are not all there."""
    from anatomy.grow import paint_portrait as pp

    old = pp.BROW_LIFT
    pp.BROW_LIFT = raise_by
    try:
        poly = pp.face_outline(points)
    finally:
        pp.BROW_LIFT = old
    return None if poly is None else pv.polygon_mask(poly, width, height)


def openings_mask(points: dict[str, np.ndarray], width: int, height: int) -> np.ndarray:
    """(H, W) the portrait's eye openings (the arcs `eye_arcs_image` draws, between the corners): what an eye shows is never
    skin's."""
    out = np.zeros((height, width), bool)
    for side in SIDES:
        arcs = eye_arcs_image(points, side, 12)
        if arcs is None:
            continue
        a, b = points[f"{SIDES[side]}_eye_0"], points[f"{SIDES[side]}_eye_3"]
        out |= pv.polygon_mask(np.concatenate([a[None], arcs[0], b[None], arcs[1][::-1]]), width, height)
    return out


def _eyes_and_brows(points: dict[str, np.ndarray], width: int, height: int) -> np.ndarray:
    """(H, W) a box about the picture's eyes and brows grown by a quarter of the eyes' spacing: the dark drawn there on purpose
    is never taken for hair."""
    names = [f"{s}_{part}_{k}" for s in ("left", "right") for part, count in (("eye", 6), ("brow", 5)) for k in range(count)]
    p = np.array([points[n] for n in names if n in points], np.float64)
    out = np.zeros((height, width), bool)
    if len(p) < 4:
        return out
    pad = 0.25 * float(np.ptp(p[:, 0])) * 0.5
    x0, y0 = np.maximum(p.min(axis=0) - pad, 0).astype(int)
    x1, y1 = np.minimum(p.max(axis=0) + pad, [width, height]).astype(int)
    out[y0:y1, x0:x1] = True
    return out


def _smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def paint(*, rgb: np.ndarray, points: dict[str, np.ndarray], fit: dict[str, Any], px_per_mm: float, positions: np.ndarray,
          normals: np.ndarray, skin_depth: np.ndarray, excluded: np.ndarray, base: np.ndarray, delight: float, hair: np.ndarray | None = None,
          log: Callable[[str], None] = lambda text: None) -> dict[str, Any]:
    """The face's texels from the portrait. `positions` and `normals` (m, 3) are the texels the face could reach (the skin's
    surface, character frame), `base` (m, 3) sRGB their colour from the views, `excluded` (m,) 0..1 how much of each is not skin's to
    paint (the eyeballs, the mouth's bag, the nostrils' insides: the share of the texel's corners there, ramped), `skin_depth` the fitted camera's depth map of the skin
    (visibility), `px_per_mm` the picture's scale at the face, `hair` (H, W) the picture's pixels that show hair, if any (never
    skin's, but the eyes' and brows' own dark: a box about them is kept). Returns {"colour" (m, 3) sRGB the new colours, "share" (m,) how
    much of each is the portrait's, "gain" (3,), "unlit" the share of light divided out, "carried" the texels the portrait
    reached}."""
    from anatomy.grow import paint as P

    camera, warp = fit["camera"], fit["warp"]
    h, w = rgb.shape[:2]
    world = cam.to_world(camera)
    eye = world[:3, 3]
    f = cam.focal_px(camera)
    p = np.asarray(positions, np.float64)
    n = np.asarray(normals, np.float64)
    m = len(p)
    excluded = np.asarray(excluded, np.float64)
    to_eye = eye - p
    dist = np.linalg.norm(to_eye, axis=1)
    facing = np.einsum("ij,ij->i", n, to_eye) / np.maximum(dist, 1e-12)
    pix, z = cam.project(camera, p)
    ok = (z > 0) & (pix[:, 0] >= 0) & (pix[:, 0] < w) & (pix[:, 1] >= 0) & (pix[:, 1] < h)
    col = np.clip(pix[:, 0].astype(np.int64), 0, w - 1)
    row = np.clip(pix[:, 1].astype(np.int64), 0, h - 1)
    tol = P.DEPTH_TOL_M + 2.0 * (z / f) / np.maximum(facing, 0.3)
    ok &= z <= skin_depth[row, col] + tol
    q = np.full((m, 2), -1.0)
    q[ok] = warp(pix[ok])
    ok &= (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
    qc = np.clip(q[:, 0].astype(np.int64), 0, w - 1)
    qr = np.clip(q[:, 1].astype(np.int64), 0, h - 1)

    inside = outline_mask(points, w, h)
    # mm inside the face's outline in the picture (without one, the whole picture is face)
    depth = np.full((h, w), 1e3, np.float32) if inside is None else ndimage.distance_transform_edt(inside).astype(np.float32) / max(px_per_mm, 1e-6)
    opening = openings_mask(points, w, h)
    to_edge, nearest = ndimage.distance_transform_edt(opening, return_indices=True)
    share = _smoothstep((facing - FACING[0]) / (FACING[1] - FACING[0]))
    share *= _smoothstep(pv.bilinear(depth, q) / FEATHER_MM)
    edge_share = share.copy()                    # the border's own ramps: what the level field is read over
    # a lid texel the drawing's opening covers (the sculpt's lid hangs lower than the drawing's) is the liner: it reads the picture
    # just outside the opening, a little past its edge, and deeper in than LID_MARGIN_MM gives way to the views
    within = opening[qr, qc]
    inward = to_edge[qr, qc] / max(px_per_mm, 1e-6)
    edge_px = np.stack([nearest[1][qr, qc] + 0.5, nearest[0][qr, qc] + 0.5], axis=1)
    step = edge_px - q
    step /= np.maximum(np.linalg.norm(step, axis=1, keepdims=True), 1e-6)
    carried = np.where((within & (inward <= LID_MARGIN_MM))[:, None], edge_px + step * LID_PUSH_MM * px_per_mm, q)
    share *= np.where(within, np.clip(1.0 - (inward - LID_MARGIN_MM) / LID_FADE_MM, 0.0, 1.0), 1.0)
    if hair is not None and hair.any():
        # the hair's edge a little soft (a millimetre and a half): the share leaves it gradually, never as a line
        soft = ndimage.gaussian_filter((hair & ~_eyes_and_brows(points, w, h)).astype(np.float32), 1.5 * px_per_mm)
        share *= 1.0 - np.clip(2.0 * soft[qr, qc], 0.0, 1.0)
    usable = ok & (facing > FACING[0]) & (excluded < 0.01) & ~within
    share = np.where(ok, share * (1.0 - excluded), 0.0)
    edge_share = np.where(ok, edge_share, 1.0)

    sampled = np.zeros((m, 3), np.float32)
    blurred = np.stack([ndimage.gaussian_filter(rgb[..., k].astype(np.float32), PREFILTER_PX * w / 2016.0 + 1e-6) for k in range(3)], axis=-1)
    live = np.flatnonzero(usable)
    for s in range(0, len(live), 500_000):
        sel = live[s:s + 500_000]
        for k in range(3):
            sampled[sel, k] = ndimage.map_coordinates(blurred[..., k], [carried[sel, 1] - 0.5, carried[sel, 0] - 0.5], order=3, mode="nearest")
    sampled = np.clip(sampled, 0.0, 1.0)
    lit = np.flatnonzero(share > 0.05)
    unlit = 0.0
    if len(lit) > 200 and delight > 0:
        out, unlit = P.unlight(sampled[lit], n[lit].astype(np.float32), share[lit].astype(np.float32), float(delight) * DELIGHT_SHARE)
        sampled[lit] = out
    lin_p = P.srgb_to_linear(sampled).astype(np.float64)
    lin_b = P.srgb_to_linear(np.asarray(base, np.float64))
    eps = 1e-4
    # the face's gain: the median over the texels the portrait decides (its features are a few tenths of them), so hair or a
    # shadow at the border cannot set it
    sel = usable & (share >= TONE_LEVEL_SHARE)
    if sel.sum() < 100:
        sel = usable & (share > 0.3)
    gain = np.exp(np.median(np.log(np.maximum(lin_b[sel], eps) / np.maximum(lin_p[sel], eps)), axis=0)) if sel.any() else np.ones(3)
    adj = lin_p * gain
    # the level field: the views' light and the portrait's, each averaged (a Gaussian over the border's texels, which are skin
    # and nothing else: no features lie there), their difference the correction; it fades out inside the face
    log_b, log_a = np.log(np.maximum(lin_b, eps)), np.log(np.maximum(adj, eps))
    # the border's skin: inside the face's outline (not the neck, the hair or the background beyond it), and where the portrait
    # and the views differ by about the face's gain (a shadow, a brow or the hair's edge in either is not the level)
    gap = log_b - log_a
    typical = np.median(gap[usable], axis=0) if usable.any() else np.zeros(3)
    skin_like = usable & (pv.bilinear(depth, q) > 0.0) & (np.abs(gap - typical).max(axis=1) < LEVEL_OUTLIER)
    if hair is not None and hair.any():
        skin_like &= ~ndimage.binary_dilation(hair, iterations=max(1, int(round(px_per_mm))))[qr, qc]
    ring = np.where(skin_like, (1.0 - share) ** 2, 0.0)
    cell = TONE_CELL_M
    ix = np.floor((p[:, 0] - p[:, 0].min()) / cell).astype(np.int64)
    iy = np.floor((p[:, 1] - p[:, 1].min()) / cell).astype(np.int64)
    gw, gh = int(ix.max()) + 1, int(iy.max()) + 1
    flat = iy * gw + ix
    count = np.maximum(np.bincount(flat, minlength=gw * gh), 1)
    sigma = TONE_SIGMA_M / cell
    blur = lambda values: ndimage.gaussian_filter((np.bincount(flat, values, minlength=gw * gh) / count).reshape(gh, gw), sigma)  # noqa: E731
    den = blur(ring)
    field = np.zeros((m, 3))
    for k in range(3):
        diff = (blur(ring * log_b[:, k]) - blur(ring * log_a[:, k])) / np.maximum(den, 1e-6)
        field[:, k] = np.clip(diff * den / (den + 0.05), -0.4, 0.4).reshape(-1)[flat]
    final_lin = adj * np.exp(field * (1.0 - share)[:, None])
    lin = lin_b * (1.0 - share)[:, None] + final_lin * share[:, None]
    colour = P.linear_to_srgb(lin).astype(np.float32)
    carried = int((share > 0.5).sum())
    log(f"Face from the portrait: {carried} texels decided by it, gain {np.round(gain, 3).tolist()}, {unlit:.1f}% of its light divided out.")
    return {"colour": colour, "share": share.astype(np.float32), "gain": gain, "unlit": unlit, "carried": carried, "q": q, "sampled": sampled}


PORTRAIT_NORMAL_GAIN = 0.48   # crisp Marigold portrait high-frequency micro-relief (eyelids, nostrils, philtrum, lips) without over-bending macro nose/cheeks
PORTRAIT_NORMAL_SIGMA = 6.5   # (per 2016 px) tight micro-detail cutoff so macro nose/brow curvature comes purely from 3D geometry


def project_normal(*, normal_rgb: np.ndarray, fit: dict[str, Any], q: np.ndarray, share: np.ndarray,
                   texels: Any, face_rows: np.ndarray, face_normals: np.ndarray,
                   V: np.ndarray, F: np.ndarray, uvs: np.ndarray, face_uvs: np.ndarray,
                   vnormals: np.ndarray, out_size: int = 2048) -> np.ndarray:
    """Project high-frequency camera-space surface normal detail from Marigold Normals (`normal_rgb`, (H, W, 3) float 0..1)
    through the exact fitted portrait warp `q` into a tangent-space UV normal map `(out_size, out_size, 3)` uint8."""
    from anatomy.grow import relief

    h, w = normal_rgb.shape[:2]
    n_cam = np.asarray(normal_rgb, np.float64) * 2.0 - 1.0
    n_cam /= np.maximum(np.linalg.norm(n_cam, axis=-1, keepdims=True), 1e-6)
    sigma = max(1.5, PORTRAIT_NORMAL_SIGMA * (w / 2016.0))
    low = np.stack([ndimage.gaussian_filter(n_cam[..., k], sigma) for k in range(3)], axis=-1)
    low /= np.maximum(np.linalg.norm(low, axis=-1, keepdims=True), 1e-6)
    delta_cam = n_cam - low

    active = np.flatnonzero((share > 0.02) & (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h))
    out = np.zeros((out_size, out_size, 3), np.float64)
    out[..., 2] = 1.0
    if not len(active):
        return np.clip(np.rint((out * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)

    sampled = np.zeros((len(active), 3), np.float64)
    qy = q[active, 1] - 0.5
    qx = q[active, 0] - 0.5
    for k in range(3):
        sampled[:, k] = ndimage.map_coordinates(delta_cam[..., k], [qy, qx], order=1, mode="nearest")

    # OpenGL camera-to-world rotation matches Marigold's (+X right, +Y up, +Z toward camera) convention
    rot = cam.to_world(fit["camera"])[:3, :3]
    delta_world = sampled @ rot.T

    # Per-texel tangent frame (T along +u, B along +v, N outward)
    tang = relief.tangents(V, F, uvs, face_uvs, vnormals)
    rows = face_rows[active]
    f_idx = texels.face[rows]
    bary = texels.bary[rows].astype(np.float64)
    fu = np.asarray(face_uvs, np.int64)[f_idx]
    N = np.asarray(face_normals[active], np.float64)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    T = np.einsum("ij,ijk->ik", bary, tang[fu, :3])
    T = T - N * np.einsum("ij,ij->i", T, N)[:, None]
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    handed = np.where(np.einsum("ij,ij->i", bary, tang[fu, 3]) < 0.0, -1.0, 1.0)
    B = np.cross(N, T) * handed[:, None]

    w_s = np.clip(share[active].astype(np.float64), 0.0, 1.0) * PORTRAIT_NORMAL_GAIN
    tx = np.clip(np.einsum("ij,ij->i", delta_world, T) * w_s, -0.45, 0.45)
    ty = np.clip(np.einsum("ij,ij->i", delta_world, B) * w_s, -0.45, 0.45)

    # Map texel index from texels.size (typically 4096) onto out_size (2048) via mean accumulation
    t_idx = texels.index[rows]
    tr = (t_idx // texels.size) * out_size // texels.size
    tc = (t_idx % texels.size) * out_size // texels.size
    flat = tr * out_size + tc
    cnt = np.bincount(flat, minlength=out_size * out_size).astype(np.float64)
    sum_x = np.bincount(flat, weights=tx, minlength=out_size * out_size)
    sum_y = np.bincount(flat, weights=ty, minlength=out_size * out_size)
    hit = cnt > 0
    nx = np.zeros(out_size * out_size, np.float64)
    ny = np.zeros(out_size * out_size, np.float64)
    nx[hit] = sum_x[hit] / cnt[hit]
    ny[hit] = sum_y[hit] / cnt[hit]
    nz = np.sqrt(np.maximum(1.0 - nx * nx - ny * ny, 0.25))
    n = np.stack([nx, ny, nz], axis=-1).reshape(out_size, out_size, 3)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    return np.clip(np.rint((n * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
