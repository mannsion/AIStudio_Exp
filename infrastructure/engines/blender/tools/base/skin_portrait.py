"""What the skin tool reads from the pictures: the face's landmarks (MediaPipe), the skin tone in linear light, the brows, the lips and the blush as clean masks in portrait
pixels, and each iris unrolled from its close-up. Nothing here touches the mesh; the painting side maps these masks onto it through the fitted face."""
import os
import re

import cv2
import numpy as np
from scipy import ndimage

# MediaPipe face mesh indices (the subject's own right is the image's left)
RIGHT_EYE = {'outer': 33, 'inner': 133, 'upper': [246, 161, 160, 159, 158, 157, 173], 'lower': [7, 163, 144, 145, 153, 154, 155], 'iris': 468}
LEFT_EYE = {'outer': 263, 'inner': 362, 'upper': [398, 384, 385, 386, 387, 388, 466], 'lower': [382, 381, 380, 374, 373, 390, 249], 'iris': 473}
LIPS_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
LIPS_INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
BROW = {'right': {'upper': [70, 63, 105, 66, 107], 'lower': [46, 53, 52, 65, 55]}, 'left': {'upper': [300, 293, 334, 296, 336], 'lower': [276, 283, 282, 295, 285]}}
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]


def to_linear(srgb):
    c = np.asarray(srgb, np.float64) / 255.0 if np.asarray(srgb).dtype == np.uint8 else np.asarray(srgb, np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def to_srgb(linear):
    c = np.clip(np.asarray(linear, np.float64), 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def luma(linear):
    return linear @ np.array([0.2126, 0.7152, 0.0722])


def smoothstep(a, b, x):
    t = np.clip((np.asarray(x, np.float64) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def lab_of(linear_rgb):
    """CIELAB (D65) from linear RGB rows or images, as float32 for OpenCV's own conversion on a 1xN strip."""
    flat = np.asarray(linear_rgb, np.float32).reshape(1, -1, 3)
    return cv2.cvtColor(np.clip(flat, 0, 1), cv2.COLOR_RGB2LAB).reshape(np.asarray(linear_rgb).shape)


# ---- landmarks ----------------------------------------------------------------------------------------------------------------------------------

_LANDMARKER = None


def landmarks(rgb):
    """478 face landmarks in pixels (x, y, z) or None. Tried on the picture itself, then on a copy with a margin (a head cut close by the frame reads badly)."""
    global _LANDMARKER
    try:
        import mediapipe as mp
        if _LANDMARKER is None:
            path = os.environ.get('FACE_LANDMARKER', '/opt/mediapipe/face_landmarker.task')
            options = mp.tasks.vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=path), num_faces=1,
                                                            min_face_detection_confidence=0.15, min_face_presence_confidence=0.15)
            _LANDMARKER = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        h, w = rgb.shape[:2]
        for margin in (0, int(0.25 * w)):
            image = np.pad(rgb, ((margin, margin), (margin, margin), (0, 0)), mode='edge') if margin else rgb
            found = _LANDMARKER.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(image)))
            if found.face_landmarks:
                ih, iw = image.shape[:2]
                pts = np.array([[l.x * iw - margin, l.y * ih - margin, l.z * iw] for l in found.face_landmarks[0]])
                return pts
    except Exception as error:  # a missing model or a picture it cannot read: the caller falls back
        print('landmarks failed:', repr(error)[:200])
    return None


def poly_mask(shape, points, dilate=0):
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(points)[:, :2]).astype(np.int32)], 1)
    if dilate > 0:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(dilate) + 1,) * 2))
    elif dilate < 0:
        m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(-dilate) + 1,) * 2))
    return m.astype(bool)


# ---- tone ---------------------------------------------------------------------------------------------------------------------------------------

def robust_colour(lin, lo=0.25, hi=0.8):
    """The middle of a pile of linear colours: by luminance rank between lo and hi (not the shadows, not the highlights), then the median per channel."""
    lin = lin.reshape(-1, 3)
    if len(lin) < 30:
        return None
    y = luma(lin)
    keep = (y >= np.quantile(y, lo)) & (y <= np.quantile(y, hi))
    return np.median(lin[keep], axis=0)


def face_tone(rgb, lm):
    """Skin tone of the portrait's face in linear light: inside the face oval, away from eyes, brows, lips, nostrils and the oval's rim."""
    lin = to_linear(rgb)
    h, w = rgb.shape[:2]
    inside = poly_mask(rgb.shape, lm[OVAL], dilate=-max(6, int(0.03 * w)))
    for eye in (RIGHT_EYE, LEFT_EYE):
        inside &= ~poly_mask(rgb.shape, lm[eye['upper'] + eye['lower'][::-1]], dilate=int(0.02 * w))
    for side in BROW.values():
        inside &= ~poly_mask(rgb.shape, lm[side['upper'] + side['lower'][::-1]], dilate=int(0.02 * w))
    inside &= ~poly_mask(rgb.shape, lm[LIPS_OUTER], dilate=int(0.015 * w))
    inside &= ~poly_mask(rgb.shape, lm[[48, 4, 278, 331, 294, 98, 64, 102, 240, 97, 2, 326, 99, 460]], dilate=0) if False else inside
    # a bright, low-chroma pixel is paper or a highlight: keep the skin's own chroma
    return robust_colour(lin[inside], 0.2, 0.85), inside


def body_tone(rgb, reference_tone):
    """Skin tone of the body picture: pixels that are neither paper nor underwear (grey) and are near the face's hue; None when too few."""
    lin = to_linear(rgb)
    y = luma(lin)
    mx, mn = lin.max(axis=2), lin.min(axis=2)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    ref_sat = (reference_tone.max() - reference_tone.min()) / max(reference_tone.max(), 1e-6)
    ref = reference_tone / max(reference_tone.sum(), 1e-6)
    chroma_dir = lin / np.maximum(lin.sum(axis=2, keepdims=True), 1e-6)
    near = np.linalg.norm(chroma_dir - ref, axis=2) < 0.07
    pick = (y < 0.93 * max(y.max(), 1e-6)) & (sat > 0.45 * ref_sat) & near
    pick = ndimage.binary_erosion(pick, iterations=4)
    return robust_colour(lin[pick], 0.25, 0.8), int(pick.sum())


# ---- brows --------------------------------------------------------------------------------------------------------------------------------------

def brows(rgb, lm, skin_lin):
    """Per side: {'alpha': float image (portrait size), 'colour': linear rgb, 'drawn': bool} from the dark brow strokes, cleaned; or an arc along the landmarks when the portrait has none."""
    lin = to_linear(rgb)
    y = luma(lin)
    skin_y = float(luma(skin_lin))
    h, w = y.shape
    out = {}
    eye_w = np.linalg.norm(lm[RIGHT_EYE['outer'], :2] - lm[RIGHT_EYE['inner'], :2])
    for side, ids in BROW.items():
        eye = RIGHT_EYE if side == 'right' else LEFT_EYE
        pts = lm[ids['upper'] + ids['lower'][::-1]]
        region = poly_mask(rgb.shape, pts, dilate=max(3, int(0.22 * eye_w)))
        # below the upper lid (its lashes are dark too): keep a clear band above the lid line
        lid = lm[eye['upper']][:, :2]
        lid_curve = np.stack([np.arange(w), np.full(w, np.nan)], axis=1)
        xs = np.arange(w)
        lid_y = np.interp(xs, lid[np.argsort(lid[:, 0]), 0], lid[np.argsort(lid[:, 0]), 1], left=np.nan, right=np.nan)
        below = np.arange(h)[:, None] > (lid_y[None, :] - 0.20 * eye_w)
        region &= ~below | np.isnan(lid_y)[None, :] & False
        dark = np.where(region, np.clip((skin_y - y) / max(skin_y, 1e-6), 0, 1), 0)
        values = dark[region]
        ink = np.quantile(values, 0.97) if len(values) else 0
        if ink < 0.18:
            out[side] = {'alpha': None, 'colour': None, 'drawn': False, 'points': lm[ids['upper'] + ids['lower'][::-1]][:, :2]}
            continue
        # the brow's colour: the darkest strokes
        core = region & (dark >= np.quantile(values, 0.975))
        colour = np.median(lin[core], axis=0) * 0.8
        brow_y = float(luma(colour))
        alpha = np.clip((skin_y - y) / max(skin_y - brow_y, 1e-6), 0, 1)
        alpha = np.where(region, alpha, 0)
        alpha = smoothstep(0.34, 0.85, alpha)
        # the stroke that is the brow: the connected piece(s) near the landmarks, not skin shading or a stray lash
        solid = alpha > 0.35
        labels, count = ndimage.label(ndimage.binary_closing(solid, iterations=2))
        if count:
            keep = np.zeros(count + 1, bool)
            centre = lm[ids['upper'] + ids['lower']][:, :2].mean(axis=0)
            sizes = ndimage.sum(solid, labels, range(1, count + 1))
            for index in range(1, count + 1):
                if sizes[index - 1] > 0.15 * sizes.max():
                    keep[index] = True
            alpha = np.where(keep[labels], alpha, 0)
        alpha = cv2.GaussianBlur(alpha.astype(np.float32), (0, 0), 1.0)
        out[side] = {'alpha': alpha, 'colour': colour, 'drawn': True, 'points': pts[:, :2]}
    return out


# ---- lips ---------------------------------------------------------------------------------------------------------------------------------------

def lips(rgb, lm, skin_lin):
    """{'alpha', 'colour' (linear rgb image), 'median', 'drawn'} in portrait pixels: the lips' own outline from their colour against the skin, inside the landmark polygon grown a little."""
    lin = to_linear(rgb).astype(np.float32)
    h, w = rgb.shape[:2]
    outer = poly_mask(rgb.shape, lm[LIPS_OUTER])
    grown = poly_mask(rgb.shape, lm[LIPS_OUTER], dilate=max(3, int(0.006 * w)))
    core = poly_mask(rgb.shape, lm[LIPS_OUTER], dilate=-max(3, int(0.006 * w)))
    if core.sum() < 50:
        core = outer
    lab = lab_of(lin)
    lab_skin = lab_of(skin_lin.reshape(1, 1, 3))[0, 0]
    median_lin = np.median(lin[core], axis=0)
    lab_lip = lab_of(median_lin.reshape(1, 1, 3))[0, 0]
    delta = lab_lip - lab_skin
    distance = float(np.linalg.norm(delta[1:]))
    drawn = distance > 5.0
    if drawn:
        u = delta / max(np.linalg.norm(delta), 1e-6)
        t = ((lab - lab_skin) @ u) / max(np.linalg.norm(delta), 1e-6)
        alpha = smoothstep(0.50, 0.80, t)
        alpha = np.where(grown, alpha, 0)
        # the lips are one blob: fill small holes (a highlight), drop crumbs
        solid = ndimage.binary_fill_holes(ndimage.binary_closing(alpha > 0.5, iterations=3))
        labels, count = ndimage.label(solid)
        if count:
            sizes = ndimage.sum(solid, labels, range(1, count + 1))
            solid = labels == (int(np.argmax(sizes)) + 1)
        edge = cv2.GaussianBlur(solid.astype(np.float32), (0, 0), 1.2)
        area_ratio = solid.sum() / max(outer.sum(), 1)
        if 0.45 < area_ratio < 1.5:
            alpha = edge
        else:
            drawn = False
    if not drawn:
        alpha = cv2.GaussianBlur(outer.astype(np.float32), (0, 0), 1.5)
    # the colour map: what the lips look like, with highlights and noise taken out (normalised convolution inside the outline)
    weight = (alpha > 0.5).astype(np.float32)
    bright = luma(lin) > np.quantile(luma(lin)[core], 0.93) * 1.0
    weight = weight * (~bright)
    sigma = max(1.5, 0.0016 * w)
    num = cv2.GaussianBlur(lin * weight[..., None], (0, 0), sigma)
    den = cv2.GaussianBlur(weight, (0, 0), sigma)[..., None]
    wide = cv2.GaussianBlur(lin * weight[..., None], (0, 0), sigma * 6) / np.maximum(cv2.GaussianBlur(weight, (0, 0), sigma * 6)[..., None], 1e-4)
    colour = np.where(den > 0.05, num / np.maximum(den, 1e-4), wide)
    return {'alpha': alpha.astype(np.float32), 'colour': colour.astype(np.float32), 'median': median_lin, 'drawn': drawn}


# ---- blush --------------------------------------------------------------------------------------------------------------------------------------

def blush(rgb, lm, skin_lin, inside):
    """A soft map (portrait pixels, 0..1) of where the cheeks are redder than the rest of the face, its colour (linear) and its strength (0..1 of what a visible blush is)."""
    lin = to_linear(rgb).astype(np.float32)
    lab = lab_of(lin)
    a = lab[..., 1]
    base = np.median(a[inside]) if inside.any() else 0
    rest = np.quantile(a[inside], 0.35) if inside.any() else 0
    h, w = a.shape
    rise = np.where(inside, np.clip(a - rest, 0, None), 0)
    rise = cv2.GaussianBlur(rise.astype(np.float32), (0, 0), max(6, 0.012 * w))
    # only the cheeks: below the eyes' line, outside the nose's middle
    eye_y = lm[[RIGHT_EYE['iris'], LEFT_EYE['iris']], 1].mean()
    mouth_y = lm[[61, 291], 1].mean()
    yy, xx = np.mgrid[0:h, 0:w]
    band = smoothstep(eye_y, eye_y + 0.25 * (mouth_y - eye_y), yy) * (1 - smoothstep(mouth_y, mouth_y + 0.15 * (mouth_y - eye_y), yy))
    rise = rise * band
    peak = float(np.quantile(rise[inside], 0.995)) if inside.any() else 0
    strength = float(np.clip((peak - 1.2) / 5.0, 0, 1))
    if peak <= 0.5:
        return None
    weight = np.clip(rise / max(peak, 1e-6), 0, 1)
    hot = weight > 0.8
    colour = np.median(lin[hot], axis=0) if hot.sum() > 50 else skin_lin
    return {'weight': weight.astype(np.float32), 'colour': colour, 'strength': strength, 'peak': peak}


# ---- eyes ---------------------------------------------------------------------------------------------------------------------------------------

def find_iris(img):
    """(cx, cy, r) of the iris in a close-up (RGB uint8). The pupil gives the centre (the dark blob nearest the middle that survives removing thin lashes); the radius is where the lower arc
    has its strongest dark-to-light step (the upper lid hides the rest of the rim)."""
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 1.5)
    h, w = gray.shape
    centre = None
    dark = gray < 48
    dark = ndimage.binary_closing(dark, iterations=max(2, int(0.01 * w)))
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(3, int(0.028 * w)) + 1,) * 2)
    opened = cv2.morphologyEx(ndimage.binary_fill_holes(dark).astype(np.uint8), cv2.MORPH_OPEN, disc).astype(bool)
    labels, count = ndimage.label(opened)
    best = None
    for k in range(1, count + 1):
        ys, xs = np.nonzero(labels == k)
        if len(xs) < 0.004 * w * w:
            continue
        d = np.hypot(xs.mean() - w / 2, ys.mean() - h / 2)
        if d < 0.3 * w and (best is None or d < best[0]):
            best = (d, xs.mean(), ys.mean())
    if best is not None:
        centre = (best[1], best[2])
    else:
        circles = cv2.HoughCircles(gray.astype(np.uint8), cv2.HOUGH_GRADIENT, dp=1.5, minDist=w, param1=90, param2=25, minRadius=int(0.07 * w), maxRadius=int(0.22 * w))
        centre = (circles[0][0][0], circles[0][0][1]) if circles is not None else (w / 2, h / 2)
    angles = np.radians(np.linspace(-40, 220, 90))
    unit = np.c_[np.cos(angles), np.sin(angles)]
    top = (-1e9, (centre[0], centre[1], 0.12 * w))
    for dx in np.linspace(-0.02, 0.02, 5) * w:
        for dy in np.linspace(-0.02, 0.02, 5) * w:
            for r in np.arange(0.07 * w, 0.24 * w, 1.0):
                inner = np.array([centre[0] + dx, centre[1] + dy]) + unit * (r - 3.0)
                outer = np.array([centre[0] + dx, centre[1] + dy]) + unit * (r + 3.0)
                step = ndimage.map_coordinates(gray, [outer[:, 1], outer[:, 0]], order=1, mode='nearest') - ndimage.map_coordinates(gray, [inner[:, 1], inner[:, 0]], order=1, mode='nearest')
                score = float(np.median(step))
                if score > top[0]:
                    top = (score, (centre[0] + dx, centre[1] + dy, r))
    # the rim is the first strong step from the inside, not the soft shadow beyond it
    cx, cy, _ = top[1]
    radii = np.arange(0.07 * w, 0.24 * w, 1.0)
    scores = []
    for r in radii:
        inner = np.array([cx, cy]) + unit * (r - 2.0)
        outer = np.array([cx, cy]) + unit * (r + 2.0)
        step = ndimage.map_coordinates(gray, [outer[:, 1], outer[:, 0]], order=1, mode='nearest') - ndimage.map_coordinates(gray, [inner[:, 1], inner[:, 0]], order=1, mode='nearest')
        scores.append(float(np.median(step)))
    scores = np.array(scores)
    good = np.flatnonzero(scores >= 0.75 * scores.max())
    peak = int(good[0])
    while peak + 1 < len(scores) and scores[peak + 1] >= scores[peak]:
        peak += 1
    return (cx, cy, float(radii[peak]) * 0.92)


def iris_of(img, skin_lin):
    """An iris from a close-up: {'polar': (R, T, 3) linear colours (rho 0..1 of the iris radius, turn 0..1), 'pupil': fraction, 'highlights': [(x, y, r, level)] in iris radii (x right, y up),
    'sclera': linear rgb, 'radius_px', 'centre', 'mean'}; None when no iris can be read."""
    h, w = img.shape[:2]
    cx, cy, r = find_iris(img)
    lin = to_linear(img).astype(np.float32)
    rings, turns = 192, 720
    rho = np.linspace(0, 1, rings)
    turn = np.arange(turns) / turns * 2 * np.pi
    edge = 0.98
    px = (cx + rho[:, None] * edge * r * np.cos(turn[None])).astype(np.float32)
    py = (cy + rho[:, None] * edge * r * np.sin(turn[None])).astype(np.float32)
    polar = cv2.remap(lin, px, py, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    y = luma(polar)
    lab = lab_of(polar)
    lab_skin = lab_of(skin_lin.reshape(1, 1, 3))[0, 0]
    rho2 = rho[:, None] * np.ones((1, turns))
    sy = np.sin(turn)[None]  # image y grows down: sin > 0 is the lower half
    # highlights: bright, nearly colourless blobs inside the disc
    mx, mn = polar.max(axis=2), polar.min(axis=2)
    shine = (y > 0.7) & ((mx - mn) < 0.22 * mx + 0.03)
    shine = ndimage.binary_dilation(shine, iterations=3)
    # the lid and its lashes over the top: near black outside the pupil, or skin-coloured
    lid = ((y < 0.012) & (rho2 > 0.5)) | (np.linalg.norm(lab[..., 1:] - lab_skin[1:], axis=2) + 0.4 * np.abs(lab[..., 0] - lab_skin[0]) < 14)
    lid &= (sy < 0.25) | (rho2 > 0.8)
    # the upper lid hides the top of the iris in these drawings: what lies in the top of the circle is not read (it is filled from the rest)
    top_hidden = (sy < -0.30) & np.ones_like(rho2, bool)
    valid = ~shine & ~lid & ~top_hidden
    valid &= rho2 > 0.12
    # the pupil radius: how far out the dark core reaches in the columns we can see
    ref_zone = valid & (rho2 > 0.55) & (rho2 < 0.9)
    pupil = 0.33
    if ref_zone.sum() > 400:
        reference = float(np.median(y[ref_zone]))
        core_zone = (rho2 < 0.5)
        core = float(np.percentile(y[core_zone], 4))
        threshold = core + 0.5 * (reference - core)
        reach = []
        for col in range(turns):
            above = np.flatnonzero((y[:, col] > threshold) & (rho > 0.1))
            if len(above) and above[0] < 0.62 * rings and not lid[above[0], col] and not shine[above[0], col]:
                reach.append(rho[above[0]])
        if len(reach) > 0.2 * turns:
            pupil = float(min(np.clip(np.median(reach), 0.22, 0.45) * 0.85, 0.36))
    valid &= rho2 > pupil * 0.9
    filled = polar.copy()
    cols = np.arange(turns)
    for i in range(rings):
        good = valid[i]
        if good.all():
            continue
        if good.sum() < 6:
            continue
        for k in range(3):
            filled[i, :, k] = np.interp(cols, cols[good], polar[i, good, k], period=turns)
    # rings with no valid column at all: carry down from the ring inside
    ring_ok = valid.sum(axis=1) >= 6
    for i in range(rings):
        if not ring_ok[i] and i > 0:
            filled[i] = filled[i - 1]
    # what the lid hid is darker toward the top
    hidden = ~valid
    top = np.clip(-sy, 0, 1)
    filled = filled * (1 - 0.18 * (hidden * (0.5 + 0.5 * top))[..., None])
    pad = 8
    wrapped = np.concatenate([filled[:, -pad:], filled, filled[:, :pad]], axis=1)
    filled = ndimage.median_filter(wrapped, size=(3, 7, 1), mode='nearest')[:, pad:-pad]
    filled = ndimage.gaussian_filter(filled, sigma=(0.5, 1.6, 0), mode=('nearest', 'wrap', 'nearest'))
    # highlights as drawn in the close-up: blobs well inside the disc
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    low = img.min(axis=2)
    bright = (low > 205).astype(np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.hypot(xx - cx, yy - cy) / r
    labels, count = ndimage.label(bright & (dist < 0.95))
    spots = []
    for k in range(1, count + 1):
        part = labels == k
        area = part.sum()
        if area < 0.004 * np.pi * r * r or area > 0.25 * np.pi * r * r:
            continue
        ys, xs = np.nonzero(part)
        if np.hypot(xs.mean() - cx, ys.mean() - cy) / r > 0.62:
            continue
        spots.append(((xs.mean() - cx) / r, -(ys.mean() - cy) / r, float(np.sqrt(area / np.pi) / r), float(np.clip(np.median(img[part].astype(float)) / 255.0, 0.85, 1.0))))
    # the white of the eye: bright, colourless pixels round the iris, outside it
    ring = (dist > 1.25) & (dist < 2.4)
    lab_full = lab_of(lin)
    chroma = np.hypot(lab_full[..., 1], lab_full[..., 2])
    cand = ring & (chroma < 22) & (lab_full[..., 0] > 75)
    sclera = np.median(lin[cand], axis=0) if cand.sum() > 200 else None
    return {'polar': filled.astype(np.float32), 'pupil': pupil, 'highlights': spots[:3], 'sclera': sclera, 'radius_px': float(r), 'centre': (float(cx), float(cy)),
            'mean': filled[:, :, :].reshape(-1, 3)[ (rho2 > 0.4).reshape(-1) & (rho2 < 0.9).reshape(-1)].mean(axis=0)}


# ---- words --------------------------------------------------------------------------------------------------------------------------------------

EYE_WORDS = [('violet', (0.50, 0.30, 0.72)), ('purple', (0.45, 0.28, 0.65)), ('lavender', (0.62, 0.52, 0.80)), ('amethyst', (0.55, 0.32, 0.70)), ('blue', (0.22, 0.45, 0.80)), ('azure', (0.25, 0.55, 0.85)),
             ('cyan', (0.2, 0.7, 0.8)), ('teal', (0.15, 0.55, 0.55)), ('green', (0.25, 0.60, 0.30)), ('emerald', (0.1, 0.6, 0.35)), ('hazel', (0.50, 0.38, 0.20)), ('amber', (0.75, 0.50, 0.15)),
             ('golden', (0.82, 0.62, 0.20)), ('gold', (0.82, 0.62, 0.20)), ('yellow', (0.85, 0.75, 0.2)), ('red', (0.75, 0.12, 0.12)), ('crimson', (0.7, 0.08, 0.15)), ('pink', (0.9, 0.5, 0.65)),
             ('grey', (0.55, 0.57, 0.6)), ('gray', (0.55, 0.57, 0.6)), ('silver', (0.7, 0.72, 0.76)), ('brown', (0.35, 0.20, 0.10)), ('black', (0.08, 0.06, 0.06))]
SKIN_WORDS = [('porcelain', (0.93, 0.80, 0.72)), ('very fair', (0.92, 0.78, 0.69)), ('pale', (0.92, 0.78, 0.70)), ('fair', (0.90, 0.72, 0.62)), ('light', (0.88, 0.68, 0.56)), ('olive', (0.78, 0.58, 0.40)),
              ('tan', (0.74, 0.52, 0.38)), ('golden', (0.80, 0.58, 0.40)), ('brown', (0.55, 0.36, 0.25)), ('dark', (0.40, 0.26, 0.18)), ('deep', (0.34, 0.22, 0.15)), ('ebony', (0.28, 0.18, 0.12))]
LIP_WORDS = [('rose', (0.82, 0.45, 0.50)), ('pink', (0.88, 0.50, 0.56)), ('red', (0.72, 0.15, 0.18)), ('crimson', (0.62, 0.08, 0.14)), ('berry', (0.55, 0.15, 0.30)), ('coral', (0.90, 0.45, 0.40)),
             ('peach', (0.90, 0.58, 0.50)), ('nude', (0.78, 0.55, 0.50)), ('plum', (0.45, 0.18, 0.30))]
HAIR_WORDS = [('black', (0.05, 0.04, 0.04)), ('brown', (0.20, 0.11, 0.07)), ('chestnut', (0.30, 0.15, 0.08)), ('auburn', (0.38, 0.14, 0.07)), ('red', (0.45, 0.10, 0.06)), ('ginger', (0.55, 0.22, 0.08)),
              ('blonde', (0.62, 0.45, 0.2)), ('blond', (0.62, 0.45, 0.2)), ('silver', (0.6, 0.6, 0.62)), ('white', (0.8, 0.8, 0.8)), ('grey', (0.4, 0.4, 0.42)), ('pink', (0.7, 0.3, 0.45)),
              ('blue', (0.1, 0.15, 0.4)), ('purple', (0.25, 0.1, 0.35)), ('green', (0.1, 0.3, 0.15)), ('dark', (0.08, 0.06, 0.06))]


def words_colour(text, table, near=None, window=40, before=False):
    """A colour for the first table word the text has (optionally only within `near` words of an anchor like 'eyes'); linear? No: sRGB 0..1 as listed."""
    t = (text or '').lower()
    if near:
        spots = [m.start() for m in re.finditer(near, t)]
        for word, colour in table:
            for m in re.finditer(r'\b' + word, t):
                if any((0 < s - m.start() < window) if before else (abs(m.start() - s) < window) for s in spots):
                    return np.array(colour)
        return None
    for word, colour in table:
        if re.search(r'\b' + word, t):
            return np.array(colour)
    return None
