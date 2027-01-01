"""The eyes' colours measured from a picture, for the rig's eyeballs (`eyes.json`).

`measure(rgb, eyes)` reads each eye inside its opening, the polygon of the eye's points in the picture (the vision record's
six eye points, or the skin's lid rim projected through a view's camera), grown by GROW about its centre (detected points
sit inside the corners) and shrunk by RIM_SHRINK of the eye's width so the
liner, lashes and lid edge stay out:

- the dark part is the iris with its pupil (Otsu's threshold of the luminance inside the opening); the iris is its connected
  piece nearest the opening's centre;
- the iris colour is the median of its ring (RING of its radius from its centre: past the pupil, inside the dark limbal
  edge), leaving out the ring's PUPIL_SHARE darkest pixels (the lid's shadow, the pupil's rim) and its brightest
  HIGHLIGHT_SHARE (catch lights);
- the white is the median of the bright pixels with little colour (chroma under WHITE_CHROMA), its darker SHADE_SHARE (the
  lids' shadow) and brightest HIGHLIGHT_SHARE left out;
- the iris's width is its widest run across the rows within a third of its height of its centre, as a share of the eye's
  width (its two corners).

Two eyes whose iris colours lie within AGREE_DE (ΔE76) are averaged; otherwise the eye with the larger measured iris is kept
and the difference is reported. `eyes.json`: {"source": "portrait" | "view" | "none", "irisColor": "#rrggbb", "scleraColor":
"#rrggbb", "irisShare": number, and when the eyes are big enough to read their rings: "irisProfile": [IRIS_BINS "#rrggbb"] (the
iris ring by ring from the pupil's centre to the limbal edge, catch lights left out), "irisGlow" (how much lighter the iris's bottom
is than its sides, as a share), "pupilShare" (the pupil's radius as a share of the iris's), "irisOffset" ([across, down]: the
iris's centre from the opening's centre as shares of the eye's width, for the record), and where it sits in each opening: "irisSeat"
({"R": [u, v], "L": [u, v]}: across as a share of the opening's width from the picture's left corner, down as a share of the
opening's height from the upper lid; the rig seats the iris there), "irisHeight" (its diameter over the opening's height),
"irisWhite" ([above, below]: the white over and under the iris as shares of the opening's height) and "irisCovered" (the share of
the iris's diameter the lids hide), "openingShape" ({"R": {"up": [...], "low": [...]}, "L": ...}: the opening's upper and lower margins
at OPENING_SHAPE_POINTS places across it as shares of its width, over and under the line between its corners: the rig carries them
onto the character's lids) and "caruncle" ("#rrggbb": the pink at the inner corner)},
colours and share left out when nothing could be measured. The iris's size is a circle fitted to the limbal edge (`find_iris`).
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from scipy import ndimage

from anatomy.grow import paint_views as pv
from anatomy.grow.eyes import OPENING_SHAPE_FROM

RIM_SHRINK = 0.06
RING = (0.55, 0.85)        # the iris's ring, as shares of its radius
PUPIL_SHARE = 0.5          # the ring's darkest share is shadow and edge, not its colour
HIGHLIGHT_SHARE = 0.08
WHITE_CHROMA = 18.0
SHADE_SHARE = 0.7          # the white's darker 70% is the lids' shadow (a picture's white is lit only in its middle)
GROW = 1.12                # detected eye points sit a little inside the opening: the polygon is grown about its centre
AGREE_DE = 10.0
MIN_EYE_PX = 12.0          # an eye narrower than this in the picture is not measured
MIN_IRIS_PX = 12           # pixels


def _hex(rgb: np.ndarray) -> str:
    c = np.clip(np.round(np.asarray(rgb, np.float64) * 255), 0, 255).astype(int)
    return "#" + "".join(f"{v:02x}" for v in c)


def _otsu(values: np.ndarray) -> float:
    hist, edges = np.histogram(values, bins=64, range=(float(values.min()), float(values.max()) + 1e-9))
    centres = 0.5 * (edges[:-1] + edges[1:])
    w = np.cumsum(hist)
    m = np.cumsum(hist * centres)
    total, mean = w[-1], m[-1] / max(w[-1], 1)
    between = (mean * w - m) ** 2 / np.maximum(w * (total - w), 1e-12)
    return float(centres[int(np.argmax(between[:-1]))])


def measure_eye(rgb: np.ndarray, polygon: np.ndarray, corners: tuple[np.ndarray, np.ndarray]) -> dict[str, Any] | None:
    """One eye: {iris (3,), sclera (3,) or None, share, irisPixels} in sRGB 0..1, or None when it cannot be read."""
    from anatomy.grow.paint import luminance, srgb_to_lab

    h, w = rgb.shape[:2]
    width = float(np.linalg.norm(corners[1] - corners[0]))
    if width < MIN_EYE_PX:
        return None
    centre_poly = polygon.mean(axis=0)
    mask = pv.polygon_mask(centre_poly + GROW * (polygon - centre_poly), w, h)
    shrink = max(1, int(round(RIM_SHRINK * width)))
    mask = ndimage.binary_erosion(mask, iterations=shrink)
    if mask.sum() < 4 * MIN_IRIS_PX:
        return None
    pix = rgb[mask].astype(np.float64)
    lum = luminance(pix)
    dark = np.zeros(mask.shape, bool)
    dark[mask] = lum < _otsu(lum)
    labels, count = ndimage.label(dark)
    if not count:
        return None
    centre = polygon.mean(axis=0)
    pieces = ndimage.find_objects(labels)
    best, best_d = 0, np.inf
    for k, sl in enumerate(pieces, start=1):
        ys, xs = np.nonzero(labels[sl] == k)
        if len(ys) < MIN_IRIS_PX:
            continue
        c = np.array([xs.mean() + sl[1].start + 0.5, ys.mean() + sl[0].start + 0.5])
        d = float(np.linalg.norm(c - centre))
        if d < best_d:
            best, best_d = k, d
    if not best:
        return None
    iris_mask = labels == best
    rows, cols = np.nonzero(iris_mask)
    cy, half = rows.mean(), max(1.0, (rows.max() - rows.min() + 1) / 3.0)
    widest = 0
    for r in np.unique(rows[np.abs(rows - cy) <= half]):
        line = iris_mask[r]
        runs = np.diff(np.concatenate(([0], line.astype(np.int8), [0])))
        starts, ends = np.flatnonzero(runs == 1), np.flatnonzero(runs == -1)
        widest = max(widest, int((ends - starts).max()))
    # the ring: between the pupil and the dark limbal edge, by distance from the iris's centre; of it the brighter part
    # (the pupil's rim, the limbus and the lid's shadow are its dark part), catch lights left out
    radius = 0.5 * widest
    centre_px = np.array([cols.mean(), rows.mean()])
    dist = np.hypot(cols - centre_px[0], rows - centre_px[1]) / max(radius, 1.0)
    ring = (dist >= RING[0]) & (dist <= RING[1])
    ip = rgb[rows[ring], cols[ring]].astype(np.float64) if ring.sum() >= MIN_IRIS_PX else rgb[iris_mask].astype(np.float64)
    il = luminance(ip)
    keep = (il >= np.quantile(il, PUPIL_SHARE)) & (il <= np.quantile(il, 1.0 - HIGHLIGHT_SHARE))
    iris = np.median(ip[keep] if keep.sum() >= MIN_IRIS_PX else ip, axis=0)
    bright = mask & ~dark
    sclera = None
    if bright.sum() >= MIN_IRIS_PX:
        bp = rgb[bright].astype(np.float64)
        lab = srgb_to_lab(bp)
        chroma = np.hypot(lab[:, 1], lab[:, 2])
        bl = luminance(bp)
        # the lit white: the lids shade the white's upper part and its corners
        keep = (chroma < WHITE_CHROMA) & (bl >= np.quantile(bl, SHADE_SHARE)) & (bl <= np.quantile(bl, 1.0 - HIGHLIGHT_SHARE))
        if keep.sum() >= MIN_IRIS_PX:
            sclera = np.median(bp[keep], axis=0)
    out = {"iris": iris, "sclera": sclera, "share": widest / width, "irisPixels": int(iris_mask.sum())}
    if width >= MIN_CIRCLE_PX:
        circle = find_iris(rgb, polygon, width)
        rings = iris_rings(rgb, circle[0], circle[1]) if circle is not None else None
        if rings is not None:
            # the circle on the limbal edge is the iris's own size (the dark piece above also holds the lid's shade and the liner)
            body = rings["profile"][int(IRIS_BINS * RING[0]):int(np.ceil(IRIS_BINS * RING[1]))]
            out.update({"share": 2.0 * circle[1] / width, "iris": np.median(body, axis=0), "rings": rings, "circle": circle,
                        "offset": (circle[0] - polygon.mean(axis=0)) / width})
            if len(polygon) == 6:
                out.update(seat_in_opening(polygon, circle[0], circle[1]))
                out["caruncle"] = caruncle_colour(rgb, polygon)
    if sclera is not None:
        out["sclera"] = clean_white(sclera)
    return out


MIN_CIRCLE_PX = 60.0       # an eye narrower than this has too few pixels for its iris's circle and rings
WHITE_LEVEL = 0.86         # a white's luminance is at least this: a picture's white is shaded by the lids and lit unevenly
WHITE_PALE = 0.5           # and its tint (the lids' warm light) is halved
OPENING_SHAPE_POINTS = 9   # the opening's margins are read at this many places across it
CARUNCLE_REACH = 0.05      # the caruncle's colour is read this share of the eye's width about a point just inside the inner corner
IRIS_BINS = 12             # the iris's rings: its radius in this many equal steps, 0 the pupil's centre, 1 the limbal edge
IRIS_SIDES = 50.0          # the limbal edge is searched in the wedges this many degrees about the horizontal: the lids cover its top and bottom
IRIS_RADIUS = (0.17, 0.42) # the iris's radius, as shares of the eye's width, searched
IRIS_SHIFT = (0.16, 0.10)  # the iris's centre, as shares of the eye's width from the opening's centre, searched (across, up and down)
IRIS_LID = 40.0            # the top wedge (degrees about straight up) the lid and liner shade: left out of the rings
IRIS_LIGHT = 0.82          # a pixel of the iris this light with little colour is a catch light, left out
IRIS_GLOW_BINS = (0.3, 0.9)  # the rings the lower half's light is read over
IRIS_SPLIT = 0.5           # the pupil ends where the rings' light is this far from the pupil's to the iris's
PUPIL_RANGE = (0.25, 0.6)


def _luminance_blur(rgb: np.ndarray, sigma: float) -> np.ndarray:
    return ndimage.gaussian_filter(rgb.astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722], np.float32), sigma)


def find_iris(rgb: np.ndarray, polygon: np.ndarray, width: float) -> tuple[np.ndarray, float] | None:
    """The iris's circle in a picture: (centre (2,), radius) pixels, the one whose rim lies on the strongest edge from dark (the
    iris's limbal ring) to light (the white) over the wedges IRIS_SIDES about the horizontal, searched about the opening's
    centre for centres within IRIS_SHIFT and radii within IRIS_RADIUS of the eye's `width`. None when no edge reads."""
    lum = _luminance_blur(rgb, max(0.7, 0.004 * width))
    c0 = polygon.mean(axis=0)
    angles = np.radians(np.concatenate([np.linspace(-IRIS_SIDES, IRIS_SIDES, 17), 180.0 + np.linspace(-IRIS_SIDES, IRIS_SIDES, 17)]))
    direction = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    best, found = -np.inf, None
    # two passes: a wide window (the edge from the iris's body, past its dark limbal ring, to the white) finds the circle, a narrow
    # one (the edge itself) settles its radius on the step
    for stage in range(2):
        if stage == 0:
            delta = 0.03 * width
            xs = c0[0] + np.arange(-IRIS_SHIFT[0], IRIS_SHIFT[0] + 1e-9, 0.012) * width
            ys = c0[1] + np.arange(-IRIS_SHIFT[1], IRIS_SHIFT[1] + 1e-9, 0.012) * width
            rs = np.arange(IRIS_RADIUS[0], IRIS_RADIUS[1] + 1e-9, 0.006) * width
        else:
            delta = 0.008 * width
            xs = found[0][0] + np.arange(-0.012, 0.0121, 0.003) * width
            ys = found[0][1] + np.arange(-0.012, 0.0121, 0.003) * width
            rs = found[1] + np.arange(-0.06, 0.0601, 0.002) * width
            best = -np.inf
        gx, gy, gr = np.meshgrid(xs, ys, rs, indexing="ij")
        gx, gy, gr = gx.ravel(), gy.ravel(), gr.ravel()
        score = np.zeros(len(gx))
        for k in range(len(direction)):
            outer = np.stack([gy + (gr + delta) * direction[k, 1] - 0.5, gx + (gr + delta) * direction[k, 0] - 0.5])
            inner = np.stack([gy + (gr - delta) * direction[k, 1] - 0.5, gx + (gr - delta) * direction[k, 0] - 0.5])
            score += ndimage.map_coordinates(lum, outer, order=1, mode="nearest") - ndimage.map_coordinates(lum, inner, order=1, mode="nearest")
        score /= len(direction)
        i = int(np.argmax(score))
        if score[i] > best:
            best, found = float(score[i]), (np.array([gx[i], gy[i]]), float(gr[i]))
    if found is None or best < 0.03:
        return None
    return found


def iris_rings(rgb: np.ndarray, centre: np.ndarray, radius: float) -> dict[str, Any] | None:
    """The iris read ring by ring about its circle: {"profile" (IRIS_BINS, 3) sRGB 0..1: the median colour of each ring (the
    pixels on the iris outside the top wedge the lid shades and outside the catch lights), "glow": how much lighter the lower
    half is than the upper, over IRIS_GLOW_BINS of the radius (0 when it is not), "pupil": the pupil's radius as a share of
    the iris's}, or None when the rings are too thin to read."""
    from anatomy.grow.paint import luminance, srgb_to_lab

    h, w = rgb.shape[:2]
    reach = int(np.ceil(radius * 1.2)) + 2
    x0, y0 = int(max(centre[0] - reach, 0)), int(max(centre[1] - reach, 0))
    x1, y1 = int(min(centre[0] + reach, w)), int(min(centre[1] + reach, h))
    ys, xs = np.mgrid[y0:y1, x0:x1]
    dx, dy = xs + 0.5 - centre[0], ys + 0.5 - centre[1]
    s = np.hypot(dx, dy) / max(radius, 1.0)
    angle = np.degrees(np.arctan2(dy, dx))              # 90 straight down the picture, -90 straight up
    pix = rgb[y0:y1, x0:x1].astype(np.float64)
    lum = luminance(pix.reshape(-1, 3)).reshape(s.shape)
    chroma = np.hypot(*srgb_to_lab(pix.reshape(-1, 3))[:, 1:].T).reshape(s.shape)
    keep = (s < 1.0) & ~((lum > IRIS_LIGHT) & (chroma < 20.0))
    lid = np.abs(angle + 90.0) < IRIS_LID
    bins = np.minimum((s * IRIS_BINS).astype(int), IRIS_BINS - 1)
    profile = np.zeros((IRIS_BINS, 3))
    light_low, light_up = [], []
    for b in range(IRIS_BINS):
        ring = keep & ~lid & (bins == b)
        if ring.sum() < 6:
            return None
        profile[b] = np.median(pix[ring], axis=0)
        if (IRIS_GLOW_BINS[0] <= (b + 0.5) / IRIS_BINS <= IRIS_GLOW_BINS[1]):
            low = ring & (angle > 60.0) & (angle < 120.0)
            up = ring & ((np.abs(angle) < 25.0) | (np.abs(angle) > 155.0))
            if low.sum() >= 4 and up.sum() >= 4:
                light_low.append(float(np.median(lum[low])) ** (1.0 / 2.2))
                light_up.append(float(np.median(lum[up])) ** (1.0 / 2.2))
    glow = float(np.clip(np.mean(light_low) / max(np.mean(light_up), 1e-4) - 1.0, 0.0, 1.0)) if light_low else 0.0
    rl = luminance(profile)
    core, body = float(rl[0]), float(np.max(rl[IRIS_BINS // 4:IRIS_BINS - 2]))
    above = np.flatnonzero(rl > core + IRIS_SPLIT * (body - core))
    pupil = float(np.clip((above[0] if len(above) else IRIS_BINS // 3) / IRIS_BINS, *PUPIL_RANGE))
    return {"profile": profile, "glow": glow, "pupil": pupil}


def seat_in_opening(polygon: np.ndarray, centre: np.ndarray, radius: float) -> dict[str, Any]:
    """Where the iris sits in the eye's opening, in the opening's own coordinates (the picture's six eye points: its corners 0 and 3,
    its arcs `paint_face.opening_arcs`): `seat` = (u, v), u the iris centre's share of the way from the picture's left corner to its
    right, v its share of the way down from the upper lid to the lower at that column; `height` the iris's diameter over the
    opening's height there; `white` = (above, below) the visible white over and under the iris in that column as shares of the
    opening's height (the lids cover the rest of the iris); `covered` the share of the iris's diameter the lids hide."""
    from anatomy.grow import paint_face as pf

    upper, lower = pf.opening_arcs(polygon, 60)
    left, right = polygon[0], polygon[3]
    top = float(np.interp(centre[0], upper[:, 0], upper[:, 1]))
    bottom = float(np.interp(centre[0], lower[:, 0], lower[:, 1]))
    span = max(bottom - top, 1e-6)
    above = max(0.0, (centre[1] - radius) - top)
    below = max(0.0, bottom - (centre[1] + radius))
    hidden = max(0.0, top - (centre[1] - radius)) + max(0.0, (centre[1] + radius) - bottom)
    shares = np.linspace(OPENING_SHAPE_FROM, 1.0 - OPENING_SHAPE_FROM, OPENING_SHAPE_POINTS)
    xs = left[0] + shares * (right[0] - left[0])
    chord = left[1] + shares * (right[1] - left[1])
    width = max(float(np.linalg.norm(right - left)), 1e-6)
    up = (chord - np.interp(xs, upper[:, 0], upper[:, 1])) / width       # the upper margin over the corners' line, a share of the width
    low = (np.interp(xs, lower[:, 0], lower[:, 1]) - chord) / width      # the lower margin under it
    return {"shape": (up.tolist(), low.tolist()),
            "seat": ((float(centre[0]) - float(left[0])) / max(float(right[0] - left[0]), 1e-6), (float(centre[1]) - top) / span),
            "height": 2.0 * radius / span, "white": (above / span, below / span), "covered": min(hidden / (2.0 * radius), 1.0)}


def caruncle_colour(rgb: np.ndarray, polygon: np.ndarray) -> np.ndarray | None:
    """The colour of the pink at an eye's inner corner (the caruncle) from the picture: the pinker half (by CIELAB a*) of the pixels
    in a small disc just inside the inner corner (the corner of the six points, the one nearer the other eye is not known here:
    both corners are read and the pinker of the two kept), their median, or None when the disc is not in the picture."""
    from anatomy.grow.paint import luminance, srgb_to_lab

    h, w = rgb.shape[:2]
    width = float(np.linalg.norm(polygon[3] - polygon[0]))
    best = None
    for corner, other in ((polygon[0], polygon[3]), (polygon[3], polygon[0])):
        centre = corner + (other - corner) / max(width, 1e-6) * 0.03 * width
        ys, xs = np.mgrid[:h, :w]
        disc = np.hypot(xs + 0.5 - centre[0], ys + 0.5 - centre[1]) < CARUNCLE_REACH * width
        if disc.sum() < 12:
            continue
        pix = rgb[disc].astype(np.float64)
        a = srgb_to_lab(pix)[:, 1]
        lit = luminance(pix) >= np.median(luminance(pix))                     # the lit pink, not the liner's or a lash's shade
        pink = pix[lit & (a >= np.median(a[lit]))] if (lit & (a >= np.median(a[lit]))).any() else pix[lit]
        colour = np.median(pink, axis=0)
        score = float(np.median(a[lit]))
        if best is None or score > best[0]:
            best = (score, colour)
    return None if best is None else best[1]


def clean_white(white: np.ndarray) -> np.ndarray:
    """The measured white made an albedo's: its tint halved toward grey (the lids' light colours a picture's white) and its
    light brought up to WHITE_LEVEL when it is below (the lids shade it; the rig's own shade lies over the eye again)."""
    white = np.asarray(white, np.float64)
    lum = float(white @ np.array([0.2126, 0.7152, 0.0722]))
    grey = np.full(3, lum)
    out = grey + (white - grey) * (1.0 - WHITE_PALE)
    if lum < WHITE_LEVEL:
        out = out * (WHITE_LEVEL / max(lum, 1e-4))
    return np.clip(out, 0.0, 1.0)


def measure(rgb: np.ndarray, eyes: Sequence[tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]], source: str) -> dict[str, Any]:
    """Both eyes (each its opening polygon (n, 2) and its two corners) into eyes.json's value, with `irisDelta` (ΔE between
    the eyes' irises, when both were read) and `agree` beside it for the metrics."""
    from anatomy.grow.paint import delta_e

    results = [(k, measure_eye(rgb, poly, corners)) for k, (poly, corners) in enumerate(eyes)]
    read = [m for _, m in results if m is not None]
    if not read:
        return {"source": "none"}
    out: dict[str, Any] = {"source": source}
    if len(read) == 2:
        diff = float(delta_e(read[0]["iris"], read[1]["iris"]))
        out["irisDelta"] = diff
        out["agree"] = diff <= AGREE_DE
        if diff <= AGREE_DE:
            iris = (read[0]["iris"] + read[1]["iris"]) / 2
            share = (read[0]["share"] + read[1]["share"]) / 2
            whites = [m["sclera"] for m in read if m["sclera"] is not None]
            sclera = np.mean(whites, axis=0) if whites else None
        else:
            keep = max(read, key=lambda m: m["irisPixels"])
            iris, share, sclera = keep["iris"], keep["share"], keep["sclera"]
    else:
        iris, share, sclera = read[0]["iris"], read[0]["share"], read[0]["sclera"]
    out["irisColor"] = _hex(iris)
    if sclera is not None:
        out["scleraColor"] = _hex(sclera)
    out["irisShare"] = round(float(share), 4)
    seated = [(k, m) for k, m in results if m is not None and "seat" in m]
    if len(seated) == len(eyes) == 2:
        # the picture's right eye (the subject's left, +x) is the one with the larger x: `from_landmarks` lists the subject's right first
        order = sorted(seated, key=lambda t: float(np.mean(eyes[t[0]][0][:, 0])))
        out["irisSeat"] = {"R": [round(v, 4) for v in order[0][1]["seat"]], "L": [round(v, 4) for v in order[1][1]["seat"]]}
        out["irisHeight"] = round(float(np.mean([m["height"] for _, m in seated])), 4)
        out["irisWhite"] = [round(float(np.mean([m["white"][i] for _, m in seated])), 4) for i in (0, 1)]
        out["irisCovered"] = round(float(np.mean([m["covered"] for _, m in seated])), 4)
        out["openingShape"] = {side: {"up": [round(v, 4) for v in order[k][1]["shape"][0]], "low": [round(v, 4) for v in order[k][1]["shape"][1]]}
                               for k, side in enumerate(("R", "L"))}
        pink = [m["caruncle"] for _, m in seated if m.get("caruncle") is not None]
        if pink:
            out["caruncle"] = _hex(np.mean(pink, axis=0))
    ringed = [m for m in read if "rings" in m]
    if ringed:
        # the eyes' rings averaged (both eyes of a face are one iris; the texture serves both): ring by ring, the pattern the
        # portrait draws, its catch lights left out
        out["irisProfile"] = [_hex(c) for c in np.mean([m["rings"]["profile"] for m in ringed], axis=0)]
        out["irisGlow"] = round(float(np.mean([m["rings"]["glow"] for m in ringed])), 3)
        out["pupilShare"] = round(float(np.mean([m["rings"]["pupil"] for m in ringed])), 3)
        out["irisOffset"] = [round(float(v), 4) for v in np.mean([m["offset"] for m in ringed], axis=0)]
    return out


def from_landmarks(points: dict[str, np.ndarray]) -> list[tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]]:
    """Each eye's opening and corners from the vision record's points (right_eye_0 ... _5, left_eye_0 ... _5; 0 and 3 are the
    corners)."""
    out = []
    for side in ("right", "left"):
        names = [f"{side}_eye_{k}" for k in range(6)]
        if all(n in points for n in names):
            poly = np.array([points[n] for n in names], np.float64)
            out.append((poly, (poly[0], poly[3])))
    return out


def from_rim(pixels: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]] | None:
    """An eye's opening from its lid rim's projected pixels (unordered): their convex hull, the corners its ends along x."""
    from scipy.spatial import ConvexHull, QhullError

    p = np.asarray(pixels, np.float64)
    if len(p) < 3:
        return None
    try:
        hull = p[ConvexHull(p).vertices]
    except QhullError:
        return None
    return hull, (p[np.argmin(p[:, 0])], p[np.argmax(p[:, 0])])


# ---------------------------------------------------------------- the eyeballs the paint stage's own picture shows (painted.glb)

PUPIL_SHARE_OF_IRIS = 0.42   # the pupil's radius as a share of the iris's
LIMBUS_SHARE = 0.14          # the dark edge ring: the iris's outer share of its radius
LIMBUS_LEVEL = 0.45          # the ring's colour: the iris's at this share of its light
FIBRE_DEPTH = 0.12           # radial fibres vary the iris's light by this much
FIBRE_TURNS = (23.0, 41.0)   # fibres per turn of two sine layers
EDGE_RAD = 0.012             # radians over which an edge of the iris, the pupil and the limbus is softened
IRIS_MAX_RAD = 0.9           # an iris wider than this angle about the eyeball's centre is a mismeasured one
PUPIL = np.array([0.03, 0.03, 0.03])
SCLERA_DEFAULT = np.array([0.93, 0.92, 0.89])


def iris_angle(share: float, opening_width: float, radius: float) -> float:
    """The iris's angular radius about the eyeball's centre (radians): its diameter is `share` of the lids' opening width
    (`measure`'s irisShare), seen on a ball of `radius` (metres, both)."""
    return float(min(np.arcsin(np.clip(0.5 * share * opening_width / max(radius, 1e-6), 0.0, 1.0)), IRIS_MAX_RAD))


def eyeball_colours(points: np.ndarray, centre: np.ndarray, forward: np.ndarray, iris: np.ndarray, sclera: np.ndarray | None,
                    angle: float, profile: np.ndarray | None = None, glow: float = 0.0, pupil: float | None = None) -> np.ndarray:
    """(n, 3) sRGB 0..1 of an eyeball's surface `points` (n, 3): the white, the iris (colour `iris`, radial fibres, a dark
    limbal edge) and its pupil, about the gaze axis `forward` through `centre`, the iris `angle` (radians) wide on each side. The
    rig builds its own eyeballs; this is the same eye in the paint stage's preview."""
    from anatomy.grow.paint import linear_to_srgb, srgb_to_linear

    d = np.asarray(points, np.float64) - centre
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    f = np.asarray(forward, np.float64) / np.linalg.norm(forward)
    theta = np.arccos(np.clip(d @ f, -1.0, 1.0))
    up = np.array([0.0, 1.0, 0.0]) if abs(f[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    ex = np.cross(up, f)
    ex /= np.linalg.norm(ex)
    ey = np.cross(f, ex)
    phi = np.arctan2(d @ ey, d @ ex)
    white = SCLERA_DEFAULT if sclera is None else np.asarray(sclera, np.float64)
    fibre = 1.0 + FIBRE_DEPTH * 0.5 * (np.sin(FIBRE_TURNS[0] * phi) + np.sin(FIBRE_TURNS[1] * phi + 1.3))
    if profile is None:
        ring = srgb_to_linear(np.asarray(iris, np.float64))[None] * fibre[:, None]
        edge = np.clip((angle * (1.0 - LIMBUS_SHARE) - theta) / EDGE_RAD, 0.0, 1.0)   # 1 inside the limbal ring's inner edge
        ring = ring * (edge[:, None] + (1.0 - edge[:, None]) * LIMBUS_LEVEL)
    else:
        # the portrait's own rings (eyes.json irisProfile), its bottom lighter by `glow`, as the rig's texture draws them
        rings = np.asarray(profile, np.float64)
        s = np.clip(np.sin(np.minimum(theta, math.pi / 2)) / max(math.sin(angle), 1e-6), 0.0, 1.0)
        centres = (np.arange(len(rings)) + 0.5) / len(rings)
        pattern = np.stack([np.interp(s, centres, rings[:, k]) for k in range(3)], axis=-1)
        up = np.sin(phi)
        ring = srgb_to_linear(np.clip(pattern, 0, 1)) * (fibre * (1.0 - 0.5 * float(glow) * up * s))[:, None]
    disc = np.clip((angle * (PUPIL_SHARE_OF_IRIS if pupil is None else float(pupil)) - theta) / EDGE_RAD, 0.0, 1.0)[:, None]
    ring = ring * (1.0 - disc) + srgb_to_linear(PUPIL)[None] * disc
    inside = np.clip((angle - theta) / EDGE_RAD, 0.0, 1.0)[:, None]
    lin = srgb_to_linear(white)[None] * (1.0 - inside) + ring * inside
    return linear_to_srgb(lin).astype(np.float32)


BALL_RINGS, BALL_SEGMENTS = 48, 96   # the preview eyeball's latitudes and longitudes (the iris is drawn in its texture)
BALL_TEXTURE = (1024, 512)           # the preview eyeball's texture: pole (the gaze) at the top row, wrapping in longitude
BALL_GROW = 1.004                    # the ball is a hair larger than the carrier's eyeball it covers


def eyeball_mesh(radius: float, iris: np.ndarray, sclera: np.ndarray | None, angle: float, profile: np.ndarray | None = None,
                 glow: float = 0.0, pupil: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A preview eyeball about the origin looking along +z: (vertices (n, 3) of `radius` times BALL_GROW, triangles (m, 3), uv
    (n, 2) v up, texture (h, w, 3) uint8 with `eyeball_colours`' eye). The longitude's seam is duplicated so its UVs wrap."""
    theta = np.linspace(0.0, np.pi, BALL_RINGS + 1)
    phi = np.linspace(0.0, 2.0 * np.pi, BALL_SEGMENTS + 1)
    t, p = np.meshgrid(theta, phi, indexing="ij")
    verts = np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], axis=-1).reshape(-1, 3) * radius * BALL_GROW
    uv = np.stack([p / (2.0 * np.pi), 1.0 - t / np.pi], axis=-1).reshape(-1, 2)
    idx = np.arange((BALL_RINGS + 1) * (BALL_SEGMENTS + 1)).reshape(BALL_RINGS + 1, BALL_SEGMENTS + 1)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    faces = np.concatenate([np.stack([a, c, b], axis=1), np.stack([b, c, d], axis=1)])
    h, w = BALL_TEXTURE
    tt, pp_ = np.meshgrid((np.arange(h) + 0.5) / h * np.pi, (np.arange(w) + 0.5) / w * 2.0 * np.pi, indexing="ij")
    dirs = np.stack([np.sin(tt) * np.cos(pp_), np.sin(tt) * np.sin(pp_), np.cos(tt)], axis=-1).reshape(-1, 3)
    colours = eyeball_colours(dirs, np.zeros(3), np.array([0.0, 0.0, 1.0]), iris, sclera, angle, profile, glow, pupil).reshape(h, w, 3)
    return verts, faces.astype(np.int64), uv, np.clip(np.round(colours * 255), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- the lash line

LINER_OUT = 1.6            # the liner is looked for in the ring between GROW and this many times the opening, about its centre
LINER_SPLIT = 0.6          # the ring has a liner when its dark piece's mean light is under this share of its light piece's
LINER_PIXELS = 24          # fewest dark pixels a liner is read from
LINER_MAX_SHARE = 0.12     # the liner's thickness as a share of the eye's width, at most (more is the brow or hair in the ring)


def measure_liner(rgb: np.ndarray, eyes: Sequence[tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]]) -> dict[str, Any]:
    """The lash line and liner a picture draws about its eyes' openings: {"linerColor": "#rrggbb", "linerShare": thickness as a
    share of the eye's width} or {} when the ring just outside the opening (between GROW and LINER_OUT times it) is all one
    tone. The ring's luminance is split in two by Otsu's threshold; it holds a liner when the dark piece is darker than
    LINER_SPLIT of the light piece; the colour is the median of the dark piece's darker half, the thickness the dark piece's
    area over the ring's mid-line length. Both eyes' readings are averaged."""
    from anatomy.grow.paint import luminance

    colours, shares = [], []
    h, w = rgb.shape[:2]
    for poly, (a, b) in eyes:
        width = float(np.linalg.norm(b - a))
        if width < MIN_EYE_PX:
            continue
        c = poly.mean(axis=0)
        ring = pv.polygon_mask(c + LINER_OUT * (poly - c), w, h) & ~pv.polygon_mask(c + GROW * (poly - c), w, h)
        if ring.sum() < 4 * LINER_PIXELS:
            continue
        pix = rgb[ring].astype(np.float64)
        lum = luminance(pix)
        split = _otsu(lum)
        dark, light = lum < split, lum >= split
        if dark.sum() < LINER_PIXELS or light.sum() < LINER_PIXELS or lum[dark].mean() > LINER_SPLIT * lum[light].mean():
            continue
        mid = c + 0.5 * (LINER_OUT + GROW) * (poly - c)
        length = float(np.linalg.norm(np.diff(np.r_[mid, mid[:1]], axis=0), axis=1).sum())
        share = float(dark.sum()) / max(length, 1.0) / width
        if share > LINER_MAX_SHARE:
            continue
        darkest = pix[dark][lum[dark] <= np.median(lum[dark])]
        colours.append(np.median(darkest, axis=0))
        shares.append(share)
    if not colours:
        return {}
    return {"linerColor": _hex(np.mean(colours, axis=0)), "linerShare": round(float(np.mean(shares)), 4)}
