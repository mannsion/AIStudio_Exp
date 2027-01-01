"""The head's front proportions taken from the design's portrait (`docs/grow.md`, Body): no camera, one smooth map in head-normalised
front coordinates.

The sculptor's head is longer and narrower than the portrait's (a long chin, eyes too high or low, big pointed ears), and the skin follows
the sculpt, so the finished head is not the portrait's. The portrait is a bald head and shoulders in front view (a portrait with hair is left alone: the hair hides the
skull), so every proportion of the head can be read off it. A head has a `top` (the bald skull's highest point), a `chin` (the chin's lowest front point), a `mid` (the face's
middle x) and a height H = top - chin; a point is then (u, v) = ((x - mid) / H, (top - y) / H), the same on the portrait (pixels) and on the
skin (metres). Pairs (skin point -> portrait point) are:

- the 68 face points the carrier answers (`face.controls`: the lids' corners and rims' points, the brows, the nose, the mouth) against the
  portrait's, made mirror images of each other when the skin is (`symmetric`);
- the head's outline (the cranium, the temples, the cheeks and the jaw, without the ears) at equal shares of its arc from the top to the
  chin: the skin's is the silhouette of the head's triangles seen from +z, the portrait's is the matte's (background colour) with the ears
  taken off by an opening and, from the ear down, where the jaw leaves the matte inside the neck, the jaw's 17 points as a smooth curve;
- the top and the chin, and anchors that keep the map the identity far from the head (the neck, the shoulders, beside the ears).

A thin-plate spline carries the skin's (u, v) onto the portrait's. It is regularised: the smallest lambda of LAMBDAS whose Jacobian
determinant stays above MIN_DET and whose v-scale stays within V_SCALE everywhere on the head (a vertex, a grid over the outline): never a fold,
never a wiggle between close pairs. It moves every head vertex's x
and y by `weight(y)` times its displacement (1 on the face and the cranium, fading to 0 over the neck down to its base, so the head's height
and place on the neck do not change); z is kept, except that the relief of the face (each vertex's height over the head's smooth surface, `_smooth_depth`) is scaled by the local
change of the v-scale (kept between Z_SCALE), so the profile keeps its proportions (the nose gets no longer as the lower face grows). Each ear is moved as one piece, never sheared: one similarity fitted
to the portrait's ear (the part of the matte that stands off the head, against the part of the skin's ear that does), blended into the
map over a centimetre about its root (the pair alike when the skin is symmetric: one scale, mirrored turns). The eyeballs move rigidly with their sockets (the lids' rim moved as a whole, the radius by the change of
the opening's width). The back of the head follows by the outline only.

A body with no portrait, or a portrait the vision service found no face in, is left as it is (`fit` says so); the measures are shown and
never stop anything.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage, optimize, spatial
from scipy.interpolate import CubicSpline, RBFInterpolator

from anatomy.grow import carrier
from anatomy.grow import face as facial
from anatomy.grow import paint, paint_views as pv

RES = 1.0 / 400.0  # the normalised rasters' cell (shares of the head's height)
GRID_U = (-0.95, 0.95)  # the rasters' extent across and down (shares of the head's height from the top)
GRID_V = (-0.08, 1.2)
OPEN_RADIUS = 0.2  # the opening that takes the ears off the portrait's matte: a disc this share of the head's height in radius (an ear is shorter than its diameter)
JAW_FROM, JAW_FADE = 0.55, 0.2  # from this share of the head's height down the outline leaves the head's silhouette for the face patch's, over this much
SMOOTH = 0.02  # the skin's outline (read off triangle edges: a staircase) is smoothed along its height by a Gaussian this wide
EAR_AREA = 0.002  # an ear is at least this much of the head's height squared
BALD = 0.15  # the skull's colour (RGB 0..1) a little under the top may be darker than the forehead's by this much: a head with hair is not a bald one
MATTE_DE = 3.0  # a pixel this far (CIELAB) from the background about it is the head's ...
MATTE_EDGE = 1.0  # ... and so is one on an edge this strong (CIELAB per pixel, after a 1 px blur): a pale skull in a white room has a faint edge, not a clear colour
DOME_EVIDENCE = 1.5  # the strip the dome claims above the matte is skull when its pixels are this far (CIELAB) from the background, on average
DOME_TOP = 0.02  # the matte's top and the dome fitted above the ears agree within this share of the head's height, else the top is unsure
PLAUSIBLE = {"eyes": (0.46, 0.56), "brows": (0.36, 0.50), "nose_base": (0.64, 0.82), "mouth": (0.76, 0.88)}  # an adult head's features' heights as shares of top-to-chin (Rina .546 .454 .737 .826, Mika .525 .441 .721 .819)
WIDEST_MOVE = 0.15  # the widest row of the outline may move this share of the head's height (Rina .05, Mika .12)
PROFILE_MOVE = 5.0  # and the profile angle this many degrees (Rina .4, Mika .6)
SKULL_ROUND = 0.08  # the skull's roundness (its half-width a twelfth down over its half-width a third down) may fall this much
SKULL_DENT = 0.01  # and a dent in its outline (its depth under the convex hull, share of the head's height) may grow this much
EYE_SPAN = (0.3, 0.6)  # the eyes' outer corners' distance over the head's height, top of the bald skull to the chin, of a head the map can trust
OUTLINE_END = 0.97  # the outline runs from the top to this share of the head's height (the chin's point is paired by itself)
OUTLINE_POINTS = 40  # the outline's pairs, each side
LAMBDAS = (1e-5, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0)
STIFF = {"points": 1.0, "outline": 30.0, "ears": 30.0, "anchors": 10.0, "firm": 1e-3}  # lambda's share by kind of pair: the face's points are held hardest
DEPTH_ROUNDS = 120  # rounds of neighbour averaging that make the face's smooth surface (about 4.5 cm wide)
Z_LAMBDA = 0.1  # the map the face's depth follows is this smooth (the exact map's derivative wiggles between close pairs)
MIN_DET = 0.3  # the least Jacobian determinant of the map (1 is area kept)
Z_SCALE = (0.85, 1.15)  # the face's depth follows the v-scale of the map within these
EAR_BLEND = 0.012  # an ear is its own similarity beyond this far (metres) from its root; the map's within it, blended
CARRY_NEAR = 0.03  # a point of the sculpt this near (metres) a head vertex is carried with the head; farther it stays
EAR_CONE_D = 3.5  # an ear whose height over its stand-off from the skull is under this is a cone (good ears 4.4 to 5, a cone 2.4 to 3.2) ...
EAR_CONE_K = 1.25  # ... and whose helix rim's mean curvature is at least this many times the other ear's
EAR_SCALE = (0.6, 1.5)
EAR_TURN = math.radians(30.0)
ANCHORS = ((-1.0, 0.0), (1.0, 0.0), (-1.0, 0.5), (1.0, 0.5), (-1.0, 1.0), (1.0, 1.0), (0.0, 1.3), (-0.45, 1.3), (0.45, 1.3), (-0.9, 1.3),
           (0.9, 1.3), (0.0, -0.2))
MEASURES = {"brows": ("right_brow_", 5, "left_brow_", 5), "eyes": ("right_eye_", 6, "left_eye_", 6), "nose_base": ("nose_", 9, None, 0),
            "mouth": ("mouth_inner_", 8, None, 0)}


@dataclass
class Side:
    """One head (the portrait's or the skin's) in its own normalised coordinates."""
    top: float
    chin: float
    mid: float
    height: float
    named: dict[str, np.ndarray]  # (u, v) of each of the 68 points the carrier answers
    outline: dict[str, np.ndarray]  # "l" / "r": (n, 2) (u, v) from the top down to OUTLINE_END, a polyline
    ears: dict[str, np.ndarray | None]  # "l" / "r": (h, w) bool raster of the part of the ear standing off the head, or None
    head: np.ndarray  # (h, w) bool raster of the head without its ears
    tops: dict[str, Any] | None = None  # (the portrait's) the skull's top as each method found it


def _grid() -> tuple[np.ndarray, np.ndarray]:
    return np.arange(GRID_U[0], GRID_U[1], RES) + 0.5 * RES, np.arange(GRID_V[0], GRID_V[1], RES) + 0.5 * RES


def _edge(mask: np.ndarray) -> np.ndarray:
    return mask & ~ndimage.binary_erosion(mask, border_value=0)


def _cells(mask: np.ndarray) -> np.ndarray:
    """(n, 2) the (u, v) of the cells of a raster."""
    us, vs = _grid()
    rows, cols = np.nonzero(mask)
    return np.stack([us[cols], vs[rows]], axis=1)


def _row_runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each row of the raster the (u of the left edge, u of the right edge) of the run of set cells that holds u = 0 (NaN where none)."""
    us, vs = _grid()
    zero = int(np.argmin(np.abs(us)))
    left = np.full(len(vs), np.nan)
    right = np.full(len(vs), np.nan)
    for r in range(len(vs)):
        if not mask[r, zero]:
            continue
        row = mask[r]
        a = zero
        while a > 0 and row[a - 1]:
            a -= 1
        b = zero
        while b < len(row) - 1 and row[b + 1]:
            b += 1
        left[r], right[r] = us[a] - 0.5 * RES, us[b] + 0.5 * RES
    return left, right


def _arc(points: np.ndarray, count: int) -> np.ndarray:
    """`count` points at equal shares of the polyline's length."""
    length = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    at = np.linspace(0.0, length[-1], count)
    return np.stack([np.interp(at, length, points[:, 0]), np.interp(at, length, points[:, 1])], axis=1)


def _mid_x(named: dict[str, np.ndarray]) -> float | None:
    """The face's middle x: its eyes' middle, the nose's bridge and tip, the lip line's middles."""
    xs = []
    eyes = [named.get(f"{s}_eye_{k}") for s in ("right", "left") for k in range(6)]
    if all(p is not None for p in eyes):
        xs.append(float(np.mean([p[0] for p in eyes])))
    xs += [float(named[f"nose_{k}"][0]) for k in range(4) if f"nose_{k}" in named]
    return float(np.mean(xs)) if xs else None


class Refused(Exception):
    """The map is not made: `code` says why in a word (`head_map_refused`'s reason), the message in words."""

    def __init__(self, code: str, words: str):
        super().__init__(words)
        self.code, self.words = code, words


def portrait_matte(rgb: np.ndarray, nose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The portrait's figure (H, W) bool, from colour, never from brightness: the background is modelled (a quadratic surface fitted in CIELAB
    to the pixels of the picture's borders that are background, twice), a pixel is the figure's when its CIELAB distance from the model is over
    MATTE_DE or it lies on an edge over MATTE_EDGE (a skull lit almost white against a white ground has a faint edge and a faint colour); the
    outline is closed, filled, opened and the piece that holds the nose kept. Returns it and the distance map (CIELAB, from the background model)."""
    h, w = rgb.shape[:2]
    lab = paint.srgb_to_lab(np.asarray(rgb, np.float64)[..., :3])
    ys, xs = np.mgrid[0:h:4, 0:w:4]
    yy, xx = ys / h - 0.5, xs / w - 0.5
    basis = lambda y, x: np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=-1)
    border = (ys < 0.04 * h) | (xs < 0.04 * w) | (xs > 0.96 * w)
    small = lab[::4, ::4]
    background = np.median(small[ys < 0.03 * h].reshape(-1, 3), axis=0)
    model = np.broadcast_to(background, small.shape).copy()
    for _ in range(2):
        far = np.linalg.norm(small - model, axis=-1)
        use = border & (far < 6.0)
        coeffs = np.linalg.lstsq(basis(yy[use], xx[use]), small[use], rcond=None)[0]
        model = basis(yy, xx) @ coeffs
    full_y, full_x = np.mgrid[0:h, 0:w]
    bg = basis(full_y / h - 0.5, full_x / w - 0.5) @ coeffs
    distance = np.linalg.norm(lab - bg, axis=-1)
    blurred = ndimage.gaussian_filter(lab, sigma=(1.0, 1.0, 0.0))
    edge = np.hypot(*[np.linalg.norm(g, axis=-1) for g in np.gradient(blurred, axis=(0, 1))])
    mask = (distance > MATTE_DE) | (edge > MATTE_EDGE)
    mask = ndimage.binary_closing(mask, iterations=2)
    mask = ndimage.binary_fill_holes(mask)
    mask = ndimage.binary_opening(mask, iterations=2)
    labels, _ = ndimage.label(mask)
    inside = labels[min(max(int(nose[1]), 0), h - 1), min(max(int(nose[0]), 0), w - 1)]
    if inside == 0:
        raise Refused("no_matte", "the portrait's figure could not be found against its background")
    return labels == inside, distance.astype(np.float32)


def dome_fit(fg: np.ndarray, mid: float, y_from: float, y_to: float) -> dict[str, float] | None:
    """The skull's dome as an ellipse (axis-aligned, centred across on `mid`) through the figure's side outline between the rows `y_from`..`y_to`
    (above the ears and under the part of the outline that is unsure): {top, cy, a, b, rms (pixels)}, None when the outline there is not an
    ellipse's."""
    pts = []
    for y in range(int(max(y_from, 0)), int(y_to)):
        xs = np.nonzero(fg[y])[0]
        if len(xs) > 10:
            pts += [(xs.min() - mid, y), (xs.max() - mid, y)]
    if len(pts) < 40:
        return None
    pts = np.array(pts, np.float64)
    scale = max(float(np.ptp(pts[:, 1])), 1.0)
    x, y = pts[:, 0] / scale, (pts[:, 1] - pts[:, 1].mean()) / scale
    design = np.stack([x * x, y * y, y, np.ones_like(x)], axis=1)
    A, B, C, D = np.linalg.svd(design)[2][-1]
    if A * B <= 0:
        return None
    A, B, C, D = (A, B, C, D) if A > 0 else (-A, -B, -C, -D)
    cy = -C / (2 * B)
    e = B * cy * cy - D
    if e <= 0:
        return None
    a, b = math.sqrt(e / A), math.sqrt(e / B)
    top = (cy - b) * scale + pts[:, 1].mean()
    fit = (x * x / (a * a) + (y - cy) ** 2 / (b * b) - 1.0) * min(a, b) * scale  # (pixels, roughly)
    return {"top": float(top), "cy": float(cy * scale + pts[:, 1].mean()), "a": float(a * scale), "b": float(b * scale), "rms": float(np.sqrt(np.mean(fit ** 2)))}


def portrait_top(fg: np.ndarray, distance: np.ndarray, points: dict[str, np.ndarray], mid: float) -> tuple[float, dict[str, Any]]:
    """The row of the bald skull's top, with what each method found: `matte` (the first row of the colour matte with a head's width), `dome` (an
    ellipse fitted to the side outline above the ears, the matte's top ignored), `range` (the tops that put the eye line at PLAUSIBLE['eyes'] of
    top-to-chin: the 68 points' own proportions). The matte's top stands when the dome agrees within DOME_TOP of the head's height; where it does not,
    the dome's stands (the highlight took the matte's) when it puts the eye line in the plausible range and fits; else the top is unsure (Refused)."""
    chin = float(points["jaw_8"][1])
    eye = float(np.mean([points[f"{s}_eye_{k}"][1] for s in ("right", "left") for k in range(6)]))
    brow = float(np.mean([points[f"{s}_brow_{k}"][1] for s in ("right", "left") for k in range(5) if f"{s}_brow_{k}" in points] or [eye - 0.1 * (chin - eye)]))
    lo, hi = PLAUSIBLE["eyes"]
    window = ((eye - hi * chin) / (1.0 - hi), (eye - lo * chin) / (1.0 - lo))  # the top rows at which the eye line is at hi .. lo of top-to-chin
    rows = np.nonzero(fg[:, int(mid) - 40:int(mid) + 40].sum(axis=1) >= 20)[0]
    found = {"matte": float(rows[0]) if len(rows) else float("nan"), "range": [float(window[0]), float(window[1])], "dome": None}
    D = chin - brow
    dome = dome_fit(fg, mid, brow - 0.5 * D, brow - 0.12 * D)
    if dome is not None:
        found["dome"] = dome["top"]
        found["domeRms"] = dome["rms"]
    in_range = lambda t: window[0] <= t <= window[1]
    m, e = found["matte"], found["dome"]
    height = chin - m if np.isfinite(m) else chin - window[0]
    found["domeEvidence"] = None
    if np.isfinite(m) and e is not None and e < m - DOME_TOP * height:
        # the dome reaches above the matte's top by more than DOME_TOP: skull the matte lost (a highlight) or the dome overshooting (an ellipse is not
        # every skull): the pixels of the strip between them say which, by their colour distance from the background (the ground's own noise is under 1)
        strip = np.zeros(fg.shape, bool)
        yy = np.arange(int(max(e, 0)), int(m))
        half = np.sqrt(np.clip(1.0 - ((yy - dome["cy"]) / dome["b"]) ** 2, 0.0, 1.0)) * dome["a"] * 0.8
        for y, wid in zip(yy, half):
            strip[y, int(mid - wid):int(mid + wid) + 1] = True
        found["domeEvidence"] = float(distance[strip].mean()) if strip.any() else 0.0
    if np.isfinite(m) and (e is None or abs(m - e) <= DOME_TOP * height or (found["domeEvidence"] is not None and found["domeEvidence"] < DOME_EVIDENCE)) and in_range(m):
        found.update(top=m, method="matte", completed=False)
    elif e is not None and in_range(e) and dome["rms"] <= 0.01 * (chin - e):
        found.update(top=e, method="dome", completed=True, dome_params=dome)
    else:
        found["top"] = float("nan")
        raise Refused("top_unsure", f"the skull's top is unsure: the matte says row {m:.0f}, the dome {('%.0f' % e) if e is not None else 'none'}, the face points allow "
                                    f"{window[0]:.0f} to {window[1]:.0f}")
    found["unsurePct"] = float(abs(m - e) / height * 100.0) if np.isfinite(m) and e is not None else float("nan")
    return found["top"], found


# ---- the portrait ------------------------------------------------------------------------------------------------------------------


def portrait_side(rgb: np.ndarray, points: dict[str, np.ndarray]) -> Side:
    """The portrait (RGB 0..1) and its 68 points in pixels as a Side. Raises `Refused` (with a code) when it lacks what the frame needs (jaw_8,
    the eyes, the brows, the nose), has no figure, is not a bald head (its skull's colour, `BALD`, or its proportions, `EYE_SPAN`), its skull's
    top is unsure (`portrait_top`) or the heights of its features are not an adult's (`PLAUSIBLE`)."""
    need = ["jaw_8"] + [f"{s}_eye_{k}" for s in ("right", "left") for k in range(6)] + [f"nose_{k}" for k in range(4)] \
        + [f"{s}_brow_{k}" for s in ("right", "left") for k in range(5)]
    if not all(n in points for n in need):
        raise Refused("face_points", "the portrait's face points are missing")
    mid = _mid_x({k: np.asarray(v, np.float64) for k, v in points.items()})
    if mid is None:
        raise Refused("face_points", "the portrait's face points are missing")
    fg, distance = portrait_matte(rgb, np.asarray(points["nose_3"], np.float64))
    top, tops = portrait_top(fg, distance, points, mid)
    if tops.get("completed"):  # the highlight took the skull's top from the matte: the dome fitted above the ears completes it
        d = tops["dome_params"]
        yy, xx = np.mgrid[0:fg.shape[0], 0:fg.shape[1]]
        dome = ((xx - mid) / d["a"]) ** 2 + ((yy - d["cy"]) / d["b"]) ** 2 <= 1.0
        fg = fg | (dome & (yy <= d["cy"]))
    chin = float(points["jaw_8"][1])
    height = chin - top
    span = abs(float(points["left_eye_3"][0]) - float(points["right_eye_0"][0])) / max(height, 1.0)
    if height < 50 or not EYE_SPAN[0] <= span <= EYE_SPAN[1]:  # (a head with hair, or a crop that is not a head, has other proportions)
        raise Refused("eye_span", f"the eyes' span over the head's height is {span:.2f}, not a bald head's ({EYE_SPAN[0]} to {EYE_SPAN[1]})")
    brows = [float(points[f"{s}_brow_{k}"][1]) for s in ("right", "left") for k in range(5) if f"{s}_brow_{k}" in points]
    if brows:  # the skull must be skin: the colour a little under the top against the forehead's (hair would hide the skull's outline)
        def patch(y0: float, y1: float) -> np.ndarray:
            y0, y1 = int(max(y0, 0)), int(max(y1, y0 + 2))
            x0, x1 = int(mid - 0.08 * height), int(mid + 0.08 * height)
            return np.median(np.asarray(rgb)[y0:y1, x0:x1, :3].reshape(-1, 3), axis=0)
        brow = float(np.mean(brows))
        skull, forehead = patch(top + 0.06 * height, top + 0.16 * height), patch(brow - 0.10 * height, brow - 0.04 * height)
        if float(np.abs(skull - forehead).max()) > BALD and float(skull @ [0.3, 0.59, 0.11]) < float(forehead @ [0.3, 0.59, 0.11]):  # (a skull lit lighter than the forehead is a highlight, not hair)
            raise Refused("not_bald", "the skull is not skin-coloured: hair hides its outline")
    shares = {"eyes": [f"{s}_eye_{k}" for s in ("right", "left") for k in range(6)], "brows": [f"{s}_brow_{k}" for s in ("right", "left") for k in range(5)],
              "nose_base": [f"nose_{k}" for k in range(4, 9)], "mouth": [f"mouth_inner_{k}" for k in range(8)]}
    for key, names in shares.items():
        if all(n in points for n in names):
            share = (float(np.mean([points[n][1] for n in names])) - top) / height
            if not PLAUSIBLE[key][0] <= share <= PLAUSIBLE[key][1]:
                raise Refused(f"share_{key}", f"the portrait puts the {key.replace('_', ' ')} at {share:.2f} of top-to-chin, not an adult's ({PLAUSIBLE[key][0]} to {PLAUSIBLE[key][1]})")
    named = {k: np.array([(float(v[0]) - mid) / height, (float(v[1]) - top) / height]) for k, v in points.items()}
    us, vs = _grid()
    px = mid + us[None, :] * height
    py = top + vs[:, None] * height
    cell = ndimage.map_coordinates(fg.astype(np.float32), [np.broadcast_to(py, (len(vs), len(us))), np.broadcast_to(px, (len(vs), len(us)))],
                                   order=0, cval=0.0) > 0.5
    cell = ndimage.binary_fill_holes(cell)
    # the ears are what an opening by a disc bigger than they are takes off the matte (EDT: erode by the disc, then grow it back)
    radius = OPEN_RADIUS / RES
    inside = ndimage.distance_transform_edt(np.pad(cell, 1, constant_values=True))[1:-1, 1:-1] > radius
    opened = ndimage.distance_transform_edt(~inside) <= radius
    opened &= cell
    left, right = _row_runs(opened)
    outline = {}
    for side, ids in (("l", range(0, 9)), ("r", range(16, 7, -1))):
        # the matte down to the jaw's first point, then the jaw as a smooth curve to where the outline ends
        pts = np.array([named[f"jaw_{k}"] for k in ids if f"jaw_{k}" in named])
        if len(pts) < 5:
            raise Refused("face_points", "the portrait's jaw points are missing")
        spline = CubicSpline(np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]), pts)
        dense = spline(np.linspace(0.0, spline.x[-1], 200))
        edge = left if side == "l" else right
        rows_ok = np.nonzero(np.isfinite(edge) & (vs >= 0.0) & (vs < pts[0, 1]))[0]
        head = np.stack([edge[rows_ok], vs[rows_ok]], axis=1)
        curve = np.concatenate([head, dense[dense[:, 1] >= pts[0, 1]]], axis=0)
        curve = curve[curve[:, 1] <= OUTLINE_END]
        outline[side] = curve
    ears: dict[str, np.ndarray | None] = {"l": None, "r": None}
    standing = cell & ~opened
    standing[(vs > 0.9) | (vs < 0.15), :] = False
    standing = ndimage.binary_opening(standing, iterations=1)
    labels, count = ndimage.label(standing)
    best: dict[str, tuple[float, int]] = {}
    for k in range(1, count + 1):
        part = labels == k
        area = float(part.sum()) * RES * RES
        centre = _cells(part).mean(axis=0)
        side = "l" if centre[0] < 0 else "r"
        if area >= EAR_AREA and 0.15 < centre[1] < 0.95 and abs(centre[0]) > 0.3 and area > best.get(side, (0.0, 0))[0]:
            best[side] = (area, k)
    for side, (_, k) in best.items():
        ears[side] = labels == k
    return Side(top, chin, mid, height, named, outline, ears, opened, tops)


# ---- the skin ----------------------------------------------------------------------------------------------------------------------


def _fill(tri_uv: np.ndarray) -> np.ndarray:
    """Raster of triangles given as (t, 3, 2) (u, v)."""
    us, vs = _grid()
    img = Image.new("L", (len(us), len(vs)), 0)
    draw = ImageDraw.Draw(img)
    cols = (tri_uv[..., 0] - us[0]) / RES
    rows = (tri_uv[..., 1] - vs[0]) / RES
    for a, b in zip(cols, rows):
        draw.polygon([(a[0], b[0]), (a[1], b[1]), (a[2], b[2])], fill=255)
    return np.asarray(img) > 0


def head_sets(c: carrier.Carrier) -> dict[str, np.ndarray]:
    """The carrier's vertex sets the map uses: `head` (the head's, the face's and the scalp's skin without the ears, the eyeballs and
    the tongue), `ear_l`, `ear_r`, `eyeball_l`, `eyeball_r`, `neck`, and `all` (everything the map moves: those, the lids, the lips and
    the mouth too)."""
    R = c.regions
    ears = np.union1d(R["ear_l"], R["ear_r"])
    inner = np.concatenate([R["eyeball_l"], R["eyeball_r"], R["tongue"]])
    head = np.setdiff1d(np.unique(np.concatenate([R["head"], R["face"], R["scalp"]])), np.concatenate([ears, inner]))
    allv = np.unique(np.concatenate([head, ears, inner, R["neck"]]))
    return {"head": head, "ear_l": R["ear_l"], "ear_r": R["ear_r"], "eyeball_l": R["eyeball_l"], "eyeball_r": R["eyeball_r"],
            "neck": R["neck"], "all": allv}


def _silhouette_rows(V: np.ndarray, faces: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each height in `ys` the (x_min, x_max) over the triangles' edges that cross it (NaN where none)."""
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    p0, p1 = V[e[:, 0]], V[e[:, 1]]
    lo, hi = np.minimum(p0[:, 1], p1[:, 1]), np.maximum(p0[:, 1], p1[:, 1])
    left = np.full(len(ys), np.nan)
    right = np.full(len(ys), np.nan)
    for i, y in enumerate(ys):
        hit = (lo <= y) & (hi > y)
        if not hit.any():
            continue
        t = (y - p0[hit, 1]) / (p1[hit, 1] - p0[hit, 1])
        x = p0[hit, 0] + t * (p1[hit, 0] - p0[hit, 0])
        left[i], right[i] = x.min(), x.max()
    return left, right


def skin_frame(V: np.ndarray, c: carrier.Carrier, sets: dict[str, np.ndarray]) -> tuple[float, float, float, float] | None:
    """(top, chin, mid, height) of the skin's head in metres: the bald skull's highest point, the chin's lowest front point (the face's
    midline vertices at most 3 cm behind the carrier's chin point), the middle of the eyes and the nose's line."""
    feats = carrier.features()
    ctrl = facial.controls(V)
    named = {k: V[v] for k, v in ctrl.items()}
    mid = _mid_x({k: p for k, p in named.items()})
    if mid is None:
        return None
    top = float(V[sets["head"], 1].max())
    chin_vertex = int(np.asarray(feats["chin"]).ravel()[0])
    face = c.regions["face"]
    near = face[(np.abs(V[face, 0] - mid) < 0.012) & (V[face, 2] > V[chin_vertex, 2] - 0.03) & (V[face, 1] < V[chin_vertex, 1] + 0.01)]
    chin = float(V[near, 1].min()) if len(near) else float(V[chin_vertex, 1])
    return top, chin, mid, top - chin


def skin_side(V: np.ndarray, c: carrier.Carrier, sets: dict[str, np.ndarray], frame: tuple[float, float, float, float] | None = None) -> Side | None:
    """The skin's head as a Side (None without its frame)."""
    frame = frame or skin_frame(V, c, sets)
    if frame is None:
        return None
    top, chin, mid, height = frame

    def norm(P: np.ndarray) -> np.ndarray:
        return np.stack([(P[..., 0] - mid) / height, (top - P[..., 1]) / height], axis=-1)

    named = {k: norm(V[v]) for k, v in facial.controls(V).items()}
    faces = c.faces.astype(np.int64)
    in_head = np.zeros(len(V), bool)
    in_head[sets["head"]] = True
    head_faces = faces[in_head[faces].all(axis=1)]
    _, vs = _grid()
    ys = top - vs * height
    left, right = _silhouette_rows(V, head_faces, ys)
    # below the cheeks the head's silhouette is the jaw's back (the rami, wider than the face's jaw line, hidden behind the neck in a front
    # view): the jaw line the picture draws is the face patch's own edge, so the outline passes from the head's silhouette to the face's
    in_face = np.zeros(len(V), bool)
    in_face[np.setdiff1d(c.regions["face"], np.concatenate([sets["ear_l"], sets["ear_r"]]))] = True
    f_left, f_right = _silhouette_rows(V, faces[in_face[faces].all(axis=1)], ys)
    fade = np.clip(1.0 - (vs - JAW_FROM) / JAW_FADE, 0.0, 1.0)
    fade[vs < JAW_FROM] = 1.0
    for edge, f_edge in ((left, f_left), (right, f_right)):
        use = np.isfinite(f_edge) & (vs >= JAW_FROM)
        edge[use] = f_edge[use] + fade[use] * (edge[use] - f_edge[use])
    outline = {}
    for side, edge in (("l", left), ("r", right)):
        ok = np.isfinite(edge) & (vs >= 0.0) & (vs <= OUTLINE_END)
        u = ndimage.gaussian_filter1d((edge[ok] - mid) / height, SMOOTH / RES, mode="nearest")
        outline[side] = np.stack([u, vs[ok]], axis=1)
    head_raster = _fill(norm(V[head_faces]))
    ears: dict[str, np.ndarray | None] = {}
    for side, key in (("l", "ear_l"), ("r", "ear_r")):
        # carrier left (+x, image right) is the portrait's right side; "l" here is the image's left, i.e. -x
        ear = sets["ear_r"] if side == "l" else sets["ear_l"]
        flag = np.zeros(len(V), bool)
        flag[ear] = True
        ear_faces = faces[flag[faces].all(axis=1)]
        raster = _fill(norm(V[ear_faces])) & ~head_raster if len(ear_faces) else None
        ears[side] = raster if raster is not None and raster.sum() * RES * RES >= EAR_AREA * 0.25 else None
    return Side(top, chin, mid, height, named, outline, ears, head_raster)


# ---- the ears' form ----------------------------------------------------------------------------------------------------------------


def ear_form(V: np.ndarray, c: carrier.Carrier, sets: dict[str, np.ndarray]) -> dict[str, Any]:
    """The form of each ear on the skin `V`, measured: `height` (m, up), `stand` (m: how far its outermost point stands off the head's side at its
    root), `depth` (front to back), `ratio` (height over stand-off: a cone stands far off for its height), and `curvature` (the mean curvature of
    its helix rim, times the ear's height: the rim is the ear's farthest point sideways at each of 12 heights, the curvature its second
    difference, so a point is a spike and a rolled rim is gentle). An ear is a `cone` when its ratio is under EAR_CONE_D and its curvature at
    least EAR_CONE_K times the other's; `verdict` is the carrier-side key of the one cone ("ear_l" or "ear_r") when the other is not, "both" when both are, None."""
    faces = c.faces.astype(np.int64)
    out: dict[str, Any] = {}
    for key in ("ear_l", "ear_r"):
        ear = sets[key]
        root = ear[_rings(faces, ear, len(V)) == 0]
        P = V[ear]
        side = float(np.abs(V[root, 0]).mean())
        height = float(np.ptp(P[:, 1]))
        stand = float(np.abs(P[:, 0]).max()) - side
        edges = np.linspace(P[:, 1].min(), P[:, 1].max(), 13)
        rim = np.array([np.abs(P[(P[:, 1] >= a) & (P[:, 1] <= b), 0]).max() - side if ((P[:, 1] >= a) & (P[:, 1] <= b)).any() else 0.0
                        for a, b in zip(edges[:-1], edges[1:])])
        curvature = float((np.abs(np.diff(rim, 2)) / (height / 12.0) ** 2 * height).mean())
        out[key] = {"height": height, "stand": stand, "depth": float(np.ptp(P[:, 2])), "ratio": height / max(stand, 1e-6), "curvature": curvature}
    cone = {k: out[k]["ratio"] < EAR_CONE_D and out[k]["curvature"] >= EAR_CONE_K * out["ear_r" if k == "ear_l" else "ear_l"]["curvature"] for k in out}
    # (a cone beside a good ear: the other's ratio is not a cone's; two with the rim and ratio of a cone are both left)
    both = all(out[k]["ratio"] < EAR_CONE_D for k in out)
    out["verdict"] = "both" if both else next((k for k, v in cone.items() if v), None)
    return out


def mirror_ear(V: np.ndarray, c: carrier.Carrier, sets: dict[str, np.ndarray], bad: str) -> np.ndarray:
    """`V` with the ear `bad` ("ear_l" or "ear_r") replaced by the other ear mirrored across the head's mid-plane (the carrier's `mirror`,
    x = the face's middle) and set on the bad ear's root (the mirrored ear moved by the difference of the two roots' means), blended into
    the bad ear's own over EAR_BLEND from the root."""
    faces = c.faces.astype(np.int64)
    ear = sets[bad]
    root = _rings(faces, ear, len(V)) == 0
    frame = skin_frame(V, c, sets)
    mid = frame[2] if frame is not None else 0.0
    twin = V[c.mirror[ear]] * np.array([-1.0, 1.0, 1.0]) + np.array([2.0 * mid, 0.0, 0.0])
    twin = twin + (V[ear][root].mean(axis=0) - twin[root].mean(axis=0))
    r = _smooth(1.0 - spatial.cKDTree(V[ear][root]).query(V[ear])[0] / EAR_BLEND)
    out = V.copy()
    out[ear] = r[:, None] * V[ear] + (1.0 - r[:, None]) * twin
    return out


# ---- the map -----------------------------------------------------------------------------------------------------------------------


def _symmetrise(named: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = {}
    for k, p in named.items():
        q = named.get(facial.mirror_name(k))
        out[k] = p if q is None else 0.5 * (p + np.array([-q[0], q[1]]))
    return out


def _root(side: Side, which: str) -> list[np.ndarray] | None:
    """The top, middle and bottom (u, v) of where an ear leaves the head (its cells within a few cells of the head's), None without an ear."""
    ear = side.ears.get(which)
    if ear is None:
        return None
    touching = _cells(ear & ndimage.binary_dilation(side.head, iterations=3))
    if len(touching) < 5:
        return None
    return [touching[int(np.argmin(touching[:, 1]))], touching.mean(axis=0), touching[int(np.argmax(touching[:, 1]))]]


def pairs(skin: Side, portrait: Side, symmetric: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """(source (n, 2), target (n, 2), lambda's share of each pair (`STIFF`), counts by kind) of the pairs the map is fitted to."""
    src, dst, kind, counts = [], [], [], {}

    def add(s_: np.ndarray, t_: np.ndarray, k: str) -> None:
        src.append(np.asarray(s_, np.float64))
        dst.append(np.asarray(t_, np.float64))
        kind.append(k)

    tgt_named = _symmetrise(portrait.named) if symmetric else portrait.named
    names = [n for n in skin.named if n in tgt_named and not n.startswith("jaw")]
    for n in names:
        add(skin.named[n], tgt_named[n], "points")
    counts["points"] = len(names)
    rows = {side: (_arc(skin.outline[side], OUTLINE_POINTS), _arc(portrait.outline[side], OUTLINE_POINTS)) for side in ("l", "r")}
    for side, other in (("l", "r"), ("r", "l")):
        s_, t_ = rows[side]
        if symmetric:
            t_ = 0.5 * (t_ + rows[other][1] * np.array([-1.0, 1.0]))
        for a_, b_ in zip(s_[1:], t_[1:]):
            add(a_, b_, "outline")
    counts["outline"] = 2 * (OUTLINE_POINTS - 1)
    n_ears = 0
    for side in ("l", "r"):
        a_, b_ = _root(skin, side), _root(portrait, side)
        if a_ is not None and b_ is not None:  # where each ear leaves the head: its top, middle and bottom, so the ear sits where the portrait's does
            for x, y in zip(a_, b_):
                add(x, y, "ears")
            n_ears += len(a_)
    counts["ear_roots"] = n_ears
    add([0.0, 0.0], [0.0, 0.0], "firm")
    add([0.0, 1.0], [0.0, 1.0], "firm")
    counts["top_chin"] = 2
    for a_ in ANCHORS:
        add(a_, a_, "anchors")
    counts["anchors"] = len(ANCHORS)
    return np.array(src), np.array(dst), np.array([STIFF[k] for k in kind]), counts


class Map:
    """The thin-plate map f: (u, v) -> (u, v), the identity plus a smooth displacement."""

    def __init__(self, src: np.ndarray, dst: np.ndarray, lam: float, share: np.ndarray | None = None):
        self.src, self.dst, self.lam = src, dst, lam
        self.share = share if share is not None else np.ones(len(src))
        smoothing = lam * (share if share is not None else np.ones(len(src)))
        self.field = RBFInterpolator(src, dst - src, kernel="thin_plate_spline", smoothing=smoothing, degree=1)

    def __call__(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, np.float64)
        return p + self.field(p.reshape(-1, 2)).reshape(p.shape)

    def jacobian(self, p: np.ndarray, eps: float = 1e-3) -> np.ndarray:
        """(n, 2, 2): d(out)/d(in) by central differences."""
        p = np.asarray(p, np.float64).reshape(-1, 2)
        J = np.zeros((len(p), 2, 2))
        for k in range(2):
            d = np.zeros(2)
            d[k] = eps
            J[:, :, k] = (self(p + d) - self(p - d)) / (2 * eps)
        return J


def _domain(skin: Side, uv: np.ndarray) -> np.ndarray:
    """The points the map must not fold at: the head's vertices and a grid over the outline (a little beyond)."""
    out = [uv]
    left = np.interp(np.linspace(-0.05, 1.2, 60), skin.outline["l"][:, 1], skin.outline["l"][:, 0])
    right = np.interp(np.linspace(-0.05, 1.2, 60), skin.outline["r"][:, 1], skin.outline["r"][:, 0])
    for v, a, b in zip(np.linspace(-0.05, 1.2, 60), left, right):
        out.append(np.stack([np.linspace(a - 0.1, b + 0.1, 40), np.full(40, v)], axis=1))
    return np.concatenate(out)


def fit_map(skin: Side, portrait: Side, uv_domain: np.ndarray, symmetric: bool) -> tuple[Map, Map, dict[str, Any]]:
    """The map with the smallest lambda that does not fold (the least Jacobian determinant over the domain at least MIN_DET), and the
    smoother map (`Z_LAMBDA`) the face's depth follows."""
    src, dst, share, counts = pairs(skin, portrait, symmetric)
    domain = _domain(skin, uv_domain)
    chosen = None
    for lam in LAMBDAS:
        f = Map(src, dst, lam, share)
        det = np.linalg.det(f.jacobian(domain))
        chosen = (f, float(det.min()), lam)
        if det.min() >= MIN_DET:
            break
    f, det, lam = chosen
    miss = np.linalg.norm(f(src) - dst, axis=1)
    on = share == STIFF["points"]
    return f, Map(src, dst, Z_LAMBDA, share), {"lambda": lam, "minDet": det, "folds": bool(det <= 0.0), "pairs": counts,
                                                 "targetErrorPct": float(np.sqrt((miss ** 2).mean()) * 100.0), "targetMaxPct": float(miss.max() * 100.0),
                                                 "pointErrorPct": float(np.sqrt((miss[on] ** 2).mean()) * 100.0)}


def _fit_similarity(src: np.ndarray, dst: np.ndarray, pivot: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """The scale and turn of the similarity that holds `pivot` (the ear's root, (u, v) on the skin) on `target` (where the map puts it) and
    takes the boundary cells of raster `src` (the skin's ear off the head) closest to those of raster `dst` (the portrait's), both ways
    (chamfer), started from the areas."""
    S, T = _cells(_edge(src)), _cells(_edge(dst))
    s0 = float(np.clip(math.sqrt(dst.sum() / max(src.sum(), 1)), *EAR_SCALE))
    tree_s, tree_t = spatial.cKDTree(S), spatial.cKDTree(T)

    def rotation(a: float) -> np.ndarray:
        return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])

    def resid(x: np.ndarray) -> np.ndarray:
        s, a = x
        R = rotation(a)
        moved = s * (S - pivot) @ R.T + target
        back = ((T - target) / s) @ R + pivot  # the target's cells brought back onto the skin's, measured there (in the target's scale)
        return np.concatenate([tree_t.query(moved)[0], tree_s.query(back)[0] * s])

    out = optimize.least_squares(resid, np.array([s0, 0.0]), bounds=([EAR_SCALE[0], -EAR_TURN], [EAR_SCALE[1], EAR_TURN]), x_scale=[0.1, 0.1])
    return float(out.x[0]), float(out.x[1])


def _rings(faces: np.ndarray, ids: np.ndarray, n: int, rounds: int = 4) -> np.ndarray:
    """(len(ids),) each vertex of the piece `ids`'s ring distance from its root (the vertices that share a triangle with the rest of the
    skin), 0 at the root."""
    inside = np.zeros(n, bool)
    inside[ids] = True
    touching = inside[faces]
    boundary = np.zeros(n, bool)
    mixed = touching.any(axis=1) & ~touching.all(axis=1)
    boundary[faces[mixed][touching[mixed]]] = True
    dist = np.full(n, 1 << 20)
    dist[boundary & inside] = 0
    inner = faces[touching.all(axis=1)]
    edges = np.concatenate([inner[:, [0, 1]], inner[:, [1, 2]], inner[:, [2, 0]]])
    edges = np.concatenate([edges, edges[:, ::-1]])
    for ring in range(1, rounds + 2):
        frontier = dist[edges[:, 0]] == ring - 1
        reach = edges[frontier, 1]
        reach = reach[dist[reach] > ring]
        dist[reach] = ring
    return dist[ids]


def _smooth_depth(faces: np.ndarray, ids: np.ndarray, V: np.ndarray) -> np.ndarray:
    """(len(ids),) the depth (z) of the surface about each vertex of `ids` with its relief taken out: the vertices' z averaged with their
    neighbours' over DEPTH_ROUNDS rounds (a nose, a brow ridge and a lip are flattened into the face's plane)."""
    from scipy import sparse

    local = np.full(len(V), -1, np.int64)
    local[ids] = np.arange(len(ids))
    tri = local[faces]
    tri = tri[(tri >= 0).all(axis=1)]
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    A = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(ids), len(ids))).tocsr()
    A = ((A + A.T) > 0).astype(np.float64)
    deg = np.maximum(np.asarray(A.sum(axis=1)).ravel(), 1.0)
    z = V[ids, 2].copy()
    for _ in range(DEPTH_ROUNDS):
        z = 0.5 * z + 0.5 * (A @ z) / deg
    return z


def weight(y: np.ndarray, y_chin: float, y_base: float) -> np.ndarray:
    """1 from the chin up, 0 at the neck's base, smooth between."""
    t = np.clip((np.asarray(y) - y_base) / max(y_chin - y_base, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _smooth(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def apply(V: np.ndarray, c: carrier.Carrier, sets: dict[str, np.ndarray], frame: tuple[float, float, float, float], f: Map, fz: Map,
          skin: Side, portrait: Side, symmetric: bool = True) -> tuple[np.ndarray, dict[str, Any]]:
    """The map applied to the skin `V` (N, 3): the head by `weight`, z by the v-scale, the ears as pieces, the eyeballs rigidly."""
    top, chin, mid, height = frame
    out = V.copy()
    info: dict[str, Any] = {}

    def to_uv(P: np.ndarray) -> np.ndarray:
        return np.stack([(P[:, 0] - mid) / height, (top - P[:, 1]) / height], axis=1)

    def to_xy(uv: np.ndarray) -> np.ndarray:
        return np.stack([mid + uv[:, 0] * height, top - uv[:, 1] * height], axis=1)

    y_base = float(V[sets["neck"], 1].min())
    ids = sets["all"]
    ears = np.union1d(sets["ear_l"], sets["ear_r"])
    balls = np.union1d(sets["eyeball_l"], sets["eyeball_r"])
    body = np.setdiff1d(ids, np.concatenate([ears, balls]))
    uv = to_uv(V[body])
    w = weight(V[body, 1], chin, y_base)
    moved = uv + w[:, None] * (f(uv) - uv)
    out[body, 0:2] = to_xy(moved)
    # z: the relief of the face (how far each vertex stands off the head's smooth surface) scaled by the map's local v-scale, so the profile
    # keeps its proportions when a part of the face is made taller or shorter (the nose gets no longer as the lower face grows)
    surface = _smooth_depth(c.faces.astype(np.int64), body, V)
    rec: dict[str, Any] = {"surface": surface, "yBase": y_base, "ears": {}}
    vscale = np.clip(fz.jacobian(uv)[:, 1, 1], *Z_SCALE)
    out[body, 2] = surface + (V[body, 2] - surface) * (1.0 + w * (vscale - 1.0))
    faces = c.faces.astype(np.int64)
    pieces = {}
    for side, key in (("l", "ear_r"), ("r", "ear_l")):  # "l" is the picture's left: the carrier's right (-x)
        ear = sets[key]
        ring = _rings(faces, ear, len(V))
        place = to_uv(V[ear])
        w_ear = weight(V[ear, 1], chin, y_base)
        mapped = place + w_ear[:, None] * (f(place) - place)
        pieces[side] = (ear, ring, place, mapped)
    fits = {}
    for side, (ear, ring, place, mapped) in pieces.items():
        src, dst = skin.ears.get(side), portrait.ears.get(side)
        if src is not None and dst is not None:
            fits[side] = _fit_similarity(src, dst, place[ring == 0].mean(axis=0), mapped[ring == 0].mean(axis=0))
    if symmetric and len(fits) == 2:  # the two ears alike: one scale, mirrored turns
        scale = 0.5 * (fits["l"][0] + fits["r"][0])
        turn = 0.5 * (fits["l"][1] - fits["r"][1])
        fits = {"l": (scale, turn), "r": (scale, -turn)}
    for side, (ear, ring, place, mapped) in pieces.items():
        if side not in fits:
            out[ear, 0:2] = to_xy(mapped)
            info[f"ear_{side}"] = {"similarity": False}
            continue
        s, a = fits[side]
        root = ring == 0
        # the blend by distance from the root (a thin ear's two sheets at one place move alike: by rings they would pass through each other)
        r = _smooth(1.0 - spatial.cKDTree(V[ear][root]).query(V[ear])[0] / EAR_BLEND) if root.any() else np.zeros(len(ear))
        pivot, target = place[root].mean(axis=0), mapped[root].mean(axis=0)
        R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        similar = s * (place - pivot) @ R.T + target
        z_root = float(V[ear][root, 2].mean()) if root.any() else float(V[ear, 2].mean())
        blended = r[:, None] * mapped + (1.0 - r[:, None]) * similar
        out[ear, 0:2] = to_xy(blended)
        out[ear, 2] = V[ear, 2] + (1.0 - r) * (s - 1.0) * (V[ear, 2] - z_root)
        info[f"ear_{side}"] = {"similarity": True, "scale": s, "turnDeg": math.degrees(a)}
        rec["ears"][side] = {"scale": s, "turn": a, "pivot": pivot.tolist(), "target": target.tolist(), "zRoot": z_root, "root": V[ear][root].tolist()}
    # the eyeballs: rigid with their socket's map (the lids' rim moved as a whole), the radius by the opening's change of width
    feats = carrier.features()
    for side, key, rim in (("l", "eyeball_l", "eye_opening_L"), ("r", "eyeball_r", "eye_opening_R")):
        ball = sets[key]
        centre = V[ball].mean(axis=0)
        rim_ids = np.asarray(feats[rim], np.int64)
        shift = (out[rim_ids] - V[rim_ids]).mean(axis=0)
        k = float(np.ptp(out[rim_ids, 0])) / max(float(np.ptp(V[rim_ids, 0])), 1e-9)
        out[ball] = centre + shift + k * (V[ball] - centre)
        info[f"eyeball_{side}"] = {"radiusScale": k, "moveMm": float(np.linalg.norm(shift) * 1000.0)}
    info["relief"] = {"scaleMin": float(vscale.min()), "scaleMax": float(vscale.max())}
    info["record"] = rec
    return out, info


# ---- the measures ------------------------------------------------------------------------------------------------------------------


def _feature_v(named: dict[str, np.ndarray]) -> dict[str, float]:
    out = {}
    for key, (a, na, b, nb) in MEASURES.items():
        names = [f"{a}{k}" for k in range(na)] + ([f"{b}{k}" for k in range(nb)] if b else [])
        if key == "nose_base":
            names = [f"nose_{k}" for k in range(4, 9)]
        if all(n in named for n in names):
            out[key] = float(np.mean([named[n][1] for n in names]))
    return out


def _widest(side: Side) -> tuple[float, float]:
    """(v, half-width u) of the outline's widest row between the brow line's top and the jaw (the ears are not in it)."""
    rows = np.linspace(0.05, 0.9, 200)
    half = 0.5 * (np.interp(rows, side.outline["r"][:, 1], side.outline["r"][:, 0]) - np.interp(rows, side.outline["l"][:, 1], side.outline["l"][:, 0]))
    k = int(np.argmax(half))
    return float(rows[k]), float(half[k])


def _iou(a: Side, b: Side) -> float:
    rows = np.linspace(0.0, OUTLINE_END, 400)
    al, ar = (np.interp(rows, a.outline[s][:, 1], a.outline[s][:, 0], left=np.nan, right=np.nan) for s in ("l", "r"))
    bl, br = (np.interp(rows, b.outline[s][:, 1], b.outline[s][:, 0], left=np.nan, right=np.nan) for s in ("l", "r"))
    ok = np.isfinite(al) & np.isfinite(ar) & np.isfinite(bl) & np.isfinite(br)
    inter = np.clip(np.minimum(ar, br) - np.maximum(al, bl), 0.0, None)[ok]
    union = (np.maximum(ar, br) - np.minimum(al, bl))[ok]
    return float(inter.sum() / max(union.sum(), 1e-9))


def profile_angle(V: np.ndarray, c: carrier.Carrier, frame: tuple[float, float, float, float]) -> float:
    """The angle (degrees) at the nose's tip between the nose's bridge top and the chin's lowest front point, in the side view."""
    ctrl = facial.controls(V)
    top, chin, mid, _ = frame
    face = c.regions["face"]
    tip = V[ctrl["nose_3"]][[1, 2]]
    bridge = V[ctrl["nose_0"]][[1, 2]]
    near = face[(np.abs(V[face, 0] - mid) < 0.012) & (V[face, 1] < chin + 0.004)]
    chin_point = V[near[int(np.argmax(V[near, 2]))]][[1, 2]] if len(near) else V[face[int(np.argmin(V[face, 1]))]][[1, 2]]
    a, b = bridge - tip, chin_point - tip
    return float(math.degrees(math.acos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1.0, 1.0))))


def measures(before: Side, after: Side, portrait: Side, angles: tuple[float, float]) -> dict[str, Any]:
    """The head's measures as shares of its height (the portrait's, the skin's before and after the map)."""
    out: dict[str, Any] = {"v": {}, "iou": {"before": _iou(before, portrait), "after": _iou(after, portrait)}, "profileDeg": {"before": angles[0], "after": angles[1]}}
    named = {"portrait": portrait.named, "before": before.named, "after": after.named}
    rows = {k: _feature_v(v) for k, v in named.items()}
    for key in MEASURES:
        out["v"][key] = {k: rows[k].get(key) for k in rows}
    out["v"]["chin"] = {k: 1.0 for k in rows}
    wide = {"portrait": _widest(portrait), "before": _widest(before), "after": _widest(after)}
    out["widest"] = {k: {"v": v[0], "halfWidth": v[1]} for k, v in wide.items()}
    return out


# ---- the stage ---------------------------------------------------------------------------------------------------------------------


def skull_form(side: Side) -> dict[str, float]:
    """The skull's form from the head's outline (rows 0.02 to 0.45 of the head's height from the top): `round` (the half-width a twelfth down over the
    half-width a third down: a dome is near 0.6, a cone's top is thin) and `convexGap` (how far the half-width falls under its own upper concave envelope, share of the
    head's height: a skull squeezed to a cone and pinched at the temples is less convex than the one it came from)."""
    rows = np.linspace(0.02, 0.45, 200)
    half = 0.5 * (np.interp(rows, side.outline["r"][:, 1], side.outline["r"][:, 0]) - np.interp(rows, side.outline["l"][:, 1], side.outline["l"][:, 0]))
    at = lambda v: float(np.interp(v, rows, half))
    peak = int(np.argmax(half)) + 1  # (down to the widest row: the outline widens there, and widens ever more slowly if the skull is convex)
    chain: list[int] = []
    for i in range(peak):  # the upper concave envelope of the half-widths (monotone chain)
        while len(chain) >= 2 and (half[chain[-1]] - half[chain[-2]]) * (rows[i] - rows[chain[-2]]) <= (half[i] - half[chain[-2]]) * (rows[chain[-1]] - rows[chain[-2]]):
            chain.pop()
        chain.append(i)
    envelope = np.interp(rows[:peak], rows[chain], half[chain])
    return {"round": at(0.083) / max(at(0.333), 1e-6), "convexGap": float(max(0.0, np.max(envelope - half[:peak])))}


def guards(before: Side, after: Side, portrait: Side, angles: tuple[float, float]) -> tuple[str, str] | None:
    """(code, words) of the first limit the mapped head breaks, None when it keeps them all: the widest row of the outline moved more than
    WIDEST_MOVE, the profile angle more than PROFILE_MOVE, the skull less round by SKULL_ROUND or with a dent grown by SKULL_DENT."""
    moved = abs(_widest(after)[0] - _widest(before)[0])
    if moved > WIDEST_MOVE:
        return "widest_moved", f"the map moves the head's widest row {moved * 100:.0f} % of its height (limit {WIDEST_MOVE * 100:.0f} %)"
    turn = abs(angles[1] - angles[0])
    if turn > PROFILE_MOVE:
        return "profile_moved", f"the map turns the profile {turn:.1f} degrees (limit {PROFILE_MOVE:.0f})"
    a, b = skull_form(before), skull_form(after)
    if b["round"] < a["round"] - SKULL_ROUND:
        return "skull_less_round", f"the map makes the skull less round: {a['round']:.2f} to {b['round']:.2f} (limit {SKULL_ROUND})"
    if b["convexGap"] > a["convexGap"] + SKULL_DENT:
        return "skull_dented", f"the map makes the skull less convex: a dent of {a['convexGap'] * 100:.1f} % grows to {b['convexGap'] * 100:.1f} % of the head's height (limit {SKULL_DENT * 100:.0f} %)"
    return None


def fit(V: np.ndarray, c: carrier.Carrier, rgb: np.ndarray | None, points: dict[str, np.ndarray] | None, symmetric: bool = True
        ) -> tuple[np.ndarray, dict[str, Any]]:
    """The skin `V` (N, 3) with the head's proportions of the portrait (RGB 0..1, with its 68 points in pixels). Returns the new vertices
    and a record: {"applied": bool, "code": why not (a word), "reason": words when not, "tops": the portrait's top by each method, "map", "ears",
    "eyeballs", "measures", "skull"}. A copy of `V` comes back, unchanged, without a portrait or its face, or when a guard refuses the map:
    the portrait's own proportions (`PLAUSIBLE`), the top of its skull (`portrait_top`), and the mapped head's widest row, profile and skull
    (`guards`)."""
    if rgb is None or not points:
        return V.copy(), {"applied": False, "code": "no_portrait", "reason": "no portrait with a face: the head keeps the sculpt's proportions"}
    sets = head_sets(c)
    frame = skin_frame(V, c, sets)
    if frame is None:
        return V.copy(), {"applied": False, "code": "no_frame", "reason": "the skin's head has no frame: the head keeps the sculpt's proportions"}
    try:
        portrait = portrait_side(rgb, points)
    except Refused as refusal:
        return V.copy(), {"applied": False, "code": refusal.code, "reason": f"{refusal.words}: the head keeps the sculpt's proportions"}
    before = skin_side(V, c, sets, frame)
    uv = np.stack([(V[sets["all"], 0] - frame[2]) / frame[3], (frame[0] - V[sets["all"], 1]) / frame[3]], axis=1)
    f, fz, map_info = fit_map(before, portrait, uv, symmetric)
    if map_info["folds"]:
        return V.copy(), {"applied": False, "code": "map_folds", "tops": portrait.tops, "map": map_info,
                          "reason": f"the map folds the head (least determinant {map_info['minDet']:.2f} at the largest lambda): the head keeps the sculpt's proportions"}
    out, parts = apply(V, c, sets, frame, f, fz, before, portrait, symmetric)
    after = skin_side(out, c, sets, frame)
    angles = (profile_angle(V, c, frame), profile_angle(out, c, frame))
    refusal = guards(before, after, portrait, angles)
    skull = {"before": skull_form(before), "after": skull_form(after)}
    if refusal is not None:
        return V.copy(), {"applied": False, "code": refusal[0], "reason": f"{refusal[1]}: the head keeps the sculpt's proportions", "tops": portrait.tops, "map": map_info,
                          "measures": measures(before, after, portrait, angles), "skull": skull}
    rec = parts.pop("record")
    rec.update({"src": f.src, "dst": f.dst, "share": f.share, "lambda": f.lam, "frame": list(frame), "before": V.copy(), "ids": sets["all"]})
    return out, {"applied": True, "code": "", "tops": portrait.tops, "map": map_info, **parts, "measures": measures(before, after, portrait, angles),
                 "frame": list(frame), "skull": skull, "record": rec}


def pack(record: dict[str, Any]) -> dict[str, np.ndarray]:
    """The map's record (`fit`'s `record`) as the arrays `body.npz` stores: everything `carry` needs to bring the sculpt through the same map."""
    meta = {"lambda": record["lambda"], "frame": record["frame"], "yBase": record["yBase"], "ears": record["ears"]}
    return {"headmap_src": record["src"], "headmap_dst": record["dst"], "headmap_share": record["share"], "headmap_before": record["before"],
            "headmap_surface": record["surface"], "headmap_ids": record["ids"], "headmap_meta": np.array(json.dumps(meta))}


def carry(points: np.ndarray, stored: dict[str, np.ndarray], c: carrier.Carrier) -> np.ndarray:
    """The points `points` (n, 3, the sculpt's, in the character frame) carried through the map `stored` holds (`pack`'s arrays) exactly as the
    skin's own vertices were: a point whose nearest vertex of the skin before the map is a head vertex, within CARRY_NEAR, moves with it (the head by `weight`, its
    relief scaled about the head's smooth surface, an ear's points by their ear's similarity blended into the map over EAR_BLEND from its root);
    the others stay."""
    meta = json.loads(str(stored["headmap_meta"]))
    top, chin, mid, height = meta["frame"]
    f = Map(stored["headmap_src"], stored["headmap_dst"], meta["lambda"], stored["headmap_share"])
    fz = Map(stored["headmap_src"], stored["headmap_dst"], Z_LAMBDA, stored["headmap_share"])
    before, ids = stored["headmap_before"], stored["headmap_ids"]
    sets = head_sets(c)
    points = np.asarray(points, np.float64)
    dist, vid = spatial.cKDTree(before).query(points)  # the nearest vertex of the whole skin: a point nearer the shoulder than the head stays
    moves = np.zeros(len(before), bool)
    moves[ids] = True
    near = (dist < CARRY_NEAR) & moves[vid]
    uv = np.stack([(points[:, 0] - mid) / height, (top - points[:, 1]) / height], axis=1)
    w = weight(points[:, 1], chin, meta["yBase"])
    moved = uv + w[:, None] * (f(uv) - uv)
    xy = np.stack([mid + moved[:, 0] * height, top - moved[:, 1] * height], axis=1)
    ear_of = {}
    for side, key in (("l", "ear_r"), ("r", "ear_l")):
        for v in sets[key]:
            ear_of[int(v)] = side
    body = np.setdiff1d(sets["all"], np.concatenate([sets["ear_l"], sets["ear_r"], sets["eyeball_l"], sets["eyeball_r"]]))
    where = np.full(len(before), -1, np.int64)
    where[body] = np.arange(len(body))
    z = points[:, 2].copy()
    vscale = np.clip(fz.jacobian(uv)[:, 1, 1], *Z_SCALE)
    in_body = near & (where[vid] >= 0)
    surf = stored["headmap_surface"][np.maximum(where[vid], 0)]
    z[in_body] = surf[in_body] + (points[in_body, 2] - surf[in_body]) * (1.0 + w[in_body] * (vscale[in_body] - 1.0))
    result = np.where(near[:, None], np.concatenate([xy, z[:, None]], axis=1), points)
    for side, e in meta["ears"].items():
        mine = near & np.array([ear_of.get(int(v)) == side for v in vid])
        if not mine.any():
            continue
        R = np.array([[math.cos(e["turn"]), -math.sin(e["turn"])], [math.sin(e["turn"]), math.cos(e["turn"])]])
        similar = e["scale"] * (uv[mine] - np.array(e["pivot"])) @ R.T + np.array(e["target"])
        r = _smooth(1.0 - spatial.cKDTree(np.array(e["root"])).query(points[mine])[0] / EAR_BLEND)
        blended = r[:, None] * moved[mine] + (1.0 - r[:, None]) * similar
        result[mine, 0] = mid + blended[:, 0] * height
        result[mine, 1] = top - blended[:, 1] * height
        result[mine, 2] = points[mine, 2] + (1.0 - r) * (e["scale"] - 1.0) * (points[mine, 2] - e["zRoot"])
    return result
