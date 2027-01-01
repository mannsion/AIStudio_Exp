"""The hair picture (docs/grow.md, Hair): the design's portrait with the hair on, which the hair model drew its cards from, read as the
evidence of where the hair is. It is measured, never judged by a model.

- `read`: the picture and, when the vision service read it, the face's eyes and mouth (pixels).
- `matte`: which pixels are hair: not the background (the colour along the picture's border), not skin (the colour of the cheeks), the
  piece of them that belongs to the head (eyes, brows and lips are small pieces of their own, left out), holes filled.
- `Camera`: the picture as an upright orthographic front camera over the character frame (+z toward the viewer, y up), placed by the
  eyes and the mouth (`from_face`: the least-squares scale and translation), else by the hair's own outline against the cards'
  (`from_outline`). A long lens, so the picture's depth is ignored.
- `Matte` samples the matte at character-frame points (`inside`, `signed`: the distance in metres past its outline, negative inside)
  and counts the share two silhouettes share (`iou`).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BORDER = 0.02            # the share of the picture's width and height along its edge that gives the background's colour
BACKGROUND_SIGMA = 4.0   # a pixel within this many standard deviations (CIE Lab, floored) of the background's colour is background
SKIN_SIGMA = 3.0         # ... and of the cheeks' colour, skin
COLOUR_FLOOR = 9.0       # no colour model is tighter than this (Lab units): shaded skin and a graded background spread wider than any patch shows
CHEEK_DOWN = (0.45, 0.9)   # the cheek patch lies this far (the eyes' distance a unit) under the eyes' line to the mouth's ...
CHEEK_SPAN = 0.45          # ... and this far either side of the face's middle
DARK_SHARE = 0.45        # a pixel darker than this share of the skin sample's lightness is hair, however wide the skin's colour spreads
PIECE_SHARE = 0.25       # a piece of hair with less than this share of the largest is not the head's hair (an eye, a brow, a lash)
OPEN_PX = 2              # the matte is opened by this many pixels (a thread of shadow along the jaw is not hair)
MASK_STEP_M = 0.002      # the matte is sampled on a grid this fine in the character frame (Matte.grid)
OUTLINE_SEARCH = 0.08    # `from_outline` searches the scale this far either way of the hair's own size ratio (a share) ...
OUTLINE_SHIFT_M = 0.06   # ... and the translation this far (metres)


def _lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB (0..255) to CIE Lab (D65)."""
    c = np.clip(np.asarray(rgb, np.float64) / 255.0, 0.0, 1.0)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = lin @ np.array([[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]]) / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


@dataclass(frozen=True)
class Picture:
    rgb: np.ndarray                       # (h, w, 3) uint8
    eyes: np.ndarray | None               # (2, 2) pixels (x, y): the image's left eye first
    mouth: np.ndarray | None              # (2,) pixels
    face: np.ndarray | None = None        # (n, 2) pixels: the face's outline (the jaw, then back along the brows)
    brows: np.ndarray | None = None       # (n, 2) pixels: the brows' points


def read(png: str | Path, vision: str | Path | None = None) -> Picture:
    """The picture, and the face's eyes and mouth from the vision service's file (`people[0].face.eyes` and `.mouth.center`) when given
    and the face was found."""
    from PIL import Image

    rgb = np.asarray(Image.open(png).convert("RGB"))
    eyes = mouth = face_line = brows = None
    if vision is not None:
        try:
            face = json.loads(Path(vision).read_text())["people"][0]["face"]
        except (KeyError, IndexError, TypeError, ValueError):
            face = {}
        try:
            pair = np.array([face["eyes"]["left"], face["eyes"]["right"]], np.float64)
            eyes = pair[np.argsort(pair[:, 0])]
            mouth = np.asarray(face["mouth"]["center"], np.float64)
        except (KeyError, IndexError, TypeError, ValueError):
            eyes = mouth = None
        try:
            at = {p["name"]: (p["x"], p["y"]) for p in face["landmarks"]}
            line = [at[f"jaw_{i}"] for i in range(17)] + [at[f"left_brow_{i}"] for i in (4, 3, 2, 1, 0)] + [at[f"right_brow_{i}"] for i in (4, 3, 2, 1, 0)]
            face_line = np.asarray(line, np.float64)
            brows = np.asarray([at[f"{s}_brow_{i}"] for s in ("left", "right") for i in range(5)], np.float64)
        except (KeyError, IndexError, TypeError, ValueError, NameError):
            face_line = brows = None
    return Picture(rgb, eyes, mouth, face_line, brows)


def _model(pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The mean and the inverse covariance (floored) of Lab pixels."""
    mean = np.median(pixels, axis=0)
    cov = np.cov(pixels.T) + np.eye(3) * COLOUR_FLOOR ** 2
    return mean, np.linalg.inv(cov)


def _distance(lab: np.ndarray, model: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    d = lab - model[0]
    return np.sqrt(np.maximum(np.einsum("...i,ij,...j->...", d, model[1], d), 0.0))


def matte(pic: Picture) -> np.ndarray:
    """Which pixels are hair (the module docstring): neither the background nor skin by colour, the head's piece. Without the face's
    points, skin is the colour of the picture's lower middle (a neck and a chest)."""
    from scipy import ndimage as ndi

    h, w, _ = pic.rgb.shape
    lab = _lab(pic.rgb)
    b = max(int(BORDER * min(h, w)), 2)
    border = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3), lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    background = _model(border)
    if pic.eyes is not None and pic.mouth is not None:
        gap = float(np.linalg.norm(pic.eyes[1] - pic.eyes[0]))
        mid = 0.5 * (pic.eyes[0] + pic.eyes[1])
        x0, x1 = (mid[0] + np.array([-1, 1]) * CHEEK_SPAN * gap).round().astype(int)
        y0, y1 = (mid[1] + np.array(CHEEK_DOWN) * gap).round().astype(int)
        patch = lab[max(y0, 0):y1, max(x0, 0):x1].reshape(-1, 3)
    else:
        patch = lab[int(0.8 * h):int(0.95 * h), int(0.4 * w):int(0.6 * w)].reshape(-1, 3)
    skin = _model(patch)
    not_background = _distance(lab, background) > BACKGROUND_SIGMA
    hair = not_background & ((_distance(lab, skin) > SKIN_SIGMA) | (lab[..., 0] < DARK_SHARE * skin[0][0]))   # anything far darker than skin is hair
    if pic.face is not None:  # eyes, brows and lips are the face's, never hair (hair over the forehead lies above the brows, outside this outline)
        from PIL import Image, ImageDraw

        inside = Image.new("L", (w, h), 0)
        ImageDraw.Draw(inside).polygon([tuple(p) for p in pic.face], fill=1)
        hair &= ~np.asarray(inside, bool)
    hair = ndi.binary_opening(hair, iterations=OPEN_PX)
    label, count = ndi.label(hair)
    if not count:
        return hair
    sizes = np.bincount(label.ravel())[1:]
    keep = np.flatnonzero(sizes >= PIECE_SHARE * sizes.max()) + 1
    hair = np.isin(label, keep)
    return ndi.binary_fill_holes(hair)


def hair_colour(pic: Picture, mask: np.ndarray) -> np.ndarray:
    """The hair's mean colour in the picture (sRGB 0..1): the mean of the matte's pixels in linear light."""
    c = pic.rgb[mask].astype(np.float64) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).mean(axis=0)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)


def lab_distance(a: np.ndarray, b: np.ndarray) -> float:
    """The CIE76 distance between two sRGB (0..1) colours."""
    la, lb = _lab(np.asarray(a, np.float64) * 255.0), _lab(np.asarray(b, np.float64) * 255.0)
    return float(np.linalg.norm(la - lb))


@dataclass(frozen=True)
class Camera:
    """An upright orthographic front camera: pixel (u, v) of character-frame point (x, y, z) is (u0 + scale x, v0 - scale y)."""
    scale: float            # pixels a metre
    u0: float
    v0: float

    def project(self, P: np.ndarray) -> np.ndarray:
        P = np.asarray(P, np.float64)
        return np.stack([self.u0 + self.scale * P[..., 0], self.v0 - self.scale * P[..., 1]], -1)

    def ground(self, uv: np.ndarray) -> np.ndarray:
        """The character-frame (x, y) a pixel looks at."""
        uv = np.asarray(uv, np.float64)
        return np.stack([(uv[..., 0] - self.u0) / self.scale, (self.v0 - uv[..., 1]) / self.scale], -1)


def from_face(pic: Picture, eyes: np.ndarray, mouth: np.ndarray) -> Camera:
    """The least-squares scale and translation that put the character's eye centres (image-left eye first: the smaller x) and mouth
    centre onto the picture's."""
    P = np.vstack([eyes, mouth[None]])
    uv = np.vstack([pic.eyes, pic.mouth[None]])
    n = len(P)
    A = np.zeros((2 * n, 3))
    A[:n, 0], A[:n, 1] = P[:, 0], 1.0
    A[n:, 0], A[n:, 2] = -P[:, 1], 1.0
    s, u0, v0 = np.linalg.lstsq(A, np.concatenate([uv[:, 0], uv[:, 1]]), rcond=None)[0]
    return Camera(float(s), float(u0), float(v0))


def _disc(mask: np.ndarray, radius: int) -> np.ndarray:
    from scipy import ndimage as ndi

    r = np.arange(-radius, radius + 1)
    ball = (r[:, None] ** 2 + r[None] ** 2) <= radius ** 2
    return ndi.binary_closing(mask, structure=ball)


def splat(points: np.ndarray, camera: Camera, shape: tuple[int, int], close_px: int = 8) -> np.ndarray:
    """The points' front silhouette as a picture mask, closed by `close_px`."""
    uv = np.round(camera.project(points)).astype(int)
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < shape[0])
    mask = np.zeros(shape, bool)
    mask[uv[ok, 1], uv[ok, 0]] = True
    return _disc(mask, close_px)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection over union of two masks."""
    union = float((a | b).sum())
    return float((a & b).sum()) / union if union else 1.0


def from_outline(mask: np.ndarray, points: np.ndarray, start: Camera | None = None) -> Camera:
    """The camera that lays the hair's front silhouette (`points`, the cards' surface in the character frame) over the picture's matte:
    the scale and translation that best overlap them, searched downsampled around the ratio of their sizes (without the face, the
    only evidence there is)."""
    from scipy.optimize import minimize

    h, w = mask.shape
    step = 4
    small = mask[::step, ::step]
    ys, xs = np.nonzero(mask)
    lo, hi = points.min(axis=0), points.max(axis=0)
    ratio = (xs.max() - xs.min()) / max(hi[0] - lo[0], 1e-6)
    if start is None:
        start = Camera(float(ratio), float(0.5 * (xs.min() + xs.max()) - ratio * 0.5 * (lo[0] + hi[0])),
                       float(0.5 * (ys.min() + ys.max()) + ratio * 0.5 * (lo[1] + hi[1])))

    def cost(x: np.ndarray) -> float:
        cam = Camera(x[0], x[1], x[2])
        sil = splat(points, Camera(cam.scale / step, cam.u0 / step, cam.v0 / step), small.shape, close_px=2)
        return 1.0 - iou(sil, small)

    x0 = np.array([start.scale, start.u0, start.v0])
    best = minimize(cost, x0, method="Nelder-Mead", options={"initial_simplex": np.array(
        [x0, x0 * [1 + OUTLINE_SEARCH, 1, 1], x0 + [0, OUTLINE_SHIFT_M * start.scale, 0], x0 + [0, 0, OUTLINE_SHIFT_M * start.scale]]),
        "xatol": 0.2, "fatol": 1e-4, "maxiter": 300})
    return Camera(float(best.x[0]), float(best.x[1]), float(best.x[2]))


class Matte:
    """The matte seen through the camera, sampled in the character frame. `signed(xy)`: the distance in metres from the matte's outline
    at the character-frame points (x, y) (negative inside, positive outside), by the exact distance transform of the picture; a point
    off the picture is outside by its distance to the edge."""

    def __init__(self, mask: np.ndarray, camera: Camera):
        from scipy import ndimage as ndi

        self.mask, self.camera = np.asarray(mask, bool), camera
        self.sd = (ndi.distance_transform_edt(~self.mask) - ndi.distance_transform_edt(self.mask)) / camera.scale
        self.sd = self.sd.astype(np.float32)

    def signed(self, xy: np.ndarray) -> np.ndarray:
        from scipy.ndimage import map_coordinates

        h, w = self.mask.shape
        uv = self.camera.project(np.asarray(xy, np.float64))
        clipped = np.stack([np.clip(uv[:, 0], 0, w - 1), np.clip(uv[:, 1], 0, h - 1)], -1)
        d = map_coordinates(self.sd, [clipped[:, 1], clipped[:, 0]], order=1, mode="nearest").astype(np.float64)
        return d + np.linalg.norm(uv - clipped, axis=1) / self.camera.scale

    def inside(self, xy: np.ndarray) -> np.ndarray:
        return self.signed(xy) <= 0.0
