"""Paint: colour from the drawn views onto the solved skin's UVs, on the CPU (docs/grow.md, Paint).

`bake(...)` is the whole stage as a pure function; `anatomy/ops/grow_paint.py` reads the files and writes the results.

1. Texels: the carrier's UV triangles rasterised at size × size; every covered texel knows its face and barycentrics, so its
   point, smooth normal and trust on the skin.
2. Per view (paint_views: the exact camera composed into the character frame, the matte, the 2D alignment, landmarks.json's
   when it has one for the view, its head alignment on the head): the skin's and the mold's depth from the camera by ray
   casting (Open3D); a texel is seen when it faces the camera, lies on the skin's first hit (within DEPTH_TOL_M plus two pixel
   footprints), no mold surface stands more than MOLD_SLACK_M (plus DEPTH_TOL_M and one footprint) in front of it, the hair
   solid (hair.glb and the mold's hair faces) does not stand in front of it at all, and its picture pixel is inside the matte
   and not hair (paint_views.hair_matte: hair-coloured pieces touching where the hair solid stands in front of the skin; a
   brow or a lash line is a piece of its own and stays, and the brows' zone, BROW_ZONE_M about their lines carried onto the
   skin's front surface, `brow_lines`, is never taken as hair) nor inside an opening (`openings_view`, `openings_portrait`:
   an eye's white and iris, the dark between the lips are not skin). Its weight is facing² × trust × the distance from the nearest
   silhouette or matte edge (ramping over EDGE_PX) and occlusion step × the view's sharpness. Texels whose trust is below
   TRUST_LOW (hands, toes, scalp under hair, by the skin's own trust, closed by one ring so a lone untrusted vertex makes no
   hole; not the face and the brows' zone, which are placed on the pictures' own points), the regions in CONTINUED and the
   inner parts are never projected. The view's light is divided out at `delight` strength (`unlight`, against the lit skin:
   an albedo is the colour under full light). A portrait, when its fitted camera is good, is not one of the views: it is the
   face's truth, carried onto the face's texels after the views are blended (paint_face, step 7).
3. Matching: a gain per view and channel, by robust least squares over texels two views both see, the mean gain held at 1,
   so the views agree before they are blended (ΔE between views is reported before and after).
4. Blend in three bands (`blend_bands`): the views' low frequencies averaged over a few rings of the mesh, so one view's
   level gives way to another's over centimetres, the middle band over a ring or two, and the finest detail taken from the
   view that sees a texel best (weights raised to BLEND_POWER: no ghosting; a view's smoothed say never above its own there,
   so a sharp view does not claim skin it sees at a slant); a sample much brighter than the views' weighted median there (a
   highlight) or much darker (a cast shadow, or a view's drawn eye landing beside the skin's) gives way.
5. Fill: per-vertex colour from the painted texels, then a harmonic solve over the mesh's own edges for every vertex the views
   did not reach (so colour flows across UV seams and from the forearm into the hand, from the brow and nape onto the scalp,
   from the skin around a patch of skin the hair hid); a texel's colour is the painted colour by its confidence, the filled
   field for the rest. A part of the mesh no painted vertex reaches takes `tone`. The skin's cavities take a dark warm tone of
   the skin's own colour (`cavity_colour`): the mouth's bag darkening from the lips' seam inward over MOUTH_RINGS rings, the
   nostrils' insides by how closed they are (`openness`). The eyeballs and the tongue take plain colours (INNER) and are kept
   out of the fill. The carrier has no teeth or gums.
6. Gutter: every texel outside the charts copies the nearest chart texel, so mip-maps and filtering do not bleed background.
7. The lids: what the openings hid (the part a blink closes over the eye) is filled from the lid's skin, not from the liner at the
   rim; the lash line is drawn on the rim in the liner colour and thickness the portrait's openings show (paint_eyes.measure_liner),
   and the lid past LASH_BAND_M of the rim is skin (`_lids`).
7b. The face (paint_face): where the portrait fits, its pixels colour the face's texels through the fitted camera and a warp
   through dense pairs (each eye's opening against the lid rim, the lips' seam and outlines, the nose, the chin, the jaw, each brow
   over its eye at the portrait's own offset), at the texels' full resolution; the liner and lashes land on the lid just outside the
   rim, a lid texel the drawing's opening covers takes the liner, the share falls off at the face's outline (by distance inside it, the
   hair's soft edge, the facing) so the views' colour and the portrait's detail meet without an edge.
   Where no view saw a texel its detail ramps in over EDGE_FADE_PX from the nearest such texel, and where the views that did see it
   all see it poorly the detail is theirs by that share: the hair's silhouette leaves no line.

Measured (paint.metrics.json): the albedo's skin level against the pictures' skin, the colour step across view-owner
boundaries and across UV seams, the share of skin texels hair-coloured, the lips' colour against the portrait's lips and the
portrait's residual per group of points, and what a person sees of the finished albedo (`measure_albedo`: the share of skin on a
hard line, the share of the closing lid darker than skin). Colour agreement and seams are measured in CIELAB (ΔE76) from sRGB.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np
import scipy.sparse as sp
from scipy import ndimage
from scipy.sparse.linalg import spsolve

from anatomy.gpu import camera as cam
from anatomy.grow import paint_views as pv

SIZE = 4096
DELIGHT = 0.6              # how much of each view's light is divided out by default
LIGHT_REF = 0.9            # the lit skin: this weighted quantile of a view's fitted shading is full light
PORTRAIT_FULL = 0.5        # the portrait's weight (facing² × its ramps) from which it decides a texel alone: 45° from it
FEATURE_FULL = 0.1         # on the eyes, brows and lips: from about 70° from it
FACE_SOFTEN = 3            # rings over which the face region's weight fades out on the skin
FACE_REGIONS = ("face", "lips", "eye_l", "eye_r")  # the front of the head: brows, lids, nose, cheeks, mouth, chin
HEAD_SOFTEN = 4            # rings over which a view's head alignment hands over to its body's
HAIR_CLEAR_M = 0.006       # hair this close to the skin is the hair's closing surface or its rim at the hairline
HAIR_FRONT_M = 0.006       # the hair solid this far in front of the skin is what a picture shows there (nearer: its closing
                           # surface or its rim, which the pictures' hair matte decides)
HAIR_TOUCH_M = 0.005       # a hair-coloured piece of a picture this close to where the hair solid shows is hair
HAIR_RING_PX = 12.0        # (per 1024 px) the skin's colour is read in a ring this far and four times farther out from the hair
HAIR_CONTRAST = 10.0       # ΔE: hair and skin closer than this cannot be told apart by colour (the solid alone decides)
HAIR_FILTER_DE = 30.0      # ΔE: hair and skin at least this far apart before a hair sample is judged by its colour
HAIR_NEAR_M = 0.05         # the skin within this of the hair solid is where the hair's colour is looked for
HAIR_TONE = "#3b2a20"      # dark brown: the hair's colour without views
FACING_MIN = 0.12
DEPTH_TOL_M = 0.004
MOLD_SLACK_M = 0.01
EDGE_PX = 20.0             # (per 1024 px) a view's weight ramps up over this from its silhouette: a drawing's rim (rim light,
                           # the edge's antialiasing, the sculpt's misfit) says little about the skin's colour
OCCLUSION_JUMP_M = 0.02
TRUST_LOW, TRUST_FULL = 0.3, 0.7
WEIGHT_MIN = 0.02
CONFIDENT = 0.25           # a texel's painted colour is fully trusted from this weight up
BLEND_POWER = 6.0
LOW_POWER = 2.0            # the low band's weights: wide, so no view's level ends at an edge
LOW_PASSES = 32            # rings of normalised convolution that make the low band (about 5 rings' spread)
MID_POWER = 4.0            # the middle band's weights
MID_CAP_PASSES = 2         # rings over which a view's own say, the cap on its middle band, falls off
MID_PASSES = 3             # rings of normalised convolution that make the middle band
EDGE_FADE_PX = 30.0        # (per 4096 px) the detail ramps in over this distance in the UV layout from the nearest texel no view saw
DETAIL_EDGE = (0.5, 0.9)   # the detail fades in as the seen share of a vertex's neighbourhood goes from the first to the second
HAIR_EDGE_PX = 8.0         # (per 1024 px) the hair's ramp from a silhouette: strands are thin, its colour even
HAIR_BLEND_POWER = 2.0     # hair has no features to ghost: its vertices average the views, so no one view's tint makes a patch
GAIN_RANGE = (0.7, 1.4)
MATCH_PRIOR = 0.05         # how strongly gains are held to 1 against the overlap residuals
MATCH_SAMPLES = 400_000
MATCH_ROUNDS = 4           # reweighting rounds of the robust fit
HUBER = 0.03               # residuals (0..1 per channel) beyond this count linearly
GAUGE = 10.0               # how hard the mean gain is held at 1
UNLIGHT_RANGE = (0.4, 1.25)  # the most a view's light may be divided out by (measured against the lit skin: it lifts)
UNLIGHT_SAMPLES = 200_000  # samples the shading is fitted to (a deterministic subsample)
SPECULAR_TOL = 0.08        # a sample this much brighter than the views' mean at its texel is still diffuse
SPECULAR_SCALE = 0.06      # beyond it, its weight falls by e for every further this much
SHADOW_TOL = 0.2           # a sample this much darker than the views' mean at its texel is still lit (beyond: a cast shadow)
SHADOW_SCALE = 0.1         # beyond it, its weight falls by e for every further this much
VERTEX_KNOWN = 0.5         # share of a vertex's texel mass the views must cover for it to be a fill source
SEAM_SAMPLES = 5
OWNER_PATCH = 3            # texels square averaged on each side of a view-owner boundary
OWNER_REACH_M = 0.01       # two texels farther apart than this on the skin are not neighbours (two UV charts)
LEVEL_SAMPLES = 50_000     # each view's samples kept to measure the pictures' skin level
CONTINUED = ("fingers_l", "fingers_r", "toes_l", "toes_r")
INNER = {"eyeball_l": "#eeeae4", "eyeball_r": "#eeeae4", "tongue": "#b5525a"}
CAVITY_LEVEL = 0.2         # a cavity's colour: the skin's at this share of its light (linear)
CAVITY_TINT = (1.0, 0.7, 0.65)  # and warmed so
MOUTH_RINGS = 3            # the mouth's bag darkens over this many rings in from the lips' seam
NOSTRIL_REACH_M = 0.025    # the nostrils' insides are looked for this far from the nostrils' points
OPEN_REACH_M = 0.03        # a ray meeting the skin within this distance is closed in
OPEN_RAYS = 48
OPEN_FULL, OPEN_DEEP = 0.65, 0.25  # openness from which a vertex is open skin, and below which it is the cavity's colour
BROW_ZONE_M = 0.015        # the brows' zone about their lines on the skin (hair-coloured on purpose)
BROW_LINE_STEPS = 4        # points per segment of a brow's line
EYE_GROW_PX = 1.0          # (per 1024 px) a picture's eye and mouth openings are grown by this over their antialiased rim
TONE_SIGMA_M = 0.02        # the portrait's gain field toward the views' level: a Gaussian this wide (broader than an eye or a
                           # mouth, narrower than the face, so the portrait's light across the face goes and its features stay)
TONE_GAIN_RANGE = (0.5, 2.0)
STEP_MIN_SIZE = 2048       # the layout is measured for steps from this size: a smaller one has texels so wide that its gradients are steps
STEP_WIDTH = 4             # texels on each side of a texel whose step is measured (the means average pores and the pictures' noise away)
STEP_DE = 2.5              # ΔE between the means on its two sides from which it is a step (a line: smooth skin is far under it)
LASH_MIN_M = 0.0006        # the lash line is at least this thick: a thinner one is aliased away on the texels
LASH_EDGE_M = 0.0004       # and its edge is softened over this width
LOWER_LASH_SHARE = 0.4     # the lower lid's lash line against the upper's
RIM_SAMPLES = 8            # points along each edge of a lid's rim when a texel's distance to the rim is measured
FACE_REACH_M = 0.12         # the portrait's texels are looked for this far from the nose's tip,
FACE_DEPTH_M = 0.1          # and this far behind it
LASH_BAND_M = 0.003        # the lash line and liner may be dark this near the lid rim; the lid beyond it is skin: it is what closes
                           # over the eye (a blink carries the lid's whole width down), so a liner baked there reads as dirt
LASH_RAMP_M = 0.0015       # and the dark gives way to the skin over this width past the band
LINER_LEVEL = 0.65         # a lid vertex darker than this share of the face's skin light is liner (not a fill source)


@dataclass
class Texels:
    size: int
    index: np.ndarray          # (n,) flat texel index row * size + column, ascending
    face: np.ndarray           # (n,) int32
    bary: np.ndarray           # (n, 3) float32


@dataclass
class ViewResult:
    id: str
    index: np.ndarray          # (m,) positions into the texel arrays (ascending)
    colour: np.ndarray         # (m, 3) float32 sRGB 0..1
    weight: np.ndarray         # (m,) float32
    alignment: dict[str, float]
    matte: str
    sharpness: float
    seen: int
    shading: float = 0.0       # the share of light divided out (mean |1 - factor|, %)
    gain: np.ndarray = field(default_factory=lambda: np.ones(3))
    hair_dropped: int = 0      # samples left out because hair stands in front of the skin
    raw: tuple[np.ndarray, np.ndarray] | None = None  # a subsample of (colours before the light is divided out, weights)


@dataclass
class View:
    """A drawn view ready to bake: its spec, picture (H, W, 3) 0..1 and optional alpha."""
    spec: pv.ViewSpec
    rgb: np.ndarray
    alpha: np.ndarray | None


Progress = Callable[[str, float, float], None]


# ---------------------------------------------------------------- colour

def hex_rgb(value: str) -> np.ndarray:
    text = str(value).strip()
    if len(text) != 7 or text[0] != "#":
        raise ValueError(f"{value!r} is not a #rrggbb colour.")
    try:
        return np.array([int(text[k:k + 2], 16) for k in (1, 3, 5)], np.float64) / 255.0
    except ValueError as error:
        raise ValueError(f"{value!r} is not a #rrggbb colour.") from error


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """(..., 3) sRGB 0..1 to CIELAB (D65)."""
    lin = srgb_to_linear(rgb)
    m = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
    xyz = lin @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def luminance(rgb: np.ndarray) -> np.ndarray:
    """Relative luminance (linear light, 0..1) of sRGB 0..1 colours (..., 3)."""
    return srgb_to_linear(rgb) @ np.array([0.2126, 0.7152, 0.0722])


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(rgb, np.float64), 0, 1)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(lin, np.float64), 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def delta_e(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.norm(srgb_to_lab(a) - srgb_to_lab(b), axis=-1)


# ---------------------------------------------------------------- texels

def uv_pixels(uvs: np.ndarray, size: int) -> np.ndarray:
    """The carrier's UVs (v up, as trimesh and meshio take them; glTF's flipped v is written on export) to continuous texel
    coordinates (column, row) of the image, row 0 at the top (v = 1)."""
    uv = np.asarray(uvs, np.float64)
    return np.stack([uv[..., 0] * size, (1.0 - uv[..., 1]) * size], axis=-1)


def rasterise_uv(uvs: np.ndarray, face_uvs: np.ndarray, size: int) -> Texels:
    """Every texel whose centre lies in a UV triangle, with its face and barycentrics (a later face wins an overlap)."""
    px = uv_pixels(uvs, size)[np.asarray(face_uvs, np.int64)]          # (F, 3, 2)
    lo = np.floor(px.min(axis=1) - 0.5).astype(np.int64)
    hi = np.ceil(px.max(axis=1) - 0.5).astype(np.int64)
    lo = np.clip(lo, 0, size - 1)
    hi = np.clip(hi, 0, size - 1)
    ext = np.maximum(hi - lo + 1, 0).max(axis=1)
    a, b, c = px[:, 0], px[:, 1], px[:, 2]
    den = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    usable = np.flatnonzero((np.abs(den) > 1e-12) & (hi >= lo).all(axis=1))
    order = usable[np.argsort(ext[usable], kind="stable")]
    out_index, out_face, out_bary = [], [], []
    i = 0
    while i < len(order):
        e = int(ext[order[i]])
        j = i + 1
        while j < len(order) and (j - i + 1) * int(ext[order[j]]) ** 2 <= 4_000_000:
            j += 1
        sel = order[i:j]
        i = j
        e = int(ext[sel].max())
        g = np.arange(e)
        x = lo[sel, 0][:, None, None] + g[None, None, :]
        y = lo[sel, 1][:, None, None] + g[None, :, None]
        cx, cy = x + 0.5, y + 0.5
        A, B, C, D = a[sel], b[sel], c[sel], den[sel][:, None, None]
        l0 = ((B[:, 1] - C[:, 1])[:, None, None] * (cx - C[:, 0][:, None, None])
              + (C[:, 0] - B[:, 0])[:, None, None] * (cy - C[:, 1][:, None, None])) / D
        l1 = ((C[:, 1] - A[:, 1])[:, None, None] * (cx - C[:, 0][:, None, None])
              + (A[:, 0] - C[:, 0])[:, None, None] * (cy - C[:, 1][:, None, None])) / D
        l2 = 1.0 - l0 - l1
        ok = (l0 >= -1e-7) & (l1 >= -1e-7) & (l2 >= -1e-7) & (x <= hi[sel, 0][:, None, None]) & (y <= hi[sel, 1][:, None, None])
        xs, ys = np.broadcast_to(x, ok.shape)[ok], np.broadcast_to(y, ok.shape)[ok]
        out_index.append(ys * size + xs)
        out_face.append(np.broadcast_to(sel[:, None, None], ok.shape)[ok])
        out_bary.append(np.stack([l0[ok], l1[ok], l2[ok]], axis=1))
    if not out_index:
        return Texels(size, np.zeros(0, np.int64), np.zeros(0, np.int32), np.zeros((0, 3), np.float32))
    index = np.concatenate(out_index)
    face = np.concatenate(out_face).astype(np.int32)
    bary = np.clip(np.concatenate(out_bary), 0, 1).astype(np.float32)
    # one entry per texel: the last face written wins (stable order), as a painter's rasteriser would
    rev = np.arange(len(index))[::-1]
    _, first = np.unique(index[rev], return_index=True)
    keep = np.sort(rev[first])
    order = np.argsort(index[keep], kind="stable")
    keep = keep[order]
    return Texels(size, index[keep], face[keep], bary[keep])


def vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v = np.asarray(vertices, np.float64)
    f = np.asarray(faces, np.int64)
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    out = np.zeros_like(v)
    for k in range(3):
        np.add.at(out, f[:, k], n)
    length = np.linalg.norm(out, axis=1, keepdims=True)
    return np.divide(out, length, out=np.zeros_like(out), where=length > 0)


def interpolate(texels: Texels, faces: np.ndarray, values: np.ndarray, chunk: int = 2_000_000) -> np.ndarray:
    """Per-vertex values (N, k) at the texels (n, k) float32."""
    values = np.asarray(values)
    flat = values.reshape(len(values), -1)
    out = np.empty((len(texels.index), flat.shape[1]), np.float32)
    f = np.asarray(faces, np.int64)
    for s in range(0, len(texels.index), chunk):
        tri = f[texels.face[s:s + chunk]]
        b = texels.bary[s:s + chunk]
        out[s:s + chunk] = (flat[tri[:, 0]] * b[:, 0:1] + flat[tri[:, 1]] * b[:, 1:2] + flat[tri[:, 2]] * b[:, 2:3])
    return out


# ---------------------------------------------------------------- one view

def make_scene(vertices: np.ndarray, faces: np.ndarray):
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(vertices, np.float32)),
                        o3d.core.Tensor(np.ascontiguousarray(faces, np.uint32)))
    return scene


def edge_distance(mask: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """(H, W) distance in px to the nearest silhouette edge or occlusion step (a depth jump of OCCLUSION_JUMP_M)."""
    sil, jump = edge_distances(mask, depth)
    return np.minimum(sil, jump)


def edge_distances(mask: np.ndarray, depth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(H, W) distances in px to the nearest silhouette edge and to the nearest occlusion step (a depth jump of
    OCCLUSION_JUMP_M inside the silhouette: a lid over the eye, the lips over the mouth, an arm over the chest)."""
    edges = mask & ~ndimage.binary_erosion(mask, border_value=0)
    d = np.where(np.isfinite(depth), depth, 1e9)
    jump = np.zeros_like(mask)
    dx = np.abs(np.diff(d, axis=1)) > OCCLUSION_JUMP_M
    dy = np.abs(np.diff(d, axis=0)) > OCCLUSION_JUMP_M
    jump[:, :-1] |= dx
    jump[:, 1:] |= dx
    jump[:-1] |= dy
    jump[1:] |= dy
    jump &= mask & ~edges
    far = np.full(mask.shape, 1e9, np.float32)
    sil = ndimage.distance_transform_edt(~edges).astype(np.float32) if edges.any() else far
    return sil, (ndimage.distance_transform_edt(~jump).astype(np.float32) if jump.any() else far)


def sample_view(view: View, camera: dict[str, Any], alignment: dict[str, float], fg: np.ndarray, matte_kind: str,
                skin_depth: np.ndarray, mold_depth: np.ndarray | None, positions: np.ndarray, normals: np.ndarray,
                weights: np.ndarray, sharp: float, delight: float = 0.0, view_id: str | None = None,
                edge_px: float | None = None, *, head: dict[str, float] | None = None, head_weight: np.ndarray | None = None,
                warp: Callable[[np.ndarray], np.ndarray] | None = None, hair_depth: np.ndarray | None = None,
                hair_mask: np.ndarray | None = None, hair_keep: np.ndarray | None = None,
                jump_px: float | None = None) -> ViewResult:
    """What one view says about the points (texels or vertices): (positions into the arrays, colour, weight) of those it sees,
    the colours with the view's light divided out at `delight` strength (`unlight`).

    Where a point is read in the picture: the camera's pixel moved by the view's `alignment`, by its `head` alignment where
    `head_weight` (per point, 0..1) says it is on the head (the two blended), then by `warp` (the portrait's). A point is not
    seen where the hair stands in front of it (`hair_depth`: the hair solid's depth from the camera) or where its picture pixel
    shows hair (`hair_mask`, paint_views.hair_matte), unless `hair_keep` (per point) marks it as the brows' or the eyes'
    (drawn dark on purpose: the matte never takes them). Its weight ramps up over `edge_px` from the silhouette and the picture's
    matte (at most half the part's own half-width there), and over `jump_px` (default `edge_px`) from an occlusion step inside
    the silhouette."""
    w, h = int(camera["width"]), int(camera["height"])
    world = cam.to_world(camera)
    eye = world[:3, 3]
    f = cam.focal_px(camera)
    sil_edges, jump_edges = edge_distances(np.isfinite(skin_depth), skin_depth)
    pic_edges = ndimage.distance_transform_edt(fg).astype(np.float32)   # inside the matte: distance to its edge
    ramp = EDGE_PX * w / 1024.0 if edge_px is None else edge_px
    jump_ramp = ramp if jump_px is None else jump_px
    # the ramp is at most half the part's own half-width there, so a thin wrist or finger is not all rim
    half_width = ndimage.maximum_filter(np.where(np.isfinite(skin_depth), sil_edges, 0.0), size=int(2 * ramp) + 1)
    ramp_map = np.clip(0.5 * half_width, 2.0, max(ramp, 2.0)).astype(np.float32)
    out_index, out_colour, out_weight, out_normal = [], [], [], []
    dropped = 0
    chunk = 1_500_000
    for s in range(0, len(positions), chunk):
        p = positions[s:s + chunk].astype(np.float64)
        n = normals[s:s + chunk].astype(np.float64)
        candidates = np.flatnonzero(weights[s:s + chunk] > 0)
        if not len(candidates):
            continue
        p, n = p[candidates], n[candidates]
        to_eye = eye - p
        dist = np.linalg.norm(to_eye, axis=1)
        facing = np.einsum("ij,ij->i", n, to_eye) / np.maximum(dist, 1e-12)
        ok = facing > FACING_MIN
        pix, z = cam.project(camera, p)
        ok &= (z > 0) & (pix[:, 0] >= 0) & (pix[:, 0] < w) & (pix[:, 1] >= 0) & (pix[:, 1] < h)
        idx = np.flatnonzero(ok)
        pix, z, facing = pix[idx], z[idx], facing[idx]
        col = np.clip(pix[:, 0].astype(np.int64), 0, w - 1)
        row = np.clip(pix[:, 1].astype(np.int64), 0, h - 1)
        footprint = z / f
        tol = DEPTH_TOL_M + 2.0 * footprint / np.maximum(facing, 0.3)
        vis = z <= skin_depth[row, col] + tol
        if mold_depth is not None:
            # the mold's own depth varies across a pixel like the skin's, but only one footprint is allowed: a looser test
            # lets hair a couple of centimetres off the scalp count as skin seen at a slant
            vis &= z <= mold_depth[row, col] + MOLD_SLACK_M + DEPTH_TOL_M + footprint / np.maximum(facing, 0.5)
        q = pv.apply_alignment(pix, alignment, w, h)
        if head is not None and head_weight is not None:
            hw = head_weight[s:s + chunk][candidates[idx]].astype(np.float64)[:, None]
            q = q * (1.0 - hw) + pv.apply_alignment(pix, head, w, h) * hw
        if warp is not None:
            q = warp(q)
        inside = (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
        vis &= inside
        qc = np.clip(q[:, 0].astype(np.int64), 0, w - 1)
        qr = np.clip(q[:, 1].astype(np.int64), 0, h - 1)
        vis &= fg[qr, qc]
        if hair_depth is not None or hair_mask is not None:
            hairy = np.zeros(len(vis), bool)
            if hair_depth is not None:
                # the hair solid is met first along the ray: whatever the picture shows there is hair
                hairy |= hair_depth[row, col] < z - np.maximum(tol, HAIR_FRONT_M)
            if hair_mask is not None:
                matted = hair_mask[qr, qc]
                if hair_keep is not None:
                    matted &= ~hair_keep[s:s + chunk][candidates[idx]]
                hairy |= matted
            dropped += int((vis & hairy).sum())
            vis &= ~hairy
        keep = np.flatnonzero(vis)
        if not len(keep):
            continue
        edge = np.minimum(sil_edges[row[keep], col[keep]], pic_edges[qr[keep], qc[keep]])
        edge_w = np.clip((edge - 1.0) / ramp_map[row[keep], col[keep]], 0.0, 1.0) * np.clip((jump_edges[row[keep], col[keep]] - 1.0) / jump_ramp, 0.0, 1.0)
        wt = facing[keep] ** 2 * edge_w * weights[s:s + chunk][candidates[idx[keep]]] * sharp
        good = wt > 0
        keep = keep[good]
        out_index.append((s + candidates[idx[keep]]).astype(np.int64))
        out_colour.append(pv.bilinear(view.rgb, q[keep]).astype(np.float32))
        out_weight.append(wt[good].astype(np.float32))
        out_normal.append(n[idx[keep]].astype(np.float32))
    index = np.concatenate(out_index) if out_index else np.zeros(0, np.int64)
    colour = np.concatenate(out_colour) if out_colour else np.zeros((0, 3), np.float32)
    weight = np.concatenate(out_weight) if out_weight else np.zeros(0, np.float32)
    normal = np.concatenate(out_normal) if out_normal else np.zeros((0, 3), np.float32)
    raw = colour
    colour, removed = unlight(colour, normal, weight, delight)
    result = ViewResult(view_id or view.spec.id, index, colour, weight, alignment, matte_kind, sharp, int(len(index)), removed)
    result.hair_dropped = dropped
    if len(raw):
        pick = np.random.default_rng(0).choice(len(raw), size=min(LEVEL_SAMPLES, len(raw)), replace=False)
        result.raw = (raw[pick], weight[pick])
    return result


def sh_basis(n: np.ndarray) -> np.ndarray:
    """(m, 9) the real second-order spherical harmonics of unit normals (constant factors dropped: they only scale the fit)."""
    x, y, z = n[:, 0], n[:, 1], n[:, 2]
    return np.stack([np.ones_like(x), y, z, x, x * y, y * z, 3 * z * z - 1, x * z, x * x - y * y], axis=1)


def weighted_quantile(values: np.ndarray, weights: np.ndarray, share: float) -> float:
    order = np.argsort(values)
    cum = np.cumsum(np.asarray(weights, np.float64)[order])
    if not len(cum) or cum[-1] <= 0:
        return float("nan")
    return float(values[order[min(int(np.searchsorted(cum, share * cum[-1])), len(order) - 1)]])


def unlight(colour: np.ndarray, normal: np.ndarray, weight: np.ndarray, strength: float) -> tuple[np.ndarray, float]:
    """The view's light divided out of its samples: a second-order spherical-harmonic shading S(n) of the normal, fitted to the
    samples' luminance (linear light) by robust weighted least squares (the view's light is fixed in the world, so the normal
    alone explains it; the skin's albedo is near uniform, and what it is not, lips, nipples, brows, liner, a highlight's edge, is
    too small and too unlike a function of the normal to be fitted).

    An albedo is the colour under full light, so the shading is measured against the lit skin: S_lit, the samples' weighted
    LIGHT_REF quantile of S. Each colour is divided by (S(n) / S_lit)^strength in linear light, then scaled so the samples'
    median luminance is what it is at full strength (`strength` sets how much of the light's variation goes, never how dim the
    skin stays), the factor kept within UNLIGHT_RANGE, so hue and fine detail stay. Returns (colours, mean |1 - factor| %)."""
    if strength <= 0 or len(colour) < 200:
        return colour, 0.0
    lin = srgb_to_linear(colour)
    lum = lin @ np.array([0.2126, 0.7152, 0.0722])
    n = np.asarray(normal, np.float64)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    B = sh_basis(n)
    w = np.asarray(weight, np.float64)
    # the fit has nine unknowns: a deterministic subsample of the samples sets them as well as all of them
    fit_rows = np.arange(len(lum)) if len(lum) <= UNLIGHT_SAMPLES else \
        np.sort(np.random.default_rng(0).choice(len(lum), UNLIGHT_SAMPLES, replace=False))
    Bf, lf, wf = B[fit_rows], lum[fit_rows], w[fit_rows]
    robust = np.ones(len(lf))
    for _ in range(4):
        sw = np.sqrt(wf * robust)
        coef = np.linalg.lstsq(Bf * sw[:, None], lf * sw, rcond=None)[0]
        res = np.abs(lf - Bf @ coef) / max(float(np.median(lf)), 1e-4)
        robust = np.where(res <= 0.1, 1.0, 0.1 / np.maximum(res, 1e-12))
    shade = np.maximum(B @ coef, 1e-4)
    lit = weighted_quantile(shade, w, LIGHT_REF)
    full = np.clip(shade / max(lit, 1e-4), *UNLIGHT_RANGE)
    factor = full ** strength
    # the level is full light's whatever the strength: a partial strength keeps part of the light's variation, not its dimness
    level = weighted_quantile(lum / full, w, 0.5) / max(weighted_quantile(lum / factor, w, 0.5), 1e-6)
    factor = np.clip(factor / np.clip(level, *UNLIGHT_RANGE), *UNLIGHT_RANGE)
    out = linear_to_srgb(lin / factor[:, None]).astype(np.float32)
    return out, float(100.0 * np.average(np.abs(1.0 - factor), weights=w))


# ---------------------------------------------------------------- matching and blending

def _lookup(result: ViewResult, sample: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For sorted sample positions: (mask of samples the view sees, their row in the view's arrays)."""
    pos = np.searchsorted(result.index, sample)
    pos = np.minimum(pos, max(len(result.index) - 1, 0))
    hit = (len(result.index) > 0) & (result.index[pos] == sample) if len(result.index) else np.zeros(len(sample), bool)
    return hit, pos


def match(results: Sequence[ViewResult], count: int, seed: int = 0) -> dict[str, float]:
    """Sets each view's gain per channel by least squares over shared texels; returns ΔE between views before and after (mean
    over pairs of confident overlapping samples) and the number of pairs.

    A gain only, no offset: skin covers a narrow band of values, where a gain and an offset trade against each other freely, and
    an offset fitted there lifts every dark colour of the view (black hair turned grey). The fit is robust (Huber by
    reweighting: a texel two views disagree about for a reason, an edge or a highlight, does not drag every gain) and the mean
    gain is held at 1 (the overlaps say nothing about a common scale)."""
    stats = {"before": float("nan"), "after": float("nan"), "pairs": 0}
    if len(results) < 2 or count == 0:
        return stats
    rng = np.random.default_rng(seed)
    sample = np.sort(rng.choice(count, size=min(MATCH_SAMPLES, count), replace=False))
    looks = [_lookup(r, sample) for r in results]
    rows_i, rows_j, ci, cj, wt = [], [], [], [], []
    for a in range(len(results)):
        for b in range(a + 1, len(results)):
            both = np.flatnonzero(looks[a][0] & looks[b][0])
            if len(both) < 50:
                continue
            pa, pb = looks[a][1][both], looks[b][1][both]
            wa, wb = results[a].weight[pa], results[b].weight[pb]
            confident = (wa > 0.2 * wa.max()) & (wb > 0.2 * wb.max())
            if confident.sum() < 50:
                continue
            rows_i.append(np.full(int(confident.sum()), a))
            rows_j.append(np.full(int(confident.sum()), b))
            ci.append(results[a].colour[pa[confident]].astype(np.float64))
            cj.append(results[b].colour[pb[confident]].astype(np.float64))
            wt.append(np.sqrt(wa[confident] * wb[confident]).astype(np.float64))
    if not ci:
        return stats
    I, J = np.concatenate(rows_i), np.concatenate(rows_j)
    Ca, Cb, W = np.concatenate(ci), np.concatenate(cj), np.concatenate(wt)
    stats["before"] = float(np.average(delta_e(Ca, Cb), weights=W))
    stats["pairs"] = int(len(I))
    V = len(results)
    n = len(I)
    prior = MATCH_PRIOR * np.sqrt(n / V)
    rows = np.arange(n)
    for k in range(3):
        robust = np.ones(n)
        for _ in range(MATCH_ROUNDS):
            sw = np.sqrt(W / W.mean() * robust)
            A = sp.coo_matrix((np.concatenate([Ca[:, k] * sw, -Cb[:, k] * sw]), (np.r_[rows, rows], np.r_[I, J])),
                              shape=(n, V)).tocsr()
            gauge = np.full((1, V), GAUGE * np.sqrt(n))
            M = (A.T @ A).toarray() + prior ** 2 * np.eye(V) + gauge.T @ gauge
            rhs = prior ** 2 * np.ones(V) + gauge[0] * GAUGE * np.sqrt(n) * V
            x = np.linalg.solve(M, rhs)
            residual = np.abs(Ca[:, k] * x[I] - Cb[:, k] * x[J])
            robust = np.where(residual <= HUBER, 1.0, HUBER / np.maximum(residual, 1e-12))
        for v, r in enumerate(results):
            r.gain[k] = float(np.clip(x[v], *GAIN_RANGE))
    g = np.array([r.gain for r in results])
    stats["after"] = float(np.average(delta_e(np.clip(Ca * g[I], 0, 1), np.clip(Cb * g[J], 0, 1)), weights=W))
    return stats


def _corrected(results: Sequence[ViewResult], count: int, anchor: int | None = None) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Each view's gain-corrected colours and its light factor per sample, against the texel's weighted median luminance over
    the views (a median, so one view whose drawing puts something else there, an eye drawn beside the skin's or a shadow, is
    the one that gives way, never the others): a sample brighter by more than SPECULAR_TOL is a highlight (light only ever adds
    to a highlight, and it moves between views while the skin's colour stays): its weight falls off by
    exp(-excess / SPECULAR_SCALE); one darker by more than SHADOW_TOL lies in a cast shadow (a hair's, an arm's: the
    spherical-harmonic light cannot know it) or shows what is not there, and gives way so, by SHADOW_SCALE.

    `anchor`: results[anchor] is the close-up placed feature by feature (the portrait): it is left out of the median, and where
    it sees a texel the reference is the lighter of the views' median and its own luminance, so a view's drawn eye or brow
    landing beside the skin's, darker than what the portrait shows there, gives way however many views draw it so."""
    corrected = [np.clip(r.colour * r.gain[None].astype(np.float32), 0, 1) for r in results]
    lums = [luminance(c).astype(np.float32) for c in corrected]
    reference = np.zeros(count, np.float32)
    chunk = 1_000_000
    for a in range(0, count, chunk):
        b = min(a + chunk, count)
        L = np.full((b - a, len(results)), np.inf, np.float32)
        W = np.zeros((b - a, len(results)), np.float32)
        for k, r in enumerate(results):
            if k == anchor:
                continue
            lo, hi = np.searchsorted(r.index, [a, b])
            L[r.index[lo:hi] - a, k] = lums[k][lo:hi]
            W[r.index[lo:hi] - a, k] = r.weight[lo:hi]
        order = np.argsort(L, axis=1)
        L = np.take_along_axis(L, order, axis=1)
        cum = np.cumsum(np.take_along_axis(W, order, axis=1), axis=1)
        pick = np.minimum((cum < 0.5 * cum[:, -1:]).sum(axis=1), len(results) - 1)
        median = L[np.arange(b - a), pick]
        reference[a:b] = np.where(cum[:, -1] > 0, median, 0.0)
    if anchor is not None and len(results[anchor].index):
        r = results[anchor]
        reference[r.index] = np.maximum(reference[r.index], lums[anchor])
    factors = []
    for r, lum in zip(results, lums):
        ratio = lum / np.maximum(reference[r.index], 1e-4) if len(r.index) else np.zeros(0)
        factors.append(np.exp(-np.maximum(ratio - 1.0 - SPECULAR_TOL, 0.0) / SPECULAR_SCALE
                              - np.maximum(1.0 - ratio - SHADOW_TOL, 0.0) / SHADOW_SCALE))
    return corrected, factors


def blend(results: Sequence[ViewResult], count: int, power: float = BLEND_POWER) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(count, 3) blended colour, (count,) the strongest weight and (count,) the dominant view (-1 where none): weights raised
    to `power`, highlights giving way (`_corrected`). The hair's vertices are blended so; the skin by `blend_bands`."""
    corrected, factors = _corrected(results, count)
    num = np.zeros((count, 3), np.float64)
    den = np.zeros(count, np.float64)
    best = np.zeros(count, np.float32)
    owner = np.full(count, -1, np.int16)
    for v, (r, c, e) in enumerate(zip(results, corrected, factors)):
        if not len(r.index):
            continue
        w = r.weight.astype(np.float64)
        p = w ** power * e
        num[r.index] += c * p[:, None]
        den[r.index] += p
        better = w > best[r.index]
        owner[r.index[better]] = v
        best[r.index] = np.maximum(best[r.index], w.astype(np.float32))
    colour = np.divide(num, den[:, None], out=np.zeros_like(num), where=den[:, None] > 0)
    return colour.astype(np.float32), best, owner


def _at(texels: Texels, faces: np.ndarray, rows: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Per-vertex values (N, k) at the texels `rows` (positions into the texel arrays)."""
    tri = np.asarray(faces, np.int64)[texels.face[rows]]
    b = texels.bary[rows].astype(np.float64)
    return values[tri[:, 0]] * b[:, 0:1] + values[tri[:, 1]] * b[:, 1:2] + values[tri[:, 2]] * b[:, 2:3]


def _splat(texels: Texels, faces: np.ndarray, n: int, rows: np.ndarray, values: np.ndarray, weight: np.ndarray):
    """Per vertex: (sum of bary × weight × value (n, k), sum of bary × weight (n,)) over the texels `rows`."""
    tri = np.asarray(faces, np.int64)[texels.face[rows]]
    b = texels.bary[rows].astype(np.float64)
    k = values.shape[1]
    num = np.zeros((n, k))
    den = np.zeros(n)
    for c in range(3):
        bw = b[:, c] * weight
        den += np.bincount(tri[:, c], weights=bw, minlength=n)
        for j in range(k):
            num[:, j] += np.bincount(tri[:, c], weights=bw * values[:, j], minlength=n)
    return num, den


def blend_bands(results: Sequence[ViewResult], texels: Texels, faces: np.ndarray, n: int, edges: np.ndarray,
                power: float = BLEND_POWER, closed: np.ndarray | None = None,
                closeup: tuple[int, np.ndarray] | None = None, vertices: np.ndarray | None = None,
                open_skin: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The skin's blend in three bands, so no boundary between views can be seen and no detail is blurred: (count, 3) colour,
    (count,) the strongest weight and (count,) the dominant view (-1 where none).

    Each view's samples are gathered onto the mesh's vertices and smoothed by normalised convolution twice: over LOW_PASSES
    rings (L, a few centimetres on the body, about one and a half on the face) and over MID_PASSES rings (M, a ring or two).

    L and M are plain means of what the view saw (its weights do not tilt them, so its detail is what it saw about them).

    - Low band: the views' L averaged by their weight^LOW_POWER smoothed the same (highlights and cast shadows giving way), so
      where one view's level gives way to another's it does so over that width, never at a texel.
    - Middle band: the views' M - L (the shading and form a few rings across) averaged by weight^MID_POWER smoothed over
      MID_PASSES rings.
    - Detail: each sample's difference from its own view's M, the views weighted by weight^`power` smoothed over MID_PASSES
      rings (where one view sees a texel clearly its detail alone is taken: no ghosting; where the best view changes, its
      detail fades over a ring or two), faded out toward the edge of what the views saw (DETAIL_EDGE; `closed` texels, the
      inner parts no view is meant to see, count as seen).

    A view's say in the middle band and the detail is smoothed so it hands over gradually, but never above its own say where
    it is: a view sharp elsewhere does not claim, through its neighbours' weight, skin it sees only at a slant (a drawing's rim
    light there would be baked).

    `closeup` (k, share): results[k] is a close-up of a part (the portrait) drawn in its own light and tone. Its level is
    brought to the views' by a smooth gain field (the views' L over its own, linear light, over `open_skin` vertices both see,
    a Gaussian TONE_SIGMA_M wide over the `vertices`), so no edge of it can show a step and the part's own features keep their
    colour; then all three of its bands are cross-faded in by `share` (per sample of it, 0..1; its level and middle band by
    the share gathered on the vertices): (1 - share) × the views' + share × its own, so its detail fades out over the share's
    ramp instead of stopping at a line.

    The colour is the sum of the three. The dominant view is the one whose detail weighs most (the close-up where its share is
    over a half)."""
    count = len(texels.index)
    k_close = closeup[0] if closeup is not None else -1
    corrected, factors = _corrected(results, count, closeup[0] if closeup is not None else None)
    A = sp.coo_matrix((np.ones(2 * len(edges)), (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])),
                      shape=(n, n)).tocsr()
    degree = np.asarray(A.sum(axis=1)).ravel()

    def smooth(x: np.ndarray, passes: int) -> np.ndarray:
        for _ in range(passes):
            x = (x + A @ x) / ((1.0 + degree) if x.ndim == 1 else (1.0 + degree)[:, None])
        return x

    _, mass = _splat(texels, faces, n, np.arange(count), np.zeros((count, 0)), np.ones(count))
    mass_low, mass_mid = smooth(mass, LOW_PASSES), smooth(mass, MID_PASSES)
    low_num, low_den = np.zeros((n, 3)), np.zeros(n)
    mid_num, mid_den = np.zeros((n, 3)), np.zeros(n)

    def levels(r: ViewResult, c: np.ndarray, e: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # a view's own levels are the plain means of what it saw there (so its detail is what it saw about them)
        num, den = _splat(texels, faces, n, r.index, c.astype(np.float64), np.minimum(e, 1.0))
        low = smooth(num, LOW_PASSES)
        low_w = smooth(den, LOW_PASSES)
        low = np.divide(low, low_w[:, None], out=np.zeros_like(low), where=low_w[:, None] > 1e-12)
        mid = smooth(num, MID_PASSES)
        mid_w = smooth(den, MID_PASSES)
        return low, np.divide(mid, mid_w[:, None], out=low.copy(), where=mid_w[:, None] > 1e-12)

    corrected = list(corrected)
    mids = []
    close_low = close_mid = None
    for v, (r, c, e) in enumerate(zip(results, corrected, factors)):
        if not len(r.index):
            mids.append(None)
            continue
        w = r.weight.astype(np.float64)
        low, mid = levels(r, c, e)
        mids.append(mid)
        if v == k_close:
            close_low = low
            continue
        # its say in each band is its weight raised to the band's power
        _, say = _splat(texels, faces, n, r.index, np.zeros((len(r.index), 0)), w ** LOW_POWER * e)
        density = np.divide(smooth(say, LOW_PASSES), mass_low, out=np.zeros(n), where=mass_low > 1e-12)
        low_num += density[:, None] * low
        low_den += density
        _, say = _splat(texels, faces, n, r.index, np.zeros((len(r.index), 0)), w ** MID_POWER * e)
        # never above its own say, but the cap itself falls off over MID_CAP_PASSES rings: a cap that ends at a vertex hands the
        # middle band from one view to another in a step, which shows wherever the views' tones differ (their light does)
        density = np.minimum(np.divide(smooth(say, MID_PASSES), mass_mid, out=np.zeros(n), where=mass_mid > 1e-12),
                             smooth(np.divide(say, mass, out=np.zeros(n), where=mass > 1e-12), MID_CAP_PASSES))
        mid_num += density[:, None] * (mid - low)
        mid_den += density
    low_v = np.divide(low_num, low_den[:, None], out=np.zeros_like(low_num), where=low_den[:, None] > 1e-12)
    mid_v = np.divide(mid_num, mid_den[:, None], out=np.zeros_like(mid_num), where=mid_den[:, None] > 1e-12)
    close_share = np.zeros(count, np.float64)
    if close_low is not None:
        r = results[k_close]
        close_share[r.index] = np.clip(np.asarray(closeup[1], np.float64), 0, 1)
        _, share_v = _splat(texels, faces, n, r.index, np.zeros((len(r.index), 0)), close_share[r.index])
        share_v = np.clip(np.divide(smooth(share_v, MID_PASSES), mass_mid, out=np.zeros(n), where=mass_mid > 1e-12), 0, 1)
        views_v = low_den > 1e-12
        gain = np.ones((n, 3))
        if views_v.any() and vertices is not None:
            # the close-up's tone is the views': it is scaled by a gain field, the ratio of the views' level to its own
            # (linear light) over open skin both see, as a Gaussian TONE_SIGMA_M wide, so the face's own features (a nose or
            # lips of another colour, the liner) keep their colour against the skin about them
            from scipy.spatial import cKDTree

            P = np.asarray(vertices, np.float64)
            weigh = share_v * views_v * (np.ones(n, bool) if open_skin is None else open_skin)
            src = np.flatnonzero(weigh > 1e-3)
            dst = np.flatnonzero(share_v > 0)
            if len(src) and len(dst):
                pairs = cKDTree(P[dst]).sparse_distance_matrix(cKDTree(P[src]), 3.0 * TONE_SIGMA_M, output_type="coo_matrix")
                K = sp.csr_matrix((weigh[src][pairs.col] * np.exp(-0.5 * (pairs.data / TONE_SIGMA_M) ** 2),
                                   (pairs.row, pairs.col)), shape=(len(dst), len(src)))
                num = K @ srgb_to_linear(low_v[src])
                den = K @ srgb_to_linear(close_low[src])
                found = (den > 1e-6).all(axis=1) & (np.asarray(K.sum(axis=1)).ravel() > 1e-6)
                gain[dst[found]] = np.clip(num[found] / den[found], *TONE_GAIN_RANGE)
        # the close-up's samples toned (a gain in linear light keeps a mark's contrast against the skin about it), its levels
        # taken again from them
        toned = linear_to_srgb(srgb_to_linear(corrected[k_close]) * _at(texels, faces, r.index, gain))
        corrected[k_close] = toned.astype(np.float32)
        close_low, close_mid = levels(r, corrected[k_close], factors[k_close])
        mids[k_close] = close_mid
        # the close-up's level takes over by its share (and alone where no other view's level reaches)
        mix = np.where(views_v, share_v, 1.0)[:, None]
        low_v = low_v * (1.0 - mix) + close_low * mix
        mid_v = mid_v * (1.0 - share_v[:, None]) + (close_mid - close_low) * share_v[:, None]
    rows = np.arange(count)
    colour = np.zeros((count, 3), np.float32)
    for s in range(0, count, 2_000_000):
        part = rows[s:s + 2_000_000]
        colour[s:s + 2_000_000] = _at(texels, faces, part, low_v + mid_v)
    hi_num = np.zeros((count, 3), np.float64)
    hi_den = np.zeros(count, np.float64)
    best = np.zeros(count, np.float32)
    owner = np.full(count, -1, np.int16)
    top = np.zeros(count, np.float64)
    close_detail = None
    for v, (r, c, e, mid) in enumerate(zip(results, corrected, factors, mids)):
        if mid is None:
            continue
        w = r.weight.astype(np.float64)
        best[r.index] = np.maximum(best[r.index], w.astype(np.float32))
        detail = c.astype(np.float64) - _at(texels, faces, r.index, mid)
        if v == k_close:
            close_detail = detail
            continue
        # the detail's weight is the view's weight^power gathered onto the vertices and smoothed as the middle band, so where
        # the best view changes its detail fades over a ring instead of switching at a texel; never above its own weight there
        own = w ** power * e
        _, wv = _splat(texels, faces, n, r.index, np.zeros((len(r.index), 0)), own)
        wv = np.divide(smooth(wv, MID_PASSES), mass_mid, out=np.zeros(n), where=mass_mid > 1e-12)
        p = np.minimum(_at(texels, faces, r.index, wv[:, None])[:, 0], own)
        hi_num[r.index] += detail * p[:, None]
        hi_den[r.index] += p
        better = p > top[r.index]
        owner[r.index[better]] = v
        top[r.index] = np.maximum(top[r.index], p)
    seen = hi_den > 1e-300
    # the detail fades out toward the edge of what the views saw (a patch the hair hid, a fold no view reached): there the
    # colour is the bands' alone, so a hole filled from around shows no step
    covered = seen if closed is None else seen | closed
    _, cover = _splat(texels, faces, n, np.flatnonzero(covered), np.zeros((int(covered.sum()), 0)), np.ones(int(covered.sum())))
    cover = np.divide(smooth(cover, MID_PASSES), mass_mid, out=np.zeros(n), where=mass_mid > 1e-12)
    fade = np.clip((_at(texels, faces, np.flatnonzero(seen), cover[:, None])[:, 0] - DETAIL_EDGE[0])
                   / (DETAIL_EDGE[1] - DETAIL_EDGE[0]), 0, 1).astype(np.float32)
    if (~covered).any() and seen.any():
        # the detail also ramps in with the distance from the nearest texel no view saw (measured in the picture of the UV layout,
        # texels at the skin's scale; the layout's empty space is not "unseen"): the cm-scale detail of a view (its shading about a
        # rib or the collar) must not start at the jagged line the hair's silhouette cuts in the pictures (the neck's side, the
        # nape, the hairline), where it shows as a patch of another tone
        side = texels.size
        unseen = np.zeros(side * side, bool)
        unseen[texels.index[~covered]] = True
        gap = ndimage.distance_transform_edt(~unseen.reshape(side, side)).astype(np.float32).reshape(-1)
        ramp = np.clip(gap[texels.index[seen]] / (EDGE_FADE_PX * side / 4096.0), 0.0, 1.0)
        fade = fade * (ramp * ramp * (3.0 - 2.0 * ramp)).astype(np.float32)
    # a texel whose views all see it poorly (a drawing's rim, the hair's edge) has its detail only by that share of CONFIDENT: the
    # weights are normalised, so without this a view of tiny weight would take over from the dominant one whose coverage just
    # ended, at full strength, along a line
    sure = np.clip(hi_den[seen] / CONFIDENT ** power, 0.0, 1.0)
    fade = fade * (sure * sure * (3.0 - 2.0 * sure)).astype(np.float32)
    keep = (1.0 - close_share[seen]).astype(np.float32)[:, None]
    colour[seen] += (hi_num[seen] / hi_den[seen, None]).astype(np.float32) * fade[:, None] * keep
    if close_detail is not None:
        r = results[k_close]
        colour[r.index] += (close_detail * close_share[r.index, None]).astype(np.float32)
        owner[r.index[close_share[r.index] > 0.5]] = k_close
    return np.clip(colour, 0, 1), best, owner


# ---------------------------------------------------------------- fill

def edges_of(faces: np.ndarray) -> np.ndarray:
    f = np.asarray(faces, np.int64)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    return np.unique(np.sort(e, axis=1), axis=0)


def harmonic_fill(n: int, edges: np.ndarray, known: np.ndarray, values: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """(n, 3): the known vertices' values, every other vertex the harmonic interpolation over the edges (uniform weights);
    vertices of a component with nothing known take `fallback`."""
    out = np.where(known[:, None], values, fallback[None]).astype(np.float64)
    if known.all() or not len(edges):
        return out
    from scipy.sparse.csgraph import connected_components

    A = sp.coo_matrix((np.ones(2 * len(edges)), (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])),
                      shape=(n, n)).tocsr()
    _, comp = connected_components(A, directed=False)
    reached = np.zeros(comp.max() + 1, bool)
    reached[comp[known]] = True
    free = ~known & reached[comp]
    if not free.any():
        return out
    L = sp.diags(np.asarray(A.sum(axis=1)).ravel()) - A
    fi, ki = np.flatnonzero(free), np.flatnonzero(known)
    Lff = L[fi][:, fi].tocsc()
    rhs = -(L[fi][:, ki] @ values[ki])
    sol = spsolve(Lff, rhs)
    out[fi] = np.asarray(sol).reshape(len(fi), 3)
    return out


def splat_to_vertices(texels: Texels, faces: np.ndarray, n: int, values: np.ndarray, confidence: np.ndarray):
    """Per vertex: (sum of bary × confidence × value, sum of bary × confidence, sum of bary) over the texels."""
    f = np.asarray(faces, np.int64)[texels.face]
    num = np.zeros((n, 3))
    den = np.zeros(n)
    tot = np.zeros(n)
    for k in range(3):
        b = texels.bary[:, k].astype(np.float64)
        bc = b * confidence
        for c in range(3):
            num[:, c] += np.bincount(f[:, k], weights=bc * values[:, c], minlength=n)
        den += np.bincount(f[:, k], weights=bc, minlength=n)
        tot += np.bincount(f[:, k], weights=b, minlength=n)
    return num, den, tot


# ---------------------------------------------------------------- inner parts

def cavity_colour(skin: np.ndarray) -> np.ndarray:
    """The colour of the skin's own cavities (the mouth's bag, the nostrils' insides): the skin's colour darkened to
    CAVITY_LEVEL in linear light and warmed by CAVITY_TINT."""
    return linear_to_srgb(srgb_to_linear(skin) * CAVITY_LEVEL * np.asarray(CAVITY_TINT)).reshape(3)


def rings_from(edges: np.ndarray, n: int, inside: np.ndarray, start: np.ndarray, limit: int) -> np.ndarray:
    """(n,) the number of edges from `start` (bool) to each vertex of `inside` (bool) through `inside`, at most `limit`;
    `limit` for vertices it does not reach."""
    ring = np.full(n, limit, np.int64)
    front = start & inside
    ring[front] = 0
    seen = front.copy()
    a, b = edges[:, 0], edges[:, 1]
    for k in range(1, limit):
        nxt = np.zeros(n, bool)
        nxt[b[front[a]]] = True
        nxt[a[front[b]]] = True
        nxt &= inside & ~seen
        if not nxt.any():
            break
        ring[nxt] = k
        seen |= nxt
        front = nxt
    return ring


def openness(scene, points: np.ndarray, normals: np.ndarray, reach: float = OPEN_REACH_M, rays: int = OPEN_RAYS) -> np.ndarray:
    """(m,) the share of a cosine-weighted hemisphere of rays about each normal that leaves the mesh within `reach` without
    meeting it (1 on open skin, near 0 deep in a cavity)."""
    import open3d as o3d

    if not len(points):
        return np.zeros(0)
    k = np.arange(rays) + 0.5
    phi = k * math.pi * (3.0 - math.sqrt(5.0))
    r = np.sqrt(k / rays)
    local = np.stack([r * np.cos(phi), r * np.sin(phi), np.sqrt(1.0 - r * r)], axis=1)      # cosine-weighted, z up
    n = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    helper = np.where(np.abs(n[:, 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]))
    t1 = np.cross(n, helper)
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    t2 = np.cross(n, t1)
    d = local[None, :, 0:1] * t1[:, None] + local[None, :, 1:2] * t2[:, None] + local[None, :, 2:3] * n[:, None]
    o = np.broadcast_to((points + n * 5e-4)[:, None], d.shape)
    cast = np.concatenate([o, d], axis=2).reshape(-1, 6).astype(np.float32)
    t = scene.cast_rays(o3d.core.Tensor(cast))["t_hit"].numpy().reshape(len(points), rays)
    return (~(t < reach)).mean(axis=1)


# ---------------------------------------------------------------- seams and gutter

def seam_pairs(faces: np.ndarray, face_uvs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mesh edges whose two faces give their ends different UVs: (face a, corners in a (2,), face b, corners in b (2,)),
    the corners ordered by the same mesh vertices."""
    f = np.asarray(faces, np.int64)
    rows = []
    for k in range(3):
        a, b = f[:, k], f[:, (k + 1) % 3]
        rows.append(np.stack([np.minimum(a, b), np.maximum(a, b), np.arange(len(f)), np.full(len(f), k),
                              (a > b).astype(np.int64)], 1))
    e = np.concatenate(rows)
    order = np.lexsort((e[:, 2], e[:, 1], e[:, 0]))
    e = e[order]
    same = (e[1:, 0] == e[:-1, 0]) & (e[1:, 1] == e[:-1, 1])
    i = np.flatnonzero(same)
    A, B = e[i], e[i + 1]

    def corners(rec):
        k0, k1 = rec[:, 3], (rec[:, 3] + 1) % 3
        lo = np.where(rec[:, 4] == 0, k0, k1)       # the corner holding the smaller vertex id
        hi = np.where(rec[:, 4] == 0, k1, k0)
        return np.stack([lo, hi], 1)

    ca, cb = corners(A), corners(B)
    fu = np.asarray(face_uvs, np.int64)
    ua = fu[A[:, 2][:, None], ca]
    ub = fu[B[:, 2][:, None], cb]
    seam = np.any(ua != ub, axis=1)
    return A[seam, 2], ca[seam], B[seam, 2], cb[seam]


def seam_error(image: np.ndarray, uvs: np.ndarray, faces: np.ndarray, face_uvs: np.ndarray) -> tuple[float, float, int]:
    """ΔE between the two sides of every UV seam (SEAM_SAMPLES points along each edge, sampled a little inside each face):
    (mean, 95th percentile, seam edges)."""
    fa, ca, fb, cb = seam_pairs(faces, face_uvs)
    if not len(fa):
        return 0.0, 0.0, 0
    size = image.shape[0]
    fu = np.asarray(face_uvs, np.int64)
    uv = np.asarray(uvs, np.float64)
    t = (np.arange(SEAM_SAMPLES) + 0.5) / SEAM_SAMPLES

    def side(face, corner):
        p0 = uv[fu[face, corner[:, 0]]]
        p1 = uv[fu[face, corner[:, 1]]]
        centre = uv[fu[face]].mean(axis=1)
        pts = p0[:, None] + (p1 - p0)[:, None] * t[None, :, None]
        inward = centre[:, None] - pts
        length = np.linalg.norm(inward, axis=2, keepdims=True)
        pts = pts + inward / np.maximum(length, 1e-12) * np.minimum(1.5 / size, 0.5 * length)
        px = np.clip(uv_pixels(pts, size).astype(np.int64), 0, size - 1)
        return image[px[..., 1], px[..., 0]].reshape(-1, 3)

    d = delta_e(side(fa, ca), side(fb, cb))
    return float(d.mean()), float(np.percentile(d, 95)), int(len(fa))


def owner_step(image: np.ndarray, texels: Texels, owner: np.ndarray, painted: np.ndarray, faces: np.ndarray,
               vertices: np.ndarray) -> tuple[float, float, int]:
    """The colour step across the boundaries between the views that own neighbouring painted texels: for every pair of
    neighbouring texels (across or down) with different dominant views, ΔE between the mean colours (OWNER_PATCH texels square)
    a texel beyond each side of the boundary, where those two lie within OWNER_REACH_M of each other on the skin (texels
    neighbouring in the map but on two UV charts are not neighbours on the skin): (mean, 95th percentile, pairs)."""
    size = image.shape[0]
    own = np.full(size * size, -1, np.int32)
    own[texels.index[painted]] = owner[painted]
    own = own.reshape(size, size)
    row_of = np.full(size * size, -1, np.int64)
    row_of[texels.index] = np.arange(len(texels.index))
    blur = ndimage.uniform_filter(image.astype(np.float32), size=(OWNER_PATCH, OWNER_PATCH, 1))
    steps = []
    for axis in (0, 1):
        a = own[:, :-1] if axis == 1 else own[:-1]
        b = own[:, 1:] if axis == 1 else own[1:]
        r, c = np.nonzero((a >= 0) & (b >= 0) & (a != b))
        if not len(r):
            continue
        step = OWNER_PATCH // 2 + 1
        dr, dc = (0, 1) if axis == 1 else (1, 0)
        r0, c0 = np.clip(r - dr * (step - 1), 0, size - 1), np.clip(c - dc * (step - 1), 0, size - 1)
        r1, c1 = np.clip(r + dr * step, 0, size - 1), np.clip(c + dc * step, 0, size - 1)
        ok = np.flatnonzero((own[r0, c0] >= 0) & (own[r1, c1] >= 0))
        p0 = _at(texels, faces, row_of[r0[ok] * size + c0[ok]], vertices)
        p1 = _at(texels, faces, row_of[r1[ok] * size + c1[ok]], vertices)
        ok = ok[np.linalg.norm(p0 - p1, axis=1) < OWNER_REACH_M]
        steps.append(delta_e(blur[r0[ok], c0[ok]], blur[r1[ok], c1[ok]]))
    if not steps:
        return 0.0, 0.0, 0
    d = np.concatenate(steps)
    if len(d) > 400_000:
        d = d[np.random.default_rng(0).choice(len(d), 400_000, replace=False)]
    return float(d.mean()), float(np.percentile(d, 95)), int(len(d))


def gutter(image: np.ndarray, covered: np.ndarray) -> np.ndarray:
    """Every texel outside the charts copies its nearest chart texel."""
    if covered.all() or not covered.any():
        return image
    _, (r, c) = ndimage.distance_transform_edt(~covered, return_indices=True)
    return image[r, c]


# ---------------------------------------------------------------- the stage

@dataclass
class Baked:
    albedo: np.ndarray                     # (size, size, 3) uint8
    metrics: list[dict[str, Any]]
    gates: list[dict[str, Any]]
    summary: dict[str, Any]
    hair_colours: np.ndarray | None = None  # (H, 3) uint8, the hair's vertex colours when there is hair
    eyes: dict[str, Any] = field(default_factory=lambda: {"source": "none"})  # paint_eyes.measure's answer
    face_normal: np.ndarray | None = None   # (2048, 2048, 3) uint8 tangent-space portrait facial normal detail (optional)


def _metric(rows, id_, label, value, unit, group):
    rows.append({"id": id_, "label": label, "value": None if value is None or (isinstance(value, float) and not np.isfinite(value)) else
                 (round(float(value), 4) if isinstance(value, float) else value), "unit": unit, "group": group})


def _gate(rows, id_, label, ok, value, limit, unit, comparison, hint):
    rows.append({"id": id_, "label": label, "ok": bool(ok), "value": None if value is None or not np.isfinite(value) else round(float(value), 4),
                 "limit": limit, "unit": unit, "comparison": comparison, "hint": hint})


GATE_PAINTED_PCT = 40.0
GATE_VIEW_DE = 12.0
GATE_SEAM_DE = 6.0
GATE_LEVEL = 0.97          # the albedo's skin median at least this share of the pictures' skin median (linear light)
GATE_OWNER_DE = 9.0        # the colour step across view-owner boundaries, 95th percentile (good bakes 2 to 6; a glossy orc 6.5)
GATE_HAIR_PCT = 0.5        # skin texels near the hair hair-coloured (brows, lids and lips aside; good bakes measure under 0.1)
# the lips' mean colour from the portrait's lips: good bakes measure 3 to 8, a creature whose lips are its skin's colour 12 to 14
# (there the measure is mostly the mouth's line and a tusk); past this the mouth's colour landed somewhere else
GATE_LIPS_DE = 20.0
GATE_BROW_PCT = 6.0        # the portrait's brows after the warp from the skin's brow line, share of the eyes' spacing (a bake that
                           # places them measures 1 to 3; the eyes' warp alone left 15 to 17: a brow off its ridge)
GATE_LID_DARK_PCT = 10.0   # the share of the lid a blink closes darker than the skin (liner past the lash line: 52 to 89 before; 0 to 4.4 after, an orc's brow shadow)
GATE_STEP_PCT = 0.6        # the share of skin (outside the face, breasts and crotch) with a hard line in it (measure_albedo: grak 1.2, brakk 0.7, mara 0.7 before; 0.06 to 0.5 after)


@dataclass
class Portrait:
    """A head-and-shoulders close-up with its face points (paint_portrait.read): picture (H, W, 3) 0..1, optional alpha,
    optional raw un-delit `eye_rgb` for iris/sclera colour measurement, and optional Marigold camera-space `normal_rgb`."""
    rgb: np.ndarray
    alpha: np.ndarray | None
    points: dict[str, np.ndarray]
    eye_rgb: np.ndarray | None = None
    normal_rgb: np.ndarray | None = None


def soften(values: np.ndarray, edges: np.ndarray, passes: int) -> np.ndarray:
    """Per-vertex values averaged with their neighbours `passes` times (a feather a few rings wide)."""
    n = len(values)
    A = sp.coo_matrix((np.ones(2 * len(edges)), (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])),
                      shape=(n, n)).tocsr()
    degree = np.asarray(A.sum(axis=1)).ravel()
    out = np.asarray(values, np.float64)
    for _ in range(passes):
        out = (out + A @ out) / (1.0 + degree)
    return out


def close_rings(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Per-vertex values closed by one ring (each the greatest of its ring's, then the least of those): a dip no wider than two
    rings, every vertex of it next to higher ones, is lifted to its surroundings; a wider region and its edge stay."""
    a, b = edges[:, 0], edges[:, 1]
    up = np.asarray(values, np.float64).copy()
    np.maximum.at(up, a, values[b])
    np.maximum.at(up, b, values[a])
    out = up.copy()
    np.minimum.at(out, a, up[b])
    np.minimum.at(out, b, up[a])
    return out


def portrait_share(quality: np.ndarray, feature: np.ndarray | float = 0.0) -> np.ndarray:
    """The portrait's share of a texel from its own weight without its sharpness (0..1: facing² × its ramps from the face's
    outline and from occlusion steps × the face region's soft edge), smoothstepped from 0 to PORTRAIT_FULL: it decides
    where it sees the face within 45° and fades out where it sees it at a slant or near its outline. On the features
    (`feature` 1: the eyes, the brows, the lips, softened at their edge), where only the portrait is placed feature by feature
    and a view's drawn eye or brow lands beside the skin's, it decides from FEATURE_FULL."""
    full = PORTRAIT_FULL + (FEATURE_FULL - PORTRAIT_FULL) * np.clip(np.asarray(feature, np.float64), 0, 1)
    q = np.clip(np.asarray(quality, np.float64) / full, 0, 1)
    return q * q * (3 - 2 * q)


def _groups_mask(regions: dict[str, np.ndarray], names: Sequence[str], n: int) -> np.ndarray:
    mask = np.zeros(n, bool)
    for name in names:
        if name in regions:
            mask[np.asarray(regions[name], np.int64)] = True
    return mask


def _rim_distance(V: np.ndarray, F: np.ndarray, texels: Texels, regions: dict[str, np.ndarray],
                  features: dict[str, np.ndarray] | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(rows, points, distance): the texels on the lids' regions (positions into the texel arrays), their points on the skin and
    their distance to the nearest lid rim, the polyline through the rim's vertices (the mesh's edges between them), not the
    vertices alone. Empty when the skin has no lids or no rim."""
    from scipy.spatial import cKDTree

    empty = (np.zeros(0, np.int64), np.zeros((0, 3)), np.zeros(0))
    if features is None:
        return empty
    rim = np.concatenate([np.asarray(features.get(f"eye_opening_{side}", []), np.int64) for side in ("R", "L")])
    lid = _groups_mask(regions, ("eye_l", "eye_r"), len(V))
    if not len(rim) or not lid.any():
        return empty
    rows = np.flatnonzero(lid[F[texels.face]].any(axis=1))
    if not len(rows):
        return empty
    tri = F[texels.face[rows]]
    b = texels.bary[rows].astype(np.float64)
    points = V[tri[:, 0]] * b[:, :1] + V[tri[:, 1]] * b[:, 1:2] + V[tri[:, 2]] * b[:, 2:3]
    on_rim = np.zeros(len(V), bool)
    on_rim[rim] = True
    edges = edges_of(F)
    edges = edges[on_rim[edges[:, 0]] & on_rim[edges[:, 1]]]
    along = np.linspace(0.0, 1.0, RIM_SAMPLES)[None, :, None]
    line = (V[edges[:, 0]][:, None] * (1.0 - along) + V[edges[:, 1]][:, None] * along).reshape(-1, 3)
    return rows, points, cKDTree(np.concatenate([V[rim], line])).query(points)[0]


def _lids(final: np.ndarray, field_t: np.ndarray, texels: Texels, V: np.ndarray, F: np.ndarray,
          regions: dict[str, np.ndarray], features: dict[str, np.ndarray] | None, eyes: dict[str, Any]) -> int:
    """The lids' paint, in `final`: past LASH_BAND_M from a lid's rim (3D, on the lids' regions) a texel darker than the skin
    filled about it (`field_t`, made without the liner) gives way to it over LASH_RAMP_M, so the lid that closes over the eye is
    skin; and the lash line is drawn at the rim in the liner colour the portrait's openings show (`eyes`: paint_eyes.measure_liner),
    as thick as the portrait's liner is against its eye, never past LASH_BAND_M. The pictures' own liner sits inside the
    openings that no picture colours skin from, so it is placed here, on the rim, where a blink closes it. Returns the texels
    changed."""
    if features is None:
        return 0
    rows, points, dist = _rim_distance(V, F, texels, regions, features)
    if not len(rows):
        return 0
    away = np.clip((dist - LASH_BAND_M) / LASH_RAMP_M, 0.0, 1.0)
    away = away * away * (3.0 - 2.0 * away)
    darker = luminance(final[rows]) < luminance(field_t[rows])
    w = (away * darker)[:, None].astype(np.float32)
    final[rows] = final[rows] * (1.0 - w) + field_t[rows] * w
    changed = int((w[:, 0] > 0.01).sum())
    if eyes.get("linerColor") and eyes.get("linerShare"):
        opening = float(np.mean([np.ptp(V[np.asarray(features[f"eye_opening_{side}"], np.int64)][:, 0]) for side in ("R", "L")
                                 if len(features.get(f"eye_opening_{side}", []))]))
        thick = float(np.clip(eyes["linerShare"] * opening, LASH_MIN_M, LASH_BAND_M))
        # the upper lid's line is the thick one (lashes and liner), the lower lid's a fraction of it
        centres = np.array([V[np.asarray(features[f"eye_opening_{side}"], np.int64)].mean(axis=0) for side in ("R", "L")])
        nearest = centres[np.argmin(np.linalg.norm(points[:, None, :2] - centres[None, :, :2], axis=2), axis=1)]
        limit = np.where(points[:, 1] >= nearest[:, 1], thick, LOWER_LASH_SHARE * thick)
        edge = np.clip((limit - dist) / LASH_EDGE_M, 0.0, 1.0)[:, None].astype(np.float32)
        final[rows] = final[rows] * (1.0 - edge) + hex_rgb(eyes["linerColor"]).astype(np.float32)[None] * edge
        changed += int((edge[:, 0] > 0.5).sum())
    return changed


def _measure_eyes(portrait, portrait_fit, prepared, views, V, features) -> dict[str, Any]:
    """The eyes' colours (paint_eyes): from the portrait when it is used (else the view nearest the front, its eye openings the
    skin's lid rims projected through its camera and alignment). Both are read when they can be, and `eyesDelta` reports how
    far apart their irises are: a portrait whose eyes are not the views' shows as a large difference, but at the views' size
    an eye is a dozen pixels across and the difference between two pictures of the same eyes is as large, so it is reported,
    never acted on."""
    from anatomy.grow import paint_eyes as pe

    from_portrait = {"source": "none"}
    if portrait is not None and portrait_fit is not None and portrait_fit["used"]:
        eye_src = portrait.eye_rgb if portrait.eye_rgb is not None else portrait.rgb
        from_portrait = pe.measure(eye_src, pe.from_landmarks(portrait.points), "portrait")
    from_view = {"source": "none"}
    if views and features is not None:
        k = int(np.argmin([abs(((v.spec.azimuth_deg + 180.0) % 360.0) - 180.0) + abs(v.spec.elevation_deg) for v in views]))
        view, camera, alignment = prepared[k]["view"], prepared[k]["camera"], prepared[k]["head"] or prepared[k]["alignment"]
        w, h = int(camera["width"]), int(camera["height"])
        eyes = []
        for side in ("R", "L"):
            rim = np.asarray(features.get(f"eye_opening_{side}", []), np.int64)
            if not len(rim):
                continue
            pix, z = cam.project(camera, V[rim])
            found = pe.from_rim(pv.apply_alignment(pix[z > 0], alignment, w, h))
            if found is not None:
                eyes.append(found)
        from_view = pe.measure(view.rgb, eyes, "view")
    if from_portrait["source"] != "none":
        from_portrait.update(pe.measure_liner(portrait.rgb, pe.from_landmarks(portrait.points)))
    if from_portrait["source"] == "none":
        return from_view
    if from_view["source"] == "none":
        return from_portrait
    chosen = dict(from_portrait)
    chosen["eyesDelta"] = float(delta_e(hex_rgb(from_portrait["irisColor"]), hex_rgb(from_view["irisColor"])))
    return chosen


def front_surface(V: np.ndarray, F: np.ndarray, points: np.ndarray, scene=None) -> np.ndarray:
    """(m, 3) the points carried along the face's forward axis (+z) to the skin's first surface in front of them (a point that
    meets none stays where it is). The carrier's brow vertices are the ridge's most convex; on a solved face some lie in the fold
    under the ridge, a centimetre or two behind the brow a picture shows."""
    import open3d as o3d

    points = np.asarray(points, np.float64)
    if not len(points):
        return points
    scene = scene if scene is not None else make_scene(V, F)
    front = float(V[:, 2].max()) + 0.1
    rays = np.concatenate([np.c_[points[:, :2], np.full(len(points), front)], np.tile([0.0, 0.0, -1.0], (len(points), 1))], 1)
    t = scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))["t_hit"].numpy()
    return np.where(np.isfinite(t)[:, None], np.c_[points[:, :2], front - t], points)


def brow_lines(V: np.ndarray, F: np.ndarray, features: dict[str, np.ndarray] | None) -> list[np.ndarray]:
    """The brows where a picture shows them: each carrier brow vertex carried to the skin's front surface (`front_surface`),
    the line densified to BROW_LINE_STEPS points per segment."""
    out = []
    if features is None:
        return out
    scene = None
    for side in ("R", "L"):
        if f"brow_{side}" not in features:
            continue
        if scene is None:
            scene = make_scene(V, F)
        surface = front_surface(V, F, V[np.asarray(features[f"brow_{side}"], np.int64)], scene)
        steps = np.linspace(0.0, 1.0, BROW_LINE_STEPS, endpoint=False)
        line = (surface[:-1, None] + (surface[1:] - surface[:-1])[:, None] * steps[None, :, None]).reshape(-1, 3)
        out.append(np.r_[line, surface[-1:]])
    return out


def dark_zone(V: np.ndarray, F: np.ndarray, regions: dict[str, np.ndarray], features: dict[str, np.ndarray] | None) -> np.ndarray:
    """(n,) the skin drawn dark on purpose: the eyes' regions (lids, liner, lashes) and BROW_ZONE_M about the brows' lines on
    the skin's surface (`brow_lines`)."""
    from scipy.spatial import cKDTree

    out = _groups_mask(regions, ("eye_l", "eye_r"), len(V))
    for line in brow_lines(V, F, features):
        out |= cKDTree(line).query(V)[0] < BROW_ZONE_M
    return out


def _grown(mask: np.ndarray, width: int) -> np.ndarray:
    return ndimage.binary_dilation(mask, iterations=max(1, int(round(EYE_GROW_PX * width / 1024.0)))) if mask.any() else mask


def openings_portrait(points: dict[str, np.ndarray], width: int, height: int) -> np.ndarray:
    """(H, W) the portrait's openings: the eyes (each eye's six points) and the mouth between the lips (its eight inner
    points), grown by EYE_GROW_PX (per 1024 px) over the antialiased rim."""
    out = np.zeros((height, width), bool)
    for names in ([f"right_eye_{k}" for k in range(6)], [f"left_eye_{k}" for k in range(6)],
                  [f"mouth_inner_{k}" for k in range(8)]):
        if all(k in points for k in names):
            out |= pv.polygon_mask(np.array([points[k] for k in names]), width, height)
    return _grown(out, width)


def openings_view(V: np.ndarray, features: dict[str, np.ndarray] | None, camera: dict[str, Any], alignment: dict[str, float],
                  width: int, height: int) -> np.ndarray:
    """(H, W) a view's openings: the hulls of the skin's lid rims (carrier.features() `eye_opening_*`) and of its lips' inner
    lines (`lip_line_upper` with `lip_line_lower`) projected through the view's camera and alignment, grown by EYE_GROW_PX
    (per 1024 px)."""
    from scipy.spatial import ConvexHull, QhullError

    out = np.zeros((height, width), bool)
    if features is None:
        return out
    loops = [np.asarray(features[f"eye_opening_{side}"], np.int64) for side in ("R", "L") if f"eye_opening_{side}" in features]
    if "lip_line_upper" in features and "lip_line_lower" in features:
        loops.append(np.r_[np.asarray(features["lip_line_upper"], np.int64), np.asarray(features["lip_line_lower"], np.int64)])
    for ids in loops:
        pix, z = cam.project(camera, V[ids])
        q = pv.apply_alignment(pix[z > 0], alignment, width, height)
        if len(q) < 3:
            continue
        try:
            hull = q[ConvexHull(q).vertices]
        except QhullError:
            continue
        out |= pv.polygon_mask(hull, width, height)
    return _grown(out, width)


def mold_hair_faces(landmarks: dict[str, Any] | None, faces: int) -> np.ndarray | None:
    """The mold's hair faces (bool per face) from landmarks.json `hair.packed` (grow_skeleton's), or None when it has none or
    was measured on another mold."""
    import base64

    hair = (landmarks or {}).get("hair") or {}
    if "packed" not in hair or int(hair.get("faces", -1)) != faces:
        return None
    bits = np.unpackbits(np.frombuffer(base64.b64decode(hair["packed"]), np.uint8))
    if len(bits) < faces:
        return None
    return bits[:faces].astype(bool)


def _hair_refs(rgb: np.ndarray, fg: np.ndarray, seeds: np.ndarray, unit: float) -> tuple[np.ndarray, np.ndarray] | None:
    """(hair, skin) CIELAB references of a picture: the median of the pixels where the hair solid stands in front of the skin,
    and of a ring of the matte around them (the face, the neck, the shoulders); None when either is too small."""
    reach = max(1.0, HAIR_RING_PX * unit)
    inside = ndimage.distance_transform_edt(seeds)
    outside = ndimage.distance_transform_edt(~seeds)
    core = (inside > 0.25 * reach) & fg
    ring = (outside > reach) & (outside <= 4 * reach) & fg
    if core.sum() < 50 or ring.sum() < 50:
        return None
    rng = np.random.default_rng(0)

    def median(mask):
        rows, cols = np.nonzero(mask)
        pick = rng.choice(len(rows), size=min(40_000, len(rows)), replace=False)
        return np.median(srgb_to_lab(rgb[rows[pick], cols[pick]]), axis=0)

    return median(core), median(ring)


def _lip_mask(V: np.ndarray, regions: dict[str, np.ndarray], features: dict[str, np.ndarray]) -> np.ndarray:
    """(n,) the lips' own vertices: the lip region's vertices between the carrier's two vermilion borders, between the
    mouth's corners, off the mouth's bag."""
    n = len(V)
    out = np.zeros(n, bool)
    if not all(k in features for k in ("lip_border_upper", "lip_border_lower", "mouth_corners")) or "lips" not in regions:
        return out
    corners = V[np.asarray(features["mouth_corners"], np.int64)]
    x0, x1 = float(corners[:, 0].min()), float(corners[:, 0].max())
    ids = np.setdiff1d(np.asarray(regions["lips"], np.int64), np.asarray(regions.get("mouth", []), np.int64))
    lines = []
    for key in ("lip_border_upper", "lip_border_lower"):
        line = np.concatenate([corners[[int(np.argmin(corners[:, 0]))]], V[np.asarray(features[key], np.int64)],
                               corners[[int(np.argmax(corners[:, 0]))]]])
        order = np.argsort(line[:, 0])
        lines.append((line[order, 0], line[order, 1]))
    x = V[ids, 0]
    top = np.interp(x, *lines[0])
    bottom = np.interp(x, *lines[1])
    inside = (x > x0) & (x < x1) & (V[ids, 1] <= top + 1e-4) & (V[ids, 1] >= bottom - 1e-4)
    out[ids[inside]] = True
    return out


def _portrait_lips(portrait: Portrait) -> np.ndarray | None:
    """The portrait's lips' mean colour (sRGB 0..1; averaged in linear light): inside the outer outline, outside the inner."""
    outer = [f"mouth_outer_{k}" for k in range(12)]
    inner = [f"mouth_inner_{k}" for k in range(8)]
    if not all(k in portrait.points for k in outer + inner):
        return None
    h, w = portrait.rgb.shape[:2]
    mask = pv.polygon_mask(np.array([portrait.points[k] for k in outer]), w, h)
    mask &= ~pv.polygon_mask(np.array([portrait.points[k] for k in inner]), w, h)
    if mask.sum() < 20:
        return None
    return linear_to_srgb(srgb_to_linear(portrait.rgb[mask]).mean(axis=0))


def step_hits(albedo: np.ndarray, covered: np.ndarray, width: int = STEP_WIDTH) -> np.ndarray:
    """(H, W) bool: the texels of `covered` (an (H, W) bool of the texels on the skin) where the mean colour of the `width` texels
    on one side differs by more than STEP_DE (CIELAB, ΔE76) from the mean of the `width` on the other, along either axis, the
    whole window on the skin: a hard line in the albedo. Noise and pores average out over the means; a view's coverage ending
    at the hair's silhouette, a portrait's outline or an owner flip leave a line that does not."""
    lab = srgb_to_lab(np.asarray(albedo, np.float32) / (255.0 if albedo.dtype == np.uint8 else 1.0)).astype(np.float32)
    hit = np.zeros(covered.shape, bool)
    half = width // 2
    mean = ndimage.uniform_filter(lab, size=(width, width, 1), mode="nearest")   # a box of width x width texels: noise averages out
    for axis in (0, 1):
        step = np.linalg.norm(np.roll(mean, -half, axis=axis) - np.roll(mean, half, axis=axis), axis=2)
        whole = ndimage.minimum_filter1d(covered.astype(np.uint8), 2 * width, axis=axis, mode="constant") > 0
        hit |= (step > STEP_DE) & whole
    hit[:width] = hit[-width:] = False             # the rolls wrap about the picture's edge: nothing is measured there
    hit[:, :width] = hit[:, -width:] = False
    return hit & covered


def edge_steps(albedo: np.ndarray, covered: np.ndarray, exclude: np.ndarray, width: int = STEP_WIDTH) -> tuple[float, int]:
    """(share, count) of the texels of `covered` and not `exclude` that are on a hard line (`step_hits`)."""
    hit = step_hits(albedo, covered, width) & ~exclude
    return float(hit.sum()) / max(int((covered & ~exclude).sum()), 1), int(hit.sum())


def measure_albedo(albedo: np.ndarray, texels: Texels, V: np.ndarray, F: np.ndarray, regions: dict[str, np.ndarray],
                   features: dict[str, np.ndarray] | None) -> dict[str, float]:
    """What a person sees of a finished albedo (uint8 (S, S, 3), `texels` its UV layout), each measured on the texels and on no
    picture, so a bake and an older albedo are measured alike:

    - `lidDarkPct`: the share of the lids' texels farther than LASH_BAND_M plus LASH_RAMP_M from the rim that are darker than
      LINER_LEVEL of the face's skin light: what a blink closes over the eye, which must be skin (a smear of liner there reads
      as dirt);
    - `stepPct`, `stepTexels` (layouts of STEP_MIN_SIZE or more): `edge_steps` over the skin outside the face, breasts and crotch (their freckles, pores, brows,
      lids, lips, nostrils, nipples and the portrait's own outline have edges of their own, drawn on purpose): hard lines where
      views meet, or where the hair's silhouette ends what they saw: the neck, nape, ears, scalp, torso and limbs."""
    from scipy.spatial import cKDTree

    size = texels.size
    n = len(V)
    out: dict[str, float] = {}
    covered = np.zeros(size * size, bool)
    covered[texels.index] = True
    feature_v = dark_zone(V, F, regions, features) | _groups_mask(regions, ("lips", "mouth", "eyeball_l", "eyeball_r", "tongue"), n)
    if features is not None and "nostrils" in features and len(features["nostrils"]):
        feature_v |= np.linalg.norm(V - V[np.asarray(features["nostrils"], np.int64)].mean(axis=0), axis=1) < NOSTRIL_REACH_M
    exclude = np.zeros(size * size, bool)
    exclude[texels.index] = (feature_v | _groups_mask(regions, ("face", "breast_l", "breast_r", "crotch"), n))[F[texels.face]].any(axis=1)
    image = np.asarray(albedo)
    if size >= STEP_MIN_SIZE:
        out["stepPct"], out["stepTexels"] = edge_steps(image, covered.reshape(size, size), exclude.reshape(size, size))
        out["stepPct"] *= 100.0
    rows, _, dist = _rim_distance(V, F, texels, regions, features)
    if len(rows):
        flat = image.reshape(-1, 3)
        face_rows = np.flatnonzero(_groups_mask(regions, ("face",), n)[F[texels.face]].all(axis=1) & ~feature_v[F[texels.face]].any(axis=1))
        reference = float(np.median(luminance(flat[texels.index[face_rows]].astype(np.float64) / 255.0))) if len(face_rows) else 0.0
        far = dist > LASH_BAND_M + LASH_RAMP_M
        lum = luminance(flat[texels.index[rows]].astype(np.float64) / 255.0)
        out["lidDarkPct"] = 100.0 * float((far & (lum < LINER_LEVEL * reference)).sum()) / max(int(far.sum()), 1)
        out["lidTexels"] = int(far.sum())
    return out


def bake(*, vertices: np.ndarray, trust: np.ndarray, faces: np.ndarray, uvs: np.ndarray, face_uvs: np.ndarray,
         regions: dict[str, np.ndarray], tone: str, views: Sequence[View] = (), transform: np.ndarray | None = None,
         mold: tuple[np.ndarray, np.ndarray] | None = None, mold_colours: np.ndarray | None = None, size: int = SIZE,
         hair: tuple[np.ndarray, np.ndarray] | None = None, hair_tone: str = HAIR_TONE, delight: float = DELIGHT,
         landmarks: dict[str, Any] | None = None, portrait: Portrait | None = None,
         features: dict[str, np.ndarray] | None = None, premap: np.ndarray | None = None, mirrored: np.ndarray | None = None,
         twin: np.ndarray | None = None,
         progress: Progress = lambda stage, value, maximum: None, log: Callable[[str], None] = lambda text: None) -> Baked:
    """The albedo of the skin (vertices (N, 3) metres, character frame; trust (N,)) on the carrier's UVs from the views, with
    its metrics and gates.

    - `mold`: the mold's (V, F) in the character frame (occlusion, and the silhouette a view is aligned to when `landmarks`
      has no alignment for it); `mold_colours` its vertex colours (N_mold, 3) 0..1 if it has them: they colour skin the views
      do not see (or all of it without views).
    - `landmarks`: landmarks.json; its `views` alignments (grow_skeleton's, shared with the skin's keypoints; the head's for the
      head) are used as they are; a view it lacks is measured here (paint_views.align against the mold) and the metrics say
      which. Its `hair.packed` (the mold's hair faces) joins the hair solid that hides the skin.
    - `delight` (0..1): how much of each view's light is divided out (`unlight`).
    - `portrait` with `features` (carrier.features()): a close-up whose camera and warp are fitted (paint_portrait) and, when
      the fit is good, carried onto the face's texels
      (`paint_face.paint`: its texels' share, the views' level, the portrait's detail).
    - `premap` (N, 3): where each skin vertex was before the head took its proportions from the portrait (`head_map`, grow_body), the places
      the views know: the pictures show the sculpt, and the skin was matched to it there. The views are read there (each texel's position and
      normal, the skin's own depth in front of it, the lids' and lips' openings, the mold's vertex colours); the portrait, the face's
      features and everything measured on the finished skin keep `vertices`. `mirrored` (N,) marks the vertices of an ear replaced by the
      other ear mirrored: they sit on their twin's place (`twin`, the carrier's mirror), with their normals turned, so they read the colours of
      the ear the pictures show, mirrored, and take its trust's weight. Without `premap` nothing changes.
    - `hair`: the hair wearable's (V, F) in the character frame (cut from the mold). With the mold's hair faces it is the hair
      solid: no skin texel whose ray meets it first takes a colour from that view, nor one whose picture pixel shows hair
      (paint_views.hair_matte). Its vertices are coloured from the same views, alignments, gains and light removal, seen when
      nothing of the mold or the hair stands in front of them and they lie at least HAIR_CLEAR_M off the skin (the hair's
      closing surface under the scalp and its rim at the hairline see skin in the pictures) and their pixel shows hair (the
      matte, when the hair's colour can be told from the skin's) and their sample is nearer the hair's colour than the skin's;
      every other vertex takes the
      harmonic fill over the hair's own edges from the seen ones, and a piece nothing reaches (or all of it without views)
      `hair_tone`."""
    from anatomy.grow import paint_face as pf, paint_portrait as pp

    started = time.monotonic()
    V = np.asarray(vertices, np.float64)
    F = np.asarray(faces, np.int64)
    n = len(V)
    trust = np.clip(np.asarray(trust, np.float64).reshape(-1), 0, 1)
    if len(trust) != n:
        raise ValueError(f"skin.npz has {n} vertices but {len(trust)} trust values.")
    if not 0.0 <= float(delight) <= 1.0:
        raise ValueError("delight must be from 0 to 1.")
    base_tone = hex_rgb(tone)
    base_hair = hex_rgb(hair_tone)
    all_edges = edges_of(F)
    P = V
    if premap is not None:
        P = np.asarray(premap, np.float64)
        if P.shape != V.shape:
            raise ValueError(f"premap has {len(P)} vertices; the skin has {n}.")
    flip_v = np.zeros(n, bool) if mirrored is None else np.asarray(mirrored, bool)

    progress("Laying out the texels", 0, 1)
    texels = rasterise_uv(uvs, face_uvs, size)
    count = len(texels.index)
    log(f"{count:,} texels of {size * size:,} lie on the skin's UVs ({100 * count / (size * size):.1f}%).".replace(",", " "))

    inner_colour = np.full((n, 3), np.nan)
    for name, colour in INNER.items():
        if name in regions and len(regions[name]):
            inner_colour[np.asarray(regions[name], np.int64)] = hex_rgb(colour)
    inner_v = np.isfinite(inner_colour[:, 0])
    bag_v = _groups_mask(regions, ("mouth",), n) & ~inner_v       # the mouth's bag: coloured after the fill
    hidden_v = inner_v | bag_v
    face_inner = inner_v[F].all(axis=1)
    ramp = np.clip((trust - TRUST_LOW) / (TRUST_FULL - TRUST_LOW), 0, 1)
    # closed by one ring: a lone untrusted vertex in trusted skin (the solve's noise) does not punch a hole of its ring of
    # faces into every view; a region untrusted as a whole (a hand, the scalp under hair) keeps its edge
    project_w = close_rings(ramp * ramp * (3 - 2 * ramp), all_edges)
    # the face is placed on the pictures' own points (grow_skin): it is projected whatever the skin's trust in the mold says;
    # the face is its regions and the brows' zone (a brow drawn high reaches past the carrier's face region); the eyeballs and
    # the mouth's bag count as face while it is softened, so the fade is at the face's outline, not about the eyes and the
    # mouth (they are left out below)
    dark_v = dark_zone(V, F, regions, features)
    face_v = _groups_mask(regions, FACE_REGIONS, n) | dark_v | hidden_v
    face_soft = soften(face_v.astype(np.float64), all_edges, FACE_SOFTEN)
    project_w = np.maximum(project_w, np.clip(face_soft, 0, 1))
    for name in CONTINUED:
        if name in regions:
            project_w[np.asarray(regions[name], np.int64)] = 0.0
    if flip_v.any() and twin is not None:  # an ear that is its twin's mirror image is projected as its twin is
        project_w[flip_v] = project_w[np.asarray(twin, np.int64)[flip_v]]
    project_w[hidden_v] = 0.0
    progress("Laying out the texels", 1, 1)

    results: list[ViewResult] = []
    sources: list[str] = []           # how each result's alignment came: "landmarks", "measured" or "fitted" (the portrait)
    stats = {"before": float("nan"), "after": float("nan"), "pairs": 0}
    colour = np.zeros((count, 3), np.float32)
    best = np.zeros(count, np.float32)
    owner = np.full(count, -1, np.int16)
    portrait_fit: dict[str, Any] | None = None
    eyes: dict[str, Any] = {"source": "none"}
    hair_colour = hair_best = None
    hair_refs: list[tuple[np.ndarray, np.ndarray, float]] = []
    hair_lab = skin_lab = None
    hair_solid: list[tuple[np.ndarray, np.ndarray]] = []
    prepared: list[dict[str, Any]] = []
    dropped = 0
    portrait_lips = None
    face_job = face_rows = face_pos = face_nor = None
    if views and transform is None:
        raise ValueError("Views need mold.json's transform to place their cameras.")
    if portrait is not None and features is None:
        raise ValueError("A portrait needs the carrier's face features.")
    if views or portrait is not None:
        progress("Finding each texel on the skin", 0, 1)
        positions = interpolate(texels, F, P)
        vnormals = vertex_normals(V, F)
        pnormals = vertex_normals(P, F)
        pnormals[flip_v] *= -1.0      # (a mirrored ear's triangles run the other way round on its twin's place)
        normals = interpolate(texels, F, pnormals)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        tex_w = interpolate(texels, F, project_w[:, None])[:, 0]
        tex_w[face_inner[texels.face]] = 0
        # a texel on a face with a continued or hidden corner is left out, so fingers take no colour at their roots either
        tex_w[(project_w[F[texels.face]] == 0).any(axis=1)] = 0
        head_v = soften(_groups_mask(regions, ("head",), n).astype(np.float64), all_edges, HEAD_SOFTEN)
        head_t = interpolate(texels, F, head_v[:, None].astype(np.float32))[:, 0]
        dark_t = interpolate(texels, F, dark_v[:, None].astype(np.float32))[:, 0] > 0.5
        progress("Finding each texel on the skin", 1, 1)
        skin_scene = make_scene(P, F)                 # what the views' pictures show of the skin: where it was matched to the sculpt
        skin_scene_now = skin_scene if premap is None else make_scene(V, F)   # the finished skin: the portrait's, the hair's clearance
        mold_scene = make_scene(*mold) if mold is not None else None
        mold_hair = mold_hair_faces(landmarks, len(mold[1])) if mold is not None else None
        carried_hair = premap is not None and mold_hair is not None and bool(mold_hair.any())  # hair.glb moved with the head: the mold's hair is where the pictures show it
        if hair is not None and not carried_hair:
            hair_solid.append((np.asarray(hair[0], np.float64), np.asarray(hair[1], np.int64)))
        if mold_hair is not None and mold_hair.any():
            hair_solid.append((np.asarray(mold[0], np.float64), np.asarray(mold[1], np.int64)[mold_hair]))
        if hair_solid:
            offsets = np.cumsum([0] + [len(v) for v, _ in hair_solid])
            hair_scene = make_scene(np.concatenate([v for v, _ in hair_solid]),
                                    np.concatenate([f + o for (_, f), o in zip(hair_solid, offsets)]))
            log(f"Hair solid: {'hair.glb' if hair is not None and not carried_hair else ''}{' and ' if hair is not None and not carried_hair and mold_hair is not None else ''}"
                f"{f'{int(mold_hair.sum())} hair faces of the mold' if mold_hair is not None else ''}; skin behind it takes "
                "no colour from the pictures.")
        else:
            hair_scene = None
        sharp_raw = []
        for k, view in enumerate(views):
            progress("Reading the views", k, len(views))
            h, w = view.rgb.shape[:2]
            camera = pv.character_camera(view.spec, transform, w, h)
            fg, kind, _ = pv.matte(view.rgb, view.alpha)
            rays = pv.pixel_rays(camera)
            skin_depth, _ = pv.depth_map(skin_scene, camera, rays)
            mold_depth = pv.depth_map(mold_scene, camera, rays)[0] if mold_scene is not None else None
            alignment = pv.shared_alignment(landmarks, view.spec.id) if landmarks is not None else None
            head = None
            if alignment is not None:
                sources.append("landmarks")
                head = pv.shared_head_alignment(landmarks, view.spec.id)
                log(f"View {view.spec.id}: matte from {kind}; alignment from landmarks.json ({alignment['dx']:+.2f}, "
                    f"{alignment['dy']:+.2f}) px at scale {alignment['scale']:.4f}"
                    + (f", the head's ({head['dx']:+.2f}, {head['dy']:+.2f}) px at {head['scale']:.4f}." if head else "."))
            else:
                reference = np.isfinite(mold_depth) if mold_depth is not None else np.isfinite(skin_depth)
                alignment = pv.align(reference, fg)
                sources.append("measured")
                log(f"View {view.spec.id}: matte from {kind}; alignment measured here ({alignment['dx']:+.2f}, "
                    f"{alignment['dy']:+.2f}) px at scale {alignment['scale']:.4f}; contour distance {alignment['before']:.2f} "
                    f"-> {alignment['after']:.2f} px.")
            # what the openings show (an eye's white, iris and lashes' shadow; the dark between the lips) is not skin
            fg = fg & ~openings_view(P, features, camera, head or alignment, w, h)
            sharp_raw.append(pv.sharpness(view.rgb, fg))
            entry = {"view": view, "camera": camera, "alignment": alignment, "head": head, "fg": fg, "kind": kind,
                     "skin": skin_depth, "mold": mold_depth, "weights": tex_w, "id": view.spec.id, "feather": None,
                     "warp": None, "hair": None, "matte": None, "jump": None}
            if hair_scene is not None:
                hair_depth = pv.depth_map(hair_scene, camera, rays)[0]
                entry["hair"] = hair_depth
                front = np.isfinite(hair_depth) & (hair_depth < skin_depth - HAIR_FRONT_M)
                place = head or alignment
                seeds = pv.scatter_mask(front, lambda p, a=place: pv.apply_alignment(p, a, w, h), w, h,
                                        grow=max(1, int(round(w / 1024.0))))
                entry["seeds"] = seeds
                refs = _hair_refs(view.rgb, fg, seeds, w / 1024.0)
                if refs is not None:
                    hair_refs.append((refs[0], refs[1], float(seeds.sum())))
                entry["refs"] = refs
            prepared.append(entry)
            del rays
        progress("Reading the views", len(views), len(views))
        if hair_refs:
            wts = np.array([r[2] for r in hair_refs])
            hair_lab = np.average([r[0] for r in hair_refs], axis=0, weights=wts)
            skin_lab = np.average([r[1] for r in hair_refs], axis=0, weights=wts)
        for entry in prepared:
            if entry["hair"] is None:
                continue
            refs = entry["refs"] or ((hair_lab, skin_lab) if hair_lab is not None else None)
            w = entry["fg"].shape[1]
            if refs is not None and np.linalg.norm(refs[0] - refs[1]) >= HAIR_CONTRAST:
                touch = HAIR_TOUCH_M * cam.focal_px(entry["camera"]) / float(np.median(entry["hair"][np.isfinite(entry["hair"])]))
                entry["matte"] = pv.hair_matte(entry["view"].rgb, entry["fg"], entry["seeds"], refs[1], refs[0], touch)
                entry["coloured"] = True
            else:
                entry["matte"] = entry["seeds"]
        if portrait is not None:
            progress("Fitting the portrait's camera", 0, 1)
            h, w = portrait.rgb.shape[:2]
            head_ids = np.flatnonzero(_groups_mask(regions, ("head", "face", "neck"), n) & ~hidden_v)
            skin_pts = pp.skin_features(V, features)
            for side in ("R", "L"):
                # the carrier's brows on the skin's front surface (the fallback: the skeleton's face points place them better)
                for k, point in enumerate(front_surface(V, F, V[np.asarray(features.get(f"brow_{side}", []), np.int64)[:5]])):
                    skin_pts[f"brow_{side}_{k}"] = point
            matched = pf.pairs(portrait.points, pp.image_features(portrait.points), skin_pts, V, features, landmarks,
                               lambda points: front_surface(V, F, points, skin_scene_now))
            portrait_fit = pp.fit(matched["image"], matched["skin"], w, h, contour=(V, vnormals, head_ids), jaw_pairs=matched["jaw"])
            groups = ", ".join(f"{g} {v:.2f}%" for g, v in portrait_fit["warped"].items())
            log(f"Portrait: camera fitted with {portrait_fit['errorPx']:.1f} px RMS error at the face's features "
                f"({portrait_fit['errorPct']:.1f}% of the eyes' spacing), focal {portrait_fit['focalPx']:.0f} px, "
                f"{portrait_fit['pairs']} pairs ({matched['brows']} for the brows) and {portrait_fit['jawPairs']} jaw points; "
                f"after the warp the pairs lie off by {groups} of the eyes' spacing; "
                + ("used on the face." if portrait_fit["used"] else f"not used: {portrait_fit['reason']}."))
            if portrait_fit["used"]:
                camera = portrait_fit["camera"]
                rays = pv.pixel_rays(camera)
                skin_depth, _ = pv.depth_map(skin_scene_now, camera, rays)
                spacing = lambda d: 0.5 * (np.linalg.norm(d["eye_R_outer"] - d["eye_L_outer"]) + np.linalg.norm(d["eye_R_inner"] - d["eye_L_inner"]))
                scale = spacing(matched["image"]) / (1000.0 * spacing(matched["skin"]))   # the picture's pixels per millimetre at the face
                hair_pixels = None
                if hair_scene is not None:
                    hair_depth = pv.depth_map(hair_scene, camera, rays)[0]
                    front = np.isfinite(hair_depth) & (hair_depth < skin_depth - HAIR_FRONT_M)
                    hair_pixels = pv.scatter_mask(front, lambda q, wp=portrait_fit["warp"]: wp(q), w, h, grow=max(1, int(round(w / 1024.0))))
                    if hair_lab is not None and np.linalg.norm(hair_lab - skin_lab) >= HAIR_CONTRAST:
                        full_fg, _, _ = pv.matte(portrait.rgb, portrait.alpha)
                        touch = HAIR_TOUCH_M * cam.focal_px(camera) / float(np.median(hair_depth[np.isfinite(hair_depth)]))
                        hair_pixels = pv.hair_matte(portrait.rgb, full_fg, hair_pixels, skin_lab, hair_lab, touch)
                    del hair_depth
                face_job = {"fit": portrait_fit, "px_per_mm": scale, "skin_depth": skin_depth, "hair": hair_pixels, "brows": matched["brows"]}
                portrait_lips = _portrait_lips(portrait)
            progress("Fitting the portrait's camera", 1, 1)
        if face_job is not None:
            # the texels the portrait can reach: the face's front, kept with their positions and normals for `paint_face.paint`
            centre = V[np.asarray(features["nose_tip"], np.int64)].mean(axis=0)
            if premap is None:
                face_positions, face_normals = positions, normals
            else:   # the portrait is placed on the finished skin's face, not where the views read it
                face_positions = interpolate(texels, F, V)
                face_normals = interpolate(texels, F, vnormals)
                face_normals /= np.maximum(np.linalg.norm(face_normals, axis=1, keepdims=True), 1e-12)
            face_rows = np.flatnonzero((np.linalg.norm(face_positions - centre, axis=1) < FACE_REACH_M) & (face_positions[:, 2] > centre[2] - FACE_DEPTH_M))
            face_pos, face_nor = face_positions[face_rows].copy(), face_normals[face_rows].copy()
            del face_positions, face_normals
        top = max(sharp_raw) if sharp_raw and max(sharp_raw) > 0 else 1.0
        for k, e in enumerate(prepared):
            progress("Projecting the views", k, len(prepared))
            sharp = float(np.clip(sharp_raw[k] / top, 0.25, 1.0))
            r = sample_view(e["view"], e["camera"], e["alignment"], e["fg"], e["kind"], e["skin"], e["mold"], positions, normals,
                            e["weights"], sharp, delight, e["id"], e["feather"], head=e["head"], head_weight=head_t,
                            warp=e["warp"], hair_depth=e["hair"], hair_mask=e["matte"], hair_keep=dark_t, jump_px=e["jump"])
            dropped += r.hair_dropped
            log(f"View {e['id']}: sees {100 * r.seen / max(count, 1):.1f}% of the texels; {r.shading:.1f}% light divided out"
                + (f"; {r.hair_dropped} texels behind hair left out." if e["hair"] is not None else "."))
            results.append(r)
        progress("Projecting the views", len(prepared), len(prepared))
        del positions, normals
        progress("Measuring the eyes", 0, 1)
        eyes = _measure_eyes(portrait, portrait_fit, prepared, views, P, features)
        progress("Measuring the eyes", 1, 1)
        progress("Matching the views' colours", 0, 1)
        stats = match(results, count)
        for r in results:
            log(f"View {r.id}: gain {np.round(r.gain, 3).tolist()}.")
        progress("Matching the views' colours", 1, 1)
        progress("Blending", 0, 1)
        colour, best, owner = blend_bands(results, texels, F, n, all_edges,
                                          closed=face_inner[texels.face] | hidden_v[F[texels.face]].any(axis=1))
        progress("Blending", 1, 1)
        if hair is not None and views:
            hair_results = []
            hv, hf = np.asarray(hair[0], np.float64), np.asarray(hair[1], np.int64)
            hn = vertex_normals(hv, hf)
            import open3d as o3d

            clear = skin_scene_now.compute_distance(o3d.core.Tensor(hv.astype(np.float32))).numpy() >= HAIR_CLEAR_M
            log(f"Hair: {100 * float((~clear).mean()):.1f}% of its vertices lie within {HAIR_CLEAR_M * 1000:.0f} mm of the skin "
                "and take the seen hair's colour instead of the pictures'.")
            for k in range(len(views)):
                e = prepared[k]
                progress("Colouring the hair", k, len(views))
                sharp = float(np.clip(sharp_raw[k] / top, 0.25, 1.0))
                front = e["hair"] if e["mold"] is None else np.minimum(e["hair"], e["mold"])
                # the hair takes only the pixels that show hair, when the pictures' hair could be told from the skin
                not_hair = ~e["matte"] if e.get("coloured") else None
                r = sample_view(e["view"], e["camera"], e["head"] or e["alignment"], e["fg"], e["kind"], front, None, hv, hn,
                                clear.astype(np.float32), sharp, delight, e["id"], HAIR_EDGE_PX * e["fg"].shape[1] / 1024.0,
                                hair_mask=not_hair)
                r.gain = results[k].gain.copy()
                if hair_lab is not None and len(r.index) and np.linalg.norm(hair_lab - skin_lab) >= HAIR_FILTER_DE:
                    # a hair vertex takes hair's colour only: a sample nearer the skin's colour shows skin behind the hair (when
                    # the two are far enough apart to tell; otherwise every sample on the hair counts)
                    lab = srgb_to_lab(r.colour)
                    hairy = np.linalg.norm(lab - hair_lab, axis=1) < np.linalg.norm(lab - skin_lab, axis=1)
                    r.index, r.colour, r.weight = r.index[hairy], r.colour[hairy], r.weight[hairy]
                hair_results.append(r)
            hair_colour, hair_best, _ = blend(hair_results, len(hv), HAIR_BLEND_POWER)
            progress("Colouring the hair", len(views), len(views))

    progress("Filling what no view saw", 0, 2)
    confidence = np.clip(best.astype(np.float64) / CONFIDENT, 0, 1)
    painted = best > WEIGHT_MIN
    confidence[~painted] = 0
    num, den, tot = splat_to_vertices(texels, F, n, colour.astype(np.float64), confidence)
    known = (den > VERTEX_KNOWN * np.maximum(tot, 1e-12)) & (tot > 0) & ~hidden_v
    vcol = np.divide(num, den[:, None], out=np.zeros_like(num), where=den[:, None] > 0)
    mold_used = 0
    if mold_colours is not None and mold is not None:
        from scipy.spatial import cKDTree

        tree = cKDTree(np.asarray(mold[0], np.float64))
        dist, nearest = tree.query(P)   # (the sculpt's colours at the sculpt's place)
        take = ~known & ~hidden_v & (project_w > 0) & (dist < 0.01)
        vcol[take] = np.asarray(mold_colours, np.float64)[nearest[take]]
        known |= take
        mold_used = int(take.sum())
    keep_edges = all_edges[~(inner_v[all_edges[:, 0]] | inner_v[all_edges[:, 1]])]
    # the lids' liner is not skin: what the pictures never showed of the lids (under the eyeballs' openings, the part a blink
    # closes) is filled from the lid skin about it, not from the liner at the rim
    lid_v = _groups_mask(regions, ("eye_l", "eye_r"), n)
    fill_known = known
    face_only = known & _groups_mask(regions, ("face",), n) & ~lid_v
    if lid_v.any() and face_only.sum() > 20:
        reference = float(np.median(luminance(vcol[face_only])))
        liner_v = lid_v & known & (luminance(vcol) < LINER_LEVEL * reference)
        fill_known = known & ~liner_v
    field_v = harmonic_fill(n, keep_edges, fill_known, vcol, base_tone)
    # the skin's cavities: the mouth's bag darkens from the lips' seam inward, the nostrils' insides by how closed they are
    face_known = known & _groups_mask(regions, ("face",), n)
    skin_level = np.median(field_v[face_known], axis=0) if face_known.sum() > 20 else \
        (np.median(field_v[known], axis=0) if known.any() else base_tone)
    cavity = cavity_colour(skin_level)
    cavity_v = np.zeros(n)
    if bag_v.any():
        rings = rings_from(all_edges, n, bag_v | ~inner_v, ~bag_v & ~inner_v, MOUTH_RINGS + 1)
        cavity_v[bag_v] = np.clip(rings[bag_v] / MOUTH_RINGS, 0, 1)
    nostril_open = None
    if features is not None and "nostrils" in features and len(features["nostrils"]):
        centre = V[np.asarray(features["nostrils"], np.int64)].mean(axis=0)
        near = np.flatnonzero((np.linalg.norm(V - centre, axis=1) < NOSTRIL_REACH_M) & ~hidden_v & ~known)
        if len(near):
            nostril_open = openness(make_scene(V, F), V[near], vertex_normals(V, F)[near])
            cavity_v[near] = np.clip((OPEN_FULL - nostril_open) / (OPEN_FULL - OPEN_DEEP), 0, 1)
    field_v = field_v * (1 - cavity_v[:, None]) + cavity[None] * cavity_v[:, None]
    field_v[inner_v] = inner_colour[inner_v]
    progress("Filling what no view saw", 1, 2)
    field_t = interpolate(texels, F, field_v.astype(np.float32))
    alpha = confidence.astype(np.float32)[:, None]
    final = colour * alpha + field_t * (1 - alpha)
    inner_t = face_inner[texels.face] | hidden_v[F[texels.face]].all(axis=1)
    final[inner_t] = field_t[inner_t]
    lid_changed = _lids(final, field_t, texels, V, F, regions, features, eyes)
    face_painted = None
    if face_job is not None:
        # the eyeballs, the mouth's bag and the nostrils' insides: by the share of a texel's corners on them, from 0.95 of them (the
        # lips' edge faces, which the views leave pale, take the portrait's seam and lip)
        hidden_t = interpolate(texels, F, hidden_v[:, None].astype(np.float32))[:, 0]
        cavity_t = interpolate(texels, F, (cavity_v > 0)[:, None].astype(np.float32))[:, 0]
        excluded = np.clip((np.maximum(hidden_t, cavity_t) - 0.95) / 0.05, 0.0, 1.0)
        excluded[inner_t] = 1.0
        excluded = excluded[face_rows]
        face_painted = pf.paint(rgb=portrait.rgb, points=portrait.points, fit=face_job["fit"], px_per_mm=face_job["px_per_mm"],
                                positions=face_pos, normals=face_nor, skin_depth=face_job["skin_depth"], excluded=excluded,
                                base=final[face_rows], delight=float(delight), hair=face_job["hair"], log=log)
        final[face_rows] = face_painted["colour"]
        face_normal = None
        if portrait.normal_rgb is not None:
            face_normal = pf.project_normal(
                normal_rgb=portrait.normal_rgb, fit=face_job["fit"], q=face_painted["q"], share=face_painted["share"],
                texels=texels, face_rows=face_rows, face_normals=face_nor, V=V, F=F, uvs=uvs, face_uvs=face_uvs, vnormals=vnormals,
            )
            log("Portrait AI normal detail projected onto the face UV (face.normal.png, 2048 px).")
    else:
        face_normal = None
    progress("Filling what no view saw", 2, 2)

    hair_colours = None
    hair_seen_pct = 0.0
    if hair is not None:
        hv, hf = np.asarray(hair[0], np.float64), np.asarray(hair[1], np.int64)
        if hair_best is not None:
            seen = hair_best > WEIGHT_MIN
            hair_field = harmonic_fill(len(hv), edges_of(hf), seen, hair_colour.astype(np.float64), base_hair)
            hair_seen_pct = 100.0 * float(seen.sum()) / max(len(hv), 1)
        else:
            hair_field = np.tile(base_hair, (len(hv), 1))
        hair_colours = np.clip(np.round(hair_field * 255), 0, 255).astype(np.uint8)
        log(f"Hair: {hair_seen_pct:.1f}% of its {len(hv)} vertices coloured from the views, the rest filled from them.")

    progress("Writing the map", 0, 1)
    image = np.zeros((size * size, 3), np.float32)
    image[texels.index] = final
    covered = np.zeros(size * size, bool)
    covered[texels.index] = True
    image = gutter(image.reshape(size, size, 3), covered.reshape(size, size))
    albedo = np.clip(np.round(image * 255), 0, 255).astype(np.uint8)
    seam_mean, seam_p95, seams = seam_error(albedo.astype(np.float32) / 255.0, uvs, F, face_uvs)
    progress("Writing the map", 1, 1)

    # ---------------- what proves the bake: each a number measured here
    progress("Measuring the bake", 0, 1)
    painted_pct = 100.0 * float(painted.sum()) / max(count, 1)
    tex_rgb = albedo.reshape(-1, 3)[texels.index].astype(np.float64) / 255.0
    sure = confidence >= 0.5
    level = {}
    view_results = [r for r in results if r.id != "portrait"]
    raws = [r.raw for r in view_results if r.raw is not None]
    if raws and sure.any():
        raw_rgb = np.concatenate([c for c, _ in raws]).astype(np.float64)
        raw_w = np.concatenate([w_ for _, w_ in raws]).astype(np.float64)
        pic_lum = luminance(raw_rgb)
        skin_t = sure & ~_groups_mask(regions, ("lips", "eye_l", "eye_r"), n)[F[texels.face]].any(axis=1)
        alb_lum = luminance(tex_rgb[skin_t])
        level = {"pictures": weighted_quantile(pic_lum, raw_w, 0.5), "picturesUpper": weighted_quantile(pic_lum, raw_w, 0.9),
                 "albedo": float(np.median(alb_lum)), "albedoUpper": float(np.percentile(alb_lum, 90))}
        level["ratio"] = level["albedo"] / max(level["pictures"], 1e-6)
        level["ratioUpper"] = level["albedo"] / max(level["picturesUpper"], 1e-6)
        to8 = lambda c: np.round(np.asarray(c) * 255).astype(int).tolist()
        log(f"Skin level: the pictures' skin median {to8(np.median(raw_rgb, axis=0))}, 90th percentile "
            f"{to8(np.percentile(raw_rgb, 90, axis=0))}; the albedo's median {to8(np.median(tex_rgb[skin_t], axis=0))} "
            f"({level['ratio']:.2f} of the pictures' median luminance, {level['ratioUpper']:.2f} of their 90th percentile).")
    step_mean = step_p95 = float("nan")
    if results:
        step_mean, step_p95, _ = owner_step(albedo.astype(np.float32) / 255.0, texels, owner, painted & (owner >= 0), F, V)
    hair_share = None
    if hair_lab is not None and sure.any():
        exempt = dark_zone(V, F, regions, features) | _groups_mask(regions, ("lips", "mouth"), n) | hidden_v | (cavity_v > 0)
        if hair_solid:
            from scipy.spatial import cKDTree

            # the skin the hair could have coloured: within HAIR_NEAR_M of the hair solid
            solid = np.concatenate([v[np.unique(f)] for v, f in hair_solid])
            exempt |= cKDTree(solid).query(V)[0] > HAIR_NEAR_M
        on = sure & ~exempt[F[texels.face]].any(axis=1)
        if on.any():
            lab = srgb_to_lab(tex_rgb[on])
            skin_ref = np.median(lab, axis=0)
            hair_share = 100.0 * float(np.mean(np.linalg.norm(lab - hair_lab, axis=1) < np.linalg.norm(lab - skin_ref, axis=1)))
    lips_de = None
    if portrait_lips is not None and features is not None:
        lip_v = _lip_mask(V, regions, features)
        lip_t = lip_v[F[texels.face]].all(axis=1)
        if lip_t.sum() > 20:
            baked_lips = linear_to_srgb(srgb_to_linear(tex_rgb[lip_t]).mean(axis=0))
            lips_de = float(delta_e(baked_lips, portrait_lips))
            log(f"Lips: the albedo's {np.round(baked_lips * 255).astype(int).tolist()} against the portrait's "
                f"{np.round(portrait_lips * 255).astype(int).tolist()} ({lips_de:.1f} ΔE).")
    face_tri_density = None
    if "face" in regions and len(regions["face"]):
        face_faces = _groups_mask(regions, ("face",), n)[F].all(axis=1)
        if face_faces.any():
            tri = V[F[face_faces]]
            area3 = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum() * 1e6      # mm²
            px = uv_pixels(uvs, size)[np.asarray(face_uvs, np.int64)][face_faces]
            area2 = 0.5 * np.abs((px[:, 1, 0] - px[:, 0, 0]) * (px[:, 2, 1] - px[:, 0, 1]) - (px[:, 2, 0] - px[:, 0, 0]) * (px[:, 1, 1] - px[:, 0, 1])).sum()
            face_tri_density = (float(np.sqrt(area2 / max(area3, 1e-9))), 100.0 * float(face_faces[texels.face].mean()))
    seen_albedo = measure_albedo(albedo, texels, V, F, regions, features) if (views or portrait is not None) else {}
    progress("Measuring the bake", 1, 1)

    metrics: list[dict[str, Any]] = []
    gates: list[dict[str, Any]] = []
    _metric(metrics, "views", "Views used", len(view_results), "", "views")
    _metric(metrics, "painted", "Texels painted from views", painted_pct, "%", "coverage")
    _metric(metrics, "filled", "Texels filled", 100.0 - painted_pct, "%", "coverage")
    if hair is not None:
        _metric(metrics, "hairPainted", "Hair vertices coloured from views", hair_seen_pct, "%", "coverage")
    _metric(metrics, "moldColoured", "Skin vertices coloured from the mold", mold_used, "", "coverage")
    if premap is not None:
        shift = np.linalg.norm(P - V, axis=1) * 1000.0
        _metric(metrics, "premapMean", "Views read where the skin was before the head map: mean distance from where it is now", float(shift[~flip_v].mean()), "mm", "coverage")
        _metric(metrics, "premapMax", "Views read where the skin was before the head map: greatest distance, an ear mirrored aside", float(shift[~flip_v].max()), "mm", "coverage")
        _metric(metrics, "mirroredVertices", "Skin vertices of an ear that reads its twin's colours mirrored", int(flip_v.sum()), "", "coverage")
    _metric(metrics, "delight", "Light removal asked for", float(delight), "", "light")
    if results:
        removed = float(np.average([r.shading for r in results], weights=[max(r.seen, 1) for r in results]))
        _metric(metrics, "lightRemoved", "Light divided out of the views (mean)", removed, "%", "light")
    if level:
        _metric(metrics, "skinLevel", "Albedo's skin median against the pictures' skin median (luminance)", level["ratio"], "",
                "light")
        _metric(metrics, "skinLevelUpper", "Albedo's skin median against the pictures' lit skin (90th percentile)",
                level["ratioUpper"], "", "light")
    shared = sum(1 for src in sources if src == "landmarks")
    if view_results:
        _metric(metrics, "alignmentShared", "Views aligned as landmarks.json says (the rest measured here)", shared, "", "alignment")
    shares = np.bincount(owner[owner >= 0].astype(np.int64), minlength=len(results)) if len(results) else np.zeros(0)
    for v, r in enumerate(results):
        _metric(metrics, f"share.{r.id}", f"Share of view {r.id}", 100.0 * float(shares[v]) / max(count, 1), "%", "views")
        if r.id == "portrait":
            continue
        _metric(metrics, f"shift.{r.id}", f"Alignment shift of view {r.id}",
                float(np.hypot(r.alignment["dx"], r.alignment["dy"])), "px", "alignment")
        _metric(metrics, f"scale.{r.id}", f"Alignment scale of view {r.id}", float(r.alignment["scale"]), "", "alignment")
        if sources[v] == "measured":
            _metric(metrics, f"contour.{r.id}", f"Contour distance of view {r.id} after alignment", float(r.alignment["after"]),
                    "px", "alignment")
    if results and any(e["hair"] is not None for e in prepared):
        total = sum(r.seen + r.hair_dropped for r in results)
        _metric(metrics, "hairHidden", "Samples left out because hair stands in front of the skin",
                100.0 * dropped / max(total, 1), "%", "hair")
    if hair_share is not None:
        _metric(metrics, "hairOnSkin", "Skin texels near the hair that are hair-coloured (brows, lids and lips aside)", hair_share,
                "%", "hair")
    _metric(metrics, "eyesMeasured", "Eye colours measured (1 from the portrait, 2 from the front view, 0 none)",
            {"portrait": 1, "view": 2}.get(eyes["source"], 0), "", "eyes")
    if "irisShare" in eyes:
        _metric(metrics, "irisShare", "Iris width (share of the eye's width)", 100.0 * eyes["irisShare"], "%", "eyes")
    if "irisDelta" in eyes:
        _metric(metrics, "irisDelta", "Iris colour difference between the eyes", eyes["irisDelta"], "ΔE", "eyes")
    if "eyesDelta" in eyes:
        _metric(metrics, "eyesDelta", "Iris colour difference between the portrait and the front view", eyes["eyesDelta"], "ΔE",
                "eyes")
    if portrait_fit is not None:
        _metric(metrics, "portraitError", "Portrait camera's error at the face's features (share of the eyes' spacing)",
                portrait_fit["errorPct"], "%", "portrait")
        _metric(metrics, "portraitErrorAll", "Portrait camera's error at every pair (share of the eyes' spacing)",
                portrait_fit["errorAllPct"], "%", "portrait")
        for g, value in portrait_fit["groups"].items():
            _metric(metrics, f"portraitGroup.{g}", f"Portrait camera's error at the {g} (share of the eyes' spacing)", value,
                    "%", "portrait")
        for g, value in portrait_fit["warped"].items():
            _metric(metrics, f"portraitWarped.{g}", f"Portrait's error at the {g} after the warp (share of the eyes' spacing)",
                    value, "%", "portrait")
        _metric(metrics, "portraitWarpMax", "Largest move of the portrait's warp (share of the eyes' spacing)",
                portrait_fit["warpMaxPct"], "%", "portrait")
        _metric(metrics, "portraitUsed", "Portrait used on the face", int(portrait_fit["used"]), "", "portrait")
    if face_painted is not None:
        face_tri = _groups_mask(regions, ("face",), n)[F].all(axis=1)
        carried = np.zeros(count, np.float32)
        carried[face_rows] = face_painted["share"]
        _metric(metrics, "faceCarried", "Face texels decided by the portrait", 100.0 * float((carried[face_tri[texels.face]] > 0.5).mean()), "%", "portrait")
        _metric(metrics, "faceGain", "Portrait's brightness against the views' (mean gain of its channels)", float(np.mean(face_painted["gain"])), "", "portrait")
    if face_tri_density is not None:
        _metric(metrics, "faceTexelsPerMm", "Texels per millimetre on the face (the carrier's UVs)", face_tri_density[0], "", "portrait")
        _metric(metrics, "faceAtlasShare", "The face's share of the painted texels", face_tri_density[1], "%", "portrait")
    if lips_de is not None:
        _metric(metrics, "lipsDelta", "Lips' colour from the portrait's lips", lips_de, "ΔE", "portrait")
    if "stepPct" in seen_albedo:
        _metric(metrics, "stepPct", "Skin texels on a hard line in the albedo", seen_albedo["stepPct"], "%", "seams")
    if "lidDarkPct" in seen_albedo:
        _metric(metrics, "lidDarkPct", "Texels of the lid past the lash line darker than the skin", seen_albedo["lidDarkPct"], "%", "eyes")
    _metric(metrics, "viewDeltaBefore", "Colour difference between overlapping views before matching", stats["before"], "ΔE", "colour")
    _metric(metrics, "viewDelta", "Colour difference between overlapping views", stats["after"], "ΔE", "colour")
    if results:
        _metric(metrics, "ownerDelta", "Colour step across view-owner boundaries (mean)", step_mean, "ΔE", "seams")
        _metric(metrics, "ownerDeltaP95", "Colour step across view-owner boundaries (95th percentile)", step_p95, "ΔE", "seams")
    _metric(metrics, "seamDelta", "Colour step across UV seams (mean)", seam_mean, "ΔE", "seams")
    _metric(metrics, "seamDeltaP95", "Colour step across UV seams (95th percentile)", seam_p95, "ΔE", "seams")
    _metric(metrics, "seconds", "Time", time.monotonic() - started, "s", "time")
    _gate(gates, "seams", "Colour step across UV seams", seam_mean <= GATE_SEAM_DE, seam_mean, GATE_SEAM_DE, "ΔE", "<=",
          "A seam shows where the fill or the views disagree across a UV cut.")
    if view_results:
        _gate(gates, "painted", "Texels painted from views", painted_pct >= GATE_PAINTED_PCT, painted_pct, GATE_PAINTED_PCT, "%",
              ">=", "Too little of the skin was seen: the views may not match the sculpt's frame, or their mattes are wrong.")
        if np.isfinite(stats["after"]):
            _gate(gates, "viewDelta", "Colour difference between overlapping views", stats["after"] <= GATE_VIEW_DE,
                  stats["after"], GATE_VIEW_DE, "ΔE", "<=", "The views disagree about the same skin: lighting or drawing differs.")
    if level:
        _gate(gates, "skinLevel", "Albedo's skin as light as the pictures' skin", level["ratio"] >= GATE_LEVEL, level["ratio"],
              GATE_LEVEL, "", ">=", "The albedo came out darker than the pictures' skin: the light was not divided out against "
              "the lit skin, or shadow and hair were baked in.")
    if results and np.isfinite(step_p95):
        _gate(gates, "ownerDelta", "Colour step across view-owner boundaries", step_p95 <= GATE_OWNER_DE, step_p95, GATE_OWNER_DE,
              "ΔE", "<=", "Patches show where one view's colour gives way to another's: the views' levels were not blended.")
    if hair_share is not None:
        _gate(gates, "hairOnSkin", "Skin without the hair's colour", hair_share <= GATE_HAIR_PCT, hair_share, GATE_HAIR_PCT, "%",
              "<=", "Hair in the pictures coloured the skin behind it: the hair solid or the pictures' hair was not found.")
    if lips_de is not None:
        _gate(gates, "lipsDelta", "Lips coloured as the portrait's", lips_de <= GATE_LIPS_DE, lips_de, GATE_LIPS_DE, "ΔE", "<=",
              "The portrait's lips did not land on the skin's lips: its camera or warp is off.")
    if "stepPct" in seen_albedo:
        _gate(gates, "steps", "Skin without hard lines", seen_albedo["stepPct"] <= GATE_STEP_PCT, seen_albedo["stepPct"], GATE_STEP_PCT, "%",
              "<=", "A view's coverage, the portrait's outline or the hair's silhouette left a line in the colour: a patch shows there.")
    if "lidDarkPct" in seen_albedo:
        _gate(gates, "lidDark", "Lids closed over the eye are skin", seen_albedo["lidDarkPct"] <= GATE_LID_DARK_PCT, seen_albedo["lidDarkPct"],
              GATE_LID_DARK_PCT, "%", "<=", "The portrait's liner or lashes were baked past the lash line: a blink shows a smear.")
    if portrait_fit is not None and portrait_fit["used"] and "brows" in portrait_fit["warped"]:
        _gate(gates, "browPlace", "Portrait's brows on the skin's brow line", portrait_fit["warped"]["brows"] <= GATE_BROW_PCT,
              portrait_fit["warped"]["brows"], GATE_BROW_PCT, "%", "<=",
              "The drawn brows do not land on the skin's brow ridge: they are smeared, doubled or shifted against it.")
    summary = {"views": len(view_results), "painted": painted_pct, "viewDelta": stats["after"], "seamDelta": seam_mean,
               "hair": None if hair is None else hair_seen_pct,
               "portrait": None if portrait_fit is None else {k: v for k, v in portrait_fit.items() if k not in ("camera", "warp")},
               "alignment": {r.id: {**r.alignment, "source": sources[v]} for v, r in enumerate(results) if r.id != "portrait"},
               "seconds": time.monotonic() - started}
    summary["eyes"] = eyes
    summary["face"] = None if face_painted is None else {"carried": face_painted["carried"], "gain": [float(g) for g in face_painted["gain"]]}
    return Baked(albedo, metrics, gates, summary, hair_colours, eyes, face_normal)
