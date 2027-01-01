"""Procedural skin maps for the human body, from the body's own regions and the `skin` dials: no picture is involved.

`SkinTexture(positions_mm, normals, faces, uv, tiles, labels, names, dials, size, seed)` prepares the per-vertex region
attributes (what each region of the body does to colour, pores, roughness and so on, blended over the mesh) and the seeded
moles; `.tile(tile)` rasterizes one UDIM tile and returns its maps as a `Tile`:

- albedo (8-bit sRGB), from a two-layer skin model: melanin in the epidermis and haemoglobin in the dermis. `colour_table()`
  integrates the layers' absorption over the visible spectrum to linear sRGB once (melanin x haemoglobin → colour); the
  texel's melanin and haemoglobin are the dials, shifted by its region and by 3D noise evaluated at its position on the body
  (so nothing shows a UV seam): mottling, freckles, moles, faint veins, blush.
- height in millimetres (pores from cellular noise by region, skin lines, lip furrows, Montgomery's tubercles on the areola,
  creases over joints), written as the 16-bit displacement and, by its gradient along the texture axes, as the tangent-space
  normal (OpenGL convention: +Y is up the image, which is where three.js and glTF read it).
- roughness (the dial, lower where skin is oily and on lips and mucosa, higher on palms, soles, knees and elbows) and
  subsurface (a red scatter colour × a weight that is high where skin is thin).

Every chart is padded by `PAD` texels (the nearest chart texel carried outward) so mip-maps and filtering show no seams. All
randomness derives from `seed` and the `skin_seed` dial: the same inputs give the same bytes.

Sources of the optical model: the two-layer scheme and the melanin law (μa = 6.6e11 λ^-3.33 cm^-1) after Jacques, "Optical
properties of biological tissues" (2013) and Donner and Jensen, "A spectral BSSRDF for shading human skin" (2006); the
haemoglobin extinction is a rounded table of Prahl's oxyhaemoglobin compilation (omlc.org/spectra/hemoglobin); the colour
matching functions are the multi-lobe fit of Wyman, Sloan and Shirley (2013) to CIE 1931; the light is a 6504 K blackbody.
"""
from __future__ import annotations

import functools
import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np

FIRST_TILE = 1001
PAD = 10
DISPLACEMENT_MM = 0.15  # one displacement unit (32767 steps either side of 32768) in millimetres
NORMAL_GAIN = 1.5  # a normal map is a look, not a measurement: slopes are exaggerated a little
TABLE = 64
# a fixed grade on the model's linear colour: the unmodelled chromophores and the cool light skin scatters, fitted so a light
# skin lands near measured reflectance (about sRGB 225, 175, 150 at the default dials)
GRADE = np.array([1.0, 0.80, 0.95])

# the dial ids this module reads (dials/skin.json)
SKIN_DIALS = ("melanin", "haemoglobin", "undertone", "blush", "freckles", "moles", "pore_scale", "pore_depth", "roughness",
              "oiliness", "veins", "areola_tone", "nipple_tone", "lip_tone", "genital_tone", "skin_seed")

# a tint on the linear colour per undertone
UNDERTONES = {"cool": (0.97, 0.99, 1.04), "neutral": (1.0, 1.0, 1.0), "warm": (1.04, 1.0, 0.93), "olive": (0.97, 1.02, 0.88)}

# what a region does, per vertex (blended over the mesh), in this order
ATTRS = ("mel_mul", "dmel", "dhb", "blushw", "rough", "oil", "thin", "pores", "pdepth", "furrow", "tubercle", "crease",
         "freckle", "vein")
_BASE = {"mel_mul": 1.0, "thin": 0.25, "pores": 0.7, "pdepth": 0.5}
NO_MOLES = {"palm", "sole", "lips", "nipple", "areola", "genital_mucosa", "genital_skin", "anus", "nail", "eyelid", "navel",
            "scalp", "perineum"}


def skin_dials(values: Mapping[str, Any]) -> dict[str, Any]:
    """The skin group's values out of a resolved dial set (`Resolved.dials`)."""
    missing = [d for d in SKIN_DIALS if d not in values]
    if missing:
        raise ValueError(f"The skin dials {', '.join(missing)} are missing.")
    out = {d: values[d] for d in SKIN_DIALS}
    if out["undertone"] not in UNDERTONES:
        raise ValueError(f"undertone must be one of {', '.join(UNDERTONES)}, not {out['undertone']!r}.")
    for d in SKIN_DIALS:
        if d != "undertone":
            out[d] = float(out[d])
    return out


# ---------------------------------------------------------------- the colour table

# oxyhaemoglobin molar extinction (cm^-1 / M) at a few wavelengths (nm), interpolated in the logarithm
_HB = ((400, 1.5e5), (420, 4.8e5), (450, 62816), (500, 20932), (540, 53412), (560, 32613), (577, 44480), (600, 3200),
       (650, 368), (700, 290))


def _lobe(w: np.ndarray, mu: float, s1: float, s2: float) -> np.ndarray:
    s = np.where(w < mu, s1, s2)
    return np.exp(-0.5 * ((w - mu) / s) ** 2)


def _cie(w: np.ndarray) -> np.ndarray:
    """CIE 1931 colour matching functions (Wyman et al. 2013), (len(w), 3)."""
    x = 1.056 * _lobe(w, 599.8, 37.9, 31.0) + 0.362 * _lobe(w, 442.0, 16.0, 26.7) - 0.065 * _lobe(w, 501.1, 20.4, 26.2)
    y = 0.821 * _lobe(w, 568.8, 46.9, 40.5) + 0.286 * _lobe(w, 530.9, 16.3, 31.1)
    z = 1.217 * _lobe(w, 437.0, 11.8, 36.0) + 0.681 * _lobe(w, 459.0, 26.0, 13.8)
    return np.stack([x, y, z], axis=1)


_XYZ_TO_RGB = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])


def _reflectance_rgb(melanin: np.ndarray, blood: np.ndarray) -> np.ndarray:
    """Linear sRGB of a skin of the given melanin and haemoglobin axes (arrays broadcast; each 0..1) → (..., 3)."""
    w = np.arange(400.0, 701.0, 5.0)
    eps = np.exp(np.interp(w, [p[0] for p in _HB], [math.log(p[1]) for p in _HB]))
    mu_blood = eps * math.log(10) * 150.0 / 64500.0  # cm^-1 of whole blood (150 g/L, 64500 g/mol)
    mu_mel = 6.6e11 * w ** -3.33  # cm^-1 in a melanosome
    m, h = np.asarray(melanin, np.float64)[..., None], np.asarray(blood, np.float64)[..., None]
    volume = 0.01 + 0.37 * m ** 1.3  # melanosome volume fraction of the epidermis
    epidermis = np.exp(-mu_mel * volume * 0.008)  # one pass through the thin melanised layer
    fraction = 0.003 + 0.06 * h  # blood volume fraction of the dermis
    scatter = 0.80 + 0.15 * (w - 400.0) / 300.0  # the dermis scatters red further than blue
    dermis = scatter * np.exp(-(mu_blood * fraction + 0.3) * 0.045)
    spectrum = epidermis ** 2 * (0.9 * dermis + 0.1)  # in and out through the epidermis; 0.1 is light scattered back before the blood
    light = 1.0 / np.expm1(1.4388e7 / (w * 6504.0)) / w ** 5
    cmf = _cie(w) * light[:, None]
    white = cmf.sum(axis=0)
    xyz = (spectrum @ cmf) / white[1]
    rgb = xyz @ _XYZ_TO_RGB.T
    flat = (cmf.sum(axis=0) / white[1]) @ _XYZ_TO_RGB.T  # a perfect white reflector must stay (1, 1, 1)
    return np.clip(rgb / flat * GRADE, 0.0, 1.0)


@functools.lru_cache(maxsize=1)
def colour_table() -> np.ndarray:
    """(TABLE, TABLE, 3) float32 linear sRGB: axis 0 melanin 0..1, axis 1 haemoglobin 0..1."""
    m, h = np.meshgrid(np.linspace(0, 1, TABLE), np.linspace(0, 1, TABLE), indexing="ij")
    return _reflectance_rgb(m, h).astype(np.float32)


def lookup(table: np.ndarray, melanin: np.ndarray, blood: np.ndarray) -> np.ndarray:
    """Bilinear lookup of the colour table at melanin and haemoglobin arrays (0..1) → (..., 3) float32."""
    n = table.shape[0] - 1
    u = np.clip(melanin, 0, 1) * n
    v = np.clip(blood, 0, 1) * n
    u0 = np.minimum(u.astype(np.int32), n - 1)
    v0 = np.minimum(v.astype(np.int32), n - 1)
    fu, fv = (u - u0)[..., None], (v - v0)[..., None]
    return (table[u0, v0] * (1 - fu) * (1 - fv) + table[u0 + 1, v0] * fu * (1 - fv) + table[u0, v0 + 1] * (1 - fu) * fv
            + table[u0 + 1, v0 + 1] * fu * fv)


def srgb(linear: np.ndarray) -> np.ndarray:
    """Linear → sRGB transfer, 0..1."""
    x = np.clip(linear, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


# ---------------------------------------------------------------- noise at a 3D position

def _mix(h: np.ndarray) -> np.ndarray:
    h = h ^ (h >> np.uint32(16))
    h = h * np.uint32(0x7FEB352D)
    h = h ^ (h >> np.uint32(15))
    h = h * np.uint32(0x846CA68B)
    return h ^ (h >> np.uint32(16))


def _lattice(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray, salt: int) -> np.ndarray:
    return _mix(ix.astype(np.uint32) * np.uint32(73856093) ^ iy.astype(np.uint32) * np.uint32(19349663)
                ^ iz.astype(np.uint32) * np.uint32(83492791) ^ np.uint32(salt & 0xFFFFFFFF))


def _unit(h: np.ndarray) -> np.ndarray:
    return (h >> np.uint32(8)).astype(np.float32) * np.float32(1.0 / 16777216.0)


def value_noise(p: np.ndarray, cell: float, salt: int) -> np.ndarray:
    """Smooth lattice noise in [-1, 1] at points p (n, 3) mm, one lattice cell being `cell` mm."""
    q = p / np.float32(cell)
    i = np.floor(q)
    f = q - i
    f = f * f * (3 - 2 * f)
    i = i.astype(np.int64)
    out = 0.0
    for dx, dy, dz in itertools.product((0, 1), repeat=3):
        v = _unit(_lattice(i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz, salt))
        wx = f[:, 0] if dx else 1 - f[:, 0]
        wy = f[:, 1] if dy else 1 - f[:, 1]
        wz = f[:, 2] if dz else 1 - f[:, 2]
        out = out + v * wx * wy * wz
    return out * 2 - 1


def fbm(p: np.ndarray, cell: float, octaves: int, salt: int) -> np.ndarray:
    """Fractal sum of value noise (each octave half the cell and half the weight), in about [-1, 1]."""
    total, weight, amp = 0.0, 0.0, 1.0
    for o in range(octaves):
        total = total + amp * value_noise(p, cell / (2 ** o), salt + 101 * o)
        weight += amp
        amp *= 0.5
    return total / weight


def cellular(p: np.ndarray, cell: float, presence: np.ndarray, salt: int) -> tuple[np.ndarray, np.ndarray]:
    """Worley noise: one jittered feature point per `cell` mm cube, present where its random draw is below `presence` (per
    point). Returns the distance in mm to the nearest present feature point (9 cells when none is near) and that cell's random
    value in [0, 1)."""
    q = p / np.float32(cell)
    i = np.floor(q)
    f = q - i
    i = i.astype(np.int64)
    best = np.full(len(p), 81.0, np.float32)
    ident = np.zeros(len(p), np.float32)
    for dx, dy, dz in itertools.product((-1, 0, 1), repeat=3):
        h = _lattice(i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz, salt)
        there = _unit(_mix(h + np.uint32(3))) < presence
        jx, jy, jz = _unit(_mix(h + np.uint32(0x9E37))), _unit(_mix(h + np.uint32(0x79B9))), _unit(_mix(h + np.uint32(0x7F4A)))
        d2 = (dx + jx - f[:, 0]) ** 2 + (dy + jy - f[:, 1]) ** 2 + (dz + jz - f[:, 2]) ** 2
        d2 = np.where(there, d2, 81.0)
        closer = d2 < best
        best = np.where(closer, d2, best)
        ident = np.where(closer, _unit(h), ident)
    return np.sqrt(best) * np.float32(cell), ident


def smoothstep(a: float, b: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- regions

def region_rows(d: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    """What each region does (the ATTRS it sets; the rest stay at the base), from the dials."""
    a, n, lip, gen = d["areola_tone"], d["nipple_tone"], d["lip_tone"], d["genital_tone"]
    return {
        "skin": {},
        "scalp": {"mel_mul": 0.9, "dhb": -0.04, "oil": 0.3, "pdepth": 0.4, "pores": 0.5},
        "face": {"blushw": 1.0, "oil": 0.45, "thin": 0.4, "pores": 0.9, "pdepth": 0.9, "freckle": 1.0},
        "nose": {"dhb": 0.06, "blushw": 0.7, "oil": 1.0, "thin": 0.7, "pores": 1.0, "pdepth": 1.1, "freckle": 1.0},
        "lips": {"mel_mul": 0.55, "dhb": 0.10 + 0.45 * lip, "rough": -0.14, "thin": 1.0, "pores": 0.0, "pdepth": 0.0, "furrow": 1.0},
        "eyelid": {"dmel": 0.03, "dhb": 0.08, "thin": 1.0, "pores": 0.2, "pdepth": 0.2},
        "ear": {"dhb": 0.12, "blushw": 0.9, "thin": 1.0, "pores": 0.5},
        "neck": {"pores": 0.6, "pdepth": 0.5},
        "chest": {"freckle": 0.5, "vein": 0.4, "pdepth": 0.5},
        "breast": {"vein": 1.0, "pores": 0.5, "pdepth": 0.4, "thin": 0.35, "dhb": 0.02},
        "areola": {"dmel": 0.04 + 0.16 * a, "dhb": 0.09 + 0.16 * a, "tubercle": 1.0, "pores": 0.0, "pdepth": 0.0, "thin": 0.65},
        "nipple": {"dmel": 0.05 + 0.18 * n, "dhb": 0.14 + 0.18 * n, "pores": 0.0, "pdepth": 0.0, "thin": 0.75},
        "belly": {"pores": 0.5, "pdepth": 0.4},
        "navel": {"dmel": 0.03, "dhb": 0.06, "pores": 0.0, "pdepth": 0.0},
        "back": {"pores": 0.35, "pdepth": 0.3, "freckle": 0.4},
        "buttock": {"pores": 0.4, "pdepth": 0.3},
        "pubis": {"dmel": 0.02, "pores": 0.6, "pdepth": 0.5},
        "genital_skin": {"dmel": 0.06 + 0.24 * gen, "dhb": 0.05 + 0.10 * gen, "thin": 0.7, "pores": 0.3, "pdepth": 0.2},
        "genital_mucosa": {"mel_mul": 0.25, "dhb": 0.30 + 0.30 * gen, "rough": -0.2, "thin": 1.0, "pores": 0.0, "pdepth": 0.0},
        "perineum": {"dmel": 0.06 + 0.14 * gen, "dhb": 0.04, "pores": 0.3, "pdepth": 0.2},
        "anus": {"dmel": 0.10 + 0.18 * gen, "dhb": 0.08, "pores": 0.0, "pdepth": 0.0},
        "armpit": {"dmel": 0.04, "pores": 0.3},
        "upper_arm": {"freckle": 0.5, "pores": 0.5, "pdepth": 0.4},
        "elbow": {"dmel": 0.05, "dhb": 0.04, "rough": 0.10, "crease": 1.0},
        "forearm": {"vein": 0.5},
        "hand": {"pdepth": 0.6, "vein": 0.3},
        "palm": {"mel_mul": 0.45, "dhb": 0.05, "rough": 0.12, "thin": 0.3, "pores": 0.0, "pdepth": 0.0},
        "finger": {"thin": 0.8, "pdepth": 0.6},
        "knuckle": {"dmel": 0.06, "dhb": 0.05, "rough": 0.08, "crease": 1.0, "pores": 0.6},
        "nail": {"mel_mul": 0.3, "dhb": 0.25, "rough": -0.3, "thin": 0.9, "pores": 0.0, "pdepth": 0.0},
        "thigh": {"pdepth": 0.3},
        "inner_thigh": {"vein": 0.7, "pdepth": 0.3},
        "knee": {"dmel": 0.05, "dhb": 0.04, "rough": 0.10, "crease": 0.5},
        "shin": {},
        "calf": {},
        "foot": {"vein": 0.3},
        "sole": {"mel_mul": 0.45, "dhb": 0.05, "rough": 0.12, "pores": 0.0, "pdepth": 0.0},
        "toe": {"thin": 0.6},
    }


def region_table(names: Sequence[str], d: Mapping[str, Any]) -> np.ndarray:
    """(len(names), len(ATTRS)) float32: the attributes of every region name (an unknown name acts as plain skin)."""
    rows = region_rows(d)
    out = np.zeros((len(names), len(ATTRS)), np.float32)
    for r, name in enumerate(names):
        row = {**_BASE, **rows.get(str(name), {})}
        out[r] = [row.get(a, 0.0) for a in ATTRS]
    return out


def smooth(values: np.ndarray, faces: np.ndarray, passes: int = 2, alpha: float = 0.5) -> np.ndarray:
    """Laplacian smoothing of per-vertex values (V, K) over the mesh edges: region edges blend over a few vertices."""
    n = len(values)
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    a = np.concatenate([edges[:, 0], edges[:, 1]])
    b = np.concatenate([edges[:, 1], edges[:, 0]])
    degree = np.maximum(np.bincount(a, minlength=n), 1).astype(np.float32)[:, None]
    out = values.astype(np.float32)
    for _ in range(passes):
        total = np.zeros_like(out)
        for k in range(out.shape[1]):
            total[:, k] = np.bincount(a, weights=out[b, k], minlength=n)
        out = (1 - alpha) * out + alpha * total / degree
    return out


def rasterize(uv_px: np.ndarray, size: int) -> np.ndarray:
    """(size, size) int32: the index of the triangle covering each texel centre (-1 for none). uv_px (m, 3, 2) in texels."""
    ids = np.full((size, size), -1, np.int32)
    for k in range(len(uv_px)):
        t = uv_px[k]
        x0, y0 = t[0]
        e1x, e1y = t[1] - t[0]
        e2x, e2y = t[2] - t[0]
        det = e1x * e2y - e1y * e2x
        if abs(det) < 1e-12:
            continue
        c0, c1 = max(int(math.floor(t[:, 0].min() - 0.5)), 0), min(int(math.ceil(t[:, 0].max() - 0.5)), size - 1)
        r0, r1 = max(int(math.floor(t[:, 1].min() - 0.5)), 0), min(int(math.ceil(t[:, 1].max() - 0.5)), size - 1)
        if c1 < c0 or r1 < r0:
            continue
        cols = np.arange(c0, c1 + 1) + 0.5 - x0
        rows = (np.arange(r0, r1 + 1) + 0.5 - y0)[:, None]
        l1 = (cols * e2y - rows * e2x) / det
        l2 = (e1x * rows - e1y * cols) / det
        inside = (l1 >= -1e-7) & (l2 >= -1e-7) & (l1 + l2 <= 1 + 1e-7)
        ids[r0:r1 + 1, c0:c1 + 1][inside] = k
    return ids


def nearest_chart(ids: np.ndarray, reach: int = PAD) -> np.ndarray:
    """(size, size) int32 flat index of the texel each texel copies: itself inside a chart, the nearest chart texel within
    `reach` texels outside (a dilation of the chart's edge), -1 beyond."""
    size = ids.shape[0]
    src = np.where(ids >= 0, np.arange(size * size, dtype=np.int32).reshape(size, size), -1).astype(np.int32)
    for _ in range(reach):
        grown = src.copy()
        for dy, dx in itertools.product((-1, 0, 1), repeat=2):
            if not dy and not dx:
                continue
            shifted = np.full_like(src, -1)
            shifted[max(dy, 0):size + min(dy, 0), max(dx, 0):size + min(dx, 0)] = \
                src[max(-dy, 0):size + min(-dy, 0), max(-dx, 0):size + min(-dx, 0)]
            grown = np.where(src < 0, np.maximum(grown, shifted), grown)
        src = grown
    return src


def pad_map(values: np.ndarray, src: np.ndarray, fill: np.ndarray) -> np.ndarray:
    """values (size, size[, C]) with every texel beyond a chart's reach set to `fill` and the padding copied from `src`."""
    size = src.shape[0]
    flat = values.reshape(size * size, -1)
    out = np.where((src >= 0).reshape(-1, 1), flat[np.maximum(src, 0).reshape(-1)], fill.reshape(1, -1).astype(values.dtype))
    return out.reshape(values.shape)


@dataclass
class Tile:
    tile: int
    albedo: np.ndarray  # (size, size, 3) uint8 sRGB
    normal: np.ndarray  # (size, size, 3) uint8
    roughness: np.ndarray  # (size, size) uint8
    subsurface: np.ndarray  # (size, size, 3) uint8
    displacement: np.ndarray  # (size, size) uint16, 32768 the surface
    texel_mm: float
    region_sum: np.ndarray  # (regions, 3) float64 sum of the albedo's sRGB bytes per region
    region_count: np.ndarray  # (regions,) int64 texels per region


@dataclass
class SkinTexture:
    """Everything the tiles share: see the module docstring. Positions in millimetres, normals unit length, faces (F, 3),
    uv (F, 3, 2) per corner with the tile offset in u, tiles (F,), labels (V,) indexing names."""
    positions: np.ndarray
    normals: np.ndarray
    faces: np.ndarray
    uv: np.ndarray
    tiles: np.ndarray
    labels: np.ndarray
    names: Sequence[str]
    dials: Mapping[str, Any]
    size: int
    seed: int = 0
    attrs: np.ndarray = field(init=False, repr=False)
    moles: list[tuple[np.ndarray, float, float]] = field(init=False, repr=False)
    salt: int = field(init=False)

    def __post_init__(self) -> None:
        d = self.dials = skin_dials(self.dials)
        if self.size < 16 or self.size % 4:
            raise ValueError("size must be a multiple of 4 from 16.")
        self.positions = np.asarray(self.positions, np.float32)
        self.normals = np.asarray(self.normals, np.float32)
        self.faces = np.asarray(self.faces, np.int64)
        self.labels = np.asarray(self.labels, np.int64)
        if len(self.labels) != len(self.positions):
            raise ValueError("regions.npz labels must cover every body vertex.")
        self.salt = (int(self.seed) * 7919 + int(d["skin_seed"]) * 104729 + 12345) & 0xFFFFFFFF
        table = region_table(self.names, d)
        attrs = table[np.clip(self.labels, 0, len(self.names) - 1)]
        attrs[:, ATTRS.index("blushw")] *= self._cheeks()
        self.attrs = smooth(attrs, self.faces)
        self.moles = self._place_moles()

    def _cheeks(self) -> np.ndarray:
        """(V,) 1 everywhere except on the face region, where the blush is gated to two cheek patches: out from the midline
        and about 40 % up the face (the body stands along Y, faces +Z)."""
        gate = np.ones(len(self.positions), np.float32)
        names = list(self.names)
        face_names = [names.index(n) for n in ("face", "nose", "lips", "eyelid") if n in names]
        if "face" not in names or not face_names:
            return gate
        zone = np.isin(self.labels, face_names)
        mine = self.labels == names.index("face")
        if zone.sum() < 4 or not mine.any():
            return gate
        p = self.positions[zone]
        cx, hw = (p[:, 0].min() + p[:, 0].max()) / 2, max((p[:, 0].max() - p[:, 0].min()) / 2, 1e-3)
        y0, hy = p[:, 1].min(), max(p[:, 1].max() - p[:, 1].min(), 1e-3)
        q = self.positions[mine]
        gx = np.exp(-0.5 * ((np.abs(q[:, 0] - cx) / hw - 0.6) / 0.22) ** 2)
        gy = np.exp(-0.5 * (((q[:, 1] - y0) / hy - 0.38) / 0.14) ** 2)
        gate[mine] = gx * gy
        return gate

    def _place_moles(self) -> list[tuple[np.ndarray, float, float]]:
        """A seeded handful of moles on the skin: (position mm, radius mm, strength)."""
        count = int(round(self.dials["moles"]))
        rng = np.random.default_rng(self.salt)
        if count <= 0:
            return []
        tri = self.positions[self.faces].astype(np.float64)
        area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        banned = np.array([str(n) in NO_MOLES for n in self.names] + [False])
        label = self.labels[self.faces[:, 0]]
        area = np.where(banned[np.clip(label, 0, len(self.names))], 0.0, area)
        if area.sum() <= 0:
            return []
        picks = rng.choice(len(area), size=count, p=area / area.sum())
        out = []
        for f in picks:
            b = rng.random(2)
            if b.sum() > 1:
                b = 1 - b
            point = tri[f, 0] + b[0] * (tri[f, 1] - tri[f, 0]) + b[1] * (tri[f, 2] - tri[f, 0])
            out.append((point.astype(np.float32), float(rng.uniform(0.8, 2.4)), float(rng.uniform(0.5, 1.0))))
        return out

    def tile_ids(self) -> list[int]:
        return [int(t) for t in np.unique(self.tiles)]

    def tile(self, tile: int, tick: Callable[[float], None] | None = None) -> Tile:
        """One UDIM tile's maps. `tick(fraction)` is called as the work goes (it may raise to cancel)."""
        S = self.size
        mine = np.nonzero(self.tiles == tile)[0]
        if not len(mine):
            raise ValueError(f"The body has no face on tile {tile}.")
        local = self.uv[mine].astype(np.float64) - np.array([tile - FIRST_TILE, 0.0])
        px = local * S
        ids = rasterize(px, S)
        corners = self.positions[self.faces[mine]].astype(np.float64)
        e1, e2 = px[:, 1] - px[:, 0], px[:, 2] - px[:, 0]
        det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        det = np.where(np.abs(det) < 1e-12, 1e-12, det)
        d1, d2 = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
        per_col = (d1 * e2[:, 1:2] - d2 * e1[:, 1:2]) / det[:, None]  # mm per texel to the right
        per_row = (-d1 * e2[:, 0:1] + d2 * e1[:, 0:1]) / det[:, None]  # mm per texel down
        len_col = np.maximum(np.linalg.norm(per_col, axis=1), 1e-6).astype(np.float32)
        len_row = np.maximum(np.linalg.norm(per_row, axis=1), 1e-6).astype(np.float32)
        area3 = 0.5 * np.linalg.norm(np.cross(d1, d2), axis=1)
        areauv = 0.5 * np.abs(det)
        ok = areauv > 1e-6
        texel_mm = float(np.median(np.sqrt(area3[ok] / areauv[ok]))) if ok.any() else 1.0
        texel_mm = max(texel_mm, 1e-3)

        albedo = np.zeros((S, S, 3), np.uint8)
        rough = np.zeros((S, S), np.uint8)
        sss = np.zeros((S, S, 3), np.uint8)
        height = np.zeros((S, S), np.float32)
        region_sum = np.zeros((len(self.names), 3))
        region_count = np.zeros(len(self.names), np.int64)
        rows_per = max(1, 400_000 // S)
        for r0 in range(0, S, rows_per):
            r1 = min(S, r0 + rows_per)
            block = ids[r0:r1]
            rr, cc = np.nonzero(block >= 0)
            if not len(rr):
                continue
            lid = block[rr, cc]
            q = np.stack([cc + 0.5, rr + r0 + 0.5], axis=1)
            dq = q - px[lid, 0]
            l1 = (dq[:, 0] * e2[lid, 1] - dq[:, 1] * e2[lid, 0]) / det[lid]
            l2 = (e1[lid, 0] * dq[:, 1] - e1[lid, 1] * dq[:, 0]) / det[lid]
            bary = np.clip(np.stack([1 - l1 - l2, l1, l2], axis=1), 0.0, 1.0).astype(np.float32)
            bary /= bary.sum(axis=1, keepdims=True)
            vi = self.faces[mine[lid]]
            P = np.einsum("nk,nkc->nc", bary, self.positions[vi])
            N = np.einsum("nk,nkc->nc", bary, self.normals[vi])
            N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
            A = np.einsum("nk,nkc->nc", bary, self.attrs[vi])
            color, rgh, sub, h = self._shade(P, N, A, rr + r0, cc, texel_mm)
            albedo[rr + r0, cc] = color
            rough[rr + r0, cc] = rgh
            sss[rr + r0, cc] = sub
            height[rr + r0, cc] = h
            dominant = self.labels[vi[np.arange(len(vi)), np.argmax(bary, axis=1)]]
            dominant = np.clip(dominant, 0, len(self.names) - 1)
            for c in range(3):
                region_sum[:, c] += np.bincount(dominant, weights=color[:, c], minlength=len(self.names))
            region_count += np.bincount(dominant, minlength=len(self.names))
            if tick:
                tick(0.9 * r1 / S)

        src = nearest_chart(ids)
        valid = ids >= 0
        mean = lambda a: a[valid].mean(axis=0) if valid.any() else np.zeros(a.shape[2:] or (1,))  # noqa: E731
        albedo = pad_map(albedo, src, np.round(mean(albedo)))
        rough = pad_map(rough, src, np.round(mean(rough))[None])
        sss = pad_map(sss, src, np.round(mean(sss)))
        height = pad_map(height, src, np.zeros(1, np.float32))
        face_p = pad_map(np.where(valid, ids, 0).astype(np.int32), src, np.zeros(1, np.int32))

        dcol = np.gradient(height, axis=1) / len_col[face_p]
        sy = -np.gradient(height, axis=0) / len_row[face_p]
        nx, ny = -NORMAL_GAIN * dcol, -NORMAL_GAIN * sy
        norm = np.sqrt(nx * nx + ny * ny + 1.0)
        normal = np.stack([nx / norm, ny / norm, 1.0 / norm], axis=-1) * 0.5 + 0.5
        normal = np.round(normal * 255).astype(np.uint8)
        outside = src < 0
        normal[outside] = (128, 128, 255)
        displacement = np.clip(np.round(32768 + height / DISPLACEMENT_MM * 32767), 0, 65535).astype(np.uint16)
        displacement[outside] = 32768
        if tick:
            tick(1.0)
        return Tile(tile, albedo, normal, rough, sss, displacement, texel_mm, region_sum, region_count)

    def _shade(self, P: np.ndarray, N: np.ndarray, A: np.ndarray, rows: np.ndarray, cols: np.ndarray,
               texel_mm: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Colour (uint8 sRGB), roughness (uint8), subsurface (uint8 RGB) and height (mm) of texels at 3D positions P."""
        d, s = self.dials, self.salt
        a = {k: A[:, i] for i, k in enumerate(ATTRS)}
        n = len(P)

        # melanin and haemoglobin: the dials, shifted by the region and by noise at the texel's place on the body
        mottle = fbm(P, 38.0, 3, s + 1)
        mel = d["melanin"] * a["mel_mul"] + a["dmel"] + 0.05 * fbm(P, 22.0, 2, s + 2)
        hb = d["haemoglobin"] + a["dhb"] + 0.07 * mottle
        hb = hb + d["blush"] * 0.45 * a["blushw"] * (0.7 + 0.3 * fbm(P, 14.0, 2, s + 3))
        freckle = np.zeros(n, np.float32)
        if d["freckles"] > 0 and (a["freckle"] > 0.02).any():
            patch = smoothstep(-0.2, 0.4, fbm(P, 30.0, 2, s + 4))
            dots = smoothstep(0.45, 0.7, value_noise(P, 2.6, s + 5))
            freckle = d["freckles"] * a["freckle"] * dots * patch
            mel = mel + 0.30 * freckle
        mole = np.zeros(n, np.float32)
        for point, radius, strength in self.moles:
            near = np.linalg.norm(P - point, axis=1)
            if near.min() < 3 * radius:
                mole = np.maximum(mole, strength * np.exp(-(near / radius) ** 3))
        mel = mel + 0.55 * mole
        rgb = lookup(colour_table(), np.clip(mel, 0, 1), np.clip(hb, 0, 1))
        rgb = rgb * np.array(UNDERTONES[d["undertone"]], np.float32)
        if d["veins"] > 0 and (a["vein"] > 0.02).any():
            ridge = fbm(P, 55.0, 2, s + 6)
            line = np.exp(-(ridge / 0.035) ** 2) * (0.5 + 0.5 * np.exp(-(fbm(P, 20.0, 2, s + 7) / 0.12) ** 2))
            vein = np.clip(d["veins"] * a["vein"] * line, 0, 1)
            rgb = rgb * (1 - vein[:, None] * np.array([0.28, 0.14, 0.03], np.float32))

        # height: pores, skin lines, lip furrows, tubercles and creases (mm)
        depth = 0.10 * d["pore_depth"]
        h = np.zeros(n, np.float32)
        bowl = np.zeros(n, np.float32)
        cell_variation = np.full(n, 0.5, np.float32)
        pored = (a["pores"] > 0.02) & (a["pdepth"] > 0.02) & (depth > 0)
        if pored.any():
            cell = max(0.9 * d["pore_scale"], 4.0 * texel_mm)
            dist, ident = cellular(P[pored], cell, np.minimum(a["pores"][pored], 1.0), s + 8)
            b = np.exp(-(dist / (0.25 * cell)) ** 2)
            bowl[pored] = b
            cell_variation[pored] = ident
            h[pored] -= depth * a["pdepth"][pored] * b * (0.6 + 0.8 * ident)
            spacing = max(1.6, 6.0 * texel_mm)
            warp = 2.2 * value_noise(P[pored], 6.0, s + 9)
            arg1 = 2 * math.pi * (P[pored] @ np.array([0.80, 0.50, 0.33], np.float32)) / spacing + warp
            arg2 = 2 * math.pi * (P[pored] @ np.array([-0.40, 0.70, 0.60], np.float32)) / spacing + warp
            lines = (1 - np.abs(np.sin(arg1))) ** 6 + (1 - np.abs(np.sin(arg2))) ** 6
            h[pored] -= 0.5 * 0.05 * d["pore_depth"] * a["pdepth"][pored] * lines
        lipped = a["furrow"] > 0.02
        if lipped.any():
            width = max(0.9, 5.0 * texel_mm)
            arg = 2 * math.pi * P[lipped, 0] / width + 2.0 * value_noise(P[lipped], 4.0, s + 10)
            h[lipped] -= 0.06 * a["furrow"][lipped] * (1 - np.abs(np.sin(arg))) ** 4
        tuber = a["tubercle"] > 0.02
        if tuber.any():
            cell = max(2.6, 5.0 * texel_mm)
            dist, _ = cellular(P[tuber], cell, np.full(int(tuber.sum()), 0.35, np.float32), s + 11)
            h[tuber] += 0.25 * a["tubercle"][tuber] * np.exp(-(dist / (0.2 * cell)) ** 2)
        creased = a["crease"] > 0.02
        if creased.any():
            width = max(2.2, 6.0 * texel_mm)
            arg = 2 * math.pi * P[creased, 1] / width + 3.0 * value_noise(P[creased], 7.0, s + 12)
            h[creased] -= 0.10 * a["crease"][creased] * (1 - np.abs(np.sin(arg))) ** 3

        # roughness
        rough = d["roughness"] + a["rough"] - 0.30 * d["oiliness"] * a["oil"] + 0.08 * bowl + 0.06 * (cell_variation - 0.5)
        rough = np.clip(rough, 0.12, 0.95)
        # subsurface: a red scatter colour, weighted high where the skin is thin and lower where melanin absorbs
        weight = np.clip(0.30 + 0.55 * a["thin"] - 0.3 * np.clip(mel, 0, 1), 0.05, 1.0)
        scatter = np.array([0.95, 0.36, 0.22], np.float32) * weight[:, None]

        # a deterministic dither (a hash of the texel) keeps smooth gradients from banding in 8 bits
        dither = (_unit(_mix(rows.astype(np.uint32) * np.uint32(2654435761) ^ cols.astype(np.uint32) * np.uint32(40503)
                             ^ np.uint32(s))) - 0.5)[:, None]
        colour = np.clip(np.round(srgb(rgb) * 255 + dither), 0, 255).astype(np.uint8)
        return (colour, np.round(rough * 255).astype(np.uint8), np.round(scatter * 255).astype(np.uint8), h)
