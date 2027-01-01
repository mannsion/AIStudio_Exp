"""How the hair is drawn (docs/grow.md, Hair): the cards' strand tile and the scalp layer's pictures, made here from noise, the
cards and the skin; no model draws anything.

- `strand_tile`: one small tileable picture of streaks along v (the cards' UVs run v along each card, u across it, hair.card_uv),
  grey, and its normal map: noise whose spectrum is wide across the strands and narrow along them, made periodic by building it
  in the Fourier domain on the tile's own grid. Its mean (linear, as a viewer decodes it) is returned so the cards' colours can be
  divided by it: the product keeps HairDeck's colours on average.
- `rasterize`: which triangle and where in it every texel of a UV layout lies (texel centres, barycentrics), for the scalp.
- `lic`: line-integral convolution of noise along a direction field (a texel's value is the mean of the noise along the streamline
  through it, STRAND_STEPS a side, a Hann window), which draws combed strands following the field.
- `scalp_pictures`: the scalp layer's colour with alpha and normal map from its per-texel coverage, colour
  and direction (hair.scalp_layer measures them): strands combed along the field; the alpha 1 where the footprint is and falling
  with the coverage across the hairline strand by strand (a darker strand fades out first, EDGE_SOFT of the coverage sooner);
  colour the hair's root colour times the strands' shade. The layer is not anisotropic: a viewer builds the tangent frame
  from each triangle's UVs, and on the head's coarse triangles an anisotropic highlight broke into facets.
"""
from __future__ import annotations

import numpy as np

TILE_PX = 256
TILE_ALONG = 2.5          # cycles a tile along the strands the streaks' brightness keeps (low: long streaks)
TILE_ACROSS = (3, 40)     # cycles a tile across the strands: the clumps' to the single strands' (hair.TILE_U_M wide)
TILE_FLOOR = 0.55         # the darkest streak's share of the brightest (sRGB)
NORMAL_TILT = 3.2         # smooth combed strand grooves without noisy over-crinkled micro-facets
STRAND_STEPS = 18         # texels a side a scalp strand is integrated over
SHADE = 0.35              # the scalp's strands' brightness swing about its colour (linear, ±)
EDGE_SOFT = 0.4          # the hairline's strands: the darkest strand fades this much of the coverage before the brightest
DRAWN_SATURATION = 0.78  # preserve natural chestnut, auburn, blonde and warm brunette melanin richness under calibrated ACES Filmic lighting
DRAWN_GAIN = 1.2        # ... and its luminance factor, so the drawn hair's mean lightness is the picture's (Mika: 15 against 15.1)
DELIGHT_GAMMA = 0.3      # how much of the portrait's light is left in HairDeck's colours (the hair's luminance ratio's power)
DILATE_PX = 6             # texels the scalp's pictures are grown past their triangles (mipmaps and filtering read there)


def _linear(c: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(c, np.float64), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(c, np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def _normal_map(h: np.ndarray, wrap: bool) -> np.ndarray:
    """A tangent-space normal map (glTF: +x along u, +y up the picture, z out) of the height `h` (texels)."""
    if wrap:
        hx = 0.5 * (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1))
        hr = 0.5 * (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0))
    else:
        hr, hx = np.gradient(h)
    n = np.stack([-NORMAL_TILT * hx, NORMAL_TILT * hr, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return np.round(255 * (0.5 + 0.5 * n)).astype(np.uint8)


def delit(colours: np.ndarray, gamma: float = DELIGHT_GAMMA) -> np.ndarray:
    """HairDeck's colours with the portrait's light taken out of them: it samples the portrait along each card, highlights and
    shadows included, and drawn on as albedo they read as patches. Each colour's luminance (linear) is pulled toward the hair's
    median, its ratio to the median raised to `gamma`; hue and saturation stay. sRGB in and out."""
    lin = _linear(colours)
    y = lin @ np.array([0.2126, 0.7152, 0.0722])
    mid = float(np.median(y))
    if mid <= 0:
        return np.asarray(colours, np.float64)
    target = mid * (np.maximum(y, 1e-6) / mid) ** gamma
    return _srgb(lin * (target / np.maximum(y, 1e-6))[:, None])


def as_drawn(colours: np.ndarray) -> np.ndarray:
    """Albedo that draws as the portrait's hair does: `delit`'s colours with their saturation and luminance set by the measured
    difference between a card's albedo and what the studio's light draws of it (DRAWN_SATURATION, DRAWN_GAIN). sRGB in and out."""
    lin = _linear(colours)
    y = (lin @ np.array([0.2126, 0.7152, 0.0722]))[:, None]
    return _srgb(np.clip((y + DRAWN_SATURATION * (lin - y)) * DRAWN_GAIN, 0.0, 1.0))


def strand_tile(size: int = TILE_PX, seed: int = 7) -> tuple[np.ndarray, np.ndarray, float]:
    """The cards' strand tile (module docstring): (grey sRGB RGB uint8 (size, size, 3), its normal map, its mean linear
    brightness). Columns are u (across the strands), rows v."""
    rng = np.random.default_rng(seed)
    k = np.fft.fftfreq(size) * size
    ku, kv = np.meshgrid(k, k)  # columns across, rows along
    across = np.abs(ku)
    amp = np.exp(-(kv / TILE_ALONG) ** 2) * (across >= TILE_ACROSS[0]) * np.exp(-(across / TILE_ACROSS[1]) ** 2) \
        * np.maximum(across, 1.0) ** -0.5
    spectrum = amp * np.exp(2j * np.pi * rng.random((size, size)))
    h = np.real(np.fft.ifft2(spectrum))
    lo, hi = np.quantile(h, [0.02, 0.98])
    h = np.clip((h - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
    grey = TILE_FLOOR + (1.0 - TILE_FLOOR) * h
    base = np.round(255 * np.repeat(grey[..., None], 3, -1)).astype(np.uint8)
    mean = float(_linear(base[..., 0] / 255.0).mean())
    return base, _normal_map(h, wrap=True), mean


ATLAS_PATTERNS = 6        # strand patterns side by side in the cards' atlas (0-2 layered locks, 3-5 airy flyaways/hairline), then opaque, then body
ATLAS_COLS = 128          # texels across a pattern (crisp individual strands within the 40 MB GLB budget)
ATLAS_ROWS = 1536         # texels along it: the card's whole length, root at the bottom, tip at the top
ATLAS_STRANDS = 120       # strands across a pattern (crisp dense roots tapering to silky feathered wisps)
ATLAS_GUTTER = 3          # texels at a pattern's two edges left clear (mipmaps never read the neighbour's strands)
ATLAS_ROOT_SOLID = 0.10   # the share of the length from the root that is opaque across the pattern
ATLAS_DARK = 0.48         # deeper recessed shadow core so outer layered HairDeck strand cards pop with realistic volume


def _pattern(rng: np.random.Generator, opaque: bool, airy: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One strand pattern (rows, ATLAS_COLS): (alpha 0..1, rgb (rows, cols, 3) 0..1 sRGB, height 0..1). Rows run along the strands,
    row 0 the tip. Multi-scale strands (clump depth + crisp individual hairs), each with its own width, brightness, slight waviness
    and subtle warm/cool melanin variation; each ends at its own length (wispy tapered tips) and thins to nothing over its last
    stretch; root AO darkening grounds hair where locks emerge; `airy`: finer, sparser flyaway & hairline transition lock;
    `opaque`: alpha 1 everywhere with deep inter-strand grooves (the inner shadow core and under layer)."""
    R, C = ATLAS_ROWS, ATLAS_COLS
    v = 1.0 - np.arange(R) / (R - 1.0)  # 0 at the root (the last row), 1 at the tip
    cols = np.arange(C) + 0.5
    alpha = np.zeros((R, C))
    grey = np.full((R, C), 0.5)
    warmth = np.zeros((R, C))
    height = np.full((R, C), 0.28)
    inner = C - 2 * ATLAS_GUTTER
    # Macro clump modulation across the card width (3-5 broad locks per pattern) for realistic light grouping
    clump_phase = rng.uniform(0, 2 * np.pi)
    clump_freq = rng.uniform(2.5, 4.8)
    clump = 0.86 + 0.18 * np.sin(2 * np.pi * clump_freq * ((cols - ATLAS_GUTTER) / max(inner, 1.0)) + clump_phase)[None, :]
    # Deeper root AO darkening (0.78 at root -> 1.0 by 28% down the lock)
    root_ao = (0.78 + 0.22 * np.clip(v / 0.28, 0.0, 1.0))[:, None]
    n_strands = int(ATLAS_STRANDS * (1.28 if airy else 1.0))
    for i in range(n_strands):
        x0 = ATLAS_GUTTER + inner * (0.01 + 0.98 * (i + rng.random()) / n_strands)
        edge = 1.0 - 0.70 * (abs(2.0 * (x0 - C / 2) / inner)) ** 2.6  # 1 in the middle, 0.30 at the edge
        end = float(np.clip(((0.56 if airy else 0.50) + (0.44 if airy else 0.50) * rng.random()) * edge ** 0.58, 0.28, 1.0))
        half = ((0.64 if airy else 0.62) + (0.78 if airy else 1.05) * rng.random()) * (0.50 + 0.50 * edge)
        wave = (0.40 + 1.85 * rng.random())
        centre = x0 + wave * np.sin(2 * np.pi * (rng.uniform(1.0, 4.6) * v + rng.random()))
        thin = 1.0 - np.clip((v - 0.46 * end) / max(0.54 * end, 1e-6), 0.0, 1.0)
        hw = half * (0.18 + 0.82 * thin) * (v <= end)
        dist = np.abs(cols[None] - centre[:, None])
        a = np.clip(hw[:, None] - dist + 0.55, 0.0, 1.0)
        # Cylindrical cross-section profile across each hair strand for crisp anisotropic specular bands
        cyl = np.sqrt(np.clip(1.0 - (dist / np.maximum(hw[:, None], 0.32)) ** 2, 0.0, 1.0)) * (a > 0)
        b = (0.70 + 0.60 * rng.random()) * (0.90 + 0.10 * np.sin(2 * np.pi * (rng.uniform(2.0, 8.0) * v + rng.random())))
        tint = float(rng.uniform(-0.065, 0.065))
        depth_rank = (i + 1) / n_strands
        top = a > alpha
        alpha = np.where(top, a, alpha)
        g_val = np.clip((0.30 + 0.64 * b[:, None] * (0.65 + 0.35 * cyl)) * clump * root_ao, 0.0, 1.0)
        grey = np.where(top, g_val * a + grey * (1.0 - a), grey)
        warmth = np.where(top, tint * a + warmth * (1.0 - a), warmth)
        h_val = 0.18 + 0.46 * depth_rank + 0.36 * cyl
        height = np.where(top, h_val * a + height * (1.0 - a), height)
    solid = np.clip((ATLAS_ROOT_SOLID * 1.5 - v) / (ATLAS_ROOT_SOLID * 0.5), 0.0, 1.0)[:, None]
    body = ((cols >= ATLAS_GUTTER) & (cols <= C - ATLAS_GUTTER))[None]
    alpha = np.maximum(alpha, solid * body)
    grey = np.where(alpha > 0.45, grey, np.maximum(grey, 0.45))
    if opaque:
        alpha = np.ones((R, C))
        grey = np.clip((ATLAS_DARK + 0.62 * (grey - 0.5) * (0.45 + 0.55 * np.abs(np.sin(np.pi * v))[:, None])) * root_ao, 0.0, 1.0)
        height = np.clip(0.08 + 0.92 * height, 0.0, 1.0)
    else:
        alpha = alpha * body
        height = np.where(alpha > 0.35, height, 0.25)
    rgb = np.stack([
        np.clip(grey * (1.0 + warmth), 0.0, 1.0),
        np.clip(grey * (1.0 + 0.25 * warmth), 0.0, 1.0),
        np.clip(grey * (1.0 - warmth), 0.0, 1.0),
    ], axis=-1)
    return alpha, rgb, height


def strand_atlas(seed: int = 11) -> tuple[np.ndarray, np.ndarray, float]:
    """The cards' strand atlas (module docstring): (base RGBA uint8 (ATLAS_ROWS, (ATLAS_PATTERNS + 2) * ATLAS_COLS, 4): multi-strand RGB with
    rich melanin variation and crisp alpha feathering, its normal map RGB uint8, its mean linear brightness where opaque enough to show).
    Column blocks 0..2 are layered body locks, 3..5 airy flyaway/hairline locks, 6 opaque under-layer, 7 inner shadow core."""
    rng = np.random.default_rng(seed)
    blocks = [_pattern(rng, opaque=k >= ATLAS_PATTERNS, airy=(3 <= k < ATLAS_PATTERNS)) for k in range(ATLAS_PATTERNS + 2)]
    alpha = np.concatenate([a for a, _, _ in blocks], axis=1)
    rgb = np.concatenate([c for _, c, _ in blocks], axis=1)
    height = np.concatenate([h for _, _, h in blocks], axis=1)
    base = np.round(255 * np.concatenate([rgb, alpha[..., None]], axis=-1)).astype(np.uint8)
    lin = _linear(base[..., :3] / 255.0) @ np.array([0.2126, 0.7152, 0.0722])
    shows = alpha >= 0.5
    mean = float(lin[shows].mean())
    return base, _normal_map(height, wrap=False), mean


def atlas_cover(uv: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Per triangle (of UVs into strand_atlas) how much it shows: the atlas' alpha along the middle of its pattern at the triangle's
    mean v (the strands thin toward the tip, whatever the card): 0..1. For measuring coverage: a triangle at 0.5 or more draws."""
    base, _, _ = strand_atlas()
    alpha = base[..., 3] / 255.0
    inner = slice(ATLAS_COLS // 5, ATLAS_COLS - ATLAS_COLS // 5)
    blocks = ATLAS_PATTERNS + 2
    profile = np.stack([alpha[:, b * ATLAS_COLS:(b + 1) * ATLAS_COLS][:, inner].mean(axis=1) for b in range(blocks)])  # (blocks, rows)
    uv = np.asarray(uv, np.float64)
    f = np.asarray(faces, np.int64)
    u, v = uv[f, 0].mean(axis=1), uv[f, 1].mean(axis=1)
    block = np.clip(np.floor(u * blocks).astype(int), 0, blocks - 1)
    row = np.clip(np.round((1.0 - np.clip(v, 0.0, 1.0)) * (ATLAS_ROWS - 1)).astype(int), 0, ATLAS_ROWS - 1)
    return profile[block, row]


def rasterize(st: np.ndarray, faces: np.ndarray, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Per texel (rows down, `st` in texels: s across, t down) the triangle its centre lies in (-1: none) and its barycentrics
    (height, width, 3)."""
    st = np.asarray(st, np.float64)
    face = np.full((height, width), -1, np.int64)
    bary = np.zeros((height, width, 3))
    for f, (a, b, c) in enumerate(np.asarray(faces, np.int64)):
        p = st[[a, b, c]]
        x0, y0 = np.floor(p.min(axis=0) - 0.5).astype(int)
        x1, y1 = np.ceil(p.max(axis=0) + 0.5).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, width - 1), min(y1, height - 1)
        if x1 < x0 or y1 < y0:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        d1, d2 = p[1] - p[0], p[2] - p[0]
        det = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(det) < 1e-12:
            continue
        rx, ry = gx - p[0, 0], gy - p[0, 1]
        u = (rx * d2[1] - ry * d2[0]) / det
        v = (d1[0] * ry - d1[1] * rx) / det
        w = 1.0 - u - v
        inside = (u >= -1e-9) & (v >= -1e-9) & (w >= -1e-9)
        if not inside.any():
            continue
        ys, xs = np.nonzero(inside)
        face[y0 + ys, x0 + xs] = f
        bary[y0 + ys, x0 + xs] = np.stack([w[inside], u[inside], v[inside]], -1)
    return face, bary


def lic(direction: np.ndarray, mask: np.ndarray, noise: np.ndarray, steps: int = STRAND_STEPS) -> np.ndarray:
    """Line-integral convolution of `noise` along `direction` (height, width, 2: unit (s, t) per texel) within `mask`."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    acc = noise[ys, xs] * 1.0
    total = np.ones(len(ys))
    for sign in (1.0, -1.0):
        px, py = xs + 0.5, ys + 0.5
        alive = np.ones(len(ys), bool)
        for k in range(1, steps + 1):
            ix = np.clip(px.astype(np.int64), 0, w - 1)
            iy = np.clip(py.astype(np.int64), 0, h - 1)
            alive &= mask[iy, ix]
            d = direction[iy, ix]
            px = px + sign * d[:, 0]
            py = py + sign * d[:, 1]
            jx = np.clip(px.astype(np.int64), 0, w - 1)
            jy = np.clip(py.astype(np.int64), 0, h - 1)
            alive &= mask[jy, jx]
            weight = (0.5 + 0.5 * np.cos(np.pi * k / (steps + 1))) * alive
            acc += weight * noise[jy, jx]
            total += weight
    out = np.zeros((h, w))
    out[ys, xs] = acc / total
    return out


def _dilate(picture: np.ndarray, mask: np.ndarray, reach: int = DILATE_PX) -> np.ndarray:
    from scipy.ndimage import distance_transform_edt

    if mask.all() or not mask.any():
        return picture
    dist, (iy, ix) = distance_transform_edt(~mask, return_indices=True)
    out = picture[iy, ix]
    out[dist > reach] = np.mean(picture[mask], axis=0).astype(picture.dtype)  # one value far away: the PNG stays small
    return out


def scalp_pictures(mask: np.ndarray, coverage: np.ndarray, colour: np.ndarray, direction: np.ndarray, seed: int = 11
                   ) -> dict[str, np.ndarray]:
    """The scalp layer's pictures (module docstring) from per-texel `mask` (inside a triangle), `coverage` 0..1, `colour`
    (sRGB, (h, w, 3)) and `direction` (unit (s, t) along the strands): {base (RGBA, sRGB), normal,
    strands (the strands' brightness rank 0..1)}."""
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(seed)
    h, w = mask.shape
    noise = rng.random((h, w))
    noise = 0.65 * noise + 0.35 * gaussian_filter(rng.random((h, w)), 1.5) * 3.0  # single strands and small clumps
    streak = lic(direction, mask, noise)
    rank = np.zeros((h, w))
    if mask.any():
        values = streak[mask]
        rank[mask] = np.argsort(np.argsort(values, kind="stable"), kind="stable") / max(len(values) - 1, 1)
    alpha = np.clip((coverage - (1.0 - rank) * EDGE_SOFT) / (1.0 - EDGE_SOFT), 0.0, 1.0) * mask  # 1 at full coverage
    shade = 1.0 + SHADE * (2.0 * rank - 1.0)
    rgb = _srgb(_linear(colour) * shade[..., None])
    base = np.concatenate([rgb, alpha[..., None]], -1)
    base = _dilate(base, mask)
    height = gaussian_filter(streak, 0.7)
    normal = _dilate(_normal_map(height, wrap=False), mask)
    return {"base": np.round(255 * np.clip(base, 0, 1)).astype(np.uint8), "normal": normal, "strands": rank}


# ---------------------------------------------------------------------------------------------------------------- materials

HAIR_ROUGHNESS = 0.38     # natural glossy hair cuticle roughness
HAIR_SPECULAR = 0.48      # balanced dielectric keratin reflection (rich pigment + silky dual-lobe highlights)
SCALP_NORMAL = 0.6        # the scalp's strands are flatter than a card's: its normal map's scale
GLOSS_HIGH = 0.98
GLOSS_PEAK = (1.6, 3.4)
GLOSS_SPECULAR = (0.35, 0.62)
GLOSS_WIDE = (0.08, 0.19)
GLOSS_ROUGHNESS = (0.32, 0.48)


def gloss(colours: np.ndarray | None) -> dict[str, float]:
    """How glossy the hair is, measured from the portrait's own pixels along the cards (HairDeck's atlas, sampled from the
    portrait, highlights included; `colours` sRGB, before `delit`): the highlight's brightness over the hair's own colour
    (`peak`, GLOSS_HIGH's luminance over the median, linear) and its width (`wide`, the share of the hair halfway or more from the
    median to that highlight); a bright narrow highlight is a glossy hair (more reflection, less roughness), a dim wide one a
    matte hair. Returns {peak, wide, roughness, specular}; without colours (None) the defaults and no measures."""
    if colours is None or not len(colours):
        return {"peak": None, "wide": None, "roughness": HAIR_ROUGHNESS, "specular": HAIR_SPECULAR}
    y = _linear(colours) @ np.array([0.2126, 0.7152, 0.0722])
    mid, high = float(np.median(y)), float(np.quantile(y, GLOSS_HIGH))
    peak = high / max(mid, 1e-6)
    wide = float((y >= mid + 0.5 * (high - mid)).mean()) if high > mid else 1.0

    def between(x: float, at: tuple[float, float], to: tuple[float, float]) -> float:
        return float(np.interp(x, at, to))

    return {"peak": peak, "wide": wide, "specular": between(peak, GLOSS_PEAK, GLOSS_SPECULAR),
            "roughness": between(wide, GLOSS_WIDE, GLOSS_ROUGHNESS)}


def opaque_mean() -> float:
    """The mean linear brightness of the opaque block the mass is drawn from (the atlas' last): a vertex colour is divided by the whole atlas'
    mean, so the mass draws as that colour only when its colours are first scaled by the atlas' mean over this one."""
    base, _, mean = strand_atlas()
    c0 = (ATLAS_PATTERNS + 1) * ATLAS_COLS + ATLAS_GUTTER
    rgb = _linear(base[:, c0:c0 + ATLAS_COLS - 2 * ATLAS_GUTTER, :3] / 255.0)
    return float((rgb @ np.array([0.2126, 0.7152, 0.0722])).mean())


def card_surface(colours: np.ndarray, roughness: float = HAIR_ROUGHNESS, specular: float = HAIR_SPECULAR) -> tuple[object, np.ndarray]:
    """The cards' and the body's material (rig_glb.Surface: the strand tile and its normal map, tiling, the hair's
    measured gloss, no anisotropy (HAIR_SPECULAR's note); one sided: both are closed solids wound outward, and drawn double sided a card's underside, seen past its edge
    with its normal turned over, drew a thin bright line along every card) and their vertex colours (sRGB 0..1) divided by the
    tile's mean in linear, so the colour a viewer draws (COLOR_0 times the tile) is HairDeck's on average."""
    from anatomy.grow.rig_glb import Surface

    base, normal, mean = strand_atlas()
    stored = _srgb(_linear(colours) / mean)
    return Surface(base=base, normal=normal, roughness=roughness, specular=specular,
                   double_sided=True, repeat=False, mask=True, cutoff=0.38), stored


def scalp_surface(pictures: dict[str, np.ndarray], roughness: float = HAIR_ROUGHNESS, specular: float = HAIR_SPECULAR) -> object:
    """The scalp layer's material (rig_glb.Surface: its colour with alpha and normal map, not anisotropic, clamped,
    blended, one sided, the hair's gloss)."""
    from anatomy.grow.rig_glb import Surface

    return Surface(base=pictures["base"], normal=pictures["normal"], roughness=roughness, normal_scale=SCALP_NORMAL,
                   specular=specular, blend=True, double_sided=False, repeat=False)
