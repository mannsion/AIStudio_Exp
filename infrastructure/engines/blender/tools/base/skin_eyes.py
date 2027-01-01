"""The eyeballs' textures: an iris from the close-up (or the portrait, or the words), a round centred pupil, a clean limbal ring, the highlights laid back crisp, and a clean slightly
shaded white. Painted by geometry: each texel knows where on its eyeball it is (the angle from the front pole), so it works with any UV layout and any iris size."""
import numpy as np
import cv2
from scipy import ndimage

import skin_geo as geo
import skin_portrait as por


def procedural_iris(colour_srgb, rings=192, turns=720, seed=3):
    """An iris from one colour: a lighter ring round the pupil, a darker rim, fine radial fibres."""
    rng = np.random.default_rng(seed)
    base = por.to_linear(np.asarray(colour_srgb, float))
    rho = np.linspace(0, 1, rings)[:, None]
    fibre = ndimage.gaussian_filter1d(rng.normal(size=(1, turns)), 1.2, mode='wrap')
    fibre /= max(np.abs(fibre).max(), 1e-6)
    fibre2 = ndimage.gaussian_filter(rng.normal(size=(rings, turns)), (2.0, 1.0), mode=('nearest', 'wrap'))
    fibre2 /= max(np.abs(fibre2).max(), 1e-6)
    shade = 0.60 + 0.55 * por.smoothstep(0.18, 0.5, rho) - 0.55 * por.smoothstep(0.78, 1.0, rho) + 0.20 * np.exp(-((rho - 0.42) / 0.06) ** 2)
    shade = shade * (1 + 0.16 * fibre * por.smoothstep(0.2, 0.6, rho) + 0.10 * fibre2)
    return np.clip(base[None, None, :] * shade[..., None], 0, 1).astype(np.float32)


def iris_from(source, skin_lin, log, label):
    """The iris record from an RGB uint8 close-up, or None."""
    try:
        return por.iris_of(source, skin_lin)
    except Exception as error:
        log(f'  iris of {label} not read: {error!r}'[:200])
        return None


def eye_texture(part, balls, irises, sclera_lin, iris_m, size, log):
    """RGB float texture (size, size, 3) for one Eyes part. irises: side -> iris record; iris_m: side -> the iris radius in metres as seen from the front (a round disc on the ball)."""
    tri, bary = geo.raster(part.uv * [size, size], part.tris, size)
    covered = tri >= 0
    ys, xs = np.nonzero(covered)
    t = tri[ys, xs]
    a = bary[ys, xs, 0][:, None].astype(np.float64)
    c = bary[ys, xs, 1][:, None].astype(np.float64)
    tr = part.tris
    P = part.pos[tr[t, 0]] * (1 - a - c) + part.pos[tr[t, 1]] * a + part.pos[tr[t, 2]] * c
    owner = np.full(len(part.pos), -1)
    for k, b in enumerate(balls):
        owner[b['ids']] = k
    own = owner[tr[t, 0]]
    out = np.zeros((len(ys), 3), np.float32)
    for k, b in enumerate(balls):
        sel = own == k
        if not sel.any():
            continue
        d = (P[sel] - b['centre']) / b['axes']          # the ball as a unit sphere
        d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        nx, ny, nz = d[:, 0], d[:, 1], d[:, 2]
        iris = irises[b['side']]
        rm = iris_m[b['side']]
        # the iris is a round disc seen from the front: its radius is measured on the front plane, in iris radii
        ux, uy = (P[sel][:, 0] - b['centre'][0]) / rm, (P[sel][:, 1] - b['centre'][1]) / rm
        r = np.hypot(ux, uy)
        r = np.where(nz < 0.05, 9.0, r)
        turn = (np.arctan2(-uy, ux) % (2 * np.pi)) / (2 * np.pi)
        polar = iris['polar']
        rings, turns = polar.shape[:2]
        rho_i = np.clip(r, 0, 1) * (rings - 1)
        col = np.stack([ndimage.map_coordinates(polar[..., ch], [rho_i, turn * turns], order=1, mode='grid-wrap') for ch in range(3)], axis=1)
        texels = max(int(sel.sum()), 100)
        # one texel in iris radii: the ball's texels cover its surface (about 4 pi r^2 in metres squared)
        surface = 4 * np.pi * float(np.mean(b['axes'])) ** 2
        px = float(np.clip(1.6 * np.sqrt(surface / texels) / rm, 0.004, 0.05))
        pupil_col = np.array([0.006, 0.004, 0.005], np.float32)
        in_pupil = 1 - por.smoothstep(iris['pupil'] - px, iris['pupil'] + px, r)
        col = col * (1 - in_pupil[:, None]) + pupil_col * in_pupil[:, None]
        # a clean limbal ring: the rim of the iris a little darker, with a crisp outer edge
        dark_edge = por.smoothstep(0.78, 0.97, r) * (1 - por.smoothstep(1.0 - px, 1.0 + px, r))
        col = col * (1 - 0.40 * dark_edge[:, None])
        for hx, hy, hr, level in iris['highlights']:
            dd = np.hypot(ux - hx, uy - hy)
            hl = (1 - por.smoothstep(hr - px * 0.8, hr + px * 0.8, dd)) * (r < 0.99)
            white = np.array([0.90, 0.90, 0.92], np.float32) * float(np.clip(level, 0.85, 1.0))
            col = col * (1 - hl[:, None]) + white * hl[:, None]
        # the white: slightly shaded away from the front, darker under the upper lid, a faint warm tint toward the inner corner
        edge_fade = por.smoothstep(1.0 - 0.5 * px, 1.0 + 1.5 * px, r)
        theta_n = np.arccos(np.clip(nz, -1, 1))
        shade = 1.0 - 0.22 * por.smoothstep(np.radians(35), np.radians(85), theta_n)
        shade *= 1.0 - 0.16 * por.smoothstep(0.15, 0.85, ny) * por.smoothstep(np.radians(10), np.radians(60), theta_n)
        inner = -np.sign(b['centre'][0]) * nx
        pink = por.smoothstep(0.35, 0.8, inner)
        white_col = sclera_lin[None, :] * shade[:, None]
        white_col = white_col * (1 - 0.08 * pink[:, None] * np.array([0.0, 0.7, 0.6])[None, :])
        col = col * (1 - edge_fade[:, None]) + white_col * edge_fade[:, None]
        out[sel] = col
    image = np.zeros((size, size, 3), np.float32)
    image[ys, xs] = out
    image = geo.pad_texels(image, covered, reach=0)
    return np.clip(image, 0, 1), covered
