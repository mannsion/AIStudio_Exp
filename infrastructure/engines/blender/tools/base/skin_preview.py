"""A quick look at the painted face without Blender: the fitted head seen from the front, orthographic, with the albedo and the eye textures and a soft light.
Used for the tool's own face.jpg (beside the portrait) and to check that what is painted lands where the portrait puts it."""
import numpy as np
import cv2

import skin_geo as geo
import skin_portrait as por


def texel(image, uv, bilinear=True):
    h, w = image.shape[:2]
    x, y = uv[:, 0] * w - 0.5, uv[:, 1] * h - 0.5
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    def at(xx, yy):
        return image[np.clip(yy, 0, h - 1), np.clip(xx, 0, w - 1)]
    return (at(x0, y0) * (1 - fx) * (1 - fy) + at(x0 + 1, y0) * fx * (1 - fy) + at(x0, y0 + 1) * (1 - fx) * fy + at(x0 + 1, y0 + 1) * fx * fy)


def front(scene, albedo, eye_textures, centre, width, px=1400, light=(0.25, 0.35, 0.9), view=(0.0, 0.0, 1.0)):
    """Returns an sRGB uint8 (px, px, 3). centre: model (x, y); width: metres across. eye_textures: {id(part): linear rgb}."""
    scale = px / width
    to_px = lambda p: np.stack([(p[:, 0] - (centre[0] - width / 2)) * scale, ((centre[1] + width / 2) - p[:, 1]) * scale], axis=1)
    light = np.asarray(light, float) / np.linalg.norm(light)
    layers = []
    for part in scene.parts:
        if part.role not in ('body', 'eyes', 'teeth', 'tongue'):
            continue
        near = np.flatnonzero((np.abs(part.pos[:, 0] - centre[0]) < width * 0.8) & (np.abs(part.pos[:, 1] - centre[1]) < width * 0.8))
        keep = np.zeros(len(part.pos), bool)
        keep[near] = True
        tris = part.tris[keep[part.tris].any(axis=1)]
        if not len(tris):
            continue
        tid, bary = geo.raster(to_px(part.pos), tris, px, depth=part.pos[:, 2].astype(np.float32))
        z = geo.interpolate(part.pos[:, 2], tris, tid, bary, fill=-1e9)[..., 0]
        layers.append((part, tris, tid, bary, z))
    zbest = np.full((px, px), -1e9)
    out = np.zeros((px, px, 3))
    for part, tris, tid, bary, z in layers:
        win = (tid >= 0) & (z > zbest)
        if not win.any():
            continue
        n = geo.interpolate(part.nrm, tris, tid, bary)
        n = n / np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-9)
        shade = 0.38 + 0.72 * np.clip((n * light).sum(axis=2), 0, 1)
        if part is scene.body:
            uv = geo.interpolate(part.uv, tris, tid, bary)
            col = texel(albedo, uv[win])
        elif part.role == 'eyes' and id(part) in eye_textures:
            uv = geo.interpolate(part.uv, tris, tid, bary)
            col = texel(eye_textures[id(part)], uv[win])
        else:
            col = np.full((int(win.sum()), 3), 0.5)
        out[win] = col * shade[win][:, None]
        zbest[win] = z[win]
    return (por.to_srgb(out) * 255 + 0.5).astype(np.uint8)
