"""The skin of a finished body, made even. UltraTex paints ten views of a figure and bakes them onto the atlas; wherever the views disagree or none saw the surface, the bake leaves stepped patches, wedge-shaped
smears, glove-like bands at the wrists, lines from the drawing and seams. A body's colour is not baked light: its shape is in the normal map and the lights do the shading. So the skin here is one tone with a
little soft variation, and what is small and sharp (a navel, a nail, a freckle) is kept at a restrained strength; what is broad is pulled to the one tone. The plain cloth is flattened to one colour with
an edge drawn smooth, so its stitches and ragged hems go. Everything works on the atlas, so it holds for any character."""
import numpy as np
from scipy import ndimage

D65 = np.array([0.95047, 1, 1.08883], dtype=np.float32)
TO_XYZ = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]], dtype=np.float32)
FROM_XYZ = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]], dtype=np.float32)


def to_lab(rgb):
    c = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4).astype(np.float32)
    xyz = (c @ TO_XYZ.T) / D65
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1).astype(np.float32)


def from_lab(lab):
    fy = (lab[..., 0] + 16) / 116
    f = np.stack([fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200], axis=-1)
    xyz = np.where(f ** 3 > 0.008856, f ** 3, (f - 16 / 116) / 7.787) * D65
    c = np.clip(xyz @ FROM_XYZ.T, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055).astype(np.float32)


def skin_gate(lab):
    """Warm, light, modestly saturated texels: skin of any complexion in the pictures this makes (not cloth, hair, eyes or ink)."""
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    hue = np.degrees(np.arctan2(lab[..., 2], lab[..., 1]))
    return (lab[..., 0] > 48) & (chroma > 5) & (chroma < 45) & (hue > 18) & (hue < 88) & (lab[..., 1] > 1.5)


def _nearest_fill(values, valid):
    """Every texel takes the value of the nearest valid one (what is not skin reads as the skin beside it)."""
    if valid.all() or not valid.any():
        return values
    _, (rows, columns) = ndimage.distance_transform_edt(~valid, return_indices=True)
    return values[rows, columns]


def _half(array):
    h, w = array.shape[:2]
    return array[:h // 2 * 2, :w // 2 * 2].reshape(h // 2, 2, w // 2, 2, *array.shape[2:]).mean(axis=(1, 3))


def _up(array, shape):
    out = np.empty(shape + array.shape[2:], dtype=np.float32)
    zoom = (shape[0] / array.shape[0], shape[1] / array.shape[1])
    if array.ndim == 2:
        return ndimage.zoom(array, zoom, order=1).astype(np.float32)[:shape[0], :shape[1]]
    for k in range(array.shape[2]):
        out[..., k] = ndimage.zoom(array[..., k], zoom, order=1)[:shape[0], :shape[1]]
    return out


def small_features(values, size):
    """What is smaller than `size` texels, bright or dark, and nothing of the steps and broad patches around it: a white and a black top-hat of each channel."""
    detail = np.empty_like(values)
    for k in range(values.shape[2]):
        channel = values[..., k]
        opened = ndimage.maximum_filter(ndimage.minimum_filter(channel, size=size), size=size)
        closed = ndimage.minimum_filter(ndimage.maximum_filter(channel, size=size), size=size)
        detail[..., k] = (channel - opened) - (closed - channel)
    return detail


def even_skin(albedo, occupied, protect=None, strength=1.0, detail=None, tone=None, cloth_smooth=3.5):
    """The albedo with its skin made even. `occupied`: the texels the mesh's UV charts cover. `protect`: 0..1 where another step owns the paint (the face's oval): it is left as it is. `strength` 1 is a
    drawn figure's flat skin, 0 leaves nearly everything. `tone` is the Lab colour of the skin; none reads it from the face (inside `protect`) or the body's own median. The masks and fields are found at half
    the atlas's size (the paint they remove is broad) and laid back on the full map, the cloth's edge at full size. Returns the new albedo and a report."""
    size = albedo.shape[0]
    half = size // 2
    lab = to_lab(_half(albedo))
    occupied = _half(occupied.astype(np.float32)) > 0.3
    padded = ndimage.binary_dilation(occupied, iterations=8)
    protect = np.zeros(lab.shape[:2], dtype=np.float32) if protect is None else _half(protect.astype(np.float32))
    s = float(np.clip(strength, 0, 1))
    report = {'strength': s}
    # what skin is here: the face's own colour when the face is known (any complexion), else the common light warm range
    chroma, hue = np.hypot(lab[..., 1], lab[..., 2]), np.degrees(np.arctan2(lab[..., 2], lab[..., 1]))
    face_texels = (protect > 0.8) & padded & (chroma > 6) & (lab[..., 0] > 20)
    if tone is not None or face_texels.sum() > 1000:
        reference = np.asarray(tone, dtype=np.float32) if tone is not None else np.median(lab[face_texels], axis=0)
        ref_chroma, ref_hue = float(np.hypot(reference[1], reference[2])), float(np.degrees(np.arctan2(reference[2], reference[1])))
        gate = (np.abs(lab[..., 0] - reference[0]) < 32) & (chroma > 0.4 * ref_chroma) & (chroma < 2.4 * ref_chroma) & (np.abs(hue - ref_hue) < 24) & padded
    else:
        gate = skin_gate(lab) & padded
    # cloth: what is not skin and is big (an eye, a small dark spot in unseen skin, are not)
    raw = padded & ~gate & (protect < 0.5)
    groups, count = ndimage.label(raw)
    cloth = np.zeros_like(raw)
    if count:
        areas = ndimage.sum(raw, groups, index=np.arange(1, count + 1))
        keep = np.nonzero(areas > max(0.0015 * occupied.sum(), 100))[0] + 1
        cloth = np.isin(groups, keep)
    if cloth.any():
        # holes of skin colour inside the cloth (a stitch, a highlight) are cloth too
        cloth = ndimage.binary_closing(cloth, structure=np.ones((5, 5), bool))
        cloth = ndimage.binary_fill_holes(cloth) & (protect < 0.5)
    skin = gate & ~cloth
    own = skin & (protect < 0.05)
    if tone is not None:
        c0 = np.asarray(tone, dtype=np.float32)
    else:
        face = skin & (protect > 0.8)
        pool = face if face.sum() > 1000 else own
        if pool.sum() < 300:
            return albedo, {**report, 'applied': False}
        c0 = np.median(lab[pool], axis=0)
    report['tone'] = [round(float(v), 2) for v in c0]
    report['skinShare'] = round(float(own.mean()), 4)
    report['clothShare'] = round(float(cloth.mean()), 4)
    # one field for the skin: what is not skin reads as the skin beside it, then what is small is split from what is broad
    deviation = _nearest_fill(lab, skin | (protect >= 0.5)) - c0
    quiet = detail if detail is not None else 0.22 + 0.5 * (1 - s)
    fine = small_features(deviation, 7)
    broad = np.stack([ndimage.gaussian_filter(deviation[..., k] - fine[..., k], 5) for k in range(3)], axis=-1)
    keep_broad = 0.12 + 0.78 * (1 - s)
    limit = np.array([2.2 + 9 * (1 - s), 1.0 + 6 * (1 - s), 1.0 + 6 * (1 - s)], dtype=np.float32)
    shaped = np.clip(broad * keep_broad, -limit, limit) + np.clip(fine, -7, 7) * quiet
    full = (size, size)
    out_lab = c0 + _up(shaped, full)
    # beside the face the skin takes the face's own low-frequency tone and gives it up over a few percent of the map, so the oval's edge is not a step
    inside = skin & (protect > 0.8)
    if inside.sum() > 1000:
        reach = 0.04 * half
        mass = ndimage.gaussian_filter(inside.astype(np.float32), 12)
        low = np.stack([ndimage.gaussian_filter(lab[..., k] * inside, 12) for k in range(3)], axis=-1) / np.maximum(mass, 1e-3)[..., None]
        distance, (rows, columns) = ndimage.distance_transform_edt(~(protect > 0.5), return_indices=True)
        trusted = (mass[rows, columns] > 0.05)[..., None]
        near = np.where(trusted, low[rows, columns] - c0, 0) * np.exp(-(distance / reach) ** 2)[..., None]
        out_lab = out_lab + _up(near.astype(np.float32), full)
    # cloth: one colour, a soft low-frequency light, and an edge smoothed the way a seamstress would (the mask is the cloth's share of what is around, so a chart's edge does not eat it)
    if cloth.any():
        around = ndimage.gaussian_filter(padded.astype(np.float32), cloth_smooth)
        share = ndimage.gaussian_filter((cloth & padded).astype(np.float32), cloth_smooth) / np.maximum(around, 1e-3)
        edge = np.clip((_up(share, full) - 0.44) / 0.12, 0, 1)
        edge = edge * edge * (3 - 2 * edge)
        core = ndimage.binary_erosion(cloth, iterations=3)
        core = core if core.sum() > 300 else cloth
        colour = np.median(lab[core], axis=0)
        mass = np.maximum(ndimage.gaussian_filter(core.astype(np.float32), 20), 1e-3)
        light = ndimage.gaussian_filter((lab[..., 0] - colour[0]) * core, 20) / mass
        cloth_lab = np.empty_like(out_lab)
        cloth_lab[..., 0] = colour[0] + _up(np.clip(light, -4, 4) * 0.5 * (1 - 0.6 * s), full)
        cloth_lab[..., 1], cloth_lab[..., 2] = colour[1], colour[2]
        out_lab = out_lab * (1 - edge[..., None]) + cloth_lab * edge[..., None]
        report['cloth'] = [round(float(v), 2) for v in colour]
    result = from_lab(out_lab)
    if s < 0.95:
        # a figure that keeps its pores keeps the map's finest grain
        grain = albedo - _up(_half(albedo), full)
        result = result + grain * (0.9 * (1 - s))
    weight = (1 - _up(protect, full))[..., None] * _up(padded.astype(np.float32), full)[..., None]
    return (albedo * (1 - weight) + np.clip(result, 0, 1) * weight).astype(np.float32), {**report, 'applied': True}
