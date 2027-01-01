"""What a garment is, worked out on the finished body (numpy only): which part of the body's surface each garment covers (the picture's masks, read through the body's own camera), the clean cut that bounds it, how far it stands off
the skin, and the solid shell that results; a skirt or a dress below the hips is a loft of rings about the legs. The cloth lies on the body by construction (it is the body's surface, moved out along its own normals by a measured ease),
so it cannot float, shred or be a paper shell. Lengths in the body frame (see wearlib.mm_of)."""
import math

import numpy as np

import wearlib as wl

# how far each kind of cloth may stand off the skin, in millimetres of a 1.72 m person (clear of the skin, then its own thickness)
KINDS = {
    'tight': {'ease': (0.0, 1.5), 'thickness': 1.8},      # socks, stockings, gloves, leggings, a bodysuit
    'fitted': {'ease': (1.0, 18.0), 'thickness': 2.6},    # a tee, jeans, a blouse, a bodice
    'loose': {'ease': (2.0, 70.0), 'thickness': 3.0},     # a coat, a sweater, wide sleeves
    'dress': {'ease': (1.5, 22.0), 'thickness': 2.6},     # the part of a dress or skirt that is fitted to the body, above the loft
    'skirt': {'ease': (1.5, 22.0), 'thickness': 2.6},
    'shoes': {'ease': (4.0, 14.0), 'thickness': 3.5},
}
CLEAR = 1.5     # mm: the inner face of any cloth is at least this far off the skin


def fill_holes(mask, max_pixels=6000):
    """The small holes of a mask filled (a segmenter leaves one where a ribbon's knot or a button sits): what is enclosed by the mask and smaller than `max_pixels` becomes part of it."""
    solid = mask > 0.5
    scale = 4
    h, w = solid.shape
    small = solid[:h // scale * scale, :w // scale * scale].reshape(h // scale, scale, w // scale, scale).mean(axis=(1, 3)) > 0.5
    bg = ~small
    reach = np.zeros_like(small)
    reach[0, :], reach[-1, :], reach[:, 0], reach[:, -1] = bg[0, :], bg[-1, :], bg[:, 0], bg[:, -1]
    for _ in range(small.shape[0] + small.shape[1]):
        grown = reach.copy()
        grown[1:] |= reach[:-1]; grown[:-1] |= reach[1:]; grown[:, 1:] |= reach[:, :-1]; grown[:, :-1] |= reach[:, 1:]
        grown &= bg
        if (grown == reach).all():
            break
        reach = grown
    holes = bg & ~reach
    if not holes.any() or holes.sum() * scale * scale > max_pixels * 4:
        return mask
    big = np.repeat(np.repeat(holes, scale, axis=0), scale, axis=1)
    out = mask.copy()
    out[:big.shape[0], :big.shape[1]] = np.maximum(out[:big.shape[0], :big.shape[1]], big.astype(out.dtype))
    return out


def edge_gap(mask, px, py, dx, dy, limit=90, step=0.5):
    """For points in a picture and an outward direction in it, the number of pixels from each to the edge of the mask (0 for a point outside the mask), found by marching along the direction."""
    h, w = mask.shape
    inside0 = wl.sample(mask[..., None].astype(np.float64), px, py)[:, 0] > 0.5
    gap = np.zeros(len(px))
    alive = inside0.copy()
    for k in range(1, int(limit / step) + 1):
        x, y = px + dx * k * step, py + dy * k * step
        on = wl.sample(mask[..., None].astype(np.float64), x, y)[:, 0] > 0.5
        gap[alive & on] = k * step
        alive &= on
        if not alive.any():
            break
    return gap


def diffuse(values, anchors, edges, iterations=400):
    """Fills a field over a surface from the points that have a value: each other point takes the average of its neighbours, the anchors held."""
    out = np.array(values, dtype=np.float64)
    both = np.concatenate([edges, edges[:, ::-1]])
    count = np.maximum(np.bincount(both[:, 0], minlength=len(out)), 1).astype(np.float64)
    known = anchors.copy()
    out[~known] = out[known].mean() if known.any() else 0.0
    for _ in range(iterations):
        total = np.zeros_like(out)
        np.add.at(total, both[:, 0], out[both[:, 1]])
        new = total / count
        new[known] = out[known]
        out = new
    return out


class Region:
    """One garment's patch of the body's surface: points, faces, per-point normals/weights/ease, the UV of every corner."""

    def __init__(self, v, f, n, weights, uv, source):
        self.v, self.f, self.n, self.w, self.uv, self.source = v, f, n, weights, uv, source   # source: for each point, the body point it came from (-1 for new ones)


def body_edges(body):
    if 'edges' not in body:
        body['edges'] = wl.edges_of(body['tris'])
    return body['edges']


def face_areas(v, f):
    return np.linalg.norm(wl.face_normals(v, f), axis=1) / 2


def dilate(mask, pixels):
    """A mask grown by some pixels (a square step per pixel)."""
    out = mask.copy()
    for _ in range(int(pixels)):
        grown = out.copy()
        grown[1:] = np.maximum(grown[1:], out[:-1]); grown[:-1] = np.maximum(grown[:-1], out[1:])
        step = grown.copy()
        step[:, 1:] = np.maximum(step[:, 1:], grown[:, :-1]); step[:, :-1] = np.maximum(step[:, :-1], grown[:, 1:])
        out = step
    return out


def garment_fields(body, masks, calibration, size, mm, normals=None, edge_pixels=3):
    """Per body point, how much each named mask covers it (the body seen through the picture's camera; a point's back is seen through its front, so a garment that wraps the body wraps it all round). Where the surface turns edge-on to
    the camera the point sits on the body's outline, which can lie a pixel or two outside a tight garment's: there the mask is read grown by a few pixels. Returns the soft scores (N, G) in the order of `masks`, the pixel positions and depths."""
    px, py, depth = wl.project(body['points'], 0, size, calibration)
    scores = np.zeros((len(px), len(masks)))
    edge = np.zeros(len(px))
    if normals is not None:
        edge = np.clip((0.6 - np.abs(normals[:, 2])) / 0.3, 0, 1)
    for k, (name, mask) in enumerate(masks.items()):
        plain = wl.sample(mask[..., None].astype(np.float64), px, py)[:, 0]
        if normals is not None and edge.any():
            grown = wl.sample(dilate(mask, edge_pixels)[..., None].astype(np.float64), px, py)[:, 0]
            plain = np.maximum(plain, grown * edge)
        scores[:, k] = plain
    return scores, px, py, depth


def label_fields(scores, body, mm, minimum=0.5, rounds=6):
    """A signed field for each garment (> 0 where it covers the body and no other garment covers it more), smoothed over the surface so the edge of a garment is one smooth curve."""
    edges = body_edges(body)
    fields = np.zeros_like(scores)
    for k in range(scores.shape[1]):
        others = np.delete(scores, k, axis=1)
        rival = np.maximum(minimum, others.max(axis=1) if others.shape[1] else minimum)
        fields[:, k] = scores[:, k] - rival
    return wl.smooth(fields, edges, rounds, keep=0.4)


def carve_region(body, normals, field, attributes, mm, speck_mm2=250.0, hole_mm2=900.0, rim_rounds=70):
    """The patch of the body where `field` >= 0: islands too small to be cloth dropped, holes too small to be a hole filled, then the cut along the zero line and its edge drawn smooth."""
    v, f = body['points'], body['tris']
    areas = face_areas(v, f)
    unit2 = (mm * 1.0) ** 2
    field = wl.clean_field(field, f, areas, body_edges(body), speck_mm2 * unit2, hole_mm2 * unit2)
    cleaned = field.copy()
    attrs = {'n': normals, 'w': body['weights'].astype(np.float64), 'id': np.arange(len(v), dtype=np.float64)[:, None], **attributes}
    v2, f2, a2, parent, corner = wl.cut_iso(v, f, field, attrs)
    if not len(f2):
        return None
    # the biggest connected part, and no sliver
    part = wl.components(f2, len(v2))
    owner = part[f2[:, 0]]
    ids, counts = np.unique(owner, return_counts=True)
    keep_ids = ids[counts >= max(40, counts.max() * 0.02)]
    keep = np.isin(owner, keep_ids)
    f2, parent, corner = f2[keep], parent[keep], corner[keep]
    used = np.unique(f2)
    remap = -np.ones(len(v2), np.int64)
    remap[used] = np.arange(len(used))
    v2 = v2[used]
    f2 = remap[f2]
    a2 = {k: arr[used] for k, arr in a2.items()}
    # a patch with a corner pinched to one triangle at its rim is not a hem: straighten the rim
    v2 = wl.straighten_rim(v2, f2, rim_rounds)
    uv = np.einsum('fck,fkj->fcj', corner, body['uv'][parent])
    return {'v': v2, 'f': f2, 'n': a2['n'] / np.maximum(np.linalg.norm(a2['n'], axis=1, keepdims=True), 1e-12), 'w': a2['w'], 'uv': uv, 'src': np.round(a2['id'][:, 0]).astype(np.int64), 'parent': parent, 'cleaned': cleaned, 'extra': {k: a2[k] for k in attributes}}


def ease_from_picture(region, mask, calibration, size, mm, kind, edges):
    """How far the cloth stands off the skin over the whole patch. A tight garment is as close as cloth is; any other is read from the picture: where the surface faces sideways, how far the garment's silhouette lies beyond the body's own,
    and the rest of the patch takes what its neighbours round the body at that height say."""
    lo, hi = (KINDS[kind]['ease'][0] * mm, KINDS[kind]['ease'][1] * mm)
    v, n = region['v'], region['n']
    if kind == 'tight':
        return np.full(len(v), lo)
    px, py, depth = wl.project(v, 0, size, calibration)
    focal = (size / 2) / math.tan(wl.FOV / 2)
    # a pixel is this long in the body frame at the depth of the point
    unit = depth / (focal * calibration[0])
    plane = np.hypot(n[:, 0], n[:, 1])
    # only where the surface turns edge-on to the camera does the garment's outline say how far it stands off
    side = (np.abs(n[:, 2]) < 0.38) & (plane > 0.85)
    dx, dy = n[:, 0] / np.maximum(plane, 1e-9), -n[:, 1] / np.maximum(plane, 1e-9)
    gap_px = np.zeros(len(v))
    if side.any():
        gap_px[side] = edge_gap(mask, px[side], py[side], dx[side], dy[side])
    measured = np.clip(gap_px * unit / np.maximum(plane, 0.3), lo, hi)
    anchors = side & (gap_px > 0)
    if anchors.sum() < 8:
        return np.full(len(v), lo)
    e = diffuse(measured, anchors, edges, 300)
    e = wl.smooth(e, edges, 25, keep=0.3)
    return np.clip(e, lo, hi)


def shell(region, ease, kind, mm, clear=CLEAR):
    """The solid cloth: the patch moved out along its normals by clear + ease (the inner face) and by its own thickness more (the outer), closed with a rim. Returns the vertices (outer then inner), the triangles, the UV of each triangle's corners and the
    body point under each vertex."""
    t = KINDS[kind]['thickness'] * mm
    inner = region['v'] + region['n'] * (clear * mm + ease)[:, None]
    outer = inner + region['n'] * t
    v, faces, ref = wl.solid(outer, inner, region['f'])
    tris, uv = wl.triangulate(faces, ref, region['uv'])
    return v, tris, uv


def bridge_valleys(outer, normal, edges, rim, cap, rounds=80, rate=0.5):
    """Cloth is taut across a valley: where a point of the outer face lies below the mean of its neighbours (the cleavage between two breasts, the hollow of a collarbone) it is raised toward that mean, along its normal,
    and never lowered, so a bust is bridged and not sucked into the groove. Returns the extra push of every point (never more than `cap`, the rim never moves)."""
    both = np.concatenate([edges, edges[:, ::-1]])
    count = np.maximum(np.bincount(both[:, 0], minlength=len(outer)), 1).astype(np.float64)[:, None]
    pos = np.array(outer, dtype=np.float64)
    total = np.zeros(len(pos))
    for _ in range(rounds):
        sums = np.zeros_like(pos)
        np.add.at(sums, both[:, 0], pos[both[:, 1]])
        depth = ((sums / count - pos) * normal).sum(axis=1)
        push = np.clip(depth, 0.0, None) * rate
        push = np.minimum(push, np.maximum(cap - total, 0.0))
        push[rim] = 0.0
        if push.max() < 1e-7:
            break
        pos += normal * push[:, None]
        total += push
    return total


def row_to_y(py, depth, size, calibration):
    """The height in the body frame of a picture row seen at a given depth (the camera looks level at the middle of the body)."""
    focal = (size / 2) / math.tan(wl.FOV / 2)
    s, dx, dy = calibration
    return -((py - dy - size / 2) / s) / focal * depth


def shoe_field(body, mask_score, field, px, py, depth, size, calibration, mm, foot_weight, normals, lower=0.0):
    """Where a shoe is on the body: what the picture's mask covers, plus everything the foot's own bones move (so the toes and the sole are never left out by a pixel of perspective), up to the opening: the height of the mask's top at the ankle."""
    inside = mask_score > 0.5
    if not inside.any():
        return field
    rows = py[inside]
    top = np.percentile(rows, 0.5)
    near_top = inside & (py < top + 10)
    y_open = float(np.median(body['points'][near_top, 1])) - lower
    foot = foot_weight - 0.3
    out = np.maximum(field, np.minimum(foot, 0.4))
    # the opening is a level line, a little above the ankle bones
    out = np.minimum(out, (y_open - body['points'][:, 1]) / (12 * mm) * 0.5)
    return out, y_open


def shoe_ease(region, kind_name, mm, edges, sole_mm, upper_mm):
    """A shoe's ease: a close upper everywhere, a thick sole under the foot."""
    n = region['n']
    down = np.clip((-n[:, 1] - 0.25) / 0.5, 0, 1)
    down = wl.smooth(down, edges, 6, keep=0.3)
    e = (upper_mm + (sole_mm - upper_mm) * down) * mm
    return wl.smooth(e, edges, 12, keep=0.3)


# ---- skirts and dresses: a fitted top and a loft below the crotch ---------------------------------------------------------------
def crotch_height(body):
    """Where the legs part: going down the middle line, the first level at which the body's surface has no point near it any more."""
    p = body['points']
    top, bottom = p[:, 1].max() * 0.25, p[:, 1].min() * 0.35
    step = (top - bottom) / 160
    y = top
    while y > bottom:
        slab = (np.abs(p[:, 1] - y) < step * 1.2) & (np.abs(p[:, 0]) < 0.007)
        if not slab.any():
            return float(y + step)
        y -= step
    return float(bottom)


def waist_height(body):
    """The level of the narrowest part of the trunk between the hips and the chest."""
    p = body['points']
    lo, hi = p[:, 1].max() * 0.16, p[:, 1].max() * 0.52
    best, where = 1e9, lo
    for y in np.linspace(lo, hi, 60):
        slab = (np.abs(p[:, 1] - y) < 0.004) & (np.abs(p[:, 0]) < 0.17)
        if slab.sum() > 20:
            width = np.ptp(p[slab, 0]) + np.ptp(p[slab, 2]) * 0.5
            if width < best:
                best, where = width, float(y)
    return where


def _row_of_y(y, depth, size, calibration):
    focal = (size / 2) / math.tan(wl.FOV / 2)
    s, dx, dy = calibration
    return size / 2 - (y / depth) * focal * s + dy


def _x_of_col(col, depth, size, calibration):
    focal = (size / 2) / math.tan(wl.FOV / 2)
    s, dx, dy = calibration
    return (col - dx - size / 2) / s / focal * depth


def mask_extents(mask, y, depth, size, calibration):
    """The garment's left and right edge, in the body frame, on the level y (seen from the front camera): (x_low, x_high) or None."""
    row = int(round(_row_of_y(y, depth, size, calibration)))
    if row < 0 or row >= mask.shape[0]:
        return None
    cols = np.nonzero(mask[row] > 0.5)[0]
    if not len(cols):
        return None
    return _x_of_col(cols.min(), depth, size, calibration), _x_of_col(cols.max() + 1, depth, size, calibration)


def mask_bottom(mask, x, depth, size, calibration):
    """The level (body frame) of the lowest pixel of the garment in the picture column that x falls in, or None."""
    focal = (size / 2) / math.tan(wl.FOV / 2)
    s, dx, dy = calibration
    col = int(round(x / depth * focal * s + size / 2 + dx))
    if col < 0 or col >= mask.shape[1]:
        return None
    rows = np.nonzero(mask[:, col] > 0.5)[0]
    if not len(rows):
        return None
    return -((rows.max() + 1 - dy - size / 2) / s) / focal * depth


def superellipse_radius(theta, a, b, n=2.6):
    c, s = np.abs(np.cos(theta)), np.abs(np.sin(theta))
    return 1.0 / ((c / a) ** n + (s / b) ** n) ** (1.0 / n)


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def loft_below(body, region, outer0, inner0, loop, mask, mm, calibration, size, thickness, hem_rows_mm=5.0, blend_mm=60.0):
    """The part of a skirt or dress below the fitted top: rings from the open loop of the top down to the hem, each ring blended from the loop's own shape to the picture's silhouette (a superellipse about the middle of the garment, never inside the legs).
    Returns new outer points, new inner points, the quads as rows of point numbers (the loop's points first: their numbers are `loop`, then ring after ring), the rings' own (column, row) UV, the number of rows, and `hem`: the point numbers of the last ring."""
    p = body['points']
    columns = len(loop)
    base = np.asarray(outer0)[loop]            # (C, 3) the loop of the outer face
    inside = np.asarray(inner0)[loop]
    centre = base.mean(axis=0)
    y0 = base[:, 1]
    angle = np.arctan2(base[:, 2] - centre[2], base[:, 0] - centre[0])
    # the hem: each column's own level from the picture's lowest pixel at its x (the front's, and the back takes the same)
    depth = wl.DISTANCE - centre[2]
    hem = np.zeros(columns)
    got = np.zeros(columns, bool)
    for i in range(columns):
        h = mask_bottom(mask, base[i, 0], wl.DISTANCE - (centre[2] + 0.06), size, calibration)
        if h is not None:
            hem[i], got[i] = h, True
    if not got.any():
        return None
    hem[~got] = np.median(hem[got])
    # smooth along the ring (a hem is a curve)
    order = np.argsort(angle)
    for _ in range(6):
        hem[order] = 0.5 * hem[order] + 0.25 * (np.roll(hem[order], 1) + np.roll(hem[order], -1))
    rows = int(max(4, math.ceil(float((y0 - hem).max()) / (hem_rows_mm * mm))))
    blend_rows = max(2, int(blend_mm / hem_rows_mm))
    ring_outer = np.zeros((rows + 1, columns, 3))
    ring_inner = np.zeros((rows + 1, columns, 3))
    ring_outer[0], ring_inner[0] = base, inside
    # the half-width and middle of the silhouette at each level, and the legs' reach
    depth_mid = wl.DISTANCE - centre[2]
    ratio0 = max(0.5, min(1.0, np.ptp(base[:, 2]) / max(np.ptp(base[:, 0]), 1e-9)))
    # the silhouette and the legs' reach at every level first, then smoothed down the garment (a picture's edge jitters by a pixel, and a leg's reach is read from a thin slice of the body)
    mids = np.zeros(rows + 1)
    half_width = np.zeros(rows + 1)
    middle = np.zeros(rows + 1)
    need = np.zeros((rows + 1, 90))
    for k in range(1, rows + 1):
        level = y0 + (hem - y0) * (k / rows)
        y_mid = float(level.mean())
        mids[k] = y_mid
        ext = mask_extents(mask, y_mid, depth_mid, size, calibration)
        if ext is None:
            ext = (centre[0] - np.ptp(base[:, 0]) / 2, centre[0] + np.ptp(base[:, 0]) / 2)
        middle[k] = 0.5 * (ext[0] + ext[1])
        half_width[k] = max(0.5 * (ext[1] - ext[0]), 1e-3)
    half_width[0], middle[0] = half_width[1], middle[1]

    def along(values, rounds):
        values = values.copy()
        for _ in range(rounds):
            values[1:-1] = 0.5 * values[1:-1] + 0.25 * (values[:-2] + values[2:])
        return values
    half_width = along(half_width, 14)
    middle = along(middle, 14)
    for k in range(1, rows + 1):
        slab = np.abs(p[:, 1] - mids[k]) < 9 * mm
        if slab.any():
            rel = p[slab][:, [0, 2]] - np.array([middle[k], centre[2]])
            bins = np.round(np.degrees(np.arctan2(rel[:, 1], rel[:, 0])) / 4).astype(int) % 90
            np.maximum.at(need[k], bins, np.hypot(rel[:, 0], rel[:, 1]))
    # a bin with no point takes its neighbours' reach, and the reach is the same from one level to the next
    for _ in range(3):
        need = np.maximum(need, 0.5 * (np.roll(need, 1, axis=1) + np.roll(need, -1, axis=1)) * 0.98)
    need = np.maximum.reduce([need, np.roll(need, 1, axis=0), np.roll(need, -1, axis=0)])
    col_bins = np.round(np.degrees(angle) / 4).astype(int) % 90
    radius_grid = np.zeros((rows + 1, columns))
    for k in range(1, rows + 1):
        b_ = half_width[k] * ratio0
        radius_grid[k] = superellipse_radius(angle, half_width[k], b_)
        reach = np.maximum.reduce([need[k][(col_bins + d) % 90] for d in (-1, 0, 1)]) + (dl_clear(mm) + thickness + 1.0 * mm)
        radius_grid[k] = np.maximum(radius_grid[k], reach)
    # soften the radius down and round the garment, never going back inside the legs' reach
    reach_floor = radius_grid.copy()
    for _ in range(10):
        soft = radius_grid.copy()
        soft[1:-1] = 0.5 * radius_grid[1:-1] + 0.25 * (radius_grid[:-2] + radius_grid[2:])
        soft[:, :] = 0.5 * soft + 0.25 * (np.roll(soft, 1, axis=1) + np.roll(soft, -1, axis=1))
        radius_grid = np.maximum(soft, reach_floor * 0.0 + 0.0)
        # (no floor from the smoothing of the rows themselves: the floor below keeps the legs out)
    need_floor = np.zeros_like(radius_grid)
    for k in range(1, rows + 1):
        need_floor[k] = np.maximum.reduce([need[k][(col_bins + d) % 90] for d in (-1, 0, 1)]) + (dl_clear(mm) + thickness + 0.5 * mm)
    radius_grid = np.maximum(radius_grid, need_floor)
    # a skirt only flares as it falls: the corners of a hem drawn in a picture must not curl it back in
    for k in range(min(blend_rows, rows), rows + 1):
        radius_grid[k] = np.maximum(radius_grid[k], radius_grid[k - 1])
    for k in range(1, rows + 1):
        level = y0 + (hem - y0) * (k / rows)
        radius = radius_grid[k]
        target = np.stack([middle[k] + radius * np.cos(angle), level, centre[2] + radius * np.sin(angle)], axis=1)
        s = smoothstep(k / blend_rows)
        here = (1 - s) * base + s * target
        here[:, 1] = level
        ring_outer[k] = here
        out_dir = np.stack([np.cos(angle), np.zeros(columns), np.sin(angle)], axis=1)
        ring_inner[k] = ring_outer[k] - out_dir * thickness
    # smooth the rings along the ring and down, so the skirt is one soft surface
    for _ in range(3):
        for r in (ring_outer, ring_inner):
            interior = r[1:-1].copy()
            r[1:-1] = 0.5 * interior + 0.25 * (np.roll(interior, 1, axis=1) + np.roll(interior, -1, axis=1))
    return ring_outer, ring_inner, hem, angle


def dl_clear(mm):
    return CLEAR * mm


def body_slice(body, y):
    """The body's surface cut by the level y, below the arms: the points where its edges cross it, with the skin weights there, in order round the middle."""
    p, f = body['points'], body['tris']
    above = p[:, 1] >= y
    cross = above[f].sum(axis=1)
    tri = f[(cross == 1) | (cross == 2)]
    edges = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    edges = edges[above[edges[:, 0]] != above[edges[:, 1]]]
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    a, b = edges[:, 0], edges[:, 1]
    t = ((y - p[a, 1]) / (p[b, 1] - p[a, 1]))[:, None]
    pts = p[a] * (1 - t) + p[b] * t
    wts = body['weights'][a] * (1 - t) + body['weights'][b] * t
    # keep the trunk: the points near the middle line (the arms are far to the side at this level only when the cut is high)
    centre = np.median(pts[:, [0, 2]], axis=0)
    ang = np.arctan2(pts[:, 2] - centre[1], pts[:, 0] - centre[0])
    order = np.argsort(ang)
    return pts[order], wts[order], ang[order]



def skirt_piece(body, region, ease, mask, mm, calibration, size, kind, groups=None, y_top=None):
    """A skirt or a dress: the fitted top (region, shelled as any garment) and below it the loft to the hem. Returns a piece dict like `shell` makes, with `slots` (0: the body's UV, 1: the loft's own) and the skin weights."""
    t = KINDS[kind]['thickness'] * mm
    if region is None:
        # a skirt hangs from a waistband: its first ring is the body's own slice at the level asked, a little off the skin
        pts, wts, ang = body_slice(body, y_top)
        centre = pts[:, [0, 2]].mean(axis=0)
        radial = np.stack([pts[:, 0] - centre[0], np.zeros(len(pts)), pts[:, 2] - centre[1]], axis=1)
        radial /= np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-9)
        inner0 = pts + radial * (CLEAR + 1.0) * mm
        outer0 = inner0 + radial * t
        lowest = list(range(len(pts)))
        region = {'v': pts[:0], 'f': np.zeros((0, 3), np.int64), 'uv': np.zeros((0, 3, 2)), 'w': wts[:0], 'n': pts[:0]}
        loop_weights = wts
        n_head = len(pts)
    else:
        inner0 = region['v'] + region['n'] * (CLEAR * mm + ease)[:, None]
        outer0 = inner0 + region['n'] * t
        loops = wl.boundary_loops(region['f'])
        # the lowest of the loops that go all the way round is where the loft starts
        reach = [float(np.ptp(region['v'][lp, 0]) + np.ptp(region['v'][lp, 2])) for lp in loops]
        biggest = max(reach)
        full = [lp for lp, r in zip(loops, reach) if r > 0.6 * biggest]
        lowest = min(full, key=lambda lp: region['v'][lp, 1].mean())
        loop_weights = region['w'][lowest]
        n_head = 0
    out = loft_below(body, region, outer0, inner0, lowest, mask, mm, calibration, size, t)
    if out is None:
        return None
    ring_outer, ring_inner, hem, angle = out
    columns = len(lowest)
    rows = ring_outer.shape[0] - 1
    n0 = len(outer0)
    head_w = loop_weights if n_head else region['w']
    # points: the region's, then ring after ring (rings 1..rows)
    outer = np.concatenate([outer0, ring_outer[1:].reshape(-1, 3)])
    inner = np.concatenate([inner0, ring_inner[1:].reshape(-1, 3)])
    index = np.zeros((rows + 1, columns), np.int64)
    index[0] = lowest
    index[1:] = n0 + np.arange(rows * columns).reshape(rows, columns)
    # the loop's points in the order of their angle, so the quads close round the skirt
    order = np.argsort(angle)
    inv = np.arange(columns)[order]
    faces = [tuple(t_) for t_ in region['f']]
    uv_faces = [region['uv'][i] for i in range(len(region['f']))]
    slots = [0] * len(region['f'])
    # a ring is a closed curve: columns in angle order. Quads between neighbours in that order.
    # the direction a face runs must agree with the fitted top: outward normals up and out
    for k in range(rows):
        for j in range(columns):
            a, b = order[j], order[(j + 1) % columns]
            p00, p01 = index[k, a], index[k, b]
            p10, p11 = index[k + 1, a], index[k + 1, b]
            u0, u1 = j / columns, (j + 1) / columns
            v0, v1 = k / rows, (k + 1) / rows
            faces.append((int(p00), int(p11), int(p10)))
            uv_faces.append(np.array([[u0, v0], [u1, v1], [u0, v1]]))
            faces.append((int(p00), int(p01), int(p11)))
            uv_faces.append(np.array([[u0, v0], [u1, v0], [u1, v1]]))
            slots += [1, 1]
    faces = np.array(faces, dtype=np.int64)
    uv_faces = np.array(uv_faces)
    v, polygons, ref = wl.solid(outer, inner, faces)
    tris, uv = wl.triangulate(polygons, ref, uv_faces)
    # slot of every triangle: that of the surface face it comes from
    tri_slots = []
    for i, polygon in enumerate(polygons):
        for _ in range(len(polygon) - 2):
            tri_slots.append(slots[ref[i][0]])
    # the skin weights: the fitted top's own, then the skirt's: the hips and the two thighs, more of a thigh the lower and the more to its side
    w = np.zeros((outer.shape[0], body['weights'].shape[1]))
    w[:n0] = head_w
    if groups:
        hips, left, right = groups['hips'], groups['left'], groups['right']
        loop_w = head_w[lowest] if n_head == 0 else head_w
        for k in range(1, rows + 1):
            tk = k / rows
            leg_share = max(0.92 * smoothstep(tk * 1.1), 0.34 * smoothstep(tk * 7.0))      # the lower, the more it follows the thighs (and from the first rings a third, or a thigh coming forward goes through)
            keep_hips = 1.0 - leg_share
            x = ring_outer[k][:, 0]
            side_left = smoothstep((x + 0.012) / 0.024)
            target = np.zeros((columns, w.shape[1]))
            target[:, hips] = keep_hips
            target[:, left] = (1 - keep_hips) * side_left
            target[:, right] = (1 - keep_hips) * (1 - side_left)
            s_k = smoothstep(k / 6.0)
            w[n0 + (k - 1) * columns: n0 + k * columns] = (1 - s_k) * loop_w + s_k * target
        w = wl.smooth(w, wl.edges_of(faces), 3, keep=0.6)
        w[:n0] = head_w
    return {'v': v, 'tris': tris, 'uv': uv, 'slots': np.array(tri_slots), 'outer_count': len(faces), 'half': len(outer), 'n_top': n0, 'rows': rows, 'columns': columns, 'index': index,
            'outer_rows': ring_outer, 'faces_surface': faces, 'w_half': w, 'hem': hem}


# ---- UV: the body's own charts (their seams are where the skin was cut), every one at the same texel density ---------------------------------
def repack_uv(v, f, uv, margin):
    """The patch's UV islands (the pieces of the body's UV layout that are still joined) each scaled to the same number of texels per unit of cloth, and packed into one square. `uv` (faces, 3, 2) as the glTF stores it; `margin` in body-frame length between islands.
    Returns (faces, 3, 2) and the share of the square the islands fill."""
    m = len(f)
    parent = np.arange(m)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    edge_faces = {}
    for fi in range(m):
        for k in range(3):
            a, b = int(f[fi, k]), int(f[fi, (k + 1) % 3])
            key = (a, b) if a < b else (b, a)
            edge_faces.setdefault(key, []).append((fi, k))
    for key, users in edge_faces.items():
        if len(users) != 2:
            continue
        (f1, k1), (f2, k2) = users
        a1, b1 = uv[f1, k1], uv[f1, (k1 + 1) % 3]
        a2, b2 = uv[f2, k2], uv[f2, (k2 + 1) % 3]
        # the same edge runs the other way in the neighbour: its end points must carry the same UV
        if np.abs(a1 - b2).max() < 1e-5 and np.abs(b1 - a2).max() < 1e-5:
            parent[find(f1)] = find(f2)
    island = np.array([find(i) for i in range(m)])
    ids, inverse = np.unique(island, return_inverse=True)
    area3 = np.linalg.norm(wl.face_normals(v, f), axis=1) / 2
    cross = (uv[:, 1, 0] - uv[:, 0, 0]) * (uv[:, 2, 1] - uv[:, 0, 1]) - (uv[:, 2, 0] - uv[:, 0, 0]) * (uv[:, 1, 1] - uv[:, 0, 1])
    areauv = np.abs(cross) / 2
    out = np.zeros_like(uv)
    boxes = []
    for k in range(len(ids)):
        mine = np.nonzero(inverse == k)[0]
        a3, au = float(area3[mine].sum()), float(areauv[mine].sum())
        scale = np.sqrt(a3 / au) if au > 1e-14 else 1.0
        low = uv[mine].reshape(-1, 2).min(axis=0)
        moved = (uv[mine] - low) * scale
        out[mine] = moved
        size = moved.reshape(-1, 2).max(axis=0)
        boxes.append((mine, size))
    order = sorted(range(len(boxes)), key=lambda i: -boxes[i][1][1])
    total = sum((boxes[i][1][0] + margin) * (boxes[i][1][1] + margin) for i in range(len(boxes)))
    side = np.sqrt(total / 0.72)
    for _ in range(40):
        x = y = row = 0.0
        place = {}
        ok = True
        for i in order:
            w, h = boxes[i][1][0] + margin, boxes[i][1][1] + margin
            if x + w > side:
                x, y, row = 0.0, y + row, 0.0
            if w > side:
                ok = False
                break
            place[i] = (x, y)
            x += w
            row = max(row, h)
        if ok and y + row <= side:
            break
        side *= 1.04
    final = np.zeros_like(uv)
    for i, (mine, size) in enumerate(boxes):
        px, py = place[i]
        final[mine] = (out[mine] + np.array([px + margin / 2, py + margin / 2])) / side
    return final, float(total / (side * side))
