"""Measuring a body: the same code reads a sculpt (a lumpy Pixal3D mesh), the picture's silhouette, and the parametric base itself, so that a number
taken from one can be compared with the same number taken from another.

Everything is a horizontal cross-section: a body standing in a T-pose (or the base in its A-pose with its arms cut away) is cut at many heights, and
each cut says, per connected piece, how wide it is (x), how deep (y) and how long its outline is (girth). Landmarks (neck, bust, waist, hip, crotch,
knee, calf, ankle) are found as extremes of those curves, and every measurement is a fraction of the stature, so units do not matter.
Frame used here: x sideways, y front to back, z up. The sculpt's own scale is found against the picture (`align_sculpt`).
"""
import numpy as np

MIN_GAP = 0.004   # of the stature: legs closer than this count as touching
LEVELS = 360      # cuts per stature


# ---------------------------------------------------------------- sections

class Sections:
    """Cuts a triangle mesh with horizontal planes, fast for millions of triangles (sorted by lowest corner)."""

    def __init__(self, vertices, triangles):
        tri = np.asarray(vertices, dtype=np.float32)[np.asarray(triangles)]
        zmin, zmax = tri[:, :, 2].min(1), tri[:, :, 2].max(1)
        order = np.argsort(zmin)
        self.tri, self.zmin, self.zmax = tri[order], zmin[order], zmax[order]
        span = self.zmax - self.zmin
        limit = float(np.percentile(span, 99.5)) * 1.5 + 1e-6
        self.limit = limit
        self.long = np.flatnonzero(span > limit)
        self.bottom = float(self.zmin[0])
        self.top = float(self.zmax.max())

    def cut(self, z):
        """Segments (n, 2, 3) where the plane height z crosses the mesh."""
        lo = np.searchsorted(self.zmin, z - self.limit, 'left')
        hi = np.searchsorted(self.zmin, z, 'right')
        index = np.unique(np.concatenate([np.arange(lo, hi), self.long])) if len(self.long) else np.arange(lo, hi)
        index = index[(self.zmin[index] <= z) & (self.zmax[index] > z)]
        if len(index) == 0:
            return np.zeros((0, 2, 3), np.float32)
        tri = self.tri[index]
        above = tri[:, :, 2] > z
        points, flags = [], []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            p, q = tri[:, a], tri[:, b]
            crossing = above[:, a] != above[:, b]
            t = (z - p[:, 2]) / np.where(crossing, q[:, 2] - p[:, 2], 1)
            points.append(p + (q - p) * t[:, None])
            flags.append(crossing)
        points, flags = np.stack(points, 1), np.stack(flags, 1)
        return points[flags].reshape(-1, 2, 3)


def perimeter(xy, bins=180):
    """Length of the outer outline of a cut: the farthest point at each angle around the middle (a body section is star-shaped), so double walls,
    underwear shells and inner junk of a sculpt do not count."""
    lo, hi = xy.min(0), xy.max(0)
    c = (lo + hi) / 2
    d = xy - c
    r = np.hypot(d[:, 0], d[:, 1])
    a = ((np.arctan2(d[:, 1], d[:, 0]) + np.pi) / (2 * np.pi) * bins).astype(int) % bins
    far = np.zeros(bins)
    np.maximum.at(far, a, r)
    ok = far > 0
    if ok.sum() < 8:
        return np.nan
    idx = np.arange(bins)
    far = np.interp(idx, idx[ok], far[ok], period=bins)
    far = np.median(np.stack([np.roll(far, 1), far, np.roll(far, -1)]), 0)
    t = (idx + 0.5) / bins * 2 * np.pi - np.pi
    p = np.stack([far * np.cos(t), far * np.sin(t)], 1)
    return float(np.linalg.norm(p - np.roll(p, -1, 0), axis=1).sum())


def pieces_of(segments, gap):
    """Connected pieces of one cut, seen from the front: (x0, x1, y0, y1, girth) per piece, left to right."""
    if len(segments) == 0:
        return np.zeros((0, 5))
    x = segments[:, :, 0]
    lo, hi = x.min(1), x.max(1)
    order = np.argsort(lo)
    lo, hi, segs = lo[order], hi[order], segments[order]
    reach = np.maximum.accumulate(hi)
    starts = np.concatenate([[True], lo[1:] > reach[:-1] + gap])
    ids = np.cumsum(starts) - 1
    y = segs[:, :, 1]
    out = []
    for k in range(ids[-1] + 1):
        m = ids == k
        out.append((lo[m].min(), hi[m].max(), y[m].min(), y[m].max(), perimeter(segs[m][:, :, :2].reshape(-1, 2))))
    return np.array(out)


class Profile:
    """The cuts of one body: heights above the floor and the pieces at each."""

    def __init__(self, z, pieces, stature, cx=None):
        self.z, self.pieces, self.S = np.asarray(z), pieces, float(stature)
        self.cx = cx

    @classmethod
    def of_mesh(cls, sections, floor, top, stature=None, gap=None, levels=LEVELS):
        stature = stature or (top - floor)
        z = np.linspace(floor + stature * 0.002, top - stature * 0.002, int(levels))
        gap = MIN_GAP * stature if gap is None else gap
        return cls(z - floor, [pieces_of(sections.cut(v), gap) for v in z], stature)

    @classmethod
    def of_mask(cls, mask, gap_px=3, lift=0.0):
        """From a silhouette picture (True = body): rows become levels, x in pixels; no depth or girth."""
        rows = np.flatnonzero(mask.any(1))
        top, bottom = rows[0], rows[-1]
        stature = float(bottom - top) - lift
        z, pieces = [], []
        for r in range(top, bottom + 1 - int(round(lift))):
            row = mask[r]
            edge = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
            s, e = np.flatnonzero(edge == 1), np.flatnonzero(edge == -1) - 1
            keep = [0]
            runs = [[s[0], e[0]]] if len(s) else []
            for a, b in zip(s[1:], e[1:]):
                if a - runs[-1][1] <= gap_px:
                    runs[-1][1] = b
                else:
                    runs.append([a, b])
            runs = [run for run in runs if run[1] - run[0] >= 2]
            z.append(bottom - r - lift)
            pieces.append(np.array([(a, b, np.nan, np.nan, np.nan) for a, b in runs]).reshape(-1, 5))
        order = np.argsort(z)
        return cls(np.array(z)[order], [pieces[i] for i in order], stature)

    # -- helpers
    def center(self):
        """x of the body's axis: the middle of the whole width between 0.30 and 0.60 of the stature."""
        mids = []
        for z, p in zip(self.z, self.pieces):
            if len(p) and 0.30 * self.S < z < 0.60 * self.S:
                mids.append((p[0, 0] + p[-1, 1]) / 2)
        self.cx = float(np.median(mids)) if mids else 0.0
        return self.cx

    def central(self, i):
        """The piece holding the body axis at level i, or None where it is a gap (legs apart)."""
        for p in self.pieces[i]:
            if p[0] <= self.cx <= p[1]:
                return p
        return None

    def sides(self, i):
        """(left, right) pieces next to the axis where it is a gap: the legs."""
        left = [p for p in self.pieces[i] if (p[0] + p[1]) / 2 < self.cx]
        right = [p for p in self.pieces[i] if (p[0] + p[1]) / 2 >= self.cx]
        if not left or not right:
            return None
        return left[-1], right[0]

    def index(self, fraction):
        return int(np.clip(np.searchsorted(self.z, fraction * self.S), 0, len(self.z) - 1))


def smooth(values, width=7):
    """Moving average over neighbouring levels (triangular weights), ignoring gaps (nan): smooth enough that an extreme moves continuously."""
    values = np.asarray(values, dtype=float)
    h = width // 2
    kernel = np.array([h + 1 - abs(i) for i in range(-h, h + 1)], dtype=float)
    ok = ~np.isnan(values)
    v = np.where(ok, values, 0.0)
    num = np.convolve(v, kernel, 'same')
    den = np.convolve(ok.astype(float), kernel, 'same')
    out = np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)
    return np.where(ok | (den > 0.5 * kernel.sum()), out, np.nan)


def arm_band(profile, width_limit=0.45):
    """The levels where the central piece is as wide as arms held out sideways. Empty for a body with its arms down."""
    S = profile.S
    levels = []
    for i in range(len(profile.z)):
        c = profile.central(i)
        if c is not None and (c[1] - c[0]) > width_limit * S:
            levels.append(i)
    return levels


# ---------------------------------------------------------------- landmarks

CHANNELS = ('w', 'd', 'g')


def channel_curves(profile):
    """Per level: trunk (central piece, arms excluded) width, depth, girth; nan where the central piece is arms or a gap."""
    S, n = profile.S, len(profile.z)
    w, d, g = (np.full(n, np.nan) for _ in range(3))
    for i in range(n):
        c = profile.central(i)
        if c is None:
            continue
        if (c[1] - c[0]) > 0.40 * S:
            continue
        w[i], d[i], g[i] = (c[1] - c[0]), c[3] - c[2], c[4]
    return w, d, g


def leg_curves(profile):
    """Per level, the two legs separately (nan while they touch or are one piece): left width/depth/girth, right width/depth/girth."""
    n = len(profile.z)
    out = np.full((n, 6), np.nan)
    for i in range(n):
        if profile.central(i) is not None:
            continue
        s = profile.sides(i)
        if s is None:
            continue
        for k, p in enumerate(s):
            out[i, 3 * k:3 * k + 3] = (p[1] - p[0], p[3] - p[2], p[4])
    return out


def analyze(profile, has_depth=True, shoulder=None, forced=None):
    """Landmarks and measurements of one body profile, as fractions of the stature (heights above the floor included). Missing things are absent.
    `shoulder`: (height, sideways reach) when the profile does not show them (a base with its arms cut off); the T-pose shows them itself.
    `forced`: landmark heights (fractions) to use instead of finding them, e.g. those read off the picture's clean silhouette.
    Heights are found on the width curves (a silhouette has nothing else) and refined between levels; depth and girth are read at those heights."""
    forced = forced or {}
    S = profile.S
    profile.center()
    w, d, g = channel_curves(profile)
    legs = leg_curves(profile)
    lw, ld, lg = smooth(w), smooth(d), smooth(g)
    lwv = np.where(lw > 0.07 * S, lw, np.nan)       # a hairline bridge between the legs is not a trunk
    z = profile.z
    n = len(z)
    m = {}
    nan = float('nan')

    def zat(pos):
        return float(np.interp(pos, np.arange(n), z)) / S

    def at(curve, pos):
        lo = int(np.floor(pos)); hi = min(lo + 1, n - 1); t = pos - lo
        a, b = curve[lo], curve[hi]
        if np.isnan(a) or np.isnan(b):
            a = b = a if not np.isnan(a) else b
            if np.isnan(a):
                return nan
        return float(a * (1 - t) + b * t) / S

    def argwithin(curve, lo, hi, fn):
        """Position (fractional index) of the extreme of a curve between two heights, refined by a parabola through its neighbours."""
        a, b = profile.index(lo), profile.index(hi)
        if b <= a:
            return None
        seg = curve[a:b + 1]
        if np.all(np.isnan(seg)):
            return None
        i = a + int(fn(seg))
        if 0 < i < n - 1 and not np.isnan(curve[i - 1:i + 2]).any():
            y0, y1, y2 = curve[i - 1], curve[i], curve[i + 1]
            den = y0 - 2 * y1 + y2
            if abs(den) > 1e-12:
                return float(np.clip(i + 0.5 * (y0 - y2) / den, i - 1, i + 1))
        return float(i)

    def level(name, found):
        if name in forced:
            return float(profile.index(forced[name])) if False else float(np.interp(forced[name] * S, z, np.arange(n)))
        return found

    def trunk_at(prefix, pos):
        m[prefix + '_w'] = at(lw, pos)
        if has_depth:
            m[prefix + '_d'] = at(ld, pos)
            m[prefix + '_g'] = at(lg, pos)

    band = arm_band(profile)
    if band:
        m['shoulder_z'] = zat(np.mean(band))
        half = max(max(profile.cx - profile.central(i)[0], profile.central(i)[1] - profile.cx) for i in band)
        m['reach'] = half / S
    elif shoulder is not None:
        m['shoulder_z'], m['reach'] = shoulder[0] / S, shoulder[1] / S
    if 'shoulder_z' in forced:
        m['shoulder_z'] = forced['shoulder_z']
    # neck: the narrowest trunk level between 0.78 S and the head (arms out sideways are not neck)
    neck_w = np.where(lw < 0.30 * S, lw, np.nan)
    i = level('neck_z', argwithin(neck_w, 0.78, 0.93, np.nanargmin))
    if i is not None:
        m['neck_z'] = zat(i)
        m['neck_w'] = at(lw, i)
        if has_depth:
            m['neck_d'] = at(ld, i)
        head = [(k, profile.central(k)) for k in range(int(round(i)) + int(0.03 * n), n)]
        head = [(k, c) for k, c in head if c is not None]
        if head:
            m['head_w'] = max(c[1] - c[0] for k, c in head) / S
            if has_depth:
                m['head_d'] = max(c[3] - c[2] for k, c in head) / S
            m['head_widest_z'] = zat(max(head, key=lambda t: t[1][1] - t[1][0])[0])
    if 'shoulder_z' in m:
        trunk_at('chest', float(np.interp((m['shoulder_z'] - 0.06) * S, z, np.arange(n))))
    # crotch: the highest level, going down from 0.62 S, where a gap opens between the legs
    crotch = None
    for k in range(profile.index(0.62), 0, -1):
        if profile.central(k) is None and profile.sides(k) is not None:
            crotch = float(k)
            break
    crotch = level('crotch_z', crotch)
    if crotch is not None:
        m['crotch_z'] = zat(crotch)
    cz = m.get('crotch_z', 0.47)
    pos_of = lambda frac: float(np.interp(frac * S, z, np.arange(n)))
    # bust: where the trunk is deepest (a sculpt), else a little below the shoulder line
    top_limit = (m['shoulder_z'] - 0.045) if 'shoulder_z' in m else 0.78
    if 'bust_z' in forced:
        ib = pos_of(forced['bust_z'])
    elif has_depth:
        ib = argwithin(ld, 0.62, top_limit, np.nanargmax)
    else:
        ib = pos_of(top_limit - 0.015)
    if ib is not None:
        m['bust_z'] = zat(ib)
        trunk_at('bust', ib)
        trunk_at('under', pos_of(m['bust_z'] - 0.06))
        iw = level('waist_z', argwithin(lwv, cz + 0.05, m['bust_z'] - 0.05, np.nanargmin))
        if iw is not None:
            m['waist_z'] = zat(iw)
            trunk_at('waist', iw)
            ih = level('hip_z', argwithin(lwv, cz + 0.025, m['waist_z'] - 0.03, np.nanargmax))
            if ih is not None:
                m['hip_z'] = zat(ih)
                trunk_at('hip', ih)
    # legs: both sides averaged
    have = not np.all(np.isnan(legs))
    def side_mean(a, b):
        if not have:
            return np.full(n, nan)
        with np.errstate(all='ignore'):
            return np.nanmean(np.stack([legs[:, a], legs[:, b]]), 0)
    lcw, lcd, lcg = smooth(side_mean(0, 3)), smooth(side_mean(1, 4)), smooth(side_mean(2, 5))
    def leg(prefix, pos):
        m[prefix + '_w'] = at(lcw, pos)
        if has_depth:
            m[prefix + '_d'] = at(lcd, pos)
            m[prefix + '_g'] = at(lcg, pos)
    leg('thigh', pos_of(cz - 0.08))
    ik = level('knee_z', argwithin(lcw, 0.22, 0.36, np.nanargmin) if have else None)
    if ik is not None:
        m['knee_z'] = zat(ik); leg('knee', ik)
        ic = level('calf_z', argwithin(lcw, 0.12, m['knee_z'] - 0.03, np.nanargmax))
        if ic is not None:
            m['calf_z'] = zat(ic); leg('calf', ic)
    ia = level('ankle_z', argwithin(lcw, 0.03, 0.16, np.nanargmin) if have else None)
    if ia is not None:
        m['ankle_z'] = zat(ia); leg('ankle', ia)
    return {k: float(v) for k, v in m.items() if not np.isnan(v)}


# ---------------------------------------------------------------- inputs

def picture_mask(pixels):
    """Body silhouette of a clean render on a near-white ground: warm skin, or anything darker than the ground."""
    r, g, b = pixels[:, :, 0], pixels[:, :, 1], pixels[:, :, 2]
    mask = (np.minimum(np.minimum(r, g), b) < 0.90) | ((r - b) > 0.035)
    # close one-pixel holes and drop specks
    k = mask.copy()
    k[1:-1, 1:-1] = mask[1:-1, 1:-1] | (mask[:-2, 1:-1] & mask[2:, 1:-1]) | (mask[1:-1, :-2] & mask[1:-1, 2:])
    count = k.copy()
    count[1:-1, 1:-1] = k[1:-1, 1:-1] & (k[:-2, 1:-1] | k[2:, 1:-1] | k[1:-1, :-2] | k[1:-1, 2:])
    return count


def load_picture_mask(path):
    import bpy
    image = bpy.data.images.load(path)
    w, h = image.size
    channels = image.channels
    a = np.empty(w * h * channels, dtype=np.float32)
    image.pixels.foreach_get(a)
    bpy.data.images.remove(image)
    a = a.reshape(h, w, channels)[::-1, :, :3]
    return picture_mask(a)


def load_sculpt(path, cells=450):
    """A sculpt GLB as (vertices, triangles) in a z-up frame, y facing out of the screen as in Blender."""
    import bpy
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.data.objects if o not in before and o.type == 'MESH']
    best = max(new, key=lambda o: len(o.data.vertices))
    mesh = best.data
    mesh.calc_loop_triangles()
    nv, nt = len(mesh.vertices), len(mesh.loop_triangles)
    v = np.empty(nv * 3, dtype=np.float32)
    mesh.vertices.foreach_get('co', v)
    t = np.empty(nt * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get('vertices', t)
    v = v.reshape(-1, 3)
    t = t.reshape(-1, 3)
    m = np.array(best.matrix_world, dtype=np.float32)
    v = v @ m[:3, :3].T + m[:3, 3]
    for o in new:
        bpy.data.objects.remove(o, do_unlink=True)
    return cluster(v, t, cells)


def cluster(v, t, cells=450):
    """Merges vertices that share a small grid cell (the cell is a 450th of the height): a 4-million-triangle sculpt becomes a few hundred
    thousand with the same silhouette and sections, and every cut gets fast."""
    if cells is None or len(t) < 400000:
        return v, t
    lo, hi = v.min(0), v.max(0)
    cell = float((hi - lo).max()) / cells
    g = np.floor((v - lo) / cell).astype(np.int64)
    key = (g[:, 0] * 4096 + g[:, 1]) * 4096 + g[:, 2]
    uniq, first, inverse = np.unique(key, return_index=True, return_inverse=True)
    sums = np.zeros((len(uniq), 3))
    np.add.at(sums, inverse, v)
    counts = np.bincount(inverse).astype(float)
    nv = (sums / counts[:, None]).astype(np.float32)
    nt = inverse[t]
    keep = (nt[:, 0] != nt[:, 1]) & (nt[:, 1] != nt[:, 2]) & (nt[:, 0] != nt[:, 2])
    return nv, nt[keep].astype(np.int32)


def align_sculpt(sculpt_sections, picture):
    """Scale and floor of a sculpt in the picture's terms. Both show the same figure from the front; the head tops agree, and the scale that
    makes the sculpt's widths match the picture's from below the arms to the ankles gives the floor (so an invented heel does not count as legs).
    Returns (scale: pixels per sculpt unit, floor: sculpt z of the picture's soles, top: sculpt z of the head top)."""
    top = sculpt_sections.top
    S_px = picture.S
    k0 = S_px / (top - sculpt_sections.bottom)
    gap = MIN_GAP * (top - sculpt_sections.bottom)
    rows = np.linspace(0.06, 0.74, 48)             # heights as fractions of the picture's stature
    pic = np.array([sum(p[1] - p[0] for p in picture.pieces[picture.index(r)]) for r in rows])

    def cost(k):
        S_s = S_px / k
        tot = 0.0
        for r, wp in zip(rows, pic):
            seg = sculpt_sections.cut(top - (1 - r) * S_s)
            ps = pieces_of(seg, gap)
            ws = sum(p[1] - p[0] for p in ps) * k if len(ps) else 0
            tot += (ws - wp) ** 2
        return tot
    scales = np.linspace(0.80 * k0, 1.25 * k0, 46)
    costs = [cost(k) for k in scales]
    j = int(np.argmin(costs))
    fine = np.linspace(scales[max(j - 1, 0)], scales[min(j + 1, len(scales) - 1)], 15)
    k = float(fine[int(np.argmin([cost(v) for v in fine]))])
    return k, top - S_px / k, top, float(np.sqrt(min(costs) / len(rows)) / S_px)


def arm_girths(vertices, triangles, origin, direction, length, fractions):
    """Outline lengths of cuts across an arm: planes at `fractions` of `length` along `direction` from `origin`."""
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    a = np.cross(d, [0, 0, 1.0]) if abs(d[2]) < 0.9 else np.cross(d, [1.0, 0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(d, a)
    local = np.stack([(vertices - origin) @ a, (vertices - origin) @ b, (vertices - origin) @ d], 1)
    sections = Sections(local, triangles)
    out = []
    for f in fractions:
        seg = sections.cut(f * length)
        out.append(perimeter(seg[:, :, :2].reshape(-1, 2)) if len(seg) > 8 else np.nan)
    return out


# ---------------------------------------------------------------- the target (what the character should measure)

# plausible fractions of the stature for an adult; a reading outside is a failed segmentation and is dropped (the design's words decide instead)
PLAUSIBLE = {'head_w': (0.07, 0.15), 'head_d': (0.08, 0.17), 'chest_w': (0.10, 0.34), 'chest_d': (0.07, 0.28), 'bust_w': (0.10, 0.36), 'bust_d': (0.08, 0.30),
             'under_w': (0.09, 0.34), 'under_d': (0.06, 0.28), 'waist_w': (0.07, 0.32), 'waist_d': (0.05, 0.28), 'hip_w': (0.12, 0.42), 'hip_d': (0.08, 0.30),
             'thigh_w': (0.04, 0.20), 'thigh_d': (0.04, 0.20), 'knee_w': (0.03, 0.12), 'knee_d': (0.03, 0.13), 'calf_w': (0.03, 0.13), 'calf_d': (0.03, 0.14),
             'ankle_w': (0.015, 0.07), 'ankle_d': (0.02, 0.09), 'bust_g': (0.25, 1.0), 'under_g': (0.2, 0.9), 'waist_g': (0.18, 0.85), 'hip_g': (0.3, 1.1),
             'thigh_g': (0.12, 0.6), 'knee_g': (0.08, 0.36), 'calf_g': (0.08, 0.40), 'ankle_g': (0.05, 0.22), 'reach': (0.30, 0.58),
             'crotch_z': (0.36, 0.58), 'knee_z': (0.22, 0.36), 'calf_z': (0.15, 0.30), 'ankle_z': (0.03, 0.16), 'waist_z': (0.55, 0.78), 'hip_z': (0.44, 0.62),
             'bust_z': (0.62, 0.86), 'shoulder_z': (0.74, 0.92)}


def heel_lift(m, S, natural=0.06, cap=0.07):
    """How much of the legs is only a raised heel: a body on tiptoe (or on an invented heel) has its ankles higher than the 6% of the stature
    a flat foot has. Returns the length to take off the bottom, in the units of S (0 when there is no lift)."""
    a = m.get('ankle_z')
    if a is None:
        return 0.0
    lift = max(0.0, (a - natural) / (1 - natural)) * S
    lift = min(lift, cap * S)
    return lift if lift > 0.012 * S else 0.0


def read_target(reference, sculpt, log=print, rough=False):
    """Everything the picture and the sculpt say about the body, as fractions of the stature.
    Returns a dict: values (measurement name -> fraction), heights (landmarks), sources, notes, and the sculpt's data for arm cuts."""
    out = {'values': {}, 'sources': [], 'notes': [], 'sculpt': None, 'alignment': None}
    pic = pic_m = None
    lift = 0.0
    if reference:
        try:
            mask = load_picture_mask(reference)
            if mask.sum() < 0.02 * mask.size or mask.sum() > 0.5 * mask.size:
                raise ValueError('the silhouette is implausible (%.1f%% of the picture)' % (100 * mask.mean()))
            pic0 = Profile.of_mask(mask)
            lift = heel_lift(analyze(pic0, has_depth=False), pic0.S)
            pic = Profile.of_mask(mask, lift=lift) if lift > 0 else pic0
            out['lift'] = lift / pic0.S
            if lift > 0:
                out['notes'].append('raised heels in the picture: %.1f%% of the stature taken off the legs' % (100 * lift / pic0.S))
            pic_m = analyze(pic, has_depth=False)
            out['sources'].append('picture')
            out['mask'], out['picProfile'] = mask, pic
        except Exception as error:
            out['notes'].append('picture unusable: %r' % (error,))
            pic = pic_m = None
    sc_m = None
    if sculpt:
        try:
            v, t = load_sculpt(sculpt)
            sec = Sections(v, t)
            if pic is not None:
                k, floor, top, err = align_sculpt(sec, pic0)
                out['alignment'] = {'scale': k, 'rms': err, 'floorBelowLowest': float((sec.bottom - floor) * k / pic0.S)}
                floor = floor + lift / k
                S_s = pic.S / k
            else:
                floor, top = sec.bottom, sec.top
                S_s = top - floor
                lift = heel_lift(analyze(Profile.of_mesh(sec, floor, top, S_s), True), S_s)
                floor, S_s = floor + lift, S_s - lift
                out['notes'].append('sculpt measured without a picture: its lowest point is the floor (heel lift %.1f%%)' % (100 * lift / (S_s + lift)))
            prof = Profile.of_mesh(sec, floor, top, S_s)
            forced = {k_: v_ for k_, v_ in (pic_m or {}).items() if k_.endswith('_z') and k_ != 'bust_z'}
            free = analyze(prof, True)
            if pic_m:
                # the picture's heights where it has them; the sculpt's own bust height (the picture cannot see depth)
                if 'bust_z' in free:
                    forced_b = dict(forced, bust_z=free['bust_z'])
                else:
                    forced_b = forced
                sc_m = analyze(prof, True, forced=forced_b)
                pic_m = analyze(pic, False, forced={'bust_z': sc_m['bust_z']} if 'bust_z' in sc_m else None)
            else:
                sc_m = free
            out['sculpt'] = {'vertices': v, 'triangles': t, 'sections': sec, 'floor': floor, 'top': top, 'S': S_s, 'cx': prof.cx, 'profile': prof}
            out['sources'].append('sculpt')
        except Exception as error:
            import traceback
            out['notes'].append('sculpt unusable: %r' % (error,))
            log(traceback.format_exc())
            sc_m = None
    if sc_m is not None and pic_m is not None:
        # the picture's silhouette is exact where the sculpt is lumpy or inflated: a section's depth and girth follow its width
        for prefix in ('chest', 'bust', 'under', 'waist', 'hip', 'thigh', 'knee', 'calf', 'ankle', 'neck', 'head'):
            a, b = pic_m.get(prefix + '_w'), sc_m.get(prefix + '_w')
            if a and b:
                ratio = float(np.clip(a / b, 0.7, 1.1))
                if abs(ratio - 1) > 0.03:
                    for suffix in ('_d', '_g'):
                        if prefix + suffix in sc_m:
                            sc_m[prefix + suffix] *= ratio
                    out['notes'].append('sculpt %s corrected by %.2f against the picture' % (prefix, ratio))
    if rough and sc_m is not None:
        # a single-view guess is inflated: limbs by 10 to 35 percent (measured against the full sculpt), the trunk by about 5
        for key in list(sc_m):
            prefix = key.rsplit('_', 1)[0]
            if key.endswith(('_d', '_g')):
                if prefix in ('ankle', 'knee', 'calf', 'neck'):
                    del sc_m[key]
                else:
                    sc_m[key] *= 0.96
        out['notes'].append('rough sculpt: limb depths and girths ignored, trunk scaled by 0.96')
        out['rough'] = True
    values = {}
    for src in (sc_m, pic_m):       # the picture overrides the sculpt for what a silhouette sees exactly
        for key, val in (src or {}).items():
            if src is pic_m and not (key.endswith('_w') or key.endswith('_z') or key == 'reach'):
                continue
            values[key] = val
    for key in list(values):
        lim = PLAUSIBLE.get(key)
        if lim and not (lim[0] <= values[key] <= lim[1]):
            out['notes'].append('dropped %s=%.3f (outside %s)' % (key, values[key], lim))
            del values[key]
    if 'crotch_z' in values and values['crotch_z'] < 0.43:
        # thighs pressed together make the gap start low: the leg length comes from the knee instead
        if 'knee_z' in values:
            out['notes'].append('thighs touch down to %.2f: crotch taken from the knee' % values['crotch_z'])
            values['crotch_z'] = values['knee_z'] + 0.215
        else:
            del values['crotch_z']
    out['values'] = values
    out['heights'] = {k_: v_ for k_, v_ in values.items() if k_.endswith('_z')}
    out['hasDepth'] = sc_m is not None
    return out


def sculpt_arms(target, x_joint, fractions=(0.25, 0.58)):
    """Girths across the upper arm and the forearm of the sculpt (a fraction of the stature), cut across the T-pose arms at fractions of the way
    from the shoulder joint to the fingertips; None without a sculpt or when the arms are not out sideways. The picture's own arm thickness
    (rows of the silhouette at the same place) corrects a sculpt that is thick or lumpy there."""
    sc = target['sculpt']
    reach = target['values'].get('reach')
    if sc is None or reach is None:
        return None
    S, cx = sc['S'], sc['cx']
    v = sc['vertices'][:, [1, 2, 0]]            # x becomes the cutting axis
    sec = Sections(v, sc['triangles'])
    mask, pic = target.get('mask'), target.get('picProfile')
    out = []
    for f in fractions:
        vals, ratios = [], []
        for side in (1, -1):
            d = x_joint + f * (reach - x_joint)
            seg = sec.cut(cx + side * d * S)
            if len(seg) > 8:
                vals.append(perimeter(seg[:, :, :2].reshape(-1, 2)))
                if mask is not None and pic is not None:
                    col = int(round(pic.cx + side * d * pic.S))
                    rows = np.flatnonzero(mask[:, col]) if 0 <= col < mask.shape[1] else []
                    # the arm is the run of rows around the arm band, not the head or legs
                    if len(rows):
                        mid = rows[np.argmin(np.abs(rows - np.median(rows[(rows > 0.1 * pic.S) & (rows < 0.4 * mask.shape[0])]) if np.any((rows > 0.1 * pic.S) & (rows < 0.4 * mask.shape[0])) else rows))]
                        run = [mid]
                        r = mid
                        while r - 1 in set(rows[max(0, np.searchsorted(rows, mid) - 400):np.searchsorted(rows, mid)]) :
                            r -= 1
                        top = r
                        r = mid
                        while r + 1 in set(rows[np.searchsorted(rows, mid):np.searchsorted(rows, mid) + 400]):
                            r += 1
                        thick = (r - top + 1) / pic.S
                        sc_thick = float(seg[:, :, 1].max() - seg[:, :, 1].min()) / S
                        if sc_thick > 0:
                            ratios.append(float(np.clip(thick / sc_thick, 0.6, 1.1)))
        if not vals or np.all(np.isnan(vals)):
            out.append(np.nan)
            continue
        g = float(np.nanmean(vals)) / S
        if ratios:
            ratio = float(np.mean(ratios))
            if abs(ratio - 1) > 0.03:
                g *= ratio
        out.append(g)
    return out
