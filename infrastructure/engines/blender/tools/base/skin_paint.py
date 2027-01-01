"""The albedo, painted in the base's own UV space. Everything is a function of where a texel sits on the body (its 3D point), so the colour is the same on both sides of every UV seam;
the features of the face are placed through the fitted face (its eye openings, found on the mesh itself) and the portrait, never guessed."""
import numpy as np
import cv2
from scipy import ndimage
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree

import skin_geo as geo
import skin_portrait as por

TEXTURES = '/opt/mpfb/mpfb/data/textures'

STYLE = {  # how much natural variation each style carries
    'anime': {'warm': 0.10, 'noise': 0.0, 'blush': 0.9, 'lash': 1.0, 'rough': 0.58},
    'stylized': {'warm': 0.16, 'noise': 0.004, 'blush': 1.0, 'lash': 0.8, 'rough': 0.58},
    'realistic': {'warm': 0.30, 'noise': 0.015, 'blush': 1.0, 'lash': 0.55, 'rough': 0.52},
}


def style_of(text):
    t = (text or '').lower()
    if 'real' in t or 'photo' in t:
        return 'realistic'
    if 'anime' in t or 'manga' in t or 'cel' in t or 'toon' in t:
        return 'anime'
    return 'stylized'


def mask(name, size):
    from PIL import Image
    path = f'{TEXTURES}/mpfb_{name}.jpg'
    try:
        image = np.asarray(Image.open(path).convert('L'), np.float32) / 255.0
    except Exception:
        return np.zeros((size, size), np.float32)
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_CUBIC if size > image.shape[0] else cv2.INTER_AREA).clip(0, 1)


def smooth(a, b, x):
    return por.smoothstep(a, b, x)


def noise3(p, seed, scale):
    """Smooth value noise as a sum of sines in 3D: continuous across UV seams."""
    rng = np.random.default_rng(seed)
    out = np.zeros(p.shape[:-1])
    for _ in range(7):
        k = rng.normal(size=3)
        k = k / np.linalg.norm(k) * scale * rng.uniform(0.6, 1.6)
        out += np.sin(p @ k + rng.uniform(0, 6.28)) / 7 ** 0.5
    return out


class Fields:
    """The covered texels of the body's UV0 at the full size, and what the body is at a coarse grid of them."""

    def __init__(self, scene, size):
        body = scene.body
        self.size = size
        self.tri, self.bary = geo.raster(body.uv * [size, size], body.tris, size)
        self.covered = self.tri >= 0
        step = 4
        self.coarse_tri = self.tri[step // 2::step, step // 2::step]
        self.coarse_bary = self.bary[step // 2::step, step // 2::step]
        self.coarse_covered = self.coarse_tri >= 0
        self.pos = geo.interpolate(body.pos, body.tris, self.coarse_tri, self.coarse_bary)
        self.nrm = geo.interpolate(body.nrm, body.tris, self.coarse_tri, self.coarse_bary)


def tint(amount, warmth=(1.045, 0.925, 0.92)):
    return np.array(warmth) ** amount


def blobs(pos, anchors):
    """Sum of soft 3D bumps at anchors [(point, sigma, amount)], per texel."""
    out = np.zeros(pos.shape[:-1])
    for point, sigma, amount in anchors:
        d2 = ((pos - point) ** 2).sum(axis=-1)
        out += amount * np.exp(-d2 / (2 * sigma * sigma))
    return out


def body_anchors(scene, height, eye, style):
    """Where a body is warm: from the skeleton's joints when the file has them (both sides), else from the mesh's own proportions."""
    j = scene.joints
    pts = []
    H = height
    if all(k in j for k in ('LeftForeArm', 'LeftLeg', 'LeftFoot')):
        for s in ('Left', 'Right'):
            pts.append((j[f'{s}ForeArm'], 0.020 * H, 1.0))              # elbow
            pts.append((j[f'{s}Leg'], 0.026 * H, 0.9))                  # knee
            pts.append((j[f'{s}Arm'] + [0.0, 0.02 * H, 0.0], 0.030 * H, 0.6))  # shoulder
            foot = j[f'{s}Foot']
            pts.append((np.array([foot[0], 0.012 * H, foot[2] - 0.03 * H]), 0.022 * H, 0.9))   # heel
            for finger in ('Index', 'Middle', 'Ring', 'Pinky'):
                key = f'{s}Hand{finger}1'
                if key in j:
                    pts.append((j[key], 0.010 * H, 0.5))                # knuckle
            if f'{s}ToeBase' in j:
                pts.append((j[f'{s}ToeBase'], 0.012 * H, 0.5))
    return pts


def lum_lift(amount):
    return 1.0 + amount * 0.0


def head_geometry(scene, ball_left, ball_right):
    pass


# ---- warping the portrait onto the front of the fitted face ----------------------------------------------------------------------------------

class Warp:
    """Model xy (the front view) to portrait pixels: an affine fit to the face's anchors with a gentle thin-plate residual."""

    def __init__(self, model_pts, portrait_pts, smoothing=0.03):
        m = np.asarray(model_pts, float)
        p = np.asarray(portrait_pts, float)
        self.centre = m.mean(axis=0)
        self.scale = max(np.ptp(m[:, 0]), 1e-6)
        mn = (m - self.centre) / self.scale
        pn = (p - p.mean(axis=0)) / self.scale
        self.pc = p.mean(axis=0)
        a = np.c_[mn, np.ones(len(mn))]
        # a similarity-free affine with y flipped by the pictures' convention is found by plain least squares
        coef, *_ = np.linalg.lstsq(a, p, rcond=None)
        self.coef = coef
        residual = p - a @ coef
        self.rbf = RBFInterpolator(mn, residual, kernel='thin_plate_spline', smoothing=smoothing, degree=1) if len(mn) >= 4 else None
        self.error = float(np.sqrt(((residual) ** 2).sum(axis=1).mean()))
        self.fit_error = None

    def __call__(self, xy):
        mn = (np.asarray(xy, float) - self.centre) / self.scale
        out = np.c_[mn, np.ones(len(mn))] @ self.coef
        if self.rbf is not None:
            out = out + self.rbf(mn)
        return out

    def inverse_error(self, model_pts, portrait_pts):
        return float(np.sqrt(((self(np.asarray(model_pts)) - np.asarray(portrait_pts)) ** 2).sum(axis=1).mean()))


def sample(image, xy, order=1):
    """image (H,W[,C]) at pixel positions xy (N,2) as (x, y); zero outside."""
    xy = np.asarray(xy, np.float64)
    coords = [xy[:, 1] - 0.5, xy[:, 0] - 0.5]
    if image.ndim == 2:
        return ndimage.map_coordinates(image, coords, order=order, mode='constant', cval=0.0)
    return np.stack([ndimage.map_coordinates(image[..., k], coords, order=order, mode='constant', cval=0.0) for k in range(image.shape[2])], axis=1)


# ---- lash lines drawn along the lid openings of the mesh -------------------------------------------------------------------------------------

def lash_alpha(X, Y, outline, side, texel, style, face_w):
    """Alpha (per texel position) of the upper lash band and the fine lower line, along this eye's own opening: a crisp dark band on the lid skin hugging the rim, thickest toward the outer end,
    ending in a clean tapered tip (a short wing for anime). side: -1 right eye (outer end at -x), +1 left eye."""
    upper, lower = outline['upper'], outline['lower']
    width = outline['width']
    outer_x = outline['right'][0] if side > 0 else outline['left'][0]
    inner_x = outline['left'][0] if side > 0 else outline['right'][0]
    span = outer_x - inner_x  # signed
    s = (X - inner_x) / span  # 0 at the inner corner, 1 at the outer
    thick = {'anime': 0.11, 'stylized': 0.09, 'realistic': 0.04}[style] * width
    wing = {'anime': 0.20, 'stylized': 0.10, 'realistic': 0.0}[style] * width
    # the rim height along x (sorted ascending), extended past the outer end by the wing's slope
    xs = upper[:, 0]
    order = np.argsort(xs)
    ux, uy = xs[order], upper[order, 1]
    lx, ly = lower[np.argsort(lower[:, 0]), 0], lower[np.argsort(lower[:, 0]), 1]
    ytop = np.interp(X, ux, uy)
    ybot = np.interp(X, lx, ly)
    # beyond the outer corner: continue the rim along a short upward flick
    outer_pt = outline['right'] if side > 0 else outline['left']
    beyond = (s > 1.0)
    flick_dir = np.array([side * 1.0, 0.0]) * np.cos(np.radians(16)) + np.array([0, np.sin(np.radians(16))])
    t_along = np.clip((X - outer_x) * side, 0, None)
    ytop = np.where(beyond, outer_pt[1] + t_along * np.tan(np.radians(16)), ytop)
    # a profile of thickness
    profile = smooth(0.0, 0.22, s) ** 0.9 * (1.0 - 0.30 * smooth(0.55, 1.0, s))
    profile = np.where(s > 1.0, np.clip(1.0 - (s - 1.0) / max(wing / max(abs(span), 1e-9), 1e-3), 0, 1) ** 1.3 * 0.7, profile)
    t = thick * np.clip(profile, 0, None)
    d = Y - ytop
    edge = texel * 1.1
    band = smooth(-edge, edge, d + edge * 0.0) * (1 - smooth(t - edge, t + edge, d))
    band = np.where(((s >= -0.02) & (s <= 1.0 + wing / max(abs(span), 1e-9))), band, 0)
    band = np.where(t > 0.1 * edge, band, 0)
    band = np.where(d >= -edge, band, 0)
    # a fine lower line, a faint hair
    tl = 0.20 * thick * smooth(0.05, 0.4, s) * (1 - smooth(0.85, 1.05, s)) + 0.0
    dl = ybot - Y
    low = smooth(-edge, edge, dl) * (1 - smooth(tl - edge, tl + edge, dl))
    low = np.where((s > 0.0) & (s < 1.0) & (tl > 0.3 * edge), low, 0) * 0.55
    return band, low


def default_brow_alpha(X, Y, outline, side, style, texel):
    """A soft arched brow drawn along the opening's own geometry, for characters whose portrait gave none: thin at both ends, fullest a third of the way out."""
    w = outline['width']
    inner_x = outline['right'][0] if side < 0 else outline['left'][0]
    outer_x = outline['left'][0] if side < 0 else outline['right'][0]
    top = float(np.max(outline['upper'][:, 1]))
    t = np.linspace(0, 1, 160)
    x = inner_x + (outer_x - inner_x) * (-0.10 + 1.35 * t)
    y = top + w * (0.36 + 0.13 * np.sin(np.pi * t ** 0.85) - 0.12 * smooth(0.72, 1.0, t))
    thick = w * {'anime': 0.075, 'stylized': 0.085, 'realistic': 0.10}[style] * (0.25 + 0.75 * np.sin(np.pi * np.clip(t * 1.1 + 0.02, 0, 1)) ** 0.7) * (1 - 0.6 * smooth(0.8, 1.0, t))
    tree = cKDTree(np.stack([x, y], axis=1))
    d, k = tree.query(np.stack([X, Y], axis=1))
    half = 0.5 * thick[k]
    edge = texel * 1.4
    return np.where(np.abs(t[k] - 0.5) <= 0.5, 1 - smooth(half - edge, half + edge, d), 0)


# ---- the body --------------------------------------------------------------------------------------------------------------------------------

def surface_point(pos, xy, reach=0.008):
    """The most forward vertex of `pos` (n,3) within `reach` of the front-view point xy (the face's skin there)."""
    near = np.flatnonzero(np.linalg.norm(pos[:, :2] - xy, axis=1) < reach)
    if not len(near):
        near = np.argsort(np.linalg.norm(pos[:, :2] - xy, axis=1))[:5]
    return pos[near[np.argmax(pos[near, 2])]]


def paint_body(scene, ctx, log):
    """Returns {'albedo': (S,S,3) linear float32, 'rough': (S,S) float32, 'covered', 'info': {...}} for the body's UV0."""
    import time
    clock = [time.time()]
    marks = {}

    def tick(name):
        marks[name] = round(time.time() - clock[0], 2)
        clock[0] = time.time()
    S = ctx['size']
    style = ctx['style']
    cfg = STYLE[style]
    body = scene.body
    F = Fields(scene, S)
    tick('raster')
    pos = body.pos
    y_min, y_max = float(pos[:, 1].min()), float(pos[:, 1].max())
    H = y_max - y_min
    balls = geo.eyeballs(scene)
    eye_y = float(np.mean([b['centre'][1] for b in balls])) if balls else y_min + 0.935 * H
    info = {'height': H, 'eyes': len(balls)}
    head_v = pos[:, 1] > eye_y - 0.10 * H

    # --- the even base: one tone, the face's tone up the neck
    tone_b, tone_f = ctx['tone_body'], ctx['tone_face']
    P = F.pos
    w_head = smooth(eye_y - 0.105 * H, eye_y - 0.06 * H, P[..., 1])[..., None]
    base = tone_b[None, None, :] * (1 - w_head) + tone_f[None, None, :] * w_head
    # --- gentle anatomical warmth (soft 3D bumps, so they cross every seam unseen)
    anchors = body_anchors(scene, H, eye_y, style)
    mouth_ids = None
    lips_mask = mask('lips', 2048)
    mouth_ids = geo.uv_mask_vertices(body, lips_mask, 0.4)
    mouth_xy = pos[mouth_ids][:, :2].mean(axis=0) if len(mouth_ids) else np.array([0.0, eye_y - 0.062 * H])
    ex = np.mean([abs(b['centre'][0]) for b in balls]) if balls else 0.032 * H / 1.74
    cheek_y = eye_y - 0.5 * (eye_y - mouth_xy[1])
    head_pos = pos[head_v]
    for s in (-1, 1):
        anchors.append((surface_point(head_pos, np.array([s * ex * 1.18, cheek_y])), 0.017 * H, 0.9))   # cheek apples (very soft)
    nose = geo.nose_tip(scene, eye_y, mouth_xy[1])
    if nose is not None:
        anchors.append((nose, 0.0075 * H, 0.9))
    warm_amount = cfg['warm'] * blobs(P, anchors)
    colour = base * tint(1.0)[None, None, :] ** warm_amount[..., None]
    if cfg['noise']:
        k = 1.74 / H
        n1 = noise3(P, 11, 14.0 * k) * 0.6 + noise3(P, 12, 40.0 * k) * 0.4
        n2 = noise3(P, 13, 25.0 * k)
        colour = colour * (1 + cfg['noise'] * n1)[..., None]
        redness = 1.0 + 2.5 * cfg['noise'] * n2
        colour = colour * np.stack([redness ** 0.5, np.ones_like(redness), redness ** -0.5], axis=-1)
    tick('fields')
    colour = geo.pad_texels(colour.astype(np.float32), F.coarse_covered, reach=0)
    albedo = cv2.resize(colour, (S, S), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    tick('upsample')
    rough = np.full((S, S), cfg['rough'], np.float32)
    skin_here = albedo.copy()

    # --- the UV masks: ears, lids, nails, mouth
    def soft(m, grow=0, blur=1.2):
        """A UV mask softened: grown and blurred at its own (half) size, then brought to the texture's."""
        k = m.shape[0] / S
        g, sig = int(round(grow * k)), blur * k
        if g:
            m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g + 1,) * 2))
        m = cv2.GaussianBlur(m, (0, 0), max(sig, 0.5))
        if m.shape[0] != S:
            m = cv2.resize(m, (S, S), interpolation=cv2.INTER_CUBIC)
        return np.clip(m, 0, 1)

    ears = soft(mask('ears', 2048), 0, 14)
    albedo *= np.stack([tint(1.0)[k] ** (0.45 * ears * (cfg['warm'] / 0.10) ** 0.5) for k in range(3)], axis=-1)
    lids = soft(mask('eyelids', 2048), 4, 5)
    albedo *= np.stack([np.array((1.02, 0.96, 0.97))[k] ** (lids * (1.0 if style != 'anime' else 0.6)) for k in range(3)], axis=-1)
    nails = soft(np.maximum(mask('fingernails', 2048), mask('toenails', 2048)), 1, 1.5)
    nail_colour = np.clip(tone_b * np.array([1.10, 1.02, 1.02]) * 1.12 + np.array([0.012, 0.0, 0.002]), 0, 1)
    nail_colour = np.clip(0.45 * nail_colour + 0.55 * por.to_linear(np.array([0.98, 0.76, 0.74])), 0, 1)
    albedo = albedo * (1 - nails[..., None]) + nail_colour[None, None, :] * nails[..., None]
    rough = rough * (1 - nails) + 0.28 * nails
    inside = soft(mask('inside-mouth', 2048), 2, 3)
    mouth_in = por.to_linear(np.array([0.50, 0.18, 0.20]))
    albedo = albedo * (1 - inside[..., None]) + mouth_in[None, None, :] * inside[..., None]
    rough = rough * (1 - inside) + 0.35 * inside

    tick('uv masks')
    p = ctx.get('portrait')
    if not (p and p.get('lips') is not None and ctx.get('lm') is not None):
        lip = soft(lips_mask, 3, 2.5)
        lip = smooth(0.25, 0.75, lip)
        lip_colour = ctx['lip_colour']
        albedo = albedo * (1 - 0.95 * lip[..., None]) + lip_colour[None, None, :] * 0.95 * lip[..., None]
        rough = rough * (1 - lip) + 0.36 * lip
        info['lips_default'] = True

    # --- the face: placed through the fitted face and the portrait
    try:
        face = paint_face(scene, ctx, F, albedo, rough, skin_here, eye_y, H, mouth_ids, mouth_xy, balls, log, info)
    except Exception as error:  # the face paint is the one part that can go wrong with an odd mesh: the even skin stays
        log(f'face paint skipped: {error!r}')
        face = {'drawn': False, 'error': repr(error)[:200]}
    tick('face')
    albedo = geo.pad_texels(albedo, F.covered, reach=40)
    albedo = np.clip(albedo, 0, 1)
    tick('padding')
    info['seconds'] = marks
    info['face'] = face
    return {'albedo': albedo, 'rough': rough, 'covered': F.covered, 'info': info, 'fields': F}


def paint_face(scene, ctx, F, albedo, rough, skin_here, eye_y, H, mouth_ids, mouth_xy, balls, log, info):
    S = ctx['size']
    style = ctx['style']
    cfg = STYLE[style]
    body = scene.body
    pos, tris = body.pos, body.tris
    head_v = pos[:, 1] > eye_y - 0.10 * H
    head_tri = head_v[tris].all(axis=1)
    is_head = np.zeros(len(tris) + 1, bool)
    is_head[:-1] = head_tri
    sel = F.covered & is_head[np.where(F.tri >= 0, F.tri, len(tris))]
    ys, xs = np.nonzero(sel)
    if not len(ys):
        return {'drawn': False}
    tid = F.tri[ys, xs]
    a = F.bary[ys, xs, 0].astype(np.float64)[:, None]
    c = F.bary[ys, xs, 1].astype(np.float64)[:, None]
    v0, v1, v2 = tris[tid, 0], tris[tid, 1], tris[tid, 2]
    P = pos[v0] * (1 - a - c) + pos[v1] * a + pos[v2] * c
    N = body.nrm[v0] * (1 - a - c) + body.nrm[v1] * a + body.nrm[v2] * c
    X, Y = P[:, 0], P[:, 1]
    fw = smooth(0.12, 0.5, N[:, 2] / np.maximum(np.linalg.norm(N, axis=1), 1e-9))
    # only the skin that shows from the front: not the inside of an eye socket or a mouth behind the lids and lips
    zscale = 4000.0
    zx0, zy1 = float(X.min()) - 0.002, float(Y.max()) + 0.002
    zw, zh = int((X.max() - zx0 + 0.002) * zscale) + 2, int((zy1 - Y.min() + 0.002) * zscale) + 2
    zpix = lambda q: np.stack([(q[:, 0] - zx0) * zscale, (zy1 - q[:, 1]) * zscale], axis=1)
    use = tris[head_tri]
    ztid, zbary = geo.raster(zpix(pos[:, :2]), use, (zw, zh), depth=pos[:, 2].astype(np.float32))
    zbuf = geo.interpolate(pos[:, 2], use, ztid, zbary, fill=-1e9)[..., 0]
    zi = np.clip(((zy1 - Y) * zscale).astype(int), 0, zh - 1)
    zj = np.clip(((X - zx0) * zscale).astype(int), 0, zw - 1)
    # (the nearest skin within a few pixels counts: the buffer is coarser than a texel)
    near = ndimage.maximum_filter(zbuf, size=3)
    shown = P[:, 2] >= near[zi, zj] - 0.0012
    fw = fw * shown
    texel = float(np.median(np.linalg.norm(pos[tris[head_tri][:, 0]] - pos[tris[head_tri][:, 1]], axis=1)) / 14.0)  # about one texel in metres
    # texel size from the UVs: metres per texel on the face
    uvt = body.uv[tris[head_tri]]
    area_uv = 0.5 * np.abs(np.cross(uvt[:, 1] - uvt[:, 0], uvt[:, 2] - uvt[:, 0])) * S * S
    pt = pos[tris[head_tri]]
    area_3d = 0.5 * np.linalg.norm(np.cross(pt[:, 1] - pt[:, 0], pt[:, 2] - pt[:, 0]), axis=1)
    ok = area_uv > 1e-6
    texel = float(np.sqrt(np.median(area_3d[ok] / area_uv[ok])))
    result = {'texel_mm': texel * 1000}

    # --- the eyes' openings on the mesh
    outlines = {}
    for ball in balls:
        slit = geo.eye_slit(scene, ball)
        if slit is None:
            log(f'  no opening found for the {ball["side"]} eye')
            continue
        o = geo.slit_outline(slit)
        o['centroid'] = slit['to_model'](np.array([np.argwhere(slit['mask']).mean(axis=0)[::-1] + 0.5]))[0]
        outlines[ball['side']] = o
        ball['slit'] = o
    result['openings'] = {k: {'width_mm': v['width'] * 1000, 'height_mm': v['height'] * 1000} for k, v in outlines.items()}
    lm = ctx.get('lm')
    warp = None
    p = ctx.get('portrait')
    if lm is not None and 'right' in outlines and 'left' in outlines and p is not None:
        r, l = outlines['right'], outlines['left']
        model = [r['left'], r['right'], l['left'], l['right'], r['centroid'], l['centroid']]
        port = [lm[por.RIGHT_EYE['outer'], :2], lm[por.RIGHT_EYE['inner'], :2], lm[por.LEFT_EYE['inner'], :2], lm[por.LEFT_EYE['outer'], :2],
                lm[por.RIGHT_EYE['upper'] + por.RIGHT_EYE['lower'], :2].mean(axis=0), lm[por.LEFT_EYE['upper'] + por.LEFT_EYE['lower'], :2].mean(axis=0)]
        # (the left eye's inner corner is the opening's min x, its outer the max x; the portrait's 362 is inner, 263 outer)
        port[2], port[3] = lm[por.LEFT_EYE['inner'], :2], lm[por.LEFT_EYE['outer'], :2]
        model[2], model[3] = l['left'], l['right']
        if len(mouth_ids):
            model.append(mouth_xy)
            port.append(lm[por.LIPS_OUTER, :2].mean(axis=0))
        nose = geo.nose_tip(scene, eye_y, mouth_xy[1])
        if nose is not None:
            model.append(nose[:2])
            port.append(lm[1, :2])
        if len(mouth_ids):
            mp_ = pos[mouth_ids]
            cx, cy = mp_[:, 0].mean(), mp_[:, 1].mean()
            half_w = 0.5 * (mp_[:, 0].max() - mp_[:, 0].min())
            half_h = 0.5 * (mp_[:, 1].max() - mp_[:, 1].min()) * 0.85
            model += [np.array([cx - half_w, cy]), np.array([cx + half_w, cy]), np.array([cx, cy + half_h]), np.array([cx, cy - half_h])]
            port += [lm[61, :2], lm[291, :2], lm[0, :2], lm[17, :2]]
        warp = Warp(model, port, smoothing=1e-4)
        result['warp_error_px'] = warp.inverse_error(model, port)
        result['anchors'] = len(model)
    paint = np.zeros((len(ys), 3), np.float32)  # colour to lay
    alpha_total = {}

    def lay(alpha, colour, key, rough_to=None):
        alpha = np.clip(alpha, 0, 1)
        col = np.asarray(colour, np.float32)
        col = col[None, :] if col.ndim == 1 else col
        albedo[ys, xs] = albedo[ys, xs] * (1 - alpha[:, None]) + col * alpha[:, None]
        if rough_to is not None:
            rough[ys, xs] = rough[ys, xs] * (1 - alpha) + rough_to * alpha
        alpha_total[key] = float(alpha.max())

    cols = {}
    if warp is not None and p is not None:
        xy_portrait = warp(np.c_[X, Y])
        # blush first (under everything)
        if p.get('blush'):
            b = p['blush']
            wmap = sample(b['weight'], xy_portrait)
            amount = cfg['blush'] * b['strength'] * 0.9
            lay(wmap * amount * fw, b['colour'], 'blush')
        # lips
        lp = p.get('lips')
        if lp is not None:
            al = sample(lp['alpha'], xy_portrait)
            col = sample(lp['colour'], xy_portrait)
            lay_alpha = np.clip(al, 0, 1) * fw
            albedo[ys, xs] = albedo[ys, xs] * (1 - lay_alpha[:, None]) + col.astype(np.float32) * lay_alpha[:, None]
            rough[ys, xs] = rough[ys, xs] * (1 - lay_alpha) + 0.36 * lay_alpha
            result['lips_texels'] = int((lay_alpha > 0.5).sum())
            result['lips_drawn_from_portrait'] = bool(lp['drawn'])
        # brows
        for side, br in (p.get('brows') or {}).items():
            if br.get('alpha') is None:
                continue
            al = sample(br['alpha'], xy_portrait) * fw
            lay(al * 0.97, np.clip(br['colour'], 0, 1), f'brow_{side}')
            result[f'brow_{side}_texels'] = int((al > 0.5).sum())
    # brows drawn along the openings when the portrait gave none
    brow_colour = ctx.get('brow_colour')
    for side_name, side in (('right', -1), ('left', 1)):
        have = p is not None and (p.get('brows') or {}).get(side_name, {}).get('alpha') is not None and warp is not None
        if have or side_name not in outlines:
            continue
        al = default_brow_alpha(X, Y, outlines[side_name], side, style, texel) * fw
        lay(al * 0.92, brow_colour, f'brow_{side_name}_default')
        result[f'brow_{side_name}_default_texels'] = int((al > 0.5).sum())
    # --- the lash lines
    ink = por.to_linear(np.array([0.13, 0.095, 0.10])) if style != 'realistic' else por.to_linear(np.array([0.16, 0.12, 0.11]))
    if p is not None and p.get('lash_ink') is not None:
        ink = p['lash_ink']
    for side_name, side in (('right', -1), ('left', 1)):
        if side_name not in outlines:
            continue
        band, low = lash_alpha(X, Y, outlines[side_name], side, texel, style, outlines[side_name]['width'])
        band = band * fw * cfg['lash']
        low = low * fw * cfg['lash']
        lay(low * 0.8, ink * 1.8, f'lower_{side_name}')
        lay(band, ink, f'lash_{side_name}')
        rough[ys, xs] = rough[ys, xs] * (1 - band * 0.5) + 0.45 * band * 0.5
        result[f'lash_{side_name}_texels'] = int((band > 0.5).sum())
    return result
