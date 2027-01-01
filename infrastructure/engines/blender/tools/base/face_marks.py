"""The portrait side of the face fit: read its landmarks and silhouette once (MediaPipe runs in the engine's own venv), and pair them with the base's landmarks."""
import json
import os
import subprocess
import tempfile

import numpy as np

try:
    from . import face_fit as F
except ImportError:
    import face_fit as F
try:
    from . import face_geo as G
except ImportError:
    import face_geo as G

TOOL = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'face_marks_tool.py')
VENV_PYTHON = '/opt/venv/bin/python'


def read_marks(inputs, log=print):
    """The portrait's landmarks as a dict {points: [[x, y]] * 478, size, silhouette}, or None. A `portrait_marks.json` among the inputs wins; otherwise MediaPipe reads the portrait."""
    folder = inputs.get('dir') or ''
    given = os.path.join(folder, 'portrait_marks.json')
    if os.path.exists(given):
        try:
            d = json.load(open(given))
            if len(d.get('points', [])) >= 468:
                return d
        except Exception as error:
            log(f'portrait_marks.json unreadable: {error}')
    portrait = inputs.get('portrait')
    if not portrait or not os.path.exists(portrait) or not os.path.exists(VENV_PYTHON):
        return None
    out = os.path.join(tempfile.mkdtemp(prefix='face-marks-'), 'marks.json')
    try:
        subprocess.run([VENV_PYTHON, TOOL, portrait, out], check=True, capture_output=True, timeout=180)
        d = json.load(open(out))
        return d if len(d.get('points', [])) >= 468 else None
    except Exception as error:
        log(f'landmarks of the portrait failed: {error}')
        return None


def lid_curve(points, idx, f):
    """the lid polyline (medial corner to lateral corner) at fraction f of its x extent: (x, y)."""
    p = np.array([points[i] for i in idx])
    x = p[:, 0]
    x0, x1 = x[0], x[-1]
    t = x0 + f * (x1 - x0)
    order = np.argsort(x)
    return np.array([t, np.interp(t, x[order], p[order, 1])])


def polyline_x(poly, y):
    """x of a polyline that runs down the picture, at height y (clamped)."""
    p = np.array(poly)
    order = np.argsort(p[:, 1])
    return float(np.interp(y, p[order, 1], p[order, 0]))


class Pairs:
    """Base landmarks (as vertex weights) matched with portrait positions; point pairs fit x and z, contour pairs only the outward x at their own height."""

    def __init__(self):
        self.names, self.base, self.img, self.w, self.kind = [], [], [], [], []

    def add(self, name, spec, img, w, kind='xz'):
        self.names.append(name); self.base.append(spec); self.img.append(img); self.w.append(w); self.kind.append(kind)


def contour_levels(info):
    """heights (m above the eye line) of the outline points: the cranium above the ears and the jaw below them."""
    return [0.080, 0.070, 0.060, 0.050, 0.040, 0.030, 0.020], [-0.010, -0.020, -0.030, -0.040, -0.050, -0.060, -0.070, -0.080]


def build(model, P, marks, weights=None):
    """Pair the base's landmarks on head state P with the portrait's. Returns Pairs and the base info."""
    pts = marks['points']
    lm, info = G.find_landmarks(model, P)
    pairs = Pairs()
    W = {'corner': 1.0, 'lid': 1.0, 'iris': 0.3, 'nose_tip': 0.8, 'subnasale': 0.6, 'alar': 0.15, 'mouth_corner': 1.0, 'lip': 0.8, 'chin': 1.0, 'top': 1.0, 'contour': 0.7}
    if weights:
        W.update(weights)
    # eyes
    ops = {}
    for side in ('l', 'r'):
        try:
            op = G.Opening(model, P, side)
        except ValueError:
            continue
        ops[side] = op
        rp = op.rim_points(FRACTIONS_ALL)
        for which in ('up', 'lo'):
            for j, f in enumerate(FRACTIONS_ALL):
                hit = rp[which][j]
                if hit is None:
                    continue
                ids, w = G.poly_weights(model, P, hit[0], hit[1])
                corner = f in (FRACTIONS_ALL[0], FRACTIONS_ALL[-1])
                img = lid_curve(pts, F.LIDS[side][which], f)
                pairs.add(f'eye_{side}_{which}_{j}', (ids, w), img, W['corner'] if corner else W['lid'])
        ids = model.group_ids[f'helper-{side}-eye']
        pairs.add(f'iris_{side}', (ids, np.full(len(ids), 1.0 / len(ids))), np.array(pts[F.LIDS[side]['iris']]), W['iris'])
    simple = [('nose_tip', 1, 'nose_tip'), ('subnasale', 2, 'subnasale'), ('alar_l', 358, 'alar'), ('alar_r', 129, 'alar'), ('mouth_corner_l', 291, 'mouth_corner'),
              ('mouth_corner_r', 61, 'mouth_corner'), ('lip_top', 0, 'lip'), ('lip_bottom', 17, 'lip'), ('chin', 152, 'chin')]
    for name, mp, w in simple:
        if name in lm:
            pairs.add(name, lm[name], np.array(pts[mp]), W[w])
    sil = marks.get('silhouette')
    if sil and 'head_top' in lm:
        cx = marks['size'][0] / 2
        pairs.add('head_top', lm['head_top'], np.array([cx, sil['top']]), W['top'])
    # outline: x only, at the vertex's own height
    cran, jaw = contour_levels(info)
    ez = info['ez']
    cran = [z for z in cran if ez + z < info['top_z'] - 0.022]  # the levels near the crown have almost no width to measure
    for side in ('l', 'r'):
        sgn = 1.0 if side == 'l' else -1.0
        rows = {int(k): v for k, v in (sil or {}).get('rows', {}).items()}
        keys = sorted(rows)
        for z in cran:
            if not keys:
                break
            v = G.contour_vertices(model, P, side, [ez + z])[0]
            if v is not None:
                pairs.add(f'cranium_{side}_{z:.3f}', v, ('rows', rows, 1 if side == 'l' else 0), W['contour'], 'x')
        for z in jaw:
            v = G.contour_vertices(model, P, side, [ez + z], ymax=info['ey'] + 0.012)[0]
            if v is not None:
                poly = [pts[i] for i in F.JAW[side]]
                pairs.add(f'jaw_{side}_{z:.3f}', v, ('poly', poly), W['contour'], 'x')
    return pairs, info, ops


FRACTIONS_ALL = F.FRACTIONS
