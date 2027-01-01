"""The solve of the face fit: which base targets move which landmarks (read straight from the target files), the portrait's landmarks laid over the base head
by a similarity transform, and a bounded, regularised least squares for the target weights. The prior's weights are the anchor; the portrait pulls away from them
only as far as the landmarks insist."""
import gzip
import os

import numpy as np

try:
    from . import face_geo as G
except ImportError:
    import face_geo as G

TARGETS = '/opt/mpfb/mpfb/data/targets'

# the portrait's landmarks (MediaPipe 478 indices): lids from the medial corner to the lateral corner, both eyes, named by the character's side
LIDS = {
    'r': {'up': [133, 173, 157, 158, 159, 160, 161, 246, 33], 'lo': [133, 155, 154, 153, 145, 144, 163, 7, 33], 'iris': 468},
    'l': {'up': [362, 398, 384, 385, 386, 387, 388, 466, 263], 'lo': [362, 382, 381, 380, 374, 373, 390, 249, 263], 'iris': 473},
}
# the jaw line below the ear, top to chin, per character side
JAW = {'r': [234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152], 'l': [454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152]}
FRACTIONS = [0.04, 0.12, 0.25, 0.4, 0.5, 0.6, 0.75, 0.88, 0.96]


def read_delta(cat, name, n):
    """a target file as a dense (n,3) delta in the base's frame (MakeHuman's decimetres and axes: x, -z, y)."""
    path = f'{TARGETS}/{cat}/{name}.target.gz'
    out = np.zeros((n, 3))
    with gzip.open(path, 'rt') as f:
        rows = [ln.split() for ln in f if ln.strip() and not ln.startswith('#')]
    if not rows:
        return out
    a = np.array(rows, float)
    ids = a[:, 0].astype(int)
    out[ids] = np.stack([a[:, 1], -a[:, 3], a[:, 2]], 1) * 0.1
    return out


class Variable:
    """One thing the solve may move: a group of target files (both sides of a pair together) with one weight."""

    def __init__(self, name, files, lo=0.0, hi=1.0, ridge=1.0, prior=0.0, delta=None):
        self.name, self.files, self.lo, self.hi, self.ridge, self.prior, self.delta = name, files, lo, hi, ridge, prior, delta
        self.trust = trust_of(name)


FIELD_RANGE = {'face_eyeline': (-0.5, 1.2, 0.6), 'face_chin_up': (-0.5, 1.0, 1.0), 'face_jaw_taper': (-0.5, 1.5, 1.0), 'face_skull_up': (-1.0, 1.0, 1.5), 'face_dome': (-0.6, 1.6, 1.0)}


# how far the portrait may pull a weight away from the prior (the prior keeps what a front picture cannot see: depth, volume, the noses and lips as modelled)
TRUST = [('depth', 0.12), ('volume', 0.15), ('nose-point', 0.15), ('nose-base', 0.12), ('nose-hump', 0.1), ('nose-flaring', 0.2), ('nose-width', 0.2), ('nostrils', 0.2), ('nose-scale-horiz', 0.25),
         ('nose-trans', 0.25), ('prominent', 0.15), ('prognathism', 0.15), ('jaw-drop', 0.15), ('cheek', 0.3), ('head-scale', 0.25), ('head-oval', 0.3), ('head-round', 0.3), ('head-fat', 0.2),
         ('forehead', 0.3), ('eye-bag', 0.15), ('eyefold', 0.25), ('eye-scale', 0.8), ('eye-height', 0.6), ('eye-trans', 0.5), ('eye-corner', 0.4), ('mouth', 0.4), ('chin', 0.45), ('face_', 0.7)]


def trust_of(name):
    for key, t in TRUST:
        if key in name:
            return t
    return 0.35


def pair(cat, stem):
    return [(cat, f'l-{stem}'), (cat, f'r-{stem}')]


def variables(prior_weights, safe, field_deltas=None):
    """The variable set: every face target the fit may use; its start is the prior's weight, its bound the safe range."""
    V = []
    for name, (lo, hi, ridge) in FIELD_RANGE.items():
        if field_deltas and name in field_deltas:
            V.append(Variable(name, [], lo, hi, ridge, prior_weights.get(name, 0.0), field_deltas[name]))

    def add(name, files, ridge=1.0, hi=1.0):
        key = files[0][0] + '/' + files[0][1].replace('l-', '{s}-', 1) if files[0][1].startswith('l-') else files[0][0] + '/' + files[0][1]
        hi = safe.get(key, hi)
        V.append(Variable(name, files, 0.0, hi, ridge, prior_weights.get(key, 0.0)))

    def signed(cat, stem, ridge=1.0, hi=1.0, paired=False):
        for sgn in ('incr', 'decr'):
            s = f'{stem}-{sgn}'
            add(f'{cat}/{s}', pair(cat, s) if paired else [(cat, s)], ridge, hi)

    for stem, r in (('head-scale-horiz', 3.0), ('head-scale-vert', 3.0), ('head-scale-depth', 3.0)):
        signed('head', stem, r)
    add('head/head-round', [('head', 'head-round')], 1.0, 1.0)
    add('head/head-oval', [('head', 'head-oval')], 1.0, 1.0)
    add('head/head-fat-decr', [('head', 'head-fat-decr')], 2.0)
    signed('forehead', 'forehead-scale-vert', 1.0)
    signed('forehead', 'forehead-temple', 1.5)
    add('forehead/forehead-nubian-decr', [('forehead', 'forehead-nubian-decr')], 1.5)
    for stem in ('eye-scale',):
        signed('eyes', stem, 0.6, 2.2, True)
    for stem in ('eye-height1', 'eye-height2', 'eye-height3'):
        signed('eyes', stem, 1.0, 1.5, True)
    for stem in ('eye-trans',):
        for d in ('up', 'down', 'in', 'out'):
            add(f'eyes/{stem}-{d}', pair('eyes', f'{stem}-{d}'), 1.0, 1.5)
    for stem in ('eye-corner1', 'eye-corner2'):
        for d in ('up', 'down'):
            add(f'eyes/{stem}-{d}', pair('eyes', f'{stem}-{d}'), 1.0, 1.5)
    for stem in ('eye-bag',):
        signed('eyes', stem, 2.0, 1.0, True)
    for stem in ('eye-eyefold',):
        for d in ('up', 'down'):
            add(f'eyes/{stem}-{d}', pair('eyes', f'{stem}-{d}'), 2.0, 1.0)
    for stem in ('nose-scale-horiz', 'nose-scale-vert', 'nose-scale-depth', 'nose-width1', 'nose-width2', 'nose-width3', 'nose-nostrils-width', 'nose-volume', 'nose-flaring'):
        signed('nose', stem, 1.0)
    for d in ('up', 'down'):
        add(f'nose/nose-point-{d}', [('nose', f'nose-point-{d}')], 1.0)
        add(f'nose/nose-trans-{d}', [('nose', f'nose-trans-{d}')], 1.0)
        add(f'nose/nose-base-{d}', [('nose', f'nose-base-{d}')], 1.5)
    add('nose/nose-hump-decr', [('nose', 'nose-hump-decr')], 2.0)
    for stem in ('mouth-scale-horiz', 'mouth-scale-vert', 'mouth-scale-depth', 'mouth-upperlip-volume', 'mouth-lowerlip-volume', 'mouth-upperlip-height', 'mouth-lowerlip-height'):
        signed('mouth', stem, 1.0)
    for d in ('up', 'down'):
        add(f'mouth/mouth-trans-{d}', [('mouth', f'mouth-trans-{d}')], 1.0)
        add(f'mouth/mouth-angles-{d}', [('mouth', f'mouth-angles-{d}')], 1.5)
    for stem in ('chin-width', 'chin-height', 'chin-prominent', 'chin-bones', 'chin-jaw-drop', 'chin-prognathism'):
        signed('chin', stem, 1.0)
    add('chin/chin-triangle', [('chin', 'chin-triangle')], 1.0)
    for stem in ('cheek-bones', 'cheek-volume', 'cheek-inner'):
        signed('cheek', stem, 1.0, 1.0, True)
    for d in ('up', 'down'):
        add(f'cheek/cheek-trans-{d}', pair('cheek', f'cheek-trans-{d}'), 1.5)
    # any other target the prior names is kept as it is (the portrait does not move it)
    known = {v.name for v in V}
    for key, w in prior_weights.items():
        if key in known or key.startswith('face_'):
            continue
        cat, stem = key.split('/')
        files = pair(cat, stem[4:]) if stem.startswith('{s}-') else [(cat, stem)]
        if any(f'{c}/{n}'.replace('l-', '{s}-', 1) == key or f'{c}/{n}' == key for c, n in sum((x.files for x in V), [])):
            continue
        V.append(Variable(key, files, 0.0, safe.get(key, 3.0), 50.0, w))
    return V


def jacobian(V, n):
    """per variable the dense delta of the head for weight 1."""
    out = []
    for v in V:
        if v.delta is not None:
            out.append(v.delta)
            continue
        d = np.zeros((n, 3))
        for cat, name in v.files:
            try:
                d += read_delta(cat, name, n)
            except FileNotFoundError:
                pass
        out.append(d)
    return out


def point(P, spec):
    ids, w = spec
    return (P[ids] * w[:, None]).sum(0)


def similarity(base_xz, img_xy, weights):
    """x_img = a X + tx; y_img = -a Z + ty, by weighted least squares: (a, tx, ty)."""
    rows, rhs, wt = [], [], []
    for (X, Z), (x, y), w in zip(base_xz, img_xy, weights):
        rows.append([X, 1, 0]); rhs.append(x); wt.append(w)
        rows.append([-Z, 0, 1]); rhs.append(y); wt.append(w)
    A = np.array(rows) * np.sqrt(wt)[:, None]
    b = np.array(rhs) * np.sqrt(wt)
    sol = np.linalg.lstsq(A, b, rcond=None)[0]
    return sol


def solve_bounded(A, b, lam, x0, lo, hi, sweeps=400):
    """min |A (x - x0) - b|^2 + sum lam_k (x_k - x0_k)^2 with lo <= x <= hi, by projected coordinate descent on the normal equations."""
    n = A.shape[1]
    H = A.T @ A + np.diag(lam)
    g = A.T @ b
    d = np.zeros(n)
    for _ in range(sweeps):
        moved = 0.0
        for k in range(n):
            r = g[k] - H[k] @ d + H[k, k] * d[k]
            new = r / H[k, k]
            new = min(max(new, lo[k] - x0[k]), hi[k] - x0[k])
            moved = max(moved, abs(new - d[k]))
            d[k] = new
        if moved < 1e-7:
            break
    return x0 + d


def target_for(pair, T, rows_poly=None):
    pass


def residual_terms(pairs, P, T):
    """Residual vector (mm in the base's frame) of every pair on head positions P, with the matrix of which coordinate each row reads: rows are (pair index, axis, value)."""
    a, tx, ty = T
    out = []
    for i, (spec, img, kind) in enumerate(zip(pairs.base, pairs.img, pairs.kind)):
        p = point(P, spec)
        if kind == 'xz':
            out.append((i, 0, (a * p[0] + tx - img[0]) / a * 1000))
            out.append((i, 2, (-a * p[2] + ty - img[1]) / a * 1000))
        else:
            y = -a * p[2] + ty
            if img[0] == 'rows':
                rows = img[1]
                ks = sorted(rows)
                if not ks:
                    continue
                yk = min(max(y, ks[0]), ks[-1])
                x = float(np.interp(yk, ks, [rows[k][img[2]] for k in ks]))
            else:
                x = float(np.interp(y, *zip(*sorted((q[1], q[0]) for q in img[1]))))
            out.append((i, 0, (a * p[0] + tx - x) / a * 1000))
    return out


def fit_similarity(pairs, P):
    pts, img, w = [], [], []
    for spec, im, k, wt in zip(pairs.base, pairs.img, pairs.kind, pairs.w):
        if k != 'xz':
            continue
        p = point(P, spec)
        pts.append((p[0], p[2])); img.append(im); w.append(wt)
    return similarity(pts, img, w)


def rms(rows, pairs):
    if not rows:
        return 0.0
    return float(np.sqrt(np.mean([r[2] ** 2 for r in rows])))


def solve(model, V, jac, P0, marks, build, lam=25.0, iters=3, log=print):
    """The weights of V that bring the base's landmarks onto the portrait's. P0 = the head with every variable at its prior; build(model, P, marks) pairs the landmarks."""
    x0 = np.array([v.prior for v in V], float)
    lo = np.array([max(v.lo, v.prior - v.trust) for v in V], float)
    hi = np.array([min(v.hi, v.prior + v.trust) for v in V], float)
    ridge = np.array([v.ridge for v in V], float) * lam
    w = x0.copy()
    P = P0.copy()
    history = []
    T = None
    pairs, info, ops = build(model, P, marks)  # the landmark vertices are chosen once, on the prior's head, and kept (they slide along the surface, never swap)
    if not pairs.names:
        raise ValueError('no landmarks paired')
    Jm0 = None
    for it in range(iters):
        for _ in range(3):
            T = fit_similarity(pairs, P)
        rows = residual_terms(pairs, P, T)
        history.append(rms(rows, pairs))
        a = T[0]
        # linearise: residual at the prior state with u = w - x0
        r_cur = np.array([r[2] for r in rows])
        # a landmark that is far off (a vertex of the outline that is not on it, a misread point) is heard less: Huber weights, 6 mm
        huber = np.minimum(1.0, 6.0 / np.maximum(np.abs(r_cur), 1e-6))
        om = np.array([np.sqrt(pairs.w[r[0]]) for r in rows]) * np.sqrt(huber)
        Jm = np.zeros((len(rows), len(V)))
        for ri, (i, axis, _) in enumerate(rows):
            ids, wt = pairs.base[i]
            sign = 1.0 if axis == 0 else -1.0
            for k in range(len(V)):
                Jm[ri, k] = sign * 1000 * (jac[k][ids, axis] * wt).sum()
        r0 = r_cur + Jm @ (x0 - w)
        w = solve_bounded(Jm * om[:, None], -om * r0, ridge, x0, lo, hi)
        P = P0 + sum(((w[k] - x0[k]) * jac[k] for k in range(len(V))), np.zeros_like(P0))
    for _ in range(3):
        T = fit_similarity(pairs, P)
    rows = residual_terms(pairs, P, T)
    history.append(rms(rows, pairs))
    ptsfinal = {pairs.names[i]: [float(point(P, pairs.base[i])[0]), float(point(P, pairs.base[i])[2])] for i in range(len(pairs.names))}
    return w, {'pts': ptsfinal, 'rms_mm': history, 'scale_px_per_m': float(T[0]), 'pairs': len(pairs.names), 'T': [float(t) for t in T], 'names': pairs.names, 'rows': [(pairs.names[r[0]], r[1], r[2]) for r in rows]}, P


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


FIELDS = ('face_eyeline', 'face_chin_up', 'face_jaw_taper', 'face_skull_up', 'face_dome')


def fields(P, info):
    """Four smooth proportion fields no MakeHuman target gives, as shape-key deltas of weight 1 on head state P:
    the eye line sliding down between the crown and the chin (a lower, bigger forehead, a shorter lower face), the chin lifting (the neck takes the stretch),
    the jaw tapering toward the chin, the skull rising, the dome of the cranium widening. All vanish toward the neck and the shoulders."""
    z, x = P[:, 2], P[:, 0]
    ez, cz, tz = info['ez'], info['chin_z'], info['top_z']
    d = {}
    f = np.zeros_like(P)
    below = smooth((z - cz) / max(ez - cz, 1e-3))
    above = smooth((tz - z) / max(tz - ez, 1e-3))
    B = np.where(z >= cz, np.where(z <= ez, below, above), 0.0)
    B[z > tz] = 0.0
    f[:, 2] = -0.025 * B
    d['face_eyeline'] = f
    f = np.zeros_like(P)
    u = np.where(z <= ez, smooth((ez - z) / max(ez - cz, 1e-3)), 0.0)
    C = np.where(z >= cz, u, 1.0 - smooth((cz - z) / 0.06))
    C[z > ez] = 0.0
    f[:, 2] = 0.02 * C
    d['face_chin_up'] = f
    f = np.zeros_like(P)
    T = np.where(z < ez - 0.012, np.where(z >= cz, smooth((ez - 0.012 - z) / max(ez - 0.012 - cz, 1e-3)), 1.0 - smooth((cz - z) / 0.05)), 0.0)
    near = np.abs(x) < 0.075
    f[:, 0] = np.where(near, -0.2 * x * T, 0.0)
    d['face_jaw_taper'] = f
    f = np.zeros_like(P)
    U = np.where(z > ez, smooth((z - ez) / max(tz - ez, 1e-3)), 0.0)
    f[:, 2] = 0.01 * U
    d['face_skull_up'] = f
    f = np.zeros_like(P)
    D = smooth((z - ez - 0.005) / 0.05) * (1.0 - 0.6 * smooth((z - (tz - 0.014)) / 0.014))
    D[z > tz + 0.01] = 0.0
    f[:, 0] = np.where(np.abs(x) < 0.09, 0.12 * x * D, 0.0)
    d['face_dome'] = f
    return d
