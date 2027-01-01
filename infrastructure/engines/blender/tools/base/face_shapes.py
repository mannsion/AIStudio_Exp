"""The 52 ARKit shapes on the fitted face. They were authored for the base's default head; on a head with larger eyes, a smaller mouth and a shorter lower face a blink no longer closes,
the jaw opens too far and the tongue leaves the mouth. This builds corrected deltas for every shape, in the frame of the head it is given (baked, standing, helpers still in the mesh):
 - the eye shapes (blink, wide, squint, look in / out / up / down) are made here from the eye itself: the lids are carried round the eyeball (elevation changes about its centre, radius kept),
   so a closed upper rim lands on the lower rim's line, lids rest on the ball and never cut into it; the eyeball turns, the lids follow it;
 - the jaw and the mouth shapes are the authored ones scaled by the fitted mouth and lower face, the jaw's opening kept inside what the small mouth can take, the tongue and the teeth held in the mouth;
 - brows, cheeks and nose are the authored ones.
A shape that cannot be built is returned as authored. Lengths in metres; ARKit's left is the character's left (+X)."""
import math

import numpy as np

try:
    from . import face_geo as G
except ImportError:
    import face_geo as G

EYE_SHAPES = ('eyeBlink', 'eyeWide', 'eyeSquint', 'eyeLookUp', 'eyeLookDown', 'eyeLookIn', 'eyeLookOut')
# degrees the eyeball turns at weight 1, and how much of its turn each lid takes with it
GAZE = {'eyeLookUp': (0.0, 18.0), 'eyeLookDown': (0.0, -22.0), 'eyeLookIn': (-24.0, 0.0), 'eyeLookOut': (26.0, 0.0)}
LID_FOLLOW = {'up': (0.6, 0.3), 'down': (-0.55, -0.15)}  # (upper lid, lower lid) per degree of pitch
JAW_OPEN_SCALE = 0.82
TONGUE_IN = 0.40
TEETH_IN = 0.64


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def spherical(P, E):
    d = P - E
    r = np.linalg.norm(d, axis=1)
    psi = np.degrees(np.arctan2(d[:, 0], -d[:, 1]))
    th = np.degrees(np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1])))
    return r, psi, th


def from_spherical(E, r, psi, th):
    p, t = np.radians(psi), np.radians(th)
    return E + r[:, None] * np.stack([np.sin(p) * np.cos(t), -np.cos(p) * np.cos(t), np.sin(t)], 1)


class Eye:
    """One eye: the opening read by rays, the lid zones as per-vertex weights, and the moves of the lids and the ball."""

    def __init__(self, model, P, side):
        self.side = side
        self.model = model
        self.P = P
        self.op = G.Opening(model, P, side)
        self.E = self.op.E
        n = len(P)
        helper = np.zeros(n, bool)
        for g in (f'helper-{side}-eye',):
            helper[model.group_ids[g]] = True
        self.ball = helper
        r, psi, th = spherical(P, self.E)
        self.r, self.psi, self.th = r, psi, th
        ok = np.isfinite(self.op.up) & np.isfinite(self.op.lo) & (self.op.up - self.op.lo > 0.05)
        xs = self.op.psi[ok]
        self.tu = np.interp(psi, xs, self.op.up[ok])
        self.tl = np.interp(psi, xs, self.op.lo[ok])
        a, b = xs.min(), xs.max()
        # along the opening: from the medial corner (u = 0) to the lateral corner (u = U). The inner corner stays a little open, as an eye's does; past either corner nothing moves.
        sign = 1.0 if self.op.psi_out > self.op.psi_in else -1.0
        u = (psi - self.op.psi_in) * sign
        U = abs(self.op.psi_out - self.op.psi_in)
        horizontal = smooth((u + 2.0) / 8.0) * (1.0 - smooth((u - U + 1.0) / 6.0))
        # in front of the ball's centre and not far from it
        cosang = -(P[:, 1] - self.E[1]) / np.maximum(r, 1e-9)
        alpha = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
        depth = 1.0 - smooth((alpha - 62.0) / 36.0)
        near = 1.0 - smooth((r - 0.045) / 0.02)
        far = smooth((r - 0.0125) / 0.003)  # the ball itself and its helper are not lid
        base = horizontal * depth * near * far * (~helper)
        mid = (self.tu + self.tl) / 2
        dv_u = th - self.tu
        dv_l = self.tl - th
        self.wu = base * smooth((th - mid) / np.maximum(self.tu - mid, 1.0)) * (1.0 - smooth((dv_u - 7.0) / 34.0))
        self.wl = base * smooth((mid - th) / np.maximum(mid - self.tl, 1.0)) * (1.0 - smooth((dv_l - 7.0) / 30.0))
        self.height = self.tu - self.tl  # degrees of opening at each vertex's azimuth
        self.hmax = float(np.max(self.op.up[ok] - self.op.lo[ok]))

    def lids(self, d_up, d_lo, taper=False):
        """deltas for moving the upper lid zone by d_up degrees of elevation and the lower by d_lo (arrays over the vertices or scalars)"""
        dth = self.wu * d_up + self.wl * d_lo
        if taper:  # a move that does not shrink with the opening is faded toward the corners, where the two lids meet
            dth = dth * smooth(self.height / (0.5 * self.hmax))
        move = np.abs(dth) > 1e-6
        out = np.zeros_like(self.P)
        if move.any():
            q = from_spherical(self.E, self.r[move], self.psi[move], self.th[move] + dth[move])
            out[move] = q - self.P[move]
        return out

    def blink(self, lower=0.3):
        c = self.tl + lower * (self.tu - self.tl)
        return self.lids(-(self.tu - c), (c - self.tl))

    def wide(self):
        return self.lids(np.minimum(0.30 * self.height, 8.0), -np.minimum(0.06 * self.height, 2.0))

    def squint(self):
        return self.lids(-0.12 * self.height, 0.30 * self.height)

    def look(self, name):
        """the ball turns (helper vertices rotate about its centre), the lids follow the pitch"""
        yaw, pitch = GAZE[name]
        if name in ('eyeLookIn', 'eyeLookOut') and self.side == G.R:
            yaw = -yaw  # GAZE is written for the left eye (+X): in is toward the nose
        out = np.zeros_like(self.P)
        ids = np.where(self.ball)[0]
        v = self.P[ids] - self.E
        cz, sz = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        b = math.radians(-pitch)
        Rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
        out[ids] = (v @ (Rx @ Rz).T) - v
        if pitch:
            fu, fl = LID_FOLLOW['up' if pitch > 0 else 'down']
            out += self.lids(fu * abs(pitch), fl * abs(pitch), taper=True)
        return out


def measure(model, P0, P1):
    """how much the mouth and the lower face of head state P1 are scaled against P0: the landmark vertices are found on P0 and read on both"""
    lm, info = G.find_landmarks(model, P0)
    pos = lambda P, k: (P[lm[k][0]] * lm[k][1][:, None]).sum(0)
    ratios = {}
    for name, a, b, axis in (('mouth_w', 'mouth_corner_l', 'mouth_corner_r', 0), ('lower_h', 'subnasale', 'chin', 2), ('lip_h', 'lip_top', 'lip_bottom', 2)):
        d0 = abs(pos(P0, a)[axis] - pos(P0, b)[axis])
        d1 = abs(pos(P1, a)[axis] - pos(P1, b)[axis])
        if d0 > 1e-4:
            ratios[name] = float(d1 / d0)
    return ratios


def mouth_scale(delta, sx, sz, sy=1.0):
    d = delta.copy()
    d[:, 0] *= sx
    d[:, 1] *= sy
    d[:, 2] *= sz
    return d


def shapes(human, deltas, info=None, log=print):
    """{name: corrected (n,3) delta} for every ARKit shape in `deltas` (the authored deltas, over all the base's vertices). `info` is face.fit's answer (its 'scales')."""
    model = G.Model(human, only_basis=True)
    P = model.basis
    out = {k: np.asarray(v, float).copy() for k, v in deltas.items()}
    scales = (info or {}).get('scales') or {}
    sx, sz = float(scales.get('mouth_w', 1.0)), float(scales.get('lower_h', 1.0))
    # eyes
    for side, tag in ((G.L, 'Left'), (G.R, 'Right')):
        try:
            eye = Eye(model, P, side)
        except Exception as error:
            log(f'face shapes: eye {tag}: {error}; authored shapes kept')
            continue
        for name, make in (('eyeBlink', eye.blink), ('eyeWide', eye.wide), ('eyeSquint', eye.squint)):
            key = name + tag
            if key in out:
                authored = out[key]
                # the lid is made here; what the authored shape did away from the lids (the cheek's rise in a squint, the brow's tug) stays
                keep = 1.0 - np.clip(eye.wu + eye.wl, 0, 1)
                out[key] = make() + authored * keep[:, None] * (1.0 if name == 'eyeSquint' else 0.0)
        for name in ('eyeLookUp', 'eyeLookDown', 'eyeLookIn', 'eyeLookOut'):
            key = name + tag
            if key in out:
                out[key] = eye.look(name)
    # jaw, mouth, tongue
    sy = 1.0
    for key in list(out):
        if key.startswith(('jaw', 'mouth', 'tongue')):
            out[key] = mouth_scale(out[key], sx, sz, sy)
    if 'jawOpen' in out:
        d = out['jawOpen'] * JAW_OPEN_SCALE
        tongue = model.group_ids['helper-tongue']
        teeth = model.group_ids['helper-lower-teeth']
        d[tongue] *= TONGUE_IN / JAW_OPEN_SCALE
        d[teeth] *= TEETH_IN / JAW_OPEN_SCALE
        out['jawOpen'] = d
        if 'mouthClose' in out:
            out['mouthClose'] = out['mouthClose'] * JAW_OPEN_SCALE
    return out
