"""Geometry of the base head for the face fit: the base as arrays (every shape key is a linear delta of the Basis, so a head is basis + sum of weight x delta),
the eye frames, the lid openings read by rays from each eyeball's centre, and the landmark vertices on the base (found by rule on the current head, not by id).
Blender axes: +Z up, the character looks toward -Y, its left side is +X. Lengths are metres."""
import math

import numpy as np

L, R = 'l', 'r'


class Model:
    """The head as numpy: basis (n,3), one delta per shape key, current weights. position(w) is exact because MPFB keys are all relative to the Basis."""

    def __init__(self, human, only_basis=False):
        me = human.data
        self.human = human
        n = len(me.vertices)
        self.n = n
        kb = me.shape_keys.key_blocks if me.shape_keys else None
        self.delta = {}
        self.value = {}
        if kb is None:  # a baked human: the vertices are the head
            a = np.empty(n * 3, np.float32)
            me.vertices.foreach_get('co', a)
            self.basis = a.reshape(n, 3).astype(np.float64)
        else:
            self.basis = self._read(kb['Basis'].data, n)
            if only_basis:
                kb = []
            for k in kb:
                if k.name == 'Basis':
                    continue
                self.delta[k.name] = (self._read(k.data, n) - self.basis).astype(np.float32)
                self.value[k.name] = float(k.value)
        self.groups = {g.name: g.index for g in human.vertex_groups}
        gm = {}
        for v in me.vertices:
            for g in v.groups:
                gm.setdefault(g.group, []).append(v.index)
        self.group_ids = {name: np.array(gm.get(i, []), int) for name, i in self.groups.items()}
        self.polys = [tuple(p.vertices) for p in me.polygons]
        body = np.zeros(n, bool)
        body[self.group_ids['body']] = True
        self.body = body
        self.skin_polys = [p for p in self.polys if body[p[0]]]

    @staticmethod
    def _read(data, n):
        a = np.empty(n * 3, np.float32)
        data.foreach_get('co', a)
        return a.reshape(n, 3).astype(np.float64)

    def position(self, values=None):
        w = self.value if values is None else values
        P = self.basis.copy()
        for name, v in w.items():
            if v and name in self.delta:
                P += v * self.delta[name]
        return P

    def column(self, name):
        return self.delta[name]


def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def eye_center(model, P, side):
    ids = model.group_ids[f'helper-{side}-eye']
    return P[ids].mean(0)


def direction(psi, theta):
    """psi: degrees toward the character's left (+X) from straight ahead; theta: degrees up."""
    p, t = math.radians(psi), math.radians(theta)
    return (math.sin(p) * math.cos(t), -math.cos(p) * math.cos(t), math.sin(t))


class Opening:
    """One eye's lid opening seen from the centre of its eyeball: for each azimuth psi, the elevations where the rim of the upper and the lower lid are."""

    def __init__(self, model, P, side, step=0.5, tstep=0.25, psi_range=(-62, 62)):
        from mathutils import Vector
        from mathutils.bvhtree import BVHTree
        self.side = side
        self.E = eye_center(model, P, side)
        sign = 1.0 if side == L else -1.0  # outer corner direction in psi for this eye: left eye's outer side is +X
        self.sign = sign
        tree = BVHTree.FromPolygons([tuple(v) for v in P], model.skin_polys, all_triangles=False)
        self.tree = tree
        o = Vector(self.E)
        self.psi = np.arange(psi_range[0], psi_range[1] + 1e-6, step)
        up = np.full(len(self.psi), np.nan)
        lo = np.full(len(self.psi), np.nan)
        thetas = np.arange(-50, 50 + 1e-6, tstep)
        # the opening is the run of free rays that holds the straight-ahead direction of the eye (or the nearest free run to it)
        for k, psi in enumerate(self.psi):
            free = np.array([tree.ray_cast(o, Vector(direction(psi, t)), 1.0)[0] is None for t in thetas])
            if not free.any():
                continue
            idx = np.where(free)[0]
            runs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
            run = min(runs, key=lambda r: abs(thetas[r].mean()) - 0.01 * len(r))
            lo[k], up[k] = thetas[run[0]], thetas[run[-1]]
        self.up, self.lo = up, lo
        height = np.where(np.isfinite(up), up - lo, 0.0)
        ok = np.where(height > max(0.6, 0.14 * height.max()))[0]
        if len(ok) < 5:
            raise ValueError('no lid opening found')
        self.k0, self.k1 = ok[0], ok[-1]
        self.psi_a, self.psi_b = self.psi[ok[0]], self.psi[ok[-1]]  # low psi end and high psi end
        # medial and lateral ends: the left eye's lateral end is the high psi
        self.psi_out = self.psi_b if side == L else self.psi_a
        self.psi_in = self.psi_a if side == L else self.psi_b

    def at(self, psi, which):
        a = self.up if which == 'up' else self.lo
        return float(np.interp(psi, self.psi, a))

    def hit(self, psi, theta, outset=0.35):
        """the skin point on the rim: the first hit of a ray just past the opening (above for the upper rim, below for the lower)."""
        from mathutils import Vector
        r = self.tree.ray_cast(Vector(self.E), Vector(direction(psi, theta)), 1.0)
        if r[0] is None:
            return None
        return np.array(r[0]), r[2]

    def rim_points(self, fractions):
        """3D points on the upper and lower rims at fractions (0 medial, 1 lateral) of the opening in psi; plus the polygons they sit on."""
        out = {'up': [], 'lo': []}
        for f in fractions:
            psi = self.psi_in + f * (self.psi_out - self.psi_in)
            tu, tl = self.at(psi, 'up'), self.at(psi, 'lo')
            for which, th in (('up', tu + 0.5), ('lo', tl - 0.5)):
                out[which].append(self.hit(psi, th))
        return out


def poly_weights(model, P, point, poly_index):
    """barycentre-like weights of a point on a quad: inverse distance to its corners."""
    ids = np.array(model.polys[poly_index])
    d = np.linalg.norm(P[ids] - point, axis=1)
    w = 1.0 / (d + 2e-4) ** 2
    return ids, w / w.sum()


def find_landmarks(model, P):
    """Landmarks of the current head as {name: (ids, weights)}, each a point on the base; the rules read the head itself so they hold for any state of the targets."""
    lm = {}
    body = model.body
    mid = model.group_ids['Mid']
    El, Er = eye_center(model, P, L), eye_center(model, P, R)
    ez = (El[2] + Er[2]) / 2
    ey = (El[1] + Er[1]) / 2
    # midline chain: the front-most vertex per height among 'Mid' vertices of the skin
    cand = [i for i in mid if body[i] and ez - 0.14 < P[i, 2] < ez + 0.12 and P[i, 1] < ey + 0.002]
    cand = np.array(cand)
    zs = P[cand, 2]
    order = np.argsort(-zs)
    chain, last = [], None
    for i in cand[order]:
        if last is not None and abs(P[i, 2] - P[last, 2]) < 0.0008:
            if P[i, 1] < P[last, 1]:
                chain[-1] = i
                last = i
            continue
        chain.append(i)
        last = i
    chain = np.array(chain)
    cz, cy = P[chain, 2], P[chain, 1]
    skull = np.where(body & (P[:, 2] > ez) & (P[:, 2] < ez + 0.2) & (np.abs(P[:, 0]) < 0.08))[0]
    top = skull[np.argmax(P[skull, 2])]
    lm['head_top'] = (np.array([top]), np.array([1.0]))
    # nose tip: the front-most point of the chain between the eyes and the lip
    sel = (cz < ez - 0.012) & (cz > ez - 0.06)
    tip = chain[sel][np.argmin(cy[sel])]
    lm['nose_tip'] = (np.array([tip]), np.array([1.0]))
    tz, ty = P[tip, 2], P[tip, 1]
    # subnasale: the deepest recess under the tip
    sel = (cz < tz - 0.004) & (cz > tz - 0.03)
    sn = chain[sel][np.argmax(cy[sel])]
    lm['subnasale'] = (np.array([sn]), np.array([1.0]))
    # lips: the vertex group gives the vermilion; the top and the bottom of its outer chain, the corners at its widest
    lips = model.group_ids['lips']
    lx = np.abs(P[lips, 0])
    outer = lips[P[lips, 1] < ty + 0.0105]
    lm_top = chain[(cz < P[sn, 2] - 0.0015) & (cz > P[sn, 2] - 0.02)]
    # the upper lip's top edge on the chain is the first chain vertex that belongs to the lips group
    lipset = set(lips.tolist())
    lip_chain = [i for i in chain if i in lipset]
    top_lip = lip_chain[0]
    bot_lip = lip_chain[-1]
    lm['lip_top'] = (np.array([top_lip]), np.array([1.0]))
    lm['lip_bottom'] = (np.array([bot_lip]), np.array([1.0]))
    # corners: widest lips vertices on each side, at the seam height; the seam sits at the corner height
    # the lips group runs on past the true corner into the cheek; the corner is where the lip's height has dwindled to a fifth of its height at the middle
    front = lips[P[lips, 1] < ty + 0.0105]
    mid_h = np.ptp(P[front[np.abs(P[front, 0]) < 0.004], 2])
    for side, sgn in ((L, 1.0), (R, -1.0)):
        cl = front[(P[front, 0] * sgn > 0)]
        xs = P[cl, 0] * sgn
        corner_x = xs.max()
        for x in np.arange(xs.max(), 0.0, -0.001):
            band = cl[(xs > x - 0.0015) & (xs <= x + 0.0015)]
            if len(band) and np.ptp(P[band, 2]) > 0.2 * mid_h:
                corner_x = x
                break
        band = cl[np.abs(xs - corner_x) < 0.0015]
        zc = float(np.median(P[band, 2])) if len(band) else float(np.median(P[cl, 2]))
        i = band[np.argmin(np.abs(P[band, 2] - zc))] if len(band) else cl[np.argmax(xs)]
        lm[f'mouth_corner_{side}'] = (np.array([i]), np.array([1.0]))
    # chin: the lowest chain vertex that is still the chin (it turns toward the neck behind it)
    sel = (cz < P[bot_lip, 2] - 0.012) & (cy < P[bot_lip, 1] + 0.012)
    chin = chain[sel][np.argmin(cz[sel])]
    lm['chin'] = (np.array([chin]), np.array([1.0]))
    # alar wings: the widest skin points of the nose, between the tip and the subnasale heights, standing off the face
    for side, sgn in ((L, 1.0), (R, -1.0)):
        sel = np.where(body & (P[:, 0] * sgn > 0.004) & (P[:, 0] * sgn < 0.03) & (np.abs(P[:, 2] - (tz + P[sn, 2]) / 2) < 0.004) & (P[:, 1] < ty + 0.013))[0]
        if len(sel):
            i = sel[np.argmax(P[sel, 0] * sgn)]
            lm[f'alar_{side}'] = (np.array([i]), np.array([1.0]))
    return lm, {'ez': ez, 'ey': ey, 'tip_z': tz, 'tip_y': ty, 'chin_z': P[chin, 2], 'top_z': P[top, 2], 'lip_top_z': P[top_lip, 2], 'lip_bottom_z': P[bot_lip, 2]}


def contour_vertices(model, P, side, zlevels, ymax=None):
    """For each height, the skin vertex that reaches furthest out on that side (not the ears), for matching the outline; ymax keeps to the front of the head (the jaw line)."""
    sgn = 1.0 if side == L else -1.0
    ears = set(model.group_ids['ears'].tolist())
    ez = (eye_center(model, P, L)[2] + eye_center(model, P, R)[2]) / 2
    ey = (eye_center(model, P, L)[1] + eye_center(model, P, R)[1]) / 2

    ear = model.group_ids['ears']
    ear_front = float(np.percentile(P[ear, 1], 8))  # the front edge of the ear: the jaw's outline lies ahead of it

    def limit(z):
        if ymax is None:
            return 1e9
        t = min(max((z - (ez - 0.095)) / 0.065, 0.0), 1.0)
        return ey - 0.015 + (ear_front + 0.004 - (ey - 0.015)) * t

    cand = np.array([i for i in np.where(model.body)[0] if i not in ears and abs(P[i, 0]) > 0.02 and ez - 0.13 < P[i, 2] < ez + 0.12])
    out = []
    # the outline as a chain: the outermost vertex of each thin band of height; a level is a point between the two chain vertices around it
    chain = []
    for z in np.arange(ez - 0.13, ez + 0.12, 0.0012):
        sel = cand[np.abs(P[cand, 2] - z) < 0.0012]
        if len(sel):
            sel = sel[P[sel, 1] < limit(z)]
        if len(sel):
            v = int(sel[np.argmax(P[sel, 0] * sgn)])
            if not chain or chain[-1] != v:
                chain.append(v)
    zc = np.array([P[v, 2] for v in chain]) if chain else np.zeros(0)
    for z in zlevels:
        if len(chain) < 2:
            out.append(None)
            continue
        above = [v for v in chain if P[v, 2] >= z]
        below = [v for v in chain if P[v, 2] < z]
        if not above or not below:
            out.append(None)
            continue
        va = min(above, key=lambda v: P[v, 2] - z)
        vb = max(below, key=lambda v: P[v, 2])
        t = (P[va, 2] - z) / max(P[va, 2] - P[vb, 2], 1e-6)
        out.append((np.array([va, vb]), np.array([1.0 - t, t])))
    return out
