"""Fits the parametric base's BODY to a character's design: measure the target (the picture's silhouette and a sculpt used only as a measuring tape),
measure the base with the very same code, and solve the base's macros and detail targets so that the two agree, with the design's words as prior and
tie-breaker. It never fails: no sculpt means silhouette plus words, no picture means words, a solve that goes wrong means the prior.

`fit(services, human, inputs) -> dict` (see tools/base/build.py for the caller). Only targets and macros are touched; heads, faces and neck
lengths belong to face.py (this file only scales the head as a whole relative to the body: head-scale-*).
"""
import gzip
import json
import math
import os
import re
import time

import numpy as np

from base import measure as M

# ------------------------------------------------------------------ what the base can do

# signed controls: name -> (folder, target stem, (low, high) allowed weights). A negative value loads `<stem>-decr`, a positive one `<stem>-incr`.
# The ranges are the ones that stay clean when rendered at the extremes (every control was rendered at both ends and neutral; the high sides of hips,
# thigh, knee, calf, breast spacing and the head scales make shelves, lumps or creases beyond what is allowed here).
DETAILS = {
    'bust-circ': ('torso', 'measure-bust-circ', (0.0, 0.0)),
    'underbust-circ': ('torso', 'measure-underbust-circ', (0.0, 0.0)),
    'waist-circ': ('torso', 'measure-waist-circ', (-1.0, 1.0)),
    'hips-circ': ('torso', 'measure-hips-circ', (-1.0, 0.7)),
    'shoulder-dist': ('torso', 'measure-shoulder-dist', (-1.0, 1.0)),
    'napetowaist': ('torso', 'measure-napetowaist-dist', (-1.0, 1.0)),
    'waisttohip': ('torso', 'measure-waisttohip-dist', (-1.0, 1.0)),
    'torso-depth': ('torso', 'torso-scale-depth', (-1.0, 1.0)),
    'torso-horiz': ('torso', 'torso-scale-horiz', (-1.0, 1.0)),
    'torso-vshape': ('torso', 'torso-vshape', (-1.0, 1.0)),
    'breast-dist': ('breast', 'breast-dist', (-0.4, 0.5)),
    'breast-lift': ('breast', 'breast-trans', (0.0, 0.0), ('down', 'up')),
    'breast-volume-vert': ('breast', 'breast-volume-vert', (0.0, 0.0), ('down', 'up')),
    'hip-depth': ('hip', 'hip-scale-depth', (-1.0, 0.7)),
    'hip-horiz': ('hip', 'hip-scale-horiz', (-1.0, 0.8)),
    'buttocks': ('buttocks', 'buttocks-volume', (-1.0, 1.0)),
    'upperlegs-height': ('legs', 'upperlegs-height', (-1.0, 1.0)),
    'lowerlegs-height': ('legs', 'lowerlegs-height', (-1.0, 1.0)),
    'thigh-circ': ('legs', 'measure-thigh-circ', (-1.0, 0.5)),
    'knee-circ': ('legs', 'measure-knee-circ', (-1.0, 0.7)),
    'calf-circ': ('legs', 'measure-calf-circ', (-1.0, 0.6)),
    'upperarm-length': ('arms', 'measure-upperarm-length', (-1.0, 1.0)),
    'lowerarm-length': ('arms', 'measure-lowerarm-length', (-1.0, 1.0)),
    'upperarm-circ': ('arms', 'measure-upperarm-circ', (-1.0, 1.0)),
    'lowerarm-fat': ('arms', 'lowerarm-fat', (-1.0, 1.0), None, True),
    'head-horiz': ('head', 'head-scale-horiz', (-0.6, 0.3)),
    'head-depth': ('head', 'head-scale-depth', (-0.6, 0.3)),
    'head-vert': ('head', 'head-scale-vert', (-0.6, 0.3)),
}
# these are always on: the product's character is a clean doll (no nipple detail; the contract's `breast-point-decr`)
FIXED = {'breast-point-decr': ('breast', 1.0), 'nipple-point-decr': ('breast', 1.0), 'nipple-size-decr': ('breast', 1.0)}

MACROS = {  # name -> allowed range; gender and age are fixed (an adult, at least 25)
    'weight': (0.20, 0.95), 'muscle': (0.15, 0.95), 'proportions': (0.30, 1.0), 'height': (0.0, 1.0), 'cupsize': (0.0, 1.0),
}
ADULT_HEADS = 7.0     # crown to chin
DEFAULT_RACE = {'asian': 0.5, 'caucasian': 0.5, 'african': 0.0}

SIGMA = {'w': 0.0035, 'd': 0.005, 'g': 0.007, 'z': 0.006, 'reach': 0.008, 'head': 0.004, 'arm': 0.006, 'stature': 0.006}
EMPHASIS = {'bust_g': 1.5, 'bust_d': 1.5, 'bust_w': 1.2, 'waist_g': 1.3, 'hip_g': 1.2, 'crotch_z': 1.5, 'knee_z': 0.8, 'calf_z': 0.6, 'ankle_z': 0.4, 'waist_z': 0.8, 'hip_z': 0.8,
            'bust_z': 0.8, 'ankle_g': 0.6, 'ankle_w': 0.6, 'reach': 0.7, 'under_g': 1.2, 'stature': 2.0}


def sigma_of(key):
    if key == 'stature':
        base = SIGMA['stature']
    elif key.startswith('head'):
        base = SIGMA['head']
    elif key in ('uarm_g', 'farm_g'):
        base = SIGMA['arm']
    elif key == 'reach':
        base = SIGMA['reach']
    else:
        base = SIGMA[key.rsplit('_', 1)[1]]
    return base / EMPHASIS.get(key, 1.0)


# ------------------------------------------------------------------ the design's words

CUPS = {'aa': 0.05, 'a': 0.2, 'b': 0.35, 'c': 0.5, 'd': 0.64, 'dd': 0.78, 'e': 0.85, 'f': 0.86, 'g': 0.92, 'h': 0.96, 'i': 1.0, 'j': 1.0}


def read_words(design, args):
    """Prior, bounds and stature from the design's words. Returns a dict; nothing is ever an error."""
    design = design or {}
    text = ' '.join(str(design.get(k) or '') for k in ('body', 'summary', 'subject')).lower()
    text = re.sub(r'an adult, at least 25[^.]*\.|completely bald[^.]*\.|standing in a t-pose[^.]*\.|wearing only[^.]*\.', ' ', text)
    text = re.sub(r'\bheads? tall\b|\bseven heads\b', ' ', text)
    items = [c.strip() for c in re.split(r'[,;:.]| and ', text) if c.strip()]
    bust_re = re.compile(r'breast|bust|chest|boob|cleavage|\bcup\b|busty')
    bust_adjectives = {'large', 'full', 'heavy', 'round', 'big', 'small', 'huge', 'ample', 'generous', 'perky', 'soft', 'firm', 'massive', 'enormous', 'voluptuous',
                       'modest', 'slight', 'tiny', 'little', 'medium', 'average', 'flat', 'very', 'giant', 'gigantic', 'a'}
    mine = set()
    for i, item in enumerate(items):
        if bust_re.search(item):
            mine.add(i)
            j = i - 1
            while j >= 0 and len(items[j].split()) <= 2 and all(w in bust_adjectives for w in items[j].split()):   # "large, full, heavy, round breasts"
                mine.add(j)
                j -= 1
    bust_text = ' '.join(items[i] for i in sorted(mine))
    build_text = ' '.join(items[i] for i in range(len(items)) if i not in mine)
    notes = []
    female = re.search(r'\b(woman|girl|female|lady|feminine|she|her)\b', text)
    male = re.search(r'\b(man|male|masculine|guy|gentleman|he|his)\b', text)
    gender = 1.0 if (male and not female) else 0.0
    if args.get('gender') is not None:
        gender = float(args['gender'])
    prior = {'weight': 0.40, 'muscle': 0.35, 'proportions': 0.85, 'cupsize': 0.72, 'firmness': 0.85} if gender < 0.5 else \
            {'weight': 0.45, 'muscle': 0.62, 'proportions': 0.80, 'cupsize': 0.5, 'firmness': 0.5}
    bounds = {k: list(v) for k, v in MACROS.items()}
    stature = 1.70 if gender < 0.5 else 1.79
    strong = {}   # macro -> True when the words state it, so the picture may not talk it away

    def has(pattern, source=None):
        return re.search(pattern, build_text if source is None else source) is not None
    if has(r'\b(slim|slender|thin|lean|willowy|svelte|lithe|slight|delicate)\b'):
        prior['weight'] -= 0.10; notes.append('slim')
    if has(r'\b(skinny|waif|gaunt|bony)\b'):
        prior['weight'] -= 0.15; notes.append('very slim (kept healthy)')
    if has(r'\b(heavy|plus-size|plus size|plump|chubby|curvy|voluptuous|thick|stocky|full-figured|overweight|stout|large build|big build|broad)\b'):
        prior['weight'] += 0.22; notes.append('heavy'); strong['weight'] = True
    if has(r'\b(muscular|ripped|buff|powerful|brawny)\b|\bathletic\b(?<!lightly athletic)'):
        prior['muscle'] += 0.25; notes.append('muscular'); strong['muscle'] = True
    elif has(r'\b(lightly athletic|toned|fit|strong)\b'):
        prior['muscle'] += 0.08; notes.append('lightly athletic')
    if has(r'\b(no muscle|soft|smooth skin with no muscle|without muscle)\b'):
        prior['muscle'] -= 0.10
    if has(r'\b(petite|short|small frame|tiny|diminutive|compact)\b'):
        stature -= 0.12; notes.append('short'); prior['weight'] -= 0.04
    if has(r'\b(tall|towering|statuesque)\b'):
        stature += 0.06; notes.append('tall')
    m = re.search(r'(\d)\s*(?:\'|ft|feet|foot)\s*(\d{1,2})?', build_text)
    if m:
        stature = (int(m.group(1)) * 12 + int(m.group(2) or 0)) * 0.0254
    m = re.search(r'\b(1[.,]\d{1,2})\s*m\b|\b(1[5-9]\d)\s*cm\b', build_text)
    if m:
        stature = float((m.group(1) or '').replace(',', '.')) if m.group(1) else float(m.group(2)) / 100
    if args.get('heightMeters'):
        stature = float(args['heightMeters'])
    stature = float(np.clip(stature, 1.45, 2.05))
    # bust
    cup = None
    m = re.search(r'\b([a-j]{1,2})[\s-]*cup\b', bust_text)
    if m and m.group(1) in CUPS:
        cup = CUPS[m.group(1)]; notes.append('cup ' + m.group(1).upper())
    elif re.search(r'\b(huge|massive|enormous|gigantic|giant|very large|very big)\b', bust_text):
        cup = 0.95; notes.append('huge bust')
    elif re.search(r'\b(large|full|big|busty|ample|generous|heavy|voluptuous|round)\b', bust_text):
        cup = 0.8; notes.append('full bust')
    elif re.search(r'\b(flat|small|modest|slight|petite|tiny|little)\b', bust_text):
        cup = 0.18; notes.append('small bust')
    elif re.search(r'\b(average|medium|moderate)\b', bust_text):
        cup = 0.5
    if gender >= 0.5:
        cup = None
    if cup is not None:
        prior['cupsize'] = cup
        bounds['cupsize'] = [max(0.0, cup - 0.22), min(1.0, cup + 0.22)]
        strong['cupsize'] = True
    if gender < 0.5 and cup is None:
        bounds['cupsize'] = [0.45, 1.0]            # the default build is a full bust, never flat
    if gender >= 0.5:
        bounds['cupsize'] = [0.5, 0.5]
    if has(r'\b(slim|slender)\b') is False:
        pass
    for key in ('weight', 'muscle'):
        prior[key] = float(np.clip(prior[key], *bounds[key]))
    prior['cupsize'] = float(np.clip(prior['cupsize'], *bounds['cupsize']))
    return {'gender': gender, 'prior': prior, 'bounds': bounds, 'stature': stature, 'notes': notes, 'strong': strong, 'race': dict(args.get('race') or DEFAULT_RACE)}


# ------------------------------------------------------------------ the base as numbers

class Model:
    """The base's vertices as a function of macros and detail weights, computed here (targets are linear vertex offsets), so a fit evaluates
    thousands of bodies without touching Blender's shape keys."""

    def __init__(self, services, human):
        self.services = services
        self.T = services.TargetService
        self.dir = os.path.join(os.path.dirname(services.__file__), '..', 'data', 'targets')
        self.dir = os.path.normpath(self.dir)
        keys = human.data.shape_keys.key_blocks
        self.basis = np.array([v.co[:] for v in keys['Basis'].data], dtype=np.float64)
        self.n = 13380                                   # body vertices; the rest is helper geometry (eyes, teeth, joint cubes ...)
        self.cache = {}
        polys = [tuple(p.vertices) for p in human.data.polygons if all(v < self.n for v in p.vertices)]
        tri = []
        for p in polys:
            for i in range(1, len(p) - 1):
                tri.append((p[0], p[i], p[i + 1]))
        self.tri = np.array(tri, dtype=np.int64)
        self.labels = self._labels()
        arm = self.labels < 0
        self.arm_mask = np.zeros(len(self.basis), bool)
        self.arm_mask[:] = False
        self.arm_mask[:len(arm)] = arm
        self.tri_trunk = self.tri[~self.arm_mask[self.tri].any(1)]
        self.groups = {}
        wanted = {'joint-l-shoulder', 'joint-r-shoulder', 'joint-l-elbow', 'joint-l-hand', 'joint-head'}
        index = {g.index: g.name for g in human.vertex_groups if g.name in wanted}
        for v in human.data.vertices:
            for g in v.groups:
                if g.group in index:
                    self.groups.setdefault(index[g.group], []).append(v.index)

    def _labels(self):
        """-1 for vertices that belong to an arm or hand (by the authored mixamo weights); otherwise the index of the dominant bone."""
        path = os.path.join(self.dir, '..', 'rigs', 'standard', 'weights.mixamo.json')
        data = json.load(open(path))['weights']
        best = np.zeros(self.n)
        label = np.full(self.n, -2)
        self.bone_ids = {}
        for bi, (bone, entries) in enumerate(sorted(data.items())):
            name = bone.split(':')[-1]
            self.bone_ids[name] = bi
            for v, w in entries:
                if v < self.n and w > best[v]:
                    best[v], label[v] = w, bi
        arm_bones = {self.bone_ids[n] for n in self.bone_ids if re.search(r'(Arm|Hand)', n) and 'UpLeg' not in n}
        self.labels_full = label
        self.arm_bones = arm_bones
        self.head_bone = self.bone_ids.get('Head')
        out = np.where(np.isin(label, list(arm_bones)), -1, label)
        self.side_of_arm = {}
        for s, name in (('l', 'Left'), ('r', 'Right')):
            ids = {self.bone_ids[n] for n in self.bone_ids if n.startswith(name) and re.search(r'(Arm|Hand)', n)}
            self.side_of_arm[s] = np.flatnonzero(np.isin(label, list(ids)))
        return out

    def target(self, folder, stem):
        key = (folder, stem)
        if key not in self.cache:
            path = os.path.join(self.dir, folder, stem + '.target.gz')
            if not os.path.exists(path):
                path = os.path.join(self.dir, folder, stem)
            rows = [line.split() for line in gzip.open(path + ('' if path.endswith('.gz') else '.target.gz'), 'rt') if line.strip() and not line.startswith('#')]
            a = np.array([[float(x) for x in r[:4]] for r in rows]).reshape(-1, 4)
            self.cache[key] = (a[:, 0].astype(int), 0.1 * np.stack([a[:, 1], -a[:, 3], a[:, 2]], 1))
        return self.cache[key]

    def macro_targets(self, macros):
        info = dict(self.services.TargetService.get_default_macro_info_dict())
        info.update({k: float(v) for k, v in macros.items() if k != 'race'})
        info['race'] = macros['race']
        return self.T.calculate_target_stack_from_macro_info_dict(info)

    def verts(self, macros, details):
        """Positions of every base vertex. `details`: {target stem (full name with decr/incr): weight}."""
        co = self.basis.copy()
        for name, w in self.macro_targets(macros):
            folder, stem = name.rsplit('/', 1)
            idx, d = self.target(folder, stem)
            co[idx] += w * d
        for (folder, stem), w in details.items():
            if w:
                idx, d = self.target(folder, stem)
                co[idx] += w * d
        return co


def detail_weights(spec_values):
    """Expands signed values {param: v} to {(folder, stem): weight}, plus the fixed always-on targets."""
    out = {}
    for name, v in spec_values.items():
        spec = DETAILS[name]
        folder, stem, _rng = spec[0], spec[1], spec[2]
        names = spec[3] if len(spec) > 3 and spec[3] else ('decr', 'incr')
        sides = [''] if not (len(spec) > 4 and spec[4]) else ['l-', 'r-']
        pick = names[1] if v > 0 else names[0]
        for s in sides:
            out[(folder, s + stem + '-' + pick)] = abs(v)
    for stem, (folder, w) in FIXED.items():
        out[(folder, stem)] = w
    return out


# ------------------------------------------------------------------ measuring the base

class BaseMeter:
    def __init__(self, model, target):
        self.model, self.target = model, target
        self.has_depth = bool(target and target.get('hasDepth'))
        self.heights = dict(target['heights']) if target else {}

    def arms(self, V, S, fractions=(0.25, 0.58)):
        """Reach, shoulder-joint offset and the two arm girths of the base (arms cut across perpendicular to their own axis, so the A-pose is fine)."""
        m = self.model
        sh = {s: V[m.groups['joint-%s-shoulder' % s]].mean(0) for s in ('l', 'r')}
        reaches, xj, girths = [], [], []
        for s in ('l', 'r'):
            ids = m.side_of_arm[s]
            pts = V[ids]
            d = np.linalg.norm(pts - sh[s], axis=1)
            tip = pts[int(np.argmax(d))]
            axis = tip - sh[s]
            length = float(np.linalg.norm(axis))
            xj.append(abs(sh[s][0]))
            reaches.append(abs(sh[s][0]) + length)
            inside = np.isin(m.tri, ids).all(1)
            girths.append(M.arm_girths(V, m.tri[inside], sh[s], axis, length, fractions))
        g = np.nanmean(np.array(girths), 0)
        return float(np.mean(reaches)), float(np.mean(xj)), [float(x) / S for x in g], float(sh['l'][2] - V[:m.n, 2].min())

    def measure(self, V, with_arms=True):
        m = self.model
        body = V[:m.n]
        floor, top = float(body[:, 2].min()), float(body[:, 2].max())
        S = top - floor
        out = {'stature_m': S}
        sec = M.Sections(V, m.tri_trunk)
        prof = M.Profile.of_mesh(sec, floor, top, S, levels=220)
        reach, xj, ag, zj = self.arms(V, S) if with_arms else (0.0, 0.0, [np.nan, np.nan], 0.0)
        shoulder = (zj, reach)
        free = M.analyze(prof, self.has_depth, shoulder=shoulder)
        forced = {k: v for k, v in self.heights.items() if k != 'shoulder_z'}
        at = M.analyze(prof, True, shoulder=shoulder, forced=forced) if forced else M.analyze(prof, True, shoulder=shoulder)
        vals = dict(at)
        for k, v in free.items():
            if k.endswith('_z'):
                vals[k] = v
        vals['uarm_g'], vals['farm_g'] = ag
        vals['stature'] = S / 1.7
        out['values'] = {k: float(v) for k, v in vals.items() if not (isinstance(v, float) and math.isnan(v))}
        out['xJoint'] = xj / S
        head = np.flatnonzero(m.labels_full == m.head_bone)
        if len(head):
            hy = body[head, 1]
            front = head[hy < hy.min() + 0.15 * (hy.max() - hy.min())]     # the face side (the character looks toward -y): the chin is its lowest point
            out['headsTall'] = float(S / max(top - body[front, 2].min(), 1e-6))
        else:
            out['headsTall'] = None
        return out


# ------------------------------------------------------------------ the solve

def solve_bounded(J, r, lo, hi, x, damping, scale):
    """min |r + J dx|^2 + damping |scale dx|^2 subject to lo <= x + dx <= hi, by clipping and refitting the free variables."""
    n = len(x)
    free = np.ones(n, bool)
    dx = np.zeros(n)
    A_full = J.T @ J + damping * np.diag(scale ** 2)
    b_full = -J.T @ r
    for _ in range(8):
        idx = np.flatnonzero(free)
        rhs = b_full[idx] - A_full[np.ix_(idx, np.flatnonzero(~free))] @ dx[~free] if (~free).any() else b_full[idx]
        sol = np.linalg.solve(A_full[np.ix_(idx, idx)], rhs)
        dx[idx] = sol
        new = x + dx
        over = (new < lo - 1e-12) | (new > hi + 1e-12)
        if not over[idx].any():
            break
        for i in idx[over[idx]]:
            dx[i] = (lo[i] if new[i] < lo[i] else hi[i]) - x[i]
            free[i] = False
    return np.clip(x + dx, lo, hi) - x


def run_solver(model, meter, target, words, log, budget_s=120):
    """Returns (params, report). params = {'macros': {...}, 'details': {name: value}}."""
    prior = words['prior']
    names = list(MACROS) + list(DETAILS)
    lo = np.array([words['bounds'][n][0] if n in MACROS else DETAILS[n][2][0] for n in names])
    hi = np.array([words['bounds'][n][1] if n in MACROS else DETAILS[n][2][1] for n in names])
    # height: the stature we want, from the words, mapped through a first guess (refined by the stature row)
    x0 = np.array([prior.get(n, 0.0) if n in MACROS else 0.0 for n in names])
    x0[names.index('height')] = float(np.clip((words['stature'] - 1.52) / (1.88 - 1.52), 0, 1))
    sig_prior = np.array([{'weight': 0.15, 'muscle': 0.15, 'proportions': 0.15, 'height': 1.5, 'cupsize': 0.10 if words['strong'].get('cupsize') else 0.25, 'bust-circ': 0.45}.get(n, 0.7) for n in names])
    if words['strong'].get('weight'):
        sig_prior[names.index('weight')] = 0.12
    if words['strong'].get('muscle'):
        sig_prior[names.index('muscle')] = 0.12
    x = np.clip(x0, lo, hi)

    def build(xv):
        macros = {'gender': words['gender'], 'age': 0.5, 'firmness': prior['firmness'], 'race': words['race']}
        macros.update({n: float(xv[i]) for i, n in enumerate(names) if n in MACROS})
        details = {n: float(xv[i]) for i, n in enumerate(names) if n in DETAILS}
        return macros, details

    tv = dict(target['values'])
    tv['stature'] = words['stature'] / 1.7
    # the arm girths of the sculpt need the base's joint offset; computed once from the starting base
    macros, details = build(x)
    V0 = model.verts(macros, detail_weights(details))
    first = meter.measure(V0)
    arms_t = M.sculpt_arms(target, first['xJoint'] * (tv.get('chest_w', 0.16) / max(first['values'].get('chest_w', 0.16), 1e-3))) if target.get('sculpt') else None
    if arms_t and not any(np.isnan(arms_t)) and not target.get('rough'):
        tv['uarm_g'], tv['farm_g'] = arms_t
    rows = [k for k in tv if k in first['values']]
    sig = np.array([sigma_of(k) for k in rows])
    tvec = np.array([tv[k] for k in rows])

    def residual(xv):
        macros, details = build(xv)
        V = model.verts(macros, detail_weights(details))
        got = meter.measure(V)['values']
        b = np.array([got.get(k, tv[k]) for k in rows])
        return np.concatenate([(b - tvec) / sig, (xv - x0) / sig_prior]), b

    t0 = time.time()
    r, b = residual(x)
    cost = float(r @ r)
    cost0 = cost
    steps = np.where(np.array([n in MACROS for n in names]), 0.06, 0.15)

    def jacobian(xv, r0):
        J = np.zeros((len(r0), len(xv)))
        for i in range(len(xv)):
            h = steps[i] if xv[i] + steps[i] <= hi[i] else -steps[i]
            if lo[i] == hi[i]:
                continue
            xp = xv.copy(); xp[i] += h
            J[:, i] = (residual(xp)[0] - r0) / h
        return J
    J = jacobian(x, r)
    log('solver: %d parameters, %d measurements, jacobian in %.1fs, cost %.1f' % (len(names), len(rows), time.time() - t0, cost))
    mu = 0.05
    scale = np.maximum(np.sqrt((J ** 2).sum(0)), 1e-3)
    accepted = 0
    for it in range(14):
        dx = solve_bounded(J, r, lo, hi, x, mu, scale)
        xn = np.clip(x + dx, lo, hi)
        rn, bn = residual(xn)
        cn = float(rn @ rn)
        if cn < cost:
            # Broyden update of the jacobian along the step, then keep going
            real = xn - x
            if real @ real > 1e-12:
                J = J + np.outer((rn - r) - J @ real, real) / (real @ real)
            improvement = cost - cn
            x, r, b, cost = xn, rn, bn, cn
            mu = max(mu / 3, 1e-4)
            accepted += 1
            if improvement < 0.002 * cost0 or time.time() - t0 > budget_s:
                if accepted == 1 and time.time() - t0 < budget_s * 0.5:
                    J = jacobian(x, r)          # one honest jacobian at the new point, then a last round
                    continue
                break
        else:
            mu *= 5
            if mu > 1e3:
                break
        if time.time() - t0 > budget_s:
            break
    log('solver: cost %.1f -> %.1f in %d steps, %.1fs' % (cost0, cost, accepted, time.time() - t0))
    macros, details = build(x)
    final = meter.measure(model.verts(macros, detail_weights(details)))
    # an adult is at least about seven heads tall: a head that the picture asked for bigger than that is brought back
    guard = 0
    while (final.get('headsTall') or 99) < ADULT_HEADS and guard < 8:
        guard += 1
        for n in ('head-vert', 'head-horiz', 'head-depth'):
            i = names.index(n)
            x[i] = max(lo[i], x[i] - 0.15)
        macros, details = build(x)
        final = meter.measure(model.verts(macros, detail_weights(details)))
    if guard:
        log('head scaled back %d times to stay at least %.1f heads tall (now %.2f)' % (guard, ADULT_HEADS, final.get('headsTall') or 0))
    return macros, details, final, tv, cost0, cost


# ------------------------------------------------------------------ applying to the live human

def apply_to_human(services, human, model, macros, details):
    """Puts the macros and the detail targets on the live MPFB human (shape keys, nothing baked) and returns {target name: weight}."""
    base = services.__name__.rsplit('.', 1)[0]
    import importlib
    props = importlib.import_module(base + '.entities.objectproperties').HumanObjectProperties
    for key, value in macros.items():
        if key == 'race':
            for r, v in value.items():
                props.set_value(r, float(v), entity_reference=human)
        else:
            props.set_value(key, float(value), entity_reference=human)
    services.TargetService.reapply_macro_details(human)
    loaded = {}
    for (folder, stem), w in detail_weights(details).items():
        if abs(w) < 0.01:
            continue
        path = os.path.join(model.dir, folder, stem + '.target.gz')
        services.TargetService.load_target(human, path, weight=min(w, 1.0), name=stem)
        key = human.data.shape_keys.key_blocks.get(stem)
        if key is not None:
            key.slider_max = max(key.slider_max, 3.0)
            key.value = float(w)
        loaded[stem] = float(w)
    return loaded


def live_vertices(human):
    """The human's vertices as its shape keys give them right now (Basis plus every key's value times its offset)."""
    keys = human.data.shape_keys.key_blocks
    n = len(keys['Basis'].data)
    basis = np.empty(n * 3)
    keys['Basis'].data.foreach_get('co', basis)
    basis = basis.reshape(-1, 3)
    out = basis.copy()
    for key in keys:
        if key.name == 'Basis' or key.mute or abs(key.value) < 1e-6:
            continue
        arr = np.empty(n * 3)
        key.data.foreach_get('co', arr)
        out += key.value * (arr.reshape(-1, 3) - basis)
    return out


# ------------------------------------------------------------------ the entry point

def fit(services, human, inputs):
    """Fits the body of `human` (a fresh MPFB basemesh) to the design. Never raises: whatever goes wrong, the prior body is applied and the
    returned dict says what was used."""
    started = time.time()
    notes = []

    def log(text):
        print('[body] ' + text, flush=True)
        notes.append(text)
    args = inputs.get('args') or {}
    design = inputs.get('design') or {}
    words = read_words(design, args)
    result = {'targets': {}, 'macros': {}, 'metrics': {}, 'landmarks': {}}
    model = None
    try:
        model = Model(services, human)
    except Exception as error:
        log('model failed: %r' % (error,))
    macros = details = None
    target = None
    used = []
    lift_fraction = 0.0
    try:
        if model is None:
            raise RuntimeError('no model')
        rough = args.get('sculptQuality') == 'rough' or 'guess' in os.path.basename(str(inputs.get('sculpt') or '')).lower()
        target = M.read_target(inputs.get('reference'), inputs.get('sculpt'), log, rough=rough)
        for n in target['notes']:
            log(n)
        if len(target['values']) >= 8:
            meter = BaseMeter(model, target)
            macros, details, final, tv, c0, c1 = run_solver(model, meter, target, words, log, budget_s=float(args.get('fitSeconds', 100)))
            used = target['sources']
            lift_fraction = target.get('lift', 0.0)
            result['metrics'] = report(final, tv, words, c0, c1)
            result['metrics']['headsTall'] = final.get('headsTall')
        else:
            log('too little measured (%d values): prior only' % len(target['values']))
    except Exception as error:
        import traceback
        log('fit failed, using the prior: %r' % (error,))
        log(traceback.format_exc())
        macros = details = None
    if macros is None:
        prior = words['prior']
        macros = {'gender': words['gender'], 'age': 0.5, 'firmness': prior['firmness'], 'race': words['race'], 'weight': prior['weight'], 'muscle': prior['muscle'],
                  'proportions': prior['proportions'], 'cupsize': prior['cupsize'], 'height': float(np.clip((words['stature'] - 1.52) / 0.36, 0, 1))}
        details = {}
    macros['age'] = max(0.5, macros.get('age', 0.5))      # an adult, always
    try:
        result['targets'] = apply_to_human(services, human, model or Model(services, human), macros, details)
    except Exception as error:
        import traceback
        log('applying failed: %r' % (error,)); log(traceback.format_exc())
    result['macros'] = {k: v for k, v in macros.items()}
    try:
        if model is not None and macros is not None:
            expected = model.verts(macros, detail_weights(details))
            live = live_vertices(human)
            err = float(np.abs(live[:model.n] - expected[:model.n]).max()) * 1000
            result['metrics']['modelErrorMm'] = round(err, 2)
            if err > 8:
                log('the live human differs from the fitted model by %.1f mm' % err)
            seen = BaseMeter(model, target or {}).measure(live)
            lm = {k: round(v * seen['values']['stature'] * 1.7, 4) for k, v in seen['values'].items() if k.endswith('_z')}
            result['landmarks'] = {k[:-2]: {'z': v} for k, v in lm.items()}
            result['metrics']['statureBase'] = round(seen['stature_m'], 3)
    except Exception as error:
        log('verification skipped: %r' % (error,))
    result['metrics'].update({'used': used or ['words'], 'words': words['notes'], 'statureMeters': words['stature'], 'liftFraction': lift_fraction, 'notes': (target or {}).get('notes', []), 'seconds': round(time.time() - started, 1), 'log': notes[-12:]})
    return result


def report(final, tv, words, c0, c1):
    """Target vs fitted base for every measurement, in centimetres at the character's height."""
    cm = words['stature'] * 100
    rows = {}
    for key, want in sorted(tv.items()):
        got = final['values'].get(key)
        if got is None:
            continue
        if key == 'stature':
            rows[key] = {'target': round(want * 170, 1), 'base': round(got * 170, 1), 'unit': 'cm'}
        else:
            rows[key] = {'target': round(want * cm, 1), 'base': round(got * cm, 1), 'unit': 'cm'}
    err = [abs(r['target'] - r['base']) for k, r in rows.items() if k != 'stature']
    return {'rows': rows, 'meanAbsErrorCm': round(float(np.mean(err)), 2) if err else None, 'costStart': round(c0, 1), 'costEnd': round(c1, 1)}
