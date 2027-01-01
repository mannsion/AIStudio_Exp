"""Face fit of the parametric base (contract: tools/base/build.py calls face.fit(services, human, inputs) after body.fit).
It chooses the base's face targets: a style prior that is a good head by itself, then the portrait's landmarks pull the head toward the character's own face.
It only adds weights to shape keys of `human`; nothing is baked here."""
import math
import os
import time

import numpy as np

try:
    from . import face_fit as F
except ImportError:
    import face_fit as F
try:
    from . import face_geo as G
except ImportError:
    import face_geo as G
try:
    from . import face_marks as M
except ImportError:
    import face_marks as M
try:
    from . import face_prior as PR
except ImportError:
    import face_prior as PR
try:
    from . import face_shapes as SH
except ImportError:
    import face_shapes as SH


def style_of(design):
    s = ((design or {}).get('style') or 'anime').lower()
    for name in ('anime', 'stylized', 'stylised', 'realistic'):
        if name in s:
            return 'stylized' if name == 'stylised' else name
    return 'anime' if any(w in s for w in ('manga', 'cartoon', 'cel', 'chibi', 'toon')) else 'stylized'


def name_key(v):
    return v.name


def apply(services, human, V, w, model_basis, log=print):
    """Put the weights on the head's shape keys (adding to any value a key already has). Returns {key name: value}."""
    kb = human.data.shape_keys.key_blocks
    out = {}
    for v, weight in zip(V, w):
        if abs(weight) < 1e-3:
            continue
        if v.delta is not None:
            if name_key(v) not in kb:
                key = human.shape_key_add(name=name_key(v), from_mix=False)
                co = (model_basis + v.delta).astype(np.float32).ravel()
                key.data.foreach_set('co', co)
                kb = human.data.shape_keys.key_blocks
            kb[name_key(v)].slider_min, kb[name_key(v)].slider_max = -1.0, 3.0
            kb[name_key(v)].value = weight
            out[name_key(v)] = float(weight)
            continue
        for cat, name in v.files:
            path = f'{F.TARGETS}/{cat}/{name}.target.gz'
            if not os.path.exists(path):
                continue
            if name not in kb:
                services.TargetService.load_target(human, path, weight=0.0, name=name)
                kb = human.data.shape_keys.key_blocks
            k = kb[name]
            k.slider_min = min(k.slider_min, -1.0)
            k.slider_max = max(k.slider_max, 3.0)  # before the value: a value past the slider's end is clamped
            k.value = k.value + weight
            out[name] = float(k.value)
    return out


class LazyShapes(dict):
    """face.fit's `shapes`: the corrected ARKit deltas, computed when build.py first reads them (the head is baked and standing by then, the authored shapes are loaded).
    The authored deltas are read from the target files and scaled by the standing scale; after the first read it looks empty so that base.json does not carry them."""

    def __init__(self, human, info):
        super().__init__()
        self._human, self._info, self._state = human, info, 0

    def _fill(self):
        if self._state:
            return
        self._state = 1
        try:
            human = self._human
            model = G.Model(human, only_basis=True)
            n = model.n
            z = model.basis[model.group_ids['body'], 2]
            scale = float(np.ptp(z)) / max(float(self._info.get('height_fit') or np.ptp(z)), 1e-9)
            authored = {}
            for fn in sorted(os.listdir(f'{F.TARGETS}/faceunits')):
                name = fn[:-len('.target.gz')]
                authored[name] = F.read_delta('faceunits', name, n) * scale
            super().update(SH.shapes(human, authored, self._info))
        except Exception as error:
            import traceback
            print('face shapes failed, the authored ones stay:\n' + traceback.format_exc())

    def items(self):
        self._fill()
        if self._state == 1:
            self._state = 2
            return list(super().items())
        return []

    def __len__(self):
        self._fill()
        return super().__len__()


def shapes(human, deltas, info=None, log=print):
    """Explicit hook: corrected ARKit deltas for `deltas` (the authored ones over every base vertex, in the frame of `human`, which is baked and standing), by face.fit's `info`."""
    return SH.shapes(human, deltas, info, log)


def _fit(services, human, inputs):
    log = inputs.get('log') or print
    started = time.time()
    design = inputs.get('design') or {}
    args = inputs.get('args') or {}
    style = style_of(design)
    result = {'targets': {}, 'macros': {}, 'metrics': {'style': style}, 'landmarks': {}}
    model = G.Model(human)
    n = model.n
    prior, safe = PR.prior_for(style, ' '.join(str(design.get(k) or '') for k in ('subject', 'summary')), args)
    P_start = model.position()
    lm0, info0 = G.find_landmarks(model, P_start)
    V = F.variables(prior, safe, F.fields(P_start, info0))
    jac = F.jacobian(V, n)
    x0 = np.array([v.prior for v in V], float)
    P0 = model.position() + sum((x0[k] * jac[k] for k in range(len(V))), np.zeros((n, 3)))
    w = x0.copy()
    marks = None if args.get('noPortrait') else M.read_marks(inputs, log)
    if marks is not None:
        try:
            wf, info, P = F.solve(model, V, jac, P0, marks, M.build, lam=float(args.get('faceRidge', 25.0)), log=log)
            if info['rms_mm'][-1] < info['rms_mm'][0]:
                w = wf
                result['metrics'].update({'fit': 'portrait', 'rms_mm': info['rms_mm'], 'scale_px_per_m': info['scale_px_per_m'], 'pairs': info['pairs']})
                result['_rows'] = info['rows']
                result['_T'] = info['T']
                result['_pts'] = info['pts']
            else:
                result['metrics']['fit'] = 'prior (the solve did not improve)'
                result['metrics']['rms_mm'] = info['rms_mm']
        except Exception as error:
            log(f'face fit: portrait solve failed, using the prior: {error}')
            result['metrics']['fit'] = f'prior ({error})'
    else:
        result['metrics']['fit'] = 'prior (no portrait landmarks)'
    result['targets'] = apply(services, human, V, w, model.basis, log)
    P_final = P_start + sum(((w[k] * jac[k]) for k in range(len(V))), np.zeros((n, 3)))
    try:
        result['scales'] = SH.measure(model, P_start, P_final)
    except Exception as error:
        log(f'face fit: could not measure the fitted face: {error}')
        result['scales'] = {}
    result['height_fit'] = float(np.ptp(P_final[model.group_ids['body'], 2]))
    result['shapes'] = LazyShapes(human, result)
    result['metrics']['predicted_top_z'] = float((P_start + sum(((w[k]) * jac[k] for k in range(len(V))), np.zeros((n, 3))))[:, 2].max())
    result['metrics']['seconds'] = round(time.time() - started, 1)
    return result


def _restore(human, before):
    if human.data.shape_keys:
        for key in list(human.data.shape_keys.key_blocks):
            if key.name == 'Basis':
                continue
            if key.name not in before:
                human.shape_key_remove(key)
            else:
                key.value = before[key.name]


def fit(services, human, inputs):
    """The face of the base: the style's prior, then the portrait's landmarks on top. Never fails: a portrait that cannot be read or a solve that goes wrong leaves the prior,
    and when even that cannot be applied the head stays as the body fit left it (the shape keys this tried are taken back)."""
    import traceback
    log = inputs.get('log') or print
    before = {k.name: k.value for k in human.data.shape_keys.key_blocks} if human.data.shape_keys else {}
    try:
        return _fit(services, human, inputs)
    except Exception:
        log('face fit failed, trying the prior alone:\n' + traceback.format_exc())
    _restore(human, before)
    try:
        return _fit(services, human, {**inputs, 'args': {**(inputs.get('args') or {}), 'noPortrait': True}})
    except Exception:
        log('the prior failed too, the head is left as it was:\n' + traceback.format_exc())
    _restore(human, before)
    return {'targets': {}, 'macros': {}, 'metrics': {'style': style_of(inputs.get('design')), 'fit': 'none (failed)'}, 'landmarks': {}}
