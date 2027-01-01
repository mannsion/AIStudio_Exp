"""Blender script: the corrected face shapes of tools/base/face_shapes.py on a fitted head must close, turn and open cleanly.
  blender -b --factory-startup -P face_shapes_check.py -- [anime|stylized|realistic] [portrait_marks.json]
Needs MPFB at /opt/mpfb (the blender engine image). Exits 1 when a check fails."""
import importlib
import json
import os
import sys

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for path in (os.path.join(HERE, '..', 'tools', 'base'), '/engine/tools/base'):
    if os.path.isdir(path):
        sys.path.insert(0, path)
import face
import face_fit as F
import face_geo as G
import face_shapes as SH

args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
style = args[0] if args else 'anime'
marks = args[1] if len(args) > 1 else None

bpy.ops.wm.read_factory_settings(use_empty=True)
repo = bpy.context.preferences.extensions.repos.new(name='MPFB', module='aistudio_mpfb', custom_directory='/opt/mpfb', source='USER')
repo.enabled = True
bpy.ops.preferences.addon_enable(module='bl_ext.aistudio_mpfb.mpfb')
services = importlib.import_module('bl_ext.aistudio_mpfb.mpfb.services')
macros = services.TargetService.get_default_macro_info_dict()
macros.update({'gender': 0.0, 'age': 0.5, 'muscle': 0.4, 'weight': 0.34, 'proportions': 1.0, 'height': 0.62, 'cupsize': 0.95, 'firmness': 0.8, 'race': {'asian': 0.5, 'caucasian': 0.5, 'african': 0.0}})
human = services.HumanService.create_human(macro_detail_dict=macros)
folder = '/tmp/face-shapes-check'
os.makedirs(folder, exist_ok=True)
if marks:
    import shutil
    shutil.copy(marks, f'{folder}/portrait_marks.json')
result = face.fit(services, human, {'dir': folder, 'design': {'style': style}, 'args': {} if marks else {'noPortrait': True}})
print('fit', result['metrics'])
services.TargetService.bake_targets(human)
model = G.Model(human, only_basis=True)
P = model.basis
n = model.n
shapes = dict(result['shapes'].items())
failures = []
if len(shapes) != 52:
    failures.append(f'{len(shapes)} shapes instead of 52')


REST = {side: G.Opening(model, P, side) for side in ('l', 'r')}


def opening_height(Pd, side):
    op = G.Opening(model, Pd, side)
    ok = np.isfinite(op.up) & np.isfinite(op.lo)
    psi = op.psi[ok]
    height = (op.up - op.lo)[ok]
    a, b = REST[side].psi_in, REST[side].psi_out  # the window is the resting eye's: from a fifth of the way from the inner corner to 90% of the way to the outer
    lo, hi = sorted((a + 0.2 * (b - a), a + 0.9 * (b - a)))
    inner = (psi >= lo) & (psi <= hi)
    return float(height[inner].max()) if inner.any() else 0.0, float(height.max())


for side, tag in (('l', 'Left'), ('r', 'Right')):
    rest_central, rest_max = opening_height(P, side)
    closed_central, _ = opening_height(P + shapes['eyeBlink' + tag], side)
    if os.environ.get('FACE_DEBUG'):
        op2 = G.Opening(model, P + shapes['eyeBlink' + tag], side)
        print(tag, 'in', op2.psi_in, 'out', op2.psi_out, [(round(float(p), 0), round(float(u - l), 1)) for p, u, l in zip(op2.psi[::6], op2.up[::6], op2.lo[::6]) if np.isfinite(u) and np.isfinite(l)])
    print(f'blink {tag}: opening {rest_max:.1f} deg at rest, at most {closed_central:.2f} deg between 20% and 90% of the eye when closed')
    if closed_central > 1.2:
        failures.append(f'eyeBlink{tag} leaves {closed_central:.2f} degrees open')
    # lids slide over the ball: their radius from the eye's centre does not change
    eye = SH.Eye(model, P, side)
    d = shapes['eyeBlink' + tag]
    moved = (np.abs(d).sum(1) > 1e-9) & ~eye.ball
    r1 = np.linalg.norm(P[moved] + d[moved] - eye.E, axis=1)
    if np.abs(r1 - eye.r[moved]).max() > 1e-6:
        failures.append(f'eyeBlink{tag} changes the lids radius by {np.abs(r1 - eye.r[moved]).max():.2e}')
    for name in ('eyeLookUp', 'eyeLookDown', 'eyeLookIn', 'eyeLookOut'):
        dd = shapes[name + tag]
        ball = eye.ball
        r2 = np.linalg.norm(P[ball] + dd[ball] - eye.E, axis=1)
        if np.abs(r2 - np.linalg.norm(P[ball] - eye.E, axis=1)).max() > 1e-6:
            failures.append(f'{name}{tag}: the ball is not turned rigidly')

# no shape folds the head's faces over or crushes its edges
ez = G.eye_center(model, P, 'l')[2]
region = model.body & (P[:, 2] > ez - 0.13) & (np.abs(P[:, 0]) < 0.1) & (P[:, 2] < ez + 0.13)
tris = []
for p in model.skin_polys:
    if all(region[i] for i in p):
        tris.append((p[0], p[1], p[2]))
        if len(p) == 4:
            tris.append((p[0], p[2], p[3]))
tris = np.array(tris)


def normals(Q):
    a, b, c = Q[tris[:, 0]], Q[tris[:, 1]], Q[tris[:, 2]]
    v = np.cross(b - a, c - a)
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)


N0 = normals(P)
for name, d in sorted(shapes.items()):
    if name in ('mouthClose', 'tongueOut'):
        continue  # only meaningful with jawOpen / leaves the head on purpose
    folded = int(((normals(P + d) * N0).sum(1) < -0.2).sum())
    if folded > 12:
        failures.append(f'{name}: {folded} faces fold over')
print('shapes checked:', len(shapes), 'failures:', failures)
if failures:
    sys.exit(1)
