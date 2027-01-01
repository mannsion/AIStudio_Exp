"""Tool `base`, the Blender script: the character's own parametric base (MPFB) fitted to the design and its pictures, assembled into mesh.glb + base.json.
Order: the human with its defaults, body.fit, face.fit (each with a built-in fallback), the adult floor, the shape baked and stood on the ground, the Mixamo rig with its authored weights, the 52 ARKit shapes,
visemes and blink, eyes / teeth / tongue bound to the head, landmarks, helper geometry deleted, weights cleaned, underwear, the file."""
import contextlib
import importlib
import json
import os
import sys
import time
import traceback

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from base import assemble, glb
from base.viseme_recipes import NAMES as VISEME_NAMES

VERSION = 1
job = json.load(open(sys.argv[sys.argv.index('--') + 1]))
IN, OUT, ARGS = job['in'], job['out'], job.get('args') or {}
seconds = {}
notes = []
started = time.monotonic()


def say(stage, value, maximum):
    print('@@' + json.dumps({'stage': stage, 'value': value, 'max': maximum}), flush=True)


def log(line):
    notes.append(line)
    print(line, flush=True)


@contextlib.contextmanager
def phase(name, step, steps=9):
    say(name, step, steps)
    began = time.monotonic()
    yield
    seconds[name] = round(time.monotonic() - began, 2)


def read_json(path):
    try:
        return json.load(open(path)) if os.path.exists(path) else None
    except (OSError, ValueError):
        return None


def read_inputs():
    """Everything the job brought, any of it possibly missing."""
    here = lambda name: f'{IN}/{name}' if os.path.exists(f'{IN}/{name}') else None
    design = read_json(f'{IN}/design.json') or {}
    for key in ('style', 'subject', 'body', 'summary'):
        if ARGS.get(key) and not design.get(key):
            design[key] = ARGS[key]
    return {'dir': IN, 'reference': here('reference.png'), 'portrait': here('portrait.png'), 'portraitBox': read_json(f'{IN}/portrait.json'), 'sculpt': here('sculpt.glb'), 'design': design, 'args': ARGS}


inputs = read_inputs()
services = assemble.boot()
sex = assemble.sex_of(inputs['design'], ARGS)
default = assemble.FEMALE if sex == 'female' else assemble.MALE
default_targets = (assemble.FEMALE_TARGETS if sex == 'female' else assemble.MALE_TARGETS) + assemble.ALWAYS
inputs['sex'] = sex
log(f'The design says: {sex}; style {inputs["design"].get("style")!r}')


def fit_step(module, human):
    """One of the fitting modules (BODY's, FACE's), or None when it is not there, fails, or leaves the human unusable; a failed fit's shape keys are taken back."""
    try:
        fitter = importlib.import_module(f'base.{module}')
    except ImportError as error:
        log(f'base.{module} is not there yet ({error}); built-in defaults')
        return None
    before = assemble.keys_of(human)
    try:
        answer = fitter.fit(services, human, inputs)
        return answer if isinstance(answer, dict) else {}
    except Exception:
        log(f'base.{module}.fit failed, left as it was:\n' + traceback.format_exc())
        if human.data.shape_keys:
            for key in list(human.data.shape_keys.key_blocks):
                if key.name == 'Basis' or key.name.startswith('$'):
                    continue
                if key.name not in before:
                    human.shape_key_remove(key)
                else:
                    key.value = before[key.name]
        return None


def make_human(use_body_fit):
    """The human with its sliders: body.fit's when it works, the defaults otherwise; then face.fit's."""
    human = assemble.new_human(services, default['macros'])
    fits = {'body': None, 'face': None}
    if use_body_fit:
        fits['body'] = fit_step('body', human)
        if fits['body'] is None and human.data.shape_keys is not None and len(assemble.keys_of(human)) > 0:
            # a body fit that left half its work is worse than none: start again with the defaults
            bpy.data.objects.remove(human, do_unlink=True)
            human = assemble.new_human(services, default['macros'])
    if fits['body'] is None:
        loaded, missing = assemble.load_targets(services, human, default_targets)
        fits['body'] = {'targets': loaded, 'macros': default['macros'], 'metrics': {'source': 'built-in defaults', 'missing': missing}, 'landmarks': {}}
        fits['bodyFallback'] = True
    else:
        # the product's own touches on whatever the fit chose: the nipples' relief is out
        assemble.load_targets(services, human, [t for t in assemble.ALWAYS if assemble.keys_of(human).get(t[1], 0) < t[2]])
    fits['face'] = fit_step('face', human)
    return human, fits


with phase('Fitting the body and face', 1):
    human, fits = make_human(True)
    assemble.enforce_adult(services, human, log)
    parameters = {'macros': assemble.macros_of(human), 'targets': assemble.keys_of(human)}
    assemble.bake(services, human)
    groups = {'body': assemble.group_members(human, 'body')}
    base_height = assemble.body_height(assemble.coords(human), groups['body'])
    ratio = assemble.head_ratio(assemble.coords(human), groups['body'])
    if ratio < 6.8 and not fits.get('bodyFallback'):
        log(f'The fitted body is only {ratio:.1f} heads tall: the default body is used instead')
        bpy.data.objects.remove(human, do_unlink=True)
        human, fits = make_human(False)
        assemble.enforce_adult(services, human, log)
        parameters = {'macros': assemble.macros_of(human), 'targets': assemble.keys_of(human)}
        assemble.bake(services, human)
        groups = {'body': assemble.group_members(human, 'body')}
    target_height = ARGS.get('height') or (default['height'] if fits.get('bodyFallback') else None)
    top = assemble.stand(human, groups['body'], target_height)

with phase('Rig and face shapes', 2):
    for name in ('helper-l-eye', 'helper-r-eye', 'helper-lower-teeth', 'helper-upper-teeth', 'helper-tongue', 'helper-l-eyelashes-1', 'helper-l-eyelashes-2', 'helper-r-eyelashes-1', 'helper-r-eyelashes-2', 'lips', 'ears', 'nippleTip', 'nipple', 'fingernails', 'toenails'):
        groups[name] = assemble.group_members(human, name)
    for name in [g.name for g in human.vertex_groups if g.name.startswith('joint-')]:
        groups[name] = assemble.group_members(human, name)
    rig = assemble.add_rig(services, human)
    bone_names = [bone.name for bone in rig.data.bones]
    deltas = assemble.add_face_units(services, human, log)
    # the face worker's own corrected shapes, when it hands them over
    corrected = (fits.get('face') or {}).get('shapes')
    if isinstance(corrected, dict):
        for name, delta in corrected.items():
            if name in deltas and np.asarray(delta).shape == deltas[name].shape:
                deltas[name] = np.asarray(delta, dtype=np.float64)
        log(f'Face shapes handed over by face.fit: {len(corrected)}')
    deltas.update(assemble.compose_visemes(deltas))
    shape_names = [*assemble.ARKIT, *VISEME_NAMES]
    base_points = assemble.coords(human, 'Basis')

with phase('Eyes, teeth, tongue', 3):
    parts = {}
    bindings = {}
    for name, path in (('Eyes', f'{assemble.FACE_ASSETS}/eyes/high-poly/high-poly.mhclo'), ('Teeth', f'{assemble.FACE_ASSETS}/teeth/teeth_base/teeth_base.mhclo'), ('Tongue', f'{assemble.FACE_ASSETS}/tongue/tongue01/tongue01.mhclo')):
        obj, binding = assemble.place_asset(human, rig, path, name, base_points)
        # each shape moves the asset by what the base's vertices it is bound to do
        asset_deltas = {key: binding.fit(base_points + deltas[key]) - binding.fit(base_points) for key in shape_names}
        assemble.write_keys(obj, asset_deltas, shape_names)
        parts[name], bindings[name] = obj, binding
    assemble.eye_materials(parts['Eyes'], assemble.flat_material('Eye', (0.9, 0.9, 0.9, 1), 0.2, f'{assemble.FACE_ASSETS}/eyes/materials/brown_eye.png'), assemble.glass_material('Cornea'))
    assemble.set_material(parts['Teeth'], assemble.flat_material('Teeth', (0.93, 0.91, 0.86, 1), 0.35, f'{assemble.FACE_ASSETS}/teeth/teeth_base/teeth.png'))
    assemble.set_material(parts['Tongue'], assemble.flat_material('Tongue', (0.72, 0.32, 0.34, 1), 0.5, f'{assemble.FACE_ASSETS}/tongue/tongue01/tongue01_diffuse.png'))

with phase('Landmarks and the skin', 4):
    marks = assemble.landmarks(human, base_points, groups)
    body_ids = groups['body']
    # the shapes for the skin: nothing but the skin's own vertices, in the order they keep
    skin_deltas = {name: deltas[name][body_ids] for name in shape_names}
    for name in ('Eyes', 'Teeth', 'Tongue'):
        parts[name].parent = rig
    mapping, loose = assemble.delete_helpers(human, body_ids)
    assemble.write_keys(human, skin_deltas, shape_names)
    skin = assemble.flat_material('Skin', (0.93, 0.76, 0.68, 1), 0.5)
    assemble.set_material(human, skin)
    for polygon in human.data.polygons:
        polygon.use_smooth = True
    human.data.name = 'Body'
    # landmarks carry the nearest skin vertex too
    points = assemble.coords(human)
    from mathutils.kdtree import KDTree
    tree = KDTree(len(points))
    for i, p in enumerate(points):
        tree.insert(p, i)
    tree.balance()
    landmarks = {}
    for name, value in marks.items():
        if value and isinstance(value[0], list):
            landmarks[name] = {'positions': value, 'vertices': [tree.find(p)[1] for p in value]}
        else:
            landmarks[name] = {'position': value, 'vertex': tree.find(value)[1]}
    for fit in (fits.get('body'), fits.get('face')):
        for name, value in ((fit or {}).get('landmarks') or {}).items():
            landmarks.setdefault(name, value)

with phase('Weights', 5):
    over = assemble.clean_weights(human, bone_names)
    for name in ('Eyes', 'Teeth', 'Tongue'):
        assemble.clean_weights(parts[name], bone_names)
    log(f'Skin weights: {over} vertices had more than 4 influences, trimmed')

underwear_info = {}
with phase('Underwear', 6):
    try:
        from base import underwear
        pieces, underwear_info = underwear.build(human, rig, bone_names, sex, inputs, log, marks=marks)
    except ImportError as error:
        pieces = []
        log(f'No underwear yet: {error}')
    except Exception:
        pieces = []
        log('Underwear failed:\n' + traceback.format_exc())

with phase('Writing the file', 7):
    objects = [human, parts['Eyes'], parts['Teeth'], parts['Tongue'], *pieces]
    for obj in objects:
        obj.parent = rig
    glb.write(f'{OUT}/mesh.glb', objects, rig)
    final = assemble.coords(human)
    height = float(final[:, 2].max() - final[:, 2].min())
    info = glb.inspect(f'{OUT}/mesh.glb')
    base = {'version': VERSION, 'sex': sex, 'style': inputs['design'].get('style'), 'height': round(height, 4), 'parameters': {**parameters, 'fits': {k: v for k, v in fits.items() if k in ('body', 'face')}}, 'landmarks': landmarks, 'underwear': underwear_info}
    glb.patch_extras(f'{OUT}/mesh.glb', {'aistudio': {'base': {key: base[key] for key in ('version', 'sex', 'style', 'height', 'parameters', 'landmarks', 'underwear')}}})

seconds['total'] = round(time.monotonic() - started, 2)
summary = {'sex': sex, 'height': base['height'], 'meshes': {name: {k: v for k, v in item.items() if k != 'morphNames'} for name, item in info['meshes'].items()}, 'joints': len(info['joints']), 'bytes': info['bytes'], 'morphs': len(shape_names), 'bodyFit': not fits.get('bodyFallback'), 'faceFit': fits.get('face') is not None, 'notes': notes[-12:]}
with open(f'{OUT}/base.json', 'w') as file:
    json.dump({**base, 'summary': summary, 'seconds': seconds, 'notes': notes, 'glb': {k: v for k, v in info.items() if k != 'meshes'}, 'meshes': info['meshes']}, file, indent=1, default=lambda value: value.tolist() if hasattr(value, 'tolist') else str(value))
print('WROTE', json.dumps(summary)[:600], flush=True)
