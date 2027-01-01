"""Edits a finished character's mesh and paint without regenerating it (the `edit` tool): named ops and an optional script, run on the face step's mesh.glb as plain glTF buffers
(character_edit_lib.py), verified against the file they came from, then drawn before and after in Blender (edit_render.py) so whoever asked can see what changed.

In: mesh.glb. Args: ops [{op, ...}], script (Python run with `pb` after the ops), heightM (the character's real height, for millimetres; 1.72), render (false skips the picture), samples, note.
Out: mesh.glb, compare.jpg (before | after, framed on what changed), report.json."""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from character_edit_lib import Character, EditError, Editor, Landmarks, compare, run_script, smoothstep

MAX_OPS = 12
MAX_SCRIPT = 20000


def views_for(ed, ch, extra=()):
    """Where to look: front and one side, framed on what the edit moved; a repaint looks at the part that was painted."""
    H = ch.H
    lm = Landmarks(ch)
    views = []
    if ed.changed_boxes:
        lo = np.min([b[0] for b in ed.changed_boxes], axis=0)
        hi = np.max([b[1] for b in ed.changed_boxes], axis=0)
        centre, size = (lo + hi) / 2, hi - lo
        if size[1] > 0.55 * H:
            centre = np.array([lm.cx, (ch.ground + lm.top_y) / 2, centre[2]])
            views += [{'azimuth': 0, 'centre': centre.tolist(), 'scale': 1.12 * (lm.top_y - ch.ground)}, {'azimuth': 90, 'centre': centre.tolist(), 'scale': 1.12 * (lm.top_y - ch.ground)}]
        else:
            side = 90 if centre[0] >= lm.cx - 0.01 * H else 270
            front = max(size[0], size[1], 0.12 * H) * 2.3
            profile = max(size[2], size[1], 0.12 * H) * 2.3
            views += [{'azimuth': 0, 'centre': centre.tolist(), 'scale': float(min(front, 1.2 * H))}, {'azimuth': side, 'centre': centre.tolist(), 'scale': float(min(profile, 1.2 * H))}]
    for region in ed.recolored:
        head = lm.head_centre
        if region == 'skin':
            full = np.array([lm.cx, (ch.ground + lm.top_y) / 2, head[2]])
            views += [{'azimuth': 0, 'centre': full.tolist(), 'scale': 1.12 * (lm.top_y - ch.ground)}, {'azimuth': 0, 'centre': head.tolist(), 'scale': float(2.3 * lm.head_axes[1])}]
        elif region == 'iris':
            eyes = np.mean([ch.parts[n].pos.mean(0) for n in ch.parts if n.startswith('iris')], axis=0)
            views.append({'azimuth': 0, 'centre': eyes.tolist(), 'scale': float(0.11 * H)})
            views.append({'azimuth': 0, 'centre': head.tolist(), 'scale': float(2.3 * lm.head_axes[1])})
        elif region in ('lips', 'brows'):
            views.append({'azimuth': 0, 'centre': (head + np.array([0, -0.2 * lm.head_axes[1], 0])).tolist(), 'scale': float(1.5 * lm.head_axes[1])})
        elif region == 'underwear':
            torso = np.array([lm.cx, (lm.crotch_y + lm.spine2[1]) / 2 + 0.03 * H, 0.0])
            views += [{'azimuth': 0, 'centre': torso.tolist(), 'scale': 0.45 * H}, {'azimuth': 180, 'centre': torso.tolist(), 'scale': 0.45 * H}]
    if not views:
        views = [{'azimuth': 0, 'centre': [lm.cx, (ch.ground + lm.top_y) / 2, 0.0], 'scale': 1.12 * (lm.top_y - ch.ground)}]
    seen, out = set(), []
    for v in views:
        key = (v['azimuth'], round(v['scale'], 3), tuple(round(c, 3) for c in v['centre']))
        if key not in seen:
            seen.add(key)
            out.append(v)
    return out[:2] + list(extra)


def lay_out(files, labels, target, cell=512):
    """Rows of (before, after) pairs as one JPEG no wider than two cells."""
    from PIL import Image, ImageDraw
    rows = len(files) // 2
    sheet = Image.new('RGB', (2 * cell, rows * cell), (40, 40, 44))
    draw = ImageDraw.Draw(sheet)
    for index, path in enumerate(files):
        with Image.open(path) as picture:
            x, y = (index % 2) * cell, (index // 2) * cell
            sheet.paste(picture.convert('RGB').resize((cell, cell), Image.LANCZOS), (x, y))
            text = labels[index]
            draw.rectangle((x, y, x + 8 * len(text) + 14, y + 20), fill=(24, 24, 28))
            draw.text((x + 6, y + 4), text, fill=(255, 255, 255))
    sheet.save(target, quality=90)


def run(a, IN, OUT, log, blender_render=None):
    """The whole tool: returns (files, metrics). `blender_render(payload)` runs edit_render.py in Blender."""
    started = time.perf_counter()
    marks = {}
    ops = a.get('ops') or []
    script = a.get('script')
    if not isinstance(ops, list):
        raise EditError('`ops` is a list of {op, ...} objects.')
    if not ops and not script:
        raise EditError('Nothing to do: give `ops` and/or a `script`.')
    if len(ops) > MAX_OPS:
        raise EditError(f'At most {MAX_OPS} ops in one call.')
    if script is not None and (not isinstance(script, str) or len(script) > MAX_SCRIPT):
        raise EditError(f'`script` is Python text of at most {MAX_SCRIPT} characters.')
    source = f"{IN}/{a.get('mesh', 'mesh.glb')}"
    if not os.path.exists(source):
        raise EditError('The input mesh.glb is missing.')
    mark = time.perf_counter()
    ch = Character(source, float(a.get('heightM', 1.72)))
    ed = Editor(ch, log)
    marks['load'] = time.perf_counter() - mark
    mark = time.perf_counter()
    for index, spec in enumerate(ops):
        try:
            ed.run(spec)
        except EditError as error:
            raise EditError(f"ops[{index}] ({spec.get('op') if isinstance(spec, dict) else spec}): {error}")
    if script:
        run_script(ed, script)
    marks['edit'] = time.perf_counter() - mark
    mark = time.perf_counter()
    for index, data in ed.paint.encode().items():
        ch.glb.write_image(index, data)
    marks['paint'] = time.perf_counter() - mark
    mark = time.perf_counter()
    out_mesh = f'{OUT}/mesh.glb'
    ch.write(out_mesh)
    marks['save'] = time.perf_counter() - mark
    mark = time.perf_counter()
    original = Character(source, ch.height_m)
    checks, errors, warnings, edited = compare(source, out_mesh, original)
    marks['verify'] = time.perf_counter() - mark
    if errors:
        os.remove(out_mesh)
        raise EditError('The edit was refused and nothing was saved: ' + ' '.join(errors))
    files = {'mesh': 'mesh.glb'}
    if a.get('render', True) is not False and blender_render:
        mark = time.perf_counter()
        views = views_for(ed, edited, a.get('checkViews') or [])
        os.makedirs(f'{OUT}/_pair', exist_ok=True)
        blender_render({'before': source, 'after': out_mesh, 'out': f'{OUT}/_pair', 'views': views, 'size': 512, 'samples': int(a.get('samples', 24))})
        pictures, labels = [], []
        for index in range(len(views)):
            pictures += [f'{OUT}/_pair/before{index}.jpg', f'{OUT}/_pair/after{index}.jpg']
            labels += ['before', 'after']
        lay_out(pictures, labels, f'{OUT}/compare.jpg')
        import shutil
        shutil.rmtree(f'{OUT}/_pair')
        files['compare'] = 'compare.jpg'
        marks['render'] = time.perf_counter() - mark
    marks['total'] = time.perf_counter() - started
    metrics = {'ops': ed.reports, 'checks': checks, 'warnings': warnings, 'seconds': {k: round(v, 2) for k, v in marks.items()}, **({'note': a['note']} if a.get('note') else {}),
               'millimetresAt': ch.height_m}
    with open(f'{OUT}/report.json', 'w') as file:
        json.dump(metrics, file, indent=1)
    files['report'] = 'report.json'
    return files, metrics
