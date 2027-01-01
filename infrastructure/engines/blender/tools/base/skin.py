"""Tool `skin`: the textures and materials of an assembled base character, in the base's own UV0 (see skin_paint.py, skin_eyes.py, skin_portrait.py).
In: mesh.glb, reference.png (the body picture), portrait.png + portrait.json, eye_left.png / eye_right.png (+ eyes.json), design.json, args.json.
Out: mesh.glb (the same file with textures and plain glTF PBR materials), albedo.png, skin.json. It never fails: whatever is missing falls back to the next best thing."""
import io
import json
import os
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import skin_geo as geo
import skin_paint as paint
import skin_portrait as por
import skin_eyes as eyes
from character_edit_lib import Glb

DEFAULT_TONE = {'anime': (0.93, 0.78, 0.69), 'stylized': (0.90, 0.72, 0.62), 'realistic': (0.86, 0.66, 0.55)}  # sRGB


def find(folder, *names):
    for n in names:
        p = os.path.join(folder, n)
        if os.path.isfile(p):
            return p
    return None


def read_rgb(path):
    if not path:
        return None
    try:
        im = Image.open(path)
        if im.mode in ('RGBA', 'LA'):
            bg = Image.new('RGB', im.size, (255, 255, 255))
            bg.paste(im, mask=im.split()[-1])
            im = bg
        return np.asarray(im.convert('RGB'))
    except Exception:
        return None


def jpeg(array_srgb, quality=95):
    out = io.BytesIO()
    Image.fromarray(array_srgb).save(out, 'JPEG', quality=quality, subsampling=0, optimize=True)
    return out.getvalue()


def png(array):
    out = io.BytesIO()
    Image.fromarray(array).save(out, 'PNG', compress_level=3)
    return out.getvalue()


def srgb8(linear):
    return (np.clip(por.to_srgb(linear), 0, 1) * 255 + 0.5).astype(np.uint8)


class Materials:
    """The file's materials, textures and images, rebuilt: only what this tool makes."""

    def __init__(self, glb):
        self.glb = glb
        g = glb.g
        g['materials'], g['textures'], g['images'], g['samplers'] = [], [], [], [{'magFilter': 9729, 'minFilter': 9987, 'wrapS': 33071, 'wrapT': 33071}]
        g.pop('extensionsUsed', None)
        g.pop('extensionsRequired', None)
        self.index = {}

    def texture(self, data, mime, name):
        g = self.glb.g
        view = self.glb._append(data)
        g['images'].append({'bufferView': view, 'mimeType': mime, 'name': name})
        g['textures'].append({'sampler': 0, 'source': len(g['images']) - 1, 'name': name})
        return len(g['textures']) - 1

    def add(self, name, base=None, factor=(1, 1, 1), rough=0.6, rough_tex=None, metal=0.0, emissive=None):
        pbr = {'baseColorFactor': [float(factor[0]), float(factor[1]), float(factor[2]), 1.0], 'metallicFactor': float(metal), 'roughnessFactor': float(rough)}
        if base is not None:
            pbr['baseColorTexture'] = {'index': base}
        if rough_tex is not None:
            pbr['metallicRoughnessTexture'] = {'index': rough_tex}
            pbr['roughnessFactor'] = 1.0
        material = {'name': name, 'pbrMetallicRoughness': pbr, 'doubleSided': False}
        if emissive is not None:
            material['emissiveFactor'] = [float(v) for v in emissive]
        self.glb.g['materials'].append(material)
        self.index[name] = len(self.glb.g['materials']) - 1
        return self.index[name]


def run(a, IN, OUT, log, say):
    timings = {}
    t_start = time.time()

    def lap(name, since):
        timings[name] = round(time.time() - since, 2)
        return time.time()

    t = time.time()
    mesh_path = find(IN, a.get('mesh', 'mesh.glb'))
    if not mesh_path:
        raise ValueError('skin needs mesh.glb')
    scene = geo.Scene(mesh_path)
    design = {}
    try:
        design = json.load(open(os.path.join(IN, 'design.json')))
    except Exception:
        pass
    words = ' '.join(str(design.get(k, '')) for k in ('subject', 'summary', 'body'))
    style = paint.style_of(a.get('style') or design.get('style') or '')
    size = int(a.get('size', 4096))
    notes = []
    t = lap('read', t)

    # --- the pictures
    ref = read_rgb(find(IN, 'reference.png', 'image.png', 'body.png'))
    portrait = read_rgb(find(IN, 'portrait.png'))
    lm = por.landmarks(portrait) if portrait is not None else None
    if portrait is not None and lm is None:
        notes.append('no face found in the portrait: words and defaults for the face paint')
    t = lap('landmarks', t)

    # --- tone
    default = por.to_linear(np.array(DEFAULT_TONE[style]))
    by_words = por.words_colour(words, por.SKIN_WORDS)
    word_tone = por.to_linear(by_words) if by_words is not None else default
    tone_face = tone_body = None
    face_inside = None
    if lm is not None:
        tone_face, face_inside = por.face_tone(portrait, lm)
    if tone_face is not None and ref is not None:
        tone_body, count = por.body_tone(ref, tone_face)
        if tone_body is not None and count < 4000:
            tone_body = None
    elif ref is not None:
        notes.append('no portrait tone: the body picture alone')
    if tone_face is None and ref is not None:
        # a rough guess from the body picture alone: the words' tone steered to what the picture shows
        guess, count = por.body_tone(ref, word_tone)
        if guess is not None and count > 4000:
            tone_body = guess
            tone_face = guess
    if tone_face is None:
        tone_face = tone_body if tone_body is not None else word_tone
    if tone_body is None:
        tone_body = tone_face
    # the face and the neck must meet: the body is the face's tone leaning a little toward the body picture's own
    tone_body = 0.5 * tone_body + 0.5 * tone_face if tone_body is not tone_face else tone_body
    gain = float(a.get('toneGain', 0.97))
    tone_face, tone_body = np.clip(tone_face * gain, 0, 1), np.clip(tone_body * gain, 0, 1)
    t = lap('tone', t)

    # the words' lip and brow colours, for when no picture gives them
    lip_words = por.words_colour(words, por.LIP_WORDS, near='lip', window=24, before=True)
    lip_colour = por.to_linear(lip_words if lip_words is not None else np.array({'anime': (0.84, 0.46, 0.50), 'stylized': (0.80, 0.42, 0.44), 'realistic': (0.70, 0.38, 0.38)}[style]))
    hair_text = ' '.join(str(design.get(k, '')) for k in ('hair', 'subject'))
    brow_words = por.words_colour(hair_text, por.HAIR_WORDS, near='brow', window=24, before=True)
    if brow_words is None:
        brow_words = por.words_colour(hair_text, por.HAIR_WORDS, near='hair', window=24, before=True)
    brow_colour = por.to_linear(brow_words if brow_words is not None else np.array((0.20, 0.14, 0.12)))
    ctx = {'size': size, 'style': style, 'tone_face': tone_face, 'tone_body': tone_body, 'lm': lm, 'lip_colour': lip_colour, 'brow_colour': brow_colour}
    # --- face features from the portrait
    if portrait is not None and lm is not None:
        p = {}
        for key, make in (('brows', lambda: por.brows(portrait, lm, tone_face)), ('lips', lambda: por.lips(portrait, lm, tone_face)),
                          ('blush', lambda: por.blush(portrait, lm, tone_face, face_inside) if face_inside is not None else None)):
            try:
                p[key] = make()
            except Exception as error:
                notes.append(f'{key} could not be read from the portrait: {error!r}'[:160])
                p[key] = None
        ctx['portrait'] = p
        ctx['portrait_size'] = portrait.shape[:2]
    t = lap('portrait', t)

    info = paint.paint_body(scene, ctx, log)
    t = lap('albedo', t)

    # --- eyes
    balls = geo.eyeballs(scene)
    try:
        eye_info = eyes_pass(scene, balls, portrait, lm, tone_face, words, style, IN, info, log, notes)
    except Exception as error:
        notes.append(f'eyes: {error!r}'[:200])
        eye_info = {'textures': {}, 'info': {}}
        for b in balls:
            plain = np.full((256, 256, 3), por.to_linear(np.array([0.95, 0.95, 0.96])), np.float32)
            eye_info['textures'][id(b['part'])] = plain
    t = lap('eyes', t)

    # --- the file
    glb = scene.glb
    mats = Materials(glb)
    albedo = info['albedo']
    rough = info['rough']
    albedo_tex = mats.texture(jpeg(srgb8(albedo), 95), 'image/jpeg', 'skin_albedo')
    orm = np.zeros((2048, 2048, 3), np.uint8)
    import cv2
    orm[..., 0] = 255
    orm[..., 1] = (np.clip(cv2.resize(rough, (2048, 2048), interpolation=cv2.INTER_AREA), 0, 1) * 255 + 0.5).astype(np.uint8)
    orm_tex = mats.texture(png(orm), 'image/png', 'skin_orm')
    skin_m = mats.add('Skin', base=albedo_tex, rough_tex=orm_tex, rough=1.0, emissive=None)
    under_m = mats.add('Underwear', factor=por.to_linear(np.array([0.20, 0.20, 0.22])), rough=0.92)
    cornea_m = mats.add('Cornea', factor=(1, 1, 1), rough=0.03)
    glb.g['materials'][cornea_m]['alphaMode'] = 'BLEND'
    glb.g['materials'][cornea_m]['pbrMetallicRoughness']['baseColorFactor'] = [1, 1, 1, 0.08]
    teeth_m = mats.add('Teeth', factor=por.to_linear(np.array([0.93, 0.90, 0.84])), rough=0.32)
    tongue_m = mats.add('Tongue', factor=por.to_linear(np.array([0.78, 0.38, 0.40])), rough=0.5)
    neutral_m = mats.add('Neutral', factor=por.to_linear(np.array([0.5, 0.5, 0.5])), rough=0.7)
    eye_mats = {}
    for part_id, texture in eye_info['textures'].items():
        tex = mats.texture(jpeg(srgb8(texture), 96), 'image/jpeg', f'eye_{part_id}')
        eye_mats[part_id] = mats.add('Eye' if len(eye_info['textures']) == 1 else f'Eye_{part_id}', base=tex, rough=0.12)
    for part in scene.parts:
        prim = glb.g['meshes'][part.mesh]['primitives'][part.prim]
        if part is scene.body:
            prim['material'] = skin_m
        elif part.role == 'eyes':
            prim['material'] = eye_mats.get(id(part), eye_mats.get(0, neutral_m))
        elif part.role == 'cornea':
            prim['material'] = cornea_m
        elif part.role == 'underwear':
            prim['material'] = under_m
        elif part.role == 'teeth':
            prim['material'] = teeth_m
        elif part.role == 'tongue':
            prim['material'] = tongue_m
        else:
            prim['material'] = neutral_m
    t = lap('materials', t)

    try:
        face_preview(scene, albedo, eye_info, portrait, lm, info, OUT)
    except Exception as error:
        log(f'face preview failed: {error!r}')
    t = lap('preview', t)
    glb.save(os.path.join(OUT, 'mesh.glb'))
    Image.fromarray(srgb8(albedo)).save(os.path.join(OUT, 'albedo.png'), compress_level=1)
    t = lap('write', t)
    timings['total'] = round(time.time() - t_start, 2)
    metrics = {'style': style, 'toneFace': [round(float(v), 4) for v in tone_face], 'toneBody': [round(float(v), 4) for v in tone_body], 'notes': notes, 'seconds': timings,
               'body': info['info'], 'eyes': eye_info['info'], 'landmarks': lm is not None, 'size': size}
    with open(os.path.join(OUT, 'skin.json'), 'w') as report:
        json.dump(metrics, report, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    return {'mesh': 'mesh.glb', 'albedo': 'albedo.png', 'report': 'skin.json', 'face': 'face.jpg'}, metrics


def face_preview(scene, albedo, eye_info, portrait, lm, info, OUT):
    import skin_preview
    balls = geo.eyeballs(scene)
    if not balls:
        return
    centre = np.mean([b['centre'][:2] for b in balls], axis=0) + [0.0, -0.045]
    width = 0.27
    render = skin_preview.front(scene, albedo, eye_info['textures'], centre, width, px=1000)
    tiles = [render]
    if portrait is not None and lm is not None:
        # the portrait's own framing of the same face: eyes' middle and the eye distance as the yardstick
        eye_mid = lm[[por.RIGHT_EYE['iris'], por.LEFT_EYE['iris']], :2].mean(axis=0)
        dist = np.linalg.norm(lm[por.RIGHT_EYE['iris'], :2] - lm[por.LEFT_EYE['iris'], :2])
        model_dist = abs(balls[-1]['centre'][0] - balls[0]['centre'][0])
        span = dist * width / model_dist
        x0, y0 = eye_mid[0] - span / 2, eye_mid[1] - span / 2 + 0.045 / width * span * -1 * -1
        y0 = eye_mid[1] - span / 2 + 0.045 * span / width
        crop = cv2_crop(portrait, x0, y0, span, 1000)
        tiles.insert(0, crop)
    Image.fromarray(np.concatenate(tiles, axis=1)).save(os.path.join(OUT, 'face.jpg'), quality=92)


def cv2_crop(image, x0, y0, span, px):
    import cv2
    m = np.array([[px / span, 0, -x0 * px / span], [0, px / span, -y0 * px / span]], np.float32)
    return cv2.warpAffine(image, m, (px, px), flags=cv2.INTER_AREA if span > px else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def eyes_pass(scene, balls, portrait, lm, skin_lin, words, style, IN, info, log, notes):
    """Textures for every Eyes part: {'textures': {id(part) | 0: float rgb}, 'info': {...}}."""
    out = {'textures': {}, 'info': {}}
    if not balls:
        return out
    openings = info['info'].get('face', {}).get('openings', {}) if isinstance(info['info'].get('face'), dict) else {}
    ratio = {'anime': 0.62, 'stylized': 0.52, 'realistic': 0.44}[style]
    boxes = {}
    try:
        boxes = json.load(open(os.path.join(IN, 'eyes.json')))
    except Exception:
        pass
    eye_words = por.words_colour(words, por.EYE_WORDS, near='eye')
    irises, thetas, sources = {}, {}, {}
    sclera_samples = []
    for side in ('right', 'left'):
        close = read_rgb(find(IN, f'eye_{side}.png', f'eye{side.capitalize()}.png'))
        iris, src = None, None
        if close is not None:
            iris = eyes.iris_from(close, skin_lin, log, f'{side} close-up')
            src = 'closeup'
            if iris is not None and lm is not None and portrait is not None:
                box = (boxes.get(side) or {}).get('box')
                scale = (box[2] - box[0]) / close.shape[1] if box else None
                eye = por.RIGHT_EYE if side == 'right' else por.LEFT_EYE
                width = float(np.linalg.norm(lm[eye['outer'], :2] - lm[eye['inner'], :2]))
                if scale:
                    ratio_side = 2 * iris['radius_px'] * scale / width
                    if 0.3 < ratio_side < 0.95:
                        iris['ratio'] = ratio_side
        if iris is None and portrait is not None and lm is not None:
            eye = por.RIGHT_EYE if side == 'right' else por.LEFT_EYE
            c = lm[eye['iris'], :2]
            width = float(np.linalg.norm(lm[eye['outer'], :2] - lm[eye['inner'], :2]))
            half = int(1.1 * width)
            x0, y0 = int(max(c[0] - half, 0)), int(max(c[1] - half, 0))
            crop = portrait[y0:int(c[1] + half), x0:int(c[0] + half)]
            if crop.size:
                import cv2
                crop = cv2.resize(crop, (1024, 1024), interpolation=cv2.INTER_CUBIC)
                iris = eyes.iris_from(crop, skin_lin, log, f'{side} portrait eye')
                src = 'portrait'
                if iris is not None:
                    scale = 2 * half / 1024
                    iris['ratio'] = 2 * iris['radius_px'] * scale / width
                    if not 0.3 < iris['ratio'] < 0.95:
                        iris['ratio'] = ratio
        if iris is None:
            colour = eye_words if eye_words is not None else np.array([0.36, 0.22, 0.12])
            iris = {'polar': eyes.procedural_iris(colour), 'pupil': 0.34 if style == 'anime' else 0.30, 'highlights': [(-0.35, 0.40, 0.17, 0.95), (0.30, -0.35, 0.07, 0.9)], 'sclera': None,
                    'ratio': ratio}
            src = 'words' if eye_words is not None else 'default'
        irises[side], sources[side] = iris, src
        if iris.get('sclera') is not None:
            sclera_samples.append(iris['sclera'])
    # a pair of eyes: if one could not be read, give it the other's
    for side, other in (('right', 'left'), ('left', 'right')):
        if sources[side] in ('default', 'words') and sources[other] in ('closeup', 'portrait'):
            irises[side] = {**irises[other]}
            sources[side] = sources[other] + '(mirrored)'
    # the white: clean, near white, with a quarter of what the picture shows (its tint)
    white = por.to_linear(np.array([0.98, 0.97, 0.98]))
    if sclera_samples:
        measured = np.mean(sclera_samples, axis=0)
        measured = measured / max(float(por.luma(measured)), 1e-6) * float(por.luma(white))
        white = np.clip(0.75 * white + 0.25 * measured, 0, 0.96)
    by_part = {}
    for b in balls:
        by_part.setdefault(id(b['part']), (b['part'], []))[1].append(b)
    for pid, (part, bl) in by_part.items():
        iris_m = {}
        for b in bl:
            side = b['side']
            width = openings.get(side, {}).get('width_mm')
            ratio_side = irises[side].get('ratio', ratio)
            r_m = 0.5 * ratio_side * (width / 1000.0 if width else 2.2 * b['radius'])
            cap = 0.9 * b['radius']
            if r_m > cap:
                notes.append(f'the {side} eyeball is smaller than the drawn iris needs (half-width {b["radius"] * 1000:.1f} mm, iris radius {r_m * 1000:.1f} mm): the iris was held at 0.9 of it')
                r_m = cap
            iris_m[side] = float(r_m)
        tex, covered = eyes.eye_texture(part, bl, {b['side']: irises[b['side']] for b in bl}, white, iris_m, 2048, log)
        out['textures'][pid] = tex
        out['info'].setdefault('iris_radius_mm', {}).update({k: round(v * 1000, 2) for k, v in iris_m.items()})
    out['info']['sources'] = sources
    if len(out['textures']) == 1:
        # one shared material
        only = next(iter(out['textures']))
        out['textures'] = {only: out['textures'][only]}
    return out


if __name__ == '__main__':
    # for development: python skin.py <in folder> <out folder> [args.json]
    src, dst = sys.argv[1], sys.argv[2]
    args = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else {}
    os.makedirs(dst, exist_ok=True)
    files, metrics = run(args, src, dst, print, lambda *x, **y: None)
    print(json.dumps(metrics['seconds']))
    print(json.dumps({k: v for k, v in metrics.items() if k not in ('seconds',)}, default=str)[:3000])
