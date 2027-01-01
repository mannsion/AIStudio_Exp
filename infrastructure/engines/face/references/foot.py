"""Foot reference crops and silhouette-constrained alignment for People."""
import json

import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage

from engine_job import IN, OUT, result, say
from portrait import flat, lay_on, solid_of

CROP = 1024
FRAME = 1536


def boxes_of(mask):
    """Locate each foot in the lower figure, returning source pixel boxes and coverage."""
    rows, cols = np.nonzero(mask)
    if not len(rows):
        return {}, 'No figure was detected'
    top, bottom = int(rows.min()), int(rows.max())
    height = bottom - top + 1
    lower = mask.copy()
    lower[:max(0, bottom - int(height * .16))] = False
    ys, xs = np.nonzero(lower)
    if not len(xs):
        return {}, 'No lower-body foreground was detected'
    center = (float(cols.min()) + float(cols.max())) / 2
    output = {}
    for name, sign in (('right', -1), ('left', 1)):
        select = (xs - center) * sign > 0
        if select.sum() < 16:
            continue
        x, y = xs[select], ys[select]
        x0, x1, y0, y1 = int(x.min()), int(x.max()) + 1, int(y.min()), int(y.max()) + 1
        side = max(x1 - x0, y1 - y0)
        if side < 4:
            continue
        side = int(np.ceil(side * 1.3))
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        left, top_box = int(round(cx - side / 2)), int(round(cy - side / 2))
        output[name] = {'box': [left, top_box, left + side, top_box + side],
                        'foregroundBox': [x0, y0, x1, y1], 'sourcePixels': [x1 - x0, y1 - y0],
                        'foregroundPixels': int(select.sum())}
    return output, None


def footcrop(a):
    hero = flat(f"{IN}/{a.get('hero', 'hero.png')}")
    found, reason = boxes_of(solid_of(hero))
    files, info = {}, {}
    width, height = hero.size
    for name in ('left', 'right'):
        item = found.get(name)
        if item is None:
            info[name] = {'available': False, 'reason': reason or 'Foot could not be isolated'}
            continue
        say(f'Cropping the {name} foot')
        x0, y0, x1, y1 = item['box']
        canvas = Image.new('RGB', (x1 - x0, y1 - y0), (255, 255, 255))
        canvas.paste(hero, (-x0, -y0))
        canvas.resize((CROP, CROP), Image.LANCZOS).save(f'{OUT}/{name}_crop.png')
        files[name] = f'{name}_crop.png'
        info[name] = {'available': True, **item,
                      'normalizedBox': [x0 / width, y0 / height, x1 / width, y1 / height],
                      'orientation': 'front'}
    result({'files': files, 'metrics': {'hero': [width, height], **info}})


def footalign(a):
    report = {'hero': a['hero']}
    files = {'feetBox': 'feet.json', 'feet': 'feet.jpg'}
    sheet = Image.new('RGB', (1536, 1024), (255, 255, 255))
    for row, name in enumerate(('right', 'left')):
        entry = a.get(name, {})
        if not entry.get('available'):
            report[name] = {'kept': False, 'reason': 'Reference crop unavailable'}
            continue
        say(f'Aligning the {name} foot', row, 2)
        crop = flat(f'{IN}/{name}_crop.png')
        drawn = flat(f'{IN}/{name}_drawn.png').resize((FRAME, FRAME), Image.LANCZOS)
        target = solid_of(crop.resize((FRAME, FRAME), Image.LANCZOS))
        aligned = drawn.transform(drawn.size, Image.AFFINE, lay_on(solid_of(drawn), target), resample=Image.BICUBIC, fillcolor=(255, 255, 255))
        mask = solid_of(aligned)
        def overlap(a, b):
            return float((a & b).sum() / max((a | b).sum(), 1))
        whole = overlap(mask, target)
        # Evaluate the lower reference separately so the larger ankle cannot hide changed toes.
        occupied = np.nonzero(target.any(axis=1))[0]
        if len(occupied):
            start = int(occupied[0] + .6 * (occupied[-1] - occupied[0]))
            toe = overlap(mask[start:], target[start:])
        else:
            toe = 0.0
        kept = whole >= .9 and toe >= .9
        report[name] = {**entry, 'overlap': round(whole, 4), 'lowerOverlap': round(toe, 4), 'kept': kept}
        if kept:
            picture = aligned.convert('RGBA')
            picture.putalpha(Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.GaussianBlur(1)))
            picture.save(f'{OUT}/foot_{name}.png')
            files[f'foot{name.capitalize()}'] = f'foot_{name}.png'
        outline = target & ~ndimage.binary_erosion(target, iterations=3)
        marked = np.asarray(aligned).copy()
        marked[outline] = (230, 40, 40)
        for column, image in enumerate((crop, aligned, Image.fromarray(marked))):
            sheet.paste(image.resize((512, 512), Image.LANCZOS), (column * 512, row * 512))
    sheet.save(f'{OUT}/feet.jpg', quality=88)
    with open(f'{OUT}/feet.json', 'w') as file:
        json.dump(report, file)
    result({'files': files, 'metrics': {'left': report['left'], 'right': report['right']}})
