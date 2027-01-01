"""The 2K portrait of a person and where its face stands (People rework): a crop of the hero's head, that crop drawn again in detail and set back
onto the crop's face by MediaPipe landmarks, and the same 478 landmarks lifted onto the refined mesh. Three tools, CPU only.

portraitcrop  IN hero.png                      -> crop.png (1024 square, RGB on white)
portraitalign IN crop.png, drawn.png [box.json] -> portrait.png (2048), portrait.json, align.jpg
headmarks     IN high.glb, portrait.png         -> head_marks.json, marks.jpg
handcrop      IN hero.png                       -> left_crop.png, right_crop.png (1024 squares)
handalign     IN *_crop.png, *_drawn.png        -> hand_left.png, hand_right.png (1536 RGBA, when they hold), hands.json, hands.jpg"""
import json
import os
import shutil

import numpy as np

import render
from engine_job import IN, OUT, head_alpha, head_crop, log, result, say
from gltfio import Doc

CROP = 1024
FRAME = 2048
# the crop runs from this far above the crown to this far below the neck, in head heights, and is as wide as it is tall
CROP_ABOVE = 0.12
CROP_BELOW = 0.25
DROPPED = 0.2

# MediaPipe's 478 landmarks that keep their place whatever the face does. eyeR is the person's right, the left of the picture
EYE_CORNERS = [33, 133, 362, 263]
NOSE_BRIDGE = [168, 6, 197, 195, 5]
NOSE_BASE = [2, 98, 327, 129, 358]
MOUTH_CORNERS = [61, 291]
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
RIGID = np.array(sorted(set(EYE_CORNERS + NOSE_BRIDGE + NOSE_BASE + MOUTH_CORNERS + FACE_OVAL)))

# the clay lights of the head render, from the viewer: x right, y up, z toward the viewer
LIGHTS = [(0.3, 0.5, 0.8), (0.0, 0.25, 1.0), (-0.45, 0.4, 0.8), (0.45, 0.4, 0.8), (0.0, 0.8, 0.6)]
EXPOSURES = [1.0, 0.8, 1.25]
CLAY = 205.0
HEAD_VIEW = 768


def flat(path):
    """A picture as RGB on white, whatever alpha it has."""
    from PIL import Image
    top = Image.open(path).convert('RGBA')
    base = Image.new('RGBA', top.size, (255, 255, 255, 255))
    base.alpha_composite(top)
    return base.convert('RGB')


# ---------------------------------------------------------------- crop

def portraitcrop(a):
    from PIL import Image
    say('Finding the head', 0, 2)
    path = f"{IN}/{a.get('hero', 'hero.png')}"
    _, top, neck, first, last = head_alpha(path)
    hero = flat(path)
    width, height = hero.size
    head = max(neck - top, 1)
    y0 = int(round(top - CROP_ABOVE * head))
    y1 = int(round(neck + CROP_BELOW * head))
    side = y1 - y0
    cx = (first + last) / 2
    x0 = int(round(cx - side / 2))
    # the box slides back into the picture when it can, and only what is still outside is white
    if side <= width:
        x0 = min(max(x0, 0), width - side)
    if side <= height:
        y0 = min(max(y0, 0), height - side)
    box = [x0, y0, x0 + side, y0 + side]
    log(f'Head rows {top} to {neck}, columns {first} to {last}; the crop is {side} pixels square at {x0},{y0}')
    say('Cutting the portrait', 1, 2)
    canvas = Image.new('RGB', (side, side), (255, 255, 255))
    canvas.paste(hero, (-x0, -y0))
    canvas.resize((CROP, CROP), Image.LANCZOS).save(f'{OUT}/crop.png')
    result({'files': {'crop': 'crop.png'}, 'metrics': {'box': box, 'hero': [width, height]}})


# ---------------------------------------------------------------- landmarks, drawn

def draw_marks(picture, sets):
    """Small dots on a copy of a PIL picture: sets = [(points in its pixels, colour)]."""
    from PIL import ImageDraw
    out = picture.copy()
    draw = ImageDraw.Draw(out)
    r = max(1, out.width // 400)
    for points, colour in sets:
        for x, y in points:
            draw.ellipse((x - r, y - r, x + r, y + r), fill=colour)
    return out


def umeyama(src, dst):
    """The similarity transform (uniform scale, rotation, translation) that takes src onto dst in the least squares: a 2x3 matrix."""
    ms, md = src.mean(0), dst.mean(0)
    s, d = src - ms, dst - md
    u, sig, vt = np.linalg.svd(d.T @ s / len(src))
    flip = np.eye(2)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        flip[1, 1] = -1
    rot = u @ flip @ vt
    scale = float((sig * np.diag(flip)).sum() / max(s.var(0).sum(), 1e-12))
    return np.c_[scale * rot, md - scale * rot @ ms]


def apply(m, points):
    return points @ m[:, :2].T + m[:, 2]


def read_box(a):
    """The hero box the crop was cut at: the args, else IN/box.json (a {box, hero} object or a bare box); null when neither says."""
    box, hero = a.get('box'), a.get('hero')
    path = f'{IN}/box.json'
    if box is None and os.path.exists(path):
        try:
            data = json.load(open(path))
            if isinstance(data, dict):
                box, hero = data.get('box'), data.get('hero', hero)
            else:
                box = data
        except Exception as error:
            log(f'box.json could not be read: {error}')
    return box, hero


def portraitalign(a):
    from PIL import Image
    say('Reading the faces', 0, 3)
    crop = flat(f'{IN}/crop.png')
    drawn = flat(f"{IN}/{a.get('drawn', 'drawn.png')}")
    box, hero = read_box(a)
    found_crop = render.mediapipe_landmarks(np.asarray(crop))
    found_drawn = render.mediapipe_landmarks(np.asarray(drawn))
    shown = crop.resize((CROP, CROP), Image.LANCZOS)
    if found_crop is None or found_drawn is None:
        log(f"No face in the {'crop' if found_crop is None else 'drawn picture'}: the drawing stays as it is")
        drawn.save(f'{OUT}/portrait.png')
        pair = Image.new('RGB', (2 * CROP, CROP), (255, 255, 255))
        pair.paste(shown, (0, 0))
        pair.paste(drawn.resize((CROP, CROP), Image.LANCZOS), (CROP, 0))
        pair.save(f'{OUT}/align.jpg', quality=88)
        with open(f'{OUT}/portrait.json', 'w') as file:
            json.dump({'box': box, 'hero': hero, 'aligned': False, 'rms': None}, file)
        return result({'files': {'portrait': 'portrait.png', 'portraitBox': 'portrait.json', 'align': 'align.jpg'}, 'metrics': {'aligned': False, 'rms': None}})
    say('Setting the drawing on the face', 1, 3)
    target = found_crop * FRAME
    source = found_drawn * np.array(drawn.size, float)
    keep = RIGID
    for _ in range(2):
        m = umeyama(source[keep], target[keep])
        miss = np.linalg.norm(apply(m, source[keep]) - target[keep], axis=1)
        if keep is RIGID:
            keep = keep[miss <= np.quantile(miss, 1 - DROPPED)]
    m = umeyama(source[keep], target[keep])
    rms = float(np.sqrt((np.linalg.norm(apply(m, source[keep]) - target[keep], axis=1) ** 2).mean()))
    log(f'Similarity from {len(keep)} landmarks: scale {np.hypot(m[0, 0], m[1, 0]):.3f}, rms {rms:.2f} pixels of {FRAME}')
    # PIL wants the way back: for every pixel of the frame, where it lies in the drawing
    full = np.vstack([m, [0, 0, 1]])
    back = np.linalg.inv(full)
    aligned = drawn.transform((FRAME, FRAME), Image.AFFINE, tuple(back[:2].ravel()), resample=Image.BICUBIC, fillcolor=(255, 255, 255))
    aligned.save(f'{OUT}/portrait.png')
    say('Drawing the check', 2, 3)
    scale = CROP / FRAME
    left = draw_marks(shown, [(target * scale, (230, 40, 40)), (apply(m, source) * scale, (40, 190, 60))])
    right = draw_marks(aligned.resize((CROP, CROP), Image.LANCZOS), [(target * scale, (230, 40, 40)), (apply(m, source) * scale, (40, 190, 60))])
    pair = Image.new('RGB', (2 * CROP, CROP), (255, 255, 255))
    pair.paste(left, (0, 0))
    pair.paste(right, (CROP, 0))
    pair.save(f'{OUT}/align.jpg', quality=88)
    with open(f'{OUT}/portrait.json', 'w') as file:
        json.dump({'box': box, 'hero': hero, 'aligned': True, 'rms': round(rms, 3)}, file)
    result({'files': {'portrait': 'portrait.png', 'portraitBox': 'portrait.json', 'align': 'align.jpg'}, 'metrics': {'aligned': True, 'rms': round(rms, 3)}})


# ---------------------------------------------------------------- the hands

# the square around a hand, in shares of the figure's height: a hand is about a ninth of a person
HAND_SIDE = 0.18
HAND_PAD = 0.012
HAND_REACH = 0.1
HAND_FRAME = 1536
# a drawing lies on the crop's own outline at least this well, with as many fingers, or that hand stays the hero's
HAND_MATCH = 0.82
HAND_WORK = 384


def solid_of(picture):
    """What is not the plain background of a picture: the biggest solid thing in it, its holes filled."""
    from scipy import ndimage
    pixels = np.asarray(picture.convert('RGB'), dtype=np.float32)
    corners = np.concatenate([pixels[:16, :16].reshape(-1, 3), pixels[:16, -16:].reshape(-1, 3), pixels[-16:, :16].reshape(-1, 3), pixels[-16:, -16:].reshape(-1, 3)])
    labels, count = ndimage.label(np.abs(pixels - np.median(corners, axis=0)).max(axis=2) > 16)
    if not count:
        return np.zeros(pixels.shape[:2], dtype=bool)
    sizes = ndimage.sum_labels(np.ones(labels.shape), labels, range(1, count + 1))
    return ndimage.binary_fill_holes(labels == int(np.argmax(sizes)) + 1)


def digits_of(mask, tips_left):
    """How many fingers stand out of a hand: a ring around the palm crosses each finger and the arm once."""
    from scipy import ndimage
    if not tips_left:
        mask = mask[:, ::-1]
    depth = ndimage.distance_transform_edt(mask)
    depth[:, int(mask.shape[1] * 0.6):] = 0
    cy, cx = np.unravel_index(depth.argmax(), depth.shape)
    palm = float(depth[cy, cx])
    if palm < 2:
        return 0
    angles = np.linspace(0, 2 * np.pi, 1440, endpoint=False)
    counts = []
    for radius in palm * np.arange(1.25, 2.7, 0.05):
        ys = np.round(cy + radius * np.sin(angles)).astype(int)
        xs = np.round(cx + radius * np.cos(angles)).astype(int)
        inside = (ys >= 0) & (ys < mask.shape[0]) & (xs >= 0) & (xs < mask.shape[1])
        ring = np.zeros(len(angles), dtype=bool)
        ring[inside] = mask[ys[inside], xs[inside]]
        if ring.all() or not ring.any():
            counts.append(0)
            continue
        ring = np.r_[np.roll(ring, -int(np.argmin(ring))), False].astype(int)
        steps = np.diff(ring)
        lengths = (np.nonzero(steps == -1)[0] - np.nonzero(steps == 1)[0]) * (2 * np.pi / len(angles)) * radius
        counts.append(int((lengths > palm * 0.12).sum()))
    # a count has to hold for two rings in a row, and one of the runs is the arm
    return max(max((min(x, y) for x, y in zip(counts, counts[1:])), default=0) - 1, 0)


def lay_on(mask, target):
    """The similarity that lays a drawing's outline on the crop's, from where it stands: (a, b, c, d, e, f) as PIL takes it for a frame the size of the drawing. A drawing that keeps its framing moves very little."""
    from PIL import Image
    from scipy import ndimage, optimize
    small = lambda m: np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((HAND_WORK, HAND_WORK), Image.BILINEAR), dtype=np.float32) / 255
    fixed, moving = small(target), small(mask)
    middle = (HAND_WORK - 1) / 2

    def parts(p):
        scale, turn = np.exp(p[0]), p[1]
        m = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]) * scale
        return m, np.array([middle + p[3], middle + p[2]]) - m @ np.array([middle, middle])

    def miss(p):
        m, offset = parts(p)
        moved = ndimage.affine_transform(moving, m, offset=offset, order=1)
        return -float(np.minimum(fixed, moved).sum() / max(np.maximum(fixed, moved).sum(), 1))

    found = optimize.minimize(miss, np.zeros(4), method='Powell', options={'direc': np.diag([0.02, 0.02, 3.0, 3.0]), 'xtol': 1e-3, 'ftol': 1e-4, 'maxiter': 12})
    m, offset = parts(found.x)
    size = mask.shape[1] / HAND_WORK
    return (m[1, 1], m[1, 0], offset[1] * size, m[0, 1], m[0, 0], offset[0] * size)


def handcrop(a):
    from PIL import Image
    say('Finding the hands', 0, 2)
    hero = flat(f"{IN}/{a.get('hero', 'hero.png')}")
    solid = solid_of(hero)
    rows, columns = np.nonzero(solid.any(axis=1))[0], np.nonzero(solid.any(axis=0))[0]
    if not len(rows):
        raise RuntimeError('No figure in the picture.')
    tall = int(rows[-1] - rows[0] + 1)
    side, pad, reach = int(round(HAND_SIDE * tall)), int(round(HAND_PAD * tall)), int(round(HAND_REACH * tall))
    boxes, digits = {}, {}
    # the person's right hand stands on the left of the picture
    for name, tip, tips_left in (('right', int(columns[0]), True), ('left', int(columns[-1]), False)):
        near = solid[:, tip:tip + reach] if tips_left else solid[:, max(tip - reach + 1, 0):tip + 1]
        hand_rows = np.nonzero(near.any(axis=1))[0]
        y0 = int(round((hand_rows[0] + hand_rows[-1]) / 2 - side / 2))
        x0 = tip - pad if tips_left else tip + pad - side
        boxes[name] = [x0, y0, x0 + side, y0 + side]
        canvas = Image.new('RGB', (side, side), (255, 255, 255))
        canvas.paste(hero, (-x0, -y0))
        crop = canvas.resize((CROP, CROP), Image.LANCZOS)
        crop.save(f'{OUT}/{name}_crop.png')
        digits[name] = digits_of(solid_of(crop), tips_left)
        log(f'The {name} hand: {side} pixels square at {x0},{y0}, {digits[name]} fingers')
    result({'files': {'left': 'left_crop.png', 'right': 'right_crop.png'}, 'metrics': {'boxes': boxes, 'hero': list(hero.size), 'digits': digits}})


def handalign(a):
    from PIL import Image, ImageFilter
    from scipy import ndimage
    report = {'hero': a['hero']}
    sheet = Image.new('RGB', (1536, 1024), (255, 255, 255))
    files = {'handsBox': 'hands.json', 'hands': 'hands.jpg'}
    for row, (name, tips_left) in enumerate((('right', True), ('left', False))):
        say(f'Laying the {name} hand on the hero', row, 2)
        crop = flat(f'{IN}/{name}_crop.png')
        drawn = flat(f'{IN}/{name}_drawn.png').resize((HAND_FRAME, HAND_FRAME), Image.LANCZOS)
        target = solid_of(crop.resize((HAND_FRAME, HAND_FRAME), Image.LANCZOS))
        aligned = drawn.transform(drawn.size, Image.AFFINE, lay_on(solid_of(drawn), target), resample=Image.BICUBIC, fillcolor=(255, 255, 255))
        mask = solid_of(aligned)
        overlap = float((mask & target).sum() / max((mask | target).sum(), 1))
        digits, wanted = digits_of(mask, tips_left), digits_of(target, tips_left)
        kept = overlap >= HAND_MATCH and digits >= wanted
        log(f'The {name} hand: overlap {overlap:.3f}, {digits} fingers drawn, {wanted} on the hero{"" if kept else ", so it stays the hero"}')
        report[name] = {'box': a['boxes'][name], 'overlap': round(overlap, 3), 'digits': digits, 'heroDigits': wanted, 'kept': kept}
        if kept:
            picture = aligned.convert('RGBA')
            picture.putalpha(Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.GaussianBlur(1.0)))
            picture.save(f'{OUT}/hand_{name}.png')
            files[f'hand{name.capitalize()}'] = f'hand_{name}.png'
        # the check: the hero's crop, the drawing, and the hero's outline on the drawing
        outline = target & ~ndimage.binary_erosion(target, iterations=3)
        marked = np.asarray(aligned).copy()
        marked[outline] = (230, 40, 40)
        for column, shown in enumerate((crop, aligned, Image.fromarray(marked))):
            sheet.paste(shown.resize((512, 512), Image.LANCZOS), (column * 512, row * 512))
    sheet.save(f'{OUT}/hands.jpg', quality=88)
    with open(f'{OUT}/hands.json', 'w') as file:
        json.dump(report, file)
    result({'files': files, 'metrics': {'left': report['left'], 'right': report['right']}})


def faceseen(a):
    """Whether a picture of a person shows a face: a view drawn from behind has none, and one that does is the front again, which would make a two-faced model."""
    from PIL import Image
    head = head_crop(f"{IN}/{a.get('picture', 'view.png')}")
    base = Image.new('RGB', head.size, (255, 255, 255))
    base.paste(head, (0, 0), head)
    marks = render.mediapipe_landmarks(np.asarray(base))
    found = marks is not None
    # how far the face looks at the camera: the width between the eyes' outer corners over the face's height, about 0.65 head on, far less as it turns away
    width = float(np.linalg.norm(marks[33, :2] - marks[263, :2]) / max(np.linalg.norm(marks[10, :2] - marks[152, :2]), 1e-6)) if found else 0.0
    log(f"A face {'is' if found else 'is not'} seen, {width:.2f} wide")
    result({'files': {}, 'metrics': {'faceSeen': found, 'faceWidth': round(width, 3)}})


# ---------------------------------------------------------------- the head of the mesh

def biggest_mesh(doc):
    """Positions in the file's own frame (the node's matrix applied unless it is skinned) and the triangles of its largest triangle primitive."""
    g = doc.g
    best = None
    for ni, node in enumerate(g.nodes):
        if node.mesh is None:
            continue
        for prim in g.meshes[node.mesh].primitives:
            if prim.mode not in (None, 4):
                continue
            n = g.accessors[prim.attributes.POSITION].count
            if best is None or n > best[0]:
                best = (n, ni, prim)
    if best is None:
        return None, None
    _, ni, prim = best
    p = doc.read(prim.attributes.POSITION).astype(np.float64)
    f = (doc.read(prim.indices).ravel().astype(np.int64) if prim.indices is not None else np.arange(len(p))).reshape(-1, 3)
    if g.nodes[ni].skin is None:
        m = doc.world(ni)
        p = p @ m[:3, :3].T + m[:3, 3]
    return p, f


def neck_height(p):
    """Where the head ends: down from the crown, the head widens, then the neck is the first real waist."""
    top, bottom = p[:, 1].max(), p[:, 1].min()
    span = top - bottom
    sample = p[np.random.default_rng(1).permutation(len(p))[:400000]]
    xc = float(np.median(sample[sample[:, 1] > top - 0.03 * span, 0]))
    near = sample[np.abs(sample[:, 0] - xc) < 0.3 * span]
    edges = top - np.linspace(0, 0.4, 81) * span
    widths = np.array([np.ptp(near[(near[:, 1] <= edges[i]) & (near[:, 1] > edges[i + 1]), 0]) if ((near[:, 1] <= edges[i]) & (near[:, 1] > edges[i + 1])).sum() > 3 else 0.0 for i in range(80)])
    widest = int(np.argmax(widths[:50]))
    after = np.nonzero(widths[widest:] < 0.75 * widths[widest])[0]
    if not len(after):
        return xc, top - 0.2 * span, top
    k = widest + int(after[0])
    low = k
    for j in range(k, 80):
        if widths[j] < widths[low]:
            low = j
        elif widths[j] > widths[low] * 1.3:
            break
    return xc, float(edges[low] - 0.0025 * span), top


def clay(depth, bounds, width, light, exposure):
    """A shaded clay picture of a depth buffer: the normals come from the depth, so every light shows the same relief."""
    from scipy import ndimage
    seen = depth > -1e8
    fill = np.where(seen, depth, depth[seen].min())
    smooth = ndimage.gaussian_filter(fill, 1.2)
    scale = width / (bounds[1] - bounds[0])
    gy, gx = np.gradient(smooth)
    nx, ny = np.clip(-gx * scale, -4, 4), np.clip(gy * scale, -4, 4)
    n = np.stack([nx, ny, np.ones_like(nx)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    lit = np.clip(n @ (np.array(light) / np.linalg.norm(light)), 0, 1)
    value = np.clip(CLAY * exposure * (0.22 + 0.78 * lit), 0, 255)
    img = np.full(depth.shape + (3,), 245, np.uint8)
    img[seen] = np.repeat(value[seen][:, None], 3, 1).astype(np.uint8)
    return img


def read_face(p, f):
    """The face on a mesh: drawn in clay far off to find it, then close up to read it. Returns the marks' picture coordinates, the picture, the depth, the box, how many renders it took, or None with the last picture."""
    from PIL import Image
    xc, neck, top = neck_height(p)
    hh = top - neck
    log(f'Head: crown {top:.4f}, neck {neck:.4f}, {len(p)} vertices in the file')
    # only the head's front half is drawn: that is what a face landmarker reads, and it halves the work
    bottom = neck - 0.1 * hh
    head = (p[:, 1] > bottom) & (np.abs(p[:, 0] - xc) < 1.2 * hh)
    zmid = float(np.median(p[head & (p[:, 1] > neck + 0.4 * hh), 2]))
    mask = head & (p[:, 2] > zmid - 0.1 * hh)
    keep = mask[f].all(1)
    ids = np.nonzero(mask)[0]
    remap = np.full(len(p), -1, np.int64)
    remap[ids] = np.arange(len(ids))
    hp, hf = p[ids], remap[f[keep]]
    if len(hf) < 500:
        return None, None, None, None, 0
    say('Thinning the head', 1, 4)
    bounds = (xc - 0.6 * hh, xc + 0.6 * hh, bottom, top + 0.02 * hh)

    def read(points, triangles, box, voxel):
        """The surface drawn in clay inside a box, under one light, once."""
        _, centre, kept, _ = render.cluster(points, triangles, voxel)
        _, buffer = render.raster(centre, kept, np.zeros((len(kept), 3)), HEAD_VIEW, box)
        shot, count = None, 0
        for exposure in EXPOSURES[:1]:
            for light in LIGHTS[:1]:
                count += 1
                shot = clay(buffer, box, HEAD_VIEW, light, exposure)
                try:
                    marks = render.mediapipe_landmarks(shot)
                except Exception as error:
                    log(f'MediaPipe failed: {error}')
                    marks = None
                if marks is not None:
                    log(f'Face found with light {light} at exposure {exposure}, render {count}')
                    return marks, shot, buffer, count
        return None, shot, buffer, count

    say('Reading the face', 2, 4)
    found, picture, depth, tried = read(hp, hf, bounds, hh / 300)
    if found is None:
        return None, picture, None, None, tried
    # again, close up: a head a tenth of the picture wide is read to a tenth of the accuracy, and these points decide where the eyes go
    rough = render.lift_pixels(found, depth, bounds, HEAD_VIEW)
    rough = rough[np.isfinite(rough).all(1)]
    if len(rough) > 100:
        tall = float(np.ptp(rough[:, 1]))
        middle = (rough[:, :2].max(axis=0) + rough[:, :2].min(axis=0)) / 2
        close = (middle[0] - 0.85 * tall, middle[0] + 0.85 * tall, middle[1] - 0.85 * tall, middle[1] + 0.85 * tall)
        inside = (hp[:, 0] > close[0]) & (hp[:, 0] < close[1]) & (hp[:, 1] > close[2]) & (hp[:, 1] < close[3])
        chosen = inside[hf].all(1)
        ids2 = np.nonzero(inside)[0]
        renumber = np.full(len(hp), -1, np.int64)
        renumber[ids2] = np.arange(len(ids2))
        again = read(hp[ids2], renumber[hf[chosen]], close, tall / 500) if chosen.sum() > 500 else (None, None, None, 0)
        tried += again[3]
        if again[0] is not None:
            found, picture, depth, bounds = again[0], again[1], again[2], close
        else:
            log('Close up, no face could be read: the far view stands')
    return found, picture, depth, bounds, tried


def face_on_mesh(p, f):
    """The 478 marks in the mesh's own frame and the picture they were read on, or None."""
    found, picture, depth, bounds, _ = read_face(p, f)
    if found is None:
        return None
    lifted = render.lift_pixels(found, depth, bounds, HEAD_VIEW)
    return lifted, picture


def headmarks(a):
    from PIL import Image
    from scipy.spatial import cKDTree
    say('Reading the mesh', 0, 4)
    doc = Doc(f"{IN}/{a.get('mesh', 'high.glb')}")
    p, f = biggest_mesh(doc)
    if p is None:
        return not_found('The file has no triangle mesh.', 0)
    found, picture, depth, bounds, tried = read_face(p, f)
    if found is None:
        if picture is None:
            return not_found('No head found: the mesh has to stand with its head up (+Y) and face +Z.', 0)
        Image.fromarray(picture).save(f'{OUT}/marks.jpg', quality=88)
        return not_found('No face was found on the head of the mesh.', tried, 'marks.jpg')
    lifted = render.lift_pixels(found, depth, bounds, HEAD_VIEW)
    bad = ~np.isfinite(lifted).all(1)
    if bad.sum() > 0.2 * len(lifted):
        Image.fromarray(picture).save(f'{OUT}/marks.jpg', quality=88)
        return not_found(f'{int(bad.sum())} of the 478 landmarks fall off the mesh.', tried, 'marks.jpg')
    if bad.any():
        # a few points off the silhouette take the surface point of their nearest neighbour on the picture
        near = cKDTree(found[~bad]).query(found[bad])[1]
        lifted[bad] = lifted[~bad][near]
    say('Reading the portrait', 3, 4)
    portrait = flat(f"{IN}/{a.get('portrait', 'portrait.png')}")
    seen_portrait = render.mediapipe_landmarks(np.asarray(portrait))
    clay_marks = draw_marks(Image.fromarray(picture), [(found * np.array([HEAD_VIEW, picture.shape[0]]), (230, 40, 40))])
    if seen_portrait is None:
        clay_marks.save(f'{OUT}/marks.jpg', quality=88)
        return not_found('No face was found in the portrait.', tried, 'marks.jpg')
    pixels = seen_portrait * np.array(portrait.size, float)
    side = clay_marks.height
    shown = portrait.resize((round(portrait.width * side / portrait.height), side), Image.LANCZOS)
    shown = draw_marks(shown, [(pixels * side / portrait.height, (230, 40, 40))])
    pair = Image.new('RGB', (clay_marks.width + shown.width, side), (255, 255, 255))
    pair.paste(clay_marks, (0, 0))
    pair.paste(shown, (clay_marks.width, 0))
    pair.save(f'{OUT}/marks.jpg', quality=88)
    with open(f'{OUT}/head_marks.json', 'w') as file:
        json.dump({'ok': True, 'mesh': np.round(lifted, 6).tolist(), 'portrait': np.round(pixels, 2).tolist()}, file, separators=(',', ':'))
    result({'files': {'headMarks': 'head_marks.json', 'align': 'marks.jpg'}, 'metrics': {'found': True, 'rendersTried': tried}})


def not_found(reason, tried, picture=None):
    """A face the tool could not find is an answer, not a failure: the job still succeeds."""
    log(reason)
    with open(f'{OUT}/head_marks.json', 'w') as file:
        json.dump({'ok': False, 'reason': reason}, file)
    files = {'headMarks': 'head_marks.json'}
    if picture:
        files['align'] = picture
    result({'files': files, 'metrics': {'found': False, 'rendersTried': tried}})


# ---------------------------------------------------------------- the eyes of a refined mesh

EYE_RINGS = ((33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246), (263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466))
# how far the groove reaches from an eye's middle, in eye widths: across, and up and down
EYE_ACROSS, EYE_UPDOWN = 0.95, 0.72
# the lid over an eyeball stands this far proud of the skin around it, in eye widths
EYE_BULGE = 0.05


def fair_patch(q, f, inside):
    """The surface over a patch of the mesh, solved smooth with what is around it held fixed: L²x = 0 over the patch, two rings of the mesh outside it as the edge, so it leaves with the slope it found. A fold or a torn lip in the patch simply unfolds."""
    from scipy import sparse
    from scipy.sparse.linalg import splu
    touching = inside[f].any(axis=1)
    near = f[touching]
    region = np.zeros(len(q), dtype=bool)
    region[near.ravel()] = True
    for _ in range(2):
        grown = f[region[f].any(axis=1)]
        region[grown.ravel()] = True
    ids = np.nonzero(region)[0]
    number = np.full(len(q), -1, np.int64)
    number[ids] = np.arange(len(ids))
    faces = f[region[f].all(axis=1)]
    a, b = number[np.r_[faces[:, 0], faces[:, 1], faces[:, 2]]], number[np.r_[faces[:, 1], faces[:, 2], faces[:, 0]]]
    n = len(ids)
    adjacency = sparse.coo_matrix((np.ones(len(a) * 2), (np.r_[a, b], np.r_[b, a])), shape=(n, n)).tocsr()
    adjacency.data[:] = 1
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    laplacian = sparse.diags(degree) - adjacency
    twice = (laplacian.T @ laplacian).tocsr()
    free = inside[ids]
    solve = splu(twice[free][:, free].tocsc())
    fixed = q[ids[~free]]
    right = -(twice[free][:, ~free] @ fixed)
    out = np.array(q)
    out[ids[free]] = np.stack([solve.solve(right[:, k]) for k in range(3)], axis=1)
    return out


def settle_skin(q, f, rounds):
    """Hi3D draws its grid into large smooth surfaces: long faint contour lines down a thigh or across a back, which the normal map then bakes. Taubin's smoothing takes those ripples out and keeps the volume and the muscles under them.
    The head, hands and feet keep every bit of what was refined: they fade out of it over a short band."""
    import body
    points = np.c_[q[:, 0], -q[:, 2], q[:, 1]]
    marks = body.measure(points, f)
    height, reach = q[:, 1], np.abs(q[:, 0] - marks['center_x'])
    unit = marks['height'] * 0.02
    keep_head = np.clip((marks['neck'] - height) / unit, 0, 1)
    keep_hand = np.clip((marks['wrist_reach'] - unit * 2 - reach) / unit, 0, 1)
    keep_foot = np.clip((height - marks['ankle'] - unit) / unit, 0, 1)
    weight = (keep_head * keep_hand * keep_foot)[:, None]
    a, b = np.r_[f[:, 0], f[:, 1], f[:, 2]], np.r_[f[:, 1], f[:, 2], f[:, 0]]
    degree = np.maximum(np.bincount(np.r_[a, b], minlength=len(q)), 1)[:, None]
    def step(values, factor):
        total = np.stack([np.bincount(a, values[b, k], len(q)) + np.bincount(b, values[a, k], len(q)) for k in range(3)], axis=1)
        return values + weight * factor * (total / degree - values)
    for index in range(rounds):
        if index % 10 == 0:
            say('Settling the skin', index, rounds)
        q = step(step(q, 0.5), -0.53)
    return q


def heal_eyes(a):
    """Pixal3D and Hi3D read a dark lash line as a cut: the mesh comes out with an almond-shaped groove round each eye, its edge sharp and sometimes torn. Nothing after this can undo it: the quads are fitted to it and the normal map bakes it.
    So where the landmarks put each eye, the surface is solved anew from the skin around it, with the soft swell of a closed lid over an eyeball. The Face step cuts real lids later; the rest of the mesh is not touched."""
    from PIL import Image
    import trimesh
    say('Reading the mesh', 0, 4)
    source = f"{IN}/{a.get('mesh', 'mesh.glb')}"
    doc = Doc(source)
    p, f = biggest_mesh(doc)
    if p is None:
        return result({'files': {}, 'metrics': {'eyesHealed': 0, 'eyesReason': 'no triangle mesh'}})
    found = face_on_mesh(p, f)
    if found is None:
        log('No face could be read on the mesh: the eyes stay as they are.')
        return result({'files': {}, 'metrics': {'eyesHealed': 0, 'eyesReason': 'no face found'}})
    marks, picture = found
    say('Rebuilding the eyes', 2, 4)
    q = np.array(p, dtype=np.float64)
    f = np.asarray(f, dtype=np.int64)
    moved = 0
    for ring in EYE_RINGS:
        rim = marks[list(ring)]
        rim = rim[np.isfinite(rim).all(1)]
        if len(rim) < 8:
            continue
        middle = rim[:, :2].mean(axis=0)
        width = float(np.ptp(rim[:, 0]))
        depth = float(np.median(rim[:, 2]))
        offset = q[:, :2] - middle
        r = np.sqrt((offset[:, 0] / (EYE_ACROSS * width)) ** 2 + (offset[:, 1] / (EYE_UPDOWN * width)) ** 2)
        inside = (r <= 1.0) & (np.abs(q[:, 2] - depth) < 0.9 * width)
        if not inside.any():
            continue
        q = fair_patch(q, f, inside)
        offset = q[:, :2] - middle
        r = np.sqrt((offset[:, 0] / (EYE_ACROSS * width)) ** 2 + (offset[:, 1] / (EYE_UPDOWN * width)) ** 2)
        q[inside, 2] += EYE_BULGE * width * np.clip(1 - (r[inside] / 0.65) ** 2, 0, 1) ** 2
        moved += int(inside.sum())
    rounds = int(a.get('skinRounds', 80))
    if rounds:
        q = settle_skin(q, f, rounds)
    say('Saving', 3, 4)
    trimesh.Trimesh(q, f, process=False).export(f'{OUT}/mesh.glb')
    Image.fromarray(picture).save(f'{OUT}/eyes.jpg', quality=88)
    result({'files': {'mesh': 'mesh.glb', 'eyes': 'eyes.jpg'}, 'metrics': {'eyesHealed': moved, 'skinRounds': rounds}})
