"""The ComfyUI steps as one-shot jobs. Each tool builds an API graph (or loads one from ./workflows), runs it in a ComfyUI started for this
job, and leaves its files in /job/out. Progress and previews come from ComfyUI's websocket."""
import asyncio
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid

import numpy as np
from PIL import Image, ImageDraw

from engine_job import IN, OUT, copy, head_alpha, head_crop, log, main, result, run, say, solid_of
from skin.orm import skin_orm
from skin.normals import welded_normals as _welded_normals
from view_cameras import FOV, VIEWS, camera_transform, views_with

COMFY = '/opt/comfyui'
PORT = 8188
BASE = f'http://127.0.0.1:{PORT}'
LABELS = {
    'UNETLoader': 'Loading the model', 'CLIPLoader': 'Loading the text encoder', 'VAELoader': 'Loading the VAE',
    'UltraTexPrep': 'Rendering the mesh\'s views', 'UltraTexSampler': 'Painting the views', 'UltraTexBake': 'Baking the texture', 'UltraTexRenderViews': 'Preparing the second pass',
    'RemoveBackground': 'Cutting out', 'LODTailorTheMeshTrimmer': 'Rebuilding the mesh', 'LODTailorBakeForger': 'Baking from the high-poly',
    'UnwrapMesh': 'Unwrapping', 'ImageUpscaleWithModel': 'Upscaling',
}


class Comfy:
    """One ComfyUI for this job."""

    def __enter__(self):
        for folder in (f'{OUT}/comfy', '/tmp/user', '/tmp/comfyui'):
            os.makedirs(folder, exist_ok=True)
        say('Starting ComfyUI')
        started = time.monotonic()
        logfile = open(f'{OUT}/log.txt', 'a', buffering=1)
        logfile.write('Starting ComfyUI session\n')
        self.process = subprocess.Popen([
            sys.executable, 'main.py', '--listen', '127.0.0.1', '--port', str(PORT), '--disable-auto-launch', '--preview-method', 'taesd',
            '--models-directory', '/models', '--input-directory', IN, '--output-directory', f'{OUT}/comfy', '--user-directory', '/tmp/user',
            '--temp-directory', '/tmp/comfyui', '--max-upload-size', '4096', '--log-stdout',
        ], cwd=COMFY, stdout=logfile, stderr=subprocess.STDOUT)
        logfile.close()
        deadline = time.time() + 300
        while time.time() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f'ComfyUI exited at start. {tail(f"{OUT}/log.txt")}')
            try:
                urllib.request.urlopen(f'{BASE}/system_stats', timeout=2)
                log(f'ComfyUI startup: {time.monotonic() - started:.2f}s')
                return self
            except OSError:
                time.sleep(1)
        raise RuntimeError('ComfyUI did not start in five minutes.')

    def __exit__(self, *_):
        self.process.terminate()
        try:
            self.process.wait(20)
        except subprocess.TimeoutExpired:
            self.process.kill()

    def run(self, graph):
        """Runs an API graph to its end and answers its history entry (what each node saved)."""
        return asyncio.run(self._run(graph))

    async def _run(self, graph):
        import aiohttp
        client = uuid.uuid4().hex
        total = max(len(graph), 1)
        done = 0
        prefix = graph.get('bake', {}).get('inputs', {}).get('filename_prefix') or graph.get('save', {}).get('inputs', {}).get('filename_prefix') or 'workflow'
        timed = {'UNETLoader', 'CLIPLoader', 'VAELoader', 'UltraTexLoraLoader', 'UltraTexForegroundDecoder', 'UltraTexPrep', 'UltraTexSampler', 'UltraTexRenderViews', 'UltraTexBake', 'UpscaleModelLoader', 'ImageUpscaleWithModel', 'ImageScale'}
        active = None
        def finish_node():
            nonlocal active
            if active:
                node_id, kind, started = active
                if kind in timed:
                    log(f'{prefix}: {node_id} ({kind}) {time.monotonic() - started:.2f}s')
                active = None
        async with aiohttp.ClientSession() as session:
            async with session.ws_connect(f'ws://127.0.0.1:{PORT}/ws?clientId={client}', max_msg_size=0) as socket:
                async with session.post(f'{BASE}/prompt', json={'prompt': graph, 'client_id': client}) as response:
                    body = await response.json()
                    if response.status != 200:
                        raise RuntimeError(f'ComfyUI refused the workflow: {json.dumps(body)[:1500]}')
                prompt = body['prompt_id']
                stage = 'Working'
                async for message in socket:
                    if message.type == aiohttp.WSMsgType.BINARY:
                        frame = message.data[8:]
                        path = f'{OUT}/preview.jpg'
                        with open(path, 'wb') as file:
                            file.write(frame)
                        say(preview=path)
                        continue
                    if message.type != aiohttp.WSMsgType.TEXT:
                        continue
                    event = json.loads(message.data)
                    kind, data = event.get('type'), event.get('data', {})
                    if data.get('prompt_id') not in (None, prompt):
                        continue
                    if kind == 'executing' and data.get('node'):
                        finish_node()
                        node_id = str(data['node'])
                        node = graph.get(node_id, {})
                        active = (node_id, node.get('class_type', ''), time.monotonic())
                        done += 1
                        stage = node.get('_label') or LABELS.get(node.get('class_type'), stage)
                        say(stage, done, total)
                    elif kind == 'progress':
                        say(stage, data.get('value', 0), data.get('max', 1))
                    elif kind == 'execution_error':
                        finish_node()
                        raise RuntimeError(f"{data.get('node_type')}: {data.get('exception_message')}\n{''.join(data.get('traceback', [])[-4:])}")
                    elif kind == 'execution_success' or (kind == 'executing' and data.get('node') is None):
                        finish_node()
                        break
            # ComfyUI says a prompt is done a moment before it files it in its history: a prompt that ran in half a second is asked for too soon
            for _ in range(100):
                async with session.get(f'{BASE}/history/{prompt}') as response:
                    history = await response.json()
                if prompt in history:
                    return history[prompt]
                await asyncio.sleep(0.1)
            raise RuntimeError('ComfyUI finished the prompt and kept no record of it')


def tail(path, lines=12):
    try:
        return '\n'.join(open(path, errors='replace').read().splitlines()[-lines:])
    except OSError:
        return ''


def saved(entry, node, kind='images'):
    """The files a node saved, as paths on disk."""
    files = entry.get('outputs', {}).get(str(node), {}).get(kind, [])
    return [os.path.join(OUT, 'comfy', f.get('subfolder', ''), f['filename']) for f in files]


# ---- Turnaround: the sheet cut into four views at one scale ----------------------------------------------------------------------

VIEW_NAMES = tuple(name for _, name, _, _ in VIEWS[:4])
VIEW_LABELS = tuple(label for label, _, _, _ in VIEWS[:4])


def _matte(comfy, name):
    """BiRefNet's mask of a picture in /job/in, as an array of 0..1."""
    graph = {
        '1': {'class_type': 'LoadImage', 'inputs': {'image': name}},
        '2': {'class_type': 'LoadBackgroundRemovalModel', 'inputs': {'bg_removal_name': 'birefnet.safetensors'}},
        '3': {'class_type': 'RemoveBackground', 'inputs': {'bg_removal_model': ['2', 0], 'image': ['1', 0]}},
        '4': {'class_type': 'MaskToImage', 'inputs': {'mask': ['3', 0]}},
        '5': {'class_type': 'SaveImage', 'inputs': {'images': ['4', 0], 'filename_prefix': 'mask'}},
    }
    entry = comfy.run(graph)
    return np.asarray(Image.open(saved(entry, '5')[0]).convert('L'), dtype=np.float32) / 255


def _spans(mask, threshold=0.5, gap=6, smallest=0.03):
    """The horizontal runs of the sheet that hold a figure: separate views, wider than the slivers a stray hand makes."""
    occupied = (mask > threshold).any(axis=0)
    spans, start = [], None
    for x, on in enumerate(occupied):
        if on and start is None:
            start = x
        if not on and start is not None:
            spans.append([start, x])
            start = None
    if start is not None:
        spans.append([start, len(occupied)])
    merged = []
    for span in spans:
        if merged and span[0] - merged[-1][1] <= gap:
            merged[-1][1] = span[1]
        else:
            merged.append(span)
    return [span for span in merged if span[1] - span[0] >= smallest * mask.shape[1]]


def cut(a):
    """The turnaround sheet to four cropped views with alpha, each centred, all at one scale, framed as Pixal3D's cameras expect (1/1.1 of the frame)."""
    os.makedirs(f'{OUT}/views', exist_ok=True)
    name = a.get('sheet', 'sheet.png')
    size = int(a.get('size', 1024))
    pad = float(a.get('pad', 1.1))
    sheet = Image.open(f'{IN}/{name}').convert('RGB')
    with Comfy() as comfy:
        say('Cutting out the views', 1, 3)
        mask = _matte(comfy, name)
    spans = _spans(mask)
    if len(spans) != 4:
        result({'ok': False, 'error': f'The sheet holds {len(spans)} figures instead of 4. Draw it again with another seed.'})
        return
    say('Framing the views', 2, 3)
    boxes = []
    for left, right in spans:
        rows = (mask[:, left:right] > 0.5).any(axis=1).nonzero()[0]
        columns = (mask[rows[0]:rows[-1] + 1, left:right] > 0.5).any(axis=0).nonzero()[0]
        boxes.append((left + int(columns[0]), int(rows[0]), left + int(columns[-1]) + 1, int(rows[-1]) + 1))
    longest = max(max(box[2] - box[0], box[3] - box[1]) for box in boxes)
    scale = (size / pad) / longest
    # the matte runs a little past the figure, and a bright background comes along as a pale rim that the texture would bake: the edge comes in by a couple of pixels
    from scipy import ndimage
    alpha = Image.fromarray((ndimage.grey_erosion(mask, size=(5, 5)) * 255).astype(np.uint8))
    views = []
    for (box, file, label) in zip(boxes, VIEW_NAMES, VIEW_LABELS):
        width, height = box[2] - box[0], box[3] - box[1]
        rgba = Image.merge('RGBA', (*sheet.crop(box).split(), alpha.crop(box)))
        rgba = rgba.resize((max(1, round(width * scale)), max(1, round(height * scale))), Image.LANCZOS)
        canvas = Image.new('RGBA', (size, size), (0, 0, 0, 0))
        canvas.paste(rgba, ((size - rgba.width) // 2, (size - rgba.height) // 2))
        canvas.save(f'{OUT}/views/{file}')
        views.append({'file': f'views/{file}', 'label': label, 'width': width, 'height': height})
    heights = [view['height'] for view in views]
    agreement = min(heights) / max(heights)
    problems = [] if agreement > 0.93 else [f'The views differ in height by {round((1 - agreement) * 100)}%: the figure is not at one scale across the sheet.']
    result({'files': {label: f'views/{file}' for file, label in zip(VIEW_NAMES, VIEW_LABELS)}, 'metrics': {'scale': scale, 'heightAgreement': round(agreement, 3), 'problems': problems, 'views': views}})


def _facing(mask):
    """Which way a figure seen from the side looks, by its feet: the toes reach past the ankles. +1 to the right of the picture, -1 to the left, 0 when it cannot be told."""
    solid = mask > 0.5
    height = solid.shape[0]
    def middle(row_from, row_to):
        columns = solid[row_from:row_to].any(axis=0).nonzero()[0]
        return (columns[0] + columns[-1]) / 2 if len(columns) else None
    feet, shins = middle(int(height * 0.975), height), middle(int(height * 0.8), int(height * 0.9))
    if feet is None or shins is None or abs(feet - shins) < height * 0.004:
        return 0
    return 1 if feet > shins else -1


def frame_views(a):
    """Four separate pictures (the Multiple-Angles LoRA's views, one each) cut out and framed the way the sheet's are: each centred, all at one scale, 1/1.1 of the frame."""
    os.makedirs(f'{OUT}/views', exist_ok=True)
    size = int(a.get('size', 1024))
    pad = float(a.get('pad', 1.1))
    names = ('front.png', 'left.png', 'back.png', 'right.png')
    masks = []
    with Comfy() as comfy:
        for index, name in enumerate(names):
            say('Cutting out the views', index, 4)
            masks.append(_matte(comfy, name))
    boxes = []
    for mask in masks:
        rows = (mask > 0.5).any(axis=1).nonzero()[0]
        columns = (mask > 0.5).any(axis=0).nonzero()[0]
        if not len(rows) or not len(columns):
            result({'ok': False, 'error': 'A view came back empty. Draw it again with another seed.'})
            return
        boxes.append((int(columns[0]), int(rows[0]), int(columns[-1]) + 1, int(rows[-1]) + 1))
    heights = [box[3] - box[1] for box in boxes]
    # these pictures were drawn apart and frame the figure each their own way: all go to one height, the widest setting how tall that can be
    tallest = (size / pad) / max(max((box[2] - box[0]) / (box[3] - box[1]), 1.0) for box in boxes)
    files = {}
    mirrored = []
    for box, mask, name, file, label in zip(boxes, masks, names, VIEW_NAMES, VIEW_LABELS):
        picture = Image.open(f'{IN}/{name}').convert('RGB')
        from scipy import ndimage
        alpha = Image.fromarray((ndimage.grey_erosion(mask, size=(5, 5)) * 255).astype(np.uint8))
        rgba = Image.merge('RGBA', (*picture.crop(box).split(), alpha.crop(box)))
        # the side views look opposite ways: the camera on the person's left sees the face turned to the left of the picture, as the sheet draws it and Pixal3D's cameras read it. A model that draws both sides alike gets one mirrored
        if label in ('left', 'right'):
            facing = _facing(mask[box[1]:box[3], box[0]:box[2]])
            if facing and (facing > 0) == (label == 'left'):
                rgba = rgba.transpose(Image.FLIP_LEFT_RIGHT)
                mirrored.append(label)
        scale = tallest / rgba.height
        rgba = rgba.resize((max(1, round(rgba.width * scale)), max(1, round(rgba.height * scale))), Image.LANCZOS)
        canvas = Image.new('RGBA', (size, size), (0, 0, 0, 0))
        canvas.paste(rgba, ((size - rgba.width) // 2, (size - rgba.height) // 2))
        canvas.save(f'{OUT}/views/{file}')
        files[label] = f'views/{file}'
    sheet = Image.new('RGB', (size * 4 // 2, size // 2), (0, 0, 0))
    for index, file in enumerate(VIEW_NAMES):
        view = Image.open(f'{OUT}/views/{file}').convert('RGBA').resize((size // 2, size // 2))
        sheet.paste(view, (index * size // 2, 0), view)
    sheet.save(f'{OUT}/sheet.png')
    files['sheet'] = 'sheet.png'
    result({'files': files, 'metrics': {'scale': tallest / max(heights), 'heightAgreement': round(min(heights) / max(heights), 3), 'mirrored': mirrored}})


def _fine_alpha(comfy, name, floor=True):
    """A figure on white, cut for its fingers. BiRefNet reads a picture at 1024, so at 2K it blurs thin things and webs the gaps between fingers: it only decides the middle of the figure and how far out to look. Past that the
    edge comes from the picture itself (`_edge_alpha`)."""
    return _edge_alpha(_matte(comfy, name), np.asarray(Image.open(f'{IN}/{name}').convert('RGB'), dtype=np.float32) / 255, floor)


def _edge_alpha(mask, picture, floor=True):
    """The alpha of a figure from a rough matte (0..1) and its picture (0..1 RGB): skin against a plain background is plain to see. With `floor`, pale neutral pixels low down are a floor shadow, not a
    person (a standing figure; a portrait has no floor, its shoulders run out of the frame)."""
    from scipy import ndimage
    if mask.shape != picture.shape[:2]:
        mask = np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).resize(picture.shape[1::-1], Image.BILINEAR), dtype=np.float32) / 255
    unit = max(picture.shape[:2]) / 2048
    # the background is seldom pure white: a drawing can come back cream or softly vignetted, and against pure white all of it would count as figure, a halo around the body. So the edge is read against what is really around the figure
    outside = ~ndimage.binary_dilation(mask > 0.25, iterations=max(int(40 * unit), 4))
    back = np.ones(3, dtype=np.float32)
    if outside.any():
        back = np.median(picture[outside], axis=0)
        reach = ndimage.gaussian_filter(outside.astype(np.float32), 60 * unit)[..., None]
        local = np.stack([ndimage.gaussian_filter(picture[..., channel] * outside, 60 * unit) for channel in range(3)], axis=-1) / np.maximum(reach, 1e-3)
        back = np.where(reach > 0.02, local, back)
    far = np.clip((np.abs(back - picture).max(axis=-1) - 0.03) / 0.05, 0, 1)
    around = ndimage.binary_dilation(mask > 0.25, iterations=max(int(14 * unit), 2))
    middle = ndimage.binary_erosion(mask > 0.9, iterations=max(int(8 * unit), 1))
    rows = np.nonzero(around.any(axis=1))[0]
    if floor and len(rows):
        low = rows[-1] - int(0.12 * (rows[-1] - rows[0]))
        spread, light = picture.max(axis=-1) - picture.min(axis=-1), picture.mean(axis=-1)
        grey = ((spread < 0.035) & (light > 0.45)) | ((spread < 0.09) & (light > 0.72))
        far[low:] *= ~grey[low:]
        middle[low:] &= ~grey[low:]
    alpha = np.maximum(far * around, middle.astype(np.float32))
    # what stands apart from the figure is a stray; the edge comes in by a pixel, off the white
    labels, count = ndimage.label(alpha > 0.5)
    if count > 1:
        sizes = ndimage.sum(np.ones_like(labels), labels, range(1, count + 1))
        keep = np.isin(labels, [index + 1 for index, area in enumerate(sizes) if area >= 0.002 * sizes.max()])
        alpha = alpha * ndimage.binary_dilation(keep, iterations=2)
    alpha = ndimage.grey_erosion(alpha, size=(3, 3))
    return ndimage.gaussian_filter(alpha, 0.7)


def orbit_matte(a):
    """Cut estimated orbit views without changing any pixel coordinates."""
    with open(f'{IN}/cameras.json') as file:
        cameras = json.load(file)
    views = [item for item in cameras.get('views', []) if item.get('selected')]
    if not views or not any(item.get('frame') == 0 for item in views):
        return result({'ok': False, 'error': 'Camera estimates must select the original frame zero.'})
    os.makedirs(f'{OUT}/views', exist_ok=True)
    files = {}
    with Comfy() as comfy:
        for index, view in enumerate(views):
            frame = int(view['frame'])
            name = f'frame{frame:03}.png'
            picture = Image.open(f'{IN}/frames/{name}').convert('RGB')
            if picture.width != picture.height:
                raise ValueError('Orbit frames must retain their original square canvas.')
            say('Cutting orbit frames', index, len(views))
            alpha = _matte(comfy, f'frames/{name}')
            if alpha.shape != (picture.height, picture.width):
                alpha = np.asarray(Image.fromarray((np.clip(alpha, 0, 1) * 255).astype(np.uint8)).resize(picture.size, Image.Resampling.BILINEAR), dtype=np.float32) / 255
            rgba = picture.convert('RGBA')
            rgba.putalpha(Image.fromarray((np.clip(alpha, 0, 1) * 255).astype(np.uint8)))
            target = f'views/{name}'
            rgba.save(f'{OUT}/{target}')
            files[f'frame{frame}'] = target
    result({'files': files, 'metrics': {'frames': [int(view['frame']) for view in views], 'framing': 'original pixels; alpha only', 'matte': 'BiRefNet'}})


def orbit_adherence(a):
    """Compare generated silhouettes to selected guide silhouettes in the same canvas."""
    from PIL import ImageDraw
    indices = list(range(0, 73, 6))
    rows, tiles = [], []
    with Comfy() as comfy:
        for order, index in enumerate(indices):
            say('Checking depth-guide adherence', order, len(indices))
            image = Image.open(f'{IN}/frames/frame{index:03}.png').convert('RGB')
            guide = Image.open(f'{IN}/guides/depth{index:03}.png').convert('L')
            if image.size != guide.size:
                if image.width * guide.height != image.height * guide.width:
                    raise ValueError('Generated and guide frames must retain the same canvas aspect ratio.')
                guide = Image.fromarray((np.asarray(guide) >= 16).astype(np.uint8) * 255).resize(image.size, Image.Resampling.NEAREST)
            alpha = _matte(comfy, f'frames/frame{index:03}.png')
            if alpha.shape != (image.height, image.width):
                alpha = np.asarray(Image.fromarray((np.clip(alpha, 0, 1) * 255).astype(np.uint8)).resize(image.size, Image.Resampling.BILINEAR), dtype=np.float32) / 255
            actual = alpha >= 0.5
            target = np.asarray(guide) >= 16
            union = np.count_nonzero(actual | target)
            intersection = np.count_nonzero(actual & target)
            rows.append({'frame': index, 'silhouetteIoU': float(intersection / union) if union else 0.0,
                         'guideCovered': float(intersection / max(np.count_nonzero(target), 1)),
                         'outputCovered': float(intersection / max(np.count_nonzero(actual), 1))})
            # Red outlines indicate the guide; cyan outlines the generated matte.
            from scipy import ndimage
            picture = np.asarray(image).copy()
            picture[ndimage.binary_dilation(target, iterations=2) ^ ndimage.binary_erosion(target, iterations=2)] = [255, 60, 60]
            picture[ndimage.binary_dilation(actual, iterations=2) ^ ndimage.binary_erosion(actual, iterations=2)] = [40, 220, 255]
            tile = Image.fromarray(picture).resize((256, 256), Image.Resampling.LANCZOS)
            tiles.append(tile)
    canvas = Image.new('RGB', (4 * 256, ((len(tiles) + 3) // 4) * 280), 'white')
    draw = ImageDraw.Draw(canvas)
    for index, tile in enumerate(tiles):
        x, y = (index % 4) * 256, (index // 4) * 280
        canvas.paste(tile, (x, y))
        draw.text((x + 4, y + 258), f"frame {indices[index]:03}  IoU {rows[index]['silhouetteIoU']:.3f}", fill='black')
    canvas.save(f'{OUT}/adherence.jpg', quality=95)
    data = {'method': 'BiRefNet output matte compared to whole-canvas-resized rendered depth foreground', 'sampleFrames': indices,
            'note': 'Silhouette agreement does not verify identity, fine geometry, camera poses or static content.', 'frames': rows}
    with open(f'{OUT}/adherence.json', 'w') as file:
        json.dump(data, file, indent=2)
    scores = [row['silhouetteIoU'] for row in rows]
    result({'files': {'adherence': 'adherence.jpg', 'adherenceData': 'adherence.json'},
            'metrics': {'guideAdherence': {'sampleFrames': indices, 'medianSilhouetteIoU': float(np.median(scores)), 'minSilhouetteIoU': min(scores), 'geometryVerified': False}}})


def _small_view(picture, alpha, size):
    """A 2K view brought down to what Pixal3D reads, without the white of the background creeping in along the edges: the pixels of the edge were drawn half background, so they take the colour of the nearest one fully inside."""
    from scipy import ndimage
    pixels = np.asarray(picture, dtype=np.float32) / 255
    inside = ndimage.binary_erosion(alpha >= 0.98, iterations=2)
    if inside.any():
        pixels = pixels[tuple(ndimage.distance_transform_edt(~inside, return_distances=False, return_indices=True))]
    rgb = pixels * alpha[..., None]
    def down(values):
        return np.stack([np.asarray(Image.fromarray(values[..., k], mode='F').resize((size, size), Image.LANCZOS)) for k in range(values.shape[-1])], axis=-1)
    small, little = down(rgb), np.clip(down(alpha[..., None]), 0, 1)
    colour = np.clip(small / np.maximum(little, 1e-3), 0, 1)
    return Image.fromarray((np.dstack([colour, little]) * 255 + 0.5).astype(np.uint8), 'RGBA')


def _shadows_up(view):
    """What Pixal3D reads: dark hair and cloth with their shadows lifted. Flat black says nothing about its own shape, and with nothing to read from behind, the front view's features land on the back of the head as a ghost of the face."""
    pixels = np.asarray(view, dtype=np.float32) / 255
    rgb, alpha = pixels[..., :3], pixels[..., 3:]
    light = (rgb * np.array([0.299, 0.587, 0.114], dtype=np.float32)).sum(axis=-1, keepdims=True)
    bright = np.clip((light - 0.25) / 0.35, 0, 1)
    bright = bright * bright * (3 - 2 * bright)
    lifted = light + (np.power(light, 0.45) - light) * (1 - bright)
    rgb = np.clip(rgb * lifted / np.maximum(light, 0.01), 0, 1)
    return Image.fromarray((np.dstack([rgb, alpha]) * 255 + 0.5).astype(np.uint8), 'RGBA')


def hero_frame(a):
    """The hero as the front view of Pixal3D's rig: cut out and scaled so its longest side fills 1/1.1 of a 2K frame, on white for Qwen, with its alpha, and small with alpha for a quick 3D guess."""
    size = int(a.get('size', 2048))
    pad = float(a.get('pad', 1.1))
    with Comfy() as comfy:
        say('Cutting out the hero', 0, 2)
        alpha = _fine_alpha(comfy, a.get('hero', 'hero.png'))
    picture = Image.open(f"{IN}/{a.get('hero', 'hero.png')}").convert('RGB')
    rows, columns = (alpha > 0.5).any(axis=1).nonzero()[0], (alpha > 0.5).any(axis=0).nonzero()[0]
    if not len(rows):
        result({'ok': False, 'error': 'No figure was found in the hero.'})
        return
    box = (int(columns[0]), int(rows[0]), int(columns[-1]) + 1, int(rows[-1]) + 1)
    scale = (size / pad) / max(box[2] - box[0], box[3] - box[1])
    width, height = round((box[2] - box[0]) * scale), round((box[3] - box[1]) * scale)
    at = ((size - width) // 2, (size - height) // 2)
    matte = Image.fromarray((alpha[box[1]:box[3], box[0]:box[2]] * 255).astype(np.uint8)).resize((width, height), Image.LANCZOS)
    cut = picture.crop(box).resize((width, height), Image.LANCZOS)
    canvas, whole = Image.new('RGB', (size, size), (255, 255, 255)), Image.new('L', (size, size), 0)
    canvas.paste(cut, at, matte)
    whole.paste(matte, at)
    canvas.save(f'{OUT}/front.png')
    whole.save(f'{OUT}/front_alpha.png')
    _small_view(canvas, np.asarray(whole, dtype=np.float32) / 255, 1024).save(f'{OUT}/view.png')
    result({'files': {'frontFramed': 'front.png', 'frontAlpha': 'front_alpha.png', 'proxyView': 'view.png'}, 'metrics': {'heroScale': round(scale, 4), 'heroBox': list(box)}})


def view_matte(a):
    """The views cut out and brought to Pixal3D's size. Each drawn view is first set onto its guide: its height and feet to the guide's, as a picture can drift a little from the guess it was drawn from, and the rig needs one scale.
    With `bust`, the head's ring (`bust_matte`): set by its head, there are no feet."""
    if a.get('bust'):
        return bust_matte(a)
    from scipy import ndimage
    os.makedirs(f'{OUT}/views', exist_ok=True)
    os.makedirs(f'{OUT}/references', exist_ok=True)
    size = int(a.get('size', 1024))
    extra = tuple((label, name) for label, name, _, _ in VIEWS[4:]) if a.get('diagonals') else ()
    labels = dict(zip(VIEW_LABELS, VIEW_NAMES)) | dict(extra)
    view_labels = tuple(labels)
    views, problems, redraw, shown = [], [], [], {}
    with Comfy() as comfy:
        for index, label in enumerate(view_labels):
            say('Cutting out the views', index, len(view_labels))
            guide = np.asarray(Image.open(f'{IN}/guide_{label}.png').convert('L'), dtype=np.float32) / 255 > 0.05
            picture = Image.open(f'{IN}/{label}.png').convert('RGB')
            stray = 0.0
            if label == 'front':
                alpha = np.asarray(Image.open(f'{IN}/front_alpha.png').convert('L'), dtype=np.float32) / 255
            else:
                alpha = _fine_alpha(comfy, f'{label}.png')
                # a view drawn at another size than its guide is brought to the guide's first: they share one frame, only the pixel count differs
                if picture.size != guide.shape[::-1]:
                    picture = picture.resize(guide.shape[::-1], Image.LANCZOS)
                    alpha = np.asarray(Image.fromarray((np.clip(alpha, 0, 1) * 255).astype(np.uint8)).resize(guide.shape[::-1], Image.LANCZOS), dtype=np.float32) / 255
                rows, columns = (alpha > 0.5).any(axis=1).nonzero()[0], (alpha > 0.5).any(axis=0).nonzero()[0]
                guide_rows, guide_columns = guide.any(axis=1).nonzero()[0], guide.any(axis=0).nonzero()[0]
                if not len(rows) or not len(guide_rows):
                    result({'ok': False, 'error': f'The {label} view came back empty. Draw it again with another seed.'})
                    return
                scale = np.clip((guide_rows[-1] - guide_rows[0]) / max(rows[-1] - rows[0], 1), 0.85, 1.15)
                # the picture is scaled about the guide's feet and centre line, the line through the legs: an arm drawn out to one side says nothing about where the body stands
                def legs_middle(solid, tops):
                    across = solid[(tops[0] + tops[-1]) // 2:].any(axis=0).nonzero()[0]
                    return (across[0] + across[-1]) / 2
                x0 = legs_middle(alpha > 0.5, rows)
                shift_x = legs_middle(guide, guide_rows) - x0 * scale
                shift_y = guide_rows[-1] - rows[-1] * scale
                inverse = (1 / scale, 0, -shift_x / scale, 0, 1 / scale, -shift_y / scale)
                w, h = picture.size
                picture = picture.transform((w, h), Image.AFFINE, inverse, Image.BICUBIC, fillcolor=(255, 255, 255))
                alpha = np.asarray(Image.fromarray((alpha * 255).astype(np.uint8)).transform((w, h), Image.AFFINE, inverse, Image.BICUBIC, fillcolor=0), dtype=np.float32) / 255
                # what lies well outside the guide's outline contradicts the other views, and Pixal3D would build it: a hand drawn behind a head, a shadow
                allowed = ndimage.binary_dilation(guide, iterations=max(int(a.get('guideMargin', 24)), 1))
                stray = float(((alpha > 0.5) & ~allowed).sum() / max(guide.sum(), 1))
                alpha = alpha * ndimage.gaussian_filter(allowed.astype(np.float32), 2)
            solid = alpha > 0.5
            overlap = float((solid & guide).sum() / max((solid | guide).sum(), 1))
            rows = solid.any(axis=1).nonzero()[0]
            views.append({'label': label, 'file': f'views/{labels[label]}', 'height': int(rows[-1] - rows[0]), 'guideOverlap': round(overlap, 3), 'strayShare': round(stray, 3)})
            if overlap < 0.72 or stray > float(a.get('strayLimit', 0.04)):
                problems.append(f'The {label} view strays from its guide (overlap {overlap:.2f}, {stray * 100:.0f}% of it drawn outside): draw it again with another seed.')
                if label != 'front':
                    redraw.append(label)
            reference = _small_view(picture, alpha, int(a.get('referenceSize', 2048)))
            reference.save(f"{OUT}/references/{labels[label]}")
            shown[label] = _small_view(picture, alpha, size)
            _shadows_up(shown[label]).save(f"{OUT}/views/{labels[label]}")
    heights = [view['height'] for view in views]
    files = _matte_files(labels, view_labels, shown, size)
    result({'files': files, 'metrics': {'heightAgreement': round(min(heights) / max(heights), 3), 'problems': problems, 'redraw': redraw, 'views': views}})


def _matte_files(labels, view_labels, shown, size):
    """The sheet of the cut-out views in the person's own colours, and the files a matte names."""
    sheet = Image.new('RGB', (size * 2, ((len(view_labels) + 3) // 4) * (size // 2)), (128, 128, 128))
    files = {label: f'views/{name}' for label, name in labels.items()}
    files.update({f'reference{label[0].upper()}{label[1:]}': f'references/{name}' for label, name in labels.items()})
    for index, label in enumerate(view_labels):
        view = shown[label].resize((size // 2, size // 2), Image.LANCZOS)
        sheet.paste(view, ((index % 4) * size // 2, (index // 4) * size // 2), view)
    sheet.save(f'{OUT}/sheet.png')
    files['sheet'] = 'sheet.png'
    return files


# ---- The head ring: the bust grow_bust cut from the guess, drawn from the portrait -----------------------------------------------------
# The bust stands in the unit frame (its box's middle at the origin, its longest side 1/1.1), rendered by `blender guides` as any guess is
# (times its alignedScale, 1.1, about the origin), so the ten cameras see it as they see a whole figure. Its neck (bust.json, in the guess's
# frame) says where the head ends in each guide: everything here is fitted and measured above that line only, since below it the portrait's
# shoulders run out of its frame and the bust's are cut by the op's planes.

def _render_point(facts, point):
    """A point of the guess's frame in the frame the guides are rendered in (glTF axes: +Y up, front +Z): the unit frame times the renderer's scale."""
    similarity, aligned = facts['similarity'], float(facts['frame']['alignedScale'])
    return [(float(p) - float(t)) / float(similarity['scale']) * aligned for p, t in zip(point, similarity['translation'])]


def _project(point, azimuth, elevation, size):
    """Where a point (render frame, glTF axes) lands in a square view of the rig `size` pixels wide: (column, row), rows from the top."""
    x, y, z = point
    world = np.array([x, -z, y, 1.0])  # the cameras are written for Blender's Z up; its glTF import turns (x, y, z) to (x, -z, y)
    seen = np.linalg.inv(np.array(camera_transform(azimuth, elevation))) @ world
    half = math.tan(FOV / 2)
    return ((seen[0] / -seen[2] / half * 0.5 + 0.5) * size, (0.5 - seen[1] / -seen[2] / half * 0.5) * size)


def _neck_rows(facts, size, side_elevation=0):
    """Each camera's row of the bust's neck (its least section's middle), the line the head ends at."""
    neck = facts['measured']['neck']
    point = _render_point(facts, (neck['x'], neck['y'], neck['z']))
    return {label: _project(point, azimuth, elevation, size)[1] for label, _, azimuth, elevation in views_with(side_elevation)}


def _resized(solid, height, width):
    return np.asarray(Image.fromarray(solid.astype(np.uint8) * 255).resize((max(width, 1), max(height, 1)), Image.BILINEAR)) > 127


def _fit_pass(solid, head, neck, scales):
    """One pass of the fit: for each scale every shift at once (the overlap of two masks over all shifts is one correlation). `head` is the guide
    above its neck row `neck`, both at this pass's size."""
    from scipy.signal import fftconvolve
    total = float(head.sum())
    best = (-1.0, 1.0, 0.0, 0.0)
    for scale in scales:
        mask = _resized(solid, round(solid.shape[0] * scale), round(solid.shape[1] * scale)).astype(np.float32)
        h, w = mask.shape
        both = np.rint(fftconvolve(head, mask[::-1, ::-1], mode='full'))
        # the picture's own area above the neck line at each vertical shift (its rows that land above the line and inside the frame)
        rows = np.concatenate([[0.0], np.cumsum(mask.sum(axis=1))])
        shifts = np.arange(both.shape[0]) - (h - 1)
        top, bottom = np.clip(-shifts, 0, h), np.clip(neck - shifts, 0, h)
        mine = np.maximum(rows[np.maximum(bottom, top)] - rows[top], 0)
        overlap = both / np.maximum(mine[:, None] + total - both, 1)
        at = np.unravel_index(int(np.argmax(overlap)), overlap.shape)
        if overlap[at] > best[0]:
            best = (float(overlap[at]), float(scale), float(at[1] - (w - 1)), float(at[0] - (h - 1)))
    return best


def _fit_head(solid, guide, neck_row, low=0.3, high=1.6):
    """The scale and shift (guide = scale × picture + shift, in the guide's pixels) that best lay a picture's figure over a guide's above the
    neck line: the overlap of the two outlines there (shared over joined), the most of it. No rotation (the portrait's eye line is level by
    the design's own check) and no face points (a face need not be human). Coarse over the whole range of scales at 512 px, then fine at 1024.
    Returns {scale, shift, overlap} with the overlap measured at the guide's own size."""
    guide = np.asarray(guide, bool)
    size = guide.shape[0]
    coarse, fine = 512 / size, 1024 / size
    def head_at(factor):
        mask = _resized(guide, round(guide.shape[0] * factor), round(guide.shape[1] * factor)).astype(np.float32)
        line = min(max(int(round(neck_row * factor)), 0), mask.shape[0])
        mask[line:] = 0
        return mask, line
    ratio = size / max(solid.shape)  # the picture is brought to the guide's size before it is scaled, so a scale of 1 is the same pixel count
    picture = _resized(solid, round(solid.shape[0] * ratio), round(solid.shape[1] * ratio))
    _, scale, _, _ = _fit_pass(_resized(picture, round(picture.shape[0] * coarse), round(picture.shape[1] * coarse)), *head_at(coarse), np.geomspace(low, high, 48))
    _, scale, x, y = _fit_pass(_resized(picture, round(picture.shape[0] * fine), round(picture.shape[1] * fine)), *head_at(fine), np.clip(scale * np.linspace(0.96, 1.04, 17), low, high))
    scale, shift = scale * ratio, (x / fine, y / fine)
    placed = _placed(solid.astype(np.float32), scale, shift, guide.shape) > 0.5
    return {'scale': scale, 'shift': list(shift), **_head_overlap(placed, guide, neck_row)}


def _placed(values, scale, shift, shape, fill=0):
    """A picture (2D array, or an RGB image) scaled and shifted into a frame of `shape` (guide = scale × picture + shift)."""
    inverse = (1 / scale, 0, -shift[0] / scale, 0, 1 / scale, -shift[1] / scale)
    if isinstance(values, Image.Image):
        return values.transform(shape[::-1], Image.AFFINE, inverse, Image.BICUBIC, fillcolor=fill)
    return np.asarray(Image.fromarray(np.asarray(values, np.float32), mode='F').transform(shape[::-1], Image.AFFINE, inverse, Image.BILINEAR, fillcolor=fill))


def _head_overlap(solid, guide, neck_row, margin=0):
    """Above the neck line: the overlap of a figure with its guide (shared over joined), the share of the guide's head the figure covers, and the share
    of the figure's head drawn outside the guide grown by `margin` pixels, over the guide's head (as the body's stray is counted)."""
    from scipy import ndimage
    rows = np.arange(guide.shape[0])[:, None] < neck_row
    figure, head = solid & rows, guide & rows
    allowed = ndimage.binary_dilation(guide, iterations=margin) if margin else guide
    total = max(int(head.sum()), 1)
    return {'overlap': round(float((figure & head).sum() / max((figure | head).sum(), 1)), 3), 'covered': round(float((figure & head).sum() / total), 3),
            'stray': round(float((figure & ~allowed).sum() / total), 3)}


def _fit_picture(picture, guide, solid, neck_row, path, size=1024):
    """The fit to look at: the framed picture, the guide's outline (blue) and the picture's (orange) over it, the neck line dashed."""
    from scipy import ndimage
    canvas = np.asarray(picture.convert('RGB'), dtype=np.float32)
    for mask, colour in ((guide, (40, 120, 255)), (solid, (255, 140, 0))):
        edge = mask & ~ndimage.binary_erosion(mask, iterations=3)
        canvas[edge] = colour
    line = int(round(neck_row))
    if 0 <= line < canvas.shape[0]:
        canvas[max(line - 2, 0):line + 2, (np.arange(canvas.shape[1]) // 24) % 2 == 0] = (220, 30, 30)
    Image.fromarray(canvas.astype(np.uint8)).resize((size, size), Image.LANCZOS).save(path)


def _frame_portrait(picture, alpha, guide, neck, render=None, margin=48, feather=64):
    """The portrait placed on the bust's front guide (`_fit_head`), on white: above the neck as drawn; below it kept only inside the guide grown by `margin`
    (its shoulders run out of its frame, the bust's are cut by the op's planes), and where the portrait has run out (its frame's bottom edge, faded over
    `feather` pixels) the bust's own colour render from the same camera, when given, fills the guide, toned to the portrait where both show the body,
    so the front is one whole figure as the other cameras' renders are. Returns (canvas RGB, alpha 0..1, fit)."""
    from scipy import ndimage
    size = guide.shape[0]
    fit = _fit_head(alpha > 0.5, guide, neck)
    matte = np.clip(_placed(alpha, fit['scale'], fit['shift'], guide.shape), 0, 1)
    rows = np.arange(size, dtype=np.float32)[:, None]
    below = rows >= neck
    soft = ndimage.gaussian_filter(ndimage.binary_dilation(guide, iterations=max(margin, 1)).astype(np.float32), 2)
    matte = np.where(below, matte * soft, matte)
    placed = np.asarray(_placed(picture, fit['scale'], fit['shift'], guide.shape, (255, 255, 255)), dtype=np.float32)
    if render is not None:
        bottom = fit['shift'][1] + fit['scale'] * alpha.shape[0]
        matte = np.where(below, matte * np.clip((bottom - rows) / feather, 0, 1), matte)
        body = np.where(below, ndimage.gaussian_filter(guide.astype(np.float32), 1), 0)
        colours = np.asarray(render.convert('RGB').resize((size, size), Image.LANCZOS), dtype=np.float32)
        # the guess was painted darker or lighter than the portrait is drawn: the render is toned to the portrait where both show the body below the neck
        both = below[:, 0][:, None] & (matte > 0.9) & guide
        if both.sum() >= 400:
            colours = colours * np.clip(placed[both].mean(axis=0) / np.maximum(colours[both].mean(axis=0), 1.0), 0.5, 2.0)
        whole = np.maximum(matte, body)
        mixed = (placed * matte[..., None] + colours * (body * (1 - matte))[..., None]) / np.maximum(whole, 1e-3)[..., None]
        placed, matte = np.where(whole[..., None] > 0, mixed, placed), whole
    canvas = placed * matte[..., None] + 255 * (1 - matte[..., None])
    return Image.fromarray(np.clip(canvas + 0.5, 0, 255).astype(np.uint8)), matte, fit


def portrait_frame(a):
    """The portrait as the front camera sees the bust (`_frame_portrait`): cut out and placed (scale and shift) so its head lies on the bust's front guide,
    fitted by the outlines above the neck. Writes what `hero-frame` writes (front.png 2K on white, front_alpha.png, view.png at 1024) and fit.png, the fit to
    look at. Inputs: the portrait, the bust's front guide and its colour render (`guide_front.png`, `color_front.png`), and `bust.json` (where the neck is)."""
    size = int(a.get('size', 2048))
    facts = json.load(open(f"{IN}/bust.json"))  # the bust's facts, always sent by this name (`bust` is view-matte's switch for the head ring, not a file)
    guide = np.asarray(Image.open(f"{IN}/{a.get('guide', 'guide_front.png')}").convert('L').resize((size, size), Image.BILINEAR), dtype=np.float32) / 255 > 0.05
    render_path = f"{IN}/{a.get('render', 'color_front.png')}"
    render = Image.open(render_path) if os.path.exists(render_path) else None
    name = a.get('portrait', 'portrait.png')
    with Comfy() as comfy:
        say('Cutting out the portrait', 0, 3)
        alpha = _fine_alpha(comfy, name, floor=False)
    picture = Image.open(f'{IN}/{name}').convert('RGB')
    if not (alpha > 0.5).any() or not guide.any():
        result({'ok': False, 'error': 'No figure was found in the portrait.' if guide.any() else 'The bust\'s front guide is empty.'})
        return
    neck = _neck_rows(facts, size)['front']
    say('Fitting the portrait to the bust', 1, 3)
    canvas, matte, fit = _frame_portrait(picture, alpha, guide, neck, render, int(a.get('guideMargin', 48)))
    say('Framing the portrait', 2, 3)
    canvas.save(f'{OUT}/front.png')
    Image.fromarray((matte * 255 + 0.5).astype(np.uint8)).save(f'{OUT}/front_alpha.png')
    _small_view(canvas, matte, 1024).save(f'{OUT}/view.png')
    _fit_picture(canvas, guide, _placed(alpha, fit['scale'], fit['shift'], guide.shape) > 0.5, neck, f'{OUT}/fit.png')
    log(f"The portrait at {fit['scale']:.3f} times, shifted {fit['shift'][0]:.0f}, {fit['shift'][1]:.0f} px: above the neck it overlaps the bust's front guide {fit['overlap']:.3f} and covers {fit['covered'] * 100:.0f}% of it")
    result({'files': {'frontFramed': 'front.png', 'frontAlpha': 'front_alpha.png', 'proxyView': 'view.png', 'fit': 'fit.png'},
            'metrics': {'fit': {'scale': round(fit['scale'], 5), 'shift': [round(v, 2) for v in fit['shift']], 'overlap': fit['overlap'], 'covered': fit['covered'], 'stray': fit['stray'],
                                'neckRow': round(neck, 1), 'size': size, 'filled': render is not None}}})


def bust_matte(a):
    """`view-matte` for the bust's ring: each drawn view set onto its guide by its head (scale and shift fitted to the guide's outline above the neck, the
    scale within `scaleRange` of the guide's: the view was drawn over that guide's render, a bust has no feet to stand on), what lies outside the guide grown by
    `guideMargin` cut away, kept at 2048 in its own colours and at 1024 with its shadows lifted, as the body's views are. Measured above the neck, where the head
    is: the overlap with the guide (shared over joined), and the share drawn outside the grown guide. The front is the framed portrait, set already."""
    from scipy import ndimage
    os.makedirs(f'{OUT}/views', exist_ok=True)
    os.makedirs(f'{OUT}/references', exist_ok=True)
    size = int(a.get('size', 1024))
    margin = max(int(a.get('guideMargin', 48)), 1)
    low, high = (float(value) for value in a.get('scaleRange', (0.85, 1.18)))
    facts = json.load(open(f"{IN}/bust.json"))  # the bust's facts, always sent by this name (`bust` is view-matte's switch for the head ring, not a file)
    labels = {label: name for label, name, _, _ in VIEWS}
    view_labels = tuple(labels)
    views, shown = [], {}
    with Comfy() as comfy:
        for index, label in enumerate(view_labels):
            say('Cutting out the head\'s views', index, len(view_labels))
            guide = np.asarray(Image.open(f'{IN}/guide_{label}.png').convert('L'), dtype=np.float32) / 255 > 0.05
            neck = _neck_rows(facts, guide.shape[0], float(a.get('sideElevation', 0)))[label]
            picture = Image.open(f'{IN}/{label}.png').convert('RGB')
            if label == 'front':
                alpha = np.asarray(Image.open(f'{IN}/front_alpha.png').convert('L'), dtype=np.float32) / 255
                fit = {'scale': 1.0, 'shift': [0.0, 0.0]}
            else:
                alpha = _fine_alpha(comfy, f'{label}.png', floor=False)
                if picture.size != guide.shape[::-1]:
                    picture = picture.resize(guide.shape[::-1], Image.LANCZOS)
                    alpha = np.asarray(Image.fromarray((np.clip(alpha, 0, 1) * 255).astype(np.uint8)).resize(guide.shape[::-1], Image.LANCZOS), dtype=np.float32) / 255
                if not (alpha > 0.5).any() or not guide.any():
                    result({'ok': False, 'error': f'The {label} view of the head came back empty. Draw it again with another seed.'})
                    return
                fit = _fit_head(alpha > 0.5, guide, neck, low, high)
                picture = _placed(picture, fit['scale'], fit['shift'], guide.shape, (255, 255, 255))
                alpha = np.clip(_placed(alpha, fit['scale'], fit['shift'], guide.shape), 0, 1)
            measured = _head_overlap(alpha > 0.5, guide, neck, margin)
            allowed = ndimage.binary_dilation(guide, iterations=margin)
            alpha = alpha * ndimage.gaussian_filter(allowed.astype(np.float32), 2)
            rows = ((alpha > 0.5) & (np.arange(guide.shape[0])[:, None] < neck)).any(axis=1).nonzero()[0]
            views.append({'label': label, 'file': f'views/{labels[label]}', 'height': int(round(neck - rows[0])) if len(rows) else 0, 'guideOverlap': measured['overlap'], 'strayShare': measured['stray'],
                          'covered': measured['covered'], 'scale': round(fit['scale'], 4), 'shift': [round(v, 1) for v in fit['shift']]})
            reference = _small_view(picture, alpha, int(a.get('referenceSize', 2048)))
            reference.save(f"{OUT}/references/{labels[label]}")
            shown[label] = _small_view(picture, alpha, size)
            _shadows_up(shown[label]).save(f"{OUT}/views/{labels[label]}")
    files = _matte_files(labels, view_labels, shown, size)
    result({'files': files, 'metrics': {'views': views}})


# ---- Turnaround A/Bs: AnyAngle from a splat, one-image sheets, and the T-pose fix -----------------------------------------------------

def _finish_frame(a, files, metrics):
    """Frames the four views as `frame_views` does, then adds what this tool made besides them to its result."""
    frame_views(a)
    path = f'{OUT}/result.json'
    said = json.load(open(path))
    if said.get('ok') is False:
        return
    said['files'].update(files)
    said['metrics'].update(metrics)
    result(said)


# RenderSplat's yaw 90 looks at the front of what TripoSplat made
ANGLE_CAMERAS = (('left', 180.0), ('back', 270.0), ('right', 0.0))
ANGLE_PROMPT = 'Change the camera angle from <image2> to <image1>.'


def angles(a):
    """lilylilith's QI_2.1_AnyAngle as zuanfilm's 3D_Model_Multiview_Qwen_i21 wires it: TripoSplat makes a Gaussian splat of the hero, RenderSplat draws it from
    each new camera, and Qwen-Image 2.1 with the AnyAngle LoRA redraws that coarse view in the hero's own style. Left, back and right, one after the other
    in one graph, then framed like the sheet's. The card: LoRA 1.0, CFG 3.0, 20 steps or more; zuanfilm's workflow: CFG 1, 25 steps, euler, simple, the 2.1 cache."""
    seed = int(a['seed']) if 'seed' in a else int.from_bytes(os.urandom(4), 'big')
    steps = int(a.get('steps', 20))
    cfg = float(a.get('cfg', 3.0))
    strength = float(a.get('strength', 1.0))
    distance = float(a.get('distance', 1.5))
    g = {
        'image': {'class_type': 'LoadImage', 'inputs': {'image': 'front.png'}},
        'bg': {'class_type': 'LoadBackgroundRemovalModel', 'inputs': {'bg_removal_name': 'birefnet.safetensors'}},
        'mask': {'class_type': 'RemoveBackground', 'inputs': {'bg_removal_model': ['bg', 0], 'image': ['image', 0]}},
        'prepare': {'class_type': 'TripoSplatPreprocessImage', 'inputs': {'image': ['image', 0], 'mask': ['mask', 0], 'erode_radius': 1, 'size': 1024}},
        'dino': {'class_type': 'CLIPVisionLoader', 'inputs': {'clip_name': 'dino_v3_vit_h.safetensors'}},
        'splat_vae': {'class_type': 'VAELoader', 'inputs': {'vae_name': 'triposplat_vae_decoder_fp16.safetensors'}},
        'flux_vae': {'class_type': 'VAELoader', 'inputs': {'vae_name': 'flux2-vae.safetensors'}},
        'splat_model': {'class_type': 'UNETLoader', 'inputs': {'unet_name': 'triposplat_fp16.safetensors', 'weight_dtype': 'default'}},
        'condition': {'class_type': 'TripoSplatConditioning', 'inputs': {'clip_vision': ['dino', 0], 'vae': ['flux_vae', 0], 'image': ['prepare', 0]}},
        'shape': {'class_type': 'KSampler', 'inputs': {
            'model': ['splat_model', 0], 'seed': seed, 'steps': 20, 'cfg': 3.0, 'sampler_name': 'dpmpp_2m', 'scheduler': 'simple',
            'positive': ['condition', 0], 'negative': ['condition', 1], 'latent_image': ['condition', 2], 'denoise': 1.0,
        }, '_label': 'Making the splat'},
        'splat': {'class_type': 'VAEDecodeTripoSplat', 'inputs': {'samples': ['shape', 0], 'vae': ['splat_vae', 0], 'num_gaussians': 262144, 'seed': 20527559296910}},
        'unet': {'class_type': 'UNETLoader', 'inputs': {'unet_name': 'qwen_image_2.1_int8_convrot.safetensors', 'weight_dtype': 'default'}},
        'clip': {'class_type': 'CLIPLoader', 'inputs': {'clip_name': 'qwen3vl_8b_int8_convrot.safetensors', 'type': 'qwen_image', 'device': 'default'}},
        'vae': {'class_type': 'VAELoader', 'inputs': {'vae_name': 'qwen_image_2.1_vae_bf16.safetensors'}},
        'lora': {'class_type': 'LoraLoaderModelOnly', 'inputs': {'model': ['unet', 0], 'lora_name': 'qwen-2.1/QI2.1_AnyAngle.safetensors', 'strength_model': strength}},
    }
    model = ['lora', 0]
    if a.get('cache'):
        g['cache'] = {'class_type': 'QwenImage21Cache', 'inputs': {'model': ['lora', 0], 'device': str(a['cache']), 'dtype': 'default'}}
        model = ['cache', 0]
    for role, yaw in ANGLE_CAMERAS:
        g[f'camera_{role}'] = {'class_type': 'CreateCameraInfo', 'inputs': {
            'mode': 'orbit', 'mode.yaw': yaw, 'mode.pitch': 0.0, 'mode.distance': distance,
            'target_x': 0.0, 'target_y': 0.0, 'target_z': 0.0, 'roll': 0.0, 'fov': 50.0, 'zoom': 1.0, 'camera_type': 'perspective',
        }}
        g[f'coarse_{role}'] = {'class_type': 'RenderSplat', 'inputs': {
            'splat': ['splat', 0], 'width': 1024, 'height': 1024, 'frames': 1, 'splat_scale': 1.0, 'sharpen': 2.0, 'headlight_shading': 0.0,
            'opacity_threshold': 0.0, 'render_style': 'color', 'background': '#848484', 'camera_info': [f'camera_{role}', 0],
        }, '_label': f'Drawing the {role} from the splat'}
        g[f'encode_{role}'] = {'class_type': 'TextEncodeQwenImage21', 'inputs': {
            'clip': ['clip', 0], 'prompt': ANGLE_PROMPT, 'negative_prompt': '', 'vae': ['vae', 0], 'resolution': 1024,
            'images.image_1': ['image', 0], 'images.image_2': [f'coarse_{role}', 0],
        }}
        g[f'draw_{role}'] = {'class_type': 'KSampler', 'inputs': {
            'model': model, 'seed': seed, 'steps': steps, 'cfg': cfg, 'sampler_name': 'euler', 'scheduler': 'simple',
            'positive': [f'encode_{role}', 0], 'negative': [f'encode_{role}', 1], 'latent_image': [f'encode_{role}', 2], 'denoise': 1.0,
        }, '_label': f'Redrawing the {role}'}
        g[f'decode_{role}'] = {'class_type': 'VAEDecode', 'inputs': {'samples': [f'draw_{role}', 0], 'vae': ['vae', 0]}}
        g[f'save_{role}'] = {'class_type': 'SaveImage', 'inputs': {'images': [f'decode_{role}', 0], 'filename_prefix': f'angle_{role}'}}
        g[f'save_coarse_{role}'] = {'class_type': 'SaveImage', 'inputs': {'images': [f'coarse_{role}', 0], 'filename_prefix': f'coarse_{role}'}}
    with Comfy() as comfy:
        entry = comfy.run(g)
    files = {}
    for role, _ in ANGLE_CAMERAS:
        shutil.copy(saved(entry, f'save_{role}')[0], f'{IN}/{role}.png')
        shutil.copy(saved(entry, f'save_coarse_{role}')[0], f'{OUT}/coarse_{role}.png')
        files[f'coarse_{role}'] = f'coarse_{role}.png'
    _finish_frame(a, files, {'seed': seed, 'steps': steps, 'cfg': cfg, 'strength': strength})


SHEETS = {
    'triple': {
        'lora': 'flux2-klein/TripleView_klein9b_v1.safetensors', 'scheduler': 'beta', 'figures': 3,
        'prompt': 'Convert the character in the image to a Character Sheet showing front, side and back full body views',
    },
    'quad': {
        'lora': 'flux2-klein/QuadView_klein9b_v1.safetensors', 'scheduler': 'simple', 'figures': 4,
        'prompt': 'Convert the character in the image to a Character Sheet showing a face close-up, front, side and back full body views',
    },
}
SHEET_NEGATIVE = 'bad quality, noise, blurry, worst quality, low resolution, blur, distortion, unnatural blending'


def sheet(a):
    """Alissonerdx's CharacterSheet TripleView / QuadView on FLUX.2 klein 9B, as the repo's workflows wire them: the hero in, one 1536x1024 sheet out (front, side,
    back; QuadView adds a face close-up), 8 steps, CFG 1, euler, LoRA 1.0. The figures are cut from the sheet; the one side view stands for the left and, mirrored,
    for the right (`side` names which)."""
    layout = a.get('layout', 'quad')
    recipe = SHEETS[layout]
    seed = int(a['seed']) if 'seed' in a else int.from_bytes(os.urandom(4), 'big')
    steps = int(a.get('steps', 8))
    side = a.get('side', 'left')
    # the hero fitted onto a white 1536x1024 canvas, as the QuadView workflow does before the edit
    hero = Image.open(f"{IN}/{a.get('image', 'front.png')}").convert('RGB')
    hero.thumbnail((1536, 1024), Image.LANCZOS)
    canvas = Image.new('RGB', (1536, 1024), (255, 255, 255))
    canvas.paste(hero, ((1536 - hero.width) // 2, (1024 - hero.height) // 2))
    canvas.save(f'{IN}/padded.png')
    g = {
        'model': {'class_type': 'UNETLoader', 'inputs': {'unet_name': 'flux-2-klein-9b.safetensors', 'weight_dtype': a.get('weightDtype', 'fp8_e4m3fn')}},
        'clip': {'class_type': 'CLIPLoader', 'inputs': {'clip_name': 'qwen_3_8b_fp8mixed.safetensors', 'type': 'flux2', 'device': 'default'}},
        'vae': {'class_type': 'VAELoader', 'inputs': {'vae_name': 'flux2-vae.safetensors'}},
        'lora': {'class_type': 'LoraLoaderModelOnly', 'inputs': {'model': ['model', 0], 'lora_name': recipe['lora'], 'strength_model': float(a.get('strength', 1.0))}},
        'image': {'class_type': 'LoadImage', 'inputs': {'image': 'padded.png'}},
        'positive': {'class_type': 'CLIPTextEncode', 'inputs': {'clip': ['clip', 0], 'text': recipe['prompt']}},
        'negative': {'class_type': 'CLIPTextEncode', 'inputs': {'clip': ['clip', 0], 'text': SHEET_NEGATIVE}},
        'reference': {'class_type': 'VAEEncode', 'inputs': {'pixels': ['image', 0], 'vae': ['vae', 0]}},
        'positive_ref': {'class_type': 'ReferenceLatent', 'inputs': {'conditioning': ['positive', 0], 'latent': ['reference', 0]}},
        'negative_ref': {'class_type': 'ReferenceLatent', 'inputs': {'conditioning': ['negative', 0], 'latent': ['reference', 0]}},
        'empty': {'class_type': 'EmptyFlux2LatentImage', 'inputs': {'width': 1536, 'height': 1024, 'batch_size': 1}},
        'noise': {'class_type': 'RandomNoise', 'inputs': {'noise_seed': seed}},
        'guider': {'class_type': 'CFGGuider', 'inputs': {'model': ['lora', 0], 'positive': ['positive_ref', 0], 'negative': ['negative_ref', 0], 'cfg': float(a.get('cfg', 1.0))}},
        'sampler': {'class_type': 'KSamplerSelect', 'inputs': {'sampler_name': 'euler'}},
        'sigmas': {'class_type': 'BasicScheduler', 'inputs': {'model': ['lora', 0], 'scheduler': recipe['scheduler'], 'steps': steps, 'denoise': 1.0}},
        'draw': {'class_type': 'SamplerCustomAdvanced', 'inputs': {'noise': ['noise', 0], 'guider': ['guider', 0], 'sampler': ['sampler', 0], 'sigmas': ['sigmas', 0], 'latent_image': ['empty', 0]}, '_label': 'Drawing the sheet'},
        'decode': {'class_type': 'VAEDecode', 'inputs': {'samples': ['draw', 0], 'vae': ['vae', 0]}},
        'save': {'class_type': 'SaveImage', 'inputs': {'images': ['decode', 0], 'filename_prefix': 'sheet'}},
    }
    with Comfy() as comfy:
        entry = comfy.run(g)
        shutil.copy(saved(entry, 'save')[0], f'{IN}/drawn.png')
        shutil.copy(saved(entry, 'save')[0], f'{OUT}/drawn.png')
        say('Cutting out the figures', 1, 3)
        mask = _matte(comfy, 'drawn.png')
    spans = _spans(mask)
    if len(spans) != recipe['figures']:
        result({'ok': False, 'error': f"The sheet holds {len(spans)} figures instead of {recipe['figures']}. Draw it again with another seed."})
        return
    # QuadView puts the face close-up first (its prompt's order); `face: "last"` for a sheet that has it the other way round
    if layout == 'quad':
        spans = spans[1:] if a.get('face', 'first') == 'first' else spans[:-1]
    drawn = Image.open(f'{IN}/drawn.png').convert('RGB')
    front, one, back = (drawn.crop((left, 0, right, drawn.height)) for left, right in spans)
    other = one.transpose(Image.FLIP_LEFT_RIGHT)
    front.save(f'{IN}/front.png')
    back.save(f'{IN}/back.png')
    (one if side == 'left' else other).save(f'{IN}/left.png')
    (other if side == 'left' else one).save(f'{IN}/right.png')
    _finish_frame(a, {'drawn': 'drawn.png'}, {'seed': seed, 'layout': layout, 'steps': steps, 'side': side, 'figures': len(spans)})


POSE_CAMERA = '<sks> front view eye-level shot medium shot'


def pose(a):
    """Qwen-Image-Edit-2511 with fal's Multiple-Angles LoRA and the Lightning 4-step LoRA, as fal's comfyui-workflow-multiple-angles.json wires them: the hero in,
    the same person back in the pose the instruction names (the T-pose), 4 steps, CFG 1, euler, simple, AuraFlow shift 3.1, CFGNorm 1."""
    seed = int(a['seed']) if 'seed' in a else int.from_bytes(os.urandom(4), 'big')
    prompt = f"{a.get('camera', POSE_CAMERA)} {a['instruction']}"
    g = {
        'model': {'class_type': 'UNETLoader', 'inputs': {'unet_name': 'qwen_image_edit_2511_fp8mixed.safetensors', 'weight_dtype': 'default'}},
        'clip': {'class_type': 'CLIPLoader', 'inputs': {'clip_name': 'qwen_2.5_vl_7b_fp8_scaled.safetensors', 'type': 'qwen_image', 'device': 'default'}},
        'vae': {'class_type': 'VAELoader', 'inputs': {'vae_name': 'qwen_image_vae.safetensors'}},
        'angles': {'class_type': 'LoraLoaderModelOnly', 'inputs': {'model': ['model', 0], 'lora_name': 'qwen-image-edit-2511/qwen-image-edit-2511-multiple-angles-lora.safetensors', 'strength_model': float(a.get('strength', 1.0))}},
        'lightning': {'class_type': 'LoraLoaderModelOnly', 'inputs': {'model': ['angles', 0], 'lora_name': 'qwen-image-edit-2511/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors', 'strength_model': 1.0}},
        'shift': {'class_type': 'ModelSamplingAuraFlow', 'inputs': {'model': ['lightning', 0], 'shift': 3.1}},
        'norm': {'class_type': 'CFGNorm', 'inputs': {'model': ['shift', 0], 'strength': 1.0}},
        'image': {'class_type': 'LoadImage', 'inputs': {'image': 'hero.png'}},
        'scale': {'class_type': 'FluxKontextImageScale', 'inputs': {'image': ['image', 0]}},
        'positive': {'class_type': 'TextEncodeQwenImageEditPlus', 'inputs': {'clip': ['clip', 0], 'prompt': prompt, 'vae': ['vae', 0], 'image1': ['scale', 0]}},
        'negative': {'class_type': 'TextEncodeQwenImageEditPlus', 'inputs': {'clip': ['clip', 0], 'prompt': '', 'vae': ['vae', 0], 'image1': ['scale', 0]}},
        'latent': {'class_type': 'VAEEncode', 'inputs': {'pixels': ['scale', 0], 'vae': ['vae', 0]}},
        'draw': {'class_type': 'KSampler', 'inputs': {
            'model': ['norm', 0], 'seed': seed, 'steps': int(a.get('steps', 4)), 'cfg': float(a.get('cfg', 1.0)), 'sampler_name': 'euler', 'scheduler': 'simple',
            'positive': ['positive', 0], 'negative': ['negative', 0], 'latent_image': ['latent', 0], 'denoise': 1.0,
        }, '_label': 'Posing the hero'},
        'decode': {'class_type': 'VAEDecode', 'inputs': {'samples': ['draw', 0], 'vae': ['vae', 0]}},
        'save': {'class_type': 'SaveImage', 'inputs': {'images': ['decode', 0], 'filename_prefix': 'pose'}},
    }
    with Comfy() as comfy:
        entry = comfy.run(g)
    shutil.copy(saved(entry, 'save')[0], f'{OUT}/image.png')
    result({'files': {'image': 'image.png'}, 'metrics': {'seed': seed, 'prompt': prompt}})


def alpha_cut(a):
    """One picture cut out onto transparency (a hero, a reference)."""
    name = a.get('image', 'image.png')
    picture = Image.open(f'{IN}/{name}').convert('RGB')
    with Comfy() as comfy:
        mask = _matte(comfy, name)
    picture.putalpha(Image.fromarray((mask * 255).astype(np.uint8)))
    picture.save(f'{OUT}/cut.png')
    rows = (mask > 0.5).any(axis=1).nonzero()[0]
    columns = (mask > 0.5).any(axis=0).nonzero()[0]
    result({'files': {'image': 'cut.png'}, 'metrics': {'box': [int(columns[0]), int(rows[0]), int(columns[-1]) + 1, int(rows[-1]) + 1], 'width': picture.width, 'height': picture.height}})


# ---- Texture: UltraTex 10 views, then Bake Forger and PBRify --------------------------------------------------------------------

def _ultratex_graph(a):
    """UltraTex's PBR graph with the second pass, as visualbruno's and PixelArtistry's '2 Advanced 10 views PBR' workflow wires it."""
    resolution = int(a.get('resolution', 2048))
    steps = int(a.get('steps', 25))
    seed = int(a.get('seed', 12345))
    size = int(a.get('textureSize', 4096))
    model = a.get('model', 'flux-2-klein-base-9b.safetensors')  # the bf16 base; a copy of BFL's file (same LFS sha)
    dtype = a.get('weightDtype', 'default')
    # the sampler's passes can each have their own step count: the metal/roughness pass reads low frequency, and the second pass only repaints (denoise x steps)
    steps_mr = int(a.get('mrSteps', steps))
    steps_2 = int(a.get('steps2', steps))
    resolution_mr = int(a.get('mrResolution', resolution))
    g = {
        'model': {'class_type': 'UNETLoader', 'inputs': {'unet_name': model, 'weight_dtype': dtype}},
        'vae': {'class_type': 'VAELoader', 'inputs': {'vae_name': 'flux2-vae.safetensors'}},
        'clip': {'class_type': 'CLIPLoader', 'inputs': {'clip_name': 'qwen_3_8b_fp8mixed.safetensors', 'type': 'flux2', 'device': 'default'}},
        'albedo_lora': {'class_type': 'UltraTexLoraLoader', 'inputs': {'model': ['model', 0], 'lora_name': 'ultratex_flux2.safetensors', 'strength': 1.0}},
        'mr_lora': {'class_type': 'UltraTexLoraLoader', 'inputs': {'model': ['model', 0], 'lora_name': 'ultratex_flux2_mr.safetensors', 'strength': 1.0}},
        'decoder': {'class_type': 'UltraTexForegroundDecoder', 'inputs': {'vae': ['vae', 0], 'decoder_name': 'ultratex_flux2_decoder.pt'}},
        'empty': {'class_type': 'CLIPTextEncode', 'inputs': {'clip': ['clip', 0], 'text': ''}},
        'image': {'class_type': 'LoadImage', 'inputs': {'image': a.get('reference', 'reference.png')}},
        'bg': {'class_type': 'LoadBackgroundRemovalModel', 'inputs': {'bg_removal_name': 'birefnet.safetensors'}},
        'mask': {'class_type': 'RemoveBackground', 'inputs': {'bg_removal_model': ['bg', 0], 'image': ['image', 0]}},
        'prep': {'class_type': 'UltraTexPrep', 'inputs': {
            # a picture that has its alpha already (the head's crop) keeps it: LoadImage's mask is 1 on what is transparent
            'reference_image': ['image', 0], 'reference_mask': ['image', 1] if a.get('hasAlpha') else ['mask', 0], 'mesh_path': f"{IN}/{a.get('mesh', 'mesh.glb')}", 'render_size': 4096, 'atlas_size': size,
            'uv_mode': a.get('uvMode', 'keep_existing'), 'reference_alignment': 'fit_front_silhouette', 'mask_meaning': 'background (LoadImage)' if a.get('hasAlpha') else 'foreground',
        }},
        'albedo': {'class_type': 'UltraTexSampler', 'inputs': {
            'model': ['albedo_lora', 0], 'vae': ['decoder', 0], 'positive': ['empty', 0], 'prep': ['prep', 0], 'resolution': resolution, 'steps': steps, 'seed': seed,
            'guidance': 4.0, 'drop_background_tokens': True, 'memory_factor': 0.0, 'attention': 'ultratex_sparse', 'sparse_topk': 0.4, 'token_chunk': 8192, 'denoise': 1.0,
        }},
        'mr': {'class_type': 'UltraTexSampler', 'inputs': {
            'model': ['mr_lora', 0], 'vae': ['decoder', 0], 'positive': ['empty', 0], 'prep': ['prep', 0], 'resolution': resolution_mr, 'steps': steps_mr, 'seed': seed,
            'guidance': 4.0, 'drop_background_tokens': True, 'memory_factor': 0.0, 'attention': 'ultratex_sparse', 'sparse_topk': 0.4, 'token_chunk': 8192, 'denoise': 1.0,
        }},
    }
    if a.get('distill'):
        g['distill'] = {'class_type': 'LoraLoaderModelOnly', 'inputs': {'model': ['model', 0], 'lora_name': 'flux2-klein/flux-2-klein-9b_distill_lora_avg_rank_345_bf16.safetensors', 'strength_model': float(a.get('distillStrength', 1.0))}}
        g['albedo_lora']['inputs']['model'] = g['mr_lora']['inputs']['model'] = ['distill', 0]
    if a.get('weldedNormals', False):
        g['smooth_mesh'] = {'class_type': 'AIStudioLoadSmoothMesh', 'inputs': {'mesh_path': f"{IN}/{a.get('mesh', 'mesh.glb')}"}}
        g['prep']['inputs']['trimesh'] = ['smooth_mesh', 0]
    views = int(a.get('views', 10))
    bake_inputs = {
        'prep': ['prep', 0], 'albedo_views': ['albedo', 0], 'metallic_roughness_views': ['mr', 0], 'texture_size': size, 'filename_prefix': a.get('prefix', 'texture/mesh'),
        # (paint is not trusted near an edge where something stands in front: the sampler draws a T-pose's near hand a little wider than it is, and from the side views its fingertips went onto the
        # neck behind them as a row of pale marks. Sixteen pixels in a 1024 view clears them; the level views of the second pass see that skin with nothing in front)
        'view_weight_power': 4.0, 'best_view_mix': 0.5, 'edge_feather_px': 16.0,
    }
    if views > 6:
        g['rig2'] = {'class_type': 'UltraTexRotateRig', 'inputs': {'prep': ['prep', 0], 'azimuth': 45.0, 'elevation': 0.0, 'elevation_mode': 'per view'}}
        g['init2'] = {'class_type': 'UltraTexRenderViews', 'inputs': {
            'prep': ['rig2', 0], 'source_prep': ['prep', 0], 'source_views': ['albedo', 0], 'resolution': resolution, 'keep_above': 0.75, 'keep_feather': 0.1, 'texture': 'albedo',
        }}
        g['albedo2'] = {'class_type': 'UltraTexSampler', 'inputs': {
            'model': ['albedo_lora', 0], 'vae': ['decoder', 0], 'positive': ['empty', 0], 'prep': ['rig2', 0], 'resolution': resolution, 'steps': steps_2, 'seed': seed,
            'guidance': 4.0, 'drop_background_tokens': True, 'memory_factor': 0.0, 'attention': 'ultratex_sparse', 'sparse_topk': 0.2, 'token_chunk': 8192, 'denoise': 0.6,
            'init_views': ['init2', 0], 'keep_mask': ['init2', 1],
        }}
        bake_inputs.update({'prep_2': ['rig2', 0], 'albedo_views_2': ['albedo2', 0], 'views_2_use': 'no top/bottom'})
    # the first pass's four side cameras raised: level, a T-pose's near hand stands in front of the head in the side views, the hair behind it is
    # never seen and the bake fills it with the hand's skin. From 15 degrees above, that hand falls below the shoulder. The 45-degree pass stays level.
    raised = 0.0 if a.get('startFrom') else float(a.get('sideElevation', 15))
    if raised:
        g['rig1'] = {'class_type': 'UltraTexRotateRig', 'inputs': {'prep': ['prep', 0], 'azimuth': 0.0, 'elevation': raised, 'elevation_mode': 'per view'}}
        g['albedo']['inputs']['prep'] = g['mr']['inputs']['prep'] = bake_inputs['prep'] = ['rig1', 0]
        if views > 6:
            g['init2']['inputs']['source_prep'] = ['rig1', 0]
    if a.get('startFrom'):
        # a head pass starts from what is known: see AIStudioHeadInit
        g['start'] = {'class_type': 'AIStudioHeadInit', 'inputs': {'prep': ['prep', 0], 'texture': a['startFrom'], 'hero': a['hero'], 'figure': json.dumps(a['figure']), 'resolution': resolution}}
        g['albedo']['inputs'].update({'init_views': ['start', 1], 'denoise': float(a.get('headDenoise', 0.8))})
        g['mr']['inputs']['prep'] = g['albedo']['inputs']['prep'] = ['start', 0]
        bake_inputs['prep'] = ['start', 0]
        if views > 6:
            g['rig2']['inputs']['prep'] = ['start', 0]
            g['init2']['inputs']['source_prep'] = ['start', 0]
        if a.get('faceMarks'):
            g['start']['inputs'].update({'face_map': a['faceMarks'], 'portrait': a['faceView']})
        g['startViews'] = {'class_type': 'SaveImage', 'inputs': {'images': ['start', 1], 'filename_prefix': f"start/{os.path.basename(a.get('prefix', 'texture/mesh'))}"}}
    g['bake'] = {'class_type': 'UltraTexBake', 'inputs': bake_inputs}
    # the views as the sampler painted them, before any bake: what a wrong map is traced back to
    name = os.path.basename(a.get('prefix', 'texture/mesh'))
    g['views'] = {'class_type': 'SaveImage', 'inputs': {'images': ['albedo', 2], 'filename_prefix': f'views/{name}'}}
    return g


def _find(folder, pattern):
    import glob
    found = sorted(glob.glob(f'{folder}/**/{pattern}', recursive=True))
    return found[-1] if found else None


def _pbrify(comfy, image, model, prefix, scale_to=None):
    """A map through a PBRify network with the core upscale nodes; `scale_to` brings its result to that size."""
    graph = {
        'model': {'class_type': 'UpscaleModelLoader', 'inputs': {'model_name': model}},
        'image': {'class_type': 'LoadImage', 'inputs': {'image': image}, '_label': f'Loading {prefix}'},
        'run': {'class_type': 'ImageUpscaleWithModel', 'inputs': {'upscale_model': ['model', 0], 'image': ['image', 0]}, '_label': f'PBRify: {prefix}'},
    }
    last = ['run', 0]
    if scale_to:
        graph['scale'] = {'class_type': 'ImageScale', 'inputs': {'image': last, 'upscale_method': 'lanczos', 'width': scale_to, 'height': scale_to, 'crop': 'disabled'}}
        last = ['scale', 0]
    graph['save'] = {'class_type': 'SaveImage', 'inputs': {'images': last, 'filename_prefix': f'pbr/{prefix}'}}
    return saved(comfy.run(graph), 'save')[0]


def _bake_normal(high, low, resolution, cage, high_normals='smooth'):
    """Bake Forger, in this process, as its node runs: the high-poly's detail as a tangent normal map on the low-poly's UVs, in Blender on this card."""
    import importlib.util
    sys.path.insert(0, COMFY)
    import folder_paths
    folder_paths.set_output_directory(f'{OUT}/bake')
    spec = importlib.util.spec_from_file_location('bake_forger', f'{COMFY}/custom_nodes/BakeForger/__init__.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    node = module.LODTailorBakeForger()
    defaults = {name: value[1]['default'] for name, value in module.LODTailorBakeForger.INPUT_TYPES()['required'].items() if len(value) > 1 and isinstance(value[1], dict) and 'default' in value[1]}
    for name in ('blender_path', 'neutral_normal_color', 'material_base_color'):
        defaults.pop(name, None)
    defaults.update(
        bake_normal_detail=True, normal_map_resolution=resolution, copy_base_color_texture=False, bake_roughness_texture=False, bake_metallic_texture=False, bake_emission_texture=False,
        bake_ao_texture=False, tight_cage_extrusion_factor=cage, load_output_images=False,
    )
    if high_normals not in ('smooth', 'authored'):
        raise ValueError('High-poly normals must be smooth or authored.')
    with tempfile.TemporaryDirectory(prefix='aistudio-bake-high-') as folder:
        if high_normals == 'smooth':
            import trimesh
            original = trimesh.load(high, force='mesh', process=False)
            high = os.path.join(folder, 'smooth-high.glb')
            _export_welded_normals(original, high)
        info = json.loads(node.bake(high, low, 'blender', '0.5,0.5,1.0,1.0', '0.8,0.8,0.8,1.0', **defaults)[7])
    return info.get('normal_png')


def _bake_occlusion(low, resolution):
    """The occlusion map, from the low-poly itself (bake_ao.py says why not from the high-poly)."""
    target = f'{OUT}/comfy/_occlusion.png'
    with open(f'{OUT}/comfy/_occlusion.json', 'w') as file:
        json.dump({'mesh': low, 'out': target, 'size': resolution}, file)
    for cpu in (False, True):
        with open(f'{OUT}/comfy/_occlusion.json', 'w') as file:
            json.dump({'mesh': low, 'out': target, 'size': resolution, 'cpu': cpu, **({'samples': 48} if cpu else {})}, file)
        if os.path.exists(target):
            os.remove(target)
        run(['blender', '-b', '-noaudio', '-P', '/engine/bake_ao.py', '--', f'{OUT}/comfy/_occlusion.json'], 'Baking the occlusion')
        # a card another job has filled makes Cycles bake nothing but black, without failing: a map that dark is not occlusion, so it is baked again on the CPU
        if os.path.exists(target) and float(np.asarray(Image.open(target).convert('L').resize((256, 256)), dtype=np.float32).mean()) / 255 > 0.5:
            return target
        log(f'Occlusion bake {"on the CPU " if cpu else ""}came out black{"" if cpu else ' on the GPU: again on the CPU'}.')
    if not os.path.exists(target):
        raise RuntimeError('Blender made no occlusion map.')
    return target


def _blend_normals(base, detail, amount=1.0):
    """Reoriented normal mapping: the baked form carries the detail PBRify read out of the albedo."""
    t = base * np.array([2, 2, 2]) + np.array([-1, -1, 0])
    u = detail * np.array([-2, -2, 2]) + np.array([1, 1, -1])
    u[..., :2] *= amount
    r = t * (t * u).sum(axis=-1, keepdims=True) / np.maximum(t[..., 2:], 1e-4) - u
    r /= np.maximum(np.linalg.norm(r, axis=-1, keepdims=True), 1e-6)
    return r * 0.5 + 0.5



def _export_welded_normals(mesh, path):
    """Export the same surface and UVs with explicit seam-consistent normals."""
    mesh.vertex_normals = _welded_normals(mesh)
    mesh.export(path, include_normals=True)


def _as_float(path, size=None):
    Image.MAX_IMAGE_PIXELS = None
    picture = Image.open(path).convert('RGB')
    if size and picture.size != (size, size):
        picture = picture.resize((size, size), Image.BICUBIC)
    return np.asarray(picture, dtype=np.float32) / 255


def _save(array, path):
    Image.fromarray((np.clip(array, 0, 1) * 255 + 0.5).astype(np.uint8)).save(path, compress_level=4)


def _face_map(a):
    """The face map of this person's portrait, when the portrait step made one and the face was found. Without it the head pass takes the hero through the figure's box, as it always did."""
    marks = f'{IN}/head_marks.json'
    if a.get('portrait') is False or not all(os.path.exists(f'{IN}/{name}') for name in ('portrait.png', 'portrait.json', 'head_marks.json')):
        return None
    try:
        import importlib.util
        path = '/opt/comfyui/custom_nodes/AIStudioNodes/__init__.py'
        if not os.path.exists(path):
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'aistudio_nodes', '__init__.py')
        spec = importlib.util.spec_from_file_location('aistudio_face', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        fmap = module.load_face_map(marks)
    except Exception as error:
        log(f'The face map could not be made ({error}): the head pass takes the hero.')
        return None
    if not fmap:
        log('The portrait has no face the marks could read: the head pass takes the hero.')
        return None
    log(f'Face map: {fmap.used} of {fmap.landmarks} landmarks, residual {fmap.residual_pixels:.2f} px in the portrait, {fmap.residual_mesh * 1000:.2f} thousandths of a mesh unit')
    return fmap


def _blurred_difference(difference, weight, sigma):
    """The difference between two pictures, smoothed over `sigma` texels and counting only where `weight` is: a quarter-size Gaussian, so a 4K crop stays quick."""
    from scipy import ndimage
    k = 4
    height, width = weight.shape
    pad_h, pad_w = -height % k, -width % k

    def down(values):
        values = np.pad(values, [(0, pad_h), (0, pad_w)] + [(0, 0)] * (values.ndim - 2))
        return values.reshape(values.shape[0] // k, k, values.shape[1] // k, k, *values.shape[2:]).mean(axis=(1, 3))
    s = sigma / k
    top = ndimage.gaussian_filter(down(difference * weight[..., None]), [s, s, 0])
    bottom = ndimage.gaussian_filter(down(weight), s)
    low = top / np.maximum(bottom, 1e-3)[..., None]
    return np.stack([np.asarray(Image.fromarray(np.ascontiguousarray(low[..., c]), mode='F').resize((width + pad_w, height + pad_h), Image.BICUBIC))[:height, :width] for c in range(3)], axis=-1)


def _front_depth(points, triangles, samples, height, resolution=1024):
    """Test orthographic visibility against all head triangles, including back-facing ones."""
    xy = points[:, :2]
    used = np.unique(triangles)
    origin = xy[used].min(axis=0)
    extent = max(float(np.ptp(xy[used], axis=0).max()), 1e-8)
    scale = (resolution - 1) / extent
    projected = (xy - origin) * scale
    depth = np.full((resolution, resolution), -np.inf, dtype=np.float32)
    for ids in triangles:
        triangle = projected[ids]
        low = np.maximum(np.floor(triangle.min(axis=0)).astype(int), 0)
        high = np.minimum(np.ceil(triangle.max(axis=0)).astype(int) + 1, resolution)
        if np.any(high <= low):
            continue
        a, b, c = triangle
        determinant = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(determinant) < 1e-10:
            continue
        x, y = np.meshgrid(np.arange(low[0], high[0]), np.arange(low[1], high[1]))
        w0 = ((b[1] - c[1]) * (x - c[0]) + (c[0] - b[0]) * (y - c[1])) / determinant
        w1 = ((c[1] - a[1]) * (x - c[0]) + (a[0] - c[0]) * (y - c[1])) / determinant
        w2 = 1 - w0 - w1
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        z = w0 * points[ids[0], 2] + w1 * points[ids[1], 2] + w2 * points[ids[2], 2]
        view = depth[low[1]:high[1], low[0]:high[0]]
        np.maximum(view, np.where(inside, z, -np.inf), out=view)
    # A small neighbourhood accommodates raster sampling at the silhouette.
    padded = np.pad(depth, 1, constant_values=-np.inf)
    depth = np.maximum.reduce([padded[row:row + resolution, col:col + resolution] for row in range(3) for col in range(3)])
    pixels = np.rint((samples[:, :2] - origin) * scale).astype(int).clip(0, resolution - 1)
    front = depth[pixels[:, 1], pixels[:, 0]]
    return np.isfinite(front) & (samples[:, 2] >= front - max(height * 0.005, extent / resolution * 2))


def _portrait_weight(oval, front, visible, oval_only):
    """Optional face-oval boundary excludes the broad scalp and neck projection."""
    return (oval if oval_only else np.maximum(oval, front)) * visible


def _uv_surface_samples(points, normals, uv, corners, size):
    """Rasterize the selected UV triangles once, returning their surface positions and normals."""
    px, py = uv[corners][..., 0] * size, (1 - uv[corners][..., 1]) * size
    rows, columns, owner, bary = [], [], [], []
    for f in range(len(corners)):
        x, y = px[f], py[f]
        c0, c1 = max(int(np.floor(x.min() - 0.5)), 0), min(int(np.ceil(x.max() + 0.5)), size)
        r0, r1 = max(int(np.floor(y.min() - 0.5)), 0), min(int(np.ceil(y.max() + 0.5)), size)
        d = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
        if c1 <= c0 or r1 <= r0 or abs(d) < 1e-12:
            continue
        gx, gy = np.meshgrid(np.arange(c0, c1) + 0.5, np.arange(r0, r1) + 0.5)
        l0 = ((y[1] - y[2]) * (gx - x[2]) + (x[2] - x[1]) * (gy - y[2])) / d
        l1 = ((y[2] - y[0]) * (gx - x[2]) + (x[0] - x[2]) * (gy - y[2])) / d
        l2 = 1 - l0 - l1
        inside = (l0 >= -0.02) & (l1 >= -0.02) & (l2 >= -0.02)
        rows.append((gy[inside] - 0.5).astype(np.int64))
        columns.append((gx[inside] - 0.5).astype(np.int64))
        owner.append(np.full(int(inside.sum()), f))
        bary.append(np.stack([l0[inside], l1[inside], l2[inside]], axis=-1))
    rows, columns, owner, bary = np.concatenate(rows), np.concatenate(columns), np.concatenate(owner), np.concatenate(bary)
    ids = corners[owner]
    position = (points[ids] * bary[..., None]).sum(axis=1)
    normal = (normals[ids] * bary[..., None]).sum(axis=1)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
    return rows, columns, position, normal


def _project_face(mesh, faces, fmap, portrait_path, albedo, size, head_px, head_height, edges=None, oval_only=False, skin_balance=False, balance_report=None, oval_map=None):
    """The portrait laid straight onto the head's texels. Each texel takes the mesh point it stands for (the head's triangles rasterized in UV space) and finds its pixel in the portrait through the face map. Inside the face's
    oval all of it counts, nose sides and eye corners too: a blend there follows the triangles and shows them. Beyond the oval the hair, ears' fronts and neck count as far as they look at the camera, for one hairline and no edge.
    The portrait's low frequencies are first matched to the head pass's, so it meets the sides with no step, and `edges` fades it out at the islands' ends. Returns the new albedo, the weight map's crop and its corner."""
    from scipy import ndimage
    points = np.asarray(mesh.vertices)
    normals = _welded_normals(mesh)
    uv = np.asarray(mesh.visual.uv)
    feather = 0.06 * head_height
    corners = np.asarray(mesh.faces)[faces]
    corners = corners[normals[corners][..., 2].max(axis=1) > 0.0]
    rows, columns, position, normal = _uv_surface_samples(points, normals, uv, corners, size)
    # a head turning from the camera has nothing in the portrait, and its outline has the portrait's white
    _, solid = solid_of(portrait_path)
    solid = ndimage.gaussian_filter(ndimage.binary_erosion(solid, iterations=8).astype(np.float32), 3)
    u, v = fmap.to_portrait(position[:, 0], position[:, 1])
    # where a cheek runs past the portrait's outline there is only its background to read, a pale flat patch: that stays the head pass's
    seen = ndimage.map_coordinates(solid, [v - 0.5, u - 0.5], order=1, mode='constant')
    visible = _front_depth(points, np.asarray(mesh.faces)[faces], position, head_height)
    face_region = fmap.face_region if oval_only else fmap.region
    oval = face_region(position[:, 0], position[:, 1], feather) * np.clip(normal[:, 2] / 0.15, 0, 1) * seen
    front = seen * np.clip((normal[:, 2] - 0.35) / 0.25, 0, 1)
    weight = _portrait_weight(oval, front, visible, oval_only)
    if oval_map is not None:
        # where the face's own paint is: the skin pass leaves it to the face
        np.maximum.at(oval_map, (rows, columns), (oval * visible).astype(np.float32))
    limit_rows, limit_columns, limit_weight = rows, columns, weight
    live = weight > 0.002
    live_position = position[live]
    rows, columns, weight, u, v = rows[live], columns[live], weight[live], u[live], v[live]
    portrait = np.asarray(Image.open(portrait_path).convert('RGB'), dtype=np.float32) / 255
    colour = np.stack([ndimage.map_coordinates(portrait[..., k], [v - 0.5, u - 0.5], order=1, mode='nearest') for k in range(3)], axis=-1)
    pad = 32
    r0, r1, c0, c1 = max(rows.min() - pad, 0), min(rows.max() + pad, size), max(columns.min() - pad, 0), min(columns.max() + pad, size)
    w = np.zeros((r1 - r0, c1 - c0), dtype=np.float32)
    projected = np.zeros((r1 - r0, c1 - c0, 3), dtype=np.float32)
    w[rows - r0, columns - c0] = weight
    projected[rows - r0, columns - c0] = colour
    # a little past each island's edge too, or a mip of the map pulls the old paint back in along the seams
    painted = w > 0
    distance, (near_rows, near_columns) = ndimage.distance_transform_edt(~painted, return_indices=True)
    grown = (distance > 0) & (distance <= 8)
    projected[grown] = projected[near_rows[grown], near_columns[grown]]
    w[grown] = w[near_rows[grown], near_columns[grown]]
    # the weight runs across triangles with no step, and away at the islands' ends
    w = np.maximum(ndimage.gaussian_filter(w, 2.5), 0) * (w > 0)
    if oval_only:
        within = (limit_rows >= r0) & (limit_rows < r1) & (limit_columns >= c0) & (limit_columns < c1)
        limit = np.zeros_like(w)
        np.maximum.at(limit, (limit_rows[within] - r0, limit_columns[within] - c0), limit_weight[within])
        w = np.minimum(w, limit)
    if edges is not None:
        w = w * edges[r0:r1, c0:c1]
    existing = albedo[r0:r1, c0:c1]
    if skin_balance:
        from skin.face_balance import local_skin_offsets
        with open(f'{IN}/head_marks.json', encoding='utf-8') as handle:
            landmarks = json.load(handle).get('portrait')
        local, measured = local_skin_offsets(live_position, np.stack([u, v], axis=-1), colour,
                                             albedo[rows, columns], landmarks, head_height)
        offset = np.zeros_like(projected)
        offset[rows - r0, columns - c0] = local
        offset[grown] = offset[near_rows[grown], near_columns[grown]]
        if balance_report is not None:
            balance_report.update(measured)
    else:
        offset = _blurred_difference(existing - projected, w, head_px / 16)
    out = existing * (1 - w[..., None]) + np.clip(projected + offset, 0, 1) * w[..., None]
    result = np.array(albedo)
    result[r0:r1, c0:c1] = out
    return result, out, w


def project_portrait(a):
    """Project a registered portrait onto visible head texels, preserving the existing PBR base elsewhere."""
    import trimesh
    import body
    scene = trimesh.load(f"{IN}/{a.get('mesh', 'mesh.glb')}", process=False)
    mesh = scene if isinstance(scene, trimesh.Trimesh) else trimesh.util.concatenate(list(scene.geometry.values()))
    material = getattr(mesh.visual, 'material', None)
    base_image = getattr(material, 'baseColorTexture', None)
    if base_image is None or getattr(mesh.visual, 'uv', None) is None:
        return result({'ok': False, 'error': 'Portrait projection needs a textured mesh with UVs.'})
    fmap = _face_map(a)
    if not fmap:
        return result({'ok': False, 'error': 'The portrait did not register to this mesh.'})
    points = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.faces)
    marks = body.measure(np.c_[points[:, 0], -points[:, 2], points[:, 1]], triangles)
    centers = points[triangles].mean(axis=1)
    faces = np.flatnonzero((centers[:, 1] > marks['neck_base']) & (np.abs(centers[:, 0] - marks['center_x']) < marks['shoulder_reach']))
    if not len(faces):
        return result({'ok': False, 'error': 'The mesh head could not be isolated for portrait projection.'})
    uv = np.asarray(mesh.visual.uv)[triangles[faces]]
    head_height = float(np.ptp(points[triangles[faces].reshape(-1), 1]))
    size = base_image.width
    if base_image.height != size or head_height <= 0:
        return result({'ok': False, 'error': 'The head or square albedo is invalid.'})
    albedo = np.asarray(base_image.convert('RGB'), dtype=np.float32) / 255
    painted, _, weights = _project_face(mesh, faces, fmap, f'{IN}/portrait.png', albedo, size, float(np.ptp(uv.reshape(-1, 2), axis=0).max() * size), head_height)
    if not np.any(weights > 0.05):
        return result({'ok': False, 'error': 'The registered portrait covers no visible head texels.'})
    os.makedirs(f'{OUT}/maps', exist_ok=True)
    _save(painted, f'{OUT}/maps/portrait-albedo.png')
    material.baseColorTexture = Image.open(f'{OUT}/maps/portrait-albedo.png')
    mesh.export(f'{OUT}/mesh.glb', include_normals=True)
    result({'files': {'mesh': 'mesh.glb', 'albedo': 'maps/portrait-albedo.png'}, 'metrics': {'portraitProjected': True, 'faceMapResidualPx': round(float(fmap.residual_pixels), 3)}})


def _uv_triangle_keys(uv, faces):
    """Exact per-triangle UV keys independent of vertex numbering and winding."""
    values = np.asarray(uv, dtype=np.float32)
    return {tuple(sorted(tuple(float(value) for value in values[index]) for index in face)) for face in np.asarray(faces)}


def skin_uv_match(a):
    """Verify an older skin-only base against a new authored skin UV chart."""
    import hashlib
    from collections import Counter
    from paint_mesh import parts
    source = f"{IN}/{a.get('mesh', 'mesh.glb')}"
    base = f"{IN}/{a.get('baseMesh', 'base.glb')}"
    selected = parts(source, material_name='AIStudioSkin')
    references = parts(base)
    if len(selected) != 1 or len(references) != 1:
        raise ValueError('Skin UV reuse requires one authored skin and one skin-only base')
    def triangles(mesh):
        uv = getattr(mesh.visual, 'uv', None)
        if uv is None or not np.isfinite(uv).all():
            raise ValueError('Skin UV reuse requires finite UV coordinates')
        values = np.asarray(uv, dtype=np.float32)
        return Counter(tuple(sorted(tuple(float(value) for value in values[index]) for index in face)) for face in np.asarray(mesh.faces))
    source_uv, base_uv = triangles(selected[0]), triangles(references[0])
    if not source_uv or source_uv != base_uv:
        raise ValueError('The saved skin base does not match the selected skin UV triangles')
    with open(source, 'rb') as handle:
        source_hash = hashlib.file_digest(handle, 'sha256').hexdigest()
    with open(base, 'rb') as handle:
        base_hash = hashlib.file_digest(handle, 'sha256').hexdigest()
    result({'files': {}, 'metrics': {'matched': True, 'skinTriangles': sum(source_uv.values()), 'sourceMeshSha256': source_hash, 'baseMeshSha256': base_hash}})


def _scalp_transition(y, normal_z, neck_base, face_center, head_height):
    """Reach the back hairline without projecting onto the neck or broad front face."""
    def smooth(value):
        value = np.clip(value, 0, 1)
        return value * value * (3 - 2 * value)
    front = smooth((y - face_center) / max(.10 * head_height, 1e-8))
    back = smooth((y - (neck_base + .02 * head_height)) / max(.24 * head_height, 1e-8))
    back_facing = smooth((-normal_z - .05) / .35)
    return front * (1 - back_facing) + back * back_facing


def _head_surface_faces(points, triangles, neck_base, center_x, shoulder_reach):
    """Include triangles touching the head so the nape fade reaches the cutoff."""
    corners = points[triangles]
    centers = corners.mean(axis=1)
    return np.flatnonzero((corners[:, :, 1].max(axis=1) > neck_base) & (np.abs(centers[:, 0] - center_x) < shoulder_reach))


def _registered_forehead_colour(fmap, portrait_path, points, triangles, position, normal, face_region, head_height):
    """Sample only registered, visible forehead skin, excluding dark outliers."""
    from scipy import ndimage
    from skin.face_balance import skin_support
    selected = (face_region > .75) & (normal[:, 2] > .35) & (position[:, 1] > fmap.centre[1] + .10 * head_height)
    if np.count_nonzero(selected) < 128:
        raise ValueError('Not enough registered forehead geometry')
    xy = position[selected]
    u, v = fmap.to_portrait(xy[:, 0], xy[:, 1])
    _, solid = solid_of(portrait_path)
    solid = ndimage.gaussian_filter(ndimage.binary_erosion(solid, iterations=8).astype(np.float32), 3)
    seen = ndimage.map_coordinates(solid, [v - .5, u - .5], order=1, mode='constant') > .95
    portrait = np.asarray(Image.open(portrait_path).convert('RGB'), dtype=np.float32) / 255
    colour = np.stack([ndimage.map_coordinates(portrait[..., channel], [v - .5, u - .5], order=1, mode='nearest') for channel in range(3)], axis=-1)
    valid = seen & _front_depth(points, triangles, xy, head_height) & np.isfinite(colour).all(axis=1) & (colour.mean(axis=1) > .08)
    with open(f'{IN}/head_marks.json', encoding='utf-8') as handle:
        landmarks = json.load(handle).get('portrait')
    candidates = skin_support(np.stack([u[valid], v[valid]], axis=-1), colour[valid], landmarks, anchors=(151,), minimum=16)
    return np.median(colour[valid][candidates], axis=0), int(len(candidates))


def authored_skin(a):
    """Update only the authored skin atlas with a verified bald scalp and a depth-tested face oval."""
    import trimesh
    import body
    from paint_mesh import parts
    source_path = f"{IN}/{a.get('mesh', 'mesh.glb')}"
    base_mesh = f"{IN}/{a.get('baseMesh', 'base.glb')}"
    base_albedo = f"{IN}/{a.get('baseAlbedo', 'base.png')}"
    for path in (source_path, f'{IN}/portrait.png', f'{IN}/portrait.json', f'{IN}/head_marks.json'):
        if not os.path.isfile(path):
            raise ValueError(f'Required authored skin input is missing: {os.path.basename(path)}')
    matches = parts(source_path, material_name=a.get('material', 'AIStudioSkin'))
    if len(matches) != 1:
        raise ValueError(f'Expected one authored skin primitive; found {len(matches)}.')
    mesh = matches[0]
    material = mesh.visual.material
    image = getattr(material, 'baseColorTexture', None)
    uv = getattr(mesh.visual, 'uv', None)
    if image is None or uv is None:
        raise ValueError('Authored skin is missing its native image or UVs.')
    fmap = _face_map(a)
    if not fmap:
        raise ValueError('The registered portrait did not map to this authored skin.')
    points = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.faces)
    uv = np.asarray(uv)
    marks = body.measure(np.c_[points[:, 0], -points[:, 2], points[:, 1]], triangles)
    head_faces = _head_surface_faces(points, triangles, marks['neck_base'], marks['center_x'], marks['shoulder_reach'])
    if not len(head_faces):
        raise ValueError('The authored head could not be isolated.')
    head_vertices = points[triangles[head_faces].reshape(-1)]
    head_height = float(np.ptp(head_vertices[:, 1]))
    head_width = float(np.ptp(head_vertices[:, 0]))
    if head_height <= 0 or head_width <= 0:
        raise ValueError('The authored head bounds are invalid.')
    # Include every triangle touching the lower-neck fade, including its zero edge.
    head_faces = _head_surface_faces(points, triangles, marks['neck_base'] - .08 * head_height, marks['center_x'], marks['shoulder_reach'])
    scalp_faces = head_faces
    have_mesh, have_albedo = os.path.isfile(base_mesh), os.path.isfile(base_albedo)
    if have_mesh != have_albedo:
        raise ValueError('The saved bald reference mesh and image must be supplied together.')
    if not scalp_faces.size:
        raise ValueError('The scalp could not be isolated.')
    if have_mesh:
        source_keys = set()
        for part in parts(base_mesh):
            source_uv = getattr(part.visual, 'uv', None)
            if source_uv is None:
                raise ValueError('The saved bald reference mesh has no UVs.')
            source_keys.update(_uv_triangle_keys(source_uv, part.faces))
        if not _uv_triangle_keys(uv, triangles[scalp_faces]).issubset(source_keys):
            raise ValueError('The saved bald reference does not share the authored scalp UV topology.')
    size = int(a.get('size', 4096))
    native = np.asarray(image.convert('RGB').resize((size, size), Image.Resampling.LANCZOS), dtype=np.float32) / 255
    bald = np.asarray(Image.open(base_albedo).convert('RGB').resize((size, size), Image.Resampling.LANCZOS), dtype=np.float32) / 255 if have_albedo else None
    normals = _welded_normals(mesh)
    rows, columns, position, normal = _uv_surface_samples(points, normals, uv, triangles[head_faces], size)
    region = fmap.face_region(position[:, 0], position[:, 1], .06 * head_height)
    # Sample palette only inside the face oval; this never propagates original hair colour.
    palette = (region > .75) & (normal[:, 2] > .35) & (position[:, 1] > fmap.centre[1])
    if bald is not None:
        from skin.scalp import apply_surface_correction, cervical_detail_weight, head_base_weight, head_low_frequency_target, neck_balance_offsets, physical_seam_pairs, rasterize_occupancy, seam_error, surface_low_frequency
        offsets, neck_colors, neck_balance = neck_balance_offsets(native, bald, rows, columns, position, normal, marks['center_x'], marks['neck_base'], head_height, head_width)
        scalp_colour = bald
        weight = head_base_weight(position[:, 1], marks['neck_base'], head_height)
    else:
        # With no UV-compatible bald reference, use only observed authored facial skin.
        # This is a colour estimate, not generated pore or scalp detail.
        if np.count_nonzero(palette) < 128:
            raise ValueError('Not enough matched facial skin to balance the bald scalp.')
        scalp_colour = np.median(native[rows[palette], columns[palette]], axis=0)
        transition = _scalp_transition(position[:, 1], normal[:, 2], marks['neck_base'], fmap.centre[1], head_height)
        inside_head = np.clip((.48 * head_width - np.abs(position[:, 0] - marks['center_x'])) / max(.05 * head_width, 1e-8), 0, 1)
        face_front = region * np.clip(normal[:, 2] / .15, 0, 1)
        weight = transition * inside_head * (1 - face_front)
    scalp = np.zeros((size, size), dtype=np.float32)
    np.maximum.at(scalp, (rows, columns), weight.astype(np.float32))
    albedo = native * (1 - scalp[..., None]) + scalp_colour * scalp[..., None]
    uv_head = uv[triangles[head_faces]]
    head_cleanup = None
    if bald is not None:
        from skin.face_balance import feature_exclusion
        forehead, forehead_samples = _registered_forehead_colour(fmap, f'{IN}/portrait.png', points, triangles[head_faces], position, normal, region, head_height)
        with open(f'{IN}/head_marks.json', encoding='utf-8') as handle:
            landmarks = json.load(handle).get('portrait')
        vertex_u, vertex_v = fmap.to_portrait(points[:, 0], points[:, 1])
        feature = feature_exclusion(np.stack([vertex_u, vertex_v], axis=-1), landmarks) & (normals[:, 2] > .3)
        low, surface = surface_low_frequency(points, uv, triangles[head_faces], bald, head_height, valid=~feature)
        native_low, _ = surface_low_frequency(points, uv, triangles[head_faces], native, head_height, valid=~feature)
        target = head_low_frequency_target(points, normals, marks['neck_base'], head_height, neck_colors, forehead)
        correction = target - low
        vertex_weight = head_base_weight(points[:, 1], marks['neck_base'], head_height)
        occupied = rasterize_occupancy(uv, triangles, size)
        seams = physical_seam_pairs(points, uv, triangles[head_faces], size)
        seam_before = seam_error(albedo, seams, occupied.astype(np.float32))
        detail_weight = cervical_detail_weight(points, normals, marks['neck_base'], head_height)
        raster = apply_surface_correction(albedo, native, bald, scalp, occupied, uv, triangles[head_faces], correction, vertex_weight, native_low=native_low, base_low=low, detail_weight=detail_weight)
        seam_after = seam_error(albedo, seams)
        head_cleanup = {'foreheadSamples': forehead_samples, 'foreheadColor': forehead.tolist(), 'surface': surface, 'raster': raster, 'seamBefore': seam_before, 'seamAfter': seam_after}
    face_balance = {}
    albedo, _, face_weight = _project_face(mesh, head_faces, fmap, f'{IN}/portrait.png', albedo, size, float(np.ptp(uv_head.reshape(-1, 2), axis=0).max() * size), head_height, oval_only=True, skin_balance=bald is not None, balance_report=face_balance)
    if not np.any(face_weight > .05) or not np.any(scalp > .05):
        raise ValueError('Portrait or scalp projection did not cover the intended head region.')
    os.makedirs(f'{OUT}/maps', exist_ok=True)
    _save(albedo, f'{OUT}/maps/skin.png')
    Image.fromarray((np.clip(scalp, 0, 1) * 255).astype(np.uint8)).save(f'{OUT}/maps/scalp-mask.png')
    native_normal = getattr(material, 'normalTexture', None)
    native_orm = getattr(material, 'metallicRoughnessTexture', None)
    normal = native_normal.convert('RGB').resize((size, size), Image.Resampling.BILINEAR) if native_normal is not None else Image.new('RGB', (size, size), (128, 128, 255))
    orm, orm_factors = skin_orm(material, size)
    normal.save(f'{OUT}/maps/native-normal.png')
    orm.save(f'{OUT}/maps/native-orm.png')
    from PIL import ImageDraw
    mask_size = 2048
    mask = Image.new('L', (mask_size, mask_size), 0)
    draw = ImageDraw.Draw(mask)
    for triangle in uv[triangles]:
        draw.polygon([(float(u) * mask_size, (1 - float(v)) * mask_size) for u, v in triangle], fill=255)
    mask.save(f'{OUT}/maps/skin-mask.png')
    result({'files': {'skin': 'maps/skin.png', 'skinMask': 'maps/skin-mask.png', 'scalpMask': 'maps/scalp-mask.png', 'normal': 'maps/native-normal.png', 'orm': 'maps/native-orm.png'}, 'metrics': {'skinMaterial': a.get('material', 'AIStudioSkin'), 'size': size, 'nativeSourceSize': list(image.size), 'scalpUvTriangles': int(len(scalp_faces)), 'scalpTexels': int((scalp > .05).sum()), 'faceMapResidualPx': round(float(fmap.residual_pixels), 3), 'faceOvalOnly': True, 'faceBalance': face_balance if have_albedo else None, 'scalpSource': 'uv-verified saved bald base' if have_albedo else 'native face skin colour estimate', 'scalpDetail': 'multiband whole-head base balanced to forehead and lower neck' if have_albedo else 'uniform estimate; inspect continuity and detail', 'neckBalance': neck_balance if have_albedo else None, 'headCleanup': head_cleanup, 'normalInput': 'authored' if native_normal is not None else 'flat fallback', 'ormInput': 'authored' if native_orm is not None else 'material factors fallback', 'ormFactors': orm_factors}})


def _head_detail_on_body_colour(base, paint, mask, size):
    """The head pass's paint, keeping only what it is for. It repaints the head close up and brings hair, lashes and skin a body-wide view cannot hold; but it also lights and shades the head its own
    way, and joined as it comes a cheek turns grey beside a neck the body pass painted. Colour is the body pass's business: what of each pass is broader than a thirtieth of the head is its colour
    and its shading, what is finer is detail. The head keeps the body pass's broad band and takes this pass's fine one. Both bands are read inside the head's own islands only, so nothing of the
    map around them runs in."""
    from scipy import ndimage
    sigma = size / 128
    inside = ndimage.gaussian_filter(mask.astype(np.float32), sigma)

    def broad(values):
        return np.stack([ndimage.gaussian_filter(values[..., k] * mask, sigma) for k in range(3)], axis=-1) / np.maximum(inside, 1e-4)[..., None]
    return np.clip(broad(base) + (paint - broad(paint)), 0, 1)


SKIN_PROTECT = {}


def _paint_head(comfy, a, size, albedo_path, orm_path, textured):
    """UltraTex paints each of its views at 2048 around the whole figure, where a head is a couple of hundred pixels tall. So the head's islands get a pass of their own, with the head filling the views
    and the hero's head as the reference, on the same UVs. The body pass keeps the overall colour, so the neck still meets the collar and the hands match; the head pass brings the detail."""
    import trimesh
    import body
    # the mesh as the body pass wrote it: trimesh reads UVs only with a material, and this one has its material and its seams duplicated
    scene = trimesh.load(textured, process=False)
    mesh = scene if isinstance(scene, trimesh.Trimesh) else trimesh.util.concatenate(list(scene.geometry.values()))
    points = np.asarray(mesh.vertices)
    marks = body.measure(np.c_[points[:, 0], -points[:, 2], points[:, 1]], np.asarray(mesh.faces))
    centers = points[np.asarray(mesh.faces)].mean(axis=1)
    picked = []
    # islands, not a slice: UV seams duplicate the vertices, so what shares vertices is one island
    for island in trimesh.graph.connected_components(mesh.face_adjacency, nodes=np.arange(len(mesh.faces)), min_len=1):
        middle = centers[island].mean(axis=0)
        if middle[1] > marks['neck_base'] and abs(middle[0] - marks['center_x']) < marks['shoulder_reach']:
            picked.append(island)
    if not picked:
        log('The head pass found no head island.')
        return albedo_path, orm_path
    faces = np.concatenate(picked)
    head = mesh.submesh([faces], append=True, repair=False)
    head.export(f'{IN}/head.glb')
    # the same mesh and picture: the picture's head ends where the islands end, so it fits the head's silhouette in the views
    height = points[:, 1].max() - points[:, 1].min()
    hero_path = f"{IN}/{a.get('reference', 'reference.png')}"
    neck_share = float((points[:, 1].max() - head.vertices[:, 1].min()) / height)
    fmap = _face_map(a)
    if fmap:
        # the portrait's head, cut out as the hero's is: where the head ends in it is where the face map puts the head's lowest vertex
        portrait_path = f'{IN}/portrait.png'
        _, down = fmap.to_portrait(np.array([fmap.centre[0]]), np.array([head.vertices[:, 1].min()]))
        _, solid_portrait = solid_of(portrait_path)
        seen = np.nonzero(solid_portrait.any(axis=1))[0]
        portrait_share = float(np.clip((down[0] - seen[0]) / max(seen[-1] - seen[0], 1), 0.2, 1))
        head_crop(portrait_path, neck_share=portrait_share).save(f'{IN}/head_reference.png')
        Image.fromarray(head_alpha(portrait_path, portrait_share)[0]).save(f'{IN}/head_portrait.png')
    else:
        head_crop(hero_path, neck_share=neck_share).save(f'{IN}/head_reference.png')
    # the hero with only its head in it, and how a point of the mesh finds its pixel, as the refine step cut its parts of the hero
    Image.fromarray(head_alpha(hero_path, neck_share)[0]).save(f'{IN}/head_hero.png')
    _, solid = solid_of(hero_path)
    rows, columns = np.nonzero(solid.any(axis=1))[0], np.nonzero(solid.any(axis=0))[0]
    figure = [int(columns[0]), int(columns[-1]), int(rows[0]), int(rows[-1]), float(points[:, 0].min()), float(points[:, 0].max()), float(points[:, 1].min()), float(points[:, 1].max())]
    log(f'Head pass: {len(picked)} islands, {len(faces)} faces')
    # where the head's islands are on the map, with a few pixels of their padding
    from PIL import ImageDraw, ImageFilter
    uv = np.asarray(mesh.visual.uv)[np.asarray(mesh.faces)[faces]]
    from skin.head_coverage import protected_head_mask
    drawn, mask, _ = protected_head_mask(np.asarray(mesh.visual.uv), np.asarray(mesh.faces), faces, size)
    base = _as_float(albedo_path, size)
    # where the head meets the neck, what is laid on the head fades back to the body pass, whose two sides of that seam were painted together: no line at the neck. Only there: a seam inside the
    # head has the same paint on both sides, and fading at those leaves a narrow island dull all over, as a flat patch above the ear
    corners = points[np.asarray(mesh.faces)[faces]]
    levels = np.clip((corners[:, :, 1].mean(axis=1) - marks['neck_base']) / max(0.02 * height, 1e-6), 0, 1)
    edge = Image.new('L', (size, size), 0)
    draw_edge = ImageDraw.Draw(edge)
    for triangle, level in zip(uv, levels):
        draw_edge.polygon([(u * size, (1 - v) * size) for u, v in triangle], fill=int(level * 255))
    edge = edge.filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.GaussianBlur(size / 400))
    ends = np.asarray(edge, dtype=np.float32) / 255 * mask
    albedo, head_orm = base, None
    if a.get('headRepaint', False):
        # The head painted again close up, for a face that has no portrait to come from. It brings finer hair and skin, and it also redraws the head its own way: older, shaded, a little
        # of someone else. With a portrait the face is the portrait's, and the body pass's hair, ears and neck are already of one piece with the rest of her: this is off unless asked for
        small = 1024

        def luminance(values):
            return np.asarray(Image.fromarray((np.clip(values.mean(axis=-1), 0, 1) * 255).astype(np.uint8)).resize((small, small), Image.BILINEAR), dtype=np.float32) / 255

        def detail(values):
            picture = Image.fromarray((luminance(values) * 255).astype(np.uint8))
            rough = np.abs(np.asarray(picture, dtype=np.float32) - np.asarray(picture.filter(ImageFilter.BoxBlur(3)), dtype=np.float32))
            return np.asarray(Image.fromarray(np.clip(rough * 16, 0, 255).astype(np.uint8)).filter(ImageFilter.BoxBlur(24)), dtype=np.float32) / 16

        inside = np.asarray(drawn.resize((small, small), Image.BILINEAR), dtype=np.float32) / 255 > 0.5
        base_light = luminance(base)
        base_detail = detail(base)

        def trust_of(paint):
            """Where this pass really painted. Some seeds lose the sides or the back of the head: what they leave is pale and smooth, or pale with scratches in it, far lighter than the body pass, which has real paint there."""
            pale = np.asarray(Image.fromarray(((luminance(paint) - base_light > 0.2) * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.BoxBlur(4)), dtype=np.float32) / 255
            trust = np.clip((detail(paint) / np.maximum(base_detail, 0.25) - 0.35) / 0.35, 0, 1) * (1 - np.clip(pale * 2, 0, 1))
            return trust, float((pale > 0.5)[inside].mean())

        best = None
        tries = 1
        for attempt in range(tries):
            say('Painting the head', attempt, tries)
            prefix = f'head{attempt}'
            comfy.run(_ultratex_graph({**a, 'seed': int(a.get('seed', 12345)) + attempt * 1000, 'mesh': 'head.glb', 'reference': 'head_reference.png', 'hasAlpha': True, 'prefix': f'texture/{prefix}', 'startFrom': albedo_path, 'hero': f'{IN}/head_hero.png', 'figure': figure, **({'faceMarks': f'{IN}/head_marks.json', 'faceView': f'{IN}/head_portrait.png'} if fmap else {})}))
            head_albedo, head_orm = _find(f'{OUT}/comfy', f'{prefix}*_albedo.png'), _find(f'{OUT}/comfy', f'{prefix}*_orm.png')
            if not head_albedo or not head_orm:
                raise RuntimeError('The head pass saved no maps.')
            paint = _as_float(head_albedo, size)
            trust, washed = trust_of(paint)
            log(f'Head pass, try {attempt + 1}: {washed * 100:.1f}% of the head came out washed')
            if best is None or washed < best['washed']:
                best = {'paint': paint, 'trust': trust, 'washed': washed, 'orm': head_orm, 'views': _find(f'{OUT}/comfy/views', f'{prefix}_*.png')}
        paint, trust = best['paint'], best['trust']
        if best['views']:
            picture = Image.open(best['views']).convert('RGB')
            picture.thumbnail((3072, 3072), Image.LANCZOS)
            picture.save(f'{OUT}/headViews.jpg', quality=90)
        kept = float((1 - trust)[inside].mean())
        log(f'Head pass: the body pass stays on {kept * 100:.1f}% of the head, where this pass painted nothing')
        trust = np.asarray(Image.fromarray((trust * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(12)).resize((size, size), Image.BICUBIC), dtype=np.float32) / 255
        fade = (ends * trust)[..., None]
        albedo = base * (1 - fade) + _head_detail_on_body_colour(base, paint, mask, size) * fade
        head_orm = best['orm']
        # what the two passes painted and how far this one is trusted, before they are joined: what a wrong tone on a head is traced back to
        os.makedirs(f'{OUT}/headpass', exist_ok=True)
        for name, values in (('body', base), ('paint', paint)):
            Image.fromarray((np.clip(values, 0, 1) * 255 + 0.5).astype(np.uint8)).save(f'{OUT}/headpass/{name}.jpg', quality=95, subsampling=0)
        for name, values in (('trust', trust), ('mask', mask), ('ends', ends)):
            Image.fromarray((np.clip(values, 0, 1) * 255 + 0.5).astype(np.uint8)).save(f'{OUT}/headpass/{name}.png')
    if fmap:
        # the face itself comes from the portrait, laid on the relief through the face map: one set of eyes, brows, nose and lips
        try:
            ranges = np.ptp(uv.reshape(-1, 2), axis=0)
            oval_map = np.zeros((size, size), dtype=np.float32)
            albedo, shown, weights = _project_face(mesh, faces, fmap, f'{IN}/portrait.png', albedo, size, float(ranges.max() * size), float(np.ptp(head.vertices[:, 1])), ends, oval_map=oval_map)
            SKIN_PROTECT['face'] = oval_map
            log(f'Face projection: {float((weights > 0.5).sum()) / max(float((np.asarray(drawn) > 0).sum()), 1) * 100:.1f}% of the head texels come from the portrait')
            near = np.nonzero(weights > 0.05)
            r0, r1, c0, c1 = near[0].min(), near[0].max() + 1, near[1].min(), near[1].max() + 1
            margin = int(max(r1 - r0, c1 - c0) * 0.05)
            r0, c0 = max(r0 - margin, 0), max(c0 - margin, 0)
            crop = Image.fromarray((np.clip(shown[r0:r1 + margin, c0:c1 + margin], 0, 1) * 255 + 0.5).astype(np.uint8))
            crop.thumbnail((2048, 2048), Image.LANCZOS)
            crop.save(f'{OUT}/headProjected.jpg', quality=92)
        except Exception as error:
            log(f'Face projection failed ({error}): the head stays as it was painted.')
    if 'face' not in SKIN_PROTECT:
        SKIN_PROTECT['face'] = np.asarray(drawn, dtype=np.float32) / 255
    _save(albedo, f'{OUT}/comfy/_albedo_with_head.png')
    # no metal on a head at all: the metal views read dark hair and beards as chrome, in either pass. A head painted again brings its own roughness
    orm = np.array(_as_float(orm_path, size))
    if head_orm:
        orm[..., 1] = orm[..., 1] * (1 - mask) + _as_float(head_orm, size)[..., 1] * mask
    orm[..., 2] = orm[..., 2] * (1 - mask)
    _save(orm, f'{OUT}/comfy/_orm_with_head.png')
    return f'{OUT}/comfy/_albedo_with_head.png', f'{OUT}/comfy/_orm_with_head.png'


def _pbr_diagnostics(normal, orm):
    """Measured map checks over the entire atlas; unused UV space is included."""
    normal = np.asarray(normal, dtype=np.float32)
    orm = np.asarray(orm, dtype=np.float32)
    if normal.ndim != 3 or orm.ndim != 3 or normal.shape != orm.shape or normal.shape[2] != 3:
        raise ValueError('Normal and ORM maps must have matching RGB dimensions.')
    if not np.isfinite(normal).all() or not np.isfinite(orm).all():
        raise ValueError('PBR maps contain non-finite values.')
    if normal.min() < 0 or normal.max() > 1 or orm.min() < 0 or orm.max() > 1:
        raise ValueError('PBR maps contain values outside the supported range.')
    length = np.linalg.norm(normal * 2 - 1, axis=-1)
    return {'scope': 'entire atlas including unused UV space', 'size': [int(normal.shape[1]), int(normal.shape[0])],
            'normalLengthOutlierShare': round(float(((length < 0.5) | (length > 1.5)).mean()), 6),
            'normalBackwardShare': round(float((normal[..., 2] < 0.5).mean()), 6),
            'roughnessMin': round(float(orm[..., 1].min()), 6), 'roughnessMax': round(float(orm[..., 1].max()), 6),
            'roughnessMean': round(float(orm[..., 1].mean()), 6), 'metalMean': round(float(orm[..., 2].mean()), 6)}


def reference_base(a):
    """Complete and retain the one generative PBR pass before any deterministic finishing."""
    import trimesh
    from paint_mesh import one_material, require_same_surface
    source = f"{IN}/{a.get('mesh', 'mesh.glb')}"
    painter = f'{IN}/reference_painter.glb'
    expected = float(a.get('expectedUvCoverage', 0))
    if not 0 < expected <= 1:
        raise ValueError('A validated template UV coverage fraction is required.')
    material_name = a.get('material')
    if material_name is not None and (not isinstance(material_name, str) or not material_name):
        raise ValueError('The painting material must be a nonempty name.')
    painter_mesh = one_material(source, trimesh.visual.material.PBRMaterial(baseColorTexture=Image.new('RGB', (1, 1), 'white')), material_name=material_name)
    painter_mesh.export(painter, include_normals=True)
    require_same_surface(source, painter, material_name=material_name)
    graph = _ultratex_graph({**a, 'mesh': 'reference_painter.glb'})
    graph['validate_uv'] = {'class_type': 'AIStudioUVValidate', 'inputs': {'prep': ['prep', 0], 'expected': expected, 'size': int(a.get('textureSize', 4096))}}
    graph['albedo']['inputs']['prep'] = ['validate_uv', 0]
    graph['mr']['inputs']['prep'] = ['validate_uv', 0]
    graph['bake']['inputs']['prep'] = ['validate_uv', 0]
    with Comfy() as comfy:
        comfy.run(graph)
    albedo = _find(f'{OUT}/comfy', 'mesh*_albedo.png')
    orm = _find(f'{OUT}/comfy', 'mesh*_orm.png')
    mesh = _find(f'{OUT}/comfy', 'mesh*.glb')
    if not albedo or not orm or not mesh:
        raise RuntimeError('UltraTex saved no complete base mesh and maps.')
    os.makedirs(f'{OUT}/base', exist_ok=True)
    shutil.copy2(albedo, f'{OUT}/base/albedo.png')
    shutil.copy2(orm, f'{OUT}/base/orm.png')
    shutil.copy2(mesh, f'{OUT}/base/mesh.glb')
    files = {'mesh': 'base/mesh.glb', 'albedo': 'base/albedo.png', 'orm': 'base/orm.png'}
    views = _find(f'{OUT}/comfy/views', 'mesh_*.png')
    if views:
        shutil.copy2(views, f'{OUT}/base/views.png')
        files['views'] = 'base/views.png'
    result({'files': files, 'metrics': {'seed': int(a.get('seed', 12345)), 'resolution': int(a.get('resolution', 1024)), 'steps': int(a.get('steps', 12)), 'views': int(a.get('views', 6)), 'textureSize': int(a.get('textureSize', 4096)), 'expectedUvCoverage': expected, 'uvRasterValidated': True, 'material': material_name}})


def reference_finish(a):
    """Finish the checkpoint without a redundant high-to-low normal bake or diffusion."""
    import trimesh
    from paint_mesh import one_material
    size = int(a.get('finalSize', 4096))
    source = f"{IN}/{a.get('mesh', 'mesh.glb')}"
    albedo_path = f"{IN}/{a.get('albedo', 'albedo.png')}"
    orm_path = f"{IN}/{a.get('orm', 'orm.png')}"
    for path in (source, albedo_path, orm_path):
        if not os.path.isfile(path):
            raise ValueError(f'Required PBR base input is missing: {os.path.basename(path)}')
    scene = trimesh.load(source, process=False)
    if isinstance(scene, trimesh.Trimesh):
        painted = scene
    else:
        first = next(iter(scene.geometry.values()))
        painted = one_material(source, getattr(first.visual, 'material', None))
    painted.vertex_normals = _welded_normals(painted)
    os.makedirs(f'{OUT}/comfy', exist_ok=True)
    low = f'{OUT}/comfy/_low.glb'
    painted.export(low, include_normals=True)
    started = time.monotonic()
    occlusion = _bake_occlusion(low, size)
    log(f'Occlusion bake: {time.monotonic() - started:.2f}s')
    albedo = _as_float(albedo_path, size)
    orm = _as_float(orm_path, size).copy()
    orm[..., 0] = _as_float(occlusion, size)[..., 0]
    orm[..., 1] = np.maximum(orm[..., 1], float(a.get('roughFloor', 0.45)))
    orm[..., 2] = 0
    normal = np.broadcast_to(np.array([.5, .5, 1.0], dtype=np.float32), (size, size, 3)).copy()
    os.makedirs(f'{OUT}/maps', exist_ok=True)
    _save(albedo, f'{OUT}/maps/albedo.png')
    _save(normal, f'{OUT}/maps/normal.png')
    _save(orm, f'{OUT}/maps/orm.png')
    painted.visual = trimesh.visual.TextureVisuals(uv=painted.visual.uv, material=trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.open(f'{OUT}/maps/albedo.png'), normalTexture=Image.open(f'{OUT}/maps/normal.png'),
        metallicRoughnessTexture=Image.open(f'{OUT}/maps/orm.png'), occlusionTexture=Image.open(f'{OUT}/maps/orm.png'),
        metallicFactor=1.0, roughnessFactor=1.0, name='person'))
    painted.export(f'{OUT}/mesh.glb', include_normals=True)
    result({'files': {'mesh': 'mesh.glb', 'albedo': 'maps/albedo.png', 'normal': 'maps/normal.png', 'orm': 'maps/orm.png'},
            'metrics': {'normalSource': 'flat tangent normal (no high-to-low bake)', 'pbrDiagnostics': _pbr_diagnostics(normal, orm)}})


def reference_detail(a):
    """Derive restrained tangent and roughness detail from the final albedo."""
    from surface_detail import compose
    albedo = f"{IN}/{a.get('albedo', 'albedo.png')}"
    normal_path = f"{IN}/{a.get('normal', 'normal.png')}"
    orm_path = f"{IN}/{a.get('orm', 'orm.png')}"
    mask_paths = {name: f"{IN}/{a.get(name, name + '.png')}" for name in ('skinMask', 'clothMask', 'garmentUnknown')}
    for path in (albedo, normal_path, orm_path):
        if not os.path.isfile(path):
            raise ValueError(f'Required detail input is missing: {os.path.basename(path)}')
    # The same final projected albedo conditions all three 1x models.
    with Comfy() as comfy:
        normal_pred = _pbrify(comfy, os.path.basename(albedo), '1x-PBRify_NormalV3.pth', 'detail-normal')
        height_pred = _pbrify(comfy, os.path.basename(albedo), '1x-PBRify_Height.pth', 'detail-height')
        rough_pred = _pbrify(comfy, os.path.basename(albedo), '1x-PBRify_RoughnessV2.pth', 'detail-roughness')
    with Image.open(albedo) as image:
        size = image.size
    if size[0] != size[1]:
        raise ValueError('Detail maps require a square atlas')
    for path in (normal_path, orm_path, normal_pred, height_pred, rough_pred):
        with Image.open(path) as image:
            if image.size != size:
                raise ValueError(f'Detail map dimensions do not match the albedo: {os.path.basename(path)}')
    masks = {}
    mask_size = None
    for name, path in mask_paths.items():
        if os.path.exists(path):
            with Image.open(path) as mask:
                if mask_size is None:
                    mask_size = mask.size
                if mask.size != mask_size or mask.width != mask.height:
                    raise ValueError('Material masks must share the same square UV atlas')
                # Preserve discrete class membership when lifting a smaller UV mask.
                if mask.size != size:
                    mask = mask.resize(size, Image.Resampling.NEAREST)
                masks[name] = np.asarray(mask.convert('L'), dtype=np.float32) / 255
    normal, orm, height, diagnostics = compose(_as_float(normal_path), _as_float(orm_path), _as_float(normal_pred),
        _as_float(rough_pred), _as_float(height_pred), skin=masks.get('skinMask'), cloth=masks.get('clothMask'), unknown=masks.get('garmentUnknown'))
    os.makedirs(f'{OUT}/maps', exist_ok=True)
    _save(normal, f'{OUT}/maps/normal.png')
    _save(orm, f'{OUT}/maps/orm.png')
    _save(height, f'{OUT}/maps/height.png')
    result({'files': {'normal': 'maps/normal.png', 'orm': 'maps/orm.png', 'height': 'maps/height.png'},
            'metrics': {'source': 'PBRify 1x high-frequency detail', 'detailDiagnostics': diagnostics}})



def normal_rebake(a):
    """Rebase the retained detail using flat-original and matched-smooth normal bakes."""
    import trimesh
    from PIL import ImageFilter
    from skin.normal_patch import replace_normal
    from skin.normal_transport import transport
    source = f"{IN}/{a.get('mesh', 'mesh.glb')}"
    old_low = f"{IN}/{a.get('oldLow', 'old-low.glb')}"
    old_high = f"{IN}/{a.get('oldHigh', 'old-high.glb')}"
    original_normal = f"{IN}/{a.get('normal', 'normal.png')}"
    if not all(os.path.isfile(path) for path in (source, old_low, old_high, original_normal)):
        raise ValueError('Normal rebake requires the selected texture, its original low/high bake inputs and normal map.')
    resolution = int(a.get('resolution', 4096))
    cage = float(a.get('cage', .0019))
    if resolution < 256 or resolution > 8192 or cage < 0 or not np.isfinite(cage):
        raise ValueError('Invalid normal bake resolution or cage.')
    Image.MAX_IMAGE_PIXELS = None
    os.makedirs(f'{OUT}/normal-rebake', exist_ok=True)
    current = trimesh.load(source, force='mesh', process=False)
    normals = np.asarray(current.vertex_normals, dtype=np.float32)
    if len(normals) != len(current.vertices) or not np.isfinite(normals).all():
        raise ValueError('The selected texture has invalid stored vertex normals.')
    smooth_high = trimesh.Trimesh(vertices=np.asarray(current.vertices), faces=np.asarray(current.faces), vertex_normals=normals, process=False)
    smooth_high.export(f'{OUT}/normal-rebake/smooth-high.glb', include_normals=True)
    say('Recreating the original flat-high normal bake', 0, 3)
    old_path = _bake_normal(old_high, old_low, resolution, cage, high_normals='authored')
    if not old_path or not os.path.exists(old_path):
        raise RuntimeError('The original normal base could not be recreated.')
    shutil.copyfile(old_path, f'{OUT}/normal-rebake/old-base.png')
    say('Baking matched smooth normals', 1, 3)
    new_path = _bake_normal(f'{OUT}/normal-rebake/smooth-high.glb', source, resolution, cage, high_normals='authored')
    if not new_path or not os.path.exists(new_path):
        raise RuntimeError('The matched smooth normal base could not be baked.')
    shutil.copyfile(new_path, f'{OUT}/normal-rebake/smooth-base.png')
    return _compose_normal_bases(source, original_normal, f'{OUT}/normal-rebake/old-base.png', f'{OUT}/normal-rebake/smooth-base.png', resolution, cage)


def normal_recompose(a):
    """Recompose saved bake bases without rerunning either GPU bake."""
    source = f"{IN}/{a.get('mesh', 'mesh.glb')}"
    original_normal = f"{IN}/{a.get('normal', 'normal.png')}"
    old = f"{IN}/{a.get('oldBase', 'old-base.png')}"
    new = f"{IN}/{a.get('smoothBase', 'smooth-base.png')}"
    if not all(os.path.isfile(path) for path in (source, original_normal, old, new)):
        raise ValueError('Normal recompose requires the selected texture, normal map and both retained base bakes.')
    resolution = int(a.get('resolution', 4096))
    cage = float(a.get('cage', .0019))
    if resolution < 256 or resolution > 8192 or cage < 0 or not np.isfinite(cage):
        raise ValueError('Invalid normal bake resolution or cage.')
    os.makedirs(f'{OUT}/normal-rebake', exist_ok=True)
    shutil.copyfile(old, f'{OUT}/normal-rebake/old-base.png')
    shutil.copyfile(new, f'{OUT}/normal-rebake/smooth-base.png')
    return _compose_normal_bases(source, original_normal, f'{OUT}/normal-rebake/old-base.png', f'{OUT}/normal-rebake/smooth-base.png', resolution, cage)


def _compose_normal_bases(source, original_normal, old_path, new_path, resolution, cage):
    from PIL import ImageFilter
    from skin.normal_patch import replace_normal
    from skin.normal_transport import transport
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(original_normal) as original:
        size = original.size
        composed = np.asarray(original.convert('RGB'), dtype=np.uint8)
    if size[0] != size[1]:
        raise ValueError('The selected normal map must be square.')
    def resized(path):
        with Image.open(path) as image:
            return np.asarray(image.convert('RGB').resize(size, Image.Resampling.BICUBIC), dtype=np.uint8)
    old_base, new_base = resized(old_path), resized(new_path)
    # Reproduce the original wild-normal flattening before inverting RNM.
    wild = ((old_base[..., 2].astype(np.float32) / 255 * 2 - 1) < .34).astype(np.uint8) * 255
    wild = np.asarray(Image.fromarray(wild).filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(1.5)), dtype=np.uint8)
    corrected = np.empty_like(composed)
    neutral_corrected = np.empty_like(composed)
    skipped = 0
    neutral_skipped = 0
    say('Transporting retained normal detail', 2, 3)
    for row in range(0, size[1], 128):
        end = min(row + 128, size[1])
        weight = wild[row:end, :, None].astype(np.float32) / 255
        old = old_base[row:end].astype(np.float32) / 255
        old = old * (1 - weight) + np.array([.5, .5, 1.], dtype=np.float32) * weight
        block, count = transport(old, new_base[row:end].astype(np.float32) / 255, composed[row:end].astype(np.float32) / 255)
        corrected[row:end] = (np.clip(block, 0, 1) * 255 + .5).astype(np.uint8)
        neutral_base = np.broadcast_to(np.array([.5, .5, 1.], dtype=np.float32), old.shape)
        neutral_block, neutral_count = transport(old, neutral_base, composed[row:end].astype(np.float32) / 255)
        neutral_corrected[row:end] = (np.clip(neutral_block, 0, 1) * 255 + .5).astype(np.uint8)
        skipped += count
        neutral_skipped += neutral_count
    os.makedirs(f'{OUT}/maps', exist_ok=True)
    Image.fromarray(corrected).save(f'{OUT}/maps/normal.png', compress_level=4)
    Image.fromarray(neutral_corrected).save(f'{OUT}/maps/normal-neutral.png', compress_level=4)
    shutil.copyfile(original_normal, f'{OUT}/normal-rebake/original-normal.png')
    shutil.copyfile(source, f'{OUT}/original.glb')
    integrity = replace_normal(source, f'{OUT}/maps/normal.png', f'{OUT}/mesh.glb')
    neutral_integrity = replace_normal(source, f'{OUT}/maps/normal-neutral.png', f'{OUT}/mesh-neutral.glb')
    sample = new_base[::8, ::8].astype(np.float32) / 127.5 - 1
    sample_length = np.maximum(np.linalg.norm(sample, axis=2), 1e-8)
    angle = np.degrees(np.arccos(np.clip(sample[..., 2] / sample_length, -1, 1)))
    data = {'method': 'recreated flat-high RNM inverse and matched smooth-high RNM reapplication', 'resolution': resolution,
            'outputSize': list(size), 'cage': cage, 'originalWildFlattenedShare': float(wild.mean()) / 255,
            'skippedPixels': skipped, 'neutralSkippedPixels': neutral_skipped, 'totalPixels': size[0] * size[1], 'integrity': integrity, 'neutralIntegrity': neutral_integrity,
            'smoothBaseAngularDegreesAllAtlas': np.percentile(angle, [50, 95, 99]).tolist(),
            'normalDetailPreservedByRNMTransport': True, 'geometryModified': False,
            'limitations': ['Old base is reconstructed, not the original intermediate bake.', 'Generated detail is retained algebraically; the result requires visual inspection.']}
    with open(f'{OUT}/normal-rebake/report.json', 'w') as report:
        json.dump(data, report, indent=2)
    result({'files': {'mesh': 'mesh.glb', 'originalShape': 'original.glb', 'normal': 'maps/normal.png',
                      'originalNormal': 'normal-rebake/original-normal.png', 'neutralNormal': 'maps/normal-neutral.png', 'neutralMesh': 'mesh-neutral.glb', 'oldNormalBase': 'normal-rebake/old-base.png',
                      'smoothNormalBase': 'normal-rebake/smooth-base.png', 'normalReport': 'normal-rebake/report.json'},
            'metrics': {'normalRebake': data}})

def _albedo_polish_graph(seed):
    """One initialized albedo-only UltraTex pass; no PBR or retry graph."""
    graph = _ultratex_graph({'mesh': 'body.glb', 'reference': 'reference.png', 'prefix': 'polish/body',
                            'resolution': 1024, 'steps': 8, 'seed': int(seed), 'views': 6,
                            'textureSize': 4096, 'weldedNormals': True})
    graph.pop('mr', None)
    graph.pop('mr_lora', None)
    graph['bake']['inputs'].pop('metallic_roughness_views', None)
    graph['polish_init'] = {'class_type': 'AIStudioAtlasInit', 'inputs': {
        'prep': ['prep', 0], 'texture': f'{IN}/body-albedo.png', 'resolution': 1024}}
    graph['albedo']['inputs'].update({'init_views': ['polish_init', 0], 'denoise': .2})
    graph['initialViews'] = {'class_type': 'SaveImage', 'inputs': {'images': ['polish_init', 0], 'filename_prefix': 'polish/initial'}}
    return graph


def albedo_polish(a):
    """One initialized, protected upper-body albedo restoration pass."""
    from skin.albedo_polish import prepare, composite, replace_body_albedo
    source = f"{IN}/{a.get('mesh', 'mesh.glb')}"
    reference = f"{IN}/{a.get('reference', 'reference.png')}"
    if not os.path.isfile(source) or not os.path.isfile(reference):
        raise ValueError('Selected texture and its original reference are required.')
    os.makedirs(f'{OUT}/polish', exist_ok=True)
    shutil.copyfile(source, f'{OUT}/original.glb')
    say('Preparing protected upper-body atlas', 0, 3)
    mesh, info = prepare(source, f'{IN}/body.glb', f'{IN}/body-albedo.png', f'{OUT}/polish/mask.png')
    _export_welded_normals(mesh, f'{IN}/body.glb')
    shutil.copyfile(f'{IN}/body-albedo.png', f'{OUT}/polish/original-albedo.png')
    seed = int(a.get('seed', 12345))
    say('Polishing the existing upper-body paint', 1, 3)
    with Comfy() as comfy:
        history = comfy.run(_albedo_polish_graph(seed))
    baked = _find(f'{OUT}/comfy', 'body*_albedo.png')
    if not baked:
        raise RuntimeError('UltraTex did not save the albedo bake.')
    say('Compositing the protected atlas region', 2, 3)
    changes = composite(f'{IN}/body-albedo.png', baked, f'{OUT}/polish/mask.png', f'{OUT}/polish/albedo.png')
    integrity = replace_body_albedo(source, f'{OUT}/polish/albedo.png', f'{OUT}/mesh.glb', info['bodyImageIndices'])
    initial = saved(history, 'initialViews')
    files = {'mesh': 'mesh.glb', 'originalShape': 'original.glb', 'originalAlbedo': 'polish/original-albedo.png',
             'albedo': 'polish/albedo.png', 'polishMask': 'polish/mask.png', 'polishReport': 'polish/report.json'}
    for index, path in enumerate(initial):
        target = f'polish/initial-{index}.png'; shutil.copyfile(path, f'{OUT}/{target}'); files[f'initialView{index}'] = target
    painted = saved(history, 'views')
    if painted:
        shutil.copyfile(painted[0], f'{OUT}/polish/painted-views.png'); files['polishedViews'] = 'polish/painted-views.png'
    report = {**info, **changes, **integrity, 'seed': seed, 'views': 6, 'resolution': 1024,
              'steps': 8, 'denoise': .2, 'tries': 1, 'temporaryBakeResolution': 4096,
              'note': 'Diagnostic albedo restoration; visual review required.'}
    with open(f'{OUT}/polish/report.json', 'w') as stream: json.dump(report, stream, indent=2)
    result({'files': files, 'metrics': {'albedoPolish': report}})


def _lab(rgb):
    c = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = (c @ np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]], dtype=np.float32).T) / np.array([0.95047, 1, 1.08883], dtype=np.float32)
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def _unlab(lab):
    fy = (lab[..., 0] + 16) / 116
    f = np.stack([fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200], axis=-1)
    xyz = np.where(f ** 3 > 0.008856, f ** 3, (f - 16 / 116) / 7.787) * np.array([0.95047, 1, 1.08883], dtype=np.float32)
    c = xyz @ np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]], dtype=np.float32).T
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def _skin_pixels(rgb, lab):
    """Light, warm, modestly saturated pixels: skin as an anime picture draws it (not hair, cloth or the white ground)."""
    return (rgb[..., 0] > rgb[..., 1]) & (rgb[..., 1] > rgb[..., 2]) & (lab[..., 0] > 45) & (lab[..., 1] > 3) & (lab[..., 1] < 30) & (lab[..., 2] > 8) & (lab[..., 2] < 35)


def _hair_pixels(rgb, lab):
    """Light, nearly neutral pixels that are not skin: pale hair (the picture's lavender, silver, blonde) as opposed to skin, dark cloth and the white ground."""
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    return (lab[..., 0] > 45) & (lab[..., 0] < 93) & (chroma < 18) & ~_skin_pixels(rgb, lab)


def _match_reference(albedo, reference_path, a):
    """The sampler paints a little darker and warmer than the concept picture it is given (measured on the skin of the same figure: Lab L 86 and b 12 in the picture, L 77-80 painted; the few-step
    distilled model is warmer still). The baked albedo takes the picture back: a clamped lightness gain on everything (with a shoulder, so dark cloth and highlights barely move) and a clamped a/b
    shift on skin and on pale hair, each by its own median, so that nothing else changes colour."""
    from scipy import ndimage
    ref = np.asarray(Image.open(reference_path).convert('RGB'), dtype=np.float32) / 255
    ref = ref[::2, ::2]
    ref_lab = _lab(ref)
    small = albedo[::4, ::4]
    small_lab = _lab(small)
    limit = float(a.get('matchMaxShift', 10.0))
    lab = _lab(albedo)
    report = {'applied': False}
    gain = 1.0
    shifts = []
    for name, pick in (('skin', _skin_pixels), ('hair', _hair_pixels)):
        wanted, found = pick(ref, ref_lab), pick(small, small_lab)
        if wanted.sum() < 2000 or found.sum() < 2000:
            continue
        want, have = np.median(ref_lab[wanted], axis=0), np.median(small_lab[found], axis=0)
        shift = np.clip(want[1:] - have[1:], -limit, limit)
        if name == 'skin':
            gain = float(np.clip(want[0] / max(have[0], 1), 1.0, 1 + float(a.get('matchMaxGain', 0.14))))
        soft = ndimage.gaussian_filter(pick(albedo, lab).astype(np.float32), albedo.shape[0] / 512)
        shifts.append((soft, shift))
        report[name] = {'reference': want.round(1).tolist(), 'before': have.round(1).tolist(), 'shift': shift.round(2).tolist()}
        report['applied'] = True
    if not report['applied']:
        return albedo, report
    lab[..., 0] = lab[..., 0] * (1 + (gain - 1) * (1 - np.clip(lab[..., 0] / 100, 0, 1) ** 4))
    for soft, shift in shifts:
        lab[..., 1] += shift[0] * soft
        lab[..., 2] += shift[1] * soft
    out = _unlab(lab).astype(np.float32)
    report['gain'] = round(gain, 3)
    after = _lab(out[::4, ::4])
    for name, pick in (('skin', _skin_pixels), ('hair', _hair_pixels)):
        if name in report:
            report[name]['after'] = np.median(after[pick(small, small_lab)], axis=0).round(1).tolist()
    return out, report


def _prefetch(a):
    """Reads the model files into the page cache on a thread while ComfyUI starts and UltraTex prepares the views: the sampler's first step otherwise waits for 18 GB off the disk (6 to 25 s, by what ran before)."""
    import threading
    names = [f"diffusion_models/{a.get('model', 'flux-2-klein-base-9b.safetensors')}", 'text_encoders/qwen_3_8b_fp8mixed.safetensors', 'vae/flux2-vae.safetensors', 'loras/ultratex_flux2.safetensors', 'loras/ultratex_flux2_mr.safetensors']
    if a.get('distill'):
        names.append('loras/flux2-klein/flux-2-klein-9b_distill_lora_avg_rank_345_bf16.safetensors')

    def read():
        for name in names:
            try:
                with open(f'/models/{name}', 'rb', buffering=0) as file:
                    while file.read(64 << 20):
                        pass
            except OSError:
                pass
    threading.Thread(target=read, daemon=True).start()


def _even_skin(albedo, mesh, a):
    """The skin pass over the finished albedo (skin/even.py): one tone, no patches, steps, seams or drawn lines, the cloth flat with a clean edge. The face's own paint, found by the head pass, is left alone; without it
    (no portrait) the pass does not run, as it could not tell a lip from a stain."""
    from scipy import ndimage
    from skin.even import even_skin
    protect = SKIN_PROTECT.get('face')
    if protect is None:
        return albedo, {'applied': False, 'why': 'the face is not known'}
    size = albedo.shape[0]
    drawn = Image.new('L', (size, size), 0)
    draw = ImageDraw.Draw(drawn)
    uv = np.asarray(mesh.visual.uv)
    for triangle in uv[np.asarray(mesh.faces)]:
        draw.polygon([(float(u) * size, (1 - float(v)) * size) for u, v in triangle], fill=255)
    protect = np.clip(protect, 0, 1)
    if protect.shape[0] != size:
        protect = np.asarray(Image.fromarray((protect * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR), dtype=np.float32) / 255
    # the oval has holes where the depth test refused a texel (an eye's corner turning from the camera): they are the face too, so the oval is closed over them at a quarter of the size, and grown a little,
    # so no edge of it is flattened
    small = np.asarray(Image.fromarray((protect * 255).astype(np.uint8)).resize((size // 4, size // 4), Image.BILINEAR), dtype=np.float32) / 255 > 0.3
    small = ndimage.binary_fill_holes(ndimage.binary_closing(small, structure=np.ones((3, 3), bool), iterations=max(size // 220, 4)))
    closed = np.asarray(Image.fromarray((small * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR), dtype=np.float32) / 255
    protect = np.clip(ndimage.gaussian_filter(ndimage.maximum_filter(np.maximum(protect, closed), size=max(size // 400, 3)), size / 260) * 1.15, 0, 1)
    os.makedirs(f'{OUT}/maps', exist_ok=True)
    Image.fromarray((protect * 255 + 0.5).astype(np.uint8)).save(f'{OUT}/maps/face-weight.png')
    return even_skin(albedo, np.asarray(drawn) > 0, protect, strength=float(a.get('skinEven', 1.0)))


def _paint_nails(albedo, mesh, a, tone):
    """Small clean nails on every fingertip and toe (skin/nails.py): found on the high-poly (the toes are only a row of steps on the smoothed quads), painted on the atlas through the UV mesh's own texels.
    The backs of the hands face front in the T-pose (`palmsFace` says otherwise)."""
    import trimesh
    import body
    from skin.nails import foot_frames, hand_frames, paint_nails
    high = trimesh.load(f"{IN}/{a.get('high', 'high.glb')}", force='mesh', process=False)
    sharp, sharp_faces = np.asarray(high.vertices, dtype=np.float64), np.asarray(high.faces)
    points, faces = np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces)
    height = float(np.ptp(sharp[:, 1]))
    marks = body.measure(np.c_[sharp[:, 0], -sharp[:, 2], sharp[:, 1]], sharp_faces)
    dorsal = (0, 0, 1) if a.get('palmsFace', 'front') == 'back' else (0, 0, -1)
    frames, found = [], {}
    for sign, side in ((1, 'left'), (-1, 'right')):
        hand = hand_frames(sharp, sharp_faces, float(marks['wrist_reach']), height, sign, dorsal)
        foot = foot_frames(sharp, float(marks['ankle']), height, sign)
        found[f'{side}Hand'], found[f'{side}Foot'] = len(hand), len(foot)
        frames += hand + foot
    if not frames:
        return albedo, found
    tips = np.array([frame['tip'] for frame in frames])
    from scipy.spatial import cKDTree
    near = cKDTree(tips).query(points, distance_upper_bound=0.03 * height, workers=-1)[0] < np.inf
    corners = faces[near[faces].any(axis=1)]
    normals = _welded_normals(mesh)
    rows, columns, position, normal = _uv_surface_samples(points, normals, np.asarray(mesh.visual.uv), corners, albedo.shape[0])
    albedo, texels = paint_nails(albedo, rows, columns, position, normal, frames, tone, strength=float(a.get('nails', 1.0)))
    found['texels'] = texels
    return albedo, found


def texture(a):
    """Step 10, the research's chain: UltraTex on FLUX.2 Klein base 9B (10 views, 2048 at 25 steps, the UVs kept, 4K bake, albedo + metallic/roughness), Bake Forger's normal map from the high-poly,
    4x-PBRify to 8K, 1x-PBRify normal, height and roughness, and an occlusion bake of its own. The Game tier stops at 2K maps. The finished GLB holds the maps; each map is also kept alone."""
    import trimesh
    size = int(a.get('finalSize', 4096))
    phases, mark = {}, [time.monotonic()]

    def lap(name):
        now = time.monotonic()
        phases[name] = round(now - mark[0], 1)
        mark[0] = now
        log(f'Phase {name}: {phases[name]}s')
    _prefetch(a)
    repaint = bool(a.get('headPass', True) and a.get('headRepaint', False))
    with Comfy() as comfy:
        lap('comfyStart')
        comfy.run(_ultratex_graph({**a, 'mesh': 'mesh.glb'}))
        lap('ultratex')
        albedo_4k = _find(f'{OUT}/comfy', 'mesh*_albedo.png')
        orm_4k = _find(f'{OUT}/comfy', 'mesh*_orm.png')
        textured = _find(f'{OUT}/comfy', 'mesh*.glb')
        if not albedo_4k or not orm_4k or not textured:
            raise RuntimeError('UltraTex saved no maps.')
        if repaint:
            # the head painted again close up needs this ComfyUI; the plain head pass does not, so it runs below, beside the bakes
            albedo_4k, orm_4k = _paint_head(comfy, a, int(a.get('textureSize', 4096)), albedo_4k, orm_4k, textured)
            lap('head')
    # ComfyUI is gone and its card is free for Blender. The bakes read only the mesh UltraTex wrote, not its paint, so they run while the head's face is laid on the albedo
    resolution = int(a.get('textureSize', 4096))
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(max_workers=2)
    futures = {}
    if not a.get('headOnly'):
        say('Baking the normal map', 0, 1)
        # one set of smooth normals, the same across UV seams, for the bake and for the finished file: a tangent map only reads right on the normals it was baked on
        scene = trimesh.load(textured, process=False)
        if isinstance(scene, trimesh.Trimesh):
            painted = scene
        else:
            from paint_mesh import one_material
            first = next(iter(scene.geometry.values()))
            painted = one_material(textured, getattr(first.visual, 'material', None))
        painted.vertex_normals = _welded_normals(painted)
        low_poly = f'{OUT}/comfy/_low.glb'
        painted.export(low_poly, include_normals=True)
        futures['normal'] = pool.submit(_bake_normal, f"{IN}/{a.get('high', 'high.glb')}", low_poly, resolution, float(a.get('cage', 0.0019)), a.get('highNormals', 'smooth'))
        futures['occlusion'] = pool.submit(_bake_occlusion, low_poly, resolution)
    if a.get('headPass', True) and not repaint:
        albedo_4k, orm_4k = _paint_head(None, a, resolution, albedo_4k, orm_4k, textured)
        lap('head')
    if a.get('headOnly'):
        # a look at the head pass alone, without the bakes and the upscales
        os.makedirs(f'{OUT}/maps', exist_ok=True)
        shutil.copy2(albedo_4k, f'{OUT}/maps/albedo.png')
        painted_views = _find(f'{OUT}/comfy/views', 'mesh_*.png')
        if painted_views:
            picture = Image.open(painted_views).convert('RGB')
            picture.thumbnail((3072, 3072), Image.LANCZOS)
            picture.save(f'{OUT}/views.jpg', quality=90)
        shutil.copy2(textured, f'{OUT}/textured.glb')
        result({'files': {'albedo': 'maps/albedo.png', 'views': 'views.jpg', 'headViews': 'headViews.jpg', 'textured': 'textured.glb', **({'projected': 'headProjected.jpg'} if os.path.exists(f'{OUT}/headProjected.jpg') else {})}, 'metrics': {'seed': int(a.get('seed', 12345))}})
        return
    baked_normal = futures['normal'].result()
    baked_occlusion = futures['occlusion'].result()
    pool.shutdown()
    lap('bakes')
    if not baked_normal:
        raise RuntimeError('Bake Forger made no normal map.')
    if size <= resolution:
        albedo = _as_float(albedo_4k, size)
        detail_normal = detail_rough = height = None
        final = {'albedo': albedo}
    else:
        with Comfy() as comfy:
            shutil.copy2(albedo_4k, f'{IN}/_albedo.png')
            up = _pbrify(comfy, '_albedo.png', '4x-PBRify_UpscalerV4.pth', 'albedo', size)
            shutil.copy2(up, f'{IN}/_albedo8k.png')
            detail_normal = _pbrify(comfy, '_albedo8k.png', '1x-PBRify_NormalV3.pth', 'normal')
            height = _pbrify(comfy, '_albedo8k.png', '1x-PBRify_Height.pth', 'height')
            detail_rough = _pbrify(comfy, '_albedo8k.png', '1x-PBRify_RoughnessV2.pth', 'roughness')
        albedo = _as_float(up, size)
        lap('pbrify')
    say('Writing the maps', 0, 3)
    os.makedirs(f'{OUT}/maps', exist_ok=True)
    if not a.get('metal'):
        # the metal views did find one thing: plain dark cloth, on which the paint leaves highlights as if it were vinyl. They shine as streaks under any real light, so the cloth keeps its own colour and seams, and little else
        from PIL import ImageFilter
        cloth = (_as_float(orm_4k, size)[..., 2] > 0.4) & (albedo.mean(axis=-1) < 0.35)
        if cloth.mean() > 0.005:
            soft = np.asarray(Image.fromarray((cloth * 255).astype(np.uint8)).filter(ImageFilter.MedianFilter(5)).filter(ImageFilter.GaussianBlur(2)), dtype=np.float32)[..., None] / 255
            colour = np.median(albedo[cloth], axis=0)
            calm = np.minimum(colour + (albedo - colour) * 0.35, colour * 1.5)
            albedo = albedo * (1 - soft) + calm * soft
            log(f'Plain cloth on {float(cloth.mean()) * 100:.1f}% of the map, its colour {colour.round(3).tolist()}')
    matched = {'applied': False}
    if a.get('matchReference', True) and os.path.exists(f"{IN}/{a.get('reference', 'reference.png')}"):
        try:
            albedo, matched = _match_reference(albedo, f"{IN}/{a.get('reference', 'reference.png')}", a)
            log(f'Colour match to the reference: {matched}')
        except Exception as error:
            log(f'Colour match failed ({error}): the albedo stays as baked.')
    even_report = {'applied': False}
    if float(a.get('skinEven', 1.0)) > 0:
        try:
            albedo, even_report = _even_skin(albedo, painted, a)
            log(f'Skin made even: {even_report}')
            if even_report.get('applied') and float(a.get('nails', 1.0)) > 0:
                albedo, nail_report = _paint_nails(albedo, painted, a, even_report['tone'])
                even_report['nails'] = nail_report
                log(f'Nails: {nail_report}')
        except Exception as error:
            log(f'The skin pass failed ({error}): the albedo stays as baked.')
    _save(albedo, f'{OUT}/maps/albedo.png')
    base_normal = _as_float(baked_normal, size)
    # a texel whose bake came out tilted past 70 degrees read the inside of a fold, not the surface: flat there, or it shades black. A real wrinkle never tilts that far on smooth normals
    from PIL import ImageFilter
    wild = ((base_normal[..., 2] * 2 - 1) < 0.34).astype(np.uint8) * 255
    wild = np.asarray(Image.fromarray(wild).filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(1.5)), dtype=np.float32)[..., None] / 255
    log(f'The normal bake: {float(wild.mean()) * 100:.3f}% of the map was wild and went flat')
    base_normal = base_normal * (1 - wild) + np.array([0.5, 0.5, 1.0], dtype=np.float32) * wild
    if detail_normal:
        # PBRify's normals are DirectX's, Y down the map (measured against its own height map); glTF's Y points up it
        detail = _as_float(detail_normal, size)
        detail[..., 1] = 1 - detail[..., 1]
        normal = _blend_normals(base_normal, detail, float(a.get('detailNormal', 0.25)))
    else:
        normal = base_normal
    _save(normal, f'{OUT}/maps/normal.png')
    say('Writing the maps', 1, 3)
    # glTF's ORM: R occlusion, G roughness, B metallic. UltraTex's roughness carries the material; PBRify's its fine grain, high-passed
    orm = np.array(_as_float(orm_4k, size))
    orm[..., 0] = _as_float(baked_occlusion, size)[..., 0]
    # its metal views read dark cloth and hands as metal, which then shine in streaks. A bare person wears nothing metal; a piece of gear says it can
    if not a.get('metal'):
        orm[..., 2] = 0
    # nothing that is not metal is as glossy as UltraTex paints skin: it reads as wet
    floor = float(a.get('roughFloor', 0.55))
    orm[..., 1] = np.where(orm[..., 2] < 0.5, np.maximum(orm[..., 1], floor), orm[..., 1])
    if detail_rough:
        grain = _as_float(detail_rough, size)[..., 0]
        small = np.asarray(Image.fromarray((grain * 255).astype(np.uint8)).resize((size // 16, size // 16), Image.BILINEAR).resize((size, size), Image.BILINEAR), dtype=np.float32) / 255
        orm[..., 1] = np.clip(orm[..., 1] + (grain - small) * float(a.get('detailRough', 0.5)), 0.04, 1)
    _save(orm, f'{OUT}/maps/orm.png')
    say('Writing the maps', 2, 3)
    files = {'albedo': 'maps/albedo.png', 'normal': 'maps/normal.png', 'orm': 'maps/orm.png'}
    if height:
        copy(height, f'{OUT}/maps/height.png')
        files['height'] = 'maps/height.png'
    # the mesh as UltraTex wrote it (its seams duplicated, its UVs kept), with the final maps on it
    mesh = painted
    Image.MAX_IMAGE_PIXELS = None
    mesh.visual = trimesh.visual.TextureVisuals(uv=mesh.visual.uv, material=trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.open(f'{OUT}/maps/albedo.png'), metallicRoughnessTexture=Image.open(f'{OUT}/maps/orm.png'), normalTexture=Image.open(f'{OUT}/maps/normal.png'), occlusionTexture=Image.open(f'{OUT}/maps/orm.png'),
        metallicFactor=1.0, roughnessFactor=1.0, name='person',
    ))
    mesh.vertex_normals = _welded_normals(mesh)
    mesh.export(f'{OUT}/mesh.glb', include_normals=True)
    files['mesh'] = 'mesh.glb'
    Image.MAX_IMAGE_PIXELS = None
    painted_views = _find(f'{OUT}/comfy/views', 'mesh_*.png')
    if painted_views:
        picture = Image.open(painted_views).convert('RGB')
        picture.thumbnail((3072, 3072), Image.LANCZOS)
        picture.save(f'{OUT}/views.jpg', quality=90)
        files['views'] = 'views.jpg'
    if os.path.exists(f'{OUT}/headViews.jpg'):
        files['headViews'] = 'headViews.jpg'
    if os.path.exists(f'{OUT}/headProjected.jpg'):
        files['projected'] = 'headProjected.jpg'
    for name, file in (('headBody', 'body.jpg'), ('headPaint', 'paint.jpg'), ('headTrust', 'trust.png'), ('headMask', 'mask.png'), ('headEnds', 'ends.png')):
        if os.path.exists(f'{OUT}/headpass/{file}'):
            files[name] = f'headpass/{file}'
    for folder in ('comfy', 'bake'):
        shutil.rmtree(f'{OUT}/{folder}', ignore_errors=True)
    os.path.exists(f'{OUT}/preview.jpg') and os.remove(f'{OUT}/preview.jpg')
    lap('writes')
    result({'files': files, 'metrics': {'phases': phases, 'colourMatch': matched, 'skinEven': even_report, 'size': size, 'views': int(a.get('views', 10)), 'resolution': int(a.get('resolution', 2048)), 'steps': int(a.get('steps', 25)), 'seed': int(a.get('seed', 12345)), 'pbrDiagnostics': _pbr_diagnostics(normal, orm)}})


# ---- Fast looks: UltraTex on the Klein GGUF, Idol Turbo ------------------------------------------------------------------------

def texture_gguf(a):
    """Texture (step 10), Bit's fast look: UltraTex's own graph (visualbruno's nodes) with the diffusion model loaded from the FLUX.2 Klein base 9B Q4_0 GGUF (city96's UnetLoaderGGUF), six views at 1024
    in 12 steps (the GGUF workflow of the research's UltraTex family), the UVs kept, a 2K bake. Albedo and metallic/roughness only: no normal bake, no PBRify. Never the output."""
    settings = {'resolution': 1024, 'steps': 12, 'views': 6, 'textureSize': 2048, **a, 'mesh': a.get('mesh', 'mesh.glb')}
    graph = _ultratex_graph(settings)
    graph['model'] = {'class_type': 'UnetLoaderGGUF', 'inputs': {'unet_name': a.get('model', 'flux-2-klein-base-9b-Q4_0.gguf')}}
    with Comfy() as comfy:
        comfy.run(graph)
    albedo = _find(f'{OUT}/comfy', 'mesh*_albedo.png')
    orm = _find(f'{OUT}/comfy', 'mesh*_orm.png')
    textured = _find(f'{OUT}/comfy', 'mesh*.glb')
    if not albedo or not orm or not textured:
        raise RuntimeError('UltraTex saved no maps.')
    os.makedirs(f'{OUT}/maps', exist_ok=True)
    copy(albedo, f'{OUT}/maps/albedo.png')
    copy(orm, f'{OUT}/maps/orm.png')
    copy(textured, f'{OUT}/mesh.glb')
    shutil.rmtree(f'{OUT}/comfy', ignore_errors=True)
    os.path.exists(f'{OUT}/preview.jpg') and os.remove(f'{OUT}/preview.jpg')
    result({'files': {'mesh': 'mesh.glb', 'albedo': 'maps/albedo.png', 'orm': 'maps/orm.png'}, 'metrics': {
        'size': int(settings['textureSize']), 'views': int(settings['views']), 'resolution': int(settings['resolution']), 'steps': int(settings['steps']), 'seed': int(settings.get('seed', 12345)), 'model': graph['model']['inputs']['unet_name']}})


def _idol_graph(a):
    """Idol Turbo as Comfy-Org's Idol workflow template wires it (workflow_templates 3d_idol_image_to_gaussian_splat: BiRefNet matte, TripoSplat preprocess and conditioning, the Idol checkpoint, the
    TripoSplat decode), with the model card's turbo settings: 5 steps, CFG 1.0, the slow phase LoRA for the high-noise steps (the first 4 of 5, shifted t from 1 to 0.5) and the fast one to finish."""
    steps = int(a.get('steps', 5))
    seed = int(a.get('seed', 46))
    split = int(a.get('split', max(1, round(steps * 0.8))))
    sampler = {'cfg': 1.0, 'sampler_name': a.get('sampler', 'euler'), 'scheduler': a.get('scheduler', 'simple'), 'steps': steps, 'noise_seed': seed}
    return {
        'image': {'class_type': 'LoadImage', 'inputs': {'image': a.get('reference', 'reference.png')}},
        'bg': {'class_type': 'LoadBackgroundRemovalModel', 'inputs': {'bg_removal_name': 'birefnet.safetensors'}},
        'mask': {'class_type': 'RemoveBackground', 'inputs': {'bg_removal_model': ['bg', 0], 'image': ['image', 0]}},
        'prep': {'class_type': 'TripoSplatPreprocessImage', 'inputs': {'image': ['image', 0], 'mask': ['mask', 0], 'erode_radius': 1, 'size': 1024}},
        'dino': {'class_type': 'CLIPVisionLoader', 'inputs': {'clip_name': 'dino_v3_vit_h_bf16.safetensors'}},
        'flux2_vae': {'class_type': 'VAELoader', 'inputs': {'vae_name': 'flux2-vae.safetensors'}},
        'decoder': {'class_type': 'VAELoader', 'inputs': {'vae_name': 'idol_decoder_fp16.safetensors'}},
        'cond': {'class_type': 'TripoSplatConditioning', 'inputs': {'clip_vision': ['dino', 0], 'vae': ['flux2_vae', 0], 'image': ['prep', 0]}},
        'unet': {'class_type': 'UNETLoader', 'inputs': {'unet_name': 'idol_fp16.safetensors', 'weight_dtype': 'default'}},
        'slow': {'class_type': 'LoraLoaderModelOnly', 'inputs': {'model': ['unet', 0], 'lora_name': 'idol_turbo_slow_comfy.safetensors', 'strength_model': 1.0}},
        'fast': {'class_type': 'LoraLoaderModelOnly', 'inputs': {'model': ['unet', 0], 'lora_name': 'idol_turbo_fast_comfy.safetensors', 'strength_model': 1.0}},
        'high_noise': {'class_type': 'KSamplerAdvanced', 'inputs': {
            'model': ['slow', 0], 'add_noise': 'enable', **sampler, 'positive': ['cond', 0], 'negative': ['cond', 1], 'latent_image': ['cond', 2],
            'start_at_step': 0, 'end_at_step': split, 'return_with_leftover_noise': 'enable'}, '_label': 'Drawing the shape (high noise)'},
        'low_noise': {'class_type': 'KSamplerAdvanced', 'inputs': {
            'model': ['fast', 0], 'add_noise': 'disable', **sampler, 'positive': ['cond', 0], 'negative': ['cond', 1], 'latent_image': ['high_noise', 0],
            'start_at_step': split, 'end_at_step': 10000, 'return_with_leftover_noise': 'disable'}, '_label': 'Drawing the shape (low noise)'},
        'decode': {'class_type': 'VAEDecodeTripoSplat', 'inputs': {'samples': ['low_noise', 0], 'vae': ['decoder', 0], 'num_gaussians': int(a.get('gaussians', 262144)), 'seed': seed}, '_label': 'Decoding the Gaussians'},
        'file': {'class_type': 'SplatToFile3D', 'inputs': {'splat': ['decode', 0], 'format': 'ply'}},
        'save': {'class_type': 'SaveGLB', 'inputs': {'mesh': ['file', 0], 'filename_prefix': 'idol/splat'}},
        'render': {'class_type': 'RenderSplat', 'inputs': {
            'splat': ['decode', 0], 'width': 1024, 'height': 1024, 'frames': 1, 'splat_scale': 1.0, 'sharpen': 2.0, 'headlight_shading': 0.0, 'opacity_threshold': 0.0,
            'render_style': 'color', 'background': '#848484'}, '_label': 'Rendering a picture'},
        'picture': {'class_type': 'SaveImage', 'inputs': {'images': ['render', 0], 'filename_prefix': 'idol/preview'}},
    }


def idol(a):
    """Shape (step 3), Bit's fast look at a figure as splats: Idol Turbo, five steps from the hero. Makes the splat file (a standard 3D Gaussian Splat .ply) and one picture of it, not a mesh. Never the output."""
    started = time.time()
    with Comfy() as comfy:
        entry = comfy.run(_idol_graph(a))
    splat = _find(f'{OUT}/comfy', 'splat*.ply')
    pictures = saved(entry, 'picture')
    if not splat or not pictures:
        raise RuntimeError('Idol saved no splat or no picture.')
    copy(splat, f'{OUT}/gaussians.ply')
    copy(pictures[0], f'{OUT}/preview.png')
    count = None
    with open(f'{OUT}/gaussians.ply', 'rb') as file:
        for line in file:
            if line.startswith(b'element vertex'):
                count = int(line.split()[2])
            if line.startswith(b'end_header'):
                break
    shutil.rmtree(f'{OUT}/comfy', ignore_errors=True)
    os.path.exists(f'{OUT}/preview.jpg') and os.remove(f'{OUT}/preview.jpg')
    result({'files': {'splat': 'gaussians.ply', 'preview': 'preview.png'}, 'metrics': {
        'gaussians': count, 'steps': int(a.get('steps', 5)), 'seed': int(a.get('seed', 46)), 'seconds': round(time.time() - started, 1)}})


def lod(a):
    """LODTailor: the research's A/B retopo, 8 to 15k triangles, in Blender as its node runs it: voxel rebuild, then passes of decimation."""
    faces = int(a.get('faces', 12000))
    run(['blender', '--background', '--python', f'{COMFY}/custom_nodes/LODTailor/decimate_only.py', '--', '--input', f"{IN}/{a.get('mesh', 'mesh.glb')}", '--output', f'{OUT}/mesh.glb',
         '--tris', str(faces), '--passes', str(a.get('passes', 3)), '--tolerance', '1.05', '--intermediate-ratio', '0.5', '--last-ratio', '0.25', '--final-ratio', '0.2',
         '--relative-voxel-size', str(a.get('voxel', 0.0015)), '--minimum-voxel-size', '1e-6', '--seal-distance', '0.0001', '--seal-max-steps', '100', '--triangulate', '--voxel', '--seal-keep-trying'], 'LODTailor')
    result({'files': {'mesh': 'mesh.glb'}, 'metrics': {'target': faces}})


def masks(a):
    """SAM 3.1 finds what is named in each picture, as Model Studio's Dissect does. `classes` ({"hair": ["hair"], "jacket": ["jacket", "hoodie"]}, or `find` as one comma list where each phrase is its own class) says what
    is wanted, one class at a time: masks/<class>/<picture>.png, and masks/<picture>.png the union of all of them. Black and white, white where it is worn."""
    import glob
    os.makedirs(f'{OUT}/masks', exist_ok=True)
    wanted = a.get('classes')
    if not isinstance(wanted, dict) or not wanted:
        wanted = {name.strip(): [name.strip()] for name in str(a.get('find', 'clothes, shoes')).split(',') if name.strip()}
    classes = {}
    for label, phrases in wanted.items():
        names = [str(phrases)] if isinstance(phrases, str) else [str(phrase) for phrase in phrases]
        # a pair often gives one good match and one it doubts: each of a pair is asked for too
        names += [f'{side} {name[:-1]}' for name in names if name.endswith(('boots', 'shoes', 'gloves', 'socks', 'sneakers', 'sandals')) for side in ('left', 'right')]
        classes[str(label)] = names
    pictures = sorted(glob.glob(f'{IN}/views/*.png')) + sorted(glob.glob(f'{IN}/*.png'))
    # on white, as a picture of a person comes: what is under a cut-out's alpha is anything at all
    os.makedirs(f'{IN}/_white', exist_ok=True)
    for label in classes:
        os.makedirs(f'{OUT}/masks/{label}', exist_ok=True)
    started = time.time()
    with Comfy() as comfy:
        for index, path in enumerate(pictures):
            stem = os.path.basename(path).removesuffix('.png')
            picture = Image.open(path).convert('RGBA')
            white = Image.new('RGBA', picture.size, (255, 255, 255, 255))
            white.alpha_composite(picture)
            white.convert('RGB').save(f'{IN}/_white/{stem}.png')
            union = None
            for label, names in classes.items():
                total = None
                for phrase in names:
                    say(f'Finding "{phrase}" in {stem}', index, len(pictures))
                    entry = comfy.run({
                        'load': {'class_type': 'CheckpointLoaderSimple', 'inputs': {'ckpt_name': a.get('checkpoint', 'sam3.1_multiplex_fp16.safetensors')}, '_label': 'Loading SAM 3.1'},
                        'image': {'class_type': 'LoadImage', 'inputs': {'image': f'_white/{stem}.png'}},
                        'words': {'class_type': 'CLIPTextEncode', 'inputs': {'clip': ['load', 1], 'text': phrase}},
                        'find': {'class_type': 'SAM3_Detect', 'inputs': {'model': ['load', 0], 'image': ['image', 0], 'conditioning': ['words', 0], 'threshold': float(a.get('threshold', 0.3)), 'refine_iterations': int(a.get('refine', 2)), 'individual_masks': False}},
                        'picture': {'class_type': 'MaskToImage', 'inputs': {'mask': ['find', 0]}},
                        'save': {'class_type': 'SaveImage', 'inputs': {'images': ['picture', 0], 'filename_prefix': f'found/{stem}'}},
                    })
                    found = np.asarray(Image.open(saved(entry, 'save')[0]).convert('L'), dtype=np.float32)
                    total = found if total is None else np.maximum(total, found)
                Image.fromarray(total.astype(np.uint8)).save(f'{OUT}/masks/{label}/{stem}.png')
                union = total if union is None else np.maximum(union, total)
                log(f'{stem}: {label} {float((total > 128).mean()) * 100:.1f}% of the picture')
            Image.fromarray(union.astype(np.uint8)).save(f'{OUT}/masks/{stem}.png')
    shutil.rmtree(f'{OUT}/comfy', ignore_errors=True)
    result({'files': {os.path.basename(path).removesuffix('.png'): f'masks/{os.path.basename(path)}' for path in pictures}, 'metrics': {'classes': classes, 'seconds': round(time.time() - started, 1)}})


def unwrap(a):
    """ComfyUI's GPU unwrap with the pec segmenter: the research's fast UVs, for props and a fast look."""
    import trimesh
    import torch
    sys.path.insert(0, COMFY)
    from comfy_extras.nodes_mesh_postprocess import _uv_unwrap
    mesh = trimesh.load(f"{IN}/{a.get('mesh', 'mesh.glb')}", force='mesh', process=True)
    resolution = int(a.get('resolution', 4096))
    say('Unwrapping', 0, 1)
    with torch.inference_mode():
        mapping, indices, uvs = _uv_unwrap(torch.tensor(np.asarray(mesh.vertices), dtype=torch.float32).cuda(), torch.tensor(np.asarray(mesh.faces), dtype=torch.int64).cuda(), a.get('segmenter', 'pec'), resolution, int(a.get('padding', 1)), float(a.get('weld', 0.0002)))
    plain = lambda values: values.cpu().numpy() if hasattr(values, 'cpu') else np.asarray(values)
    out = trimesh.Trimesh(np.asarray(mesh.vertices)[plain(mapping)], plain(indices), process=False)
    out.visual = trimesh.visual.TextureVisuals(uv=plain(uvs))
    _export_welded_normals(out, f'{OUT}/mesh.glb')
    result({'files': {'mesh': 'mesh.glb'}, 'metrics': {'faces': len(out.faces), 'vertices': len(out.vertices)}})


# ---- Clean: the mesh nodes of Mstafa-awad, run in this process as their nodes run -------------------------------------------------

def _custom_node(folder, name):
    """One custom node of /opt/comfyui/custom_nodes, its package loaded as ComfyUI loads it, for the tools that run a single node here."""
    import importlib.util
    sys.path.insert(0, COMFY)
    path = f'{COMFY}/custom_nodes/{folder}/__init__.py'
    spec = importlib.util.spec_from_file_location(folder, path, submodule_search_locations=[os.path.dirname(path)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[folder] = module
    spec.loader.exec_module(module)
    return module.NODE_CLASS_MAPPINGS[name]()


def _mesh_in(name):
    """A mesh of /job/in as ComfyUI's MESH, one item."""
    import torch
    import trimesh
    from comfy_api.latest import Types
    mesh = trimesh.load(f'{IN}/{name}', force='mesh', process=False)
    return Types.MESH(vertices=torch.tensor(np.asarray(mesh.vertices), dtype=torch.float32)[None], faces=torch.tensor(np.asarray(mesh.faces), dtype=torch.int64)[None])


def _mesh_out(mesh, path):
    import trimesh
    out = trimesh.Trimesh(mesh.vertices[0].numpy(), mesh.faces[0].numpy(), process=False)
    out.export(path)
    return out


def _decimate(node, mesh, faces, a):
    """CuMesh-Decimate's node with its own settings (unload_models off: no model is loaded here; normals off: the file takes none)."""
    return node.process(
        mesh, target_faces=int(faces), initial_threshold=float(a.get('threshold', 0.00000001)), edge_length_weight=float(a.get('edgeLength', 0.01)),
        skinny_triangle_weight=float(a.get('skinny', 0.001)), unload_models=False, output_smooth_normals=False, verbose=False)[0]


def cumesh_decimate(a):
    """CuMesh-Decimate: GPU decimation to the face budget through its node."""
    node = _custom_node('CuMeshDecimate', 'CuMeshGeometryDecimate')
    mesh = _mesh_in(a.get('mesh', 'mesh.glb'))
    before = int(mesh.faces.shape[1])
    say('Decimating', 0, 1)
    out = _mesh_out(_decimate(node, mesh, a.get('faces', 1000000), a), f'{OUT}/mesh.glb')
    result({'files': {'mesh': 'mesh.glb'}, 'metrics': {'facesBefore': before, 'faces': len(out.faces)}})


def quad_reconstruct(a):
    """Mesh-Quad-Reconstruct: the surface rebuilt by dual contouring at `resolution` (512 to 8192 in steps of 512), floaters removed, then decimated to the face budget."""
    resolution = int(a.get('resolution', 1536))
    if resolution % 512 or not 512 <= resolution <= 8192:
        return result({'ok': False, 'error': 'resolution is 512 to 8192 in steps of 512.'})
    node = _custom_node('QuadReconstruct', 'MeshReconstructWithQuad')
    mesh = _mesh_in(a.get('mesh', 'mesh.glb'))
    before = int(mesh.faces.shape[1])
    say('Rebuilding the surface', 0, 2)
    rebuilt = node.process(mesh, remesh_band=float(a.get('band', 1.0)), resolution=resolution, remove_floaters=bool(a.get('removeFloaters', True)), remove_inner_faces=bool(a.get('removeInnerFaces', False)))[0]
    built = int(rebuilt.faces.shape[1])
    faces = int(a.get('faces', 1000000))
    if built > faces:
        say('Decimating', 1, 2)
        rebuilt = _decimate(_custom_node('CuMeshDecimate', 'CuMeshGeometryDecimate'), rebuilt, faces, a)
    out = _mesh_out(rebuilt, f'{OUT}/mesh.glb')
    result({'files': {'mesh': 'mesh.glb'}, 'metrics': {'facesBefore': before, 'facesBuilt': built, 'faces': len(out.faces), 'resolution': resolution, 'watertight': bool(out.is_watertight)}})


def fastmerge(a):
    """WTiVo FastMergeByDistance: vertices within `distance` welded, retried at 2x, 3x and so on until the mesh is closed. The node hands the file back unchanged when it cannot close it."""
    import io
    import trimesh
    node = _custom_node('FastMerge', 'WTiVoFastMergeByDistance')
    from comfy_api.latest import Types
    data = open(f"{IN}/{a.get('mesh', 'mesh.glb')}", 'rb').read()
    say('Welding by distance', 0, 1)
    merged = node.execute(
        Types.File3D(source=io.BytesIO(data), file_format='glb'), merge_distance=float(a.get('distance', 0.0001)), centroid_merge=bool(a.get('centroid', False)),
        remove_degenerate=bool(a.get('removeDegenerate', True)), topology_mode=str(a.get('mode', 'TEXTURE_SAFE')), adaptive_retry_step=bool(a.get('adaptive', True)),
        max_attempts=int(a.get('maxAttempts', 100)))[0].get_bytes()
    out = trimesh.load(io.BytesIO(merged), file_type='glb', force='mesh', process=False)
    if merged == data and not out.is_watertight:
        return result({'ok': False, 'error': f"FastMerge could not close the mesh in {int(a.get('maxAttempts', 100))} steps. Raise distance or maxAttempts, or use another clean engine."})
    with open(f'{OUT}/mesh.glb', 'wb') as file:
        file.write(merged)
    result({'files': {'mesh': 'mesh.glb'}, 'metrics': {'faces': len(out.faces), 'vertices': len(out.vertices), 'watertight': bool(out.is_watertight), 'native': sys.modules['FastMerge.native'].native_available()}})


def skin_pass(a):
    """The skin pass and the nails alone, on a textured mesh (for looking at them without painting it again): mesh.glb with its albedo, high.glb, and the face's weight map `protect.png` that a texture run keeps as maps/face-weight.png."""
    import trimesh
    Image.MAX_IMAGE_PIXELS = None
    scene = trimesh.load(f"{IN}/{a.get('mesh', 'mesh.glb')}", process=False)
    mesh = scene if isinstance(scene, trimesh.Trimesh) else trimesh.util.concatenate(list(scene.geometry.values()))
    albedo = _as_float(f"{IN}/{a.get('albedo', 'albedo.png')}")
    if os.path.exists(f"{IN}/{a.get('protect', 'protect.png')}"):
        SKIN_PROTECT['face'] = _as_float(f"{IN}/{a.get('protect', 'protect.png')}")[..., 0]
    albedo, report = _even_skin(albedo, mesh, a)
    log(f'Skin made even: {report}')
    if report.get('applied') and float(a.get('nails', 1.0)) > 0:
        albedo, report['nails'] = _paint_nails(albedo, mesh, a, report['tone'])
        log(f"Nails: {report['nails']}")
    os.makedirs(f'{OUT}/maps', exist_ok=True)
    _save(albedo, f'{OUT}/maps/albedo.png')
    mesh.visual.material.baseColorTexture = Image.open(f'{OUT}/maps/albedo.png')
    mesh.export(f'{OUT}/mesh.glb', include_normals=True)
    result({'files': {'albedo': 'maps/albedo.png', 'mesh': 'mesh.glb'}, 'metrics': {'skin': report}})


if __name__ == '__main__':
    main({'skin-pass': skin_pass, 'masks': masks, 'cut': cut, 'frame': frame_views, 'hero-frame': hero_frame, 'portrait-frame': portrait_frame, 'view-matte': view_matte, 'orbit-matte': orbit_matte, 'orbit-adherence': orbit_adherence, 'alpha-cut': alpha_cut, 'lod': lod, 'unwrap': unwrap, 'texture': texture, 'albedo-polish': albedo_polish, 'normal-rebake': normal_rebake, 'normal-recompose': normal_recompose, 'reference-base': reference_base, 'reference-finish': reference_finish, 'reference-detail': reference_detail, 'project-portrait': project_portrait, 'authored-skin': authored_skin, 'skin-uv-match': skin_uv_match, 'texture-gguf': texture_gguf, 'idol': idol, 'angles': angles, 'sheet': sheet, 'pose': pose, 'cumesh-decimate': cumesh_decimate, 'quad-reconstruct': quad_reconstruct, 'fastmerge': fastmerge})
