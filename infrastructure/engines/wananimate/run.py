"""Step 13 helper: Wan-Animate-2 draws the hero performing a rough motion video, a clean frontal driving video for the mocap step.
ComfyUI core nodes, one graph per job: chunks of 81 frames chained through continue_motion, the pose-branch cache on, the distilled int8
build (10 steps, CFG 1, euler) by default."""
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request

from PIL import Image

from engine_job import IN, OUT, args, log, main, result, say

COMFY = '/opt/comfyui'
PORT = 8188
BASE = f'http://127.0.0.1:{PORT}'
FPS = 24
CHUNK = 81
SIDES = (832, 480)  # long side, short side: a standing person is drawn portrait
LABELS = {
    'UNETLoader': 'Loading Wan-Animate-2', 'CLIPLoader': 'Loading the text encoder', 'VAELoader': 'Loading the VAE', 'CLIPVisionLoader': 'Loading CLIP vision',
    'WanAnimate2ToVideo': 'Encoding the reference and the motion', 'KSampler': 'Drawing the video', 'VAEDecode': 'Decoding', 'SaveVideo': 'Saving the video',
}
NEGATIVE = 'blurry, low quality, deformed, extra limbs, static, overexposed, subtitles, text, watermark, busy background'


def tail(path, lines=12):
    try:
        return '\n'.join(open(path, errors='replace').read().splitlines()[-lines:])
    except OSError:
        return ''


class Comfy:
    """One ComfyUI for this job, its input folder a private one so the flattened reference and the 24 fps motion sit beside each other."""

    def __init__(self, inputs):
        self.inputs = inputs

    def __enter__(self):
        for folder in (f'{OUT}/comfy', '/tmp/user', '/tmp/comfyui'):
            os.makedirs(folder, exist_ok=True)
        say('Starting ComfyUI')
        logfile = open(f'{OUT}/comfy.log', 'w')
        self.process = subprocess.Popen([
            sys.executable, 'main.py', '--listen', '127.0.0.1', '--port', str(PORT), '--disable-auto-launch', '--preview-method', 'none',
            '--models-directory', '/models', '--input-directory', self.inputs, '--output-directory', f'{OUT}/comfy', '--user-directory', '/tmp/user',
            '--temp-directory', '/tmp/comfyui', '--log-stdout',
        ], cwd=COMFY, stdout=logfile, stderr=subprocess.STDOUT)
        deadline = time.time() + 300
        while time.time() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f'ComfyUI exited at start. {tail(f"{OUT}/comfy.log")}')
            try:
                urllib.request.urlopen(f'{BASE}/system_stats', timeout=2)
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
        import asyncio
        return asyncio.run(self._run(graph))

    async def _run(self, graph):
        import aiohttp
        import uuid
        client = uuid.uuid4().hex
        total = max(len(graph), 1)
        done = 0
        async with aiohttp.ClientSession() as session:
            async with session.ws_connect(f'ws://127.0.0.1:{PORT}/ws?clientId={client}', max_msg_size=0) as socket:
                async with session.post(f'{BASE}/prompt', json={'prompt': graph, 'client_id': client}) as response:
                    body = await response.json()
                    if response.status != 200:
                        raise RuntimeError(f'ComfyUI refused the workflow: {json.dumps(body)[:1500]}')
                prompt = body['prompt_id']
                stage = 'Working'
                async for message in socket:
                    if message.type != aiohttp.WSMsgType.TEXT:
                        continue
                    event = json.loads(message.data)
                    kind, data = event.get('type'), event.get('data', {})
                    if data.get('prompt_id') not in (None, prompt):
                        continue
                    if kind == 'executing' and data.get('node'):
                        node = graph.get(str(data['node']), {})
                        done += 1
                        stage = node.get('_label') or LABELS.get(node.get('class_type'), stage)
                        say(stage, done, total)
                    elif kind == 'progress':
                        say(stage, data.get('value', 0), data.get('max', 1))
                    elif kind == 'execution_error':
                        raise RuntimeError(f"{data.get('node_type')}: {data.get('exception_message')}\n{''.join(data.get('traceback', [])[-4:])}")
                    elif kind == 'execution_success' or (kind == 'executing' and data.get('node') is None):
                        break
            async with session.get(f'{BASE}/history/{prompt}') as response:
                return (await response.json())[prompt]


class Peak:
    """The card's memory in use, polled while the job runs: the real peak, whatever process holds it."""

    def __init__(self):
        self.value = 0
        self.live = True

    def __enter__(self):
        def poll():
            while self.live:
                try:
                    out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5).stdout
                    self.value = max(self.value, int(out.split()[0]))
                except Exception:
                    pass
                time.sleep(1)
        self.thread = threading.Thread(target=poll, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.live = False


def resample(source, target, frames=None):
    """The rough motion at 24 fps (the rate Wan-Animate-2 is made for), by nearest frame in time. Answers (frame count, seconds, width, height)."""
    import av
    with av.open(source) as container:
        stream = container.streams.video[0]
        pictures = []
        for frame in container.decode(stream):
            pictures.append((float(frame.time if frame.time is not None else len(pictures) / FPS), frame.to_ndarray(format='rgb24')))
    if not pictures:
        raise RuntimeError('video.mp4 holds no frames.')
    first = pictures[0][0]
    span = pictures[-1][0] - first
    count = max(1, round(span * FPS) + 1)
    if frames:
        count = min(count, frames)
    height, width = pictures[0][1].shape[:2]
    width, height = width - width % 2, height - height % 2
    with av.open(target, 'w') as out:
        encoder = out.add_stream('libx264', rate=FPS)
        encoder.width, encoder.height, encoder.pix_fmt = width, height, 'yuv420p'
        encoder.options = {'crf': '10', 'preset': 'veryfast'}
        index = 0
        for n in range(count):
            time_at = first + n / FPS
            while index + 1 < len(pictures) and abs(pictures[index + 1][0] - time_at) <= abs(pictures[index][0] - time_at):
                index += 1
            frame = av.VideoFrame.from_ndarray(pictures[index][1][:height, :width], format='rgb24')
            for packet in encoder.encode(frame):
                out.mux(packet)
        for packet in encoder.encode():
            out.mux(packet)
    return count, span + 1 / FPS, width, height


def graph_for(a, frames, width, height, seed):
    steps = int(a.get('steps', 10))
    cfg = float(a.get('cfg', 1.0))
    g = {
        'unet': {'class_type': 'UNETLoader', 'inputs': {'unet_name': a.get('model', 'wan_animate_2_distill_int8_convrot.safetensors'), 'weight_dtype': 'default'}},
        'cache': {'class_type': 'WanAnimate2Cache', 'inputs': {'model': ['unet', 0], 'device': a.get('cacheDevice', 'cpu'), 'dtype': 'default'}},
        'clip': {'class_type': 'CLIPLoader', 'inputs': {'clip_name': 'umt5_xxl_fp8_e4m3fn_scaled.safetensors', 'type': 'wan', 'device': 'default'}},
        'vae': {'class_type': 'VAELoader', 'inputs': {'vae_name': 'Wan2_1_VAE_bf16.safetensors'}},
        'visionloader': {'class_type': 'CLIPVisionLoader', 'inputs': {'clip_name': 'clip_vision_h.safetensors'}},
        'ref': {'class_type': 'LoadImage', 'inputs': {'image': 'reference.png'}},
        'vision': {'class_type': 'CLIPVisionEncode', 'inputs': {'clip_vision': ['visionloader', 0], 'image': ['ref', 0], 'crop': 'none'}},
        'positive': {'class_type': 'CLIPTextEncode', 'inputs': {'clip': ['clip', 0], 'text': a.get('prompt') or 'a person standing and moving, full body in view, plain neutral background, steady camera, even light'}},
        'negative': {'class_type': 'CLIPTextEncode', 'inputs': {'clip': ['clip', 0], 'text': NEGATIVE}},
        'video': {'class_type': 'LoadVideo', 'inputs': {'file': 'motion.mp4'}},
        'frames': {'class_type': 'GetVideoComponents', 'inputs': {'video': ['video', 0]}},
    }
    first = min(CHUNK, 4 * math.ceil((frames - 1) / 4) + 1)
    chunks = 1 if frames <= first else 1 + math.ceil((frames - first) / (CHUNK - 1))
    previous = None
    pieces = []
    for n in range(chunks):
        c = f'c{n}'
        inputs = {
            'positive': ['positive', 0] if n == 0 else [f'c{n-1}_cond', 0], 'negative': ['negative', 0] if n == 0 else [f'c{n-1}_cond', 1], 'vae': ['vae', 0],
            'width': width, 'height': height, 'length': first if n == 0 else CHUNK, 'batch_size': 1, 'reference_image': ['ref', 0], 'pose_video': ['frames', 0],
            'clip_vision_output': ['vision', 0], 'video_frame_offset': 0 if n == 0 else [f'c{n-1}_cond', 5],
        }
        # chunks chain on the original conditioning, not the previous chunk's, so each one is encoded afresh
        inputs['positive'], inputs['negative'] = ['positive', 0], ['negative', 0]
        if previous:
            inputs['continue_motion'] = [previous, 0]
        g[f'{c}_cond'] = {'class_type': 'WanAnimate2ToVideo', 'inputs': inputs, '_label': f'Encoding chunk {n + 1} of {chunks}'}
        g[f'{c}_sample'] = {'class_type': 'KSampler', 'inputs': {
            'model': ['cache', 0], 'seed': seed + n * 0, 'steps': steps, 'cfg': cfg, 'sampler_name': 'euler', 'scheduler': 'simple', 'positive': [f'{c}_cond', 0],
            'negative': [f'{c}_cond', 1], 'latent_image': [f'{c}_cond', 2], 'denoise': 1.0}, '_label': f'Drawing chunk {n + 1} of {chunks}'}
        g[f'{c}_trim'] = {'class_type': 'TrimVideoLatent', 'inputs': {'samples': [f'{c}_sample', 0], 'trim_amount': [f'{c}_cond', 3]}}
        g[f'{c}_decode'] = {'class_type': 'VAEDecode', 'inputs': {'samples': [f'{c}_trim', 0], 'vae': ['vae', 0]}, '_label': f'Decoding chunk {n + 1} of {chunks}'}
        g[f'{c}_new'] = {'class_type': 'ImageFromBatch', 'inputs': {'image': [f'{c}_decode', 0], 'batch_index': [f'{c}_cond', 4], 'length': 4096}}
        pieces.append(f'{c}_new')
        previous = f'{c}_decode'
    joined = pieces[0]
    for n, piece in enumerate(pieces[1:], 1):
        g[f'join{n}'] = {'class_type': 'ImageBatch', 'inputs': {'image1': [joined, 0], 'image2': [piece, 0]}}
        joined = f'join{n}'
    g['end'] = {'class_type': 'ImageFromBatch', 'inputs': {'image': [joined, 0], 'batch_index': 0, 'length': frames}}
    g['make'] = {'class_type': 'CreateVideo', 'inputs': {'images': ['end', 0], 'fps': float(FPS)}}
    g['save'] = {'class_type': 'SaveVideo', 'inputs': {'video': ['make', 0], 'filename_prefix': 'drive/video', 'format': 'mp4'}}
    return g, chunks


def drive(a):
    """The hero (reference.png) performing the rough motion (video.mp4), one clean video of 24 fps."""
    started = time.time()
    seed = int(a.get('seed', 42))
    inputs = '/tmp/wananimate-in'
    shutil.rmtree(inputs, ignore_errors=True)
    os.makedirs(inputs)
    say('Preparing the reference and the motion')
    reference = Image.open(f"{IN}/{a.get('reference', 'reference.png')}")
    flat = Image.new('RGB', reference.size, (128, 128, 128))
    flat.paste(reference.convert('RGBA'), mask=reference.convert('RGBA').getchannel('A'))
    flat.save(f'{inputs}/reference.png')
    wanted = int(round(float(a['seconds']) * FPS)) if a.get('seconds') else None
    available, span, _, _ = resample(f"{IN}/{a.get('video', 'video.mp4')}", f'{inputs}/motion.mp4', wanted)
    frames = wanted or available
    frames = max(5, min(frames, int(a.get('maxFrames', 480))))
    if 'width' in a and 'height' in a:
        width, height = int(a['width']), int(a['height'])
    else:
        long_side, short_side = SIDES
        width, height = (short_side, long_side) if reference.height >= reference.width else (long_side, short_side)
    width, height = width - width % 16, height - height % 16
    graph, chunks = graph_for(a, frames, width, height, seed)
    with Peak() as peak, Comfy(inputs) as comfy:
        entry = comfy.run(graph)
    found = sorted(glob.glob(f'{OUT}/comfy/**/*.mp4', recursive=True))
    if not found:
        raise RuntimeError(f"ComfyUI saved no video. {json.dumps(entry.get('outputs', {}))[:600]}")
    shutil.copy2(found[-1], f'{OUT}/video.mp4')
    result({'files': {'video': 'video.mp4'}, 'metrics': {
        'seconds': round(time.time() - started, 1), 'vramPeakMB': peak.value, 'frames': frames, 'fps': FPS, 'chunks': chunks, 'width': width, 'height': height,
        'steps': int(a.get('steps', 10)), 'model': a.get('model', 'wan_animate_2_distill_int8_convrot.safetensors'), 'motionSeconds': round(span, 2)}})


if __name__ == '__main__':
    main({'drive': drive})
