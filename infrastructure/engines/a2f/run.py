"""Voice (research step 13): Audio2Face-3D v3.0 turns a line of speech into 60 fps face curves: 39 solved ARKit weights, the 16 tongue poses,
the jaw transform and the eyes' rotation. The emotion is a 10-float curve (amazement, anger, cheekiness, disgust, fear, grief, joy, outofbreath,
pain, sadness) the caller gives per line; all zeros is neutral. The network's TensorRT engine is built for the card on the first run (trtexec)."""
import json
import os
import shutil
import subprocess

import numpy as np

from engine_job import IN, OUT, hf_dir, main, result, run, say

CLI = '/opt/a2f/bin/a2f-cli'
REPO = 'nvidia/Audio2Face-3D-v3.0'
WORK = '/tmp/a2f'
IDENTITIES = ('claire', 'james', 'mark')
EMOTIONS = ('amazement', 'anger', 'cheekiness', 'disgust', 'fear', 'grief', 'joy', 'outofbreath', 'pain', 'sadness')
RATE = 16000


def trtexec():
    for path in (shutil.which('trtexec'), '/usr/src/tensorrt/bin/trtexec', '/usr/bin/trtexec'):
        if path and os.path.exists(path):
            return path
    raise RuntimeError('trtexec is not in the image')


def build_engine(model):
    """The engine for this card, from network.onnx with the build arguments of trt_info.json (one track: batch 1)."""
    engine = f'{model}/network.trt'
    # kept between jobs on this card: each card has its own, and a build takes minutes
    cached = f"{os.environ.get('ENGINE_CACHE', '/tmp')}/network.trt"
    if os.path.exists(cached):
        os.symlink(cached, engine)
        return engine
    info = json.load(open(f'{model}/trt_info.json'))['trt_build_param']
    command = [trtexec(), f'--onnx={model}/network.onnx', f'--saveEngine={engine}', '--device=0']
    for group in info.values():
        for arg in group:
            command.append(arg.replace('{MAX_BATCH_SIZE}', '1').replace('{OPT_BATCH_SIZE}', '1'))
    try:
        run(command, 'Building the Audio2Face engine for this card (first run only)')
    except RuntimeError:
        # trtexec can die on its way out after saying PASSED: the engine it saved is what counts
        if not os.path.exists(engine) or os.path.getsize(engine) == 0:
            raise
    shutil.copy2(engine, cached)
    return engine


def names(path):
    """A pose file's solved poses: it lists the neutral too, which has no weight of its own."""
    data = np.load(path, allow_pickle=True)
    plain = [n.decode() if isinstance(n, bytes) else str(n) for n in data['poseNames'].tolist()]
    return [n for n in plain if n.lower() != 'neutral']


def active(config):
    return json.load(open(config))['blendshape_params']['bsSolveActivePoses']


def speak(a):
    audio = a.get('audio', 'line.wav')
    identity = str(a.get('identity', 'claire')).lower()
    if identity not in IDENTITIES:
        return result({'ok': False, 'error': f"identity must be one of {', '.join(IDENTITIES)}; got '{identity}'"})
    fps = float(a.get('fps', 60))
    index = IDENTITIES.index(identity)
    name = identity.capitalize()
    source = hf_dir(REPO)
    if not os.path.exists(f'{source}/network.onnx'):
        return result({'ok': False, 'error': 'Audio2Face-3D v3.0 is not in the model view (nvidia/Audio2Face-3D-v3.0): download it first.'})

    # The model view is read-only and the engine is written beside model.json: link the files into a work folder.
    model = f'{WORK}/model'
    os.makedirs(model, exist_ok=True)
    for file in os.listdir(source):
        if file != 'network.trt' and not os.path.exists(f'{model}/{file}'):
            os.symlink(f'{source}/{file}', f'{model}/{file}')
    engine = build_engine(model)

    say('Reading the audio')
    pcm = f'{WORK}/audio.f32'
    run(['ffmpeg', '-v', 'error', '-y', '-i', f'{IN}/{audio}', '-ac', '1', '-ar', str(RATE), '-f', 'f32le', pcm])
    seconds = os.path.getsize(pcm) / 4 / RATE
    if seconds < 0.1:
        return result({'ok': False, 'error': 'The audio is shorter than a tenth of a second.'})

    # The emotion curve: keys of {time, ten emotions}, held between keys by linear blending, neutral when none are given.
    keys = sorted(a.get('emotion') or [], key=lambda k: float(k.get('time', 0)))
    with open(f'{WORK}/emotion.txt', 'w') as file:
        for key in keys:
            values = [min(1.0, max(0.0, float(key.get(e, 0)))) for e in EMOTIONS]
            file.write(' '.join([str(int(round(float(key.get('time', 0)) * RATE)))] + [f'{v:.5f}' for v in values]) + '\n')

    say('Speaking the line', 0, 1)
    out = f'{WORK}/out'
    os.makedirs(out, exist_ok=True)
    clock = __import__('time').time()
    run([CLI, f'{model}/model.json', pcm, f'{WORK}/emotion.txt', str(index), out], 'Speaking the line')
    took = __import__('time').time() - clock
    meta = json.load(open(f'{out}/meta.json'))
    frames, width = meta['frames'], meta['weightCount']
    weights = np.fromfile(f'{out}/weights.f32', dtype=np.float32).reshape(frames, width)
    jaw = np.fromfile(f'{out}/jaw.f32', dtype=np.float32).reshape(frames, -1)
    eyes = np.fromfile(f'{out}/eyes.f32', dtype=np.float32).reshape(frames, -1)

    skin_names = names(f'{model}/bs_skin_{name}.npz')
    tongue_names = names(f'{model}/bs_tongue_{name}.npz')
    if width != len(skin_names) + len(tongue_names):
        raise RuntimeError(f'{width} weights came back for {len(skin_names)} skin and {len(tongue_names)} tongue poses')
    keep = [i for i, on in enumerate(active(f'{model}/bs_skin_config_{name}.json')) if on]
    arkit = weights[:, keep]
    tongue = weights[:, len(skin_names):]

    # A2F runs at 60 fps; another rate is a linear resample of every curve.
    native = 60.0
    if abs(fps - native) > 1e-6:
        count = max(1, int(round(frames / native * fps)))
        at = np.arange(count) / fps * native
        grid = np.arange(frames)

        def resample(table):
            return np.stack([np.interp(at, grid, table[:, c]) for c in range(table.shape[1])], axis=1)

        arkit, tongue, jaw, eyes = resample(arkit), resample(tongue), resample(jaw), resample(eyes)

    def rows(table, digits=5):
        return np.round(table.astype(np.float64), digits).tolist()

    curves = {
        'fps': fps,
        'identity': identity,
        'names': [skin_names[i] for i in keep],
        'frames': rows(np.clip(arkit, 0, 1)),
        'jaw': {'layout': 'transform' if jaw.shape[1] == 16 else f'{jaw.shape[1]} floats per frame', 'frames': rows(jaw, 6)},
        'eyes': {'layout': 'right XYZ then left XYZ', 'units': 'degrees',
                 'convention': 'nvidia-maya-ace-degrees-v1', 'size': int(eyes.shape[1]), 'frames': rows(eyes, 6)},
        'tongue': {'names': tongue_names, 'frames': rows(np.clip(tongue, 0, 1))},
    }
    with open(f'{OUT}/curves.json', 'w') as file:
        json.dump(curves, file, separators=(',', ':'))
    files = {'curves': 'curves.json'}
    if a.get('keepEngine'):
        shutil.copy2(os.path.realpath(engine), f'{OUT}/network.trt')
        files['engine'] = 'network.trt'
    result({'files': files, 'metrics': {'frames': len(curves['frames']), 'seconds': round(seconds, 3), 'realtimeFactor': round(seconds / max(took, 1e-3), 2), 'identity': identity}})


if __name__ == '__main__':
    main({'speak': speak})
