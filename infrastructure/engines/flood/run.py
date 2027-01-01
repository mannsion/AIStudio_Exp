"""Motion from words (research step 13, the streaming A/B): FloodDiffusion 2 on the HumanML3D body, run the way its streaming API runs
(one step per frame, one frame committed at a time), then the 22 joints retargeted onto the rig's Mixamo bones."""
import os
import sys
import zipfile

from engine_job import IN, OUT, hf_dir, main, result, say

FLOOD = '/opt/flood'
REPO = 'AlayaLab/FloodDiffusion2'
MODEL = 'humanml3d_fk_60k'
CONFIG = 'configs/df_humanml3d_263.yaml'
DEPS = '/tmp/deps'
T5 = 'deps/t5_umt5-xxl-enc-bf16/models_t5_umt5-xxl-enc-bf16.pth'
TOKENIZER = ('spiece.model', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json')
FPS = 20
WINDOW = 100  # the model's history window in frames, as generate_ldf.py streams it


def unpack_deps(archive):
    """deps.zip stays one file in the model view. The small tokenizer files go to /tmp; the 11 GB text encoder is read out of
    the archive when torch asks for it (it is stored, not compressed, so reading it is a plain seek)."""
    folder = f'{DEPS}/deps/t5_umt5-xxl-enc-bf16/google/umt5-xxl'
    os.makedirs(folder, exist_ok=True)
    for name in TOKENIZER:
        with archive.open(f'deps/t5_umt5-xxl-enc-bf16/google/umt5-xxl/{name}') as source, open(f'{folder}/{name}', 'wb') as target:
            target.write(source.read())
    info = archive.getinfo(T5)
    if info.compress_type != zipfile.ZIP_STORED:
        raise RuntimeError('deps.zip keeps the text encoder compressed: it cannot be read in place')


def motion(a):
    import numpy as np
    import torch

    prompt = str(a.get('prompt', '')).strip()
    if not prompt:
        return result({'ok': False, 'error': 'prompt is empty: say the motion in words, for example "a person walks forward and waves".'})
    rig = f"{IN}/{a.get('rig', 'rig.glb')}"
    if not os.path.exists(rig):
        return result({'ok': False, 'error': f"{os.path.basename(rig)} is missing: this tool needs the skinned Mixamo rig as an input."})
    seconds = min(max(float(a.get('seconds', 5)), 1.0), 60.0)
    seed = int(a.get('seed', 42))
    frames = int(round(seconds * FPS))
    checkpoints = f'{hf_dir(REPO)}/checkpoints'
    archive = zipfile.ZipFile(f'{hf_dir(REPO)}/deps.zip')

    os.chdir(FLOOD)
    sys.path[:0] = [FLOOD, '/engine']
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    say('Reading the text encoder', 0, 1)
    unpack_deps(archive)
    wanted = f'{DEPS}/{T5}'
    real_load = torch.load

    def load(file, *rest, **keywords):
        if isinstance(file, str) and file == wanted:
            with archive.open(T5) as stream:
                return real_load(stream, *rest, **keywords)
        return real_load(file, *rest, **keywords)

    torch.load = load
    torch.set_float32_matmul_precision('high')
    from torch_ema import ExponentialMovingAverage
    from utils.initialize import instantiate, load_config

    say('Loading FloodDiffusion 2', 0, 1)
    cfg = load_config(CONFIG, {'dirs.deps': DEPS, 'dirs.checkpoints': checkpoints})
    model = instantiate(target=cfg.model.target, cfg=None, hfstyle=False, **cfg.model.params)
    checkpoint = real_load(cfg.test_ckpt, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    if 'ema_state' in checkpoint:
        ema = ExponentialMovingAverage(model.parameters(), decay=cfg.model.ema_decay)
        ema.load_state_dict(checkpoint['ema_state'])
        ema.copy_to(model.parameters())
    del checkpoint
    model.to('cuda')
    model.eval()

    # the streaming loop: one text item per step is one frame of condition; frames come out a few steps behind
    torch.manual_seed(seed)
    key = model.input_keys['text']
    parts, count, steps = [], 0, 0
    with torch.no_grad():
        model.init_generated(WINDOW)
        while count < frames and steps < frames + 400:
            output = model.stream_generate_step({key: [prompt]})
            steps += 1
            committed = output.get('generated') if isinstance(output, dict) else None
            if not committed or committed[0].shape[0] == 0:
                continue
            parts.append(committed[0].float().cpu())
            count += int(committed[0].shape[0])
            say('Streaming the motion', min(count, frames), frames)
    if count < frames:
        raise RuntimeError(f'the stream committed {count} of {frames} frames')
    features = torch.cat(parts)[:frames].numpy()
    vram = torch.cuda.max_memory_allocated() / 2 ** 30
    del model
    torch.cuda.empty_cache()

    say('Fitting the skeleton', 0, 1)
    from visualization.HumanML3D263.recovery import recover_smpl
    from visualization.tools.smpl_skeleton import SMPL_22_PARENTS, SMPL_NEUTRAL_REST_JOINTS
    import retarget

    root, body, position = recover_smpl(features)
    world = np.empty((frames, 22, 3, 3))
    world[:, 0] = root
    for joint in range(1, 22):
        world[:, joint] = world[:, SMPL_22_PARENTS[joint]] @ body[:, joint - 1]
    say('Retargeting to the Mixamo rig', 0, 1)
    retarget.retarget_clip(rig, SMPL_NEUTRAL_REST_JOINTS, world, position, FPS, f'{OUT}/clip.glb', f'{OUT}/curves.json')
    result({'files': {'clip': 'clip.glb', 'curves': 'curves.json'},
            'metrics': {'frames': frames, 'fps': FPS, 'seconds': frames / FPS, 'vramPeakGB': round(vram, 2), 'seed': seed, 'model': MODEL}})


if __name__ == '__main__':
    main({'motion': motion})
