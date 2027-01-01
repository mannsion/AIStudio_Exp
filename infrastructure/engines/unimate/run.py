"""Motion (research step 13): UniMate on our own 52-joint rig. The rig is prepared once (rig_preprocess, offline rules), the words are sampled
with the v3 model (longer than 2 s through expansion with overlap), then drive.py locks the feet and writes the clip into the rig."""
import json
import math
import os
import subprocess
import threading
import time

from engine_job import IN, OUT, hf_cache, hf_dir, main, result, run, say

PY = '/opt/venv/bin/python'
ROOT = '/opt/unimate'
MODEL = 'unimate_uniml3d_f60_v3'
FPS = 30
WINDOW = 60
WORK = '/tmp/unimate'


class Vram:
    """The card's used memory while sampling, peak above what was there before (nvidia-smi, the process is a child)."""

    def __init__(self):
        self.base = self.read()
        self.peak = 0
        self.stop = False
        threading.Thread(target=self.loop, daemon=True).start()

    @staticmethod
    def read():
        try:
            out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5).stdout
            return int(out.split()[0])
        except Exception:
            return 0

    def loop(self):
        while not self.stop:
            self.peak = max(self.peak, self.read() - self.base)
            time.sleep(0.5)


def segments_needed(frames, overlap):
    return 1 if frames <= WINDOW else 1 + math.ceil((frames - WINDOW) / (WINDOW - overlap))


def motion(a):
    prompt = a.get('prompt')
    prompts = [prompt] if isinstance(prompt, str) else list(prompt or [])
    prompts = [p.strip() for p in prompts if isinstance(p, str) and p.strip()]
    if not prompts:
        return result({'ok': False, 'error': 'Give a prompt: one motion in plain words, for example "An object walks forward."'})
    seconds = float(a.get('seconds', 2))
    seed = int(a.get('seed', 0))
    overlap = int(a.get('overlap', 10))
    guidance = float(a.get('guidance', 3.0))
    if not 0 < overlap < WINDOW:
        return result({'ok': False, 'error': f'overlap must be between 1 and {WINDOW - 1} frames.'})
    frames = max(2, round(seconds * FPS))
    need = segments_needed(frames, overlap)
    if len(prompts) > need:
        return result({'ok': False, 'error': f'{len(prompts)} prompts make {WINDOW + (WINDOW - overlap) * (len(prompts) - 1)} frames at overlap {overlap}; raise seconds to at least {(WINDOW + (WINDOW - overlap) * (len(prompts) - 1)) / FPS:.1f} or give fewer prompts.'})
    prompts += [prompts[-1]] * (need - len(prompts))
    rig = f"{IN}/{a.get('rig', 'rig.glb')}"
    if not os.path.exists(rig):
        return result({'ok': False, 'error': 'rig.glb is missing: give the skinned 52-joint rig.'})

    hf_cache()
    os.makedirs(WORK, exist_ok=True)
    rigdir, samples = f'{WORK}/rig', f'{WORK}/samples'

    command = [PY, '-m', 'data_process.rig_preprocess', 'run', '--input', rig, '--output_dir', rigdir, '--name', 'rig', '--annotate', 'rule', '--no_review', '--formats', 'glb', '--no_preview']
    if a.get('faceRight') and a.get('faceLeft'):
        command += ['--face_r', str(a['faceRight']), '--face_l', str(a['faceLeft'])]
    run(command, 'Preparing the rig', cwd=ROOT)
    if not os.path.exists(f'{rigdir}/rig.glb') or not os.path.exists(f'{rigdir}/cond.npy'):
        raise RuntimeError('rig_preprocess ended without cond.npy and rig.glb: the rig was refused, see the log.')

    command = [PY, '-m', 'unimate.inference.sample', '--exp_dir', f'{hf_dir("Linzhan/UniMate")}/{MODEL}', '--asset', rigdir, '--output_dir', samples,
               '--num_repetitions', '1', '--seed', str(seed), '--cfg_scale', str(guidance), '--only_save_motion', '--prompt', *prompts]
    if need > 1:
        command += ['--motion_expand', '--expand_overlap', str(overlap)]
    vram = Vram()
    try:
        run(command, 'Making the motion from your words', cwd=ROOT)
    finally:
        vram.stop = True
    found = sorted(os.path.join(d, f) for d, _, fs in os.walk(samples) for f in fs if f.endswith('.npy') and os.path.basename(d) == 'motions' and 'gt' not in f)
    if len(found) != 1:
        raise RuntimeError(f'expected one sampled motion, found {len(found)} under {samples}')

    spec = {'features': found[0], 'rigdir': rigdir, 'frames': frames, 'fps': FPS, 'out': OUT, 'prompts': prompts, 'footLock': a.get('footLock', True)}
    with open(f'{WORK}/spec.json', 'w') as file:
        json.dump(spec, file)
    run([PY, '/engine/drive.py', f'{WORK}/spec.json'], 'Locking the feet and writing the clip', cwd=ROOT)
    metrics = json.load(open(f'{WORK}/metrics.json'))
    metrics.update({'vramPeakMiB': vram.peak, 'segments': need, 'overlap': overlap if need > 1 else 0, 'seed': seed, 'guidance': guidance})
    result({'files': {'clip': 'clip.glb', 'curves': 'curves.json'}, 'metrics': metrics})


if __name__ == '__main__':
    main({'motion': motion})
