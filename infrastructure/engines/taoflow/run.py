"""Step 8 A/B: TaoFlowForge from the turnaround's front view alone. Its three stages (occupied cells, vertices, triangle connectivity) run through
the upstream CLI; the picture is composited on white by the upstream, never cut out again (no RMBG)."""
import json
import os
import shutil
import subprocess
import threading
import time

from engine_job import IN, OUT, hf_dir, main, result, run, say

PY = '/opt/taoflow-env/bin/python'
WEIGHTS = '/models/people/other/taoflow'
DINOV3 = hf_dir('camenduru/dinov3-vitl16-pretrain-lvd1689m')
STAGES = ('Stage 0: occupied cells', 'Stage 1: vertices', 'Stage 2: connectivity')


def vram_watch(peak, stop):
    while not stop.is_set():
        try:
            out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5).stdout
            peak[0] = max(peak[0], max(int(x) for x in out.split()))
        except Exception:
            pass
        stop.wait(1.0)


def direct(a):
    image = f"{IN}/{a.get('image', 'views/view00_azim000.png')}"
    if not os.path.exists(image):
        result({'ok': False, 'error': f'No front view: {image} is missing. Give the turnaround with its front view.'})
        return
    for name in ('stage0.pt', 'stage1.pt', 'stage2.pt'):
        if not os.path.exists(f'{WEIGHTS}/{name}'):
            result({'ok': False, 'error': f'The TaoFlowForge weight {name} is not downloaded. Fetch it in the model manager.'})
            return
    seed = int(a.get('seed', 42))
    limit = int(a.get('maxVertices', 20000))
    work = f'{OUT}/taoflow'
    command = [PY, '-m', 'taoflowforge.cli', 'run', '--image', image, '--output-dir', work, '--seed', str(seed), '--device', 'cuda:0',
               '--stage0-checkpoint', f'{WEIGHTS}/stage0.pt', '--stage1-checkpoint', f'{WEIGHTS}/stage1.pt', '--stage2-checkpoint', f'{WEIGHTS}/stage2.pt',
               '--stage1-max-vertices', str(limit)]
    if os.path.isdir(DINOV3):
        # only read when the stage 0 checkpoint carries no DINOv3 of its own
        command += ['--dino-checkpoint', DINOV3]
    state = {'stage': 0}

    def on_line(line):
        # each sampling stage opens a fresh bar at 0
        if ' 0%|' in line[:12] or '  0%|' in line:
            state['stage'] = min(state['stage'] + 1, len(STAGES))
            say(STAGES[state['stage'] - 1], 0, 100)

    peak, stop = [0], threading.Event()
    threading.Thread(target=vram_watch, args=(peak, stop), daemon=True).start()
    started = time.time()
    try:
        run(command, 'Loading TaoFlowForge', on_line=on_line, cwd='/opt/taoflow/TaoFlowForge')
    finally:
        stop.set()
    seconds = round(time.time() - started, 1)
    glb = f'{work}/mesh.glb'
    if not os.path.exists(glb):
        raise RuntimeError('TaoFlowForge made no mesh.glb (see the log above)')
    shutil.move(glb, f'{OUT}/mesh.glb')
    import trimesh
    mesh = trimesh.load(f'{OUT}/mesh.glb', force='mesh', process=False)
    metrics = {'seed': seed, 'maxVertices': limit, 'vertices': int(len(mesh.vertices)), 'faces': int(len(mesh.faces)), 'seconds': seconds, 'vramPeakMB': peak[0],
               'watertight': bool(mesh.is_watertight)}
    try:
        meta = json.load(open(f'{work}/metadata.json'))
        metrics['postprocessSeconds'] = round(float(meta.get('postprocess_seconds', 0)), 1)
    except Exception:
        pass
    result({'files': {'mesh': 'mesh.glb'}, 'metrics': metrics})


if __name__ == '__main__':
    main({'direct': direct})
