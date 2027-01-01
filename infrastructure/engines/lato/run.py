"""Retopology for the Game tier (research step 8): LATO.2 re-meshes the clean mesh to at most 5000 vertices. The runner is the ComfyUI-LATO2
node's own (inner shells removed first, faces rebuilt from the edge logits as one hole-filled surface)."""
import os
import re
import subprocess
import threading
import time

from engine_job import IN, OUT, hf_dir, main, result, run, say

PY = '/opt/lato2-env/bin/python'
RUNNER = '/opt/lato2/node/runners/lato2_runner.py'
REPO = '/opt/lato2/LATO.2'
DINO = '/opt/dinov2'
CKPT = hf_dir('0x4c48/LATO.2')
PROGRESS = re.compile(r'\[lato2 progress\] ([\d.]+) (.*)')
SUMMARY = re.compile(r'\[lato2\] (\d+) -> (\d+) vertices, (\d+) faces in ([\d.]+)s')


def vram_watch(peak, stop):
    while not stop.is_set():
        try:
            out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5).stdout
            peak[0] = max(peak[0], max(int(x) for x in out.split()))
        except Exception:
            pass
        stop.wait(1.0)


def retopo(a):
    source = f"{IN}/{a.get('mesh', 'mesh.glb')}"
    if not os.path.exists(source):
        result({'ok': False, 'error': f'No mesh to retopologise: {source} is missing. Give the clean mesh as mesh.glb.'})
        return
    if not os.path.isdir(CKPT):
        result({'ok': False, 'error': 'The LATO.2 weights (0x4c48/LATO.2) are not downloaded. Fetch them in the model manager.'})
        return
    vertices = max(200, min(5000, int(a.get('vertices', 5000))))
    seed = int(a.get('seed', 42))
    command = [PY, '-u', RUNNER, '--repo', REPO, '--ckpt', CKPT, '--dino_hub_dir', DINO, '--input', source, '--output', f'{OUT}/mesh.glb',
               '--vert_num', str(vertices), '--seed', str(seed)]
    summary = {}

    def on_line(line):
        match = PROGRESS.search(line)
        if match:
            say(match.group(2), int(float(match.group(1))), 100)
        found = SUMMARY.search(line)
        if found:
            summary.update(zip(('before', 'vertices', 'faces', 'seconds'), found.groups()))

    peak, stop = [0], threading.Event()
    threading.Thread(target=vram_watch, args=(peak, stop), daemon=True).start()
    started = time.time()
    try:
        run(command, 'Loading LATO.2', on_line=on_line, cwd='/opt/lato2/node/runners')
    finally:
        stop.set()
    metrics = {'requestedVertices': vertices, 'seed': seed, 'wallSeconds': round(time.time() - started, 1), 'vramPeakMB': peak[0]}
    metrics.update({'vertices': int(summary['vertices']), 'faces': int(summary['faces']), 'seconds': float(summary['seconds']), 'inputVertices': int(summary['before'])} if summary else {})
    result({'files': {'mesh': 'mesh.glb'}, 'metrics': metrics})


if __name__ == '__main__':
    main({'retopo': retopo})
