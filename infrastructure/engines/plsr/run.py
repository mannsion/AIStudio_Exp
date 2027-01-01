"""Refine (research step 4, the A/B against Hi3D): PLSR's progressive localized super-resolution of the coarse mesh with the hero picture,
geometry and PBR together, 640 then 1280. The mesh comes back in the input's coordinates (output_space "input")."""
import glob
import json
import os
import shutil
import time

from engine_job import IN, OUT, hf_cache, hf_dir, main, result, run, say

PY = '/opt/venv/bin/python'
WORK = '/tmp/plsr'
SEQUENCE = (640, 1280, 2560)


def refine(a):
    from PIL import Image
    hf_cache()
    resolution = int(a.get('resolution', 1280))
    if resolution not in SEQUENCE:
        return result({'ok': False, 'error': f'resolution must be one of {SEQUENCE}; the research runs 1280.'})
    seed = int(a.get('seed', 42))
    mesh = f"{IN}/{a.get('mesh', 'mesh.glb')}"
    reference = f"{IN}/{a.get('reference', 'reference.png')}"
    with Image.open(reference) as image:
        alpha = image.getchannel('A').getextrema() if 'A' in image.getbands() else (255, 255)
        size = image.size
    if alpha[0] == 255:
        return result({'ok': False, 'error': 'reference.png needs a transparent background (RGBA). Cut the hero picture out first; PLSR keeps only the foreground.'})
    # PLSR refines colour with the geometry and refuses a mesh with no material: a shape from the shape step, with its texture stage off, gets a plain one
    import trimesh
    plain = trimesh.load(mesh, force='mesh', process=False)
    if not isinstance(plain.visual, trimesh.visual.TextureVisuals):
        plain.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(baseColorFactor=[200, 200, 200, 255], metallicFactor=0.0, roughnessFactor=0.8))
        os.makedirs(WORK, exist_ok=True)
        mesh = f'{WORK}/coarse.glb'
        plain.export(mesh)
    sequence = [r for r in SEQUENCE if r <= resolution]
    command = [PY, '-m', 'plsr', 'infer', '--image', reference, '--mesh', mesh, '--output-dir', WORK, '--seed', str(seed),
               '--resolutions', *map(str, sequence), '--texture-size', str(int(a.get('textureSize', 4096))),
               '--decimation-target', str(int(a.get('decimationTarget', 500000)))]
    if a.get('lowMemory', True):
        command.append('--low-memory')
    env = {
        'TRELLIS2_REPO_ID': hf_dir('microsoft/TRELLIS.2-4B'),
        'PLSR_REPO_ID': hf_dir('yxliu/PLSR'),
        'DINO_REPO_ID': hf_dir('camenduru/dinov3-vitl16-pretrain-lvd1689m'),
        'MAPANYTHING_REPO_ID': hf_dir('facebook/map-anything'),
        'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True',
        'OMP_NUM_THREADS': '4',
    }
    now = {'stage': 'Loading PLSR'}
    say(now['stage'], 0, 100)

    def on_line(line):
        text = line.lower()
        for level in sequence:
            if f'mesh_{level}.glb' in text and ('writing' in text or 'exported' in text):
                now['stage'] = f'Wrote the {level} mesh'
                say(now['stage'], 100, 100)
        if 'camera' in text and 'estimat' in text:
            now['stage'] = 'Finding the reference camera'
            say(now['stage'], 0, 100)

    started = time.time()
    run(command, now['stage'], env=env, on_line=on_line)
    seconds = time.time() - started
    final = f'{WORK}/mesh_{resolution}.glb'
    if not os.path.exists(final):
        raise RuntimeError(f'PLSR finished without mesh_{resolution}.glb; see log.txt')
    shutil.move(final, f'{OUT}/mesh.glb')
    metrics = {'seconds': round(seconds, 1), 'resolution': resolution, 'seed': seed, 'referenceSize': f'{size[0]}x{size[1]}'}
    peak = 0
    for path in glob.glob(f'{WORK}/*.jsonl'):
        for line in open(path):
            try:
                peak = max(peak, json.loads(line).get('cuda_peak_allocated_bytes', 0))
            except ValueError:
                pass
    if peak:
        metrics['vramPeakGB'] = round(peak / 2**30, 2)
    try:
        import trimesh
        scene = trimesh.load(f'{OUT}/mesh.glb', force='scene', process=False)
        metrics['faces'] = int(sum(len(g.faces) for g in scene.geometry.values() if hasattr(g, 'faces')))
    except Exception as error:
        metrics['facesError'] = str(error)[:80]
    report = f'{WORK}/report.json'
    if os.path.exists(report):
        metrics['report'] = json.load(open(report)).get('status', '')
    result({'files': {'mesh': 'mesh.glb'}, 'metrics': metrics})


if __name__ == '__main__':
    main({'refine': refine})
