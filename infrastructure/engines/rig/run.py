"""Rig (research step 11). `rig`: Make-It-Animatable places the 52 Mixamo joints, they are written in as the armature of the mesh's GLB, SkinTokens skins that mesh
against it (--use_skeleton), the skin is pruned to 4 influences and normalised, and ten extreme poses are rendered in Cycles. With skeleton='free' SkinTokens makes its
own skeleton and the humanoid relabel names it (the A/B). `animatable`: Make-It-Animatable's own weights, the same output."""
import json
import os
import time

from PIL import Image, ImageDraw

from engine_job import IN, OUT, hf_dir, main, result, run, say
from breasts import add_breasts
from rest_pose import standard_rest

MIA_PY = '/opt/venv-mia/bin/python'
SKIN_PY = '/opt/venv-skin/bin/python'
WORK = '/tmp/rig'


def mia_env():
    """Make-It-Animatable asks for the Hunyuan3D-2.1 ShapeVAE by name, under a models folder it reads from HY3DGEN_MODELS."""
    base = f'{WORK}/hy3dgen/tencent'
    os.makedirs(base, exist_ok=True)
    link = f'{base}/Hunyuan3D-2.1'
    if not os.path.exists(link):
        os.symlink(hf_dir('tencent/Hunyuan3D-2.1'), link)
    return {'HY3DGEN_MODELS': f'{WORK}/hy3dgen', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}


def sheet(poses, target, columns=5, cell=512):
    rows = (len(poses) + columns - 1) // columns
    picture = Image.new('RGB', (columns * cell, rows * cell), (40, 40, 44))
    draw = ImageDraw.Draw(picture)
    for index, pose in enumerate(poses):
        x, y = (index % columns) * cell, (index // columns) * cell
        with Image.open(pose['file']) as tile:
            picture.paste(tile.convert('RGB').resize((cell, cell), Image.LANCZOS), (x, y))
        draw.text((x + 12, y + 10), pose['name'], fill=(255, 255, 255))
    picture.save(target, quality=92)


def build(a, mode):
    start = time.time()
    mesh_name = a.get('mesh', 'mesh.glb')
    mesh = f'{IN}/{mesh_name}'
    if not os.path.exists(mesh):
        result({'ok': False, 'error': f'No {mesh_name} in the inputs: give the textured, game-ready mesh GLB.'})
        return
    if a.get('joints', 'mixamo52') != 'mixamo52':
        result({'ok': False, 'error': "Only joints='mixamo52' is built: the Mixamo 52-joint skeleton."})
        return
    os.makedirs(WORK, exist_ok=True)
    seed = int(a.get('seed', 42))
    npz = f'{WORK}/joints.npz'
    metrics = {'mode': mode, 'seed': seed}
    vram = 0.0

    if mode != 'free':
        run([MIA_PY, '/engine/mia_stage.py', mesh, npz, str(seed)], 'Placing the 52 Mixamo joints', env=mia_env(), cwd=WORK)
        import numpy as np
        found = np.load(npz)
        vram = max(vram, float(found['vram']))
        metrics['placeSeconds'] = round(float(found['seconds']), 1)

    job = {'mode': mode, 'mesh': mesh, 'mia': npz, 'out': f'{OUT}/mesh.glb', 'seed': seed, 'beams': int(a.get('beams', 10)), 'postprocess': bool(a.get('postprocess', False)),
           'cleanWeights': bool(a.get('cleanWeights', True)), 'workdir': WORK}
    json.dump(job, open(f'{WORK}/job.json', 'w'))
    run([SKIN_PY, '/engine/skin_stage.py', f'{WORK}/job.json'], 'Skinning the mesh', cwd=WORK)
    info = json.load(open(f'{OUT}/mesh.glb.json'))
    os.remove(f'{OUT}/mesh.glb.json')
    vram = max(vram, float(info.pop('vramGB', 0.0)))
    info.pop('armature', None)
    if info['skins'] != 1:
        raise RuntimeError(f"The rigged file holds {info['skins']} skins; one armature is expected.")
    if info['maxInfluences'] > 4:
        raise RuntimeError(f"A vertex carries {info['maxInfluences']} influences; the limit is 4.")
    if mode != 'free' and info['joints'] != 52:
        raise RuntimeError(f"The armature has {info['joints']} joints; the Mixamo template has 52.")
    metrics.update(info)
    files = {'mesh': 'mesh.glb'}
    # before anything looks at it: the poses below test the rest the motion comes to
    if mode != 'free' and a.get('standardRest', True):
        say('Turning the palms down')
        turned = standard_rest(f'{OUT}/mesh.glb')
        metrics['palmsDown'] = turned if turned else 'no rig it knows'
    if mode != 'free' and a.get('breasts', 'auto') is not False:
        say('Placing the breast bones')
        metrics['breasts'] = add_breasts(f'{OUT}/mesh.glb')

    if a.get('poses', True):
        folder = f'{OUT}/_poses'
        os.makedirs(folder, exist_ok=True)
        json.dump({'mesh': f'{OUT}/mesh.glb', 'out': folder, 'size': int(a.get('poseSize', 640))}, open(f'{WORK}/poses.json', 'w'))
        run(['blender', '-b', '--factory-startup', '--python-exit-code', '1', '-P', '/engine/poses.py', '--', f'{WORK}/poses.json'], 'Rendering the ten poses')
        made = json.load(open(f'{folder}/poses.json'))
        say('Laying out the sheet')
        sheet(made['poses'], f'{OUT}/poses.jpg')
        files['poses'] = 'poses.jpg'
        # the joints close up: at full-body distance nobody sees a collapsed elbow
        sheet(made['bends'], f'{OUT}/bends.jpg', columns=4)
        files['bends'] = 'bends.jpg'
        metrics['renderDevice'] = made['device']
        metrics['renderDevices'] = made.get('devices', [])
        metrics['renderSeconds'] = made.get('renderSeconds')
        metrics['bendEdgeRatios'] = {bend['name']: bend.get('edgeRatios') for bend in made['bends']}
        import shutil
        shutil.rmtree(folder)

    metrics['seconds'] = round(time.time() - start, 1)
    metrics['vramPeakGB'] = round(vram, 2)
    result({'files': files, 'metrics': metrics})


def rig(a):
    build(a, 'free' if a.get('skeleton', 'template') == 'free' else 'skeleton')


def animatable(a):
    build(a, 'animatable')


def authored_skin(a):
    """Predict body weights on the supplied native skeleton without replacing it."""
    mesh = f"{IN}/{a.get('mesh', 'mesh.glb')}"
    if not os.path.exists(mesh):
        raise ValueError('The authored skin tool requires mesh.glb')
    if a.get('postprocess') or a.get('cleanWeights'):
        raise ValueError('Authored skin does not apply postprocessing or weight repair')
    beams = int(a.get('beams', 10))
    if beams < 1:
        raise ValueError('SkinTokens beam count must be positive')
    os.makedirs(WORK, exist_ok=True)
    output = f'{OUT}/mesh.glb'
    job = {'mode': 'authored', 'mesh': mesh, 'out': output, 'seed': int(a.get('seed', 42)), 'beams': beams}
    job_path = f'{WORK}/authored-job.json'
    with open(job_path, 'w') as handle:
        json.dump(job, handle)
    run([SKIN_PY, '/engine/skin_stage.py', job_path], 'Predicting authored body weights', cwd=WORK)
    with open(output + '.json') as handle:
        metrics = json.load(handle)
    os.remove(output + '.json')
    if metrics.get('joints') != 52 or metrics.get('tokenParentMismatches') != 0 or metrics.get('maxInfluences', 5) > 4:
        raise RuntimeError('Authored SkinTokens output failed its skeleton or influence contract')
    result({'files': {'mesh': 'mesh.glb'}, 'metrics': metrics})


def authored_verify(a):
    """Verify and reuse a retained weight-only prediction without model inference."""
    import shutil
    import sys
    sys.path.insert(0, '/opt/skintokens')
    from skintokens import glb_io
    from authored_skin.glb import inspect, verify

    mesh = f"{IN}/{a.get('mesh', 'mesh.glb')}"
    weighted = f"{IN}/{a.get('weighted', 'weighted.glb')}"
    if not os.path.isfile(mesh) or not os.path.isfile(weighted):
        raise ValueError('Authored verification requires original mesh.glb and weighted.glb')
    source = inspect(mesh, glb_io.load_asset(mesh))
    metrics = verify(source, weighted)
    shutil.copyfile(weighted, f'{OUT}/mesh.glb')
    result({'files': {'mesh': 'mesh.glb'}, 'metrics': metrics})


if __name__ == '__main__':
    main({'rig': rig, 'animatable': animatable, 'authored-skin': authored_skin, 'authored-verify': authored_verify})
