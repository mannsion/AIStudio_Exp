"""Shape (research step 3), Bit's fast look: Pixal3D multi-view in fp8 through LocalMesh Engine 1.2.0, the four views in, a mesh out. The engine's own
`draft` tier on its four-view (ported) path: structure, shape and texture each at 8 steps. Its texture is made but not kept: the mesh leaves bare, as the
Espalier shape does, and every later step textures it again. Never the output."""
import os
import shutil
import time

from engine_job import HF_ROOT, IN, OUT, args, hf_cache, hf_dir, log, main, result, say

REPO = 'Qtn-Cls/LocalMeshEngine'
DINOV3 = 'camenduru/dinov3-vitl16-pretrain-lvd1689m'
ROOT = '/tmp/localmesh'
# the engine's own names for the four sides: the front, then the sides as the viewer sees them
VIEWS = (('droite', 'view01_azim090.png'), ('dos', 'view02_azim180.png'), ('gauche', 'view03_azim270.png'))
FRONT = 'view00_azim000.png'


def runtime():
    """The engine reads `$LOCALMESH_ROOT/models` by exact names. TRELLIS.2-4B is a folder of its own here, because the engine writes its side-car descriptor
    beside the weights; everything else is a link into the read-only model view."""
    source = hf_dir(REPO)
    models = f'{ROOT}/models'
    os.makedirs(f'{models}/TRELLIS.2-4B', exist_ok=True)
    for name in os.listdir(f'{source}/TRELLIS.2-4B'):
        target = f'{models}/TRELLIS.2-4B/{name}'
        if os.path.lexists(target):
            continue
        if name == 'ckpts_fp8':
            os.symlink(f'{source}/TRELLIS.2-4B/{name}', target)
        else:
            shutil.copy2(f'{source}/TRELLIS.2-4B/{name}', target)
    for name in ('microsoft', 'multivue'):
        if not os.path.lexists(f'{models}/{name}'):
            os.symlink(f'{source}/{name}', f'{models}/{name}')
    os.makedirs(f'{models}/facebook', exist_ok=True)
    if not os.path.lexists(f'{models}/facebook/dinov3-vitl16-pretrain-lvd1689m'):
        os.symlink(hf_dir(DINOV3), f'{models}/facebook/dinov3-vitl16-pretrain-lvd1689m')
    os.environ['LOCALMESH_ROOT'] = ROOT
    os.environ['HF_HUB_OFFLINE'] = '1'


def missing():
    need = [f'{HF_ROOT}/Qtn-Cls--LocalMeshEngine/{name}' for name in (
        'TRELLIS.2-4B/pipeline_fp8.json', 'TRELLIS.2-4B/ckpts_fp8', 'microsoft/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16.safetensors',
        'multivue/structure_mv_fp8.safetensors', 'multivue/forme_512_mv_fp8.safetensors', 'multivue/forme_1024_mv_fp8.safetensors', 'multivue/champ.safetensors')]
    need.append(f"{HF_ROOT}/{DINOV3.replace('/', '--')}/model.safetensors")
    return [path.replace(HF_ROOT + '/', '') for path in need if not os.path.exists(path)]


def bare(source, target):
    """The engine's GLB with its texture dropped, the front turned to +Z the way every later step takes a person (the same half turn Espalier makes of o_voxel's export)."""
    import numpy as np
    import trimesh
    loaded = trimesh.load(source, process=False)
    parts = loaded.dump(concatenate=False) if isinstance(loaded, trimesh.Scene) else [loaded]
    mesh = parts[0] if len(parts) == 1 else trimesh.util.concatenate(parts)
    out = trimesh.Trimesh(np.asarray(mesh.vertices), np.asarray(mesh.faces), process=False)
    out.apply_transform(np.array([[-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]], dtype=float))
    out.export(target)
    return len(out.faces)


def shape(a):
    lacking = missing()
    if lacking:
        return result({'ok': False, 'error': 'Missing weights: ' + ', '.join(lacking) + '. Download them in the Weightroom.'})
    paths = {name: f'{IN}/views/{name}' for name in (FRONT, *(view[1] for view in VIEWS))}
    absent = [name for name, path in paths.items() if not os.path.exists(path)]
    if absent:
        return result({'ok': False, 'error': 'Pixal3D multi-view needs all four views cut out with their alpha: missing ' + ', '.join(absent) + '.'})
    hf_cache()
    runtime()
    seed = int(a.get('seed', 42))
    from localmesh_engine.pipeline import Engine, GenerateSettings
    settings = GenerateSettings(images=[paths[FRONT]], vues={role: paths[name] for role, name in VIEWS}, detail=a.get('tier', 'draft'), seed=seed, chemin_mv='porte',
                                projection_texture=False, bake_normal_map=False, origin_at_base=False)
    if a.get('faces'):
        settings.finish.target_faces = int(a['faces'])
    started = time.time()
    shown = {'stage': ''}

    def progress(stage, fraction):
        shown['stage'] = stage
        say(stage, int(fraction * 100), 100)

    say('Loading LocalMesh Engine', 0, 100)
    outcome = Engine().generate(settings, f'{OUT}/lm', progress=progress)
    faces = bare(str(outcome.glb_path), f'{OUT}/mesh.glb')
    shutil.rmtree(f'{OUT}/lm', ignore_errors=True)
    for note in outcome.notes:
        log(note)
    result({'files': {'mesh': 'mesh.glb'}, 'metrics': {'model': 'pixal3d-fp8', 'tier': settings.detail, 'seed': seed, 'faces': faces, 'seconds': round(time.time() - started, 1),
                                                         'vramPeakGB': round(outcome.peak_vram_gb, 2), 'notes': ' | '.join(outcome.notes)[:800]}})


if __name__ == '__main__':
    main({'shape': shape})
