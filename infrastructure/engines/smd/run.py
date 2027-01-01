"""Shape (research step 3), Bit's fast look and never the output: SMD-TRELLIS.2, TRELLIS.2-4B with the 4-step distilled shape student fused in.
Shape stage only (sparse structure at its own sampler, shape SLat in 4 steps, 1024 pipeline), no texture; the picture needs its alpha."""
import json
import os
import time

from engine_job import IN, OUT, hf_cache, hf_dir, main, result, say

SMD = '/opt/smd'
BASE = 'microsoft/TRELLIS.2-4B'
DINOV3 = 'camenduru/dinov3-vitl16-pretrain-lvd1689m'
KEEP = ('sparse_structure_decoder', 'sparse_structure_flow_model', 'shape_slat_decoder', 'shape_slat_flow_model_1024')


def pipeline_folder():
    """The base model folder as a local path: its pipeline.json with the shape parts only, DINOv3 by local path and no background remover."""
    folder = '/tmp/trellis2-base'
    os.makedirs(folder, exist_ok=True)
    source = hf_dir(BASE)
    if not os.path.exists(f'{folder}/ckpts'):
        os.symlink(f'{source}/ckpts', f'{folder}/ckpts')
    config = json.load(open(f'{source}/pipeline.json'))
    args = config['args']
    args['models'] = {k: v for k, v in args['models'].items() if k in KEEP}
    args['image_cond_model']['args']['model_name'] = hf_dir(DINOV3)
    args['rembg_model'] = {'name': 'NoBackgroundRemover', 'args': {}}
    json.dump(config, open(f'{folder}/pipeline.json', 'w'))
    return folder


def shape(a):
    hf_cache()
    cache = os.environ.get('ENGINE_CACHE') or '/tmp'
    os.makedirs(f'{cache}/flex_gemm', exist_ok=True)
    os.environ.setdefault('FLEX_GEMM_AUTOTUNE_CACHE_PATH', f'{cache}/flex_gemm/autotune_cache.json')
    say('Loading SMD-TRELLIS.2')
    import numpy as np
    import torch
    import trimesh
    from types import SimpleNamespace
    from PIL import Image
    from trellis2.pipelines import Trellis2ImageTo3DPipeline, rembg
    from inference_utils import fuse_adapter, sigma_grid
    rembg.NoBackgroundRemover = lambda **kw: None

    seed = int(a.get('seed', 42))
    target = int(a.get('faces', 1000000))
    image = Image.open(f"{IN}/{a.get('image', 'views/view00_azim000.png')}")
    if image.mode != 'RGBA' or np.all(np.array(image)[:, :, 3] == 255):
        return result({'ok': False, 'error': 'The picture has no alpha cut-out. Give the front view with its transparent background.'})
    started = time.time()
    torch.cuda.reset_peak_memory_stats()

    class StudentSampler:
        def __init__(self, spec):
            self.spec = spec

        @torch.no_grad()
        def sample(self, model, noise, cond, concat_cond=None, **kwargs):
            grid = sigma_grid(self.spec, 1024, 1024).to(noise.device)
            state = noise.replace(noise.feats.to(torch.bfloat16))
            for index, (t, next_t) in enumerate(zip(grid[:-1], grid[1:])):
                say('Shaping in 4 steps', index, 4)
                time_step = (t * 1000).expand(state.shape[0]).float()
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    velocity = model(state, time_step, cond, concat_cond=concat_cond)
                state = state.replace(state.feats + velocity.feats.to(state.feats.dtype) * (next_t - t).to(state.feats.dtype))
            return SimpleNamespace(samples=state)

    with torch.inference_mode():
        pipe = Trellis2ImageTo3DPipeline.from_pretrained(pipeline_folder())
        pipe.cuda()
        specs = json.load(open(f'{SMD}/config.json'))
        model = pipe.models['shape_slat_flow_model_1024']
        model.to(device='cuda', dtype=torch.bfloat16)
        model.convert_to(torch.bfloat16)
        say('Fusing the 4-step shape adapter')
        fuse_adapter(model, f"{hf_dir('zjwfufu/SMD-TRELLIS.2')}/shape/lora")
        model.cpu()
        pipe.shape_slat_sampler = StudentSampler(specs['shape'])

        say('Reading the picture')
        torch.manual_seed(seed)
        image = pipe.preprocess_image(image)
        cond_1024 = pipe.get_cond([image], 1024)
        cond_512 = pipe.get_cond([image], 512)
        say('Building the structure')
        coords = pipe.sample_sparse_structure(cond_512, 64, 1, {})
        slat = pipe.sample_shape_slat(cond_1024, model, coords, {'steps': 4})
        torch.cuda.empty_cache()
        say('Decoding the surface')
        meshes, _ = pipe.decode_shape_slat(slat, 1024)
        mesh = meshes[0]
        mesh.fill_holes()
        if mesh.faces.shape[0] > target:
            say('Reducing to the face budget')
            mesh.simplify(target)
        vertices = mesh.vertices.float().cpu().numpy()
        faces = mesh.faces.cpu().numpy()
    # TRELLIS is Z-up; glTF is Y-up (the same turn o_voxel's own GLB export makes)
    vertices[:, 1], vertices[:, 2] = vertices[:, 2].copy(), -vertices[:, 1].copy()
    trimesh.Trimesh(vertices, faces, process=False).export(f'{OUT}/mesh.glb')
    result({'files': {'mesh': 'mesh.glb'}, 'metrics': {'faces': int(faces.shape[0]), 'seconds': round(time.time() - started, 1), 'vramPeakGB': round(torch.cuda.max_memory_allocated() / 2**30, 2), 'seed': seed, 'voxels': int(coords.shape[0])}})


if __name__ == '__main__':
    main({'shape': shape})
