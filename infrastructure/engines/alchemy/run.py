"""Edit (research step 7): Alchemy3D edits the asset itself, before retopo, from a picture or from words. The variants are loaded from the model view:
alchemy (the primary, picture), turbo (3 steps per sampler, LoRA on it), flux-pbr (FLUX.2 encoder for the PBR texture), instruct (words, Qwen3.5-2B).
Each model sits in RAM and goes to the card only for its own stage, so the peak is one 5 GB flow model plus its activations. segment (Alchemy3D-Segment)
labels the parts of the asset from 1 to 8 flat-coloured pictures of it."""
import glob
import json
import os
import time

from engine_job import IN, OUT, hf_cache, hf_dir, main, result, say

DINOV3 = ('facebook/dinov3-vitl16-pretrain-lvd1689m', 'camenduru/dinov3-vitl16-pretrain-lvd1689m')
# FLUX.2-dev is gated; unsloth/FLUX.2-dev holds the same ae.safetensors (identical git blob of the same LFS file) and is open.
FLUX = ('black-forest-labs/FLUX.2-dev', 'unsloth/FLUX.2-dev')
VARIANTS = {
    'alchemy': 'libadi/Alchemy3D',
    'turbo': 'libadi/Alchemy3D-Turbo',
    'flux-pbr': 'libadi/Alchemy3D-Flux',
    'instruct': 'libadi/Alchemy3D-Instruct',
    'segment': 'libadi/Alchemy3D-Segment',
}
# Which models each pipeline step needs on the card, by their key in pipeline.models.
STEPS = {
    'encode': ('sparse_structure_encoder', 'shape_slat_encoder', 'tex_slat_encoder'),
    'sample_sparse_structure': ('sparse_structure_flow_model', 'sparse_structure_decoder'),
    'sample_shape_slat': ('shape_slat_flow_model',),
    'sample_tex_slat': ('tex_slat_flow_model',),
    'decode_latent': ('shape_slat_decoder', 'tex_slat_decoder'),
}
LABELS = {
    'encode_cond': 'Reading the picture or the words',
    'encode': 'Reading the source asset',
    'sample_sparse_structure': 'Editing the structure',
    'sample_shape_slat': 'Editing the shape',
    'sample_tex_slat': 'Editing the texture',
    'decode_latent': 'Decoding the result',
}


def swap(node, old, new, count):
    """Replaces a string value everywhere in the pipeline config and counts the hits."""
    if isinstance(node, dict):
        return {k: swap(v, old, new, count) for k, v in node.items()}
    if isinstance(node, list):
        return [swap(v, old, new, count) for v in node]
    if node == old:
        count.append(1)
        return new
    return node


def prepare(repo):
    """A local copy of the variant's folder with its gated names pointed at open copies: the checkpoints are linked, only pipeline.json is rewritten,
    and every patch is counted so a changed upstream config fails here and not silently."""
    source = hf_dir(repo)
    target = f"/tmp/alchemy/{repo.split('/')[1]}"
    os.makedirs(target, exist_ok=True)
    for name in os.listdir(source):
        if name != 'pipeline.json' and not os.path.lexists(f'{target}/{name}'):
            os.symlink(f'{source}/{name}', f'{target}/{name}')
    config = json.load(open(f'{source}/pipeline.json'))
    text = json.dumps(config)
    for old, new in (DINOV3, FLUX):
        hits = []
        config = swap(config, old, new, hits)
        if old in text and not hits:
            raise RuntimeError(f'{repo}: could not point {old} at {new}')
        if old in json.dumps(config):
            raise RuntimeError(f'{repo}: {old} is still in pipeline.json')
    # RMBG-2.0 is gated and non-commercial: the pictures already carry alpha, and edit() refuses one that does not.
    if 'rembg_model' in config['args']:
        config['args']['rembg_model'] = {'name': 'KeepAlpha', 'args': {}}
        if 'RMBG' in json.dumps(config):
            raise RuntimeError(f'{repo}: RMBG-2.0 is still in pipeline.json')
    json.dump(config, open(f'{target}/pipeline.json', 'w'), indent=1)
    return target


def load(mode):
    import torch
    hf_cache()
    import alchemy3d.pipelines.rembg as rembg

    class KeepAlpha:
        def __call__(self, image):
            raise RuntimeError('The picture needs a transparent background.')

    rembg.KeepAlpha = KeepAlpha
    from alchemy3d.pipelines import Pipeline
    say(f'Loading Alchemy3D ({mode})', 0, 1)
    pipe = Pipeline.from_pretrained(prepare(VARIANTS[mode]))
    # Everything the encoders put on the card while loading goes back to RAM; each step brings its own models in.
    for part in conditioners(pipe):
        part.to('cpu')
    torch.cuda.empty_cache()
    pipe._device = torch.device('cuda')
    return pipe


def conditioners(pipe):
    parts = [pipe.__dict__[n] for n in ('image_cond_model', 'pbr_image_cond_model', 'text_cond_model') if pipe.__dict__.get(n) is not None]
    return parts + list(pipe.__dict__.get('cond_projection', {}).values())


def offload(pipe, steps):
    """Wraps the pipeline's steps: models to the card for the step, back to RAM after it, progress said at each."""
    import torch
    count = {'n': 0}

    def wrap(name, find):
        original = getattr(pipe, name)

        def call(*a, **k):
            count['n'] += 1
            say(LABELS[name], count['n'], steps)
            parts = find()
            for part in parts:
                part.to('cuda')
            try:
                return original(*a, **k)
            finally:
                for part in parts:
                    part.to('cpu')
                torch.cuda.empty_cache()
        setattr(pipe, name, call)

    for name, keys in STEPS.items():
        wrap(name, lambda keys=keys: [pipe.models[x] for x in keys if x in pipe.models])
    wrap('encode_cond', lambda: conditioners(pipe))


def fit(mesh, source):
    """The pipeline works in a unit box; this puts the result back at the source asset's size and place."""
    import numpy as np
    import trimesh
    bounds = trimesh.load(source).bounds
    low, high = mesh.bounds
    scale = float((bounds[1] - bounds[0]).max() / max(float((high - low).max()), 1e-9))
    matrix = np.eye(4)
    matrix[:3, :3] *= scale
    matrix[:3, 3] = (bounds[0] + bounds[1]) / 2 - (low + high) / 2 * scale
    mesh.apply_transform(matrix)
    return mesh


def to_glb(output, source, a):
    import o_voxel
    say('Baking the texture', 0, 1)
    glb = o_voxel.postprocess.to_glb(
        vertices=output.vertices, faces=output.faces, attr_volume=output.attrs, coords=output.coords, attr_layout=output.layout,
        voxel_size=output.voxel_size, aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]], decimation_target=int(a.get('faces', 1000000)),
        texture_size=int(a.get('textureSize', 4096)), remesh=True, remesh_band=1, remesh_project=0, verbose=False)
    fit(glb, source).export(f'{OUT}/mesh.glb')
    return glb


def has_alpha(path):
    import numpy as np
    from PIL import Image
    image = Image.open(path)
    return image.mode == 'RGBA' and bool((np.array(image)[:, :, 3] < 255).any())


def edit(a):
    import torch
    mesh = f"{IN}/{a.get('mesh', 'mesh.glb')}"
    picture = f"{IN}/{a.get('picture', 'picture.png')}"
    instruction = str(a.get('instruction', '')).strip()
    mode = a.get('mode') or ('turbo' if os.path.exists(picture) else 'instruct')
    if mode not in ('alchemy', 'turbo', 'flux-pbr', 'instruct'):
        return result({'ok': False, 'error': f"mode '{mode}' is not one of instruct, turbo, flux-pbr (or alchemy for the full 12-step picture model)."})
    if mode == 'instruct' and not instruction:
        return result({'ok': False, 'error': 'instruct mode needs the instruction, in words: what to add, remove or replace.'})
    if mode != 'instruct':
        if not os.path.exists(picture):
            return result({'ok': False, 'error': f'{mode} mode needs picture.png: the edited asset as a picture with a transparent background.'})
        if not has_alpha(picture):
            return result({'ok': False, 'error': 'picture.png has no transparent background. Cut the subject out first, then run again.'})
    seed = int(a.get('seed', 42))
    start = time.time()
    pipe = load(mode)
    offload(pipe, 6)
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        if mode == 'instruct':
            output = pipe.run(source=mesh, instruction=instruction, seed=seed, resolution=int(a.get('resolution', 512)))[0]
        else:
            output = pipe.run(source=mesh, image=picture, seed=seed, resolution=int(a.get('resolution', 512)))[0]
        glb = to_glb(output, mesh, a)
    result({'files': {'mesh': 'mesh.glb'}, 'metrics': {
        'mode': mode, 'seed': seed, 'seconds': round(time.time() - start, 1), 'vramPeakGb': round(torch.cuda.max_memory_allocated() / 2**30, 2),
        'faces': int(len(glb.faces))}})


def segment(a):
    """Labels the parts of the asset. Alchemy3D-Segment takes 1 to 8 flat-coloured pictures of it (one colour per part, transparent background),
    from args.images or segments/*.png; it has no text prompt, so `prompt` is only kept in the metrics."""
    import torch
    mesh = f"{IN}/{a.get('mesh', 'mesh.glb')}"
    names = [f'{IN}/{n}' for n in a.get('images', [])] or sorted(glob.glob(f'{IN}/segments/*.png')) or ([f"{IN}/{a.get('picture', 'picture.png')}"] if os.path.exists(f"{IN}/{a.get('picture', 'picture.png')}") else [])
    if not 1 <= len(names) <= 8:
        return result({'ok': False, 'error': 'segment needs 1 to 8 flat-coloured pictures of the asset, one colour per part, with a transparent background (segments/*.png).'})
    for name in names:
        if not has_alpha(name):
            return result({'ok': False, 'error': f'{os.path.basename(name)} has no transparent background. Cut the parts out first, then run again.'})
    seed = int(a.get('seed', 42))
    start = time.time()
    pipe = load('segment')
    offload(pipe, 4)
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        meshes, labels = pipe.run(source=mesh, image=[names], seed=seed, resolution=int(a.get('resolution', 512)), return_label=True)
        glb = to_glb(meshes[0], mesh, a)
    face_labels = [int(x) for x in labels[0]]
    json.dump(face_labels, open(f'{OUT}/labels.json', 'w'))
    result({'files': {'mesh': 'mesh.glb', 'labels': 'labels.json'}, 'metrics': {
        'seed': seed, 'views': len(names), 'parts': len(set(face_labels)), 'prompt': str(a.get('prompt', ''))[:200], 'seconds': round(time.time() - start, 1),
        'vramPeakGb': round(torch.cuda.max_memory_allocated() / 2**30, 2), 'faces': int(len(glb.faces))}})


if __name__ == '__main__':
    main({'edit': edit, 'segment': segment})
