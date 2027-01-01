"""Texture (research step 10 A/B): UltraTex on Qwen-Image 2.1 (Atlas3DSS/UltraTex, the steps of its scripts/skin_mesh.sh with BACKEND=qwen21):
Blender renders six G-buffer views, the Qwen-Image 2.1 LoRA paints them from the reference, the views bake to the mesh's UVs, Blender writes the GLB."""
import os
import subprocess
import sys
import threading
import time

from engine_job import IN, OUT, copy, hf_dir, main, result, run, say

CODE = '/opt/ultratex'
BLENDER = os.environ.get('BLENDER', '/opt/blender/blender')
NAME = 'asset'


def vram_watch():
    """Peak card memory (MiB) while the job runs, read from nvidia-smi: the upstream runs in a child process."""
    state = {'peak': 0, 'stop': False}

    def loop():
        while not state['stop']:
            try:
                out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10).stdout
                state['peak'] = max(state['peak'], int(out.strip().splitlines()[0]))
            except Exception:
                pass
            time.sleep(1)
    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    return state


def prepare_reference(source, target, resolution):
    """The reference as RGBA webp at the view size; a flat background is keyed out when the picture has no alpha (as skin_mesh.sh does)."""
    import cv2
    import numpy as np
    from PIL import Image
    im = Image.open(source).convert('RGBA')
    if im.getextrema()[3][0] == 255:
        a = np.asarray(im).astype(int)
        diff = np.abs(a[..., :3] - a[0, 0, :3]).sum(-1)
        alpha = cv2.morphologyEx((diff > 40).astype('uint8') * 255, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        im.putalpha(Image.fromarray(alpha))
    im.resize((resolution, resolution), Image.LANCZOS).save(target, format='WEBP', lossless=True)


def texture(a):
    import trimesh
    started = time.time()
    seed = int(a.get('seed', 42))
    resolution = int(a.get('resolution', 1024))
    steps = int(a.get('steps', 25))
    guidance = float(a.get('guidance', 4.0))
    size = int(a.get('textureSize', 2048))
    mesh_path = f"{IN}/{a.get('mesh', 'mesh.glb')}"
    reference = f"{IN}/{a.get('reference', 'reference.png')}"
    loaded = trimesh.load(mesh_path, force='mesh', process=False)
    if getattr(loaded.visual, 'uv', None) is None or len(loaded.visual.uv) == 0:
        result({'ok': False, 'error': 'The mesh has no UV map. UltraTex bakes onto the mesh\'s own UVs: unwrap it first (the UV step), then texture.'})
        return

    ultra = hf_dir('orwelian84/UltraTex-Qwen-Image-2.1') + '/qwen21'
    base = hf_dir('Comfy-Org/Qwen-Image-2.1')
    model = f'{base}/diffusion_models/qwen_image_2.1_bf16.safetensors'
    vae = f'{base}/vae/qwen_image_2.1_vae_bf16.safetensors'
    for path in (model, vae, f'{ultra}/lora/dit_lora.safetensors', f'{ultra}/decoder_step1200.safetensors', f'{ultra}/text_cond.safetensors'):
        if not os.path.exists(path):
            raise FileNotFoundError(f'Missing weight file {path}')

    asset = f'{OUT}/work/{NAME}'
    os.makedirs(asset, exist_ok=True)
    env = {'PYTHONPATH': f'{CODE}:/engine', 'COMFY_ROOT': '/opt/comfyui', 'QWEN21_MODEL_PATH': model, 'QWEN21_VAE_PATH': vae,
           'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True', 'TOKENIZERS_PARALLELISM': 'false', 'PYTHONUNBUFFERED': '1'}

    vram = vram_watch()
    say('Rendering the six G-buffer views', 0, 100)
    run([BLENDER, '-b', '-P', f'{CODE}/tools/render_gbuffer.py', '--', '--mesh', mesh_path, '--out', asset, '--res', str(resolution)], 'Rendering the six G-buffer views', env=env, cwd=CODE)
    if not os.path.isdir(f'{asset}/uv'):
        raise RuntimeError('The G-buffer render made no UV pass: the mesh may be empty or without UVs.')
    prepare_reference(reference, f'{asset}/{NAME}_resize.webp', resolution)
    with open(f'{asset}/eval.json', 'w') as file:
        file.write('[{"prompt": "", "image_dir": "%s", "id": "%s", "ref_image_path": "%s/%s_resize.webp"}]' % (asset, NAME, asset, NAME))

    # tqdm lines of the sampler become the bar; the stage is named once
    run([sys.executable, f'{CODE}/inference_mv.py', '--backbone', 'qwen21', '--text_cond_path', f'{ultra}/text_cond.safetensors', '--eval_data_json', f'{asset}/eval.json',
         '--resolution', str(resolution), '--project_dir', f'{asset}/ultratex', '--lora_path', f'{ultra}/lora', '--decoder_ckpt', f'{ultra}/decoder_step1200.safetensors',
         '--model_path', model, '--vae_path', vae, '--inference_num_steps', str(steps), '--seed', str(seed), '--dataset_type', 'ai'],
        'Painting the six views on Qwen-Image 2.1', env=env, cwd=CODE)
    canvases = sorted(f for f in os.listdir(f'{asset}/ultratex') if f.startswith('result_') and f.endswith('.webp'))
    if not canvases:
        raise RuntimeError('UltraTex made no albedo canvas.')
    canvas = f'{asset}/ultratex/{canvases[0]}'
    from PIL import Image
    Image.open(canvas).convert('RGB').save(f'{OUT}/preview.jpg', quality=88)
    say(preview=f'{OUT}/preview.jpg')

    say('Baking the views onto the UVs', 0, 100)
    run([sys.executable, f'{CODE}/tools/bake_views_to_uv.py', '--asset-dir', asset, '--canvas', canvas, '--out', f'{asset}/albedo_baked.png', '--size', str(size)],
        'Baking the views onto the UVs', env=env, cwd=CODE)
    say('Writing the textured mesh', 0, 100)
    run([BLENDER, '-b', '-P', f'{CODE}/tools/apply_texture.py', '--', '--mesh', mesh_path, '--texture', f'{asset}/albedo_baked.png', '--out', f'{asset}/{NAME}_skinned.glb'],
        'Writing the textured mesh', env=env, cwd=CODE)
    copy(f'{asset}/{NAME}_skinned.glb', f'{OUT}/mesh.glb')
    copy(f'{asset}/albedo_baked.png', f'{OUT}/albedo.png')
    vram['stop'] = True
    result({'files': {'mesh': 'mesh.glb', 'albedo': 'albedo.png'},
            'metrics': {'seconds': round(time.time() - started, 1), 'vramPeakMiB': vram['peak'], 'resolution': resolution, 'steps': steps, 'textureSize': size, 'seed': seed,
                        'guidance': f'{guidance} asked, unused: inference_mv.py samples with an empty prompt at CFG 1'}})


if __name__ == '__main__':
    main({'texture': texture})
