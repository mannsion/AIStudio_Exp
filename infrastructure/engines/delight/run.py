"""StableDelight + Marigold Normals engine:
- `delight` (Stable-X/yoso-delight-v0-4-base): frequency-separated removal of baked studio highlights and cast shadows
  from character views and portrait, preserving native 2048px skin pores, freckles, alpha channel, and mean skin colour.
- `normal` (prs-eth/marigold-normals-v1-1): deterministic camera-space surface normal estimation from the high-res portrait
  so grow_paint projects real eyelid creases, nostrils, philtrum, lip contours, brow ridges, and facial micro-relief into UV tangent space.
"""
import os
import time

import numpy as np
from PIL import Image

from engine_job import IN, OUT, hf_cache, hf_dir, log, main, result, say

REPO = 'Stable-X/yoso-delight-v0-4-base'
MODEL_FILES = (
    'model_index.json',
    'controlnet/config.json',
    'controlnet/controlnetvae.py',
    'controlnet/diffusion_pytorch_model.fp16.safetensors',
    'scheduler/scheduler_config.json',
    'text_encoder/config.json',
    'text_encoder/model.fp16.safetensors',
    'tokenizer/merges.txt',
    'tokenizer/special_tokens_map.json',
    'tokenizer/tokenizer_config.json',
    'tokenizer/vocab.json',
    'unet/config.json',
    'unet/diffusion_pytorch_model.fp16.safetensors',
    'vae/config.json',
    'vae/diffusion_pytorch_model.fp16.safetensors',
)

NORMAL_REPO = 'prs-eth/marigold-normals-v1-1'
NORMAL_FILES = (
    'model_index.json',
    'scheduler/scheduler_config.json',
    'text_encoder/config.json',
    'text_encoder/model.fp16.safetensors',
    'tokenizer/merges.txt',
    'tokenizer/special_tokens_map.json',
    'tokenizer/tokenizer_config.json',
    'tokenizer/vocab.json',
    'unet/config.json',
    'unet/diffusion_pytorch_model.fp16.safetensors',
    'vae/config.json',
    'vae/diffusion_pytorch_model.fp16.safetensors',
)


def _model_folder(repo: str = REPO, files: tuple[str, ...] = MODEL_FILES, root: str = '/tmp/delight-model') -> str:
    """Assemble a clean diffusers folder of symlinks from Weightroom's read-only view.
    Weightroom stores top-level model_index.json as a directory `model_index.json/model_index.json`."""
    src_root = hf_dir(repo)
    for rel in files:
        target = os.path.join(root, rel)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        if not os.path.lexists(target):
            source = os.path.join(src_root, rel)
            if os.path.isdir(source):
                source = os.path.join(source, os.path.basename(rel))
            if not os.path.isfile(source):
                raise FileNotFoundError(f'Missing model weight file: {rel} (expected at {source})')
            os.symlink(source, target)
    return root


def _match_colour_mean(src_rgb: np.ndarray, delit_rgb: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """Keep the subject's global mean colour anchored to the original view so delighting removes highlights/shadows
    without shifting overall skin tone or white balance across the 10 views."""
    s = src_rgb.astype(np.float32) / 255.0
    d = delit_rgb.astype(np.float32) / 255.0
    use = (mask > 0.5) if mask is not None and (mask > 0.5).any() else np.ones(s.shape[:2], bool)
    s_mean = np.maximum(s[use].mean(axis=0), 1e-4)
    d_mean = np.maximum(d[use].mean(axis=0), 1e-4)
    gain = np.clip(s_mean / d_mean, 0.78, 1.28)
    return np.clip(d * gain[None, None, :] * 255.0, 0, 255).astype(np.uint8)


def delight(a):
    started = time.time()
    files = list(a.get('files') or [])
    if not files:
        files = sorted(f for f in os.listdir(IN) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')))
    if not files:
        return result({'ok': False, 'error': 'No input pictures to delight.'})
    strength = float(a.get('strength', 0.65))
    resolution = int(a.get('resolution', 1024))
    strength = max(0.0, min(1.0, strength))

    hf_cache()
    import torch
    from stabledelight.system.pipeline_yoso_delight import YosoDelightPipeline

    say('Loading StableDelight (yoso-delight-v0-4-base)', 0, len(files))
    model_dir = _model_folder(REPO, MODEL_FILES, '/tmp/delight-model')
    pipe = YosoDelightPipeline.from_pretrained(
        model_dir, trust_remote_code=True, safety_checker=None, variant='fp16',
        torch_dtype=torch.float16, t_start=0, local_files_only=True,
    ).to('cuda')
    pipe.set_progress_bar_config(disable=True)
    torch.cuda.reset_peak_memory_stats()

    written = {}
    for idx, name in enumerate(files):
        say(f'Delighting {name}', idx, len(files))
        src_path = os.path.join(IN, name)
        if not os.path.isfile(src_path):
            return result({'ok': False, 'error': f'Missing input picture {name}.'})
        im = Image.open(src_path)
        has_alpha = im.mode in ('RGBA', 'LA') or (im.mode == 'P' and 'transparency' in im.info)
        orig_size = im.size
        alpha = np.asarray(im.convert('RGBA'))[..., 3] if has_alpha else None
        rgb_im = im.convert('RGB')
        # Composite transparent background onto neutral mid-grey before diffusion so cutout borders do not halo
        if alpha is not None:
            src_arr = np.asarray(rgb_im, np.float32)
            a_f = (alpha.astype(np.float32) / 255.0)[..., None]
            comp = np.clip(src_arr * a_f + 128.0 * (1.0 - a_f), 0, 255).astype(np.uint8)
            in_im = Image.fromarray(comp)
        else:
            src_arr = np.asarray(rgb_im, np.float32)
            in_im = rgb_im

        with torch.inference_mode():
            out = pipe(in_im, processing_resolution=resolution)
        pred = ((out.prediction.clip(-1, 1) + 1.0) * 0.5 * 255.0)[0].astype(np.uint8)
        pred_im = Image.fromarray(pred).resize(orig_size, Image.Resampling.LANCZOS)
        pred_arr = _match_colour_mean(src_arr.astype(np.uint8), np.asarray(pred_im), None if alpha is None else alpha / 255.0).astype(np.float32)
        # Frequency-separated delight: take StableDelight's low/mid-frequency diffuse illumination removal while preserving
        # 100% of native 2048px high-frequency skin pores, freckles, lashes, and eye detail from the source image
        from scipy.ndimage import gaussian_filter
        hf_sigma = max(1.5, min(orig_size) / 512.0)
        src_low = gaussian_filter(src_arr, sigma=(hf_sigma, hf_sigma, 0.0))
        pred_low = gaussian_filter(pred_arr, sigma=(hf_sigma, hf_sigma, 0.0))
        detail = src_arr - src_low
        delit_sharp = np.clip(pred_low + detail, 0.0, 255.0)
        blended = np.clip((1.0 - strength) * src_arr + strength * delit_sharp, 0, 255).astype(np.uint8)
        out_path = os.path.join(OUT, name)
        os.makedirs(os.path.dirname(out_path) or OUT, exist_ok=True)
        if alpha is not None:
            Image.fromarray(np.concatenate([blended, alpha[..., None]], axis=-1), mode='RGBA').save(out_path)
        else:
            Image.fromarray(blended, mode='RGB').save(out_path)
        written[name] = name
        log(f'Delit {name} ({orig_size[0]}×{orig_size[1]}, strength {strength:.2f})')

    peak_gb = torch.cuda.max_memory_allocated() / (2 ** 30)
    say('Done', len(files), len(files))
    result({
        'files': written,
        'metrics': {
            'pictures': len(files),
            'strength': round(strength, 2),
            'resolution': resolution,
            'vramPeakGB': round(peak_gb, 2),
            'runSeconds': round(time.time() - started, 1),
        },
    })


def normal(a):
    """Estimate high-resolution camera-space surface normals (+X right, +Y up, +Z toward camera) with Marigold Normals v1.1."""
    started = time.time()
    files = list(a.get('files') or ['portrait.png'])
    resolution = int(a.get('resolution', 1024))
    steps = int(a.get('steps', 4))
    ensemble = int(a.get('ensemble', 2))

    hf_cache()
    import torch
    from diffusers import MarigoldNormalsPipeline

    say('Loading Marigold Normals v1.1', 0, len(files))
    model_dir = _model_folder(NORMAL_REPO, NORMAL_FILES, '/tmp/normals-model')
    pipe = MarigoldNormalsPipeline.from_pretrained(
        model_dir, variant='fp16', torch_dtype=torch.float16, local_files_only=True,
    ).to('cuda')
    pipe.set_progress_bar_config(disable=True)
    torch.cuda.reset_peak_memory_stats()

    written = {}
    for idx, name in enumerate(files):
        say(f'Estimating normals for {name}', idx, len(files))
        src_path = os.path.join(IN, name)
        if not os.path.isfile(src_path):
            return result({'ok': False, 'error': f'Missing input picture {name}.'})
        im = Image.open(src_path)
        orig_size = im.size
        has_alpha = im.mode in ('RGBA', 'LA') or (im.mode == 'P' and 'transparency' in im.info)
        if has_alpha:
            rgba = np.asarray(im.convert('RGBA'), np.float32)
            a_f = (rgba[..., 3:4] / 255.0)
            comp = np.clip(rgba[..., :3] * a_f + 128.0 * (1.0 - a_f), 0, 255).astype(np.uint8)
            in_im = Image.fromarray(comp)
        else:
            in_im = im.convert('RGB')

        gen = torch.Generator(device='cuda').manual_seed(17)
        with torch.inference_mode():
            out = pipe(in_im, num_inference_steps=steps, ensemble_size=ensemble,
                       processing_resolution=resolution, match_input_resolution=False, generator=gen)
        # out.prediction is (1, H, W, 3) float in [-1, 1], OpenGL camera-space (+X right, +Y up, +Z toward camera)
        n = np.asarray(out.prediction[0], np.float32)
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
        n_u8 = np.clip(np.rint((n * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
        n_im = Image.fromarray(n_u8, mode='RGB').resize(orig_size, Image.Resampling.LANCZOS)
        stem, _ = os.path.splitext(name)
        out_name = f'{stem}.normal.png'
        out_path = os.path.join(OUT, out_name)
        os.makedirs(os.path.dirname(out_path) or OUT, exist_ok=True)
        n_im.save(out_path)
        written[out_name] = out_name
        log(f'Normals for {name} -> {out_name} ({orig_size[0]}×{orig_size[1]}, steps={steps}, ensemble={ensemble})')

    peak_gb = torch.cuda.max_memory_allocated() / (2 ** 30)
    say('Done', len(files), len(files))
    result({
        'files': written,
        'metrics': {
            'pictures': len(files),
            'resolution': resolution,
            'steps': steps,
            'ensemble': ensemble,
            'vramPeakGB': round(peak_gb, 2),
            'runSeconds': round(time.time() - started, 1),
        },
    })


if __name__ == '__main__':
    main({'delight': delight, 'normal': normal})
