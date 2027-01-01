import gc
import logging
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

import comfy.model_management as model_management
from comfy.utils import ProgressBar

from .conditioning import encode_multiview_prompts


LOGGER = logging.getLogger(__name__)
MODELS_ROOT = Path("/models")
UPSTREAM_ROOT = Path("/opt/corradapter/image-conditioned/static/MVAdapter")
VIEW_ANGLES = (0, 90, 180, 270)
# Upstream subtracts 90 degrees before constructing its Z-up cameras. At 90,
# the camera is on +X and the subject's forward direction (-Y) projects left.


def _model_path(value, folder, directory, relative_to_folder=False):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{folder} model path must be a nonempty relative string.")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Model paths must be relative to /models without '..'.")
    root = (MODELS_ROOT / folder).resolve()
    target = ((root if relative_to_folder else MODELS_ROOT) / relative).resolve()
    if not target.is_relative_to(root) or target == root:
        raise ValueError(f"Model path must be inside /models/{folder}.")
    if not (target.is_dir() if directory else target.is_file()):
        raise FileNotFoundError(f"Required local model is missing: {target}")
    if not directory and target.suffix != ".safetensors":
        raise ValueError(f"The {folder} model must be a local .safetensors file.")
    return target


def _image_batch(value, count, name):
    if not isinstance(value, torch.Tensor) or value.ndim != 4:
        raise ValueError(f"{name} must be a ComfyUI IMAGE tensor [batch,height,width,channels].")
    if value.shape[0] != count or value.shape[-1] not in (3, 4):
        raise ValueError(f"{name} requires {count} image(s) with RGB or RGBA channels.")
    if min(value.shape[1:3]) < 1 or not torch.isfinite(value).all().item():
        raise ValueError(f"{name} must contain nonempty images with finite pixels.")
    return value.detach().to(device="cpu", dtype=torch.float32).clamp(0, 1)


def _pil_image(tensor):
    return Image.fromarray((tensor.numpy() * 255).round().astype(np.uint8))


def _prepare_reference(reference, mask, width, height):
    image = _pil_image(_image_batch(reference, 1, "reference")[0]).convert("RGBA")
    if mask is not None:
        if not isinstance(mask, torch.Tensor) or mask.ndim not in (2, 3):
            raise ValueError("reference_mask must be a MASK tensor with foreground equal to 1.")
        if mask.ndim == 3:
            if mask.shape[0] != 1:
                raise ValueError("reference_mask requires one foreground mask.")
            mask = mask[0]
        if tuple(mask.shape) != (image.height, image.width) or not torch.isfinite(mask).all().item():
            raise ValueError("reference_mask must match reference dimensions and contain finite pixels.")
        mask = mask.detach().to(device="cpu", dtype=torch.float32).clamp(0, 1)
        image.putalpha(Image.fromarray((mask.numpy() * 255).round().astype(np.uint8)))
    alpha = np.asarray(image.getchannel("A"))
    ys, xs = np.nonzero(alpha > 2)
    if len(xs) == 0:
        raise ValueError("reference_mask contains no foreground subject.")
    image = image.crop((max(int(xs.min()) - 1, 0), max(int(ys.min()) - 1, 0),
                        min(int(xs.max()) + 2, image.width), min(int(ys.max()) + 2, image.height)))
    image = ImageOps.contain(image, (int(width * 0.9), int(height * 0.9)), Image.Resampling.LANCZOS)
    background = Image.new("RGBA", (width, height), (128, 128, 128, 255))
    background.alpha_composite(image, ((width - image.width) // 2, (height - image.height) // 2))
    return background.convert("RGB")


def _camera_condition(size, device):
    # Orthographic Pluecker embeddings are spatially constant [-position, position]
    # for these normalized orbit cameras. This avoids importing upstream mesh
    # rendering/texture modules, which require unrelated CUDA extensions.
    angles = torch.tensor(VIEW_ANGLES, device=device, dtype=torch.float32)
    radians = (angles - 90) * math.pi / 180
    position = torch.stack((radians.cos(), radians.sin(), torch.zeros_like(radians)), dim=1)
    position = torch.nn.functional.normalize(position, dim=1)
    plucker = torch.cat((-position, position), dim=1)
    return ((plucker[:, :, None, None].expand(-1, -1, size, size) + 1) / 2).clamp(0, 1)


def _pipeline_types():
    source = UPSTREAM_ROOT.resolve()
    if not (source / "mvadapter/pipelines/pipeline_mvadapter_i2mv_sdxl.py").is_file():
        raise FileNotFoundError(f"Pinned CorrAdapter source is missing: {source}")
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    import mvadapter
    if Path(mvadapter.__file__).resolve().parent != source / "mvadapter":
        raise RuntimeError("Another MV-Adapter package was imported; the pinned CorrAdapter library is required.")
    from mvadapter.pipelines.pipeline_mvadapter_i2mv_sdxl import MVAdapterI2MVSDXLPipeline
    from mvadapter.schedulers.scheduling_shift_snr import ShiftSNRScheduler
    return MVAdapterI2MVSDXLPipeline, ShiftSNRScheduler


class AIStudioMultiView:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "reference": ("IMAGE",),
                "prompt": ("STRING", {"multiline": True}),
                "negative_prompt": ("STRING", {"multiline": True}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 18446744073709551615}),
                "method": (["corradapter", "mvadapter"],),
                "checkpoint": ("STRING", {"default": ""}),
                "base_model": ("STRING", {"default": "diffusers/stable-diffusion-xl-base-1.0"}),
                "adapter": ("STRING", {"default": "mvadapter/mvadapter_i2mv_sdxl.safetensors"}),
                "width": ("INT", {"default": 768, "min": 512, "max": 1536, "step": 64}),
                "height": ("INT", {"default": 768, "min": 512, "max": 1536, "step": 64}),
                "steps": ("INT", {"default": 50, "min": 1, "max": 1000}),
                "cfg": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 20.0}),
                "reference_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0}),
            },
            "optional": {"reference_mask": ("MASK",)},
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("front_left_back_right",)
    FUNCTION = "generate"
    CATEGORY = "AIStudio/Character"

    def generate(self, reference, prompt, negative_prompt, seed, method, checkpoint, base_model,
                 adapter, width, height, steps, cfg, reference_strength, reference_mask=None):
        if method not in ("corradapter", "mvadapter"):
            raise ValueError("method must be corradapter or mvadapter.")
        for name, value, low, high in (("seed", seed, 0, 2**64 - 1),
                                      ("width", width, 512, 1536), ("height", height, 512, 1536),
                                      ("steps", steps, 1, 1000)):
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{name} must be an integer from {low} to {high}.")
        if width != height or width % 64:
            raise ValueError("MV-Adapter requires equal width and height, each a multiple of 64.")
        for name, value, maximum in (("cfg", cfg, 20), ("reference_strength", reference_strength, 2)):
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= maximum:
                raise ValueError(f"{name} must be a finite number from 0 to {maximum}.")
        if not isinstance(prompt, str) or not isinstance(negative_prompt, str):
            raise ValueError("prompt and negative_prompt must be strings.")
        if not isinstance(checkpoint, str):
            raise ValueError("checkpoint must be a string; leave it empty to select the local SDXL base.")
        base_path = _model_path(base_model, "diffusers", True)
        checkpoint_path = (_model_path(checkpoint, "checkpoints", False, relative_to_folder=True)
                           if checkpoint.strip() else None)
        adapter_path = _model_path(adapter, "mvadapter", False)
        reference_image = _prepare_reference(reference, reference_mask, width, height)
        pipeline_class, scheduler_class = _pipeline_types()
        device = model_management.get_torch_device()
        if device.type != "cuda":
            raise RuntimeError("Character multi-view inference requires the selected ComfyUI CUDA GPU.")
        model_management.throw_exception_if_processing_interrupted()
        model_management.unload_all_models()
        model_management.soft_empty_cache()
        pipeline = None
        conditioning = None
        try:
            if checkpoint_path is not None:
                LOGGER.info("Loading configured checkpoint %s with %s for four-view sampling", checkpoint_path, method)
                pipeline = pipeline_class.from_single_file(
                    str(checkpoint_path), config=str(base_path), torch_dtype=torch.float16,
                    local_files_only=True, add_watermarker=False,
                )
            else:
                LOGGER.info("Loading explicit local SDXL base %s with %s for four-view sampling", base_path, method)
                pipeline = pipeline_class.from_pretrained(
                    str(base_path), variant="fp16", torch_dtype=torch.float16,
                    use_safetensors=True, local_files_only=True, add_watermarker=False,
                )
            pipeline.scheduler = scheduler_class.from_scheduler(
                pipeline.scheduler, shift_mode="interpolated", shift_scale=8.0,
            )
            pipeline.init_custom_adapter(num_views=len(VIEW_ANGLES))
            pipeline.load_custom_adapter(
                str(adapter_path.parent), weight_name=adapter_path.name, local_files_only=True,
            )
            local_processors = [processor for processor in pipeline.unet.attn_processors.values()
                                if getattr(processor, "apply_mv_local_static", False)]
            if not local_processors:
                raise RuntimeError("The pinned pipeline has no CorrAdapter correspondence branch.")
            if method == "mvadapter":
                for processor in local_processors:
                    processor.apply_mv_local_static = False
            del local_processors
            pipeline.to(device=device, dtype=torch.float16)
            pipeline.cond_encoder.to(device=device, dtype=torch.float16)
            pipeline.vae.enable_slicing()
            pipeline.set_progress_bar_config(disable=True)
            progress = ProgressBar(steps)

            def on_step_end(pipe, index, timestep, callback_kwargs):
                model_management.throw_exception_if_processing_interrupted()
                progress.update_absolute(index + 1, steps)
                if index == 0 or (index + 1) % 10 == 0 or index + 1 == steps:
                    LOGGER.info("Multi-view sampling: %d/%d steps", index + 1, steps)
                return callback_kwargs

            model_management.throw_exception_if_processing_interrupted()
            with torch.inference_mode():
                conditioning = encode_multiview_prompts(pipeline, prompt, negative_prompt, device)
                LOGGER.info("SDXL prompt conditioning uses %s context chunk(s) without truncation",
                            conditioning["prompt_embeds"].shape[1] // pipeline.tokenizer.model_max_length)
                images = pipeline(
                    width=width, height=height,
                    num_inference_steps=steps, guidance_scale=cfg, num_images_per_prompt=len(VIEW_ANGLES),
                    generator=torch.Generator(device=device).manual_seed(seed),
                    control_image=_camera_condition(width, device), control_conditioning_scale=1.0,
                    reference_image=reference_image, reference_conditioning_scale=reference_strength,
                    cross_attention_kwargs={}, callback_on_step_end=on_step_end,
                    **conditioning,
                ).images
            if len(images) != len(VIEW_ANGLES):
                raise RuntimeError(f"Multi-view pipeline returned {len(images)} images; four were required.")
            views = np.stack([np.asarray(image.convert("RGB"), dtype=np.float32)
                              for image in images]) / 255.0
            if views.shape != (4, height, width, 3) or not np.isfinite(views).all():
                raise RuntimeError("Multi-view pipeline returned invalid image dimensions or pixels.")
            LOGGER.info("Multi-view sampling completed: front, left, back, right")
            return (torch.from_numpy(views),)
        finally:
            conditioning = None
            if pipeline is not None:
                try:
                    pipeline.to("cpu")
                    pipeline.cond_encoder.to("cpu")
                except Exception:
                    LOGGER.warning("Multi-view pipeline could not be moved to CPU during cleanup", exc_info=True)
                pipeline = None
            gc.collect()
            model_management.soft_empty_cache()


class AIStudioCharacterSheet:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"reference": ("IMAGE",), "views": ("IMAGE",)}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "make_sheet"
    CATEGORY = "AIStudio/Character"

    def make_sheet(self, reference, views):
        reference = _image_batch(reference, 1, "reference")
        views = _image_batch(views, 4, "views")
        width, height = int(views.shape[2]), int(views.shape[1])
        label_height = 40
        sheet = Image.new("RGB", (width * 5, height + label_height), (224, 224, 224))
        try:
            font = ImageFont.load_default(size=24)
        except TypeError:
            font = ImageFont.load_default()
        draw = ImageDraw.Draw(sheet)
        for index, (label, tensor) in enumerate(zip(("Reference", "Front", "Left", "Back", "Right"),
                                                   [reference[0], *views])):
            panel = ImageOps.contain(_pil_image(tensor).convert("RGB"), (width, height), Image.Resampling.LANCZOS)
            sheet.paste(panel, (index * width + (width - panel.width) // 2,
                               label_height + (height - panel.height) // 2))
            draw.text((index * width + 12, 8), label, fill=(24, 24, 24), font=font)
        return (torch.from_numpy(np.asarray(sheet, dtype=np.float32)[None] / 255.0),)
