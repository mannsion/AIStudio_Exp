"""Saving a merge into the Weightroom inbox: weights at full precision, an extracted LoRA, a merged LoRA and preview pictures.

Split-layout parts are re-merged by streaming (`stream_component`) straight into a safetensors file, so a save never holds the
whole model in RAM. A checkpoint-layout merge (SDXL) is saved from the ComfyUI objects the way `comfy.sd.save_checkpoint` does,
with the text encoders' weights made real first (`save_checkpoint` below says why).
Nothing is overwritten: when a file of the stem exists the stem gets `-2`, `-3`, ...; files appear only when complete.
"""

import json
import os
import re
from datetime import datetime, timezone

import torch

from .loras import MODEL_PREFIX, extract_lora, merged_lora_patches, resolve_device
from .writer import write_safetensors

DEFAULT_ROOT = "/output/merge"
NAME = re.compile(r"[^A-Za-z0-9._-]+")
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
SUFFIXES = {
    "model": ".safetensors",
    "text_encoder": "-text-encoder.safetensors",
    "vae": "-vae.safetensors",
    "lora": "-lora.safetensors",
}
MAX_STEM = 120


def merge_root():
    return os.environ.get("AISTUDIO_MERGE_ROOT") or DEFAULT_ROOT


def safe_stem(text, fallback="merge"):
    """A file stem of [A-Za-z0-9._-] only."""
    # runs of dots are path-like (".."), runs of dashes are noise: both fold away
    stem = re.sub(r"-{2,}", "-", re.sub(r"\.{2,}", "", NAME.sub("-", str(text or "")))).strip("-.")[:MAX_STEM].strip("-.")
    return stem or fallback


def unique_stem(root, stem, suffixes=tuple(SUFFIXES.values()), previews=0):
    """`stem`, or `stem-2`, `stem-3`, ... so that none of the files the save will write exists yet."""
    candidate, index = stem, 1
    while True:
        names = [f"{candidate}{s}" for s in suffixes] + [f"{candidate}-preview-{n}.png" for n in range(1, previews + 1)]
        if not any(os.path.exists(os.path.join(root, name)) for name in names):
            return candidate
        index += 1
        candidate = f"{stem}-{index}"


def torch_dtype(recipe):
    value = getattr(recipe, "dtype", "bf16")
    if isinstance(value, torch.dtype):
        return value
    return DTYPES.get(str(value), torch.bfloat16)


def file_metadata(recipe, stem, metadata):
    """Safetensors metadata of every weights file (all values strings)."""
    meta = metadata if isinstance(metadata, dict) else {}
    return {
        "format": "pt",
        "modelspec.title": str(meta.get("title") or getattr(recipe, "label", None) or stem),
        "modelspec.architecture": str(getattr(recipe, "arch", "") or ""),
        "modelspec.date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "aistudio.merge": json.dumps(meta, sort_keys=True, separators=(",", ":")),
        "aistudio.recipe_key": str(recipe.key),
    }


def _component(recipe, name):
    components = recipe.components
    return components.get(name) if isinstance(components, dict) else getattr(components, name, None)


def _mode(recipe, name):
    spec = _component(recipe, name)
    return getattr(spec, "mode", "engine") if spec is not None else "engine"


def _cast(stream, dtype):
    """The stream on the CPU at `dtype` (integer tensors keep theirs)."""
    for key, tensor in stream:
        yield key, tensor.to(dtype=dtype, device="cpu") if tensor.is_floating_point() else tensor.to("cpu")


def _baked(stream, patches, device, dtype):
    """Bake ComfyUI patches (the model's LoRA bakes) into the streamed weights, per key, in float32."""
    import comfy.lora

    for key, tensor in stream:
        internal = MODEL_PREFIX + key
        entry = patches.get(internal)
        if entry and tensor.is_floating_point():
            weight = tensor.to(device=device, dtype=torch.float32, copy=True)
            weight = comfy.lora.calculate_weight(entry, weight, internal)
            tensor = weight.to(dtype)
        yield key, tensor.to(dtype=dtype, device="cpu") if tensor.is_floating_point() else tensor.to("cpu")


def _anchor_name(recipe, requested):
    if requested:
        return requested
    spec = _component(recipe, "model")
    base = getattr(spec, "base", None) or getattr(spec, "anchor", None)
    if not base:
        raise ValueError("The model has no base to extract a LoRA against.")
    return base


def _base_stream(recipe, base, device):
    """The base source's tensors in the model component's key order (what `extract_lora` zips against)."""
    from .engine import component_layout, open_source

    source = open_source(recipe, base, recipe.components["model"])
    try:
        for key, _ in component_layout(recipe, "model"):
            yield key, source.read(key, device)
    finally:
        source.close()


def _stepper(bar):
    """`stream_component`'s progress(done, total) over one shared ProgressBar: parts follow each other."""
    state = {"offset": 0, "last": 0}

    def step(done, total):
        state["last"] = done
        bar.update_absolute(state["offset"] + done)

    def next_part():
        state["offset"] += state["last"]
        state["last"] = 0

    step.next_part = next_part
    return step


def _write_png(path, image):
    import numpy as np
    from PIL import Image

    array = np.clip(255.0 * image.cpu().numpy(), 0, 255).astype(np.uint8)
    part = path + ".part"
    try:
        Image.fromarray(array).save(part, format="PNG")
        os.replace(part, path)
    except BaseException:
        if os.path.exists(part):
            os.remove(part)
        raise


def _layout_of(state):
    return [(key, tuple(t.shape), t.dtype) for key, t in state.items()]


def save_parts(recipe, parts, stem, metadata, model, clip, vae, previews, progress):
    """Write the requested parts of a merge into the merge root and return their descriptors.

    `parts` is {"model": bool, "text_encoder": bool, "vae": bool, "lora": None | {"rank": int, "base": "A"}}. Each
    descriptor is {"filename", "subfolder", "type": "output", "size", "part"}.
    """
    root = merge_root()
    os.makedirs(root, exist_ok=True)
    subfolder = os.path.basename(root.rstrip("/\\")) or "merge"
    parts = parts or {}
    checkpoint = getattr(recipe, "layout", "split") == "checkpoint"
    lora_part = parts.get("lora")
    count = 0 if previews is None else int(previews.shape[0])
    stem = unique_stem(root, safe_stem(stem), previews=count)
    meta = file_metadata(recipe, stem, metadata)
    device = resolve_device(getattr(recipe, "device", "auto"))
    dtype = torch_dtype(recipe)
    work = []

    # Check everything that can fail before the first byte is written.
    if recipe.kind == "lora":
        if parts.get("model") or parts.get("text_encoder") or parts.get("vae"):
            raise ValueError("A LoRA merge has only a LoRA part to save.")
        if not lora_part:
            raise ValueError("Nothing to save: the LoRA part is not requested.")
        if model is None and clip is None:
            raise ValueError("Saving a merged LoRA needs the model and clip it was merged on.")
        work.append("lora")
    else:
        if parts.get("model"):
            if checkpoint and (model is None):
                raise ValueError("Saving a checkpoint needs the merged model.")
            if not checkpoint and _mode(recipe, "model") == "engine":
                raise ValueError("The model comes from the engine's own loader; there is nothing merged to save.")
            work.append("model")
        for name in ("text_encoder", "vae"):
            if not parts.get(name):
                continue
            if checkpoint:
                continue  # inside the checkpoint file
            if _mode(recipe, name) == "engine":
                raise ValueError(f"The {name.replace('_', ' ')} comes from the engine's own loader; there is nothing merged to save.")
            work.append(name)
        if lora_part:
            if checkpoint or _mode(recipe, "model") != "merge":
                raise ValueError("A LoRA can be extracted only from a merged model of a split-layout recipe.")
            work.append("lora")
        if recipe.loras and "model" in work and not checkpoint and getattr(model, "patches", None) is None:
            raise ValueError("The recipe bakes LoRAs; saving the model needs the merged model object that carries them.")
    if not work and count == 0:
        raise ValueError("Nothing to save.")

    stream_progress = None
    if progress is not None and hasattr(progress, "update_absolute"):
        from .engine import component_layout

        total = sum(len(component_layout(recipe, name)) for name in work if name not in ("lora",) and not (checkpoint and name == "model"))
        if "lora" in work and recipe.kind != "lora":
            total += len(component_layout(recipe, "model"))
        progress.total = max(1, total)
        stream_progress = _stepper(progress)

    files = []

    def describe(path, part):
        files.append({"filename": os.path.basename(path), "subfolder": subfolder, "type": "output", "size": os.path.getsize(path), "part": part})

    for name in work:
        path = os.path.join(root, f"{stem}{SUFFIXES[name]}")
        if name == "lora" and recipe.kind == "lora":
            merged = merged_lora_patches(recipe, model, clip, device=device, progress=progress)
            state = merged.state_dict()
            write_safetensors(path, _layout_of(state), iter(state.items()), meta)
        elif name == "lora":
            tensors = _baked_or_plain(recipe, model, device, dtype, stream_progress)
            base = _anchor_name(recipe, lora_part.get("base") if isinstance(lora_part, dict) else None)
            rank = int((lora_part.get("rank") if isinstance(lora_part, dict) else None) or 64)
            # The layout depends on which layers changed, so the (small) LoRA is collected, then written.
            state = dict(extract_lora(tensors, _base_stream(recipe, base, device), rank, device))
            if not state:
                raise ValueError("The merged model equals its base; there is nothing to extract.")
            write_safetensors(path, _layout_of(state), iter(state.items()), meta)
        elif name == "model" and checkpoint:
            part = path + ".part"
            try:
                save_checkpoint(part, model, clip, vae, meta)
                os.replace(part, path)
            except BaseException:
                if os.path.exists(part):
                    os.remove(part)
                raise
        else:
            from .engine import component_layout_dtypes

            layout = [(key, tuple(shape), kind) for key, shape, kind in component_layout_dtypes(recipe, name)]
            stream = _baked_or_plain(recipe, model, device, dtype, stream_progress) if name == "model" else _plain(recipe, name, device, dtype, stream_progress)
            write_safetensors(path, layout, stream, meta)
        describe(path, name)
        if stream_progress is not None:
            stream_progress.next_part()

    for index in range(count):
        path = os.path.join(root, f"{stem}-preview-{index + 1}.png")
        _write_png(path, previews[index])
        describe(path, "preview")
    return files


def real_tensor(tensor):
    """A weight as a plain tensor: one that casts itself on demand (its `device` is no torch.device) is cast now, to the CPU."""
    return tensor if isinstance(getattr(tensor, "device", None), torch.device) else tensor.to("cpu")


def save_checkpoint(path, model, clip, vae, metadata, load=None, write=None):
    """One checkpoint file from the merged model, its text encoders and its VAE, as `comfy.sd.save_checkpoint` writes it.

    With dynamic VRAM (ComfyUI's default) a model hands out weights that cast themselves while the file is written; their
    `device` is a placeholder named FakeDevice, not a torch.device. That is fine for the diffusion model, whose keys are only
    renamed. SDXL's and SD 2's text-encoder conversion joins tensors with `torch.empty(..., device=first.device)`, which fails
    on the placeholder ("empty(): argument 'device' must be torch.device, not FakeDevice") in `comfy.sd.save_checkpoint` itself.
    So the text encoders' weights are cast here, once the models are loaded and before the model lays the file out.
    `load` and `write` stand in for ComfyUI's `load_models_gpu` and `save_torch_file` in tests.
    """
    if load is None or write is None:
        import comfy.model_management
        import comfy.utils

        load = load or comfy.model_management.load_models_gpu
        write = write or comfy.utils.save_torch_file
    models = [model]
    clip_state = None
    if clip is not None:
        models.append(clip.load_model())
        clip_state = clip.state_dict_for_saving()
    vae_state = vae.get_sd() if vae is not None else None
    load(models)
    if clip_state is not None:
        clip_state = {key: real_tensor(tensor) for key, tensor in clip_state.items()}
    state = model.state_dict_for_saving(clip_state, vae_state, None)
    for key in state:
        tensor = state[key]
        if not tensor.is_contiguous():
            state[key] = tensor.contiguous()
    write(state, path, metadata=metadata)


def _plain(recipe, name, device, dtype, progress):
    from .engine import stream_component

    return _cast(stream_component(recipe, name, device=device, progress=progress), dtype)  # progress(done, total)


def _baked_or_plain(recipe, model, device, dtype, progress):
    """The model component streamed at full dtype, with the recipe's LoRA bakes applied key by key."""
    from .engine import stream_component

    stream = stream_component(recipe, "model", device=device, progress=progress)
    patches = getattr(model, "patches", None) if recipe.loras else None
    if patches:
        return _baked(stream, patches, device, dtype)
    return _cast(stream, dtype)
