import gc
import json
import os
import time

from ..merging import build, engine
from ..merging.cache import CACHE, Entry
from ..merging.recipe import COMPONENTS, parse_recipe

SUBFOLDER = "aistudio-merge"
CLIP_INPUT = {"model": "model", "text_encoder": "clip", "vae": "vae"}


def _progress(total):
    import comfy.utils

    bar = comfy.utils.ProgressBar(max(total, 1))
    state = {"offset": 0}

    def report(done, _total):
        bar.update_absolute(state["offset"] + done)

    return report, state


def _layout_sizes(recipe, names):
    return {name: len(engine.component_layout(recipe, name)) for name in names}


def _collect(recipe, name, device, stats, report, prefix=""):
    sd = {}
    for key, tensor in engine.stream_component(recipe, name, device=device, progress=report, stats=stats, free=False):
        sd[prefix + key] = tensor
    return sd


def _realize(recipe):
    """Merges the recipe's components and builds the ComfyUI objects; returns (Entry, report dict)."""
    started = time.time()
    stats = engine.MergeStats()
    device = engine.pick_device(recipe.device)
    names = [name for name in COMPONENTS if recipe.components[name].mode != "engine"]
    sizes = _layout_sizes(recipe, names)
    report, state = _progress(sum(sizes.values()))
    engine.free_for_merge(device)
    entry = Entry(recipe.key, recipe.tag, recipe.label, recipe.kind, recipe.arch, 0, components=names)
    preview = recipe.preview if recipe.kind == "model" else None
    previewed = 0
    size = 0
    if recipe.layout == "checkpoint":
        sd = {}
        prefixes = []
        for name in names:
            prefix = recipe.components[name].prefix
            prefixes.append(prefix)
            sd.update(_collect(recipe, name, device, stats, report, prefix))
            state["offset"] += sizes[name]
        for key, tensor in engine.stream_extras(recipe, prefixes):
            sd[key] = tensor
        if preview:
            previewed = build.quantize_preview(sd, preview, device=device, key_prefix=recipe.components["model"].prefix, stats=stats)
        size = build.state_bytes(sd)
        entry.model, entry.clip, entry.vae = build.build_checkpoint(sd)
    else:
        for name in names:
            sd = _collect(recipe, name, device, stats, report)
            state["offset"] += sizes[name]
            if name == "model":
                if preview:
                    previewed = build.quantize_preview(sd, preview, device=device, stats=stats)
                size += build.state_bytes(sd)
                entry.model = build.build_model(sd)
            elif name == "text_encoder":
                size += build.state_bytes(sd)
                entry.clip = build.build_text_encoder(sd, recipe.clip_type)
            else:
                size += build.state_bytes(sd)
                entry.vae = build.build_vae(sd)
            del sd
    entry.bytes = size
    entry.preview = "int8" if previewed else "full"
    gc.collect()
    result = {
        "key": recipe.key, "tag": recipe.tag, "label": recipe.label, "kind": recipe.kind, "arch": recipe.arch,
        "seconds": round(time.time() - started, 2), "bytes": size, "tensors": stats.tensors, "merged": stats.merged, "copied": stats.copied,
        "warnings": stats.finish(), "dequantized": stats.dequantized_list(), "preview": entry.preview, "kept": False, "device": str(device),
    }
    return entry, result


def _store(entry, result):
    result["kept"] = CACHE.put(entry)
    CACHE.add_report(entry.key, result)
    return result


def _merged_lora(recipe, model, clip):
    from ..merging.loras import merged_lora_patches

    started = time.time()
    device = engine.pick_device(recipe.device)
    merged = merged_lora_patches(recipe, model, clip, device=device)
    entry = Entry(recipe.key, recipe.tag, recipe.label, recipe.kind, recipe.arch, int(getattr(merged, "nbytes", 0) or 0), lora=merged, components=["lora"])
    result = {
        "key": recipe.key, "tag": recipe.tag, "label": recipe.label, "kind": recipe.kind, "arch": recipe.arch,
        "seconds": round(time.time() - started, 2), "bytes": entry.bytes, "tensors": int(getattr(merged, "count", 0) or 0),
        "merged": int(getattr(merged, "count", 0) or 0), "copied": 0, "warnings": list(getattr(merged, "warnings", []) or []),
        "dequantized": [], "preview": "full", "kept": False, "device": str(device),
    }
    return entry, result


class AIStudioMerge:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"recipe": ("STRING", {"multiline": True, "default": ""})},
            "optional": {
                "model": ("MODEL", {"lazy": True}),
                "clip": ("CLIP", {"lazy": True}),
                "vae": ("VAE", {"lazy": True}),
            },
        }

    RETURN_TYPES = ("MODEL", "CLIP", "VAE")
    RETURN_NAMES = ("model", "clip", "vae")
    FUNCTION = "merge"
    CATEGORY = "AIStudio/merge"

    @classmethod
    def IS_CHANGED(cls, recipe, **kwargs):
        try:
            return parse_recipe(recipe).key
        except ValueError:
            return float("nan")

    def check_lazy_status(self, recipe, **inputs):
        # an input the workflow links but has not evaluated yet arrives as None; an unlinked one is absent and is never requested
        parsed = parse_recipe(recipe)
        return [name for name in parsed.engine_inputs() if name in inputs and inputs[name] is None]

    def merge(self, recipe, model=None, clip=None, vae=None):
        parsed = parse_recipe(recipe)
        if parsed.kind == "lora":
            return self._merge_lora(parsed, model, clip, vae)
        entry = CACHE.get(parsed.key)
        if entry is None:
            entry, result = _realize(parsed)
            _store(entry, result)
        out_model = entry.model if entry.model is not None else model
        out_clip = entry.clip if entry.clip is not None else clip
        out_vae = entry.vae if entry.vae is not None else vae
        # an engine component the workflow does not load stays None: the merge-only workflow (model-merge) builds and reports
        # the merged components alone, and a render workflow always links its loaders
        if parsed.loras:
            from ..merging.loras import apply_loras

            # LoRA bakes are patches on a clone, applied on every use: cheap, and correct for engine components too
            out_model, out_clip = apply_loras(out_model, out_clip, parsed.loras)
        return (out_model, out_clip, out_vae)

    def _merge_lora(self, parsed, model, clip, vae):
        from ..merging.loras import apply_merged_lora

        if model is None:
            raise ValueError("A LoRA merge needs the engine's model.")
        entry = CACHE.get(parsed.key)
        if entry is None:
            entry, result = _merged_lora(parsed, model, clip)
            _store(entry, result)
        out_model, out_clip = apply_merged_lora(model, clip, entry.lora)
        return (out_model, out_clip, vae)


class AIStudioMergeReport:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"recipe": ("STRING", {"multiline": True, "default": ""})},
            # the inputs only order this node after AIStudioMerge
            "optional": {"model": ("MODEL",), "clip": ("CLIP",), "vae": ("VAE",)},
        }

    RETURN_TYPES = ()
    FUNCTION = "report"
    OUTPUT_NODE = True
    CATEGORY = "AIStudio/merge"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def report(self, recipe, model=None, clip=None, vae=None):
        import folder_paths

        parsed = parse_recipe(recipe)
        result = CACHE.report(parsed.key) or {
            "key": parsed.key, "tag": parsed.tag, "label": parsed.label, "kind": parsed.kind, "arch": parsed.arch, "seconds": 0, "bytes": 0,
            "tensors": 0, "merged": 0, "copied": 0, "warnings": ["No merge report was recorded for this recipe."], "dequantized": [],
            "preview": "full", "kept": CACHE.get(parsed.key) is not None, "device": "",
        }
        directory = os.path.join(folder_paths.get_temp_directory(), SUBFOLDER)
        os.makedirs(directory, exist_ok=True)
        name = f"{parsed.key}.json"
        with open(os.path.join(directory, name), "w", encoding="utf-8") as handle:
            json.dump(result, handle)
        return {"ui": {"files": [{"filename": name, "subfolder": SUBFOLDER, "type": "temp"}]}}
