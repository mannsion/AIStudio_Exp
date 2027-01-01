"""LoRAs in a merge: bake them into a model as ComfyUI patches, merge several into one, and extract one from a difference.

Baking and merging read LoRAs with ComfyUI's own loader (`comfy.lora.load_lora` over the key maps of `model_lora_keys_unet` and
`model_lora_keys_clip`), so every format ComfyUI loads works: LoRA, LoHa, LoKr, OFT and plain diffs. A merged LoRA is rebuilt
from each target's full delta by SVD, so the formats mix freely. Extraction streams: one tensor of the merged model and its base
at a time, SVD per layer.
"""

import zlib
from dataclasses import dataclass, field

import torch

MODEL_PREFIX = "diffusion_model."
CLIP_PREFIX = "text_encoders."
DEFAULT_RANK = 64


def resolve_device(name):
    """The torch device a recipe's `device` names ('auto' = ComfyUI's own)."""
    if name is None or name == "auto":
        import comfy.model_management

        return comfy.model_management.get_torch_device()
    if isinstance(name, torch.device):
        return name
    return torch.device("cuda" if name == "cuda" else str(name))


def tick(progress, amount=1):
    """Advance a `comfy.utils.ProgressBar` (or anything with `update`) when there is one."""
    if progress is None:
        return
    update = getattr(progress, "update", None)
    if update is not None:
        update(amount)
    elif callable(progress):
        progress(amount)


def _alpha(rules, key):
    """The rule value for a key (a Rules object, or nothing = 1.0)."""
    if rules is None:
        return 1.0
    alpha_for = getattr(rules, "alpha_for", None)
    return float(alpha_for(key)) if alpha_for else 1.0


def _seed_for(base_seed, key):
    return (int(base_seed or 0) + zlib.crc32(key.encode("utf-8"))) & 0xFFFFFFFF


# ---------- factor math (pure torch) ----------

def factorize(delta, rank, device=None):
    """SVD of a delta into (up, down) with up @ down ~ delta.reshape(out, -1), float32 on `device`, singular values split evenly.

    Exact SVD for small matrices or high ranks, randomized (`torch.svd_lowrank`) for big matrices at low rank.
    """
    w = delta.to(device=device, dtype=torch.float32)
    w = w.reshape(w.shape[0], -1)
    small = min(w.shape)
    r = max(1, min(int(rank), small))
    if small <= 768 or r * 4 >= small:
        u, s, vh = torch.linalg.svd(w, full_matrices=False)
        u, s, vh = u[:, :r], s[:r], vh[:r]
    else:
        u, s, v = torch.svd_lowrank(w, q=min(r + 16, small), niter=4)
        u, s, vh = u[:, :r], s[:r], v[:, :r].T
    root = s.clamp_min(0).sqrt()
    return u * root, root[:, None] * vh


def concat_factors(items):
    """Stack LoRA factors exactly: items are (up, down, scale) and the result is (up, down) with
    up @ down == sum(scale_i * up_i @ down_i). Ranks add up."""
    ups = [up.to(torch.float32) * float(scale) for up, _, scale in items]
    downs = [down.to(torch.float32) for _, down, _ in items]
    return torch.cat(ups, dim=1), torch.cat(downs, dim=0)


def reduce_factors(up, down, rank):
    """Cut a factor pair to `rank` (best approximation) without forming the full product: QR of both sides, SVD of the core."""
    if up.shape[1] <= rank:
        return up, down
    qb, rb = torch.linalg.qr(up.to(torch.float32))
    qa, ra = torch.linalg.qr(down.to(torch.float32).T)
    uc, s, vh = torch.linalg.svd(rb @ ra.T, full_matrices=False)
    root = s[:rank].clamp_min(0).sqrt()
    return (qb @ uc[:, :rank]) * root, root[:, None] * (vh[:rank] @ qa.T)


def conv_shape(up, down, shape):
    """Factor shapes for a conv weight: up (out, r, 1, ...), down (r, in, kh, kw ...)."""
    if len(shape) <= 2:
        return up, down
    ones = (1,) * (len(shape) - 2)
    return up.reshape(up.shape[0], up.shape[1], *ones), down.reshape(down.shape[0], *shape[1:])


# ---------- reading LoRAs the way ComfyUI does ----------

def _load_lora_file(spec):
    import comfy.lora_convert
    import comfy.utils
    import folder_paths

    path = folder_paths.get_full_path_or_raise(spec.folder, spec.file)
    return comfy.lora_convert.convert_lora(comfy.utils.load_torch_file(path, safe_load=True))


def _key_maps(model, clip):
    import comfy.lora

    unet_map = comfy.lora.model_lora_keys_unet(model.model, {}) if model is not None else {}
    clip_map = comfy.lora.model_lora_keys_clip(clip.cond_stage_model, {}) if clip is not None else {}
    return unet_map, clip_map


def _load_patches(lora, key_map):
    """ComfyUI's patch dict for one LoRA file over one key map; config entries and unused names are left out."""
    import comfy.lora

    if not key_map:
        return {}
    patches = comfy.lora.load_lora(lora, key_map, log_missing=False)
    return {k: v for k, v in patches.items() if not (isinstance(v, tuple) and len(v) == 2 and v[0] == "config")}


def _split_key(k):
    """A patch dict key is a weight key, or (key, offset[, function]) for a slice of a fused weight."""
    if isinstance(k, str):
        return k, None, None
    return k[0], k[1], (k[2] if len(k) > 2 else None)


def _norm_key(key):
    return key[len(MODEL_PREFIX):] if key.startswith(MODEL_PREFIX) else key


def apply_loras(model, clip, loras):
    """Bake LoRAs into clones of `model` and `clip` as ComfyUI patches.

    The strength of a key is the LoRA's strength (clip_strength for the text encoder) times its rule value for the key's
    normalized name, so a LoRA can be weaker in some blocks. Returns (model, clip); an input that is None stays None.
    """
    if not loras:
        return model, clip
    unet_map, clip_map = _key_maps(model, clip)
    model = model.clone() if model is not None else None
    clip = clip.clone() if clip is not None else None
    for spec in loras:
        lora = _load_lora_file(spec)
        strength = float(spec.strength)
        clip_strength = float(spec.clip_strength if getattr(spec, "clip_strength", None) is not None else spec.strength)
        for target, patches, base, key_map in (
            (model, _load_patches(lora, unet_map), strength, unet_map),
            (clip, _load_patches(lora, clip_map), clip_strength, clip_map),
        ):
            if target is None or not patches:
                continue
            buckets = {}
            for k, patch in patches.items():
                value = round(base * _alpha(getattr(spec, "rules", None), _norm_key(_split_key(k)[0])), 6)
                if value != 0.0:
                    buckets.setdefault(value, {})[k] = patch
            for value, bucket in buckets.items():
                target.add_patches(bucket, value)
    return model, clip


# ---------- merging LoRAs ----------

@dataclass
class LoraEntry:
    """One target of a merged LoRA: factors (up, down, alpha) or, for 1-D weights and biases, a plain diff."""

    name: str
    target: str
    group: str
    up: object = None
    down: object = None
    alpha: float = 0.0
    diff: object = None


@dataclass
class MergedLora:
    entries: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    rank: int = 0

    def state_dict(self, dtype=torch.bfloat16):
        """The merged LoRA as a PEFT-style state dict ComfyUI loads back (`lora_up`/`lora_down`/`alpha`, `.diff`)."""
        out = {}
        for entry in self.entries:
            if entry.diff is not None:
                out[f"{entry.name}.diff"] = entry.diff.to(dtype).contiguous()
                continue
            out[f"{entry.name}.lora_up.weight"] = entry.up.to(dtype).contiguous()
            out[f"{entry.name}.lora_down.weight"] = entry.down.to(dtype).contiguous()
            out[f"{entry.name}.alpha"] = torch.tensor(float(entry.alpha), dtype=torch.float32)
        return out

    def bytes(self):
        total = 0
        for entry in self.entries:
            for t in (entry.up, entry.down, entry.diff):
                if t is not None:
                    total += t.numel() * t.element_size()
        return total


def _entry_name(group, target):
    if not target.endswith(".weight"):
        return CLIP_PREFIX + target if group == "clip" else target
    base = target[: -len(".weight")]
    return CLIP_PREFIX + base if group == "clip" else base


def _lora_method(method):
    from . import methods

    spec = methods.LORA_METHODS.get(method)
    if spec is None:
        spec = methods.METHODS[method]
    return getattr(spec, "fn", spec)


def _method_params(method, params):
    from . import methods

    method_id = "task_arithmetic" if method == "sum" else method
    try:
        return methods.validate_params(method_id, params or {})
    except (KeyError, AttributeError):
        return dict(params or {})


def _plain_factors(patch, target):
    """(up, down, scale) of a patch that is a plain LoRA, else None."""
    from comfy.weight_adapter import LoRAAdapter

    if not isinstance(patch, LoRAAdapter):
        return None
    up, down, alpha, mid, dora, reshape = patch.weights
    if mid is not None or dora is not None or reshape is not None:
        return None
    scale = (float(alpha) / down.shape[0]) if alpha is not None else 1.0
    return up.reshape(up.shape[0], -1), down.reshape(down.shape[0], -1), scale


def merged_lora_patches(recipe, model, clip, *, device=None, progress=None):
    """Merge the recipe's LoRAs into one set of factors (kind 'lora').

    `model` and `clip` are the engine's base; they give the key maps and the shapes. Per target the LoRAs' full deltas
    (strengths included) are combined with the LoRA method on a zero base, scaled by the rule value for the key, and cut back
    to `lora_merge.rank` by SVD. `concat` stacks the plain factors exactly instead.
    """
    import comfy.lora

    spec = recipe.lora_merge
    if spec is None:
        raise ValueError("The recipe has no lora_merge section.")
    device = resolve_device(device if device is not None else getattr(recipe, "device", "auto"))
    method = spec.method
    fn = None if method == "concat" else _lora_method(method)
    params = _method_params(method, getattr(spec, "params", None))
    unet_map, clip_map = _key_maps(model, clip)
    shapes = {}
    if model is not None:
        shapes["model"] = {k: v.shape for k, v in model.model.state_dict().items()}
    if clip is not None:
        shapes["clip"] = {k: v.shape for k, v in clip.cond_stage_model.state_dict().items()}

    loaded = []
    for lora_spec in recipe.loras:
        lora = _load_lora_file(lora_spec)
        loaded.append((lora_spec, {"model": _load_patches(lora, unet_map), "clip": _load_patches(lora, clip_map)}))

    merged = MergedLora()
    for group in ("model", "clip"):
        if group not in shapes:
            continue
        targets = {}
        for index, (lora_spec, patches) in enumerate(loaded):
            strength = float(lora_spec.strength)
            if group == "clip" and getattr(lora_spec, "clip_strength", None) is not None:
                strength = float(lora_spec.clip_strength)
            for k, patch in patches[group].items():
                key, offset, function = _split_key(k)
                if key not in shapes[group]:
                    continue
                scale = strength * _alpha(getattr(lora_spec, "rules", None), _norm_key(key))
                targets.setdefault(key, {}).setdefault(index, []).append((scale, patch, offset, function))
        for key in sorted(targets):
            tick(progress)
            shape = tuple(shapes[group][key])
            per_lora = targets[key]
            alpha = _alpha(spec.rules, _norm_key(key))
            name = _entry_name(group, key)
            try:
                if method == "concat":
                    entry = _concat_entry(per_lora, key, shape, alpha, spec.rank, device)
                    if entry is None:
                        merged.warnings.append(f"{key}: concat needs plain LoRA factors; skipped.")
                        continue
                    up, down, _ = entry
                    merged.entries.append(LoraEntry(name, key, group, up=up.cpu(), down=down.cpu(), alpha=float(up.shape[1])))
                    merged.rank = max(merged.rank, up.shape[1])
                    continue
                deltas = []
                ranks = 0
                for index in range(len(loaded)):
                    items = per_lora.get(index)
                    if not items:
                        deltas.append(torch.zeros(shape, dtype=torch.float32, device=device))
                        continue
                    deltas.append(_delta_of(items, key, shape, device))
                    for _, patch, _, _ in items:
                        plain = _plain_factors(patch, key)
                        ranks += plain[1].shape[0] if plain else DEFAULT_RANK
                result = fn(
                    inputs=deltas,
                    weights=[1.0] * len(deltas),
                    base=torch.zeros(shape, dtype=torch.float32, device=device),
                    alpha=alpha,
                    params=params,
                    seed=_seed_for(getattr(recipe, "seed", 0), key),
                    key=key,
                )
            except Exception as error:
                merged.warnings.append(f"{key}: {error}")
                continue
            if not bool(torch.isfinite(result).all()):
                merged.warnings.append(f"{key}: the merge produced non-finite values; skipped.")
                continue
            if float(result.abs().max()) == 0.0:
                continue
            if result.ndim < 2:
                merged.entries.append(LoraEntry(name if key.endswith(".weight") else key, key, group, diff=result.cpu()))
                continue
            rank = int(spec.rank) if spec.rank else min(ranks or DEFAULT_RANK, DEFAULT_RANK * 4)
            up, down = factorize(result, rank, device)
            up, down = conv_shape(up, down, shape)
            merged.entries.append(LoraEntry(name, key, group, up=up.cpu(), down=down.cpu(), alpha=float(up.shape[1])))
            merged.rank = max(merged.rank, up.shape[1])
    if not merged.entries:
        raise ValueError("The LoRAs share no module with the base model; nothing to merge.")
    return merged


def _delta_of(items, key, shape, device):
    import comfy.lora

    patches = [(scale, patch, 1.0, offset, function) for scale, patch, offset, function in items]
    zeros = torch.zeros(shape, dtype=torch.float32, device=device)
    return comfy.lora.calculate_weight(patches, zeros, key)


def _concat_entry(per_lora, key, shape, alpha, rank, device):
    """Exact stack of plain factors for one target; fused-weight slices are placed into the full output rows."""
    parts = []
    for items in per_lora.values():
        for scale, patch, offset, function in items:
            plain = _plain_factors(patch, key)
            if plain is None or function is not None:
                return None
            up, down, factor = plain
            if offset is not None:
                if offset[0] != 0:
                    return None
                full = torch.zeros(shape[0], up.shape[1], dtype=torch.float32)
                full.narrow(0, offset[1], offset[2]).copy_(up.to(torch.float32))
                up = full
            parts.append((up, down, scale * factor * alpha))
    if not parts:
        return None
    up, down = concat_factors(parts)
    up, down = up.to(device), down.to(device)
    if rank and up.shape[1] > int(rank):
        up, down = reduce_factors(up, down, int(rank))
    up, down = conv_shape(up, down, shape)
    return up, down, len(parts)


def apply_merged_lora(model, clip, merged):
    """Apply a MergedLora to clones of `model` and `clip` as ComfyUI patches (strength 1: the strengths are inside)."""
    from comfy.weight_adapter import LoRAAdapter

    patches = {"model": {}, "clip": {}}
    for entry in merged.entries:
        if entry.diff is not None:
            patches[entry.group][entry.target] = ("diff", (entry.diff,))
        else:
            patches[entry.group][entry.target] = LoRAAdapter(set(), (entry.up, entry.down, float(entry.alpha), None, None, None))
    if model is not None and patches["model"]:
        model = model.clone()
        model.add_patches(patches["model"], 1.0)
    if clip is not None and patches["clip"]:
        clip = clip.clone()
        clip.add_patches(patches["clip"], 1.0)
    return model, clip


# ---------- extraction ----------

def extract_lora(merged_stream, base_stream, rank, device, *, prefix=MODEL_PREFIX, progress=None):
    """Stream the LoRA that turns `base` into `merged`.

    Both streams yield (key, tensor) in the same order. For every weight with two or more dimensions whose difference is not
    zero the delta is cut to `rank` by SVD and yielded as `<prefix><module>.lora_up.weight`, `.lora_down.weight` and `.alpha`
    (alpha = the rank, so the scale is 1). Unchanged weights, norms and biases are left out.
    """
    device = resolve_device(device)
    rank = int(rank)
    for (key, merged), (base_key, base) in zip(merged_stream, base_stream):
        if key != base_key:
            raise ValueError(f"The base stream is out of step with the merged stream ({base_key} vs {key}).")
        tick(progress)
        if merged.ndim < 2 or not key.endswith(".weight") or merged.shape != base.shape:
            continue
        delta = merged.to(device=device, dtype=torch.float32) - base.to(device=device, dtype=torch.float32)
        if float(delta.abs().max()) == 0.0:
            continue
        up, down = factorize(delta, rank, device)
        up, down = conv_shape(up, down, tuple(merged.shape))
        module = f"{prefix}{key[: -len('.weight')]}"
        yield f"{module}.lora_up.weight", up.cpu()
        yield f"{module}.lora_down.weight", down.cpu()
        yield f"{module}.alpha", torch.tensor(float(up.shape[1]), dtype=torch.float32)
