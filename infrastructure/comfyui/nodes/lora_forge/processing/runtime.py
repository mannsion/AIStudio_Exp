"""Runtime LoRAs as side branches in the SVD basis: y = Wx + sum_L s_L s_Lb sum_k on w_k u_k (v_k^T x).

Nothing is merged into weights. Linear modules are wrapped through ModelPatcher object patches on the cloned model
(`<module>.forward`), the attention modules tell the wrappers which rows are text/reference prefix, and
`img_mlp.out`, which the fused SwiGLU path (comfy.ops.linear_input_act) calls without Linear.forward, is branched at the
SwiGLUFeedForward level from h = silu(gate) * up, taken from the gate_up output.
"""

import uuid

import torch
import torch.nn.functional as F

from .loading import FACTORS, KeyMap, module_path_of_key, resolve_lora_path, split_key
from .trace import TraceRecorder

ATTACHMENT = "aistudio_forge:"
MODULE_ORDER = ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "img_mlp.gate_up", "img_mlp.out")


class Entry:
    """One LoRA's factors for one module, with its per-component weights (strength, block scale, on-list, scales applied)."""

    def __init__(self, lora, index, key, block, factors, weights):
        self.lora = lora
        self.index = index
        self.key = key
        self.block = block
        self.factors = factors
        self.weights = weights
        self._device = {}

    def on(self, device, dtype):
        key = (str(device), dtype)
        copy = self._device.get(key)
        if copy is None:
            copy = self._device[key] = self.weights.to(device=device, dtype=dtype)
        return copy

    def release(self):
        self._device.clear()


def component_weights(spec, key, block, factors):
    """strength x block scale x singular value, masked by the module's on-list and times its per-component scales. A module
    with no on-list keeps every component, unless the spec is `only` (a draft's preview): then it is off."""
    scale = float(spec.get("strength", 1.0))
    blocks = spec.get("blocks")
    if block is not None and blocks:
        scale *= float(blocks[block]) if block < len(blocks) else 1.0
    w = factors.s.clone() * scale
    on = (spec.get("components") or {}).get(key)
    if on is None and spec.get("only"):
        on = []
    if on is not None:
        mask = torch.zeros_like(w)
        for k in on:
            if 0 <= int(k) < w.shape[0]:
                mask[int(k)] = 1.0
        w = w * mask
    for k, value in ((spec.get("scales") or {}).get(key) or {}).items():
        if 0 <= int(k) < w.shape[0]:
            w[int(k)] = w[int(k)] * float(value)
    return w


def _get(root, path):
    for name in path.split("."):
        root = getattr(root, name)
    return root


def _exists(root, path):
    try:
        _get(root, path)
        return True
    except AttributeError:
        return False


def _original_forward(module):
    return type(module).forward.__get__(module)


class ForgeState:
    def __init__(self, spec, trace=False, masks=None):
        self.spec = spec
        self.trace = bool(trace)
        self.masks = masks
        self.token = uuid.uuid4().hex
        self.entries = {}
        self.lora_meta = []
        self.recorder = None
        self.stash = {}
        self.step = 0
        self.steps = 0
        self.bucket = 0
        self.grid = None
        self.prefix_len = 0
        self.last_sigma = None
        self._sample_cpu = (None, None)
        self.counted = 0

    @property
    def attachment_key(self):
        return ATTACHMENT + self.token

    def install(self, patcher, key_map=None):
        """Load every LoRA into its SVD basis (cached) and patch the model's modules on `patcher`."""
        model = patcher.model
        root = model.diffusion_model if hasattr(model, "diffusion_model") else model
        key_map = key_map or KeyMap.for_model(model)
        by_key = {}
        for l, spec in enumerate(self.spec.get("loras", [])):
            path = resolve_lora_path(spec["name"])
            factors = FACTORS.get(path, key_map)
            modules = []
            for key, module in factors.modules.items():
                block, name = split_key(key)
                if not _exists(root, module_path_of_key(key)):
                    continue
                modules.append((key, block, name, module))
            modules.sort(key=lambda item: (item[1] is None, item[1] or 0, MODULE_ORDER.index(item[2]) if item[2] in MODULE_ORDER else len(MODULE_ORDER), item[2]))
            if not modules:
                import logging

                logging.warning("LoRA %s has no modules this model has; it does nothing.", spec["name"])
            meta = {"name": spec["name"], "sha256": factors.sha256, "strength": float(spec.get("strength", 1.0)), "modules": []}
            for index, (key, block, name, module) in enumerate(modules):
                weights = component_weights(spec, key, block, module)
                meta["modules"].append((key, block, name, module.rank))
                by_key.setdefault(key, []).append(Entry(l, index, key, block, module, weights))
            self.lora_meta.append(meta)
        self.entries = by_key
        if self.trace:
            trace = self.spec.get("trace") or {}
            self.recorder = TraceRecorder(self.lora_meta, trace.get("features") or [], trace.get("buckets", 4), trace.get("grid", 32))
            if self.masks is not None:
                self.recorder.set_masks(self.masks)
        self._patch(patcher, root)
        patcher.set_attachments(self.attachment_key, self)
        patcher.add_wrapper_with_key(_diffusion_wrapper_type(), self.attachment_key, self.wrapper)

    def _patch(self, patcher, root):
        prefix = "diffusion_model." if hasattr(patcher.model, "diffusion_model") else ""
        blocks = {}
        for key in self.entries:
            block, module = split_key(key)
            if block is None:
                patcher.add_object_patch(f"{prefix}{module_path_of_key(key)}.forward", self._linear(key, _get(root, module_path_of_key(key))))
            else:
                blocks.setdefault(block, set()).add(module)
        for block, modules in blocks.items():
            base = f"transformer_blocks.{block}"
            patcher.add_object_patch(f"{prefix}{base}.attn.forward", self._attention(_get(root, f"{base}.attn")))
            mlp = _get(root, f"{base}.img_mlp")
            # fused SwiGLU: img_mlp.out is branched at the feed-forward level, fed by the stashed gate_up output
            fused_out = hasattr(mlp, "gate_up") and "img_mlp.out" in modules
            for module in sorted(modules):
                if module == "img_mlp.out" and fused_out:
                    continue
                keep = fused_out and module == "img_mlp.gate_up"
                patcher.add_object_patch(f"{prefix}{base}.{module}.forward", self._linear(f"{block}.{module}", _get(root, f"{base}.{module}"), block if keep else None))
            if fused_out:
                if "img_mlp.gate_up" not in modules:
                    patcher.add_object_patch(f"{prefix}{base}.img_mlp.gate_up.forward", self._stash(block, mlp.gate_up))
                patcher.add_object_patch(f"{prefix}{base}.img_mlp.forward", self._feed_forward(block, mlp))

    def _linear(self, key, module, stash_block=None):
        original = _original_forward(module)

        def forward(x, *args, **kwargs):
            out = self.apply(key, x, original(x, *args, **kwargs))
            if stash_block is not None:
                self.stash[stash_block] = out
            return out

        return forward

    def _stash(self, block, module):
        original = _original_forward(module)

        def forward(x, *args, **kwargs):
            y = original(x, *args, **kwargs)
            self.stash[block] = y
            return y

        return forward

    def _attention(self, module):
        original = _original_forward(module)

        def forward(x, pe, attn_fn, prefix_len, *args, **kwargs):
            self.prefix_len = prefix_len
            return original(x, pe, attn_fn, prefix_len, *args, **kwargs)

        return forward

    def _feed_forward(self, block, module):
        original = _original_forward(module)
        key = f"{block}.img_mlp.out"

        def forward(x, *args, **kwargs):
            y = original(x, *args, **kwargs)
            gate_up = self.stash.pop(block, None)
            if gate_up is None:
                raise RuntimeError("Forge: the feed-forward ran without its gate_up output.")
            gate, up = gate_up.chunk(2, dim=-1)
            return self.apply(key, F.silu(gate) * up, y)

        return forward

    def apply(self, key, x, y):
        """y plus every LoRA's branch for this module; the trace sees the module's own output y."""
        base = y
        for entry in self.entries[key]:
            u, v = entry.factors.on(x.device, x.dtype)
            w = entry.on(x.device, x.dtype)
            a = x @ v
            y = y + (a * w) @ u.T
            if self.recorder is not None:
                self.recorder.record(self, entry, a, w, base)
        return y

    # per model call: which sampling step it is, the target token grid
    def wrapper(self, executor, *args, **kwargs):
        options = args[5] if len(args) > 5 else kwargs.get("transformer_options") or {}
        self.begin_call(args[0], options)
        try:
            return executor(*args, **kwargs)
        finally:
            self.end_call()

    def begin_call(self, x, options):
        sigmas = options.get("sigmas")
        sigma = float(sigmas.flatten()[0]) if sigmas is not None else None
        sample = options.get("sample_sigmas")
        steps = max(0, len(sample) - 1) if sample is not None else 0
        if steps:
            if self._sample_cpu[0] is not sample:
                self._sample_cpu = (sample, sample.detach().float().cpu())
            step = int((self._sample_cpu[1][:-1] - (sigma if sigma is not None else 0.0)).abs().argmin())
        elif sigma is not None and self.last_sigma is not None and sigma != self.last_sigma:
            step = self.step + 1
        else:
            step = self.step
        newer = sigma is not None and self.last_sigma is not None and sigma > self.last_sigma * (1 + 1e-6) + 1e-9
        if self.last_sigma is None or newer or (steps and step < self.step):
            step = step if steps else 0
            self.counted = 0
            if self.recorder is not None:
                self.recorder.reset(steps)
        self.steps, self.step = steps, step
        self.last_sigma = sigma
        self.bucket = self.recorder.bucket_of(step) if self.recorder is not None else 0
        self.grid = (int(x.shape[-2]), int(x.shape[-1])) if x.ndim == 4 else None
        self.stash.clear()

    def end_call(self):
        if self.steps and self.step >= self.steps - 1:
            self.release_device()

    def release_device(self):
        for entries in self.entries.values():
            for entry in entries:
                entry.release()
                entry.factors.release()


def _diffusion_wrapper_type():
    try:
        import comfy.patcher_extension

        return comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL
    except ImportError:
        return "diffusion_model"


def find_state(model):
    for key, value in getattr(model, "attachments", {}).items():
        if key.startswith(ATTACHMENT):
            return value
    return None
