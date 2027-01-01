"""The streaming merge: one component's tensors at a time, merged with the method and the per-key alpha, cast to the recipe's
dtype on the CPU. Nothing holds more than one key's inputs at once, so a 12B model merges in a few GB of working memory."""

import logging
from dataclasses import dataclass, field

import torch

from . import sources
from .methods import METHODS

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
MAX_WARNINGS = 100


@dataclass
class MergeStats:
    merged: int = 0
    copied: int = 0
    tensors: int = 0
    bytes: int = 0
    warnings: list = field(default_factory=list)
    suppressed: int = 0
    # (source id, quantization label) -> layers dequantized
    dequantized: dict = field(default_factory=dict)

    def warn(self, text):
        if len(self.warnings) < MAX_WARNINGS:
            self.warnings.append(text)
        else:
            self.suppressed += 1

    def finish(self):
        """The warnings with a closing count of those dropped."""
        if self.suppressed:
            return self.warnings + [f"{self.suppressed} more warnings not listed."]
        return list(self.warnings)

    def dequantized_list(self):
        return [{"source": source, "format": label, "layers": count} for (source, label), count in sorted(self.dequantized.items())]


def pick_device(name):
    """`auto`/`cuda`: ComfyUI's torch device (the CUDA card) when it has one; `cpu` always CPU."""
    if name == "cpu":
        return torch.device("cpu")
    try:
        import comfy.model_management as management

        device = management.get_torch_device()
    except Exception:
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    if name == "cuda" and device.type == "cpu" and torch.cuda.is_available():
        device = torch.device("cuda")
    return device


def free_for_merge(device):
    """Gives the merge the card: ComfyUI unloads its models and empties its cache."""
    if torch.device(device).type == "cpu":
        return
    try:
        import comfy.model_management as management

        management.unload_all_models()
        management.soft_empty_cache()
    except Exception as error:
        logging.warning("aistudio-merge: could not free GPU memory: %s", error)


def _check_interrupt():
    try:
        import comfy.model_management as management

        management.throw_exception_if_processing_interrupted()
    except ImportError:
        pass


def open_source(recipe, source_id, spec):
    ref = recipe.sources[source_id]
    handle = sources.SourceFile(sources.resolve(ref.folder, ref.file), label=source_id)
    handle.logical_keys(spec.prefix, spec.strip)
    return handle


def _open_all(recipe, spec):
    return {source: open_source(recipe, source, spec) for source in spec.source_ids}


def _layout(recipe, spec):
    """[(key, shape, torch dtype)] of the component as it will be written."""
    if spec.mode == "engine":
        raise ValueError(f"Component {spec.name} passes through to the engine; it has no merged weights.")
    anchor = open_source(recipe, spec.anchor, spec)
    target = DTYPES[recipe.dtype]
    layout = []
    for key in anchor.logical_keys(spec.prefix, spec.strip):
        if anchor.is_float(key):
            dtype = target
        else:
            dtype = _stored_dtype(anchor, key)
        layout.append((key, tuple(anchor.shape(key)), dtype))
    anchor.close()
    return layout


def _stored_dtype(handle, key):
    return handle.read_raw(key).dtype


def component_layout(recipe, component):
    """[(key, shape)] of a component in the order it is streamed."""
    return [(key, shape) for key, shape, _ in _layout(recipe, recipe.components[component])]


def component_layout_dtypes(recipe, component):
    """[(key, shape, torch dtype)]: the layout writers need (non-float tensors keep their stored dtype)."""
    return _layout(recipe, recipe.components[component])


def estimate_bytes(recipe, component):
    total = 0
    for _, shape, dtype in component_layout_dtypes(recipe, component):
        count = 1
        for size in shape:
            count *= size
        total += count * torch.empty((), dtype=dtype).element_size()
    return total


class _Evaluator:
    """Evaluates a component's operations lazily for one key at a time. Every source tensor is read once per key and every
    operation computed once (the memo), however many operations read it."""

    def __init__(self, recipe, spec, files, device, stats):
        self.recipe, self.spec, self.files, self.device, self.stats = recipe, spec, files, device, stats
        self.key = None
        self.memo = {}
        # why a ref has no tensor for this key
        self.reasons = {}
        # the tensors an operation was made from (for clamping) and whether it really merged
        self.used = {}
        self.merged = {}

    def start(self, key):
        self.key = key
        self.memo, self.reasons, self.used, self.merged = {}, {}, {}, {}

    def value(self, ref):
        if ref not in self.memo:
            self.memo[ref] = self._node(self.spec.nodes[ref]) if ref in self.spec.nodes else self._leaf(ref)
        return self.memo[ref]

    def _leaf(self, ref):
        file = self.files[ref]
        if self.key not in file:
            self.reasons[ref] = f"missing in {ref}"
            return None
        if not file.is_float(self.key):
            self.reasons[ref] = f"not a float tensor in {ref}"
            return None
        return file.read(self.key, self.device)

    def _node(self, node):
        key = self.key
        anchor = self.value(node.anchor)
        if anchor is None:
            self.reasons[node.id] = self.reasons.get(node.anchor, f"no tensor from {node.anchor}")
            return None
        self.used[node.id] = [anchor]
        alpha = node.rules.alpha_for(key)
        method = METHODS[node.method]
        if alpha == 0 and method.zero_is_anchor:
            return anchor
        shape = tuple(anchor.shape)
        for ref in node.refs:
            found = self.value(ref)
            if found is None:
                self.stats.warn(f"{key}: {self.reasons[ref]}; kept {node.anchor}'s tensor.")
                return anchor
            if tuple(found.shape) != shape:
                self.stats.warn(f"{key}: shape {tuple(found.shape)} in {ref} differs from {shape}; kept {node.anchor}'s tensor.")
                return anchor
        inputs = [self.value(item.ref) for item in node.inputs]
        base = self.value(node.base) if node.base is not None else None
        result = method.fn(
            inputs=inputs, weights=[item.weight_for(key) for item in node.inputs], base=base, alpha=alpha, params=node.params,
            seed=self.recipe.seed, key=key,
        )
        if result.shape != anchor.shape or not bool(torch.isfinite(result).all()):
            self.stats.warn(f"{key}: the merge gave a {'mis-shaped' if result.shape != anchor.shape else 'non-finite'} tensor; kept {node.anchor}'s tensor.")
            return anchor
        self.merged[node.id] = True
        self.used[node.id] = inputs + ([base] if base is not None else [])
        return result

    def output(self, key):
        """(tensor, tensors it was made from) of the component's output for a key whose layout-source tensor is a float."""
        self.start(key)
        result = self.value(self.spec.output)
        if result is None:
            self.stats.warn(f"{key}: {self.reasons.get(self.spec.output, 'no tensor')}; kept {self.spec.anchor}'s tensor.")
            result = self.files[self.spec.anchor].read(key, self.device)
            self.stats.copied += 1
            return result, [result]
        if self.merged.get(self.spec.output):
            self.stats.merged += 1
        else:
            self.stats.copied += 1
        return result, self.used[self.spec.output]


def stream_component(recipe, component, *, device=None, progress=None, stats=None, free=True):
    """Yields (output_key, tensor) for every key of the component in the anchor's key order, cast to the recipe dtype on the CPU.
    `progress(done, total)` is called after each tensor; `stats` (a MergeStats) collects counts and warnings."""
    spec = recipe.components[component]
    if spec.mode == "engine":
        raise ValueError(f"Component {component} passes through to the engine; it has no merged weights.")
    stats = stats if stats is not None else MergeStats()
    device = torch.device(device) if device is not None else pick_device(recipe.device)
    if free:
        free_for_merge(device)
    target = DTYPES[recipe.dtype]
    files = _open_all(recipe, spec)
    anchor_file = files[spec.anchor]
    keys = anchor_file.logical_keys(spec.prefix, spec.strip)
    evaluator = _Evaluator(recipe, spec, files, device, stats) if spec.mode == "merge" else None
    known = set(keys)
    for source, file in files.items():
        if source != spec.anchor:
            extra = [name for name in file.logical_keys(spec.prefix, spec.strip) if name not in known]
            if extra:
                stats.warn(f"{source} has {len(extra)} keys {spec.anchor} does not (for example {extra[0]}); they are not used.")
    total = len(keys)
    try:
        for done, key in enumerate(keys, 1):
            _check_interrupt()
            if spec.mode == "keep":
                if anchor_file.is_float(key):
                    tensor = anchor_file.read(key, device)
                else:
                    tensor = anchor_file.read_raw(key)
                used = None
                stats.copied += 1
            elif not anchor_file.is_float(key):
                tensor, used = anchor_file.read_raw(key), None
                stats.copied += 1
            else:
                tensor, used = evaluator.output(key)
            if tensor.is_floating_point():
                if recipe.clamp and used:
                    # elementwise: each weight stays within what the tensors it was made from hold at that position
                    stacked = torch.stack([item.to(tensor.device, tensor.dtype) for item in used])
                    tensor = torch.maximum(torch.minimum(tensor, stacked.amax(0)), stacked.amin(0))
                    del stacked
                tensor = tensor.to(device="cpu", dtype=target)
            else:
                tensor = tensor.to("cpu")
            tensor = tensor.contiguous()
            stats.tensors += 1
            stats.bytes += tensor.numel() * tensor.element_size()
            if progress:
                progress(done, total)
            yield key, tensor
    finally:
        for source, file in files.items():
            for label, count in file.dequantized.items():
                stats.dequantized[(source, label)] = stats.dequantized.get((source, label), 0) + count
            file.close()


def stream_extras(recipe, prefixes):
    """Checkpoint layout: the tensors of the model component's anchor that sit under no component prefix, copied unchanged
    (raw key, raw tensor)."""
    spec = recipe.components["model"]
    file = open_source(recipe, spec.anchor, spec)
    try:
        yield from file.extra_raw(prefixes)
    finally:
        file.close()
