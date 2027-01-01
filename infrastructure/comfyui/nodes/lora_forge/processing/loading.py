"""LoRA files in the SVD basis: resolving names, mapping keys to model modules, factors, and the RAM cache."""

import hashlib
import logging
import os
import re
import threading
from collections import OrderedDict
from pathlib import Path

import torch

from .svd import svd_basis

FORGE_ROOT_ENV = "AISTUDIO_FORGE_ROOT"
CACHE_MB_ENV = "AISTUDIO_FORGE_CACHE_MB"
DEFAULT_FORGE_ROOT = "/output/forge"
DEFAULT_CACHE_MB = 4096

# Qwen-Image 2.1: inner dim 4096, SwiGLU hidden 3 x 4096 (comfy/ldm/qwen_image21/model.py)
QWEN21_GATE_UP = (2 * 3 * 4096, 4096)

# (up, down) key suffixes of the LoRA formats comfy.weight_adapter's LoRA adapter reads
SUFFIXES = (
    (".lora_B.weight", ".lora_A.weight"),
    (".lora_up.weight", ".lora_down.weight"),
    (".lora_B.default.weight", ".lora_A.default.weight"),
    (".lora.up.weight", ".lora.down.weight"),
    ("_lora.up.weight", "_lora.down.weight"),
    (".lora_linear_layer.up.weight", ".lora_linear_layer.down.weight"),
)

BLOCK_PATH = re.compile(r"^transformer_blocks\.(\d+)\.(.+)$")
KOHYA = re.compile(r"^lora_unet_transformer_blocks_(\d+)_(attn_to_q|attn_to_k|attn_to_v|attn_to_out_0|img_mlp_gate_layer|img_mlp_proj|img_mlp_gate_up|img_mlp_out)$")
KOHYA_MODULES = {
    "attn_to_q": "attn.to_q", "attn_to_k": "attn.to_k", "attn_to_v": "attn.to_v", "attn_to_out_0": "attn.to_out.0",
    "img_mlp_gate_layer": "img_mlp.gate_layer", "img_mlp_proj": "img_mlp.proj", "img_mlp_gate_up": "img_mlp.gate_up", "img_mlp_out": "img_mlp.out",
}
PREFIXES = ("diffusion_model.", "transformer.", "base_model.model.")


def forge_root():
    return Path(os.environ.get(FORGE_ROOT_ENV, DEFAULT_FORGE_ROOT)).resolve()


def resolve_lora_path(name):
    """A LoRA loader name from ComfyUI's loras folder, or an absolute path under the forge inbox."""
    if not isinstance(name, str) or not name:
        raise ValueError("A LoRA needs a name.")
    if os.path.isabs(name):
        root = forge_root()
        path = Path(name).resolve()
        if root not in path.parents or not path.is_file():
            raise ValueError(f"LoRA path is not a file under {root}: {name}")
        return str(path)
    import folder_paths

    return folder_paths.get_full_path_or_raise("loras", name)


_hash_memo = {}


def file_sha256(path):
    stat = os.stat(path)
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    known = _hash_memo.get(key)
    if known:
        return known
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    _hash_memo[key] = digest.hexdigest()
    return _hash_memo[key]


def read_state_dict(path):
    try:
        import comfy.utils

        return comfy.utils.load_torch_file(path, safe_load=True)
    except ImportError:
        from safetensors.torch import load_file

        return load_file(path)


def split_module_path(path):
    """`transformer_blocks.3.attn.to_q` -> ("3.attn.to_q", 3, "attn.to_q"); anything else is global."""
    found = BLOCK_PATH.match(path)
    if found:
        return f"{found.group(1)}.{found.group(2)}", int(found.group(1)), found.group(2)
    return f"global.{path}", None, path


def split_key(key):
    """A module key (`<block>.<module>` or `global.<module>`) -> (block int or None, module)."""
    head, _, module = key.partition(".")
    return (None if head == "global" else int(head)), module


def module_path_of_key(key):
    block, module = split_key(key)
    return module if block is None else f"transformer_blocks.{block}.{module}"


def _strip(prefix):
    for known in PREFIXES:
        if prefix.startswith(known):
            return prefix[len(known):]
    return prefix


class KeyMap:
    """LoRA key prefix -> (module path, rows or None); rows are (offset, length) of a fused weight's output."""

    def __init__(self, table=None, shapes=None):
        self.table = table
        self.shapes = shapes or {}

    @classmethod
    def for_model(cls, model):
        """ComfyUI's own key maps for a loaded model (every format the stock loader takes); static rules without one."""
        shapes = {}
        if hasattr(model, "model_config"):
            import comfy.lora

            sd = model.state_dict()
            for key, value in sd.items():
                if key.startswith("diffusion_model.") and key.endswith(".weight"):
                    shapes[key[len("diffusion_model."):-len(".weight")]] = tuple(value.shape)
            table = {}
            for prefix, target in comfy.lora.model_lora_keys_unet(model, {}).items():
                if isinstance(target, tuple):
                    param, (dim, offset, length) = target[0], target[1]
                    rows = (offset, length) if dim == 0 else None
                else:
                    param, rows = target, None
                if param.startswith("diffusion_model.") and param.endswith(".weight"):
                    table[prefix] = (param[len("diffusion_model."):-len(".weight")], rows)
            return cls(table, shapes)
        if hasattr(model, "state_dict"):
            for key, value in model.state_dict().items():
                if key.startswith("diffusion_model.") and key.endswith(".weight"):
                    shapes[key[len("diffusion_model."):-len(".weight")]] = tuple(value.shape)
        return cls(None, shapes)

    @classmethod
    def static(cls):
        return cls(None, {})

    def shape(self, path):
        known = self.shapes.get(path)
        if known:
            return known
        if path.endswith(".img_mlp.gate_up"):
            return QWEN21_GATE_UP
        return None

    def lookup(self, prefix):
        if self.table is not None:
            return self.table.get(prefix) or self.table.get(_strip(prefix))
        kohya = KOHYA.match(prefix)
        if kohya:
            path = f"transformer_blocks.{kohya.group(1)}.{KOHYA_MODULES[kohya.group(2)]}"
        elif prefix.startswith("lora_"):
            return None
        else:
            path = _strip(prefix)
        return self._rows(path)

    def _rows(self, path):
        for half, name in ((0, ".img_mlp.gate_layer"), (1, ".img_mlp.proj")):
            if path.endswith(name):
                fused = path[:-len(name)] + ".img_mlp.gate_up"
                total = (self.shape(fused) or QWEN21_GATE_UP)[0]
                return fused, (half * (total // 2), total // 2)
        return path, None


class ModuleFactors:
    """One LoRA module as sum_k s_k u_k v_k^T (fp32 on the CPU, device copies while sampling)."""

    def __init__(self, u, s, v):
        self.u = u
        self.s = s
        self.v = v
        self._device = {}

    @property
    def rank(self):
        return int(self.s.shape[0])

    @property
    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in (self.u, self.s, self.v))

    def on(self, device, dtype):
        key = (str(device), dtype)
        copy = self._device.get(key)
        if copy is None:
            copy = (self.u.to(device=device, dtype=dtype), self.v.to(device=device, dtype=dtype))
            self._device[key] = copy
        return copy

    def release(self):
        self._device.clear()


class LoraFactors:
    def __init__(self, sha256, modules, skipped):
        self.sha256 = sha256
        self.modules = modules
        self.skipped = skipped

    @property
    def nbytes(self):
        return sum(m.nbytes for m in self.modules.values())

    def release(self):
        for module in self.modules.values():
            module.release()


def build_factors(sha256, state_dict, key_map):
    """Group a LoRA's A/B pairs by model module, assemble fused halves, and put each module in its SVD basis."""
    parts = {}
    skipped = 0
    for up_name in list(state_dict.keys()):
        for up_suffix, down_suffix in SUFFIXES:
            if not up_name.endswith(up_suffix):
                continue
            prefix = up_name[:-len(up_suffix)]
            down_name = prefix + down_suffix
            if down_name not in state_dict:
                continue
            target = key_map.lookup(prefix)
            if target is None:
                skipped += 1
                break
            up, down = state_dict[up_name], state_dict[down_name]
            if up.ndim != 2 or down.ndim != 2:
                skipped += 1
                break
            alpha = state_dict.get(prefix + ".alpha")
            scale = float(alpha) / down.shape[0] if alpha is not None else 1.0
            path, rows = target
            parts.setdefault(path, []).append((rows, up.to(torch.float32) * scale, down.to(torch.float32)))
            break
    modules = {}
    for path, items in parts.items():
        shape = key_map.shape(path)
        out_total = shape[0] if shape else max((rows[0] + rows[1]) if rows else up.shape[0] for rows, up, _ in items)
        in_dim = items[0][2].shape[1]
        if (shape and shape[1] != in_dim) or any(down.shape[1] != in_dim for _, _, down in items):
            skipped += len(items)
            continue
        if len(items) == 1 and items[0][0] is None and (not shape or shape[0] == items[0][1].shape[0]):
            b, a = items[0][1], items[0][2]
        else:
            rank = sum(down.shape[0] for _, _, down in items)
            b = torch.zeros(out_total, rank)
            a = torch.zeros(rank, in_dim)
            column = 0
            for rows, up, down in items:
                offset = rows[0] if rows else 0
                b[offset:offset + up.shape[0], column:column + down.shape[0]] = up
                a[column:column + down.shape[0]] = down
                column += down.shape[0]
        u, s, v = svd_basis(b, a)
        modules[split_module_path(path)[0]] = ModuleFactors(u.contiguous(), s.contiguous(), v.contiguous())
    if skipped:
        logging.warning("LoRA %s: %d key group(s) did not fit this model and were left out.", sha256[:12], skipped)
    return LoraFactors(sha256, modules, skipped)


class FactorCache:
    """LRU of LoRA factors by file sha256, capped at AISTUDIO_FORGE_CACHE_MB."""

    def __init__(self):
        self.items = OrderedDict()
        self.lock = threading.Lock()

    def limit(self):
        return int(float(os.environ.get(CACHE_MB_ENV, DEFAULT_CACHE_MB)) * 1024 * 1024)

    def get(self, path, key_map):
        sha256 = file_sha256(path)
        with self.lock:
            known = self.items.get(sha256)
            if known is not None:
                self.items.move_to_end(sha256)
                return known
        factors = build_factors(sha256, read_state_dict(path), key_map)
        with self.lock:
            self.items[sha256] = factors
            self.items.move_to_end(sha256)
            total = sum(item.nbytes for item in self.items.values())
            while total > self.limit() and len(self.items) > 1:
                _, dropped = self.items.popitem(last=False)
                dropped.release()
                total -= dropped.nbytes
        return factors

    def clear(self):
        with self.lock:
            self.items.clear()


FACTORS = FactorCache()
