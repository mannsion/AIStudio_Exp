"""A source file read as logical tensors: safetensors header and mmap reads, quantization side tensors folded into their
layer, key prefixes stripped, every layer dequantized to float32 on request."""

import json
import struct
from collections import Counter

import torch

from . import dequant

FLOAT_DTYPES = {"F64", "F32", "F16", "BF16", "F8_E4M3", "F8_E5M2", "F8_E8M0"}
# the raw tensors that are not weights of their own
MARKER_KEYS = ("scaled_fp8",)


def resolve(folder, file):
    """The file in ComfyUI's model folders (Weightroom's view): `/models/<folder>/<file>`."""
    if str(file).lower().endswith(".gguf"):
        raise ValueError(f"{file} is a GGUF file. Merging reads safetensors only: convert it in Weightroom first.")
    import folder_paths

    return folder_paths.get_full_path_or_raise(folder, file)


def read_header(path):
    """(header dict without metadata, metadata dict) of a safetensors file."""
    with open(path, "rb") as handle:
        (size,) = struct.unpack("<Q", handle.read(8))
        if size > 100 * 1024 * 1024:
            raise ValueError(f"{path} is not a safetensors file.")
        header = json.loads(handle.read(size))
    metadata = header.pop("__metadata__", {}) or {}
    return header, metadata


class SourceFile:
    def __init__(self, path, label=""):
        if str(path).lower().endswith(".gguf"):
            raise ValueError(f"{path} is a GGUF file. Merging reads safetensors only: convert it in Weightroom first.")
        from safetensors import safe_open

        self.path = str(path)
        self.label = label
        self.header, self.metadata = read_header(self.path)
        # file order = order of the data offsets, so the anchor's key order is the order the file was written in
        self.raw_keys = sorted(self.header, key=lambda name: self.header[name]["data_offsets"][0])
        self._handle = safe_open(self.path, framework="pt", device="cpu")
        self._index = {}
        # quantization label -> layers dequantized so far
        self.dequantized = Counter()

    def close(self):
        self._handle = None

    # ---- the logical view -------------------------------------------------------------------------------------

    def logical_keys(self, prefix="", strip=()):
        """Binds the view (component prefix, strip list) and returns its logical keys in file order.
        Only the raw keys under `prefix` count; the first matching `strip` prefix is removed; side tensors fold into `.weight`."""
        raw = set(self.raw_keys)
        folded = set()
        sides = {}
        for key in self.raw_keys:
            for suffix in dequant.SIDE_SUFFIXES:
                if key.endswith("." + suffix) and key[: -len(suffix) - 1] + ".weight" in raw:
                    sides.setdefault(key[: -len(suffix) - 1] + ".weight", {})[suffix] = key
                    folded.add(key)
                    break
        index = {}
        for key in self.raw_keys:
            if key in folded or key in MARKER_KEYS or key.rpartition(".")[2] == "scaled_fp8":
                continue
            name = key
            if prefix:
                if not key.startswith(prefix):
                    continue
                name = key[len(prefix):]
            for item in strip:
                if item and name.startswith(item):
                    name = name[len(item):]
                    break
            index[name] = (key, sides.get(key, {}))
        self._index = index
        return list(index)

    def __contains__(self, key):
        return key in self._index

    def _entry(self, key):
        try:
            return self._index[key]
        except KeyError:
            raise KeyError(f"{key} is not in {self.label or self.path}") from None

    def _side(self, key):
        raw, side = self._entry(key)
        return {suffix: self._handle.get_tensor(name) for suffix, name in side.items()}

    def dtype(self, key):
        """The safetensors dtype string of the layer's weight (`BF16`, `F8_E4M3`, `I8`, ...)."""
        return self.header[self._entry(key)[0]]["dtype"]

    def quantized(self, key):
        """The quantization label of the layer (`int8_tensorwise+convrot`, `float8_e4m3fn`, `fp8`, `scaled_fp8`, ...) or None."""
        raw, side = self._entry(key)
        return dequant.describe(self.header[raw]["dtype"], {suffix: self._handle.get_tensor(name) if suffix == "comfy_quant" else None for suffix, name in side.items()})

    def is_float(self, key):
        return self.quantized(key) is not None or self.dtype(key) in FLOAT_DTYPES

    def shape(self, key):
        raw, _ = self._entry(key)
        shape = tuple(self.header[raw]["shape"])
        label = self.quantized(key)
        return dequant.logical_shape(shape, "nvfp4" if label == "nvfp4" else None) if label else shape

    def read_raw(self, key):
        """The stored tensor as it is (CPU)."""
        return self._handle.get_tensor(self._entry(key)[0])

    def read(self, key, device):
        """The layer as float32 on `device`, dequantized when quantized. Non-float tensors come back unchanged."""
        raw, side = self._entry(key)
        weight = self._handle.get_tensor(raw)
        if not side:
            label = dequant.describe(self.header[raw]["dtype"], {})
            if label:
                self.dequantized[label] += 1
            if weight.is_floating_point():
                return weight.to(device=device, dtype=torch.float32)
            return weight.to(device=device)
        tensors = {suffix: self._handle.get_tensor(name) for suffix, name in side.items()}
        label = dequant.describe(self.header[raw]["dtype"], tensors)
        self.dequantized[label or "scaled"] += 1
        return dequant.dequantize(weight, tensors, device)

    def extra_raw(self, prefixes):
        """Raw (key, tensor) pairs whose key is under none of `prefixes`, in file order (checkpoint extras)."""
        for key in self.raw_keys:
            if not any(key.startswith(prefix) for prefix in prefixes):
                yield key, self._handle.get_tensor(key)
