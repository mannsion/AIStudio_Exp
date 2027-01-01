"""Streaming safetensors writer: the header goes first (offsets from the layout), then the tensors one at a time.

A merge never holds the whole result in RAM: the layout (key, shape, dtype) is known before the first tensor is made, so the
file is written in a single pass. Writes go to `<path>.part` and are renamed when complete.
"""

import json
import os
import struct

import torch

DTYPES = {
    torch.float64: "F64",
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.int64: "I64",
    torch.int32: "I32",
    torch.int16: "I16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.bool: "BOOL",
    torch.float8_e4m3fn: "F8_E4M3",
    torch.float8_e5m2: "F8_E5M2",
}


def _count(shape):
    total = 1
    for size in shape:
        total *= int(size)
    return total


def build_header(layout, metadata):
    """-> (header bytes padded to 8, total data size). `layout` is a list of (key, shape, torch dtype)."""
    header = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    offset = 0
    seen = set()
    for key, shape, dtype in layout:
        if key in seen:
            raise ValueError(f"The layout lists {key} twice.")
        seen.add(key)
        if dtype not in DTYPES:
            raise ValueError(f"{key}: dtype {dtype} cannot be stored in safetensors.")
        size = _count(shape) * torch.empty(0, dtype=dtype).element_size()
        header[key] = {"dtype": DTYPES[dtype], "shape": [int(s) for s in shape], "data_offsets": [offset, offset + size]}
        offset += size
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    raw += b" " * (-len(raw) % 8)
    return raw, offset


def write_safetensors(path, layout, tensors, metadata=None):
    """Write `tensors` (an iterator of (key, Tensor) in the layout's order) to `path` atomically.

    Each yielded key, shape and dtype is checked against the layout; a mismatch or a short stream removes the partial file and
    raises ValueError.
    """
    path = str(path)
    layout = list(layout)
    header, total = build_header(layout, metadata)
    part = path + ".part"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    written = 0
    try:
        with open(part, "wb") as handle:
            handle.write(struct.pack("<Q", len(header)))
            handle.write(header)
            stream = iter(tensors)
            for key, shape, dtype in layout:
                try:
                    got_key, tensor = next(stream)
                except StopIteration:
                    raise ValueError(f"The tensor stream ended before {key}.") from None
                if got_key != key:
                    raise ValueError(f"Expected {key} but the stream produced {got_key}.")
                if tuple(tensor.shape) != tuple(int(s) for s in shape):
                    raise ValueError(f"{key}: shape {tuple(tensor.shape)} differs from the layout {tuple(shape)}.")
                if tensor.dtype != dtype:
                    raise ValueError(f"{key}: dtype {tensor.dtype} differs from the layout {dtype}.")
                data = tensor.detach().to("cpu").contiguous().reshape(-1).view(torch.uint8).numpy()
                handle.write(data)
                written += data.nbytes
            if next(stream, None) is not None:
                raise ValueError("The tensor stream has more tensors than the layout.")
            if written != total:
                raise ValueError(f"Wrote {written} bytes but the header promises {total}.")
        os.replace(part, path)
    except BaseException:
        try:
            os.remove(part)
        except OSError:
            pass
        raise
    return path
