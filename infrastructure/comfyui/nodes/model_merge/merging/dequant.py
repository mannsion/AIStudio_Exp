"""Dequantize one layer of a source file to float32, with ComfyUI's own quantization code.

A quantized layer is built exactly as `comfy/ops.py` (`_load_quantized_module`) builds it when it loads a mixed-precision
model: the `comfy_quant` JSON picks the format, the layout class comes from `comfy.quant_ops.QUANT_ALGOS`, the scales go into
`layout_cls.Params`, and `QuantizedTensor(...).dequantize()` does the maths. Plain fp8 is a cast; legacy scaled fp8
(`scale_weight`) is `weight * scale_weight`."""

import json

import torch

FP8_DTYPES = tuple(getattr(torch, name) for name in ("float8_e4m3fn", "float8_e5m2") if hasattr(torch, name))

# side tensors that belong to a layer's `.weight` and are folded into it
SIDE_SUFFIXES = (
    "comfy_quant", "weight_scale", "weight_scale_2", "input_scale", "scale_weight", "scale_input",
    "weight_s_rel", "weight_s_channel", "weight_codebook", "pre_quant_scale",
)

# formats this module can dequantize (the layouts with a plain dequantize in comfy_kitchen)
SUPPORTED = ("float8_e4m3fn", "float8_e5m2", "mxfp8", "nvfp4", "int8_tensorwise")


def read_conf(tensor):
    """The `comfy_quant` uint8 JSON bytes -> dict."""
    return json.loads(tensor.cpu().numpy().tobytes())


def describe(weight_dtype, side):
    """The quantization of a layer as a short label (None when it is a plain float layer).
    `weight_dtype` is the safetensors dtype string of the weight; `side` maps suffix -> tensor (or any value) of its side tensors."""
    if "comfy_quant" in side:
        conf = read_conf(side["comfy_quant"]) if isinstance(side["comfy_quant"], torch.Tensor) else {}
        fmt = conf.get("format") or "unknown"
        if fmt == "int8_tensorwise":
            params = conf.get("params") if isinstance(conf.get("params"), dict) else {}
            if conf.get("convrot", params.get("convrot", False)):
                return "int8_tensorwise+convrot"
        return fmt
    if "scale_weight" in side or "weight_scale" in side:
        return "scaled_fp8"
    if weight_dtype in ("F8_E4M3", "F8_E5M2"):
        return "fp8"
    return None


def logical_shape(weight_shape, fmt):
    shape = tuple(weight_shape)
    if fmt == "nvfp4" and len(shape) == 2:
        return (shape[0], shape[1] * 2)
    return shape


def _view(tensor, dtype, device):
    tensor = tensor.to(device=device)
    return tensor.view(dtype=dtype) if tensor.dtype != dtype and tensor.element_size() == torch.empty((), dtype=dtype).element_size() else tensor


def dequantize(weight, side, device):
    """Raw weight + side tensors (all CPU tensors) -> float32 tensor on `device`."""
    if "comfy_quant" in side:
        return _comfy_dequantize(weight, side, device)
    scale = side.get("scale_weight")
    if scale is None:
        scale = side.get("weight_scale")
    value = weight.to(device=device, dtype=torch.float32)
    if scale is not None:
        value = value * scale.to(device=device, dtype=torch.float32)
    return value


def _comfy_dequantize(weight, side, device):
    import comfy.quant_ops as quant_ops

    conf = read_conf(side["comfy_quant"])
    fmt = conf.get("format")
    qconfig = quant_ops.QUANT_ALGOS.get(fmt) if fmt else None
    if qconfig is None or fmt not in SUPPORTED:
        raise ValueError(f"Cannot merge a source stored as '{fmt}'. Convert it to bf16 in Weightroom first.")
    layout_name = qconfig["comfy_tensor_layout"]
    layout_cls = quant_ops.get_layout_class(layout_name)
    if layout_cls is None:
        raise ValueError("comfy_kitchen is unavailable, so quantized sources cannot be dequantized.")

    def scale_of(name, dtype=None):
        value = side.get(name)
        if value is None:
            return None
        value = value.to(device=device)
        return value.view(dtype=dtype) if dtype is not None else value

    orig_dtype = torch.float32
    if fmt in ("float8_e4m3fn", "float8_e5m2"):
        scales = {"scale": scale_of("weight_scale")}
    elif fmt == "mxfp8":
        scales = {"scale": scale_of("weight_scale", torch.float8_e8m0fnu)}
        orig_dtype = torch.bfloat16
    elif fmt == "nvfp4":
        scales = {"scale": scale_of("weight_scale_2"), "block_scale": scale_of("weight_scale", torch.float8_e4m3fn)}
        orig_dtype = torch.bfloat16
    else:
        scales = {"scale": scale_of("weight_scale")}
        params = conf.get("params") if isinstance(conf.get("params"), dict) else {}
        if conf.get("convrot", params.get("convrot", False)):
            scales["convrot"] = True
            scales["convrot_groupsize"] = int(conf.get("convrot_groupsize", params.get("convrot_groupsize", 256)))
    if any(value is None for value in scales.values()):
        raise ValueError(f"A {fmt} layer is missing its scale tensor.")

    storage = qconfig["storage_t"]
    qdata = weight.to(device=device)
    if qdata.dtype != storage:
        # uint8-on-disk fp8 is a view, never a numeric cast (ops.py pop_scale does the same for scales)
        qdata = qdata.view(storage) if qdata.element_size() == torch.empty((), dtype=storage).element_size() else qdata.to(storage)
    shape = logical_shape(weight.shape, fmt)
    params = layout_cls.Params(**scales, orig_dtype=orig_dtype, orig_shape=shape)
    return quant_ops.QuantizedTensor(qdata, layout_name, params).dequantize().to(torch.float32)
