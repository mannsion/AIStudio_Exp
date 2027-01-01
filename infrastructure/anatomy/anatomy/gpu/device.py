"""The worker's compute device: CUDA when torch sees an NVIDIA GPU and the service is not set to the CPU, else the CPU.

Conductor's catalog (`startup.json`, service `anatomy`) sets ANATOMY_DEVICE (the claimed device, or `cpu`) and
AISTUDIO_ANATOMY_BACKEND (`cpu` or `cuda`); either saying CPU keeps every GPU op on the CPU. torch and the GPU libraries are
imported lazily, so CPU-only callers stay light; the import checks are cached for the process.
"""

from __future__ import annotations

import os
from functools import lru_cache

_CPU = ("cpu", "void", "-1", "none")


def _cpu_selected() -> bool:
    for key in ("ANATOMY_DEVICE", "AISTUDIO_ANATOMY_BACKEND"):
        if os.environ.get(key, "").strip().lower() in _CPU:
            return True
    return False


def has_cuda() -> bool:
    """True when torch sees a CUDA device and the environment does not select the CPU."""
    if _cpu_selected():
        return False
    import torch
    return bool(torch.cuda.is_available())


def device():
    """cuda:0 when `has_cuda()`, else cpu (a `torch.device`)."""
    import torch
    return torch.device("cuda:0") if has_cuda() else torch.device("cpu")


@lru_cache(maxsize=None)
def _module(name: str):
    try:
        return __import__(name, fromlist=["_"])
    except Exception:  # an import error, or a CUDA extension whose libraries do not load
        return None


def has_nvdiffrast() -> bool:
    """nvdiffrast's torch module imports (built on amd64 only; drawing needs it and CUDA)."""
    return _module("nvdiffrast.torch") is not None


def _version(name: str) -> str | None:
    mod = _module(name)
    return None if mod is None else str(getattr(mod, "__version__", "unknown"))


def describe() -> dict:
    """Versions and the device in use, for the worker's health."""
    import torch
    cuda = has_cuda()
    return {
        "device": str(device()),
        "deviceName": torch.cuda.get_device_name(0) if cuda else "cpu",
        "cuda": cuda,
        "torch": torch.__version__,
        "torchCuda": torch.version.cuda,
        "nvdiffrast": _version("nvdiffrast"),
        "largesteps": _module("largesteps") is not None,
        "continuousRemeshing": _module("continuous_remeshing.remesh") is not None,
        "pyuipc": _module("uipc") is not None,
    }
