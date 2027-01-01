"""The worker's device choice (anatomy/gpu/device.py): CUDA only when torch sees it and the environment allows it."""

import torch

from anatomy.gpu import device as dev


def _clear(monkeypatch):
    for key in ("ANATOMY_DEVICE", "AISTUDIO_ANATOMY_BACKEND"):
        monkeypatch.delenv(key, raising=False)
    dev._module.cache_clear()


def test_cpu_when_cuda_is_absent(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert dev.device() == torch.device("cpu")
    assert dev.has_cuda() is False


def test_cuda_when_torch_sees_it(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert dev.device() == torch.device("cuda:0")


def test_cpu_when_the_environment_says_cpu(monkeypatch):
    for key, value in (("ANATOMY_DEVICE", "cpu"), ("AISTUDIO_ANATOMY_BACKEND", "CPU")):
        _clear(monkeypatch)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setenv(key, value)
        assert dev.device() == torch.device("cpu")
        assert dev.has_cuda() is False


def test_no_nvdiffrast_when_its_import_fails(monkeypatch):
    _clear(monkeypatch)
    real = __import__

    def failing(name, *args, **kwargs):
        if name.startswith("nvdiffrast"):
            raise ImportError("no nvdiffrast")
        return real(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", failing)
    try:
        assert dev.has_nvdiffrast() is False
    finally:
        monkeypatch.undo()
        dev._module.cache_clear()


def test_describe_has_its_keys(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    info = dev.describe()
    assert {"device", "deviceName", "cuda", "torch", "torchCuda", "nvdiffrast", "largesteps",
            "continuousRemeshing", "pyuipc"} <= set(info)
    assert info["device"] == "cpu" and info["deviceName"] == "cpu" and info["cuda"] is False
