"""Where the models run (CPU, later CUDA) and how an ONNX Runtime session is set up. `Model` is the seam tests fake."""
from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass
class Model:
    """A loaded network: `run(x)` gives the output arrays for one input array; `input_shape` has None for dynamic dims."""
    run: Callable[[np.ndarray], list]
    input_shape: list = field(default_factory=lambda: [1, 3, 640, 640])
    meta: dict = field(default_factory=dict)


def select_device(gpu: str, cpu_name: str, available: list) -> dict:
    """`VISION_GPU` empty -> CPU. A value -> CUDA when ONNX Runtime has it, else CPU with the reason in the name."""
    if not gpu:
        return {"kind": "cpu", "name": cpu_name, "providers": ["CPUExecutionProvider"]}
    if "CUDAExecutionProvider" in available:
        return {"kind": "cuda", "name": f"CUDA device {gpu}", "providers": ["CUDAExecutionProvider", "CPUExecutionProvider"]}
    return {"kind": "cpu", "name": f"{cpu_name} (CUDA requested, but this build has no CUDA backend)",
            "providers": ["CPUExecutionProvider"]}


def available_providers() -> list:
    import onnxruntime as ort
    return ort.get_available_providers()


def session_options(threads: int):
    """Intra-op threads = the cores we may use; no spinning, since ComfyUI shares the machine."""
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.enable_mem_pattern = True
    so.add_session_config_entry("session.set_denormal_as_zero", "1")
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return so


def load_model(path, device: dict, threads: int) -> Model:
    """Open an ONNX file as a `Model` on the device's providers."""
    import onnxruntime as ort
    session = ort.InferenceSession(str(path), sess_options=session_options(threads), providers=device["providers"])
    inp = session.get_inputs()[0]
    shape = [d if isinstance(d, int) else None for d in inp.shape]
    return Model(run=lambda x: session.run(None, {inp.name: x}), input_shape=shape,
                 meta=dict(session.get_modelmeta().custom_metadata_map or {}))


def warm_up(model: Model) -> None:
    """One run on a blank input so the first real picture does not pay for allocation."""
    shape = [d if d else 1 for d in model.input_shape]
    model.run(np.zeros(shape, np.float32))
