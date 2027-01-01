"""Load a Sapiens2 checkpoint from Weightroom's read-only view through transformers' own Sapiens2 classes.

transformers (5.18 in the image) implements Sapiens2 and converts the original checkpoint keys on load; it only reads a
folder's `model.safetensors`, so the checkpoint and its config are linked into a temporary folder under those names. The
weights are bf16 on CUDA (fp32 on a CPU), kept in RAM between runs and moved to the GPU only while a node runs, after
ComfyUI has freed room for them.
"""

from contextlib import contextmanager
import os
from pathlib import Path
import tempfile

import comfy.model_management as model_management
import folder_paths
from comfy_api.latest import IO
import torch

from ..processing.models import MODELS, model_files

Sapiens2 = IO.Custom("SAPIENS2_MODEL")


class Sapiens2Model:
    def __init__(self, name, task, module, dtype):
        self.name = name
        self.task = task
        self.module = module
        self.dtype = dtype

    @contextmanager
    def on_device(self):
        device = model_management.get_torch_device()
        model_management.free_memory(model_management.module_size(self.module) * 1.5, device)
        self.module.to(device)
        try:
            yield device
        finally:
            self.module.to(model_management.unet_offload_device())
            model_management.soft_empty_cache()


def load_model(name):
    files = model_files(folder_paths.models_dir, name)
    from transformers import Sapiens2ForNormalEstimation, Sapiens2ForSemanticSegmentation

    model_class = Sapiens2ForNormalEstimation if files.task == "normal" else Sapiens2ForSemanticSegmentation
    dtype = torch.bfloat16 if model_management.get_torch_device().type == "cuda" else torch.float32
    with tempfile.TemporaryDirectory(prefix="aistudio-sapiens2-") as staging:
        os.symlink(files.config, Path(staging) / "config.json")
        os.symlink(files.checkpoint, Path(staging) / "model.safetensors")
        module = model_class.from_pretrained(staging, dtype=dtype, local_files_only=True, attn_implementation="sdpa")
    module.eval().requires_grad_(False)
    return Sapiens2Model(name, files.task, module, dtype)


class AIStudioSapiens2Load(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="AIStudioSapiens2Load",
            display_name="Sapiens2 Load",
            category="image/sapiens2",
            description="Meta's Sapiens2 from models/sapiens2/<model> (Weightroom stages sapiens2 and sapiens2-5b): "
                        "normal-1b and normal-5b for surface normals, seg-1b for body parts. bf16 on CUDA.",
            inputs=[IO.Combo.Input("model", options=list(MODELS), default="normal-1b")],
            outputs=[Sapiens2.Output(display_name="model")],
        )

    @classmethod
    def execute(cls, model):
        return IO.NodeOutput(load_model(model))
