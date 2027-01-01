"""LoRA Forge: runtime LoRAs in the SVD basis (side branches, never merged), tracing of every component's push, and
composition of new LoRAs from chosen components. Model Studio drives these nodes through the forge workflows."""

from .nodes.compose import AIStudioForgeCompose
from .nodes.runtime import AIStudioForgeRuntime
from .nodes.trace_save import AIStudioForgeTraceSave

NODE_CLASS_MAPPINGS = {
    "AIStudioForgeRuntime": AIStudioForgeRuntime,
    "AIStudioForgeTraceSave": AIStudioForgeTraceSave,
    "AIStudioForgeCompose": AIStudioForgeCompose,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AIStudioForgeRuntime": "LoRA Forge — Runtime LoRAs (SVD side branches)",
    "AIStudioForgeTraceSave": "LoRA Forge — Save Trace",
    "AIStudioForgeCompose": "LoRA Forge — Compose LoRA",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
