import json
import os

from ..processing.compose import safe_name
from ..processing.runtime import find_state
from ..processing.trace import header_json

SUBFOLDER = "forge-traces"


class AIStudioForgeTraceSave:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                # the decoded image: its only job is to make ComfyUI run this node after the sampler
                "image": ("IMAGE",),
                "filename_prefix": ("STRING", {"default": "trace"}),
            }
        }

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "AIStudio/Forge"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def save(self, model, image, filename_prefix):
        import folder_paths

        state = find_state(model)
        if state is None or state.recorder is None:
            raise ValueError("The model carries no trace: run it through AIStudioForgeRuntime with trace on.")
        header, data = state.recorder.finalize()
        # the RAM-only temp folder, like every result the app takes: Conductor downloads it and the app keeps it in the vault
        directory = os.path.join(folder_paths.get_temp_directory(), SUBFOLDER)
        os.makedirs(directory, exist_ok=True)
        name = safe_name(filename_prefix, "trace")
        with open(os.path.join(directory, f"{name}.bin"), "wb") as handle:
            handle.write(data)
        with open(os.path.join(directory, f"{name}.json"), "w", encoding="utf-8") as handle:
            handle.write(header_json(header))
        files = [{"filename": f"{name}{suffix}", "subfolder": SUBFOLDER, "type": "temp"} for suffix in (".bin", ".json")]
        return {"ui": {"traces": files}}
