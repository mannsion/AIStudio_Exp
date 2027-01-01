import json
import os

from ..processing.loading import resolve_lora_path
from ..processing.runtime import ForgeState


class AIStudioForgeRuntime:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "spec": ("STRING", {"multiline": True, "default": '{"loras": []}'}),
                "trace": ("BOOLEAN", {"default": False}),
            },
            "optional": {"masks": ("MASK",)},
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "apply"
    CATEGORY = "AIStudio/Forge"

    @classmethod
    def IS_CHANGED(cls, model, spec, trace, masks=None):
        # an edited forge-inbox file keeps its name: the file's size and time stand in for its content
        try:
            files = []
            for lora in json.loads(spec).get("loras", []):
                path = resolve_lora_path(lora["name"])
                stat = os.stat(path)
                files.append(f"{path}:{stat.st_size}:{stat.st_mtime_ns}")
            return "|".join(files)
        except Exception:
            return float("nan")

    def apply(self, model, spec, trace, masks=None):
        parsed = json.loads(spec)
        if not isinstance(parsed, dict) or not isinstance(parsed.get("loras", []), list):
            raise ValueError("Forge spec must be a JSON object with a 'loras' list.")
        patched = model.clone()
        ForgeState(parsed, trace, masks).install(patched)
        return (patched,)
