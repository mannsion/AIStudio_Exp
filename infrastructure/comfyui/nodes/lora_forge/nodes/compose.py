import json
import os

from ..processing.compose import safe_name, write_composed

SUBFOLDER = "forge"


class AIStudioForgeCompose:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "spec": ("STRING", {"multiline": True, "default": "{}"}),
                "filename_prefix": ("STRING", {"default": ""}),
            }
        }

    RETURN_TYPES = ()
    FUNCTION = "compose"
    OUTPUT_NODE = True
    CATEGORY = "AIStudio/Forge"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def compose(self, spec, filename_prefix):
        import folder_paths

        parsed = json.loads(spec)
        if filename_prefix.strip():
            parsed["filename"] = safe_name(filename_prefix)
        directory = os.path.join(folder_paths.get_output_directory(), SUBFOLDER)
        path, report = write_composed(parsed, directory)
        entry = {"filename": path.name, "subfolder": SUBFOLDER, "type": "output", "size": path.stat().st_size, **report}
        return {"ui": {"files": [entry]}}
