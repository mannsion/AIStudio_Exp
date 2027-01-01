import json


class AIStudioMergeSave:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "recipe": ("STRING", {"multiline": True, "default": "{}"}),
                "stem": ("STRING", {"default": "merge"}),
                "parts": ("STRING", {"multiline": True, "default": "{\"model\": true}"}),
                "metadata": ("STRING", {"multiline": True, "default": "{}"}),
            },
            "optional": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "previews": ("IMAGE",),
            },
        }

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "AIStudio/merge"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def save(self, recipe, stem, parts, metadata, model=None, clip=None, vae=None, previews=None):
        import comfy.utils

        from ..merging.recipe import parse_recipe
        from ..merging.save import save_parts

        parsed = parse_recipe(recipe)
        try:
            wanted = json.loads(parts or "{}")
            extra = json.loads(metadata or "{}")
        except json.JSONDecodeError as error:
            raise ValueError(f"parts and metadata must be JSON: {error}") from None
        if not isinstance(wanted, dict) or not isinstance(extra, dict):
            raise ValueError("parts and metadata must be JSON objects.")
        progress = comfy.utils.ProgressBar(1)
        files = save_parts(parsed, wanted, stem, extra, model, clip, vae, previews, progress)
        return {"ui": {"files": files}}
