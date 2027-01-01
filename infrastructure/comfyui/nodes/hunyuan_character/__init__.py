"""Small AIStudio helpers around the pinned ComfyUI-Hunyuan3DWrapper nodes.

The wrapper's own nodes do the generation; these only prepare views the way
Hunyuan3D expects and keep meshes at fixed filenames in ComfyUI's output.
"""

import hashlib
from pathlib import Path

from .exports.glb import publish_mesh
from .processing.images import recenter_view


def _output_path(filename):
    import folder_paths

    directory = Path(folder_paths.get_output_directory()).resolve()
    path = (directory / filename).resolve()
    if path.parent != directory or path.suffix.lower() != ".glb":
        raise ValueError("Mesh filenames must be plain .glb names inside ComfyUI's output directory.")
    return path


class AIStudioPrepareView:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",), "mask": ("MASK",),
            "size": ("INT", {"default": 518, "min": 64, "max": 4096, "step": 2}),
            "border_ratio": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 0.45, "step": 0.01}),
            "background": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 1.0, "step": 0.01,
                                     "tooltip": "Negative keeps RGBA; 0-1 composites over that gray level."}),
        }}

    RETURN_TYPES = ("IMAGE", "MASK")
    FUNCTION = "prepare"
    CATEGORY = "AIStudio/Hunyuan3D"

    def prepare(self, image, mask, size, border_ratio, background):
        import torch

        if isinstance(mask, torch.Tensor) and isinstance(image, torch.Tensor) and image.ndim == 4 and image.shape[-1] >= 3:
            if not (mask.to(image).clamp(0, 1) > 0.5).any():
                rgb = image[0, ..., :3]
                border = torch.cat((rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]), dim=0).median(dim=0).values
                diff = (rgb - border).abs().amax(dim=-1)
                if (diff > 0.04).any():
                    mask = (diff > 0.04).to(mask.dtype)[None]
        return recenter_view(image, mask, size, border_ratio, background)


class AIStudioLoadOutputMesh:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"filename": ("STRING", {"default": "character-mesh.glb"})}}

    RETURN_TYPES = ("TRIMESH",)
    FUNCTION = "load"
    CATEGORY = "AIStudio/Hunyuan3D"

    @classmethod
    def IS_CHANGED(cls, filename):
        path = _output_path(filename)
        return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else float("nan")

    def load(self, filename):
        import trimesh

        path = _output_path(filename)
        if not path.is_file():
            raise FileNotFoundError(f"Missing output/{filename}.")
        return (trimesh.load(path, force="mesh", process=False),)


class AIStudioSaveOutputMesh:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "trimesh": ("TRIMESH",),
            "filename": ("STRING", {"default": "character-mesh.glb"}),
            "textured": ("BOOLEAN", {"default": False}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("filename",)
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "AIStudio/Hunyuan3D"

    def save(self, trimesh, filename, textured):
        return publish_mesh(trimesh, _output_path(filename).name, textured=textured)


NODE_CLASS_MAPPINGS = {
    "AIStudioPrepareView": AIStudioPrepareView,
    "AIStudioLoadOutputMesh": AIStudioLoadOutputMesh,
    "AIStudioSaveOutputMesh": AIStudioSaveOutputMesh,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AIStudioPrepareView": "Hunyuan3D View (recenter + alpha)",
    "AIStudioLoadOutputMesh": "Load Mesh from Output",
    "AIStudioSaveOutputMesh": "Save Mesh to Output (fixed name)",
}
