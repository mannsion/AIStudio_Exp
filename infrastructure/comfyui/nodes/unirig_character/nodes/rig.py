import hashlib
import os
from pathlib import Path
import tempfile

from ..geometry.glb import attach_rig, load_surface, validate_rig
from ..processing.native import predict_rig


def _source(name):
    import folder_paths

    directory = Path(folder_paths.get_output_directory()).resolve()
    path = (directory / name).resolve()
    if path.parent != directory or path.suffix != ".glb" or not path.is_file():
        raise FileNotFoundError(f"Missing output/{name}; generate the raw Hunyuan mesh first.")
    return path


def _model(name):
    import folder_paths

    root = Path(folder_paths.models_dir).resolve()
    if not isinstance(name, str) or Path(name).is_absolute() or ".." in Path(name).parts or "\\" in name:
        raise ValueError("UniRig models must use relative paths inside the shared model library.")
    path = (root / name).resolve()
    if not path.is_relative_to(root) or path.suffix != ".safetensors" or not path.is_file():
        raise FileNotFoundError(f"Missing offline UniRig checkpoint: {name}.")
    return path


class AIStudioUniRigCharacter:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "source": ("STRING", {"default": "character-mesh.glb"}),
            "destination": ("STRING", {"default": "character-rigged.glb"}),
            "skeleton_model": ("STRING", {"default": "unirig/skeleton.safetensors"}),
            "skin_model": ("STRING", {"default": "unirig/skin.safetensors"}),
            "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
            "precision": (("bf16", "fp16", "fp32"), {"default": "bf16"}),
            "attn_backend": (("sdpa",), {"default": "sdpa"}),
            "skeleton_template": (("mixamo",), {"default": "mixamo"}),
            "voxel_grid_size": ("INT", {"default": 196, "min": 64, "max": 512}),
            "source_front": (("+z", "-z"), {"default": "+z"}),
            "skeleton_attempts": ("INT", {"default": 12, "min": 1, "max": 64}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("rigged_glb",)
    FUNCTION = "rig"
    OUTPUT_NODE = True
    CATEGORY = "AIStudio/Character"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def rig(self, source, destination, skeleton_model, skin_model, seed, precision, attn_backend, skeleton_template, voxel_grid_size, source_front, skeleton_attempts):
        import comfy.model_management as mm
        import comfy.utils

        if skeleton_template != "mixamo" or attn_backend != "sdpa":
            raise ValueError("This UniRig character workflow requires Mixamo labels and SDPA attention.")
        source = _source(source)
        if Path(destination).name != destination or not destination.endswith(".glb") or destination == source.name:
            raise ValueError("The rigged destination must be a different .glb filename in output/.")
        skeleton_checkpoint, skin_checkpoint = _model(skeleton_model), _model(skin_model)
        source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        surface = load_surface(source)
        progress = comfy.utils.ProgressBar(3)
        progress.update(1)
        joints, parents, names, weights, report = predict_rig(
            surface["vertices"], surface["normals"], surface["faces"], skeleton_checkpoint, skin_checkpoint,
            seed, precision, attn_backend, voxel_grid_size, source_front, skeleton_attempts,
        )
        progress.update(1)
        mm.throw_exception_if_processing_interrupted()
        staging = None
        try:
            with tempfile.NamedTemporaryFile(dir=source.parent, suffix=".tmp", delete=False) as temporary:
                staging = Path(temporary.name)
            attach_rig(surface, joints, parents, names, weights, staging)
            validation = validate_rig(source, staging)
            if hashlib.sha256(source.read_bytes()).hexdigest() != source_hash:
                raise RuntimeError("The source mesh changed during rig generation; run rigging again.")
            mm.throw_exception_if_processing_interrupted()
            destination = source.parent / destination
            os.replace(staging, destination)
            staging = None
            progress.update(1)
            digest = hashlib.sha256(destination.read_bytes()).hexdigest()
            return {"ui": {
                "files": [{"filename": destination.name, "subfolder": "", "type": "output"}],
                "validation": [{**validation, **report, "source_sha256": source_hash, "sha256": digest}],
            }, "result": (str(destination),)}
        finally:
            if staging is not None:
                staging.unlink(missing_ok=True)
