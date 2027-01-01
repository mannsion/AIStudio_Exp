"""The Sapiens2 checkpoints the pack loads and where Weightroom's ComfyUI view keeps them.

Stages `sapiens2` and `sapiens2-5b` of `infrastructure/configuration/models/comfyui.json` put each model in its own folder
`<models>/sapiens2/<name>/` with the Hugging Face `config.json`, `preprocessor_config.json` and the original
`sapiens2_<size>_<task>.safetensors` (the same tensors as the repository's `model.safetensors`).
"""

from dataclasses import dataclass
from pathlib import Path

FOLDER = "sapiens2"
MODELS = {
    "normal-1b": ("normal", "1b"),
    "normal-5b": ("normal", "5b"),
    "seg-1b": ("seg", "1b"),
}
STAGES = {"normal-1b": "sapiens2", "seg-1b": "sapiens2", "normal-5b": "sapiens2-5b"}


@dataclass(frozen=True)
class ModelFiles:
    name: str
    task: str
    folder: Path
    config: Path
    checkpoint: Path


def model_files(models_dir, name):
    """The files of one model; raises naming the Weightroom stage when the model is unknown or not fetched."""
    if name not in MODELS:
        raise ValueError(f"Unknown Sapiens2 model '{name}'. Known: {', '.join(MODELS)}.")
    task, size = MODELS[name]
    folder = Path(models_dir) / FOLDER / name
    files = ModelFiles(name, task, folder, folder / "config.json", folder / f"sapiens2_{size}_{task}.safetensors")
    missing = [path.name for path in (files.config, files.checkpoint) if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Sapiens2 {name} is missing {', '.join(missing)} in {folder} (Weightroom stage '{STAGES[name]}').")
    return files


def require_task(model, task):
    """Fail closed when a node gets a model trained for another task."""
    if model.task != task:
        raise ValueError(f"This node needs a Sapiens2 {task} model; got {model.name}.")
